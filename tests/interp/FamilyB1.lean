import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.FileProgram
import bench.tritonbench_g.batched_vecmat_mult.Kernels
import bench.tritonbench_g.bmm_chunk_bwd.Kernels
import bench.tritonbench_g.bmm_chunk_fwd.Kernels
import bench.tritonbench_g.bmm_optimized.Kernels
import bench.tritonbench_g.int4_matmul.Kernels
import bench.tritonbench_g.iv_dependent_matmul.Kernels
import bench.tritonbench_g.matmul_kernel.Kernels
import bench.tritonbench_g.matmul_triton1.Kernels
import bench.tritonbench_g.matmul_triton2.Kernels
import bench.tritonbench_g.matrix_vector_multip.Kernels
import bench.tritonbench_g.triton_conv2d_fwd.Kernels

/-! Family B1 (matmul and quantization) file-runner registrations.

Each entry registers one launch. Its `Settings` are written once: the reflected
mirror is instantiated from them, and a launch whose grid, constexpr or scalar
values differ is rejected. Runtime integer scalars that a source body reads as
call registers are bound before the body, as `ComputeKernel.withScalarArguments`
does. -/
namespace VeriTile.Interp.Run.FamilyB1

open VeriTile.Triton

private def nat (values : List (String × ℚ)) (key : String) : Nat :=
  ((values.lookup key).getD 0).num.toNat

/-- Bind the named runtime integer scalars of `s` before the source body. -/
private def bindIntegers (names : List String) (s : Settings) : QKernel → QKernel
  | .mk inputs outputs body =>
    .mk inputs outputs (names.map (fun name =>
      QStmt.assign .int [] name (.alg (.constInt ((s.scalars.lookup name).getD 0).num))) ++ body)

/-- One registered launch. The carrier is source-rounded exactly when the
instantiated mirror passes `sourceRoundedAdmits`, and binary64 otherwise. -/
private def launchEntry (registered : Settings) (dims : List Nat) (inputs outputs : List Port)
    (kernel : Settings → QKernel) : FileEntry :=
  let k := kernel registered
  let rounded := Binary64.sourceRoundedAdmits k
  { inputs := inputs.map (·.name)
    outputs := outputs.map (·.name)
    carrier := if rounded then "source-rounded" else "binary64"
    sourceRoundedProbe := if rounded then some k else none
    run := fun actual grid ts => do
      actual.check (registered.constants.map Prod.fst) (registered.scalars.map Prod.fst)
      unless grid == dims &&
          registered.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
          registered.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
        throw "grid or launch parameters do not match the registered specialization"
      unless ts.length == inputs.length do throw "unexpected input count"
      for (port, t) in inputs.zip ts do checkInput t port.dtype port.shape
      let tensors := inputs.map (·.name) |>.zip ts
      if rounded then runSourceRoundedFiles dims k tensors outputs
      else runBinary64Files dims k tensors outputs }

/-- The usual GEMM scalars: `M N K` and the six strides of row-major operands. -/
private def gemmScalars (names : List String) (M N K : Nat) : List (String × ℚ) :=
  names.zip [M, N, K, K, 1, N, 1, N, 1] |>.map fun (name, value) => (name, (value : ℚ))

/-! ### matmul_triton1 -/

def matmulTriton1 (m k n : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.MatmulTriton1.Kernel.bodyKernel "x_ptr" "y_ptr" "z_ptr" m k n

reflect_kernel matmulTriton1

private def matmulTriton1Names : List String :=
  ["m_size", "n_size", "k_size", "stride_xm", "stride_xk", "stride_yk", "stride_yn", "stride_zm", "stride_zn"]

private def matmulTriton1Launch : Settings :=
  { constants := [("m_block_size", 2), ("k_block_size", 4), ("n_block_size", 4)]
    scalars := gemmScalars matmulTriton1Names 3 5 6 }

private def matmulTriton1Entry := launchEntry matmulTriton1Launch [4]
  [⟨"x_ptr", .fp32, [3, 6], none⟩, ⟨"y_ptr", .fp32, [6, 5], none⟩]
  [⟨"z_ptr", .fp32, [3, 5], none⟩]
  fun s => bindIntegers matmulTriton1Names s <| matmulTriton1.mirror
    (nat s.constants "m_block_size") (nat s.constants "k_block_size") (nat s.constants "n_block_size")

/-! ### matmul_triton2 -/

def matmulTriton2 (bm bn bk gm : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.bodyKernel "a_ptr" "b_ptr" "c_ptr" bm bn bk gm

reflect_kernel matmulTriton2

private def gemmNames : List String :=
  ["M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn"]

private def matmulTriton2Launch : Settings :=
  { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 4), ("BLOCK_SIZE_K", 4), ("GROUP_SIZE_M", 2)]
    scalars := gemmScalars gemmNames 3 5 6 }

private def matmulTriton2Entry := launchEntry matmulTriton2Launch [4]
  [⟨"a_ptr", .fp32, [3, 6], none⟩, ⟨"b_ptr", .fp32, [6, 5], none⟩]
  [⟨"c_ptr", .fp32, [3, 5], none⟩]
  fun s => bindIntegers gemmNames s <| matmulTriton2.mirror
    (nat s.constants "BLOCK_SIZE_M") (nat s.constants "BLOCK_SIZE_N")
    (nat s.constants "BLOCK_SIZE_K") (nat s.constants "GROUP_SIZE_M")

/-- Scalar settings with the given names and values, in order. -/
private def scalarList (names : List String) (values : List Nat) : List (String × ℚ) :=
  names.zip values |>.map fun (name, value) => (name, (value : ℚ))

/-- The registered scalars of `s`, in the order of `names`. -/
private def scalarsOf (s : Settings) (names : List String) : List Nat :=
  names.map (nat s.scalars ·)

/-- The registered constants of `s`, in the order of `names`. -/
private def constantsOf (s : Settings) (names : List String) : List Nat :=
  names.map (nat s.constants ·)

/-! ### matmul_kernel -/

def matmulKernel (M N K BM BN BK : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.MatmulKernel.KernelSource.typedKernel "c_ptr" "a_ptr" "b_ptr"
    { M := M, N := N, K := K, BM := BM, BN := BN, BK := BK
      A := ⟨M, K, K, 1, M * K⟩, B := ⟨K, N, N, 1, K * N⟩, C := ⟨M, N, N, 1, M * N⟩, opcode := .sync }

reflect_kernel matmulKernel

/-- `typedKernel` reads the operand strides from row-major views of the call's
`M N K`, so the launch fixes those strides. -/
private def matmulKernelLaunch : Settings :=
  { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 4), ("BLOCK_SIZE_K", 4)]
    scalars := gemmScalars gemmNames 3 5 6 }

private def matmulKernelEntry := launchEntry matmulKernelLaunch [2, 2]
  [⟨"a_ptr", .fp32, [3, 6], none⟩, ⟨"b_ptr", .fp32, [6, 5], none⟩]
  [⟨"c_ptr", .fp32, [3, 5], none⟩]
  fun s => matmulKernel.mirror (nat s.scalars "M") (nat s.scalars "N") (nat s.scalars "K")
    (nat s.constants "BLOCK_SIZE_M") (nat s.constants "BLOCK_SIZE_N") (nat s.constants "BLOCK_SIZE_K")

/-! ### iv_dependent_matmul

The string constexpr `type` cannot be passed as a launch number; this
registration fixes it to `"pre_load"`. -/

def ivDependentMatmul (M N K sam sak sbk sbn scm scn BM BN BK : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel .fp32 "a_ptr" "b_ptr" "c_ptr"
    M N K sam sak sbk sbn scm scn BM BN BK "pre_load"

reflect_kernel ivDependentMatmul

private def ivDependentMatmulLaunch : Settings :=
  { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 4), ("BLOCK_SIZE_K", 4)]
    scalars := gemmScalars gemmNames 3 5 6 }

private def ivDependentMatmulEntry := launchEntry ivDependentMatmulLaunch [4]
  [⟨"a_ptr", .fp32, [3, 6], none⟩, ⟨"b_ptr", .fp32, [6, 5], none⟩]
  [⟨"c_ptr", .fp32, [3, 5], none⟩]
  fun s => match scalarsOf s gemmNames with
    | [M, N, K, sam, sak, sbk, sbn, scm, scn] =>
      ivDependentMatmul.mirror M N K sam sak sbk sbn scm scn
        (nat s.constants "BLOCK_SIZE_M") (nat s.constants "BLOCK_SIZE_N") (nat s.constants "BLOCK_SIZE_K")
    | _ => .mk [] [] []

/-! ### batched_vecmat_mult -/

def batchedVecmat (dm dn dk bm bn bk : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel "A" "B" "output" dm dn dk bm bn bk

reflect_kernel batchedVecmat

private def batchedVecmatLaunch : Settings :=
  { constants := [("block_m", 2), ("block_n", 2), ("block_k", 2)]
    scalars := scalarList ["dim_m", "dim_n", "dim_k"] [4, 4, 4] }

private def batchedVecmatEntry := launchEntry batchedVecmatLaunch [2, 2]
  [⟨"A", .fp32, [4, 4], none⟩, ⟨"B", .fp32, [4, 4, 4], none⟩]
  [⟨"output", .fp32, [4, 4], none⟩]
  fun s => batchedVecmat.mirror (nat s.scalars "dim_m") (nat s.scalars "dim_n") (nat s.scalars "dim_k")
    (nat s.constants "block_m") (nat s.constants "block_n") (nat s.constants "block_k")

/-! ### matrix_vector_multip -/

def matrixVector (bn bm : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel "A" "B" "C" bn bm

reflect_kernel matrixVector

private def matrixVectorNames : List String := ["N", "M", "stride_an", "stride_am", "stride_bm", "stride_cn"]

private def matrixVectorLaunch : Settings :=
  { constants := [("BLOCK_N", 2), ("BLOCK_M", 4)]
    scalars := scalarList matrixVectorNames [3, 6, 6, 1, 1, 1] }

private def matrixVectorEntry := launchEntry matrixVectorLaunch [2]
  [⟨"A", .fp32, [3, 6], none⟩, ⟨"B", .fp32, [6], none⟩]
  [⟨"C", .fp32, [3], none⟩]
  fun s => bindIntegers matrixVectorNames s <|
    matrixVector.mirror (nat s.constants "BLOCK_N") (nat s.constants "BLOCK_M")

/-! ### bmm_optimized

`GROUP_M` and the three `DIVISIBLE_*` flags select source branches, which
reflection resolves only for closed values; this registration fixes
`GROUP_M = 2` and every flag to false. -/

def bmmOptimized (M N K tm tn tk : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.Source.sourceKernel "A" "B" "O" M N K tm tn tk 2
    Bool.false Bool.false Bool.false

reflect_kernel bmmOptimized

private def bmmOptimizedLaunch : Settings :=
  { constants := [("TILE_M", 2), ("TILE_N", 2), ("TILE_K", 4), ("GROUP_M", 2),
      ("DIVISIBLE_M", 0), ("DIVISIBLE_N", 0), ("DIVISIBLE_K", 0)]
    scalars := scalarList ["M", "N", "K"] [5, 3, 5] }

private def bmmOptimizedEntry := launchEntry bmmOptimizedLaunch [3, 2, 2]
  [⟨"A", .fp32, [2, 5, 5], none⟩, ⟨"B", .fp32, [2, 5, 3], none⟩]
  [⟨"O", .fp32, [2, 5, 3], none⟩]
  fun s => bmmOptimized.mirror (nat s.scalars "M") (nat s.scalars "N") (nat s.scalars "K")
    (nat s.constants "TILE_M") (nat s.constants "TILE_N") (nat s.constants "TILE_K")

/-! ### int4_matmul

`SPLIT_K` selects between a store and an atomic add; this registration fixes
`SPLIT_K = 1`. -/

def int4Matmul (M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn group bm bn bk gm : Nat) :
    ComputeKernel :=
  VeriTile.Bench.Repairs.Int4Matmul.KernelSource.sourceKernel "a_ptr" "b_ptr" "c_ptr" "bs_ptr" "bzp_ptr"
    M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn group bm bn bk gm 1

reflect_kernel int4Matmul

private def int4MatmulNames : List String :=
  ["M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn",
   "stride_bsk", "stride_bsn", "stride_bzpk", "stride_bzpn", "group_size"]

private def int4MatmulLaunch : Settings :=
  { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 4), ("BLOCK_SIZE_K", 8), ("GROUP_SIZE_M", 2),
      ("SPLIT_K", 1)]
    scalars := scalarList int4MatmulNames [3, 8, 16, 16, 1, 8, 1, 8, 1, 8, 1, 1, 1, 8] }

private def int4MatmulEntry := launchEntry int4MatmulLaunch [4, 1]
  [⟨"a_ptr", .fp32, [3, 16], none⟩, ⟨"b_ptr", .int32, [2, 8], none⟩,
   ⟨"bs_ptr", .fp32, [2, 8], none⟩, ⟨"bzp_ptr", .int32, [2, 1], none⟩]
  [⟨"c_ptr", .fp32, [3, 8], none⟩]
  fun s => match scalarsOf s int4MatmulNames with
    | [M, N, K, sam, sak, sbk, sbn, scm, scn, sbsk, sbsn, sbzpk, sbzpn, group] =>
      int4Matmul.mirror M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn group
        (nat s.constants "BLOCK_SIZE_M") (nat s.constants "BLOCK_SIZE_N")
        (nat s.constants "BLOCK_SIZE_K") (nat s.constants "GROUP_SIZE_M")
    | _ => .mk [] [] []

/-! ### bmm_chunk_fwd

`dot_dtype` is a dtype constexpr and `IS_CAUSAL`, `HAS_SEQ_IDX` select source
branches; this registration fixes FP32 storage and dot operands, a non-causal
launch and a sequence-index input. -/

private def bmmChunkFwdNames : List String :=
  ["seqlen", "chunk_size", "K", "ngroups", "stride_a_batch", "stride_a_seqlen", "stride_a_head",
   "stride_ak", "stride_b_batch", "stride_b_seqlen", "stride_b_head", "stride_bk",
   "stride_out_batch", "stride_out_chunk", "stride_out_head", "stride_outm", "stride_outn",
   "stride_seq_idx_batch", "stride_seq_idx_seqlen"]

def bmmChunkFwd (seqlen chunk K ngroups sab sas sah sak sbb sbs sbh sbk sob soc soh som son ssb sss
    bm bn bk : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.BmmChunkFwd.originalKernel .fp32 .fp32 .fp32 .fp32
    "a_ptr" "b_ptr" "out_ptr" "seq_idx_ptr" seqlen chunk K ngroups sab sas sah sak sbb sbs sbh sbk
    sob soc soh som son ssb sss bm bn bk Bool.false Bool.true

reflect_kernel bmmChunkFwd

-- Batch 2, sequence 5 in chunks of 3 (the last one partial), 2 groups, K = 3.
private def bmmChunkFwdLaunch : Settings :=
  { constants := [("IS_CAUSAL", 0), ("HAS_SEQ_IDX", 1), ("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 2),
      ("BLOCK_SIZE_K", 2)]
    scalars := scalarList bmmChunkFwdNames
      [5, 3, 3, 2, 30, 6, 3, 1, 30, 6, 3, 1, 36, 18, 9, 3, 1, 5, 1] }

private def bmmChunkFwdEntry := launchEntry bmmChunkFwdLaunch [4, 2, 4]
  [⟨"a_ptr", .fp32, [2, 5, 2, 3], none⟩, ⟨"b_ptr", .fp32, [2, 5, 2, 3], none⟩,
   ⟨"seq_idx_ptr", .int64, [2, 5], none⟩]
  [⟨"out_ptr", .fp32, [2, 2, 2, 3, 3], none⟩]
  fun s => match scalarsOf s bmmChunkFwdNames with
    | [seqlen, chunk, K, ngroups, sab, sas, sah, sak, sbb, sbs, sbh, sbk, sob, soc, soh, som, son, ssb, sss] =>
      bmmChunkFwd.mirror seqlen chunk K ngroups sab sas sah sak sbb sbs sbh sbk sob soc soh som son ssb sss
        (nat s.constants "BLOCK_SIZE_M") (nat s.constants "BLOCK_SIZE_N") (nat s.constants "BLOCK_SIZE_K")
    | _ => .mk [] [] []

/-! ### bmm_chunk_bwd

`dot_dtype` is a dtype constexpr and `HAS_RESIDUAL` selects a source branch;
this registration fixes FP32 storage and dot operands and reads a residual. -/

private def bmmChunkBwdNames : List String :=
  ["seqlen", "chunk_size", "K", "ngroups", "stride_a_batch", "stride_a_seqlen", "stride_a_head",
   "stride_ak", "stride_dout_batch", "stride_dout_chunk", "stride_dout_head", "stride_dout_csize_m",
   "stride_dout_csize_n", "stride_db_batch", "stride_db_seqlen", "stride_db_head", "stride_db_k",
   "stride_res_batch", "stride_res_seqlen", "stride_res_head", "stride_res_k"]

def bmmChunkBwd (seqlen chunk K ngroups sab sas sah sak sdb sdc sdh sdm sdn sbb sbs sbh sbk
    srb srs srh srk bm bn bcs : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.BmmChunkBwd.Kernels.sourceKernel .fp32 .fp32 .fp32 .fp32 .fp32
    "a_ptr" "dout_ptr" "db_ptr" "res_ptr" seqlen chunk K ngroups sab sas sah sak sdb sdc sdh sdm sdn
    sbb sbs sbh sbk srb srs srh srk bm bn bcs Bool.true

reflect_kernel bmmChunkBwd

-- Batch 2, sequence 5 in chunks of 3 (the last one partial), 2 groups, K = 3.
private def bmmChunkBwdLaunch : Settings :=
  { constants := [("HAS_RESIDUAL", 1), ("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 2), ("BLOCK_SIZE_CS", 2)]
    scalars := scalarList bmmChunkBwdNames
      [5, 3, 3, 2, 30, 6, 3, 1, 36, 18, 9, 3, 1, 30, 6, 3, 1, 30, 6, 3, 1] }

private def bmmChunkBwdEntry := launchEntry bmmChunkBwdLaunch [4, 2, 4]
  [⟨"a_ptr", .fp32, [2, 5, 2, 3], none⟩, ⟨"dout_ptr", .fp32, [2, 2, 2, 3, 3], none⟩,
   ⟨"res_ptr", .fp32, [2, 5, 2, 3], none⟩]
  [⟨"db_ptr", .fp32, [2, 5, 2, 3], none⟩]
  fun s => match scalarsOf s bmmChunkBwdNames with
    | [seqlen, chunk, K, ngroups, sab, sas, sah, sak, sdb, sdc, sdh, sdm, sdn, sbb, sbs, sbh, sbk,
       srb, srs, srh, srk] =>
      bmmChunkBwd.mirror seqlen chunk K ngroups sab sas sah sak sdb sdc sdh sdm sdn sbb sbs sbh sbk
        srb srs srh srk
        (nat s.constants "BLOCK_SIZE_M") (nat s.constants "BLOCK_SIZE_N") (nat s.constants "BLOCK_SIZE_CS")
    | _ => .mk [] [] []

/-! ### triton_conv2d_fwd

`fp16` and `tf32` select source branches; this registration fixes the FP32
default (`KernelDefault`, no half conversion) and IEEE dot products. -/

private def conv2dNames : List String :=
  ["batch_dim", "in_feat_dim", "in_height", "in_width", "out_feat_dim", "out_height", "out_width",
   "input_batch_stride", "input_in_feat_stride", "input_height_stride", "input_width_stride",
   "weight_out_feat_stride", "weight_in_feat_stride", "weight_height_stride", "weight_width_stride",
   "output_batch_stride", "output_out_feat_stride", "output_height_stride", "output_width_stride"]

def conv2d (b c h w o oh ow sib sic sih siw swo swc swh sww sob soo soh sow kh kw sh sw ph pw g
    bhw bin bout : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.Conv2d.KernelDefault.typed .fp32 "input_pointer" "weight_pointer" "output_pointer"
    b c h w o oh ow sib sic sih siw swo swc swh sww sob soo soh sow kh kw sh sw ph pw g Bool.false bhw bin bout

reflect_kernel conv2d

private def conv2dConstants : List String :=
  ["kernel_height", "kernel_width", "stride_height", "stride_width", "padding_height", "padding_width",
   "groups", "BLOCK_SIZE_BATCH_HEIGHT_WIDTH", "BLOCK_SIZE_IN_FEAT", "BLOCK_SIZE_OUT_FEAT"]

-- One 4-channel 3x3 image, two groups, 2x2 kernel, stride 1 and padding 1.
private def conv2dLaunch : Settings :=
  { constants := [("kernel_height", 2), ("kernel_width", 2), ("stride_height", 1), ("stride_width", 1),
      ("padding_height", 1), ("padding_width", 1), ("groups", 2), ("fp16", 0), ("tf32", 0),
      ("BLOCK_SIZE_BATCH_HEIGHT_WIDTH", 8), ("BLOCK_SIZE_IN_FEAT", 2), ("BLOCK_SIZE_OUT_FEAT", 2)]
    scalars := scalarList conv2dNames [1, 4, 3, 3, 4, 4, 4, 36, 9, 3, 1, 8, 4, 2, 1, 64, 16, 4, 1] }

private def conv2dEntry := launchEntry conv2dLaunch [2, 2, 2]
  [⟨"input_pointer", .fp32, [1, 4, 3, 3], none⟩, ⟨"weight_pointer", .fp32, [4, 2, 2, 2], none⟩]
  [⟨"output_pointer", .fp32, [1, 4, 4, 4], none⟩]
  fun s => match scalarsOf s conv2dNames ++ constantsOf s conv2dConstants with
    | [b, c, h, w, o, oh, ow, sib, sic, sih, siw, swo, swc, swh, sww, sob, soo, soh, sow,
       kh, kw, sh, sw, ph, pw, g, bhw, bin, bout] =>
      conv2d.mirror b c h w o oh ow sib sic sih siw swo swc swh sww sob soo soh sow kh kw sh sw ph pw g
        bhw bin bout
    | _ => .mk [] [] []

def entries : List (String × String × FileEntry) :=
  [("matmul_triton1", "VeriTile.Bench.Repairs.MatmulTriton1.Kernel.bodyKernel", matmulTriton1Entry),
   ("matmul_triton2", "VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.bodyKernel", matmulTriton2Entry),
   ("matmul_kernel", "VeriTile.Bench.Repairs.MatmulKernel.KernelSource.typedKernel", matmulKernelEntry),
   ("iv_dependent_matmul", "VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel",
    ivDependentMatmulEntry),
   ("batched_vecmat_mult", "VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel", batchedVecmatEntry),
   ("matrix_vector_multip", "VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel", matrixVectorEntry),
   ("bmm_optimized", "VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.Source.sourceKernel", bmmOptimizedEntry),
   ("int4_matmul", "VeriTile.Bench.Repairs.Int4Matmul.KernelSource.sourceKernel", int4MatmulEntry),
   ("bmm_chunk_fwd", "VeriTile.Bench.Repairs.BmmChunkFwd.originalKernel", bmmChunkFwdEntry),
   ("bmm_chunk_bwd", "VeriTile.Bench.Repairs.BmmChunkBwd.Kernels.sourceKernel", bmmChunkBwdEntry),
   ("triton_conv2d_fwd", "VeriTile.Bench.Repairs.Conv2d.Pasted.originalKernel", conv2dEntry)]

end VeriTile.Interp.Run.FamilyB1
