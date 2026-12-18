import bench.tritonbench_g.dequantize_rowwise.Kernels
import bench.tritonbench_g.matmul_leakyrelu.Kernels
import bench.tritonbench_g.matmul_leakyrelu_fp8.Kernels
import bench.tritonbench_g.matmul_triton_autotune.Kernels
import bench.tritonbench_g.matmul_persistent_triton.Kernels
import bench.tritonbench_g.triton_matmul.Kernels
import bench.tritonbench_g.rms_rbe_matmul.Kernels
import bench.tritonbench_g.matmul_dequantize.Kernels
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
import bench.tritonbench_g.dequantize_matmul.Kernels
import bench.tritonbench_g.fp4_to_bf16.Kernels
import bench.tritonbench_g.bgmv_expand_slice.Kernels
import bench.tritonbench_g.bgmv_shrink_kernel.Kernels
import bench.tritonbench_g.lora_expand_gemv.Kernels
import bench.tritonbench_g.sgmv_expand_slice.Kernels
import bench.tritonbench_g.matmul_tma.Kernels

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
    (kernel : Settings → QKernel) (fp16 : FP16Output := .exact) : FileEntry :=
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
      else runBinary64Files dims k tensors outputs (fp16 := fp16) }

/-- Bind the named runtime FP32 scalars of `s` (registered FP32 values) before the source body. -/
private def bindFP32 (names : List String) (s : Settings) : QKernel → QKernel
  | .mk inputs outputs body =>
    .mk inputs outputs (names.map (fun name =>
      QStmt.assign .real [] name (.compute (.alg .fp32 (.const ((s.scalars.lookup name).getD 0))))) ++ body)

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

/-! Secondary launch of bmm_chunk_fwd. The caller passes the prior output in place.
Only the strict upper triangle is cleared, across two batches and two chunk heads. -/
def clearUpper (chunk heads bm bn : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.BmmChunkFwd.clearUpperKernel .fp32 "Out" chunk heads bm bn

reflect_kernel clearUpper

private def clearUpperEntry :=
  let port : Port := ⟨"Out", .fp32, [2, 2, 3, 3], none⟩
  launchEntry { constants := [("BLOCK_M", 32), ("BLOCK_N", 64)]
                scalars := [("chunk_size", 3), ("chunk_heads", 2)] }
    [1, 2, 2] [port] [port] fun s =>
      clearUpper.mirror (nat s.scalars "chunk_size") (nat s.scalars "chunk_heads")
        (nat s.constants "BLOCK_M") (nat s.constants "BLOCK_N")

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

/-! ### Launches with int8, uint8, FP16 or BF16 storage (#1391)

These read or write storage that the shared `FileProgram` codec gained in #1391.
Every FP16 input is exact in the binary64 carrier, and every output here is FP32
or BF16, so no FP16 rounding is involved. -/

private def flag (s : Settings) (key : String) : Bool := nat s.constants key == 1

/-! ### dequantize_matmul -/

def dequantizeMatmul (K N sbk sbn ss sfk sfn BN BK : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.DequantizeMatmul.TypedSource.dequantizeKernel "b_ptr" "b_scale_ptr" "fpb_ptr"
    K N sbk sbn ss sfk sfn BN BK

reflect_kernel dequantizeMatmul

private def dequantizeMatmulNames : List String :=
  ["K", "N", "stride_bk", "stride_bn", "stride_scale", "stride_fpbk", "stride_fpbn"]

-- int8 B[3, 5] times per-column FP32 scales, in 2 x 4 tiles.
private def dequantizeMatmulLaunch : Settings :=
  { constants := [("BLOCK_SIZE_N", 4), ("BLOCK_SIZE_K", 2)]
    scalars := scalarList dequantizeMatmulNames [3, 5, 5, 1, 1, 5, 1] }

private def dequantizeMatmulEntry := launchEntry dequantizeMatmulLaunch [2, 2]
  [⟨"b_ptr", .int8, [3, 5], none⟩, ⟨"b_scale_ptr", .fp32, [5], none⟩]
  [⟨"fpb_ptr", .fp32, [3, 5], none⟩]
  fun s => match scalarsOf s dequantizeMatmulNames with
    | [K, N, sbk, sbn, ss, sfk, sfn] =>
      dequantizeMatmul.mirror K N sbk sbn ss sfk sfn (nat s.constants "BLOCK_SIZE_N")
        (nat s.constants "BLOCK_SIZE_K")
    | _ => .mk [] [] []

/-! ### fp4_to_bf16

`originalKernel` fixes the E2M1 format constexprs at the wrapper's values; the
launch must name the same values. -/

def fp4ToBf16 (n block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.Fp4ToBf16.Pasted.originalKernel "x_ptr" "output_ptr" n block

reflect_kernel fp4ToBf16

-- Five packed bytes (ten FP4 values, both signs, zero and the denormal) in blocks of 4.
private def fp4ToBf16Launch : Settings :=
  { constants := [("sign_mask_f4", 8), ("mantissa_mask_f4", 1), ("mbits_f4_e2m1", 1),
      ("ebits_f4_e2m1", 2), ("f4_e2m1_exp_bias", 1), ("mbits_f32", 23), ("ebits_f32", 8),
      ("f32_exp_bias", 127), ("zero_bits_f32", 0), ("zero_point_five_bits_f32", 1056964608),
      ("BLOCK_SIZE_IN", 4)]
    scalars := [("n_elements_in", 5)] }

private def fp4ToBf16Entry := launchEntry fp4ToBf16Launch [2]
  [⟨"x_ptr", .uint8, [5], none⟩] [⟨"output_ptr", .bf16, [10], none⟩]
  fun s => fp4ToBf16.mirror (nat s.scalars "n_elements_in") (nat s.constants "BLOCK_SIZE_IN")

/-! ### bgmv_expand_slice

The wrapper's launch: `BLOCK_N = 256`, `SPLIT_N = N`, `CAST_TYPE` and int64
indices. Batch 1 has index -1 and keeps its output row (in place). -/

def bgmvExpandSlice (N K xm xk l0 lk ln cm cn slice BN BK SN : Nat) (even add cast : Bool) :
    ComputeKernel :=
  VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.Pasted.originalKernel .i64
    "input_ptr" "lora_ptr" "out_ptr" "lora_indices" N K xm xk l0 lk ln cm cn slice BN BK SN even add cast

reflect_kernel bgmvExpandSlice

private def bgmvExpandNames : List String :=
  ["N", "K", "xm_stride", "xk_stride", "l0_stride", "lora_k_stride", "lora_n_stride", "cm_stride",
   "cn_stride"]

private def loraExpandConstants : List (String × ℚ) :=
  [("BLOCK_N", 256), ("BLOCK_K", 4), ("SPLIT_N", 5), ("EVEN_K", 0), ("ADD_INPUTS", 1), ("CAST_TYPE", 1)]

-- Three batches, two adapters, N = 5, K = 3, written into columns 1..5 of 7.
private def bgmvExpandSliceLaunch : Settings :=
  { constants := loraExpandConstants
    scalars := scalarList (bgmvExpandNames ++ ["slice_offset"]) [5, 3, 3, 1, 15, 3, 1, 7, 1, 1] }

private def bgmvExpandSliceEntry := launchEntry bgmvExpandSliceLaunch [5, 3]
  [⟨"input_ptr", .fp32, [3, 3], none⟩, ⟨"lora_ptr", .fp16, [2, 5, 3], none⟩,
   ⟨"out_ptr", .fp32, [3, 7], none⟩, ⟨"lora_indices", .int64, [3], none⟩]
  [⟨"out_ptr", .fp32, [3, 7], none⟩]
  fun s => match scalarsOf s (bgmvExpandNames ++ ["slice_offset"]) with
    | [N, K, xm, xk, l0, lk, ln, cm, cn, slice] =>
      bgmvExpandSlice.mirror N K xm xk l0 lk ln cm cn slice (nat s.constants "BLOCK_N")
        (nat s.constants "BLOCK_K") (nat s.constants "SPLIT_N") (flag s "EVEN_K") (flag s "ADD_INPUTS")
        (flag s "CAST_TYPE")
    | _ => .mk [] [] []

/-! ### bgmv_shrink_kernel

The wrapper's FP16 launch: `BLOCK_K = 256`, `SPLIT_K = 64`, FP32 output and
int64 indices. `SPLIT_K > 1` selects the `tl.atomic_add` branch, so every
program adds into the output (in place). The runtime FP32 scalar `scaling` is
read as a call register and is bound before the body. -/

def bgmvShrink (N K xm xk l0 lk ln cm cn BN BK SK : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Pasted.originalKernel .fp16 .fp32 .i64
    "input_ptr" "lora_ptr" "out_ptr" "lora_indices" N K xm xk l0 lk ln cm cn BN BK SK

reflect_kernel bgmvShrink

private def bgmvShrinkNames : List String :=
  ["N", "K", "xm_stride", "xk_stride", "l0_stride", "lora_k_stride", "lora_n_stride", "cm_stride",
   "cn_stride"]

-- Three batches, two adapters, N = 3, K = 5, scaling 1/2.
private def bgmvShrinkLaunch : Settings :=
  { constants := [("BLOCK_N", 4), ("BLOCK_K", 256), ("SPLIT_K", 64)]
    scalars := ("scaling", 1 / 2) :: scalarList bgmvShrinkNames [3, 5, 5, 1, 15, 5, 1, 3, 1] }

private def bgmvShrinkEntry := launchEntry bgmvShrinkLaunch [64, 3]
  [⟨"input_ptr", .fp16, [3, 5], none⟩, ⟨"lora_ptr", .fp16, [2, 3, 5], none⟩,
   ⟨"out_ptr", .fp32, [3, 3], none⟩, ⟨"lora_indices", .int64, [3], none⟩]
  [⟨"out_ptr", .fp32, [3, 3], none⟩]
  fun s => match scalarsOf s bgmvShrinkNames with
    | [N, K, xm, xk, l0, lk, ln, cm, cn] =>
      bindFP32 ["scaling"] s <| bgmvShrink.mirror N K xm xk l0 lk ln cm cn (nat s.constants "BLOCK_N")
        (nat s.constants "BLOCK_K") (nat s.constants "SPLIT_K")
    | _ => .mk [] [] []

/-! ### lora_expand_gemv

The wrapper's launch (`_bgmv_expand_kernel`): FP32 input and output, FP16
weights, `BLOCK_N = 256`, `SPLIT_N = N`, `CAST_TYPE` and int64 indices. -/

def loraExpandGemv (N K xm xk l0 lk ln cm cn BN BK SN : Nat) (even add cast : Bool) : ComputeKernel :=
  VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel .single .half .single .i64
    "input_ptr" "lora_ptr" "out_ptr" "lora_indices" N K xm xk l0 lk ln cm cn BN BK SN even add cast

reflect_kernel loraExpandGemv

-- Three batches, two adapters, N = 5, K = 3, written into columns 0..4 of 6.
private def loraExpandGemvLaunch : Settings :=
  { constants := loraExpandConstants
    scalars := scalarList bgmvExpandNames [5, 3, 3, 1, 15, 3, 1, 6, 1] }

private def loraExpandGemvEntry := launchEntry loraExpandGemvLaunch [5, 3]
  [⟨"input_ptr", .fp32, [3, 3], none⟩, ⟨"lora_ptr", .fp16, [2, 5, 3], none⟩,
   ⟨"out_ptr", .fp32, [3, 6], none⟩, ⟨"lora_indices", .int64, [3], none⟩]
  [⟨"out_ptr", .fp32, [3, 6], none⟩]
  fun s => match scalarsOf s bgmvExpandNames with
    | [N, K, xm, xk, l0, lk, ln, cm, cn] =>
      loraExpandGemv.mirror N K xm xk l0 lk ln cm cn (nat s.constants "BLOCK_N")
        (nat s.constants "BLOCK_K") (nat s.constants "SPLIT_N") (flag s "EVEN_K") (flag s "ADD_INPUTS")
        (flag s "CAST_TYPE")
    | _ => .mk [] [] []

/-! ### sgmv_expand_slice

One launch of the wrapper's per-segment loop: segment `batch = 1` (tokens 2..4,
adapter 0), the wrapper's 32 x 32 x 16 tiles, FP32 input and output, FP16
weights and int64 metadata. Rows outside the segment keep their values. -/

def sgmvExpandSlice (N K xm xk l0 lk ln cm cn slice batch BM BN BK : Nat) (even add cast : Bool) :
    ComputeKernel :=
  VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel .fp32 .half .single .w64 .w64 .w64
    "input_ptr" "lora_ptr" "out_ptr" "b_seq_start_loc" "seq_lens" "lora_indices"
    N K xm xk l0 lk ln cm cn slice batch BM BN BK even add cast

reflect_kernel sgmvExpandSlice

private def sgmvNames : List String := bgmvExpandNames ++ ["slice_offset", "batch"]

private def sgmvExpandSliceLaunch : Settings :=
  { constants := [("BLOCK_M", 32), ("BLOCK_N", 32), ("BLOCK_K", 16), ("EVEN_K", 0), ("ADD_INPUTS", 1),
      ("CAST_TYPE", 1)]
    scalars := scalarList sgmvNames [4, 3, 3, 1, 12, 3, 1, 6, 1, 1, 1] }

private def sgmvExpandSliceEntry := launchEntry sgmvExpandSliceLaunch [1]
  [⟨"input_ptr", .fp32, [5, 3], none⟩, ⟨"lora_ptr", .fp16, [2, 4, 3], none⟩,
   ⟨"out_ptr", .fp32, [5, 6], none⟩, ⟨"b_seq_start_loc", .int64, [2], none⟩,
   ⟨"seq_lens", .int64, [2], none⟩, ⟨"lora_indices", .int64, [2], none⟩]
  [⟨"out_ptr", .fp32, [5, 6], none⟩]
  fun s => match scalarsOf s sgmvNames with
    | [N, K, xm, xk, l0, lk, ln, cm, cn, slice, batch] =>
      sgmvExpandSlice.mirror N K xm xk l0 lk ln cm cn slice batch (nat s.constants "BLOCK_M")
        (nat s.constants "BLOCK_N") (nat s.constants "BLOCK_K") (flag s "EVEN_K") (flag s "ADD_INPUTS")
        (flag s "CAST_TYPE")
    | _ => .mk [] [] []

/-! ### matmul_tma

`matmul_tma_load_store` computes one tile, so the launch is a single 4 x 4 x 4
tile with FP16 operands and `OUTPUT_F16 = False` (FP32 `c_ptr`). -/

def matmulTma (M N K sam sak sbk sbn scm scn BM BN BK : Nat) : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulTma.FPValue.typedKernel .fp16 .fp32
    ⟨"a_ptr", "b_ptr", "c_ptr", M, N, K, sam, sak, sbk, sbn, scm, scn, BM, BN, BK⟩

reflect_kernel matmulTma

private def matmulTmaLaunch : Settings :=
  { constants := [("BLOCK_M", 4), ("BLOCK_N", 4), ("BLOCK_K", 4), ("OUTPUT_F16", 0)]
    scalars := gemmScalars gemmNames 4 4 4 }

private def matmulTmaEntry := launchEntry matmulTmaLaunch [1]
  [⟨"a_ptr", .fp16, [4, 4], none⟩, ⟨"b_ptr", .fp16, [4, 4], none⟩]
  [⟨"c_ptr", .fp32, [4, 4], none⟩]
  fun s => match scalarsOf s gemmNames with
    | [M, N, K, sam, sak, sbk, sbn, scm, scn] =>
      matmulTma.mirror M N K sam sak sbk sbn scm scn (nat s.constants "BLOCK_M")
        (nat s.constants "BLOCK_N") (nat s.constants "BLOCK_K")
    | _ => .mk [] [] []

/-! Both standalone dequantization launches have the same JIT body. Use their
common BK=64, BN=32 specialization and the supported FP32 scale/output route. -/
def unpackInt4 : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulDequantInt4.Body.dequantizeKernel .fp32
    "b_ptr" "b_scale_ptr" "b_zp_ptr" "fpb_ptr" 16 8 8 8 1 8 1 1 1 8 1 64 32

reflect_kernel unpackInt4

private def unpackInt4Entry :=
  let names := ["K", "N", "group_size", "stride_bk", "stride_bn", "stride_bsk",
    "stride_bsn", "stride_bzpk", "stride_bzpn", "stride_fpbk", "stride_fpbn"]
  launchEntry { constants := [("BLOCK_SIZE_K", 64), ("BLOCK_SIZE_N", 32)]
                scalars := scalarList names [16, 8, 8, 8, 1, 8, 1, 1, 1, 8, 1] }
    [1, 1] [⟨"b_ptr", .int32, [2,8], none⟩, ⟨"b_scale_ptr", .fp32, [2,8], none⟩,
            ⟨"b_zp_ptr", .int32, [2,1], none⟩]
    [⟨"fpb_ptr", .fp32, [16,8], none⟩] fun s => bindIntegers names s unpackInt4.mirror

/-! Standalone rotary kernel, including its tuple-valued frequency helper.
The odd width leaves one unpaired real lane. -/
def standaloneRbe : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel .fp32 "x_ptr" "out_ptr"
    3 5 15 5 1 15 5 1 3 ((10000 : ℚ) : ℝ) 2 4

reflect_kernel standaloneRbe

private def standaloneRbeEntry :=
  let names := ["M", "K", "stride_x_batch", "stride_x_m", "stride_x_n",
    "stride_out_batch", "stride_out_m", "stride_out_n", "start_token_position"]
  launchEntry { constants := [("THETA", 10000), ("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_K", 4)]
                scalars := scalarList names [3, 5, 15, 5, 1, 15, 5, 1, 3] }
    [1, 4] [⟨"x_ptr", .fp32, [1,3,5], none⟩] [⟨"out_ptr", .fp32, [1,3,5], none⟩]
    fun _ => standaloneRbe.mirror

/-! ### Exact FP16 outputs (#1430)

Fixed specializations only. ACTIVATION = 0 means the optional activation is off,
the same branch as the default empty source string. The copies use the default exact encoder. -/

private def halfGemm (kernel : QKernel) (dtype : DType)
    (extra : List (String × ℚ)) (grid : Nat := 4) : FileEntry :=
  launchEntry
    { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 4), ("BLOCK_SIZE_K", 4),
                    ("GROUP_SIZE_M", 2)] ++ extra
      scalars := gemmScalars gemmNames 3 5 6 }
    [grid] [⟨"a_ptr", dtype, [3,6], none⟩, ⟨"b_ptr", dtype, [6,5], none⟩]
    [⟨"c_ptr", .fp16, [3,5], none⟩] fun _ => kernel

def leakyHalf : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulLeakyrelu.Pasted.originalKernel .fp16
    "a_ptr" "b_ptr" "c_ptr" 3 5 6 6 1 5 1 5 1 2 4 4 2 ""

reflect_kernel leakyHalf

def leakySingle : ComputeKernel :=
  VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.Pasted.originalKernel
    "a_ptr" "b_ptr" "c_ptr" 3 5 6 6 1 5 1 5 1 2 4 4 2 ""

reflect_kernel leakySingle

def autotunedHalf : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Pasted.originalKernel .fp16
    "a_ptr" "b_ptr" "c_ptr" 3 5 6 6 1 5 1 5 1 2 4 4 2 ""

reflect_kernel autotunedHalf

def persistentHalf : ComputeKernel :=
  VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.TypedSource.originalKernel .fp16
    "a_ptr" "b_ptr" "c_ptr" 3 5 6 6 1 5 1 5 1 2 4 4 2 2

reflect_kernel persistentHalf

def tritonHalf : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.Source.rawKernel .fp16
    "a_ptr" "b_ptr" "c_ptr" 2 4 4 2

reflect_kernel tritonHalf

private def fusedInt4 (kernel : QKernel) (split : Bool := Bool.false) : FileEntry :=
  let (scale, zero, names) := if split then
    ("bs_ptr", "bzp_ptr", ["stride_bsk", "stride_bsn", "stride_bzpk", "stride_bzpn", "group_size"])
    else ("scales_ptr", "zeros_ptr",
          ["stride_scales_g", "stride_scales_n", "stride_zeros_g", "stride_zeros_n", "groupsize"])
  launchEntry
    { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 8), ("BLOCK_SIZE_K", 8),
                    ("GROUP_SIZE_M", 2), (if split then "SPLIT_K" else "NO_GROUPS", if split then 1 else 0)]
      scalars := gemmScalars gemmNames 3 8 16 ++ scalarList names [8, 1, 1, 1, 8] }
    (if split then [2, 1] else [2])
    [⟨"a_ptr", .fp16, [3,16], none⟩, ⟨"b_ptr", .int32, [2,8], none⟩,
     ⟨scale, .fp16, [2,8], none⟩, ⟨zero, .int32, [2,1], none⟩]
    [⟨"c_ptr", .fp16, [3,8], none⟩] fun _ => kernel

def packedHalf : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel .fp16
    "a_ptr" "b_ptr" "c_ptr" "scales_ptr" "zeros_ptr"
    3 8 16 16 1 8 1 8 1 8 1 1 1 8 2 8 8 2 Bool.false

reflect_kernel packedHalf

def dequantHalf : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulDequantize.Body.original_matmul4_kernel .fp16
    "a_ptr" "b_ptr" "c_ptr" "scales_ptr" "zeros_ptr"
    3 8 16 16 1 8 1 8 1 8 1 1 1 8 2 8 8 2 Bool.false

reflect_kernel dequantHalf

def splitHalf : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.MatmulDequantize.Body.original_matmul_kernel .fp16
    "a_ptr" "b_ptr" "c_ptr" "bs_ptr" "bzp_ptr"
    3 8 16 16 1 8 1 8 1 8 1 1 1 8 2 8 8 2 1

reflect_kernel splitHalf

/-! ### Rowwise dequantization (#2072)

The host passes 1/127 as an FP32 argument. The file CLI receives the decimal
printed by Python. Only this elementwise B1 launch rounds its FP16 output. -/

def rowwise (cols padded : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel "x_ptr" "state_x" "output_ptr" cols padded

reflect_kernel rowwise

private def rowwiseLaunch : Settings :=
  { constants := [("BLOCK_SIZE", 3), ("P2", 4)]
    scalars := [("inv_127", 0.007874015748031496), ("n_elements", 6)] }

private def inv127 : ℚ := 2113665 / 268435456

#guard fp32Setting rowwiseLaunch "inv_127" == .ok inv127

private def rowwiseEntry := launchEntry (fp16 := .rne) rowwiseLaunch [2]
  [⟨"x_ptr", .int8, [2, 3], none⟩, ⟨"state_x", .fp32, [2], none⟩]
  [⟨"output_ptr", .fp16, [2, 3], none⟩] fun s =>
    bindIntegers ["n_elements"] s <|
      bindFP32 ["inv_127"] { scalars := [("inv_127", inv127)] } <|
        rowwise.mirror (nat s.constants "BLOCK_SIZE") (nat s.constants "P2")

def entries : List (String × String × FileEntry) :=
  [("dequantize_rowwise", "VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel", rowwiseEntry),
   ("matmul_leakyrelu", "VeriTile.Bench.TritonBenchG.MatmulLeakyrelu.Pasted.originalKernel",
    halfGemm leakyHalf.mirror .fp16 [("ACTIVATION", 0)]),
   ("matmul_leakyrelu_fp8", "VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.Pasted.originalKernel",
    halfGemm leakySingle.mirror .fp32 [("ACTIVATION", 0)]),
   ("matmul_triton_autotune", "VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Pasted.originalKernel",
    halfGemm autotunedHalf.mirror .fp16 [("ACTIVATION", 0)]),
   ("matmul_persistent_triton", "VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.TypedSource.originalKernel",
    halfGemm persistentHalf.mirror .fp16 [("NUM_SMS", 2)] 2),
   ("triton_matmul", "VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.Source.rawKernel",
    halfGemm (bindIntegers gemmNames { scalars := gemmScalars gemmNames 3 5 6 } tritonHalf.mirror) .fp16 []),
   ("matmul_dequantize_int4", "VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel",
    fusedInt4 packedHalf.mirror),
   ("matmul_dequant_int4", "VeriTile.Bench.TritonBenchG.MatmulDequantizeInt4.Source.originalKernel",
    fusedInt4 packedHalf.mirror),
   ("matmul_dequantize", "VeriTile.Bench.TritonBenchG.MatmulDequantize.Body.original_matmul4_kernel",
    fusedInt4 dequantHalf.mirror),
   ("matmul_dequantize_s2", "VeriTile.Bench.TritonBenchG.MatmulDequantize.Body.original_matmul_kernel",
    fusedInt4 splitHalf.mirror Bool.true),
   ("matmul_triton1", "VeriTile.Bench.Repairs.MatmulTriton1.Kernel.bodyKernel", matmulTriton1Entry),
   ("matmul_triton2", "VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.bodyKernel", matmulTriton2Entry),
   ("matmul_kernel", "VeriTile.Bench.Repairs.MatmulKernel.KernelSource.typedKernel", matmulKernelEntry),
   ("iv_dependent_matmul", "VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel",
    ivDependentMatmulEntry),
   ("batched_vecmat_mult", "VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel", batchedVecmatEntry),
   ("matrix_vector_multip", "VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel", matrixVectorEntry),
   ("bmm_optimized", "VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.Source.sourceKernel", bmmOptimizedEntry),
   ("int4_matmul", "VeriTile.Bench.Repairs.Int4Matmul.KernelSource.sourceKernel", int4MatmulEntry),
   ("matmul_dequant_int4_unpack", "VeriTile.Bench.TritonBenchG.MatmulDequantInt4.Body.dequantizeKernel", unpackInt4Entry),
   ("matmul_dequantize_unpack", "VeriTile.Bench.TritonBenchG.MatmulDequantInt4.Body.dequantizeKernel", unpackInt4Entry),
   ("rms_rbe_matmul_rotary", "VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel", standaloneRbeEntry),
   ("bmm_chunk_fwd_clear_upper", "VeriTile.Bench.Repairs.BmmChunkFwd.clearUpperKernel", clearUpperEntry),
   ("bmm_chunk_fwd", "VeriTile.Bench.Repairs.BmmChunkFwd.originalKernel", bmmChunkFwdEntry),
   ("bmm_chunk_bwd", "VeriTile.Bench.Repairs.BmmChunkBwd.Kernels.sourceKernel", bmmChunkBwdEntry),
   ("triton_conv2d_fwd", "VeriTile.Bench.Repairs.Conv2d.Pasted.originalKernel", conv2dEntry),
   ("dequantize_matmul", "VeriTile.Bench.Repairs.DequantizeMatmul.TypedSource.dequantizeKernel",
    dequantizeMatmulEntry),
   ("fp4_to_bf16", "VeriTile.Bench.Repairs.Fp4ToBf16.Pasted.originalKernel", fp4ToBf16Entry),
   ("bgmv_expand_slice", "VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.Pasted.originalKernel",
    bgmvExpandSliceEntry),
   ("bgmv_shrink_kernel", "VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Pasted.originalKernel",
    bgmvShrinkEntry),
   ("lora_expand_gemv", "VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel", loraExpandGemvEntry),
   ("sgmv_expand_slice", "VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel",
    sgmvExpandSliceEntry),
   ("matmul_tma", "VeriTile.Bench.TritonBenchG.MatmulTma.FPValue.typedKernel", matmulTmaEntry)]

end VeriTile.Interp.Run.FamilyB1
