/- Family A1 (elementwise, activation, sampling) interpreter registry for I10.2 (#131).
Each runnable A1 task from VeriTileBench@39f6669c binds its reflected source mirror
directly to its Lean declaration via `bind_bench%`. Tasks inside the source-rounded
fragment run on `source-rounded` with an explicit admission probe; the remaining
runnable tasks run on `binary64`. -/
import tests.interp.TensorExamples
import bench.tritonbench_g.add_example.Kernels
import bench.tritonbench_g.add_value.Kernels
import bench.tritonbench_g.apply_penalty.Kernels
import bench.tritonbench_g.cosine_compute.Kernels
import bench.tritonbench_g.dropout_triton.Kernels
import bench.tritonbench_g.fifth_order_sph_harmonics.Kernels
import bench.tritonbench_g.fused_activation.Kernels
import bench.tritonbench_g.geglu_tanh_triton.Kernels
import bench.tritonbench_g.isfinite_kernel.Kernels
import bench.tritonbench_g.masked_add_cuda.Kernels
import bench.tritonbench_g.pow_scalar_tensor.Kernels
import bench.tritonbench_g.relu_strided_buffer.Kernels
import bench.tritonbench_g.relu_triton_kernel.Kernels
import bench.tritonbench_g.seeded_dropout.Kernels
import bench.tritonbench_g.sin_computation.Kernels
import bench.tritonbench_g.sin_kernel.Kernels
import bench.tritonbench_g.square_matrix.Kernels
import bench.tritonbench_g.swiglu_backward.Kernels
import bench.tritonbench_g.swiglu_fwd.Kernels
import bench.tritonbench_g.swiglu_triton.Kernels
import bench.tritonbench_g.triton_mul2.Kernels
import bench.tritonbench_g.uniform_sampling.Kernels
import bench.tritonbench_g.vector_addition.Kernels
import bench.tritonbench_g.vector_addition_custom.Kernels

namespace VeriTile.Interp.Run

open Lean Elab Term in
/-- Apply a file-runner binder to a reflected `VeriTile.Bench.Repairs.*` wrapper's
mirror and retain the exact source declaration name for machine-readable checking. -/
elab "bind_bench% " wrapper:ident " => " binder:term : term => do
  let name ← realizeGlobalConstNoOverloadWithInfo wrapper
  let info ← getConstInfo name
  let some body := info.value? | throwErrorAt wrapper "expected a defined benchmark wrapper"
  let rec head : Expr → Expr
    | .lam _ _ e _ | .mdata _ e => head e
    | e => e.getAppFn
  let .const source _ := head body | throwErrorAt wrapper "expected a direct benchmark kernel application"
  unless (`VeriTile.Bench.Repairs).isPrefixOf source do
    throwErrorAt wrapper "expected a VeriTile.Bench.Repairs kernel, found {source}"
  let mirror := mkIdentFrom wrapper (name ++ `mirror)
  let text := Syntax.mkStrLit source.toString
  elabTerm (← `(ExampleBinding.mk $text ($binder $mirror))) none

end VeriTile.Interp.Run

namespace VeriTile.Interp.Run.Examples.FamilyA1
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Interp.Run VeriTile.Bench.Repairs

/-! ### Reflected wrappers for all 24 runnable Family A1 kernels -/

def w_add_example (n b : Nat) :=
  AddExample.Contiguous.add_kernel "in_ptr0" "in_ptr1" "out_ptr" n b

def w_add_value (n b : Nat) :=
  AddValue.Contiguous.sourceKernel "x_ptr" "output_ptr" n b

def w_apply_penalty (sb ss b : Nat) :=
  ApplyPenalty.sourceKernel "Logits" "presence_penalty" "freqency_penalty"
    "repetition_penalty" "p_token_ids" "p_token_counts" "p_cumsum_seq_len" sb ss b

def w_cosine_compute (n b : Nat) :=
  CosineCompute.sourceKernel "a" "b" n b

def w_dropout_triton (n b : Nat) (p : ℝ) :=
  DropoutTriton.quotedOriginalKernel .fp32 .int32 "x_ptr" "x_keep_ptr" "output_ptr" n b p

def w_fifth_order_sph_harmonics (b cN oN colOff oStride : Nat) :=
  FifthOrderSphHarmonics.forwardPastedKernel "coord_ptr" "output_ptr" b cN oN colOff oStride

def w_fused_activation (nw xn b : Nat) (mult : ℝ) (useSig : Bool) :=
  FusedActivation.sourceKernel "x_ptr" "bias_ptr" "in_ptr" nw xn b mult useSig

def w_geglu_tanh_triton (n b : Nat) :=
  GegluTanhTriton.forwardKernel "a" "b" "c" n b

def w_isfinite_kernel (inS outS : Int) (n b : Nat) (inOff outOff : Int) :=
  IsfiniteKernel.sourceKernel .single "in0_ptr" "out0_ptr" inS outS n b inOff outOff

def w_masked_add_cuda (n : Nat) (alpha : ℝ) (b : Nat) :=
  MaskedAddCuda.sourceKernel .int32 "grad_ptr" "p_ptr" "p_mask_ptr" n alpha b

def w_pow_scalar_tensor (val0 : ℝ) (ib ob is0 os0 : Int)
    (s0 nt tpc ts0 : Nat) (otc : Bool) :=
  PowScalarTensor.Checked.originalKernel val0 "in0_ptr" "out0_ptr" ib ob is0 os0 s0 nt tpc ts0 otc

def w_relu_strided_buffer (ib ob is0 os0 : Int) (s0 nt tpc ts0 : Nat) (otc : Bool) :=
  ReluStridedBuffer.originalKernel "in0_ptr" "out0_ptr" ib ob is0 os0 s0 nt tpc ts0 otc

def w_relu_triton_kernel (n b : Nat) :=
  ReluTritonKernel.sourceKernel "x_ptr" "out_ptr" 0 0 1 n b

def w_seeded_dropout (n : Nat) (seed : Int) (b : Nat) (hb : Random.ArangeSizeDomain b) :=
  SeededDropout.runtimeKernel .fp32 "x_ptr" "output_ptr" n (.i32 seed) b hb

def w_sin_computation (n b : Nat) :=
  SinComputation.Contiguous.sourceKernel "in_ptr0" "out_ptr" n b

def w_sin_kernel (n b : Nat) :=
  SinKernel.sourceKernel "x_ptr" "output_ptr" n b

def w_square_matrix (cols b inStride outStride : Nat) :=
  SquareMatrix.fp32Kernel cols b inStride outStride "output_ptr" "input_ptr"

def w_swiglu_backward (sx sy sd so sdx sdy cols b : Nat) (recomp : Bool) :=
  SwigluBackward.sourceKernel "X" "Y" "DOUT" "OUT" "DX" "DY" sx sy sd so sdx sdy cols b recomp

def w_swiglu_fwd (sx sy so cols b : Nat) :=
  SwigluFwd.sourceKernel "X" "Y" "OUT" sx sy so cols b

def w_swiglu_triton (stride cols b : Nat) :=
  SwigluTriton.forwardKernel "a_ptr" "b_ptr" "c_ptr" stride cols b

def w_triton_mul2 (n b : Nat) :=
  TritonMul2.sourceKernel "in_ptr0" "out_ptr" n b

def w_uniform_sampling (n : Nat) (seed off : Int) (lo hi : Float32Bits)
    (b : Nat) (hb : Random.ArangeSizeDomain b) :=
  UniformSampling.runtimeKernel "out_ptr" n seed off lo hi b hb

def w_vector_addition (n b : Nat) :=
  VectorAddition.Contiguous.add_kernel "x_ptr" "y_ptr" "output_ptr" n b

def w_vector_addition_custom (n b : Nat) :=
  VectorAdditionCustom.Contiguous.add_kernel "A" "B" "C" n b

def w_fifth_order_sph_harmonics_bwd (b cN oN colOff oStride uRS uCS : Nat) :=
  FifthOrderSphHarmonics.backwardPastedKernel "coord_ptr" "coord_grad_ptr" "sph_grad_ptr"
    b cN oN colOff oStride uRS uCS

def w_geglu_tanh_triton_bwd (n b : Nat) :=
  GegluTanhTriton.backwardKernel "dc" "a" "b" n b

def w_swiglu_triton_bwd (stride cols b : Nat) :=
  SwigluTriton.backwardKernel "dc_ptr" "a_ptr" "b_ptr" stride cols b

def w_triton_mul2_inplace (n b : Nat) :=
  TritonMul2.inplaceSourceKernel "ptr" n b

reflect_kernel w_add_example
reflect_kernel w_add_value
reflect_kernel w_apply_penalty
reflect_kernel w_cosine_compute
reflect_kernel w_dropout_triton
reflect_kernel w_fifth_order_sph_harmonics
reflect_kernel w_fused_activation
reflect_kernel w_geglu_tanh_triton
reflect_kernel w_isfinite_kernel
reflect_kernel w_masked_add_cuda
reflect_kernel w_pow_scalar_tensor
reflect_kernel w_relu_strided_buffer
reflect_kernel w_relu_triton_kernel
reflect_kernel w_seeded_dropout
reflect_kernel w_sin_computation
reflect_kernel w_sin_kernel
reflect_kernel w_square_matrix
reflect_kernel w_swiglu_backward
reflect_kernel w_swiglu_fwd
reflect_kernel w_swiglu_triton
reflect_kernel w_triton_mul2
reflect_kernel w_uniform_sampling
reflect_kernel w_vector_addition
reflect_kernel w_vector_addition_custom
reflect_kernel w_fifth_order_sph_harmonics_bwd
reflect_kernel w_geglu_tanh_triton_bwd
reflect_kernel w_swiglu_triton_bwd
reflect_kernel w_triton_mul2_inplace

/-! ### Local typed-file execution helpers (FP32/FP64/int32/int64/bool, in-place readback) -/

private structure OutPort where
  name : RegionName
  dtype : DType
  shape : List Nat
  rowStride : Option Nat := none
  inPlace : Bool := Bool.false

private def OutPort.offset (port : OutPort) (logical : Nat) : Nat :=
  match port.rowStride, port.shape with
  | some stride, [_, cols] => logical / cols * stride + logical % cols
  | _, _ => logical

private def OutPort.contains (port : OutPort) (physical : Nat) : Bool :=
  match port.rowStride, port.shape with
  | some stride, [rows, cols] => physical / stride < rows && physical % stride < cols
  | _, _ => physical < elementCount port.shape

private def readRawBits (t : Tensor) (i : Nat) : Nat :=
  let w := t.dtype.width
  (t.data.extract (i * w) ((i + 1) * w)).data.foldr (fun b n => 256 * n + b.toNat) 0

private def decodeCell (typedFloat : Bool) (t : Tensor) (i : Nat) : FP.Structural.Cell Float :=
  let bits := readRawBits t i
  match t.dtype with
  | .fp32 =>
    let v := (Float32.ofBits bits.toUInt32).toFloat
    if typedFloat then .mk .fp32 v else .mk .real v
  | .fp64 => .mk .real (Float.ofBits bits.toUInt64)
  | .int32 =>
    let signed : Int := if bits < 2^31 then Int.ofNat bits else Int.ofNat bits - (2^32 : Int)
    .mk .int signed
  | .int64 =>
    let signed : Int := if bits < 2^63 then Int.ofNat bits else Int.ofNat bits - (2^64 : Int)
    .mk .int signed
  | .bool => .mk .bool (bits != 0)
  | _ => .mk .real Float.nan

private def inputDTypeSupported : DType → Bool
  | .fp32 | .fp64 | .int32 | .int64 | .bool => Bool.true
  | _ => Bool.false

private def encodePort (initial : State Float) (s : State Float) (port : OutPort) : Except String Tensor := do
  let mut bytes := ByteArray.empty
  for i in [:elementCount port.shape] do
    let phys := port.offset i
    let cell ← match s.cells[(port.name, phys)]? with
      | some c => pure c
      | none =>
        if port.inPlace then pure (initial.init port.name phys)
        else throw s!"missing write to {port.name.name}[{i}]"
    let bits ← match cell, port.dtype with
      | .mk .real x, .fp32 | .mk .fp32 x, .fp32 => pure x.toFloat32.toBits.toNat
      | .mk .real x, .fp64 => pure x.toBits.toNat
      | .mk .bf16 x, .bf16 => pure (Binary64.bf16Bits x)
      | .mk .bool b, .bool => pure (if b then 1 else 0)
      | .mk .int z, .int32 => pure (BitVec.ofInt 32 z).toNat
      | _, _ => throw s!"unexpected store dtype at {port.name.name}[{i}]"
    for j in [:port.dtype.width] do bytes := bytes.push (bits >>> (8 * j)).toUInt8
  return ⟨port.dtype, port.shape, bytes⟩

private def runA1 (sourceRounded : Bool) (dims : List Nat) (k : QKernel)
    (inputs : List (RegionName × Tensor)) (outputs : List OutPort)
    (initRegs : State Float → State Float := id)
    (typedFloatInputs : Bool := Bool.false) : Except String (List Tensor) := do
  unless inputs.all (fun (_, t) => inputDTypeSupported t.dtype) do
    throw "unsupported input tensor dtype"
  let baseInitial : State Float := {
    init := fun region i => Id.run do
      let some t := inputs.lookup region | return .mk .real Float.nan
      if i ≥ elementCount t.shape then return .mk .real Float.nan
      return decodeCell typedFloatInputs t i
    pids := fun _ => 0, numPids := fun _ => 1
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let initial := initRegs baseInitial
  let s ← if sourceRounded then Binary64.runSourceRoundedGrid k dims initial
    else do
      let some st := runGrid Binary64.algebra k dims initial | throw "kernel execution failed"
      pure st
  for ((region, i), _) in s.cells.toList do
    let some port := outputs.find? (·.name == region) |
      throw s!"write to undeclared output {region.name}"
    unless port.contains i do throw s!"write outside {region.name} at {i}"
  outputs.mapM (encodePort initial s)

private def intSetting (values : List (String × ℚ)) (key : String) : Except String Int := do
  let q ← setting values key
  unless q.den == 1 do throw s!"{key} must be an integer"
  return q.num

private def boolFlagSetting (values : List (String × ℚ)) (key : String) : Except String Bool := do
  let n ← naturalSetting values key
  match n with
  | 0 => pure Bool.false
  | 1 => pure Bool.true
  | _ => throw s!"{key} must be 0 or 1"

private def fp32BitsSetting (values : List (String × ℚ)) (key : String) : Except String Float32Bits := do
  let q ← setting values key
  let rounded := FP.round .fp32 .ieeeValue q
  unless rounded.toRat?.isSome do throw s!"{key} is outside the finite FP32 range"
  return ⟨BitVec.ofNat 32 rounded.raw⟩

private def fp32ConstSetting (settings : Settings) (key : String) : Except String ℚ := do
  let rounded := FP.round .fp32 .ieeeValue (← setting settings.constants key)
  let some q := rounded.toRat? | throw s!"{key} is outside the finite FP32 range"
  return q

private def gridXY (grid : List Nat) : Except String (Nat × Nat) := do
  match grid with
  | [x, y] =>
    unless x > 0 && y > 0 do throw "expected a positive two-dimensional grid"
    return (x, y)
  | [x, y, z] =>
    unless x > 0 && y > 0 && z == 1 do throw "expected a positive two-dimensional grid"
    return (x, y)
  | _ => throw "expected a two-dimensional grid"

private def arangeDomainProof (n : Nat) : Except String (PLift (Random.ArangeSizeDomain n)) :=
  if h1 : 0 < n then
    if h2 : n ≤ 1048576 then
      let k := Nat.log2 n
      if h3 : n = 2 ^ k then .ok ⟨⟨h1, h2, k, h3⟩⟩
      else .error s!"block size {n} must be a power of two"
    else .error s!"block size {n} exceeds 1048576"
  else .error "block size must be positive"

/-! ### Reusable binders for common 1D elementwise patterns -/

private def unaryVecEntry (inPort outPort : RegionName)
    (nKey bKey : String) (bConstexpr : Bool) (nConstexpr : Bool := Bool.false)
    (sourceRounded : Bool := Bool.true)
    (kernel : Nat → Nat → QKernel) : FileEntry where
  inputs := [inPort]
  outputs := [outPort]
  carrier := if sourceRounded then "source-rounded" else "binary64"
  sourceRoundedProbe := if sourceRounded then some (kernel 5 4) else none
  run cfg dims ts := do
    let ceKeys := (if nConstexpr then [nKey] else []) ++ (if bConstexpr then [bKey] else [])
    let scKeys := (if nConstexpr then [] else [nKey]) ++ (if bConstexpr then [] else [bKey])
    cfg.check ceKeys scKeys
    let n ← naturalSetting (if nConstexpr then cfg.constants else cfg.scalars) nKey
    let b ← naturalSetting (if bConstexpr then cfg.constants else cfg.scalars) bKey
    let g ← gridX dims
    unless n > 0 && b > 0 && g == (n + b - 1) / b do
      throw s!"expected nonempty vector and grid X = ceil({nKey}/{bKey})"
    let [x] := ts | throw "expected one input vector"
    checkInput x .fp32 [n]
    runA1 sourceRounded dims (kernel n b) [(inPort, x)] [⟨outPort, .fp32, [n], none, Bool.false⟩]

private def binaryVecEntry (aPort bPort outPort : RegionName)
    (nKey blkKey : String) (blkConstexpr : Bool) (nConstexpr : Bool := Bool.false)
    (sourceRounded : Bool := Bool.true)
    (kernel : Nat → Nat → QKernel) : FileEntry where
  inputs := [aPort, bPort]
  outputs := [outPort]
  carrier := if sourceRounded then "source-rounded" else "binary64"
  sourceRoundedProbe := if sourceRounded then some (kernel 5 4) else none
  run cfg dims ts := do
    let ceKeys := (if nConstexpr then [nKey] else []) ++ (if blkConstexpr then [blkKey] else [])
    let scKeys := (if nConstexpr then [] else [nKey]) ++ (if blkConstexpr then [] else [blkKey])
    cfg.check ceKeys scKeys
    let n ← naturalSetting (if nConstexpr then cfg.constants else cfg.scalars) nKey
    let b ← naturalSetting (if blkConstexpr then cfg.constants else cfg.scalars) blkKey
    let g ← gridX dims
    unless n > 0 && b > 0 && g == (n + b - 1) / b do
      throw s!"expected nonempty vectors and grid X = ceil({nKey}/{blkKey})"
    let [x, y] := ts | throw "expected two input vectors"
    checkInput x .fp32 [n]
    checkInput y .fp32 [n]
    runA1 sourceRounded dims (kernel n b) [(aPort, x), (bPort, y)] [⟨outPort, .fp32, [n], none, Bool.false⟩]

/-! ### Per-task binders for specialized A1 kernels -/

private def applyPenaltyEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["Logits", "presence_penalty", "freqency_penalty", "repetition_penalty",
    "p_token_ids", "p_token_counts", "p_cumsum_seq_len"]
  outputs := ["Logits"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_P"] ["stride_logit_b", "stride_logit_s"]
    let sb ← naturalSetting cfg.scalars "stride_logit_b"
    let ss ← naturalSetting cfg.scalars "stride_logit_s"
    let bp ← naturalSetting cfg.constants "BLOCK_P"
    let batch ← gridX dims
    unless ss == 1 && sb > 0 && bp > 0 do
      throw "apply_penalty requires stride_logit_s = 1 and positive stride_logit_b, BLOCK_P"
    let [logits, pres, freq, rep, tids, tcnt, csum] := ts | throw "expected 7 inputs"
    checkInput logits .fp32 [batch, sb]
    checkInput pres .fp32 [batch]
    checkInput freq .fp32 [batch]
    checkInput rep .fp32 [batch]
    let [numTokens] := tids.shape | throw "p_token_ids must be 1D"
    checkInput tids .int32 [numTokens]
    checkInput tcnt .int32 [numTokens]
    checkInput csum .int32 [batch + 1]
    runA1 Bool.false dims (kernel sb ss bp)
      [("Logits", logits), ("presence_penalty", pres), ("freqency_penalty", freq),
       ("repetition_penalty", rep), ("p_token_ids", tids), ("p_token_counts", tcnt),
       ("p_cumsum_seq_len", csum)]
      [⟨"Logits", .fp32, [batch, sb], none, Bool.true⟩]

private def dropoutEntry (kernel : Nat → Nat → ℚ → QKernel) : FileEntry where
  inputs := ["x_ptr", "x_keep_ptr"]
  outputs := ["output_ptr"]
  carrier := "source-rounded"
  sourceRoundedProbe := some (kernel 5 4 (1 / 2))
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"] ["n_elements", "p"]
    let n ← naturalSetting cfg.scalars "n_elements"
    let p ← fp32Setting cfg "p"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let g ← gridX dims
    unless n > 0 && b > 0 && g == (n + b - 1) / b do
      throw "dropout_triton expects nonempty vectors and grid X = ceil(n_elements/BLOCK_SIZE)"
    let [x, keep] := ts | throw "expected x_ptr and x_keep_ptr"
    checkInput x .fp32 [n]
    checkInput keep .int32 [n]
    runA1 Bool.true dims (kernel n b p) [("x_ptr", x), ("x_keep_ptr", keep)]
      [⟨"output_ptr", .fp32, [n], none, Bool.false⟩]

private def fifthOrderEntry (kernel : Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["coord_ptr"]
  outputs := ["output_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["block_size", "coord_numel", "output_numel", "col_offset", "output_stride"] []
    let b ← naturalSetting cfg.constants "block_size"
    let cN ← naturalSetting cfg.constants "coord_numel"
    let oN ← naturalSetting cfg.constants "output_numel"
    let colOff ← naturalSetting cfg.constants "col_offset"
    let oStride ← naturalSetting cfg.constants "output_stride"
    let g ← gridX dims
    unless b > 0 && cN > 0 && cN % 3 == 0 && colOff == 0 && oStride == 11 do
      throw "fifth_order_sph_harmonics expects coord_numel = 3*N, col_offset = 0, output_stride = 11"
    let rows := cN / 3
    unless oN == rows * 11 && g == (rows + b - 1) / b do
      throw "fifth_order_sph_harmonics expects output_numel = 11*N and grid X = ceil(N/block_size)"
    let [coord] := ts | throw "expected coord_ptr"
    checkInput coord .fp32 [rows, 3]
    runA1 Bool.false dims (kernel b cN oN colOff oStride) [("coord_ptr", coord)]
      [⟨"output_ptr", .fp32, [rows, 11], none, Bool.false⟩]

private def fusedActivationEntry (kernel : Nat → Nat → Nat → ℚ → Bool → QKernel) : FileEntry where
  inputs := ["x_ptr", "bias_ptr", "in_ptr"]
  outputs := ["x_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["num_weights", "xnumel", "multiplier", "activation", "BLOCK_SIZE"] []
    let nw ← naturalSetting cfg.constants "num_weights"
    let xn ← naturalSetting cfg.constants "xnumel"
    let mult ← fp32ConstSetting cfg "multiplier"
    let useSig ← boolFlagSetting cfg.constants "activation"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let g ← gridX dims
    unless nw > 0 && xn > 0 && b > 0 && g == (xn + b - 1) / b do
      throw "fused_activation expects positive num_weights, xnumel, BLOCK_SIZE and grid X = ceil(xnumel/BLOCK_SIZE)"
    let [x, bias, inp] := ts | throw "expected x_ptr, bias_ptr, in_ptr"
    checkInput x .fp32 [xn]
    checkInput bias .fp32 [nw]
    checkInput inp .fp32 [xn]
    runA1 Bool.false dims (kernel nw xn b mult useSig)
      [("x_ptr", x), ("bias_ptr", bias), ("in_ptr", inp)]
      [⟨"x_ptr", .fp32, [xn], none, Bool.true⟩]

private def isfiniteEntry (kernel : Int → Int → Nat → Nat → Int → Int → QKernel) : FileEntry where
  inputs := ["in0_ptr"]
  outputs := ["out0_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"] ["in0_stride", "out0_stride", "n"]
    let inS ← intSetting cfg.scalars "in0_stride"
    let outS ← intSetting cfg.scalars "out0_stride"
    let n ← naturalSetting cfg.scalars "n"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let g ← gridX dims
    unless inS == 1 && outS == 1 && n > 0 && b > 0 && g == (n + b - 1) / b do
      throw "isfinite_kernel expects unit strides, nonempty vector, and grid X = ceil(n/BLOCK_SIZE)"
    let [x] := ts | throw "expected in0_ptr"
    checkInput x .fp32 [n]
    runA1 Bool.false dims (kernel inS outS n b 0 0) [("in0_ptr", x)]
      [⟨"out0_ptr", .bool, [n], none, Bool.false⟩]

private def maskedAddEntry (kernel : Nat → ℚ → Nat → QKernel) : FileEntry where
  inputs := ["grad_ptr", "p_ptr", "p_mask_ptr"]
  outputs := ["grad_ptr"]
  carrier := "source-rounded"
  sourceRoundedProbe := some (kernel 5 (1 / 2) 4)
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"] ["n_elements", "alpha"]
    let n ← naturalSetting cfg.scalars "n_elements"
    let alpha ← fp32Setting cfg "alpha"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let g ← gridX dims
    unless n > 0 && b > 0 && g == (n + b - 1) / b do
      throw "masked_add_cuda expects nonempty vectors and grid X = ceil(n_elements/BLOCK_SIZE)"
    let [grad, p, mask] := ts | throw "expected grad_ptr, p_ptr, p_mask_ptr"
    checkInput grad .fp32 [n]
    checkInput p .fp32 [n]
    checkInput mask .int32 [n]
    runA1 Bool.true dims (kernel n alpha b) [("grad_ptr", grad), ("p_ptr", p), ("p_mask_ptr", mask)]
      [⟨"grad_ptr", .fp32, [n], none, Bool.true⟩]

private def powScalarTensorEntry
    (kernel : ℚ → Int → Int → Int → Int → Nat → Nat → Nat → Nat → Bool → QKernel) : FileEntry where
  inputs := ["in0_ptr"]
  outputs := ["out0_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["in0_stride_order0", "out0_stride_order0", "tile_size0", "one_tile_per_cta"]
      ["val0", "in0_stride0", "out0_stride0", "s0", "num_tasks", "tiles_per_cta"]
    let val0 ← fp32Setting cfg "val0"
    let is0 ← intSetting cfg.scalars "in0_stride0"
    let os0 ← intSetting cfg.scalars "out0_stride0"
    let s0 ← naturalSetting cfg.scalars "s0"
    let nt ← naturalSetting cfg.scalars "num_tasks"
    let tpc ← naturalSetting cfg.scalars "tiles_per_cta"
    let inOrd ← naturalSetting cfg.constants "in0_stride_order0"
    let outOrd ← naturalSetting cfg.constants "out0_stride_order0"
    let ts0 ← naturalSetting cfg.constants "tile_size0"
    let otc ← boolFlagSetting cfg.constants "one_tile_per_cta"
    let g ← gridX dims
    unless inOrd == 0 && outOrd == 0 && is0 == 1 && os0 == 1 && s0 > 0 && ts0 > 0 && tpc > 0 do
      throw "pow_scalar_tensor expects rank-1 unit-stride contiguous layout"
    let tiles := (s0 + ts0 - 1) / ts0
    unless nt == tiles && ((otc && g == tiles) || (!otc && g * tpc ≥ tiles)) do
      throw "pow_scalar_tensor grid must cover all num_tasks tiles"
    let [x] := ts | throw "expected in0_ptr"
    checkInput x .fp32 [s0]
    runA1 Bool.false dims (kernel val0 0 0 is0 os0 s0 nt tpc ts0 otc) [("in0_ptr", x)]
      [⟨"out0_ptr", .fp32, [s0], none, Bool.false⟩] id Bool.true

private def reluStridedEntry
    (kernel : Int → Int → Int → Int → Nat → Nat → Nat → Nat → Bool → QKernel) : FileEntry where
  inputs := ["in0_ptr"]
  outputs := ["out0_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["in0_stride_order0", "out0_stride_order0", "tile_size0", "one_tile_per_cta"]
      ["in0_stride0", "out0_stride0", "s0", "num_tasks", "tiles_per_cta"]
    let is0 ← intSetting cfg.scalars "in0_stride0"
    let os0 ← intSetting cfg.scalars "out0_stride0"
    let s0 ← naturalSetting cfg.scalars "s0"
    let nt ← naturalSetting cfg.scalars "num_tasks"
    let tpc ← naturalSetting cfg.scalars "tiles_per_cta"
    let inOrd ← naturalSetting cfg.constants "in0_stride_order0"
    let outOrd ← naturalSetting cfg.constants "out0_stride_order0"
    let ts0 ← naturalSetting cfg.constants "tile_size0"
    let otc ← boolFlagSetting cfg.constants "one_tile_per_cta"
    let g ← gridX dims
    unless inOrd == 0 && outOrd == 0 && is0 == 1 && os0 == 1 && s0 > 0 && ts0 > 0 && tpc > 0 do
      throw "relu_strided_buffer expects rank-1 unit-stride contiguous layout"
    let tiles := (s0 + ts0 - 1) / ts0
    unless nt == tiles && ((otc && g == tiles) || (!otc && g * tpc ≥ tiles)) do
      throw "relu_strided_buffer grid must cover all num_tasks tiles"
    let [x] := ts | throw "expected in0_ptr"
    checkInput x .fp32 [s0]
    runA1 Bool.false dims (kernel 0 0 is0 os0 s0 nt tpc ts0 otc) [("in0_ptr", x)]
      [⟨"out0_ptr", .fp32, [s0], none, Bool.false⟩] id Bool.true

private def seededDropoutEntry
    (kernel : Nat → Int → (b : Nat) → Random.ArangeSizeDomain b → QKernel) : FileEntry where
  inputs := ["x_ptr"]
  outputs := ["output_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"] ["n_elements", "p", "seed"]
    let n ← naturalSetting cfg.scalars "n_elements"
    let pBits ← fp32BitsSetting cfg.scalars "p"
    let pVal : Float := (Float32.ofBits pBits.bits.toNat.toUInt32).toFloat
    let seed ← intSetting cfg.scalars "seed"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let g ← gridX dims
    let ⟨hb⟩ ← arangeDomainProof b
    unless n > 0 && g == (n + b - 1) / b do
      throw "seeded_dropout expects nonempty vector and grid X = ceil(n_elements/BLOCK_SIZE)"
    let [x] := ts | throw "expected x_ptr"
    checkInput x .fp32 [n]
    runA1 Bool.false dims (kernel n seed b hb) [("x_ptr", x)]
      [⟨"output_ptr", .fp32, [n], none, Bool.false⟩]
      (fun st => st.setReg "p" .real [] (fun _ => pVal))

private def squareMatrixEntry (kernel : Nat → Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["input_ptr"]
  outputs := ["output_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"] ["input_row_stride", "output_row_stride", "n_cols"]
    let inStride ← naturalSetting cfg.scalars "input_row_stride"
    let outStride ← naturalSetting cfg.scalars "output_row_stride"
    let cols ← naturalSetting cfg.scalars "n_cols"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let rows ← gridX dims
    unless cols > 0 && b ≥ cols && inStride ≥ cols && outStride ≥ cols do
      throw "square_matrix expects BLOCK_SIZE >= n_cols and strides >= n_cols"
    let [x] := ts | throw "expected input_ptr"
    checkInput x .fp32 [rows, inStride]
    runA1 Bool.false dims (kernel cols b inStride outStride) [("input_ptr", x)]
      [⟨"output_ptr", .fp32, [rows, cols], some outStride, Bool.false⟩]

private def swigluBackwardEntry
    (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Bool → QKernel) : FileEntry where
  inputs := ["X", "Y", "DOUT"]
  outputs := ["OUT", "DX", "DY"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_N", "RECOMPUTE_OUTPUT"]
      ["stride_x_row", "stride_y_row", "stride_dout_row",
       "stride_out_row", "stride_dx_row", "stride_dy_row", "ncols"]
    let sx ← naturalSetting cfg.scalars "stride_x_row"
    let sy ← naturalSetting cfg.scalars "stride_y_row"
    let sd ← naturalSetting cfg.scalars "stride_dout_row"
    let so ← naturalSetting cfg.scalars "stride_out_row"
    let sdx ← naturalSetting cfg.scalars "stride_dx_row"
    let sdy ← naturalSetting cfg.scalars "stride_dy_row"
    let cols ← naturalSetting cfg.scalars "ncols"
    let b ← naturalSetting cfg.constants "BLOCK_N"
    let recomp ← boolFlagSetting cfg.constants "RECOMPUTE_OUTPUT"
    let (rows, colBlocks) ← gridXY dims
    unless recomp && cols > 0 && b > 0 && colBlocks == (cols + b - 1) / b do
      throw "swiglu_backward expects RECOMPUTE_OUTPUT=1 and 2D grid [rows, ceil(ncols/BLOCK_N)]"
    unless sx == cols && sy == cols && sd == cols && so == cols && sdx == cols && sdy == cols do
      throw "swiglu_backward expects contiguous row strides equal to ncols"
    let [x, y, dout] := ts | throw "expected X, Y, DOUT"
    for t in [x, y, dout] do checkInput t .fp32 [rows, cols]
    runA1 Bool.false dims (kernel sx sy sd so sdx sdy cols b recomp)
      [("X", x), ("Y", y), ("DOUT", dout)]
      [⟨"OUT", .fp32, [rows, cols], none, Bool.false⟩,
       ⟨"DX", .fp32, [rows, cols], none, Bool.false⟩,
       ⟨"DY", .fp32, [rows, cols], none, Bool.false⟩]

private def swigluFwdEntry (kernel : Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["X", "Y"]
  outputs := ["OUT"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_N"] ["stride_x_row", "stride_y_row", "stride_out_row", "ncols"]
    let sx ← naturalSetting cfg.scalars "stride_x_row"
    let sy ← naturalSetting cfg.scalars "stride_y_row"
    let so ← naturalSetting cfg.scalars "stride_out_row"
    let cols ← naturalSetting cfg.scalars "ncols"
    let b ← naturalSetting cfg.constants "BLOCK_N"
    let (rows, colBlocks) ← gridXY dims
    unless cols > 0 && b > 0 && colBlocks == (cols + b - 1) / b && sx ≥ cols && sy ≥ cols && so ≥ cols do
      throw "swiglu_fwd expects 2D grid [rows, ceil(ncols/BLOCK_N)] and strides >= ncols"
    let [x, y] := ts | throw "expected X and Y"
    checkInput x .fp32 [rows, sx]
    checkInput y .fp32 [rows, sy]
    runA1 Bool.false dims (kernel sx sy so cols b) [("X", x), ("Y", y)]
      [⟨"OUT", .fp32, [rows, cols], some so, Bool.false⟩]

private def swigluTritonEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["a_ptr", "b_ptr"]
  outputs := ["c_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["n_cols", "BLOCK_SIZE"] ["stride"]
    let stride ← naturalSetting cfg.scalars "stride"
    let cols ← naturalSetting cfg.constants "n_cols"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let rows ← gridX dims
    unless cols > 0 && b ≥ cols && stride ≥ cols do
      throw "swiglu_triton expects BLOCK_SIZE >= n_cols and stride >= n_cols"
    let [a, bT] := ts | throw "expected a_ptr and b_ptr"
    checkInput a .fp32 [rows, stride]
    checkInput bT .fp32 [rows, stride]
    runA1 Bool.false dims (kernel stride cols b) [("a_ptr", a), ("b_ptr", bT)]
      [⟨"c_ptr", .fp32, [rows, cols], some stride, Bool.false⟩]

private def uniformSamplingEntry
    (kernel : Nat → Int → Int → Float32Bits → Float32Bits → (b : Nat) → Random.ArangeSizeDomain b → QKernel) :
    FileEntry where
  inputs := []
  outputs := ["out_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK"] ["N", "philox_seed", "philox_offset", "from_", "to"]
    let n ← naturalSetting cfg.scalars "N"
    let seed ← intSetting cfg.scalars "philox_seed"
    let off ← intSetting cfg.scalars "philox_offset"
    let lo ← fp32BitsSetting cfg.scalars "from_"
    let hi ← fp32BitsSetting cfg.scalars "to"
    let b ← naturalSetting cfg.constants "BLOCK"
    let g ← gridX dims
    let ⟨hb⟩ ← arangeDomainProof b
    unless n > 0 && g == (n + 4 * b - 1) / (4 * b) && ts.isEmpty do
      throw "uniform_sampling expects 0 input buffers, N > 0, and grid X = ceil(N/(4*BLOCK))"
    runA1 Bool.false dims (kernel n seed off lo hi b hb) []
      [⟨"out_ptr", .fp32, [n], none, Bool.false⟩]

private def fifthOrderBwdEntry
    (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["coord_ptr", "coord_grad_ptr", "sph_grad_ptr"]
  outputs := ["coord_grad_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["block_size", "coord_numel", "output_numel", "col_offset", "output_stride"]
      ["upstream_row_stride", "upstream_col_stride"]
    let b ← naturalSetting cfg.constants "block_size"
    let cN ← naturalSetting cfg.constants "coord_numel"
    let oN ← naturalSetting cfg.constants "output_numel"
    let colOff ← naturalSetting cfg.constants "col_offset"
    let oStride ← naturalSetting cfg.constants "output_stride"
    let uRS ← naturalSetting cfg.scalars "upstream_row_stride"
    let uCS ← naturalSetting cfg.scalars "upstream_col_stride"
    let g ← gridX dims
    unless b > 0 && cN > 0 && cN % 3 == 0 && colOff == 0 && oStride == 11 && uRS == 11 && uCS == 1 do
      throw "fifth_order_sph_harmonics_bwd expects contiguous 3-coord / 11-sph layout"
    let rows := cN / 3
    unless oN == rows * 11 && g == (rows + b - 1) / b do
      throw "fifth_order_sph_harmonics_bwd expects output_numel = 11*N and grid X = ceil(N/block_size)"
    let [coord, cgrad, sgrad] := ts | throw "expected coord_ptr, coord_grad_ptr, sph_grad_ptr"
    checkInput coord .fp32 [rows, 3]
    checkInput cgrad .fp32 [rows, 3]
    checkInput sgrad .fp32 [rows, 11]
    runA1 Bool.false dims (kernel b cN oN colOff oStride uRS uCS)
      [("coord_ptr", coord), ("coord_grad_ptr", cgrad), ("sph_grad_ptr", sgrad)]
      [⟨"coord_grad_ptr", .fp32, [rows, 3], none, Bool.true⟩]

private def gegluBwdEntry (kernel : Nat → Nat → QKernel) : FileEntry where
  inputs := ["dc", "a", "b"]
  outputs := ["a", "b"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["n_elements", "BLOCK_SIZE"] []
    let n ← naturalSetting cfg.constants "n_elements"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let g ← gridX dims
    unless n > 0 && b > 0 && g == (n + b - 1) / b do
      throw "geglu_tanh_triton_bwd expects nonempty vectors and grid X = ceil(n_elements/BLOCK_SIZE)"
    let [dcT, aT, bT] := ts | throw "expected dc, a, b"
    for t in [dcT, aT, bT] do checkInput t .fp32 [n]
    runA1 Bool.false dims (kernel n b) [("dc", dcT), ("a", aT), ("b", bT)]
      [⟨"a", .fp32, [n], none, Bool.true⟩, ⟨"b", .fp32, [n], none, Bool.true⟩]

private def swigluTritonBwdEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry where
  inputs := ["dc_ptr", "a_ptr", "b_ptr"]
  outputs := ["a_ptr", "b_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["n_cols", "BLOCK_SIZE"] ["stride"]
    let stride ← naturalSetting cfg.scalars "stride"
    let cols ← naturalSetting cfg.constants "n_cols"
    let b ← naturalSetting cfg.constants "BLOCK_SIZE"
    let rows ← gridX dims
    unless cols > 0 && b ≥ cols && stride ≥ cols do
      throw "swiglu_triton_bwd expects BLOCK_SIZE >= n_cols and stride >= n_cols"
    let [dcT, aT, bT] := ts | throw "expected dc_ptr, a_ptr, b_ptr"
    for t in [dcT, aT, bT] do checkInput t .fp32 [rows, stride]
    runA1 Bool.false dims (kernel stride cols b) [("dc_ptr", dcT), ("a_ptr", aT), ("b_ptr", bT)]
      [⟨"a_ptr", .fp32, [rows, cols], some stride, Bool.true⟩,
       ⟨"b_ptr", .fp32, [rows, cols], some stride, Bool.true⟩]

private def tritonMul2InplaceEntry (kernel : Nat → Nat → QKernel) : FileEntry where
  inputs := ["ptr"]
  outputs := ["ptr"]
  carrier := "source-rounded"
  sourceRoundedProbe := some (kernel 5 4)
  run cfg dims ts := do
    cfg.check [] ["n_elements", "BLOCK_SIZE"]
    let n ← naturalSetting cfg.scalars "n_elements"
    let b ← naturalSetting cfg.scalars "BLOCK_SIZE"
    let g ← gridX dims
    unless n > 0 && b > 0 && g == (n + b - 1) / b do
      throw "triton_mul2_inplace expects nonempty vector and grid X = ceil(n_elements/BLOCK_SIZE)"
    let [x] := ts | throw "expected ptr"
    checkInput x .fp32 [n]
    runA1 Bool.true dims (kernel n b) [("ptr", x)] [⟨"ptr", .fp32, [n], none, Bool.true⟩]

/-! ### Complete Family A1 registry (24 primary + 4 secondary entrypoints; 2 unsupported in UNSUPPORTED.md) -/

def familyA1 : List (String × ExampleBinding FileEntry) := [
  ("add_example", bind_bench% w_add_example =>
    binaryVecEntry "in_ptr0" "in_ptr1" "out_ptr" "n_elements" "BLOCK_SIZE" Bool.false),
  ("add_value", bind_bench% w_add_value =>
    unaryVecEntry "x_ptr" "output_ptr" "N" "BLOCK_SIZE" Bool.true),
  ("apply_penalty", bind_bench% w_apply_penalty => applyPenaltyEntry),
  ("cosine_compute", bind_bench% w_cosine_compute =>
    unaryVecEntry "a" "b" "n_elements" "BLOCK_SIZE" Bool.true),
  ("dropout_triton", bind_bench% w_dropout_triton => dropoutEntry),
  ("fifth_order_sph_harmonics", bind_bench% w_fifth_order_sph_harmonics => fifthOrderEntry),
  ("fused_activation", bind_bench% w_fused_activation => fusedActivationEntry),
  ("geglu_tanh_triton", bind_bench% w_geglu_tanh_triton =>
    binaryVecEntry "a" "b" "c" "n_elements" "BLOCK_SIZE" Bool.true Bool.true Bool.false),
  ("isfinite_kernel", bind_bench% w_isfinite_kernel => isfiniteEntry),
  ("masked_add_cuda", bind_bench% w_masked_add_cuda => maskedAddEntry),
  ("pow_scalar_tensor", bind_bench% w_pow_scalar_tensor => powScalarTensorEntry),
  ("relu_strided_buffer", bind_bench% w_relu_strided_buffer => reluStridedEntry),
  ("relu_triton_kernel", bind_bench% w_relu_triton_kernel =>
    unaryVecEntry "x_ptr" "out_ptr" "N" "block_size" Bool.true Bool.true),
  ("seeded_dropout", bind_bench% w_seeded_dropout => seededDropoutEntry),
  ("sin_computation", bind_bench% w_sin_computation =>
    unaryVecEntry "in_ptr0" "out_ptr" "n_elements" "BLOCK_SIZE" Bool.false),
  ("sin_kernel", bind_bench% w_sin_kernel =>
    unaryVecEntry "x_ptr" "output_ptr" "n_elements" "BLOCK_SIZE" Bool.true),
  ("square_matrix", bind_bench% w_square_matrix => squareMatrixEntry),
  ("swiglu_backward", bind_bench% w_swiglu_backward => swigluBackwardEntry),
  ("swiglu_fwd", bind_bench% w_swiglu_fwd => swigluFwdEntry),
  ("swiglu_triton", bind_bench% w_swiglu_triton => swigluTritonEntry),
  ("triton_mul2", bind_bench% w_triton_mul2 =>
    unaryVecEntry "in_ptr0" "out_ptr" "n_elements" "BLOCK_SIZE" Bool.false),
  ("uniform_sampling", bind_bench% w_uniform_sampling => uniformSamplingEntry),
  ("vector_addition", bind_bench% w_vector_addition =>
    binaryVecEntry "x_ptr" "y_ptr" "output_ptr" "n_elements" "BLOCK_SIZE" Bool.true),
  ("vector_addition_custom", bind_bench% w_vector_addition_custom =>
    binaryVecEntry "A" "B" "C" "size" "BLOCK" Bool.true),
  ("fifth_order_sph_harmonics_bwd", bind_bench% w_fifth_order_sph_harmonics_bwd => fifthOrderBwdEntry),
  ("geglu_tanh_triton_bwd", bind_bench% w_geglu_tanh_triton_bwd => gegluBwdEntry),
  ("swiglu_triton_bwd", bind_bench% w_swiglu_triton_bwd => swigluTritonBwdEntry),
  ("triton_mul2_inplace", bind_bench% w_triton_mul2_inplace => tritonMul2InplaceEntry)]

#guard validateFileRegistry (familyA1.map fun (name, binding) => (name, binding.entry)) == .ok ()

end VeriTile.Interp.Run.Examples.FamilyA1
