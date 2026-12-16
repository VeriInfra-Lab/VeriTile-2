/-
Evaluate the source-rounded carrier (`VeriTile/Interp/Carrier/Float.lean`,
`sourceRoundedAlgebra`, `cast := roundSource`) directly on the 31 `QKernel`
cases (39 of the 40 failing tensors; `C2/streamk_matmul/special` uses a custom
`StreamK` control-source executor rather than `CAlgebra`) that failed under
`binary64` in `seq-full-001`.

Usage (from the repository root, after `matrix.py <work>`):
  lake env lean --run experiments/interp_gpu/batches/seq-full-001/source_rounded_probe.lean <work> <out>

`VeriTile.Interp.Binary64.sourceRoundedAlgebra` is intentionally `private` so
production registrations cannot bypass `sourceRoundedAdmits`. This probe mirrors
lines 156–215 of `VeriTile/Interp/Carrier/Float.lean` verbatim (pinned below
against `Binary64.runSourceRoundedGrid`), records `sourceRoundedAdmits` for each
failing case, and executes the algebra on the materialized inputs under `<work>`
to measure the exact residual failure count against the published H800 bundle.
-/
import tests.interp.FamilyA1
import tests.interp.FamilyA2
import tests.interp.FamilyB1
import tests.interp.FamilyC1
import tests.interp.FamilyC2

open VeriTile.Triton VeriTile.Triton.FP VeriTile.Interp VeriTile.Interp.Run VeriTile.Interp.Binary64

namespace SeqFullSourceRoundedProbe

private def sourceFormat (p : Option ComputeDType) : FloatDType → Option FP.Format
  | .bf16 => some .bf16
  | .fp32 => some .fp32
  | .real => if p == some .fp32 then some .fp32 else none
  | _ => none

private def encodedFloat (f : FP.Format) (bits : Nat) : Float :=
  (Float32.ofBits (if f == .bf16 then (bits <<< 16).toUInt32 else bits.toUInt32)).toFloat

private def roundSource (p : Option ComputeDType) (d : FloatDType) (x : Float) : Float :=
  match sourceFormat p d with
  | some .fp32 => x.toFloat32.toFloat
  | some .bf16 => encodedFloat .bf16 (bf16Bits x)
  | none => x

private def sourceLiteral (p : Option ComputeDType) (d : FloatDType) (q : ℚ) : Float :=
  match sourceFormat p d with
  | some f => encodedFloat f (FP.round f .ieeeValue q).raw
  | none => algebra.literal p d q

private def sourceBinary (p : Option ComputeDType) (d : FloatDType)
    (op : Structural.Binary) (x y : Float) : Float :=
  if sourceFormat p d == some .fp32 then
    let a := x.toFloat32
    let b := y.toFloat32
    match op with
    | .add => (a + b).toFloat | .sub => (a - b).toFloat
    | .mul => (a * b).toFloat | .div => (a / b).toFloat
    | .max => (max a b).toFloat
    | .pow => roundSource p d (x ^ y)
  else roundSource p d (algebra.binary p d op x y)

private def unaryDType : Structural.Unary → FloatDType
  | .neg d | .abs d => d
  | _ => .real

private def srReduce {shape : TileShape} (f : Float → Float → Float) (seed : Float)
    (ax : Fin shape.length) (keep : Bool) (values : TileIndex shape → Float) :
    TileIndex (TileShape.reduceShape shape ax keep) → Float :=
  match keep with
  | false => fun i =>
      (List.finRange _).foldl (fun v k => f v (values (TileShape.insertAxisIndex shape ax i k))) seed
  | true => fun i =>
      (List.finRange _).foldl (fun v k => f v (values (TileShape.replaceAxisIndex shape ax i k))) seed

/-- Mirror of `VeriTile.Interp.Binary64.sourceRoundedAlgebra` (`Float.lean:197-215`). -/
private def sourceRoundedAlgebra : CAlgebra Float where
  literal := sourceLiteral
  negInf := -Float.inf
  binary := sourceBinary
  unary := fun p op x => roundSource p (unaryDType op) (algebra.unary p op x)
  cast := fun p _ dst => roundSource p dst
  fromNat := fun p n => sourceLiteral p .real n
  fromInt := fun p i => sourceLiteral p .real i
  fp32Bits := algebra.fp32Bits
  fp32Load := fun x => x.toFloat32.toFloat
  compareLt := algebra.compareLt
  compareLe := algebra.compareLe
  compareEq := algebra.compareEq
  reduceMax := fun p _ => srReduce (sourceBinary p .real .max) (-Float.inf)
  reduceSum := fun p _ => srReduce (sourceBinary p .real .add) 0
  reduceSumTyped := fun p d _ ax keep xs => some fun i =>
    Structural.ofFloat d (srReduce (sourceBinary p d .add) 0 ax keep (fun j => Structural.toFloat d (xs j)) i)
  reduceMaxTyped := fun p d _ ax keep xs => some fun i =>
    Structural.ofFloat d (srReduce (sourceBinary p d .max) (-Float.inf) ax keep (fun j => Structural.toFloat d (xs j)) i)

-- Pin agreement with `Binary64.runSourceRoundedGrid` on an admitted FP32 kernel
-- where binary64 and FP32 rounding differ (`1 + 2^-24`).
private def pinKernel : QKernel := .mk [] ["out"] [
  .store .real [] (.region "out" (.constNat 0))
    (.compute (.alg .fp32 (.add .real .nil (.const 1) (.const (1 / 16777216))))) .none]

private def pinInit : State Float := {
  init := fun _ _ => .mk .real 0, pids := fun _ => 0, numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d }

#guard Id.run do
  let .ok s1 := Binary64.runSourceRoundedGrid pinKernel [1] pinInit | return false
  let some s2 := Run.runGrid sourceRoundedAlgebra pinKernel [1] pinInit | return false
  return (s1.read "out" 0).read .real == (s2.read "out" 0).read .real &&
    (s2.read "out" 0).read .real == some (1 : Float)

private def bindFP32Scalars (k : QKernel) (fp32s : List (String × ℚ)) : QKernel :=
  let .mk inputs outputs body := k
  let stmts := fp32s.map fun (n, q) => QStmt.assign .real [] n (.compute (.alg .fp32 (.const q)))
  .mk inputs outputs (stmts ++ body)

private structure CaseSpec where
  id : String
  kernel : QKernel
  grid : List Nat
  inputs : List RegionName
  outputs : List Port

private def port (n : String) (d : DType) (sh : List Nat) : Port := ⟨n, d, sh, none⟩

private def failingCases : List CaseSpec := [
  ⟨"A1/fifth_order_sph_harmonics/special",
   VeriTile.Interp.Run.Examples.FamilyA1.w_fifth_order_sph_harmonics.mirror 2 9 33 0 11,
   [2], ["coord_ptr"], [port "output_ptr" .fp32 [3, 11]]⟩,
  ⟨"A1/geglu_tanh_triton_bwd/special",
   VeriTile.Interp.Run.Examples.FamilyA1.w_geglu_tanh_triton_bwd.mirror 5 4,
   [2], ["dc", "a", "b"], [port "a" .fp32 [5], port "b" .fp32 [5]]⟩,
  ⟨"A2/layernorm_fwd_triton/special",
   bindFP32Scalars VeriTile.Interp.Run.FamilyA2.headLayerNorm.mirror [("eps", 1)],
   [2, 2], ["X", "W"], [port "Y" .fp32 [2, 2, 5]]⟩,
  ⟨"A2/rmsnorm_fused_llama/special",
   bindFP32Scalars VeriTile.Interp.Run.FamilyA2.rmsFusedLlama.mirror [("eps", 1)],
   [2], ["X", "W"], [port "Y" .fp32 [2, 5]]⟩,
  ⟨"B1/bgmv_shrink_kernel/special",
   bindFP32Scalars (VeriTile.Interp.Run.FamilyB1.bgmvShrink.mirror 3 5 5 1 15 5 1 3 1 4 256 64) [("scaling", 1/2)],
   [64, 3], ["input_ptr", "lora_ptr", "out_ptr", "lora_indices"], [port "out_ptr" .fp32 [3, 3]]⟩,
  ⟨"B1/lora_expand_gemv/special",
   VeriTile.Interp.Run.FamilyB1.loraExpandGemv.mirror 5 3 3 1 15 3 1 6 1 256 4 5 false true true,
   [5, 3], ["input_ptr", "lora_ptr", "out_ptr", "lora_indices"], [port "out_ptr" .fp32 [3, 6]]⟩,
  ⟨"C1/token_attn_llama2/special",
   VeriTile.Interp.Run.FamilyC1.tokenAttnLlama2.mirror,
   [2, 2, 2], ["Q", "K", "B_Loc", "B_Start_Loc", "B_Seqlen"], [port "Att_Out" .fp32 [2, 9]]⟩,
  ⟨"C1/triton_attention_bwd_preprocess/special",
   VeriTile.Interp.Run.FamilyC1.tritonPreprocess.mirror,
   [2], ["Out", "DO", "L"], [port "NewDO" .fp32 [256, 2], port "Delta" .fp32 [256]]⟩,
  ⟨"C1/triton_attention_bwd_preprocess_shifted/special",
   VeriTile.Interp.Run.FamilyC1.tritonPreprocessShifted.mirror,
   [2], ["Out", "DO", "L"], [port "NewDO" .fp32 [256, 2], port "Delta" .fp32 [256]]⟩,
  ⟨"C2/chunk_bwd_dqkg/normal",
   VeriTile.Interp.Run.FamilyC2.chunkBwdDqkg.mirror,
   [1, 2, 2], ["q", "k", "v", "h", "g", "do", "dh"],
   [port "dq" .fp32 [1, 2, 66, 5], port "dk" .fp32 [1, 2, 66, 5], port "dg" .fp32 [1, 1, 2, 66]]⟩,
  ⟨"C2/chunk_bwd_dqkg/boundary",
   VeriTile.Interp.Run.FamilyC2.chunkBwdDqkg.mirror,
   [1, 2, 2], ["q", "k", "v", "h", "g", "do", "dh"],
   [port "dq" .fp32 [1, 2, 66, 5], port "dk" .fp32 [1, 2, 66, 5], port "dg" .fp32 [1, 1, 2, 66]]⟩,
  ⟨"C2/chunk_bwd_dqkg/special",
   VeriTile.Interp.Run.FamilyC2.chunkBwdDqkg.mirror,
   [1, 2, 2], ["q", "k", "v", "h", "g", "do", "dh"],
   [port "dq" .fp32 [1, 2, 66, 5], port "dk" .fp32 [1, 2, 66, 5], port "dg" .fp32 [1, 1, 2, 66]]⟩,
  ⟨"C2/chunk_delta_fwd/special",
   VeriTile.Interp.Run.FamilyC2.chunkDeltaFwd.mirror,
   [1, 1, 2], ["key", "value", "weight", "initial"],
   [port "corrected" .fp32 [1, 2, 20, 9], port "history" .fp32 [1, 2, 18, 9], port "final" .fp32 [1, 2, 9, 9]]⟩,
  ⟨"C2/chunk_gate_recurrence/special",
   VeriTile.Interp.Run.FamilyC2.chunkGateRecurrence.mirror,
   [2, 2, 2], ["S", "d", "last_kv"], [port "O" .fp32 [1, 2, 3, 128, 32]]⟩,
  ⟨"C2/chunk_gated_attention/special",
   VeriTile.Interp.Run.FamilyC2.chunkGatedAttention.mirror,
   [16], ["s"], [port "o" .fp32 [1, 2, 32, 64]]⟩,
  ⟨"C2/chunk_linear_attn/special",
   VeriTile.Interp.Run.FamilyC2.chunkLinearAttn.mirror,
   [2, 2, 2], ["key", "value", "initial"],
   [port "history" .fp32 [1, 2, 130, 65], port "final" .fp32 [1, 2, 65, 65]]⟩,
  ⟨"C2/chunk_retention/special",
   VeriTile.Interp.Run.FamilyC2.chunkRetention.mirror,
   [2, 2, 2], ["k", "v", "initial_state"],
   [port "h" .fp32 [1, 2, 130, 65], port "final_state" .fp32 [1, 2, 65, 65]]⟩,
  ⟨"C2/chunk_retention_ops/special",
   VeriTile.Interp.Run.FamilyC2.chunkRetentionOps.mirror,
   [2, 2, 2], ["k", "v", "h0"],
   [port "h" .fp32 [1, 2, 130, 65], port "ht" .fp32 [1, 2, 65, 65]]⟩,
  ⟨"C2/fused_recurrent_hgrn/special",
   VeriTile.Interp.Run.FamilyC2.fusedRecurrentHgrn.mirror,
   [2, 2], ["x", "g", "h0"],
   [port "o" .fp32 [2, 1, 3, 40], port "ht" .fp32 [2, 1, 40]]⟩,
  ⟨"C2/fused_recurrent_retention/special",
   bindFP32Scalars VeriTile.Interp.Run.FamilyC2.fusedRecurrentRetention.mirror [("scale", 1/2)],
   [2, 1, 2], ["q", "k", "v", "initial_state"],
   [port "o" .fp32 [1, 1, 2, 3, 40], port "final_state" .fp32 [1, 2, 4, 40]]⟩,
  ⟨"C2/fused_rwkv6_kernel/special",
   bindFP32Scalars VeriTile.Interp.Run.FamilyC2.fusedRwkv6Kernel.mirror [("scale", 3/8)],
   [2, 1, 2], ["q", "k", "v", "w", "u", "h0"],
   [port "o" .fp32 [1, 1, 2, 3, 40], port "ht" .fp32 [1, 2, 5, 40]]⟩,
  ⟨"C2/rope_embedding/special",
   VeriTile.Interp.Run.FamilyC2.ropeEmbedding.mirror false,
   [4, 2], ["Q", "cos", "sin"], [port "Q" .fp32 [4, 30]]⟩,
  ⟨"C2/rope_transform/special",
   VeriTile.Interp.Run.FamilyC2.ropeTransform.mirror false,
   [6], ["q_ptr", "k_ptr", "cos", "sin"],
   [port "q_ptr" .fp32 [6, 18], port "k_ptr" .fp32 [6, 12]]⟩,
  ⟨"C2/rotary_transform_ops/special",
   VeriTile.Interp.Run.FamilyC2.rotaryTransformOps.mirror,
   [2, 2, 2], ["X", "COS", "SIN", "CU_SEQLENS", "SEQLEN_OFFSETS"],
   [port "OUT" .fp32 [10, 2, 6]]⟩,
  ⟨"C2/schedules/chunk_gla_fwd_split/special",
   VeriTile.Interp.Run.FamilyC2.glaSplit.mirror,
   [2, 2, 2], ["q", "k", "g"], [port "A" .fp32 [2, 1, 2, 4, 2]]⟩,
  ⟨"C2/schedules/diag_ssm_triton_backward/special",
   VeriTile.Interp.Run.FamilyC2.diagSsmBackward.mirror,
   [2], ["s_ptr", "lambda_ptr", "y_ptr", "grad_y_ptr"],
   [port "grad_s_ptr" .fp32 [4, 50], port "grad_x_ptr" .fp32 [2, 4, 50], port "grad_lambda_ptr" .fp32 [4, 50]]⟩,
  ⟨"C2/schedules/diag_ssm_triton_backward_complex/special",
   VeriTile.Interp.Run.FamilyC2.diagSsmBackwardComplex.mirror,
   [2], ["s_ptr", "lambda_ptr", "y_ptr", "grad_y_ptr"],
   [port "grad_s_ptr" .fp32 [4, 50, 2], port "grad_x_ptr" .fp32 [2, 4, 50, 2], port "grad_lambda_ptr" .fp32 [4, 50, 2]]⟩,
  ⟨"C2/schedules/diag_ssm_triton_forward_complex/special",
   VeriTile.Interp.Run.FamilyC2.diagSsmForwardComplex.mirror,
   [2], ["s_ptr", "x_ptr", "lambda_ptr"], [port "y_ptr" .fp32 [2, 4, 50, 2]]⟩,
  ⟨"C2/schedules/fast_rope_embedding_backward/special",
   VeriTile.Interp.Run.FamilyC2.fastRopeEmbedding.mirror true,
   [4, 2], ["Q", "cos", "sin"], [port "Q" .fp32 [4, 30]]⟩,
  ⟨"C2/schedules/fused_recurrent_delta_backward/special",
   bindFP32Scalars VeriTile.Interp.Run.FamilyC2.deltaBackward.mirror [("scale", 1/2)],
   [1, 1, 2], ["q", "k", "v", "beta", "dht", "do", "h0"],
   [port "dq" .fp32 [1, 1, 2, 3, 2], port "dk" .fp32 [1, 1, 2, 3, 2],
    port "dv" .fp32 [1, 1, 2, 3, 2], port "dh0" .fp32 [1, 2, 2, 2],
    port "dbeta" .fp32 [1, 1, 1, 2, 3, 2]]⟩,
  ⟨"C2/schedules/rope_transform_backward/special",
   VeriTile.Interp.Run.FamilyC2.ropeTransform.mirror true,
   [6], ["q_ptr", "k_ptr", "cos", "sin"],
   [port "q_ptr" .fp32 [6, 18], port "k_ptr" .fp32 [6, 12]]⟩
]

private def runCase (workRoot outRoot : System.FilePath) (c : CaseSpec) : IO (String × Lean.Json) := do
  let admitted := Binary64.sourceRoundedAdmits c.kernel
  let workDir := workRoot / c.id
  let outDir := outRoot / c.id / "out"
  IO.FS.createDirAll outDir
  let mut inTensors : List (RegionName × Tensor) := []
  for reg in c.inputs do
    let t ← Tensor.read (workDir / (reg.name ++ ".tensor"))
    inTensors := inTensors ++ [(reg, t)]
  match runFloatFiles sourceRoundedAlgebra c.grid c.kernel inTensors c.outputs with
  | .ok results =>
    for (p, t) in c.outputs.zip results do
      let bytes ← IO.ofExcept t.toBytes
      IO.FS.writeBinFile (outDir / (p.name.name ++ ".tensor")) bytes
    IO.println s!"OK {c.id} (admits={admitted})"
    return (c.id, Lean.Json.mkObj [("admits", admitted), ("executed", true)])
  | .error msg =>
    IO.println s!"ERR {c.id} (admits={admitted}): {msg}"
    return (c.id, Lean.Json.mkObj [("admits", admitted), ("executed", false), ("error", msg)])

end SeqFullSourceRoundedProbe

def main (args : List String) : IO UInt32 := do
  let [workStr, outStr] := args | do
    IO.eprintln "usage: source_rounded_probe.lean WORK_DIR OUT_DIR"
    return 2
  let workRoot : System.FilePath := workStr
  let outRoot : System.FilePath := outStr
  IO.FS.createDirAll outRoot
  let mut records : List (String × Lean.Json) := []
  for c in SeqFullSourceRoundedProbe.failingCases do
    records := records ++ [← SeqFullSourceRoundedProbe.runCase workRoot outRoot c]
  IO.FS.writeFile (outRoot / "status.json") ((Lean.Json.mkObj records).pretty ++ "\n")
  return 0
