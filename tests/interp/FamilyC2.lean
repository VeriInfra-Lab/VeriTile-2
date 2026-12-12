/- Family C2 (recurrent, chunked sequence, rotary and concurrent tasks) interpreter registry
for I10.7 (#136). Each task registers a primary launch. RoPE, HGRN and diagonal SSM also
register secondary launches (#900). The launch settings are written once, as a `Settings` value; the reflected kernel reads its
arguments from that value, and the entry rejects a launch whose grid or settings differ.
The two control-source tasks (`spinning_lock_reduction`, `streamk_matmul`) run executors of
their pinned source lowerings; `spinning_lock_reduction` also registers two further
schedules of the same launch (#1395). -/
import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.FileProgram
import bench.tritonbench_g.chunk_bwd_dqkg.Kernels
import bench.tritonbench_g.chunk_delta_fwd.Kernels
import bench.tritonbench_g.chunk_gate_recurrence.Kernels
import bench.tritonbench_g.chunk_gated_attention.Kernels
import bench.tritonbench_g.chunk_gla_fwd.Kernels
import bench.tritonbench_g.chunk_gla_simple.Kernels
import bench.tritonbench_g.chunk_linear_attn.Kernels
import bench.tritonbench_g.chunk_retention.Kernels
import bench.tritonbench_g.chunk_retention_ops.Kernels
import bench.tritonbench_g.diag_ssm_triton.Kernels
import bench.tritonbench_g.fast_rope_embedding.Kernels
import bench.tritonbench_g.fused_recurrent_delta.Kernels
import bench.tritonbench_g.fused_recurrent_hgrn.Kernels
import bench.tritonbench_g.fused_recurrent_retention.Kernels
import bench.tritonbench_g.fused_rotary_embedding.Kernels
import bench.tritonbench_g.fused_rwkv6_kernel.Kernels
import bench.tritonbench_g.rbe_triton_transform.Kernels
import bench.tritonbench_g.rope_backward_transform.Kernels
import bench.tritonbench_g.rope_embedding.Kernels
import bench.tritonbench_g.rope_transform.Kernels
import bench.tritonbench_g.rotary_emb.Kernels
import bench.tritonbench_g.rotary_emb_nopad.Kernels
import bench.tritonbench_g.rotary_transform.Kernels
import bench.tritonbench_g.rotary_transform_ops.Kernels
import bench.tritonbench_g.spinning_lock_reduction.Kernels
import bench.tritonbench_g.streamk_matmul.Kernels

namespace VeriTile.Interp.Run.FamilyC2

open VeriTile.Triton

/-- A setting the registered launch does not define reads as this value. It lies far
outside every C2 fixture, so a misspelt key breaks the launch instead of reading 0. -/
private def missingSetting : Nat := 2 ^ 40

private def lookupNat (values : List (String × ℚ)) (key : String) : Nat :=
  match values.lookup key with
  | some q => if q.den == 1 && q.num ≥ 0 then q.num.toNat else missingSetting
  | none => missingSetting

/-- Constexpr and runtime scalar arguments of a registered launch. -/
private def _root_.VeriTile.Interp.Run.Settings.const (s : Settings) (key : String) : Nat :=
  lookupNat s.constants key
private def _root_.VeriTile.Interp.Run.Settings.scalar (s : Settings) (key : String) : Nat :=
  lookupNat s.scalars key
private def _root_.VeriTile.Interp.Run.Settings.flag (s : Settings) (key : String) : Bool :=
  s.constants.lookup key == some 1

/-- Some call bindings leave an FP32 runtime scalar (`scale`) free; the body then reads it as
a register. Assign each such register its registered value, rounded to FP32 as the launch
passes it, before the body. -/
private def bindFP32 (k : QKernel) (settings : Settings) (keys : List String) : QKernel :=
  match k with
  | .mk inputs outputs body =>
    .mk inputs outputs (keys.map (fun key => QStmt.assign .real [] key
      (.compute (.alg .fp32 (.const ((fp32Setting settings key).toOption.getD 0))))) ++ body)

/-- Register one launch. `settings` is the value the kernel was specialized at, so the
launch must name exactly these constexpr and scalar values and this grid. -/
private def fixedEntry (k : QKernel) (dims : List Nat) (settings : Settings)
    (inputs outputs : List Port) : FileEntry :=
  let rounded := Binary64.sourceRoundedAdmits k
  { inputs := inputs.map (·.name)
    outputs := outputs.map (·.name)
    carrier := if rounded then "source-rounded" else "binary64"
    sourceRoundedProbe := if rounded then some k else none
    run := fun actual grid ts => do
      actual.check (settings.constants.map Prod.fst) (settings.scalars.map Prod.fst)
      unless grid == dims &&
          settings.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
          settings.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
        throw "grid or launch parameters do not match the registered specialization"
      unless ts.length == inputs.length do throw "unexpected input count"
      for (port, t) in inputs.zip ts do checkInput t port.dtype port.shape
      let tensors := inputs.map (·.name) |>.zip ts
      if rounded then runSourceRoundedFiles dims k tensors outputs
      else runBinary64Files dims k tensors outputs }

/-! ### chunk_bwd_dqkg -/

private def chunkBwdDqkgSettings : Settings :=
  { constants := [("T", 66), ("K", 5), ("V", 5), ("BT", 64), ("BK", 16), ("BV", 16), ("NT", 2)]
    scalars := [("s_k_h", 330), ("s_k_t", 5), ("s_v_h", 330), ("s_v_t", 5), ("s_h_h", 50),
      ("s_h_t", 5), ("scale", 7 / 16)] }

def chunkBwdDqkg : ComputeKernel :=
  let s := chunkBwdDqkgSettings
  VeriTile.Bench.Repairs.ChunkBwdDqkg.TypedSource.originalKernel .fp32 .fp32 .fp32 .fp32
    "q" "k" "v" "h" "g" "do" "dh" "dq" "dk" "dg"
    (s.scalar "s_k_h") (s.scalar "s_k_t") (s.scalar "s_v_h") (s.scalar "s_v_t")
    (s.scalar "s_h_h") (s.scalar "s_h_t") (s.const "T") (s.const "K") (s.const "V")
    (s.const "BT") (s.const "BK") (s.const "BV") (s.const "NT") 
    -- `reflect_kernel` accepts a Real literal only as a visible `((q : ℚ) : ℝ)` cast
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)

reflect_kernel chunkBwdDqkg

private def chunkBwdDqkgEntry := fixedEntry chunkBwdDqkg.mirror [1, 2, 2] chunkBwdDqkgSettings
  [⟨"q", .fp32, [1, 2, 66, 5], none⟩, ⟨"k", .fp32, [1, 2, 66, 5], none⟩,
   ⟨"v", .fp32, [1, 2, 66, 5], none⟩, ⟨"h", .fp32, [1, 2, 10, 5], none⟩,
   ⟨"g", .fp32, [1, 2, 66], none⟩, ⟨"do", .fp32, [1, 2, 66, 5], none⟩,
   ⟨"dh", .fp32, [1, 2, 10, 5], none⟩]
  [⟨"dq", .fp32, [1, 2, 66, 5], none⟩, ⟨"dk", .fp32, [1, 2, 66, 5], none⟩,
   ⟨"dg", .fp32, [1, 1, 2, 66], none⟩]

/-! ### chunk_delta_fwd -/

private def chunkDeltaFwdSettings : Settings :=
  { constants := [("H", 2), ("T", 20), ("K", 9), ("V", 9), ("BT", 16), ("BC", 16), ("BK", 16),
      ("BV", 64), ("NT", 2), ("USE_INITIAL_STATE", 1), ("STORE_FINAL_STATE", 1)]
    scalars := [("s_qk_h", 180), ("s_qk_t", 9), ("s_qk_d", 1), ("s_w_b", 360), ("s_w_h", 180),
      ("s_w_t", 9), ("s_w_d", 1), ("s_vo_h", 180), ("s_vo_t", 9), ("s_vo_d", 1), ("s_h_h", 162),
      ("s_h_t", 9)] }

/-- `sourceKernel` derives the k/v/h strides from `Parameters` and never reads `B` (not a launch
argument of the source kernel); it records the fixture's single batch. -/
def chunkDeltaFwd : ComputeKernel :=
  let s := chunkDeltaFwdSettings
  VeriTile.Bench.Repairs.ChunkDeltaFwd.sourceKernel
    { B := 1, H := s.const "H", T := s.const "T", K := s.const "K", V := s.const "V",
      BT := s.const "BT", BC := s.const "BC", BK := s.const "BK", BV := s.const "BV",
      NT := s.const "NT", wBatch := s.scalar "s_w_b", wHead := s.scalar "s_w_h",
      wTime := s.scalar "s_w_t", wDim := s.scalar "s_w_d", useSeed := s.flag "USE_INITIAL_STATE",
      storeFinal := s.flag "STORE_FINAL_STATE" }

reflect_kernel chunkDeltaFwd

private def chunkDeltaFwdEntry := fixedEntry chunkDeltaFwd.mirror [1, 1, 2] chunkDeltaFwdSettings
  [⟨"key", .fp32, [1, 2, 20, 9], none⟩, ⟨"value", .fp32, [1, 2, 20, 9], none⟩,
    ⟨"weight", .fp32, [1, 2, 20, 9], none⟩, ⟨"initial", .fp32, [1, 2, 9, 9], none⟩]
  [⟨"corrected", .fp32, [1, 2, 20, 9], none⟩, ⟨"history", .fp32, [1, 2, 18, 9], none⟩,
    ⟨"final", .fp32, [1, 2, 9, 9], none⟩]

/-! ### chunk_gate_recurrence -/

private def chunkGateRecurrenceSettings : Settings :=
  { constants := [("D_MODEL_K", 128), ("D_MODEL_V", 32), ("BLOCK_MODEL_K", 64),
      ("BLOCK_MODEL_V", 16), ("SEED_B", 8192), ("SEED_H", 4096), ("SEED_K", 32), ("SEED_V", 1)]
    scalars := [("NUM_HEAD", 2), ("NUM_BLOCK", 3)] }

def chunkGateRecurrence : ComputeKernel :=
  let s := chunkGateRecurrenceSettings
  -- `Bool.true` (`true` is a DSL token here): the launch binds the optional `last_kv` port
  -- (the wrapper's `last_kv is not None`).
  VeriTile.Bench.Repairs.ChunkGateRecurrence.Kernels.forwardKernel "S" "d" "O" "last_kv"
    (s.scalar "NUM_HEAD") (s.scalar "NUM_BLOCK") (s.const "D_MODEL_K") (s.const "D_MODEL_V")
    (s.const "BLOCK_MODEL_K") (s.const "BLOCK_MODEL_V") (s.const "SEED_B") (s.const "SEED_H")
    (s.const "SEED_K") (s.const "SEED_V") Bool.true

reflect_kernel chunkGateRecurrence

private def chunkGateRecurrenceEntry := fixedEntry chunkGateRecurrence.mirror [2, 2, 2]
  chunkGateRecurrenceSettings
  [⟨"S", .fp32, [1, 2, 3, 128, 32], none⟩, ⟨"d", .fp32, [1, 2, 3], none⟩,
   ⟨"last_kv", .fp32, [1, 2, 128, 32], none⟩]
  [⟨"O", .fp32, [1, 2, 3, 128, 32], none⟩]

/-! ### chunk_gated_attention -/

private def chunkGatedAttentionSettings : Settings :=
  { constants := [("T", 32), ("S", 64), ("BT", 16), ("BS", 16), ("BH", 2), ("PROGRAM_BASE", 0)]
    scalars := [("s_s_h", 2048), ("s_s_t", 64), ("s_s_d", 1)] }

-- `cumKernel` leaves the runtime strides as scalar references; bind them as `cumOriginal` does.
def chunkGatedAttention : ComputeKernel :=
  let s := chunkGatedAttentionSettings
  (VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource.cumKernel .fp32 .fp32 "s" "o"
    (s.const "T") (s.const "S") (s.const "BT") (s.const "BS") (s.const "BH")
    (s.const "PROGRAM_BASE")).withScalarArguments
    [ScalarArgument.integer "s_s_h" (s.scalar "s_s_h"),
     ScalarArgument.integer "s_s_t" (s.scalar "s_s_t"),
     ScalarArgument.integer "s_s_d" (s.scalar "s_s_d")]

reflect_kernel chunkGatedAttention

private def chunkGatedAttentionEntry := fixedEntry chunkGatedAttention.mirror [16]
  chunkGatedAttentionSettings
  [⟨"s", .fp32, [1, 2, 32, 64], none⟩]
  [⟨"o", .fp32, [1, 2, 32, 64], none⟩]

/-! ### chunk_gla_fwd -/

private def chunkGlaFwdSettings : Settings :=
  { constants := [("T", 50), ("K", 65), ("BT", 32), ("BC", 16), ("BK", 64), ("NC", 2)]
    scalars := [("s_k_h", 3250), ("s_k_t", 65), ("scale", 7 / 16)] }

def chunkGlaFwd : ComputeKernel :=
  let s := chunkGlaFwdSettings
  VeriTile.Bench.Repairs.ChunkGlaFwd.interOriginalKernel .fp32 .fp32 .fp32 .fp32 "q" "k" "g" "A"
    (s.scalar "s_k_h") (s.scalar "s_k_t")
    -- `reflect_kernel` accepts a Real literal only as a visible `((q : ℚ) : ℝ)` cast
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)
    (s.const "T") (s.const "K") (s.const "BT") (s.const "BC") (s.const "BK") (s.const "NC")

reflect_kernel chunkGlaFwd

/-! `A` is in place: the wrapper zero-fills it and this kernel writes only its i_i > i_j
sub-blocks. `A` is both an input and an output, so `runBinary64Files` keeps the input value
of each unwritten `A` element. The kernel loads q, k and g as `.real` cells (the tag
`resolveInputTags` derives; an `.fp32` cell would read as the default 0). -/

private def glaFwdDims : List Nat := [2, 4, 2]

private def glaFwdPorts : List Port :=
  [⟨"q", .fp32, [1, 2, 50, 65], none⟩, ⟨"k", .fp32, [1, 2, 50, 65], none⟩,
   ⟨"g", .fp32, [1, 2, 50, 65], none⟩, ⟨"A", .fp32, [1, 2, 50, 32], none⟩]

private def chunkGlaFwdEntry : FileEntry where
  inputs := glaFwdPorts.map (·.name)
  outputs := ["A"]
  carrier := "binary64"
  run actual grid ts := do
    let settings := chunkGlaFwdSettings
    let k := chunkGlaFwd.mirror
    if Binary64.sourceRoundedAdmits k then throw "chunk_gla_fwd: expected the binary64 carrier"
    actual.check (settings.constants.map Prod.fst) (settings.scalars.map Prod.fst)
    unless grid == glaFwdDims &&
        settings.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
        settings.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
      throw "grid or launch parameters do not match the registered specialization"
    unless ts.length == glaFwdPorts.length do throw "unexpected input count"
    for (port, t) in glaFwdPorts.zip ts do checkInput t port.dtype port.shape
    runBinary64Files glaFwdDims k (glaFwdPorts.map (·.name) |>.zip ts) (glaFwdPorts.drop 3)

/-! ### chunk_gla_simple -/

private def chunkGlaSimpleSettings : Settings :=
  { constants := [("T", 20), ("K", 65), ("V", 5), ("BT", 16), ("BK", 64), ("BV", 8)]
    scalars := [("s_k_h", 1300), ("s_k_t", 65), ("s_v_h", 100), ("s_v_t", 5), ("s_h_h", 650),
      ("s_h_t", 5), ("scale", 7 / 16)] }

def chunkGlaSimple : ComputeKernel :=
  let s := chunkGlaSimpleSettings
  VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.originalKernel .fp32 "q" "k" "v" "h" "g" "o"
    (s.scalar "s_k_h") (s.scalar "s_k_t") (s.scalar "s_v_h") (s.scalar "s_v_t")
    (s.scalar "s_h_h") (s.scalar "s_h_t")
    -- `reflect_kernel` accepts a Real literal only as a visible `((q : ℚ) : ℝ)` cast
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)
    (s.const "T") (s.const "K") (s.const "V") (s.const "BT") (s.const "BK") (s.const "BV")

reflect_kernel chunkGlaSimple

private def chunkGlaSimpleEntry := fixedEntry chunkGlaSimple.mirror [1, 2, 2]
  chunkGlaSimpleSettings
  [⟨"q", .fp32, [1, 2, 20, 65], none⟩, ⟨"k", .fp32, [1, 2, 20, 65], none⟩,
   ⟨"v", .fp32, [1, 2, 20, 5], none⟩, ⟨"h", .fp32, [1, 2, 130, 5], none⟩,
   ⟨"g", .fp32, [1, 2, 20], none⟩]
  [⟨"o", .fp32, [1, 2, 20, 5], none⟩]

/-! ### chunk_linear_attn -/

private def chunkLinearAttnSettings : Settings :=
  { constants := [("T", 80), ("K", 65), ("V", 65), ("BT", 64), ("BK", 64), ("BV", 64), ("NT", 2),
      ("USE_INITIAL_STATE", 1), ("STORE_FINAL_STATE", 1)]
    scalars := [("s_qk_h", 5200), ("s_qk_t", 65), ("s_qk_d", 1), ("s_vo_h", 5200), ("s_vo_t", 65),
      ("s_vo_d", 1), ("s_h_h", 8450), ("s_h_t", 65)] }

/-- `forwardHKernel` derives its strides from `Parameters` and never reads `B` or `H`
(neither is a launch argument of the source kernel); they record the fixture's 1 × 2 heads. -/
def chunkLinearAttn : ComputeKernel :=
  let s := chunkLinearAttnSettings
  VeriTile.Bench.Repairs.ChunkLinearAttn.forwardHKernel
    { B := 1, H := 2, T := s.const "T", K := s.const "K", V := s.const "V", BT := s.const "BT",
      BK := s.const "BK", BV := s.const "BV", NT := s.const "NT" }
    (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE")

reflect_kernel chunkLinearAttn

private def chunkLinearAttnEntry := fixedEntry chunkLinearAttn.mirror [2, 2, 2]
  chunkLinearAttnSettings
  [⟨"key", .fp32, [1, 2, 80, 65], none⟩, ⟨"value", .fp32, [1, 2, 80, 65], none⟩,
    ⟨"initial", .fp32, [1, 2, 65, 65], none⟩]
  [⟨"history", .fp32, [1, 2, 130, 65], none⟩, ⟨"final", .fp32, [1, 2, 65, 65], none⟩]

private def linearForwardOSettings : Settings :=
  { constants := [("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def linearForwardO : ComputeKernel :=
  let s := linearForwardOSettings
  VeriTile.Bench.Repairs.ChunkLinearAttn.forwardOKernel
    { B := 1, H := 2, T := s.const "T", K := s.const "K", V := s.const "V", BT := s.const "BT",
      BK := s.const "BK", BV := s.const "BV", NT := 2 }
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)

reflect_kernel linearForwardO

private def linearForwardOEntry := fixedEntry linearForwardO.mirror [1, 2, 2]
  linearForwardOSettings
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"history", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"output", .fp32, [1, 2, 3, 2], none⟩]

private def linearBackwardHSettings : Settings :=
  { constants := [("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2),
      ("USE_FINAL_GRADIENT", 1), ("STORE_INITIAL_GRADIENT", 1)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def linearBackwardH : ComputeKernel :=
  let s := linearBackwardHSettings
  VeriTile.Bench.Repairs.ChunkLinearAttn.backwardHKernel
    { B := 1, H := 2, T := s.const "T", K := s.const "K", V := s.const "V", BT := s.const "BT",
      BK := s.const "BK", BV := s.const "BV", NT := s.const "NT" }
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.flag "USE_FINAL_GRADIENT")
    (s.flag "STORE_INITIAL_GRADIENT")

reflect_kernel linearBackwardH

private def linearBackwardHEntry := fixedEntry linearBackwardH.mirror [1, 1, 2]
  linearBackwardHSettings
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"incoming", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"terminalGradient", .fp32, [1, 2, 2, 2], none⟩]
  [⟨"historyGradient", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"initialGradient", .fp32, [1, 2, 2, 2], none⟩]

private def linearBackwardQKVSettings : Settings :=
  { constants := [("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def linearBackwardQKV : ComputeKernel :=
  let s := linearBackwardQKVSettings
  VeriTile.Bench.Repairs.ChunkLinearAttn.backwardQKVKernel
    { B := 1, H := 2, T := s.const "T", K := s.const "K", V := s.const "V", BT := s.const "BT",
      BK := s.const "BK", BV := s.const "BV", NT := s.const "NT" }
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)

reflect_kernel linearBackwardQKV

private def linearBackwardQKVEntry := fixedEntry linearBackwardQKV.mirror [1, 2, 2]
  linearBackwardQKVSettings
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"history", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"incoming", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"historyGradient", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valuePartials", .fp32, [1, 1, 2, 3, 2], none⟩]

private def retentionForwardOSettings : Settings :=
  { constants := [("H", 2), ("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def retentionForwardO : ComputeKernel :=
  let s := retentionForwardOSettings
  VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.forwardOKernel
    "q" "k" "v" "h" "o" (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d")
    (s.scalar "s_vo_h") (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "s_h_h")
    (s.scalar "s_h_t") (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "H") (s.const "T")
    (s.const "K") (s.const "V") (s.const "BT") (s.const "BK") (s.const "BV")

reflect_kernel retentionForwardO

private def retentionForwardOEntry := fixedEntry retentionForwardO.mirror [1, 2, 2]
  retentionForwardOSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"h", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"o", .fp32, [1, 2, 3, 2], none⟩]

private def retentionBackwardHSettings : Settings :=
  { constants := [("H", 2), ("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2),
      ("USE_FINAL_GRAD", 1)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def retentionBackwardH : ComputeKernel :=
  let s := retentionBackwardHSettings
  VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.backwardHKernel
    "q" "do" "dh" "d_ht" (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d")
    (s.scalar "s_vo_h") (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "s_h_h")
    (s.scalar "s_h_t") (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "H") (s.const "T")
    (s.const "K") (s.const "V") (s.const "BT") (s.const "BK") (s.const "BV") (s.const "NT")
    (s.flag "USE_FINAL_GRAD")

reflect_kernel retentionBackwardH

private def retentionBackwardHEntry := fixedEntry retentionBackwardH.mirror [1, 1, 2]
  retentionBackwardHSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"d_ht", .fp32, [1, 2, 2, 2], none⟩]
  [⟨"dh", .fp32, [1, 2, 4, 2], none⟩]

private def retentionBackwardQKVSettings : Settings :=
  { constants := [("H", 2), ("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def retentionBackwardQKV : ComputeKernel :=
  let s := retentionBackwardQKVSettings
  VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.backwardQKVKernel
    "q" "k" "v" "h" "do" "dh" "dq" "dk" "dv" (s.scalar "s_qk_h") (s.scalar "s_qk_t")
    (s.scalar "s_qk_d") (s.scalar "s_vo_h") (s.scalar "s_vo_t") (s.scalar "s_vo_d")
    (s.scalar "s_h_h") (s.scalar "s_h_t") (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)
    (s.const "H") (s.const "T") (s.const "K") (s.const "V") (s.const "BT") (s.const "BK")
    (s.const "BV") (s.const "NT")

reflect_kernel retentionBackwardQKV

private def retentionBackwardQKVEntry := fixedEntry retentionBackwardQKV.mirror [1, 2, 2]
  retentionBackwardQKVSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"h", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dh", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"dq", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dk", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 3, 2], none⟩]

private def retentionOpsForwardOSettings : Settings :=
  { constants := [("H", 2), ("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def retentionOpsForwardO : ComputeKernel :=
  let s := retentionOpsForwardOSettings
  VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.forwardOKernel
    "q" "k" "v" "h" "o" (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d")
    (s.scalar "s_vo_h") (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "s_h_h")
    (s.scalar "s_h_t") (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "H") (s.const "T")
    (s.const "K") (s.const "V") (s.const "BT") (s.const "BK") (s.const "BV")

reflect_kernel retentionOpsForwardO

private def retentionOpsForwardOEntry := fixedEntry retentionOpsForwardO.mirror [1, 2, 2]
  retentionOpsForwardOSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"h", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"o", .fp32, [1, 2, 3, 2], none⟩]

private def retentionOpsBackwardHSettings : Settings :=
  { constants := [("H", 2), ("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2),
      ("USE_FINAL_GRAD", 1), ("STORE_INITIAL_GRAD", 1)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def retentionOpsBackwardH : ComputeKernel :=
  let s := retentionOpsBackwardHSettings
  VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.backwardHKernel
    "q" "do" "dh" "d_ht" "d_h0" (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d")
    (s.scalar "s_vo_h") (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "s_h_h")
    (s.scalar "s_h_t") (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "H") (s.const "T")
    (s.const "K") (s.const "V") (s.const "BT") (s.const "BK") (s.const "BV") (s.const "NT")
    (s.flag "USE_FINAL_GRAD") (s.flag "STORE_INITIAL_GRAD")

reflect_kernel retentionOpsBackwardH

private def retentionOpsBackwardHEntry := fixedEntry retentionOpsBackwardH.mirror [1, 1, 2]
  retentionOpsBackwardHSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"d_ht", .fp32, [1, 2, 2, 2], none⟩]
  [⟨"dh", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"d_h0", .fp32, [1, 2, 2, 2], none⟩]

private def retentionOpsBackwardQKVSettings : Settings :=
  { constants := [("H", 2), ("T", 3), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2)]
    scalars := [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2), ("s_vo_d", 1),
      ("s_h_h", 8), ("s_h_t", 2), ("scale", 1 / 2)] }

def retentionOpsBackwardQKV : ComputeKernel :=
  let s := retentionOpsBackwardQKVSettings
  VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.backwardQKVKernel
    "q" "k" "v" "h" "do" "dh" "dq" "dk" "dv" (s.scalar "s_qk_h") (s.scalar "s_qk_t")
    (s.scalar "s_qk_d") (s.scalar "s_vo_h") (s.scalar "s_vo_t") (s.scalar "s_vo_d")
    (s.scalar "s_h_h") (s.scalar "s_h_t") (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ)
    (s.const "H") (s.const "T") (s.const "K") (s.const "V") (s.const "BT") (s.const "BK")
    (s.const "BV") (s.const "NT")

reflect_kernel retentionOpsBackwardQKV

private def retentionOpsBackwardQKVEntry := fixedEntry retentionOpsBackwardQKV.mirror [1, 2, 2]
  retentionOpsBackwardQKVSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"h", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dh", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"dq", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dk", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 3, 2], none⟩]

private def deltaBackwardSettings : Settings :=
  { constants := [("K", 2), ("V", 2), ("BK", 2), ("BV", 2), ("USE_INITIAL_STATE", 1), ("IS_HEADWISE_BETA",
      1), ("USE_DH0", 1), ("USE_DHT", 1)]
    scalars := [("s_qk_h", 6), ("s_vo_h", 6), ("NK", 1), ("scale", 1 / 2), ("B", 1), ("H", 2), ("T", 3)] }

def deltaBackward : ComputeKernel :=
  let s := deltaBackwardSettings
  VeriTile.Bench.Repairs.FusedRecurrentDelta.Runtime.backwardKernel
    "q" "k" "v" "beta" "dht" "dh0" "do" "dq" "dk" "dv" "dbeta" "h0" (s.scalar "s_qk_h")
    (s.scalar "s_vo_h") (s.scalar "NK") (s.scalar "B") (s.scalar "H") (s.scalar "T") (s.const "K")
    (s.const "V") (s.const "BK") (s.const "BV") (s.flag "USE_INITIAL_STATE")
    (s.flag "IS_HEADWISE_BETA") (s.flag "USE_DH0") (s.flag "USE_DHT")

reflect_kernel deltaBackward

private def deltaBackwardEntry := fixedEntry (bindFP32 deltaBackward.mirror deltaBackwardSettings ["scale"]) [1, 1, 2]
  deltaBackwardSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"beta", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"dht", .fp32, [1, 2, 2, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"h0", .fp32, [1, 2, 2, 2], none⟩]
  [⟨"dq", .fp32, [1, 1, 2, 3, 2], none⟩,
    ⟨"dk", .fp32, [1, 1, 2, 3, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 3, 2], none⟩,
    ⟨"dh0", .fp32, [1, 2, 2, 2], none⟩,
    ⟨"dbeta", .fp32, [1, 1, 1, 2, 3, 2], none⟩]

private def retentionRecurrentBackwardSettings : Settings :=
  { constants := [("BK", 2), ("BV", 2), ("DK", 2), ("DV", 2), ("USE_INITIAL_STATE", 1), ("USE_FINAL_GRAD",
      1)]
    scalars := [("s_do_b", 12), ("s_do_h", 6), ("s_do_t", 2), ("s_do_d", 1), ("s_df_b", 8), ("s_df_h", 4),
      ("s_df_k", 2), ("s_df_v", 1), ("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6),
      ("s_vo_t", 2), ("s_vo_d", 1), ("B", 1), ("H", 2), ("T", 3), ("scale", 1 / 2)] }

def retentionRecurrentBackward : ComputeKernel :=
  let s := retentionRecurrentBackwardSettings
  VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.backwardKernel
    "q" "k" "v" "do" "dq" "dk" "dv" "initial_state" "d_final_state" (s.scalar "s_do_b")
    (s.scalar "s_do_h") (s.scalar "s_do_t") (s.scalar "s_do_d") (s.scalar "s_df_b")
    (s.scalar "s_df_h") (s.scalar "s_df_k") (s.scalar "s_df_v") (s.scalar "s_qk_h")
    (s.scalar "s_qk_t") (s.scalar "s_qk_d") (s.scalar "s_vo_h") (s.scalar "s_vo_t")
    (s.scalar "s_vo_d") (s.scalar "B") (s.scalar "H") (s.scalar "T") (s.const "BK") (s.const "BV")
    (s.const "DK") (s.const "DV") (s.flag "USE_INITIAL_STATE") (s.flag "USE_FINAL_GRAD")

reflect_kernel retentionRecurrentBackward

private def retentionRecurrentBackwardEntry := fixedEntry (bindFP32 retentionRecurrentBackward.mirror retentionRecurrentBackwardSettings ["scale"]) [1, 1, 2]
  retentionRecurrentBackwardSettings
  [⟨"q", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"initial_state", .fp32, [1, 2, 2, 2], none⟩,
    ⟨"d_final_state", .fp32, [1, 2, 2, 2], none⟩]
  [⟨"dq", .fp32, [1, 1, 2, 3, 2], none⟩,
    ⟨"dk", .fp32, [1, 1, 2, 3, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 3, 2], none⟩]

private def gatedHistorySettings : Settings :=
  { constants := [("T", 4), ("K", 2), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2), ("NT", 2), ("PROGRAM_BASE",
      0), ("GATEK", 1), ("USE_INITIAL_STATE", 1), ("STORE_FINAL_STATE", 1)]
    scalars := [("s_k_h", 8), ("s_k_t", 2), ("s_k_d", 1), ("s_v_h", 8), ("s_v_t", 2), ("s_v_d", 1), ("s_h_h",
      8), ("s_h_t", 2), ("s_h_d", 1)] }

def gatedHistory : ComputeKernel :=
  let s := gatedHistorySettings
  (VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource.hKernel
    .fp32 .fp32 .fp32 .fp32 .fp32 "k" "v" "g" "h" "h0" "ht" (s.const "T") (s.const "K")
    (s.const "V") (s.const "BT") (s.const "BK") (s.const "BV") (s.const "NT")
    (s.const "PROGRAM_BASE") (s.flag "GATEK") (s.flag "USE_INITIAL_STATE")
    (s.flag "STORE_FINAL_STATE")).withScalarArguments
    [ScalarArgument.integer "s_k_h" (s.scalar "s_k_h"),
     ScalarArgument.integer "s_k_t" (s.scalar "s_k_t"),
     ScalarArgument.integer "s_k_d" (s.scalar "s_k_d"),
     ScalarArgument.integer "s_v_h" (s.scalar "s_v_h"),
     ScalarArgument.integer "s_v_t" (s.scalar "s_v_t"),
     ScalarArgument.integer "s_v_d" (s.scalar "s_v_d"),
     ScalarArgument.integer "s_h_h" (s.scalar "s_h_h"),
     ScalarArgument.integer "s_h_t" (s.scalar "s_h_t"),
     ScalarArgument.integer "s_h_d" (s.scalar "s_h_d")]

reflect_kernel gatedHistory

private def gatedHistoryEntry := fixedEntry gatedHistory.mirror [2]
  gatedHistorySettings
  [⟨"k", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"g", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"h0", .fp32, [1, 2, 2, 2], none⟩]
  [⟨"h", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"ht", .fp32, [1, 2, 2, 2], none⟩]

private def glaIntraSettings : Settings :=
  { constants := [("T", 4), ("K", 4), ("BT", 2), ("BC", 2), ("BK", 4)]
    scalars := [("s_k_h", 16), ("s_k_t", 4), ("scale", 1 / 2)] }

def glaIntra : ComputeKernel :=
  let s := glaIntraSettings
  VeriTile.Bench.Repairs.ChunkGlaFwd.intraOriginalKernel
    .fp32 .fp32 .fp32 "q" "k" "g" "A" (s.scalar "s_k_h") (s.scalar "s_k_t")
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "T") (s.const "K") (s.const "BT")
    (s.const "BC") (s.const "BK")

reflect_kernel glaIntra

private def glaIntraEntry := fixedEntry glaIntra.mirror [2, 1, 2]
  glaIntraSettings
  [⟨"q", .fp32, [1, 2, 4, 4], none⟩,
    ⟨"k", .fp32, [1, 2, 4, 4], none⟩,
    ⟨"g", .fp32, [1, 2, 4, 4], none⟩]
  [⟨"A", .fp32, [1, 2, 4, 2], none⟩]

private def glaSplitSettings : Settings :=
  { constants := [("T", 4), ("K", 4), ("BT", 2), ("BC", 2), ("BK", 2), ("NC", 1)]
    scalars := [("s_k_h", 16), ("s_k_t", 4), ("scale", 1 / 2)] }

def glaSplit : ComputeKernel :=
  let s := glaSplitSettings
  VeriTile.Bench.Repairs.ChunkGlaFwd.splitOriginalKernel
    .fp32 .fp32 .fp32 "q" "k" "g" "A" (s.scalar "s_k_h") (s.scalar "s_k_t")
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "T") (s.const "K") (s.const "BT")
    (s.const "BC") (s.const "BK") (s.const "NC")

reflect_kernel glaSplit

private def glaSplitEntry := fixedEntry glaSplit.mirror [2, 2, 2]
  glaSplitSettings
  [⟨"q", .fp32, [1, 2, 4, 4], none⟩,
    ⟨"k", .fp32, [1, 2, 4, 4], none⟩,
    ⟨"g", .fp32, [1, 2, 4, 4], none⟩]
  [⟨"A", .fp32, [2, 1, 2, 4, 2], none⟩]

private def glaMergeSettings : Settings :=
  { constants := [("T", 4), ("BT", 2), ("BC", 2), ("NK", 2)]
    scalars := [] }

def glaMerge : ComputeKernel :=
  let s := glaMergeSettings
  VeriTile.Bench.Repairs.ChunkGlaFwd.mergeOriginalKernel
    .fp32 "A" "A2" (s.const "T") (s.const "BT") (s.const "BC") (s.const "NK")

reflect_kernel glaMerge

private def glaMergeEntry := fixedEntry glaMerge.mirror [2, 1, 2]
  glaMergeSettings
  [⟨"A", .fp32, [2, 1, 2, 4, 2], none⟩]
  [⟨"A2", .fp32, [1, 2, 4, 2], none⟩]

private def glaOutputSettings : Settings :=
  { constants := [("T", 4), ("K", 4), ("V", 2), ("BT", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_k_h", 16), ("s_k_t", 4), ("s_v_h", 8), ("s_v_t", 2), ("s_h_h", 16), ("s_h_t", 2),
      ("scale", 1 / 2)] }

def glaOutput : ComputeKernel :=
  let s := glaOutputSettings
  VeriTile.Bench.Repairs.ChunkGlaFwd.outputOriginalKernel
    .fp32 .fp32 .fp32 .fp32 .fp32 "q" "v" "g" "h" "o" "A" (s.scalar "s_k_h") (s.scalar "s_k_t")
    (s.scalar "s_v_h") (s.scalar "s_v_t") (s.scalar "s_h_h") (s.scalar "s_h_t")
    (((s.scalars.lookup "scale").getD 0 : ℚ) : ℝ) (s.const "T") (s.const "K") (s.const "V")
    (s.const "BT") (s.const "BK") (s.const "BV")

reflect_kernel glaOutput

private def glaOutputEntry := fixedEntry glaOutput.mirror [1, 2, 2]
  glaOutputSettings
  [⟨"q", .fp32, [1, 2, 4, 4], none⟩,
    ⟨"v", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"g", .fp32, [1, 2, 4, 4], none⟩,
    ⟨"h", .fp32, [1, 2, 8, 2], none⟩,
    ⟨"A", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"o", .fp32, [1, 2, 4, 2], none⟩]

private def rotaryCachedSettings : Settings :=
  { constants := [("Q_HEAD_NUM", 2), ("K_HEAD_NUM", 1), ("HEAD_DIM", 4), ("BLOCK_PAIRS", 2)]
    scalars := [("q_token_stride", 8), ("q_head_stride", 4), ("k_token_stride", 4), ("k_head_stride", 4),
      ("head_dim_stride", 1), ("cos_token_stride", 2), ("cos_stride", 1), ("sin_token_stride", 2),
      ("sin_stride", 1), ("cacheb_stride", 8), ("cacheh_stride", 8), ("cachebs_stride", 4),
      ("cached_stride", 1), ("bts_stride", 2), ("btb_stride", 1), ("block_size", 2), ("q_total_tokens",
      4)] }

def rotaryCached : ComputeKernel :=
  let s := rotaryCachedSettings
  VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel
    { q := "q", k := "k", cos := "cos", sin := "sin"
      kv_cache := "kv_cache", BLOCK_TABLES := "BLOCK_TABLES", context_lengths := "context_lengths"
      q_token_stride := s.scalar "q_token_stride"
      q_head_stride := s.scalar "q_head_stride"
      k_token_stride := s.scalar "k_token_stride"
      k_head_stride := s.scalar "k_head_stride"
      head_dim_stride := s.scalar "head_dim_stride"
      cos_token_stride := s.scalar "cos_token_stride"
      cos_stride := s.scalar "cos_stride"
      sin_token_stride := s.scalar "sin_token_stride"
      sin_stride := s.scalar "sin_stride"
      cacheb_stride := s.scalar "cacheb_stride"
      cacheh_stride := s.scalar "cacheh_stride"
      cachebs_stride := s.scalar "cachebs_stride"
      cached_stride := s.scalar "cached_stride"
      bts_stride := s.scalar "bts_stride"
      btb_stride := s.scalar "btb_stride"
      block_size := s.scalar "block_size"
      q_total_tokens := s.scalar "q_total_tokens"
      Q_HEAD_NUM := s.const "Q_HEAD_NUM"
      K_HEAD_NUM := s.const "K_HEAD_NUM"
      HEAD_DIM := s.const "HEAD_DIM"
      BLOCK_PAIRS := s.const "BLOCK_PAIRS" }

reflect_kernel rotaryCached

private def rotaryCachedEntry := fixedEntry rotaryCached.mirror [2, 4]
  rotaryCachedSettings
  [⟨"q", .fp32, [4, 2, 4], none⟩,
    ⟨"k", .fp32, [4, 1, 4], none⟩,
    ⟨"cos", .fp32, [4, 2], none⟩,
    ⟨"sin", .fp32, [4, 2], none⟩,
    ⟨"BLOCK_TABLES", .int64, [4, 2], none⟩,
    ⟨"context_lengths", .int64, [4], none⟩]
  [⟨"q", .fp32, [4, 2, 4], none⟩,
    ⟨"kv_cache", .fp32, [2, 1, 2, 4], none⟩]

/-! ### chunk_retention -/

private def chunkRetentionSettings : Settings :=
  { constants := [("H", 2), ("T", 80), ("K", 65), ("V", 65), ("BT", 64), ("BK", 64), ("BV", 64),
      ("NT", 2), ("USE_INITIAL_STATE", 1), ("STORE_FINAL_STATE", 1)]
    scalars := [("s_qk_h", 5200), ("s_qk_t", 65), ("s_qk_d", 1), ("s_vo_h", 5200), ("s_vo_t", 65),
      ("s_vo_d", 1), ("s_h_h", 8450), ("s_h_t", 65)] }

def chunkRetention : ComputeKernel :=
  let s := chunkRetentionSettings
  VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.forwardHKernel
    "k" "v" "h" "initial_state" "final_state"
    (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d") (s.scalar "s_vo_h")
    (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "s_h_h") (s.scalar "s_h_t")
    (s.const "H") (s.const "T") (s.const "K") (s.const "V") (s.const "BT") (s.const "BK")
    (s.const "BV") (s.const "NT") (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE")

reflect_kernel chunkRetention

private def chunkRetentionEntry := fixedEntry chunkRetention.mirror [2, 2, 2]
  chunkRetentionSettings
  [⟨"k", .fp32, [1, 2, 80, 65], none⟩, ⟨"v", .fp32, [1, 2, 80, 65], none⟩,
    ⟨"initial_state", .fp32, [1, 2, 65, 65], none⟩]
  [⟨"h", .fp32, [1, 2, 130, 65], none⟩, ⟨"final_state", .fp32, [1, 2, 65, 65], none⟩]

/-! ### chunk_retention_ops -/

private def chunkRetentionOpsSettings : Settings :=
  { constants := [("H", 2), ("T", 80), ("K", 65), ("V", 65), ("BT", 64), ("BK", 64), ("BV", 64),
      ("NT", 2), ("USE_INITIAL_STATE", 1), ("STORE_FINAL_STATE", 1)]
    scalars := [("s_qk_h", 5200), ("s_qk_t", 65), ("s_qk_d", 1), ("s_vo_h", 5200), ("s_vo_t", 65),
      ("s_vo_d", 1), ("s_h_h", 8450), ("s_h_t", 65)] }

def chunkRetentionOps : ComputeKernel :=
  let s := chunkRetentionOpsSettings
  VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.forwardHKernel
    "k" "v" "h" "h0" "ht"
    (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d") (s.scalar "s_vo_h")
    (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "s_h_h") (s.scalar "s_h_t")
    (s.const "H") (s.const "T") (s.const "K") (s.const "V") (s.const "BT") (s.const "BK")
    (s.const "BV") (s.const "NT") (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE")

reflect_kernel chunkRetentionOps

private def chunkRetentionOpsEntry := fixedEntry chunkRetentionOps.mirror [2, 2, 2]
  chunkRetentionOpsSettings
  [⟨"k", .fp32, [1, 2, 80, 65], none⟩, ⟨"v", .fp32, [1, 2, 80, 65], none⟩,
    ⟨"h0", .fp32, [1, 2, 65, 65], none⟩]
  [⟨"h", .fp32, [1, 2, 130, 65], none⟩, ⟨"ht", .fp32, [1, 2, 65, 65], none⟩]

/-! ### diag_ssm_triton -/

private def diagSsmTritonSettings : Settings :=
  { constants := [("BLOCK_SIZE", 128)]
    scalars := [("length", 2), ("batch_size", 4), ("dim", 50)] }

def diagSsmTriton : ComputeKernel :=
  let s := diagSsmTritonSettings
  VeriTile.Bench.Repairs.DiagSsmTriton.forwardKernel
    VeriTile.Bench.TritonBenchG.DiagSsmTriton.TypedSource.Storage.fp32
    "s_ptr" "x_ptr" "lambda_ptr" "y_ptr" (s.scalar "length") (s.scalar "batch_size")
    (s.scalar "dim") (s.const "BLOCK_SIZE")

reflect_kernel diagSsmTriton

private def diagSsmTritonEntry := fixedEntry diagSsmTriton.mirror [2] diagSsmTritonSettings
  [⟨"s_ptr", .fp32, [4, 50], none⟩, ⟨"x_ptr", .fp32, [2, 4, 50], none⟩,
    ⟨"lambda_ptr", .fp32, [50], none⟩]
  [⟨"y_ptr", .fp32, [2, 4, 50], none⟩]

def diagSsmBackward : ComputeKernel :=
  let s := diagSsmTritonSettings
  VeriTile.Bench.Repairs.DiagSsmTriton.backwardKernel
    VeriTile.Bench.TritonBenchG.DiagSsmTriton.TypedSource.Storage.fp32
    "s_ptr" "lambda_ptr" "y_ptr" "grad_s_ptr" "grad_x_ptr" "grad_lambda_ptr" "grad_y_ptr"
    (s.scalar "length") (s.scalar "batch_size") (s.scalar "dim") (s.const "BLOCK_SIZE")

reflect_kernel diagSsmBackward

private def diagSsmBackwardEntry := fixedEntry diagSsmBackward.mirror [2] diagSsmTritonSettings
  [⟨"s_ptr", .fp32, [4, 50], none⟩,
    ⟨"lambda_ptr", .fp32, [50], none⟩,
    ⟨"y_ptr", .fp32, [2, 4, 50], none⟩,
    ⟨"grad_y_ptr", .fp32, [2, 4, 50], none⟩]
  [⟨"grad_s_ptr", .fp32, [4, 50], none⟩,
    ⟨"grad_x_ptr", .fp32, [2, 4, 50], none⟩,
    ⟨"grad_lambda_ptr", .fp32, [4, 50], none⟩]

def diagSsmForwardComplex : ComputeKernel :=
  let s := diagSsmTritonSettings
  VeriTile.Bench.Repairs.DiagSsmTriton.complexForwardKernel
    "s_ptr" "x_ptr" "y_ptr" "lambda_ptr"
    (s.scalar "length") (s.scalar "batch_size") (s.scalar "dim") (s.const "BLOCK_SIZE")

reflect_kernel diagSsmForwardComplex

private def diagSsmForwardComplexEntry := fixedEntry diagSsmForwardComplex.mirror [2] diagSsmTritonSettings
  [⟨"s_ptr", .fp32, [4, 50, 2], none⟩,
    ⟨"x_ptr", .fp32, [2, 4, 50, 2], none⟩,
    ⟨"lambda_ptr", .fp32, [50, 2], none⟩]
  [⟨"y_ptr", .fp32, [2, 4, 50, 2], none⟩]

def diagSsmBackwardComplex : ComputeKernel :=
  let s := diagSsmTritonSettings
  VeriTile.Bench.Repairs.DiagSsmTriton.complexBackwardKernel
    "s_ptr" "lambda_ptr" "y_ptr" "grad_s_ptr" "grad_x_ptr" "grad_lambda_ptr" "grad_y_ptr"
    (s.scalar "length") (s.scalar "batch_size") (s.scalar "dim") (s.const "BLOCK_SIZE")

reflect_kernel diagSsmBackwardComplex

private def diagSsmBackwardComplexEntry := fixedEntry diagSsmBackwardComplex.mirror [2] diagSsmTritonSettings
  [⟨"s_ptr", .fp32, [4, 50, 2], none⟩,
    ⟨"lambda_ptr", .fp32, [50, 2], none⟩,
    ⟨"y_ptr", .fp32, [2, 4, 50, 2], none⟩,
    ⟨"grad_y_ptr", .fp32, [2, 4, 50, 2], none⟩]
  [⟨"grad_s_ptr", .fp32, [4, 50, 2], none⟩,
    ⟨"grad_x_ptr", .fp32, [2, 4, 50, 2], none⟩,
    ⟨"grad_lambda_ptr", .fp32, [4, 50, 2], none⟩]

/-! ### fast_rope_embedding -/

private def fastRopeEmbeddingSettings (backward : Bool) : Settings :=
  { constants := [("head_dim", 6), ("n_heads", 5), ("BACKWARD_PASS", backward.toNat), ("BLOCK_SIZE", 4)]
    scalars := [("Q_row_stride", 30), ("cos_row_stride", 3), ("sin_row_stride", 3),
      ("seqlen", 2)] }

def fastRopeEmbedding (backward : Bool) : ComputeKernel :=
  let s := fastRopeEmbeddingSettings backward
  VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.ropeForKernel .fp32 .fp32 .fp32 "Q" "cos" "sin"
    (s.scalar "Q_row_stride") (s.scalar "cos_row_stride") (s.scalar "sin_row_stride")
    (s.scalar "seqlen") (s.const "head_dim") (s.const "n_heads") (s.const "BLOCK_SIZE")
    (s.flag "BACKWARD_PASS")

reflect_kernel fastRopeEmbedding

private def fastRopeEmbeddingEntry (backward : Bool) := fixedEntry (fastRopeEmbedding.mirror backward) [4, 2]
  (fastRopeEmbeddingSettings backward)
  [⟨"Q", .fp32, [4, 30], none⟩, ⟨"cos", .fp32, [2, 3], none⟩, ⟨"sin", .fp32, [2, 3], none⟩]
  [⟨"Q", .fp32, [4, 30], none⟩]

/-! ### fused_recurrent_delta -/

private def fusedRecurrentDeltaSettings : Settings :=
  { constants := [("K", 5), ("V", 10), ("BK", 8), ("BV", 8), ("USE_INITIAL_STATE", 1),
      ("STORE_FINAL_STATE", 1), ("IS_HEADWISE_BETA", 0)]
    scalars := [("s_qk_h", 15), ("s_vo_h", 30), ("scale", 3 / 8), ("B", 1), ("H", 2),
      ("T", 3)] }

def fusedRecurrentDelta : ComputeKernel :=
  let s := fusedRecurrentDeltaSettings
  VeriTile.Bench.Repairs.FusedRecurrentDelta.Runtime.forwardKernel
    "q" "k" "v" "beta" "o" "h0" "ht"
    (s.scalar "s_qk_h") (s.scalar "s_vo_h") (s.scalar "B") (s.scalar "H") (s.scalar "T")
    (s.const "K") (s.const "V") (s.const "BK") (s.const "BV")
    (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE") (s.flag "IS_HEADWISE_BETA")

reflect_kernel fusedRecurrentDelta

private def fusedRecurrentDeltaEntry :=
  fixedEntry (bindFP32 fusedRecurrentDelta.mirror fusedRecurrentDeltaSettings ["scale"])
    [2, 1, 2] fusedRecurrentDeltaSettings
  [⟨"q", .fp32, [1, 2, 3, 5], none⟩, ⟨"k", .fp32, [1, 2, 3, 5], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 10], none⟩, ⟨"beta", .fp32, [1, 2, 3], none⟩,
    ⟨"h0", .fp32, [1, 2, 5, 10], none⟩]
  [⟨"v", .fp32, [1, 2, 3, 10], none⟩, ⟨"o", .fp32, [1, 1, 2, 3, 10], none⟩,
    ⟨"ht", .fp32, [1, 2, 5, 10], none⟩]

/-! ### fused_recurrent_hgrn -/

private def fusedRecurrentHgrnSettings : Settings :=
  { constants := [("T", 3), ("D", 40), ("BD", 32), ("USE_INITIAL_STATE", 1),
      ("STORE_FINAL_STATE", 1)]
    scalars := [] }

def fusedRecurrentHgrn : ComputeKernel :=
  let s := fusedRecurrentHgrnSettings
  VeriTile.Bench.Repairs.FusedRecurrentHgrn.forwardKernel (s.const "T") (s.const "D")
    (s.const "BD") (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE")

reflect_kernel fusedRecurrentHgrn

private def fusedRecurrentHgrnEntry := fixedEntry fusedRecurrentHgrn.mirror [2, 2]
  fusedRecurrentHgrnSettings
  [⟨"x", .fp32, [2, 1, 3, 40], none⟩, ⟨"g", .fp32, [2, 1, 3, 40], none⟩,
    ⟨"h0", .fp32, [2, 1, 40], none⟩]
  [⟨"o", .fp32, [2, 1, 3, 40], none⟩, ⟨"ht", .fp32, [2, 1, 40], none⟩]

private def hgrnBackwardSettings : Settings :=
  { constants := [("T", 3), ("D", 40), ("BD", 32), ("USE_INITIAL_STATE", 1),
      ("USE_FINAL_GRAD", 1)]
    scalars := [] }

def hgrnBackward : ComputeKernel :=
  let s := hgrnBackwardSettings
  VeriTile.Bench.Repairs.FusedRecurrentHgrn.backwardKernel (s.const "T") (s.const "D")
    (s.const "BD") (s.flag "USE_INITIAL_STATE") (s.flag "USE_FINAL_GRAD")

reflect_kernel hgrnBackward

private def hgrnBackwardEntry := fixedEntry hgrnBackward.mirror [2, 2] hgrnBackwardSettings
  [⟨"g", .fp32, [2, 1, 3, 40], none⟩, ⟨"o", .fp32, [2, 1, 3, 40], none⟩,
    ⟨"do", .fp32, [2, 1, 3, 40], none⟩, ⟨"h0", .fp32, [2, 1, 40], none⟩,
    ⟨"dht", .fp32, [2, 1, 40], none⟩]
  [⟨"dx", .fp32, [2, 1, 3, 40], none⟩, ⟨"dg", .fp32, [2, 1, 3, 40], none⟩]

/-! ### fused_recurrent_retention -/

private def fusedRecurrentRetentionSettings : Settings :=
  { constants := [("BK", 4), ("BV", 32), ("DK", 4), ("DV", 40), ("USE_INITIAL_STATE", 1),
      ("STORE_FINAL_STATE", 1)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 4), ("s_qk_d", 1), ("s_vo_h", 120), ("s_vo_t", 40),
      ("s_vo_d", 1), ("B", 1), ("H", 2), ("T", 3), ("scale", 1 / 2)] }

def fusedRecurrentRetention : ComputeKernel :=
  let s := fusedRecurrentRetentionSettings
  VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.forwardKernel
    "q" "k" "v" "o" "initial_state" "final_state"
    (s.scalar "s_qk_h") (s.scalar "s_qk_t") (s.scalar "s_qk_d") (s.scalar "s_vo_h")
    (s.scalar "s_vo_t") (s.scalar "s_vo_d") (s.scalar "B") (s.scalar "H") (s.scalar "T")
    (s.const "BK") (s.const "BV") (s.const "DK") (s.const "DV")
    (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE")

reflect_kernel fusedRecurrentRetention

private def fusedRecurrentRetentionEntry :=
  fixedEntry (bindFP32 fusedRecurrentRetention.mirror fusedRecurrentRetentionSettings ["scale"])
    [2, 1, 2] fusedRecurrentRetentionSettings
  [⟨"q", .fp32, [1, 2, 3, 4], none⟩, ⟨"k", .fp32, [1, 2, 3, 4], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 40], none⟩, ⟨"initial_state", .fp32, [1, 2, 4, 40], none⟩]
  [⟨"o", .fp32, [1, 1, 2, 3, 40], none⟩, ⟨"final_state", .fp32, [1, 2, 4, 40], none⟩]

/-! ### fused_rotary_embedding -/

private def fusedRotaryEmbeddingSettings : Settings :=
  { constants := [("KV_GROUP_NUM", 2), ("HEAD_DIM", 6), ("BLOCK_HALF", 4), ("BLOCK_DIM", 8)]
    scalars := [("x", 2), ("q_token_stride", 24), ("q_head_stride", 6), ("q_dim_stride", 1),
      ("k_token_stride", 12), ("k_head_stride", 6), ("k_dim_stride", 1),
      ("v_token_stride", 12), ("v_head_stride", 6), ("v_dim_stride", 1),
      ("cos_token_stride", 4), ("cos_stride", 1), ("sin_token_stride", 4), ("sin_stride", 1),
      ("length_stride", 1), ("kcb_stride", 24), ("kch_stride", 12), ("kcsplit_x_stride", 4),
      ("kcs_stride", 2), ("kcd_stride", 1), ("vcb_stride", 24), ("vch_stride", 12),
      ("vcs_stride", 6), ("vcd_stride", 1), ("bts_stride", 2), ("btb_stride", 1),
      ("block_size", 2)] }

def fusedRotaryEmbedding : ComputeKernel :=
  let s := fusedRotaryEmbeddingSettings
  VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel
    { x := s.scalar "x"
      q_token_stride := s.scalar "q_token_stride", q_head_stride := s.scalar "q_head_stride"
      q_dim_stride := s.scalar "q_dim_stride"
      k_token_stride := s.scalar "k_token_stride", k_head_stride := s.scalar "k_head_stride"
      k_dim_stride := s.scalar "k_dim_stride"
      v_token_stride := s.scalar "v_token_stride", v_head_stride := s.scalar "v_head_stride"
      v_dim_stride := s.scalar "v_dim_stride"
      cos_token_stride := s.scalar "cos_token_stride", cos_stride := s.scalar "cos_stride"
      sin_token_stride := s.scalar "sin_token_stride", sin_stride := s.scalar "sin_stride"
      length_stride := s.scalar "length_stride"
      kcb_stride := s.scalar "kcb_stride", kch_stride := s.scalar "kch_stride"
      kcsplit_x_stride := s.scalar "kcsplit_x_stride", kcs_stride := s.scalar "kcs_stride"
      kcd_stride := s.scalar "kcd_stride"
      vcb_stride := s.scalar "vcb_stride", vch_stride := s.scalar "vch_stride"
      vcs_stride := s.scalar "vcs_stride", vcd_stride := s.scalar "vcd_stride"
      bts_stride := s.scalar "bts_stride", btb_stride := s.scalar "btb_stride"
      block_size := s.scalar "block_size"
      KV_GROUP_NUM := s.const "KV_GROUP_NUM", HEAD_DIM := s.const "HEAD_DIM"
      BLOCK_HALF := s.const "BLOCK_HALF", BLOCK_DIM := s.const "BLOCK_DIM" }

reflect_kernel fusedRotaryEmbedding

private def fusedRotaryEmbeddingEntry := fixedEntry fusedRotaryEmbedding.mirror [4, 4]
  fusedRotaryEmbeddingSettings
  [⟨"q", .fp32, [4, 4, 6], none⟩, ⟨"k", .fp32, [4, 2, 6], none⟩, ⟨"v", .fp32, [4, 2, 6], none⟩,
    ⟨"cos", .fp32, [5, 4], none⟩, ⟨"sin", .fp32, [5, 4], none⟩,
    ⟨"BLOCK_TABLES", .int32, [4, 2], none⟩, ⟨"context_lengths", .int32, [4], none⟩]
  [⟨"q", .fp32, [4, 4, 6], none⟩, ⟨"k_cache", .fp32, [2, 2, 3, 2, 2], none⟩,
    ⟨"v_cache", .fp32, [2, 2, 2, 6], none⟩]

/-! ### fused_rwkv6_kernel -/

private def fusedRwkv6KernelSettings : Settings :=
  { constants := [("B", 1), ("H", 2), ("T", 3), ("K", 5), ("V", 40), ("BK", 8), ("BV", 32),
      ("USE_INITIAL_STATE", 1), ("STORE_FINAL_STATE", 1), ("REVERSE", 0)]
    scalars := [("s_k_h", 15), ("s_v_h", 120), ("scale", 3 / 8)] }

def fusedRwkv6Kernel : ComputeKernel :=
  let s := fusedRwkv6KernelSettings
  VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.originalKernel
    "q" "k" "v" "w" "u" "o" "h0" "ht" (s.scalar "s_k_h") (s.scalar "s_v_h")
    (s.const "B") (s.const "H") (s.const "T") (s.const "K") (s.const "V") (s.const "BK")
    (s.const "BV") (s.flag "USE_INITIAL_STATE") (s.flag "STORE_FINAL_STATE") (s.flag "REVERSE")

reflect_kernel fusedRwkv6Kernel

private def fusedRwkv6KernelEntry :=
  fixedEntry (bindFP32 fusedRwkv6Kernel.mirror fusedRwkv6KernelSettings ["scale"])
    [2, 1, 2] fusedRwkv6KernelSettings
  [⟨"q", .fp32, [1, 2, 3, 5], none⟩, ⟨"k", .fp32, [1, 2, 3, 5], none⟩,
    ⟨"v", .fp32, [1, 2, 3, 40], none⟩, ⟨"w", .fp32, [1, 2, 3, 5], none⟩,
    ⟨"u", .fp32, [2, 5], none⟩, ⟨"h0", .fp32, [1, 2, 5, 40], none⟩]
  [⟨"o", .fp32, [1, 1, 2, 3, 40], none⟩, ⟨"ht", .fp32, [1, 2, 5, 40], none⟩]

/-! ### rbe_triton_transform -/

private def rbeTritonTransformSettings : Settings :=
  { constants := [("THETA", 10000), ("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_K", 1024)]
    scalars := [("M", 3), ("K", 131), ("stride_x_batch", 393), ("stride_x_m", 131),
      ("stride_x_n", 1), ("stride_out_batch", 393), ("stride_out_m", 131),
      ("stride_out_n", 1), ("start_token_position", 5)] }

/-- The Int runtime scalar `start_token_position`. -/
private def rbeTritonTransformInt (s : Settings) (key : String) : Int :=
  ((s.scalars.lookup key).getD 0).floor

def rbeTritonTransform : ComputeKernel :=
  let s := rbeTritonTransformSettings
  VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.typedKernel .fp32 "x_ptr" "out_ptr"
    (s.scalar "M") (s.scalar "K") (s.scalar "stride_x_batch") (s.scalar "stride_x_m")
    (s.scalar "stride_x_n") (s.scalar "stride_out_batch") (s.scalar "stride_out_m")
    (s.scalar "stride_out_n") (rbeTritonTransformInt s "start_token_position")
    -- The Real constexpr THETA is written as a cast of a rational, the literal form
    -- reflection reads.
    (((s.constants.lookup "THETA").getD 0 : ℚ) : ℝ)
    (s.const "BLOCK_SIZE_M") (s.const "BLOCK_SIZE_K")

reflect_kernel rbeTritonTransform

private def rbeTritonTransformEntry := fixedEntry rbeTritonTransform.mirror [2, 2]
  rbeTritonTransformSettings
  [⟨"x_ptr", .fp32, [2, 3, 131], none⟩]
  [⟨"out_ptr", .fp32, [2, 3, 131], none⟩]

/-! ### rope_backward_transform -/

private def ropeBackwardTransformSettings (backward : Bool) : Settings :=
  { constants := [("bs", 2), ("n_qh", 3), ("n_kh", 2), ("hd", 6), ("pad_n_qh", 4),
      ("pad_n_kh", 2), ("pad_hd", 8), ("BLOCK_SIZE", 4), ("BACKWARD_PASS", backward.toNat)]
    scalars := [("q_row_stride", 18), ("k_row_stride", 12), ("cos_row_stride", 1),
      ("cos_col_stride", 4), ("sin_row_stride", 3), ("sin_col_stride", 1), ("sl", 3)] }

def ropeBackwardTransform (backward : Bool) : ComputeKernel :=
  let s := ropeBackwardTransformSettings backward
  VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel .fp32 .fp32
    "q_ptr" "k_ptr" "cos" "sin"
    (s.scalar "q_row_stride") (s.scalar "k_row_stride") (s.scalar "cos_row_stride")
    (s.scalar "sin_row_stride") (s.scalar "cos_col_stride") (s.scalar "sin_col_stride")
    (s.scalar "sl") (s.const "bs") (s.const "n_qh")
    (s.const "n_kh") (s.const "hd") (s.const "pad_n_qh") (s.const "pad_n_kh")
    (s.const "pad_hd") (s.const "BLOCK_SIZE") (s.flag "BACKWARD_PASS")

reflect_kernel ropeBackwardTransform

private def ropeBackwardTransformEntry (backward : Bool) := fixedEntry (ropeBackwardTransform.mirror backward) [6]
  (ropeBackwardTransformSettings backward)
  [⟨"q_ptr", .fp32, [6, 18], none⟩, ⟨"k_ptr", .fp32, [6, 12], none⟩,
    ⟨"cos", .fp32, [3, 4], none⟩, ⟨"sin", .fp32, [4, 3], none⟩]
  [⟨"q_ptr", .fp32, [6, 18], none⟩, ⟨"k_ptr", .fp32, [6, 12], none⟩]

/-! ### rope_embedding -/

private def ropeEmbeddingSettings (backward : Bool) : Settings :=
  { constants := [("head_dim", 6), ("n_heads", 5), ("BACKWARD_PASS", backward.toNat), ("BLOCK_SIZE", 4),
      ("ROPE_GROUP_SIZE", 4)]
    scalars := [("Q_row_stride", 30), ("cos_row_stride", 3), ("sin_row_stride", 3),
      ("seqlen", 2)] }

def ropeEmbedding (backward : Bool) : ComputeKernel :=
  let s := ropeEmbeddingSettings backward
  VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel "Q" "cos" "sin"
    (s.scalar "Q_row_stride") (s.scalar "cos_row_stride") (s.scalar "sin_row_stride")
    (s.scalar "seqlen") (s.const "head_dim") (s.const "n_heads") (s.const "BLOCK_SIZE")
    (s.flag "BACKWARD_PASS") (s.const "ROPE_GROUP_SIZE")

reflect_kernel ropeEmbedding

private def ropeEmbeddingEntry (backward : Bool) := fixedEntry (ropeEmbedding.mirror backward) [4, 2] (ropeEmbeddingSettings backward)
  [⟨"Q", .fp32, [4, 30], none⟩, ⟨"cos", .fp32, [2, 3], none⟩, ⟨"sin", .fp32, [2, 3], none⟩]
  [⟨"Q", .fp32, [4, 30], none⟩]

/-! ### rope_transform -/

private def ropeTransformSettings (backward : Bool) : Settings :=
  { constants := [("bs", 2), ("n_qh", 3), ("n_kh", 2), ("hd", 6), ("pad_n_qh", 4),
      ("pad_n_kh", 2), ("pad_hd", 8), ("BLOCK_SIZE", 4), ("BACKWARD_PASS", backward.toNat)]
    scalars := [("q_row_stride", 18), ("k_row_stride", 12), ("cos_row_stride", 3),
      ("sin_row_stride", 3), ("sl", 3)] }

def ropeTransform (backward : Bool) : ComputeKernel :=
  let s := ropeTransformSettings backward
  VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel .fp32 .fp32
    "q_ptr" "k_ptr" "cos" "sin"
    (s.scalar "q_row_stride") (s.scalar "k_row_stride") (s.scalar "cos_row_stride")
    (s.scalar "sin_row_stride") (s.scalar "sl") (s.const "bs") (s.const "n_qh")
    (s.const "n_kh") (s.const "hd") (s.const "pad_n_qh") (s.const "pad_n_kh")
    (s.const "pad_hd") (s.const "BLOCK_SIZE") (s.flag "BACKWARD_PASS")

reflect_kernel ropeTransform

private def ropeTransformEntry (backward : Bool) := fixedEntry (ropeTransform.mirror backward) [6] (ropeTransformSettings backward)
  [⟨"q_ptr", .fp32, [6, 18], none⟩, ⟨"k_ptr", .fp32, [6, 12], none⟩,
    ⟨"cos", .fp32, [3, 3], none⟩, ⟨"sin", .fp32, [3, 3], none⟩]
  [⟨"q_ptr", .fp32, [6, 18], none⟩, ⟨"k_ptr", .fp32, [6, 12], none⟩]

/-! ### rotary_emb -/

private def rotaryEmbSettings : Settings :=
  { constants := [("BLOCK_HEAD", 4), ("BLOCK_SEQ", 16), ("BLOCK_PAIRS", 4)]
    scalars := [("stride_qbs", 30), ("stride_qh", 6), ("stride_qd", 1), ("stride_kbs", 12),
      ("stride_kh", 6), ("stride_kd", 1), ("stride_cosbs", 7), ("stride_cosd", 1),
      ("stride_sinbs", 8), ("stride_sind", 1), ("max_total_len", 17), ("ROTARY_DIM", 6),
      ("HEAD_Q", 5), ("HEAD_K", 2)] }

def rotaryEmb : ComputeKernel :=
  let s := rotaryEmbSettings
  VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel
    { Q := "Q", K := "K", Cos := "Cos", Sin := "Sin"
      stride_qbs := s.scalar "stride_qbs", stride_qh := s.scalar "stride_qh"
      stride_qd := s.scalar "stride_qd", stride_kbs := s.scalar "stride_kbs"
      stride_kh := s.scalar "stride_kh", stride_kd := s.scalar "stride_kd"
      stride_cosbs := s.scalar "stride_cosbs", stride_cosd := s.scalar "stride_cosd"
      stride_sinbs := s.scalar "stride_sinbs", stride_sind := s.scalar "stride_sind"
      max_total_len := s.scalar "max_total_len", ROTARY_DIM := s.scalar "ROTARY_DIM"
      HEAD_Q := s.scalar "HEAD_Q", HEAD_K := s.scalar "HEAD_K"
      BLOCK_HEAD := s.const "BLOCK_HEAD", BLOCK_SEQ := s.const "BLOCK_SEQ"
      BLOCK_PAIRS := s.const "BLOCK_PAIRS" }

reflect_kernel rotaryEmb

private def rotaryEmbEntry := fixedEntry rotaryEmb.mirror [2, 2] rotaryEmbSettings
  [⟨"Q", .fp32, [17, 5, 6], none⟩, ⟨"K", .fp32, [17, 2, 6], none⟩,
    ⟨"Cos", .fp32, [17, 7], none⟩, ⟨"Sin", .fp32, [17, 8], none⟩]
  [⟨"Q", .fp32, [17, 5, 6], none⟩, ⟨"K", .fp32, [17, 2, 6], none⟩]

/-! ### rotary_emb_nopad -/

private def rotaryEmbNopadSettings : Settings :=
  { constants := [("Q_HEAD_NUM", 4), ("KV_GROUP_NUM", 2), ("HEAD_DIM", 6), ("BLOCK_PAIRS", 4),
      ("BLOCK_TOKENS", 4)]
    scalars := [("q_token_stride", 24), ("q_head_stride", 6), ("k_token_stride", 12),
      ("k_head_stride", 6), ("head_dim_stride", 1), ("cos_token_stride", 4), ("cos_stride", 1),
      ("sin_token_stride", 4), ("sin_stride", 1), ("q_total_tokens", 6)] }

def rotaryEmbNopad : ComputeKernel :=
  let s := rotaryEmbNopadSettings
  VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel
    { q := "q", k := "k", cos := "cos", sin := "sin"
      q_token_stride := s.scalar "q_token_stride", q_head_stride := s.scalar "q_head_stride"
      k_token_stride := s.scalar "k_token_stride", k_head_stride := s.scalar "k_head_stride"
      head_dim_stride := s.scalar "head_dim_stride"
      cos_token_stride := s.scalar "cos_token_stride", cos_stride := s.scalar "cos_stride"
      sin_token_stride := s.scalar "sin_token_stride", sin_stride := s.scalar "sin_stride"
      q_total_tokens := s.scalar "q_total_tokens"
      Q_HEAD_NUM := s.const "Q_HEAD_NUM", KV_GROUP_NUM := s.const "KV_GROUP_NUM"
      HEAD_DIM := s.const "HEAD_DIM", BLOCK_PAIRS := s.const "BLOCK_PAIRS"
      BLOCK_TOKENS := s.const "BLOCK_TOKENS" }

reflect_kernel rotaryEmbNopad

private def rotaryEmbNopadEntry := fixedEntry rotaryEmbNopad.mirror [4, 2] rotaryEmbNopadSettings
  [⟨"q", .fp32, [6, 4, 6], none⟩, ⟨"k", .fp32, [6, 2, 6], none⟩, ⟨"cos", .fp32, [7, 4], none⟩,
    ⟨"sin", .fp32, [7, 4], none⟩]
  [⟨"q", .fp32, [6, 4, 6], none⟩, ⟨"k", .fp32, [6, 2, 6], none⟩]

/-! ### rotary_transform -/

private def rotaryTransformSettings : Settings :=
  { constants := [("BLOCK_K", 32), ("IS_SEQLEN_OFFSETS_TENSOR", 0), ("IS_VARLEN", 1),
      ("INTERLEAVED", 0), ("CONJUGATE", 0), ("BLOCK_M", 8)]
    scalars := [("SEQLEN_OFFSETS", 2), ("seqlen", 9), ("nheads", 2), ("rotary_dim", 6),
      ("seqlen_ro", 10), ("CACHE_KEY_SEQLEN", 0), ("stride_out_batch", 0),
      ("stride_out_seqlen", 12), ("stride_out_nheads", 6), ("stride_out_headdim", 1),
      ("stride_x_batch", 0), ("stride_x_seqlen", 12), ("stride_x_nheads", 6),
      ("stride_x_headdim", 1)] }

/-- `apply_rotary` with an integer `seqlen_offsets` launches the scalar-offset form
(`IS_SEQLEN_OFFSETS_TENSOR = False`); `CU_SEQLENS` is int32, so `wideCu = false`. -/
def rotaryTransform : ComputeKernel :=
  let s := rotaryTransformSettings
  VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel Bool.false Bool.false
    "OUT" "X" "COS" "SIN" "CU_SEQLENS" (s.scalar "SEQLEN_OFFSETS") (s.scalar "seqlen")
    (s.scalar "nheads") (s.scalar "rotary_dim") (s.scalar "seqlen_ro")
    (s.scalar "CACHE_KEY_SEQLEN") (s.scalar "stride_out_batch") (s.scalar "stride_out_seqlen")
    (s.scalar "stride_out_nheads") (s.scalar "stride_out_headdim") (s.scalar "stride_x_batch")
    (s.scalar "stride_x_seqlen") (s.scalar "stride_x_nheads") (s.scalar "stride_x_headdim")
    (s.const "BLOCK_K") (s.const "BLOCK_M") (s.flag "IS_VARLEN") (s.flag "INTERLEAVED")
    (s.flag "CONJUGATE")

reflect_kernel rotaryTransform

private def rotaryTransformEntry := fixedEntry rotaryTransform.mirror [2, 2, 2]
  rotaryTransformSettings
  [⟨"X", .fp32, [14, 2, 6], none⟩, ⟨"COS", .fp32, [10, 3], none⟩, ⟨"SIN", .fp32, [10, 3], none⟩,
    ⟨"CU_SEQLENS", .int32, [3], none⟩]
  [⟨"OUT", .fp32, [14, 2, 6], none⟩]

/-! ### rotary_transform_ops -/

private def rotaryTransformOpsSettings : Settings :=
  { constants := [("BLOCK_K", 32), ("IS_SEQLEN_OFFSETS_TENSOR", 1), ("IS_VARLEN", 1),
      ("INTERLEAVED", 1), ("CONJUGATE", 1), ("BLOCK_M", 4)]
    scalars := [("seqlen", 7), ("rotary_dim", 6), ("seqlen_ro", 9), ("stride_out_batch", 0),
      ("stride_out_seqlen", 12), ("stride_out_nheads", 6), ("stride_out_headdim", 1),
      ("stride_x_batch", 0), ("stride_x_seqlen", 12), ("stride_x_nheads", 6),
      ("stride_x_headdim", 1)] }

/-- `apply_rotary` with a tensor `seqlen_offsets` launches the tensor-offset form
(`IS_SEQLEN_OFFSETS_TENSOR = True`); `CU_SEQLENS` and the offsets are int32. -/
def rotaryTransformOps : ComputeKernel :=
  let s := rotaryTransformOpsSettings
  VeriTile.Bench.Repairs.RotaryTransformTileChecked.opsOriginalTensorKernel Bool.false Bool.false
    "OUT" "X" "COS" "SIN" "CU_SEQLENS" "SEQLEN_OFFSETS" (s.scalar "seqlen")
    (s.scalar "rotary_dim") (s.scalar "seqlen_ro") (s.scalar "stride_out_batch")
    (s.scalar "stride_out_seqlen") (s.scalar "stride_out_nheads") (s.scalar "stride_out_headdim")
    (s.scalar "stride_x_batch") (s.scalar "stride_x_seqlen") (s.scalar "stride_x_nheads")
    (s.scalar "stride_x_headdim") (s.const "BLOCK_K") (s.const "BLOCK_M") (s.flag "IS_VARLEN")
    (s.flag "INTERLEAVED") (s.flag "CONJUGATE")

reflect_kernel rotaryTransformOps

private def rotaryTransformOpsEntry := fixedEntry rotaryTransformOps.mirror [2, 2, 2]
  rotaryTransformOpsSettings
  [⟨"X", .fp32, [10, 2, 6], none⟩, ⟨"COS", .fp32, [9, 3], none⟩, ⟨"SIN", .fp32, [9, 3], none⟩,
    ⟨"CU_SEQLENS", .int32, [3], none⟩, ⟨"SEQLEN_OFFSETS", .int32, [2], none⟩]
  [⟨"OUT", .fp32, [10, 2, 6], none⟩]

/-! ### spinning_lock_reduction -/

/-! The pinned spinning-lock mirror is a control-source program (`reductionSource`), not a
`ComputeKernel`, so it is not reflected. This entry runs its checked lowering
(`SpinningLock.runKernel`). Partials, output and accumulator are binary64 floats; locks are
exact signed 32-bit words. Three schedules are registered (#1395):

* `spinning_lock_reduction` (`sequential`): the wrapper's two same-stream launches (`PHASE` 1,
  then 2), each program run to completion in ascending program order.
* `spinning_lock_reduction_round_robin`: both launches overlap; every program takes one step
  in turn, pid 0 to `num_sms - 1`, so producers and reducers interleave step by step.
* `spinning_lock_reduction_reducers_first`: both launches overlap; each reducer takes
  `stepBudget` steps, then each producer, then each reducer again.

The overlapping schedules drop the wrapper's same-stream order; they test the lock handshake
itself. A step is one event of the source controller (`SourceReader.stepPlan`). Their specs add
a `special` input class with locks 1, 2 and 4 ready at launch over nonzero P tiles: that state
is outside the wrapper's input guard (a ready lock must name a +0 tile) and exercises the
kernel launches directly. Only `reducers_first` turns it into nonzero sums. -/

section SpinningLock
open VeriTile.Bench.TritonBenchG.SpinningLock
open VeriTile.Bench.Repairs.SpinningLock

private def spinningLockSettings : Settings :=
  { constants := [("BLOCK_SIZE_M", 2), ("BLOCK_SIZE_N", 2), ("P_NEG", 0), ("C_NEG", 0),
      ("LOCK_NEG", 0)]
    scalars := [("num_sms", 6), ("k", 3), ("M", 3), ("N", 11), ("stride_cm", 11),
      ("stride_cn", 1)] }

private def spinningLockHost (s : Settings) : HostArgs :=
  { numSms := s.scalar "num_sms", groupK := s.scalar "k", m := s.scalar "M", n := s.scalar "N"
    strideM := s.scalar "stride_cm", strideN := s.scalar "stride_cn"
    bm := s.const "BLOCK_SIZE_M", bn := s.const "BLOCK_SIZE_N" }

private def wordAt (t : Tensor) (i : Nat) : Nat :=
  (t.data.extract (4 * i) (4 * i + 4)).data.foldr (fun b n => 256 * n + b.toNat) 0

private def fp32At (t : Tensor) (i : Int) : Float :=
  if 0 ≤ i && i.toNat < elementCount t.shape then
    (Float32.ofBits (wordAt t i.toNat).toUInt32).toFloat
  else Float.nan

private def packWords (words : List Nat) : ByteArray := Id.run do
  let mut bytes := ByteArray.empty
  for w in words do
    for j in [:4] do bytes := bytes.push (w >>> (8 * j)).toUInt8
  return bytes

/-- An upper bound on the steps one program takes when none of its polls fails. -/
private def stepBudget (h : HostArgs) : Nat :=
  10 * (8 + (h.groupK + 2) * (h.bm * h.bn + 4) + 2 * h.bm * h.bn)

/-- Run every program of one launch to completion, one after another. A program that
does not finish within `stepBudget` steps (a poll that can never succeed) fails the launch. -/
private def sequentialStage (h : HostArgs) (stage : Phased.Stage) (mem : Memory Float) :
    Except String (Memory Float) := do
  let schedule := (List.range h.numSms).flatMap (List.replicate (stepBudget h))
  let some (_, final) := runKernel ⟨0, (· + ·)⟩ h stage schedule mem
    | throw "spinning_lock_kernel: source lowering or static assertion failed"
  for p in List.range h.numSms do
    unless !Phased.selected h stage p || (final.pc p).phase == .done do
      throw s!"spinning_lock_kernel: program {p} did not finish in its sequential turn"
  return final.values.mem

private def sequential (h : HostArgs) (mem : Memory Float) : Except String (Memory Float) := do
  sequentialStage h .consumers (← sequentialStage h .producers mem)

/-- Run both launches on one shared memory, one step of program `p` per schedule entry. A
program is selected by exactly one launch (producers by `PHASE` 1, reducers by 2), so each
step runs the source plan of that launch on the shared state. Every program must finish. -/
private def overlapped (schedule : HostArgs → List Nat) (h : HostArgs) (mem : Memory Float) :
    Except String (Memory Float) := do
  let some plan := SourceReader.compile kernel
    | throw "spinning_lock_kernel: source lowering failed"
  unless [Phased.Stage.producers, .consumers].all
      (fun stage => SourceReader.evalB h stage 0 0 0 plan.assertion) do
    throw "spinning_lock_kernel: static assertion failed"
  let b : Backend Float := ⟨0, (· + ·)⟩
  let stage (p : Nat) : Phased.Stage := if Phased.selected h .consumers p then .consumers else .producers
  let final := (schedule h).foldl (fun s p => (SourceReader.runPlan b plan h (stage p) [p] s).2)
    (SourceReader.initialPlan b plan mem)
  for p in List.range h.numSms do
    unless (final.pc p).phase == .done do
      throw s!"spinning_lock_kernel: program {p} did not finish under this schedule"
  return final.values.mem

private def roundRobin (h : HostArgs) : List Nat :=
  (List.range (stepBudget h)).flatMap fun _ => List.range h.numSms

private def reducersFirst (h : HostArgs) : List Nat :=
  let (reducers, producers) := (List.range h.numSms).partition (Phased.selected h .consumers)
  [reducers, producers, reducers].flatMap (·.flatMap (List.replicate (stepBudget h)))

private def spinningLockEntry
    (execute : HostArgs → Memory Float → Except String (Memory Float)) : FileEntry where
  inputs := ["P", "C", "locks"]
  outputs := ["P", "C", "locks"]
  carrier := "binary64"
  run actual grid ts := do
    let settings := spinningLockSettings
    actual.check (settings.constants.map Prod.fst) (settings.scalars.map Prod.fst)
    unless settings.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
        settings.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
      throw "launch parameters do not match the registered specialization"
    let h := spinningLockHost settings
    unless grid == [h.numSms] do throw "spinning_lock_kernel expects grid (num_sms,)"
    let [P, C, locks] := ts | throw "expected P, C and locks"
    checkInput P .fp32 [h.numSms * h.bm * h.bn]
    checkInput C .fp32 [h.m, h.n]
    checkInput locks .int32 [h.numSms]
    let initial : Memory Float :=
      { partials := fp32At P, output := fp32At C
        locks := fun i =>
          if 0 ≤ i && i.toNat < h.numSms then BitVec.ofNat 32 (wordAt locks i.toNat) else 0 }
    let mem ← execute h initial
    let floats (count : Nat) (f : Int → Float) :=
      packWords ((List.range count).map fun i => (f i).toFloat32.toBits.toNat)
    return [⟨.fp32, P.shape, floats (h.numSms * h.bm * h.bn) mem.partials⟩,
      ⟨.fp32, C.shape, floats (h.m * h.n) mem.output⟩,
      ⟨.int32, locks.shape, packWords ((List.range h.numSms).map fun i => (mem.locks i).toNat)⟩]

end SpinningLock

/-! ### streamk_matmul -/

/-! The pinned stream-K mirror is three control-source launches (`first_waveSource`,
`reduce_streamkSource`, `full_tilesSource`, with the `mac_loop` and tile-mapping helpers)
that `SourceAdapter.decodeSources` lowers to a `Reader.Program`, not a `ComputeKernel`. This
entry executes that decoded program: every integer, pointer, mask, loop bound and branch is
evaluated from the decoded expressions. It runs the host `matmul._call` on one sequential
schedule: `first_wave`, `reduce_streamk`, then `full_tiles`, each program to completion in
ascending program order. The spec names `first_wave`, the first launch, and follows its
arguments; the other launches' arguments are the host's, derived from them. Values are
binary64: `acc += tl.dot(a, b)` adds the K-ascending binary64 dot, every store to C or
partials rounds once to FP32 (both are FP32 buffers), and `full_tiles` rounds its
accumulator to FP16 (`acc.to(tl.float16)`) before the store. The TF32 `tl.dot` of the hardware
default and of the vendored `Source` model (`mma8`) is not modelled. -/

section StreamK
open VeriTile.Bench.Repairs.StreamK.TileChecked
open VeriTile.Bench.Repairs.StreamK.TileChecked.Reader

/-- `Test.eval` is a `Prop`; this is its Boolean reading. -/
private def testB (env : Reader.Env) (l : Lanes) : Reader.Test → Bool
  | .eq a b => a.eval env l == b.eval env l
  | .ne a b => a.eval env l != b.eval env l
  | .lt a b => a.eval env l < b.eval env l
  | .gt a b => b.eval env l < a.eval env l
  | .and a b => testB env l a && testB env l b
  | .variable name => env name != 0

/-- Integer registers, held in a strict table: closure chains of `Reader.put` would
re-evaluate a bound expression at every lookup. A register the source never bound reads
as `missingSetting`. -/
private abbrev Regs := Std.HashMap String Nat

private def Regs.env (t : Regs) : Reader.Env := fun key => t.getD key missingSetting

private def Regs.bind (t : Regs) (name : String) (e : Reader.Expr) (l : Lanes) : Regs :=
  t.insert name (e.eval t.env l)

private def Regs.test (t : Regs) (l : Lanes) (c : Reader.Test) : Bool := testB t.env l c

/-- Round to binary16, to nearest with ties to even; overflow gives infinity. -/
private def toHalf (x : Float) : Float :=
  if x.isNaN || x.isInf || x == 0 then x else
    let q : Int := max (x.abs.frExp.2 - 11) (-24)
    let y := x.abs.scaleB (-q)
    let f := y.floor
    let r := if y - f > 0.5 || (y - f == 0.5 && (f / 2).floor * 2 != f) then f + 1 else f
    let v := if r.scaleB q > 65504 then 1 / 0 else r.scaleB q
    if x < 0 then -v else v

#guard toHalf 1 == 1 && toHalf (1 + Float.scaleB 1 (-11)) == 1 &&
  toHalf (1 + Float.scaleB 3 (-11)) == 1 + Float.scaleB 1 (-9) && toHalf (-65519) == -65504 &&
  toHalf 65520 == 1 / 0 && toHalf (Float.scaleB 1 (-25)) == 0 &&
  toHalf (Float.scaleB 3 (-26)) == Float.scaleB 1 (-24)

/-- The four buffers; a pointer is a buffer name with an element offset per lane. -/
private structure StreamKMemory where
  a : Array Float
  b : Array Float
  c : Array Float
  partials : Array Float

private abbrev StreamKPointer := String × (Lanes → Nat)

private def StreamKMemory.read (m : StreamKMemory) (p : StreamKPointer) (l : Lanes) :
    Except String Float := do
  let buffer ← match p.1 with
    | "A" => pure m.a | "B" => pure m.b | "C" => pure m.c | "partials" => pure m.partials
    | other => throw s!"stream-K: no buffer {other}"
  let some v := buffer[p.2 l]? | throw s!"stream-K: read of {p.1}[{p.2 l}] out of bounds"
  return v

/-- C and partials are FP32 buffers: a store rounds once. -/
private def StreamKMemory.write (m : StreamKMemory) (p : StreamKPointer) (l : Lanes) (v : Float) :
    Except String StreamKMemory := do
  let i := p.2 l
  let v := v.toFloat32.toFloat
  match p.1 with
  | "C" => if i < m.c.size then return { m with c := m.c.set! i v }
  | "partials" => if i < m.partials.size then return { m with partials := m.partials.set! i v }
  | _ => pure ()
  throw s!"stream-K: store to {p.1}[{i}] is not a C or partials element"

/-- Pointer registers; the kernel arguments start at offset 0 of their buffer. -/
private def argumentPointers (name : String) : Option StreamKPointer :=
  if ["A", "B", "C", "partials"].contains name then some (name, fun _ => 0) else none

private def pointerAt (pointers : String → Option StreamKPointer) (env : Lanes → Regs) :
    Reader.Pointer → Except String StreamKPointer
  | .variable name => match pointers name with
    | some p => .ok p
    | none => .error s!"stream-K: unbound pointer {name}"
  | .offset p e => do
    let (buffer, offset) ← pointerAt pointers env p
    return (buffer, fun l => offset l + e.eval (env l).env l)

private def setPointer (pointers : String → Option StreamKPointer) (name : String)
    (p : StreamKPointer) : String → Option StreamKPointer :=
  fun key => if key == name then some p else pointers key

/-- Bind an integer register, evaluated per lane. -/
private def bindLane (env : Lanes → Regs) (name : String) (e : Reader.Expr) : Lanes → Regs :=
  fun l => (env l).bind name e l

/-- `swizzle_tile` or `linear_tile`, chosen by the decoded `GROUP_M > 0` test. The helper's
locals stay in its own table; the caller receives only `pid_m` and `pid_n`. -/
private def tileOrigin (g : Reader.Geometry) (env : Regs) (l : Lanes) : Regs :=
  let mapping := if env.test l g.condition then g.swizzle else g.linear
  let helper := mapping.prepare.foldl (fun h (name, e) => h.bind name e l)
    (env.bind "tile_id" g.tile l)
  (env.insert "pid_m" (mapping.m.eval helper.env l)).insert "pid_n" (mapping.n.eval helper.env l)

/-- The shared tile body of `mac_loop` and `full_tiles`: tile mapping, lane registers,
input pointers, the zero accumulator and the K loop of masked loads and
`acc += tl.dot(a, b)`. Returns the lane environment and the row-major accumulator. -/
private def runTile (t : Reader.Tile) (env : Regs) (pid bm bn bk : Nat) (mem : StreamKMemory) :
    Except String ((Lanes → Regs) × Array Float) := do
  let lane (i j x : Nat) : Lanes := { pid := pid, m := i, n := j, k := x }
  let mapped := tileOrigin t.geometry env (lane 0 0 0)
  let env := bindLane (bindLane (bindLane (bindLane (bindLane (fun _ => mapped) "rm" t.rm)
    "rn" t.rn) "rk" t.rk) "step_a" t.stepA) "step_b" t.stepB
  let l0 := lane 0 0 0
  unless (t.zeroM.eval (env l0).env l0, t.zeroN.eval (env l0).env l0) == (bm, bn) do
    throw "stream-K: accumulator shape differs from the block"
  let mut pointers := setPointer argumentPointers "A" (← pointerAt argumentPointers env t.pointerA)
  pointers := setPointer pointers "B" (← pointerAt pointers env t.pointerB)
  let mut acc := Array.replicate (bm * bn) (0 : Float)
  let loop := t.loop
  for it in [loop.lo.eval (env l0).env l0 : loop.hi.eval (env l0).env l0] do
    let iterEnv := bindLane (fun l => (env l).insert loop.index it) "kk" loop.kk
    let left ← pointerAt pointers iterEnv loop.left
    let right ← pointerAt pointers iterEnv loop.right
    let mut next := acc
    for i in [:bm] do
      for j in [:bn] do
        let mut dot : Float := 0
        for x in [:bk] do
          let l := lane i j x
          let regs := iterEnv l
          let a ← if regs.test l loop.maskA then mem.read left l else pure 0
          let b ← if regs.test l loop.maskB then mem.read right l else pure 0
          dot := dot + a * b
        next := next.set! (i * bn + j) (acc[i * bn + j]! + dot)
    acc := next
    let advancedA ← pointerAt pointers iterEnv loop.advanceA
    let advancedB ← pointerAt pointers iterEnv loop.advanceB
    pointers := setPointer (setPointer pointers "A" advancedA) "B" advancedB
  return (env, acc)

/-- Store a row-major tile accumulator through a lane pointer, where `mask` holds. -/
private def storeTile (mem : StreamKMemory) (env : Lanes → Regs) (target : StreamKPointer)
    (mask : Option Reader.Test) (acc : Array Float) (pid bm bn : Nat) : Except String StreamKMemory := do
  let mut mem := mem
  for i in [:bm] do
    for j in [:bn] do
      let l : Lanes := { pid := pid, m := i, n := j }
      if mask.all ((env l).test l) then mem ← mem.write target l acc[i * bn + j]!
  return mem

/-- `mac_loop`: the terminal chunk stores its tile to C under the mask; any other chunk
stores its whole accumulator to the program's partials tile. -/
private def runMac (mac : Reader.Mac) (env : Regs) (pid bm bn bk : Nat) (mem : StreamKMemory) :
    Except String StreamKMemory := do
  let l0 : Lanes := { pid := pid }
  let (laneEnv, acc) ← runTile mac.core (env.bind "tile_id" mac.tile l0) pid bm bn bk mem
  if (laneEnv l0).test l0 mac.terminal then
    storeTile mem laneEnv (← pointerAt argumentPointers laneEnv mac.output) (some mac.mask) acc pid bm bn
  else
    let laneEnv := bindLane laneEnv "slots" mac.slots
    storeTile mem laneEnv (← pointerAt argumentPointers laneEnv mac.scratch) none acc pid bm bn

/-- One `first_wave` program: its chunk loop calls `mac_loop` with `program := pid`. -/
private def runFirst (prog : Reader.Program) (base : Regs) (pid bm bn bk : Nat) (mem : StreamKMemory) :
    Except String StreamKMemory := do
  let f := prog.first
  let l0 : Lanes := { pid := pid }
  let mut env := base.bind "pid" f.pid l0 |>.bind "start_iter" f.start l0 |>.bind "last_iter" f.stop l0
  let mut mem := mem
  -- the loop advances `start_iter` by at least one per chunk while it runs
  for _ in [:env.env "last_iter" - env.env "start_iter" + 1] do
    if env.test l0 f.condition then
      env := env.bind "end_iter" f.finish l0
      let macEnv := base.insert "program" (env.env "pid") |>.insert "start_iter" (env.env "start_iter")
        |>.insert "end_iter" (env.env "end_iter")
      mem ← runMac prog.mac macEnv pid bm bn bk mem
      env := env.bind "start_iter" f.advance l0
  if env.test l0 f.condition then throw s!"stream-K: first_wave program {pid} did not finish"
  return mem

/-- One `reduce_streamk` program (one stream-K tile): every program whose last chunk is a
nonterminal chunk of this tile adds its partials tile to C with `tl.atomic_add`. -/
private def runReduce (r : Reader.Reduce) (base : Regs) (pid bm bn : Nat) (mem : StreamKMemory) :
    Except String StreamKMemory := do
  let l0 : Lanes := { pid := pid }
  let env := tileOrigin r.geometry (base.bind "tile_id" r.tile l0) l0
  let env := bindLane (bindLane (bindLane (fun _ => env) "rm" r.rm) "rn" r.rn) "offsets" r.offsets
  let env : Lanes → Regs := fun l => let t := env l; t.insert "mask" (if t.test l r.mask then 1 else 0)
  let mut mem := mem
  for program in [r.lo.eval (env l0).env l0 : r.hi.eval (env l0).env l0] do
    let programEnv := bindLane (bindLane (bindLane (fun l => (env l).insert r.index program)
      "pid" r.pid) "begin" r.begin) "end" r.finish
    if (programEnv l0).test l0 r.condition then
      let laneEnv := bindLane programEnv "slots" r.slots
      let source ← pointerAt argumentPointers laneEnv r.load
      let target ← pointerAt argumentPointers laneEnv r.output
      for i in [:bm] do
        for j in [:bn] do
          let l : Lanes := { pid := pid, m := i, n := j }
          let contribution ← mem.read source l
          if (laneEnv l).test l r.atomicMask then
            mem ← mem.write target l ((← mem.read target l) + contribution)
  return mem

/-- One `full_tiles` program: a whole tile from K = 0, rounded to FP16, stored to C. -/
private def runFull (tile : Reader.Full) (base : Regs) (pid bm bn bk : Nat) (mem : StreamKMemory) :
    Except String StreamKMemory := do
  let l0 : Lanes := { pid := pid }
  let (laneEnv, acc) ← runTile tile.core (base.bind "tile_id" tile.tile l0) pid bm bn bk mem
  let laneEnv := bindLane (bindLane laneEnv "rm" tile.rematM) "rn" tile.rematN
  storeTile mem laneEnv (← pointerAt argumentPointers laneEnv tile.output) (some tile.mask)
    (acc.map toHalf) pid bm bn

private def streamKSettings : Settings :=
  { constants := [("BLOCK_M", 4), ("BLOCK_N", 4), ("BLOCK_K", 16), ("GROUP_M", 8)]
    scalars := [("M", 10), ("N", 9), ("K", 40), ("stride_am", 40), ("stride_ak", 1),
      ("stride_bk", 9), ("stride_bn", 1), ("stride_cm", 9), ("stride_cn", 1),
      ("total_full_tiles_streamk", 3), ("total_partial_tiles_streamk", 3),
      ("iters_per_tile", 3)] }

private def streamKEntry : FileEntry where
  inputs := ["A", "B", "C", "partials"]
  outputs := ["C", "partials"]
  carrier := "binary64"
  run actual grid ts := do
    let settings := streamKSettings
    actual.check (settings.constants.map Prod.fst) (settings.scalars.map Prod.fst)
    unless grid == [4] &&
        settings.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
        settings.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
      throw "grid or launch parameters do not match the registered specialization"
    let some prog := Reader.compile VeriTile.Bench.Repairs.StreamK.TileChecked.kernels | throw "stream-K: the decoded sources do not compile"
    let s := settings.const
    let v := settings.scalar
    let (bm, bn, bk, programs, iters) := (s "BLOCK_M", s "BLOCK_N", s "BLOCK_K", 4, v "iters_per_tile")
    let [A, B, C, P] := ts | throw "expected A, B, C and partials"
    checkInput A .fp32 [v "M", v "K"]
    checkInput B .fp32 [v "K", v "N"]
    checkInput C .fp32 [v "M", v "N"]
    checkInput P .fp32 [programs, bm, bn]
    -- host plan of `matmul._call`, recovered from the first_wave arguments
    let streamIters := v "total_full_tiles_streamk" * programs + v "total_partial_tiles_streamk"
    let tiles := (v "M" + bm - 1) / bm * ((v "N" + bn - 1) / bn)
    unless iters > 0 && streamIters % iters == 0 && streamIters / iters ≤ tiles do
      throw "stream-K: first_wave arguments are not a host plan"
    let streamTiles := streamIters / iters
    let base : Regs := (settings.constants ++ settings.scalars).foldl
      (fun t (key, _) => t.insert key (lookupNat (settings.constants ++ settings.scalars) key))
      (Std.HashMap.ofList [("total_tiles_streamk", streamTiles), ("total_programs_streamk", programs)])
    let floats (t : Tensor) := (Array.range (elementCount t.shape)).map fun (i : Nat) => fp32At t i
    let mut mem : StreamKMemory := ⟨floats A, floats B, floats C, floats P⟩
    if v "M" != 0 && v "N" != 0 then
      if streamTiles > 0 then
        for pid in [:programs] do mem ← runFirst prog base pid bm bn bk mem
        for pid in [:streamTiles] do mem ← runReduce prog.reduce base pid bm bn mem
      for pid in [:tiles - streamTiles] do mem ← runFull prog.«full» base pid bm bn bk mem
    let pack (xs : Array Float) := packWords (xs.toList.map (·.toFloat32.toBits.toNat))
    return [⟨.fp32, C.shape, pack mem.c⟩, ⟨.fp32, P.shape, pack mem.partials⟩]

end StreamK

/-- Every runnable Family C2 task, with the Lean source declaration its spec names. -/
def entries : List (String × String × FileEntry) :=
  [("chunk_bwd_dqkg",
    "VeriTile.Bench.Repairs.ChunkBwdDqkg.TypedSource.originalKernel",
    chunkBwdDqkgEntry),
   ("chunk_linear_attn_fwd_o",
    "VeriTile.Bench.Repairs.ChunkLinearAttn.forwardOKernel", linearForwardOEntry),
   ("chunk_linear_attn_bwd_dh",
    "VeriTile.Bench.Repairs.ChunkLinearAttn.backwardHKernel", linearBackwardHEntry),
   ("chunk_linear_attn_bwd_dqkv",
    "VeriTile.Bench.Repairs.ChunkLinearAttn.backwardQKVKernel", linearBackwardQKVEntry),
   ("chunk_retention_fwd_o",
    "VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.forwardOKernel", retentionForwardOEntry),
   ("chunk_retention_bwd_dh",
    "VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.backwardHKernel", retentionBackwardHEntry),
   ("chunk_retention_bwd_dqkv",
    "VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.backwardQKVKernel", retentionBackwardQKVEntry),
   ("chunk_retention_ops_fwd_o",
    "VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.forwardOKernel", retentionOpsForwardOEntry),
   ("chunk_retention_ops_bwd_dh",
    "VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.backwardHKernel", retentionOpsBackwardHEntry),
   ("chunk_retention_ops_bwd_dqkv",
    "VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.backwardQKVKernel", retentionOpsBackwardQKVEntry),
   ("fused_recurrent_delta_backward",
    "VeriTile.Bench.Repairs.FusedRecurrentDelta.Runtime.backwardKernel", deltaBackwardEntry),
   ("fused_recurrent_retention_backward",
    "VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.backwardKernel", retentionRecurrentBackwardEntry),
   ("chunk_gated_attention_h",
    "VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource.hKernel", gatedHistoryEntry),
   ("chunk_gla_fwd_intra",
    "VeriTile.Bench.Repairs.ChunkGlaFwd.intraOriginalKernel", glaIntraEntry),
   ("chunk_gla_fwd_split",
    "VeriTile.Bench.Repairs.ChunkGlaFwd.splitOriginalKernel", glaSplitEntry),
   ("chunk_gla_fwd_merge",
    "VeriTile.Bench.Repairs.ChunkGlaFwd.mergeOriginalKernel", glaMergeEntry),
   ("chunk_gla_fwd_output",
    "VeriTile.Bench.Repairs.ChunkGlaFwd.outputOriginalKernel", glaOutputEntry),
   ("rotary_emb_nopad_cached",
    "VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel", rotaryCachedEntry),
   ("chunk_delta_fwd",
    "VeriTile.Bench.Repairs.ChunkDeltaFwd.sourceKernel",
    chunkDeltaFwdEntry),
   ("chunk_gate_recurrence",
    "VeriTile.Bench.Repairs.ChunkGateRecurrence.Kernels.forwardKernel",
    chunkGateRecurrenceEntry),
   ("chunk_gated_attention",
    "VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource.cumKernel",
    chunkGatedAttentionEntry),
   ("chunk_gla_fwd",
    "VeriTile.Bench.Repairs.ChunkGlaFwd.interOriginalKernel",
    chunkGlaFwdEntry),
   ("chunk_gla_simple",
    "VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.originalKernel",
    chunkGlaSimpleEntry),
   ("chunk_linear_attn",
    "VeriTile.Bench.Repairs.ChunkLinearAttn.forwardHKernel",
    chunkLinearAttnEntry),
   ("chunk_retention",
    "VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.forwardHKernel",
    chunkRetentionEntry),
   ("chunk_retention_ops",
    "VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.forwardHKernel",
    chunkRetentionOpsEntry),
   ("diag_ssm_triton",
    "VeriTile.Bench.Repairs.DiagSsmTriton.forwardKernel",
    diagSsmTritonEntry),
   ("diag_ssm_triton_backward",
    "VeriTile.Bench.Repairs.DiagSsmTriton.backwardKernel", diagSsmBackwardEntry),
   ("diag_ssm_triton_forward_complex",
    "VeriTile.Bench.Repairs.DiagSsmTriton.complexForwardKernel", diagSsmForwardComplexEntry),
   ("diag_ssm_triton_backward_complex",
    "VeriTile.Bench.Repairs.DiagSsmTriton.complexBackwardKernel", diagSsmBackwardComplexEntry),
   ("fast_rope_embedding",
    "VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.ropeForKernel",
    fastRopeEmbeddingEntry false),
   ("fast_rope_embedding_backward",
    "VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.ropeForKernel",
    fastRopeEmbeddingEntry true),
   ("fused_recurrent_delta",
    "VeriTile.Bench.Repairs.FusedRecurrentDelta.Runtime.forwardKernel",
    fusedRecurrentDeltaEntry),
   ("fused_recurrent_hgrn",
    "VeriTile.Bench.Repairs.FusedRecurrentHgrn.forwardKernel",
    fusedRecurrentHgrnEntry),
   ("fused_recurrent_hgrn_backward",
    "VeriTile.Bench.Repairs.FusedRecurrentHgrn.backwardKernel", hgrnBackwardEntry),
   ("fused_recurrent_retention",
    "VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.forwardKernel",
    fusedRecurrentRetentionEntry),
   ("fused_rotary_embedding",
    "VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel",
    fusedRotaryEmbeddingEntry),
   ("fused_rwkv6_kernel",
    "VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.originalKernel",
    fusedRwkv6KernelEntry),
   ("rbe_triton_transform",
    "VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.typedKernel",
    rbeTritonTransformEntry),
   ("rope_backward_transform",
    "VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel",
    ropeBackwardTransformEntry true),
   ("rope_backward_transform_forward",
    "VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel",
    ropeBackwardTransformEntry false),
   ("rope_embedding",
    "VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel",
    ropeEmbeddingEntry false),
   ("rope_embedding_backward",
    "VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel",
    ropeEmbeddingEntry true),
   ("rope_transform",
    "VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel",
    ropeTransformEntry false),
   ("rope_transform_backward",
    "VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel",
    ropeTransformEntry true),
   ("rotary_emb",
    "VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel",
    rotaryEmbEntry),
   ("rotary_emb_nopad",
    "VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel",
    rotaryEmbNopadEntry),
   ("rotary_transform",
    "VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel",
    rotaryTransformEntry),
   ("rotary_transform_ops",
    "VeriTile.Bench.Repairs.RotaryTransformTileChecked.opsOriginalTensorKernel",
    rotaryTransformOpsEntry),
   ("spinning_lock_reduction",
    "VeriTile.Bench.Repairs.SpinningLock.reductionSource",
    spinningLockEntry sequential),
   ("spinning_lock_reduction_round_robin",
    "VeriTile.Bench.Repairs.SpinningLock.reductionSource",
    spinningLockEntry (overlapped roundRobin)),
   ("spinning_lock_reduction_reducers_first",
    "VeriTile.Bench.Repairs.SpinningLock.reductionSource",
    spinningLockEntry (overlapped reducersFirst)),
   ("streamk_matmul",
    "VeriTile.Bench.Repairs.StreamK.TileChecked.first_waveSource",
    streamKEntry)]

end VeriTile.Interp.Run.FamilyC2
