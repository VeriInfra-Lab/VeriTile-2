import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.SourceCasesFixed
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCuts
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.R5FastStep

/-! # D3 R5 (#1534): the lowered kernel past cut 7 on the fast path, UNSIGNED

CTA 0 of the lowered `SourceCasesFixed` kernel (rank 0, `has_input_off = false`) at its
7th cut. Through `Cursor.prepare` the L152 vector store stops kernel reduction in
`stepStmt`; through `prepareF` (equal to `Cursor.prepare`, `prepareF_eq`) it evaluates. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.R5FastWalk
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.R5FastStep

set_option maxRecDepth 100000

/-- The lowered kernel at the probe geometry (4 ranks, `num_warps = 32`). -/
def probeKernel (rank_in_row has_input_off : Bool) : Body :=
  all_to_all_v_2d_inter_node_kernel .i32 "profiler_buf" "in_splits_offsets" "trans_in_splits_offsets"
    "recv_splits_offsets" "out_splits_offsets" "per_node_offsets" "local_store_offset" "partial_sum_ptr"
    "send_recv_num_tokens" 0 1 "signal_pad" "grid_barrier_signal" "input" "output" "transfer_buffer"
    4 8 rank_in_row 1 2 1 has_input_off 32 1 1024

/-- `verbatimBlock` plus the kernel's one runtime scalar `stage = 0`. -/
def stageBlock (pid : Nat) : BlockState := (verbatimBlock pid).setReg "stage" .int [] (Tile.scalar 0)

/-- `n` cuts of the cursor, each continued without a read result. -/
noncomputable def walk (args : LaunchArgs) : Nat → Cursor → BlockState → Option (Cursor × BlockState)
  | 0, pc, st => some (pc, st)
  | k + 1, pc, st => do
    let p ← pc.prepare args st
    let (_, rest) ← p.next
    walk args k rest p.evaluated.state

/-- `walk` on the fast path. -/
noncomputable def walkF (args : LaunchArgs) : Nat → Cursor → BlockState → Option (Cursor × BlockState)
  | 0, pc, st => some (pc, st)
  | k + 1, pc, st => do
    let p ← prepareF pc args st
    let (_, rest) ← p.next
    walkF args k rest p.evaluated.state

theorem walkF_eq (args : LaunchArgs) : ∀ n pc st, walkF args n pc st = walk args n pc st := by
  intro n
  induction n with
  | zero => intro pc st; rfl
  | succ k ih => intro pc st; simp only [walkF, walk, prepareF_eq, ih]

/-- Whether the first `i` statements of the code at the 7th cut of CTA 0 evaluate. -/
noncomputable def cut7Take (i : Nat) : Option Bool := do
  let (pc, st) ← walkF (verbatimSliceArgs 0 0) 6 (probeKernel Bool.false Bool.false).start (stageBlock 0)
  let st' ← pc.enter st
  match pc.work with
  | .code (.code code :: _) :: _ => some (runF ⟨st', []⟩ (code.take i)).isSome
  | _ => none

/-- The 7th cut's code has two statements (the `last_stage` assignment and the L152 store). -/
theorem cut7_length :
    ((walkF (verbatimSliceArgs 0 0) 6 (probeKernel Bool.false Bool.false).start (stageBlock 0)).map
      fun x => match x.1.work with | .code (.code code :: _) :: _ => code.length | _ => 0) = some 2 := by
  d3_kernel_rfl

/-- Both statements, including the vector store, evaluate. -/
theorem cut7_evaluates : cut7Take 2 = some Bool.true := by d3_kernel_rfl

/-- Through the signed `Cursor.prepare`: CTA 0 emits 8 groups, past cut 7. -/
theorem cta0_eight_cuts :
    (walk (verbatimSliceArgs 0 0) 8 (probeKernel Bool.false Bool.false).start (stageBlock 0)).isSome = Bool.true := by
  rw [← walkF_eq]; d3_kernel_rfl

#print axioms walkF_eq
#print axioms cta0_eight_cuts
#print axioms cut7_evaluates

end VeriTile.Bench.MoeAllToAllInterNode.R5FastWalk
