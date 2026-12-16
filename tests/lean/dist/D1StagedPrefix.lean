import bench.dist.moe.all_to_all_single_2d.Proofs.StagedPrefix
import tests.lean.dist.D1Narrow

/-! #1472. The real local copy at fixed D1:177 runs inside S4.
The two-rank compiled sender fixture and the aggregate receive copy
follow it. This client checks one schedule, with no cross-call claim. -/

namespace VeriTile.Tests.D1StagedPrefix
open VeriTile.Dist VeriTile.Dist.Explore VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open HostBarrier (copyAgent sendAgent)
open Staging (book handoff)
open StagedPrefix (prepend Cuts)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open private explorer times replay replay_sound blocked from tests.lean.dist.D1Narrow

set_option maxHeartbeats 2000000
set_option maxRecDepth 16000

private abbrev zero : Fin two.W := ⟨0, by decide⟩
private abbrev one : Fin two.W := ⟨1, by decide⟩
private noncomputable abbrev model := prepend two (Grid.launch two 1 putCellWrites)

private noncomputable def probe : Explorable model where
  agents := explorer.agents
  starts := by
    intro a h
    apply explorer.starts
    simpa only [model, prepend, Option.isSome_map] using h
  footprint a pc σ :=
    match roleOf two.W a, pc with
    | some (.copy r), .done =>
      let offsets := List.range (two.totalSend r * two.H)
      offsets.map (regAddr r "input_tensor") ++ offsets.map (sendAddr r)
    | _, _ => explorer.footprint a pc σ
  footprint_iff := by
    intro a pc σ p
    simp only [model, prepend]
    generalize roleOf two.W a = role
    rcases role with _ | (_ | _ | _ | _) <;> cases pc <;>
      first | exact explorer.footprint_iff a _ σ p
            | simp [Params.stageSendSeg, Params.stageSendReads, Params.stageSendWrites, eq_comm]

/-- The private words start at zero. All source inputs and the stale
send, receive and output cells remain as supplied. -/
def initial (m : DistState) : DistState :=
  ((D1Narrow.cleared m).putCell (book 0).word (.of .nat 0)).putCell (book 1).word (.of .nat 0)

/-- Shift the old delivery tickets by the eight new history positions. -/
def schedule : Schedule :=
  times (copyAgent 0) 2 ++ times (sendAgent 0 0) 2 ++
  times (copyAgent 1) 2 ++ times (sendAgent 1 0) 2 ++
  D1Narrow.schedule.map fun
    | .delivery n => .delivery (n + 8)
    | .agent a => .agent a

private theorem success (m : DistState) :
    (replay probe schedule (model.initial (initial m))).isSome = true := by
  copy_kernel_rfl

private noncomputable def result (m : DistState) :=
  (replay probe schedule (model.initial (initial m))).get (success m)

private theorem completed (m : DistState) :
    Run model (model.initial (initial m)) schedule (result m) ∧ Complete (result m) := by
  obtain ⟨run, inside⟩ := replay_sound probe (probe.within_initial _) (cs := schedule)
    (Option.some_get (success m)).symm
  exact ⟨run, (probe.done_iff inside).mp (by copy_kernel_rfl)⟩

private def staging (s : Fin two.W) : History :=
  [.segment (copyAgent s) (two.stageSendReads s "input_tensor") (two.stageSendWrites s),
   .issued (copyAgent s) ⟨copyAgent s, (book s).release, .noValue⟩,
   .segment (sendAgent s 0) ∅ ∅]

private theorem stage_additive (s : Fin two.W) (r : Nat) :
    ∀ o ∈ staging s, o.onlyAddsTo (.word (book r).word) := by
  intro o ho
  simp only [staging, List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with rfl|rfl|rfl
  · simp [Occurrence.onlyAddsTo, Params.stageSendWrites, sendAddr, book]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, CurrentStreamOrder.Bookkeeping.release]
  · simp [Occurrence.onlyAddsTo]

/-- The rank-zero sender puts to rank one second, the rank-one sender
puts to rank zero first. Both issuers deliver their second put first. -/
def observed (h : History) : Prop :=
  Cuts two zero 0 (Grid.transfer two zero 0 one) h 0 1 3 11 12 ∧
  Cuts two one 0 (Grid.transfer two one 0 zero) h 4 5 7 16 20

private theorem seen (m : DistState) : observed (result m).history := by
  constructor
  · refine ⟨by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl,
      by copy_kernel_rfl, by decide, ?_⟩
    rw [show (result m).history.take 3 = staging zero by copy_kernel_rfl]
    exact stage_additive _ _
  · refine ⟨by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl,
      by copy_kernel_rfl, by decide, ?_⟩
    rw [show (result m).history.take 7 = staging zero ++
      [.issued (sendAgent 0 0) ⟨sendAgent 0 0, (book 0).acquire, .noValue⟩] ++ staging one
        by copy_kernel_rfl]
    intro o ho
    rcases List.mem_append.mp ho with old | recent
    · rcases List.mem_append.mp old with early | wait
      · exact stage_additive _ _ o early
      · obtain rfl := List.mem_singleton.mp wait
        trivial
    · exact stage_additive _ _ o recent

private theorem cells (m : DistState) (s d : Fin two.W)
    (i : Nat) (hi : i < two.count s d) (j : Fin two.H) :
    let off := (two.sendOffset s d + i) * two.H + j.val
    let source := m.cell (regAddr s "input_tensor" off)
    (result m).mem.cell (sendAddr s off) = source ∧
    (result m).mem.cell (recvAddr d ((s.val * two.M + i) * two.H + j.val)) = source ∧
    (result m).mem.cell (outAddr d ((two.recvOffset d s + i) * two.H + j.val)) = source := by
  have cap : i < 2 := by
    simp only [two] at hi
    split at hi <;> omega
  interval_cases i <;> fin_cases d <;> fin_cases s <;> fin_cases j <;>
    first | exact False.elim ((by decide : ¬ (1 < 1)) hi)
          | exact ⟨by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl⟩

/-- One completed 68-step schedule for arbitrary initial payloads.
The stage and waits occur in the history used for both S7 results. -/
theorem staged_run (m : DistState) :
    let l := prepend two (Sender.launch two 1 putCellWrites Sender.ready_shared)
    let input := tensor (W := 2) (H := 2) m "input_tensor"
    l.reach = .ownRank ∧ ∃ f, Run l (l.initial (initial m)) schedule f ∧ Complete f ∧
      f.history.length = 68 ∧ observed f.history ∧
      AllToAllV two.slottedLayout input (tensor f.mem "recv_buf") ∧
      AllToAllV two.compactLayout input (tensor f.mem "output") := by
  rw [Sender.launch_shared]
  obtain ⟨run, done⟩ := completed m
  refine ⟨rfl, result m, run, done, by copy_kernel_rfl, seen m, ?_, ?_⟩
  · intro s d i h j
    exact congrArg (fun v : MemCell => (v.readAs .bf16).join.getD 0) (cells m s d i h j).2.1
  · intro s d i h j
    exact congrArg (fun v : MemCell => (v.readAs .bf16).join.getD 0) (cells m s d i h j).2.2

/-- Distinct remote input values replace stale 77 on both ranks. The
B3(b) premise is needed only for the local HB conclusions. -/
theorem tagged_run :
    let l := prepend two (Sender.launch two 1 putCellWrites Sender.ready_shared)
    let start := initial D1Narrow.tagged
    start.cell (sendAddr zero 2) = .of .bf16 (some 77) ∧
    start.cell (sendAddr one 0) = .of .bf16 (some 77) ∧
    ∃ f, Run l (l.initial start) schedule f ∧ Complete f ∧ observed f.history ∧
      f.mem.cell (sendAddr zero 2) = .of .bf16 (some ((3 : Nat) : ℝ)) ∧
      f.mem.cell (recvAddr one 0) = .of .bf16 (some ((3 : Nat) : ℝ)) ∧
      f.mem.cell (outAddr one 0) = .of .bf16 (some ((3 : Nat) : ℝ)) ∧
      f.mem.cell (sendAddr one 0) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
      f.mem.cell (recvAddr zero 4) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
      f.mem.cell (outAddr zero 2) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
      (Assumption.same_rank_current_stream_order (handoff 0 0) →
        HB l f.history (sendAddr zero 2) 0 12) ∧
      (Assumption.same_rank_current_stream_order (handoff 1 0) →
        HB l f.history (sendAddr one 0) 4 20) := by
  rw [Sender.launch_shared]
  obtain ⟨run, done⟩ := completed D1Narrow.tagged
  obtain ⟨x, y, z⟩ := cells D1Narrow.tagged zero one 0 (by decide) zero
  obtain ⟨u, v, w⟩ := cells D1Narrow.tagged one zero 0 (by decide) zero
  refine ⟨by copy_kernel_rfl, by copy_kernel_rfl, _, run, done, seen _,
    x.trans ?_, y.trans ?_, z.trans ?_, u.trans ?_, v.trans ?_, w.trans ?_,
    fun h => StagedPrefix.ordered_put run (seen _).1 (by copy_kernel_rfl) h _,
    fun h => StagedPrefix.ordered_put run (seen _).2 (by copy_kernel_rfl) h _⟩ <;>
    copy_kernel_rfl

/-- The local sender cannot pass its wait after the actual copy segment
alone. The release enables that same waiting continuation. -/
theorem before_release_blocks (m : DistState) :
    let l := prepend two (Sender.launch two 1 putCellWrites Sender.ready_shared)
    let a := sendAgent 0 0
    let c := copyAgent 0
    ∃ s, Run l (l.initial (initial m)) [.agent c, .agent a] s ∧
      s.mem.cell (sendAddr zero 2) = m.cell (regAddr zero "input_tensor" 2) ∧
      (∀ t, ¬ step l s (.agent a) t) ∧
      ∃ t u, step l s (.agent c) t ∧ step l t (.agent a) u := by
  rw [Sender.launch_shared]
  let cs := [Choice.agent (copyAgent 0), .agent (sendAgent 0 0)]
  have ok : (replay probe cs (model.initial (initial m))).isSome = true := by copy_kernel_rfl
  let s := (replay probe cs (model.initial (initial m))).get ok
  obtain ⟨r,w⟩ := replay_sound probe (probe.within_initial _) (cs := cs) (Option.some_get ok).symm
  have released : (probe.move s (copyAgent 0)).isSome = true := by copy_kernel_rfl
  let t := (probe.move s (copyAgent 0)).get released
  have acquired : (probe.move t (sendAgent 0 0)).isSome = true := by copy_kernel_rfl
  exact ⟨s, r, by copy_kernel_rfl, blocked probe w (by copy_kernel_rfl), t, _,
    probe.move_sound (Option.some_get released).symm, probe.move_sound (Option.some_get acquired).symm⟩

#axiomsClean staged_run
/--
info: Trust assumptions used by staged_run:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_run

#axiomsClean tagged_run
/--
info: Trust assumptions used by tagged_run:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tagged_run

#axiomsClean before_release_blocks
/--
info: Trust assumptions used by before_release_blocks:
  none
-/
#guard_msgs in
#print_trust_assumptions before_release_blocks

end VeriTile.Tests.D1StagedPrefix
