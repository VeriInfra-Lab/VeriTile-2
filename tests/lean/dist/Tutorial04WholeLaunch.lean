import bench.dist.tutorials.T04.Correct
import bench.dist.tutorials.T04.Proofs.WholeDrop
import tests.lean.dist.FetchAddObservation

/-!
# T04 whole lowered K6 launch: concrete instance, controls and the drop-quiet mutation (#1373, step 6)

* `putCellWrites_keeps`: the writer of the K6 test clients (`FetchAddObservation.putCellWrites`)
  keeps the rank count, so `Admissible` holds for it.
* `wholeState`, `whole_admissible`, `whole_initialized`, `whole_fresh`, `whole_join`: a
  two-rank state at bank 0, round count 1 and expert counts 0 that meets every hypothesis of
  `wholeLaunch_dispatch_correct` except the named B3(b) assumption
  `same_rank_current_stream_order`, which stays a premise as in the other K6 tests.
* `whole_dispatch_run`: at that state a complete, race-free run of the whole launch exists,
  and every complete run meets the S7 dispatch result.
* `whole_complete_run`: at that state a complete run exists without the B3(b) premise
  (`whole_can_complete` on the empty prefix).
* `whole_not_soundLaunch` (control): the whole launch is not a `SoundLaunch`. Its CTA program
  runs the raw `agentProgram`, whose `prepare` guard reads the rank count, which
  `NextLocal` does not allow.
* `whole_unquiet_not_drf` (mutation): without the b1 quiet the whole launch at the same state
  is not race free.
-/

namespace VeriTile.Tests.Tutorial04WholeLaunch
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04 VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private prepareIn from VeriTile.Staging.Dist.TritonDistProgram

/-- The K6 test clients' writer keeps the rank count. -/
theorem putCellWrites_keeps : WholeSim.KeepsRanks putCellWrites := fun _ _ _ => rfl

/-- Expert counts zero. -/
abbrev zero : Nat → Nat → Nat := fun _ _ => 0

/-- Two ranks; signal and join words hold natural zero, every other cell integer zero; every
agent has the CTA entry registers at bank 0 and round count 1. -/
def wholeState : DistState where
  numRanks := 2
  cell y := if y.region = ⟨"flag"⟩ ∨ y.region = ⟨"t04_host_join"⟩ then .of .nat (0 : Nat) else .of .int (0 : Nat)
  context a := ⟨WholeSim.exRegs a 0 1, fun _ _ => 0, fun i => if i = 0 then 2 else 1⟩

theorem whole_entry (c : Bool) (q : Route 2) :
    wholeState.view (WholeView.agentOf q) =
      WholePath.entry c q 0 1 (WholePath.mstOf c zero q) (WholePath.rowsOf c zero q) (WholePath.recvOf zero q)
        { (default : BlockState) with mem := fun r o => wholeState.cell (ViewName.address (WholeView.agentOf q) r o) } := by
  have h0 : WholePath.mstOf c zero q = 0 := by
    cases c <;> simp [WholePath.mstOf, HostLayout.rows, WholeSim.before_zero]
  have h1 : WholePath.rowsOf c zero q = 0 := by
    cases c <;> simp [WholePath.rowsOf, HostLayout.rows, WholeSim.before_zero]
  have h2 : WholePath.recvOf zero q = 0 := by simp [WholePath.recvOf, WholeSim.before_zero]
  rw [h0, h1, h2]
  apply BlockState.ext
  · intro r o
    rw [WholeSim.view_mem]
    simp only [WholePath.entry, BlockState.setReg]
    split_ifs with ha hb hc
    · obtain ⟨r⟩ := r; simp only at ha; obtain ⟨rfl, -⟩ := ha
      rw [WholeSim.address_plain q o (by simp)]; simp [wholeState]
    · obtain ⟨r⟩ := r; simp only at hb; obtain ⟨rfl, -⟩ := hb
      rw [WholeSim.address_plain q o (by simp)]; simp [wholeState]
    · obtain ⟨r⟩ := r; simp only at hc; obtain ⟨-, rfl, -⟩ := hc
      rw [WholeSim.address_plain q o (by simp)]; simp [wholeState]
    · rfl
  · intro d s n; rfl
  · intro x; cases x <;> rfl
  · intro r o; rfl
  · intro x; rfl

/-- **Non-vacuity of the whole launch's hypotheses.** -/
theorem whole_admissible (c : Bool) : WholeSim.Admissible c 0 1 zero wholeState putCellWrites where
  fits := by
    intro s d
    show HostLayout.rows 1 zero s d ≤ 4
    simp [HostLayout.rows, WholeSim.before_zero]
  bound := by norm_num
  ranks := rfl
  entry q := ⟨_, whole_entry c q⟩
  keeps := putCellWrites_keeps

theorem whole_initialized (c : Bool) : (WholeInit.proj c 0 1 zero).InitializedSignals wholeState :=
  fun _ => ⟨0, by simp [wholeState, GridSignals.word]⟩

theorem whole_fresh (c : Bool) : FreshSignals (WholeInit.proj c 0 1 zero) wholeState := by
  intro _; simp [wholeState, GridSignals.word, WholePath.geom]

theorem whole_join : InitializedJoinWords 2 wholeState := by
  intro _; simp [wholeState, HostReturnGrid.joinWord]

/-- **A complete whole run at `W = 2`.** At the witness state, a complete race-free run of the
whole lowered dispatch launch exists, every complete run executes each rank's host read and
meets the S7 dispatch result, and every reachable prefix completes. -/
theorem whole_dispatch_run (reach : ShmemReach)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (joinUse Bool.false d (stream d) (launchAt d) (readAt d))) :
    let l := WholeLaunch.launch (WholeInit.proj Bool.false 0 1 zero) reach putCellWrites
    (∃ cs f, Run l (l.initial wholeState) cs f ∧ Complete f ∧ ¬ DataRace l f.history) ∧
    DRF l wholeState ∧ CanCompleteFromEveryPrefix l wholeState ∧
    (∀ cs f, Run l (l.initial wholeState) cs f → Complete f →
      AllToAllV (HostLayout.compact 2 1 zero)
        (Delivered.tensor (H := 128) (WholeInit.stage Bool.false 0 zero wholeState) "src")
        (HostLayout.hostPacked 1 4 0 (Delivered.headerRead f.mem) (Delivered.tensor f.mem "dst"))) := by
  obtain ⟨drf, -, spec, completes, can⟩ := wholeLaunch_dispatch_correct 0 1 zero reach putCellWrites wholeState
    (whole_admissible Bool.false) (whole_initialized Bool.false) (whole_fresh Bool.false) whole_join
    stream launchAt readAt orders
  exact ⟨completes, drf, can, fun cs f run done => (spec cs f run done).2⟩

/-- **A complete whole run without the B3(b) premise.** `whole_can_complete` on the empty
prefix: at the witness state the whole lowered dispatch launch has a complete run, with no
`same_rank_current_stream_order` premise. -/
theorem whole_complete_run (reach : ShmemReach) :
    let l := WholeLaunch.launch (WholeInit.proj Bool.false 0 1 zero) reach putCellWrites
    ∃ cs f, Run l (l.initial wholeState) cs f ∧ Complete f :=
  WholeCorrect.whole_can_complete (whole_admissible Bool.false) reach whole_join [] _ (Run.nil _)

/-- **Control: the whole launch is not a `SoundLaunch`.** At the witness state, CTA `(0, 0)`'s
first step issues the first event of its plan; with the rank count changed, which
`NextLocal` must ignore, the `prepare` guard fails and the program issues its exit release. -/
theorem whole_not_soundLaunch (reach : ShmemReach) (w : CellWrites) :
    ¬ SoundLaunch (WholeLaunch.launch (WholeInit.proj Bool.false 0 1 zero) reach w) := by
  intro hsound
  let q : Route 2 := (0, 0)
  have hnl := hsound.localNext (Delivered.owner q)
  let τ : DistState := { wholeState with numRanks := 0 }
  obtain ⟨b, hb⟩ := (whole_admissible Bool.false).entry q
  obtain ⟨e, k1, evs, -, -, -, next, -, -, plan, -⟩ :=
    WholeSim.stage_run (whole_admissible Bool.false).fits (whole_admissible Bool.false).bound rfl hb
  have hσ := WholeView.cta_emit (c := Bool.false) (wq := Bool.true) next
  have hτ : (WholeLaunch.ctaProgram Bool.false q).next (.src (WholeLaunch.body Bool.false 2).start) τ =
      .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => .done) := by
    apply WholeView.cta_finish
    simp [agentProgram, prepareIn, WholeLaunch.args, τ]
  have hp : (WholeLaunch.launch (WholeInit.proj Bool.false 0 1 zero) reach w).program (Delivered.owner q) =
      WholeLaunch.ctaProgram Bool.false q := WholeLaunch.program_owner (WholeInit.proj Bool.false 0 1 zero) reach w q
  rw [hp] at hnl
  have hag : ((WholeLaunch.ctaProgram Bool.false q).segment (.src (WholeLaunch.body Bool.false 2).start)).agent =
      Delivered.owner q := rfl
  have hsl : DistState.SameLocal (Delivered.owner q) wholeState τ := by
    unfold DistState.SameLocal; rfl
  have heq := hnl (.src (WholeLaunch.body Bool.false 2).start) wholeState τ (fun _ _ => rfl) (by rw [hag]; exact hsl)
  rw [hσ, hτ] at heq
  have hx : SiteEvent.emission (Delivered.owner q) e = HostReturnGrid.ctaExit q := (Next.emitGroup.inj heq).1
  have hhead := congrArg List.head? plan
  simp only [List.map_cons, List.head?_cons] at hhead
  rw [hx] at hhead
  simp [GridCompleted.Params.ctaCode, GridCompleted.Params.arrive, HostReturnGrid.ctaExit,
    HostReturnGrid.joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at hhead

/-- **Mutation: dropping the b1 quiet.** Without the quiet spliced after the fence, the whole
dispatch launch at the witness state is not race free. -/
theorem whole_unquiet_not_drf (reach : ShmemReach) :
    ¬ DRF (WholeLaunch.launch { WholeInit.proj Bool.false 0 1 zero with withQuiet := Bool.false } reach
      putCellWrites) wholeState :=
  WholeDrop.whole_unquiet_racy (whole_admissible Bool.false) reach whole_join

#axiomsClean putCellWrites_keeps
#axiomsClean whole_admissible
#axiomsClean whole_initialized
#axiomsClean whole_fresh
#axiomsClean whole_join
#axiomsClean whole_dispatch_run
#axiomsClean whole_complete_run
#axiomsClean whole_not_soundLaunch
#axiomsClean whole_unquiet_not_drf
#print_trust_assumptions whole_dispatch_run
#print_trust_assumptions whole_complete_run
#print_trust_assumptions whole_not_soundLaunch
#print_trust_assumptions whole_unquiet_not_drf

end VeriTile.Tests.Tutorial04WholeLaunch
