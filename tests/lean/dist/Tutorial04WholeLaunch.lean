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

/-! ## Guarded dispatch and combine (#1452) -/
open WholeLaunch

/-- Both guarded bodies are safe on the existing zero-row fixture. -/
theorem guarded_fixture (c : Bool) (reach : ShmemReach)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (joinUse c d (stream d) (launchAt d) (readAt d))) :
    let l := guardedLaunch c 0 1 zero reach putCellWrites
    SoundLaunch l ∧ Safe l wholeState ∧ Completes l wholeState ∧
    CanCompleteFromEveryPrefix l wholeState := by
  have safe := guarded_safe (whole_admissible c) reach (whole_initialized c) (whole_fresh c)
    whole_join stream launchAt readAt orders
  exact ⟨guardedLaunch_soundLaunch .., safe, guarded_completes (whole_admissible c) reach whole_join safe,
    guarded_can_complete (whole_admissible c) reach whole_join⟩

/-- One row per route, distinct from the previous fixture's empty payloads.
Each source rank sends two rows, and the receive offsets are the source ranks. -/
noncomputable def payload : DistState :=
  { wholeState with cell := fun y =>
    match y.space, y.region with
    | .global _, "sum" => .of .int y.offset
    | .global r, "recv" => .of .int r
    | .global _, "send" => .of .bf16 (some 41)
    | _, _ => wholeState.cell y }

private theorem one_before (k : Nat) : HostLayout.before (fun _ => 1) k = k := by
  induction k <;> simp_all [HostLayout.before]

theorem payload_admissible (c : Bool) :
    WholeSim.Admissible c 0 1 (fun _ _ => 1) payload putCellWrites where
  fits := by
    intro s d
    show HostLayout.rows 1 (fun _ _ => 1) s d ≤ 4
    simp [HostLayout.rows, one_before]
  bound := by norm_num
  ranks := rfl
  entry q := by
    refine ⟨{ (default : BlockState) with mem := fun r o => payload.cell (ViewName.address (WholeView.agentOf q) r o) }, ?_⟩
    have h0 : WholePath.mstOf c (fun _ _ => 1) q = q.2.val := by
      cases c <;> simp [WholePath.mstOf, HostLayout.rows, one_before]
    have h1 : WholePath.rowsOf c (fun _ _ => 1) q = 1 := by
      cases c <;> simp [WholePath.rowsOf, HostLayout.rows, one_before]
    have h2 : WholePath.recvOf (fun _ _ => 1) q = q.1.val := by simp [WholePath.recvOf, one_before]
    rw [h0, h1, h2]
    apply BlockState.ext
    · intro r o
      rw [WholeSim.view_mem]
      simp only [WholePath.entry, BlockState.setReg]
      split_ifs with ha hb hc
      · obtain ⟨r⟩ := r; simp only at ha; obtain ⟨rfl, rfl⟩ := ha
        rw [WholeSim.address_plain q _ (by simp)]; rfl
      · obtain ⟨r⟩ := r; simp only at hb; obtain ⟨rfl, rfl⟩ := hb
        rw [WholeSim.address_plain q _ (by simp)]; rfl
      · obtain ⟨r⟩ := r; simp only at hc; obtain ⟨-, rfl, rfl⟩ := hc
        rw [WholeSim.address_plain q _ (by simp)]; rfl
      · rfl
    · intro d s n; rfl
    · intro x; cases x <;> rfl
    · intro r o; rfl
    · intro x; rfl
  keeps := putCellWrites_keeps

/-- At one row per route both launches can complete. Every projected
wait event, including the issuer quiet and host join, fires on this run. -/
theorem guarded_payload (c : Bool) (reach : ShmemReach) :
    let l := guardedLaunch c 0 1 (fun _ _ => 1) reach putCellWrites
    ∃ cs f, Run l (l.initial payload) cs f ∧ Complete f ∧
      ∀ a x, x ∈ HostReturnGrid.plan (WholeInit.proj c 0 1 (fun _ _ => 1)) a →
        x.event ∈ f.trace.map Prod.snd := by
  have hjoin : InitializedJoinWords 2 payload := fun _ => rfl
  obtain ⟨cs, f, run, done⟩ := guarded_can_complete (payload_admissible c) reach hjoin [] _ (.nil _)
  exact ⟨cs, f, run, done, guarded_plan_fires (payload_admissible c) reach run done⟩

/-- The dispatch route (0, 0) sees a slice [0, 5). -/
def fiveRows : DistState :=
  { wholeState with cell := fun y => if y.region = ⟨"sum"⟩ ∧ y.offset = 1 then .of .int (5 : Nat) else wholeState.cell y }

private theorem rejects_five : ¬ guardAccepts Bool.false (0, 0) fiveRows := by
  rintro ⟨bank, count, mst, rows, recv, b, _, hr, _, view⟩
  have cell (i : Nat) := congrArg (fun s : BlockState => (s.mem ⟨"sum"⟩ i).readAs .int) view
  have first : some (0 : Int) = some (Int.ofNat mst) := by
    have h := cell 0
    change (MemCell.of .int (0 : Nat)).readAs .int = (MemCell.of .int mst).readAs .int at h
    simpa only [MemCell.readAs_of_same] using h
  have last : some (5 : Int) = some (Int.ofNat (mst + rows)) := by
    have h := cell 1
    change (MemCell.of .int (5 : Nat)).readAs .int = (MemCell.of .int (mst + rows)).readAs .int at h
    simpa only [MemCell.readAs_of_same] using h
  have h₀ : 0 = mst := congrArg Int.toNat (Option.some.inj first)
  have h₁ : 5 = mst + rows := congrArg Int.toNat (Option.some.inj last)
  omega

open Classical in
/-- Mutate declared reads to be empty whenever the guard rejects. -/
noncomputable def hiddenReads : AgentProgram WholeLaunch.PC :=
  let p := guardedCta Bool.false (0, 0)
  { p with segment := fun pc =>
    { p.segment pc with reads := fun σ => if guardAccepts Bool.false (0, 0) σ then (p.segment pc).reads σ else ∅ } }

/-- With no reads on rejection, inputs differing only in the second
cumsum cell at this route must select the same continuation. They do not. -/
theorem hiddenReads_not_local : ¬ hiddenReads.NextLocal := by
  intro localNext
  let q : Route 2 := (0, 0)
  let pc := WholeLaunch.PC.src (WholeLaunch.body Bool.false 2).start
  have no : ((hiddenReads.segment pc).reads fiveRows) = ∅ := by
    simp [hiddenReads, rejects_five]
  have loc : DistState.SameLocal (hiddenReads.segment pc).agent fiveRows wholeState := by
    simp only [hiddenReads, pc, guardedCta, ↓reduceIte]
    rfl
  have eq := localNext pc fiveRows wholeState (by rw [no]; exact fun _ h => h.elim) loc
  have ok := admissible_accepts (whole_admissible Bool.false) q
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, next, _⟩ := stage_script ok
  change (guardedCta Bool.false q).next pc fiveRows = (guardedCta Bool.false q).next pc wholeState at eq
  have bad : ¬ guardAccepts Bool.false q fiveRows := rejects_five
  simp only [pc, guardedCta, ↓reduceIte, guardedNext, if_neg bad, if_pos ok, next] at eq
  split at eq <;> cases eq

/-- The public S7 dispatch and combine APIs both admit the nonempty
fixture under their registered stream-order hypotheses. -/
theorem guarded_public (reach : ShmemReach)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ c (d : Fin 2),
      Assumption.same_rank_current_stream_order (joinUse c d (stream d) (launchAt d) (readAt d))) :
    let l := fun c => guardedLaunch c 0 1 (fun _ _ => 1) reach putCellWrites
    ∃ csD fD csC fC, Run (l Bool.false) ((l Bool.false).initial payload) csD fD ∧ Complete fD ∧
      Run (l Bool.true) ((l Bool.true).initial payload) csC fC ∧ Complete fC ∧
      Safe (l Bool.false) payload ∧ Safe (l Bool.true) payload ∧
      AllToAllV (HostLayout.compact 2 1 (fun _ _ => 1))
        (Delivered.tensor (H := 128) (WholeInit.stage Bool.false 0 (fun _ _ => 1) payload) "src")
        (HostLayout.hostPacked 1 4 0 (Delivered.headerRead fD.mem) (Delivered.tensor fD.mem "dst")) ∧
      AllToAllV (HostLayout.compact 2 1 (fun _ _ => 1)).transpose
        (HostLayout.hostPacked 1 4 0 (Delivered.headerRead fD.mem)
          (Delivered.tensor (H := 128) (WholeInit.stage Bool.true 0 (fun _ _ => 1) payload) "src"))
        (Delivered.tensor fC.mem "dst") := by
  have init (c : Bool) : (WholeInit.proj c 0 1 (fun _ _ => 1)).InitializedSignals payload :=
    fun _ => ⟨0, rfl⟩
  have fresh (c : Bool) : FreshSignals (WholeInit.proj c 0 1 (fun _ _ => 1)) payload := by
    intro q
    change some (0 : Nat) ≠ some 1
    decide
  have join : InitializedJoinWords 2 payload := fun _ => rfl
  obtain ⟨⟨sd, dispatch⟩, ⟨csD, fD, rd, doneD, _⟩, _⟩ :=
    guardedLaunch_dispatch_correct 0 1 _ reach putCellWrites payload (payload_admissible Bool.false)
      (init _) (fresh _) join stream launchAt readAt (orders _)
  obtain ⟨⟨sc, combine⟩, ⟨csC, fC, rc, doneC, _⟩, _⟩ :=
    guardedLaunch_combine_correct 0 1 1 _ reach reach putCellWrites putCellWrites payload payload
      (payload_admissible Bool.false) (payload_admissible Bool.true)
      (init _) (fresh _) join stream launchAt readAt (orders _) rd doneD
  obtain ⟨_, transposed, result⟩ := combine csC fC rc doneC
  rw [transposed] at result
  exact ⟨csD, fD, csC, fC, rd, doneD, rc, doneC, sd, sc, (dispatch csD fD rd doneD).2, result⟩

#axiomsClean guarded_public
#print_trust_assumptions guarded_public
#axiomsClean guarded_fixture
#axiomsClean payload_admissible
#axiomsClean guarded_payload
#axiomsClean hiddenReads_not_local
#print_trust_assumptions guarded_fixture
#print_trust_assumptions guarded_payload
#print_trust_assumptions hiddenReads_not_local
end VeriTile.Tests.Tutorial04WholeLaunch
