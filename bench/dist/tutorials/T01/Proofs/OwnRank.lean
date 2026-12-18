import bench.dist.tutorials.T01.Proofs.WholeJudgment
import bench.dist.tutorials.T02.Proofs.OwnRank

/-! K1 with own-rank SHMEM reach (#1794). The scheduler and its continuations
are unchanged. The fixed program does issue a SHMEM fence, but that fence
cannot release a counter. We transfer only the program-order and reads-from
paths used by the K1 history invariant. -/

namespace VeriTile.Bench.T01.Fixed.OwnRank
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution ConsumerOutput SourceProgress SlotProtocol WholeBridge WholeJudgment
open VeriTile.Dist.ReachTransfer
open private stateInv_init stateInv_step from bench.dist.tutorials.T01.Proofs.WholeBridge
open private HistInv HistInv.noRace histInv_run T01NoRace T01HB T01DirectHB
  from bench.dist.tutorials.T01.Proofs.WholeJudgment

private def AtomicReleases (h : History) : Prop :=
  ∀ x ∈ h, ∀ a e, x.event? = some (a, e) → ∀ c o, e.releaseOf? ≠ some (c, .shmem o)

/-- The actual source cuts exclude delivery and SHMEM counter publication. -/
private theorem atomicReleases (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    AtomicReleases f.history := by
  suffices aux : ∀ {s f : Config Cursor} {cs : Schedule} {ph : CTA → Phase},
      StateInv rd initial s ph → AtomicReleases s.history →
      Run (hostLaunch rd physicalWriter) s cs f → AtomicReleases f.history from
    aux (stateInv_init rd hinit) (by intro x hx; cases hx) run
  intro s f cs ph inv hist path
  induction path generalizing ph with
  | nil => exact hist
  | @cons s t u c cs st _ ih =>
    obtain ⟨ph', inv', _⟩ := stateInv_step inv st
    apply ih inv'
    cases st with
    | @deliver pre post o b old hout =>
      rw [inv.pending] at hout; cases pre <;> simp at hout
    | segment =>
      intro x hx
      rcases List.mem_append.mp hx with old | one
      · exact hist x old
      · obtain rfl := List.mem_singleton.mp one
        intro a e h; cases h
    | @fire a head tail k final values pc _ group =>
      obtain ⟨q, rfl⟩ : ∃ q : CTA, ctaAgent q = a := by
        by_contra hno
        rw [inv.outsideNone a (fun q eq => hno ⟨q, eq⟩)] at pc
        cases pc
      rw [(inv.ctas q).2.1] at pc
      have shape : tail = [] ∧ ∀ c o, head.event.releaseOf? ≠ some (c, .shmem o) := by
        cases hph : ph q with
        | entry | done => rw [hph] at pc; cases pc
        | iter j kind =>
          rw [hph] at pc
          cases kind <;> simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq,
            reduceCtorEq] at pc <;> try contradiction
          all_goals
            obtain ⟨rfl, rfl, _⟩ := pc
            exact ⟨rfl, fun _ _ h => by cases h⟩
      obtain ⟨rfl, hrel⟩ := shape
      cases group with
      | cons _ _ _ _ rest =>
        cases rest
        intro x hx
        rcases List.mem_append.mp hx with old | one
        · exact hist x old
        · obtain rfl := List.mem_singleton.mp one
          intro b e eq
          cases eq
          exact hrel

/-- Atomic release/acquire pairs retain their scope tests at own-rank reach. -/
private theorem directAt {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hist : AtomicReleases h) (edge : T01DirectHB l h p i j) :
    HB { l with reach := .ownRank } h p i j := by
  obtain ⟨x, y, hi, hj, lt, po | ⟨c, m, a, b, er, ea, hr, ha, rel, sync, rf⟩⟩ := edge
  · exact .single ⟨x, y, hi, hj, lt, Or.inl po⟩
  · apply SyncEdge.hb_of_readsFrom _ hr ha rel rf
    obtain ⟨c', m₁, m₂, hrel, hacq, pairs⟩ := sync
    refine ⟨c', m₁, m₂, hrel, hacq, ?_⟩
    cases m₁ with
    | shmem o =>
      rw [hi] at hr
      exact (hist x (List.mem_of_getElem? hi) a er hr c' o hrel).elim
    | plain => exact pairs
    | atomic => cases m₂ <;> exact pairs

/-- Every finite-input complete run yields the previous rank's payload. -/
theorem complete_output_matches (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr d i k) = .real v)
    {cs : Schedule} {f : Config Cursor}
    (run : Run { hostLaunch rd physicalWriter with reach := .ownRank }
      (({ hostLaunch rd physicalWriter with reach := .ownRank } : Launch Cursor).initial initial) cs f) (hcomp : Complete f) :
    OutputMatches 2 initial f.mem :=
  WholeBridge.complete_output_matches rd hinit finiteInput (runAt .global run) hcomp

/-- Output for the pinned two-rank, forty-CTA fixture. -/
theorem host_complete_output_matches (rd : DL.WaitReading) {cs : Schedule} {f : Config Cursor}
    (run : Run { hostLaunch rd physicalWriter with reach := .ownRank }
      (({ hostLaunch rd physicalWriter with reach := .ownRank } : Launch Cursor).initial hostState) cs f) (hcomp : Complete f) :
    OutputMatches 2 hostState f.mem :=
  complete_output_matches rd hostInit_hostState finiteInput_hostState run hcomp

/-- Each raw source prefix extends to a completed run on the same launch. -/
theorem canComplete_of_hostInit (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    CanCompleteFromEveryPrefix { hostLaunch rd physicalWriter with reach := .ownRank } initial := by
  intro cs f run
  obtain ⟨rest, g, cont, done_⟩ := WholeBridge.canComplete_of_hostInit rd hinit cs f (runAt .global run)
  exact ⟨rest, g, runAt .ownRank cont, done_⟩

/-- Every conflicting pair in a reachable history remains ordered. -/
theorem hostLaunch_drf (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    DRF { hostLaunch rd physicalWriter with reach := .ownRank } initial := by
  intro cs f run
  have hist := atomicReleases rd hinit (runAt .global run)
  obtain ⟨_, inv⟩ := histInv_run rd hinit (runAt .global run)
  rintro ⟨i, j, x, y, p, k, k', m, m', lt, hi, hj, ax, ay, wr, na, unordered⟩
  apply unordered
  have edge := HistInv.noRace inv i j x y p k k' m m' lt hi hj ax ay wr na
  clear lt hi hj unordered
  induction edge with
  | single d => exact directAt hist d
  | tail _ d ih => exact ih.trans (directAt hist d)

/-- Fault freedom of all raw source prefixes. -/
theorem hostLaunch_noFault (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run { hostLaunch rd physicalWriter with reach := .ownRank }
      (({ hostLaunch rd physicalWriter with reach := .ownRank } : Launch Cursor).initial initial) cs f) :
    ¬ Fault { hostLaunch rd physicalWriter with reach := .ownRank } f :=
  fun fault => WholeJudgment.hostLaunch_noFault rd hinit (runAt .global run) (restoreFault fault)

/-- On the reachable-cursor launch the seven structural obligations also hold.
The postcondition covers all items and lanes and the terminal signal table. -/
theorem hostLocal_judgment (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    (hfin : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr d i k) = .real v) :
    ImplementsAll { hostLocalLaunch rd physicalWriter with reach := .ownRank } initial
      (fun f => OutputMatches 2 initial f.mem ∧
        ∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat =
          some (Generations.terminalValue p.val)) ∧
    Completes { hostLocalLaunch rd physicalWriter with reach := .ownRank } initial ∧
    CanCompleteFromEveryPrefix { hostLocalLaunch rd physicalWriter with reach := .ownRank } initial := by
  obtain ⟨⟨⟨sound, _, safe⟩, post⟩, _, progress⟩ := WholeJudgment.hostLocal_judgment rd hinit hfin
  have drf : DRF { hostLocalLaunch rd physicalWriter with reach := .ownRank } initial := by
    intro cs f run
    obtain ⟨g, raw, sim⟩ := hostLocal_sim_forward rd hinit (runAt .global run)
    rw [show f.history = g.history from congrArg Machine.history sim.machine]
    exact hostLaunch_drf rd hinit cs g (runAt .ownRank raw)
  have can : CanCompleteFromEveryPrefix { hostLocalLaunch rd physicalWriter with reach := .ownRank }
      initial := by
    intro cs f run
    obtain ⟨rest, g, cont, done_⟩ := progress cs f (runAt .global run)
    exact ⟨rest, g, runAt .ownRank cont, done_⟩
  obtain ⟨cs, f, run, done_⟩ := can [] _ (.nil _)
  exact ⟨⟨⟨soundAt .ownRank sound, drf,
     fun c g h fault => safe c g (runAt .global h) (restoreFault fault)⟩,
     fun c g h => post c g (runAt .global h)⟩, ⟨cs, f, run, done_, drf cs f run⟩, can⟩

#axiomsClean atomicReleases
/--
info: Trust assumptions used by atomicReleases:
  none
-/
#guard_msgs in
#print_trust_assumptions atomicReleases
#axiomsClean directAt
/--
info: Trust assumptions used by directAt:
  none
-/
#guard_msgs in
#print_trust_assumptions directAt
#axiomsClean complete_output_matches
/--
info: Trust assumptions used by complete_output_matches:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_output_matches
#axiomsClean host_complete_output_matches
/--
info: Trust assumptions used by host_complete_output_matches:
  none
-/
#guard_msgs in
#print_trust_assumptions host_complete_output_matches
#axiomsClean canComplete_of_hostInit
/--
info: Trust assumptions used by canComplete_of_hostInit:
  none
-/
#guard_msgs in
#print_trust_assumptions canComplete_of_hostInit
#axiomsClean hostLaunch_drf
/--
info: Trust assumptions used by hostLaunch_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions hostLaunch_drf
#axiomsClean hostLaunch_noFault
/--
info: Trust assumptions used by hostLaunch_noFault:
  none
-/
#guard_msgs in
#print_trust_assumptions hostLaunch_noFault
#axiomsClean hostLocal_judgment
/--
info: Trust assumptions used by hostLocal_judgment:
  none
-/
#guard_msgs in
#print_trust_assumptions hostLocal_judgment

end VeriTile.Bench.T01.Fixed.OwnRank

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.OwnRank.complete_output_matches ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch,
   VeriTile.Bench.T01.Fixed.OutputMatches,
   VeriTile.Bench.T01.Fixed.PayloadTrace.Item,
   VeriTile.Bench.T01.Fixed.PayloadTrace.Lane,
   VeriTile.Bench.T01.Fixed.PayloadTrace.inputAddr,
   VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach.ownRank,
   VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.real]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.OwnRank.host_complete_output_matches ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch,
   VeriTile.Bench.T01.Fixed.Execution.hostState,
   VeriTile.Bench.T01.Fixed.OutputMatches,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach.ownRank]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.OwnRank.canComplete_of_hostInit ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch,
   VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.ShmemReach.ownRank]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.OwnRank.hostLaunch_drf ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch,
   VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.DRF,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.ShmemReach.ownRank]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.OwnRank.hostLaunch_noFault ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch,
   VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Fault,
   VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach.ownRank]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.OwnRank.hostLocal_judgment ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Generations.terminalValue,
   VeriTile.Bench.T01.Fixed.OutputMatches,
   VeriTile.Bench.T01.Fixed.PayloadTrace.Item,
   VeriTile.Bench.T01.Fixed.PayloadTrace.Lane,
   VeriTile.Bench.T01.Fixed.PayloadTrace.inputAddr,
   VeriTile.Bench.T01.Fixed.SlotProtocol.sig,
   VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Bench.T01.Fixed.WholeJudgment.T01LocalState,
   VeriTile.Bench.T01.Fixed.WholeJudgment.hostLocalLaunch,
   VeriTile.Bench.T01.Fixed.slots,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.Completes,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.ShmemReach.ownRank,
   VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.MemCell.real,
   VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.nat]
