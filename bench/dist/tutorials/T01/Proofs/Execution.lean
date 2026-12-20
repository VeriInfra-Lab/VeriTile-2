import bench.dist.tutorials.T01.Proofs.Output
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment

/-! Execute the first fixed producer segment and remote wait through the S4 scheduler. -/
namespace VeriTile.Bench.T01.Fixed
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace Execution
/-- Host FP32 data and natural signal counts projected from zeroed int64
storage. The queue uses the pinned host’s minus-one fill and the empty_like
output uses one admissible initial value. -/
noncomputable def typedFixture : DistState :=
  { DistState.single { entryState 0 with numPids := fun ax => if ax = 0 then 20 else 1 } with numRanks := 2, cell := fun p =>
      match p.region.name, p.space with
      | "signal", _ => .of .nat 0
      | "queue", _ => .of .fp32 (some (-1 : ℝ))
      | "input", .global 0 => .of .fp32 (some (11 : ℝ))
      | "input", _ => .of .fp32 (some (29 : ℝ))
      | _, _ => .of .fp32 (some (0 : ℝ)) }

/-- Physical addresses and signal counts are preserved. Payloads enter the
algorithm through the same numeric erasure as the fixed source body. -/
noncomputable def hostState := Output.algorithmState typedFixture

/-- Both ranks start all twenty source CTAs. Whole-CTA barriers use their own CTA as participant. -/
noncomputable def hostLaunch (reading : DL.WaitReading) (w : CellWrites) :
    Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  program a := agentProgram { (launchArgs reading 2 a.rankOf 0) with agent := a }
  start a := match a with
    | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < producers + consumers then some (body 2 r).start else none
    | _ => none
  symm := (launchArgs reading 2 0 0).symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => match c with | .phase c _ => some [.cta c] | _ => none
  cells := w

def producer0 : Agent := .cta ⟨0,[0]⟩
def consumer0 : Agent := .cta ⟨1,[16]⟩
def peerSignal : Addr := ⟨.global 1,"signal",0⟩

set_option maxRecDepth 100000
set_option maxHeartbeats 2500000

private def cfg (r : DL.WaitReading) := launchArgs r 2 0 0
private noncomputable def pc := (body 2 0).start
private noncomputable def cut (r : DL.WaitReading) :=
  (pc.prepare (cfg r) (hostState.view producer0)).get (by cases r <;> rfl')
noncomputable def producerWaitMemory (r : DL.WaitReading) :=
  hostState.setView producer0 (cut r).evaluated.state
private noncomputable def firstEmission (r : DL.WaitReading) : Emission :=
  ⟨producer0, .wait (.word peerSignal) (waitCmp r) 0 (.atomic .sys .acquire), .noValue⟩

private theorem cutRun (r : DL.WaitReading) :
    (Segment.ofStmts producer0 (cut r).evaluated.code).run hostState = some (producerWaitMemory r) := by
  change (stepStmts _ _).map _ = _
  rw [Cursor.prepare_code_runs (pc := pc) (args := cfg r) (cut := cut r)
    ((Option.some_get _).symm) (show pc.enter (hostState.view producer0) = some _ by rfl)]
  rfl

private theorem emptyCons {h : Stmt} {tail : List Stmt}
    (first : ∀ s, stmtFoot h s = (∅,∅)) (rest : ∀ s, stmtsFoot tail s = (∅,∅)) :
    ∀ s, stmtsFoot (h :: tail) s = (∅,∅) := by
  intro s
  rw [stmtsFoot, first]
  cases hv : stepStmt h s <;> simp [rest, Foot.seq]

/-- Register-only operands in the T01 launch prologue. Unsupported expressions
make the certificate fail. -/
private def prologueOp : Op d sh → Bool
  | .constNat _ | .constInt _ | .ref .. | .programId _ | .ptrBase _ | .arange _ => Bool.true
  | .full _ a | .castNatToInt a | .castIntToNat a => prologueOp a
  | .ptrAdd _ a b | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .ne _ _ a b | .intRequire a b
  | .floorDiv _ _ a b | .lt _ _ a b | .mod _ _ a b => prologueOp a && prologueOp b
  | .where c a b => prologueOp c && prologueOp a && prologueOp b
  | _ => Bool.false

private theorem prologueOp_empty (o : Op d sh) (pure : prologueOp o = Bool.true) (s : BlockState) :
    opReads o s = ∅ := by
  fun_induction prologueOp <;> simp_all [opReads]

private def prologueStmt : Stmt → Bool
  | .assign _ _ _ op => prologueOp op
  | _ => Bool.false

private theorem prologue_empty (code : List Stmt) (checked : code.all prologueStmt = Bool.true) :
    ∀ s, stmtsFoot code s = (∅,∅) := by
  induction code with
  | nil => intro s; rw [stmtsFoot]
  | cons h tail ih =>
    simp only [List.all_cons, Bool.and_eq_true] at checked
    apply emptyCons _ (ih checked.2)
    intro s
    cases h <;> simp_all [prologueStmt,stmtFoot,prologueOp_empty]

private theorem noAccesses (r : DL.WaitReading) :
    ∀ s, stmtsFoot (cut r).evaluated.code s = (∅,∅) := by
  apply prologue_empty
  cases r <;> rfl'


private theorem prepared (reading : DL.WaitReading) :
    pc.prepare (cfg reading) (hostState.view producer0) = some (cut reading) :=
  (Option.some_get _).symm

private noncomputable def entrySeg (reading : DL.WaitReading) (w : CellWrites) :=
  ((hostLaunch reading w).program producer0).segment pc

private theorem sourceSegment (r : DL.WaitReading) (w : CellWrites) (b : Body) (c : CutResult)
    (h : b.start.prepare (cfg r) (hostState.view producer0) = some c) :
    let seg := ((hostLaunch r w).program producer0).segment b.start
    let replay := Segment.ofStmts producer0 c.evaluated.code
    seg.run hostState = replay.run hostState ∧ seg.reads hostState = replay.reads hostState ∧
      seg.writes hostState = replay.writes hostState := by
  let prep := b.start.prepare (cfg r) (hostState.view producer0)
  change _ ∧ _ ∧ _
  have dyn : (hostLaunch r w).program producer0 = agentProgram (cfg r) := by rfl
  rw [dyn]
  have runEq : ((agentProgram (cfg r)).segment b.start).run hostState =
      (prep.bind fun cut => (Segment.ofStmts producer0 cut.evaluated.code).run hostState) := by rfl'
  have readEq : ((agentProgram (cfg r)).segment b.start).reads hostState =
      (match (generalizing := false) prep, (some hostState : Option DistState) with
       | some cut, some start => (Segment.ofStmts producer0 cut.evaluated.code).reads start
       | _, _ => ∅) := by rfl'
  have writeEq : ((agentProgram (cfg r)).segment b.start).writes hostState =
      (match (generalizing := false) prep, (some hostState : Option DistState) with
       | some cut, some start => (Segment.ofStmts producer0 cut.evaluated.code).writes start
       | _, _ => ∅) := by rfl'
  simpa only [prep, h, Option.bind_some] using And.intro runEq (And.intro readEq writeEq)

private theorem runAt (r : DL.WaitReading) (w : CellWrites) :
    (entrySeg r w).run hostState = some (producerWaitMemory r) :=
  (sourceSegment r w (body 2 0) (cut r) (prepared r)).1.trans (cutRun r)

private theorem readsAt (r : DL.WaitReading) (w : CellWrites) :
    (entrySeg r w).reads hostState = ∅ := by
  apply (sourceSegment r w (body 2 0) (cut r) (prepared r)).2.1.trans
  ext p; simp [Segment.ofStmts, noAccesses]

private theorem writesAt (r : DL.WaitReading) (w : CellWrites) :
    (entrySeg r w).writes hostState = ∅ := by
  apply (sourceSegment r w (body 2 0) (cut r) (prepared r)).2.2.trans
  ext p; simp [Segment.ofStmts, noAccesses]

private noncomputable def emittedPair (r : DL.WaitReading) :=
  (cut r).next.get (by cases r <;> rfl')

/-- Source continuation supplied by the actual first prepared wait. -/
noncomputable def producerWaitContinue (r : DL.WaitReading) :=
  (emittedPair r).2.resume (emittedPair r).1

private theorem nextAt (r : DL.WaitReading) (w : CellWrites) :
    ((hostLaunch r w).program producer0).next pc hostState =
      .emitGroup (firstEmission r) [] (producerWaitContinue r) := by
  let pair := emittedPair r
  have pairEq : (cut r).next = some pair := (Option.some_get _).symm
  have h : (pair.1.head.emission producer0, pair.1.tail.map (·.emission producer0)) =
      (firstEmission r, []) := by cases r <;> rfl'
  have bridge (b : Body) : ((hostLaunch r w).program producer0).next b.start hostState =
      (match (b.start.prepare (cfg r) (hostState.view producer0)).bind (·.next) with
       | none => .finish
       | some (g,k) => .emitGroup (g.head.emission producer0) (g.tail.map (·.emission producer0)) (k.resume g)) := by rfl'
  change ((hostLaunch r w).program producer0).next (body 2 0).start hostState = _
  rw [bridge (body 2 0), show (body 2 0).start.prepare (cfg r) _ = some (cut r) from prepared r]
  simp only [Option.bind_some, pairEq, (Prod.mk.inj h).1, (Prod.mk.inj h).2]
  rfl

/-- Endpoint of the producer's first segment and word wait. Other CTAs keep
their entry PCs and no transfer has been initiated. -/
noncomputable def afterProducerWait (reading : DL.WaitReading) (w : CellWrites) :
    Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let l := hostLaunch reading w
  let seg := entrySeg reading w
  { mem := producerWaitMemory reading
    history := [.segment producer0 (seg.reads hostState) (seg.writes hostState),
      .issued producer0 (firstEmission reading)]
    pc := Function.update (l.initial hostState).pc producer0
      (some (.ready (producerWaitContinue reading [some (.of .nat 0)]))) }

/-- Expose the exact configuration, including the source PC and the register
file left by the prepared code, to clients extending this prefix. -/
theorem producer_first_wait_exact (reading : DL.WaitReading) (w : CellWrites) :
    let l := hostLaunch reading w
    let f := afterProducerWait reading w
    Run l (l.initial hostState) [.agent producer0, .agent producer0] f ∧
      f.trace = [(producer0, firstWait reading 1 0 0)] ∧
      (∀ p, f.mem.cell p = hostState.cell p) ∧
      ¬ ∃ m pending v, Fire l f.toMachine
        ⟨consumer0, firstWait reading 1 0 1, .noValue⟩ m pending v := by
  classical
  let l := hostLaunch reading w
  let a := producer0
  let init := l.initial hostState
  let code := (cut reading).evaluated.code
  let seg := entrySeg reading w
  have prep := runAt reading w
  have hr := readsAt reading w
  have hw := writesAt reading w
  let k := producerWaitContinue reading
  have hk := nextAt reading w
  have segmentStep := step.segment (l := l) (s := init) (a := a) (pc := pc) (seg := seg)
    (by rfl) rfl (by rfl) (by intro p hp; change p ∈ (entrySeg reading w).reads hostState ∪ (entrySeg reading w).writes hostState at hp; rw [hr, hw] at hp; exact False.elim (hp.elim id id)) prep
  let mid : Machine := ⟨producerWaitMemory reading, [.segment a (seg.reads hostState) (seg.writes hostState)], []⟩
  let e := firstEmission reading
  have hcell (p : Addr) : (producerWaitMemory reading).cell p = hostState.cell p := by
    apply (Segment.ofStmts_footprintSound ⟨0,[0]⟩ code).frame hostState (producerWaitMemory reading) (cutRun reading) p
    simp [Segment.ofStmts, code, noAccesses]
  have actual : Fire l mid e mid.mem [] (some (.of .nat 0)) := by
    apply Fire.wait _ _ _ _ _ 0
    · change ((producerWaitMemory reading).cell peerSignal).readAs .nat = _
      rw [hcell peerSignal]; rfl
    · cases reading <;> simp [waitCmp,Cmp.holds]
  have fires : FireGroup l a mid [e] ⟨mid.mem, mid.history ++ [.issued a e], []⟩ [some (.of .nat 0)] := by
    refine .cons ?_ ?_ ?_ actual (.nil _)
    · intro kind p mode h
      change (kind,p,mode) ∈ [(_,peerSignal,_)] at h
      simp only [List.mem_singleton, Prod.mk.injEq] at h
      rw [h.2.1]
      change AccessibleAt (fun region => region = "signal" || region = "queue") producer0 peerSignal
      decide
    · intro _ _ _ _; simp [mid, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
    · simp [mid, PendingFence]
  have same (old : Option (VeriTile.Dist.Cursor VeriTile.Dist.Frontend.TritonDist.Cursor)) :
      Function.update (Function.update init.pc a old) a (some (.ready (k [some (.of .nat 0)]))) =
        Function.update init.pc a (some (.ready (k [some (.of .nat 0)]))) := by
    funext x; by_cases h : x = a <;> simp [Function.update, h]
  refine ⟨.cons segmentStep (.cons (.fire (k := k) ?_ ?_ fires) ?_), ?_⟩
  · change Function.update init.pc a (((l.program a).next pc hostState).cursor) a = _
    rw [Function.update_self, hk]; rfl
  · intro x h; simp only [List.mem_singleton] at h; subst x; rfl
  · apply Eq.ndrec (motive := fun endState => Run l _ [] endState) (Run.nil _)
    unfold afterProducerWait
    congr 1
    exact same _
  · refine ⟨rfl, hcell, ?_⟩
    rintro ⟨m, pending, v, fire⟩
    cases fire with
    | wait _ _ _ _ _ old read enabled =>
      change ((producerWaitMemory reading).cell peerSignal).readAs .nat = some old at read
      rw [hcell peerSignal] at read
      have zero : (0 : Nat) = old := Option.some.inj read
      subst old
      cases reading <;> simp [waitCmp, Cmp.holds] at enabled

/-- The initialized full two-rank grid executes the fixed producer's first
segment and fires its system-scope wait on the actual remote signal cell.
That read leaves the cell at zero. The matching consumer cannot pass its
threshold-one wait until a publication changes the cell. -/
theorem producer_first_wait_run (reading : DL.WaitReading) (w : CellWrites) :
    ∃ f, Run (hostLaunch reading w) ((hostLaunch reading w).initial hostState)
      [.agent producer0, .agent producer0] f ∧
      f.trace = [(producer0, firstWait reading 1 0 0)] ∧
      (∀ p, f.mem.cell p = hostState.cell p) ∧
      ¬ ∃ m pending v, Fire (hostLaunch reading w) f.toMachine
        ⟨consumer0, firstWait reading 1 0 1, .noValue⟩ m pending v := by
  exact ⟨afterProducerWait reading w, producer_first_wait_exact reading w⟩

#axiomsClean producer_first_wait_exact
#axiomsClean producer_first_wait_run
end Execution
end VeriTile.Bench.T01.Fixed
