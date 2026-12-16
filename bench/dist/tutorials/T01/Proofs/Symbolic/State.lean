import bench.dist.tutorials.T01.Proofs.Symbolic.Grid
import bench.dist.tutorials.T01.Proofs.Symbolic.Source
import bench.dist.tutorials.T01.Proofs.WholeBridge

/-! #1809. Invariant over the symbolic repaired launch. The proof keeps the actual program cursors and grid path together. -/

namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open VeriTile.Bench.T01.Fixed.SlotProtocol (Cursors Ordered copies)

open VeriTile.Bench.T01.Fixed.ConsumerOutput
open private prepareIn enterDist sameLocal_symm from VeriTile.Staging.Dist.TritonDistProgram
open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private NoInitiate not_inFlight_of_noInitiate noInitiate_append_issued trace_append_segment
  trace_append_issued counter_append_nonBump counter_append_bump_ne counter_append_bump_add
  from bench.dist.tutorials.T01.Proofs.WholeBridge

variable {g : Cfg}

theorem outside (rd : DL.WaitReading) (a : Agent) (other : ∀ q : CTA g, ctaAgent q ≠ a) :
    (hostLaunch g rd physicalWriter).start a = none := by
  match a with
  | .cta ⟨r, [pid]⟩ =>
    have h : ¬ (r < g.n ∧ pid < producers + consumers) :=
      fun h => other (⟨r,h.1⟩,⟨pid,h.2⟩) rfl
    simp [hostLaunch, h]
  | .cta ⟨_, []⟩ | .cta ⟨_, _ :: _ :: _⟩ | .rank .. | .thread .. | .group .. => rfl

theorem pure_segment_info (rd : DL.WaitReading) (q : CTA g) (pc : Cursor) (s : DistState)
    (hgeo : s.numRanks = g.n) (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    (evalState : BlockState) (code : List Stmt) (nextOpt : Option (SiteGroup × Cursor))
    (hprep : pc.prepare (launchArgs rd g.n q.1.val q.2.val) (s.view (ctaAgent q)) = some ⟨⟨evalState, code⟩, nextOpt⟩)
    (hpure : code.all prologueStmt = Bool.true) :
    let l := hostLaunch g rd physicalWriter
    let a := ctaAgent q
    let seg := (l.program a).segment pc
    let mem' := s.setView a evalState
    seg.run s = some mem' ∧
    seg.reads s = ∅ ∧ seg.writes s = ∅ ∧
    mem'.numRanks = g.n ∧
    (∀ p, mem'.cell p = s.cell p) ∧
    mem'.view a = evalState ∧
    (∀ other ≠ a, mem'.context other = s.context other) ∧
    ((l.program a).next pc s).cursor =
      match nextOpt with | none => none | some (g, k) => some (.waiting (g.head.emission a) (g.tail.map (SiteEvent.emission a)) (k.resume g)) := by
  dsimp only
  let l := hostLaunch g rd physicalWriter
  let a := ctaAgent q
  let args := launchArgs rd g.n q.1.val q.2.val
  have hprog : l.program a = agentProgram args := rfl
  have henter : enterDist args pc s = some s := by
    simp [enterDist, hret]
  have hprepIn : prepareIn args pc s = some ⟨⟨evalState, code⟩, nextOpt⟩ := by
    simp only [prepareIn, Agent.cta?, Option.isSome_some, hgeo, args, launchArgs,
      guard, ite_true, Option.bind_some, bind, pure]
    exact hprep
  have hcodeRuns : stepStmts code (s.view a) = some evalState := by
    have hpcEnter : pc.enter (s.view a) = some (s.view a) := by simp [Cursor.enter, hret, hinv]
    exact Cursor.prepare_code_runs hprep hpcEnter
  have hfoot : stmtsFoot code (s.view a) = (∅, ∅) := prologue_empty code hpure (s.view a)
  have hrun : (Segment.ofStmts a code).run s = some (s.setView a evalState) := by
    rw [Segment.ofStmts_run_view, hcodeRuns]; rfl
  refine ⟨?_, ?_, ?_, hgeo, ?_, ?_, ?_, ?_⟩
  · change ((agentProgram args).segment pc).run s = _
    simp only [agentProgram, hprepIn, henter, Option.bind_some, bind]
    exact hrun
  · change ((agentProgram args).segment pc).reads s = ∅
    have hag : args.agent = a := rfl
    ext p
    simp [agentProgram, hprepIn, henter, hag, Segment.ofStmts, hfoot]
  · change ((agentProgram args).segment pc).writes s = ∅
    have hag : args.agent = a := rfl
    ext p
    simp [agentProgram, hprepIn, henter, hag, Segment.ofStmts, hfoot]
  · intro p
    apply (Segment.ofStmts_footprintSound (ctaOf q) code).frame s (s.setView a evalState) hrun
    simp only [Segment.ofStmts]
    change p ∉ {p | ∃ q_1 ∈ (stmtsFoot code (s.view a)).2, ViewName.address a q_1.1 q_1.2 = p}
    rw [hfoot]
    simp
  · exact DistState.view_setView_after_stepStmts (c := ctaOf q) rfl _ _ hcodeRuns
  · intro other hne
    rw [DistState.setView_eq_setSubView]
    exact DistState.context_setSubView_ne s hne evalState
  · change ((agentProgram args).next pc s).cursor = _
    simp only [agentProgram, hprepIn, Option.bind_some]
    cases nextOpt with
    | none => rfl
    | some pair => rfl

theorem phaseRegs_of_context {q : CTA g} {ph : Phase} {s t : DistState}
    (hctx : t.context (ctaAgent q) = s.context (ctaAgent q)) (h : PhaseRegs q ph s) :
    PhaseRegs q ph t := by
  have hregs : (t.view (ctaAgent q)).regs = (s.view (ctaAgent q)).regs := by
    change (t.context (ctaAgent q)).regs = (s.context (ctaAgent q)).regs
    exact congrArg (fun c => c.regs) hctx
  cases ph with
  | entry =>
    unfold PhaseRegs DistState.SameLocal at h ⊢
    have h1 : t.view (ctaAgent q) = { s.view (ctaAgent q) with mem := (t.view (ctaAgent q)).mem } := by
      apply BlockState.ext
      · intro _ _; rfl
      · intro _ _ _; change (t.context (ctaAgent q)).regs _ _ _ = (s.context (ctaAgent q)).regs _ _ _; rw [hctx]
      · intro _; rfl
      · intro _ _; change (t.context (ctaAgent q)).undef _ _ = (s.context (ctaAgent q)).undef _ _; rw [hctx]
      · intro _; change (t.context (ctaAgent q)).numPids _ = (s.context (ctaAgent q)).numPids _; rw [hctx]
    rw [h1, ← h]
  | iter j k =>
    rcases h with ⟨hbase, hi, hoff, hrep⟩
    refine ⟨?_, by rw [hregs]; exact hi, by rw [hregs]; exact hoff, by rw [hregs]; exact hrep⟩
    by_cases hp : isProd q = Bool.true
    · simp only [LiveBase, hp, ite_true] at hbase ⊢
      rcases hbase with ⟨h1, h2, h3, h4⟩
      exact ⟨by rw [hregs]; exact h1, by rw [hregs]; exact h2, by rw [hregs]; exact h3, by rw [hregs]; exact h4⟩
    · simp only [LiveBase, hp] at hbase ⊢
      rcases hbase with ⟨h1, h2⟩
      exact ⟨by rw [hregs]; exact h1, by rw [hregs]; exact h2⟩
  | done => trivial

theorem ctaAgent_injective {q1 q2 : CTA g} (h : ctaAgent q1 = ctaAgent q2) : q1 = q2 := by
  rcases q1 with ⟨⟨r1, hr1⟩, ⟨p1, hp1⟩⟩
  rcases q2 with ⟨⟨r2, hr2⟩, ⟨p2, hp2⟩⟩
  have heq : (⟨r1, [p1]⟩ : Cta) = ⟨r2, [p2]⟩ := Agent.cta.inj h
  have hr : r1 = r2 := congrArg Cta.rank heq
  have hp : [p1] = [p2] := congrArg Cta.pid heq
  exact Prod.ext (Fin.ext hr) (Fin.ext (List.cons.inj hp).1)

/-- Global invariant for every reachable S4 configuration of the repaired T01 host launch. -/
structure StateInv (rd : DL.WaitReading) (initial : DistState) (s : Config Cursor) (ph : CTA g → Phase) : Prop where
  numRanks : s.mem.numRanks = g.n
  pending : s.pending = []
  noInit : NoInitiate s.trace
  ctas : ∀ q : CTA g, (ph q).valid q ∧ s.pc (ctaAgent q) = expectedPC rd q (ph q) ∧ PhaseRegs q (ph q) s.mem
  outsideNone : ∀ a : Agent, (∀ q : CTA g, ctaAgent q ≠ a) → s.pc a = none
  phaseCounts : ∀ q : CTA g, Counter.value (hostLaunch g rd physicalWriter).initialCount s.trace (.phase (ctaOf q) 0) = arrivalsOf q (ph q)
  gridPath : Relation.ReflTransGen (GridStep g (hostLaunch g rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (s.mem, gridOf ph)

/-- Every state satisfying `StateInv` represents all physical signal words by `gridOf ph`. -/
theorem stateInv_represented {rd initial s ph} (hinit : HostInit g initial)
    (inv : StateInv (g := g) rd initial s ph) (d : Fin g.n) (p : Fin slots) :
    Represented d p (s.mem, gridOf ph (d, p.val)) :=
  along inv.gridPath (fun r q => ⟨0, hinit.2.2 r q, Or.inl (by norm_num)⟩) d p

theorem stateInv_init (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    StateInv (g := g) rd initial ((hostLaunch g rd physicalWriter).initial initial) (fun _ => .entry) where
  numRanks := hinit.1
  pending := rfl
  noInit := fun _ h _ => by cases h
  ctas := fun q => by
    refine ⟨trivial, ?_, hinit.2.1 q⟩
    change ((hostLaunch g rd physicalWriter).start (ctaAgent q)).map Cursor.ready = _
    change (if q.1.val < g.n ∧ q.2.val < producers + consumers then some (body g.n q.1.val).start else none).map Cursor.ready = _
    rw [if_pos ⟨q.1.isLt, q.2.isLt⟩]; rfl
  outsideNone := fun a hother => by
    change ((hostLaunch g rd physicalWriter).start a).map Cursor.ready = none
    rw [outside rd a hother]; rfl
  phaseCounts := fun q => rfl
  gridPath := by rw [gridOf_init]; exact .refl

/-- Helper: add one `EventStep.other` step onto an existing `GridStep` path. -/
theorem gridPath_other {P} {l : Launch P} {rd : DL.WaitReading} {s0 s1 s2 : DistState} {g0 g1 : Grid g}
    (path : Relation.ReflTransGen (GridStep g l rd) (s0, g0) (s1, g1))
    (hframe : ∀ p, s2.cell p = s1.cell p) :
    Relation.ReflTransGen (GridStep g l rd) (s0, g0) (s2, g1) := by
  have hst : GridStep g l rd (s1, g1) (s2, Function.update g1 ((⟨0, by have := g.hRanks; omega⟩ : Fin g.n), (⟨0, by decide⟩ : Fin slots).val) (g1 ((⟨0, by have := g.hRanks; omega⟩ : Fin g.n), (⟨0, by decide⟩ : Fin slots).val))) :=
    GridStep.atSlot (⟨0, by have := g.hRanks; omega⟩ : Fin g.n) (⟨0, by decide⟩ : Fin slots) (EventStep.other hframe)
  rw [Function.update_eq_self] at hst
  exact path.tail hst

theorem remaining_step_entry (q : CTA g) :
    remaining q (.iter 0 .waitWait) + 1 = remaining q .entry := by
  have hpos := iterCount_pos q
  simp [remaining, StepKind.ord]; omega

theorem remaining_step_next (q : CTA g) {j : Nat} (hnext : j + 1 < iterCount q) :
    remaining q (.iter (j + 1) .waitWait) + 1 = remaining q (.iter j .setReady) := by
  simp [remaining, StepKind.ord]; omega

theorem remaining_step_done (q : CTA g) {j : Nat} (hlast : j + 1 = iterCount q) :
    remaining q .done + 1 = remaining q (.iter j .setReady) := by
  simp [remaining, StepKind.ord]; omega

/-- Shared `StateInv` update helper for any segment step of CTA `q`. -/
theorem stateInv_of_segment {rd initial s ph} (inv : StateInv (g := g) rd initial s ph)
    (q : CTA g) (phNew : Phase) (mem' : DistState) (reads writes : Set Addr)
    (nextCur : Option (Dist.Cursor Cursor))
    (hnum' : mem'.numRanks = g.n)
    (hval' : phNew.valid q)
    (hnextEq : nextCur = expectedPC rd q phNew)
    (hreg' : PhaseRegs q phNew mem')
    (hctx' : ∀ other ≠ ctaAgent q, mem'.context other = s.mem.context other)
    (harr' : arrivalsOf q phNew = arrivalsOf q (ph q))
    (hgrid : Relation.ReflTransGen (GridStep g (hostLaunch g rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (mem', gridOf (Function.update ph q phNew)))
    (hdec : remaining q phNew + 1 = remaining q (ph q)) :
    ∃ ph', StateInv (g := g) rd initial
      ({ mem := mem', history := s.history ++ [Occurrence.segment (ctaAgent q) reads writes],
         pending := s.pending, pc := Function.update s.pc (ctaAgent q) nextCur } : Config Cursor) ph' ∧
      ∃ q0 : CTA g, (∀ q' ≠ q0, ph' q' = ph q') ∧ remaining q0 (ph' q0) + 1 = remaining q0 (ph q0) := by
  let ph' := Function.update ph q phNew
  refine ⟨ph', ⟨hnum', inv.pending, ?_, ?_, ?_, ?_, hgrid⟩, q,
    fun q' hne => Function.update_of_ne hne .., by dsimp only [ph']; rw [Function.update_self]; exact hdec⟩
  · change NoInitiate ((s.history ++ [Occurrence.segment (ctaAgent q) reads writes]).filterMap Occurrence.event?)
    rw [trace_append_segment]
    exact inv.noInit
  · intro q'
    by_cases eq : q' = q
    · subst eq
      refine ⟨by dsimp only [ph']; rw [Function.update_self]; exact hval', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_self, Function.update_self]
        exact hnextEq
      · dsimp only [ph']
        rw [Function.update_self]
        exact hreg'
    · have hneA : ctaAgent q' ≠ ctaAgent q := fun h => eq (ctaAgent_injective h)
      obtain ⟨hv', hp', hr'⟩ := inv.ctas q'
      refine ⟨by dsimp only [ph']; rw [Function.update_of_ne eq]; exact hv', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_of_ne hneA, Function.update_of_ne eq]
        exact hp'
      · dsimp only [ph']
        rw [Function.update_of_ne eq]
        exact phaseRegs_of_context (hctx' (ctaAgent q') hneA) hr'
  · intro a' hother
    dsimp only
    rw [Function.update_of_ne (Ne.symm (hother q))]
    exact inv.outsideNone a' hother
  · intro q'
    change Counter.value (hostLaunch g rd physicalWriter).initialCount
      ((s.history ++ [Occurrence.segment (ctaAgent q) reads writes]).filterMap Occurrence.event?) (.phase (ctaOf q') 0) = arrivalsOf q' (ph' q')
    rw [trace_append_segment]
    change Counter.value (hostLaunch g rd physicalWriter).initialCount s.trace (.phase (ctaOf q') 0) = arrivalsOf q' (ph' q')
    rw [inv.phaseCounts q']
    by_cases eq : q' = q
    · subst eq; dsimp only [ph']; rw [Function.update_self]; exact harr'.symm
    · dsimp only [ph']; rw [Function.update_of_ne eq]

/-- Shared `StateInv` update helper for any singleton `fire` step of CTA `q`. -/
theorem stateInv_of_fire {rd initial s ph} (inv : StateInv (g := g) rd initial s ph)
    (q : CTA g) (phNew : Phase) (e : Emission) (mem' : DistState) (nextCur : Cursor)
    (hnum' : mem'.numRanks = g.n)
    (hctx' : ∀ a : Agent, mem'.context a = s.mem.context a)
    (hneInit : ∀ t : Transfer, e.event ≠ .initiate t)
    (hval' : phNew.valid q)
    (hnextEq : some (Dist.Cursor.ready nextCur) = expectedPC rd q phNew)
    (hreg' : PhaseRegs q phNew mem')
    (hcnt' : ∀ q' : CTA g,
      Counter.value (hostLaunch g rd physicalWriter).initialCount (s.trace ++ [(e.actor, e.event)]) (.phase (ctaOf q') 0) =
        arrivalsOf q' (Function.update ph q phNew q'))
    (hgrid : Relation.ReflTransGen (GridStep g (hostLaunch g rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (mem', gridOf (Function.update ph q phNew)))
    (hdec : remaining q phNew + 1 = remaining q (ph q)) :
    ∃ ph', StateInv (g := g) rd initial
      ({ mem := mem', history := s.history ++ [.issued (ctaAgent q) e], pending := s.pending,
         pc := Function.update s.pc (ctaAgent q) (some (.ready nextCur)) } : Config Cursor) ph' ∧
      ∃ q0 : CTA g, (∀ q' ≠ q0, ph' q' = ph q') ∧ remaining q0 (ph' q0) + 1 = remaining q0 (ph q0) := by
  let ph' := Function.update ph q phNew
  refine ⟨ph', ⟨hnum', inv.pending, ?_, ?_, ?_, ?_, hgrid⟩, q,
    fun q' hne => Function.update_of_ne hne .., by dsimp only [ph']; rw [Function.update_self]; exact hdec⟩
  · change NoInitiate ((s.history ++ [Occurrence.issued (ctaAgent q) e]).filterMap Occurrence.event?)
    rw [trace_append_issued]
    exact noInitiate_append_issued inv.noInit hneInit
  · intro q'
    by_cases eq : q' = q
    · subst eq
      refine ⟨by dsimp only [ph']; rw [Function.update_self]; exact hval', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_self, Function.update_self]
        exact hnextEq
      · dsimp only [ph']
        rw [Function.update_self]
        exact hreg'
    · have hneA : ctaAgent q' ≠ ctaAgent q := fun h => eq (ctaAgent_injective h)
      obtain ⟨hv', hp', hr'⟩ := inv.ctas q'
      refine ⟨by dsimp only [ph']; rw [Function.update_of_ne eq]; exact hv', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_of_ne hneA, Function.update_of_ne eq]
        exact hp'
      · dsimp only [ph']
        rw [Function.update_of_ne eq]
        exact phaseRegs_of_context (hctx' (ctaAgent q')) hr'
  · intro a' hother
    dsimp only
    rw [Function.update_of_ne (Ne.symm (hother q))]
    exact inv.outsideNone a' hother
  · intro q'
    change Counter.value (hostLaunch g rd physicalWriter).initialCount
      ((s.history ++ [Occurrence.issued (ctaAgent q) e]).filterMap Occurrence.event?) (.phase (ctaOf q') 0) = arrivalsOf q' (ph' q')
    rw [trace_append_issued]
    exact hcnt' q'

/-- Every S4 step of `hostLaunch g rd physicalWriter` preserves `StateInv` and strictly
decreases the discrete phase measure of the stepping CTA by 1. -/
theorem stateInv_step {rd initial s c t ph} (inv : StateInv (g := g) rd initial s ph)
    (hst : step (hostLaunch g rd physicalWriter) s c t) :
    ∃ ph', StateInv (g := g) rd initial t ph' ∧
      ∃ q : CTA g, (∀ q' ≠ q, ph' q' = ph q') ∧ remaining q (ph' q) + 1 = remaining q (ph q) := by
  let l := hostLaunch g rd physicalWriter
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pending] at hout
    cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode _ _ hok =>
    have hex : ∃ q : CTA g, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry =>
      rw [hph] at hatPC
      have hpcEq : pc = (body g.n q.1.val).start := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
      subst hpcEq
      have hloc : DistState.SameLocal (ctaAgent q) (hostState g) s.mem := by simpa [PhaseRegs, hph] using hregq
      obtain ⟨evalState, code, hprep, hpure, hlive, _⟩ := entry_prepare rd q s.mem hloc
      obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
        pure_segment_info rd q (body g.n q.1.val).start s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
      subst hcode
      rw [hrun] at hok; cases hok
      have hgrid : gridOf (Function.update ph q (.iter 0 .waitWait)) = gridOf ph :=
        gridOf_update_same ph q (.iter 0 .waitWait) (fun p hp32 hown => by rw [hph]; exact slotCursor_entry_to_wait0 q hp32 hown)
      exact stateInv_of_segment inv q (.iter 0 .waitWait) _ _ _ _ hnum' (iterCount_pos q) hnext
        (by simp only [PhaseRegs, hview']; exact hlive) hctx'
        (by rw [hph]; simp [arrivalsOf, StepKind.ord])
        (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
        (by rw [hph]; exact remaining_step_entry q)
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      have hlive : LiveRegs q j (s.mem.view (ctaAgent q)) := by simpa [PhaseRegs, hph] using hregq
      rw [hph] at hatPC
      cases kind with
      | waitWait | arrWait | phaseWait | shmemWait | sysWait | setWait =>
        simp [expectedPC] at hatPC
      | waitReady =>
        have hpcEq : pc = curWaitReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        obtain ⟨mem', hrun, _, hnext, hlive', hnum', hctx', hphys, _⟩ := payload_prepare rd q hj s.mem inv.numRanks hlive
        subst hcode
        rw [hrun] at hok; cases hok
        have hgridStep : Relation.ReflTransGen (GridStep g l rd) (initial, fun _ => ⟨0, 0⟩)
            (mem, gridOf (Function.update ph q (.iter j .arrWait))) := by
          let d := destRank q
          let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
          have hi_lt : itemOf q j < g.D := itemOf_bound hj
          have hi_eq : (itemOf q j / 32) * 32 + pos.val = itemOf q j := by dsimp [pos, slots]; omega
          by_cases hp : isProd q = Bool.true
          · have hlt : q.2.val < producers := by simpa [isProd] using hp
            have hsrc : (prevRank g d).val = q.1.val := by
              simp [d, destRank, hlt, prevRank_nextRank]
            obtain ⟨tPhys, hsend, hframe⟩ := by simpa [hp] using hphys
            have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitReady .arrWait hph (by simp [slotCursor])
            have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
            have hcur : (gridOf ph (d, pos.val)).producer = 3 * (itemOf q j / 32) + 1 := by
              have hlt' : pos.val < slots := pos.isLt
              simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
              simp [pos, slots]
            have hdiv : (gridOf ph (d, pos.val)).producer / 3 = itemOf q j / 32 := by rw [hcur]; omega
            have hsend' : Output.sendPhysical ((prevRank g d).val) d.val s.mem (((gridOf ph (d, pos.val)).producer / 3) * 32 + pos.val) = some tPhys := by
              rw [hsrc, hdiv, hi_eq]; exact hsend
            have hstep1 : GridStep g l rd (s.mem, gridOf ph) (tPhys, gridOf (Function.update ph q (.iter j .arrWait))) := by
              rw [hgridEq]
              exact GridStep.atSlot d pos (EventStep.send (by rw [hcur]; omega) (by rw [hdiv, hi_eq]; exact hi_lt) hsend')
            exact gridPath_other (inv.gridPath.tail hstep1) hframe
          · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
            have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
            have hdestEq : d.val = q.1.val := by simp [d, destRank, hge]
            obtain ⟨tPhys, hrecv, hframe⟩ := by simpa [hhp] using hphys
            have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitReady .arrWait hph (by simp [slotCursor])
            have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hhp j
            have hcur : (gridOf ph (d, pos.val)).consumer = 3 * (itemOf q j / 32) + 1 := by
              have hlt' : pos.val < slots := pos.isLt
              simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
              simp [pos, slots]
            have hdiv : (gridOf ph (d, pos.val)).consumer / 3 = itemOf q j / 32 := by rw [hcur]; omega
            have hrecv' : Output.receivePhysical d.val s.mem (((gridOf ph (d, pos.val)).consumer / 3) * 32 + pos.val) = some tPhys := by
              rw [hdiv, hi_eq]; exact hrecv
            have hstep1 : GridStep g l rd (s.mem, gridOf ph) (tPhys, gridOf (Function.update ph q (.iter j .arrWait))) := by
              rw [hgridEq]
              exact GridStep.atSlot d pos (EventStep.receive (by rw [hcur]; omega) (by rw [hdiv, hi_eq]; exact hi_lt) hrecv')
            exact gridPath_other (inv.gridPath.tail hstep1) hframe
        exact stateInv_of_segment inv q (.iter j .arrWait) mem _ _ _ hnum' hj (congrArg Next.cursor hnext) hlive' hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord]) hgridStep
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | arrReady =>
        have hpcEq : pc = curArrReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        have hprep := arrReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curArrReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] _ hprep rfl
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .phaseWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .phaseWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive) hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | phaseReady =>
        have hpcEq : pc = curPhaseReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        have hprep := phaseReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curPhaseReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] _ hprep rfl
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .shmemWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .shmemWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive) hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | shmemReady =>
        have hpcEq : pc = curShmemReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        have hprep := shmemReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curShmemReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] _ hprep rfl
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .sysWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .sysWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive) hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | sysReady =>
        have hpcEq : pc = curSysReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        obtain ⟨evalState, code, hprep, hpure, hlive', _⟩ := sysReady_prepare rd q hj (s.mem.view (ctaAgent q)) hlive
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curSysReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .setWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .setWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive') hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | setReady =>
        have hpcEq : pc = curSetReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        by_cases hnextIter : j + 1 < iterCount q
        · obtain ⟨evalState, code, hprep, hpure, hlive', _⟩ := setReady_prepare_next rd q hnextIter (s.mem.view (ctaAgent q)) hlive
          obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
          subst hcode; rw [hrun] at hok; cases hok
          have hgrid := gridOf_update_same ph q (.iter (j + 1) .waitWait) (fun p hp32 hown => by
            rw [hph]; exact slotCursor_setReady_to_next q hnextIter hp32 hown)
          exact stateInv_of_segment inv q (.iter (j + 1) .waitWait) _ _ _ _ hnum' hnextIter hnext
            (by simp only [PhaseRegs, hview']; exact hlive') hctx'
            (by rw [hph]; simp [arrivalsOf, StepKind.ord])
            (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
            (by rw [hph]; exact remaining_step_next q hnextIter)
        · have hlast : j + 1 = iterCount q := by omega
          have hprep := setReady_prepare_done rd q hlast (s.mem.view (ctaAgent q))
          obtain ⟨hrun, _, _, hnum', hframe, _, hctx', hnext⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] none hprep rfl
          subst hcode; rw [hrun] at hok; cases hok
          have hgrid := gridOf_update_same ph q .done (fun p hp32 hown => by
            rw [hph]; exact slotCursor_setReady_to_done q hlast hp32 hown)
          exact stateInv_of_segment inv q .done _ _ _ _ hnum' trivial hnext trivial hctx'
            (by rw [hph]; simp [arrivalsOf, StepKind.ord, hlast])
            (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
            (by rw [hph]; exact remaining_step_done q hlast)
  | @fire a h tail k final values hatPC _ hevents =>
    have hex : ∃ q : CTA g, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | entry | done => rw [hph] at hatPC; cases hatPC
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      rw [hph] at hatPC
      cases kind with
      | waitReady | arrReady | phaseReady | shmemReady | sysReady | setReady =>
        simp [expectedPC] at hatPC
      | waitWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              have hgridStep : Relation.ReflTransGen (GridStep g l rd) (initial, fun _ => ⟨0, 0⟩)
                  (s.mem, gridOf (Function.update ph q (.iter j .waitReady))) := by
                let d := destRank q
                let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
                have hfire_orig : Fire l s.toMachine (waitEv rd q j) s.mem s.pending (some (.of .nat old)) :=
                  Fire.wait _ _ _ _ _ old hread henab
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitWait .waitReady hph (by simp [slotCursor])
                  have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
                  have hcur : (gridOf ph (d, pos.val)).producer = 3 * (itemOf q j / 32) := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨(prevRank g d).val, [pos.val % 16]⟩ := (congrArg ctaAgent (hpc pos.isLt)).symm
                  have hstep1 : GridStep g l rd (s.mem, gridOf ph) (s.mem, gridOf (Function.update ph q (.iter j .waitReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.producerWait (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, some (.of .nat old), ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).producer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [waitEv, hp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitWait .waitReady hph (by simp [slotCursor])
                  have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hhp j
                  have hcur : (gridOf ph (d, pos.val)).consumer = 3 * (itemOf q j / 32) := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨d.val, [16 + pos.val % 4]⟩ := (congrArg ctaAgent (hcc pos.isLt)).symm
                  have hstep1 : GridStep g l rd (s.mem, gridOf ph) (s.mem, gridOf (Function.update ph q (.iter j .waitReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.consumerWait (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, some (.of .nat old), ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).consumer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [waitEv, hhp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
              exact stateInv_of_fire inv q (.iter j .waitReady) (waitEv rd q j) s.mem (curWaitReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [waitEv, firstWait] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [waitEv, firstWait, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                hgridStep (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | arrWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old _ =>
              have hgrid := gridOf_update_same ph q (.iter j .arrReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .arrReady) (arrEv q) s.mem (curArrReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [arrEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  by_cases eq : q' = q
                  · subst eq
                    change Counter.value l.initialCount (s.trace ++ [(ctaAgent q', .bump ⟨.phase (ctaOf q') 0, .add, 1, .atomic .cta .release⟩)]) (.phase (ctaOf q') 0) = _
                    rw [counter_append_bump_add, inv.phaseCounts q']
                    simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · have hneC : Counter.phase (ctaOf q) 0 ≠ Counter.phase (ctaOf q') 0 := by
                      intro hc; have hcta : ctaOf q = ctaOf q' := (Counter.phase.inj hc).1
                      exact eq (ctaAgent_injective (congrArg Agent.cta hcta)).symm
                    change Counter.value l.initialCount (s.trace ++ [(ctaAgent q, .bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩)]) (.phase (ctaOf q') 0) = _
                    rw [counter_append_bump_ne hneC, inv.phaseCounts q']
                    simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | phaseWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ _ _ _ =>
              have hgrid := gridOf_update_same ph q (.iter j .phaseReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .phaseReady) (phaseWaitEv q (j + 1)) s.mem (curPhaseReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [phaseWaitEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [phaseWaitEv, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | shmemWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | fence _ _ =>
              have hgrid := gridOf_update_same ph q (.iter j .shmemReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .shmemReady) (shmemEv q) s.mem (curShmemReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [shmemEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [shmemEv, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | sysWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | fence _ _ =>
              have hgrid := gridOf_update_same ph q (.iter j .sysReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .sysReady) (sysEv q) s.mem (curSysReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [sysEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [sysEv, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | setWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old hread =>
              let d := destRank q
              let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let val := if isProd q then 2 * (itemOf q j / slots) + 1 else 2 * (itemOf q j / slots) + 2
              let mem' := s.mem.putCell (sig d pos.val) (.of .nat val)
              have hfire_orig : Fire l s.toMachine (setEv q j) mem' s.pending none :=
                Fire.bump _ _ old hread
              have hgridStep : Relation.ReflTransGen (GridStep g l rd) (initial, fun _ => ⟨0, 0⟩)
                  (mem', gridOf (Function.update ph q (.iter j .setReady))) := by
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
                  have hcur : (gridOf ph (d, pos.val)).producer = 3 * (itemOf q j / 32) + 2 := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨(prevRank g d).val, [pos.val % 16]⟩ := (congrArg ctaAgent (hpc pos.isLt)).symm
                  have hstep1 : GridStep g l rd (s.mem, gridOf ph) (mem', gridOf (Function.update ph q (.iter j .setReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.publish (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, none, ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).producer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [setEv, hp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hhp j
                  have hcur : (gridOf ph (d, pos.val)).consumer = 3 * (itemOf q j / 32) + 2 := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨d.val, [16 + pos.val % 4]⟩ := (congrArg ctaAgent (hcc pos.isLt)).symm
                  have hstep1 : GridStep g l rd (s.mem, gridOf ph) (mem', gridOf (Function.update ph q (.iter j .setReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.retire (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, none, ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).consumer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [setEv, hhp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
              exact stateInv_of_fire inv q (.iter j .setReady) (setEv q j) mem' (curSetReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [setEv] at h) hj rfl
                (phaseRegs_of_context rfl (by simpa [PhaseRegs, hph] using hregq))
                (fun q' => by
                  have hneC : Counter.word (sig d pos.val) ≠ Counter.phase (ctaOf q') 0 := by intro h; cases h
                  change Counter.value l.initialCount (s.trace ++ [(ctaAgent q, .bump ⟨.word (sig d pos.val), .set, val, .atomic .sys .release⟩)]) (.phase (ctaOf q') 0) = _
                  rw [counter_append_bump_ne hneC, inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                hgridStep (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)

/-- Invariant preservation along any finite S4 run from an admissible host launch state. -/
theorem stateInv_run (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f) :
    ∃ ph, StateInv (g := g) rd initial f ph := by
  suffices aux : ∀ {s : Config Cursor} {cs : Schedule} {f : Config Cursor} {ph : CTA g → Phase},
      StateInv (g := g) rd initial s ph → Run (hostLaunch g rd physicalWriter) s cs f → ∃ ph', StateInv (g := g) rd initial f ph' from
    aux (stateInv_init rd hinit) run
  intro s cs f ph inv r
  induction r generalizing ph with
  | nil => exact ⟨ph, inv⟩
  | cons st _ ih =>
    obtain ⟨ph', inv', _⟩ := stateInv_step inv st
    exact ih inv'

/-- Whole-source grid bridge: every finite S4 run of the repaired T01 launch from any
admissible host state refines the role-local `SlotProtocol.GridStep` path and keeps
the pending transfer queue empty. -/
theorem whole_source_grid_bridge (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f) :
    ∃ csGrid : Grid g,
      Relation.ReflTransGen (GridStep g (hostLaunch g rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (f.mem, csGrid) ∧
      f.pending = [] := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  exact ⟨gridOf ph, inv.gridPath, inv.pending⟩

/-- Every completed S4 run of the repaired T01 launch from an admissible host state ends at
the exact terminal physical signal table (two updates per visit to each slot). -/
theorem complete_terminal_words (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f)
    (hcomp : Complete f) (d : Fin g.n) (p : Fin slots) :
    (f.mem.cell (sig d p)).readAs .nat = some (2 * ((g.D + 31 - p.val) / 32)) := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  have hallDone : ∀ q : CTA g, ph q = .done := by
    intro q
    have hnone := hcomp.1 (ctaAgent q)
    rw [(inv.ctas q).2.1] at hnone
    cases h : ph q with
    | done => rfl
    | entry => rw [h] at hnone; cases hnone
    | iter j k => rw [h] at hnone; cases k <;> simp [expectedPC] at hnone
  obtain ⟨w, hread, hord⟩ := stateInv_represented hinit inv d p
  rw [gridOf_done ph hallDone d p] at hord
  have hw : w = 2 * ((g.D + 31 - p.val) / 32) := by
    unfold Ordered at hord
    simp only [Nat.mul_div_cancel_left _ (by decide : 0 < 3)] at hord
    rcases hord with ⟨_, _, heq⟩ | ⟨_, hbad, _⟩ <;> omega
  rw [← hw]
  exact hread

/-- Whole-source output correctness: every completed S4 run of the
repaired T01 launch from any admissible finite-input host state produces
`OutputMatches g initial f.mem` under either `EQ` or `GE`. -/
theorem complete_output_matches (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    (finiteInput : ∀ (d : Fin g.n) (i : Item g) (k : Lane),
      ∃ v : ℝ, initial.cell (inputAddr d i k) = .real v)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f)
    (hcomp : Complete f) :
    OutputMatches g initial f.mem := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  exact output_of_terminal_words g (hostLaunch g rd physicalWriter) rd initial f.mem (gridOf ph)
    hinit.2.2 finiteInput inv.gridPath (fun d p => complete_terminal_words rd hinit run hcomp d p)

#axiomsClean outside
#print_trust_assumptions outside
#axiomsClean pure_segment_info
#print_trust_assumptions pure_segment_info
#axiomsClean phaseRegs_of_context
#print_trust_assumptions phaseRegs_of_context
#axiomsClean ctaAgent_injective
#print_trust_assumptions ctaAgent_injective
#axiomsClean stateInv_represented
#print_trust_assumptions stateInv_represented
#axiomsClean stateInv_init
#print_trust_assumptions stateInv_init
#axiomsClean gridPath_other
#print_trust_assumptions gridPath_other
#axiomsClean remaining_step_entry
#print_trust_assumptions remaining_step_entry
#axiomsClean remaining_step_next
#print_trust_assumptions remaining_step_next
#axiomsClean remaining_step_done
#print_trust_assumptions remaining_step_done
#axiomsClean stateInv_of_segment
#print_trust_assumptions stateInv_of_segment
#axiomsClean stateInv_of_fire
#print_trust_assumptions stateInv_of_fire
#axiomsClean stateInv_step
#print_trust_assumptions stateInv_step
#axiomsClean stateInv_run
#print_trust_assumptions stateInv_run
#axiomsClean whole_source_grid_bridge
#print_trust_assumptions whole_source_grid_bridge
#axiomsClean complete_terminal_words
#print_trust_assumptions complete_terminal_words
#axiomsClean complete_output_matches
#print_trust_assumptions complete_output_matches

end VeriTile.Bench.T01.Symbolic

#stmtSurfaceSubset VeriTile.Bench.T01.Symbolic.complete_output_matches ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter, VeriTile.Bench.T01.Symbolic.Cfg,
   VeriTile.Bench.T01.Symbolic.Cfg.D, VeriTile.Bench.T01.Symbolic.Cfg.n,
   VeriTile.Bench.T01.Symbolic.HostInit, VeriTile.Bench.T01.Symbolic.Item,
   VeriTile.Bench.T01.Symbolic.Lane, VeriTile.Bench.T01.Symbolic.OutputMatches,
   VeriTile.Bench.T01.Symbolic.hostLaunch, VeriTile.Bench.T01.Symbolic.inputAddr,
   VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.real]
