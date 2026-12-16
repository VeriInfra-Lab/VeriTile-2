import bench.dist.tutorials.T01.Proofs.Symbolic.State
import bench.dist.tutorials.T01.Proofs.Symbolic.Local

/-! #1809. Both directions of the same-schedule simulation between local reachable cursors and raw program cursors. -/

namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open VeriTile.Bench.T01.Fixed.SlotProtocol (Cursors Ordered copies)
open VeriTile.Bench.T01.Fixed.ConsumerOutput
open private deliverMemory from VeriTile.Dist.Exec
open private prepareIn prepareLocal from VeriTile.Staging.Dist.TritonDistProgram
open private fireGroup_length fireGroup_transport from bench.dist.tutorials.T01.Proofs.WholeJudgment
variable {g : Cfg}

/-! ## Section 5: Lockstep simulation with `hostLaunch` and full distributed judgment -/

/-- Lockstep cursor correspondence between `hostLocalLaunch` and `hostLaunch`. -/
def SimCursor (rd : DL.WaitReading) (a : Agent) :
    Option (Dist.Cursor (T01LocalState g rd)) → Option (Dist.Cursor Cursor) → Prop
  | none, none => True
  | some (.ready st), some (.ready pc) => ctaAgent st.cta = a ∧ st.cursor = pc
  | some (.waiting h1 t1 k1), some (.waiting h2 t2 k2) =>
      h1 = h2 ∧ t1 = t2 ∧
      ∀ vs, vs.length = t1.length + 1 → ctaAgent (k1 vs).cta = a ∧ (k1 vs).cursor = k2 vs
  | _, _ => False

/-- Lockstep configuration correspondence between `hostLocalLaunch` and `hostLaunch`:
identical `Machine` (`mem`, `history`, `pending`) and matching per-agent cursors. -/
structure SimConfig (rd : DL.WaitReading) (sL : Config (T01LocalState g rd)) (sR : Config Cursor) : Prop where
  machine : sL.toMachine = sR.toMachine
  pc : ∀ a, SimCursor (g := g) rd a (sL.pc a) (sR.pc a)

theorem simConfig_init (rd : DL.WaitReading) (w : CellWrites) (initial : DistState) :
    SimConfig (g := g) rd ((hostLocalLaunch g rd w).initial initial) ((hostLaunch g rd w).initial initial) where
  machine := rfl
  pc a := by
    change SimCursor (g := g) rd a (((ctaOfAgent? g a).map fun q => ⟨q, (body g.n q.1.val).start, .start⟩).map Dist.Cursor.ready)
      (((hostLaunch g rd w).start a).map Dist.Cursor.ready)
    cases a with
    | cta c =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => trivial
      | cons pid rest =>
        cases rest with
        | cons => trivial
        | nil =>
          by_cases h : r < g.n ∧ pid < producers + consumers
          · simp only [ctaOfAgent?, hostLaunch, h, SimCursor]
            exact ⟨rfl, rfl⟩
          · simp only [ctaOfAgent?, hostLaunch, h, dite_false, ite_false, Option.map_none, SimCursor]
    | rank _ | group _ _ | thread _ _ _ => trivial

theorem local_raw_seg_agree {rd : DL.WaitReading} {w : CellWrites} {a : Agent}
    {st : T01LocalState g rd} {σ : DistState} (hctaA : ctaAgent st.cta = a) (hnum : σ.numRanks = g.n) :
    let segL := ((hostLocalLaunch g rd w).program a).segment st
    let segR := ((hostLaunch g rd w).program a).segment st.cursor
    segL.agent = segR.agent ∧
    segL.run σ = segR.run σ ∧
    segL.reads σ = segR.reads σ ∧
    segL.writes σ = segR.writes σ ∧
    SimCursor (g := g) rd a
      (((hostLocalLaunch g rd w).program a).next st σ).cursor
      (((hostLaunch g rd w).program a).next st.cursor σ).cursor := by
  have hca : ctaOfAgent? g a = some st.cta := by rw [← hctaA]; exact ctaOfAgent?_ctaAgent st.cta
  have hargsEq : launchArgs rd g.n st.cta.1.val st.cta.2.val =
      { launchArgs rd g.n a.rankOf 0 with agent := a } := by
    rw [← hctaA]; rfl
  have hprepEq : prepareLocal (launchArgs rd g.n st.cta.1.val st.cta.2.val) st.cursor σ =
      prepareIn (launchArgs rd g.n st.cta.1.val st.cta.2.val) st.cursor σ :=
    prepareLocal_eq_prepareIn hnum
  have hnextEq : (agentProgramLocal (launchArgs rd g.n st.cta.1.val st.cta.2.val)).next st.cursor σ =
      (agentProgram (launchArgs rd g.n st.cta.1.val st.cta.2.val)).next st.cursor σ :=
    agentProgramLocal_next_eq_agentProgram hnum
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram, hprepEq]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram, hprepEq]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram, hprepEq]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]
    simp only [dite_true]
    split
    · rename_i hn
      have hR : (agentProgram (launchArgs rd g.n st.cta.1.val st.cta.2.val)).next st.cursor σ = .finish :=
        hnextEq.symm.trans hn
      rw [hR]; trivial
    · rename_i hd tl k hn
      have hR : (agentProgram (launchArgs rd g.n st.cta.1.val st.cta.2.val)).next st.cursor σ = .emitGroup hd tl k :=
        hnextEq.symm.trans hn
      rw [hR]
      refine ⟨rfl, rfl, fun vs hlen => ?_⟩
      simp [hlen, hctaA]

theorem simConfig_step_forward {rd : DL.WaitReading} {w : CellWrites}
    {sL tL : Config (T01LocalState g rd)} {sR : Config Cursor} {c : Choice}
    (hsim : SimConfig (g := g) rd sL sR) (hnum : sR.mem.numRanks = g.n)
    (hst : step (hostLocalLaunch g rd w) sL c tL) :
    ∃ tR, step (hostLaunch g rd w) sR c tR ∧ SimConfig (g := g) rd tL tR := by
  have hmemEq : sL.mem = sR.mem := congrArg Machine.mem hsim.machine
  have hhistEq : sL.history = sR.history := congrArg Machine.history hsim.machine
  have hpendEq : sL.pending = sR.pending := congrArg Machine.pending hsim.machine
  cases hst with
  | @segment a st seg mem hatPC hcode howner hacc hok =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcR : sR.pc a with
    | none => rw [hpcR] at hpcSim; exact False.elim hpcSim
    | some curR =>
      rw [hpcR] at hpcSim
      cases curR with
      | waiting => exact False.elim hpcSim
      | ready pcR =>
        obtain ⟨hctaA, rfl⟩ := hpcSim
        obtain ⟨hag, hrun, hrd, hwr, hnx⟩ := local_raw_seg_agree (rd := rd) (w := w) hctaA (hmemEq ▸ hnum)
        subst hcode
        have hstepR : step (hostLaunch g rd w) sR (.agent a)
            { sR with
              mem := mem
              history := sR.history ++ [.segment a ((((hostLaunch g rd w).program a).segment st.cursor).reads sR.mem)
                ((((hostLaunch g rd w).program a).segment st.cursor).writes sR.mem)]
              pc := Function.update sR.pc a (((hostLaunch g rd w).program a).next st.cursor sR.mem).cursor } :=
          step.segment hpcR rfl (hag.symm.trans howner)
            (fun p hp => by
              rw [← hmemEq, ← hrd, ← hwr] at hp
              have h := hacc p hp
              simpa only [Machine.trace, hhistEq] using h)
            (by rw [← hmemEq, ← hrun]; exact hok)
        refine ⟨_, hstepR, ?_, ?_⟩
        · change ({ mem := mem, history := sL.history ++ [.segment a _ _], pending := sL.pending } : Machine) =
            { mem := mem, history := sR.history ++ [.segment a _ _], pending := sR.pending }
          rw [hhistEq, hpendEq, ← hmemEq, hrd, hwr]
        · intro b
          by_cases hb : b = a
          · subst hb; dsimp only; rw [Function.update_self, Function.update_self, ← hmemEq]; exact hnx
          · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @fire a hd tl k final values hatPC hown hevents =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcR : sR.pc a with
    | none => rw [hpcR] at hpcSim; exact False.elim hpcSim
    | some curR =>
      rw [hpcR] at hpcSim
      cases curR with
      | ready => exact False.elim hpcSim
      | waiting hdR tlR kR =>
        obtain ⟨rfl, rfl, hk⟩ := hpcSim
        have heventsR : FireGroup (hostLaunch g rd w) a sR.toMachine (hd :: tl) final values := by
          rw [← hsim.machine]
          exact fireGroup_transport (l1 := hostLocalLaunch g rd w) (l2 := hostLaunch g rd w) rfl rfl rfl hevents
        have hlen : values.length = tl.length + 1 := by
          simpa using fireGroup_length hevents
        refine ⟨_, step.fire hpcR hown heventsR, rfl, ?_⟩
        intro b
        by_cases hb : b = a
        · subst hb; dsimp only; rw [Function.update_self, Function.update_self]; exact hk values hlen
        · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @deliver pre post o b old hout hbound hcnt hord hdisj hacc hfree =>
    have houtR : sR.pending = pre ++ o :: post := hpendEq.symm.trans hout
    have hstepR : step (hostLaunch g rd w) sR (.delivery o.start)
        { sR with
          mem := deliverMemory w sR.toMachine o b old
          pending := pre ++ post
          history := sR.history ++ [.delivered o.owner o.transfer o.start] } :=
      step.deliver houtR hbound
        (fun ha => by rw [← hsim.machine]; exact hcnt ha)
        (fun pr hpr => by rw [← hsim.machine]; exact hord pr hpr)
        hdisj hacc hfree
    refine ⟨_, hstepR, ?_, hsim.pc⟩
    change ({ mem := deliverMemory w sL.toMachine o b old, history := sL.history ++ _, pending := pre ++ post } : Machine) =
      { mem := deliverMemory w sR.toMachine o b old, history := sR.history ++ _, pending := pre ++ post }
    rw [hsim.machine]

theorem simConfig_step_backward {rd : DL.WaitReading} {w : CellWrites}
    {sL : Config (T01LocalState g rd)} {sR tR : Config Cursor} {c : Choice}
    (hsim : SimConfig (g := g) rd sL sR) (hnum : sR.mem.numRanks = g.n)
    (hst : step (hostLaunch g rd w) sR c tR) :
    ∃ tL, step (hostLocalLaunch g rd w) sL c tL ∧ SimConfig (g := g) rd tL tR := by
  have hmemEq : sL.mem = sR.mem := congrArg Machine.mem hsim.machine
  have hhistEq : sL.history = sR.history := congrArg Machine.history hsim.machine
  have hpendEq : sL.pending = sR.pending := congrArg Machine.pending hsim.machine
  cases hst with
  | @segment a pc seg mem hatPC hcode howner hacc hok =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcL : sL.pc a with
    | none => rw [hpcL] at hpcSim; exact False.elim hpcSim
    | some curL =>
      rw [hpcL] at hpcSim
      cases curL with
      | waiting => exact False.elim hpcSim
      | ready st =>
        obtain ⟨hctaA, rfl⟩ := hpcSim
        obtain ⟨hag, hrun, hrd, hwr, hnx⟩ := local_raw_seg_agree (rd := rd) (w := w) hctaA hnum
        subst hcode
        have hstepL : step (hostLocalLaunch g rd w) sL (.agent a)
            { sL with
              mem := mem
              history := sL.history ++ [.segment a ((((hostLocalLaunch g rd w).program a).segment st).reads sL.mem)
                ((((hostLocalLaunch g rd w).program a).segment st).writes sL.mem)]
              pc := Function.update sL.pc a (((hostLocalLaunch g rd w).program a).next st sL.mem).cursor } :=
          step.segment hpcL rfl (hag.trans howner)
            (fun p hp => by
              rw [hmemEq, hrd, hwr] at hp
              have h := hacc p hp
              simpa only [Machine.trace, hhistEq] using h)
            (by rw [hmemEq, hrun]; exact hok)
        refine ⟨_, hstepL, ?_, ?_⟩
        · change ({ mem := mem, history := sL.history ++ [.segment a _ _], pending := sL.pending } : Machine) =
            { mem := mem, history := sR.history ++ [.segment a _ _], pending := sR.pending }
          rw [hhistEq, hpendEq, hmemEq, hrd, hwr]
        · intro b
          by_cases hb : b = a
          · subst hb; dsimp only; rw [Function.update_self, Function.update_self, hmemEq]; exact hnx
          · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @fire a hd tl k final values hatPC hown hevents =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcL : sL.pc a with
    | none => rw [hpcL] at hpcSim; exact False.elim hpcSim
    | some curL =>
      rw [hpcL] at hpcSim
      cases curL with
      | ready => exact False.elim hpcSim
      | waiting hdL tlL kL =>
        obtain ⟨rfl, rfl, hk⟩ := hpcSim
        have heventsL : FireGroup (hostLocalLaunch g rd w) a sL.toMachine (hdL :: tlL) final values := by
          rw [hsim.machine]
          exact fireGroup_transport (l1 := hostLaunch g rd w) (l2 := hostLocalLaunch g rd w) rfl rfl rfl hevents
        have hlen : values.length = tlL.length + 1 := by
          simpa using fireGroup_length hevents
        refine ⟨_, step.fire hpcL hown heventsL, rfl, ?_⟩
        intro b
        by_cases hb : b = a
        · subst hb; dsimp only; rw [Function.update_self, Function.update_self]; exact hk values hlen
        · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @deliver pre post o b old hout hbound hcnt hord hdisj hacc hfree =>
    have houtL : sL.pending = pre ++ o :: post := hpendEq.trans hout
    have hstepL : step (hostLocalLaunch g rd w) sL (.delivery o.start)
        { sL with
          mem := deliverMemory w sL.toMachine o b old
          pending := pre ++ post
          history := sL.history ++ [.delivered o.owner o.transfer o.start] } :=
      step.deliver houtL hbound
        (fun ha => by rw [hsim.machine]; exact hcnt ha)
        (fun pr hpr => by rw [hsim.machine]; exact hord pr hpr)
        hdisj hacc hfree
    refine ⟨_, hstepL, ?_, hsim.pc⟩
    change ({ mem := deliverMemory w sL.toMachine o b old, history := sL.history ++ _, pending := pre ++ post } : Machine) =
      { mem := deliverMemory w sR.toMachine o b old, history := sR.history ++ _, pending := pre ++ post }
    rw [hsim.machine]

/-- Forward lockstep simulation: every finite S4 run of `hostLocalLaunch g rd physicalWriter`
from an admissible host state matches a run of `hostLaunch g rd physicalWriter` on the exact
same schedule, with identical `mem`, `history`, `pending`, and cursor positions. -/
theorem hostLocal_sim_forward (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {fL : Config (T01LocalState g rd)}
    (runL : Run (hostLocalLaunch g rd physicalWriter) ((hostLocalLaunch g rd physicalWriter).initial initial) cs fL) :
    ∃ fR, Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs fR ∧
      SimConfig (g := g) rd fL fR := by
  suffices aux : ∀ {sL fL : Config (T01LocalState g rd)} {sR : Config Cursor} {cs : Schedule} {ph : CTA g → Phase},
      SimConfig (g := g) rd sL sR → StateInv rd initial sR ph →
      Run (hostLocalLaunch g rd physicalWriter) sL cs fL →
      ∃ fR, Run (hostLaunch g rd physicalWriter) sR cs fR ∧ SimConfig (g := g) rd fL fR from
    aux (simConfig_init (g := g) rd physicalWriter initial) (stateInv_init rd hinit) runL
  intro sL fL sR cs ph hsim inv r
  induction r generalizing sR ph with
  | nil => exact ⟨sR, .nil _, hsim⟩
  | cons st _ ih =>
    obtain ⟨tR, stR, hsim'⟩ := simConfig_step_forward hsim inv.numRanks st
    obtain ⟨ph', inv', _⟩ := stateInv_step inv stR
    obtain ⟨fR, restR, hsimF⟩ := ih hsim' inv'
    exact ⟨fR, .cons stR restR, hsimF⟩

/-- Backward lockstep simulation: every finite S4 run of `hostLaunch g rd physicalWriter` from
any configuration simulated by `sL` lifts to a run of `hostLocalLaunch g rd physicalWriter` on
the exact same schedule. -/
theorem hostLocal_sim_backward_from {rd : DL.WaitReading} {initial : DistState}
    {sL : Config (T01LocalState g rd)} {sR fR : Config Cursor} {cs : Schedule} {ph : CTA g → Phase}
    (hsim : SimConfig (g := g) rd sL sR) (inv : StateInv rd initial sR ph)
    (runR : Run (hostLaunch g rd physicalWriter) sR cs fR) :
    ∃ fL, Run (hostLocalLaunch g rd physicalWriter) sL cs fL ∧ SimConfig (g := g) rd fL fR := by
  induction runR generalizing sL ph with
  | nil => exact ⟨sL, .nil _, hsim⟩
  | cons stR _ ih =>
    obtain ⟨tL, stL, hsim'⟩ := simConfig_step_backward hsim inv.numRanks stR
    obtain ⟨ph', inv', _⟩ := stateInv_step inv stR
    obtain ⟨fL, restL, hsimF⟩ := ih hsim' inv'
    exact ⟨fL, .cons stL restL, hsimF⟩

theorem simConfig_complete {rd : DL.WaitReading} {sL : Config (T01LocalState g rd)}
    {sR : Config Cursor} (hsim : SimConfig (g := g) rd sL sR) : Complete sL ↔ Complete sR := by
  constructor
  · rintro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, by rw [← congrArg Machine.pending hsim.machine]; exact hpend⟩
    have hs := hsim.pc a; rw [hpc a] at hs
    cases h : sR.pc a <;> simp [h, SimCursor] at hs ⊢
  · rintro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, by rw [congrArg Machine.pending hsim.machine]; exact hpend⟩
    have hs := hsim.pc a; rw [hpc a] at hs
    cases h : sL.pc a <;> simp [h, SimCursor] at hs ⊢

#axiomsClean simConfig_init
#print_trust_assumptions simConfig_init
#axiomsClean local_raw_seg_agree
#print_trust_assumptions local_raw_seg_agree
#axiomsClean simConfig_step_forward
#print_trust_assumptions simConfig_step_forward
#axiomsClean simConfig_step_backward
#print_trust_assumptions simConfig_step_backward
#axiomsClean hostLocal_sim_forward
#print_trust_assumptions hostLocal_sim_forward
#axiomsClean hostLocal_sim_backward_from
#print_trust_assumptions hostLocal_sim_backward_from
#axiomsClean simConfig_complete
#print_trust_assumptions simConfig_complete

end VeriTile.Bench.T01.Symbolic
