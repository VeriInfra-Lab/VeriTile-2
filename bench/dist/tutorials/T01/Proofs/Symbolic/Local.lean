import bench.dist.tutorials.T01.Proofs.Symbolic.LocalCursor

/-! #1809. Reachable-cursor T01 program and its launch-wide soundness proof.
The rank count determines which agents start. No initial-memory or execution
hypothesis is used for soundness. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed

open private NonBarrierEvent NoBarrierWork emitWork T01CursorShape rosterDiscipline_append_single
  trace_arrivals_append_single
  from bench.dist.tutorials.T01.Proofs.WholeJudgment
open private prepareLocal enterDist sameLocal_symm from VeriTile.Staging.Dist.TritonDistProgram
open private body_t01Safe prepareLocal_t01Safe T01Reachable.shape
  from bench.dist.tutorials.T01.Proofs.Symbolic.LocalCursor

variable {g : Cfg}

/-- Reachable source-cursor state for the T01 launch over
`agentProgramLocal`. -/
structure T01LocalState (g : Cfg) (rd : DL.WaitReading) where
  cta : CTA g
  cursor : Cursor
  reach : T01Reachable rd cta cursor

/-- Match an agent to one of the launched T01 CTAs. -/
def ctaOfAgent? (g : Cfg) : Agent → Option (CTA g)
  | .cta ⟨r, [pid]⟩ =>
    if h : r < g.n ∧ pid < producers + consumers then some (⟨r, h.1⟩, ⟨pid, h.2⟩) else none
  | _ => none

theorem ctaOfAgent?_ctaAgent (q : CTA g) : ctaOfAgent? g (ctaAgent q) = some q := by
  rcases q with ⟨⟨r, hr⟩, ⟨pid, hp⟩⟩
  have hlt : r < g.n ∧ pid < producers + consumers := ⟨hr, hp⟩
  unfold ctaOfAgent? ctaAgent ctaOf
  simp [hlt]

theorem ctaAgent_of_ctaOfAgent? {a : Agent} {q : CTA g} (h : ctaOfAgent? g a = some q) :
    ctaAgent q = a := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [ctaOfAgent?] at h
    | cons pid rest =>
      cases rest with
      | cons => simp [ctaOfAgent?] at h
      | nil =>
        simp only [ctaOfAgent?] at h
        split_ifs at h with hc
        · cases h; rfl
  | rank _ | group _ _ | thread _ _ _ => simp [ctaOfAgent?] at h

/-- Agent program of `hostLocalLaunch g rd w`, delegating all launched CTAs to
`agentProgramLocal (launchArgs rd g.n q.1.val q.2.val)` on reachable cursors. -/
noncomputable def hostLocalProgram (g : Cfg) (rd : DL.WaitReading) (a : Agent) :
    AgentProgram (T01LocalState g rd) :=
  match ctaOfAgent? g a with
  | none =>
    { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }
  | some q =>
    let args := launchArgs rd g.n q.1.val q.2.val
    { segment := fun st =>
        if st.cta = q then (agentProgramLocal args).segment st.cursor
        else { agent := ctaAgent q, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun st σ =>
        if hq : st.cta = q then
          match hn : (agentProgramLocal args).next st.cursor σ with
          | .finish => .finish
          | .emitGroup hd tl k =>
            .emitGroup hd tl fun vs =>
              if hlen : vs.length = tl.length + 1 then
                ⟨q, k vs, .step (hq ▸ st.reach) hn hlen⟩
              else ⟨q, (body g.n q.1.val).start, .start⟩
        else .finish }

/-- Reachable-cursor `agentProgramLocal` launch of the compiled T01
kernel (`producer_consumer_kernel_fixed`), with one roster per CTA phase. -/
noncomputable def hostLocalLaunch (g : Cfg) (rd : DL.WaitReading) (w : CellWrites) :
    Launch (T01LocalState g rd) where
  program := hostLocalProgram g rd
  start a := (ctaOfAgent? g a).map fun q => ⟨q, (body g.n q.1.val).start, .start⟩
  symm := (launchArgs rd g.n 0 0).symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => match c with | .phase c _ => some [.cta c] | _ => none
  cells := w

private theorem agentProgramLocal_next_congr_t01 {rd : DL.WaitReading} {q : CTA g} {pc : Cursor}
    {σ₁ σ₂ : DistState} (hshape : T01CursorShape (ctaOf q) pc)
    (hlocal : DistState.SameLocal (ctaAgent q) σ₁ σ₂) :
    (agentProgramLocal (launchArgs rd g.n q.1.val q.2.val)).next pc σ₁ =
      (agentProgramLocal (launchArgs rd g.n q.1.val q.2.val)).next pc σ₂ := by
  unfold agentProgramLocal
  dsimp only
  cases h1 : prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc σ₁ with
  | some cut₁ =>
    obtain ⟨cut₂, h2, hnx, _, _⟩ := prepareLocal_t01Safe hshape hlocal h1
    rw [h2, Option.bind_some, Option.bind_some, hnx]
  | none =>
    cases h2 : prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc σ₂ with
    | none => rfl
    | some cut₂ =>
      obtain ⟨cut₁, h1', _, _, _⟩ := prepareLocal_t01Safe hshape (sameLocal_symm hlocal) h2
      rw [h1] at h1'; cases h1'

private theorem agentProgramLocal_footprintSound_t01 {rd : DL.WaitReading} {q : CTA g} {pc : Cursor}
    (hshape : T01CursorShape (ctaOf q) pc) :
    ((agentProgramLocal (launchArgs rd g.n q.1.val q.2.val)).segment pc).FootprintSound := by
  let args := launchArgs rd g.n q.1.val q.2.val
  have henter : ∀ σ : DistState, enterDist args pc σ = some σ := fun σ => by
    simp [enterDist, hshape.1]
  have hrunEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).run σ =
        (prepareLocal args pc σ).bind fun cut => (Segment.ofStmts args.agent cut.evaluated.code).run σ := fun σ => by
    simp [agentProgramLocal, henter]
  have hreadsEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).reads σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).reads σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]; cases prepareLocal args pc σ <;> rfl
  have hwritesEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).writes σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).writes σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]; cases prepareLocal args pc σ <;> rfl
  constructor
  · intro σ σ' hrun p hp
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    rw [hwritesEq, hprep] at hp
    exact (Segment.ofStmts_footprintSound_of_cta (c := ctaOf q) rfl cut.evaluated.code).frame σ σ' hsegRun p hp
  · intro σ σ' hrun
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    exact (Segment.ofStmts_footprintSound_of_cta (c := ctaOf q) rfl cut.evaluated.code).confined σ σ' hsegRun
  · intro σ₁ σ₂ hagree hlocal
    change DistState.SameLocal (ctaAgent q) σ₁ σ₂ at hlocal
    cases h1 : prepareLocal args pc σ₁ with
    | some cut₁ =>
      obtain ⟨cut₂, h2, _, hcode, _⟩ := prepareLocal_t01Safe hshape hlocal h1
      have hseg := Segment.ofStmts_footprintSound_of_cta (a := args.agent) (c := ctaOf q) rfl cut₁.evaluated.code
      have hagree' : DistState.AgreesOn ((Segment.ofStmts args.agent cut₁.evaluated.code).reads σ₁) σ₁ σ₂ := by
        change DistState.AgreesOn (((agentProgramLocal args).segment pc).reads σ₁) σ₁ σ₂ at hagree
        rw [hreadsEq, h1] at hagree; exact hagree
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hagree' hlocal
      refine ⟨?_, ?_, ?_⟩
      · change ((agentProgramLocal args).segment pc).reads σ₂ = ((agentProgramLocal args).segment pc).reads σ₁
        rw [hreadsEq, hreadsEq, h1, h2]; dsimp only; rw [hcode]; exact hr
      · change ((agentProgramLocal args).segment pc).writes σ₂ = ((agentProgramLocal args).segment pc).writes σ₁
        rw [hwritesEq, hwritesEq, h1, h2]; dsimp only; rw [hcode]; exact hw
      · intro σ₁' hrun₁
        rw [hrunEq, h1, Option.bind_some] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        refine ⟨σ₂', ?_, ?_, hlocW⟩
        · rw [hrunEq, h2, Option.bind_some, hcode]; exact hrun₂
        · change DistState.AgreesOn (((agentProgramLocal args).segment pc).writes σ₁) σ₁' σ₂'
          rw [hwritesEq, h1]; exact hagW
    | none =>
      have h2 : prepareLocal args pc σ₂ = none := by
        cases h2' : prepareLocal args pc σ₂ with
        | none => rfl
        | some cut₂ =>
          obtain ⟨cut₁, h1', _, _, _⟩ := prepareLocal_t01Safe hshape (sameLocal_symm hlocal) h2'
          rw [h1] at h1'; cases h1'
      refine ⟨?_, ?_, ?_⟩
      · rw [hreadsEq, hreadsEq, h1, h2]
      · rw [hwritesEq, hwritesEq, h1, h2]
      · intro σ₁' hrun₁
        rw [hrunEq, h1] at hrun₁; cases hrun₁

/-- Run invariant for `hostLocalLaunch` from ANY `s : DistState`, proving `nestedPath`,
`uniqueThreadPath`, and M2 `RosterDiscipline` unconditionally. -/
private structure LocalRunInv (g : Cfg) (rd : DL.WaitReading) (w : CellWrites)
    (c : Config (T01LocalState g rd)) : Prop where
  outsideNone : ∀ a, ctaOfAgent? g a = none → c.pc a = none
  pendingEmpty : c.pending = []
  ownerEq : ∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ q : CTA g, ctaAgent q = a
  rosters : RosterDiscipline (hostLocalLaunch g rd w) c.trace
  ctaBarrier : ∀ q : CTA g,
    match c.pc (ctaAgent q) with
    | none => True
    | some (.ready st) =>
      st.cta = q ∧
      ((NoBarrierWork st.cursor.work ∧
        Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = st.cursor.ctaPhase ∧
        (0 < st.cursor.ctaPhase →
          (ctaAgent q, .wait (.phase (ctaOf q) 0) .ge st.cursor.ctaPhase (.atomic .cta .acquire)) ∈ c.trace)) ∨
       ((∃ tw, st.cursor.work = emitWork (.wait (.phase (ctaOf q) 0) .ge st.cursor.ctaPhase (.atomic .cta .acquire)) :: tw ∧
          NoBarrierWork tw) ∧
        0 < st.cursor.ctaPhase ∧
        Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = st.cursor.ctaPhase))
    | some (.waiting hd tl k) =>
      tl = [] ∧ hd.actor = ctaAgent q ∧
      ((NonBarrierEvent hd.event ∧
        ∀ vs, vs.length = 1 → (k vs).cta = q ∧ NoBarrierWork (k vs).cursor.work ∧
          Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = (k vs).cursor.ctaPhase ∧
          (0 < (k vs).cursor.ctaPhase →
            (ctaAgent q, .wait (.phase (ctaOf q) 0) .ge (k vs).cursor.ctaPhase (.atomic .cta .acquire)) ∈ c.trace)) ∨
       (hd.event = .bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩ ∧
        ∀ vs, vs.length = 1 → (k vs).cta = q ∧
          (∃ tw, (k vs).cursor.work = emitWork (.wait (.phase (ctaOf q) 0) .ge (k vs).cursor.ctaPhase (.atomic .cta .acquire)) :: tw ∧
            NoBarrierWork tw) ∧
          0 < (k vs).cursor.ctaPhase ∧
          Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) + 1 = (k vs).cursor.ctaPhase ∧
          (0 < Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) →
            (ctaAgent q, .wait (.phase (ctaOf q) 0) .ge (Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0)) (.atomic .cta .acquire)) ∈ c.trace)) ∨
       (∃ ph, hd.event = .wait (.phase (ctaOf q) 0) .ge ph (.atomic .cta .acquire) ∧
        0 < ph ∧ Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = ph ∧
        ∀ vs, vs.length = 1 → (k vs).cta = q ∧ NoBarrierWork (k vs).cursor.work ∧ (k vs).cursor.ctaPhase = ph))

private theorem localRunInv_init (g : Cfg) (rd : DL.WaitReading) (w : CellWrites) (s : DistState) :
    LocalRunInv g rd w ((hostLocalLaunch g rd w).initial s) where
  outsideNone a hnone := by simp [Launch.initial, hostLocalLaunch, hnone]
  pendingEmpty := rfl
  ownerEq _ hx := nomatch hx
  rosters pre y post heq := by simp [Launch.initial, Machine.trace] at heq
  ctaBarrier q := by
    dsimp only [Launch.initial, hostLocalLaunch]
    rw [ctaOfAgent?_ctaAgent]
    refine ⟨rfl, Or.inl ⟨fun w hw => ?_, rfl, fun h => by cases h⟩⟩
    obtain rfl := List.mem_singleton.mp hw
    exact body_t01Safe q.1

private theorem localRunInv_step {rd : DL.WaitReading} {w : CellWrites}
    {s t : Config (T01LocalState g rd)} {c : Choice}
    (inv : LocalRunInv g rd w s) (hst : step (hostLocalLaunch g rd w) s c t) :
    LocalRunInv g rd w t := by
  have inj : Function.Injective (@ctaAgent g) := by
    intro q q' e
    simpa only [ctaOfAgent?_ctaAgent, Option.some.injEq] using congrArg (ctaOfAgent? g) e
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pendingEmpty] at hout; cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode howner _ hok =>
    cases hca : ctaOfAgent? g a with
    | none => rw [inv.outsideNone a hca] at hatPC; cases hatPC
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      subst ha
      have hcb := inv.ctaBarrier q
      rw [hatPC] at hcb
      obtain ⟨hcta, hbr⟩ := hcb
      have hsegTrace : (s.history ++ [Occurrence.segment (ctaAgent q) (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event? =
          s.trace := by
        simp [Machine.trace, Occurrence.event?]
      refine ⟨?_, inv.pendingEmpty, ?_, by dsimp only [Machine.trace]; rw [hsegTrace]; exact inv.rosters, ?_⟩
      · intro b hnone
        have hne : b ≠ ctaAgent q := fun e => by rw [e, ctaOfAgent?_ctaAgent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.outsideNone b hnone
      · intro x hx b hprog
        rcases List.mem_append.mp hx with h1 | h2
        · exact inv.ownerEq x h1 b hprog
        · obtain rfl := List.mem_singleton.mp h2
          simp only [Occurrence.program?, Option.some.injEq] at hprog
          subst hprog; exact ⟨rfl, q, rfl⟩
      · intro q'
        by_cases hqq : q' = q
        · subst q'
          dsimp only
          rw [Function.update_self]
          have hcurCases :
              (((hostLocalLaunch g rd w).program (ctaAgent q)).next pc s.mem).cursor = none ∨
              ∃ hd tl k, ∃ (hn : (agentProgramLocal (launchArgs rd g.n q.1.val q.2.val)).next pc.cursor s.mem = .emitGroup hd tl k),
                (((hostLocalLaunch g rd w).program (ctaAgent q)).next pc s.mem).cursor =
                  some (.waiting hd tl fun vs =>
                    if hlen : vs.length = tl.length + 1 then ⟨q, k vs, .step (hcta ▸ pc.reach) hn hlen⟩
                    else ⟨q, (body g.n q.1.val).start, .start⟩) := by
            dsimp only [hostLocalLaunch, hostLocalProgram]
            rw [hca]; simp only [hcta, dite_true]
            split
            · exact Or.inl rfl
            · rename_i hd tl k hn; exact Or.inr ⟨hd, tl, k, hn, rfl⟩
          rcases hcurCases with hcur | ⟨hd, tl, k, hn, hcur⟩
          · rw [hcur]; trivial
          · rw [hcur]
            dsimp only
            unfold agentProgramLocal at hn; dsimp only at hn
            cases hp : prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc.cursor s.mem with
            | none => simp [hp] at hn
            | some cut =>
              cases hnx : cut.next with
              | none => simp [hp, hnx] at hn
              | some pair =>
                obtain ⟨grp, rest⟩ := pair
                simp only [hp, hnx, Option.bind_some, Next.emitGroup.injEq] at hn
                obtain ⟨rfl, rfl, rfl⟩ := hn
                have hshape : T01CursorShape (ctaOf q) pc.cursor := by
                  have hr := pc.reach; rw [hcta] at hr; exact T01Reachable.shape hr
                obtain ⟨_, _, _, _, hspec⟩ := prepareLocal_t01Safe hshape (by rfl) hp
                obtain ⟨htl, hrl, _, hcase⟩ := hspec grp rest hnx
                have htr : ((s.history ++ [Occurrence.segment (ctaAgent q) (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?) = s.trace := hsegTrace
                rcases hcase with ⟨ev, hhd, hnb, hphEq, hnb0, hnb'⟩ | ⟨hhd, hphEq, hnb0, tw, hwk', htw'⟩ | ⟨hhd, hpos, hphEq, hnb', tw, hpw⟩
                · refine ⟨by simp [htl], by simp [hhd, SiteEvent.emission, launchArgs, ctaAgent, ctaOf],
                    Or.inl ⟨by simp [hhd, SiteEvent.emission]; exact hnb, fun vs hlen => ?_⟩⟩
                  have hlen' : vs.length = (grp.tail.map (SiteEvent.emission (launchArgs rd g.n q.1.val q.2.val).agent)).length + 1 := by
                    simp [htl, hlen]
                  simp only [hlen', dite_true, Cursor.resume_flat hrl, hphEq]
                  rcases hbr with ⟨_, harr, hwait⟩ | ⟨⟨tw0, hpw0, _⟩, _⟩
                  · exact ⟨trivial, hnb', by dsimp only [Machine.trace]; rw [htr]; exact harr,
                      fun hp0 => by dsimp only [Machine.trace]; rw [htr]; exact hwait hp0⟩
                  · have hitem := hnb0 _ (by rw [hpw0]; exact List.mem_cons_self ..)
                    obtain ⟨_, _, ev0, hev0, hnbEv0⟩ := hitem
                    cases hev0; simp [NonBarrierEvent, Counter.IsBarrier] at hnbEv0
                · refine ⟨by simp [htl], by simp [hhd, SiteEvent.emission, launchArgs, ctaAgent, ctaOf],
                    Or.inr (Or.inl ⟨by simp [hhd, SiteEvent.emission], fun vs hlen => ?_⟩)⟩
                  have hlen' : vs.length = (grp.tail.map (SiteEvent.emission (launchArgs rd g.n q.1.val q.2.val).agent)).length + 1 := by
                    simp [htl, hlen]
                  simp only [hlen', dite_true, Cursor.resume_flat hrl, hphEq]
                  rcases hbr with ⟨_, harr, hwait⟩ | ⟨⟨tw0, hpw0, _⟩, _⟩
                  · refine ⟨trivial, ⟨tw, hwk', htw'⟩, by omega, by dsimp only [Machine.trace]; rw [htr, harr], fun hp0 => ?_⟩
                    dsimp only [Machine.trace] at hp0 ⊢; rw [htr] at hp0 ⊢; rw [harr] at hp0 ⊢; exact hwait hp0
                  · have hitem := hnb0 _ (by rw [hpw0]; exact List.mem_cons_self ..)
                    obtain ⟨_, _, ev0, hev0, hnbEv0⟩ := hitem
                    cases hev0; simp [NonBarrierEvent, Counter.IsBarrier] at hnbEv0
                · refine ⟨by simp [htl], by simp [hhd, SiteEvent.emission, launchArgs, ctaAgent, ctaOf],
                    Or.inr (Or.inr ⟨pc.cursor.ctaPhase, by simp [hhd, SiteEvent.emission], hpos, ?_, fun vs hlen => ?_⟩)⟩
                  · rcases hbr with ⟨hnb0, _⟩ | ⟨_, _, harr⟩
                    · have hitem := hnb0 _ (by rw [hpw]; exact List.mem_cons_self ..)
                      obtain ⟨_, _, ev0, hev0, hnbEv0⟩ := hitem
                      cases hev0; simp [NonBarrierEvent, Counter.IsBarrier] at hnbEv0
                    · dsimp only [Machine.trace]; rw [htr]; exact harr
                  · have hlen' : vs.length = (grp.tail.map (SiteEvent.emission (launchArgs rd g.n q.1.val q.2.val).agent)).length + 1 := by
                      simp [htl, hlen]
                    simp only [hlen', dite_true, Cursor.resume_flat hrl]
                    exact ⟨trivial, hnb', hphEq⟩
        · have hne : ctaAgent q' ≠ ctaAgent q := fun e => hqq (inj e)
          dsimp only
          rw [Function.update_of_ne hne]
          have hcb' := inv.ctaBarrier q'
          simpa only [Machine.trace, hsegTrace] using hcb'
  | @fire a hd tl k final values hatPC _ hevents =>
    cases hca : ctaOfAgent? g a with
    | none => rw [inv.outsideNone a hca] at hatPC; cases hatPC
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      subst ha
      have hcb := inv.ctaBarrier q
      rw [hatPC] at hcb
      obtain ⟨rfl, hact, hcase⟩ := hcb
      cases hevents with
      | cons _ _ _ hfire hrest =>
        cases hrest with
        | nil =>
          have htr : (s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event? =
              s.trace ++ [(ctaAgent q, hd.event)] := by
            simp [Machine.trace, Occurrence.event?, hact]
          have hnoInit : ∀ tr, hd.event ≠ .initiate tr := by
            rcases hcase with ⟨hnb, _⟩ | ⟨heq, _⟩ | ⟨_, heq, _⟩
            · intro tr h; rw [h] at hnb; exact hnb
            · intro tr h; rw [heq] at h; cases h
            · intro tr h; rw [heq] at h; cases h
          have hros' : RosterDiscipline (hostLocalLaunch g rd w) (s.trace ++ [(ctaAgent q, hd.event)]) := by
            apply rosterDiscipline_append_single inv.rosters
            intro c hbar
            rcases hcase with ⟨hnb, _⟩ | ⟨heq, hk⟩ | ⟨ph, heq, hpos, harr, _⟩
            · refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => ?_⟩
              · cases hev : hd.event with
                | bump b' =>
                  rw [hev] at hnb hb
                  simp only [Event.bump?, Option.some.injEq] at hb
                  subst hb; simp only [NonBarrierEvent] at hnb; rw [hbc] at hnb; exact False.elim (hnb hbar)
                | complete _ => rw [hev] at hnb; exact False.elim hnb
                | _ => rw [hev] at hb; simp [Event.bump?] at hb
              · dsimp only at hw; rw [hw] at hnb; exact False.elim (hnb hbar)
            · refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => ?_⟩
              · rw [heq] at hb; cases hb; subst hbc
                refine ⟨[ctaAgent q], .atomic .cta .release, rfl, by simp, rfl, by simp, rfl, ?_⟩
                obtain ⟨_, _, _, _, hwait⟩ := hk [none] rfl
                by_cases hz : Trace.arrivals s.trace (ctaAgent q) (.phase (ctaOf q) 0) = 0
                · exact Or.inl hz
                · refine Or.inr ⟨.atomic .cta .acquire, ?_⟩
                  simpa using hwait (by omega)
              · dsimp only at hw; rw [heq] at hw; cases hw
            · refine ⟨fun b hb _ => (by rw [heq] at hb; cases hb), fun cmp n m members hw hros => ?_⟩
              dsimp only at hw; rw [heq] at hw; cases hw
              simp only [hostLocalLaunch, Option.some.injEq] at hros
              subst hros
              exact ⟨List.mem_singleton.mpr rfl, rfl, by rw [harr]; exact hpos, by simp [harr]⟩
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · intro b hnone
            have hne : b ≠ ctaAgent q := fun e => by rw [e, ctaOfAgent?_ctaAgent] at hnone; cases hnone
            dsimp only; rw [Function.update_of_ne hne]; exact inv.outsideNone b hnone
          · cases hfire with
            | initiate _ _ => exact False.elim (hnoInit _ rfl)
            | _ => exact inv.pendingEmpty
          · intro x hx b hprog
            rcases List.mem_append.mp hx with h1 | h2
            · exact inv.ownerEq x h1 b hprog
            · obtain rfl := List.mem_singleton.mp h2
              simp only [Occurrence.program?, Option.some.injEq] at hprog
              subst hprog; exact ⟨hact, q, rfl⟩
          · change RosterDiscipline _ ((s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event?)
            rw [htr]; exact hros'
          · intro q'
            by_cases hqq : q' = q
            · subst q'
              dsimp only
              rw [Function.update_self]
              rcases hcase with ⟨hnb, hk⟩ | ⟨heq, hk⟩ | ⟨ph, heq, hpos, harr, hk⟩
              · obtain ⟨hcta, hwk, harr, hwait⟩ := hk [_] rfl
                have hnoB : ¬ (ctaAgent q = ctaAgent q ∧ hd.event.bump?.map Bump.counter = some (.phase (ctaOf q) 0)) := by
                  rintro ⟨_, hb⟩
                  cases hev : hd.event with
                  | bump b =>
                    rw [hev] at hnb hb
                    simp only [Event.bump?, Option.map_some, Option.some.injEq] at hb
                    simp only [NonBarrierEvent] at hnb; rw [hb] at hnb; exact hnb trivial
                  | complete _ => rw [hev] at hnb; exact False.elim hnb
                  | _ => rw [hev] at hb; simp [Event.bump?] at hb
                refine ⟨hcta, Or.inl ⟨hwk, ?_, fun hp0 => ?_⟩⟩
                · change Trace.arrivals ((s.history ++ _).filterMap Occurrence.event?) _ _ = _
                  rw [htr, trace_arrivals_append_single, if_neg hnoB, Nat.add_zero]; exact harr
                · change _ ∈ (s.history ++ _).filterMap Occurrence.event?
                  rw [htr]; exact List.mem_append_left _ (hwait hp0)
              · obtain ⟨hcta, hpw, hpos, harr, _⟩ := hk [_] rfl
                refine ⟨hcta, Or.inr ⟨hpw, hpos, ?_⟩⟩
                change Trace.arrivals ((s.history ++ _).filterMap Occurrence.event?) _ _ = _
                rw [htr, trace_arrivals_append_single, if_pos ⟨rfl, by simp [heq, Event.bump?]⟩]
                exact harr
              · obtain ⟨hcta, hwk, hphEq⟩ := hk [_] rfl
                refine ⟨hcta, Or.inl ⟨hwk, ?_, fun _ => ?_⟩⟩
                · change Trace.arrivals ((s.history ++ _).filterMap Occurrence.event?) _ _ = _
                  rw [htr, trace_arrivals_append_single, if_neg (by simp [heq, Event.bump?]), Nat.add_zero]
                  rw [hphEq]; exact harr
                · change _ ∈ (s.history ++ _).filterMap Occurrence.event?
                  rw [htr, hphEq]; exact List.mem_append_right _ (by simp [heq])
            · have hne : ctaAgent q' ≠ ctaAgent q := fun e => hqq (inj e)
              have hneSym : ctaAgent q ≠ ctaAgent q' := Ne.symm hne
              dsimp only
              rw [Function.update_of_ne hne]
              have hcb' := inv.ctaBarrier q'
              have harrEq : Trace.arrivals ((s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event?)
                  (ctaAgent q') (.phase (ctaOf q') 0) =
                  Trace.arrivals s.trace (ctaAgent q') (.phase (ctaOf q') 0) := by
                rw [htr, trace_arrivals_append_single, if_neg (fun h => hneSym h.1), Nat.add_zero]
              have hmemPres : ∀ e, e ∈ s.trace →
                  e ∈ (s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event? :=
                fun e he => by rw [htr]; exact List.mem_append_left _ he
              cases hpc' : s.pc (ctaAgent q') with
              | none => trivial
              | some cur =>
                rw [hpc'] at hcb'
                cases cur with
                | ready st =>
                  obtain ⟨hcta, hbr⟩ := hcb'
                  refine ⟨hcta, ?_⟩
                  rcases hbr with ⟨hwk, harr, hwait⟩ | ⟨hpw, hpos, harr⟩
                  · exact Or.inl ⟨hwk, by dsimp only [Machine.trace]; rw [harrEq]; exact harr,
                      fun hp0 => by dsimp only [Machine.trace]; exact hmemPres _ (hwait hp0)⟩
                  · exact Or.inr ⟨hpw, hpos, by dsimp only [Machine.trace]; rw [harrEq]; exact harr⟩
                | waiting hd' tl' k' =>
                  obtain ⟨htl', hact', hbr⟩ := hcb'
                  refine ⟨htl', hact', ?_⟩
                  rcases hbr with ⟨hnb, hk⟩ | ⟨heq', hk⟩ | ⟨ph, heq', hpos, harr, hk⟩
                  · refine Or.inl ⟨hnb, fun vs hlen => ?_⟩
                    obtain ⟨h1, h2, h3, h4⟩ := hk vs hlen
                    exact ⟨h1, h2, by dsimp only [Machine.trace]; rw [harrEq]; exact h3,
                      fun hp0 => by dsimp only [Machine.trace]; exact hmemPres _ (h4 hp0)⟩
                  · refine Or.inr (Or.inl ⟨heq', fun vs hlen => ?_⟩)
                    obtain ⟨h1, h2, h3, h4, h5⟩ := hk vs hlen
                    exact ⟨h1, h2, h3, by dsimp only [Machine.trace]; rw [harrEq]; exact h4,
                      fun hp0 => by
                        dsimp only [Machine.trace] at hp0 ⊢
                        rw [harrEq] at hp0 ⊢
                        exact hmemPres _ (h5 hp0)⟩
                  · exact Or.inr (Or.inr ⟨ph, heq', hpos, by dsimp only [Machine.trace]; rw [harrEq]; exact harr, hk⟩)

private theorem localRunInv_of_run {rd : DL.WaitReading} {w : CellWrites} {s : DistState}
    {cs : Schedule} {f : Config (T01LocalState g rd)}
    (run : Run (hostLocalLaunch g rd w) ((hostLocalLaunch g rd w).initial s) cs f) :
    LocalRunInv g rd w f := by
  suffices aux : ∀ {c1 c2 : Config (T01LocalState g rd)} {cs : Schedule},
      LocalRunInv g rd w c1 → Run (hostLocalLaunch g rd w) c1 cs c2 → LocalRunInv g rd w c2 from
    aux (localRunInv_init g rd w s) run
  intro c1 c2 cs inv r
  induction r with
  | nil => exact inv
  | cons st _ ih => exact ih (localRunInv_step inv st)

/-- Unconditional `SoundLaunch` for the compiled T01 launch
`hostLocalLaunch g rd w` (all 7 fields: `localNext`, `footprints`, `pidLength`, `groups`,
`nestedPath`, `uniqueThreadPath`, `rosters`), for both `EQ` and `GE` and any `w : CellWrites`. -/
theorem hostLocalLaunch_sound (g : Cfg) (rd : DL.WaitReading) (w : CellWrites) :
    SoundLaunch (hostLocalLaunch g rd w) where
  localNext a pc σ τ _ hlocal := by
    dsimp only [hostLocalLaunch, hostLocalProgram] at hlocal ⊢
    cases hca : ctaOfAgent? g a with
    | none => rfl
    | some q =>
      simp only [hca] at hlocal ⊢
      by_cases hq : pc.cta = q
      · have hloc' : DistState.SameLocal (ctaAgent q) σ τ := by
          simpa [hq, agentProgramLocal, launchArgs, ctaAgent, ctaOf] using hlocal
        have hshape : T01CursorShape (ctaOf q) pc.cursor := by
          have hr := pc.reach; rw [hq] at hr; exact T01Reachable.shape hr
        have hcongr := agentProgramLocal_next_congr_t01 (rd := rd) hshape hloc'
        simp only [hq, dite_true]
        split
        · rename_i hn1
          split
          · rfl
          · rename_i h2 t2 k2 hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
        · rename_i h1 t1 k1 hn1
          split
          · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
          · rename_i h2 t2 k2 hn2
            rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
            obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl
      · simp [hq]
  footprints a pc := by
    dsimp only [hostLocalLaunch, hostLocalProgram]
    cases hca : ctaOfAgent? g a with
    | none => exact emptySegment_footprintSound a
    | some q =>
      dsimp only
      by_cases hq : pc.cta = q
      · simp only [hq, ite_true]
        have hshape : T01CursorShape (ctaOf q) pc.cursor := by
          have hr := pc.reach; rw [hq] at hr; exact T01Reachable.shape hr
        exact agentProgramLocal_footprintSound_t01 hshape
      · simp only [hq, ite_false]
        exact emptySegment_footprintSound (ctaAgent q)
  pidLength a c hstart hcta := by
    dsimp only [hostLocalLaunch] at hstart ⊢
    cases hca : ctaOfAgent? g a with
    | none => simp [hca] at hstart
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      rw [← ha] at hcta; simp [ctaAgent, ctaOf, Agent.cta?] at hcta
      subst hcta; rfl
  groups a pc s hd tl k hnext := by
    dsimp only [hostLocalLaunch, hostLocalProgram] at hnext
    cases hca : ctaOfAgent? g a with
    | none => simp [hca] at hnext
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      simp only [hca] at hnext
      by_cases hq : pc.cta = q
      · simp only [hq, dite_true] at hnext
        split at hnext
        · cases hnext
        · rename_i h' t' k' hn
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, rfl⟩ := hnext
          unfold agentProgramLocal at hn; dsimp only at hn
          cases hp : prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc.cursor s with
          | none => rw [hp] at hn; cases hn
          | some cut =>
            rw [hp] at hn
            simp only [Option.bind_some] at hn
            cases hnx : cut.next with
            | none => rw [hnx] at hn; cases hn
            | some pair =>
              obtain ⟨grp, rest⟩ := pair
              rw [hnx] at hn
              simp only [Next.emitGroup.injEq] at hn
              obtain ⟨rfl, rfl, _⟩ := hn
              have hshape : T01CursorShape (ctaOf q) pc.cursor := by
                have hr := pc.reach; rw [hq] at hr; exact T01Reachable.shape hr
              obtain ⟨_, _, _, _, hspec⟩ := prepareLocal_t01Safe hshape (by rfl) hp
              obtain ⟨htl, _, _, hcase⟩ := hspec grp rest hnx
              have htailEmpty : grp.tail.map (SiteEvent.emission (launchArgs rd g.n q.1.val q.2.val).agent) = [] := by
                simp [htl]
              have hactor : (grp.head.emission (launchArgs rd g.n q.1.val q.2.val).agent).actor = ctaAgent q := by
                rcases hcase with ⟨ev, hhd, _⟩ | ⟨hhd, _⟩ | ⟨hhd, _⟩ <;>
                  simp [hhd, SiteEvent.emission, launchArgs, ctaAgent, ctaOf]
              refine ⟨Or.inl htailEmpty, fun x hx => ?_⟩
              simp only [htl, List.map_nil, List.mem_singleton] at hx
              subst hx
              rw [hactor, ha]
              cases a <;> first | rfl | exact ⟨rfl, rfl⟩
      · simp [hq] at hnext
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have inv := localRunInv_of_run run
    have hx' := (inv.ownerEq x hx a hpx).1
    have hy' := (inv.ownerEq y hy a hpy).1
    left; rw [hx', hy']
    cases a <;> first | rfl | exact ⟨rfl, rfl⟩
  uniqueThreadPath s sched f run x hx _ _ c grp t hown _ a _ hpx _ := by
    have inv := localRunInv_of_run run
    obtain ⟨hxo, q, hq⟩ := inv.ownerEq x hx a hpx
    rw [hown, ← hq] at hxo
    cases hxo
  rosters s sched f run := (localRunInv_of_run run).rosters

#axiomsClean ctaOfAgent?_ctaAgent
#print_trust_assumptions ctaOfAgent?_ctaAgent
#axiomsClean ctaAgent_of_ctaOfAgent?
#print_trust_assumptions ctaAgent_of_ctaOfAgent?
#axiomsClean agentProgramLocal_next_congr_t01
#print_trust_assumptions agentProgramLocal_next_congr_t01
#axiomsClean agentProgramLocal_footprintSound_t01
#print_trust_assumptions agentProgramLocal_footprintSound_t01
#axiomsClean localRunInv_init
#print_trust_assumptions localRunInv_init
#axiomsClean localRunInv_step
#print_trust_assumptions localRunInv_step
#axiomsClean localRunInv_of_run
#print_trust_assumptions localRunInv_of_run
#axiomsClean hostLocalLaunch_sound
#print_trust_assumptions hostLocalLaunch_sound

end VeriTile.Bench.T01.Symbolic
