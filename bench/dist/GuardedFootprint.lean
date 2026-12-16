import VeriTile.Staging.Dist.TritonDistProgram

/-! Unsigned (#1491). Shared `FootprintSound` and `DistState` local-view proof
helpers for locally guarded `agentProgramLocal` cursors.

Consolidates the duplicate `guarded_agentProgramLocal_footprintSound` theorem and
supporting local-state lemmas previously duplicated between
`bench/dist/tutorials/T07/Proofs/AllSchedules.lean` and
`bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerProducer.lean`. -/

namespace VeriTile.Bench.Dist.GuardedFootprint
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private write from VeriTile.Dist.State
noncomputable section

theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₂ σ₁ := by
  have hr := (congrArg BlockState.regs hl).symm
  have hp := (congrArg BlockState.pids hl).symm
  have hu := (congrArg BlockState.undef hl).symm
  have hn := (congrArg BlockState.numPids hl).symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a; cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

theorem blockAgree_of_agreesOn {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {Q : Set BlockCell} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn ((fun x : BlockCell => ViewName.address a x.1 x.2) '' Q) σ₁ σ₂)
    (hl : DistState.SameLocal a σ₁ σ₂) :
    BlockAgree Q (σ₁.view a) (σ₂.view a) := by
  unfold DistState.SameLocal at hl
  refine ⟨?_, by simpa using congrArg BlockState.regs hl, by simpa using congrArg BlockState.pids hl,
    by simpa using congrArg BlockState.undef hl, by simpa using congrArg BlockState.numPids hl⟩
  intro r off hmem
  have h1 := hag (ViewName.address a r off) ⟨(r, off), hmem, rfl⟩
  have hv := ViewName.visible_address a r off
  have hn := ViewName.name_address a r off hv
  rw [DistState.view_eq_subView, DistState.view_eq_subView]
  have hm1 := DistState.subView_mem_visible σ₁ ha (ViewName.address a r off) hv
  have hm2 := DistState.subView_mem_visible σ₂ ha (ViewName.address a r off) hv
  rw [hn] at hm1 hm2
  exact hm1.trans (h1.trans hm2.symm)

theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have hr12 : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs h12
  have hr23 : (σ₂.view a).regs = (σ₃.view a).regs := by simpa using congrArg BlockState.regs h23
  have hp12 : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids h12
  have hp23 : (σ₂.view a).pids = (σ₃.view a).pids := by simpa using congrArg BlockState.pids h23
  have hu12 : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef h12
  have hu23 : (σ₂.view a).undef = (σ₃.view a).undef := by simpa using congrArg BlockState.undef h23
  have hn12 : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids h12
  have hn23 : (σ₂.view a).numPids = (σ₃.view a).numPids := by simpa using congrArg BlockState.numPids h23
  have hr := hr12.trans hr23
  have hp := hp12.trans hp23
  have hu := hu12.trans hu23
  have hn := hn12.trans hn23
  cases h1 : σ₁.view a; cases h3 : σ₃.view a
  rw [h1, h3] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

theorem setView_setView (σ : DistState) (a : Agent) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
  cases a with
  | rank _ => rfl
  | cta c =>
    change write (write σ (.cta c) b₁) (.cta c) b₂ = write σ (.cta c) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.cta c) p <;> simp [hv]
    · funext t; by_cases ht : t = .cta c <;> simp [Function.update, ht]
  | group c g0 =>
    change write (write σ (.group c g0) b₁) (.group c g0) b₂ = write σ (.group c g0) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.group c g0) p <;> simp [hv]
    · funext t; by_cases ht : t = .group c g0 <;> simp [Function.update, ht]
  | thread c g0 t0 =>
    change write (write σ (.thread c g0 t0) b₁) (.thread c g0 t0) b₂ = write σ (.thread c g0 t0) b₂
    unfold write; congr 1
    · funext p; by_cases hv : ViewName.Visible (.thread c g0 t0) p <;> simp [hv]
    · funext t; by_cases ht : t = .thread c g0 t0 <;> simp [Function.update, ht]

theorem cell_setView_of_same_mem {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {s' : BlockState} (hmem : s'.mem = (σ.view a).mem) (p : Addr) :
    (σ.setView a s').cell p = σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha s' p hv, hmem, DistState.view_eq_subView,
      DistState.subView_mem_visible σ ha p hv]
  · exact DistState.cell_setSubView_of_not_visible σ a s' p hv

theorem cursor_enter_preserves {pc : Cursor} {s s' : BlockState} (h : pc.enter s = some s') :
    s'.mem = s.mem ∧ s'.pids = s.pids ∧ s'.undef = s.undef ∧ s'.numPids = s.numPids := by
  unfold Cursor.enter at h
  cases hinv : pc.invalid <;> simp only [hinv] at h
  · cases hret : pc.returned with
    | none => simp only [hret] at h; cases h; exact ⟨rfl, rfl, rfl, rfl⟩
    | some pair =>
      simp only [hret, guard, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
      rcases h with ⟨_, _, _, _, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl⟩
  · cases h

theorem view_setView_of_enter {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {pc : Cursor} {s' : BlockState} (h : pc.enter (σ.view a) = some s') :
    (σ.setView a s').view a = s' := by
  obtain ⟨_, hp, hu, hn⟩ := cursor_enter_preserves h
  have hbase : (σ.view a).pids = DistState.programIds c.pid ∧
      (σ.view a).undef = (σ.context a).undef ∧ (σ.view a).numPids = (σ.context a).numPids := by
    rw [DistState.view_eq_subView]
    refine ⟨DistState.subView_pids σ ha, ?_, ?_⟩
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
    · cases a <;> simp [Agent.cta?, DistState.subView] at ha ⊢ <;> rfl
  exact DistState.view_setView ha σ s' (hp.trans hbase.1) (hu.trans hbase.2.1) (hn.trans hbase.2.2)

open Classical in
/-- `FootprintSound` for a locally guarded `agentProgramLocal` cursor whose `prepare`
and `enter` succeed on every state satisfying the purely local guard `G`. -/
theorem guarded_agentProgramLocal_footprintSound {args : LaunchArgs} {c : Cta}
    {pc : Cursor} {G : BlockState → Prop}
    (ha : args.agent.cta? = some c)
    (hbr : ∀ Q, args.ByteRangeRespects Q)
    (hG : ∀ σ₁ σ₂, DistState.SameLocal args.agent σ₁ σ₂ → (G (σ₁.view args.agent) ↔ G (σ₂.view args.agent)))
    (hprep : ∀ σ : DistState, G (σ.view args.agent) → ∃ cut, pc.prepare args (σ.view args.agent) = some cut)
    (hent : ∀ σ : DistState, G (σ.view args.agent) → ∃ s', pc.enter (σ.view args.agent) = some s' ∧
      enterDist args pc σ = some (σ.setView args.agent s')) :
    ({ agent := args.agent
       run := fun σ => if G (σ.view args.agent) then ((agentProgramLocal args).segment pc).run σ else none
       reads := fun σ => if G (σ.view args.agent) then ((agentProgramLocal args).segment pc).reads σ else ∅
       writes := fun σ => if G (σ.view args.agent) then ((agentProgramLocal args).segment pc).writes σ else ∅ } : Segment).FootprintSound := by
  have hprepLoc : ∀ σ : DistState, G (σ.view args.agent) → ∃ cut, prepareLocal args pc σ = some cut := by
    intro σ hg
    obtain ⟨cut, hc⟩ := hprep σ hg
    refine ⟨cut, ?_⟩
    simp [prepareLocal, ha, hc]
  constructor
  · intro σ σ' hrun p hp
    dsimp only at hrun hp
    by_cases hg : G (σ.view args.agent)
    · rw [if_pos hg] at hrun hp
      obtain ⟨cut, hpc⟩ := hprepLoc σ hg
      obtain ⟨s', hs', hed⟩ := hent σ hg
      simp only [agentProgramLocal, hpc, hed, bind, Option.bind_some] at hrun hp
      have hfr := (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).frame _ _ hrun p hp
      have hcell : (σ.setView args.agent s').cell p = σ.cell p :=
        cell_setView_of_same_mem ha σ (cursor_enter_preserves hs').1 p
      exact hfr.trans hcell
    · rw [if_neg hg] at hrun; cases hrun
  · intro σ σ' hrun
    dsimp only at hrun
    by_cases hg : G (σ.view args.agent)
    · rw [if_pos hg] at hrun
      obtain ⟨cut, hpc⟩ := hprepLoc σ hg
      obtain ⟨s', _, hed⟩ := hent σ hg
      simp only [agentProgramLocal, hpc, hed, bind, Option.bind_some] at hrun
      obtain ⟨⟨b, hb⟩, hconf⟩ := (Segment.ofStmts_footprintSound_of_cta ha cut.evaluated.code).confined _ _ hrun
      refine ⟨⟨b, ?_⟩, ?_⟩
      · exact hb.trans (setView_setView σ args.agent s' b)
      · intro a hna hnb
        have hne : a ≠ args.agent := fun heq => hna (heq ▸ agent_within_refl a)
        exact sameLocal_trans (DistState.sameLocal_setView_ne σ hne s') (hconf a hna hnb)
    · rw [if_neg hg] at hrun; cases hrun
  · intro σ₁ σ₂ hag hl
    change DistState.SameLocal args.agent σ₁ σ₂ at hl
    by_cases hg1 : G (σ₁.view args.agent)
    · have hg2 : G (σ₂.view args.agent) := (hG σ₁ σ₂ hl).mp hg1
      dsimp only at hag ⊢
      rw [if_pos hg1] at hag
      simp only [hg1, hg2, ite_true]
      obtain ⟨cut₁, hpc₁⟩ := hprepLoc σ₁ hg1
      obtain ⟨s₁', hs₁', hed₁⟩ := hent σ₁ hg1
      obtain ⟨s₂', hs₂', hed₂⟩ := hent σ₂ hg2
      have hvs1 : (σ₁.setView args.agent s₁').view args.agent = s₁' := view_setView_of_enter ha σ₁ hs₁'
      have hvs2 : (σ₂.setView args.agent s₂').view args.agent = s₂' := view_setView_of_enter ha σ₂ hs₂'
      have hp₁ : pc.prepare args (σ₁.view args.agent) = some cut₁ := by
        simp [prepareLocal, ha] at hpc₁; exact hpc₁
      let Q := (stmtsFoot cut₁.evaluated.code s₁').1
      have hreads1 : ((agentProgramLocal args).segment pc).reads σ₁ = (fun x : BlockCell => ViewName.address args.agent x.1 x.2) '' Q := by
        simp only [agentProgramLocal, hpc₁, hed₁, Segment.ofStmts, hvs1]
        rfl
      rw [hreads1] at hag
      have hba : BlockAgree Q (σ₁.view args.agent) (σ₂.view args.agent) :=
        blockAgree_of_agreesOn ha hag hl
      obtain ⟨cut₂, hp₂, _, hcode, _⟩ := Cursor.prepare_frame (hbr Q) hp₁ hs₁' hba (Set.Subset.refl Q)
      have hpc₂ : prepareLocal args pc σ₂ = some cut₂ := by simp [prepareLocal, ha, hp₂]
      have hed_sameLocal : DistState.SameLocal args.agent (σ₁.setView args.agent s₁') (σ₂.setView args.agent s₂') := by
        unfold Cursor.enter at hs₁' hs₂'
        cases hinv : pc.invalid <;> simp only [hinv] at hs₁' hs₂'
        · cases hret : pc.returned with
          | none =>
            simp only [hret] at hs₁' hs₂'
            rcases Option.some.inj hs₁' with rfl; rcases Option.some.inj hs₂' with rfl
            simpa only [DistState.SameLocal, hvs1, hvs2] using hl
          | some pair =>
            simp only [hret, guard, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at hs₁' hs₂'
            rcases hs₁' with ⟨_, _, v1, hv1, rfl⟩
            rcases hs₂' with ⟨_, _, v2, hv2, rfl⟩
            rw [hv1] at hv2; cases Option.some.inj hv2
            simp only [DistState.SameLocal, hvs1, hvs2]
            unfold DistState.SameLocal at hl
            have hr : (σ₁.view args.agent).regs = (σ₂.view args.agent).regs := by simpa using congrArg BlockState.regs hl
            have hp : (σ₁.view args.agent).pids = (σ₂.view args.agent).pids := by simpa using congrArg BlockState.pids hl
            have hu : (σ₁.view args.agent).undef = (σ₂.view args.agent).undef := by simpa using congrArg BlockState.undef hl
            have hn : (σ₁.view args.agent).numPids = (σ₂.view args.agent).numPids := by simpa using congrArg BlockState.numPids hl
            cases h1 : σ₁.view args.agent; cases h2 : σ₂.view args.agent
            rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
            cases hr; cases hp; cases hu; cases hn; rfl
        · cases hs₁'
      have hed_agrees : DistState.AgreesOn ((Segment.ofStmts args.agent cut₁.evaluated.code).reads (σ₁.setView args.agent s₁'))
          (σ₁.setView args.agent s₁') (σ₂.setView args.agent s₂') := by
        intro p hp
        rw [cell_setView_of_same_mem ha σ₁ (cursor_enter_preserves hs₁').1 p,
            cell_setView_of_same_mem ha σ₂ (cursor_enter_preserves hs₂').1 p]
        apply hag
        simpa [Segment.ofStmts, hvs1, Q] using hp
      have hseg := Segment.ofStmts_footprintSound_of_cta ha cut₁.evaluated.code
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine _ _ hed_agrees hed_sameLocal
      refine ⟨?_, ?_, ?_⟩
      · simp only [agentProgramLocal, hpc₁, hpc₂, hed₁, hed₂, hcode]; exact hr
      · simp only [agentProgramLocal, hpc₁, hpc₂, hed₁, hed₂, hcode]; exact hw
      · intro σ₁' hrun₁
        simp only [agentProgramLocal, hpc₁, hed₁, bind, Option.bind_some] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        refine ⟨σ₂', ?_, ?_, hlocW⟩
        · simp only [agentProgramLocal, hpc₂, hed₂, hcode, bind, Option.bind_some]; exact hrun₂
        · simp only [agentProgramLocal, hpc₁, hed₁]; exact hagW
    · have hg2 : ¬ G (σ₂.view args.agent) := fun h => hg1 ((hG σ₁ σ₂ hl).mpr h)
      refine ⟨by simp [hg1, hg2], by simp [hg1, hg2], fun _ h => by simp [hg1] at h⟩

end
end VeriTile.Bench.Dist.GuardedFootprint
