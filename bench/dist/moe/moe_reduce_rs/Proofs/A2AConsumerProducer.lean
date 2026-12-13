-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327
-- Licence: MIT
-- Changes: run the repaired elected producer branches of both ranks behind a model GEMM-store segment, as guarded stage programs
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerLaunch

/-! Step 2 of the source-level D4 consumer obligations (#187), part 1: the producers.

- `gemmStore` is the model GEMM-store segment: the elected thread of producer CTA
  `j + 1` copies its tile, rows `2j` and `2j + 1` of `gemm_out`, into the consumer's
  `input` rows. It is a model, not source.
- After it the thread runs the compiled repaired elected branch
  (`A2AConsumer.producer keep`, `CounterRepair.ordinary` / `persistent`) on
  `prodArgs r j`, the per-rank copy of `producerArgs`.
- The stage after the counter RMW depends on the value read (`prodCont`): 0 and 1
  select the two branches, any other value stops the agent.
- `localStages_good`: a guarded stage program over `agentProgramLocal` whose stages
  prepare, enter and emit a fixed group under memory-free guards is `Good`
  (`NextLocal`, `FootprintSound`, fixed groups). This also covers a cursor that
  carries the RMW's returned register, which `Stages.Exact` does not.
  `prodStages_good` instantiates it for every producer. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

/-! ### `Good` stage programs -/

section good
variable {S : Type}

/-- What `SoundLaunch` needs of one agent's stage program: the next step under
the guard is the fixed group `grp s`, `NextLocal`, and `FootprintSound`. -/
structure Stages.Good (P : Stages S) (grp : S → Option (Emission × List Emission)) : Prop where
  next : ∀ s σ, P.guard s (σ.view P.agent) → P.program.next s σ = fixedNext (P.cont s) (grp s)
  nextLocal : P.program.NextLocal
  footprints : ∀ s, (P.program.segment s).FootprintSound

theorem Stages.Exact.good {P : Stages S} {code : S → List Stmt} {grp : S → Option (Emission × List Emission)}
    (hE : P.Exact code grp) {c : Cta} (ha : P.agent.cta? = some c) : P.Good grp where
  next _ _ g := (hE.of_guard g).2.2.2
  nextLocal := hE.nextLocal
  footprints := hE.footprintSound ha

theorem Stages.Good.next_emit {P : Stages S} {grp : S → Option (Emission × List Emission)} (hG : P.Good grp)
    {s : S} {σ : DistState} {h : Emission} {t : List Emission} {k : List (Option MemCell) → S}
    (hn : P.program.next s σ = .emitGroup h t k) : grp s = some (h, t) ∧ k = P.cont s := by
  by_cases g : P.guard s (σ.view P.agent)
  · rw [hG.next s σ g] at hn
    cases hg : grp s with
    | none => rw [hg] at hn; cases hn
    | some ht =>
      obtain ⟨h', t'⟩ := ht
      rw [hg] at hn
      simp only [fixedNext, Next.emitGroup.injEq] at hn
      obtain ⟨rfl, rfl, rfl⟩ := hn
      exact ⟨rfl, rfl⟩
  · rw [(Stages.Exact.not_guard g).2.2.2] at hn; cases hn

end good

end VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private write from VeriTile.Dist.State
noncomputable section
set_option maxRecDepth 30000


/-! ### Guarded `agentProgramLocal` segments with a returned register
(the helpers are those of `T07/Proofs/AllSchedules.lean`) -/

private theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₂ σ₁ := by
  have hr := (congrArg BlockState.regs hl).symm
  have hp := (congrArg BlockState.pids hl).symm
  have hu := (congrArg BlockState.undef hl).symm
  have hn := (congrArg BlockState.numPids hl).symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a; cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn; dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem blockAgree_of_agreesOn {a : Agent} {c : Cta} (ha : a.cta? = some c)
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

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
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

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem setView_setView (σ : DistState) (a : Agent) (b₁ b₂ : BlockState) :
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

private theorem cell_setView_of_same_mem {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) {s' : BlockState} (hmem : s'.mem = (σ.view a).mem) (p : Addr) :
    (σ.setView a s').cell p = σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha s' p hv, hmem, DistState.view_eq_subView,
      DistState.subView_mem_visible σ ha p hv]
  · exact DistState.cell_setSubView_of_not_visible σ a s' p hv

private theorem cursor_enter_preserves {pc : Cursor} {s s' : BlockState} (h : pc.enter s = some s') :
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

private theorem view_setView_of_enter {a : Agent} {c : Cta} (ha : a.cta? = some c)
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



section good2
variable {S : Type}

/-- The emissions of a prepared cut, without its continuation. -/
def headsOf (a : Agent) (x : Option CutResult) : Option (Emission × List Emission) :=
  (x.bind (·.next)).map (fun gk => (gk.1.head.emission a, gk.1.tail.map (·.emission a)))

theorem next_red {args : LaunchArgs} (hcta : args.agent.cta?.isSome = Bool.true) (pc : Cursor) (σ : DistState) :
    nextHeads ((agentProgramLocal args).next pc σ) = headsOf args.agent (pc.prepare args (σ.view args.agent)) := by
  have : (agentProgramLocal args).next pc σ =
      match (pc.prepare args (σ.view args.agent)).bind (·.next) with
      | none => .finish
      | some (g, rest) => .emitGroup (g.head.emission args.agent) (g.tail.map (·.emission args.agent)) (rest.resume g) := by
    rcases args with ⟨agent⟩
    cases agent with
    | rank _ => cases hcta
    | cta _ => rfl
    | group _ _ => rfl
    | thread _ _ _ => rfl
  rw [this, headsOf]
  cases (pc.prepare args (σ.view args.agent)).bind (·.next) with
  | none => rfl
  | some x => obtain ⟨g, rest⟩ := x; rfl

theorem enterDist_of_enter {args : LaunchArgs} {pc : Cursor} {σ : DistState} {s' : BlockState}
    (h : pc.enter (σ.view args.agent) = some s') : enterDist args pc σ = some (σ.setView args.agent s') := by
  unfold enterDist
  cases hret : pc.returned with
  | none =>
    have hs : s' = σ.view args.agent := by
      unfold Cursor.enter at h
      cases hinv : pc.invalid <;> simp only [hinv] at h
      · simp only [hret] at h; cases h; rfl
      · cases h
    simp [hs, DistState.setView_view]
  | some _ => simp [h]

/-- A guarded stage program over `agentProgramLocal args`. -/
def localStages (args : LaunchArgs) (cursorOf : S → Cursor) (guard : S → BlockState → Prop)
    (cont : S → List (Option MemCell) → S) : Stages S :=
  { agent := args.agent, base := agentProgramLocal args, cursorOf, guard, cont }

open Classical in
/-- A guarded stage program over `agentProgramLocal` whose stages prepare, enter and
emit a fixed group under memory-free guards is `Good`. -/
theorem localStages_good {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c)
    (hbr : ∀ Q, args.ByteRangeRespects Q) {cursorOf : S → Cursor} {guard : S → BlockState → Prop}
    {cont : S → List (Option MemCell) → S} {grp : S → Option (Emission × List Emission)}
    (hmem : ∀ s, MemFree (guard s))
    (hprep : ∀ s b, guard s b → ((cursorOf s).prepare args b).isSome = Bool.true)
    (hent : ∀ s b, guard s b → ((cursorOf s).enter b).isSome = Bool.true)
    (hheads : ∀ s b, guard s b → headsOf args.agent ((cursorOf s).prepare args b) = grp s) :
    (localStages args cursorOf guard cont).Good grp := by
  have hcta : args.agent.cta?.isSome = Bool.true := by rw [ha]; rfl
  have hnext : ∀ s σ, guard s (σ.view args.agent) →
      (localStages args cursorOf guard cont).program.next s σ = fixedNext (cont s) (grp s) := by
    intro s σ g
    show (if guard s (σ.view args.agent) then mapNext (cont s) ((agentProgramLocal args).next (cursorOf s) σ)
      else .finish) = _
    rw [if_pos g, mapNext_eq, next_red hcta, hheads s _ g]
  refine ⟨hnext, ?_, fun s => ?_⟩
  · intro s σ τ _ hloc
    change DistState.SameLocal args.agent σ τ at hloc
    by_cases g : guard s (σ.view args.agent)
    · rw [hnext s σ g, hnext s τ ((hmem s).sameLocal hloc g)]
    · have g' : ¬ guard s (τ.view args.agent) := fun g' => g ((hmem s).sameLocal (sameLocal_symm hloc) g')
      rw [(Stages.Exact.not_guard (P := localStages args cursorOf guard cont) g).2.2.2,
        (Stages.Exact.not_guard (P := localStages args cursorOf guard cont) g').2.2.2]
  · exact guarded_agentProgramLocal_footprintSound (G := guard s) (pc := cursorOf s) ha hbr
      (fun σ₁ σ₂ hl => ⟨(hmem s).sameLocal hl, (hmem s).sameLocal (sameLocal_symm hl)⟩)
      (fun σ g => Option.isSome_iff_exists.mp (hprep s _ g))
      (fun σ g => by
        obtain ⟨s', hs'⟩ := Option.isSome_iff_exists.mp (hent s _ g)
        exact ⟨s', hs', enterDist_of_enter hs'⟩)

end good2

/-! ### The producers -/

def gemmStoreSig : CallSignature where
  pointers := [("gemm_ptr", .fp16), ("input_ptr", .fp16)]
  scalars := [("tile", .integer)]

/-- Model GEMM-store segment (not source): the producer's tile, rows `2 * tile` and
`2 * tile + 1` of `gemm_out`, is stored into the same rows of the consumer's `input`. -/
def gemmKernel (gemm_ptr input_ptr : RegionName) : ComputeKernel :=
  with_triton_signature gemmStoreSig in triton {
  row = tile * 2
  tl.store(input_ptr + row, tl.load(gemm_ptr + row))
  tl.store(input_ptr + row + 1, tl.load(gemm_ptr + row + 1))
}

def gemmStore (gemm_ptr input_ptr : RegionName) : Body :=
  Body.ofKernel (((gemmKernel gemm_ptr input_ptr).toAlgorithm?).toOption.getD ⟨[], [], []⟩)

/-- The elected thread of producer CTA `j + 1` on rank `r`. -/
def prodAgent (r j : Nat) : Agent := .thread ⟨r, [j + 1]⟩ 0 0

/-- `producerArgs` of `A2AConsumer` for every rank and producer CTA. -/
def prodArgs (r j : Nat) : LaunchArgs where
  agent := prodAgent r j
  numRanks := 2
  symmetric := fun _ => Bool.false
  signalRegion := fun p => if p.region = "counter" ∨ p.region = "ready" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Group 0 with two tiles; producer `j` has tile `j`. The pinned geometry is
`num_block_m = 2`, `tiles_n_this_group = 1` (pin 197–204); the registers here are
1 and 2, which is the same for the elected branch, as it reads only the product
`num_block_m * tiles_n_this_group = 2` (pin 244). -/
def prodRegs (j : Nat) : BlockState :=
  let s : BlockState := default
  let s := s.setReg "group_id" .int [] (Tile.scalar 0)
  let s := s.setReg "num_block_m" .int [] (Tile.scalar 1)
  let s := s.setReg "tiles_n_this_group" .int [] (Tile.scalar 2)
  let s := s.setReg "tile" .int [] (Tile.scalar (j : Int))
  { s with pids := DistState.programIds [j + 1] }

/-- The model GEMM store, then the compiled elected branch. -/
def prodStart (keep : Bool) : Cursor :=
  { work := [.code (gemmStore "gemm_out" "input").nodes, .code (producer keep).nodes] }

/-- The value the counter RMW reads: 1 for the last CTA of the group, 0 otherwise. -/
def lastVal (last : Bool) : MemCell := .of .nat (if last then 1 else 0)

/-- Producer stages: before the GEMM store, after the counter RMW (`last` read 1),
after the ready store, and stopped. -/
inductive PPC
  | start
  | rmw (last : Bool)
  | ready
  | stuck

def resumeAt (x : Option CutResult) (vs : List (Option MemCell)) : Cursor :=
  match x.bind (·.next) with
  | some (g, rest) => rest.resume g vs
  | none => { work := [] }

def stateOf (x : Option CutResult) : BlockState := (x.map (·.evaluated.state)).getD default

/-- The registers after the GEMM store and the RMW cut, when the store ran on memory
`m₀`: the GEMM store's loads stay in registers, so these depend on `m₀`. -/
def st0 (keep : Bool) (r j : Nat) (m₀ : RegionName → Nat → MemCell) : BlockState :=
  stateOf ((prodStart keep).prepare (prodArgs r j) { prodRegs j with mem := m₀ })

def rmwCursor (keep : Bool) (r j : Nat) (last : Bool) : Cursor :=
  resumeAt ((prodStart keep).prepare (prodArgs r j) (prodRegs j)) [some (lastVal last)]

def st1 (keep : Bool) (r j : Nat) (m₀ : RegionName → Nat → MemCell) : BlockState :=
  stateOf ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) (st0 keep r j m₀))

def prodCursor (keep : Bool) (r j : Nat) : PPC → Cursor
  | .start => prodStart keep
  | .rmw last => rmwCursor keep r j last
  | .ready => resumeAt ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) (st0 keep r j (default : BlockState).mem)) [none]
  | .stuck => { work := [] }

def prodGuard (keep : Bool) (r j : Nat) : PPC → BlockState → Prop
  | .start, b => b = { prodRegs j with mem := b.mem }
  | .rmw _, b => ∃ m₀, b = { st0 keep r j m₀ with mem := b.mem }
  | .ready, b => ∃ m₀, b = { st1 keep r j m₀ with mem := b.mem }
  | .stuck, _ => False

open Classical in
def prodCont : PPC → List (Option MemCell) → PPC
  | .start, vs =>
    if vs = [some (lastVal Bool.false)] then .rmw Bool.false
    else if vs = [some (lastVal Bool.true)] then .rmw Bool.true else .stuck
  | .rmw _, _ => .ready
  | _, _ => .stuck

def stageAt : Fin 4 → PPC
  | 0 => .start
  | 1 => .rmw Bool.false
  | 2 => .rmw Bool.true
  | 3 => .ready

/-- The view each stage runs on, at memory `m`, after a GEMM store on memory `m₀`. -/
def prodView (keep : Bool) (r j : Nat) (m₀ m : RegionName → Nat → MemCell) : PPC → BlockState
  | .start => { prodRegs j with mem := m }
  | .rmw _ => { st0 keep r j m₀ with mem := m }
  | .ready => { st1 keep r j m₀ with mem := m }
  | .stuck => default

def prodGroup (keep : Bool) (r j : Nat) (s : PPC) : Option (Emission × List Emission) :=
  headsOf (prodAgent r j) ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j (default : BlockState).mem (default : BlockState).mem s))

theorem prodGuard_memFree (keep : Bool) (r j : Nat) (s : PPC) : MemFree (prodGuard keep r j s) := by
  intro b m g
  cases s
  · exact with_mem_of_eq (F := prodRegs j) m g
  · obtain ⟨m₀, g⟩ := g; exact ⟨m₀, with_mem_of_eq m g⟩
  · obtain ⟨m₀, g⟩ := g; exact ⟨m₀, with_mem_of_eq m g⟩
  · exact g


open Lean Meta Elab Tactic in
/-- `rfl` checked by the kernel alone, as `decide +kernel` does: the goal, with its free
variables reverted, becomes an auxiliary lemma proved by `Eq.refl`. The elaborator's
`whnf` blows up on the nested producer cuts; the kernel's does not. -/
elab "kernel_rfl" : tactic => liftMetaFinishingTactic fun g => do
  let g ← g.cleanup
  let (xs, g') ← g.revert (clearAuxDeclsInsteadOfRevert := Bool.true) (← g.getDecl).lctx.getFVarIds
  g'.withContext do
    let ty ← instantiateMVars (← g'.getType)
    let pf ← forallTelescope ty fun ys body => do
      let some (_, lhs, _) := body.eq? | throwError "kernel_rfl: the goal is not an equality"
      mkLambdaFVars ys (← mkEqRefl lhs)
    let lvls := (collectLevelParams {} ty).params.toList
    let c ← withOptions (Elab.async.set · Bool.false) <| mkAuxLemma lvls ty pf
    g'.assign (mkConst c (lvls.map mkLevelParam))
  let _ := xs

/-- The facts of one producer stage on memory `m`, after a GEMM store on memory `m₀`. -/
@[irreducible] def StageFacts (keep : Bool) (r j : Fin 2) (s : PPC) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j m₀ m s)).isSome = Bool.true ∧
    ((prodCursor keep r j s).enter (prodView keep r j m₀ m s)).isSome = Bool.true ∧
    headsOf (prodAgent r j) ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j m₀ m s)) =
      prodGroup keep r j s

theorem stage_false_0_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

/-- Every producer stage prepares, enters and emits its fixed group on any memory. -/
theorem prod_stage (keep : Bool) (r j : Fin 2) (s : Fin 4) (m₀ m : RegionName → Nat → MemCell) :
    StageFacts keep r j (stageAt s) m₀ m := by
  cases keep <;> fin_cases r <;> fin_cases j <;> fin_cases s
  exacts [stage_false_0_0_start m₀ m, stage_false_0_0_rmw0 m₀ m, stage_false_0_0_rmw1 m₀ m, stage_false_0_0_ready m₀ m, stage_false_0_1_start m₀ m, stage_false_0_1_rmw0 m₀ m, stage_false_0_1_rmw1 m₀ m, stage_false_0_1_ready m₀ m, stage_false_1_0_start m₀ m, stage_false_1_0_rmw0 m₀ m, stage_false_1_0_rmw1 m₀ m, stage_false_1_0_ready m₀ m, stage_false_1_1_start m₀ m, stage_false_1_1_rmw0 m₀ m, stage_false_1_1_rmw1 m₀ m, stage_false_1_1_ready m₀ m, stage_true_0_0_start m₀ m, stage_true_0_0_rmw0 m₀ m, stage_true_0_0_rmw1 m₀ m, stage_true_0_0_ready m₀ m, stage_true_0_1_start m₀ m, stage_true_0_1_rmw0 m₀ m, stage_true_0_1_rmw1 m₀ m, stage_true_0_1_ready m₀ m, stage_true_1_0_start m₀ m, stage_true_1_0_rmw0 m₀ m, stage_true_1_0_rmw1 m₀ m, stage_true_1_0_ready m₀ m, stage_true_1_1_start m₀ m, stage_true_1_1_rmw0 m₀ m, stage_true_1_1_rmw1 m₀ m, stage_true_1_1_ready m₀ m]

/-- The producers' groups: the counter RMW, then (last CTA only) the ready store. -/
theorem prod_groups (keep : Bool) (r j : Fin 2) :
    (prodGroup keep r j .start).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (prodAgent r j, .access .update ⟨.global r, "counter", 0⟩ (.atomic .gpu .acqRel), []) ∧
    (prodGroup keep r j (.rmw Bool.true)).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (prodAgent r j, .access .store ⟨.global r, "ready", 0⟩
        (.atomic (if keep then .sys else .gpu) .release), []) ∧
    prodGroup keep r j (.rmw Bool.false) = none ∧ prodGroup keep r j .ready = none ∧
    prodGroup keep r j .stuck = none := by
  cases keep <;> fin_cases r <;> fin_cases j <;> exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem prodArgs_byteRange (r j : Nat) (Q : Set BlockCell) : (prodArgs r j).ByteRangeRespects Q := by
  intro s t _ p off n; rfl

def prodStages (keep : Bool) (r j : Nat) : Stages PPC :=
  localStages (prodArgs r j) (prodCursor keep r j) (prodGuard keep r j) prodCont

theorem prod_view_of_guard {keep : Bool} {r j : Fin 2} {s : PPC} {b : BlockState}
    (g : prodGuard keep r j s b) : ∃ (i : Fin 4) (m₀ : RegionName → Nat → MemCell),
      s = stageAt i ∧ b = prodView keep r j m₀ b.mem s := by
  cases s with
  | start => exact ⟨0, b.mem, rfl, g⟩
  | rmw last => obtain ⟨m₀, g⟩ := g; cases last; exacts [⟨1, m₀, rfl, g⟩, ⟨2, m₀, rfl, g⟩]
  | ready => obtain ⟨m₀, g⟩ := g; exact ⟨3, m₀, rfl, g⟩
  | stuck => exact g.elim

/-- Under its guard, every producer stage prepares, enters and emits `prodGroup`. -/
theorem prod_facts (keep : Bool) (r j : Fin 2) (s : PPC) (b : BlockState) (g : prodGuard keep r j s b) :
    ((prodCursor keep r j s).prepare (prodArgs r j) b).isSome = Bool.true ∧
      ((prodCursor keep r j s).enter b).isSome = Bool.true ∧
      headsOf (prodAgent r j) ((prodCursor keep r j s).prepare (prodArgs r j) b) = prodGroup keep r j s := by
  obtain ⟨i, m₀, rfl, hb⟩ := prod_view_of_guard g
  rw [hb]
  have h := prod_stage keep r j i m₀ b.mem
  unfold StageFacts at h
  exact h

theorem prodStages_good (keep : Bool) (r j : Fin 2) :
    (prodStages keep r j).Good (prodGroup keep r j) :=
  localStages_good (c := ⟨r, [j + 1]⟩) rfl (prodArgs_byteRange r j) (prodGuard_memFree keep r j)
    (fun s b g => (prod_facts keep r j s b g).1) (fun s b g => (prod_facts keep r j s b g).2.1)
    (fun s b g => (prod_facts keep r j s b g).2.2)


/-! ### The compiled continuations -/

theorem lastVal_ne : lastVal Bool.true ≠ lastVal Bool.false := by
  intro h
  cases h

/-- The producer's cursors and registers: the RMW group resumes to `rmwCursor` when it
reads 0 or 1; after the ready store the registers are `st1` and the cursor is the
`.ready` cursor. -/
@[irreducible] def ProdFacts (keep : Bool) (r j : Nat) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  resumeAt ((prodStart keep).prepare (prodArgs r j) { prodRegs j with mem := m }) [some (lastVal Bool.false)] =
      rmwCursor keep r j Bool.false ∧
    resumeAt ((prodStart keep).prepare (prodArgs r j) { prodRegs j with mem := m }) [some (lastVal Bool.true)] =
      rmwCursor keep r j Bool.true ∧
    stateOf ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m }) =
      { st1 keep r j m₀ with
        mem := (stateOf ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m })).mem } ∧
    ∀ vs, resumeAt ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m }) vs =
      prodCursor keep r j .ready

theorem prodFacts_false_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 0 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_false_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 0 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_false_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 1 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_false_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 1 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 0 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 0 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 1 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 1 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_all (keep : Bool) (r j : Fin 2) (m₀ m : RegionName → Nat → MemCell) : ProdFacts keep r j m₀ m := by
  cases keep <;> fin_cases r <;> fin_cases j
  exacts [prodFacts_false_0_0 m₀ m, prodFacts_false_0_1 m₀ m, prodFacts_false_1_0 m₀ m, prodFacts_false_1_1 m₀ m, prodFacts_true_0_0 m₀ m, prodFacts_true_0_1 m₀ m, prodFacts_true_1_0 m₀ m, prodFacts_true_1_1 m₀ m]


/-- The producer's compiled group resumes to the cursor of the stage `prodCont` picks,
for every read result that does not stop it. -/
theorem prod_resume (keep : Bool) (r j : Fin 2) (s : PPC) {σ : DistState}
    (g : prodGuard keep r j s (σ.view (prodAgent r j))) {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → Cursor}
    (hn : (agentProgramLocal (prodArgs r j)).next (prodCursor keep r j s) σ = .emitGroup h t k)
    (vs : List (Option MemCell)) (hs : prodCont s vs ≠ .stuck) :
    k vs = prodCursor keep r j (prodCont s vs) := by
  have hk : ∀ vs, k vs = resumeAt ((prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j))) vs := by
    have : (agentProgramLocal (prodArgs r j)).next (prodCursor keep r j s) σ =
        match ((prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j))).bind (·.next) with
        | none => .finish
        | some (g, rest) => .emitGroup (g.head.emission (prodAgent r j)) (g.tail.map (·.emission (prodAgent r j)))
            (rest.resume g) := rfl
    rw [this] at hn
    unfold resumeAt
    split at hn
    · cases hn
    · rename_i gr rest heq
      simp only [Next.emitGroup.injEq] at hn
      obtain ⟨-, -, rfl⟩ := hn
      intro vs; rw [heq]
  have hsome : (prodGroup keep r j s).isSome := by
    have hn' := next_red (args := prodArgs r j) rfl (prodCursor keep r j s) σ
    rw [hn] at hn'
    have e : (prodArgs (r : Nat) j).agent = prodAgent r j := rfl
    rw [e] at hn'
    rw [← (prod_facts keep r j s _ g).2.2, ← hn']; rfl
  have G := prod_groups keep r j
  rw [hk]
  generalize σ.view (prodAgent r j) = b at g
  cases s with
  | start =>
    change b = _ at g
    rw [g]
    have F := prodFacts_all keep r j b.mem b.mem
    unfold ProdFacts at F
    by_cases h0 : vs = [some (lastVal Bool.false)]
    · subst h0; simpa [prodCont] using F.1
    by_cases h1 : vs = [some (lastVal Bool.true)]
    · subst h1; simpa [prodCont, lastVal_ne] using F.2.1
    exact (hs (by simp [prodCont, h0, h1])).elim
  | rmw last =>
    obtain ⟨m₀, g⟩ := g
    rw [g]
    cases last
    · simp [G.2.2.1] at hsome
    · have F := prodFacts_all keep r j m₀ b.mem
      unfold ProdFacts at F
      exact F.2.2.2 vs
  | ready => exact (hs rfl).elim
  | stuck => exact g.elim

#axiomsClean localStages_good
#axiomsClean prod_stage
#axiomsClean prod_groups
#axiomsClean prod_facts
#axiomsClean prodStages_good
#axiomsClean prod_resume
#print_trust_assumptions prodStages_good
#print_trust_assumptions prod_resume

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
