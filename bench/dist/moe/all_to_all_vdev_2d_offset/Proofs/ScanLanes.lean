import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.WaitMonotone
import VeriTile.Triton.Concurrency.Atomic
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1468), part 4e: genuine `Dist.Launch` of the compiled V1 flat scan lanes

Builds a genuine `Dist.Launch` (`scanLanesLaunch`) of `threadCount = numWarps * 32` lanes
(`0 < numWarps ≤ 32`, agents `.thread cfg.cta 0 t`, `LaunchArgs.warpPremise := some oracle`,
`LaunchArgs.threadCount := numWarps * 32`, `WarpGeometry (numWarps * 32)`) whose lane programs
delegate directly to `TritonDist.agentProgramLocal` on the **exact compiled scan `List Node`**
extracted from `Kernels.all_to_all_v_2d_kernel` (`ScanExtract.v1CompiledScanNodes` =
`cfg.compiledNodes`, for all 15 `SourceDType`s via `ScanConfig.ofV1_compiledNodes_eq`).

Proves:
- `scan_soundLaunch`: `SoundLaunch` (including `RosterDiscipline` on `.phase cfg.cta 0` for
  arbitrary initial states!)
- `scan_drf`: `DRF`
- `scan_noFault` & `scan_safe`: `¬ Fault` and `Safe`
- `scan_canCompleteFromEveryPrefix` & `scan_completes`: `CanCompleteFromEveryPrefix` and `Completes`
- `scan_implementsAll`: `ImplementsAll` — on every completed run of the compiled V1 scan lanes,
  `final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan x j)` and `FitsI32` for every
  `j < cfg.nsplits`
- `scan_barrier_roundEdge`: explicit `RoundEdge` and `HB` across `__syncthreads()`
- `v1_executed_scan_allToAllV`: composes the executed compiled scan directly into signed S7
  `AllToAllV` under `_a16 : Assumption.cuda_warp_shuffle_premise` and `Route.exclScan < 2^31`,
  for all 15 `SourceDType`s

(The concrete multi-warp/multi-iteration witness `instance_twoWarp_twoIter` and the compiled-body
must-fail negative controls `wrong_oracle_breaks_compiled_scan` and `missing_barrier_breaks_scan`
are proved in `ScanWitnesses.lean`.) -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv Trace evalOp
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
open VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExec
open VeriTile.Bench.AllToAllVdev2DOffset.ScanIter
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open scoped BigOperators

open private
  prepareLocal enterDist
  from VeriTile.Staging.Dist.TritonDistProgram

open private
  visitWork visitNodes visitNode visitSite visitIterations
  lowerSite lowerExtra lowerWarpPremise threadCoord reordered
  singleton writeCode scalarResult intOrNatResult projectAccess seedInactive
  Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments

open private evalOp from VeriTile.Dist.Frontend.TritonDist.LanguageExtra
open private DistState.write from VeriTile.Dist.State

private theorem thread_ne_of_ne {c : Cta} {g t₁ t₂ : Nat} (h : t₁ ≠ t₂) :
    Agent.thread c g t₁ ≠ Agent.thread c g t₂ := fun heq => h (by cases heq; rfl)

private theorem mem_of_mapM_eq_some {α β : Type} {f : α → Option β} {xs : List α} {ys : List β}
    (h : xs.mapM f = some ys) {y : β} (hy : y ∈ ys) : ∃ x ∈ xs, f x = some y := by
  induction xs generalizing ys with
  | nil => simp at h; subst h; cases hy
  | cons a tl ih =>
    rw [List.mapM_cons] at h
    obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨bs, hbs, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    rcases List.mem_cons.mp hy with rfl | hy'
    · exact ⟨a, List.mem_cons_self, hb⟩
    · obtain ⟨x, hx, hfx⟩ := ih hbs hy'
      exact ⟨x, List.mem_cons_of_mem a hx, hfx⟩

private theorem opt_bind_some {α β : Type} (a : α) (f : α → Option β) : (some a >>= f) = f a := rfl
private theorem opt_bind_some' {α β : Type} (a : α) (f : α → Option β) : Option.bind (some a) f = f a := rfl
private theorem opt_pure_bind {α β : Type} (a : α) (f : α → Option β) : (pure a >>= f) = f a := rfl

private theorem distState_ext {σ₁ σ₂ : DistState}
    (h1 : σ₁.numRanks = σ₂.numRanks) (h2 : ∀ p, σ₁.cell p = σ₂.cell p)
    (h3 : ∀ a, σ₁.context a = σ₂.context a) : σ₁ = σ₂ := by
  cases σ₁; cases σ₂; simp only [DistState.mk.injEq]
  exact ⟨h1, funext h2, funext h3⟩

private theorem numRanks_setSubView (σ : DistState) (a : Agent) (b : BlockState) :
    (σ.setSubView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

/-! ## General `agentProgramLocal` soundness for `worksNoMem` cursors (supports `ld` results!) -/

private theorem blockAgree_empty_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : BlockAgree ∅ (σ₁.view a) (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  rw [h1, h2] at hl'
  cases hl'
  exact ⟨fun _ _ h => False.elim h, rfl, rfl, rfl, rfl⟩

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := (congrArg BlockState.regs hl').symm
  have hp := (congrArg BlockState.pids hl').symm
  have hu := (congrArg BlockState.undef hl').symm
  have hn := (congrArg BlockState.numPids hl').symm
  unfold DistState.SameLocal
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn
  rfl

private theorem sameLocal_of_blockAgree_empty {a : Agent} {σ₁ σ₂ : DistState}
    (hb : BlockAgree ∅ (σ₁.view a) (σ₂.view a)) : DistState.SameLocal a σ₁ σ₂ := by
  unfold DistState.SameLocal
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  obtain ⟨_, hr, hp, hu, hn⟩ := hb
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn
  rfl

private theorem cursor_enter_mem {pc : Cursor} {s entered : BlockState}
    (h : pc.enter s = some entered) :
    entered.mem = s.mem ∧ entered.pids = s.pids ∧
    entered.undef = s.undef ∧ entered.numPids = s.numPids := by
  unfold Cursor.enter at h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases hret : pc.returned with
  | none => simp [hret] at h; subst h; exact ⟨rfl, rfl, rfl, rfl⟩
  | some pair =>
    obtain ⟨reg, lanes⟩ := pair
    simp only [hret] at h
    obtain ⟨vals, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨rfl, rfl, rfl, rfl⟩

private theorem cursor_enter_of_blockAgree {pc : Cursor} {s₁ s₂ e₁ : BlockState}
    (h : pc.enter s₁ = some e₁) (hb : BlockAgree ∅ s₁ s₂) :
    ∃ e₂, pc.enter s₂ = some e₂ ∧ BlockAgree ∅ e₁ e₂ := by
  unfold Cursor.enter at h ⊢
  obtain ⟨_, hinv, h⟩ := Option.bind_eq_some_iff.mp h
  simp only [hinv, opt_bind_some, opt_bind_some']
  cases hret : pc.returned with
  | none =>
    simp only [hret] at h ⊢; cases h; exact ⟨s₂, rfl, hb⟩
  | some pair =>
    obtain ⟨reg, lanes⟩ := pair
    simp only [hret] at h ⊢
    obtain ⟨vals, hv, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    simp only [hv, opt_bind_some, opt_bind_some']
    exact ⟨_, rfl, BlockAgree.setReg hb _ _ _ _⟩

private theorem setView_cell_of_mem_eq {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (b : BlockState) (hmem : b.mem = (σ.view a).mem) (p : Addr) :
    (σ.setView a b).cell p = σ.cell p := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible _ ha _ _ hv, hmem]
    have h1 := DistState.subView_mem_visible σ ha p hv
    simpa [DistState.view_eq_subView] using h1
  · exact DistState.cell_setSubView_of_not_visible _ _ _ _ hv

private theorem enterDist_of_enter {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c)
    {pc : Cursor} {σ : DistState} {entered : BlockState}
    (hent : pc.enter (σ.view args.agent) = some entered) :
    ∃ start : DistState, enterDist args pc σ = some start ∧
      start.view args.agent = entered ∧
      (∀ p, start.cell p = σ.cell p) ∧
      (∀ b, b ≠ args.agent → DistState.SameLocal b σ start) ∧
      start.numRanks = σ.numRanks := by
  unfold enterDist
  cases hret : pc.returned with
  | none =>
    have heq : entered = σ.view args.agent := by
      unfold Cursor.enter at hent
      obtain ⟨_, _, hent⟩ := Option.bind_eq_some_iff.mp hent
      simp only [hret] at hent; cases hent; rfl
    refine ⟨σ, by simp [hret], heq.symm, fun _ => rfl, fun b _ => ?_, rfl⟩
    cases σ.view b; rfl
  | some pair =>
    simp only [hret, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, hent, opt_bind_some, opt_bind_some',
      pure, Option.pure_def]
    obtain ⟨hmem, hpids, hundef, hnumPids⟩ := cursor_enter_mem hent
    refine ⟨σ.setView args.agent entered, rfl, ?_, setView_cell_of_mem_eq ha σ entered hmem,
      fun b hne => DistState.sameLocal_setView_ne σ hne entered, ?_⟩
    · have hp : entered.pids = DistState.programIds c.pid := by
        rw [hpids]
        cases ha' : args.agent with
        | rank _ => simp [ha', Agent.cta?] at ha
        | cta c' => simp [ha', Agent.cta?] at ha; subst ha; rfl
        | group c' g => exact DistState.subView_pids σ (by simpa [ha'] using ha)
        | thread c' g t => exact DistState.subView_pids σ (by simpa [ha'] using ha)
      have hu : entered.undef = (σ.context args.agent).undef := by
        rw [hundef, DistState.view_eq_subView, DistState.subView, ha]; rfl
      have hg : entered.numPids = (σ.context args.agent).numPids := by
        rw [hnumPids, DistState.view_eq_subView, DistState.subView, ha]; rfl
      exact DistState.view_setView ha σ entered hp hu hg
    · rw [DistState.setView_eq_setSubView]; exact numRanks_setSubView σ args.agent entered

private theorem prepareLocal_congr_of_noMem {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState} {cut₁ : CutResult}
    (hbr : args.ByteRangeRespects ∅) (hnm : worksNoMem pc.work = Bool.true)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂)
    (h1 : prepareLocal args pc σ₁ = some cut₁) :
    ∃ cut₂, prepareLocal args pc σ₂ = some cut₂ ∧
      cut₂.next = cut₁.next ∧ cut₂.evaluated.code = cut₁.evaluated.code ∧
      BlockAgree ∅ cut₁.evaluated.state cut₂.evaluated.state := by
  unfold prepareLocal at h1 ⊢
  obtain ⟨_, hcta, hp1⟩ := Option.bind_eq_some_iff.mp h1
  have hent1 : ∃ entered, pc.enter (σ₁.view args.agent) = some entered := by
    unfold Cursor.prepare at hp1
    obtain ⟨_, _, hp1'⟩ := Option.bind_eq_some_iff.mp hp1
    obtain ⟨e, he, _⟩ := Option.bind_eq_some_iff.mp hp1'
    exact ⟨e, he⟩
  obtain ⟨entered, he1⟩ := hent1
  have hcodeNM := (prepare_noMem hnm hp1).1
  have hcov : (stmtsFoot cut₁.evaluated.code entered).1 ⊆ ∅ := by
    rw [stmtsFoot_empty_of_noMem _ hcodeNM entered]
  obtain ⟨cut₂, hp2, hnext, hcode, hag⟩ :=
    Cursor.prepare_frame hbr hp1 he1 (blockAgree_empty_of_sameLocal hlocal) hcov
  refine ⟨cut₂, ?_, hnext, hcode, hag⟩
  rw [hcta]; exact hp2

/-- `NextLocal` congruence for `agentProgramLocal` on ANY `worksNoMem` cursor (even after loads set
`pc.returned = some _`)! -/
theorem agentProgramLocal_next_congr_of_noMem {args : LaunchArgs} {pc : Cursor}
    {σ₁ σ₂ : DistState}
    (hbr : args.ByteRangeRespects ∅) (hnm : worksNoMem pc.work = Bool.true)
    (hlocal : DistState.SameLocal args.agent σ₁ σ₂) :
    (agentProgramLocal args).next pc σ₁ = (agentProgramLocal args).next pc σ₂ := by
  unfold agentProgramLocal
  dsimp only
  cases h1 : prepareLocal args pc σ₁ with
  | some cut₁ =>
    obtain ⟨cut₂, h2, hnext, _, _⟩ := prepareLocal_congr_of_noMem hbr hnm hlocal h1
    simp only [h2, opt_bind_some, opt_bind_some', hnext]
  | none =>
    cases h2 : prepareLocal args pc σ₂ with
    | none => rfl
    | some cut₂ =>
      obtain ⟨cut₁, h1', _, _, _⟩ := prepareLocal_congr_of_noMem hbr hnm (sameLocal_symm hlocal) h2
      rw [h1] at h1'; cases h1'

/-- `reads = ∅`, `writes = ∅`, and exact `run` characterization for `agentProgramLocal` on any
`worksNoMem` cursor! -/
theorem agentProgramLocal_segment_run_of_noMem {args : LaunchArgs} {c : Cta} {pc : Cursor}
    (ha : args.agent.cta? = some c) (hnm : worksNoMem pc.work = Bool.true) (σ : DistState) :
    ((agentProgramLocal args).segment pc).reads σ = ∅ ∧
    ((agentProgramLocal args).segment pc).writes σ = ∅ ∧
    (∀ cut : CutResult, prepareLocal args pc σ = some cut →
      ∃ σ', ((agentProgramLocal args).segment pc).run σ = some σ' ∧
        σ'.view args.agent = cut.evaluated.state ∧
        (∀ p, σ'.cell p = σ.cell p) ∧
        (∀ b, b ≠ args.agent → DistState.SameLocal b σ σ') ∧
        σ'.numRanks = σ.numRanks) ∧
    (prepareLocal args pc σ = none → ((agentProgramLocal args).segment pc).run σ = none) := by
  have hmem_pres : ∀ (ss : List Stmt) (s s' : BlockState),
      stmtsNoMem ss = Bool.true → stepStmts ss s = some s' → s'.mem = s.mem := by
    intro ss s s' hss hrun
    have hsim := (stmtsFoot_congr ss ∅ s s ⟨fun _ _ _ => rfl, rfl, rfl, rfl, rfl⟩
      (by rw [stmtsFoot_empty_of_noMem ss hss s])).2
    rw [hrun] at hsim
    cases hsim with
    | some hrel =>
      have hfoot := stmtsFoot_empty_of_noMem ss hss s
      funext r off
      exact hrel.2.2 (r, off) (by rw [hfoot]; exact Set.notMem_empty _)
  have hprep_ok : ∀ cut : CutResult, prepareLocal args pc σ = some cut →
      stmtsNoMem cut.evaluated.code = Bool.true ∧
      ∃ entered start,
        pc.enter (σ.view args.agent) = some entered ∧
        enterDist args pc σ = some start ∧
        start.view args.agent = entered ∧
        (∀ p, start.cell p = σ.cell p) ∧
        (∀ b, b ≠ args.agent → DistState.SameLocal b σ start) ∧
        start.numRanks = σ.numRanks ∧
        stepStmts cut.evaluated.code entered = some cut.evaluated.state := by
    intro cut hprep
    unfold prepareLocal at hprep
    obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hprep
    have hnmC := (prepare_noMem hnm hp).1
    have hent : ∃ entered, pc.enter (σ.view args.agent) = some entered := by
      unfold Cursor.prepare at hp
      obtain ⟨_, _, hp'⟩ := Option.bind_eq_some_iff.mp hp
      obtain ⟨e, he, _⟩ := Option.bind_eq_some_iff.mp hp'
      exact ⟨e, he⟩
    obtain ⟨entered, he⟩ := hent
    obtain ⟨start, hstart, hview, hcell, hloc, hnr⟩ := enterDist_of_enter ha he
    have hrun := Cursor.prepare_code_runs hp he
    exact ⟨hnmC, entered, start, he, hstart, hview, hcell, hloc, hnr, hrun⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold agentProgramLocal; dsimp only
    cases hp : prepareLocal args pc σ with
    | none => rfl
    | some cut =>
      obtain ⟨hnmC, entered, start, _, hstart, hview, _, _, _, _⟩ := hprep_ok cut hp
      simp only [hstart, Segment.ofStmts, hview, stmtsFoot_empty_of_noMem _ hnmC entered]
      ext p; simp
  · unfold agentProgramLocal; dsimp only
    cases hp : prepareLocal args pc σ with
    | none => rfl
    | some cut =>
      obtain ⟨hnmC, entered, start, _, hstart, hview, _, _, _, _⟩ := hprep_ok cut hp
      simp only [hstart, Segment.ofStmts, hview, stmtsFoot_empty_of_noMem _ hnmC entered]
      ext p; simp
  · intro cut hp
    obtain ⟨hnmC, entered, start, he, hstart, hview, hcell, hloc, hnr, hrun⟩ := hprep_ok cut hp
    have hmem2 := hmem_pres cut.evaluated.code entered cut.evaluated.state hnmC hrun
    refine ⟨start.setView args.agent cut.evaluated.state, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [agentProgramLocal, hp, opt_bind_some, opt_bind_some', hstart, Segment.ofStmts_run_view,
        hview, hrun, Option.map_some]
    · exact DistState.view_setView_after_stepStmts ha start cut.evaluated.code (by rw [hview]; exact hrun)
    · intro p
      rw [setView_cell_of_mem_eq ha start cut.evaluated.state (by rw [hview]; exact hmem2) p]
      exact hcell p
    · intro b hne
      have h1 := hloc b hne
      have h2 := DistState.sameLocal_setView_ne start hne cut.evaluated.state
      unfold DistState.SameLocal at h1 h2 ⊢
      have hv1 : (start.view b).regs = (σ.view b).regs := (congrArg BlockState.regs h1).symm
      have hv2 : (start.view b).pids = (σ.view b).pids := (congrArg BlockState.pids h1).symm
      have hv3 : (start.view b).undef = (σ.view b).undef := (congrArg BlockState.undef h1).symm
      have hv4 : (start.view b).numPids = (σ.view b).numPids := (congrArg BlockState.numPids h1).symm
      rw [← h2]
      cases hA : σ.view b; cases hB : start.view b
      rw [hA, hB] at hv1 hv2 hv3 hv4
      dsimp only at hv1 hv2 hv3 hv4
      cases hv1; cases hv2; cases hv3; cases hv4; rfl
    · rw [DistState.setView_eq_setSubView, numRanks_setSubView]; exact hnr
  · intro hnone
    simp [agentProgramLocal, hnone]

/-- `FootprintSound` for `agentProgramLocal` on ANY `worksNoMem` cursor (even after loads!). -/
theorem agentProgramLocal_segment_footprintSound_of_noMem {args : LaunchArgs} {c : Cta}
    {pc : Cursor} (ha : args.agent.cta? = some c)
    (hbr : args.ByteRangeRespects ∅) (hnm : worksNoMem pc.work = Bool.true) :
    ((agentProgramLocal args).segment pc).FootprintSound := by
  constructor
  · intro σ σ' hrun p _
    cases hp : prepareLocal args pc σ with
    | none =>
      rw [(agentProgramLocal_segment_run_of_noMem ha hnm σ).2.2.2 hp] at hrun; cases hrun
    | some cut =>
      obtain ⟨σ₁, hrun₁, _, hcell, _, _⟩ := (agentProgramLocal_segment_run_of_noMem ha hnm σ).2.2.1 cut hp
      rw [hrun₁] at hrun; cases hrun
      exact hcell p
  · intro σ σ' hrun
    cases hp : prepareLocal args pc σ with
    | none =>
      rw [(agentProgramLocal_segment_run_of_noMem ha hnm σ).2.2.2 hp] at hrun; cases hrun
    | some cut =>
      obtain ⟨σ₁, hrun₁, _, _, hloc, _⟩ := (agentProgramLocal_segment_run_of_noMem ha hnm σ).2.2.1 cut hp
      rw [hrun₁] at hrun; cases hrun
      refine ⟨?_, fun a hb _ => hloc a (fun heq => by
        have hself : a.within a := by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
        subst heq; exact hb hself)⟩
      unfold agentProgramLocal at hrun₁; dsimp only at hrun₁
      simp only [hp, opt_bind_some, opt_bind_some'] at hrun₁
      obtain ⟨start, hstart, hseg⟩ := Option.bind_eq_some_iff.mp hrun₁
      rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at hseg
      obtain ⟨b, _, rfl⟩ := hseg
      unfold enterDist at hstart
      cases hret : pc.returned with
      | none =>
        simp only [hret, Option.isNone_none, ↓reduceIte, pure, Option.pure_def, Option.some.injEq] at hstart
        subst hstart; exact ⟨b, rfl⟩
      | some _ =>
        simp only [hret, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, opt_pure_bind, opt_bind_some, opt_bind_some'] at hstart
        obtain ⟨e, _, hstart⟩ := Option.bind_eq_some_iff.mp hstart
        simp only [pure, Option.pure_def, Option.some.injEq] at hstart
        subst hstart
        refine ⟨b, ?_⟩
        change (σ.setView args.agent e).setView args.agent b = σ.setView args.agent b
        apply distState_ext
        · rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
            numRanks_setSubView, numRanks_setSubView, numRanks_setSubView]
        · intro p
          by_cases hv : ViewName.Visible args.agent p
          · rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
              DistState.setView_eq_setSubView,
              DistState.cell_setSubView_of_visible _ ha _ _ hv,
              DistState.cell_setSubView_of_visible _ ha _ _ hv]
          · rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
              DistState.cell_setSubView_of_not_visible _ _ _ _ hv,
              DistState.cell_setSubView_of_not_visible _ _ _ _ hv,
              DistState.setView_eq_setSubView,
              DistState.cell_setSubView_of_not_visible _ _ _ _ hv]
        · intro x
          rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
            DistState.setView_eq_setSubView]
          cases ha' : args.agent with
          | rank _ => simp [ha', Agent.cta?] at ha
          | cta _ | group _ _ | thread _ _ _ =>
            by_cases hx : x = args.agent
            · subst hx; simp [DistState.setSubView, DistState.write, ha']
            · simp [DistState.setSubView, DistState.write, ha', hx]
  · intro σ₁ σ₂ _ hlocal
    change DistState.SameLocal args.agent σ₁ σ₂ at hlocal
    have hr1 := (agentProgramLocal_segment_run_of_noMem ha hnm σ₁).1
    have hw1 := (agentProgramLocal_segment_run_of_noMem ha hnm σ₁).2.1
    have hr2 := (agentProgramLocal_segment_run_of_noMem ha hnm σ₂).1
    have hw2 := (agentProgramLocal_segment_run_of_noMem ha hnm σ₂).2.1
    refine ⟨hr2.trans hr1.symm, hw2.trans hw1.symm, fun σ₁' hrun₁ => ?_⟩
    cases hp1 : prepareLocal args pc σ₁ with
    | none =>
      rw [(agentProgramLocal_segment_run_of_noMem ha hnm σ₁).2.2.2 hp1] at hrun₁; cases hrun₁
    | some cut₁ =>
      obtain ⟨σ₁'', hrun₁'', hview₁, _, _, _⟩ := (agentProgramLocal_segment_run_of_noMem ha hnm σ₁).2.2.1 cut₁ hp1
      rw [hrun₁''] at hrun₁; cases hrun₁
      obtain ⟨cut₂, hp2, _, _, hag⟩ := prepareLocal_congr_of_noMem hbr hnm hlocal hp1
      obtain ⟨σ₂', hrun₂, hview₂, _, _, _⟩ := (agentProgramLocal_segment_run_of_noMem ha hnm σ₂).2.2.1 cut₂ hp2
      refine ⟨σ₂', hrun₂, fun p hp => by rw [hw1] at hp; exact False.elim hp, ?_⟩
      change DistState.SameLocal args.agent σ₁' σ₂'
      apply sameLocal_of_blockAgree_empty
      rw [hview₁, hview₂]
      exact hag

theorem agentProgramLocal_next_noMem {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hnm : worksNoMem pc.work = Bool.true)
    (hnext : (agentProgramLocal args).next pc σ = .emitGroup h t k) :
    ∀ vs, worksNoMem (k vs).work = Bool.true := by
  unfold agentProgramLocal at hnext; dsimp only at hnext
  cases hp : prepareLocal args pc σ with
  | none => simp [hp] at hnext
  | some cut =>
    cases hn : cut.next with
    | none => simp [hp, hn] at hnext
    | some pair =>
      obtain ⟨grp, rest⟩ := pair
      simp only [hp, hn, opt_bind_some, opt_bind_some', Next.emitGroup.injEq] at hnext
      obtain ⟨_, _, rfl⟩ := hnext
      unfold prepareLocal at hp
      obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      intro vs
      rw [resume_worksNoMem]
      exact (prepare_noMem hnm hp).2 grp rest hn

/-! ## `ScanCursor` and `scanLanesLaunch` (genuine `Dist.Launch` of compiled scan lanes) -/

/-- Well-formed cursor wrapper for the compiled V1 flat scan lanes.
Carries only the static `worksNoMem` and `ValidWork` invariants; every transition delegates
literally to `TritonDist.agentProgramLocal` on the underlying `Cursor`. -/
structure ScanCursor where
  owner : Agent
  cursor : Cursor
  noMem : worksNoMem cursor.work = Bool.true
  valid : cursor.ValidWork owner

/-- Check whether every `CallSite` in a `List Node` belongs to the V1 flat scan's 7 site kinds
(all memory sites are `.atomic .gpu .relaxed`, barriers are `.extra .barrier`, no `.atomic` nodes,
no `.threadZero` events). -/
def callIsScanSite : Call → Bool
  | .simtParam _ => Bool.true
  | .extra (.tid .x) => Bool.true
  | .extra .laneid => Bool.true
  | .extra (.shuffle .up _ _ _) => Bool.true
  | .extra (.memory _ none (.atomic .gpu .relaxed) .load) => Bool.true
  | .extra (.memory _ none (.atomic .gpu .relaxed) (.store _)) => Bool.true
  | .extra .barrier => Bool.true
  | _ => Bool.false

mutual
def nodeIsScanSite : Node → Bool
  | .code _ => Bool.true
  | .site s => callIsScanSite s.call
  | .branch _ y n => nodesAreScanSites y && nodesAreScanSites n
  | .loop _ _ b => nodesAreScanSites b
  | .atomic .. => Bool.false

def nodesAreScanSites : List Node → Bool
  | [] => Bool.true
  | n :: ns => nodeIsScanSite n && nodesAreScanSites ns
end

def workNoSyncEmit : Work → Bool
  | .code b => nodesAreScanSites b
  | .iterations _ b => nodesAreScanSites b
  | .emit g =>
    g.tail.isEmpty && match g.head with
      | .mk (.access _ _ (.atomic .gpu .relaxed)) _ => Bool.true
      | _ => Bool.false
  | .finishWait _ => Bool.false

def worksNoSyncEmit : List Work → Bool
  | [] => Bool.true
  | w :: ws => workNoSyncEmit w && worksNoSyncEmit ws

theorem scanSpecNodes_areScanSites (hasInputOff : Bool) (loc psum : RegionName)
    (align warps : Nat) (storage : List (RegionName × SignalStorage)) :
    nodesAreScanSites (scanSpecNodes hasInputOff loc psum align warps storage) = Bool.true := by
  cases hasInputOff <;>
  simp [scanSpecNodes, scanSpecPrelude, scanSpecThen, scanSpecLoopBody, warpPrefixArmNodes,
    mkLoadSite, mkStoreSite, mkShflUpSite, mkSyncSite,
    nodesAreScanSites, nodeIsScanSite, callIsScanSite]

/-- Starting `ScanCursor` for lane `t` executing the exact compiled V1 scan `cfg.compiledNodes`. -/
def ScanCursor.start (cfg : ScanConfig) (t : Nat) : ScanCursor where
  owner := .thread cfg.cta 0 t
  cursor := cfg.startCursor
  noMem := by
    simp only [ScanConfig.startCursor, worksNoMem, workNoMem, Bool.and_true]
    exact scanSpecNodes_noMem cfg.hasInputOff cfg.loc cfg.psum cfg.align cfg.numWarps cfg.storage
  valid := by
    intro w hw
    simp only [ScanConfig.startCursor, ScanConfig.compiledNodes, List.mem_singleton] at hw
    subst hw
    exact scanSpecNodes_atomicCasModes cfg.hasInputOff cfg.loc cfg.psum cfg.align cfg.numWarps cfg.storage

/-- Per-lane `AgentProgram ScanCursor` delegating literally to `TritonDist.agentProgramLocal`
for every scan lane `.thread cfg.cta 0 t` (`t < cfg.threadCount`). -/
noncomputable def scanLaneProgram (cfg : ScanConfig) (oracle : WarpPremiseOracle) (a : Agent) :
    AgentProgram ScanCursor :=
  match a with
  | .thread c 0 t =>
    if _h : c = cfg.cta ∧ t < cfg.threadCount then
      let args := cfg.laneArgs oracle t
      { segment := fun sc =>
          if _ho : sc.owner = .thread c 0 t then (agentProgramLocal args).segment sc.cursor
          else { agent := .thread c 0 t, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun sc σ =>
          if ho : sc.owner = .thread c 0 t then
            match hnext : (agentProgramLocal args).next sc.cursor σ with
            | .finish => .finish
            | .emitGroup hd tl k =>
              .emitGroup hd tl fun vs =>
                { owner := .thread c 0 t
                  cursor := k vs
                  noMem := agentProgramLocal_next_noMem sc.noMem hnext vs
                  valid := by
                    have hv : sc.cursor.ValidWork args.agent := by
                      simpa [args, ScanConfig.laneArgs, _h.1, ho] using sc.valid
                    have hvg := (agentProgramLocal_next_validGroup hv hnext).2.2 vs
                    simpa [args, ScanConfig.laneArgs, _h.1] using hvg }
          else .finish }
    else
      { segment := fun _ => { agent := .thread c 0 t, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | a =>
    { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }

private theorem scanLaneProgram_next_finish {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {sc : ScanCursor} {σ : DistState}
    (ht : t < cfg.threadCount) (hown : sc.owner = .thread cfg.cta 0 t)
    (hnext : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor σ = .finish) :
    (scanLaneProgram cfg oracle (.thread cfg.cta 0 t)).next sc σ = .finish := by
  simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, hown]
  split
  · rfl
  · rename_i h'; rw [hnext] at h'; cases h'

private theorem scanLaneProgram_next_emitGroup {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {sc : ScanCursor} {σ : DistState}
    {hd : Emission} {tl : List Emission} {k : List (Option MemCell) → Cursor}
    (ht : t < cfg.threadCount) (hown : sc.owner = .thread cfg.cta 0 t)
    (hnext : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor σ = .emitGroup hd tl k) :
    (scanLaneProgram cfg oracle (.thread cfg.cta 0 t)).next sc σ =
      .emitGroup hd tl fun vs =>
        { owner := .thread cfg.cta 0 t
          cursor := k vs
          noMem := agentProgramLocal_next_noMem sc.noMem hnext vs
          valid := by
            have hv : sc.cursor.ValidWork (cfg.laneArgs oracle t).agent := by
              simpa [ScanConfig.laneArgs, hown] using sc.valid
            have hvg := (agentProgramLocal_next_validGroup hv hnext).2.2 vs
            simpa [ScanConfig.laneArgs] using hvg } := by
  simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, hown]
  split
  · rename_i h'; rw [hnext] at h'; cases h'
  · rename_i hd' tl' k' h'
    rw [hnext] at h'; cases h'; rfl

private theorem prepareLocal_of_prepare {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {pc : Cursor} {σ : DistState} {cut : CutResult}
    (hprep : pc.prepare (cfg.laneArgs oracle t) (σ.view (.thread cfg.cta 0 t)) = some cut) :
    prepareLocal (cfg.laneArgs oracle t) pc σ = some cut := by
  have hcta : (cfg.laneArgs oracle t).agent.cta?.isSome = Bool.true := rfl
  unfold prepareLocal
  simp only [hcta, guard, pure, Option.pure_def, ↓reduceIte, opt_bind_some, opt_bind_some']
  exact hprep

/-- Genuine `Dist.Launch` of `cfg.threadCount = cfg.numWarps * 32` lanes executing the compiled
V1 flat scan (`all_to_all_v_2d_kernel`) under opt-in A16 `oracle`, with explicit CTA barrier
roster on `.phase cfg.cta 0`. -/
noncomputable def scanLanesLaunch (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) : Launch ScanCursor where
  program := scanLaneProgram cfg oracle
  start a := match a with
    | .thread c 0 t =>
      if c = cfg.cta ∧ t < cfg.threadCount then some (ScanCursor.start cfg t) else none
    | _ => none
  symm _ := Bool.true
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    if c = cfg.barCounter then some ((List.range cfg.threadCount).map (.thread cfg.cta 0))
    else none
  cells := cells

/-- Direct link to the compiled V1 kernel root: for all 15 `SourceDType`s, every lane of
`scanLanesLaunch (ScanConfig.ofV1 ...)` starts at `v1CompiledScanNodes` extracted from
`Kernels.all_to_all_v_2d_kernel`. -/
theorem scanLanesLaunch_ofV1_compiledNodes_eq (cta : Cta) (numRanks : Nat)
    (rankLt : cta.rank < numRanks) (pidLen : cta.pid.length = 1)
    (payloadType : SourceDType) (prof ins outs loc psum sig recv send : RegionName)
    (gOuts : IsGlobalRegionName outs) (gLoc : IsGlobalRegionName loc) (gPsum : IsGlobalRegionName psum)
    (d1 : outs ≠ psum) (d2 : outs ≠ loc) (d3 : psum ≠ loc)
    (stride E align numWarps : Nat) (hAlign : align ≤ 1) (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32)
    (M N : Nat) (rankInRow hasInputOff : Bool) (t : Nat) :
    (ScanCursor.start (ScanConfig.ofV1 cta numRanks rankLt pidLen payloadType prof ins outs loc psum
        sig recv send gOuts gLoc gPsum d1 d2 d3 align numWarps hAlign hWpos hWle M N hasInputOff) t).cursor.work =
      [.code (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align numWarps rankInRow hasInputOff)] := by
  simp [ScanCursor.start, ScanConfig.startCursor]
  exact ScanConfig.ofV1_compiledNodes_eq cta numRanks rankLt pidLen payloadType prof ins outs loc psum
    sig recv send gOuts gLoc gPsum d1 d2 d3 stride E align numWarps hAlign hWpos hWle M N rankInRow hasInputOff

/-! ## Structural invariant for `SoundLaunch` & `DRF` (arbitrary initial `DistState` & `oracle`) -/

private theorem worksNoSyncEmit_append (a b : List Work) :
    worksNoSyncEmit (a ++ b) = (worksNoSyncEmit a && worksNoSyncEmit b) := by
  induction a with
  | nil => simp [worksNoSyncEmit]
  | cons x xs ih => simp [worksNoSyncEmit, ih, Bool.and_assoc]

private theorem resume_worksNoSyncEmit (pc : Cursor) (g : SiteGroup) (vs : List (Option MemCell)) :
    worksNoSyncEmit (pc.resume g vs).work = worksNoSyncEmit pc.work ∧
    (pc.resume g vs).wholeSimt = pc.wholeSimt ∧
    (pc.resume g vs).ctaPhase = pc.ctaPhase ∧
    (pc.resume g vs).work = pc.work := by
  unfold Cursor.resume
  cases g.readLane with
  | none => exact ⟨rfl, rfl, rfl, rfl⟩
  | some r =>
    cases vs with
    | nil => exact ⟨rfl, rfl, rfl, rfl⟩
    | cons v rest =>
      cases v with
      | none => exact ⟨rfl, rfl, rfl, rfl⟩
      | some cell =>
        cases rest with
        | nil => dsimp only; split <;> (try split) <;> exact ⟨rfl, rfl, rfl, rfl⟩
        | cons _ _ => exact ⟨rfl, rfl, rfl, rfl⟩

private def WorkIsCodeOrEmit : Work → Prop
  | .code [.code _] => True
  | .emit _ => True
  | _ => False

private theorem lowerSite_scanSite {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {t : Nat} {pc k : Cursor} {state : BlockState} {site : CallSite} {work : List Work}
    (hws : pc.wholeSimt = Bool.true)
    (hcall : callIsScanSite site.call = Bool.true)
    (hl : lowerSite (cfg.laneArgs oracle t) pc state site = some (k, work)) :
    k.wholeSimt = Bool.true ∧
    ((k.ctaPhase = pc.ctaPhase ∧ worksNoSyncEmit work = Bool.true ∧
      ∀ w ∈ work, WorkIsCodeOrEmit w) ∨
     (k.ctaPhase = pc.ctaPhase + 1 ∧
      work = [.emit (syncArrGroup cfg), .emit (syncWaitGroup cfg (pc.ctaPhase + 1))])) := by
  cases hsc : site.call with
  | simtParam width =>
    unfold lowerSite at hl; rw [hsc] at hl
    obtain ⟨w, hw, hl⟩ := Option.map_eq_some_iff.mp hl; cases hl
    obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
    simp only [ScanConfig.laneArgs] at hw
    obtain ⟨st, _, hw⟩ := Option.bind_eq_some_iff.mp hw; cases hw
    exact ⟨hws, .inl ⟨rfl, rfl, fun w hw => by simp at hw; subst hw; trivial⟩⟩
  | extra ex =>
    cases ex with
    | tid ax =>
      cases ax with
      | x =>
        simp only [lowerSite, hsc, lowerExtra, ScanConfig.laneArgs, LanguageExtra.Call.lower, threadCoord,
          opt_bind_some, opt_bind_some', opt_pure_bind, pure, Option.pure_def] at hl
        obtain ⟨st, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        simp only [pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at hl
        obtain ⟨rfl, rfl⟩ := hl
        exact ⟨hws, .inl ⟨rfl, rfl, fun w hw => by simp at hw; subst hw; trivial⟩⟩
      | y | z => simp [hsc, callIsScanSite] at hcall
    | laneid =>
      simp only [lowerSite, hsc, lowerExtra, ScanConfig.laneArgs, LanguageExtra.Call.lower,
        opt_bind_some, opt_bind_some', opt_pure_bind, pure, Option.pure_def] at hl
      unfold lowerWarpPremise at hl
      obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      obtain ⟨st, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      simp only [pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at hl
      obtain ⟨rfl, rfl⟩ := hl
      exact ⟨hws, .inl ⟨rfl, rfl, fun w hw => by simp at hw; subst hw; trivial⟩⟩
    | shuffle dir m v str =>
      cases dir with
      | up =>
        simp only [lowerSite, hsc, lowerExtra, ScanConfig.laneArgs, LanguageExtra.Call.lower,
          opt_pure_bind, opt_bind_some, opt_bind_some'] at hl
        obtain ⟨res, hres, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        simp only [pure, Option.pure_def, Option.some.injEq] at hres
        subst hres
        unfold lowerWarpPremise at hl
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨st, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        simp only [pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at hl
        obtain ⟨rfl, rfl⟩ := hl
        exact ⟨hws, .inl ⟨rfl, rfl, fun w hw => by simp at hw; subst hw; trivial⟩⟩
      | index => simp [hsc, callIsScanSite] at hcall
    | barrier =>
      simp only [lowerSite, hsc, lowerExtra, ScanConfig.laneArgs, hws, ↓reduceIte,
        LanguageExtra.Call.lower, opt_pure_bind, opt_bind_some, opt_bind_some'] at hl
      obtain ⟨res, hres, hl⟩ := Option.bind_eq_some_iff.mp hl
      obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
      simp only [pure, Option.pure_def, Option.some.injEq] at hres; subst hres
      simp only [pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at hl
      obtain ⟨rfl, rfl⟩ := hl
      exact ⟨rfl, .inr ⟨rfl, rfl⟩⟩
    | memory ptr mask mode op =>
      cases mask with
      | some _ => simp [hsc, callIsScanSite] at hcall
      | none =>
        cases mode with
        | atomic sc ord =>
          cases sc with
          | gpu =>
            cases ord with
            | relaxed =>
              have hseed : ∀ accs,
                  (seedInactive (cfg.laneArgs oracle t) site accs pc).wholeSimt = pc.wholeSimt ∧
                  (seedInactive (cfg.laneArgs oracle t) site accs pc).ctaPhase = pc.ctaPhase := by
                intro accs; unfold seedInactive; cases site.dest <;> cases accs <;> exact ⟨rfl, rfl⟩
              have hmemCase : ∀ {accs : List (LanguageExtra.AccessPlan MemCell)} {ws : List Work},
                  (∀ a ∈ accs, a.mode = .atomic .gpu .relaxed ∧ (a.op = .load ∨ ∃ v, a.op = .store v)) →
                  ((reordered (cfg.laneArgs oracle t) site.id accs.toArray.size).zipIdx).mapM
                    (fun p => projectAccess (cfg.laneArgs oracle t) site
                      (p.2 + 1 == accs.toArray.size) accs.toArray[p.1]) = some ws →
                  worksNoSyncEmit ws = Bool.true ∧
                  ∀ w ∈ ws, WorkIsCodeOrEmit w := by
                intro accs ws hall hws'
                have go : ∀ {xs : List (Fin accs.toArray.size × Nat)} {ys : List Work},
                    xs.mapM (fun p => projectAccess (cfg.laneArgs oracle t) site
                      (p.2 + 1 == accs.toArray.size) accs.toArray[p.1]) = some ys →
                    worksNoSyncEmit ys = Bool.true ∧
                    ∀ w ∈ ys, WorkIsCodeOrEmit w := by
                  intro xs
                  induction xs with
                  | nil => intro ys hy; cases hy; exact ⟨rfl, fun _ h => by cases h⟩
                  | cons x xs ih =>
                    intro ys hy
                    rw [List.mapM_cons] at hy
                    obtain ⟨y, hy1, hy⟩ := Option.bind_eq_some_iff.mp hy
                    obtain ⟨ys', hys', hy⟩ := Option.bind_eq_some_iff.mp hy
                    cases hy
                    obtain ⟨ih1, ih2⟩ := ih hys'
                    have ha : accs.toArray[x.1] ∈ accs := Array.mem_toArray.mp (Array.getElem_mem _)
                    obtain ⟨hmode, hop⟩ := hall _ ha
                    have hyOk : workNoSyncEmit y = Bool.true ∧ WorkIsCodeOrEmit y := by
                      unfold projectAccess at hy1
                      obtain ⟨reading, _, hy1⟩ := Option.bind_eq_some_iff.mp hy1
                      rcases hop with hop | ⟨v, hop⟩
                      · simp only [hop] at hy1
                        obtain ⟨dest, _, hy1⟩ := Option.bind_eq_some_iff.mp hy1
                        cases reading with
                        | none =>
                          simp only [pure, Option.pure_def, opt_pure_bind, opt_bind_some, opt_bind_some',
                            Option.some.injEq] at hy1
                          subst hy1; exact ⟨by rw [workNoSyncEmit, hmode]; rfl, trivial⟩
                        | some r =>
                          cases r with
                          | nvshmem _ => cases hy1
                          | int32 | int64 =>
                            obtain ⟨_, _, hy1⟩ := Option.bind_eq_some_iff.mp hy1
                            simp only [pure, Option.pure_def, opt_pure_bind, opt_bind_some, opt_bind_some',
                              Option.some.injEq] at hy1
                            subst hy1; exact ⟨by rw [workNoSyncEmit, hmode]; rfl, trivial⟩
                      · simp only [hop] at hy1
                        cases reading with
                        | none =>
                          simp only [pure, Option.pure_def, opt_pure_bind, opt_bind_some, opt_bind_some',
                            Option.some.injEq] at hy1
                          subst hy1; exact ⟨by rw [workNoSyncEmit, hmode]; rfl, trivial⟩
                        | some r =>
                          cases r with
                          | nvshmem _ => cases hy1
                          | int32 | int64 =>
                            obtain ⟨_, _, hy1⟩ := Option.bind_eq_some_iff.mp hy1
                            simp only [pure, Option.pure_def, opt_pure_bind, opt_bind_some, opt_bind_some',
                              Option.some.injEq] at hy1
                            subst hy1; exact ⟨by rw [workNoSyncEmit, hmode]; rfl, trivial⟩
                    refine ⟨by simp [worksNoSyncEmit, hyOk.1, ih1], fun w hw => ?_⟩
                    rcases List.mem_cons.mp hw with rfl | hw'
                    · exact hyOk.2
                    · exact ih2 w hw'
                exact go hws'
              cases op with
              | load =>
                simp only [lowerSite, hsc, lowerExtra, ScanConfig.laneArgs, LanguageExtra.Call.lower,
                  opt_pure_bind, opt_bind_some, opt_bind_some'] at hl
                obtain ⟨res, hres, hl⟩ := Option.bind_eq_some_iff.mp hl
                obtain ⟨count, _, hres⟩ := Option.bind_eq_some_iff.mp hres
                simp only [opt_pure_bind, opt_bind_some, opt_bind_some', List.length_replicate, ↓reduceIte,
                  guard, pure, Option.pure_def] at hres
                obtain ⟨accs, haccs, hres⟩ := Option.bind_eq_some_iff.mp hres
                simp only [Option.some.injEq] at hres
                subst hres
                obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
                obtain ⟨ws, hws', hl⟩ := Option.bind_eq_some_iff.mp hl
                simp only [pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at hl
                obtain ⟨rfl, rfl⟩ := hl
                have hall : ∀ a ∈ accs, a.mode = .atomic .gpu .relaxed ∧ (a.op = .load ∨ ∃ v, a.op = .store v) := by
                  intro a ha
                  obtain ⟨ln, _, hx⟩ := mem_of_mapM_eq_some haccs ha
                  obtain ⟨addr, _, hx⟩ := Option.bind_eq_some_iff.mp hx
                  obtain ⟨op', hop', hx⟩ := Option.bind_eq_some_iff.mp hx
                  simp only [pure, Option.pure_def, Option.some.injEq] at hx
                  subst hx
                  simp only [evalOp, pure, Option.pure_def, Option.some.injEq] at hop'
                  subst hop'; exact ⟨rfl, .inl rfl⟩
                obtain ⟨h1, h2⟩ := hmemCase hall hws'
                exact ⟨(hseed accs).1.trans hws, .inl ⟨(hseed accs).2, h1, h2⟩⟩
              | store v =>
                simp only [lowerSite, hsc, lowerExtra, ScanConfig.laneArgs, LanguageExtra.Call.lower,
                  opt_pure_bind, opt_bind_some, opt_bind_some'] at hl
                obtain ⟨res, hres, hl⟩ := Option.bind_eq_some_iff.mp hl
                obtain ⟨count, _, hres⟩ := Option.bind_eq_some_iff.mp hres
                simp only [opt_pure_bind, opt_bind_some, opt_bind_some', List.length_replicate, ↓reduceIte,
                  guard, pure, Option.pure_def] at hres
                obtain ⟨accs, haccs, hres⟩ := Option.bind_eq_some_iff.mp hres
                simp only [Option.some.injEq] at hres
                subst hres
                obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
                obtain ⟨ws, hws', hl⟩ := Option.bind_eq_some_iff.mp hl
                simp only [pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at hl
                obtain ⟨rfl, rfl⟩ := hl
                have hall : ∀ a ∈ accs, a.mode = .atomic .gpu .relaxed ∧ (a.op = .load ∨ ∃ v, a.op = .store v) := by
                  intro a ha
                  obtain ⟨ln, _, hx⟩ := mem_of_mapM_eq_some haccs ha
                  obtain ⟨addr, _, hx⟩ := Option.bind_eq_some_iff.mp hx
                  obtain ⟨op', hop', hx⟩ := Option.bind_eq_some_iff.mp hx
                  simp only [pure, Option.pure_def, Option.some.injEq] at hx
                  subst hx
                  unfold evalOp at hop'
                  simp only [Option.map_eq_some_iff] at hop'
                  obtain ⟨val, _, rfl⟩ := hop'
                  exact ⟨rfl, .inr ⟨val, rfl⟩⟩
                obtain ⟨h1, h2⟩ := hmemCase hall hws'
                exact ⟨(hseed accs).1.trans hws, .inl ⟨(hseed accs).2, h1, h2⟩⟩
              | add _ | compareExchange _ _ => simp [hsc, callIsScanSite] at hcall
            | _ => simp [hsc, callIsScanSite] at hcall
          | _ => simp [hsc, callIsScanSite] at hcall
        | _ => simp [hsc, callIsScanSite] at hcall
    | _ => simp [hsc, callIsScanSite] at hcall
  | _ => simp [hsc, callIsScanSite] at hcall

private inductive ScanSiteCut (cfg : ScanConfig) (phase : Nat) (g : SiteGroup) (rest : Cursor) : Prop where
  | mem (kind : AccessKind) (addr : Addr) (stOpt : Option MemCell)
      (htail : g.tail = []) (hhead : g.head = .mk (.access kind addr (.atomic .gpu .relaxed)) stOpt)
      (hws : rest.wholeSimt = Bool.true) (hph : rest.ctaPhase = phase)
      (hwork : worksNoSyncEmit rest.work = Bool.true)
  | syncArr
      (hg : g = syncArrGroup cfg) (hws : rest.wholeSimt = Bool.true)
      (hph : rest.ctaPhase = phase + 1)
      (tail : List Work) (hwork : rest.work = .emit (syncWaitGroup cfg (phase + 1)) :: tail)
      (htail : worksNoSyncEmit tail = Bool.true)

private theorem ScanSiteCut.appendTail {cfg : ScanConfig} {phase : Nat} {g : SiteGroup} {rest : Cursor}
    {more : List Work} (hc : ScanSiteCut cfg phase g rest) (hmore : worksNoSyncEmit more = Bool.true) :
    ScanSiteCut cfg phase g { rest with work := rest.work ++ more } := by
  cases hc with
  | mem kind addr stOpt ht hh hws hph hw =>
    exact .mem kind addr stOpt ht hh hws hph (by rw [worksNoSyncEmit_append, hw, hmore]; rfl)
  | syncArr hg hws hph tail hw ht =>
    exact .syncArr hg hws hph (tail ++ more) (by rw [hw, List.cons_append])
      (by rw [worksNoSyncEmit_append, ht, hmore]; rfl)

private def ScanSiteResult (cfg : ScanConfig) (phase : Nat) : Advance → Prop
  | Advance.more _ k => k.wholeSimt = Bool.true ∧ k.ctaPhase = phase
  | Advance.cut _ g k => ScanSiteCut cfg phase g k

private theorem visitSite_scanSite {cfg : ScanConfig} {ev : Prefix} {pc : Cursor} {ws : List Work}
    {adv : Advance} {phase : Nat}
    (hws : pc.wholeSimt = Bool.true)
    (hcases : (pc.ctaPhase = phase ∧ worksNoSyncEmit ws = Bool.true ∧
        ∀ w ∈ ws, WorkIsCodeOrEmit w) ∨
      (pc.ctaPhase = phase + 1 ∧
        ws = [.emit (syncArrGroup cfg), .emit (syncWaitGroup cfg (phase + 1))]))
    (h : visitSite ev pc ws = some adv) :
    ScanSiteResult cfg phase adv := by
  rcases hcases with ⟨hph, hne, hall⟩ | ⟨hph, rfl⟩
  · induction ws generalizing ev with
    | nil => simp [visitSite] at h; subst h; exact ⟨hws, hph⟩
    | cons w rest ih =>
      simp only [worksNoSyncEmit, Bool.and_eq_true] at hne
      have hw := hall w List.mem_cons_self
      cases w with
      | code body =>
        cases body with
        | nil => exact False.elim hw
        | cons n ns =>
          cases n with
          | code ss =>
            cases ns with
            | nil =>
              simp only [visitSite] at h
              obtain ⟨ev1, _, h⟩ := Option.bind_eq_some_iff.mp h
              exact ih h hne.2 (fun w' hw' => hall w' (List.mem_cons_of_mem _ hw'))
            | cons _ _ => exact False.elim hw
          | _ => exact False.elim hw
      | emit g =>
        simp only [visitSite, Option.some.injEq] at h; subst h
        simp only [workNoSyncEmit, Bool.and_eq_true, List.isEmpty_iff] at hne
        cases hg : g.head with
        | mk e stOpt =>
          cases e with
          | access kind addr mode =>
            cases mode with
            | atomic sc ord =>
              cases sc with
              | gpu =>
                cases ord with
                | relaxed => exact .mem kind addr stOpt hne.1.1 hg hws hph hne.2
                | _ => simp [hg] at hne
              | _ => simp [hg] at hne
            | _ => simp [hg] at hne
          | _ => simp [hg] at hne
        | _ => simp [hg] at hne
      | _ => exact False.elim hw
  · simp only [visitSite, Option.some.injEq] at h; subst h
    exact .syncArr rfl hws hph [] rfl rfl

private theorem visitIterations_scanSite {cfg : ScanConfig}
    {visit : Prefix → Cursor → Option Advance}
    (hvisit : ∀ ev pc adv, pc.wholeSimt = Bool.true → visit ev pc = some adv →
      ScanSiteResult cfg pc.ctaPhase adv)
    {body : List Node} (hbody : nodesAreScanSites body = Bool.true)
    {bs : List Stmt} {ev : Prefix} {pc : Cursor} {adv : Advance}
    (hws : pc.wholeSimt = Bool.true)
    (h : visitIterations visit body bs ev pc = some adv) :
    ScanSiteResult cfg pc.ctaPhase adv := by
  induction bs generalizing ev pc with
  | nil => simp [visitIterations] at h; subst h; exact ⟨hws, rfl⟩
  | cons b rest ih =>
    simp only [visitIterations] at h
    obtain ⟨ev1, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h
    have h1 := hvisit ev1 pc a1 hws ha1
    cases a1 with
    | more p k =>
      have h2 := ih h1.1 h
      cases adv with
      | more _ k' => exact ⟨h2.1, h2.2.trans h1.2⟩
      | cut _ g k' => dsimp only [ScanSiteResult] at h2 ⊢; rw [h1.2] at h2; exact h2
    | cut p g k =>
      simp only [pure, Option.pure_def, Option.some.injEq] at h; subst h
      exact h1.appendTail (by simp [worksNoSyncEmit, workNoSyncEmit, hbody])

mutual
private theorem visitNodes_scanSite (cfg : ScanConfig) (oracle : WarpPremiseOracle) (t : Nat)
    (body : List Node) (hbody : nodesAreScanSites body = Bool.true)
    (ev : Prefix) (pc : Cursor) (adv : Advance) (hws : pc.wholeSimt = Bool.true)
    (h : visitNodes (cfg.laneArgs oracle t) body ev pc = some adv) :
    ScanSiteResult cfg pc.ctaPhase adv := by
  cases body with
  | nil => simp [visitNodes] at h; subst h; exact ⟨hws, rfl⟩
  | cons n rest =>
    simp only [nodesAreScanSites, Bool.and_eq_true] at hbody
    simp only [visitNodes] at h
    obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h
    have h1 := visitNode_scanSite cfg oracle t n hbody.1 ev pc a1 hws ha1
    cases a1 with
    | more p k =>
      have h2 := visitNodes_scanSite cfg oracle t rest hbody.2 p k adv h1.1 h
      cases adv with
      | more _ k' => exact ⟨h2.1, h2.2.trans h1.2⟩
      | cut _ g k' => dsimp only [ScanSiteResult] at h2 ⊢; rw [h1.2] at h2; exact h2
    | cut p g k =>
      simp only [pure, Option.pure_def, Option.some.injEq] at h; subst h
      exact h1.appendTail (by simp [worksNoSyncEmit, workNoSyncEmit, hbody.2])
termination_by structural body

private theorem visitNode_scanSite (cfg : ScanConfig) (oracle : WarpPremiseOracle) (t : Nat)
    (n : Node) (hn : nodeIsScanSite n = Bool.true)
    (ev : Prefix) (pc : Cursor) (adv : Advance) (hws : pc.wholeSimt = Bool.true)
    (h : visitNode (cfg.laneArgs oracle t) n ev pc = some adv) :
    ScanSiteResult cfg pc.ctaPhase adv := by
  cases n with
  | code ss =>
    simp only [visitNode] at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h; cases h; exact ⟨hws, rfl⟩
  | site site =>
    simp only [visitNode] at h
    obtain ⟨⟨k, work⟩, hl, hvs⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨hws', hcases⟩ := lowerSite_scanSite hws hn hl
    exact visitSite_scanSite hws' hcases hvs
  | branch c y no =>
    simp only [nodeIsScanSite, Bool.and_eq_true] at hn
    simp only [visitNode] at h
    obtain ⟨v, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · exact visitNodes_scanSite cfg oracle t y hn.1 ev pc adv hws h
    · exact visitNodes_scanSite cfg oracle t no hn.2 ev pc adv hws h
  | atomic _ _ _ _ _ => simp [nodeIsScanSite] at hn
  | loop idx bounds body =>
    simp only [visitNode] at h
    obtain ⟨bs, _, hvi⟩ := Option.bind_eq_some_iff.mp h
    exact visitIterations_scanSite (cfg := cfg)
      (fun ev' pc' adv' hws' h' => visitNodes_scanSite cfg oracle t body hn ev' pc' adv' hws' h')
      hn hws hvi
termination_by structural n
end

private theorem prepare_scanSite {cfg : ScanConfig} {oracle : WarpPremiseOracle} {t : Nat}
    {pc : Cursor} {state : BlockState} {cut : CutResult}
    (hws : pc.wholeSimt = Bool.true)
    (hwork : worksNoSyncEmit pc.work = Bool.true)
    (hprep : pc.prepare (cfg.laneArgs oracle t) state = some cut) :
    ∀ g rest, cut.next = some (g, rest) → ScanSiteCut cfg pc.ctaPhase g rest := by
  unfold Cursor.prepare at hprep
  obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
  obtain ⟨entered, _, hvw⟩ := Option.bind_eq_some_iff.mp hprep
  have go : ∀ (ws : List Work) (ev : Prefix) (c : Cursor),
      c.wholeSimt = Bool.true → worksNoSyncEmit ws = Bool.true →
      visitWork (cfg.laneArgs oracle t) ws ev c = some cut →
      ∀ g rest, cut.next = some (g, rest) → ScanSiteCut cfg c.ctaPhase g rest := by
    intro ws
    induction ws with
    | nil =>
      intro ev c _ _ h g rest hn
      simp only [visitWork, Option.some.injEq] at h; subst h; cases hn
    | cons w tail ih =>
      intro ev c hcws hne h g rest hn
      simp only [worksNoSyncEmit, Bool.and_eq_true] at hne
      cases w with
      | code body =>
        simp only [visitWork] at h
        obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
        have h1 := visitNodes_scanSite cfg oracle t body hne.1 ev c adv hcws hadv
        cases adv with
        | more p k =>
          have h2 := ih p k h1.1 hne.2 h g rest hn
          rw [h1.2] at h2; exact h2
        | cut p evt k =>
          simp only [pure, Option.pure_def, Option.some.injEq] at h; subst h
          simp only [Option.some.injEq, Prod.mk.injEq] at hn
          obtain ⟨rfl, rfl⟩ := hn
          exact h1.appendTail hne.2
      | iterations bs body =>
        simp only [visitWork] at h
        obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
        have h1 := visitIterations_scanSite (cfg := cfg)
          (fun ev' pc' adv' hws' h' => visitNodes_scanSite cfg oracle t body hne.1 ev' pc' adv' hws' h')
          hne.1 hcws hadv
        cases adv with
        | more p k =>
          have h2 := ih p k h1.1 hne.2 h g rest hn
          rw [h1.2] at h2; exact h2
        | cut p evt k =>
          simp only [pure, Option.pure_def, Option.some.injEq] at h; subst h
          simp only [Option.some.injEq, Prod.mk.injEq] at hn
          obtain ⟨rfl, rfl⟩ := hn
          exact h1.appendTail hne.2
      | emit grp =>
        simp only [visitWork, pure, Option.pure_def, Option.some.injEq] at h; subst h
        simp only [Option.some.injEq, Prod.mk.injEq] at hn
        obtain ⟨rfl, rfl⟩ := hn
        simp only [workNoSyncEmit, Bool.and_eq_true, List.isEmpty_iff] at hne
        cases hg : grp.head with
        | mk e stOpt =>
          cases e with
          | access kind addr mode =>
            cases mode with
            | atomic sc ord =>
              cases sc with
              | gpu =>
                cases ord with
                | relaxed => exact .mem kind addr stOpt hne.1.1 hg hcws rfl hne.2
                | _ => simp [hg] at hne
              | _ => simp [hg] at hne
            | _ => simp [hg] at hne
          | _ => simp [hg] at hne
        | _ => simp [hg] at hne
      | finishWait _ => simp [workNoSyncEmit] at hne
  exact go pc.work ⟨entered, []⟩ { pc with work := [], returned := none } hws hwork hvw

private theorem prepare_syncWaitHead {cfg : ScanConfig} {oracle : WarpPremiseOracle} {t : Nat}
    {pc : Cursor} {state : BlockState} {cut : CutResult} {p : Nat} {tail : List Work}
    (hw : pc.work = .emit (syncWaitGroup cfg p) :: tail)
    (hprep : pc.prepare (cfg.laneArgs oracle t) state = some cut) :
    cut.next = some (syncWaitGroup cfg p, { pc with work := tail, returned := none }) := by
  unfold Cursor.prepare at hprep
  obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
  obtain ⟨entered, _, hvw⟩ := Option.bind_eq_some_iff.mp hprep
  rw [hw] at hvw
  simp only [visitWork, pure, Option.pure_def, Option.some.injEq] at hvw
  subst hvw; rfl

/-- Per-lane cursor sync-phase invariant (holds for ARBITRARY initial `DistState` and `oracle`). -/
private def LaneSyncInv (cfg : ScanConfig) (t : Nat) (tr : Trace) : Option (Dist.Cursor ScanCursor) → Prop
  | none => True
  | some (.ready sc) =>
    sc.owner = .thread cfg.cta 0 t ∧
    sc.cursor.wholeSimt = Bool.true ∧
    sc.cursor.ctaPhase = Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter ∧
    ((worksNoSyncEmit sc.cursor.work = Bool.true ∧
        (sc.cursor.ctaPhase = 0 ∨
          (.thread cfg.cta 0 t, .wait cfg.barCounter .ge (sc.cursor.ctaPhase * cfg.threadCount) (.atomic .cta .acquire)) ∈ tr)) ∨
     (0 < sc.cursor.ctaPhase ∧ ∃ tail, sc.cursor.work = .emit (syncWaitGroup cfg sc.cursor.ctaPhase) :: tail ∧
        worksNoSyncEmit tail = Bool.true))
  | some (.waiting hd tl k) =>
    tl = [] ∧ hd.actor = .thread cfg.cta 0 t ∧
    ((∃ kind addr, hd.event = .access kind addr (.atomic .gpu .relaxed) ∧
        (Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter = 0 ∨
          (.thread cfg.cta 0 t, .wait cfg.barCounter .ge
            (Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter * cfg.threadCount) (.atomic .cta .acquire)) ∈ tr) ∧
        ∀ vs, (k vs).owner = .thread cfg.cta 0 t ∧ (k vs).cursor.wholeSimt = Bool.true ∧
          (k vs).cursor.ctaPhase = Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter ∧
          worksNoSyncEmit (k vs).cursor.work = Bool.true) ∨
     (hd.event = .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩ ∧
        (Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter = 0 ∨
          (.thread cfg.cta 0 t, .wait cfg.barCounter .ge
            (Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter * cfg.threadCount) (.atomic .cta .acquire)) ∈ tr) ∧
        ∀ vs, (k vs).owner = .thread cfg.cta 0 t ∧ (k vs).cursor.wholeSimt = Bool.true ∧
          (k vs).cursor.ctaPhase = Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter + 1 ∧
          ∃ tail, (k vs).cursor.work = .emit (syncWaitGroup cfg ((k vs).cursor.ctaPhase)) :: tail ∧
            worksNoSyncEmit tail = Bool.true) ∨
     (∃ p, 0 < p ∧ p = Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter ∧
        hd.event = .wait cfg.barCounter .ge (p * cfg.threadCount) (.atomic .cta .acquire) ∧
        ∀ vs, (k vs).owner = .thread cfg.cta 0 t ∧ (k vs).cursor.wholeSimt = Bool.true ∧
          (k vs).cursor.ctaPhase = p ∧ worksNoSyncEmit (k vs).cursor.work = Bool.true))

/-- Global structural invariant for `scanLanesLaunch` (holds for ARBITRARY initial `DistState` and `oracle`). -/
private structure StructInv (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) (s : Config ScanCursor) : Prop where
  noPending : s.pending = []
  onlyScanPc : ∀ a, s.pc a ≠ none → ∃ t < cfg.threadCount, a = .thread cfg.cta 0 t
  laneSync : ∀ t < cfg.threadCount, LaneSyncInv cfg t s.trace (s.pc (.thread cfg.cta 0 t))
  rosterOk : RosterDiscipline (scanLanesLaunch cfg oracle reach cells) s.trace
  histOwned : ∀ x ∈ s.history, ∀ a, x.program? = some a → x.owner = a
  histAccess : ∀ x ∈ s.history, ∀ p k m, x.access p k m →
    (∃ t < cfg.threadCount, x.owner = .thread cfg.cta 0 t) ∧ m = .atomic .gpu .relaxed

private theorem trace_arrivals_append_single (tr : Trace) (who : Agent) (c : Counter) (e : Agent × Event) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + (if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0) := by
  unfold Trace.arrivals
  rw [List.countP_append]
  simp only [List.countP_cons, List.countP_nil]
  split_ifs <;> simp_all

private theorem laneSyncInv_mono_other {cfg : ScanConfig} {t : Nat} {tr : Trace}
    {cur : Option (Dist.Cursor ScanCursor)} {e : Agent × Event}
    (hne : e.1 ≠ .thread cfg.cta 0 t) (h : LaneSyncInv cfg t tr cur) :
    LaneSyncInv cfg t (tr ++ [e]) cur := by
  have harr : Trace.arrivals (tr ++ [e]) (.thread cfg.cta 0 t) cfg.barCounter =
      Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter := by
    rw [trace_arrivals_append_single, if_neg (fun h => hne h.1)]; omega
  cases cur with
  | none => trivial
  | some c =>
    cases c with
    | ready sc =>
      obtain ⟨ho, hws, hph, hcases⟩ := h
      refine ⟨ho, hws, by rw [harr]; exact hph, ?_⟩
      rcases hcases with ⟨hw, h0 | hmem⟩ | ⟨hp, tail, hw, ht⟩
      · exact .inl ⟨hw, .inl h0⟩
      · exact .inl ⟨hw, .inr (List.mem_append_left _ hmem)⟩
      · exact .inr ⟨hp, tail, hw, ht⟩
    | waiting hd tl k =>
      obtain ⟨htl, hact, hcases⟩ := h
      refine ⟨htl, hact, ?_⟩
      rcases hcases with ⟨kind, addr, hev, h0 | hmem, hk⟩ | ⟨hev, h0 | hmem, hk⟩ | ⟨p, hp, hpeq, hev, hk⟩
      · exact .inl ⟨kind, addr, hev, by rw [harr]; exact .inl h0, fun vs => by rw [harr]; exact hk vs⟩
      · exact .inl ⟨kind, addr, hev, by rw [harr]; exact .inr (List.mem_append_left _ hmem),
          fun vs => by rw [harr]; exact hk vs⟩
      · exact .inr (.inl ⟨hev, by rw [harr]; exact .inl h0, fun vs => by rw [harr]; exact hk vs⟩)
      · exact .inr (.inl ⟨hev, by rw [harr]; exact .inr (List.mem_append_left _ hmem),
          fun vs => by rw [harr]; exact hk vs⟩)
      · exact .inr (.inr ⟨p, hp, by rw [harr]; exact hpeq, hev, hk⟩)

private theorem rosterDiscipline_append {l : Launch ScanCursor} {tr : Trace} {x : Agent × Event}
    (hpre : RosterDiscipline l tr)
    (hx : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post with
  | nil =>
    have hsplit : tr = pre ∧ x = y := by simpa [List.append_assoc] using heq
    rcases hsplit with ⟨rfl, rfl⟩
    exact hx c hc
  | cons z zs =>
    have hlast : (pre ++ y :: z :: zs) = (pre ++ y :: (z :: zs).dropLast) ++ [(z :: zs).getLast (List.cons_ne_nil _ _)] := by
      have := List.dropLast_append_getLast (List.cons_ne_nil z zs)
      rw [List.append_assoc, List.cons_append]
      congr 1; congr 1; exact this.symm
    rw [hlast] at heq
    have htr : tr = pre ++ y :: (z :: zs).dropLast := List.append_inj_left' heq rfl
    exact hpre pre y _ htr c hc

private theorem roster_nodup (cfg : ScanConfig) :
    ((List.range cfg.threadCount).map (Agent.thread cfg.cta 0)).Nodup := by
  apply List.Nodup.map
  · intro a b h; cases h; rfl
  · exact List.nodup_range

private theorem StructInv.init (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) (s : DistState) :
    StructInv cfg oracle reach cells ((scanLanesLaunch cfg oracle reach cells).initial s) where
  noPending := rfl
  onlyScanPc := by
    intro a ha
    cases a with
    | thread c g t =>
      cases g with
      | zero =>
        simp only [Launch.initial, scanLanesLaunch] at ha
        split_ifs at ha with h
        · exact ⟨t, h.2, by rw [h.1]⟩
        · simp at ha
      | succ _ => simp [Launch.initial, scanLanesLaunch] at ha
    | _ => simp [Launch.initial, scanLanesLaunch] at ha
  laneSync := by
    intro t ht
    simp only [Launch.initial, scanLanesLaunch, ht, and_self, ↓reduceIte, Option.map_some,
      ScanCursor.start, ScanConfig.startCursor, Machine.trace, List.filterMap_nil,
      Trace.arrivals, List.countP_nil]
    dsimp only [LaneSyncInv]
    refine ⟨rfl, rfl, rfl, .inl ⟨?_, .inl rfl⟩⟩
    simp only [worksNoSyncEmit, workNoSyncEmit, Bool.and_true, ScanConfig.compiledNodes]
    exact scanSpecNodes_areScanSites cfg.hasInputOff cfg.loc cfg.psum cfg.align cfg.numWarps cfg.storage
  rosterOk := by
    intro pre x post heq
    simp [Launch.initial, Machine.trace] at heq
  histOwned := by intro x hx; cases hx
  histAccess := by intro x hx; cases hx

private theorem StructInv.step {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s u : Config ScanCursor} {ch : Choice}
    (inv : StructInv cfg oracle reach cells s)
    (mv : VeriTile.Dist.step (scanLanesLaunch cfg oracle reach cells) s ch u) :
    StructInv cfg oracle reach cells u := by
  cases mv with
  | @segment a sc seg mem atPC hcode howner hacc hrun =>
    obtain ⟨t, ht, rfl⟩ := inv.onlyScanPc a (by simp [atPC])
    have hsync := inv.laneSync t ht
    rw [atPC] at hsync
    obtain ⟨hown, hws, hph, hcases⟩ := hsync
    have htr : ({ s with
        mem := mem
        history := s.history ++ [.segment (.thread cfg.cta 0 t) (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc (.thread cfg.cta 0 t)
          (((scanLanesLaunch cfg oracle reach cells).program (.thread cfg.cta 0 t)).next sc s.mem).cursor } : Config ScanCursor).trace =
        s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hsegEq : seg = (agentProgramLocal (cfg.laneArgs oracle t)).segment sc.cursor := by
      rw [hcode]; simp [scanLanesLaunch, scanLaneProgram, ht, hown]
    have hre := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem).1
    have hwe := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem).2.1
    rw [← hsegEq] at hre hwe
    refine ⟨inv.noPending, ?_, ?_, by rw [htr]; exact inv.rosterOk, ?_, ?_⟩
    · intro b hb
      dsimp only at hb
      by_cases hba : b = .thread cfg.cta 0 t
      · exact ⟨t, ht, hba⟩
      · rw [Function.update_of_ne hba] at hb
        exact inv.onlyScanPc b hb
    · intro t' ht'
      rw [htr]
      dsimp only
      by_cases hteq : t' = t
      · cases hteq
        rw [Function.update_self]
        dsimp only [scanLanesLaunch]
        cases hnx : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor s.mem with
        | finish =>
          rw [scanLaneProgram_next_finish ht hown hnx]
          trivial
        | emitGroup hd tl k =>
          rw [scanLaneProgram_next_emitGroup ht hown hnx]
          dsimp only [Next.cursor, LaneSyncInv]
          -- Extract `prepareLocal` cut from `hnx`
          unfold agentProgramLocal at hnx; dsimp only at hnx
          cases hp : prepareLocal (cfg.laneArgs oracle t) sc.cursor s.mem with
          | none => simp [hp] at hnx
          | some cut =>
            cases hcn : cut.next with
            | none => simp [hp, hcn] at hnx
            | some pair =>
              obtain ⟨grp, rest⟩ := pair
              simp only [hp, hcn, opt_bind_some, opt_bind_some', Next.emitGroup.injEq] at hnx
              obtain ⟨rfl, rfl, rfl⟩ := hnx
              unfold prepareLocal at hp
              obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
              rcases hcases with ⟨hw, hzeroOrWait⟩ | ⟨hpos, tail, hwaitHead, htailOk⟩
              · have hcut := prepare_scanSite hws hw hp grp rest hcn
                cases hcut with
                | mem kind addr stOpt hgt hgh hwsR hphR hwR =>
                  refine ⟨by simp [hgt], by simp [hgh, SiteEvent.emission, ScanConfig.laneArgs],
                    .inl ⟨kind, addr, by simp [hgh, SiteEvent.emission], by rw [← hph]; exact hzeroOrWait, fun vs => ?_⟩⟩
                  obtain ⟨h1, h2, h3, _⟩ := resume_worksNoSyncEmit rest grp vs
                  exact ⟨rfl, h2.trans hwsR, h3.trans (hphR.trans hph), h1.trans hwR⟩
                | syncArr hgrp hwsR hphR tail hwR htR =>
                  subst hgrp
                  refine ⟨rfl, rfl, .inr (.inl ⟨rfl, by rw [← hph]; exact hzeroOrWait, fun vs => ?_⟩)⟩
                  obtain ⟨_, h2, h3, h4⟩ := resume_worksNoSyncEmit rest (syncArrGroup cfg) vs
                  refine ⟨rfl, h2.trans hwsR, h3.trans (by rw [hphR, hph]), tail, ?_, htR⟩
                  rw [h4, hwR, h3, hphR]
              · have hwaitEq := prepare_syncWaitHead hwaitHead hp
                rw [hcn] at hwaitEq
                simp only [Option.some.injEq, Prod.mk.injEq] at hwaitEq
                obtain ⟨rfl, rfl⟩ := hwaitEq
                refine ⟨rfl, rfl, .inr (.inr ⟨sc.cursor.ctaPhase, hpos, hph, rfl, fun vs => ?_⟩)⟩
                obtain ⟨h1, h2, h3, _⟩ := resume_worksNoSyncEmit _ (syncWaitGroup cfg sc.cursor.ctaPhase) vs
                exact ⟨rfl, h2.trans hws, h3, h1.trans htailOk⟩
      · rw [Function.update_of_ne (by intro h; cases h; exact hteq rfl)]
        exact inv.laneSync t' ht'
    · intro x hx b hb
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histOwned x hx b hb
      · simp only [List.mem_singleton] at hx; subst hx
        simp [Occurrence.program?] at hb; subst hb; rfl
    · intro x hx p k m hacc'
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histAccess x hx p k m hacc'
      · simp only [List.mem_singleton] at hx; subst hx
        cases k <;> cases m <;> simp [Occurrence.access, hre, hwe] at hacc'
  | @fire a hd tl k final vals atPC owned events =>
    obtain ⟨t, ht, rfl⟩ := inv.onlyScanPc a (by simp [atPC])
    have hsync := inv.laneSync t ht
    rw [atPC] at hsync
    obtain ⟨rfl, hact, hcases⟩ := hsync
    cases events with
    | @cons _ _ mem pend v _ _ _ hacc hav hord hfire hrest =>
      cases hrest
      have hnotInit : ∀ tr, hd.event ≠ .initiate tr := by
        rcases hcases with ⟨_, _, hev, _, _⟩ | ⟨hev, _, _⟩ | ⟨_, _, _, hev, _⟩ <;> (intro tr; rw [hev]; intro h; cases h)
      have htr : ({
          mem := mem
          history := s.history ++ [.issued (.thread cfg.cta 0 t) hd]
          pending := pend
          pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v]))) } : Config ScanCursor).trace =
          s.trace ++ [(hd.actor, hd.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hpend' : pend = [] := by
        cases hfire with
        | initiate _ tr _ => exact absurd rfl (hnotInit tr)
        | _ => exact inv.noPending
      have hmemRoster : (Agent.thread cfg.cta 0 t) ∈ (List.range cfg.threadCount).map (Agent.thread cfg.cta 0) :=
        List.mem_map.mpr ⟨t, List.mem_range.mpr ht, rfl⟩
      have hlenRoster : ((List.range cfg.threadCount).map (Agent.thread cfg.cta 0)).length = cfg.threadCount := by
        simp
      refine ⟨hpend', ?_, ?_, ?_, ?_, ?_⟩
      · intro b hb
        dsimp only at hb
        by_cases hba : b = .thread cfg.cta 0 t
        · exact ⟨t, ht, hba⟩
        · rw [Function.update_of_ne hba] at hb
          exact inv.onlyScanPc b hb
      · intro t' ht'
        rw [htr]
        dsimp only
        by_cases hteq : t' = t
        · cases hteq
          rw [Function.update_self]
          rcases hcases with ⟨kind, addr, hev, h0w, hk⟩ | ⟨hev, h0w, hk⟩ | ⟨p, hp, hpeq, hev, hk⟩
          · obtain ⟨ho, hws, hph, hw⟩ := hk _
            have harr : Trace.arrivals (s.trace ++ [(hd.actor, hd.event)]) (.thread cfg.cta 0 t) cfg.barCounter =
                Trace.arrivals s.trace (.thread cfg.cta 0 t) cfg.barCounter := by
              rw [trace_arrivals_append_single, if_neg (by simp [hev, Event.bump?])]; omega
            refine ⟨ho, hws, by rw [harr]; exact hph, .inl ⟨hw, ?_⟩⟩
            rcases h0w with h0 | hmem
            · exact .inl (hph.trans h0)
            · exact .inr (by rw [hph]; exact List.mem_append_left _ hmem)
          · obtain ⟨ho, hws, hph, tail, hw, htl⟩ := hk _
            have harr : Trace.arrivals (s.trace ++ [(hd.actor, hd.event)]) (.thread cfg.cta 0 t) cfg.barCounter =
                Trace.arrivals s.trace (.thread cfg.cta 0 t) cfg.barCounter + 1 := by
              rw [trace_arrivals_append_single, if_pos ⟨hact, by simp [hev, Event.bump?]⟩]
            refine ⟨ho, hws, by rw [harr]; exact hph, .inr ⟨by omega, tail, hw, htl⟩⟩
          · obtain ⟨ho, hws, hph, hw⟩ := hk _
            have harr : Trace.arrivals (s.trace ++ [(hd.actor, hd.event)]) (.thread cfg.cta 0 t) cfg.barCounter =
                Trace.arrivals s.trace (.thread cfg.cta 0 t) cfg.barCounter := by
              rw [trace_arrivals_append_single, if_neg (by simp [hev, Event.bump?])]; omega
            refine ⟨ho, hws, by rw [harr, ← hpeq]; exact hph, .inl ⟨hw, .inr ?_⟩⟩
            rw [hph, ← hact, ← hev]
            exact List.mem_append_right _ List.mem_cons_self
        · rw [Function.update_of_ne (by intro h; cases h; exact hteq rfl)]
          exact laneSyncInv_mono_other (by rw [hact]; intro h; cases h; exact hteq rfl) (inv.laneSync t' ht')
      · rw [htr]
        apply rosterDiscipline_append inv.rosterOk
        intro c hc
        rcases hcases with ⟨kind, addr, hev, _, _⟩ | ⟨hev, h0w, _⟩ | ⟨p, hp, hpeq, hev, _⟩
        · exact ⟨fun b hb _ => by simp [hev, Event.bump?] at hb, fun _ _ _ _ hw _ => by rw [hev] at hw; cases hw⟩
        · refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by rw [hev] at hw; cases hw⟩
          simp only [hev, Event.bump?, Option.some.injEq] at hb
          subst hb; subst hbc
          refine ⟨(List.range cfg.threadCount).map (.thread cfg.cta 0), .atomic .cta .release,
            by simp [scanLanesLaunch], roster_nodup cfg, rfl, by rw [hact]; exact hmemRoster, rfl, ?_⟩
          rw [hact, hlenRoster]
          rcases h0w with h0 | hmem
          · exact .inl h0
          · exact .inr ⟨.atomic .cta .acquire, hmem⟩
        · refine ⟨fun b hb _ => by simp [hev, Event.bump?] at hb, fun cmp n m members hw hros => ?_⟩
          rw [hev] at hw; cases hw
          simp only [scanLanesLaunch, ↓reduceIte, Option.some.injEq] at hros
          subst hros
          rw [hact, hlenRoster]
          exact ⟨hmemRoster, rfl, by rw [← hpeq]; exact hp, by rw [← hpeq]⟩
      · intro x hx b hb
        rcases List.mem_append.mp hx with hx | hx
        · exact inv.histOwned x hx b hb
        · simp only [List.mem_singleton] at hx; subst hx
          simp only [Occurrence.program?, Option.some.injEq] at hb
          subst hb; exact hact
      · intro x hx p k m hacc'
        rcases List.mem_append.mp hx with hx | hx
        · exact inv.histAccess x hx p k m hacc'
        · simp only [List.mem_singleton] at hx; subst hx
          rcases hcases with ⟨kind, addr, hev, _, _⟩ | ⟨hev, _, _⟩ | ⟨_, _, _, hev, _⟩
          · simp only [Occurrence.access, hev, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
            obtain ⟨_, _, rfl⟩ := hacc'
            exact ⟨⟨t, ht, hact⟩, rfl⟩
          · simp [Occurrence.access, hev, Event.accesses, Bump.accesses, ScanConfig.barCounter] at hacc'
          · simp [Occurrence.access, hev, Event.accesses, Bump.accesses, ScanConfig.barCounter] at hacc'
  | @deliver pre post o _ _ hout =>
    rw [inv.noPending] at hout
    cases pre <;> cases hout

private theorem StructInv.run {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s : DistState} {sched : Schedule} {f : Config ScanCursor}
    (r : Run (scanLanesLaunch cfg oracle reach cells) ((scanLanesLaunch cfg oracle reach cells).initial s) sched f) :
    StructInv cfg oracle reach cells f := by
  have go : ∀ {a b : Config ScanCursor} {cs}, Run (scanLanesLaunch cfg oracle reach cells) a cs b →
      StructInv cfg oracle reach cells a → StructInv cfg oracle reach cells b := by
    intro a b cs hr
    induction hr with
    | nil => exact id
    | cons mv _ ih => exact fun hi => ih (hi.step mv)
  exact go r (StructInv.init cfg oracle reach cells s)

/-- **Headline 1a (`SoundLaunch`).** For every flat scan configuration (`0 < numWarps ≤ 32`,
`MAJOR_ALIGN ≤ 1`), every `WarpPremiseOracle`, every `ShmemReach`, and every `CellWrites`,
`scanLanesLaunch` satisfies all 7 `SoundLaunch` obligations including `RosterDiscipline` on
`.phase cfg.cta 0` for arbitrary initial states. -/
theorem scan_soundLaunch (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) :
    SoundLaunch (scanLanesLaunch cfg oracle reach cells) where
  localNext := by
    intro a sc σ₁ σ₂ _ hloc
    cases a with
    | thread c g t =>
      cases g with
      | zero =>
        dsimp only [scanLanesLaunch] at hloc ⊢
        by_cases h1 : c = cfg.cta ∧ t < cfg.threadCount
        · rcases h1 with ⟨rfl, ht⟩
          by_cases h2 : sc.owner = .thread cfg.cta 0 t
          · have hbr : (cfg.laneArgs oracle t).ByteRangeRespects ∅ :=
              LaunchArgs.byteRangeRespects_of_static (cfg.laneArgs oracle t) (fun _ _ _ => none) (fun _ => rfl) ∅
            have hloc' : DistState.SameLocal (cfg.laneArgs oracle t).agent σ₁ σ₂ := by
              simpa [scanLaneProgram, ht, h2, agentProgramLocal, ScanConfig.laneArgs] using hloc
            have hnx := agentProgramLocal_next_congr_of_noMem hbr sc.noMem hloc'
            cases hA : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor σ₁ with
            | finish =>
              have hB : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor σ₂ = .finish := hnx.symm.trans hA
              rw [scanLaneProgram_next_finish ht h2 hA, scanLaneProgram_next_finish ht h2 hB]
            | emitGroup hd tl k =>
              have hB : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor σ₂ = .emitGroup hd tl k := hnx.symm.trans hA
              rw [scanLaneProgram_next_emitGroup ht h2 hA, scanLaneProgram_next_emitGroup ht h2 hB]
          · simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, h2]
        · simp only [scanLaneProgram, h1, ↓reduceDIte]
      | succ _ => rfl
    | _ => rfl
  footprints := by
    intro a sc
    cases a with
    | thread c g t =>
      cases g with
      | zero =>
        dsimp only [scanLanesLaunch]
        by_cases h1 : c = cfg.cta ∧ t < cfg.threadCount
        · rcases h1 with ⟨rfl, ht⟩
          by_cases h2 : sc.owner = .thread cfg.cta 0 t
          · simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, h2]
            have hbr : (cfg.laneArgs oracle t).ByteRangeRespects ∅ :=
              LaunchArgs.byteRangeRespects_of_static (cfg.laneArgs oracle t) (fun _ _ _ => none) (fun _ => rfl) ∅
            exact agentProgramLocal_segment_footprintSound_of_noMem (c := cfg.cta) rfl hbr sc.noMem
          · simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, h2]
            exact emptySegment_footprintSound (.thread cfg.cta 0 t)
        · simp only [scanLaneProgram, h1, ↓reduceDIte]
          exact emptySegment_footprintSound (.thread c 0 t)
      | succ _ => exact emptySegment_footprintSound (.thread c _ t)
    | rank r => exact emptySegment_footprintSound (.rank r)
    | cta c => exact emptySegment_footprintSound (.cta c)
    | group c g => exact emptySegment_footprintSound (.group c g)
  pidLength := by
    intro a c hst hcta
    cases a with
    | thread c' g t =>
      cases g with
      | zero =>
        simp only [scanLanesLaunch] at hst ⊢
        split_ifs at hst with h
        · simp only [Agent.cta?, Option.some.injEq] at hcta
          subst hcta; rw [h.1]; exact cfg.pidLen
        · simp at hst
      | succ _ => simp [scanLanesLaunch] at hst
    | _ => simp [scanLanesLaunch] at hst
  groups := by
    intro a sc σ h tl k hnx
    cases a with
    | thread c g t =>
      cases g with
      | zero =>
        dsimp only [scanLanesLaunch] at hnx
        by_cases h1 : c = cfg.cta ∧ t < cfg.threadCount
        · rcases h1 with ⟨rfl, ht⟩
          by_cases h2 : sc.owner = .thread cfg.cta 0 t
          · cases hA : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor σ with
            | finish =>
              rw [scanLaneProgram_next_finish ht h2 hA] at hnx; cases hnx
            | emitGroup hd' tl' k' =>
              rw [scanLaneProgram_next_emitGroup ht h2 hA] at hnx; cases hnx
              have hv : sc.cursor.ValidWork (cfg.laneArgs oracle t).agent := by
                simpa [ScanConfig.laneArgs, h2] using sc.valid
              have hvg := agentProgramLocal_next_validGroup hv hA
              exact ⟨hvg.1, fun x hx => by simpa [ScanConfig.laneArgs] using hvg.2.1 x hx⟩
          · simp only [scanLaneProgram, ht, and_self, ↓reduceDIte, h2] at hnx; cases hnx
        · simp only [scanLaneProgram, h1, ↓reduceDIte] at hnx; cases hnx
      | succ _ => cases hnx
    | _ => cases hnx
  nestedPath := by
    intro s sched f hr x hx y hy a hxa hya
    have inv := StructInv.run hr
    rw [inv.histOwned x hx a hxa, inv.histOwned y hy a hya]
    left; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  uniqueThreadPath := by
    intro s sched f hr x hx y hy c g t hxo hyo a b hxa hya
    have inv := StructInv.run hr
    have h1 := inv.histOwned x hx a hxa
    have h2 := inv.histOwned y hy b hya
    rw [hxo] at h1; rw [hyo] at h2
    exact h1.symm.trans h2
  rosters := by
    intro s sched f hr
    exact (StructInv.run hr).rosterOk

/-- **Headline 1b (`DRF`).** Every reachable history of `scanLanesLaunch` (even from arbitrary
initial state and oracle) is data-race free: every memory access in the compiled scan is a
GPU-scope relaxed atomic issued by a thread of `cfg.cta` (same rank), so `Mode.AtomicFor`
holds on every pair of accesses. -/
theorem scan_drf (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) (s : DistState) :
    DRF (scanLanesLaunch cfg oracle reach cells) s := by
  intro sched final hr hrace
  have inv := StructInv.run hr
  obtain ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, hax, hay, _, hnotAtom, _⟩ := hrace
  have hxMem : x ∈ final.history := List.mem_of_getElem? hx
  have hyMem : y ∈ final.history := List.mem_of_getElem? hy
  obtain ⟨⟨tx, _, hxo⟩, rfl⟩ := inv.histAccess x hxMem p k m hax
  obtain ⟨⟨ty, _, hyo⟩, rfl⟩ := inv.histAccess y hyMem p k' m' hay
  apply hnotAtom
  rw [hxo, hyo]
  exact ⟨rfl, rfl⟩

/-! ## Functional execution invariant (`ExecInv`) for `Safe`, `Completes`, `ImplementsAll`, `AllToAllV` -/

/-- Valid initial distributed state for executing the compiled V1 flat output scan:
`s.numRanks = cfg.numRanks`, every lane `t < cfg.threadCount` starts with `M`, `N`, `out_splits`
from V1's `pid == 0` prologue (`LaneInitRegs`), and `out_splits[j] = x j` for every `j < cfg.nsplits`. -/
structure ScanInitState (cfg : ScanConfig) (x : Nat → Nat) (s : DistState) : Prop where
  numRanks : s.numRanks = cfg.numRanks
  laneRegs : ∀ t < cfg.threadCount, LaneInitRegs cfg (s.view (.thread cfg.cta 0 t))
  outsInit : ∀ j < cfg.nsplits, s.cell (cfg.outsAddr j) = .of .int (x j : Int)

/-- Arrival count of lane `t` at `cfg.barCounter` in a trace. -/
private def laneArr (cfg : ScanConfig) (tr : Trace) (t : Nat) : Nat :=
  Trace.arrivals tr (.thread cfg.cta 0 t) cfg.barCounter

/-- Exact phase rank of an `Option LanePhase` (`none` = finished, strictly greater than all running phases). -/
private def optPhaseRank (cfg : ScanConfig) : Option LanePhase → Nat
  | some ph => ph.rank
  | none => 11 * cfg.numIters + 1

/-- Whether an `Option LanePhase` has completed barrier wait `r` (`r ≥ 1`). -/
private def passedWait (cfg : ScanConfig) (r : Nat) : Option LanePhase → Prop
  | none => r ≤ 2 * cfg.numIters
  | some ph =>
    match ph with
    | .beforePrelude => r = 0
    | .afterP1Load i | .afterP1Store i | .beforeB1Wait i => r ≤ 2 * i
    | .afterB1Wait i | .afterP2Load i | .afterP2Carry i | .afterP2Store i | .beforeB2Wait i => r ≤ 2 * i + 1
    | .afterB2Wait i | .afterP3Carry i | .afterP3Store i => r ≤ 2 * i + 2

/-- Whether an `Option LanePhase` has completed the Phase-1 store of tile `k = i * numWarps + w`
(evaluated on the unique last-active lane of tile `k`). -/
private def passedP1Store (i : Nat) : Option LanePhase → Prop
  | none => True
  | some ph => 11 * i + 2 ≤ ph.rank

/-- Whether an `Option LanePhase` has completed the Phase-2 store of tile `k = i * numWarps + w`
(evaluated on warp 0 lane `w`). -/
private def passedP2Store (i : Nat) : Option LanePhase → Prop
  | none => True
  | some ph => 11 * i + 7 ≤ ph.rank

/-- Whether an `Option LanePhase` has completed the Phase-3 store of index `j` in iteration `i`
(evaluated on lane `(j / 32 % numWarps) * 32 + j % 32`). -/
private def passedP3Store (i : Nat) : Option LanePhase → Prop
  | none => True
  | some ph => 11 * i + 11 ≤ ph.rank

private def optArrivals (cfg : ScanConfig) : Option LanePhase → Nat
  | some ph => ph.arrivals
  | none => 2 * cfg.numIters

private theorem counter_value_eq_sum_arrivals {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s : Config ScanCursor}
    (inv : StructInv cfg oracle reach cells s) :
    Counter.value (scanLanesLaunch cfg oracle reach cells).initialCount s.trace cfg.barCounter =
      ∑ t ∈ Finset.range cfg.threadCount, laneArr cfg s.trace t := by
  have go : ∀ tr : Trace,
      (∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = cfg.barCounter →
        (∃ t < cfg.threadCount, x.1 = .thread cfg.cta 0 t) ∧ b.op = .add ∧ b.amount = 1) →
      Counter.value (scanLanesLaunch cfg oracle reach cells).initialCount tr cfg.barCounter =
        ∑ t ∈ Finset.range cfg.threadCount, laneArr cfg tr t := by
    intro tr
    induction tr using List.reverseRecOn with
    | nil =>
      intro _
      simp [Counter.value, scanLanesLaunch, Launch.initialCount, ScanConfig.barCounter,
        laneArr, Trace.arrivals]
    | append_singleton tr x ih =>
      intro hall
      have hpre := ih (fun y hy => hall y (List.mem_append_left _ hy))
      simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil] at hpre ⊢
      cases hb : x.2.bump? with
      | none =>
        have hzero : ∀ t, laneArr cfg (tr ++ [x]) t = laneArr cfg tr t := fun t => by
          simp [laneArr, trace_arrivals_append_single, hb]
        simp only [hzero]; exact hpre
      | some b =>
        by_cases hbc : b.counter = cfg.barCounter
        · obtain ⟨⟨t0, ht0, hx1⟩, hop, hamt⟩ := hall x (List.mem_append_right _ List.mem_cons_self) b hb hbc
          simp only [hb, hbc, ↓reduceIte, hop, hamt, SignalOp.apply]
          have hsum : ∑ t ∈ Finset.range cfg.threadCount, laneArr cfg (tr ++ [x]) t =
              (∑ t ∈ Finset.range cfg.threadCount, laneArr cfg tr t) + 1 := by
            have hpoint : ∀ t ∈ Finset.range cfg.threadCount,
                laneArr cfg (tr ++ [x]) t = laneArr cfg tr t + (if t = t0 then 1 else 0) := by
              intro t _
              simp only [laneArr, trace_arrivals_append_single, hx1, hb, Option.map_some, hbc]
              by_cases htEq : t = t0
              · subst htEq; simp
              · simp [htEq, Ne.symm htEq]
            rw [Finset.sum_congr rfl hpoint, Finset.sum_add_distrib]
            simp [Finset.mem_range.mpr ht0]
          exact (congrArg (· + 1) hpre).trans hsum.symm
        · have hzero : ∀ t, laneArr cfg (tr ++ [x]) t = laneArr cfg tr t := fun t => by
            simp [laneArr, trace_arrivals_append_single, hb, hbc]
          simp only [hbc, ↓reduceIte, hzero]
          exact hpre
  apply go s.trace
  intro x hx b hb hbc
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hx
  have hr := (inv.rosterOk pre x post hsplit cfg.barCounter (by simp [ScanConfig.barCounter, Counter.IsBarrier])).1 b hb hbc
  obtain ⟨members, m, hros, _, _, hmem, rfl, _⟩ := hr
  simp only [scanLanesLaunch, ↓reduceIte, Option.some.injEq] at hros
  subst hros
  obtain ⟨t, ht, hxt⟩ := List.mem_map.mp hmem
  exact ⟨⟨t, List.mem_range.mp ht, hxt.symm⟩, rfl, rfl⟩

/-- Per-lane functional execution invariant at `ph : Option LanePhase`. -/
private def LaneExecInv (cfg : ScanConfig) (x : Nat → Nat) (t : Nat)
    (ph : Option LanePhase) (s : Config ScanCursor) : Prop :=
  laneArr cfg s.trace t = optArrivals cfg ph ∧
  match ph with
  | none => s.pc (.thread cfg.cta 0 t) = none
  | some p =>
    (∃ sc : ScanCursor,
      s.pc (.thread cfg.cta 0 t) = some (.ready sc) ∧
      sc.owner = .thread cfg.cta 0 t ∧
      LaneStateInv cfg x t p sc.cursor (s.mem.view (.thread cfg.cta 0 t))) ∨
    (∃ grp, ∃ nextPh, ∃ loadSpec?, ∃ k : List (Option MemCell) → ScanCursor,
      nextCut cfg x t p = .emit grp nextPh loadSpec? ∧
      (∀ i, (p = .afterP2Load i ∨ p = .afterP2Carry i) →
        t / 32 = 0 ∧ (p = .afterP2Load i → t % 32 < cfg.numWarps)) ∧
      s.pc (.thread cfg.cta 0 t) = some (.waiting (grp.head.emission (.thread cfg.cta 0 t)) [] k) ∧
      (∀ vs, (k vs).owner = .thread cfg.cta 0 t) ∧
      (match loadSpec? with
       | none => ∀ vs, LaneStateInv cfg x t nextPh (k vs).cursor (s.mem.view (.thread cfg.cta 0 t))
       | some (_, val) =>
         LaneStateInv cfg x t nextPh (k [some (.of .int val)]).cursor (s.mem.view (.thread cfg.cta 0 t))))

/-- Full functional execution invariant on reachable configurations of `scanLanesLaunch` from
`ScanInitState cfg x s0`, indexed by the explicit per-lane phase table `phase`. -/
private structure ExecInvAt (cfg : ScanConfig) (x : Nat → Nat) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) (s : Config ScanCursor)
    (phase : Nat → Option LanePhase) : Prop where
  struct : StructInv cfg oracle reach cells s
  laneOk : ∀ t < cfg.threadCount, LaneExecInv cfg x t (phase t) s
  /-- Barrier round synchronization: once any lane has passed wait `r`, every lane has `arrivals ≥ r`. -/
  roundSync : ∀ t₁ < cfg.threadCount, ∀ t₂ < cfg.threadCount, ∀ r,
    passedWait cfg r (phase t₁) → r ≤ optArrivals cfg (phase t₂)
  /-- `out_splits` is read-only. -/
  outsMem : ∀ j < cfg.nsplits, s.mem.cell (cfg.outsAddr j) = .of .int (x j : Int)
  /-- `partial_sum_ptr` phase-1 value: valid after tile `k`'s last lane finishes Phase 1 store
  and before warp 0 lane `k % numWarps` overwrites it in Phase 2 of iteration `k / numWarps`. -/
  psumP1 : ∀ k < cfg.totalTiles,
    passedP1Store (k / cfg.numWarps) (phase ((k % cfg.numWarps) * 32 + (min 32 (cfg.nsplits - k * 32) - 1))) →
    ¬ passedP2Store (k / cfg.numWarps) (phase (k % cfg.numWarps)) →
    s.mem.cell (cfg.psumAddr k) = .of .int (tileSum cfg.nsplits x k)
  /-- `partial_sum_ptr` phase-2 cumulative value: holds permanently after warp 0 lane `k % numWarps`
  writes it in Phase 2 of iteration `k / numWarps`. -/
  psumP2 : ∀ k < cfg.totalTiles,
    passedP2Store (k / cfg.numWarps) (phase (k % cfg.numWarps)) →
    s.mem.cell (cfg.psumAddr k) = .of .int (cumTilePrefix cfg.nsplits x k)
  /-- `local_split_offset` final value: holds permanently after lane `t` stores `locAddr j`. -/
  locMem : ∀ j < cfg.nsplits,
    passedP3Store (j / 32 / cfg.numWarps) (phase ((j / 32 % cfg.numWarps) * 32 + j % 32)) →
    s.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan x j : Int)

private theorem optArrivals_le_of_not_passedWait {cfg : ScanConfig} {r : Nat} {ph : Option LanePhase}
    (hnot : ¬ passedWait cfg r ph) : optArrivals cfg ph ≤ r := by
  cases ph with
  | none => simp [passedWait, optArrivals] at hnot ⊢; omega
  | some p =>
    cases p <;> simp [passedWait, optArrivals, LanePhase.arrivals] at hnot ⊢ <;> omega

private theorem pigeonhole_eq_of_sum_ge {N r : Nat} {f : Nat → Nat}
    (hle : ∀ t < N, f t ≤ r) (hge : r * N ≤ ∑ t ∈ Finset.range N, f t) :
    ∀ t < N, r ≤ f t := by
  intro t ht
  by_contra hlt
  have hlt' : f t < r := Nat.lt_of_not_ge hlt
  have hsum_lt : ∑ k ∈ Finset.range N, f k < ∑ _k ∈ Finset.range N, r := by
    apply Finset.sum_lt_sum
    · intro k hk; exact hle k (Finset.mem_range.mp hk)
    · exact ⟨t, Finset.mem_range.mpr ht, hlt'⟩
  simp only [Finset.sum_const, Finset.card_range, smul_eq_mul] at hsum_lt
  rw [Nat.mul_comm] at hge
  omega

private theorem passedP1Store_of_arr {cfg : ScanConfig} {i : Nat} {ph : Option LanePhase}
    (h : 2 * i + 1 ≤ optArrivals cfg ph) : passedP1Store i ph := by
  cases ph with
  | none => trivial
  | some p => cases p <;> simp [optArrivals, LanePhase.arrivals, passedP1Store, LanePhase.rank] at h ⊢ <;> omega

private theorem passedP2Store_of_arr {cfg : ScanConfig} {i : Nat} {ph : Option LanePhase}
    (h : 2 * i + 2 ≤ optArrivals cfg ph) : passedP2Store i ph := by
  cases ph with
  | none => trivial
  | some p => cases p <;> simp [optArrivals, LanePhase.arrivals, passedP2Store, LanePhase.rank] at h ⊢ <;> omega

private theorem not_passedP2Store_of_lt_rank {i : Nat} {p : LanePhase} (h : p.rank < 11 * i + 7) :
    ¬ passedP2Store i (some p) := by
  simp [passedP2Store]; omega

private theorem passedWait_mono {cfg : ScanConfig} {r₁ r₂ : Nat} {ph : Option LanePhase}
    (h12 : r₁ ≤ r₂) (h : passedWait cfg r₂ ph) : passedWait cfg r₁ ph := by
  cases ph with
  | none => simp [passedWait] at h ⊢; omega
  | some p => cases p <;> simp [passedWait] at h ⊢ <;> omega

private theorem nextCut_preserves_arrivals_nonSync {cfg : ScanConfig} {x : Nat → Nat} {t : Nat}
    {p nextPh : LanePhase} {grp : SiteGroup} {ls? : Option (Addr × Int)}
    (h : nextCut cfg x t p = .emit grp nextPh ls?) :
    (grp = syncArrGroup cfg ∧ nextPh.arrivals = p.arrivals + 1) ∨
    (grp ≠ syncArrGroup cfg ∧ nextPh.arrivals = p.arrivals) := by
  have hneLd : ∀ id addr, loadSiteGroup id addr ≠ syncArrGroup cfg := fun id addr heq => by
    have := congrArg SiteGroup.head heq; simp [loadSiteGroup, syncArrGroup] at this
  have hneSt : ∀ id addr v, storeSiteGroup id addr v ≠ syncArrGroup cfg := fun id addr v heq => by
    have := congrArg SiteGroup.head heq; simp [storeSiteGroup, syncArrGroup] at this
  have hneW : ∀ r, syncWaitGroup cfg r ≠ syncArrGroup cfg := fun r heq => by
    have := congrArg SiteGroup.head heq; simp [syncWaitGroup, syncArrGroup] at this
  cases p <;> simp only [nextCut, firstCutOfIter] at h <;> (try split_ifs at h) <;> cases h <;>
    first
      | exact .inl ⟨rfl, by simp [LanePhase.arrivals] <;> omega⟩
      | exact .inr ⟨hneLd _ _, by simp [LanePhase.arrivals] <;> omega⟩
      | exact .inr ⟨hneSt _ _ _, by simp [LanePhase.arrivals] <;> omega⟩
      | exact .inr ⟨hneW _, by simp [LanePhase.arrivals] <;> omega⟩

private def PhaseIterLt (cfg : ScanConfig) : LanePhase → Prop
  | .beforePrelude => True
  | .afterP1Load i | .afterP1Store i | .beforeB1Wait i | .afterB1Wait i
  | .afterP2Load i | .afterP2Carry i | .afterP2Store i | .beforeB2Wait i
  | .afterB2Wait i | .afterP3Carry i | .afterP3Store i => i < cfg.numIters

private theorem nextCut_finish_arrivals {cfg : ScanConfig} {x : Nat → Nat} {t : Nat} {p : LanePhase}
    (hp : PhaseIterLt cfg p)
    (h : nextCut cfg x t p = .finish) : p.arrivals = 2 * cfg.numIters := by
  cases p <;> simp only [nextCut, firstCutOfIter] at h <;> (try split_ifs at h) <;>
    cases h <;> (simp [PhaseIterLt, LanePhase.arrivals] at hp ⊢; omega)

private theorem lanePhase_iter_lt {cfg : ScanConfig} {x : Nat → Nat} {t : Nat}
    {p : LanePhase} {pc : Cursor} {s : BlockState} (h : LaneStateInv cfg x t p pc s) :
    PhaseIterLt cfg p := by
  cases p with
  | beforePrelude => trivial
  | afterP1Load _ | afterP1Store _ | beforeB1Wait _ | afterB1Wait _
  | afterP2Load _ | afterP2Carry _ | afterP2Store _ | beforeB2Wait _
  | afterB2Wait _ | afterP3Carry _ | afterP3Store _ => exact h.regs.1

private theorem laneExecInv_cell_put {cfg : ScanConfig} {x : Nat → Nat} {t : Nat}
    {ph : Option LanePhase} {s : Config ScanCursor} {addr : Addr} {v : MemCell} {cells : CellWrites}
    (h : LaneExecInv cfg x t ph s) :
    LaneExecInv cfg x t ph { s with mem := cells.put s.mem addr v } := by
  have hloc := cells.local_frame s.mem addr v (.thread cfg.cta 0 t)
  have hregs : ((cells.put s.mem addr v).view (.thread cfg.cta 0 t)).regs =
      (s.mem.view (.thread cfg.cta 0 t)).regs := (congrArg BlockState.regs hloc).symm
  have hinvPres : ∀ p pc, LaneStateInv cfg x t p pc (s.mem.view (.thread cfg.cta 0 t)) →
      LaneStateInv cfg x t p pc ((cells.put s.mem addr v).view (.thread cfg.cta 0 t)) := by
    intro p pc hi
    refine ⟨hi.work, hi.wholeSimt, hi.notInvalid, hi.readLanes, hi.ctaPhase, hi.warpStep, hi.returned, ?_⟩
    cases p <;> simpa [PhaseRegs, LaneInitRegs, IterRegs, BaseRegs, hregs] using hi.regs
  refine ⟨h.1, ?_⟩
  cases ph with
  | none => exact h.2
  | some p =>
    rcases h.2 with ⟨sc, hpc, hown, hi⟩ | ⟨grp, nextPh, ls?, k, hcut, hp2w0, hpc, hown, hi⟩
    · exact .inl ⟨sc, hpc, hown, hinvPres p sc.cursor hi⟩
    · refine .inr ⟨grp, nextPh, ls?, k, hcut, hp2w0, hpc, hown, ?_⟩
      cases ls? with
      | none => exact fun vs => hinvPres nextPh (k vs).cursor (hi vs)
      | some lv => exact hinvPres nextPh (k [some (.of .int lv.2)]).cursor hi

private theorem laneExecInv_sameLocal_other {cfg : ScanConfig} {x : Nat → Nat} {t : Nat}
    {ph : Option LanePhase} {s u : Config ScanCursor}
    (hpc : u.pc (.thread cfg.cta 0 t) = s.pc (.thread cfg.cta 0 t))
    (harr : laneArr cfg u.trace t = laneArr cfg s.trace t)
    (hloc : DistState.SameLocal (.thread cfg.cta 0 t) s.mem u.mem)
    (h : LaneExecInv cfg x t ph s) :
    LaneExecInv cfg x t ph u := by
  have hregs : (u.mem.view (.thread cfg.cta 0 t)).regs =
      (s.mem.view (.thread cfg.cta 0 t)).regs := (congrArg BlockState.regs hloc).symm
  have hinvPres : ∀ p pc, LaneStateInv cfg x t p pc (s.mem.view (.thread cfg.cta 0 t)) →
      LaneStateInv cfg x t p pc (u.mem.view (.thread cfg.cta 0 t)) := by
    intro p pc hi
    refine ⟨hi.work, hi.wholeSimt, hi.notInvalid, hi.readLanes, hi.ctaPhase, hi.warpStep, hi.returned, ?_⟩
    cases p <;> simpa [PhaseRegs, LaneInitRegs, IterRegs, BaseRegs, hregs] using hi.regs
  refine ⟨harr.trans h.1, ?_⟩
  rw [hpc]
  cases ph with
  | none => exact h.2
  | some p =>
    rcases h.2 with ⟨sc, hpc', hown, hi⟩ | ⟨grp, nextPh, ls?, k, hcut, hp2w0, hpc', hown, hi⟩
    · exact .inl ⟨sc, hpc', hown, hinvPres p sc.cursor hi⟩
    · refine .inr ⟨grp, nextPh, ls?, k, hcut, hp2w0, hpc', hown, ?_⟩
      cases ls? with
      | none => exact fun vs => hinvPres nextPh (k vs).cursor (hi vs)
      | some lv => exact hinvPres nextPh (k [some (.of .int lv.2)]).cursor hi

private theorem ExecInvAt.init {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0) :
    ExecInvAt cfg x oracle reach cells ((scanLanesLaunch cfg oracle reach cells).initial s0)
      (fun _ => some .beforePrelude) where
  struct := StructInv.init cfg oracle reach cells s0
  laneOk := by
    intro t ht
    refine ⟨by simp [Launch.initial, Machine.trace, laneArr, Trace.arrivals, optArrivals, LanePhase.arrivals],
      .inl ⟨ScanCursor.start cfg t, by simp [Launch.initial, scanLanesLaunch, ht], rfl,
        start_laneStateInv cfg x t _ (hinit.laneRegs t ht)⟩⟩
  roundSync := by intro _ _ _ _ r h; simp [passedWait] at h; omega
  outsMem := hinit.outsInit
  psumP1 := by intro _ _ h _; simp [passedP1Store, LanePhase.rank] at h
  psumP2 := by intro _ _ h; simp [passedP2Store, LanePhase.rank] at h
  locMem := by intro _ _ h; simp [passedP3Store, LanePhase.rank] at h

private theorem tile_div_lt_numIters {cfg : ScanConfig} {k : Nat} (hk : k < cfg.totalTiles) :
    k / cfg.numWarps < cfg.numIters := by
  have hW := cfg.warpsPos
  show k / cfg.numWarps < (cfg.totalTiles + cfg.numWarps - 1) / cfg.numWarps
  have h1 : k / cfg.numWarps + 1 ≤ (cfg.totalTiles + cfg.numWarps - 1) / cfg.numWarps := by
    rw [Nat.le_div_iff_mul_le hW, Nat.add_mul, Nat.one_mul]
    have hdm := Nat.div_mul_le_self k cfg.numWarps
    omega
  omega

private theorem split_tile_lt_totalTiles {cfg : ScanConfig} {j : Nat} (hj : j < cfg.nsplits) :
    j / 32 < cfg.totalTiles := by
  show j / 32 < (cfg.nsplits + 32 - 1) / 32
  have h1 : j / 32 + 1 ≤ (cfg.nsplits + 32 - 1) / 32 := by
    rw [Nat.le_div_iff_mul_le (by decide : 0 < 32)]
    omega
  omega

private theorem mul_add_div_right {m : Nat} (hm : 0 < m) (a b : Nat) :
    (a * m + b) / m = a + b / m := by
  rw [Nat.mul_comm a m]; exact Nat.mul_add_div hm a b

private theorem mul_add_mod_right (a m b : Nat) :
    (a * m + b) % m = b % m := by
  rw [Nat.mul_comm a m]; exact Nat.mul_add_mod m a b

private theorem div_mul_add_mod_right (n d : Nat) :
    (n / d) * d + n % d = n := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod n d

set_option maxHeartbeats 800000 in
/-- Single-step preservation of `ExecInvAt`, also returning the exact phase transition for the
termination measure in `scan_canCompleteFromEveryPrefix`. -/
private theorem ExecInvAt.step {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s u : Config ScanCursor} {ch : Choice}
    {phase : Nat → Option LanePhase}
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (inv : ExecInvAt cfg x oracle reach cells s phase)
    (mv : VeriTile.Dist.step (scanLanesLaunch cfg oracle reach cells) s ch u) :
    ∃ ph' : Nat → Option LanePhase,
      ExecInvAt cfg x oracle reach cells u ph' ∧
      ∃ t < cfg.threadCount,
        (∀ t' ≠ t, ph' t' = phase t' ∧ u.pc (.thread cfg.cta 0 t') = s.pc (.thread cfg.cta 0 t')) ∧
        ((ph' t = phase t ∧ (∃ sc, s.pc (.thread cfg.cta 0 t) = some (.ready sc)) ∧
            (∃ h tl k, u.pc (.thread cfg.cta 0 t) = some (.waiting h tl k))) ∨
         (∃ p, phase t = some p ∧ ph' t = none ∧ u.pc (.thread cfg.cta 0 t) = none) ∨
         (∃ p nextPh, phase t = some p ∧ ph' t = some nextPh ∧ p.rank < nextPh.rank ∧
            (∃ h tl k, s.pc (.thread cfg.cta 0 t) = some (.waiting h tl k)) ∧
            (∃ sc, u.pc (.thread cfg.cta 0 t) = some (.ready sc)))) := by
  have hstruct' := inv.struct.step mv
  cases mv with
  | @segment a sc seg mem atPC hcode howner hacc hrun =>
    obtain ⟨t, ht, rfl⟩ := inv.struct.onlyScanPc a (by simp [atPC])
    have hlane := inv.laneOk t ht
    cases hph : phase t with
    | none =>
      rw [hph] at hlane; rw [hlane.2] at atPC; cases atPC
    | some p =>
      rw [hph] at hlane
      rcases hlane.2 with ⟨sc', hpc', hown', hinvP⟩ | ⟨_, _, _, _, _, _, hpc', _, _⟩
      · rw [atPC] at hpc'; cases hpc'
        obtain ⟨cut, hprep, _, hpost⟩ := lane_prepare_cut ht hfit horacle hinvP
        have hprepLoc : prepareLocal (cfg.laneArgs oracle t) sc.cursor s.mem = some cut :=
          prepareLocal_of_prepare hprep
        have hsegEq : seg = (agentProgramLocal (cfg.laneArgs oracle t)).segment sc.cursor := by
          rw [hcode]; simp [scanLanesLaunch, scanLaneProgram, ht, hown']
        obtain ⟨mem', hrun', hview', hcell', hloc', hnr'⟩ :=
          (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem s.mem).2.2.1 cut hprepLoc
        rw [← hsegEq, hrun] at hrun'; cases hrun'
        have htr : ({ s with
            mem := mem
            history := s.history ++ [.segment (.thread cfg.cta 0 t) (seg.reads s.mem) (seg.writes s.mem)]
            pc := Function.update s.pc (.thread cfg.cta 0 t)
              (((scanLanesLaunch cfg oracle reach cells).program (.thread cfg.cta 0 t)).next sc s.mem).cursor } : Config ScanCursor).trace =
            s.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        cases hnc : nextCut cfg x t p with
        | finish =>
          rw [hnc] at hpost
          have hnx : ((scanLanesLaunch cfg oracle reach cells).program (.thread cfg.cta 0 t)).next sc s.mem = .finish :=
            scanLaneProgram_next_finish ht hown' (by
              simp [agentProgramLocal, hprepLoc, hpost, opt_bind_some, opt_bind_some'])
          have harrFin := nextCut_finish_arrivals (lanePhase_iter_lt hinvP) hnc
          have hfinCases : (p = .beforePrelude ∧ cfg.numIters = 0) ∨
              (∃ i, p = .afterB2Wait i ∧ i + 1 = cfg.numIters ∧
                min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) ≤ t % 32) ∨
              (∃ i, p = .afterP3Store i ∧ i + 1 = cfg.numIters) := by
            have hilt := lanePhase_iter_lt hinvP
            cases p with
            | beforePrelude =>
              by_cases h0 : 0 < cfg.numIters
              · simp only [nextCut, firstCutOfIter, h0, ↓reduceIte] at hnc
                split_ifs at hnc <;> cases hnc
              · exact .inl ⟨rfl, by omega⟩
            | afterB2Wait i =>
              simp only [PhaseIterLt] at hilt
              by_cases h1 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32)
              · simp only [nextCut, h1, ↓reduceIte] at hnc
                split_ifs at hnc <;> cases hnc
              · by_cases h2 : i + 1 < cfg.numIters
                · simp only [nextCut, firstCutOfIter, h1, h2, ↓reduceIte] at hnc
                  split_ifs at hnc <;> cases hnc
                · exact .inr (.inl ⟨i, rfl, by omega, Nat.le_of_not_lt h1⟩)
            | afterP3Store i =>
              simp only [PhaseIterLt] at hilt
              by_cases h2 : i + 1 < cfg.numIters
              · simp only [nextCut, firstCutOfIter, h2, ↓reduceIte] at hnc
                split_ifs at hnc <;> cases hnc
              · exact .inr (.inr ⟨i, rfl, by omega⟩)
            | afterP1Load _ | afterP1Store _ | beforeB1Wait _ | afterB1Wait _
            | afterP2Load _ | afterP2Carry _ | afterP2Store _ | beforeB2Wait _ | afterP3Carry _ =>
              simp only [nextCut] at hnc; (try split_ifs at hnc) <;> cases hnc
          let ph' : Nat → Option LanePhase := Function.update phase t none
          have hpwEq : ∀ r, passedWait cfg r (ph' t) ↔ passedWait cfg r (phase t) := by
            intro r
            simp only [ph', Function.update_self, hph]
            rcases hfinCases with ⟨rfl, h0⟩ | ⟨i, rfl, hi, _⟩ | ⟨i, rfl, hi⟩ <;>
              simp [passedWait] <;> omega
          have harrMono : ∀ k, optArrivals cfg (phase k) ≤ optArrivals cfg (ph' k) := by
            intro k; by_cases hk : k = t
            · subst hk; simp [ph', hph, optArrivals, harrFin]
            · simp [ph', Function.update_of_ne hk]
          refine ⟨ph', ⟨hstruct', ?_, ?_, ?_, ?_, ?_, ?_⟩, t, ht,
            fun t' hne => ⟨Function.update_of_ne hne _ _, Function.update_of_ne (by intro h; cases h; exact hne rfl) _ _⟩,
            .inr (.inl ⟨p, hph, Function.update_self _ _ _, by simp [Function.update_self, hnx, Next.cursor]⟩)⟩
          · intro t' ht'
            by_cases hteq : t' = t
            · subst hteq
              refine ⟨?_, by simp [ph', Function.update_self, hnx, Next.cursor]⟩
              rw [htr]; simp [ph', Function.update_self, optArrivals, ← harrFin]; exact hlane.1
            · simp only [ph', Function.update_of_ne hteq]
              exact laneExecInv_sameLocal_other
                (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
                (by rw [htr]) (hloc' _ (thread_ne_of_ne hteq)) (inv.laneOk t' ht')
          · intro t₁ ht₁ t₂ ht₂ r hpw
            by_cases h1 : t₁ = t
            · subst h1
              have hpwOld := (hpwEq r).mp hpw
              exact le_trans (inv.roundSync t₁ ht₁ t₂ ht₂ r hpwOld) (harrMono t₂)
            · simp only [ph', Function.update_of_ne h1] at hpw
              exact le_trans (inv.roundSync t₁ ht₁ t₂ ht₂ r hpw) (harrMono t₂)
          · intro j hj; rw [hcell']; exact inv.outsMem j hj
          · intro k hk hp1 hnp2
            have hiLt := tile_div_lt_numIters hk
            rw [hcell']
            apply inv.psumP1 k hk
            · by_cases heq : k % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k * 32) - 1) = t
              · rw [heq, hph]
                rcases hfinCases with ⟨_, h0⟩ | ⟨i, rfl, hi, _⟩ | ⟨i, rfl, hi⟩
                · exact absurd hiLt (by rw [h0]; exact Nat.not_lt_zero _)
                · simp [passedP1Store, LanePhase.rank]; omega
                · simp [passedP1Store, LanePhase.rank]; omega
              · simpa [ph', Function.update_of_ne heq] using hp1
            · by_cases heq : k % cfg.numWarps = t
              · rw [heq] at hnp2; simp only [ph', Function.update_self, passedP2Store] at hnp2
                exact False.elim (hnp2 trivial)
              · simpa [ph', Function.update_of_ne heq] using hnp2
          · intro k hk hp2
            have hiLt := tile_div_lt_numIters hk
            rw [hcell']
            apply inv.psumP2 k hk
            by_cases heq : k % cfg.numWarps = t
            · rw [heq, hph]
              rcases hfinCases with ⟨_, h0⟩ | ⟨i, rfl, hi, _⟩ | ⟨i, rfl, hi⟩
              · exact absurd hiLt (by rw [h0]; exact Nat.not_lt_zero _)
              · simp [passedP2Store, LanePhase.rank]; omega
              · simp [passedP2Store, LanePhase.rank]; omega
            · simpa [ph', Function.update_of_ne heq] using hp2
          · intro j hj hp3
            have hwtLt := split_tile_lt_totalTiles hj
            have hiLt := tile_div_lt_numIters hwtLt
            rw [hcell']
            apply inv.locMem j hj
            by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
            · rw [heq, hph]
              rcases hfinCases with ⟨_, h0⟩ | ⟨i, rfl, hi, hge⟩ | ⟨i, rfl, hi⟩
              · exact absurd hiLt (by rw [h0]; exact Nat.not_lt_zero _)
              · have hwEq : t / 32 = j / 32 % cfg.numWarps := by omega
                have hlEq : t % 32 = j % 32 := by omega
                have hiNe : j / 32 / cfg.numWarps ≠ i := by
                  intro hEq
                  have hwtEq : i * cfg.numWarps + t / 32 = j / 32 := by
                    rw [hwEq, ← hEq]; exact div_mul_add_mod_right (j / 32) cfg.numWarps
                  rw [hwtEq, hlEq] at hge
                  have hlt : j % 32 < min 32 (cfg.nsplits - j / 32 * 32) := by omega
                  omega
                simp [passedP3Store, LanePhase.rank]; omega
              · simp [passedP3Store, LanePhase.rank]; omega
            · simpa [ph', Function.update_of_ne heq] using hp3
        | emit grp nextPh ls? =>
          rw [hnc] at hpost
          obtain ⟨rest, hcn, hresInv⟩ := hpost
          have h1 : (agentProgramLocal (cfg.laneArgs oracle t)).next sc.cursor s.mem =
              .emitGroup (grp.head.emission (.thread cfg.cta 0 t))
                (grp.tail.map (·.emission (.thread cfg.cta 0 t))) (rest.resume grp) := by
            unfold agentProgramLocal; dsimp only
            rw [hprepLoc]
            simp [hcn, ScanConfig.laneArgs, opt_bind_some, opt_bind_some']
          have hnx := scanLaneProgram_next_emitGroup ht hown' h1
          have hgtail : grp.tail = [] := by
            cases p <;> simp only [nextCut, firstCutOfIter] at hnc <;>
              (try split_ifs at hnc) <;> cases hnc <;> rfl
          refine ⟨phase, ⟨hstruct', ?_, inv.roundSync,
            fun j hj => by rw [hcell']; exact inv.outsMem j hj,
            fun k hk hp1 hnp2 => by rw [hcell']; exact inv.psumP1 k hk hp1 hnp2,
            fun k hk hp2 => by rw [hcell']; exact inv.psumP2 k hk hp2,
            fun j hj hp3 => by rw [hcell']; exact inv.locMem j hj hp3⟩,
            t, ht,
            fun t' hne => ⟨rfl, Function.update_of_ne (by intro h; cases h; exact hne rfl) _ _⟩,
            .inl ⟨rfl, ⟨sc, atPC⟩, ⟨_, _, _, by
              dsimp only
              simp only [Function.update_self, scanLanesLaunch, hnx, hgtail, List.map_nil, Next.cursor]; rfl⟩⟩⟩
          intro t' ht'
          by_cases hteq : t' = t
          · subst hteq
            refine ⟨by rw [htr, hph]; exact hlane.1, ?_⟩
            rw [hph]; right
            refine ⟨grp, nextPh, ls?, _, hnc, ?_,
              by dsimp only; simp only [Function.update_self, scanLanesLaunch, hnx, hgtail, List.map_nil, Next.cursor]; rfl,
              fun _ => rfl, ?_⟩
            · intro i' hcases
              rcases hcases with rfl | rfl
              · exact ⟨hinvP.regs.2.1, fun _ => Nat.lt_of_lt_of_le hinvP.regs.2.2.1 (Nat.min_le_left _ _)⟩
              · exact ⟨hinvP.regs.2.2.1, fun h => by cases h⟩
            · dsimp only
              have hv' : mem.view (.thread cfg.cta 0 t') = cut.evaluated.state := hview'
              cases ls? <;> simpa [hv'] using hresInv
          · exact laneExecInv_sameLocal_other
              (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
              (by rw [htr]) (hloc' _ (thread_ne_of_ne hteq)) (inv.laneOk t' ht')
      · rw [atPC] at hpc'; cases hpc'
  | @fire a hd tl k final vals atPC owned events =>
    obtain ⟨t, ht, rfl⟩ := inv.struct.onlyScanPc a (by simp [atPC])
    have hlane := inv.laneOk t ht
    cases hph : phase t with
    | none => rw [hph] at hlane; rw [hlane.2] at atPC; cases atPC
    | some p =>
      rw [hph] at hlane
      rcases hlane.2 with ⟨_, hpc', _, _⟩ | ⟨grp, nextPh, ls?, k', hnc, hp2w0, hpc', hownK, hinvK⟩
      · rw [atPC] at hpc'; cases hpc'
      · rw [atPC] at hpc'; cases hpc'
        cases events with
        | @cons _ _ mem' pend' v' _ _ _ hacc hav hord hfire hrest =>
          cases hrest
          have htr : ({
              mem := mem'
              history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))]
              pending := pend'
              pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } : Config ScanCursor).trace =
              s.trace ++ [((grp.head.emission (.thread cfg.cta 0 t)).actor, (grp.head.emission (.thread cfg.cta 0 t)).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          let ph' : Nat → Option LanePhase := Function.update phase t (some nextPh)
          have hrankLt := nextCut_rank_lt cfg x t p grp nextPh ls? hnc
          suffices hEx : ExecInvAt cfg x oracle reach cells
              { mem := mem'
                history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))]
                pending := pend'
                pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } ph' by
            exact ⟨ph', hEx, t, ht,
              fun t' hne => ⟨Function.update_of_ne hne _ _, Function.update_of_ne (by intro h; cases h; exact hne rfl) _ _⟩,
              .inr (.inr ⟨p, nextPh, hph, Function.update_self _ _ _, hrankLt,
                ⟨_, _, _, atPC⟩, ⟨k [v'], Function.update_self _ _ _⟩⟩)⟩
          have hStepCommon :
              (∀ addr val id, grp = loadSiteGroup id addr → ls? = some (addr, val) →
                s.mem.cell addr = .of .int val →
                (∀ r, passedWait cfg r (some nextPh) → passedWait cfg r (some p)) →
                (∀ i, passedP1Store i (some nextPh) → passedP1Store i (some p)) →
                (∀ i, passedP2Store i (some nextPh) → passedP2Store i (some p)) →
                (∀ i, passedP3Store i (some nextPh) → passedP3Store i (some p)) →
                nextPh.arrivals = p.arrivals →
                ExecInvAt cfg x oracle reach cells
                  { mem := mem', history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
                    pending := pend', pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } ph') ∧
              (∀ addr val id, grp = storeSiteGroup id addr val → ls? = none →
                (∀ j < cfg.nsplits, cfg.outsAddr j ≠ addr) →
                (∀ r, passedWait cfg r (some nextPh) → passedWait cfg r (some p)) →
                nextPh.arrivals = p.arrivals →
                (∀ k' < cfg.totalTiles,
                  passedP1Store (k' / cfg.numWarps) (ph' ((k' % cfg.numWarps) * 32 + (min 32 (cfg.nsplits - k' * 32) - 1))) →
                  ¬ passedP2Store (k' / cfg.numWarps) (ph' (k' % cfg.numWarps)) →
                  (cells.put s.mem addr (.of .int val)).cell (cfg.psumAddr k') = .of .int (tileSum cfg.nsplits x k')) →
                (∀ k' < cfg.totalTiles,
                  passedP2Store (k' / cfg.numWarps) (ph' (k' % cfg.numWarps)) →
                  (cells.put s.mem addr (.of .int val)).cell (cfg.psumAddr k') = .of .int (cumTilePrefix cfg.nsplits x k')) →
                (∀ j < cfg.nsplits,
                  passedP3Store (j / 32 / cfg.numWarps) (ph' ((j / 32 % cfg.numWarps) * 32 + j % 32)) →
                  (cells.put s.mem addr (.of .int val)).cell (cfg.locAddr j) = .of .int (Route.exclScan x j : Int)) →
                ExecInvAt cfg x oracle reach cells
                  { mem := mem', history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
                    pending := pend', pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } ph') ∧
              (grp = syncArrGroup cfg → ls? = none → nextPh.arrivals = p.arrivals + 1 →
                (∀ r, passedWait cfg r (some nextPh) → passedWait cfg r (some p)) →
                (∀ k' < cfg.totalTiles,
                  passedP1Store (k' / cfg.numWarps) (ph' ((k' % cfg.numWarps) * 32 + (min 32 (cfg.nsplits - k' * 32) - 1))) →
                  ¬ passedP2Store (k' / cfg.numWarps) (ph' (k' % cfg.numWarps)) →
                  s.mem.cell (cfg.psumAddr k') = .of .int (tileSum cfg.nsplits x k')) →
                (∀ k' < cfg.totalTiles,
                  passedP2Store (k' / cfg.numWarps) (ph' (k' % cfg.numWarps)) →
                  s.mem.cell (cfg.psumAddr k') = .of .int (cumTilePrefix cfg.nsplits x k')) →
                (∀ j < cfg.nsplits,
                  passedP3Store (j / 32 / cfg.numWarps) (ph' ((j / 32 % cfg.numWarps) * 32 + j % 32)) →
                  s.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan x j : Int)) →
                ExecInvAt cfg x oracle reach cells
                  { mem := mem', history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
                    pending := pend', pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } ph') ∧
              (∀ r, 0 < r → grp = syncWaitGroup cfg r → ls? = none → nextPh.arrivals = p.arrivals →
                (∀ r', passedWait cfg r' (some nextPh) → r' ≤ r) →
                (∀ i', passedP1Store i' (some nextPh) → passedP1Store i' (some p)) →
                (∀ i', passedP2Store i' (some nextPh) → passedP2Store i' (some p)) →
                (∀ i', passedP3Store i' (some nextPh) → passedP3Store i' (some p)) →
                ExecInvAt cfg x oracle reach cells
                  { mem := mem', history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
                    pending := pend', pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } ph') := by
            refine ⟨?_, ?_, ?_, ?_⟩
            · intro addr val id hgrp hls hcell hpw hp1 hp2 hp3 harr
              subst hgrp; subst hls; cases hfire
              have harrTr : ∀ t', laneArr cfg (s.trace ++ [(.thread cfg.cta 0 t, .access .load addr (.atomic .gpu .relaxed))]) t' =
                  laneArr cfg s.trace t' := fun t' => by simp [laneArr, trace_arrivals_append_single, Event.bump?]
              refine ⟨hstruct', ?_, ?_, inv.outsMem, ?_, ?_, ?_⟩
              · intro t' ht'
                by_cases hteq : t' = t
                · cases hteq
                  refine ⟨by rw [htr]; simp only [loadSiteGroup, SiteEvent.emission] at *; rw [harrTr]; simp [ph', Function.update_self, optArrivals, harr, hlane.1], ?_⟩
                  simp only [ph', Function.update_self]
                  exact .inl ⟨k [some (.of .int val)], by simp [Function.update_self, hcell], hownK _, hinvK⟩
                · simp only [ph', Function.update_of_ne hteq]
                  exact laneExecInv_sameLocal_other
                    (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
                    (by rw [htr]; simp only [loadSiteGroup, SiteEvent.emission]; exact harrTr t')
                    (by cases s.mem.view (.thread cfg.cta 0 t'); rfl) (inv.laneOk t' ht')
              · intro t₁ ht₁ t₂ ht₂ r hpw'
                have harrEq : optArrivals cfg (ph' t₂) = optArrivals cfg (phase t₂) := by
                  by_cases h2 : t₂ = t
                  · subst h2; simp [ph', hph, optArrivals, harr]
                  · simp [ph', Function.update_of_ne h2]
                rw [harrEq]
                by_cases h1 : t₁ = t
                · subst h1; simp only [ph', Function.update_self] at hpw'
                  exact inv.roundSync t₁ ht₁ t₂ ht₂ r (by rw [hph]; exact hpw r hpw')
                · simp only [ph', Function.update_of_ne h1] at hpw'
                  exact inv.roundSync t₁ ht₁ t₂ ht₂ r hpw'
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; exact hp1 _ (by simpa [ph'] using hp1')
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'; simp only [ph', Function.update_self]
                    rw [hph] at h; simp [passedP2Store] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]; exact hp2 _ (by simpa [ph'] using hp2')
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; exact hp3 _ (by simpa [ph'] using hp3')
                · simpa [ph', Function.update_of_ne heq] using hp3'
            · intro addr val id hgrp hls hnotOuts hpw harr hP1 hP2 hLoc
              subst hgrp; subst hls; cases hfire
              have harrTr : ∀ t', laneArr cfg (s.trace ++ [(.thread cfg.cta 0 t, .access .store addr (.atomic .gpu .relaxed))]) t' =
                  laneArr cfg s.trace t' := fun t' => by simp [laneArr, trace_arrivals_append_single, Event.bump?]
              refine ⟨hstruct', ?_, ?_, ?_, hP1, hP2, hLoc⟩
              · intro t' ht'
                by_cases hteq : t' = t
                · cases hteq
                  have hloc := cells.local_frame s.mem addr (.of .int val) (.thread cfg.cta 0 t)
                  have hregs : ((cells.put s.mem addr (.of .int val)).view (.thread cfg.cta 0 t)).regs =
                      (s.mem.view (.thread cfg.cta 0 t)).regs := (congrArg BlockState.regs hloc).symm
                  have hinvN : LaneStateInv cfg x t nextPh (k [none]).cursor
                      ((cells.put s.mem addr (.of .int val)).view (.thread cfg.cta 0 t)) := by
                    have hi := hinvK [none]
                    refine ⟨hi.work, hi.wholeSimt, hi.notInvalid, hi.readLanes, hi.ctaPhase, hi.warpStep, hi.returned, ?_⟩
                    cases nextPh <;> simpa [PhaseRegs, LaneInitRegs, IterRegs, BaseRegs, hregs] using hi.regs
                  refine ⟨by rw [htr]; simp only [storeSiteGroup, SiteEvent.emission] at *; rw [harrTr]; simp [ph', Function.update_self, optArrivals, harr]; exact hlane.1, ?_⟩
                  simp only [ph', Function.update_self]
                  exact .inl ⟨k [none], by simp [Function.update_self], hownK _, hinvN⟩
                · simp only [ph', Function.update_of_ne hteq]
                  exact laneExecInv_sameLocal_other
                    (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
                    (by rw [htr]; simp only [storeSiteGroup, SiteEvent.emission]; exact harrTr t')
                    (cells.local_frame s.mem addr (.of .int val) (.thread cfg.cta 0 t'))
                    (inv.laneOk t' ht')
              · intro t₁ ht₁ t₂ ht₂ r hpw'
                have harrEq : optArrivals cfg (ph' t₂) = optArrivals cfg (phase t₂) := by
                  by_cases h2 : t₂ = t
                  · subst h2; simp [ph', hph, optArrivals, harr]
                  · simp [ph', Function.update_of_ne h2]
                rw [harrEq]
                by_cases h1 : t₁ = t
                · subst h1; simp only [ph', Function.update_self] at hpw'
                  exact inv.roundSync t₁ ht₁ t₂ ht₂ r (by rw [hph]; exact hpw r hpw')
                · simp only [ph', Function.update_of_ne h1] at hpw'
                  exact inv.roundSync t₁ ht₁ t₂ ht₂ r hpw'
              · intro j hj
                dsimp only [scanLanesLaunch]
                rw [cells.read_other _ _ _ _ (hnotOuts j hj)]
                exact inv.outsMem j hj
            · intro hgrp hls harr hpw hP1 hP2 hLoc
              subst hgrp; subst hls; cases hfire
              have harrTr : ∀ t', laneArr cfg (s.trace ++ [(.thread cfg.cta 0 t, .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩)]) t' =
                  laneArr cfg s.trace t' + (if t' = t then 1 else 0) := fun t' => by
                simp only [laneArr, trace_arrivals_append_single, Event.bump?, Option.map_some]
                by_cases htEq : t' = t
                · subst htEq; simp
                · simp [htEq, Ne.symm htEq]
              refine ⟨hstruct', ?_, ?_, inv.outsMem, hP1, hP2, hLoc⟩
              · intro t' ht'
                by_cases hteq : t' = t
                · cases hteq
                  refine ⟨?_, ?_⟩
                  · rw [htr]; simp only [syncArrGroup, SiteEvent.emission] at *; rw [harrTr]; simp [ph', Function.update_self, optArrivals, harr, hlane.1]
                  · simp only [ph', Function.update_self]
                    exact .inl ⟨k [none], by simp [Function.update_self, ScanConfig.barCounter], hownK _, hinvK _⟩
                · simp only [ph', Function.update_of_ne hteq]
                  exact laneExecInv_sameLocal_other
                    (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
                    (by rw [htr]; simp only [syncArrGroup, SiteEvent.emission]; rw [harrTr]; simp [hteq])
                    (by cases s.mem.view (.thread cfg.cta 0 t'); rfl) (inv.laneOk t' ht')
              · intro t₁ ht₁ t₂ ht₂ r hpw'
                have harrMono : optArrivals cfg (phase t₂) ≤ optArrivals cfg (ph' t₂) := by
                  by_cases h2 : t₂ = t
                  · subst h2; simp [ph', hph, optArrivals, harr]
                  · simp [ph', Function.update_of_ne h2]
                by_cases h1 : t₁ = t
                · subst h1; simp only [ph', Function.update_self] at hpw'
                  exact le_trans (inv.roundSync t₁ ht₁ t₂ ht₂ r (by rw [hph]; exact hpw r hpw')) harrMono
                · simp only [ph', Function.update_of_ne h1] at hpw'
                  exact le_trans (inv.roundSync t₁ ht₁ t₂ ht₂ r hpw') harrMono
            · intro r hrPos hgrp hls harr hpwBound hp1 hp2 hp3
              subst hgrp; subst hls
              cases hfire with
              | wait _ _ _ _ _ old hread henab =>
                have hsumGe : r * cfg.threadCount ≤ ∑ t' ∈ Finset.range cfg.threadCount, optArrivals cfg (phase t') := by
                  simp only [Machine.count?, ScanConfig.barCounter, Option.some.injEq] at hread
                  subst hread
                  have hcv := counter_value_eq_sum_arrivals inv.struct
                  simp only [ScanConfig.barCounter] at hcv
                  rw [hcv] at henab
                  have hcongr : ∑ t' ∈ Finset.range cfg.threadCount, laneArr cfg s.trace t' =
                      ∑ t' ∈ Finset.range cfg.threadCount, optArrivals cfg (phase t') :=
                    Finset.sum_congr rfl fun t' ht' => (inv.laneOk t' (Finset.mem_range.mp ht')).1
                  rw [← hcongr]; exact henab
                have hallGe : ∀ t₂ < cfg.threadCount, r ≤ optArrivals cfg (phase t₂) := by
                  by_cases hex : ∃ t₀ < cfg.threadCount, passedWait cfg r (phase t₀)
                  · obtain ⟨t₀, ht₀, hpw₀⟩ := hex
                    exact fun t₂ ht₂ => inv.roundSync t₀ ht₀ t₂ ht₂ r hpw₀
                  · apply pigeonhole_eq_of_sum_ge _ hsumGe
                    intro t' ht'
                    exact optArrivals_le_of_not_passedWait (fun h => hex ⟨t', ht', h⟩)
                have harrTr : ∀ t', laneArr cfg (s.trace ++ [(.thread cfg.cta 0 t, .wait cfg.barCounter .ge (r * cfg.threadCount) (.atomic .cta .acquire))]) t' =
                    laneArr cfg s.trace t' := fun t' => by simp [laneArr, trace_arrivals_append_single, Event.bump?]
                refine ⟨hstruct', ?_, ?_, inv.outsMem, ?_, ?_, ?_⟩
                · intro t' ht'
                  by_cases hteq : t' = t
                  · cases hteq
                    refine ⟨by rw [htr]; simp only [syncWaitGroup, SiteEvent.emission] at *; rw [harrTr]; simp [ph', Function.update_self, optArrivals, harr]; exact hlane.1, ?_⟩
                    simp only [ph', Function.update_self]
                    exact .inl ⟨k [none], by simp [Function.update_self, ScanConfig.barCounter], hownK _, hinvK _⟩
                  · simp only [ph', Function.update_of_ne hteq]
                    exact laneExecInv_sameLocal_other
                      (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
                      (by rw [htr]; simp only [syncWaitGroup, SiteEvent.emission]; exact harrTr t')
                      (by cases s.mem.view (.thread cfg.cta 0 t'); rfl) (inv.laneOk t' ht')
                · intro t₁ ht₁ t₂ ht₂ r' hpw'
                  have harrEq : optArrivals cfg (ph' t₂) = optArrivals cfg (phase t₂) := by
                    by_cases h2 : t₂ = t
                    · subst h2; simp [ph', hph, optArrivals, harr]
                    · simp [ph', Function.update_of_ne h2]
                  rw [harrEq]
                  by_cases h1 : t₁ = t
                  · subst h1; simp only [ph', Function.update_self] at hpw'
                    exact le_trans (hpwBound r' hpw') (hallGe t₂ ht₂)
                  · simp only [ph', Function.update_of_ne h1] at hpw'
                    exact inv.roundSync t₁ ht₁ t₂ ht₂ r' hpw'
                · intro k' hk' hp1' hnp2'
                  apply inv.psumP1 k' hk'
                  · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                    · rw [heq] at hp1' ⊢; rw [hph]; exact hp1 _ (by simpa [ph'] using hp1')
                    · simpa [ph', Function.update_of_ne heq] using hp1'
                  · by_cases heq : k' % cfg.numWarps = t
                    · rw [heq] at hnp2' ⊢; intro h; apply hnp2'; simp only [ph', Function.update_self]
                      rw [hph] at h; simp [passedP2Store] at h ⊢; omega
                    · simpa [ph', Function.update_of_ne heq] using hnp2'
                · intro k' hk' hp2'
                  apply inv.psumP2 k' hk'
                  by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hp2' ⊢; rw [hph]; exact hp2 _ (by simpa [ph'] using hp2')
                  · simpa [ph', Function.update_of_ne heq] using hp2'
                · intro j hj hp3'
                  apply inv.locMem j hj
                  by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                  · rw [heq] at hp3' ⊢; rw [hph]; exact hp3 _ (by simpa [ph'] using hp3')
                  · simpa [ph', Function.update_of_ne heq] using hp3'
          have houts_ne_psum : ∀ j k, cfg.outsAddr j ≠ cfg.psumAddr k := fun j k h =>
            cfg.disjoint_outs_psum (congrArg Addr.region h)
          have houts_ne_loc : ∀ j k, cfg.outsAddr j ≠ cfg.locAddr k := fun j k h =>
            cfg.disjoint_outs_loc (congrArg Addr.region h)
          have hpsum_ne_loc : ∀ j k, cfg.psumAddr j ≠ cfg.locAddr k := fun j k h =>
            cfg.disjoint_psum_loc (congrArg Addr.region h)
          have hWpos := cfg.warpsPos
          have hWle := cfg.warpsLe
          have hwLt : t / 32 < cfg.numWarps := by have : t < cfg.numWarps * 32 := ht; omega
          have hlLt : t % 32 < 32 := Nat.mod_lt t (by decide)
          have hFirstIter : ∀ i,
              (∀ r, r ≤ 2 * i → passedWait cfg r (some p)) →
              (∀ i', i' < i → passedP1Store i' (some p)) →
              (∀ i', i' < i → passedP2Store i' (some p)) →
              (∀ j < cfg.nsplits, j / 32 % cfg.numWarps * 32 + j % 32 = t →
                j / 32 / cfg.numWarps < i → passedP3Store (j / 32 / cfg.numWarps) (some p)) →
              p.arrivals = 2 * i →
              firstCutOfIter cfg x t i = .emit grp nextPh ls? →
              ExecInvAt cfg x oracle reach cells
                { mem := mem', history := s.history ++ [.issued (.thread cfg.cta 0 t) (grp.head.emission (.thread cfg.cta 0 t))],
                  pending := pend', pc := Function.update s.pc (.thread cfg.cta 0 t) (some (.ready (k [v']))) } ph' := by
            intro i hpwI hp1I hp2I hp3I harrI hfc
            simp only [firstCutOfIter] at hfc
            split_ifs at hfc with hi hlvl
            · cases hfc; cases hfire
              have hcell := inv.outsMem ((i * cfg.numWarps + t / 32) * 32 + t % 32) (by omega)
              have harrTr : ∀ t', laneArr cfg (s.trace ++ [(.thread cfg.cta 0 t, .access .load (cfg.outsAddr ((i * cfg.numWarps + t / 32) * 32 + t % 32)) (.atomic .gpu .relaxed))]) t' =
                  laneArr cfg s.trace t' := fun t' => by simp [laneArr, trace_arrivals_append_single, Event.bump?]
              refine ⟨hstruct', ?_, ?_, inv.outsMem, ?_, ?_, ?_⟩
              · intro t' ht'
                by_cases hteq : t' = t
                · cases hteq
                  refine ⟨by rw [htr]; simp only [loadSiteGroup, SiteEvent.emission] at *; rw [harrTr]; simp [ph', Function.update_self, optArrivals, LanePhase.arrivals, ← harrI, hlane.1], ?_⟩
                  simp only [ph', Function.update_self]
                  exact .inl ⟨k [some (.of .int (x ((i * cfg.numWarps + t / 32) * 32 + t % 32) : Int))],
                    by simp [Function.update_self, hcell], hownK _, hinvK⟩
                · simp only [ph', Function.update_of_ne hteq]
                  exact laneExecInv_sameLocal_other
                    (Function.update_of_ne (thread_ne_of_ne hteq) _ _)
                    (by rw [htr]; simp only [loadSiteGroup, SiteEvent.emission]; exact harrTr t')
                    (by cases s.mem.view (.thread cfg.cta 0 t'); rfl) (inv.laneOk t' ht')
              · intro t₁ ht₁ t₂ ht₂ r hpw'
                have harrEq : optArrivals cfg (ph' t₂) = optArrivals cfg (phase t₂) := by
                  by_cases h2 : t₂ = t
                  · subst h2; simp only [ph', Function.update_self, hph, optArrivals]; rw [harrI]; rfl
                  · simp [ph', Function.update_of_ne h2]
                rw [harrEq]
                by_cases h1 : t₁ = t
                · subst h1; simp only [ph', Function.update_self, passedWait] at hpw'
                  exact inv.roundSync t₁ ht₁ t₂ ht₂ r (by rw [hph]; exact hpwI r hpw')
                · simp only [ph', Function.update_of_ne h1] at hpw'
                  exact inv.roundSync t₁ ht₁ t₂ ht₂ r hpw'
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]
                    exact hp1I _ (by simp [ph', passedP1Store, LanePhase.rank] at hp1'; omega)
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'; simp only [ph', Function.update_self]
                    rw [hph] at h; simp [passedP2Store] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]
                  exact hp2I _ (by simp [ph', passedP2Store, LanePhase.rank] at hp2'; omega)
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]
                  exact hp3I j hj heq (by simp [ph', passedP3Store, LanePhase.rank] at hp3'; omega)
                · simpa [ph', Function.update_of_ne heq] using hp3'
            · cases hfc
              apply hStepCommon.2.2.1 rfl rfl (by rw [harrI]; rfl)
              · intro r hr; exact hpwI r (by simpa [passedWait] using hr)
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]
                    have hneI : k' / cfg.numWarps ≠ i := by
                      intro hEq
                      have hwEq : t / 32 = k' % cfg.numWarps := by omega
                      have hlEq : t % 32 = min 32 (cfg.nsplits - k' * 32) - 1 := by omega
                      have hkEq : i * cfg.numWarps + t / 32 = k' := by rw [← hEq, hwEq]; exact div_mul_add_mod_right k' cfg.numWarps
                      have hkLt : k' * 32 < cfg.nsplits := by
                        have : k' < (cfg.nsplits + 32 - 1) / 32 := hk'; omega
                      rw [hkEq] at hlvl; omega
                    simp only [ph', Function.update_self, passedP1Store, LanePhase.rank] at hp1'
                    exact hp1I _ (by omega)
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'; simp only [ph', Function.update_self]
                    rw [hph] at h; simp [passedP2Store] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]; exact hp2I _ (by simp [ph', passedP2Store, LanePhase.rank] at hp2'; omega)
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]
                  exact hp3I j hj heq (by simp [ph', passedP3Store, LanePhase.rank] at hp3'; omega)
                · simpa [ph', Function.update_of_ne heq] using hp3'
          cases p with
          | beforePrelude =>
            exact hFirstIter 0 (fun r hr => by simp [passedWait]; omega)
              (fun _ hi' => absurd hi' (Nat.not_lt_zero _))
              (fun _ hi' => absurd hi' (Nat.not_lt_zero _))
              (fun _ _ _ hi' => absurd hi' (Nat.not_lt_zero _)) rfl hnc
          | afterP1Load i =>
            simp only [nextCut] at hnc
            split_ifs at hnc with hlast
            · cases hnc
              let wtid := i * cfg.numWarps + t / 32
              apply hStepCommon.2.1 _ _ _ rfl rfl (fun j _ => houts_ne_psum j wtid)
                (fun r hr => hr) rfl
              · intro k' hk' hp1' hnp2'
                by_cases hkw : k' = wtid
                · subst hkw; rw [cells.read_same]
                · rw [cells.read_other _ _ _ _ (fun h => hkw (congrArg Addr.offset h))]
                  apply inv.psumP1 k' hk'
                  · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                    · rw [heq] at hp1' ⊢; rw [hph]
                      have hneI : k' / cfg.numWarps ≠ i := by
                        intro hEq
                        have hwEq : t / 32 = k' % cfg.numWarps := by omega
                        exact hkw (by dsimp only [wtid]; rw [← hEq, hwEq]; exact (div_mul_add_mod_right k' cfg.numWarps).symm)
                      simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                    · simpa [ph', Function.update_of_ne heq] using hp1'
                  · by_cases heq : k' % cfg.numWarps = t
                    · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                      rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                    · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                have hne : k' ≠ wtid := by
                  intro hEq; subst hEq
                  have hiEq : wtid / cfg.numWarps = i := by
                    have := mul_add_div_right hWpos i (t / 32); rw [Nat.div_eq_of_lt hwLt] at this; omega
                  have hwEq : wtid % cfg.numWarps = t / 32 := by
                    rw [mul_add_mod_right]; exact Nat.mod_eq_of_lt hwLt
                  rw [hiEq, hwEq] at hp2'
                  have hpw2 : passedWait cfg (2 * i + 1) (phase (t / 32)) := by
                    by_cases htw : t / 32 = t
                    · rw [htw] at hp2' ⊢; simp [ph', passedP2Store, LanePhase.rank] at hp2'
                    · dsimp only [ph'] at hp2'; rw [Function.update_of_ne htw] at hp2'
                      cases hpw' : phase (t / 32) with
                      | none =>
                        have hiLt : i < cfg.numIters := by
                          have := tile_div_lt_numIters hk'; rw [hiEq] at this; exact this
                        simp [passedWait]; omega
                      | some q =>
                        rw [hpw'] at hp2'; cases q <;> simp [passedP2Store, LanePhase.rank, passedWait] at hp2' ⊢ <;> omega
                  have hge := inv.roundSync (t / 32) (by omega) t ht (2 * i + 1) hpw2
                  rw [hph] at hge; simp [optArrivals, LanePhase.arrivals] at hge
                rw [cells.read_other _ _ _ _ (fun h => hne (congrArg Addr.offset h))]
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]; simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                rw [cells.read_other _ _ _ _ (Ne.symm (hpsum_ne_loc wtid j))]
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
            · cases hnc
              apply hStepCommon.2.2.1 rfl rfl rfl (fun r hr => hr)
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]
                    have hneI : k' / cfg.numWarps ≠ i := by
                      intro hEq
                      have hwEq : t / 32 = k' % cfg.numWarps := by omega
                      have hlEq : t % 32 = min 32 (cfg.nsplits - k' * 32) - 1 := by omega
                      have hkEq : i * cfg.numWarps + t / 32 = k' := by rw [← hEq, hwEq]; exact div_mul_add_mod_right k' cfg.numWarps
                      rw [hkEq] at hlast; exact hlast hlEq
                    simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]; simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
          | afterP1Store i =>
            simp only [nextCut] at hnc; cases hnc
            apply hStepCommon.2.2.1 rfl rfl rfl (fun r hr => hr)
            · intro k' hk' hp1' hnp2'
              apply inv.psumP1 k' hk'
              · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp1'
              · by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                  rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hnp2'
            · intro k' hk' hp2'
              apply inv.psumP2 k' hk'
              by_cases heq : k' % cfg.numWarps = t
              · rw [heq] at hp2' ⊢; rw [hph]; simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
              · simpa [ph', Function.update_of_ne heq] using hp2'
            · intro j hj hp3'
              apply inv.locMem j hj
              by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
              · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
              · simpa [ph', Function.update_of_ne heq] using hp3'
          | beforeB1Wait i =>
            simp only [nextCut] at hnc; cases hnc
            apply hStepCommon.2.2.2 (2 * i + 1) (by omega) rfl rfl rfl
              (fun r' hr' => hr')
              (fun i' hi' => by simp [passedP1Store, LanePhase.rank] at hi' ⊢; omega)
              (fun i' hi' => by simp [passedP2Store, LanePhase.rank] at hi' ⊢; omega)
              (fun i' hi' => by simp [passedP3Store, LanePhase.rank] at hi' ⊢; omega)
          | afterB1Wait i =>
            simp only [nextCut] at hnc
            split_ifs at hnc with hw0 hlnt hiPos
            · cases hnc
              have hkLt : i * cfg.numWarps + t % 32 < cfg.totalTiles := by omega
              have htiEq : (i * cfg.numWarps + t % 32) / cfg.numWarps = i := by
                have := mul_add_div_right hWpos i (t % 32); rw [Nat.div_eq_of_lt (by omega : t % 32 < cfg.numWarps)] at this; omega
              have htwEq : (i * cfg.numWarps + t % 32) % cfg.numWarps = t % 32 := by
                rw [mul_add_mod_right]; exact Nat.mod_eq_of_lt (by omega)
              have htEq : t % 32 = t := by omega
              have hlastLt : (t % 32) * 32 + (min 32 (cfg.nsplits - (i * cfg.numWarps + t % 32) * 32) - 1) < cfg.threadCount := by
                show _ < cfg.numWarps * 32; omega
              have hgeArr := inv.roundSync t ht _ hlastLt (2 * i + 1) (by rw [hph]; simp [passedWait])
              have hcell : s.mem.cell (cfg.psumAddr (i * cfg.numWarps + t % 32)) =
                  .of .int (tileSum cfg.nsplits x (i * cfg.numWarps + t % 32)) := by
                have hp := inv.psumP1 (i * cfg.numWarps + t % 32) hkLt
                rw [htiEq, htwEq] at hp
                rw [htEq] at hp ⊢
                apply hp (passedP1Store_of_arr (by simpa [htEq] using hgeArr))
                rw [hph]; simp [passedP2Store, LanePhase.rank]
              apply hStepCommon.1 _ _ _ rfl rfl hcell
                (fun r hr => hr)
                (fun i' hi' => by simp [passedP1Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP2Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP3Store, LanePhase.rank] at hi' ⊢; omega) rfl
            · cases hnc
              have hiLt : i < cfg.numIters := hinvK.regs.1
              have hkLt : i * cfg.numWarps - 1 < cfg.totalTiles := by
                have h1' : i + 1 ≤ (cfg.totalTiles + cfg.numWarps - 1) / cfg.numWarps := hiLt
                have hmul := (Nat.le_div_iff_mul_le hWpos).mp h1'
                rw [Nat.add_mul, Nat.one_mul] at hmul; omega
              have hkm : i * cfg.numWarps - 1 = (i - 1) * cfg.numWarps + (cfg.numWarps - 1) := by
                cases i with | zero => omega | succ i' => simp [Nat.succ_mul]; omega
              have htiEq : (i * cfg.numWarps - 1) / cfg.numWarps = i - 1 := by
                rw [hkm, mul_add_div_right hWpos, Nat.div_eq_of_lt (by omega)]; omega
              have htwEq : (i * cfg.numWarps - 1) % cfg.numWarps = cfg.numWarps - 1 := by
                rw [hkm, mul_add_mod_right, Nat.mod_eq_of_lt (by omega)]
              have hgeArr := inv.roundSync t ht (cfg.numWarps - 1) (by show _ < cfg.numWarps * 32; omega)
                (2 * (i - 1) + 2) (by rw [hph]; simp [passedWait]; omega)
              have hcell : s.mem.cell (cfg.psumAddr (i * cfg.numWarps - 1)) =
                  .of .int (cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)) := by
                have hp := inv.psumP2 (i * cfg.numWarps - 1) hkLt
                rw [htiEq, htwEq] at hp
                exact hp (passedP2Store_of_arr hgeArr)
              apply hStepCommon.1 _ _ _ rfl rfl hcell
                (fun r hr => hr)
                (fun i' hi' => by simp [passedP1Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP2Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP3Store, LanePhase.rank] at hi' ⊢; omega) rfl
            · cases hnc
              apply hStepCommon.2.2.1 rfl rfl (by simp [LanePhase.arrivals]) (fun r hr => hr)
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]
                  have hneI : k' / cfg.numWarps ≠ i := by
                    intro hEq
                    have hlt : k' % cfg.numWarps < cfg.totalTiles - i * cfg.numWarps := by
                      have hdm := div_mul_add_mod_right k' cfg.numWarps; rw [hEq] at hdm; omega
                    have hlt2 : k' % cfg.numWarps < cfg.numWarps := Nat.mod_lt _ hWpos
                    have : t % 32 = t := by omega
                    omega
                  simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
            · cases hnc
              apply hStepCommon.2.2.1 rfl rfl (by simp [LanePhase.arrivals]) (fun r hr => hr)
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · exfalso; have : k' % cfg.numWarps < cfg.numWarps := Nat.mod_lt _ hWpos; omega
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
          | afterP2Load i =>
            have hw0 : t / 32 = 0 := (hp2w0 i (.inl rfl)).1
            have hltW : t % 32 < cfg.numWarps := (hp2w0 i (.inl rfl)).2 rfl
            have htEq : t % 32 = t := by omega
            simp only [nextCut] at hnc
            split_ifs at hnc with hiPos
            · cases hnc
              have hiLt : i < cfg.numIters := hinvK.regs.1
              have hkLt : i * cfg.numWarps - 1 < cfg.totalTiles := by
                have h1' : i + 1 ≤ (cfg.totalTiles + cfg.numWarps - 1) / cfg.numWarps := hiLt
                have hmul := (Nat.le_div_iff_mul_le hWpos).mp h1'
                rw [Nat.add_mul, Nat.one_mul] at hmul; omega
              have hkm : i * cfg.numWarps - 1 = (i - 1) * cfg.numWarps + (cfg.numWarps - 1) := by
                cases i with | zero => omega | succ i' => simp [Nat.succ_mul]; omega
              have htiEq : (i * cfg.numWarps - 1) / cfg.numWarps = i - 1 := by
                rw [hkm, mul_add_div_right hWpos, Nat.div_eq_of_lt (by omega)]; omega
              have htwEq : (i * cfg.numWarps - 1) % cfg.numWarps = cfg.numWarps - 1 := by
                rw [hkm, mul_add_mod_right, Nat.mod_eq_of_lt (by omega)]
              have hgeArr := inv.roundSync t ht (cfg.numWarps - 1) (by show _ < cfg.numWarps * 32; omega)
                (2 * (i - 1) + 2) (by rw [hph]; simp [passedWait]; omega)
              have hcell : s.mem.cell (cfg.psumAddr (i * cfg.numWarps - 1)) =
                  .of .int (cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)) := by
                have hp := inv.psumP2 (i * cfg.numWarps - 1) hkLt
                rw [htiEq, htwEq] at hp
                exact hp (passedP2Store_of_arr hgeArr)
              apply hStepCommon.1 _ _ _ rfl rfl hcell
                (fun r hr => hr)
                (fun i' hi' => by simp [passedP1Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP2Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP3Store, LanePhase.rank] at hi' ⊢; omega) rfl
            · cases hnc
              let offP := i * cfg.numWarps + t % 32
              apply hStepCommon.2.1 _ _ _ rfl rfl (fun j _ => houts_ne_psum j offP)
                (fun r hr => hr) rfl
              · intro k' hk' hp1' hnp2'
                have hne : k' ≠ offP := by
                  intro hEq; subst hEq
                  have hlt : t % 32 < cfg.numWarps := hltW
                  have hiEq : offP / cfg.numWarps = i := by
                    have := mul_add_div_right hWpos i (t % 32); rw [Nat.div_eq_of_lt hlt] at this; omega
                  have hwEq : offP % cfg.numWarps = t % 32 := by
                    rw [mul_add_mod_right]; exact Nat.mod_eq_of_lt hlt
                  rw [hiEq, hwEq, htEq] at hnp2'
                  exact absurd (by simp [ph', passedP2Store, LanePhase.rank]) hnp2'
                rw [cells.read_other _ _ _ _ (fun h => hne (congrArg Addr.offset h))]
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                by_cases hkw : k' = offP
                · subst hkw; rw [cells.read_same]
                · rw [cells.read_other _ _ _ _ (fun h => hkw (congrArg Addr.offset h))]
                  apply inv.psumP2 k' hk'
                  by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hp2' ⊢; rw [hph]
                    have hneI : k' / cfg.numWarps ≠ i := by
                      intro hEq; apply hkw
                      dsimp only [offP]; rw [← hEq, htEq, ← heq]; exact (div_mul_add_mod_right k' cfg.numWarps).symm
                    simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                rw [cells.read_other _ _ _ _ (Ne.symm (hpsum_ne_loc offP j))]
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
          | afterP2Carry i =>
            have hw0 : t / 32 = 0 := (hp2w0 i (.inr rfl)).1
            have htEq : t % 32 = t := by omega
            simp only [nextCut] at hnc
            split_ifs at hnc with hlnt
            · cases hnc
              let offP := i * cfg.numWarps + t % 32
              apply hStepCommon.2.1 _ _ _ rfl rfl (fun j _ => houts_ne_psum j offP)
                (fun r hr => hr) rfl
              · intro k' hk' hp1' hnp2'
                have hne : k' ≠ offP := by
                  intro hEq; subst hEq
                  have hiEq : offP / cfg.numWarps = i := by
                    have := mul_add_div_right hWpos i (t % 32); rw [Nat.div_eq_of_lt (by omega : t % 32 < cfg.numWarps)] at this; omega
                  have hwEq : offP % cfg.numWarps = t % 32 := by
                    rw [mul_add_mod_right]; exact Nat.mod_eq_of_lt (by omega)
                  rw [hiEq, hwEq, htEq] at hnp2'
                  exact absurd (by simp [ph', passedP2Store, LanePhase.rank]) hnp2'
                rw [cells.read_other _ _ _ _ (fun h => hne (congrArg Addr.offset h))]
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                by_cases hkw : k' = offP
                · subst hkw; rw [cells.read_same]
                · rw [cells.read_other _ _ _ _ (fun h => hkw (congrArg Addr.offset h))]
                  apply inv.psumP2 k' hk'
                  by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hp2' ⊢; rw [hph]
                    have hneI : k' / cfg.numWarps ≠ i := by
                      intro hEq; apply hkw
                      dsimp only [offP]; rw [← hEq, htEq, ← heq]; exact (div_mul_add_mod_right k' cfg.numWarps).symm
                    simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                rw [cells.read_other _ _ _ _ (Ne.symm (hpsum_ne_loc offP j))]
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
            · cases hnc
              apply hStepCommon.2.2.1 rfl rfl (by simp [LanePhase.arrivals]) (fun r hr => hr)
              · intro k' hk' hp1' hnp2'
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]
                  have hneI : k' / cfg.numWarps ≠ i := by
                    intro hEq
                    have hlt : k' % cfg.numWarps < cfg.totalTiles - i * cfg.numWarps := by
                      have hdm := div_mul_add_mod_right k' cfg.numWarps; rw [hEq] at hdm; omega
                    have hlt2 : k' % cfg.numWarps < cfg.numWarps := Nat.mod_lt _ hWpos
                    omega
                  simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
          | afterP2Store i =>
            simp only [nextCut] at hnc; cases hnc
            apply hStepCommon.2.2.1 rfl rfl (by simp [LanePhase.arrivals]) (fun r hr => hr)
            · intro k' hk' hp1' hnp2'
              apply inv.psumP1 k' hk'
              · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp1'
              · by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                  rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hnp2'
            · intro k' hk' hp2'
              apply inv.psumP2 k' hk'
              by_cases heq : k' % cfg.numWarps = t
              · rw [heq] at hp2' ⊢; rw [hph]; simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
              · simpa [ph', Function.update_of_ne heq] using hp2'
            · intro j hj hp3'
              apply inv.locMem j hj
              by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
              · rw [heq] at hp3' ⊢; rw [hph]; simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
              · simpa [ph', Function.update_of_ne heq] using hp3'
          | beforeB2Wait i =>
            simp only [nextCut] at hnc; cases hnc
            apply hStepCommon.2.2.2 (2 * i + 2) (by omega) rfl rfl rfl
              (fun r' hr' => hr')
              (fun i' hi' => by simp [passedP1Store, LanePhase.rank] at hi' ⊢; omega)
              (fun i' hi' => by simp [passedP2Store, LanePhase.rank] at hi' ⊢; omega)
              (fun i' hi' => by simp [passedP3Store, LanePhase.rank] at hi' ⊢; omega)
          | afterB2Wait i =>
            simp only [nextCut] at hnc
            split_ifs at hnc with hlvl hwtPos
            · cases hnc
              let wtid := i * cfg.numWarps + t / 32
              have hwtLt : wtid < cfg.totalTiles := by
                have hts : wtid * 32 < cfg.nsplits := by omega
                have h1 : wtid + 1 ≤ (cfg.nsplits + 32 - 1) / 32 := by
                  rw [Nat.le_div_iff_mul_le (by decide : 0 < 32)]; omega
                exact h1
              have hkLt : wtid - 1 < cfg.totalTiles := by omega
              have hdivLe : (wtid - 1) / cfg.numWarps ≤ i := by
                have h1 : wtid - 1 < (i + 1) * cfg.numWarps := by rw [Nat.succ_mul]; omega
                exact Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hWpos).mpr h1)
              have hgeArr := inv.roundSync t ht ((wtid - 1) % cfg.numWarps)
                (by show _ < cfg.numWarps * 32; have := Nat.mod_lt (wtid - 1) hWpos; omega)
                (2 * ((wtid - 1) / cfg.numWarps) + 2) (by rw [hph]; simp [passedWait]; omega)
              have hcell : s.mem.cell (cfg.psumAddr (wtid - 1)) =
                  .of .int (cumTilePrefix cfg.nsplits x (wtid - 1)) :=
                inv.psumP2 (wtid - 1) hkLt (passedP2Store_of_arr hgeArr)
              apply hStepCommon.1 _ _ _ rfl rfl hcell
                (fun r hr => hr)
                (fun i' hi' => by simp [passedP1Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP2Store, LanePhase.rank] at hi' ⊢; omega)
                (fun i' hi' => by simp [passedP3Store, LanePhase.rank] at hi' ⊢; omega) rfl
            · cases hnc
              let j0 := (i * cfg.numWarps + t / 32) * 32 + t % 32
              apply hStepCommon.2.1 _ _ _ rfl rfl (fun j _ => houts_ne_loc j j0)
                (fun r hr => hr) rfl
              · intro k' hk' hp1' hnp2'
                rw [cells.read_other _ _ _ _ (hpsum_ne_loc k' j0)]
                apply inv.psumP1 k' hk'
                · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                  · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp1'
                · by_cases heq : k' % cfg.numWarps = t
                  · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                    rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hnp2'
              · intro k' hk' hp2'
                rw [cells.read_other _ _ _ _ (hpsum_ne_loc k' j0)]
                apply inv.psumP2 k' hk'
                by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hp2' ⊢; rw [hph]; simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp2'
              · intro j hj hp3'
                by_cases hjEq : j = j0
                · subst hjEq; rw [cells.read_same]
                · rw [cells.read_other _ _ _ _ (fun h => hjEq (congrArg Addr.offset h))]
                  apply inv.locMem j hj
                  by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                  · rw [heq] at hp3' ⊢; rw [hph]
                    have hneI : j / 32 / cfg.numWarps ≠ i := by
                      intro hEq; apply hjEq
                      have hwEq : j / 32 % cfg.numWarps = t / 32 := by omega
                      have hlEq : j % 32 = t % 32 := by omega
                      have hwt : j / 32 = i * cfg.numWarps + t / 32 := by
                        rw [← hEq, ← hwEq]; exact (div_mul_add_mod_right (j / 32) cfg.numWarps).symm
                      dsimp only [j0]; rw [← hwt, ← hlEq]; exact (div_mul_add_mod_right j 32).symm
                    simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                  · simpa [ph', Function.update_of_ne heq] using hp3'
            · exact hFirstIter (i + 1)
                (fun r hr => by simp [passedWait]; omega)
                (fun i' hi' => by simp [passedP1Store, LanePhase.rank]; omega)
                (fun i' hi' => by simp [passedP2Store, LanePhase.rank]; omega)
                (fun j hj heq hi' => by
                  have hneI : j / 32 / cfg.numWarps ≠ i := by
                    intro hEq
                    have hwEq : t / 32 = j / 32 % cfg.numWarps := by omega
                    have hlEq : t % 32 = j % 32 := by omega
                    have hwtEq : i * cfg.numWarps + t / 32 = j / 32 := by
                      rw [hwEq, ← hEq]; exact div_mul_add_mod_right (j / 32) cfg.numWarps
                    rw [hwtEq, hlEq] at hlvl
                    have hlt : j % 32 < min 32 (cfg.nsplits - j / 32 * 32) := by omega
                    omega
                  simp [passedP3Store, LanePhase.rank]; omega)
                (by simp [LanePhase.arrivals]; omega) hnc
          | afterP3Carry i =>
            simp only [nextCut] at hnc; cases hnc
            let j0 := (i * cfg.numWarps + t / 32) * 32 + t % 32
            apply hStepCommon.2.1 _ _ _ rfl rfl (fun j _ => houts_ne_loc j j0)
              (fun r hr => hr) rfl
            · intro k' hk' hp1' hnp2'
              rw [cells.read_other _ _ _ _ (hpsum_ne_loc k' j0)]
              apply inv.psumP1 k' hk'
              · by_cases heq : k' % cfg.numWarps * 32 + (min 32 (cfg.nsplits - k' * 32) - 1) = t
                · rw [heq] at hp1' ⊢; rw [hph]; simp [ph', passedP1Store, LanePhase.rank] at hp1' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp1'
              · by_cases heq : k' % cfg.numWarps = t
                · rw [heq] at hnp2' ⊢; intro h; apply hnp2'
                  rw [hph] at h; simp [ph', passedP2Store, LanePhase.rank] at h ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hnp2'
            · intro k' hk' hp2'
              rw [cells.read_other _ _ _ _ (hpsum_ne_loc k' j0)]
              apply inv.psumP2 k' hk'
              by_cases heq : k' % cfg.numWarps = t
              · rw [heq] at hp2' ⊢; rw [hph]; simp [ph', passedP2Store, LanePhase.rank] at hp2' ⊢; omega
              · simpa [ph', Function.update_of_ne heq] using hp2'
            · intro j hj hp3'
              by_cases hjEq : j = j0
              · subst hjEq; rw [cells.read_same]
              · rw [cells.read_other _ _ _ _ (fun h => hjEq (congrArg Addr.offset h))]
                apply inv.locMem j hj
                by_cases heq : j / 32 % cfg.numWarps * 32 + j % 32 = t
                · rw [heq] at hp3' ⊢; rw [hph]
                  have hneI : j / 32 / cfg.numWarps ≠ i := by
                    intro hEq; apply hjEq
                    have hwEq : j / 32 % cfg.numWarps = t / 32 := by omega
                    have hlEq : j % 32 = t % 32 := by omega
                    have hwt : j / 32 = i * cfg.numWarps + t / 32 := by
                      rw [← hEq, ← hwEq]; exact (div_mul_add_mod_right (j / 32) cfg.numWarps).symm
                    dsimp only [j0]; rw [← hwt, ← hlEq]; exact (div_mul_add_mod_right j 32).symm
                  simp [ph', passedP3Store, LanePhase.rank] at hp3' ⊢; omega
                · simpa [ph', Function.update_of_ne heq] using hp3'
          | afterP3Store i =>
            exact hFirstIter (i + 1)
              (fun r hr => by simp [passedWait]; omega)
              (fun i' hi' => by simp [passedP1Store, LanePhase.rank]; omega)
              (fun i' hi' => by simp [passedP2Store, LanePhase.rank]; omega)
              (fun _ _ _ hi' => by simp [passedP3Store, LanePhase.rank]; omega)
              (by simp [LanePhase.arrivals]; omega) hnc
  | @deliver pre post o _ _ hout =>
    rw [inv.struct.noPending] at hout; cases pre <;> cases hout

private theorem ExecInvAt.run {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState} {sched : Schedule} {f : Config ScanCursor}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (r : Run (scanLanesLaunch cfg oracle reach cells) ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f) :
    ∃ phase, ExecInvAt cfg x oracle reach cells f phase := by
  have go : ∀ {a b : Config ScanCursor} {cs}, Run (scanLanesLaunch cfg oracle reach cells) a cs b →
      (∃ ph, ExecInvAt cfg x oracle reach cells a ph) → ∃ ph', ExecInvAt cfg x oracle reach cells b ph' := by
    intro a b cs hr
    induction hr with
    | nil => exact id
    | cons mv _ ih =>
      rintro ⟨ph, hinv⟩
      obtain ⟨ph', hinv', _⟩ := hinv.step hfit horacle mv
      exact ih ⟨ph', hinv'⟩
  exact go r ⟨_, ExecInvAt.init hinit⟩

/-! ## Headline 1c–1h: `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, `RoundEdge`, `AllToAllV` -/

private theorem scan_not_inFlight {cfg : ScanConfig} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState} {sched : Schedule} {f : Config ScanCursor}
    (r : Run (scanLanesLaunch cfg oracle reach cells) ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f)
    (p : Addr) : ¬ InFlight f.trace p := by
  have hno : ∀ {a b : Config ScanCursor} {cs},
      Run (scanLanesLaunch cfg oracle reach cells) a cs b →
      StructInv cfg oracle reach cells a →
      (∀ x ∈ a.trace, ∀ tr, x.2 ≠ Event.initiate tr) →
      ∀ x ∈ b.trace, ∀ tr, x.2 ≠ Event.initiate tr := by
    intro a b cs hr
    induction hr with
    | nil => intro _ h; exact h
    | cons mv _ ih =>
      intro hst hno
      apply ih (hst.step mv)
      cases mv with
      | @segment ag sc seg mem atPC _ _ _ _ =>
        intro x hx tr
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.append_nil] at hx
        exact hno x hx tr
      | @fire ag hd tl k final vals atPC owned events =>
        obtain ⟨t, ht, rfl⟩ := hst.onlyScanPc ag (by simp [atPC])
        have hsync := hst.laneSync t ht; rw [atPC] at hsync
        obtain ⟨rfl, _, hcases⟩ := hsync
        cases events with
        | cons _ _ _ _ hrest =>
          cases hrest
          intro x hx tr
          simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
            Occurrence.event?, List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hno x hx tr
          · rcases hcases with ⟨_, _, hev, _, _⟩ | ⟨hev, _, _⟩ | ⟨_, _, _, hev, _⟩ <;>
              (rw [hev]; intro h; cases h)
      | @deliver pre post o _ _ hout =>
        rw [hst.noPending] at hout; cases pre <;> cases hout
  have hall := hno r (StructInv.init cfg oracle reach cells s0) (fun _ hx => by cases hx)
  rintro ⟨tr, hpos, _⟩
  have hzero : f.trace.countP (fun x => decide (x.2 = Event.initiate tr)) = 0 := by
    rw [List.countP_eq_zero]; intro x hx; simp [hall x hx tr]
  unfold Transfer.pending at hpos
  simp only [hzero, Nat.zero_sub] at hpos; omega

private theorem scan_accessible_global (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) (t : Nat) (r : RegionName) (off : Nat) :
    AccessibleAt (scanLanesLaunch cfg oracle reach cells).symm (.thread cfg.cta 0 t)
      ⟨.global cfg.cta.rank, r, off⟩ :=
  ⟨trivial, .inl rfl⟩

private theorem scan_event_accessible (cfg : ScanConfig) (oracle : WarpPremiseOracle)
    (reach : ShmemReach) (cells : CellWrites) (t : Nat) (e : Event)
    (he : (∃ kind r off, e = .access kind ⟨.global cfg.cta.rank, r, off⟩ (.atomic .gpu .relaxed)) ∨
          (e = .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩) ∨
          (∃ n, e = .wait cfg.barCounter .ge n (.atomic .cta .acquire))) :
    e.AccessibleBy (scanLanesLaunch cfg oracle reach cells).symm (.thread cfg.cta 0 t) := by
  intro k p m hmem
  rcases he with ⟨kind, r, off, rfl⟩ | rfl | ⟨n, rfl⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
    obtain ⟨_, rfl, _⟩ := hmem
    exact scan_accessible_global cfg oracle reach cells t r off
  · simp [Event.accesses, Bump.accesses, ScanConfig.barCounter] at hmem
  · simp [Event.accesses, ScanConfig.barCounter] at hmem

private theorem scan_waiting_step_or_blocked {cfg : ScanConfig} {x : Nat → Nat}
    {oracle : WarpPremiseOracle} {reach : ShmemReach} {cells : CellWrites}
    {s : Config ScanCursor} {phase : Nat → Option LanePhase} {t : Nat} (ht : t < cfg.threadCount)
    (hnoInf : ∀ p, ¬ InFlight s.trace p)
    (inv : ExecInvAt cfg x oracle reach cells s phase)
    {p : LanePhase} {grp : SiteGroup} {nextPh : LanePhase} {ls? : Option (Addr × Int)}
    {k : List (Option MemCell) → ScanCursor}
    (hph : phase t = some p)
    (hnc : nextCut cfg x t p = .emit grp nextPh ls?)
    (hpc : s.pc (.thread cfg.cta 0 t) = some (.waiting (grp.head.emission (.thread cfg.cta 0 t)) [] k)) :
    (∃ u, VeriTile.Dist.step (scanLanesLaunch cfg oracle reach cells) s (.agent (.thread cfg.cta 0 t)) u) ∨
    (∃ r, grp = syncWaitGroup cfg r ∧
      ∑ t' ∈ Finset.range cfg.threadCount, optArrivals cfg (phase t') < r * cfg.threadCount ∧
      BlockedGroup (scanLanesLaunch cfg oracle reach cells) (.thread cfg.cta 0 t) s.toMachine
        [grp.head.emission (.thread cfg.cta 0 t)]) := by
  have hnotPend : ∀ e : Emission, ¬ PendingFence s.toMachine e := by
    intro e hp
    rcases hp with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [inv.struct.noPending] at ho; cases ho)
  have hwithin : ∀ y ∈ [grp.head.emission (.thread cfg.cta 0 t)], y.actor.within (.thread cfg.cta 0 t) := by
    intro y hy; simp only [List.mem_singleton] at hy; subst hy
    have hsync := inv.struct.laneSync t ht; rw [hpc] at hsync
    rw [hsync.2.1]; simp [Agent.within]
  have hfireOf : ∀ (mem' : DistState) (v' : Option MemCell),
      (grp.head.emission (.thread cfg.cta 0 t)).event.AccessibleBy
        (scanLanesLaunch cfg oracle reach cells).symm (grp.head.emission (.thread cfg.cta 0 t)).actor →
      Fire (scanLanesLaunch cfg oracle reach cells) s.toMachine
        (grp.head.emission (.thread cfg.cta 0 t)) mem' s.pending v' →
      ∃ u, VeriTile.Dist.step (scanLanesLaunch cfg oracle reach cells) s (.agent (.thread cfg.cta 0 t)) u := by
    intro mem' v' hacc hfire
    exact ⟨_, .fire hpc hwithin (.cons hacc (fun _ p _ _ => hnoInf p) (hnotPend _) hfire (.nil _))⟩
  have hgrpCases :
      (∃ id r off, grp = loadSiteGroup id ⟨.global cfg.cta.rank, r, off⟩) ∨
      (∃ id r off v, grp = storeSiteGroup id ⟨.global cfg.cta.rank, r, off⟩ v) ∨
      (grp = syncArrGroup cfg) ∨
      (∃ r, grp = syncWaitGroup cfg r) := by
    cases p <;> simp only [nextCut, firstCutOfIter] at hnc <;>
      (try split_ifs at hnc) <;> cases hnc
    all_goals first
      | exact .inl ⟨_, _, _, rfl⟩
      | exact .inr (.inl ⟨_, _, _, _, rfl⟩)
      | exact .inr (.inr (.inl rfl))
      | exact .inr (.inr (.inr ⟨_, rfl⟩))
  rcases hgrpCases with ⟨id, r, off, rfl⟩ | ⟨id, r, off, v, rfl⟩ | rfl | ⟨r, rfl⟩
  · left
    exact hfireOf s.mem (some (s.mem.cell ⟨.global cfg.cta.rank, r, off⟩))
      (scan_event_accessible cfg oracle reach cells t _ (.inl ⟨.load, r, off, rfl⟩))
      (.load _ _ _)
  · left
    exact hfireOf (cells.put s.mem ⟨.global cfg.cta.rank, r, off⟩ (.of .int v)) none
      (scan_event_accessible cfg oracle reach cells t _ (.inl ⟨.store, r, off, rfl⟩))
      (.store _ _ _ _)
  · left
    exact hfireOf s.mem none
      (scan_event_accessible cfg oracle reach cells t _ (.inr (.inl rfl)))
      (.bump _ _ (Counter.value (scanLanesLaunch cfg oracle reach cells).initialCount s.trace cfg.barCounter)
        (fun _ => rfl))
  · let cnt := Counter.value (scanLanesLaunch cfg oracle reach cells).initialCount s.trace cfg.barCounter
    have hcntEq : cnt = ∑ t' ∈ Finset.range cfg.threadCount, optArrivals cfg (phase t') := by
      change Counter.value _ _ _ = _
      rw [counter_value_eq_sum_arrivals inv.struct]
      exact Finset.sum_congr rfl fun t' ht' => (inv.laneOk t' (Finset.mem_range.mp ht')).1
    by_cases hge : r * cfg.threadCount ≤ cnt
    · left
      exact hfireOf s.mem none
        (scan_event_accessible cfg oracle reach cells t _ (.inr (.inr ⟨r * cfg.threadCount, rfl⟩)))
        (.wait _ _ _ _ _ cnt rfl hge)
    · right
      refine ⟨r, rfl, by omega, [], (syncWaitGroup cfg r).head.emission (.thread cfg.cta 0 t), [],
        s.toMachine, [], rfl, .nil _, ?_, fun _ p _ _ => hnoInf p,
        .inr ⟨cfg.barCounter, .ge, r * cfg.threadCount, .atomic .cta .acquire, cnt, rfl, rfl, rfl, hge⟩⟩
      exact scan_event_accessible cfg oracle reach cells t _ (.inr (.inr ⟨r * cfg.threadCount, rfl⟩))

/-- **Headline 1c (`¬ Fault`).** Every reachable configuration of `scanLanesLaunch` from a valid
initial state is fault-free. -/
theorem scan_noFault {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState} {sched : Schedule} {f : Config ScanCursor}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (r : Run (scanLanesLaunch cfg oracle reach cells) ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f) :
    ¬ Fault (scanLanesLaunch cfg oracle reach cells) f := by
  obtain ⟨phase, inv⟩ := ExecInvAt.run hinit hfit horacle r
  have hnoInf := scan_not_inFlight r
  rintro (⟨a, cur, hpc, hnostep, hkind⟩ | ⟨o, ho, _⟩)
  · obtain ⟨t, ht, rfl⟩ := inv.struct.onlyScanPc a (by simp [hpc])
    have hlane := inv.laneOk t ht
    cases hph : phase t with
    | none => rw [hph] at hlane; rw [hlane.2] at hpc; cases hpc
    | some p =>
      rw [hph] at hlane
      rcases hlane.2 with ⟨sc, hpc', hown, hinvP⟩ | ⟨grp, nextPh, ls?, k, hnc, _, hpc', _, _⟩
      · rw [hpc] at hpc'; cases hpc'
        obtain ⟨cut, hprep, _, _⟩ := lane_prepare_cut ht hfit horacle hinvP
        have hprepLoc : prepareLocal (cfg.laneArgs oracle t) sc.cursor f.mem = some cut :=
          prepareLocal_of_prepare hprep
        obtain ⟨mem', hrun', _, _, _, _⟩ :=
          (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem f.mem).2.2.1 cut hprepLoc
        have hre := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem f.mem).1
        have hwe := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t) (c := cfg.cta) rfl sc.noMem f.mem).2.1
        apply hnostep
        refine ⟨_, .segment (mem := mem') hpc rfl (by simp [scanLanesLaunch, scanLaneProgram, ht, hown, agentProgramLocal, ScanConfig.laneArgs]) ?_ ?_⟩
        · intro p hp
          simp only [scanLanesLaunch, scanLaneProgram, ht, and_self, ↓reduceDIte, hown, hre, hwe, Set.union_empty] at hp
          exact False.elim hp
        · simpa [scanLanesLaunch, scanLaneProgram, ht, hown] using hrun'
      · rw [hpc] at hpc'; cases hpc'
        rcases scan_waiting_step_or_blocked ht hnoInf inv hph hnc hpc with hstep | ⟨_, _, _, hblk⟩
        · exact hnostep hstep
        · apply hkind
          refine ⟨fun y hy => ?_, hblk⟩
          simp only [List.mem_singleton] at hy; subst hy
          have hsync := inv.struct.laneSync t ht; rw [hpc] at hsync
          rw [hsync.2.1]; simp [Agent.within]
  · rw [inv.struct.noPending] at ho; cases ho

/-- **Headline 1d (`Safe`).** `scanLanesLaunch` is `Safe` (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`). -/
theorem scan_safe {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle) :
    Safe (scanLanesLaunch cfg oracle reach cells) s0 :=
  ⟨scan_soundLaunch cfg oracle reach cells,
   scan_drf cfg oracle reach cells s0,
   fun _ _ r => scan_noFault hinit hfit horacle r⟩

private theorem nextCut_emit_rank_le {cfg : ScanConfig} {x : Nat → Nat} {t : Nat}
    {p nextPh : LanePhase} {grp : SiteGroup} {ls? : Option (Addr × Int)}
    (hnc : nextCut cfg x t p = .emit grp nextPh ls?)
    (hn : PhaseIterLt cfg nextPh) :
    p.rank ≤ 11 * cfg.numIters := by
  cases p with
  | beforePrelude => simp [LanePhase.rank]
  | afterP1Load i | afterP1Store i | beforeB1Wait i | afterB1Wait i
  | afterP2Load i | afterP2Carry i | afterP2Store i | beforeB2Wait i | afterP3Carry i =>
    simp only [nextCut] at hnc
    (try split_ifs at hnc) <;> cases hnc <;> (simp [PhaseIterLt, LanePhase.rank] at hn ⊢; omega)
  | afterB2Wait i | afterP3Store i =>
    simp only [nextCut, firstCutOfIter] at hnc
    (try split_ifs at hnc) <;> cases hnc <;> (simp [PhaseIterLt, LanePhase.rank] at hn ⊢; omega)

private theorem execInvAt_rank_le {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {f : Config ScanCursor} {phase : Nat → Option LanePhase}
    {t : Nat} (ht : t < cfg.threadCount) {p : LanePhase} (hph : phase t = some p)
    (inv : ExecInvAt cfg x oracle reach cells f phase) :
    p.rank ≤ 11 * cfg.numIters := by
  have hlane := inv.laneOk t ht; rw [hph] at hlane
  rcases hlane.2 with ⟨_, _, _, hi⟩ | ⟨grp, nextPh, ls?, _, hnc, _, _, _, hi⟩
  · have := lanePhase_iter_lt hi
    cases p <;> simp [PhaseIterLt, LanePhase.rank] at this ⊢ <;> omega
  · cases ls? with
    | none => exact nextCut_emit_rank_le hnc (lanePhase_iter_lt (hi []))
    | some lv => exact nextCut_emit_rank_le hnc (lanePhase_iter_lt hi)

/-- **Headline 1e (`CanCompleteFromEveryPrefix`).** From ANY reachable prefix of `scanLanesLaunch`,
the minimum-phase-rank scheduler drives every lane to completion without deadlock! -/
theorem scan_canCompleteFromEveryPrefix {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle) :
    CanCompleteFromEveryPrefix (scanLanesLaunch cfg oracle reach cells) s0 := by
  let laneScore (f : Config ScanCursor) (phase : Nat → Option LanePhase) (t : Nat) : Nat :=
    2 * (11 * cfg.numIters + 1 - optPhaseRank cfg (phase t)) +
      match f.pc (.thread cfg.cta 0 t) with | some (.ready _) => 1 | _ => 0
  let score (f : Config ScanCursor) (phase : Nat → Option LanePhase) : Nat :=
    ∑ t ∈ Finset.range cfg.threadCount, laneScore f phase t
  have hgo : ∀ n : Nat, ∀ sched f phase,
      Run (scanLanesLaunch cfg oracle reach cells) ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f →
      ExecInvAt cfg x oracle reach cells f phase →
      score f phase ≤ n →
      ∃ rest g, Run (scanLanesLaunch cfg oracle reach cells) f rest g ∧ Complete g := by
    intro n
    induction n with
    | zero =>
      intro sched f phase hr inv hle
      refine ⟨[], f, .nil f, ?_, fun o ho => by rw [inv.struct.noPending] at ho; cases ho⟩
      intro a
      by_contra hne
      obtain ⟨t, ht, rfl⟩ := inv.struct.onlyScanPc a hne
      have hterm : laneScore f phase t = 0 := by
        have hlt := Finset.single_le_sum (f := laneScore f phase) (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr ht)
        have hle' : ∑ k ∈ Finset.range cfg.threadCount, laneScore f phase k ≤ 0 := hle
        omega
      have hlane := inv.laneOk t ht
      cases hph : phase t with
      | none => rw [hph] at hlane; exact hne hlane.2
      | some p =>
        have hrl := execInvAt_rank_le ht hph inv
        simp only [laneScore, hph, optPhaseRank] at hterm; omega
    | succ n ih =>
      intro sched f phase hr inv hle
      by_cases hallDone : ∀ t < cfg.threadCount, phase t = none
      · refine ⟨[], f, .nil f, ?_, fun o ho => by rw [inv.struct.noPending] at ho; cases ho⟩
        intro a; by_contra hne
        obtain ⟨t, ht, rfl⟩ := inv.struct.onlyScanPc a hne
        have hlane := inv.laneOk t ht; rw [hallDone t ht] at hlane; exact hne hlane.2
      · push_neg at hallDone
        obtain ⟨tAny, htAny, hactAny⟩ := hallDone
        obtain ⟨t0, ht0Mem, ht0Min⟩ := Finset.exists_min_image (Finset.range cfg.threadCount)
          (fun t => optPhaseRank cfg (phase t)) ⟨tAny, Finset.mem_range.mpr htAny⟩
        have ht0 : t0 < cfg.threadCount := Finset.mem_range.mp ht0Mem
        have hph0Ne : phase t0 ≠ none := by
          intro h0
          have hmin := ht0Min tAny (Finset.mem_range.mpr htAny)
          rw [h0] at hmin
          cases hpa : phase tAny with
          | none => exact hactAny hpa
          | some p =>
            have hrl := execInvAt_rank_le htAny hpa inv
            rw [hpa] at hmin; simp only [optPhaseRank] at hmin; omega
        obtain ⟨p0, hp0⟩ := Option.ne_none_iff_exists'.mp hph0Ne
        have hstep0 : ∃ u, VeriTile.Dist.step (scanLanesLaunch cfg oracle reach cells) f (.agent (.thread cfg.cta 0 t0)) u := by
          have hlane := inv.laneOk t0 ht0; rw [hp0] at hlane
          rcases hlane.2 with ⟨sc, hpc, hown, hinvP⟩ | ⟨grp, nextPh, ls?, k, hnc, _, hpc, _, _⟩
          · obtain ⟨cut, hprep, _, _⟩ := lane_prepare_cut ht0 hfit horacle hinvP
            have hprepLoc : prepareLocal (cfg.laneArgs oracle t0) sc.cursor f.mem = some cut :=
              prepareLocal_of_prepare hprep
            obtain ⟨mem', hrun', _, _, _, _⟩ :=
              (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t0) (c := cfg.cta) rfl sc.noMem f.mem).2.2.1 cut hprepLoc
            have hre := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t0) (c := cfg.cta) rfl sc.noMem f.mem).1
            have hwe := (agentProgramLocal_segment_run_of_noMem (args := cfg.laneArgs oracle t0) (c := cfg.cta) rfl sc.noMem f.mem).2.1
            refine ⟨_, .segment (mem := mem') hpc rfl (by simp [scanLanesLaunch, scanLaneProgram, ht0, hown, agentProgramLocal, ScanConfig.laneArgs]) ?_ ?_⟩
            · intro p hp
              simp only [scanLanesLaunch, scanLaneProgram, ht0, and_self, ↓reduceDIte, hown, hre, hwe, Set.union_empty] at hp
              exact False.elim hp
            · simpa [scanLanesLaunch, scanLaneProgram, ht0, hown] using hrun'
          · rcases scan_waiting_step_or_blocked ht0 (scan_not_inFlight hr) inv hp0 hnc hpc with hs | ⟨r, hgrp, hltSum, _⟩
            · exact hs
            · exfalso
              have hallGe : ∀ t' ∈ Finset.range cfg.threadCount, r ≤ optArrivals cfg (phase t') := by
                intro t' ht'
                have hmin := ht0Min t' ht'
                rw [hp0] at hmin
                have hp0Arr : r ≤ p0.arrivals ∧ (∀ q : LanePhase, p0.rank ≤ q.rank → r ≤ q.arrivals) ∧ r ≤ 2 * cfg.numIters := by
                  have hneW_ld : ∀ id addr, loadSiteGroup id addr ≠ syncWaitGroup cfg r := fun id addr h => by
                    have := congrArg SiteGroup.head h; simp [loadSiteGroup, syncWaitGroup] at this
                  have hneW_st : ∀ id addr v, storeSiteGroup id addr v ≠ syncWaitGroup cfg r := fun id addr v h => by
                    have := congrArg SiteGroup.head h; simp [storeSiteGroup, syncWaitGroup] at this
                  have hneW_arr : syncArrGroup cfg ≠ syncWaitGroup cfg r := fun h => by
                    have := congrArg SiteGroup.head h; simp [syncArrGroup, syncWaitGroup] at this
                  cases p0 with
                  | beforeB1Wait i =>
                    simp only [nextCut, LaneCut.emit.injEq] at hnc
                    have hrEq : r = 2 * i + 1 := by
                      have h1 := hnc.1.trans hgrp
                      simp only [syncWaitGroup, SiteGroup.mk.injEq, SiteEvent.mk.injEq, Event.wait.injEq,
                        true_and, and_true] at h1
                      exact Nat.eq_of_mul_eq_mul_right cfg.geometry.1 h1.symm
                    have hrl := execInvAt_rank_le ht0 hp0 inv
                    simp only [LanePhase.rank] at hrl
                    refine ⟨by simp [LanePhase.arrivals]; omega, fun q hq => ?_, by omega⟩
                    cases q <;> simp [LanePhase.rank, LanePhase.arrivals] at hq ⊢ <;> omega
                  | beforeB2Wait i =>
                    simp only [nextCut, LaneCut.emit.injEq] at hnc
                    have hrEq : r = 2 * i + 2 := by
                      have h1 := hnc.1.trans hgrp
                      simp only [syncWaitGroup, SiteGroup.mk.injEq, SiteEvent.mk.injEq, Event.wait.injEq,
                        true_and, and_true] at h1
                      exact Nat.eq_of_mul_eq_mul_right cfg.geometry.1 h1.symm
                    have hrl := execInvAt_rank_le ht0 hp0 inv
                    simp only [LanePhase.rank] at hrl
                    refine ⟨by simp [LanePhase.arrivals]; omega, fun q hq => ?_, by omega⟩
                    cases q <;> simp [LanePhase.rank, LanePhase.arrivals] at hq ⊢ <;> omega
                  | beforePrelude | afterP1Load _ | afterP1Store _ | afterB1Wait _
                  | afterP2Load _ | afterP2Carry _ | afterP2Store _ | afterB2Wait _
                  | afterP3Carry _ | afterP3Store _ =>
                    simp only [nextCut, firstCutOfIter] at hnc
                    (try split_ifs at hnc) <;> cases hnc <;>
                      first | exact absurd hgrp (hneW_ld _ _) | exact absurd hgrp (hneW_st _ _ _) | exact absurd hgrp hneW_arr
                cases hpt : phase t' with
                | none => exact hp0Arr.2.2
                | some q => rw [hpt] at hmin; exact hp0Arr.2.1 q hmin
              have hsumGe : r * cfg.threadCount ≤ ∑ t' ∈ Finset.range cfg.threadCount, optArrivals cfg (phase t') := by
                have := Finset.sum_le_sum hallGe
                simp only [Finset.sum_const, Finset.card_range, smul_eq_mul] at this
                rw [Nat.mul_comm] at this
                exact this
              omega
        obtain ⟨u, mv⟩ := hstep0
        obtain ⟨ph', inv', tStep, htStep, hother, htrans⟩ := inv.step hfit horacle mv
        have hstrictT : laneScore u ph' tStep < laneScore f phase tStep := by
          rcases htrans with ⟨heqPh, ⟨sc, hpcR⟩, ⟨h, tl, k, hpcW⟩⟩ |
            ⟨p, hphS, hphN, hpcN⟩ |
            ⟨p, nextPh, hphS, hphN, hrankLt, ⟨h, tl, k, hpcW⟩, ⟨sc, hpcR⟩⟩
          · simp only [laneScore, heqPh, hpcR, hpcW]; omega
          · have hrl := execInvAt_rank_le htStep hphS inv
            simp only [laneScore, hphS, hphN, optPhaseRank, hpcN]; omega
          · have hrl := execInvAt_rank_le htStep hphS inv
            have hrl' := execInvAt_rank_le htStep hphN inv'
            simp only [laneScore, hphS, hphN, optPhaseRank, hpcW, hpcR]; omega
        have hltScore : score u ph' < score f phase := by
          apply Finset.sum_lt_sum
          · intro t' ht'
            by_cases hteq : t' = tStep
            · subst hteq; exact Nat.le_of_lt hstrictT
            · obtain ⟨h1, h2⟩ := hother t' hteq
              simp only [laneScore, h1, h2]; exact le_refl _
          · exact ⟨tStep, Finset.mem_range.mpr htStep, hstrictT⟩
        have hr' : Run (scanLanesLaunch cfg oracle reach cells)
            ((scanLanesLaunch cfg oracle reach cells).initial s0) (sched ++ [.agent (.thread cfg.cta 0 t0)]) u := by
          have hrunApp : ∀ {a b c : Config ScanCursor} {s1 s2},
              Run (scanLanesLaunch cfg oracle reach cells) a s1 b →
              Run (scanLanesLaunch cfg oracle reach cells) b s2 c →
              Run (scanLanesLaunch cfg oracle reach cells) a (s1 ++ s2) c := by
            intro a b c s1 s2 h1 h2
            induction h1 with
            | nil => exact h2
            | cons m _ ihr => exact .cons m (ihr h2)
          exact hrunApp hr (.cons mv (.nil u))
        obtain ⟨rest, g, hrest, hcomp⟩ := ih (sched ++ [.agent (.thread cfg.cta 0 t0)]) u ph' hr' inv' (by omega)
        exact ⟨.agent (.thread cfg.cta 0 t0) :: rest, g, .cons mv hrest, hcomp⟩
  intro sched f hr
  obtain ⟨phase, inv⟩ := ExecInvAt.run hinit hfit horacle hr
  exact hgo (score f phase) sched f phase hr inv (le_refl _)

/-- **Headline 1f (`Completes`).** `scanLanesLaunch` has a race-free completing execution! -/
theorem scan_completes {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle) :
    Completes (scanLanesLaunch cfg oracle reach cells) s0 := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    scan_canCompleteFromEveryPrefix hinit hfit horacle [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, scan_drf cfg oracle reach cells s0 sched final hrun⟩

/-- **Headline 1g (`ImplementsAll`).** Every completed run of the compiled V1 scan lane launch
writes the exact exclusive prefix sum `Route.exclScan x j` (which fits in `i32`) to
`cfg.locAddr j` for every `j < cfg.nsplits`! -/
theorem scan_implementsAll {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle) :
    ImplementsAll (scanLanesLaunch cfg oracle reach cells) s0 fun final =>
      ∀ j < cfg.nsplits,
        final.mem.cell (cfg.locAddr j) = .of .int (Route.exclScan x j : Int) ∧
        FitsI32 (Route.exclScan x j : Int) := by
  refine ⟨scan_safe hinit hfit horacle, fun sched final hrun hcomp j hj => ?_⟩
  obtain ⟨phase, inv⟩ := ExecInvAt.run hinit hfit horacle hrun
  let wtid := j / 32
  let i := wtid / cfg.numWarps
  let w := wtid % cfg.numWarps
  let l := j % 32
  have ht : w * 32 + l < cfg.threadCount := by
    show _ < cfg.numWarps * 32
    have hw : w < cfg.numWarps := Nat.mod_lt wtid cfg.warpsPos
    have hl : l < 32 := Nat.mod_lt j (by decide)
    omega
  have hnone : phase (w * 32 + l) = none := by
    have hpc := hcomp.1 (.thread cfg.cta 0 (w * 32 + l))
    have hlane := inv.laneOk (w * 32 + l) ht
    cases hph : phase (w * 32 + l) with
    | none => rfl
    | some p =>
      rw [hph] at hlane
      rcases hlane.2 with ⟨_, hpc', _, _⟩ | ⟨_, _, _, _, _, _, hpc', _, _⟩ <;>
        (rw [hpc] at hpc'; cases hpc')
  refine ⟨inv.locMem j hj (by rw [hnone]; trivial), ?_⟩
  have hle : Route.exclScan x j ≤ Route.exclScan x cfg.nsplits := by
    have hgo : ∀ d, Route.exclScan x j ≤ Route.exclScan x (j + d) := by
      intro d; induction d with
      | zero => simp
      | succ d ih => rw [← Nat.add_assoc]; simp only [Route.exclScan]; omega
    have := hgo (cfg.nsplits - j)
    rwa [Nat.add_sub_cancel' (Nat.le_of_lt hj)] at this
  exact ⟨by omega, by omega⟩

/-- **Headline 1h (`RoundEdge` & `HB` across `__syncthreads()`).** In every reachable history of
`scanLanesLaunch`, whenever lane `t₁` performs its `k`-th barrier arrival (`k ≥ 1`) at index `i`
and lane `t₂` completes its round-`k` barrier wait at index `j` (`i < j`), `RoundEdge` and
therefore `HB` hold between `i` and `j` for every address `p`! -/
theorem scan_barrier_roundEdge {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState} {sched : Schedule} {f : Config ScanCursor}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    (r : Run (scanLanesLaunch cfg oracle reach cells) ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f)
    {t₁ t₂ k i j : Nat} (ht₁ : t₁ < cfg.threadCount) (ht₂ : t₂ < cfg.threadCount)
    (hk : 0 < k) (hij : i < j)
    (hi : (f.history[i]? >>= Occurrence.event?) =
      some (.thread cfg.cta 0 t₁, .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩))
    (hj : (f.history[j]? >>= Occurrence.event?) =
      some (.thread cfg.cta 0 t₂, .wait cfg.barCounter .ge (k * cfg.threadCount) (.atomic .cta .acquire)))
    (harrI : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = .thread cfg.cta 0 t₁ ∧
        ae.2.bump? = some ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩)) = k)
    (harrAll : ∀ t < cfg.threadCount,
      k ≤ ((f.history.take j).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = .thread cfg.cta 0 t ∧
          ae.2.bump? = some ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩)))
    (p : Addr) :
    RoundEdge (scanLanesLaunch cfg oracle reach cells) f.history p i j ∧
    HB (scanLanesLaunch cfg oracle reach cells) f.history p i j := by
  have hst := StructInv.run r
  let members := (List.range cfg.threadCount).map (Agent.thread cfg.cta 0)
  have hlen : members.length = cfg.threadCount := by simp [members]
  have hre : RoundEdge (scanLanesLaunch cfg oracle reach cells) f.history p i j := by
    refine ⟨cfg.barCounter, .thread cfg.cta 0 t₁, .thread cfg.cta 0 t₂,
      .atomic .cta .release, .atomic .cta .acquire, members, k, trivial,
      by simp [scanLanesLaunch, members], roster_nodup cfg,
      List.mem_map.mpr ⟨t₁, List.mem_range.mpr ht₁, rfl⟩,
      List.mem_map.mpr ⟨t₂, List.mem_range.mpr ht₂, rfl⟩,
      rfl, hk, hij, hi, by rw [hlen]; exact hj, ?_, ⟨harrI, ?_⟩,
      ⟨rfl, rfl, by simp [Scope.covers, Agent.cta?], by simp [Scope.covers, Agent.cta?]⟩⟩
    · intro ox hox ae hae bump hbump hbc
      have hoxFull : ox ∈ f.history := List.mem_of_mem_take hox
      have haeMem : ae ∈ f.trace := List.mem_filterMap.mpr ⟨ox, hoxFull, hae⟩
      obtain ⟨pre, post, hsplit⟩ := List.append_of_mem haeMem
      have hros := (hst.rosterOk pre ae post hsplit cfg.barCounter (by simp [ScanConfig.barCounter, Counter.IsBarrier])).1
        bump hbump hbc
      obtain ⟨mems, m, hrm, _, _, hmem, hbEq, _⟩ := hros
      simp only [scanLanesLaunch, ↓reduceIte, Option.some.injEq] at hrm
      subst hrm
      -- Every bump to `cfg.barCounter` emitted by `scanLanesLaunch` has mode `.atomic .cta .release`!
      -- Wait: `hbump : ae.2.bump? = some bump` and `hbEq : bump = ⟨cfg.barCounter, .add, 1, m⟩`;
      -- since `ae` came from `syncArrGroup`, `m = .atomic .cta .release`!
      -- Let's check: `Event.bump?` only returns `some` on `.bump` or `.complete`, and no `.delivered` exists (`noPending`)
      -- and the ONLY `.bump` in `LaneSyncInv` is `.atomic .cta .release`!
      have hmEq : ae.2 = .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩ := by
        -- Prove directly from `Run`: every bump in `f.trace` has `.atomic .cta .release`
        have hgo : ∀ {a b : Config ScanCursor} {cs},
            Run (scanLanesLaunch cfg oracle reach cells) a cs b →
            StructInv cfg oracle reach cells a →
            (∀ e ∈ a.trace, ∀ b', e.2.bump? = some b' → e.2 = .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩) →
            ∀ e ∈ b.trace, ∀ b', e.2.bump? = some b' → e.2 = .bump ⟨cfg.barCounter, .add, 1, .atomic .cta .release⟩ := by
          intro a b cs hr'
          induction hr' with
          | nil => intro _ h; exact h
          | cons mv _ ih =>
            intro hsta ha'
            apply ih (hsta.step mv)
            cases mv with
            | @segment ag sc seg mem atPC _ _ _ _ =>
              intro e he b' hb'
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.append_nil] at he
              exact ha' e he b' hb'
            | @fire ag hd tl k' final vals atPC owned events =>
              obtain ⟨t, ht, rfl⟩ := hsta.onlyScanPc ag (by simp [atPC])
              have hsync := hsta.laneSync t ht; rw [atPC] at hsync
              obtain ⟨rfl, _, hcases⟩ := hsync
              cases events with
              | cons _ _ _ _ hrest =>
                cases hrest
                intro e he b' hb'
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  Occurrence.event?, List.mem_append, List.mem_singleton] at he
                rcases he with he | rfl
                · exact ha' e he b' hb'
                · rcases hcases with ⟨_, _, hev, _, _⟩ | ⟨hev, _, _⟩ | ⟨_, _, _, hev, _⟩
                  · simp [hev, Event.bump?] at hb'
                  · exact hev
                  · simp [hev, Event.bump?] at hb'
            | @deliver pre post o _ _ hout =>
              rw [hsta.noPending] at hout; cases pre <;> cases hout
        exact hgo r (StructInv.init cfg oracle reach cells s0) (fun _ h => by cases h) ae haeMem bump hbump
      exact ⟨hmem, hmEq⟩
    · intro who hwho
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hwho
      exact harrAll t (List.mem_range.mp ht)
  refine ⟨hre, ?_⟩
  obtain ⟨ox, hox, _⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨oy, hoy, _⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨ox, oy, hox, hoy, hij, .inr (.inl hre)⟩

/-! ## Headline 1i: Direct composition of executed compiled V1 scan lanes into signed S7 `AllToAllV` -/

/-- Extract the integer table stored in `locAddr` of a completed distributed configuration `final`. -/
def memTable (cfg : ScanConfig) (final : Config ScanCursor) (j : Nat) : Nat :=
  match (final.mem.cell (cfg.locAddr j)).readAs .int with
  | some v => v.toNat
  | none => 0

/-- **Headline 1i (`v1_executed_scan_allToAllV`, all 15 `SourceDType`s).**
For EVERY payload type `payloadType : SourceDType`, EVERY route `p : Route`, EVERY split count
function `inSplits` whose per-receiver total fits in `i32` (`Route.exclScan < 2^31`, link (f)),
every `0 < numWarps ≤ 32` (link (e)), `MAJOR_ALIGN ≤ 1`, and per-receiver executions of the
compiled V1 flat scan (`scanLanesLaunch (ScanConfig.ofV1 ...)` executing `v1CompiledScanNodes`
extracted from `Kernels.all_to_all_v_2d_kernel` under A16 `_a16` and `ScanOraclePremiseI32`):
every completed per-receiver run produces the exact exclusive scan table in `locAddr`, and
composing those executed tables with part 1/2's V1 payload transfer satisfies signed S7
`AllToAllV`! -/
theorem v1_executed_scan_allToAllV {ι : Type}
    (_a16 : VeriTile.Dist.Assumption.cuda_warp_shuffle_premise)
    (payloadType : SourceDType)
    (p : Route) (inSplits inOff : Nat → Nat → Nat)
    (hfit : ∀ d < p.W, Route.exclScan (p.outSplits inSplits d) p.nsplits < 2 ^ 31)
    (prof ins outs loc psum sig recv send : RegionName)
    (gOuts : IsGlobalRegionName outs) (gLoc : IsGlobalRegionName loc) (gPsum : IsGlobalRegionName psum)
    (d1 : outs ≠ psum) (d2 : outs ≠ loc) (d3 : psum ≠ loc)
    (align numWarps numPid : Nat) (hAlign : align ≤ 1) (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32)
    (hnp : 0 < numPid) (hasInputOff : Bool)
    (reach : ShmemReach) (cells : CellWrites)
    (ctaOf : Nat → Cta) (hrankLt : ∀ d < p.W, (ctaOf d).rank < p.W) (hpidLen : ∀ d < p.W, (ctaOf d).pid.length = 1)
    (oracleOf : Nat → WarpPremiseOracle)
    (s0Of : Nat → DistState)
    (schedOf : Nat → Schedule) (finalOf : Nat → Config ScanCursor)
    (hinitOf : ∀ d (hd : d < p.W),
      ScanInitState
        (ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
          prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
          align numWarps hAlign hWpos hWle
          (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff)
        (p.outSplits inSplits d) (s0Of d))
    (horacleOf : ∀ d (hd : d < p.W),
      ScanOraclePremiseI32 hasInputOff p.nsplits numWarps (p.outSplits inSplits d) (oracleOf d))
    (hrunOf : ∀ d (hd : d < p.W),
      let cfg := ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
        prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
        align numWarps hAlign hWpos hWle
        (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff
      Run (scanLanesLaunch cfg (oracleOf d) reach cells)
        ((scanLanesLaunch cfg (oracleOf d) reach cells).initial (s0Of d))
        (schedOf d) (finalOf d))
    (hcompOf : ∀ d (hd : d < p.W), Complete (finalOf d))
    (sendBuf initBuf : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    let outOff : Nat → Nat → Nat := fun d =>
      if hd : d < p.W then
        memTable (ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
          prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
          align numWarps hAlign hWpos hWle
          (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff)
          (finalOf d)
      else fun _ => 0
    (∀ d (hd : d < p.W), ∀ k < p.nsplits,
      outOff d k = p.localOffSpec align inSplits d k ∧ FitsI32 (outOff d k : Int)) ∧
    VeriTile.Dist.AllToAllV (p.layout inSplits inOff outOff e) sendBuf
      (p.pull inSplits inOff outOff (fun d => p.v1Order d numPid) sendBuf initBuf) := by
  intro outOff
  have hns : ∀ d (hd : d < p.W),
      (ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
        prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
        align numWarps hAlign hWpos hWle
        (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff).nsplits = p.nsplits := by
    intro d hd
    simp only [ScanConfig.ofV1, ScanConfig.nsplits, Route.nsplits]
    cases p.rankInRow <;> simp [Nat.mul_comm]
  have hcell : ∀ d (hd : d < p.W), ∀ k < p.nsplits,
      outOff d k = Route.exclScan (p.outSplits inSplits d) k ∧
      FitsI32 (Route.exclScan (p.outSplits inSplits d) k : Int) := by
    intro d hd k hk
    let cfg := ScanConfig.ofV1 (ctaOf d) p.W (hrankLt d hd) (hpidLen d hd) payloadType
      prof ins outs loc psum sig recv send gOuts gLoc gPsum d1 d2 d3
      align numWarps hAlign hWpos hWle
      (if p.rankInRow then p.E else p.W) (if p.rankInRow then p.W else p.E) hasInputOff
    have hns' : cfg.nsplits = p.nsplits := hns d hd
    have hfit' : Route.exclScan (p.outSplits inSplits d) cfg.nsplits < 2 ^ 31 := by
      rw [hns']; exact hfit d hd
    have hor' : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps (p.outSplits inSplits d) (oracleOf d) := by
      rw [hns']; exact horacleOf d hd
    have himp := (scan_implementsAll (cfg := cfg) (x := p.outSplits inSplits d)
      (oracle := oracleOf d) (reach := reach) (cells := cells) (s0 := s0Of d)
      (hinitOf d hd) hfit' hor').2 (schedOf d) (finalOf d) (hrunOf d hd) (hcompOf d hd)
    have ⟨hc, hf⟩ := himp k (by rw [hns']; exact hk)
    refine ⟨?_, hf⟩
    dsimp only [outOff, memTable]
    rw [dif_pos hd]
    change (match ((finalOf d).mem.cell (cfg.locAddr k)).readAs .int with | some v => v.toNat | none => 0) = _
    rw [hc]
    simp [MemCell.readAs, MemCell.of]
  refine ⟨fun d hd k hk => ?_, ?_⟩
  · obtain ⟨heq, hf⟩ := hcell d hd k hk
    exact ⟨by simp only [heq, Route.localOffSpec, if_pos hAlign], by rw [heq]; exact hf⟩
  · apply p.pull_allToAllV
    · intro d hd k hk hk1
      rw [(hcell d hd k hk).1, (hcell d hd (k + 1) hk1).1]
      exact Nat.le_refl _
    · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mpr hk
    · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mp hk
    · exact he

#axiomsClean agentProgramLocal_next_congr_of_noMem
#axiomsClean agentProgramLocal_segment_footprintSound_of_noMem
#axiomsClean scanLanesLaunch_ofV1_compiledNodes_eq
#axiomsClean scan_soundLaunch
#axiomsClean scan_drf
#axiomsClean scan_noFault
#axiomsClean scan_safe
#axiomsClean scan_canCompleteFromEveryPrefix
#axiomsClean scan_completes
#axiomsClean scan_implementsAll
#axiomsClean scan_barrier_roundEdge
#axiomsClean v1_executed_scan_allToAllV
#print_trust_assumptions scan_implementsAll
#print_trust_assumptions v1_executed_scan_allToAllV

end VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.v1_executed_scan_allToAllV ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.E,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.W,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.exclScan,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.layout,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.localOffSpec,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.nsplits,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.outSplits,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.pull,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.rankInRow,
   VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout.Route.v1Order,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanExec.IsGlobalRegionName,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanExec.ScanConfig,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanExec.ScanConfig.ofV1,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanExec.ScanOraclePremiseI32,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanI32.FitsI32,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.ScanCursor,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.ScanInitState,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.memTable,
   VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.scanLanesLaunch, VeriTile.Dist.AllToAllV,
   VeriTile.Dist.Assumption.cuda_warp_shuffle_premise, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.Cta, VeriTile.Dist.Cta.pid,
   VeriTile.Dist.Cta.rank, VeriTile.Dist.DistState,
   VeriTile.Dist.Frontend.TritonDist.WarpPremiseOracle, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Rank, VeriTile.Dist.RankTensor, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.RegionName, VeriTile.Triton.SourceDType]
