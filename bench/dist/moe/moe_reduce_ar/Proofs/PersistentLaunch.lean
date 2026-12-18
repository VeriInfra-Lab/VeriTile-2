import bench.dist.moe.moe_reduce_ar.Proofs.PersistentProducer
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledProofs
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Unified Launch Composition for the Compiled D5 Persistent Producer (`#1517` Part 4)

Composes the **actual compiled persistent Triton GEMM producer**
`PersistentProducer.d5PersistBody cfg` (`moe_gather_ar_grouped_gemm_persistent_kernel`,
`moe_reduce_ar_fixed.py:408-486`, BF16 elected-thread specialization, `NUM_SMS = 2`, compiled
under default `tritonDist.inferImplicitRegions = Bool.true` with zero `set_option` overrides) with
the compiled `P`-CTA × `N_CHUNKS ∈ {1, 2}` consumer (`ScaledConsumer.scaledLaunch`) in one
unified `VeriTile.Dist.Launch` (`persistentUnifiedLaunch cfg w`, `reach := .global`).

All theorems in this module are **unsigned, gate-checked theorems sitting beside the 11 unchanged
signed D5 rows** (leaving the E4 source-correspondence excerpt completely untouched):

1. **Unconditional 7-field `SoundLaunch`** (`persistent_sound`), with every persistent SM cut
   backed by `agentProgramLocal` on `d5PersistBody cfg` and every consumer CTA backed by
   `ScaledConsumer.scaledLaunch`.
2. **Stuttering lockstep simulation** against `UnifiedScaledLaunch.unifiedScaledLaunch`
   (`persistent = Bool.true`), mapping each persistent SM `persistProd r sm` sequentially across
   `ch = 0` (`pid = sm`) and (when `twoChunks = Bool.true`) `ch = 1` (`pid = 2 + sm`), with a monotone
   backward index map transferring `DirectHB` and `HB` (ZERO `CountingEdge`s, ZERO new `.atomic .sys`
   sites).
3. **Complete positive distributed judgment suite** starting from `gemm_done_flag_ptr = 0`,
   `gemm_counter = 0`, and **empty producer registers** (`fun _ _ _ => none`), for **arbitrary `K`**
   (including non-divisible `¬ (cfg.BK ∣ cfg.K)`, thanks to `other=0.0` at `D5:463-464`!):
   - `persistent_drf`, `persistent_no_fault`, `persistent_safe`
   - `persistent_can_complete_from_every_prefix`, `persistent_completes`
   - `persistent_implements_all` against signed S7.3 `Reference.output`.
4. **Three load-bearing negative controls**:
   - `persistent_unclosed_backedge_sound` & `persistent_unclosed_backedge_not_drf`: omitting the
     closing `__syncthreads()` after `if thread_idx == 0:` (`D5:481-485`) permits a concurrent
     next-iteration `atomic_add` on `gemm_counter[0]` against the compiled plain reset
     `tl.store(gemm_counter[0], 0)` → `SoundLaunch ∧ ¬ DRF`.
   - `persistent_dropped_notify_not_completes`: dropping `gemm_done_flag_ptr` release notify →
     `¬ Completes ∧ ¬ CanCompleteFromEveryPrefix`.
   - `persistent_release_only_counter_sound` & `persistent_release_only_counter_not_drf`:
     executing the compiled pinned release-only body `d5PersistRelOnlyBody cfg` →
     `SoundLaunch ∧ ¬ DRF`. -/

namespace VeriTile.Bench.MoeReduceAR.PersistentLaunch

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist (Cursor CutResult agentProgramLocal SiteGroup SiteEvent)
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile.Bench.MoeReduceAR.PersistentProducer

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false

noncomputable section

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem hasReg_setReg_ne {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} {v' : Tile dt' sh'} (hne : nm ≠ nm')
    (h : HasReg s nm dt sh v) : HasReg (s.setReg nm' dt' sh' v') nm dt sh v := by
  refine ⟨?_, fun dt'' sh'' hne' => ?_⟩
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.1
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.2 dt'' sh'' hne'

private theorem hasReg_setReg_same (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape)
    (v : Tile dt sh) :
    HasReg (s.setReg nm dt sh v) nm dt sh v := by
  refine ⟨BlockState.setReg_same .., fun dt' sh' hne => ?_⟩
  by_cases hd : dt' = dt
  · by_cases hs : sh' = sh
    · exact False.elim (hne ⟨hd, hs⟩)
    · simp [BlockState.setReg, hd, hs]
  · simp [BlockState.setReg, hd]

private theorem stepStmts_append_some {xs ys : List Stmt} {s s1 : BlockState}
    (h1 : stepStmts xs s = some s1) :
    stepStmts (xs ++ ys) s = stepStmts ys s1 := by
  induction xs generalizing s with
  | nil =>
    simp only [List.nil_append, stepStmts, Option.some.injEq] at h1 ⊢
    subst h1; rfl
  | cons x xs ih =>
    simp only [List.cons_append, stepStmts] at h1 ⊢
    cases hx : stepStmt x s with
    | none => simp [hx] at h1
    | some s' =>
      simp only [hx, Option.bind_some] at h1 ⊢
      exact ih h1

private theorem stmtsFoot_append_some {xs ys : List Stmt} {s s1 : BlockState}
    (h1 : stepStmts xs s = some s1) :
    stmtsFoot (xs ++ ys) s = Foot.seq (stmtsFoot xs s) (stmtsFoot ys s1) := by
  induction xs generalizing s with
  | nil =>
    simp only [List.nil_append, stepStmts, Option.some.injEq] at h1 ⊢
    subst h1; simp [stmtsFoot, Foot.seq]
  | cons x xs ih =>
    simp only [List.cons_append, stepStmts] at h1 ⊢
    cases hx : stepStmt x s with
    | none => simp [hx] at h1
    | some s' =>
      simp only [hx, Option.bind_some] at h1
      simp only [stmtsFoot, hx, ih h1, Foot.seq]
      ext <;> simp [Set.union_assoc]

/-! ### Section 1: Guarded `agentProgramLocal`-Backed Persistent Producer & `SoundLaunch` -/

/-- Unified program counter: `Sum.inl` for compiled persistent producer SMs, `Sum.inr` for
compiled `P`-CTA consumers. -/
abbrev PersistentPC (twoChunks : Bool) := PersistProdPC ⊕ ScaledPC twoChunks

/-- Address of `M_ptr[0]` on rank `r`. -/
def pMCell (r : Nat) : Addr := ⟨.global r, "M_ptr", 0⟩

/-- Address of `gather_index_ptr[sm]` on rank `r`. -/
def pGatherCell (r sm : Nat) : Addr := ⟨.global r, "gather_index_ptr", sm⟩

/-- Address of `expert_index_ptr[sm]` on rank `r`. -/
def pExpertCell (r sm : Nat) : Addr := ⟨.global r, "expert_index_ptr", sm⟩

/-- Whether `q` is a read-only persistent GEMM input address. -/
def IsPersistInputAddr (q : Addr) : Prop :=
  IsPersistInputRegion q.region

/-- Global read-only input addresses inspected by the Start cut guard. -/
def persistStartGuardAddrs (r sm : Fin 2) : Set Addr :=
  {pMCell r.val, pGatherCell r.val sm.val, pExpertCell r.val sm.val}

/-- Global read-only input addresses inspected by multi-tile loop-continuation guards. -/
def persistTileGuardAddrs (r sm : Fin 2) : Set Addr :=
  {pGatherCell r.val sm.val, pExpertCell r.val sm.val}

theorem persistStartGuardAddrs_subset_input (r sm : Fin 2) :
    persistStartGuardAddrs r sm ⊆ {q : Addr | IsPersistInputAddr q} := by
  intro q hq
  simp only [persistStartGuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr (Or.inl rfl))

theorem persistTileGuardAddrs_subset_input (r sm : Fin 2) :
    persistTileGuardAddrs r sm ⊆ {q : Addr | IsPersistInputAddr q} := by
  intro q hq
  simp only [persistTileGuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with rfl | rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr (Or.inl rfl))

theorem isPersistInputAddr_not_written (P : Nat) (twoChunks : Bool) {q : Addr}
    (hq : IsPersistInputAddr q) : ¬ UnifiedScaledWritten P twoChunks q := by
  intro hw
  rcases hw with ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
    ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩
  all_goals
    rcases hq with h | h | h | h | h | h <;>
      simp [gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at h

theorem persistProd_ne_cta (r sm : Fin 2) {r' : Fin 2} {P : Nat} (p : Fin P) :
    persistProd r sm ≠ cta r' p := by
  intro h; cases h

theorem persistProd_inj {r₁ r₂ sm₁ sm₂ : Fin 2}
    (h : persistProd r₁ sm₁ = persistProd r₂ sm₂) : r₁ = r₂ ∧ sm₁ = sm₂ := by
  unfold persistProd at h
  injection h with hc
  exact ⟨Fin.ext (congrArg Cta.rank hc), Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1⟩

private theorem persistProd_viewAddr (r sm : Fin 2) (reg : RegionName) (off : Nat)
    (h : IsPersistInputRegion reg ∨ reg = "grouped_gemm_out_ptr" ∨ reg = "gemm_counter") :
    ViewName.address (persistProd r sm) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with h | rfl | rfl
  · rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> fin_cases r <;> rfl
  · fin_cases r <;> rfl
  · fin_cases r <;> rfl

private theorem persistProd_view_mem_reg (r sm : Fin 2) (σ : DistState) (reg : RegionName) (off : Nat)
    (h : IsPersistInputRegion reg ∨ reg = "grouped_gemm_out_ptr" ∨ reg = "gemm_counter") :
    (σ.view (persistProd r sm)).mem reg off = σ.cell ⟨.global r.val, reg, off⟩ := by
  rcases h with h | rfl | rfl
  · rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> fin_cases r <;> rfl
  · fin_cases r <;> rfl
  · fin_cases r <;> rfl

/-- Per-cut guard predicate for persistent producer SM `(r, sm)`. -/
def PersistPcGuard (cfg : PersistConfig) (sm : Fin 2) : PersistProdPC → BlockState → Prop
  | .start, b => PersistStartReady sm b
  | .iter0AfterFirst, b => PersistLoopGuard cfg 0 b ∧ (cfg.twoChunks = Bool.true → PersistTileReady sm b)
  | .iter0AfterLast, b => PersistLoopGuard cfg 0 b
  | .iter0Reset, b => PersistLoopGuard cfg 0 b ∧ (cfg.twoChunks = Bool.true → PersistTileReady sm b)
  | .iter1AfterFirst, b => cfg.twoChunks = Bool.true ∧ PersistLoopGuard cfg 1 b
  | .iter1AfterLast, b => cfg.twoChunks = Bool.true ∧ PersistLoopGuard cfg 1 b
  | .iter1Reset, b => cfg.twoChunks = Bool.true ∧ PersistLoopGuard cfg 1 b

private theorem persistTileReady_of_agree {r sm : Fin 2} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (persistTileGuardAddrs r sm) σ₁ σ₂) :
    PersistTileReady sm (σ₁.view (persistProd r sm)) ↔
      PersistTileReady sm (σ₂.view (persistProd r sm)) := by
  have hG : (σ₁.view (persistProd r sm)).mem "gather_index_ptr" sm.val =
      (σ₂.view (persistProd r sm)).mem "gather_index_ptr" sm.val := by
    rw [persistProd_view_mem_reg r sm σ₁ _ _ (Or.inl (Or.inr (Or.inl rfl))),
        persistProd_view_mem_reg r sm σ₂ _ _ (Or.inl (Or.inr (Or.inl rfl)))]
    exact hag (pGatherCell r.val sm.val) (by simp [persistTileGuardAddrs])
  have hE : (σ₁.view (persistProd r sm)).mem "expert_index_ptr" sm.val =
      (σ₂.view (persistProd r sm)).mem "expert_index_ptr" sm.val := by
    rw [persistProd_view_mem_reg r sm σ₁ _ _ (Or.inl (Or.inr (Or.inr (Or.inl rfl)))),
        persistProd_view_mem_reg r sm σ₂ _ _ (Or.inl (Or.inr (Or.inr (Or.inl rfl))))]
    exact hag (pExpertCell r.val sm.val) (by simp [persistTileGuardAddrs])
  simp only [PersistTileReady, pI32MemVal, BlockState.readMemValue, BlockState.readMemAs,
    BlockState.readMemTyped, hG, hE]

private theorem persistStartReady_of_agree {r sm : Fin 2} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (persistStartGuardAddrs r sm) σ₁ σ₂)
    (hl : DistState.SameLocal (persistProd r sm) σ₁ σ₂) :
    PersistStartReady sm (σ₁.view (persistProd r sm)) ↔
      PersistStartReady sm (σ₂.view (persistProd r sm)) := by
  have hl' : { σ₁.view (persistProd r sm) with mem := (σ₂.view (persistProd r sm)).mem } =
      σ₂.view (persistProd r sm) := hl
  have hp : (σ₁.view (persistProd r sm)).pids = (σ₂.view (persistProd r sm)).pids := by
    simpa using congrArg BlockState.pids hl'
  have hM : (σ₁.view (persistProd r sm)).mem "M_ptr" 0 =
      (σ₂.view (persistProd r sm)).mem "M_ptr" 0 := by
    rw [persistProd_view_mem_reg r sm σ₁ _ _ (Or.inl (Or.inl rfl)),
        persistProd_view_mem_reg r sm σ₂ _ _ (Or.inl (Or.inl rfl))]
    exact hag (pMCell r.val) (by simp [persistStartGuardAddrs])
  have ht := persistTileReady_of_agree (r := r) (sm := sm) (σ₁ := σ₁) (σ₂ := σ₂)
    (fun q hq => hag q (by simp [persistStartGuardAddrs, persistTileGuardAddrs] at hq ⊢; tauto))
  simp only [PersistStartReady, pI32MemVal, BlockState.readMemValue, BlockState.readMemAs,
    BlockState.readMemTyped, hp, hM, ht]

/-- Counter site group parameterized by `relOnly`: `false` = repaired `acq_rel`, `true` = `release`. -/
def gPersistCounterMode (relOnly : Bool) (r : Fin 2) (ch : Nat) : SiteGroup :=
  if relOnly then gPersistCounterRelOnly r ch else gProdCounter r ch

/-- Compiled cursor parameterized by `relOnly`. -/
def persistCursorOfMode (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2) :
    PersistProdPC → Cursor :=
  if relOnly then persistRelOnlyCursorOf cfg r sm else persistCursorOf cfg r sm

private def persistProdEntered (r sm : Fin 2) (v : Int) (σ : DistState) : DistState :=
  σ.setView (persistProd r sm)
    ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v))

private theorem persist_enter_after (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (pc : PersistProdPC) (b : BlockState) :
    (persistCursorOfMode cfg relOnly r sm pc).enter b =
      match pc with
      | .iter0AfterFirst | .iter1AfterFirst =>
        some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int)))
      | .iter0AfterLast | .iter1AfterLast =>
        some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)))
      | _ => some b := by
  cases relOnly <;> cases pc <;> fin_cases r <;> fin_cases sm <;> rfl

private theorem sameLocal_trans' {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have h1 := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h12
  simpa using h1.trans h23

private theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at h ⊢
  have h1 := congrArg (fun b => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h1
  exact h1.symm

private theorem setView_numRanks' (σ : DistState) (a : Agent) (b : BlockState) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

private theorem persistProdEntered_props (r sm : Fin 2) (v : Int) (σ : DistState) :
    (persistProdEntered r sm v σ).cell = σ.cell ∧
    (persistProdEntered r sm v σ).numRanks = σ.numRanks ∧
    (persistProdEntered r sm v σ).view (persistProd r sm) =
      (σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) ∧
    (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ (persistProdEntered r sm v σ)) := by
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl
    [.assign .int [] "__triton_dist_site0_result" (.constInt v)]
  have hrun : (Segment.ofStmts (persistProd r sm)
      [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).run σ =
      some (persistProdEntered r sm v σ) := by
    rw [Segment.ofStmts_run_view]
    simp [stepStmts, stepStmt, evalOp, persistProdEntered]
  have hwrites : (Segment.ofStmts (persistProd r sm)
      [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).writes σ = ∅ := by
    ext q; simp [Segment.ofStmts, stmtFoot, opReads]
  refine ⟨funext fun q => hseg.frame σ _ hrun q (by rw [hwrites]; exact Set.notMem_empty q),
    setView_numRanks' ..,
    DistState.view_setView (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl σ _ rfl rfl rfl,
    fun a hne => DistState.sameLocal_setView_ne σ hne _⟩

private theorem persistProdEntered_sameLocal_congr (r sm : Fin 2) (v : Int) {σ₁ σ₂ : DistState}
    (hloc : DistState.SameLocal (persistProd r sm) σ₁ σ₂) :
    DistState.SameLocal (persistProd r sm)
      (persistProdEntered r sm v σ₁) (persistProdEntered r sm v σ₂) := by
  have hp1 := (persistProdEntered_props r sm v σ₁).2.2.1
  have hp2 := (persistProdEntered_props r sm v σ₂).2.2.1
  unfold DistState.SameLocal at hloc ⊢
  rw [hp1, hp2]
  have hr : (σ₁.view (persistProd r sm)).regs = (σ₂.view (persistProd r sm)).regs := by
    simpa using congrArg BlockState.regs hloc
  have hpi : (σ₁.view (persistProd r sm)).pids = (σ₂.view (persistProd r sm)).pids := by
    simpa using congrArg BlockState.pids hloc
  have hu : (σ₁.view (persistProd r sm)).undef = (σ₂.view (persistProd r sm)).undef := by
    simpa using congrArg BlockState.undef hloc
  have hnp : (σ₁.view (persistProd r sm)).numPids = (σ₂.view (persistProd r sm)).numPids := by
    simpa using congrArg BlockState.numPids hloc
  cases h1 : σ₁.view (persistProd r sm)
  cases h2 : σ₂.view (persistProd r sm)
  rw [h1, h2] at hr hpi hu hnp
  simp only at hr hpi hu hnp
  subst hr; subst hpi; subst hu; subst hnp
  rfl

private theorem setView_persistProdEntered_eq (r sm : Fin 2) (v : Int) (σ : DistState) (b : BlockState) :
    (persistProdEntered r sm v σ).setView (persistProd r sm) b = σ.setView (persistProd r sm) b := by
  have hp := persistProdEntered_props r sm v σ
  have hcell : ((persistProdEntered r sm v σ).setView (persistProd r sm) b).cell =
      (σ.setView (persistProd r sm) b).cell := by
    funext q
    by_cases hvis : ViewName.Visible (persistProd r sm) q
    · simp only [DistState.setView, DistState.setSubView, persistProd]
      change (if h : ViewName.Visible (persistProd r sm) q then b.mem (ViewName.name (persistProd r sm) q h) q.offset else _) =
        (if h : ViewName.Visible (persistProd r sm) q then b.mem (ViewName.name (persistProd r sm) q h) q.offset else _)
      simp [hvis]
    · simp only [DistState.setView, DistState.setSubView, persistProd]
      change (if h : ViewName.Visible (persistProd r sm) q then b.mem (ViewName.name (persistProd r sm) q h) q.offset else (persistProdEntered r sm v σ).cell q) =
        (if h : ViewName.Visible (persistProd r sm) q then b.mem (ViewName.name (persistProd r sm) q h) q.offset else σ.cell q)
      simp [hvis, hp.1]
  have hctx : ((persistProdEntered r sm v σ).setView (persistProd r sm) b).context =
      (σ.setView (persistProd r sm) b).context := by
    funext a
    by_cases heq : a = persistProd r sm
    · subst heq
      have hvEnt := hp.2.2.1
      have huEnt : ((persistProdEntered r sm v σ).context (persistProd r sm)).undef =
          (σ.context (persistProd r sm)).undef := by
        have h := congrArg BlockState.undef hvEnt
        change ((persistProdEntered r sm v σ).context (persistProd r sm)).undef = _ at h; exact h
      have hnEnt : ((persistProdEntered r sm v σ).context (persistProd r sm)).numPids =
          (σ.context (persistProd r sm)).numPids := by
        have h := congrArg BlockState.numPids hvEnt
        change ((persistProdEntered r sm v σ).context (persistProd r sm)).numPids = _ at h; exact h
      have hsubA := DistState.subView_setSubView (persistProdEntered r sm v σ)
        (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl b
      have hsubB := DistState.subView_setSubView σ
        (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl b
      rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
      have hregsA : (((persistProdEntered r sm v σ).setSubView (persistProd r sm) b).context (persistProd r sm)).regs = b.regs :=
        congrArg BlockState.regs hsubA
      have hregsB : ((σ.setSubView (persistProd r sm) b).context (persistProd r sm)).regs = b.regs :=
        congrArg BlockState.regs hsubB
      have hundefA : (((persistProdEntered r sm v σ).setSubView (persistProd r sm) b).context (persistProd r sm)).undef =
          ((persistProdEntered r sm v σ).context (persistProd r sm)).undef :=
        congrArg BlockState.undef hsubA
      have hundefB : ((σ.setSubView (persistProd r sm) b).context (persistProd r sm)).undef =
          (σ.context (persistProd r sm)).undef :=
        congrArg BlockState.undef hsubB
      have hnumA : (((persistProdEntered r sm v σ).setSubView (persistProd r sm) b).context (persistProd r sm)).numPids =
          ((persistProdEntered r sm v σ).context (persistProd r sm)).numPids :=
        congrArg BlockState.numPids hsubA
      have hnumB : ((σ.setSubView (persistProd r sm) b).context (persistProd r sm)).numPids =
          (σ.context (persistProd r sm)).numPids :=
        congrArg BlockState.numPids hsubB
      cases h1 : ((persistProdEntered r sm v σ).setSubView (persistProd r sm) b).context (persistProd r sm)
      cases h2 : (σ.setSubView (persistProd r sm) b).context (persistProd r sm)
      rw [h1] at hregsA hundefA hnumA
      rw [h2] at hregsB hundefB hnumB
      simp only at hregsA hregsB hundefA hundefB hnumA hnumB
      congr 1
      · exact hregsA.trans hregsB.symm
      · exact (hundefA.trans huEnt).trans hundefB.symm
      · exact (hnumA.trans hnEnt).trans hnumB.symm
    · rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
      rw [DistState.context_setSubView_ne _ heq, DistState.context_setSubView_ne _ heq]
      simp only [persistProdEntered, DistState.setView_eq_setSubView]
      exact DistState.context_setSubView_ne _ heq _
  cases hL : (persistProdEntered r sm v σ).setView (persistProd r sm) b
  cases hR : σ.setView (persistProd r sm) b
  have hnr : ((persistProdEntered r sm v σ).setView (persistProd r sm) b).numRanks =
      (σ.setView (persistProd r sm) b).numRanks := by
    rw [setView_numRanks', setView_numRanks', hp.2.1]
  rw [hL, hR] at hcell hctx hnr
  simp only at hcell hctx hnr
  subst hnr; subst hcell; subst hctx; rfl

/-! #### Exact `agentProgramLocal` Segment Characterizations for All Persistent Cuts -/

private theorem agentProgramLocal_of_prepare_none (r sm : Fin 2) (cur : Cursor) (σ : DistState)
    {cut : CutResult} {code : List Stmt}
    (hprep : cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm)) = some cut)
    (hret : cur.returned.isNone = Bool.true)
    (hcode : cut.evaluated.code = code) :
    ((agentProgramLocal (persistLaunchArgs r sm)).segment cur).run σ =
      (stepStmts code (σ.view (persistProd r sm))).map (σ.setView (persistProd r sm)) ∧
    ((agentProgramLocal (persistLaunchArgs r sm)).segment cur).reads σ =
      (stmtsFoot code (σ.view (persistProd r sm))).1.image (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    ((agentProgramLocal (persistLaunchArgs r sm)).segment cur).writes σ =
      (stmtsFoot code (σ.view (persistProd r sm))).2.image (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next cur σ =
      match cut.next with
      | none => .finish
      | some (g, rest) =>
        .emitGroup (g.head.emission (persistProd r sm))
          (g.tail.map (SiteEvent.emission (persistProd r sm))) (rest.resume g) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · change (cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm))).bind
      (fun c => (if cur.returned.isNone then some σ
                 else (cur.enter (σ.view (persistProd r sm))).bind (fun entered => some (σ.setView (persistProd r sm) entered))).bind
        fun st => (Segment.ofStmts (persistProd r sm) c.evaluated.code).run st) = _
    rw [hprep, hret]; simp only [↓reduceIte, Option.bind_some, hcode, Segment.ofStmts_run_view]
  · change (match cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm)),
        (if cur.returned.isNone then some σ
         else (cur.enter (σ.view (persistProd r sm))).bind (fun entered => some (σ.setView (persistProd r sm) entered))) with
      | some c, some st => (Segment.ofStmts (persistProd r sm) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hprep, hret]; simp only [↓reduceIte, hcode, Segment.ofStmts]
    ext q; simp [Set.mem_image]
  · change (match cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm)),
        (if cur.returned.isNone then some σ
         else (cur.enter (σ.view (persistProd r sm))).bind (fun entered => some (σ.setView (persistProd r sm) entered))) with
      | some c, some st => (Segment.ofStmts (persistProd r sm) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hprep, hret]; simp only [↓reduceIte, hcode, Segment.ofStmts]
    ext q; simp [Set.mem_image]
  · change (match (cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm))).bind (·.next) with
      | none => Next.finish
      | some (g, rest) =>
        Next.emitGroup (g.head.emission (persistProd r sm))
          (g.tail.map (SiteEvent.emission (persistProd r sm))) (rest.resume g)) = _
    rw [hprep, Option.bind_some]

private theorem agentProgramLocal_of_prepare_some (r sm : Fin 2) (v : Int) (cur : Cursor) (σ : DistState)
    {cut : CutResult} {code : List Stmt}
    (hprep : cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm)) = some cut)
    (hret : cur.returned.isNone = Bool.false)
    (hent : cur.enter (σ.view (persistProd r sm)) =
      some ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v)))
    (hcode : cut.evaluated.code = code) :
    ((agentProgramLocal (persistLaunchArgs r sm)).segment cur).run σ =
      (stepStmts code ((persistProdEntered r sm v σ).view (persistProd r sm))).map (σ.setView (persistProd r sm)) ∧
    ((agentProgramLocal (persistLaunchArgs r sm)).segment cur).reads σ =
      (stmtsFoot code ((persistProdEntered r sm v σ).view (persistProd r sm))).1.image (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    ((agentProgramLocal (persistLaunchArgs r sm)).segment cur).writes σ =
      (stmtsFoot code ((persistProdEntered r sm v σ).view (persistProd r sm))).2.image (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next cur σ =
      match cut.next with
      | none => .finish
      | some (g, rest) =>
        .emitGroup (g.head.emission (persistProd r sm))
          (g.tail.map (SiteEvent.emission (persistProd r sm))) (rest.resume g) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · change (cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm))).bind
      (fun c => (if cur.returned.isNone then some σ
                 else (cur.enter (σ.view (persistProd r sm))).bind (fun entered => some (σ.setView (persistProd r sm) entered))).bind
        fun st => (Segment.ofStmts (persistProd r sm) c.evaluated.code).run st) = _
    rw [hprep, hret, hent]
    simp only [Bool.false_eq_true, ↓reduceIte, Option.bind_some, hcode, Segment.ofStmts_run_view]
    change (stepStmts code ((persistProdEntered r sm v σ).view (persistProd r sm))).map
      ((persistProdEntered r sm v σ).setView (persistProd r sm)) = _
    congr 1; funext b; exact setView_persistProdEntered_eq r sm v σ b
  · change (match cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm)),
        (if cur.returned.isNone then some σ
         else (cur.enter (σ.view (persistProd r sm))).bind (fun entered => some (σ.setView (persistProd r sm) entered))) with
      | some c, some st => (Segment.ofStmts (persistProd r sm) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hprep, hret, hent]
    simp only [Bool.false_eq_true, ↓reduceIte, Option.bind_some, hcode, Segment.ofStmts]
    change (fun p => ∃ a ∈ (stmtsFoot code ((persistProdEntered r sm v σ).view (persistProd r sm))).1,
      ViewName.address (persistProd r sm) a.1 a.2 = p) = _
    rfl
  · change (match cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm)),
        (if cur.returned.isNone then some σ
         else (cur.enter (σ.view (persistProd r sm))).bind (fun entered => some (σ.setView (persistProd r sm) entered))) with
      | some c, some st => (Segment.ofStmts (persistProd r sm) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hprep, hret, hent]
    simp only [Bool.false_eq_true, ↓reduceIte, Option.bind_some, hcode, Segment.ofStmts]
    change (fun p => ∃ a ∈ (stmtsFoot code ((persistProdEntered r sm v σ).view (persistProd r sm))).2,
      ViewName.address (persistProd r sm) a.1 a.2 = p) = _
    rfl
  · change (match (cur.prepare (persistLaunchArgs r sm) (σ.view (persistProd r sm))).bind (·.next) with
      | none => Next.finish
      | some (g, rest) =>
        Next.emitGroup (g.head.emission (persistProd r sm))
          (g.tail.map (SiteEvent.emission (persistProd r sm))) (rest.resume g)) = _
    rw [hprep, Option.bind_some]

private theorem persist_returned_isNone (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (pc : PersistProdPC) :
    (persistCursorOfMode cfg relOnly r sm pc).returned.isNone =
      match pc with
      | .start | .iter0Reset | .iter1Reset => Bool.true
      | .iter0AfterFirst | .iter0AfterLast | .iter1AfterFirst | .iter1AfterLast => Bool.false := by
  cases relOnly <;> cases pc <;> fin_cases r <;> fin_cases sm <;> rfl

private theorem persistProd_seg_start_eq (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (σ : DistState) (hg : PersistStartReady sm (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .start)
    base.run σ = ((stepStmts (persistStartCode cfg sm) (σ.view (persistProd r sm))).map
      (σ.setView (persistProd r sm))) ∧
    base.reads σ = (stmtsFoot (persistStartCode cfg sm) (σ.view (persistProd r sm))).1.image
      (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    base.writes σ = (stmtsFoot (persistStartCode cfg sm) (σ.view (persistProd r sm))).2.image
      (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .start) σ =
      .emitGroup ((gPersistCounterMode relOnly r 0).head.emission (persistProd r sm)) []
        (fun vs => (if relOnly then persistRelOnlyAfterCounter0Cursor cfg sm else persistAfterCounter0Cursor cfg sm).resume
          (gPersistCounterMode relOnly r 0) vs) := by
  have hret := persist_returned_isNone cfg relOnly r sm .start
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ := persist_start_prepare cfg r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    rw [h.2.2.2, hnext]; rfl
  · obtain ⟨cut, hprep, hcode, hnext⟩ := persistRelOnly_start_prepare cfg r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    rw [h.2.2.2, hnext]; rfl

private theorem persistProd_seg_iter0First_one_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter0AfterFirst)
    base.run σ = ((stepStmts (persistAfterCounterStmts cfg)
      ((persistProdEntered r sm 0 σ).view (persistProd r sm))).map (σ.setView (persistProd r sm))) ∧
    base.reads σ = ∅ ∧ base.writes σ = ∅ ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter0AfterFirst) σ = .finish := by
  have henter := persist_enter_after cfg relOnly r sm .iter0AfterFirst (σ.view (persistProd r sm))
  have hret := persist_returned_isNone cfg relOnly r sm .iter0AfterFirst
  have hview := (persistProdEntered_props r sm 0 σ).2.2.1
  have hg0 : PersistLoopGuard cfg 0 ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨_, _, _, _, _, _, _, _, hfoot⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 _ hg0 (BlockState.setReg_same ..)
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at henter hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter0AfterFirst_one_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 0 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter0AfterFirst_one_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 0 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]

private theorem persistProd_seg_iter0First_two_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm)))
    (ht : PersistTileReady sm (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter0AfterFirst)
    base.run σ = ((stepStmts (persistIter0FirstTwoCode cfg sm)
      ((persistProdEntered r sm 0 σ).view (persistProd r sm))).map (σ.setView (persistProd r sm))) ∧
    base.reads σ = (stmtsFoot (persistIter0FirstTwoCode cfg sm)
      ((persistProdEntered r sm 0 σ).view (persistProd r sm))).1.image
      (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    base.writes σ = (stmtsFoot (persistIter0FirstTwoCode cfg sm)
      ((persistProdEntered r sm 0 σ).view (persistProd r sm))).2.image
      (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter0AfterFirst) σ =
      .emitGroup ((gPersistCounterMode relOnly r 1).head.emission (persistProd r sm)) []
        (fun vs => (if relOnly then persistRelOnlyAfterCounter1Cursor cfg else persistAfterCounter1Cursor cfg).resume
          (gPersistCounterMode relOnly r 1) vs) := by
  have henter := persist_enter_after cfg relOnly r sm .iter0AfterFirst (σ.view (persistProd r sm))
  have hret := persist_returned_isNone cfg relOnly r sm .iter0AfterFirst
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at henter hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter0AfterFirst_two_prepare cfg htc r sm (σ.view (persistProd r sm)) hg ht
    have h := agentProgramLocal_of_prepare_some r sm 0 _ σ hprep hret henter hcode
    refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    rw [h.2.2.2, hnext]; rfl
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter0AfterFirst_two_prepare cfg htc r sm (σ.view (persistProd r sm)) hg ht
    have h := agentProgramLocal_of_prepare_some r sm 0 _ σ hprep hret henter hcode
    refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    rw [h.2.2.2, hnext]; rfl

private theorem persistProd_seg_iter0Last_eq (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (σ : DistState) (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter0AfterLast)
    base.run σ = ((stepStmts (persistAfterLastCode cfg)
      ((persistProdEntered r sm 1 σ).view (persistProd r sm))).map (σ.setView (persistProd r sm))) ∧
    base.reads σ = ∅ ∧ base.writes σ = ∅ ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter0AfterLast) σ =
      .emitGroup ((gProdBarrier r 0).head.emission (persistProd r sm)) []
        (fun vs => (if relOnly then persistRelOnlyAfterBarrier0Cursor cfg sm else persistAfterBarrier0Cursor cfg sm).resume
          (gProdBarrier r 0) vs) := by
  have henter := persist_enter_after cfg relOnly r sm .iter0AfterLast (σ.view (persistProd r sm))
  have hret := persist_returned_isNone cfg relOnly r sm .iter0AfterLast
  have hview := (persistProdEntered_props r sm 1 σ).2.2.1
  have hg1 : PersistLoopGuard cfg 0 ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, h1g, _, hf1⟩ :=
    persistAfterCounter_step_and_foot cfg 0 1 _ hg1 (BlockState.setReg_same ..)
  obtain ⟨_, _, _, _, _, _, _, _, _, hf2⟩ :=
    persistBeforeBarrier_step_and_foot cfg 0 s1 h1g
  have hfoot : stmtsFoot (persistAfterLastCode cfg)
      ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) = (∅, ∅) := by
    unfold persistAfterLastCode
    rw [stmtsFoot_append_some hs1, hf1, hf2]; simp [Foot.seq]
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at henter hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter0AfterLast_prepare cfg r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 1 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]; rfl
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter0AfterLast_prepare cfg r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 1 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]; rfl

private theorem persistProd_seg_iter0Reset_one_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter0Reset)
    base.run σ = ((stepStmts (persistResetStmts cfg) (σ.view (persistProd r sm))).map
      (σ.setView (persistProd r sm))) ∧
    base.reads σ = ∅ ∧ base.writes σ = {cntCell r.val 0} ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter0Reset) σ = .finish := by
  have hret := persist_returned_isNone cfg relOnly r sm .iter0Reset
  have hfoot := persistReset_foot cfg 0 (σ.view (persistProd r sm)) hg
  have haddr : ViewName.address (persistProd r sm) "gemm_counter" 0 = cntCell r.val 0 :=
    persistProd_viewAddr r sm "gemm_counter" 0 (Or.inr (Or.inr rfl))
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter0Reset_one_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hfoot]; simp
    · rw [h.2.2.1, hfoot, Set.image_singleton, haddr]
    · rw [h.2.2.2, hnext]
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter0Reset_one_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hfoot]; simp
    · rw [h.2.2.1, hfoot, Set.image_singleton, haddr]
    · rw [h.2.2.2, hnext]

private theorem persistProd_seg_iter0Reset_two_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm)))
    (ht : PersistTileReady sm (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter0Reset)
    base.run σ = ((stepStmts (persistIter0ResetTwoCode cfg sm) (σ.view (persistProd r sm))).map
      (σ.setView (persistProd r sm))) ∧
    base.reads σ = (stmtsFoot (persistIter0ResetTwoCode cfg sm) (σ.view (persistProd r sm))).1.image
      (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    base.writes σ = (stmtsFoot (persistIter0ResetTwoCode cfg sm) (σ.view (persistProd r sm))).2.image
      (fun c => ViewName.address (persistProd r sm) c.1 c.2) ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter0Reset) σ =
      .emitGroup ((gPersistCounterMode relOnly r 1).head.emission (persistProd r sm)) []
        (fun vs => (if relOnly then persistRelOnlyAfterCounter1Cursor cfg else persistAfterCounter1Cursor cfg).resume
          (gPersistCounterMode relOnly r 1) vs) := by
  have hret := persist_returned_isNone cfg relOnly r sm .iter0Reset
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter0Reset_two_prepare cfg htc r sm (σ.view (persistProd r sm)) hg ht
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    rw [h.2.2.2, hnext]; rfl
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter0Reset_two_prepare cfg htc r sm (σ.view (persistProd r sm)) hg ht
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    rw [h.2.2.2, hnext]; rfl

private theorem persistProd_seg_iter1First_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 1 (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter1AfterFirst)
    base.run σ = ((stepStmts (persistAfterCounterStmts cfg)
      ((persistProdEntered r sm 0 σ).view (persistProd r sm))).map (σ.setView (persistProd r sm))) ∧
    base.reads σ = ∅ ∧ base.writes σ = ∅ ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter1AfterFirst) σ = .finish := by
  have henter := persist_enter_after cfg relOnly r sm .iter1AfterFirst (σ.view (persistProd r sm))
  have hret := persist_returned_isNone cfg relOnly r sm .iter1AfterFirst
  have hview := (persistProdEntered_props r sm 0 σ).2.2.1
  have hg0 : PersistLoopGuard cfg 1 ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨_, _, _, _, _, _, _, _, hfoot⟩ :=
    persistAfterCounter_step_and_foot cfg 1 0 _ hg0 (BlockState.setReg_same ..)
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at henter hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter1AfterFirst_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 0 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter1AfterFirst_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 0 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]

private theorem persistProd_seg_iter1Last_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 1 (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter1AfterLast)
    base.run σ = ((stepStmts (persistAfterLastCode cfg)
      ((persistProdEntered r sm 1 σ).view (persistProd r sm))).map (σ.setView (persistProd r sm))) ∧
    base.reads σ = ∅ ∧ base.writes σ = ∅ ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter1AfterLast) σ =
      .emitGroup ((gProdBarrier r 1).head.emission (persistProd r sm)) []
        (fun vs => (if relOnly then persistRelOnlyAfterBarrier1Cursor cfg else persistAfterBarrier1Cursor cfg).resume
          (gProdBarrier r 1) vs) := by
  have henter := persist_enter_after cfg relOnly r sm .iter1AfterLast (σ.view (persistProd r sm))
  have hret := persist_returned_isNone cfg relOnly r sm .iter1AfterLast
  have hview := (persistProdEntered_props r sm 1 σ).2.2.1
  have hg1 : PersistLoopGuard cfg 1 ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, h1g, _, hf1⟩ :=
    persistAfterCounter_step_and_foot cfg 1 1 _ hg1 (BlockState.setReg_same ..)
  obtain ⟨_, _, _, _, _, _, _, _, _, hf2⟩ :=
    persistBeforeBarrier_step_and_foot cfg 1 s1 h1g
  have hfoot : stmtsFoot (persistAfterLastCode cfg)
      ((σ.view (persistProd r sm)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) = (∅, ∅) := by
    unfold persistAfterLastCode
    rw [stmtsFoot_append_some hs1, hf1, hf2]; simp [Foot.seq]
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at henter hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter1AfterLast_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 1 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]; rfl
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter1AfterLast_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_some r sm 1 _ σ hprep hret henter hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hview, hfoot]; simp
    · rw [h.2.2.1, hview, hfoot]; simp
    · rw [h.2.2.2, hnext]; rfl

private theorem persistProd_seg_iter1Reset_eq (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 1 (σ.view (persistProd r sm))) :
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment
      (persistCursorOfMode cfg relOnly r sm .iter1Reset)
    base.run σ = ((stepStmts (persistResetStmts cfg) (σ.view (persistProd r sm))).map
      (σ.setView (persistProd r sm))) ∧
    base.reads σ = ∅ ∧ base.writes σ = {cntCell r.val 1} ∧
    (agentProgramLocal (persistLaunchArgs r sm)).next
      (persistCursorOfMode cfg relOnly r sm .iter1Reset) σ = .finish := by
  have hret := persist_returned_isNone cfg relOnly r sm .iter1Reset
  have hfoot := persistReset_foot cfg 1 (σ.view (persistProd r sm)) hg
  have haddr : ViewName.address (persistProd r sm) "gemm_counter" 1 = cntCell r.val 1 :=
    persistProd_viewAddr r sm "gemm_counter" 1 (Or.inr (Or.inr rfl))
  cases relOnly <;> simp only [persistCursorOfMode, Bool.false_eq_true, ↓reduceIte] at hret ⊢
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persist_iter1Reset_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hfoot]; simp
    · rw [h.2.2.1, hfoot, Set.image_singleton, haddr]
    · rw [h.2.2.2, hnext]
  · obtain ⟨cut, hprep, hcode, hnext⟩ :=
      persistRelOnly_iter1Reset_prepare cfg htc r sm (σ.view (persistProd r sm)) hg
    have h := agentProgramLocal_of_prepare_none r sm _ σ hprep hret hcode
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1, hfoot]; simp
    · rw [h.2.2.1, hfoot, Set.image_singleton, haddr]
    · rw [h.2.2.2, hnext]

/-! #### Guarded `AgentProgram` & Unified `Launch` (`reach := .global`) -/

private def mapPersistProdNext (twoChunks : Bool) (pc : PersistProdPC) : Next Cursor → Next PersistProdPC
  | .finish => .finish
  | .emitGroup h t _ =>
    match pc with
    | .start => .emitGroup h t (fun vs => match vs with | [some (.of .nat 1)] => .iter0AfterLast | _ => .iter0AfterFirst)
    | .iter0AfterFirst =>
      if twoChunks then
        .emitGroup h t (fun vs => match vs with | [some (.of .nat 1)] => .iter1AfterLast | _ => .iter1AfterFirst)
      else .finish
    | .iter0AfterLast => .emitGroup h t (fun _ => .iter0Reset)
    | .iter0Reset =>
      if twoChunks then
        .emitGroup h t (fun vs => match vs with | [some (.of .nat 1)] => .iter1AfterLast | _ => .iter1AfterFirst)
      else .finish
    | .iter1AfterLast => .emitGroup h t (fun _ => .iter1Reset)
    | .iter1AfterFirst | .iter1Reset => .finish

private def persistGuardAddrsOf (twoChunks : Bool) (r sm : Fin 2) : PersistProdPC → Set Addr
  | .start => persistStartGuardAddrs r sm
  | .iter0AfterFirst | .iter0Reset => if twoChunks then persistTileGuardAddrs r sm else ∅
  | .iter0AfterLast | .iter1AfterFirst | .iter1AfterLast | .iter1Reset => ∅

private theorem persistGuardAddrsOf_subset_input (twoChunks : Bool) (r sm : Fin 2) (pc : PersistProdPC) :
    persistGuardAddrsOf twoChunks r sm pc ⊆ {q : Addr | IsPersistInputAddr q} := by
  cases pc with
  | start => exact persistStartGuardAddrs_subset_input r sm
  | iter0AfterFirst | iter0Reset =>
    cases twoChunks
    · simp [persistGuardAddrsOf]
    · simpa [persistGuardAddrsOf] using persistTileGuardAddrs_subset_input r sm
  | _ => simp [persistGuardAddrsOf]

private theorem persistPcGuard_of_agree (cfg : PersistConfig) (r sm : Fin 2) (pc : PersistProdPC)
    {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (persistGuardAddrsOf cfg.twoChunks r sm pc) σ₁ σ₂)
    (hl : DistState.SameLocal (persistProd r sm) σ₁ σ₂) :
    PersistPcGuard cfg sm pc (σ₁.view (persistProd r sm)) ↔
      PersistPcGuard cfg sm pc (σ₂.view (persistProd r sm)) := by
  cases pc with
  | start => exact persistStartReady_of_agree hag hl
  | iter0AfterFirst | iter0Reset =>
    have hlg : PersistLoopGuard cfg 0 (σ₁.view (persistProd r sm)) ↔
        PersistLoopGuard cfg 0 (σ₂.view (persistProd r sm)) :=
      ⟨persistLoopGuard_of_sameLocal hl, persistLoopGuard_of_sameLocal (sameLocal_symm' hl)⟩
    cases htc : cfg.twoChunks
    · simp [PersistPcGuard, htc, hlg]
    · simp only [persistGuardAddrsOf, htc, ↓reduceIte] at hag
      have ht := persistTileReady_of_agree (r := r) (sm := sm) hag
      simp [PersistPcGuard, htc, hlg, ht]
  | iter0AfterLast =>
    exact ⟨persistLoopGuard_of_sameLocal hl, persistLoopGuard_of_sameLocal (sameLocal_symm' hl)⟩
  | iter1AfterFirst | iter1AfterLast | iter1Reset =>
    have hlg : PersistLoopGuard cfg 1 (σ₁.view (persistProd r sm)) ↔
        PersistLoopGuard cfg 1 (σ₂.view (persistProd r sm)) :=
      ⟨persistLoopGuard_of_sameLocal hl, persistLoopGuard_of_sameLocal (sameLocal_symm' hl)⟩
    simp [PersistPcGuard, hlg]

open Classical in
/-- Guarded `agentProgramLocal`-backed compiled persistent producer SM program parameterized by
`relOnly`: `false` = repaired `d5PersistBody cfg`, `true` = release-only `d5PersistRelOnlyBody cfg`. -/
def persistProdProgramMode (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2) :
    AgentProgram PersistProdPC where
  segment pc :=
    let base := (agentProgramLocal (persistLaunchArgs r sm)).segment (persistCursorOfMode cfg relOnly r sm pc)
    let G := persistGuardAddrsOf cfg.twoChunks r sm pc
    { agent := persistProd r sm
      run := fun σ => if PersistPcGuard cfg sm pc (σ.view (persistProd r sm)) then base.run σ else none
      reads := fun σ => if PersistPcGuard cfg sm pc (σ.view (persistProd r sm)) then base.reads σ ∪ G else G
      writes := fun σ => if PersistPcGuard cfg sm pc (σ.view (persistProd r sm)) then base.writes σ else ∅ }
  next pc σ :=
    if PersistPcGuard cfg sm pc (σ.view (persistProd r sm)) then
      mapPersistProdNext cfg.twoChunks pc ((agentProgramLocal (persistLaunchArgs r sm)).next
        (persistCursorOfMode cfg relOnly r sm pc) σ)
    else .finish

/-- Repaired compiled persistent producer SM program (`d5PersistBody cfg`). -/
abbrev persistProdProgram (cfg : PersistConfig) (r sm : Fin 2) : AgentProgram PersistProdPC :=
  persistProdProgramMode cfg Bool.false r sm

theorem persistProdProgramMode_next_of_guard (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (pc : PersistProdPC) (σ : DistState)
    (hg : PersistPcGuard cfg sm pc (σ.view (persistProd r sm))) :
    (persistProdProgramMode cfg relOnly r sm).next pc σ =
      match pc with
      | .start => .emitGroup ((gPersistCounterMode relOnly r 0).head.emission (persistProd r sm)) []
          (fun vs => match vs with | [some (.of .nat 1)] => .iter0AfterLast | _ => .iter0AfterFirst)
      | .iter0AfterFirst =>
        if cfg.twoChunks then
          .emitGroup ((gPersistCounterMode relOnly r 1).head.emission (persistProd r sm)) []
            (fun vs => match vs with | [some (.of .nat 1)] => .iter1AfterLast | _ => .iter1AfterFirst)
        else .finish
      | .iter0AfterLast =>
        .emitGroup ((gProdBarrier r 0).head.emission (persistProd r sm)) [] (fun _ => .iter0Reset)
      | .iter0Reset =>
        if cfg.twoChunks then
          .emitGroup ((gPersistCounterMode relOnly r 1).head.emission (persistProd r sm)) []
            (fun vs => match vs with | [some (.of .nat 1)] => .iter1AfterLast | _ => .iter1AfterFirst)
        else .finish
      | .iter1AfterFirst => .finish
      | .iter1AfterLast =>
        .emitGroup ((gProdBarrier r 1).head.emission (persistProd r sm)) [] (fun _ => .iter1Reset)
      | .iter1Reset => .finish := by
  cases pc with
  | start =>
    have h := persistProd_seg_start_eq cfg relOnly r sm σ hg
    simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext]
  | iter0AfterFirst =>
    cases htc : cfg.twoChunks
    · have h := persistProd_seg_iter0First_one_eq cfg htc relOnly r sm σ hg.1
      simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext, htc, Bool.false_eq_true, ↓reduceIte]
    · have h := persistProd_seg_iter0First_two_eq cfg htc relOnly r sm σ hg.1 (hg.2 htc)
      simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext, htc, ↓reduceIte]
  | iter0AfterLast =>
    have h := persistProd_seg_iter0Last_eq cfg relOnly r sm σ hg
    simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext]
  | iter0Reset =>
    cases htc : cfg.twoChunks
    · have h := persistProd_seg_iter0Reset_one_eq cfg htc relOnly r sm σ hg.1
      simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext, htc, Bool.false_eq_true, ↓reduceIte]
    · have h := persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm σ hg.1 (hg.2 htc)
      simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext, htc, ↓reduceIte]
  | iter1AfterFirst =>
    have h := persistProd_seg_iter1First_eq cfg hg.1 relOnly r sm σ hg.2
    simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext]
  | iter1AfterLast =>
    have h := persistProd_seg_iter1Last_eq cfg hg.1 relOnly r sm σ hg.2
    simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext]
  | iter1Reset =>
    have h := persistProd_seg_iter1Reset_eq cfg hg.1 relOnly r sm σ hg.2
    simp only [persistProdProgramMode, if_pos hg, h.2.2.2, mapPersistProdNext]

theorem persistProdProgramMode_nextLocal (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2) :
    (persistProdProgramMode cfg relOnly r sm).NextLocal := by
  intro pc σ τ hag hloc
  have hagG : DistState.AgreesOn (persistGuardAddrsOf cfg.twoChunks r sm pc) σ τ := by
    intro q hq
    apply hag q
    by_cases hg : PersistPcGuard cfg sm pc (σ.view (persistProd r sm))
    · simp only [persistProdProgramMode, hg, ↓reduceIte]; exact Or.inr hq
    · simp only [persistProdProgramMode, hg, ↓reduceIte]; exact hq
  have hiff := persistPcGuard_of_agree cfg r sm pc hagG hloc
  by_cases hg : PersistPcGuard cfg sm pc (σ.view (persistProd r sm))
  · have hg2 := hiff.mp hg
    rw [persistProdProgramMode_next_of_guard cfg relOnly r sm pc σ hg,
        persistProdProgramMode_next_of_guard cfg relOnly r sm pc τ hg2]
    cases pc <;> rfl
  · have hg2 : ¬ PersistPcGuard cfg sm pc (τ.view (persistProd r sm)) := fun h => hg (hiff.mpr h)
    simp [persistProdProgramMode, hg, hg2]

open Classical in
private theorem guarded_persist_footprintSound (a : Agent) (G : Set Addr) (Q : DistState → Prop)
    (hQ : ∀ σ₁ σ₂, DistState.AgreesOn G σ₁ σ₂ → DistState.SameLocal a σ₁ σ₂ → (Q σ₁ ↔ Q σ₂))
    (base : Segment)
    (hfs : ∀ σ, Q σ →
      (∀ s', base.run σ = some s' →
        (∀ q, q ∉ base.writes σ → s'.cell q = σ.cell q) ∧
        ((∃ b, s' = σ.setView a b) ∧
          ∀ c : Agent, ¬ c.within a → ¬ a.within c → DistState.SameLocal c σ s')) ∧
      (∀ τ, Q τ → DistState.AgreesOn (base.reads σ) σ τ → DistState.SameLocal a σ τ →
        base.reads τ = base.reads σ ∧ base.writes τ = base.writes σ ∧
        ∀ s', base.run σ = some s' →
          ∃ t', base.run τ = some t' ∧ DistState.AgreesOn (base.writes σ) s' t' ∧
            DistState.SameLocal a s' t')) :
    Segment.FootprintSound
      { agent := a
        run := fun σ => if Q σ then base.run σ else none
        reads := fun σ => if Q σ then base.reads σ ∪ G else G
        writes := fun σ => if Q σ then base.writes σ else ∅ } := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ s' hrun q hnq
    by_cases hq : Q σ
    · simp only [hq, ↓reduceIte] at hrun hnq
      exact ((hfs σ hq).1 s' hrun).1 q hnq
    · simp [hq] at hrun
  · intro σ s' hrun
    by_cases hq : Q σ
    · simp only [hq, ↓reduceIte] at hrun
      exact ((hfs σ hq).1 s' hrun).2
    · simp [hq] at hrun
  · intro σ τ hag hloc
    have hagG : DistState.AgreesOn G σ τ := fun q hq => by
      apply hag q; by_cases hq' : Q σ <;> simp [hq', hq]
    have hiff := hQ σ τ hagG hloc
    by_cases hq : Q σ
    · have hq2 := hiff.mp hq
      have hagB : DistState.AgreesOn (base.reads σ) σ τ := fun q h => hag q (by simp [hq, h])
      obtain ⟨hr, hw, hrun⟩ := (hfs σ hq).2 τ hq2 hagB hloc
      refine ⟨by simp [hq, hq2, hr], by simp [hq, hq2, hw], fun s' hs' => ?_⟩
      simp only [hq, ↓reduceIte] at hs'
      obtain ⟨t', ht', hagW, hloc'⟩ := hrun s' hs'
      exact ⟨t', by simp [hq2, ht'], by simpa [hq] using hagW, hloc'⟩
    · have hq2 : ¬ Q τ := fun h => hq (hiff.mpr h)
      exact ⟨by simp [hq, hq2], by simp [hq, hq2], fun _ hs' => by simp [hq] at hs'⟩

private theorem stmts_sound_pair (r sm : Fin 2) (code : List Stmt) (σ : DistState)
    (base : Segment)
    (hrunS : base.run σ = (stepStmts code (σ.view (persistProd r sm))).map (σ.setView (persistProd r sm)))
    (hreadsS : base.reads σ = (stmtsFoot code (σ.view (persistProd r sm))).1.image (fun c => ViewName.address (persistProd r sm) c.1 c.2))
    (hwritesS : base.writes σ = (stmtsFoot code (σ.view (persistProd r sm))).2.image (fun c => ViewName.address (persistProd r sm) c.1 c.2))
    {Q : DistState → Prop}
    (hrunT : ∀ τ, Q τ → base.run τ = (stepStmts code (τ.view (persistProd r sm))).map (τ.setView (persistProd r sm)))
    (hreadsT : ∀ τ, Q τ → base.reads τ = (stmtsFoot code (τ.view (persistProd r sm))).1.image (fun c => ViewName.address (persistProd r sm) c.1 c.2))
    (hwritesT : ∀ τ, Q τ → base.writes τ = (stmtsFoot code (τ.view (persistProd r sm))).2.image (fun c => ViewName.address (persistProd r sm) c.1 c.2)) :
    (∀ s', base.run σ = some s' →
      (∀ q, q ∉ base.writes σ → s'.cell q = σ.cell q) ∧
      ((∃ b, s' = σ.setView (persistProd r sm) b) ∧
        ∀ c : Agent, ¬ c.within (persistProd r sm) → ¬ (persistProd r sm).within c → DistState.SameLocal c σ s')) ∧
    (∀ τ, Q τ → DistState.AgreesOn (base.reads σ) σ τ → DistState.SameLocal (persistProd r sm) σ τ →
      base.reads τ = base.reads σ ∧ base.writes τ = base.writes σ ∧
      ∀ s', base.run σ = some s' →
        ∃ t', base.run τ = some t' ∧ DistState.AgreesOn (base.writes σ) s' t' ∧
          DistState.SameLocal (persistProd r sm) s' t') := by
  let a := persistProd r sm
  have hfs := Segment.ofStmts_footprintSound_of_cta (a := a) (c := ⟨r.val, [sm.val]⟩) rfl code
  have hreads_ofStmts : ∀ s : DistState, (Segment.ofStmts a code).reads s =
      (stmtsFoot code (s.view a)).1.image (fun c => ViewName.address a c.1 c.2) := fun s => by
    ext q; simp [Segment.ofStmts, Set.mem_image]
  have hwrites_ofStmts : ∀ s : DistState, (Segment.ofStmts a code).writes s =
      (stmtsFoot code (s.view a)).2.image (fun c => ViewName.address a c.1 c.2) := fun s => by
    ext q; simp [Segment.ofStmts, Set.mem_image]
  refine ⟨fun s' hrun => ?_, fun τ hqτ hag hloc => ?_⟩
  · have hrun' : (Segment.ofStmts a code).run σ = some s' := by
      rw [Segment.ofStmts_run_view]; exact hrunS ▸ hrun
    refine ⟨fun q hnq => hfs.frame σ s' hrun' q (by rw [hwrites_ofStmts, ← hwritesS]; exact hnq),
      hfs.confined σ s' hrun'⟩
  · have hag' : DistState.AgreesOn ((Segment.ofStmts a code).reads σ) σ τ := by
      rw [hreads_ofStmts, ← hreadsS]; exact hag
    obtain ⟨hr, hw, hdet⟩ := hfs.reads_determine σ τ hag' hloc
    rw [hreadsT τ hqτ, hreadsS, hwritesT τ hqτ, hwritesS, hrunS, hrunT τ hqτ]
    refine ⟨by rw [← hreads_ofStmts, ← hreads_ofStmts]; exact hr,
            by rw [← hwrites_ofStmts, ← hwrites_ofStmts]; exact hw, fun s' hs' => ?_⟩
    have hrun' : (Segment.ofStmts a code).run σ = some s' := by
      rw [Segment.ofStmts_run_view]; exact hs'
    obtain ⟨t', ht', hagW, hloc'⟩ := hdet s' hrun'
    rw [Segment.ofStmts_run_view] at ht'
    exact ⟨t', ht', by rw [← hwrites_ofStmts]; exact hagW, hloc'⟩

private theorem entered_stmts_sound_pair (r sm : Fin 2) (v : Int) (code : List Stmt) (σ : DistState)
    (base : Segment)
    (hrunS : base.run σ = (stepStmts code ((persistProdEntered r sm v σ).view (persistProd r sm))).map (σ.setView (persistProd r sm)))
    (hreadsS : base.reads σ = (stmtsFoot code ((persistProdEntered r sm v σ).view (persistProd r sm))).1.image (fun c => ViewName.address (persistProd r sm) c.1 c.2))
    (hwritesS : base.writes σ = (stmtsFoot code ((persistProdEntered r sm v σ).view (persistProd r sm))).2.image (fun c => ViewName.address (persistProd r sm) c.1 c.2))
    {Q : DistState → Prop}
    (hrunT : ∀ τ, Q τ → base.run τ = (stepStmts code ((persistProdEntered r sm v τ).view (persistProd r sm))).map (τ.setView (persistProd r sm)))
    (hreadsT : ∀ τ, Q τ → base.reads τ = (stmtsFoot code ((persistProdEntered r sm v τ).view (persistProd r sm))).1.image (fun c => ViewName.address (persistProd r sm) c.1 c.2))
    (hwritesT : ∀ τ, Q τ → base.writes τ = (stmtsFoot code ((persistProdEntered r sm v τ).view (persistProd r sm))).2.image (fun c => ViewName.address (persistProd r sm) c.1 c.2)) :
    (∀ s', base.run σ = some s' →
      (∀ q, q ∉ base.writes σ → s'.cell q = σ.cell q) ∧
      ((∃ b, s' = σ.setView (persistProd r sm) b) ∧
        ∀ c : Agent, ¬ c.within (persistProd r sm) → ¬ (persistProd r sm).within c → DistState.SameLocal c σ s')) ∧
    (∀ τ, Q τ → DistState.AgreesOn (base.reads σ) σ τ → DistState.SameLocal (persistProd r sm) σ τ →
      base.reads τ = base.reads σ ∧ base.writes τ = base.writes σ ∧
      ∀ s', base.run σ = some s' →
        ∃ t', base.run τ = some t' ∧ DistState.AgreesOn (base.writes σ) s' t' ∧
          DistState.SameLocal (persistProd r sm) s' t') := by
  let a := persistProd r sm
  let σe := persistProdEntered r sm v σ
  have hfs := Segment.ofStmts_footprintSound_of_cta (a := a) (c := ⟨r.val, [sm.val]⟩) rfl code
  have hpe := persistProdEntered_props r sm v σ
  have hreads_ofStmts : ∀ s : DistState, (Segment.ofStmts a code).reads s =
      (stmtsFoot code (s.view a)).1.image (fun c => ViewName.address a c.1 c.2) := fun s => by
    ext q; simp [Segment.ofStmts, Set.mem_image]
  have hwrites_ofStmts : ∀ s : DistState, (Segment.ofStmts a code).writes s =
      (stmtsFoot code (s.view a)).2.image (fun c => ViewName.address a c.1 c.2) := fun s => by
    ext q; simp [Segment.ofStmts, Set.mem_image]
  refine ⟨fun s' hrun => ?_, fun τ hqτ hag hloc => ?_⟩
  · have hsetS : ∀ b, σ.setView a b = σe.setView a b := fun b => (setView_persistProdEntered_eq r sm v σ b).symm
    have hrun' : (Segment.ofStmts a code).run σe = some s' := by
      rw [Segment.ofStmts_run_view]; simpa [hrunS, hsetS, a, σe] using hrun
    obtain ⟨⟨b, hb⟩, hconf⟩ := hfs.confined σe s' hrun'
    refine ⟨fun q hnq => by
        rw [← congrFun hpe.1 q]
        exact hfs.frame σe s' hrun' q (by rw [hwrites_ofStmts, ← hwritesS]; exact hnq),
      ⟨⟨b, by rw [hb]; simpa [Segment.ofStmts, σe, a] using setView_persistProdEntered_eq r sm v σ b⟩, fun c hnc1 hnc2 => ?_⟩⟩
    have hne : c ≠ a := fun heq => hnc1 (by subst heq; exact agent_within_refl a)
    exact sameLocal_trans' (DistState.sameLocal_setView_ne σ hne _) (hconf c hnc1 hnc2)
  · let τe := persistProdEntered r sm v τ
    have hpet := persistProdEntered_props r sm v τ
    have hag' : DistState.AgreesOn ((Segment.ofStmts a code).reads σe) σe τe := by
      intro q hq
      rw [hpe.1, hpet.1]
      exact hag q (by rw [hreadsS, ← hreads_ofStmts]; exact hq)
    have hloc' := persistProdEntered_sameLocal_congr r sm v hloc
    obtain ⟨hr, hw, hdet⟩ := hfs.reads_determine σe τe hag' hloc'
    rw [hreadsT τ hqτ, hreadsS, hwritesT τ hqτ, hwritesS, hrunS, hrunT τ hqτ]
    refine ⟨by rw [← hreads_ofStmts, ← hreads_ofStmts]; exact hr,
            by rw [← hwrites_ofStmts, ← hwrites_ofStmts]; exact hw, fun s' hs' => ?_⟩
    have hsetS : ∀ b, σ.setView a b = σe.setView a b := fun b => (setView_persistProdEntered_eq r sm v σ b).symm
    have hsetT : ∀ b, τ.setView a b = τe.setView a b := fun b => (setView_persistProdEntered_eq r sm v τ b).symm
    have hrun' : (Segment.ofStmts a code).run σe = some s' := by
      rw [Segment.ofStmts_run_view]; simpa [hsetS, a, σe] using hs'
    obtain ⟨t', ht', hagW, hloc'⟩ := hdet s' hrun'
    rw [Segment.ofStmts_run_view] at ht'
    exact ⟨t', by simpa [hsetT, a, τe] using ht', by rw [← hwrites_ofStmts]; exact hagW, hloc'⟩

private theorem entered_pure_sound_pair (r sm : Fin 2) (v : Int) (code : List Stmt) (σ : DistState)
    (base : Segment) {Q : DistState → Prop}
    (hfoot : ∀ τ, Q τ → stmtsFoot code ((persistProdEntered r sm v τ).view (persistProd r sm)) = (∅, ∅))
    (hseg : ∀ τ, Q τ →
      base.run τ = (stepStmts code ((persistProdEntered r sm v τ).view (persistProd r sm))).map (τ.setView (persistProd r sm)) ∧
      base.reads τ = ∅ ∧ base.writes τ = ∅)
    (hqσ : Q σ) :
    (∀ s', base.run σ = some s' →
      (∀ q, q ∉ base.writes σ → s'.cell q = σ.cell q) ∧
      ((∃ b, s' = σ.setView (persistProd r sm) b) ∧
        ∀ c : Agent, ¬ c.within (persistProd r sm) → ¬ (persistProd r sm).within c → DistState.SameLocal c σ s')) ∧
    (∀ τ, Q τ → DistState.AgreesOn (base.reads σ) σ τ → DistState.SameLocal (persistProd r sm) σ τ →
      base.reads τ = base.reads σ ∧ base.writes τ = base.writes σ ∧
      ∀ s', base.run σ = some s' →
        ∃ t', base.run τ = some t' ∧ DistState.AgreesOn (base.writes σ) s' t' ∧
          DistState.SameLocal (persistProd r sm) s' t') :=
  entered_stmts_sound_pair r sm v code σ base
    (hseg σ hqσ).1
    (by rw [(hseg σ hqσ).2.1, hfoot σ hqσ]; simp)
    (by rw [(hseg σ hqσ).2.2, hfoot σ hqσ]; simp)
    (fun τ h => (hseg τ h).1)
    (fun τ h => by rw [(hseg τ h).2.1, hfoot τ h]; simp)
    (fun τ h => by rw [(hseg τ h).2.2, hfoot τ h]; simp)

theorem persistProdProgramMode_footprintSound (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (pc : PersistProdPC) :
    ((persistProdProgramMode cfg relOnly r sm).segment pc).FootprintSound := by
  let a := persistProd r sm
  let base := (agentProgramLocal (persistLaunchArgs r sm)).segment (persistCursorOfMode cfg relOnly r sm pc)
  let G := persistGuardAddrsOf cfg.twoChunks r sm pc
  let Q : DistState → Prop := fun σ => PersistPcGuard cfg sm pc (σ.view a)
  apply guarded_persist_footprintSound a G Q
    (fun σ₁ σ₂ hag hl => persistPcGuard_of_agree cfg r sm pc hag hl) base
  intro σ hq
  cases pc with
  | start =>
    have hS := persistProd_seg_start_eq cfg relOnly r sm σ hq
    exact stmts_sound_pair r sm (persistStartCode cfg sm) σ base hS.1 hS.2.1 hS.2.2.1
      (fun τ h => (persistProd_seg_start_eq cfg relOnly r sm τ h).1)
      (fun τ h => (persistProd_seg_start_eq cfg relOnly r sm τ h).2.1)
      (fun τ h => (persistProd_seg_start_eq cfg relOnly r sm τ h).2.2.1)
  | iter0AfterFirst =>
    cases htc : cfg.twoChunks
    · apply entered_pure_sound_pair r sm 0 (persistAfterCounterStmts cfg) σ base (Q := Q)
      · intro τ hτ
        have hview := (persistProdEntered_props r sm 0 τ).2.2.1
        rw [hview]
        have hg0 : PersistLoopGuard cfg 0 ((τ.view a).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) :=
          ⟨hasReg_setReg_ne (by decide) hτ.1.1, hasReg_setReg_ne (by decide) hτ.1.2.1,
           hasReg_setReg_ne (by decide) hτ.1.2.2.1, hasReg_setReg_ne (by decide) hτ.1.2.2.2.1,
           hasReg_setReg_ne (by decide) hτ.1.2.2.2.2⟩
        exact (persistAfterCounter_step_and_foot cfg 0 0 _ hg0 (BlockState.setReg_same ..)).choose_spec.2.2.2.2.2.2.2
      · intro τ hτ
        have h := persistProd_seg_iter0First_one_eq cfg htc relOnly r sm τ hτ.1
        exact ⟨h.1, h.2.1, h.2.2.1⟩
      · exact hq
    · have hS := persistProd_seg_iter0First_two_eq cfg htc relOnly r sm σ hq.1 (hq.2 htc)
      exact entered_stmts_sound_pair r sm 0 (persistIter0FirstTwoCode cfg sm) σ base hS.1 hS.2.1 hS.2.2.1
        (fun τ h => (persistProd_seg_iter0First_two_eq cfg htc relOnly r sm τ h.1 (h.2 htc)).1)
        (fun τ h => (persistProd_seg_iter0First_two_eq cfg htc relOnly r sm τ h.1 (h.2 htc)).2.1)
        (fun τ h => (persistProd_seg_iter0First_two_eq cfg htc relOnly r sm τ h.1 (h.2 htc)).2.2.1)
  | iter0AfterLast =>
    apply entered_pure_sound_pair r sm 1 (persistAfterLastCode cfg) σ base (Q := Q)
    · intro τ hτ
      have hview := (persistProdEntered_props r sm 1 τ).2.2.1
      rw [hview]
      have hg1 : PersistLoopGuard cfg 0 ((τ.view a).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) :=
        ⟨hasReg_setReg_ne (by decide) hτ.1, hasReg_setReg_ne (by decide) hτ.2.1,
         hasReg_setReg_ne (by decide) hτ.2.2.1, hasReg_setReg_ne (by decide) hτ.2.2.2.1,
         hasReg_setReg_ne (by decide) hτ.2.2.2.2⟩
      obtain ⟨s1, hs1, _, _, _, _, h1g, _, hf1⟩ :=
        persistAfterCounter_step_and_foot cfg 0 1 _ hg1 (BlockState.setReg_same ..)
      obtain ⟨_, _, _, _, _, _, _, _, _, hf2⟩ := persistBeforeBarrier_step_and_foot cfg 0 s1 h1g
      unfold persistAfterLastCode; rw [stmtsFoot_append_some hs1, hf1, hf2]; simp [Foot.seq]
    · intro τ hτ
      have h := persistProd_seg_iter0Last_eq cfg relOnly r sm τ hτ
      exact ⟨h.1, h.2.1, h.2.2.1⟩
    · exact hq
  | iter0Reset =>
    cases htc : cfg.twoChunks
    · have hS := persistProd_seg_iter0Reset_one_eq cfg htc relOnly r sm σ hq.1
      have haddr : ViewName.address a "gemm_counter" 0 = cntCell r.val 0 :=
        persistProd_viewAddr r sm "gemm_counter" 0 (Or.inr (Or.inr rfl))
      exact stmts_sound_pair r sm (persistResetStmts cfg) σ base hS.1
        (by rw [hS.2.1, persistReset_foot cfg 0 _ hq.1]; simp)
        (by rw [hS.2.2.1, persistReset_foot cfg 0 _ hq.1, Set.image_singleton, haddr])
        (fun τ h => (persistProd_seg_iter0Reset_one_eq cfg htc relOnly r sm τ h.1).1)
        (fun τ h => by rw [(persistProd_seg_iter0Reset_one_eq cfg htc relOnly r sm τ h.1).2.1, persistReset_foot cfg 0 _ h.1]; simp)
        (fun τ h => by rw [(persistProd_seg_iter0Reset_one_eq cfg htc relOnly r sm τ h.1).2.2.1, persistReset_foot cfg 0 _ h.1, Set.image_singleton, haddr])
    · have hS := persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm σ hq.1 (hq.2 htc)
      exact stmts_sound_pair r sm (persistIter0ResetTwoCode cfg sm) σ base hS.1 hS.2.1 hS.2.2.1
        (fun τ h => (persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm τ h.1 (h.2 htc)).1)
        (fun τ h => (persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm τ h.1 (h.2 htc)).2.1)
        (fun τ h => (persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm τ h.1 (h.2 htc)).2.2.1)
  | iter1AfterFirst =>
    apply entered_pure_sound_pair r sm 0 (persistAfterCounterStmts cfg) σ base (Q := Q)
    · intro τ hτ
      have hview := (persistProdEntered_props r sm 0 τ).2.2.1
      rw [hview]
      have hg0 : PersistLoopGuard cfg 1 ((τ.view a).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) :=
        ⟨hasReg_setReg_ne (by decide) hτ.2.1, hasReg_setReg_ne (by decide) hτ.2.2.1,
         hasReg_setReg_ne (by decide) hτ.2.2.2.1, hasReg_setReg_ne (by decide) hτ.2.2.2.2.1,
         hasReg_setReg_ne (by decide) hτ.2.2.2.2.2⟩
      exact (persistAfterCounter_step_and_foot cfg 1 0 _ hg0 (BlockState.setReg_same ..)).choose_spec.2.2.2.2.2.2.2
    · intro τ hτ
      have h := persistProd_seg_iter1First_eq cfg hτ.1 relOnly r sm τ hτ.2
      exact ⟨h.1, h.2.1, h.2.2.1⟩
    · exact hq
  | iter1AfterLast =>
    apply entered_pure_sound_pair r sm 1 (persistAfterLastCode cfg) σ base (Q := Q)
    · intro τ hτ
      have hview := (persistProdEntered_props r sm 1 τ).2.2.1
      rw [hview]
      have hg1 : PersistLoopGuard cfg 1 ((τ.view a).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) :=
        ⟨hasReg_setReg_ne (by decide) hτ.2.1, hasReg_setReg_ne (by decide) hτ.2.2.1,
         hasReg_setReg_ne (by decide) hτ.2.2.2.1, hasReg_setReg_ne (by decide) hτ.2.2.2.2.1,
         hasReg_setReg_ne (by decide) hτ.2.2.2.2.2⟩
      obtain ⟨s1, hs1, _, _, _, _, h1g, _, hf1⟩ :=
        persistAfterCounter_step_and_foot cfg 1 1 _ hg1 (BlockState.setReg_same ..)
      obtain ⟨_, _, _, _, _, _, _, _, _, hf2⟩ := persistBeforeBarrier_step_and_foot cfg 1 s1 h1g
      unfold persistAfterLastCode; rw [stmtsFoot_append_some hs1, hf1, hf2]; simp [Foot.seq]
    · intro τ hτ
      have h := persistProd_seg_iter1Last_eq cfg hτ.1 relOnly r sm τ hτ.2
      exact ⟨h.1, h.2.1, h.2.2.1⟩
    · exact hq
  | iter1Reset =>
    have hS := persistProd_seg_iter1Reset_eq cfg hq.1 relOnly r sm σ hq.2
    have haddr : ViewName.address a "gemm_counter" 1 = cntCell r.val 1 :=
      persistProd_viewAddr r sm "gemm_counter" 1 (Or.inr (Or.inr rfl))
    exact stmts_sound_pair r sm (persistResetStmts cfg) σ base hS.1
      (by rw [hS.2.1, persistReset_foot cfg 1 _ hq.2]; simp)
      (by rw [hS.2.2.1, persistReset_foot cfg 1 _ hq.2, Set.image_singleton, haddr])
      (fun τ h => (persistProd_seg_iter1Reset_eq cfg h.1 relOnly r sm τ h.2).1)
      (fun τ h => by rw [(persistProd_seg_iter1Reset_eq cfg h.1 relOnly r sm τ h.2).2.1, persistReset_foot cfg 1 _ h.2]; simp)
      (fun τ h => by rw [(persistProd_seg_iter1Reset_eq cfg h.1 relOnly r sm τ h.2).2.2.1, persistReset_foot cfg 1 _ h.2, Set.image_singleton, haddr])

private def emptyNoneSeg (a : Agent) : Segment :=
  { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }

private theorem emptySeg_footprintSound (a : Agent) : (emptyNoneSeg a).FootprintSound := by
  refine ⟨fun _ _ h => (by cases h), fun _ _ h => (by cases h), fun _ _ _ _ => ⟨rfl, rfl, fun _ h => (by cases h)⟩⟩

def liftPersistProd {twoChunks : Bool} (p : AgentProgram PersistProdPC) (a : Agent) :
    AgentProgram (PersistentPC twoChunks) where
  segment
    | .inl pc => p.segment pc
    | .inr _ => emptyNoneSeg a
  next
    | .inl pc, σ =>
      match p.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inl (k vs))
    | .inr _, _ => .finish

def liftPersistCons {twoChunks : Bool} (q : AgentProgram (ScaledPC twoChunks)) (a : Agent) :
    AgentProgram (PersistentPC twoChunks) where
  segment
    | .inr pc => q.segment pc
    | .inl _ => emptyNoneSeg a
  next
    | .inr pc, σ =>
      match q.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inr (k vs))
    | .inl _, _ => .finish

def idlePersistent {twoChunks : Bool} (a : Agent) : AgentProgram (PersistentPC twoChunks) where
  segment _ := emptyNoneSeg a
  next _ _ := .finish

private theorem liftPersistProd_nextLocal {twoChunks : Bool} {p : AgentProgram PersistProdPC} {a : Agent}
    (hp : p.NextLocal) : (liftPersistProd (twoChunks := twoChunks) p a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl ppc => simp only [liftPersistProd]; rw [hp ppc σ τ hag hloc]
  | inr _ => rfl

private theorem liftPersistCons_nextLocal {twoChunks : Bool} {q : AgentProgram (ScaledPC twoChunks)} {a : Agent}
    (hq : q.NextLocal) : (liftPersistCons (twoChunks := twoChunks) q a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inr cpc => simp only [liftPersistCons]; rw [hq cpc σ τ hag hloc]
  | inl _ => rfl

private theorem liftPersistProd_footprintSound {twoChunks : Bool} {p : AgentProgram PersistProdPC} {a : Agent}
    (hp : ∀ pc, (p.segment pc).FootprintSound) (pc : PersistentPC twoChunks) :
    ((liftPersistProd (twoChunks := twoChunks) p a).segment pc).FootprintSound := by
  cases pc with
  | inl ppc => exact hp ppc
  | inr _ => exact emptySeg_footprintSound a

private theorem liftPersistCons_footprintSound {twoChunks : Bool} {q : AgentProgram (ScaledPC twoChunks)} {a : Agent}
    (hq : ∀ pc, (q.segment pc).FootprintSound) (pc : PersistentPC twoChunks) :
    ((liftPersistCons (twoChunks := twoChunks) q a).segment pc).FootprintSound := by
  cases pc with
  | inr cpc => exact hq cpc
  | inl _ => exact emptySeg_footprintSound a

/-- Unified persistent producer + `P`-CTA consumer `Launch` parameterized by `relOnly`
(`reach := .global`). -/
def persistentLaunchMode (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites) :
    Launch (PersistentPC cfg.twoChunks) where
  start a :=
    match a with
    | .thread ⟨r, [sm]⟩ 0 0 =>
      if _ : r < 2 then if _ : sm < 2 then some (.inl .start) else none else none
    | .cta ⟨r, [p]⟩ =>
      if _ : r < 2 then if _ : p < cfg.P then some (.inr .start) else none else none
    | _ => none
  program a :=
    match a with
    | .thread ⟨r, [sm]⟩ 0 0 =>
      if hr : r < 2 then
        if hsm : sm < 2 then
          liftPersistProd (persistProdProgramMode cfg relOnly ⟨r, hr⟩ ⟨sm, hsm⟩)
            (persistProd ⟨r, hr⟩ ⟨sm, hsm⟩)
        else idlePersistent a
      else idlePersistent a
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < cfg.P then
          liftPersistCons ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta ⟨r, hr⟩ ⟨p, hp⟩))
            (cta ⟨r, hr⟩ ⟨p, hp⟩)
        else idlePersistent a
      else idlePersistent a
    | _ => idlePersistent a
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .rendezvous 0 => some (gridRoster cfg.P 0)
    | .rendezvous 2 => some (gridRoster cfg.P 1)
    | _ => none
  cells := w

/-- Repaired compiled persistent D5 producer + `P`-CTA consumer launch (`reach := .global`). -/
abbrev persistentUnifiedLaunch (cfg : PersistConfig) (w : CellWrites) :
    Launch (PersistentPC cfg.twoChunks) :=
  persistentLaunchMode cfg Bool.false w

/-- Release-only counter compiled persistent D5 producer + `P`-CTA consumer launch (`reach := .global`). -/
abbrev persistentRelOnlyLaunch (cfg : PersistConfig) (w : CellWrites) :
    Launch (PersistentPC cfg.twoChunks) :=
  persistentLaunchMode cfg Bool.true w

theorem persistentLaunchMode_start_prod (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    (r sm : Fin 2) :
    (persistentLaunchMode cfg relOnly w).start (persistProd r sm) = some (.inl .start) := by
  simp only [persistentLaunchMode, persistProd, r.isLt, sm.isLt, ↓reduceDIte]

theorem persistentLaunchMode_start_cta (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin cfg.P) :
    (persistentLaunchMode cfg relOnly w).start (cta r p) = some (.inr .start) := by
  simp only [persistentLaunchMode, cta, r.isLt, p.isLt, ↓reduceDIte]

theorem persistentLaunchMode_start_iff (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    (a : Agent) :
    ((persistentLaunchMode cfg relOnly w).start a).isSome ↔
      (∃ r sm : Fin 2, a = persistProd r sm) ∨ (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p) := by
  constructor
  · intro h
    cases a with
    | rank _ | group _ _ => simp [persistentLaunchMode] at h
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [persistentLaunchMode] at h
      | cons sm rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [persistentLaunchMode] at h
              split_ifs at h with hr hsm
              · exact Or.inl ⟨⟨r, hr⟩, ⟨sm, hsm⟩, rfl⟩
              · simp at h
              · simp at h
            | succ _ => simp [persistentLaunchMode] at h
          | succ _ => simp [persistentLaunchMode] at h
        | cons _ _ => simp [persistentLaunchMode] at h
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [persistentLaunchMode] at h
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [persistentLaunchMode] at h
          split_ifs at h with hr hp
          · exact Or.inr ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩
          · simp at h
          · simp at h
        | cons _ _ => simp [persistentLaunchMode] at h
  · rintro (⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩)
    · simp [persistentLaunchMode_start_prod]
    · simp [persistentLaunchMode_start_cta]

theorem persistentLaunchMode_program_prod (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    (r sm : Fin 2) :
    (persistentLaunchMode cfg relOnly w).program (persistProd r sm) =
      liftPersistProd (persistProdProgramMode cfg relOnly r sm) (persistProd r sm) := by
  simp only [persistentLaunchMode, persistProd, r.isLt, sm.isLt, ↓reduceDIte]

theorem persistentLaunchMode_program_cta (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin cfg.P) :
    (persistentLaunchMode cfg relOnly w).program (cta r p) =
      liftPersistCons ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)) (cta r p) := by
  simp only [persistentLaunchMode, cta, r.isLt, p.isLt, ↓reduceDIte]

private theorem fireGroup_singleton_p {Q : Type} {l : Launch Q} {a : Agent} {m final : Machine}
    {e : Emission} {vs : List (Option MemCell)} (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧ vs = [v] ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl, rfl⟩

private theorem trace_arrivals_append_one' (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil]
  by_cases h : e.1 = who ∧ e.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem rosterDiscipline_append_one' {Q : Type} {l : Launch Q} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post with
  | nil =>
    have hpre : tr = pre := List.append_inj_left' heq (by simp)
    have hsuf : [e] = [x] := List.append_inj_right' heq (by simp)
    have hxe : e = x := List.cons.inj hsuf |>.1
    subst hpre; subst hxe; exact hnew c hc
  | cons y ys =>
    have hpre : pre ++ x :: (y :: ys).dropLast = tr := by
      have hdl := congrArg List.dropLast heq
      simp only [List.dropLast_append_of_ne_nil (by simp : [e] ≠ []), List.dropLast_singleton,
        List.append_nil, List.dropLast_append_of_ne_nil (by simp : x :: y :: ys ≠ []),
        List.dropLast_cons_of_ne_nil (by simp : y :: ys ≠ [])] at hdl
      exact hdl.symm
    exact hprev pre x (y :: ys).dropLast hpre.symm c hc

private def PersistArrProp (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (tr : Trace) :
    ScaledPC twoChunks → Prop
  | .start => Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 0
  | .inChunk ch .localReduce =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val ∧
    (ch.val = 0 ∨ (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val) * P) (.atomic .gpu .acquire)) ∈ tr)
  | .inChunk ch .preWait =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 1
  | .inChunk ch .afterPre | .inChunk ch .poll0 | .inChunk ch .poll1 | .inChunk ch .postArrive =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 1 ∧
    (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 1) * P) (.atomic .gpu .acquire)) ∈ tr
  | .inChunk ch .postWait =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 2
  | .inChunk ch .allreduce =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 2 ∧
    (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 2) * P) (.atomic .gpu .acquire)) ∈ tr

private theorem persistArrProp_append_left {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {tr : Trace} {x : Agent × Event} {pc : ScaledPC twoChunks}
    (harr : Trace.arrivals (tr ++ [x]) (cta r p) (RepairedSourceConsumer.gridBar r) =
            Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r))
    (hp : PersistArrProp P twoChunks r p tr pc) :
    PersistArrProp P twoChunks r p (tr ++ [x]) pc := by
  cases pc with
  | start => simpa [PersistArrProp, harr] using hp
  | inChunk ch st =>
    cases st with
    | localReduce => exact ⟨by simpa [harr] using hp.1, hp.2.imp id (fun h => List.mem_append_left _ h)⟩
    | preWait | postWait => simpa [PersistArrProp, harr] using hp
    | afterPre | poll0 | poll1 | postArrive | allreduce =>
      exact ⟨by simpa [harr] using hp.1, List.mem_append_left _ hp.2⟩

private theorem gridRoster_gridBar_persist (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites) (r : Fin 2) :
    (persistentLaunchMode cfg relOnly w).roster (RepairedSourceConsumer.gridBar r) =
      some (gridRoster cfg.P r) := by
  fin_cases r <;> rfl

private def PersistUncondInv (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    (s : Config (PersistentPC cfg.twoChunks)) : Prop :=
  (∀ x ∈ s.history,
    (∃ r sm : Fin 2, x.program? = some (persistProd r sm) ∧ x.owner = persistProd r sm) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), x.program? = some (cta r p) ∧ x.owner = cta r p)) ∧
  (∀ a, (s.pc a).isSome →
    (∃ r sm : Fin 2, a = persistProd r sm) ∨ (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)) ∧
  (∀ r sm : Fin 2,
    match s.pc (persistProd r sm) with
    | none => True
    | some (.ready (.inl _)) => True
    | some (.ready (.inr _)) => False
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = persistProd r sm ∧
      (∃ ch : Nat,
        h = (gPersistCounterMode relOnly r ch).head.emission (persistProd r sm) ∨
        h = (gProdBarrier r ch).head.emission (persistProd r sm)) ∧
      (∀ vs, ∃ ppc, fn vs = .inl ppc)) ∧
  (∀ (r : Fin 2) (p : Fin cfg.P),
    match s.pc (cta r p) with
    | none => True
    | some (.ready (.inl _)) => False
    | some (.ready (.inr pc)) => activePC p pc = Bool.true ∧ PersistArrProp cfg.P cfg.twoChunks r p s.trace pc
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup cfg.P cfg.twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, fn vs = .inr (fixedCont p pc)) ∧
        PersistArrProp cfg.P cfg.twoChunks r p s.trace pc) ∧
  s.pending = [] ∧
  RosterDiscipline (persistentLaunchMode cfg relOnly w) s.trace

private theorem persistUncondInv_init (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites) (init : DistState) :
    PersistUncondInv cfg relOnly w ((persistentLaunchMode cfg relOnly w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r sm => ?_, fun r p => ?_, rfl, ?_⟩
  · have hsome : ((persistentLaunchMode cfg relOnly w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (persistentLaunchMode cfg relOnly w).start a <;> simp [hs] at ha ⊢
    exact (persistentLaunchMode_start_iff cfg relOnly w a).mp hsome
  · simp [Launch.initial, persistentLaunchMode_start_prod]
  · simp [Launch.initial, persistentLaunchMode_start_cta, activePC, PersistArrProp, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

set_option maxHeartbeats 800000 in
private theorem persistUncondInv_step (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    {s u : Config (PersistentPC cfg.twoChunks)} {chC : Choice}
    (hi : PersistUncondInv cfg relOnly w s)
    (st : step (persistentLaunchMode cfg relOnly w) s chC u) :
    PersistUncondInv cfg relOnly w u := by
  rcases hi with ⟨hhist, hdom, hprod, hcons, hpend, hrost⟩
  cases st with
  | @deliver _ _ _ _ _ outstanding => simp [hpend] at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    have htr : (Machine.mk mem
        (s.history ++ [.segment a
          ((((persistentLaunchMode cfg relOnly w).program a).segment pc).reads s.mem)
          ((((persistentLaunchMode cfg relOnly w).program a).segment pc).writes s.mem)])
        s.pending).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rcases hdom a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r sm; rw [atPC] at hcur
      cases pc with
      | inr _ => exact False.elim hcur
      | inl ppc =>
        rw [persistentLaunchMode_program_prod] at success
        have hg : PersistPcGuard cfg sm ppc (s.mem.view (persistProd r sm)) := by
          by_contra hnot
          simp [liftPersistProd, persistProdProgramMode, hnot] at success
        have hnx := persistProdProgramMode_next_of_guard cfg relOnly r sm ppc s.mem hg
        refine ⟨?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hhist x hx
          · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, sm, rfl, rfl⟩
        · intro b hb
          by_cases hba : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq
            simp only [Function.update_self, persistentLaunchMode_program_prod, liftPersistProd, hnx]
            cases ppc with
            | start => exact ⟨rfl, by cases relOnly <;> rfl, ⟨0, Or.inl rfl⟩, fun vs => ⟨_, rfl⟩⟩
            | iter0AfterFirst | iter0Reset =>
              by_cases htc : cfg.twoChunks = Bool.true
              · simp only [htc, ↓reduceIte]
                exact ⟨rfl, by cases relOnly <;> rfl, ⟨1, Or.inl rfl⟩, fun vs => ⟨_, rfl⟩⟩
              · simp only [htc, ↓reduceIte]; trivial
            | iter0AfterLast => exact ⟨rfl, rfl, ⟨0, Or.inr rfl⟩, fun vs => ⟨_, rfl⟩⟩
            | iter1AfterFirst | iter1Reset => trivial
            | iter1AfterLast => exact ⟨rfl, rfl, ⟨1, Or.inr rfl⟩, fun vs => ⟨_, rfl⟩⟩
          · simp only [Function.update_of_ne heq]; exact hprod r' sm'
        · intro r' p'
          simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm, htr]
          exact hcons r' p'
    · have hcur := hcons r p; rw [atPC] at hcur
      cases pc with
      | inl _ => exact False.elim hcur
      | inr cpc =>
        rcases hcur with ⟨hact, harr⟩
        have hsuccC : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).run s.mem = some mem := by
          simpa [persistentLaunchMode_program_cta, liftPersistCons] using success
        obtain ⟨_, hg, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hsuccC
        have hnx := scaled_prog_next_of_guard (hP := cfg.hP) (w := w) hact hg
        refine ⟨?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hhist x hx
          · rw [List.mem_singleton] at hx; subst hx; exact Or.inr ⟨r, p, rfl, rfl⟩
        · intro b hb
          by_cases hba : b = cta r p
          · exact Or.inr ⟨r, p, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
        · intro r' sm'
          simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)]
          exact hprod r' sm'
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain rfl : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
            obtain rfl : p = p' := by
              unfold cta at heq; injection heq with hc
              exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
            simp only [Function.update_self, persistentLaunchMode_program_cta, liftPersistCons, hnx, htr]
            cases hfg : fixedGroup cfg.P cfg.twoChunks r p cpc with
            | none => simp [hfg, Next.cursor]
            | some g =>
              have hactG : (g.head.emission (cta r p)).actor = cta r p := by
                cases cpc with
                | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
                | inChunk ck st =>
                  cases st with
                  | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; rfl
                  | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; rfl
                  | afterPre => by_cases hp0 : p.val = 0 <;> simp [fixedGroup, hp0, gStoreTopkS, RepairedSourceConsumer.gBumpGrid] at hfg <;> subst hfg <;> rfl
                  | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
                  | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
              simp only [hfg, Next.cursor]
              exact ⟨trivial, hactG, cpc, g, hact, hfg, rfl, fun _ => rfl,
                by simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  Occurrence.event?, List.append_nil]; exact harr⟩
          · simp only [Function.update_of_ne heq, htr]; exact hcons r' p'
  | @fire a h t fn final vs atPC _ fireG =>
    rcases hdom a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r sm; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, ⟨ch, hch⟩, hfn⟩
      obtain ⟨mem', pend', v, hf1, rfl, rfl⟩ := fireGroup_singleton_p fireG
      have hEm : (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ c cmp n m, h.event ≠ .wait c cmp n m) ∧
          (∀ tr, h.event ≠ .initiate tr) := by
        rcases hch with rfl | rfl
        · cases relOnly <;> simp [gPersistCounterMode, gProdCounter, gPersistCounterRelOnly,
            SiteEvent.emission, Event.bump?, Counter.IsBarrier]
        · simp [gProdBarrier, SiteEvent.emission, Event.bump?, Counter.IsBarrier]
      have hPendEq : pend' = [] := by
        cases hf1 with
        | initiate => exact False.elim (hEm.2.2 _ rfl)
        | _ => exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued (persistProd r sm) h]) pend').trace =
          s.trace ++ [(persistProd r sm, h.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have harrSame : ∀ (r' : Fin 2) (p' : Fin cfg.P),
          Trace.arrivals (s.trace ++ [(persistProd r sm, h.event)]) (cta r' p') (RepairedSourceConsumer.gridBar r') =
          Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := fun r' p' => by
        rw [trace_arrivals_append_one']
        have hne : persistProd r sm ≠ cta r' p' := persistProd_ne_cta r sm p'
        simp [hne]
      refine ⟨?_, ?_, ?_, ?_, hPendEq, ?_⟩
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, sm, rfl, hactA⟩
      · intro b hb
        by_cases hba : b = persistProd r sm
        · exact Or.inl ⟨r, sm, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
      · intro r' sm'
        by_cases heq : persistProd r' sm' = persistProd r sm
        · obtain ⟨rfl, rfl⟩ := persistProd_inj heq
          obtain ⟨ppc, hppc⟩ := hfn [v]
          simp [Function.update_self, hppc]
        · simp only [Function.update_of_ne heq]; exact hprod r' sm'
      · intro r' p'
        simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm, htr]
        have hother := hcons r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simp [hpc'] at hother ⊢
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' =>
            cases pc' with
            | inl _ => exact False.elim hother
            | inr cpc' => exact ⟨hother.1, persistArrProp_append_left (harrSame r' p') hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', persistArrProp_append_left (harrSame r' p') hrest⟩
      · rw [htr]
        exact rosterDiscipline_append_one' hrost (fun c hc =>
          ⟨fun b hb hbc => False.elim (hEm.1 b hb (hbc ▸ hc)),
           fun cmp n m _ hev => False.elim (hEm.2.1 c cmp n m hev)⟩)
    · -- Consumer CTA fire
      have hcur := hcons r p; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, cpc, g, hactPC, hfg, rfl, hk, harr⟩
      obtain ⟨mem', pend', v, hf1, rfl, rfl⟩ := fireGroup_singleton_p fireG
      have hNotInit : ∀ tr, (g.head.emission (cta r p)).event ≠ .initiate tr := by
        cases cpc with
        | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission]
        | inChunk ck s' =>
          cases s' with
          | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission]
          | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission]
          | afterPre =>
            by_cases hp0 : p.val = 0 <;> simp [fixedGroup, hp0, gStoreTopkS, RepairedSourceConsumer.gBumpGrid] at hfg <;>
              subst hfg <;> simp [SiteEvent.emission]
          | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission]
          | allreduce =>
            simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; simp [SiteEvent.emission, gWaitGemmS]
      have hpend' : pend' = [] := by
        generalize heqEm : g.head.emission (cta r p) = em at hf1
        cases hf1 with
        | initiate => exact False.elim (hNotInit _ (congrArg Emission.event heqEm))
        | _ => exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued (cta r p) (g.head.emission (cta r p))]) pend').trace =
          s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have harrUpd : ∀ (r' : Fin 2) (p' : Fin cfg.P),
          Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
            (cta r' p') (RepairedSourceConsumer.gridBar r') =
          Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') +
            if cta r p = cta r' p' ∧ (g.head.emission (cta r p)).event.bump?.map Bump.counter =
              some (RepairedSourceConsumer.gridBar r') then 1 else 0 := fun r' p' =>
        trace_arrivals_append_one' s.trace (cta r p, (g.head.emission (cta r p)).event) (cta r' p') _
      have hrost' : RosterDiscipline (persistentLaunchMode cfg relOnly w)
          (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) := by
        apply rosterDiscipline_append_one' hrost
        intro c hc
        constructor
        · intro b hb hbc
          cases cpc with
          | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              refine ⟨gridRoster cfg.P r, .atomic .gpu .release, gridRoster_gridBar_persist cfg relOnly w r,
                gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl, ?_⟩
              rcases harr.2 with h0 | hwait
              · exact Or.inl (by simp [harr.1, h0])
              · exact Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using hwait⟩
            | preWait | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
                exact ⟨gridRoster cfg.P r, .atomic .gpu .release, gridRoster_gridBar_persist cfg relOnly w r,
                  gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl,
                  Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              exact ⟨gridRoster cfg.P r, .atomic .gpu .release, gridRoster_gridBar_persist cfg relOnly w r,
                gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl,
                Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; simp [SiteEvent.emission, Event.bump?, gWaitGemmS] at hb
        · intro cmp n m' members hev hros
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
          | inChunk ck s' =>
            cases s' with
            | localReduce | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩
              rw [gridRoster_gridBar_persist] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold PersistArrProp at harr; rw [harr]; omega,
                     by unfold PersistArrProp at harr; rw [harr, gridRoster_length]⟩
            | afterPre =>
              by_cases hp0 : p.val = 0 <;> simp [fixedGroup, hp0, gStoreTopkS, RepairedSourceConsumer.gBumpGrid] at hfg <;>
                subst hfg <;> simp [SiteEvent.emission] at hev
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩
              rw [gridRoster_gridBar_persist] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold PersistArrProp at harr; rw [harr]; omega,
                     by unfold PersistArrProp at harr; rw [harr, gridRoster_length]⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg
              simp [SiteEvent.emission, gWaitGemmS] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
      refine ⟨?_, ?_, ?_, ?_, hpend', by simpa [htr] using hrost'⟩
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inr ⟨r, p, rfl, hactA⟩
      · intro b hb
        by_cases hba : b = cta r p
        · exact Or.inr ⟨r, p, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
      · intro r' sm'
        simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)]; exact hprod r' sm'
      · intro r' p'
        rw [htr]
        by_cases heq : cta r' p' = cta r p
        · obtain rfl : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
          obtain rfl : p = p' := by
            unfold cta at heq; injection heq with hc
            exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
          simp only [Function.update_self, hk]
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
            refine ⟨by simp [fixedCont, activePC], ?_, Or.inl rfl⟩
            unfold PersistArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd r p
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC], ?_⟩
              simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC], ?_, List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
              unfold PersistArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd r p
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
                refine ⟨by simp [fixedCont, activePC, hp0], ?_⟩
                simp only [fixedCont, hp0, PersistArrProp]
                exact ⟨by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p,
                       List.mem_append_left _ harr.2⟩
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                refine ⟨by simp [fixedCont, hp0, activePC], ?_⟩
                simpa [fixedCont, hp0, PersistArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg
              exact ⟨by simpa [fixedCont, activePC] using hactPC,
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p,
                     List.mem_append_left _ harr.2⟩
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              exact ⟨by simp [fixedCont, activePC],
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p⟩
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              unfold PersistArrProp at harr
              exact ⟨by simp [fixedCont, activePC],
                     by simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd r p,
                     List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg
              · rename_i hlt; cases hfg
                refine ⟨by simp [fixedCont, hlt, activePC], ?_⟩
                simp only [fixedCont, hlt, PersistArrProp]
                refine ⟨?_, Or.inr ?_⟩
                · simp only [SiteEvent.emission, gWaitGemmS] at harrUpd ⊢
                  rw [harrUpd r p]; simp [Event.bump?, harr.1]; omega
                · have hmul : 2 * (ck.val + 1) * cfg.P = (2 * ck.val + 2) * cfg.P := by ring
                  rw [hmul]; exact List.mem_append_left _ harr.2
              · cases hfg
        · simp only [Function.update_of_ne heq]
          have harrSame : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
              (cta r' p') (RepairedSourceConsumer.gridBar r') =
              Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
            simp [harrUpd r' p', Ne.symm heq]
          have hother := hcons r' p'
          cases hpc' : s.pc (cta r' p') with
          | none => simp [hpc'] at hother ⊢
          | some cur =>
            rw [hpc'] at hother
            cases cur with
            | ready pc' =>
              cases pc' with
              | inl _ => exact False.elim hother
              | inr cpc' => exact ⟨hother.1, persistArrProp_append_left harrSame hother.2⟩
            | waiting h' t' k' =>
              rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
              exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', persistArrProp_append_left harrSame hrest⟩

private theorem persistUncondInv_of_run (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites)
    {init : DistState} {sched : Schedule} {f : Config (PersistentPC cfg.twoChunks)}
    (run : Run (persistentLaunchMode cfg relOnly w)
      ((persistentLaunchMode cfg relOnly w).initial init) sched f) :
    PersistUncondInv cfg relOnly w f := by
  have go : ∀ {s u : Config (PersistentPC cfg.twoChunks)} {sc : Schedule},
      Run (persistentLaunchMode cfg relOnly w) s sc u →
      PersistUncondInv cfg relOnly w s → PersistUncondInv cfg relOnly w u := by
    intro s u sc r hi
    induction r with
    | nil => exact hi
    | cons st _ ih => exact ih (persistUncondInv_step cfg relOnly w hi st)
  exact go run (persistUncondInv_init cfg relOnly w init)

/-- Unconditional 7-field `SoundLaunch` for `persistentLaunchMode cfg relOnly w` (covers both
`persistentUnifiedLaunch` and `persistentRelOnlyLaunch`). -/
theorem persistentLaunchMode_sound (cfg : PersistConfig) (relOnly : Bool) (w : CellWrites) :
    SoundLaunch (persistentLaunchMode cfg relOnly w) := by
  have hsc := scaled_sound cfg.P cfg.hP cfg.twoChunks w
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a
    cases a with
    | rank _ | group _ _ => intro _ _ _ _ _; rfl
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => intro _ _ _ _ _; rfl
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [persistentLaunchMode]
          split_ifs with hr hp
          · exact liftPersistCons_nextLocal (hsc.localNext (cta ⟨r, hr⟩ ⟨p, hp⟩))
          · intro _ _ _ _ _; rfl
          · intro _ _ _ _ _; rfl
        | cons _ _ => intro _ _ _ _ _; rfl
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => intro _ _ _ _ _; rfl
      | cons sm rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [persistentLaunchMode]
              split_ifs with hr hsm
              · exact liftPersistProd_nextLocal (persistProdProgramMode_nextLocal cfg relOnly ⟨r, hr⟩ ⟨sm, hsm⟩)
              · intro _ _ _ _ _; rfl
              · intro _ _ _ _ _; rfl
            | succ _ => intro _ _ _ _ _; rfl
          | succ _ => intro _ _ _ _ _; rfl
        | cons _ _ => intro _ _ _ _ _; rfl
  · intro a pc
    cases a with
    | rank _ | group _ _ => exact emptySeg_footprintSound _
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => exact emptySeg_footprintSound _
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [persistentLaunchMode]
          split_ifs with hr hp
          · exact liftPersistCons_footprintSound (hsc.footprints (cta ⟨r, hr⟩ ⟨p, hp⟩)) pc
          · exact emptySeg_footprintSound _
          · exact emptySeg_footprintSound _
        | cons _ _ => exact emptySeg_footprintSound _
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => exact emptySeg_footprintSound _
      | cons sm rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [persistentLaunchMode]
              split_ifs with hr hsm
              · exact liftPersistProd_footprintSound
                  (persistProdProgramMode_footprintSound cfg relOnly ⟨r, hr⟩ ⟨sm, hsm⟩) pc
              · exact emptySeg_footprintSound _
              · exact emptySeg_footprintSound _
            | succ _ => exact emptySeg_footprintSound _
          | succ _ => exact emptySeg_footprintSound _
        | cons _ _ => exact emptySeg_footprintSound _
  · intro a c hstart hcta
    rcases (persistentLaunchMode_start_iff cfg relOnly w a).mp hstart with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · simp [persistProd, Agent.cta?] at hcta; subst hcta; rfl
    · simp [cta, Agent.cta?] at hcta; subst hcta; rfl
  · intro a pc σ h t fn hnx
    cases a with
    | rank _ | group _ _ => simp [persistentLaunchMode, idlePersistent] at hnx
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [persistentLaunchMode, idlePersistent] at hnx
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [persistentLaunchMode] at hnx
          split_ifs at hnx with hr hp
          · cases pc with
            | inl _ => simp [liftPersistCons] at hnx
            | inr cpc =>
              simp only [liftPersistCons] at hnx
              cases hq : ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta ⟨r, hr⟩ ⟨p, hp⟩)).next cpc σ with
              | finish => simp [hq] at hnx
              | emitGroup h' t' k' =>
                simp only [hq, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, rfl, _⟩ := hnx
                exact hsc.groups (cta ⟨r, hr⟩ ⟨p, hp⟩) cpc σ h' t' k' hq
          · simp [idlePersistent] at hnx
          · simp [idlePersistent] at hnx
        | cons _ _ => simp [persistentLaunchMode, idlePersistent] at hnx
    | thread c g t0 =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [persistentLaunchMode, idlePersistent] at hnx
      | cons sm rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t0 with
            | zero =>
              simp only [persistentLaunchMode] at hnx
              split_ifs at hnx with hr hsm
              · cases pc with
                | inr _ => simp [liftPersistProd] at hnx
                | inl ppc =>
                  simp only [liftPersistProd] at hnx
                  by_cases hg : PersistPcGuard cfg ⟨sm, hsm⟩ ppc (σ.view (persistProd ⟨r, hr⟩ ⟨sm, hsm⟩))
                  · rw [persistProdProgramMode_next_of_guard cfg relOnly ⟨r, hr⟩ ⟨sm, hsm⟩ ppc σ hg] at hnx
                    cases ppc with
                    | start =>
                      simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
                      refine ⟨Or.inl rfl, fun x hx => ?_⟩
                      rw [List.mem_singleton] at hx; subst hx
                      cases relOnly <;> simp [gPersistCounterMode, gProdCounter, gPersistCounterRelOnly,
                        SiteEvent.emission, persistProd, Agent.within]
                    | iter0AfterFirst | iter0Reset =>
                      cases htc : cfg.twoChunks <;> simp only [htc, Bool.false_eq_true, ↓reduceIte] at hnx
                      · cases hnx
                      · simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
                        refine ⟨Or.inl rfl, fun x hx => ?_⟩
                        rw [List.mem_singleton] at hx; subst hx
                        cases relOnly <;> simp [gPersistCounterMode, gProdCounter, gPersistCounterRelOnly,
                          SiteEvent.emission, persistProd, Agent.within]
                    | iter0AfterLast | iter1AfterLast =>
                      simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
                      refine ⟨Or.inl rfl, fun x hx => ?_⟩
                      rw [List.mem_singleton] at hx; subst hx
                      simp [gProdBarrier, SiteEvent.emission, persistProd, Agent.within]
                    | iter1AfterFirst | iter1Reset => simp at hnx
                  · simp [persistProdProgramMode, hg] at hnx
              · simp [idlePersistent] at hnx
              · simp [idlePersistent] at hnx
            | succ _ => simp [persistentLaunchMode, idlePersistent] at hnx
          | succ _ => simp [persistentLaunchMode, idlePersistent] at hnx
        | cons _ _ => simp [persistentLaunchMode, idlePersistent] at hnx
  · intro s sched f run x hx y hy a hxa hya
    have hi := persistUncondInv_of_run cfg relOnly w run
    have hxEq : x.owner = a := by
      rcases hi.1 x hx with ⟨r, sm, hxp, hxo⟩ | ⟨r, p, hxp, hxo⟩
      · rw [hxp] at hxa; cases hxa; exact hxo
      · rw [hxp] at hxa; cases hxa; exact hxo
    have hyEq : y.owner = a := by
      rcases hi.1 y hy with ⟨r, sm, hyp, hyo⟩ | ⟨r, p, hyp, hyo⟩
      · rw [hyp] at hya; cases hya; exact hyo
      · rw [hyp] at hya; cases hya; exact hyo
    rw [hxEq, hyEq]; exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  · intro s sched f run x hx y hy c g t hxo hyo a b hxa hyb
    have hi := persistUncondInv_of_run cfg relOnly w run
    have haEq : a = .thread c g t := by
      rcases hi.1 x hx with ⟨r, sm, hxp, hxow⟩ | ⟨r, p, hxp, hxow⟩
      · rw [hxp] at hxa; cases hxa; exact hxow.symm.trans hxo
      · rw [hxp] at hxa; cases hxa; exact hxow.symm.trans hxo
    have hbEq : b = .thread c g t := by
      rcases hi.1 y hy with ⟨r, sm, hyp, hyow⟩ | ⟨r, p, hyp, hyow⟩
      · rw [hyp] at hyb; cases hyb; exact hyow.symm.trans hyo
      · rw [hyp] at hyb; cases hyb; exact hyow.symm.trans hyo
    exact haEq.trans hbEq.symm
  · intro s sched f run
    exact (persistUncondInv_of_run cfg relOnly w run).2.2.2.2.2

/-- Unconditional 7-field `SoundLaunch` for the repaired compiled persistent producer + consumer launch. -/
theorem persistent_sound (cfg : PersistConfig) (w : CellWrites) :
    SoundLaunch (persistentUnifiedLaunch cfg w) :=
  persistentLaunchMode_sound cfg Bool.false w

/-- Unconditional 7-field `SoundLaunch` for the compiled release-only persistent producer launch. -/
theorem persistent_release_only_counter_sound (cfg : PersistConfig) (w : CellWrites) :
    SoundLaunch (persistentRelOnlyLaunch cfg w) :=
  persistentLaunchMode_sound cfg Bool.true w

/-! ### Section 2: `PersistValidInit` & Arbitrary-`K` Grouped-GEMM Specification -/

/-- Initial-state precondition for `persistentUnifiedLaunch`:
- `init.numRanks = 2`
- Consumer CTAs initialized identically to `UnifiedScaledValidInit`
- Persistent producer SMs (`NUM_SMS = 2`) start with **empty registers** (`fun _ _ _ => none`)!
- `gemm_counter = 0`, `gemm_done_flag_ptr = 0`, `topk_done_ptr = 0`
- `M_ptr[0] = 2`, `gather_index_ptr[sm] = gather r sm`, `expert_index_ptr[sm] = expertOf r sm`
- **NO `cfg.BK ∣ cfg.K` divisibility constraint!** -/
def PersistValidInit (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ (r : Fin 2) (p : Fin cfg.P),
    init.context (cta r p) = ⟨scaledInitRegs cfg.P cfg.twoChunks r.val, fun _ _ => 0, fun ax => if ax = 0 then cfg.P else 1⟩) ∧
  (∀ r sm : Fin 2,
    (init.context (persistProd r sm)).regs = fun _ _ _ => none) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
    init.cell (cntCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
    init.cell (gemmDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
    init.cell (topkDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ r : Fin 2, init.cell (pMCell r.val) = .of .int 2) ∧
  (∀ r sm : Fin 2, init.cell (pGatherCell r.val sm.val) = .of .int (gather r sm).val) ∧
  (∀ r sm : Fin 2, init.cell (pExpertCell r.val sm.val) = .of .int (expertOf r sm))

/-- Initial BF16 entry `A_ptr[row * sam + kIdx * sak]` on rank `r`. -/
def pInitAVal (init : DistState) (cfg : PersistConfig) (r : Fin 2) (row kIdx : Nat) : ℝ :=
  pBf16MemVal (init.view (persistProd r 0)) "A_ptr" (row * cfg.sam + kIdx * cfg.sak)

/-- Initial BF16 entry `B_ptr[e * sbe + kIdx * sbk + col * sbn]` on rank `r`. -/
def pInitBVal (init : DistState) (cfg : PersistConfig) (r : Fin 2) (expertId kIdx col : Nat) : ℝ :=
  pBf16MemVal (init.view (persistProd r 0)) "B_ptr" (expertId * cfg.sbe + kIdx * cfg.sbk + col * cfg.sbn)

/-- Initial FP32 entry `A_scale_ptr[row]` on rank `r`. -/
def pInitScaleVal (init : DistState) (cfg : PersistConfig) (r : Fin 2) (row : Nat) : ℝ :=
  pFp32MemVal (init.view (persistProd r 0)) "A_scale_ptr" row

/-- Exact mathematical grouped-GEMM inputs computed by the persistent producer for **arbitrary `K`**
(valid even when `¬ (cfg.BK ∣ cfg.K)`, because `other=0.0` zeros all masked K-tail lanes!). -/
def persistExpectedInputs (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Inputs cfg.P cfg.twoChunks :=
  fun r s col =>
    let sm := (gather r).symm s
    let sum := ∑ t ∈ Finset.range cfg.K,
      pInitAVal init cfg r s.val t * pInitBVal init cfg r (expertOf r sm) t col.val
    if cfg.hasScale then sum * pInitScaleVal init cfg r s.val else sum

/-- Universal functional postcondition for the compiled D5 persistent producer + consumer launch:
exact signed S7.3 `Reference.output` of `persistExpectedInputs` (for **arbitrary `K`**),
`gemm_counter = 0`, `gemm_done_flag_ptr = 1`, and exterior + read-only input frame preservation. -/
def persistPost (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init final : DistState) : Prop :=
  unifiedScaledPost cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init) init final

/-! ### Section 3: Stuttering Lockstep Simulation (`persistentUnifiedLaunch` ↔ `unifiedScaledLaunch`) -/

private def pCh0 (twoChunks : Bool) : Fin (chunkCount twoChunks) :=
  ⟨0, by cases twoChunks <;> simp [chunkCount]⟩

private def pCh1 {twoChunks : Bool} (h : twoChunks = Bool.true) : Fin (chunkCount twoChunks) :=
  ⟨1, by simp [chunkCount, h]⟩

private theorem pScaledExact_eq_expected (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (σ : DistState)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q)
    (r sm : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (j : Fin cfg.P) :
    scaledExactPersistGemmVal (σ.view (persistProd r sm)) cfg (gather r sm).val (expertOf r sm) (ch.val * cfg.P + j.val) =
      persistExpectedInputs cfg gather expertOf init r (gather r sm) (colOf cfg.P cfg.twoChunks ch j) := by
  have hA : ∀ off, pBf16MemVal (σ.view (persistProd r sm)) "A_ptr" off =
      pBf16MemVal (init.view (persistProd r 0)) "A_ptr" off := fun off => by
    have h1 := persistProd_view_mem_reg r sm σ "A_ptr" off (Or.inl (by unfold IsPersistInputRegion; simp))
    have h2 := persistProd_view_mem_reg r 0 init "A_ptr" off (Or.inl (by unfold IsPersistInputRegion; simp))
    have h3 := hIn ⟨.global r.val, "A_ptr", off⟩ (by simp [IsPersistInputAddr, IsPersistInputRegion])
    simp [pBf16MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, h1, h2, h3]
  have hB : ∀ off, pBf16MemVal (σ.view (persistProd r sm)) "B_ptr" off =
      pBf16MemVal (init.view (persistProd r 0)) "B_ptr" off := fun off => by
    have h1 := persistProd_view_mem_reg r sm σ "B_ptr" off (Or.inl (by unfold IsPersistInputRegion; simp))
    have h2 := persistProd_view_mem_reg r 0 init "B_ptr" off (Or.inl (by unfold IsPersistInputRegion; simp))
    have h3 := hIn ⟨.global r.val, "B_ptr", off⟩ (by simp [IsPersistInputAddr, IsPersistInputRegion])
    simp [pBf16MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, h1, h2, h3]
  have hS : ∀ off, pFp32MemVal (σ.view (persistProd r sm)) "A_scale_ptr" off =
      pFp32MemVal (init.view (persistProd r 0)) "A_scale_ptr" off := fun off => by
    have h1 := persistProd_view_mem_reg r sm σ "A_scale_ptr" off (Or.inl (by unfold IsPersistInputRegion; simp))
    have h2 := persistProd_view_mem_reg r 0 init "A_scale_ptr" off (Or.inl (by unfold IsPersistInputRegion; simp))
    have h3 := hIn ⟨.global r.val, "A_scale_ptr", off⟩ (by simp [IsPersistInputAddr, IsPersistInputRegion])
    simp [pFp32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, h1, h2, h3]
  unfold scaledExactPersistGemmVal exactPersistGemmSum persistExpectedInputs pInitAVal pInitBVal pInitScaleVal
  simp only [Equiv.symm_apply_apply, colOf, hA, hB, hS]

private def simInitU (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : DistState :=
  { init with
    context := fun a =>
      match a with
      | .thread ⟨r, [pid]⟩ 0 0 =>
        if hr : r < 2 then
          if _ : cfg.P ≤ pid then
            let off := pid - cfg.P
            if hlt : off < 2 * chunkCount cfg.twoChunks then
              let ch : Fin (chunkCount cfg.twoChunks) := ⟨off / 2, by omega⟩
              let k : Fin 2 := ⟨off % 2, Nat.mod_lt _ (by decide)⟩
              ⟨prodInitRegs cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init) ⟨r, hr⟩ ch k,
               fun _ _ => 0, fun _ => 1⟩
            else init.context a
          else init.context a
        else init.context a
      | _ => init.context a }

private theorem simInitU_validInit (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    UnifiedScaledValidInit cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init)
      (simInitU cfg gather expertOf init) := by
  refine ⟨hv.1, fun r p => hv.2.1 r p, fun r ch k => ?_, hv.2.2.2.1, hv.2.2.2.2.1, hv.2.2.2.2.2.1⟩
  have hlt : cfg.P + 2 * ch.val + k.val - cfg.P < 2 * chunkCount cfg.twoChunks := by
    have := ch.isLt; have := k.isLt; omega
  have hge : cfg.P ≤ cfg.P + 2 * ch.val + k.val := by omega
  have hdiv : (cfg.P + 2 * ch.val + k.val - cfg.P) / 2 = ch.val := by have := k.isLt; omega
  have hmod : (cfg.P + 2 * ch.val + k.val - cfg.P) % 2 = k.val := by have := k.isLt; omega
  simp only [simInitU, prod, r.isLt, hge, hlt, ↓reduceDIte]
  congr 1
  have hch : (⟨(cfg.P + 2 * ch.val + k.val - cfg.P) / 2, by omega⟩ : Fin (chunkCount cfg.twoChunks)) = ch :=
    Fin.ext hdiv
  have hk : (⟨(cfg.P + 2 * ch.val + k.val - cfg.P) % 2, Nat.mod_lt _ (by decide)⟩ : Fin 2) = k :=
    Fin.ext hmod
  rw [hch, hk]

private def backAgent (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) : Agent → Agent
  | .thread ⟨r, [pid]⟩ 0 0 =>
    if hr : r < 2 then
      if cfg.P ≤ pid then
        let k : Fin 2 := ⟨(pid - cfg.P) % 2, Nat.mod_lt _ (by decide)⟩
        persistProd ⟨r, hr⟩ ((gather ⟨r, hr⟩).symm k)
      else .thread ⟨r, [pid]⟩ 0 0
    else .thread ⟨r, [pid]⟩ 0 0
  | a => a

private theorem backAgent_prod (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    backAgent cfg gather (prod cfg.P r ch k) = persistProd r ((gather r).symm k) := by
  have hge : cfg.P ≤ cfg.P + 2 * ch.val + k.val := by omega
  have hmod : (cfg.P + 2 * ch.val + k.val - cfg.P) % 2 = k.val := by have := k.isLt; omega
  simp only [backAgent, prod, r.isLt, hge, ↓reduceDIte, ↓reduceIte]
  have hk : (⟨(cfg.P + 2 * ch.val + k.val - cfg.P) % 2, Nat.mod_lt _ (by decide)⟩ : Fin 2) = k := Fin.ext hmod
  rw [hk]

private theorem backAgent_cta (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (r : Fin 2) (p : Fin cfg.P) :
    backAgent cfg gather (cta r p) = cta r p := rfl

private theorem backAgent_rankOf (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) (a : Agent) :
    (backAgent cfg gather a).rankOf = a.rankOf := by
  cases a with
  | rank _ | group _ _ | cta _ => rfl
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => rfl
    | cons pid0 rest =>
      cases rest with
      | nil =>
        cases g with
        | zero =>
          cases t with
          | zero =>
            simp only [backAgent]
            split_ifs <;> rfl
          | succ _ => rfl
        | succ _ => rfl
      | cons _ _ => rfl

private theorem backAgent_eq_cta_iff (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    {a : Agent} {r : Fin 2} {p : Fin cfg.P} :
    backAgent cfg gather a = cta r p ↔ a = cta r p := by
  constructor
  · intro h
    cases a with
    | rank _ | group _ _ | cta _ => exact h
    | thread c g t =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => exact h
      | cons pid0 rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [backAgent] at h
              split_ifs at h
              · cases h
              · cases h
              · cases h
            | succ _ => exact h
          | succ _ => exact h
        | cons _ _ => exact h
  · rintro rfl; rfl

private theorem mode_atomicFor_backAgent (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (a b : Agent) (m₁ m₂ : Mode)
    (h1 : ∀ sc o, m₁ = .atomic sc o → sc ≠ .cta)
    (h2 : ∀ sc o, m₂ = .atomic sc o → sc ≠ .cta) :
    Mode.AtomicFor (backAgent cfg gather a) (backAgent cfg gather b) m₁ m₂ ↔
      Mode.AtomicFor a b m₁ m₂ := by
  cases m₁ with
  | plain => simp [Mode.AtomicFor]
  | shmem _ => cases m₂ <;> simp [Mode.AtomicFor]
  | atomic s₁ o₁ =>
    cases m₂ with
    | plain | shmem _ => simp [Mode.AtomicFor]
    | atomic s₂ o₂ =>
      have hs1 := h1 s₁ o₁ rfl
      have hs2 := h2 s₂ o₂ rfl
      cases s₁ <;> cases s₂ <;>
        simp_all [Mode.AtomicFor, Scope.covers, backAgent_rankOf]

private theorem mode_pairs_backAgent (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (reach : ShmemReach) (p : Addr) (a b : Agent) (m₁ m₂ : Mode)
    (h1 : ∀ sc o, m₁ = .atomic sc o → sc ≠ .cta)
    (h2 : ∀ sc o, m₂ = .atomic sc o → sc ≠ .cta) :
    Mode.Pairs reach p (backAgent cfg gather a) (backAgent cfg gather b) m₁ m₂ ↔
      Mode.Pairs reach p a b m₁ m₂ := by
  cases m₁ with
  | plain => simp [Mode.Pairs]
  | shmem o₁ =>
    cases m₂ <;> simp [Mode.Pairs, backAgent_rankOf]
  | atomic s₁ o₁ =>
    have hs1 := h1 s₁ o₁ rfl
    cases m₂ with
    | plain => simp [Mode.Pairs]
    | shmem o₂ =>
      cases s₁ <;> simp_all [Mode.Pairs, Scope.covers, backAgent_rankOf]
    | atomic s₂ o₂ =>
      have hs2 := h2 s₂ o₂ rfl
      cases s₁ <;> cases s₂ <;> simp_all [Mode.Pairs, Scope.covers, backAgent_rankOf]

private def mapEmit (f : Agent → Agent) (e : Emission) : Emission :=
  { e with actor := f e.actor }

private def OccSimBack (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (xU xP : Occurrence) : Prop :=
  match xU, xP with
  | .segment aU RU WU, .segment aP RP WP =>
    backAgent cfg gather aU = aP ∧ WU ⊆ WP ∧ RU ⊆ RP
  | .issued aU eU, .issued aP eP =>
    backAgent cfg gather aU = aP ∧ eP = mapEmit (backAgent cfg gather) eU ∧
    aU = eU.actor ∧
    (∀ k q m, (k, q, m) ∈ eU.event.accesses → ¬ IsPersistInputAddr q) ∧
    (∀ k q s o, (k, q, .atomic s o) ∈ eU.event.accesses → s ≠ .cta) ∧
    (∀ c s o, eU.event.releaseOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ c s o, eU.event.acquireOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ b, eU.event.bump? = some b → b.counter.IsBarrier) ∧
    (∀ c cmp n s o, eU.event = .wait c cmp n (.atomic s o) → s ≠ .cta)
  | _, _ => False

/-- Stuttering history simulation between `persistentUnifiedLaunch` (`hP`) and
`unifiedScaledLaunch` (`hU`) witnessed by monotone index map `idxMap : List Nat`. -/
private structure HistSimStutter (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (hP hU : History) (idxMap : List Nat) : Prop where
  lenEq : idxMap.length = hU.length
  inRange : ∀ i (hi : i < hU.length), idxMap[i]'(lenEq.symm ▸ hi) < hP.length
  mono : ∀ i₁ i₂ (h12 : i₁ < i₂) (h2 : i₂ < hU.length),
    idxMap[i₁]'(lenEq.symm ▸ Nat.lt_trans h12 h2) ≤ idxMap[i₂]'(lenEq.symm ▸ h2)
  eqOnlyDiffSeg : ∀ i₁ i₂ (h12 : i₁ < i₂) (h2 : i₂ < hU.length),
    idxMap[i₁]'(lenEq.symm ▸ Nat.lt_trans h12 h2) = idxMap[i₂]'(lenEq.symm ▸ h2) →
    ∃ a1 a2 R1 W1 R2 W2,
      hU[i₁]? = some (.segment a1 R1 W1) ∧ hU[i₂]? = some (.segment a2 R2 W2) ∧
      a1 ≠ a2 ∧ R1 = ∅ ∧ R2 = ∅
  fwd : ∀ i (hi : i < hU.length) xU xP,
    hU[i]? = some xU → hP[idxMap[i]'(lenEq.symm ▸ hi)]? = some xP →
    OccSimBack cfg gather xU xP
  revSeg : ∀ (iP : Nat) aP RP WP, hP[iP]? = some (Occurrence.segment aP RP WP) →
    (∀ q ∈ WP, ¬ IsPersistInputAddr q ∧
      ∃ (iU : Nat) (hiU : iU < hU.length), idxMap[iU]'(lenEq.symm ▸ hiU) = iP ∧
        ∃ aU RU WU, hU[iU]? = some (Occurrence.segment aU RU WU) ∧ backAgent cfg gather aU = aP ∧ q ∈ WU) ∧
    (∀ q ∈ RP, ¬ IsPersistInputAddr q →
      ∃ (iU : Nat) (hiU : iU < hU.length), idxMap[iU]'(lenEq.symm ▸ hiU) = iP ∧
        ∃ aU RU WU, hU[iU]? = some (Occurrence.segment aU RU WU) ∧ backAgent cfg gather aU = aP ∧ q ∈ RU)
  revIss : ∀ (iP : Nat) aP eP, hP[iP]? = some (Occurrence.issued aP eP) →
    ∃ (iU : Nat) (hiU : iU < hU.length), idxMap[iU]'(lenEq.symm ▸ hiU) = iP ∧
      ∃ aU eU, hU[iU]? = some (Occurrence.issued aU eU) ∧ OccSimBack cfg gather (.issued aU eU) (.issued aP eP)
  noDelP : ∀ (iP : Nat) a t s, hP[iP]? ≠ some (Occurrence.delivered a t s)
  issuedPrefixEq : ∀ iU (hiU : iU < hU.length) aU eU, hU[iU]? = some (.issued aU eU) →
    ((hP.take (idxMap[iU]'(lenEq.symm ▸ hiU))).filterMap Occurrence.event?) =
      ((hU.take iU).filterMap Occurrence.event?).map (fun ae => (backAgent cfg gather ae.1, ae.2)) ∧
    ((hP.take (idxMap[iU]'(lenEq.symm ▸ hiU) + 1)).filterMap Occurrence.event?) =
      ((hU.take (iU + 1)).filterMap Occurrence.event?).map (fun ae => (backAgent cfg gather ae.1, ae.2))
  issuedTotalEq : (hP.filterMap Occurrence.event?) =
    (hU.filterMap Occurrence.event?).map (fun ae => (backAgent cfg gather ae.1, ae.2))

private theorem histSimStutter_nil (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) :
    HistSimStutter cfg gather [] [] [] where
  lenEq := rfl
  inRange := fun _ h => by cases h
  mono := fun _ _ _ h => by cases h
  eqOnlyDiffSeg := fun _ _ _ h => by cases h
  fwd := fun _ h _ _ _ _ => by cases h
  revSeg := fun _ _ _ _ h => by simp at h
  revIss := fun _ _ _ h => by simp at h
  noDelP := fun _ _ _ _ h => by simp at h
  issuedPrefixEq := fun _ h _ _ _ => by cases h
  issuedTotalEq := rfl

private theorem histSimStutter_append_seg1 {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {hP hU : History} {idxMap : List Nat}
    (hs : HistSimStutter cfg gather hP hU idxMap)
    {aU aP : Agent} {RU WU RP WP : Set Addr}
    (hba : backAgent cfg gather aU = aP)
    (hW : WP = WU) (hWnotIn : ∀ q ∈ WU, ¬ IsPersistInputAddr q)
    (hRsub : RU ⊆ RP) (hRdiff : ∀ q ∈ RP, ¬ IsPersistInputAddr q → q ∈ RU) :
    HistSimStutter cfg gather (hP ++ [.segment aP RP WP]) (hU ++ [.segment aU RU WU])
      (idxMap ++ [hP.length]) := by
  have hlen : (idxMap ++ [hP.length]).length = (hU ++ [Occurrence.segment aU RU WU]).length := by
    simp [hs.lenEq]
  have hgetIdx : ∀ i (hi : i < (hU ++ [Occurrence.segment aU RU WU]).length),
      (idxMap ++ [hP.length])[i]'(hlen.symm ▸ hi) =
        if hlt : i < hU.length then idxMap[i]'(hs.lenEq.symm ▸ hlt) else hP.length := by
    intro i hi
    by_cases hlt : i < hU.length
    · simp only [hlt, ↓reduceDIte]
      exact List.getElem_append_left (hs.lenEq.symm ▸ hlt)
    · simp only [hlt, ↓reduceDIte]
      have hiEq : i = idxMap.length := by have := hs.lenEq; simp at hi; omega
      simp [List.getElem_append_right (Nat.le_of_eq hiEq.symm), hiEq]
  refine ⟨hlen, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi
    rw [hgetIdx i hi]
    split_ifs with hlt
    · exact Nat.lt_trans (hs.inRange i hlt) (by simp)
    · simp
  · intro i₁ i₂ h12 h2
    rw [hgetIdx i₁ (Nat.lt_trans h12 h2), hgetIdx i₂ h2]
    split_ifs with h1 h2'
    · exact hs.mono i₁ i₂ h12 h2'
    · exact Nat.le_of_lt (hs.inRange i₁ h1)
    · simp at h2; omega
    · exact Nat.le_refl _
  · intro i₁ i₂ h12 h2 heq
    rw [hgetIdx i₁ (Nat.lt_trans h12 h2), hgetIdx i₂ h2] at heq
    split_ifs at heq with h1 h2'
    · obtain ⟨a1, a2, R1, W1, R2, W2, hu1, hu2, hne, hr1, hr2⟩ := hs.eqOnlyDiffSeg i₁ i₂ h12 h2' heq
      exact ⟨a1, a2, R1, W1, R2, W2, by rw [List.getElem?_append_left h1]; exact hu1,
        by rw [List.getElem?_append_left h2']; exact hu2, hne, hr1, hr2⟩
    · exact absurd heq (Nat.ne_of_lt (hs.inRange i₁ h1))
    · simp at h2; omega
    · simp at h2; omega
  · intro i hi xU xP hxU hxP
    rw [hgetIdx i hi] at hxP
    split_ifs at hxP with hlt
    · rw [List.getElem?_append_left hlt] at hxU
      rw [List.getElem?_append_left (hs.inRange i hlt)] at hxP
      exact hs.fwd i hlt xU xP hxU hxP
    · have hiEq : i = hU.length := by simp at hi; omega
      subst hiEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hxU
      rw [List.getElem?_append_right (Nat.le_refl _)] at hxP
      simp at hxU hxP; subst hxU; subst hxP
      exact ⟨hba, by rw [hW], hRsub⟩
  · intro iP aP' RP' WP' hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨hw, hr⟩ := hs.revSeg iP aP' RP' WP' hget
      refine ⟨fun q hq => ?_, fun q hq hn => ?_⟩
      · obtain ⟨hni, iU, hiU, hidx, aU', RU', WU', hgu, hba', hqW⟩ := hw q hq
        refine ⟨hni, iU, Nat.lt_trans hiU (by simp), ?_, aU', RU', WU',
          by rw [List.getElem?_append_left hiU]; exact hgu, hba', hqW⟩
        rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
      · obtain ⟨iU, hiU, hidx, aU', RU', WU', hgu, hba', hqR⟩ := hr q hq hn
        refine ⟨iU, Nat.lt_trans hiU (by simp), ?_, aU', RU', WU',
          by rw [List.getElem?_append_left hiU]; exact hgu, hba', hqR⟩
        rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hget
      simp at hget; rcases hget with ⟨rfl, rfl, rfl⟩
      refine ⟨fun q hq => ?_, fun q hq hn => ?_⟩
      · rw [hW] at hq
        refine ⟨hWnotIn q hq, hU.length, by simp, ?_, aU, RU, WU, by simp, hba, hq⟩
        rw [hgetIdx hU.length (by simp), dif_neg (Nat.lt_irrefl _)]
      · refine ⟨hU.length, by simp, ?_, aU, RU, WU, by simp, hba, hRdiff q hq hn⟩
        rw [hgetIdx hU.length (by simp), dif_neg (Nat.lt_irrefl _)]
  · intro iP aP' eP' hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨iU, hiU, hidx, aU', eU', hgu, hsim⟩ := hs.revIss iP aP' eP' hget
      refine ⟨iU, Nat.lt_trans hiU (by simp), ?_, aU', eU',
        by rw [List.getElem?_append_left hiU]; exact hgu, hsim⟩
      rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · intro iP a t s hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget; exact hs.noDelP iP a t s hget
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq; rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · intro iU hiU aU' eU' hget
    by_cases hlt : iU < hU.length
    · rw [List.getElem?_append_left hlt] at hget
      rw [hgetIdx iU hiU, dif_pos hlt]
      have hir := hs.inRange iU hlt
      rw [List.take_append_of_le_length (Nat.le_of_lt hir),
          List.take_append_of_le_length (Nat.le_of_lt hlt),
          List.take_append_of_le_length hir,
          List.take_append_of_le_length hlt]
      exact hs.issuedPrefixEq iU hlt aU' eU' hget
    · have hiEq : iU = hU.length := by simp at hiU; omega
      subst hiEq; rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · rw [List.filterMap_append, List.filterMap_append, hs.issuedTotalEq]
    simp [Occurrence.event?]

private theorem histSimStutter_append_seg2 {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {hP hU : History} {idxMap : List Nat}
    (hs : HistSimStutter cfg gather hP hU idxMap)
    {aU1 aU2 aP : Agent} {W1 W2 RP WP : Set Addr}
    (hne : aU1 ≠ aU2)
    (hba1 : backAgent cfg gather aU1 = aP) (hba2 : backAgent cfg gather aU2 = aP)
    (hW : WP = W1 ∪ W2) (hW1 : ∀ q ∈ W1, ¬ IsPersistInputAddr q) (hW2 : ∀ q ∈ W2, ¬ IsPersistInputAddr q)
    (hRP : ∀ q ∈ RP, IsPersistInputAddr q) :
    HistSimStutter cfg gather (hP ++ [.segment aP RP WP])
      (hU ++ [.segment aU1 ∅ W1, .segment aU2 ∅ W2])
      (idxMap ++ [hP.length, hP.length]) := by
  have hlen : (idxMap ++ [hP.length, hP.length]).length =
      (hU ++ [Occurrence.segment aU1 ∅ W1, Occurrence.segment aU2 ∅ W2]).length := by
    simp [hs.lenEq]
  have hgetIdx : ∀ i (hi : i < (hU ++ [Occurrence.segment aU1 ∅ W1, Occurrence.segment aU2 ∅ W2]).length),
      (idxMap ++ [hP.length, hP.length])[i]'(hlen.symm ▸ hi) =
        if hlt : i < hU.length then idxMap[i]'(hs.lenEq.symm ▸ hlt) else hP.length := by
    intro i hi
    by_cases hlt : i < hU.length
    · simp only [hlt, ↓reduceDIte]
      exact List.getElem_append_left (hs.lenEq.symm ▸ hlt)
    · simp only [hlt, ↓reduceDIte]
      have hge : idxMap.length ≤ i := by have := hs.lenEq; omega
      rw [List.getElem_append_right hge]
      have hcases : i - idxMap.length = 0 ∨ i - idxMap.length = 1 := by have := hs.lenEq; simp at hi; omega
      rcases hcases with h0 | h0 <;> simp [h0]
  refine ⟨hlen, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi
    rw [hgetIdx i hi]
    split_ifs with hlt
    · exact Nat.lt_trans (hs.inRange i hlt) (by simp)
    · simp
  · intro i₁ i₂ h12 h2
    rw [hgetIdx i₁ (Nat.lt_trans h12 h2), hgetIdx i₂ h2]
    split_ifs with h1 h2'
    · exact hs.mono i₁ i₂ h12 h2'
    · exact Nat.le_of_lt (hs.inRange i₁ h1)
    · omega
    · exact Nat.le_refl _
  · intro i₁ i₂ h12 h2 heq
    rw [hgetIdx i₁ (Nat.lt_trans h12 h2), hgetIdx i₂ h2] at heq
    split_ifs at heq with h1 h2'
    · obtain ⟨a1, a2, R1, W1', R2, W2', hu1, hu2, hne', hr1, hr2⟩ := hs.eqOnlyDiffSeg i₁ i₂ h12 h2' heq
      exact ⟨a1, a2, R1, W1', R2, W2', by rw [List.getElem?_append_left h1]; exact hu1,
        by rw [List.getElem?_append_left h2']; exact hu2, hne', hr1, hr2⟩
    · exact absurd heq (Nat.ne_of_lt (hs.inRange i₁ h1))
    · omega
    · have hi1 : i₁ = hU.length := by simp at h2; omega
      have hi2 : i₂ = hU.length + 1 := by simp at h2; omega
      subst hi1; subst hi2
      refine ⟨aU1, aU2, ∅, W1, ∅, W2, ?_, ?_, hne, rfl, rfl⟩
      · rw [List.getElem?_append_right (Nat.le_refl _)]; simp
      · rw [List.getElem?_append_right (by omega)]; simp
  · intro i hi xU xP hxU hxP
    rw [hgetIdx i hi] at hxP
    split_ifs at hxP with hlt
    · rw [List.getElem?_append_left hlt] at hxU
      rw [List.getElem?_append_left (hs.inRange i hlt)] at hxP
      exact hs.fwd i hlt xU xP hxU hxP
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hxU
      rw [List.getElem?_append_right (Nat.le_refl _)] at hxP
      simp at hxP; subst hxP
      have hcases : i - hU.length = 0 ∨ i - hU.length = 1 := by simp at hi; omega
      rcases hcases with h0 | h1
      · simp [h0] at hxU; subst hxU
        exact ⟨hba1, by rw [hW]; exact Set.subset_union_left, Set.empty_subset _⟩
      · simp [h1] at hxU; subst hxU
        exact ⟨hba2, by rw [hW]; exact Set.subset_union_right, Set.empty_subset _⟩
  · intro iP aP' RP' WP' hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨hw, hr⟩ := hs.revSeg iP aP' RP' WP' hget
      refine ⟨fun q hq => ?_, fun q hq hn => ?_⟩
      · obtain ⟨hni, iU, hiU, hidx, aU', RU', WU', hgu, hba', hqW⟩ := hw q hq
        refine ⟨hni, iU, Nat.lt_trans hiU (by simp), ?_, aU', RU', WU',
          by rw [List.getElem?_append_left hiU]; exact hgu, hba', hqW⟩
        rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
      · obtain ⟨iU, hiU, hidx, aU', RU', WU', hgu, hba', hqR⟩ := hr q hq hn
        refine ⟨iU, Nat.lt_trans hiU (by simp), ?_, aU', RU', WU',
          by rw [List.getElem?_append_left hiU]; exact hgu, hba', hqR⟩
        rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hget
      simp at hget; rcases hget with ⟨rfl, rfl, rfl⟩
      refine ⟨fun q hq => ?_, fun q hq hn => False.elim (hn (hRP q hq))⟩
      rw [hW] at hq
      rcases hq with hq1 | hq2
      · refine ⟨hW1 q hq1, hU.length, by simp, ?_, aU1, ∅, W1,
          by rw [List.getElem?_append_right (Nat.le_refl _)]; simp, hba1, hq1⟩
        rw [hgetIdx hU.length (by simp), dif_neg (Nat.lt_irrefl _)]
      · refine ⟨hW2 q hq2, hU.length + 1, by simp, ?_, aU2, ∅, W2,
          by rw [List.getElem?_append_right (by omega)]; simp, hba2, hq2⟩
        rw [hgetIdx (hU.length + 1) (by simp), dif_neg (by omega)]
  · intro iP aP' eP' hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨iU, hiU, hidx, aU', eU', hgu, hsim⟩ := hs.revIss iP aP' eP' hget
      refine ⟨iU, Nat.lt_trans hiU (by simp), ?_, aU', eU',
        by rw [List.getElem?_append_left hiU]; exact hgu, hsim⟩
      rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq; rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · intro iP a t s hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget; exact hs.noDelP iP a t s hget
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq; rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · intro iU hiU aU' eU' hget
    by_cases hlt : iU < hU.length
    · rw [List.getElem?_append_left hlt] at hget
      rw [hgetIdx iU hiU, dif_pos hlt]
      have hir := hs.inRange iU hlt
      rw [List.take_append_of_le_length (Nat.le_of_lt hir),
          List.take_append_of_le_length (Nat.le_of_lt hlt),
          List.take_append_of_le_length hir,
          List.take_append_of_le_length hlt]
      exact hs.issuedPrefixEq iU hlt aU' eU' hget
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hget
      have hcases : iU - hU.length = 0 ∨ iU - hU.length = 1 := by simp at hiU; omega
      rcases hcases with h0 | h0 <;> simp [h0] at hget
  · rw [List.filterMap_append, List.filterMap_append, hs.issuedTotalEq]
    simp [Occurrence.event?]

private theorem histSimStutter_append_iss {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {hP hU : History} {idxMap : List Nat}
    (hs : HistSimStutter cfg gather hP hU idxMap)
    {aU aP : Agent} {eU eP : Emission}
    (hsim : OccSimBack cfg gather (.issued aU eU) (.issued aP eP)) :
    HistSimStutter cfg gather (hP ++ [.issued aP eP]) (hU ++ [.issued aU eU])
      (idxMap ++ [hP.length]) := by
  have hlen : (idxMap ++ [hP.length]).length = (hU ++ [Occurrence.issued aU eU]).length := by
    simp [hs.lenEq]
  have hgetIdx : ∀ i (hi : i < (hU ++ [Occurrence.issued aU eU]).length),
      (idxMap ++ [hP.length])[i]'(hlen.symm ▸ hi) =
        if hlt : i < hU.length then idxMap[i]'(hs.lenEq.symm ▸ hlt) else hP.length := by
    intro i hi
    by_cases hlt : i < hU.length
    · simp only [hlt, ↓reduceDIte]
      exact List.getElem_append_left (hs.lenEq.symm ▸ hlt)
    · simp only [hlt, ↓reduceDIte]
      have hiEq : i = idxMap.length := by have := hs.lenEq; simp at hi; omega
      simp [List.getElem_append_right (Nat.le_of_eq hiEq.symm), hiEq]
  refine ⟨hlen, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi
    rw [hgetIdx i hi]
    split_ifs with hlt
    · exact Nat.lt_trans (hs.inRange i hlt) (by simp)
    · simp
  · intro i₁ i₂ h12 h2
    rw [hgetIdx i₁ (Nat.lt_trans h12 h2), hgetIdx i₂ h2]
    split_ifs with h1 h2'
    · exact hs.mono i₁ i₂ h12 h2'
    · exact Nat.le_of_lt (hs.inRange i₁ h1)
    · simp at h2; omega
    · exact Nat.le_refl _
  · intro i₁ i₂ h12 h2 heq
    rw [hgetIdx i₁ (Nat.lt_trans h12 h2), hgetIdx i₂ h2] at heq
    split_ifs at heq with h1 h2'
    · obtain ⟨a1, a2, R1, W1, R2, W2, hu1, hu2, hne, hr1, hr2⟩ := hs.eqOnlyDiffSeg i₁ i₂ h12 h2' heq
      exact ⟨a1, a2, R1, W1, R2, W2, by rw [List.getElem?_append_left h1]; exact hu1,
        by rw [List.getElem?_append_left h2']; exact hu2, hne, hr1, hr2⟩
    · exact absurd heq (Nat.ne_of_lt (hs.inRange i₁ h1))
    · simp at h2; omega
    · simp at h2; omega
  · intro i hi xU xP hxU hxP
    rw [hgetIdx i hi] at hxP
    split_ifs at hxP with hlt
    · rw [List.getElem?_append_left hlt] at hxU
      rw [List.getElem?_append_left (hs.inRange i hlt)] at hxP
      exact hs.fwd i hlt xU xP hxU hxP
    · have hiEq : i = hU.length := by simp at hi; omega
      subst hiEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hxU
      rw [List.getElem?_append_right (Nat.le_refl _)] at hxP
      simp at hxU hxP; subst hxU; subst hxP; exact hsim
  · intro iP aP' RP' WP' hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨hw, hr⟩ := hs.revSeg iP aP' RP' WP' hget
      refine ⟨fun q hq => ?_, fun q hq hn => ?_⟩
      · obtain ⟨hni, iU, hiU, hidx, aU', RU', WU', hgu, hba', hqW⟩ := hw q hq
        refine ⟨hni, iU, Nat.lt_trans hiU (by simp), ?_, aU', RU', WU',
          by rw [List.getElem?_append_left hiU]; exact hgu, hba', hqW⟩
        rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
      · obtain ⟨iU, hiU, hidx, aU', RU', WU', hgu, hba', hqR⟩ := hr q hq hn
        refine ⟨iU, Nat.lt_trans hiU (by simp), ?_, aU', RU', WU',
          by rw [List.getElem?_append_left hiU]; exact hgu, hba', hqR⟩
        rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq; rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · intro iP aP' eP' hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget
      obtain ⟨iU, hiU, hidx, aU', eU', hgu, hsim'⟩ := hs.revIss iP aP' eP' hget
      refine ⟨iU, Nat.lt_trans hiU (by simp), ?_, aU', eU',
        by rw [List.getElem?_append_left hiU]; exact hgu, hsim'⟩
      rw [hgetIdx iU (Nat.lt_trans hiU (by simp)), dif_pos hiU]; exact hidx
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hget
      simp at hget; rcases hget with ⟨rfl, rfl⟩
      refine ⟨hU.length, by simp, ?_, aU, eU, by simp, hsim⟩
      rw [hgetIdx hU.length (by simp), dif_neg (Nat.lt_irrefl _)]
  · intro iP a t s hget
    by_cases hlt : iP < hP.length
    · rw [List.getElem?_append_left hlt] at hget; exact hs.noDelP iP a t s hget
    · have hiEq : iP = hP.length := by
        have hlenP := (List.getElem?_eq_some_iff.mp hget).1; simp at hlenP; omega
      subst hiEq; rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
  · intro iU hiU aU' eU' hget
    by_cases hlt : iU < hU.length
    · rw [List.getElem?_append_left hlt] at hget
      rw [hgetIdx iU hiU, dif_pos hlt]
      have hir := hs.inRange iU hlt
      rw [List.take_append_of_le_length (Nat.le_of_lt hir),
          List.take_append_of_le_length (Nat.le_of_lt hlt),
          List.take_append_of_le_length hir,
          List.take_append_of_le_length hlt]
      exact hs.issuedPrefixEq iU hlt aU' eU' hget
    · have hiEq : iU = hU.length := by simp at hiU; omega
      subst hiEq
      rw [hgetIdx hU.length hiU, dif_neg (Nat.lt_irrefl _)]
      rw [List.getElem?_append_right (Nat.le_refl _)] at hget; simp at hget
      rcases hget with ⟨rfl, rfl⟩
      rcases hsim with ⟨_, rfl, _⟩
      constructor
      · rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length,
            List.take_append_of_le_length (Nat.le_refl _), List.take_length]
        exact hs.issuedTotalEq
      · rw [show hP.length + 1 = (hP ++ [Occurrence.issued aP (mapEmit (backAgent cfg gather) eU)]).length by simp,
            List.take_length,
            show hU.length + 1 = (hU ++ [Occurrence.issued aU eU]).length by simp,
            List.take_length, List.filterMap_append, List.filterMap_append, List.map_append, hs.issuedTotalEq]
        simp [Occurrence.event?, mapEmit]
  · rcases hsim with ⟨_, rfl, _⟩
    rw [List.filterMap_append, List.filterMap_append, List.map_append, hs.issuedTotalEq]
    simp [Occurrence.event?, mapEmit]

/-! #### Monotone Backward `DirectHB` and `HB` Transfer (Zero `CountingEdge`s!) -/

private theorem directHB_back {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2} {w : CellWrites}
    {hP hU : History} {idxMap : List Nat}
    (hs : HistSimStutter cfg gather hP hU idxMap)
    {p : Addr} {iU jU : Nat}
    (d : DirectHB (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) hU p iU jU) :
    ∃ (hiU : iU < hU.length) (hjU : jU < hU.length),
      DirectHB (persistentUnifiedLaunch cfg w) hP p
        (idxMap[iU]'(hs.lenEq.symm ▸ hiU)) (idxMap[jU]'(hs.lenEq.symm ▸ hjU)) := by
  obtain ⟨xU, yU, hxU, hyU, hlt, hdisj⟩ := d
  have hjU : jU < hU.length := (List.getElem?_eq_some_iff.mp hyU).1
  have hiU : iU < hU.length := Nat.lt_trans hlt hjU
  let iP := idxMap[iU]'(hs.lenEq.symm ▸ hiU)
  let jP := idxMap[jU]'(hs.lenEq.symm ▸ hjU)
  have hiP : iP < hP.length := hs.inRange iU hiU
  have hjP : jP < hP.length := hs.inRange jU hjU
  obtain ⟨xP, hxP⟩ : ∃ xP, hP[iP]? = some xP := ⟨hP[iP], List.getElem?_eq_getElem hiP⟩
  obtain ⟨yP, hyP⟩ : ∃ yP, hP[jP]? = some yP := ⟨hP[jP], List.getElem?_eq_getElem hjP⟩
  have hle : iP ≤ jP := hs.mono iU jU hlt hjU
  have hsim1 := hs.fwd iU hiU xU xP hxU hxP
  have hsim2 := hs.fwd jU hjU yU yP hyU hyP
  have hneIdx : iP < jP := by
    by_contra hnot
    have heq : iP = jP := Nat.le_antisymm hle (Nat.le_of_not_lt hnot)
    obtain ⟨a1, a2, R1, W1, R2, W2, hu1, hu2, hne, _, _⟩ := hs.eqOnlyDiffSeg iU jU hlt hjU heq
    rw [hxU] at hu1; cases hu1
    rw [hyU] at hu2; cases hu2
    rcases hdisj with ⟨a, ha1, ha2⟩ | hround | ⟨_, _, he1, _⟩ | ⟨_, _, _, _, he1, _⟩ | hcnt | hbar | hquiet
    · simp [Occurrence.program?] at ha1 ha2; exact hne (ha1.trans ha2.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
      rw [hxU] at hsrc; simp [Bind.bind, Option.bind, Occurrence.event?] at hsrc
    · simp [Occurrence.event?] at he1
    · simp [Occurrence.event?] at he1
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hcnt
      rw [hxU] at hsrc; simp [Bind.bind, Option.bind, Occurrence.event?] at hsrc
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [hxU] at hdel; cases hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
      rw [hxU] at hdel; cases hdel
  refine ⟨hiU, hjU, xP, yP, hxP, hyP, hneIdx, ?_⟩
  rcases hdisj with ⟨a, ha1, ha2⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨e1, e2, c, m, he1, he2, hrel, hrf, hsync⟩ | hcnt | hbar | hquiet
  · -- ProgramOrder
    refine Or.inl ⟨backAgent cfg gather a, ?_, ?_⟩
    · cases xU <;> cases xP <;> (simp only [OccSimBack] at hsim1; try exact False.elim hsim1) <;>
        (simp only [Occurrence.program?, Option.some.injEq] at ha1 ⊢; rw [← ha1, hsim1.1])
    · cases yU <;> cases yP <;> (simp only [OccSimBack] at hsim2; try exact False.elim hsim2) <;>
        (simp only [Occurrence.program?, Option.some.injEq] at ha2 ⊢; rw [← ha2, hsim2.1])
  · -- RoundEdge
    refine Or.inr (Or.inl ?_)
    obtain ⟨c, a, b, m, m', members, k, hkind, hros, hnd, ham, hbm, hinit, hkpos, _, hsrc, hdst, hall, ⟨harrI, harrJ⟩, hpairs⟩ := hround
    cases xU <;> cases xP <;> (simp only [OccSimBack] at hsim1; try exact False.elim hsim1)
    · rw [hxU] at hsrc; simp [Bind.bind, Option.bind, Occurrence.event?] at hsrc
    cases yU <;> cases yP <;> (simp only [OccSimBack] at hsim2; try exact False.elim hsim2)
    · rw [hyU] at hdst; simp [Bind.bind, Option.bind, Occurrence.event?] at hdst
    rename_i a1U e1U a1P e1P a2U e2U a2P e2P
    rcases hsim1 with ⟨hba1, rfl, ha1e, _, _, hrel1, _, _, _⟩
    rcases hsim2 with ⟨hba2, rfl, ha2e, _, _, _, hacq2, _, _⟩
    rw [hxU] at hsrc; simp only [Bind.bind, Option.bind, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
    rw [hyU] at hdst; simp only [Bind.bind, Option.bind, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hdst
    rcases hsrc with ⟨rfl, he1U⟩; rcases hdst with ⟨rfl, he2U⟩
    have hcta_of_mem : ∀ who ∈ members, ∃ (r' : Fin 2) (p' : Fin cfg.P), who = cta r' p' := by
      intro who hwho
      cases c with
      | rendezvous n =>
        match n with
        | 0 =>
          simp [unifiedScaledLaunch] at hros; subst hros
          obtain ⟨p', _, rfl⟩ := List.mem_map.mp hwho; exact ⟨0, p', rfl⟩
        | 2 =>
          simp [unifiedScaledLaunch] at hros; subst hros
          obtain ⟨p', _, rfl⟩ := List.mem_map.mp hwho; exact ⟨1, p', rfl⟩
        | n + 3 | 1 => simp [unifiedScaledLaunch] at hros
      | _ => simp [unifiedScaledLaunch] at hros
    have hrosP : (persistentUnifiedLaunch cfg w).roster c = some members := by
      cases c <;> (simp [unifiedScaledLaunch, persistentLaunchMode] at hros ⊢; try exact hros)
    have hbaA : backAgent cfg gather e1U.actor = e1U.actor := by
      obtain ⟨r', p', hrp⟩ := hcta_of_mem e1U.actor ham; rw [hrp, backAgent_cta]
    have hbaB : backAgent cfg gather e2U.actor = e2U.actor := by
      obtain ⟨r', p', hrp⟩ := hcta_of_mem e2U.actor hbm; rw [hrp, backAgent_cta]
    have hprefI := (hs.issuedPrefixEq iU hiU a1U e1U hxU).2
    have hprefJ := (hs.issuedPrefixEq jU hjU a2U e2U hyU).1
    have hcountMap : ∀ (L : List (Agent × Event)) (who : Agent), who ∈ members →
        (L.map (fun ae => (backAgent cfg gather ae.1, ae.2))).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) =
        L.countP (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) := by
      intro L who hwho
      obtain ⟨r', p', rfl⟩ := hcta_of_mem who hwho
      induction L with
      | nil => rfl
      | cons hd tl ih =>
        simp only [List.map_cons, List.countP_cons, ih, backAgent_eq_cta_iff]
    refine ⟨c, e1U.actor, e2U.actor, m, m', members, k, hkind, hrosP, hnd, ham, hbm,
      by cases c <;> simp [Launch.initialCount, persistentLaunchMode, unifiedScaledLaunch] at hinit ⊢,
      hkpos, hneIdx, ?_, ?_, ?_, ⟨?_, ?_⟩, ?_⟩
    · rw [hxP]; simp [Occurrence.event?, mapEmit, hbaA, he1U]
    · rw [hyP]; simp [Occurrence.event?, mapEmit, hbaB, he2U]
    · intro z hz ae hae bp hbp hbc
      have haeIn : ae ∈ (hP.take jP).filterMap Occurrence.event? :=
        List.mem_filterMap.mpr ⟨z, hz, hae⟩
      rw [hprefJ] at haeIn
      obtain ⟨aeU, haeUIn, rfl⟩ := List.mem_map.mp haeIn
      obtain ⟨zU, hzU, hzUev⟩ := List.mem_filterMap.mp haeUIn
      have hres := hall zU hzU aeU hzUev bp hbp hbc
      obtain ⟨r', p', hrp⟩ := hcta_of_mem aeU.1 hres.1
      rw [hrp, backAgent_cta]; exact ⟨hrp ▸ hres.1, hres.2⟩
    · dsimp only; rw [hprefI, hcountMap _ _ ham]; exact harrI
    · intro who hwho; dsimp only; rw [hprefJ, hcountMap _ _ hwho]; exact harrJ who hwho
    · simpa [hbaA, hbaB] using
        (mode_pairs_backAgent cfg gather .global p e1U.actor e2U.actor m m'
          (fun s o hm => by
            have hrel' : o.releases = Bool.true := by rw [hm] at hpairs; cases m' <;> simp [Mode.Pairs] at hpairs; exact hpairs.1
            exact hrel1 c s o (by simp [he1U, Event.releaseOf?, hm, hrel']))
          (fun s o hm => by
            have hacq' : o.acquires = Bool.true := by rw [hm] at hpairs; cases m <;> simp [Mode.Pairs] at hpairs; exact hpairs.2.1
            exact hacq2 c s o (by simp [he2U, Event.acquireOf?, hm, hacq']))).mpr hpairs
  · -- initiate/delivered: impossible
    cases yU <;> cases yP <;> simp [OccSimBack] at hsim2 <;> cases hdel
  · -- SyncEdge + ReadsFrom
    refine Or.inr (Or.inr (Or.inr (Or.inl ?_)))
    cases xU <;> cases xP <;> (simp only [OccSimBack] at hsim1; try exact False.elim hsim1)
    · simp [Occurrence.event?] at he1
    cases yU <;> cases yP <;> (simp only [OccSimBack] at hsim2; try exact False.elim hsim2)
    · simp [Occurrence.event?] at he2
    rename_i a1U e1U a1P e1P a2U e2U a2P e2P
    rcases hsim1 with ⟨hba1, rfl, ha1e, _, _, hrel1, _, _, _⟩
    rcases hsim2 with ⟨hba2, rfl, ha2e, _, _, _, hacq2, _, _⟩
    simp only [Occurrence.event?, Option.some.injEq] at he1 he2
    subst he1; subst he2
    refine ⟨(backAgent cfg gather e1U.actor, e1U.event), (backAgent cfg gather e2U.actor, e2U.event),
      c, m, rfl, rfl, hrel, ?_, ?_⟩
    · refine ⟨hneIdx, fun kP zP hk1 hk2 hzk => ?_, hrf.2.2⟩
      cases zP with
      | delivered a t s => exact False.elim (hs.noDelP kP a t s hzk)
      | segment aP' RP' WP' =>
        cases c with
        | word q =>
          intro k' m' hacc hwr
          cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
          obtain ⟨_, kU, hkU, hkIdx, aU', RU', WU', hgu, _, hqW⟩ := (hs.revSeg kP aP' RP' WP' hzk).1 q hacc
          have hk1U : iU < kU := by
            by_contra hnot
            have hle' := Nat.le_of_not_lt hnot
            rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
            · omega
            · have := hs.mono kU iU hlt' hiU; omega
          have hk2U : kU < jU := by
            by_contra hnot
            have hle' := Nat.le_of_not_lt hnot
            rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
            · omega
            · have := hs.mono jU kU hlt' hkU; omega
          exact hrf.2.1 kU _ hk1U hk2U hgu .store .plain (by simp [Occurrence.access, hqW]) rfl
        | phase _ _ | rendezvous _ | delivered _ =>
          intro _ he; simp [Occurrence.event?] at he
      | issued aP' eP' =>
        obtain ⟨kU, hkU, hkIdx, aU', eU', hgu, hsimK⟩ := hs.revIss kP aP' eP' hzk
        have hk1U : iU < kU := by
          by_contra hnot
          have hle' := Nat.le_of_not_lt hnot
          rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
          · omega
          · have := hs.mono kU iU hlt' hiU; omega
        have hk2U : kU < jU := by
          by_contra hnot
          have hle' := Nat.le_of_not_lt hnot
          rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
          · omega
          · have := hs.mono jU kU hlt' hkU; omega
        have hExtU := hrf.2.1 kU _ hk1U hk2U hgu
        rcases hsimK with ⟨_, rfl, _⟩
        cases c with
        | word q => exact hExtU
        | phase _ _ | rendezvous _ | delivered _ =>
          intro ev hev bp hbp hbc
          simp only [Occurrence.event?, Option.some.injEq] at hev; subst hev
          exact hExtU _ rfl bp hbp hbc
    · obtain ⟨c', m1, m2, hr', ha', hpairs⟩ := hsync
      refine ⟨c', m1, m2, hr', ha', ?_⟩
      exact (mode_pairs_backAgent cfg gather .global p e1U.actor e2U.actor m1 m2
        (fun s o hm => hrel1 c' s o (by rwa [hm] at hr'))
        (fun s o hm => hacq2 c' s o (by rwa [hm] at ha'))).mpr hpairs
  · -- CountingEdge: impossible in `unifiedScaledLaunch` (every bump targets a barrier `.rendezvous`)
    exfalso
    obtain ⟨_, _, _, c, _, _, _, _, _, _, hsrc, hbump, _, _, hnotBar, _, _⟩ := hcnt
    cases xU <;> cases xP <;> (simp only [OccSimBack] at hsim1; try exact False.elim hsim1)
    · rw [hxU] at hsrc; simp [Occurrence.event?] at hsrc
    rename_i a1U e1U a1P e1P
    rcases hsim1 with ⟨_, rfl, _, _, _, _, _, hbar1, _⟩
    rw [hxU] at hsrc; simp only [Bind.bind, Option.bind, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
    rcases hsrc with ⟨_, rfl⟩
    exact hnotBar (hbar1 _ hbump)
  · -- BarrierCompletionEdge: impossible (no `.delivered`)
    obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hxU] at hdel; cases xU <;> cases xP <;> simp [OccSimBack] at hsim1 <;> cases hdel
  · -- QuietCompletionEdge: impossible (no `.delivered`)
    obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hxU] at hdel; cases xU <;> cases xP <;> simp [OccSimBack] at hsim1 <;> cases hdel

private theorem hb_back {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2} {w : CellWrites}
    {hP hU : History} {idxMap : List Nat}
    (hs : HistSimStutter cfg gather hP hU idxMap)
    {p : Addr} {iU jU : Nat} (hiU : iU < hU.length) (hjU : jU < hU.length)
    (hb : HB (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) hU p iU jU) :
    HB (persistentUnifiedLaunch cfg w) hP p
      (idxMap[iU]'(hs.lenEq.symm ▸ hiU)) (idxMap[jU]'(hs.lenEq.symm ▸ hjU)) := by
  induction hb with
  | single d =>
    obtain ⟨_, _, dP⟩ := directHB_back hs d
    exact .single dP
  | @tail b c hbc d ih =>
    obtain ⟨hbU, _, dP⟩ := directHB_back hs d
    exact .tail (ih hbU) dP

private theorem not_dataRace_of_stutter {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {w : CellWrites} {hP hU : History} {idxMap : List Nat}
    (hs : HistSimStutter cfg gather hP hU idxMap)
    (hdrfU : ¬ DataRace (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) hU) :
    ¬ DataRace (persistentUnifiedLaunch cfg w) hP := by
  intro ⟨iP, jP, xP, yP, p, k1, k2, m1, m2, hltP, hxP, hyP, hacc1, hacc2, hwr, hnotAt, hnotHBP⟩
  -- First show `¬ IsPersistInputAddr p`, since one of `xP, yP` writes `p` and no occurrence writes inputs
  have hnotIn : ¬ IsPersistInputAddr p := by
    rcases hwr with hw1 | hw2
    · cases xP with
      | delivered a t s => exact False.elim (hs.noDelP iP a t s hxP)
      | segment aP RP WP =>
        cases k1 <;> cases m1 <;> simp [Occurrence.access, AccessKind.writes] at hacc1 hw1
        exact ((hs.revSeg iP aP RP WP hxP).1 p hacc1).1
      | issued aP eP =>
        obtain ⟨_, _, _, _, eU, _, hsim⟩ := hs.revIss iP aP eP hxP
        rcases hsim with ⟨_, rfl, _, hni, _⟩
        exact hni k1 p m1 hacc1
    · cases yP with
      | delivered a t s => exact False.elim (hs.noDelP jP a t s hyP)
      | segment aP RP WP =>
        cases k2 <;> cases m2 <;> simp [Occurrence.access, AccessKind.writes] at hacc2 hw2
        exact ((hs.revSeg jP aP RP WP hyP).1 p hacc2).1
      | issued aP eP =>
        obtain ⟨_, _, _, _, eU, _, hsim⟩ := hs.revIss jP aP eP hyP
        rcases hsim with ⟨_, rfl, _, hni, _⟩
        exact hni k2 p m2 hacc2
  -- Lift both accesses to occurrences in `hU`
  have liftAcc : ∀ iP' xP' k' m', hP[iP']? = some xP' → xP'.access p k' m' →
      ∃ (iU' : Nat) (hiU' : iU' < hU.length) (xU' : Occurrence),
        idxMap[iU']'(hs.lenEq.symm ▸ hiU') = iP' ∧
        hU[iU']? = some xU' ∧ xU'.access p k' m' ∧
        backAgent cfg gather xU'.owner = xP'.owner ∧
        (∀ sc o, m' = .atomic sc o → sc ≠ .cta) := by
    intro iP' xP' k' m' hget hacc
    cases xP' with
    | delivered a t s => exact False.elim (hs.noDelP iP' a t s hget)
    | segment aP' RP' WP' =>
      cases k' <;> cases m' <;> simp [Occurrence.access] at hacc
      · obtain ⟨iU', hiU', hidx, aU', RU', WU', hgu, hba, hqR⟩ := (hs.revSeg iP' aP' RP' WP' hget).2 p hacc hnotIn
        exact ⟨iU', hiU', .segment aU' RU' WU', hidx, hgu, by simp [Occurrence.access, hqR], hba, fun _ _ h => by cases h⟩
      · obtain ⟨_, iU', hiU', hidx, aU', RU', WU', hgu, hba, hqW⟩ := (hs.revSeg iP' aP' RP' WP' hget).1 p hacc
        exact ⟨iU', hiU', .segment aU' RU' WU', hidx, hgu, by simp [Occurrence.access, hqW], hba, fun _ _ h => by cases h⟩
    | issued aP' eP' =>
      obtain ⟨iU', hiU', hidx, aU', eU', hgu, hsim⟩ := hs.revIss iP' aP' eP' hget
      rcases hsim with ⟨hba, rfl, hae, _, hnoCta, _⟩
      exact ⟨iU', hiU', .issued aU' eU', hidx, hgu, hacc,
        by simp [Occurrence.owner, mapEmit], fun sc o hm => hnoCta k' p sc o (by rwa [← hm])⟩
  obtain ⟨iU, hiU, xU, hidx1, hxU, hacc1U, hown1, hnc1⟩ := liftAcc iP xP k1 m1 hxP hacc1
  obtain ⟨jU, hjU, yU, hidx2, hyU, hacc2U, hown2, hnc2⟩ := liftAcc jP yP k2 m2 hyP hacc2
  have hltU : iU < jU := by
    by_contra hnot
    have hle' := Nat.le_of_not_lt hnot
    rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
    · omega
    · have := hs.mono jU iU hlt' hiU; omega
  have hnotAtU : ¬ Mode.AtomicFor xU.owner yU.owner m1 m2 := by
    rw [← mode_atomicFor_backAgent cfg gather xU.owner yU.owner m1 m2 hnc1 hnc2, hown1, hown2]
    exact hnotAt
  have hnotHBU : ¬ HB (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) hU p iU jU := by
    intro hbU
    have hbP := hb_back hs hiU hjU hbU
    rw [hidx1, hidx2] at hbP
    exact hnotHBP hbP
  exact hdrfU ⟨iU, jU, xU, yU, p, k1, k2, m1, m2, hltU, hxU, hyU, hacc1U, hacc2U, hwr, hnotAtU, hnotHBU⟩

/-! #### Persistent Producer Segment Step Wrappers -/

private theorem persistProd_setView_cell_addr (r sm : Fin 2) (σ : DistState) (b : BlockState)
    (reg : RegionName) (off : Nat) :
    (σ.setView (persistProd r sm) b).cell (ViewName.address (persistProd r sm) reg off) = b.mem reg off := by
  have ha : (persistProd r sm).cta? = some ⟨r.val, [sm.val]⟩ := rfl
  rw [DistState.setView_eq_setSubView,
      DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_address (persistProd r sm) reg off),
      ViewName.name_address]
  rfl

private theorem persistProd_setView_numRanks (r sm : Fin 2) (σ : DistState) (b : BlockState) :
    (σ.setView (persistProd r sm) b).numRanks = σ.numRanks := rfl

private theorem persistProd_startReady_of_init {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q)
    (r sm : Fin 2) :
    PersistStartReady sm (σ.view (persistProd r sm)) ∧
    pI32MemVal (σ.view (persistProd r sm)) "M_ptr" 0 = 2 ∧
    pI32MemVal (σ.view (persistProd r sm)) "gather_index_ptr" sm.val = (gather r sm).val ∧
    pI32MemVal (σ.view (persistProd r sm)) "expert_index_ptr" sm.val = expertOf r sm := by
  have hM : pI32MemVal (σ.view (persistProd r sm)) "M_ptr" 0 = 2 := by
    have h1 := persistProd_view_mem_reg r sm σ "M_ptr" 0 (Or.inl (Or.inl rfl))
    have h2 := hIn (pMCell r.val) (Or.inl rfl)
    have h3 := hv.2.2.2.2.2.2.1 r
    simp only [pMCell] at h2 h3
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped]
    rw [h1, h2, h3]; rfl
  have hG : pI32MemVal (σ.view (persistProd r sm)) "gather_index_ptr" sm.val = (gather r sm).val := by
    have h1 := persistProd_view_mem_reg r sm σ "gather_index_ptr" sm.val (Or.inl (Or.inr (Or.inl rfl)))
    have h2 := hIn (pGatherCell r.val sm.val) (Or.inr (Or.inl rfl))
    have h3 := hv.2.2.2.2.2.2.2.1 r sm
    simp only [pGatherCell] at h2 h3
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped]
    rw [h1, h2, h3]; rfl
  have hE : pI32MemVal (σ.view (persistProd r sm)) "expert_index_ptr" sm.val = expertOf r sm := by
    have h1 := persistProd_view_mem_reg r sm σ "expert_index_ptr" sm.val (Or.inl (Or.inr (Or.inr (Or.inl rfl))))
    have h2 := hIn (pExpertCell r.val sm.val) (Or.inr (Or.inr (Or.inl rfl)))
    have h3 := hv.2.2.2.2.2.2.2.2 r sm
    simp only [pExpertCell] at h2 h3
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped]
    rw [h1, h2, h3]; rfl
  have hpid : (σ.view (persistProd r sm)).pids 0 = sm.val := rfl
  exact ⟨⟨hpid, hM, ⟨gather r sm, hG⟩, ⟨expertOf r sm, hE⟩⟩, hM, hG, hE⟩

private theorem persistProd_tileReady_of_init {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q)
    (r sm : Fin 2) :
    PersistTileReady sm (σ.view (persistProd r sm)) := by
  have h := persistProd_startReady_of_init hv hIn r sm
  exact ⟨⟨gather r sm, h.2.2.1⟩, ⟨expertOf r sm, h.2.2.2⟩⟩

private theorem persistProd_seg_run_start (cfg : PersistConfig) (relOnly : Bool)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q)
    (r sm : Fin 2) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .start).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .start).reads σ ⊆ {q | IsPersistInputAddr q} ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .start).writes σ =
        {q | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val j.val} ∧
      PersistLoopGuard cfg 0 (σ'.view (persistProd r sm)) ∧
      (∀ j : Fin cfg.P,
        σ'.cell (gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val j.val) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init r (gather r sm)
            (colOf cfg.P cfg.twoChunks (pCh0 cfg.twoChunks) j)))) ∧
      (∀ q, (∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val j.val) →
        σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  obtain ⟨hsr, hM, hG, hE⟩ := persistProd_startReady_of_init hv hIn r sm
  have hred := persistProd_seg_start_eq cfg relOnly r sm σ hsr
  obtain ⟨s2, hs2, h2p, h2u, h2n, h2g, _, _, h2out, _, hf2r, hf2w⟩ :=
    persistStart_step_and_foot cfg sm (σ.view (persistProd r sm)) rfl hM (gather r sm) hG (expertOf r sm) hE
  let σ' := σ.setView (persistProd r sm) s2
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .start
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .start).run σ = some σ' := by
    simp only [persistProdProgramMode, PersistPcGuard, if_pos hsr, hred.1, hs2, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .start).reads σ ⊆ {q | IsPersistInputAddr q} := by
    simp only [persistProdProgramMode, PersistPcGuard, if_pos hsr, hred.2.1, persistGuardAddrsOf]
    refine Set.union_subset ?_ (persistStartGuardAddrs_subset_input r sm)
    rintro q ⟨c, hc, rfl⟩
    have hreg := hf2r hc
    dsimp only
    rw [persistProd_viewAddr r sm c.1 c.2 (Or.inl hreg)]
    exact hreg
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .start).writes σ =
      {q | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val j.val} := by
    simp only [persistProdProgramMode, PersistPcGuard, if_pos hsr, hred.2.2.1, hf2w]
    ext q
    simp only [Set.mem_image, Set.mem_setOf_eq]
    constructor
    · rintro ⟨c, ⟨j, rfl⟩, rfl⟩
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]
      exact ⟨j, by simp [gemmCell, PersistConfig.N]⟩
    · rintro ⟨j, rfl⟩
      refine ⟨("grouped_gemm_out_ptr", (gather r sm).val * cfg.N + j.val), ⟨j, rfl⟩, ?_⟩
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]
      simp [gemmCell, PersistConfig.N]
  have hview : σ'.view (persistProd r sm) = s2 :=
    DistState.view_setView (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl σ s2 h2p h2u h2n
  refine ⟨σ', hrun, hreads, hwrites, hview ▸ h2g, ?_, ?_,
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩
  · intro j
    have haddr : ViewName.address (persistProd r sm) "grouped_gemm_out_ptr"
        ((gather r sm).val * cfg.N + j.val) =
        gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val j.val := by
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]; simp [gemmCell, PersistConfig.N]
    rw [← haddr, persistProd_setView_cell_addr, h2out j]
    have hsc := pScaledExact_eq_expected cfg gather expertOf init σ hIn r sm (pCh0 cfg.twoChunks) j
    simpa [pCh0] using congrArg (fun v => MemCell.of .bf16 (some v)) hsc
  · intro q hne
    exact hfs.frame σ σ' hrun q (by rw [hwrites]; rintro ⟨j, rfl⟩; exact hne j rfl)

private theorem persistProd_seg_run_iter0First_one (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).reads σ = ∅ ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).writes σ = ∅ ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hpcg : PersistPcGuard cfg sm .iter0AfterFirst (σ.view (persistProd r sm)) :=
    ⟨hg, fun h => by simp [htc] at h⟩
  have hred := persistProd_seg_iter0First_one_eq cfg htc relOnly r sm σ hg
  have hview := (persistProdEntered_props r sm 0 σ).2.2.1
  have hg0 : PersistLoopGuard cfg 0 ((persistProdEntered r sm 0 σ).view (persistProd r sm)) := by
    rw [hview]
    exact ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, _, _, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 _ hg0 (by rw [hview]; exact BlockState.setReg_same ..)
  let σ' := σ.setView (persistProd r sm) s1
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter0AfterFirst
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hs1, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).reads σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf, htc]
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).writes σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.2.1]
  exact ⟨σ', hrun, hreads, hwrites,
    fun q => hfs.frame σ σ' hrun q (by rw [hwrites]; exact Set.notMem_empty q),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩

private theorem persistProd_seg_run_iter0First_two (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q)
    (r sm : Fin 2) (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).reads σ ⊆ {q | IsPersistInputAddr q} ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).writes σ =
        {q | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)} ∧
      PersistLoopGuard cfg 1 (σ'.view (persistProd r sm)) ∧
      (∀ j : Fin cfg.P,
        σ'.cell (gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init r (gather r sm)
            (colOf cfg.P cfg.twoChunks (pCh1 htc) j)))) ∧
      (∀ q, (∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)) →
        σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have ht := persistProd_tileReady_of_init hv hIn r sm
  have hpcg : PersistPcGuard cfg sm .iter0AfterFirst (σ.view (persistProd r sm)) := ⟨hg, fun _ => ht⟩
  have hred := persistProd_seg_iter0First_two_eq cfg htc relOnly r sm σ hg ht
  have hview := (persistProdEntered_props r sm 0 σ).2.2.1
  have hsr := persistProd_startReady_of_init hv hIn r sm
  have hg0 : PersistLoopGuard cfg 0 ((persistProdEntered r sm 0 σ).view (persistProd r sm)) := by
    rw [hview]
    exact ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  have hG0 : pI32MemVal ((persistProdEntered r sm 0 σ).view (persistProd r sm)) "gather_index_ptr" sm.val =
      (gather r sm).val := by rw [hview]; exact hsr.2.2.1
  have hE0 : pI32MemVal ((persistProdEntered r sm 0 σ).view (persistProd r sm)) "expert_index_ptr" sm.val =
      expertOf r sm := by rw [hview]; exact hsr.2.2.2
  obtain ⟨s2, hs2, h2p, h2u, h2n, h2g, _, _, h2out, _, hf2r, hf2w⟩ :=
    persistIter0FirstTwo_step_and_foot cfg htc sm _ hg0 (by rw [hview]; exact BlockState.setReg_same ..)
      (gather r sm) hG0 (expertOf r sm) hE0
  let σ' := σ.setView (persistProd r sm) s2
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter0AfterFirst
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hs2, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).reads σ ⊆
      {q | IsPersistInputAddr q} := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf, htc, ↓reduceIte]
    refine Set.union_subset ?_ (persistTileGuardAddrs_subset_input r sm)
    rintro q ⟨c, hc, rfl⟩
    have hreg := hf2r hc
    dsimp only
    rw [persistProd_viewAddr r sm c.1 c.2 (Or.inl hreg)]
    exact hreg
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).writes σ =
      {q | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)} := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.2.2.1, hf2w]
    ext q
    simp only [Set.mem_image, Set.mem_setOf_eq]
    constructor
    · rintro ⟨c, ⟨j, rfl⟩, rfl⟩
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]
      exact ⟨j, by simp [gemmCell, PersistConfig.N]⟩
    · rintro ⟨j, rfl⟩
      refine ⟨("grouped_gemm_out_ptr", (gather r sm).val * cfg.N + (cfg.P + j.val)), ⟨j, rfl⟩, ?_⟩
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]
      simp [gemmCell, PersistConfig.N]
  have hview' : σ'.view (persistProd r sm) = s2 :=
    DistState.view_setView (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl σ s2
      (by rw [h2p, hview]; rfl) (by rw [h2u, hview]; rfl) (by rw [h2n, hview]; rfl)
  refine ⟨σ', hrun, hreads, hwrites, hview' ▸ h2g, ?_, ?_,
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩
  · intro j
    have haddr : ViewName.address (persistProd r sm) "grouped_gemm_out_ptr"
        ((gather r sm).val * cfg.N + (cfg.P + j.val)) =
        gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val) := by
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]; simp [gemmCell, PersistConfig.N]
    rw [← haddr, persistProd_setView_cell_addr, h2out j]
    have hmemEq : ((persistProdEntered r sm 0 σ).view (persistProd r sm)).mem = (σ.view (persistProd r sm)).mem := by
      rw [hview]; rfl
    have hsc := pScaledExact_eq_expected cfg gather expertOf init σ hIn r sm (pCh1 htc) j
    have hsc' : scaledExactPersistGemmVal ((persistProdEntered r sm 0 σ).view (persistProd r sm)) cfg
        (gather r sm).val (expertOf r sm) (cfg.P + j.val) =
        scaledExactPersistGemmVal (σ.view (persistProd r sm)) cfg (gather r sm).val (expertOf r sm) (cfg.P + j.val) := by
      unfold scaledExactPersistGemmVal exactPersistGemmSum
      simp only [pBf16MemVal, pFp32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hmemEq]
    rw [hsc']
    simpa [pCh1] using congrArg (fun v => MemCell.of .bf16 (some v)) hsc
  · intro q hne
    exact hfs.frame σ σ' hrun q (by rw [hwrites]; rintro ⟨j, rfl⟩; exact hne j rfl)

private theorem persistProd_seg_run_iter0Last (cfg : PersistConfig) (relOnly : Bool) (r sm : Fin 2)
    (σ : DistState) (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterLast).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterLast).reads σ = ∅ ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterLast).writes σ = ∅ ∧
      PersistLoopGuard cfg 0 (σ'.view (persistProd r sm)) ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := persistProd_seg_iter0Last_eq cfg relOnly r sm σ hg
  have hview := (persistProdEntered_props r sm 1 σ).2.2.1
  have hg1 : PersistLoopGuard cfg 0 ((persistProdEntered r sm 1 σ).view (persistProd r sm)) := by
    rw [hview]
    exact ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, h1p, h1u, h1n, h1g, _, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 1 _ hg1 (by rw [hview]; exact BlockState.setReg_same ..)
  obtain ⟨s2, hs2, _, h2p, h2u, h2n, h2g, _, _, _⟩ := persistBeforeBarrier_step_and_foot cfg 0 s1 h1g
  have hstep : stepStmts (persistAfterLastCode cfg) ((persistProdEntered r sm 1 σ).view (persistProd r sm)) = some s2 := by
    unfold persistAfterLastCode; rw [stepStmts_append_some hs1, hs2]
  let σ' := σ.setView (persistProd r sm) s2
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter0AfterLast
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterLast).run σ = some σ' := by
    simp only [persistProdProgramMode, PersistPcGuard, if_pos hg, hred.1, hstep, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterLast).reads σ = ∅ := by
    simp [persistProdProgramMode, PersistPcGuard, if_pos hg, hred.2.1, persistGuardAddrsOf]
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterLast).writes σ = ∅ := by
    simp [persistProdProgramMode, PersistPcGuard, if_pos hg, hred.2.2.1]
  have hview' : σ'.view (persistProd r sm) = s2 :=
    DistState.view_setView (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl σ s2
      (by rw [h2p, h1p, hview]; rfl) (by rw [h2u, h1u, hview]; rfl) (by rw [h2n, h1n, hview]; rfl)
  exact ⟨σ', hrun, hreads, hwrites, hview' ▸ h2g,
    fun q => hfs.frame σ σ' hrun q (by rw [hwrites]; exact Set.notMem_empty q),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩

private theorem persistProd_seg_run_iter0Reset_one (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).reads σ = ∅ ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).writes σ = {cntCell r.val 0} ∧
      σ'.cell (cntCell r.val 0) = .of .int 0 ∧
      (∀ q, q ≠ cntCell r.val 0 → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hpcg : PersistPcGuard cfg sm .iter0Reset (σ.view (persistProd r sm)) :=
    ⟨hg, fun h => by simp [htc] at h⟩
  have hred := persistProd_seg_iter0Reset_one_eq cfg htc relOnly r sm σ hg
  have hstep := persistReset_step cfg 0 (σ.view (persistProd r sm)) hg
  let σ' := σ.setView (persistProd r sm) ((σ.view (persistProd r sm)).writeMemTyped .int "gemm_counter" 0 (0 : Int))
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter0Reset
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hstep, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).reads σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf, htc]
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).writes σ = {cntCell r.val 0} := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.2.1]
  refine ⟨σ', hrun, hreads, hwrites, ?_,
    fun q hne => hfs.frame σ σ' hrun q (by rw [hwrites]; exact hne),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩
  have haddr : ViewName.address (persistProd r sm) "gemm_counter" 0 = cntCell r.val 0 :=
    persistProd_viewAddr r sm "gemm_counter" 0 (Or.inr (Or.inr rfl))
  rw [← haddr, persistProd_setView_cell_addr]
  simp [BlockState.writeMemTyped, BlockState.writeMemAs]

private theorem persistProd_seg_run_iter0Reset_two (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q)
    (r sm : Fin 2) (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).reads σ ⊆ {q | IsPersistInputAddr q} ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).writes σ =
        {cntCell r.val 0} ∪
        {q | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)} ∧
      PersistLoopGuard cfg 1 (σ'.view (persistProd r sm)) ∧
      σ'.cell (cntCell r.val 0) = .of .int 0 ∧
      (∀ j : Fin cfg.P,
        σ'.cell (gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init r (gather r sm)
            (colOf cfg.P cfg.twoChunks (pCh1 htc) j)))) ∧
      (∀ q, q ≠ cntCell r.val 0 →
        (∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)) →
        σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have ht := persistProd_tileReady_of_init hv hIn r sm
  have hpcg : PersistPcGuard cfg sm .iter0Reset (σ.view (persistProd r sm)) := ⟨hg, fun _ => ht⟩
  have hred := persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm σ hg ht
  have hsr := persistProd_startReady_of_init hv hIn r sm
  obtain ⟨s2, hs2, h2p, h2u, h2n, h2g, _, _, h2cnt, h2out, _, hf2r, hf2w⟩ :=
    persistIter0ResetTwo_step_and_foot cfg htc sm (σ.view (persistProd r sm)) hg
      (gather r sm) hsr.2.2.1 (expertOf r sm) hsr.2.2.2
  let σ' := σ.setView (persistProd r sm) s2
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter0Reset
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hs2, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).reads σ ⊆
      {q | IsPersistInputAddr q} := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf, htc, ↓reduceIte]
    refine Set.union_subset ?_ (persistTileGuardAddrs_subset_input r sm)
    rintro q ⟨c, hc, rfl⟩
    have hreg := hf2r hc
    dsimp only
    rw [persistProd_viewAddr r sm c.1 c.2 (Or.inl hreg)]
    exact hreg
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).writes σ =
      {cntCell r.val 0} ∪
      {q | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val)} := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.2.2.1, hf2w]
    ext q
    simp only [Set.mem_image, Set.mem_union, Set.mem_singleton_iff, Set.mem_setOf_eq]
    constructor
    · rintro ⟨c, rfl | ⟨j, rfl⟩, rfl⟩
      · left; exact persistProd_viewAddr r sm "gemm_counter" 0 (Or.inr (Or.inr rfl))
      · right; rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]
        exact ⟨j, by simp [gemmCell, PersistConfig.N]⟩
    · rintro (rfl | ⟨j, rfl⟩)
      · exact ⟨("gemm_counter", 0), Or.inl rfl, persistProd_viewAddr r sm "gemm_counter" 0 (Or.inr (Or.inr rfl))⟩
      · refine ⟨("grouped_gemm_out_ptr", (gather r sm).val * cfg.N + (cfg.P + j.val)), Or.inr ⟨j, rfl⟩, ?_⟩
        rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]
        simp [gemmCell, PersistConfig.N]
  have hview' : σ'.view (persistProd r sm) = s2 :=
    DistState.view_setView (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl σ s2 h2p h2u h2n
  refine ⟨σ', hrun, hreads, hwrites, hview' ▸ h2g, ?_, ?_, ?_,
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩
  · have haddr : ViewName.address (persistProd r sm) "gemm_counter" 0 = cntCell r.val 0 :=
      persistProd_viewAddr r sm "gemm_counter" 0 (Or.inr (Or.inr rfl))
    rw [← haddr, persistProd_setView_cell_addr, h2cnt]
  · intro j
    have haddr : ViewName.address (persistProd r sm) "grouped_gemm_out_ptr"
        ((gather r sm).val * cfg.N + (cfg.P + j.val)) =
        gemmCell cfg.P cfg.twoChunks r.val (gather r sm).val (cfg.P + j.val) := by
      rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))]; simp [gemmCell, PersistConfig.N]
    rw [← haddr, persistProd_setView_cell_addr, h2out j]
    have hsc := pScaledExact_eq_expected cfg gather expertOf init σ hIn r sm (pCh1 htc) j
    simpa [pCh1] using congrArg (fun v => MemCell.of .bf16 (some v)) hsc
  · intro q hnc hng
    exact hfs.frame σ σ' hrun q (by
      rw [hwrites]; rintro (rfl | ⟨j, rfl⟩)
      · exact hnc rfl
      · exact hng j rfl)

private theorem persistProd_seg_run_iter1First (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 1 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterFirst).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterFirst).reads σ = ∅ ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterFirst).writes σ = ∅ ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hpcg : PersistPcGuard cfg sm .iter1AfterFirst (σ.view (persistProd r sm)) := ⟨htc, hg⟩
  have hred := persistProd_seg_iter1First_eq cfg htc relOnly r sm σ hg
  have hview := (persistProdEntered_props r sm 0 σ).2.2.1
  have hg0 : PersistLoopGuard cfg 1 ((persistProdEntered r sm 0 σ).view (persistProd r sm)) := by
    rw [hview]
    exact ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, _, _, _⟩ :=
    persistAfterCounter_step_and_foot cfg 1 0 _ hg0 (by rw [hview]; exact BlockState.setReg_same ..)
  let σ' := σ.setView (persistProd r sm) s1
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter1AfterFirst
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterFirst).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hs1, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterFirst).reads σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf]
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterFirst).writes σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.2.1]
  exact ⟨σ', hrun, hreads, hwrites,
    fun q => hfs.frame σ σ' hrun q (by rw [hwrites]; exact Set.notMem_empty q),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩

private theorem persistProd_seg_run_iter1Last (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 1 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterLast).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterLast).reads σ = ∅ ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterLast).writes σ = ∅ ∧
      PersistLoopGuard cfg 1 (σ'.view (persistProd r sm)) ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hpcg : PersistPcGuard cfg sm .iter1AfterLast (σ.view (persistProd r sm)) := ⟨htc, hg⟩
  have hred := persistProd_seg_iter1Last_eq cfg htc relOnly r sm σ hg
  have hview := (persistProdEntered_props r sm 1 σ).2.2.1
  have hg1 : PersistLoopGuard cfg 1 ((persistProdEntered r sm 1 σ).view (persistProd r sm)) := by
    rw [hview]
    exact ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, h1p, h1u, h1n, h1g, _, _⟩ :=
    persistAfterCounter_step_and_foot cfg 1 1 _ hg1 (by rw [hview]; exact BlockState.setReg_same ..)
  obtain ⟨s2, hs2, _, h2p, h2u, h2n, h2g, _, _, _⟩ := persistBeforeBarrier_step_and_foot cfg 1 s1 h1g
  have hstep : stepStmts (persistAfterLastCode cfg) ((persistProdEntered r sm 1 σ).view (persistProd r sm)) = some s2 := by
    unfold persistAfterLastCode; rw [stepStmts_append_some hs1, hs2]
  let σ' := σ.setView (persistProd r sm) s2
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter1AfterLast
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterLast).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hstep, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterLast).reads σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf]
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter1AfterLast).writes σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.2.1]
  have hview' : σ'.view (persistProd r sm) = s2 :=
    DistState.view_setView (a := persistProd r sm) (c := ⟨r.val, [sm.val]⟩) rfl σ s2
      (by rw [h2p, h1p, hview]; rfl) (by rw [h2u, h1u, hview]; rfl) (by rw [h2n, h1n, hview]; rfl)
  exact ⟨σ', hrun, hreads, hwrites, hview' ▸ h2g,
    fun q => hfs.frame σ σ' hrun q (by rw [hwrites]; exact Set.notMem_empty q),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩

private theorem persistProd_seg_run_iter1Reset (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (relOnly : Bool) (r sm : Fin 2) (σ : DistState)
    (hg : PersistLoopGuard cfg 1 (σ.view (persistProd r sm))) :
    ∃ σ',
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1Reset).run σ = some σ' ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1Reset).reads σ = ∅ ∧
      ((persistProdProgramMode cfg relOnly r sm).segment .iter1Reset).writes σ = {cntCell r.val 1} ∧
      σ'.cell (cntCell r.val 1) = .of .int 0 ∧
      (∀ q, q ≠ cntCell r.val 1 → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ persistProd r sm → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hpcg : PersistPcGuard cfg sm .iter1Reset (σ.view (persistProd r sm)) := ⟨htc, hg⟩
  have hred := persistProd_seg_iter1Reset_eq cfg htc relOnly r sm σ hg
  have hstep := persistReset_step cfg 1 (σ.view (persistProd r sm)) hg
  let σ' := σ.setView (persistProd r sm) ((σ.view (persistProd r sm)).writeMemTyped .int "gemm_counter" 1 (0 : Int))
  have hfs := persistProdProgramMode_footprintSound cfg relOnly r sm .iter1Reset
  have hrun : ((persistProdProgramMode cfg relOnly r sm).segment .iter1Reset).run σ = some σ' := by
    simp only [persistProdProgramMode, if_pos hpcg, hred.1, hstep, Option.map_some]; rfl
  have hreads : ((persistProdProgramMode cfg relOnly r sm).segment .iter1Reset).reads σ = ∅ := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.1, persistGuardAddrsOf]
  have hwrites : ((persistProdProgramMode cfg relOnly r sm).segment .iter1Reset).writes σ = {cntCell r.val 1} := by
    simp [persistProdProgramMode, if_pos hpcg, hred.2.2.1]
  refine ⟨σ', hrun, hreads, hwrites, ?_,
    fun q hne => hfs.frame σ σ' hrun q (by rw [hwrites]; exact hne),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, persistProd_setView_numRanks ..⟩
  have haddr : ViewName.address (persistProd r sm) "gemm_counter" 1 = cntCell r.val 1 :=
    persistProd_viewAddr r sm "gemm_counter" 1 (Or.inr (Or.inr rfl))
  rw [← haddr, persistProd_setView_cell_addr]
  simp [BlockState.writeMemTyped, BlockState.writeMemAs]

/-! #### Stuttering Lockstep Simulation Invariant `SimRel` -/

private def pCounterCont (ch : Nat) : List (Option MemCell) → PersistentPC twoChunks :=
  if ch = 0 then
    fun vs => .inl (match vs with | [some (.of .nat 1)] => .iter0AfterLast | _ => .iter0AfterFirst)
  else
    fun vs => .inl (match vs with | [some (.of .nat 1)] => .iter1AfterLast | _ => .iter1AfterFirst)

private def pBarrierCont (ch : Nat) : List (Option MemCell) → PersistentPC twoChunks :=
  if ch = 0 then fun _ => .inl .iter0Reset else fun _ => .inl .iter1Reset

private def uCounterCont {twoChunks : Bool} : List (Option MemCell) → UnifiedScaledPC twoChunks :=
  fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)

private def uBarrierCont {twoChunks : Bool} : List (Option MemCell) → UnifiedScaledPC twoChunks :=
  fun _ => .inl .reset

private def liftConsCurP {twoChunks : Bool} :
    Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) → Option (VeriTile.Dist.Cursor (PersistentPC twoChunks))
  | none => none
  | some (.ready pc) => some (.ready (.inr pc))
  | some (.waiting h t k) => some (.waiting h t (fun vs => .inr (k vs)))

private def liftConsCurU {twoChunks : Bool} :
    Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) → Option (VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks))
  | none => none
  | some (.ready pc) => some (.ready (.inr pc))
  | some (.waiting h t k) => some (.waiting h t (fun vs => .inr (k vs)))

/-- Phase of persistent SM `(r, sm)` matched against chunk-0 producer `p0` and (when `twoChunks = Bool.true`)
chunk-1 producer `p1` in `unifiedScaledLaunch`. -/
private inductive SMPhase where
  | s0Start
  | s0WaitCnt
  | s0AfterFirst
  | s0AfterLast
  | s0WaitBar
  | s0Reset
  | s1WaitCnt
  | s1AfterFirst
  | s1AfterLast
  | s1WaitBar
  | s1Reset
  | done
deriving DecidableEq

private def smPhaseMatch (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (r sm : Fin 2)
    (sP : Config (PersistentPC cfg.twoChunks)) (u : Config (UnifiedScaledPC cfg.twoChunks))
    (ph : SMPhase) : Prop :=
  let aP := persistProd r sm
  let k := gather r sm
  let p0 := prod cfg.P r (pCh0 cfg.twoChunks) k
  let p1Fresh (htc : cfg.twoChunks = Bool.true) : Prop :=
    let p1 := prod cfg.P r (pCh1 htc) k
    u.pc p1 = some (.ready (.inl .counter)) ∧
    DistState.SameLocal p1 u.mem (simInitU cfg gather expertOf init)
  match ph with
  | .s0Start =>
    sP.pc aP = some (.ready (.inl .start)) ∧
    u.pc p0 = some (.ready (.inl .counter)) ∧
    DistState.SameLocal p0 u.mem (simInitU cfg gather expertOf init) ∧
    (∀ htc : cfg.twoChunks = Bool.true, p1Fresh htc)
  | .s0WaitCnt =>
    sP.pc aP = some (.waiting ((gProdCounter r 0).head.emission aP) [] (pCounterCont 0)) ∧
    u.pc p0 = some (.waiting ((gProdCounter r 0).head.emission p0) [] uCounterCont) ∧
    PersistLoopGuard cfg 0 (sP.mem.view aP) ∧
    ProdGuard 0 (u.mem.view p0) ∧
    (∀ htc : cfg.twoChunks = Bool.true, p1Fresh htc)
  | .s0AfterFirst =>
    sP.pc aP = some (.ready (.inl .iter0AfterFirst)) ∧
    u.pc p0 = some (.ready (.inl .afterFirst)) ∧
    PersistLoopGuard cfg 0 (sP.mem.view aP) ∧
    ProdGuard 0 (u.mem.view p0) ∧
    (∀ htc : cfg.twoChunks = Bool.true, p1Fresh htc)
  | .s0AfterLast =>
    sP.pc aP = some (.ready (.inl .iter0AfterLast)) ∧
    u.pc p0 = some (.ready (.inl .afterLast)) ∧
    PersistLoopGuard cfg 0 (sP.mem.view aP) ∧
    ProdGuard 0 (u.mem.view p0) ∧
    (∀ htc : cfg.twoChunks = Bool.true, p1Fresh htc)
  | .s0WaitBar =>
    sP.pc aP = some (.waiting ((gProdBarrier r 0).head.emission aP) [] (pBarrierCont 0)) ∧
    u.pc p0 = some (.waiting ((gProdBarrier r 0).head.emission p0) [] uBarrierCont) ∧
    PersistLoopGuard cfg 0 (sP.mem.view aP) ∧
    ProdGuard 0 (u.mem.view p0) ∧
    (∀ htc : cfg.twoChunks = Bool.true, p1Fresh htc)
  | .s0Reset =>
    sP.pc aP = some (.ready (.inl .iter0Reset)) ∧
    u.pc p0 = some (.ready (.inl .reset)) ∧
    PersistLoopGuard cfg 0 (sP.mem.view aP) ∧
    ProdGuard 0 (u.mem.view p0) ∧
    (∀ htc : cfg.twoChunks = Bool.true, p1Fresh htc)
  | .s1WaitCnt =>
    ∃ htc : cfg.twoChunks = Bool.true,
      let p1 := prod cfg.P r (pCh1 htc) k
      sP.pc aP = some (.waiting ((gProdCounter r 1).head.emission aP) [] (pCounterCont 1)) ∧
      u.pc p0 = none ∧
      u.pc p1 = some (.waiting ((gProdCounter r 1).head.emission p1) [] uCounterCont) ∧
      PersistLoopGuard cfg 1 (sP.mem.view aP) ∧
      ProdGuard 1 (u.mem.view p1)
  | .s1AfterFirst =>
    ∃ htc : cfg.twoChunks = Bool.true,
      let p1 := prod cfg.P r (pCh1 htc) k
      sP.pc aP = some (.ready (.inl .iter1AfterFirst)) ∧
      u.pc p0 = none ∧
      u.pc p1 = some (.ready (.inl .afterFirst)) ∧
      PersistLoopGuard cfg 1 (sP.mem.view aP) ∧
      ProdGuard 1 (u.mem.view p1)
  | .s1AfterLast =>
    ∃ htc : cfg.twoChunks = Bool.true,
      let p1 := prod cfg.P r (pCh1 htc) k
      sP.pc aP = some (.ready (.inl .iter1AfterLast)) ∧
      u.pc p0 = none ∧
      u.pc p1 = some (.ready (.inl .afterLast)) ∧
      PersistLoopGuard cfg 1 (sP.mem.view aP) ∧
      ProdGuard 1 (u.mem.view p1)
  | .s1WaitBar =>
    ∃ htc : cfg.twoChunks = Bool.true,
      let p1 := prod cfg.P r (pCh1 htc) k
      sP.pc aP = some (.waiting ((gProdBarrier r 1).head.emission aP) [] (pBarrierCont 1)) ∧
      u.pc p0 = none ∧
      u.pc p1 = some (.waiting ((gProdBarrier r 1).head.emission p1) [] uBarrierCont) ∧
      PersistLoopGuard cfg 1 (sP.mem.view aP) ∧
      ProdGuard 1 (u.mem.view p1)
  | .s1Reset =>
    ∃ htc : cfg.twoChunks = Bool.true,
      let p1 := prod cfg.P r (pCh1 htc) k
      sP.pc aP = some (.ready (.inl .iter1Reset)) ∧
      u.pc p0 = none ∧
      u.pc p1 = some (.ready (.inl .reset)) ∧
      PersistLoopGuard cfg 1 (sP.mem.view aP) ∧
      ProdGuard 1 (u.mem.view p1)
  | .done =>
    sP.pc aP = none ∧
    u.pc p0 = none ∧
    (∀ htc : cfg.twoChunks = Bool.true, u.pc (prod cfg.P r (pCh1 htc) k) = none)

private theorem smPhaseMatch_other_update {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState} {r sm : Fin 2}
    {sP sP' : Config (PersistentPC cfg.twoChunks)} {u u' : Config (UnifiedScaledPC cfg.twoChunks)}
    {ph : SMPhase}
    (hm : smPhaseMatch cfg gather expertOf init r sm sP u ph)
    (hpcP : sP'.pc (persistProd r sm) = sP.pc (persistProd r sm))
    (hpcU0 : u'.pc (prod cfg.P r (pCh0 cfg.twoChunks) (gather r sm)) =
      u.pc (prod cfg.P r (pCh0 cfg.twoChunks) (gather r sm)))
    (hpcU1 : ∀ htc : cfg.twoChunks = Bool.true,
      u'.pc (prod cfg.P r (pCh1 htc) (gather r sm)) = u.pc (prod cfg.P r (pCh1 htc) (gather r sm)))
    (hlocP : DistState.SameLocal (persistProd r sm) sP.mem sP'.mem)
    (hlocU0 : DistState.SameLocal (prod cfg.P r (pCh0 cfg.twoChunks) (gather r sm)) u.mem u'.mem)
    (hlocU1 : ∀ htc : cfg.twoChunks = Bool.true,
      DistState.SameLocal (prod cfg.P r (pCh1 htc) (gather r sm)) u.mem u'.mem) :
    smPhaseMatch cfg gather expertOf init r sm sP' u' ph := by
  have hpg_loc : ∀ {a ch σ τ}, DistState.SameLocal a σ τ → ProdGuard ch (σ.view a) → ProdGuard ch (τ.view a) := by
    intro a ch σ τ hl hpg
    have hr : (σ.view a).regs = (τ.view a).regs := by simpa using congrArg BlockState.regs hl
    rcases hpg with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    exact ⟨⟨hr ▸ h1a, fun d sh h => hr ▸ h1b d sh h⟩,
           ⟨hr ▸ h2a, fun d sh h => hr ▸ h2b d sh h⟩,
           ⟨hr ▸ h3a, fun d sh h => hr ▸ h3b d sh h⟩⟩
  cases ph with
  | s0Start =>
    refine ⟨hpcP.trans hm.1, hpcU0.trans hm.2.1,
      sameLocal_trans' (sameLocal_symm' hlocU0) hm.2.2.1,
      fun htc => ⟨(hpcU1 htc).trans (hm.2.2.2 htc).1,
        sameLocal_trans' (sameLocal_symm' (hlocU1 htc)) (hm.2.2.2 htc).2⟩⟩
  | s0WaitCnt | s0AfterFirst | s0AfterLast | s0WaitBar | s0Reset =>
    exact ⟨hpcP.trans hm.1, hpcU0.trans hm.2.1,
      persistLoopGuard_of_sameLocal hlocP hm.2.2.1,
      hpg_loc hlocU0 hm.2.2.2.1,
      fun htc => ⟨(hpcU1 htc).trans (hm.2.2.2.2 htc).1,
        sameLocal_trans' (sameLocal_symm' (hlocU1 htc)) (hm.2.2.2.2 htc).2⟩⟩
  | s1WaitCnt | s1AfterFirst | s1AfterLast | s1WaitBar | s1Reset =>
    rcases hm with ⟨htc, h1, h2, h3, h4, h5⟩
    exact ⟨htc, hpcP.trans h1, hpcU0.trans h2, (hpcU1 htc).trans h3,
      persistLoopGuard_of_sameLocal hlocP h4, hpg_loc (hlocU1 htc) h5⟩
  | done =>
    exact ⟨hpcP.trans hm.1, hpcU0.trans hm.2.1, fun htc => (hpcU1 htc).trans (hm.2.2 htc)⟩

private theorem prodInitRegs_guards (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (σ : DistState)
    (hloc : DistState.SameLocal (prod cfg.P r ch k) σ (simInitU cfg gather expertOf init)) :
    ProdGuard ch.val (σ.view (prod cfg.P r ch k)) ∧
    (σ.view (prod cfg.P r ch k)).regs .nat [] "tile_base" =
      some (Tile.scalar (k.val * totalCols cfg.P cfg.twoChunks + ch.val * cfg.P)) ∧
    (σ.view (prod cfg.P r ch k)).regs .bf16 [cfg.P] "gemm_tile" =
      some (prodGemmTile cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init) r ch k) := by
  have hregs : (σ.view (prod cfg.P r ch k)).regs =
      prodInitRegs cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init) r ch k := by
    have hr := congrArg BlockState.regs hloc
    have hsim : ((simInitU cfg gather expertOf init).view (prod cfg.P r ch k)).regs =
        prodInitRegs cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init) r ch k := by
      have hge : cfg.P ≤ cfg.P + 2 * ch.val + k.val := by omega
      have hlt : cfg.P + 2 * ch.val + k.val - cfg.P < 2 * chunkCount cfg.twoChunks := by
        have := ch.isLt; have := k.isLt; omega
      have hch : (⟨(cfg.P + 2 * ch.val + k.val - cfg.P) / 2, by omega⟩ : Fin (chunkCount cfg.twoChunks)) = ch :=
        Fin.ext (show (cfg.P + 2 * ch.val + k.val - cfg.P) / 2 = ch.val by have := k.isLt; omega)
      have hk : (⟨(cfg.P + 2 * ch.val + k.val - cfg.P) % 2, Nat.mod_lt _ (by decide)⟩ : Fin 2) = k :=
        Fin.ext (show (cfg.P + 2 * ch.val + k.val - cfg.P) % 2 = k.val by have := k.isLt; omega)
      change ((simInitU cfg gather expertOf init).context (prod cfg.P r ch k)).regs = _
      simp only [simInitU, prod, r.isLt, hge, hlt, ↓reduceDIte, hch, hk]
    exact (show (σ.view (prod cfg.P r ch k)).regs = ((simInitU cfg gather expertOf init).view (prod cfg.P r ch k)).regs by
      simpa using hr).trans hsim
  have hhr : ∀ (b : BlockState), b.regs = (σ.view (prod cfg.P r ch k)).regs →
      ∀ nm dt sh v, HasReg b nm dt sh v → HasReg (σ.view (prod cfg.P r ch k)) nm dt sh v := by
    intro b hb nm dt sh v h; exact ⟨hb ▸ h.1, fun d s hn => hb ▸ h.2 d s hn⟩
  let b0 : BlockState :=
    BlockState.setReg
      (BlockState.setReg
        (BlockState.setReg
          (BlockState.setReg
            (BlockState.setReg (default : BlockState) "group_id" .int [] (Tile.scalar (ch.val : Int)))
            "num_block_m" .int [] (Tile.scalar (1 : Int)))
          "tiles_n_this_group" .int [] (Tile.scalar (2 : Int)))
        "tile_base" .nat [] (Tile.scalar (k.val * totalCols cfg.P cfg.twoChunks + ch.val * cfg.P)))
      "gemm_tile" .bf16 [cfg.P] (prodGemmTile cfg.P cfg.twoChunks (persistExpectedInputs cfg gather expertOf init) r ch k)
  have hb0 : b0.regs = (σ.view (prod cfg.P r ch k)).regs := hregs.symm
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
  · apply hhr b0 hb0
    exact hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
      (hasReg_setReg_ne (by decide) (hasReg_setReg_same ..))))
  · apply hhr b0 hb0
    exact hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
      (hasReg_setReg_same ..)))
  · apply hhr b0 hb0
    exact hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_same ..))
  · rw [hregs]; unfold prodInitRegs
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  · rw [hregs]; unfold prodInitRegs; exact BlockState.setReg_same ..

/-- Main stuttering simulation relation between `persistentUnifiedLaunch cfg w` and
`unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks true w`. -/
private structure SimRel (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) (init : DistState)
    (sP : Config (PersistentPC cfg.twoChunks)) (u : Config (UnifiedScaledPC cfg.twoChunks)) : Prop where
  runU : ∃ schedU, Run (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w)
    ((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initial (simInitU cfg gather expertOf init))
    schedU u
  cellEq : sP.mem.cell = u.mem.cell
  inputPres : ∀ q, IsPersistInputAddr q → sP.mem.cell q = init.cell q
  pendP : sP.pending = []
  pendU : u.pending = []
  noInitP : ∀ x ∈ sP.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  noInitU : ∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  domP : ∀ a, (sP.pc a).isSome → (∃ r sm : Fin 2, a = persistProd r sm) ∨ (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)
  domU : ∀ a, (u.pc a).isSome →
    (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = prod cfg.P r ch k) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)
  prodMatch : ∀ r sm : Fin 2, ∃ ph, smPhaseMatch cfg gather expertOf init r sm sP u ph
  consMatch : ∀ (r : Fin 2) (p : Fin cfg.P),
    (∃ curC, sP.pc (cta r p) = liftConsCurP curC ∧ u.pc (cta r p) = liftConsCurU curC) ∧
    DistState.SameLocal (cta r p) sP.mem u.mem
  histSim : ∃ idxMap, HistSimStutter cfg gather sP.history u.history idxMap

private theorem simRel_init (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    SimRel cfg gather expertOf w init
      ((persistentUnifiedLaunch cfg w).initial init)
      ((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initial (simInitU cfg gather expertOf init)) := by
  refine ⟨⟨[], Run.nil _⟩, rfl, fun _ _ => rfl, rfl, rfl, by simp [Launch.initial], by simp [Launch.initial],
    ?_, ?_, ?_, ?_, ⟨[], histSimStutter_nil cfg gather⟩⟩
  · intro a ha
    have hs : ((persistentUnifiedLaunch cfg w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases h : (persistentUnifiedLaunch cfg w).start a <;> simp [h] at ha ⊢
    exact (persistentLaunchMode_start_iff cfg Bool.false w a).mp hs
  · intro a ha
    have hs : ((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases h : (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).start a <;> simp [h] at ha ⊢
    exact (unifiedScaledLaunch_start_iff cfg.P cfg.hP cfg.twoChunks Bool.true w a).mp hs
  · intro r sm
    refine ⟨.s0Start, ?_, ?_, rfl, fun htc => ⟨?_, rfl⟩⟩
    · simp [Launch.initial, persistentUnifiedLaunch, persistentLaunchMode_start_prod]
    · simp [Launch.initial, unifiedScaledLaunch_start_prod]
    · simp [Launch.initial, unifiedScaledLaunch_start_prod]
  · intro r p
    refine ⟨⟨some (.ready .start), ?_, ?_⟩, ?_⟩
    · simp [Launch.initial, persistentUnifiedLaunch, persistentLaunchMode_start_cta, liftConsCurP]
    · simp [Launch.initial, unifiedScaledLaunch_start_cta, liftConsCurU]
    · unfold DistState.SameLocal
      apply BlockState.ext <;> intros <;> rfl

private theorem not_inFlight_of_pending_nil {h : History}
    (hclean : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  rintro ⟨t, hpos, _⟩
  have h0 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro hinit
    exact hclean x hx ae.1 t (by rwa [show ae = (ae.1, .initiate t) from Prod.ext rfl hinit] at hxe)
  unfold Transfer.pending at hpos; omega

private theorem counter_value_map_agent (init : Counter → Nat) (f : Agent → Agent) (tr : Trace) (c : Counter) :
    Counter.value init (tr.map (fun ae => (f ae.1, ae.2))) c = Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_map]

private theorem run_append_p {Q : Type} {l : Launch Q} {s m f : Config Q} {c1 c2 : Schedule}
    (r1 : Run l s c1 m) (r2 : Run l m c2 f) : Run l s (c1 ++ c2) f := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact Run.cons st (ih r2)

private theorem cntCell_not_input (r ch : Nat) : ¬ IsPersistInputAddr (cntCell r ch) := by
  rintro (h | h | h | h | h | h) <;> simp [cntCell] at h

private theorem gemmDoneCell_not_input (r ch : Nat) : ¬ IsPersistInputAddr (gemmDoneCell r ch) := by
  rintro (h | h | h | h | h | h) <;> simp [gemmDoneCell] at h

private theorem topkDoneCell_not_input (r ch : Nat) : ¬ IsPersistInputAddr (topkDoneCell r ch) := by
  rintro (h | h | h | h | h | h) <;> simp [topkDoneCell] at h

private theorem gemmCell_not_input (P : Nat) (tc : Bool) (r k col : Nat) :
    ¬ IsPersistInputAddr (gemmCell P tc r k col) := by
  rintro (h | h | h | h | h | h) <;> simp [gemmCell] at h

private theorem fireGroup_prod_transfer {cfg : PersistConfig} {w : CellWrites}
    {r sm : Fin 2} {ch : Fin (chunkCount cfg.twoChunks)} {k : Fin 2}
    {sP : Config (PersistentPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    {ev : Event} {dv : AccessValue} {finalP : Machine} {vs : List (Option MemCell)}
    (hcell : sP.mem.cell = u.mem.cell)
    (hpendP : sP.pending = []) (hpendU : u.pending = [])
    (haccU : ev.AccessibleBy RepairedSourceConsumer.isSymm (prod cfg.P r ch k))
    (hnoInfU : ∀ kk p mm, (kk, p, mm) ∈ ev.accesses → ¬ InFlight u.trace p)
    (hword : ∃ p, ¬ IsPersistInputAddr p ∧
      (ev = .access .update p (.atomic .gpu .acqRel) ∨
       ev = .access .update p (.atomic .sys .release)))
    (fgP : FireGroup (persistentUnifiedLaunch cfg w) (persistProd r sm) sP.toMachine
      [⟨persistProd r sm, ev, dv⟩] finalP vs) :
    ∃ finalU,
      FireGroup (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) (prod cfg.P r ch k)
        u.toMachine [⟨prod cfg.P r ch k, ev, dv⟩] finalU vs ∧
      finalP.mem.cell = finalU.mem.cell ∧
      (∀ a, DistState.SameLocal a sP.mem finalP.mem) ∧
      (∀ a, DistState.SameLocal a u.mem finalU.mem) ∧
      finalP.pending = [] ∧ finalU.pending = [] ∧
      finalP.history = sP.history ++ [.issued (persistProd r sm) ⟨persistProd r sm, ev, dv⟩] ∧
      finalU.history = u.history ++ [.issued (prod cfg.P r ch k) ⟨prod cfg.P r ch k, ev, dv⟩] ∧
      (∀ q, IsPersistInputAddr q → finalP.mem.cell q = sP.mem.cell q) := by
  obtain ⟨memP', pendP', v, hfP, rfl, rfl⟩ := fireGroup_singleton_p fgP
  obtain ⟨p0, hp0NotIn, hp0Eq⟩ := hword
  have hordU : ¬ PendingFence u.toMachine ⟨prod cfg.P r ch k, ev, dv⟩ := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpendU] at ho
  cases hfP with
  | update _ q m f =>
    have hqEq : q = p0 := by rcases hp0Eq with h | h <;> cases h <;> rfl
    subst hqEq
    have hcellQ : sP.mem.cell q = u.mem.cell q := congrFun hcell q
    have hfU : Fire (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u.toMachine
        ⟨prod cfg.P r ch k, .access .update q m, .update f⟩
        (w.put u.mem q (f (u.mem.cell q))) u.pending (some (u.mem.cell q)) :=
      .update (prod cfg.P r ch k) q m f
    refine ⟨⟨w.put u.mem q (f (u.mem.cell q)),
        u.history ++ [.issued (prod cfg.P r ch k) ⟨prod cfg.P r ch k, .access .update q m, .update f⟩], u.pending⟩,
      by rw [hcellQ]; exact .cons haccU hnoInfU hordU hfU (.nil _), ?_,
      fun a => w.local_frame sP.mem q _ a, fun a => w.local_frame u.mem q _ a,
      hpendP, hpendU, rfl, rfl, ?_⟩
    · funext q'; by_cases hq' : q' = q
      · subst hq'; simp [persistentUnifiedLaunch, persistentLaunchMode, unifiedScaledLaunch, w.read_same, hcellQ]
      · simp [persistentUnifiedLaunch, persistentLaunchMode, unifiedScaledLaunch, w.read_other _ _ _ _ hq', hcell]
    · intro q' hq'
      have hne : q' ≠ q := fun heq => hp0NotIn (heq ▸ hq')
      exact w.read_other sP.mem q q' _ hne
  | _ =>
    rcases hp0Eq with h | h <;> cases h

private theorem fireGroup_cta_transfer {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {w : CellWrites} {r : Fin 2} {p : Fin cfg.P}
    {sP : Config (PersistentPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    {em : Emission} {finalP : Machine} {vs : List (Option MemCell)}
    (hcell : sP.mem.cell = u.mem.cell)
    (hpendP : sP.pending = []) (hpendU : u.pending = [])
    (htrEq : sP.trace = u.trace.map (fun ae => (backAgent cfg gather ae.1, ae.2)))
    (hnoInfU : ∀ kk q mm, (kk, q, mm) ∈ em.event.accesses → ¬ InFlight u.trace q)
    (hnoInit : ∀ tr, em.event ≠ .initiate tr)
    (hnotIn : ∀ kk q mm, (kk, q, mm) ∈ em.event.accesses → ¬ IsPersistInputAddr q)
    (fgP : FireGroup (persistentUnifiedLaunch cfg w) (cta r p) sP.toMachine [em] finalP vs) :
    ∃ finalU,
      FireGroup (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) (cta r p)
        u.toMachine [em] finalU vs ∧
      finalP.mem.cell = finalU.mem.cell ∧
      (∀ a, DistState.SameLocal a sP.mem finalP.mem) ∧
      (∀ a, DistState.SameLocal a u.mem finalU.mem) ∧
      finalP.pending = [] ∧ finalU.pending = [] ∧
      finalP.history = sP.history ++ [.issued (cta r p) em] ∧
      finalU.history = u.history ++ [.issued (cta r p) em] ∧
      (∀ q, IsPersistInputAddr q → finalP.mem.cell q = sP.mem.cell q) := by
  cases fgP with
  | cons hacc _ _ hfP hrest =>
    cases hrest
    have hordU : ¬ PendingFence u.toMachine em := by
      rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpendU] at ho
    have hinitEq : (persistentUnifiedLaunch cfg w).initialCount =
        (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount := by
      funext c; cases c <;> rfl
    have hcountEq : ∀ c, sP.toMachine.count? (persistentUnifiedLaunch cfg w).initialCount c =
        u.toMachine.count? (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount c := by
      intro c
      cases c with
      | word q => simp [Machine.count?, hcell]
      | phase _ _ | rendezvous _ | delivered _ =>
        simp only [Machine.count?, Option.some.injEq]
        rw [hinitEq, htrEq, counter_value_map_agent]
    cases hfP with
    | initiate => exact False.elim (hnoInit _ rfl)
    | load a q m =>
      have hqEq : sP.mem.cell q = u.mem.cell q := congrFun hcell q
      refine ⟨⟨u.mem, u.history ++ [.issued (cta r p) ⟨a, .access .load q m, .noValue⟩], u.pending⟩,
        by rw [hqEq]; exact .cons hacc hnoInfU hordU (.load a q m) (.nil _), hcell, fun _ => rfl, fun _ => rfl,
        hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | store a q m v =>
      refine ⟨⟨w.put u.mem q v, u.history ++ [.issued (cta r p) ⟨a, .access .store q m, .store v⟩], u.pending⟩,
        .cons hacc hnoInfU hordU (.store a q m v) (.nil _), ?_,
        fun b => w.local_frame sP.mem q v b, fun b => w.local_frame u.mem q v b,
        hpendP, hpendU, rfl, rfl, ?_⟩
      · funext q'; by_cases hq' : q' = q
        · subst hq'; simp [persistentUnifiedLaunch, persistentLaunchMode, w.read_same]
        · simp [persistentUnifiedLaunch, persistentLaunchMode, w.read_other _ _ _ _ hq', hcell]
      · intro q' hq'
        have hne : q' ≠ q := fun heq => hnotIn .store q m (by simp [Event.accesses]) (heq ▸ hq')
        exact w.read_other sP.mem q q' v hne
    | update a q m f =>
      have hqEq : sP.mem.cell q = u.mem.cell q := congrFun hcell q
      refine ⟨⟨w.put u.mem q (f (u.mem.cell q)), u.history ++ [.issued (cta r p) ⟨a, .access .update q m, .update f⟩], u.pending⟩,
        by rw [hqEq]; exact .cons hacc hnoInfU hordU (.update a q m f) (.nil _), ?_,
        fun b => w.local_frame sP.mem q _ b, fun b => w.local_frame u.mem q _ b,
        hpendP, hpendU, rfl, rfl, ?_⟩
      · funext q'; by_cases hq' : q' = q
        · subst hq'; simp [persistentUnifiedLaunch, persistentLaunchMode, w.read_same, hqEq]
        · simp [persistentUnifiedLaunch, persistentLaunchMode, w.read_other _ _ _ _ hq', hcell]
      · intro q' hq'
        have hne : q' ≠ q := fun heq => hnotIn .update q m (by simp [Event.accesses]) (heq ▸ hq')
        exact w.read_other sP.mem q q' _ hne
    | fence a m =>
      refine ⟨⟨u.mem, u.history ++ [.issued (cta r p) ⟨a, .fence m, .noValue⟩], u.pending⟩,
        .cons hacc hnoInfU hordU (.fence a m) (.nil _), hcell, fun _ => rfl, fun _ => rfl,
        hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | wait a c cmp n m old hread hen =>
      refine ⟨⟨u.mem, u.history ++ [.issued (cta r p) ⟨a, .wait c cmp n m, .noValue⟩], u.pending⟩,
        .cons hacc hnoInfU hordU (.wait a c cmp n m old ((hcountEq c).symm.trans hread) hen) (.nil _),
        hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | bump a b old hread =>
      rcases b with ⟨ctr, op, amt, md⟩
      have hreadU : op = .add → u.toMachine.count? (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount ctr = some old :=
        fun hop => (hcountEq ctr).symm.trans (hread hop)
      cases ctr with
      | word q =>
        refine ⟨⟨w.put u.mem q (.of .nat (op.apply old amt)), u.history ++ [.issued (cta r p) ⟨a, .bump ⟨.word q, op, amt, md⟩, .noValue⟩], u.pending⟩,
          .cons hacc hnoInfU hordU (.bump a ⟨.word q, op, amt, md⟩ old hreadU) (.nil _), ?_,
          fun b' => w.local_frame sP.mem q _ b', fun b' => w.local_frame u.mem q _ b', hpendP, hpendU, rfl, rfl, ?_⟩
        · funext q'; by_cases hq' : q' = q
          · subst hq'; change (w.put sP.mem q' _).cell q' = (w.put u.mem q' _).cell q'; rw [w.read_same, w.read_same]
          · change (w.put sP.mem q _).cell q' = (w.put u.mem q _).cell q'; rw [w.read_other _ _ _ _ hq', w.read_other _ _ _ _ hq', hcell]
        · intro q' hq'
          have hne : q' ≠ q := fun heq => hnotIn op.kind q md (by simp [Event.accesses, Bump.accesses]) (heq ▸ hq')
          exact w.read_other sP.mem q q' _ hne
      | phase c' i' =>
        refine ⟨⟨u.mem, u.history ++ [.issued (cta r p) ⟨a, .bump ⟨.phase c' i', op, amt, md⟩, .noValue⟩], u.pending⟩,
          .cons hacc hnoInfU hordU (.bump a ⟨.phase c' i', op, amt, md⟩ old hreadU) (.nil _),
          hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
      | rendezvous i' =>
        refine ⟨⟨u.mem, u.history ++ [.issued (cta r p) ⟨a, .bump ⟨.rendezvous i', op, amt, md⟩, .noValue⟩], u.pending⟩,
          .cons hacc hnoInfU hordU (.bump a ⟨.rendezvous i', op, amt, md⟩ old hreadU) (.nil _),
          hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
      | delivered a' =>
        refine ⟨⟨u.mem, u.history ++ [.issued (cta r p) ⟨a, .bump ⟨.delivered a', op, amt, md⟩, .noValue⟩], u.pending⟩,
          .cons hacc hnoInfU hordU (.bump a ⟨.delivered a', op, amt, md⟩ old hreadU) (.nil _),
          hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | discardAdd a q n m old hread =>
      refine ⟨⟨w.put u.mem q (.of .nat (old + n)), u.history ++ [.issued (cta r p) ⟨a, .bump ⟨.word q, .add, n, m⟩, .discardAddResult⟩], u.pending⟩,
        .cons hacc hnoInfU hordU (.discardAdd a q n m old ((hcountEq (.word q)).symm.trans hread)) (.nil _), ?_,
        fun b => w.local_frame sP.mem q _ b, fun b => w.local_frame u.mem q _ b,
        hpendP, hpendU, rfl, rfl, ?_⟩
      · funext q'; by_cases hq' : q' = q
        · subst hq'; simp [persistentUnifiedLaunch, persistentLaunchMode, w.read_same]
        · simp [persistentUnifiedLaunch, persistentLaunchMode, w.read_other _ _ _ _ hq', hcell]
      · intro q' hq'
        have hne : q' ≠ q := fun heq => hnotIn SignalOp.add.kind q m (by simp [Event.accesses, Bump.accesses]) (heq ▸ hq')
        exact w.read_other sP.mem q q' _ hne

private theorem fireGroup_cta_transfer_rev {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {w : CellWrites} {r : Fin 2} {p : Fin cfg.P}
    {sP : Config (PersistentPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    {em : Emission} {finalU : Machine} {vs : List (Option MemCell)}
    (hcell : sP.mem.cell = u.mem.cell)
    (hpendP : sP.pending = []) (hpendU : u.pending = [])
    (htrEq : sP.trace = u.trace.map (fun ae => (backAgent cfg gather ae.1, ae.2)))
    (hnoInfP : ∀ kk q mm, (kk, q, mm) ∈ em.event.accesses → ¬ InFlight sP.trace q)
    (hnoInit : ∀ tr, em.event ≠ .initiate tr)
    (hnotIn : ∀ kk q mm, (kk, q, mm) ∈ em.event.accesses → ¬ IsPersistInputAddr q)
    (fgU : FireGroup (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) (cta r p) u.toMachine [em] finalU vs) :
    ∃ finalP,
      FireGroup (persistentUnifiedLaunch cfg w) (cta r p) sP.toMachine [em] finalP vs ∧
      finalP.mem.cell = finalU.mem.cell ∧
      (∀ a, DistState.SameLocal a sP.mem finalP.mem) ∧
      (∀ a, DistState.SameLocal a u.mem finalU.mem) ∧
      finalP.pending = [] ∧ finalU.pending = [] ∧
      finalP.history = sP.history ++ [.issued (cta r p) em] ∧
      finalU.history = u.history ++ [.issued (cta r p) em] ∧
      (∀ q, IsPersistInputAddr q → finalP.mem.cell q = sP.mem.cell q) := by
  cases fgU with
  | cons hacc _ _ hfU hrest =>
    cases hrest
    have hordP : ¬ PendingFence sP.toMachine em := by
      rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpendP] at ho
    have hinitEq : (persistentUnifiedLaunch cfg w).initialCount =
        (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount := by
      funext c; cases c <;> rfl
    have hcountEq : ∀ c, sP.toMachine.count? (persistentUnifiedLaunch cfg w).initialCount c =
        u.toMachine.count? (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount c := by
      intro c
      cases c with
      | word q => simp [Machine.count?, hcell]
      | phase _ _ | rendezvous _ | delivered _ =>
        simp only [Machine.count?, Option.some.injEq]
        rw [hinitEq, htrEq, counter_value_map_agent]
    cases hfU with
    | initiate => exact False.elim (hnoInit _ rfl)
    | load a q m =>
      have hqEq : sP.mem.cell q = u.mem.cell q := congrFun hcell q
      refine ⟨⟨sP.mem, sP.history ++ [.issued (cta r p) ⟨a, .access .load q m, .noValue⟩], sP.pending⟩,
        by rw [← hqEq]; exact .cons hacc hnoInfP hordP (.load a q m) (.nil _), hcell, fun _ => rfl, fun _ => rfl,
        hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | store a q m v =>
      refine ⟨⟨w.put sP.mem q v, sP.history ++ [.issued (cta r p) ⟨a, .access .store q m, .store v⟩], sP.pending⟩,
        .cons hacc hnoInfP hordP (.store a q m v) (.nil _), ?_,
        fun b => w.local_frame sP.mem q v b, fun b => w.local_frame u.mem q v b,
        hpendP, hpendU, rfl, rfl, ?_⟩
      · funext q'; by_cases hq' : q' = q
        · subst hq'; simp [unifiedScaledLaunch, w.read_same]
        · simp [unifiedScaledLaunch, w.read_other _ _ _ _ hq', hcell]
      · intro q' hq'
        have hne : q' ≠ q := fun heq => hnotIn .store q m (by simp [Event.accesses]) (heq ▸ hq')
        exact w.read_other sP.mem q q' v hne
    | update a q m f =>
      have hqEq : sP.mem.cell q = u.mem.cell q := congrFun hcell q
      refine ⟨⟨w.put sP.mem q (f (sP.mem.cell q)), sP.history ++ [.issued (cta r p) ⟨a, .access .update q m, .update f⟩], sP.pending⟩,
        by rw [← hqEq]; exact .cons hacc hnoInfP hordP (.update a q m f) (.nil _), ?_,
        fun b => w.local_frame sP.mem q _ b, fun b => w.local_frame u.mem q _ b,
        hpendP, hpendU, rfl, rfl, ?_⟩
      · funext q'; by_cases hq' : q' = q
        · subst hq'; simp [unifiedScaledLaunch, w.read_same, hqEq]
        · simp [unifiedScaledLaunch, w.read_other _ _ _ _ hq', hcell]
      · intro q' hq'
        have hne : q' ≠ q := fun heq => hnotIn .update q m (by simp [Event.accesses]) (heq ▸ hq')
        exact w.read_other sP.mem q q' _ hne
    | fence a m =>
      refine ⟨⟨sP.mem, sP.history ++ [.issued (cta r p) ⟨a, .fence m, .noValue⟩], sP.pending⟩,
        .cons hacc hnoInfP hordP (.fence a m) (.nil _), hcell, fun _ => rfl, fun _ => rfl,
        hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | wait a c cmp n m old hread hen =>
      refine ⟨⟨sP.mem, sP.history ++ [.issued (cta r p) ⟨a, .wait c cmp n m, .noValue⟩], sP.pending⟩,
        .cons hacc hnoInfP hordP (.wait a c cmp n m old ((hcountEq c).trans hread) hen) (.nil _),
        hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | bump a b old hread =>
      rcases b with ⟨ctr, op, amt, md⟩
      have hreadP : op = .add → sP.toMachine.count? (persistentUnifiedLaunch cfg w).initialCount ctr = some old :=
        fun hop => (hcountEq ctr).trans (hread hop)
      cases ctr with
      | word q =>
        refine ⟨⟨w.put sP.mem q (.of .nat (op.apply old amt)), sP.history ++ [.issued (cta r p) ⟨a, .bump ⟨.word q, op, amt, md⟩, .noValue⟩], sP.pending⟩,
          .cons hacc hnoInfP hordP (.bump a ⟨.word q, op, amt, md⟩ old hreadP) (.nil _), ?_,
          fun b' => w.local_frame sP.mem q _ b', fun b' => w.local_frame u.mem q _ b', hpendP, hpendU, rfl, rfl, ?_⟩
        · funext q'; by_cases hq' : q' = q
          · subst hq'; change (w.put sP.mem q' _).cell q' = (w.put u.mem q' _).cell q'; rw [w.read_same, w.read_same]
          · change (w.put sP.mem q _).cell q' = (w.put u.mem q _).cell q'; rw [w.read_other _ _ _ _ hq', w.read_other _ _ _ _ hq', hcell]
        · intro q' hq'
          have hne : q' ≠ q := fun heq => hnotIn op.kind q md (by simp [Event.accesses, Bump.accesses]) (heq ▸ hq')
          exact w.read_other sP.mem q q' _ hne
      | phase c' i' =>
        refine ⟨⟨sP.mem, sP.history ++ [.issued (cta r p) ⟨a, .bump ⟨.phase c' i', op, amt, md⟩, .noValue⟩], sP.pending⟩,
          .cons hacc hnoInfP hordP (.bump a ⟨.phase c' i', op, amt, md⟩ old hreadP) (.nil _),
          hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
      | rendezvous i' =>
        refine ⟨⟨sP.mem, sP.history ++ [.issued (cta r p) ⟨a, .bump ⟨.rendezvous i', op, amt, md⟩, .noValue⟩], sP.pending⟩,
          .cons hacc hnoInfP hordP (.bump a ⟨.rendezvous i', op, amt, md⟩ old hreadP) (.nil _),
          hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
      | delivered a' =>
        refine ⟨⟨sP.mem, sP.history ++ [.issued (cta r p) ⟨a, .bump ⟨.delivered a', op, amt, md⟩, .noValue⟩], sP.pending⟩,
          .cons hacc hnoInfP hordP (.bump a ⟨.delivered a', op, amt, md⟩ old hreadP) (.nil _),
          hcell, fun _ => rfl, fun _ => rfl, hpendP, hpendU, rfl, rfl, fun _ _ => rfl⟩
    | discardAdd a q n m old hread =>
      refine ⟨⟨w.put sP.mem q (.of .nat (old + n)), sP.history ++ [.issued (cta r p) ⟨a, .bump ⟨.word q, .add, n, m⟩, .discardAddResult⟩], sP.pending⟩,
        .cons hacc hnoInfP hordP (.discardAdd a q n m old ((hcountEq (.word q)).trans hread)) (.nil _), ?_,
        fun b => w.local_frame sP.mem q _ b, fun b => w.local_frame u.mem q _ b,
        hpendP, hpendU, rfl, rfl, ?_⟩
      · funext q'; by_cases hq' : q' = q
        · subst hq'; simp [unifiedScaledLaunch, w.read_same]
        · simp [unifiedScaledLaunch, w.read_other _ _ _ _ hq', hcell]
      · intro q' hq'
        have hne : q' ≠ q := fun heq => hnotIn SignalOp.add.kind q m (by simp [Event.accesses, Bump.accesses]) (heq ▸ hq')
        exact w.read_other sP.mem q q' _ hne

private theorem cta_em_props {cfg : PersistConfig} {r : Fin 2} {p : Fin cfg.P}
    {cpc : ScaledPC cfg.twoChunks} {g : SiteGroup}
    (hfg : fixedGroup cfg.P cfg.twoChunks r p cpc = some g) :
    let e := g.head.emission (cta r p)
    e.actor = cta r p ∧
    (∀ tr, e.event ≠ .initiate tr) ∧
    (∀ k q m, (k, q, m) ∈ e.event.accesses → ¬ IsPersistInputAddr q) ∧
    (∀ k q s o, (k, q, .atomic s o) ∈ e.event.accesses → s ≠ .cta) ∧
    (∀ c s o, e.event.releaseOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ c s o, e.event.acquireOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ b, e.event.bump? = some b → b.counter.IsBarrier) ∧
    (∀ c cmp n s o, e.event = .wait c cmp n (.atomic s o) → s ≠ .cta) := by
  cases cpc with
  | start =>
    simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
    refine ⟨rfl, by simp [SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro k q m ha; simp [SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact gemmDoneCell_not_input r.val 0
    · intro k q s o ha; simp [SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
    · intro c s o hr; simp [SiteEvent.emission, Event.releaseOf?] at hr
    · intro c s o ha; simp [SiteEvent.emission, Event.acquireOf?] at ha; rcases ha with ⟨_, rfl, _⟩; decide
    · intro b hb; simp [SiteEvent.emission, Event.bump?] at hb
    · intro c cmp n s o hw; simp [SiteEvent.emission] at hw; rcases hw with ⟨_, _, _, rfl, _⟩; decide
  | inChunk ck st =>
    cases st with
    | localReduce | postArrive =>
      simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
      refine ⟨rfl, by simp [SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m ha; simp [SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at ha
      · intro k q s o ha; simp [SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at ha
      · intro c s o hr; simp [SiteEvent.emission, Event.releaseOf?] at hr; rcases hr with ⟨_, rfl, _⟩; decide
      · intro c s o ha; simp [SiteEvent.emission, Event.acquireOf?, MemOrder.acquires] at ha; rcases ha with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [SiteEvent.emission, Event.bump?] at hb; subst hb; trivial
      · intro c cmp n s o hw; simp [SiteEvent.emission] at hw
    | preWait | postWait =>
      simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
      refine ⟨rfl, by simp [SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m ha; simp [SiteEvent.emission, Event.accesses, RepairedSourceConsumer.gridBar] at ha
      · intro k q s o ha; simp [SiteEvent.emission, Event.accesses, RepairedSourceConsumer.gridBar] at ha
      · intro c s o hr; simp [SiteEvent.emission, Event.releaseOf?] at hr
      · intro c s o ha; simp [SiteEvent.emission, Event.acquireOf?] at ha; rcases ha with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [SiteEvent.emission, Event.bump?] at hb
      · intro c cmp n s o hw; simp [SiteEvent.emission] at hw; rcases hw with ⟨_, _, _, rfl, _⟩; decide
    | afterPre =>
      by_cases hp0 : p.val = 0
      · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
        refine ⟨rfl, by simp [SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro k q m ha; simp [SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact topkDoneCell_not_input r.val ck.val
        · intro k q s o ha; simp [SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
        · intro c s o hr; simp [SiteEvent.emission, Event.releaseOf?] at hr; rcases hr with ⟨_, _, rfl, _⟩; decide
        · intro c s o ha; simp [SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at ha
        · intro b hb; simp [SiteEvent.emission, Event.bump?] at hb
        · intro c cmp n s o hw; simp [SiteEvent.emission] at hw
      · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
        refine ⟨rfl, by simp [SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro k q m ha; simp [SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at ha
        · intro k q s o ha; simp [SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at ha
        · intro c s o hr; simp [SiteEvent.emission, Event.releaseOf?] at hr; rcases hr with ⟨_, rfl, _⟩; decide
        · intro c s o ha; simp [SiteEvent.emission, Event.acquireOf?, MemOrder.acquires] at ha; rcases ha with ⟨_, rfl, _⟩; decide
        · intro b hb; simp [SiteEvent.emission, Event.bump?] at hb; subst hb; trivial
        · intro c cmp n s o hw; simp [SiteEvent.emission] at hw
    | poll0 | poll1 =>
      simp [fixedGroup, gPollTopkS] at hfg; subst hfg
      refine ⟨rfl, by simp [SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m ha; simp [SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact topkDoneCell_not_input _ ck.val
      · intro k q s o ha; simp [SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
      · intro c s o hr; simp [SiteEvent.emission, Event.releaseOf?] at hr
      · intro c s o ha; simp [SiteEvent.emission, Event.acquireOf?] at ha; rcases ha with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [SiteEvent.emission, Event.bump?] at hb
      · intro c cmp n s o hw; simp [SiteEvent.emission] at hw; rcases hw with ⟨_, _, _, rfl, _⟩; decide
    | allreduce =>
      simp only [fixedGroup] at hfg; split at hfg <;> cases hfg
      refine ⟨rfl, by simp [SiteEvent.emission, gWaitGemmS], ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m ha; simp [SiteEvent.emission, gWaitGemmS, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact gemmDoneCell_not_input r.val 1
      · intro k q s o ha; simp [SiteEvent.emission, gWaitGemmS, Event.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
      · intro c s o hr; simp [SiteEvent.emission, gWaitGemmS, Event.releaseOf?] at hr
      · intro c s o ha; simp [SiteEvent.emission, gWaitGemmS, Event.acquireOf?] at ha; rcases ha with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [SiteEvent.emission, gWaitGemmS, Event.bump?] at hb
      · intro c cmp n s o hw; simp [SiteEvent.emission, gWaitGemmS] at hw; rcases hw with ⟨_, _, _, rfl, _⟩; decide

private theorem chunk_cases {tc : Bool} (ch : Fin (chunkCount tc)) :
    ch.val = 0 ∨ ch.val = 1 := by
  have h := ch.isLt
  cases tc <;> simp only [chunkCount, Bool.false_eq_true, ↓reduceIte] at h <;> omega

private theorem persistProd_start_reads_space (cfg : PersistConfig) (relOnly : Bool)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q) (r sm : Fin 2) :
    ∀ q ∈ ((persistProdProgramMode cfg relOnly r sm).segment .start).reads σ,
      q.space = .global r.val := by
  obtain ⟨hsr, hM, hG, hE⟩ := persistProd_startReady_of_init hv hIn r sm
  have hred := persistProd_seg_start_eq cfg relOnly r sm σ hsr
  obtain ⟨_, _, _, _, _, _, _, _, _, _, hf2r, _⟩ :=
    persistStart_step_and_foot cfg sm (σ.view (persistProd r sm)) rfl hM (gather r sm) hG (expertOf r sm) hE
  intro q hq
  simp only [persistProdProgramMode, PersistPcGuard, if_pos hsr, hred.2.1,
    persistGuardAddrsOf, persistStartGuardAddrs, Set.mem_union, Set.mem_image,
    Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with ⟨c, hc, rfl⟩ | rfl | rfl | rfl
  · rw [persistProd_viewAddr r sm c.1 c.2 (Or.inl (hf2r hc))]
  · rfl
  · rfl
  · rfl

private theorem persistProd_iter0First_two_reads_space (cfg : PersistConfig)
    (htc : cfg.twoChunks = Bool.true) (relOnly : Bool)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q) (r sm : Fin 2)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∀ q ∈ ((persistProdProgramMode cfg relOnly r sm).segment .iter0AfterFirst).reads σ,
      q.space = .global r.val := by
  have ht := persistProd_tileReady_of_init hv hIn r sm
  have hpcg : PersistPcGuard cfg sm .iter0AfterFirst (σ.view (persistProd r sm)) := ⟨hg, fun _ => ht⟩
  have hred := persistProd_seg_iter0First_two_eq cfg htc relOnly r sm σ hg ht
  have hview := (persistProdEntered_props r sm 0 σ).2.2.1
  have hg0 : PersistLoopGuard cfg 0 ((persistProdEntered r sm 0 σ).view (persistProd r sm)) := by
    rw [hview]
    exact ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
           hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨_, _, hG, hE⟩ := persistProd_startReady_of_init hv hIn r sm
  obtain ⟨_, _, _, _, _, _, _, _, _, _, hfr, _⟩ :=
    persistIter0FirstTwo_step_and_foot cfg htc sm _ hg0 (by rw [hview]; exact BlockState.setReg_same ..)
      (gather r sm) (by rw [hview]; exact hG) (expertOf r sm) (by rw [hview]; exact hE)
  intro q hq
  simp only [persistProdProgramMode, if_pos hpcg, hred.2.1,
    persistGuardAddrsOf, htc, ↓reduceIte, persistTileGuardAddrs, Set.mem_union, Set.mem_image,
    Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with ⟨c, hc, rfl⟩ | rfl | rfl
  · rw [persistProd_viewAddr r sm c.1 c.2 (Or.inl (hfr hc))]
  · rfl
  · rfl

private theorem persistProd_iter0Reset_two_reads_space (cfg : PersistConfig)
    (htc : cfg.twoChunks = Bool.true) (relOnly : Bool)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    (hIn : ∀ q, IsPersistInputAddr q → σ.cell q = init.cell q) (r sm : Fin 2)
    (hg : PersistLoopGuard cfg 0 (σ.view (persistProd r sm))) :
    ∀ q ∈ ((persistProdProgramMode cfg relOnly r sm).segment .iter0Reset).reads σ,
      q.space = .global r.val := by
  have ht := persistProd_tileReady_of_init hv hIn r sm
  have hpcg : PersistPcGuard cfg sm .iter0Reset (σ.view (persistProd r sm)) := ⟨hg, fun _ => ht⟩
  have hred := persistProd_seg_iter0Reset_two_eq cfg htc relOnly r sm σ hg ht
  obtain ⟨_, _, hG, hE⟩ := persistProd_startReady_of_init hv hIn r sm
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hfr, _⟩ :=
    persistIter0ResetTwo_step_and_foot cfg htc sm (σ.view (persistProd r sm)) hg (gather r sm) hG (expertOf r sm) hE
  intro q hq
  simp only [persistProdProgramMode, if_pos hpcg, hred.2.1,
    persistGuardAddrsOf, htc, ↓reduceIte, persistTileGuardAddrs, Set.mem_union, Set.mem_image,
    Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with ⟨c, hc, rfl⟩ | rfl | rfl
  · rw [persistProd_viewAddr r sm c.1 c.2 (Or.inl (hfr hc))]
  · rfl
  · rfl

private def pConsCursorStage {twoChunks : Bool} : Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) → Nat
  | none => finalStage twoChunks
  | some (.ready .start) => 0
  | some (.ready (.inChunk ch st)) => 16 * ch.val + match st with
      | .localReduce => 2 | .preWait => 4 | .afterPre => 6
      | .poll0 => 8 | .poll1 => 10 | .postArrive => 12 | .postWait => 14 | .allreduce => 16
  | some (.waiting _ _ k) => match k [] with
      | .start => 0
      | .inChunk ch st => 16 * ch.val + match st with
          | .localReduce => 1 | .preWait => 3 | .afterPre => 5
          | .poll0 => 7 | .poll1 => 9 | .postArrive => 11 | .postWait => 13 | .allreduce => 15

private theorem pConsCursorStage_expectedCursor (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (st : Nat) (hle : st ≤ finalStage twoChunks) :
    pConsCursorStage (expectedCursor P twoChunks r p st) = st := by
  cases twoChunks
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> rfl
  · simp [finalStage, chunkCount] at hle
    interval_cases st <;> rfl

private theorem expectedCursor_ready_inChunk_eq {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {st : Nat} {ch : Fin (chunkCount twoChunks)} {cs : ChunkStage}
    (hle : st ≤ finalStage twoChunks)
    (heq : expectedCursor P twoChunks r p st = some (.ready (.inChunk ch cs))) :
    (cs = .localReduce → st = 16 * ch.val + 2) ∧
    (cs = .allreduce → st = 16 * ch.val + 16) := by
  have h := pConsCursorStage_expectedCursor P twoChunks r p st hle
  rw [heq] at h
  exact ⟨fun hc => by subst hc; exact h.symm, fun hc => by subst hc; exact h.symm⟩

private theorem cta_seg_writes_not_input {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {w : CellWrites} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    {u : Config (UnifiedScaledPC cfg.twoChunks)} {schedU : Schedule}
    (hrunU : Run (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w)
      ((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initial (simInitU cfg gather expertOf init))
      schedU u)
    {r : Fin 2} {p : Fin cfg.P} {cpc : ScaledPC cfg.twoChunks} {mem' : DistState}
    (atPC : u.pc (cta r p) = some (.ready (.inr cpc)))
    (hrun : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).run u.mem = some mem') :
    ∀ q ∈ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes u.mem,
      ¬ IsPersistInputAddr q := by
  have hhvU := simInitU_validInit cfg gather expertOf hv
  obtain ⟨g, hi⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.true w hhvU hrunU
  obtain ⟨hact, hg, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hrun
  cases cpc with
  | start =>
    obtain ⟨_, _, _, hw, _, _, _, _⟩ := scaled_cut_segment_pure (hP := cfg.hP) (w := w) hact hg
      (fun ch => ⟨(by intro h; cases h), (by intro h; cases h)⟩)
    rw [hw]; intro q hq; cases hq
  | inChunk ch st =>
    have hpcC : expectedCursor cfg.P cfg.twoChunks r p (g.cStage r p) = some (.ready (.inChunk ch st)) := by
      have h1 := hi.pcCons r p; rw [atPC, hi.cPcEq r p] at h1
      cases hcur : expectedCursor cfg.P cfg.twoChunks r p (g.cStage r p) with
      | none => simp [hcur, liftConsCur] at h1
      | some cur =>
        cases cur <;> simp [hcur, liftConsCur] at h1
        exact congrArg (fun x => some (Cursor.ready x)) h1.symm
    cases st with
    | localReduce =>
      have hstEq : g.cStage r p = 16 * ch.val + 2 :=
        (expectedCursor_ready_inChunk_eq (hi.cStageValid r p).1 hpcC).1 rfl
      have hwait : g.cWaited r p ch = Bool.true := hi.consLocalReduceReady r p ch (by omega)
      have hc2 : g.cntCount r ch = 2 := (hi.consWaitWit r p ch hwait).1
      have hboth := prod_both_stored_of_cnt2 hi r ch hc2
      have h0S : u.mem.cell (gemmCell cfg.P cfg.twoChunks r.val 0 (ch.val * cfg.P + p.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init r 0 (colOf cfg.P cfg.twoChunks ch p))) :=
        hi.gemmCellVal r ch 0 (Nat.le_of_succ_le (hboth 0)) p
      have h1S : u.mem.cell (gemmCell cfg.P cfg.twoChunks r.val 1 (ch.val * cfg.P + p.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init r 1 (colOf cfg.P cfg.twoChunks ch p))) :=
        hi.gemmCellVal r ch 1 (Nat.le_of_succ_le (hboth 1)) p
      obtain ⟨_, _, _, hw, _, _, _, _, _⟩ :=
        scaled_cut_segment_localReduce (hP := cfg.hP) (w := w) hg h0S h1S
      rw [hw]; rintro q rfl (h | h | h | h | h | h) <;> simp [reduceCell] at h
    | allreduce =>
      have hstEq : g.cStage r p = 16 * ch.val + 16 :=
        (expectedCursor_ready_inChunk_eq (hi.cStageValid r p).1 hpcC).2 rfl
      have hredC : ∀ r' : Fin 2, g.fC.mem.cell (reduceCell r'.val (ch.val * cfg.P + p.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init r' 0 (colOf cfg.P cfg.twoChunks ch p) +
                           persistExpectedInputs cfg gather expertOf init r' 1 (colOf cfg.P cfg.twoChunks ch p))) := by
        intro r'
        have hph2 : 16 * ch.val + 14 ≤ g.cStage r ⟨0, cfg.hP⟩ :=
          hi.cPhase2Mono r ch ⟨p, by omega⟩ ⟨0, cfg.hP⟩
        have hpoll : 16 * ch.val + 8 ≤ g.cStage r' ⟨0, cfg.hP⟩ :=
          hi.cPollMono r r' ch (by fin_cases r' <;> simp <;> omega)
        have hph1 : 16 * ch.val + 4 ≤ g.cStage r' p :=
          hi.cPhase1Mono r' ch ⟨⟨0, cfg.hP⟩, by omega⟩ p
        exact hi.cReduceVal r' p ch (by omega)
      have h0S : u.mem.cell (reduceCell 0 (ch.val * cfg.P + p.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init 0 0 (colOf cfg.P cfg.twoChunks ch p) +
                           persistExpectedInputs cfg gather expertOf init 0 1 (colOf cfg.P cfg.twoChunks ch p))) :=
        (hi.cellAgreeOther _ (fun _ _ h => by simp [reduceCell, cntCell] at h)
          (fun _ _ h => by simp [reduceCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [reduceCell, gemmCell] at h)).trans (hredC 0)
      have h1S : u.mem.cell (reduceCell 1 (ch.val * cfg.P + p.val)) =
          .of .bf16 (some (persistExpectedInputs cfg gather expertOf init 1 0 (colOf cfg.P cfg.twoChunks ch p) +
                           persistExpectedInputs cfg gather expertOf init 1 1 (colOf cfg.P cfg.twoChunks ch p))) :=
        (hi.cellAgreeOther _ (fun _ _ h => by simp [reduceCell, cntCell] at h)
          (fun _ _ h => by simp [reduceCell, gemmDoneCell] at h)
          (fun _ _ _ h => by simp [reduceCell, gemmCell] at h)).trans (hredC 1)
      obtain ⟨_, _, _, hw, _, _, _, _, _⟩ :=
        scaled_cut_segment_allreduce (hP := cfg.hP) (w := w) hg h0S h1S
      rw [hw]; rintro q rfl (h | h | h | h | h | h) <;> simp [outCell] at h
    | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
      obtain ⟨_, _, _, hw, _, _, _, _⟩ := scaled_cut_segment_pure (hP := cfg.hP) (w := w) hact hg
        (fun ch' => ⟨(by intro h; cases h), (by intro h; cases h)⟩)
      rw [hw]; intro q hq; cases hq

set_option maxHeartbeats 1200000 in
private theorem sim_step_fwd {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {w : CellWrites} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    {sP sP' : Config (PersistentPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    {chC : Choice}
    (hsim : SimRel cfg gather expertOf w init sP u)
    (st : step (persistentUnifiedLaunch cfg w) sP chC sP') :
    ∃ u', SimRel cfg gather expertOf w init sP' u' := by
  have hcellEq := hsim.cellEq
  have hInPres := hsim.inputPres
  have hpendP := hsim.pendP
  have hpendU := hsim.pendU
  obtain ⟨schedU, hrunU⟩ := hsim.runU
  obtain ⟨idxMap, hHS⟩ := hsim.histSim
  have hnoInfU : ∀ q, ¬ InFlight u.trace q := not_inFlight_of_pending_nil hsim.noInitU
  have haccProd : ∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (q : Addr),
      q.space = .global r.val → AccessibleAt RepairedSourceConsumer.isSymm (prod cfg.P r ch k) q := by
    intro r ch k q hsp
    simp [AccessibleAt, Accessible, hsp, prod, Agent.rankOf]
  cases st with
  | @deliver _ _ _ _ _ out => simp [hpendP] at out
  | @segment a pc seg memP' atPC hcode _ haccP hrunP =>
    subst hcode
    rcases hsim.domP a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · -- Persistent producer SM segment step
      obtain ⟨ph, hph⟩ := hsim.prodMatch r sm
      let k := gather r sm
      let ch0 := pCh0 cfg.twoChunks
      let p0 := prod cfg.P r ch0 k
      cases ph with
      | done => rw [hph.1] at atPC; cases atPC
      | s0WaitCnt => rw [hph.1] at atPC; cases atPC
      | s0WaitBar => rw [hph.1] at atPC; cases atPC
      | s1WaitCnt => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s1WaitBar => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s0Start =>
        rcases hph with ⟨hpcP, hpcU0, hlocU0, hp1F⟩
        rw [hpcP] at atPC; cases atPC
        obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hlg1, hgemmP, hfrP, hlocOtherP, _⟩ :=
          persistProd_seg_run_start cfg Bool.false hv hInPres r sm
        rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
        simp only [liftPersistProd] at hrunP
        cases Option.some.inj (hrunP.symm.trans hrunP1)
        obtain ⟨hpg0, htb0, hgt0⟩ := prodInitRegs_guards cfg gather expertOf init r ch0 k u.mem hlocU0
        obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hpg1, hgemmU, hfrU, hlocOtherU, _⟩ :=
          prod_cut_segment_counter cfg.P cfg.twoChunks Bool.true r ch0 k u.mem hpg0 htb0 hgt0
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { u with
            mem := memU1
            history := u.history ++ [.segment p0
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .counter)).reads u.mem)
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .counter)).writes u.mem)]
            pc := Function.update u.pc p0
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).next (.inl .counter) u.mem).cursor) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u' := by
          refine .segment hpcU0 rfl (by simp [p0, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
          · intro q hq
            rw [unifiedScaledLaunch_program_prod] at hq
            simp only [liftProd, hreadsU1, hwritesU1, Set.empty_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨j, rfl⟩
            exact ⟨haccProd r ch0 k (gemmCell cfg.P cfg.twoChunks r.val k.val (ch0.val * cfg.P + j.val)) rfl,
              hnoInfU (gemmCell cfg.P cfg.twoChunks r.val k.val (ch0.val * cfg.P + j.val))⟩
          · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
        have hcellEq' : memP'.cell = memU1.cell := by
          funext q
          by_cases hq : ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val k.val j.val
          · rcases hq with ⟨j, rfl⟩
            rw [hgemmP j]; simpa [ch0, pCh0] using (hgemmU j).symm
          · have hne : ∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks r.val k.val j.val :=
              fun j heq => hq ⟨j, heq⟩
            rw [hfrP q hne, hfrU q (by simpa [ch0, pCh0] using hne), hcellEq]
        have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
          rw [hfrP q (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks r.val k.val j.val (heq ▸ hq))]
          exact hInPres q hq
        have hWsub : (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .start)).writes sP.mem =
            (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .counter)).writes u.mem := by
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
          simp only [liftPersistProd, liftProd]
          rw [hwritesP1, hwritesU1]
          simp [ch0, pCh0, k]
        have hRsub : (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .counter)).reads u.mem ⊆
            (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .start)).reads sP.mem := by
          rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hreadsU1]; exact Set.empty_subset _
        have hRdiff : ∀ q ∈ (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .start)).reads sP.mem,
            ¬ IsPersistInputAddr q →
            q ∈ (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .counter)).reads u.mem := by
          intro q hq hni
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          exact False.elim (hni (hreadsP1 hq))
        have hWnotIn : ∀ q ∈ (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .counter)).writes u.mem,
            ¬ IsPersistInputAddr q := by
          rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hwritesU1, Set.mem_setOf_eq]
          rintro q ⟨j, rfl⟩; exact gemmCell_not_input _ _ _ _ _
        have hba : backAgent cfg gather p0 = persistProd r sm := by
          rw [backAgent_prod]; simp [k]
        have hHS' := histSimStutter_append_seg1 hHS hba hWsub hWnotIn hRsub hRdiff
        have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .start sP.mem
          (persistProd_startReady_of_init hv hInPres r sm).1
        have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch0 k .counter u.mem
          ⟨hpg0, by simp [htb0], by simp [hgt0]⟩
        refine ⟨u', ⟨schedU ++ [.agent p0], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p0
          · exact Or.inl ⟨r, ch0, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            refine ⟨.s0WaitCnt, ?_, ?_, hlg1, hpg1, fun htc => ?_⟩
            · simp only [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                liftPersistProd, hnxP, Next.cursor, gPersistCounterMode, Bool.false_eq_true, ↓reduceIte, pCounterCont]
            · change u'.pc p0 = _
              dsimp only [u']
              rw [Function.update_self, unifiedScaledLaunch_program_prod]
              simp only [liftProd]
              change (match (prodProgram cfg.P Bool.true r ch0 k).next .counter u.mem with
                | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = _
              rw [hnxU]
              simp only [Next.cursor, ch0, pCh0, k]
              rfl
            · have hne1 : prod cfg.P r (pCh1 htc) k ≠ p0 := by
                intro h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
              exact ⟨by change u'.pc (prod cfg.P r (pCh1 htc) k) = _; simp only [u', Function.update_of_ne hne1]; exact (hp1F htc).1,
                sameLocal_trans' (sameLocal_symm' (hlocOtherU _ hne1)) (hp1F htc).2⟩
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
              intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h
              exact heq (by rw [(gather r').injective hk'])
            have hne1 : ∀ htc : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc) (gather r' sm') ≠ p0 := by
              intro htc h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (Function.update_of_ne hne0 _ _) (fun htc => Function.update_of_ne (hne1 htc) _ _)
              (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun htc => hlocOtherU _ (hne1 htc))⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
              (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch0 k r' p').symm))⟩
      | s0AfterFirst =>
        rcases hph with ⟨hpcP, hpcU0, hlg0, hpg0, hp1F⟩
        rw [hpcP] at atPC; cases atPC
        by_cases htcT : cfg.twoChunks = Bool.true
        swap
        · -- `twoChunks = Bool.false`: 1-to-1 finish
          have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
          obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hcellP, hlocOtherP, _⟩ :=
            persistProd_seg_run_iter0First_one cfg htc Bool.false r sm sP.mem hlg0
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
          simp only [liftPersistProd] at hrunP
          cases Option.some.inj (hrunP.symm.trans hrunP1)
          obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hcellU, hlocOtherU, _⟩ :=
            prod_cut_segment_afterFirst cfg.P Bool.true r ch0 k u.mem hpg0
          let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u with
              mem := memU1
              history := u.history ++ [.segment p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).reads u.mem)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).writes u.mem)]
              pc := Function.update u.pc p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).next (.inl .afterFirst) u.mem).cursor) }
          have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u' := by
            refine .segment hpcU0 rfl (by simp [p0, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
            · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
              simp [liftProd, hreadsU1, hwritesU1] at hq
            · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
          have hcellEq' : memP'.cell = memU1.cell := by funext q; rw [hcellP q, hcellU q, hcellEq]
          have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
            rw [hcellP q]; exact hInPres q hq
          have hba : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
          have hHS' := histSimStutter_append_seg1 hHS
            (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).reads u.mem)
            (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).writes u.mem)
            (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0AfterFirst)).reads sP.mem)
            (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0AfterFirst)).writes sP.mem)
            hba
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
                simp [liftPersistProd, liftProd, hwritesP1, hwritesU1])
            (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hwritesU1])
            (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hreadsU1])
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; simp [liftPersistProd, hreadsP1])
          have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0AfterFirst sP.mem
            ⟨hlg0, fun h => by simp [htc] at h⟩
          have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch0 k .afterFirst u.mem hpg0
          refine ⟨u', ⟨schedU ++ [.agent p0], run_append_p hrunU (.cons hstepU (.nil _))⟩,
            hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitP x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro b hb
            by_cases hbe : b = persistProd r sm
            · exact Or.inl ⟨r, sm, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
          · intro b hb
            by_cases hbe : b = p0
            · exact Or.inl ⟨r, ch0, k, hbe⟩
            · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
          · intro r' sm'
            by_cases heq : persistProd r' sm' = persistProd r sm
            · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
              refine ⟨.done, ?_, ?_, fun h => by simp [htc] at h⟩
              · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                  liftPersistProd, hnxP, htc, Next.cursor]
              · change u'.pc p0 = none
                dsimp only [u']
                rw [Function.update_self, unifiedScaledLaunch_program_prod]
                simp only [liftProd]
                change (match (prodProgram cfg.P Bool.true r ch0 k).next .afterFirst u.mem with
                  | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = none
                rw [hnxU]; rfl
            · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
              have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
                intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h
                exact heq (by rw [(gather r').injective hk'])
              exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
                (by simp only [u', Function.update_of_ne hne0]) (fun h => by simp [htc] at h)
                (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun h => by simp [htc] at h)⟩
          · intro r' p'
            obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
            refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                          by simp only [u', Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
              sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
                (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch0 k r' p').symm))⟩
        · -- `twoChunks = Bool.true`: 1-to-2 stuttering segment (`p0.afterFirst` + `p1.counter`)!
          have htc : cfg.twoChunks = Bool.true := htcT
          let ch1 := pCh1 htc
          let p1 := prod cfg.P r ch1 k
          obtain ⟨hpcU1, hlocU1⟩ := hp1F htc
          obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hlg1, hgemmP, hfrP, hlocOtherP, _⟩ :=
            persistProd_seg_run_iter0First_two cfg htc Bool.false hv hInPres r sm hlg0
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
          simp only [liftPersistProd] at hrunP
          cases Option.some.inj (hrunP.symm.trans hrunP1)
          -- Step 1 in `u`: `p0` runs `.afterFirst`
          obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hcellU1, hlocOtherU1, _⟩ :=
            prod_cut_segment_afterFirst cfg.P Bool.true r ch0 k u.mem hpg0
          let u1 : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u with
              mem := memU1
              history := u.history ++ [.segment p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).reads u.mem)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).writes u.mem)]
              pc := Function.update u.pc p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).next (.inl .afterFirst) u.mem).cursor) }
          have hstepU1 : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u1 := by
            refine .segment hpcU0 rfl (by simp [p0, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
            · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
              simp [liftProd, hreadsU1, hwritesU1] at hq
            · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
          have hne10 : p1 ≠ p0 := by
            intro h; have := (prod_inj h).2.1; simp [ch1, pCh1, ch0, pCh0, Fin.ext_iff] at this
          have hlocU1' : DistState.SameLocal p1 memU1 (simInitU cfg gather expertOf init) :=
            sameLocal_trans' (sameLocal_symm' (hlocOtherU1 p1 hne10)) hlocU1
          obtain ⟨hpg1_0, htb1, hgt1⟩ := prodInitRegs_guards cfg gather expertOf init r ch1 k memU1 hlocU1'
          -- Step 2 in `u`: `p1` runs `.counter`
          obtain ⟨memU2, hrunU2, hreadsU2, hwritesU2, hpg1_1, hgemmU, hfrU2, hlocOtherU2, _⟩ :=
            prod_cut_segment_counter cfg.P cfg.twoChunks Bool.true r ch1 k memU1 hpg1_0 htb1 hgt1
          have hpcU1' : u1.pc p1 = some (.ready (.inl .counter)) := by
            simp only [u1, Function.update_of_ne hne10]; exact hpcU1
          have hnoInfU1 : ∀ q, ¬ InFlight u1.trace q := by
            intro q; apply not_inFlight_of_pending_nil
            intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          let u2 : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u1 with
              mem := memU2
              history := u1.history ++ [.segment p1
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).reads memU1)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).writes memU1)]
              pc := Function.update u1.pc p1
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).next (.inl .counter) memU1).cursor) }
          have hstepU2 : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u1 (.agent p1) u2 := by
            refine .segment hpcU1' rfl (by simp [p1, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
            · intro q hq
              rw [unifiedScaledLaunch_program_prod] at hq
              simp only [u1, liftProd, hreadsU2, hwritesU2, Set.empty_union, Set.mem_setOf_eq] at hq
              rcases hq with ⟨j, rfl⟩
              exact ⟨haccProd r ch1 k _ rfl, hnoInfU1 _⟩
            · rw [unifiedScaledLaunch_program_prod]; exact hrunU2
          have hcellEq' : memP'.cell = memU2.cell := by
            funext q
            by_cases hq : ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val k.val (cfg.P + j.val)
            · rcases hq with ⟨j, rfl⟩
              rw [hgemmP j]; simpa [ch1, pCh1, Nat.one_mul] using (hgemmU j).symm
            · have hne : ∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks r.val k.val (cfg.P + j.val) :=
                fun j heq => hq ⟨j, heq⟩
              rw [hfrP q hne, hfrU2 q (by simpa [ch1, pCh1, Nat.one_mul] using hne), hcellU1 q, hcellEq]
          have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
            rw [hfrP q (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks r.val k.val (cfg.P + j.val) (heq ▸ hq))]
            exact hInPres q hq
          have hba0 : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
          have hba1 : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
          have hHS' := histSimStutter_append_seg2 hHS
            (W1 := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).writes u.mem)
            (W2 := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).writes memU1)
            (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0AfterFirst)).reads sP.mem)
            (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0AfterFirst)).writes sP.mem)
            hne10.symm hba0 hba1
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod,
                  unifiedScaledLaunch_program_prod]
                simp only [liftPersistProd, liftProd]
                rw [hwritesP1, hwritesU1, hwritesU2]
                simp [ch1, pCh1, k])
            (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hwritesU1])
            (by rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hwritesU2, Set.mem_setOf_eq]
                rintro q ⟨j, rfl⟩; exact gemmCell_not_input _ _ _ _ _)
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; intro q hq; exact hreadsP1 hq)
          have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0AfterFirst sP.mem
            ⟨hlg0, fun _ => persistProd_tileReady_of_init hv hInPres r sm⟩
          have hnxU0 := prodProgram_next_of_guard cfg.P Bool.true r ch0 k .afterFirst u.mem hpg0
          have hnxU1 := prodProgram_next_of_guard cfg.P Bool.true r ch1 k .counter memU1
            ⟨hpg1_0, by simp [htb1], by simp [hgt1]⟩
          refine ⟨u2, ⟨schedU ++ [.agent p0, .agent p1], run_append_p hrunU (.cons hstepU1 (.cons hstepU2 (.nil _)))⟩,
            hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, by
              have hrU1 : (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterFirst)).reads u.mem = ∅ := by
                rw [unifiedScaledLaunch_program_prod]; exact hreadsU1
              have hrU2 : (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).reads memU1 = ∅ := by
                rw [unifiedScaledLaunch_program_prod]; exact hreadsU2
              simpa [u2, u1, List.append_assoc, hrU1, hrU2] using hHS'⟩⟩
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitP x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro x hx a0 t0 hev
            simp only [u2, u1, List.append_assoc] at hx
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with rfl | rfl <;> simp [Occurrence.event?] at hev
          · intro b hb
            by_cases hbe : b = persistProd r sm
            · exact Or.inl ⟨r, sm, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
          · intro b hb
            by_cases hb1 : b = p1
            · exact Or.inl ⟨r, ch1, k, hb1⟩
            · simp only [u2, Function.update_of_ne hb1] at hb
              by_cases hb0 : b = p0
              · exact Or.inl ⟨r, ch0, k, hb0⟩
              · simp only [u1, Function.update_of_ne hb0] at hb; exact hsim.domU b hb
          · intro r' sm'
            by_cases heq : persistProd r' sm' = persistProd r sm
            · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
              refine ⟨.s1WaitCnt, htc, ?_, ?_, ?_, hlg1, hpg1_1⟩
              · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                  liftPersistProd, hnxP, htc, Next.cursor, gPersistCounterMode, pCounterCont]
              · change u2.pc p0 = none
                dsimp only [u2, u1]
                rw [Function.update_of_ne hne10.symm, Function.update_self, unifiedScaledLaunch_program_prod]
                simp only [liftProd]
                change (match (prodProgram cfg.P Bool.true r ch0 k).next .afterFirst u.mem with
                  | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = none
                rw [hnxU0]; rfl
              · change u2.pc p1 = _
                dsimp only [u2]
                rw [Function.update_self, unifiedScaledLaunch_program_prod]
                simp only [liftProd]
                change (match (prodProgram cfg.P Bool.true r ch1 k).next .counter memU1 with
                  | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = _
                rw [hnxU1]
                simp only [Next.cursor, ch1, pCh1, k]; rfl
            · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
              have hne0' : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
                intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
              have hne01' : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
                intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
              have hne10' : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p0 := by
                intro _ h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
              have hne11' : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
                intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
              exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
                (by simp only [u2, u1, Function.update_of_ne hne01', Function.update_of_ne hne0'])
                (fun htc' => by simp only [u2, u1, Function.update_of_ne (hne11' htc'), Function.update_of_ne (hne10' htc')])
                (hlocOtherP _ heq)
                (sameLocal_trans' (hlocOtherU1 _ hne0') (hlocOtherU2 _ hne01'))
                (fun htc' => sameLocal_trans' (hlocOtherU1 _ (hne10' htc')) (hlocOtherU2 _ (hne11' htc')))⟩
          · intro r' p'
            obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
            refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                          by simp only [u2, u1, Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm,
                               Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
              sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
                (sameLocal_trans' hlocC (sameLocal_trans' (hlocOtherU1 _ (prod_ne_cta r ch0 k r' p').symm)
                  (hlocOtherU2 _ (prod_ne_cta r ch1 k r' p').symm)))⟩
      | s0AfterLast =>
        rcases hph with ⟨hpcP, hpcU0, hlg0, hpg0, hp1F⟩
        rw [hpcP] at atPC; cases atPC
        obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hlg1, hcellP, hlocOtherP, _⟩ :=
          persistProd_seg_run_iter0Last cfg Bool.false r sm sP.mem hlg0
        rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
        simp only [liftPersistProd] at hrunP
        cases Option.some.inj (hrunP.symm.trans hrunP1)
        obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hpg1, hcellU, hlocOtherU, _⟩ :=
          prod_cut_segment_afterLast cfg.P Bool.true r ch0 k u.mem hpg0
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { u with
            mem := memU1
            history := u.history ++ [.segment p0
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterLast)).reads u.mem)
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterLast)).writes u.mem)]
            pc := Function.update u.pc p0
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).next (.inl .afterLast) u.mem).cursor) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u' := by
          refine .segment hpcU0 rfl (by simp [p0, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
          · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
            simp [liftProd, hreadsU1, hwritesU1] at hq
          · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
        have hcellEq' : memP'.cell = memU1.cell := by funext q; rw [hcellP q, hcellU q, hcellEq]
        have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
          rw [hcellP q]; exact hInPres q hq
        have hba : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        have hHS' := histSimStutter_append_seg1 hHS
          (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterLast)).reads u.mem)
          (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .afterLast)).writes u.mem)
          (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0AfterLast)).reads sP.mem)
          (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0AfterLast)).writes sP.mem)
          hba
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
              simp [liftPersistProd, liftProd, hwritesP1, hwritesU1])
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hwritesU1])
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hreadsU1])
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; simp [liftPersistProd, hreadsP1])
        have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0AfterLast sP.mem hlg0
        have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch0 k .afterLast u.mem hpg0
        refine ⟨u', ⟨schedU ++ [.agent p0], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p0
          · exact Or.inl ⟨r, ch0, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            refine ⟨.s0WaitBar, ?_, ?_, hlg1, hpg1, fun htc => ?_⟩
            · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                liftPersistProd, hnxP, Next.cursor, pBarrierCont]
            · change u'.pc p0 = _
              dsimp only [u']
              rw [Function.update_self, unifiedScaledLaunch_program_prod]
              simp only [liftProd]
              change (match (prodProgram cfg.P Bool.true r ch0 k).next .afterLast u.mem with
                | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = _
              rw [hnxU]
              simp only [Next.cursor, ch0, pCh0, k]; rfl
            · have hne1 : prod cfg.P r (pCh1 htc) k ≠ p0 := by
                intro h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
              exact ⟨by change u'.pc (prod cfg.P r (pCh1 htc) k) = _; simp only [u', Function.update_of_ne hne1]; exact (hp1F htc).1,
                sameLocal_trans' (sameLocal_symm' (hlocOtherU _ hne1)) (hp1F htc).2⟩
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
              intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            have hne1 : ∀ htc : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc) (gather r' sm') ≠ p0 := by
              intro htc h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc => by simp only [u', Function.update_of_ne (hne1 htc)])
              (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun htc => hlocOtherU _ (hne1 htc))⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
              (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch0 k r' p').symm))⟩
      | s0Reset =>
        rcases hph with ⟨hpcP, hpcU0, hlg0, hpg0, hp1F⟩
        rw [hpcP] at atPC; cases atPC
        by_cases htcT : cfg.twoChunks = Bool.true
        swap
        · -- `twoChunks = Bool.false`: 1-to-1 counter reset
          have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
          obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hcntP, hfrP, hlocOtherP, _⟩ :=
            persistProd_seg_run_iter0Reset_one cfg htc Bool.false r sm sP.mem hlg0
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
          simp only [liftPersistProd] at hrunP
          cases Option.some.inj (hrunP.symm.trans hrunP1)
          obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hcntU, hfrU, hlocOtherU, _⟩ :=
            prod_cut_segment_reset cfg.P Bool.true r ch0 k u.mem hpg0
          let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u with
              mem := memU1
              history := u.history ++ [.segment p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).reads u.mem)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).writes u.mem)]
              pc := Function.update u.pc p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).next (.inl .reset) u.mem).cursor) }
          have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u' := by
            refine .segment hpcU0 rfl (by simp [p0, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
            · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
              simp only [liftProd, hreadsU1, hwritesU1, Set.empty_union, Set.mem_singleton_iff] at hq
              subst hq; exact ⟨haccProd r ch0 k _ rfl, hnoInfU _⟩
            · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
          have hcellEq' : memP'.cell = memU1.cell := by
            funext q; by_cases hq : q = cntCell r.val 0
            · subst hq; rw [hcntP]; simpa [ch0, pCh0] using hcntU.symm
            · rw [hfrP q hq, hfrU q (by simpa [ch0, pCh0] using hq), hcellEq]
          have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
            rw [hfrP q (fun heq => cntCell_not_input r.val 0 (heq ▸ hq))]; exact hInPres q hq
          have hba : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
          have hHS' := histSimStutter_append_seg1 hHS
            (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).reads u.mem)
            (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).writes u.mem)
            (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0Reset)).reads sP.mem)
            (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0Reset)).writes sP.mem)
            hba
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
                simp only [liftPersistProd, liftProd]; rw [hwritesP1, hwritesU1]; simp [ch0, pCh0])
            (by rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hwritesU1, Set.mem_singleton_iff]
                rintro q rfl; exact cntCell_not_input _ _)
            (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hreadsU1])
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; simp [liftPersistProd, hreadsP1])
          have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0Reset sP.mem
            ⟨hlg0, fun h => by simp [htc] at h⟩
          have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch0 k .reset u.mem hpg0
          refine ⟨u', ⟨schedU ++ [.agent p0], run_append_p hrunU (.cons hstepU (.nil _))⟩,
            hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitP x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro b hb
            by_cases hbe : b = persistProd r sm
            · exact Or.inl ⟨r, sm, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
          · intro b hb
            by_cases hbe : b = p0
            · exact Or.inl ⟨r, ch0, k, hbe⟩
            · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
          · intro r' sm'
            by_cases heq : persistProd r' sm' = persistProd r sm
            · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
              refine ⟨.done, ?_, ?_, fun h => by simp [htc] at h⟩
              · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                  liftPersistProd, hnxP, htc, Next.cursor]
              · change u'.pc p0 = none
                dsimp only [u']
                rw [Function.update_self, unifiedScaledLaunch_program_prod]
                simp only [liftProd]
                change (match (prodProgram cfg.P Bool.true r ch0 k).next .reset u.mem with
                  | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = none
                rw [hnxU]; rfl
            · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
              have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
                intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
              exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
                (by simp only [u', Function.update_of_ne hne0]) (fun h => by simp [htc] at h)
                (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun h => by simp [htc] at h)⟩
          · intro r' p'
            obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
            refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                          by simp only [u', Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
              sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
                (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch0 k r' p').symm))⟩
        · -- `twoChunks = Bool.true`: 1-to-2 stuttering segment (`p0.reset` + `p1.counter`)!
          have htc : cfg.twoChunks = Bool.true := htcT
          let ch1 := pCh1 htc
          let p1 := prod cfg.P r ch1 k
          obtain ⟨hpcU1, hlocU1⟩ := hp1F htc
          obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hlg1, hcntP, hgemmP, hfrP, hlocOtherP, _⟩ :=
            persistProd_seg_run_iter0Reset_two cfg htc Bool.false hv hInPres r sm hlg0
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
          simp only [liftPersistProd] at hrunP
          cases Option.some.inj (hrunP.symm.trans hrunP1)
          -- Step 1 in `u`: `p0` runs `.reset`
          obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hcntU1, hfrU1, hlocOtherU1, _⟩ :=
            prod_cut_segment_reset cfg.P Bool.true r ch0 k u.mem hpg0
          let u1 : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u with
              mem := memU1
              history := u.history ++ [.segment p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).reads u.mem)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).writes u.mem)]
              pc := Function.update u.pc p0
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).next (.inl .reset) u.mem).cursor) }
          have hstepU1 : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u1 := by
            refine .segment hpcU0 rfl (by simp [p0, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
            · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
              simp only [liftProd, hreadsU1, hwritesU1, Set.empty_union, Set.mem_singleton_iff] at hq
              subst hq; exact ⟨haccProd r ch0 k _ rfl, hnoInfU _⟩
            · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
          have hne10 : p1 ≠ p0 := by
            intro h; have := (prod_inj h).2.1; simp [ch1, pCh1, ch0, pCh0, Fin.ext_iff] at this
          have hlocU1' : DistState.SameLocal p1 memU1 (simInitU cfg gather expertOf init) :=
            sameLocal_trans' (sameLocal_symm' (hlocOtherU1 p1 hne10)) hlocU1
          obtain ⟨hpg1_0, htb1, hgt1⟩ := prodInitRegs_guards cfg gather expertOf init r ch1 k memU1 hlocU1'
          -- Step 2 in `u`: `p1` runs `.counter`
          obtain ⟨memU2, hrunU2, hreadsU2, hwritesU2, hpg1_1, hgemmU, hfrU2, hlocOtherU2, _⟩ :=
            prod_cut_segment_counter cfg.P cfg.twoChunks Bool.true r ch1 k memU1 hpg1_0 htb1 hgt1
          have hpcU1' : u1.pc p1 = some (.ready (.inl .counter)) := by
            simp only [u1, Function.update_of_ne hne10]; exact hpcU1
          have hnoInfU1 : ∀ q, ¬ InFlight u1.trace q := by
            intro q; apply not_inFlight_of_pending_nil
            intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          let u2 : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u1 with
              mem := memU2
              history := u1.history ++ [.segment p1
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).reads memU1)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).writes memU1)]
              pc := Function.update u1.pc p1
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).next (.inl .counter) memU1).cursor) }
          have hstepU2 : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u1 (.agent p1) u2 := by
            refine .segment hpcU1' rfl (by simp [p1, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
            · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
              simp only [u1, liftProd, hreadsU2, hwritesU2, Set.empty_union, Set.mem_setOf_eq] at hq
              rcases hq with ⟨j, rfl⟩; exact ⟨haccProd r ch1 k _ rfl, hnoInfU1 _⟩
            · rw [unifiedScaledLaunch_program_prod]; exact hrunU2
          have hcellEq' : memP'.cell = memU2.cell := by
            funext q
            by_cases hqc : q = cntCell r.val 0
            · subst hqc; rw [hcntP, hfrU2 _ (fun j h => by simp [cntCell, gemmCell] at h)]
              simpa [ch0, pCh0] using hcntU1.symm
            · by_cases hqg : ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val k.val (cfg.P + j.val)
              · rcases hqg with ⟨j, rfl⟩
                rw [hgemmP j]; simpa [ch1, pCh1, Nat.one_mul] using (hgemmU j).symm
              · have hne : ∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks r.val k.val (cfg.P + j.val) :=
                  fun j heq => hqg ⟨j, heq⟩
                rw [hfrP q hqc hne, hfrU2 q (by simpa [ch1, pCh1, Nat.one_mul] using hne),
                    hfrU1 q (by simpa [ch0, pCh0] using hqc), hcellEq]
          have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
            rw [hfrP q (fun heq => cntCell_not_input r.val 0 (heq ▸ hq))
              (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks r.val k.val (cfg.P + j.val) (heq ▸ hq))]
            exact hInPres q hq
          have hba0 : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
          have hba1 : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
          have hHS' := histSimStutter_append_seg2 hHS
            (W1 := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).writes u.mem)
            (W2 := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).writes memU1)
            (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0Reset)).reads sP.mem)
            (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter0Reset)).writes sP.mem)
            hne10.symm hba0 hba1
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod,
                  unifiedScaledLaunch_program_prod]
                simp only [liftPersistProd, liftProd]
                rw [hwritesP1, hwritesU1, hwritesU2]
                simp [ch0, pCh0, ch1, pCh1, k])
            (by rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hwritesU1, Set.mem_singleton_iff]
                rintro q rfl; exact cntCell_not_input _ _)
            (by rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hwritesU2, Set.mem_setOf_eq]
                rintro q ⟨j, rfl⟩; exact gemmCell_not_input _ _ _ _ _)
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; intro q hq; exact hreadsP1 hq)
          have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0Reset sP.mem
            ⟨hlg0, fun _ => persistProd_tileReady_of_init hv hInPres r sm⟩
          have hnxU0 := prodProgram_next_of_guard cfg.P Bool.true r ch0 k .reset u.mem hpg0
          have hnxU1 := prodProgram_next_of_guard cfg.P Bool.true r ch1 k .counter memU1
            ⟨hpg1_0, by simp [htb1], by simp [hgt1]⟩
          refine ⟨u2, ⟨schedU ++ [.agent p0, .agent p1], run_append_p hrunU (.cons hstepU1 (.cons hstepU2 (.nil _)))⟩,
            hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, by
              have hrU1 : (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p0).segment (.inl .reset)).reads u.mem = ∅ := by
                rw [unifiedScaledLaunch_program_prod]; exact hreadsU1
              have hrU2 : (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .counter)).reads memU1 = ∅ := by
                rw [unifiedScaledLaunch_program_prod]; exact hreadsU2
              simpa [u2, u1, List.append_assoc, hrU1, hrU2] using hHS'⟩⟩
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitP x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro x hx a0 t0 hev
            simp only [u2, u1, List.append_assoc] at hx
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with rfl | rfl <;> simp [Occurrence.event?] at hev
          · intro b hb
            by_cases hbe : b = persistProd r sm
            · exact Or.inl ⟨r, sm, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
          · intro b hb
            by_cases hb1 : b = p1
            · exact Or.inl ⟨r, ch1, k, hb1⟩
            · simp only [u2, Function.update_of_ne hb1] at hb
              by_cases hb0 : b = p0
              · exact Or.inl ⟨r, ch0, k, hb0⟩
              · simp only [u1, Function.update_of_ne hb0] at hb; exact hsim.domU b hb
          · intro r' sm'
            by_cases heq : persistProd r' sm' = persistProd r sm
            · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
              refine ⟨.s1WaitCnt, htc, ?_, ?_, ?_, hlg1, hpg1_1⟩
              · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                  liftPersistProd, hnxP, htc, Next.cursor, gPersistCounterMode, pCounterCont]
              · change u2.pc p0 = none
                dsimp only [u2, u1]
                rw [Function.update_of_ne hne10.symm, Function.update_self, unifiedScaledLaunch_program_prod]
                simp only [liftProd]
                change (match (prodProgram cfg.P Bool.true r ch0 k).next .reset u.mem with
                  | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = none
                rw [hnxU0]; rfl
              · change u2.pc p1 = _
                dsimp only [u2]
                rw [Function.update_self, unifiedScaledLaunch_program_prod]
                simp only [liftProd]
                change (match (prodProgram cfg.P Bool.true r ch1 k).next .counter memU1 with
                  | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = _
                rw [hnxU1]
                simp only [Next.cursor, ch1, pCh1, k]; rfl
            · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
              have hne0' : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
                intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
              have hne01' : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
                intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
              have hne10' : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p0 := by
                intro _ h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
              have hne11' : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
                intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
              exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
                (by simp only [u2, u1, Function.update_of_ne hne01', Function.update_of_ne hne0'])
                (fun htc' => by simp only [u2, u1, Function.update_of_ne (hne11' htc'), Function.update_of_ne (hne10' htc')])
                (hlocOtherP _ heq)
                (sameLocal_trans' (hlocOtherU1 _ hne0') (hlocOtherU2 _ hne01'))
                (fun htc' => sameLocal_trans' (hlocOtherU1 _ (hne10' htc')) (hlocOtherU2 _ (hne11' htc')))⟩
          · intro r' p'
            obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
            refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                          by simp only [u2, u1, Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm,
                               Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
              sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
                (sameLocal_trans' hlocC (sameLocal_trans' (hlocOtherU1 _ (prod_ne_cta r ch0 k r' p').symm)
                  (hlocOtherU2 _ (prod_ne_cta r ch1 k r' p').symm)))⟩
      | s1AfterFirst =>
        rcases hph with ⟨htc, hpcP, hpcU0, hpcU1, hlg1, hpg1⟩
        rw [hpcP] at atPC; cases atPC
        let ch1 := pCh1 htc
        let p1 := prod cfg.P r ch1 k
        obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hcellP, hlocOtherP, _⟩ :=
          persistProd_seg_run_iter1First cfg htc Bool.false r sm sP.mem hlg1
        rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
        simp only [liftPersistProd] at hrunP
        cases Option.some.inj (hrunP.symm.trans hrunP1)
        obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hcellU, hlocOtherU, _⟩ :=
          prod_cut_segment_afterFirst cfg.P Bool.true r ch1 k u.mem hpg1
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { u with
            mem := memU1
            history := u.history ++ [.segment p1
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterFirst)).reads u.mem)
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterFirst)).writes u.mem)]
            pc := Function.update u.pc p1
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).next (.inl .afterFirst) u.mem).cursor) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p1) u' := by
          refine .segment hpcU1 rfl (by simp [p1, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
          · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
            simp [liftProd, hreadsU1, hwritesU1] at hq
          · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
        have hcellEq' : memP'.cell = memU1.cell := by funext q; rw [hcellP q, hcellU q, hcellEq]
        have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
          rw [hcellP q]; exact hInPres q hq
        have hba : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        have hHS' := histSimStutter_append_seg1 hHS
          (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterFirst)).reads u.mem)
          (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterFirst)).writes u.mem)
          (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter1AfterFirst)).reads sP.mem)
          (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter1AfterFirst)).writes sP.mem)
          hba
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
              simp [liftPersistProd, liftProd, hwritesP1, hwritesU1])
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hwritesU1])
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hreadsU1])
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; simp [liftPersistProd, hreadsP1])
        have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter1AfterFirst sP.mem ⟨htc, hlg1⟩
        have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch1 k .afterFirst u.mem hpg1
        refine ⟨u', ⟨schedU ++ [.agent p1], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p1
          · exact Or.inl ⟨r, ch1, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hne01 : p0 ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [ch0, pCh0, ch1, pCh1, Fin.ext_iff] at this
            refine ⟨.done, ?_, ?_, fun _ => ?_⟩
            · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                liftPersistProd, hnxP, Next.cursor]
            · change u'.pc p0 = none; simp only [u', Function.update_of_ne hne01]; exact hpcU0
            · change u'.pc p1 = none
              dsimp only [u']
              rw [Function.update_self, unifiedScaledLaunch_program_prod]
              simp only [liftProd]
              change (match (prodProgram cfg.P Bool.true r ch1 k).next .afterFirst u.mem with
                | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = none
              rw [hnxU]; rfl
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hne1 : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
              intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc' => by simp only [u', Function.update_of_ne (hne1 htc')])
              (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun htc' => hlocOtherU _ (hne1 htc'))⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
              (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch1 k r' p').symm))⟩
      | s1AfterLast =>
        rcases hph with ⟨htc, hpcP, hpcU0, hpcU1, hlg1, hpg1⟩
        rw [hpcP] at atPC; cases atPC
        let ch1 := pCh1 htc
        let p1 := prod cfg.P r ch1 k
        obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hlg2, hcellP, hlocOtherP, _⟩ :=
          persistProd_seg_run_iter1Last cfg htc Bool.false r sm sP.mem hlg1
        rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
        simp only [liftPersistProd] at hrunP
        cases Option.some.inj (hrunP.symm.trans hrunP1)
        obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hpg2, hcellU, hlocOtherU, _⟩ :=
          prod_cut_segment_afterLast cfg.P Bool.true r ch1 k u.mem hpg1
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { u with
            mem := memU1
            history := u.history ++ [.segment p1
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterLast)).reads u.mem)
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterLast)).writes u.mem)]
            pc := Function.update u.pc p1
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).next (.inl .afterLast) u.mem).cursor) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p1) u' := by
          refine .segment hpcU1 rfl (by simp [p1, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
          · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
            simp [liftProd, hreadsU1, hwritesU1] at hq
          · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
        have hcellEq' : memP'.cell = memU1.cell := by funext q; rw [hcellP q, hcellU q, hcellEq]
        have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
          rw [hcellP q]; exact hInPres q hq
        have hba : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        have hHS' := histSimStutter_append_seg1 hHS
          (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterLast)).reads u.mem)
          (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .afterLast)).writes u.mem)
          (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter1AfterLast)).reads sP.mem)
          (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter1AfterLast)).writes sP.mem)
          hba
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
              simp [liftPersistProd, liftProd, hwritesP1, hwritesU1])
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hwritesU1])
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hreadsU1])
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; simp [liftPersistProd, hreadsP1])
        have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter1AfterLast sP.mem ⟨htc, hlg1⟩
        have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch1 k .afterLast u.mem hpg1
        refine ⟨u', ⟨schedU ++ [.agent p1], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p1
          · exact Or.inl ⟨r, ch1, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hne01 : p0 ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [ch0, pCh0, ch1, pCh1, Fin.ext_iff] at this
            refine ⟨.s1WaitBar, htc, ?_, ?_, ?_, hlg2, hpg2⟩
            · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                liftPersistProd, hnxP, Next.cursor, pBarrierCont]
            · change u'.pc p0 = none; simp only [u', Function.update_of_ne hne01]; exact hpcU0
            · change u'.pc p1 = _
              dsimp only [u']
              rw [Function.update_self, unifiedScaledLaunch_program_prod]
              simp only [liftProd]
              change (match (prodProgram cfg.P Bool.true r ch1 k).next .afterLast u.mem with
                | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = _
              rw [hnxU]
              simp only [Next.cursor, ch1, pCh1, k]; rfl
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hne1 : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
              intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc' => by simp only [u', Function.update_of_ne (hne1 htc')])
              (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun htc' => hlocOtherU _ (hne1 htc'))⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
              (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch1 k r' p').symm))⟩
      | s1Reset =>
        rcases hph with ⟨htc, hpcP, hpcU0, hpcU1, hlg1, hpg1⟩
        rw [hpcP] at atPC; cases atPC
        let ch1 := pCh1 htc
        let p1 := prod cfg.P r ch1 k
        obtain ⟨memP1, hrunP1, hreadsP1, hwritesP1, hcntP, hfrP, hlocOtherP, _⟩ :=
          persistProd_seg_run_iter1Reset cfg htc Bool.false r sm sP.mem hlg1
        rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hrunP
        simp only [liftPersistProd] at hrunP
        cases Option.some.inj (hrunP.symm.trans hrunP1)
        obtain ⟨memU1, hrunU1, hreadsU1, hwritesU1, hcntU, hfrU, hlocOtherU, _⟩ :=
          prod_cut_segment_reset cfg.P Bool.true r ch1 k u.mem hpg1
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { u with
            mem := memU1
            history := u.history ++ [.segment p1
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .reset)).reads u.mem)
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .reset)).writes u.mem)]
            pc := Function.update u.pc p1
              ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).next (.inl .reset) u.mem).cursor) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p1) u' := by
          refine .segment hpcU1 rfl (by simp [p1, unifiedScaledLaunch_program_prod, liftProd, prodProgram]) ?_ ?_
          · intro q hq; rw [unifiedScaledLaunch_program_prod] at hq
            simp only [liftProd, hreadsU1, hwritesU1, Set.empty_union, Set.mem_singleton_iff] at hq
            subst hq; exact ⟨haccProd r ch1 k _ rfl, hnoInfU _⟩
          · rw [unifiedScaledLaunch_program_prod]; exact hrunU1
        have hcellEq' : memP'.cell = memU1.cell := by
          funext q; by_cases hq : q = cntCell r.val 1
          · subst hq; rw [hcntP]; simpa [ch1, pCh1] using hcntU.symm
          · rw [hfrP q hq, hfrU q (by simpa [ch1, pCh1] using hq), hcellEq]
        have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
          rw [hfrP q (fun heq => cntCell_not_input r.val 1 (heq ▸ hq))]; exact hInPres q hq
        have hba : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        have hHS' := histSimStutter_append_seg1 hHS
          (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .reset)).reads u.mem)
          (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program p1).segment (.inl .reset)).writes u.mem)
          (RP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter1Reset)).reads sP.mem)
          (WP := (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl .iter1Reset)).writes sP.mem)
          hba
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod, unifiedScaledLaunch_program_prod]
              simp only [liftPersistProd, liftProd]; rw [hwritesP1, hwritesU1]; simp [ch1, pCh1])
          (by rw [unifiedScaledLaunch_program_prod]; simp only [liftProd, hwritesU1, Set.mem_singleton_iff]
              rintro q rfl; exact cntCell_not_input _ _)
          (by rw [unifiedScaledLaunch_program_prod]; simp [liftProd, hreadsU1])
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; simp [liftPersistProd, hreadsP1])
        have hnxP := persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter1Reset sP.mem ⟨htc, hlg1⟩
        have hnxU := prodProgram_next_of_guard cfg.P Bool.true r ch1 k .reset u.mem hpg1
        refine ⟨u', ⟨schedU ++ [.agent p1], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro x hx a0 t0 hev
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p1
          · exact Or.inl ⟨r, ch1, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hne01 : p0 ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [ch0, pCh0, ch1, pCh1, Fin.ext_iff] at this
            refine ⟨.done, ?_, ?_, fun _ => ?_⟩
            · simp [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_prod,
                liftPersistProd, hnxP, Next.cursor]
            · change u'.pc p0 = none; simp only [u', Function.update_of_ne hne01]; exact hpcU0
            · change u'.pc p1 = none
              dsimp only [u']
              rw [Function.update_self, unifiedScaledLaunch_program_prod]
              simp only [liftProd]
              change (match (prodProgram cfg.P Bool.true r ch1 k).next .reset u.mem with
                | Next.finish => Next.finish | Next.emitGroup h t fn => Next.emitGroup h t (fun vs => (Sum.inl (fn vs) : UnifiedScaledPC cfg.twoChunks))).cursor = none
              rw [hnxU]; rfl
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hne1 : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
              intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc' => by simp only [u', Function.update_of_ne (hne1 htc')])
              (hlocOtherP _ heq) (hlocOtherU _ hne0) (fun htc' => hlocOtherU _ (hne1 htc'))⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          refine ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocOtherP _ (persistProd_ne_cta r sm p').symm))
              (sameLocal_trans' hlocC (hlocOtherU _ (prod_ne_cta r ch1 k r' p').symm))⟩
    · -- Consumer CTA segment step
      obtain ⟨⟨curC, hpcP, hpcU⟩, hlocC⟩ := hsim.consMatch r p
      rw [hpcP] at atPC
      cases curC with
      | none => simp [liftConsCurP] at atPC
      | some c =>
        cases c with
        | waiting _ _ _ => simp [liftConsCurP] at atPC
        | ready cpc =>
          simp only [liftConsCurP, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at atPC
          subst atPC
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta] at hrunP
          simp only [liftPersistCons] at hrunP
          have hsc := scaled_sound cfg.P cfg.hP cfg.twoChunks w
          have hfs := hsc.footprints (cta r p) cpc
          have hagAll : DistState.AgreesOn
              ((((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).reads sP.mem)
              sP.mem u.mem := fun q _ => congrFun hcellEq q
          obtain ⟨hreadsEq, hwritesEq, hdet⟩ := hfs.reads_determine sP.mem u.mem hagAll
            (by have ha : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).agent = cta r p := by
                  rw [scaledLaunch_program_cta]; rfl
                rw [ha]; exact hlocC)
          obtain ⟨memU', hrunU', hagW, hlocC'⟩ := hdet memP' hrunP
          have hagentC : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).agent = cta r p := by
            rw [scaledLaunch_program_cta]; rfl
          let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
            { u with
              mem := memU'
              history := u.history ++ [.segment (cta r p)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).reads u.mem)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).writes u.mem)]
              pc := Function.update u.pc (cta r p)
                ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).next (.inr cpc) u.mem).cursor) }
          have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent (cta r p)) u' := by
            refine .segment hpcU rfl (by rw [unifiedScaledLaunch_program_cta]; exact hagentC) ?_ ?_
            · intro q hq
              rw [unifiedScaledLaunch_program_cta] at hq
              simp only [liftCons, hreadsEq, hwritesEq] at hq
              have hqP : q ∈ (((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).reads sP.mem ∪
                  (((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).writes sP.mem := by
                rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta]; exact hq
              exact ⟨(haccP q hqP).1, hnoInfU q⟩
            · rw [unifiedScaledLaunch_program_cta]; exact hrunU'
          have hcellEq' : memP'.cell = memU'.cell := by
            funext q
            by_cases hq : q ∈ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes sP.mem
            · exact hagW q hq
            · rw [hfs.frame sP.mem memP' hrunP q hq, hfs.frame u.mem memU' hrunU' q (by rwa [hwritesEq]), hcellEq]
          have hWnotIn : ∀ q ∈ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes u.mem,
              ¬ IsPersistInputAddr q :=
            cta_seg_writes_not_input hv hrunU hpcU hrunU'
          have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
            have hnw : q ∉ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes sP.mem :=
              fun h => hWnotIn q (hwritesEq.symm ▸ h) hq
            rw [hfs.frame sP.mem memP' hrunP q hnw]; exact hInPres q hq
          have hlocOtherP := (scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hrunP).2.2.2.1
          have hlocOtherU := (scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hrunU').2.2.2.1
          have hnxEq : ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem =
              ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc u.mem :=
            hsc.localNext (cta r p) cpc sP.mem u.mem hagAll (by rw [hagentC]; exact hlocC)
          have hHS' := histSimStutter_append_seg1 hHS
            (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).reads u.mem)
            (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).writes u.mem)
            (RP := (((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).reads sP.mem)
            (WP := (((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).writes sP.mem)
            (backAgent_cta cfg gather r p)
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta, unifiedScaledLaunch_program_cta]
                simp [liftPersistCons, liftCons, hwritesEq])
            (by rw [unifiedScaledLaunch_program_cta]; exact hWnotIn)
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta, unifiedScaledLaunch_program_cta]
                simp [liftPersistCons, liftCons, hreadsEq])
            (by intro q hq _
                rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta] at hq
                rw [unifiedScaledLaunch_program_cta]
                simpa [liftPersistCons, liftCons, hreadsEq] using hq)
          refine ⟨u', ⟨schedU ++ [.agent (cta r p)], run_append_p hrunU (.cons hstepU (.nil _))⟩,
            hcellEq', hInPres', hpendP, hpendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitP x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro x hx a0 t0 hev
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
          · intro b hb
            by_cases hbe : b = cta r p
            · exact Or.inr ⟨r, p, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
          · intro b hb
            by_cases hbe : b = cta r p
            · exact Or.inr ⟨r, p, hbe⟩
            · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
          · intro r' sm'
            obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            exact ⟨ph', smPhaseMatch_other_update hph'
              (by simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)])
              (by simp only [u', Function.update_of_ne (prod_ne_cta r' (pCh0 cfg.twoChunks) (gather r' sm') r p)])
              (fun htc => by simp only [u', Function.update_of_ne (prod_ne_cta r' (pCh1 htc) (gather r' sm') r p)])
              (hlocOtherP _ (persistProd_ne_cta r' sm' p))
              (hlocOtherU _ (prod_ne_cta r' (pCh0 cfg.twoChunks) (gather r' sm') r p))
              (fun htc => hlocOtherU _ (prod_ne_cta r' (pCh1 htc) (gather r' sm') r p))⟩
          · intro r' p'
            by_cases heq : cta r' p' = cta r p
            · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
              have hpp : p = p' := by
                unfold cta at heq; injection heq with hc
                exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
              subst hrr; subst hpp
              refine ⟨⟨(((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem).cursor, ?_, ?_⟩,
                by rw [hagentC] at hlocC'; exact hlocC'⟩
              · simp only [Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_cta, liftPersistCons]
                cases ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem <;> rfl
              · simp only [u', Function.update_self, unifiedScaledLaunch_program_cta, liftCons, ← hnxEq]
                cases ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem <;> rfl
            · obtain ⟨⟨curC', hP', hU'⟩, hlocC2⟩ := hsim.consMatch r' p'
              refine ⟨⟨curC', by simp only [Function.update_of_ne heq]; exact hP',
                            by simp only [u', Function.update_of_ne heq]; exact hU'⟩,
                sameLocal_trans' (sameLocal_symm' (hlocOtherP _ heq)) (sameLocal_trans' hlocC2 (hlocOtherU _ heq))⟩
  | @fire a h t fn finalP vs atPC hownP fgP =>
    rcases hsim.domP a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · -- Persistent producer SM fire step
      obtain ⟨ph, hph⟩ := hsim.prodMatch r sm
      let k := gather r sm
      let ch0 := pCh0 cfg.twoChunks
      let p0 := prod cfg.P r ch0 k
      cases ph with
      | done => rw [hph.1] at atPC; cases atPC
      | s0Start => rw [hph.1] at atPC; cases atPC
      | s0AfterFirst => rw [hph.1] at atPC; cases atPC
      | s0AfterLast => rw [hph.1] at atPC; cases atPC
      | s0Reset => rw [hph.1] at atPC; cases atPC
      | s1AfterFirst => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s1AfterLast => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s1Reset => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s0WaitCnt =>
        rcases hph with ⟨hpcP, hpcU0, hlg0, hpg0, hp1F⟩
        rw [hpcP] at atPC; simp only [Option.some.injEq, Cursor.waiting.injEq] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        have hba : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        obtain ⟨finalU, fgU, hcellEq', hlocP, hlocU, hpendP', hpendU', hhistP, hhistU, hInStep⟩ :=
          fireGroup_prod_transfer (r := r) (sm := sm) (ch := ch0) (k := k)
            (ev := ((gProdCounter r 0).head.emission (persistProd r sm)).event) hcellEq hpendP hpendU
            (by intro kk qq mm ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact haccProd r ch0 k (cntCell r.val 0) rfl)
            (fun kk q mm _ => hnoInfU q)
            ⟨cntCell r.val 0, cntCell_not_input r.val 0, Or.inl rfl⟩ fgP
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { finalU with pc := Function.update u.pc p0 (some (.ready (uCounterCont vs))) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u' :=
          .fire hpcU0 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _) fgU
        have hOcc : OccSimBack cfg gather (.issued p0 ((gProdCounter r 0).head.emission p0))
            (.issued (persistProd r sm) ((gProdCounter r 0).head.emission (persistProd r sm))) := by
          refine ⟨hba, by simp [mapEmit, gProdCounter, SiteEvent.emission, hba], rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro kk q mm ha; simp [gProdCounter, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact cntCell_not_input _ _
          · intro kk q s o ha; simp [gProdCounter, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
          · intro c s o hr; simp [gProdCounter, SiteEvent.emission, Event.releaseOf?, AccessKind.writes] at hr; rcases hr with ⟨_, rfl, _⟩; decide
          · intro c s o ha; simp [gProdCounter, SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at ha; rcases ha with ⟨_, rfl, _⟩; decide
          · intro b hb; simp [gProdCounter, SiteEvent.emission, Event.bump?] at hb
          · intro c cmp n s o hw; simp [gProdCounter, SiteEvent.emission] at hw
        have hHS' := histSimStutter_append_iss hHS hOcc
        refine ⟨u', ⟨schedU ++ [.agent p0], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', fun q hq => (hInStep q hq).trans (hInPres q hq), hpendP', hpendU', ?_, ?_, ?_, ?_, ?_, ?_,
          ⟨_, by rw [hhistP, hhistU]; exact hHS'⟩⟩
        · intro x hx a0 t0 hev; rw [hhistP] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdCounter, SiteEvent.emission] at hev
        · intro x hx a0 t0 hev; rw [hhistU] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdCounter, SiteEvent.emission] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p0
          · exact Or.inl ⟨r, ch0, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hpg0' : ProdGuard 0 (finalU.mem.view p0) := by
              have hr : (u.mem.view p0).regs = (finalU.mem.view p0).regs := by simpa using congrArg BlockState.regs (hlocU p0)
              rcases hpg0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
              exact ⟨⟨hr ▸ h1a, fun d sh h => hr ▸ h1b d sh h⟩, ⟨hr ▸ h2a, fun d sh h => hr ▸ h2b d sh h⟩,
                     ⟨hr ▸ h3a, fun d sh h => hr ▸ h3b d sh h⟩⟩
            have hp1F' : ∀ htc : cfg.twoChunks = Bool.true,
                u'.pc (prod cfg.P r (pCh1 htc) k) = some (.ready (.inl .counter)) ∧
                DistState.SameLocal (prod cfg.P r (pCh1 htc) k) u'.mem (simInitU cfg gather expertOf init) := by
              intro htc
              have hne1 : prod cfg.P r (pCh1 htc) k ≠ p0 := by
                intro h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
              exact ⟨by simp only [u', Function.update_of_ne hne1]; exact (hp1F htc).1,
                sameLocal_trans' (sameLocal_symm' (hlocU _)) (hp1F htc).2⟩
            by_cases hvs : vs = [some (.of .nat 1)]
            · subst hvs
              exact ⟨.s0AfterLast, by simp [Function.update_self, pCounterCont, MemCell.of],
                by change u'.pc p0 = _; simp [u', Function.update_self, uCounterCont, MemCell.of],
                persistLoopGuard_of_sameLocal (hlocP _) hlg0, hpg0', hp1F'⟩
            · refine ⟨.s0AfterFirst, ?_, ?_, persistLoopGuard_of_sameLocal (hlocP _) hlg0, hpg0', hp1F'⟩
              · simp only [Function.update_self, pCounterCont, ↓reduceIte]
                split
                · exact False.elim (hvs rfl)
                · rfl
              · change u'.pc p0 = _; simp only [u', Function.update_self, uCounterCont]
                split
                · exact False.elim (hvs rfl)
                · rfl
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
              intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            have hne1 : ∀ htc : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc) (gather r' sm') ≠ p0 := by
              intro htc h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc => by simp only [u', Function.update_of_ne (hne1 htc)])
              (hlocP _) (hlocU _) (fun _ => hlocU _)⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          exact ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC (hlocU _))⟩
      | s0WaitBar =>
        rcases hph with ⟨hpcP, hpcU0, hlg0, hpg0, hp1F⟩
        rw [hpcP] at atPC; simp only [Option.some.injEq, Cursor.waiting.injEq] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        have hba : backAgent cfg gather p0 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        obtain ⟨finalU, fgU, hcellEq', hlocP, hlocU, hpendP', hpendU', hhistP, hhistU, hInStep⟩ :=
          fireGroup_prod_transfer (r := r) (sm := sm) (ch := ch0) (k := k)
            (ev := ((gProdBarrier r 0).head.emission (persistProd r sm)).event) hcellEq hpendP hpendU
            (by intro kk qq mm ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact haccProd r ch0 k (gemmDoneCell r.val 0) rfl)
            (fun kk q mm _ => hnoInfU q)
            ⟨gemmDoneCell r.val 0, gemmDoneCell_not_input r.val 0, Or.inr rfl⟩ fgP
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { finalU with pc := Function.update u.pc p0 (some (.ready (uBarrierCont vs))) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p0) u' :=
          .fire hpcU0 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _) fgU
        have hOcc : OccSimBack cfg gather (.issued p0 ((gProdBarrier r 0).head.emission p0))
            (.issued (persistProd r sm) ((gProdBarrier r 0).head.emission (persistProd r sm))) := by
          refine ⟨hba, by simp [mapEmit, gProdBarrier, SiteEvent.emission, hba], rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro kk q mm ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact gemmDoneCell_not_input _ _
          · intro kk q s o ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
          · intro c s o hr; simp [gProdBarrier, SiteEvent.emission, Event.releaseOf?, AccessKind.writes] at hr; rcases hr with ⟨_, rfl, _⟩; decide
          · intro c s o ha; simp [gProdBarrier, SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at ha; rcases ha with ⟨_, rfl, _⟩; decide
          · intro b hb; simp [gProdBarrier, SiteEvent.emission, Event.bump?] at hb
          · intro c cmp n s o hw; simp [gProdBarrier, SiteEvent.emission] at hw
        have hHS' := histSimStutter_append_iss hHS hOcc
        refine ⟨u', ⟨schedU ++ [.agent p0], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', fun q hq => (hInStep q hq).trans (hInPres q hq), hpendP', hpendU', ?_, ?_, ?_, ?_, ?_, ?_,
          ⟨_, by rw [hhistP, hhistU]; exact hHS'⟩⟩
        · intro x hx a0 t0 hev; rw [hhistP] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdBarrier, SiteEvent.emission] at hev
        · intro x hx a0 t0 hev; rw [hhistU] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdBarrier, SiteEvent.emission] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p0
          · exact Or.inl ⟨r, ch0, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hpg0' : ProdGuard 0 (finalU.mem.view p0) := by
              have hr : (u.mem.view p0).regs = (finalU.mem.view p0).regs := by simpa using congrArg BlockState.regs (hlocU p0)
              rcases hpg0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
              exact ⟨⟨hr ▸ h1a, fun d sh h => hr ▸ h1b d sh h⟩, ⟨hr ▸ h2a, fun d sh h => hr ▸ h2b d sh h⟩,
                     ⟨hr ▸ h3a, fun d sh h => hr ▸ h3b d sh h⟩⟩
            refine ⟨.s0Reset, by simp [Function.update_self, pBarrierCont],
              by change u'.pc p0 = _; simp [u', Function.update_self, uBarrierCont],
              persistLoopGuard_of_sameLocal (hlocP _) hlg0, hpg0', fun htc => ?_⟩
            have hne1 : prod cfg.P r (pCh1 htc) k ≠ p0 := by
              intro h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
            exact ⟨by change u'.pc (prod cfg.P r (pCh1 htc) k) = _; simp only [u', Function.update_of_ne hne1]; exact (hp1F htc).1,
              sameLocal_trans' (sameLocal_symm' (hlocU _)) (hp1F htc).2⟩
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p0 := by
              intro h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            have hne1 : ∀ htc : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc) (gather r' sm') ≠ p0 := by
              intro htc h; have := (prod_inj h).2.1; simp [pCh1, ch0, pCh0, Fin.ext_iff] at this
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc => by simp only [u', Function.update_of_ne (hne1 htc)])
              (hlocP _) (hlocU _) (fun _ => hlocU _)⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          exact ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch0 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC (hlocU _))⟩
      | s1WaitCnt =>
        rcases hph with ⟨htc, hpcP, hpcU0, hpcU1, hlg1, hpg1⟩
        rw [hpcP] at atPC; simp only [Option.some.injEq, Cursor.waiting.injEq] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        let ch1 := pCh1 htc
        let p1 := prod cfg.P r ch1 k
        have hba : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        obtain ⟨finalU, fgU, hcellEq', hlocP, hlocU, hpendP', hpendU', hhistP, hhistU, hInStep⟩ :=
          fireGroup_prod_transfer (r := r) (sm := sm) (ch := ch1) (k := k)
            (ev := ((gProdCounter r 1).head.emission (persistProd r sm)).event) hcellEq hpendP hpendU
            (by intro kk qq mm ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact haccProd r ch1 k (cntCell r.val 1) rfl)
            (fun kk q mm _ => hnoInfU q)
            ⟨cntCell r.val 1, cntCell_not_input r.val 1, Or.inl rfl⟩ fgP
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { finalU with pc := Function.update u.pc p1 (some (.ready (uCounterCont vs))) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p1) u' :=
          .fire hpcU1 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _) fgU
        have hOcc : OccSimBack cfg gather (.issued p1 ((gProdCounter r 1).head.emission p1))
            (.issued (persistProd r sm) ((gProdCounter r 1).head.emission (persistProd r sm))) := by
          refine ⟨hba, by simp [mapEmit, gProdCounter, SiteEvent.emission, hba], rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro kk q mm ha; simp [gProdCounter, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact cntCell_not_input _ _
          · intro kk q s o ha; simp [gProdCounter, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
          · intro c s o hr; simp [gProdCounter, SiteEvent.emission, Event.releaseOf?, AccessKind.writes] at hr; rcases hr with ⟨_, rfl, _⟩; decide
          · intro c s o ha; simp [gProdCounter, SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at ha; rcases ha with ⟨_, rfl, _⟩; decide
          · intro b hb; simp [gProdCounter, SiteEvent.emission, Event.bump?] at hb
          · intro c cmp n s o hw; simp [gProdCounter, SiteEvent.emission] at hw
        have hHS' := histSimStutter_append_iss hHS hOcc
        refine ⟨u', ⟨schedU ++ [.agent p1], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', fun q hq => (hInStep q hq).trans (hInPres q hq), hpendP', hpendU', ?_, ?_, ?_, ?_, ?_, ?_,
          ⟨_, by rw [hhistP, hhistU]; exact hHS'⟩⟩
        · intro x hx a0 t0 hev; rw [hhistP] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdCounter, SiteEvent.emission] at hev
        · intro x hx a0 t0 hev; rw [hhistU] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdCounter, SiteEvent.emission] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p1
          · exact Or.inl ⟨r, ch1, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hne01 : p0 ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [ch0, pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hpg1' : ProdGuard 1 (finalU.mem.view p1) := by
              have hr : (u.mem.view p1).regs = (finalU.mem.view p1).regs := by simpa using congrArg BlockState.regs (hlocU p1)
              rcases hpg1 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
              exact ⟨⟨hr ▸ h1a, fun d sh h => hr ▸ h1b d sh h⟩, ⟨hr ▸ h2a, fun d sh h => hr ▸ h2b d sh h⟩,
                     ⟨hr ▸ h3a, fun d sh h => hr ▸ h3b d sh h⟩⟩
            by_cases hvs : vs = [some (.of .nat 1)]
            · subst hvs
              exact ⟨.s1AfterLast, htc, by simp [Function.update_self, pCounterCont, MemCell.of],
                by change u'.pc p0 = none; simp only [u', Function.update_of_ne hne01]; exact hpcU0,
                by change u'.pc p1 = _; simp [u', Function.update_self, uCounterCont, MemCell.of],
                persistLoopGuard_of_sameLocal (hlocP _) hlg1, hpg1'⟩
            · refine ⟨.s1AfterFirst, htc, ?_, by change u'.pc p0 = none; simp only [u', Function.update_of_ne hne01]; exact hpcU0,
                ?_, persistLoopGuard_of_sameLocal (hlocP _) hlg1, hpg1'⟩
              · simp only [Function.update_self]
                unfold pCounterCont; simp only [Nat.one_ne_zero, ↓reduceIte]
                split
                · exact False.elim (hvs rfl)
                · rfl
              · change u'.pc p1 = _; simp only [u', Function.update_self, uCounterCont]
                split
                · exact False.elim (hvs rfl)
                · rfl
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hne1 : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
              intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc' => by simp only [u', Function.update_of_ne (hne1 htc')])
              (hlocP _) (hlocU _) (fun _ => hlocU _)⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          exact ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC (hlocU _))⟩
      | s1WaitBar =>
        rcases hph with ⟨htc, hpcP, hpcU0, hpcU1, hlg1, hpg1⟩
        rw [hpcP] at atPC; simp only [Option.some.injEq, Cursor.waiting.injEq] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        let ch1 := pCh1 htc
        let p1 := prod cfg.P r ch1 k
        have hba : backAgent cfg gather p1 = persistProd r sm := by rw [backAgent_prod]; simp [k]
        obtain ⟨finalU, fgU, hcellEq', hlocP, hlocU, hpendP', hpendU', hhistP, hhistU, hInStep⟩ :=
          fireGroup_prod_transfer (r := r) (sm := sm) (ch := ch1) (k := k)
            (ev := ((gProdBarrier r 1).head.emission (persistProd r sm)).event) hcellEq hpendP hpendU
            (by intro kk qq mm ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact haccProd r ch1 k (gemmDoneCell r.val 1) rfl)
            (fun kk q mm _ => hnoInfU q)
            ⟨gemmDoneCell r.val 1, gemmDoneCell_not_input r.val 1, Or.inr rfl⟩ fgP
        let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
          { finalU with pc := Function.update u.pc p1 (some (.ready (uBarrierCont vs))) }
        have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent p1) u' :=
          .fire hpcU1 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _) fgU
        have hOcc : OccSimBack cfg gather (.issued p1 ((gProdBarrier r 1).head.emission p1))
            (.issued (persistProd r sm) ((gProdBarrier r 1).head.emission (persistProd r sm))) := by
          refine ⟨hba, by simp [mapEmit, gProdBarrier, SiteEvent.emission, hba], rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro kk q mm ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact gemmDoneCell_not_input _ _
          · intro kk q s o ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, _, rfl, _⟩; decide
          · intro c s o hr; simp [gProdBarrier, SiteEvent.emission, Event.releaseOf?, AccessKind.writes] at hr; rcases hr with ⟨_, rfl, _⟩; decide
          · intro c s o ha; simp [gProdBarrier, SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at ha; rcases ha with ⟨_, rfl, _⟩; decide
          · intro b hb; simp [gProdBarrier, SiteEvent.emission, Event.bump?] at hb
          · intro c cmp n s o hw; simp [gProdBarrier, SiteEvent.emission] at hw
        have hHS' := histSimStutter_append_iss hHS hOcc
        refine ⟨u', ⟨schedU ++ [.agent p1], run_append_p hrunU (.cons hstepU (.nil _))⟩,
          hcellEq', fun q hq => (hInStep q hq).trans (hInPres q hq), hpendP', hpendU', ?_, ?_, ?_, ?_, ?_, ?_,
          ⟨_, by rw [hhistP, hhistU]; exact hHS'⟩⟩
        · intro x hx a0 t0 hev; rw [hhistP] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitP x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdBarrier, SiteEvent.emission] at hev
        · intro x hx a0 t0 hev; rw [hhistU] at hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsim.noInitU x hx a0 t0 hev
          · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gProdBarrier, SiteEvent.emission] at hev
        · intro b hb
          by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
        · intro b hb
          by_cases hbe : b = p1
          · exact Or.inl ⟨r, ch1, k, hbe⟩
          · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
        · intro r' sm'
          by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            have hne01 : p0 ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [ch0, pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hpg1' : ProdGuard 1 (finalU.mem.view p1) := by
              have hr : (u.mem.view p1).regs = (finalU.mem.view p1).regs := by simpa using congrArg BlockState.regs (hlocU p1)
              rcases hpg1 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
              exact ⟨⟨hr ▸ h1a, fun d sh h => hr ▸ h1b d sh h⟩, ⟨hr ▸ h2a, fun d sh h => hr ▸ h2b d sh h⟩,
                     ⟨hr ▸ h3a, fun d sh h => hr ▸ h3b d sh h⟩⟩
            exact ⟨.s1Reset, htc, by simp [Function.update_self, pBarrierCont],
              by change u'.pc p0 = none; simp only [u', Function.update_of_ne hne01]; exact hpcU0,
              by change u'.pc p1 = _; simp [u', Function.update_self, uBarrierCont],
              persistLoopGuard_of_sameLocal (hlocP _) hlg1, hpg1'⟩
          · obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            have hne0 : prod cfg.P r' (pCh0 cfg.twoChunks) (gather r' sm') ≠ p1 := by
              intro h; have := (prod_inj h).2.1; simp [pCh0, ch1, pCh1, Fin.ext_iff] at this
            have hne1 : ∀ htc' : cfg.twoChunks = Bool.true, prod cfg.P r' (pCh1 htc') (gather r' sm') ≠ p1 := by
              intro _ h; obtain ⟨rfl, _, hk'⟩ := prod_inj h; exact heq (by rw [(gather r').injective hk'])
            exact ⟨ph', smPhaseMatch_other_update hph' (Function.update_of_ne heq _ _)
              (by simp only [u', Function.update_of_ne hne0]) (fun htc' => by simp only [u', Function.update_of_ne (hne1 htc')])
              (hlocP _) (hlocU _) (fun _ => hlocU _)⟩
        · intro r' p'
          obtain ⟨⟨curC, hP, hU⟩, hlocC⟩ := hsim.consMatch r' p'
          exact ⟨⟨curC, by simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hP,
                        by simp only [u', Function.update_of_ne (prod_ne_cta r ch1 k r' p').symm]; exact hU⟩,
            sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC (hlocU _))⟩
    · -- Consumer CTA fire step
      obtain ⟨⟨curC, hpcP, hpcU⟩, hlocC⟩ := hsim.consMatch r p
      have hhvU := simInitU_validInit cfg gather expertOf hv
      obtain ⟨g, hi⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.true w hhvU hrunU
      rw [hpcP] at atPC
      cases curC with
      | none => simp [liftConsCurP] at atPC
      | some c =>
        cases c with
        | ready _ => simp [liftConsCurP] at atPC
        | waiting hC tC kC =>
          simp only [liftConsCurP, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨rfl, rfl, rfl⟩
          -- Identify `hC`, `tC = []`, and `fixedGroup` from `u`'s consumer invariant
          obtain ⟨cpc, gGrp, hfg, rfl, rfl⟩ : ∃ cpc gGrp, fixedGroup cfg.P cfg.twoChunks r p cpc = some gGrp ∧
              tC = [] ∧ hC = gGrp.head.emission (cta r p) := by
            have hpcC := hi.pcCons r p; rw [hpcU] at hpcC
            cases hcurC : g.fC.pc (cta r p) with
            | none => simp [hcurC, liftConsCur, liftConsCurU] at hpcC
            | some cur0 =>
              cases cur0 with
              | ready _ => simp [hcurC, liftConsCur, liftConsCurU] at hpcC
              | waiting h0 t0 k0 =>
                simp only [hcurC, liftConsCur, liftConsCurU, Option.some.injEq, Cursor.waiting.injEq] at hpcC
                obtain ⟨ht0, cpc, gGrp, _, hfg, hh0, _⟩ := hi.consGuardWaiting r p h0 t0 k0 hcurC
                exact ⟨cpc, gGrp, hfg, hpcC.2.1.trans ht0, hpcC.1.trans hh0⟩
          have hprops := cta_em_props hfg
          obtain ⟨finalU, fgU, hcellEq', hlocP, hlocU, hpendP', hpendU', hhistP, hhistU, hInStep⟩ :=
            fireGroup_cta_transfer hcellEq hpendP hpendU hHS.issuedTotalEq
              (fun kk q mm _ => hnoInfU q) hprops.2.1 hprops.2.2.1 fgP
          let u' : Config (UnifiedScaledPC cfg.twoChunks) :=
            { finalU with pc := Function.update u.pc (cta r p) (some (.ready (.inr (kC vs)))) }
          have hstepU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent (cta r p)) u' :=
            .fire hpcU hownP fgU
          have hOcc : OccSimBack cfg gather (.issued (cta r p) (gGrp.head.emission (cta r p)))
              (.issued (cta r p) (gGrp.head.emission (cta r p))) := by
            refine ⟨backAgent_cta cfg gather r p, ?_, hprops.1.symm, hprops.2.2.1, hprops.2.2.2.1,
              hprops.2.2.2.2.1, hprops.2.2.2.2.2.1, hprops.2.2.2.2.2.2.1, hprops.2.2.2.2.2.2.2⟩
            cases hgE : gGrp.head.emission (cta r p) with
            | mk ac ev dt =>
              have hac : ac = cta r p := by simpa [hgE] using hprops.1
              subst hac; rfl
          have hHS' := histSimStutter_append_iss hHS hOcc
          refine ⟨u', ⟨schedU ++ [.agent (cta r p)], run_append_p hrunU (.cons hstepU (.nil _))⟩,
            hcellEq', fun q hq => (hInStep q hq).trans (hInPres q hq), hpendP', hpendU', ?_, ?_, ?_, ?_, ?_, ?_,
            ⟨_, by rw [hhistP, hhistU]; exact hHS'⟩⟩
          · intro x hx a0 t0 hev; rw [hhistP] at hx
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitP x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx
              simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
              exact hprops.2.1 t0 hev.2
          · intro x hx a0 t0 hev; rw [hhistU] at hx
            rcases List.mem_append.mp hx with hx | hx
            · exact hsim.noInitU x hx a0 t0 hev
            · rw [List.mem_singleton] at hx; subst hx
              simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
              exact hprops.2.1 t0 hev.2
          · intro b hb
            by_cases hbe : b = cta r p
            · exact Or.inr ⟨r, p, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hsim.domP b hb
          · intro b hb
            by_cases hbe : b = cta r p
            · exact Or.inr ⟨r, p, hbe⟩
            · simp only [u', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
          · intro r' sm'
            obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
            exact ⟨ph', smPhaseMatch_other_update hph'
              (by simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)])
              (by simp only [u', Function.update_of_ne (prod_ne_cta r' (pCh0 cfg.twoChunks) (gather r' sm') r p)])
              (fun htc => by simp only [u', Function.update_of_ne (prod_ne_cta r' (pCh1 htc) (gather r' sm') r p)])
              (hlocP _) (hlocU _) (fun _ => hlocU _)⟩
          · intro r' p'
            by_cases heq : cta r' p' = cta r p
            · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
              have hpp : p = p' := by
                unfold cta at heq; injection heq with hc
                exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
              subst hrr; subst hpp
              exact ⟨⟨some (.ready (kC vs)), by simp [Function.update_self, liftConsCurP],
                by simp [u', Function.update_self, liftConsCurU]⟩,
                sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC (hlocU _))⟩
            · obtain ⟨⟨curC', hP', hU'⟩, hlocC2⟩ := hsim.consMatch r' p'
              exact ⟨⟨curC', by simp only [Function.update_of_ne heq]; exact hP',
                            by simp only [u', Function.update_of_ne heq]; exact hU'⟩,
                sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC2 (hlocU _))⟩

private theorem sim_run_fwd {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {w : CellWrites} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    {sched : Schedule} {sP : Config (PersistentPC cfg.twoChunks)}
    (run : Run (persistentUnifiedLaunch cfg w) ((persistentUnifiedLaunch cfg w).initial init) sched sP) :
    ∃ u, SimRel cfg gather expertOf w init sP u := by
  have go : ∀ {s1 s2 : Config (PersistentPC cfg.twoChunks)} {sc : Schedule},
      Run (persistentUnifiedLaunch cfg w) s1 sc s2 →
      (∃ u1, SimRel cfg gather expertOf w init s1 u1) →
      ∃ u2, SimRel cfg gather expertOf w init s2 u2 := by
    intro s1 s2 sc r
    induction r with
    | nil => exact id
    | cons st _ ih =>
      intro ⟨u1, h1⟩
      exact ih (sim_step_fwd hv h1 st)
  exact go run ⟨_, simRel_init cfg gather expertOf w hv⟩

/-! ### Section 4: Positive Distributed Judgment Suite (`DRF`, `¬ Fault`, `Safe`, Progress, `ImplementsAll`) -/

/-- Data-race freedom (`DRF`) for the compiled D5 persistent producer + consumer launch
starting from `gemm_done_flag_ptr = 0`, `gemm_counter = 0`, and empty producer registers,
for **arbitrary `cfg.K`** (no `BK ∣ K` divisibility hypothesis!). -/
theorem persistent_drf (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    DRF (persistentUnifiedLaunch cfg w) init := by
  intro sched sP run
  obtain ⟨u, hsim⟩ := sim_run_fwd hv run
  obtain ⟨schedU, hrunU⟩ := hsim.runU
  obtain ⟨idxMap, hHS⟩ := hsim.histSim
  have hdrfU := unifiedScaled_drf cfg.P cfg.hP cfg.twoChunks Bool.true w
    (simInitU_validInit cfg gather expertOf hv) schedU u hrunU
  exact not_dataRace_of_stutter hHS hdrfU

/-- Fault-freedom (`¬ Fault`) for the compiled D5 persistent producer + consumer launch
for **arbitrary `cfg.K`**. -/
theorem persistent_no_fault (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    ∀ sched final, Run (persistentUnifiedLaunch cfg w)
      ((persistentUnifiedLaunch cfg w).initial init) sched final →
      ¬ Fault (persistentUnifiedLaunch cfg w) final := by
  intro sched sP run hfault
  obtain ⟨u, hsim⟩ := sim_run_fwd hv run
  obtain ⟨schedU, hrunU⟩ := hsim.runU
  have hnoFU := unifiedScaled_no_fault cfg.P cfg.hP cfg.twoChunks Bool.true w
    (simInitU_validInit cfg gather expertOf hv) schedU u hrunU
  have hnoInfP : ∀ q, ¬ InFlight sP.trace q := not_inFlight_of_pending_nil hsim.noInitP
  have haccP : ∀ (r sm : Fin 2) (q : Addr), q.space = .global r.val →
      AccessibleAt RepairedSourceConsumer.isSymm (persistProd r sm) q := by
    intro r sm q hsp; simp [AccessibleAt, Accessible, hsp, persistProd, Agent.rankOf]
  have hsegAgentP : ∀ (r sm : Fin 2) (ppc : PersistProdPC),
      (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).segment (.inl ppc)).agent = persistProd r sm := by
    intro r sm ppc; simp [persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, persistProdProgramMode]
  rcases hfault with ⟨a, cur, atPC, hnostep, hbad⟩ | ⟨o, ho, _⟩
  swap
  · simp [hsim.pendP] at ho
  cases cur with
  | ready pc =>
    rcases hsim.domP a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · obtain ⟨ph, hph⟩ := hsim.prodMatch r sm
      cases ph with
      | done => rw [hph.1] at atPC; cases atPC
      | s0WaitCnt => rw [hph.1] at atPC; cases atPC
      | s0WaitBar => rw [hph.1] at atPC; cases atPC
      | s1WaitCnt => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s1WaitBar => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s0Start =>
        rw [hph.1] at atPC; cases atPC
        obtain ⟨σ', hrun1, _, hwrites1, _⟩ := persistProd_seg_run_start cfg Bool.false hv hsim.inputPres r sm
        apply hnostep ⟨_, .segment hph.1 rfl (hsegAgentP r sm .start) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq
        rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        rcases hq with hq | hq
        · exact ⟨haccP r sm q (persistProd_start_reads_space cfg Bool.false hv hsim.inputPres r sm q hq), hnoInfP q⟩
        · simp only [liftPersistProd, hwrites1, Set.mem_setOf_eq] at hq; rcases hq with ⟨j, rfl⟩
          exact ⟨haccP r sm _ rfl, hnoInfP _⟩
      | s0AfterFirst =>
        rcases hph with ⟨hpcP, _, hlg0, _, _⟩
        rw [hpcP] at atPC; cases atPC
        by_cases htcT : cfg.twoChunks = Bool.true
        · have htc : cfg.twoChunks = Bool.true := htcT
          obtain ⟨σ', hrun1, _, hwrites1, _⟩ :=
            persistProd_seg_run_iter0First_two cfg htc Bool.false hv hsim.inputPres r sm hlg0
          apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter0AfterFirst) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          rcases hq with hq | hq
          · exact ⟨haccP r sm q (persistProd_iter0First_two_reads_space cfg htc Bool.false hv hsim.inputPres r sm hlg0 q hq), hnoInfP q⟩
          · simp only [liftPersistProd, hwrites1, Set.mem_setOf_eq] at hq; rcases hq with ⟨j, rfl⟩
            exact ⟨haccP r sm _ rfl, hnoInfP _⟩
        · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
          obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
            persistProd_seg_run_iter0First_one cfg htc Bool.false r sm sP.mem hlg0
          apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter0AfterFirst) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          simp [liftPersistProd, hreads1, hwrites1] at hq
      | s0AfterLast =>
        rcases hph with ⟨hpcP, _, hlg0, _, _⟩
        rw [hpcP] at atPC; cases atPC
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ := persistProd_seg_run_iter0Last cfg Bool.false r sm sP.mem hlg0
        apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter0AfterLast) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        simp [liftPersistProd, hreads1, hwrites1] at hq
      | s0Reset =>
        rcases hph with ⟨hpcP, _, hlg0, _, _⟩
        rw [hpcP] at atPC; cases atPC
        by_cases htcT : cfg.twoChunks = Bool.true
        · have htc : cfg.twoChunks = Bool.true := htcT
          obtain ⟨σ', hrun1, _, hwrites1, _⟩ :=
            persistProd_seg_run_iter0Reset_two cfg htc Bool.false hv hsim.inputPres r sm hlg0
          apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter0Reset) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          rcases hq with hq | hq
          · exact ⟨haccP r sm q (persistProd_iter0Reset_two_reads_space cfg htc Bool.false hv hsim.inputPres r sm hlg0 q hq), hnoInfP q⟩
          · simp only [liftPersistProd, hwrites1, Set.mem_union, Set.mem_singleton_iff, Set.mem_setOf_eq] at hq
            rcases hq with rfl | ⟨j, rfl⟩
            · exact ⟨haccP r sm _ rfl, hnoInfP _⟩
            · exact ⟨haccP r sm _ rfl, hnoInfP _⟩
        · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
          obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
            persistProd_seg_run_iter0Reset_one cfg htc Bool.false r sm sP.mem hlg0
          apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter0Reset) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          simp only [liftPersistProd, hreads1, hwrites1, Set.empty_union, Set.mem_singleton_iff] at hq
          subst hq; exact ⟨haccP r sm _ rfl, hnoInfP _⟩
      | s1AfterFirst =>
        rcases hph with ⟨htc, hpcP, _, _, hlg1, _⟩
        rw [hpcP] at atPC; cases atPC
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
          persistProd_seg_run_iter1First cfg htc Bool.false r sm sP.mem hlg1
        apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter1AfterFirst) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        simp [liftPersistProd, hreads1, hwrites1] at hq
      | s1AfterLast =>
        rcases hph with ⟨htc, hpcP, _, _, hlg1, _⟩
        rw [hpcP] at atPC; cases atPC
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
          persistProd_seg_run_iter1Last cfg htc Bool.false r sm sP.mem hlg1
        apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter1AfterLast) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        simp [liftPersistProd, hreads1, hwrites1] at hq
      | s1Reset =>
        rcases hph with ⟨htc, hpcP, _, _, hlg1, _⟩
        rw [hpcP] at atPC; cases atPC
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
          persistProd_seg_run_iter1Reset cfg htc Bool.false r sm sP.mem hlg1
        apply hnostep ⟨_, .segment hpcP rfl (hsegAgentP r sm .iter1Reset) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        simp only [liftPersistProd, hreads1, hwrites1, Set.empty_union, Set.mem_singleton_iff] at hq
        subst hq; exact ⟨haccP r sm _ rfl, hnoInfP _⟩
    · -- Consumer CTA ready fault contradicts `unifiedScaled_no_fault` on `u`
      obtain ⟨⟨curC, hpcP, hpcU⟩, hlocC⟩ := hsim.consMatch r p
      rw [hpcP] at atPC
      cases curC with
      | none => simp [liftConsCurP] at atPC
      | some c => cases c with
        | waiting _ _ _ => simp [liftConsCurP] at atPC
        | ready cpc =>
          simp only [liftConsCurP, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at atPC
          subst atPC
          by_cases hstU : ∃ next, step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent (cta r p)) next
          · obtain ⟨_, hsu⟩ := hstU
            cases hsu with
            | fire hwait _ _ => rw [hpcU] at hwait; cases hwait
            | segment hpcU' hcodeU hagentU haccU hrunU' =>
              rw [hpcU] at hpcU'; cases hpcU'
              subst hcodeU
              have hsc := scaled_sound cfg.P cfg.hP cfg.twoChunks w
              have hfs := hsc.footprints (cta r p) cpc
              have hagentC : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).agent = cta r p := by
                rw [scaledLaunch_program_cta]; rfl
              rw [unifiedScaledLaunch_program_cta] at hrunU' haccU
              obtain ⟨hreadsEq, hwritesEq, hdet⟩ := hfs.reads_determine u.mem sP.mem
                (fun q _ => (congrFun hsim.cellEq q).symm) (by rw [hagentC]; exact sameLocal_symm' hlocC)
              obtain ⟨memP', hrunP', _, _⟩ := hdet _ hrunU'
              apply hnostep ⟨_, .segment hpcP rfl
                (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta]; exact hagentC) ?_
                (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta]; exact hrunP')⟩
              intro q hq
              rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta] at hq
              simp only [liftPersistCons, hreadsEq, hwritesEq] at hq
              exact ⟨(haccU q hq).1, hnoInfP q⟩
          · exact hnoFU (Or.inl ⟨cta r p, .ready (.inr cpc), hpcU, hstU, trivial⟩)
  | waiting h t fn =>
    rcases hsim.domP a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · obtain ⟨ph, hph⟩ := hsim.prodMatch r sm
      cases ph with
      | done | s0Start | s0AfterFirst | s0AfterLast | s0Reset => rw [hph.1] at atPC; cases atPC
      | s1AfterFirst | s1AfterLast | s1Reset => rcases hph with ⟨_, h1, _⟩; rw [h1] at atPC; cases atPC
      | s0WaitCnt | s0WaitBar | s1WaitCnt | s1WaitBar =>
        -- Lift to `u` where `unifiedScaled_no_fault` guarantees fire succeeds (producer ops are bumps, never blocked!), then transfer back!
        have hlift : ∃ (ch : Fin (chunkCount cfg.twoChunks)) (kU : List (Option MemCell) → UnifiedScaledPC cfg.twoChunks),
            u.pc (prod cfg.P r ch (gather r sm)) = some (.waiting (mapEmit (fun _ => prod cfg.P r ch (gather r sm)) h) [] kU) ∧
            t = [] ∧
            (h = (gProdCounter r ch.val).head.emission (persistProd r sm) ∨
             h = (gProdBarrier r ch.val).head.emission (persistProd r sm)) := by
          first
          | (rcases hph with ⟨hpcP, hpcU0, _⟩; rw [hpcP] at atPC; cases atPC
             exact ⟨pCh0 cfg.twoChunks, uCounterCont, by simpa [pCh0, mapEmit, gProdCounter, SiteEvent.emission] using hpcU0,
               rfl, Or.inl rfl⟩)
          | (rcases hph with ⟨hpcP, hpcU0, _⟩; rw [hpcP] at atPC; cases atPC
             exact ⟨pCh0 cfg.twoChunks, uBarrierCont, by simpa [pCh0, mapEmit, gProdBarrier, SiteEvent.emission] using hpcU0,
               rfl, Or.inr rfl⟩)
          | (rcases hph with ⟨htc, hpcP, _, hpcU1, _⟩; rw [hpcP] at atPC; cases atPC
             exact ⟨pCh1 htc, uCounterCont, by simpa [pCh1, mapEmit, gProdCounter, SiteEvent.emission] using hpcU1,
               rfl, Or.inl rfl⟩)
          | (rcases hph with ⟨htc, hpcP, _, hpcU1, _⟩; rw [hpcP] at atPC; cases atPC
             exact ⟨pCh1 htc, uBarrierCont, by simpa [pCh1, mapEmit, gProdBarrier, SiteEvent.emission] using hpcU1,
               rfl, Or.inr rfl⟩)
        obtain ⟨ch, kU, hpcU, rfl, hkind⟩ := hlift
        have hstU : ∃ next, step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u
            (.agent (prod cfg.P r ch (gather r sm))) next := by
          by_contra hnoU
          apply hnoFU (Or.inl ⟨prod cfg.P r ch (gather r sm), _, hpcU, hnoU, ?_⟩)
          rintro ⟨_, pre, x, post, mid, vs', heqn, hpre, _, _, hpendF | ⟨_, _, _, _, _, _, hwaitE, _, _⟩⟩
          · cases pre with
            | nil =>
              cases heqn; cases hpre
              rcases hpendF with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hsim.pendU] at ho
            | cons _ _ =>
              have hlen := congrArg List.length heqn; simp at hlen
          · cases pre with
            | nil =>
              cases heqn
              rcases hkind with rfl | rfl <;> simp [mapEmit, gProdCounter, gProdBarrier, SiteEvent.emission] at hwaitE
            | cons _ _ =>
              have hlen := congrArg List.length heqn; simp at hlen
        obtain ⟨_, hsu⟩ := hstU
        cases hsu with
        | segment hpcU' _ _ _ _ => rw [hpcU] at hpcU'; cases hpcU'
        | fire hpcU' _ fgU =>
          rw [hpcU] at hpcU'; cases hpcU'
          obtain ⟨_, _, _, hfU, _, _⟩ := fireGroup_singleton_p fgU
          have hordP : ¬ PendingFence sP.toMachine h := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hsim.pendP] at ho
          have hownP : ∀ x ∈ [h], x.actor.within (persistProd r sm) := by
            intro x hx; rw [List.mem_singleton] at hx; subst hx
            rcases hkind with rfl | rfl <;> exact agent_within_refl _
          rcases hkind with rfl | rfl
          · exact hnostep ⟨_, .fire atPC hownP (.cons
              (by intro _ _ _ ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact haccP r sm _ rfl)
              (fun _ _ _ _ => hnoInfP _) hordP (.update (persistProd r sm) _ _ _) (.nil _))⟩
          · exact hnostep ⟨_, .fire atPC hownP (.cons
              (by intro _ _ _ ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact haccP r sm _ rfl)
              (fun _ _ _ _ => hnoInfP _) hordP (.update (persistProd r sm) _ _ _) (.nil _))⟩
    · -- Consumer CTA waiting fault contradicts `unifiedScaled_no_fault` on `u`
      obtain ⟨⟨curC, hpcP, hpcU⟩, _⟩ := hsim.consMatch r p
      rw [hpcP] at atPC
      cases curC with
      | none => simp [liftConsCurP] at atPC
      | some c => cases c with
        | ready _ => simp [liftConsCurP] at atPC
        | waiting hC tC kC =>
          simp only [liftConsCurP, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨rfl, rfl, rfl⟩
          have hhvU := simInitU_validInit cfg gather expertOf hv
          obtain ⟨g, hi⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.true w hhvU hrunU
          have htNil : tC = [] := by
            have h1 := hi.pcCons r p; rw [hpcU] at h1
            cases hcurC : g.fC.pc (cta r p) with
            | none => simp [hcurC, liftConsCur, liftConsCurU] at h1
            | some cur0 =>
              cases cur0 with
              | ready _ => simp [hcurC, liftConsCur, liftConsCurU] at h1
              | waiting h0 t0 k0 =>
                simp only [hcurC, liftConsCur, liftConsCurU, Option.some.injEq, Cursor.waiting.injEq] at h1
                exact h1.2.1.trans (hi.consGuardWaiting r p h0 t0 k0 hcurC).1
          subst htNil
          obtain ⟨idxMap, hHS⟩ := hsim.histSim
          have hinitEq : (persistentUnifiedLaunch cfg w).initialCount =
              (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount := by
            funext c; cases c <;> rfl
          have hcountEq : ∀ c, sP.toMachine.count? (persistentUnifiedLaunch cfg w).initialCount c =
              u.toMachine.count? (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).initialCount c := by
            intro c; cases c with
            | word q => simp [Machine.count?, hsim.cellEq]
            | phase _ _ | rendezvous _ | delivered _ =>
              simp only [Machine.count?, Option.some.injEq]
              rw [hinitEq]
              change Counter.value _ (List.filterMap Occurrence.event? sP.history) _ =
                     Counter.value _ (List.filterMap Occurrence.event? u.history) _
              rw [hHS.issuedTotalEq, counter_value_map_agent]
          have hnoInfP' : ∀ kk q mm, (kk, q, mm) ∈ hC.event.accesses → ¬ InFlight sP.trace q :=
            fun _ q _ _ => hnoInfP q
          have hordP : ¬ PendingFence sP.toMachine hC := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hsim.pendP] at ho
          by_cases hstU : ∃ next, step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u (.agent (cta r p)) next
          · obtain ⟨_, hsu⟩ := hstU
            cases hsu with
            | segment hpcU' _ _ _ _ => rw [hpcU] at hpcU'; cases hpcU'
            | fire hpcU' hownU fgU =>
              rw [hpcU] at hpcU'; cases hpcU'
              cases fgU with
              | cons haccU _ _ hfU hrest =>
                cases hrest
                cases hfU with
                | load a q m => exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.load a q m) (.nil _))⟩
                | store a q m v => exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.store a q m v) (.nil _))⟩
                | update a q m f => exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.update a q m f) (.nil _))⟩
                | fence a m => exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.fence a m) (.nil _))⟩
                | wait a c cmp n m old hread hen =>
                  exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.wait a c cmp n m old ((hcountEq c).trans hread) hen) (.nil _))⟩
                | bump a b old hread =>
                  exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.bump a b old (fun hop => (hcountEq b.counter).trans (hread hop))) (.nil _))⟩
                | discardAdd a q n m old hread =>
                  exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.discardAdd a q n m old ((hcountEq (.word q)).trans hread)) (.nil _))⟩
                | initiate a t sz => exact hnostep ⟨_, .fire hpcP hownU (.cons haccU hnoInfP' hordP (.initiate a t sz) (.nil _))⟩
          · -- `u` is also blocked at `(cta r p)`, so `hnoFU` gives `BlockedGroup` on `u`, which transfers to `sP`!
            have hblkU : (∀ x ∈ [hC], x.actor.within (cta r p)) ∧
                BlockedGroup (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) (cta r p) u.toMachine [hC] := by
              by_contra hnotBlk
              exact hnoFU (Or.inl ⟨cta r p, .waiting hC [] (fun vs => .inr (kC vs)), hpcU, hstU, hnotBlk⟩)
            rcases hblkU with ⟨hownU, pre, x, post, mid, vs', heqn, hpre, haccU, _, hpfU | ⟨c, cmp, n, m, actual, hdata, hwaitE, hcntU, hnotHolds⟩⟩
            · cases pre with
              | nil =>
                cases heqn; cases hpre
                rcases hpfU with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hsim.pendU] at ho
              | cons _ _ => have hlen := congrArg List.length heqn; simp at hlen
            · cases pre with
              | nil =>
                cases heqn; cases hpre
                exact hbad ⟨hownU, [], hC, [], sP.toMachine, [], rfl, .nil _,
                  haccU, hnoInfP', Or.inr ⟨c, cmp, n, m, actual, hdata, hwaitE, (hcountEq c).trans hcntU, hnotHolds⟩⟩
              | cons _ _ => have hlen := congrArg List.length heqn; simp at hlen

/-- Combined safety (`Safe = SoundLaunch ∧ DRF ∧ ¬ Fault`) for `persistentUnifiedLaunch`
for **arbitrary `cfg.K`**. -/
theorem persistent_safe (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    Safe (persistentUnifiedLaunch cfg w) init :=
  ⟨persistent_sound cfg w, persistent_drf cfg w hv, persistent_no_fault cfg w hv⟩

private def smPhaseMeasure (twoChunks : Bool) : SMPhase → Nat
  | .s0Start => 12
  | .s0WaitCnt => 11
  | .s0AfterLast => 10
  | .s0WaitBar => 9
  | .s0AfterFirst => if twoChunks then 7 else 1
  | .s0Reset => if twoChunks then 7 else 1
  | .s1WaitCnt => 6
  | .s1AfterLast => 4
  | .s1WaitBar => 3
  | .s1AfterFirst => 1
  | .s1Reset => 1
  | .done => 0

private def smPhaseCursor (cfg : PersistConfig) (r sm : Fin 2) :
    SMPhase → Option (Cursor (PersistentPC cfg.twoChunks))
  | .s0Start => some (.ready (.inl .start))
  | .s0WaitCnt => some (.waiting ((gProdCounter r 0).head.emission (persistProd r sm)) [] (pCounterCont 0))
  | .s0AfterFirst => some (.ready (.inl .iter0AfterFirst))
  | .s0AfterLast => some (.ready (.inl .iter0AfterLast))
  | .s0WaitBar => some (.waiting ((gProdBarrier r 0).head.emission (persistProd r sm)) [] (pBarrierCont 0))
  | .s0Reset => some (.ready (.inl .iter0Reset))
  | .s1WaitCnt => some (.waiting ((gProdCounter r 1).head.emission (persistProd r sm)) [] (pCounterCont 1))
  | .s1AfterFirst => some (.ready (.inl .iter1AfterFirst))
  | .s1AfterLast => some (.ready (.inl .iter1AfterLast))
  | .s1WaitBar => some (.waiting ((gProdBarrier r 1).head.emission (persistProd r sm)) [] (pBarrierCont 1))
  | .s1Reset => some (.ready (.inl .iter1Reset))
  | .done => none

private theorem smPhaseMatch_pcP {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState} {r sm : Fin 2}
    {sP : Config (PersistentPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    {ph : SMPhase} (h : smPhaseMatch cfg gather expertOf init r sm sP u ph) :
    sP.pc (persistProd r sm) = smPhaseCursor cfg r sm ph := by
  cases ph with
  | s0Start | s0WaitCnt | s0AfterFirst | s0AfterLast | s0WaitBar | s0Reset | done => exact h.1
  | s1WaitCnt | s1AfterFirst | s1AfterLast | s1WaitBar | s1Reset => exact h.2.1

private theorem smPhase_unique_of_pc_eq {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState} {r sm : Fin 2}
    {s1 s2 : Config (PersistentPC cfg.twoChunks)} {u1 u2 : Config (UnifiedScaledPC cfg.twoChunks)}
    {ph1 ph2 : SMPhase}
    (h1 : smPhaseMatch cfg gather expertOf init r sm s1 u1 ph1)
    (h2 : smPhaseMatch cfg gather expertOf init r sm s2 u2 ph2)
    (hpc : s1.pc (persistProd r sm) = s2.pc (persistProd r sm)) :
    ph1 = ph2 := by
  have heq : smPhaseCursor cfg r sm ph1 = smPhaseCursor cfg r sm ph2 :=
    (smPhaseMatch_pcP h1).symm.trans (hpc.trans (smPhaseMatch_pcP h2))
  cases ph1 <;> cases ph2
  all_goals first
    | rfl
    | (simp [smPhaseCursor, gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at heq)

/-- Drain all 4 persistent producer SMs to `none` from any reachable state `sP`. -/
private theorem drain_all_persist_prods {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {w : CellWrites} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    {sP : Config (PersistentPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hsim : SimRel cfg gather expertOf w init sP u) :
    ∃ rest sP1 u1,
      Run (persistentUnifiedLaunch cfg w) sP rest sP1 ∧
      SimRel cfg gather expertOf w init sP1 u1 ∧
      (∀ r sm : Fin 2, sP1.pc (persistProd r sm) = none) ∧
      (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), u1.pc (prod cfg.P r ch k) = none) := by
  let allSMs : List (Fin 2 × Fin 2) := [(0, 0), (0, 1), (1, 0), (1, 1)]
  have hmem : ∀ r sm : Fin 2, (r, sm) ∈ allSMs := fun r sm => by fin_cases r <;> fin_cases sm <;> simp [allSMs]
  have stepOne : ∀ (s : Config (PersistentPC cfg.twoChunks)) (u0 : Config (UnifiedScaledPC cfg.twoChunks))
      (r sm : Fin 2) (ph : SMPhase),
      SimRel cfg gather expertOf w init s u0 →
      smPhaseMatch cfg gather expertOf init r sm s u0 ph →
      ph ≠ .done →
      ∃ s' u' ph',
        step (persistentUnifiedLaunch cfg w) s (.agent (persistProd r sm)) s' ∧
        SimRel cfg gather expertOf w init s' u' ∧
        smPhaseMatch cfg gather expertOf init r sm s' u' ph' ∧
        smPhaseMeasure cfg.twoChunks ph' < smPhaseMeasure cfg.twoChunks ph ∧
        (∀ r' sm' : Fin 2, (r', sm') ≠ (r, sm) →
          ∀ ph0, smPhaseMatch cfg gather expertOf init r' sm' s u0 ph0 →
            smPhaseMatch cfg gather expertOf init r' sm' s' u' ph0) := by
    intro s u0 r sm ph hs hm hne
    -- Since `persistent_no_fault` holds on any state reachable from `init` — wait: here we have `SimRel`, so
    -- every non-done producer SM step is directly enabled!
    have hnoInf : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_pending_nil hs.noInitP
    have hacc : ∀ q : Addr, q.space = .global r.val → AccessibleAt RepairedSourceConsumer.isSymm (persistProd r sm) q :=
      fun q hsp => by simp [AccessibleAt, Accessible, hsp, persistProd, Agent.rankOf]
    have hstep : ∃ s', step (persistentUnifiedLaunch cfg w) s (.agent (persistProd r sm)) s' := by
      cases ph with
      | done => exact False.elim (hne rfl)
      | s0Start =>
        obtain ⟨σ', hrun1, _, hwrites1, _⟩ := persistProd_seg_run_start cfg Bool.false hv hs.inputPres r sm
        refine ⟨_, .segment hm.1 rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        rcases hq with hq | hq
        · exact ⟨hacc q (persistProd_start_reads_space cfg Bool.false hv hs.inputPres r sm q hq), hnoInf q⟩
        · simp only [liftPersistProd, hwrites1, Set.mem_setOf_eq] at hq; rcases hq with ⟨j, rfl⟩; exact ⟨hacc _ rfl, hnoInf _⟩
      | s0AfterFirst =>
        by_cases htcT : cfg.twoChunks = Bool.true
        · have htc : cfg.twoChunks = Bool.true := htcT
          obtain ⟨σ', hrun1, _, hwrites1, _⟩ :=
            persistProd_seg_run_iter0First_two cfg htc Bool.false hv hs.inputPres r sm hm.2.2.1
          refine ⟨_, .segment hm.1 rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          rcases hq with hq | hq
          · exact ⟨hacc q (persistProd_iter0First_two_reads_space cfg htc Bool.false hv hs.inputPres r sm hm.2.2.1 q hq), hnoInf q⟩
          · simp only [liftPersistProd, hwrites1, Set.mem_setOf_eq] at hq; rcases hq with ⟨j, rfl⟩; exact ⟨hacc _ rfl, hnoInf _⟩
        · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
          obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
            persistProd_seg_run_iter0First_one cfg htc Bool.false r sm s.mem hm.2.2.1
          exact ⟨_, .segment hm.1 rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl)
            (fun q hq => by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq; simp [liftPersistProd, hreads1, hwrites1] at hq)
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
      | s0AfterLast =>
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ := persistProd_seg_run_iter0Last cfg Bool.false r sm s.mem hm.2.2.1
        exact ⟨_, .segment hm.1 rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl)
          (fun q hq => by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq; simp [liftPersistProd, hreads1, hwrites1] at hq)
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
      | s0Reset =>
        by_cases htcT : cfg.twoChunks = Bool.true
        · have htc : cfg.twoChunks = Bool.true := htcT
          obtain ⟨σ', hrun1, _, hwrites1, _⟩ :=
            persistProd_seg_run_iter0Reset_two cfg htc Bool.false hv hs.inputPres r sm hm.2.2.1
          refine ⟨_, .segment hm.1 rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          rcases hq with hq | hq
          · exact ⟨hacc q (persistProd_iter0Reset_two_reads_space cfg htc Bool.false hv hs.inputPres r sm hm.2.2.1 q hq), hnoInf q⟩
          · simp only [liftPersistProd, hwrites1, Set.mem_union, Set.mem_singleton_iff, Set.mem_setOf_eq] at hq
            rcases hq with rfl | ⟨j, rfl⟩ <;> exact ⟨hacc _ rfl, hnoInf _⟩
        · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
          obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ :=
            persistProd_seg_run_iter0Reset_one cfg htc Bool.false r sm s.mem hm.2.2.1
          refine ⟨_, .segment hm.1 rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl) ?_
            (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
          intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
          simp only [liftPersistProd, hreads1, hwrites1, Set.empty_union, Set.mem_singleton_iff] at hq
          subst hq; exact ⟨hacc _ rfl, hnoInf _⟩
      | s1AfterFirst =>
        rcases hm with ⟨htc, hpcP, _, _, hlg1, _⟩
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ := persistProd_seg_run_iter1First cfg htc Bool.false r sm s.mem hlg1
        exact ⟨_, .segment hpcP rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl)
          (fun q hq => by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq; simp [liftPersistProd, hreads1, hwrites1] at hq)
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
      | s1AfterLast =>
        rcases hm with ⟨htc, hpcP, _, _, hlg1, _⟩
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ := persistProd_seg_run_iter1Last cfg htc Bool.false r sm s.mem hlg1
        exact ⟨_, .segment hpcP rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl)
          (fun q hq => by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq; simp [liftPersistProd, hreads1, hwrites1] at hq)
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
      | s1Reset =>
        rcases hm with ⟨htc, hpcP, _, _, hlg1, _⟩
        obtain ⟨σ', hrun1, hreads1, hwrites1, _⟩ := persistProd_seg_run_iter1Reset cfg htc Bool.false r sm s.mem hlg1
        refine ⟨_, .segment hpcP rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; rfl) ?_
          (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod]; exact hrun1)⟩
        intro q hq; rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hq
        simp only [liftPersistProd, hreads1, hwrites1, Set.empty_union, Set.mem_singleton_iff] at hq
        subst hq; exact ⟨hacc _ rfl, hnoInf _⟩
      | s0WaitCnt =>
        exact ⟨_, .fire hm.1 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
          (.cons (by intro _ _ _ ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc _ rfl)
            (fun _ _ _ _ => hnoInf _) (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hs.pendP] at ho)
            (.update (persistProd r sm) _ _ _) (.nil _))⟩
      | s0WaitBar =>
        exact ⟨_, .fire hm.1 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
          (.cons (by intro _ _ _ ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc _ rfl)
            (fun _ _ _ _ => hnoInf _) (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hs.pendP] at ho)
            (.update (persistProd r sm) _ _ _) (.nil _))⟩
      | s1WaitCnt =>
        rcases hm with ⟨_, hpcP, _⟩
        exact ⟨_, .fire hpcP (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
          (.cons (by intro _ _ _ ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc _ rfl)
            (fun _ _ _ _ => hnoInf _) (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hs.pendP] at ho)
            (.update (persistProd r sm) _ _ _) (.nil _))⟩
      | s1WaitBar =>
        rcases hm with ⟨_, hpcP, _⟩
        exact ⟨_, .fire hpcP (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
          (.cons (by intro _ _ _ ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc _ rfl)
            (fun _ _ _ _ => hnoInf _) (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hs.pendP] at ho)
            (.update (persistProd r sm) _ _ _) (.nil _))⟩
    obtain ⟨s', hst⟩ := hstep
    obtain ⟨u', hs'⟩ := sim_step_fwd hv hs hst
    obtain ⟨ph', hm'⟩ := hs'.prodMatch r sm
    have hlt : smPhaseMeasure cfg.twoChunks ph' < smPhaseMeasure cfg.twoChunks ph := by
      have hpcP := smPhaseMatch_pcP hm
      have hpcP' := smPhaseMatch_pcP hm'
      cases hst with
      | @segment _ pc _ _ atPC hcode _ _ success =>
        subst hcode
        rw [hpcP] at atPC
        have hupd : smPhaseCursor cfg r sm ph' =
            (((persistentUnifiedLaunch cfg w).program (persistProd r sm)).next pc s.mem).cursor := by
          simpa [Function.update_self] using hpcP'.symm
        cases ph with
        | done | s0WaitCnt | s0WaitBar | s1WaitCnt | s1WaitBar =>
          simp [smPhaseCursor] at atPC
        | s0Start =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          have hsr := (persistProd_startReady_of_init hv hs.inputPres r sm).1
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .start s.mem hsr,
            Next.cursor, gPersistCounterMode, Bool.false_eq_true, ↓reduceIte] at hupd
          have hph' : ph' = .s0WaitCnt := by
            cases ph' <;> simp [smPhaseCursor, gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hupd ⊢
          subst hph'; simp [smPhaseMeasure]
        | s0AfterFirst =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          have hpcg : PersistPcGuard cfg sm .iter0AfterFirst (s.mem.view (persistProd r sm)) :=
            ⟨hm.2.2.1, fun _ => persistProd_tileReady_of_init hv hs.inputPres r sm⟩
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0AfterFirst s.mem hpcg,
            Next.cursor, gPersistCounterMode, Bool.false_eq_true, ↓reduceIte] at hupd
          by_cases htcT : cfg.twoChunks = Bool.true
          · simp only [htcT, ↓reduceIte] at hupd
            have hph' : ph' = .s1WaitCnt := by
              cases ph' <;> simp [smPhaseCursor, gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hupd ⊢
            subst hph'; simp [smPhaseMeasure, htcT]
          · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
            simp only [htc, Bool.false_eq_true, ↓reduceIte] at hupd
            have hph' : ph' = .done := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
            subst hph'; simp [smPhaseMeasure, htc]
        | s0AfterLast =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0AfterLast s.mem hm.2.2.1,
            Next.cursor] at hupd
          have hph' : ph' = .s0WaitBar := by
            cases ph' <;> simp [smPhaseCursor, gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hupd ⊢
          subst hph'; simp [smPhaseMeasure]
        | s0Reset =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          have hpcg : PersistPcGuard cfg sm .iter0Reset (s.mem.view (persistProd r sm)) :=
            ⟨hm.2.2.1, fun _ => persistProd_tileReady_of_init hv hs.inputPres r sm⟩
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter0Reset s.mem hpcg,
            Next.cursor, gPersistCounterMode, Bool.false_eq_true, ↓reduceIte] at hupd
          by_cases htcT : cfg.twoChunks = Bool.true
          · simp only [htcT, ↓reduceIte] at hupd
            have hph' : ph' = .s1WaitCnt := by
              cases ph' <;> simp [smPhaseCursor, gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hupd ⊢
            subst hph'; simp [smPhaseMeasure, htcT]
          · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
            simp only [htc, Bool.false_eq_true, ↓reduceIte] at hupd
            have hph' : ph' = .done := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
            subst hph'; simp [smPhaseMeasure, htc]
        | s1AfterFirst =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          rcases hm with ⟨htc, _, _, _, hlg1, _⟩
          have hpcg : PersistPcGuard cfg sm .iter1AfterFirst (s.mem.view (persistProd r sm)) := ⟨htc, hlg1⟩
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter1AfterFirst s.mem hpcg,
            Next.cursor] at hupd
          have hph' : ph' = .done := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
          subst hph'; simp [smPhaseMeasure]
        | s1AfterLast =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          rcases hm with ⟨htc, _, _, _, hlg1, _⟩
          have hpcg : PersistPcGuard cfg sm .iter1AfterLast (s.mem.view (persistProd r sm)) := ⟨htc, hlg1⟩
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter1AfterLast s.mem hpcg,
            Next.cursor] at hupd
          have hph' : ph' = .s1WaitBar := by
            cases ph' <;> simp [smPhaseCursor, gProdCounter, gProdBarrier, SiteEvent.emission, cntCell, gemmDoneCell] at hupd ⊢
          subst hph'; simp [smPhaseMeasure]
        | s1Reset =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          rcases hm with ⟨htc, _, _, _, hlg1, _⟩
          have hpcg : PersistPcGuard cfg sm .iter1Reset (s.mem.view (persistProd r sm)) := ⟨htc, hlg1⟩
          rw [persistentUnifiedLaunch, persistentLaunchMode_program_prod] at hupd
          simp only [liftPersistProd, persistProdProgramMode_next_of_guard cfg Bool.false r sm .iter1Reset s.mem hpcg,
            Next.cursor] at hupd
          have hph' : ph' = .done := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
          subst hph'; simp [smPhaseMeasure]
      | @fire _ _ _ fn _ vs atPC _ _ =>
        rw [hpcP] at atPC
        have hupd : smPhaseCursor cfg r sm ph' = some (.ready (fn vs)) := by
          simpa [Function.update_self] using hpcP'.symm
        cases ph with
        | done | s0Start | s0AfterFirst | s0AfterLast | s0Reset | s1AfterFirst | s1AfterLast | s1Reset =>
          simp [smPhaseCursor] at atPC
        | s0WaitCnt =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨_, _, rfl⟩
          by_cases hvs : vs = [some (.of .nat 1)]
          · subst hvs
            simp only [pCounterCont, MemCell.of, ↓reduceIte] at hupd
            have hph' : ph' = .s0AfterLast := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
            subst hph'; simp [smPhaseMeasure]
          · simp only [pCounterCont, ↓reduceIte] at hupd
            have hupd' : smPhaseCursor cfg r sm ph' = some (.ready (.inl .iter0AfterFirst)) := by
              split at hupd
              · exact False.elim (hvs rfl)
              · exact hupd
            have hph' : ph' = .s0AfterFirst := by cases ph' <;> simp [smPhaseCursor] at hupd' ⊢
            subst hph'; by_cases htcT : cfg.twoChunks = Bool.true <;> simp [smPhaseMeasure, htcT]
        | s0WaitBar =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨_, _, rfl⟩
          simp only [pBarrierCont, ↓reduceIte] at hupd
          have hph' : ph' = .s0Reset := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
          subst hph'; by_cases htcT : cfg.twoChunks = Bool.true <;> simp [smPhaseMeasure, htcT]
        | s1WaitCnt =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨_, _, rfl⟩
          by_cases hvs : vs = [some (.of .nat 1)]
          · subst hvs
            simp only [pCounterCont, MemCell.of, OfNat.one_ne_ofNat, ↓reduceIte] at hupd
            have hph' : ph' = .s1AfterLast := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
            subst hph'; simp [smPhaseMeasure]
          · have hfun : pCounterCont 1 vs = (.inl .iter1AfterFirst : PersistentPC cfg.twoChunks) := by
              unfold pCounterCont
              simp only [Nat.one_ne_zero, ↓reduceIte]
              split
              · exact False.elim (hvs rfl)
              · rfl
            rw [hfun] at hupd
            have hph' : ph' = .s1AfterFirst := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
            subst hph'; simp [smPhaseMeasure]
        | s1WaitBar =>
          simp only [smPhaseCursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨_, _, rfl⟩
          simp only [pBarrierCont, OfNat.one_ne_ofNat, ↓reduceIte] at hupd
          have hph' : ph' = .s1Reset := by cases ph' <;> simp [smPhaseCursor] at hupd ⊢
          subst hph'; simp [smPhaseMeasure]
    refine ⟨s', u', ph', hst, hs', hm', hlt, fun r' sm' hne' ph0 hm0 => ?_⟩
    obtain ⟨ph0', hm0'⟩ := hs'.prodMatch r' sm'
    have hpcEq : s'.pc (persistProd r' sm') = s.pc (persistProd r' sm') := by
      have hneA : persistProd r' sm' ≠ persistProd r sm := fun h => by
        obtain ⟨rfl, rfl⟩ := persistProd_inj h; exact hne' rfl
      cases hst <;> exact Function.update_of_ne hneA _ _
    have hsame : ph0' = ph0 := smPhase_unique_of_pc_eq hm0' hm0 hpcEq
    rwa [← hsame]
  -- Induction on total remaining measure across all 4 SMs
  have go : ∀ n (s : Config (PersistentPC cfg.twoChunks)) (u0 : Config (UnifiedScaledPC cfg.twoChunks))
      (phOf : Fin 2 → Fin 2 → SMPhase),
      SimRel cfg gather expertOf w init s u0 →
      (∀ r sm, smPhaseMatch cfg gather expertOf init r sm s u0 (phOf r sm)) →
      (allSMs.map fun x => smPhaseMeasure cfg.twoChunks (phOf x.1 x.2)).sum ≤ n →
      ∃ rest s1 u1,
        Run (persistentUnifiedLaunch cfg w) s rest s1 ∧
        SimRel cfg gather expertOf w init s1 u1 ∧
        (∀ r sm : Fin 2, s1.pc (persistProd r sm) = none) ∧
        (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), u1.pc (prod cfg.P r ch k) = none) := by
    intro n
    induction n with
    | zero =>
      intro s u0 phOf hs hph hle
      have hdone : ∀ r sm, phOf r sm = .done := fun r sm => by
        have hm : smPhaseMeasure cfg.twoChunks (phOf r sm) ≤
            (allSMs.map fun x => smPhaseMeasure cfg.twoChunks (phOf x.1 x.2)).sum :=
          List.le_sum_of_mem (List.mem_map.mpr ⟨(r, sm), hmem r sm, rfl⟩)
        have h0 : smPhaseMeasure cfg.twoChunks (phOf r sm) = 0 := by omega
        cases h : phOf r sm <;> simp [smPhaseMeasure, h] at h0
        · by_cases htcT : cfg.twoChunks = Bool.true <;> simp [htcT] at h0
        · by_cases htcT : cfg.twoChunks = Bool.true <;> simp [htcT] at h0
        · rfl
      refine ⟨[], s, u0, .nil _, hs, fun r sm => (by have := hph r sm; rw [hdone r sm] at this; exact this.1),
        fun r ch k => ?_⟩
      let sm := (gather r).symm k
      have hm := hph r sm; rw [hdone r sm] at hm
      have hk : gather r sm = k := Equiv.apply_symm_apply _ k
      rcases chunk_cases ch with h0 | h1
      · have hch : ch = pCh0 cfg.twoChunks := Fin.ext h0
        rw [hch, ← hk]; exact hm.2.1
      · have htc : cfg.twoChunks = Bool.true := by
          cases htc' : cfg.twoChunks
          · exfalso
            have hchLt : ch.val < chunkCount cfg.twoChunks := ch.isLt
            have hcc : chunkCount cfg.twoChunks = 1 := by simp [chunkCount, htc']
            omega
          · rfl
        have hch : ch = pCh1 htc := Fin.ext h1
        rw [hch, ← hk]; exact hm.2.2 htc
    | succ n ih =>
      intro s u0 phOf hs hph hle
      by_cases hall : ∀ r sm, phOf r sm = .done
      · refine ⟨[], s, u0, .nil _, hs, fun r sm => (by have := hph r sm; rw [hall r sm] at this; exact this.1),
          fun r ch k => ?_⟩
        let sm := (gather r).symm k
        have hm := hph r sm; rw [hall r sm] at hm
        have hk : gather r sm = k := Equiv.apply_symm_apply _ k
        rcases chunk_cases ch with h0 | h1
        · have hch : ch = pCh0 cfg.twoChunks := Fin.ext h0
          rw [hch, ← hk]; exact hm.2.1
        · have htc : cfg.twoChunks = Bool.true := by
            cases htc' : cfg.twoChunks
            · exfalso
              have hchLt : ch.val < chunkCount cfg.twoChunks := ch.isLt
              have hcc : chunkCount cfg.twoChunks = 1 := by simp [chunkCount, htc']
              omega
            · rfl
          have hch : ch = pCh1 htc := Fin.ext h1
          rw [hch, ← hk]; exact hm.2.2 htc
      · push Not at hall
        obtain ⟨r, sm, hne⟩ := hall
        obtain ⟨s', u', ph', hst, hs', hm', hlt, hother⟩ := stepOne s u0 r sm (phOf r sm) hs (hph r sm) hne
        let phOf' : Fin 2 → Fin 2 → SMPhase := fun r' sm' => if (r', sm') = (r, sm) then ph' else phOf r' sm'
        have hph' : ∀ r' sm', smPhaseMatch cfg gather expertOf init r' sm' s' u' (phOf' r' sm') := by
          intro r' sm'; dsimp only [phOf']
          split_ifs with h
          · cases h; exact hm'
          · exact hother r' sm' h (phOf r' sm') (hph r' sm')
        have hsumLt : (allSMs.map fun x => smPhaseMeasure cfg.twoChunks (phOf' x.1 x.2)).sum <
            (allSMs.map fun x => smPhaseMeasure cfg.twoChunks (phOf x.1 x.2)).sum := by
          fin_cases r <;> fin_cases sm <;> simp [allSMs, phOf'] at hlt ⊢ <;> omega
        obtain ⟨rest, s1, u1, hrun1, hs1, hp1, hu1⟩ := ih s' u' phOf' hs' hph' (by omega)
        exact ⟨.agent (persistProd r sm) :: rest, s1, u1, .cons hst hrun1, hs1, hp1, hu1⟩
  choose phOf hph using hsim.prodMatch
  exact go _ sP u phOf hsim hph (Nat.le_refl _)

/-- Lift a consumer-only completing suffix from `unifiedScaledLaunch` back to `persistentUnifiedLaunch`
when all producer SMs have finished (`pc = none`). -/
private theorem lift_cons_run_when_prods_done {cfg : PersistConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {w : CellWrites} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init)
    {sP : Config (PersistentPC cfg.twoChunks)} {u uFin : Config (UnifiedScaledPC cfg.twoChunks)}
    {restU : Schedule}
    (hsim : SimRel cfg gather expertOf w init sP u)
    (hpDone : ∀ r sm : Fin 2, sP.pc (persistProd r sm) = none)
    (huDone : ∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), u.pc (prod cfg.P r ch k) = none)
    (hrunU : Run (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w) u restU uFin)
    (hcompU : Complete uFin) :
    ∃ sPFin, Run (persistentUnifiedLaunch cfg w) sP restU sPFin ∧ Complete sPFin := by
  induction hrunU generalizing sP with
  | nil =>
    refine ⟨sP, .nil _, ?_, fun o ho => by rw [hsim.pendP] at ho; cases ho⟩
    intro a
    cases hpc : sP.pc a with
    | none => rfl
    | some _ =>
      rcases hsim.domP a (by simp [hpc]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
      · rw [hpDone r sm] at hpc; cases hpc
      · obtain ⟨⟨curC, hP, hU⟩, _⟩ := hsim.consMatch r p
        have huN := hcompU.1 (cta r p)
        rw [hU] at huN
        cases curC with
        | none => rw [hP] at hpc; cases hpc
        | some c => cases c <;> simp [liftConsCurU] at huN
  | @cons u1 chC u2 uFin rest hstU _ ih =>
    have hnoInfP : ∀ q, ¬ InFlight sP.trace q := not_inFlight_of_pending_nil hsim.noInitP
    obtain ⟨schedU0, hrunU0⟩ := hsim.runU
    obtain ⟨idxMap, hHS⟩ := hsim.histSim
    cases hstU with
    | @deliver _ _ _ _ _ out => simp [hsim.pendU] at out
    | @segment a pc seg memU' atPC hcode _ haccU hrunU' =>
      subst hcode
      rcases hsim.domU a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [huDone r ch k] at atPC; cases atPC
      · obtain ⟨⟨curC, hpcP, hpcU⟩, hlocC⟩ := hsim.consMatch r p
        rw [hpcU] at atPC
        cases curC with
        | none => simp [liftConsCurU] at atPC
        | some c => cases c with
          | waiting _ _ _ => simp [liftConsCurU] at atPC
          | ready cpc =>
            simp only [liftConsCurU, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at atPC
            subst atPC
            rw [unifiedScaledLaunch_program_cta] at hrunU' haccU
            have hsc := scaled_sound cfg.P cfg.hP cfg.twoChunks w
            have hfs := hsc.footprints (cta r p) cpc
            have hagentC : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).agent = cta r p := by
              rw [scaledLaunch_program_cta]; rfl
            obtain ⟨hreadsEq, hwritesEq, hdet⟩ := hfs.reads_determine u1.mem sP.mem
              (fun q _ => (congrFun hsim.cellEq q).symm) (by rw [hagentC]; exact sameLocal_symm' hlocC)
            obtain ⟨memP', hrunP', hagW, hlocC'⟩ := hdet memU' hrunU'
            let sP' : Config (PersistentPC cfg.twoChunks) :=
              { sP with
                mem := memP'
                history := sP.history ++ [.segment (cta r p)
                  ((((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).reads sP.mem)
                  ((((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).writes sP.mem)]
                pc := Function.update sP.pc (cta r p)
                  ((((persistentUnifiedLaunch cfg w).program (cta r p)).next (.inr cpc) sP.mem).cursor) }
            have hstepP : step (persistentUnifiedLaunch cfg w) sP (.agent (cta r p)) sP' := by
              refine .segment hpcP rfl (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta]; exact hagentC) ?_ ?_
              · intro q hq
                rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta] at hq
                simp only [liftPersistCons, hreadsEq, hwritesEq] at hq
                exact ⟨(haccU q hq).1, hnoInfP q⟩
              · rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta]; exact hrunP'
            have hcellEq' : memP'.cell = memU'.cell := by
              funext q
              by_cases hq : q ∈ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes u1.mem
              · exact (hagW q hq).symm
              · rw [hfs.frame sP.mem memP' hrunP' q (by rwa [hwritesEq]), hfs.frame u1.mem memU' hrunU' q hq, hsim.cellEq]
            have hWnotIn := cta_seg_writes_not_input hv hrunU0 hpcU hrunU'
            have hInPres' : ∀ q, IsPersistInputAddr q → memP'.cell q = init.cell q := fun q hq => by
              rw [hfs.frame sP.mem memP' hrunP' q (fun h => hWnotIn q (hwritesEq ▸ h) hq)]
              exact hsim.inputPres q hq
            have hlocOtherP := (scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hrunP').2.2.2.1
            have hlocOtherU := (scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hrunU').2.2.2.1
            have hnxEq : ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem =
                ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc u1.mem :=
              hsc.localNext (cta r p) cpc sP.mem u1.mem (fun q _ => congrFun hsim.cellEq q) (by rw [hagentC]; exact hlocC)
            have hHS' := histSimStutter_append_seg1 hHS
              (RU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).reads u1.mem)
              (WU := (((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).writes u1.mem)
              (RP := (((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).reads sP.mem)
              (WP := (((persistentUnifiedLaunch cfg w).program (cta r p)).segment (.inr cpc)).writes sP.mem)
              (backAgent_cta cfg gather r p)
              (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta, unifiedScaledLaunch_program_cta]
                  simp [liftPersistCons, liftCons, hwritesEq])
              (by rw [unifiedScaledLaunch_program_cta]; exact hWnotIn)
              (by rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta, unifiedScaledLaunch_program_cta]
                  simp [liftPersistCons, liftCons, hreadsEq])
              (by intro q hq _
                  rw [persistentUnifiedLaunch, persistentLaunchMode_program_cta] at hq
                  rw [unifiedScaledLaunch_program_cta]
                  simpa [liftPersistCons, liftCons, hreadsEq] using hq)
            let u2' : Config (UnifiedScaledPC cfg.twoChunks) :=
              { u1 with
                mem := memU'
                history := u1.history ++ [.segment (cta r p)
                  ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).reads u1.mem)
                  ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).segment (.inr cpc)).writes u1.mem)]
                pc := Function.update u1.pc (cta r p)
                  ((((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.true w).program (cta r p)).next (.inr cpc) u1.mem).cursor) }
            have hsim' : SimRel cfg gather expertOf w init sP' u2' := by
              refine ⟨⟨schedU0 ++ [.agent (cta r p)], run_append_p hrunU0 (.cons (.segment hpcU rfl
                  (by rw [unifiedScaledLaunch_program_cta]; exact hagentC)
                  (fun q hq => by rw [unifiedScaledLaunch_program_cta] at hq; exact haccU q hq)
                  (by rw [unifiedScaledLaunch_program_cta]; exact hrunU')) (.nil _))⟩,
                hcellEq', hInPres', hsim.pendP, hsim.pendU, ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, hHS'⟩⟩
              · intro x hx a0 t0 hev; rcases List.mem_append.mp hx with hx | hx
                · exact hsim.noInitP x hx a0 t0 hev
                · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
              · intro x hx a0 t0 hev; rcases List.mem_append.mp hx with hx | hx
                · exact hsim.noInitU x hx a0 t0 hev
                · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev
              · intro b hb; by_cases hbe : b = cta r p
                · exact Or.inr ⟨r, p, hbe⟩
                · simp only [sP', Function.update_of_ne hbe] at hb; exact hsim.domP b hb
              · intro b hb; by_cases hbe : b = cta r p
                · exact Or.inr ⟨r, p, hbe⟩
                · simp only [u2', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
              · intro r' sm'
                obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
                exact ⟨ph', smPhaseMatch_other_update hph'
                  (by simp only [sP', Function.update_of_ne (persistProd_ne_cta r' sm' p)])
                  (by simp only [u2', Function.update_of_ne (prod_ne_cta r' (pCh0 cfg.twoChunks) (gather r' sm') r p)])
                  (fun htc => by simp only [u2', Function.update_of_ne (prod_ne_cta r' (pCh1 htc) (gather r' sm') r p)])
                  (hlocOtherP _ (persistProd_ne_cta r' sm' p))
                  (hlocOtherU _ (prod_ne_cta r' (pCh0 cfg.twoChunks) (gather r' sm') r p))
                  (fun htc => hlocOtherU _ (prod_ne_cta r' (pCh1 htc) (gather r' sm') r p))⟩
              · intro r' p'
                by_cases heq : cta r' p' = cta r p
                · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
                  have hpp : p = p' := by
                    unfold cta at heq; injection heq with hc
                    exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
                  subst hrr; subst hpp
                  refine ⟨⟨(((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem).cursor, ?_, ?_⟩,
                    sameLocal_symm' (by rw [hagentC] at hlocC'; exact hlocC')⟩
                  · simp only [sP', Function.update_self, persistentUnifiedLaunch, persistentLaunchMode_program_cta, liftPersistCons]
                    cases ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem <;> rfl
                  · simp only [u2', Function.update_self, unifiedScaledLaunch_program_cta, liftCons, ← hnxEq]
                    cases ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc sP.mem <;> rfl
                · obtain ⟨⟨curC', hP', hU'⟩, hlocC2⟩ := hsim.consMatch r' p'
                  exact ⟨⟨curC', by simp only [sP', Function.update_of_ne heq]; exact hP',
                                by simp only [u2', Function.update_of_ne heq]; exact hU'⟩,
                    sameLocal_trans' (sameLocal_symm' (hlocOtherP _ heq)) (sameLocal_trans' hlocC2 (hlocOtherU _ heq))⟩
            obtain ⟨sPFin, hrunPFin, hcompP⟩ := ih hsim'
              (fun r' sm' => by simp only [sP', Function.update_of_ne (persistProd_ne_cta r' sm' p)]; exact hpDone r' sm')
              (fun r' ch' k' => by simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]; exact huDone r' ch' k')
              hcompU
            exact ⟨sPFin, .cons hstepP hrunPFin, hcompP⟩
    | @fire a h t fn finalU vs atPC hownU fgU =>
      rcases hsim.domU a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [huDone r ch k] at atPC; cases atPC
      · obtain ⟨⟨curC, hpcP, hpcU⟩, hlocC⟩ := hsim.consMatch r p
        rw [hpcU] at atPC
        cases curC with
        | none => simp [liftConsCurU] at atPC
        | some c => cases c with
          | ready _ => simp [liftConsCurU] at atPC
          | waiting hC tC kC =>
            simp only [liftConsCurU, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at atPC
            rcases atPC with ⟨rfl, rfl, rfl⟩
            have hhvU := simInitU_validInit cfg gather expertOf hv
            obtain ⟨g, hi⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.true w hhvU hrunU0
            obtain ⟨cpc, gGrp, hfg, rfl, rfl⟩ : ∃ cpc gGrp, fixedGroup cfg.P cfg.twoChunks r p cpc = some gGrp ∧
                tC = [] ∧ hC = gGrp.head.emission (cta r p) := by
              have hpcC := hi.pcCons r p; rw [hpcU] at hpcC
              cases hcurC : g.fC.pc (cta r p) with
              | none => simp [hcurC, liftConsCur, liftConsCurU] at hpcC
              | some cur0 =>
                cases cur0 with
                | ready _ => simp [hcurC, liftConsCur, liftConsCurU] at hpcC
                | waiting h0 t0 k0 =>
                  simp only [hcurC, liftConsCur, liftConsCurU, Option.some.injEq, Cursor.waiting.injEq] at hpcC
                  obtain ⟨ht0, cpc, gGrp, _, hfg, hh0, _⟩ := hi.consGuardWaiting r p h0 t0 k0 hcurC
                  exact ⟨cpc, gGrp, hfg, hpcC.2.1.trans ht0, hpcC.1.trans hh0⟩
            have hprops := cta_em_props hfg
            obtain ⟨finalP, fgP, hcellEq', hlocP, hlocU, hpendP', hpendU', hhistP, hhistU, hInStep⟩ :=
              fireGroup_cta_transfer_rev hsim.cellEq hsim.pendP hsim.pendU hHS.issuedTotalEq
                (fun _ q _ _ => hnoInfP q) hprops.2.1 hprops.2.2.1 fgU
            let sP' : Config (PersistentPC cfg.twoChunks) :=
              { finalP with pc := Function.update sP.pc (cta r p) (some (.ready (.inr (kC vs)))) }
            let u2' : Config (UnifiedScaledPC cfg.twoChunks) :=
              { finalU with pc := Function.update u1.pc (cta r p) (some (.ready (.inr (kC vs)))) }
            have hstepP : step (persistentUnifiedLaunch cfg w) sP (.agent (cta r p)) sP' :=
              .fire hpcP hownU fgP
            have hOcc : OccSimBack cfg gather (.issued (cta r p) (gGrp.head.emission (cta r p)))
                (.issued (cta r p) (gGrp.head.emission (cta r p))) := by
              refine ⟨backAgent_cta cfg gather r p, ?_, hprops.1.symm, hprops.2.2.1, hprops.2.2.2.1,
                hprops.2.2.2.2.1, hprops.2.2.2.2.2.1, hprops.2.2.2.2.2.2.1, hprops.2.2.2.2.2.2.2⟩
              cases hgE : gGrp.head.emission (cta r p) with
              | mk ac ev dt =>
                have hac : ac = cta r p := by simpa [hgE] using hprops.1
                subst hac; rfl
            have hHS' := histSimStutter_append_iss hHS hOcc
            have hsim' : SimRel cfg gather expertOf w init sP' u2' := by
              refine ⟨⟨schedU0 ++ [.agent (cta r p)], run_append_p hrunU0 (.cons (.fire hpcU hownU fgU) (.nil _))⟩,
                hcellEq', fun q hq => (hInStep q hq).trans (hsim.inputPres q hq), hpendP', hpendU',
                ?_, ?_, ?_, ?_, ?_, ?_, ⟨_, by rw [hhistP, hhistU]; exact hHS'⟩⟩
              · intro x hx a0 t0 hev; rw [hhistP] at hx; rcases List.mem_append.mp hx with hx | hx
                · exact hsim.noInitP x hx a0 t0 hev
                · rw [List.mem_singleton] at hx; subst hx
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
                  exact hprops.2.1 t0 hev.2
              · intro x hx a0 t0 hev; rw [hhistU] at hx; rcases List.mem_append.mp hx with hx | hx
                · exact hsim.noInitU x hx a0 t0 hev
                · rw [List.mem_singleton] at hx; subst hx
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
                  exact hprops.2.1 t0 hev.2
              · intro b hb; by_cases hbe : b = cta r p
                · exact Or.inr ⟨r, p, hbe⟩
                · simp only [sP', Function.update_of_ne hbe] at hb; exact hsim.domP b hb
              · intro b hb; by_cases hbe : b = cta r p
                · exact Or.inr ⟨r, p, hbe⟩
                · simp only [u2', Function.update_of_ne hbe] at hb; exact hsim.domU b hb
              · intro r' sm'
                obtain ⟨ph', hph'⟩ := hsim.prodMatch r' sm'
                exact ⟨ph', smPhaseMatch_other_update hph'
                  (by simp only [sP', Function.update_of_ne (persistProd_ne_cta r' sm' p)])
                  (by simp only [u2', Function.update_of_ne (prod_ne_cta r' (pCh0 cfg.twoChunks) (gather r' sm') r p)])
                  (fun htc => by simp only [u2', Function.update_of_ne (prod_ne_cta r' (pCh1 htc) (gather r' sm') r p)])
                  (hlocP _) (hlocU _) (fun _ => hlocU _)⟩
              · intro r' p'
                by_cases heq : cta r' p' = cta r p
                · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
                  have hpp : p = p' := by
                    unfold cta at heq; injection heq with hc
                    exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
                  subst hrr; subst hpp
                  exact ⟨⟨some (.ready (kC vs)), by simp [sP', Function.update_self, liftConsCurP],
                    by simp [u2', Function.update_self, liftConsCurU]⟩,
                    sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC (hlocU _))⟩
                · obtain ⟨⟨curC', hP', hU'⟩, hlocC2⟩ := hsim.consMatch r' p'
                  exact ⟨⟨curC', by simp only [sP', Function.update_of_ne heq]; exact hP',
                                by simp only [u2', Function.update_of_ne heq]; exact hU'⟩,
                    sameLocal_trans' (sameLocal_symm' (hlocP _)) (sameLocal_trans' hlocC2 (hlocU _))⟩
            obtain ⟨sPFin, hrunPFin, hcompP⟩ := ih hsim'
              (fun r' sm' => by simp only [sP', Function.update_of_ne (persistProd_ne_cta r' sm' p)]; exact hpDone r' sm')
              (fun r' ch' k' => by simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]; exact huDone r' ch' k')
              hcompU
            exact ⟨sPFin, .cons hstepP hrunPFin, hcompP⟩

/-- Deadlock-freedom / progress from every reachable prefix for `persistentUnifiedLaunch`
starting from `gemm_done_flag_ptr = 0`, `gemm_counter = 0`, and empty producer registers,
for **arbitrary `cfg.K`**. -/
theorem persistent_can_complete_from_every_prefix (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    CanCompleteFromEveryPrefix (persistentUnifiedLaunch cfg w) init := by
  intro sched sP run
  obtain ⟨u, hsim⟩ := sim_run_fwd hv run
  obtain ⟨restP, sP1, u1, hrunP, hsim1, hpDone, huDone⟩ := drain_all_persist_prods hv hsim
  obtain ⟨schedU1, hrunU1⟩ := hsim1.runU
  obtain ⟨restU, uFin, hrunC, hcompU⟩ :=
    unifiedScaled_can_complete_from_every_prefix cfg.P cfg.hP cfg.twoChunks Bool.true w
      (simInitU_validInit cfg gather expertOf hv) schedU1 u1 hrunU1
  obtain ⟨sPFin, hrunPFin, hcompP⟩ := lift_cons_run_when_prods_done hv hsim1 hpDone huDone hrunC hcompU
  exact ⟨restP ++ restU, sPFin, run_append_p hrunP hrunPFin, hcompP⟩

/-- Completing, race-free execution existence (`Completes`) for `persistentUnifiedLaunch`
for **arbitrary `cfg.K`**. -/
theorem persistent_completes (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    Completes (persistentUnifiedLaunch cfg w) init := by
  obtain ⟨rest, final, hrun, hcomp⟩ :=
    persistent_can_complete_from_every_prefix cfg w hv [] _ (Run.nil _)
  exact ⟨rest, final, hrun, hcomp, persistent_drf cfg w hv rest final hrun⟩

/-- Universal functional correctness (`ImplementsAll`) for `persistentUnifiedLaunch` against
signed S7.3 `Reference.output` of `persistExpectedInputs` for **arbitrary `cfg.K`**
(including non-divisible `¬ (cfg.BK ∣ cfg.K)`, thanks to `other=0.0` at `D5:463-464`!). -/
theorem persistent_implements_all (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    ImplementsAll (persistentUnifiedLaunch cfg w) init
      (fun f => persistPost cfg gather expertOf init f.mem) := by
  refine ⟨persistent_safe cfg w hv, fun sched finalP run hcompP => ?_⟩
  obtain ⟨u, hsim⟩ := sim_run_fwd hv run
  obtain ⟨schedU, hrunU⟩ := hsim.runU
  have hcompU : Complete u := by
    refine ⟨fun a => ?_, fun o ho => by rw [hsim.pendU] at ho; cases ho⟩
    cases hpc : u.pc a with
    | none => rfl
    | some _ =>
      rcases hsim.domU a (by simp [hpc]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · let sm := (gather r).symm k
        have hk : gather r sm = k := Equiv.apply_symm_apply _ k
        obtain ⟨ph, hph⟩ := hsim.prodMatch r sm
        have hnoneP := hcompP.1 (persistProd r sm)
        have hphDone : ph = .done := by
          cases ph with
          | done => rfl
          | s0Start | s0WaitCnt | s0AfterFirst | s0AfterLast | s0WaitBar | s0Reset =>
            rw [hph.1] at hnoneP; cases hnoneP
          | s1WaitCnt | s1AfterFirst | s1AfterLast | s1WaitBar | s1Reset =>
            rcases hph with ⟨_, h1, _⟩; rw [h1] at hnoneP; cases hnoneP
        subst hphDone
        rcases chunk_cases ch with h0 | h1
        · have hch : ch = pCh0 cfg.twoChunks := Fin.ext h0
          rw [hch, ← hk, hph.2.1] at hpc; cases hpc
        · have htc : cfg.twoChunks = Bool.true := by
            cases htc' : cfg.twoChunks
            · exfalso
              have hchLt : ch.val < chunkCount cfg.twoChunks := ch.isLt
              have hcc : chunkCount cfg.twoChunks = 1 := by simp [chunkCount, htc']
              omega
            · rfl
          have hch : ch = pCh1 htc := Fin.ext h1
          rw [hch, ← hk, hph.2.2 htc] at hpc; cases hpc
      · obtain ⟨⟨curC, hP, hU⟩, _⟩ := hsim.consMatch r p
        have hnoneP := hcompP.1 (cta r p)
        rw [hP] at hnoneP
        cases curC with
        | none => rw [hU] at hpc; cases hpc
        | some c => cases c <;> simp [liftConsCurP] at hnoneP
  have hpostU := (unifiedScaled_implements_all cfg.P cfg.hP cfg.twoChunks Bool.true w
    (simInitU_validInit cfg gather expertOf hv)).2 schedU u hrunU hcompU
  unfold persistPost unifiedScaledPost at hpostU ⊢
  rw [hsim.cellEq]
  simpa [simInitU] using hpostU

/-! ### Section 5: Three Load-Bearing Negative Controls -/

/-! #### Negative Control 1: Unclosed Back-Edge (Missing Closing `__syncthreads()`) — `SoundLaunch ∧ ¬ DRF`

In `moe_reduce_ar_fixed.py:481-485`, the unmodified persistent loop tail ends with
`if thread_idx == 0: ... atomic_add(barrier); tl.store(counter, 0)` and **no closing
`__syncthreads()`** before the next iteration. Without that closing barrier, a concurrent
next-iteration participant (`backedgeProbe`) observing `gemm_done_flag_ptr[0] == 1` can issue
`atomic_add(gemm_counter[0], 1, acq_rel, gpu)` concurrently with the elected thread's compiled
plain reset `tl.store(gemm_counter[0], 0)` → `SoundLaunch ∧ ¬ DRF`. -/

/-- Concurrent back-edge probe actor on rank `0` (disjoint from all `persistProd r sm` and `cta r p`). -/
def backedgeProbe : Agent := .thread ⟨0, [99]⟩ 0 0

inductive BackedgePC where
  | waitDone
  | bumpCnt
  | done
deriving DecidableEq

private def idSeg (a : Agent) : Segment :=
  { agent := a, run := fun σ => some σ, reads := fun _ => ∅, writes := fun _ => ∅ }

private theorem idSeg_footprintSound_probe : (idSeg backedgeProbe).FootprintSound := by
  refine ⟨fun σ σ' h _ _ => by simp [idSeg] at h; subst h; rfl,
    fun σ σ' h => by
      simp [idSeg] at h; subst h
      exact ⟨⟨σ.view backedgeProbe, (DistState.setSubView_subView σ backedgeProbe).symm⟩, fun _ _ _ => rfl⟩,
    fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' h => by
      simp [idSeg] at h; subst h; exact ⟨σ₂, rfl, (fun _ hq => by cases hq), hloc⟩⟩⟩

private def backedgeWaitEm : Emission :=
  ⟨backedgeProbe, .wait (.word (gemmDoneCell 0 0)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

private def backedgeBumpEm : Emission :=
  ⟨backedgeProbe, .bump ⟨.word (cntCell 0 0), .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

def backedgeProgram : AgentProgram BackedgePC where
  segment _ := idSeg backedgeProbe
  next
    | .waitDone, _ => .emitGroup backedgeWaitEm [] (fun _ => .bumpCnt)
    | .bumpCnt, _ => .emitGroup backedgeBumpEm [] (fun _ => .done)
    | .done, _ => .finish

private def liftBaseToBackedge {twoChunks : Bool} (p : AgentProgram (PersistentPC twoChunks)) (a : Agent) :
    AgentProgram (PersistentPC twoChunks ⊕ BackedgePC) where
  segment
    | .inl pc => p.segment pc
    | .inr _ => emptyNoneSeg a
  next
    | .inl pc, σ =>
      match p.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inl (k vs))
    | .inr _, _ => .finish

private def liftProbeToBackedge {twoChunks : Bool} (p : AgentProgram BackedgePC) (a : Agent) :
    AgentProgram (PersistentPC twoChunks ⊕ BackedgePC) where
  segment
    | .inr pc => p.segment pc
    | .inl _ => emptyNoneSeg a
  next
    | .inr pc, σ =>
      match p.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inr (k vs))
    | .inl _, _ => .finish

/-- Unclosed back-edge launch (`reach := .global`): identical compiled persistent producers and
consumers as `persistentUnifiedLaunch`, plus the unbarriered back-edge probe `backedgeProbe`. -/
def persistentUnclosedBackedgeLaunch (cfg : PersistConfig) (w : CellWrites) :
    Launch (PersistentPC cfg.twoChunks ⊕ BackedgePC) where
  start a :=
    if a = backedgeProbe then some (.inr .waitDone)
    else ((persistentUnifiedLaunch cfg w).start a).map Sum.inl
  program a :=
    if a = backedgeProbe then liftProbeToBackedge backedgeProgram backedgeProbe
    else liftBaseToBackedge ((persistentUnifiedLaunch cfg w).program a) a
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := (persistentUnifiedLaunch cfg w).roster c
  cells := w

private theorem backedgeProbe_ne_persistProd (r sm : Fin 2) : backedgeProbe ≠ persistProd r sm := by
  intro h; unfold backedgeProbe persistProd at h
  injection h with hc
  have := (List.cons.inj (congrArg Cta.pid hc)).1
  have := sm.isLt; omega

private theorem backedgeProbe_ne_cta {P : Nat} (r : Fin 2) (p : Fin P) : backedgeProbe ≠ cta r p := by
  intro h; cases h

private def BackedgeUncondInv (cfg : PersistConfig) (w : CellWrites)
    (s : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC)) : Prop :=
  (∀ x ∈ s.history,
    (∃ r sm : Fin 2, x.program? = some (persistProd r sm) ∧ x.owner = persistProd r sm) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), x.program? = some (cta r p) ∧ x.owner = cta r p) ∨
    (x.program? = some backedgeProbe ∧ x.owner = backedgeProbe)) ∧
  (∀ a, (s.pc a).isSome →
    (∃ r sm : Fin 2, a = persistProd r sm) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p) ∨
    a = backedgeProbe) ∧
  (∀ r sm : Fin 2,
    match s.pc (persistProd r sm) with
    | none => True
    | some (.ready (.inl (.inl _))) => True
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = persistProd r sm ∧
      (∃ ch : Nat,
        h = (gProdCounter r ch).head.emission (persistProd r sm) ∨
        h = (gProdBarrier r ch).head.emission (persistProd r sm)) ∧
      (∀ vs, ∃ ppc, fn vs = .inl (.inl ppc))
    | _ => False) ∧
  (∀ (r : Fin 2) (p : Fin cfg.P),
    match s.pc (cta r p) with
    | none => True
    | some (.ready (.inl (.inr pc))) => activePC p pc = Bool.true ∧ PersistArrProp cfg.P cfg.twoChunks r p s.trace pc
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup cfg.P cfg.twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, fn vs = .inl (.inr (fixedCont p pc))) ∧
        PersistArrProp cfg.P cfg.twoChunks r p s.trace pc
    | _ => False) ∧
  (match s.pc backedgeProbe with
   | none => True
   | some (.ready (.inr _)) => True
   | some (.waiting h t fn) =>
     t = [] ∧ h.actor = backedgeProbe ∧ (h = backedgeWaitEm ∨ h = backedgeBumpEm) ∧ (∀ vs, ∃ bpc, fn vs = .inr bpc)
   | _ => False) ∧
  s.pending = [] ∧
  RosterDiscipline (persistentUnclosedBackedgeLaunch cfg w) s.trace

set_option maxHeartbeats 800000 in
private theorem backedgeUncondInv_step (cfg : PersistConfig) (w : CellWrites)
    {s u : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC)} {chC : Choice}
    (hi : BackedgeUncondInv cfg w s)
    (st : step (persistentUnclosedBackedgeLaunch cfg w) s chC u) :
    BackedgeUncondInv cfg w u := by
  rcases hi with ⟨hhist, hdom, hprod, hcons, hprobe, hpend, hrost⟩
  cases st with
  | @deliver _ _ _ _ _ out => simp [hpend] at out
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    have htr : (Machine.mk mem
        (s.history ++ [.segment a
          ((((persistentUnclosedBackedgeLaunch cfg w).program a).segment pc).reads s.mem)
          ((((persistentUnclosedBackedgeLaunch cfg w).program a).segment pc).writes s.mem)])
        s.pending).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rcases hdom a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩ | rfl
    · have hcur := hprod r sm; rw [atPC] at hcur
      cases pc with
      | inr _ => exact False.elim hcur
      | inl pc0 => cases pc0 with
        | inr _ => exact False.elim hcur
        | inl ppc =>
          simp only [persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd r sm).symm,
            liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd] at success
          have hg : PersistPcGuard cfg sm ppc (s.mem.view (persistProd r sm)) := by
            by_contra hnot; simp [persistProdProgramMode, hnot] at success
          have hnx := persistProdProgramMode_next_of_guard cfg Bool.false r sm ppc s.mem hg
          refine ⟨?_, ?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
          · intro x hx; rcases List.mem_append.mp hx with hx | hx
            · exact hhist x hx
            · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, sm, rfl, rfl⟩
          · intro b hb; by_cases hbe : b = persistProd r sm
            · exact Or.inl ⟨r, sm, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
          · intro r' sm'; by_cases heq : persistProd r' sm' = persistProd r sm
            · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
              simp only [Function.update_self, persistentUnclosedBackedgeLaunch,
                if_neg (backedgeProbe_ne_persistProd r sm).symm, liftBaseToBackedge,
                persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, hnx]
              cases ppc with
              | start => exact ⟨rfl, rfl, ⟨0, Or.inl rfl⟩, fun _ => ⟨_, rfl⟩⟩
              | iter0AfterFirst | iter0Reset =>
                by_cases htcT : cfg.twoChunks = Bool.true
                · simp only [htcT, ↓reduceIte]; exact ⟨rfl, rfl, ⟨1, Or.inl rfl⟩, fun _ => ⟨_, rfl⟩⟩
                · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
                  simp only [htc, Bool.false_eq_true, ↓reduceIte]; trivial
              | iter0AfterLast => exact ⟨rfl, rfl, ⟨0, Or.inr rfl⟩, fun _ => ⟨_, rfl⟩⟩
              | iter1AfterFirst | iter1Reset => trivial
              | iter1AfterLast => exact ⟨rfl, rfl, ⟨1, Or.inr rfl⟩, fun _ => ⟨_, rfl⟩⟩
            · simp only [Function.update_of_ne heq]; exact hprod r' sm'
          · intro r' p'; simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm, htr]; exact hcons r' p'
          · simp only [Function.update_of_ne (backedgeProbe_ne_persistProd r sm)]; exact hprobe
    · have hcur := hcons r p; rw [atPC] at hcur
      cases pc with
      | inr _ => exact False.elim hcur
      | inl pc0 => cases pc0 with
        | inl _ => exact False.elim hcur
        | inr cpc =>
          rcases hcur with ⟨hact, harr⟩
          have hsuccC : (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).run s.mem = some mem := by
            simpa [persistentUnclosedBackedgeLaunch, liftBaseToBackedge, persistentUnifiedLaunch,
              persistentLaunchMode_program_cta, liftPersistCons, if_neg (backedgeProbe_ne_cta r p).symm] using success
          obtain ⟨_, hg, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) hsuccC
          have hnx := scaled_prog_next_of_guard (hP := cfg.hP) (w := w) hact hg
          refine ⟨?_, ?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
          · intro x hx; rcases List.mem_append.mp hx with hx | hx
            · exact hhist x hx
            · rw [List.mem_singleton] at hx; subst hx; exact Or.inr (Or.inl ⟨r, p, rfl, rfl⟩)
          · intro b hb; by_cases hbe : b = cta r p
            · exact Or.inr (Or.inl ⟨r, p, hbe⟩)
            · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
          · intro r' sm'; simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)]; exact hprod r' sm'
          · intro r' p'; by_cases heq : cta r' p' = cta r p
            · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
              have hpp : p = p' := by
                unfold cta at heq; injection heq with hc
                exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
              subst hrr; subst hpp
              simp only [Function.update_self, persistentUnclosedBackedgeLaunch,
                if_neg (backedgeProbe_ne_cta r p).symm, liftBaseToBackedge,
                persistentUnifiedLaunch, persistentLaunchMode_program_cta, liftPersistCons, hnx, htr]
              cases hfg : fixedGroup cfg.P cfg.twoChunks r p cpc with
              | none => simp [hfg, Next.cursor]
              | some g =>
                have hactG : (g.head.emission (cta r p)).actor = cta r p := by
                  cases cpc with
                  | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
                  | inChunk ck st =>
                    cases st with
                    | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; rfl
                    | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; rfl
                    | afterPre => by_cases hp0 : p.val = 0 <;> simp [fixedGroup, hp0, gStoreTopkS, RepairedSourceConsumer.gBumpGrid] at hfg <;> subst hfg <;> rfl
                    | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
                    | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
                simp only [hfg, Next.cursor]
                exact ⟨trivial, hactG, cpc, g, hact, hfg, rfl, fun _ => rfl,
                  by simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using harr⟩
            · simp only [Function.update_of_ne heq, htr]; exact hcons r' p'
          · simp only [Function.update_of_ne (backedgeProbe_ne_cta r p)]; exact hprobe
    · rw [atPC] at hprobe
      cases pc with
      | inl _ => exact False.elim hprobe
      | inr bpc =>
        refine ⟨?_, ?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
        · intro x hx; rcases List.mem_append.mp hx with hx | hx
          · exact hhist x hx
          · rw [List.mem_singleton] at hx; subst hx; exact Or.inr (Or.inr ⟨rfl, rfl⟩)
        · intro b hb; by_cases hbe : b = backedgeProbe
          · exact Or.inr (Or.inr hbe)
          · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
        · intro r' sm'; simp only [Function.update_of_ne (backedgeProbe_ne_persistProd r' sm').symm]; exact hprod r' sm'
        · intro r' p'; simp only [Function.update_of_ne (backedgeProbe_ne_cta r' p').symm, htr]; exact hcons r' p'
        · simp only [Function.update_self, persistentUnclosedBackedgeLaunch, ↓reduceIte, liftProbeToBackedge, backedgeProgram]
          cases bpc with
          | waitDone => exact ⟨rfl, rfl, Or.inl rfl, fun _ => ⟨.bumpCnt, rfl⟩⟩
          | bumpCnt => exact ⟨rfl, rfl, Or.inr rfl, fun _ => ⟨.done, rfl⟩⟩
          | done => trivial
  | @fire a h t fn final vs atPC _ fg =>
    rcases hdom a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩ | rfl
    · have hcur := hprod r sm; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, ⟨ch, hch⟩, hfn⟩
      obtain ⟨mem', pend', v, hf1, rfl, rfl⟩ := fireGroup_singleton_p fg
      have hEm : (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ c cmp n m, h.event ≠ .wait c cmp n m) ∧ (∀ tr, h.event ≠ .initiate tr) := by
        rcases hch with rfl | rfl
        · simp [gProdCounter, SiteEvent.emission, Event.bump?, Counter.IsBarrier]
        · simp [gProdBarrier, SiteEvent.emission, Event.bump?, Counter.IsBarrier]
      have hpend' : pend' = [] := by cases hf1 with | initiate => exact False.elim (hEm.2.2 _ rfl) | _ => exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued (persistProd r sm) h]) pend').trace =
          s.trace ++ [(persistProd r sm, h.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have harrSame : ∀ (r' : Fin 2) (p' : Fin cfg.P),
          Trace.arrivals (s.trace ++ [(persistProd r sm, h.event)]) (cta r' p') (RepairedSourceConsumer.gridBar r') =
          Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := fun r' p' => by
        rw [trace_arrivals_append_one']; simp [persistProd_ne_cta r sm p']
      refine ⟨?_, ?_, ?_, ?_, ?_, hpend', ?_⟩
      · intro x hx; rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, sm, rfl, hactA⟩
      · intro b hb; by_cases hbe : b = persistProd r sm
        · exact Or.inl ⟨r, sm, hbe⟩
        · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
      · intro r' sm'; by_cases heq : persistProd r' sm' = persistProd r sm
        · obtain ⟨rfl, rfl⟩ := persistProd_inj heq
          obtain ⟨ppc, hppc⟩ := hfn [v]; simp [Function.update_self, hppc]
        · simp only [Function.update_of_ne heq]; exact hprod r' sm'
      · intro r' p'; simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm, htr]
        have hother := hcons r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simp [hpc'] at hother ⊢
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' =>
            cases pc' with
            | inr _ => exact False.elim hother
            | inl pc0 => cases pc0 with
              | inl _ => exact False.elim hother
              | inr cpc' => exact ⟨hother.1, persistArrProp_append_left (harrSame r' p') hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', persistArrProp_append_left (harrSame r' p') hrest⟩
      · simp only [Function.update_of_ne (backedgeProbe_ne_persistProd r sm)]; exact hprobe
      · rw [htr]
        exact rosterDiscipline_append_one' hrost (fun c hc =>
          ⟨fun b hb hbc => False.elim (hEm.1 b hb (hbc ▸ hc)),
           fun cmp n m _ hev => False.elim (hEm.2.1 c cmp n m hev)⟩)
    · have hcur := hcons r p; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, cpc, g, hactPC, hfg, hEq, hk, harr⟩
      obtain ⟨mem', pend', v, hf1, rfl, rfl⟩ := fireGroup_singleton_p fg
      have hprops := cta_em_props hfg
      have hpend' : pend' = [] := by
        cases hf1 with
        | initiate => exact False.elim (hprops.2.1 _ (by rw [← hEq]))
        | _ => exact hpend
      subst hEq
      have htr : (Machine.mk mem' (s.history ++ [.issued (cta r p) (g.head.emission (cta r p))]) pend').trace =
          s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have harrUpd : ∀ (r' : Fin 2) (p' : Fin cfg.P),
          Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
            (cta r' p') (RepairedSourceConsumer.gridBar r') =
          Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') +
            if cta r p = cta r' p' ∧ (g.head.emission (cta r p)).event.bump?.map Bump.counter =
              some (RepairedSourceConsumer.gridBar r') then 1 else 0 := fun r' p' =>
        trace_arrivals_append_one' s.trace (cta r p, (g.head.emission (cta r p)).event) (cta r' p') _
      have hrosB : ∀ r0 : Fin 2, (persistentUnclosedBackedgeLaunch cfg w).roster (RepairedSourceConsumer.gridBar r0) =
          some (gridRoster cfg.P r0) := fun r0 => gridRoster_gridBar_persist cfg Bool.false w r0
      have hrost' : RosterDiscipline (persistentUnclosedBackedgeLaunch cfg w)
          (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) := by
        apply rosterDiscipline_append_one' hrost
        intro c hc
        constructor
        · intro b hb hbc
          cases cpc with
          | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              refine ⟨gridRoster cfg.P r, .atomic .gpu .release, hrosB r, gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl, ?_⟩
              rcases harr.2 with h0 | hwait
              · exact Or.inl (by simp [harr.1, h0])
              · exact Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using hwait⟩
            | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
                exact ⟨gridRoster cfg.P r, .atomic .gpu .release, hrosB r, gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl,
                  Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              exact ⟨gridRoster cfg.P r, .atomic .gpu .release, hrosB r, gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl,
                Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; simp [SiteEvent.emission, Event.bump?, gWaitGemmS] at hb
        · intro cmp n m' members hev hros
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
          | inChunk ck s' =>
            cases s' with
            | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; rw [hrosB] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold PersistArrProp at harr; rw [harr]; omega,
                     by unfold PersistArrProp at harr; rw [harr, gridRoster_length]⟩
            | afterPre =>
              by_cases hp0 : p.val = 0 <;> simp [fixedGroup, hp0, gStoreTopkS, RepairedSourceConsumer.gBumpGrid] at hfg <;>
                subst hfg <;> simp [SiteEvent.emission] at hev
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; rw [hrosB] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold PersistArrProp at harr; rw [harr]; omega,
                     by unfold PersistArrProp at harr; rw [harr, gridRoster_length]⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg
              simp [SiteEvent.emission, gWaitGemmS] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
      refine ⟨?_, ?_, ?_, ?_, ?_, hpend', by simpa [htr] using hrost'⟩
      · intro x hx; rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inr (Or.inl ⟨r, p, rfl, hactA⟩)
      · intro b hb; by_cases hbe : b = cta r p
        · exact Or.inr (Or.inl ⟨r, p, hbe⟩)
        · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
      · intro r' sm'; simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)]; exact hprod r' sm'
      · intro r' p'; rw [htr]
        by_cases heq : cta r' p' = cta r p
        · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
          have hpp : p = p' := by
            unfold cta at heq; injection heq with hc
            exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
          subst hrr; subst hpp; simp only [Function.update_self, hk]
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
            exact ⟨by simp [fixedCont, activePC], by unfold PersistArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd r p, Or.inl rfl⟩
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              exact ⟨by simp [fixedCont, activePC], by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p⟩
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              exact ⟨by simp [fixedCont, activePC],
                by unfold PersistArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd r p,
                List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
                refine ⟨by simp [fixedCont, activePC, hp0], ?_⟩
                simp only [fixedCont, hp0, PersistArrProp]
                exact ⟨by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p, List.mem_append_left _ harr.2⟩
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                exact ⟨by simp [fixedCont, hp0, activePC],
                  by simpa [fixedCont, hp0, PersistArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p⟩
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg
              exact ⟨by simpa [fixedCont, activePC] using hactPC,
                by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p, List.mem_append_left _ harr.2⟩
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              exact ⟨by simp [fixedCont, activePC], by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd r p⟩
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              unfold PersistArrProp at harr
              exact ⟨by simp [fixedCont, activePC], by simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd r p,
                List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg
              · rename_i hlt; cases hfg
                refine ⟨by simp [fixedCont, hlt, activePC], ?_⟩
                simp only [fixedCont, hlt, PersistArrProp]
                exact ⟨by simp only [SiteEvent.emission, gWaitGemmS] at harrUpd ⊢; rw [harrUpd r p]; simp [Event.bump?, harr.1]; omega,
                  Or.inr (by rw [show 2 * (ck.val + 1) * cfg.P = (2 * ck.val + 2) * cfg.P by ring]; exact List.mem_append_left _ harr.2)⟩
              · cases hfg
        · simp only [Function.update_of_ne heq]
          have harrSame : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
              (cta r' p') (RepairedSourceConsumer.gridBar r') =
              Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
            simp [harrUpd r' p', Ne.symm heq]
          have hother := hcons r' p'
          cases hpc' : s.pc (cta r' p') with
          | none => simp [hpc'] at hother ⊢
          | some cur =>
            rw [hpc'] at hother
            cases cur with
            | ready pc' =>
              cases pc' with
              | inr _ => exact False.elim hother
              | inl pc0 => cases pc0 with
                | inl _ => exact False.elim hother
                | inr cpc' => exact ⟨hother.1, persistArrProp_append_left harrSame hother.2⟩
            | waiting h' t' k' =>
              rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
              exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', persistArrProp_append_left harrSame hrest⟩
      · simp only [Function.update_of_ne (backedgeProbe_ne_cta r p)]; exact hprobe
    · -- `backedgeProbe` fire
      rw [atPC] at hprobe
      rcases hprobe with ⟨rfl, hactA, hkind, hfn⟩
      obtain ⟨mem', pend', v, hf1, rfl, rfl⟩ := fireGroup_singleton_p fg
      have hEm : (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ c, c.IsBarrier → ∀ cmp n m, h.event ≠ .wait c cmp n m) ∧ (∀ tr, h.event ≠ .initiate tr) := by
        rcases hkind with rfl | rfl
        · refine ⟨by simp [backedgeWaitEm, Event.bump?], fun c hc cmp n m hev => ?_, by simp [backedgeWaitEm]⟩
          simp [backedgeWaitEm] at hev; rcases hev with ⟨rfl, _⟩; exact hc
        · exact ⟨by simp [backedgeBumpEm, Event.bump?, Counter.IsBarrier], fun _ _ _ _ _ hev => by simp [backedgeBumpEm] at hev,
            by simp [backedgeBumpEm]⟩
      have hpend' : pend' = [] := by cases hf1 with | initiate => exact False.elim (hEm.2.2 _ rfl) | _ => exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued backedgeProbe h]) pend').trace =
          s.trace ++ [(backedgeProbe, h.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have harrSame : ∀ (r' : Fin 2) (p' : Fin cfg.P),
          Trace.arrivals (s.trace ++ [(backedgeProbe, h.event)]) (cta r' p') (RepairedSourceConsumer.gridBar r') =
          Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := fun r' p' => by
        rw [trace_arrivals_append_one']; simp [backedgeProbe_ne_cta r' p']
      refine ⟨?_, ?_, ?_, ?_, ?_, hpend', ?_⟩
      · intro x hx; rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inr (Or.inr ⟨rfl, hactA⟩)
      · intro b hb; by_cases hbe : b = backedgeProbe
        · exact Or.inr (Or.inr hbe)
        · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
      · intro r' sm'; simp only [Function.update_of_ne (backedgeProbe_ne_persistProd r' sm').symm]; exact hprod r' sm'
      · intro r' p'; simp only [Function.update_of_ne (backedgeProbe_ne_cta r' p').symm, htr]
        have hother := hcons r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simp [hpc'] at hother ⊢
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' =>
            cases pc' with
            | inr _ => exact False.elim hother
            | inl pc0 => cases pc0 with
              | inl _ => exact False.elim hother
              | inr cpc' => exact ⟨hother.1, persistArrProp_append_left (harrSame r' p') hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', persistArrProp_append_left (harrSame r' p') hrest⟩
      · obtain ⟨bpc, hbpc⟩ := hfn [v]; simp [Function.update_self, hbpc]
      · rw [htr]
        exact rosterDiscipline_append_one' hrost (fun c hc =>
          ⟨fun b hb hbc => False.elim (hEm.1 b hb (hbc ▸ hc)),
           fun cmp n m _ hev => False.elim (hEm.2.1 c hc cmp n m hev)⟩)

private theorem backedgeUncondInv_of_run (cfg : PersistConfig) (w : CellWrites) {init : DistState}
    {sched : Schedule} {f : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC)}
    (run : Run (persistentUnclosedBackedgeLaunch cfg w) ((persistentUnclosedBackedgeLaunch cfg w).initial init) sched f) :
    BackedgeUncondInv cfg w f := by
  have go : ∀ {s u : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC)} {sc : Schedule},
      Run (persistentUnclosedBackedgeLaunch cfg w) s sc u →
      BackedgeUncondInv cfg w s → BackedgeUncondInv cfg w u := by
    intro s u sc r hi
    induction r with
    | nil => exact hi
    | cons st _ ih => exact ih (backedgeUncondInv_step cfg w hi st)
  refine go run ⟨by simp [Launch.initial], ?_, ?_, ?_, ?_, rfl, ?_⟩
  · intro a ha
    by_cases hbe : a = backedgeProbe
    · exact Or.inr (Or.inr hbe)
    · have hs : ((persistentUnifiedLaunch cfg w).start a).isSome := by
        simp only [Launch.initial, persistentUnclosedBackedgeLaunch, if_neg hbe] at ha
        cases h : (persistentUnifiedLaunch cfg w).start a <;> simp [h] at ha ⊢
      rcases (persistentLaunchMode_start_iff cfg Bool.false w a).mp hs with h1 | h2
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
  · intro r sm; simp [Launch.initial, persistentUnclosedBackedgeLaunch,
      if_neg (backedgeProbe_ne_persistProd r sm).symm, persistentUnifiedLaunch, persistentLaunchMode_start_prod]
  · intro r p; simp [Launch.initial, persistentUnclosedBackedgeLaunch,
      if_neg (backedgeProbe_ne_cta r p).symm, persistentUnifiedLaunch, persistentLaunchMode_start_cta,
      activePC, PersistArrProp, Trace.arrivals, Machine.trace]
  · simp [Launch.initial, persistentUnclosedBackedgeLaunch]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

/-- Unconditional 7-field `SoundLaunch` for the unclosed back-edge negative control launch. -/
theorem persistent_unclosed_backedge_sound (cfg : PersistConfig) (w : CellWrites) :
    SoundLaunch (persistentUnclosedBackedgeLaunch cfg w) := by
  have hb := persistent_sound cfg w
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a; simp only [persistentUnclosedBackedgeLaunch]
    split_ifs with hbe
    · intro pc σ τ _ _; cases pc with | inl _ => rfl | inr bpc => cases bpc <;> rfl
    · intro pc σ τ hag hloc; cases pc with
      | inl pc0 => simp only [liftBaseToBackedge]; rw [hb.localNext a pc0 σ τ hag hloc]
      | inr _ => rfl
  · intro a pc; simp only [persistentUnclosedBackedgeLaunch]
    split_ifs with hbe
    · cases pc with | inr _ => exact idSeg_footprintSound_probe | inl _ => exact emptySeg_footprintSound _
    · cases pc with | inl pc0 => exact hb.footprints a pc0 | inr _ => exact emptySeg_footprintSound _
  · intro a c hstart hcta
    by_cases hbe : a = backedgeProbe
    · subst hbe; simp [backedgeProbe, Agent.cta?] at hcta; subst hcta; rfl
    · have hs : ((persistentUnifiedLaunch cfg w).start a).isSome := by
        simp only [persistentUnclosedBackedgeLaunch, if_neg hbe] at hstart
        cases h : (persistentUnifiedLaunch cfg w).start a <;> simp [h] at hstart ⊢
      rcases (persistentLaunchMode_start_iff cfg Bool.false w a).mp hs with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
      · simp [persistProd, Agent.cta?] at hcta; subst hcta; rfl
      · simp [cta, Agent.cta?] at hcta; subst hcta; rfl
  · intro a pc σ h t fn hnx
    simp only [persistentUnclosedBackedgeLaunch] at hnx
    split_ifs at hnx with hbe
    · subst hbe; cases pc with
      | inl _ => simp [liftProbeToBackedge] at hnx
      | inr bpc => cases bpc with
        | waitDone =>
          simp only [liftProbeToBackedge, backedgeProgram, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _⟩
        | bumpCnt =>
          simp only [liftProbeToBackedge, backedgeProgram, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, rfl, _⟩ := hnx
          exact ⟨Or.inl rfl, fun x hx => by rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _⟩
        | done => simp [liftProbeToBackedge, backedgeProgram] at hnx
    · cases pc with
      | inr _ => simp [liftBaseToBackedge] at hnx
      | inl pc0 =>
        simp only [liftBaseToBackedge] at hnx
        cases hq : ((persistentUnifiedLaunch cfg w).program a).next pc0 σ with
        | finish => simp [hq] at hnx
        | emitGroup h' t' k' =>
          simp only [hq, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, rfl, _⟩ := hnx
          exact hb.groups a pc0 σ h' t' k' hq
  · intro s sched f run x hx y hy a hxa hya
    have hi := backedgeUncondInv_of_run cfg w run
    have hxEq : x.owner = a := by
      rcases hi.1 x hx with ⟨_, _, hxp, hxo⟩ | ⟨_, _, hxp, hxo⟩ | ⟨hxp, hxo⟩ <;>
        (rw [hxp] at hxa; cases hxa; exact hxo)
    have hyEq : y.owner = a := by
      rcases hi.1 y hy with ⟨_, _, hyp, hyo⟩ | ⟨_, _, hyp, hyo⟩ | ⟨hyp, hyo⟩ <;>
        (rw [hyp] at hya; cases hya; exact hyo)
    rw [hxEq, hyEq]; exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  · intro s sched f run x hx y hy c g t hxo hyo a b hxa hyb
    have hi := backedgeUncondInv_of_run cfg w run
    have haEq : a = .thread c g t := by
      rcases hi.1 x hx with ⟨_, _, hxp, hxow⟩ | ⟨_, _, hxp, hxow⟩ | ⟨hxp, hxow⟩ <;>
        (rw [hxp] at hxa; cases hxa; exact hxow.symm.trans hxo)
    have hbEq : b = .thread c g t := by
      rcases hi.1 y hy with ⟨_, _, hyp, hyow⟩ | ⟨_, _, hyp, hyow⟩ | ⟨hyp, hyow⟩ <;>
        (rw [hyp] at hyb; cases hyb; exact hyow.symm.trans hyo)
    exact haEq.trans hbEq.symm
  · intro s sched f run
    exact (backedgeUncondInv_of_run cfg w run).2.2.2.2.2.2

private theorem hb_adjacent_iff {Q : Type} {l : Launch Q} {h : History} {p : Addr} {i : Nat}
    (hstep : HB l h p i (i + 1)) : DirectHB l h p i (i + 1) := by
  have hlt_of_hb : ∀ a b, HB l h p a b → a < b := by
    intro a b hab
    induction hab with
    | single d => rcases d with ⟨_, _, _, _, hlt, _⟩; exact hlt
    | tail _ d ih => rcases d with ⟨_, _, _, _, hlt, _⟩; exact Nat.lt_trans ih hlt
  cases hstep with
  | single d => exact d
  | tail hab d =>
    have h1 := hlt_of_hb _ _ hab
    rcases d with ⟨_, _, _, _, h2, _⟩
    omega

private theorem atomicAdd_nat_apply (n : Nat) :
    VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1) (.of .nat n) = .of .nat (n + 1) := by
  simp [VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply, BlockState.writeMemTyped,
    BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped,
    MemCell.readAs, MemCell.of, NumericDType.add]

/-- Negative Control 1 (`¬ DRF` on `persistentUnclosedBackedgeLaunch`):
without a closing `__syncthreads()`, `backedgeProbe`'s next-iteration `atomic_add` on
`gemm_counter[0]` races directly with SM `(0, 1)`'s compiled plain `tl.store(gemm_counter[0], 0)`. -/
theorem persistent_unclosed_backedge_not_drf (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    ¬ DRF (persistentUnclosedBackedgeLaunch cfg w) init := by
  intro hdrf
  let L := persistentUnclosedBackedgeLaunch cfg w
  let s0 := L.initial init
  have hacc0 : ∀ (a : Agent) (q : Addr), a.rankOf = 0 → q.space = .global 0 →
      AccessibleAt RepairedSourceConsumer.isSymm a q := fun a q ha hq => by simp [AccessibleAt, Accessible, ha, hq]
  have hIn0 : ∀ q, IsPersistInputAddr q → s0.mem.cell q = init.cell q := fun _ _ => rfl
  -- Step 1: SM (0, 0) `.start` segment
  obtain ⟨m1, hrun1, hreads1, hwrites1, hlg00_1, _, hfr1, hloc1, _⟩ :=
    persistProd_seg_run_start cfg Bool.false hv hIn0 0 0
  let s1 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { s0 with mem := m1
              history := s0.history ++ [.segment (persistProd 0 0)
                (((L.program (persistProd 0 0)).segment (.inl (.inl .start))).reads s0.mem)
                (((L.program (persistProd 0 0)).segment (.inl (.inl .start))).writes s0.mem)]
              pc := Function.update s0.pc (persistProd 0 0)
                (((L.program (persistProd 0 0)).next (.inl (.inl .start)) s0.mem).cursor) }
  have hst1 : step L s0 (.agent (persistProd 0 0)) s1 := by
    refine .segment (by simp [s0, Launch.initial, L, persistentUnclosedBackedgeLaunch,
        if_neg (backedgeProbe_ne_persistProd 0 0).symm, persistentUnifiedLaunch, persistentLaunchMode_start_prod])
      rfl (by simp [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 0).symm,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, persistProdProgramMode])
      ?_ (by simp only [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 0).symm,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun1)
    intro q hq
    refine ⟨?_, not_inFlight_of_pending_nil (by simp [s0, Launch.initial]) q⟩
    simp only [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 0).symm,
      liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd] at hq
    rcases hq with hq | hq
    · exact hacc0 _ q rfl (persistProd_start_reads_space cfg Bool.false hv hIn0 0 0 q hq)
    · rw [hwrites1] at hq; rcases hq with ⟨j, rfl⟩; exact hacc0 _ _ rfl rfl
  have hIn1 : ∀ q, IsPersistInputAddr q → s1.mem.cell q = init.cell q := fun q hq => by
    rw [hfr1 q (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks 0 (gather 0 0).val j.val (heq ▸ hq))]; rfl
  have hcnt1 : s1.mem.cell (cntCell 0 0) = .of .nat 0 := by
    rw [hfr1 _ (fun j h => by simp [cntCell, gemmCell] at h)]
    exact hv.2.2.2.1 0 (pCh0 cfg.twoChunks)
  have hgd1 : s1.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [hfr1 _ (fun j h => by simp [gemmDoneCell, gemmCell] at h)]
    exact hv.2.2.2.2.1 0 (pCh0 cfg.twoChunks)
  -- Step 2: SM (0, 0) fire `cntCell 0 0` (`0 -> 1`)
  have hpc1_00 : s1.pc (persistProd 0 0) = some (.waiting ((gProdCounter 0 0).head.emission (persistProd 0 0)) []
      (fun vs => .inl (pCounterCont 0 vs))) := by
    have hnx := persistProdProgramMode_next_of_guard cfg Bool.false 0 0 .start s0.mem
      (persistProd_startReady_of_init hv hIn0 0 0).1
    simp [s1, Function.update_self, L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 0).symm,
      liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, hnx, Next.cursor,
      gPersistCounterMode, pCounterCont]
  let m2 := w.put m1 (cntCell 0 0) (.of .nat 1)
  let s2 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { mem := m2
      history := s1.history ++ [.issued (persistProd 0 0) ((gProdCounter 0 0).head.emission (persistProd 0 0))]
      pending := []
      pc := Function.update s1.pc (persistProd 0 0) (some (.ready (.inl (.inl .iter0AfterFirst)))) }
  have hst2 : step L s1 (.agent (persistProd 0 0)) s2 := by
    have hf2 : Fire L s1.toMachine ((gProdCounter 0 0).head.emission (persistProd 0 0))
        m2 [] (some (.of .nat 0)) := by
      have hL : L.cells = w := rfl
      have hm1 : s1.toMachine.mem.cell (cntCell 0 0) = .of .nat 0 := hcnt1
      have hp1 : s1.toMachine.pending = [] := rfl
      simpa [gProdCounter, SiteEvent.emission, VeriTile.Dist.Frontend.TritonDist.AtomicOp.toValue,
        hm1, hp1, atomicAdd_nat_apply, m2, hL] using
        Fire.update (l := L) (s := s1.toMachine) (persistProd 0 0) (cntCell 0 0)
          (.atomic .gpu .acqRel) (VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1))
    refine .fire hpc1_00 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s1, s0, Launch.initial, Occurrence.event?]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s1, s0, Launch.initial] at ho)
        hf2 (.nil _))
  have hIn2 : ∀ q, IsPersistInputAddr q → s2.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m1 (cntCell 0 0) q _ (fun heq => cntCell_not_input 0 0 (heq ▸ hq))]; exact hIn1 q hq
  have hcnt2 : s2.mem.cell (cntCell 0 0) = .of .nat 1 := w.read_same m1 (cntCell 0 0) (.of .nat 1)
  have hgd2 : s2.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [w.read_other m1 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [cntCell, gemmDoneCell])]; exact hgd1
  -- Step 3: SM (0, 1) `.start` segment
  have hpc2_01 : s2.pc (persistProd 0 1) = some (.ready (.inl (.inl .start))) := by
    have hne : persistProd 0 1 ≠ persistProd 0 0 := fun h => by have := (persistProd_inj h).2; cases this
    simp [s2, s1, Function.update_of_ne hne, s0, Launch.initial, L, persistentUnclosedBackedgeLaunch,
      if_neg (backedgeProbe_ne_persistProd 0 1).symm, persistentUnifiedLaunch, persistentLaunchMode_start_prod]
  obtain ⟨m3, hrun3, hreads3, hwrites3, hlg01_3, _, hfr3, _, _⟩ :=
    persistProd_seg_run_start cfg Bool.false hv hIn2 0 1
  let s3 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { s2 with mem := m3
              history := s2.history ++ [.segment (persistProd 0 1)
                (((L.program (persistProd 0 1)).segment (.inl (.inl .start))).reads s2.mem)
                (((L.program (persistProd 0 1)).segment (.inl (.inl .start))).writes s2.mem)]
              pc := Function.update s2.pc (persistProd 0 1)
                (((L.program (persistProd 0 1)).next (.inl (.inl .start)) s2.mem).cursor) }
  have hst3 : step L s2 (.agent (persistProd 0 1)) s3 := by
    refine .segment hpc2_01 rfl (by simp [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, persistProdProgramMode])
      ?_ (by simp only [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun3)
    intro q hq
    refine ⟨?_, not_inFlight_of_pending_nil (by simp [s2, s1, s0, Launch.initial, Occurrence.event?, gProdCounter, SiteEvent.emission]) q⟩
    simp only [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
      liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd] at hq
    rcases hq with hq | hq
    · exact hacc0 _ q rfl (persistProd_start_reads_space cfg Bool.false hv hIn2 0 1 q hq)
    · rw [hwrites3] at hq; rcases hq with ⟨j, rfl⟩; exact hacc0 _ _ rfl rfl
  have hIn3 : ∀ q, IsPersistInputAddr q → s3.mem.cell q = init.cell q := fun q hq => by
    rw [hfr3 q (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks 0 (gather 0 1).val j.val (heq ▸ hq))]; exact hIn2 q hq
  have hcnt3 : s3.mem.cell (cntCell 0 0) = .of .nat 1 := by
    rw [hfr3 _ (fun j h => by simp [cntCell, gemmCell] at h)]; exact hcnt2
  have hgd3 : s3.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [hfr3 _ (fun j h => by simp [gemmDoneCell, gemmCell] at h)]; exact hgd2
  -- Step 4: SM (0, 1) fire `cntCell 0 0` (`1 -> 2`, goes to `.iter0AfterLast`)
  have hpc3_01 : s3.pc (persistProd 0 1) = some (.waiting ((gProdCounter 0 0).head.emission (persistProd 0 1)) []
      (fun vs => .inl (pCounterCont 0 vs))) := by
    have hnx := persistProdProgramMode_next_of_guard cfg Bool.false 0 1 .start s2.mem
      (persistProd_startReady_of_init hv hIn2 0 1).1
    simp [s3, Function.update_self, L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
      liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, hnx, Next.cursor,
      gPersistCounterMode, pCounterCont]
  let m4 := w.put m3 (cntCell 0 0) (.of .nat 2)
  let s4 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { mem := m4
      history := s3.history ++ [.issued (persistProd 0 1) ((gProdCounter 0 0).head.emission (persistProd 0 1))]
      pending := []
      pc := Function.update s3.pc (persistProd 0 1) (some (.ready (.inl (.inl .iter0AfterLast)))) }
  have hst4 : step L s3 (.agent (persistProd 0 1)) s4 := by
    have hf4 : Fire L s3.toMachine ((gProdCounter 0 0).head.emission (persistProd 0 1))
        m4 [] (some (.of .nat 1)) := by
      have hL : L.cells = w := rfl
      have hm3 : s3.toMachine.mem.cell (cntCell 0 0) = .of .nat 1 := hcnt3
      have hp3 : s3.toMachine.pending = [] := rfl
      simpa [gProdCounter, SiteEvent.emission, VeriTile.Dist.Frontend.TritonDist.AtomicOp.toValue,
        hm3, hp3, atomicAdd_nat_apply, m4, hL] using
        Fire.update (l := L) (s := s3.toMachine) (persistProd 0 1) (cntCell 0 0)
          (.atomic .gpu .acqRel) (VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1))
    refine .fire hpc3_01 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [gProdCounter, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s3, s2, s1, s0, Launch.initial, Occurrence.event?, gProdCounter, SiteEvent.emission]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s3, s2] at ho)
        hf4 (.nil _))
  have hlg01_4 : PersistLoopGuard cfg 0 (s4.mem.view (persistProd 0 1)) :=
    persistLoopGuard_of_sameLocal (w.local_frame m3 (cntCell 0 0) (.of .nat 2) (persistProd 0 1)) hlg01_3
  have hIn4 : ∀ q, IsPersistInputAddr q → s4.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m3 (cntCell 0 0) q _ (fun heq => cntCell_not_input 0 0 (heq ▸ hq))]; exact hIn3 q hq
  have hcnt4 : s4.mem.cell (cntCell 0 0) = .of .nat 2 := w.read_same m3 (cntCell 0 0) (.of .nat 2)
  have hgd4 : s4.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [w.read_other m3 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [cntCell, gemmDoneCell])]; exact hgd3
  -- Step 5: SM (0, 1) `.iter0AfterLast` segment
  obtain ⟨m5, hrun5, hreads5, hwrites5, hlg01_5, hcell5, _, _⟩ :=
    persistProd_seg_run_iter0Last cfg Bool.false 0 1 s4.mem hlg01_4
  let s5 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { s4 with mem := m5
              history := s4.history ++ [.segment (persistProd 0 1)
                (((L.program (persistProd 0 1)).segment (.inl (.inl .iter0AfterLast))).reads s4.mem)
                (((L.program (persistProd 0 1)).segment (.inl (.inl .iter0AfterLast))).writes s4.mem)]
              pc := Function.update s4.pc (persistProd 0 1)
                (((L.program (persistProd 0 1)).next (.inl (.inl .iter0AfterLast)) s4.mem).cursor) }
  have hst5 : step L s4 (.agent (persistProd 0 1)) s5 := by
    refine .segment (by simp [s4]) rfl (by simp [L, persistentUnclosedBackedgeLaunch,
        if_neg (backedgeProbe_ne_persistProd 0 1).symm, liftBaseToBackedge, persistentUnifiedLaunch,
        persistentLaunchMode_program_prod, liftPersistProd, persistProdProgramMode])
      (fun q hq => by simp [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, hreads5, hwrites5] at hq)
      (by simp only [L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun5)
  have hIn5 : ∀ q, IsPersistInputAddr q → s5.mem.cell q = init.cell q := fun q hq => by rw [hcell5 q]; exact hIn4 q hq
  have hcnt5 : s5.mem.cell (cntCell 0 0) = .of .nat 2 := by rw [hcell5]; exact hcnt4
  have hgd5 : s5.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by rw [hcell5]; exact hgd4
  -- Step 6: SM (0, 1) fire `gemmDoneCell 0 0` (`0 -> 1`, goes to `.iter0Reset`)
  have hpc5_01 : s5.pc (persistProd 0 1) = some (.waiting ((gProdBarrier 0 0).head.emission (persistProd 0 1)) []
      (fun vs => .inl (pBarrierCont 0 vs))) := by
    have hnx := persistProdProgramMode_next_of_guard cfg Bool.false 0 1 .iter0AfterLast s4.mem hlg01_4
    simp [s5, Function.update_self, L, persistentUnclosedBackedgeLaunch, if_neg (backedgeProbe_ne_persistProd 0 1).symm,
      liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, hnx, Next.cursor, pBarrierCont]
  let m6 := w.put m5 (gemmDoneCell 0 0) (.of .nat 1)
  let s6 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { mem := m6
      history := s5.history ++ [.issued (persistProd 0 1) ((gProdBarrier 0 0).head.emission (persistProd 0 1))]
      pending := []
      pc := Function.update s5.pc (persistProd 0 1) (some (.ready (.inl (.inl .iter0Reset)))) }
  have hst6 : step L s5 (.agent (persistProd 0 1)) s6 := by
    have hf6 : Fire L s5.toMachine ((gProdBarrier 0 0).head.emission (persistProd 0 1))
        m6 [] (some (.of .nat 0)) := by
      have hL : L.cells = w := rfl
      have hm5 : s5.toMachine.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := hgd5
      have hp5 : s5.toMachine.pending = [] := rfl
      simpa [gProdBarrier, SiteEvent.emission, VeriTile.Dist.Frontend.TritonDist.AtomicOp.toValue,
        hm5, hp5, atomicAdd_nat_apply, m6, hL] using
        Fire.update (l := L) (s := s5.toMachine) (persistProd 0 1) (gemmDoneCell 0 0)
          (.atomic .sys .release) (VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1))
    refine .fire hpc5_01 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?, gProdCounter, SiteEvent.emission]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s5, s4] at ho)
        hf6 (.nil _))
  have hlg01_6 : PersistLoopGuard cfg 0 (s6.mem.view (persistProd 0 1)) :=
    persistLoopGuard_of_sameLocal (w.local_frame m5 (gemmDoneCell 0 0) (.of .nat 1) (persistProd 0 1)) hlg01_5
  have hIn6 : ∀ q, IsPersistInputAddr q → s6.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m5 (gemmDoneCell 0 0) q _ (fun heq => gemmDoneCell_not_input 0 0 (heq ▸ hq))]; exact hIn5 q hq
  have hcnt6 : s6.mem.cell (cntCell 0 0) = .of .nat 2 := by
    rw [w.read_other m5 (gemmDoneCell 0 0) (cntCell 0 0) _ (by simp [cntCell, gemmDoneCell])]; exact hcnt5
  have hgd6 : s6.mem.cell (gemmDoneCell 0 0) = .of .nat 1 := w.read_same m5 (gemmDoneCell 0 0) (.of .nat 1)
  -- Step 7: `backedgeProbe` `.waitDone` empty segment
  have hpc6_pr : s6.pc backedgeProbe = some (.ready (.inr .waitDone)) := by
    simp [s6, s5, s4, s3, s2, s1, Function.update_of_ne (backedgeProbe_ne_persistProd 0 1),
      Function.update_of_ne (backedgeProbe_ne_persistProd 0 0), s0, Launch.initial, L, persistentUnclosedBackedgeLaunch]
  let s7 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { s6 with history := s6.history ++ [.segment backedgeProbe ∅ ∅]
              pc := Function.update s6.pc backedgeProbe (some (.waiting backedgeWaitEm [] (fun _ => .inr .bumpCnt))) }
  have hst7 : step L s6 (.agent backedgeProbe) s7 := by
    refine .segment hpc6_pr rfl (by simp [L, persistentUnclosedBackedgeLaunch, liftProbeToBackedge, backedgeProgram, idSeg])
      (fun q hq => by simp [L, persistentUnclosedBackedgeLaunch, liftProbeToBackedge, backedgeProgram, idSeg] at hq)
      (by simp [L, persistentUnclosedBackedgeLaunch, liftProbeToBackedge, backedgeProgram, idSeg])
  -- Step 8: `backedgeProbe` fire `wait(gemmDoneCell 0 0 == 1)`
  let s8 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { mem := m6
      history := s7.history ++ [.issued backedgeProbe backedgeWaitEm]
      pending := []
      pc := Function.update s7.pc backedgeProbe (some (.ready (.inr .bumpCnt))) }
  have hst8 : step L s7 (.agent backedgeProbe) s8 := by
    have hpc7_pr : s7.pc backedgeProbe = some (.waiting backedgeWaitEm [] (fun _ => .inr .bumpCnt)) := by
      dsimp only [s7]; exact Function.update_self ..
    refine .fire hpc7_pr (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [backedgeWaitEm, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s7, s6] at ho)
        (.wait backedgeProbe (.word (gemmDoneCell 0 0)) .eq 1 (.atomic .gpu .acquire) 1
          (by rw [Machine.count?]; change (s6.mem.cell (gemmDoneCell 0 0)).readAs .nat = some 1; rw [hgd6]; rfl) rfl)
        (.nil _))
  -- Step 9: `backedgeProbe` `.bumpCnt` empty segment
  let s9 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { s8 with history := s8.history ++ [.segment backedgeProbe ∅ ∅]
              pc := Function.update s8.pc backedgeProbe (some (.waiting backedgeBumpEm [] (fun _ => .inr .done))) }
  have hst9 : step L s8 (.agent backedgeProbe) s9 := by
    have hpc8_pr : s8.pc backedgeProbe = some (.ready (.inr .bumpCnt)) := by
      dsimp only [s8]; exact Function.update_self ..
    refine .segment hpc8_pr rfl (by simp [L, persistentUnclosedBackedgeLaunch, liftProbeToBackedge, backedgeProgram, idSeg])
      (fun q hq => by simp [L, persistentUnclosedBackedgeLaunch, liftProbeToBackedge, backedgeProgram, idSeg] at hq)
      (by simp [L, persistentUnclosedBackedgeLaunch, liftProbeToBackedge, backedgeProgram, idSeg])
  -- Step 10: `backedgeProbe` fire `bump(cntCell 0 0, +1, acq_rel, gpu)` at history index 9!
  let m10 := w.put m6 (cntCell 0 0) (.of .nat 3)
  let s10 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { mem := m10
      history := s9.history ++ [.issued backedgeProbe backedgeBumpEm]
      pending := []
      pc := Function.update s9.pc backedgeProbe (some (.ready (.inr .done))) }
  have hst10 : step L s9 (.agent backedgeProbe) s10 := by
    have hpc9_pr : s9.pc backedgeProbe = some (.waiting backedgeBumpEm [] (fun _ => .inr .done)) := by
      dsimp only [s9]; exact Function.update_self ..
    refine .fire hpc9_pr (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [backedgeBumpEm, Event.accesses, Bump.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?, gProdCounter, gProdBarrier, backedgeWaitEm, SiteEvent.emission]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s9, s8] at ho)
        (.bump backedgeProbe ⟨.word (cntCell 0 0), .add, 1, .atomic .gpu .acqRel⟩ 2
          (fun _ => by rw [Machine.count?]; change (s6.mem.cell (cntCell 0 0)).readAs .nat = some 2; rw [hcnt6]; rfl))
        (.nil _))
  have hlg01_10 : PersistLoopGuard cfg 0 (s10.mem.view (persistProd 0 1)) :=
    persistLoopGuard_of_sameLocal (w.local_frame m6 (cntCell 0 0) (.of .nat 3) (persistProd 0 1)) hlg01_6
  have hIn10 : ∀ q, IsPersistInputAddr q → s10.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m6 (cntCell 0 0) q _ (fun heq => cntCell_not_input 0 0 (heq ▸ hq))]; exact hIn6 q hq
  -- Step 11: SM (0, 1) `.iter0Reset` segment (compiled plain `tl.store(cntCell 0 0, 0)`!) at history index 10!
  have hpc10_01 : s10.pc (persistProd 0 1) = some (.ready (.inl (.inl .iter0Reset))) := by
    simp [s10, s9, s8, s7, s6, Function.update_of_ne (backedgeProbe_ne_persistProd 0 1).symm]
  have hreset : ∃ m11,
      ((persistProdProgramMode cfg Bool.false 0 1).segment .iter0Reset).run s10.mem = some m11 ∧
      cntCell 0 0 ∈ ((persistProdProgramMode cfg Bool.false 0 1).segment .iter0Reset).writes s10.mem ∧
      (∀ q ∈ ((persistProdProgramMode cfg Bool.false 0 1).segment .iter0Reset).reads s10.mem ∪
             ((persistProdProgramMode cfg Bool.false 0 1).segment .iter0Reset).writes s10.mem,
        AccessibleAt RepairedSourceConsumer.isSymm (persistProd 0 1) q) := by
    by_cases htcT : cfg.twoChunks = Bool.true
    · have htc : cfg.twoChunks = Bool.true := htcT
      obtain ⟨m11, hr11, hrd11, hwr11, _⟩ := persistProd_seg_run_iter0Reset_two cfg htc Bool.false hv hIn10 0 1 hlg01_10
      refine ⟨m11, hr11, by rw [hwr11]; exact Or.inl rfl, fun q hq => ?_⟩
      rcases hq with hq | hq
      · exact hacc0 _ q rfl (persistProd_iter0Reset_two_reads_space cfg htc Bool.false hv hIn10 0 1 hlg01_10 q hq)
      · rw [hwr11] at hq; rcases hq with rfl | ⟨j, rfl⟩ <;> exact hacc0 _ _ rfl rfl
    · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
      obtain ⟨m11, hr11, hrd11, hwr11, _⟩ := persistProd_seg_run_iter0Reset_one cfg htc Bool.false 0 1 s10.mem hlg01_10
      refine ⟨m11, hr11, by rw [hwr11]; rfl, fun q hq => ?_⟩
      simp only [hrd11, hwr11, Set.empty_union, Set.mem_singleton_iff] at hq
      subst hq; exact hacc0 _ _ rfl rfl
  obtain ⟨m11, hrun11, hcntInW11, hacc11⟩ := hreset
  let s11 : Config (PersistentPC cfg.twoChunks ⊕ BackedgePC) :=
    { s10 with mem := m11
               history := s10.history ++ [.segment (persistProd 0 1)
                 (((L.program (persistProd 0 1)).segment (.inl (.inl .iter0Reset))).reads s10.mem)
                 (((L.program (persistProd 0 1)).segment (.inl (.inl .iter0Reset))).writes s10.mem)]
               pc := Function.update s10.pc (persistProd 0 1)
                 (((L.program (persistProd 0 1)).next (.inl (.inl .iter0Reset)) s10.mem).cursor) }
  have hst11 : step L s10 (.agent (persistProd 0 1)) s11 := by
    have hne01pr : persistProd 0 1 ≠ backedgeProbe := (backedgeProbe_ne_persistProd 0 1).symm
    refine .segment hpc10_01 rfl (by simp [L, persistentUnclosedBackedgeLaunch,
        hne01pr, liftBaseToBackedge, persistentUnifiedLaunch,
        persistentLaunchMode_program_prod, liftPersistProd, persistProdProgramMode])
      (fun q hq => ⟨hacc11 q (by simpa [L, persistentUnclosedBackedgeLaunch,
          hne01pr, liftBaseToBackedge, persistentUnifiedLaunch,
          persistentLaunchMode_program_prod, liftPersistProd] using hq),
        not_inFlight_of_pending_nil (by simp [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial,
          Occurrence.event?, gProdCounter, gProdBarrier, backedgeWaitEm, backedgeBumpEm, SiteEvent.emission]) q⟩)
      (by simp only [L, persistentUnclosedBackedgeLaunch, if_neg hne01pr,
        liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun11)
  have hrun : Run L s0 _ s11 :=
    .cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5 (.cons hst6
      (.cons hst7 (.cons hst8 (.cons hst9 (.cons hst10 (.cons hst11 (.nil _)))))))))))
  -- Exhibit adjacent `DataRace` at indices `(9, 10)` on `cntCell 0 0`!
  have hlen9 : s9.history.length = 9 := by simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  have hget9 : s11.history[9]? = some (.issued backedgeProbe backedgeBumpEm) := by
    simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  have hget10 : s11.history[10]? = some (.segment (persistProd 0 1)
      (((L.program (persistProd 0 1)).segment (.inl (.inl .iter0Reset))).reads s10.mem)
      (((L.program (persistProd 0 1)).segment (.inl (.inl .iter0Reset))).writes s10.mem)) := by
    simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  apply hdrf _ s11 hrun
  have hne01pr : persistProd 0 1 ≠ backedgeProbe := (backedgeProbe_ne_persistProd 0 1).symm
  refine ⟨9, 10, _, _, cntCell 0 0, .update, .store, .atomic .gpu .acqRel, .plain,
    by decide, hget9, hget10, by simp [Occurrence.access, backedgeBumpEm, Event.accesses, Bump.accesses, SignalOp.kind],
    by simp [Occurrence.access, L, persistentUnclosedBackedgeLaunch, hne01pr,
      liftBaseToBackedge, persistentUnifiedLaunch, persistentLaunchMode_program_prod, liftPersistProd, hcntInW11],
    Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  have hdir := hb_adjacent_iff hhb
  rcases hdir with ⟨x, y, hx, hy, _, hdisj⟩
  rw [hget9] at hx; cases hx
  rw [hget10] at hy; cases hy
  rcases hdisj with ⟨a, ha1, ha2⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨_, _, _, _, _, he2, _⟩ | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at ha1 ha2; exact backedgeProbe_ne_persistProd 0 1 (ha1.trans ha2.symm)
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
    rw [hget10] at hdst; simp [Occurrence.event?] at hdst
  · cases hdel
  · simp [Occurrence.event?] at he2
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hcnt
    rw [hget10] at hdst; simp [Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hget9] at hdel; cases hdel
  · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hget9] at hdel; cases hdel

/-! #### Negative Control 2: Dropped `barrier_ptr` Notify — `¬ Completes ∧ ¬ CanCompleteFromEveryPrefix` -/

/-- Persistent producer program with the `gemm_done_flag_ptr` release notify dropped on `.iter0AfterLast`
and `.iter1AfterLast`. -/
def persistProdDroppedProgram (cfg : PersistConfig) (r sm : Fin 2) : AgentProgram PersistProdPC where
  segment pc := (persistProdProgram cfg r sm).segment pc
  next pc σ :=
    match pc with
    | .iter0AfterLast | .iter1AfterLast => .finish
    | _ => (persistProdProgram cfg r sm).next pc σ

/-- Unified launch with dropped `barrier_ptr` notify (`reach := .global`). -/
def persistentDroppedNotifyLaunch (cfg : PersistConfig) (w : CellWrites) :
    Launch (PersistentPC cfg.twoChunks) where
  start a := (persistentUnifiedLaunch cfg w).start a
  program a :=
    match a with
    | .thread ⟨r, [sm]⟩ 0 0 =>
      if hr : r < 2 then
        if hsm : sm < 2 then liftPersistProd (persistProdDroppedProgram cfg ⟨r, hr⟩ ⟨sm, hsm⟩) (persistProd ⟨r, hr⟩ ⟨sm, hsm⟩)
        else idlePersistent a
      else idlePersistent a
    | _ => (persistentUnifiedLaunch cfg w).program a
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := (persistentUnifiedLaunch cfg w).roster c
  cells := w

private theorem persistentDroppedNotifyLaunch_program_prod (cfg : PersistConfig) (w : CellWrites) (r sm : Fin 2) :
    (persistentDroppedNotifyLaunch cfg w).program (persistProd r sm) =
      liftPersistProd (persistProdDroppedProgram cfg r sm) (persistProd r sm) := by
  rcases r with ⟨rv, hrv⟩; rcases sm with ⟨smv, hsmv⟩
  dsimp only [persistentDroppedNotifyLaunch, persistProd]
  rw [dif_pos hrv, dif_pos hsmv]

private theorem persistentDroppedNotifyLaunch_program_cta (cfg : PersistConfig) (w : CellWrites)
    (r : Fin 2) (p : Fin cfg.P) :
    (persistentDroppedNotifyLaunch cfg w).program (cta r p) =
      liftPersistCons ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)) (cta r p) := by
  have h1 : (persistentDroppedNotifyLaunch cfg w).program (cta r p) =
      (persistentUnifiedLaunch cfg w).program (cta r p) := rfl
  rw [h1, persistentUnifiedLaunch, persistentLaunchMode_program_cta]

private def DroppedInv (cfg : PersistConfig) (w : CellWrites)
    (s : Config (PersistentPC cfg.twoChunks)) : Prop :=
  (∀ r : Fin 2, s.mem.cell (gemmDoneCell r.val 0) = .of .nat 0) ∧
  s.pending = [] ∧
  (∀ a, (s.pc a).isSome → (∃ r sm : Fin 2, a = persistProd r sm) ∨ (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)) ∧
  (∀ r sm : Fin 2,
    match s.pc (persistProd r sm) with
    | none => True
    | some (.ready (.inl _)) => True
    | some (.waiting h t fn) =>
      t = [] ∧ (∃ ch : Nat, h = (gProdCounter r ch).head.emission (persistProd r sm)) ∧ (∀ vs, ∃ ppc, fn vs = .inl ppc)
    | _ => False) ∧
  (∀ (r : Fin 2) (p : Fin cfg.P),
    match s.pc (cta r p) with
    | some (.ready (.inr .start)) => True
    | some (.waiting h t _) =>
      t = [] ∧ h = (gWaitGemmS r 0).head.emission (cta r p)
    | _ => False)

private theorem droppedInv_step (cfg : PersistConfig) (w : CellWrites)
    {s u : Config (PersistentPC cfg.twoChunks)} {chC : Choice}
    (hi : DroppedInv cfg w s)
    (st : step (persistentDroppedNotifyLaunch cfg w) s chC u) :
    DroppedInv cfg w u := by
  rcases hi with ⟨hgd0, hpend, hdom, hprod, hcons⟩
  cases st with
  | @deliver _ _ _ _ _ out => simp [hpend] at out
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    rcases hdom a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r sm; rw [atPC] at hcur
      cases pc with
      | inr _ => exact False.elim hcur
      | inl ppc =>
        have hsegEq : ((persistentDroppedNotifyLaunch cfg w).program (persistProd r sm)).segment (.inl ppc) =
            (persistProdProgramMode cfg Bool.false r sm).segment ppc := by
          rw [persistentDroppedNotifyLaunch_program_prod]
          rfl
        rw [hsegEq] at success
        have hfs := persistProdProgramMode_footprintSound cfg Bool.false r sm ppc
        have hnotW : ∀ r0 : Fin 2, gemmDoneCell r0.val 0 ∉ ((persistProdProgramMode cfg Bool.false r sm).segment ppc).writes s.mem := by
          intro r0
          by_cases hg : PersistPcGuard cfg sm ppc (s.mem.view (persistProd r sm))
          · cases ppc with
            | start =>
              have hred := persistProd_seg_start_eq cfg Bool.false r sm s.mem hg
              have ⟨_, hM, ⟨g, hgath⟩, ⟨e, hexp⟩⟩ := hg
              obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hfw⟩ :=
                persistStart_step_and_foot cfg sm (s.mem.view (persistProd r sm)) rfl hM g hgath e hexp
              simp only [persistProdProgramMode, if_pos hg, hred.2.2.1, hfw, Set.mem_image, Set.mem_setOf_eq]
              rintro ⟨c, ⟨j, rfl⟩, heq⟩
              rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))] at heq
              simp [gemmDoneCell] at heq
            | iter0AfterFirst =>
              by_cases htcT : cfg.twoChunks = Bool.true
              · have htc : cfg.twoChunks = Bool.true := htcT
                have hred := persistProd_seg_iter0First_two_eq cfg htc Bool.false r sm s.mem hg.1 (hg.2 htc)
                obtain ⟨⟨g, hgath⟩, ⟨e, hexp⟩⟩ := hg.2 htc
                have hview := (persistProdEntered_props r sm 0 s.mem).2.2.1
                have hg0 : PersistLoopGuard cfg 0 ((persistProdEntered r sm 0 s.mem).view (persistProd r sm)) := by
                  rw [hview]
                  exact ⟨hasReg_setReg_ne (by decide) hg.1.1, hasReg_setReg_ne (by decide) hg.1.2.1,
                         hasReg_setReg_ne (by decide) hg.1.2.2.1, hasReg_setReg_ne (by decide) hg.1.2.2.2.1,
                         hasReg_setReg_ne (by decide) hg.1.2.2.2.2⟩
                obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hfw⟩ :=
                  persistIter0FirstTwo_step_and_foot cfg htc sm _ hg0 (by rw [hview]; exact BlockState.setReg_same ..)
                    g (by rw [hview]; exact hgath) e (by rw [hview]; exact hexp)
                simp only [persistProdProgramMode, if_pos hg, hred.2.2.1, hfw, Set.mem_image, Set.mem_setOf_eq]
                rintro ⟨c, ⟨j, rfl⟩, heq⟩
                rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))] at heq
                simp [gemmDoneCell] at heq
              · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
                simp [persistProdProgramMode, if_pos hg, (persistProd_seg_iter0First_one_eq cfg htc Bool.false r sm s.mem hg.1).2.2.1]
            | iter0AfterLast =>
              simp [persistProdProgramMode, if_pos hg, (persistProd_seg_iter0Last_eq cfg Bool.false r sm s.mem hg).2.2.1]
            | iter0Reset =>
              by_cases htcT : cfg.twoChunks = Bool.true
              · have htc : cfg.twoChunks = Bool.true := htcT
                have hred := persistProd_seg_iter0Reset_two_eq cfg htc Bool.false r sm s.mem hg.1 (hg.2 htc)
                obtain ⟨⟨g, hgath⟩, ⟨e, hexp⟩⟩ := hg.2 htc
                obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hfw⟩ :=
                  persistIter0ResetTwo_step_and_foot cfg htc sm (s.mem.view (persistProd r sm)) hg.1 g hgath e hexp
                simp only [persistProdProgramMode, if_pos hg, hred.2.2.1, hfw, Set.mem_image, Set.mem_union,
                  Set.mem_singleton_iff, Set.mem_setOf_eq]
                rintro ⟨c, rfl | ⟨j, rfl⟩, heq⟩
                · rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inr rfl))] at heq; simp [gemmDoneCell] at heq
                · rw [persistProd_viewAddr r sm _ _ (Or.inr (Or.inl rfl))] at heq; simp [gemmDoneCell] at heq
              · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
                simp [persistProdProgramMode, if_pos hg, (persistProd_seg_iter0Reset_one_eq cfg htc Bool.false r sm s.mem hg.1).2.2.1,
                  cntCell, gemmDoneCell]
            | iter1AfterFirst =>
              simp [persistProdProgramMode, if_pos hg, (persistProd_seg_iter1First_eq cfg hg.1 Bool.false r sm s.mem hg.2).2.2.1]
            | iter1AfterLast =>
              simp [persistProdProgramMode, if_pos hg, (persistProd_seg_iter1Last_eq cfg hg.1 Bool.false r sm s.mem hg.2).2.2.1]
            | iter1Reset =>
              simp [persistProdProgramMode, if_pos hg, (persistProd_seg_iter1Reset_eq cfg hg.1 Bool.false r sm s.mem hg.2).2.2.1,
                cntCell, gemmDoneCell]
          · simp [persistProdProgramMode, hg]
        have hg : PersistPcGuard cfg sm ppc (s.mem.view (persistProd r sm)) := by
          by_contra hnot; simp [persistProdProgramMode, hnot] at success
        have hnx := persistProdProgramMode_next_of_guard cfg Bool.false r sm ppc s.mem hg
        refine ⟨fun r0 => (hfs.frame s.mem mem success (gemmDoneCell r0.val 0) (hnotW r0)).trans (hgd0 r0), hpend, ?_, ?_, ?_⟩
        · intro b hb; by_cases hbe : b = persistProd r sm
          · exact Or.inl ⟨r, sm, hbe⟩
          · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
        · intro r' sm'; by_cases heq : persistProd r' sm' = persistProd r sm
          · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
            simp only [Function.update_self, persistentDroppedNotifyLaunch_program_prod, liftPersistProd]
            cases ppc with
            | start =>
              simp only [persistProdDroppedProgram, persistProdProgram, hnx, Next.cursor, gPersistCounterMode, Bool.false_eq_true, ↓reduceIte]
              exact ⟨trivial, ⟨0, rfl⟩, fun _ => ⟨_, rfl⟩⟩
            | iter0AfterFirst | iter0Reset =>
              simp only [persistProdDroppedProgram, persistProdProgram, hnx]
              by_cases htcT : cfg.twoChunks = Bool.true
              · simp only [htcT, ↓reduceIte, Next.cursor, gPersistCounterMode, Bool.false_eq_true]; exact ⟨trivial, ⟨1, rfl⟩, fun _ => ⟨_, rfl⟩⟩
              · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
                simp only [htc, Bool.false_eq_true, ↓reduceIte, Next.cursor]
            | iter0AfterLast | iter1AfterLast => simp [persistProdDroppedProgram, Next.cursor]
            | iter1AfterFirst | iter1Reset => simp [persistProdDroppedProgram, persistProdProgram, hnx, Next.cursor]
          · simp only [Function.update_of_ne heq]; exact hprod r' sm'
        · intro r' p'; simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hcons r' p'
    · -- Consumer CTA segment step: can ONLY be `.start` (pure segment, `writes = ∅`)
      have hcur := hcons r p; rw [atPC] at hcur
      cases pc with
      | inl _ =>
        rw [persistentDroppedNotifyLaunch_program_cta] at success
        simp [liftPersistCons, emptyNoneSeg] at success
      | inr cpc =>
        rw [persistentDroppedNotifyLaunch_program_cta] at success
        simp only [liftPersistCons] at success
        cases cpc with
        | inChunk _ _ => exact False.elim hcur
        | start =>
          have hfs := (scaled_sound cfg.P cfg.hP cfg.twoChunks w).footprints (cta r p) .start
          obtain ⟨hact, hg, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) success
          obtain ⟨_, _, _, hw, _, _, _, _⟩ := scaled_cut_segment_pure (hP := cfg.hP) (w := w) hact hg
            (fun ch => ⟨(by intro h; cases h), (by intro h; cases h)⟩)
          have hnotW : ∀ r0 : Fin 2, gemmDoneCell r0.val 0 ∉ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment .start).writes s.mem := by
            intro r0; rw [hw]; exact Set.notMem_empty _
          refine ⟨fun r0 => (hfs.frame s.mem mem success (gemmDoneCell r0.val 0) (hnotW r0)).trans (hgd0 r0), hpend, ?_, ?_, ?_⟩
          · intro b hb; by_cases hbe : b = cta r p
            · exact Or.inr ⟨r, p, hbe⟩
            · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
          · intro r' sm'; simp only [Function.update_of_ne (persistProd_ne_cta r' sm' p)]; exact hprod r' sm'
          · intro r' p'; by_cases heq : cta r' p' = cta r p
            · have hrr : r = r' := Fin.ext (congrArg Agent.rankOf heq).symm
              have hpp : p = p' := by
                unfold cta at heq; injection heq with hc
                exact Fin.ext (List.cons.inj (congrArg Cta.pid hc)).1.symm
              subst hrr; subst hpp
              have hnx := scaled_prog_next_of_guard (hP := cfg.hP) (w := w) hact hg
              simp [Function.update_self, persistentDroppedNotifyLaunch_program_cta, liftPersistCons, hnx, fixedGroup, Next.cursor]
            · simp only [Function.update_of_ne heq]; exact hcons r' p'
  | @fire a h t fn final vs atPC _ fg =>
    rcases hdom a (by simp [atPC]) with ⟨r, sm, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r sm; rw [atPC] at hcur
      rcases hcur with ⟨rfl, ⟨ch, hEq⟩, hfn⟩
      obtain ⟨mem', pend', v, hf1, rfl, rfl⟩ := fireGroup_singleton_p fg
      have hpend' : pend' = [] := by
        cases hf1 <;> simp [gProdCounter, SiteEvent.emission] at hEq
        exact hpend
      have hgd' : ∀ r0 : Fin 2, mem'.cell (gemmDoneCell r0.val 0) = .of .nat 0 := by
        intro r0
        cases hf1 with
        | update _ q m f =>
          simp [gProdCounter, SiteEvent.emission] at hEq
          rcases hEq with ⟨_, ⟨rfl, _⟩, _⟩
          exact (w.read_other s.mem (cntCell r.val ch) (gemmDoneCell r0.val 0) _ (by simp [cntCell, gemmDoneCell])).trans (hgd0 r0)
        | _ => simp [gProdCounter, SiteEvent.emission] at hEq
      refine ⟨hgd', hpend', ?_, ?_, ?_⟩
      · intro b hb; by_cases hbe : b = persistProd r sm
        · exact Or.inl ⟨r, sm, hbe⟩
        · simp only [Function.update_of_ne hbe] at hb; exact hdom b hb
      · intro r' sm'; by_cases heq : persistProd r' sm' = persistProd r sm
        · obtain ⟨rfl, rfl⟩ := persistProd_inj heq.symm
          obtain ⟨ppc, hppc⟩ := hfn [v]; simp [Function.update_self, hppc]
        · simp only [Function.update_of_ne heq]; exact hprod r' sm'
      · intro r' p'; simp only [Function.update_of_ne (persistProd_ne_cta r sm p').symm]; exact hcons r' p'
    · have hcur := hcons r p; rw [atPC] at hcur
      obtain ⟨rfl, hEq⟩ := hcur
      obtain ⟨_, _, _, hf1, _, _⟩ := fireGroup_singleton_p fg
      cases hf1 with
      | wait _ _ _ _ _ old hread hen =>
        simp [gWaitGemmS, SiteEvent.emission] at hEq
        rcases hEq with ⟨_, rfl, rfl, rfl, rfl⟩
        rw [Machine.count?, hgd0 r] at hread
        simp [MemCell.readAs, MemCell.of] at hread
        subst hread; simp [Cmp.holds] at hen
      | _ => simp [gWaitGemmS, SiteEvent.emission] at hEq

private theorem droppedInv_run (cfg : PersistConfig) (w : CellWrites)
    {s u : Config (PersistentPC cfg.twoChunks)} {tr : List Choice}
    (hi : DroppedInv cfg w s)
    (hrun : Run (persistentDroppedNotifyLaunch cfg w) s tr u) :
    DroppedInv cfg w u := by
  induction hrun with
  | nil _ => exact hi
  | cons st _ ih => exact ih (droppedInv_step cfg w hi st)

/-- **Negative Control 2 (Dropped `barrier_ptr` Notify)**:
Omitting the `atomic_add(barrier_ptr, 1, release, sys)` notify leaves `gemm_done_flag_ptr`
permanently `0`, deadlocking every consumer CTA at `wait(gemmDoneCell r 0 == 1)` so the launch
neither completes nor can complete from every reachable prefix. -/
theorem persistent_dropped_notify_not_completes (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    ¬ Completes (persistentDroppedNotifyLaunch cfg w) init ∧
    ¬ CanCompleteFromEveryPrefix (persistentDroppedNotifyLaunch cfg w) init := by
  have hi0 : DroppedInv cfg w ((persistentDroppedNotifyLaunch cfg w).initial init) := by
    refine ⟨fun r => hv.2.2.2.2.1 r (pCh0 cfg.twoChunks), rfl, ?_, ?_, ?_⟩
    · intro a ha
      rw [Launch.initial, persistentDroppedNotifyLaunch, persistentUnifiedLaunch,
        Option.isSome_iff_exists] at ha
      obtain ⟨st, hst⟩ := ha
      cases hstart : (persistentLaunchMode cfg Bool.false w).start a with
      | none => simp [hstart] at hst
      | some pc =>
        have hiff := (persistentLaunchMode_start_iff cfg Bool.false w a).mp (by simp [hstart])
        exact hiff
    · intro r sm
      simp [Launch.initial, persistentDroppedNotifyLaunch, persistentUnifiedLaunch,
        persistentLaunchMode_start_prod]
    · intro r p
      simp [Launch.initial, persistentDroppedNotifyLaunch, persistentUnifiedLaunch,
        persistentLaunchMode_start_cta]
  have hnoComp : ∀ tr fin, Run (persistentDroppedNotifyLaunch cfg w)
      ((persistentDroppedNotifyLaunch cfg w).initial init) tr fin → ¬ Complete fin := by
    intro tr fin hrun hfin
    have hi := droppedInv_run cfg w hi0 hrun
    have hcur := hi.2.2.2.2 0 ⟨0, cfg.hP⟩
    rw [hfin.1 (cta 0 ⟨0, cfg.hP⟩)] at hcur
    exact hcur
  refine ⟨fun ⟨tr, fin, hrun, hfin, _⟩ => hnoComp tr fin hrun hfin, fun hcan => by
    obtain ⟨rest, g, hrun, hfin⟩ := hcan [] _ (.nil _)
    exact hnoComp rest g hrun hfin⟩

/-! #### Negative Control 3: Release-Only `counter_ptr` — `SoundLaunch ∧ ¬ DRF` -/

/-- **Negative Control 3 (Release-Only `counter_ptr`)**:
Demoting the persistent producer's `counter_ptr` atomic-add from `.acqRel` to `.release`
preserves `SoundLaunch` (`persistent_release_only_counter_sound`) while breaking `DRF`:
SM 0 bumps `counter_ptr` with `.atomic .gpu .release`, SM 1 (the last tile) bumps `counter_ptr`
with `.atomic .gpu .release` (which does NOT acquire SM 0's release!), notifies `barrier_ptr`,
and executes the compiled plain `tl.store(counter_ptr, 0)` reset — creating a `DataRace` on
`cntCell 0 0` between SM 0's `.release` RMW and SM 1's `.plain` reset store. -/
theorem persistent_release_only_counter_not_drf (cfg : PersistConfig) (w : CellWrites)
    {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState}
    (hv : PersistValidInit cfg gather expertOf init) :
    ¬ DRF (persistentRelOnlyLaunch cfg w) init := by
  intro hdrf
  let L := persistentRelOnlyLaunch cfg w
  let s0 := L.initial init
  have hacc0 : ∀ (a : Agent) (q : Addr), a.rankOf = 0 → q.space = .global 0 →
      AccessibleAt RepairedSourceConsumer.isSymm a q := fun a q ha hq => by simp [AccessibleAt, Accessible, ha, hq]
  -- Step 1: SM (0, 0) `.start` segment (index 0)
  have hpc0_00 : s0.pc (persistProd 0 0) = some (.ready (.inl .start)) := by
    simp [s0, Launch.initial, L, persistentRelOnlyLaunch, persistentLaunchMode_start_prod]
  have hpc0_01 : s0.pc (persistProd 0 1) = some (.ready (.inl .start)) := by
    simp [s0, Launch.initial, L, persistentRelOnlyLaunch, persistentLaunchMode_start_prod]
  have hIn0 : ∀ q, IsPersistInputAddr q → s0.mem.cell q = init.cell q := fun _ _ => rfl
  obtain ⟨m1, hrun1, _, hwrites1, hlg00_1, _, hfr1, _, _⟩ :=
    persistProd_seg_run_start cfg Bool.true hv hIn0 0 0
  have hacc1 : ∀ q ∈ ((L.program (persistProd 0 0)).segment (.inl .start)).reads s0.mem ∪
                     ((L.program (persistProd 0 0)).segment (.inl .start)).writes s0.mem,
      AccessibleAt RepairedSourceConsumer.isSymm (persistProd 0 0) q := by
    intro q hq
    simp only [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd] at hq
    rcases hq with hq | hq
    · exact hacc0 _ q rfl (persistProd_start_reads_space cfg Bool.true hv hIn0 0 0 q hq)
    · rw [hwrites1] at hq; rcases hq with ⟨j, rfl⟩; exact hacc0 _ _ rfl rfl
  let s1 : Config (PersistentPC cfg.twoChunks) :=
    { s0 with mem := m1
              history := s0.history ++ [.segment (persistProd 0 0)
                (((L.program (persistProd 0 0)).segment (.inl .start)).reads s0.mem)
                (((L.program (persistProd 0 0)).segment (.inl .start)).writes s0.mem)]
              pc := Function.update s0.pc (persistProd 0 0)
                (((L.program (persistProd 0 0)).next (.inl .start) s0.mem).cursor) }
  have hst1 : step L s0 (.agent (persistProd 0 0)) s1 := by
    refine .segment hpc0_00 rfl (by simp [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
        liftPersistProd, persistProdProgramMode])
      (fun q hq => ⟨hacc1 q hq, not_inFlight_of_pending_nil (by simp [s0, Launch.initial]) q⟩)
      (by simp only [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun1)
  have hIn1 : ∀ q, IsPersistInputAddr q → s1.mem.cell q = init.cell q := fun q hq => by
    rw [hfr1 q (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks 0 (gather 0 0).val j.val (heq ▸ hq))]; rfl
  have hcnt1 : s1.mem.cell (cntCell 0 0) = .of .nat 0 := by
    rw [hfr1 _ (fun j h => by simp [cntCell, gemmCell] at h)]
    exact hv.2.2.2.1 0 (pCh0 cfg.twoChunks)
  have hgd1 : s1.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [hfr1 _ (fun j h => by simp [gemmDoneCell, gemmCell] at h)]
    exact hv.2.2.2.2.1 0 (pCh0 cfg.twoChunks)
  -- Step 2: SM (0, 0) fire `cntCell 0 0` with `.release` (`0 -> 1`) at index 1!
  let em00 := (gPersistCounterMode Bool.true 0 0).head.emission (persistProd 0 0)
  have hpc1_00 : s1.pc (persistProd 0 0) = some (.waiting em00 [] (pCounterCont 0)) := by
    have hnx := persistProdProgramMode_next_of_guard cfg Bool.true 0 0 .start s0.mem
      (persistProd_startReady_of_init hv hIn0 0 0).1
    simp [s1, Function.update_self, L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
      liftPersistProd, hnx, Next.cursor, em00, pCounterCont]
  let m2 := w.put m1 (cntCell 0 0) (.of .nat 1)
  let s2 : Config (PersistentPC cfg.twoChunks) :=
    { mem := m2
      history := s1.history ++ [.issued (persistProd 0 0) em00]
      pending := []
      pc := Function.update s1.pc (persistProd 0 0) (some (.ready (.inl .iter0AfterFirst))) }
  have hst2 : step L s1 (.agent (persistProd 0 0)) s2 := by
    have hf2 : Fire L s1.toMachine em00 m2 [] (some (.of .nat 0)) := by
      have hL : L.cells = w := rfl
      have hm1 : s1.toMachine.mem.cell (cntCell 0 0) = .of .nat 0 := hcnt1
      have hp1 : s1.toMachine.pending = [] := rfl
      simpa [em00, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission,
        VeriTile.Dist.Frontend.TritonDist.AtomicOp.toValue, hm1, hp1, atomicAdd_nat_apply, m2, hL] using
        Fire.update (l := L) (s := s1.toMachine) (persistProd 0 0) (cntCell 0 0)
          (.atomic .gpu .release) (VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1))
    refine .fire hpc1_00 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [em00, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s1, s0, Launch.initial, Occurrence.event?]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s1, s0, Launch.initial] at ho)
        hf2 (.nil _))
  have hIn2 : ∀ q, IsPersistInputAddr q → s2.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m1 (cntCell 0 0) q _ (fun heq => cntCell_not_input 0 0 (heq ▸ hq))]; exact hIn1 q hq
  have hcnt2 : s2.mem.cell (cntCell 0 0) = .of .nat 1 := w.read_same m1 (cntCell 0 0) (.of .nat 1)
  have hgd2 : s2.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [w.read_other m1 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [cntCell, gemmDoneCell])]; exact hgd1
  -- Step 3: SM (0, 1) `.start` segment (index 2)
  have hpc2_01 : s2.pc (persistProd 0 1) = some (.ready (.inl .start)) := by
    have hne : persistProd 0 1 ≠ persistProd 0 0 := fun h => by have := (persistProd_inj h).2; cases this
    simp [s2, s1, Function.update_of_ne hne, hpc0_01]
  obtain ⟨m3, hrun3, _, hwrites3, hlg01_3, _, hfr3, _, _⟩ :=
    persistProd_seg_run_start cfg Bool.true hv hIn2 0 1
  have hacc3 : ∀ q ∈ ((L.program (persistProd 0 1)).segment (.inl .start)).reads s2.mem ∪
                     ((L.program (persistProd 0 1)).segment (.inl .start)).writes s2.mem,
      AccessibleAt RepairedSourceConsumer.isSymm (persistProd 0 1) q := by
    intro q hq
    simp only [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd] at hq
    rcases hq with hq | hq
    · exact hacc0 _ q rfl (persistProd_start_reads_space cfg Bool.true hv hIn2 0 1 q hq)
    · rw [hwrites3] at hq; rcases hq with ⟨j, rfl⟩; exact hacc0 _ _ rfl rfl
  let s3 : Config (PersistentPC cfg.twoChunks) :=
    { s2 with mem := m3
              history := s2.history ++ [.segment (persistProd 0 1)
                (((L.program (persistProd 0 1)).segment (.inl .start)).reads s2.mem)
                (((L.program (persistProd 0 1)).segment (.inl .start)).writes s2.mem)]
              pc := Function.update s2.pc (persistProd 0 1)
                (((L.program (persistProd 0 1)).next (.inl .start) s2.mem).cursor) }
  have hst3 : step L s2 (.agent (persistProd 0 1)) s3 := by
    refine .segment hpc2_01 rfl (by simp [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
        liftPersistProd, persistProdProgramMode])
      (fun q hq => ⟨hacc3 q hq, not_inFlight_of_pending_nil (by simp [s2, s1, s0, Launch.initial, Occurrence.event?, em00, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission]) q⟩)
      (by simp only [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun3)
  have hIn3 : ∀ q, IsPersistInputAddr q → s3.mem.cell q = init.cell q := fun q hq => by
    rw [hfr3 q (fun j heq => gemmCell_not_input cfg.P cfg.twoChunks 0 (gather 0 1).val j.val (heq ▸ hq))]; exact hIn2 q hq
  have hcnt3 : s3.mem.cell (cntCell 0 0) = .of .nat 1 := by
    rw [hfr3 _ (fun j h => by simp [cntCell, gemmCell] at h)]; exact hcnt2
  have hgd3 : s3.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [hfr3 _ (fun j h => by simp [gemmDoneCell, gemmCell] at h)]; exact hgd2
  -- Step 4: SM (0, 1) fire `cntCell 0 0` with `.release` (`1 -> 2`, goes to `.iter0AfterLast`) at index 3!
  let em01 := (gPersistCounterMode Bool.true 0 0).head.emission (persistProd 0 1)
  have hpc3_01 : s3.pc (persistProd 0 1) = some (.waiting em01 [] (pCounterCont 0)) := by
    have hnx := persistProdProgramMode_next_of_guard cfg Bool.true 0 1 .start s2.mem
      (persistProd_startReady_of_init hv hIn2 0 1).1
    simp [s3, Function.update_self, L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
      liftPersistProd, hnx, Next.cursor, em01, pCounterCont]
  let m4 := w.put m3 (cntCell 0 0) (.of .nat 2)
  let s4 : Config (PersistentPC cfg.twoChunks) :=
    { mem := m4
      history := s3.history ++ [.issued (persistProd 0 1) em01]
      pending := []
      pc := Function.update s3.pc (persistProd 0 1) (some (.ready (.inl .iter0AfterLast))) }
  have hst4 : step L s3 (.agent (persistProd 0 1)) s4 := by
    have hf4 : Fire L s3.toMachine em01 m4 [] (some (.of .nat 1)) := by
      have hL : L.cells = w := rfl
      have hm3 : s3.toMachine.mem.cell (cntCell 0 0) = .of .nat 1 := hcnt3
      have hp3 : s3.toMachine.pending = [] := rfl
      simpa [em01, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission,
        VeriTile.Dist.Frontend.TritonDist.AtomicOp.toValue, hm3, hp3, atomicAdd_nat_apply, m4, hL] using
        Fire.update (l := L) (s := s3.toMachine) (persistProd 0 1) (cntCell 0 0)
          (.atomic .gpu .release) (VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1))
    refine .fire hpc3_01 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [em01, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s3, s2, s1, s0, Launch.initial, Occurrence.event?, em00, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s3, s2] at ho)
        hf4 (.nil _))
  have hlg01_4 : PersistLoopGuard cfg 0 (s4.mem.view (persistProd 0 1)) :=
    persistLoopGuard_of_sameLocal (w.local_frame m3 (cntCell 0 0) (.of .nat 2) (persistProd 0 1)) hlg01_3
  have hIn4 : ∀ q, IsPersistInputAddr q → s4.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m3 (cntCell 0 0) q _ (fun heq => cntCell_not_input 0 0 (heq ▸ hq))]; exact hIn3 q hq
  have hgd4 : s4.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [w.read_other m3 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [cntCell, gemmDoneCell])]; exact hgd3
  -- Step 5: SM (0, 1) `.iter0AfterLast` segment (index 4)
  obtain ⟨m5, hrun5, hreads5, hwrites5, hlg01_5, hcell5, _, _⟩ :=
    persistProd_seg_run_iter0Last cfg Bool.true 0 1 s4.mem hlg01_4
  let s5 : Config (PersistentPC cfg.twoChunks) :=
    { s4 with mem := m5
              history := s4.history ++ [.segment (persistProd 0 1)
                (((L.program (persistProd 0 1)).segment (.inl .iter0AfterLast)).reads s4.mem)
                (((L.program (persistProd 0 1)).segment (.inl .iter0AfterLast)).writes s4.mem)]
              pc := Function.update s4.pc (persistProd 0 1)
                (((L.program (persistProd 0 1)).next (.inl .iter0AfterLast) s4.mem).cursor) }
  have hst5 : step L s4 (.agent (persistProd 0 1)) s5 := by
    refine .segment (by simp [s4]) rfl (by simp [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
        liftPersistProd, persistProdProgramMode])
      (fun q hq => by simp [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd, hreads5, hwrites5] at hq)
      (by simp only [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun5)
  have hIn5 : ∀ q, IsPersistInputAddr q → s5.mem.cell q = init.cell q := fun q hq => by rw [hcell5 q]; exact hIn4 q hq
  have hgd5 : s5.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := by rw [hcell5]; exact hgd4
  -- Step 6: SM (0, 1) fire `gemmDoneCell 0 0` (`0 -> 1`, goes to `.iter0Reset`) at index 5!
  let emBar := (gProdBarrier 0 0).head.emission (persistProd 0 1)
  have hpc5_01 : s5.pc (persistProd 0 1) = some (.waiting emBar [] (pBarrierCont 0)) := by
    have hnx := persistProdProgramMode_next_of_guard cfg Bool.true 0 1 .iter0AfterLast s4.mem hlg01_4
    simp [s5, Function.update_self, L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
      liftPersistProd, hnx, Next.cursor, emBar, pBarrierCont]
  let m6 := w.put m5 (gemmDoneCell 0 0) (.of .nat 1)
  let s6 : Config (PersistentPC cfg.twoChunks) :=
    { mem := m6
      history := s5.history ++ [.issued (persistProd 0 1) emBar]
      pending := []
      pc := Function.update s5.pc (persistProd 0 1) (some (.ready (.inl .iter0Reset))) }
  have hst6 : step L s5 (.agent (persistProd 0 1)) s6 := by
    have hf6 : Fire L s5.toMachine emBar m6 [] (some (.of .nat 0)) := by
      have hL : L.cells = w := rfl
      have hm5 : s5.toMachine.mem.cell (gemmDoneCell 0 0) = .of .nat 0 := hgd5
      have hp5 : s5.toMachine.pending = [] := rfl
      simpa [emBar, gProdBarrier, SiteEvent.emission,
        VeriTile.Dist.Frontend.TritonDist.AtomicOp.toValue, hm5, hp5, atomicAdd_nat_apply, m6, hL] using
        Fire.update (l := L) (s := s5.toMachine) (persistProd 0 1) (gemmDoneCell 0 0)
          (.atomic .sys .release) (VeriTile.Dist.Frontend.TritonDist.AtomicOp.apply (.add .nat 1))
    refine .fire hpc5_01 (by intro x hx; rw [List.mem_singleton] at hx; subst hx; exact agent_within_refl _)
      (.cons (by intro _ _ _ ha; simp [emBar, gProdBarrier, SiteEvent.emission, Event.accesses] at ha; rcases ha with ⟨_, rfl, _⟩; exact hacc0 _ _ rfl rfl)
        (fun _ q _ _ => not_inFlight_of_pending_nil (by simp [s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?, em00, em01, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission]) q)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s5, s4] at ho)
        hf6 (.nil _))
  have hlg01_6 : PersistLoopGuard cfg 0 (s6.mem.view (persistProd 0 1)) :=
    persistLoopGuard_of_sameLocal (w.local_frame m5 (gemmDoneCell 0 0) (.of .nat 1) (persistProd 0 1)) hlg01_5
  have hIn6 : ∀ q, IsPersistInputAddr q → s6.mem.cell q = init.cell q := fun q hq => by
    rw [w.read_other m5 (gemmDoneCell 0 0) q _ (fun heq => gemmDoneCell_not_input 0 0 (heq ▸ hq))]; exact hIn5 q hq
  -- Step 7: SM (0, 1) `.iter0Reset` segment (compiled plain `tl.store(cntCell 0 0, 0)`!) at index 6!
  have hreset : ∃ m7,
      ((persistProdProgramMode cfg Bool.true 0 1).segment .iter0Reset).run s6.mem = some m7 ∧
      cntCell 0 0 ∈ ((persistProdProgramMode cfg Bool.true 0 1).segment .iter0Reset).writes s6.mem ∧
      (∀ q ∈ ((persistProdProgramMode cfg Bool.true 0 1).segment .iter0Reset).reads s6.mem ∪
             ((persistProdProgramMode cfg Bool.true 0 1).segment .iter0Reset).writes s6.mem,
        AccessibleAt RepairedSourceConsumer.isSymm (persistProd 0 1) q) := by
    by_cases htcT : cfg.twoChunks = Bool.true
    · have htc : cfg.twoChunks = Bool.true := htcT
      obtain ⟨m7, hr7, hrd7, hwr7, _⟩ := persistProd_seg_run_iter0Reset_two cfg htc Bool.true hv hIn6 0 1 hlg01_6
      refine ⟨m7, hr7, by rw [hwr7]; exact Or.inl rfl, fun q hq => ?_⟩
      rcases hq with hq | hq
      · exact hacc0 _ q rfl (persistProd_iter0Reset_two_reads_space cfg htc Bool.true hv hIn6 0 1 hlg01_6 q hq)
      · rw [hwr7] at hq; rcases hq with rfl | ⟨j, rfl⟩ <;> exact hacc0 _ _ rfl rfl
    · have htc : cfg.twoChunks = Bool.false := Bool.eq_false_iff.mpr htcT
      obtain ⟨m7, hr7, hrd7, hwr7, _⟩ := persistProd_seg_run_iter0Reset_one cfg htc Bool.true 0 1 s6.mem hlg01_6
      refine ⟨m7, hr7, by rw [hwr7]; rfl, fun q hq => ?_⟩
      simp only [hrd7, hwr7, Set.empty_union, Set.mem_singleton_iff] at hq
      subst hq; exact hacc0 _ _ rfl rfl
  obtain ⟨m7, hrun7, hcntInW7, hacc7⟩ := hreset
  let s7 : Config (PersistentPC cfg.twoChunks) :=
    { s6 with mem := m7
              history := s6.history ++ [.segment (persistProd 0 1)
                (((L.program (persistProd 0 1)).segment (.inl .iter0Reset)).reads s6.mem)
                (((L.program (persistProd 0 1)).segment (.inl .iter0Reset)).writes s6.mem)]
              pc := Function.update s6.pc (persistProd 0 1)
                (((L.program (persistProd 0 1)).next (.inl .iter0Reset) s6.mem).cursor) }
  have hst7 : step L s6 (.agent (persistProd 0 1)) s7 := by
    refine .segment (by simp [s6]) rfl (by simp [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod,
        liftPersistProd, persistProdProgramMode])
      (fun q hq => ⟨hacc7 q (by simpa [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd] using hq),
        not_inFlight_of_pending_nil (by simp [s6, s5, s4, s3, s2, s1, s0, Launch.initial, Occurrence.event?, em00, em01, emBar,
          gPersistCounterMode, gPersistCounterRelOnly, gProdBarrier, SiteEvent.emission]) q⟩)
      (by simp only [L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd]; exact hrun7)
  have hrun : Run L s0 _ s7 :=
    .cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5 (.cons hst6 (.cons hst7 (.nil _)))))))
  have hget1 : s7.history[1]? = some (.issued (persistProd 0 0) em00) := by
    simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  have hget6 : s7.history[6]? = some (.segment (persistProd 0 1)
      (((L.program (persistProd 0 1)).segment (.inl .iter0Reset)).reads s6.mem)
      (((L.program (persistProd 0 1)).segment (.inl .iter0Reset)).writes s6.mem)) := by
    simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  have hlen7 : s7.history.length = 7 := by
    simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  apply hdrf _ s7 hrun
  refine ⟨1, 6, _, _, cntCell 0 0, .update, .store, .atomic .gpu .release, .plain,
    by decide, hget1, hget6, by simp [Occurrence.access, em00, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission, Event.accesses],
    by simp [Occurrence.access, L, persistentRelOnlyLaunch, persistentLaunchMode_program_prod, liftPersistProd, hcntInW7],
    Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hhb
  -- Index `1` has ZERO outgoing `DirectHB` edges in `s7.history[0..6]`!
  have hfirst : ∀ b, HB L s7.history (cntCell 0 0) 1 b → ∃ k, DirectHB L s7.history (cntCell 0 0) 1 k := by
    intro b h
    induction h with
    | single hd => exact ⟨_, hd⟩
    | tail _ _ ih => exact ih
  obtain ⟨k, hdir⟩ := hfirst 6 hhb
  rcases hdir with ⟨x, y, hx, hy, hlt, hdisj⟩
  rw [hget1] at hx; cases hx
  have hkLt : k < 7 := by
    have ⟨h1, _⟩ := List.getElem?_eq_some_iff.mp hy
    rw [hlen7] at h1; exact h1
  have hkGe2 : 2 ≤ k := by omega
  have hne01 : persistProd 0 0 ≠ persistProd 0 1 := fun h => by have := (persistProd_inj h).2; cases this
  have hocc_k : (y.program? = some (persistProd 0 1)) ∧
      (∀ a e, y.event? = some (a, e) →
        (∀ x0, ¬ SyncEdge L.reach (cntCell 0 0) x0 (a, e)) ∧
        (∀ c p v m, e ≠ .wait c p v m)) ∧
      (∀ b e n, y ≠ .delivered b e n) := by
    have hkCases : k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 := by omega
    rcases hkCases with rfl | rfl | rfl | rfl | rfl
    · have hy2 : s7.history[2]? = some (.segment (persistProd 0 1)
          (((L.program (persistProd 0 1)).segment (.inl .start)).reads s2.mem)
          (((L.program (persistProd 0 1)).segment (.inl .start)).writes s2.mem)) := by
        simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
      rw [hy2] at hy; cases hy
      exact ⟨rfl, fun _ _ h => by simp [Occurrence.event?] at h, fun _ _ _ h => by cases h⟩
    · have hy3 : s7.history[3]? = some (.issued (persistProd 0 1) em01) := by
        simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
      rw [hy3] at hy; cases hy
      exact ⟨rfl, fun a e he => by
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
        rcases he with ⟨rfl, rfl⟩
        refine ⟨fun x0 ⟨_, m1, m2, _, haq, hpairs⟩ => ?_,
               fun _ _ _ _ h => by simp [em01, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission] at h⟩
        simp [em01, gPersistCounterMode, gPersistCounterRelOnly, SiteEvent.emission, Event.acquireOf?] at haq
        rcases haq with ⟨_, _, rfl⟩
        cases m1 <;> simp [Mode.Pairs, MemOrder.acquires] at hpairs,
        fun _ _ _ h => by cases h⟩
    · have hy4 : s7.history[4]? = some (.segment (persistProd 0 1)
          (((L.program (persistProd 0 1)).segment (.inl .iter0AfterLast)).reads s4.mem)
          (((L.program (persistProd 0 1)).segment (.inl .iter0AfterLast)).writes s4.mem)) := by
        simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
      rw [hy4] at hy; cases hy
      exact ⟨rfl, fun _ _ h => by simp [Occurrence.event?] at h, fun _ _ _ h => by cases h⟩
    · have hy5 : s7.history[5]? = some (.issued (persistProd 0 1) emBar) := by
        simp [s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
      rw [hy5] at hy; cases hy
      exact ⟨rfl, fun a e he => by
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
        rcases he with ⟨rfl, rfl⟩
        refine ⟨fun x0 ⟨_, m1, m2, _, haq, hpairs⟩ => ?_,
               fun _ _ _ _ h => by simp [emBar, gProdBarrier, SiteEvent.emission] at h⟩
        simp [emBar, gProdBarrier, SiteEvent.emission, Event.acquireOf?] at haq
        rcases haq with ⟨_, _, rfl⟩
        cases m1 <;> simp [Mode.Pairs, MemOrder.acquires] at hpairs,
        fun _ _ _ h => by cases h⟩
    · rw [hget6] at hy; cases hy
      exact ⟨rfl, fun _ _ h => by simp [Occurrence.event?] at h, fun _ _ _ h => by cases h⟩
  rcases hdisj with ⟨a, ha1, ha2⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨x0, b, _, _, _, he2, _, _, hsync⟩ | hcnt | hbar | hquiet
  · rw [hocc_k.1] at ha2; simp [Occurrence.program?] at ha1 ha2
    exact hne01 (ha1.trans ha2.symm)
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
    rw [hy] at hdst
    exact (hocc_k.2.1 _ _ hdst).2 _ _ _ _ rfl
  · exact hocc_k.2.2 _ _ _ hdel
  · exact (hocc_k.2.1 b.1 b.2 he2).1 x0 hsync
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hcnt
    rw [hy] at hdst
    exact (hocc_k.2.1 _ _ hdst).2 _ _ _ _ rfl
  · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hget1] at hdel; cases hdel
  · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hget1] at hdel; cases hdel

/-! ### Section 6: Axiom and Trust-Assumption Audit (100% N/N Parity) -/

#axiomsClean persistentLaunchMode_sound
#axiomsClean persistent_sound
#axiomsClean persistent_release_only_counter_sound
#axiomsClean persistent_drf
#axiomsClean persistent_no_fault
#axiomsClean persistent_safe
#axiomsClean persistent_can_complete_from_every_prefix
#axiomsClean persistent_completes
#axiomsClean persistent_implements_all
#axiomsClean persistent_unclosed_backedge_sound
#axiomsClean persistent_unclosed_backedge_not_drf
#axiomsClean persistent_dropped_notify_not_completes
#axiomsClean persistent_release_only_counter_not_drf

/-- info: Trust assumptions used by persistentLaunchMode_sound:
  none -/
#guard_msgs in #print_trust_assumptions persistentLaunchMode_sound

/-- info: Trust assumptions used by persistent_sound:
  none -/
#guard_msgs in #print_trust_assumptions persistent_sound

/-- info: Trust assumptions used by persistent_release_only_counter_sound:
  none -/
#guard_msgs in #print_trust_assumptions persistent_release_only_counter_sound

/-- info: Trust assumptions used by persistent_drf:
  none -/
#guard_msgs in #print_trust_assumptions persistent_drf

/-- info: Trust assumptions used by persistent_no_fault:
  none -/
#guard_msgs in #print_trust_assumptions persistent_no_fault

/-- info: Trust assumptions used by persistent_safe:
  none -/
#guard_msgs in #print_trust_assumptions persistent_safe

/-- info: Trust assumptions used by persistent_can_complete_from_every_prefix:
  none -/
#guard_msgs in #print_trust_assumptions persistent_can_complete_from_every_prefix

/-- info: Trust assumptions used by persistent_completes:
  none -/
#guard_msgs in #print_trust_assumptions persistent_completes

/-- info: Trust assumptions used by persistent_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions persistent_implements_all

/-- info: Trust assumptions used by persistent_unclosed_backedge_sound:
  none -/
#guard_msgs in #print_trust_assumptions persistent_unclosed_backedge_sound

/-- info: Trust assumptions used by persistent_unclosed_backedge_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions persistent_unclosed_backedge_not_drf

/-- info: Trust assumptions used by persistent_dropped_notify_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions persistent_dropped_notify_not_completes

/-- info: Trust assumptions used by persistent_release_only_counter_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions persistent_release_only_counter_not_drf

end
end VeriTile.Bench.MoeReduceAR.PersistentLaunch