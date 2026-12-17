import bench.dist.moe.moe_reduce_ar.Proofs.CompiledGemmProducer
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledProofs
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Unified Launch Composition for the Compiled D5 GEMM Producer (`#1517` Part 3)

Replaces the hand-written 1-D vector tile store (`gemmTileStmt P` from `UnifiedScaledLaunch`) with
the **actual compiled Triton GEMM body** `CompiledGemmProducer.d5GemmProdBody cfg`
(`moe_gather_ar_grouped_gemm_kernel`, `moe_reduce_ar_fixed.py:352–404`, BF16 elected-thread
specialization, compiled under default `tritonDist.inferImplicitRegions = true`), composed in one
unified `VeriTile.Dist.Launch` (`compiledGemmUnifiedLaunch cfg w`) with the repaired parametric
`P`-CTA × `N_CHUNKS ∈ {1, 2}` consumer (`ScaledConsumer.scaledLaunch`).

All theorems in this module are **unsigned, gate-checked theorems sitting beside the 11 unchanged
signed D5 rows**:

1. **Unconditional 7-field `SoundLaunch`** (`compiledGemm_sound`), with every producer cut backed
   by `agentProgramLocal` on `d5GemmProdBody cfg` and every consumer CTA backed by
   `ScaledConsumer.scaledLaunch`.
2. **Compositional lockstep simulation** against `UnifiedScaledLaunch.unifiedScaledLaunch` via the
   rank-preserving actor bijection `gemmProd cfg r ch k ↦ prod cfg.P r ch (gather r k)`,
   `cta r p ↦ cta r p` and disjointness of read-only GEMM inputs (`M_ptr`, `gather_index_ptr`,
   `expert_index_ptr`, `A_ptr`, `B_ptr`, `A_scale_ptr`) from `UnifiedScaledWritten`.
3. **Complete positive distributed judgment suite** starting from `gemm_done_flag_ptr = 0` and
   **empty producer registers** (`fun _ _ _ => none`):
   - `compiledGemm_drf` (ZERO `CountingEdge`s; unconditional on `BK ∣ K`)
   - `compiledGemm_no_fault` and `compiledGemm_safe`
   - `compiledGemm_can_complete_from_every_prefix` and `compiledGemm_completes`
   - `compiledGemm_implements_all`: under `cfg.BK ∣ cfg.K`, every completed execution produces the
     exact mathematical grouped-GEMM `A * B` (optionally scaled by `A_scale_ptr`), reduced across
     experts and ranks to match `Reference.output`, resets `gemm_counter = 0`, publishes
     `gemm_done_flag_ptr = 1`, and preserves all exterior + read-only input cells.
4. **Three load-bearing negative controls**:
   - `compiledGemm_kTail_corrupts_output`: when `¬ (cfg.BK ∣ cfg.K)` (K-tail non-divisibility) and
     `cfg.hasScale = false`, the kernel's masked `tl.load` without `other=0.0` injects `undef` into
     the FP32 accumulator and corrupts `symm_output_buffer`, refuting `ImplementsAll` on the exact
     same `compiledGemmUnifiedLaunch`.
   - `compiledGemm_dropped_notify_not_completes`: dropping the producer `gemm_done_flag_ptr` release
     breaks both `Completes` and `CanCompleteFromEveryPrefix`.
   - `compiledGemm_release_only_counter_sound` and `compiledGemm_release_only_counter_not_drf`:
     executing the compiled pinned release-only body `d5GemmProdRelOnlyBody cfg` (`semantic="release"`,
     `scope="gpu"` on `gemm_counter`) is `SoundLaunch` and violates `DRF` via an explicit `DataRace`
     on `grouped_gemm_out_ptr`.
-/

namespace VeriTile.Bench.MoeReduceAR.CompiledGemmLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile.Bench.MoeReduceAR.CompiledGemmProducer

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Guarded `agentProgramLocal`-Backed Compiled Producer Program & `SoundLaunch` -/

/-- Unified program counter: `Sum.inl` for compiled GEMM producers, `Sum.inr` for compiled `P`-CTA
consumers. -/
abbrev CompiledGemmPC (twoChunks : Bool) := GemmProdPC ⊕ ScaledPC twoChunks

/-- Address of `gather_index_ptr[k]` on rank `r`. -/
def gatherCell (r k : Nat) : Addr := ⟨.global r, "gather_index_ptr", k⟩

/-- Address of `expert_index_ptr[k]` on rank `r`. -/
def expertCell (r k : Nat) : Addr := ⟨.global r, "expert_index_ptr", k⟩

/-- Global cells read to decide the Cut 0 entry guard (`M_ptr[0]`, `gather_index_ptr[k]`,
`expert_index_ptr[k]`). Every address in this set is a read-only GEMM input cell. -/
def gemmCut0GuardAddrs (r : Fin 2) (k : Fin 2) : Set Addr :=
  {mCell r.val, gatherCell r.val k.val, expertCell r.val k.val}

theorem gemmCut0GuardAddrs_subset_input (r : Fin 2) (k : Fin 2) :
    gemmCut0GuardAddrs r k ⊆ {q : Addr | IsGemmInputAddr q} := by
  intro q hq
  simp only [gemmCut0GuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr (Or.inl rfl))

theorem isGemmInputAddr_not_written (P : Nat) (twoChunks : Bool) {q : Addr}
    (hi : IsGemmInputAddr q) : ¬ UnifiedScaledWritten P twoChunks q := by
  intro hw
  rcases hw with ⟨r, k, c, rfl⟩ | ⟨r, ch, rfl⟩ | ⟨r, ch, rfl⟩ | hw
  · simp [IsGemmInputAddr, IsGemmInputRegion, gemmCell] at hi
  · simp [IsGemmInputAddr, IsGemmInputRegion, cntCell] at hi
  · simp [IsGemmInputAddr, IsGemmInputRegion, gemmDoneCell] at hi
  · rcases hw with ⟨r, c, rfl⟩ | ⟨r, ch, rfl⟩ | ⟨r, c, rfl⟩ <;>
      simp [IsGemmInputAddr, IsGemmInputRegion, reduceCell, topkDoneCell, outCell] at hi

private theorem gemmProd_view_mem_M (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "M_ptr" off = σ.cell ⟨.global r.val, "M_ptr", off⟩ := by
  fin_cases r <;> rfl

private theorem gemmProd_view_mem_gather (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "gather_index_ptr" off = σ.cell ⟨.global r.val, "gather_index_ptr", off⟩ := by
  fin_cases r <;> rfl

private theorem gemmProd_view_mem_expert (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "expert_index_ptr" off = σ.cell ⟨.global r.val, "expert_index_ptr", off⟩ := by
  fin_cases r <;> rfl

private theorem gemmProd_view_mem_A (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "A_ptr" off = σ.cell ⟨.global r.val, "A_ptr", off⟩ := by
  fin_cases r <;> rfl

private theorem gemmProd_view_mem_B (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "B_ptr" off = σ.cell ⟨.global r.val, "B_ptr", off⟩ := by
  fin_cases r <;> rfl

private theorem gemmProd_view_mem_scale (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "A_scale_ptr" off = σ.cell ⟨.global r.val, "A_scale_ptr", off⟩ := by
  fin_cases r <;> rfl

theorem gemmProd_ne_cta {cfg : GemmConfig} (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks))
    (k : Fin 2) (r' : Fin 2) (p : Fin cfg.P) :
    gemmProd cfg r ch k ≠ cta r' p := by
  simp [gemmProd, cta]

theorem gemmProd_inj {cfg : GemmConfig} {r₁ r₂ : Fin 2}
    {ch₁ ch₂ : Fin (chunkCount cfg.twoChunks)} {k₁ k₂ : Fin 2}
    (h : gemmProd cfg r₁ ch₁ k₁ = gemmProd cfg r₂ ch₂ k₂) :
    r₁ = r₂ ∧ ch₁ = ch₂ ∧ k₁ = k₂ := by
  unfold gemmProd at h
  injection h with hc
  have hr : r₁.val = r₂.val := congrArg Cta.rank hc
  have hpid : 2 * ch₁.val + k₁.val = 2 * ch₂.val + k₂.val :=
    (List.cons.inj (congrArg Cta.pid hc)).1
  have hk1 := k₁.isLt; have hk2 := k₂.isLt
  exact ⟨Fin.ext hr, Fin.ext (by omega), Fin.ext (by omega)⟩

/-- Per-cut precondition for compiled GEMM producer `gemmProd cfg r ch k`. -/
def GemmPcGuard (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    GemmProdPC → BlockState → Prop
  | .counter, b => GemmCut0Ready cfg ch k b
  | _, b => GemmProdGuard ch.val b

private theorem gemmProd_viewAddr_plain (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (reg : RegionName) (off : Nat)
    (h : IsGemmInputRegion reg ∨ reg = "grouped_gemm_out_ptr" ∨ reg = "gemm_counter") :
    ViewName.address (gemmProd cfg r ch k) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with h | rfl | rfl
  · rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> fin_cases r <;> rfl
  · fin_cases r <;> rfl
  · fin_cases r <;> rfl

private theorem gemmProd_view_mem_out (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "grouped_gemm_out_ptr" off =
      σ.cell ⟨.global r.val, "grouped_gemm_out_ptr", off⟩ := by
  fin_cases r <;> rfl

private theorem gemmProd_view_mem_cnt (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (off : Nat) :
    (σ.view (gemmProd cfg r ch k)).mem "gemm_counter" off =
      σ.cell ⟨.global r.val, "gemm_counter", off⟩ := by
  fin_cases r <;> rfl

private theorem chunk_cases' {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) :
    ch.val = 0 ∨ ch.val = 1 := by
  rcases ch with ⟨v, hv⟩
  change v = 0 ∨ v = 1
  cases twoChunks
  · change v < 1 at hv; omega
  · change v < 2 at hv; omega

private theorem gemmProdGuard_of_sameLocal {a : Agent} {ch : Nat} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    GemmProdGuard ch (σ₁.view a) ↔ GemmProdGuard ch (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  simp only [GemmProdGuard, HasReg, hr]

private theorem gemmCut0Ready_of_agree {cfg : GemmConfig} {r : Fin 2}
    {ch : Fin (chunkCount cfg.twoChunks)} {k : Fin 2} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (gemmCut0GuardAddrs r k) σ₁ σ₂)
    (hl : DistState.SameLocal (gemmProd cfg r ch k) σ₁ σ₂) :
    GemmCut0Ready cfg ch k (σ₁.view (gemmProd cfg r ch k)) ↔
      GemmCut0Ready cfg ch k (σ₂.view (gemmProd cfg r ch k)) := by
  have hl' : { σ₁.view (gemmProd cfg r ch k) with mem := (σ₂.view (gemmProd cfg r ch k)).mem } =
      σ₂.view (gemmProd cfg r ch k) := hl
  have hp : (σ₁.view (gemmProd cfg r ch k)).pids = (σ₂.view (gemmProd cfg r ch k)).pids := by
    simpa using congrArg BlockState.pids hl'
  have hM : (σ₁.view (gemmProd cfg r ch k)).mem "M_ptr" 0 =
      (σ₂.view (gemmProd cfg r ch k)).mem "M_ptr" 0 :=
    hag (mCell r.val) (by simp [gemmCut0GuardAddrs])
  have hG : (σ₁.view (gemmProd cfg r ch k)).mem "gather_index_ptr" k.val =
      (σ₂.view (gemmProd cfg r ch k)).mem "gather_index_ptr" k.val :=
    hag (gatherCell r.val k.val) (by simp [gemmCut0GuardAddrs])
  have hE : (σ₁.view (gemmProd cfg r ch k)).mem "expert_index_ptr" k.val =
      (σ₂.view (gemmProd cfg r ch k)).mem "expert_index_ptr" k.val :=
    hag (expertCell r.val k.val) (by simp [gemmCut0GuardAddrs])
  simp only [GemmCut0Ready, i32MemVal, BlockState.readMemValue, BlockState.readMemTyped, hp, hM, hG, hE]

/-- State obtained by entering Cut 1 (`afterFirst`/`afterLast`) with returned atomic old value `v`. -/
private def gemmProdEntered (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (v : Int) (σ : DistState) : DistState :=
  σ.setView (gemmProd cfg r ch k)
    ((σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v))

private theorem gemm_enter_afterFirst (cfg : GemmConfig) (r : Fin 2) (ch : Nat)
    (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    (gemmAfterFirstCursor cfg r ch).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) := by
  rcases hch with rfl | rfl <;> fin_cases r <;> rfl

private theorem gemm_enter_afterLast (cfg : GemmConfig) (r : Fin 2) (ch : Nat)
    (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    (gemmAfterLastCursor cfg r ch).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) := by
  rcases hch with rfl | rfl <;> fin_cases r <;> rfl

private theorem sameLocal_trans' {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  have h1 : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := h12
  have h2 : { σ₂.view a with mem := (σ₃.view a).mem } = σ₃.view a := h23
  rw [← h2, ← h1]

private theorem sameLocal_symm' {a : Agent} {σ₁ σ₂ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at h12 ⊢
  have h1 : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := h12
  rw [← h1]

private theorem sameLocal_of_ctx_eq {a : Agent} {σ₁ σ₂ : DistState}
    (h : σ₁.context a = σ₂.context a) : DistState.SameLocal a σ₁ σ₂ := by
  unfold DistState.SameLocal
  rw [DistState.view_eq_subView, DistState.view_eq_subView]
  cases a with
  | rank _ => rfl
  | cta c | group c _ | thread c _ _ =>
    change ({ mem := _, regs := (σ₁.context _).regs, pids := DistState.programIds c.pid,
              undef := (σ₁.context _).undef, numPids := (σ₁.context _).numPids } : BlockState) =
           ({ mem := _, regs := (σ₂.context _).regs, pids := DistState.programIds c.pid,
              undef := (σ₂.context _).undef, numPids := (σ₂.context _).numPids } : BlockState)
    rw [h]; rfl

private theorem sameLocal_undef_eq {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    (σ₁.context a).undef = (σ₂.context a).undef := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hu : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl'
  rw [DistState.view_eq_subView, DistState.view_eq_subView] at hu
  cases a with
  | rank _ => simp [Agent.cta?] at ha
  | cta _ | group _ _ | thread _ _ _ => exact hu

private theorem setView_context_ne {a b : Agent} {c : Cta} (hb : b.cta? = some c)
    (hne : b ≠ a) (σ : DistState) (v : BlockState) :
    (σ.setView a v).context b = σ.context b := by
  have hl := DistState.sameLocal_setView_ne σ hne v
  have hl' : { σ.view b with mem := ((σ.setView a v).view b).mem } = (σ.setView a v).view b := hl
  have hr : (σ.view b).regs = ((σ.setView a v).view b).regs := by simpa using congrArg BlockState.regs hl'
  have hu : (σ.view b).undef = ((σ.setView a v).view b).undef := by simpa using congrArg BlockState.undef hl'
  have hn : (σ.view b).numPids = ((σ.setView a v).view b).numPids := by simpa using congrArg BlockState.numPids hl'
  rw [DistState.view_eq_subView, DistState.view_eq_subView] at hr hu hn
  cases b with
  | rank _ => simp [Agent.cta?] at hb
  | cta _ | group _ _ | thread _ _ _ =>
    cases h1 : (σ.setView a v).context _
    cases h2 : σ.context _
    change (σ.context _).regs = ((σ.setView a v).context _).regs at hr
    change (σ.context _).undef = ((σ.setView a v).context _).undef at hu
    change (σ.context _).numPids = ((σ.setView a v).context _).numPids at hn
    rw [h1, h2] at hr hu hn; dsimp only at hr hu hn
    cases hr; cases hu; cases hn; rfl

private theorem gemmProdEntered_props (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (v : Int) :
    (∀ q, (gemmProdEntered cfg r ch k v σ).cell q = σ.cell q) ∧
    (∀ b, b ≠ gemmProd cfg r ch k → DistState.SameLocal b σ (gemmProdEntered cfg r ch k v σ)) ∧
    (gemmProdEntered cfg r ch k v σ).numRanks = σ.numRanks := by
  have hset : (gemmProdEntered cfg r ch k v σ) =
      σ.setView (gemmProd cfg r ch k)
        ((σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v)) := rfl
  have hcell : ∀ q, (gemmProdEntered cfg r ch k v σ).cell q = σ.cell q := by
    intro q; rw [hset]
    have hstep : stepStmt (.assign .int [] "__triton_dist_site0_result" (.constInt v))
        (σ.view (gemmProd cfg r ch k)) =
        some ((σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v)) := by
      simp [stepStmt, evalOp]
    have hseg := Segment.ofStmts_footprintSound_of_cta
      (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl
      [.assign .int [] "__triton_dist_site0_result" (.constInt v)]
    have hrun : (Segment.ofStmts (gemmProd cfg r ch k)
        [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).run σ =
        some (σ.setView (gemmProd cfg r ch k)
          ((σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v))) := by
      rw [Segment.ofStmts_run_view]; simp [stepStmts, hstep]
    have hw : (Segment.ofStmts (gemmProd cfg r ch k)
        [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).writes σ = ∅ := by
      ext p; simp [Segment.ofStmts, stmtFoot, opReads]
    exact hseg.frame σ _ hrun q (by rw [hw]; exact Set.notMem_empty q)
  refine ⟨hcell, fun b hne => DistState.sameLocal_setView_ne σ hne _, rfl⟩

private theorem gemmProdEntered_sameLocal_congr (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (v : Int)
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal (gemmProd cfg r ch k) σ₁ σ₂) :
    DistState.SameLocal (gemmProd cfg r ch k)
      (gemmProdEntered cfg r ch k v σ₁) (gemmProdEntered cfg r ch k v σ₂) := by
  have hv1 : (gemmProdEntered cfg r ch k v σ₁).view (gemmProd cfg r ch k) =
      (σ₁.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl σ₁ _ rfl rfl rfl
  have hv2 : (gemmProdEntered cfg r ch k v σ₂).view (gemmProd cfg r ch k) =
      (σ₂.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl σ₂ _ rfl rfl rfl
  have hl' : { σ₁.view (gemmProd cfg r ch k) with mem := (σ₂.view (gemmProd cfg r ch k)).mem } =
      σ₂.view (gemmProd cfg r ch k) := hl
  have hr : (σ₁.view (gemmProd cfg r ch k)).regs = (σ₂.view (gemmProd cfg r ch k)).regs := by
    simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view (gemmProd cfg r ch k)).pids = (σ₂.view (gemmProd cfg r ch k)).pids := by
    simpa using congrArg BlockState.pids hl'
  have hu : (σ₁.view (gemmProd cfg r ch k)).undef = (σ₂.view (gemmProd cfg r ch k)).undef := by
    simpa using congrArg BlockState.undef hl'
  have hn : (σ₁.view (gemmProd cfg r ch k)).numPids = (σ₂.view (gemmProd cfg r ch k)).numPids := by
    simpa using congrArg BlockState.numPids hl'
  unfold DistState.SameLocal
  rw [hv1, hv2]
  simp only [BlockState.setReg]
  cases h1 : σ₁.view (gemmProd cfg r ch k)
  cases h2 : σ₂.view (gemmProd cfg r ch k)
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem setView_gemmProdEntered_eq (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState) (v : Int) (b : BlockState)
    (hp : b.pids = DistState.programIds [2 * ch.val + k.val])
    (hu : b.undef = (σ.context (gemmProd cfg r ch k)).undef)
    (hn : b.numPids = (σ.context (gemmProd cfg r ch k)).numPids)
    (hcell1 : ∀ q, ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).cell q =
      (gemmProdEntered cfg r ch k v σ).cell q)
    (hcell2 : ∀ q, (σ.setView (gemmProd cfg r ch k) b).cell q = σ.cell q) :
    (gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b =
      σ.setView (gemmProd cfg r ch k) b := by
  have hvEnt : (gemmProdEntered cfg r ch k v σ).view (gemmProd cfg r ch k) =
      (σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl σ _ rfl rfl rfl
  have huEnt : ((gemmProdEntered cfg r ch k v σ).context (gemmProd cfg r ch k)).undef =
      (σ.context (gemmProd cfg r ch k)).undef := by
    have h := congrArg BlockState.undef hvEnt
    change ((gemmProdEntered cfg r ch k v σ).context (gemmProd cfg r ch k)).undef = _ at h; exact h
  have hnEnt : ((gemmProdEntered cfg r ch k v σ).context (gemmProd cfg r ch k)).numPids =
      (σ.context (gemmProd cfg r ch k)).numPids := by
    have h := congrArg BlockState.numPids hvEnt
    change ((gemmProdEntered cfg r ch k v σ).context (gemmProd cfg r ch k)).numPids = _ at h; exact h
  have hvA : ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).view (gemmProd cfg r ch k) = b :=
    DistState.view_setView (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl
      (gemmProdEntered cfg r ch k v σ) b hp (hu.trans huEnt.symm) (hn.trans hnEnt.symm)
  have hvB : (σ.setView (gemmProd cfg r ch k) b).view (gemmProd cfg r ch k) = b :=
    DistState.view_setView (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl σ b hp hu hn
  have hnum : ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).numRanks =
      (σ.setView (gemmProd cfg r ch k) b).numRanks := rfl
  have hcell : ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).cell =
      (σ.setView (gemmProd cfg r ch k) b).cell := by
    funext q; rw [hcell1 q, (gemmProdEntered_props cfg r ch k σ v).1 q, hcell2 q]
  have hctx : ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).context =
      (σ.setView (gemmProd cfg r ch k) b).context := by
    funext y
    by_cases hy : y = gemmProd cfg r ch k
    · subst hy
      have hr : (((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).context
            (gemmProd cfg r ch k)).regs =
          ((σ.setView (gemmProd cfg r ch k) b).context (gemmProd cfg r ch k)).regs :=
        (congrArg BlockState.regs hvA).trans (congrArg BlockState.regs hvB).symm
      have hu' : (((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).context
            (gemmProd cfg r ch k)).undef =
          ((σ.setView (gemmProd cfg r ch k) b).context (gemmProd cfg r ch k)).undef :=
        (congrArg BlockState.undef hvA).trans (congrArg BlockState.undef hvB).symm
      have hn' : (((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).context
            (gemmProd cfg r ch k)).numPids =
          ((σ.setView (gemmProd cfg r ch k) b).context (gemmProd cfg r ch k)).numPids :=
        (congrArg BlockState.numPids hvA).trans (congrArg BlockState.numPids hvB).symm
      cases c1 : ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b).context (gemmProd cfg r ch k)
      cases c2 : (σ.setView (gemmProd cfg r ch k) b).context (gemmProd cfg r ch k)
      rw [c1, c2] at hr hu' hn'; simp only at hr hu' hn'
      cases hr; cases hu'; cases hn'; rfl
    · cases hyc : y.cta? with
      | none =>
        cases y with
        | rank _ => rfl
        | cta _ | group _ _ | thread _ _ _ => simp [Agent.cta?] at hyc
      | some _ =>
        rw [setView_context_ne hyc hy, setView_context_ne hyc hy]
        unfold gemmProdEntered
        exact setView_context_ne hyc hy σ _
  cases hA : (gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b
  cases hB : σ.setView (gemmProd cfg r ch k) b
  rw [hA, hB] at hnum hcell hctx; simp only at hnum hcell hctx
  subst hnum; subst hcell; subst hctx; rfl

/-- Counter site group selected by `relOnly`: `false` = repaired GPU `acq_rel` (`d5GemmProdBody`),
`true` = pinned release-only GPU `release` (`d5GemmProdRelOnlyBody`). -/
def gProdCounterMode (relOnly : Bool) (r : Fin 2) (ch : Nat) : SiteGroup :=
  if relOnly then gProdCounterRelOnly r ch else gProdCounter r ch

/-- Cursor of `d5GemmProdBody` (`relOnly = false`) or `d5GemmProdRelOnlyBody` (`relOnly = true`). -/
def gemmCursorOfMode (cfg : GemmConfig) (relOnly : Bool) (r : Fin 2) (ch : Nat) : GemmProdPC → Cursor
  | .counter => (if relOnly then d5GemmProdRelOnlyBody cfg else d5GemmProdBody cfg).start
  | pc => gemmCursorOf cfg r ch pc

private theorem gemmProd_seg_counter_eq (cfg : GemmConfig) (relOnly : Bool) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k))) :
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOfMode cfg relOnly r ch.val .counter)).run σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).run σ ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOfMode cfg relOnly r ch.val .counter)).reads σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).reads σ ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOfMode cfg relOnly r ch.val .counter)).writes σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).writes σ ∧
    (agentProgramLocal (gemmProdArgs cfg r ch k)).next (gemmCursorOfMode cfg relOnly r ch.val .counter) σ =
      .emitGroup ((gProdCounterMode relOnly r ch.val).head.emission (gemmProd cfg r ch k)) []
        ((gemmAfterCounterCursor cfg).resume (gProdCounterMode relOnly r ch.val)) := by
  have hprep : ∃ cut,
      (gemmCursorOfMode cfg relOnly r ch.val .counter).prepare (gemmProdArgs cfg r ch k)
        (σ.view (gemmProd cfg r ch k)) = some cut ∧
      cut.evaluated.code = gemmCut0Code cfg ∧
      cut.next = some (gProdCounterMode relOnly r ch.val, gemmAfterCounterCursor cfg) := by
    cases relOnly
    · exact gemmProd_cut0_prepare cfg r ch k (σ.view (gemmProd cfg r ch k)) hg
    · exact gemmRelOnly_cut0_prepare cfg r ch k (σ.view (gemmProd cfg r ch k)) hg
  obtain ⟨cut, hp, hcode, hnext⟩ := hprep
  have hret : (gemmCursorOfMode cfg relOnly r ch.val .counter).returned = none := by
    cases relOnly <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((gemmCursorOfMode cfg relOnly r ch.val .counter).prepare (gemmProdArgs cfg r ch k)
        (σ.view (gemmProd cfg r ch k))).bind
      (fun c => (if (gemmCursorOfMode cfg relOnly r ch.val .counter).returned.isNone then some σ else none).bind
        fun st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).run st) = _
    rw [hp, hret]; simp [hcode]
  · change (match (gemmCursorOfMode cfg relOnly r ch.val .counter).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmCursorOfMode cfg relOnly r ch.val .counter).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match (gemmCursorOfMode cfg relOnly r ch.val .counter).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmCursorOfMode cfg relOnly r ch.val .counter).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match ((gemmCursorOfMode cfg relOnly r ch.val .counter).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (gemmProd cfg r ch k))
          (group.tail.map (SiteEvent.emission (gemmProd cfg r ch k))) (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]; cases relOnly <;> rfl

private theorem gemmProd_seg_afterFirst_eq (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))) :
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .afterFirst)).run σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).run (gemmProdEntered cfg r ch k 0 σ) ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .afterFirst)).reads σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).reads (gemmProdEntered cfg r ch k 0 σ) ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .afterFirst)).writes σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).writes (gemmProdEntered cfg r ch k 0 σ) ∧
    (agentProgramLocal (gemmProdArgs cfg r ch k)).next (gemmCursorOf cfg r ch.val .afterFirst) σ = .finish := by
  obtain ⟨cut, hp, hcode, hnext⟩ := gemmProd_cut1_first_prepare cfg r ch k (σ.view (gemmProd cfg r ch k)) hg
  have hent := gemm_enter_afterFirst cfg r ch.val (chunk_cases' ch) (σ.view (gemmProd cfg r ch k))
  have hret : (gemmAfterFirstCursor cfg r ch.val).returned.isNone = Bool.false := by
    rcases chunk_cases' ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl
    · rw [h1]; fin_cases r <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k)
        (σ.view (gemmProd cfg r ch k))).bind
      (fun c => (if (gemmAfterFirstCursor cfg r ch.val).returned.isNone then some σ
                 else ((gemmAfterFirstCursor cfg r ch.val).enter (σ.view (gemmProd cfg r ch k))).map
                   (σ.setView (gemmProd cfg r ch k))).bind
        fun st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).run st) = _
    rw [hp, hret, hent]; simp [hcode, gemmProdEntered]
  · change (match (gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmAfterFirstCursor cfg r ch.val).returned.isNone then some σ
         else ((gemmAfterFirstCursor cfg r ch.val).enter (σ.view (gemmProd cfg r ch k))).map
           (σ.setView (gemmProd cfg r ch k))) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, gemmProdEntered]
  · change (match (gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmAfterFirstCursor cfg r ch.val).returned.isNone then some σ
         else ((gemmAfterFirstCursor cfg r ch.val).enter (σ.view (gemmProd cfg r ch k))).map
           (σ.setView (gemmProd cfg r ch k))) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, gemmProdEntered]
  · change (match ((gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (gemmProd cfg r ch k))
          (group.tail.map (SiteEvent.emission (gemmProd cfg r ch k))) (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]

private theorem gemmProd_seg_afterLast_eq (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))) :
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .afterLast)).run σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).run (gemmProdEntered cfg r ch k 1 σ) ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .afterLast)).reads σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).reads (gemmProdEntered cfg r ch k 1 σ) ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .afterLast)).writes σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).writes (gemmProdEntered cfg r ch k 1 σ) ∧
    (agentProgramLocal (gemmProdArgs cfg r ch k)).next (gemmCursorOf cfg r ch.val .afterLast) σ =
      .emitGroup ((gProdBarrier r ch.val).head.emission (gemmProd cfg r ch k)) []
        ((gemmAfterBarrierCursor cfg).resume (gProdBarrier r ch.val)) := by
  obtain ⟨cut, hp, hcode, hnext⟩ := gemmProd_cut1_last_prepare cfg r ch k (σ.view (gemmProd cfg r ch k)) hg
  have hent := gemm_enter_afterLast cfg r ch.val (chunk_cases' ch) (σ.view (gemmProd cfg r ch k))
  have hret : (gemmAfterLastCursor cfg r ch.val).returned.isNone = Bool.false := by
    rcases chunk_cases' ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl
    · rw [h1]; fin_cases r <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k)
        (σ.view (gemmProd cfg r ch k))).bind
      (fun c => (if (gemmAfterLastCursor cfg r ch.val).returned.isNone then some σ
                 else ((gemmAfterLastCursor cfg r ch.val).enter (σ.view (gemmProd cfg r ch k))).map
                   (σ.setView (gemmProd cfg r ch k))).bind
        fun st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).run st) = _
    rw [hp, hret, hent]; simp [hcode, gemmProdEntered]
  · change (match (gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmAfterLastCursor cfg r ch.val).returned.isNone then some σ
         else ((gemmAfterLastCursor cfg r ch.val).enter (σ.view (gemmProd cfg r ch k))).map
           (σ.setView (gemmProd cfg r ch k))) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, gemmProdEntered]
  · change (match (gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmAfterLastCursor cfg r ch.val).returned.isNone then some σ
         else ((gemmAfterLastCursor cfg r ch.val).enter (σ.view (gemmProd cfg r ch k))).map
           (σ.setView (gemmProd cfg r ch k))) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, gemmProdEntered]
  · change (match ((gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (gemmProd cfg r ch k))
          (group.tail.map (SiteEvent.emission (gemmProd cfg r ch k))) (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]; rfl

private theorem gemmProd_seg_reset_eq (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))) :
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .reset)).run σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).run σ ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .reset)).reads σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).reads σ ∧
    ((agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOf cfg r ch.val .reset)).writes σ =
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).writes σ ∧
    (agentProgramLocal (gemmProdArgs cfg r ch k)).next (gemmCursorOf cfg r ch.val .reset) σ = .finish := by
  obtain ⟨cut, hp, hcode, hnext⟩ := gemmProd_cut2_reset_prepare cfg r ch k (σ.view (gemmProd cfg r ch k)) hg
  have hret : (gemmResetCursor cfg r ch.val).returned = none := by
    rcases chunk_cases' ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl
    · rw [h1]; fin_cases r <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k)
        (σ.view (gemmProd cfg r ch k))).bind
      (fun c => (if (gemmResetCursor cfg r ch.val).returned.isNone then some σ else none).bind
        fun st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).run st) = _
    rw [hp, hret]; simp [hcode]
  · change (match (gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmResetCursor cfg r ch.val).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match (gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k)),
        (if (gemmResetCursor cfg r ch.val).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (gemmProd cfg r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match ((gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k)
          (σ.view (gemmProd cfg r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (gemmProd cfg r ch k))
          (group.tail.map (SiteEvent.emission (gemmProd cfg r ch k))) (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]

private def mapGemmProdNext (pc : GemmProdPC) : Next Cursor → Next GemmProdPC
  | .finish => .finish
  | .emitGroup h t _ =>
    match pc with
    | .counter => .emitGroup h t (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
    | .afterLast => .emitGroup h t (fun _ => .reset)
    | .afterFirst | .reset => .finish

open Classical in
/-- Guarded `agentProgramLocal`-backed compiled GEMM producer program parameterized by `relOnly`:
- `relOnly = false`: repaired `d5GemmProdBody cfg` (GPU `acq_rel` on `gemm_counter`);
- `relOnly = true`: pinned release-only `d5GemmProdRelOnlyBody cfg` (GPU `release` on `gemm_counter`). -/
def gemmProdProgramMode (cfg : GemmConfig) (relOnly : Bool) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) : AgentProgram GemmProdPC where
  segment pc :=
    let base := (agentProgramLocal (gemmProdArgs cfg r ch k)).segment (gemmCursorOfMode cfg relOnly r ch.val pc)
    match pc with
    | .counter =>
      { agent := gemmProd cfg r ch k
        run := fun σ => if GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) then base.run σ else none
        reads := fun σ =>
          if GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) then
            base.reads σ ∪ gemmCut0GuardAddrs r k
          else gemmCut0GuardAddrs r k
        writes := fun σ => if GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) then base.writes σ else ∅ }
    | _ =>
      { agent := gemmProd cfg r ch k
        run := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then base.run σ else none
        reads := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then base.reads σ else ∅
        writes := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then base.writes σ else ∅ }
  next pc σ :=
    if GemmPcGuard cfg ch k pc (σ.view (gemmProd cfg r ch k)) then
      mapGemmProdNext pc ((agentProgramLocal (gemmProdArgs cfg r ch k)).next
        (gemmCursorOfMode cfg relOnly r ch.val pc) σ)
    else .finish

/-- Repaired compiled GEMM producer program (`d5GemmProdBody cfg`). -/
abbrev gemmProdProgram (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) : AgentProgram GemmProdPC :=
  gemmProdProgramMode cfg Bool.false r ch k

theorem gemmProdProgramMode_next_of_guard (cfg : GemmConfig) (relOnly : Bool) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (pc : GemmProdPC) (σ : DistState)
    (hg : GemmPcGuard cfg ch k pc (σ.view (gemmProd cfg r ch k))) :
    (gemmProdProgramMode cfg relOnly r ch k).next pc σ =
      match pc with
      | .counter => .emitGroup ((gProdCounterMode relOnly r ch.val).head.emission (gemmProd cfg r ch k)) []
          (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
      | .afterFirst => .finish
      | .afterLast => .emitGroup ((gProdBarrier r ch.val).head.emission (gemmProd cfg r ch k)) [] (fun _ => .reset)
      | .reset => .finish := by
  cases pc with
  | counter =>
    have h := gemmProd_seg_counter_eq cfg relOnly r ch k σ hg
    simp only [gemmProdProgramMode]
    rw [if_pos hg, h.2.2.2]; rfl
  | afterFirst =>
    have h := gemmProd_seg_afterFirst_eq cfg r ch k σ hg
    simp only [gemmProdProgramMode]
    rw [if_pos hg]
    simp only [gemmCursorOfMode]
    rw [h.2.2.2]; rfl
  | afterLast =>
    have h := gemmProd_seg_afterLast_eq cfg r ch k σ hg
    simp only [gemmProdProgramMode]
    rw [if_pos hg]
    simp only [gemmCursorOfMode]
    rw [h.2.2.2]; rfl
  | reset =>
    have h := gemmProd_seg_reset_eq cfg r ch k σ hg
    simp only [gemmProdProgramMode]
    rw [if_pos hg]
    simp only [gemmCursorOfMode]
    rw [h.2.2.2]; rfl

theorem gemmProdProgramMode_nextLocal (cfg : GemmConfig) (relOnly : Bool) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    (gemmProdProgramMode cfg relOnly r ch k).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | counter =>
    have hagG : DistState.AgreesOn (gemmCut0GuardAddrs r k) σ τ := by
      intro q hq
      apply hag q
      by_cases hg : GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k))
      · simp only [gemmProdProgramMode, hg, ↓reduceIte]; exact Or.inr hq
      · simp only [gemmProdProgramMode, hg, ↓reduceIte]; exact hq
    have hiff := gemmCut0Ready_of_agree (cfg := cfg) (r := r) (ch := ch) (k := k) hagG hloc
    by_cases hg : GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k))
    · have hg2 := hiff.mp hg
      rw [gemmProdProgramMode_next_of_guard cfg relOnly r ch k .counter σ hg,
          gemmProdProgramMode_next_of_guard cfg relOnly r ch k .counter τ hg2]
    · have hg2 : ¬ GemmCut0Ready cfg ch k (τ.view (gemmProd cfg r ch k)) := fun h => hg (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, hg, hg2]
  | afterFirst =>
    have hiff := gemmProdGuard_of_sameLocal (a := gemmProd cfg r ch k) (ch := ch.val) hloc
    by_cases hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))
    · have hg2 := hiff.mp hg
      rw [gemmProdProgramMode_next_of_guard cfg relOnly r ch k .afterFirst σ hg,
          gemmProdProgramMode_next_of_guard cfg relOnly r ch k .afterFirst τ hg2]
    · have hg2 : ¬ GemmProdGuard ch.val (τ.view (gemmProd cfg r ch k)) := fun h => hg (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, hg, hg2]
  | afterLast =>
    have hiff := gemmProdGuard_of_sameLocal (a := gemmProd cfg r ch k) (ch := ch.val) hloc
    by_cases hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))
    · have hg2 := hiff.mp hg
      rw [gemmProdProgramMode_next_of_guard cfg relOnly r ch k .afterLast σ hg,
          gemmProdProgramMode_next_of_guard cfg relOnly r ch k .afterLast τ hg2]
    · have hg2 : ¬ GemmProdGuard ch.val (τ.view (gemmProd cfg r ch k)) := fun h => hg (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, hg, hg2]
  | reset =>
    have hiff := gemmProdGuard_of_sameLocal (a := gemmProd cfg r ch k) (ch := ch.val) hloc
    by_cases hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))
    · have hg2 := hiff.mp hg
      rw [gemmProdProgramMode_next_of_guard cfg relOnly r ch k .reset σ hg,
          gemmProdProgramMode_next_of_guard cfg relOnly r ch k .reset τ hg2]
    · have hg2 : ¬ GemmProdGuard ch.val (τ.view (gemmProd cfg r ch k)) := fun h => hg (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, hg, hg2]

open Classical in
private theorem guarded_mem_footprintSound (a : Agent) (G : Set Addr) (Q : DistState → Prop)
    (hQ : ∀ σ₁ σ₂, DistState.AgreesOn G σ₁ σ₂ → DistState.SameLocal a σ₁ σ₂ → (Q σ₁ ↔ Q σ₂))
    (base : Segment) (hagent : base.agent = a) (hfs : base.FootprintSound) :
    ({ agent := a
       run := fun σ => if Q σ then base.run σ else none
       reads := fun σ => if Q σ then base.reads σ ∪ G else G
       writes := fun σ => if Q σ then base.writes σ else ∅ } : Segment).FootprintSound := by
  constructor
  · intro σ σ' hrun q hq
    by_cases hp : Q σ
    · simp only [hp, ↓reduceIte] at hrun hq; exact hfs.frame σ σ' hrun q hq
    · simp [hp] at hrun
  · intro σ σ' hrun
    by_cases hp : Q σ
    · simp only [hp, ↓reduceIte] at hrun; simpa [hagent] using hfs.confined σ σ' hrun
    · simp [hp] at hrun
  · intro σ₁ σ₂ hag hloc
    have hagG : DistState.AgreesOn G σ₁ σ₂ := by
      intro q hq
      apply hag q
      by_cases hp : Q σ₁
      · simp only [hp, ↓reduceIte]; exact Or.inr hq
      · simp only [hp, ↓reduceIte]; exact hq
    have hiff := hQ σ₁ σ₂ hagG hloc
    by_cases hp : Q σ₁
    · have hp2 := hiff.mp hp
      simp only [hp, hp2, ↓reduceIte] at hag ⊢
      have hagB : DistState.AgreesOn (base.reads σ₁) σ₁ σ₂ := fun q hq => hag q (Or.inl hq)
      have hloc' : DistState.SameLocal base.agent σ₁ σ₂ := by simpa [hagent] using hloc
      obtain ⟨hr, hw, hdet⟩ := hfs.reads_determine σ₁ σ₂ hagB hloc'
      exact ⟨by rw [hr], hw, fun σ₁' hrun₁ => by
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', hrun₂, hagW, by simpa [hagent] using hlocW⟩⟩
    · have hp2 : ¬ Q σ₂ := fun h => hp (hiff.mpr h)
      refine ⟨by simp [hp, hp2], by simp [hp, hp2], fun σ₁' hrun₁ => by simp [hp] at hrun₁⟩

open Classical in
private theorem guarded_local_footprintSound (a : Agent) (Q : DistState → Prop)
    (hQ : ∀ σ₁ σ₂, DistState.SameLocal a σ₁ σ₂ → (Q σ₁ ↔ Q σ₂))
    (base : Segment) (hagent : base.agent = a) (hfs : base.FootprintSound) :
    ({ agent := a
       run := fun σ => if Q σ then base.run σ else none
       reads := fun σ => if Q σ then base.reads σ else ∅
       writes := fun σ => if Q σ then base.writes σ else ∅ } : Segment).FootprintSound := by
  constructor
  · intro σ σ' hrun q hq
    by_cases hp : Q σ
    · simp only [hp, ↓reduceIte] at hrun hq; exact hfs.frame σ σ' hrun q hq
    · simp [hp] at hrun
  · intro σ σ' hrun
    by_cases hp : Q σ
    · simp only [hp, ↓reduceIte] at hrun; simpa [hagent] using hfs.confined σ σ' hrun
    · simp [hp] at hrun
  · intro σ₁ σ₂ hag hloc
    have hiff := hQ σ₁ σ₂ hloc
    by_cases hp : Q σ₁
    · have hp2 := hiff.mp hp
      simp only [hp, hp2, ↓reduceIte] at hag ⊢
      have hloc' : DistState.SameLocal base.agent σ₁ σ₂ := by simpa [hagent] using hloc
      obtain ⟨hr, hw, hdet⟩ := hfs.reads_determine σ₁ σ₂ hag hloc'
      exact ⟨hr, hw, fun σ₁' hrun₁ => by
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', hrun₂, hagW, by simpa [hagent] using hlocW⟩⟩
    · have hp2 : ¬ Q σ₂ := fun h => hp (hiff.mpr h)
      refine ⟨by simp [hp, hp2], by simp [hp, hp2], fun σ₁' hrun₁ => by simp [hp] at hrun₁⟩

private theorem gemm_entered_pure_footprintSound (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (v : Int) (code : List Stmt)
    (hfoot : ∀ b, stmtsFoot code b = (∅, ∅))
    (hpres : ∀ b b', stepStmts code b = some b' →
      b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids) :
    ({ agent := gemmProd cfg r ch k
       run := fun σ => (Segment.ofStmts (gemmProd cfg r ch k) code).run (gemmProdEntered cfg r ch k v σ)
       reads := fun σ => (Segment.ofStmts (gemmProd cfg r ch k) code).reads (gemmProdEntered cfg r ch k v σ)
       writes := fun σ => (Segment.ofStmts (gemmProd cfg r ch k) code).writes (gemmProdEntered cfg r ch k v σ) } :
      Segment).FootprintSound := by
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl code
  constructor
  · intro σ σ' hrun q hq
    exact (hseg.frame (gemmProdEntered cfg r ch k v σ) σ' hrun q hq).trans
      ((gemmProdEntered_props cfg r ch k σ v).1 q)
  · intro σ σ' hrun
    constructor
    · rw [Segment.ofStmts_run_view] at hrun
      obtain ⟨b', hb', rfl⟩ := Option.map_eq_some_iff.mp hrun
      have hv0 : (gemmProdEntered cfg r ch k v σ).view (gemmProd cfg r ch k) =
          (σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
        DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl σ _ rfl rfl rfl
      have hp := hpres _ _ hb'
      rw [hv0] at hp
      have hwA : (Segment.ofStmts (gemmProd cfg r ch k) code).writes (gemmProdEntered cfg r ch k v σ) = ∅ := by
        ext q; simp [Segment.ofStmts, hfoot]
      have hcell1 : ∀ q, ((gemmProdEntered cfg r ch k v σ).setView (gemmProd cfg r ch k) b').cell q =
          (gemmProdEntered cfg r ch k v σ).cell q :=
        fun q => hseg.frame (gemmProdEntered cfg r ch k v σ) _
          (by rw [Segment.ofStmts_run_view, hb']; rfl) q (by rw [hwA]; exact Set.notMem_empty q)
      have hcell2 : ∀ q, (σ.setView (gemmProd cfg r ch k) b').cell q = σ.cell q := by
        have hstep2 : stepStmts (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)
            (σ.view (gemmProd cfg r ch k)) = some b' := by
          rw [stepStmts]
          have hs0 : stepStmt (.assign .int [] "__triton_dist_site0_result" (.constInt v))
              (σ.view (gemmProd cfg r ch k)) =
              some ((σ.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v)) := by
            simp [stepStmt, evalOp]
          rw [hs0]; dsimp only; rw [← hv0]; exact hb'
        have hseg2 := Segment.ofStmts_footprintSound_of_cta
          (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl
          (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)
        have hrun2 : (Segment.ofStmts (gemmProd cfg r ch k)
            (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)).run σ =
            some (σ.setView (gemmProd cfg r ch k) b') := by
          rw [Segment.ofStmts_run_view, hstep2]; rfl
        have hw2 : (Segment.ofStmts (gemmProd cfg r ch k)
            (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)).writes σ = ∅ := by
          ext q; simp [Segment.ofStmts, stmtsFoot, stmtFoot, opReads, stepStmt, evalOp, Foot.seq, hfoot]
        exact fun q => hseg2.frame σ _ hrun2 q (by rw [hw2]; exact Set.notMem_empty q)
      exact ⟨b', setView_gemmProdEntered_eq cfg r ch k σ v b' hp.2.1 hp.2.2.1 hp.2.2.2 hcell1 hcell2⟩
    · intro b hb1 hb2
      have hne : b ≠ gemmProd cfg r ch k := fun heq => hb1 (by subst heq; simp [gemmProd, Agent.within])
      exact sameLocal_trans' ((gemmProdEntered_props cfg r ch k σ v).2.1 b hne)
        ((hseg.confined (gemmProdEntered cfg r ch k v σ) σ' hrun).2 b hb1 hb2)
  · intro σ₁ σ₂ hag hloc
    have hag' : DistState.AgreesOn
        ((Segment.ofStmts (gemmProd cfg r ch k) code).reads (gemmProdEntered cfg r ch k v σ₁))
        (gemmProdEntered cfg r ch k v σ₁) (gemmProdEntered cfg r ch k v σ₂) := fun q hq => by
      rw [(gemmProdEntered_props cfg r ch k σ₁ v).1 q, (gemmProdEntered_props cfg r ch k σ₂ v).1 q]
      exact hag q hq
    exact hseg.reads_determine (gemmProdEntered cfg r ch k v σ₁) (gemmProdEntered cfg r ch k v σ₂)
      hag' (gemmProdEntered_sameLocal_congr cfg r ch k v hloc)

open Classical in
theorem gemmProdProgramMode_footprintSound (cfg : GemmConfig) (relOnly : Bool) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (pc : GemmProdPC) :
    ((gemmProdProgramMode cfg relOnly r ch k).segment pc).FootprintSound := by
  have hP1 : ∀ σ₁ σ₂, DistState.SameLocal (gemmProd cfg r ch k) σ₁ σ₂ →
      (GemmProdGuard ch.val (σ₁.view (gemmProd cfg r ch k)) ↔
        GemmProdGuard ch.val (σ₂.view (gemmProd cfg r ch k))) :=
    fun _ _ hl => gemmProdGuard_of_sameLocal hl
  cases pc with
  | counter =>
    have heq : (gemmProdProgramMode cfg relOnly r ch k).segment .counter =
        { agent := gemmProd cfg r ch k
          run := fun σ => if GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).run σ else none
          reads := fun σ => if GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).reads σ ∪ gemmCut0GuardAddrs r k
            else gemmCut0GuardAddrs r k
          writes := fun σ => if GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).writes σ else ∅ } := by
      simp only [gemmProdProgramMode]
      congr 1 <;> (funext σ; by_cases hg : GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) <;>
        simp [hg, gemmProd_seg_counter_eq cfg relOnly r ch k σ])
    rw [heq]
    exact guarded_mem_footprintSound (gemmProd cfg r ch k) (gemmCut0GuardAddrs r k)
      (fun σ => GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)))
      (fun _ _ hag hl => gemmCut0Ready_of_agree hag hl)
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)) rfl
      (Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl _)
  | afterFirst =>
    have heq : (gemmProdProgramMode cfg relOnly r ch k).segment .afterFirst =
        { agent := gemmProd cfg r ch k
          run := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).run
              (gemmProdEntered cfg r ch k 0 σ) else none
          reads := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).reads
              (gemmProdEntered cfg r ch k 0 σ) else ∅
          writes := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).writes
              (gemmProdEntered cfg r ch k 0 σ) else ∅ } := by
      simp only [gemmProdProgramMode, gemmCursorOfMode]
      congr 1 <;> (funext σ; by_cases hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) <;>
        simp [hg, gemmProd_seg_afterFirst_eq cfg r ch k σ])
    rw [heq]
    exact guarded_local_footprintSound (gemmProd cfg r ch k)
      (fun σ => GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))) hP1 _ rfl
      (gemm_entered_pure_footprintSound cfg r ch k 0 (gemmCut1FirstCode cfg)
        (gemmCut1First_foot cfg) (fun _ _ h => gemmCut1First_step_preserves cfg h))
  | afterLast =>
    have heq : (gemmProdProgramMode cfg relOnly r ch k).segment .afterLast =
        { agent := gemmProd cfg r ch k
          run := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).run
              (gemmProdEntered cfg r ch k 1 σ) else none
          reads := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).reads
              (gemmProdEntered cfg r ch k 1 σ) else ∅
          writes := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).writes
              (gemmProdEntered cfg r ch k 1 σ) else ∅ } := by
      simp only [gemmProdProgramMode, gemmCursorOfMode]
      congr 1 <;> (funext σ; by_cases hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) <;>
        simp [hg, gemmProd_seg_afterLast_eq cfg r ch k σ])
    rw [heq]
    exact guarded_local_footprintSound (gemmProd cfg r ch k)
      (fun σ => GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))) hP1 _ rfl
      (gemm_entered_pure_footprintSound cfg r ch k 1 (gemmCut1LastCode cfg)
        (gemmCut1Last_foot cfg) (fun _ _ h => gemmCut1Last_step_meta cfg h))
  | reset =>
    have heq : (gemmProdProgramMode cfg relOnly r ch k).segment .reset =
        { agent := gemmProd cfg r ch k
          run := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).run σ else none
          reads := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).reads σ else ∅
          writes := fun σ => if GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) then
            (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).writes σ else ∅ } := by
      simp only [gemmProdProgramMode, gemmCursorOfMode]
      congr 1 <;> (funext σ; by_cases hg : GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k)) <;>
        simp [hg, gemmProd_seg_reset_eq cfg r ch k σ])
    rw [heq]
    exact guarded_local_footprintSound (gemmProd cfg r ch k)
      (fun σ => GemmProdGuard ch.val (σ.view (gemmProd cfg r ch k))) hP1
      (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)) rfl
      (Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl _)

private theorem emptySeg_footprintSound (a : Agent) :
    ({ agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound :=
  ⟨fun _ _ h => (by cases h), fun _ _ h => (by cases h), fun _ _ _ _ => ⟨rfl, rfl, fun _ h => (by cases h)⟩⟩

/-- Lift a `GemmProdPC` program to `CompiledGemmPC twoChunks` (`Sum.inl`). -/
def liftGemmProd {twoChunks : Bool} (p : AgentProgram GemmProdPC) (a : Agent) :
    AgentProgram (CompiledGemmPC twoChunks) where
  segment
    | .inl pc => p.segment pc
    | .inr _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next
    | .inl pc, σ => match p.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inl (k vs))
    | .inr _, _ => .finish

/-- Lift a `ScaledPC twoChunks` consumer program to `CompiledGemmPC twoChunks` (`Sum.inr`). -/
def liftGemmCons {twoChunks : Bool} (q : AgentProgram (ScaledPC twoChunks)) (a : Agent) :
    AgentProgram (CompiledGemmPC twoChunks) where
  segment
    | .inr pc => q.segment pc
    | .inl _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next
    | .inr pc, σ => match q.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inr (k vs))
    | .inl _, _ => .finish

def idleCompiledGemm {twoChunks : Bool} (a : Agent) : AgentProgram (CompiledGemmPC twoChunks) where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

private theorem liftGemmProd_nextLocal {twoChunks : Bool} {p : AgentProgram GemmProdPC} {a : Agent}
    (hp : p.NextLocal) : (liftGemmProd (twoChunks := twoChunks) p a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl pc => simp [liftGemmProd, hp pc σ τ hag hloc]
  | inr _ => rfl

private theorem liftGemmCons_nextLocal {twoChunks : Bool} {q : AgentProgram (ScaledPC twoChunks)} {a : Agent}
    (hq : q.NextLocal) : (liftGemmCons q a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl _ => rfl
  | inr pc => simp [liftGemmCons, hq pc σ τ hag hloc]

private theorem liftGemmProd_footprintSound {twoChunks : Bool} {p : AgentProgram GemmProdPC} {a : Agent}
    (hp : ∀ pc, (p.segment pc).FootprintSound) (pc : CompiledGemmPC twoChunks) :
    ((liftGemmProd p a).segment pc).FootprintSound := by
  cases pc with
  | inl pc => exact hp pc
  | inr _ => exact emptySeg_footprintSound a

private theorem liftGemmCons_footprintSound {twoChunks : Bool} {q : AgentProgram (ScaledPC twoChunks)} {a : Agent}
    (hq : ∀ pc, (q.segment pc).FootprintSound) (pc : CompiledGemmPC twoChunks) :
    ((liftGemmCons q a).segment pc).FootprintSound := by
  cases pc with
  | inl _ => exact emptySeg_footprintSound a
  | inr pc => exact hq pc

/-- Parameterized unified launch (`relOnly = false`: repaired `d5GemmProdBody cfg`;
`relOnly = true`: pinned release-only `d5GemmProdRelOnlyBody cfg`), composed with the repaired
`P`-CTA × `N_CHUNKS ∈ {1, 2}` consumer `ScaledConsumer.scaledLaunch`. -/
def compiledGemmLaunchMode (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites) :
    Launch (CompiledGemmPC cfg.twoChunks) where
  start a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeGemmProdPid cfg.twoChunks pid with
        | some _ => some (.inl .counter)
        | none => none
      else none
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < cfg.P then some (.inr .start) else none else none
    | _ => none
  program a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeGemmProdPid cfg.twoChunks pid with
        | some (ch, k) => liftGemmProd (gemmProdProgramMode cfg relOnly ⟨r, hr⟩ ch k) (gemmProd cfg ⟨r, hr⟩ ch k)
        | none => idleCompiledGemm a
      else idleCompiledGemm a
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < cfg.P then
          liftGemmCons ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta ⟨r, hr⟩ ⟨p, hp⟩))
            (cta ⟨r, hr⟩ ⟨p, hp⟩)
        else idleCompiledGemm a
      else idleCompiledGemm a
    | _ => idleCompiledGemm a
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

/-- **Unified compiled GEMM producer + `P`-CTA consumer `Dist.Launch` (`#1517` Part 3)**,
executing the full compiled `d5GemmProdBody cfg` (`moe_gather_ar_grouped_gemm_kernel`, BF16
elected-thread specialization) alongside `ScaledConsumer.scaledLaunch`. -/
abbrev compiledGemmUnifiedLaunch (cfg : GemmConfig) (w : CellWrites) :
    Launch (CompiledGemmPC cfg.twoChunks) :=
  compiledGemmLaunchMode cfg Bool.false w

/-- **Compiled pinned release-only counter launch** (negative control 3), executing
`d5GemmProdRelOnlyBody cfg` (`semantic="release", scope="gpu"` on `gemm_counter`) alongside
`ScaledConsumer.scaledLaunch`. -/
abbrev compiledGemmRelOnlyLaunch (cfg : GemmConfig) (w : CellWrites) :
    Launch (CompiledGemmPC cfg.twoChunks) :=
  compiledGemmLaunchMode cfg Bool.true w

theorem compiledGemmLaunchMode_start_prod (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    (compiledGemmLaunchMode cfg relOnly w).start (gemmProd cfg r ch k) = some (.inl .counter) := by
  unfold compiledGemmLaunchMode gemmProd; dsimp only
  rw [dif_pos r.isLt, decodeGemmProdPid_spec]

theorem compiledGemmLaunchMode_start_cta (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin cfg.P) :
    (compiledGemmLaunchMode cfg relOnly w).start (cta r p) = some (.inr .start) := by
  unfold compiledGemmLaunchMode cta; dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem compiledGemmLaunchMode_program_prod (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    (compiledGemmLaunchMode cfg relOnly w).program (gemmProd cfg r ch k) =
      liftGemmProd (gemmProdProgramMode cfg relOnly r ch k) (gemmProd cfg r ch k) := by
  unfold compiledGemmLaunchMode gemmProd; dsimp only
  rw [dif_pos r.isLt, decodeGemmProdPid_spec]

theorem compiledGemmLaunchMode_program_cta (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin cfg.P) :
    (compiledGemmLaunchMode cfg relOnly w).program (cta r p) =
      liftGemmCons ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)) (cta r p) := by
  unfold compiledGemmLaunchMode cta; dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem compiledGemmLaunchMode_start_iff (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites) (a : Agent) :
    ((compiledGemmLaunchMode cfg relOnly w).start a).isSome ↔
      (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = gemmProd cfg r ch k) ∨
      (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p) := by
  constructor
  · intro h
    cases a with
    | rank _ | group _ _ => simp [compiledGemmLaunchMode] at h
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [compiledGemmLaunchMode] at h
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [compiledGemmLaunchMode] at h
          split_ifs at h with hr hp
          · exact Or.inr ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩
          · simp at h
          · simp at h
        | cons _ _ => simp [compiledGemmLaunchMode] at h
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [compiledGemmLaunchMode] at h
      | cons pid0 rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [compiledGemmLaunchMode] at h
              split_ifs at h with hr
              · cases hdec : decodeGemmProdPid cfg.twoChunks pid0 with
                | none => simp [hdec] at h
                | some chk =>
                  rcases chk with ⟨ch, k⟩
                  have hpid := (decodeGemmProdPid_eq_some_iff cfg.twoChunks pid0 ch k).mp hdec
                  exact Or.inl ⟨⟨r, hr⟩, ch, k, by simp [gemmProd, hpid]⟩
              · simp at h
            | succ _ => simp [compiledGemmLaunchMode] at h
          | succ _ => simp [compiledGemmLaunchMode] at h
        | cons _ _ => simp [compiledGemmLaunchMode] at h
  · rintro (⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩)
    · rw [compiledGemmLaunchMode_start_prod]; rfl
    · rw [compiledGemmLaunchMode_start_cta]; rfl

/-! #### Unconditional `SoundLaunch` for `compiledGemmLaunchMode` (both `relOnly = false` and `true`) -/

private theorem run_append' {Q : Type} {l : Launch Q} {s m f : Config Q} {c1 c2 : Schedule}
    (r1 : Run l s c1 m) (r2 : Run l m c2 f) : Run l s (c1 ++ c2) f := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact Run.cons st (ih r2)

private theorem hasReg_setReg_ne' {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} {v' : Tile dt' sh'}
    (h : HasReg s nm dt sh v) (hne : nm ≠ nm') :
    HasReg (s.setReg nm' dt' sh' v') nm dt sh v :=
  ⟨by simpa [BlockState.setReg, hne] using h.1,
   fun dt'' sh'' hne' => by simpa [BlockState.setReg, hne] using h.2 dt'' sh'' hne'⟩

private theorem no_inFlight_of_no_init {h : History}
    (hcl : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  intro ⟨t, hpos, _⟩
  have h0 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]; intro ae hae
    obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]; intro hi
    have hpair : ae = (ae.1, .initiate t) := Prod.ext rfl hi
    rw [hpair] at hxe; exact hcl x hx ae.1 t hxe
  unfold Transfer.pending at hpos; omega

private theorem no_pendingFence_of_nil {m : Machine} {e : Emission} (hnil : m.pending = []) :
    ¬ PendingFence m e := by
  intro hpf; rcases hpf with ⟨_, h, _⟩ | ⟨_, _, h, _⟩ <;> rw [hnil] at h <;> cases h

private theorem step_agent_det {Q : Type} {l : Launch Q} {s u1 u2 : Config Q} {a : Agent}
    (h1 : step l s (.agent a) u1) (h2 : step l s (.agent a) u2) : u1 = u2 := by
  cases h1 with
  | segment atPC1 code1 _ _ succ1 =>
    cases h2 with
    | segment atPC2 code2 _ _ succ2 =>
      rw [atPC1] at atPC2; cases atPC2; subst code1; subst code2
      rw [succ1] at succ2; cases succ2; rfl
    | fire atPC2 _ _ => rw [atPC1] at atPC2; cases atPC2
  | fire atPC1 _ ev1 =>
    cases h2 with
    | segment atPC2 _ _ _ _ => rw [atPC1] at atPC2; cases atPC2
    | fire atPC2 _ ev2 =>
      rw [atPC1] at atPC2; cases atPC2
      obtain ⟨rfl, rfl⟩ := FireGroup.deterministic ev1 ev2
      rfl

private theorem fireGroup_singleton' {Q : Type} {l : Launch Q} {a : Agent} {h : Emission}
    {m final : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [h] final vs) :
    ∃ mem' pend' v, Fire l m h mem' pend' v ∧
      final = { mem := mem', history := m.history ++ [.issued a h], pending := pend' } := by
  cases fg with
  | cons _ _ _ hf rest =>
    cases rest with
    | nil => exact ⟨_, _, _, hf, rfl⟩

private theorem fireGroup_singleton_vs {Q : Type} {l : Launch Q} {a : Agent} {h : Emission}
    {m final : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [h] final vs) :
    ∃ mem' pend' v, Fire l m h mem' pend' v ∧
      final = { mem := mem', history := m.history ++ [.issued a h], pending := pend' } ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ hf rest =>
    cases rest with
    | nil => exact ⟨_, _, _, hf, rfl, rfl⟩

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

private def GemmArrProp (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (tr : Trace) :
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

private theorem gemmArrProp_append_left {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {tr : Trace} {x : Agent × Event} {pc : ScaledPC twoChunks}
    (harr : Trace.arrivals (tr ++ [x]) (cta r p) (RepairedSourceConsumer.gridBar r) =
            Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r))
    (hp : GemmArrProp P twoChunks r p tr pc) :
    GemmArrProp P twoChunks r p (tr ++ [x]) pc := by
  cases pc with
  | start => simpa [GemmArrProp, harr] using hp
  | inChunk ch st =>
    cases st with
    | localReduce => exact ⟨by simpa [harr] using hp.1, hp.2.imp id (fun h => List.mem_append_left _ h)⟩
    | preWait | postWait => simpa [GemmArrProp, harr] using hp
    | afterPre | poll0 | poll1 | postArrive | allreduce =>
      exact ⟨by simpa [harr] using hp.1, List.mem_append_left _ hp.2⟩

private theorem gridRoster_gridBar_gemm (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites) (r : Fin 2) :
    (compiledGemmLaunchMode cfg relOnly w).roster (RepairedSourceConsumer.gridBar r) =
      some (gridRoster cfg.P r) := by
  fin_cases r <;> rfl

private def GemmUncondInv (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    (s : Config (CompiledGemmPC cfg.twoChunks)) : Prop :=
  (∀ x ∈ s.history,
    (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
      x.program? = some (gemmProd cfg r ch k) ∧ x.owner = gemmProd cfg r ch k) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), x.program? = some (cta r p) ∧ x.owner = cta r p)) ∧
  (∀ a, (s.pc a).isSome →
    (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = gemmProd cfg r ch k) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
    match s.pc (gemmProd cfg r ch k) with
    | none => True
    | some (.ready (.inl _)) => True
    | some (.ready (.inr _)) => False
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = gemmProd cfg r ch k ∧
      (h = (gProdCounterMode relOnly r ch.val).head.emission (gemmProd cfg r ch k) ∨
       h = (gProdBarrier r ch.val).head.emission (gemmProd cfg r ch k)) ∧
      (∀ vs, ∃ ppc, fn vs = .inl ppc)) ∧
  (∀ (r : Fin 2) (p : Fin cfg.P),
    match s.pc (cta r p) with
    | none => True
    | some (.ready (.inl _)) => False
    | some (.ready (.inr pc)) => activePC p pc = Bool.true ∧ GemmArrProp cfg.P cfg.twoChunks r p s.trace pc
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup cfg.P cfg.twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, fn vs = .inr (fixedCont p pc)) ∧
        GemmArrProp cfg.P cfg.twoChunks r p s.trace pc) ∧
  s.pending = [] ∧
  RosterDiscipline (compiledGemmLaunchMode cfg relOnly w) s.trace

private theorem gemmUncondInv_init (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites) (init : DistState) :
    GemmUncondInv cfg relOnly w ((compiledGemmLaunchMode cfg relOnly w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r ch k => ?_, fun r p => ?_, rfl, ?_⟩
  · have hsome : ((compiledGemmLaunchMode cfg relOnly w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (compiledGemmLaunchMode cfg relOnly w).start a <;> simp [hs] at ha ⊢
    exact (compiledGemmLaunchMode_start_iff cfg relOnly w a).mp hsome
  · simp [Launch.initial, compiledGemmLaunchMode_start_prod]
  · simp [Launch.initial, compiledGemmLaunchMode_start_cta, activePC, GemmArrProp, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

set_option maxHeartbeats 800000 in
private theorem gemmUncondInv_step (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    {s u : Config (CompiledGemmPC cfg.twoChunks)} {chC : Choice}
    (hi : GemmUncondInv cfg relOnly w s)
    (st : step (compiledGemmLaunchMode cfg relOnly w) s chC u) :
    GemmUncondInv cfg relOnly w u := by
  rcases hi with ⟨hhist, hdom, hprod, hcons, hpend, hrost⟩
  cases st with
  | @deliver _ _ _ _ _ outstanding => simp [hpend] at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    have htr : (Machine.mk mem
        (s.history ++ [.segment a
          ((((compiledGemmLaunchMode cfg relOnly w).program a).segment pc).reads s.mem)
          ((((compiledGemmLaunchMode cfg relOnly w).program a).segment pc).writes s.mem)])
        s.pending).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r ch k; rw [atPC] at hcur
      cases pc with
      | inr _ => exact False.elim hcur
      | inl ppc =>
        rw [compiledGemmLaunchMode_program_prod] at success
        have hg : GemmPcGuard cfg ch k ppc (s.mem.view (gemmProd cfg r ch k)) := by
          by_contra hnot
          cases ppc <;> (simp only [GemmPcGuard] at hnot; simp [liftGemmProd, gemmProdProgramMode, hnot] at success)
        have hnx := gemmProdProgramMode_next_of_guard cfg relOnly r ch k ppc s.mem hg
        refine ⟨?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hhist x hx
          · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, ch, k, rfl, rfl⟩
        · intro b hb
          by_cases hba : b = gemmProd cfg r ch k
          · exact Or.inl ⟨r, ch, k, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
        · intro r' ch' k'
          by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq
            simp only [Function.update_self, compiledGemmLaunchMode_program_prod, liftGemmProd, hnx]
            cases ppc with
            | counter => exact ⟨rfl, by cases relOnly <;> rfl, Or.inl rfl, fun vs => ⟨_, rfl⟩⟩
            | afterFirst => trivial
            | afterLast => exact ⟨rfl, rfl, Or.inr rfl, fun vs => ⟨_, rfl⟩⟩
            | reset => trivial
          · simp only [Function.update_of_ne heq]; exact hprod r' ch' k'
        · intro r' p'
          simp only [Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p')), htr]
          exact hcons r' p'
    · have hcur := hcons r p; rw [atPC] at hcur
      cases pc with
      | inl _ => exact False.elim hcur
      | inr cpc =>
        rw [compiledGemmLaunchMode_program_cta] at success
        obtain ⟨hact, hg, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) success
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
        · intro r' ch' k'
          simp only [Function.update_of_ne (gemmProd_ne_cta r' ch' k' r p)]
          exact hprod r' ch' k'
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, compiledGemmLaunchMode_program_cta, liftGemmCons, hnx]
            cases hfg : fixedGroup cfg.P cfg.twoChunks r p cpc with
            | none => simp only [Next.cursor]
            | some g =>
              simp only [Next.cursor]
              refine ⟨trivial, ?_, cpc, g, hact, hfg, rfl, fun _ => rfl, ?_⟩
              · cases cpc with
                | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
                | inChunk c s' =>
                  cases s' with
                  | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; rfl
                  | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; rfl
                  | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
                  | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
                  | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
              · have htrC : (Machine.mk mem
                    (s.history ++ [.segment (cta r p)
                      ((((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).reads s.mem)
                      ((((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes s.mem)])
                    s.pending).trace = s.trace := by
                  simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                simpa [htrC] using hcur.2
          · simp only [Function.update_of_ne heq, htr]; exact hcons r' p'
  | @fire a h t fn final vs atPC owned events =>
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r ch k; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, hwhich, hfn⟩
      obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton' events
      have hpend' : pend' = [] := by
        rcases hwhich with rfl | rfl
        · cases relOnly <;> (simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly, SiteEvent.emission] at hf; cases hf; exact hpend)
        · cases hf; exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued (gemmProd cfg r ch k) h]) pend').trace =
          s.trace ++ [(gemmProd cfg r ch k, h.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have hnoBar : h.event.bump? = none ∧ ∀ c cmp n m, h.event ≠ .wait c cmp n m := by
        rcases hwhich with rfl | rfl
        · cases relOnly <;> simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly, SiteEvent.emission, Event.bump?]
        · simp [gProdBarrier, SiteEvent.emission, Event.bump?]
      have hrost' : RosterDiscipline (compiledGemmLaunchMode cfg relOnly w)
          (s.trace ++ [(gemmProd cfg r ch k, h.event)]) := by
        apply rosterDiscipline_append_one' hrost
        intro c _
        exact ⟨fun b hb _ => by simp [hnoBar.1] at hb,
               fun cmp n m _ hev _ => False.elim (hnoBar.2 c cmp n m hev)⟩
      refine ⟨?_, ?_, ?_, ?_, hpend', by simpa [htr] using hrost'⟩
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, ch, k, rfl, hactA⟩
      · intro b hb
        by_cases hba : b = gemmProd cfg r ch k
        · exact Or.inl ⟨r, ch, k, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
      · intro r' ch' k'
        by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
        · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq
          obtain ⟨ppc, hppc⟩ := hfn vs
          simp [Function.update_self, hppc]
        · simp only [Function.update_of_ne heq]; exact hprod r' ch' k'
      · intro r' p'
        simp only [Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p')), htr]
        have harrSame : Trace.arrivals (s.trace ++ [(gemmProd cfg r ch k, h.event)]) (cta r' p')
            (RepairedSourceConsumer.gridBar r') =
            Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
          rw [trace_arrivals_append_one']; simp [hnoBar.1]
        have hother := hcons r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simp [hpc'] at hother ⊢
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' =>
            cases pc' with
            | inl _ => exact False.elim hother
            | inr cpc' => exact ⟨hother.1, gemmArrProp_append_left harrSame hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', gemmArrProp_append_left harrSame hrest⟩
    · have hcur := hcons r p; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, cpc, g, hactPC, hfg, rfl, hkEq, harr⟩
      obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton' events
      have hpend' : pend' = [] := by
        cases cpc with
        | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; cases hf; exact hpend
        | inChunk c s' =>
          cases s' with
          | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; cases hf; exact hpend
          | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; cases hf; exact hpend
          | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> (cases hfg; cases hf; exact hpend)
          | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; cases hf; exact hpend
          | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; cases hf; exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued (cta r p) (g.head.emission (cta r p))]) pend').trace =
          s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have hrost' : RosterDiscipline (compiledGemmLaunchMode cfg relOnly w)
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
              refine ⟨gridRoster cfg.P r, .atomic .gpu .release, gridRoster_gridBar_gemm cfg relOnly w r,
                gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl, ?_⟩
              rcases harr.2 with h0 | hwait
              · exact Or.inl (by simp [harr.1, h0])
              · exact Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using hwait⟩
            | preWait | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
                exact ⟨gridRoster cfg.P r, .atomic .gpu .release, gridRoster_gridBar_gemm cfg relOnly w r,
                  gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl,
                  Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              exact ⟨gridRoster cfg.P r, .atomic .gpu .release, gridRoster_gridBar_gemm cfg relOnly w r,
                gridRoster_nodup cfg.P r, rfl, cta_mem_gridRoster r p, rfl,
                Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg
              simp [SiteEvent.emission, Event.bump?, gWaitGemmS] at hb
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
              rw [gridRoster_gridBar_gemm] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold GemmArrProp at harr; rw [harr]; omega,
                     by unfold GemmArrProp at harr; rw [harr, gridRoster_length]⟩
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩
              rw [gridRoster_gridBar_gemm] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold GemmArrProp at harr; rw [harr]; omega,
                     by unfold GemmArrProp at harr; rw [harr, gridRoster_length]⟩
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
      · intro r' ch' k'
        simp only [Function.update_of_ne (gemmProd_ne_cta r' ch' k' r p)]
        exact hprod r' ch' k'
      · intro r' p'
        have harrUpd : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
            (cta r' p') (RepairedSourceConsumer.gridBar r') =
            Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') +
              if cta r p = cta r' p' ∧ (g.head.emission (cta r p)).event.bump?.map Bump.counter =
                some (RepairedSourceConsumer.gridBar r') then 1 else 0 :=
          trace_arrivals_append_one' s.trace (cta r p, (g.head.emission (cta r p)).event)
            (cta r' p') (RepairedSourceConsumer.gridBar r')
        rw [htr]
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
          simp only [Function.update_self, hkEq]
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
            refine ⟨by simp [fixedCont, activePC], ?_, Or.inl rfl⟩
            unfold GemmArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC], ?_⟩
              simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC], ?_, List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
              unfold GemmArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
                refine ⟨by simp [fixedCont, activePC, hp0], ?_⟩
                simp only [fixedCont, hp0, GemmArrProp]
                exact ⟨by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd,
                       List.mem_append_left _ harr.2⟩
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                refine ⟨by simp [fixedCont, hp0, activePC], ?_⟩
                simpa [fixedCont, hp0, GemmArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd
            | poll0 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg
              exact ⟨by simpa [fixedCont, activePC] using hactPC,
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd,
                     List.mem_append_left _ harr.2⟩
            | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg
              exact ⟨by simpa [fixedCont, activePC] using hactPC,
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd,
                     List.mem_append_left _ harr.2⟩
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              exact ⟨by simp [fixedCont, activePC],
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd⟩
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              unfold GemmArrProp at harr
              exact ⟨by simp [fixedCont, activePC],
                     by simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd,
                     List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            | allreduce =>
              simp only [fixedGroup] at hfg
              split at hfg
              · rename_i hlt; cases hfg
                refine ⟨by simp [fixedCont, hlt, activePC], ?_⟩
                simp only [fixedCont, hlt, GemmArrProp]
                refine ⟨?_, Or.inr ?_⟩
                · simp only [SiteEvent.emission, gWaitGemmS] at harrUpd ⊢
                  rw [harrUpd]; simp [Event.bump?, harr.1]; omega
                · have hmul : 2 * (ck.val + 1) * cfg.P = (2 * ck.val + 2) * cfg.P := by ring
                  rw [hmul]; exact List.mem_append_left _ harr.2
              · cases hfg
        · simp only [Function.update_of_ne heq]
          have harrSame : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
              (cta r' p') (RepairedSourceConsumer.gridBar r') =
              Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
            simp [harrUpd, Ne.symm heq]
          have hother := hcons r' p'
          cases hpc' : s.pc (cta r' p') with
          | none => simp [hpc'] at hother ⊢
          | some cur =>
            rw [hpc'] at hother
            cases cur with
            | ready pc' =>
              cases pc' with
              | inl _ => exact False.elim hother
              | inr cpc' => exact ⟨hother.1, gemmArrProp_append_left harrSame hother.2⟩
            | waiting h' t' k' =>
              rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
              exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', gemmArrProp_append_left harrSame hrest⟩

private theorem gemmUncondInv_of_run (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites)
    {init : DistState} {sched : Schedule} {f : Config (CompiledGemmPC cfg.twoChunks)}
    (run : Run (compiledGemmLaunchMode cfg relOnly w)
      ((compiledGemmLaunchMode cfg relOnly w).initial init) sched f) :
    GemmUncondInv cfg relOnly w f := by
  have go : ∀ {s u : Config (CompiledGemmPC cfg.twoChunks)} {sc : Schedule},
      Run (compiledGemmLaunchMode cfg relOnly w) s sc u →
      GemmUncondInv cfg relOnly w s → GemmUncondInv cfg relOnly w u := by
    intro s u sc r hi
    induction r with
    | nil => exact hi
    | cons st _ ih => exact ih (gemmUncondInv_step cfg relOnly w hi st)
  exact go run (gemmUncondInv_init cfg relOnly w init)

/-- Unconditional 7-field `SoundLaunch` for `compiledGemmLaunchMode cfg relOnly w`
(covering both the repaired `compiledGemmUnifiedLaunch` and the pinned release-only negative control
`compiledGemmRelOnlyLaunch`). -/
theorem compiledGemmLaunchMode_sound (cfg : GemmConfig) (relOnly : Bool) (w : CellWrites) :
    SoundLaunch (compiledGemmLaunchMode cfg relOnly w) := by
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
          simp only [compiledGemmLaunchMode]
          split_ifs with hr hp
          · exact liftGemmCons_nextLocal (hsc.localNext (cta ⟨r, hr⟩ ⟨p, hp⟩))
          · intro _ _ _ _ _; rfl
          · intro _ _ _ _ _; rfl
        | cons _ _ => intro _ _ _ _ _; rfl
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => intro _ _ _ _ _; rfl
      | cons pid0 rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [compiledGemmLaunchMode]
              split_ifs with hr
              · cases hdec : decodeGemmProdPid cfg.twoChunks pid0 with
                | none => intro _ _ _ _ _; rfl
                | some chk =>
                  exact liftGemmProd_nextLocal (gemmProdProgramMode_nextLocal cfg relOnly ⟨r, hr⟩ chk.1 chk.2)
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
          simp only [compiledGemmLaunchMode]
          split_ifs with hr hp
          · exact liftGemmCons_footprintSound (hsc.footprints (cta ⟨r, hr⟩ ⟨p, hp⟩)) pc
          · exact emptySeg_footprintSound _
          · exact emptySeg_footprintSound _
        | cons _ _ => exact emptySeg_footprintSound _
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => exact emptySeg_footprintSound _
      | cons pid0 rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t with
            | zero =>
              simp only [compiledGemmLaunchMode]
              split_ifs with hr
              · cases hdec : decodeGemmProdPid cfg.twoChunks pid0 with
                | none => exact emptySeg_footprintSound _
                | some chk =>
                  exact liftGemmProd_footprintSound
                    (gemmProdProgramMode_footprintSound cfg relOnly ⟨r, hr⟩ chk.1 chk.2) pc
              · exact emptySeg_footprintSound _
            | succ _ => exact emptySeg_footprintSound _
          | succ _ => exact emptySeg_footprintSound _
        | cons _ _ => exact emptySeg_footprintSound _
  · intro a c hstart hcta
    rcases (compiledGemmLaunchMode_start_iff cfg relOnly w a).mp hstart with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · simp [gemmProd, Agent.cta?] at hcta; subst hcta; rfl
    · simp [cta, Agent.cta?] at hcta; subst hcta; rfl
  · intro a pc σ h t fn hnx
    cases a with
    | rank _ | group _ _ => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [compiledGemmLaunchMode] at hnx
          split_ifs at hnx with hr hp
          · cases pc with
            | inl _ => simp [liftGemmCons] at hnx
            | inr cpc =>
              simp only [liftGemmCons] at hnx
              cases hq : (scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta ⟨r, hr⟩ ⟨p, hp⟩) |>.next cpc σ with
              | finish => simp [hq] at hnx
              | emitGroup h' t' k' =>
                simp only [hq, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, rfl, _⟩ := hnx
                exact hsc.groups (cta ⟨r, hr⟩ ⟨p, hp⟩) cpc σ h' t' k' hq
          · simp [idleCompiledGemm] at hnx
          · simp [idleCompiledGemm] at hnx
        | cons _ _ => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
    | thread c g t0 =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
      | cons pid0 rest =>
        cases rest with
        | nil =>
          cases g with
          | zero =>
            cases t0 with
            | zero =>
              simp only [compiledGemmLaunchMode] at hnx
              split_ifs at hnx with hr
              · cases hdec : decodeGemmProdPid cfg.twoChunks pid0 with
                | none => simp [hdec, idleCompiledGemm] at hnx
                | some chk =>
                  rcases chk with ⟨ch, k⟩
                  have hpid := (decodeGemmProdPid_eq_some_iff cfg.twoChunks pid0 ch k).mp hdec
                  simp only [hdec] at hnx
                  cases pc with
                  | inr _ => simp [liftGemmProd] at hnx
                  | inl ppc =>
                    simp only [liftGemmProd] at hnx
                    by_cases hg : GemmPcGuard cfg ch k ppc (σ.view (gemmProd cfg ⟨r, hr⟩ ch k))
                    · rw [gemmProdProgramMode_next_of_guard cfg relOnly ⟨r, hr⟩ ch k ppc σ hg] at hnx
                      cases ppc with
                      | counter =>
                        simp only [Next.emitGroup.injEq] at hnx
                        obtain ⟨rfl, rfl, _⟩ := hnx
                        refine ⟨Or.inl rfl, fun x hx => ?_⟩
                        rw [List.mem_singleton] at hx; subst hx
                        cases relOnly <;> simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly,
                          SiteEvent.emission, gemmProd, Agent.within, hpid]
                      | afterFirst | reset => simp at hnx
                      | afterLast =>
                        simp only [Next.emitGroup.injEq] at hnx
                        obtain ⟨rfl, rfl, _⟩ := hnx
                        refine ⟨Or.inl rfl, fun x hx => ?_⟩
                        rw [List.mem_singleton] at hx; subst hx
                        simp [gProdBarrier, SiteEvent.emission, gemmProd, Agent.within, hpid]
                    · simp [gemmProdProgramMode, hg] at hnx
              · simp [idleCompiledGemm] at hnx
            | succ _ => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
          | succ _ => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
        | cons _ _ => simp [compiledGemmLaunchMode, idleCompiledGemm] at hnx
  · intro s sched f run x hx y hy a hxa hya
    have hi := gemmUncondInv_of_run cfg relOnly w run
    have hxEq : x.owner = a := by
      rcases hi.1 x hx with ⟨r, ch, k, hxp, hxo⟩ | ⟨r, p, hxp, hxo⟩
      · rw [hxp] at hxa; cases hxa; exact hxo
      · rw [hxp] at hxa; cases hxa; exact hxo
    have hyEq : y.owner = a := by
      rcases hi.1 y hy with ⟨r, ch, k, hyp, hyo⟩ | ⟨r, p, hyp, hyo⟩
      · rw [hyp] at hya; cases hya; exact hyo
      · rw [hyp] at hya; cases hya; exact hyo
    rw [hxEq, hyEq]; exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  · intro s sched f run x hx y hy c g t hxo hyo a b hxa hyb
    have hi := gemmUncondInv_of_run cfg relOnly w run
    have haEq : a = .thread c g t := by
      rcases hi.1 x hx with ⟨r, ch, k, hxp, hxow⟩ | ⟨r, p, hxp, hxow⟩
      · rw [hxp] at hxa; cases hxa; exact hxow.symm.trans hxo
      · rw [hxp] at hxa; cases hxa; exact hxow.symm.trans hxo
    have hbEq : b = .thread c g t := by
      rcases hi.1 y hy with ⟨r, ch, k, hyp, hyow⟩ | ⟨r, p, hyp, hyow⟩
      · rw [hyp] at hyb; cases hyb; exact hyow.symm.trans hyo
      · rw [hyp] at hyb; cases hyb; exact hyow.symm.trans hyo
    exact haEq.trans hbEq.symm
  · intro s sched f run
    exact (gemmUncondInv_of_run cfg relOnly w run).2.2.2.2.2

/-- Unconditional 7-field `SoundLaunch` for the repaired compiled GEMM producer + consumer launch. -/
theorem compiledGemm_sound (cfg : GemmConfig) (w : CellWrites) :
    SoundLaunch (compiledGemmUnifiedLaunch cfg w) :=
  compiledGemmLaunchMode_sound cfg Bool.false w

/-- Unconditional 7-field `SoundLaunch` for the compiled pinned release-only counter launch. -/
theorem compiledGemm_release_only_counter_sound (cfg : GemmConfig) (w : CellWrites) :
    SoundLaunch (compiledGemmRelOnlyLaunch cfg w) :=
  compiledGemmLaunchMode_sound cfg Bool.true w

/-! ### Section 2: Initial Precondition (`CompiledGemmValidInit`) & Exact Grouped-GEMM Specification -/

/-- Initial-state precondition for `compiledGemmUnifiedLaunch cfg w`:
- `gemm_done_flag_ptr[ch] = 0`, `gemm_counter[ch] = 0`, `topk_done_ptr[ch] = 0` (NOT preset to `1`);
- `M_ptr[0] = 2`, `gather_index_ptr[k] = gather r k` (per-rank token permutation `Fin 2 ≃ Fin 2`),
  `expert_index_ptr[k] = expertOf r k`;
- **empty initial producer registers** (`fun _ _ _ => none`) — every tile value is computed from
  `A_ptr`, `B_ptr`, and optional `A_scale_ptr` by executing the compiled GEMM body;
- consumer CTAs hold `scaledInitRegs`;
- `grouped_gemm_out_ptr`, `symm_reduce_buffer`, and `symm_output_buffer` are completely unconstrained. -/
def CompiledGemmValidInit (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ (r : Fin 2) (p : Fin cfg.P),
    init.context (cta r p) =
      ⟨scaledInitRegs cfg.P cfg.twoChunks r.val, fun _ _ => 0, fun ax => if ax = 0 then cfg.P else 1⟩) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
    (init.context (gemmProd cfg r ch k)).regs = fun _ _ _ => none) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
    init.cell (cntCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
    init.cell (gemmDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
    init.cell (topkDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2), init.cell (mCell r.val) = .of .int 2) ∧
  (∀ (r : Fin 2) (k : Fin 2), init.cell (gatherCell r.val k.val) = .of .int (gather r k).val) ∧
  (∀ (r : Fin 2) (k : Fin 2), init.cell (expertCell r.val k.val) = .of .int (expertOf r k))

/-- Exact per-rank BF16 cell value of `A_ptr[row, kIdx]` read from `init : DistState`. -/
def initAVal (init : DistState) (cfg : GemmConfig) (r : Fin 2) (row kIdx : Nat) : ℝ :=
  bf16MemVal (init.view (gemmProd cfg r ⟨0, by cases cfg.twoChunks <;> decide⟩ 0)) "A_ptr"
    (row * cfg.sam + kIdx * cfg.sak)

/-- Exact per-rank BF16 cell value of `B_ptr[expertId, kIdx, col]` read from `init : DistState`. -/
def initBVal (init : DistState) (cfg : GemmConfig) (r : Fin 2) (expertId kIdx col : Nat) : ℝ :=
  bf16MemVal (init.view (gemmProd cfg r ⟨0, by cases cfg.twoChunks <;> decide⟩ 0)) "B_ptr"
    (expertId * cfg.sbe + kIdx * cfg.sbk + col * cfg.sbn)

/-- Exact per-rank FP32 scale value of `A_scale_ptr[row]` read from `init : DistState`. -/
def initScaleVal (init : DistState) (cfg : GemmConfig) (r : Fin 2) (row : Nat) : ℝ :=
  fp32MemVal (init.view (gemmProd cfg r ⟨0, by cases cfg.twoChunks <;> decide⟩ 0)) "A_scale_ptr" row

/-- Exact mathematical grouped-GEMM inputs `(A * B)` (optionally scaled by `A_scale_ptr`) for all
ranks, gathered token rows `s : Fin 2`, and columns `c : Fin (totalCols cfg.P cfg.twoChunks)`. -/
def gemmExpectedInputs (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Inputs cfg.P cfg.twoChunks :=
  fun r s c =>
    let base : ℝ := ∑ kIdx ∈ Finset.range cfg.K,
      initAVal init cfg r s.val kIdx * initBVal init cfg r (expertOf r ((gather r).symm s)) kIdx c.val
    if cfg.hasScale then base * initScaleVal init cfg r s.val else base

/-- Actual lane-by-lane grouped-GEMM inputs computed by the compiled producer body (including any
unmasked K-tail `undef` terms when `¬ (cfg.BK ∣ cfg.K)`). -/
def gemmLaneInputs (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Inputs cfg.P cfg.twoChunks :=
  fun r s c =>
    let ch : Fin (chunkCount cfg.twoChunks) :=
      ⟨c.val / cfg.P, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact c.isLt)⟩
    scaledLaneGemmVal (init.view (gemmProd cfg r ch ((gather r).symm s)))
      cfg s.val (expertOf r ((gather r).symm s)) c.val

theorem scaledLaneGemmVal_eq_gemmLaneInputs (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init σ : DistState)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (j : Fin cfg.P)
    (hin : ∀ q, IsGemmInputAddr q → σ.cell q = init.cell q)
    (hund : (σ.context (gemmProd cfg r ch k)).undef = (init.context (gemmProd cfg r ch k)).undef) :
    scaledLaneGemmVal (σ.view (gemmProd cfg r ch k)) cfg (gather r k).val (expertOf r k) (ch.val * cfg.P + j.val) =
      gemmLaneInputs cfg gather expertOf init r (gather r k) (colOf cfg.P cfg.twoChunks ch j) := by
  have hdiv : (ch.val * cfg.P + j.val) / cfg.P = ch.val := by
    rw [Nat.mul_comm, Nat.mul_add_div cfg.hP, Nat.div_eq_of_lt j.isLt, Nat.add_zero]
  have hchEq : (⟨(colOf cfg.P cfg.twoChunks ch j).val / cfg.P,
      Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact (colOf cfg.P cfg.twoChunks ch j).isLt)⟩ :
      Fin (chunkCount cfg.twoChunks)) = ch := Fin.ext hdiv
  have hkEq : (gather r).symm (gather r k) = k := (gather r).symm_apply_apply k
  unfold gemmLaneInputs
  dsimp only
  rw [hchEq, hkEq]
  have hA : ∀ off, (σ.view (gemmProd cfg r ch k)).mem "A_ptr" off =
      (init.view (gemmProd cfg r ch k)).mem "A_ptr" off := fun off => by
    rw [gemmProd_view_mem_A, gemmProd_view_mem_A]
    exact hin ⟨.global r.val, "A_ptr", off⟩ (by simp [IsGemmInputAddr, IsGemmInputRegion])
  have hB : ∀ off, (σ.view (gemmProd cfg r ch k)).mem "B_ptr" off =
      (init.view (gemmProd cfg r ch k)).mem "B_ptr" off := fun off => by
    rw [gemmProd_view_mem_B, gemmProd_view_mem_B]
    exact hin ⟨.global r.val, "B_ptr", off⟩ (by simp [IsGemmInputAddr, IsGemmInputRegion])
  have hS : ∀ off, (σ.view (gemmProd cfg r ch k)).mem "A_scale_ptr" off =
      (init.view (gemmProd cfg r ch k)).mem "A_scale_ptr" off := fun off => by
    rw [gemmProd_view_mem_scale, gemmProd_view_mem_scale]
    exact hin ⟨.global r.val, "A_scale_ptr", off⟩ (by simp [IsGemmInputAddr, IsGemmInputRegion])
  have hu : (σ.view (gemmProd cfg r ch k)).undef = (init.view (gemmProd cfg r ch k)).undef := hund
  simp only [scaledLaneGemmVal, laneGemmSum, laneA, laneB, bf16MemVal, fp32MemVal,
    BlockState.readMemValue, BlockState.readMemAs, hA, hB, hS, hu]
  rfl

theorem gemmLaneInputs_eq_expected (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (hdvd : cfg.BK ∣ cfg.K) :
    gemmLaneInputs cfg gather expertOf init = gemmExpectedInputs cfg gather expertOf init := by
  funext r s c
  unfold gemmLaneInputs gemmExpectedInputs
  dsimp only
  let ch : Fin (chunkCount cfg.twoChunks) :=
    ⟨c.val / cfg.P, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact c.isLt)⟩
  rw [scaledLaneGemmVal_eq_exact (init.view (gemmProd cfg r ch ((gather r).symm s))) cfg hdvd s.val
    (expertOf r ((gather r).symm s)) c.val]
  unfold scaledExactGemmVal exactGemmSum initAVal initBVal initScaleVal
  have hA : ∀ off, (init.view (gemmProd cfg r ch ((gather r).symm s))).mem "A_ptr" off =
      (init.view (gemmProd cfg r ⟨0, by cases cfg.twoChunks <;> decide⟩ 0)).mem "A_ptr" off := fun off => by
    rw [gemmProd_view_mem_A, gemmProd_view_mem_A]
  have hB : ∀ off, (init.view (gemmProd cfg r ch ((gather r).symm s))).mem "B_ptr" off =
      (init.view (gemmProd cfg r ⟨0, by cases cfg.twoChunks <;> decide⟩ 0)).mem "B_ptr" off := fun off => by
    rw [gemmProd_view_mem_B, gemmProd_view_mem_B]
  have hS : ∀ off, (init.view (gemmProd cfg r ch ((gather r).symm s))).mem "A_scale_ptr" off =
      (init.view (gemmProd cfg r ⟨0, by cases cfg.twoChunks <;> decide⟩ 0)).mem "A_scale_ptr" off := fun off => by
    rw [gemmProd_view_mem_scale, gemmProd_view_mem_scale]
  simp only [bf16MemVal, fp32MemVal, BlockState.readMemValue, BlockState.readMemAs,
    hA, hB, hS]

/-- Universal functional postcondition for `compiledGemmUnifiedLaunch cfg w`:
exact S7.3 `Reference.output` of `gemmExpectedInputs` (grouped `A * B`, optionally scaled by
`A_scale_ptr`), intermediate `symm_reduce_buffer`, `grouped_gemm_out_ptr`, reset `gemm_counter = 0`,
published `gemm_done_flag_ptr = 1`, and exterior + read-only input frame preservation. -/
def compiledGemmPost (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init final : DistState) : Prop :=
  unifiedScaledPost cfg.P cfg.twoChunks (gemmExpectedInputs cfg gather expertOf init) init final

/-! ### Section 3: Compositional Lockstep Simulation (`compiledGemmUnifiedLaunch` ↔ `unifiedScaledLaunch`) -/

/-- Matching initial state for `unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks false w`:
identical `cell` and `numRanks`, identical consumer contexts, and producer registers populated with
`gemmLaneInputs`. -/
private def simInitU (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : DistState where
  numRanks := init.numRanks
  cell := init.cell
  context a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeProdPid cfg.P cfg.twoChunks pid with
        | some (ch, s) =>
          ⟨prodInitRegs cfg.P cfg.twoChunks (gemmLaneInputs cfg gather expertOf init) ⟨r, hr⟩ ch s,
           fun _ _ => 0, fun _ => 1⟩
        | none => init.context a
      else init.context a
    | _ => init.context a

private theorem simInitU_validInit (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    UnifiedScaledValidInit cfg.P cfg.twoChunks (gemmLaneInputs cfg gather expertOf init)
      (simInitU cfg gather expertOf init) := by
  rcases hv with ⟨hnr, hcons, _, hcnt, hgd, htd, _, _, _⟩
  refine ⟨hnr, fun r p => hcons r p, fun r ch s => ?_, hcnt, hgd, htd⟩
  unfold simInitU prod; dsimp only
  rw [dif_pos r.isLt, decodeProdPid_spec]

/-- Rank-preserving actor map from `compiledGemmUnifiedLaunch` to `unifiedScaledLaunch`. -/
private def simMapAgent (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) : Agent → Agent
  | .thread ⟨r, [pid]⟩ 0 0 =>
    if hr : r < 2 then
      match decodeGemmProdPid cfg.twoChunks pid with
      | some (ch, k) => prod cfg.P ⟨r, hr⟩ ch (gather ⟨r, hr⟩ k)
      | none => .thread ⟨r, [pid]⟩ 0 0
    else .thread ⟨r, [pid]⟩ 0 0
  | a => a

private theorem simMapAgent_prod (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    simMapAgent cfg gather (gemmProd cfg r ch k) = prod cfg.P r ch (gather r k) := by
  unfold simMapAgent gemmProd; dsimp only
  rw [dif_pos r.isLt, decodeGemmProdPid_spec]

private theorem simMapAgent_cta (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (r : Fin 2) (p : Fin cfg.P) :
    simMapAgent cfg gather (cta r p) = cta r p := rfl

private theorem simMapAgent_rankOf (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) (a : Agent) :
    (simMapAgent cfg gather a).rankOf = a.rankOf := by
  cases a with
  | rank _ | cta _ | group _ _ => rfl
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => rfl
    | cons p rest =>
      cases rest with
      | nil =>
        cases g with
        | zero =>
          cases t with
          | zero =>
            unfold simMapAgent; dsimp only
            split_ifs with hr
            · cases decodeGemmProdPid cfg.twoChunks p <;> rfl
            · rfl
          | succ _ => rfl
        | succ _ => rfl
      | cons _ _ => rfl

private def mapGemmPC : GemmProdPC → ProdPC
  | .counter => .counter
  | .afterFirst => .afterFirst
  | .afterLast => .afterLast
  | .reset => .reset

private def invGemmPC : ProdPC → GemmProdPC
  | .counter => .counter
  | .afterFirst => .afterFirst
  | .afterLast => .afterLast
  | .reset => .reset

private theorem invGemmPC_map (pc : GemmProdPC) : invGemmPC (mapGemmPC pc) = pc := by
  cases pc <;> rfl

private theorem mapGemmPC_inv (pc : ProdPC) : mapGemmPC (invGemmPC pc) = pc := by
  cases pc <;> rfl

private def mapCompiledPC {twoChunks : Bool} : CompiledGemmPC twoChunks → UnifiedScaledPC twoChunks :=
  Sum.map mapGemmPC id

private def mapEmit (f : Agent → Agent) (e : Emission) : Emission :=
  { e with actor := f e.actor }

private def mapDistCur {twoChunks : Bool} (f : Agent → Agent) :
    VeriTile.Dist.Cursor (CompiledGemmPC twoChunks) → VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks)
  | .ready pc => .ready (mapCompiledPC pc)
  | .waiting h t fn => .waiting (mapEmit f h) (t.map (mapEmit f)) (fun vs => mapCompiledPC (fn vs))

private theorem scaled_seg_agent (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) (cpc : ScaledPC twoChunks) :
    (((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).agent = cta r p := by
  rw [scaledLaunch_program_cta]; rfl

private theorem cons_emission_actor_eq (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (cpc : ScaledPC twoChunks) (g : SiteGroup) (hfg : fixedGroup P twoChunks r p cpc = some g) :
    (g.head.emission (cta r p)).actor = cta r p := by
  cases cpc with
  | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
  | inChunk c s' =>
    cases s' with
    | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; rfl
    | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; rfl
    | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
    | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
    | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl

private def mapOccSim (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) (x y : Occurrence) : Prop :=
  match x, y with
  | .segment a R W, .segment a' R' W' =>
    a' = simMapAgent cfg gather a ∧ W = W' ∧
    R' ⊆ R ∧ (∀ q ∈ R, q ∉ R' → IsGemmInputAddr q) ∧
    (∀ q ∈ W, ¬ IsGemmInputAddr q)
  | .issued a e, .issued a' e' =>
    a' = simMapAgent cfg gather a ∧ e' = mapEmit (simMapAgent cfg gather) e ∧
    (∀ t, e.event ≠ .initiate t) ∧
    (∀ k p m, (k, p, m) ∈ e.event.accesses → ¬ IsGemmInputAddr p) ∧
    (∀ k p s o, (k, p, .atomic s o) ∈ e.event.accesses → s ≠ .cta) ∧
    (∀ c s o, e.event.releaseOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ c s o, e.event.acquireOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ b, e.event.bump? = some b → b.counter.IsBarrier)
  | _, _ => False

/-- Index-by-index history correspondence between `compiledGemmUnifiedLaunch` and `unifiedScaledLaunch`. -/
private def HistSim (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) (hG hU : History) : Prop :=
  hG.length = hU.length ∧
  ∀ i, i < hG.length →
    ∀ x y, hG[i]? = some x → hU[i]? = some y → mapOccSim cfg gather x y

private theorem histSim_nil (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2) :
    HistSim cfg gather [] [] := ⟨rfl, fun i hi => by cases hi⟩

private theorem histSim_append_one {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {hG hU : History} {x y : Occurrence}
    (hs : HistSim cfg gather hG hU) (hxy : mapOccSim cfg gather x y) :
    HistSim cfg gather (hG ++ [x]) (hU ++ [y]) := by
  refine ⟨by simp [hs.1], fun i hi a b ha hb => ?_⟩
  simp only [List.length_append, List.length_singleton] at hi
  by_cases hlt : i < hG.length
  · have hltU : i < hU.length := hs.1 ▸ hlt
    rw [List.getElem?_append_left hlt] at ha
    rw [List.getElem?_append_left hltU] at hb
    exact hs.2 i hlt a b ha hb
  · have hiEq : i = hG.length := by omega
    subst hiEq
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero] at ha
    rw [hs.1, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero] at hb
    cases ha; cases hb; exact hxy

private theorem histSim_no_inFlight {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {hG hU : History} (hs : HistSim cfg gather hG hU) :
    (∀ q, ¬ InFlight (hG.filterMap Occurrence.event?) q) ∧
    (∀ q, ¬ InFlight (hU.filterMap Occurrence.event?) q) := by
  have hlen := hs.1
  constructor
  · apply no_inFlight_of_no_init
    intro x hx a t hev
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    have hget : hG[i]? = some hG[i] := List.getElem?_eq_getElem hi
    have hiu : i < hU.length := by omega
    obtain ⟨y, hy⟩ : ∃ y, hU[i]? = some y := ⟨hU[i], List.getElem?_eq_getElem hiu⟩
    have hm := hs.2 i hi hG[i] y hget hy
    clear hget hy
    cases hx' : hG[i] <;> cases y <;> simp only [hx', mapOccSim] at hm
    · simp [hx', Occurrence.event?] at hev
    · simp only [hx', Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      exact hm.2.2.1 t hev.2
  · apply no_inFlight_of_no_init
    intro y hy a t hev
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hy
    have hget : hU[i]? = some hU[i] := List.getElem?_eq_getElem hi
    have hig : i < hG.length := by omega
    obtain ⟨x, hx⟩ : ∃ x, hG[i]? = some x := ⟨hG[i], List.getElem?_eq_getElem hig⟩
    have hm := hs.2 i hig x hU[i] hx hget
    clear hx hget
    cases x <;> cases hy' : hU[i] <;> simp only [hy', mapOccSim] at hm
    · simp [hy', Occurrence.event?] at hev
    · rcases hm with ⟨_, rfl, hnoI, _⟩
      simp only [hy', Occurrence.event?, mapEmit, Option.some.injEq, Prod.mk.injEq] at hev
      exact hnoI t hev.2

/-- Simulation invariant linking a reachable configuration `s` of `compiledGemmUnifiedLaunch` with
a reachable configuration `u` of `unifiedScaledLaunch`. -/
private structure SimRel (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (w : CellWrites)
    (s : Config (CompiledGemmPC cfg.twoChunks))
    (u : Config (UnifiedScaledPC cfg.twoChunks)) : Prop where
  schedU : ∃ sc, Run (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
    ((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initial (simInitU cfg gather expertOf init)) sc u
  cellEq : s.mem.cell = u.mem.cell
  inputPres : ∀ q, IsGemmInputAddr q → s.mem.cell q = init.cell q
  pendingNil : s.pending = []
  pcProd : ∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
    u.pc (prod cfg.P r ch (gather r k)) = Option.map (mapDistCur (simMapAgent cfg gather)) (s.pc (gemmProd cfg r ch k))
  pcCons : ∀ (r : Fin 2) (p : Fin cfg.P),
    u.pc (cta r p) = Option.map (mapDistCur (simMapAgent cfg gather)) (s.pc (cta r p))
  pcDom : ∀ a, (s.pc a).isSome →
    (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = gemmProd cfg r ch k) ∨
    (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)
  prodCtx : ∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
    (s.pc (gemmProd cfg r ch k) = some (.ready (.inl .counter)) →
      (s.mem.context (gemmProd cfg r ch k)).undef = (init.context (gemmProd cfg r ch k)).undef) ∧
    (∀ pc, (s.pc (gemmProd cfg r ch k) = some (.ready (.inl pc)) ∧ pc ≠ .counter) ∨
           (∃ h t fn, s.pc (gemmProd cfg r ch k) = some (.waiting h t fn)) →
      GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k)))
  consLocal : ∀ (r : Fin 2) (p : Fin cfg.P), DistState.SameLocal (cta r p) s.mem u.mem
  histSim : HistSim cfg gather s.history u.history

private theorem simRel_init (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    SimRel cfg gather expertOf init w
      ((compiledGemmUnifiedLaunch cfg w).initial init)
      ((unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initial (simInitU cfg gather expertOf init)) := by
  refine ⟨⟨[], Run.nil _⟩, rfl, fun _ _ => rfl, rfl, ?_, ?_, ?_, ?_, ?_, histSim_nil cfg gather⟩
  · intro r ch k
    simp [Launch.initial, unifiedScaledLaunch_start_prod, compiledGemmLaunchMode_start_prod,
      mapDistCur, mapCompiledPC, mapGemmPC]
  · intro r p
    simp [Launch.initial, unifiedScaledLaunch_start_cta, compiledGemmLaunchMode_start_cta,
      mapDistCur, mapCompiledPC]
  · intro a ha
    have hsome : ((compiledGemmUnifiedLaunch cfg w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (compiledGemmUnifiedLaunch cfg w).start a <;> simp [hs] at ha ⊢
    exact (compiledGemmLaunchMode_start_iff cfg Bool.false w a).mp hsome
  · intro r ch k
    refine ⟨fun _ => rfl, fun pc h => ?_⟩
    simp only [Launch.initial, compiledGemmLaunchMode_start_prod] at h
    rcases h with ⟨h1, hne⟩ | ⟨_, _, _, h2⟩
    · cases h1; exact False.elim (hne rfl)
    · cases h2
  · intro r p
    exact sameLocal_of_ctx_eq rfl

private theorem histSim_trace_eq {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {hG hU : History} (hs : HistSim cfg gather hG hU) :
    hU.filterMap Occurrence.event? =
      (hG.filterMap Occurrence.event?).map (fun ae => (simMapAgent cfg gather ae.1, ae.2)) := by
  have go : ∀ (l1 l2 : History), HistSim cfg gather l1 l2 →
      l2.filterMap Occurrence.event? =
        (l1.filterMap Occurrence.event?).map (fun ae => (simMapAgent cfg gather ae.1, ae.2)) := by
    intro l1
    induction l1 with
    | nil =>
      intro l2 h
      cases l2 with
      | nil => rfl
      | cons _ _ => exact False.elim (by simpa using h.1)
    | cons x xs ih =>
      intro l2 h
      cases l2 with
      | nil => exact False.elim (by simpa using h.1)
      | cons y ys =>
        have hhead : mapOccSim cfg gather x y := h.2 0 (by simp) x y rfl rfl
        have htail : HistSim cfg gather xs ys :=
          ⟨by have := h.1; simp at this; exact this,
           fun i hi a b ha hb => h.2 (i + 1) (by simp; omega) a b (by simpa using ha) (by simpa using hb)⟩
        have iht := ih ys htail
        cases x <;> cases y <;> simp only [mapOccSim] at hhead
        · rw [List.filterMap_cons, List.filterMap_cons]; exact iht
        · rcases hhead with ⟨_, rfl, _⟩
          rw [List.filterMap_cons, List.filterMap_cons]
          change (simMapAgent cfg gather _, _) :: List.filterMap Occurrence.event? ys =
            List.map _ ((_, _) :: List.filterMap Occurrence.event? xs)
          rw [List.map_cons, iht]; rfl
  exact go hG hU hs

private theorem histSim_count_eq {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {w : CellWrites} {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hcell : s.mem.cell = u.mem.cell) (hs : HistSim cfg gather s.history u.history) (c : Counter) :
    s.toMachine.count? (compiledGemmUnifiedLaunch cfg w).initialCount c =
      u.toMachine.count? (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initialCount c := by
  cases c with
  | word p => simp [Machine.count?, hcell]
  | phase _ _ | rendezvous _ | delivered _ =>
    simp only [Machine.count?, Option.some.injEq]
    have htr : u.toMachine.trace =
        s.toMachine.trace.map (fun ae => (simMapAgent cfg gather ae.1, ae.2)) :=
      histSim_trace_eq hs
    change Counter.value (compiledGemmUnifiedLaunch cfg w).initialCount s.toMachine.trace _ =
      Counter.value (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initialCount u.toMachine.trace _
    rw [htr]
    have hinit : (compiledGemmUnifiedLaunch cfg w).initialCount =
        (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initialCount := by
      funext c'; cases c' <;> rfl
    rw [hinit]
    have hval : ∀ (tr : Trace) (c' : Counter) (f : Agent → Agent),
        Counter.value (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initialCount
          (tr.map fun ae => (f ae.1, ae.2)) c' =
        Counter.value (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w).initialCount tr c' := by
      intro tr c' f
      unfold Counter.value
      induction tr using List.reverseRecOn with
      | nil => rfl
      | append_singleton xs a ih =>
        simp only [List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
    exact (hval s.toMachine.trace _ _).symm

private theorem gemmCut0Ready_of_validInit {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init σ : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    (hin : ∀ q, IsGemmInputAddr q → σ.cell q = init.cell q)
    (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) :
    GemmCut0Ready cfg ch k (σ.view (gemmProd cfg r ch k)) := by
  rcases hv with ⟨_, _, _, _, _, _, hM, hG, hE⟩
  refine ⟨rfl, ?_, ⟨gather r k, ?_⟩, ⟨expertOf r k, ?_⟩⟩
  · have h1 := (hin (mCell r.val) (Or.inl rfl)).trans (hM r)
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      gemmProd_view_mem_M, mCell] at h1 ⊢
    rw [h1]; rfl
  · have h1 := (hin (gatherCell r.val k.val) (Or.inr (Or.inl rfl))).trans (hG r k)
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      gemmProd_view_mem_gather, gatherCell] at h1 ⊢
    rw [h1]; rfl
  · have h1 := (hin (expertCell r.val k.val) (Or.inr (Or.inr (Or.inl rfl)))).trans (hE r k)
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      gemmProd_view_mem_expert, expertCell] at h1 ⊢
    rw [h1]; rfl

private theorem fire_transfer_sim {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {w : CellWrites} {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hcell : s.mem.cell = u.mem.cell)
    (hs : HistSim cfg gather s.history u.history)
    (hpS : s.pending = []) (hpU : u.pending = [])
    {e : Emission} {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hf : Fire (compiledGemmUnifiedLaunch cfg w) s.toMachine e mem' pend' v)
    (hnoInit : ∀ t, e.event ≠ .initiate t) :
    ∃ memU',
      Fire (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
        u.toMachine (mapEmit (simMapAgent cfg gather) e) memU' [] v ∧
      pend' = [] ∧
      mem'.cell = memU'.cell ∧
      (∀ a, DistState.SameLocal a s.mem mem') ∧
      (∀ a, DistState.SameLocal a u.mem memU') := by
  have hcnt := histSim_count_eq (w := w) hcell hs
  have hpU' : u.toMachine.pending = [] := hpU
  cases hf with
  | load a p m =>
    refine ⟨u.mem, ?_, hpS, hcell, fun _ => rfl, fun _ => rfl⟩
    have hc : u.mem.cell p = s.mem.cell p := (congrFun hcell p).symm
    have hfl := Fire.load (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
      (s := u.toMachine) (simMapAgent cfg gather a) p m
    simpa [mapEmit, hpU', hc] using hfl
  | store a p m val =>
    refine ⟨w.put u.mem p val, ?_, hpS, ?_,
      fun b => w.local_frame s.mem p val b, fun b => w.local_frame u.mem p val b⟩
    · have hfs := Fire.store (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
        (s := u.toMachine) (simMapAgent cfg gather a) p m val
      simpa [mapEmit, hpU', unifiedScaledLaunch] using hfs
    · funext q
      change (w.put s.mem p val).cell q = (w.put u.mem p val).cell q
      by_cases hq : q = p
      · subst hq; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq, hcell]
  | update a p m f =>
    have hc : u.mem.cell p = s.mem.cell p := (congrFun hcell p).symm
    refine ⟨w.put u.mem p (f (u.mem.cell p)), ?_, hpS, ?_,
      fun b => w.local_frame s.mem p _ b, fun b => w.local_frame u.mem p _ b⟩
    · have hfu := Fire.update (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
        (s := u.toMachine) (simMapAgent cfg gather a) p m f
      simpa [mapEmit, hpU', hc, unifiedScaledLaunch] using hfu
    · funext q
      change (w.put s.mem p (f (s.mem.cell p))).cell q = (w.put u.mem p (f (u.mem.cell p))).cell q
      by_cases hq : q = p
      · subst hq; rw [w.read_same, w.read_same, hc]
      · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq, hcell]
  | fence a m =>
    refine ⟨u.mem, ?_, hpS, hcell, fun _ => rfl, fun _ => rfl⟩
    have hff := Fire.fence (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
      (s := u.toMachine) (simMapAgent cfg gather a) m
    simpa [mapEmit, hpU'] using hff
  | wait a c cmp n m old read en =>
    refine ⟨u.mem, ?_, hpS, hcell, fun _ => rfl, fun _ => rfl⟩
    have hfw := Fire.wait (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
      (s := u.toMachine) (simMapAgent cfg gather a) c cmp n m old (by rw [← hcnt c]; exact read) en
    simpa [mapEmit, hpU'] using hfw
  | bump a b old read =>
    have hfb := Fire.bump (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
      (s := u.toMachine) (simMapAgent cfg gather a) b old (fun h => by rw [← hcnt b.counter]; exact read h)
    refine ⟨_, by simpa [mapEmit, hpU'] using hfb, hpS, ?_, ?_, ?_⟩
    · cases b with
      | mk ctr op amt md =>
        cases ctr with
        | word p =>
          funext q
          change (w.put s.mem p _).cell q = (w.put u.mem p _).cell q
          by_cases hq : q = p
          · subst hq; simp [w.read_same]
          · simp [w.read_other _ _ _ _ hq, hcell]
        | phase _ _ | rendezvous _ | delivered _ => exact hcell
    · intro x
      cases b with
      | mk ctr op amt md =>
        cases ctr with
        | word p => exact w.local_frame s.mem p _ x
        | phase _ _ | rendezvous _ | delivered _ => rfl
    · intro x
      cases b with
      | mk ctr op amt md =>
        cases ctr with
        | word p => exact w.local_frame u.mem p _ x
        | phase _ _ | rendezvous _ | delivered _ => rfl
  | discardAdd a p n m old read =>
    refine ⟨w.put u.mem p (.of .nat (old + n)), ?_, hpS, ?_,
      fun b => w.local_frame s.mem p _ b, fun b => w.local_frame u.mem p _ b⟩
    · have hfd := Fire.discardAdd (l := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w)
        (s := u.toMachine) (simMapAgent cfg gather a) p n m old (by rw [← hcnt (.word p)]; exact read)
      simpa [mapEmit, hpU', unifiedScaledLaunch] using hfd
    · funext q
      change (w.put s.mem p (.of .nat (old + n))).cell q = (w.put u.mem p (.of .nat (old + n))).cell q
      by_cases hq : q = p
      · subst hq; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq, hcell]
  | initiate a t sz => exact False.elim (hnoInit t rfl)

private theorem event_accessible_map (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (a : Agent) (ev : Event)
    (hglob : ∀ k p m, (k, p, m) ∈ ev.accesses → ∃ r, p.space = .global r) :
    ev.AccessibleBy RepairedSourceConsumer.isSymm (simMapAgent cfg gather a) ↔
      ev.AccessibleBy RepairedSourceConsumer.isSymm a := by
  unfold Event.AccessibleBy
  constructor
  · intro h k p m hm
    obtain ⟨r, hr⟩ := hglob k p m hm
    have h1 := h k p m hm
    simp only [AccessibleAt, Accessible, hr, simMapAgent_rankOf] at h1 ⊢
    exact h1
  · intro h k p m hm
    obtain ⟨r, hr⟩ := hglob k p m hm
    have h1 := h k p m hm
    simp only [AccessibleAt, Accessible, hr, simMapAgent_rankOf] at h1 ⊢
    exact h1

private theorem prod_emission_props (cfg : GemmConfig) (r : Fin 2) (ch : Nat) (a : Agent)
    (e : Emission)
    (hwhich : e = (gProdCounter r ch).head.emission a ∨ e = (gProdBarrier r ch).head.emission a) :
    (∀ t, e.event ≠ .initiate t) ∧
    (∀ k p m, (k, p, m) ∈ e.event.accesses → ∃ rk, p.space = .global rk) ∧
    (∀ k p m, (k, p, m) ∈ e.event.accesses → ¬ IsGemmInputAddr p) ∧
    (∀ k p s o, (k, p, .atomic s o) ∈ e.event.accesses → s ≠ .cta) ∧
    (∀ c s o, e.event.releaseOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ c s o, e.event.acquireOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ b, e.event.bump? = some b → b.counter.IsBarrier) := by
  rcases hwhich with rfl | rfl
  · refine ⟨by simp [gProdCounter, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro k p m hm; simp [gProdCounter, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, rfl, _⟩; exact ⟨r.val, rfl⟩
    · intro k p m hm hi; simp [gProdCounter, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, rfl, _⟩
      simp [IsGemmInputAddr, IsGemmInputRegion, cntCell] at hi
    · intro k p s o hm; simp [gProdCounter, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro c s o hm; simp [gProdCounter, SiteEvent.emission, Event.releaseOf?] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro c s o hm; simp [gProdCounter, SiteEvent.emission, Event.acquireOf?] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro b hb; simp [gProdCounter, SiteEvent.emission, Event.bump?] at hb
  · refine ⟨by simp [gProdBarrier, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro k p m hm; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, rfl, _⟩; exact ⟨r.val, rfl⟩
    · intro k p m hm hi; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, rfl, _⟩
      simp [IsGemmInputAddr, IsGemmInputRegion, gemmDoneCell] at hi
    · intro k p s o hm; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro c s o hm; simp [gProdBarrier, SiteEvent.emission, Event.releaseOf?] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro c s o hm; simp [gProdBarrier, SiteEvent.emission, Event.acquireOf?] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro b hb; simp [gProdBarrier, SiteEvent.emission, Event.bump?] at hb

private theorem cons_emission_props (cfg : GemmConfig) (r : Fin 2) (p : Fin cfg.P)
    (cpc : ScaledPC cfg.twoChunks) (g : SiteGroup)
    (hfg : fixedGroup cfg.P cfg.twoChunks r p cpc = some g) :
    let e := g.head.emission (cta r p)
    (∀ t, e.event ≠ .initiate t) ∧
    (∀ k q m, (k, q, m) ∈ e.event.accesses → ¬ IsGemmInputAddr q) ∧
    (∀ k q s o, (k, q, .atomic s o) ∈ e.event.accesses → s ≠ .cta) ∧
    (∀ c s o, e.event.releaseOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ c s o, e.event.acquireOf? = some (c, .atomic s o) → s ≠ .cta) ∧
    (∀ b, e.event.bump? = some b → b.counter.IsBarrier) := by
  intro e
  cases cpc with
  | start =>
    simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
    refine ⟨by simp [e, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
    · intro k q m hm hi; simp [e, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, rfl, _⟩; simp [IsGemmInputAddr, IsGemmInputRegion, gemmDoneCell] at hi
    · intro k q s o hm; simp [e, SiteEvent.emission, Event.accesses] at hm
      rcases hm with ⟨_, _, rfl, _⟩; decide
    · intro c s o hm; simp [e, SiteEvent.emission, Event.releaseOf?] at hm
    · intro c s o hm; simp [e, SiteEvent.emission, Event.acquireOf?] at hm
      rcases hm with ⟨_, rfl, _⟩; decide
    · intro b hb; simp [e, SiteEvent.emission, Event.bump?] at hb
  | inChunk ck s' =>
    cases s' with
    | localReduce | postArrive =>
      simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
      refine ⟨by simp [e, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m hm; simp [e, SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at hm
      · intro k q s o hm; simp [e, SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at hm
      · intro c s o hm; simp [e, SiteEvent.emission, Event.releaseOf?] at hm
        rcases hm with ⟨rfl, rfl, rfl⟩; decide
      · intro c s o hm; simp [e, SiteEvent.emission, Event.acquireOf?] at hm
        rcases hm with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [e, SiteEvent.emission, Event.bump?] at hb
        subst hb; simp [RepairedSourceConsumer.gridBar, Counter.IsBarrier]
    | preWait | postWait =>
      simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
      refine ⟨by simp [e, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m hm; simp [e, SiteEvent.emission, Event.accesses, RepairedSourceConsumer.gridBar] at hm
      · intro k q s o hm; simp [e, SiteEvent.emission, Event.accesses, RepairedSourceConsumer.gridBar] at hm
      · intro c s o hm; simp [e, SiteEvent.emission, Event.releaseOf?] at hm
      · intro c s o hm; simp [e, SiteEvent.emission, Event.acquireOf?] at hm
        rcases hm with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [e, SiteEvent.emission, Event.bump?] at hb
    | afterPre =>
      by_cases hp0 : p.val = 0
      · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
        refine ⟨by simp [e, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
        · intro k q m hm hi; simp [e, SiteEvent.emission, Event.accesses] at hm
          rcases hm with ⟨_, rfl, _⟩; simp [IsGemmInputAddr, IsGemmInputRegion, topkDoneCell] at hi
        · intro k q s o hm; simp [e, SiteEvent.emission, Event.accesses] at hm
          rcases hm with ⟨_, _, rfl, _⟩; decide
        · intro c s o hm; simp [e, SiteEvent.emission, Event.releaseOf?] at hm
          rcases hm with ⟨_, _, rfl, _⟩; decide
        · intro c s o hm; simp [e, SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at hm
        · intro b hb; simp [e, SiteEvent.emission, Event.bump?] at hb
      · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
        refine ⟨by simp [e, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
        · intro k q m hm; simp [e, SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at hm
        · intro k q s o hm; simp [e, SiteEvent.emission, Event.accesses, Bump.accesses, RepairedSourceConsumer.gridBar] at hm
        · intro c s o hm; simp [e, SiteEvent.emission, Event.releaseOf?] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩; decide
        · intro c s o hm; simp [e, SiteEvent.emission, Event.acquireOf?] at hm
          rcases hm with ⟨_, rfl, _⟩; decide
        · intro b hb; simp [e, SiteEvent.emission, Event.bump?] at hb
          subst hb; simp [RepairedSourceConsumer.gridBar, Counter.IsBarrier]
    | poll0 | poll1 =>
      simp [fixedGroup, gPollTopkS] at hfg; subst hfg
      refine ⟨by simp [e, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m hm hi; simp [e, SiteEvent.emission, Event.accesses] at hm
        rcases hm with ⟨_, rfl, _⟩; simp [IsGemmInputAddr, IsGemmInputRegion, topkDoneCell] at hi
      · intro k q s o hm; simp [e, SiteEvent.emission, Event.accesses] at hm
        rcases hm with ⟨_, _, rfl, _⟩; decide
      · intro c s o hm; simp [e, SiteEvent.emission, Event.releaseOf?] at hm
      · intro c s o hm; simp [e, SiteEvent.emission, Event.acquireOf?] at hm
        rcases hm with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [e, SiteEvent.emission, Event.bump?] at hb
    | allreduce =>
      simp only [fixedGroup] at hfg
      split at hfg <;> cases hfg
      refine ⟨by simp [e, gWaitGemmS, SiteEvent.emission], ?_, ?_, ?_, ?_, ?_⟩
      · intro k q m hm hi; simp [e, gWaitGemmS, SiteEvent.emission, Event.accesses] at hm
        rcases hm with ⟨_, rfl, _⟩; simp [IsGemmInputAddr, IsGemmInputRegion, gemmDoneCell] at hi
      · intro k q s o hm; simp [e, gWaitGemmS, SiteEvent.emission, Event.accesses] at hm
        rcases hm with ⟨_, _, rfl, _⟩; decide
      · intro c s o hm; simp [e, gWaitGemmS, SiteEvent.emission, Event.releaseOf?] at hm
      · intro c s o hm; simp [e, gWaitGemmS, SiteEvent.emission, Event.acquireOf?] at hm
        rcases hm with ⟨_, rfl, _⟩; decide
      · intro b hb; simp [e, gWaitGemmS, SiteEvent.emission, Event.bump?] at hb

set_option maxHeartbeats 1200000 in
/-- Forward lockstep simulation: every single step of `compiledGemmUnifiedLaunch` matches one step
of `unifiedScaledLaunch` (with `gemmLaneInputs`) preserving `SimRel`. -/
private theorem sim_step_fwd (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    {s s' : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    {chC : Choice}
    (hsim : SimRel cfg gather expertOf init w s u)
    (hunc : GemmUncondInv cfg Bool.false w s)
    (hst : step (compiledGemmUnifiedLaunch cfg w) s chC s') :
    ∃ u' chU, step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w) u chU u' ∧
      SimRel cfg gather expertOf init w s' u' ∧
      (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
        chC = .agent (gemmProd cfg r ch k) → chU = .agent (prod cfg.P r ch (gather r k))) ∧
      (∀ (r : Fin 2) (p : Fin cfg.P), chC = .agent (cta r p) → chU = .agent (cta r p)) := by
  let lG := compiledGemmUnifiedLaunch cfg w
  let lU := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w
  let inp := gemmLaneInputs cfg gather expertOf init
  let initU := simInitU cfg gather expertOf init
  have hvU := simInitU_validInit cfg gather expertOf hv
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨gU, hiU⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.false w hvU hrunU
  have hnoIF := histSim_no_inFlight hsim.histSim
  cases hst with
  | @deliver _ _ _ _ _ hout => simp [hsim.pendingNil] at hout
  | @segment a pc seg mem atPC hcode _ haccG success =>
    subst hcode
    rcases hsim.pcDom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer segment step
      have hpcG := hunc.2.2.1 r ch k; rw [atPC] at hpcG
      cases pc with
      | inr _ => exact False.elim hpcG
      | inl ppc =>
        let sRow := gather r k
        have hatU : u.pc (prod cfg.P r ch sRow) = some (.ready (.inl (mapGemmPC ppc))) := by
          rw [hsim.pcProd r ch k, atPC]; rfl
        rw [compiledGemmLaunchMode_program_prod] at success
        have hpcU_exp := (hiU.pcProd r ch sRow).symm.trans hatU
        -- Execute matching segment in `u` and compare memory/footprints/guards
        cases ppc with
        | counter =>
          have hready : GemmCut0Ready cfg ch k (s.mem.view (gemmProd cfg r ch k)) :=
            gemmCut0Ready_of_validInit hv hsim.inputPres r ch k
          have hund : (s.mem.context (gemmProd cfg r ch k)).undef = (init.context (gemmProd cfg r ch k)).undef :=
            (hsim.prodCtx r ch k).1 atPC
          have hsegEq := gemmProd_seg_counter_eq cfg Bool.false r ch k s.mem hready
          have hrunG : (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).run s.mem = some mem := by
            simpa [liftGemmProd, gemmProdProgramMode, hready, hsegEq.1] using success
          have hgath : i32MemVal (s.mem.view (gemmProd cfg r ch k)) "gather_index_ptr" k.val = (sRow.val : Int) := by
            have h1 := (hsim.inputPres (gatherCell r.val k.val) (Or.inr (Or.inl rfl))).trans (hv.2.2.2.2.2.2.2.1 r k)
            simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
              gemmProd_view_mem_gather, gatherCell] at h1 ⊢
            rw [h1]; rfl
          have hexp : i32MemVal (s.mem.view (gemmProd cfg r ch k)) "expert_index_ptr" k.val = (expertOf r k : Int) := by
            have h1 := (hsim.inputPres (expertCell r.val k.val) (Or.inr (Or.inr (Or.inl rfl)))).trans (hv.2.2.2.2.2.2.2.2 r k)
            simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
              gemmProd_view_mem_expert, expertCell] at h1 ⊢
            rw [h1]; rfl
          have hM : i32MemVal (s.mem.view (gemmProd cfg r ch k)) "M_ptr" 0 = (2 : Int) := by
            have h1 := (hsim.inputPres (mCell r.val) (Or.inl rfl)).trans (hv.2.2.2.2.2.2.1 r)
            simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
              gemmProd_view_mem_M, mCell] at h1 ⊢
            rw [h1]; rfl
          obtain ⟨b2, hb2_step, hb2_pids, hb2_undef, hb2_np, hb2_guard, _, _, hb2_hit, hb2_other, hb2_fr, hb2_fw⟩ :=
            gemmCut0_step_and_foot cfg ch k (s.mem.view (gemmProd cfg r ch k)) rfl hM sRow hgath (expertOf r k) hexp
          rw [Segment.ofStmts_run_view, hb2_step] at hrunG
          simp only [Option.map_some, Option.some.injEq] at hrunG
          subst hrunG
          -- Matching Cut 0 step in `u`
          have hst0U : gU.pStage r ch sRow = 0 := by
            rcases h : gU.pStage r ch sRow with _ | _ | _ | _ | _ | _ | _ | _ <;>
              simp [h, expectedProdCursor, mapGemmPC] at hpcU_exp
            rfl
          obtain ⟨hstartU, htbU, hgtU⟩ := (hiU.prodView r ch sRow).1 hst0U
          obtain ⟨memU, hrunU_seg, hmemU_reads, hmemU_writes, _, hmemU_hit, hmemU_other, _, _⟩ :=
            prod_cut_segment_counter cfg.P cfg.twoChunks Bool.false (inp := inp) r ch sRow u.mem hstartU htbU hgtU
          have hstepU : step lU u (.agent (prod cfg.P r ch sRow))
              { mem := memU
                history := u.history ++ [.segment (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .counter)).reads u.mem)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .counter)).writes u.mem)]
                pending := u.pending
                pc := Function.update u.pc (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).next (.inl .counter) u.mem).cursor) } :=
            step.segment (l := lU) (s := u) (a := prod cfg.P r ch sRow) (pc := .inl .counter)
              (seg := (lU.program (prod cfg.P r ch sRow)).segment (.inl .counter))
              hatU rfl (by simp [lU, unifiedScaledLaunch_program_prod, liftProd, prodProgram])
              (fun q hq => by
                rw [unifiedScaledLaunch_program_prod] at hq
                dsimp only [liftProd] at hq
                rw [hmemU_reads, hmemU_writes] at hq
                rcases hq with h | ⟨j, rfl⟩
                · exact False.elim h
                · exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, prod], hnoIF.2 _⟩)
              (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)
          -- Compare cells and footprints
          have hviewG : (s.mem.setView (gemmProd cfg r ch k) b2).view (gemmProd cfg r ch k) = b2 :=
            DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl s.mem b2 hb2_pids hb2_undef hb2_np
          have hcellG_eq : (s.mem.setView (gemmProd cfg r ch k) b2).cell = memU.cell := by
            funext q
            by_cases hhit : ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks r.val sRow.val (ch.val * cfg.P + j.val)
            · rcases hhit with ⟨j, rfl⟩
              have hL : (s.mem.setView (gemmProd cfg r ch k) b2).cell
                  (gemmCell cfg.P cfg.twoChunks r.val sRow.val (ch.val * cfg.P + j.val)) =
                  b2.mem "grouped_gemm_out_ptr" (sRow.val * cfg.N + (ch.val * cfg.P + j.val)) := by
                have h1 := gemmProd_view_mem_out cfg r ch k (s.mem.setView (gemmProd cfg r ch k) b2)
                  (sRow.val * cfg.N + (ch.val * cfg.P + j.val))
                rw [hviewG] at h1
                simpa [gemmCell, totalCols, GemmConfig.N] using h1.symm
              rw [hL, hb2_hit j, scaledLaneGemmVal_eq_gemmLaneInputs cfg gather expertOf init s.mem r ch k j
                hsim.inputPres hund]
              exact (hmemU_hit j).symm
            · have hsegG_fs := Segment.ofStmts_footprintSound_of_cta
                (a := gemmProd cfg r ch k) (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl (gemmCut0Code cfg)
              have hnotW : q ∉ (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut0Code cfg)).writes s.mem := by
                intro hq
                simp only [Segment.ofStmts, hb2_fw, Set.mem_setOf_eq] at hq
                rcases hq with ⟨_, ⟨j, rfl⟩, rfl⟩
                refine hhit ⟨j, ?_⟩
                rw [gemmProd_viewAddr_plain cfg r ch k "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
                simp [gemmCell, totalCols, GemmConfig.N]
              have hGfr := hsegG_fs.frame s.mem (s.mem.setView (gemmProd cfg r ch k) b2)
                (by rw [Segment.ofStmts_run_view, hb2_step]; rfl) q hnotW
              have hUfr := hmemU_other q (fun j hq => hhit ⟨j, hq⟩)
              rw [hGfr, hUfr, hsim.cellEq]
          have hreadsG_sub : ((lG.program (gemmProd cfg r ch k)).segment (.inl .counter)).reads s.mem ⊆
              {q : Addr | IsGemmInputAddr q} := by
            intro q hq
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              hready, ↓reduceIte, hsegEq.2.1, Set.mem_union] at hq
            rcases hq with hq | hq
            · simp only [Segment.ofStmts] at hq
              rcases hq with ⟨bc, hbc, rfl⟩
              have hreg := hb2_fr hbc
              rw [gemmProd_viewAddr_plain cfg r ch k bc.1 bc.2 (Or.inl hreg)]
              exact hreg
            · exact gemmCut0GuardAddrs_subset_input r k hq
          have hwrites_eq : ((lG.program (gemmProd cfg r ch k)).segment (.inl .counter)).writes s.mem =
              ((lU.program (prod cfg.P r ch sRow)).segment (.inl .counter)).writes u.mem := by
            rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hmemU_writes]
            ext q
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              hready, ↓reduceIte, hsegEq.2.2.1, Segment.ofStmts, hb2_fw, Set.mem_setOf_eq]
            constructor
            · rintro ⟨_, ⟨j, rfl⟩, rfl⟩
              rw [gemmProd_viewAddr_plain cfg r ch k "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
              exact ⟨j, by simp [gemmCell, totalCols, GemmConfig.N]⟩
            · rintro ⟨j, rfl⟩
              refine ⟨⟨"grouped_gemm_out_ptr", sRow.val * cfg.N + (ch.val * cfg.P + j.val)⟩, ⟨j, rfl⟩, ?_⟩
              rw [gemmProd_viewAddr_plain cfg r ch k "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
              simp [gemmCell, totalCols, GemmConfig.N]
          have hnoInW : ∀ q ∈ ((lG.program (gemmProd cfg r ch k)).segment (.inl .counter)).writes s.mem,
              ¬ IsGemmInputAddr q := by
            intro q hq hi
            rw [hwrites_eq, unifiedScaledLaunch_program_prod] at hq
            dsimp only [liftProd] at hq
            rw [hmemU_writes] at hq
            rcases hq with ⟨j, rfl⟩
            simp [IsGemmInputAddr, IsGemmInputRegion, gemmCell] at hi
          refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (prod cfg.P r ch sRow)],
            run_append' hrunU (Run.cons hstepU (Run.nil _))⟩, hcellG_eq, ?_, hsim.pendingNil,
            ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
          · intro q hq
            have hnotW : q ∉ ((lG.program (gemmProd cfg r ch k)).segment (.inl .counter)).writes s.mem :=
              fun hw => hnoInW q hw hq
            have hfs := (compiledGemm_sound cfg w).footprints (gemmProd cfg r ch k) (.inl .counter)
            exact (hfs.frame s.mem _ (by rw [compiledGemmLaunchMode_program_prod]; exact success) q hnotW).trans
              (hsim.inputPres q hq)
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              simp only [sRow, Function.update_self, lU, unifiedScaledLaunch_program_prod,
                compiledGemmLaunchMode_program_prod, liftProd, liftGemmProd,
                prodProgram_next_of_guard cfg.P Bool.false r ch sRow .counter u.mem ⟨hstartU, by simp [htbU], by simp [hgtU]⟩,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .counter s.mem hready]
              simp only [Next.cursor, Option.map_some, mapDistCur, mapEmit,
                gProdCounterMode, Bool.false_eq_true, ↓reduceIte, gProdCounter, SiteEvent.emission, simMapAgent_prod, List.map_nil]
              congr 2; funext vs; split <;> split <;> simp_all [mapCompiledPC, mapGemmPC]
            · have hneU : prod cfg.P r' ch' (gather r' k') ≠ prod cfg.P r ch sRow := by
                intro h; obtain ⟨rfl, rfl, hsEq⟩ := prod_inj h
                have hkEq : k' = k := (gather r').injective hsEq
                subst hkEq; exact heq rfl
              simp only [Function.update_of_ne hneU, Function.update_of_ne heq]
              exact hsim.pcProd r' ch' k'
          · intro r' p'
            simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch sRow r' p')),
              Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]
            exact hsim.pcCons r' p'
          · intro b hb
            by_cases hba : b = gemmProd cfg r ch k
            · exact Or.inl ⟨r, ch, k, hba⟩
            · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              refine ⟨fun h => ?_, fun _ _ => by rw [hviewG]; exact hb2_guard⟩
              simp [compiledGemmLaunchMode_program_prod, liftGemmProd,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .counter s.mem hready, Next.cursor] at h
            · have hsame := DistState.sameLocal_setView_ne s.mem heq b2
              simp only [Function.update_of_ne heq]
              exact ⟨fun h => (sameLocal_undef_eq rfl hsame).symm.trans ((hsim.prodCtx r' ch' k').1 h),
                     fun pc' h => (gemmProdGuard_of_sameLocal hsame).mp ((hsim.prodCtx r' ch' k').2 pc' h)⟩
          · intro r' p'
            have hL1 : DistState.SameLocal (cta r' p') (s.mem.setView (gemmProd cfg r ch k) b2) s.mem :=
              sameLocal_symm' (DistState.sameLocal_setView_ne s.mem (Ne.symm (gemmProd_ne_cta r ch k r' p')) b2)
            have hL2 : DistState.SameLocal (cta r' p') u.mem memU := by
              have hfsU := (unifiedScaled_sound cfg.P cfg.hP cfg.twoChunks Bool.false w).footprints
                (prod cfg.P r ch sRow) (.inl .counter)
              obtain ⟨bU, hbU⟩ := (hfsU.confined u.mem memU (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)).1
              simp only [unifiedScaledLaunch_program_prod, liftProd, prodProgram] at hbU
              rw [hbU]
              exact DistState.sameLocal_setView_ne u.mem (Ne.symm (prod_ne_cta r ch sRow r' p')) bU
            exact sameLocal_trans' hL1 (sameLocal_trans' (hsim.consLocal r' p') hL2)
          · apply histSim_append_one hsim.histSim
            refine ⟨(simMapAgent_prod cfg gather r ch k).symm, hwrites_eq, ?_, ?_, hnoInW⟩
            · rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hmemU_reads]; exact Set.empty_subset _
            · intro q hq _; exact hreadsG_sub hq
          · intro r' ch' k' hEq; injection hEq with hAg
            obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj hAg; rfl
          · intro r' p' hEq; injection hEq with hAg
            exact False.elim (gemmProd_ne_cta r ch k r' p' hAg)
        | afterFirst =>
          have hgG : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k)) :=
            (hsim.prodCtx r ch k).2 .afterFirst (Or.inl ⟨atPC, by decide⟩)
          have hsegEq := gemmProd_seg_afterFirst_eq cfg r ch k s.mem hgG
          have hrunG : (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1FirstCode cfg)).run
              (gemmProdEntered cfg r ch k 0 s.mem) = some mem := by
            simpa [liftGemmProd, gemmProdProgramMode, gemmCursorOfMode, hgG, hsegEq.1] using success
          have hstU : gU.pStage r ch sRow = 2 := by
            rcases h : gU.pStage r ch sRow with _ | _ | _ | _ | _ | _ | _ | _ <;>
              simp [h, expectedProdCursor, mapGemmPC] at hpcU_exp
            rfl
          have hgU : ProdGuard ch.val (u.mem.view (prod cfg.P r ch sRow)) :=
            (hiU.prodView r ch sRow).2 (by omega) (by omega)
          obtain ⟨memU, hrunU_seg, hreadsU, hwritesU, hcellU_eq, _, _⟩ :=
            prod_cut_segment_afterFirst cfg.P Bool.false r ch sRow u.mem hgU
          have hstepU : step lU u (.agent (prod cfg.P r ch sRow))
              { mem := memU
                history := u.history ++ [.segment (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .afterFirst)).reads u.mem)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .afterFirst)).writes u.mem)]
                pending := u.pending
                pc := Function.update u.pc (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).next (.inl .afterFirst) u.mem).cursor) } :=
            step.segment (l := lU) (s := u) (a := prod cfg.P r ch sRow) (pc := .inl .afterFirst)
              (seg := (lU.program (prod cfg.P r ch sRow)).segment (.inl .afterFirst))
              hatU rfl (by simp [lU, unifiedScaledLaunch_program_prod, liftProd, prodProgram])
              (fun q hq => by
                rw [unifiedScaledLaunch_program_prod] at hq
                dsimp only [liftProd] at hq
                rw [hreadsU, hwritesU] at hq; simp at hq)
              (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)
          have hreadsG : ((lG.program (gemmProd cfg r ch k)).segment (.inl .afterFirst)).reads s.mem = ∅ := by
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.1]
            ext q; simp [Segment.ofStmts, gemmCut1First_foot]
          have hwritesG : ((lG.program (gemmProd cfg r ch k)).segment (.inl .afterFirst)).writes s.mem = ∅ := by
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.2.1]
            ext q; simp [Segment.ofStmts, gemmCut1First_foot]
          have hfsG := (compiledGemm_sound cfg w).footprints (gemmProd cfg r ch k) (.inl .afterFirst)
          have hcellG_same : mem.cell = s.mem.cell := by
            funext q
            exact hfsG.frame s.mem mem (by rw [compiledGemmLaunchMode_program_prod]; exact success) q
              (by rw [hwritesG]; exact Set.notMem_empty q)
          obtain ⟨bG, hbG⟩ := (hfsG.confined s.mem mem (by rw [compiledGemmLaunchMode_program_prod]; exact success)).1
          simp only [compiledGemmUnifiedLaunch, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode] at hbG
          have hfsU := (unifiedScaled_sound cfg.P cfg.hP cfg.twoChunks Bool.false w).footprints
            (prod cfg.P r ch sRow) (.inl .afterFirst)
          obtain ⟨bU, hbU⟩ := (hfsU.confined u.mem memU (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)).1
          simp only [unifiedScaledLaunch_program_prod, liftProd, prodProgram] at hbU
          refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (prod cfg.P r ch sRow)],
            run_append' hrunU (Run.cons hstepU (Run.nil _))⟩,
            by funext q; rw [congrFun hcellG_same q, congrFun hsim.cellEq q, ← hcellU_eq q],
            fun q hq => by rw [hcellG_same]; exact hsim.inputPres q hq, hsim.pendingNil,
            ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              simp [sRow, Function.update_self, lU, unifiedScaledLaunch_program_prod,
                compiledGemmLaunchMode_program_prod, liftProd, liftGemmProd,
                prodProgram_next_of_guard cfg.P Bool.false r ch sRow .afterFirst u.mem hgU,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .afterFirst s.mem hgG, Next.cursor]
            · have hneU : prod cfg.P r' ch' (gather r' k') ≠ prod cfg.P r ch sRow := by
                intro h; obtain ⟨rfl, rfl, hsEq⟩ := prod_inj h
                exact heq (by rw [(gather r').injective hsEq])
              simp only [Function.update_of_ne hneU, Function.update_of_ne heq]
              exact hsim.pcProd r' ch' k'
          · intro r' p'
            simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch sRow r' p')),
              Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]
            exact hsim.pcCons r' p'
          · intro b hb
            by_cases hba : b = gemmProd cfg r ch k
            · exact Or.inl ⟨r, ch, k, hba⟩
            · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              simp [compiledGemmLaunchMode_program_prod, liftGemmProd,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .afterFirst s.mem hgG, Next.cursor]
            · have hsame : DistState.SameLocal (gemmProd cfg r' ch' k') s.mem mem := by
                rw [hbG]; exact DistState.sameLocal_setView_ne s.mem heq bG
              simp only [Function.update_of_ne heq]
              exact ⟨fun h => (sameLocal_undef_eq rfl hsame).symm.trans ((hsim.prodCtx r' ch' k').1 h),
                     fun pc' h => (gemmProdGuard_of_sameLocal hsame).mp ((hsim.prodCtx r' ch' k').2 pc' h)⟩
          · intro r' p'
            have hL1 : DistState.SameLocal (cta r' p') mem s.mem := by
              rw [hbG]; exact sameLocal_symm' (DistState.sameLocal_setView_ne s.mem (Ne.symm (gemmProd_ne_cta r ch k r' p')) bG)
            have hL2 : DistState.SameLocal (cta r' p') u.mem memU := by
              rw [hbU]; exact DistState.sameLocal_setView_ne u.mem (Ne.symm (prod_ne_cta r ch sRow r' p')) bU
            exact sameLocal_trans' hL1 (sameLocal_trans' (hsim.consLocal r' p') hL2)
          · apply histSim_append_one hsim.histSim
            refine ⟨(simMapAgent_prod cfg gather r ch k).symm,
              (by rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hwritesG, hwritesU]),
              (by rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hreadsU]; exact Set.empty_subset _),
              (by intro q hq; rw [hreadsG] at hq; cases hq),
              (by intro q hq; rw [hwritesG] at hq; cases hq)⟩
          · intro r' ch' k' hEq; injection hEq with hAg
            obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj hAg; rfl
          · intro r' p' hEq; injection hEq with hAg
            exact False.elim (gemmProd_ne_cta r ch k r' p' hAg)
        | afterLast =>
          have hgG : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k)) :=
            (hsim.prodCtx r ch k).2 .afterLast (Or.inl ⟨atPC, by decide⟩)
          have hsegEq := gemmProd_seg_afterLast_eq cfg r ch k s.mem hgG
          have hrunG : (Segment.ofStmts (gemmProd cfg r ch k) (gemmCut1LastCode cfg)).run
              (gemmProdEntered cfg r ch k 1 s.mem) = some mem := by
            simpa [liftGemmProd, gemmProdProgramMode, gemmCursorOfMode, hgG, hsegEq.1] using success
          have hstU : gU.pStage r ch sRow = 4 := by
            rcases h : gU.pStage r ch sRow with _ | _ | _ | _ | _ | _ | _ | _ <;>
              simp [h, expectedProdCursor, mapGemmPC] at hpcU_exp
            rfl
          have hgU : ProdGuard ch.val (u.mem.view (prod cfg.P r ch sRow)) :=
            (hiU.prodView r ch sRow).2 (by omega) (by omega)
          obtain ⟨memU, hrunU_seg, hreadsU, hwritesU, _, hcellU_eq, _, _⟩ :=
            prod_cut_segment_afterLast cfg.P Bool.false r ch sRow u.mem hgU
          have hstepU : step lU u (.agent (prod cfg.P r ch sRow))
              { mem := memU
                history := u.history ++ [.segment (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .afterLast)).reads u.mem)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .afterLast)).writes u.mem)]
                pending := u.pending
                pc := Function.update u.pc (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).next (.inl .afterLast) u.mem).cursor) } :=
            step.segment (l := lU) (s := u) (a := prod cfg.P r ch sRow) (pc := .inl .afterLast)
              (seg := (lU.program (prod cfg.P r ch sRow)).segment (.inl .afterLast))
              hatU rfl (by simp [lU, unifiedScaledLaunch_program_prod, liftProd, prodProgram])
              (fun q hq => by
                rw [unifiedScaledLaunch_program_prod] at hq
                dsimp only [liftProd] at hq
                rw [hreadsU, hwritesU] at hq; simp at hq)
              (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)
          have hreadsG : ((lG.program (gemmProd cfg r ch k)).segment (.inl .afterLast)).reads s.mem = ∅ := by
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.1]
            ext q; simp [Segment.ofStmts, gemmCut1Last_foot]
          have hwritesG : ((lG.program (gemmProd cfg r ch k)).segment (.inl .afterLast)).writes s.mem = ∅ := by
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.2.1]
            ext q; simp [Segment.ofStmts, gemmCut1Last_foot]
          have hfsG := (compiledGemm_sound cfg w).footprints (gemmProd cfg r ch k) (.inl .afterLast)
          have hcellG_same : mem.cell = s.mem.cell := by
            funext q
            exact hfsG.frame s.mem mem (by rw [compiledGemmLaunchMode_program_prod]; exact success) q
              (by rw [hwritesG]; exact Set.notMem_empty q)
          obtain ⟨bG, hbG⟩ := (hfsG.confined s.mem mem (by rw [compiledGemmLaunchMode_program_prod]; exact success)).1
          simp only [compiledGemmUnifiedLaunch, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode] at hbG
          have hgG_after : GemmProdGuard ch.val (mem.view (gemmProd cfg r ch k)) := by
            rw [Segment.ofStmts_run_view] at hrunG
            obtain ⟨b', hb', rfl⟩ := Option.map_eq_some_iff.mp hrunG
            have hvEnt : (gemmProdEntered cfg r ch k 1 s.mem).view (gemmProd cfg r ch k) =
                (s.mem.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)) :=
              DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl s.mem _ rfl rfl rfl
            have hgEnt : GemmProdGuard ch.val ((gemmProdEntered cfg r ch k 1 s.mem).view (gemmProd cfg r ch k)) := by
              rw [hvEnt]
              exact ⟨hasReg_setReg_ne' hgG.1 (by decide),
                     hasReg_setReg_ne' hgG.2.1 (by decide),
                     hasReg_setReg_ne' hgG.2.2 (by decide)⟩
            have hpres := gemmCut1Last_step_preserves cfg hgEnt hb'
            have hvb' : ((gemmProdEntered cfg r ch k 1 s.mem).setView (gemmProd cfg r ch k) b').view
                (gemmProd cfg r ch k) = b' :=
              DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl _ b'
                hpres.2.1 hpres.2.2.1 hpres.2.2.2.1
            rw [hvb']; exact hpres.2.2.2.2
          have hfsU := (unifiedScaled_sound cfg.P cfg.hP cfg.twoChunks Bool.false w).footprints
            (prod cfg.P r ch sRow) (.inl .afterLast)
          obtain ⟨bU, hbU⟩ := (hfsU.confined u.mem memU (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)).1
          simp only [unifiedScaledLaunch_program_prod, liftProd, prodProgram] at hbU
          refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (prod cfg.P r ch sRow)],
            run_append' hrunU (Run.cons hstepU (Run.nil _))⟩,
            by funext q; rw [congrFun hcellG_same q, congrFun hsim.cellEq q, ← hcellU_eq q],
            fun q hq => by rw [hcellG_same]; exact hsim.inputPres q hq, hsim.pendingNil,
            ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              simp only [sRow, Function.update_self, lU, unifiedScaledLaunch_program_prod,
                compiledGemmLaunchMode_program_prod, liftProd, liftGemmProd,
                prodProgram_next_of_guard cfg.P Bool.false r ch sRow .afterLast u.mem hgU,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .afterLast s.mem hgG]
              simp only [Next.cursor, Option.map_some, mapDistCur, mapEmit, simMapAgent_prod,
                gProdBarrier, SiteEvent.emission, List.map_nil]
              rfl
            · have hneU : prod cfg.P r' ch' (gather r' k') ≠ prod cfg.P r ch sRow := by
                intro h; obtain ⟨rfl, rfl, hsEq⟩ := prod_inj h
                exact heq (by rw [(gather r').injective hsEq])
              simp only [Function.update_of_ne hneU, Function.update_of_ne heq]
              exact hsim.pcProd r' ch' k'
          · intro r' p'
            simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch sRow r' p')),
              Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]
            exact hsim.pcCons r' p'
          · intro b hb
            by_cases hba : b = gemmProd cfg r ch k
            · exact Or.inl ⟨r, ch, k, hba⟩
            · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              refine ⟨fun h => ?_, fun _ _ => hgG_after⟩
              simp [compiledGemmLaunchMode_program_prod, liftGemmProd,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .afterLast s.mem hgG, Next.cursor] at h
            · have hsame : DistState.SameLocal (gemmProd cfg r' ch' k') s.mem mem := by
                rw [hbG]; exact DistState.sameLocal_setView_ne s.mem heq bG
              simp only [Function.update_of_ne heq]
              exact ⟨fun h => (sameLocal_undef_eq rfl hsame).symm.trans ((hsim.prodCtx r' ch' k').1 h),
                     fun pc' h => (gemmProdGuard_of_sameLocal hsame).mp ((hsim.prodCtx r' ch' k').2 pc' h)⟩
          · intro r' p'
            have hL1 : DistState.SameLocal (cta r' p') mem s.mem := by
              rw [hbG]; exact sameLocal_symm' (DistState.sameLocal_setView_ne s.mem (Ne.symm (gemmProd_ne_cta r ch k r' p')) bG)
            have hL2 : DistState.SameLocal (cta r' p') u.mem memU := by
              rw [hbU]; exact DistState.sameLocal_setView_ne u.mem (Ne.symm (prod_ne_cta r ch sRow r' p')) bU
            exact sameLocal_trans' hL1 (sameLocal_trans' (hsim.consLocal r' p') hL2)
          · apply histSim_append_one hsim.histSim
            refine ⟨(simMapAgent_prod cfg gather r ch k).symm,
              (by rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hwritesG, hwritesU]),
              (by rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hreadsU]; exact Set.empty_subset _),
              (by intro q hq; rw [hreadsG] at hq; cases hq),
              (by intro q hq; rw [hwritesG] at hq; cases hq)⟩
          · intro r' ch' k' hEq; injection hEq with hAg
            obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj hAg; rfl
          · intro r' p' hEq; injection hEq with hAg
            exact False.elim (gemmProd_ne_cta r ch k r' p' hAg)
        | reset =>
          have hgG : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k)) :=
            (hsim.prodCtx r ch k).2 .reset (Or.inl ⟨atPC, by decide⟩)
          have hsegEq := gemmProd_seg_reset_eq cfg r ch k s.mem hgG
          have hrunG : (Segment.ofStmts (gemmProd cfg r ch k) (gemmResetStmts cfg)).run s.mem = some mem := by
            simpa [liftGemmProd, gemmProdProgramMode, gemmCursorOfMode, hgG, hsegEq.1] using success
          have hstU : gU.pStage r ch sRow = 6 := by
            rcases h : gU.pStage r ch sRow with _ | _ | _ | _ | _ | _ | _ | _ <;>
              simp [h, expectedProdCursor, mapGemmPC] at hpcU_exp
            rfl
          have hgU : ProdGuard ch.val (u.mem.view (prod cfg.P r ch sRow)) :=
            (hiU.prodView r ch sRow).2 (by omega) (by omega)
          obtain ⟨memU, hrunU_seg, hreadsU, hwritesU, hcellU_hit, hcellU_other, _, _⟩ :=
            prod_cut_segment_reset cfg.P Bool.false r ch sRow u.mem hgU
          have hstepU : step lU u (.agent (prod cfg.P r ch sRow))
              { mem := memU
                history := u.history ++ [.segment (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .reset)).reads u.mem)
                  (((lU.program (prod cfg.P r ch sRow)).segment (.inl .reset)).writes u.mem)]
                pending := u.pending
                pc := Function.update u.pc (prod cfg.P r ch sRow)
                  (((lU.program (prod cfg.P r ch sRow)).next (.inl .reset) u.mem).cursor) } :=
            step.segment (l := lU) (s := u) (a := prod cfg.P r ch sRow) (pc := .inl .reset)
              (seg := (lU.program (prod cfg.P r ch sRow)).segment (.inl .reset))
              hatU rfl (by simp [lU, unifiedScaledLaunch_program_prod, liftProd, prodProgram])
              (fun q hq => by
                rw [unifiedScaledLaunch_program_prod] at hq
                dsimp only [liftProd] at hq
                rw [hreadsU, hwritesU] at hq
                rcases hq with h | h
                · exact False.elim h
                · rw [Set.mem_singleton_iff] at h; subst h
                  exact ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, cntCell, prod], hnoIF.2 _⟩)
              (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)
          have hresetStep := gemmReset_step cfg ch.val (s.mem.view (gemmProd cfg r ch k)) hgG
          have hresetFoot := gemmReset_foot cfg ch.val (s.mem.view (gemmProd cfg r ch k)) hgG
          rw [Segment.ofStmts_run_view, hresetStep] at hrunG
          simp only [Option.map_some, Option.some.injEq] at hrunG
          subst hrunG
          have hreadsG : ((lG.program (gemmProd cfg r ch k)).segment (.inl .reset)).reads s.mem = ∅ := by
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.1]
            ext q; simp [Segment.ofStmts, hresetFoot]
          have hwritesG : ((lG.program (gemmProd cfg r ch k)).segment (.inl .reset)).writes s.mem = {cntCell r.val ch.val} := by
            simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
              gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.2.1]
            ext q
            simp only [Segment.ofStmts, hresetFoot, Set.mem_singleton_iff]
            constructor
            · rintro ⟨_, rfl, rfl⟩
              rw [gemmProd_viewAddr_plain cfg r ch k "gemm_counter" ch.val (Or.inr (Or.inr rfl))]
              rfl
            · rintro rfl
              refine ⟨⟨"gemm_counter", ch.val⟩, rfl, ?_⟩
              rw [gemmProd_viewAddr_plain cfg r ch k "gemm_counter" ch.val (Or.inr (Or.inr rfl))]
              rfl
          have hviewG : (s.mem.setView (gemmProd cfg r ch k)
              ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int))).view
              (gemmProd cfg r ch k) =
              (s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int) :=
            DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl s.mem _ rfl rfl rfl
          have hfsG := (compiledGemm_sound cfg w).footprints (gemmProd cfg r ch k) (.inl .reset)
          have hcellG_eq : (s.mem.setView (gemmProd cfg r ch k)
              ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int))).cell = memU.cell := by
            funext q
            by_cases hq : q = cntCell r.val ch.val
            · subst hq
              have hL : (s.mem.setView (gemmProd cfg r ch k)
                  ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int))).cell
                  (cntCell r.val ch.val) = .of .int 0 := by
                have h1 := gemmProd_view_mem_cnt cfg r ch k
                  (s.mem.setView (gemmProd cfg r ch k)
                    ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int))) ch.val
                rw [hviewG] at h1
                simpa [cntCell, BlockState.writeMemTyped, BlockState.writeMemAs] using h1.symm
              rw [hL, hcellU_hit]
            · have hGfr := hfsG.frame s.mem _ (by rw [compiledGemmLaunchMode_program_prod]; exact success) q
                (by rw [hwritesG]; exact hq)
              rw [hGfr, hcellU_other q hq, hsim.cellEq]
          have hfsU := (unifiedScaled_sound cfg.P cfg.hP cfg.twoChunks Bool.false w).footprints
            (prod cfg.P r ch sRow) (.inl .reset)
          obtain ⟨bU, hbU⟩ := (hfsU.confined u.mem memU (by rw [unifiedScaledLaunch_program_prod]; exact hrunU_seg)).1
          simp only [unifiedScaledLaunch_program_prod, liftProd, prodProgram] at hbU
          refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (prod cfg.P r ch sRow)],
            run_append' hrunU (Run.cons hstepU (Run.nil _))⟩, hcellG_eq, ?_, hsim.pendingNil,
            ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
          · intro q hq
            have hne : q ≠ cntCell r.val ch.val := by
              rintro rfl; simp [IsGemmInputAddr, IsGemmInputRegion, cntCell] at hq
            exact (hfsG.frame s.mem _ (by rw [compiledGemmLaunchMode_program_prod]; exact success) q
              (by rw [hwritesG]; exact hne)).trans (hsim.inputPres q hq)
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              simp [sRow, Function.update_self, lU, unifiedScaledLaunch_program_prod,
                compiledGemmLaunchMode_program_prod, liftProd, liftGemmProd,
                prodProgram_next_of_guard cfg.P Bool.false r ch sRow .reset u.mem hgU,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .reset s.mem hgG, Next.cursor]
            · have hneU : prod cfg.P r' ch' (gather r' k') ≠ prod cfg.P r ch sRow := by
                intro h; obtain ⟨rfl, rfl, hsEq⟩ := prod_inj h
                exact heq (by rw [(gather r').injective hsEq])
              simp only [Function.update_of_ne hneU, Function.update_of_ne heq]
              exact hsim.pcProd r' ch' k'
          · intro r' p'
            simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch sRow r' p')),
              Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]
            exact hsim.pcCons r' p'
          · intro b hb
            by_cases hba : b = gemmProd cfg r ch k
            · exact Or.inl ⟨r, ch, k, hba⟩
            · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
              simp [compiledGemmLaunchMode_program_prod, liftGemmProd,
                gemmProdProgramMode_next_of_guard cfg Bool.false r ch k .reset s.mem hgG, Next.cursor]
            · have hsame := DistState.sameLocal_setView_ne s.mem heq
                ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int))
              simp only [Function.update_of_ne heq]
              exact ⟨fun h => (sameLocal_undef_eq rfl hsame).symm.trans ((hsim.prodCtx r' ch' k').1 h),
                     fun pc' h => (gemmProdGuard_of_sameLocal hsame).mp ((hsim.prodCtx r' ch' k').2 pc' h)⟩
          · intro r' p'
            have hL1 : DistState.SameLocal (cta r' p')
                (s.mem.setView (gemmProd cfg r ch k)
                  ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int))) s.mem :=
              sameLocal_symm' (DistState.sameLocal_setView_ne s.mem (Ne.symm (gemmProd_ne_cta r ch k r' p'))
                ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int)))
            have hL2 : DistState.SameLocal (cta r' p') u.mem memU := by
              rw [hbU]; exact DistState.sameLocal_setView_ne u.mem (Ne.symm (prod_ne_cta r ch sRow r' p')) bU
            exact sameLocal_trans' hL1 (sameLocal_trans' (hsim.consLocal r' p') hL2)
          · apply histSim_append_one hsim.histSim
            refine ⟨(simMapAgent_prod cfg gather r ch k).symm,
              (by rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hwritesG, hwritesU]),
              (by rw [unifiedScaledLaunch_program_prod]; dsimp only [liftProd]; rw [hreadsU]; exact Set.empty_subset _),
              (by intro q hq; rw [hreadsG] at hq; cases hq),
              (by intro q hq hi; rw [hwritesG] at hq; rw [Set.mem_singleton_iff] at hq; subst hq
                  simp [IsGemmInputAddr, IsGemmInputRegion, cntCell] at hi)⟩
          · intro r' ch' k' hEq; injection hEq with hAg
            obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj hAg; rfl
          · intro r' p' hEq; injection hEq with hAg
            exact False.elim (gemmProd_ne_cta r ch k r' p' hAg)
    · -- Consumer segment step
      have hpcG := hunc.2.2.2.1 r p; rw [atPC] at hpcG
      cases pc with
      | inl _ => exact False.elim hpcG
      | inr cpc =>
        have hatU : u.pc (cta r p) = some (.ready (.inr cpc)) := by
          rw [hsim.pcCons r p, atPC]; rfl
        rw [compiledGemmLaunchMode_program_cta] at success
        have hfsC := (scaled_sound cfg.P cfg.hP cfg.twoChunks w).footprints (cta r p) cpc
        have hnlC := (scaled_sound cfg.P cfg.hP cfg.twoChunks w).localNext (cta r p)
        have hagAll : DistState.AgreesOn
            (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc |>.reads s.mem)
            s.mem u.mem := fun q _ => congrFun hsim.cellEq q
        obtain ⟨hreadsEq, hwritesEq, hdet⟩ := hfsC.reads_determine s.mem u.mem hagAll
          (by rw [scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w r p cpc]; exact hsim.consLocal r p)
        obtain ⟨memU, hrunU_seg, hagW, hlocU⟩ := hdet mem success
        have hnxEq : ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc s.mem =
            ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).next cpc u.mem :=
          hnlC cpc s.mem u.mem hagAll
            (by rw [scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w r p cpc]; exact hsim.consLocal r p)
        have hstepU : step lU u (.agent (cta r p))
            { mem := memU
              history := u.history ++ [.segment (cta r p)
                (((lU.program (cta r p)).segment (.inr cpc)).reads u.mem)
                (((lU.program (cta r p)).segment (.inr cpc)).writes u.mem)]
              pending := u.pending
              pc := Function.update u.pc (cta r p)
                (((lU.program (cta r p)).next (.inr cpc) u.mem).cursor) } :=
          step.segment (l := lU) (s := u) (a := cta r p) (pc := .inr cpc)
            (seg := (lU.program (cta r p)).segment (.inr cpc))
            hatU rfl (by rw [unifiedScaledLaunch_program_cta]; exact (scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w r p cpc))
            (fun q hq => by
              have hqS : q ∈ ((lG.program (cta r p)).segment (.inr cpc)).reads s.mem ∪
                  ((lG.program (cta r p)).segment (.inr cpc)).writes s.mem := by
                simpa [lG, lU, compiledGemmLaunchMode_program_cta, unifiedScaledLaunch_program_cta,
                  liftGemmCons, liftCons, hreadsEq, hwritesEq] using hq
              exact ⟨(haccG q hqS).1, hnoIF.2 q⟩)
            (by rw [unifiedScaledLaunch_program_cta]; exact hrunU_seg)
        have hcell_eq : mem.cell = memU.cell := by
          funext q
          by_cases hq : q ∈ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes s.mem
          · exact hagW q hq
          · have h1 := hfsC.frame s.mem mem success q hq
            have h2 := hfsC.frame u.mem memU hrunU_seg q (by rw [hwritesEq]; exact hq)
            rw [h1, h2, hsim.cellEq]
        obtain ⟨bG, hbG⟩ := (hfsC.confined s.mem mem success).1
        obtain ⟨bU, hbU⟩ := (hfsC.confined u.mem memU hrunU_seg).1
        rw [scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w r p cpc] at hbG hbU hlocU
        obtain ⟨hactC, hgC, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) success
        have hnoInW : ∀ q ∈ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes s.mem,
            ¬ IsGemmInputAddr q := by
          rw [← hwritesEq]
          have hcpcF : gU.fC.pc (cta r p) = some (.ready cpc) := by
            have h1 := hiU.pcCons r p; rw [hatU] at h1
            cases h2 : gU.fC.pc (cta r p) with
            | none => simp [h2, liftConsCur] at h1
            | some cur =>
              cases cur with
              | waiting _ _ _ => simp [h2, liftConsCur] at h1
              | ready cpc' => simp [h2, liftConsCur] at h1; subst h1; rfl
          obtain ⟨hactC, hgC⟩ := hiU.consGuardReady r p cpc hcpcF
          obtain ⟨_, _, _, hwritesU_eq, _⟩ := cons_segment_project hiU hcpcF hrunU_seg
          rw [hwritesU_eq]
          have hstCase := cStage_of_ready (hiU.cStageValid r p) ((hiU.cPcEq r p).symm.trans hcpcF)
          by_cases hloc : ∃ ch : Fin (chunkCount cfg.twoChunks), cpc = .inChunk ch .localReduce
          · rcases hloc with ⟨ch, rfl⟩
            obtain ⟨_, _, _, hwritesC, _⟩ := scaled_cut_segment_localReduce (hP := cfg.hP) (w := w) hgC
              (hiU.consGemmConst r 0 (colOf cfg.P cfg.twoChunks ch p))
              (hiU.consGemmConst r 1 (colOf cfg.P cfg.twoChunks ch p))
            rw [hwritesC]; intro q hq hi
            rw [Set.mem_singleton_iff] at hq; subst hq
            simp [IsGemmInputAddr, IsGemmInputRegion, reduceCell] at hi
          · by_cases hall : ∃ ch : Fin (chunkCount cfg.twoChunks), cpc = .inChunk ch .allreduce
            · rcases hall with ⟨ch, rfl⟩
              have hst16 : gU.cStage r p = 16 * ch.val + 16 := by
                rcases hstCase with ⟨_, h⟩ | ⟨ch', h | h | h | h | h | h | h | h⟩
                · cases h
                · cases h.2
                · cases h.2
                · cases h.2
                · cases h.2.1
                · cases h.2.1
                · cases h.2.1
                · cases h.2
                · cases h.2; exact h.1
              have hred : ∀ src : Fin 2, gU.fC.mem.cell (reduceCell src.val (ch.val * cfg.P + p.val)) =
                  .of .bf16 (some (inp src 0 (colOf cfg.P cfg.twoChunks ch p) + inp src 1 (colOf cfg.P cfg.twoChunks ch p))) := by
                intro src
                have h0_14 := hiU.cPhase2Mono r ch ⟨p, by omega⟩ ⟨0, cfg.hP⟩
                have hpoll : (if src.val = 0 then 16 * ch.val + 10 else 16 * ch.val + 12) ≤ gU.cStage r ⟨0, cfg.hP⟩ := by
                  fin_cases src <;> simp <;> omega
                have hsrc_8 := hiU.cPollMono r src ch hpoll
                have hsrc_p_4 := hiU.cPhase1Mono src ch ⟨⟨0, cfg.hP⟩, by omega⟩ p
                exact hiU.cReduceVal src p ch (by omega)
              obtain ⟨_, _, _, hwritesC, _⟩ := scaled_cut_segment_allreduce (hP := cfg.hP) (w := w) hgC (hred 0) (hred 1)
              rw [hwritesC]; intro q hq hi
              rw [Set.mem_singleton_iff] at hq; subst hq
              simp [IsGemmInputAddr, IsGemmInputRegion, outCell] at hi
            · obtain ⟨_, _, _, hwritesC, _⟩ := scaled_cut_segment_pure (hP := cfg.hP) (w := w) hactC hgC
                (fun ch => ⟨fun h => hloc ⟨ch, h⟩, fun h => hall ⟨ch, h⟩⟩)
              rw [hwritesC]; intro q hq; exact False.elim hq
        refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (cta r p)],
          run_append' hrunU (Run.cons hstepU (Run.nil _))⟩, hcell_eq,
          ?_, hsim.pendingNil, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
        · intro q hq
          have hnotW : q ∉ (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc).writes s.mem :=
            fun hw => hnoInW q hw hq
          exact (hfsC.frame s.mem mem success q hnotW).trans (hsim.inputPres q hq)
        · intro r' ch' k'
          simp only [Function.update_of_ne (prod_ne_cta r' ch' (gather r' k') r p),
            Function.update_of_ne (gemmProd_ne_cta r' ch' k' r p)]
          exact hsim.pcProd r' ch' k'
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, lU, unifiedScaledLaunch_program_cta,
              compiledGemmLaunchMode_program_cta, liftCons, liftGemmCons, ← hnxEq]
            rw [scaled_prog_next_of_guard (hP := cfg.hP) (w := w) hactC hgC]
            cases hfg : fixedGroup cfg.P cfg.twoChunks r p cpc with
            | none => rfl
            | some g =>
              simp only [Next.cursor, Option.map_some, mapDistCur, List.map_nil]
              have hact : (g.head.emission (cta r p)).actor = cta r p :=
                (cons_emission_actor_eq cfg.P cfg.twoChunks r p cpc g hfg)
              have hmapE : mapEmit (simMapAgent cfg gather) (g.head.emission (cta r p)) =
                  g.head.emission (cta r p) := by
                cases hg_e : g.head.emission (cta r p)
                simp only [hg_e] at hact
                simp [mapEmit, hact, simMapAgent_cta]
              rw [hmapE]; rfl
          · simp only [Function.update_of_ne heq]; exact hsim.pcCons r' p'
        · intro b hb
          by_cases hba : b = cta r p
          · exact Or.inr ⟨r, p, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
        · intro r' ch' k'
          have hne : gemmProd cfg r' ch' k' ≠ cta r p := gemmProd_ne_cta r' ch' k' r p
          have hsame : DistState.SameLocal (gemmProd cfg r' ch' k') s.mem mem := by
            rw [hbG]; exact DistState.sameLocal_setView_ne s.mem hne bG
          simp only [Function.update_of_ne hne]
          exact ⟨fun h => (sameLocal_undef_eq rfl hsame).symm.trans ((hsim.prodCtx r' ch' k').1 h),
                 fun pc' h => (gemmProdGuard_of_sameLocal hsame).mp ((hsim.prodCtx r' ch' k').2 pc' h)⟩
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            exact hlocU
          · have hL1 : DistState.SameLocal (cta r' p') mem s.mem := by
              rw [hbG]; exact sameLocal_symm' (DistState.sameLocal_setView_ne s.mem heq bG)
            have hL2 : DistState.SameLocal (cta r' p') u.mem memU := by
              rw [hbU]; exact DistState.sameLocal_setView_ne u.mem heq bU
            exact sameLocal_trans' hL1 (sameLocal_trans' (hsim.consLocal r' p') hL2)
        · apply histSim_append_one hsim.histSim
          refine ⟨rfl, by simpa [lG, lU, compiledGemmLaunchMode_program_cta,
            unifiedScaledLaunch_program_cta, liftGemmCons, liftCons] using hwritesEq.symm,
            by simp [lU, compiledGemmLaunchMode_program_cta, unifiedScaledLaunch_program_cta,
              liftGemmCons, liftCons, hreadsEq],
            by intro q hq hnq
               simp only [lU, compiledGemmLaunchMode_program_cta, unifiedScaledLaunch_program_cta,
                 liftGemmCons, liftCons, ← hreadsEq] at hq hnq
               exact False.elim (hnq hq),
            by simpa [compiledGemmLaunchMode_program_cta, liftGemmCons] using hnoInW⟩
        · intro r' ch' k' hEq; injection hEq with hAg
          exact False.elim (gemmProd_ne_cta r' ch' k' r p hAg.symm)
        · intro r' p' hEq; injection hEq with hAg; rw [hAg]
  | @fire a h t fn final vs atPC owned events =>
    rcases hsim.pcDom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer fire step
      have hcur := hunc.2.2.1 r ch k; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, hwhich, hfn⟩
      let sRow := gather r k
      have hatU : u.pc (prod cfg.P r ch sRow) =
          some (.waiting (mapEmit (simMapAgent cfg gather) h) [] (fun vs => mapCompiledPC (fn vs))) := by
        rw [hsim.pcProd r ch k, atPC]; rfl
      obtain ⟨mem', pend', v, hf, rfl, rfl⟩ := fireGroup_singleton_vs events
      have hprops := prod_emission_props cfg r ch.val (gemmProd cfg r ch k) h hwhich
      obtain ⟨memU', hfU, hpend', hcellEq', hlocS, hlocU⟩ :=
        fire_transfer_sim hsim.cellEq hsim.histSim hsim.pendingNil hiU.pendingNil hf hprops.1
      have haccG : h.event.AccessibleBy RepairedSourceConsumer.isSymm h.actor := by
        cases events with | cons hacc _ _ _ _ => exact hacc
      have haccU : (mapEmit (simMapAgent cfg gather) h).event.AccessibleBy RepairedSourceConsumer.isSymm
          (mapEmit (simMapAgent cfg gather) h).actor :=
        (event_accessible_map cfg gather h.actor h.event hprops.2.1).mpr haccG
      have hfgU : FireGroup lU (prod cfg.P r ch sRow) u.toMachine [mapEmit (simMapAgent cfg gather) h]
          { mem := memU'
            history := u.history ++ [.issued (prod cfg.P r ch sRow) (mapEmit (simMapAgent cfg gather) h)]
            pending := [] } [v] :=
        FireGroup.cons haccU (fun _ q _ _ => hnoIF.2 q) (no_pendingFence_of_nil hiU.pendingNil) hfU (FireGroup.nil _)
      have hstepU : step lU u (.agent (prod cfg.P r ch sRow))
          { mem := memU'
            history := u.history ++ [.issued (prod cfg.P r ch sRow) (mapEmit (simMapAgent cfg gather) h)]
            pending := []
            pc := Function.update u.pc (prod cfg.P r ch sRow) (some (.ready (mapCompiledPC (fn [v])))) } :=
        step.fire (l := lU) (s := u) (a := prod cfg.P r ch sRow) hatU (fun x hx => by
          rw [List.mem_singleton] at hx; subst hx
          simp [mapEmit, hactA, simMapAgent_prod, prod, Agent.within, sRow]) hfgU
      have hnotIn : ∀ q, IsGemmInputAddr q → mem'.cell q = s.mem.cell q := by
        intro q hq
        rcases hwhich with rfl | rfl
        · cases hf with
          | update _ _ _ _ =>
            exact w.read_other _ _ _ _ (by intro heq; subst heq; simp [IsGemmInputAddr, IsGemmInputRegion, cntCell] at hq)
        · cases hf with
          | update _ _ _ _ =>
            exact w.read_other _ _ _ _ (by intro heq; subst heq; simp [IsGemmInputAddr, IsGemmInputRegion, gemmDoneCell] at hq)
      refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (prod cfg.P r ch sRow)],
        run_append' hrunU (Run.cons hstepU (Run.nil _))⟩, hcellEq',
        fun q hq => (hnotIn q hq).trans (hsim.inputPres q hq), hpend', ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
      · intro r' ch' k'
        by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
        · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
          simp [Function.update_self, mapDistCur, sRow]
        · have hneU : prod cfg.P r' ch' (gather r' k') ≠ prod cfg.P r ch sRow := by
            intro h'; obtain ⟨rfl, rfl, hsEq⟩ := prod_inj h'
            exact heq (by rw [(gather r').injective hsEq])
          simp only [Function.update_of_ne hneU, Function.update_of_ne heq]
          exact hsim.pcProd r' ch' k'
      · intro r' p'
        simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch sRow r' p')),
          Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]
        exact hsim.pcCons r' p'
      · intro b hb
        by_cases hba : b = gemmProd cfg r ch k
        · exact Or.inl ⟨r, ch, k, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
      · intro r' ch' k'
        have hloc := hlocS (gemmProd cfg r' ch' k')
        have hundEq : (mem'.context (gemmProd cfg r' ch' k')).undef =
            (s.mem.context (gemmProd cfg r' ch' k')).undef := by
          have hl' : { s.mem.view (gemmProd cfg r' ch' k') with mem := (mem'.view (gemmProd cfg r' ch' k')).mem } =
              mem'.view (gemmProd cfg r' ch' k') := hloc
          exact (congrArg BlockState.undef hl').symm
        by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
        · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq.symm
          have hgBefore : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k)) :=
            (hsim.prodCtx r ch k).2 .counter (Or.inr ⟨h, [], fn, atPC⟩)
          have hgAfter : GemmProdGuard ch.val (mem'.view (gemmProd cfg r ch k)) :=
            (gemmProdGuard_of_sameLocal hloc).mp hgBefore
          refine ⟨fun hctr => ?_, fun _ _ => hgAfter⟩
          -- Waiting producers never transition back to `.counter`
          have hpcU' : u.pc (prod cfg.P r ch sRow) = some (.waiting (mapEmit (simMapAgent cfg gather) h) []
              (fun vs => mapCompiledPC (fn vs))) := hatU
          simp only [Function.update_self, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at hctr
          have hpcU_exp := (hiU.pcProd r ch sRow).symm.trans hpcU'
          rcases hs : gU.pStage r ch sRow with _ | _ | _ | _ | _ | _ | _ | _ <;>
            simp [hs, expectedProdCursor] at hpcU_exp
          · have hfnEq := hpcU_exp.2
            have hv0 := congrFun hfnEq [v]
            rw [hctr] at hv0
            cases v with
            | none => simp [mapCompiledPC, mapGemmPC] at hv0
            | some mv =>
              rcases mv with ⟨dt, val⟩
              cases dt with
              | nat =>
                by_cases hv1 : val = 1
                · subst hv1; simp [mapCompiledPC, mapGemmPC] at hv0
                · simp [mapCompiledPC, mapGemmPC, hv1] at hv0
              | _ => simp [mapCompiledPC, mapGemmPC] at hv0
          · have hfnEq := hpcU_exp.2
            have hv0 := congrFun hfnEq [v]
            rw [hctr] at hv0
            simp [mapCompiledPC, mapGemmPC] at hv0
        · simp only [Function.update_of_ne heq]
          exact ⟨fun h' => hundEq.trans ((hsim.prodCtx r' ch' k').1 h'),
                 fun pc' h' => (gemmProdGuard_of_sameLocal hloc).mp ((hsim.prodCtx r' ch' k').2 pc' h')⟩
      · intro r' p'
        exact sameLocal_trans' (sameLocal_symm' (hlocS (cta r' p')))
          (sameLocal_trans' (hsim.consLocal r' p') (hlocU (cta r' p')))
      · apply histSim_append_one hsim.histSim
        exact ⟨(simMapAgent_prod cfg gather r ch k).symm, rfl, hprops.1,
          hprops.2.2.1, hprops.2.2.2.1, hprops.2.2.2.2.1, hprops.2.2.2.2.2.1,
          hprops.2.2.2.2.2.2⟩
      · intro r' ch' k' hEq; injection hEq with hAg
        obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj hAg; rfl
      · intro r' p' hEq; injection hEq with hAg
        exact False.elim (gemmProd_ne_cta r ch k r' p' hAg)
    · -- Consumer fire step
      have hcur := hunc.2.2.2.1 r p; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, cpc, g, hactPC, hfg, rfl, hkEq, _⟩
      have hmapE : mapEmit (simMapAgent cfg gather) (g.head.emission (cta r p)) =
          g.head.emission (cta r p) := by
        cases he : g.head.emission (cta r p)
        simp only [he] at hactA
        simp [mapEmit, hactA, simMapAgent_cta]
      have hatU : u.pc (cta r p) =
          some (.waiting (g.head.emission (cta r p)) [] (fun vs => mapCompiledPC (fn vs))) := by
        rw [hsim.pcCons r p, atPC]; simp [mapDistCur, hmapE]
      obtain ⟨mem', pend', v, hf, rfl, rfl⟩ := fireGroup_singleton_vs events
      have hprops := cons_emission_props cfg r p cpc g hfg
      obtain ⟨memU', hfU, hpend', hcellEq', hlocS, hlocU⟩ :=
        fire_transfer_sim hsim.cellEq hsim.histSim hsim.pendingNil hiU.pendingNil hf hprops.1
      rw [hmapE] at hfU
      have haccG : (g.head.emission (cta r p)).event.AccessibleBy RepairedSourceConsumer.isSymm
          (g.head.emission (cta r p)).actor := by
        cases events with | cons hacc _ _ _ _ => exact hacc
      have hfgU : FireGroup lU (cta r p) u.toMachine [g.head.emission (cta r p)]
          { mem := memU'
            history := u.history ++ [.issued (cta r p) (g.head.emission (cta r p))]
            pending := [] } [v] :=
        FireGroup.cons haccG (fun _ q _ _ => hnoIF.2 q) (no_pendingFence_of_nil hiU.pendingNil) hfU (FireGroup.nil _)
      have hstepU : step lU u (.agent (cta r p))
          { mem := memU'
            history := u.history ++ [.issued (cta r p) (g.head.emission (cta r p))]
            pending := []
            pc := Function.update u.pc (cta r p) (some (.ready (mapCompiledPC (fn [v])))) } :=
        step.fire (l := lU) (s := u) (a := cta r p) hatU owned hfgU
      have hnotIn : ∀ q, IsGemmInputAddr q → mem'.cell q = s.mem.cell q := by
        intro q hq
        have hnoI := hprops.1
        have haccP := hprops.2.1
        generalize heC : g.head.emission (cta r p) = eC at hf hnoI haccP ⊢
        cases hf with
        | load _ _ _ | fence _ _ | wait _ _ _ _ _ _ _ _ => rfl
        | store _ p' m' _ =>
          exact w.read_other _ _ _ _ (fun heq => by subst heq; exact haccP .store q m' (by simp [Event.accesses]) hq)
        | update _ p' m' _ =>
          exact w.read_other _ _ _ _ (fun heq => by subst heq; exact haccP .update q m' (by simp [Event.accesses]) hq)
        | bump _ b _ _ =>
          cases b with
          | mk ctr op amt md =>
            cases ctr with
            | word p' =>
              exact w.read_other _ _ _ _ (fun heq => by subst heq; exact haccP op.kind q md (by simp [Event.accesses, Bump.accesses]) hq)
            | phase _ _ | rendezvous _ | delivered _ => rfl
        | discardAdd _ p' _ m' _ _ =>
          exact w.read_other _ _ _ _ (fun heq => by subst heq; exact haccP .update q m' (by simp [Event.accesses, Bump.accesses, SignalOp.kind]) hq)
        | initiate _ t _ => exact False.elim (hnoI t rfl)
      refine ⟨_, _, hstepU, ⟨⟨scU ++ [.agent (cta r p)],
        run_append' hrunU (Run.cons hstepU (Run.nil _))⟩, hcellEq',
        fun q hq => (hnotIn q hq).trans (hsim.inputPres q hq), hpend', ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
      · intro r' ch' k'
        simp only [Function.update_of_ne (prod_ne_cta r' ch' (gather r' k') r p),
          Function.update_of_ne (gemmProd_ne_cta r' ch' k' r p)]
        exact hsim.pcProd r' ch' k'
      · intro r' p'
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
          simp [Function.update_self, mapDistCur]
        · simp only [Function.update_of_ne heq]; exact hsim.pcCons r' p'
      · intro b hb
        by_cases hba : b = cta r p
        · exact Or.inr ⟨r, p, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
      · intro r' ch' k'
        have hne : gemmProd cfg r' ch' k' ≠ cta r p := gemmProd_ne_cta r' ch' k' r p
        have hloc := hlocS (gemmProd cfg r' ch' k')
        have hundEq : (mem'.context (gemmProd cfg r' ch' k')).undef =
            (s.mem.context (gemmProd cfg r' ch' k')).undef := by
          have hl' : { s.mem.view (gemmProd cfg r' ch' k') with mem := (mem'.view (gemmProd cfg r' ch' k')).mem } =
              mem'.view (gemmProd cfg r' ch' k') := hloc
          exact (congrArg BlockState.undef hl').symm
        simp only [Function.update_of_ne hne]
        exact ⟨fun h' => hundEq.trans ((hsim.prodCtx r' ch' k').1 h'),
               fun pc' h' => (gemmProdGuard_of_sameLocal hloc).mp ((hsim.prodCtx r' ch' k').2 pc' h')⟩
      · intro r' p'
        exact sameLocal_trans' (sameLocal_symm' (hlocS (cta r' p')))
          (sameLocal_trans' (hsim.consLocal r' p') (hlocU (cta r' p')))
      · apply histSim_append_one hsim.histSim
        exact ⟨rfl, hmapE.symm, hprops.1, hprops.2.1, hprops.2.2.1, hprops.2.2.2.1,
          hprops.2.2.2.2.1, hprops.2.2.2.2.2⟩
      · intro r' ch' k' hEq; injection hEq with hAg
        exact False.elim (gemmProd_ne_cta r' ch' k' r p hAg.symm)
      · intro r' p' hEq; injection hEq with hAg; rw [hAg]

private theorem sim_run_fwd (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    {sched : Schedule} {f : Config (CompiledGemmPC cfg.twoChunks)}
    (run : Run (compiledGemmUnifiedLaunch cfg w) ((compiledGemmUnifiedLaunch cfg w).initial init) sched f) :
    ∃ u, SimRel cfg gather expertOf init w f u := by
  have go : ∀ {s f : Config (CompiledGemmPC cfg.twoChunks)} {sc : Schedule},
      Run (compiledGemmUnifiedLaunch cfg w) s sc f →
      GemmUncondInv cfg Bool.false w s →
      (∃ u, SimRel cfg gather expertOf init w s u) →
      ∃ u', SimRel cfg gather expertOf init w f u' := by
    intro s f sc r
    induction r with
    | nil => intro _ hu; exact hu
    | cons st _ ih =>
      intro hunc ⟨u, hsim⟩
      obtain ⟨u', _, _, hsim', _, _⟩ := sim_step_fwd cfg gather expertOf w hv hsim hunc st
      exact ih (gemmUncondInv_step cfg Bool.false w hunc st) ⟨u', hsim'⟩
  exact go run (gemmUncondInv_init cfg Bool.false w init) ⟨_, simRel_init cfg gather expertOf w hv⟩

set_option maxHeartbeats 1200000 in
/-- Backward lifting of a single step from `unifiedScaledLaunch` to `compiledGemmUnifiedLaunch`
along `SimRel`: used for `¬ Fault`, `CanCompleteFromEveryPrefix`, and `Completes`. -/
private theorem sim_step_back (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    {s : Config (CompiledGemmPC cfg.twoChunks)} {u u' : Config (UnifiedScaledPC cfg.twoChunks)}
    {chU : Choice}
    (hsim : SimRel cfg gather expertOf init w s u)
    (hunc : GemmUncondInv cfg Bool.false w s)
    (hstU : step (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w) u chU u') :
    ∃ s' chG, step (compiledGemmUnifiedLaunch cfg w) s chG s' ∧
      (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2),
        chU = .agent (prod cfg.P r ch (gather r k)) → chG = .agent (gemmProd cfg r ch k)) ∧
      (∀ (r : Fin 2) (p : Fin cfg.P), chU = .agent (cta r p) → chG = .agent (cta r p)) := by
  let lG := compiledGemmUnifiedLaunch cfg w
  let lU := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w
  let initU := simInitU cfg gather expertOf init
  have hvU := simInitU_validInit cfg gather expertOf hv
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨gU, hiU⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.false w hvU hrunU
  have hnoIF := histSim_no_inFlight hsim.histSim
  cases hstU with
  | @deliver _ _ _ _ _ hout => simp [hiU.pendingNil] at hout
  | @segment aU pcU segU memU atPCU hcode _ haccU successU =>
    subst hcode
    rcases hiU.pcDom aU (by simp [atPCU]) with ⟨r, ch, sRow, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer segment lift
      let k := (gather r).symm sRow
      have hsRowEq : gather r k = sRow := (gather r).apply_symm_apply sRow
      have hpcEq := hsim.pcProd r ch k
      rw [hsRowEq, atPCU] at hpcEq
      cases hpcG : s.pc (gemmProd cfg r ch k) with
      | none => rw [hpcG] at hpcEq; cases hpcEq
      | some curG =>
        rw [hpcG] at hpcEq
        cases curG with
        | waiting _ _ _ => simp [mapDistCur] at hpcEq
        | ready pcG =>
          have hcur := hunc.2.2.1 r ch k; rw [hpcG] at hcur
          cases pcG with
          | inr _ => exact False.elim hcur
          | inl ppc =>
            have hrunG : ∃ memG,
                ((lG.program (gemmProd cfg r ch k)).segment (.inl ppc)).run s.mem = some memG ∧
                (∀ q ∈ ((lG.program (gemmProd cfg r ch k)).segment (.inl ppc)).reads s.mem ∪
                       ((lG.program (gemmProd cfg r ch k)).segment (.inl ppc)).writes s.mem,
                  AccessibleAt RepairedSourceConsumer.isSymm (gemmProd cfg r ch k) q) := by
              cases ppc with
              | counter =>
                have hready := gemmCut0Ready_of_validInit hv hsim.inputPres r ch k
                have hsegEq := gemmProd_seg_counter_eq cfg Bool.false r ch k s.mem hready
                have hM : i32MemVal (s.mem.view (gemmProd cfg r ch k)) "M_ptr" 0 = (2 : Int) := by
                  have h1 := (hsim.inputPres (mCell r.val) (Or.inl rfl)).trans (hv.2.2.2.2.2.2.1 r)
                  simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
                    gemmProd_view_mem_M, mCell] at h1 ⊢
                  rw [h1]; rfl
                have hgath : i32MemVal (s.mem.view (gemmProd cfg r ch k)) "gather_index_ptr" k.val = ((gather r k).val : Int) := by
                  have h1 := (hsim.inputPres (gatherCell r.val k.val) (Or.inr (Or.inl rfl))).trans (hv.2.2.2.2.2.2.2.1 r k)
                  simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
                    gemmProd_view_mem_gather, gatherCell] at h1 ⊢
                  rw [h1]; rfl
                have hexp : i32MemVal (s.mem.view (gemmProd cfg r ch k)) "expert_index_ptr" k.val = (expertOf r k : Int) := by
                  have h1 := (hsim.inputPres (expertCell r.val k.val) (Or.inr (Or.inr (Or.inl rfl)))).trans (hv.2.2.2.2.2.2.2.2 r k)
                  simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
                    gemmProd_view_mem_expert, expertCell] at h1 ⊢
                  rw [h1]; rfl
                obtain ⟨b2, hb2, _, _, _, _, _, _, _, _, hfr, hfw⟩ :=
                  gemmCut0_step_and_foot cfg ch k (s.mem.view (gemmProd cfg r ch k)) rfl hM (gather r k) hgath (expertOf r k) hexp
                refine ⟨s.mem.setView (gemmProd cfg r ch k) b2, ?_, ?_⟩
                · simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    hready, ↓reduceIte, hsegEq.1, Segment.ofStmts_run_view, hb2, Option.map_some]
                · intro q hq
                  simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    hready, ↓reduceIte, hsegEq.2.1, hsegEq.2.2.1, Set.mem_union] at hq
                  rcases hq with (hq | hq) | hq
                  · simp only [Segment.ofStmts] at hq
                    rcases hq with ⟨bc, hbc, rfl⟩
                    rw [gemmProd_viewAddr_plain cfg r ch k bc.1 bc.2 (Or.inl (hfr hbc))]
                    simp [AccessibleAt, Accessible, Agent.rankOf, gemmProd]
                  · simp only [gemmCut0GuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
                    rcases hq with rfl | rfl | rfl <;>
                      simp [AccessibleAt, Accessible, Agent.rankOf, gemmProd, mCell, gatherCell, expertCell]
                  · simp only [Segment.ofStmts, hfw, Set.mem_setOf_eq] at hq
                    rcases hq with ⟨_, ⟨j, rfl⟩, rfl⟩
                    rw [gemmProd_viewAddr_plain cfg r ch k "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
                    simp [AccessibleAt, Accessible, Agent.rankOf, gemmProd]
              | afterFirst =>
                have hgG := (hsim.prodCtx r ch k).2 .afterFirst (Or.inl ⟨hpcG, by decide⟩)
                have hsegEq := gemmProd_seg_afterFirst_eq cfg r ch k s.mem hgG
                obtain ⟨cut, hprep, hcode, _⟩ :=
                  gemmProd_cut1_first_prepare cfg r ch k (s.mem.view (gemmProd cfg r ch k)) hgG
                have hent := gemm_enter_afterFirst cfg r ch.val (chunk_cases' ch) (s.mem.view (gemmProd cfg r ch k))
                have hstep : stepStmts (gemmCut1FirstCode cfg) ((gemmProdEntered cfg r ch k 0 s.mem).view (gemmProd cfg r ch k)) =
                    some cut.evaluated.state := by
                  have hv0 : (gemmProdEntered cfg r ch k 0 s.mem).view (gemmProd cfg r ch k) =
                      (s.mem.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int)) :=
                    DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl s.mem _ rfl rfl rfl
                  rw [hv0, ← hcode]
                  exact Cursor.prepare_code_runs hprep hent
                refine ⟨(gemmProdEntered cfg r ch k 0 s.mem).setView (gemmProd cfg r ch k) cut.evaluated.state, ?_, ?_⟩
                · simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.1, Segment.ofStmts_run_view, hstep, Option.map_some]
                · intro q hq
                  simp [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    gemmCursorOfMode, hgG, hsegEq.2.1, hsegEq.2.2.1, Segment.ofStmts, gemmCut1First_foot] at hq
              | afterLast =>
                have hgG := (hsim.prodCtx r ch k).2 .afterLast (Or.inl ⟨hpcG, by decide⟩)
                have hsegEq := gemmProd_seg_afterLast_eq cfg r ch k s.mem hgG
                obtain ⟨cut, hprep, hcode, _⟩ :=
                  gemmProd_cut1_last_prepare cfg r ch k (s.mem.view (gemmProd cfg r ch k)) hgG
                have hent := gemm_enter_afterLast cfg r ch.val (chunk_cases' ch) (s.mem.view (gemmProd cfg r ch k))
                have hstep : stepStmts (gemmCut1LastCode cfg) ((gemmProdEntered cfg r ch k 1 s.mem).view (gemmProd cfg r ch k)) =
                    some cut.evaluated.state := by
                  have hv0 : (gemmProdEntered cfg r ch k 1 s.mem).view (gemmProd cfg r ch k) =
                      (s.mem.view (gemmProd cfg r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)) :=
                    DistState.view_setView (c := ⟨r.val, [2 * ch.val + k.val]⟩) rfl s.mem _ rfl rfl rfl
                  rw [hv0, ← hcode]
                  exact Cursor.prepare_code_runs hprep hent
                refine ⟨(gemmProdEntered cfg r ch k 1 s.mem).setView (gemmProd cfg r ch k) cut.evaluated.state, ?_, ?_⟩
                · simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.1, Segment.ofStmts_run_view, hstep, Option.map_some]
                · intro q hq
                  simp [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    gemmCursorOfMode, hgG, hsegEq.2.1, hsegEq.2.2.1, Segment.ofStmts, gemmCut1Last_foot] at hq
              | reset =>
                have hgG := (hsim.prodCtx r ch k).2 .reset (Or.inl ⟨hpcG, by decide⟩)
                have hsegEq := gemmProd_seg_reset_eq cfg r ch k s.mem hgG
                have hstep := gemmReset_step cfg ch.val (s.mem.view (gemmProd cfg r ch k)) hgG
                have hfoot := gemmReset_foot cfg ch.val (s.mem.view (gemmProd cfg r ch k)) hgG
                refine ⟨s.mem.setView (gemmProd cfg r ch k)
                  ((s.mem.view (gemmProd cfg r ch k)).writeMemTyped .int "gemm_counter" ch.val (0 : Int)), ?_, ?_⟩
                · simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.1, Segment.ofStmts_run_view, hstep, Option.map_some]
                · intro q hq
                  simp only [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode,
                    gemmCursorOfMode, hgG, ↓reduceIte, hsegEq.2.1, hsegEq.2.2.1, Segment.ofStmts, hfoot,
                    Set.mem_union, Set.mem_empty_iff_false, Set.mem_singleton_iff] at hq
                  rcases hq with ⟨_, h0, _⟩ | ⟨_, rfl, rfl⟩
                  · cases h0
                  · rw [gemmProd_viewAddr_plain cfg r ch k "gemm_counter" ch.val (Or.inr (Or.inr rfl))]
                    simp [AccessibleAt, Accessible, Agent.rankOf, gemmProd]
            obtain ⟨memG, hmemG, haccG⟩ := hrunG
            have hstepG : step lG s (.agent (gemmProd cfg r ch k))
                { mem := memG
                  history := s.history ++ [.segment (gemmProd cfg r ch k)
                    (((lG.program (gemmProd cfg r ch k)).segment (.inl ppc)).reads s.mem)
                    (((lG.program (gemmProd cfg r ch k)).segment (.inl ppc)).writes s.mem)]
                  pending := s.pending
                  pc := Function.update s.pc (gemmProd cfg r ch k)
                    (((lG.program (gemmProd cfg r ch k)).next (.inl ppc) s.mem).cursor) } :=
              step.segment (a := gemmProd cfg r ch k) (pc := .inl ppc)
                (seg := (lG.program (gemmProd cfg r ch k)).segment (.inl ppc))
                hpcG rfl (by cases ppc <;> simp [lG, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode])
                (fun q hq => ⟨haccG q hq, hnoIF.1 q⟩)
                hmemG
            refine ⟨_, .agent (gemmProd cfg r ch k), hstepG, ?_, ?_⟩
            · intro r' ch' k' hEq
              injection hEq with hAg
              obtain ⟨rfl, rfl, hsEq⟩ := prod_inj hAg
              have hk' : k' = k := by
                have := congrArg (gather r).symm hsEq
                simpa [k] using this.symm
              subst hk'; rfl
            · intro r' p' hEq
              injection hEq with hAg
              exact False.elim (prod_ne_cta r ch sRow r' p' hAg)
    · -- Consumer segment lift
      have hpcEq := hsim.pcCons r p
      rw [atPCU] at hpcEq
      cases hpcG : s.pc (cta r p) with
      | none => rw [hpcG] at hpcEq; cases hpcEq
      | some curG =>
        rw [hpcG] at hpcEq
        cases curG with
        | waiting _ _ _ => simp [mapDistCur] at hpcEq
        | ready pcG =>
          have hcur := hunc.2.2.2.1 r p; rw [hpcG] at hcur
          cases pcG with
          | inl _ => exact False.elim hcur
          | inr cpc =>
            simp only [Option.map_some, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq,
              mapDistCur, mapCompiledPC, Sum.map_inr, id_eq] at hpcEq
            subst hpcEq
            rw [unifiedScaledLaunch_program_cta] at successU
            have hfsC := (scaled_sound cfg.P cfg.hP cfg.twoChunks w).footprints (cta r p) cpc
            have hagAll : DistState.AgreesOn
                (((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)).segment cpc |>.reads u.mem)
                u.mem s.mem := fun q _ => (congrFun hsim.cellEq q).symm
            obtain ⟨hreadsEq, hwritesEq, hdet⟩ := hfsC.reads_determine u.mem s.mem hagAll
              (by rw [scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w r p cpc]; exact sameLocal_symm' (hsim.consLocal r p))
            obtain ⟨memG, hrunG, _, _⟩ := hdet memU successU
            have hstepG : step lG s (.agent (cta r p))
                { mem := memG
                  history := s.history ++ [.segment (cta r p)
                    (((lG.program (cta r p)).segment (.inr cpc)).reads s.mem)
                    (((lG.program (cta r p)).segment (.inr cpc)).writes s.mem)]
                  pending := s.pending
                  pc := Function.update s.pc (cta r p)
                    (((lG.program (cta r p)).next (.inr cpc) s.mem).cursor) } :=
              step.segment (l := lG) (s := s) (a := cta r p) (pc := .inr cpc)
                (seg := (lG.program (cta r p)).segment (.inr cpc))
                hpcG rfl (by rw [compiledGemmLaunchMode_program_cta]; exact scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w r p cpc)
                (fun q hq => by
                  have hqU : q ∈ ((lU.program (cta r p)).segment (.inr cpc)).reads u.mem ∪
                      ((lU.program (cta r p)).segment (.inr cpc)).writes u.mem := by
                    simpa [lG, lU, compiledGemmLaunchMode_program_cta, unifiedScaledLaunch_program_cta,
                      liftGemmCons, liftCons, hreadsEq, hwritesEq] using hq
                  exact ⟨(haccU q hqU).1, hnoIF.1 q⟩)
                (by rw [compiledGemmLaunchMode_program_cta]; exact hrunG)
            refine ⟨_, .agent (cta r p), hstepG, ?_, ?_⟩
            · intro r' ch' k' hEq; injection hEq with hAg
              exact False.elim (prod_ne_cta r' ch' (gather r' k') r p hAg.symm)
            · intro r' p' hEq; injection hEq with hAg; rw [hAg]
  | @fire aU hU tU fnU finalU vsU atPCU ownedU eventsU =>
    rcases hiU.pcDom aU (by simp [atPCU]) with ⟨r, ch, sRow, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer fire lift
      let k := (gather r).symm sRow
      have hsRowEq : gather r k = sRow := (gather r).apply_symm_apply sRow
      have hpcEq := hsim.pcProd r ch k
      rw [hsRowEq, atPCU] at hpcEq
      cases hpcG : s.pc (gemmProd cfg r ch k) with
      | none => rw [hpcG] at hpcEq; cases hpcEq
      | some curG =>
        rw [hpcG] at hpcEq
        cases curG with
        | ready _ => simp [mapDistCur] at hpcEq
        | waiting hG tG fnG =>
          have hcur := hunc.2.2.1 r ch k; rw [hpcG] at hcur
          rcases hcur with ⟨rfl, hactG, hwhich, _⟩
          simp only [Option.map_some, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq,
            mapDistCur, List.map_nil] at hpcEq
          rcases hpcEq with ⟨hhEq, rfl, _⟩
          obtain ⟨memU', pendU', v, hfU, _⟩ := fireGroup_singleton' eventsU
          have hprops := prod_emission_props cfg r ch.val (gemmProd cfg r ch k) hG hwhich
          have hcnt := histSim_count_eq (w := w) hsim.cellEq hsim.histSim
          have haccU : hU.event.AccessibleBy RepairedSourceConsumer.isSymm hU.actor := by
            cases eventsU with | cons hacc _ _ _ _ => exact hacc
          have haccG : hG.event.AccessibleBy RepairedSourceConsumer.isSymm hG.actor := by
            rw [hhEq] at haccU
            exact (event_accessible_map cfg gather hG.actor hG.event hprops.2.1).mp haccU
          have hfireG : ∃ memG', Fire lG s.toMachine hG memG' [] v := by
            rw [hhEq] at hfU
            rcases hwhich with rfl | rfl
            · cases hfU with
              | update _ _ _ _ =>
                have hc : s.mem.cell (cntCell r.val ch.val) = u.mem.cell (cntCell r.val ch.val) :=
                  congrFun hsim.cellEq _
                refine ⟨w.put s.mem (cntCell r.val ch.val) ((AtomicOp.add .nat 1).apply (s.mem.cell (cntCell r.val ch.val))), ?_⟩
                have hfu := Fire.update (l := lG) (s := s.toMachine) (gemmProd cfg r ch k) (cntCell r.val ch.val) (.atomic .gpu .acqRel) (AtomicOp.add .nat 1).apply
                simpa [lG, compiledGemmUnifiedLaunch, compiledGemmLaunchMode, gProdCounter, SiteEvent.emission,
                  hsim.pendingNil, hc] using hfu
            · cases hfU with
              | update _ _ _ _ =>
                have hc : s.mem.cell (gemmDoneCell r.val ch.val) = u.mem.cell (gemmDoneCell r.val ch.val) :=
                  congrFun hsim.cellEq _
                refine ⟨w.put s.mem (gemmDoneCell r.val ch.val) ((AtomicOp.add .nat 1).apply (s.mem.cell (gemmDoneCell r.val ch.val))), ?_⟩
                have hfu := Fire.update (l := lG) (s := s.toMachine) (gemmProd cfg r ch k) (gemmDoneCell r.val ch.val) (.atomic .sys .release) (AtomicOp.add .nat 1).apply
                simpa [lG, compiledGemmUnifiedLaunch, compiledGemmLaunchMode, gProdBarrier, SiteEvent.emission,
                  hsim.pendingNil, hc] using hfu
          obtain ⟨memG', hfG⟩ := hfireG
          have hfgG : FireGroup lG (gemmProd cfg r ch k) s.toMachine [hG]
              { mem := memG', history := s.history ++ [.issued (gemmProd cfg r ch k) hG], pending := [] } [v] :=
            FireGroup.cons haccG (fun _ q _ _ => hnoIF.1 q) (no_pendingFence_of_nil hsim.pendingNil) hfG (FireGroup.nil _)
          have hstepG : step lG s (.agent (gemmProd cfg r ch k))
              { mem := memG'
                history := s.history ++ [.issued (gemmProd cfg r ch k) hG]
                pending := []
                pc := Function.update s.pc (gemmProd cfg r ch k) (some (.ready (fnG [v]))) } :=
            step.fire hpcG (fun x hx => by
              rw [List.mem_singleton] at hx; subst hx
              simp [hactG, gemmProd, Agent.within]) hfgG
          refine ⟨_, .agent (gemmProd cfg r ch k), hstepG, ?_, ?_⟩
          · intro r' ch' k' hEq; injection hEq with hAg
            obtain ⟨rfl, rfl, hsEq⟩ := prod_inj hAg
            have hk' : k' = k := by simpa [k] using (congrArg (gather r).symm hsEq).symm
            subst hk'; rfl
          · intro r' p' hEq; injection hEq with hAg
            exact False.elim (prod_ne_cta r ch sRow r' p' hAg)
    · -- Consumer fire lift
      have hpcEq := hsim.pcCons r p
      rw [atPCU] at hpcEq
      cases hpcG : s.pc (cta r p) with
      | none => rw [hpcG] at hpcEq; cases hpcEq
      | some curG =>
        rw [hpcG] at hpcEq
        cases curG with
        | ready _ => simp [mapDistCur] at hpcEq
        | waiting hG tG fnG =>
          have hcur := hunc.2.2.2.1 r p; rw [hpcG] at hcur
          rcases hcur with ⟨rfl, hactG, cpc, g, hactPC, hfg, rfl, _, _⟩
          have hmapE : mapEmit (simMapAgent cfg gather) (g.head.emission (cta r p)) =
              g.head.emission (cta r p) := by
            cases he : g.head.emission (cta r p)
            simp only [he] at hactG; simp [mapEmit, hactG, simMapAgent_cta]
          simp only [Option.map_some, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq,
            mapDistCur, List.map_nil, hmapE] at hpcEq
          rcases hpcEq with ⟨rfl, rfl, _⟩
          obtain ⟨memU', pendU', v, hfU, _⟩ := fireGroup_singleton' eventsU
          have hprops := cons_emission_props cfg r p cpc g hfg
          have hcnt := histSim_count_eq (w := w) hsim.cellEq hsim.histSim
          have haccU : (g.head.emission (cta r p)).event.AccessibleBy RepairedSourceConsumer.isSymm
              (g.head.emission (cta r p)).actor := by
            cases eventsU with | cons hacc _ _ _ _ => exact hacc
          have hfireG : ∃ memG', Fire lG s.toMachine (g.head.emission (cta r p)) memG' [] v := by
            have hnoI := hprops.1
            have hpS' : s.toMachine.pending = [] := hsim.pendingNil
            generalize heDef : g.head.emission (cta r p) = eC at hfU hnoI ⊢
            cases hfU with
            | load a q m =>
              refine ⟨s.mem, ?_⟩
              have hc : s.mem.cell q = u.mem.cell q := congrFun hsim.cellEq q
              have hfl := Fire.load (l := lG) (s := s.toMachine) a q m
              simpa [hpS', hc] using hfl
            | store a q m val =>
              refine ⟨w.put s.mem q val, ?_⟩
              have hfs := Fire.store (l := lG) (s := s.toMachine) a q m val
              simpa [lG, compiledGemmUnifiedLaunch, compiledGemmLaunchMode, hpS'] using hfs
            | update a q m f =>
              have hc : s.mem.cell q = u.mem.cell q := congrFun hsim.cellEq q
              refine ⟨w.put s.mem q (f (s.mem.cell q)), ?_⟩
              have hfu := Fire.update (l := lG) (s := s.toMachine) a q m f
              simpa [lG, compiledGemmUnifiedLaunch, compiledGemmLaunchMode, hpS', hc] using hfu
            | fence a m =>
              refine ⟨s.mem, ?_⟩
              have hff := Fire.fence (l := lG) (s := s.toMachine) a m
              simpa [hpS'] using hff
            | wait a c cmp n m old read en =>
              refine ⟨s.mem, ?_⟩
              have hfw := Fire.wait (l := lG) (s := s.toMachine) a c cmp n m old (by rw [hcnt c]; exact read) en
              simpa [hpS'] using hfw
            | bump a b old read =>
              have hfb := Fire.bump (l := lG) (s := s.toMachine) a b old (fun h => by rw [hcnt b.counter]; exact read h)
              exact ⟨_, by simpa [hpS'] using hfb⟩
            | discardAdd a q n m old read =>
              refine ⟨w.put s.mem q (.of .nat (old + n)), ?_⟩
              have hfd := Fire.discardAdd (l := lG) (s := s.toMachine) a q n m old (by rw [hcnt (.word q)]; exact read)
              simpa [lG, compiledGemmUnifiedLaunch, compiledGemmLaunchMode, hpS'] using hfd
            | initiate a t sz => exact False.elim (hnoI t rfl)
          obtain ⟨memG', hfG⟩ := hfireG
          have hfgG : FireGroup lG (cta r p) s.toMachine [g.head.emission (cta r p)]
              { mem := memG', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := [] } [v] :=
            FireGroup.cons haccU (fun _ q _ _ => hnoIF.1 q) (no_pendingFence_of_nil hsim.pendingNil) hfG (FireGroup.nil _)
          have hstepG : step lG s (.agent (cta r p))
              { mem := memG'
                history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))]
                pending := []
                pc := Function.update s.pc (cta r p) (some (.ready (fnG [v]))) } :=
            step.fire hpcG ownedU hfgG
          refine ⟨_, .agent (cta r p), hstepG, ?_, ?_⟩
          · intro r' ch' k' hEq; injection hEq with hAg
            exact False.elim (prod_ne_cta r' ch' (gather r' k') r p hAg.symm)
          · intro r' p' hEq; injection hEq with hAg; rw [hAg]

/-! #### Happens-Before Back-Transfer & DRF Transfer -/

private theorem scope_covers_map (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (sc : Scope) (hsc : sc ≠ .cta) (a b : Agent) :
    sc.covers (simMapAgent cfg gather a) (simMapAgent cfg gather b) ↔ sc.covers a b := by
  cases sc with
  | cta => exact False.elim (hsc rfl)
  | gpu => simp [Scope.covers, simMapAgent_rankOf]
  | sys => simp [Scope.covers]

private theorem mode_pairs_map (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (p : Addr) (a b : Agent) (m m' : Mode)
    (hm : ∀ s o, m = .atomic s o → s ≠ .cta) (hm' : ∀ s o, m' = .atomic s o → s ≠ .cta) :
    Mode.Pairs .global p (simMapAgent cfg gather a) (simMapAgent cfg gather b) m m' ↔
      Mode.Pairs .global p a b m m' := by
  cases m <;> cases m' <;> simp only [Mode.Pairs]
  case atomic.atomic s o s' o' =>
    rw [scope_covers_map cfg gather s (hm s o rfl) a b,
        scope_covers_map cfg gather s' (hm' s' o' rfl) a b]
  case shmem.shmem =>
    rw [simMapAgent_rankOf]

private theorem mode_atomicFor_map (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (a b : Agent) (m m' : Mode)
    (hm : ∀ s o, m = .atomic s o → s ≠ .cta) (hm' : ∀ s o, m' = .atomic s o → s ≠ .cta) :
    Mode.AtomicFor (simMapAgent cfg gather a) (simMapAgent cfg gather b) m m' ↔
      Mode.AtomicFor a b m m' := by
  cases m <;> cases m' <;> simp only [Mode.AtomicFor]
  case atomic.atomic s o s' o' =>
    rw [scope_covers_map cfg gather s (hm s o rfl) a b,
        scope_covers_map cfg gather s' (hm' s' o' rfl) a b]

private theorem simMapAgent_inj_active {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {a b : Agent}
    (ha : (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = gemmProd cfg r ch k) ∨
          (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p))
    (hb : (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), b = gemmProd cfg r ch k) ∨
          (∃ (r : Fin 2) (p : Fin cfg.P), b = cta r p))
    (heq : simMapAgent cfg gather a = simMapAgent cfg gather b) : a = b := by
  rcases ha with ⟨r1, ch1, k1, rfl⟩ | ⟨r1, p1, rfl⟩ <;>
  rcases hb with ⟨r2, ch2, k2, rfl⟩ | ⟨r2, p2, rfl⟩
  · rw [simMapAgent_prod, simMapAgent_prod] at heq
    obtain ⟨rfl, rfl, hsEq⟩ := prod_inj heq
    rw [(gather r1).injective hsEq]
  · rw [simMapAgent_prod, simMapAgent_cta] at heq
    exact False.elim (prod_ne_cta r1 ch1 (gather r1 k1) r2 p2 heq)
  · rw [simMapAgent_cta, simMapAgent_prod] at heq
    exact False.elim (prod_ne_cta r2 ch2 (gather r2 k2) r1 p1 heq.symm)
  · rw [simMapAgent_cta, simMapAgent_cta] at heq; exact heq

private theorem directHB_back {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2} {w : CellWrites}
    {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hunc : GemmUncondInv cfg Bool.false w s)
    (hs : HistSim cfg gather s.history u.history)
    {p : Addr} {i j : Nat}
    (hdir : DirectHB (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w) u.history p i j) :
    DirectHB (compiledGemmUnifiedLaunch cfg w) s.history p i j := by
  let lG := compiledGemmUnifiedLaunch cfg w
  let lU := unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w
  obtain ⟨y1, y2, hy1, hy2, hlt, hbody⟩ := hdir
  have hlen := hs.1
  have hj_ltU : j < u.history.length := (List.getElem?_eq_some_iff.mp hy2).1
  have hi_ltU : i < u.history.length := Nat.lt_trans hlt hj_ltU
  have hi_ltG : i < s.history.length := by omega
  have hj_ltG : j < s.history.length := by omega
  obtain ⟨x1, hx1⟩ : ∃ x1, s.history[i]? = some x1 := ⟨s.history[i], List.getElem?_eq_getElem hi_ltG⟩
  obtain ⟨x2, hx2⟩ : ∃ x2, s.history[j]? = some x2 := ⟨s.history[j], List.getElem?_eq_getElem hj_ltG⟩
  have hsim1 := hs.2 i hi_ltG x1 y1 hx1 hy1
  have hsim2 := hs.2 j hj_ltG x2 y2 hx2 hy2
  refine ⟨x1, x2, hx1, hx2, hlt, ?_⟩
  rcases hbody with ⟨aU, hpa1, hpa2⟩ | hround | ⟨a, t, _, hdel⟩ |
      ⟨ev1, ev2, c, m, hev1, hev2, hrel, hrf, hsync⟩ | hcnt | hbar | hquiet
  · -- ProgramOrder
    have hactive : ∀ z ∈ s.history, ∀ a, z.program? = some a →
        (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = gemmProd cfg r ch k) ∨
        (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p) := by
      intro z hz a hza
      rcases hunc.1 z hz with ⟨r, ch, k, hp, _⟩ | ⟨r, p, hp, _⟩
      · rw [hp] at hza; cases hza; exact Or.inl ⟨r, ch, k, rfl⟩
      · rw [hp] at hza; cases hza; exact Or.inr ⟨r, p, rfl⟩
    have hm1 : ∃ a1, x1.program? = some a1 ∧ aU = simMapAgent cfg gather a1 := by
      cases x1 <;> cases y1 <;> (simp only [mapOccSim] at hsim1; try exact False.elim hsim1)
      · simp [Occurrence.program?] at hpa1; exact ⟨_, rfl, hpa1.symm.trans hsim1.1⟩
      · simp [Occurrence.program?] at hpa1; exact ⟨_, rfl, hpa1.symm.trans hsim1.1⟩
    have hm2 : ∃ a2, x2.program? = some a2 ∧ aU = simMapAgent cfg gather a2 := by
      cases x2 <;> cases y2 <;> (simp only [mapOccSim] at hsim2; try exact False.elim hsim2)
      · simp [Occurrence.program?] at hpa2; exact ⟨_, rfl, hpa2.symm.trans hsim2.1⟩
      · simp [Occurrence.program?] at hpa2; exact ⟨_, rfl, hpa2.symm.trans hsim2.1⟩
    obtain ⟨a1, h1, ha1⟩ := hm1
    obtain ⟨a2, h2, ha2⟩ := hm2
    have heq : a1 = a2 := simMapAgent_inj_active
      (hactive x1 (List.mem_of_getElem? hx1) a1 h1)
      (hactive x2 (List.mem_of_getElem? hx2) a2 h2)
      (ha1.symm.trans ha2)
    subst heq
    exact Or.inl ⟨a1, h1, h2⟩
  · -- RoundEdge
    refine Or.inr (Or.inl ?_)
    obtain ⟨c, a, b, m, m', members, k, hkind, hros, hnd, ham, hbm, hinit, hkpos, _, hsrc, hdst,
      hall, ⟨harrI, harrJ⟩, hpairs⟩ := hround
    have hcta_of_mem : ∀ z ∈ members, ∃ (r' : Fin 2) (p' : Fin cfg.P), z = cta r' p' := by
      intro z hz
      cases c with
      | rendezvous n =>
        match n with
        | 0 =>
          simp [unifiedScaledLaunch] at hros; subst hros
          simp only [gridRoster, List.mem_map, List.mem_finRange, true_and] at hz
          obtain ⟨p', rfl⟩ := hz; exact ⟨0, p', rfl⟩
        | 2 =>
          simp [unifiedScaledLaunch] at hros; subst hros
          simp only [gridRoster, List.mem_map, List.mem_finRange, true_and] at hz
          obtain ⟨p', rfl⟩ := hz; exact ⟨1, p', rfl⟩
        | 1 | _ + 3 => simp [unifiedScaledLaunch] at hros
      | phase _ _ | word _ | delivered _ => simp [unifiedScaledLaunch] at hros
    have hrosG : lG.roster c = some members := by
      cases c with
      | rendezvous n => simpa [lG, lU, compiledGemmLaunchMode, unifiedScaledLaunch] using hros
      | phase _ _ | word _ | delivered _ => simp [unifiedScaledLaunch] at hros
    have hfix : ∀ (n : Nat) (z w : Occurrence), n < s.history.length →
        s.history[n]? = some z → u.history[n]? = some w →
        ∀ who ev, w.event? = some (who, ev) →
          who ∈ members → z.event? = some (who, ev) := by
      intro n z w hn hz hw who ev hev hmem
      have hmn := hs.2 n hn z w hz hw
      cases z <;> cases w <;> (simp only [mapOccSim] at hmn; try exact False.elim hmn)
      · simp [Occurrence.event?] at hev
      rename_i aG eG aU' eU'
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      rcases hmn with ⟨rfl, rfl, _⟩
      have hactG : (∃ r' ch' k', eG.actor = gemmProd cfg r' ch' k') ∨ (∃ (r' : Fin 2) (p' : Fin cfg.P), eG.actor = cta r' p') := by
        rcases hunc.1 (.issued aG eG) (List.mem_of_getElem? hz) with ⟨r', ch', k', _, ho⟩ | ⟨r', p', _, ho⟩
        · exact Or.inl ⟨r', ch', k', ho⟩
        · exact Or.inr ⟨r', p', ho⟩
      obtain ⟨r', p', hrp⟩ := hcta_of_mem _ hmem
      have h := simMapAgent_inj_active hactG (Or.inr ⟨r', p', rfl⟩) (hrp.trans (simMapAgent_cta cfg gather r' p').symm)
      have heq : eG.actor = simMapAgent cfg gather eG.actor := by rw [h, simMapAgent_cta]
      simp [Occurrence.event?, mapEmit, ← heq]
    have hsrcG : (s.history[i]? >>= Occurrence.event?) = some (a, .bump ⟨c, .add, 1, m⟩) := by
      rw [hx1]; rw [hy1] at hsrc
      exact hfix i x1 y1 hi_ltG hx1 hy1 a _ hsrc ham
    have hdstG : (s.history[j]? >>= Occurrence.event?) = some (b, .wait c .ge (k * members.length) m') := by
      rw [hx2]; rw [hy2] at hdst
      exact hfix j x2 y2 hj_ltG hx2 hy2 b _ hdst hbm
    have hcountEq : ∀ n ≤ j, ∀ who ∈ members,
        ((s.history.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) =
        ((u.history.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) := by
      intro n hn who hwho
      have htakeSim : HistSim cfg gather (s.history.take n) (u.history.take n) := by
        refine ⟨by simp [hs.1], fun idx hidx a1 b1 ha1 hb1 => ?_⟩
        rw [List.length_take] at hidx
        have hlt1 : idx < s.history.length := Nat.lt_of_lt_of_le hidx (Nat.min_le_right _ _)
        have hlt2 : idx < n := Nat.lt_of_lt_of_le hidx (Nat.min_le_left _ _)
        rw [List.getElem?_take_of_lt hlt2] at ha1 hb1
        exact hs.2 idx hlt1 a1 b1 ha1 hb1
      rw [histSim_trace_eq htakeSim, List.countP_map]
      refine List.countP_congr fun ae hae => ?_
      simp only [Function.comp_apply, decide_eq_true_eq]
      obtain ⟨r', p', rfl⟩ := hcta_of_mem who hwho
      constructor
      · rintro ⟨h1, hb⟩; exact ⟨by rw [h1, simMapAgent_cta], hb⟩
      · rintro ⟨hmap, hb⟩
        -- Since `ae ∈ (s.history.take n).filterMap Occurrence.event?`, `ae.1` is an active actor
        obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hae
        have hoccS : occ ∈ s.history := List.mem_of_mem_take hocc
        have hact : (∃ r1 ch1 k1, ae.1 = gemmProd cfg r1 ch1 k1) ∨ (∃ (r1 : Fin 2) (p1 : Fin cfg.P), ae.1 = cta r1 p1) := by
          cases occ with
          | segment _ _ _ => simp [Occurrence.event?] at hev
          | delivered _ _ _ =>
            rcases hunc.1 _ hoccS with ⟨_, _, _, h0, _⟩ | ⟨_, _, h0, _⟩ <;> simp [Occurrence.program?] at h0
          | issued ag em =>
            simp [Occurrence.event?] at hev; subst hev
            rcases hunc.1 _ hoccS with ⟨r1, ch1, k1, _, ho⟩ | ⟨r1, p1, _, ho⟩
            · exact Or.inl ⟨r1, ch1, k1, ho⟩
            · exact Or.inr ⟨r1, p1, ho⟩
        exact ⟨simMapAgent_inj_active hact (Or.inr ⟨r', p', rfl⟩) (hmap.trans (simMapAgent_cta cfg gather r' p').symm), hb⟩
    refine ⟨c, a, b, m, m', members, k, hkind, hrosG, hnd, ham, hbm,
      by cases c <;> simp [Launch.initialCount, compiledGemmLaunchMode, unifiedScaledLaunch] at hinit ⊢,
      hkpos, hlt, hsrcG, hdstG, ?_, ⟨?_, ?_⟩, hpairs⟩
    · intro z hz ae hae bp hbp hbc
      obtain ⟨idx, hidx, hzeq⟩ := List.mem_iff_getElem.mp hz
      have hget : (s.history.take j)[idx]? = some z := by rw [← hzeq]; exact List.getElem?_eq_getElem hidx
      rw [List.length_take] at hidx
      have hlt_n : idx < j := Nat.lt_of_lt_of_le hidx (Nat.min_le_left _ _)
      have hlt_G : idx < s.history.length := Nat.lt_of_lt_of_le hidx (Nat.min_le_right _ _)
      rw [List.getElem?_take_of_lt hlt_n] at hget
      have hlt_U : idx < u.history.length := by omega
      obtain ⟨wOcc, hwOcc⟩ : ∃ wOcc, u.history[idx]? = some wOcc := ⟨u.history[idx], List.getElem?_eq_getElem hlt_U⟩
      have hms := hs.2 idx hlt_G z wOcc hget hwOcc
      cases z <;> cases wOcc <;> (simp only [mapOccSim] at hms; try exact False.elim hms)
      · simp [Occurrence.event?] at hae
      · rename_i aG eG aU' eU'
        simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
        subst hae
        rcases hms with ⟨rfl, rfl, _⟩
        have hwIn : Occurrence.issued (simMapAgent cfg gather aG) (mapEmit (simMapAgent cfg gather) eG) ∈ u.history.take j :=
          List.mem_of_getElem? (by rw [List.getElem?_take_of_lt hlt_n]; exact hwOcc)
        have hres := hall _ hwIn (simMapAgent cfg gather eG.actor, eG.event) rfl bp hbp hbc
        have hactG : (∃ (r1 : Fin 2) (ch1 : Fin (chunkCount cfg.twoChunks)) (k1 : Fin 2), eG.actor = gemmProd cfg r1 ch1 k1) ∨
            (∃ (r1 : Fin 2) (p1 : Fin cfg.P), eG.actor = cta r1 p1) := by
          rcases hunc.1 _ (List.mem_of_getElem? hget) with ⟨r1, ch1, k1, _, ho⟩ | ⟨r1, p1, _, ho⟩
          · exact Or.inl ⟨r1, ch1, k1, ho⟩
          · exact Or.inr ⟨r1, p1, ho⟩
        obtain ⟨r', p', hrp⟩ := hcta_of_mem _ hres.1
        have heq := simMapAgent_inj_active hactG (Or.inr ⟨r', p', rfl⟩) (hrp.trans (simMapAgent_cta cfg gather r' p').symm)
        rw [heq]; exact ⟨by rw [← hrp]; exact hres.1, hres.2⟩
    · dsimp only; rw [hcountEq (i + 1) (by omega) a ham]; exact harrI
    · intro who hwho; dsimp only; rw [hcountEq j (Nat.le_refl j) who hwho]; exact harrJ who hwho
  · -- initiate/delivered: impossible
    cases x2 <;> cases y2 <;> simp [mapOccSim] at hsim2 <;> cases hdel
  · -- SyncEdge + ReadsFrom
    refine Or.inr (Or.inr (Or.inr (Or.inl ?_)))
    cases x1 <;> cases y1 <;> (simp only [mapOccSim] at hsim1; try exact False.elim hsim1)
    · simp [Occurrence.event?] at hev1
    cases x2 <;> cases y2 <;> (simp only [mapOccSim] at hsim2; try exact False.elim hsim2)
    · simp [Occurrence.event?] at hev2
    rename_i a1 e1 a1' e1' a2 e2 a2' e2'
    rcases hsim1 with ⟨rfl, rfl, _, _, _, hrel1, _, _⟩
    rcases hsim2 with ⟨rfl, rfl, _, _, _, _, hacq2, _⟩
    simp only [Occurrence.event?, Option.some.injEq] at hev1 hev2
    subst hev1; subst hev2
    refine ⟨(e1.actor, e1.event), (e2.actor, e2.event), c, m, rfl, rfl, hrel, ?_, ?_⟩
    · refine ⟨hrf.1, fun idx z h1 h2 hz => ?_, hrf.2.2⟩
      have hidxU : idx < u.history.length := by omega
      obtain ⟨wOcc, hwOcc⟩ : ∃ wOcc, u.history[idx]? = some wOcc := ⟨u.history[idx], List.getElem?_eq_getElem hidxU⟩
      have hExtU := hrf.2.1 idx wOcc h1 h2 hwOcc
      have hms := hs.2 idx (by omega) z wOcc hz hwOcc
      cases c with
      | word q =>
        cases z <;> cases wOcc <;> (simp only [mapOccSim] at hms; try exact False.elim hms)
        · rename_i aG RG WG aU' RU' WU'
          rcases hms with ⟨_, hW, _, _, _⟩
          intro k' m' hacc hwr
          cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
          have haccU : (Occurrence.segment aU' RU' WU').access q .store .plain := by
            simp [Occurrence.access, ← hW]; exact hacc
          exact hExtU .store .plain haccU rfl
        · rcases hms with ⟨_, rfl, _⟩
          exact hExtU
      | phase _ _ | rendezvous _ | delivered _ =>
        cases z <;> cases wOcc <;> (simp only [mapOccSim] at hms; try exact False.elim hms)
        · intro _ he; simp [Occurrence.event?] at he
        · rcases hms with ⟨_, rfl, _⟩
          intro ev hev bp hbp hbc
          simp only [Occurrence.event?, Option.some.injEq] at hev; subst hev
          exact hExtU _ rfl bp hbp hbc
    · obtain ⟨c', m1, m2, hr', ha', hpairs⟩ := hsync
      refine ⟨c', m1, m2, hr', ha', ?_⟩
      exact (mode_pairs_map cfg gather p e1.actor e2.actor m1 m2
        (fun s o hm => hrel1 c' s o (by rwa [hm] at hr'))
        (fun s o hm => hacq2 c' s o (by rwa [hm] at ha'))).mp hpairs
  · -- CountingEdge: impossible in `unifiedScaledLaunch` (every bump targets a barrier `.rendezvous`)
    exfalso
    obtain ⟨_, _, _, c, _, _, _, _, _, _, hsrc, hbump, _, _, hnotBar, _, _⟩ := hcnt
    cases x1 <;> cases y1 <;> (simp only [mapOccSim] at hsim1; try exact False.elim hsim1)
    · rw [hy1] at hsrc; simp [Occurrence.event?] at hsrc
    rename_i a1 e1 a1' e1'
    rcases hsim1 with ⟨rfl, rfl, _, _, _, _, _, hbar1⟩
    rw [hy1] at hsrc
    simp only [mapEmit] at hsrc
    injection hsrc with hsrc'
    injection hsrc' with _ hEvEq
    rw [← hEvEq] at hbump
    exact hnotBar (hbar1 _ hbump)
  · -- BarrierCompletionEdge: impossible (no `.delivered`)
    obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
    rw [hy1] at hdel; cases x1 <;> cases y1 <;> simp [mapOccSim] at hsim1 <;> cases hdel
  · -- QuietCompletionEdge: impossible (no `.delivered`)
    obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
    rw [hy1] at hdel; cases x1 <;> cases y1 <;> simp [mapOccSim] at hsim1 <;> cases hdel

private theorem hb_back {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2} {w : CellWrites}
    {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hunc : GemmUncondInv cfg Bool.false w s)
    (hs : HistSim cfg gather s.history u.history)
    {p : Addr} {i j : Nat}
    (hb : HB (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w) u.history p i j) :
    HB (compiledGemmUnifiedLaunch cfg w) s.history p i j := by
  induction hb with
  | single d => exact .single (directHB_back hunc hs d)
  | tail _ d ih => exact .tail ih (directHB_back hunc hs d)

private theorem not_dataRace_of_sim {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState} {w : CellWrites}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hunc : GemmUncondInv cfg Bool.false w s)
    (hsim : SimRel cfg gather expertOf init w s u) :
    ¬ DataRace (compiledGemmUnifiedLaunch cfg w) s.history := by
  intro ⟨i, j, x, y, p, k1, k2, m1, m2, hlt, hx, hy, hacc1, hacc2, hwr, hnotAt, hnotHB⟩
  have hlen := hsim.histSim.1
  have hjG : j < s.history.length := (List.getElem?_eq_some_iff.mp hy).1
  have hiG : i < s.history.length := Nat.lt_trans hlt hjG
  have hiU : i < u.history.length := by omega
  have hjU : j < u.history.length := by omega
  obtain ⟨xU, hxU⟩ : ∃ xU, u.history[i]? = some xU := ⟨u.history[i], List.getElem?_eq_getElem hiU⟩
  obtain ⟨yU, hyU⟩ : ∃ yU, u.history[j]? = some yU := ⟨u.history[j], List.getElem?_eq_getElem hjU⟩
  have hms1 := hsim.histSim.2 i hiG x xU hx hxU
  have hms2 := hsim.histSim.2 j hjG y yU hy hyU
  -- First show `¬ IsGemmInputAddr p`, since one of `x, y` writes `p` and no occurrence writes inputs
  have hnotIn : ¬ IsGemmInputAddr p := by
    rcases hwr with hw1 | hw2
    · cases x <;> cases xU <;> simp only [mapOccSim] at hms1
      · cases k1 <;> cases m1 <;> simp [Occurrence.access, AccessKind.writes] at hacc1 hw1
        exact hms1.2.2.2.2 p hacc1
      · exact hms1.2.2.2.1 k1 p m1 hacc1
    · cases y <;> cases yU <;> simp only [mapOccSim] at hms2
      · cases k2 <;> cases m2 <;> simp [Occurrence.access, AccessKind.writes] at hacc2 hw2
        exact hms2.2.2.2.2 p hacc2
      · exact hms2.2.2.2.1 k2 p m2 hacc2
  -- Transfer accesses to `xU` and `yU`
  have hacc1U : xU.access p k1 m1 := by
    cases x <;> cases xU <;> simp only [mapOccSim] at hms1
    · rcases hms1 with ⟨_, hW, _, hRdiff, _⟩
      cases k1 <;> cases m1 <;> simp [Occurrence.access] at hacc1 ⊢
      · by_contra hnot; exact hnotIn (hRdiff p hacc1 hnot)
      · rwa [← hW]
    · rcases hms1 with ⟨_, rfl, _⟩; exact hacc1
  have hacc2U : yU.access p k2 m2 := by
    cases y <;> cases yU <;> simp only [mapOccSim] at hms2
    · rcases hms2 with ⟨_, hW, _, hRdiff, _⟩
      cases k2 <;> cases m2 <;> simp [Occurrence.access] at hacc2 ⊢
      · by_contra hnot; exact hnotIn (hRdiff p hacc2 hnot)
      · rwa [← hW]
    · rcases hms2 with ⟨_, rfl, _⟩; exact hacc2
  -- Transfer `¬ Mode.AtomicFor`
  have hnoCta1 : ∀ sc o, m1 = .atomic sc o → sc ≠ .cta := by
    intro sc o hm
    cases x <;> cases xU <;> simp only [mapOccSim] at hms1
    · subst hm; cases k1 <;> simp [Occurrence.access] at hacc1
    · exact hms1.2.2.2.2.1 k1 p sc o (by rwa [← hm])
  have hnoCta2 : ∀ sc o, m2 = .atomic sc o → sc ≠ .cta := by
    intro sc o hm
    cases y <;> cases yU <;> simp only [mapOccSim] at hms2
    · subst hm; cases k2 <;> simp [Occurrence.access] at hacc2
    · exact hms2.2.2.2.2.1 k2 p sc o (by rwa [← hm])
  have hown1 : xU.owner = simMapAgent cfg gather x.owner := by
    cases x <;> cases xU <;> simp only [mapOccSim] at hms1
    · exact hms1.1
    · rcases hms1 with ⟨_, rfl, _⟩; rfl
  have hown2 : yU.owner = simMapAgent cfg gather y.owner := by
    cases y <;> cases yU <;> simp only [mapOccSim] at hms2
    · exact hms2.1
    · rcases hms2 with ⟨_, rfl, _⟩; rfl
  have hnotAtU : ¬ Mode.AtomicFor xU.owner yU.owner m1 m2 := by
    rw [hown1, hown2, mode_atomicFor_map cfg gather x.owner y.owner m1 m2 hnoCta1 hnoCta2]
    exact hnotAt
  have hnotHBU : ¬ HB (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w) u.history p i j :=
    fun hbU => hnotHB (hb_back hunc hsim.histSim hbU)
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  exact unifiedScaled_drf cfg.P cfg.hP cfg.twoChunks Bool.false w (simInitU_validInit cfg gather expertOf hv)
    scU u hrunU ⟨i, j, xU, yU, p, k1, k2, m1, m2, hlt, hxU, hyU, hacc1U, hacc2U, hwr, hnotAtU, hnotHBU⟩

/-! ### Section 4: Positive Distributed Judgment Suite (Sitting Beside the Signed D5 Rows) -/

/-- **Race-freedom (`DRF`)** for the compiled GEMM producer + `P`-CTA consumer launch, starting
from `gemm_done_flag_ptr = 0` and empty producer registers (ZERO `CountingEdge`s; holds even when
`¬ (cfg.BK ∣ cfg.K)`). -/
theorem compiledGemm_drf (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    DRF (compiledGemmUnifiedLaunch cfg w) init := by
  intro sched final run
  obtain ⟨u, hsim⟩ := sim_run_fwd cfg gather expertOf w hv run
  exact not_dataRace_of_sim hv (gemmUncondInv_of_run cfg Bool.false w run) hsim

/-- **No-fault safety** (`¬ Fault`) for every reachable configuration of `compiledGemmUnifiedLaunch`. -/
theorem compiledGemm_no_fault (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    ∀ sched final, Run (compiledGemmUnifiedLaunch cfg w) ((compiledGemmUnifiedLaunch cfg w).initial init) sched final →
      ¬ Fault (compiledGemmUnifiedLaunch cfg w) final := by
  intro sched final run hfault
  obtain ⟨u, hsim⟩ := sim_run_fwd cfg gather expertOf w hv run
  have hunc := gemmUncondInv_of_run cfg Bool.false w run
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  have hnfU := unifiedScaled_no_fault cfg.P cfg.hP cfg.twoChunks Bool.false w
    (simInitU_validInit cfg gather expertOf hv) scU u hrunU
  rcases hfault with ⟨a, cur, hpc, hnoStep, hbad⟩ | ⟨o, ho, _⟩
  · apply hnfU
    refine Or.inl ?_
    rcases hsim.pcDom a (by simp [hpc]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · refine ⟨prod cfg.P r ch (gather r k), mapDistCur (simMapAgent cfg gather) cur,
        by rw [hsim.pcProd r ch k, hpc]; rfl, ?_, ?_⟩
      · rintro ⟨u', hstU⟩
        obtain ⟨s', chG, hstG, hch, _⟩ := sim_step_back cfg gather expertOf w hv hsim hunc hstU
        rw [hch r ch k rfl] at hstG
        exact hnoStep ⟨s', hstG⟩
      · cases cur with
        | ready _ => trivial
        | waiting h t fn =>
          intro ⟨hownU, hblkU⟩
          apply hbad
          have hcur := hunc.2.2.1 r ch k; rw [hpc] at hcur
          rcases hcur with ⟨rfl, hact, hwhich, _⟩
          have hiu := (uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.false w
            (simInitU_validInit cfg gather expertOf hv) hrunU).choose_spec.pendingNil
          obtain ⟨pre, x, post, mid, vs, hes, hfgU, _, _, hreason⟩ := hblkU
          cases pre with
          | cons _ _ => simp at hes
          | nil =>
            simp only [List.map_nil, List.nil_append, List.cons.injEq] at hes
            obtain ⟨rfl, rfl⟩ := hes
            cases hfgU
            rcases hreason with hpf | ⟨c, cmp, n, m, actual, _, hev, _, _⟩
            · exact False.elim (no_pendingFence_of_nil hiu hpf)
            · rcases hwhich with rfl | rfl <;>
                simp [mapEmit, gProdCounterMode, gProdCounter, gProdBarrier, SiteEvent.emission] at hev
    · refine ⟨cta r p, mapDistCur (simMapAgent cfg gather) cur,
        by rw [hsim.pcCons r p, hpc]; rfl, ?_, ?_⟩
      · rintro ⟨u', hstU⟩
        obtain ⟨s', chG, hstG, _, hch⟩ := sim_step_back cfg gather expertOf w hv hsim hunc hstU
        rw [hch r p rfl] at hstG
        exact hnoStep ⟨s', hstG⟩
      · cases cur with
        | ready _ => trivial
        | waiting h t fn =>
          intro ⟨hownU, hblkU⟩
          apply hbad
          have hcur := hunc.2.2.2.1 r p; rw [hpc] at hcur
          rcases hcur with ⟨rfl, hact, cpc, g, hactPC, hfg, rfl, _, _⟩
          have hmapE : mapEmit (simMapAgent cfg gather) (g.head.emission (cta r p)) =
              g.head.emission (cta r p) := by
            cases he : g.head.emission (cta r p)
            simp only [he] at hact; simp [mapEmit, hact, simMapAgent_cta]
          refine ⟨fun x hx => by rw [List.mem_singleton] at hx; subst hx; rw [hact]; rfl, ?_⟩
          simp only [List.map_nil, hmapE] at hblkU
          obtain ⟨pre, x, post, mid, vs, hes, hfgU, haccB, _, hreason⟩ := hblkU
          cases pre with
          | cons _ _ => simp at hes
          | nil =>
            simp only [List.nil_append, List.cons.injEq] at hes
            obtain ⟨rfl, rfl⟩ := hes
            cases hfgU
            have hcnt := histSim_count_eq (w := w) hsim.cellEq hsim.histSim
            have hnoIF := (histSim_no_inFlight hsim.histSim).1
            refine ⟨[], g.head.emission (cta r p), [], final.toMachine, [], rfl, FireGroup.nil _,
              haccB, fun _ q _ _ => hnoIF q, ?_⟩
            rcases hreason with hpf | ⟨c, cmp, n, m, actual, hdata, hev, hread, hnot⟩
            · have hiu := (uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.false w
                (simInitU_validInit cfg gather expertOf hv) hrunU).choose_spec.pendingNil
              exact False.elim (no_pendingFence_of_nil hiu hpf)
            · exact Or.inr ⟨c, cmp, n, m, actual, hdata, hev, by rw [hcnt c]; exact hread, hnot⟩
  · rw [hsim.pendingNil] at ho; cases ho

/-- Full `Safe` judgment (`SoundLaunch ∧ DRF ∧ ¬ Fault`) for `compiledGemmUnifiedLaunch`. -/
theorem compiledGemm_safe (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    Safe (compiledGemmUnifiedLaunch cfg w) init :=
  ⟨compiledGemm_sound cfg w, compiledGemm_drf cfg gather expertOf w hv,
   compiledGemm_no_fault cfg gather expertOf w hv⟩

private theorem complete_of_sim {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState} {w : CellWrites}
    {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hsim : SimRel cfg gather expertOf init w s u) (hcU : Complete u) : Complete s := by
  refine ⟨fun a => ?_, fun o ho => by rw [hsim.pendingNil] at ho; cases ho⟩
  cases hpc : s.pc a with
  | none => rfl
  | some _ =>
    rcases hsim.pcDom a (by simp [hpc]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · have h1 := hsim.pcProd r ch k
      rw [hcU.1 (prod cfg.P r ch (gather r k)), hpc] at h1; cases h1
    · have h1 := hsim.pcCons r p
      rw [hcU.1 (cta r p), hpc] at h1; cases h1

private theorem complete_to_sim {cfg : GemmConfig} {gather : Fin 2 → Fin 2 ≃ Fin 2}
    {expertOf : Fin 2 → Fin 2 → Nat} {init : DistState} {w : CellWrites}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    {s : Config (CompiledGemmPC cfg.twoChunks)} {u : Config (UnifiedScaledPC cfg.twoChunks)}
    (hsim : SimRel cfg gather expertOf init w s u) (hcS : Complete s) : Complete u := by
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨gU, hiU⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.false w
    (simInitU_validInit cfg gather expertOf hv) hrunU
  refine ⟨fun a => ?_, fun o ho => by rw [hiU.pendingNil] at ho; cases ho⟩
  cases hpc : u.pc a with
  | none => rfl
  | some _ =>
    rcases hiU.pcDom a (by simp [hpc]) with ⟨r, ch, sRow, rfl⟩ | ⟨r, p, rfl⟩
    · let k := (gather r).symm sRow
      have h1 := hsim.pcProd r ch k
      rw [(gather r).apply_symm_apply sRow, hcS.1 (gemmProd cfg r ch k)] at h1
      rw [h1] at hpc; cases hpc
    · have h1 := hsim.pcCons r p
      rw [hcS.1 (cta r p)] at h1; rw [h1] at hpc; cases hpc

/-- **Deadlock-freedom / progress from every reachable prefix (`CanCompleteFromEveryPrefix`)**
for `compiledGemmUnifiedLaunch` starting from `gemm_done_flag_ptr = 0` and empty producer registers. -/
theorem compiledGemm_can_complete_from_every_prefix (cfg : GemmConfig)
    (gather : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites)
    {init : DistState} (hv : CompiledGemmValidInit cfg gather expertOf init) :
    CanCompleteFromEveryPrefix (compiledGemmUnifiedLaunch cfg w) init := by
  intro sched s run
  obtain ⟨u, hsim⟩ := sim_run_fwd cfg gather expertOf w hv run
  have hunc := gemmUncondInv_of_run cfg Bool.false w run
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨restU, finU, hrunRestU, hcompU⟩ :=
    unifiedScaled_can_complete_from_every_prefix cfg.P cfg.hP cfg.twoChunks Bool.false w
      (simInitU_validInit cfg gather expertOf hv) scU u hrunU
  have liftRun : ∀ {u0 finU : Config (UnifiedScaledPC cfg.twoChunks)} {rest : Schedule},
      Run (unifiedScaledLaunch cfg.P cfg.hP cfg.twoChunks Bool.false w) u0 rest finU →
      Complete finU →
      ∀ (s0 : Config (CompiledGemmPC cfg.twoChunks)),
        SimRel cfg gather expertOf init w s0 u0 →
        GemmUncondInv cfg Bool.false w s0 →
        ∃ restG finG, Run (compiledGemmUnifiedLaunch cfg w) s0 restG finG ∧ Complete finG := by
    intro u0 finU rest rU
    induction rU with
    | nil =>
      intro hc s0 hsim0 _
      exact ⟨[], s0, Run.nil _, complete_of_sim hsim0 hc⟩
    | @cons u0 u1 finU' chU rest' hstU _ ih =>
      intro hc s0 hsim0 hunc0
      obtain ⟨s1, chG, hstG, hchP, hchC⟩ := sim_step_back cfg gather expertOf w hv hsim0 hunc0 hstU
      obtain ⟨u1', chU', hstU', hsim1, hfP, hfC⟩ := sim_step_fwd cfg gather expertOf w hv hsim0 hunc0 hstG
      have hdet : u1' = u1 := by
        obtain ⟨scU0, hrunU0⟩ := hsim0.schedU
        obtain ⟨_, hiU0⟩ := uniScaledInv_of_run cfg.hP cfg.twoChunks Bool.false w
          (simInitU_validInit cfg gather expertOf hv) hrunU0
        have hchEq : ∃ a, chU = .agent a ∧ chU' = .agent a := by
          cases hstU with
          | @deliver _ _ _ _ _ hout => simp [hiU0.pendingNil] at hout
          | @segment aU _ _ _ atPCU _ _ _ _ =>
            rcases hiU0.pcDom aU (by simp [atPCU]) with ⟨r, ch, sRow, rfl⟩ | ⟨r, p, rfl⟩
            · let k := (gather r).symm sRow
              have h1 : chG = .agent (gemmProd cfg r ch k) :=
                hchP r ch k (by rw [(gather r).apply_symm_apply sRow])
              have h2 : chU' = .agent (prod cfg.P r ch sRow) := by
                have := hfP r ch k h1; rwa [(gather r).apply_symm_apply sRow] at this
              exact ⟨prod cfg.P r ch sRow, rfl, h2⟩
            · exact ⟨cta r p, rfl, hfC r p (hchC r p rfl)⟩
          | @fire aU _ _ _ _ _ atPCU _ _ =>
            rcases hiU0.pcDom aU (by simp [atPCU]) with ⟨r, ch, sRow, rfl⟩ | ⟨r, p, rfl⟩
            · let k := (gather r).symm sRow
              have h1 : chG = .agent (gemmProd cfg r ch k) :=
                hchP r ch k (by rw [(gather r).apply_symm_apply sRow])
              have h2 : chU' = .agent (prod cfg.P r ch sRow) := by
                have := hfP r ch k h1; rwa [(gather r).apply_symm_apply sRow] at this
              exact ⟨prod cfg.P r ch sRow, rfl, h2⟩
            · exact ⟨cta r p, rfl, hfC r p (hchC r p rfl)⟩
        obtain ⟨a, rfl, rfl⟩ := hchEq
        exact step_agent_det hstU' hstU
      subst hdet
      obtain ⟨restG, finG, hrunG, hcompG⟩ := ih hc s1 hsim1 (gemmUncondInv_step cfg Bool.false w hunc0 hstG)
      exact ⟨chG :: restG, finG, Run.cons hstG hrunG, hcompG⟩
  exact liftRun hrunRestU hcompU s hsim hunc

/-- **Existential race-free completion (`Completes`)** for `compiledGemmUnifiedLaunch`. -/
theorem compiledGemm_completes (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    Completes (compiledGemmUnifiedLaunch cfg w) init := by
  obtain ⟨rest, final, hrun, hcomp⟩ :=
    compiledGemm_can_complete_from_every_prefix cfg gather expertOf w hv [] _ (Run.nil _)
  exact ⟨rest, final, hrun, hcomp, compiledGemm_drf cfg gather expertOf w hv rest final hrun⟩

/-- Unconditional lane-level `ImplementsAll`: every completed execution computes the exact
lane-by-lane output `gemmLaneInputs` (used to derive both `compiledGemm_implements_all` under
`BK ∣ K` and the K-tail corruption negative control under `¬ (BK ∣ K)`). -/
theorem compiledGemm_lane_implements_all (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) :
    ImplementsAll (compiledGemmUnifiedLaunch cfg w) init
      (fun f => unifiedScaledPost cfg.P cfg.twoChunks (gemmLaneInputs cfg gather expertOf init) init f.mem) := by
  refine ⟨compiledGemm_safe cfg gather expertOf w hv, fun sched final run hcomp => ?_⟩
  obtain ⟨u, hsim⟩ := sim_run_fwd cfg gather expertOf w hv run
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  have hcompU := complete_to_sim hv hsim hcomp
  have hpostU := (unifiedScaled_implements_all cfg.P cfg.hP cfg.twoChunks Bool.false w
    (simInitU_validInit cfg gather expertOf hv)).2 scU u hrunU hcompU
  simpa only [unifiedScaledPost, hsim.cellEq, simInitU] using hpostU

/-- **Universal functional correctness (`ImplementsAll`)** for the compiled D5 GEMM producer
composed with the repaired `P`-CTA consumer (`#1517` Part 3):
when `cfg.BK ∣ cfg.K`, every completed execution from `CompiledGemmValidInit` (starting from
`gemm_done_flag_ptr = 0` and empty producer registers) computes the exact grouped-GEMM `A * B`
(optionally scaled by `A_scale_ptr`), reduces across experts and ranks to match `Reference.output`,
resets `gemm_counter = 0`, publishes `gemm_done_flag_ptr = 1`, and preserves all exterior and
read-only input cells. -/
theorem compiledGemm_implements_all (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init) (hdvd : cfg.BK ∣ cfg.K) :
    ImplementsAll (compiledGemmUnifiedLaunch cfg w) init
      (fun f => compiledGemmPost cfg gather expertOf init f.mem) := by
  unfold compiledGemmPost
  rw [← gemmLaneInputs_eq_expected cfg gather expertOf init hdvd]
  exact compiledGemm_lane_implements_all cfg gather expertOf w hv

/-! ### Section 5: Three Load-Bearing Negative Controls -/

/-! #### Negative Control 1: K-tail non-divisibility (`¬ BK ∣ K`) corrupts `symm_output_buffer` -/

/-- **Load-bearing negative control 1**: `moe_gather_ar_grouped_gemm_kernel` (`moe_reduce_ar.py:382-383`)
uses masked `tl.load(a_ptrs, mask=...)` and `tl.load(b_ptrs, mask=...)` **without `other=0.0`**.
When `¬ (cfg.BK ∣ cfg.K)` and `cfg.hasScale = false` and the producer `undef` oracle returns `1`,
the exact same `compiledGemmUnifiedLaunch cfg w` completes race-freely with `symm_output_buffer`
strictly corrupted by `+ 4 * (cfg.BK - cfg.K % cfg.BK)` relative to `Reference.output`, refuting
`ImplementsAll ... compiledGemmPost`. -/
theorem compiledGemm_kTail_corrupts_output (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit cfg gather expertOf init)
    (hndvd : ¬ cfg.BK ∣ cfg.K) (hnoscale : cfg.hasScale = Bool.false)
    (hundef : ∀ r ch k reg off, (init.context (gemmProd cfg r ch k)).undef reg off = 1) :
    ¬ ImplementsAll (compiledGemmUnifiedLaunch cfg w) init
        (fun f => compiledGemmPost cfg gather expertOf init f.mem) := by
  intro himp
  obtain ⟨sched, final, hrun, hcomp, _⟩ := compiledGemm_completes cfg gather expertOf w hv
  have hpostExp := himp.2 sched final hrun hcomp
  have hpostLane := (compiledGemm_lane_implements_all cfg gather expertOf w hv).2 sched final hrun hcomp
  let c0 : Fin (totalCols cfg.P cfg.twoChunks) := ⟨0, Nat.mul_pos (by cases cfg.twoChunks <;> decide) cfg.hP⟩
  have hE := hpostExp.1 0 c0
  have hL := hpostLane.1 0 c0
  rw [hL] at hE
  have hval : expectedOutput (gemmLaneInputs cfg gather expertOf init) 0 c0 =
      expectedOutput (gemmExpectedInputs cfg gather expertOf init) 0 c0 := by
    have h1 := (Sigma.mk.inj_iff.mp hE).2
    rw [heq_eq_eq] at h1
    exact Option.some.inj h1
  -- Show `gemmLaneInputs` is strictly greater than `gemmExpectedInputs` at every `(r, s, c0)`
  have hgt : ∀ (r s : Fin 2),
      gemmExpectedInputs cfg gather expertOf init r s c0 <
        gemmLaneInputs cfg gather expertOf init r s c0 := by
    intro r s
    unfold gemmExpectedInputs gemmLaneInputs
    simp only [hnoscale, Bool.false_eq_true, ↓reduceIte, scaledLaneGemmVal]
    let ch0 : Fin (chunkCount cfg.twoChunks) :=
      ⟨c0.val / cfg.P, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact c0.isLt)⟩
    let k := (gather r).symm s
    have hlt_len : cfg.K < cdiv cfg.K cfg.BK * cfg.BK := by
      have hle : cfg.K ≤ cdiv cfg.K cfg.BK * cfg.BK := by
        unfold cdiv
        have h1 : cfg.K + cfg.BK - 1 < (cfg.K + cfg.BK - 1) / cfg.BK * cfg.BK + cfg.BK :=
          Nat.lt_div_mul_add cfg.hBK
        omega
      have hne : cdiv cfg.K cfg.BK * cfg.BK ≠ cfg.K := fun h => hndvd ⟨cdiv cfg.K cfg.BK, by rw [Nat.mul_comm]; exact h.symm⟩
      omega
    obtain ⟨d, hd⟩ : ∃ d, cdiv cfg.K cfg.BK * cfg.BK = cfg.K + (d + 1) := ⟨cdiv cfg.K cfg.BK * cfg.BK - cfg.K - 1, by omega⟩
    have hcor : laneGemmSum (init.view (gemmProd cfg r ch0 k)) cfg s.val (expertOf r k) c0.val =
        exactGemmSum (init.view (gemmProd cfg r ch0 k)) cfg s.val (expertOf r k) c0.val + ((d + 1 : Nat) : ℝ) := by
      unfold laneGemmSum exactGemmSum
      rw [hd, Finset.sum_range_add]
      congr 1
      · refine Finset.sum_congr rfl fun kIdx hk => ?_
        have hltK : kIdx < cfg.K := Finset.mem_range.mp hk
        simp [laneA, laneB, hltK]
      · have h1 : ∀ x ∈ Finset.range (d + 1),
            laneA (init.view (gemmProd cfg r ch0 k)) cfg s.val (cfg.K + x) *
            laneB (init.view (gemmProd cfg r ch0 k)) cfg (expertOf r k) c0.val (cfg.K + x) = (1 : ℝ) := by
          intro x _
          have hge : ¬ cfg.K + x < cfg.K := by omega
          have huA : (init.view (gemmProd cfg r ch0 k)).undef "A_ptr" (s.val * cfg.sam + (cfg.K + x) * cfg.sak) = 1 :=
            hundef r ch0 k "A_ptr" _
          have huB : (init.view (gemmProd cfg r ch0 k)).undef "B_ptr" (expertOf r k * cfg.sbe + (cfg.K + x) * cfg.sbk + c0.val * cfg.sbn) = 1 :=
            hundef r ch0 k "B_ptr" _
          simp [laneA, laneB, hge, huA, huB]
        rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
    have heqExact : exactGemmSum (init.view (gemmProd cfg r ch0 k)) cfg s.val (expertOf r k) c0.val =
        ∑ kIdx ∈ Finset.range cfg.K, initAVal init cfg r s.val kIdx * initBVal init cfg r (expertOf r k) kIdx c0.val := by
      unfold exactGemmSum initAVal initBVal
      refine Finset.sum_congr rfl fun kIdx _ => ?_
      simp only [bf16MemVal, BlockState.readMemValue, BlockState.readMemAs,
        gemmProd_view_mem_A, gemmProd_view_mem_B]
    have hpos : (0 : ℝ) < ((d + 1 : Nat) : ℝ) := Nat.cast_pos.mpr (by omega)
    linarith [hcor, heqExact, hpos]
  have hsumGt : expectedOutput (gemmExpectedInputs cfg gather expertOf init) 0 c0 <
      expectedOutput (gemmLaneInputs cfg gather expertOf init) 0 c0 := by
    rw [expectedOutput_eq, expectedOutput_eq]
    linarith [hgt 0 0, hgt 0 1, hgt 1 0, hgt 1 1]
  linarith

/-! #### Negative Control 2: Dropping producer `gemm_done_flag_ptr` notify blocks completion -/

open Classical in
/-- Mutated compiled producer program that drops the `gemm_done_flag_ptr[ch]` release at Cut 1b
(`.afterLast` returns `.finish` instead of emitting `gProdBarrier`). -/
def gemmProdDroppedNotifyProgram (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) : AgentProgram GemmProdPC where
  segment := (gemmProdProgram cfg r ch k).segment
  next pc σ :=
    match pc with
    | .afterLast => .finish
    | _ => (gemmProdProgram cfg r ch k).next pc σ

/-- Mutated unified launch where producers drop the `gemm_done_flag_ptr` release. -/
def compiledGemmDroppedNotifyLaunch (cfg : GemmConfig) (w : CellWrites) :
    Launch (CompiledGemmPC cfg.twoChunks) :=
  { compiledGemmUnifiedLaunch cfg w with
    program := fun a =>
      match a with
      | .thread ⟨r, [pid]⟩ 0 0 =>
        if hr : r < 2 then
          match decodeGemmProdPid cfg.twoChunks pid with
          | some (ch, k) => liftGemmProd (gemmProdDroppedNotifyProgram cfg ⟨r, hr⟩ ch k) (gemmProd cfg ⟨r, hr⟩ ch k)
          | none => (compiledGemmUnifiedLaunch cfg w).program a
        else (compiledGemmUnifiedLaunch cfg w).program a
      | _ => (compiledGemmUnifiedLaunch cfg w).program a }

/-- **Load-bearing negative control 2**: dropping the compiled producer's `gemm_done_flag_ptr`
release breaks both `Completes` and `CanCompleteFromEveryPrefix` (consumers remain blocked at
`gemm_done_flag_ptr = 0`). -/
theorem compiledGemm_dropped_notify_not_completes (cfg : GemmConfig)
    (gather : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites)
    {init : DistState} (hv : CompiledGemmValidInit cfg gather expertOf init) :
    ¬ Completes (compiledGemmDroppedNotifyLaunch cfg w) init ∧
    ¬ CanCompleteFromEveryPrefix (compiledGemmDroppedNotifyLaunch cfg w) init := by
  let l := compiledGemmDroppedNotifyLaunch cfg w
  let ch0 : Fin (chunkCount cfg.twoChunks) := ⟨0, by cases cfg.twoChunks <;> decide⟩
  let p0 : Fin cfg.P := ⟨0, cfg.hP⟩
  -- Invariant: every `gemmDoneCell r ch` stays `.of .nat 0` and every consumer CTA stays at `.start`
  -- or waiting on `gWaitGemmS r 0`.
  let Inv (s : Config (CompiledGemmPC cfg.twoChunks)) : Prop :=
    s.pending = [] ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)),
      s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0) ∧
    (∀ a, (s.pc a).isSome →
      (∃ (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2), a = gemmProd cfg r ch k) ∨
      (∃ (r : Fin 2) (p : Fin cfg.P), a = cta r p)) ∧
    (∀ r ch k, match s.pc (gemmProd cfg r ch k) with
      | some (.waiting h t fn) =>
        t = [] ∧ h.event = ((gProdCounter r ch.val).head.emission (gemmProd cfg r ch k)).event ∧
        (∀ vs, ∃ ppc, fn vs = .inl ppc)
      | some (.ready (.inr _)) => False
      | _ => True) ∧
    (∀ (r : Fin 2) (p : Fin cfg.P),
      s.pc (cta r p) = some (.ready (.inr .start)) ∨
      ∃ fn, s.pc (cta r p) = some (.waiting ((gWaitGemmS r 0).head.emission (cta r p)) [] fn))
  have hinit : Inv (l.initial init) := by
    refine ⟨rfl, hv.2.2.2.2.1, ?_, ?_, fun r p =>
      Or.inl (by simp [l, compiledGemmDroppedNotifyLaunch, Launch.initial, compiledGemmLaunchMode_start_cta])⟩
    · intro a ha
      have hs : (l.start a).isSome := by
        simp only [Launch.initial] at ha
        cases h : l.start a <;> simp [h] at ha ⊢
      exact (compiledGemmLaunchMode_start_iff cfg Bool.false w a).mp hs
    · intro r ch k
      simp [l, compiledGemmDroppedNotifyLaunch, Launch.initial, compiledGemmLaunchMode_start_prod]
  have hstep : ∀ {s s' chC}, Inv s → step l s chC s' → Inv s' := by
    intro s s' chC ⟨hp, hgd, hdom, hpr, hcta⟩ st
    cases st with
    | @deliver _ _ _ _ _ ho => simp [hp] at ho
    | @segment a pc seg mem atPC hcode _ _ success =>
      subst hcode
      rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · have hpk := hpr r ch k; rw [atPC] at hpk
        cases pc with
        | inr _ => exact False.elim hpk
        | inl ppc =>
          have hprog : l.program (gemmProd cfg r ch k) =
              liftGemmProd (gemmProdDroppedNotifyProgram cfg r ch k) (gemmProd cfg r ch k) := by
            unfold l compiledGemmDroppedNotifyLaunch gemmProd; dsimp only
            rw [dif_pos r.isLt, decodeGemmProdPid_spec]
          rw [hprog] at success
          have hnotW : ∀ (r0 : Fin 2) (ch0 : Fin (chunkCount cfg.twoChunks)),
              gemmDoneCell r0.val ch0.val ∉ ((gemmProdProgram cfg r ch k).segment ppc).writes s.mem := by
            intro r0 ch0 hw
            cases ppc with
            | counter =>
              by_cases hg : GemmCut0Ready cfg ch k (s.mem.view (gemmProd cfg r ch k))
              · have hsegEq := gemmProd_seg_counter_eq cfg Bool.false r ch k s.mem hg
                simp only [gemmProdProgramMode, hg, ↓reduceIte, hsegEq.2.2.1] at hw
                obtain ⟨hpid, hM, ⟨g, hgath⟩, ⟨e, hexp⟩⟩ := hg
                obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hfw⟩ :=
                  gemmCut0_step_and_foot cfg ch k (s.mem.view (gemmProd cfg r ch k)) hpid hM g hgath e hexp
                simp only [Segment.ofStmts, hfw, Set.mem_setOf_eq] at hw
                rcases hw with ⟨_, ⟨j, rfl⟩, heq⟩
                rw [gemmProd_viewAddr_plain cfg r ch k "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))] at heq
                simp [gemmDoneCell] at heq
              · simp [gemmProdProgramMode, hg] at hw
            | afterFirst =>
              by_cases hg : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k))
              · have hsegEq := gemmProd_seg_afterFirst_eq cfg r ch k s.mem hg
                simp [gemmProdProgramMode, gemmCursorOfMode, hg, hsegEq.2.2.1, Segment.ofStmts, gemmCut1First_foot] at hw
              · simp [gemmProdProgramMode, hg] at hw
            | afterLast =>
              by_cases hg : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k))
              · have hsegEq := gemmProd_seg_afterLast_eq cfg r ch k s.mem hg
                simp [gemmProdProgramMode, gemmCursorOfMode, hg, hsegEq.2.2.1, Segment.ofStmts, gemmCut1Last_foot] at hw
              · simp [gemmProdProgramMode, hg] at hw
            | reset =>
              by_cases hg : GemmProdGuard ch.val (s.mem.view (gemmProd cfg r ch k))
              · have hsegEq := gemmProd_seg_reset_eq cfg r ch k s.mem hg
                have hrf := gemmReset_foot cfg ch.val (s.mem.view (gemmProd cfg r ch k)) hg
                simp only [gemmProdProgramMode, gemmCursorOfMode, hg, ↓reduceIte, hsegEq.2.2.1,
                  Segment.ofStmts, hrf, Set.mem_singleton_iff] at hw
                rcases hw with ⟨_, rfl, heq⟩
                rw [gemmProd_viewAddr_plain cfg r ch k "gemm_counter" ch.val (Or.inr (Or.inr rfl))] at heq
                simp [gemmDoneCell] at heq
              · simp [gemmProdProgramMode, hg] at hw
          have hfs := gemmProdProgramMode_footprintSound cfg Bool.false r ch k ppc
          have hgd' : ∀ (r0 : Fin 2) (ch0 : Fin (chunkCount cfg.twoChunks)), mem.cell (gemmDoneCell r0.val ch0.val) = .of .nat 0 := fun r0 ch0 =>
            (hfs.frame s.mem mem success (gemmDoneCell r0.val ch0.val) (hnotW r0 ch0)).trans (hgd r0 ch0)
          refine ⟨hp, hgd', ?_, ?_, ?_⟩
          · intro b hb
            by_cases hba : b = gemmProd cfg r ch k
            · exact Or.inl ⟨r, ch, k, hba⟩
            · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
          · intro r' ch' k'
            by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
            · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq
              simp only [Function.update_self, hprog, liftGemmProd, gemmProdDroppedNotifyProgram]
              cases ppc with
              | counter =>
                by_cases hg : GemmCut0Ready cfg ch' k' (s.mem.view (gemmProd cfg r' ch' k'))
                · rw [gemmProdProgramMode_next_of_guard cfg Bool.false r' ch' k' .counter s.mem hg]
                  exact ⟨rfl, rfl, fun vs => ⟨_, rfl⟩⟩
                · simp [gemmProdProgramMode, GemmPcGuard, hg, Next.cursor]
              | afterFirst =>
                by_cases hg : GemmProdGuard ch'.val (s.mem.view (gemmProd cfg r' ch' k'))
                · rw [gemmProdProgramMode_next_of_guard cfg Bool.false r' ch' k' .afterFirst s.mem hg]; trivial
                · simp [gemmProdProgramMode, GemmPcGuard, hg, Next.cursor]
              | afterLast => trivial
              | reset =>
                by_cases hg : GemmProdGuard ch'.val (s.mem.view (gemmProd cfg r' ch' k'))
                · rw [gemmProdProgramMode_next_of_guard cfg Bool.false r' ch' k' .reset s.mem hg]; trivial
                · simp [gemmProdProgramMode, GemmPcGuard, hg, Next.cursor]
            · simp only [Function.update_of_ne heq]; exact hpr r' ch' k'
          · intro r' p'
            simp only [Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]; exact hcta r' p'
      · have hprog : l.program (cta r p) =
            liftGemmCons ((scaledLaunch cfg.P cfg.hP cfg.twoChunks w).program (cta r p)) (cta r p) := by
          unfold l compiledGemmDroppedNotifyLaunch
          exact compiledGemmLaunchMode_program_cta cfg Bool.false w r p
        rw [hprog] at success
        rcases hcta r p with hst | ⟨_, hwt⟩
        · rw [atPC] at hst; cases hst
          obtain ⟨hactC, hgC, _, _, _⟩ := scaled_segment_preserves_guard (hP := cfg.hP) (w := w) success
          obtain ⟨_, _, _, hwrites0, _⟩ := scaled_cut_segment_pure (hP := cfg.hP) (w := w) hactC hgC
            (fun ch => And.intro (fun h => by cases h) (fun h => by cases h))
          have hfs := (scaled_sound cfg.P cfg.hP cfg.twoChunks w).footprints (cta r p) .start
          have hgd' : ∀ (r0 : Fin 2) (ch0 : Fin (chunkCount cfg.twoChunks)), mem.cell (gemmDoneCell r0.val ch0.val) = .of .nat 0 := fun r0 ch0 =>
            (hfs.frame s.mem mem success (gemmDoneCell r0.val ch0.val) (by rw [hwrites0]; exact Set.notMem_empty _)).trans (hgd r0 ch0)
          refine ⟨hp, hgd', ?_, ?_, ?_⟩
          · intro b hb
            by_cases hba : b = cta r p
            · exact Or.inr ⟨r, p, hba⟩
            · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
          · intro r' ch' k'
            simp only [Function.update_of_ne (gemmProd_ne_cta r' ch' k' r p)]; exact hpr r' ch' k'
          · intro r' p'
            by_cases heq : cta r' p' = cta r p
            · obtain ⟨rfl, rfl⟩ := cta_inj heq
              simp only [Function.update_self, hprog, liftGemmCons,
                scaled_prog_next_of_guard (hP := cfg.hP) (w := w) hactC hgC, fixedGroup, Next.cursor]
              exact Or.inr ⟨_, rfl⟩
            · simp only [Function.update_of_ne heq]; exact hcta r' p'
        · rw [atPC] at hwt; cases hwt
    | @fire a h t fn final vs atPC owned events =>
      rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · have hpk := hpr r ch k; rw [atPC] at hpk
        rcases hpk with ⟨rfl, hev, hfn⟩
        obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton' events
        have hpend' : pend' = [] := by
          cases hf <;> try exact hp
          · simp [gProdCounter, SiteEvent.emission] at hev
        have hgd' : ∀ (r0 : Fin 2) (ch0 : Fin (chunkCount cfg.twoChunks)), mem'.cell (gemmDoneCell r0.val ch0.val) = .of .nat 0 := by
          intro r0 ch0
          cases hf with
          | update _ p' _ _ =>
            simp [gProdCounter, SiteEvent.emission] at hev
            rcases hev with ⟨rfl, _⟩
            exact (w.read_other _ _ _ _ (by intro h; simp [cntCell, gemmDoneCell] at h)).trans (hgd r0 ch0)
          | load _ _ _ | fence _ _ | wait _ _ _ _ _ _ _ _ | store _ _ _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ | initiate _ _ _ =>
            simp [gProdCounter, SiteEvent.emission] at hev
        refine ⟨hpend', hgd', ?_, ?_, ?_⟩
        · intro b hb
          by_cases hba : b = gemmProd cfg r ch k
          · exact Or.inl ⟨r, ch, k, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
        · intro r' ch' k'
          by_cases heq : gemmProd cfg r' ch' k' = gemmProd cfg r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := gemmProd_inj heq
            obtain ⟨ppc, hppc⟩ := hfn vs
            simp [Function.update_self, hppc]
          · simp only [Function.update_of_ne heq]; exact hpr r' ch' k'
        · intro r' p'
          simp only [Function.update_of_ne (Ne.symm (gemmProd_ne_cta r ch k r' p'))]; exact hcta r' p'
      · rcases hcta r p with hst | ⟨fn0, hwt⟩
        · rw [atPC] at hst; cases hst
        · rw [atPC] at hwt; cases hwt
          obtain ⟨_, _, _, hf, _⟩ := fireGroup_singleton' events
          have hgd0 := hgd r ch0
          generalize heDef : (gWaitGemmS r 0).head.emission (cta r p) = eC at hf
          cases hf with
          | wait _ _ _ _ _ old read en =>
            simp only [gWaitGemmS, SiteEvent.emission, Emission.mk.injEq, Event.wait.injEq] at heDef
            rcases heDef with ⟨_, ⟨rfl, rfl, rfl, rfl⟩, _⟩
            simp only [Machine.count?, hgd0, ch0] at read
            change some 0 = some old at read
            injection read with h0
            subst h0
            simp [Cmp.holds] at en
          | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ | initiate _ _ _ =>
            simp [gWaitGemmS, SiteEvent.emission] at heDef
  have hinv : ∀ sched f, Run l (l.initial init) sched f → Inv f := by
    intro sched f run
    have go : ∀ {s f sc}, Run l s sc f → Inv s → Inv f := by
      intro s f sc r; induction r with
      | nil => exact id
      | cons st _ ih => intro hi; exact ih (hstep hi st)
    exact go run hinit
  have hnoComp : ∀ sched f, Run l (l.initial init) sched f → ¬ Complete f := by
    intro sched f run hcomp
    have hcta := (hinv sched f run).2.2.2.2 0 p0
    have hnone := hcomp.1 (cta 0 p0)
    rcases hcta with h | ⟨_, h⟩ <;> rw [hnone] at h <;> cases h
  exact ⟨fun ⟨sched, f, run, hcomp, _⟩ => hnoComp sched f run hcomp,
         fun hcan => by obtain ⟨rest, f, run, hcomp⟩ := hcan [] _ (Run.nil _); exact hnoComp rest f run hcomp⟩

/-! #### Negative Control 3: Compiled pinned release-only `gemm_counter` breaks `DRF` -/

set_option maxHeartbeats 1200000 in
/-- **Load-bearing negative control 3**: executing the compiled pinned release-only producer body
`d5GemmProdRelOnlyBody cfg` (`moe_reduce_ar.py:402`, GPU `release` instead of `acq_rel` on
`gemm_counter[ch]`) composed with the repaired `P`-CTA consumer (`compiledGemmRelOnlyLaunch cfg w`,
which is unconditionally `SoundLaunch`) violates `DRF` via an explicit 9-occurrence `DataRace` on
`grouped_gemm_out_ptr`. -/
theorem compiledGemm_release_only_counter_not_drf (cfg : GemmConfig)
    (gather : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites)
    {init : DistState} (hv : CompiledGemmValidInit cfg gather expertOf init) :
    ¬ DRF (compiledGemmRelOnlyLaunch cfg w) init := by
  intro hdrf
  let l := compiledGemmRelOnlyLaunch cfg w
  let ch0 : Fin (chunkCount cfg.twoChunks) := ⟨0, by cases cfg.twoChunks <;> decide⟩
  let p0 : Fin cfg.P := ⟨0, cfg.hP⟩
  let a0 := gemmProd cfg 0 ch0 0
  let a1 := gemmProd cfg 0 ch0 1
  let c0 := cta 0 p0
  let sRow0 := gather 0 0
  let sRow1 := gather 0 1
  have hs0ne1 : sRow0.val ≠ sRow1.val := fun h => by
    have hEq : sRow0 = sRow1 := Fin.ext h
    have := (gather 0).injective hEq; cases this
  have ha0ne1 : a0 ≠ a1 := fun h => by have := (gemmProd_inj h).2.2; cases this
  have ha0nec : a0 ≠ c0 := gemmProd_ne_cta 0 ch0 0 0 p0
  have ha1nec : a1 ≠ c0 := gemmProd_ne_cta 0 ch0 1 0 p0
  let s0 := l.initial init
  have hpc0_a0 : s0.pc a0 = some (.ready (.inl .counter)) := by
    simp [s0, Launch.initial, l, compiledGemmRelOnlyLaunch, a0, compiledGemmLaunchMode_start_prod]
  have hpc0_a1 : s0.pc a1 = some (.ready (.inl .counter)) := by
    simp [s0, Launch.initial, l, compiledGemmRelOnlyLaunch, a1, compiledGemmLaunchMode_start_prod]
  have hpc0_c0 : s0.pc c0 = some (.ready (.inr .start)) := by
    simp [s0, Launch.initial, l, compiledGemmRelOnlyLaunch, c0, compiledGemmLaunchMode_start_cta]
  -- Step 1: a0 executes Cut 0 segment (compiled GEMM body writing row `sRow0`)
  have hready0 : GemmCut0Ready cfg ch0 0 (init.view (gemmProd cfg 0 ch0 0)) :=
    gemmCut0Ready_of_validInit hv (fun _ _ => rfl) 0 ch0 0
  have hseg0 := gemmProd_seg_counter_eq cfg Bool.true 0 ch0 0 init hready0
  have hM0 : i32MemVal (init.view a0) "M_ptr" 0 = (2 : Int) := by
    have h1 := hv.2.2.2.2.2.2.1 0
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      a0, gemmProd_view_mem_M, mCell, Fin.val_zero] at h1 ⊢
    rw [h1]; rfl
  have hgath0 : i32MemVal (init.view a0) "gather_index_ptr" 0 = (sRow0.val : Int) := by
    have h1 := hv.2.2.2.2.2.2.2.1 0 0
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      a0, gemmProd_view_mem_gather, gatherCell, Fin.val_zero] at h1 ⊢
    rw [h1]; rfl
  have hexp0 : i32MemVal (init.view a0) "expert_index_ptr" 0 = (expertOf 0 0 : Int) := by
    have h1 := hv.2.2.2.2.2.2.2.2 0 0
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      a0, gemmProd_view_mem_expert, expertCell, Fin.val_zero] at h1 ⊢
    rw [h1]; rfl
  obtain ⟨b0, hb0_step, hb0_pids, hb0_undef, hb0_np, _, _, _, hb0_hit, _, hb0_fr, hb0_fw⟩ :=
    gemmCut0_step_and_foot cfg ch0 0 (init.view a0) rfl hM0 sRow0 hgath0 (expertOf 0 0) hexp0
  dsimp only [a0] at hb0_step hb0_fr hb0_fw
  let σ1 := init.setView a0 b0
  have hview0 : σ1.view a0 = b0 :=
    DistState.view_setView (c := ⟨0, [2 * ch0.val + 0]⟩) rfl init b0 hb0_pids hb0_undef hb0_np
  have hw0_eq : ((l.program a0).segment (.inl .counter)).writes init =
      { q : Addr | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks 0 sRow0.val (0 * cfg.P + j.val) } := by
    ext q
    dsimp only [l, compiledGemmRelOnlyLaunch, a0]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, hready0, ↓reduceIte, hseg0.2.2.1, Segment.ofStmts, hb0_fw,
      Set.mem_setOf_eq]
    constructor
    · rintro ⟨_, ⟨j, rfl⟩, rfl⟩
      rw [gemmProd_viewAddr_plain cfg 0 ch0 0 "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
      exact ⟨j, by simp [gemmCell, totalCols, GemmConfig.N, ch0]⟩
    · rintro ⟨j, rfl⟩
      refine ⟨⟨"grouped_gemm_out_ptr", sRow0.val * cfg.N + (ch0.val * cfg.P + j.val)⟩, ⟨j, rfl⟩, ?_⟩
      rw [gemmProd_viewAddr_plain cfg 0 ch0 0 "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
      simp [gemmCell, totalCols, GemmConfig.N, ch0]
  have hrun1 : ((l.program a0).segment (.inl .counter)).run init = some σ1 := by
    dsimp only [l, compiledGemmRelOnlyLaunch, a0]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, hready0, ↓reduceIte, hseg0.1, Segment.ofStmts_run_view, hb0_step, Option.map_some]
    rfl
  have hfs0 := (compiledGemm_release_only_counter_sound cfg w).footprints a0 (.inl .counter)
  have hother1 : ∀ q, (∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks 0 sRow0.val (0 * cfg.P + j.val)) →
      σ1.cell q = init.cell q := fun q hq =>
    hfs0.frame init σ1 hrun1 q (by rw [hw0_eq]; rintro ⟨j, rfl⟩; exact hq j rfl)
  have hgemm0 : σ1.cell (gemmCell cfg.P cfg.twoChunks 0 sRow0.val 0) =
      .of .bf16 (some (scaledLaneGemmVal (init.view a0) cfg sRow0.val (expertOf 0 0) 0)) := by
    have hL : σ1.cell (gemmCell cfg.P cfg.twoChunks 0 sRow0.val 0) =
        b0.mem "grouped_gemm_out_ptr" (sRow0.val * cfg.N + (ch0.val * cfg.P + p0.val)) := by
      have h1 := gemmProd_view_mem_out cfg 0 ch0 0 σ1 (sRow0.val * cfg.N + (ch0.val * cfg.P + p0.val))
      rw [hview0] at h1
      simpa [gemmCell, totalCols, GemmConfig.N, ch0, p0] using h1.symm
    rw [hL, hb0_hit p0]; simp [ch0, p0]
  let R0 := ((l.program a0).segment (.inl .counter)).reads init
  let W0 := { q : Addr | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks 0 sRow0.val (0 * cfg.P + j.val) }
  let s1 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ1
      history := [.segment a0 R0 W0]
      pending := []
      pc := Function.update s0.pc a0 (some (.waiting ((gProdCounterRelOnly 0 0).head.emission a0) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) }
  have hstep1 : step l s0 (.agent a0) s1 := by
    have hstep := step.segment (l := l) (s := s0) (a := a0) (pc := .inl .counter) hpc0_a0 rfl
      (by dsimp only [l, compiledGemmRelOnlyLaunch, a0]; rw [compiledGemmLaunchMode_program_prod]; rfl)
      (fun q hq => by
        refine ⟨?_, no_inFlight_of_no_init (fun _ h => by cases h) q⟩
        dsimp only [s0, Launch.initial, l, compiledGemmRelOnlyLaunch, a0] at hq
        rw [compiledGemmLaunchMode_program_prod] at hq
        simp only [liftGemmProd, gemmProdProgramMode, hready0, ↓reduceIte, hseg0.2.1, hseg0.2.2.1, Set.mem_union] at hq
        rcases hq with (hq | hq) | hq
        · simp only [Segment.ofStmts] at hq
          rcases hq with ⟨bc, hbc, rfl⟩
          rw [gemmProd_viewAddr_plain cfg 0 ch0 0 bc.1 bc.2 (Or.inl (hb0_fr hbc))]
          simp [AccessibleAt, Accessible, Agent.rankOf, a0, gemmProd]
        · simp only [gemmCut0GuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
          rcases hq with rfl | rfl | rfl <;>
            simp [AccessibleAt, Accessible, Agent.rankOf, a0, gemmProd, mCell, gatherCell, expertCell]
        · simp only [Segment.ofStmts, hb0_fw, Set.mem_setOf_eq] at hq
          rcases hq with ⟨_, ⟨j, rfl⟩, rfl⟩
          rw [gemmProd_viewAddr_plain cfg 0 ch0 0 "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
          simp [AccessibleAt, Accessible, Agent.rankOf, a0, gemmProd])
      hrun1
    have hnx0 := gemmProdProgramMode_next_of_guard cfg Bool.true 0 ch0 0 .counter init hready0
    convert hstep using 2
    · simp [s0, Launch.initial, R0, W0, hw0_eq]
    · dsimp only [s0, Launch.initial, l, compiledGemmRelOnlyLaunch, a0]
      rw [compiledGemmLaunchMode_program_prod]
      simp [liftGemmProd, hnx0, gProdCounterMode, Next.cursor, ch0]
  -- Step 2: a0 fires release-only gProdCounterRelOnly (reads 0, writes 1)
  have hcnt1 : σ1.cell (cntCell 0 0) = .of .nat 0 := by
    rw [hother1 _ (fun _ h => by simp [cntCell, gemmCell] at h)]; exact hv.2.2.2.1 0 ch0
  let σ2 := w.put σ1 (cntCell 0 0) (.of .nat 1)
  let s2 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ2
      history := s1.history ++ [.issued a0 ((gProdCounterRelOnly 0 0).head.emission a0)]
      pending := []
      pc := Function.update s1.pc a0 (some (.ready (.inl .afterFirst))) }
  have hstep2 : step l s1 (.agent a0) s2 := by
    have hf : Fire l s1.toMachine ((gProdCounterRelOnly 0 0).head.emission a0) σ2 [] (some (.of .nat 0)) := by
      have hfu := Fire.update (l := l) (s := s1.toMachine) a0 (cntCell 0 0) (.atomic .gpu .release) (AtomicOp.add .nat 1).apply
      simpa [l, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, gProdCounterRelOnly, SiteEvent.emission,
        AtomicOp.toValue, AtomicOp.apply, s1, hcnt1, σ2] using hfu
    have hpc1_a0 : s1.pc a0 = some (.waiting ((gProdCounterRelOnly 0 0).head.emission a0) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst))) :=
      Function.update_self a0 _ s0.pc
    have hstep := step.fire (l := l) (a := a0) (s := s1) hpc1_a0
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdCounterRelOnly, SiteEvent.emission, Agent.within, a0, gemmProd])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gProdCounterRelOnly, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gProdCounterRelOnly, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, cntCell, a0, gemmProd])
        (fun _ q _ _ => no_inFlight_of_no_init (fun x hx _ _ => by simp [s1] at hx; subst hx; simp [Occurrence.event?]) q)
        (no_pendingFence_of_nil rfl) hf (FireGroup.nil _))
    simpa [s2] using hstep
  -- Step 3: a1 executes Cut 0 segment (compiled GEMM body writing row `sRow1`)
  have hin2 : ∀ q, IsGemmInputAddr q → σ2.cell q = init.cell q := fun q hq => by
    rw [w.read_other _ _ _ _ (by rintro rfl; simp [IsGemmInputAddr, IsGemmInputRegion, cntCell] at hq)]
    exact hother1 q (fun j hEq => by subst hEq; simp [IsGemmInputAddr, IsGemmInputRegion, gemmCell] at hq)
  have hready1 : GemmCut0Ready cfg ch0 1 (σ2.view (gemmProd cfg 0 ch0 1)) :=
    gemmCut0Ready_of_validInit hv hin2 0 ch0 1
  have hseg1 := gemmProd_seg_counter_eq cfg Bool.true 0 ch0 1 σ2 hready1
  have hM1 : i32MemVal (σ2.view a1) "M_ptr" 0 = (2 : Int) := by
    have h1 := (hin2 (mCell 0) (Or.inl rfl)).trans (hv.2.2.2.2.2.2.1 0)
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      a1, gemmProd_view_mem_M, mCell, Fin.val_zero] at h1 ⊢
    rw [h1]; rfl
  have hgath1 : i32MemVal (σ2.view a1) "gather_index_ptr" 1 = (sRow1.val : Int) := by
    have h1 := (hin2 (gatherCell 0 1) (Or.inr (Or.inl rfl))).trans (hv.2.2.2.2.2.2.2.1 0 1)
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      a1, gemmProd_view_mem_gather, gatherCell, Fin.val_zero] at h1 ⊢
    rw [h1]; rfl
  have hexp1 : i32MemVal (σ2.view a1) "expert_index_ptr" 1 = (expertOf 0 1 : Int) := by
    have h1 := (hin2 (expertCell 0 1) (Or.inr (Or.inr (Or.inl rfl)))).trans (hv.2.2.2.2.2.2.2.2 0 1)
    simp only [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped,
      a1, gemmProd_view_mem_expert, expertCell, Fin.val_zero] at h1 ⊢
    rw [h1]; rfl
  obtain ⟨b1, hb1_step, hb1_pids, hb1_undef, hb1_np, hb1_guard, _, _, hb1_hit, _, hb1_fr, hb1_fw⟩ :=
    gemmCut0_step_and_foot cfg ch0 1 (σ2.view a1) rfl hM1 sRow1 hgath1 (expertOf 0 1) hexp1
  dsimp only [a1] at hb1_step hb1_fr hb1_fw
  let σ3 := σ2.setView a1 b1
  have hview1 : σ3.view a1 = b1 :=
    DistState.view_setView (c := ⟨0, [2 * ch0.val + 1]⟩) rfl σ2 b1 hb1_pids hb1_undef hb1_np
  have hw1_eq : ((l.program a1).segment (.inl .counter)).writes σ2 =
      { q : Addr | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks 0 sRow1.val (0 * cfg.P + j.val) } := by
    ext q
    dsimp only [l, compiledGemmRelOnlyLaunch, a1]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, hready1, ↓reduceIte, hseg1.2.2.1, Segment.ofStmts, hb1_fw,
      Set.mem_setOf_eq]
    constructor
    · rintro ⟨_, ⟨j, rfl⟩, rfl⟩
      rw [gemmProd_viewAddr_plain cfg 0 ch0 1 "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
      exact ⟨j, by simp [gemmCell, totalCols, GemmConfig.N, ch0]⟩
    · rintro ⟨j, rfl⟩
      refine ⟨⟨"grouped_gemm_out_ptr", sRow1.val * cfg.N + (ch0.val * cfg.P + j.val)⟩, ⟨j, rfl⟩, ?_⟩
      rw [gemmProd_viewAddr_plain cfg 0 ch0 1 "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
      simp [gemmCell, totalCols, GemmConfig.N, ch0]
  have hrun3 : ((l.program a1).segment (.inl .counter)).run σ2 = some σ3 := by
    dsimp only [l, compiledGemmRelOnlyLaunch, a1]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, hready1, ↓reduceIte, hseg1.1, Segment.ofStmts_run_view, hb1_step, Option.map_some]
    rfl
  have hfs1 := (compiledGemm_release_only_counter_sound cfg w).footprints a1 (.inl .counter)
  have hother3 : ∀ q, (∀ j : Fin cfg.P, q ≠ gemmCell cfg.P cfg.twoChunks 0 sRow1.val (0 * cfg.P + j.val)) →
      σ3.cell q = σ2.cell q := fun q hq =>
    hfs1.frame σ2 σ3 hrun3 q (by rw [hw1_eq]; rintro ⟨j, rfl⟩; exact hq j rfl)
  have hgemm1 : σ3.cell (gemmCell cfg.P cfg.twoChunks 0 sRow1.val 0) =
      .of .bf16 (some (scaledLaneGemmVal (σ2.view a1) cfg sRow1.val (expertOf 0 1) 0)) := by
    have hL : σ3.cell (gemmCell cfg.P cfg.twoChunks 0 sRow1.val 0) =
        b1.mem "grouped_gemm_out_ptr" (sRow1.val * cfg.N + (ch0.val * cfg.P + p0.val)) := by
      have h1 := gemmProd_view_mem_out cfg 0 ch0 1 σ3 (sRow1.val * cfg.N + (ch0.val * cfg.P + p0.val))
      rw [hview1] at h1
      simpa [gemmCell, totalCols, GemmConfig.N, ch0, p0] using h1.symm
    rw [hL, hb1_hit p0]; simp [ch0, p0]
  let R1 := ((l.program a1).segment (.inl .counter)).reads σ2
  let W1 := { q : Addr | ∃ j : Fin cfg.P, q = gemmCell cfg.P cfg.twoChunks 0 sRow1.val (0 * cfg.P + j.val) }
  let s3 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ3
      history := s2.history ++ [.segment a1 R1 W1]
      pending := []
      pc := Function.update s2.pc a1 (some (.waiting ((gProdCounterRelOnly 0 0).head.emission a1) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) }
  have hstep3 : step l s2 (.agent a1) s3 := by
    have hpc2_a1 : s2.pc a1 = some (.ready (.inl .counter)) := by
      simp [s2, s1, Function.update_of_ne ha0ne1.symm, hpc0_a1]
    have hstep := step.segment (l := l) (s := s2) (a := a1) (pc := .inl .counter) hpc2_a1 rfl
      (by dsimp only [l, compiledGemmRelOnlyLaunch, a1]; rw [compiledGemmLaunchMode_program_prod]; rfl)
      (fun q hq => by
        refine ⟨?_, no_inFlight_of_no_init (fun x hx _ _ => by simp [s2, s1] at hx; rcases hx with rfl | rfl <;> simp [Occurrence.event?, gProdCounterRelOnly, SiteEvent.emission]) q⟩
        dsimp only [s2, l, compiledGemmRelOnlyLaunch, a1] at hq
        rw [compiledGemmLaunchMode_program_prod] at hq
        simp only [liftGemmProd, gemmProdProgramMode, hready1, ↓reduceIte, hseg1.2.1, hseg1.2.2.1, Set.mem_union] at hq
        rcases hq with (hq | hq) | hq
        · simp only [Segment.ofStmts] at hq
          rcases hq with ⟨bc, hbc, rfl⟩
          rw [gemmProd_viewAddr_plain cfg 0 ch0 1 bc.1 bc.2 (Or.inl (hb1_fr hbc))]
          simp [AccessibleAt, Accessible, Agent.rankOf, a1, gemmProd]
        · simp only [gemmCut0GuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
          rcases hq with rfl | rfl | rfl <;>
            simp [AccessibleAt, Accessible, Agent.rankOf, a1, gemmProd, mCell, gatherCell, expertCell]
        · simp only [Segment.ofStmts, hb1_fw, Set.mem_setOf_eq] at hq
          rcases hq with ⟨_, ⟨j, rfl⟩, rfl⟩
          rw [gemmProd_viewAddr_plain cfg 0 ch0 1 "grouped_gemm_out_ptr" _ (Or.inr (Or.inl rfl))]
          simp [AccessibleAt, Accessible, Agent.rankOf, a1, gemmProd])
      hrun3
    have hnx1 := gemmProdProgramMode_next_of_guard cfg Bool.true 0 ch0 1 .counter σ2 hready1
    convert hstep using 2
    · simp [s2, R1, W1, hw1_eq]
    · dsimp only [s2, l, compiledGemmRelOnlyLaunch, a1]
      rw [compiledGemmLaunchMode_program_prod]
      simp [liftGemmProd, hnx1, gProdCounterMode, Next.cursor, ch0]
  -- Step 4: a1 fires release-only gProdCounterRelOnly (reads 1, writes 2 → .afterLast)
  have hcnt3 : σ3.cell (cntCell 0 0) = .of .nat 1 := by
    rw [hother3 _ (fun _ h => by simp [cntCell, gemmCell] at h)]; exact w.read_same σ1 (cntCell 0 0) (.of .nat 1)
  let σ4 := w.put σ3 (cntCell 0 0) (.of .nat 2)
  let s4 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ4
      history := s3.history ++ [.issued a1 ((gProdCounterRelOnly 0 0).head.emission a1)]
      pending := []
      pc := Function.update s3.pc a1 (some (.ready (.inl .afterLast))) }
  have hstep4 : step l s3 (.agent a1) s4 := by
    have hf : Fire l s3.toMachine ((gProdCounterRelOnly 0 0).head.emission a1) σ4 [] (some (.of .nat 1)) := by
      have hfu := Fire.update (l := l) (s := s3.toMachine) a1 (cntCell 0 0) (.atomic .gpu .release) (AtomicOp.add .nat 1).apply
      simpa [l, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, gProdCounterRelOnly, SiteEvent.emission,
        AtomicOp.toValue, AtomicOp.apply, s3, hcnt3, σ4] using hfu
    have hpc3_a1 : s3.pc a1 = some (.waiting ((gProdCounterRelOnly 0 0).head.emission a1) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst))) :=
      Function.update_self a1 _ s2.pc
    have hstep := step.fire (l := l) (a := a1) (s := s3) hpc3_a1
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdCounterRelOnly, SiteEvent.emission, Agent.within, a1, gemmProd])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gProdCounterRelOnly, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gProdCounterRelOnly, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, cntCell, a1, gemmProd])
        (fun _ q _ _ => no_inFlight_of_no_init (fun x hx _ _ => by simp [s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterRelOnly, SiteEvent.emission]) q)
        (no_pendingFence_of_nil rfl) hf (FireGroup.nil _))
    simpa [s4] using hstep
  -- Step 5: a1 executes .afterLast segment (pure)
  have hpg4_a1 : GemmProdGuard ch0.val (σ4.view (gemmProd cfg 0 ch0 1)) :=
    (gemmProdGuard_of_sameLocal (w.local_frame σ3 (cntCell 0 0) (.of .nat 2) a1)).mp (by rw [hview1]; exact hb1_guard)
  have hseg5 := gemmProd_seg_afterLast_eq cfg 0 ch0 1 σ4 hpg4_a1
  obtain ⟨cut5, hp5, hcode5, _⟩ := gemmProd_cut1_last_prepare cfg 0 ch0 1 (σ4.view a1) hpg4_a1
  have hent5 := gemm_enter_afterLast cfg 0 ch0.val (Or.inl rfl) (σ4.view a1)
  have hstep5_b : stepStmts (gemmCut1LastCode cfg) ((gemmProdEntered cfg 0 ch0 1 1 σ4).view (gemmProd cfg 0 ch0 1)) =
      some cut5.evaluated.state := by
    have hv0 : (gemmProdEntered cfg 0 ch0 1 1 σ4).view a1 =
        (σ4.view a1).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)) :=
      DistState.view_setView (c := ⟨0, [2 * ch0.val + 1]⟩) rfl σ4 _ rfl rfl rfl
    rw [hv0, ← hcode5]; exact Cursor.prepare_code_runs hp5 hent5
  let σ5 := (gemmProdEntered cfg 0 ch0 1 1 σ4).setView a1 cut5.evaluated.state
  have hrun5 : ((l.program a1).segment (.inl .afterLast)).run σ4 = some σ5 := by
    dsimp only [l, compiledGemmRelOnlyLaunch, a1]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, gemmCursorOfMode, hpg4_a1, ↓reduceIte, hseg5.1,
      Segment.ofStmts_run_view, hstep5_b, Option.map_some]
    rfl
  have hr5 : ((l.program a1).segment (.inl .afterLast)).reads σ4 = ∅ := by
    dsimp only [l, compiledGemmRelOnlyLaunch, a1]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, gemmCursorOfMode, hpg4_a1, ↓reduceIte, hseg5.2.1]
    ext q; simp [Segment.ofStmts, gemmCut1Last_foot]
  have hw5 : ((l.program a1).segment (.inl .afterLast)).writes σ4 = ∅ := by
    dsimp only [l, compiledGemmRelOnlyLaunch, a1]
    rw [compiledGemmLaunchMode_program_prod]
    simp only [liftGemmProd, gemmProdProgramMode, gemmCursorOfMode, hpg4_a1, ↓reduceIte, hseg5.2.2.1]
    ext q; simp [Segment.ofStmts, gemmCut1Last_foot]
  have hfs5 := (compiledGemm_release_only_counter_sound cfg w).footprints a1 (.inl .afterLast)
  have hcells5 : ∀ q, σ5.cell q = σ4.cell q := fun q =>
    hfs5.frame σ4 σ5 hrun5 q (by rw [hw5]; exact Set.notMem_empty q)
  obtain ⟨b5_conf, hb5_conf⟩ := (hfs5.confined σ4 σ5 hrun5).1
  simp only [compiledGemmRelOnlyLaunch, a1, compiledGemmLaunchMode_program_prod, liftGemmProd, gemmProdProgramMode] at hb5_conf
  let s5 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ5
      history := s4.history ++ [.segment a1 ∅ ∅]
      pending := []
      pc := Function.update s4.pc a1 (some (.waiting ((gProdBarrier 0 0).head.emission a1) [] (fun _ => .inl .reset))) }
  have hstep5 : step l s4 (.agent a1) s5 := by
    have hnx5 := gemmProdProgramMode_next_of_guard cfg Bool.true 0 ch0 1 .afterLast σ4 hpg4_a1
    have hstep := step.segment (l := l) (s := s4) (a := a1) (pc := .inl .afterLast)
      (by simp only [s4, Function.update_self]) rfl
      (by dsimp only [l, compiledGemmRelOnlyLaunch, a1]; rw [compiledGemmLaunchMode_program_prod]; rfl)
      (fun q hq => by simp [s4, hr5, hw5] at hq)
      hrun5
    convert hstep using 2
    · simp [s4, hr5, hw5]
    · dsimp only [s4, l, compiledGemmRelOnlyLaunch, a1]
      rw [compiledGemmLaunchMode_program_prod]
      simp [liftGemmProd, hnx5, Next.cursor, ch0]
  -- Step 6: a1 fires gProdBarrier (sets gemmDoneCell 0 0 := 1)
  have hgd5 : σ5.cell (gemmDoneCell 0 0) = .of .nat 0 := by
    rw [hcells5, w.read_other σ3 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [gemmDoneCell, cntCell]),
        hother3 _ (fun _ h => by simp [gemmDoneCell, gemmCell] at h),
        w.read_other σ1 (cntCell 0 0) (gemmDoneCell 0 0) _ (by simp [gemmDoneCell, cntCell]),
        hother1 _ (fun _ h => by simp [gemmDoneCell, gemmCell] at h)]
    exact hv.2.2.2.2.1 0 ch0
  let σ6 := w.put σ5 (gemmDoneCell 0 0) (.of .nat 1)
  let s6 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ6
      history := s5.history ++ [.issued a1 ((gProdBarrier 0 0).head.emission a1)]
      pending := []
      pc := Function.update s5.pc a1 (some (.ready (.inl .reset))) }
  have hstep6 : step l s5 (.agent a1) s6 := by
    have hf : Fire l s5.toMachine ((gProdBarrier 0 0).head.emission a1) σ6 [] (some (.of .nat 0)) := by
      have hfu := Fire.update (l := l) (s := s5.toMachine) a1 (gemmDoneCell 0 0) (.atomic .sys .release) (AtomicOp.add .nat 1).apply
      simpa [l, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, gProdBarrier, SiteEvent.emission,
        AtomicOp.toValue, AtomicOp.apply, s5, hgd5, σ6] using hfu
    have hpc5_a1 : s5.pc a1 = some (.waiting ((gProdBarrier 0 0).head.emission a1) [] (fun _ => .inl .reset)) :=
      Function.update_self a1 _ s4.pc
    have hstep := step.fire (l := l) (a := a1) (s := s5) hpc5_a1
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gProdBarrier, SiteEvent.emission, Agent.within, a1, gemmProd])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gProdBarrier, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gProdBarrier, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, a1, gemmProd])
        (fun _ q _ _ => no_inFlight_of_no_init (fun x hx _ _ => by simp [s5, s4, s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterRelOnly, SiteEvent.emission]) q)
        (no_pendingFence_of_nil rfl) hf (FireGroup.nil _))
    simpa [s6] using hstep
  -- Step 7: c0 executes .start segment
  have hsameC0_6 : DistState.SameLocal c0 init σ6 := by
    have h1 : DistState.SameLocal c0 init σ1 := DistState.sameLocal_setView_ne init ha0nec.symm b0
    have h2 : DistState.SameLocal c0 σ1 σ2 := w.local_frame σ1 (cntCell 0 0) (.of .nat 1) c0
    have h3 : DistState.SameLocal c0 σ2 σ3 := DistState.sameLocal_setView_ne σ2 ha1nec.symm b1
    have h4 : DistState.SameLocal c0 σ3 σ4 := w.local_frame σ3 (cntCell 0 0) (.of .nat 2) c0
    have h5 : DistState.SameLocal c0 σ4 σ5 := by
      rw [hb5_conf]; exact DistState.sameLocal_setView_ne σ4 ha1nec.symm b5_conf
    have h6 : DistState.SameLocal c0 σ5 σ6 := w.local_frame σ5 (gemmDoneCell 0 0) (.of .nat 1) c0
    exact sameLocal_trans' h1 (sameLocal_trans' h2 (sameLocal_trans' h3 (sameLocal_trans' h4 (sameLocal_trans' h5 h6))))
  have hinitC0 : CutGuard cfg.P cfg.twoChunks 0 p0 .start (init.view c0) := by
    have hvalidU := simInitU_validInit cfg gather expertOf hv
    have hscInit := scaledConsInit_validInit cfg.hP hvalidU
    have := scaled_initView_of_validInit hscInit 0 p0
    have hctx : (simInitU cfg gather expertOf init).context c0 = init.context c0 := rfl
    exact (initView_of_sameLocal (sameLocal_of_ctx_eq hctx)).mp this
  have hcgC0_6 : CutGuard cfg.P cfg.twoChunks 0 p0 .start (σ6.view c0) :=
    (initView_of_sameLocal hsameC0_6).mp hinitC0
  obtain ⟨σ7, hrun7, hr7, hw7, hcv7, hcells7, _, _⟩ :=
    scaled_cut_segment_pure (hP := cfg.hP) (w := w) (r := 0) (p := p0) (pc := .start) rfl hcgC0_6
      (fun _ => ⟨by rintro ⟨⟩, by rintro ⟨⟩⟩)
  let s7 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ7
      history := s6.history ++ [.segment c0 ∅ ∅]
      pending := []
      pc := Function.update s6.pc c0 (some (.waiting ((gWaitGemmS 0 0).head.emission c0) []
        (fun _ => .inr (.inChunk ch0 .localReduce)))) }
  have hstep7 : step l s6 (.agent c0) s7 := by
    have hpc6_c0 : s6.pc c0 = some (.ready (.inr .start)) := by
      simp [s6, s5, s4, s3, s2, s1, Function.update_of_ne ha1nec.symm, Function.update_of_ne ha0nec.symm, hpc0_c0]
    have hnx7 := scaled_prog_next_of_guard (hP := cfg.hP) (w := w) (r := 0) (p := p0) (pc := .start) rfl hcgC0_6
    have hstep := step.segment (l := l) (s := s6) (a := c0) (pc := .inr .start) hpc6_c0 rfl
      (by rw [compiledGemmLaunchMode_program_cta]; exact scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w 0 p0 .start)
      (fun q hq => by rw [compiledGemmLaunchMode_program_cta] at hq; dsimp only [liftGemmCons] at hq; rw [hr7, hw7] at hq; simp at hq)
      (by rw [compiledGemmLaunchMode_program_cta]; exact hrun7)
    convert hstep using 2
    · rw [compiledGemmLaunchMode_program_cta]; dsimp only [liftGemmCons]; rw [hr7, hw7]
    · rw [compiledGemmLaunchMode_program_cta]; dsimp only [liftGemmCons]; rw [hnx7]; rfl
  -- Step 8: c0 fires gWaitGemmS 0 0 (reads gemmDoneCell 0 0 = 1)
  have hgd7 : σ7.cell (gemmDoneCell 0 0) = .of .nat 1 := by
    rw [hcells7]; exact w.read_same σ5 (gemmDoneCell 0 0) (.of .nat 1)
  let s8 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ7
      history := s7.history ++ [.issued c0 ((gWaitGemmS 0 0).head.emission c0)]
      pending := []
      pc := Function.update s7.pc c0 (some (.ready (.inr (.inChunk ch0 .localReduce)))) }
  have hstep8 : step l s7 (.agent c0) s8 := by
    have hf : Fire l s7.toMachine ((gWaitGemmS 0 0).head.emission c0) σ7 [] (some (.of .nat 1)) :=
      Fire.wait c0 (.word (gemmDoneCell 0 0)) .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, s7, hgd7]) rfl
    have hstep := step.fire (l := l) (a := c0) (s := s7) (Function.update_self c0 _ s6.pc)
      (fun x hx => by rw [List.mem_singleton.mp hx]; simp [gWaitGemmS, SiteEvent.emission, Agent.within, Agent.cta?, c0, cta])
      (FireGroup.cons
        (by intro _ _ _ hm; simp [gWaitGemmS, SiteEvent.emission, Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩; simp [gWaitGemmS, SiteEvent.emission, AccessibleAt, Accessible, Agent.rankOf, gemmDoneCell, c0, cta])
        (fun _ q _ _ => no_inFlight_of_no_init (fun x hx _ _ => by simp [s7, s6, s5, s4, s3, s2, s1] at hx; rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, gProdCounterRelOnly, gProdBarrier, SiteEvent.emission]) q)
        (no_pendingFence_of_nil rfl) hf (FireGroup.nil _))
    simpa [s8] using hstep
  -- Step 9: c0 executes .localReduce segment (plain read of gemmCell 0 0 0 & gemmCell 0 1 0)
  have hrow0_7 : σ7.cell (gemmCell cfg.P cfg.twoChunks 0 sRow0.val 0) =
      .of .bf16 (some (scaledLaneGemmVal (init.view a0) cfg sRow0.val (expertOf 0 0) 0)) := by
    rw [hcells7, w.read_other σ5 (gemmDoneCell 0 0) _ _ (by simp [gemmCell, gemmDoneCell]),
        hcells5, w.read_other σ3 (cntCell 0 0) _ _ (by simp [gemmCell, cntCell]),
        hother3 _ (fun j h => by
          have ho := congrArg Addr.offset h
          have hj : j.val < cfg.P := j.isLt
          have hP := cfg.hP
          have h01 := sRow0.isLt; have h11 := sRow1.isLt
          simp only [gemmCell, totalCols, chunkCount, Nat.zero_mul, Nat.zero_add, Nat.add_zero] at ho
          have hcases : (sRow0.val = 0 ∧ sRow1.val = 1) ∨ (sRow0.val = 1 ∧ sRow1.val = 0) := by omega
          rcases hcases with ⟨h0, h1⟩ | ⟨h0, h1⟩ <;>
            simp only [h0, h1, Nat.zero_mul, Nat.one_mul, Nat.zero_add] at ho <;>
            (rcases Bool.eq_false_or_eq_true cfg.twoChunks with htc | htc <;>
              simp only [htc, Bool.false_eq_true, ↓reduceIte, Nat.one_mul] at ho <;> omega)),
        w.read_other σ1 (cntCell 0 0) _ _ (by simp [gemmCell, cntCell])]
    exact hgemm0
  have hrow1_7 : σ7.cell (gemmCell cfg.P cfg.twoChunks 0 sRow1.val 0) =
      .of .bf16 (some (scaledLaneGemmVal (σ2.view a1) cfg sRow1.val (expertOf 0 1) 0)) := by
    rw [hcells7, w.read_other σ5 (gemmDoneCell 0 0) _ _ (by simp [gemmCell, gemmDoneCell]),
        hcells5, w.read_other σ3 (cntCell 0 0) _ _ (by simp [gemmCell, cntCell])]
    exact hgemm1
  have hboth_bf16 : ∃ x0 x1 : ℝ,
      σ7.cell (gemmCell cfg.P cfg.twoChunks 0 0 (ch0.val * cfg.P + p0.val)) = .of .bf16 (some x0) ∧
      σ7.cell (gemmCell cfg.P cfg.twoChunks 0 1 (ch0.val * cfg.P + p0.val)) = .of .bf16 (some x1) := by
    have h01 := sRow0.isLt; have h11 := sRow1.isLt
    have hcases : (sRow0.val = 0 ∧ sRow1.val = 1) ∨ (sRow0.val = 1 ∧ sRow1.val = 0) := by omega
    rcases hcases with ⟨h0v, h1v⟩ | ⟨h0v, h1v⟩
    · exact ⟨_, _, by simpa [ch0, p0, h0v] using hrow0_7, by simpa [ch0, p0, h1v] using hrow1_7⟩
    · exact ⟨_, _, by simpa [ch0, p0, h1v] using hrow1_7, by simpa [ch0, p0, h0v] using hrow0_7⟩
  obtain ⟨x0, x1, hgc0_7, hgc1_7⟩ := hboth_bf16
  obtain ⟨σ9, hrun9, hr9, hw9, _, _, _, _, _⟩ :=
    scaled_cut_segment_localReduce (hP := cfg.hP) (w := w) (r := 0) (p := p0) (ch := ch0) hcv7 hgc0_7 hgc1_7
  let s9 : Config (CompiledGemmPC cfg.twoChunks) :=
    { mem := σ9
      history := s8.history ++ [.segment c0 {gemmCell cfg.P cfg.twoChunks 0 0 0, gemmCell cfg.P cfg.twoChunks 0 1 0} {reduceCell 0 0}]
      pending := []
      pc := Function.update s8.pc c0 ((((l.program c0).next (.inr (.inChunk ch0 .localReduce)) σ7)).cursor) }
  have hstep9 : step l s8 (.agent c0) s9 := by
    have hstep := step.segment (l := l) (s := s8) (a := c0) (pc := .inr (.inChunk ch0 .localReduce))
      (by simp only [s8, Function.update_self]) rfl
      (by rw [compiledGemmLaunchMode_program_cta]; exact scaled_seg_agent cfg.P cfg.hP cfg.twoChunks w 0 p0 _)
      (fun q hq => by
        rw [compiledGemmLaunchMode_program_cta] at hq; dsimp only [liftGemmCons] at hq; rw [hr9, hw9] at hq
        have hno9 : ¬ InFlight s8.trace q := no_inFlight_of_no_init (fun x hx _ _ => by
          simp only [s8, s7, s6, s5, s4, s3, s2, s1, List.mem_append, List.mem_singleton] at hx
          rcases hx with (((((((rfl | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) <;>
            simp [Occurrence.event?, gProdCounterRelOnly, gProdBarrier, gWaitGemmS, SiteEvent.emission]) q
        rcases hq with (h | h) | h
        · exact ⟨by rw [h]; simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, c0, cta], hno9⟩
        · rw [Set.mem_singleton_iff] at h
          exact ⟨by rw [h]; simp [AccessibleAt, Accessible, Agent.rankOf, gemmCell, c0, cta], hno9⟩
        · rw [Set.mem_singleton_iff] at h
          exact ⟨by rw [h]; simp [AccessibleAt, Accessible, Agent.rankOf, reduceCell, c0, cta], hno9⟩)
      (by rw [compiledGemmLaunchMode_program_cta]; exact hrun9)
    have hhist9 : s8.history ++ [.segment c0 (((l.program c0).segment (.inr (.inChunk ch0 .localReduce))).reads s8.mem)
        (((l.program c0).segment (.inr (.inChunk ch0 .localReduce))).writes s8.mem)] = s9.history := by
      dsimp only [s9, s8]; rw [compiledGemmLaunchMode_program_cta]; dsimp only [liftGemmCons]; rw [hr9, hw9]; simp [ch0, p0]
    simpa only [s9, hhist9] using hstep
  -- Combine 9 steps into a Run
  have hrun : Run l s0 [.agent a0, .agent a0, .agent a1, .agent a1, .agent a1, .agent a1, .agent c0, .agent c0, .agent c0] s9 :=
    Run.cons hstep1 (Run.cons hstep2 (Run.cons hstep3 (Run.cons hstep4 (Run.cons hstep5
      (Run.cons hstep6 (Run.cons hstep7 (Run.cons hstep8 (Run.cons hstep9 (Run.nil s9)))))))))
  -- Apply DRF to derive a contradiction with the DataRace between index 0 and index 8!
  apply hdrf _ s9 hrun
  let qRace : Addr := gemmCell cfg.P cfg.twoChunks 0 sRow0.val 0
  have h0 : s9.history[0]? = some (.segment a0 R0 W0) := by simp [s9, s8, s7, s6, s5, s4, s3, s2, s1]
  have h8 : s9.history[8]? = some (.segment c0 {gemmCell cfg.P cfg.twoChunks 0 0 0, gemmCell cfg.P cfg.twoChunks 0 1 0} {reduceCell 0 0}) := by
    simp [s9, s8, s7, s6, s5, s4, s3, s2, s1]
  have hmem8 : qRace ∈ ({gemmCell cfg.P cfg.twoChunks 0 0 0, gemmCell cfg.P cfg.twoChunks 0 1 0} : Set Addr) := by
    have h01 := sRow0.isLt
    have hcases : sRow0.val = 0 ∨ sRow0.val = 1 := by omega
    rcases hcases with h0v | h0v
    · exact Or.inl (by simp [qRace, h0v])
    · exact Or.inr (by simp [qRace, h0v])
  refine ⟨0, 8, _, _, qRace, .store, .load, .plain, .plain, by decide, h0, h8,
    ⟨p0, by simp [qRace, p0]⟩, hmem8, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  -- Prove ¬ HB l s9.history qRace 0 8 by showing {0, 1} is closed under DirectHB!
  have hclosed : ∀ i j, i < 2 → DirectHB l s9.history qRace i j → j < 2 := by
    intro i j hi2 hd
    rcases hd with ⟨x, y, hxi, hyj, hij, hkind⟩
    have hjLen : j < 9 := by
      have h := (List.getElem?_eq_some_iff.mp hyj).1
      simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at h; exact h
    rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hinitX, _⟩ | ⟨a, b, c, m, hex, hey, hrel, _, hsync⟩ | hcount | hbar | hquiet
    · -- PO: only indices 0, 1 have program? = some a0; indices 2..8 have a1 or c0
      interval_cases i <;> interval_cases j <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi hyj; subst hxi; subst hyj;
         simp [Occurrence.program?] at hpx hpy; subst hpx; try omega)
      all_goals first | exact False.elim (ha0ne1 hpy.symm) | exact False.elim (ha0nec hpy.symm)
    · -- RoundEdge: neither index 0 nor index 1 is a .bump
      rcases hround with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩
      interval_cases i <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hsrc; simp [Occurrence.event?, gProdCounterRelOnly, SiteEvent.emission] at hsrc)
    · -- initiate: neither index 0 nor index 1 is .initiate
      interval_cases i <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi; subst hxi;
         simp [Occurrence.event?, gProdCounterRelOnly, SiteEvent.emission] at hinitX)
    · -- SyncEdge: index 0 has no event?; index 1 releases cntCell 0 0, and NO index 2..8 acquires cntCell 0 0!
      interval_cases i
      · simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi; subst hxi; simp [Occurrence.event?] at hex
      · simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hxi; subst hxi
        simp only [Occurrence.event?, Option.some.injEq] at hex; subst hex
        simp only [gProdCounterRelOnly, SiteEvent.emission, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
          Option.some.injEq, Prod.mk.injEq] at hrel
        rcases hrel with ⟨rfl, rfl⟩
        rcases hsync with ⟨c', m1, m2, hrel', hacq', hpairs⟩
        simp only [gProdCounterRelOnly, SiteEvent.emission, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
          Option.some.injEq, Prod.mk.injEq] at hrel'
        rcases hrel' with ⟨rfl, rfl⟩
        interval_cases j <;> try omega
        all_goals
          simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hyj; subst hyj
          simp [Occurrence.event?, gProdCounterRelOnly, gProdBarrier, gWaitGemmS, SiteEvent.emission] at hey
          try (subst hey; simp only [Event.acquireOf?, AccessKind.reads, ↓reduceIte,
               Option.some.injEq, Prod.mk.injEq, Counter.word.injEq] at hacq';
               rcases hacq' with ⟨haddr, rfl⟩;
               first
               | (simp [Mode.Pairs, MemOrder.acquires] at hpairs; done)
               | exact absurd (congrArg (fun a => a.region.name) haddr) (by decide))
    · -- CountingEdge: neither index 0 nor index 1 is a .bump
      rcases hcount with ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩
      interval_cases i <;>
        (simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hsrc; simp [Occurrence.event?, gProdCounterRelOnly, SiteEvent.emission] at hsrc;
         try (rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump))
    · -- BarrierCompletionEdge: neither index 0 nor index 1 is .delivered
      obtain ⟨_, _, _, hdel⟩ := hbar.delivered
      interval_cases i <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hdel
    · -- QuietCompletionEdge: neither index 0 nor index 1 is .delivered
      obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
      interval_cases i <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, s1] at hdel
  intro hhb
  have hlt2 : ∀ i j, HB l s9.history qRace i j → i < 2 → j < 2 := by
    intro i j h
    induction h with
    | single d => exact fun hi => hclosed _ _ hi d
    | tail _ d ih => exact fun hi => hclosed _ _ (ih hi) d
  have := hlt2 0 8 hhb (by decide)
  omega

/-! ### Section 6: Audit Pins -/

#axiomsClean compiledGemm_sound
#axiomsClean compiledGemm_drf
#axiomsClean compiledGemm_no_fault
#axiomsClean compiledGemm_safe
#axiomsClean compiledGemm_can_complete_from_every_prefix
#axiomsClean compiledGemm_completes
#axiomsClean compiledGemm_implements_all
#axiomsClean compiledGemm_kTail_corrupts_output
#axiomsClean compiledGemm_dropped_notify_not_completes
#axiomsClean compiledGemm_release_only_counter_sound
#axiomsClean compiledGemm_release_only_counter_not_drf

/-- info: Trust assumptions used by compiledGemm_sound:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_sound
/-- info: Trust assumptions used by compiledGemm_drf:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_drf
/-- info: Trust assumptions used by compiledGemm_no_fault:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_no_fault
/-- info: Trust assumptions used by compiledGemm_safe:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_safe
/-- info: Trust assumptions used by compiledGemm_can_complete_from_every_prefix:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_can_complete_from_every_prefix
/-- info: Trust assumptions used by compiledGemm_completes:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_completes
/-- info: Trust assumptions used by compiledGemm_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_implements_all
/-- info: Trust assumptions used by compiledGemm_kTail_corrupts_output:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_kTail_corrupts_output
/-- info: Trust assumptions used by compiledGemm_dropped_notify_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_dropped_notify_not_completes
/-- info: Trust assumptions used by compiledGemm_release_only_counter_sound:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_release_only_counter_sound
/-- info: Trust assumptions used by compiledGemm_release_only_counter_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_release_only_counter_not_drf

end
end VeriTile.Bench.MoeReduceAR.CompiledGemmLaunch
