-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:168-327,573-619,758
-- Licence: MIT
-- Changes: Issue #1590 Part 3 — unified launch composing the compiled D4 GEMM producer bodies
-- (`CompiledGemmProducer.d4GemmProdBody`, both nonpersistent `keep = false` and persistent
-- `keep = true`) directly with the compiled D4 A2A consumer (`A2AConsumerLaunch` /
-- `A2AConsumerSound.launch`, `reach := .global`), sitting beside the 6 unchanged signed D4 rows.
import bench.dist.moe.moe_reduce_rs.Proofs.CompiledGemmProducer
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Unified Launch Composition for the Compiled D4 GEMM Producers (`#1590` Part 3)

Replaces the model GEMM-store segment (`gemmStore` in `A2AConsumerProducer.lean`) with the
**actual compiled Triton grouped-GEMM producer bodies** `CompiledGemmProducer.d4GemmProdBody keep cfg`
(`moe_gather_rs_grouped_gemm_kernel`, `moe_reduce_rs_fixed.py:197-249`, `keep = false`, `scope="gpu"`;
and single-tile `moe_gather_rs_grouped_gemm_persistent_kernel`, `moe_reduce_rs_fixed.py:288-330`,
`keep = true`, `scope="sys"`, `other=0.0` on masked loads), compiled under default
`tritonDist.inferImplicitRegions = true` and composed in one unified `VeriTile.Dist.Launch`
(`compiledGemmLaunch keep cfg w`, `reach := .global`) with the compiled AST-checked A2A consumer
(`A2AConsumerLaunch.ctaStages` + `A2AConsumerLaunch.laneStages`, `A2AConsumerSound.launch`).

All theorems in this module are **unsigned, gate-checked theorems sitting beside the 6 unchanged
signed D4 rows** (`ring_implements_all`, `ring_completes`, `ring_can_complete`, `a2a_implements_all`,
`a2a_completes`, `a2a_can_complete`, plus D4 own-rank rows `325-327`).

1. **Unconditional 7-field `SoundLaunch`** (`compiledGemm_sound`, `compiledGemm_release_only_counter_sound`),
   with every producer cut backed by `agentProgramLocal` on `d4GemmProdBody keep cfg` (or
   `d4GemmProdRelOnlyBody cfg`) and every consumer CTA and K11 lane backed by `A2AConsumerLaunch`.
2. **Compositional lockstep simulation** against `A2AConsumerSound.launch keep w` (`reach := .global`)
   via the rank-preserving actor bijection `gemmProd r j ↦ prodAgent r (blockPerm r j)`,
   `ctaAgent r ↦ ctaAgent r`, `laneAgent r t ↦ laneAgent r t` and disjointness of read-only GEMM
   inputs (`IsGemmInputAddr`) and `"gemm_out"` from all regions written by either launch.
3. **Complete positive distributed judgment suite** starting from `counter = 0`, `ready = 0`, and
   **empty producer registers** (`fun _ _ _ => none`):
   - `compiledGemm_drf` (ZERO `CountingEdge`s, ZERO A21/A22, unconditional on `BK ∣ K`)
   - `compiledGemm_no_fault` and `compiledGemm_safe`
   - `compiledGemm_can_complete_from_every_prefix` and `compiledGemm_completes`
   - `compiledGemm_implements_all`: under `keep = true ∨ cfg.BK ∣ cfg.K`, every completed execution
     computes the exact grouped-GEMM `A * B` (optionally scaled by `A_scale_ptr`), scatters top-k
     sums into `symm`, matches `Reference.output` via `hostSum`, resets `counter = 0`, publishes
     `ready = 1`, and preserves all exterior and read-only GEMM input cells.
   - `compiledGemm_persistent_implements_all`: for the persistent tile body (`keep = true`,
     `other=0.0`), `ImplementsAll` holds **unconditionally** even when `¬ (cfg.BK ∣ cfg.K)`.
4. **Three load-bearing negative controls** on the same compiled launch family:
   - `compiledGemm_kTail_corrupts_output`: when `keep = false`, `¬ (cfg.BK ∣ cfg.K)`, and
     `cfg.hasScale = false`, masked `tl.load` without `other=0.0` injects `undef = 1` and refutes
     `ImplementsAll` on `compiledGemmLaunch false cfg w` (while `keep = true` remains exact).
   - `compiledGemm_dropped_notify_not_completes`: dropping the compiled producer's `ready` release
     store refutes both `Completes` and `CanCompleteFromEveryPrefix`.
   - `compiledGemm_release_only_counter_sound` and `compiledGemm_release_only_counter_not_drf`:
     executing the compiled pinned release-only body `d4GemmProdRelOnlyBody cfg`
     (`semantic="release"`, `scope="gpu"` on `counter`) satisfies `SoundLaunch` and violates `DRF`
     via an explicit `DataRace` on `input`.
-/

namespace VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun
open VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents
open VeriTile.Bench.MoeReduceRS.A2AConsumerHist
open VeriTile.Bench.MoeReduceRS.A2AConsumerRace
open VeriTile.Bench.MoeReduceRS.A2AConsumerWords
open VeriTile.Bench.MoeReduceRS.A2AConsumerProgress (seg_run_some grp_acc)
open VeriTile.Bench.MoeReduceRS.A2AConsumerComplete
open VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
open VeriTile.Bench.MoeReduceRS.A2AConsumerImplements
open VeriTile.Bench.MoeReduceRS.CompiledGemmProducer

private theorem foot_ok (keep : Bool) (x : Who) (p : A2AConsumerSound.PC) {σ : DistState}
    (hI : Inv keep x p (σ.view x.agent)) (_ : DistState) :
    (∀ a ∈ ((stagesOf keep x).program.segment p).reads σ, footR x p a = Bool.true) ∧
      ∀ a ∈ ((stagesOf keep x).program.segment p).writes σ, footW x p a = Bool.true :=
  seg_foot keep x p σ hI

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

noncomputable section

/-! ### Section 1: Guarded `agentProgramLocal`-Backed Compiled Producer Program & `SoundLaunch` -/

/-- Unified program counter: `Sum.inl` for compiled GEMM producers, `Sum.inr` for the compiled
A2A consumer CTAs and K11 lanes (`A2AConsumerSound.PC`). -/
abbrev CompiledGemmPC := GemmProdPC ⊕ A2AConsumerSound.PC

/-- Global cells read to decide the Cut 0 entry guard (`M_ptr[0]`, `gather_index_ptr[2j..2j+1]`,
`expert_index_ptr[j]`). Every address in this set is a read-only GEMM input cell. -/
def gemmCut0GuardAddrs (r j : Fin 2) : Set Addr :=
  {mCell r.val, gatherCell r.val (2 * j.val), gatherCell r.val (2 * j.val + 1), expertCell r.val j.val}

theorem gemmCut0GuardAddrs_subset_input (r j : Fin 2) :
    gemmCut0GuardAddrs r j ⊆ {q : Addr | IsGemmInputAddr q} := by
  intro q hq
  simp only [gemmCut0GuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with rfl | rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr (Or.inl rfl))

/-- Effective `keep` flag for `compiledGemmLaunchMode`: release-only control uses the nonpersistent
body (`keep = false`). -/
def effKeep (keep relOnly : Bool) : Bool := keep && !relOnly

/-- Counter site group emitted at Cut 0 under `relOnly`. -/
def gProdCounterMode (relOnly : Bool) (r : Fin 2) : SiteGroup :=
  if relOnly then gProdCounterRelOnly r else gProdCounter r

/-- Compiled cursor for `GemmProdPC` under `(keep, relOnly)`. -/
def gemmCursorOfMode (keep relOnly : Bool) (cfg : D4GemmConfig) (r : Fin 2) : GemmProdPC → Cursor
  | .counter => if relOnly then (d4GemmProdRelOnlyBody cfg).start else (d4GemmProdBody keep cfg).start
  | .afterFirst => gemmAfterFirstCursor (effKeep keep relOnly) cfg r
  | .afterLast => gemmAfterLastCursor (effKeep keep relOnly) cfg r
  | .reset => gemmResetCursor (effKeep keep relOnly) cfg r

/-- Per-cut precondition for compiled GEMM producer `gemmProd r j`. -/
def GemmPcGuard (j : Fin 2) : GemmProdPC → BlockState → Prop
  | .counter, b => GemmCut0Ready j b
  | _, b => GemmProdGuard b

private theorem subView_regs (σ : DistState) {a : Agent} {c : Cta} (ha : a.cta? = some c) :
    (σ.subView a).regs = (σ.context a).regs := by
  cases a with
  | rank _ => cases ha
  | cta c' => cases ha; rfl
  | group c' g => cases ha; rfl
  | thread c' g t => cases ha; rfl

private theorem subView_undef (σ : DistState) {a : Agent} {c : Cta} (ha : a.cta? = some c) :
    (σ.subView a).undef = (σ.context a).undef := by
  cases a with
  | rank _ => cases ha
  | cta c' => cases ha; rfl
  | group c' g => cases ha; rfl
  | thread c' g t => cases ha; rfl

private theorem subView_numPids (σ : DistState) {a : Agent} {c : Cta} (ha : a.cta? = some c) :
    (σ.subView a).numPids = (σ.context a).numPids := by
  cases a with
  | rank _ => cases ha
  | cta c' => cases ha; rfl
  | group c' g => cases ha; rfl
  | thread c' g t => cases ha; rfl

private theorem view_setView_mem {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState) (b : BlockState) :
    ((σ.setView a b).view a).mem = b.mem := by
  rw [DistState.view_eq_subView, DistState.setView_eq_setSubView, DistState.subView_setSubView σ ha b]

private theorem view_setView_regs {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState) (b : BlockState) :
    ((σ.setView a b).view a).regs = b.regs := by
  rw [DistState.view_eq_subView, DistState.setView_eq_setSubView, DistState.subView_setSubView σ ha b]

private theorem view_setView_setReg {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState)
    (nm : String) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (σ.setView a ((σ.view a).setReg nm d sh v)).view a = (σ.view a).setReg nm d sh v := by
  rw [DistState.view_eq_subView, DistState.setView_eq_setSubView, DistState.subView_setSubView σ ha]
  have hp : ((σ.view a).setReg nm d sh v).pids = DistState.programIds c.pid := by
    rw [DistState.view_eq_subView]; exact DistState.subView_pids σ ha
  have hu : ((σ.view a).setReg nm d sh v).undef = (σ.context a).undef := by
    rw [DistState.view_eq_subView]; exact subView_undef σ ha
  have hn : ((σ.view a).setReg nm d sh v).numPids = (σ.context a).numPids := by
    rw [DistState.view_eq_subView]; exact subView_numPids σ ha
  cases hx : (σ.view a).setReg nm d sh v
  rw [hx] at hp hu hn; dsimp only at hp hu hn
  rw [hp, hu, hn]

private theorem cell_setView_sameMem {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState)
    (b : BlockState) (hmem : b.mem = (σ.view a).mem) (q : Addr) :
    (σ.setView a b).cell q = σ.cell q := by
  rw [DistState.setView_eq_setSubView]
  by_cases hv : ViewName.Visible a q
  · rw [DistState.cell_setSubView_of_visible σ ha b q hv, hmem, DistState.view_eq_subView]
    exact DistState.subView_mem_visible σ ha q hv
  · exact DistState.cell_setSubView_of_not_visible σ a b q hv

private theorem local_red_some {args : LaunchArgs} {pc : Cursor} {rr}
    (hret : pc.returned = some rr) (hcta : args.agent.cta?.isSome = Bool.true) (σ : DistState) :
    ((agentProgramLocal args).segment pc).run σ =
        (pc.prepare args (σ.view args.agent)).bind (fun x =>
          ((pc.enter (σ.view args.agent)).bind fun entered =>
            some (σ.setView args.agent entered)).bind fun st =>
            (Segment.ofStmts args.agent x.evaluated.code).run st) ∧
      ((agentProgramLocal args).segment pc).reads σ =
        (match pc.prepare args (σ.view args.agent),
               (pc.enter (σ.view args.agent)).bind (fun entered => some (σ.setView args.agent entered)) with
         | some x, some st => (Segment.ofStmts args.agent x.evaluated.code).reads st
         | _, _ => ∅) ∧
      ((agentProgramLocal args).segment pc).writes σ =
        (match pc.prepare args (σ.view args.agent),
               (pc.enter (σ.view args.agent)).bind (fun entered => some (σ.setView args.agent entered)) with
         | some x, some st => (Segment.ofStmts args.agent x.evaluated.code).writes st
         | _, _ => ∅) ∧
      (agentProgramLocal args).next pc σ =
        match (pc.prepare args (σ.view args.agent)).bind (·.next) with
        | none => .finish
        | some (g, rest) =>
          .emitGroup (g.head.emission args.agent) (g.tail.map (·.emission args.agent)) (rest.resume g) := by
  rcases pc with ⟨w, _, _, _, _, _, _, ret⟩
  obtain rfl : ret = some rr := hret
  rcases args with ⟨agent⟩
  cases agent with
  | rank _ => cases hcta
  | cta _ => exact ⟨rfl, rfl, rfl, rfl⟩
  | group _ _ => exact ⟨rfl, rfl, rfl, rfl⟩
  | thread _ _ _ => exact ⟨rfl, rfl, rfl, rfl⟩

private theorem gemmProd_viewAddr_plain (r j : Fin 2) (reg : RegionName) (off : Nat)
    (h : IsGemmInputRegion reg ∨ reg = "input" ∨ reg = "counter" ∨ reg = "ready") :
    ViewName.address (gemmProd r j) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with h | rfl | rfl | rfl
  · rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> fin_cases r <;> fin_cases j <;> rfl
  · fin_cases r <;> fin_cases j <;> rfl
  · fin_cases r <;> fin_cases j <;> rfl
  · fin_cases r <;> fin_cases j <;> rfl

private theorem gemmProd_view_mem_global (r j : Fin 2) (reg : RegionName) (off : Nat) (σ : DistState)
    (h : IsGemmInputRegion reg ∨ reg = "input" ∨ reg = "counter" ∨ reg = "ready") :
    (σ.view (gemmProd r j)).mem reg off = σ.cell ⟨.global r.val, reg, off⟩ := by
  have hv : ViewName.Visible (gemmProd r j) ⟨.global r.val, reg, off⟩ :=
    ViewName.visible_global (gemmProd r j) r.val reg off
  have hn : ViewName.ofSpace (gemmProd r j) (.global r.val) reg = reg := by
    rcases h with (rfl | rfl | rfl | rfl | rfl | rfl) | rfl | rfl | rfl <;>
      fin_cases r <;> fin_cases j <;> rfl
  have hc := cell_view (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl σ ⟨.global r.val, reg, off⟩ hv
  rw [hn] at hc
  exact hc.symm

private theorem gemmCut0Ready_of_agree {r j : Fin 2} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (gemmCut0GuardAddrs r j) σ₁ σ₂)
    (hl : DistState.SameLocal (gemmProd r j) σ₁ σ₂) :
    GemmCut0Ready j (σ₁.view (gemmProd r j)) ↔ GemmCut0Ready j (σ₂.view (gemmProd r j)) := by
  have hl' : { σ₁.view (gemmProd r j) with mem := (σ₂.view (gemmProd r j)).mem } =
      σ₂.view (gemmProd r j) := hl
  have hp : (σ₁.view (gemmProd r j)).pids = (σ₂.view (gemmProd r j)).pids := by
    simpa using congrArg BlockState.pids hl'
  have hM : (σ₁.view (gemmProd r j)).mem "M_ptr" 0 = (σ₂.view (gemmProd r j)).mem "M_ptr" 0 := by
    rw [gemmProd_view_mem_global r j "M_ptr" 0 σ₁ (Or.inl (Or.inl rfl)),
        gemmProd_view_mem_global r j "M_ptr" 0 σ₂ (Or.inl (Or.inl rfl))]
    exact hag (mCell r.val) (by simp [gemmCut0GuardAddrs])
  have hG0 : (σ₁.view (gemmProd r j)).mem "gather_index_ptr" (2 * j.val) =
      (σ₂.view (gemmProd r j)).mem "gather_index_ptr" (2 * j.val) := by
    rw [gemmProd_view_mem_global r j "gather_index_ptr" _ σ₁ (Or.inl (Or.inr (Or.inl rfl))),
        gemmProd_view_mem_global r j "gather_index_ptr" _ σ₂ (Or.inl (Or.inr (Or.inl rfl)))]
    exact hag (gatherCell r.val (2 * j.val)) (by simp [gemmCut0GuardAddrs])
  have hG1 : (σ₁.view (gemmProd r j)).mem "gather_index_ptr" (2 * j.val + 1) =
      (σ₂.view (gemmProd r j)).mem "gather_index_ptr" (2 * j.val + 1) := by
    rw [gemmProd_view_mem_global r j "gather_index_ptr" _ σ₁ (Or.inl (Or.inr (Or.inl rfl))),
        gemmProd_view_mem_global r j "gather_index_ptr" _ σ₂ (Or.inl (Or.inr (Or.inl rfl)))]
    exact hag (gatherCell r.val (2 * j.val + 1)) (by simp [gemmCut0GuardAddrs])
  have hE : (σ₁.view (gemmProd r j)).mem "expert_index_ptr" j.val =
      (σ₂.view (gemmProd r j)).mem "expert_index_ptr" j.val := by
    rw [gemmProd_view_mem_global r j "expert_index_ptr" _ σ₁ (Or.inl (Or.inr (Or.inr (Or.inl rfl)))),
        gemmProd_view_mem_global r j "expert_index_ptr" _ σ₂ (Or.inl (Or.inr (Or.inr (Or.inl rfl))))]
    exact hag (expertCell r.val j.val) (by simp [gemmCut0GuardAddrs])
  have hGi : ∀ i : Fin 2, (σ₁.view (gemmProd r j)).mem "gather_index_ptr" (2 * j.val + i.val) =
      (σ₂.view (gemmProd r j)).mem "gather_index_ptr" (2 * j.val + i.val) := by
    intro i; fin_cases i; simpa using hG0; exact hG1
  simp only [GemmCut0Ready, i32MemVal, BlockState.readMemValue, BlockState.readMemAs,
    BlockState.readMemTyped, hp, hM, hGi, hE]

/-- State obtained by entering Cut 1 (`afterFirst`/`afterLast`) with returned atomic old value `v`. -/
private def gemmProdEntered (r j : Fin 2) (v : Int) (σ : DistState) : DistState :=
  σ.setView (gemmProd r j)
    ((σ.view (gemmProd r j)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v))

private theorem gemm_enter_afterFirst (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) (b : BlockState) :
    (gemmAfterFirstCursor keep cfg r).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) := by
  cases keep <;> fin_cases r <;> rfl

private theorem gemm_enter_afterLast (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) (b : BlockState) :
    (gemmAfterLastCursor keep cfg r).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) := by
  cases keep <;> fin_cases r <;> rfl

private theorem gemm_returned_counter (keep relOnly : Bool) (cfg : D4GemmConfig) (r : Fin 2) :
    (gemmCursorOfMode keep relOnly cfg r .counter).returned = none := by
  cases relOnly <;> cases keep <;> rfl

private theorem gemm_returned_reset (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) :
    (gemmResetCursor keep cfg r).returned = none := by
  cases keep <;> fin_cases r <;> rfl

private theorem gemmProd_seg_counter_eq (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hready : GemmCut0Ready j (σ.view (gemmProd r j))) :
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmCursorOfMode keep relOnly cfg r .counter)).run σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).run σ ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmCursorOfMode keep relOnly cfg r .counter)).reads σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).reads σ ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmCursorOfMode keep relOnly cfg r .counter)).writes σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).writes σ ∧
    (agentProgramLocal (gemmProdArgs r j)).next (gemmCursorOfMode keep relOnly cfg r .counter) σ =
      .emitGroup ((gProdCounterMode relOnly r).head.emission (gemmProd r j)) []
        ((gemmAfterCounterCursor (effKeep keep relOnly) cfg).resume (gProdCounterMode relOnly r)) := by
  have hprep : ∃ cut,
      (gemmCursorOfMode keep relOnly cfg r .counter).prepare (gemmProdArgs r j) (σ.view (gemmProd r j)) = some cut ∧
      cut.evaluated.code = gemmCut0Code (effKeep keep relOnly) cfg ∧
      cut.next = some (gProdCounterMode relOnly r, gemmAfterCounterCursor (effKeep keep relOnly) cfg) := by
    cases relOnly
    · simpa [gemmCursorOfMode, effKeep, gProdCounterMode] using gemmProd_cut0_prepare keep cfg r j _ hready
    · simpa [gemmCursorOfMode, effKeep, gProdCounterMode] using gemmRelOnly_cut0_prepare cfg r j _ hready
  obtain ⟨cut, hp, hc, hnx⟩ := hprep
  have hret := gemm_returned_counter keep relOnly cfg r
  have hred := local_red (args := gemmProdArgs r j) (pc := gemmCursorOfMode keep relOnly cfg r .counter) hret rfl σ
  have ha : (gemmProdArgs r j).agent = gemmProd r j := rfl
  rw [hred.1, hred.2.1, hred.2.2.1, hred.2.2.2, ha, hp]
  cases relOnly <;>
    simp [hc, hnx, gProdCounterMode, gProdCounter, gProdCounterRelOnly]

private theorem gemmProd_seg_afterFirst_eq (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hg : GemmProdGuard (σ.view (gemmProd r j))) :
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmAfterFirstCursor keep cfg r)).run σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode keep cfg)).run (gemmProdEntered r j 0 σ) ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmAfterFirstCursor keep cfg r)).reads σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode keep cfg)).reads (gemmProdEntered r j 0 σ) ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmAfterFirstCursor keep cfg r)).writes σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode keep cfg)).writes (gemmProdEntered r j 0 σ) ∧
    (agentProgramLocal (gemmProdArgs r j)).next (gemmAfterFirstCursor keep cfg r) σ = .finish := by
  obtain ⟨cut, hp, hc, hnx⟩ := gemmProd_cut1_first_prepare keep cfg r j (σ.view (gemmProd r j)) hg
  change (gemmAfterFirstCursor keep cfg r).prepare (gemmProdArgs r j) (σ.view (gemmProd r j)) = some cut at hp
  have hent := gemm_enter_afterFirst keep cfg r (σ.view (gemmProd r j))
  have hret : ∃ rr, (gemmAfterFirstCursor keep cfg r).returned = some rr := by
    cases keep <;> fin_cases r <;> exact ⟨_, rfl⟩
  obtain ⟨rr, hrr⟩ := hret
  have hred := local_red_some (args := gemmProdArgs r j) (pc := gemmAfterFirstCursor keep cfg r) hrr rfl σ
  have ha : (gemmProdArgs r j).agent = gemmProd r j := rfl
  rw [hred.1, hred.2.1, hred.2.2.1, hred.2.2.2, ha, hp, hent]
  simp only [Option.bind_some, hc, hnx, gemmProdEntered, and_self]

private theorem gemmProd_seg_afterLast_eq (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hg : GemmProdGuard (σ.view (gemmProd r j))) :
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmAfterLastCursor keep cfg r)).run σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut1LastCode keep cfg)).run (gemmProdEntered r j 1 σ) ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmAfterLastCursor keep cfg r)).reads σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut1LastCode keep cfg)).reads (gemmProdEntered r j 1 σ) ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmAfterLastCursor keep cfg r)).writes σ =
      (Segment.ofStmts (gemmProd r j) (gemmCut1LastCode keep cfg)).writes (gemmProdEntered r j 1 σ) ∧
    (agentProgramLocal (gemmProdArgs r j)).next (gemmAfterLastCursor keep cfg r) σ =
      .emitGroup ((gProdReady keep r).head.emission (gemmProd r j)) []
        ((gemmAfterReadyCursor keep cfg).resume (gProdReady keep r)) := by
  obtain ⟨cut, hp, hc, hnx⟩ := gemmProd_cut1_last_prepare keep cfg r j (σ.view (gemmProd r j)) hg
  change (gemmAfterLastCursor keep cfg r).prepare (gemmProdArgs r j) (σ.view (gemmProd r j)) = some cut at hp
  have hent := gemm_enter_afterLast keep cfg r (σ.view (gemmProd r j))
  have hret : ∃ rr, (gemmAfterLastCursor keep cfg r).returned = some rr := by
    cases keep <;> fin_cases r <;> exact ⟨_, rfl⟩
  obtain ⟨rr, hrr⟩ := hret
  have hred := local_red_some (args := gemmProdArgs r j) (pc := gemmAfterLastCursor keep cfg r) hrr rfl σ
  have ha : (gemmProdArgs r j).agent = gemmProd r j := rfl
  rw [hred.1, hred.2.1, hred.2.2.1, hred.2.2.2, ha, hp, hent]
  simp only [Option.bind_some, hc, hnx, gemmProdEntered, and_self]
  cases keep <;> simp [gProdReady]

private theorem gemmProd_seg_reset_eq (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hg : GemmProdGuard (σ.view (gemmProd r j))) :
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmResetCursor keep cfg r)).run σ =
      (Segment.ofStmts (gemmProd r j) (gemmResetStmts keep cfg)).run σ ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmResetCursor keep cfg r)).reads σ =
      (Segment.ofStmts (gemmProd r j) (gemmResetStmts keep cfg)).reads σ ∧
    ((agentProgramLocal (gemmProdArgs r j)).segment (gemmResetCursor keep cfg r)).writes σ =
      (Segment.ofStmts (gemmProd r j) (gemmResetStmts keep cfg)).writes σ ∧
    (agentProgramLocal (gemmProdArgs r j)).next (gemmResetCursor keep cfg r) σ = .finish := by
  obtain ⟨cut, hp, hc, hnx⟩ := gemmProd_cut2_reset_prepare keep cfg r j (σ.view (gemmProd r j)) hg
  change (gemmResetCursor keep cfg r).prepare (gemmProdArgs r j) (σ.view (gemmProd r j)) = some cut at hp
  have hret := gemm_returned_reset keep cfg r
  have hred := local_red (args := gemmProdArgs r j) (pc := gemmResetCursor keep cfg r) hret rfl σ
  have ha : (gemmProdArgs r j).agent = gemmProd r j := rfl
  rw [hred.1, hred.2.1, hred.2.2.1, hred.2.2.2, ha, hp]
  simp only [Option.bind_some, hc, hnx, and_self]

private def gemmCounterCont (vs : List (Option MemCell)) : GemmProdPC :=
  match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst

private def mapGemmProdNext (pc : GemmProdPC) : Next Cursor → Next GemmProdPC
  | .finish => .finish
  | .emitGroup h t _ =>
    match pc with
    | .counter => .emitGroup h t gemmCounterCont
    | .afterLast => .emitGroup h t (fun _ => .reset)
    | .afterFirst | .reset => .finish

open Classical in
/-- Guarded `agentProgramLocal`-backed compiled GEMM producer program parameterized by `(keep, relOnly)`:
- `keep = false, relOnly = false`: repaired nonpersistent `d4GemmProdBody false cfg` (`scope="gpu"`, `acq_rel`);
- `keep = true, relOnly = false`: repaired persistent `d4GemmProdBody true cfg` (`scope="sys"`, `other=0.0`, `acq_rel`);
- `keep = false, relOnly = true`: pinned release-only `d4GemmProdRelOnlyBody cfg` (`semantic="release"`). -/
def gemmProdProgramMode (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2) :
    AgentProgram GemmProdPC where
  segment pc :=
    let base := (agentProgramLocal (gemmProdArgs r j)).segment (gemmCursorOfMode keep relOnly cfg r pc)
    match pc with
    | .counter =>
      { agent := gemmProd r j
        run := fun σ => if GemmCut0Ready j (σ.view (gemmProd r j)) then base.run σ else none
        reads := fun σ =>
          if GemmCut0Ready j (σ.view (gemmProd r j)) then
            base.reads σ ∪ gemmCut0GuardAddrs r j
          else gemmCut0GuardAddrs r j
        writes := fun σ => if GemmCut0Ready j (σ.view (gemmProd r j)) then base.writes σ else ∅ }
    | _ =>
      { agent := gemmProd r j
        run := fun σ => if GemmProdGuard (σ.view (gemmProd r j)) then base.run σ else none
        reads := fun σ => if GemmProdGuard (σ.view (gemmProd r j)) then base.reads σ else ∅
        writes := fun σ => if GemmProdGuard (σ.view (gemmProd r j)) then base.writes σ else ∅ }
  next pc σ :=
    if GemmPcGuard j pc (σ.view (gemmProd r j)) then
      mapGemmProdNext pc ((agentProgramLocal (gemmProdArgs r j)).next
        (gemmCursorOfMode keep relOnly cfg r pc) σ)
    else .finish

/-- Repaired compiled GEMM producer program (`d4GemmProdBody keep cfg`). -/
abbrev gemmProdProgram (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2) : AgentProgram GemmProdPC :=
  gemmProdProgramMode keep Bool.false cfg r j

theorem gemmProdProgramMode_next_of_guard (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (pc : GemmProdPC) (σ : DistState) (hg : GemmPcGuard j pc (σ.view (gemmProd r j))) :
    (gemmProdProgramMode keep relOnly cfg r j).next pc σ =
      match pc with
      | .counter => .emitGroup ((gProdCounterMode relOnly r).head.emission (gemmProd r j)) []
          (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
      | .afterFirst => .finish
      | .afterLast => .emitGroup ((gProdReady (effKeep keep relOnly) r).head.emission (gemmProd r j)) [] (fun _ => .reset)
      | .reset => .finish := by
  cases pc with
  | counter =>
    have h := gemmProd_seg_counter_eq keep relOnly cfg r j σ hg
    simp only [gemmProdProgramMode]; rw [if_pos hg, h.2.2.2]; rfl
  | afterFirst =>
    have h := gemmProd_seg_afterFirst_eq (effKeep keep relOnly) cfg r j σ hg
    simp only [gemmProdProgramMode, gemmCursorOfMode]; rw [if_pos hg, h.2.2.2]; rfl
  | afterLast =>
    have h := gemmProd_seg_afterLast_eq (effKeep keep relOnly) cfg r j σ hg
    simp only [gemmProdProgramMode, gemmCursorOfMode]; rw [if_pos hg, h.2.2.2]; rfl
  | reset =>
    have h := gemmProd_seg_reset_eq (effKeep keep relOnly) cfg r j σ hg
    simp only [gemmProdProgramMode, gemmCursorOfMode]; rw [if_pos hg, h.2.2.2]; rfl

theorem gemmProdProgramMode_nextLocal (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2) :
    (gemmProdProgramMode keep relOnly cfg r j).NextLocal := by
  intro pc σ₁ σ₂ hag hloc
  cases pc with
  | counter =>
    have hsub : gemmCut0GuardAddrs r j ⊆ ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).reads σ₁ := by
      intro q hq
      simp only [gemmProdProgramMode]
      split_ifs <;> simp [hq]
    have hagG : DistState.AgreesOn (gemmCut0GuardAddrs r j) σ₁ σ₂ := fun q hq => hag q (hsub hq)
    have hiff := gemmCut0Ready_of_agree hagG hloc
    by_cases g1 : GemmCut0Ready j (σ₁.view (gemmProd r j))
    · have g2 := hiff.mp g1
      rw [gemmProdProgramMode_next_of_guard keep relOnly cfg r j .counter σ₁ g1,
          gemmProdProgramMode_next_of_guard keep relOnly cfg r j .counter σ₂ g2]
    · have g2 : ¬ GemmCut0Ready j (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, g1, g2]
  | afterFirst =>
    have hiff := gemmProdGuard_of_sameLocal hloc
    by_cases g1 : GemmProdGuard (σ₁.view (gemmProd r j))
    · have g2 := hiff.mp g1
      rw [gemmProdProgramMode_next_of_guard keep relOnly cfg r j .afterFirst σ₁ g1,
          gemmProdProgramMode_next_of_guard keep relOnly cfg r j .afterFirst σ₂ g2]
    · have g2 : ¬ GemmProdGuard (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, g1, g2]
  | afterLast =>
    have hiff := gemmProdGuard_of_sameLocal hloc
    by_cases g1 : GemmProdGuard (σ₁.view (gemmProd r j))
    · have g2 := hiff.mp g1
      rw [gemmProdProgramMode_next_of_guard keep relOnly cfg r j .afterLast σ₁ g1,
          gemmProdProgramMode_next_of_guard keep relOnly cfg r j .afterLast σ₂ g2]
    · have g2 : ¬ GemmProdGuard (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, g1, g2]
  | reset =>
    have hiff := gemmProdGuard_of_sameLocal hloc
    by_cases g1 : GemmProdGuard (σ₁.view (gemmProd r j))
    · have g2 := hiff.mp g1
      rw [gemmProdProgramMode_next_of_guard keep relOnly cfg r j .reset σ₁ g1,
          gemmProdProgramMode_next_of_guard keep relOnly cfg r j .reset σ₂ g2]
    · have g2 : ¬ GemmProdGuard (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
      simp [gemmProdProgramMode, GemmPcGuard, g1, g2]

private theorem gemmProdEntered_cell (r j : Fin 2) (v : Int) (σ : DistState) (q : Addr) :
    (gemmProdEntered r j v σ).cell q = σ.cell q := by
  unfold gemmProdEntered
  exact cell_setView_sameMem (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl σ _ rfl q

private theorem gemmProdEntered_sameLocal {r j : Fin 2} {v : Int} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (gemmProd r j) σ₁ σ₂) :
    DistState.SameLocal (gemmProd r j) (gemmProdEntered r j v σ₁) (gemmProdEntered r j v σ₂) := by
  have hl' : { σ₁.view (gemmProd r j) with mem := (σ₂.view (gemmProd r j)).mem } = σ₂.view (gemmProd r j) := hl
  have h1 : (gemmProdEntered r j v σ₁).view (gemmProd r j) =
      (σ₁.view (gemmProd r j)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    view_setView_setReg (c := ⟨r.val, [j.val]⟩) rfl σ₁ _ _ _ _
  have h2 : (gemmProdEntered r j v σ₂).view (gemmProd r j) =
      (σ₂.view (gemmProd r j)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    view_setView_setReg (c := ⟨r.val, [j.val]⟩) rfl σ₂ _ _ _ _
  change { (gemmProdEntered r j v σ₁).view (gemmProd r j) with mem := ((gemmProdEntered r j v σ₂).view (gemmProd r j)).mem } =
    (gemmProdEntered r j v σ₂).view (gemmProd r j)
  rw [h1, h2]
  have hregs : (σ₁.view (gemmProd r j)).regs = (σ₂.view (gemmProd r j)).regs := by simpa using congrArg BlockState.regs hl'
  have hpids : (σ₁.view (gemmProd r j)).pids = (σ₂.view (gemmProd r j)).pids := by simpa using congrArg BlockState.pids hl'
  have hundef : (σ₁.view (gemmProd r j)).undef = (σ₂.view (gemmProd r j)).undef := by simpa using congrArg BlockState.undef hl'
  have hnp : (σ₁.view (gemmProd r j)).numPids = (σ₂.view (gemmProd r j)).numPids := by simpa using congrArg BlockState.numPids hl'
  cases hx : σ₁.view (gemmProd r j); cases hy : σ₂.view (gemmProd r j)
  rw [hx, hy] at hregs hpids hundef hnp; dsimp only at hregs hpids hundef hnp
  subst hregs hpids hundef hnp; rfl

private theorem sameLocal_refl (a : Agent) (σ : DistState) : DistState.SameLocal a σ σ := by
  show { σ.view a with mem := (σ.view a).mem } = σ.view a
  cases σ.view a; rfl

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState} (h : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₂ σ₁ := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := h
  show { σ₂.view a with mem := (σ₁.view a).mem } = σ₁.view a
  have hregs : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  have hpids : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl'
  have hundef : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl'
  have hnp : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl'
  cases hx : σ₁.view a; cases hy : σ₂.view a
  rw [hx, hy] at hregs hpids hundef hnp; dsimp only at hregs hpids hundef hnp
  subst hregs hpids hundef hnp; rfl

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal a σ₁ σ₂) (h23 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  have hl1 : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := h12
  have hl2 : { σ₂.view a with mem := (σ₃.view a).mem } = σ₃.view a := h23
  show { σ₁.view a with mem := (σ₃.view a).mem } = σ₃.view a
  have hregs : (σ₁.view a).regs = (σ₃.view a).regs :=
    (by simpa using congrArg BlockState.regs hl1 : (σ₁.view a).regs = (σ₂.view a).regs).trans
      (by simpa using congrArg BlockState.regs hl2)
  have hpids : (σ₁.view a).pids = (σ₃.view a).pids :=
    (by simpa using congrArg BlockState.pids hl1 : (σ₁.view a).pids = (σ₂.view a).pids).trans
      (by simpa using congrArg BlockState.pids hl2)
  have hundef : (σ₁.view a).undef = (σ₃.view a).undef :=
    (by simpa using congrArg BlockState.undef hl1 : (σ₁.view a).undef = (σ₂.view a).undef).trans
      (by simpa using congrArg BlockState.undef hl2)
  have hnp : (σ₁.view a).numPids = (σ₃.view a).numPids :=
    (by simpa using congrArg BlockState.numPids hl1 : (σ₁.view a).numPids = (σ₂.view a).numPids).trans
      (by simpa using congrArg BlockState.numPids hl2)
  cases hx : σ₁.view a; cases hz : σ₃.view a
  rw [hx, hz] at hregs hpids hundef hnp; dsimp only at hregs hpids hundef hnp
  subst hregs hpids hundef hnp; rfl

private theorem sameLocal_of_context_eq {a : Agent} {σ₁ σ₂ : DistState}
    (hctx : σ₁.context a = σ₂.context a) : DistState.SameLocal a σ₁ σ₂ := by
  show { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a
  cases a with
  | rank _ => rfl
  | cta c =>
    rw [DistState.view_eq_subView, DistState.view_eq_subView]
    have hregs : (σ₁.subView (.cta c)).regs = (σ₂.subView (.cta c)).regs := by
      rw [subView_regs σ₁ (c := c) rfl, subView_regs σ₂ (c := c) rfl, hctx]
    have hpids : (σ₁.subView (.cta c)).pids = (σ₂.subView (.cta c)).pids := by
      rw [DistState.subView_pids _ rfl, DistState.subView_pids _ rfl]
    have hundef : (σ₁.subView (.cta c)).undef = (σ₂.subView (.cta c)).undef := by
      rw [subView_undef σ₁ (c := c) rfl, subView_undef σ₂ (c := c) rfl, hctx]
    have hnp : (σ₁.subView (.cta c)).numPids = (σ₂.subView (.cta c)).numPids := by
      rw [subView_numPids σ₁ (c := c) rfl, subView_numPids σ₂ (c := c) rfl, hctx]
    cases hx : σ₁.subView (.cta c); cases hy : σ₂.subView (.cta c)
    rw [hx, hy] at hregs hpids hundef hnp; dsimp only at hregs hpids hundef hnp
    subst hregs hpids hundef hnp; rfl
  | group c g =>
    rw [DistState.view_eq_subView, DistState.view_eq_subView]
    have hregs : (σ₁.subView (.group c g)).regs = (σ₂.subView (.group c g)).regs := by
      rw [subView_regs σ₁ (c := c) rfl, subView_regs σ₂ (c := c) rfl, hctx]
    have hpids : (σ₁.subView (.group c g)).pids = (σ₂.subView (.group c g)).pids := by
      rw [DistState.subView_pids _ rfl, DistState.subView_pids _ rfl]
    have hundef : (σ₁.subView (.group c g)).undef = (σ₂.subView (.group c g)).undef := by
      rw [subView_undef σ₁ (c := c) rfl, subView_undef σ₂ (c := c) rfl, hctx]
    have hnp : (σ₁.subView (.group c g)).numPids = (σ₂.subView (.group c g)).numPids := by
      rw [subView_numPids σ₁ (c := c) rfl, subView_numPids σ₂ (c := c) rfl, hctx]
    cases hx : σ₁.subView (.group c g); cases hy : σ₂.subView (.group c g)
    rw [hx, hy] at hregs hpids hundef hnp; dsimp only at hregs hpids hundef hnp
    subst hregs hpids hundef hnp; rfl
  | thread c g t =>
    rw [DistState.view_eq_subView, DistState.view_eq_subView]
    have hregs : (σ₁.subView (.thread c g t)).regs = (σ₂.subView (.thread c g t)).regs := by
      rw [subView_regs σ₁ (c := c) rfl, subView_regs σ₂ (c := c) rfl, hctx]
    have hpids : (σ₁.subView (.thread c g t)).pids = (σ₂.subView (.thread c g t)).pids := by
      rw [DistState.subView_pids _ rfl, DistState.subView_pids _ rfl]
    have hundef : (σ₁.subView (.thread c g t)).undef = (σ₂.subView (.thread c g t)).undef := by
      rw [subView_undef σ₁ (c := c) rfl, subView_undef σ₂ (c := c) rfl, hctx]
    have hnp : (σ₁.subView (.thread c g t)).numPids = (σ₂.subView (.thread c g t)).numPids := by
      rw [subView_numPids σ₁ (c := c) rfl, subView_numPids σ₂ (c := c) rfl, hctx]
    cases hx : σ₁.subView (.thread c g t); cases hy : σ₂.subView (.thread c g t)
    rw [hx, hy] at hregs hpids hundef hnp; dsimp only at hregs hpids hundef hnp
    subst hregs hpids hundef hnp; rfl

private theorem sameLocal_setView_ne (σ : DistState) {a t : Agent} (ht : t ≠ a) (b : BlockState) :
    DistState.SameLocal t σ (σ.setView a b) := by
  apply sameLocal_of_context_eq
  rw [DistState.setView_eq_setSubView]
  exact (DistState.context_setSubView_ne σ ht b).symm

private theorem gemmProdEntered_setView_self (r j : Fin 2) (v : Int) (σ : DistState) (b : BlockState) :
    (gemmProdEntered r j v σ).setView (gemmProd r j) b = σ.setView (gemmProd r j) b := by
  have hc : (gemmProd r j).cta? = some ⟨r.val, [j.val]⟩ := rfl
  have hcell : ((gemmProdEntered r j v σ).setView (gemmProd r j) b).cell = (σ.setView (gemmProd r j) b).cell := by
    funext q
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hv : ViewName.Visible (gemmProd r j) q
    · rw [DistState.cell_setSubView_of_visible _ hc b q hv, DistState.cell_setSubView_of_visible _ hc b q hv]
    · rw [DistState.cell_setSubView_of_not_visible _ _ b q hv, DistState.cell_setSubView_of_not_visible _ _ b q hv]
      exact gemmProdEntered_cell r j v σ q
  have hctx : ((gemmProdEntered r j v σ).setView (gemmProd r j) b).context = (σ.setView (gemmProd r j) b).context := by
    funext a
    by_cases ha : a = gemmProd r j
    · subst ha
      have h1 : (((gemmProdEntered r j v σ).setView (gemmProd r j) b).view (gemmProd r j)) =
          { b with pids := DistState.programIds [j.val], undef := (σ.context (gemmProd r j)).undef, numPids := (σ.context (gemmProd r j)).numPids } := by
        rw [DistState.view_eq_subView, DistState.setView_eq_setSubView, DistState.subView_setSubView _ hc b]
        have hu : ((gemmProdEntered r j v σ).context (gemmProd r j)).undef = (σ.context (gemmProd r j)).undef := by
          have hv := view_setView_setReg hc σ "__triton_dist_site0_result" .int [] (Tile.scalar v)
          have h := congrArg BlockState.undef hv
          change ((gemmProdEntered r j v σ).view (gemmProd r j)).undef = (σ.view (gemmProd r j)).undef at h
          rw [DistState.view_eq_subView, subView_undef _ hc, DistState.view_eq_subView, subView_undef _ hc] at h
          exact h
        have hn : ((gemmProdEntered r j v σ).context (gemmProd r j)).numPids = (σ.context (gemmProd r j)).numPids := by
          have hv := view_setView_setReg hc σ "__triton_dist_site0_result" .int [] (Tile.scalar v)
          have h := congrArg BlockState.numPids hv
          change ((gemmProdEntered r j v σ).view (gemmProd r j)).numPids = (σ.view (gemmProd r j)).numPids at h
          rw [DistState.view_eq_subView, subView_numPids _ hc, DistState.view_eq_subView, subView_numPids _ hc] at h
          exact h
        rw [hu, hn]
      have h2 : ((σ.setView (gemmProd r j) b).view (gemmProd r j)) =
          { b with pids := DistState.programIds [j.val], undef := (σ.context (gemmProd r j)).undef, numPids := (σ.context (gemmProd r j)).numPids } := by
        rw [DistState.view_eq_subView, DistState.setView_eq_setSubView, DistState.subView_setSubView _ hc b]
      have heq := h1.trans h2.symm
      cases c1 : ((gemmProdEntered r j v σ).setView (gemmProd r j) b).context (gemmProd r j)
      cases c2 : (σ.setView (gemmProd r j) b).context (gemmProd r j)
      have hr := congrArg BlockState.regs heq
      have hu := congrArg BlockState.undef heq
      have hn := congrArg BlockState.numPids heq
      rw [DistState.view_eq_subView, DistState.view_eq_subView, subView_regs _ hc, subView_regs _ hc, c1, c2] at hr
      rw [DistState.view_eq_subView, DistState.view_eq_subView, subView_undef _ hc, subView_undef _ hc, c1, c2] at hu
      rw [DistState.view_eq_subView, DistState.view_eq_subView, subView_numPids _ hc, subView_numPids _ hc, c1, c2] at hn
      dsimp only at hr hu hn; subst hr hu hn; rfl
    · rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
          DistState.context_setSubView_ne _ ha b, DistState.context_setSubView_ne _ ha b]
      unfold gemmProdEntered
      rw [DistState.setView_eq_setSubView]
      exact DistState.context_setSubView_ne _ ha _
  have hnr : ((gemmProdEntered r j v σ).setView (gemmProd r j) b).numRanks = (σ.setView (gemmProd r j) b).numRanks := rfl
  cases s1 : (gemmProdEntered r j v σ).setView (gemmProd r j) b
  cases s2 : σ.setView (gemmProd r j) b
  rw [s1, s2] at hcell hctx hnr; dsimp only at hcell hctx hnr
  subst hcell hctx hnr; rfl

private theorem gemmProdEntered_confined {r j : Fin 2} {v : Int} {σ σ' : DistState}
    (h : (∃ b, σ' = (gemmProdEntered r j v σ).setView (gemmProd r j) b) ∧
      ∀ a : Agent, ¬ a.within (gemmProd r j) → ¬ (gemmProd r j).within a →
        DistState.SameLocal a (gemmProdEntered r j v σ) σ') :
    (∃ b, σ' = σ.setView (gemmProd r j) b) ∧
      ∀ a : Agent, ¬ a.within (gemmProd r j) → ¬ (gemmProd r j).within a →
        DistState.SameLocal a σ σ' := by
  obtain ⟨⟨b, rfl⟩, hloc⟩ := h
  refine ⟨⟨b, gemmProdEntered_setView_self r j v σ b⟩, fun a h1 h2 => ?_⟩
  have hne : a ≠ gemmProd r j := fun heq => h1 (heq ▸ within_refl _)
  rw [gemmProdEntered_setView_self r j v σ b]
  exact sameLocal_setView_ne σ hne b

theorem gemmProdProgramMode_footprintSound (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (pc : GemmProdPC) :
    ((gemmProdProgramMode keep relOnly cfg r j).segment pc).FootprintSound := by
  cases pc with
  | counter =>
    have hseg := Segment.ofStmts_footprintSound_of_cta (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl
      (gemmCut0Code (effKeep keep relOnly) cfg)
    constructor
    · intro σ σ' hrun q hq
      simp only [gemmProdProgramMode] at hrun hq
      split_ifs at hrun with g
      have hcut := gemmProd_seg_counter_eq keep relOnly cfg r j σ g
      rw [hcut.1] at hrun
      simp only [if_pos g, hcut.2.2.1] at hq
      exact hseg.frame σ σ' hrun q hq
    · intro σ σ' hrun
      simp only [gemmProdProgramMode] at hrun
      split_ifs at hrun with g
      have hcut := gemmProd_seg_counter_eq keep relOnly cfg r j σ g
      rw [hcut.1] at hrun
      exact hseg.confined σ σ' hrun
    · intro σ₁ σ₂ hag hloc
      have hsub : gemmCut0GuardAddrs r j ⊆ ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).reads σ₁ := by
        intro q hq; simp only [gemmProdProgramMode]; split_ifs <;> simp [hq]
      have hagG : DistState.AgreesOn (gemmCut0GuardAddrs r j) σ₁ σ₂ := fun q hq => hag q (hsub hq)
      have hiff := gemmCut0Ready_of_agree hagG hloc
      by_cases g1 : GemmCut0Ready j (σ₁.view (gemmProd r j))
      · have g2 := hiff.mp g1
        have h1 := gemmProd_seg_counter_eq keep relOnly cfg r j σ₁ g1
        have h2 := gemmProd_seg_counter_eq keep relOnly cfg r j σ₂ g2
        have hagR : DistState.AgreesOn ((Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).reads σ₁) σ₁ σ₂ :=
          fun q hq => hag q (by simp only [gemmProdProgramMode, if_pos g1, h1.2.1]; exact Or.inl hq)
        obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hagR hloc
        refine ⟨by simp only [gemmProdProgramMode, if_pos g1, if_pos g2, h1.2.1, h2.2.1, hr],
                by simp only [gemmProdProgramMode, if_pos g1, if_pos g2, h1.2.2.1, h2.2.2.1, hw], ?_⟩
        intro σ₁' hrun₁
        simp only [gemmProdProgramMode, if_pos g1, h1.1] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', by simp only [gemmProdProgramMode, if_pos g2, h2.1]; exact hrun₂,
          by simp only [gemmProdProgramMode, if_pos g1, h1.2.2.1]; exact hagW, hlocW⟩
      · have g2 : ¬ GemmCut0Ready j (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
        refine ⟨by simp [gemmProdProgramMode, g1, g2], by simp [gemmProdProgramMode, g1, g2], ?_⟩
        intro σ₁' hrun₁; simp [gemmProdProgramMode, g1] at hrun₁
  | afterFirst =>
    have hseg := Segment.ofStmts_footprintSound_of_cta (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl
      (gemmCut1FirstCode (effKeep keep relOnly) cfg)
    constructor
    · intro σ σ' hrun q hq
      simp only [gemmProdProgramMode, gemmCursorOfMode] at hrun hq
      split_ifs at hrun with g
      have hcut := gemmProd_seg_afterFirst_eq (effKeep keep relOnly) cfg r j σ g
      rw [hcut.1] at hrun; simp only [if_pos g, hcut.2.2.1] at hq
      exact (hseg.frame _ σ' hrun q hq).trans (gemmProdEntered_cell r j 0 σ q)
    · intro σ σ' hrun
      simp only [gemmProdProgramMode, gemmCursorOfMode] at hrun
      split_ifs at hrun with g
      have hcut := gemmProd_seg_afterFirst_eq (effKeep keep relOnly) cfg r j σ g
      rw [hcut.1] at hrun
      exact gemmProdEntered_confined (hseg.confined _ σ' hrun)
    · intro σ₁ σ₂ hag hloc
      dsimp only [gemmProdProgramMode] at hloc
      have hiff := gemmProdGuard_of_sameLocal hloc
      by_cases g1 : GemmProdGuard (σ₁.view (gemmProd r j))
      · have g2 := hiff.mp g1
        have h1 := gemmProd_seg_afterFirst_eq (effKeep keep relOnly) cfg r j σ₁ g1
        have h2 := gemmProd_seg_afterFirst_eq (effKeep keep relOnly) cfg r j σ₂ g2
        have hagR : DistState.AgreesOn ((Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode (effKeep keep relOnly) cfg)).reads (gemmProdEntered r j 0 σ₁))
            (gemmProdEntered r j 0 σ₁) (gemmProdEntered r j 0 σ₂) := fun q hq => by
          rw [gemmProdEntered_cell, gemmProdEntered_cell]
          exact hag q (by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.2.1]; exact hq)
        obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine _ _ hagR (gemmProdEntered_sameLocal hloc)
        refine ⟨by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, if_pos g2, h1.2.1, h2.2.1, hr],
                by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, if_pos g2, h1.2.2.1, h2.2.2.1, hw], ?_⟩
        intro σ₁' hrun₁
        simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.1] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g2, h2.1]; exact hrun₂,
          by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.2.2.1]; exact hagW, hlocW⟩
      · have g2 : ¬ GemmProdGuard (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
        refine ⟨by simp [gemmProdProgramMode, g1, g2], by simp [gemmProdProgramMode, g1, g2], ?_⟩
        intro σ₁' hrun₁; simp [gemmProdProgramMode, g1] at hrun₁
  | afterLast =>
    have hseg := Segment.ofStmts_footprintSound_of_cta (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl
      (gemmCut1LastCode (effKeep keep relOnly) cfg)
    constructor
    · intro σ σ' hrun q hq
      simp only [gemmProdProgramMode, gemmCursorOfMode] at hrun hq
      split_ifs at hrun with g
      have hcut := gemmProd_seg_afterLast_eq (effKeep keep relOnly) cfg r j σ g
      rw [hcut.1] at hrun; simp only [if_pos g, hcut.2.2.1] at hq
      exact (hseg.frame _ σ' hrun q hq).trans (gemmProdEntered_cell r j 1 σ q)
    · intro σ σ' hrun
      simp only [gemmProdProgramMode, gemmCursorOfMode] at hrun
      split_ifs at hrun with g
      have hcut := gemmProd_seg_afterLast_eq (effKeep keep relOnly) cfg r j σ g
      rw [hcut.1] at hrun
      exact gemmProdEntered_confined (hseg.confined _ σ' hrun)
    · intro σ₁ σ₂ hag hloc
      dsimp only [gemmProdProgramMode] at hloc
      have hiff := gemmProdGuard_of_sameLocal hloc
      by_cases g1 : GemmProdGuard (σ₁.view (gemmProd r j))
      · have g2 := hiff.mp g1
        have h1 := gemmProd_seg_afterLast_eq (effKeep keep relOnly) cfg r j σ₁ g1
        have h2 := gemmProd_seg_afterLast_eq (effKeep keep relOnly) cfg r j σ₂ g2
        have hagR : DistState.AgreesOn ((Segment.ofStmts (gemmProd r j) (gemmCut1LastCode (effKeep keep relOnly) cfg)).reads (gemmProdEntered r j 1 σ₁))
            (gemmProdEntered r j 1 σ₁) (gemmProdEntered r j 1 σ₂) := fun q hq => by
          rw [gemmProdEntered_cell, gemmProdEntered_cell]
          exact hag q (by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.2.1]; exact hq)
        obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine _ _ hagR (gemmProdEntered_sameLocal hloc)
        refine ⟨by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, if_pos g2, h1.2.1, h2.2.1, hr],
                by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, if_pos g2, h1.2.2.1, h2.2.2.1, hw], ?_⟩
        intro σ₁' hrun₁
        simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.1] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g2, h2.1]; exact hrun₂,
          by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.2.2.1]; exact hagW, hlocW⟩
      · have g2 : ¬ GemmProdGuard (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
        refine ⟨by simp [gemmProdProgramMode, g1, g2], by simp [gemmProdProgramMode, g1, g2], ?_⟩
        intro σ₁' hrun₁; simp [gemmProdProgramMode, g1] at hrun₁
  | reset =>
    have hseg := Segment.ofStmts_footprintSound_of_cta (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl
      (gemmResetStmts (effKeep keep relOnly) cfg)
    constructor
    · intro σ σ' hrun q hq
      simp only [gemmProdProgramMode, gemmCursorOfMode] at hrun hq
      split_ifs at hrun with g
      have hcut := gemmProd_seg_reset_eq (effKeep keep relOnly) cfg r j σ g
      rw [hcut.1] at hrun; simp only [if_pos g, hcut.2.2.1] at hq
      exact hseg.frame σ σ' hrun q hq
    · intro σ σ' hrun
      simp only [gemmProdProgramMode, gemmCursorOfMode] at hrun
      split_ifs at hrun with g
      have hcut := gemmProd_seg_reset_eq (effKeep keep relOnly) cfg r j σ g
      rw [hcut.1] at hrun
      exact hseg.confined σ σ' hrun
    · intro σ₁ σ₂ hag hloc
      dsimp only [gemmProdProgramMode] at hloc
      have hiff := gemmProdGuard_of_sameLocal hloc
      by_cases g1 : GemmProdGuard (σ₁.view (gemmProd r j))
      · have g2 := hiff.mp g1
        have h1 := gemmProd_seg_reset_eq (effKeep keep relOnly) cfg r j σ₁ g1
        have h2 := gemmProd_seg_reset_eq (effKeep keep relOnly) cfg r j σ₂ g2
        have hagR : DistState.AgreesOn ((Segment.ofStmts (gemmProd r j) (gemmResetStmts (effKeep keep relOnly) cfg)).reads σ₁) σ₁ σ₂ :=
          fun q hq => hag q (by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.2.1]; exact hq)
        obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hagR hloc
        refine ⟨by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, if_pos g2, h1.2.1, h2.2.1, hr],
                by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, if_pos g2, h1.2.2.1, h2.2.2.1, hw], ?_⟩
        intro σ₁' hrun₁
        simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.1] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g2, h2.1]; exact hrun₂,
          by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos g1, h1.2.2.1]; exact hagW, hlocW⟩
      · have g2 : ¬ GemmProdGuard (σ₂.view (gemmProd r j)) := fun h => g1 (hiff.mpr h)
        refine ⟨by simp [gemmProdProgramMode, g1, g2], by simp [gemmProdProgramMode, g1, g2], ?_⟩
        intro σ₁' hrun₁; simp [gemmProdProgramMode, g1] at hrun₁

/-! #### Unified Launch Definition (`compiledGemmLaunchMode`) -/

/-- Launched agents of the compiled GEMM + compiled A2A consumer launch. -/
inductive WhoG where
  | prod (r j : Fin 2)
  | cta (r : Fin 2)
  | lane (r t : Fin 2)
  deriving DecidableEq

def WhoG.agent : WhoG → Agent
  | .prod r j => gemmProd r j
  | .cta r => ctaAgent r
  | .lane r t => laneAgent r t

def whoG? : Agent → Option WhoG
  | .thread ⟨r, [j]⟩ 1 0 => if h : r < 2 ∧ j < 2 then some (.prod ⟨r, h.1⟩ ⟨j, h.2⟩) else none
  | .cta ⟨r, [0]⟩ => if h : r < 2 then some (.cta ⟨r, h⟩) else none
  | .thread ⟨r, [0]⟩ 0 t => if h : r < 2 ∧ t < 2 then some (.lane ⟨r, h.1⟩ ⟨t, h.2⟩) else none
  | _ => none

theorem whoG?_agent (w : WhoG) : whoG? w.agent = some w := by
  rcases w with ⟨⟨r, hr⟩, ⟨j, hj⟩⟩ | ⟨r, hr⟩ | ⟨⟨r, hr⟩, ⟨t, ht⟩⟩
  · simp [whoG?, WhoG.agent, gemmProd, hr, hj]
  · simp [whoG?, WhoG.agent, ctaAgent, hr]
  · simp [whoG?, WhoG.agent, laneAgent, hr, ht]

private theorem whoG?_prod (r j : Fin 2) : whoG? (gemmProd r j) = some (.prod r j) := whoG?_agent (.prod r j)
private theorem whoG?_cta (r : Fin 2) : whoG? (ctaAgent r) = some (.cta r) := whoG?_agent (.cta r)
private theorem whoG?_lane (r t : Fin 2) : whoG? (laneAgent r t) = some (.lane r t) := whoG?_agent (.lane r t)
private theorem launch_program_prod (keep : Bool) (w : CellWrites) (r j : Fin 2) :
    (launch keep w).program (prodAgent r j) = (stagesOf keep (.prod r j)).program := launch_program keep w (.prod r j)
private theorem launch_program_cta (keep : Bool) (w : CellWrites) (r : Fin 2) :
    (launch keep w).program (ctaAgent r) = (stagesOf keep (.cta r)).program := launch_program keep w (.cta r)
private theorem launch_program_lane (keep : Bool) (w : CellWrites) (r t : Fin 2) :
    (launch keep w).program (laneAgent r t) = (stagesOf keep (.lane r t)).program := launch_program keep w (.lane r t)

theorem eq_of_whoG? {a : Agent} {w : WhoG} (h : whoG? a = some w) : a = w.agent := by
  unfold whoG? at h
  split at h <;> (try split at h) <;> cases h <;> rfl

theorem WhoG.agent_inj {w₁ w₂ : WhoG} (h : w₁.agent = w₂.agent) : w₁ = w₂ := by
  have := whoG?_agent w₁; rw [h, whoG?_agent] at this; exact (Option.some.inj this).symm

def liftGemmProd (p : AgentProgram GemmProdPC) (a : Agent) : AgentProgram CompiledGemmPC where
  segment pc := match pc with
    | .inl gpc => p.segment gpc
    | .inr _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next pc σ := match pc with
    | .inl gpc => match p.next gpc σ with
      | .finish => .finish
      | .emitGroup h t fn => .emitGroup h t (fun vs => .inl (fn vs))
    | .inr _ => .finish

def liftGemmCons (q : AgentProgram A2AConsumerSound.PC) (a : Agent) : AgentProgram CompiledGemmPC where
  segment pc := match pc with
    | .inr cpc => q.segment cpc
    | .inl _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next pc σ := match pc with
    | .inr cpc => match q.next cpc σ with
      | .finish => .finish
      | .emitGroup h t fn => .emitGroup h t (fun vs => .inr (fn vs))
    | .inl _ => .finish

def idleCompiledGemm (a : Agent) : AgentProgram CompiledGemmPC where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

def startOfG : WhoG → CompiledGemmPC
  | .prod _ _ => .inl .counter
  | .cta _ => .inr (.cta .start)
  | .lane _ _ => .inr (.lane 0)

/-- Unified compiled D4 GEMM producer + compiled A2A consumer launch (`reach := .global`,
matching the signed `A2AConsumerSound.launch` and avoiding any new `.atomic .sys` ML1 site). -/
def compiledGemmLaunchMode (keep relOnly : Bool) (cfg : D4GemmConfig) (w : CellWrites) :
    Launch CompiledGemmPC where
  program a := match whoG? a with
    | some (.prod r j) => liftGemmProd (gemmProdProgramMode keep relOnly cfg r j) (gemmProd r j)
    | some (.cta r) => liftGemmCons ((stagesOf (effKeep keep relOnly) (.cta r)).program) (ctaAgent r)
    | some (.lane r t) => liftGemmCons ((stagesOf (effKeep keep relOnly) (.lane r t)).program) (laneAgent r t)
    | none => idleCompiledGemm a
  start a := (whoG? a).map startOfG
  symm := (consumerArgs 0).symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := A2AConsumerSound.roster
  cells := w

/-- Repaired compiled GEMM producer + compiled A2A consumer launch (`keep = false` nonpersistent,
`keep = true` persistent tile body with `other=0.0`). -/
abbrev compiledGemmLaunch (keep : Bool) (cfg : D4GemmConfig) (w : CellWrites) :
    Launch CompiledGemmPC :=
  compiledGemmLaunchMode keep Bool.false cfg w

/-- Unrepaired release-only `counter` compiled launch for Negative Control 3 (`SoundLaunch ∧ ¬ DRF`). -/
abbrev compiledGemmRelOnlyLaunch (cfg : D4GemmConfig) (w : CellWrites) :
    Launch CompiledGemmPC :=
  compiledGemmLaunchMode Bool.false Bool.true cfg w

/-! #### Unconditional `SoundLaunch` for `compiledGemmLaunchMode` -/

private def prodGrpMode (keep relOnly : Bool) (r j : Fin 2) : GemmProdPC → Option (Emission × List Emission)
  | .counter => some ((gProdCounterMode relOnly r).head.emission (gemmProd r j), [])
  | .afterLast => some ((gProdReady (effKeep keep relOnly) r).head.emission (gemmProd r j), [])
  | .afterFirst | .reset => none

private def prodContMode : GemmProdPC → List (Option MemCell) → GemmProdPC
  | .counter, vs => gemmCounterCont vs
  | .afterLast, _ => .reset
  | .afterFirst, _ => .afterFirst
  | .reset, _ => .reset

private def grpOfG (keep relOnly : Bool) : WhoG → CompiledGemmPC → Option (Emission × List Emission)
  | .prod r j, .inl gpc => prodGrpMode keep relOnly r j gpc
  | .cta r, .inr cpc => grpOf (effKeep keep relOnly) (.cta r) cpc
  | .lane r t, .inr cpc => grpOf (effKeep keep relOnly) (.lane r t) cpc
  | _, _ => none

private def contOfG (keep relOnly : Bool) : WhoG → CompiledGemmPC → List (Option MemCell) → CompiledGemmPC
  | .prod _ _, .inl gpc, vs => .inl (prodContMode gpc vs)
  | .cta r, .inr cpc, vs => .inr ((stagesOf (effKeep keep relOnly) (.cta r)).cont cpc vs)
  | .lane r t, .inr cpc, vs => .inr ((stagesOf (effKeep keep relOnly) (.lane r t)).cont cpc vs)
  | _, p, _ => p

private def arrOfG : WhoG → CompiledGemmPC → Counter → Nat
  | .prod _ _, _, _ => 0
  | .cta r, .inr cpc, c => arrOf (.cta r) cpc c
  | .lane r t, .inr cpc, c => arrOf (.lane r t) cpc c
  | _, _, _ => 0

private theorem prod_groupOk (keep relOnly : Bool) (r j : Fin 2) (gpc : GemmProdPC)
    {h : Emission} {t : List Emission} (hg : prodGrpMode keep relOnly r j gpc = some (h, t)) :
    GroupOk (gemmProd r j) (fun _ => 0) (fun _ => 0) h t := by
  cases gpc with
  | counter =>
    simp only [prodGrpMode, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    cases relOnly <;>
      exact GroupOk.single
        (eventOk_plain (by simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly, SiteEvent.emission, SiteEvent.event, Event.bump?])
                       (by simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly, SiteEvent.emission, SiteEvent.event]))
        (by simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly, SiteEvent.emission, SiteEvent.event])
        (plain_step (by simp [gProdCounterMode, gProdCounter, gProdCounterRelOnly, SiteEvent.emission, SiteEvent.event, Event.bump?]))
  | afterLast =>
    simp only [prodGrpMode, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    exact GroupOk.single
      (eventOk_plain (by simp [gProdReady, SiteEvent.emission, SiteEvent.event, Event.bump?])
                     (by simp [gProdReady, SiteEvent.emission, SiteEvent.event]))
      (by simp [gProdReady, SiteEvent.emission, SiteEvent.event])
      (plain_step (by simp [gProdReady, SiteEvent.emission, SiteEvent.event, Event.bump?]))
  | afterFirst | reset => simp [prodGrpMode] at hg

private theorem groupOfG_ok (keep relOnly : Bool) (x : WhoG) (p : CompiledGemmPC)
    {h : Emission} {t : List Emission} (hg : grpOfG keep relOnly x p = some (h, t))
    (vs : List (Option MemCell)) :
    GroupOk x.agent (arrOfG x p) (arrOfG x (contOfG keep relOnly x p vs)) h t := by
  cases x with
  | prod r j =>
    cases p with
    | inl gpc => exact prod_groupOk keep relOnly r j gpc hg
    | inr _ => simp [grpOfG] at hg
  | cta r =>
    cases p with
    | inl _ => simp [grpOfG] at hg
    | inr cpc => exact groupOf_ok (effKeep keep relOnly) (.cta r) cpc hg vs
  | lane r t' =>
    cases p with
    | inl _ => simp [grpOfG] at hg
    | inr cpc => exact groupOf_ok (effKeep keep relOnly) (.lane r t') cpc hg vs

private theorem nextG_emit (keep relOnly : Bool) (cfg : D4GemmConfig) (w : CellWrites)
    (x : WhoG) (p : CompiledGemmPC) (σ : DistState) {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → CompiledGemmPC}
    (hn : ((compiledGemmLaunchMode keep relOnly cfg w).program x.agent).next p σ = .emitGroup h t k) :
    grpOfG keep relOnly x p = some (h, t) ∧ k = contOfG keep relOnly x p := by
  cases x with
  | prod r j =>
    simp only [compiledGemmLaunchMode, whoG?_agent] at hn
    cases p with
    | inr _ => cases hn
    | inl gpc =>
      dsimp only [liftGemmProd] at hn
      by_cases g : GemmPcGuard j gpc (σ.view (gemmProd r j))
      · rw [gemmProdProgramMode_next_of_guard keep relOnly cfg r j gpc σ g] at hn
        cases gpc <;> simp only [Next.emitGroup.injEq, reduceCtorEq] at hn
        · obtain ⟨rfl, rfl, rfl⟩ := hn
          exact ⟨rfl, rfl⟩
        · obtain ⟨rfl, rfl, rfl⟩ := hn
          exact ⟨rfl, rfl⟩
      · have hfin : (gemmProdProgramMode keep relOnly cfg r j).next gpc σ = .finish := by
          simp [gemmProdProgramMode, g]
        rw [hfin] at hn; cases hn
  | cta r =>
    simp only [compiledGemmLaunchMode, whoG?_agent] at hn
    cases p with
    | inl _ => cases hn
    | inr cpc =>
      dsimp only [liftGemmCons] at hn
      cases hnext : (stagesOf (effKeep keep relOnly) (.cta r)).program.next cpc σ with
      | finish => rw [hnext] at hn; cases hn
      | emitGroup h' tl' k' =>
        rw [hnext] at hn
        simp only [Next.emitGroup.injEq] at hn
        obtain ⟨rfl, rfl, rfl⟩ := hn
        obtain ⟨hg, rfl⟩ := (stagesOf_good (effKeep keep relOnly) (.cta r)).next_emit hnext
        exact ⟨hg, rfl⟩
  | lane r t' =>
    simp only [compiledGemmLaunchMode, whoG?_agent] at hn
    cases p with
    | inl _ => cases hn
    | inr cpc =>
      dsimp only [liftGemmCons] at hn
      cases hnext : (stagesOf (effKeep keep relOnly) (.lane r t')).program.next cpc σ with
      | finish => rw [hnext] at hn; cases hn
      | emitGroup h' tl' k' =>
        rw [hnext] at hn
        simp only [Next.emitGroup.injEq] at hn
        obtain ⟨rfl, rfl, rfl⟩ := hn
        obtain ⟨hg, rfl⟩ := (stagesOf_good (effKeep keep relOnly) (.lane r t')).next_emit hnext
        exact ⟨hg, rfl⟩

/-- Unconditional run invariant for `compiledGemmLaunchMode` (analogous to `A2AConsumerSound.UInv`),
proving `nestedPath`, `uniqueThreadPath`, and `rosters` from any initial `DistState`. -/
private def UInvG (keep relOnly : Bool) (cfg : D4GemmConfig) (w : CellWrites)
    (s : Config CompiledGemmPC) : Prop :=
  (∀ x ∈ s.history, ∀ a, x.program? = some a → x.owner = a) ∧
  (∀ a, (s.pc a).isSome → ∃ x : WhoG, a = x.agent) ∧
  s.pending = [] ∧
  RosterDiscipline (compiledGemmLaunchMode keep relOnly cfg w) s.trace ∧
  ∀ x : WhoG, match s.pc x.agent with
    | some (.ready p) => ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOfG x p c
    | some (.waiting h t k) => ∃ p, grpOfG keep relOnly x p = some (h, t) ∧
        k = contOfG keep relOnly x p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOfG x p c
    | none => True

private theorem uinvG_init (keep relOnly : Bool) (cfg : D4GemmConfig) (w : CellWrites) (init : DistState) :
    UInvG keep relOnly cfg w ((compiledGemmLaunchMode keep relOnly cfg w).initial init) := by
  refine ⟨(fun x hx => by cases hx), ?_, rfl, (fun pre x post htr => by cases pre <;> simp [Launch.initial, Machine.trace] at htr), ?_⟩
  · intro a ha
    simp only [Launch.initial, compiledGemmLaunchMode] at ha
    cases h : whoG? a with
    | none => simp [h] at ha
    | some x => exact ⟨x, eq_of_whoG? h⟩
  · intro x
    simp only [Launch.initial, compiledGemmLaunchMode, whoG?_agent, Option.map_some]
    intro c hc
    cases x with
    | prod _ _ => rfl
    | cta r => simp [startOfG, arrOfG, arrOf, PC.cta?, ctaArr, Trace.arrivals, Machine.trace]
    | lane r t => simp [startOfG, arrOfG, arrOf, PC.lane?, laneArr, Trace.arrivals, Machine.trace]

private theorem uinvG_step {keep relOnly : Bool} {cfg : D4GemmConfig} {w : CellWrites}
    {s u : Config CompiledGemmPC} {ch : Choice}
    (hu : UInvG keep relOnly cfg w s) (st : step (compiledGemmLaunchMode keep relOnly cfg w) s ch u) :
    UInvG keep relOnly cfg w u := by
  obtain ⟨hown, hdom, hpend, hros, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, hax⟩ := hdom a (by rw [atPC]; rfl)
    subst hax
    have hx := harr x; rw [atPC] at hx
    have htr_seg : (s.history ++ [Occurrence.segment x.agent
          ((((compiledGemmLaunchMode keep relOnly cfg w).program x.agent).segment p).reads s.mem)
          ((((compiledGemmLaunchMode keep relOnly cfg w).program x.agent).segment p).writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    refine ⟨?_, ?_, hpend, by show RosterDiscipline _ ((s.history ++ _).filterMap Occurrence.event?); rw [htr_seg]; exact hros, ?_⟩
    · intro y hy b hb
      simp only [List.mem_append, List.mem_singleton] at hy
      rcases hy with hy | rfl
      · exact hown y hy b hb
      · cases hb; rfl
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · exact hdom b (by simpa [Function.update, hba] using hb)
    · intro y
      have htr' : ∀ c, Trace.arrivals ((s.history ++ [Occurrence.segment x.agent
            ((((compiledGemmLaunchMode keep relOnly cfg w).program x.agent).segment p).reads s.mem)
            ((((compiledGemmLaunchMode keep relOnly cfg w).program x.agent).segment p).writes s.mem)]).filterMap Occurrence.event?) y.agent c =
          s.trace.arrivals y.agent c := fun c => by rw [htr_seg]
      simp only [Config.toMachine, Machine.trace, htr']
      by_cases hyx : y = x
      · subst hyx
        simp only [Function.update_self]
        cases hnx : ((compiledGemmLaunchMode keep relOnly cfg w).program y.agent).next p s.mem with
        | finish => trivial
        | emitGroup h t k =>
          obtain ⟨hg, rfl⟩ := nextG_emit keep relOnly cfg w y p s.mem hnx
          exact ⟨p, hg, rfl, hx⟩
      · have hne : y.agent ≠ x.agent := fun h => hyx (WhoG.agent_inj h)
        simpa [Function.update, hne] using harr y
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, hax0⟩ := hdom a (by rw [atPC]; rfl)
    subst hax0
    have hx := harr x; rw [atPC] at hx
    obtain ⟨p, hg, rfl, hax⟩ := hx
    have hok := groupOfG_ok keep relOnly x p hg vs
    have htrace : final.trace = s.trace ++ (h :: t).map (fun e => (e.actor, e.event)) := by
      have aux : ∀ {m1 m2 : Machine} {xs : List Emission} {vs' : List (Option MemCell)},
          FireGroup (compiledGemmLaunchMode keep relOnly cfg w) x.agent m1 xs m2 vs' →
          m2.trace = m1.trace ++ xs.map (fun e => (e.actor, e.event)) := by
        intro m1 m2 xs vs' fg
        induction fg with
        | nil _ => simp
        | cons _ _ _ _ _ ih =>
          rw [ih]; simp [Machine.trace, Occurrence.event?, List.append_assoc]
      exact aux events
    have hpend' : final.pending = [] := by
      have aux : ∀ {m1 m2 : Machine} {xs : List Emission} {vs' : List (Option MemCell)},
          FireGroup (compiledGemmLaunchMode keep relOnly cfg w) x.agent m1 xs m2 vs' →
          m1.pending = [] → (∀ e ∈ xs, ∀ tr, e.event ≠ .initiate tr) → m2.pending = [] := by
        intro m1 m2 xs vs' fg hp hni
        induction fg with
        | nil _ => exact hp
        | cons _ _ _ fi _ ih =>
          apply ih _ (fun e he => hni e (List.mem_cons_of_mem _ he))
          cases fi with
          | initiate => exact (hni _ List.mem_cons_self _ rfl).elim
          | _ => exact hp
      exact aux events hpend hok.noInit
    have hhist : final.history = s.history ++ (h :: t).map (Occurrence.issued x.agent) := by
      have aux : ∀ {m1 m2 : Machine} {xs : List Emission} {vs' : List (Option MemCell)},
          FireGroup (compiledGemmLaunchMode keep relOnly cfg w) x.agent m1 xs m2 vs' →
          m2.history = m1.history ++ xs.map (Occurrence.issued x.agent) := by
        intro m1 m2 xs vs' fg
        induction fg with
        | nil _ => simp
        | cons _ _ _ _ _ ih => rw [ih]; simp [List.append_assoc]
      exact aux events
    refine ⟨?_, ?_, hpend', ?_, ?_⟩
    · intro y hy b hb
      rw [hhist] at hy
      simp only [List.mem_append, List.mem_map] at hy
      rcases hy with hy | ⟨e, he, rfl⟩
      · exact hown y hy b hb
      · cases hb; exact hok.actor e he
    · intro b hb
      by_cases hba : b = x.agent
      · exact ⟨x, hba⟩
      · exact hdom b (by simpa [Function.update, hba] using hb)
    · rw [htrace]
      intro pre y post htr c hc
      by_cases hlen : pre.length < s.trace.length
      · have hpre_eq : pre = s.trace.take pre.length := by
          have := congrArg (List.take pre.length) htr
          rw [List.take_left, List.take_append_of_le_length (Nat.le_of_lt hlen)] at this
          exact this.symm
        have hy_eq : s.trace[pre.length]? = some y := by
          have := congrArg (fun l => l[pre.length]?) htr
          simp [List.getElem?_append_left hlen, List.getElem?_append_right (Nat.le_refl _)] at this
          exact this
        have hs_split : s.trace = pre ++ y :: s.trace.drop (pre.length + 1) := by
          have h1 := List.take_append_drop pre.length s.trace
          rw [← hpre_eq] at h1
          have hdrop := List.drop_eq_getElem_cons hlen
          rw [List.getElem?_eq_some_iff] at hy_eq
          obtain ⟨_, hy'⟩ := hy_eq
          calc s.trace = pre ++ s.trace.drop pre.length := h1.symm
            _ = pre ++ y :: s.trace.drop (pre.length + 1) := by rw [hdrop, hy']
        exact hros pre y (s.trace.drop (pre.length + 1)) hs_split c hc
      · have hge : s.trace.length ≤ pre.length := Nat.not_lt.mp hlen
        have hmem : y ∈ (h :: t).map (fun e => (e.actor, e.event)) := by
          have := congrArg (List.drop s.trace.length) htr
          rw [List.drop_left, List.drop_append_of_le_length hge] at this
          rw [this]; simp
        simp only [List.mem_map] at hmem
        obtain ⟨e, he, rfl⟩ := hmem
        have ha_eq : e.actor = x.agent := hok.actor e he
        obtain ⟨h1, h2⟩ := hok.ok e he c hc
        have hpre_arr : Trace.arrivals pre x.agent c = arrOfG x p c := by
          have hpre_split : pre = s.trace ++ pre.drop s.trace.length := by
            have := congrArg (List.take pre.length) htr
            rw [List.take_left, List.take_append] at this
            have h1' : s.trace.take pre.length = s.trace := List.take_of_length_le hge
            rw [h1'] at this
            have h2' : pre.drop s.trace.length = ((h :: t).map (fun e => (e.actor, e.event))).take (pre.length - s.trace.length) := by
              have h3 := congrArg (List.drop s.trace.length) this
              rw [List.drop_left] at h3
              exact h3.symm
            rw [← h2'] at this; exact this.symm
          rcases hok.shape with rfl | hnob
          · have hdrop : pre.drop s.trace.length = [] := by
              have hlen_tot := congrArg List.length htr
              simp at hlen_tot
              have : pre.length = s.trace.length := by omega
              simp [this]
            rw [hpre_split, hdrop, List.append_nil]; exact hax c hc
          · rw [hpre_split]
            have hzero : Trace.arrivals (pre.drop s.trace.length) x.agent c = 0 := by
              unfold Trace.arrivals
              rw [List.countP_eq_zero]
              intro z hz
              have hmem2 : z ∈ (h :: t).map (fun e => (e.actor, e.event)) := by
                have := congrArg (List.drop s.trace.length) htr
                rw [List.drop_left, List.drop_append_of_le_length hge] at this
                rw [this]; exact List.mem_append_left _ hz
              simp only [List.mem_map] at hmem2
              obtain ⟨e', he', rfl⟩ := hmem2
              have := hnob e' he' c hc
              cases hb : e'.event.bump? with
              | none => simp [hb]
              | some b =>
                simp only [hb, Option.map_some, ne_eq, Option.some.injEq] at this
                simp [hb, this]
            unfold Trace.arrivals at hzero ⊢
            rw [List.countP_append, hzero, Nat.add_zero]
            exact hax c hc
        refine ⟨fun b hb hbc => ?_, fun cmp n m members hw hros' => ?_⟩
        · obtain ⟨members, m, hros', hnd, hmem', hbeq, harr0⟩ := h1 b hb hbc
          refine ⟨members, m, hros', hnd, ?_, ha_eq ▸ hmem', hbeq, Or.inl (by rw [ha_eq, hpre_arr, harr0])⟩
          cases c <;> rfl
        · obtain ⟨hmem', rfl, hpos, hn⟩ := h2 cmp n m members hw hros'
          exact ⟨ha_eq ▸ hmem', rfl, by rw [ha_eq, hpre_arr]; exact hpos, by rw [ha_eq, hpre_arr]; exact hn⟩
    · intro y
      have harr_other : ∀ c, c.IsBarrier → y ≠ x →
          Trace.arrivals final.trace y.agent c = Trace.arrivals s.trace y.agent c := by
        intro c hc hne
        rw [htrace]
        unfold Trace.arrivals
        rw [List.countP_append]
        have hzero : ((h :: t).map (fun e => (e.actor, e.event))).countP
            (fun z => decide (z.1 = y.agent ∧ z.2.bump?.map Bump.counter = some c)) = 0 := by
          rw [List.countP_eq_zero]
          intro z hz
          simp only [List.mem_map] at hz
          obtain ⟨e, he, rfl⟩ := hz
          have ha : e.actor = x.agent := hok.actor e he
          have : x.agent ≠ y.agent := fun h => hne (WhoG.agent_inj h).symm
          simp [ha, this]
        rw [hzero, Nat.add_zero]
      by_cases hyx : y = x
      · subst hyx
        simp only [Function.update_self]
        intro c hc
        rw [htrace]
        have hax' := hax c hc
        unfold Trace.arrivals at hax' ⊢
        rw [List.countP_append, hax', hok.step c hc]
        congr 1
        rw [List.countP_map]
        refine List.countP_congr fun e he => ?_
        simp [hok.actor e he]
      · have hne : y.agent ≠ x.agent := fun h => hyx (WhoG.agent_inj h)
        simp only [Function.update, hne, ↓reduceIte]
        have hy := harr y
        cases hpc : s.pc y.agent with
        | none => trivial
        | some cur =>
          rw [hpc] at hy
          cases cur with
          | ready p' => intro c hc; rw [harr_other c hc hyx]; exact hy c hc
          | waiting h' t' k' =>
            obtain ⟨p', hg', rk', ha'⟩ := hy
            exact ⟨p', hg', rk', fun c hc => by rw [harr_other c hc hyx]; exact ha' c hc⟩
  | deliver outstanding _ _ _ _ _ _ =>
    simp [hpend] at outstanding

private theorem uinvG_run {keep relOnly : Bool} {cfg : D4GemmConfig} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config CompiledGemmPC}
    (run : Run (compiledGemmLaunchMode keep relOnly cfg w)
      ((compiledGemmLaunchMode keep relOnly cfg w).initial init) sched f) :
    UInvG keep relOnly cfg w f := by
  have aux : ∀ s sched f, Run (compiledGemmLaunchMode keep relOnly cfg w) s sched f →
      UInvG keep relOnly cfg w s → UInvG keep relOnly cfg w f := by
    intro s sched f r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hu => ih (uinvG_step hu st)
  exact aux _ _ _ run (uinvG_init keep relOnly cfg w init)

/-- Unconditional 7-field `SoundLaunch` for `compiledGemmLaunchMode` (both `relOnly = false`
with `keep ∈ {false, true}` and `relOnly = true`). -/
theorem compiledGemmLaunchMode_sound (keep relOnly : Bool) (cfg : D4GemmConfig) (w : CellWrites) :
    SoundLaunch (compiledGemmLaunchMode keep relOnly cfg w) where
  localNext a := by
    simp only [compiledGemmLaunchMode]
    cases h : whoG? a with
    | none => intro _ _ _ _ _; rfl
    | some x =>
      cases x with
      | prod r j =>
        intro pc σ₁ σ₂ hag hloc
        cases pc with
        | inr _ => rfl
        | inl gpc =>
          simp only [liftGemmProd]
          rw [gemmProdProgramMode_nextLocal keep relOnly cfg r j gpc σ₁ σ₂ hag hloc]
      | cta r =>
        intro pc σ₁ σ₂ hag hloc
        cases pc with
        | inl _ => rfl
        | inr cpc =>
          simp only [liftGemmCons]
          rw [(stagesOf_good (effKeep keep relOnly) (.cta r)).nextLocal cpc σ₁ σ₂ hag hloc]
      | lane r t =>
        intro pc σ₁ σ₂ hag hloc
        cases pc with
        | inl _ => rfl
        | inr cpc =>
          simp only [liftGemmCons]
          rw [(stagesOf_good (effKeep keep relOnly) (.lane r t)).nextLocal cpc σ₁ σ₂ hag hloc]
  footprints a pc := by
    simp only [compiledGemmLaunchMode]
    cases h : whoG? a with
    | none =>
      constructor
      · intro _ _ hr; cases hr
      · intro _ _ hr; cases hr
      · intro _ _ _ _; exact ⟨rfl, rfl, fun _ hr => by cases hr⟩
    | some x =>
      cases x with
      | prod r j =>
        cases pc with
        | inl gpc => exact gemmProdProgramMode_footprintSound keep relOnly cfg r j gpc
        | inr _ =>
          constructor
          · intro _ _ hr; cases hr
          · intro _ _ hr; cases hr
          · intro _ _ _ _; exact ⟨rfl, rfl, fun _ hr => by cases hr⟩
      | cta r =>
        cases pc with
        | inr cpc => exact (stagesOf_good (effKeep keep relOnly) (.cta r)).footprints cpc
        | inl _ =>
          constructor
          · intro _ _ hr; cases hr
          · intro _ _ hr; cases hr
          · intro _ _ _ _; exact ⟨rfl, rfl, fun _ hr => by cases hr⟩
      | lane r t =>
        cases pc with
        | inr cpc => exact (stagesOf_good (effKeep keep relOnly) (.lane r t)).footprints cpc
        | inl _ =>
          constructor
          · intro _ _ hr; cases hr
          · intro _ _ hr; cases hr
          · intro _ _ _ _; exact ⟨rfl, rfl, fun _ hr => by cases hr⟩
  pidLength a c hst hcta := by
    simp only [compiledGemmLaunchMode] at hst
    cases h : whoG? a with
    | none => simp [h] at hst
    | some x =>
      have ha := eq_of_whoG? h
      subst ha
      cases x <;> simp [WhoG.agent, gemmProd, ctaAgent, laneAgent, Agent.cta?] at hcta <;> subst hcta <;> rfl
  groups a pc s h t k hnx := by
    cases hw : whoG? a with
    | none => simp [compiledGemmLaunchMode, hw, idleCompiledGemm] at hnx
    | some x =>
      have ha := eq_of_whoG? hw
      subst ha
      obtain ⟨hg, _⟩ := nextG_emit keep relOnly cfg w x pc s hnx
      have hok := groupOfG_ok keep relOnly x pc hg []
      exact ⟨hok.cas, fun e he => by rw [hok.actor e he]; exact within_refl _⟩
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hu := uinvG_run run
    rw [hu.1 x hx a hpx, hu.1 y hy a hpy]; exact Or.inl (within_refl _)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpa hpb := by
    have hu := uinvG_run run
    have h1 := hu.1 x hx a hpa
    have h2 := hu.1 y hy b hpb
    rw [hox] at h1; rw [hoy] at h2
    exact h1.symm.trans h2
  rosters s sched f run := (uinvG_run run).2.2.2.1

/-- Unconditional 7-field `SoundLaunch` for the repaired compiled launch (`keep = false`
nonpersistent and `keep = true` persistent tile body). -/
theorem compiledGemm_sound (keep : Bool) (cfg : D4GemmConfig) (w : CellWrites) :
    SoundLaunch (compiledGemmLaunch keep cfg w) :=
  compiledGemmLaunchMode_sound keep Bool.false cfg w

/-- Unconditional 7-field `SoundLaunch` for the pinned release-only `counter` negative-control launch. -/
theorem compiledGemm_release_only_counter_sound (cfg : D4GemmConfig) (w : CellWrites) :
    SoundLaunch (compiledGemmRelOnlyLaunch cfg w) :=
  compiledGemmLaunchMode_sound Bool.false Bool.true cfg w

/-! ### Section 2: Initial Precondition (`CompiledGemmValidInit`) & Exact Grouped-GEMM Spec -/

/-- Row index `Fin 4` gathered by producer block `j : Fin 2`, row offset `i : Fin 2` on rank `r`:
`blockPerm r : Fin 2 ≃ Fin 2` permutes the two 2-row M-blocks across producer CTAs `0, 1`, and
`rowSwap r j : Bool` optionally swaps the two rows inside block `j`. -/
def gatherRow (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (r j i : Fin 2) : Fin 4 :=
  ⟨2 * (blockPerm r j).val + (if rowSwap r j then 1 - i.val else i.val),
   by cases rowSwap r j <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega⟩

theorem gatherRow_ne (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (r j : Fin 2) : gatherRow blockPerm rowSwap r j 0 ≠ gatherRow blockPerm rowSwap r j 1 := by
  intro h
  have hv := congrArg Fin.val h
  cases hrs : rowSwap r j <;> simp [gatherRow, hrs] at hv

theorem gatherRow_div2 (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (r j i : Fin 2) : (gatherRow blockPerm rowSwap r j i).val / 2 = (blockPerm r j).val := by
  simp only [gatherRow]
  cases rowSwap r j <;> fin_cases i <;> simp only [Fin.val_zero, Fin.val_one, ↓reduceIte, Bool.false_eq_true] <;> omega

/-- Producer M-block owning row `row < 4` on rank `r`. -/
def ownerBlock (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (r : Fin 2) (row : Nat) : Fin 2 :=
  (blockPerm r).symm ⟨(row / 2) % 2, Nat.mod_lt _ (by decide)⟩

theorem ownerBlock_gatherRow (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (r j i : Fin 2) : ownerBlock blockPerm r (gatherRow blockPerm rowSwap r j i).val = j := by
  simp only [ownerBlock, gatherRow_div2, Nat.mod_eq_of_lt (blockPerm r j).isLt, Fin.eta, Equiv.symm_apply_apply]

theorem ownerBlock_of_block (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (r b : Fin 2) (k : Fin 2) :
    ownerBlock blockPerm r (2 * b.val + k.val) = (blockPerm r).symm b := by
  have hdiv : (2 * b.val + k.val) / 2 = b.val := by fin_cases k <;> simp only [Fin.val_zero, Fin.val_one] <;> omega
  simp only [ownerBlock, hdiv, Nat.mod_eq_of_lt b.isLt, Fin.eta]

/-- Initial-state precondition for `compiledGemmLaunch keep cfg w`:
- **empty initial producer registers** (`fun _ _ _ => none`) — every `input` row is computed by
  executing the compiled GEMM producer body from `A_ptr`, `B_ptr`, `gather_index_ptr`,
  `expert_index_ptr`, `M_ptr`, and optional `A_scale_ptr`;
- `counter = 0` (`CounterZero`), `ready = 0` (`ReadyZero`), and `WordsZero` (handoff + `symm_barrier`);
- consumer CTAs and K11 lanes start on their `A2AConsumerGuards.Inv` launch registers;
- `M_ptr[0] = 4`, `gather_index_ptr[2*j + i] = gatherRow blockPerm rowSwap r j i`,
  `expert_index_ptr[j] = expertOf r j`;
- `input` and `symm` buffers are completely unconstrained (may hold arbitrary stale values!). -/
def CompiledGemmValidInit (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ r : Fin 2, Inv keep (.cta r) (startOf (.cta r)) (init.view (ctaAgent r))) ∧
  (∀ r t : Fin 2, Inv keep (.lane r t) (startOf (.lane r t)) (init.view (laneAgent r t))) ∧
  (∀ r j : Fin 2, (init.context (gemmProd r j)).regs = fun _ _ _ => none) ∧
  CounterZero init ∧
  (∀ r : Fin 2, init.cell (readyAddr r.val) = .of .nat 0) ∧
  WordsZero init ∧
  (∀ r : Fin 2, init.cell (mCell r.val) = .of .int 4) ∧
  (∀ r j i : Fin 2, init.cell (gatherCell r.val (2 * j.val + i.val)) =
    .of .int (gatherRow blockPerm rowSwap r j i).val) ∧
  (∀ r j : Fin 2, init.cell (expertCell r.val j.val) = .of .int (expertOf r j))

/-- Exact per-rank FP16 cell value of `A_ptr[row, kIdx]` read from `init`. -/
def initAVal (init : DistState) (cfg : D4GemmConfig) (r : Fin 2) (row kIdx : Nat) : ℝ :=
  fp16MemVal (init.view (gemmProd r 0)) "A_ptr" (row * cfg.sam + kIdx * cfg.sak)

/-- Exact per-rank FP16 cell value of `B_ptr[expertId, kIdx, 0]` read from `init`. -/
def initBVal (init : DistState) (cfg : D4GemmConfig) (r : Fin 2) (expertId kIdx : Nat) : ℝ :=
  fp16MemVal (init.view (gemmProd r 0)) "B_ptr" (expertId * cfg.sbe + kIdx * cfg.sbk)

/-- Exact per-rank FP32 scale value of `A_scale_ptr[row]` read from `init`. -/
def initScaleVal (init : DistState) (cfg : D4GemmConfig) (r : Fin 2) (row : Nat) : ℝ :=
  fp32MemVal (init.view (gemmProd r 0)) "A_scale_ptr" row

/-- Exact mathematical grouped-GEMM row value `(A * B)` (optionally scaled by `A_scale_ptr`) for
rank `r` and gathered token row `row < 4`. -/
def gemmExpectedRow (cfg : D4GemmConfig) (blockPerm : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (r : Fin 2) (row : Nat) : ℝ :=
  let base : ℝ := ∑ kIdx ∈ Finset.range cfg.K,
    initAVal init cfg r row kIdx * initBVal init cfg r (expertOf r (ownerBlock blockPerm r row)) kIdx
  if cfg.hasScale then base * initScaleVal init cfg r row else base

/-- Exact mathematical grouped-GEMM rows formatted for S7 `Reference.output`. -/
def gemmExpectedRows (cfg : D4GemmConfig) (blockPerm : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Fin 2 → Fin (2 * 1) → Fin 2 → Fin 1 → ℝ :=
  fun r t k _ => gemmExpectedRow cfg blockPerm expertOf init r (2 * t.val + k.val)

/-- Actual lane-by-lane grouped-GEMM row value computed by the compiled producer body (`keep = false`
includes any unmasked K-tail `undef` terms when `¬ cfg.BK ∣ cfg.K`; `keep = true` uses `other=0.0`). -/
def gemmLaneRow (keep : Bool) (cfg : D4GemmConfig) (blockPerm : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (r : Fin 2) (row : Nat) : ℝ :=
  scaledLaneGemmVal keep (init.view (gemmProd r (ownerBlock blockPerm r row)))
    cfg row (expertOf r (ownerBlock blockPerm r row))

/-- Actual lane-by-lane grouped-GEMM rows formatted for S7 `Reference.output`. -/
def gemmLaneRows (keep : Bool) (cfg : D4GemmConfig) (blockPerm : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) : Fin 2 → Fin (2 * 1) → Fin 2 → Fin 1 → ℝ :=
  fun r t k _ => gemmLaneRow keep cfg blockPerm expertOf init r (2 * t.val + k.val)

theorem gemmLaneRow_eq_expected (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState)
    (hok : keep = Bool.true ∨ cfg.BK ∣ cfg.K) (r : Fin 2) (row : Nat) :
    gemmLaneRow keep cfg blockPerm expertOf init r row =
      gemmExpectedRow cfg blockPerm expertOf init r row := by
  unfold gemmLaneRow gemmExpectedRow
  rw [scaledLaneGemmVal_eq_exact keep _ cfg hok]
  unfold scaledExactGemmVal exactGemmSum initAVal initBVal initScaleVal
  have hA : ∀ off, (init.view (gemmProd r (ownerBlock blockPerm r row))).mem "A_ptr" off =
      (init.view (gemmProd r 0)).mem "A_ptr" off := fun off => by
    rw [gemmProd_view_mem_global r _ "A_ptr" off init (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl rfl))))),
        gemmProd_view_mem_global r 0 "A_ptr" off init (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))]
  have hB : ∀ off, (init.view (gemmProd r (ownerBlock blockPerm r row))).mem "B_ptr" off =
      (init.view (gemmProd r 0)).mem "B_ptr" off := fun off => by
    rw [gemmProd_view_mem_global r _ "B_ptr" off init (by simp [IsGemmInputRegion]),
        gemmProd_view_mem_global r 0 "B_ptr" off init (by simp [IsGemmInputRegion])]
  have hS : ∀ off, (init.view (gemmProd r (ownerBlock blockPerm r row))).mem "A_scale_ptr" off =
      (init.view (gemmProd r 0)).mem "A_scale_ptr" off := fun off => by
    rw [gemmProd_view_mem_global r _ "A_scale_ptr" off init (by simp [IsGemmInputRegion]),
        gemmProd_view_mem_global r 0 "A_scale_ptr" off init (by simp [IsGemmInputRegion])]
  simp only [fp16MemVal, fp32MemVal, BlockState.readMemValue, BlockState.readMemAs, hA, hB, hS]

/-- Regions that may be written by `compiledGemmLaunch` (disjoint from all read-only GEMM inputs
and any exterior buffer). -/
def IsCompiledWrittenRegion (reg : RegionName) : Prop :=
  reg = "input" ∨ reg = "symm" ∨ reg = "counter" ∨ reg = "ready" ∨ reg = "symm_barrier" ∨
  reg = "simt_region_handoff"

theorem isGemmInput_not_written {q : Addr} (h : IsGemmInputAddr q) :
    ¬ IsCompiledWrittenRegion q.region := by
  intro hw
  rcases h with h | h | h | h | h | h <;>
    rcases hw with hw | hw | hw | hw | hw | hw <;>
    (rw [h] at hw; simp at hw)

/-- Universal postcondition parameterized by a row valuation `rowVal : Fin 2 → Nat → ℝ`:
- every peer's `symm[r]` holds the FP16 cell of rank `r`'s top-k sum `rowVal r (2*p) + rowVal r (2*p+1)`;
- every peer's `hostSum` equals S7 `Reference.output` of `rowVal`;
- every rank's `input[0..3]` holds `fp16Cell (rowVal r i)`;
- every rank's `ready` holds `.of .nat 1` and `counter` is reset to `.of .int 0`;
- every non-written address (including all read-only GEMM inputs and exterior buffers) is preserved! -/
def compiledGemmPostOf (rowVal : Fin 2 → Nat → ℝ) (init : DistState) (f : Config CompiledGemmPC) : Prop :=
  (∀ p r : Fin 2, f.mem.cell (symAddr p r) = fp16Cell (rowVal r (2 * p.val) + rowVal r (2 * p.val + 1))) ∧
  (∀ p : Fin 2, hostSum f.mem p =
    Reference.output hostOrder (fun r t (k : Fin 2) (_ : Fin 1) => rowVal r (2 * t.val + k.val)) p (0, 0)) ∧
  (∀ r : Fin 2, ∀ i : Fin 4, f.mem.cell (inAddr r i.val) = fp16Cell (rowVal r i.val)) ∧
  (∀ r : Fin 2, f.mem.cell (readyAddr r.val) = .of .nat 1 ∧ f.mem.cell (counterAddr r.val) = .of .int 0) ∧
  (∀ q : Addr, ¬ IsCompiledWrittenRegion q.region → f.mem.cell q = init.cell q)

/-- Exact mathematical postcondition for `compiledGemmLaunch` against `gemmExpectedRow`
(directly from `A_ptr`, `B_ptr`, `gather_index_ptr`, `expert_index_ptr`, and optional `A_scale_ptr`). -/
def compiledGemmPost (cfg : D4GemmConfig) (blockPerm : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat) (init : DistState) (f : Config CompiledGemmPC) : Prop :=
  compiledGemmPostOf (gemmExpectedRow cfg blockPerm expertOf init) init f

/-! ### Section 3: Compositional Lockstep Simulation (`compiledGemmLaunch` ↔ `A2AConsumerSound.launch`) -/

/-- Exact emission equality between `A2AConsumerProducer.prodGroup` and `gProdCounter` / `gProdReady`. -/
private theorem prodGroup_start_eq (keep : Bool) (r j : Fin 2) :
    prodGroup keep r j .start = some ((gProdCounter r).head.emission (prodAgent r j), []) := by
  cases keep <;> fin_cases r <;> fin_cases j <;> kernel_rfl

private theorem prodGroup_ready_eq (keep : Bool) (r j : Fin 2) :
    prodGroup keep r j (.rmw Bool.true) = some ((gProdReady keep r).head.emission (prodAgent r j), []) := by
  cases keep <;> fin_cases r <;> fin_cases j <;> kernel_rfl

/-- Exact counter-reset store value of `A2AConsumerProducer`'s `.ready` stage: writes `.of .int 0`
to `counterAddr r`, matching `gemmReset_step`. -/
@[irreducible] private def ProdResetCell (keep : Bool) (r j : Fin 2) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  (stateOf ((prodCursor keep r j .ready).prepare (prodArgs r j) { st1 keep r j m₀ with mem := m })).mem
    "counter" 0 = .of .int 0

private theorem prodReset_f00 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.false 0 0 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_f01 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.false 0 1 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_f10 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.false 1 0 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_f11 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.false 1 1 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_t00 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.true 0 0 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_t01 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.true 0 1 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_t10 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.true 1 0 m₀ m := by unfold ProdResetCell; kernel_rfl
private theorem prodReset_t11 (m₀ m : RegionName → Nat → MemCell) : ProdResetCell Bool.true 1 1 m₀ m := by unfold ProdResetCell; kernel_rfl

private theorem prodReset_cell (keep : Bool) (r j : Fin 2) (m₀ m : RegionName → Nat → MemCell) :
    (stateOf ((prodCursor keep r j .ready).prepare (prodArgs r j) { st1 keep r j m₀ with mem := m })).mem
      "counter" 0 = .of .int 0 := by
  have h : ProdResetCell keep r j m₀ m := by
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [prodReset_f00 m₀ m, prodReset_f01 m₀ m, prodReset_f10 m₀ m, prodReset_f11 m₀ m,
            prodReset_t00 m₀ m, prodReset_t01 m₀ m, prodReset_t10 m₀ m, prodReset_t11 m₀ m]
  unfold ProdResetCell at h; exact h

/-- Matching initial state for `A2AConsumerSound.launch keep w`:
identical to `init` on every non-`"gemm_out"` cell, populates `gemm_out[r, i]` (`i < 4`) with
`fp16Cell (gemmLaneRow keep cfg blockPerm expertOf init r i)`, populates `prodAgent r j'` registers
with `prodRegs j'`, and keeps consumer CTA & K11 lane contexts identical to `init`. -/
private def simInitA2A (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat)
    (init : DistState) : DistState where
  numRanks := init.numRanks
  cell q :=
    match q with
    | ⟨.global r, "gemm_out", i⟩ =>
      if hr : r < 2 then
        if i < 4 then fp16Cell (gemmLaneRow keep cfg blockPerm expertOf init ⟨r, hr⟩ i)
        else init.cell q
      else init.cell q
    | _ => init.cell q
  context a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if r < 2 ∧ 1 ≤ pid ∧ pid ≤ 2 then
        ⟨(prodRegs (pid - 1)).regs, (prodRegs (pid - 1)).undef, (prodRegs (pid - 1)).numPids⟩
      else init.context a
    | _ => init.context a

private theorem simInitA2A_cell_ne_gemm (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat)
    (init : DistState) {q : Addr} (hq : q.region ≠ "gemm_out") :
    (simInitA2A keep cfg blockPerm expertOf init).cell q = init.cell q := by
  rcases q with ⟨sp, reg, off⟩
  cases sp <;> simp only [simInitA2A]
  by_cases h : reg = "gemm_out"
  · exact (hq h).elim
  · split <;> try rfl
    rename_i r _ hr _ heq
    cases heq; exact (hq rfl).elim

private theorem simInitA2A_gemm (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat)
    (init : DistState) (r : Fin 2) {i : Nat} (hi : i < 4) :
    (simInitA2A keep cfg blockPerm expertOf init).cell (gemmAddr r i) =
      fp16Cell (gemmLaneRow keep cfg blockPerm expertOf init r i) := by
  simp only [simInitA2A, gemmAddr, r.isLt, hi, ↓reduceDIte, ↓reduceIte, Fin.eta]

private theorem simInitA2A_gv (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (expertOf : Fin 2 → Fin 2 → Nat)
    (init : DistState) (r : Fin 2) {i : Nat} (hi : i < 4) :
    gv (simInitA2A keep cfg blockPerm expertOf init) r i =
      gemmLaneRow keep cfg blockPerm expertOf init r i := by
  unfold gv; rw [simInitA2A_gemm keep cfg blockPerm expertOf init r hi, fp16Val_cell]

private theorem simInitA2A_start (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (expertOf : Fin 2 → Fin 2 → Nat) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg blockPerm rowSwap expertOf init) :
    (∀ x : Who, Inv keep x (startOf x) ((simInitA2A keep cfg blockPerm expertOf init).view x.agent)) ∧
    CounterZero (simInitA2A keep cfg blockPerm expertOf init) ∧
    ReadyZero (simInitA2A keep cfg blockPerm expertOf init) ∧
    WordsZero (simInitA2A keep cfg blockPerm expertOf init) := by
  rcases hv with ⟨hnr, hcta, hlane, _, hcnt, hrdy, hwz, _, _, _⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    cases x with
    | cta r =>
      have hloc : DistState.SameLocal (ctaAgent r) init (simInitA2A keep cfg blockPerm expertOf init) :=
        sameLocal_of_context_eq rfl
      exact (inv_memFree keep (.cta r) (startOf (.cta r))).sameLocal hloc (hcta r)
    | lane r t =>
      have hloc : DistState.SameLocal (laneAgent r t) init (simInitA2A keep cfg blockPerm expertOf init) :=
        sameLocal_of_context_eq (by fin_cases t <;> simp [simInitA2A, laneAgent])
      exact (inv_memFree keep (.lane r t) (startOf (.lane r t))).sameLocal hloc (hlane r t)
    | prod r j =>
      show (simInitA2A keep cfg blockPerm expertOf init).view (prodAgent r j) =
        { prodRegs j with mem := ((simInitA2A keep cfg blockPerm expertOf init).view (prodAgent r j)).mem }
      fin_cases r <;> fin_cases j <;>
        (apply BlockState.ext <;> intros <;> rfl)
  · intro r; rw [simInitA2A_cell_ne_gemm (hq := by simp [counterAddr])]; exact hcnt r
  · intro r; rw [simInitA2A_cell_ne_gemm (hq := by simp [readyAddr]), hrdy r]; rfl
  · refine ⟨fun r => ?_, fun q i => ?_⟩
    · rw [simInitA2A_cell_ne_gemm (hq := by simp [entryW, perCta]),
          simInitA2A_cell_ne_gemm (hq := by simp [exitW, perCta])]
      exact hwz.1 r
    · rw [simInitA2A_cell_ne_gemm (hq := by simp [A2AConsumerRun.symmBarrier])]
      exact hwz.2 q i

/-- Rank-preserving actor bijection from `compiledGemmLaunch` to `A2AConsumerSound.launch`. -/
private def simMapAgent (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) : Agent → Agent
  | .thread ⟨r, [j]⟩ 1 0 =>
    if h : r < 2 ∧ j < 2 then prodAgent r (blockPerm ⟨r, h.1⟩ ⟨j, h.2⟩).val
    else .thread ⟨r, [j]⟩ 1 0
  | a => a

private theorem simMapAgent_prod (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (r j : Fin 2) :
    simMapAgent blockPerm (gemmProd r j) = prodAgent r.val (blockPerm r j).val := by
  simp only [simMapAgent, gemmProd, r.isLt, j.isLt, and_self, ↓reduceDIte, Fin.eta]

private theorem simMapAgent_cta (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (r : Fin 2) :
    simMapAgent blockPerm (ctaAgent r) = ctaAgent r := rfl

private theorem simMapAgent_lane (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (r t : Fin 2) :
    simMapAgent blockPerm (laneAgent r t) = laneAgent r t := rfl

private theorem simMapAgent_rankOf (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (a : Agent) :
    (simMapAgent blockPerm a).rankOf = a.rankOf := by
  cases a with
  | rank _ | cta _ | group _ _ => rfl
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => rfl
    | cons j rest =>
      cases rest with
      | nil =>
        cases g with
        | zero => rfl
        | succ g' =>
          cases g' with
          | zero =>
            cases t with
            | zero =>
              unfold simMapAgent; dsimp only
              split_ifs <;> rfl
            | succ _ => rfl
          | succ _ => rfl
      | cons _ _ => rfl

private theorem simMapAgent_inj_active (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) {x y : WhoG}
    (h : simMapAgent blockPerm x.agent = simMapAgent blockPerm y.agent) : x = y := by
  cases x <;> cases y <;>
    simp only [WhoG.agent, simMapAgent_prod, simMapAgent_cta, simMapAgent_lane] at h
  · rename_i r1 j1 r2 j2
    have heq : (Who.prod r1 (blockPerm r1 j1)).agent = (Who.prod r2 (blockPerm r2 j2)).agent := h
    have hw := Who.agent_inj heq
    injection hw with hr hp
    subst hr
    exact congrArg (WhoG.prod r1) ((blockPerm r1).injective hp)
  · cases h
  · rename_i r1 j1 r2 t2; simp [prodAgent, laneAgent] at h
  · cases h
  · rename_i r1 r2; have := Who.agent_inj (w := .cta r1) (w' := .cta r2) h; cases this; rfl
  · cases h
  · rename_i r1 t1 r2 j2; simp [prodAgent, laneAgent] at h
  · cases h
  · rename_i r1 t1 r2 t2; have := Who.agent_inj (w := .lane r1 t1) (w' := .lane r2 t2) h; cases this; rfl

private def mapGemmPC : CompiledGemmPC → A2AConsumerSound.PC
  | .inl .counter => .prod .start
  | .inl .afterFirst => .prod (.rmw Bool.false)
  | .inl .afterLast => .prod (.rmw Bool.true)
  | .inl .reset => .prod .ready
  | .inr cpc => cpc

private def mapEmit (f : Agent → Agent) (e : Emission) : Emission :=
  { e with actor := f e.actor }

private def mapDistCur (f : Agent → Agent) : VeriTile.Dist.Cursor CompiledGemmPC → VeriTile.Dist.Cursor A2AConsumerSound.PC
  | .ready p => .ready (mapGemmPC p)
  | .waiting h t fn => .waiting (mapEmit f h) (t.map (mapEmit f)) (fun vs => mapGemmPC (fn vs))

private def mapEvent? (f : Agent → Agent) : Option (Agent × Event) → Option (Agent × Event)
  | some (a, ev) => some (f a, ev)
  | none => none

/-- Step-wise occurrence correspondence between `compiledGemmLaunch` and `A2AConsumerSound.launch`:
every segment occurrence has matching agent, identical write set, and either identical read set
(consumer CTAs / K11 lanes / producer Cuts 1–2) or read sets in `IsGemmInputAddr` vs `"gemm_out"`
(producer Cut 0); every issued emission has identical event/value under `simMapAgent`. -/
private def OccSim (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (x y : Occurrence) : Prop :=
  match x, y with
  | .segment a1 R1 W1, .segment a2 R2 W2 =>
      a2 = simMapAgent blockPerm a1 ∧
      W1 = W2 ∧
      (R1 = R2 ∨ (R1 ⊆ {q | IsGemmInputAddr q} ∧ R2 ⊆ {q | q.region = "gemm_out"}))
  | .issued a1 e1, .issued a2 e2 =>
      a2 = simMapAgent blockPerm a1 ∧ e2 = mapEmit (simMapAgent blockPerm) e1
  | _, _ => False

private def HistSim (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (h1 h2 : History) : Prop :=
  h1.length = h2.length ∧ ∀ i (hi : i < h1.length), ∀ x y, h1[i]? = some x → h2[i]? = some y →
    OccSim blockPerm x y

private def TraceSim (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (t1 t2 : Trace) : Prop :=
  t2 = t1.map (fun ae => (simMapAgent blockPerm ae.1, ae.2))

private theorem occSim_writes_eq {bp} {x y : Occurrence} (h : OccSim bp x y)
    {p : Addr} {k : AccessKind} {m : Mode} (hw : k.writes = Bool.true) :
    x.access p k m ↔ y.access p k m := by
  cases x <;> cases y <;> (simp only [OccSim] at h; try exact False.elim h)
  · rcases h with ⟨_, rfl, _⟩
    cases k <;> cases m <;> simp [AccessKind.writes] at hw <;> simp [Occurrence.access]
  · rcases h with ⟨_, rfl⟩
    simp [Occurrence.access, mapEmit]

private theorem occSim_access_nonInput {bp} {x y : Occurrence} (h : OccSim bp x y)
    {p : Addr} (hni : ¬ IsGemmInputAddr p) (hng : p.region ≠ "gemm_out")
    {k : AccessKind} {m : Mode} :
    x.access p k m ↔ y.access p k m := by
  cases x <;> cases y <;> (simp only [OccSim] at h; try exact False.elim h)
  · rcases h with ⟨_, rfl, rfl | ⟨hR1, hR2⟩⟩
    · cases k <;> cases m <;> simp [Occurrence.access]
    · cases k <;> cases m <;> simp only [Occurrence.access]
      exact ⟨fun hp => (hni (hR1 hp)).elim, fun hp => (hng (hR2 hp)).elim⟩
  · rcases h with ⟨_, rfl⟩
    simp [Occurrence.access, mapEmit]

private theorem occSim_extendsRelease {bp} {x y : Occurrence} (h : OccSim bp x y) {c : Counter} :
    x.extendsRelease c ↔ y.extendsRelease c := by
  cases c with
  | word p =>
    constructor
    · intro hx k m hacc hw
      exact hx k m ((occSim_writes_eq h hw).mpr hacc) hw
    · intro hy k m hacc hw
      exact hy k m ((occSim_writes_eq h hw).mp hacc) hw
  | rendezvous _ | phase _ _ | delivered _ =>
    cases x <;> cases y <;> (simp only [OccSim] at h; try exact False.elim h)
    · simp [Occurrence.extendsRelease, Occurrence.event?]
    · rcases h with ⟨_, rfl⟩
      simp [Occurrence.extendsRelease, Occurrence.event?, mapEmit]

private theorem occSim_onlyAddsTo {bp} {x y : Occurrence} (h : OccSim bp x y) {c : Counter} :
    x.onlyAddsTo c ↔ y.onlyAddsTo c := by
  cases x <;> cases y <;> (simp only [OccSim] at h; try exact False.elim h)
  · rcases h with ⟨_, rfl, _⟩; rfl
  · rcases h with ⟨_, rfl⟩; rfl

/-- Predicate tracking that rank `r`'s counter has not yet finished resetting, or already holds
`.of .int 0`. At `Complete s` all producer pcs are `none`, forcing `counterAddr r = .of .int 0`. -/
private def CounterResetOrLive (s : Config CompiledGemmPC) (r : Fin 2) : Prop :=
  (∃ j : Fin 2,
    (s.pc (gemmProd r j) = some (.ready (.inl .counter)) ∨
      (∃ h t k, s.pc (gemmProd r j) = some (.waiting h t k))) ∨
    s.pc (gemmProd r j) = some (.ready (.inl .afterLast)) ∨
    s.pc (gemmProd r j) = some (.ready (.inl .reset)) ∨
    ∃ cpc, s.pc (gemmProd r j) = some (.ready (.inr cpc))) ∨
  s.mem.cell (counterAddr r.val) = .of .int 0

/-- Cursor correspondence between `compiledGemmLaunch` and `A2AConsumerSound.launch`:
identical up to `simMapAgent` and `mapGemmPC`, ignoring the unreachable `.prod .stuck` branch
of `A2AConsumerProducer.prodCont`. -/
private def CurSim (bp : Fin 2 → Fin 2 ≃ Fin 2) :
    Option (VeriTile.Dist.Cursor CompiledGemmPC) → Option (VeriTile.Dist.Cursor A2AConsumerSound.PC) → Prop
  | none, none => True
  | some (.ready p1), some (.ready p2) => p2 = mapGemmPC p1
  | some (.waiting h1 t1 k1), some (.waiting h2 t2 k2) =>
      h2 = mapEmit (simMapAgent bp) h1 ∧
      t2 = t1.map (mapEmit (simMapAgent bp)) ∧
      ∀ vs, k2 vs ≠ .prod .stuck → k2 vs = mapGemmPC (k1 vs)
  | _, _ => False

private theorem curSim_of_map {bp : Fin 2 → Fin 2 ≃ Fin 2} {c : Option (VeriTile.Dist.Cursor CompiledGemmPC)} :
    CurSim bp c (c.map (mapDistCur (simMapAgent bp))) := by
  cases c with
  | none => trivial
  | some cur =>
    cases cur with
    | ready p => rfl
    | waiting h t k => exact ⟨rfl, rfl, fun _ _ => rfl⟩

/-- Full simulation invariant between a reachable state `s` of `compiledGemmLaunch keep cfg w` and
a matching reachable state `u` of `A2AConsumerSound.launch keep w`. -/
private structure SimRel (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) (init : DistState)
    (s : Config CompiledGemmPC) (u : Config A2AConsumerSound.PC) : Prop where
  schedU : ∃ scU, Run (launch keep w) ((launch keep w).initial (simInitA2A keep cfg blockPerm expertOf init)) scU u
  cellEq : ∀ q : Addr, q.region ≠ "gemm_out" → s.mem.cell q = u.mem.cell q
  inputPres : ∀ q : Addr, IsGemmInputAddr q → s.mem.cell q = init.cell q
  extPres : ∀ q : Addr, ¬ IsCompiledWrittenRegion q.region → s.mem.cell q = init.cell q
  prodUndef : ∀ r j : Fin 2, (s.mem.view (gemmProd r j)).undef = (init.view (gemmProd r j)).undef
  ctaLocal : ∀ r : Fin 2, DistState.SameLocal (ctaAgent r) s.mem u.mem
  laneLocal : ∀ r t : Fin 2, DistState.SameLocal (laneAgent r t) s.mem u.mem
  prodGuard : ∀ r j : Fin 2, match s.pc (gemmProd r j) with
    | some (.ready (.inl .counter)) => (s.mem.view (gemmProd r j)).pids 0 = j.val
    | some (.ready (.inl _)) => GemmProdGuard (s.mem.view (gemmProd r j))
    | some (.waiting _ _ _) => GemmProdGuard (s.mem.view (gemmProd r j))
    | _ => True
  pcDom : ∀ a, (s.pc a).isSome → ∃ x : WhoG, a = x.agent
  pcProd : ∀ r j : Fin 2, CurSim blockPerm (s.pc (gemmProd r j)) (u.pc (prodAgent r (blockPerm r j)))
  pcCta : ∀ r : Fin 2, CurSim blockPerm (s.pc (ctaAgent r)) (u.pc (ctaAgent r))
  pcLane : ∀ r t : Fin 2, CurSim blockPerm (s.pc (laneAgent r t)) (u.pc (laneAgent r t))
  pendG : s.pending = []
  pendU : u.pending = []
  histSim : HistSim blockPerm s.history u.history
  traceSim : TraceSim blockPerm s.trace u.trace
  histNoWriteInput : ∀ x ∈ s.history, ∀ p k m, x.access p k m → k.writes = Bool.true →
    ¬ IsGemmInputAddr p ∧ p.region ≠ "gemm_out"
  histNoInit : ∀ x ∈ s.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  readyCell01 : ∀ r : Fin 2, s.mem.cell (readyAddr r.val) = .of .nat 0 ∨ s.mem.cell (readyAddr r.val) = .of .nat 1
  cntReset : ∀ r : Fin 2, CounterResetOrLive s r

private theorem simRel_init (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (expertOf : Fin 2 → Fin 2 → Nat) (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg blockPerm rowSwap expertOf init) :
    SimRel keep cfg blockPerm rowSwap expertOf w init
      ((compiledGemmLaunch keep cfg w).initial init)
      ((launch keep w).initial (simInitA2A keep cfg blockPerm expertOf init)) := by
  refine ⟨⟨[], .nil _⟩, fun q hq => (simInitA2A_cell_ne_gemm keep cfg blockPerm expertOf init hq).symm,
    fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun r => sameLocal_of_context_eq rfl,
    fun r t => sameLocal_of_context_eq (by fin_cases t <;> simp [Launch.initial, simInitA2A, laneAgent]),
    ?_, ?_, ?_, ?_, ?_, rfl, rfl, ⟨rfl, fun i hi => by cases hi⟩, rfl,
    (fun _ hx => by cases hx), (fun _ hx => by cases hx),
    fun r => Or.inl (hv.2.2.2.2.2.1 r), fun r => Or.inl ⟨0, Or.inl (Or.inl ?_)⟩⟩
  · intro r j
    have hw : whoG? (gemmProd r j) = some (.prod r j) := whoG?_agent (.prod r j)
    simp only [Launch.initial, compiledGemmLaunch, compiledGemmLaunchMode, hw, Option.map_some, startOfG]
    show (init.view (gemmProd r j)).pids 0 = j.val
    fin_cases r <;> fin_cases j <;> rfl
  · intro a ha
    simp only [Launch.initial, compiledGemmLaunch, compiledGemmLaunchMode] at ha
    cases h : whoG? a with
    | none => simp [h] at ha
    | some x => exact ⟨x, eq_of_whoG? h⟩
  · intro r j
    have hw1 : whoG? (gemmProd r j) = some (.prod r j) := whoG?_agent (.prod r j)
    have hw2 : who? (prodAgent r.val (blockPerm r j).val) = some (.prod r (blockPerm r j)) :=
      who?_agent (.prod r (blockPerm r j))
    simp only [Launch.initial, compiledGemmLaunch, compiledGemmLaunchMode, launch, hw1, hw2,
      Option.map_some, startOfG, startOf, CurSim, mapGemmPC]
  · intro r
    have hw1 : whoG? (ctaAgent r.val) = some (.cta r) := whoG?_agent (.cta r)
    have hw2 : who? (ctaAgent r.val) = some (.cta r) := who?_agent (.cta r)
    simp only [Launch.initial, compiledGemmLaunch, compiledGemmLaunchMode, launch, hw1, hw2,
      Option.map_some, startOfG, startOf, CurSim, mapGemmPC]
  · intro r t
    have hw1 : whoG? (laneAgent r.val t.val) = some (.lane r t) := whoG?_agent (.lane r t)
    have hw2 : who? (laneAgent r.val t.val) = some (.lane r t) := who?_agent (.lane r t)
    simp only [Launch.initial, compiledGemmLaunch, compiledGemmLaunchMode, launch, hw1, hw2,
      Option.map_some, startOfG, startOf, CurSim, mapGemmPC]
  · have hw : whoG? (gemmProd r 0) = some (.prod r 0) := whoG?_agent (.prod r 0)
    simp only [Launch.initial, compiledGemmLaunch, compiledGemmLaunchMode, hw, Option.map_some, startOfG]

private theorem simRel_prod_cut0Ready {keep cfg bp rs exp w init s u}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hsim : SimRel keep cfg bp rs exp w init s u)
    (r j : Fin 2) (hpc : s.pc (gemmProd r j) = some (.ready (.inl .counter))) :
    GemmCut0Ready j (s.mem.view (gemmProd r j)) := by
  have hpid := hsim.prodGuard r j; rw [hpc] at hpid
  rcases hv with ⟨_, _, _, _, _, _, _, hM, hG, hE⟩
  refine ⟨hpid, ?_, ⟨fun i => gatherRow bp rs r j i, gatherRow_ne bp rs r j, fun i => ?_⟩, ⟨exp r j, ?_⟩⟩
  · unfold i32MemVal BlockState.readMemValue BlockState.readMemAs BlockState.readMemTyped
    have h1 := (hsim.inputPres (mCell r.val) (Or.inl rfl)).trans (hM r)
    simp only [mCell] at h1
    rw [gemmProd_view_mem_global r j "M_ptr" 0 s.mem (Or.inl (Or.inl rfl)), h1]; rfl
  · unfold i32MemVal BlockState.readMemValue BlockState.readMemAs BlockState.readMemTyped
    have h1 := (hsim.inputPres (gatherCell r.val (2 * j.val + i.val)) (Or.inr (Or.inl rfl))).trans (hG r j i)
    simp only [gatherCell] at h1
    rw [gemmProd_view_mem_global r j "gather_index_ptr" _ s.mem (Or.inl (Or.inr (Or.inl rfl))), h1]; rfl
  · unfold i32MemVal BlockState.readMemValue BlockState.readMemAs BlockState.readMemTyped
    have h1 := (hsim.inputPres (expertCell r.val j.val) (Or.inr (Or.inr (Or.inl rfl)))).trans (hE r j)
    simp only [expertCell] at h1
    rw [gemmProd_view_mem_global r j "expert_index_ptr" _ s.mem (Or.inl (Or.inr (Or.inr (Or.inl rfl)))), h1]; rfl

private theorem simRel_view_consumer {keep cfg bp rs exp w init s u}
    (hsim : SimRel keep cfg bp rs exp w init s u)
    (a : Agent) (hc : a = ctaAgent 0 ∨ a = ctaAgent 1 ∨ a = laneAgent 0 0 ∨ a = laneAgent 0 1 ∨
      a = laneAgent 1 0 ∨ a = laneAgent 1 1)
    {q : Addr} (hq : q.region ≠ "gemm_out") :
    s.mem.cell q = u.mem.cell q := hsim.cellEq q hq

private theorem simRel_sameLocal_cta {keep cfg bp rs exp w init s u}
    (hsim : SimRel keep cfg bp rs exp w init s u) (r : Fin 2) :
    DistState.SameLocal (ctaAgent r) s.mem u.mem := hsim.ctaLocal r

private theorem simRel_sameLocal_lane {keep cfg bp rs exp w init s u}
    (hsim : SimRel keep cfg bp rs exp w init s u) (r t : Fin 2) :
    DistState.SameLocal (laneAgent r t) s.mem u.mem := hsim.laneLocal r t

/-- Consumer CTA and K11 lane segments never read `"gemm_out"` (or any `IsGemmInputAddr`), and
their writes lie inside `IsCompiledWrittenRegion`. -/
private theorem consumer_reads_ne_gemm {keep : Bool} {x : Who} {p : A2AConsumerSound.PC} {σ : DistState}
    (hcons : (∃ r, x = .cta r) ∨ (∃ r t, x = .lane r t))
    (hI : Inv keep x p (σ.view x.agent))
    {q : Addr} (hq : q ∈ ((stagesOf keep x).program.segment p).reads σ) :
    q.region ≠ "gemm_out" := by
  have hf := foot_ok keep x p hI σ
  have hR := hf.1 q hq
  rcases hcons with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
  · cases p with
    | cta s =>
      cases s <;> simp [footR, ctaR] at hR
      rw [hR.2]; decide
    | _ => simp [footR] at hR
  · cases p <;> simp [footR] at hR

private theorem consumer_writes_written {keep : Bool} {x : Who} {p : A2AConsumerSound.PC} {σ : DistState}
    (hcons : (∃ r, x = .cta r) ∨ (∃ r t, x = .lane r t))
    (hI : Inv keep x p (σ.view x.agent))
    {q : Addr} (hq : q ∈ ((stagesOf keep x).program.segment p).writes σ) :
    IsCompiledWrittenRegion q.region ∧ q.region ≠ "gemm_out" := by
  have hf := foot_ok keep x p hI σ
  have hW := hf.2 q hq
  rcases hcons with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
  · cases p with
    | cta s =>
      cases s <;> simp [footW, ctaW] at hW
      exact ⟨Or.inr (Or.inl hW.1), by rw [hW.1]; decide⟩
    | _ => simp [footW] at hW
  · cases p <;> simp [footW] at hW

private theorem traceSim_arrivals_consumer {bp : Fin 2 → Fin 2 ≃ Fin 2} {t1 t2 : Trace}
    (ht : TraceSim bp t1 t2) {a : Agent} (hfix : ∀ b, simMapAgent bp b = a ↔ b = a) (c : Counter) :
    Trace.arrivals t1 a c = Trace.arrivals t2 a c := by
  rw [ht]; unfold Trace.arrivals
  rw [List.countP_map]
  refine List.countP_congr fun z _ => ?_
  simp [hfix z.1]

private theorem traceSim_count_eq {bp : Fin 2 → Fin 2 ≃ Fin 2} {w : CellWrites}
    {s : Config CompiledGemmPC} {u : Config A2AConsumerSound.PC}
    (hcell : ∀ q : Addr, q.region ≠ "gemm_out" → s.mem.cell q = u.mem.cell q)
    (htr : TraceSim bp s.trace u.trace) (c : Counter)
    (hng : ∀ p, c = .word p → p.region ≠ "gemm_out") :
    s.count? (compiledGemmLaunch keep cfg w).initialCount c =
      u.count? (launch keep w).initialCount c := by
  cases c with
  | word p =>
    show (s.mem.cell p).readAs .nat = (u.mem.cell p).readAs .nat
    rw [hcell p (hng p rfl)]
  | rendezvous n =>
    show some (Counter.value 0 s.trace (.rendezvous n)) = some (Counter.value 0 u.trace (.rendezvous n))
    rw [htr]; unfold Counter.value; simp [List.foldl_map]
  | phase c' n =>
    show some (Counter.value 0 s.trace (.phase c' n)) = some (Counter.value 0 u.trace (.phase c' n))
    rw [htr]; unfold Counter.value; simp [List.foldl_map]
  | delivered n =>
    show some (Counter.value 0 s.trace (.delivered n)) = some (Counter.value 0 u.trace (.delivered n))
    rw [htr]; unfold Counter.value; simp [List.foldl_map]

/-- Exact write set of `A2AConsumerProducer`'s `.start` stage for producer `(r, j')`:
the two addresses `inAddr r (2 * j')` and `inAddr r (2 * j' + 1)`, with exact FP16 values from
`gemm_out`. -/
private theorem prodStart_writes_exact (keep : Bool) (r j' : Fin 2) (σ : DistState)
    (hI : Inv keep (.prod r j') (.prod .start) (σ.view (prodAgent r j'))) :
    ∃ σ', ((stagesOf keep (.prod r j')).program.segment (.prod .start)).run σ = some σ' ∧
      ((stagesOf keep (.prod r j')).program.segment (.prod .start)).reads σ ⊆ {q | q.region = "gemm_out"} ∧
      ((stagesOf keep (.prod r j')).program.segment (.prod .start)).writes σ =
        {inAddr r (2 * j'.val), inAddr r (2 * j'.val + 1)} ∧
      σ'.cell (inAddr r (2 * j'.val)) = fp16Cell (fp16Val (σ.cell (gemmAddr r (2 * j'.val)))) ∧
      σ'.cell (inAddr r (2 * j'.val + 1)) = fp16Cell (fp16Val (σ.cell (gemmAddr r (2 * j'.val + 1)))) ∧
      (∀ q, q ≠ inAddr r (2 * j'.val) → q ≠ inAddr r (2 * j'.val + 1) → σ'.cell q = σ.cell q) := by
  obtain ⟨σ', hrun⟩ := seg_run_some keep (.prod r j') (.prod .start) σ hI
  have hfoot := foot_ok keep (.prod r j') (.prod .start) hI σ
  have hR : ((stagesOf keep (.prod r j')).program.segment (.prod .start)).reads σ ⊆ {q | q.region = "gemm_out"} := by
    intro q hq; have := hfoot.1 q hq; simpa [footR, prodR] using this
  have hWsub : ((stagesOf keep (.prod r j')).program.segment (.prod .start)).writes σ ⊆
      {inAddr r (2 * j'.val), inAddr r (2 * j'.val + 1)} := by
    intro q hq
    have := hfoot.2 q hq
    simp only [footW, prodW, Bool.and_eq_true, decide_eq_true_eq] at this
    rcases q with ⟨sp, reg, off⟩; dsimp only at this
    rcases this with ⟨⟨rfl, rfl⟩, hdiv⟩
    have hcases : off = 2 * j'.val ∨ off = 2 * j'.val + 1 := by omega
    rcases hcases with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr rfl
  have hst0 := prod_store keep r j' hI hrun 0 (by decide)
  have hst1 := prod_store keep r j' hI hrun 1 (by decide)
  have hWsup : {inAddr r (2 * j'.val), inAddr r (2 * j'.val + 1)} ⊆
      ((stagesOf keep (.prod r j')).program.segment (.prod .start)).writes σ := by
    intro q hq
    have hfs := (stagesOf_good keep (.prod r j')).footprints (.prod .start)
    have hne_cell : ∀ x : ℝ, fp16Cell x ≠ MemCell.of .bool Bool.false := fun x h => by cases h
    set σ0 := σ.putCell q (.of .bool Bool.false)
    have hloc0 : DistState.SameLocal (prodAgent r j') σ σ0 := DistState.sameLocal_putCell _ _ _ _
    have hag0 : DistState.AgreesOn (((stagesOf keep (.prod r j')).program.segment (.prod .start)).reads σ) σ σ0 := by
      intro p hp
      have hpr := hR hp
      have hpq : p ≠ q := by
        rintro rfl
        rcases hq with rfl | rfl <;> simp [inAddr] at hpr
      exact (DistState.cell_putCell_ne σ hpq _).symm
    obtain ⟨_, hw0, hdet0⟩ := hfs.reads_determine σ σ0 hag0 hloc0
    obtain ⟨σ0', hrun0, _, _⟩ := hdet0 σ' hrun
    have hI0 : Inv keep (.prod r j') (.prod .start) (σ0.view (prodAgent r j')) :=
      (inv_memFree keep (.prod r j') (.prod .start)).sameLocal hloc0 hI
    have hwr : σ0'.cell q ≠ σ0.cell q := by
      rw [DistState.cell_putCell]
      rcases hq with rfl | rfl
      · have h0 := prod_store keep r j' hI0 hrun0 0 (by decide)
        simp only [Nat.add_zero] at h0; rw [h0]; exact hne_cell _
      · have h1 := prod_store keep r j' hI0 hrun0 1 (by decide)
        rw [h1]; exact hne_cell _
    by_contra hnot
    have hnot0 : q ∉ ((stagesOf keep (.prod r j')).program.segment (.prod .start)).writes σ0 := by rw [hw0]; exact hnot
    exact hwr (hfs.frame σ0 σ0' hrun0 q hnot0)
  have hWeq : ((stagesOf keep (.prod r j')).program.segment (.prod .start)).writes σ =
      {inAddr r (2 * j'.val), inAddr r (2 * j'.val + 1)} := Set.Subset.antisymm hWsub hWsup
  have hfr : ∀ q, q ≠ inAddr r (2 * j'.val) → q ≠ inAddr r (2 * j'.val + 1) → σ'.cell q = σ.cell q := fun q h1 h2 =>
    ((stagesOf_good keep (.prod r j')).footprints (.prod .start)).frame σ σ' hrun q (by rw [hWeq]; simp [h1, h2])
  exact ⟨σ', hrun, hR, hWeq, by simpa using hst0, by simpa using hst1, hfr⟩

/-- Exact write set of `A2AConsumerProducer`'s `.ready` (counter reset) stage: writes `.of .int 0`
to `counterAddr r` and reads nothing. -/
private theorem prodReady_writes_exact (keep : Bool) (r j' : Fin 2) (σ : DistState)
    (hI : Inv keep (.prod r j') (.prod .ready) (σ.view (prodAgent r j'))) :
    ∃ σ', ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).run σ = some σ' ∧
      ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).reads σ = ∅ ∧
      ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).writes σ = {counterAddr r} ∧
      σ'.cell (counterAddr r) = .of .int 0 ∧
      (∀ q, q ≠ counterAddr r → σ'.cell q = σ.cell q) := by
  obtain ⟨σ', hrun⟩ := seg_run_some keep (.prod r j') (.prod .ready) σ hI
  have hfoot := foot_ok keep (.prod r j') (.prod .ready) hI σ
  have hR : ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).reads σ = ∅ := by
    ext q; simp only [Set.mem_empty_iff_false, iff_false]
    intro hq; have := hfoot.1 q hq; simp [footR] at this
  have hWsub : ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).writes σ ⊆ {counterAddr r} := by
    intro q hq; have := hfoot.2 q hq; simpa [footW, resetW] using this
  have hcell_of : ∀ (t t' : DistState), Inv keep (.prod r j') (.prod .ready) (t.view (prodAgent r j')) →
      ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).run t = some t' →
      t'.cell (counterAddr r) = .of .int 0 := by
    intro t t' hIt hrt
    obtain ⟨m₀, hm₀⟩ := inv_guard hIt
    have hv : t'.cell (counterAddr r) = (t'.view (prodAgent r j')).mem "counter" 0 := by
      have hc := cell_view (a := prodAgent r j') (c := ⟨r.val, [j'.val + 1]⟩) rfl t' (counterAddr r)
        (prod_vis r j' "counter" 0)
      have hn : ViewName.ofSpace (prodAgent r j') (.global r.val) "counter" = "counter" := by
        fin_cases r <;> fin_cases j' <;> decide
      simp only [counterAddr] at hc
      rw [hn] at hc; exact hc
    rw [hv]
    have hb := seg_base hIt hrt
    obtain ⟨cut, hprep, hview⟩ := run_view (args := prodArgs r j') (c := ⟨r.val, [j'.val + 1]⟩) rfl hb
    change (prodCursor keep r j' .ready).prepare (prodArgs r j') (t.view (prodAgent r j')) = some cut at hprep
    change t'.view (prodAgent r j') = _ at hview
    rw [hview]
    have hst : stateOf ((prodCursor keep r j' .ready).prepare (prodArgs r j') (t.view (prodAgent r j'))) = cut.evaluated.state := by
      rw [hprep]; rfl
    rw [← hst, hm₀]
    exact prodReset_cell keep r j' m₀ _
  have hcell0 := hcell_of σ σ' hI hrun
  have hWsup : {counterAddr r} ⊆ ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).writes σ := by
    intro q hq; simp only [Set.mem_singleton_iff] at hq; subst hq
    have hfs := (stagesOf_good keep (.prod r j')).footprints (.prod .ready)
    set σ0 := σ.putCell (counterAddr r) (.of .bool Bool.false)
    have hloc0 : DistState.SameLocal (prodAgent r j') σ σ0 := DistState.sameLocal_putCell _ _ _ _
    have hag0 : DistState.AgreesOn (((stagesOf keep (.prod r j')).program.segment (.prod .ready)).reads σ) σ σ0 := by
      rw [hR]; intro _ h; exact h.elim
    obtain ⟨_, hw0, hdet0⟩ := hfs.reads_determine σ σ0 hag0 hloc0
    obtain ⟨σ0', hrun0, _, _⟩ := hdet0 σ' hrun
    have hI0 := (inv_memFree keep (.prod r j') (.prod .ready)).sameLocal hloc0 hI
    have hcell0' := hcell_of σ0 σ0' hI0 hrun0
    by_contra hnot
    have hnot0 : counterAddr r ∉ ((stagesOf keep (.prod r j')).program.segment (.prod .ready)).writes σ0 := by rw [hw0]; exact hnot
    have hfr := hfs.frame σ0 σ0' hrun0 (counterAddr r) hnot0
    rw [hcell0', DistState.cell_putCell] at hfr; cases hfr
  have hWeq := Set.Subset.antisymm hWsub hWsup
  have hfr : ∀ q, q ≠ counterAddr r → σ'.cell q = σ.cell q := fun q hne =>
    ((stagesOf_good keep (.prod r j')).footprints (.prod .ready)).frame σ σ' hrun q (by rw [hWeq]; simp [hne])
  exact ⟨σ', hrun, hR, hWeq, hcell0, hfr⟩

/-- Exact execution of `A2AConsumerProducer`'s `.rmw last` stage (pure register-only, empty footprint). -/
private theorem prodRmw_writes_exact (keep : Bool) (r j' : Fin 2) (last : Bool) (σ : DistState)
    (hI : Inv keep (.prod r j') (.prod (.rmw last)) (σ.view (prodAgent r j'))) :
    ∃ σ', ((stagesOf keep (.prod r j')).program.segment (.prod (.rmw last))).run σ = some σ' ∧
      ((stagesOf keep (.prod r j')).program.segment (.prod (.rmw last))).reads σ = ∅ ∧
      ((stagesOf keep (.prod r j')).program.segment (.prod (.rmw last))).writes σ = ∅ ∧
      (∀ q, σ'.cell q = σ.cell q) := by
  obtain ⟨σ', hrun⟩ := seg_run_some keep (.prod r j') (.prod (.rmw last)) σ hI
  have hfoot := foot_ok keep (.prod r j') (.prod (.rmw last)) hI σ
  have hR : ((stagesOf keep (.prod r j')).program.segment (.prod (.rmw last))).reads σ = ∅ := by
    ext q; simp only [Set.mem_empty_iff_false, iff_false]
    intro hq; have := hfoot.1 q hq; simp [footR] at this
  have hW : ((stagesOf keep (.prod r j')).program.segment (.prod (.rmw last))).writes σ = ∅ := by
    ext q; simp only [Set.mem_empty_iff_false, iff_false]
    intro hq; have := hfoot.2 q hq; simp [footW] at this
  have hfr : ∀ q, σ'.cell q = σ.cell q := fun q =>
    ((stagesOf_good keep (.prod r j')).footprints (.prod (.rmw last))).frame σ σ' hrun q (by rw [hW]; exact id)
  exact ⟨σ', hrun, hR, hW, hfr⟩

/-- Helper: `Segment.ofStmts` execution for our compiled producer Cut 0 (`gemmCut0Code`). -/
private theorem compiledProd_cut0_exec (keep relOnly : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (r j : Fin 2) (init σ : DistState)
    (hv : CompiledGemmValidInit (effKeep keep relOnly) cfg bp rs exp init)
    (hpid : (σ.view (gemmProd r j)).pids 0 = j.val)
    (hin : ∀ q, IsGemmInputAddr q → σ.cell q = init.cell q)
    (hund : (σ.view (gemmProd r j)).undef = (init.view (gemmProd r j)).undef) :
    ∃ σ', ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).run σ = some σ' ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).reads σ ⊆
        {q | IsGemmInputAddr q ∧ q.space = .global r.val} ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).writes σ =
        {inAddr r (2 * (bp r j).val), inAddr r (2 * (bp r j).val + 1)} ∧
      GemmProdGuard (σ'.view (gemmProd r j)) ∧
      (∀ b, b ≠ gemmProd r j → DistState.SameLocal b σ σ') ∧
      (σ'.view (gemmProd r j)).undef = (σ.view (gemmProd r j)).undef ∧
      σ'.cell (inAddr r (2 * (bp r j).val)) = fp16Cell (gemmLaneRow (effKeep keep relOnly) cfg bp exp init r (2 * (bp r j).val)) ∧
      σ'.cell (inAddr r (2 * (bp r j).val + 1)) = fp16Cell (gemmLaneRow (effKeep keep relOnly) cfg bp exp init r (2 * (bp r j).val + 1)) ∧
      (∀ q, q ≠ inAddr r (2 * (bp r j).val) → q ≠ inAddr r (2 * (bp r j).val + 1) → σ'.cell q = σ.cell q) ∧
      GemmCut0Ready j (σ.view (gemmProd r j)) := by
  rcases hv with ⟨_, _, _, _, _, _, _, hM, hG, hE⟩
  have hM' : i32MemVal (σ.view (gemmProd r j)) "M_ptr" 0 = 4 := by
    unfold i32MemVal BlockState.readMemValue BlockState.readMemAs BlockState.readMemTyped
    have h1 := (hin (mCell r.val) (Or.inl rfl)).trans (hM r)
    simp only [mCell] at h1
    rw [gemmProd_view_mem_global r j "M_ptr" 0 σ (Or.inl (Or.inl rfl)), h1]; rfl
  have hG' : ∀ i : Fin 2, i32MemVal (σ.view (gemmProd r j)) "gather_index_ptr" (2 * j.val + i.val) =
      ((gatherRow bp rs r j i).val : Int) := fun i => by
    unfold i32MemVal BlockState.readMemValue BlockState.readMemAs BlockState.readMemTyped
    have h1 := (hin (gatherCell r.val (2 * j.val + i.val)) (Or.inr (Or.inl rfl))).trans (hG r j i)
    simp only [gatherCell] at h1
    rw [gemmProd_view_mem_global r j "gather_index_ptr" _ σ (Or.inl (Or.inr (Or.inl rfl))), h1]; rfl
  have hE' : i32MemVal (σ.view (gemmProd r j)) "expert_index_ptr" j.val = (exp r j : Int) := by
    unfold i32MemVal BlockState.readMemValue BlockState.readMemAs BlockState.readMemTyped
    have h1 := (hin (expertCell r.val j.val) (Or.inr (Or.inr (Or.inl rfl)))).trans (hE r j)
    simp only [expertCell] at h1
    rw [gemmProd_view_mem_global r j "expert_index_ptr" _ σ (Or.inl (Or.inr (Or.inr (Or.inl rfl)))), h1]; rfl
  have hready : GemmCut0Ready j (σ.view (gemmProd r j)) :=
    ⟨hpid, hM', ⟨gatherRow bp rs r j, gatherRow_ne bp rs r j, hG'⟩, ⟨exp r j, hE'⟩⟩
  obtain ⟨s2, hs2_step, hs2_pids, hs2_undef, hs2_np, hs2_guard, _, _, hs2_out, hs2_fr, hs2_r, hs2_w⟩ :=
    gemmCut0_step_and_foot (effKeep keep relOnly) cfg j (σ.view (gemmProd r j)) hpid hM'
      (gatherRow bp rs r j) (gatherRow_ne bp rs r j) hG' (exp r j) hE'
  have hcut := gemmProd_seg_counter_eq keep relOnly cfg r j σ hready
  let σ' := σ.setView (gemmProd r j) s2
  have hrun_of : (Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).run σ = some σ' := by
    simp [Segment.ofStmts, hs2_step, σ']
  have hW_of : (Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).writes σ =
      {inAddr r (2 * (bp r j).val), inAddr r (2 * (bp r j).val + 1)} := by
    ext q
    simp only [Segment.ofStmts, hs2_w, Set.mem_image, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨rg, off⟩, (h0 | h1), rfl⟩
      · cases h0
        rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))]
        have : (gatherRow bp rs r j 0).val = 2 * (bp r j).val ∨ (gatherRow bp rs r j 0).val = 2 * (bp r j).val + 1 := by
          cases hrs : rs r j <;> simp [gatherRow, hrs]
        rcases this with h | h <;> simp [inAddr, h]
      · cases h1
        rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))]
        have : (gatherRow bp rs r j 1).val = 2 * (bp r j).val ∨ (gatherRow bp rs r j 1).val = 2 * (bp r j).val + 1 := by
          cases hrs : rs r j <;> simp [gatherRow, hrs]
        rcases this with h | h <;> simp [inAddr, h]
    · rintro (rfl | rfl)
      · cases hrs : rs r j
        · refine ⟨("input", (gatherRow bp rs r j 0).val), Or.inl rfl, ?_⟩
          rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))]
          simp [gatherRow, hrs, inAddr]
        · refine ⟨("input", (gatherRow bp rs r j 1).val), Or.inr rfl, ?_⟩
          rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))]
          simp [gatherRow, hrs, inAddr]
      · cases hrs : rs r j
        · refine ⟨("input", (gatherRow bp rs r j 1).val), Or.inr rfl, ?_⟩
          rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))]
          simp [gatherRow, hrs, inAddr]
        · refine ⟨("input", (gatherRow bp rs r j 0).val), Or.inl rfl, ?_⟩
          rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))]
          simp [gatherRow, hrs, inAddr]
  have hR_of : (Segment.ofStmts (gemmProd r j) (gemmCut0Code (effKeep keep relOnly) cfg)).reads σ ⊆
      {q | IsGemmInputAddr q ∧ q.space = .global r.val} := by
    intro q hq
    simp only [Segment.ofStmts, Set.mem_image] at hq
    obtain ⟨⟨rg, off⟩, hmem, rfl⟩ := hq
    have hrg := hs2_r hmem
    rw [gemmProd_viewAddr_plain r j rg off (Or.inl hrg)]
    exact ⟨hrg, rfl⟩
  have hG_sub : gemmCut0GuardAddrs r j ⊆ {q | IsGemmInputAddr q ∧ q.space = .global r.val} := by
    intro q hq
    refine ⟨gemmCut0GuardAddrs_subset_input r j hq, ?_⟩
    simp only [gemmCut0GuardAddrs, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
    rcases hq with rfl | rfl | rfl | rfl <;> rfl
  have hval_eq : ∀ row : Nat, ownerBlock bp r row = j →
      scaledLaneGemmVal (effKeep keep relOnly) (σ.view (gemmProd r j)) cfg row (exp r j) =
        gemmLaneRow (effKeep keep relOnly) cfg bp exp init r row := by
    intro row hown
    unfold gemmLaneRow; rw [hown]
    unfold scaledLaneGemmVal laneGemmSum laneA laneB
    have hA : ∀ off, fp16MemVal (σ.view (gemmProd r j)) "A_ptr" off = fp16MemVal (init.view (gemmProd r j)) "A_ptr" off := fun off => by
      simp only [fp16MemVal, BlockState.readMemValue, BlockState.readMemAs,
        gemmProd_view_mem_global r j "A_ptr" off σ (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl rfl))))),
        gemmProd_view_mem_global r j "A_ptr" off init (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl rfl))))),
        hin ⟨.global r.val, "A_ptr", off⟩ (Or.inr (Or.inr (Or.inr (Or.inl rfl))))]
    have hB : ∀ off, fp16MemVal (σ.view (gemmProd r j)) "B_ptr" off = fp16MemVal (init.view (gemmProd r j)) "B_ptr" off := fun off => by
      simp only [fp16MemVal, BlockState.readMemValue, BlockState.readMemAs,
        gemmProd_view_mem_global r j "B_ptr" off σ (by simp [IsGemmInputRegion]),
        gemmProd_view_mem_global r j "B_ptr" off init (by simp [IsGemmInputRegion]),
        hin ⟨.global r.val, "B_ptr", off⟩ (by simp [IsGemmInputAddr, IsGemmInputRegion])]
    have hS : ∀ off, fp32MemVal (σ.view (gemmProd r j)) "A_scale_ptr" off = fp32MemVal (init.view (gemmProd r j)) "A_scale_ptr" off := fun off => by
      simp only [fp32MemVal, BlockState.readMemValue, BlockState.readMemAs,
        gemmProd_view_mem_global r j "A_scale_ptr" off σ (by simp [IsGemmInputRegion]),
        gemmProd_view_mem_global r j "A_scale_ptr" off init (by simp [IsGemmInputRegion]),
        hin ⟨.global r.val, "A_scale_ptr", off⟩ (by simp [IsGemmInputAddr, IsGemmInputRegion])]
    simp only [hA, hB, hS, hund]
  have hcell_out : ∀ i : Fin 2, σ'.cell (inAddr r (gatherRow bp rs r j i).val) =
      fp16Cell (gemmLaneRow (effKeep keep relOnly) cfg bp exp init r (gatherRow bp rs r j i).val) := by
    intro i
    have hv' := cell_view (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl σ' (inAddr r (gatherRow bp rs r j i).val)
      (ViewName.visible_global (gemmProd r j) r.val "input" _)
    have hn : ViewName.ofSpace (gemmProd r j) (.global r.val) "input" = "input" := by
      fin_cases r <;> fin_cases j <;> rfl
    simp only [inAddr] at hv' ⊢
    rw [hn] at hv'
    rw [hv', view_setView_mem (c := ⟨r.val, [j.val]⟩) rfl σ s2, hs2_out i,
        hval_eq _ (ownerBlock_gatherRow bp rs r j i)]
  have hrow0 : σ'.cell (inAddr r (2 * (bp r j).val)) = fp16Cell (gemmLaneRow (effKeep keep relOnly) cfg bp exp init r (2 * (bp r j).val)) := by
    cases hrs : rs r j
    · simpa [gatherRow, hrs] using hcell_out 0
    · simpa [gatherRow, hrs] using hcell_out 1
  have hrow1 : σ'.cell (inAddr r (2 * (bp r j).val + 1)) = fp16Cell (gemmLaneRow (effKeep keep relOnly) cfg bp exp init r (2 * (bp r j).val + 1)) := by
    cases hrs : rs r j
    · simpa [gatherRow, hrs] using hcell_out 1
    · simpa [gatherRow, hrs] using hcell_out 0
  have hfs := gemmProdProgramMode_footprintSound keep relOnly cfg r j .counter
  have hrun_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).run σ = some σ' := by
    simp only [gemmProdProgramMode, if_pos hready, hcut.1]; exact hrun_of
  have hW_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .counter).writes σ =
      {inAddr r (2 * (bp r j).val), inAddr r (2 * (bp r j).val + 1)} := by
    simp only [gemmProdProgramMode, if_pos hready, hcut.2.2.1]; exact hW_of
  refine ⟨σ', hrun_prog, ?_, hW_prog, ?_, fun b hne => sameLocal_setView_ne σ hne s2,
      ?_, hrow0, hrow1, ?_, hready⟩
  · simp only [gemmProdProgramMode, if_pos hready, hcut.2.1]
    exact Set.union_subset hR_of hG_sub
  · rcases hs2_guard with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    have hrg := view_setView_regs (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl σ s2
    exact ⟨⟨hrg ▸ h1a, fun dt sh hne => hrg ▸ h1b dt sh hne⟩,
           ⟨hrg ▸ h2a, fun dt sh hne => hrg ▸ h2b dt sh hne⟩,
           ⟨hrg ▸ h3a, fun dt sh hne => hrg ▸ h3b dt sh hne⟩⟩
  · dsimp only [σ']
    rw [DistState.view_eq_subView, DistState.view_eq_subView, DistState.setView_eq_setSubView,
        DistState.subView_setSubView σ (c := ⟨r.val, [j.val]⟩) rfl]
    exact (subView_undef σ (c := ⟨r.val, [j.val]⟩) rfl).symm
  · intro q h0 h1
    exact hfs.frame σ σ' hrun_prog q (by rw [hW_prog]; simp [h0, h1])

/-- Helper: execution & empty footprint for compiled producer Cut 1a (`afterFirst`). -/
private theorem compiledProd_cut1_first_exec (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hg : GemmProdGuard (σ.view (gemmProd r j))) :
    ∃ σ', ((gemmProdProgramMode keep relOnly cfg r j).segment .afterFirst).run σ = some σ' ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .afterFirst).reads σ = ∅ ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .afterFirst).writes σ = ∅ ∧
      (∀ b, b ≠ gemmProd r j → DistState.SameLocal b σ σ') ∧
      (σ'.view (gemmProd r j)).undef = (σ.view (gemmProd r j)).undef ∧
      (∀ q, σ'.cell q = σ.cell q) := by
  obtain ⟨cut, hprep, hcode, _⟩ := gemmProd_cut1_first_prepare (effKeep keep relOnly) cfg r j (σ.view (gemmProd r j)) hg
  have hent := gemm_enter_afterFirst (effKeep keep relOnly) cfg r (σ.view (gemmProd r j))
  have hstep : stepStmts (gemmCut1FirstCode (effKeep keep relOnly) cfg)
      ((gemmProdEntered r j 0 σ).view (gemmProd r j)) = some cut.evaluated.state := by
    rw [gemmProdEntered, view_setView_setReg (c := ⟨r.val, [j.val]⟩) rfl σ]
    rw [← hcode]; exact Cursor.prepare_code_runs hprep hent
  have hfoot := gemmCut1First_foot (effKeep keep relOnly) cfg ((gemmProdEntered r j 0 σ).view (gemmProd r j))
  have hcut := gemmProd_seg_afterFirst_eq (effKeep keep relOnly) cfg r j σ hg
  let σ' := (gemmProdEntered r j 0 σ).setView (gemmProd r j) cut.evaluated.state
  have hσ'_eq : σ' = σ.setView (gemmProd r j) cut.evaluated.state :=
    gemmProdEntered_setView_self r j 0 σ cut.evaluated.state
  have hrun_of : (Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode (effKeep keep relOnly) cfg)).run (gemmProdEntered r j 0 σ) = some σ' := by
    simp [Segment.ofStmts, hstep, σ']
  have hR_of : (Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode (effKeep keep relOnly) cfg)).reads (gemmProdEntered r j 0 σ) = ∅ := by
    simp [Segment.ofStmts, hfoot]
  have hW_of : (Segment.ofStmts (gemmProd r j) (gemmCut1FirstCode (effKeep keep relOnly) cfg)).writes (gemmProdEntered r j 0 σ) = ∅ := by
    simp [Segment.ofStmts, hfoot]
  have hrun_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .afterFirst).run σ = some σ' := by
    simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.1]; exact hrun_of
  have hW_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .afterFirst).writes σ = ∅ := by
    simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.2.2.1]; exact hW_of
  refine ⟨σ', hrun_prog, by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.2.1]; exact hR_of,
    hW_prog, fun b hne => by rw [hσ'_eq]; exact sameLocal_setView_ne σ hne cut.evaluated.state,
    ?_, fun q => (gemmProdProgramMode_footprintSound keep relOnly cfg r j .afterFirst).frame σ σ' hrun_prog q (by rw [hW_prog]; exact id)⟩
  rw [hσ'_eq, DistState.view_eq_subView, DistState.view_eq_subView, DistState.setView_eq_setSubView,
      DistState.subView_setSubView σ (c := ⟨r.val, [j.val]⟩) rfl]
  exact (subView_undef σ (c := ⟨r.val, [j.val]⟩) rfl).symm

/-- Helper: execution & empty footprint for compiled producer Cut 1b (`afterLast`). -/
private theorem compiledProd_cut1_last_exec (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hg : GemmProdGuard (σ.view (gemmProd r j))) :
    ∃ σ', ((gemmProdProgramMode keep relOnly cfg r j).segment .afterLast).run σ = some σ' ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .afterLast).reads σ = ∅ ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .afterLast).writes σ = ∅ ∧
      GemmProdGuard (σ'.view (gemmProd r j)) ∧
      (∀ b, b ≠ gemmProd r j → DistState.SameLocal b σ σ') ∧
      (σ'.view (gemmProd r j)).undef = (σ.view (gemmProd r j)).undef ∧
      (∀ q, σ'.cell q = σ.cell q) := by
  obtain ⟨cut, hprep, hcode, _⟩ := gemmProd_cut1_last_prepare (effKeep keep relOnly) cfg r j (σ.view (gemmProd r j)) hg
  have hent := gemm_enter_afterLast (effKeep keep relOnly) cfg r (σ.view (gemmProd r j))
  have hstep : stepStmts (gemmCut1LastCode (effKeep keep relOnly) cfg)
      ((gemmProdEntered r j 1 σ).view (gemmProd r j)) = some cut.evaluated.state := by
    rw [gemmProdEntered, view_setView_setReg (c := ⟨r.val, [j.val]⟩) rfl σ]
    rw [← hcode]; exact Cursor.prepare_code_runs hprep hent
  have hg_ent : GemmProdGuard ((gemmProdEntered r j 1 σ).view (gemmProd r j)) := by
    rw [gemmProdEntered, view_setView_setReg (c := ⟨r.val, [j.val]⟩) rfl σ]
    rcases hg with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    exact ⟨⟨by simp [BlockState.setReg, h1a], fun dt sh hne => by simp [BlockState.setReg, h1b dt sh hne]⟩,
           ⟨by simp [BlockState.setReg, h2a], fun dt sh hne => by simp [BlockState.setReg, h2b dt sh hne]⟩,
           ⟨by simp [BlockState.setReg, h3a], fun dt sh hne => by simp [BlockState.setReg, h3b dt sh hne]⟩⟩
  have hpres := gemmCut1Last_step_preserves (effKeep keep relOnly) cfg hg_ent hstep
  have hfoot := gemmCut1Last_foot (effKeep keep relOnly) cfg ((gemmProdEntered r j 1 σ).view (gemmProd r j))
  have hcut := gemmProd_seg_afterLast_eq (effKeep keep relOnly) cfg r j σ hg
  let σ' := (gemmProdEntered r j 1 σ).setView (gemmProd r j) cut.evaluated.state
  have hσ'_eq : σ' = σ.setView (gemmProd r j) cut.evaluated.state :=
    gemmProdEntered_setView_self r j 1 σ cut.evaluated.state
  have hrun_of : (Segment.ofStmts (gemmProd r j) (gemmCut1LastCode (effKeep keep relOnly) cfg)).run (gemmProdEntered r j 1 σ) = some σ' := by
    simp [Segment.ofStmts, hstep, σ']
  have hR_of : (Segment.ofStmts (gemmProd r j) (gemmCut1LastCode (effKeep keep relOnly) cfg)).reads (gemmProdEntered r j 1 σ) = ∅ := by
    simp [Segment.ofStmts, hfoot]
  have hW_of : (Segment.ofStmts (gemmProd r j) (gemmCut1LastCode (effKeep keep relOnly) cfg)).writes (gemmProdEntered r j 1 σ) = ∅ := by
    simp [Segment.ofStmts, hfoot]
  have hrun_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .afterLast).run σ = some σ' := by
    simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.1]; exact hrun_of
  have hW_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .afterLast).writes σ = ∅ := by
    simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.2.2.1]; exact hW_of
  refine ⟨σ', hrun_prog, by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.2.1]; exact hR_of,
    hW_prog, ?_, fun b hne => by rw [hσ'_eq]; exact sameLocal_setView_ne σ hne cut.evaluated.state,
    ?_, fun q => (gemmProdProgramMode_footprintSound keep relOnly cfg r j .afterLast).frame σ σ' hrun_prog q (by rw [hW_prog]; exact id)⟩
  · rcases hpres.2.2.2.2 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    have hrg := view_setView_regs (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl (gemmProdEntered r j 1 σ) cut.evaluated.state
    exact ⟨⟨hrg ▸ h1a, fun dt sh hne => hrg ▸ h1b dt sh hne⟩,
           ⟨hrg ▸ h2a, fun dt sh hne => hrg ▸ h2b dt sh hne⟩,
           ⟨hrg ▸ h3a, fun dt sh hne => hrg ▸ h3b dt sh hne⟩⟩
  · rw [hσ'_eq, DistState.view_eq_subView, DistState.view_eq_subView, DistState.setView_eq_setSubView,
        DistState.subView_setSubView σ (c := ⟨r.val, [j.val]⟩) rfl]
    exact (subView_undef σ (c := ⟨r.val, [j.val]⟩) rfl).symm

/-- Helper: execution & exact footprint `{counterAddr r}` for compiled producer Cut 2 (`reset`). -/
private theorem compiledProd_cut2_reset_exec (keep relOnly : Bool) (cfg : D4GemmConfig) (r j : Fin 2)
    (σ : DistState) (hg : GemmProdGuard (σ.view (gemmProd r j))) :
    ∃ σ', ((gemmProdProgramMode keep relOnly cfg r j).segment .reset).run σ = some σ' ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .reset).reads σ = ∅ ∧
      ((gemmProdProgramMode keep relOnly cfg r j).segment .reset).writes σ = {counterAddr r.val} ∧
      (∀ b, b ≠ gemmProd r j → DistState.SameLocal b σ σ') ∧
      (σ'.view (gemmProd r j)).undef = (σ.view (gemmProd r j)).undef ∧
      σ'.cell (counterAddr r.val) = .of .int 0 ∧
      (∀ q, q ≠ counterAddr r.val → σ'.cell q = σ.cell q) := by
  let s2 := (σ.view (gemmProd r j)).writeMemTyped .int "counter" 0 0
  have hs2_step : stepStmts (gemmResetStmts (effKeep keep relOnly) cfg) (σ.view (gemmProd r j)) = some s2 :=
    gemmReset_step (effKeep keep relOnly) cfg (σ.view (gemmProd r j)) hg
  have hs2_cnt : s2.mem "counter" 0 = .of .int 0 := by
    simp [s2, BlockState.writeMemTyped, BlockState.writeMemAs]
  have hfoot := gemmReset_foot (effKeep keep relOnly) cfg (σ.view (gemmProd r j)) hg
  have hcut := gemmProd_seg_reset_eq (effKeep keep relOnly) cfg r j σ hg
  let σ' := σ.setView (gemmProd r j) s2
  have hrun_of : (Segment.ofStmts (gemmProd r j) (gemmResetStmts (effKeep keep relOnly) cfg)).run σ = some σ' := by
    simp [Segment.ofStmts, hs2_step, σ']
  have hR_of : (Segment.ofStmts (gemmProd r j) (gemmResetStmts (effKeep keep relOnly) cfg)).reads σ = ∅ := by
    simp [Segment.ofStmts, hfoot]
  have hW_of : (Segment.ofStmts (gemmProd r j) (gemmResetStmts (effKeep keep relOnly) cfg)).writes σ = {counterAddr r.val} := by
    ext q
    simp only [Segment.ofStmts, hfoot, Set.mem_image, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨rg, off⟩, heq, rfl⟩
      cases heq
      rw [gemmProd_viewAddr_plain r j "counter" 0 (Or.inr (Or.inr (Or.inl rfl)))]; rfl
    · rintro rfl
      exact ⟨("counter", 0), rfl, gemmProd_viewAddr_plain r j "counter" 0 (Or.inr (Or.inr (Or.inl rfl)))⟩
  have hrun_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .reset).run σ = some σ' := by
    simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.1]; exact hrun_of
  have hW_prog : ((gemmProdProgramMode keep relOnly cfg r j).segment .reset).writes σ = {counterAddr r.val} := by
    simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.2.2.1]; exact hW_of
  have hcnt : σ'.cell (counterAddr r.val) = .of .int 0 := by
    have hv' := cell_view (a := gemmProd r j) (c := ⟨r.val, [j.val]⟩) rfl σ' (counterAddr r.val)
      (ViewName.visible_global (gemmProd r j) r.val "counter" 0)
    have hn : ViewName.ofSpace (gemmProd r j) (.global r.val) "counter" = "counter" := by
      fin_cases r <;> fin_cases j <;> rfl
    simp only [counterAddr] at hv' ⊢
    rw [hn] at hv'
    rw [hv', view_setView_mem (c := ⟨r.val, [j.val]⟩) rfl σ s2]; exact hs2_cnt
  refine ⟨σ', hrun_prog, by simp only [gemmProdProgramMode, gemmCursorOfMode, if_pos hg, hcut.2.1]; exact hR_of,
    hW_prog, fun b hne => sameLocal_setView_ne σ hne s2,
    ?_, hcnt,
    fun q hne => (gemmProdProgramMode_footprintSound keep relOnly cfg r j .reset).frame σ σ' hrun_prog q (by rw [hW_prog]; simp [hne])⟩
  dsimp only [σ']
  rw [DistState.view_eq_subView, DistState.view_eq_subView, DistState.setView_eq_setSubView,
      DistState.subView_setSubView σ (c := ⟨r.val, [j.val]⟩) rfl]
  exact (subView_undef σ (c := ⟨r.val, [j.val]⟩) rfl).symm

private theorem gemmProd_accessible_ownRank (keep relOnly : Bool) (cfg : D4GemmConfig) (w : CellWrites)
    (r j : Fin 2) (reg : RegionName) (off : Nat) :
    AccessibleAt (compiledGemmLaunchMode keep relOnly cfg w).symm (gemmProd r j) ⟨.global r.val, reg, off⟩ := by
  refine ⟨(ViewName.visible_iff_accessible (gemmProd r j) ⟨.global r.val, reg, off⟩).mp ?_, Or.inl rfl⟩
  exact ViewName.visible_global (gemmProd r j) r.val reg off

/-- Helper: map `WhoG` ↔ `Who` under `blockPerm`. -/
private def mapWhoG (bp : Fin 2 → Fin 2 ≃ Fin 2) : WhoG → Who
  | .prod r j => .prod r (bp r j)
  | .cta r => .cta r
  | .lane r t => .lane r t

private def unmapWho (bp : Fin 2 → Fin 2 ≃ Fin 2) : Who → WhoG
  | .prod r j' => .prod r ((bp r).symm j')
  | .cta r => .cta r
  | .lane r t => .lane r t

private theorem mapWhoG_agent (bp : Fin 2 → Fin 2 ≃ Fin 2) (x : WhoG) :
    (mapWhoG bp x).agent = simMapAgent bp x.agent := by
  cases x with
  | prod r j => simp [mapWhoG, Who.agent, WhoG.agent, simMapAgent_prod]
  | cta r => rfl
  | lane r t => rfl

private theorem mapWhoG_unmapWho (bp : Fin 2 → Fin 2 ≃ Fin 2) (w : Who) :
    mapWhoG bp (unmapWho bp w) = w := by
  cases w with
  | prod r j' => simp [mapWhoG, unmapWho]
  | cta r => rfl
  | lane r t => rfl

private theorem unmapWho_mapWhoG (bp : Fin 2 → Fin 2 ≃ Fin 2) (x : WhoG) :
    unmapWho bp (mapWhoG bp x) = x := by
  cases x with
  | prod r j => simp [mapWhoG, unmapWho]
  | cta r => rfl
  | lane r t => rfl

private theorem simRel_pc_whoG {keep cfg bp rs exp w init s u}
    (hsim : SimRel keep cfg bp rs exp w init s u) (x : WhoG) :
    CurSim bp (s.pc x.agent) (u.pc (mapWhoG bp x).agent) := by
  cases x with
  | prod r j => exact hsim.pcProd r j
  | cta r => exact hsim.pcCta r
  | lane r t => exact hsim.pcLane r t

private theorem curSim_ready_fwd {bp c1 c2 p1} (hc : CurSim bp c1 c2) (h1 : c1 = some (.ready p1)) :
    c2 = some (.ready (mapGemmPC p1)) := by
  subst h1; cases c2 with
  | none => cases hc
  | some cur => cases cur with
    | ready p2 => simp [CurSim] at hc; subst hc; rfl
    | waiting _ _ _ => cases hc

private theorem curSim_waiting_fwd {bp c1 c2 h1 t1 k1} (hc : CurSim bp c1 c2) (h : c1 = some (.waiting h1 t1 k1)) :
    ∃ k2, c2 = some (.waiting (mapEmit (simMapAgent bp) h1) (t1.map (mapEmit (simMapAgent bp))) k2) ∧
      ∀ vs, k2 vs ≠ .prod .stuck → k2 vs = mapGemmPC (k1 vs) := by
  subst h; cases c2 with
  | none => cases hc
  | some cur => cases cur with
    | ready _ => cases hc
    | waiting h2 t2 k2 =>
      rcases hc with ⟨rfl, rfl, hk⟩
      exact ⟨k2, rfl, hk⟩

private theorem curSim_ready_back {bp c1 c2 p2} (hc : CurSim bp c1 c2) (h2 : c2 = some (.ready p2)) :
    ∃ p1, c1 = some (.ready p1) ∧ p2 = mapGemmPC p1 := by
  subst h2; cases c1 with
  | none => cases hc
  | some cur => cases cur with
    | ready p1 => exact ⟨p1, rfl, hc⟩
    | waiting _ _ _ => cases hc

private theorem curSim_waiting_back {bp c1 c2 h2 t2 k2} (hc : CurSim bp c1 c2) (h : c2 = some (.waiting h2 t2 k2)) :
    ∃ h1 t1 k1, c1 = some (.waiting h1 t1 k1) ∧
      h2 = mapEmit (simMapAgent bp) h1 ∧ t2 = t1.map (mapEmit (simMapAgent bp)) ∧
      ∀ vs, k2 vs ≠ .prod .stuck → k2 vs = mapGemmPC (k1 vs) := by
  subst h; cases c1 with
  | none => cases hc
  | some cur => cases cur with
    | ready _ => cases hc
    | waiting h1 t1 k1 =>
      rcases hc with ⟨hh, ht, hk⟩
      exact ⟨h1, t1, k1, rfl, hh, ht, hk⟩

private theorem simRel_complete_iff {keep cfg bp rs exp w init s u}
    (hsim : SimRel keep cfg bp rs exp w init s u) :
    Complete s ↔ Complete u := by
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  have huU := uinv_run hrunU
  constructor
  · intro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, fun o ho => by simp [hsim.pendU] at ho⟩
    cases hw : who? a with
    | none =>
      by_contra hne
      obtain ⟨y, hy⟩ := huU.2.1 a hne
      rw [hy, who?_agent] at hw; cases hw
    | some y =>
      have ha := eq_of_who? hw; subst ha
      have hcur := simRel_pc_whoG hsim (unmapWho bp y)
      rw [mapWhoG_unmapWho, hpc _] at hcur
      cases h : u.pc y.agent with
      | none => rfl
      | some _ => rw [h] at hcur; simp [CurSim] at hcur
  · intro ⟨hpc, _⟩
    refine ⟨fun a => ?_, fun o ho => by simp [hsim.pendG] at ho⟩
    cases hw : whoG? a with
    | none =>
      by_contra hne
      obtain ⟨x, hx⟩ := hsim.pcDom a (Option.isSome_iff_ne_none.mpr hne)
      rw [hx, whoG?_agent] at hw; cases hw
    | some x =>
      have ha := eq_of_whoG? hw; subst ha
      have hcur := simRel_pc_whoG hsim x
      rw [hpc _] at hcur
      cases h : s.pc x.agent with
      | none => rfl
      | some _ => rw [h] at hcur; simp [CurSim] at hcur

/-- Helper: `HistSim` appends cleanly for one occurrence or a list of mapped issued emissions. -/
private theorem histSim_append_one {bp h1 h2 x y} (hh : HistSim bp h1 h2) (ho : OccSim bp x y) :
    HistSim bp (h1 ++ [x]) (h2 ++ [y]) := by
  refine ⟨by simp [hh.1], fun i hi a b ha hb => ?_⟩
  by_cases hlt : i < h1.length
  · rw [List.getElem?_append_left hlt] at ha
    rw [List.getElem?_append_left (hh.1 ▸ hlt)] at hb
    exact hh.2 i hlt a b ha hb
  · simp only [List.length_append, List.length_singleton] at hi
    have heq : i = h1.length := by omega
    subst heq
    rw [List.getElem?_append_right (Nat.le_refl _)] at ha
    rw [hh.1, List.getElem?_append_right (Nat.le_refl _)] at hb
    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at ha hb
    subst ha hb; exact ho

private theorem histSim_append_issued {bp h1 h2 a1 a2} (hh : HistSim bp h1 h2)
    (ha : a2 = simMapAgent bp a1) (xs : List Emission) :
    HistSim bp (h1 ++ xs.map (Occurrence.issued a1))
      (h2 ++ (xs.map (mapEmit (simMapAgent bp))).map (Occurrence.issued a2)) := by
  induction xs generalizing h1 h2 with
  | nil => simpa using hh
  | cons e es ih =>
    have h1' : h1 ++ (e :: es).map (Occurrence.issued a1) =
        (h1 ++ [Occurrence.issued a1 e]) ++ es.map (Occurrence.issued a1) := by simp [List.append_assoc]
    have h2' : h2 ++ ((e :: es).map (mapEmit (simMapAgent bp))).map (Occurrence.issued a2) =
        (h2 ++ [Occurrence.issued a2 (mapEmit (simMapAgent bp) e)]) ++
          (es.map (mapEmit (simMapAgent bp))).map (Occurrence.issued a2) := by simp [List.append_assoc]
    rw [h1', h2']
    exact ih (histSim_append_one hh ⟨ha, rfl⟩)

/-- Every emission emitted by `compiledGemmLaunch` has no `.initiate`, accesses only cells in
`IsCompiledWrittenRegion` (never `"gemm_out"` or `IsGemmInputAddr`), and its `.word` counter ops
never touch `"gemm_out"` or non-written regions. -/
private def GoodEmit (keep : Bool) (e : Emission) : Prop :=
  (∀ t, e.event ≠ .initiate t) ∧
  (∀ k p md, (k, p, md) ∈ e.event.accesses → IsCompiledWrittenRegion p.region ∧ p.region ≠ "gemm_out") ∧
  (∀ p cmp n md, e.event = .wait (.word p) cmp n md → p.region ≠ "gemm_out") ∧
  (∀ b p, e.event = .bump b → b.counter = .word p → IsCompiledWrittenRegion p.region ∧ p.region ≠ "gemm_out") ∧
  (∀ r : Fin 2, (∀ k md, (k, readyAddr r.val, md) ∈ e.event.accesses → k.writes = Bool.true →
      e.event = .access .store (readyAddr r.val) (.atomic (if keep then .sys else .gpu) .release) ∧
      e.data = .store (.of .nat 1)) ∧
    (∀ b, e.event = .bump b → b.counter ≠ .word (readyAddr r.val))) ∧
  (∀ r : Fin 2, ∀ k md, (k, counterAddr r.val, md) ∈ e.event.accesses → k.writes = Bool.true →
      e.event = .access .update (counterAddr r.val) (.atomic .gpu .acqRel)) ∧
  (∀ r : Fin 2, ∀ b, e.event = .bump b → b.counter ≠ .word (counterAddr r.val)) ∧
  (e.event.AccessibleBy (consumerArgs 0).symmetric e.actor ∧
   e.event.AccessibleBy (consumerArgs 0).symmetric (e.actor))

private theorem grpOfG_goodEmit (keep : Bool) (bp : Fin 2 → Fin 2 ≃ Fin 2)
    (x : WhoG) (p : CompiledGemmPC) {h : Emission} {t : List Emission}
    (hg : grpOfG keep Bool.false x p = some (h, t)) :
    (∀ e ∈ h :: t, GoodEmit keep e ∧
      e.event.AccessibleBy (consumerArgs 0).symmetric (simMapAgent bp e.actor)) ∧
    grpOf keep (mapWhoG bp x) (mapGemmPC p) =
      some (mapEmit (simMapAgent bp) h, t.map (mapEmit (simMapAgent bp))) := by
  cases x with
  | prod r j =>
    cases p with
    | inr _ => simp [grpOfG] at hg
    | inl gpc =>
      cases gpc with
      | counter =>
        simp only [grpOfG, prodGrpMode, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg
        have hev : (gProdCounterMode Bool.false r).head.emission (gemmProd r j) =
            ⟨gemmProd r j, .access .update (counterAddr r.val) (.atomic .gpu .acqRel),
              (AtomicOp.add .nat 1).toValue⟩ := rfl
        refine ⟨?_, ?_⟩
        · intro e he; simp only [List.mem_singleton] at he; subst he
          rw [hev]
          refine ⟨⟨(fun _ h => by cases h), ?_,
            (fun _ _ _ _ h => by cases h),
            (fun _ _ h => by cases h),
            (fun r' => ⟨(fun k md hm _ => by simp [Event.accesses, counterAddr, readyAddr] at hm),
              (fun _ h => by cases h)⟩),
            (fun r' k md hm _ => by
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
              obtain ⟨_, hp, _⟩ := hm
              have : r' = r := counterAddr_inj hp; subst this; rfl),
            (fun _ _ h => by cases h), ?_, ?_⟩, ?_⟩
          · intro k p md hm
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            obtain ⟨_, rfl, _⟩ := hm
            exact ⟨Or.inr (Or.inr (Or.inl rfl)), by simp [counterAddr]⟩
          · intro k p md hm
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            obtain ⟨_, rfl, _⟩ := hm
            exact ⟨(ViewName.visible_iff_accessible _ _).mp (ViewName.visible_global (gemmProd r j) r.val "counter" 0), Or.inl rfl⟩
          · intro k p md hm
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            obtain ⟨_, rfl, _⟩ := hm
            exact ⟨(ViewName.visible_iff_accessible _ _).mp (ViewName.visible_global (gemmProd r j) r.val "counter" 0), Or.inl rfl⟩
          · intro k p md hm
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
            obtain ⟨_, rfl, _⟩ := hm
            rw [simMapAgent_prod]
            refine ⟨(ViewName.visible_iff_accessible _ _).mp (prod_vis r (bp r j) "counter" 0), Or.inl rfl⟩
        · simp only [mapWhoG, mapGemmPC, grpOf, prodGroup_start_eq, mapEmit, hev, simMapAgent_prod]
          rfl
      | afterLast =>
        simp only [grpOfG, prodGrpMode, effKeep, Bool.not_false, Bool.and_true, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg
        refine ⟨?_, ?_⟩
        · intro e he; simp only [List.mem_singleton] at he; subst he
          refine ⟨⟨(fun _ h => by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event] at h), ?_,
            (fun _ _ _ _ h => by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event] at h),
            (fun _ _ h => by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event] at h),
            (fun r' => ⟨(fun k md hm _ => by
              cases keep <;>
                (simp only [gProdReady, SiteEvent.emission, SiteEvent.event, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm;
                 obtain ⟨rfl, hp, rfl⟩ := hm;
                 have hr' : r' = r := by
                   simp only [readyAddr, Addr.mk.injEq, Space.global.injEq, and_true] at hp
                   exact Fin.ext hp
                 subst hr'; exact ⟨rfl, rfl⟩)),
              (fun _ h => by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event] at h)⟩),
            (fun r' k md hm _ => by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event, Event.accesses, readyAddr, counterAddr] at hm),
            (fun _ _ h => by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event] at h), ?_, ?_⟩, ?_⟩
          · intro k p md hm
            cases keep <;>
              (simp only [gProdReady, SiteEvent.emission, SiteEvent.event, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm;
               obtain ⟨_, rfl, _⟩ := hm;
               exact ⟨Or.inr (Or.inr (Or.inr (Or.inl rfl))), by simp [readyAddr]⟩)
          · intro k p md hm
            cases keep <;>
              (simp only [gProdReady, SiteEvent.emission, SiteEvent.event, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm;
               obtain ⟨_, rfl, _⟩ := hm;
               exact ⟨(ViewName.visible_iff_accessible _ _).mp (ViewName.visible_global (gemmProd r j) r.val "ready" 0), Or.inl rfl⟩)
          · intro k p md hm
            cases keep <;>
              (simp only [gProdReady, SiteEvent.emission, SiteEvent.event, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm;
               obtain ⟨_, rfl, _⟩ := hm;
               exact ⟨(ViewName.visible_iff_accessible _ _).mp (ViewName.visible_global (gemmProd r j) r.val "ready" 0), Or.inl rfl⟩)
          · intro k p md hm
            cases keep <;>
              (simp only [gProdReady, SiteEvent.emission, SiteEvent.event, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm;
               obtain ⟨_, rfl, _⟩ := hm;
               rw [show ((gProdReady _ r).head.emission (gemmProd r j)).actor = gemmProd r j from rfl, simMapAgent_prod];
               refine ⟨(ViewName.visible_iff_accessible _ _).mp (prod_vis r (bp r j) "ready" 0), Or.inl rfl⟩)
        · simp only [mapWhoG, mapGemmPC, grpOf, prodGroup_ready_eq, mapEmit]
          congr 2
          cases keep <;> simp [effKeep, gProdReady, SiteEvent.emission, SiteEvent.event, simMapAgent_prod]
      | afterFirst | reset => simp [grpOfG, prodGrpMode] at hg
  | cta r =>
    cases p with
    | inl _ => simp [grpOfG] at hg
    | inr cpc =>
      have hg' : grpOf keep (.cta r) cpc = some (h, t) := by simpa [grpOfG, effKeep] using hg
      have hact : ∀ e ∈ h :: t, e.actor = ctaAgent r :=
        fun e he => (groupOf_ok keep (.cta r) cpc hg' []).actor e he
      have hmapList : ∀ (xs : List Emission), (∀ e ∈ xs, e.actor = ctaAgent r) → xs.map (mapEmit (simMapAgent bp)) = xs := by
        intro xs hxs
        induction xs with
        | nil => rfl
        | cons e es ih =>
          have ha := hxs e List.mem_cons_self
          have hrest := ih (fun e' he' => hxs e' (List.mem_cons_of_mem _ he'))
          cases e with | mk a ev d => dsimp only at ha; subst ha; simp [mapEmit, simMapAgent_cta, hrest]
      have hmap : mapEmit (simMapAgent bp) h = h ∧ t.map (mapEmit (simMapAgent bp)) = t := by
        refine ⟨?_, hmapList t (fun e he => hact e (List.mem_cons_of_mem _ he))⟩
        have ha := hact h List.mem_cons_self
        cases h with | mk a ev d => dsimp only at ha; subst ha; rfl
      refine ⟨?_, by simp only [mapWhoG, mapGemmPC, hmap.1, hmap.2]; exact hg'⟩
      intro e he
      have ha := hact e he
      have hacc : e.event.AccessibleBy (consumerArgs 0).symmetric e.actor := grp_acc keep (.cta r) cpc hg' e he
      have hev_cases :
          (e.event = readyWait r.val ∨
            e.event = .bump ⟨.rendezvous (2 * r.val), .add, 1, .atomic .gpu .release⟩) ∨
          e.event = .wait (.rendezvous (2 * r.val)) .ge 1 (.atomic .gpu .acquire) ∨
          e.event = ctaEntry perCta ⟨r.val, [0]⟩ ∨
          e.event = ctaExit perCta ⟨r.val, [0]⟩ 1 2 := by
        cases cpc with
        | cta s =>
          cases s <;> simp [grpOf, PC.cta?, cpcGroup] at hg'
          · obtain ⟨rfl, rfl⟩ := hg'; simp only [List.mem_singleton] at he; subst he; exact Or.inl (Or.inl rfl)
          · obtain ⟨rfl, rfl⟩ := hg'; simp only [List.mem_singleton] at he; subst he; exact Or.inl (Or.inr rfl)
          · obtain ⟨rfl, rfl⟩ := hg'; simp only [List.mem_singleton] at he; subst he; exact Or.inr (Or.inl rfl)
          · obtain ⟨rfl, rfl⟩ := hg'; simp only [List.mem_singleton] at he; subst he; exact Or.inr (Or.inr (Or.inl rfl))
          · obtain ⟨rfl, rfl⟩ := hg'; simp only [List.mem_singleton] at he; subst he; exact Or.inr (Or.inr (Or.inr rfl))
        | _ => simp [grpOf, PC.cta?] at hg'
      refine ⟨⟨(groupOf_ok keep (.cta r) cpc hg' []).noInit e he, ?_, ?_, ?_, ?_, ?_, ?_, hacc, hacc⟩, by rw [ha, simMapAgent_cta, ← ha]; exact hacc⟩
      · intro k p md hm
        rcases hev_cases with (h' | h') | h' | h' | h'
        · simp [h', readyWait, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion, readyAddr], by simp [readyAddr]⟩
        · simp [h', Event.accesses, Bump.accesses] at hm
        · simp [h', Event.accesses] at hm
        · simp [h', ctaEntry, perCta, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion], by simp⟩
        · simp [h', ctaExit, perCta, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion], by simp⟩
      · intro p cmp n md h'
        rcases hev_cases with (heq | heq) | heq | heq | heq
        · simp [heq, readyWait] at h'; obtain ⟨rfl, _⟩ := h'; simp [readyAddr]
        · simp [heq] at h'
        · simp [heq] at h'
        · simp [heq, ctaEntry] at h'
        · simp [heq, ctaExit, perCta] at h'; obtain ⟨rfl, _⟩ := h'; simp
      · intro b p h' hb
        rcases hev_cases with (heq | heq) | heq | heq | heq
        · simp [heq, readyWait] at h'
        · simp [heq] at h'; subst h'; simp at hb
        · simp [heq] at h'
        · simp [heq, ctaEntry] at h'; subst h'; simp [perCta] at hb; subst hb
          exact ⟨by simp [IsCompiledWrittenRegion], by simp⟩
        · simp [heq, ctaExit] at h'
      · intro r'
        refine ⟨fun k md hm hw => ?_, fun b h' hb => ?_⟩
        · rcases hev_cases with (heq | heq) | heq | heq | heq
          · simp [heq, readyWait, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
          · simp [heq, Event.accesses, Bump.accesses] at hm
          · simp [heq, Event.accesses] at hm
          · simp [heq, ctaEntry, perCta, Event.accesses, Bump.accesses, readyAddr] at hm
          · simp [heq, ctaExit, perCta, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
        · rcases hev_cases with (heq | heq) | heq | heq | heq
          · simp [heq, readyWait] at h'
          · simp [heq] at h'; subst h'; simp at hb
          · simp [heq] at h'
          · simp [heq, ctaEntry] at h'; subst h'; simp [perCta, readyAddr] at hb
          · simp [heq, ctaExit] at h'
      · intro r' k md hm hw
        rcases hev_cases with (heq | heq) | heq | heq | heq
        · simp [heq, readyWait, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
        · simp [heq, Event.accesses, Bump.accesses] at hm
        · simp [heq, Event.accesses] at hm
        · simp [heq, ctaEntry, perCta, Event.accesses, Bump.accesses, counterAddr] at hm
        · simp [heq, ctaExit, perCta, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
      · intro r' b h' hb
        rcases hev_cases with (heq | heq) | heq | heq | heq
        · simp [heq, readyWait] at h'
        · simp [heq] at h'; subst h'; simp at hb
        · simp [heq] at h'
        · simp [heq, ctaEntry] at h'; subst h'; simp [perCta, counterAddr] at hb
        · simp [heq, ctaExit] at h'
  | lane r t' =>
    cases p with
    | inl _ => simp [grpOfG] at hg
    | inr cpc =>
      have hg' : grpOf keep (.lane r t') cpc = some (h, t) := by simpa [grpOfG, effKeep] using hg
      have hact : ∀ e ∈ h :: t, e.actor = laneAgent r t' :=
        fun e he => (groupOf_ok keep (.lane r t') cpc hg' []).actor e he
      have hmapList : ∀ (xs : List Emission), (∀ e ∈ xs, e.actor = laneAgent r t') → xs.map (mapEmit (simMapAgent bp)) = xs := by
        intro xs hxs
        induction xs with
        | nil => rfl
        | cons e es ih =>
          have ha := hxs e List.mem_cons_self
          have hrest := ih (fun e' he' => hxs e' (List.mem_cons_of_mem _ he'))
          cases e with | mk a ev d => dsimp only at ha; subst ha; simp [mapEmit, simMapAgent_lane, hrest]
      have hmap : mapEmit (simMapAgent bp) h = h ∧ t.map (mapEmit (simMapAgent bp)) = t := by
        refine ⟨?_, hmapList t (fun e he => hact e (List.mem_cons_of_mem _ he))⟩
        have ha := hact h List.mem_cons_self
        cases h with | mk a ev d => dsimp only at ha; subst ha; rfl
      refine ⟨?_, by simp only [mapWhoG, mapGemmPC, hmap.1, hmap.2]; exact hg'⟩
      intro e he
      have ha := hact e he
      have hacc : e.event.AccessibleBy (consumerArgs 0).symmetric e.actor := grp_acc keep (.lane r t') cpc hg' e he
      have hev_cases :
          e.event = threadEntry perCta ⟨r.val, [0]⟩ 1 ∨
          e.event = .wait (.word (A2AConsumerRun.symmBarrier t'.val r.val)) .eq 0 (sysMode .relaxed) ∨
          e.event = .bump ⟨.word (A2AConsumerRun.symmBarrier t'.val r.val), .set, 1, sysMode .release⟩ ∨
          e.event = .wait (.word (A2AConsumerRun.symmBarrier r.val t'.val)) .eq 1 (sysMode .acquire) ∨
          e.event = .bump ⟨.word (A2AConsumerRun.symmBarrier r.val t'.val), .set, 0, sysMode .relaxed⟩ ∨
          e.event = .bump ⟨.phase ⟨r.val, [0]⟩ 0, .add, 1, .atomic .cta .release⟩ ∨
          e.event = .wait (.phase ⟨r.val, [0]⟩ 0) .ge 2 (.atomic .cta .acquire) ∨
          e.event = threadExit perCta ⟨r.val, [0]⟩ := by
        cases cpc with
        | lane i =>
          have hi : i < 6 := by
            by_contra hge
            have : (k11Groups r t')[i]? = none := List.getElem?_eq_none (by simp [k11Groups]; omega)
            simp [grpOf, PC.lane?, laneGroup, this] at hg'
          obtain ⟨k, rfl⟩ : ∃ k : Fin 6, k.val = i := ⟨⟨i, hi⟩, rfl⟩
          fin_cases k <;>
            simp [grpOf, PC.lane?, laneGroup, k11Groups] at hg' <;>
            (obtain ⟨rfl, rfl⟩ := hg'; simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at he;
             first | (subst he; simp) | (rcases he with rfl | rfl <;> simp))
        | _ => simp [grpOf, PC.lane?] at hg'
      refine ⟨⟨(groupOf_ok keep (.lane r t') cpc hg' []).noInit e he, ?_, ?_, ?_, ?_, ?_, ?_, hacc, hacc⟩, by rw [ha, simMapAgent_lane, ← ha]; exact hacc⟩
      · intro k p md hm
        rcases hev_cases with h' | h' | h' | h' | h' | h' | h' | h'
        · simp [h', threadEntry, perCta, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion], by simp⟩
        · simp [h', Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion, A2AConsumerRun.symmBarrier], by simp [A2AConsumerRun.symmBarrier]⟩
        · simp [h', Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion, A2AConsumerRun.symmBarrier], by simp [A2AConsumerRun.symmBarrier]⟩
        · simp [h', Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion, A2AConsumerRun.symmBarrier], by simp [A2AConsumerRun.symmBarrier]⟩
        · simp [h', Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion, A2AConsumerRun.symmBarrier], by simp [A2AConsumerRun.symmBarrier]⟩
        · simp [h', Event.accesses, Bump.accesses] at hm
        · simp [h', Event.accesses] at hm
        · simp [h', threadExit, perCta, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact ⟨by simp [IsCompiledWrittenRegion], by simp⟩
      · intro p cmp n md h'
        rcases hev_cases with heq | heq | heq | heq | heq | heq | heq | heq
        · simp [heq, threadEntry, perCta] at h'; obtain ⟨rfl, _⟩ := h'; simp
        · simp [heq] at h'; obtain ⟨rfl, _⟩ := h'; simp [A2AConsumerRun.symmBarrier]
        · simp [heq] at h'
        · simp [heq] at h'; obtain ⟨rfl, _⟩ := h'; simp [A2AConsumerRun.symmBarrier]
        · simp [heq] at h'
        · simp [heq] at h'
        · simp [heq] at h'
        · simp [heq, threadExit] at h'
      · intro b p h' hb
        rcases hev_cases with heq | heq | heq | heq | heq | heq | heq | heq
        · simp [heq, threadEntry] at h'
        · simp [heq] at h'
        · simp [heq] at h'; subst h'; simp at hb; subst hb
          exact ⟨by simp [IsCompiledWrittenRegion, A2AConsumerRun.symmBarrier], by simp [A2AConsumerRun.symmBarrier]⟩
        · simp [heq] at h'
        · simp [heq] at h'; subst h'; simp at hb; subst hb
          exact ⟨by simp [IsCompiledWrittenRegion, A2AConsumerRun.symmBarrier], by simp [A2AConsumerRun.symmBarrier]⟩
        · simp [heq] at h'; subst h'; simp at hb
        · simp [heq] at h'
        · simp [heq, threadExit] at h'; subst h'; simp [perCta] at hb; subst hb
          exact ⟨by simp [IsCompiledWrittenRegion], by simp⟩
      · intro r'
        refine ⟨fun k md hm hw => ?_, fun b h' hb => ?_⟩
        · rcases hev_cases with heq | heq | heq | heq | heq | heq | heq | heq
          · simp [heq, threadEntry, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
          · simp [heq, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
          · simp [heq, Event.accesses, Bump.accesses, readyAddr, A2AConsumerRun.symmBarrier] at hm
          · simp [heq, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
          · simp [heq, Event.accesses, Bump.accesses, readyAddr, A2AConsumerRun.symmBarrier] at hm
          · simp [heq, Event.accesses, Bump.accesses] at hm
          · simp [heq, Event.accesses] at hm
          · simp [heq, threadExit, perCta, Event.accesses, Bump.accesses, readyAddr] at hm
        · rcases hev_cases with heq | heq | heq | heq | heq | heq | heq | heq
          · simp [heq, threadEntry] at h'
          · simp [heq] at h'
          · simp [heq] at h'; subst h'; simp [readyAddr, A2AConsumerRun.symmBarrier] at hb
          · simp [heq] at h'
          · simp [heq] at h'; subst h'; simp [readyAddr, A2AConsumerRun.symmBarrier] at hb
          · simp [heq] at h'; subst h'; simp at hb
          · simp [heq] at h'
          · simp [heq, threadExit] at h'; subst h'; simp [perCta, readyAddr] at hb
      · intro r' k md hm hw
        rcases hev_cases with heq | heq | heq | heq | heq | heq | heq | heq
        · simp [heq, threadEntry, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
        · simp [heq, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
        · simp [heq, Event.accesses, Bump.accesses, counterAddr, A2AConsumerRun.symmBarrier] at hm
        · simp [heq, Event.accesses] at hm; obtain ⟨rfl, _⟩ := hm; cases hw
        · simp [heq, Event.accesses, Bump.accesses, counterAddr, A2AConsumerRun.symmBarrier] at hm
        · simp [heq, Event.accesses, Bump.accesses] at hm
        · simp [heq, Event.accesses] at hm
        · simp [heq, threadExit, perCta, Event.accesses, Bump.accesses, counterAddr] at hm
      · intro r' b h' hb
        rcases hev_cases with heq | heq | heq | heq | heq | heq | heq | heq
        · simp [heq, threadEntry] at h'
        · simp [heq] at h'
        · simp [heq] at h'; subst h'; simp [counterAddr, A2AConsumerRun.symmBarrier] at hb
        · simp [heq] at h'
        · simp [heq] at h'; subst h'; simp [counterAddr, A2AConsumerRun.symmBarrier] at hb
        · simp [heq] at h'; subst h'; simp at hb
        · simp [heq] at h'
        · simp [heq, threadExit] at h'; subst h'; simp [perCta, counterAddr] at hb

private theorem not_inFlight_of_noInit {h : History}
    (hni : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  intro ⟨t, hp, _⟩
  unfold Transfer.pending at hp
  have hz : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨x, hx, hev⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro heq
    exact hni x hx ae.1 t (by rw [hev, ← heq])
  omega

/-- Forward and backward simulation of a single `Fire` step across `simMapAgent`. -/
private theorem fire_sim_fwd {keep cfg bp w} {m1 m2 : Machine} {e : Emission}
    {mem1' : DistState} {pend1' : List Outstanding} {v : Option MemCell}
    (hcell : ∀ q : Addr, q.region ≠ "gemm_out" → m1.mem.cell q = m2.mem.cell q)
    (htr : TraceSim bp m1.trace m2.trace)
    (hp1 : m1.pending = []) (hp2 : m2.pending = [])
    (hge : GoodEmit keep e)
    (hfire : Fire (compiledGemmLaunch keep cfg w) m1 e mem1' pend1' v) :
    ∃ mem2', Fire (launch keep w) m2 (mapEmit (simMapAgent bp) e) mem2' [] v ∧
      pend1' = [] ∧
      (∀ q : Addr, q.region ≠ ("gemm_out" : RegionName) → mem1'.cell q = mem2'.cell q) ∧
      (∀ q : Addr, ¬ IsCompiledWrittenRegion q.region → mem1'.cell q = m1.mem.cell q) ∧
      (∀ r : Fin 2, (m1.mem.cell (readyAddr r.val) = .of .nat 0 ∨ m1.mem.cell (readyAddr r.val) = .of .nat 1) →
        mem1'.cell (readyAddr r.val) = .of .nat 0 ∨ mem1'.cell (readyAddr r.val) = .of .nat 1) ∧
      (∀ r : Fin 2, (∀ k md, (k, counterAddr r.val, md) ∈ e.event.accesses → k.writes = Bool.false) →
        mem1'.cell (counterAddr r.val) = m1.mem.cell (counterAddr r.val)) ∧
      (∀ a, DistState.SameLocal a m1.mem mem1') ∧
      (∀ a, DistState.SameLocal a m2.mem mem2') := by
  cases m2 with | mk mem2 hist2 pend2 =>
  dsimp only at hp2 hcell htr ⊢; subst hp2
  cases hfire with
  | load a p md =>
    have hng := (hge.2.1 .load p md (by simp [Event.accesses])).2
    rw [hcell p hng]
    exact ⟨mem2, Fire.load _ p md, hp1, hcell, fun _ _ => rfl, fun _ h => h, fun _ _ => rfl,
      fun b => sameLocal_refl b _, fun b => sameLocal_refl b _⟩
  | store a p md val =>
    have hwr := hge.2.1 .store p md (by simp [Event.accesses])
    dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
    refine ⟨w.put mem2 p val, Fire.store _ p md val, hp1, ?_, ?_, ?_, ?_,
      fun b => w.local_frame m1.mem p val b, fun b => w.local_frame mem2 p val b⟩
    · intro q hq
      by_cases hqp : q = p
      · subst hqp; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
    · intro q hnw
      have hqp : q ≠ p := fun heq => hnw (heq ▸ hwr.1)
      exact w.read_other _ _ _ _ hqp
    · intro r hr
      by_cases hqp : readyAddr r.val = p
      · subst hqp
        have ⟨_, hd⟩ := (hge.2.2.2.2.1 r).1 .store md (by simp [Event.accesses]) rfl
        cases hd; right; exact w.read_same _ _ _
      · rw [w.read_other _ _ _ _ hqp]; exact hr
    · intro r hnw
      have hqp : counterAddr r.val ≠ p := by
        rintro rfl; have := hnw .store md (by simp [Event.accesses]); cases this
      exact w.read_other _ _ _ _ hqp
  | update a p md f =>
    have hwr := hge.2.1 .update p md (by simp [Event.accesses])
    have hcp : m1.mem.cell p = mem2.cell p := hcell p hwr.2
    rw [hcp]
    dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
    refine ⟨w.put mem2 p (f (mem2.cell p)), Fire.update _ p md f, hp1, ?_, ?_, ?_, ?_,
      fun b => w.local_frame m1.mem p _ b, fun b => w.local_frame mem2 p _ b⟩
    · intro q hq
      by_cases hqp : q = p
      · subst hqp; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
    · intro q hnw
      have hqp : q ≠ p := fun heq => hnw (heq ▸ hwr.1)
      exact w.read_other _ _ _ _ hqp
    · intro r hr
      by_cases hqp : readyAddr r.val = p
      · subst hqp
        have ⟨heq, _⟩ := (hge.2.2.2.2.1 r).1 .update md (by simp [Event.accesses]) rfl
        cases heq
      · rw [w.read_other _ _ _ _ hqp]; exact hr
    · intro r hnw
      have hqp : counterAddr r.val ≠ p := by
        rintro rfl; have := hnw .update md (by simp [Event.accesses]); cases this
      exact w.read_other _ _ _ _ hqp
  | fence a md =>
    exact ⟨mem2, Fire.fence _ md, hp1, hcell, fun _ _ => rfl, fun _ h => h, fun _ _ => rfl,
      fun b => sameLocal_refl b _, fun b => sameLocal_refl b _⟩
  | wait a c cmp n md old hread hena =>
    have hcnt : Machine.count? ⟨mem2, hist2, []⟩ (launch keep w).initialCount c = some old := by
      rw [← hread]; symm
      cases c with
      | word p =>
        show (m1.mem.cell p).readAs .nat = (mem2.cell p).readAs .nat
        rw [hcell p (hge.2.2.1 p cmp n md rfl)]
      | rendezvous _ => show some (Counter.value 0 m1.trace _) = some (Counter.value 0 (Machine.mk mem2 hist2 []).trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | phase _ _ => show some (Counter.value 0 m1.trace _) = some (Counter.value 0 (Machine.mk mem2 hist2 []).trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | delivered _ => show some (Counter.value 0 m1.trace _) = some (Counter.value 0 (Machine.mk mem2 hist2 []).trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
    exact ⟨mem2, Fire.wait _ c cmp n md old hcnt hena, hp1, hcell, fun _ _ => rfl, fun _ h => h, fun _ _ => rfl,
      fun b => sameLocal_refl b _, fun b => sameLocal_refl b _⟩
  | bump a b old hread =>
    have hread2 : b.op = .add → Machine.count? ⟨mem2, hist2, []⟩ (launch keep w).initialCount b.counter = some old := by
      intro hop
      rw [← hread hop]; symm
      cases hc : b.counter with
      | word p =>
        show (m1.mem.cell p).readAs .nat = (mem2.cell p).readAs .nat
        rw [hcell p (hge.2.2.2.1 b p rfl hc).2]
      | rendezvous _ => show some (Counter.value 0 m1.trace _) = some (Counter.value 0 (Machine.mk mem2 hist2 []).trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | phase _ _ => show some (Counter.value 0 m1.trace _) = some (Counter.value 0 (Machine.mk mem2 hist2 []).trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | delivered _ => show some (Counter.value 0 m1.trace _) = some (Counter.value 0 (Machine.mk mem2 hist2 []).trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
    cases b with | mk cnt op amt md =>
    cases cnt with
    | word p =>
      have hwr := hge.2.2.2.1 ⟨.word p, op, amt, md⟩ p rfl rfl
      dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
      refine ⟨w.put mem2 p (.of .nat (op.apply old amt)), Fire.bump _ ⟨.word p, op, amt, md⟩ old hread2, hp1, ?_, ?_, ?_, ?_,
        fun c => show DistState.SameLocal c m1.mem (w.put m1.mem p (.of .nat (op.apply old amt))) from w.local_frame m1.mem p _ c,
        fun c => w.local_frame mem2 p _ c⟩
      · intro q hq
        change (w.put m1.mem p (.of .nat (op.apply old amt))).cell q = (w.put mem2 p (.of .nat (op.apply old amt))).cell q
        by_cases hqp : q = p
        · subst hqp; rw [w.read_same, w.read_same]
        · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
      · intro q hnw
        change (w.put m1.mem p (.of .nat (op.apply old amt))).cell q = m1.mem.cell q
        exact w.read_other _ _ _ _ (fun heq => hnw (heq ▸ hwr.1))
      · intro r hr
        change (w.put m1.mem p (.of .nat (op.apply old amt))).cell (readyAddr r.val) = _ ∨
          (w.put m1.mem p (.of .nat (op.apply old amt))).cell (readyAddr r.val) = _
        have hne : readyAddr r.val ≠ p := fun heq => (hge.2.2.2.2.1 r).2 ⟨.word p, op, amt, md⟩ rfl (by simp [heq])
        rw [w.read_other _ _ _ _ hne]; exact hr
      · intro r _
        change (w.put m1.mem p (.of .nat (op.apply old amt))).cell (counterAddr r.val) = m1.mem.cell (counterAddr r.val)
        have hne : counterAddr r.val ≠ p := fun heq => hge.2.2.2.2.2.2.1 r ⟨.word p, op, amt, md⟩ rfl (by simp [heq])
        exact w.read_other _ _ _ _ hne
    | rendezvous id =>
      exact ⟨mem2, Fire.bump _ ⟨.rendezvous id, op, amt, md⟩ old hread2, hp1, hcell,
        fun _ _ => rfl, fun _ h => h, fun _ _ => rfl, fun c => sameLocal_refl c _, fun c => sameLocal_refl c _⟩
    | phase c' id =>
      exact ⟨mem2, Fire.bump _ ⟨.phase c' id, op, amt, md⟩ old hread2, hp1, hcell,
        fun _ _ => rfl, fun _ h => h, fun _ _ => rfl, fun c => sameLocal_refl c _, fun c => sameLocal_refl c _⟩
    | delivered ag =>
      exact ⟨mem2, Fire.bump _ ⟨.delivered ag, op, amt, md⟩ old hread2, hp1, hcell,
        fun _ _ => rfl, fun _ h => h, fun _ _ => rfl, fun c => sameLocal_refl c _, fun c => sameLocal_refl c _⟩
  | discardAdd a p n md old hread =>
    have hwr := hge.2.2.2.1 ⟨.word p, .add, n, md⟩ p rfl rfl
    have hread2 : Machine.count? ⟨mem2, hist2, []⟩ (launch keep w).initialCount (.word p) = some old := by
      show (mem2.cell p).readAs .nat = some old; rw [← hcell p hwr.2]; exact hread
    dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
    refine ⟨w.put mem2 p (.of .nat (old + n)), Fire.discardAdd _ p n md old hread2, hp1, ?_, ?_, ?_, ?_,
      fun b => w.local_frame m1.mem p _ b, fun b => w.local_frame mem2 p _ b⟩
    · intro q hq
      by_cases hqp : q = p
      · subst hqp; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
    · intro q hnw; exact w.read_other _ _ _ _ (fun heq => hnw (heq ▸ hwr.1))
    · intro r hr
      have hne : readyAddr r.val ≠ p := fun heq => (hge.2.2.2.2.1 r).2 ⟨.word p, .add, n, md⟩ rfl (by simp [heq])
      rw [w.read_other _ _ _ _ hne]; exact hr
    · intro r _
      have hne : counterAddr r.val ≠ p := fun heq => hge.2.2.2.2.2.2.1 r ⟨.word p, .add, n, md⟩ rfl (by simp [heq])
      exact w.read_other _ _ _ _ hne
  | initiate a t _ => exact (hge.1 t rfl).elim

private theorem fire_sim_back {keep cfg bp w} {m1 m2 : Machine} {e : Emission}
    {mem2' : DistState} {pend2' : List Outstanding} {v : Option MemCell}
    (hcell : ∀ q : Addr, q.region ≠ "gemm_out" → m1.mem.cell q = m2.mem.cell q)
    (htr : TraceSim bp m1.trace m2.trace)
    (hp1 : m1.pending = []) (hp2 : m2.pending = [])
    (hge : GoodEmit keep e)
    (hfire : Fire (launch keep w) m2 (mapEmit (simMapAgent bp) e) mem2' pend2' v) :
    ∃ mem1', Fire (compiledGemmLaunch keep cfg w) m1 e mem1' [] v ∧
      (∀ q : Addr, q.region ≠ ("gemm_out" : RegionName) → mem1'.cell q = mem2'.cell q) ∧
      pend2' = [] := by
  cases m1 with | mk mem1 hist1 pend1 =>
  dsimp only at hp1 hcell htr ⊢; subst hp1
  cases e with | mk a ev d =>
  simp only [mapEmit] at hfire
  cases hfire with
  | load _ p md =>
    have hng := (hge.2.1 .load p md (by simp [Event.accesses])).2
    rw [← hcell p hng]
    exact ⟨mem1, Fire.load a p md, hcell, hp2⟩
  | store _ p md val =>
    dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
    refine ⟨w.put mem1 p val, Fire.store a p md val, fun q hq => ?_, hp2⟩
    by_cases hqp : q = p
    · subst hqp; rw [w.read_same, w.read_same]
    · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
  | update _ p md f =>
    have hng := (hge.2.1 .update p md (by simp [Event.accesses])).2
    rw [← hcell p hng]
    dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
    refine ⟨w.put mem1 p (f (mem1.cell p)), Fire.update a p md f, fun q hq => ?_, hp2⟩
    by_cases hqp : q = p
    · subst hqp; rw [w.read_same, w.read_same]
    · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
  | fence _ md => exact ⟨mem1, Fire.fence a md, hcell, hp2⟩
  | wait _ c cmp n md old hread hena =>
    have hcnt : Machine.count? ⟨mem1, hist1, []⟩ (compiledGemmLaunch keep cfg w).initialCount c = some old := by
      rw [← hread]
      cases c with
      | word p =>
        show (mem1.cell p).readAs .nat = (m2.mem.cell p).readAs .nat
        rw [hcell p (hge.2.2.1 p cmp n md rfl)]
      | rendezvous _ => show some (Counter.value 0 (Machine.mk mem1 hist1 []).trace _) = some (Counter.value 0 m2.trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | phase _ _ => show some (Counter.value 0 (Machine.mk mem1 hist1 []).trace _) = some (Counter.value 0 m2.trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | delivered _ => show some (Counter.value 0 (Machine.mk mem1 hist1 []).trace _) = some (Counter.value 0 m2.trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
    exact ⟨mem1, Fire.wait a c cmp n md old hcnt hena, hcell, hp2⟩
  | bump _ b old hread =>
    have hread1 : b.op = .add → Machine.count? ⟨mem1, hist1, []⟩ (compiledGemmLaunch keep cfg w).initialCount b.counter = some old := by
      intro hop
      rw [← hread hop]
      cases hc : b.counter with
      | word p =>
        show (mem1.cell p).readAs .nat = (m2.mem.cell p).readAs .nat
        rw [hcell p (hge.2.2.2.1 b p rfl hc).2]
      | rendezvous _ => show some (Counter.value 0 (Machine.mk mem1 hist1 []).trace _) = some (Counter.value 0 m2.trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | phase _ _ => show some (Counter.value 0 (Machine.mk mem1 hist1 []).trace _) = some (Counter.value 0 m2.trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
      | delivered _ => show some (Counter.value 0 (Machine.mk mem1 hist1 []).trace _) = some (Counter.value 0 m2.trace _); rw [htr]; unfold Counter.value; simp [List.foldl_map]
    cases b with | mk cnt op amt md =>
    cases cnt with
    | word p =>
      dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
      refine ⟨w.put mem1 p (.of .nat (op.apply old amt)), Fire.bump a ⟨.word p, op, amt, md⟩ old hread1, fun q hq => ?_, hp2⟩
      change (w.put mem1 p (.of .nat (op.apply old amt))).cell q = (w.put m2.mem p (.of .nat (op.apply old amt))).cell q
      by_cases hqp : q = p
      · subst hqp; rw [w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
    | rendezvous id => exact ⟨mem1, Fire.bump a ⟨.rendezvous id, op, amt, md⟩ old hread1, hcell, hp2⟩
    | phase c' id => exact ⟨mem1, Fire.bump a ⟨.phase c' id, op, amt, md⟩ old hread1, hcell, hp2⟩
    | delivered ag => exact ⟨mem1, Fire.bump a ⟨.delivered ag, op, amt, md⟩ old hread1, hcell, hp2⟩
  | discardAdd _ p n md old hread =>
    have hwr := hge.2.2.2.1 ⟨.word p, .add, n, md⟩ p rfl rfl
    have hread1 : Machine.count? ⟨mem1, hist1, []⟩ (compiledGemmLaunch keep cfg w).initialCount (.word p) = some old := by
      show (mem1.cell p).readAs .nat = some old; rw [hcell p hwr.2]; exact hread
    dsimp only [compiledGemmLaunch, compiledGemmLaunchMode, launch]
    refine ⟨w.put mem1 p (.of .nat (old + n)), Fire.discardAdd a p n md old hread1, fun q hq => ?_, hp2⟩
    by_cases hqp : q = p
    · subst hqp; rw [w.read_same, w.read_same]
    · rw [w.read_other _ _ _ _ hqp, w.read_other _ _ _ _ hqp, hcell q hq]
  | initiate _ t _ => exact (hge.1 t rfl).elim

private theorem fireGroup_sim_fwd {keep cfg bp w} {owner : Agent} {m1 m2 m1' : Machine}
    {xs : List Emission} {vs : List (Option MemCell)}
    (hcell : ∀ q : Addr, q.region ≠ "gemm_out" → m1.mem.cell q = m2.mem.cell q)
    (hh : HistSim bp m1.history m2.history)
    (htr : TraceSim bp m1.trace m2.trace)
    (hp1 : m1.pending = []) (hp2 : m2.pending = [])
    (hni1 : ∀ x ∈ m1.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (hni2 : ∀ x ∈ m2.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (hge : ∀ e ∈ xs, GoodEmit keep e ∧ e.event.AccessibleBy (consumerArgs 0).symmetric (simMapAgent bp e.actor))
    (hfg : FireGroup (compiledGemmLaunch keep cfg w) owner m1 xs m1' vs) :
    ∃ m2', FireGroup (launch keep w) (simMapAgent bp owner) m2 (xs.map (mapEmit (simMapAgent bp))) m2' vs ∧
      m1'.pending = [] ∧ m2'.pending = [] ∧
      (∀ q : Addr, q.region ≠ ("gemm_out" : RegionName) → m1'.mem.cell q = m2'.mem.cell q) ∧
      (∀ q : Addr, ¬ IsCompiledWrittenRegion q.region → m1'.mem.cell q = m1.mem.cell q) ∧
      (∀ r : Fin 2, (m1.mem.cell (readyAddr r.val) = .of .nat 0 ∨ m1.mem.cell (readyAddr r.val) = .of .nat 1) →
        m1'.mem.cell (readyAddr r.val) = .of .nat 0 ∨ m1'.mem.cell (readyAddr r.val) = .of .nat 1) ∧
      (∀ r : Fin 2, (∀ e ∈ xs, ∀ k md, (k, counterAddr r.val, md) ∈ e.event.accesses → k.writes = Bool.false) →
        m1'.mem.cell (counterAddr r.val) = m1.mem.cell (counterAddr r.val)) ∧
      (∀ a, DistState.SameLocal a m1.mem m1'.mem) ∧
      (∀ a, DistState.SameLocal a m2.mem m2'.mem) ∧
      HistSim bp m1'.history m2'.history ∧
      TraceSim bp m1'.trace m2'.trace ∧
      (∀ x ∈ m1'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      (∀ x ∈ m1'.history, x ∈ m1.history ∨ ∃ e ∈ xs, x = Occurrence.issued owner e) := by
  induction hfg generalizing m2 with
  | nil s =>
    exact ⟨m2, FireGroup.nil m2, hp1, hp2, hcell, fun _ _ => rfl, fun _ h => h, fun _ _ => rfl,
      fun b => sameLocal_refl b _, fun b => sameLocal_refl b _, hh, htr, hni1, fun _ hx => Or.inl hx⟩
  | @cons s e mem1' pend1' v rest final vs hacc hnf hpf hfi hrest ih =>
    have ⟨hgeE, hacc2⟩ := hge e List.mem_cons_self
    obtain ⟨mem2', hfi2, hp1', hcell', hext', hrdy', hcnt', hloc1', hloc2'⟩ :=
      fire_sim_fwd hcell htr hp1 hp2 hgeE hfi
    let m2mid : Machine := ⟨mem2', m2.history ++ [Occurrence.issued (simMapAgent bp owner) (mapEmit (simMapAgent bp) e)], []⟩
    have hh' : HistSim bp (s.history ++ [Occurrence.issued owner e]) m2mid.history :=
      histSim_append_one hh ⟨rfl, rfl⟩
    have htr' : TraceSim bp (Machine.trace ⟨mem1', s.history ++ [Occurrence.issued owner e], pend1'⟩) m2mid.trace := by
      show m2mid.history.filterMap Occurrence.event? = _
      simp only [m2mid, Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
        List.map_append, List.map_singleton, mapEmit]
      exact congrArg (· ++ _) htr
    have hni1' : ∀ x ∈ s.history ++ [Occurrence.issued owner e], ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx a t heq
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hni1 x hx a t heq
      · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heq
        exact hgeE.1 t heq.2
    have hni2' : ∀ x ∈ m2mid.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx a t heq
      simp only [m2mid, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hni2 x hx a t heq
      · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, mapEmit] at heq
        exact hgeE.1 t heq.2
    obtain ⟨m2', hfg2, hp1f, hp2f, hcellf, hextf, hrdyf, hcntf, hloc1f, hloc2f, hhf, htrf, hni1f, hmemf⟩ :=
      ih hcell' hh' htr' hp1' rfl hni1' hni2' (fun e' he' => hge e' (List.mem_cons_of_mem _ he'))
    have hnf2 : ∀ k p md, (k, p, md) ∈ (mapEmit (simMapAgent bp) e).event.accesses → ¬ InFlight m2.trace p :=
      fun _ p _ _ => not_inFlight_of_noInit hni2 p
    have hpf2 : ¬ PendingFence m2 (mapEmit (simMapAgent bp) e) := by
      cases e with | mk a ev d =>
      simp only [PendingFence, PendingArrival, hp2, List.mem_nil_iff, false_and, exists_false, and_false, or_self, not_false_eq_true]
    refine ⟨m2', FireGroup.cons hacc2 hnf2 hpf2 hfi2 hfg2, hp1f, hp2f, hcellf,
      fun q hq => (hextf q hq).trans (hext' q hq),
      fun r hr => hrdyf r (hrdy' r hr),
      fun r hnw => (hcntf r (fun e' he' => hnw e' (List.mem_cons_of_mem _ he'))).trans
        (hcnt' r (hnw e List.mem_cons_self)),
      fun b => sameLocal_trans (hloc1' b) (hloc1f b),
      fun b => sameLocal_trans (hloc2' b) (hloc2f b),
      hhf, htrf, hni1f, ?_⟩
    intro x hx
    rcases hmemf x hx with hx | ⟨e', he', rfl⟩
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact Or.inl hx
      · exact Or.inr ⟨e, List.mem_cons_self, rfl⟩
    · exact Or.inr ⟨e', List.mem_cons_of_mem _ he', rfl⟩

private theorem fireGroup_sim_back {keep cfg bp w} {owner : Agent} {m1 m2 m2' : Machine}
    {xs : List Emission} {vs : List (Option MemCell)}
    (hcell : ∀ q : Addr, q.region ≠ "gemm_out" → m1.mem.cell q = m2.mem.cell q)
    (hh : HistSim bp m1.history m2.history)
    (htr : TraceSim bp m1.trace m2.trace)
    (hp1 : m1.pending = []) (hp2 : m2.pending = [])
    (hni1 : ∀ x ∈ m1.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (hni2 : ∀ x ∈ m2.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (hge : ∀ e ∈ xs, GoodEmit keep e ∧ e.event.AccessibleBy (consumerArgs 0).symmetric (simMapAgent bp e.actor))
    (hfg : FireGroup (launch keep w) (simMapAgent bp owner) m2 (xs.map (mapEmit (simMapAgent bp))) m2' vs) :
    ∃ m1', FireGroup (compiledGemmLaunch keep cfg w) owner m1 xs m1' vs := by
  induction xs generalizing m1 m2 vs with
  | nil =>
    cases hfg
    exact ⟨m1, FireGroup.nil m1⟩
  | cons e rest ih =>
    cases hfg with
    | @cons _ _ mem2' pend2' v _ _ vs' _ _ _ hfi2 hrest2 =>
      have ⟨hgeE, _⟩ := hge e List.mem_cons_self
      obtain ⟨mem1', hfi1, hmid_cell, hmid_pend⟩ := fire_sim_back hcell htr hp1 hp2 hgeE hfi2
      let m1mid : Machine := ⟨mem1', m1.history ++ [Occurrence.issued owner e], []⟩
      let m2mid : Machine := ⟨mem2', m2.history ++ [Occurrence.issued (simMapAgent bp owner) (mapEmit (simMapAgent bp) e)], pend2'⟩
      have hh' : HistSim bp m1mid.history m2mid.history := histSim_append_one hh ⟨rfl, rfl⟩
      have htr' : TraceSim bp m1mid.trace m2mid.trace := by
        show (m2.history ++ [Occurrence.issued (simMapAgent bp owner) (mapEmit (simMapAgent bp) e)]).filterMap Occurrence.event? = _
        simp only [m1mid, Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
          List.map_append, List.map_singleton, mapEmit]
        exact congrArg (· ++ _) htr
      have hni1' : ∀ x ∈ m1mid.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
        intro x hx a t heq
        simp only [m1mid, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hni1 x hx a t heq
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heq; exact hgeE.1 t heq.2
      have hni2' : ∀ x ∈ m2mid.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
        intro x hx a t heq
        simp only [m2mid, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hni2 x hx a t heq
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, mapEmit] at heq; exact hgeE.1 t heq.2
      obtain ⟨m1', hfg1⟩ := ih hmid_cell hh' htr' rfl hmid_pend hni1' hni2'
        (fun e' he' => hge e' (List.mem_cons_of_mem _ he')) hrest2
      have hnf1 : ∀ k p md, (k, p, md) ∈ e.event.accesses → ¬ InFlight m1.trace p :=
        fun _ p _ _ => not_inFlight_of_noInit hni1 p
      have hpf1 : ¬ PendingFence m1 e := by
        cases e with | mk a ev d =>
        simp only [PendingFence, PendingArrival, hp1, List.mem_nil_iff, false_and, exists_false, and_false, or_self, not_false_eq_true]
      exact ⟨m1', FireGroup.cons hgeE.2.2.2.2.2.2.2.1 hnf1 hpf1 hfi1 hfg1⟩

/-- Helper: `CounterResetOrLive` update lemmas for producer steps and consumer steps. -/
private theorem cntReset_of_other_step {s s' : Config CompiledGemmPC}
    (hcr : ∀ r : Fin 2, CounterResetOrLive s r)
    (hpc : ∀ r j : Fin 2, s'.pc (gemmProd r j) = s.pc (gemmProd r j))
    (hcnt : ∀ r : Fin 2, s'.mem.cell (counterAddr r.val) = s.mem.cell (counterAddr r.val)) :
    ∀ r : Fin 2, CounterResetOrLive s' r := by
  intro r
  rcases hcr r with ⟨j, hj⟩ | hc0
  · left; exact ⟨j, by rw [hpc r j]; exact hj⟩
  · right; rw [hcnt r]; exact hc0

/-- Forward lockstep simulation: every single step of `compiledGemmLaunch keep cfg w` is simulated
by a matching single step of `A2AConsumerSound.launch keep w`. -/
private theorem sim_step_fwd {keep cfg bp rs exp w init s s' u ch}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hsim : SimRel keep cfg bp rs exp w init s u)
    (hst : step (compiledGemmLaunch keep cfg w) s ch s') :
    ∃ u', step (launch keep w) u (match ch with | .agent a => .agent (simMapAgent bp a) | .delivery i => .delivery i) u' ∧
      SimRel keep cfg bp rs exp w init s' u' := by
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨hstartU, hzU, hrU, hwzU⟩ := simInitA2A_start keep cfg bp rs exp hv
  obtain ⟨CU, hRNat⟩ := ctx_run hstartU hzU hrU hwzU hrunU
  have hV := vinv_run hstartU hzU (readyClear_of_zero hrU) hrunU
  cases hst with
  | @segment a p seg mem atPC hcode owner acc success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hsim.pcDom a (by rw [atPC]; rfl)
    have huPC : u.pc (mapWhoG bp x).agent = some (.ready (mapGemmPC p)) :=
      curSim_ready_fwd (simRel_pc_whoG hsim x) atPC
    have hIU : Inv keep (mapWhoG bp x) (mapGemmPC p) (u.mem.view (mapWhoG bp x).agent) := by
      have := CU.g (mapWhoG bp x); rw [huPC] at this
      rcases this with h | h
      · exact h
      · rw [h] at huPC; exact (CU.c.2.2 (mapWhoG bp x) huPC).elim
    have hstepU_acc := A2AConsumerProgress.seg_access keep w (mapWhoG bp x) (mapGemmPC p) u hIU CU.w.noInit
    have hpcDom' : ∀ nextC, ∀ b, ((Function.update s.pc x.agent nextC) b).isSome → ∃ y : WhoG, b = y.agent := by
      intro nextC b hb
      by_cases hbx : b = x.agent
      · exact ⟨x, hbx⟩
      · exact hsim.pcDom b (by simpa [Function.update, hbx] using hb)
    cases x with
    | prod r j =>
      dsimp only [WhoG.agent, mapWhoG] at atPC huPC hIU hstepU_acc success ⊢
      cases p with
      | inr _ => simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] at success
      | inl gpc =>
        cases gpc with
        | counter =>
          have hpid := hsim.prodGuard r j; rw [atPC] at hpid
          obtain ⟨σ', hrunG, hRG, hWG, hgd', hlocG, hundG, hr0, hr1, hfrG, hready⟩ :=
            compiledProd_cut0_exec keep Bool.false cfg bp rs exp r j init s.mem hv hpid hsim.inputPres (hsim.prodUndef r j)
          simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] at success
          rw [hrunG] at success; cases success
          obtain ⟨uMem', hrunU', hRU, hWU, hur0, hur1, hfrU⟩ := prodStart_writes_exact keep r (bp r j) u.mem hIU
          let u1 : Config A2AConsumerSound.PC :=
            { mem := uMem', history := u.history ++ [Occurrence.segment (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod .start)).reads u.mem)
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod .start)).writes u.mem)],
              pending := u.pending,
              pc := Function.update u.pc (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).next (.prod .start) u.mem).cursor) }
          have hstU : step (launch keep w) u (.agent (prodAgent r (bp r j))) u1 :=
            step.segment huPC rfl (by rw [launch_program_prod]; rfl) hstepU_acc (by rw [launch_program_prod]; exact hrunU')
          have hnxG : ((compiledGemmLaunch keep cfg w).program (gemmProd r j)).next (.inl .counter) s.mem =
              .emitGroup ((gProdCounter r).head.emission (gemmProd r j)) []
                (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)) := by
            simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
            rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .counter s.mem hready]; rfl
          have hnxU : ((launch keep w).program (prodAgent r (bp r j))).next (.prod .start) u.mem =
              .emitGroup ((gProdCounter r).head.emission (prodAgent r (bp r j))) []
                (fun vs => .prod (prodCont .start vs)) := by
            rw [launch_program_prod, (stagesOf_good keep (.prod r (bp r j))).next (.prod .start) u.mem (inv_guard hIU)]
            simp only [grpOf, prodGroup_start_eq, fixedNext]; rfl
          have hlocU_other : ∀ b : Agent, b ≠ prodAgent r (bp r j) → DistState.SameLocal b u.mem uMem' := by
            intro b hne
            obtain ⟨⟨bU, rfl⟩, _⟩ := ((stagesOf_good keep (.prod r (bp r j))).footprints (.prod .start)).confined u.mem uMem' hrunU'
            exact sameLocal_setView_ne u.mem hne bU
          refine ⟨u1, by simpa [simMapAgent_prod] using hstU,
            ⟨⟨scU ++ [.agent (prodAgent r (bp r j))], run_snoc hrunU hstU⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
             hpcDom' _, ?_, ?_, ?_, hsim.pendG, hsim.pendU, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
          · intro q hq; dsimp only [u1]
            by_cases h0 : q = inAddr r (2 * (bp r j).val)
            · subst h0
              rw [hr0, hur0, hV.gemm r (2 * (bp r j).val), simInitA2A_gemm keep cfg bp exp init r (by omega), fp16Val_cell, effKeep, Bool.not_false, Bool.and_true]
            · by_cases h1 : q = inAddr r (2 * (bp r j).val + 1)
              · subst h1
                rw [hr1, hur1, hV.gemm r (2 * (bp r j).val + 1), simInitA2A_gemm keep cfg bp exp init r (by omega), fp16Val_cell, effKeep, Bool.not_false, Bool.and_true]
              · rw [hfrG q h0 h1, hfrU q h0 h1, hsim.cellEq q hq]
          · intro q hqi
            have hnw := isGemmInput_not_written hqi
            rw [hfrG q (fun h => hnw (by rw [h]; exact Or.inl rfl)) (fun h => hnw (by rw [h]; exact Or.inl rfl))]
            exact hsim.inputPres q hqi
          · intro q hnw
            rw [hfrG q (fun h => hnw (by rw [h]; exact Or.inl rfl)) (fun h => hnw (by rw [h]; exact Or.inl rfl))]
            exact hsim.extPres q hnw
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; rw [hundG, hsim.prodUndef r' j']
            · have hl := hlocG (gemmProd r' j') heq
              have hu : (mem.view (gemmProd r' j')).undef = (s.mem.view (gemmProd r' j')).undef := by
                have := congrArg BlockState.undef hl; simpa using this.symm
              rw [hu, hsim.prodUndef r' j']
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.ctaLocal r') (hlocU_other _ hne2))
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.laneLocal r' t') (hlocU_other _ hne2))
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq
              simp only [Function.update_self, hnxG, Next.cursor]; exact hgd'
            · simp only [Function.update, heq, ↓reduceIte]
              have hl := hlocG (gemmProd r' j') heq
              have hpg := hsim.prodGuard r' j'
              cases hpc : s.pc (gemmProd r' j') with
              | none => trivial
              | some cur =>
                rw [hpc] at hpg
                cases cur with
                | ready p' =>
                  cases p' with
                  | inr _ => trivial
                  | inl gpc' =>
                    cases gpc' with
                    | counter =>
                      have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
                    | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
                | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
          · intro r' j'; dsimp only [u1]
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq
              simp only [Function.update_self, hnxG, hnxU, Next.cursor, CurSim, mapEmit, List.map_nil, true_and]
              refine ⟨by simp [gProdCounter, gProdCounterMode, SiteEvent.emission, SiteEvent.event, simMapAgent_prod], fun vs hne => ?_⟩
              by_cases h0 : vs = [some (MemCell.of .nat 0)]
              · subst h0; simp [prodCont, lastVal, mapGemmPC, MemCell.of]
              · by_cases h1 : vs = [some (MemCell.of .nat 1)]
                · subst h1; simp [prodCont, lastVal, mapGemmPC, MemCell.of, h0]
                · simp [prodCont, lastVal, h0, h1] at hne
            · have hneU : prodAgent r' (bp r' j') ≠ prodAgent r (bp r j) := by
                intro h
                have := Who.agent_inj (w := .prod r' (bp r' j')) (w' := .prod r (bp r j)) h
                obtain ⟨rfl, hp⟩ := Who.prod.inj this
                exact heq (by rw [(bp r').injective hp])
              simp only [Function.update, heq, hneU, ↓reduceIte]; exact hsim.pcProd r' j'
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcCta r'
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcLane r' t'
          · dsimp only [u1]
            refine histSim_append_one hsim.histSim ⟨by rw [simMapAgent_prod], ?_, Or.inr ⟨?_, ?_⟩⟩
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]
              exact hWG.trans hWU.symm
            · intro q hq
              simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] at hq
              exact (hRG hq).1
            · intro q hq; rw [launch_program_prod] at hq; exact hRU hq
          · dsimp only [u1]; show (u.history ++ [_]).filterMap Occurrence.event? = _
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
              List.append_nil]
            exact hsim.traceSim
          · intro y hy q k md hacc hwr
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoWriteInput y hy q k md hacc hwr
            · cases k <;> cases md <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
              simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hWG,
                Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
              rcases hacc with rfl | rfl <;> exact ⟨fun h => isGemmInput_not_written h (Or.inl rfl), by simp [inAddr]⟩
          · intro y hy b t hev
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoInit y hy b t hev
            · cases hev
          · intro r'
            rw [hfrG (readyAddr r'.val) (by simp [readyAddr, inAddr]) (by simp [readyAddr, inAddr])]
            exact hsim.readyCell01 r'
          · intro r'
            by_cases hr' : r' = r
            · subst hr'; left; refine ⟨j, Or.inl (Or.inr ?_)⟩
              simp only [Function.update_self, hnxG, Next.cursor]
              exact ⟨_, _, _, rfl⟩
            · rcases hsim.cntReset r' with ⟨j', hj'⟩ | hc0
              · left
                have hne : gemmProd r' j' ≠ gemmProd r j := fun h => hr' (gemmProd_inj h).1
                exact ⟨j', by simp only [Function.update, hne, ↓reduceIte]; exact hj'⟩
              · right; rw [hfrG (counterAddr r'.val) (by simp [counterAddr, inAddr]) (by simp [counterAddr, inAddr])]; exact hc0
        | afterFirst =>
          have hgd := hsim.prodGuard r j; rw [atPC] at hgd
          obtain ⟨σ', hrunG, hRG, hWG, hlocG, hundG, hfrG⟩ :=
            compiledProd_cut1_first_exec keep Bool.false cfg r j s.mem hgd
          simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] at success
          rw [hrunG] at success; cases success
          obtain ⟨uMem', hrunU', hRU, hWU, hfrU⟩ := prodRmw_writes_exact keep r (bp r j) Bool.false u.mem hIU
          let u1 : Config A2AConsumerSound.PC :=
            { mem := uMem', history := u.history ++ [Occurrence.segment (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod (.rmw Bool.false))).reads u.mem)
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod (.rmw Bool.false))).writes u.mem)],
              pending := u.pending,
              pc := Function.update u.pc (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).next (.prod (.rmw Bool.false)) u.mem).cursor) }
          have hstU : step (launch keep w) u (.agent (prodAgent r (bp r j))) u1 :=
            step.segment huPC rfl (by rw [launch_program_prod]; rfl) hstepU_acc (by rw [launch_program_prod]; exact hrunU')
          have hnxG : ((compiledGemmLaunch keep cfg w).program (gemmProd r j)).next (.inl .afterFirst) s.mem = .finish := by
            simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
            rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .afterFirst s.mem hgd]
          have hnxU : ((launch keep w).program (prodAgent r (bp r j))).next (.prod (.rmw Bool.false)) u.mem = .finish := by
            rw [launch_program_prod, (stagesOf_good keep (.prod r (bp r j))).next (.prod (.rmw Bool.false)) u.mem (inv_guard hIU)]
            have G := prod_groups keep r (bp r j)
            simp [grpOf, G.2.2.1, fixedNext]
          have hlocU_other : ∀ b : Agent, b ≠ prodAgent r (bp r j) → DistState.SameLocal b u.mem uMem' := by
            intro b hne
            obtain ⟨⟨bU, rfl⟩, _⟩ := ((stagesOf_good keep (.prod r (bp r j))).footprints (.prod (.rmw Bool.false))).confined u.mem uMem' hrunU'
            exact sameLocal_setView_ne u.mem hne bU
          refine ⟨u1, by simpa [simMapAgent_prod] using hstU,
            ⟨⟨scU ++ [.agent (prodAgent r (bp r j))], run_snoc hrunU hstU⟩,
             fun q hq => by rw [hfrG q, hfrU q, hsim.cellEq q hq],
             fun q hqi => by rw [hfrG q]; exact hsim.inputPres q hqi,
             fun q hnw => by rw [hfrG q]; exact hsim.extPres q hnw,
             ?_, ?_, ?_, ?_, hpcDom' _, ?_, ?_, ?_, hsim.pendG, hsim.pendU, ?_, ?_, ?_, ?_,
             fun r' => by rw [hfrG]; exact hsim.readyCell01 r', ?_⟩⟩
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; rw [hundG, hsim.prodUndef r' j']
            · have hl := hlocG (gemmProd r' j') heq
              have hu : (mem.view (gemmProd r' j')).undef = (s.mem.view (gemmProd r' j')).undef := by
                have := congrArg BlockState.undef hl; simpa using this.symm
              rw [hu, hsim.prodUndef r' j']
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.ctaLocal r') (hlocU_other _ hne2))
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.laneLocal r' t') (hlocU_other _ hne2))
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; simp [Function.update_self, hnxG, Next.cursor]
            · simp only [Function.update, heq, ↓reduceIte]
              have hl := hlocG (gemmProd r' j') heq; have hpg := hsim.prodGuard r' j'
              cases hpc : s.pc (gemmProd r' j') with
              | none => trivial
              | some cur =>
                rw [hpc] at hpg; cases cur with
                | ready p' => cases p' with
                  | inr _ => trivial
                  | inl gpc' => cases gpc' with
                    | counter => have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
                    | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
                | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
          · intro r' j'; dsimp only [u1]
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; simp [Function.update_self, hnxG, hnxU, Next.cursor, CurSim]
            · have hneU : prodAgent r' (bp r' j') ≠ prodAgent r (bp r j) := by
                intro h; have := Who.agent_inj (w := .prod r' (bp r' j')) (w' := .prod r (bp r j)) h
                obtain ⟨rfl, hp⟩ := Who.prod.inj this; exact heq (by rw [(bp r').injective hp])
              simp only [Function.update, heq, hneU, ↓reduceIte]; exact hsim.pcProd r' j'
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcCta r'
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcLane r' t'
          · dsimp only [u1]; refine histSim_append_one hsim.histSim ⟨by rw [simMapAgent_prod], ?_, Or.inl ?_⟩
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]; exact hWG.trans hWU.symm
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]; exact hRG.trans hRU.symm
          · dsimp only [u1]; show (u.history ++ [_]).filterMap Occurrence.event? = _
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]; exact hsim.traceSim
          · intro y hy q k md hacc hwr
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoWriteInput y hy q k md hacc hwr
            · cases k <;> cases md <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
              simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hWG] at hacc
          · intro y hy b t hev
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoInit y hy b t hev
            · cases hev
          · intro r'
            rcases hsim.cntReset r' with ⟨j', hj'⟩ | hc0
            · left
              have hne : gemmProd r' j' ≠ gemmProd r j := by
                intro heq; obtain ⟨rfl, rfl⟩ := gemmProd_inj heq
                rcases hj' with (h | ⟨_, _, _, h⟩) | h | h | ⟨_, h⟩ <;> (rw [atPC] at h; cases h)
              exact ⟨j', by simp only [Function.update, hne, ↓reduceIte]; exact hj'⟩
            · right; rw [hfrG]; exact hc0
        | afterLast =>
          have hgd := hsim.prodGuard r j; rw [atPC] at hgd
          obtain ⟨σ', hrunG, hRG, hWG, hgd', hlocG, hundG, hfrG⟩ :=
            compiledProd_cut1_last_exec keep Bool.false cfg r j s.mem hgd
          simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] at success
          rw [hrunG] at success; cases success
          obtain ⟨uMem', hrunU', hRU, hWU, hfrU⟩ := prodRmw_writes_exact keep r (bp r j) Bool.true u.mem hIU
          let u1 : Config A2AConsumerSound.PC :=
            { mem := uMem', history := u.history ++ [Occurrence.segment (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod (.rmw Bool.true))).reads u.mem)
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod (.rmw Bool.true))).writes u.mem)],
              pending := u.pending,
              pc := Function.update u.pc (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).next (.prod (.rmw Bool.true)) u.mem).cursor) }
          have hstU : step (launch keep w) u (.agent (prodAgent r (bp r j))) u1 :=
            step.segment huPC rfl (by rw [launch_program_prod]; rfl) hstepU_acc (by rw [launch_program_prod]; exact hrunU')
          have hnxG : ((compiledGemmLaunch keep cfg w).program (gemmProd r j)).next (.inl .afterLast) s.mem =
              .emitGroup ((gProdReady keep r).head.emission (gemmProd r j)) [] (fun _ => .inl .reset) := by
            simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
            rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .afterLast s.mem hgd]
            simp only [effKeep, Bool.not_false, Bool.and_true]
          have hnxU : ((launch keep w).program (prodAgent r (bp r j))).next (.prod (.rmw Bool.true)) u.mem =
              .emitGroup ((gProdReady keep r).head.emission (prodAgent r (bp r j))) [] (fun _ => .prod .ready) := by
            rw [launch_program_prod, (stagesOf_good keep (.prod r (bp r j))).next (.prod (.rmw Bool.true)) u.mem (inv_guard hIU)]
            simp only [grpOf, prodGroup_ready_eq, fixedNext, prodCont]; rfl
          have hlocU_other : ∀ b : Agent, b ≠ prodAgent r (bp r j) → DistState.SameLocal b u.mem uMem' := by
            intro b hne
            obtain ⟨⟨bU, rfl⟩, _⟩ := ((stagesOf_good keep (.prod r (bp r j))).footprints (.prod (.rmw Bool.true))).confined u.mem uMem' hrunU'
            exact sameLocal_setView_ne u.mem hne bU
          refine ⟨u1, by simpa [simMapAgent_prod] using hstU,
            ⟨⟨scU ++ [.agent (prodAgent r (bp r j))], run_snoc hrunU hstU⟩,
             fun q hq => by rw [hfrG q, hfrU q, hsim.cellEq q hq],
             fun q hqi => by rw [hfrG q]; exact hsim.inputPres q hqi,
             fun q hnw => by rw [hfrG q]; exact hsim.extPres q hnw,
             ?_, ?_, ?_, ?_, hpcDom' _, ?_, ?_, ?_, hsim.pendG, hsim.pendU, ?_, ?_, ?_, ?_,
             fun r' => by rw [hfrG]; exact hsim.readyCell01 r', ?_⟩⟩
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; rw [hundG, hsim.prodUndef r' j']
            · have hl := hlocG (gemmProd r' j') heq
              have hu : (mem.view (gemmProd r' j')).undef = (s.mem.view (gemmProd r' j')).undef := by
                have := congrArg BlockState.undef hl; simpa using this.symm
              rw [hu, hsim.prodUndef r' j']
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.ctaLocal r') (hlocU_other _ hne2))
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.laneLocal r' t') (hlocU_other _ hne2))
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; simp only [Function.update_self, hnxG, Next.cursor]; exact hgd'
            · simp only [Function.update, heq, ↓reduceIte]
              have hl := hlocG (gemmProd r' j') heq; have hpg := hsim.prodGuard r' j'
              cases hpc : s.pc (gemmProd r' j') with
              | none => trivial
              | some cur =>
                rw [hpc] at hpg; cases cur with
                | ready p' => cases p' with
                  | inr _ => trivial
                  | inl gpc' => cases gpc' with
                    | counter => have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
                    | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
                | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
          · intro r' j'; dsimp only [u1]
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq
              simp only [Function.update_self, hnxG, hnxU, Next.cursor, CurSim, mapEmit, List.map_nil, true_and]
              exact ⟨by cases keep <;> simp [gProdReady, SiteEvent.emission, SiteEvent.event, simMapAgent_prod], fun _ _ => rfl⟩
            · have hneU : prodAgent r' (bp r' j') ≠ prodAgent r (bp r j) := by
                intro h; have := Who.agent_inj (w := .prod r' (bp r' j')) (w' := .prod r (bp r j)) h
                obtain ⟨rfl, hp⟩ := Who.prod.inj this; exact heq (by rw [(bp r').injective hp])
              simp only [Function.update, heq, hneU, ↓reduceIte]; exact hsim.pcProd r' j'
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcCta r'
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcLane r' t'
          · dsimp only [u1]; refine histSim_append_one hsim.histSim ⟨by rw [simMapAgent_prod], ?_, Or.inl ?_⟩
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]; exact hWG.trans hWU.symm
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]; exact hRG.trans hRU.symm
          · dsimp only [u1]; show (u.history ++ [_]).filterMap Occurrence.event? = _
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]; exact hsim.traceSim
          · intro y hy q k md hacc hwr
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoWriteInput y hy q k md hacc hwr
            · cases k <;> cases md <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
              simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hWG] at hacc
          · intro y hy b t hev
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoInit y hy b t hev
            · cases hev
          · intro r'
            by_cases hr' : r' = r
            · subst hr'; left; refine ⟨j, Or.inl (Or.inr ?_)⟩
              simp only [Function.update_self, hnxG, Next.cursor]
              exact ⟨_, _, _, rfl⟩
            · rcases hsim.cntReset r' with ⟨j', hj'⟩ | hc0
              · left
                have hne : gemmProd r' j' ≠ gemmProd r j := fun h => hr' (gemmProd_inj h).1
                exact ⟨j', by simp only [Function.update, hne, ↓reduceIte]; exact hj'⟩
              · right; rw [hfrG]; exact hc0
        | reset =>
          have hgd := hsim.prodGuard r j; rw [atPC] at hgd
          obtain ⟨σ', hrunG, hRG, hWG, hlocG, hundG, hcntG, hfrG⟩ :=
            compiledProd_cut2_reset_exec keep Bool.false cfg r j s.mem hgd
          simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] at success
          rw [hrunG] at success; cases success
          obtain ⟨uMem', hrunU', hRU, hWU, hcntU, hfrU⟩ := prodReady_writes_exact keep r (bp r j) u.mem hIU
          let u1 : Config A2AConsumerSound.PC :=
            { mem := uMem', history := u.history ++ [Occurrence.segment (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod .ready)).reads u.mem)
                ((((launch keep w).program (prodAgent r (bp r j))).segment (.prod .ready)).writes u.mem)],
              pending := u.pending,
              pc := Function.update u.pc (prodAgent r (bp r j))
                ((((launch keep w).program (prodAgent r (bp r j))).next (.prod .ready) u.mem).cursor) }
          have hstU : step (launch keep w) u (.agent (prodAgent r (bp r j))) u1 :=
            step.segment huPC rfl (by rw [launch_program_prod]; rfl) hstepU_acc (by rw [launch_program_prod]; exact hrunU')
          have hnxG : ((compiledGemmLaunch keep cfg w).program (gemmProd r j)).next (.inl .reset) s.mem = .finish := by
            simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
            rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .reset s.mem hgd]
          have hnxU : ((launch keep w).program (prodAgent r (bp r j))).next (.prod .ready) u.mem = .finish := by
            rw [launch_program_prod, (stagesOf_good keep (.prod r (bp r j))).next (.prod .ready) u.mem (inv_guard hIU)]
            have G := prod_groups keep r (bp r j)
            simp [grpOf, G.2.2.2.1, fixedNext]
          have hlocU_other : ∀ b : Agent, b ≠ prodAgent r (bp r j) → DistState.SameLocal b u.mem uMem' := by
            intro b hne
            obtain ⟨⟨bU, rfl⟩, _⟩ := ((stagesOf_good keep (.prod r (bp r j))).footprints (.prod .ready)).confined u.mem uMem' hrunU'
            exact sameLocal_setView_ne u.mem hne bU
          refine ⟨u1, by simpa [simMapAgent_prod] using hstU,
            ⟨⟨scU ++ [.agent (prodAgent r (bp r j))], run_snoc hrunU hstU⟩,
             ?_, ?_, ?_, ?_, ?_, ?_, ?_, hpcDom' _, ?_, ?_, ?_, hsim.pendG, hsim.pendU, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
          · intro q hq
            by_cases hc : q = counterAddr r.val
            · subst hc; rw [hcntG, hcntU]
            · rw [hfrG q hc, hfrU q hc, hsim.cellEq q hq]
          · intro q hqi
            have hnw := isGemmInput_not_written hqi
            rw [hfrG q (fun h => hnw (by rw [h]; exact Or.inr (Or.inr (Or.inl rfl))))]; exact hsim.inputPres q hqi
          · intro q hnw
            rw [hfrG q (fun h => hnw (by rw [h]; exact Or.inr (Or.inr (Or.inl rfl))))]; exact hsim.extPres q hnw
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; rw [hundG, hsim.prodUndef r' j']
            · have hl := hlocG (gemmProd r' j') heq
              have hu : (mem.view (gemmProd r' j')).undef = (s.mem.view (gemmProd r' j')).undef := by
                have := congrArg BlockState.undef hl; simpa using this.symm
              rw [hu, hsim.prodUndef r' j']
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.ctaLocal r') (hlocU_other _ hne2))
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            exact sameLocal_trans (sameLocal_symm (hlocG _ hne1)) (sameLocal_trans (hsim.laneLocal r' t') (hlocU_other _ hne2))
          · intro r' j'
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; simp [Function.update_self, hnxG, Next.cursor]
            · simp only [Function.update, heq, ↓reduceIte]
              have hl := hlocG (gemmProd r' j') heq; have hpg := hsim.prodGuard r' j'
              cases hpc : s.pc (gemmProd r' j') with
              | none => trivial
              | some cur =>
                rw [hpc] at hpg; cases cur with
                | ready p' => cases p' with
                  | inr _ => trivial
                  | inl gpc' => cases gpc' with
                    | counter => have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
                    | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
                | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
          · intro r' j'; dsimp only [u1]
            by_cases heq : gemmProd r' j' = gemmProd r j
            · obtain ⟨rfl, rfl⟩ := gemmProd_inj heq; simp [Function.update_self, hnxG, hnxU, Next.cursor, CurSim]
            · have hneU : prodAgent r' (bp r' j') ≠ prodAgent r (bp r j) := by
                intro h; have := Who.agent_inj (w := .prod r' (bp r' j')) (w' := .prod r (bp r j)) h
                obtain ⟨rfl, hp⟩ := Who.prod.inj this; exact heq (by rw [(bp r').injective hp])
              simp only [Function.update, heq, hneU, ↓reduceIte]; exact hsim.pcProd r' j'
          · intro r'; dsimp only [u1]
            have hne1 : ctaAgent r' ≠ gemmProd r j := by intro h; cases h
            have hne2 : ctaAgent r' ≠ prodAgent r (bp r j) := by intro h; cases h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcCta r'
          · intro r' t'; dsimp only [u1]
            have hne1 : laneAgent r' t' ≠ gemmProd r j := by intro h; simp [laneAgent, gemmProd] at h
            have hne2 : laneAgent r' t' ≠ prodAgent r (bp r j) := by intro h; simp [laneAgent, prodAgent] at h
            simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcLane r' t'
          · dsimp only [u1]; refine histSim_append_one hsim.histSim ⟨by rw [simMapAgent_prod], ?_, Or.inl ?_⟩
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]; exact hWG.trans hWU.symm
            · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, launch_program_prod]; exact hRG.trans hRU.symm
          · dsimp only [u1]; show (u.history ++ [_]).filterMap Occurrence.event? = _
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]; exact hsim.traceSim
          · intro y hy q k md hacc hwr
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoWriteInput y hy q k md hacc hwr
            · cases k <;> cases md <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
              simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hWG, Set.mem_singleton_iff] at hacc
              subst hacc; exact ⟨fun h => isGemmInput_not_written h (Or.inr (Or.inr (Or.inl rfl))), by simp [counterAddr]⟩
          · intro y hy b t hev
            simp only [List.mem_append, List.mem_singleton] at hy
            rcases hy with hy | rfl
            · exact hsim.histNoInit y hy b t hev
            · cases hev
          · intro r'
            rw [hfrG (readyAddr r'.val) (by simp [readyAddr, counterAddr])]
            exact hsim.readyCell01 r'
          · intro r'
            by_cases hr' : r' = r
            · subst hr'; right; exact hcntG
            · rcases hsim.cntReset r' with ⟨j', hj'⟩ | hc0
              · left
                have hne : gemmProd r' j' ≠ gemmProd r j := fun h => hr' (gemmProd_inj h).1
                exact ⟨j', by simp only [Function.update, hne, ↓reduceIte]; exact hj'⟩
              · right; rw [hfrG (counterAddr r'.val) (fun h => hr' (counterAddr_inj h))]; exact hc0
    | cta r =>
      cases p with
      | inl _ => simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_agent, liftGemmCons] at success
      | inr cpc =>
        have hfs := (stagesOf_good keep (.cta r)).footprints cpc
        have hlocC := hsim.ctaLocal r
        have hIS : Inv keep (.cta r) cpc (s.mem.view (ctaAgent r)) :=
          (inv_memFree keep (.cta r) cpc).sameLocal (sameLocal_symm hlocC) hIU
        have hagR : DistState.AgreesOn (((stagesOf keep (.cta r)).program.segment cpc).reads s.mem) s.mem u.mem :=
          fun q hq => hsim.cellEq q (consumer_reads_ne_gemm (Or.inl ⟨r, rfl⟩) hIS hq)
        obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine s.mem u.mem hagR hlocC
        have hrunS : ((stagesOf keep (.cta r)).program.segment cpc).run s.mem = some mem := by
          simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_agent, liftGemmCons, effKeep] using success
        obtain ⟨uMem', hrunU', hagW, hlocW⟩ := hdet mem hrunS
        let u1 : Config A2AConsumerSound.PC :=
          { mem := uMem', history := u.history ++ [Occurrence.segment (ctaAgent r)
              ((((launch keep w).program (ctaAgent r)).segment cpc).reads u.mem)
              ((((launch keep w).program (ctaAgent r)).segment cpc).writes u.mem)],
            pending := u.pending,
            pc := Function.update u.pc (ctaAgent r)
              ((((launch keep w).program (ctaAgent r)).next cpc u.mem).cursor) }
        have hstU : step (launch keep w) u (.agent (ctaAgent r)) u1 :=
          step.segment huPC rfl (by rw [launch_program_cta]; rfl) hstepU_acc (by rw [launch_program_cta]; exact hrunU')
        have hnxEq : ((stagesOf keep (.cta r)).program.next cpc s.mem) =
            ((stagesOf keep (.cta r)).program.next cpc u.mem) :=
          (stagesOf_good keep (.cta r)).nextLocal cpc s.mem u.mem hagR hlocC
        have hlocS_other : ∀ b : Agent, b ≠ ctaAgent r → DistState.SameLocal b s.mem mem := by
          intro b hne
          obtain ⟨⟨bS, rfl⟩, _⟩ := hfs.confined s.mem mem hrunS
          exact sameLocal_setView_ne s.mem hne bS
        have hlocU_other : ∀ b : Agent, b ≠ ctaAgent r → DistState.SameLocal b u.mem uMem' := by
          intro b hne
          obtain ⟨⟨bU, rfl⟩, _⟩ := hfs.confined u.mem uMem' hrunU'
          exact sameLocal_setView_ne u.mem hne bU
        have hWsym : ∀ q ∈ ((stagesOf keep (.cta r)).program.segment cpc).writes s.mem,
            q.region = "symm" := by
          intro q hq
          have hf := (foot_ok keep (.cta r) cpc hIS s.mem).2 q hq
          cases cpc with
          | cta cs => cases cs <;> simp [footW, ctaW] at hf; exact hf.1
          | _ => simp [footW] at hf
        refine ⟨u1, by simpa [WhoG.agent, simMapAgent_cta] using hstU,
          ⟨⟨scU ++ [.agent (ctaAgent r)], run_snoc hrunU hstU⟩,
           ?_, ?_, ?_, ?_, ?_, ?_, ?_, hpcDom' _, ?_, ?_, ?_, hsim.pendG, hsim.pendU, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
        · intro q hq
          by_cases hwq : q ∈ ((stagesOf keep (.cta r)).program.segment cpc).writes s.mem
          · exact hagW q hwq
          · rw [hfs.frame s.mem mem hrunS q hwq, hfs.frame u.mem uMem' hrunU' q (by rw [hwEq]; exact hwq), hsim.cellEq q hq]
        · intro q hqi
          have hnw : q ∉ ((stagesOf keep (.cta r)).program.segment cpc).writes s.mem := fun hw =>
            isGemmInput_not_written hqi (Or.inr (Or.inl (hWsym q hw)))
          rw [hfs.frame s.mem mem hrunS q hnw]; exact hsim.inputPres q hqi
        · intro q hnw0
          have hnw : q ∉ ((stagesOf keep (.cta r)).program.segment cpc).writes s.mem := fun hw =>
            hnw0 (Or.inr (Or.inl (hWsym q hw)))
          rw [hfs.frame s.mem mem hrunS q hnw]; exact hsim.extPres q hnw0
        · intro r' j'
          have hne : gemmProd r' j' ≠ ctaAgent r := by intro h; cases h
          have hl := hlocS_other _ hne
          have hu : (mem.view (gemmProd r' j')).undef = (s.mem.view (gemmProd r' j')).undef := by
            have := congrArg BlockState.undef hl; simpa using this.symm
          rw [hu, hsim.prodUndef r' j']
        · intro r'
          by_cases hr' : r' = r
          · subst hr'; exact hlocW
          · have hne : ctaAgent r' ≠ ctaAgent r := fun h => hr' (by have := Who.agent_inj (w := .cta r') (w' := .cta r) h; cases this; rfl)
            exact sameLocal_trans (sameLocal_symm (hlocS_other _ hne)) (sameLocal_trans (hsim.ctaLocal r') (hlocU_other _ hne))
        · intro r' t'
          have hne : laneAgent r' t' ≠ ctaAgent r := by intro h; cases h
          exact sameLocal_trans (sameLocal_symm (hlocS_other _ hne)) (sameLocal_trans (hsim.laneLocal r' t') (hlocU_other _ hne))
        · intro r' j'
          have hne : gemmProd r' j' ≠ ctaAgent r := by intro h; cases h
          simp only [Function.update, hne, ↓reduceIte]
          have hl := hlocS_other _ hne; have hpg := hsim.prodGuard r' j'
          cases hpc : s.pc (gemmProd r' j') with
          | none => trivial
          | some cur =>
            rw [hpc] at hpg; cases cur with
            | ready p' => cases p' with
              | inr _ => trivial
              | inl gpc' => cases gpc' with
                | counter => have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
                | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
            | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
        · intro r' j'; dsimp only [u1]
          have hne1 : gemmProd r' j' ≠ ctaAgent r := by intro h; cases h
          have hne2 : prodAgent r' (bp r' j') ≠ ctaAgent r := by intro h; cases h
          simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcProd r' j'
        · intro r'; dsimp only [u1]
          by_cases hr' : r' = r
          · subst hr'
            simp only [WhoG.agent, Function.update_self, compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta,
              liftGemmCons, effKeep, Bool.not_false, Bool.and_true, launch_program_cta, hnxEq]
            cases hnx : (stagesOf keep (.cta r')).program.next cpc u.mem with
            | finish => simp [Next.cursor, CurSim]
            | emitGroup h1 t1 k1 =>
              have hact : ∀ e ∈ h1 :: t1, e.actor = ctaAgent r' := by
                have hg' := (stagesOf_good keep (.cta r')).next_emit hnx
                exact fun e he => (groupOf_ok keep (.cta r') cpc hg'.1 []).actor e he
              have hm1 : mapEmit (simMapAgent bp) h1 = h1 := by
                have := hact h1 List.mem_cons_self; cases h1; dsimp only at this; subst this; rfl
              have hm2 : t1.map (mapEmit (simMapAgent bp)) = t1 := by
                have aux : ∀ l : List Emission, (∀ e ∈ l, e.actor = ctaAgent r') → l.map (mapEmit (simMapAgent bp)) = l := by
                  intro l hl; induction l with
                  | nil => rfl
                  | cons e es ih =>
                    have ha := hl e List.mem_cons_self; cases e; dsimp only at ha; subst ha
                    simp [mapEmit, simMapAgent_cta, ih (fun e' he' => hl e' (List.mem_cons_of_mem _ he'))]
                exact aux t1 (fun e he => hact e (List.mem_cons_of_mem _ he))
              simp only [Next.cursor, CurSim, hm1, hm2, true_and]; exact fun _ _ => rfl
          · have hne : ctaAgent r' ≠ ctaAgent r := fun h => hr' (by have := Who.agent_inj (w := .cta r') (w' := .cta r) h; cases this; rfl)
            simp only [WhoG.agent, Function.update, hne, ↓reduceIte]; exact hsim.pcCta r'
        · intro r' t'; dsimp only [u1]
          have hne : laneAgent r' t' ≠ ctaAgent r := by intro h; cases h
          simp only [WhoG.agent, Function.update, hne, ↓reduceIte]; exact hsim.pcLane r' t'
        · dsimp only [u1]; refine histSim_append_one hsim.histSim ⟨rfl, ?_, Or.inl ?_⟩
          · simp only [WhoG.agent, compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta, liftGemmCons, effKeep,
              Bool.not_false, Bool.and_true, launch_program_cta]
            exact hwEq.symm
          · simp only [WhoG.agent, compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta, liftGemmCons, effKeep,
              Bool.not_false, Bool.and_true, launch_program_cta]
            exact hrEq.symm
        · dsimp only [u1]; show (u.history ++ [_]).filterMap Occurrence.event? = _
          simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]; exact hsim.traceSim
        · intro y hy q k md hacc hwr
          simp only [List.mem_append, List.mem_singleton] at hy
          rcases hy with hy | rfl
          · exact hsim.histNoWriteInput y hy q k md hacc hwr
          · cases k <;> cases md <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
            simp only [WhoG.agent, compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta, liftGemmCons, effKeep,
              Bool.not_false, Bool.and_true] at hacc
            have hs := hWsym q hacc
            exact ⟨fun h => isGemmInput_not_written h (Or.inr (Or.inl hs)), by rw [hs]; decide⟩
        · intro y hy b t hev
          simp only [List.mem_append, List.mem_singleton] at hy
          rcases hy with hy | rfl
          · exact hsim.histNoInit y hy b t hev
          · cases hev
        · intro r'
          have hnw : readyAddr r'.val ∉ ((stagesOf keep (.cta r)).program.segment cpc).writes s.mem := fun hw => by
            have := hWsym _ hw; simp [readyAddr] at this
          rw [hfs.frame s.mem mem hrunS _ hnw]; exact hsim.readyCell01 r'
        · exact cntReset_of_other_step hsim.cntReset
            (fun r' j' => by have hne : gemmProd r' j' ≠ ctaAgent r := (by intro h; cases h); simp [WhoG.agent, Function.update, hne])
            (fun r' => hfs.frame s.mem mem hrunS _ (fun hw => by have := hWsym _ hw; simp [counterAddr] at this))
    | lane r t =>
      dsimp only [WhoG.agent, mapWhoG] at atPC huPC hIU hstepU_acc success ⊢
      cases p with
      | inl _ => simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons] at success
      | inr cpc =>
        have hfs := (stagesOf_good keep (.lane r t)).footprints cpc
        have hlocL := hsim.laneLocal r t
        have hIS : Inv keep (.lane r t) cpc (s.mem.view (laneAgent r t)) :=
          (inv_memFree keep (.lane r t) cpc).sameLocal (sameLocal_symm hlocL) hIU
        have hRempty : ((stagesOf keep (.lane r t)).program.segment cpc).reads s.mem = ∅ := by
          ext q; simp only [Set.mem_empty_iff_false, iff_false]
          intro hq; have := (foot_ok keep (.lane r t) cpc hIS s.mem).1 q hq; cases cpc <;> simp [footR] at this
        have hWempty : ((stagesOf keep (.lane r t)).program.segment cpc).writes s.mem = ∅ := by
          ext q; simp only [Set.mem_empty_iff_false, iff_false]
          intro hq; have := (foot_ok keep (.lane r t) cpc hIS s.mem).2 q hq; cases cpc <;> simp [footW] at this
        have hagR : DistState.AgreesOn (((stagesOf keep (.lane r t)).program.segment cpc).reads s.mem) s.mem u.mem := by
          rw [hRempty]; intro _ h; exact h.elim
        obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine s.mem u.mem hagR hlocL
        have hrunS : ((stagesOf keep (.lane r t)).program.segment cpc).run s.mem = some mem := by
          simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep] using success
        obtain ⟨uMem', hrunU', _, hlocW⟩ := hdet mem hrunS
        have hfrS : ∀ q, mem.cell q = s.mem.cell q := fun q => hfs.frame s.mem mem hrunS q (by rw [hWempty]; exact id)
        have hfrU : ∀ q, uMem'.cell q = u.mem.cell q := fun q => hfs.frame u.mem uMem' hrunU' q (by rw [hwEq, hWempty]; exact id)
        let u1 : Config A2AConsumerSound.PC :=
          { mem := uMem', history := u.history ++ [Occurrence.segment (laneAgent r t)
              ((((launch keep w).program (laneAgent r t)).segment cpc).reads u.mem)
              ((((launch keep w).program (laneAgent r t)).segment cpc).writes u.mem)],
            pending := u.pending,
            pc := Function.update u.pc (laneAgent r t)
              ((((launch keep w).program (laneAgent r t)).next cpc u.mem).cursor) }
        have hstU : step (launch keep w) u (.agent (laneAgent r t)) u1 :=
          step.segment huPC rfl (by rw [launch_program_lane]; rfl) hstepU_acc (by rw [launch_program_lane]; exact hrunU')
        have hnxEq : ((stagesOf keep (.lane r t)).program.next cpc s.mem) =
            ((stagesOf keep (.lane r t)).program.next cpc u.mem) :=
          (stagesOf_good keep (.lane r t)).nextLocal cpc s.mem u.mem hagR hlocL
        have hlocS_other : ∀ b : Agent, b ≠ laneAgent r t → DistState.SameLocal b s.mem mem := by
          intro b hne; obtain ⟨⟨bS, rfl⟩, _⟩ := hfs.confined s.mem mem hrunS; exact sameLocal_setView_ne s.mem hne bS
        have hlocU_other : ∀ b : Agent, b ≠ laneAgent r t → DistState.SameLocal b u.mem uMem' := by
          intro b hne; obtain ⟨⟨bU, rfl⟩, _⟩ := hfs.confined u.mem uMem' hrunU'; exact sameLocal_setView_ne u.mem hne bU
        refine ⟨u1, by simpa [simMapAgent_lane] using hstU,
          ⟨⟨scU ++ [.agent (laneAgent r t)], run_snoc hrunU hstU⟩,
           fun q hq => by rw [hfrS q, hfrU q, hsim.cellEq q hq],
           fun q hqi => by rw [hfrS q]; exact hsim.inputPres q hqi,
           fun q hnw => by rw [hfrS q]; exact hsim.extPres q hnw,
           ?_, ?_, ?_, ?_, hpcDom' _, ?_, ?_, ?_, hsim.pendG, hsim.pendU, ?_, ?_, ?_, ?_,
           fun r' => by rw [hfrS]; exact hsim.readyCell01 r',
           cntReset_of_other_step hsim.cntReset
             (fun r' j' => by have hne : gemmProd r' j' ≠ laneAgent r t := (by intro h; simp [gemmProd, laneAgent] at h); simp [Function.update, hne])
             (fun r' => hfrS _)⟩⟩
        · intro r' j'
          have hne : gemmProd r' j' ≠ laneAgent r t := by intro h; simp [gemmProd, laneAgent] at h
          have hl := hlocS_other _ hne
          have hu : (mem.view (gemmProd r' j')).undef = (s.mem.view (gemmProd r' j')).undef := by
            have := congrArg BlockState.undef hl; simpa using this.symm
          rw [hu, hsim.prodUndef r' j']
        · intro r'; dsimp only [u1]
          have hne : ctaAgent r' ≠ laneAgent r t := by intro h; cases h
          exact sameLocal_trans (sameLocal_symm (hlocS_other _ hne)) (sameLocal_trans (hsim.ctaLocal r') (hlocU_other _ hne))
        · intro r' t'; dsimp only [u1]
          by_cases hrt : r' = r ∧ t' = t
          · obtain ⟨rfl, rfl⟩ := hrt; exact hlocW
          · have hne : laneAgent r' t' ≠ laneAgent r t := by
              intro h; have := Who.agent_inj (w := .lane r' t') (w' := .lane r t) h; cases this; exact hrt ⟨rfl, rfl⟩
            exact sameLocal_trans (sameLocal_symm (hlocS_other _ hne)) (sameLocal_trans (hsim.laneLocal r' t') (hlocU_other _ hne))
        · intro r' j'
          have hne : gemmProd r' j' ≠ laneAgent r t := by intro h; simp [gemmProd, laneAgent] at h
          simp only [Function.update, hne, ↓reduceIte]
          have hl := hlocS_other _ hne; have hpg := hsim.prodGuard r' j'
          cases hpc : s.pc (gemmProd r' j') with
          | none => trivial
          | some cur =>
            rw [hpc] at hpg; cases cur with
            | ready p' => cases p' with
              | inr _ => trivial
              | inl gpc' => cases gpc' with
                | counter => have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
                | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
            | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
        · intro r' j'; dsimp only [u1]
          have hne1 : gemmProd r' j' ≠ laneAgent r t := by intro h; simp [gemmProd, laneAgent] at h
          have hne2 : prodAgent r' (bp r' j') ≠ laneAgent r t := by intro h; simp [prodAgent, laneAgent] at h
          simp only [Function.update, hne1, hne2, ↓reduceIte]; exact hsim.pcProd r' j'
        · intro r'; dsimp only [u1]
          have hne : ctaAgent r' ≠ laneAgent r t := by intro h; cases h
          simp only [Function.update, hne, ↓reduceIte]; exact hsim.pcCta r'
        · intro r' t'; dsimp only [u1]
          by_cases hrt : r' = r ∧ t' = t
          · obtain ⟨rfl, rfl⟩ := hrt
            simp only [Function.update_self, compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane,
              liftGemmCons, effKeep, Bool.not_false, Bool.and_true, launch_program_lane, hnxEq]
            cases hnx : (stagesOf keep (.lane r' t')).program.next cpc u.mem with
            | finish => simp [Next.cursor, CurSim]
            | emitGroup h1 t1 k1 =>
              have hact : ∀ e ∈ h1 :: t1, e.actor = laneAgent r' t' := by
                have hg' := (stagesOf_good keep (.lane r' t')).next_emit hnx
                exact fun e he => (groupOf_ok keep (.lane r' t') cpc hg'.1 []).actor e he
              have hm1 : mapEmit (simMapAgent bp) h1 = h1 := by
                have := hact h1 List.mem_cons_self; cases h1; dsimp only at this; subst this; rfl
              have hm2 : t1.map (mapEmit (simMapAgent bp)) = t1 := by
                have aux : ∀ l : List Emission, (∀ e ∈ l, e.actor = laneAgent r' t') → l.map (mapEmit (simMapAgent bp)) = l := by
                  intro l hl; induction l with
                  | nil => rfl
                  | cons e es ih =>
                    have ha := hl e List.mem_cons_self; cases e; dsimp only at ha; subst ha
                    simp [mapEmit, simMapAgent_lane, ih (fun e' he' => hl e' (List.mem_cons_of_mem _ he'))]
                exact aux t1 (fun e he => hact e (List.mem_cons_of_mem _ he))
              simp only [Next.cursor, CurSim, hm1, hm2, true_and]; exact fun _ _ => rfl
          · have hne : laneAgent r' t' ≠ laneAgent r t := by
              intro h; have := Who.agent_inj (w := .lane r' t') (w' := .lane r t) h; cases this; exact hrt ⟨rfl, rfl⟩
            simp only [Function.update, hne, ↓reduceIte]; exact hsim.pcLane r' t'
        · dsimp only [u1]; refine histSim_append_one hsim.histSim ⟨rfl, ?_, Or.inl ?_⟩
          · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep,
              Bool.not_false, Bool.and_true, launch_program_lane]; exact hwEq.symm
          · simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep,
              Bool.not_false, Bool.and_true, launch_program_lane]; exact hrEq.symm
        · dsimp only [u1]; show (u.history ++ [_]).filterMap Occurrence.event? = _
          simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]; exact hsim.traceSim
        · intro y hy q k md hacc hwr
          simp only [List.mem_append, List.mem_singleton] at hy
          rcases hy with hy | rfl
          · exact hsim.histNoWriteInput y hy q k md hacc hwr
          · cases k <;> cases md <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
            simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep, hWempty] at hacc
        · intro y hy b t' hev
          simp only [List.mem_append, List.mem_singleton] at hy
          rcases hy with hy | rfl
          · exact hsim.histNoInit y hy b t' hev
          · cases hev
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hsim.pcDom a (by rw [atPC]; rfl)
    obtain ⟨kU, huPC, hkSim⟩ := curSim_waiting_fwd (simRel_pc_whoG hsim x) atPC
    have hxU := CU.u.2.2.2.2 (mapWhoG bp x); rw [huPC] at hxU
    obtain ⟨pU, hgU, rfl, _⟩ := hxU
    -- Recover the `pG` whose `grpOfG` gave `(h, t)` via `unmapWho` / `UInvG`? Actually `h :: t` matches `grpOf` directly!
    -- Even better: recover `pG` from `pU`!
    have hge : ∀ e ∈ h :: t, GoodEmit keep e ∧ e.event.AccessibleBy (consumerArgs 0).symmetric (simMapAgent bp e.actor) := by
      -- Map `pU` back to `pG` and apply `grpOfG_goodEmit`!
      cases x with
      | prod r j =>
        cases pU with
        | prod sp =>
          cases sp with
          | start =>
            have h1 := grpOfG_goodEmit keep bp (.prod r j) (.inl .counter) rfl
            have h12 : grpOf keep (mapWhoG bp (.prod r j)) (.prod .start) = _ := h1.2
            rw [h12] at hgU; obtain ⟨hh, ht⟩ := Prod.mk.inj (Option.some.inj hgU)
            have hhead : h = (gProdCounter r).head.emission (gemmProd r j) := by
              have hown := owned h List.mem_cons_self
              have hact : h.actor = gemmProd r j := by
                have h1' := owned h List.mem_cons_self
                cases ha : h.actor with
                | thread c g th =>
                  rw [ha] at h1'; simp [Agent.within, WhoG.agent, gemmProd] at h1'
                  rcases h1' with ⟨rfl, rfl, rfl⟩; rfl
                | _ => rw [ha] at h1'; simp [Agent.within, WhoG.agent, gemmProd] at h1'
              cases h with | mk a' ev' d' =>
              dsimp only at hact; subst hact
              simp only [mapEmit, gProdCounter, gProdCounterMode, Bool.false_eq_true, ↓reduceIte,
                SiteEvent.emission, SiteEvent.event, simMapAgent_prod] at hh
              cases hh; rfl
            have htail : t = [] := by cases t <;> simp at ht; rfl
            subst hhead htail; exact h1.1
          | rmw last =>
            cases last
            · have G := prod_groups keep r (bp r j); simp [grpOf, mapWhoG, G.2.2.1] at hgU
            · have h1 := grpOfG_goodEmit keep bp (.prod r j) (.inl .afterLast)
                (h := (gProdReady keep r).head.emission (gemmProd r j)) (t := []) (by simp [grpOfG, prodGrpMode, effKeep])
              have h12 : grpOf keep (mapWhoG bp (.prod r j)) (.prod (.rmw Bool.true)) = _ := h1.2
              rw [h12] at hgU; obtain ⟨hh, ht⟩ := Prod.mk.inj (Option.some.inj hgU)
              have hhead : h = (gProdReady keep r).head.emission (gemmProd r j) := by
                have h1' := owned h List.mem_cons_self
                have hact : h.actor = gemmProd r j := by
                  cases ha : h.actor with
                  | thread c g th =>
                    rw [ha] at h1'; simp [Agent.within, WhoG.agent, gemmProd] at h1'
                    rcases h1' with ⟨rfl, rfl, rfl⟩; rfl
                  | _ => rw [ha] at h1'; simp [Agent.within, WhoG.agent, gemmProd] at h1'
                cases h with | mk a' ev' d' =>
                dsimp only at hact; subst hact
                cases keep <;> simp only [mapEmit, gProdReady, SiteEvent.emission, SiteEvent.event, simMapAgent_prod] at hh <;> (cases hh; rfl)
              have htail : t = [] := by cases t <;> simp at ht; rfl
              subst hhead htail; exact h1.1
          | ready => have G := prod_groups keep r (bp r j); simp [grpOf, mapWhoG, G.2.2.2.1] at hgU
          | stuck => have G := prod_groups keep r (bp r j); simp [grpOf, mapWhoG, G.2.2.2.2] at hgU
        | _ => simp [grpOf, mapWhoG] at hgU
      | cta r =>
        have hact : ∀ e ∈ h :: t, e.actor = ctaAgent r := by
          intro e he
          have he2 : mapEmit (simMapAgent bp) e ∈ mapEmit (simMapAgent bp) h :: t.map (mapEmit (simMapAgent bp)) := by
            simp only [List.mem_cons] at he
            rcases he with rfl | he
            · exact List.mem_cons_self
            · exact List.mem_cons_of_mem _ (List.mem_map_of_mem he)
          have h2 := (groupOf_ok keep (.cta r) pU hgU []).actor _ he2
          simp only [mapEmit] at h2
          cases ha : e.actor with
          | thread c g th =>
            rcases c with ⟨r', pid⟩
            cases pid with
            | nil => rw [ha] at h2; cases h2
            | cons j' rest => cases rest with
              | nil => cases g with
                | zero => rw [ha] at h2; cases h2
                | succ g' => cases g' with
                  | zero => cases th with
                    | zero => rw [ha] at h2; dsimp only [simMapAgent] at h2; split_ifs at h2 <;> cases h2
                    | succ _ => rw [ha] at h2; cases h2
                  | succ _ => rw [ha] at h2; cases h2
              | cons _ _ => rw [ha] at h2; cases h2
          | rank _ | group _ _ => rw [ha] at h2; cases h2
          | cta _ => rw [ha] at h2; exact h2
        have hheq : mapEmit (simMapAgent bp) h = h := by
          have := hact h List.mem_cons_self; cases h; dsimp only at this; subst this; rfl
        have hteq : t.map (mapEmit (simMapAgent bp)) = t := by
          have aux : ∀ l : List Emission, (∀ e ∈ l, e.actor = ctaAgent r) → l.map (mapEmit (simMapAgent bp)) = l := by
            intro l hl; induction l with
            | nil => rfl
            | cons e es ih =>
              have ha := hl e List.mem_cons_self; cases e; dsimp only at ha; subst ha
              simp [mapEmit, simMapAgent_cta, ih (fun e' he' => hl e' (List.mem_cons_of_mem _ he'))]
          exact aux t (fun e he => hact e (List.mem_cons_of_mem _ he))
        rw [hheq, hteq] at hgU
        have h2 := grpOfG_goodEmit keep bp (.cta r) (.inr pU) (by simpa [grpOfG, effKeep] using hgU)
        exact h2.1
      | lane r t' =>
        have hact : ∀ e ∈ h :: t, e.actor = laneAgent r t' := by
          intro e he
          have he2 : mapEmit (simMapAgent bp) e ∈ mapEmit (simMapAgent bp) h :: t.map (mapEmit (simMapAgent bp)) := by
            simp only [List.mem_cons] at he
            rcases he with rfl | he
            · exact List.mem_cons_self
            · exact List.mem_cons_of_mem _ (List.mem_map_of_mem he)
          have h2 := (groupOf_ok keep (.lane r t') pU hgU []).actor _ he2
          simp only [mapEmit] at h2
          cases ha : e.actor with
          | thread c g th =>
            rcases c with ⟨r', pid⟩
            cases pid with
            | nil => rw [ha] at h2; cases h2
            | cons j' rest => cases rest with
              | nil => cases g with
                | zero => rw [ha] at h2; exact h2
                | succ g' => cases g' with
                  | zero => cases th with
                    | zero => rw [ha] at h2; dsimp only [simMapAgent] at h2; split_ifs at h2 <;> cases h2
                    | succ _ => rw [ha] at h2; cases h2
                  | succ _ => rw [ha] at h2; cases h2
              | cons _ _ => rw [ha] at h2; cases h2
          | rank _ | cta _ | group _ _ => rw [ha] at h2; cases h2
        have hheq : mapEmit (simMapAgent bp) h = h := by
          have := hact h List.mem_cons_self; cases h; dsimp only at this; subst this; rfl
        have hteq : t.map (mapEmit (simMapAgent bp)) = t := by
          have aux : ∀ l : List Emission, (∀ e ∈ l, e.actor = laneAgent r t') → l.map (mapEmit (simMapAgent bp)) = l := by
            intro l hl; induction l with
            | nil => rfl
            | cons e es ih =>
              have ha := hl e List.mem_cons_self; cases e; dsimp only at ha; subst ha
              simp [mapEmit, simMapAgent_lane, ih (fun e' he' => hl e' (List.mem_cons_of_mem _ he'))]
          exact aux t (fun e he => hact e (List.mem_cons_of_mem _ he))
        rw [hheq, hteq] at hgU
        exact (grpOfG_goodEmit keep bp (.lane r t') (.inr pU) (by simpa [grpOfG, effKeep] using hgU)).1
    obtain ⟨m2', hfgU, hp1', hp2', hcell', hext', hrdy', hcnt', hloc1', hloc2', hh', htr', hni1', hmem'⟩ :=
      fireGroup_sim_fwd hsim.cellEq hsim.histSim hsim.traceSim hsim.pendG hsim.pendU hsim.histNoInit CU.w.noInit hge events
    have hownU : ∀ e ∈ mapEmit (simMapAgent bp) h :: t.map (mapEmit (simMapAgent bp)),
        e.actor.within (mapWhoG bp x).agent := by
      intro e he
      rw [(groupOf_ok keep (mapWhoG bp x) pU hgU []).actor e he]; exact within_refl _
    have hstU : step (launch keep w) u (.agent (mapWhoG bp x).agent)
        { m2' with pc := Function.update u.pc (mapWhoG bp x).agent (some (.ready ((stagesOf keep (mapWhoG bp x)).cont pU vs))) } :=
      step.fire huPC hownU (by rw [mapWhoG_agent]; exact hfgU)
    have hCU' := cinv_step CU.u CU.g CU.c hstU
    have hNotStuck : (stagesOf keep (mapWhoG bp x)).cont pU vs ≠ .prod .stuck := by
      have hns := hCU'.2.2 (mapWhoG bp x)
      simpa [Function.update_self] using hns
    have hcontEq : (stagesOf keep (mapWhoG bp x)).cont pU vs = mapGemmPC (k vs) := hkSim vs hNotStuck
    refine ⟨{ m2' with pc := Function.update u.pc (mapWhoG bp x).agent (some (.ready ((stagesOf keep (mapWhoG bp x)).cont pU vs))) },
      by simpa [← mapWhoG_agent] using hstU,
      ⟨⟨scU ++ [.agent (mapWhoG bp x).agent], run_snoc hrunU hstU⟩,
       hcell',
       fun q hqi => (hext' q (isGemmInput_not_written hqi)).trans (hsim.inputPres q hqi),
       fun q hnw => (hext' q hnw).trans (hsim.extPres q hnw),
       fun r' j' => by
         have hu := congrArg BlockState.undef (hloc1' (gemmProd r' j'))
         simpa using hu.symm.trans (hsim.prodUndef r' j'),
       fun r' => sameLocal_trans (sameLocal_symm (hloc1' _)) (sameLocal_trans (hsim.ctaLocal r') (hloc2' _)),
       fun r' t' => sameLocal_trans (sameLocal_symm (hloc1' _)) (sameLocal_trans (hsim.laneLocal r' t') (hloc2' _)),
       ?_, ?_, ?_, ?_, ?_, hp1', hp2', hh', htr', ?_, hni1',
       fun r' => hrdy' r' (hsim.readyCell01 r'), ?_⟩⟩
    · intro r' j'
      have hl := hloc1' (gemmProd r' j')
      by_cases heq : gemmProd r' j' = x.agent
      · have hx_eq : x = .prod r' j' := WhoG.agent_inj heq.symm
        subst hx_eq
        simp only [WhoG.agent, Function.update_self]
        have hpg := hsim.prodGuard r' j'; rw [show s.pc (gemmProd r' j') = _ from atPC] at hpg
        have hgd' := (gemmProdGuard_of_sameLocal hl).mp hpg
        cases hkv : k vs with
        | inr _ => trivial
        | inl gpc' =>
          cases gpc' with
          | counter =>
            exfalso
            have hne : mapGemmPC (.inl .counter) ≠ (stagesOf keep (.prod r' (bp r' j'))).cont pU vs := by
              cases pU with
              | prod sp => cases sp <;> simp [stagesOf, prodPC, localStages, prodCont, mapGemmPC] <;> split_ifs <;> decide
              | _ => simp [grpOf, mapWhoG] at hgU
            exact hne (by simpa [mapWhoG, hkv] using hcontEq.symm)
          | afterFirst | afterLast | reset => exact hgd'
      · simp only [Function.update, heq, ↓reduceIte]
        have hpg := hsim.prodGuard r' j'
        cases hpc : s.pc (gemmProd r' j') with
        | none => trivial
        | some cur =>
          rw [hpc] at hpg; cases cur with
          | ready p' => cases p' with
            | inr _ => trivial
            | inl gpc' => cases gpc' with
              | counter => have hp := congrArg BlockState.pids hl; simpa using (congrFun hp 0).symm.trans hpg
              | afterFirst | afterLast | reset => exact (gemmProdGuard_of_sameLocal hl).mp hpg
          | waiting _ _ _ => exact (gemmProdGuard_of_sameLocal hl).mp hpg
    · intro b hb
      by_cases hbx : b = x.agent
      · exact ⟨x, hbx⟩
      · exact hsim.pcDom b (by simpa [Function.update, hbx] using hb)
    · intro r' j'
      by_cases heq : gemmProd r' j' = x.agent
      · have hx_eq : x = .prod r' j' := WhoG.agent_inj heq.symm
        subst hx_eq
        simp only [WhoG.agent, Who.agent, mapWhoG, Function.update_self, CurSim]
        exact hcontEq
      · have hUneq : prodAgent r' (bp r' j') ≠ (mapWhoG bp x).agent := by
          intro h; rw [mapWhoG_agent, ← simMapAgent_prod] at h
          exact heq (congrArg WhoG.agent (simMapAgent_inj_active bp (x := .prod r' j') (y := x) h))
        simp only [Function.update, heq, hUneq, ↓reduceIte]; exact hsim.pcProd r' j'
    · intro r'
      by_cases heq : ctaAgent r' = x.agent
      · have hx_eq : x = .cta r' := WhoG.agent_inj heq.symm
        subst hx_eq
        simp only [WhoG.agent, Who.agent, mapWhoG, Function.update_self, CurSim]
        exact hcontEq
      · have hUneq : ctaAgent r' ≠ (mapWhoG bp x).agent := by
          intro h; rw [mapWhoG_agent] at h
          exact heq (congrArg WhoG.agent (simMapAgent_inj_active bp (x := .cta r') (y := x) h))
        simp only [Function.update, heq, hUneq, ↓reduceIte]; exact hsim.pcCta r'
    · intro r' t'
      by_cases heq : laneAgent r' t' = x.agent
      · have hx_eq : x = .lane r' t' := WhoG.agent_inj heq.symm
        subst hx_eq
        simp only [WhoG.agent, Who.agent, mapWhoG, Function.update_self, CurSim]
        exact hcontEq
      · have hUneq : laneAgent r' t' ≠ (mapWhoG bp x).agent := by
          intro h; rw [mapWhoG_agent] at h
          exact heq (congrArg WhoG.agent (simMapAgent_inj_active bp (x := .lane r' t') (y := x) h))
        simp only [Function.update, heq, hUneq, ↓reduceIte]; exact hsim.pcLane r' t'
    · intro y hy q k' md hacc hwr
      rcases hmem' y hy with hy | ⟨e, he, rfl⟩
      · exact hsim.histNoWriteInput y hy q k' md hacc hwr
      · have hW := (hge e he).1.2.1 k' q md hacc
        exact ⟨fun h => isGemmInput_not_written h hW.1, hW.2⟩
    · intro r'
      cases x with
      | cta r0 =>
        dsimp only [WhoG.agent, mapWhoG] at hgU ⊢
        refine cntReset_of_other_step hsim.cntReset
          (fun r'' j'' => by
            have hne : gemmProd r'' j'' ≠ ctaAgent r0 := by intro h; cases h
            simp [Function.update, hne])
          (fun r'' => hcnt' r'' (fun e he k' md hm => by
            cases hw : k'.writes
            · rfl
            · exfalso
              have hct := (hge e he).1.2.2.2.2.2.1 r'' k' md hm hw
              have hno := grp_noCounter keep (.cta r0) pU (fun _ _ h => by cases h)
              rw [hgU] at hno
              have he2 : mapEmit (simMapAgent bp) e ∈ mapEmit (simMapAgent bp) h :: t.map (mapEmit (simMapAgent bp)) := by
                simp only [List.mem_cons] at he
                rcases he with rfl | he
                · exact List.mem_cons_self
                · exact List.mem_cons_of_mem _ (List.mem_map_of_mem he)
              have := grpNoCounter_mem hno _ he2
              simp [noCounter, writeAddr, mapEmit, hct, counterAddr] at this)) r'
      | lane r0 t0 =>
        dsimp only [WhoG.agent, mapWhoG] at hgU ⊢
        refine cntReset_of_other_step hsim.cntReset
          (fun r'' j'' => by
            have hne : gemmProd r'' j'' ≠ laneAgent r0 t0 := by intro h; simp [gemmProd, laneAgent] at h
            simp [Function.update, hne])
          (fun r'' => hcnt' r'' (fun e he k' md hm => by
            cases hw : k'.writes
            · rfl
            · exfalso
              have hct := (hge e he).1.2.2.2.2.2.1 r'' k' md hm hw
              have hno := grp_noCounter keep (.lane r0 t0) pU (fun _ _ h => by cases h)
              rw [hgU] at hno
              have he2 : mapEmit (simMapAgent bp) e ∈ mapEmit (simMapAgent bp) h :: t.map (mapEmit (simMapAgent bp)) := by
                simp only [List.mem_cons] at he
                rcases he with rfl | he
                · exact List.mem_cons_self
                · exact List.mem_cons_of_mem _ (List.mem_map_of_mem he)
              have := grpNoCounter_mem hno _ he2
              simp [noCounter, writeAddr, mapEmit, hct, counterAddr] at this)) r'
      | prod r0 j0 =>
        dsimp only [WhoG.agent, Who.agent, mapWhoG] at atPC huPC hgU hstU hfgU hcontEq ⊢
        by_cases hr' : r' = r0
        · subst hr'
          cases pU with
          | prod sp =>
            cases sp with
            | start =>
              cases hkv : k vs with
              | inr cpc =>
                left; exact ⟨j0, Or.inr (Or.inr (Or.inr ⟨cpc, by simp [Function.update_self, hkv]⟩))⟩
              | inl gpc' =>
                cases gpc' with
                | afterLast => left; exact ⟨j0, Or.inr (Or.inl (by simp [Function.update_self, hkv]))⟩
                | reset => left; exact ⟨j0, Or.inr (Or.inr (Or.inl (by simp [Function.update_self, hkv])))⟩
                | counter => left; exact ⟨j0, Or.inl (Or.inl (by simp [Function.update_self, hkv]))⟩
                | afterFirst =>
                  have hne_last : (stagesOf keep (.prod r' (bp r' j0))).cont (.prod .start) vs = .prod (.rmw Bool.false) := by
                    simpa [hkv, mapGemmPC] using hcontEq
                  have hj1_pend : ∃ j1 : Fin 2, j1 ≠ j0 ∧ Pending keep u r' (bp r' j1) := by
                    let j1 : Fin 2 := ⟨1 - j0.val, by omega⟩
                    have hj1ne : j1 ≠ j0 := by fin_cases j0 <;> decide
                    refine ⟨j1, hj1ne, ?_⟩
                    have hvs0 : vs = [some (.of .nat 0)] := by
                      by_cases h0 : vs = [some (.of .nat 0)]
                      · exact h0
                      · by_cases h1 : vs = [some (.of .nat 1)]
                        · subst h1; simp [stagesOf, prodPC, localStages, prodCont, lastVal, MemCell.of] at hne_last
                        · simp [stagesOf, prodPC, localStages, prodCont, lastVal, h0, h1] at hne_last
                    have h1 := grpOfG_goodEmit keep bp (.prod r' j0) (.inl .counter) rfl
                    have h12 : grpOf keep (.prod r' (bp r' j0)) (.prod .start) = _ := h1.2
                    rw [h12] at hgU; obtain ⟨hh, ht⟩ := Prod.mk.inj (Option.some.inj hgU)
                    have ht0 : t = [] := by cases t <;> simp at ht; rfl
                    have hpend_j0 : Pending keep u r' (bp r' j0) := by
                      change PendC keep r' (bp r' j0) (u.pc (prodAgent r' (bp r' j0)))
                      rw [huPC]; simp only [PendC, grpOf, prodGroup_start_eq, Option.some.injEq, Prod.mk.injEq]
                      rw [← hh, ht0]
                      exact ⟨by simp [gProdCounter, gProdCounterMode, SiteEvent.emission, SiteEvent.event, mapEmit, simMapAgent_prod], rfl⟩
                    have hcnt_u := CU.c.1 r' ⟨bp r' j0, hpend_j0⟩
                    rw [simMapAgent_prod] at hfgU
                    rw [ht0, List.map_singleton, ← hh] at hfgU
                    cases hfgU with | cons _ _ _ hfi hrest =>
                    cases hrest
                    cases hfi
                    simp only [List.cons.injEq, Option.some.injEq, and_true] at hvs0
                    rw [hcnt_u] at hvs0
                    have hd0 : done keep u r' = 0 := by
                      have := congrArg (·.readAs .nat) hvs0
                      simp [MemCell.of, MemCell.readAs] at this
                      exact this
                    have hboth : ∀ k' : Fin 2, Pending keep u r' k' := by
                      intro k'; by_contra hnp
                      have hpos : 0 < done keep u r' := by
                        unfold done
                        fin_cases k'
                        · dsimp only at hnp
                          have hnp0 : ¬ Pending keep u r' 0 := hnp
                          by_cases hp1 : Pending keep u r' 1 <;> simp only [hnp0, hp1, ↓reduceIte] <;> omega
                        · dsimp only at hnp
                          have hnp1 : ¬ Pending keep u r' 1 := hnp
                          by_cases hp0 : Pending keep u r' 0 <;> simp only [hp0, hnp1, ↓reduceIte] <;> omega
                      omega
                    exact hboth (bp r' j1)
                  obtain ⟨j1, hj1ne, hp1⟩ := hj1_pend
                  have hne_ag : gemmProd r' j1 ≠ gemmProd r' j0 := fun h => hj1ne (gemmProd_inj h).2
                  left; refine ⟨j1, ?_⟩
                  simp only [Function.update, hne_ag, ↓reduceIte]
                  have hcur := hsim.pcProd r' j1
                  cases hpc1 : s.pc (gemmProd r' j1) with
                  | none => rw [hpc1] at hcur; cases hu1 : u.pc (prodAgent r' (bp r' j1)) with
                    | none => simp [Pending, PendC, hu1] at hp1
                    | some _ => rw [hu1] at hcur; cases hcur
                  | some cur1 =>
                    cases cur1 with
                    | ready p1 =>
                      have hu1 := curSim_ready_fwd hcur hpc1
                      simp only [Pending, PendC, hu1] at hp1
                      cases p1 with
                      | inl gpc1 => cases gpc1 with
                        | counter => exact Or.inl (Or.inl rfl)
                        | afterFirst | afterLast | reset => simp [mapGemmPC] at hp1
                      | inr cpc1 => exact Or.inr (Or.inr (Or.inr ⟨cpc1, rfl⟩))
                    | waiting h1 t1 k1 => exact Or.inl (Or.inr ⟨h1, t1, k1, rfl⟩)
            | rmw last =>
              cases last
              · have G := prod_groups keep r' (bp r' j0); simp [grpOf, G.2.2.1] at hgU
              · cases h : k vs with
                | inr cpc =>
                  left; exact ⟨j0, Or.inr (Or.inr (Or.inr ⟨cpc, by simp [Function.update_self, h]⟩))⟩
                | inl gpc =>
                  have : mapGemmPC (.inl gpc) = .prod .ready := by rw [← h]; exact hcontEq.symm
                  cases gpc <;> simp [mapGemmPC] at this
                  left; exact ⟨j0, Or.inr (Or.inr (Or.inl (by simp [Function.update_self, h])))⟩
            | ready => have G := prod_groups keep r' (bp r' j0); simp [grpOf, G.2.2.2.1] at hgU
            | stuck => have G := prod_groups keep r' (bp r' j0); simp [grpOf, G.2.2.2.2] at hgU
          | _ => simp [grpOf] at hgU
        · rcases hsim.cntReset r' with ⟨j', hj'⟩ | hc0
          · left
            have hne : gemmProd r' j' ≠ gemmProd r0 j0 := fun h => hr' (gemmProd_inj h).1
            exact ⟨j', by simp only [Function.update, hne, ↓reduceIte]; exact hj'⟩
          · right
            rw [hcnt' r' (fun e he k' md hm => by
              cases hw : k'.writes
              · rfl
              · exfalso
                have hev := (hge e he).1.2.2.2.2.2.1 r' k' md hm hw
                cases pU with
                | prod sp => cases sp with
                  | start =>
                    have h1 := grpOfG_goodEmit keep bp (.prod r0 j0) (.inl .counter) rfl
                    have h12 : grpOf keep (.prod r0 (bp r0 j0)) (.prod .start) = _ := h1.2
                    rw [h12] at hgU; obtain ⟨hh, ht⟩ := Prod.mk.inj (Option.some.inj hgU)
                    have ht0 : t = [] := by cases t <;> simp at ht; rfl
                    rw [ht0, List.mem_singleton] at he; subst he
                    have : e.event = (gProdCounter r0).head.event := congrArg Emission.event hh.symm
                    rw [this] at hev; simp [gProdCounter, gProdCounterMode, SiteEvent.event, counterAddr] at hev; exact hr' (Fin.ext hev.symm)
                  | rmw last =>
                    cases last
                    · have G := prod_groups keep r0 (bp r0 j0); simp [grpOf, G.2.2.1] at hgU
                    · have h1 := grpOfG_goodEmit keep bp (.prod r0 j0) (.inl .afterLast)
                        (h := (gProdReady keep r0).head.emission (gemmProd r0 j0)) (t := []) (by simp [grpOfG, prodGrpMode, effKeep])
                      have h12 : grpOf keep (.prod r0 (bp r0 j0)) (.prod (.rmw Bool.true)) = _ := h1.2
                      rw [h12] at hgU; obtain ⟨hh, ht⟩ := Prod.mk.inj (Option.some.inj hgU)
                      have ht0 : t = [] := by cases t <;> simp at ht; rfl
                      rw [ht0, List.mem_singleton] at he; subst he
                      have : e.event = (gProdReady keep r0).head.event := congrArg Emission.event hh.symm
                      rw [this] at hev; cases keep <;> simp [gProdReady, SiteEvent.event] at hev
                  | ready => have G := prod_groups keep r0 (bp r0 j0); simp [grpOf, G.2.2.2.1] at hgU
                  | stuck => have G := prod_groups keep r0 (bp r0 j0); simp [grpOf, G.2.2.2.2] at hgU
                | _ => simp [grpOf] at hgU)]
            exact hc0
  | @deliver pre _ _ _ _ outstanding _ _ _ _ _ _ => rw [hsim.pendG] at outstanding; cases pre <;> cases outstanding

/-- Forward lockstep simulation over arbitrary runs. -/
private theorem sim_run_fwd {keep cfg bp rs exp w init sched f}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hrun : Run (compiledGemmLaunch keep cfg w) ((compiledGemmLaunch keep cfg w).initial init) sched f) :
    ∃ u, SimRel keep cfg bp rs exp w init f u := by
  have aux : ∀ s sched f, Run (compiledGemmLaunch keep cfg w) s sched f →
      (∃ u, SimRel keep cfg bp rs exp w init s u) →
      ∃ u', SimRel keep cfg bp rs exp w init f u' := by
    intro s sched f r
    induction r with
    | nil => exact id
    | cons st _ ih =>
      intro ⟨u, hu⟩
      obtain ⟨u1, _, hu1⟩ := sim_step_fwd hv hu st
      exact ih ⟨u1, hu1⟩
  exact aux _ _ _ hrun ⟨_, simRel_init keep cfg bp rs exp w hv⟩

/-- Producer CTAs in `compiledGemmLaunchMode` never hold a consumer (`Sum.inr`) PC. -/
private theorem gemmProd_pc_not_inr {keep relOnly : Bool} {cfg : D4GemmConfig} {w : CellWrites}
    {init : DistState} {sched : Schedule} {s : Config CompiledGemmPC}
    (hrun : Run (compiledGemmLaunchMode keep relOnly cfg w)
      ((compiledGemmLaunchMode keep relOnly cfg w).initial init) sched s) :
    ∀ (r j : Fin 2) (cpc : A2AConsumerSound.PC),
      s.pc (gemmProd r j) ≠ some (.ready (.inr cpc)) ∧
      ∀ h t k, s.pc (gemmProd r j) = some (.waiting h t k) → ∀ vs, k vs ≠ .inr cpc := by
  have aux : ∀ s sched f, Run (compiledGemmLaunchMode keep relOnly cfg w) s sched f →
      (∀ r j cpc, s.pc (gemmProd r j) ≠ some (.ready (.inr cpc)) ∧
        ∀ h t k, s.pc (gemmProd r j) = some (.waiting h t k) → ∀ vs, k vs ≠ .inr cpc) →
      ∀ r j cpc, f.pc (gemmProd r j) ≠ some (.ready (.inr cpc)) ∧
        ∀ h t k, f.pc (gemmProd r j) = some (.waiting h t k) → ∀ vs, k vs ≠ .inr cpc := by
    intro s sched f r
    induction r with
    | nil => exact id
    | cons st _ ih =>
      intro hs
      apply ih
      intro r j cpc
      cases st with
      | @segment a p _ _ atPC _ _ _ _ =>
        by_cases hEq : gemmProd r j = a
        · subst hEq
          simp only [Function.update_self]
          cases p with
          | inr cpc' => exact ((hs r j cpc').1 atPC).elim
          | inl gpc =>
            simp only [compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
            cases hnx : (gemmProdProgramMode keep relOnly cfg r j).next gpc _ with
            | finish => simp [Next.cursor]
            | emitGroup h' t' k' =>
              refine ⟨by simp [Next.cursor], ?_⟩
              intro h t k heq vs
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at heq
              rcases heq with ⟨_, _, rfl⟩
              simp
        · simp only [Function.update, hEq, ↓reduceIte]; exact hs r j cpc
      | @fire a h t k _ vs atPC _ _ =>
        by_cases hEq : gemmProd r j = a
        · subst hEq
          simp only [Function.update_self]
          exact ⟨fun heq => (hs r j cpc).2 h t k atPC vs (Cursor.ready.inj (Option.some.inj heq)),
                 fun _ _ _ heq => by cases heq⟩
        · simp only [Function.update, hEq, ↓reduceIte]; exact hs r j cpc
      | deliver => exact hs r j cpc
  apply aux _ _ _ hrun
  intro r j cpc
  simp [Launch.initial, compiledGemmLaunchMode, whoG?_prod, startOfG]

/-- Backward step existence: any step taken by `mapWhoG bp x` in `A2AConsumerSound.launch` from a
simulated state `u` can be taken by `x` in `compiledGemmLaunch` from `s`. -/
private theorem sim_step_exists_of_run {keep cfg bp rs exp w init sched s u}
    {x : WhoG} {u' : Config A2AConsumerSound.PC}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hrun : Run (compiledGemmLaunch keep cfg w) ((compiledGemmLaunch keep cfg w).initial init) sched s)
    (hsim : SimRel keep cfg bp rs exp w init s u)
    (hstU : step (launch keep w) u (.agent (mapWhoG bp x).agent) u') :
    ∃ s', step (compiledGemmLaunch keep cfg w) s (.agent x.agent) s' := by
  have huG := uinvG_run hrun
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨hstartU, hzU, hrU, hwzU⟩ := simInitA2A_start keep cfg bp rs exp hv
  obtain ⟨CU, _⟩ := ctx_run hstartU hzU hrU hwzU hrunU
  cases hstU with
  | @segment aU pU segU memU atPCU hcodeU ownerU accU successU =>
    subst hcodeU
    obtain ⟨pG, atPCG, rfl⟩ := curSim_ready_back (simRel_pc_whoG hsim x) atPCU
    have hIU : Inv keep (mapWhoG bp x) (mapGemmPC pG) (u.mem.view (mapWhoG bp x).agent) := by
      have := CU.g (mapWhoG bp x); rw [atPCU] at this
      rcases this with h | h
      · exact h
      · rw [h] at atPCU; exact (CU.c.2.2 (mapWhoG bp x) atPCU).elim
    cases x with
    | prod r j =>
      dsimp only [WhoG.agent, mapWhoG] at atPCG atPCU hIU successU ⊢
      cases pG with
      | inr cpc => exact ((gemmProd_pc_not_inr hrun r j cpc).1 atPCG).elim
      | inl gpc =>
        cases gpc with
        | counter =>
          have hpid := hsim.prodGuard r j; rw [atPCG] at hpid
          obtain ⟨σ', hrunG, hRG, hWG, _, _, _, _, _, _, _⟩ :=
            compiledProd_cut0_exec keep Bool.false cfg bp rs exp r j init s.mem hv hpid hsim.inputPres (hsim.prodUndef r j)
          refine ⟨_, step.segment (mem := σ') atPCG rfl (by simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgram, gemmProdProgramMode]) ?_ ?_⟩
          · intro q hq
            refine ⟨?_, not_inFlight_of_noInit hsim.histNoInit q⟩
            simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, Set.mem_union] at hq
            rcases hq with hq | hq
            · have hsp := (hRG hq).2; rcases q with ⟨sp, rg, off⟩; simp only at hsp; subst hsp
              exact gemmProd_accessible_ownRank keep Bool.false cfg w r j rg off
            · rw [hWG] at hq; rcases hq with rfl | rfl <;>
                exact gemmProd_accessible_ownRank keep Bool.false cfg w r j "input" _
          · simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrunG
        | afterFirst =>
          have hgd := hsim.prodGuard r j; rw [atPCG] at hgd
          obtain ⟨σ', hrunG, hRG, hWG, _, _, _⟩ := compiledProd_cut1_first_exec keep Bool.false cfg r j s.mem hgd
          refine ⟨_, step.segment (mem := σ') atPCG rfl (by simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgram, gemmProdProgramMode]) ?_ ?_⟩
          · intro q hq; simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hRG, hWG] at hq
          · simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrunG
        | afterLast =>
          have hgd := hsim.prodGuard r j; rw [atPCG] at hgd
          obtain ⟨σ', hrunG, hRG, hWG, _, _, _, _⟩ := compiledProd_cut1_last_exec keep Bool.false cfg r j s.mem hgd
          refine ⟨_, step.segment (mem := σ') atPCG rfl (by simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgram, gemmProdProgramMode]) ?_ ?_⟩
          · intro q hq; simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hRG, hWG] at hq
          · simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrunG
        | reset =>
          have hgd := hsim.prodGuard r j; rw [atPCG] at hgd
          obtain ⟨σ', hrunG, hRG, hWG, _, _, _, _⟩ := compiledProd_cut2_reset_exec keep Bool.false cfg r j s.mem hgd
          refine ⟨_, step.segment (mem := σ') atPCG rfl (by simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgram, gemmProdProgramMode]) ?_ ?_⟩
          · intro q hq
            refine ⟨?_, not_inFlight_of_noInit hsim.histNoInit q⟩
            simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hRG, hWG] at hq
            subst hq; exact gemmProd_accessible_ownRank keep Bool.false cfg w r j "counter" 0
          · simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrunG
    | cta r =>
      dsimp only [WhoG.agent, mapWhoG] at atPCG atPCU hIU successU ⊢
      cases pG with
      | inl gpc => exfalso; cases gpc <;> simp [mapGemmPC, A2AConsumerGuards.Inv] at hIU
      | inr cpc =>
        have hfs := (stagesOf_good keep (.cta r)).footprints cpc
        have hlocC := sameLocal_symm (hsim.ctaLocal r)
        have hagR : DistState.AgreesOn (((stagesOf keep (.cta r)).program.segment cpc).reads u.mem) u.mem s.mem :=
          fun q hq => (hsim.cellEq q (consumer_reads_ne_gemm (Or.inl ⟨r, rfl⟩) hIU hq)).symm
        obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine u.mem s.mem hagR hlocC
        obtain ⟨sMem', hrunS', _, _⟩ := hdet memU (by simpa [Who.agent, launch_program_cta, mapGemmPC] using successU)
        refine ⟨_, step.segment (mem := sMem') atPCG rfl (by simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta, liftGemmCons, effKeep]; rfl) ?_ ?_⟩
        · intro q hq
          refine ⟨?_, not_inFlight_of_noInit hsim.histNoInit q⟩
          simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta, liftGemmCons, effKeep,
            Bool.not_false, Bool.and_true, hrEq, hwEq] at hq
          exact (accU q (by simpa [mapWhoG, Who.agent, launch_program_cta, mapGemmPC] using hq)).1
        · simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_cta, liftGemmCons, effKeep] using hrunS'
    | lane r t =>
      dsimp only [WhoG.agent, mapWhoG] at atPCG atPCU hIU successU ⊢
      cases pG with
      | inl gpc => exfalso; cases gpc <;> simp [mapGemmPC, A2AConsumerGuards.Inv] at hIU
      | inr cpc =>
        have hfs := (stagesOf_good keep (.lane r t)).footprints cpc
        have hlocL := sameLocal_symm (hsim.laneLocal r t)
        have hagR : DistState.AgreesOn (((stagesOf keep (.lane r t)).program.segment cpc).reads u.mem) u.mem s.mem :=
          fun q hq => (hsim.cellEq q (consumer_reads_ne_gemm (Or.inr ⟨r, t, rfl⟩) hIU hq)).symm
        obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine u.mem s.mem hagR hlocL
        obtain ⟨sMem', hrunS', _, _⟩ := hdet memU (by simpa [Who.agent, launch_program_lane, mapGemmPC] using successU)
        refine ⟨_, step.segment (mem := sMem') atPCG rfl (by simp [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep]; rfl) ?_ ?_⟩
        · intro q hq
          refine ⟨?_, not_inFlight_of_noInit hsim.histNoInit q⟩
          simp only [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep,
            Bool.not_false, Bool.and_true, hrEq, hwEq] at hq
          exact (accU q (by simpa [mapWhoG, Who.agent, launch_program_lane, mapGemmPC] using hq)).1
        · simpa [compiledGemmLaunch, compiledGemmLaunchMode, whoG?_lane, liftGemmCons, effKeep] using hrunS'
  | @fire aU hU tU kU finalU vsU atPCU ownedU eventsU =>
    obtain ⟨hG, tG, kG, atPCG, rfl, rfl, _⟩ := curSim_waiting_back (simRel_pc_whoG hsim x) atPCU
    have hxG := huG.2.2.2.2 x; rw [atPCG] at hxG
    obtain ⟨pG, hgG, rfl, _⟩ := hxG
    have hge := (grpOfG_goodEmit keep bp x pG hgG).1
    have hokG := groupOfG_ok keep Bool.false x pG hgG vsU
    have hownG : ∀ e ∈ hG :: tG, e.actor.within x.agent := fun e he => by
      rw [hokG.actor e he]; exact within_refl _
    obtain ⟨m1', hfg1⟩ := fireGroup_sim_back hsim.cellEq hsim.histSim hsim.traceSim hsim.pendG hsim.pendU
      hsim.histNoInit CU.w.noInit hge (by rw [← mapWhoG_agent]; exact eventsU)
    exact ⟨_, step.fire atPCG hownG hfg1⟩

/-! #### HB & DRF Transfer (`hb_back`, `not_dataRace_of_sim`) -/

private theorem scope_covers_of_simMapAgent {bp : Fin 2 → Fin 2 ≃ Fin 2} {sc : Scope}
    {x y : WhoG} (h : sc.covers (simMapAgent bp x.agent) (simMapAgent bp y.agent)) :
    sc.covers x.agent y.agent := by
  cases sc with
  | sys => trivial
  | gpu => simpa [Scope.covers, simMapAgent_rankOf] using h
  | cta =>
    rcases h with ⟨hnn, hcta⟩
    cases x <;> cases y <;>
      (simp only [WhoG.agent, simMapAgent_prod, simMapAgent_cta, simMapAgent_lane] at hcta;
       simp only [Agent.cta?, prodAgent, ctaAgent, laneAgent, Option.some.injEq, Cta.mk.injEq,
         List.cons.injEq, and_true] at hcta)
    · rename_i r1 j1 r2 j2
      obtain ⟨hr, hbp⟩ := hcta
      have hr' : r1 = r2 := Fin.ext hr
      subst hr'
      have hj : j1 = j2 := (bp r1).injective (Fin.ext (by omega))
      subst hj
      exact ⟨by simp [WhoG.agent, gemmProd, Agent.cta?], rfl⟩
    · omega
    · omega
    · omega
    · exact ⟨by simp [WhoG.agent, ctaAgent, Agent.cta?], by simp [WhoG.agent, ctaAgent, Agent.cta?, hcta]⟩
    · exact ⟨by simp [WhoG.agent, ctaAgent, Agent.cta?], by simp [WhoG.agent, ctaAgent, laneAgent, Agent.cta?, hcta]⟩
    · omega
    · exact ⟨by simp [WhoG.agent, laneAgent, Agent.cta?], by simp [WhoG.agent, ctaAgent, laneAgent, Agent.cta?, hcta]⟩
    · exact ⟨by simp [WhoG.agent, laneAgent, Agent.cta?], by simp [WhoG.agent, laneAgent, Agent.cta?, hcta]⟩

private theorem mode_atomicFor_of_simMapAgent {bp : Fin 2 → Fin 2 ≃ Fin 2} {x y : WhoG} {m1 m2 : Mode}
    (h : Mode.AtomicFor (simMapAgent bp x.agent) (simMapAgent bp y.agent) m1 m2) :
    Mode.AtomicFor x.agent y.agent m1 m2 := by
  cases m1 <;> cases m2 <;> simp only [Mode.AtomicFor] at h ⊢
  · exact ⟨scope_covers_of_simMapAgent h.1, scope_covers_of_simMapAgent h.2⟩

private theorem mode_pairs_of_simMapAgent {bp : Fin 2 → Fin 2 ≃ Fin 2} {p : Addr} {x y : WhoG} {m1 m2 : Mode}
    (h : Mode.Pairs .global p (simMapAgent bp x.agent) (simMapAgent bp y.agent) m1 m2) :
    Mode.Pairs .global p x.agent y.agent m1 m2 := by
  cases m1 <;> cases m2 <;> simp only [Mode.Pairs] at h ⊢
  · exact ⟨h.1, h.2.1, scope_covers_of_simMapAgent h.2.2.1, scope_covers_of_simMapAgent h.2.2.2⟩
  · exact ⟨h.1, h.2.1, Or.inl trivial⟩

/-- Every occurrence in a reachable `compiledGemmLaunch` history has an active `WhoG` owner. -/
private theorem hist_owner_whoG {keep relOnly cfg w init sched f}
    (hrun : Run (compiledGemmLaunchMode keep relOnly cfg w)
      ((compiledGemmLaunchMode keep relOnly cfg w).initial init) sched f) :
    ∀ x ∈ f.history, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent := by
  have aux : ∀ s sched f, Run (compiledGemmLaunchMode keep relOnly cfg w) s sched f →
      UInvG keep relOnly cfg w s →
      (∀ x ∈ s.history, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent) →
      (∀ x ∈ f.history, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent) := by
    intro s sched f r
    induction r with
    | nil => exact fun _ h => h
    | @cons s0 u0 _ _ _ st _ ih =>
      intro hu hs
      apply ih (uinvG_step hu st)
      cases st with
      | @segment a p seg mem atPC hcode _ _ _ =>
        obtain ⟨who, rfl⟩ := hu.2.1 a (by rw [atPC]; rfl)
        intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hs x hx
        · exact ⟨who, rfl, rfl⟩
      | @fire a h t k final vs atPC owned events =>
        obtain ⟨who, rfl⟩ := hu.2.1 a (by rw [atPC]; rfl)
        have hx := hu.2.2.2.2 who; rw [atPC] at hx
        obtain ⟨p, hg, rfl, _⟩ := hx
        have hok := groupOfG_ok keep relOnly who p hg vs
        have hhist : final.history = s0.history ++ (h :: t).map (Occurrence.issued who.agent) := by
          have aux2 : ∀ {m1 m2 : Machine} {xs : List Emission} {vs' : List (Option MemCell)},
              FireGroup (compiledGemmLaunchMode keep relOnly cfg w) who.agent m1 xs m2 vs' →
              m2.history = m1.history ++ xs.map (Occurrence.issued who.agent) := by
            intro m1 m2 xs vs' fg; induction fg with
            | nil _ => simp
            | cons _ _ _ _ _ ih2 => rw [ih2]; simp [List.append_assoc]
          exact aux2 events
        intro x hx; rw [hhist] at hx
        simp only [List.mem_append, List.mem_map] at hx
        rcases hx with hx | ⟨e, he, rfl⟩
        · exact hs x hx
        · exact ⟨who, hok.actor e he, rfl⟩
      | deliver outstanding _ _ _ _ _ _ => simp [hu.2.2.1] at outstanding
  exact aux _ _ _ hrun (uinvG_init keep relOnly cfg w init) (fun _ h => by cases h)

/-- Program-order `HB` edge in `compiledGemmLaunch` lifted from a simulated `A2AConsumerSound.launch`
program-order pair (ZERO `CountingEdge`s). -/
private theorem po_hb_G {keep cfg bp w} {hG hU : History} {p : Addr} {aU : Agent} {i j : Nat}
    (hh : HistSim bp hG hU)
    (hown : ∀ x ∈ hG, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent)
    (h1 : At hU i (fun o => o.program? = some aU))
    (h2 : At hU j (fun o => o.program? = some aU))
    (hlt : i < j) :
    HB (compiledGemmLaunch keep cfg w) hG p i j := by
  obtain ⟨y1, hy1, hp1⟩ := h1
  obtain ⟨y2, hy2, hp2⟩ := h2
  have hjG : j < hG.length := hh.1 ▸ (List.getElem?_eq_some_iff.mp hy2).1
  have hiG : i < hG.length := by omega
  have hx1 : hG[i]? = some hG[i] := List.getElem?_eq_getElem hiG
  have hx2 : hG[j]? = some hG[j] := List.getElem?_eq_getElem hjG
  have hs1 := hh.2 i hiG hG[i] y1 hx1 hy1
  have hs2 := hh.2 j hjG hG[j] y2 hx2 hy2
  obtain ⟨w1, _, hw1p⟩ := hown hG[i] (List.mem_of_getElem? hx1)
  obtain ⟨w2, _, hw2p⟩ := hown hG[j] (List.mem_of_getElem? hx2)
  have hmapP : ∀ {x y : Occurrence}, OccSim bp x y → y.program? = x.program?.map (simMapAgent bp) := by
    intro x y hs; cases x <;> cases y <;> (simp only [OccSim] at hs; try exact False.elim hs)
    · rcases hs with ⟨rfl, _, _⟩; rfl
    · rcases hs with ⟨rfl, rfl⟩; rfl
  rw [hmapP hs1, hw1p] at hp1; rw [hmapP hs2, hw2p] at hp2
  simp only [Option.map_some, Option.some.injEq] at hp1 hp2
  have heq := simMapAgent_inj_active bp (hp1.trans hp2.symm)
  subst heq
  exact .single ⟨hG[i], hG[j], hx1, hx2, hlt, .inl ⟨w1.agent, hw1p, hw2p⟩⟩

/-- Sync-edge + `ReadsFrom` on `counterAddr r` in `compiledGemmLaunch` lifted from `HInv` on the
simulated `A2AConsumerSound.launch` history (ZERO `CountingEdge`s). -/
private theorem rf_counter_G {keep cfg bp w} {hG : History} {u : Config A2AConsumerSound.PC}
    (hh : HistSim bp hG u.history)
    (hown : ∀ x ∈ hG, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent)
    (hU : HInv keep u) {p : Addr} {r j j' : Fin 2} {q' q : Nat}
    (a : At u.history q' (IsRmw r j')) (b : At u.history q (IsRmw r j)) (hlt : q' < q)
    (nores : ∀ k, q' < k → k < q → ∀ j'', ¬ At u.history k (IsReset r j'')) :
    HB (compiledGemmLaunch keep cfg w) hG p q' q := by
  obtain ⟨y1, hy1, v1, rfl⟩ := a
  obtain ⟨y2, hy2, v2, rfl⟩ := b
  have hqG : q < hG.length := hh.1 ▸ (List.getElem?_eq_some_iff.mp hy2).1
  have hq'G : q' < hG.length := by omega
  have hx1 : hG[q']? = some hG[q'] := List.getElem?_eq_getElem hq'G
  have hx2 : hG[q]? = some hG[q] := List.getElem?_eq_getElem hqG
  generalize hx1e : hG[q'] = x1 at hx1
  generalize hx2e : hG[q] = x2 at hx2
  have hs1 := hh.2 q' hq'G x1 _ hx1 hy1
  have hs2 := hh.2 q hqG x2 _ hx2 hy2
  cases x1 with
  | segment _ _ _ => simp [OccSim] at hs1
  | delivered _ _ _ => simp [OccSim] at hs1
  | issued ag1 em1 =>
    cases x2 with
    | segment _ _ _ => simp [OccSim] at hs2
    | delivered _ _ _ => simp [OccSim] at hs2
    | issued ag2 em2 =>
      rcases hs1 with ⟨hag1, hem1⟩; rcases hs2 with ⟨hag2, hem2⟩
      have hev1 : em1.event = rmwEvent r := (congrArg Emission.event hem1).symm
      have hev2 : em2.event = rmwEvent r := (congrArg Emission.event hem2).symm
      have hact1 : em1.actor = ag1 := by
        obtain ⟨w1, hwo, hwp⟩ := hown _ (List.mem_of_getElem? hx1)
        simp [Occurrence.owner] at hwo; simp [Occurrence.program?] at hwp; rw [hwp, hwo]
      have hact2 : em2.actor = ag2 := by
        obtain ⟨w2, hwo, hwp⟩ := hown _ (List.mem_of_getElem? hx2)
        simp [Occurrence.owner] at hwo; simp [Occurrence.program?] at hwp; rw [hwp, hwo]
      obtain ⟨w1, hwo1, _⟩ := hown _ (List.mem_of_getElem? hx1)
      obtain ⟨w2, hwo2, _⟩ := hown _ (List.mem_of_getElem? hx2)
      simp [Occurrence.owner] at hwo1 hwo2
      have hsync : SyncEdge (compiledGemmLaunch keep cfg w).reach p (em1.actor, em1.event) (em2.actor, em2.event) := by
        refine ⟨.word (counterAddr r), .atomic .gpu .acqRel, .atomic .gpu .acqRel,
          by rw [hev1]; rfl, by rw [hev2]; rfl, ?_⟩
        rw [hwo1, hwo2]
        exact mode_pairs_of_simMapAgent (by
          rw [← hwo1, ← hwo2, hact1, hact2, hag1.symm, hag2.symm]
          exact ⟨rfl, rfl, rfl, rfl⟩)
      refine SyncEdge.hb_of_readsFrom (rel := (em1.actor, em1.event)) (acq := (em2.actor, em2.event))
        (c := .word (counterAddr r)) (m := .atomic .gpu .acqRel) hsync
        (by rw [hx1]; rfl) (by rw [hx2]; rfl) (by rw [hev1]; rfl) ⟨hlt, fun k xk h1k h2k hxk => ?_, id⟩
      have hkG : k < hG.length := by omega
      have hkU : k < u.history.length := hh.1 ▸ hkG
      have hyk : u.history[k]? = some u.history[k] := List.getElem?_eq_getElem hkU
      rw [occSim_extendsRelease (hh.2 k hkG xk u.history[k] hxk hyk)]
      intro kd md hacc hwr
      rcases hU.occ u.history[k] (mem_hist hyk) with ⟨X, pX, R, W, hEq, hR, hW⟩ | ⟨X, pX, hd, t, e, hEq, hg, he⟩
      · rw [hEq] at hacc
        obtain ⟨-, hl | hs⟩ := A2AConsumerRace.seg_access hacc
        · rw [hl.1] at hwr; cases hwr
        · obtain ⟨r', j'', rfl, rfl, hq⟩ : ∃ r' j'', X = .prod r' j'' ∧ pX = .prod .ready ∧ counterAddr r = counterAddr r' := by
            rcases foot_roleW (hW _ hs.2) with ⟨r', -, hq, -⟩ | ⟨r', j'', -, -, -, hq, -⟩ | ⟨r', j'', e1, e2, hq⟩
            · simp [counterAddr] at hq
            · simp [counterAddr] at hq
            · exact ⟨r', j'', e1, e2, hq⟩
          have e := counterAddr_inj hq; subst e
          exact (nores k h1k h2k j'' ⟨_, hyk, R, W, hEq, hs.2⟩).elim
      · rw [hEq] at hacc
        change (kd, counterAddr r, md) ∈ e.event.accesses at hacc
        rcases issued_sync (.inr ⟨X, pX, hd, t, e, rfl, hg, he⟩) hacc (.inl rfl) with
          ⟨r', j'', -, -, rfl, rfl⟩ | ⟨r', j'', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · exact ⟨rfl, _, _, rfl⟩
        · exact (counterAddr_ne_readyAddr _ _ hq).elim
        · exact (counterAddr_ne_readyAddr _ _ hq).elim

/-- Sync-edge + `ReadsFrom` on `readyAddr r` in `compiledGemmLaunch` lifted from `HInv` on the
simulated `A2AConsumerSound.launch` history (ZERO `CountingEdge`s). -/
private theorem rf_ready_G {keep cfg bp w} {hG : History} {u : Config A2AConsumerSound.PC}
    (hh : HistSim bp hG u.history)
    (hown : ∀ x ∈ hG, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent)
    (hU : HInv keep u) {p : Addr} {r j : Fin 2} {z wt : Nat}
    (a : At u.history z (IsRdy keep r j)) (b : At u.history wt (IsWait r)) (hlt : z < wt) :
    HB (compiledGemmLaunch keep cfg w) hG p z wt := by
  have az := a
  obtain ⟨y1, hy1, v1, rfl⟩ := a
  obtain ⟨y2, hy2, rfl⟩ := b
  have hwtG : wt < hG.length := hh.1 ▸ (List.getElem?_eq_some_iff.mp hy2).1
  have hzG : z < hG.length := by omega
  have hx1 : hG[z]? = some hG[z] := List.getElem?_eq_getElem hzG
  have hx2 : hG[wt]? = some hG[wt] := List.getElem?_eq_getElem hwtG
  generalize hx1e : hG[z] = x1 at hx1
  generalize hx2e : hG[wt] = x2 at hx2
  have hs1 := hh.2 z hzG x1 _ hx1 hy1
  have hs2 := hh.2 wt hwtG x2 _ hx2 hy2
  cases x1 with
  | segment _ _ _ => simp [OccSim] at hs1
  | delivered _ _ _ => simp [OccSim] at hs1
  | issued ag1 em1 =>
    cases x2 with
    | segment _ _ _ => simp [OccSim] at hs2
    | delivered _ _ _ => simp [OccSim] at hs2
    | issued ag2 em2 =>
      rcases hs1 with ⟨hag1, hem1⟩; rcases hs2 with ⟨hag2, hem2⟩
      have hev1 : em1.event = readyEvent keep r := (congrArg Emission.event hem1).symm
      have hev2 : em2.event = readyWait r := (congrArg Emission.event hem2).symm
      have hact1 : em1.actor = ag1 := by
        obtain ⟨w1, hwo, hwp⟩ := hown _ (List.mem_of_getElem? hx1)
        simp [Occurrence.owner] at hwo; simp [Occurrence.program?] at hwp; rw [hwp, hwo]
      have hact2 : em2.actor = ag2 := by
        obtain ⟨w2, hwo, hwp⟩ := hown _ (List.mem_of_getElem? hx2)
        simp [Occurrence.owner] at hwo; simp [Occurrence.program?] at hwp; rw [hwp, hwo]
      obtain ⟨w1, hwo1, _⟩ := hown _ (List.mem_of_getElem? hx1)
      obtain ⟨w2, hwo2, _⟩ := hown _ (List.mem_of_getElem? hx2)
      simp [Occurrence.owner] at hwo1 hwo2
      have hsync : SyncEdge (compiledGemmLaunch keep cfg w).reach p (em1.actor, em1.event) (em2.actor, em2.event) := by
        refine ⟨.word (readyAddr r), .atomic (if keep then .sys else .gpu) .release, .atomic .gpu .acquire,
          by rw [hev1]; rfl, by rw [hev2]; rfl, ?_⟩
        rw [hwo1, hwo2]
        exact mode_pairs_of_simMapAgent (by
          rw [← hwo1, ← hwo2, hact1, hact2, hag1.symm, hag2.symm]
          cases keep <;> first | exact ⟨rfl, rfl, rfl, rfl⟩ | exact ⟨rfl, rfl, True.intro, rfl⟩)
      refine SyncEdge.hb_of_readsFrom (rel := (em1.actor, em1.event)) (acq := (em2.actor, em2.event))
        (c := .word (readyAddr r)) (m := .atomic (if keep then .sys else .gpu) .release) hsync
        (by rw [hx1]; rfl) (by rw [hx2]; rfl) (by rw [hev1]; rfl) ⟨hlt, fun k xk h1k h2k hxk => ?_, id⟩
      have hkG : k < hG.length := by omega
      have hkU : k < u.history.length := hh.1 ▸ hkG
      have hyk : u.history[k]? = some u.history[k] := List.getElem?_eq_getElem hkU
      rw [occSim_extendsRelease (hh.2 k hkG xk u.history[k] hxk hyk)]
      intro kd md hacc hwr
      rcases hU.occ u.history[k] (mem_hist hyk) with ⟨X, pX, R, W, hEq, hR, hW⟩ | ⟨X, pX, hd, t, e, hEq, hg, he⟩
      · rw [hEq] at hacc
        obtain ⟨-, hl | hs⟩ := A2AConsumerRace.seg_access hacc
        · rw [hl.1] at hwr; cases hwr
        · have := hW _ hs.2; rw [footW_ready] at this; cases this
      · rw [hEq] at hacc
        change (kd, readyAddr r, md) ∈ e.event.accesses at hacc
        rcases issued_sync (.inr ⟨X, pX, hd, t, e, rfl, hg, he⟩) hacc (.inr rfl) with
          ⟨r', j'', -, hq, -⟩ | ⟨r', j'', hd', hq, -⟩ | ⟨r', -, -, rfl⟩
        · exact (counterAddr_ne_readyAddr _ _ hq.symm).elim
        · have e := readyAddr_inj hq.symm; subst e
          have := rdy_one hU az ⟨_, hyk, hEq ▸ hd'⟩; omega
        · cases hwr

private theorem input_hb_G {keep cfg bp w} {hG : History} {u : Config A2AConsumerSound.PC}
    (hh : HistSim bp hG u.history)
    (hown : ∀ x ∈ hG, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent)
    (hU : HInv keep u) {p : Addr} {r j : Fin 2} {iw ib : Nat}
    (hw : At u.history iw (IsInW r j)) (hb : At u.history ib (IsCtaB r)) :
    iw < ib ∧ HB (compiledGemmLaunch keep cfg w) hG p iw ib := by
  obtain ⟨wt, hwb, aw⟩ := hU.ctab_wait r ib hb
  obtain ⟨j1, z, hz, az⟩ := hU.wait_rdy r wt aw
  obtain ⟨q1, hq1, a1, ho⟩ := hU.last r j1 z (.inl az)
  have tail : HB (compiledGemmLaunch keep cfg w) hG p q1 ib :=
    ((po_hb_G hh hown (At.prog a1 rmw_prog) (At.prog az rdy_prog) hq1).trans
      (rf_ready_G hh hown hU az aw hz)).trans
      (po_hb_G hh hown (At.prog aw wait_prog) (At.prog hb ctab_prog) hwb)
  by_cases e : j = j1
  · subst e
    have := hU.inw_rmw r j iw q1 hw a1
    exact ⟨by omega, (po_hb_G hh hown (At.prog hw inw_prog) (At.prog a1 rmw_prog) this).trans tail⟩
  · obtain ⟨q', hq', a', nores⟩ := ho j e
    have := hU.inw_rmw r j iw q' hw a'
    exact ⟨by omega, ((po_hb_G hh hown (At.prog hw inw_prog) (At.prog a' rmw_prog) this).trans
      (rf_counter_G hh hown hU a' a1 hq' nores)).trans tail⟩

private theorem reset_hb_G {keep cfg bp w} {hG : History} {u : Config A2AConsumerSound.PC}
    (hh : HistSim bp hG u.history)
    (hown : ∀ x ∈ hG, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent)
    (hU : HInv keep u) {p : Addr} {r j j' : Fin 2} (hne : j ≠ j') {a b : Nat}
    (ha : At u.history a (IsReset r j)) (hb : At u.history b (IsRmw r j')) :
    b < a ∧ HB (compiledGemmLaunch keep cfg w) hG p b a := by
  obtain ⟨q, hqa, aq, ho⟩ := hU.last r j a (.inr ha)
  obtain ⟨q', hq', a', nores⟩ := ho j' (Ne.symm hne)
  have e := hU.rmw_uniq r j' q' b a' hb
  subst e
  exact ⟨by omega, (rf_counter_G hh hown hU a' aq hq' nores).trans
    (po_hb_G hh hown (At.prog aq rmw_prog) (At.prog ha reset_prog) hqa)⟩

private theorem seg_pair_G {keep cfg bp w} {hG : History} {u : Config A2AConsumerSound.PC}
    (hh : HistSim bp hG u.history)
    (hown : ∀ x ∈ hG, ∃ who : WhoG, x.owner = who.agent ∧ x.program? = some who.agent)
    (hU : HInv keep u) {q : Addr} {a b : Nat}
    {X Y : Who} {pX pY : A2AConsumerSound.PC} {RX WX RY WY : Set Addr} (hXY : X ≠ Y)
    (ha : u.history[a]? = some (.segment X.agent RX WX))
    (hb : u.history[b]? = some (.segment Y.agent RY WY))
    (hWX : ∀ c ∈ WX, footW X pX c = Bool.true) (hRY : ∀ c ∈ RY, footR Y pY c = Bool.true)
    (hWY : ∀ c ∈ WY, footW Y pY c = Bool.true) (hqa : q ∈ WX) (hqb : q ∈ RY ∨ q ∈ WY) :
    (a < b → HB (compiledGemmLaunch keep cfg w) hG q a b) ∧
    (b < a → HB (compiledGemmLaunch keep cfg w) hG q b a) := by
  rcases foot_roleW (hWX q hqa) with ⟨r, rfl, hq1, hq2⟩ | ⟨r, j, rfl, rfl, hsp, hq1, hq2⟩ | ⟨r, j, rfl, rfl, rfl⟩
  · rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', -, -, -, h⟩ | h <;> rw [hq1] at h <;> simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨r', rfl, -, h⟩ | ⟨r', j', -, -, -, h, -⟩ | ⟨r', j', -, -, h⟩
      · exact (hXY (by rw [hq2] at h; rw [Fin.ext h])).elim
      · rw [hq1] at h; simp at h
      · rw [h] at hq1; simp [counterAddr] at hq1
  · rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', rfl, -, hs', -⟩ | h
      · have e : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        subst e
        obtain ⟨lt, hb'⟩ := input_hb_G hh hown hU (p := q) (r := r) (j := j)
          ⟨_, ha, RX, WX, rfl, q, hqa, hq1⟩ ⟨_, hb, RY, WY, rfl, q, hqb, hq1⟩
        exact ⟨fun _ => hb', fun h => absurd lt (by omega)⟩
      · rw [hq1] at h; simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨r', -, h, -⟩ | ⟨r', j', rfl, -, hs', -, ho'⟩ | ⟨r', j', -, -, h⟩
      · rw [hq1] at h; simp at h
      · have e1 : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        have e2 : j = j' := Fin.ext (hq2.symm.trans ho')
        subst e1 e2; exact (hXY rfl).elim
      · rw [h] at hq1; simp [counterAddr] at hq1
  · rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY _ hqb) with ⟨r', -, -, -, h⟩ | h <;> simp [counterAddr] at h
    · rcases foot_roleW (hWY _ hqb) with ⟨r', -, h, -⟩ | ⟨r', j', -, -, -, h, -⟩ | ⟨r', j', rfl, rfl, h⟩
      · simp [counterAddr] at h
      · simp [counterAddr] at h
      · have e := counterAddr_inj h; subst e
        have := last_uniq hU (hU.last r j a (.inr ⟨_, ha, RX, WX, rfl, hqa⟩))
          (hU.last r j' b (.inr ⟨_, hb, RY, WY, rfl, hqb⟩))
        subst this; exact (hXY rfl).elim

private theorem not_dataRace_of_sim {keep cfg bp rs exp w init sched f u}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hrun : Run (compiledGemmLaunch keep cfg w) ((compiledGemmLaunch keep cfg w).initial init) sched f)
    (hsim : SimRel keep cfg bp rs exp w init f u) :
    ¬ DataRace (compiledGemmLaunch keep cfg w) f.history := by
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨hstartU, hzU, hrU, _⟩ := simInitA2A_start keep cfg bp rs exp hv
  have hU := hinv_run hstartU hzU (readyClear_of_zero hrU) hrunU
  have hown := hist_owner_whoG hrun
  intro ⟨i, j, x, y, p, k, k', m, m', hlt, hx, hy, haccX, haccY, hwr, hna, hnhb⟩
  have hnonIn : ¬ IsGemmInputAddr p ∧ p.region ≠ "gemm_out" := by
    rcases hwr with hwk | hwk'
    · exact hsim.histNoWriteInput x (List.mem_of_getElem? hx) p k m haccX hwk
    · exact hsim.histNoWriteInput y (List.mem_of_getElem? hy) p k' m' haccY hwk'
  have hiG : i < f.history.length := (List.getElem?_eq_some_iff.mp hx).1
  have hjG : j < f.history.length := (List.getElem?_eq_some_iff.mp hy).1
  have hiU : i < u.history.length := hsim.histSim.1 ▸ hiG
  have hjU : j < u.history.length := hsim.histSim.1 ▸ hjG
  have hxU : u.history[i]? = some u.history[i] := List.getElem?_eq_getElem hiU
  have hyU : u.history[j]? = some u.history[j] := List.getElem?_eq_getElem hjU
  generalize hxUe : u.history[i] = xU at hxU
  generalize hyUe : u.history[j] = yU at hyU
  have hsX := hsim.histSim.2 i hiG x xU hx hxU
  have hsY := hsim.histSim.2 j hjG y yU hy hyU
  obtain ⟨wx, hwxo, _⟩ := hown x (List.mem_of_getElem? hx)
  obtain ⟨wy, hwyo, _⟩ := hown y (List.mem_of_getElem? hy)
  have hownX : xU.owner = simMapAgent bp wx.agent := by
    cases x <;> cases xU <;> (simp only [OccSim] at hsX; try exact False.elim hsX)
    · rcases hsX with ⟨rfl, _, _⟩; simpa [Occurrence.owner] using congrArg (simMapAgent bp) hwxo
    · rcases hsX with ⟨_, rfl⟩; simpa [Occurrence.owner, mapEmit] using congrArg (simMapAgent bp) hwxo
  have hownY : yU.owner = simMapAgent bp wy.agent := by
    cases y <;> cases yU <;> (simp only [OccSim] at hsY; try exact False.elim hsY)
    · rcases hsY with ⟨rfl, _, _⟩; simpa [Occurrence.owner] using congrArg (simMapAgent bp) hwyo
    · rcases hsY with ⟨_, rfl⟩; simpa [Occurrence.owner, mapEmit] using congrArg (simMapAgent bp) hwyo
  have ax := (occSim_access_nonInput hsX hnonIn.1 hnonIn.2).mp haccX
  have ay := (occSim_access_nonInput hsY hnonIn.1 hnonIn.2).mp haccY
  have Ox := hU.occ xU (mem_hist hxU)
  have Oy := hU.occ yU (mem_hist hyU)
  have prog : ∀ {o}, OccOk keep o → ∃ X : Who, o.program? = some X.agent := by
    intro o ho; rcases ho with ⟨X, -, -, -, rfl, -⟩ | ⟨X, -, -, -, -, rfl, -⟩ <;> exact ⟨X, rfl⟩
  obtain ⟨X, hX⟩ := prog Ox
  obtain ⟨Y, hY⟩ := prog Oy
  by_cases hXY : X = Y
  · subst hXY; exact hnhb (po_hb_G hsim.histSim hown ⟨xU, hxU, hX⟩ ⟨yU, hyU, hY⟩ hlt)
  rcases Ox with ⟨X', pX, RX, WX, rfl, hRX, hWX⟩ | ⟨X', pX, hdx, tx, ex, rfl, hgx, hex⟩ <;>
    rcases Oy with ⟨Y', pY, RY, WY, rfl, hRY, hWY⟩ | ⟨Y', pY, hdy, ty, ey, rfl, hgy, hey⟩ <;>
    obtain rfl : X = X' := (Who.agent_inj (Option.some.inj hX)).symm <;>
    obtain rfl : Y = Y' := (Who.agent_inj (Option.some.inj hY)).symm
  · obtain ⟨-, hka⟩ := A2AConsumerRace.seg_access ax
    obtain ⟨-, hkb⟩ := A2AConsumerRace.seg_access ay
    rcases hka with ⟨rfl, hqa⟩ | ⟨rfl, hqa⟩
    · rcases hkb with ⟨rfl, hqb⟩ | ⟨rfl, hqb⟩
      · simp [AccessKind.writes] at hwr
      · exact hnhb ((seg_pair_G hsim.histSim hown hU (Ne.symm hXY) hyU hxU hWY hRX hWX hqb (.inl hqa)).2 hlt)
    · exact hnhb ((seg_pair_G hsim.histSim hown hU hXY hxU hyU hWX hRY hWY hqa (hkb.imp (·.2) (·.2))).1 hlt)
  · change (k', p, m') ∈ ey.event.accesses at ay
    obtain ⟨-, hka⟩ := A2AConsumerRace.seg_access ax
    have Oy' : OccOk keep (.issued Y.agent ey) := .inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩
    rcases hka with ⟨-, hqa⟩ | ⟨-, hqa⟩
    · rcases foot_roleR (hRX p hqa) with ⟨r, -, -, -, h⟩ | h
      · exact issued_noData Oy' ay (.inl h)
      · exact issued_noData Oy' ay (.inr (.inr h))
    · rcases foot_roleW (hWX p hqa) with ⟨r, -, h, -⟩ | ⟨r, j0, -, -, -, h, -⟩ | ⟨r, j0, rfl, rfl, rfl⟩
      · exact issued_noData Oy' ay (.inr (.inl h))
      · exact issued_noData Oy' ay (.inl h)
      · rcases issued_sync Oy' ay (.inl rfl) with ⟨r', j', hrm, hq, -⟩ | ⟨r', j', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · have e := counterAddr_inj hq; subst e
          have hne : j0 ≠ j' := by
            rintro rfl; obtain ⟨v, hv⟩ := hrm
            exact hXY (Who.agent_inj (Occurrence.issued.inj hv).1).symm
          obtain ⟨hlt', -⟩ := reset_hb_G (cfg := cfg) (w := w) hsim.histSim hown hU (p := counterAddr r) hne
            ⟨_, hxU, RX, WX, rfl, hqa⟩ ⟨_, hyU, hrm⟩
          omega
        · exact counterAddr_ne_readyAddr _ _ hq
        · exact counterAddr_ne_readyAddr _ _ hq
  · change (k, p, m) ∈ ex.event.accesses at ax
    obtain ⟨-, hkb⟩ := A2AConsumerRace.seg_access ay
    have Ox' : OccOk keep (.issued X.agent ex) := .inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩
    rcases hkb with ⟨-, hqb⟩ | ⟨-, hqb⟩
    · rcases foot_roleR (hRY p hqb) with ⟨r, -, -, -, h⟩ | h
      · exact issued_noData Ox' ax (.inl h)
      · exact issued_noData Ox' ax (.inr (.inr h))
    · rcases foot_roleW (hWY p hqb) with ⟨r, -, h, -⟩ | ⟨r, j0, -, -, -, h, -⟩ | ⟨r, j0, rfl, rfl, rfl⟩
      · exact issued_noData Ox' ax (.inr (.inl h))
      · exact issued_noData Ox' ax (.inl h)
      · rcases issued_sync Ox' ax (.inl rfl) with ⟨r', j', hrm, hq, -⟩ | ⟨r', j', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · have e := counterAddr_inj hq; subst e
          have hne : j0 ≠ j' := by
            rintro rfl; obtain ⟨v, hv⟩ := hrm
            exact hXY (Who.agent_inj (Occurrence.issued.inj hv).1)
          exact hnhb (reset_hb_G hsim.histSim hown hU hne ⟨_, hyU, RY, WY, rfl, hqb⟩ ⟨_, hxU, hrm⟩).2
        · exact counterAddr_ne_readyAddr _ _ hq
        · exact counterAddr_ne_readyAddr _ _ hq
  · change (k, p, m) ∈ ex.event.accesses at ax
    change (k', p, m') ∈ ey.event.accesses at ay
    have haU := evOk_atomicFor (issued_ok (.inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩) ax)
      (issued_ok (.inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩) ay)
    exact hna (by rw [hwxo, hwyo]; exact mode_atomicFor_of_simMapAgent (by rw [← hownX, ← hownY]; exact haU))

/-! ### Section 4: Positive Distributed Judgment Suite (`DRF`, `¬ Fault`, `Safe`, `Completes`, `ImplementsAll`) -/

/-- **`DRF` for the compiled D4 GEMM producer + compiled A2A consumer launch** (`reach := .global`):
zero `CountingEdge`s, zero A21/A22, holds unconditionally on `BK ∣ K` and from empty producer
registers (`CompiledGemmValidInit`). -/
theorem compiledGemm_drf (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    DRF (compiledGemmLaunch keep cfg w) init := by
  intro sched f hrun
  obtain ⟨u, hsim⟩ := sim_run_fwd hv hrun
  exact not_dataRace_of_sim hv hrun hsim

private theorem fire_det {P : Type} {l : Launch P} {s : Machine} {e : Emission}
    {m1 m2 : DistState} {p1 p2 : List Outstanding} {v1 v2 : Option MemCell}
    (h1 : Fire l s e m1 p1 v1) (h2 : Fire l s e m2 p2 v2) :
    m1 = m2 ∧ p1 = p2 ∧ v1 = v2 := by
  cases h1 with
  | load => cases h2; exact ⟨rfl, rfl, rfl⟩
  | store => cases h2; exact ⟨rfl, rfl, rfl⟩
  | update => cases h2; exact ⟨rfl, rfl, rfl⟩
  | fence => cases h2; exact ⟨rfl, rfl, rfl⟩
  | wait _ _ _ _ _ _ r1 _ => cases h2 with | wait _ _ _ _ _ _ r2 _ => rw [r1] at r2; cases r2; exact ⟨rfl, rfl, rfl⟩
  | bump _ b _ r1 =>
    cases h2 with
    | bump _ _ _ r2 =>
      cases b with | mk cnt op amt md =>
      cases op with
      | add => have h := (r1 rfl).symm.trans (r2 rfl); cases h; exact ⟨rfl, rfl, rfl⟩
      | set =>
        cases cnt with
        | word q => exact ⟨rfl, rfl, rfl⟩
        | rendezvous _ | phase _ _ | delivered _ => exact ⟨rfl, rfl, rfl⟩
  | discardAdd _ _ _ _ _ r1 => cases h2 with | discardAdd _ _ _ _ _ r2 => rw [r1] at r2; cases r2; exact ⟨rfl, rfl, rfl⟩
  | initiate => cases h2; exact ⟨rfl, rfl, rfl⟩

private theorem fireGroup_det {P : Type} {l : Launch P} {a : Agent} {m : Machine} {xs : List Emission}
    {m1 m2 : Machine} {v1 v2 : List (Option MemCell)}
    (h1 : FireGroup l a m xs m1 v1) (h2 : FireGroup l a m xs m2 v2) :
    m1 = m2 ∧ v1 = v2 := by
  induction h1 generalizing m2 v2 with
  | nil _ => cases h2; exact ⟨rfl, rfl⟩
  | cons _ _ _ hf1 _ ih =>
    cases h2 with
    | cons _ _ _ hf2 hfg2 =>
      obtain ⟨rfl, rfl, rfl⟩ := fire_det hf1 hf2
      obtain ⟨rfl, rfl⟩ := ih hfg2
      exact ⟨rfl, rfl⟩

private theorem blockedGroup_back {keep cfg bp rs exp w init sched s u}
    {x : WhoG} {hG : Emission} {tG : List Emission} {kG : List (Option MemCell) → CompiledGemmPC}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hrun : Run (compiledGemmLaunch keep cfg w) ((compiledGemmLaunch keep cfg w).initial init) sched s)
    (hsim : SimRel keep cfg bp rs exp w init s u)
    (atPCG : s.pc x.agent = some (.waiting hG tG kG))
    (hblU : BlockedGroup (launch keep w) (mapWhoG bp x).agent u.toMachine
      (mapEmit (simMapAgent bp) hG :: tG.map (mapEmit (simMapAgent bp)))) :
    BlockedGroup (compiledGemmLaunch keep cfg w) x.agent s.toMachine (hG :: tG) := by
  have huG := uinvG_run hrun
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨hstartU, hzU, hrU, hwzU⟩ := simInitA2A_start keep cfg bp rs exp hv
  obtain ⟨CU, _⟩ := ctx_run hstartU hzU hrU hwzU hrunU
  have hxG := huG.2.2.2.2 x; rw [atPCG] at hxG
  obtain ⟨pG, hgG, rfl, _⟩ := hxG
  have hge := (grpOfG_goodEmit keep bp x pG hgG).1
  obtain ⟨preU, eU, restU, midU, vsU, hsplitU, hfgU, hbeU⟩ := hblU
  -- Lift the list split `(hG :: tG).map f = preU ++ eU :: restU` back to `hG :: tG = preG ++ eG :: restG`
  have hlen : preU.length < (hG :: tG).length := by
    have := congrArg List.length hsplitU; simp at this ⊢; omega
  let preG := (hG :: tG).take preU.length
  let eG := (hG :: tG)[preU.length]'hlen
  let restG := (hG :: tG).drop (preU.length + 1)
  have hsplitG : hG :: tG = preG ++ eG :: restG := by
    have := List.take_append_drop preU.length (hG :: tG)
    rw [← this]; congr 1
    exact List.drop_eq_getElem_cons hlen
  have hmap_pre : preG.map (mapEmit (simMapAgent bp)) = preU := by
    have h1 : (hG :: tG).map (mapEmit (simMapAgent bp)) = preU ++ eU :: restU := hsplitU
    have := congrArg (List.take preU.length) h1
    rw [List.take_left, ← List.map_take] at this; exact this
  have hmap_e : mapEmit (simMapAgent bp) eG = eU := by
    have h1 : (hG :: tG).map (mapEmit (simMapAgent bp)) = preU ++ eU :: restU := hsplitU
    have := congrArg (fun l => l[preU.length]?) h1
    dsimp only at this
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero,
        List.getElem?_map, List.getElem?_eq_getElem hlen, Option.map_some] at this
    exact Option.some.inj this
  have hge_pre : ∀ e ∈ preG, GoodEmit keep e ∧ e.event.AccessibleBy (consumerArgs 0).symmetric (simMapAgent bp e.actor) :=
    fun e he => hge e (by rw [hsplitG]; exact List.mem_append_left _ he)
  have hge_e : GoodEmit keep eG := (hge eG (by rw [hsplitG]; simp)).1
  obtain ⟨midG, hfgG⟩ := fireGroup_sim_back hsim.cellEq hsim.histSim hsim.traceSim hsim.pendG hsim.pendU
    hsim.histNoInit CU.w.noInit hge_pre (by rw [hmap_pre, ← mapWhoG_agent]; exact hfgU)
  obtain ⟨midU', hfgU', hp1', hp2', hcellM, _, _, _, _, _, _, htrM, hniM, _⟩ :=
    fireGroup_sim_fwd hsim.cellEq hsim.histSim hsim.traceSim hsim.pendG hsim.pendU
      hsim.histNoInit CU.w.noInit hge_pre hfgG
  obtain ⟨rfl, _⟩ := fireGroup_det hfgU' (by rw [hmap_pre, ← mapWhoG_agent]; exact hfgU)
  refine ⟨preG, eG, restG, midG, vsU, hsplitG, hfgG, ?_⟩
  refine ⟨hge_e.2.2.2.2.2.2.2.1, fun _ q _ _ => not_inFlight_of_noInit hniM q, ?_⟩
  rcases hbeU.2.2 with hfence | ⟨c, cmp, n, md, actual, hdataU, hevU, hcntU, hnotHolds⟩
  · exfalso
    simp [PendingFence, hp2'] at hfence
  · right
    have hdataG : eG.data = .noValue := by
      have := congrArg Emission.data hmap_e; exact this.trans hdataU
    have hevG : eG.event = .wait c cmp n md := by
      have := congrArg Emission.event hmap_e; exact this.trans hevU
    refine ⟨c, cmp, n, md, actual, hdataG, hevG, ?_, hnotHolds⟩
    rw [← hcntU]
    cases c with
    | word p =>
      show (midG.mem.cell p).readAs .nat = (midU'.mem.cell p).readAs .nat
      rw [hcellM p (hge_e.2.2.1 p cmp n md hevG)]
    | rendezvous _ =>
      show some (Counter.value 0 midG.trace _) = some (Counter.value 0 midU'.trace _)
      congr 1; rw [htrM]; unfold Counter.value; simp [List.foldl_map]
    | phase _ _ =>
      show some (Counter.value 0 midG.trace _) = some (Counter.value 0 midU'.trace _)
      congr 1; rw [htrM]; unfold Counter.value; simp [List.foldl_map]
    | delivered _ =>
      show some (Counter.value 0 midG.trace _) = some (Counter.value 0 midU'.trace _)
      congr 1; rw [htrM]; unfold Counter.value; simp [List.foldl_map]

/-- **No reachable state faults** on `compiledGemmLaunch keep cfg w`. -/
theorem compiledGemm_no_fault (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    ∀ sched f, Run (compiledGemmLaunch keep cfg w) ((compiledGemmLaunch keep cfg w).initial init) sched f →
      ¬ Fault (compiledGemmLaunch keep cfg w) f := by
  intro sched f hrun
  obtain ⟨u, hsim⟩ := sim_run_fwd hv hrun
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨hstartU, hzU, hrU, hwzU⟩ := simInitA2A_start keep cfg bp rs exp hv
  obtain ⟨CU, hRNat⟩ := ctx_run hstartU hzU hrU hwzU hrunU
  rintro (⟨a, cur, hpc, hns, hnb⟩ | ⟨o, ho, _⟩)
  · obtain ⟨x, rfl⟩ := hsim.pcDom a (by rw [hpc]; rfl)
    cases cur with
    | ready p =>
      have huPC := curSim_ready_fwd (simRel_pc_whoG hsim x) hpc
      obtain ⟨u', hstU⟩ := A2AConsumerProgress.seg_step CU.g CU.c CU.w huPC
      exact hns (sim_step_exists_of_run hv hrun hsim hstU)
    | waiting hG tG kG =>
      obtain ⟨kU, huPC, _⟩ := curSim_waiting_fwd (simRel_pc_whoG hsim x) hpc
      have hxU := CU.u.2.2.2.2 (mapWhoG bp x); rw [huPC] at hxU
      obtain ⟨pU, hgU, rfl, _⟩ := hxU
      rcases waiting_ok CU hRNat huPC hgU with ⟨u', hstU⟩ | hblU
      · exact hns (sim_step_exists_of_run hv hrun hsim hstU)
      · have huG := uinvG_run hrun
        have hxG := huG.2.2.2.2 x; rw [hpc] at hxG
        obtain ⟨pG, hgG, rfl, _⟩ := hxG
        have hokG := groupOfG_ok keep Bool.false x pG hgG []
        exact hnb ⟨fun e he => by rw [hokG.actor e he]; exact within_refl _,
          blockedGroup_back hv hrun hsim hpc hblU⟩
  · rw [hsim.pendG] at ho; cases ho

/-- **`Safe` (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`)** for `compiledGemmLaunch keep cfg w`. -/
theorem compiledGemm_safe (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    Safe (compiledGemmLaunch keep cfg w) init :=
  ⟨compiledGemm_sound keep cfg w, compiledGemm_drf keep cfg bp rs exp w hv,
   compiledGemm_no_fault keep cfg bp rs exp w hv⟩

/-- **`CanCompleteFromEveryPrefix`**: every reachable prefix of `compiledGemmLaunch keep cfg w`
can complete (proved by strong induction on `A2AConsumerMeasure.meas u` via forward simulation +
`A2AConsumerProgress.progress`). -/
theorem compiledGemm_can_complete_from_every_prefix (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    CanCompleteFromEveryPrefix (compiledGemmLaunch keep cfg w) init := by
  have key : ∀ n sched f u,
      Run (compiledGemmLaunch keep cfg w) ((compiledGemmLaunch keep cfg w).initial init) sched f →
      SimRel keep cfg bp rs exp w init f u → A2AConsumerMeasure.meas u = n →
      ∃ rest g, Run (compiledGemmLaunch keep cfg w) f rest g ∧ Complete g := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro sched f u hrun hsim hn
      by_cases hdone : Complete f
      · exact ⟨[], f, .nil _, hdone⟩
      have hdoneU : ¬ Complete u := fun hc => hdone ((simRel_complete_iff hsim).mpr hc)
      obtain ⟨scU, hrunU⟩ := hsim.schedU
      obtain ⟨hstartU, hzU, hrU, hwzU⟩ := simInitA2A_start keep cfg bp rs exp hv
      obtain ⟨CU, _⟩ := ctx_run hstartU hzU hrU hwzU hrunU
      obtain ⟨aU, u', hstU⟩ := A2AConsumerProgress.progress CU hdoneU
      -- Recover `y : Who` for `aU` from `hstU`
      have hy_ex : ∃ y : Who, aU = y.agent := by
        cases hstU with
        | segment atPC _ _ _ _ => exact CU.u.2.1 aU (by rw [atPC]; exact Option.some_ne_none _)
        | fire atPC _ _ => exact CU.u.2.1 aU (by rw [atPC]; exact Option.some_ne_none _)
      obtain ⟨y, rfl⟩ := hy_ex
      let x : WhoG := unmapWho bp y
      have hstU' : step (launch keep w) u (.agent (mapWhoG bp x).agent) u' := by
        simpa [x, mapWhoG_unmapWho] using hstU
      obtain ⟨f1, hstG⟩ := sim_step_exists_of_run hv hrun hsim hstU'
      obtain ⟨u1, hstU1, hsim1⟩ := sim_step_fwd hv hsim hstG
      have hlt : A2AConsumerMeasure.meas u1 < n := hn ▸ A2AConsumerMeasure.meas_step CU.u CU.g hstU1
      obtain ⟨rest, g, hrunRest, hcg⟩ := ih (A2AConsumerMeasure.meas u1) hlt (sched ++ [.agent x.agent]) f1 u1
        (run_snoc hrun hstG) hsim1 rfl
      exact ⟨.agent x.agent :: rest, g, .cons hstG hrunRest, hcg⟩
  intro sched f hrun
  obtain ⟨u, hsim⟩ := sim_run_fwd hv hrun
  exact key (A2AConsumerMeasure.meas u) sched f u hrun hsim rfl

/-- **`Completes`**: a race-free finished execution of `compiledGemmLaunch keep cfg w` exists. -/
theorem compiledGemm_completes (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    Completes (compiledGemmLaunch keep cfg w) init := by
  obtain ⟨rest, g, hrun, hdone⟩ := compiledGemm_can_complete_from_every_prefix keep cfg bp rs exp w hv [] _ (.nil _)
  exact ⟨rest, g, hrun, hdone, compiledGemm_drf keep cfg bp rs exp w hv rest g hrun⟩

/-- **Lane-exact `ImplementsAll`** (unconditional on `BK ∣ K`): every finished execution of
`compiledGemmLaunch keep cfg w` produces the exact compiled lane-by-lane grouped-GEMM outputs
(`gemmLaneRow`), S7 `Reference.output` host sum, `ready = 1`, `counter = 0`, and exterior frame. -/
theorem compiledGemm_lane_implements_all (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    ImplementsAll (compiledGemmLaunch keep cfg w) init
      (compiledGemmPostOf (gemmLaneRow keep cfg bp exp init) init) := by
  refine ⟨compiledGemm_safe keep cfg bp rs exp w hv, fun sched f hrun hdone => ?_⟩
  obtain ⟨u, hsim⟩ := sim_run_fwd hv hrun
  have hdoneU : Complete u := (simRel_complete_iff hsim).mp hdone
  obtain ⟨scU, hrunU⟩ := hsim.schedU
  obtain ⟨hstartU, hzU, hrU, hwzU⟩ := simInitA2A_start keep cfg bp rs exp hv
  obtain ⟨CU, _⟩ := ctx_run hstartU hzU hrU hwzU hrunU
  have hV := vinv_run hstartU hzU (readyClear_of_zero hrU) hrunU
  have hsymU := a2a_symm hstartU hzU (readyClear_of_zero hrU) hrunU hdoneU
  have hhostU := host_output hstartU hzU (readyClear_of_zero hrU) hrunU hdoneU
  refine ⟨?_, ?_, ?_, ?_, hsim.extPres⟩
  · intro p r
    rw [hsim.cellEq (symAddr p r) (by simp [symAddr]), hsymU p r,
        simInitA2A_gv keep cfg bp exp init r (by omega),
        simInitA2A_gv keep cfg bp exp init r (by omega)]
  · intro p
    have hhs : hostSum f.mem p = hostSum u.mem p := by
      simp only [hostSum, hsim.cellEq (symAddr p 0) (by simp [symAddr]),
        hsim.cellEq (symAddr p 1) (by simp [symAddr])]
    rw [hhs, hhostU p]
    congr 1
    funext q t k _
    exact simInitA2A_gv keep cfg bp exp init q (by omega)
  · intro r i
    have h2 : i.val = 2 * (i.val / 2) + (i.val % 2) := (Nat.div_add_mod i.val 2).symm
    let j' : Fin 2 := ⟨i.val / 2, by omega⟩
    have hk : i.val % 2 < 2 := Nat.mod_lt i.val (by decide)
    have hinp := hV.inp r j' (by simp [posAt, hdoneU.1, A2AConsumerMeasure.pos, A2AConsumerMeasure.top]) (i.val % 2) hk
    rw [hsim.cellEq (inAddr r i.val) (by simp [inAddr])]
    have hi_eq : inAddr r i.val = inAddr r (2 * j'.val + i.val % 2) := by
      simp only [inAddr, j']; congr 1
    rw [hi_eq, hinp, simInitA2A_gv keep cfg bp exp init r (by omega)]
    congr 2; exact h2.symm
  · intro r
    constructor
    · have hnp : ∀ j : Fin 2, ¬ Pending keep u r j := fun j => by
        simp [Pending, PendC, hdoneU.1]
      have hnl : ¬ ∃ j : Fin 2, LastC keep r j (u.pc (prodAgent r j)) := by
        rintro ⟨j, hj⟩; simp [LastC, hdoneU.1] at hj
      have hr1 : (u.mem.cell (readyAddr r.val)).readAs .nat = some 1 :=
        (CU.w.rdyAll r hnp).resolve_left hnl
      rw [← hsim.cellEq (readyAddr r.val) (by simp [readyAddr])] at hr1
      rcases hsim.readyCell01 r with h0 | h1
      · rw [h0] at hr1; cases hr1
      · exact h1
    · rcases hsim.cntReset r with ⟨j, hj⟩ | hc0
      · exfalso
        rcases hj with (h | ⟨_, _, _, h⟩) | h | h | ⟨_, h⟩ <;> (rw [hdone.1] at h; cases h)
      · exact hc0

/-- **Exact mathematical `ImplementsAll`** for `compiledGemmLaunch keep cfg w` under
`keep = true ∨ cfg.BK ∣ cfg.K`: every finished execution computes the exact mathematical
grouped-GEMM `A * B` (optionally scaled by `A_scale_ptr`), scatters top-k sums into `symm`,
matches S7 `Reference.output`, resets `counter = 0`, publishes `ready = 1`, and preserves every
read-only GEMM input and exterior cell. -/
theorem compiledGemm_implements_all (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init)
    (hok : keep = Bool.true ∨ cfg.BK ∣ cfg.K) :
    ImplementsAll (compiledGemmLaunch keep cfg w) init (compiledGemmPost cfg bp exp init) := by
  have heq : gemmLaneRow keep cfg bp exp init = gemmExpectedRow cfg bp exp init := by
    funext r row; exact gemmLaneRow_eq_expected keep cfg bp exp init hok r row
  simpa [compiledGemmPost, heq] using compiledGemm_lane_implements_all keep cfg bp rs exp w hv

/-- **Persistent `other=0.0` unconditional `ImplementsAll`**: for the persistent compiled producer
body (`keep = true`), `ImplementsAll` against the exact mathematical grouped-GEMM postcondition
holds **without requiring `cfg.BK ∣ cfg.K`** (even on non-divisible K-tails with nonzero `undef`). -/
theorem compiledGemm_persistent_implements_all (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit Bool.true cfg bp rs exp init) :
    ImplementsAll (compiledGemmLaunch Bool.true cfg w) init (compiledGemmPost cfg bp exp init) :=
  compiledGemm_implements_all Bool.true cfg bp rs exp w hv (Or.inl rfl)

/-! ### Section 5: Three Load-Bearing Negative Controls -/

/-! #### Negative Control 1: Nonpersistent K-tail corruption (`¬ BK ∣ K` → `¬ ImplementsAll`) -/

/-- **Load-bearing negative control 1 (nonpersistent K-tail corruption):** when `keep = false`,
`¬ (cfg.BK ∣ cfg.K)`, `cfg.hasScale = false`, and the producer's `undef` oracle supplies `1` on
masked-off lanes (`moe_reduce_rs_fixed.py:227-228` omits `other=0.0`), the compiled nonpersistent
launch **violates `ImplementsAll`** against `compiledGemmPost` (while `compiledGemm_persistent_implements_all`
succeeds on the exact same `cfg` and `init` with `keep = true`). -/
theorem compiledGemm_kTail_corrupts_output (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit Bool.false cfg bp rs exp init)
    (hndvd : ¬ cfg.BK ∣ cfg.K)
    (hns : cfg.hasScale = Bool.false)
    (hundef : ∀ reg off, (init.view (gemmProd 0 (ownerBlock bp 0 0))).undef reg off = 1) :
    ¬ ImplementsAll (compiledGemmLaunch Bool.false cfg w) init (compiledGemmPost cfg bp exp init) := by
  intro himp
  obtain ⟨sched, f, hrun, hdone, _⟩ := compiledGemm_completes Bool.false cfg bp rs exp w hv
  have hlane := (compiledGemm_lane_implements_all Bool.false cfg bp rs exp w hv).2 sched f hrun hdone
  have hexp := himp.2 sched f hrun hdone
  have hcellL := hlane.2.2.1 0 ⟨0, by decide⟩
  have hcellE := hexp.2.2.1 0 ⟨0, by decide⟩
  have hval : gemmLaneRow Bool.false cfg bp exp init 0 0 = gemmExpectedRow cfg bp exp init 0 0 := by
    have := congrArg fp16Val (hcellL.symm.trans hcellE)
    simpa [fp16Val_cell] using this
  have hcor := laneGemmSum_tail_undef_corrupts (init.view (gemmProd 0 (ownerBlock bp 0 0))) cfg hndvd 0
    (exp 0 (ownerBlock bp 0 0)) hundef
  have hLaneEq : gemmLaneRow Bool.false cfg bp exp init 0 0 =
      laneGemmSum Bool.false (init.view (gemmProd 0 (ownerBlock bp 0 0))) cfg 0 (exp 0 (ownerBlock bp 0 0)) := by
    simp [gemmLaneRow, scaledLaneGemmVal, hns]
  have hExpEq : gemmExpectedRow cfg bp exp init 0 0 =
      exactGemmSum (init.view (gemmProd 0 (ownerBlock bp 0 0))) cfg 0 (exp 0 (ownerBlock bp 0 0)) := by
    unfold gemmExpectedRow exactGemmSum initAVal initBVal
    simp only [hns, Bool.false_eq_true, ↓reduceIte]
    have hA : ∀ off, (init.view (gemmProd 0 (ownerBlock bp 0 0))).mem "A_ptr" off =
        (init.view (gemmProd 0 0)).mem "A_ptr" off := fun off => by
      rw [gemmProd_view_mem_global 0 _ "A_ptr" off init (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl rfl))))),
          gemmProd_view_mem_global 0 0 "A_ptr" off init (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))]
    have hB : ∀ off, (init.view (gemmProd 0 (ownerBlock bp 0 0))).mem "B_ptr" off =
        (init.view (gemmProd 0 0)).mem "B_ptr" off := fun off => by
      rw [gemmProd_view_mem_global 0 _ "B_ptr" off init (by simp [IsGemmInputRegion]),
          gemmProd_view_mem_global 0 0 "B_ptr" off init (by simp [IsGemmInputRegion])]
    simp only [fp16MemVal, BlockState.readMemValue, BlockState.readMemAs, hA, hB]
  rw [hLaneEq, hExpEq] at hval
  linarith [hcor.2]

/-! #### Negative Control 2: Dropped producer notify (`¬ Completes ∧ ¬ CanCompleteFromEveryPrefix`) -/

/-- Producer program with the compiled `ready` release store dropped (`.afterLast` finishes without
emitting `gProdReady keep r`). -/
def gemmProdDroppedNotifyProgram (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2) :
    AgentProgram GemmProdPC where
  segment := (gemmProdProgram keep cfg r j).segment
  next pc σ := match pc with
    | .afterLast => .finish
    | _ => (gemmProdProgram keep cfg r j).next pc σ

/-- Unified launch with the compiled producer's `ready` notification dropped. -/
def compiledGemmDroppedNotifyLaunch (keep : Bool) (cfg : D4GemmConfig) (w : CellWrites) :
    Launch CompiledGemmPC where
  program a := match whoG? a with
    | some (.prod r j) => liftGemmProd (gemmProdDroppedNotifyProgram keep cfg r j) (gemmProd r j)
    | some (.cta r) => liftGemmCons ((stagesOf keep (.cta r)).program) (ctaAgent r)
    | some (.lane r t) => liftGemmCons ((stagesOf keep (.lane r t)).program) (laneAgent r t)
    | none => idleCompiledGemm a
  start a := (whoG? a).map startOfG
  symm := (consumerArgs 0).symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := A2AConsumerSound.roster
  cells := w

private def DropInv (keep : Bool) (s : Config CompiledGemmPC) : Prop :=
  (s.mem.cell (readyAddr 0)).readAs .nat = some 0 ∧
  s.pending = [] ∧
  (∀ a, (s.pc a).isSome → ∃ x : WhoG, a = x.agent) ∧
  (s.pc (ctaAgent 0) = some (.ready (.inr (.cta .start))) ∨
    ∃ k, s.pc (ctaAgent 0) = some (.waiting ⟨ctaAgent 0, readyWait 0, .noValue⟩ [] k)) ∧
  (∀ x : WhoG, match s.pc x.agent with
    | some (.waiting h t k) =>
      match x with
      | .prod r j => h = (gProdCounter r).head.emission (gemmProd r j) ∧ t = []
      | .cta r => ∃ p, grpOf keep (.cta r) p = some (h, t) ∧
          ∀ vs, ∃ cpc, k vs = .inr cpc ∧ Inv keep (.cta r) cpc (s.mem.view (ctaAgent r))
      | .lane r t' => ∃ p, grpOf keep (.lane r t') p = some (h, t) ∧
          ∀ vs, ∃ cpc, k vs = .inr cpc ∧ Inv keep (.lane r t') cpc (s.mem.view (laneAgent r t'))
    | _ => True) ∧
  (∀ r : Fin 2, match s.pc (ctaAgent r) with
    | some (.ready (.inr cpc)) => Inv keep (.cta r) cpc (s.mem.view (ctaAgent r))
    | _ => True) ∧
  (∀ r t : Fin 2, match s.pc (laneAgent r t) with
    | some (.ready (.inr cpc)) => Inv keep (.lane r t) cpc (s.mem.view (laneAgent r t))
    | _ => True)

/-- **Load-bearing negative control 2 (dropped producer notify):** dropping the compiled producer's
`ready` release store leaves `readyAddr 0 = 0` forever and deadlocks `ctaAgent 0` at its
chunk-ready wait, refuting both `Completes` and `CanCompleteFromEveryPrefix`. -/
theorem compiledGemm_dropped_notify_not_completes (keep : Bool) (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit keep cfg bp rs exp init) :
    ¬ Completes (compiledGemmDroppedNotifyLaunch keep cfg w) init ∧
    ¬ CanCompleteFromEveryPrefix (compiledGemmDroppedNotifyLaunch keep cfg w) init := by
  have hinv_init : DropInv keep ((compiledGemmDroppedNotifyLaunch keep cfg w).initial init) := by
    refine ⟨?_, rfl, ?_, Or.inl ?_, ?_, ?_, ?_⟩
    · show (init.cell (readyAddr (0 : Fin 2).val)).readAs .nat = some 0
      rw [hv.2.2.2.2.2.1 0]; rfl
    · intro a ha; simp only [Launch.initial, compiledGemmDroppedNotifyLaunch] at ha
      cases h : whoG? a with | none => simp [h] at ha | some x => exact ⟨x, eq_of_whoG? h⟩
    · have hw0 : whoG? (ctaAgent 0) = some (.cta 0) := whoG?_cta 0
      simp [Launch.initial, compiledGemmDroppedNotifyLaunch, hw0, startOfG]
    · intro x; simp [Launch.initial, compiledGemmDroppedNotifyLaunch, whoG?_agent]
    · intro r; simp only [Launch.initial, compiledGemmDroppedNotifyLaunch, whoG?_cta, Option.map_some, startOfG]; exact hv.2.1 r
    · intro r t; simp only [Launch.initial, compiledGemmDroppedNotifyLaunch, whoG?_lane, Option.map_some, startOfG]; exact hv.2.2.1 r t
  have hinv_step : ∀ {s s' ch}, DropInv keep s →
      step (compiledGemmDroppedNotifyLaunch keep cfg w) s ch s' → DropInv keep s' := by
    intro s s' ch ⟨hr0, hpend, hdom, hcta0, hwait, hIC, hIL⟩ st
    cases st with
    | @segment a p seg mem atPC hcode _ _ success =>
      subst hcode
      obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; rfl)
      have hready_eq : mem.cell (readyAddr 0) = s.mem.cell (readyAddr 0) := by
        cases x with
        | prod r j =>
          dsimp only [WhoG.agent] at atPC success
          cases p with
          | inr _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd] at success
          | inl gpc =>
            have hfs := gemmProdProgramMode_footprintSound keep Bool.false cfg r j gpc
            have hrunS : ((gemmProdProgramMode keep Bool.false cfg r j).segment gpc).run s.mem = some mem := by
              simpa [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd, gemmProdDroppedNotifyProgram, gemmProdProgram] using success
            refine hfs.frame s.mem mem hrunS (readyAddr 0) ?_
            intro hw
            cases gpc with
            | counter =>
              simp only [gemmProdProgramMode] at hrunS hw
              split_ifs at hrunS with hg
              have hcut := gemmProd_seg_counter_eq keep Bool.false cfg r j s.mem hg
              simp only [if_pos hg, hcut.2.2.1, effKeep, Bool.not_false, Bool.and_true] at hw
              obtain ⟨hpid, hM, ⟨rows, hneq, hG⟩, ⟨e, hE⟩⟩ := hg
              obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hW⟩ := gemmCut0_step_and_foot keep cfg j _ hpid hM rows hneq hG e hE
              simp only [Segment.ofStmts, hW, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff] at hw
              rcases hw with ⟨⟨rg, off⟩, (heq | heq), had⟩
              · cases heq; rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))] at had; simp [readyAddr] at had
              · cases heq; rw [gemmProd_viewAddr_plain r j "input" _ (Or.inr (Or.inl rfl))] at had; simp [readyAddr] at had
            | afterFirst =>
              simp only [gemmProdProgramMode, gemmCursorOfMode] at hrunS hw
              split_ifs at hrunS with hg
              have hcut := gemmProd_seg_afterFirst_eq keep cfg r j s.mem hg
              simp only [if_pos hg, hcut.2.2.1, effKeep, Bool.not_false, Bool.and_true, Segment.ofStmts,
                gemmCut1First_foot] at hw
              simp at hw
            | afterLast =>
              simp only [gemmProdProgramMode, gemmCursorOfMode] at hrunS hw
              split_ifs at hrunS with hg
              have hcut := gemmProd_seg_afterLast_eq keep cfg r j s.mem hg
              simp only [if_pos hg, hcut.2.2.1, effKeep, Bool.not_false, Bool.and_true, Segment.ofStmts,
                gemmCut1Last_foot] at hw
              simp at hw
            | reset =>
              simp only [gemmProdProgramMode, gemmCursorOfMode] at hrunS hw
              split_ifs at hrunS with hg
              have hcut := gemmProd_seg_reset_eq keep cfg r j s.mem hg
              simp only [if_pos hg, hcut.2.2.1, effKeep, Bool.not_false, Bool.and_true, Segment.ofStmts,
                gemmReset_foot keep cfg _ hg, Set.mem_setOf_eq, Set.mem_singleton_iff] at hw
              obtain ⟨⟨rg, off⟩, heq, had⟩ := hw; cases heq
              rw [gemmProd_viewAddr_plain r j "counter" 0 (Or.inr (Or.inr (Or.inl rfl)))] at had; simp [readyAddr] at had
        | cta r =>
          dsimp only [WhoG.agent] at atPC success
          cases p with
          | inl _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons] at success
          | inr cpc =>
            have hI := hIC r; rw [atPC] at hI
            have hfs := (stagesOf_good keep (.cta r)).footprints cpc
            have hrunS : ((stagesOf keep (.cta r)).program.segment cpc).run s.mem = some mem := by
              simpa [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons] using success
            refine hfs.frame s.mem mem hrunS (readyAddr 0) fun hw => ?_
            have := (foot_ok keep (.cta r) cpc hI s.mem).2 (readyAddr 0) hw
            cases cpc with | cta cs => cases cs <;> simp [footW, ctaW, readyAddr] at this | _ => simp [footW] at this
        | lane r t' =>
          dsimp only [WhoG.agent] at atPC success
          cases p with
          | inl _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons] at success
          | inr cpc =>
            have hI := hIL r t'; rw [atPC] at hI
            have hfs := (stagesOf_good keep (.lane r t')).footprints cpc
            have hrunS : ((stagesOf keep (.lane r t')).program.segment cpc).run s.mem = some mem := by
              simpa [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons] using success
            refine hfs.frame s.mem mem hrunS (readyAddr 0) fun hw => ?_
            have := (foot_ok keep (.lane r t') cpc hI s.mem).2 (readyAddr 0) hw
            cases cpc <;> simp [footW] at this
      have hloc_other : ∀ b : Agent, b ≠ x.agent → DistState.SameLocal b s.mem mem := by
        intro b hne
        cases x with
        | prod r j =>
          dsimp only [WhoG.agent] at hne success
          cases p with
          | inr _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd] at success
          | inl gpc =>
            obtain ⟨⟨b0, rfl⟩, _⟩ := (gemmProdProgramMode_footprintSound keep Bool.false cfg r j gpc).confined s.mem mem
              (by simpa [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd, gemmProdDroppedNotifyProgram, gemmProdProgram] using success)
            cases gpc <;> exact sameLocal_setView_ne s.mem hne b0
        | cta r =>
          dsimp only [WhoG.agent] at hne success
          cases p with
          | inl _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons] at success
          | inr cpc =>
            obtain ⟨⟨b0, rfl⟩, _⟩ := ((stagesOf_good keep (.cta r)).footprints cpc).confined s.mem mem
              (by simpa [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons] using success)
            exact sameLocal_setView_ne s.mem hne b0
        | lane r t' =>
          dsimp only [WhoG.agent] at hne success
          cases p with
          | inl _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons] at success
          | inr cpc =>
            obtain ⟨⟨b0, rfl⟩, _⟩ := ((stagesOf_good keep (.lane r t')).footprints cpc).confined s.mem mem
              (by simpa [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons] using success)
            exact sameLocal_setView_ne s.mem hne b0
      refine ⟨by rw [hready_eq]; exact hr0, hpend, ?_, ?_, ?_, ?_, ?_⟩
      · intro b hb; by_cases hbx : b = x.agent
        · exact ⟨x, hbx⟩
        · exact hdom b (by simpa [Function.update, hbx] using hb)
      · by_cases hx0 : x = .cta 0
        · subst hx0
          dsimp only [WhoG.agent] at atPC ⊢
          simp only [Fin.val_zero] at atPC ⊢
          rcases hcta0 with hready0 | ⟨k, hwait0⟩
          · rw [hready0] at atPC; cases atPC
            have hI0 := hIC 0; simp only [Fin.val_zero] at hI0; rw [hready0] at hI0
            have hnx := (stagesOf_good keep (.cta 0)).next (.cta .start) s.mem (inv_guard hI0)
            have hgrp : grpOf keep (.cta 0) (.cta .start) = some (⟨ctaAgent 0, readyWait 0, .noValue⟩, []) := by
              simp [grpOf, PC.cta?, cpcGroup, oneEvent]
            right; refine ⟨fun vs => .inr ((stagesOf keep (.cta 0)).cont (.cta .start) vs), ?_⟩
            show Function.update s.pc (ctaAgent 0)
              (((compiledGemmDroppedNotifyLaunch keep cfg w).program (ctaAgent (0 : Fin 2).val)).next (.inr (.cta .start)) s.mem).cursor
              (ctaAgent 0) = _
            simp only [Function.update_self, compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons,
              hnx, hgrp, fixedNext, Next.cursor]
          · rw [hwait0] at atPC; cases atPC
        · have hne : ctaAgent 0 ≠ x.agent := fun h => hx0 (WhoG.agent_inj (show x.agent = (WhoG.cta 0).agent from h.symm))
          simpa [Function.update, hne] using hcta0
      · intro y
        by_cases hyx : y = x
        · subst hyx
          simp only [Function.update_self]
          cases y with
          | prod r j =>
            dsimp only [WhoG.agent] at atPC success ⊢
            cases p with
            | inr _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd] at success
            | inl gpc => cases gpc with
              | counter =>
                simp only [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd, gemmProdDroppedNotifyProgram,
                  gemmProdProgram] at success ⊢
                simp only [gemmProdProgramMode] at success
                split_ifs at success with hg
                rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .counter s.mem hg]
                simp [Next.cursor, gProdCounterMode]
              | afterFirst =>
                simp only [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd, gemmProdDroppedNotifyProgram,
                  gemmProdProgram] at success ⊢
                simp only [gemmProdProgramMode] at success
                split_ifs at success with hg
                rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .afterFirst s.mem hg]; trivial
              | afterLast => simp [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd, gemmProdDroppedNotifyProgram, Next.cursor]
              | reset =>
                simp only [compiledGemmDroppedNotifyLaunch, whoG?_prod, liftGemmProd, gemmProdDroppedNotifyProgram,
                  gemmProdProgram] at success ⊢
                simp only [gemmProdProgramMode] at success
                split_ifs at success with hg
                rw [gemmProdProgramMode_next_of_guard keep Bool.false cfg r j .reset s.mem hg]; trivial
          | cta r =>
            dsimp only [WhoG.agent] at atPC success ⊢
            cases p with
            | inl _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons] at success
            | inr cpc =>
              have hI := hIC r; rw [atPC] at hI
              have hrunS : ((stagesOf keep (.cta r)).program.segment cpc).run s.mem = some mem := by
                simpa [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons] using success
              simp only [compiledGemmDroppedNotifyLaunch, whoG?_cta, liftGemmCons]
              cases hnx : (stagesOf keep (.cta r)).program.next cpc s.mem with
              | finish => trivial
              | emitGroup h1 t1 k1 =>
                obtain ⟨hg, rfl⟩ := (stagesOf_good keep (.cta r)).next_emit hnx
                refine ⟨cpc, hg, fun vs => ⟨(stagesOf keep (.cta r)).cont cpc vs, rfl, ?_⟩⟩
                exact inv_next keep (.cta r) cpc hI hrunS (by rw [hg]; rfl) vs
                  (by cases cpc with | cta cs => cases cs <;> simp [stagesOf, ctaStages, Stages.embed, Stages.cont, PC.cta?, cpcCont] | _ => simp [A2AConsumerGuards.Inv] at hI)
          | lane r t' =>
            dsimp only [WhoG.agent] at atPC success ⊢
            cases p with
            | inl _ => simp [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons] at success
            | inr cpc =>
              have hI := hIL r t'; rw [atPC] at hI
              have hrunS : ((stagesOf keep (.lane r t')).program.segment cpc).run s.mem = some mem := by
                simpa [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons] using success
              simp only [compiledGemmDroppedNotifyLaunch, whoG?_lane, liftGemmCons]
              cases hnx : (stagesOf keep (.lane r t')).program.next cpc s.mem with
              | finish => trivial
              | emitGroup h1 t1 k1 =>
                obtain ⟨hg, rfl⟩ := (stagesOf_good keep (.lane r t')).next_emit hnx
                refine ⟨cpc, hg, fun vs => ⟨(stagesOf keep (.lane r t')).cont cpc vs, rfl, ?_⟩⟩
                exact inv_next keep (.lane r t') cpc hI hrunS (by rw [hg]; rfl) vs
                  (by cases cpc with | lane i => simp [stagesOf, laneStages, Stages.embed, Stages.cont, PC.lane?] | _ => simp [A2AConsumerGuards.Inv] at hI)
        · have hne : y.agent ≠ x.agent := fun h => hyx (WhoG.agent_inj h)
          simp only [Function.update, hne, ↓reduceIte]
          have hwy := hwait y
          cases hpc : s.pc y.agent with
          | none => trivial
          | some cur =>
            rw [hpc] at hwy; cases cur with
            | ready _ => trivial
            | waiting h' t' k' =>
              cases y with
              | prod _ _ => exact hwy
              | cta r =>
                obtain ⟨p', hg', hk'⟩ := hwy
                exact ⟨p', hg', fun vs => let ⟨c', heq, hI'⟩ := hk' vs;
                  ⟨c', heq, (inv_memFree keep (.cta r) c').sameLocal (hloc_other _ hne) hI'⟩⟩
              | lane r t'' =>
                obtain ⟨p', hg', hk'⟩ := hwy
                exact ⟨p', hg', fun vs => let ⟨c', heq, hI'⟩ := hk' vs;
                  ⟨c', heq, (inv_memFree keep (.lane r t'') c').sameLocal (hloc_other _ hne) hI'⟩⟩
      · intro r
        by_cases hxr : ctaAgent r = x.agent
        · dsimp only; rw [hxr, Function.update_self]
          -- segment transitions either to `waiting` or `none`, never `ready`!
          cases hnx : ((compiledGemmDroppedNotifyLaunch keep cfg w).program x.agent).next p s.mem <;> trivial
        · simp only [Function.update, hxr, ↓reduceIte]
          have hrI := hIC r
          cases hpc : s.pc (ctaAgent r) with
          | none => trivial
          | some cur =>
            rw [hpc] at hrI; cases cur with
            | waiting _ _ _ => trivial
            | ready pc' => cases pc' with
              | inl _ => trivial
              | inr cpc' => exact (inv_memFree keep (.cta r) cpc').sameLocal (hloc_other _ hxr) hrI
      · intro r t'
        by_cases hxr : laneAgent r t' = x.agent
        · dsimp only; rw [hxr, Function.update_self]
          cases hnx : ((compiledGemmDroppedNotifyLaunch keep cfg w).program x.agent).next p s.mem <;> trivial
        · simp only [Function.update, hxr, ↓reduceIte]
          have hrI := hIL r t'
          cases hpc : s.pc (laneAgent r t') with
          | none => trivial
          | some cur =>
            rw [hpc] at hrI; cases cur with
            | waiting _ _ _ => trivial
            | ready pc' => cases pc' with
              | inl _ => trivial
              | inr cpc' => exact (inv_memFree keep (.lane r t') cpc').sameLocal (hloc_other _ hxr) hrI
    | @fire a h t k final vs atPC owned events =>
      obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; rfl)
      have hwx := hwait x; rw [atPC] at hwx
      -- Show `x ≠ .cta 0` (since `ctaAgent 0` is waiting on `readyWait 0` while `readyAddr 0 = 0`!)
      have hne0 : x ≠ .cta 0 := by
        rintro rfl
        dsimp only [WhoG.agent] at atPC
        simp only [Fin.val_zero] at atPC
        rcases hcta0 with hready0 | ⟨k0, hwait0⟩
        · rw [hready0] at atPC; cases atPC
        · rw [hwait0] at atPC; cases atPC
          cases events with | cons _ _ _ hfi _ =>
          cases hfi with | wait _ _ _ _ _ old hread hena =>
          change (s.mem.cell (readyAddr 0)).readAs .nat = some old at hread
          rw [hr0] at hread; cases hread
          simp [readyWait, Cmp.holds] at hena
      -- Show NO event in `h :: t` writes `readyAddr 0`, initiates a transfer, or alters `ctaAgent`/`laneAgent` locals
      have hnoReady : ∀ e ∈ h :: t, (∀ tr, e.event ≠ .initiate tr) ∧
          (∀ k' md, (k', readyAddr 0, md) ∈ e.event.accesses → k'.writes = Bool.false) ∧
          (∀ b, e.event = .bump b → b.counter ≠ .word (readyAddr 0)) := by
        intro e he
        cases x with
        | prod r j =>
          rcases hwx with ⟨rfl, rfl⟩
          simp only [List.mem_singleton] at he; subst he
          exact ⟨fun _ h => (by cases h),
            fun k' md hm => (by simp [gProdCounter, gProdCounterMode, SiteEvent.emission, SiteEvent.event, Event.accesses, counterAddr, readyAddr] at hm),
            fun _ h => (by cases h)⟩
        | cta r =>
          obtain ⟨p, hg, _⟩ := hwx
          have hge := (grpOfG_goodEmit keep (fun _ => Equiv.refl _) (.cta r) (.inr p) (by simpa [grpOfG, effKeep] using hg)).1 e he
          exact ⟨hge.1.1, fun k' md hm => (by
            cases hw : k'.writes
            · rfl
            · exfalso; have ⟨heq, _⟩ := (hge.1.2.2.2.2.1 0).1 k' md hm hw
              cases p with
              | cta cs => fin_cases r <;> cases cs <;> simp [grpOf, PC.cta?, cpcGroup, readyWait, entryW, exitW, perCta] at hg <;>
                (obtain ⟨rfl, rfl⟩ := hg; simp at he; subst he; cases keep <;> simp [ctaEntry, ctaExit] at heq)
              | _ => simp [grpOf, PC.cta?] at hg),
            (hge.1.2.2.2.2.1 0).2⟩
        | lane r t' =>
          obtain ⟨p, hg, _⟩ := hwx
          have hge := (grpOfG_goodEmit keep (fun _ => Equiv.refl _) (.lane r t') (.inr p) (by simpa [grpOfG, effKeep] using hg)).1 e he
          exact ⟨hge.1.1, fun k' md hm => (by
            cases hw : k'.writes
            · rfl
            · exfalso; have ⟨heq, _⟩ := (hge.1.2.2.2.2.1 0).1 k' md hm hw
              have hi : ∃ idx, p = .lane idx ∧ idx < 6 := by
                cases p with
                | lane idx =>
                  have : idx < 6 := by by_contra hge6; have : (k11Groups r t')[idx]? = none := List.getElem?_eq_none (by simp [k11Groups]; omega); simp [grpOf, PC.lane?, laneGroup, this] at hg
                  exact ⟨idx, rfl, this⟩
                | _ => simp [grpOf, PC.lane?] at hg
              obtain ⟨idx, rfl, hlt⟩ := hi; obtain ⟨k0, rfl⟩ : ∃ k0 : Fin 6, k0.val = idx := ⟨⟨idx, hlt⟩, rfl⟩
              fin_cases r <;> fin_cases t' <;> fin_cases k0 <;>
                simp [grpOf, PC.lane?, laneGroup, k11Groups, A2AConsumerRun.symmBarrier, perCta] at hg <;>
                (obtain ⟨rfl, rfl⟩ := hg; simp at he; rcases he with rfl | rfl <;> cases keep <;> simp [threadEntry, threadExit] at heq)),
            (hge.1.2.2.2.2.1 0).2⟩
      have hfg_pres : ∀ {m1 m2 : Machine} {xs : List Emission} {vs' : List (Option MemCell)},
          FireGroup (compiledGemmDroppedNotifyLaunch keep cfg w) x.agent m1 xs m2 vs' →
          m1.pending = [] →
          (∀ e ∈ xs, (∀ tr, e.event ≠ .initiate tr) ∧
            (∀ k' md, (k', readyAddr 0, md) ∈ e.event.accesses → k'.writes = Bool.false) ∧
            (∀ b, e.event = .bump b → b.counter ≠ .word (readyAddr 0))) →
          m2.pending = [] ∧ m2.mem.cell (readyAddr 0) = m1.mem.cell (readyAddr 0) ∧
          ∀ b, DistState.SameLocal b m1.mem m2.mem := by
        intro m1 m2 xs vs' fg
        induction fg with
        | nil _ => intro hp _; exact ⟨hp, rfl, fun b => sameLocal_refl b _⟩
        | @cons m1 _ m1' p1' _ _ _ _ _ _ _ hfi _ ih =>
          intro hp hall
          have h0 := hall _ List.mem_cons_self
          have hstep : p1' = [] ∧ m1'.cell (readyAddr 0) = m1.mem.cell (readyAddr 0) ∧ ∀ b, DistState.SameLocal b m1.mem m1' := by
            cases hfi with
            | load => exact ⟨hp, rfl, fun b => sameLocal_refl b _⟩
            | store _ p md val =>
              have hne : readyAddr 0 ≠ p := by rintro rfl; have := h0.2.1 .store md (by simp [Event.accesses]); cases this
              exact ⟨hp, w.read_other _ _ _ _ hne, fun b => w.local_frame _ _ _ b⟩
            | update _ p md f =>
              have hne : readyAddr 0 ≠ p := by rintro rfl; have := h0.2.1 .update md (by simp [Event.accesses]); cases this
              exact ⟨hp, w.read_other _ _ _ _ hne, fun b => w.local_frame _ _ _ b⟩
            | fence => exact ⟨hp, rfl, fun b => sameLocal_refl b _⟩
            | wait => exact ⟨hp, rfl, fun b => sameLocal_refl b _⟩
            | bump _ b old _ =>
              cases b with | mk cnt op amt md =>
              cases cnt with
              | word p =>
                have hne : readyAddr 0 ≠ p := fun heq => h0.2.2 ⟨.word p, op, amt, md⟩ rfl (by simp [heq])
                exact ⟨hp, by change (w.put _ p _).cell (readyAddr 0) = _; exact w.read_other _ _ _ _ hne,
                  fun c => by change DistState.SameLocal c _ (w.put _ p _); exact w.local_frame _ _ _ c⟩
              | rendezvous _ | phase _ _ | delivered _ =>
                exact ⟨hp, rfl, fun c => sameLocal_refl c _⟩
            | discardAdd _ p n md old _ =>
              have hne : readyAddr 0 ≠ p := fun heq => h0.2.2 ⟨.word p, .add, n, md⟩ rfl (by simp [heq])
              exact ⟨hp, w.read_other _ _ _ _ hne, fun b => w.local_frame _ _ _ b⟩
            | initiate _ tr _ => exact (h0.1 tr rfl).elim
          obtain ⟨hp', hc', hl'⟩ := ih hstep.1 (fun e he => hall e (List.mem_cons_of_mem _ he))
          exact ⟨hp', hc'.trans hstep.2.1, fun b => sameLocal_trans (hstep.2.2 b) (hl' b)⟩
      obtain ⟨hp', hc', hloc'⟩ := hfg_pres events hpend hnoReady
      refine ⟨by rw [hc']; exact hr0, hp', ?_, ?_, ?_, ?_, ?_⟩
      · intro b hb; by_cases hbx : b = x.agent
        · exact ⟨x, hbx⟩
        · exact hdom b (by simpa [Function.update, hbx] using hb)
      · have hne : ctaAgent 0 ≠ x.agent := fun h => hne0 (WhoG.agent_inj (show x.agent = (WhoG.cta 0).agent from h.symm))
        simpa [Function.update, hne] using hcta0
      · intro y
        by_cases hyx : y = x
        · subst hyx; simp [Function.update_self]
        · have hne : y.agent ≠ x.agent := fun h => hyx (WhoG.agent_inj h)
          simp only [Function.update, hne, ↓reduceIte]
          have hwy := hwait y
          cases hpc : s.pc y.agent with
          | none => trivial
          | some cur =>
            rw [hpc] at hwy; cases cur with
            | ready _ => trivial
            | waiting h' t' k' =>
              cases y with
              | prod _ _ => exact hwy
              | cta r =>
                obtain ⟨p', hg', hk'⟩ := hwy
                exact ⟨p', hg', fun vs => let ⟨c', heq, hI'⟩ := hk' vs;
                  ⟨c', heq, (inv_memFree keep (.cta r) c').sameLocal (hloc' _) hI'⟩⟩
              | lane r t'' =>
                obtain ⟨p', hg', hk'⟩ := hwy
                exact ⟨p', hg', fun vs => let ⟨c', heq, hI'⟩ := hk' vs;
                  ⟨c', heq, (inv_memFree keep (.lane r t'') c').sameLocal (hloc' _) hI'⟩⟩
      · intro r
        by_cases hxr : ctaAgent r = x.agent
        · have hxe : x = .cta r := WhoG.agent_inj hxr.symm; subst hxe
          obtain ⟨p', _, hk'⟩ := hwx
          obtain ⟨cpc, hkeq, hI'⟩ := hk' vs
          simp only [WhoG.agent, Function.update_self, hkeq]
          exact (inv_memFree keep (.cta r) cpc).sameLocal (hloc' _) hI'
        · simp only [Function.update, hxr, ↓reduceIte]
          have hrI := hIC r
          cases hpc : s.pc (ctaAgent r) with
          | none => trivial
          | some cur =>
            rw [hpc] at hrI; cases cur with
            | waiting _ _ _ => trivial
            | ready pc' => cases pc' with
              | inl _ => trivial
              | inr cpc' => exact (inv_memFree keep (.cta r) cpc').sameLocal (hloc' _) hrI
      · intro r t'
        by_cases hxr : laneAgent r t' = x.agent
        · have hxe : x = .lane r t' := WhoG.agent_inj hxr.symm; subst hxe
          obtain ⟨p', _, hk'⟩ := hwx
          obtain ⟨cpc, hkeq, hI'⟩ := hk' vs
          simp only [WhoG.agent, Function.update_self, hkeq]
          exact (inv_memFree keep (.lane r t') cpc).sameLocal (hloc' _) hI'
        · simp only [Function.update, hxr, ↓reduceIte]
          have hrI := hIL r t'
          cases hpc : s.pc (laneAgent r t') with
          | none => trivial
          | some cur =>
            rw [hpc] at hrI; cases cur with
            | waiting _ _ _ => trivial
            | ready pc' => cases pc' with
              | inl _ => trivial
              | inr cpc' => exact (inv_memFree keep (.lane r t') cpc').sameLocal (hloc' _) hrI
    | @deliver pre _ _ _ _ outstanding _ _ _ _ _ _ => rw [hpend] at outstanding; cases pre <;> cases outstanding
  have hinv_run : ∀ {s sched f}, Run (compiledGemmDroppedNotifyLaunch keep cfg w) s sched f →
      DropInv keep s → DropInv keep f := by
    intro s sched f r; induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (hinv_step hi st)
  have hno_complete : ∀ sched f,
      Run (compiledGemmDroppedNotifyLaunch keep cfg w)
        ((compiledGemmDroppedNotifyLaunch keep cfg w).initial init) sched f →
      ¬ Complete f := by
    intro sched f hrun hdone
    have hi := hinv_run hrun hinv_init
    rcases hi.2.2.2.1 with h | ⟨_, h⟩ <;> (rw [hdone.1] at h; cases h)
  refine ⟨fun ⟨sched, f, hrun, hdone, _⟩ => hno_complete sched f hrun hdone, fun hcan => ?_⟩
  obtain ⟨rest, g, hrun, hdone⟩ := hcan [] _ (.nil _)
  exact hno_complete rest g hrun hdone

/-! #### Negative Control 3: Pinned release-only `counter` (`SoundLaunch ∧ ¬ DRF`) -/

/-- Helper: `ctaAgent 0`'s Cut B segment (`.afterReady`) reads every `inAddr 0 i` (`i < 4`), proved
cleanly via `A2AConsumerPayload.cta_store` and `FootprintSound.reads_determine`. -/
private theorem cta0_cutB_reads_input (σ : DistState)
    (hI : Inv Bool.false (.cta 0) (.cta .afterReady) (σ.view (ctaAgent 0))) (i : Fin 4) :
    inAddr 0 i.val ∈ ((stagesOf Bool.false (.cta 0)).program.segment (.cta .afterReady)).reads σ := by
  by_contra hnot
  obtain ⟨σ', hrun⟩ := seg_run_some Bool.false (.cta 0) (.cta .afterReady) σ hI
  have hfs := (stagesOf_good Bool.false (.cta 0)).footprints (.cta .afterReady)
  let p := inAddr 0 i.val
  let σ1 := σ.putCell p (fp16Cell (fp16Val (σ.cell p) + 1))
  have hag : DistState.AgreesOn (((stagesOf Bool.false (.cta 0)).program.segment (.cta .afterReady)).reads σ) σ σ1 :=
    fun q hq => (DistState.cell_putCell_ne σ (fun heq => hnot (by dsimp only [p] at heq; rw [← heq]; exact hq)) _).symm
  have hloc : DistState.SameLocal (ctaAgent 0) σ σ1 := DistState.sameLocal_putCell _ _ _ _
  obtain ⟨_, _, hdet⟩ := hfs.reads_determine σ σ1 hag hloc
  obtain ⟨σ1', hrun1, hagW, _⟩ := hdet σ' hrun
  have hI1 : Inv Bool.false (.cta 0) (.cta .afterReady) (σ1.view (ctaAgent 0)) :=
    (inv_memFree Bool.false (.cta 0) (.cta .afterReady)).sameLocal hloc hI
  let peer : Fin 2 := ⟨i.val / 2, by omega⟩
  have hst0 := cta_store Bool.false 0 hI hrun peer
  have hst1 := cta_store Bool.false 0 hI1 hrun1 peer
  simp only [Fin.val_zero] at hst0 hst1
  have hsym_in_W : symAddr peer 0 ∈ ((stagesOf Bool.false (.cta 0)).program.segment (.cta .afterReady)).writes σ := by
    -- if not in writes, frame says `σ'.cell (symAddr peer 0) = σ.cell (symAddr peer 0)` even on `σ.putCell (symAddr peer 0) (.of .bool false)`!
    by_contra hnw
    set τ := σ.putCell (symAddr peer 0) (.of .bool Bool.false)
    have hagT : DistState.AgreesOn (((stagesOf Bool.false (.cta 0)).program.segment (.cta .afterReady)).reads σ) σ τ := by
      intro q hq
      have hf := (foot_ok Bool.false (.cta 0) (.cta .afterReady) hI σ).1 q hq
      simp only [footR, ctaR, Bool.and_eq_true, decide_eq_true_eq] at hf
      exact (DistState.cell_putCell_ne σ (fun heq => by rw [heq] at hf; simp [symAddr] at hf) _).symm
    have hlocT : DistState.SameLocal (ctaAgent 0) σ τ := DistState.sameLocal_putCell _ _ _ _
    obtain ⟨_, hwT, hdetT⟩ := hfs.reads_determine σ τ hagT hlocT
    obtain ⟨τ', hrunT, _, _⟩ := hdetT σ' hrun
    have hIT := (inv_memFree Bool.false (.cta 0) (.cta .afterReady)).sameLocal hlocT hI
    have hfr := hfs.frame τ τ' hrunT (symAddr peer 0) (by rw [hwT]; exact hnw)
    have hstT := cta_store Bool.false 0 hIT hrunT peer
    simp only [Fin.val_zero] at hstT
    rw [hstT, DistState.cell_putCell] at hfr; cases hfr
  have heq_sym := hagW (symAddr peer 0) hsym_in_W
  rw [hst0, hst1, topkCell_eq, topkCell_eq] at heq_sym
  have hreal := congrArg fp16Val heq_sym
  simp only [fp16Val_cell] at hreal
  have hv_in : ∀ (s : DistState) (k : Nat), (s.view (ctaAgent 0)).mem "input" k = s.cell (inAddr 0 k) :=
    fun _ _ => rfl
  simp only [hv_in] at hreal
  have hne_other : inAddr 0 (2 * peer.val) ≠ inAddr 0 (2 * peer.val + 1) := by simp [inAddr]
  have hi_cases : i.val = 2 * peer.val ∨ i.val = 2 * peer.val + 1 := by simp [peer]; omega
  rcases hi_cases with h0 | h1
  · have hp0 : p = inAddr 0 (2 * peer.val) := by simp [p, h0]
    have hc0 : σ1.cell (inAddr 0 (2 * peer.val)) = fp16Cell (fp16Val (σ.cell p) + 1) := by rw [← hp0]; exact DistState.cell_putCell ..
    have hc1 : σ1.cell (inAddr 0 (2 * peer.val + 1)) = σ.cell (inAddr 0 (2 * peer.val + 1)) :=
      DistState.cell_putCell_ne σ (by rw [hp0]; exact hne_other.symm) _
    rw [hc0, hc1, fp16Val_cell, hp0] at hreal; linarith
  · have hp1 : p = inAddr 0 (2 * peer.val + 1) := by simp [p, h1]
    have hc1 : σ1.cell (inAddr 0 (2 * peer.val + 1)) = fp16Cell (fp16Val (σ.cell p) + 1) := by rw [← hp1]; exact DistState.cell_putCell ..
    have hc0 : σ1.cell (inAddr 0 (2 * peer.val)) = σ.cell (inAddr 0 (2 * peer.val)) :=
      DistState.cell_putCell_ne σ (by rw [hp1]; exact hne_other) _
    rw [hc0, hc1, fp16Val_cell, hp1] at hreal; linarith

/-- **Load-bearing negative control 3 (pinned release-only `counter`, `moe_reduce_rs.py:243`):**
executing the compiled pinned release-only body `d4GemmProdRelOnlyBody cfg` (`semantic="release"`,
`scope="gpu"` on `counter`) violates `DRF` via an explicit 9-step rank-0 execution exhibiting a
`DataRace` between producer `(0, 0)`'s plain `input` store and consumer `ctaAgent 0`'s plain
`input` load (no `HB` edge leaves `{0, 1}` because `gemmProd 0 1`'s release-only counter RMW does
not acquire). Paired with `compiledGemm_release_only_counter_sound`, this gives `SoundLaunch ∧ ¬ DRF`. -/
theorem compiledGemm_release_only_counter_not_drf (cfg : D4GemmConfig)
    (bp : Fin 2 → Fin 2 ≃ Fin 2) (rs : Fin 2 → Fin 2 → Bool) (exp : Fin 2 → Fin 2 → Nat)
    (w : CellWrites) {init : DistState}
    (hv : CompiledGemmValidInit Bool.false cfg bp rs exp init) :
    ¬ DRF (compiledGemmRelOnlyLaunch cfg w) init := by
  let L := compiledGemmRelOnlyLaunch cfg w
  let s0 := L.initial init
  have hpid0 : (init.view (gemmProd 0 0)).pids 0 = 0 := rfl
  have hpid1 : (init.view (gemmProd 0 1)).pids 0 = 1 := rfl
  have hnoIn0 : ∀ q, ¬ InFlight ([] : Trace) q := fun _ ⟨_, hp, _⟩ => by simp [Transfer.pending] at hp
  -- Step 1: gemmProd 0 0 runs Cut 0 (writes inAddr 0 (2*(bp 0 0)) and +1)
  obtain ⟨m1, hrun1, hR1, hW1, hgd1, hloc1, _, _, _, hfr1, hready1⟩ :=
    compiledProd_cut0_exec Bool.false Bool.true cfg bp rs exp 0 0 init init hv hpid0 (fun _ _ => rfl) rfl
  have hpc0_0 : s0.pc (gemmProd 0 0) = some (.ready (.inl .counter)) := by
    simp [s0, L, compiledGemmRelOnlyLaunch, Launch.initial, compiledGemmLaunchMode, whoG?_prod, startOfG]
  have hnx1 : (L.program (gemmProd 0 0)).next (.inl .counter) init =
      .emitGroup ((gProdCounterRelOnly 0).head.emission (gemmProd 0 0)) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)) := by
    simp only [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
    rw [gemmProdProgramMode_next_of_guard Bool.false Bool.true cfg 0 0 .counter init hready1]; rfl
  let o0 := Occurrence.segment (gemmProd 0 0)
    (((L.program (gemmProd 0 0)).segment (.inl .counter)).reads init)
    (((L.program (gemmProd 0 0)).segment (.inl .counter)).writes init)
  let s1 : Config CompiledGemmPC :=
    { mem := m1, history := [o0], pending := [],
      pc := Function.update s0.pc (gemmProd 0 0) (some (.waiting ((gProdCounterRelOnly 0).head.emission (gemmProd 0 0)) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) }
  have hst1 : step L s0 (.agent (gemmProd 0 0)) s1 := by
    have h := step.segment (l := L) (s := s0) hpc0_0 rfl
      (by simp [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgramMode])
      (fun q hq => ⟨by
        simp only [s0, Launch.initial, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, Set.mem_union] at hq
        rcases hq with hq | hq
        · have hsp := (hR1 hq).2; rcases q with ⟨sp, rg, off⟩; simp only at hsp; subst hsp
          exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 0 rg off
        · rw [hW1] at hq; rcases hq with rfl | rfl <;> exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 0 "input" _,
        hnoIn0 q⟩)
      (by simpa [s0, Launch.initial, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrun1)
    simpa [s0, s1, Launch.initial, hnx1, Next.cursor, o0] using h
  -- Step 2: gemmProd 0 0 fires counter release-only RMW (old = 0 -> writes 1)
  have hcnt1 : m1.cell (counterAddr 0) = .of .nat 0 := by
    rw [hfr1 (counterAddr 0) (by simp [counterAddr, inAddr]) (by simp [counterAddr, inAddr])]
    exact hv.2.2.2.2.1 0
  let e1 := (gProdCounterRelOnly 0).head.emission (gemmProd 0 0)
  let m2 := w.put m1 (counterAddr 0) (.of .nat 1)
  have hfi1 : Fire L s1.toMachine e1 m2 [] (some (.of .nat 0)) := by
    have := Fire.update (l := L) (s := s1.toMachine) (gemmProd 0 0) (counterAddr 0) (.atomic .gpu .release)
      (AtomicOp.add .nat 1).apply
    simpa [e1, gProdCounterRelOnly, SiteEvent.emission, AtomicOp.toValue, AtomicOp.apply,
      s1, hcnt1, m2, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode] using this
  have hfg1 : FireGroup L (gemmProd 0 0) s1.toMachine [e1]
      ⟨m2, [o0, Occurrence.issued (gemmProd 0 0) e1], []⟩ [some (.of .nat 0)] :=
    FireGroup.cons (fun k p md hm => by
        simp only [e1, gProdCounterRelOnly, SiteEvent.emission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨_, rfl, _⟩ := hm; exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 0 "counter" 0)
      (fun _ q _ _ => by simp [s1, Config.toMachine, Machine.trace, o0, Occurrence.event?]; exact hnoIn0 q)
      (by simp [PendingFence, s1, Config.toMachine]) hfi1 (FireGroup.nil _)
  let s2 : Config CompiledGemmPC :=
    { mem := m2, history := [o0, Occurrence.issued (gemmProd 0 0) e1], pending := [],
      pc := Function.update s1.pc (gemmProd 0 0) (some (.ready (.inl .afterFirst))) }
  have hst2 : step L s1 (.agent (gemmProd 0 0)) s2 := by
    have h := step.fire (l := L) (s := s1)
      (k := fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst))
      (by simp [s1, e1, Function.update_self]) (fun e he => by simp at he; subst he; exact within_refl _) hfg1
    simpa [s2] using h
  -- Step 3: gemmProd 0 1 runs Cut 0
  have hloc_01 : DistState.SameLocal (gemmProd 0 1) init m2 :=
    sameLocal_trans (hloc1 (gemmProd 0 1) (by decide)) (w.local_frame m1 _ _ (gemmProd 0 1))
  have hpid1_2 : (m2.view (gemmProd 0 1)).pids 0 = 1 := by
    have := congrArg BlockState.pids hloc_01; simpa using (congrFun this 0).symm.trans hpid1
  have hund1_2 : (m2.view (gemmProd 0 1)).undef = (init.view (gemmProd 0 1)).undef := by
    have := congrArg BlockState.undef hloc_01; simpa using this.symm
  have hin2 : ∀ q, IsGemmInputAddr q → m2.cell q = init.cell q := fun q hqi => by
    have hnw := isGemmInput_not_written hqi
    rw [w.read_other _ _ _ _ (fun h => hnw (by rw [h]; exact Or.inr (Or.inr (Or.inl rfl)))),
        hfr1 q (fun h => hnw (by rw [h]; exact Or.inl rfl)) (fun h => hnw (by rw [h]; exact Or.inl rfl))]
  obtain ⟨m3, hrun3, hR3, hW3, hgd3, hloc3, _, _, _, hfr3, hready3⟩ :=
    compiledProd_cut0_exec Bool.false Bool.true cfg bp rs exp 0 1 init m2 hv hpid1_2 hin2 hund1_2
  have hpc2_1 : s2.pc (gemmProd 0 1) = some (.ready (.inl .counter)) := by
    have hne : gemmProd 0 1 ≠ gemmProd 0 0 := by decide
    simp [s2, s1, s0, L, compiledGemmRelOnlyLaunch, Launch.initial, compiledGemmLaunchMode, Function.update, hne, whoG?_prod, startOfG]
  have hnx3 : (L.program (gemmProd 0 1)).next (.inl .counter) m2 =
      .emitGroup ((gProdCounterRelOnly 0).head.emission (gemmProd 0 1)) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)) := by
    simp only [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
    rw [gemmProdProgramMode_next_of_guard Bool.false Bool.true cfg 0 1 .counter m2 hready3]; rfl
  let o2 := Occurrence.segment (gemmProd 0 1)
    (((L.program (gemmProd 0 1)).segment (.inl .counter)).reads m2)
    (((L.program (gemmProd 0 1)).segment (.inl .counter)).writes m2)
  have hnoIn2 : ∀ q, ¬ InFlight s2.trace q := not_inFlight_of_noInit (by
    intro x hx a t hev; simp only [s2, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;> simp [o0, e1, gProdCounterRelOnly, SiteEvent.emission, Occurrence.event?] at hev)
  let s3 : Config CompiledGemmPC :=
    { mem := m3, history := [o0, Occurrence.issued (gemmProd 0 0) e1, o2], pending := [],
      pc := Function.update s2.pc (gemmProd 0 1) (some (.waiting ((gProdCounterRelOnly 0).head.emission (gemmProd 0 1)) []
        (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))) }
  have hst3 : step L s2 (.agent (gemmProd 0 1)) s3 := by
    have h := step.segment (l := L) (s := s2) hpc2_1 rfl
      (by simp [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgramMode])
      (fun q hq => ⟨by
        simp only [s2, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, Set.mem_union] at hq
        rcases hq with hq | hq
        · have hsp := (hR3 hq).2; rcases q with ⟨sp, rg, off⟩; simp only at hsp; subst hsp
          exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 1 rg off
        · rw [hW3] at hq; rcases hq with rfl | rfl <;> exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 1 "input" _,
        hnoIn2 q⟩)
      (by simpa [s2, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrun3)
    simpa [s2, s3, hnx3, Next.cursor, o2] using h
  -- Step 4: gemmProd 0 1 fires counter release-only RMW (old = 1 -> writes 2, resumes to .afterLast)
  have hcnt3 : m3.cell (counterAddr 0) = .of .nat 1 := by
    rw [hfr3 (counterAddr 0) (by simp [counterAddr, inAddr]) (by simp [counterAddr, inAddr])]
    exact w.read_same m1 (counterAddr 0) (.of .nat 1)
  let e3 := (gProdCounterRelOnly 0).head.emission (gemmProd 0 1)
  let m4 := w.put m3 (counterAddr 0) (.of .nat 2)
  have hfi3 : Fire L s3.toMachine e3 m4 [] (some (.of .nat 1)) := by
    have := Fire.update (l := L) (s := s3.toMachine) (gemmProd 0 1) (counterAddr 0) (.atomic .gpu .release)
      (AtomicOp.add .nat 1).apply
    simpa [e3, gProdCounterRelOnly, SiteEvent.emission, AtomicOp.toValue, AtomicOp.apply,
      s3, hcnt3, m4, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode] using this
  have hnoIn3 : ∀ q, ¬ InFlight s3.trace q := not_inFlight_of_noInit (by
    intro x hx a t hev; simp only [s3, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl <;> simp [o0, o2, e1, gProdCounterRelOnly, SiteEvent.emission, Occurrence.event?] at hev)
  have hfg3 : FireGroup L (gemmProd 0 1) s3.toMachine [e3]
      ⟨m4, [o0, Occurrence.issued (gemmProd 0 0) e1, o2, Occurrence.issued (gemmProd 0 1) e3], []⟩ [some (.of .nat 1)] :=
    FireGroup.cons (fun k p md hm => by
        simp only [e3, gProdCounterRelOnly, SiteEvent.emission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨_, rfl, _⟩ := hm; exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 1 "counter" 0)
      (fun _ q _ _ => hnoIn3 q) (by simp [PendingFence, s3, Config.toMachine]) hfi3 (FireGroup.nil _)
  let s4 : Config CompiledGemmPC :=
    { mem := m4, history := [o0, Occurrence.issued (gemmProd 0 0) e1, o2, Occurrence.issued (gemmProd 0 1) e3], pending := [],
      pc := Function.update s3.pc (gemmProd 0 1) (some (.ready (.inl .afterLast))) }
  have hst4 : step L s3 (.agent (gemmProd 0 1)) s4 := by
    have h := step.fire (l := L) (s := s3)
      (k := fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst))
      (by simp [s3, e3, Function.update_self]) (fun e he => by simp at he; subst he; exact within_refl _) hfg3
    simpa [s4] using h
  -- Step 5: gemmProd 0 1 runs Cut 1b (.afterLast)
  have hgd4 : GemmProdGuard (m4.view (gemmProd 0 1)) :=
    (gemmProdGuard_of_sameLocal (w.local_frame m3 _ _ (gemmProd 0 1))).mp hgd3
  obtain ⟨m5, hrun5, hR5, hW5, _, hloc5, _, hfr5⟩ :=
    compiledProd_cut1_last_exec Bool.false Bool.true cfg 0 1 m4 hgd4
  have hnx5 : (L.program (gemmProd 0 1)).next (.inl .afterLast) m4 =
      .emitGroup ((gProdReady Bool.false 0).head.emission (gemmProd 0 1)) [] (fun _ => .inl .reset) := by
    simp only [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd]
    rw [gemmProdProgramMode_next_of_guard Bool.false Bool.true cfg 0 1 .afterLast m4 hgd4]; rfl
  let o4 := Occurrence.segment (gemmProd 0 1)
    (((L.program (gemmProd 0 1)).segment (.inl .afterLast)).reads m4)
    (((L.program (gemmProd 0 1)).segment (.inl .afterLast)).writes m4)
  let s5 : Config CompiledGemmPC :=
    { mem := m5, history := [o0, Occurrence.issued (gemmProd 0 0) e1, o2, Occurrence.issued (gemmProd 0 1) e3, o4], pending := [],
      pc := Function.update s4.pc (gemmProd 0 1) (some (.waiting ((gProdReady Bool.false 0).head.emission (gemmProd 0 1)) [] (fun _ => .inl .reset))) }
  have hst5 : step L s4 (.agent (gemmProd 0 1)) s5 := by
    have h := step.segment (l := L) (s := s4) (a := gemmProd 0 1) (pc := .inl .afterLast) (mem := m5)
      (by simp [s4, Function.update_self]) rfl
      (by simp [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, gemmProdProgramMode])
      (fun q hq => by simp [s4, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hR5, hW5] at hq)
      (by simpa [s4, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd] using hrun5)
    simpa [s4, s5, hnx5, Next.cursor, o4] using h
  -- Step 6: gemmProd 0 1 fires ready release store (writes readyAddr 0 = 1)
  let e5 := (gProdReady Bool.false 0).head.emission (gemmProd 0 1)
  let m6 := w.put m5 (readyAddr 0) (.of .nat 1)
  have hfi5 : Fire L s5.toMachine e5 m6 [] none := by
    have := Fire.store (l := L) (s := s5.toMachine) (gemmProd 0 1) (readyAddr 0) (.atomic .gpu .release) (.of .nat 1)
    simpa [e5, gProdReady, SiteEvent.emission, s5, m6, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode] using this
  have hnoIn5 : ∀ q, ¬ InFlight s5.trace q := not_inFlight_of_noInit (by
    intro x hx a t hev; simp only [s5, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;> simp [o0, o2, o4, e1, e3, gProdCounterRelOnly, SiteEvent.emission, Occurrence.event?] at hev)
  have hfg5 : FireGroup L (gemmProd 0 1) s5.toMachine [e5]
      ⟨m6, [o0, Occurrence.issued (gemmProd 0 0) e1, o2, Occurrence.issued (gemmProd 0 1) e3, o4, Occurrence.issued (gemmProd 0 1) e5], []⟩ [none] :=
    FireGroup.cons (fun k p md hm => by
        simp only [e5, gProdReady, SiteEvent.emission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨_, rfl, _⟩ := hm; exact gemmProd_accessible_ownRank Bool.false Bool.true cfg w 0 1 "ready" 0)
      (fun _ q _ _ => hnoIn5 q) (by simp [PendingFence, s5, Config.toMachine]) hfi5 (FireGroup.nil _)
  let s6 : Config CompiledGemmPC :=
    { mem := m6, history := [o0, Occurrence.issued (gemmProd 0 0) e1, o2, Occurrence.issued (gemmProd 0 1) e3, o4, Occurrence.issued (gemmProd 0 1) e5], pending := [],
      pc := Function.update s5.pc (gemmProd 0 1) (some (.ready (.inl .reset))) }
  have hst6 : step L s5 (.agent (gemmProd 0 1)) s6 := by
    have h := step.fire (l := L) (s := s5)
      (k := fun _ => .inl .reset)
      (by simp [s5, e5, Function.update_self]) (fun e he => by simp at he; subst he; exact within_refl _) hfg5
    simpa [s6] using h
  -- Step 7: ctaAgent 0 runs Cut A (.start)
  have hloc_cta6 : DistState.SameLocal (ctaAgent 0) init m6 :=
    sameLocal_trans (hloc1 (ctaAgent 0) (by intro h; cases h))
      (sameLocal_trans (w.local_frame m1 _ _ (ctaAgent 0))
        (sameLocal_trans (hloc3 (ctaAgent 0) (by intro h; cases h))
          (sameLocal_trans (w.local_frame m3 _ _ (ctaAgent 0))
            (sameLocal_trans (hloc5 (ctaAgent 0) (by intro h; cases h))
              (w.local_frame m5 _ _ (ctaAgent 0))))))
  have hIcta6 : Inv Bool.false (.cta 0) (.cta .start) (m6.view (ctaAgent 0)) :=
    (inv_memFree Bool.false (.cta 0) (.cta .start)).sameLocal hloc_cta6 (hv.2.1 0)
  obtain ⟨m7, hrun7⟩ := seg_run_some Bool.false (.cta 0) (.cta .start) m6 hIcta6
  have hw_cta0 : whoG? (ctaAgent 0) = some (.cta 0) := whoG?_cta 0
  have hpc6_cta : s6.pc (ctaAgent 0) = some (.ready (.inr (.cta .start))) := by
    have hn0 : ctaAgent 0 ≠ gemmProd 0 0 := by intro h; cases h
    have hn1 : ctaAgent 0 ≠ gemmProd 0 1 := by intro h; cases h
    simp [s6, s5, s4, s3, s2, s1, s0, L, compiledGemmRelOnlyLaunch, Launch.initial, compiledGemmLaunchMode, Function.update, hn0, hn1, hw_cta0, startOfG]
  have hnx7 : (L.program (ctaAgent 0)).next (.inr (.cta .start)) m6 =
      .emitGroup ⟨ctaAgent 0, readyWait 0, .noValue⟩ [] (fun vs => .inr ((stagesOf Bool.false (.cta 0)).cont (.cta .start) vs)) := by
    simp only [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep, Bool.false_and]
    rw [(stagesOf_good Bool.false (.cta 0)).next (.cta .start) m6 (inv_guard hIcta6)]
    simp [grpOf, PC.cta?, cpcGroup, oneEvent, fixedNext]
  have hfoot7 := foot_ok Bool.false (.cta 0) (.cta .start) hIcta6 m6
  let o6 := Occurrence.segment (ctaAgent 0)
    (((L.program (ctaAgent 0)).segment (.inr (.cta .start))).reads m6)
    (((L.program (ctaAgent 0)).segment (.inr (.cta .start))).writes m6)
  let s7 : Config CompiledGemmPC :=
    { mem := m7, history := s6.history ++ [o6], pending := [],
      pc := Function.update s6.pc (ctaAgent 0) (some (.waiting ⟨ctaAgent 0, readyWait 0, .noValue⟩ []
        (fun vs => .inr ((stagesOf Bool.false (.cta 0)).cont (.cta .start) vs)))) }
  have hst7 : step L s6 (.agent (ctaAgent 0)) s7 := by
    have h := step.segment (l := L) (s := s6) hpc6_cta rfl
      (by simp [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep]; rfl)
      (fun q hq => by
        simp only [s6, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep, Bool.false_and, Set.mem_union] at hq
        rcases hq with hq | hq
        · have := hfoot7.1 q hq; simp [footR] at this
        · have := hfoot7.2 q hq; simp [footW] at this)
      (by simpa [s6, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep] using hrun7)
    simpa [s6, s7, hnx7, Next.cursor, o6] using h
  -- Step 8: ctaAgent 0 fires readyWait 0 (reads readyAddr 0 = 1 == 1 -> resumes to .afterReady)
  have hfr7 : ∀ q, m7.cell q = m6.cell q := fun q =>
    ((stagesOf_good Bool.false (.cta 0)).footprints (.cta .start)).frame m6 m7 hrun7 q
      (fun hw => by have := hfoot7.2 q hw; simp [footW] at this)
  have hrdy7 : m7.cell (readyAddr 0) = .of .nat 1 := by rw [hfr7]; exact w.read_same m5 (readyAddr 0) (.of .nat 1)
  let e7 : Emission := ⟨ctaAgent 0, readyWait 0, .noValue⟩
  have hfi7 : Fire L s7.toMachine e7 m7 [] (some (.of .nat 1)) :=
    Fire.wait (l := L) (s := s7.toMachine) (ctaAgent 0) (.word (readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1
      (by show (m7.cell (readyAddr 0)).readAs .nat = some 1; rw [hrdy7]; rfl) rfl
  have hnoIn7 : ∀ q, ¬ InFlight s7.trace q := not_inFlight_of_noInit (by
    intro x hx a t hev; simp only [s7, s6, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with (rfl | rfl | rfl | rfl | rfl | rfl) | rfl <;>
      simp [o0, o2, o4, o6, e1, e3, e5, gProdCounterRelOnly, gProdReady, SiteEvent.emission, Occurrence.event?] at hev)
  have hfg7 : FireGroup L (ctaAgent 0) s7.toMachine [e7]
      ⟨m7, s7.history ++ [Occurrence.issued (ctaAgent 0) e7], []⟩ [some (.of .nat 1)] :=
    FireGroup.cons (fun k p md hm => by
        simp only [e7, readyWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨_, rfl, _⟩ := hm; exact ⟨by simp [Accessible, readyAddr], Or.inl rfl⟩)
      (fun _ q _ _ => hnoIn7 q) (by simp [PendingFence, s7, Config.toMachine]) hfi7 (FireGroup.nil _)
  let s8 : Config CompiledGemmPC :=
    { mem := m7, history := s7.history ++ [Occurrence.issued (ctaAgent 0) e7], pending := [],
      pc := Function.update s7.pc (ctaAgent 0) (some (.ready (.inr (.cta .afterReady)))) }
  have hst8 : step L s7 (.agent (ctaAgent 0)) s8 := by
    have h := step.fire (l := L) (s := s7)
      (k := fun vs => .inr ((stagesOf Bool.false (.cta 0)).cont (.cta .start) vs))
      (by simp [s7, e7, Function.update_self])
      (fun e he => by simp at he; subst he; exact within_refl _) hfg7
    simpa [s8, stagesOf, ctaStages, Stages.embed, Stages.cont, PC.cta?, cpcCont] using h
  -- Step 9: ctaAgent 0 runs Cut B (.afterReady) reading inAddr 0 (2*(bp 0 0))!
  have hIcta8 : Inv Bool.false (.cta 0) (.cta .afterReady) (m7.view (ctaAgent 0)) :=
    inv_next Bool.false (.cta 0) (.cta .start) hIcta6 hrun7 rfl [some (.of .nat 1)]
      (by simp [stagesOf, ctaStages, Stages.embed, Stages.cont, PC.cta?, cpcCont])
  obtain ⟨m9, hrun9⟩ := seg_run_some Bool.false (.cta 0) (.cta .afterReady) m7 hIcta8
  have hnoIn8 : ∀ q, ¬ InFlight s8.trace q := not_inFlight_of_noInit (by
    intro x hx a t hev; simp only [s8, s7, s6, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with ((rfl | rfl | rfl | rfl | rfl | rfl) | rfl) | rfl <;>
      simp [o0, o2, o4, o6, e1, e3, e5, e7, gProdCounterRelOnly, gProdReady, SiteEvent.emission, readyWait, Occurrence.event?] at hev)
  let o8 := Occurrence.segment (ctaAgent 0)
    (((L.program (ctaAgent 0)).segment (.inr (.cta .afterReady))).reads m7)
    (((L.program (ctaAgent 0)).segment (.inr (.cta .afterReady))).writes m7)
  let s9 : Config CompiledGemmPC :=
    { mem := m9, history := s8.history ++ [o8], pending := [],
      pc := Function.update s8.pc (ctaAgent 0) (((L.program (ctaAgent 0)).next (.inr (.cta .afterReady)) m7).cursor) }
  have hst9 : step L s8 (.agent (ctaAgent 0)) s9 := by
    have h := step.segment (l := L) (s := s8) (a := ctaAgent 0) (pc := .inr (.cta .afterReady)) (mem := m9)
      (by simp [s8, Function.update_self]) rfl
      (by simp [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep]; rfl)
      (fun q hq => by
        refine ⟨?_, hnoIn8 q⟩
        have hacc := A2AConsumerProgress.seg_access Bool.false w (.cta 0) (.cta .afterReady)
          { mem := m7, history := [], pending := [], pc := fun _ => none } hIcta8 (fun _ h => by cases h) q
          (by simpa [s8, launch_program_cta, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep] using hq)
        exact hacc.1)
      (by simpa [s8, L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep] using hrun9)
    simpa [s8, s9, o8] using h
  have hrun9_all : Run L s0
      [.agent (gemmProd 0 0), .agent (gemmProd 0 0), .agent (gemmProd 0 1), .agent (gemmProd 0 1),
       .agent (gemmProd 0 1), .agent (gemmProd 0 1), .agent (ctaAgent 0), .agent (ctaAgent 0), .agent (ctaAgent 0)] s9 :=
    .cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5 (.cons hst6 (.cons hst7 (.cons hst8 (.cons hst9 (.nil _)))))))))
  -- Now prove `DataRace L s9.history` between index 0 (`o0`) and index 8 (`o8`) on `p := inAddr 0 (2 * (bp 0 0).val)`!
  intro hdrf
  have hnoRace := hdrf _ s9 hrun9_all
  let p := inAddr 0 (2 * (bp 0 0).val)
  have hhist9 : s9.history = [o0, Occurrence.issued (gemmProd 0 0) e1, o2,
      Occurrence.issued (gemmProd 0 1) e3, o4, Occurrence.issued (gemmProd 0 1) e5, o6,
      Occurrence.issued (ctaAgent 0) e7, o8] := rfl
  have hnoEdgeOut : ∀ a b, a ≤ 1 → 2 ≤ b → ¬ DirectHB L s9.history p a b := by
    intro a b ha hb ⟨xa, xb, hxa, hxb, _, hkind⟩
    have hxa_cases : (a = 0 ∧ xa = o0) ∨ (a = 1 ∧ xa = Occurrence.issued (gemmProd 0 0) e1) := by
      rw [hhist9] at hxa; interval_cases a <;> simp at hxa <;> [exact Or.inl ⟨rfl, hxa.symm⟩; exact Or.inr ⟨rfl, hxa.symm⟩]
    have hxb_cases :
        ((b = 2 ∧ xb = o2) ∨ (b = 3 ∧ xb = Occurrence.issued (gemmProd 0 1) e3) ∨ (b = 4 ∧ xb = o4)) ∨
        (((b = 5 ∧ xb = Occurrence.issued (gemmProd 0 1) e5) ∨ (b = 6 ∧ xb = o6)) ∨
         ((b = 7 ∧ xb = Occurrence.issued (ctaAgent 0) e7) ∨ (b = 8 ∧ xb = o8))) := by
      have hblt : b < 9 := by have := (List.getElem?_eq_some_iff.mp hxb).1; rw [hhist9] at this; exact this
      rw [hhist9] at hxb
      interval_cases b <;> simp at hxb
      · exact Or.inl (Or.inl ⟨rfl, hxb.symm⟩)
      · exact Or.inl (Or.inr (Or.inl ⟨rfl, hxb.symm⟩))
      · exact Or.inl (Or.inr (Or.inr ⟨rfl, hxb.symm⟩))
      · exact Or.inr (Or.inl (Or.inl ⟨rfl, hxb.symm⟩))
      · exact Or.inr (Or.inl (Or.inr ⟨rfl, hxb.symm⟩))
      · exact Or.inr (Or.inr (Or.inl ⟨rfl, hxb.symm⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨rfl, hxb.symm⟩))
    rcases hkind with ⟨ag, hpa, hpb⟩ | hround | ⟨_, _, _, hd⟩ | ⟨aeA, aeB, c, m, heA, heB, _, _, hsync⟩ | hcnt | hbar | hq
    · -- program order: `a ∈ {0, 1}` has `program? = gemmProd 0 0`, while `b ∈ 2..8` has `gemmProd 0 1` or `ctaAgent 0`!
      have hpa0 : ag = gemmProd 0 0 := by
        rcases hxa_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> (simp [o0, Occurrence.program?] at hpa; exact hpa.symm)
      subst hpa0
      rcases hxb_cases with (⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩) | ((⟨_, rfl⟩ | ⟨_, rfl⟩) | (⟨_, rfl⟩ | ⟨_, rfl⟩)) <;>
        simp [o2, o4, o6, o8, Occurrence.program?, gemmProd, ctaAgent] at hpb
    · -- RoundEdge: `a ∈ {0, 1}` is never a `.bump`
      obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
      rw [hxa] at hsrc
      rcases hxa_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [o0, e1, gProdCounterRelOnly, SiteEvent.emission, Occurrence.event?] at hsrc
    · -- initiate -> delivered: `b ∈ 2..8` is never `.delivered`
      rcases hxb_cases with (⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩) | ((⟨_, rfl⟩ | ⟨_, rfl⟩) | (⟨_, rfl⟩ | ⟨_, rfl⟩)) <;>
        simp [o2, o4, o6, o8] at hd
    · -- SyncEdge: `a = 1` releases `counterAddr 0`; NO occurrence in `2..8` acquires `counterAddr 0`!
      rcases hxa_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩
      · simp [o0, Occurrence.event?] at heA
      · simp only [Occurrence.event?, Option.some.injEq] at heA; subst heA
        obtain ⟨c', m1, m2, hrel1, hacq2, hpairs⟩ := hsync
        simp only [e1, gProdCounterRelOnly, SiteEvent.emission, Event.releaseOf?, AccessKind.writes, Option.some.injEq, Prod.mk.injEq] at hrel1
        obtain ⟨rfl, rfl⟩ := hrel1
        rcases hxb_cases with (⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩) | ((⟨_, rfl⟩ | ⟨_, rfl⟩) | (⟨_, rfl⟩ | ⟨_, rfl⟩))
        · simp [o2, Occurrence.event?] at heB
        · simp only [Occurrence.event?, Option.some.injEq] at heB; subst heB
          simp only [e3, gProdCounterRelOnly, SiteEvent.emission, Event.acquireOf?, AccessKind.reads, Option.some.injEq, Prod.mk.injEq] at hacq2
          obtain ⟨_, rfl⟩ := hacq2
          -- THE BUG: `e3` has `.atomic .gpu .release`, whose `.acquires = false`!
          simp [Mode.Pairs, MemOrder.acquires] at hpairs
        · simp [o4, Occurrence.event?] at heB
        · simp only [Occurrence.event?, Option.some.injEq] at heB; subst heB
          simp [e5, gProdReady, SiteEvent.emission, Event.acquireOf?, AccessKind.reads] at hacq2
        · simp [o6, Occurrence.event?] at heB
        · simp only [Occurrence.event?, Option.some.injEq] at heB; subst heB
          simp [e7, readyWait, Event.acquireOf?, counterAddr, readyAddr] at hacq2
        · simp [o8, Occurrence.event?] at heB
    · -- CountingEdge: `a ∈ {0, 1}` is never a `.bump`
      obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcnt
      rw [hxa] at hsrc
      rcases hxa_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩
      · simp [o0, Occurrence.event?] at hsrc
      · simp only [Option.bind_eq_bind, Option.bind_some, Occurrence.event?, Option.some.injEq] at hsrc
        obtain ⟨_, rfl⟩ := Prod.mk.inj hsrc
        simp [e1, gProdCounterRelOnly, SiteEvent.emission, Event.bump?] at hbump
    · -- BarrierCompletionEdge: `a ∈ {0, 1}` is never `.delivered`
      obtain ⟨_, _, _, hd⟩ := hbar.delivered; rw [hxa] at hd; cases hd
      rcases hxa_cases with ⟨_, h⟩ | ⟨_, h⟩ <;> simp [o0] at h
    · -- QuietCompletionEdge: `a ∈ {0, 1}` is never `.delivered`
      obtain ⟨_, _, _, hd⟩ := hq.delivered; rw [hxa] at hd; cases hd
      rcases hxa_cases with ⟨_, h⟩ | ⟨_, h⟩ <;> simp [o0] at h
  have hnoHB : ¬ HB L s9.history p 0 8 := by
    have hstay : ∀ {x y}, HB L s9.history p x y → x ≤ 1 → y ≤ 1 := by
      intro x y hhb
      induction hhb with
      | single d =>
        intro hx; by_contra hgt; exact hnoEdgeOut _ _ hx (by omega) d
      | tail _ d ih =>
        intro hx; have hmid := ih hx
        by_contra hgt; exact hnoEdgeOut _ _ hmid (by omega) d
    intro hhb; have := hstay hhb (by omega); omega
  apply hnoRace
  refine ⟨0, 8, o0, o8, p, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, ?_, Or.inl rfl,
    by simp [Mode.AtomicFor], hnoHB⟩
  · show p ∈ (((L.program (gemmProd 0 0)).segment (.inl .counter)).writes init)
    simp only [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, whoG?_prod, liftGemmProd, hW1]
    exact Or.inl rfl
  · show p ∈ (((L.program (ctaAgent 0)).segment (.inr (.cta .afterReady))).reads m7)
    simp only [L, compiledGemmRelOnlyLaunch, compiledGemmLaunchMode, hw_cta0, liftGemmCons, effKeep]
    exact cta0_cutB_reads_input m7 hIcta8 ⟨2 * (bp 0 0).val, by omega⟩

/-! ### Section 6: 100% Matched Audit Pins (`#axiomsClean` + `#print_trust_assumptions`) -/

#axiomsClean compiledGemmLaunchMode_sound
#axiomsClean compiledGemm_sound
#axiomsClean compiledGemm_release_only_counter_sound
#axiomsClean compiledGemm_drf
#axiomsClean compiledGemm_no_fault
#axiomsClean compiledGemm_safe
#axiomsClean compiledGemm_can_complete_from_every_prefix
#axiomsClean compiledGemm_completes
#axiomsClean compiledGemm_lane_implements_all
#axiomsClean compiledGemm_implements_all
#axiomsClean compiledGemm_persistent_implements_all
#axiomsClean compiledGemm_kTail_corrupts_output
#axiomsClean compiledGemm_dropped_notify_not_completes
#axiomsClean compiledGemm_release_only_counter_not_drf

/-- info: Trust assumptions used by compiledGemmLaunchMode_sound:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemmLaunchMode_sound
/-- info: Trust assumptions used by compiledGemm_sound:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_sound
/-- info: Trust assumptions used by compiledGemm_release_only_counter_sound:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_release_only_counter_sound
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
/-- info: Trust assumptions used by compiledGemm_lane_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_lane_implements_all
/-- info: Trust assumptions used by compiledGemm_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_implements_all
/-- info: Trust assumptions used by compiledGemm_persistent_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_persistent_implements_all
/-- info: Trust assumptions used by compiledGemm_kTail_corrupts_output:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_kTail_corrupts_output
/-- info: Trust assumptions used by compiledGemm_dropped_notify_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_dropped_notify_not_completes
/-- info: Trust assumptions used by compiledGemm_release_only_counter_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions compiledGemm_release_only_counter_not_drf

end
end VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch

-- DL-32 D4/D6 sign (owner list 62 item 5): statement surface of each signed row.
#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemm_safe ⊆
  [VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmPC,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmValidInit,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemmLaunch,
   VeriTile.Bench.MoeReduceRS.CompiledGemmProducer.D4GemmConfig, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.Safe]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemm_implements_all ⊆
  [VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmPC,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmValidInit,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemmLaunch,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemmPost,
   VeriTile.Bench.MoeReduceRS.CompiledGemmProducer.D4GemmConfig,
   VeriTile.Bench.MoeReduceRS.CompiledGemmProducer.D4GemmConfig.BK,
   VeriTile.Bench.MoeReduceRS.CompiledGemmProducer.D4GemmConfig.K, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemm_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmPC,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmValidInit,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemmLaunch,
   VeriTile.Bench.MoeReduceRS.CompiledGemmProducer.D4GemmConfig,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemm_completes ⊆
  [VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmPC,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.CompiledGemmValidInit,
   VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch.compiledGemmLaunch,
   VeriTile.Bench.MoeReduceRS.CompiledGemmProducer.D4GemmConfig, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]
