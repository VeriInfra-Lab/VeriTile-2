import bench.equiv.gemm_warp_specialized.Negative

/-! # V3.5 (`#253`): Concrete Non-Vacuous Positive & Negative Witnesses

All inputs, intermediate products/partial sums, and outputs are small integers in `[1, 176]`,
which are 100% exact in IEEE-754 `fp16` and `fp32` (passing `check_concrete_dtype_representable.py`).

1. **Positive multi-CTA 2×2 grid (`M = 4, N = 4, K = 8`, `BM = 2, BN = 2, BK = 2`, `numK = 4`):**
   verified across **all four** stage counts `stages = 1, 2, 3, 4` with `% 2` parity:
   `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv`,
   exact quadrant outputs `C[0,0] = 20`, `C[0,3] = 44`, `C[3,0] = 80`, `C[3,3] = 176`,
   untouched exterior frame cell `guardAddr = 42`, and genuine producer-ahead overlap at `stages = 3`.
2. **Negative witness (`stages = 1, numK = 2`):**
   signed S2 refusal at `ko = 1`, `¬ DRF`, `¬ Safe`, `¬ DistEquiv`, and concrete complete execution
   outputting `4` instead of `8` at `C[0, 0]`.
3. **Negative witness (`stages = 3, numK = 10`):**
   signed S2 refusal at `ko = 6` (`(6 / 3) % 3 = 2`), `¬ DRF`, `¬ Safe`, `¬ DistEquiv`, and
   concrete complete execution reading stale tile `6` (`7`) at `ko = 9` instead of tile `9` (`10`),
   outputting `52` instead of `55` at `C[0, 0]`.
4. **Negative witness (`stages = 4, numK = 10`):**
   signed S2 refusal at `ko = 8` (`(8 / 4) % 4 = 2`) plus `#1298 Q1 (b)` protocol trichotomy. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRingS2 (opProducerEmptyWait opConsumerFullWait)
open VeriTile.Equiv
open VeriTile.Triton (MemCell TileDType FloatDType)
open VeriTile.TileLang.Expr
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Sequential
open VeriTile.Bench.Equiv.GemmWarpSpecialized.WarpSpecialized
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Negative

namespace Concrete

noncomputable section

/-- Concrete `CellWrites` backed by `DistState.putCell`. -/
def concreteCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Untouched exterior cell outside `WrittenByGemm`. -/
def guardAddr : Addr := ⟨.global 0, "untouched_guard", 0⟩

theorem guardAddr_not_written (cfg : GemmConfig) : ¬ cfg.WrittenByGemm guardAddr := by
  rintro (⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, h | h⟩ | ⟨_, _, h⟩)
  · have := space_of_mem_addrs h; simp [guardAddr, GemmConfig.aSharedRegion] at this
  · have := space_of_mem_addrs h; simp [guardAddr, GemmConfig.bSharedRegion] at this
  · have := space_of_mem_addrs h; simp [guardAddr, GemmConfig.cLocalRegion] at this
  · cases h
  · cases h
  · obtain ⟨m, n, _, _, heq⟩ := cfg.mem_cTileRegion_addrs.1 h
    rw [cfg.cTileRegion_addrAt] at heq
    have hr := congrArg Addr.region heq
    simp [guardAddr, GemmConfig.cGlobalAddr] at hr

/-- Empty agent context for concrete initial states. -/
def emptyAgentCtx : AgentContext where
  regs _ _ _ := none
  undef _ _ := 0
  numPids _ := 0

/-- Construct an admissible concrete initial `DistState` for any `GemmConfig` and matrices `(A, B)`,
with `guardAddr` holding `.of .fp16 (some 42)`. -/
def mkGemmInit (cfg : GemmConfig) (A B : Nat → Nat → ℝ) : DistState where
  numRanks := 1
  cell p :=
    match p.space with
    | .barrier _ => .of .nat 0
    | .global 0 =>
      if p.region = "A" then
        .of .fp16 (some (A (p.offset / cfg.K) (p.offset % cfg.K)))
      else if p.region = "B" then
        .of .fp16 (some (B (p.offset / cfg.N) (p.offset % cfg.N)))
      else if p = guardAddr then
        .of .fp16 (some 42)
      else .of .fp16 (some 0)
    | _ => .of .fp16 (some 0)
  context _ := emptyAgentCtx

theorem mkGemmInit_valid (cfg : GemmConfig) (A B : Nat → Nat → ℝ) :
    cfg.ValidGemmInit A B (mkGemmInit cfg A B) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro by_ bx s; simp [mkGemmInit, GemmConfig.fullBar]
  · intro by_ bx s; simp [mkGemmInit, GemmConfig.emptyBar]
  · intro i _ k hk
    have hK : 0 < cfg.K := Nat.lt_of_le_of_lt (Nat.zero_le _) hk
    have hdiv : (i * cfg.K + k) / cfg.K = i := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hmod : (i * cfg.K + k) % cfg.K = k := by
      rw [Nat.mul_comm i cfg.K, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
    simp [mkGemmInit, GemmConfig.aGlobalAddr, hdiv, hmod]
  · intro k _ j hj
    have hN : 0 < cfg.N := Nat.lt_of_le_of_lt (Nat.zero_le _) hj
    have hdiv : (k * cfg.N + j) / cfg.N = k := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hN, Nat.div_eq_of_lt hj, Nat.zero_add]
    have hmod : (k * cfg.N + j) % cfg.N = j := by
      rw [Nat.mul_comm k cfg.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
    simp [mkGemmInit, GemmConfig.bGlobalAddr, hdiv, hmod]

theorem mkGemmInit_guard (cfg : GemmConfig) (A B : Nat → Nat → ℝ) :
    (mkGemmInit cfg A B).cell guardAddr = .of .fp16 (some 42) := by
  simp [mkGemmInit, guardAddr]

/-! ## 1. Positive Multi-CTA 2×2 Fixtures (`stages = 1, 2, 3, 4`) -/

/-- Multi-CTA 2×2 grid (`M = 4, N = 4, K = 8`, `BM = 2, BN = 2, BK = 2`, `numK = 4`) parameterized
by `stages ≥ 1`. -/
def posCfg (stages : Nat) (hstages : 0 < stages) : GemmConfig where
  numM := 2
  numN := 2
  numK := 4
  BM := 2
  BN := 2
  BK := 2
  stages := stages
  bytesA := 8
  bytesB := 8
  numM_pos := by decide
  numN_pos := by decide
  BM_pos := by decide
  BN_pos := by decide
  BK_pos := by decide
  stages_pos := hstages
  bytesA_pos := by decide
  bytesB_pos := by decide
  cells := concreteCellWrites

/-- Concrete LHS matrix `A_pos[i, k] = i + 1` (integers `1..4`, exact FP16). -/
def posA : Nat → Nat → ℝ := fun i _ => ((i + 1 : Nat) : ℝ)

/-- Concrete RHS matrix `B_pos[k, j] = j + 1 + k / 2` (integers `1..7`, exact FP16). -/
def posB : Nat → Nat → ℝ := fun k j => ((j + 1 + k / 2 : Nat) : ℝ)

theorem pos_matmulSpec_eq (stages : Nat) (hstages : 0 < stages) (i j : Nat) :
    (posCfg stages hstages).matmulSpec posA posB i j = ((i + 1 : Nat) : ℝ) * (8 * (j : ℝ) + 20) := by
  unfold GemmConfig.matmulSpec GemmConfig.K posCfg posA posB
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num
  ring

/-- Helper verifying all 4 CTA quadrant outputs (`20, 44, 80, 176`) and untouched `guardAddr = 42`
for `posCfg stages` under `% 2` parity. -/
theorem concrete_pos_stage_equiv (stages : Nat) (hstages : 0 < stages)
    (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg stages hstages
    let init := mkGemmInit cfg posA posB
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ sched f, Run ws (ws.initial init) sched f → Complete f →
      f.mem.cell (cfg.cGlobalAddr 0 0) = .of .fp16 (some 20) ∧
      f.mem.cell (cfg.cGlobalAddr 0 3) = .of .fp16 (some 44) ∧
      f.mem.cell (cfg.cGlobalAddr 3 0) = .of .fp16 (some 80) ∧
      f.mem.cell (cfg.cGlobalAddr 3 3) = .of .fp16 (some 176) ∧
      f.mem.cell guardAddr = .of .fp16 (some 42)) := by
  intro cfg init ws seq
  have hinit := mkGemmInit_valid cfg posA posB
  obtain ⟨hWs, hSeq, hEq, _, _⟩ := gemm_warp_specialized_equiv cfg r posA posB init hinit
  refine ⟨hWs, hSeq, hEq, fun sched f hrun hcomp => ?_⟩
  obtain ⟨hOut, hFr⟩ := wsGemmLaunch_post hinit hrun hcomp
  have h00 := hOut ⟨0, by dsimp [cfg, GemmConfig.M, posCfg]; omega⟩ ⟨0, by dsimp [cfg, GemmConfig.N, posCfg]; omega⟩
  have h03 := hOut ⟨0, by dsimp [cfg, GemmConfig.M, posCfg]; omega⟩ ⟨3, by dsimp [cfg, GemmConfig.N, posCfg]; omega⟩
  have h30 := hOut ⟨3, by dsimp [cfg, GemmConfig.M, posCfg]; omega⟩ ⟨0, by dsimp [cfg, GemmConfig.N, posCfg]; omega⟩
  have h33 := hOut ⟨3, by dsimp [cfg, GemmConfig.M, posCfg]; omega⟩ ⟨3, by dsimp [cfg, GemmConfig.N, posCfg]; omega⟩
  have hG := hFr guardAddr (guardAddr_not_written cfg)
  rw [pos_matmulSpec_eq] at h00 h03 h30 h33
  norm_num at h00 h03 h30 h33
  exact ⟨h00, h03, h30, h33, hG.trans (mkGemmInit_guard cfg posA posB)⟩

theorem concrete_pos_stage1_equiv (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 1 (by decide)
    let init := mkGemmInit cfg posA posB
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ sched f, Run ws (ws.initial init) sched f → Complete f →
      f.mem.cell (cfg.cGlobalAddr 0 0) = .of .fp16 (some 20) ∧
      f.mem.cell (cfg.cGlobalAddr 0 3) = .of .fp16 (some 44) ∧
      f.mem.cell (cfg.cGlobalAddr 3 0) = .of .fp16 (some 80) ∧
      f.mem.cell (cfg.cGlobalAddr 3 3) = .of .fp16 (some 176) ∧
      f.mem.cell guardAddr = .of .fp16 (some 42)) :=
  concrete_pos_stage_equiv 1 (by decide) r

theorem concrete_pos_stage2_equiv (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 2 (by decide)
    let init := mkGemmInit cfg posA posB
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ sched f, Run ws (ws.initial init) sched f → Complete f →
      f.mem.cell (cfg.cGlobalAddr 0 0) = .of .fp16 (some 20) ∧
      f.mem.cell (cfg.cGlobalAddr 0 3) = .of .fp16 (some 44) ∧
      f.mem.cell (cfg.cGlobalAddr 3 0) = .of .fp16 (some 80) ∧
      f.mem.cell (cfg.cGlobalAddr 3 3) = .of .fp16 (some 176) ∧
      f.mem.cell guardAddr = .of .fp16 (some 42)) :=
  concrete_pos_stage_equiv 2 (by decide) r

theorem concrete_pos_stage3_equiv (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 3 (by decide)
    let init := mkGemmInit cfg posA posB
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ sched f, Run ws (ws.initial init) sched f → Complete f →
      f.mem.cell (cfg.cGlobalAddr 0 0) = .of .fp16 (some 20) ∧
      f.mem.cell (cfg.cGlobalAddr 0 3) = .of .fp16 (some 44) ∧
      f.mem.cell (cfg.cGlobalAddr 3 0) = .of .fp16 (some 80) ∧
      f.mem.cell (cfg.cGlobalAddr 3 3) = .of .fp16 (some 176) ∧
      f.mem.cell guardAddr = .of .fp16 (some 42)) :=
  concrete_pos_stage_equiv 3 (by decide) r

theorem concrete_pos_stage4_equiv (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 4 (by decide)
    let init := mkGemmInit cfg posA posB
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ sched f, Run ws (ws.initial init) sched f → Complete f →
      f.mem.cell (cfg.cGlobalAddr 0 0) = .of .fp16 (some 20) ∧
      f.mem.cell (cfg.cGlobalAddr 0 3) = .of .fp16 (some 44) ∧
      f.mem.cell (cfg.cGlobalAddr 3 0) = .of .fp16 (some 80) ∧
      f.mem.cell (cfg.cGlobalAddr 3 3) = .of .fp16 (some 176) ∧
      f.mem.cell guardAddr = .of .fp16 (some 42)) :=
  concrete_pos_stage_equiv 4 (by decide) r

/-- Concrete producer-ahead overlap witness on the 2×2-CTA, 3-stage GEMM fixture. -/
theorem concrete_pos_stage3_overlap (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 3 (by decide)
    let init := mkGemmInit cfg posA posB
    ∃ sched final,
      Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched final ∧
      pIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 1 ∧
      pPastWait cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = Bool.true ∧
      cIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 ∧
      cGemmDone cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 :=
  ws_allows_producer_ahead (posCfg 3 (by decide)) r posA posB
    (mkGemmInit (posCfg 3 (by decide)) posA posB)
    (mkGemmInit_valid _ _ _) (by decide) (by decide)

/-! ## 2. Concrete Negative Witness 1: `num_stages = 1, numK = 2` (`4 ≠ 8`) -/

def neg1Cfg : GemmConfig where
  numM := 1
  numN := 1
  numK := 2
  BM := 2
  BN := 2
  BK := 2
  stages := 1
  bytesA := 8
  bytesB := 8
  numM_pos := by decide
  numN_pos := by decide
  BM_pos := by decide
  BN_pos := by decide
  BK_pos := by decide
  stages_pos := by decide
  bytesA_pos := by decide
  bytesB_pos := by decide
  cells := concreteCellWrites

def neg1A : Nat → Nat → ℝ := fun _ _ => 1
def neg1B : Nat → Nat → ℝ := fun k _ => if k < 2 then 1 else 3

theorem neg1_tileDot0 :
    neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 0 0 0 = 2 := by
  unfold GemmConfig.tileDot neg1Cfg neg1A neg1B
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

theorem neg1_tileDot1 :
    neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 1 0 0 = 6 := by
  unfold GemmConfig.tileDot neg1Cfg neg1A neg1B
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

theorem neg1_matmulSpec :
    neg1Cfg.matmulSpec neg1A neg1B 0 0 = 8 := by
  unfold GemmConfig.matmulSpec GemmConfig.K neg1Cfg neg1A neg1B
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

/-- Concrete `num_stages = 1` negative witness:
- Signed S2 (`TileLangSync.underReading`) refuses upstream `(ko // 1) % 1` at `ko = 1`;
- `upstreamOddLaunch neg1Cfg` fails `DRF`, `Safe`, and `DistEquiv` against both `seqGemmLaunch`
  and `wsGemmLaunch`;
- Exhibits a concrete complete execution outputting `4` at `C[0, 0]` while both `seqGemmLaunch`
  and repaired `wsGemmLaunch` always output `8` (`4 ≠ 8`). -/
theorem concrete_neg_stage1 (r : Assumption.tilelang_barrier_phase_reading) :
    let init := mkGemmInit neg1Cfg neg1A neg1B
    TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs neg1Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 1) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs neg1Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 1) = none ∧
    ¬ DRF (upstreamOddLaunch neg1Cfg) init ∧
    ¬ Safe (upstreamOddLaunch neg1Cfg) init ∧
    ¬ DistEquiv (upstreamOddLaunch neg1Cfg) (seqGemmLaunch neg1Cfg) init neg1Cfg.observeC ∧
    ¬ DistEquiv (upstreamOddLaunch neg1Cfg) (wsGemmLaunch neg1Cfg r) init neg1Cfg.observeC ∧
    (∃ sched final,
      Run (upstreamOddLaunch neg1Cfg) ((upstreamOddLaunch neg1Cfg).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (neg1Cfg.cGlobalAddr 0 0) = .of .fp16 (some 4)) ∧
    (∀ sched final,
      Run (wsGemmLaunch neg1Cfg r) ((wsGemmLaunch neg1Cfg r).initial init) sched final →
      Complete final →
      final.mem.cell (neg1Cfg.cGlobalAddr 0 0) = .of .fp16 (some 8)) := by
  intro init
  have hinit := mkGemmInit_valid neg1Cfg neg1A neg1B
  have hs2 : TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs neg1Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 1) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs neg1Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 1) = none :=
    upstream_s2_rejected_of_ne_two neg1Cfg (by decide) r ⟨0, by decide⟩ ⟨0, by decide⟩
  have hdiff : neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 0 0 0 ≠
      neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 1 0 0 := by
    rw [neg1_tileDot0, neg1_tileDot1]; norm_num
  obtain ⟨hnd, hns, hneqS, hneqW⟩ :=
    upstreamOddLaunch_not_equiv neg1Cfg (by decide) (by decide) r neg1A neg1B init hinit
      0 0 (by decide) (by decide) hdiff
  obtain ⟨sc, fin, hr, hc, hOut⟩ :=
    upstreamOddLaunch_corrupted_complete neg1Cfg (by decide) (by decide) neg1A neg1B init hinit
  have h4 : fin.mem.cell (neg1Cfg.cGlobalAddr 0 0) = .of .fp16 (some (neg1Cfg.matmulSpec neg1A neg1B 0 0 -
      neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 1 0 0 +
      neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 0 0 0)) :=
    hOut 0 (by decide) 0 (by decide)
  have h4' : fin.mem.cell (neg1Cfg.cGlobalAddr 0 0) = .of .fp16 (some 4) := by
    have hEqVal : neg1Cfg.matmulSpec neg1A neg1B 0 0 -
        neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 1 0 0 +
        neg1Cfg.tileDot neg1A neg1B ⟨0, by decide⟩ ⟨0, by decide⟩ 0 0 0 = 4 := by
      rw [neg1_matmulSpec, neg1_tileDot1, neg1_tileDot0]; norm_num
    rw [hEqVal] at h4; exact h4
  refine ⟨hs2.1, hs2.2, hnd, hns, hneqS, hneqW, ⟨sc, fin, hr, hc, h4'⟩, fun sc2 fin2 hr2 hc2 => ?_⟩
  have h8 := (wsGemmLaunch_post hinit hr2 hc2).1 ⟨0, by decide⟩ ⟨0, by decide⟩
  simpa [neg1_matmulSpec] using h8

/-! ## 3. Concrete Negative Witness 2: `num_stages = 3, numK = 10` (`52 ≠ 55`) -/

def neg3Cfg : GemmConfig where
  numM := 1
  numN := 1
  numK := 10
  BM := 1
  BN := 1
  BK := 1
  stages := 3
  bytesA := 2
  bytesB := 2
  numM_pos := by decide
  numN_pos := by decide
  BM_pos := by decide
  BN_pos := by decide
  BK_pos := by decide
  stages_pos := by decide
  bytesA_pos := by decide
  bytesB_pos := by decide
  cells := concreteCellWrites

def neg3A : Nat → Nat → ℝ := fun _ _ => 1
def neg3B : Nat → Nat → ℝ := fun k _ => ((k + 1 : Nat) : ℝ)

theorem neg3_tileDot6 :
    neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 6 0 0 = 7 := by
  unfold GemmConfig.tileDot neg3Cfg neg3A neg3B
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

theorem neg3_tileDot9 :
    neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 9 0 0 = 10 := by
  unfold GemmConfig.tileDot neg3Cfg neg3A neg3B
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

theorem neg3_matmulSpec :
    neg3Cfg.matmulSpec neg3A neg3B 0 0 = 55 := by
  unfold GemmConfig.matmulSpec GemmConfig.K neg3Cfg neg3A neg3B
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
  norm_num

/-- Concrete `num_stages = 3` negative witness:
- Signed S2 (`TileLangSync.underReading`) refuses upstream `(ko // 3) % 3` at `ko = 6` (`parity = 2`);
- `upstreamOddLaunch neg3Cfg` fails `DRF`, `Safe`, and `DistEquiv` against both `seqGemmLaunch`
  and `wsGemmLaunch`;
- Exhibits a concrete complete execution outputting `52` at `C[0, 0]` (stale tile `6` = `7`
  replacing tile `9` = `10`) while both `seqGemmLaunch` and repaired `wsGemmLaunch` always
  output `55` (`52 ≠ 55`). -/
theorem concrete_neg_stage3 (r : Assumption.tilelang_barrier_phase_reading) :
    let init := mkGemmInit neg3Cfg neg3A neg3B
    TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs neg3Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 6) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs neg3Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 6) = none ∧
    ¬ DRF (upstreamOddLaunch neg3Cfg) init ∧
    ¬ Safe (upstreamOddLaunch neg3Cfg) init ∧
    ¬ DistEquiv (upstreamOddLaunch neg3Cfg) (seqGemmLaunch neg3Cfg) init neg3Cfg.observeC ∧
    ¬ DistEquiv (upstreamOddLaunch neg3Cfg) (wsGemmLaunch neg3Cfg r) init neg3Cfg.observeC ∧
    (∃ sched final,
      Run (upstreamOddLaunch neg3Cfg) ((upstreamOddLaunch neg3Cfg).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (neg3Cfg.cGlobalAddr 0 0) = .of .fp16 (some 52)) ∧
    (∀ sched final,
      Run (wsGemmLaunch neg3Cfg r) ((wsGemmLaunch neg3Cfg r).initial init) sched final →
      Complete final →
      final.mem.cell (neg3Cfg.cGlobalAddr 0 0) = .of .fp16 (some 55)) := by
  intro init
  have hinit := mkGemmInit_valid neg3Cfg neg3A neg3B
  have hs2 : TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs neg3Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 6) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs neg3Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 6) = none :=
    upstream_s2_rejected_of_ne_two neg3Cfg (by decide) r ⟨0, by decide⟩ ⟨0, by decide⟩
  have hdiff : neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 6 0 0 ≠
      neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 9 0 0 := by
    rw [neg3_tileDot6, neg3_tileDot9]; norm_num
  obtain ⟨hnd, hns, hneqS, hneqW⟩ :=
    upstreamOddLaunch_not_equiv neg3Cfg (by decide) (by decide) r neg3A neg3B init hinit
      0 0 (by decide) (by decide) hdiff
  obtain ⟨sc, fin, hr, hc, hOut⟩ :=
    upstreamOddLaunch_corrupted_complete neg3Cfg (by decide) (by decide) neg3A neg3B init hinit
  have h52 : fin.mem.cell (neg3Cfg.cGlobalAddr 0 0) = .of .fp16 (some (neg3Cfg.matmulSpec neg3A neg3B 0 0 -
      neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 9 0 0 +
      neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 6 0 0)) :=
    hOut 0 (by decide) 0 (by decide)
  have h52' : fin.mem.cell (neg3Cfg.cGlobalAddr 0 0) = .of .fp16 (some 52) := by
    have hEqVal : neg3Cfg.matmulSpec neg3A neg3B 0 0 -
        neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 9 0 0 +
        neg3Cfg.tileDot neg3A neg3B ⟨0, by decide⟩ ⟨0, by decide⟩ 6 0 0 = 52 := by
      rw [neg3_matmulSpec, neg3_tileDot9, neg3_tileDot6]; norm_num
    rw [hEqVal] at h52; exact h52
  refine ⟨hs2.1, hs2.2, hnd, hns, hneqS, hneqW, ⟨sc, fin, hr, hc, h52'⟩, fun sc2 fin2 hr2 hc2 => ?_⟩
  have h55 := (wsGemmLaunch_post hinit hr2 hc2).1 ⟨0, by decide⟩ ⟨0, by decide⟩
  simpa [neg3_matmulSpec] using h55

/-! ## 4. Concrete Negative Witness 3: `num_stages = 4, numK = 10` (Even `stages ≥ 4`) -/

/-- Concrete `num_stages = 4` witness illustrating the `#1298 Q1 (b)` nuance:
- Signed S2 (`TileLangSync.underReading`, A19) refuses `(8 / 4) % 4 = 2` (outside `{0, 1}`);
- At the `MbarrierRing` protocol level, PTX `lowBit` is safe because `2 ∣ 4` (the operand is only
  outside A19's `{0, 1}` range), whereas unsourced `exact` rejects it at `ko = 8`. -/
theorem concrete_neg_stage4 (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 4 (by decide)
    TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 8) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 8) = none ∧
    (∀ s, (MbarrierRing.upstream 4 (by decide) 10 .lowBit).Reachable s →
      (MbarrierRing.upstream 4 (by decide) 10 .lowBit).NoPrematureRead s ∧
      (MbarrierRing.upstream 4 (by decide) 10 .lowBit).NoPrematureOverwrite s) ∧
    (∃ s, (MbarrierRing.upstream 4 (by decide) 10 .exact).Reachable s ∧
      ¬ (MbarrierRing.upstream 4 (by decide) 10 .exact).NoPrematureRead s) := by
  intro cfg
  have hs2 : TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 8) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 8) = none :=
    upstream_s2_rejected_of_ne_two cfg (by decide) r ⟨0, by decide⟩ ⟨0, by decide⟩
  obtain ⟨_, hEven, hExact⟩ := upstream_protocol_trichotomy 4 (by decide) 10
  exact ⟨hs2.1, hs2.2, hEven (by decide), hExact (by decide) (by decide)⟩

end
end Concrete
end VeriTile.Bench.Equiv.GemmWarpSpecialized
