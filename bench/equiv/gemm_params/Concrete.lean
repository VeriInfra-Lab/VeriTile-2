import bench.equiv.gemm_params.Launch

/-!
# Concrete Non-Vacuous TileLang GEMM Instances and Negative Controls (`#252`, V3.4)

1. **Concrete `4 × 4 × 4` GEMM with three distinct admitted configurations** (`cfg_2x2x2_s1`,
   `cfg_4x2x4_s3`, `cfg_1x4x1_s4`) differing in `(blockM, blockN, blockK)`, `numStages`, and
   2D CTA grid dimensions (`2×2`, `1×2`, `4×1`), verifying pairwise `DistEquiv`, genuine
   pipelining reorder at `numStages = 4`, all 16 distinct nonzero FP16-representable output
   cells (`30..192`), and frame preservation on sentinel cell `neighborAddr = 42`.
2. **GPU-scale parametric instantiation (`256 × 256 × 128`):** compares
   `(blockM=64, blockN=64, blockK=32, numStages=2)` against
   `(blockM=128, blockN=128, blockK=64, numStages=3)` for arbitrary `RoundingModel R` and
   arbitrary initial state `init`.
3. **Negative Control 1 (`truncatedM_not_equiv`):** `M = 3, N = 2, K = 2` with `blockM = 2`
   (`2 ∤ 3`) under floor-divided `gridM = 3 / 2 = 1` silently leaves tail row `C[2, 0]` at
   `0` instead of `2`, breaking `DistEquiv` against the valid `(1, 2, 2, 1)` configuration.
4. **Negative Control 2 (`truncatedK_not_equiv`):** `M = 2, N = 2, K = 3` with `blockK = 2`
   (`2 ∤ 3`) under floor-divided `numKTiles = 3 / 2 = 1` drops `k = 2` and outputs `C[0, 0] = 2`
   instead of `3`, breaking `DistEquiv` against the valid `(2, 2, 1, 2)` configuration.
5. **Negative Control 3 (`bad_pipeline_stage_negative`):** re-exports A5.8's broken pipeline
   schedules (`stage = [1, 1, 0]` for all `numStages`, and single-buffer `numStages = 1` with
   `stage = [0, 0, 1]`), showing that invalid stage lists fail the commutation obligation.
-/

namespace VeriTile.Bench.Equiv.GemmParams

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.TileLang VeriTile.TileLang.Erase
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel RegionName BlockState)
open scoped BigOperators

noncomputable section

/-! ## Concrete `CellWrites` instance -/

/-- Canonical `CellWrites` backed by `DistState.putCell`. -/
def concreteCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := DistState.cell_putCell s p v
  read_other s p q v hne := DistState.cell_putCell_ne s hne v
  local_frame s p v a := DistState.sameLocal_putCell s p v a
  commute s p q u v hne := by
    cases s with | mk nr cell ctx =>
    simp only [DistState.putCell, DistState.mk.injEq, true_and, and_true]
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Ne.symm hne]
      · simp [hxp, hxq]

/-! ## Concrete `4 × 4 × 4` fixture with three distinct admitted configurations -/

/-- Concrete `4 × 4 × 4` GEMM problem shape. -/
def sh4x4x4 : GemmShape where
  M := 4
  N := 4
  K := 4
  hM := by decide
  hN := by decide
  hK := by decide

/-- Configuration 1: `2 × 2` blocks, `BK = 2`, `numStages = 1` (`2 × 2` grid, 2 K-tiles, serial). -/
def cfg_2x2x2_s1 : GemmConfig sh4x4x4 where
  blockM := 2
  blockN := 2
  blockK := 2
  numStages := 1
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- Configuration 2: `4 × 2` blocks, `BK = 4`, `numStages = 3` (`1 × 2` grid, 1 K-tile, 3 stages). -/
def cfg_4x2x4_s3 : GemmConfig sh4x4x4 where
  blockM := 4
  blockN := 2
  blockK := 4
  numStages := 3
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- Configuration 3: `1 × 4` blocks, `BK = 1`, `numStages = 4` (`4 × 1` grid, 4 K-tiles, 4 stages). -/
def cfg_1x4x1_s4 : GemmConfig sh4x4x4 where
  blockM := 1
  blockN := 4
  blockK := 1
  numStages := 4
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- Untouched global frame sentinel cell outside `A`, `B`, `C`. -/
def neighborAddr : Addr := ⟨.global 0, ⟨"sentinel"⟩, 0⟩

theorem neighborAddr_not_mem_matCSet (sh : GemmShape) : neighborAddr ∉ matCSet sh := by
  rintro ⟨_, _, _, _, h⟩
  have hreg := congrArg Addr.region h
  simp [neighborAddr, addrC] at hreg

/-- Concrete `4 × 4` input `A[r, k] = r + k + 1` (all exact FP16 integers `1..7`). -/
def concrete4A (r k : Nat) : ℝ := ((r + k + 1 : Nat) : ℝ)

/-- Concrete `4 × 4` input `B[k, c] = k + 2 * c + 1` (all exact FP16 integers `1..10`). -/
def concrete4B (k c : Nat) : ℝ := ((k + 2 * c + 1 : Nat) : ℝ)

/-- Concrete initial `DistState` for `sh4x4x4` with `A = concrete4A`, `B = concrete4B`,
zero-initialized `C`, and `neighborAddr = 42`. -/
def concrete4Init : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p == neighborAddr then .of .nat 42
      else if p.space == .global 0 && p.region == ⟨"A"⟩ then
        ⟨.fp16, some (concrete4A (p.offset / 4) (p.offset % 4))⟩
      else if p.space == .global 0 && p.region == ⟨"B"⟩ then
        ⟨.fp16, some (concrete4B (p.offset / 4) (p.offset % 4))⟩
      else ⟨.fp16, some 0⟩ }

/-- Expected exact FP16 output table for `concrete4Init` (`30..192`, all exact FP16 integers). -/
def concrete4Expected (r c : Fin 4) : ℝ :=
  match r.val, c.val with
  | 0, 0 => 30  | 0, 1 => 50  | 0, 2 => 70  | 0, 3 => 90
  | 1, 0 => 40  | 1, 1 => 68  | 1, 2 => 96  | 1, 3 => 124
  | 2, 0 => 50  | 2, 1 => 86  | 2, 2 => 122 | 2, 3 => 158
  | 3, 0 => 60  | 3, 1 => 104 | 3, 2 => 148 | 3, 3 => 192
  | _, _ => 0

private theorem concrete4_spec_cell (r c : Fin 4) :
    gemmSpecCell .triv sh4x4x4 concrete4Init r.val c.val =
      .of .fp16 (some (concrete4Expected r c)) := by
  have ha : ∀ k : Fin 4, aVal .triv sh4x4x4 concrete4Init r.val k.val = concrete4A r.val k.val := by
    intro k
    have hdiv : (r.val * 4 + k.val) / 4 = r.val := by omega
    have hmod : (r.val * 4 + k.val) % 4 = k.val := by omega
    simp [aVal, addrA, sh4x4x4, concrete4Init, neighborAddr, readFloat, MemCell.readAs,
      FloatDType.toWithBot, RoundingModel.triv, hdiv, hmod]
  have hb : ∀ k : Fin 4, bVal .triv sh4x4x4 concrete4Init k.val c.val = concrete4B k.val c.val := by
    intro k
    have hdiv : (k.val * 4 + c.val) / 4 = k.val := by omega
    have hmod : (k.val * 4 + c.val) % 4 = c.val := by omega
    simp [bVal, addrB, sh4x4x4, concrete4Init, neighborAddr, readFloat, MemCell.readAs,
      FloatDType.toWithBot, RoundingModel.triv, hdiv, hmod]
  have hK4 : sh4x4x4.K = 4 := rfl
  simp only [gemmSpecCell, gemmSpecReal, MemCell.of]
  rw [hK4]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add]
  have ha0 := ha ⟨0, by decide⟩; have ha1 := ha ⟨1, by decide⟩
  have ha2 := ha ⟨2, by decide⟩; have ha3 := ha ⟨3, by decide⟩
  have hb0 := hb ⟨0, by decide⟩; have hb1 := hb ⟨1, by decide⟩
  have hb2 := hb ⟨2, by decide⟩; have hb3 := hb ⟨3, by decide⟩
  dsimp only at ha0 ha1 ha2 ha3 hb0 hb1 hb2 hb3
  rw [ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3]
  fin_cases r <;> fin_cases c <;>
    (simp only [RoundingModel.triv, id, concrete4A, concrete4B, concrete4Expected]; congr 2; norm_num)

/-- At `cfg_1x4x1_s4` (`numKTiles = 4, numStages = 4`), the A5.8 pipelined schedule genuinely
reorders relative to the serial schedule. -/
theorem cfg_1x4x1_s4_genuinely_reorders :
    pipelineSteps cfg_1x4x1_s4.numKTiles 3 GemmTileConfig.gemmOrder
        (GemmTileConfig.gemmStage cfg_1x4x1_s4.numStages) ≠
      serialSteps cfg_1x4x1_s4.numKTiles 3 := by
  have hkt : cfg_1x4x1_s4.numKTiles = 4 := rfl
  have hst : cfg_1x4x1_s4.numStages = 4 := rfl
  rw [hkt, hst]
  have hsched : pipelineSteps 4 3 GemmTileConfig.gemmOrder (GemmTileConfig.gemmStage 4) =
      [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1),
       (3, 0), (3, 1), (0, 2), (1, 2), (2, 2), (3, 2)] := by
    have hs : serialSteps 4 3 =
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2),
         (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)] := by decide
    have hperm : ([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1),
        (3, 0), (3, 1), (0, 2), (1, 2), (2, 2), (3, 2)] : List (Nat × Nat)).Perm
        (serialSteps 4 3) := by rw [hs]; decide
    exact (pipelineSteps_unique_of_validOrder
      (GemmTileConfig.gemmStageOrder_valid 4).1 hperm (by decide)).symm
  rw [hsched]
  decide

/-- **Concrete `4 × 4 × 4` Multi-Configuration Equivalence:**
All three distinct configurations (`cfg_2x2x2_s1`, `cfg_4x2x4_s3`, `cfg_1x4x1_s4`) are
`Safe`, `Completes`, pairwise `DistEquiv` on `observeC sh4x4x4`, produce all 16 exact nonzero
FP16 outputs (`30..192`), and preserve sentinel cell `neighborAddr = 42`. -/
theorem concrete_4x4x4_three_configs_equiv :
    let L1 := gemmLaunch concreteCellWrites .triv cfg_2x2x2_s1
    let L2 := gemmLaunch concreteCellWrites .triv cfg_4x2x4_s3
    let L3 := gemmLaunch concreteCellWrites .triv cfg_1x4x1_s4
    Safe L1 concrete4Init ∧ Completes L1 concrete4Init ∧
    Safe L2 concrete4Init ∧ Completes L2 concrete4Init ∧
    Safe L3 concrete4Init ∧ Completes L3 concrete4Init ∧
    DistEquiv L1 L2 concrete4Init (observeC sh4x4x4) ∧
    DistEquiv L2 L3 concrete4Init (observeC sh4x4x4) ∧
    DistEquiv L1 L3 concrete4Init (observeC sh4x4x4) ∧
    (∀ sched₁ f₁ sched₂ f₂ sched₃ f₃,
      Run L1 (L1.initial concrete4Init) sched₁ f₁ → Complete f₁ →
      Run L2 (L2.initial concrete4Init) sched₂ f₂ → Complete f₂ →
      Run L3 (L3.initial concrete4Init) sched₃ f₃ → Complete f₃ →
      (∀ r c : Fin 4,
        f₁.mem.cell (addrC sh4x4x4 r.val c.val) = .of .fp16 (some (concrete4Expected r c)) ∧
        f₂.mem.cell (addrC sh4x4x4 r.val c.val) = .of .fp16 (some (concrete4Expected r c)) ∧
        f₃.mem.cell (addrC sh4x4x4 r.val c.val) = .of .fp16 (some (concrete4Expected r c))) ∧
      f₁.mem.cell neighborAddr = .of .nat 42 ∧
      f₂.mem.cell neighborAddr = .of .nat 42 ∧
      f₃.mem.cell neighborAddr = .of .nat 42) := by
  intro L1 L2 L3
  have h12 := tilelang_gemm_params_equiv concreteCellWrites .triv cfg_2x2x2_s1 cfg_4x2x4_s3 concrete4Init
  have h23 := tilelang_gemm_params_equiv concreteCellWrites .triv cfg_4x2x4_s3 cfg_1x4x1_s4 concrete4Init
  have h13 := tilelang_gemm_params_equiv concreteCellWrites .triv cfg_2x2x2_s1 cfg_1x4x1_s4 concrete4Init
  refine ⟨h12.2.1.2.2.1, h12.2.1.2.2.2.2,
          h12.2.2.1.2.2.1, h12.2.2.1.2.2.2.2,
          h23.2.2.1.2.2.1, h23.2.2.1.2.2.2.2,
          h12.2.2.2.1, h23.2.2.2.1, h13.2.2.2.1,
          fun s₁ f₁ s₂ f₂ s₃ f₃ r₁ c₁ r₂ c₂ r₃ c₃ => ?_⟩
  have g1 := gemmLaunch_complete_global concreteCellWrites .triv cfg_2x2x2_s1 concrete4Init r₁ c₁
  have g2 := gemmLaunch_complete_global concreteCellWrites .triv cfg_4x2x4_s3 concrete4Init r₂ c₂
  have g3 := gemmLaunch_complete_global concreteCellWrites .triv cfg_1x4x1_s4 concrete4Init r₃ c₃
  have hnb : concrete4Init.cell neighborAddr = .of .nat 42 := by simp [concrete4Init]
  refine ⟨fun r c => ⟨(g1.1 r c).trans (concrete4_spec_cell r c),
                      (g2.1 r c).trans (concrete4_spec_cell r c),
                      (g3.1 r c).trans (concrete4_spec_cell r c)⟩,
    (g1.2.1 neighborAddr rfl (neighborAddr_not_mem_matCSet sh4x4x4)).trans hnb,
    (g2.2.1 neighborAddr rfl (neighborAddr_not_mem_matCSet sh4x4x4)).trans hnb,
    (g3.2.1 neighborAddr rfl (neighborAddr_not_mem_matCSet sh4x4x4)).trans hnb⟩

/-! ## GPU-scale parametric instantiation (`256 × 256 × 128`) -/

/-- Realistic GPU-scale GEMM shape `256 × 256 × 128`. -/
def sh256x256x128 : GemmShape where
  M := 256
  N := 256
  K := 128
  hM := by decide
  hN := by decide
  hK := by decide

/-- GPU-scale configuration A: `(BM=64, BN=64, BK=32, numStages=2)` (`4×4` grid, 4 K-tiles). -/
def cfg_gpu_64_s2 : GemmConfig sh256x256x128 where
  blockM := 64
  blockN := 64
  blockK := 32
  numStages := 2
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- GPU-scale configuration B: `(BM=128, BN=128, BK=64, numStages=3)` (`2×2` grid, 2 K-tiles). -/
def cfg_gpu_128_s3 : GemmConfig sh256x256x128 where
  blockM := 128
  blockN := 128
  blockK := 64
  numStages := 3
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- GPU-scale parametric equivalence for arbitrary `RoundingModel R`, `CellWrites w`, and
`init : DistState`. -/
theorem gpu_scale_256_equiv (w : CellWrites) (R : RoundingModel) (init : DistState) :
    Safe (gemmLaunch w R cfg_gpu_64_s2) init ∧
    Completes (gemmLaunch w R cfg_gpu_64_s2) init ∧
    Safe (gemmLaunch w R cfg_gpu_128_s3) init ∧
    Completes (gemmLaunch w R cfg_gpu_128_s3) init ∧
    DistEquiv (gemmLaunch w R cfg_gpu_64_s2) (gemmLaunch w R cfg_gpu_128_s3) init
      (observeC sh256x256x128) := by
  have h := tilelang_gemm_params_equiv w R cfg_gpu_64_s2 cfg_gpu_128_s3 init
  exact ⟨h.2.1.2.2.1, h.2.1.2.2.2.2, h.2.2.1.2.2.1, h.2.2.1.2.2.2.2, h.2.2.2.1⟩

/-! ## Negative Control 1: Missing `blockM ∣ M` divisibility (floor-truncated M-grid) -/

/-- `3 × 2 × 2` problem shape where `blockM = 2` does NOT divide `M = 3`. -/
def sh3x2x2 : GemmShape where
  M := 3
  N := 2
  K := 2
  hM := by decide
  hN := by decide
  hK := by decide

/-- `2 × 2 × 2` sub-shape corresponding to the floor-truncated `gridM = 3 / 2 = 1` launch of
`sh3x2x2` with `blockM = 2` (same row strides `N = 2, K = 2`, dropping tail row `r = 2`). -/
def sh2x2x2 : GemmShape where
  M := 2
  N := 2
  K := 2
  hM := by decide
  hN := by decide
  hK := by decide

/-- Valid admitted configuration of `sh3x2x2`: `(BM=1, BN=2, BK=2, numStages=1)`. -/
def cfg3x2x2_valid : GemmConfig sh3x2x2 where
  blockM := 1
  blockN := 2
  blockK := 2
  numStages := 1
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- Floor-truncated `gridM = 3 / 2 = 1` configuration with `BM = 2` (`2 ∤ 3`). -/
def cfg2x2x2_truncM : GemmConfig sh2x2x2 where
  blockM := 2
  blockN := 2
  blockK := 2
  numStages := 1
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- All-ones `A` and `B`, zero-initialized `C` initial state for negative controls. -/
def allOnesInit : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space == .global 0 && p.region == ⟨"A"⟩ then ⟨.fp16, some 1⟩
      else if p.space == .global 0 && p.region == ⟨"B"⟩ then ⟨.fp16, some 1⟩
      else ⟨.fp16, some 0⟩ }

/-- **Negative Control 1 (`blockM ∣ M` is load-bearing):**
For `M = 3, N = 2, K = 2`, `2 ∤ 3`, so a floor-divided grid `gridM = 3 / 2 = 1` with `blockM = 2`
completes and leaves `C[2, 0] = 0`, whereas the admitted `(1, 2, 2, 1)` launch completes with
`C[2, 0] = 2`. Therefore `¬ DistEquiv` holds on `observeC sh3x2x2`. -/
theorem truncatedM_not_equiv :
    ¬ (2 ∣ sh3x2x2.M) ∧
    (∃ sched₁ f₁,
      Run (gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM)
        ((gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM).initial allOnesInit) sched₁ f₁ ∧
      Complete f₁ ∧
      f₁.mem.cell (addrC sh3x2x2 2 0) = .of .fp16 (some 0)) ∧
    (∀ sched₂ f₂,
      Run (gemmLaunch concreteCellWrites .triv cfg3x2x2_valid)
        ((gemmLaunch concreteCellWrites .triv cfg3x2x2_valid).initial allOnesInit) sched₂ f₂ →
      Complete f₂ →
      f₂.mem.cell (addrC sh3x2x2 2 0) = .of .fp16 (some 2)) ∧
    ¬ DistEquiv (gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM)
        (gemmLaunch concreteCellWrites .triv cfg3x2x2_valid) allOnesInit (observeC sh3x2x2) := by
  have hnotDiv : ¬ (2 ∣ sh3x2x2.M) := by decide
  have hValidOut : ∀ sched₂ f₂,
      Run (gemmLaunch concreteCellWrites .triv cfg3x2x2_valid)
        ((gemmLaunch concreteCellWrites .triv cfg3x2x2_valid).initial allOnesInit) sched₂ f₂ →
      Complete f₂ →
      f₂.mem.cell (addrC sh3x2x2 2 0) = .of .fp16 (some 2) := by
    intro sched₂ f₂ r₂ c₂
    have hg := (gemmLaunch_complete_global concreteCellWrites .triv cfg3x2x2_valid allOnesInit r₂ c₂).1
      ⟨2, by decide⟩ ⟨0, by decide⟩
    rw [hg]
    simp [gemmSpecCell, gemmSpecReal, sh3x2x2, aVal, bVal, addrA, addrB, allOnesInit,
      readFloat, MemCell.readAs, FloatDType.toWithBot, RoundingModel.triv, MemCell.of]
  obtain ⟨sched₁, f₁, r₁, c₁, _⟩ := gemmLaunch_completes concreteCellWrites .triv cfg2x2x2_truncM allOnesInit
  have hnotMem : addrC sh3x2x2 2 0 ∉ matCSet sh2x2x2 := by
    rintro ⟨r, hr, c, hc, h⟩
    have hoff := congrArg Addr.offset h
    simp [addrC, sh3x2x2, sh2x2x2] at hoff
    simp only [sh2x2x2] at hr hc
    omega
  have hBadCell : f₁.mem.cell (addrC sh3x2x2 2 0) = .of .fp16 (some 0) := by
    rw [(gemmLaunch_complete_global concreteCellWrites .triv cfg2x2x2_truncM allOnesInit r₁ c₁).2.1
      (addrC sh3x2x2 2 0) rfl hnotMem]
    simp [allOnesInit, addrC, MemCell.of]
  refine ⟨hnotDiv, ⟨sched₁, f₁, r₁, c₁, hBadCell⟩, hValidOut, fun hEq => ?_⟩
  have hOut₁ : CompleteOutput (gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM) allOnesInit
      (observeC sh3x2x2) (observeC sh3x2x2 f₁.mem.cell) :=
    ⟨sched₁, f₁, r₁, c₁, rfl⟩
  obtain ⟨sched₂, f₂, r₂, c₂, hobs⟩ := (hEq _).1 hOut₁
  have hcell := congrFun (congrFun hobs ⟨2, by decide⟩) ⟨0, by decide⟩
  simp only [observeC] at hcell
  rw [hBadCell, hValidOut sched₂ f₂ r₂ c₂] at hcell
  have h20 : (2 : ℝ) = 0 := Option.some.inj (congrArg realValue hcell)
  norm_num at h20

/-! ## Negative Control 2: Missing `blockK ∣ K` divisibility (floor-truncated K-loop) -/

/-- `2 × 2 × 3` problem shape where `blockK = 2` does NOT divide `K = 3`. -/
def sh2x2x3 : GemmShape where
  M := 2
  N := 2
  K := 3
  hM := by decide
  hN := by decide
  hK := by decide

/-- Valid admitted configuration of `sh2x2x3`: `(BM=2, BN=2, BK=1, numStages=2)`. -/
def cfg2x2x3_valid : GemmConfig sh2x2x3 where
  blockM := 2
  blockN := 2
  blockK := 1
  numStages := 2
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := by decide
  hBN_div := by decide
  hBK_div := by decide

/-- Per-CTA `GemmTileConfig` for `sh2x2x3` with `blockK = 2` (`2 ∤ 3`), floor-truncated to
`numKTiles = 3 / 2 = 1` K-tile (reads `A[0..1, 0..1]` with stride `K = 3` and `B[0..1, 0..1]`
with stride `N = 2`, dropping `k = 2`). -/
def truncKTileCfg : GemmTileConfig where
  cta := GemmConfig.ctaOf 0 0
  blockM := 2; blockN := 2; blockK := 2
  inputDType := .fp16; accumDType := .fp32
  transA := false; transB := false
  tileA kt := { base := ⟨.global 0, ⟨"A"⟩, kt * 2⟩, axes := [⟨2, 3⟩, ⟨2, 1⟩], dtype := .fp16 }
  tileB kt := { base := ⟨.global 0, ⟨"B"⟩, kt * 4⟩, axes := [⟨2, 2⟩, ⟨2, 1⟩], dtype := .fp16 }
  accumName := ⟨"C_local"⟩
  tileC := { base := ⟨.global 0, ⟨"C"⟩, 0⟩, axes := [⟨2, 2⟩, ⟨2, 1⟩], dtype := .fp16 }
  tileA_global _ := rfl
  tileB_global _ := rfl
  tileC_global := rfl

/-- Single-CTA launch running `truncKTileCfg` for only `numKTiles = 3 / 2 = 1` K-tile. -/
def truncatedKLaunch (w : CellWrites) (R : RoundingModel) : Launch Unit where
  program a :=
    ⟨fun _ =>
      if a = .cta (GemmConfig.ctaOf 0 0) then
        ⟨.cta (GemmConfig.ctaOf 0 0),
         fun σ => truncKTileCfg.runPipelinedKernel R supportConservative 1 1 σ,
         fun _ => (truncKTileCfg.tileA 0).cells ∪ (truncKTileCfg.tileB 0).cells,
         fun _ => truncKTileCfg.tileC.cells ∪ truncKTileCfg.accumC.cells ∪
           (truncKTileCfg.sharedA 0).cells ∪ (truncKTileCfg.sharedB 0).cells⟩
      else noopSegment a,
     fun _ _ => .finish⟩
  start a := if a = .cta (GemmConfig.ctaOf 0 0) then some () else none
  symm _ := false
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem truncK_runs_and_outputs_two :
    ∃ σ', truncKTileCfg.runPipelinedKernel .triv supportConservative 1 1 allOnesInit = some σ' ∧
      σ'.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 2) := by
  -- Use `pipelinedGemmKernel_eq_serialGemmKernel` to evaluate the 1-iteration serial kernel directly.
  have hclear_pre : FillOk (.cta truncKTileCfg.cta) truncKTileCfg.accumC
      (MemCell.of truncKTileCfg.accumC.dtype
        (BlockState.defaultCarrier truncKTileCfg.accumC.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [truncKTileCfg, GemmTileConfig.accumC, Accessible, Agent.within, Agent.cta?]
  have hcl_s : ((clearContract (.cta truncKTileCfg.cta) truncKTileCfg.accumC).run allOnesInit).isSome =
      true := by simp [clearContract, fillContract, writeContract, Contract.run, hclear_pre]
  obtain ⟨σ0, hcl⟩ := Option.isSome_iff_exists.1 hcl_s
  have hcA_s : ((copyContract .triv (.cta truncKTileCfg.cta) (truncKTileCfg.tileA 0)
      (truncKTileCfg.sharedA 0)).run σ0).isSome = true := by
    rw [copyContract_run_isSome]; decide
  obtain ⟨σ1, hcA⟩ := Option.isSome_iff_exists.1 hcA_s
  have hcB_s : ((copyContract .triv (.cta truncKTileCfg.cta) (truncKTileCfg.tileB 0)
      (truncKTileCfg.sharedB 0)).run σ1).isSome = true := by
    rw [copyContract_run_isSome]; decide
  obtain ⟨σ2, hcB⟩ := Option.isSome_iff_exists.1 hcB_s
  have hg_s : ((gemmContract supportConservative (.cta truncKTileCfg.cta)
      (truncKTileCfg.sharedA 0) (truncKTileCfg.sharedB 0) truncKTileCfg.accumC
      (truncKTileCfg.sharedA 0).extents (truncKTileCfg.sharedB 0).extents
      truncKTileCfg.accumC.extents false false false).run σ2).isSome = true := by
    rw [gemmContract_run_isSome]; decide
  obtain ⟨σ3, hg⟩ := Option.isSome_iff_exists.1 hg_s
  have hep_s : ((copyContract .triv (.cta truncKTileCfg.cta) truncKTileCfg.accumC
      truncKTileCfg.tileC).run σ3).isSome = true := by
    rw [copyContract_run_isSome]; decide
  obtain ⟨σ_s, hep⟩ := Option.isSome_iff_exists.1 hep_s
  have hser : truncKTileCfg.runSerialKernel .triv supportConservative 1 allOnesInit = some σ_s := by
    unfold GemmTileConfig.runSerialKernel GemmTileConfig.runSerialLoop
    have hs1 : serialSteps 1 3 = [(0, 0), (0, 1), (0, 2)] := by decide
    have htA : truncKTileCfg.transA = false := rfl
    have htB : truncKTileCfg.transB = false := rfl
    rw [hs1, hcl]
    have hslot0 : GemmTileConfig.slot 0 0 = 0 := by decide
    simp [runSteps, GemmTileConfig.loopStep, runContractOpt, GemmTileConfig.loopContract,
      hslot0, htA, htB, hcA, hcB, hg, hep]
  obtain ⟨σ_p, hpip, hCeq, _⟩ :=
    truncKTileCfg.pipelinedGemmKernel_output_eq_serial .triv supportConservative
      supportConservative_versionInvariant 1 1 hser
  -- Compute `σ_s.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 2)`.
  have hfr0 : ∀ p, p.space = .global 0 → σ0.cell p = allOnesInit.cell p := fun p hp =>
    (clearContract_sound (.cta truncKTileCfg.cta) truncKTileCfg.accumC).frame hcl fun hw => by
      have hsp := Region.space_of_mem_cells hw
      rw [hp] at hsp; simp [truncKTileCfg, GemmTileConfig.accumC] at hsp
  have hfrA : ∀ p, p ∉ (truncKTileCfg.sharedA 0).cells → σ1.cell p = σ0.cell p := fun p hp =>
    (copyContract_sound .triv (.cta truncKTileCfg.cta) _ _).frame hcA fun hw =>
      hp (copyContract_writes_subset .triv (.cta truncKTileCfg.cta) _ _ σ0 hw)
  have hfrB : ∀ p, p ∉ (truncKTileCfg.sharedB 0).cells → σ2.cell p = σ1.cell p := fun p hp =>
    (copyContract_sound .triv (.cta truncKTileCfg.cta) _ _).frame hcB fun hw =>
      hp (copyContract_writes_subset .triv (.cta truncKTileCfg.cta) _ _ σ1 hw)
  have h0C : σ0.cell (truncKTileCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
    have hmem : truncKTileCfg.accumC.addrAt [0, 0] ∈ truncKTileCfg.accumC.cells := by
      rw [mem_cells, Region.addrs]; exact List.mem_map.2 ⟨[0, 0], mem_indices.2 (by decide), rfl⟩
    simpa [truncKTileCfg, GemmTileConfig.accumC, MemCell.of, BlockState.defaultCarrier] using
      clearContract_read (.cta truncKTileCfg.cta) hcl hmem
  have h2C : σ2.cell (truncKTileCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
    rw [hfrB _ (fun hm => by
          have hsp := Region.space_of_mem_cells hm
          simp [truncKTileCfg, GemmTileConfig.accumC, GemmTileConfig.sharedB, addrAt_space] at hsp),
        hfrA _ (fun hm => by
          have hsp := Region.space_of_mem_cells hm
          simp [truncKTileCfg, GemmTileConfig.accumC, GemmTileConfig.sharedA, addrAt_space] at hsp),
        h0C]
  have h2A : ∀ k < 2, σ2.cell (gemmA (truncKTileCfg.sharedA 0) false 0 k) = ⟨.fp16, some 1⟩ := by
    intro k hk
    rw [hfrB _ (fun hm => sharedAName_ne_sharedBName 0 0 (region_of_mem_cells hm))]
    have hselS : (truncKTileCfg.tileA 0).select ([0, k].map fun i => .point (Int.ofNat i)) =
        .ok { truncKTileCfg.tileA 0 with base := (truncKTileCfg.tileA 0).addrAt [0, k], axes := [] } :=
      select_points.2 ⟨by simp [truncKTileCfg, Region.extents, inBounds, hk], rfl⟩
    have hselD : (truncKTileCfg.sharedA 0).select ([0, k].map fun i => .point (Int.ofNat i)) =
        .ok { truncKTileCfg.sharedA 0 with base := (truncKTileCfg.sharedA 0).addrAt [0, k], axes := [] } :=
      select_points.2 ⟨by simp [truncKTileCfg, GemmTileConfig.sharedA, Region.extents,
        denseAxes_extents, inBounds, hk], rfl⟩
    have hr := copyContract_read_store .triv (.cta truncKTileCfg.cta) (sf := .fp16) (df := .fp16)
      rfl rfl rfl hcA hselS hselD
    change σ1.cell ((truncKTileCfg.sharedA 0).addrAt [0, k]) = _
    rw [hr, hfr0 _ rfl]
    simp [truncKTileCfg, Region.addrAt, allOnesInit, floatCell, readFloat, MemCell.readAs,
      MemCell.of, FloatDType.toWithBot, FloatDType.ofWithBot, RoundingModel.triv]
  have h2B : ∀ k < 2, σ2.cell (gemmB (truncKTileCfg.sharedB 0) false k 0) = ⟨.fp16, some 1⟩ := by
    intro k hk
    have hselS : (truncKTileCfg.tileB 0).select ([k, 0].map fun i => .point (Int.ofNat i)) =
        .ok { truncKTileCfg.tileB 0 with base := (truncKTileCfg.tileB 0).addrAt [k, 0], axes := [] } :=
      select_points.2 ⟨by simp [truncKTileCfg, Region.extents, inBounds, hk], rfl⟩
    have hselD : (truncKTileCfg.sharedB 0).select ([k, 0].map fun i => .point (Int.ofNat i)) =
        .ok { truncKTileCfg.sharedB 0 with base := (truncKTileCfg.sharedB 0).addrAt [k, 0], axes := [] } :=
      select_points.2 ⟨by simp [truncKTileCfg, GemmTileConfig.sharedB, Region.extents,
        denseAxes_extents, inBounds, hk], rfl⟩
    have hr := copyContract_read_store .triv (.cta truncKTileCfg.cta) (sf := .fp16) (df := .fp16)
      rfl rfl rfl hcB hselS hselD
    change σ2.cell ((truncKTileCfg.sharedB 0).addrAt [k, 0]) = _
    rw [hr, hfrA _ (fun hm => by
          have hsp := Region.space_of_mem_cells hm
          simp [truncKTileCfg, GemmTileConfig.sharedA, addrAt_space] at hsp),
        hfr0 _ rfl]
    simp [truncKTileCfg, Region.addrAt, allOnesInit, floatCell, readFloat, MemCell.readAs,
      MemCell.of, FloatDType.toWithBot, FloatDType.ofWithBot, RoundingModel.triv]
  have h3C : σ3.cell (truncKTileCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 2⟩ := by
    have hdims : gemmDims? (truncKTileCfg.sharedA 0) (truncKTileCfg.sharedB 0)
        truncKTileCfg.accumC false false = some (2, 2, 2) := by decide
    rw [gemmContract_read hg hdims (by decide : 0 < 2) (by decide : 0 < 2)]
    simp only [Bool.false_eq_true, ↓reduceIte, gemmDot,
      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil]
    rw [h2C, h2A 0 (by decide), h2A 1 (by decide), h2B 0 (by decide), h2B 1 (by decide)]
    simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
      truncKTileCfg, GemmTileConfig.accumC]
    have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
      fun _ _ => rfl
    have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
    have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
  have hser_C : σ_s.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 2) := by
    have hselS : truncKTileCfg.accumC.select ([0, 0].map fun i => .point (Int.ofNat i)) =
        .ok { truncKTileCfg.accumC with base := truncKTileCfg.accumC.addrAt [0, 0], axes := [] } :=
      select_points.2 ⟨by decide, rfl⟩
    have hselD : truncKTileCfg.tileC.select ([0, 0].map fun i => .point (Int.ofNat i)) =
        .ok { truncKTileCfg.tileC with base := truncKTileCfg.tileC.addrAt [0, 0], axes := [] } :=
      select_points.2 ⟨by decide, rfl⟩
    have hr := copyContract_read_store .triv (.cta truncKTileCfg.cta) (sf := .fp32) (df := .fp16)
      rfl rfl rfl hep hselS hselD
    have haddr : truncKTileCfg.tileC.addrAt [0, 0] = addrC sh2x2x3 0 0 := rfl
    rw [← haddr, hr, h3C]
    simp [floatCell, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot,
      FloatDType.ofWithBot, RoundingModel.triv]
  have hmemC : addrC sh2x2x3 0 0 ∈ truncKTileCfg.tileC.cells := by
    rw [mem_cells, Region.addrs]; exact List.mem_map.2 ⟨[0, 0], mem_indices.2 (by decide), rfl⟩
  exact ⟨σ_p, hpip, (hCeq _ hmemC).trans hser_C⟩

/-- **Negative Control 2 (`blockK ∣ K` is load-bearing):**
For `M = 2, N = 2, K = 3`, `2 ∤ 3`, so a floor-divided K-loop (`numKTiles = 3 / 2 = 1`) with
`blockK = 2` completes with `C[0, 0] = 2`, whereas the admitted `(2, 2, 1, 2)` launch completes
with `C[0, 0] = 3`. Therefore `¬ DistEquiv` holds on `observeC sh2x2x3`. -/
theorem truncatedK_not_equiv :
    ¬ (2 ∣ sh2x2x3.K) ∧
    (∃ sched₁ f₁,
      Run (truncatedKLaunch concreteCellWrites .triv)
        ((truncatedKLaunch concreteCellWrites .triv).initial allOnesInit) sched₁ f₁ ∧
      Complete f₁ ∧
      f₁.mem.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 2)) ∧
    (∀ sched₂ f₂,
      Run (gemmLaunch concreteCellWrites .triv cfg2x2x3_valid)
        ((gemmLaunch concreteCellWrites .triv cfg2x2x3_valid).initial allOnesInit) sched₂ f₂ →
      Complete f₂ →
      f₂.mem.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 3)) ∧
    ¬ DistEquiv (truncatedKLaunch concreteCellWrites .triv)
        (gemmLaunch concreteCellWrites .triv cfg2x2x3_valid) allOnesInit (observeC sh2x2x3) := by
  have hnotDiv : ¬ (2 ∣ sh2x2x3.K) := by decide
  have hValidOut : ∀ sched₂ f₂,
      Run (gemmLaunch concreteCellWrites .triv cfg2x2x3_valid)
        ((gemmLaunch concreteCellWrites .triv cfg2x2x3_valid).initial allOnesInit) sched₂ f₂ →
      Complete f₂ →
      f₂.mem.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 3) := by
    intro sched₂ f₂ r₂ c₂
    have hg := (gemmLaunch_complete_global concreteCellWrites .triv cfg2x2x3_valid allOnesInit r₂ c₂).1
      ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [hg]
    simp [gemmSpecCell, gemmSpecReal, sh2x2x3, aVal, bVal, addrA, addrB, allOnesInit,
      readFloat, MemCell.readAs, FloatDType.toWithBot, RoundingModel.triv, MemCell.of]
  obtain ⟨σ', hrunK, hval2⟩ := truncK_runs_and_outputs_two
  let a0 : Agent := .cta (GemmConfig.ctaOf 0 0)
  let Lbad := truncatedKLaunch concreteCellWrites .triv
  have hacc : ∀ p, p ∈ ((Lbad.program a0).segment ()).reads allOnesInit ∪
      ((Lbad.program a0).segment ()).writes allOnesInit →
      AccessibleAt Lbad.symm a0 p ∧ ¬ InFlight (Lbad.initial allOnesInit).trace p := by
    intro p hp
    refine ⟨?_, by simp [InFlight, Machine.trace, Launch.initial, Transfer.pending]⟩
    simp only [Lbad, truncatedKLaunch, a0, ite_true] at hp
    rcases hp with (hA | hB) | (((hC | hAcc) | hShA) | hShB)
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hA
      exact ⟨by rw [hsp]; trivial, by rw [hsp]; exact Or.inl rfl⟩
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hB
      exact ⟨by rw [hsp]; trivial, by rw [hsp]; exact Or.inl rfl⟩
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hC
      exact ⟨by rw [hsp]; trivial, by rw [hsp]; exact Or.inl rfl⟩
    · have hsp : p.space = .fragment (GemmConfig.ctaOf 0 0) := Region.space_of_mem_cells hAcc
      exact ⟨by rw [hsp]; simp [a0, Accessible, Agent.within, Agent.cta?], by rw [hsp]; trivial⟩
    · have hsp : p.space = .shared (GemmConfig.ctaOf 0 0) := Region.space_of_mem_cells hShA
      exact ⟨by rw [hsp]; simp [a0, Accessible, Agent.within, Agent.cta?], by rw [hsp]; trivial⟩
    · have hsp : p.space = .shared (GemmConfig.ctaOf 0 0) := Region.space_of_mem_cells hShB
      exact ⟨by rw [hsp]; simp [a0, Accessible, Agent.within, Agent.cta?], by rw [hsp]; trivial⟩
  have hstep : step Lbad (Lbad.initial allOnesInit) (.agent a0)
      { (Lbad.initial allOnesInit) with
        mem := σ'
        history := (Lbad.initial allOnesInit).history ++
          [.segment a0 (((Lbad.program a0).segment ()).reads allOnesInit)
            (((Lbad.program a0).segment ()).writes allOnesInit)]
        pc := Function.update (Lbad.initial allOnesInit).pc a0 none } :=
    step.segment (a := a0) (pc := ()) (seg := (Lbad.program a0).segment ())
      (by simp [Lbad, truncatedKLaunch, Launch.initial, a0]) rfl
      (by simp [Lbad, truncatedKLaunch, a0]) hacc
      (by simpa [Lbad, truncatedKLaunch, a0] using hrunK)
  have hcomp : Complete { (Lbad.initial allOnesInit) with
      mem := σ'
      history := (Lbad.initial allOnesInit).history ++
        [.segment a0 (((Lbad.program a0).segment ()).reads allOnesInit)
          (((Lbad.program a0).segment ()).writes allOnesInit)]
      pc := Function.update (Lbad.initial allOnesInit).pc a0 none } := by
    refine ⟨fun a => ?_, fun _ ho => by simp [Launch.initial] at ho⟩
    by_cases ha : a = a0
    · subst ha; simp
    · have ha' : a ≠ .cta (GemmConfig.ctaOf 0 0) := ha
      simp [Function.update_of_ne ha, Launch.initial, Lbad, truncatedKLaunch, ha']
  have hrunBad : Run Lbad (Lbad.initial allOnesInit) [.agent a0] _ := .cons hstep (.nil _)
  refine ⟨hnotDiv, ⟨_, _, hrunBad, hcomp, hval2⟩, hValidOut, fun hEq => ?_⟩
  have hOut₁ : CompleteOutput Lbad allOnesInit (observeC sh2x2x3) (observeC sh2x2x3 σ'.cell) :=
    ⟨_, _, hrunBad, hcomp, rfl⟩
  obtain ⟨sched₂, f₂, r₂, c₂, hobs⟩ := (hEq _).1 hOut₁
  have hcell := congrFun (congrFun hobs ⟨0, by decide⟩) ⟨0, by decide⟩
  simp only [observeC] at hcell
  rw [hval2, hValidOut sched₂ f₂ r₂ c₂] at hcell
  have h32 : (3 : ℝ) = 2 := Option.some.inj (congrArg realValue hcell)
  norm_num at h32

/-! ## Negative Control 3: Broken pipeline stage lists fail the A5.8 commutation obligation -/

/-- **Negative Control 3 (A5.8 pipeline stage obligation is load-bearing):**
Reordering `T.gemm` ahead of `T.copy` (`stage = [1, 1, 0]`) fails the commutation obligation
for EVERY `numStages : Nat`, and overlapping with a single shared buffer (`numStages = 1`,
`stage = [0, 0, 1]`) fails it concretely on `DistState`. -/
theorem bad_pipeline_stage_negative (numStages : Nat) :
    (ValidStageOrder 3 [0, 1, 2] [1, 1, 0] ∧
     ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 3 [0, 1, 2] [1, 1, 0]) →
       [y, x].Sublist (serialSteps 2 3) →
       Commutes (concreteGemmCfg.loopStep exactRounding supportConservative numStages) x y) ∧
    (ValidStageOrder 3 [0, 1, 2] [0, 0, 1] ∧
     ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 3 [0, 1, 2] [0, 0, 1]) →
       [y, x].Sublist (serialSteps 2 3) →
       Commutes (concreteGemmCfg.loopStep exactRounding supportConservative 1) x y) :=
  ⟨gemm_stage110_fails_obligation numStages, gemm_singleBuf_stage001_fails_obligation⟩

#axiomsClean cfg_1x4x1_s4_genuinely_reorders
#axiomsClean concrete_4x4x4_three_configs_equiv
#axiomsClean gpu_scale_256_equiv
#axiomsClean truncatedM_not_equiv
#axiomsClean truncatedK_not_equiv
#axiomsClean bad_pipeline_stage_negative

#print_trust_assumptions concrete_4x4x4_three_configs_equiv
#print_trust_assumptions gpu_scale_256_equiv
#print_trust_assumptions truncatedM_not_equiv
#print_trust_assumptions truncatedK_not_equiv
#print_trust_assumptions bad_pipeline_stage_negative

end
end VeriTile.Bench.Equiv.GemmParams
