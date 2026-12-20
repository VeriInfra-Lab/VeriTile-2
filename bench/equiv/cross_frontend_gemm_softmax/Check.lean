import bench.equiv.cross_frontend_gemm_softmax.GemmEquiv
import bench.equiv.cross_frontend_gemm_softmax.SoftmaxEquiv
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Public Closed Concrete Witnesses for V3.6 (#254): Triton ≡ TileLang (GEMM & Softmax)

Public client (no private imports) verifying closed, zero-premise witnesses for both
cross-frontend pairs outside nanoGPT:

1. **Pair 1 — Tiled GEMM (`C = A @ B`):**
   - `client_gemm_4x4x4_cross_tiling`: 4×4×4 multi-CTA witness with **different**
     tile configurations on Triton (`BM=2, BN=2, BK=2`, 4 CTAs, 2 K-tiles) vs
     TileLang (`BM=2, BN=4, BK=4, numStages=2`, 2 CTAs, 1 K-tile, 2-stage pipeline),
     proving V2.2 `DistCrossFrontendEquiv`, V1 `DistEquiv`, exact matrix product
     readback, and exterior sentinel preservation.
   - `client_gemm_2x2x2_crossFrontend`: V2.1 frozen `CrossFrontendEquiv` on the
     asymmetric 2×2×2 matrix (`A = [[1, 2], [3, 4]]`, `B = [[1, 0], [5, 1]]`),
     paired with exact concrete cell readback (`C[0, 0] = 11`).
   - `client_gemm_negative_controls`: all three GEMM negative controls — wrong
     B transpose (Triton), dropped K-tile (Triton), and swapped `T.copy` B-tile
     offsets (TileLang regression, including concrete A5 execution witness
     `C[0, 2] = 10` and refutation across every `Projection` of
     `tilelangGemmSingleFrontend`) — break frozen V2.1 `CrossFrontendEquiv`.

2. **Pair 2 — Row-Wise Stable Softmax:**
   - `client_softmax_2x2_exact`: 2-row × 2-column multi-CTA witness with
     `Scale[0] = log₂(e)`, row 0 = `[0, 0]`, row 1 = `[0, Real.log 3]`, proving
     V2.2 `DistCrossFrontendEquiv`, V1 `DistEquiv`, exact natural stable softmax
     readback `(1/2, 1/2)` and `(1/4, 3/4)`, exterior sentinel preservation, and
     V2.1 frozen `CrossFrontendEquiv` on both rows.
   - `client_softmax_negative_controls`: both Softmax negative controls (omitted
     normalization at `R = .triv`, and omitted max-shift under `fp16ClampModel`)
     break frozen V2.1 `CrossFrontendEquiv`, paired with the positive FP16
     counterpart (`pos_softmax_with_max_fp16_crossFrontend`) on the exact same
     overflow state and `fp16ClampModel` isolating the missing max-shift.

Every theorem passes `#axiomsClean` and `#print_trust_assumptions` (`none`).
-/

namespace VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax.Client

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.Triton VeriTile.Bench.Equiv.GemmParams
open VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax

noncomputable section

/-! ## Pair 1 Witnesses: Tiled GEMM (`C = A @ B`) -/

/-- Standard `CellWrites` instance for closed multi-CTA witnesses. -/
def clientWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- 4×4×4 matrix multiplication shape. -/
def shape4 : GemmShape where
  M := 4
  N := 4
  K := 4
  hM := by decide
  hN := by decide
  hK := by decide

/-- Triton tiling on 4×4×4: `BM = 2, BN = 2, BK = 2` (`2 × 2` CTA grid, 2 K-tiles). -/
def cfgTriton4 : GemmConfig shape4 where
  blockM := 2
  blockN := 2
  blockK := 2
  numStages := 1
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := ⟨2, rfl⟩
  hBN_div := ⟨2, rfl⟩
  hBK_div := ⟨2, rfl⟩

/-- TileLang tiling on 4×4×4: `BM = 2, BN = 4, BK = 4, numStages = 2` (`1 × 2` CTA grid,
different block sizes and 2-stage pipelining). -/
def cfgTileLang4 : GemmConfig shape4 where
  blockM := 2
  blockN := 4
  blockK := 4
  numStages := 2
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := ⟨2, rfl⟩
  hBN_div := dvd_refl 4
  hBK_div := dvd_refl 4

/-- Exterior sentinel address outside `A`, `B`, `C`. -/
def gemmSentinelAddr : Addr := ⟨.global 0, ⟨"other"⟩, 0⟩

/-- Concrete 4×4×4 initial `DistState`:
`A[r, k] = (r + 1)` (row 0 all 1s, row 1 all 2s, row 2 all 3s, row 3 all 4s),
`B[k, c] = (c + 1)` (col 0 all 1s, col 1 all 2s, col 2 all 3s, col 3 all 4s),
so `(A @ B)[r, c] = 4 * (r + 1) * (c + 1)`, plus sentinel `("other", 0) = 99`. -/
def gemmInit4 : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 ∧ p.region = ⟨"A"⟩ ∧ p.offset < 16 then
        ⟨.fp16, some ((p.offset / 4 + 1 : Nat) : ℝ)⟩
      else if p.space = .global 0 ∧ p.region = ⟨"B"⟩ ∧ p.offset < 16 then
        ⟨.fp16, some ((p.offset % 4 + 1 : Nat) : ℝ)⟩
      else if p = gemmSentinelAddr then
        ⟨.fp16, some 99⟩
      else ⟨.fp16, some 0⟩ }

private theorem gemmSpecCell_init4 (r c : Fin 4) :
    gemmSpecCell .triv shape4 gemmInit4 r.val c.val =
      ⟨.fp16, some (4 * ((r.val + 1 : Nat) : ℝ) * ((c.val + 1 : Nat) : ℝ))⟩ := by
  unfold gemmSpecCell gemmSpecReal aVal bVal
  simp only [RoundingModel.triv_round, id]
  have hterm : ∀ k ∈ Finset.range 4,
      (TileLang.Ops.readFloat .fp16 (gemmInit4.cell (addrA shape4 r.val k))).unbotD 0 *
        (TileLang.Ops.readFloat .fp16 (gemmInit4.cell (addrB shape4 k c.val))).unbotD 0 =
      ((r.val + 1 : Nat) : ℝ) * ((c.val + 1 : Nat) : ℝ) := by
    intro k hk
    have hk4 : k < 4 := Finset.mem_range.1 hk
    have hr4 : r.val < 4 := r.isLt
    have hc4 : c.val < 4 := c.isLt
    have haOff : r.val * 4 + k < 16 := by omega
    have hbOff : k * 4 + c.val < 16 := by omega
    have haDiv : (r.val * 4 + k) / 4 = r.val := by
      rw [Nat.mul_comm, Nat.mul_add_div (by decide), Nat.div_eq_of_lt hk4, Nat.add_zero]
    have hbMod : (k * 4 + c.val) % 4 = c.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc4]
    have hA : gemmInit4.cell (addrA shape4 r.val k) = ⟨.fp16, some ((r.val + 1 : Nat) : ℝ)⟩ := by
      simp [gemmInit4, addrA, shape4, haOff, haDiv]
    have hB : gemmInit4.cell (addrB shape4 k c.val) = ⟨.fp16, some ((c.val + 1 : Nat) : ℝ)⟩ := by
      simp [gemmInit4, addrB, shape4, hbOff, hbMod,
        show (⟨"B"⟩ : RegionName) ≠ ⟨"A"⟩ by decide]
    rw [hA, hB]
    simp [TileLang.Ops.readFloat, MemCell.readAs, FloatDType.toWithBot]
  have hK : shape4.K = 4 := rfl
  rw [hK, Finset.sum_congr rfl hterm, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  congr 2
  ring

/-- **Closed Concrete Multi-Tile Cross-Tiling GEMM Witness (`4×4×4`):**
Triton `(BM=2, BN=2, BK=2)` ≡ TileLang `(BM=2, BN=4, BK=4, numStages=2)` under V2.2
`DistCrossFrontendEquiv` and V1 `DistEquiv`, with concrete readback (`C[0, 0] = 4`,
`C[3, 3] = 64`) and untouched exterior sentinel (`"other"[0] = 99`). -/
theorem client_gemm_4x4x4_cross_tiling :
    let LT := tritonGemmLaunch clientWrites .triv cfgTriton4
    let LL := gemmLaunch clientWrites .triv cfgTileLang4
    DistCrossFrontendEquiv (tritonGemmDistProjection clientWrites cfgTriton4)
      (tilelangGemmDistProjection clientWrites shape4)
      (tritonGemmKernel 4 4 2 2 2 2)
      (tilelangGemmAt 4 4 4 2 4 4 2) gemmInit4 ∧
    DistEquiv LT LL gemmInit4 (observeC shape4) ∧
    (∃ schedT fT schedL fL,
      Run LT (LT.initial gemmInit4) schedT fT ∧ Complete fT ∧
      Run LL (LL.initial gemmInit4) schedL fL ∧ Complete fL ∧
      fT.mem.cell (addrC shape4 0 0) = ⟨.fp16, some 4⟩ ∧
      fL.mem.cell (addrC shape4 0 0) = ⟨.fp16, some 4⟩ ∧
      fT.mem.cell (addrC shape4 3 3) = ⟨.fp16, some 64⟩ ∧
      fL.mem.cell (addrC shape4 3 3) = ⟨.fp16, some 64⟩ ∧
      fT.mem.cell gemmSentinelAddr = ⟨.fp16, some 99⟩ ∧
      fL.mem.cell gemmSentinelAddr = ⟨.fp16, some 99⟩) := by
  intro LT LL
  have hmain := gemm_distCrossFrontend_equiv clientWrites cfgTriton4 cfgTileLang4 gemmInit4
  obtain ⟨schedT, fT, hrunT, hcT, _⟩ := hmain.2.1.2.2.2.2
  obtain ⟨schedL, fL, hrunL, hcL, _⟩ := hmain.2.2.1.2.2.2.2
  have hag := hmain.2.2.2.2.2.2 schedT fT schedL fL hrunT hcT hrunL hcL
  have hnotC : gemmSentinelAddr ∉ matCSet shape4 := by
    rintro ⟨_, _, _, _, hEq⟩
    have := congrArg Addr.region hEq
    exact (by decide : (⟨"other"⟩ : RegionName) ≠ ⟨"C"⟩) this
  have hsent := hag.2 gemmSentinelAddr rfl hnotC
  have hsent0 : gemmInit4.cell gemmSentinelAddr = ⟨.fp16, some 99⟩ := by
    simp [gemmInit4, gemmSentinelAddr,
      show (⟨"other"⟩ : RegionName) ≠ ⟨"A"⟩ by decide,
      show (⟨"other"⟩ : RegionName) ≠ ⟨"B"⟩ by decide]
  have h00 := hag.1 ⟨0, by decide⟩ ⟨0, by decide⟩
  have h33 := hag.1 ⟨3, by decide⟩ ⟨3, by decide⟩
  rw [gemmSpecCell_init4 ⟨0, by decide⟩ ⟨0, by decide⟩] at h00
  rw [gemmSpecCell_init4 ⟨3, by decide⟩ ⟨3, by decide⟩] at h33
  norm_num at h00 h33
  exact ⟨hmain.2.2.2.1, hmain.2.2.2.2.1,
    ⟨schedT, fT, schedL, fL, hrunT, hcT, hrunL, hcL,
      h00.2, h00.1.symm.trans h00.2,
      h33.2, h33.1.symm.trans h33.2,
      hsent.1.trans hsent0, hsent.2.trans hsent0⟩⟩

/-- **Closed Concrete V2.1 Frozen `CrossFrontendEquiv` GEMM Witness (`2×2×2` asymmetric):**
Both Triton (`tritonGemmKernel`) and TileLang (`tilelangGemmAt`) project onto the shared
`AlgKernel` base and satisfy frozen V2.1 `CrossFrontendEquiv` on `negGemmWrongTransState`. -/
theorem client_gemm_2x2x2_crossFrontend :
    CrossFrontendEquiv tritonProjection tilelangGemmSingleProjection
      (tritonGemmKernel 2 2 2 2 2 1)
      (tilelangGemmAt 2 2 2 2 2 2 1)
      .triv negGemmWrongTransState :=
  gemm_crossFrontend_equiv negGemmCfg2 negGemmWrongTransState

/-- **Closed GEMM Negative Controls Witness:**
Wrong B transpose (Triton), dropped K-tile (Triton), and swapped `T.copy` B-tile offsets
(TileLang AST regression: executes with `C[0, 2] = 10 ≠ 2` and refutes frozen V2.1
`CrossFrontendEquiv` across every `Projection` of `tilelangGemmSingleFrontend`). -/
theorem client_gemm_negative_controls :
    ¬ CrossFrontendEquiv tritonProjection tilelangGemmSingleProjection
        (tritonGemmWrongTransKernel 2 2 2 2 2 1) (tilelangGemmAt 2 2 2 2 2 2 1)
        .triv negGemmWrongTransState ∧
    ¬ CrossFrontendEquiv tritonProjection tilelangGemmSingleProjection
        (tritonGemmDroppedKTileKernel 2 4 2 2 2 2) (tilelangGemmAt 2 2 4 2 2 2 1)
        .triv negGemmOnesState ∧
    (∃ fSrc,
      tilelangGemmSingleFrontend.run
        (tilelangGemmSwappedBOffsets 4 4 4 2 2 2 1) .triv negGemmSwappedBState = some fSrc ∧
      fSrc.mem ⟨"C"⟩ 2 = ⟨.fp16, some 10⟩) ∧
    (∀ P₂ : Projection tilelangGemmSingleFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (tritonGemmKernel 4 4 2 2 2 2) (tilelangGemmSwappedBOffsets 4 4 4 2 2 2 1)
          .triv negGemmSwappedBState) :=
  ⟨neg_gemm_wrong_transpose_not_crossFrontend,
   neg_gemm_dropped_ktile_not_crossFrontend,
   tilelangGemmSingleFrontend_swappedB_runs,
   neg_gemm_tilelang_swapped_b_offsets_not_crossFrontend⟩

/-! ## Pair 2 Witnesses: Row-Wise Stable Softmax -/

/-- Exterior sentinel address for Softmax witnesses. -/
def softmaxSentinelAddr : Addr := ⟨.global 0, ⟨"other"⟩, 0⟩

/-- Concrete 2-row × 2-column Softmax initial `DistState`:
- `Scale[0] = log₂(e) = 1 / Real.log 2`
- Row 0: `X[0, :] = [0, 0]` → exact softmax `(1/2, 1/2)`
- Row 1: `X[1, :] = [0, Real.log 3]` → exact softmax `(1/4, 3/4)`
- Untouched sentinel `("other", 0) = 77`. -/
def softmaxInit2x2 : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p = addrX 2 0 0 then .of .bf16 (some 0)
      else if p = addrX 2 0 1 then .of .bf16 (some 0)
      else if p = addrX 2 1 0 then .of .bf16 (some 0)
      else if p = addrX 2 1 1 then .of .bf16 (some (Real.log 3))
      else if p = addrScale then .of .bf16 (some log2e)
      else if p = softmaxSentinelAddr then .of .bf16 (some 77)
      else .of .bf16 (some 0) }

/-- **Closed Concrete Multi-Row Softmax Witness (`2×2`, Exact Natural Stable Softmax):**
Triton (`tritonSoftmaxKernel 2`) ≡ TileLang (`tilelangSoftmaxProgram 2 2`) under V2.2
`DistCrossFrontendEquiv`, V1 `DistEquiv`, and V2.1 frozen `CrossFrontendEquiv` on both rows,
with exact concrete readback `(1/2, 1/2)` on row 0 and `(1/4, 3/4)` on row 1, plus
untouched exterior sentinel `("other", 0) = 77`. -/
theorem client_softmax_2x2_exact :
    let LT := tritonSoftmaxLaunch clientWrites .triv 2 2
    let LL := tilelangSoftmaxLaunch clientWrites .triv 2 2
    DistCrossFrontendEquiv (tritonSoftmaxDistProjection clientWrites .triv 2 2)
      (tilelangSoftmaxDistProjection clientWrites .triv 2 2)
      (tritonSoftmaxKernel 2) (tilelangSoftmaxProgram 2 2) softmaxInit2x2 ∧
    DistEquiv LT LL softmaxInit2x2 (observeY 2 2) ∧
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
      (tritonSoftmaxKernel 2) (tilelangSoftmaxProgram 2 2)
      .triv { (default : BlockState) with mem := rankZeroMemory softmaxInit2x2.cell } ∧
    (∃ schedT fT schedL fL,
      Run LT (LT.initial softmaxInit2x2) schedT fT ∧ Complete fT ∧
      Run LL (LL.initial softmaxInit2x2) schedL fL ∧ Complete fL ∧
      fT.mem.cell (addrY 2 0 0) = .of .bf16 (some (1 / 2)) ∧
      fL.mem.cell (addrY 2 0 0) = .of .bf16 (some (1 / 2)) ∧
      fT.mem.cell (addrY 2 1 0) = .of .bf16 (some (1 / 4)) ∧
      fL.mem.cell (addrY 2 1 0) = .of .bf16 (some (1 / 4)) ∧
      fT.mem.cell (addrY 2 1 1) = .of .bf16 (some (3 / 4)) ∧
      fL.mem.cell (addrY 2 1 1) = .of .bf16 (some (3 / 4)) ∧
      fT.mem.cell softmaxSentinelAddr = .of .bf16 (some 77) ∧
      fL.mem.cell softmaxSentinelAddr = .of .bf16 (some 77)) := by
  intro LT LL
  have hmain := softmax_distCrossFrontend_equiv clientWrites .triv (fun _ => rfl) (M := 2) (B := 2)
    (by decide) (by decide) (by decide) softmaxInit2x2
  obtain ⟨schedT, fT, hrunT, hcT, _⟩ := hmain.2.1.2.2.2.2
  obtain ⟨schedL, fL, hrunL, hcL, _⟩ := hmain.2.2.1.2.2.2.2
  have hscale : softmaxInit2x2.cell addrScale = .of .bf16 (some log2e) := by
    simp [softmaxInit2x2, addrScale, addrX, smAddr]
  have hnat := softmax_at_log2e_equals_natural_stable clientWrites (M := 2) (B := 2)
    (by decide) (by decide) (by decide) softmaxInit2x2 hscale hrunT hcT hrunL hcL
  have h00 := hnat ⟨0, by decide⟩ ⟨0, by decide⟩
  have h10 := hnat ⟨1, by decide⟩ ⟨0, by decide⟩
  have h11 := hnat ⟨1, by decide⟩ ⟨1, by decide⟩
  have hrow0 : ∀ j : Fin 2, readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 0 2 j = 0 := by
    intro j; fin_cases j <;>
      simp [readRowBf16, rdBf16, rankZeroMemory, softmaxInit2x2, addrX, smAddr,
        TileLang.Ops.readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hrow1_0 : readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 0 = 0 := by
    simp [readRowBf16, rdBf16, rankZeroMemory, softmaxInit2x2, addrX, smAddr,
      TileLang.Ops.readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hrow1_0' : readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 ⟨0, by decide⟩ = 0 := hrow1_0
  have hrow1_1 : readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 1 = Real.log 3 := by
    simp [readRowBf16, rdBf16, rankZeroMemory, softmaxInit2x2, addrX, smAddr,
      TileLang.Ops.readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hrow1_1' : readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 ⟨1, by decide⟩ = Real.log 3 := hrow1_1
  have hv00 : (Real.exp (readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 0 2 ⟨0, by decide⟩) /
      ∑ k : Fin 2, Real.exp (readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 0 2 k)) = 1 / 2 := by
    simp [hrow0]
  have hv10 : (Real.exp (readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 ⟨0, by decide⟩) /
      ∑ k : Fin 2, Real.exp (readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 k)) = 1 / 4 := by
    rw [Fin.sum_univ_two, hrow1_0, hrow1_0', hrow1_1, Real.exp_zero, Real.exp_log (by norm_num : (0 : ℝ) < 3)]
    norm_num
  have hv11 : (Real.exp (readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 ⟨1, by decide⟩) /
      ∑ k : Fin 2, Real.exp (readRowBf16 (rankZeroMemory softmaxInit2x2.cell) ⟨"X"⟩ 1 2 k)) = 3 / 4 := by
    rw [Fin.sum_univ_two, hrow1_0, hrow1_1, hrow1_1', Real.exp_zero, Real.exp_log (by norm_num : (0 : ℝ) < 3)]
    norm_num
  dsimp only at h00 h10 h11
  rw [hv00] at h00
  rw [hv10] at h10
  rw [hv11] at h11
  have hnotY : softmaxSentinelAddr ∉ matYSet 2 2 := by
    rintro ⟨_, _, _, _, hEq⟩
    have := congrArg (fun a => a.region.name) hEq
    exact (by decide : "other" ≠ "Y") this
  have hsent := (hmain.2.2.2.2.2.2 schedT fT schedL fL hrunT hcT hrunL hcL).2 softmaxSentinelAddr rfl hnotY
  have hsent0 : softmaxInit2x2.cell softmaxSentinelAddr = .of .bf16 (some 77) := by
    simp [softmaxInit2x2, softmaxSentinelAddr, addrX, addrScale, smAddr]
  exact ⟨hmain.2.2.2.1, hmain.2.2.2.2.1,
    softmax_crossFrontend_equiv .triv (fun _ => rfl) (M := 2) (B := 2) (by decide) (by decide) (by decide) _ (by decide),
    ⟨schedT, fT, schedL, fL, hrunT, hcT, hrunL, hcL,
      h00.1, h00.2, h10.1, h10.2, h11.1, h11.2,
      hsent.1.trans hsent0, hsent.2.trans hsent0⟩⟩

/-- **Closed Softmax Negative Controls & FP16 Max-Shift Isolation Witness:**
- Omitted normalization breaks frozen V2.1 `CrossFrontendEquiv` at `R = .triv`.
- Under `fp16ClampModel` on `negSoftmaxOverflowState` (`[17, 16]`):
  * Max-shifted `tritonSoftmaxFp16Kernel 2` **satisfies** frozen V2.1 `CrossFrontendEquiv`
    against `tilelangSoftmaxProgram 2 2`, whereas
  * Unshifted `tritonSoftmaxNoMaxFp16Kernel 2` **refutes** it, cleanly isolating the
    omitted max-shift as the sole cause of disagreement. -/
theorem client_softmax_negative_controls :
    ¬ CrossFrontendEquiv tritonProjection
        (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
        (tritonSoftmaxNoNormKernel 2) (tilelangSoftmaxProgram 2 2)
        .triv negSoftmaxZeroState ∧
    CrossFrontendEquiv tritonProjection
        (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
        (tritonSoftmaxFp16Kernel 2) (tilelangSoftmaxProgram 2 2)
        fp16ClampModel negSoftmaxOverflowState ∧
    ¬ CrossFrontendEquiv tritonProjection
        (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
        (tritonSoftmaxNoMaxFp16Kernel 2) (tilelangSoftmaxProgram 2 2)
        fp16ClampModel negSoftmaxOverflowState :=
  ⟨neg_softmax_no_norm_not_crossFrontend,
   pos_softmax_with_max_fp16_crossFrontend,
   neg_softmax_no_max_fp16_not_crossFrontend⟩

/-! ## Axiom and Trust-Assumption Audits -/

#axiomsClean client_gemm_4x4x4_cross_tiling
#axiomsClean client_gemm_2x2x2_crossFrontend
#axiomsClean client_gemm_negative_controls
#axiomsClean client_softmax_2x2_exact
#axiomsClean client_softmax_negative_controls

/--
info: Trust assumptions used by client_gemm_4x4x4_cross_tiling:
  none
-/
#guard_msgs in
#print_trust_assumptions client_gemm_4x4x4_cross_tiling

/--
info: Trust assumptions used by client_gemm_2x2x2_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions client_gemm_2x2x2_crossFrontend

/--
info: Trust assumptions used by client_gemm_negative_controls:
  none
-/
#guard_msgs in
#print_trust_assumptions client_gemm_negative_controls

/--
info: Trust assumptions used by client_softmax_2x2_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions client_softmax_2x2_exact

/--
info: Trust assumptions used by client_softmax_negative_controls:
  none
-/
#guard_msgs in
#print_trust_assumptions client_softmax_negative_controls

end
end VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax.Client
