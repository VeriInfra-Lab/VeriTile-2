import bench.tilelang.deepep_v1.GeneratedK22ParamLaunch

/-!
# K22 symbolic geometry for both parts of the grid (#2597)

Unsigned. The rank and expert bounds below quantify only over launched
CTAs. The source constants are preserved even on a short final block.
They do not bound the size of a token loop by the block width.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout

open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout

/-- Sufficient source-layout and signed evaluator bounds for these launch
obligations. The bound on smBegin pays for the negative rank-range
computation in expert block zero. The count bound pays for repeated top-k selections. -/
structure K22PShape (L : LayoutParams) : Prop where
  h256 : L.threads = 256
  h4 : L.expertsPerSM = 4
  h8 : L.ranksPerSM = 8
  hn : 0 < L.numRanks
  hdiv : L.numRanks ∣ L.numExperts
  hT : L.numTokens < int32Limit
  hTK : L.topK < 2^31
  hB : K22ExpertCountBound L
  hner : L.numExperts + 4 < 2^31
  hnr : L.numRanks + 256 ≤ 2^31
  hsm8 : L.smBegin * 8 ≤ 2^31

variable {L : LayoutParams}

theorem K22PShape.factory (h : K22PShape L) :
    FactoryBinding L L.topK L.numExperts L.numRanks L.numTokens :=
  factoryBinding_of L h.h256 h.h4 h.h8

theorem K22PShape.hSM (h : K22PShape L) : L.smBegin < L.numSMs := by
  have hr := L.rank_bx_bounds ⟨0, h.hn⟩
  exact lt_of_le_of_lt hr.1 hr.2

theorem K22PShape.hgrid (h : K22PShape L) : L.numSMs * 4 < 2^31 := by
  have := h.hsm8
  have := h.hnr
  rw [LayoutParams.numSMs, LayoutParams.rankSMs, h.h8]
  omega

theorem K22PShape.hg (h : K22PShape L) : L.numSMs < int32Limit := by
  have := h.hgrid
  unfold int32Limit
  omega

theorem K22PShape.hb (h : K22PShape L) {bx : Nat} (hb : bx < L.numSMs) :
    bx * 4 + 4 < 2^31 := by
  have := h.hgrid
  omega

theorem K22PShape.hLb (h : K22PShape L) (bx : Nat) (hs : L.smBegin ≤ bx) (hb : bx < L.numSMs) :
    L.rankBegin bx + 256 < 2^31 ∧ L.rankCount bx ≤ 8 ∧
      L.rankBegin bx + L.rankCount bx ≤ L.numRanks := by
  have hr := L.rankBegin_lt_numRanks hs hb
  have hn := h.hnr
  refine ⟨by omega, h.h8 ▸ L.rankCount_le_ranksPerSM bx, ?_⟩
  unfold LayoutParams.rankCount LayoutParams.rankEnd
  omega

/-- The last (possibly partial) CTA never reaches beyond the factory's
expert count. No assumption on the product for arbitrary natural bx. -/
theorem K22PShape.hREb (h : K22PShape L) (bx : Nat) (hs : L.smBegin ≤ bx) (hb : bx < L.numSMs) :
    (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31 := by
  calc
    _ ≤ L.numRanks * L.expertsPerRank :=
      Nat.mul_le_mul_right _ (h.hLb bx hs hb).2.2
    _ = L.numExperts := Nat.mul_div_cancel' h.hdiv
    _ < 2^31 := by have := h.hner; omega

theorem k22P_hmatch {world rank bx i : Nat} (hs : bx < L.smBegin) (hi : i < 256) :
    K22Matched (k22PThreads L world rank fun _ => Bool.true)
      (.thread (Layout.layoutCta rank bx) (i / 32) i) :=
  k22PThreads_matched.2 ⟨rfl, lt_of_lt_of_le hs (Nat.le_add_right _ _), hi⟩

theorem k22P_hall (L : LayoutParams) (world rank : Nat) :
    ∀ bx, L.smBegin ≤ bx → bx < L.numSMs → ∀ t, t < 256 → ∃ o : ScaleArgs,
      k22PThreads L world rank (fun _ => Bool.true) o.threadAgent = some o ∧
      o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t :=
  fun _ _ hb _ ht => k22PThreads_matched.2 ⟨rfl, hb, ht⟩

/-- Two rank blocks (8 + 3), nine expert blocks (8 × 4 + 1), and more
tokens than threads. The final top-k element has offset 770. -/
def k22PTail : LayoutParams :=
  { numRanks := 11, numTokens := 257, numExperts := 33, topK := 3, threads := 256,
    hThreads := by decide, hExpertsPerSMLe := by decide, hRanksPerSMLe := by decide,
    topkIdx := fun t j => ((t.val + j.val) % 33 : Nat) }

theorem k22PTail_shape : K22PShape k22PTail := by
  constructor <;> first | decide | unfold K22ExpertCountBound; decide

theorem k22PTail_checks :
    k22PTail.expertCount 8 = 1 ∧ k22PTail.rankCount 10 = 3 ∧
    K22Matched (k22PThreads k22PTail 1 0 fun _ => Bool.true)
      (.thread (Layout.layoutCta 0 10) 7 255) ∧
    ¬ K22Matched (k22PThreads k22PTail 1 0 fun _ => Bool.true)
      (.thread (Layout.layoutCta 0 11) 7 255) ∧
    (k22PMem k22PTail 1 0).cell ⟨.global 0, "topk_idx", 770⟩ = .of .int 27 := by
  refine ⟨rfl, rfl, ?_, ?_, rfl⟩
  · exact k22PThreads_matched (tx := 255) |>.2 ⟨rfl, by decide, by decide⟩
  · exact fun h => absurd (k22PThreads_matched (tx := 255) |>.1 h).2.1 (by decide)

#axiomsClean K22PShape.hREb
#axiomsClean k22P_hall
#axiomsClean k22PTail_shape
#axiomsClean k22PTail_checks

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
