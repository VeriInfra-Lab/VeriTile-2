import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Pure Mathematical Specification for TileLang Fused MoE (`#192`)

This file defines the hand-written mathematical specification of the DeepSeek-style SwiGLU
MoE expert computations implemented by `example_fusedmoe_tilelang.py`
(`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`, transcribed in `Kernels.lean`):

1. **Activation (`siluExp2`)**: exact real-valued SiLU with `exp2` base and the kernel's
   literal scale `1.44269504` (`siluScale`):
   `siluExp2(x) = x / (1 + 2^(-x * 1.44269504))`.
2. **Shared MoE (`sharedMoEStage1Spec`, `sharedMoEStage2Spec`, `sharedMoESpec`)**:
   - Stage 1: `up_logits[t, e] = (input[t] · shared_W_up[e]) * siluExp2(input[t] · shared_W_gate[e])`.
   - Stage 2: `output[t, h] = up_logits[t] · shared_W_down[h]`.
3. **Routed MoE (`routedMoEStage1Spec`, `routedMoEStage2Spec`, `routedMoESpec`)**:
   - Each sorted/grouped token row `r < groupSum` belongs to expert `expertOfRow r < nExperts`.
   - Stage 1: `up_logits[r, e] = (input[r] · routed_expert_up[g, e]) * siluExp2(input[r] · routed_expert_gate[g, e])`.
   - Stage 2: `output[r, h] = (up_logits[r] · routed_expert_down[g, h]) * routed_expert_weights[r]`.
4. **Grouped-GEMM Routing Table (`RoutingTable`, `ValidRouting`, `buildRoutingTable`)**:
   - Captures the exact padded-CTA tiling partition (`group_sizes`, `group_offsets`,
     `group_padded_offsets`, `group_idx_for_bx`, `M = ceil(group_sum / block_token) + n_experts`).
   - Proves row bounds, cross-CTA disjointness, unique row ownership, and full coverage for
     arbitrary `groupSizes : Fin nExperts → Nat` (including empty experts and non-multiples
     of `blockToken`), plus a constructive `buildRoutingTable_valid` theorem matching the host
     table construction of `example_fusedmoe_tilelang.py` L361–382.
5. **Symbolic wrong-expert-index negative specifications**:
   - Proves that indexing expert weights with a wrong expert `g' ≠ expertOfRow r` disagrees
     with `routedMoESpec` whenever the two experts' outputs differ at row `r`. -/
namespace VeriTile.Bench.TileLang.FusedMoE.Contract

open BigOperators

/-! ## 1. `exp2`-Based SiLU Activation -/

/-- The exact decimal constant `1.44269504` (`≈ log₂(e)`) used in `example_fusedmoe_tilelang.py`. -/
noncomputable def siluScale : ℝ := (144269504 : ℝ) / 100000000

theorem siluScale_eq_ofScientific :
    (OfScientific.ofScientific 144269504 true 8 : ℝ) = siluScale := by
  unfold siluScale
  norm_num [OfScientific.ofScientific]

/-- Exact real-valued `exp2`-SiLU matching `x * (1.0 / (1.0 + T.exp2(-x * scale)))`. -/
noncomputable def siluExp2 (x : ℝ) : ℝ :=
  x * (1 / (1 + Real.exp ((-x * siluScale) * Real.log 2)))

theorem siluExp2_denom_pos (x : ℝ) :
    0 < 1 + Real.exp ((-x * siluScale) * Real.log 2) := by
  linarith [Real.exp_pos ((-x * siluScale) * Real.log 2)]

theorem siluExp2_denom_ne_zero (x : ℝ) :
    1 + Real.exp ((-x * siluScale) * Real.log 2) ≠ 0 :=
  ne_of_gt (siluExp2_denom_pos x)

theorem siluExp2_eq_rpow (x : ℝ) :
    siluExp2 x = x * (1 / (1 + (2 : ℝ) ^ (-x * siluScale))) := by
  unfold siluExp2
  rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2), mul_comm (Real.log 2)]

theorem siluExp2_zero : siluExp2 0 = 0 := by
  simp [siluExp2]

theorem siluExp2_pos {x : ℝ} (hx : 0 < x) : 0 < siluExp2 x := by
  unfold siluExp2
  exact mul_pos hx (one_div_pos.mpr (siluExp2_denom_pos x))

/-! ## 2. Single-Expert SwiGLU MLP Specification -/

/-- Gate projection logit `x · wGate[e]` (`transpose_B = True`). -/
noncomputable def gateLogit {dhidden dexpert : Nat}
    (x : Fin dhidden → ℝ) (wGate : Fin dexpert → Fin dhidden → ℝ) (e : Fin dexpert) : ℝ :=
  ∑ k : Fin dhidden, x k * wGate e k

/-- Up projection logit `x · wUp[e]` (`transpose_B = True`). -/
noncomputable def upLogit {dhidden dexpert : Nat}
    (x : Fin dhidden → ℝ) (wUp : Fin dexpert → Fin dhidden → ℝ) (e : Fin dexpert) : ℝ :=
  ∑ k : Fin dhidden, x k * wUp e k

/-- Stage 1 output of a single SwiGLU expert: `upLogit * siluExp2(gateLogit)`. -/
noncomputable def expertStage1Spec {dhidden dexpert : Nat}
    (x : Fin dhidden → ℝ)
    (wGate wUp : Fin dexpert → Fin dhidden → ℝ)
    (e : Fin dexpert) : ℝ :=
  upLogit x wUp e * siluExp2 (gateLogit x wGate e)

/-- Stage 2 output of a single SwiGLU expert: down projection `u · wDown[h]` (`transpose_B = True`). -/
noncomputable def expertStage2Spec {dhidden dexpert : Nat}
    (u : Fin dexpert → ℝ)
    (wDown : Fin dhidden → Fin dexpert → ℝ)
    (h : Fin dhidden) : ℝ :=
  ∑ e : Fin dexpert, u e * wDown h e

/-- End-to-end SwiGLU expert computation `(siluExp2(x @ W_gateᵀ) ⊙ (x @ W_upᵀ)) @ W_downᵀ`. -/
noncomputable def swigluExpertSpec {dhidden dexpert : Nat}
    (x : Fin dhidden → ℝ)
    (wGate wUp : Fin dexpert → Fin dhidden → ℝ)
    (wDown : Fin dhidden → Fin dexpert → ℝ)
    (h : Fin dhidden) : ℝ :=
  expertStage2Spec (expertStage1Spec x wGate wUp) wDown h

/-! ## 3. Shared MoE Specification (`moe_forward_tilelang_shared`) -/

noncomputable def sharedMoEStage1Spec {numTokens dhidden dexpert : Nat}
    (input : Fin numTokens → Fin dhidden → ℝ)
    (wGate wUp : Fin dexpert → Fin dhidden → ℝ)
    (t : Fin numTokens) (e : Fin dexpert) : ℝ :=
  expertStage1Spec (input t) wGate wUp e

noncomputable def sharedMoEStage2Spec {numTokens dhidden dexpert : Nat}
    (upLogits : Fin numTokens → Fin dexpert → ℝ)
    (wDown : Fin dhidden → Fin dexpert → ℝ)
    (t : Fin numTokens) (h : Fin dhidden) : ℝ :=
  expertStage2Spec (upLogits t) wDown h

noncomputable def sharedMoESpec {numTokens dhidden dexpert : Nat}
    (input : Fin numTokens → Fin dhidden → ℝ)
    (wGate wUp : Fin dexpert → Fin dhidden → ℝ)
    (wDown : Fin dhidden → Fin dexpert → ℝ)
    (t : Fin numTokens) (h : Fin dhidden) : ℝ :=
  swigluExpertSpec (input t) wGate wUp wDown h

theorem sharedMoESpec_eq_compose {numTokens dhidden dexpert : Nat}
    (input : Fin numTokens → Fin dhidden → ℝ)
    (wGate wUp : Fin dexpert → Fin dhidden → ℝ)
    (wDown : Fin dhidden → Fin dexpert → ℝ)
    (t : Fin numTokens) (h : Fin dhidden) :
    sharedMoEStage2Spec (sharedMoEStage1Spec input wGate wUp) wDown t h =
      sharedMoESpec input wGate wUp wDown t h := rfl

/-! ## 4. Routed MoE Specification (`moe_forward_tilelang_routed`) -/

noncomputable def routedMoEStage1Spec {groupSum nExperts dhidden dexpert : Nat}
    (input : Fin groupSum → Fin dhidden → ℝ)
    (wGate wUp : Fin nExperts → Fin dexpert → Fin dhidden → ℝ)
    (expertOfRow : Fin groupSum → Fin nExperts)
    (r : Fin groupSum) (e : Fin dexpert) : ℝ :=
  expertStage1Spec (input r) (wGate (expertOfRow r)) (wUp (expertOfRow r)) e

noncomputable def routedMoEStage2Spec {groupSum nExperts dhidden dexpert : Nat}
    (upLogits : Fin groupSum → Fin dexpert → ℝ)
    (wDown : Fin nExperts → Fin dhidden → Fin dexpert → ℝ)
    (routingWeights : Fin groupSum → ℝ)
    (expertOfRow : Fin groupSum → Fin nExperts)
    (r : Fin groupSum) (h : Fin dhidden) : ℝ :=
  expertStage2Spec (upLogits r) (wDown (expertOfRow r)) h * routingWeights r

noncomputable def routedMoESpec {groupSum nExperts dhidden dexpert : Nat}
    (input : Fin groupSum → Fin dhidden → ℝ)
    (wGate wUp : Fin nExperts → Fin dexpert → Fin dhidden → ℝ)
    (wDown : Fin nExperts → Fin dhidden → Fin dexpert → ℝ)
    (routingWeights : Fin groupSum → ℝ)
    (expertOfRow : Fin groupSum → Fin nExperts)
    (r : Fin groupSum) (h : Fin dhidden) : ℝ :=
  swigluExpertSpec (input r) (wGate (expertOfRow r)) (wUp (expertOfRow r))
    (wDown (expertOfRow r)) h * routingWeights r

theorem routedMoESpec_eq_compose {groupSum nExperts dhidden dexpert : Nat}
    (input : Fin groupSum → Fin dhidden → ℝ)
    (wGate wUp : Fin nExperts → Fin dexpert → Fin dhidden → ℝ)
    (wDown : Fin nExperts → Fin dhidden → Fin dexpert → ℝ)
    (routingWeights : Fin groupSum → ℝ)
    (expertOfRow : Fin groupSum → Fin nExperts)
    (r : Fin groupSum) (h : Fin dhidden) :
    routedMoEStage2Spec (routedMoEStage1Spec input wGate wUp expertOfRow)
      wDown routingWeights expertOfRow r h =
      routedMoESpec input wGate wUp wDown routingWeights expertOfRow r h := rfl

/-! ## 5. Grouped-GEMM Routing Table & Padded-CTA Tiling Theory -/

/-- Exact integer ceiling division matching `T.ceildiv(a, b)` and `math.ceil(a / b)` on `Nat`. -/
def moeCeilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

theorem moeCeilDiv_zero (b : Nat) : moeCeilDiv 0 b = 0 := by
  unfold moeCeilDiv
  cases b with
  | zero => rfl
  | succ k => simp [Nat.div_eq_of_lt]

theorem moeCeilDiv_mul_right {q b : Nat} (hb : 0 < b) :
    moeCeilDiv (q * b) b = q := by
  unfold moeCeilDiv
  cases q with
  | zero =>
    have : 0 * b = 0 := Nat.zero_mul b
    rw [this]; exact moeCeilDiv_zero b
  | succ m =>
    have h1 : (m + 1) * b + b - 1 = b * (m + 1) + (b - 1) := by
      rw [Nat.mul_comm]; omega
    rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega : b - 1 < b), Nat.add_zero]

theorem div_le_moeCeilDiv (a b : Nat) (hb : 0 < b) : a / b ≤ moeCeilDiv a b := by
  unfold moeCeilDiv
  exact Nat.div_le_div_right (by omega)

/-- Routed CTA grid row count `M = math.ceil(group_sum / block_token) + group_count` (`#1297`). -/
def routedGridM (groupSum nExperts blockToken : Nat) : Nat :=
  moeCeilDiv groupSum blockToken + nExperts

/-- The four routing-metadata arrays passed to `moe_forward_tilelang_routed`. -/
structure RoutingTable (nExperts gridM : Nat) where
  groupSizes : Fin nExperts → Nat
  groupOffsets : Fin nExperts → Nat
  groupPaddedOffsets : Fin nExperts → Nat
  groupIdxForBx : Fin gridM → Fin nExperts

namespace RoutingTable

/-- Padded-to-local offset `bx * blockToken - group_padded_offsets[cur_group_idx]` within the
current expert's slice. -/
def localOffset {nExperts gridM : Nat} (rt : RoutingTable nExperts gridM)
    (blockToken : Nat) (bx : Fin gridM) : Nat :=
  bx.val * blockToken - rt.groupPaddedOffsets (rt.groupIdxForBx bx)

/-- Unpadded start row `m_start` computed by CTA `bx`. -/
def mStart {nExperts gridM : Nat} (rt : RoutingTable nExperts gridM)
    (blockToken : Nat) (bx : Fin gridM) : Nat :=
  rt.localOffset blockToken bx + rt.groupOffsets (rt.groupIdxForBx bx)

/-- Number of active rows `actual_rows` computed by CTA `bx` (`0` for pure padding CTAs). -/
def actualRows {nExperts gridM : Nat} (rt : RoutingTable nExperts gridM)
    (blockToken : Nat) (bx : Fin gridM) : Nat :=
  min blockToken (rt.groupSizes (rt.groupIdxForBx bx) - rt.localOffset blockToken bx)

/-- Exact signed-integer formula matching `T.max(0, T.min(block_token, cur_group_size - (m_start_padded - group_padded_offsets[cur_group_idx])))`. -/
theorem actualRows_int_eq {nExperts gridM : Nat} (rt : RoutingTable nExperts gridM)
    (blockToken : Nat) (bx : Fin gridM) :
    max (0 : Int) (min (blockToken : Int)
      ((rt.groupSizes (rt.groupIdxForBx bx) : Int) - (rt.localOffset blockToken bx : Int))) =
      Int.ofNat (rt.actualRows blockToken bx) := by
  unfold actualRows
  simp only [Int.ofNat_eq_natCast]
  omega

end RoutingTable

/-- Admission invariants for a grouped-GEMM routing table over `groupSum` token rows and
`nExperts` experts tiled with `blockToken` rows per CTA. Arbitrary `groupSizes` (including
empty experts and non-multiples of `blockToken`) are admitted. -/
structure ValidRouting {nExperts gridM : Nat} (rt : RoutingTable nExperts gridM)
    (groupSum blockToken : Nat) : Prop where
  blockToken_pos : 0 < blockToken
  nExperts_pos : 0 < nExperts
  offsets_bound : ∀ g : Fin nExperts, rt.groupOffsets g + rt.groupSizes g ≤ groupSum
  offsets_disjoint : ∀ g₁ g₂ : Fin nExperts, g₁.val < g₂.val →
    rt.groupOffsets g₁ + rt.groupSizes g₁ ≤ rt.groupOffsets g₂
  offsets_cover : ∀ r : Fin groupSum, ∃ g : Fin nExperts,
    rt.groupOffsets g ≤ r.val ∧ r.val < rt.groupOffsets g + rt.groupSizes g
  padded_le_mstart : ∀ bx : Fin gridM,
    rt.groupPaddedOffsets (rt.groupIdxForBx bx) ≤ bx.val * blockToken
  covers_expert_row : ∀ (g : Fin nExperts) (t : Nat), t < rt.groupSizes g →
    ∃ (bx : Fin gridM) (i : Nat),
      rt.groupIdxForBx bx = g ∧
      i < rt.actualRows blockToken bx ∧
      rt.mStart blockToken bx + i = rt.groupOffsets g + t

namespace ValidRouting

variable {nExperts gridM groupSum blockToken : Nat}
variable {rt : RoutingTable nExperts gridM}

/-- Every active row written by CTA `bx` lies inside its expert's slice and `< groupSum`. -/
theorem row_in_expert_slice (hv : ValidRouting rt groupSum blockToken)
    (bx : Fin gridM) {i : Nat} (hi : i < rt.actualRows blockToken bx) :
    rt.groupOffsets (rt.groupIdxForBx bx) ≤ rt.mStart blockToken bx + i ∧
    rt.mStart blockToken bx + i <
      rt.groupOffsets (rt.groupIdxForBx bx) + rt.groupSizes (rt.groupIdxForBx bx) ∧
    rt.mStart blockToken bx + i < groupSum := by
  unfold RoutingTable.actualRows at hi
  unfold RoutingTable.mStart
  have hbound := hv.offsets_bound (rt.groupIdxForBx bx)
  omega

/-- Distinct CTAs `bx₁ ≠ bx₂` write strictly disjoint sets of token rows. -/
theorem disjoint_rows (hv : ValidRouting rt groupSum blockToken)
    {bx₁ bx₂ : Fin gridM} (hne : bx₁ ≠ bx₂)
    {i₁ i₂ : Nat}
    (h1 : i₁ < rt.actualRows blockToken bx₁)
    (h2 : i₂ < rt.actualRows blockToken bx₂) :
    rt.mStart blockToken bx₁ + i₁ ≠ rt.mStart blockToken bx₂ + i₂ := by
  by_cases hg : rt.groupIdxForBx bx₁ = rt.groupIdxForBx bx₂
  · have hbt := hv.blockToken_pos
    have hlt1 : i₁ < blockToken := Nat.lt_of_lt_of_le h1 (Nat.min_le_left _ _)
    have hlt2 : i₂ < blockToken := Nat.lt_of_lt_of_le h2 (Nat.min_le_left _ _)
    have hp1 := hv.padded_le_mstart bx₁
    have hp2 := hv.padded_le_mstart bx₂
    unfold RoutingTable.mStart RoutingTable.localOffset
    rw [hg] at hp1 ⊢
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with hlt | hgt
    · have hmul : (bx₁.val + 1) * blockToken ≤ bx₂.val * blockToken :=
        Nat.mul_le_mul_right blockToken hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
    · have hmul : (bx₂.val + 1) * blockToken ≤ bx₁.val * blockToken :=
        Nat.mul_le_mul_right blockToken hgt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      omega
  · have hr1 := hv.row_in_expert_slice bx₁ h1
    have hr2 := hv.row_in_expert_slice bx₂ h2
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hg) with hlt | hgt
    · have hd := hv.offsets_disjoint _ _ hlt
      omega
    · have hd := hv.offsets_disjoint _ _ hgt
      omega

/-- Unique expert owning token row `r < groupSum`. -/
theorem unique_expert (hv : ValidRouting rt groupSum blockToken)
    {r : Nat} {g₁ g₂ : Fin nExperts}
    (h1 : rt.groupOffsets g₁ ≤ r ∧ r < rt.groupOffsets g₁ + rt.groupSizes g₁)
    (h2 : rt.groupOffsets g₂ ≤ r ∧ r < rt.groupOffsets g₂ + rt.groupSizes g₂) :
    g₁ = g₂ := by
  by_contra hne
  rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with hlt | hgt
  · have := hv.offsets_disjoint g₁ g₂ hlt; omega
  · have := hv.offsets_disjoint g₂ g₁ hgt; omega

/-- Every token row `r : Fin groupSum` has a unique owning expert `expertOfRow r`. -/
noncomputable def expertOfRow (hv : ValidRouting rt groupSum blockToken)
    (r : Fin groupSum) : Fin nExperts :=
  Classical.choose (hv.offsets_cover r)

theorem expertOfRow_spec (hv : ValidRouting rt groupSum blockToken) (r : Fin groupSum) :
    rt.groupOffsets (hv.expertOfRow r) ≤ r.val ∧
    r.val < rt.groupOffsets (hv.expertOfRow r) + rt.groupSizes (hv.expertOfRow r) :=
  Classical.choose_spec (hv.offsets_cover r)

theorem expertOfRow_eq_of_mem (hv : ValidRouting rt groupSum blockToken)
    (r : Fin groupSum) {g : Fin nExperts}
    (h : rt.groupOffsets g ≤ r.val ∧ r.val < rt.groupOffsets g + rt.groupSizes g) :
    hv.expertOfRow r = g :=
  hv.unique_expert (hv.expertOfRow_spec r) h

/-- Every active row written by CTA `bx` is owned by `rt.groupIdxForBx bx`. -/
theorem expertOfRow_mStart_add (hv : ValidRouting rt groupSum blockToken)
    (bx : Fin gridM) {i : Nat} (hi : i < rt.actualRows blockToken bx) :
    hv.expertOfRow ⟨rt.mStart blockToken bx + i, (hv.row_in_expert_slice bx hi).2.2⟩ =
      rt.groupIdxForBx bx :=
  hv.expertOfRow_eq_of_mem _ ⟨(hv.row_in_expert_slice bx hi).1, (hv.row_in_expert_slice bx hi).2.1⟩

/-- Every token row `r : Fin groupSum` is covered by some CTA `bx` and active row `i < actualRows bx`
with `groupIdxForBx bx = expertOfRow r`. -/
theorem covers_row (hv : ValidRouting rt groupSum blockToken) (r : Fin groupSum) :
    ∃ (bx : Fin gridM) (i : Nat),
      rt.groupIdxForBx bx = hv.expertOfRow r ∧
      i < rt.actualRows blockToken bx ∧
      rt.mStart blockToken bx + i = r.val := by
  obtain ⟨hlo, hhi⟩ := hv.expertOfRow_spec r
  have ht : r.val - rt.groupOffsets (hv.expertOfRow r) < rt.groupSizes (hv.expertOfRow r) := by
    omega
  obtain ⟨bx, i, hg, hi, heq⟩ := hv.covers_expert_row (hv.expertOfRow r) _ ht
  refine ⟨bx, i, hg, hi, ?_⟩
  omega

end ValidRouting

/-! ## 6. Constructive Host Routing Table Builder (`example_fusedmoe_tilelang.py` L361–382) -/

/-- Prefix sum `∑_{i < k} f i`. -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => prefixSum f k + f k

theorem prefixSum_mono (f : Nat → Nat) {a b : Nat} (h : a ≤ b) :
    prefixSum f a ≤ prefixSum f b := by
  induction b with
  | zero =>
    have : a = 0 := by omega
    subst this; exact le_rfl
  | succ k ih =>
    by_cases ha : a = k + 1
    · subst ha; exact le_rfl
    · exact Nat.le_trans (ih (by omega)) (Nat.le_add_right _ _)

theorem prefixSum_add_le (f : Nat → Nat) {a b : Nat} (h : a < b) :
    prefixSum f a + f a ≤ prefixSum f b := by
  have h1 : prefixSum f (a + 1) ≤ prefixSum f b := prefixSum_mono f h
  simpa [prefixSum] using h1

theorem prefixSum_exists_bucket (f : Nat → Nat) {n r : Nat} (hr : r < prefixSum f n) :
    ∃ i < n, prefixSum f i ≤ r ∧ r < prefixSum f i + f i := by
  induction n with
  | zero => simp [prefixSum] at hr
  | succ k ih =>
    simp only [prefixSum] at hr
    by_cases hlt : r < prefixSum f k
    · obtain ⟨i, hi, hlo, hhi⟩ := ih hlt
      exact ⟨i, Nat.lt_succ_of_lt hi, hlo, hhi⟩
    · exact ⟨k, Nat.lt_succ_self k, by omega, hr⟩

/-- Sum of `groupSizes` over all `nExperts`. -/
def totalGroupSum {nExperts : Nat} (groupSizes : Fin nExperts → Nat) : Nat :=
  prefixSum (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) nExperts

/-- Padded block count per expert matching `math.ceil((counts[i] + 1) / block_token)`
(`example_fusedmoe_tilelang.py` L366): `groupSizes g / blockToken + 1`. -/
def expertPaddedBlocks {nExperts : Nat} (blockToken : Nat)
    (groupSizes : Fin nExperts → Nat) (i : Nat) : Nat :=
  if h : i < nExperts then groupSizes ⟨i, h⟩ / blockToken + 1 else 0

theorem expertPaddedBlocks_eq_ceil {c b : Nat} (hb : 0 < b) :
    moeCeilDiv (c + 1) b = c / b + 1 := by
  unfold moeCeilDiv
  have h1 : c + 1 + b - 1 = c + b := by omega
  rw [h1, Nat.add_div_right c hb]

private theorem prefixSum_paddedBlocks_le_aux (f : Nat → Nat) (b : Nat) (k : Nat) :
    prefixSum (fun i => f i / b) k * b ≤ prefixSum f k := by
  induction k with
  | zero => simp [prefixSum]
  | succ m ih =>
    simp only [prefixSum, Nat.add_mul]
    have hdiv : f m / b * b ≤ f m := by
      rw [Nat.mul_comm]; exact Nat.mul_div_le (f m) b
    omega

private theorem prefixSum_paddedBlocks_split {nExperts : Nat} (b : Nat)
    (gs : Fin nExperts → Nat) (k : Nat) (hk : k ≤ nExperts) :
    prefixSum (expertPaddedBlocks b gs) k =
      prefixSum (fun i => (if h : i < nExperts then gs ⟨i, h⟩ else 0) / b) k + k := by
  induction k with
  | zero => simp [prefixSum]
  | succ m ih =>
    have hm : m < nExperts := by omega
    simp only [prefixSum, ih (by omega), expertPaddedBlocks, hm, ↓reduceDIte]
    omega

/-- The total padded CTA count across all experts never exceeds
`routedGridM (totalGroupSum groupSizes) nExperts blockToken`. -/
theorem total_paddedBlocks_le_routedGridM {nExperts : Nat} (blockToken : Nat) (hb : 0 < blockToken)
    (groupSizes : Fin nExperts → Nat) :
    prefixSum (expertPaddedBlocks blockToken groupSizes) nExperts ≤
      routedGridM (totalGroupSum groupSizes) nExperts blockToken := by
  rw [prefixSum_paddedBlocks_split blockToken groupSizes nExperts le_rfl]
  unfold routedGridM totalGroupSum
  have hmul := prefixSum_paddedBlocks_le_aux
    (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) blockToken nExperts
  have hdiv : prefixSum (fun i => (if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) / blockToken)
      nExperts ≤
      prefixSum (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) nExperts / blockToken :=
    (Nat.le_div_iff_mul_le hb).mpr hmul
  have hceil := div_le_moeCeilDiv
    (prefixSum (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) nExperts)
    blockToken hb
  omega

/-- Find the largest expert index `g < nExperts` whose `paddedBlockOffset ≤ bx`
(matches `example_fusedmoe_tilelang.py` L375–379). -/
def findGroupIdx (paddedBlockOffsets : Nat → Nat) : (k : Nat) → (0 < k) → Nat → Fin k
  | 1, _, _ => ⟨0, by decide⟩
  | k + 2, _, bx =>
    if paddedBlockOffsets (k + 1) ≤ bx then
      ⟨k + 1, by omega⟩
    else
      let r := findGroupIdx paddedBlockOffsets (k + 1) (by omega) bx
      ⟨r.val, by omega⟩

private theorem findGroupIdx_le (f : Nat → Nat) (k : Nat) (hk : 0 < k) (bx : Nat) :
    prefixSum f (findGroupIdx (prefixSum f) k hk bx).val ≤ bx := by
  induction k with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero => simp [findGroupIdx, prefixSum]
    | succ m' =>
      unfold findGroupIdx
      split_ifs with hle
      · exact hle
      · exact ih (by omega)

private theorem findGroupIdx_eq_of_range (f : Nat → Nat) (k : Nat) (hk : 0 < k)
    {g : Nat} (hg : g < k) {bx : Nat}
    (hlo : prefixSum f g ≤ bx) (hhi : bx < prefixSum f (g + 1)) :
    (findGroupIdx (prefixSum f) k hk bx).val = g := by
  induction k with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero =>
      have : g = 0 := by omega
      subst this; rfl
    | succ m' =>
      unfold findGroupIdx
      by_cases heq : g = m' + 1
      · subst heq
        simp only [hlo, ↓reduceIte]
      · have hlt : g < m' + 1 := by omega
        have hnot : ¬ prefixSum f (m' + 1) ≤ bx := by
          have hmono : prefixSum f (g + 1) ≤ prefixSum f (m' + 1) :=
            prefixSum_mono f hlt
          omega
        simp only [hnot, ↓reduceIte]
        exact ih (by omega) hlt

/-- Constructive routing table matching `example_fusedmoe_tilelang.py` L361–382 for arbitrary
`groupSizes : Fin nExperts → Nat` and positive `blockToken`. -/
def buildRoutingTable {nExperts : Nat} (blockToken : Nat) (hn : 0 < nExperts)
    (groupSizes : Fin nExperts → Nat) :
    RoutingTable nExperts (routedGridM (totalGroupSum groupSizes) nExperts blockToken) where
  groupSizes := groupSizes
  groupOffsets := fun g =>
    prefixSum (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) g.val
  groupPaddedOffsets := fun g =>
    prefixSum (expertPaddedBlocks blockToken groupSizes) g.val * blockToken
  groupIdxForBx := fun bx =>
    findGroupIdx (prefixSum (expertPaddedBlocks blockToken groupSizes)) nExperts hn bx.val

/-- Universal validity of `buildRoutingTable` for EVERY `nExperts > 0`, EVERY `blockToken > 0`,
and EVERY `groupSizes : Fin nExperts → Nat` (including empty experts and non-multiples of
`blockToken`). -/
theorem buildRoutingTable_valid {nExperts : Nat} (blockToken : Nat)
    (hn : 0 < nExperts) (hb : 0 < blockToken) (groupSizes : Fin nExperts → Nat) :
    ValidRouting (buildRoutingTable blockToken hn groupSizes)
      (totalGroupSum groupSizes) blockToken where
  blockToken_pos := hb
  nExperts_pos := hn
  offsets_bound := fun g => by
    have h := prefixSum_add_le
      (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) g.isLt
    simpa [buildRoutingTable, totalGroupSum, g.isLt] using h
  offsets_disjoint := fun g₁ g₂ hlt => by
    have h := prefixSum_add_le
      (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) hlt
    simpa [buildRoutingTable, g₁.isLt] using h
  offsets_cover := fun r => by
    obtain ⟨i, hi, hlo, hhi⟩ := prefixSum_exists_bucket
      (fun i => if h : i < nExperts then groupSizes ⟨i, h⟩ else 0) r.isLt
    exact ⟨⟨i, hi⟩, hlo, by simpa [buildRoutingTable, hi] using hhi⟩
  padded_le_mstart := fun bx => by
    have h := findGroupIdx_le (expertPaddedBlocks blockToken groupSizes) nExperts hn bx.val
    exact Nat.mul_le_mul_right blockToken h
  covers_expert_row := fun g t ht => by
    dsimp [buildRoutingTable] at ht
    set pOff := prefixSum (expertPaddedBlocks blockToken groupSizes) g.val
    set bxVal := pOff + t / blockToken
    have htd : t / blockToken < groupSizes g / blockToken + 1 := by
      have := Nat.div_le_div_right (c := blockToken) (Nat.le_of_lt ht)
      omega
    have hbx_lt_next : bxVal < prefixSum (expertPaddedBlocks blockToken groupSizes) (g.val + 1) := by
      simp only [prefixSum, expertPaddedBlocks, g.isLt, ↓reduceDIte]
      have hge : (⟨g.val, g.isLt⟩ : Fin nExperts) = g := Fin.eta g g.isLt
      rw [hge]
      omega
    have hbx_lt_M : bxVal < routedGridM (totalGroupSum groupSizes) nExperts blockToken :=
      Nat.lt_of_lt_of_le
        (Nat.lt_of_lt_of_le hbx_lt_next
          (prefixSum_mono (expertPaddedBlocks blockToken groupSizes) g.isLt))
        (total_paddedBlocks_le_routedGridM blockToken hb groupSizes)
    let bx : Fin (routedGridM (totalGroupSum groupSizes) nExperts blockToken) := ⟨bxVal, hbx_lt_M⟩
    have hidx : (buildRoutingTable blockToken hn groupSizes).groupIdxForBx bx = g := by
      apply Fin.ext
      exact findGroupIdx_eq_of_range (expertPaddedBlocks blockToken groupSizes) nExperts hn
        g.isLt (Nat.le_add_right pOff _) hbx_lt_next
    have hloc : (buildRoutingTable blockToken hn groupSizes).localOffset blockToken bx =
        (t / blockToken) * blockToken := by
      unfold RoutingTable.localOffset
      rw [hidx]
      simp only [buildRoutingTable, bx, bxVal, pOff, Nat.add_mul]
      omega
    refine ⟨bx, t % blockToken, hidx, ?_, ?_⟩
    · unfold RoutingTable.actualRows
      rw [hidx, hloc]
      dsimp [buildRoutingTable]
      have hmod_lt : t % blockToken < blockToken := Nat.mod_lt t hb
      have hdiv_mod : (t / blockToken) * blockToken + t % blockToken = t := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod t blockToken
      omega
    · unfold RoutingTable.mStart
      rw [hidx, hloc]
      have hdiv_mod : (t / blockToken) * blockToken + t % blockToken = t := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod t blockToken
      omega

/-! ## 7. Symbolic Wrong-Expert-Index Negative Specifications -/

/-- Negative specification (Stage 1): evaluating a token row `r` with a wrong expert index `g'`
strictly disagrees with `routedMoEStage1Spec` whenever expert `g'` produces a different Stage-1
intermediate value than `expertOfRow r`. -/
theorem routedMoEStage1Spec_wrong_expert_ne {groupSum nExperts dhidden dexpert : Nat}
    (input : Fin groupSum → Fin dhidden → ℝ)
    (wGate wUp : Fin nExperts → Fin dexpert → Fin dhidden → ℝ)
    (expertOfRow : Fin groupSum → Fin nExperts)
    (r : Fin groupSum) (e : Fin dexpert) (g' : Fin nExperts)
    (hdiff : expertStage1Spec (input r) (wGate g') (wUp g') e ≠
      expertStage1Spec (input r) (wGate (expertOfRow r)) (wUp (expertOfRow r)) e) :
    expertStage1Spec (input r) (wGate g') (wUp g') e ≠
      routedMoEStage1Spec input wGate wUp expertOfRow r e :=
  hdiff

/-- Negative specification (end-to-end): evaluating a token row `r` with a wrong expert index `g'`
strictly disagrees with `routedMoESpec` whenever `routingWeights r ≠ 0` and expert `g'`'s
SwiGLU output differs from expert `expertOfRow r`'s output at `(r, h)`. -/
theorem routedMoESpec_wrong_expert_ne {groupSum nExperts dhidden dexpert : Nat}
    (input : Fin groupSum → Fin dhidden → ℝ)
    (wGate wUp : Fin nExperts → Fin dexpert → Fin dhidden → ℝ)
    (wDown : Fin nExperts → Fin dhidden → Fin dexpert → ℝ)
    (routingWeights : Fin groupSum → ℝ)
    (expertOfRow : Fin groupSum → Fin nExperts)
    (r : Fin groupSum) (h : Fin dhidden) (g' : Fin nExperts)
    (hw : routingWeights r ≠ 0)
    (hdiff : swigluExpertSpec (input r) (wGate g') (wUp g') (wDown g') h ≠
      swigluExpertSpec (input r) (wGate (expertOfRow r)) (wUp (expertOfRow r))
        (wDown (expertOfRow r)) h) :
    swigluExpertSpec (input r) (wGate g') (wUp g') (wDown g') h * routingWeights r ≠
      routedMoESpec input wGate wUp wDown routingWeights expertOfRow r h := by
  unfold routedMoESpec
  intro heq
  exact hdiff (mul_right_cancel₀ hw heq)

/-! ## 8. Axiom & Trust-Assumption Audits -/

#axiomsClean siluScale_eq_ofScientific
#axiomsClean siluExp2_denom_pos
#axiomsClean siluExp2_eq_rpow
#axiomsClean sharedMoESpec_eq_compose
#axiomsClean routedMoESpec_eq_compose
#axiomsClean RoutingTable.actualRows_int_eq
#axiomsClean ValidRouting.row_in_expert_slice
#axiomsClean ValidRouting.disjoint_rows
#axiomsClean ValidRouting.expertOfRow_mStart_add
#axiomsClean ValidRouting.covers_row
#axiomsClean total_paddedBlocks_le_routedGridM
#axiomsClean buildRoutingTable_valid
#axiomsClean routedMoEStage1Spec_wrong_expert_ne
#axiomsClean routedMoESpec_wrong_expert_ne

#print_trust_assumptions siluScale_eq_ofScientific
#print_trust_assumptions siluExp2_eq_rpow
#print_trust_assumptions ValidRouting.disjoint_rows
#print_trust_assumptions ValidRouting.covers_row
#print_trust_assumptions buildRoutingTable_valid
#print_trust_assumptions routedMoESpec_wrong_expert_ne

end VeriTile.Bench.TileLang.FusedMoE.Contract
