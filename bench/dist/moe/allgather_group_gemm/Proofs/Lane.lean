import bench.dist.moe.allgather_group_gemm.Contract
import VeriTile.Triton.Semantics.StreamBridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Lane arithmetic of the fixed `allgather_group_gemm` consumer (K-M.11, #190), first part.

* `laneValue_eq_expected`: after the gather, a valid lane's K loop yields the specified
  grouped-GEMM value, for every undefined value of the masked-off lanes, when `BLOCK_SIZE_K`
  divides `K`.
* `tail_undef_changes_output`: when it does not, the last block multiplies two masked-off
  lanes, and some undefined values add one to a valid output. Neither the host nor the
  kernel checks the divisibility.
* `noGather_fails`: without the collective, a lane whose token lives on the peer reads a
  sentinel and stores a wrong value.

These are statements about `laneValue`, the K loop written out by hand. Its correspondence to
the quoted consumer body, the routing tables, the swizzle and the whole launch are later
parts of #190. -/

namespace VeriTile.Bench.MoeAGGroupGemm
open VeriTile.Triton VeriTile.Dist

namespace Shape

theorem kIters_mul_of_dvd (g : Shape) (h : g.bk ∣ g.K) : g.kIters * g.bk = g.K := by
  obtain ⟨q, hq⟩ := h
  have hb := g.posBk
  unfold kIters
  rw [hq, show g.bk * q + g.bk - 1 = (g.bk - 1) + g.bk * q by omega,
    Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt (by omega), Nat.zero_add, Nat.mul_comm]

theorem lt_kIters_mul_of_not_dvd (g : Shape) (h : ¬ g.bk ∣ g.K) : g.K < g.kIters * g.bk := by
  have hb := g.posBk
  have hs : g.K % g.bk ≠ 0 := fun h0 => h (Nat.dvd_of_mod_eq_zero h0)
  have hdm := Nat.div_add_mod g.K g.bk
  have hlt := Nat.mod_lt g.K hb
  unfold kIters
  generalize g.K / g.bk = q at hdm
  generalize g.K % g.bk = s at hs hdm hlt
  rw [show g.K + g.bk - 1 = (s - 1) + g.bk * (q + 1) by rw [Nat.mul_add]; omega,
    Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt (by omega), Nat.zero_add, Nat.add_mul,
    Nat.one_mul, Nat.mul_comm]
  omega

end Shape

theorem laneValue_eq_sum (g : Shape) (buf : Nat → Nat → ℝ) (b : Nat → Nat → Nat → ℝ)
    (e t n : Nat) (ua ub : Nat → ℝ) :
    laneValue g buf b e t n ua ub =
      ∑ k ∈ Finset.range (g.kIters * g.bk), laneTerm g buf b e t n ua ub k :=
  (StreamLane.sum_range_mul g.kIters g.bk _).symm

private theorem lane_prefix (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w)
    {buf : Nat → Nat → ℝ} (b : Nat → Nat → Nat → ℝ) (expertOf : Nat → Nat) (ua ub : Nat → ℝ)
    (hgather : Gathered g x r buf) (t : Fin g.M) (n : Nat) :
    ∑ k ∈ Finset.range g.K, laneTerm g buf b (expertOf t.val) t.val n ua ub k =
      expected g x r b expertOf t n := by
  rw [expected, gemmSum]
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk' : k < g.K := Finset.mem_range.mp hk
  simp only [laneTerm, if_pos hk', dif_pos hk']
  rw [← hgather (g.tokenRow t) ⟨k, hk'⟩]
  rfl

/-- After the gather, every valid lane of the fixed consumer accumulates the specified value,
whatever the masked-off lanes hold, provided `BLOCK_SIZE_K` divides `K`. -/
theorem laneValue_eq_expected (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K))
    (r : Fin g.w) {buf : Nat → Nat → ℝ} (b : Nat → Nat → Nat → ℝ) (expertOf : Nat → Nat)
    (ua ub : Nat → ℝ) (hgather : Gathered g x r buf) (hdiv : KTileDivides g) (t : Fin g.M)
    (n : Nat) :
    laneValue g buf b (expertOf t.val) t.val n ua ub = expected g x r b expertOf t n := by
  rw [laneValue_eq_sum, g.kIters_mul_of_dvd hdiv]
  exact lane_prefix g x r b expertOf ua ub hgather t n

/-- Domain finding: if `BLOCK_SIZE_K` does not divide `K`, choosing one at the first
masked-off key of both operands adds one to a valid output. -/
theorem tail_undef_changes_output (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K))
    (r : Fin g.w) {buf : Nat → Nat → ℝ} (b : Nat → Nat → Nat → ℝ) (expertOf : Nat → Nat)
    (hgather : Gathered g x r buf) (hdiv : ¬ KTileDivides g) (t : Fin g.M) (n : Nat) :
    ∃ ua ub : Nat → ℝ,
      laneValue g buf b (expertOf t.val) t.val n ua ub = expected g x r b expertOf t n + 1 := by
  let u : Nat → ℝ := fun k => if k = g.K then 1 else 0
  refine ⟨u, u, ?_⟩
  obtain ⟨d, hd⟩ : ∃ d, g.kIters * g.bk = g.K + (d + 1) :=
    ⟨g.kIters * g.bk - g.K - 1, by have := g.lt_kIters_mul_of_not_dvd hdiv; omega⟩
  rw [laneValue_eq_sum, hd, Finset.sum_range_add, lane_prefix g x r b expertOf u u hgather t n]
  congr 1
  rw [Finset.sum_range_succ']
  simp [laneTerm, u]

/-! ### Fixture: two PEs, one token each, `TOP_K = 1`, `K = BLOCK_SIZE_K = 1` -/

/-- Two PEs with one token row each; `K = 1`, `TOP_K = 1`, `BLOCK_SIZE_K = 1`. -/
def fixture : Shape where
  w := 2
  rows := 1
  K := 1
  topk := 1
  bk := 1
  posTopk := by decide
  posBk := by decide

/-- PE `q` holds the single value `q + 2`. -/
noncomputable def fixtureInput : RankTensor fixture.w (Fin fixture.rows × Fin fixture.K) :=
  fun q _ => (q.val : ℝ) + 2

/-- Every expert weight is one. -/
noncomputable def fixtureWeight : Nat → Nat → Nat → ℝ := fun _ _ _ => 1

/-- PE 0's buffer after the collective. -/
noncomputable def gatheredBuf : Nat → Nat → ℝ := fun row _ => (row : ℝ) + 2

/-- PE 0's buffer if the gather is skipped: its own row, sentinel 55 in the peer's row. -/
noncomputable def localOnlyBuf : Nat → Nat → ℝ := fun row _ => if row = 0 then 2 else 55

/-- The PE whose output the fixture checks. -/
def pe0 : Fin fixture.w := ⟨0, by decide⟩

/-- Slot 1, whose token lives on PE 1. -/
def peerSlot : Fin fixture.M := ⟨1, by decide⟩

theorem fixture_gathered : Gathered fixture fixtureInput pe0 gatheredBuf := by
  intro row k
  fin_cases row <;> fin_cases k <;>
    simp [gatheredBuf, allGather, fixtureInput, Fin.divNat, fixture]

theorem fixture_expected :
    expected fixture fixtureInput pe0 fixtureWeight (fun _ => 0) peerSlot 0 = 3 := by
  simp [expected, gemmSum, allGather, fixtureInput, fixtureWeight, Shape.tokenRow, peerSlot,
    Fin.divNat, fixture]
  norm_num

/-- Non-vacuous instance of `laneValue_eq_expected`: both premises hold, and the lane of the
peer's token stores 3 whatever the masked-off lanes hold. -/
theorem fixture_lane (ua ub : Nat → ℝ) :
    laneValue fixture gatheredBuf fixtureWeight 0 peerSlot.val 0 ua ub = 3 := by
  rw [laneValue_eq_expected fixture fixtureInput pe0 fixtureWeight (fun _ => 0) ua ub
    fixture_gathered (show fixture.bk ∣ fixture.K by decide) peerSlot 0]
  exact fixture_expected

/-- Acceptance negative: with the gather removed, PE 0's buffer is not the allgather, and the
lane of the peer's token stores 55 instead of 3. -/
theorem noGather_fails (ua ub : Nat → ℝ) :
    ¬ Gathered fixture fixtureInput pe0 localOnlyBuf ∧
      laneValue fixture localOnlyBuf fixtureWeight 0 peerSlot.val 0 ua ub = 55 ∧
      expected fixture fixtureInput pe0 fixtureWeight (fun _ => 0) peerSlot 0 = 3 := by
  refine ⟨fun h => ?_, ?_, fixture_expected⟩
  · have := h ⟨1, by decide⟩ ⟨0, by decide⟩
    simp [localOnlyBuf, allGather, fixtureInput, Fin.divNat, fixture] at this
    norm_num at this
  · simp [laneValue, laneTerm, localOnlyBuf, fixtureWeight, peerSlot, Shape.kIters, fixture]

#axiomsClean laneValue_eq_expected
#axiomsClean tail_undef_changes_output
#axiomsClean fixture_lane
#axiomsClean noGather_fails
#print_trust_assumptions laneValue_eq_expected
#print_trust_assumptions tail_undef_changes_output
#print_trust_assumptions noGather_fails

end VeriTile.Bench.MoeAGGroupGemm
