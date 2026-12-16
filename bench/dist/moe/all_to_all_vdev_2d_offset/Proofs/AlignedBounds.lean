import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExec

/-! # D2:125–133, signed 32-bit headroom for the one-batch loop (#1530)

The code adds A before subtracting one. Bounding the last unrounded
row end plus A covers every earlier such addition. The range proof uses
the indexed-shuffle contract only after checking the input vector. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBounds
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open OffsetLayout ScanI32 AlignedRows

variable {A width site first : Nat} {x : Nat → Nat} {o : WarpPremiseOracle}

/-- A bound on the actual input counts before the final adjustment. -/
def Headroom (A width : Nat) (x : Nat → Nat) : Prop :=
  Route.rowStart A width x 31 + total width x 31 + A < 2^31

/-- The A16 value premise at each dynamic key, conditional on signed inputs. -/
def IndexPremise (A : Nat) (o : WarpPremiseOracle) (site first width : Nat)
    (x : Nat → Nat) : Prop :=
  ∀ k : Fin 32, IndexStepI32 o site (first + k.val) k
    (rows A o site first (initial width x) k.val)

/-- The signed values in `AlignedExec.adjust` for one lane. Both operands
of the select in `AlignedExtract.quotOp` are covered, including the
negated floor division even when that side is unselected. -/
structure AdjustFits (A : Nat) (pivot lane : Int) : Prop where
  align : FitsI32 A
  input : FitsI32 lane
  broadcast : FitsI32 pivot
  plus : FitsI32 (pivot + A)
  numerator : FitsI32 (pivot + A - 1)
  negated : FitsI32 (0 - (pivot + A - 1))
  negativeQuotient : FitsI32 ((0 - (pivot + A - 1)) / A)
  negativeArm : FitsI32 (0 - (0 - (pivot + A - 1)) / A)
  quotient : FitsI32 ((pivot + A - 1) / A)
  product : FitsI32 (((pivot + A - 1) / A) * A)
  aligned : FitsI32 (alignRowEnd A pivot)
  delta : FitsI32 (alignRowEnd A pivot - pivot)
  shifted : FitsI32 (lane + (alignRowEnd A pivot - pivot))

/-- Inputs and results at all 32 steps, including the value on exit.
The arithmetic fields use the actual shuffle answer and live lane. -/
structure SafeRows (A : Nat) (o : WarpPremiseOracle) (site first width : Nat)
    (x : Nat → Nat) : Prop where
  range : ∀ k ≤ 32, ∀ l, FitsI32 (rows A o site first (initial width x) k l)
  adjust : ∀ k l : Fin 32, AdjustFits A (o.shuffle .index site l.val (first + k.val))
    (rows A o site first (initial width x) k.val l)

private theorem scan_mono (v : Nat → Nat) : Monotone (Route.exclScan v) := by
  apply monotone_nat_of_le_succ
  intro k
  rw [Route.exclScan]
  exact Nat.le_add_right _ _

private theorem grows (ha : 1 < A) (width : Nat) (x : Nat → Nat) (k : Nat) :
    Route.rowStart A width x k + total width x k ≤ Route.rowStart A width x (k+1) :=
  Route.le_alignUp (by omega) _

private theorem start_mono (ha : 1 < A) (width : Nat) (x : Nat → Nat) :
    Monotone (Route.rowStart A width x) :=
  monotone_nat_of_le_succ fun k => (Nat.le_add_right _ _).trans (grows ha width x k)

/-- Every step preserves the remaining unpadded suffix or increases it. -/
private theorem gap (ha : 1 < A) (width : Nat) (x : Nat → Nat) {i j : Nat} (h : i ≤ j) :
    Route.rowStart A width x i + Route.exclScan (total width x) j ≤
    Route.rowStart A width x j + Route.exclScan (total width x) i := by
  induction j, h using Nat.le_induction with
  | base => exact le_rfl
  | succ k _ ih =>
    rw [Route.exclScan]
    have g := grows ha width x k
    omega

private theorem end_le (ha : 1 < A) (width : Nat) (x : Nat → Nat) (k : Fin 32) :
    Route.rowStart A width x k.val + total width x k.val ≤
    Route.rowStart A width x 31 + total width x 31 := by
  by_cases lt : k.val < 31
  · exact (grows ha width x k).trans
      ((start_mono ha width x lt).trans (Nat.le_add_right _ _))
  · rw [show k.val = 31 by omega]

private theorem padded_lt (head : Headroom A width x) :
    Route.rowStart A width x 32 < 2^31 := by
  change Route.alignUp A (Route.rowStart A width x 31 + total width x 31) < _
  unfold Headroom at head
  unfold Route.alignUp
  have d := Nat.div_mul_le_self (Route.rowStart A width x 31 + total width x 31 + A - 1) A
  omega

private theorem range_at {n : Nat} (ha : 1 < A) (padded : Route.rowStart A width x 32 < 2^31)
    (valid : Valid A o site first (initial width x) n)
    {k : Nat} (hk : k ≤ n) (l : Fin 32) :
    FitsI32 (rows A o site first (initial width x) k l) := by
  rw [rows_invariant ha valid k hk l]
  have bound := start_mono ha width x (show l.val + 1 ≤ 32 from l.isLt)
  split
  · exact fitsI32_ofNat (lt_of_le_of_lt bound padded)
  · next h =>
    have lk : k ≤ l.val + 1 := by omega
    have hi := gap ha width x lk
    have lo := scan_mono (total width x) lk
    unfold initial FitsI32
    omega

/-- In particular, the final padded bound suffices for A16 operands,
although it need not suffice for the intermediate addition. -/
theorem valid_of_padded (ha : 1 < A) (padded : Route.rowStart A width x 32 < 2^31)
    (idx : IndexPremise A o site first width x) :
    Valid A o site first (initial width x) 32 := by
  suffices ∀ n ≤ 32, Valid A o site first (initial width x) n from this 32 le_rfl
  intro n hn
  induction n with
  | zero => exact ⟨hn, by intro k hk; omega, by intro k hk; omega⟩
  | succ n ih =>
    have prev := ih (by omega)
    exact ⟨hn, fun _ hk => range_at ha padded prev (Nat.le_of_lt_succ hk),
      fun k hk => idx ⟨k, Nat.lt_of_lt_of_le hk hn⟩⟩

private theorem broadcast_value (ha : 1 < A)
    (valid : Valid A o site first (initial width x) 32) (k l : Fin 32) :
    o.shuffle .index site l.val (first + k.val) =
      ((Route.rowStart A width x k.val + total width x k.val : Nat) : Int) := by
  rw [valid.index k.val k.isLt (valid.range k.val k.isLt) l,
    rows_invariant ha valid k.val k.isLt.le]
  simp only [lt_self_iff_false, if_false, initial, Route.exclScan, Nat.cast_add]
  omega

private theorem adjust_fits {p v : Int} (ha : 1 < A) (hp : 0 ≤ p)
    (head : p + A < 2^31) (lane : FitsI32 v)
    (sh : FitsI32 (v + (alignRowEnd A p - p))) : AdjustFits A p v := by
  let n := p + A - 1
  have hn : 0 ≤ n := by unfold n; omega
  have lim : n + 1 < 2^31 := by unfold n; omega
  have pos : 0 < (A : Int) := by omega
  have q := Int.ediv_nonneg hn pos.le
  have qle := Int.ediv_le_self (A : Int) hn
  have prod := Int.mul_nonneg q pos.le
  have prodle := Int.ediv_mul_le (a := n) (ne_of_gt pos)
  have nq : -(2^31 : Int) < (0 - n) / A ∧ (0 - n) / A ≤ 0 := by
    rw [zero_sub, Int.neg_ediv, Int.sign_eq_one_of_pos pos]
    split <;> omega
  have y : 0 ≤ alignRowEnd A p ∧ alignRowEnd A p < 2^31 := by
    change 0 ≤ max (n / A * A) (A : Int) ∧ max (n / A * A) (A : Int) < _
    omega
  dsimp only [n] at nq q qle prod prodle
  refine ⟨?_,lane,?_,?_,?_,?_,?_,?_,?_,?_,?_,?_,sh⟩ <;> unfold FitsI32 <;> omega

/-- The last unrounded end plus A bounds the actual first addition in
every round. Every later operation of the adjustment also fits. -/
theorem safe_rows (ha : 1 < A) (head : Headroom A width x)
    (idx : IndexPremise A o site first width x) :
    Valid A o site first (initial width x) 32 ∧ SafeRows A o site first width x := by
  have padded := padded_lt head
  have valid := valid_of_padded ha padded idx
  have range := fun (k : Nat) (hk : k ≤ 32) => range_at ha padded valid hk
  refine ⟨valid, range, ?_⟩
  intro k l
  have hv := broadcast_value ha valid k l
  have limit := end_le ha width x k
  unfold Headroom at head
  apply adjust_fits ha (by omega) (by omega) (range k.val k.isLt.le l)
  by_cases act : k.val ≤ l.val
  · have out := range (k.val+1) k.isLt l
    rw [rows, dif_pos k.isLt] at out
    simpa only [shift, majorAlignShflStep, if_true, if_pos act] using out
  · rw [rows_invariant ha valid k.val k.isLt.le, if_pos (by omega)]
    have before := start_mono ha width x (show l.val + 1 ≤ k.val by omega)
    rw [hv]
    have eqn (b : Nat) : alignRowEnd A b = (Route.alignUp A b : Int) := by
      unfold alignRowEnd Route.alignUp
      rw [Nat.cast_max, Nat.cast_mul, Int.natCast_ediv, Nat.cast_sub (by omega : 1 ≤ b + A)]
      simp
    rw [eqn]
    have bound := start_mono ha width x (show k.val + 1 ≤ 32 from k.isLt)
    have g := grows ha width x k
    change _ ≤ Route.alignUp A (Route.rowStart A width x k + total width x k) at g
    change Route.alignUp A (Route.rowStart A width x k + total width x k) ≤ _ at bound
    unfold FitsI32
    omega

/-- Sharpness for the modeled addition at the final broadcast. -/
theorem headroom_of_safe (ha : 1 < A) (valid : Valid A o site first (initial width x) 32)
    (safe : SafeRows A o site first width x) : Headroom A width x := by
  have hi := (safe.adjust ⟨31, by decide⟩ 0).plus.2
  rw [broadcast_value ha valid ⟨31, by decide⟩ 0] at hi
  change ((Route.rowStart A width x 31 + total width x 31 : Nat) : Int) + A < 2^31 at hi
  unfold Headroom
  omega

/-- 32 rows of width 16, with nonzero counts only in column zero. -/
def boundaryInput (j : Nat) : Nat :=
  if j % 16 = 0 then (if j / 16 = 31 then 2^31 - 64 else 2) else 0

/-- At the D2 v1 broadcast key, supply the unrounded row end of the
current row as determined by the mathematical layout. -/
def boundaryOracle : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind id _ step =>
    match kind with
    | .index => if id = 114 then
        ((Route.rowStart 2 16 boundaryInput (step - 11) + total 16 boundaryInput (step - 11) : Nat) : Int)
      else 0
    | _ => 0

set_option maxRecDepth 4096 in
private theorem boundary_layout :
    Route.rowStart 2 16 boundaryInput 31 = 62 ∧
    total 16 boundaryInput 31 = 2^31 - 64 ∧
    Route.rowStart 2 16 boundaryInput 32 = 2^31 - 2 := by
  decide +kernel

private theorem boundary_valid :
    Valid 2 boundaryOracle 114 11 (initial 16 boundaryInput) 32 := by
  have padded : Route.rowStart 2 16 boundaryInput 32 < 2^31 := by
    rw [boundary_layout.2.2]
    decide
  suffices ∀ n ≤ 32, Valid 2 boundaryOracle 114 11 (initial 16 boundaryInput) n from
    this 32 le_rfl
  intro n hn
  induction n with
  | zero => exact ⟨hn, by intro k hk; omega, by intro k hk; omega⟩
  | succ n ih =>
    have prev := ih (by omega)
    refine ⟨hn, fun _ hk => range_at (by decide) padded prev (Nat.le_of_lt_succ hk), ?_⟩
    intro k hk _ l
    rw [rows_invariant (by decide) prev k (Nat.le_of_lt_succ hk)]
    simp only [lt_self_iff_false, if_false, initial, Route.exclScan, Nat.cast_add,
      boundaryOracle, if_true, Nat.add_sub_cancel_left]
    omega

set_option maxRecDepth 4096 in
/-- A16 holds and the final padded end fits, but the very first add in
the last round reaches 2^31 on every lane. This is a failure of the
arithmetic bound, without any claim about hardware behavior on overflow. -/
theorem padded_counterexample :
    Valid 2 boundaryOracle 114 11 (initial 16 boundaryInput) 32 ∧
    Route.rowStart 2 16 boundaryInput 32 = 2^31 - 2 ∧
    (∀ l : Fin 32, boundaryOracle.shuffle .index 114 l.val 42 + 2 = (2^31 : Int)) ∧
    ¬ Headroom 2 16 boundaryInput ∧ ¬ SafeRows 2 boundaryOracle 114 11 16 boundaryInput := by
  obtain ⟨prev, count, last⟩ := boundary_layout
  have bad : ¬ Headroom 2 16 boundaryInput := by
    unfold Headroom
    rw [prev, count]
    decide
  refine ⟨boundary_valid, last, ?_, bad, fun safe =>
    bad (headroom_of_safe (by decide) boundary_valid safe)⟩
  intro l
  change ((Route.rowStart 2 16 boundaryInput 31 + total 16 boundaryInput 31 : Nat) : Int) + 2 = _
  rw [prev, count]
  decide

#axiomsClean scan_mono
/--
info: Trust assumptions used by scan_mono:
  none
-/
#guard_msgs in
#print_trust_assumptions scan_mono

#axiomsClean grows
/--
info: Trust assumptions used by grows:
  none
-/
#guard_msgs in
#print_trust_assumptions grows

#axiomsClean start_mono
/--
info: Trust assumptions used by start_mono:
  none
-/
#guard_msgs in
#print_trust_assumptions start_mono

#axiomsClean gap
/--
info: Trust assumptions used by gap:
  none
-/
#guard_msgs in
#print_trust_assumptions gap

#axiomsClean end_le
/--
info: Trust assumptions used by end_le:
  none
-/
#guard_msgs in
#print_trust_assumptions end_le

#axiomsClean padded_lt
/--
info: Trust assumptions used by padded_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions padded_lt

#axiomsClean range_at
/--
info: Trust assumptions used by range_at:
  none
-/
#guard_msgs in
#print_trust_assumptions range_at

#axiomsClean valid_of_padded
/--
info: Trust assumptions used by valid_of_padded:
  none
-/
#guard_msgs in
#print_trust_assumptions valid_of_padded

#axiomsClean broadcast_value
/--
info: Trust assumptions used by broadcast_value:
  none
-/
#guard_msgs in
#print_trust_assumptions broadcast_value

#axiomsClean adjust_fits
/--
info: Trust assumptions used by adjust_fits:
  none
-/
#guard_msgs in
#print_trust_assumptions adjust_fits

#axiomsClean safe_rows
/--
info: Trust assumptions used by safe_rows:
  none
-/
#guard_msgs in
#print_trust_assumptions safe_rows

#axiomsClean headroom_of_safe
/--
info: Trust assumptions used by headroom_of_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions headroom_of_safe

#axiomsClean boundary_layout
/--
info: Trust assumptions used by boundary_layout:
  none
-/
#guard_msgs in
#print_trust_assumptions boundary_layout

#axiomsClean boundary_valid
/--
info: Trust assumptions used by boundary_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions boundary_valid

#axiomsClean padded_counterexample
/--
info: Trust assumptions used by padded_counterexample:
  none
-/
#guard_msgs in
#print_trust_assumptions padded_counterexample

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBounds
