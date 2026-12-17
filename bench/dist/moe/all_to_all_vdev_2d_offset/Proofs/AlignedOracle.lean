import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec

/-! #1530. A concrete shuffle oracle for the first aligned D2 batch.
Each of the 32 warps has its own input vector. The next five up-shuffles and 32 indexed
broadcasts model warp zero with one tile per row and alignment A. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedOracle
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanI32 ScanExec

/-- One partial sum per warp, including its zero padding. -/
def sums (input : Fin 32 → WarpVec Int) : WarpVec Int :=
  fun w => warpTotalInt (input w)

/-- The unadjusted inclusive scan of the 32 partial sums. -/
def raw (input : Fin 32 → WarpVec Int) : WarpVec Int :=
  windowSumInt 5 (sums input)

/-- Padding carried by all lanes at or beyond the next row end.
This recurrence uses the mathematical prefix only, with no oracle calls. -/
def padding (A : Nat) (v : WarpVec Int) : Nat → Int
  | 0 => 0
  | k+1 =>
    let extra := padding A v k
    if h : k < 32 then alignRowEnd A (v ⟨k,h⟩ + extra) - v ⟨k,h⟩ else extra

def second (b : Bool) (input : Fin 32 → WarpVec Int) (site t step : Nat) : Int :=
  let base := (scanLayout b).siteBase + 19 + 13
  let j := site - base
  if base ≤ site ∧ j < 5 ∧ step = 6 + j then
    exactShflUp (2 ^ j) (windowSumInt j (sums input)) ⟨t % 32, Nat.mod_lt t (by decide)⟩
  else 0

def oracle (b : Bool) (input : Fin 32 → WarpVec Int) (A : Nat := 2) : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind site t step =>
    match kind with
    | .index =>
      let k := step - 11
      if h : k < 32 then
        if site = (scanLayout b).siteBase + 38 ∧ 11 ≤ step then
          raw input ⟨k,h⟩ + padding A (raw input) k
        else 0
      else 0
    | .up =>
      let base := (scanLayout b).siteBase + 19 + 5
      let j := site - base
      if hw : t / 32 < 32 then
        if base ≤ site ∧ j < 5 ∧ step = 1 + j then
          exactShflUp (2 ^ j) (windowSumInt j (input ⟨t / 32, hw⟩))
            ⟨t % 32, Nat.mod_lt t (by decide)⟩
        else second b input site t step
      else 0

/-- The lane-id call consumes step zero. The first shuffle uses step
one and the first helper site at offset 5 from the aligned loop base. -/
theorem stages (b : Bool) (input : Fin 32 → WarpVec Int) (w : Fin 32) (A : Nat := 2) :
    ∀ j < 5, CudaShflUpWarpStepI32 w.val ((scanLayout b).siteBase + 19 + 5 + j)
      (1 + j) (2 ^ j) (windowSumInt j (input w)) (oracle b input A) := by
  intro j hj _ l
  have warp : (w.val * 32 + l.val) / 32 = w.val := by omega
  have lane : (w.val * 32 + l.val) % 32 = l.val := by omega
  simp only [oracle, warp, lane, w.isLt, ↓reduceDIte, Nat.add_sub_cancel_left,
    Nat.le_add_right, hj, and_self, ↓reduceIte, exactShflUp]

/-- At warp step six, five more up-shuffles scan the partial sums. -/
theorem second_stages (b : Bool) (input : Fin 32 → WarpVec Int) (A : Nat := 2) :
    ∀ j < 5, CudaShflUpWarpStepI32 0 ((scanLayout b).siteBase + 19 + 13 + j)
      (6 + j) (2 ^ j) (windowSumInt j (sums input)) (oracle b input A) := by
  intro j hj _ l
  have diff : (scanLayout b).siteBase + 19 + 13 + j -
      ((scanLayout b).siteBase + 19 + 5) = 8 + j := by omega
  simp only [oracle, Nat.zero_mul, Nat.zero_add, Nat.div_eq_of_lt l.isLt,
    Nat.mod_eq_of_lt l.isLt, show 0 < 32 by decide, ↓reduceDIte, diff,
    show ¬8 + j < 5 by omega, false_and, and_false, ↓reduceIte, second,
    Nat.add_sub_cancel_left, Nat.le_add_right, hj, and_self, exactShflUp]


#axiomsClean second_stages
/--
info: Trust assumptions used by second_stages:
  none
-/
#guard_msgs in
#print_trust_assumptions second_stages

#axiomsClean stages
/--
info: Trust assumptions used by stages:
  none
-/
#guard_msgs in
#print_trust_assumptions stages

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedOracle
