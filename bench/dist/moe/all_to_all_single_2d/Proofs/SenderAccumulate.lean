import bench.dist.moe.all_to_all_single_2d.Proofs.Sender
import VeriTile.Triton.Float.SignedCast

/-! D1 (#1472). One signed int32 inclusive-scan update from the sender
loop. The scalar addend has already been selected by the first assignment. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Triton

/-- The second right-hand side in the compiled split scan loop. -/
def sumOp (W : Nat) : Op .int [W] :=
  .intToSigned 32 (.add .int (.consSame .nil)
    (.ref .int [W] "input_splits_cumsum")
    (.where (.ge .nat .scalarR (.ref .nat [W] "vt_sum_offsets0") (.ref .nat [] "vt_sum_lane0"))
      (.broadcast (.ref .int [] "vt_sum_value0") [W])
      (.broadcast (.constInt 0) [W])))

/-- At iteration j the addend contributes to j itself and every later
entry. The bound ensures that narrowing preserves the natural sum. -/
theorem sum_value {W : Nat} (j : Fin W) (y : Fin W → Nat) (v : Nat) {st : BlockState}
    (fit : ∀ d, y d + v < 2^31)
    (sums : st.regs .int [W] "input_splits_cumsum" = some (Tile.vec (fun d => (y d : Int))))
    (offsets : st.regs .nat [W] "vt_sum_offsets0" = some (Tile.vec (fun d => d.val)))
    (lane : st.regs .nat [] "vt_sum_lane0" = some (Tile.scalar j.val))
    (value : st.regs .int [] "vt_sum_value0" = some (Tile.scalar (v : Int))) :
    evalOp (sumOp W) st = some (Tile.vec (fun d =>
      ((y d + if j.val ≤ d.val then v else 0 : Nat) : Int))) := by
  rw [sumOp, eval_intToSigned]
  simp only [evalOp, sums, offsets, lane, value, bind, Option.bind_some, pure]
  apply congrArg some
  apply Tile.ext
  rintro ⟨d,_⟩
  change (BitVec.ofInt 32 ((y d : Int) + if decide (d.val ≥ j.val) then (v : Int) else 0)).toInt =
    ((y d + if j.val ≤ d.val then v else 0 : Nat) : Int)
  have bound := fit d
  by_cases h : j.val ≤ d.val
  · simp only [h, decide_true, ↓reduceIte, Nat.cast_add]
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Int.add_zero]
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

#axiomsClean sum_value
/--
info: Trust assumptions used by sum_value:
  none
-/
#guard_msgs in
#print_trust_assumptions sum_value

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
