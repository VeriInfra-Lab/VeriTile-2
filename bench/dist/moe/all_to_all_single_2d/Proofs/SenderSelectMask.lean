import bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelect

/-! D1 (#1472). Evaluate the compiled masks before the two reductions.
The right endpoint selects the target directly. The left endpoint enters
only for a positive target and takes its predecessor in signed int32. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender.Select
open VeriTile.Triton Layout

private theorem predecessor {W : Nat} (d : Fin W) (small : W ≤ 2^31) (positive : 0 < d.val) :
    (BitVec.ofInt 32 ((BitVec.ofInt 32 (d.val : Int)).toInt - 1)).toInt =
      ((d.val - 1 : Nat) : Int) := by
  have fits : (BitVec.ofInt 32 (d.val : Int)).toInt = d.val := by
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  rw [fits, Nat.cast_sub positive, Nat.cast_one]
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

/-- The mask keeps exactly the cumulative entry needed by this endpoint.
The width bound permits the maximal signed target index at W = 2^31. -/
theorem mask_value {p : Params} {s d : Fin p.W} {prev : Bool} {st : BlockState}
    (small : p.W ≤ 2^31) (positive : prev = Bool.true → 0 < d.val) (live : Live p s d st) :
    evalOp (mask p.W prev) st = some (Tile.vec (fun i => (selected p s d prev i : Int))) := by
  cases prev
  · simp only [mask, Bool.false_eq_true, ↓reduceIte, evalOp, live.sums, live.rank, bind,
      Option.bind_some, pure]
    apply congrArg some
    apply Tile.ext
    rintro ⟨i, _⟩
    change (if decide (i.val = d.val) then ((p.sendOffset s i + p.count s i : Nat) : Int)
      else 0) = (selected p s d Bool.false i : Int)
    simp [selected, before, apply_ite (Nat.cast : Nat → Int)]
  · simp only [mask, ↓reduceIte, eval_intToSigned, evalOp, live.sums, live.rank, bind,
      Option.bind_some, pure]
    apply congrArg some
    apply Tile.ext
    rintro ⟨i, _⟩
    change (if decide ((i.val : Int) =
      (BitVec.ofInt 32 ((BitVec.ofInt 32 (d.val : Int)).toInt - 1)).toInt)
      then ((p.sendOffset s i + p.count s i : Nat) : Int) else 0) =
        (selected p s d Bool.true i : Int)
    rw [predecessor d small (positive rfl)]
    simp [selected, before, apply_ite (Nat.cast : Nat → Int)]

#axiomsClean predecessor
/--
info: Trust assumptions used by predecessor:
  none
-/
#guard_msgs in
#print_trust_assumptions predecessor

#axiomsClean mask_value
/--
info: Trust assumptions used by mask_value:
  none
-/
#guard_msgs in
#print_trust_assumptions mask_value

end VeriTile.Bench.MoeAllToAllSingle2D.Sender.Select
