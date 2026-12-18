import bench.dist.moe.all_to_all_single_2d.Proofs.SenderEndpoints
import VeriTile.Triton.Semantics.Integer

/-! #1472. The D1 receive loop uses signed cdiv. The numerator is
narrowed before division. A positive tile height and a representable
numerator give the natural trip count. At the first overflowing numerator
for a 1024-row tile, the compiled loop skips the entire body. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

/-- Upper bound in the compiled cp_from_recv_buf loop. -/
def stop (rows : Nat) : Op .int [] :=
  .truncDiv .nil
    (.intToSigned 32 (.sub .int .nil
      (.add .int .nil (.ref .int [] "n_row") (.castNatToInt (.constNat rows)))
      (.constInt 1)))
    (let d := Op.constInt (Int.ofNat rows)
     .intRequire (.ne .int .nil d (.constInt 0)) d)

variable {n rows : Nat} {st : BlockState}

private theorem evaluated (rows : Nat) (pos : 0 < rows)
    (reg : st.regs .int [] "n_row" = some (Tile.scalar (n : Int))) :
    evalOp (stop rows) st =
      some (Tile.scalar ((BitVec.ofInt 32 ((n : Int) + rows - 1)).toInt.tdiv rows)) := by
  have divisor : evalOp (.intRequire (.ne .int .nil (.constInt (Int.ofNat rows)) (.constInt 0))
      (.constInt (Int.ofNat rows))) st = some (Tile.scalar (Int.ofNat rows)) := by
    simp [evalOp, Tile.cop, Tile.scalar, ComparableDType.ne, TileShape.allIndices,
      Broadcast.leftIndex, Broadcast.rightIndex, pos.ne', -Tile.scalar_eta]
  rw [stop, eval_truncDiv, eval_intToSigned, divisor]
  simp only [evalOp, reg, bind, Option.bind_some, pure]
  rfl

theorem stop_value (pos : 0 < rows) (fit : n + rows - 1 < 2^31)
    (reg : st.regs .int [] "n_row" = some (Tile.scalar (n : Int))) :
    evalOp (stop rows) st = some (Tile.scalar (((n + rows - 1) / rows : Nat) : Int)) := by
  have numerator : (BitVec.ofInt 32 ((n : Int) + rows - 1)).toInt =
      ((n + rows - 1 : Nat) : Int) := by
    rw [Nat.cast_sub (by omega : 1 ≤ n + rows), Nat.cast_one, Nat.cast_add]
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  rw [evaluated rows pos reg, numerator, Int.tdiv_eq_ediv_of_nonneg (Int.natCast_nonneg _),
    ← Int.natCast_ediv]

theorem loop_fit (pos : 0 < rows) (fit : n + rows - 1 < 2^31)
    (reg : st.regs .int [] "n_row" = some (Tile.scalar (n : Int))) (body : List Stmt) :
    stepStmt (.forRangeInt "vt_range_index0" (.castNatToInt (.constNat 0)) (stop rows)
      (.constNat 1) body) st =
      stepForRangeIntAux "vt_range_index0" 0 (((n + rows - 1) / rows : Nat) : Int) 1 body st := by
  rw [stepForRangeIntAux.forRangeInt_unfold, stop_value pos fit reg]
  simp only [evalOp, Option.bind_some]
  rfl

private theorem range_fold (k trips : Nat) (body : List Stmt) (st : BlockState) :
    stepForRangeIntAux "vt_range_index0" (k : Int) ((k + trips : Nat) : Int) 1 body st =
      (List.range' k trips).foldlM (fun s (i : Nat) =>
        stepStmts body (s.setReg "vt_range_index0" .int [] (Tile.scalar (i : Int)))) st := by
  induction trips generalizing k st with
  | zero =>
    rw [stepForRangeIntAux.step_ge (by decide) (by simp)]
    rfl
  | succ trips ih =>
    rw [stepForRangeIntAux.step_lt (by decide) (by omega), List.range'_succ, List.foldlM_cons]
    cases h : stepStmts body (st.setReg "vt_range_index0" .int [] (Tile.scalar (k : Int))) with
    | none => rfl
    | some next =>
      rw [← Nat.cast_add, show k + (trips + 1) = k + 1 + trips by omega]
      exact ih (k+1) next

/-- Run the body in increasing index order for exactly the rounded-up
number of tiles, propagating failure if any body execution fails. -/
theorem loop_trips (pos : 0 < rows) (fit : n + rows - 1 < 2^31)
    (reg : st.regs .int [] "n_row" = some (Tile.scalar (n : Int))) (body : List Stmt) :
    stepStmt (.forRangeInt "vt_range_index0" (.castNatToInt (.constNat 0)) (stop rows)
      (.constNat 1) body) st =
      (List.range ((n + rows - 1) / rows)).foldlM (fun s (i : Nat) =>
        stepStmts body (s.setReg "vt_range_index0" .int [] (Tile.scalar (i : Int)))) st := by
  rw [loop_fit pos fit reg, List.range_eq_range']
  simpa using range_fold 0 ((n + rows - 1) / rows) body st

/-- At the first failing n for rows = 1024, the numerator 2^31
becomes -2^31, and the compiled bound is -2097152. -/
theorem stop_wrap (reg : st.regs .int [] "n_row" =
    some (Tile.scalar (((2^31 - 1023 : Nat) : Int)))) :
    evalOp (stop 1024) st = some (Tile.scalar (-2097152 : Int)) := by
  rw [evaluated 1024 (by decide) reg]
  rfl

/-- Although the natural trip count is positive, the negative upper bound
prevents even the first index binding, independently of the body. -/
theorem loop_wrap (reg : st.regs .int [] "n_row" =
    some (Tile.scalar (((2^31 - 1023 : Nat) : Int)))) (body : List Stmt) :
    stepStmt (.forRangeInt "vt_range_index0" (.castNatToInt (.constNat 0)) (stop 1024)
      (.constNat 1) body) st = some st := by
  rw [stepForRangeIntAux.forRangeInt_unfold, stop_wrap reg]
  simp only [evalOp, Option.bind_some]
  change stepForRangeIntAux "vt_range_index0" 0 (-2097152) 1 body st = some st
  exact stepForRangeIntAux.step_ge (by decide) (by decide)

#axiomsClean evaluated
/--
info: Trust assumptions used by evaluated:
  none
-/
#guard_msgs in
#print_trust_assumptions evaluated

#axiomsClean stop_value
/--
info: Trust assumptions used by stop_value:
  none
-/
#guard_msgs in
#print_trust_assumptions stop_value

#axiomsClean loop_fit
/--
info: Trust assumptions used by loop_fit:
  none
-/
#guard_msgs in
#print_trust_assumptions loop_fit

#axiomsClean range_fold
/--
info: Trust assumptions used by range_fold:
  none
-/
#guard_msgs in
#print_trust_assumptions range_fold

#axiomsClean loop_trips
/--
info: Trust assumptions used by loop_trips:
  none
-/
#guard_msgs in
#print_trust_assumptions loop_trips

#axiomsClean stop_wrap
/--
info: Trust assumptions used by stop_wrap:
  none
-/
#guard_msgs in
#print_trust_assumptions stop_wrap

#axiomsClean loop_wrap
/--
info: Trust assumptions used by loop_wrap:
  none
-/
#guard_msgs in
#print_trust_assumptions loop_wrap

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
