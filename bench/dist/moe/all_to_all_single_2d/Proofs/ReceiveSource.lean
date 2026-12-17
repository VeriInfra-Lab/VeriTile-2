import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFold

/-! D1 (#1472). Evaluate the source index tile inside cp_from_recv_buf.
The three row terms narrow separately. The final column addition in
the compiled expression has no signed narrowing. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

def sourceOp (M H rows cols : Nat) : Op .nat [rows,cols] :=
  let width := Op.castNatToInt (.constNat H)
  let slot := Op.intToSigned 32 (.castNatToInt
    (.mul .nat .nil (.ref .nat [] "pid") (.constNat M)))
  let block := Op.intToSigned 32 (.mul .int .nil
    (.ref .int [] "bid") (.castNatToInt (.constNat rows)))
  let base := Op.add .int .nil
    (.intToSigned 32 (.mul .int .nil slot width))
    (.intToSigned 32 (.mul .int .nil block width))
  let row : Op .nat [rows,1] := .expandDim ⟨1, by simp⟩ (.ref .nat [rows] "offset_m")
  let col : Op .nat [1,cols] := .expandDim ⟨0, by simp⟩ (.ref .nat [cols] "offset")
  .castIntToNat (.add .int (.consR (.consL .nil))
    (.add .int .scalarL base
      (.intToSigned 32 (.castNatToInt (.mul .nat .scalarR row (.constNat H)))))
    (.castNatToInt col))

private theorem narrow {z : Nat} (h : z < 2^31) :
    (BitVec.ofInt 32 (z : Int)).toInt = (z : Int) := by
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

/-- Every lane computes a source index in elements. The row-end bound
covers the actual narrowings, including those for masked rows. It does
not assert that all columns are active or that any load takes place. -/
theorem source_value {p : Params} {d s : Fin p.W} {rows cols k : Nat} {st : BlockState}
    (regs : Ready p d s rows cols st)
    (bid : st.regs .int [] "bid" = some (Tile.scalar (k : Int)))
    (width : 0 < p.H) (fit : (s.val * p.M + (k+1)*rows) * p.H ≤ 2^31) :
    evalOp (sourceOp p.M p.H rows cols) st =
      some (⟨fun ij => (s.val * p.M + k * rows + ij.1.val) * p.H + ij.2.1.val⟩ :
        Tile .nat [rows,cols]) := by
  have row : evalOp (.expandDim ⟨1, by simp⟩ (.ref .nat [rows] "offset_m") : Op .nat [rows,1]) st =
      some (⟨fun i => i.1.val⟩ : Tile .nat [rows,1]) :=
    evalOp_expandDim_ref_of_regs .nat [rows] ⟨1, by simp⟩ _ _ _ regs.row
  have col : evalOp (.expandDim ⟨0, by simp⟩ (.ref .nat [cols] "offset") : Op .nat [1,cols]) st =
      some (⟨fun j => j.2.1.val⟩ : Tile .nat [1,cols]) :=
    evalOp_expandDim_ref_of_regs .nat [cols] ⟨0, by simp⟩ _ _ _ regs.col
  simp only [sourceOp, eval_intToSigned, evalOp, regs.pid, bid, bind, Option.bind_some, pure]
  erw [row, col]
  simp only [Option.bind_some]
  apply congrArg some
  apply Tile.ext
  rintro ⟨i,j,_⟩
  have below : (s.val * p.M + k * rows + i.val) * p.H < 2^31 := by
    apply lt_of_lt_of_le _ fit
    apply Nat.mul_lt_mul_of_pos_right _ width
    rw [Nat.succ_mul]
    omega
  rw [Nat.add_mul, Nat.add_mul] at below
  have a : s.val * p.M * p.H < 2^31 := by omega
  have b : k * rows * p.H < 2^31 := by omega
  have c : i.val * p.H < 2^31 := by omega
  have a' := lt_of_le_of_lt (Nat.le_mul_of_pos_right _ width) a
  have b' := lt_of_le_of_lt (Nat.le_mul_of_pos_right _ width) b
  change ((BitVec.ofInt 32 ((BitVec.ofInt 32 ((s.val * p.M : Nat) : Int)).toInt * p.H)).toInt +
      (BitVec.ofInt 32 ((BitVec.ofInt 32 ((k : Int) * rows)).toInt * p.H)).toInt +
      (BitVec.ofInt 32 ((i.val * p.H : Nat) : Int)).toInt + j.val).toNat =
    (s.val * p.M + k * rows + i.val) * p.H + j.val
  rw [narrow a', ← Nat.cast_mul, narrow a, ← Nat.cast_mul, narrow b',
    ← Nat.cast_mul, narrow b, narrow c, ← Nat.cast_add, ← Nat.cast_add, ← Nat.cast_add,
    Int.toNat_natCast, Nat.add_mul, Nat.add_mul]

#axiomsClean narrow
/--
info: Trust assumptions used by narrow:
  none
-/
#guard_msgs in
#print_trust_assumptions narrow

#axiomsClean source_value
/--
info: Trust assumptions used by source_value:
  none
-/
#guard_msgs in
#print_trust_assumptions source_value

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
