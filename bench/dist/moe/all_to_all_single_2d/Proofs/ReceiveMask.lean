import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFold

/-! D1 (#1472). The compiled tile mask combines the column mask with
a signed row test. The bound below covers every padded row of the tile,
including rows where the load and store will be masked out. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

/-- The common mask of the receive load and compact output store. -/
def maskOp (rows cols : Nat) : Op .bool [rows, cols] :=
  .boolAnd (.consL (.consR .nil))
    (.expandDim (shape := [cols]) ⟨0, by simp⟩ (.ref .bool [cols] "mask"))
    (.lt .int .scalarR
      (.intToSigned 32
        (.add .int .scalarL
          (.intToSigned 32 (.mul .int .nil (.ref .int [] "bid") (.castNatToInt (.constNat rows))))
          (.castNatToInt (.expandDim (shape := [rows]) ⟨1, by simp⟩
            (.ref .nat [rows] "offset_m")))))
      (.ref .int [] "n_row"))

/-- Both signed conversions preserve the natural row index. -/
private theorem signed_row {rows k : Nat} (pos : 0 < rows) (fit : (k+1)*rows ≤ 2^31)
    (i : Fin rows) :
    (BitVec.ofInt 32 ((BitVec.ofInt 32 ((k : Int) * rows)).toInt + i.val)).toInt =
      ((k * rows + i.val : Nat) : Int) := by
  rw [Nat.succ_mul] at fit
  have prod : (BitVec.ofInt 32 ((k : Int) * rows)).toInt = (k : Int) * rows := by
    rw [← Nat.cast_mul]
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  rw [prod, ← Nat.cast_mul, ← Nat.cast_add]
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

theorem mask_value {p : Params} {d s : Fin p.W} {rows cols k : Nat} {st : BlockState}
    (regs : Ready p d s rows cols st) (bid : st.regs .int [] "bid" = some (Tile.scalar (k : Int)))
    (pos : 0 < rows) (fit : (k+1)*rows ≤ 2^31) :
    evalOp (maskOp rows cols) st = some (⟨fun ij =>
      decide (ij.2.1.val < p.H ∧ k * rows + ij.1.val < p.count s d)⟩ : Tile .bool [rows,cols]) := by
  have mask : evalOp (shape := [1,cols]) (.expandDim (shape := [cols]) ⟨0, by simp⟩
      (.ref .bool [cols] "mask")) st = some (Tile.expandDim (shape := [cols]) ⟨0, by simp⟩
        (Tile.vec (fun j => decide (j.val < p.H)))) :=
    evalOp_expandDim_ref_of_regs _ _ _ _ _ _ regs.mask
  have row : evalOp (shape := [rows,1]) (.expandDim (shape := [rows]) ⟨1, by simp⟩
      (.ref .nat [rows] "offset_m")) st = some (Tile.expandDim (shape := [rows]) ⟨1, by simp⟩
        (Tile.vec (fun i => i.val))) :=
    evalOp_expandDim_ref_of_regs _ _ _ _ _ _ regs.row
  simp only [maskOp, eval_intToSigned, evalOp, mask, row, regs.nr, bid,
    bind, Option.bind_some, pure]
  apply congrArg some
  apply Tile.ext
  rintro ⟨i, j, _⟩
  change (decide (j.val < p.H) &&
    decide ((BitVec.ofInt 32 ((BitVec.ofInt 32 ((k : Int) * rows)).toInt + i.val)).toInt <
      (p.count s d : Int))) = decide (j.val < p.H ∧ k * rows + i.val < p.count s d)
  rw [signed_row pos fit i]
  have same : decide (((k * rows + i.val : Nat) : Int) < (p.count s d : Int)) =
      decide (k * rows + i.val < p.count s d) := by
    apply decide_eq_decide.mpr
    omega
  rw [same]
  simp

#axiomsClean signed_row
/--
info: Trust assumptions used by signed_row:
  none
-/
#guard_msgs in
#print_trust_assumptions signed_row

#axiomsClean mask_value
/--
info: Trust assumptions used by mask_value:
  none
-/
#guard_msgs in
#print_trust_assumptions mask_value

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
