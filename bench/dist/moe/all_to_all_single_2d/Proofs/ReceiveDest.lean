import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFold

/-! D1 (#1472). Evaluate the output index tile in a compiled receive
iteration. Only the row computations and row stride narrow to int32.
The final column addition goes directly to castIntToNat. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

def destOp (H rows cols : Nat) : Op .nat [rows,cols] :=
  let bid := Op.ref .int [] "bid"
  let start := Op.intToSigned 32 (.mul .int .nil bid (.castNatToInt (.constNat rows)))
  let base := Op.intToSigned 32 (.add .int .nil (.ref .int [] "output_row_offset") start)
  let row := Op.intToSigned 32 (.add .int .scalarL base
    (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [rows] "offset_m"))))
  let stride := Op.intToSigned 32 (.mul .int .scalarR row (.castNatToInt (.constNat H)))
  .castIntToNat (.add .int Broadcast.nil.consL.consR stride
    (.castNatToInt (.expandDim ⟨0, by simp⟩ (.ref .nat [cols] "offset"))))

private theorem narrow {n : Nat} (bound : n < 2^31) :
    (BitVec.ofInt 32 (n : Int)).toInt = n := by
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega

/-- Every tile element has the compact destination index, including
indices excluded by the eventual store mask. -/
theorem dest_value {p : Params} {d s : Fin p.W} {rows cols k : Nat} {st : BlockState}
    (regs : Ready p d s rows cols st)
    (bid : st.regs .int [] "bid" = some (Tile.scalar (k : Int)))
    (width : 0 < p.H) (fit : (p.recvOffset d s + (k+1)*rows) * p.H ≤ 2^31) :
    evalOp (destOp p.H rows cols) st = some
      (⟨fun ij => (p.recvOffset d s + k * rows + ij.1.val) * p.H + ij.2.1.val⟩ :
        Tile .nat [rows,cols]) := by
  unfold destOp
  simp only [evalOp,bind]
  erw [eval_intToSigned, evalOp_expandDim_ref_of_regs _ _ ⟨0, by simp⟩ _ _ _ regs.col]
  erw [evalOp_mul,eval_intToSigned,evalOp_add]
  simp only [eval_intToSigned,evalOp,regs.base,bid,bind,Option.bind_some,pure]
  erw [evalOp_expandDim_ref_of_regs _ _ ⟨1, by simp⟩ _ _ _ regs.row]
  apply congrArg some
  apply Tile.ext
  rintro ⟨i,j,_⟩
  let off := p.recvOffset d s
  have row : off + k*rows + i.val < off + (k+1)*rows := by
    rw [Nat.succ_mul]
    omega
  have stride : (off + k*rows + i.val) * p.H < 2^31 :=
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right row width) fit
  have bound : off + k*rows + i.val < 2^31 :=
    lt_of_le_of_lt (Nat.le_mul_of_pos_right _ width) stride
  change ((BitVec.ofInt 32 ((BitVec.ofInt 32 ((BitVec.ofInt 32
      ((off : Int) + (BitVec.ofInt 32 ((k : Int) * rows)).toInt)).toInt + i.val)).toInt *
      p.H)).toInt + j.val).toNat = (off + k*rows + i.val) * p.H + j.val
  rw [← Nat.cast_mul, narrow (show k*rows < 2^31 by omega),
      ← Nat.cast_add, narrow (show off + k*rows < 2^31 by omega),
      ← Nat.cast_add, narrow bound, ← Nat.cast_mul, narrow stride,
      ← Nat.cast_add, Int.toNat_natCast]

#axiomsClean narrow
/--
info: Trust assumptions used by narrow:
  none
-/
#guard_msgs in
#print_trust_assumptions narrow

#axiomsClean dest_value
/--
info: Trust assumptions used by dest_value:
  none
-/
#guard_msgs in
#print_trust_assumptions dest_value

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
