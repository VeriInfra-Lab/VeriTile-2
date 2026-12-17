import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveSource
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveMask
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveScatter

/-! #1472. Evaluate the first two instructions of a compiled receiver
tile. Inactive lanes retain the interpreter's arbitrary BF16 fallback. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

def assignBid : Stmt :=
  .assign .int [] "bid" (.intToSigned 32 (.ref .int [] "vt_range_index0"))

def dataOp (M H rows cols : Nat) : Op .bf16 [rows,cols] :=
  .load .bf16 (.region (Region.cast ("recv_buf" : RegionName)) (sourceOp M H rows cols))
    (.mask (maskOp rows cols))

variable {p : Params} {d s : Fin p.W} {rows cols k : Nat} {st : BlockState}

structure Bounds (p : Params) (d s : Fin p.W) (rows cols k : Nat) : Prop where
  pos : 0 < rows
  width : 0 < p.H
  wide : p.H ≤ cols
  src : (s.val * p.M + (k+1)*rows) * p.H ≤ 2^31
  dst : (p.recvOffset d s + (k+1)*rows) * p.H ≤ 2^31

theorem Bounds.extent (b : Bounds p d s rows cols k) : (k+1)*rows ≤ 2^31 :=
  le_trans (Nat.le_add_left _ _) (le_trans (Nat.le_mul_of_pos_right _ b.width) b.src)

private theorem index_ready (b : Bounds p d s rows cols k) (r : Ready p d s rows cols st) :
    ∃ out, stepStmt assignBid (st.setReg "vt_range_index0" .int [] (Tile.scalar (k : Int))) =
      some out ∧ out.mem = st.mem ∧ Ready p d s rows cols out ∧
      out.regs .int [] "bid" = some (Tile.scalar (k : Int)) := by
  let a := st.setReg "vt_range_index0" .int [] (Tile.scalar (k : Int))
  have lt : k < 2^31 := lt_of_lt_of_le (Nat.lt_succ_self _)
    ((Nat.le_mul_of_pos_right _ b.pos).trans b.extent)
  have value : evalOp (.intToSigned 32 (.ref .int [] "vt_range_index0")) a =
      some (Tile.scalar (k : Int)) := by
    rw [eval_intToSigned]
    simp only [a,evalOp_ref_setReg_same,bind,Option.bind_some,pure]
    apply congrArg some
    apply Tile.ext
    intro _
    change (BitVec.ofInt 32 (k : Int)).toInt = (k : Int)
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  refine ⟨_,stepStmt_assign_eq_some value,rfl,?_,by simp [BlockState.setReg]⟩
  constructor <;> simp [BlockState.setReg,r.pid,r.nr,r.base,r.mask,r.row,r.col]

private theorem read_data (b : Bounds p d s rows cols k) (r : Ready p d s rows cols st)
    (bid : st.regs .int [] "bid" = some (Tile.scalar (k : Int))) :
    ∃ v, evalOp (dataOp p.M p.H rows cols) st = some v ∧
      Reads p.H (p.count s d) (s.val * p.M) k st v := by
  unfold dataOp
  rw [evalOp.eq_def]
  simp only [source_value r bid b.width b.src,mask_value r bid b.pos b.extent,
    bind,Option.bind_some,ite_true]
  refine ⟨_,rfl,?_⟩
  intro ij active
  unfold live at active
  simp [active,addr]

theorem data (b : Bounds p d s rows cols k) (r : Ready p d s rows cols st) :
    ∃ out v, stepStmts [assignBid,.assign .bf16 [rows,cols] "data" (dataOp p.M p.H rows cols)]
      (st.setReg "vt_range_index0" .int [] (Tile.scalar (k : Int))) = some out ∧
      out.mem = st.mem ∧ Ready p d s rows cols out ∧
      out.regs .int [] "bid" = some (Tile.scalar (k : Int)) ∧
      out.regs .bf16 [rows,cols] "data" = some v ∧
      Reads p.H (p.count s d) (s.val * p.M) k st v := by
  obtain ⟨a,assign,mem,rs,bid⟩ := index_ready b r
  obtain ⟨v,read,same⟩ := read_data b rs bid
  refine ⟨a.setReg "data" .bf16 [rows,cols] v,v,?_,mem,?_,?_,?_,?_⟩
  · rw [stepStmts.cons_some assign,stepStmts.cons_some (stepStmt_assign_eq_some read),stepStmts.nil]
  · constructor <;> simp [BlockState.setReg,rs.pid,rs.nr,rs.base,rs.mask,rs.row,rs.col]
  · simpa [BlockState.setReg] using bid
  · simp [BlockState.setReg]
  · intro ij active
    rw [same ij active]
    simp only [BlockState.readMemValue,BlockState.readMemAs,mem]

#axiomsClean Bounds.extent
/--
info: Trust assumptions used by Bounds.extent:
  none
-/
#guard_msgs in
#print_trust_assumptions Bounds.extent

#axiomsClean index_ready
/--
info: Trust assumptions used by index_ready:
  none
-/
#guard_msgs in
#print_trust_assumptions index_ready

#axiomsClean read_data
/--
info: Trust assumptions used by read_data:
  none
-/
#guard_msgs in
#print_trust_assumptions read_data

#axiomsClean data
/--
info: Trust assumptions used by data:
  none
-/
#guard_msgs in
#print_trust_assumptions data

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
