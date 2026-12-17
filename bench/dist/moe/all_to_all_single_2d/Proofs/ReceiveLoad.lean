import bench.dist.moe.all_to_all_single_2d.Proofs.SenderEndpoints

/-! #1472. Receiver CTA s on rank d loads the column of split counts.
Only the live entries of the split region are constrained. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

def Splits (p : Params) (d : Fin p.W) (st : BlockState) : Prop :=
  ∀ i : Fin p.W, st.mem "output_splits" i.val = .of .int (p.count i d : Int)

def load (W : Nat) : List Stmt :=
  [.assign .nat [W] "offset_pos" (.arange W),
   .assign .int [W] "output_splits"
     (.load .int (.region (Region.cast ("output_splits" : RegionName)) (.ref .nat [W] "offset_pos")) .none)]

def rowCount : Stmt :=
  .assign .int [] "n_row" (.load .int
    (.region (Region.cast ("output_splits" : RegionName)) (.ref .nat [] "pid")) .none)

theorem loaded (p : Params) (d s : Fin p.W) (st : BlockState)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val)) (h : Splits p d st) :
    ∃ out, stepStmts (load p.W) st = some out ∧ out.mem = st.mem ∧
      out.regs .nat [] "pid" = some (Tile.scalar s.val) ∧
      out.regs .int [p.W] "output_splits" = some (Tile.vec (fun j => (p.count j d : Int))) := by
  let pos := st.setReg "offset_pos" .nat [p.W] (Tile.vec (fun i => i.val))
  let col : Tile .int [p.W] := Tile.vec (fun j => (p.count j d : Int))
  have read : evalOp (.load .int (.region (Region.cast ("output_splits" : RegionName))
      (.ref .nat [p.W] "offset_pos")) .none) pos = some col := by
    unfold pos
    rw [evalOp_load_region_none, evalOp_ref_setReg_same]
    apply congrArg some
    apply Tile.ext
    intro i
    change st.readMemValue .int "output_splits" i.1.val = (p.count i.1 d : Int)
    simp only [BlockState.readMemValue, BlockState.readMemTyped, h i.1]
    rfl
  refine ⟨pos.setReg "output_splits" .int [p.W] col,?_,rfl,?_,?_⟩
  · unfold load
    rw [stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _))]
    change stepStmts [_] pos = _
    rw [stepStmts.cons_some (stepStmt_assign_eq_some read),stepStmts.nil]
  · simpa [pos,BlockState.setReg] using pid
  · simp [col,BlockState.setReg]

theorem counted (p : Params) (d s : Fin p.W) (st : BlockState)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val)) (h : Splits p d st)
    (sums : st.regs .int [p.W] "output_splits_cumsum" =
      some (Tile.vec (fun i => ((p.recvOffset d i + p.count i d : Nat) : Int)))) :
    ∃ out, stepStmt rowCount st = some out ∧ out.mem = st.mem ∧
      out.regs .nat [] "pid" = some (Tile.scalar s.val) ∧
      out.regs .int [] "n_row" = some (Tile.scalar (p.count s d : Int)) ∧
      out.regs .int [p.W] "output_splits_cumsum" =
        some (Tile.vec (fun i => ((p.recvOffset d i + p.count i d : Nat) : Int))) := by
  have read : evalOp (.load .int (.region (Region.cast ("output_splits" : RegionName))
      (.ref .nat [] "pid")) .none) st = some (Tile.scalar (p.count s d : Int)) := by
    rw [evalOp_load_region_none,evalOp,pid]
    apply congrArg some
    apply Tile.ext
    intro _
    change st.readMemValue .int "output_splits" s.val = (p.count s d : Int)
    simp only [BlockState.readMemValue, BlockState.readMemTyped, h s]
    rfl
  exact ⟨_,stepStmt_assign_eq_some read,rfl,by simpa [BlockState.setReg] using pid,
    by simp [BlockState.setReg], by simpa [BlockState.setReg] using sums⟩

#axiomsClean loaded
/--
info: Trust assumptions used by loaded:
  none
-/
#guard_msgs in
#print_trust_assumptions loaded

#axiomsClean counted
/--
info: Trust assumptions used by counted:
  none
-/
#guard_msgs in
#print_trust_assumptions counted

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
