import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveLoad

/-! #1472. Configure the D1 receive tile before entering the copy loop.
Columns outside H are masked. Row and column ranges remain separate. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

def dimensions (H rows cols : Nat) : List Stmt :=
  [.assign .bool [cols] "mask" (.lt .nat .scalarR (.arange cols) (.constNat H)),
   .assign .nat [rows] "offset_m" (.arange rows),
   .assign .nat [cols] "offset" (.arange cols)]

structure Ready (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState) : Prop where
  pid : st.regs .nat [] "pid" = some (Tile.scalar s.val)
  nr : st.regs .int [] "n_row" = some (Tile.scalar (p.count s d : Int))
  base : st.regs .int [] "output_row_offset" = some (Tile.scalar (p.recvOffset d s : Int))
  mask : st.regs .bool [cols] "mask" = some (Tile.vec (fun j => decide (j.val < p.H)))
  row : st.regs .nat [rows] "offset_m" = some (Tile.vec (fun i => i.val))
  col : st.regs .nat [cols] "offset" = some (Tile.vec (fun j => j.val))

theorem ready (p : Params) (d s : Fin p.W) (st : BlockState) (rows cols : Nat)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val))
    (nr : st.regs .int [] "n_row" = some (Tile.scalar (p.count s d : Int)))
    (base : st.regs .int [] "output_row_offset" = some (Tile.scalar (p.recvOffset d s : Int))) :
    ∃ out, stepStmts (dimensions p.H rows cols) st = some out ∧ out.mem = st.mem ∧
      Ready p d s rows cols out := by
  let mask : Tile .bool [cols] := Tile.vec fun j => decide (j.val < p.H)
  have value : evalOp (.lt .nat .scalarR (.arange cols) (.constNat p.H)) st = some mask := by
    simp
    rfl
  let a := st.setReg "mask" .bool [cols] mask
  let b := a.setReg "offset_m" .nat [rows] (Tile.vec (fun i => i.val))
  let out := b.setReg "offset" .nat [cols] (Tile.vec (fun i => i.val))
  refine ⟨out,?_,rfl,?_⟩
  · unfold dimensions
    rw [stepStmts.cons_some (stepStmt_assign_eq_some value),
      stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _)),
      stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _)),stepStmts.nil]
  · constructor <;> simp [out,b,a,BlockState.setReg,mask,base,nr,pid]

#axiomsClean ready
/--
info: Trust assumptions used by ready:
  none
-/
#guard_msgs in
#print_trust_assumptions ready

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
