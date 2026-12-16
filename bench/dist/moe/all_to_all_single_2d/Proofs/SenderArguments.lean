import bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelect

/-! #1472. The D1 sender's seven assignments after selection of the two
row bounds. Pointers use BF16 element offsets and the count uses bytes. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton Layout

def arguments (p : Params) (s : Fin p.W) : List Stmt :=
  let width := Op.castNatToInt (.constNat p.H)
  let start := Op.ref .int [] "input_row_start"
  let stop := Op.ref .int [] "input_row_end"
  [.assign .int [] "data_size"
     (.mul .int .nil (.mul .int .nil (.sub .int .nil stop start) width)
       (.castNatToInt (.constNat 2))),
   .assign .ptr [] "src_ptr"
     (.ptrAdd .nil (.ptrBase ("send_buf" : RegionName)) (.castIntToNat (.mul .int .nil start width))),
   .assign .ptr [] "dst_ptr"
     (.ptrAdd .nil (.ptrBase ("recv_buf" : RegionName))
       (.mul .nat .nil (.mul .nat .nil (.constNat s.val) (.constNat p.M)) (.constNat p.H))),
   .assign .ptr [] "__triton_dist_site0_arg0"
     (.ptrAdd .nil (.ref .ptr [] "dst_ptr") (.constNat 0)),
   .assign .ptr [] "__triton_dist_site0_arg1"
     (.ptrAdd .nil (.ref .ptr [] "src_ptr") (.constNat 0)),
   .assign .int [] "__triton_dist_site0_arg2" (.ref .int [] "data_size"),
   .assign .nat [] "__triton_dist_site0_arg3" (.ref .nat [] "tgt_rank")]

/-- Evaluate the actual argument arithmetic, preserving the split scan for
later routes. No claim about the block put firing or physical word sizes. -/
theorem assign_arguments {p : Params} {s d : Fin p.W} {st : BlockState}
    (live : Select.Live p s d st) (start : Select.left p s d st)
    (stop : st.regs .int [] "input_row_end" =
      some (Tile.scalar ((p.sendOffset s d + p.count s d : Nat) : Int))) :
    ∃ out, stepStmts (arguments p s) st = some out ∧
      out.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s) ∧
      out.regs .ptr [] "__triton_dist_site0_arg0" =
        some (Tile.scalar (("recv_buf" : RegionName), s.val * p.M * p.H)) ∧
      out.regs .ptr [] "__triton_dist_site0_arg1" =
        some (Tile.scalar (("send_buf" : RegionName), p.sendOffset s d * p.H)) ∧
      out.regs .int [] "__triton_dist_site0_arg2" =
        some (Tile.scalar ((p.count s d * p.H * 2 : Nat) : Int)) ∧
      out.regs .nat [] "__triton_dist_site0_arg3" = some (Tile.scalar d.val) := by
  unfold Select.left at start
  let bytes : Tile .int [] := Tile.scalar ((p.count s d * p.H * 2 : Nat) : Int)
  let src : Tile .ptr [] := Tile.scalar (("send_buf" : RegionName), p.sendOffset s d * p.H)
  let dst : Tile .ptr [] := Tile.scalar (("recv_buf" : RegionName), s.val * p.M * p.H)
  let a := st.setReg "data_size" .int [] bytes
  let b := a.setReg "src_ptr" .ptr [] src
  let c := b.setReg "dst_ptr" .ptr [] dst
  let e := c.setReg "__triton_dist_site0_arg0" .ptr [] dst
  let f := e.setReg "__triton_dist_site0_arg1" .ptr [] src
  let g := f.setReg "__triton_dist_site0_arg2" .int [] bytes
  let out := g.setReg "__triton_dist_site0_arg3" .nat [] (Tile.scalar d.val)
  refine ⟨out, ?_, ?_⟩
  · unfold arguments
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := bytes) ?_)) ?_
    · simp [bytes, evalOp, stop, start, Tile.bop, NumericDType.sub, NumericDType.mul,
        -Tile.scalar_eta, Tile.scalar]
    change stepStmts _ a = _
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := src) ?_)) ?_
    · simp [src, evalOp, a, BlockState.setReg, start, Tile.bop, Tile.ptrAdd, NumericDType.mul,
        -Tile.scalar_eta, Tile.scalar]
      funext _
      rw [← Nat.cast_mul, Int.toNat_natCast]
    change stepStmts _ b = _
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := dst) ?_)) ?_
    · simp [dst, evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, -Tile.scalar_eta, Tile.scalar]
    change stepStmts _ c = _
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := dst) ?_)) ?_
    · simp [c, dst, evalOp, BlockState.setReg, Tile.ptrAdd, -Tile.scalar_eta, Tile.scalar]
    change stepStmts _ e = _
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := src) ?_)) ?_
    · simp [e, c, b, src, evalOp, BlockState.setReg, Tile.ptrAdd, -Tile.scalar_eta, Tile.scalar]
    change stepStmts _ f = _
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := bytes) ?_)) ?_
    · simp [f, e, c, b, a, BlockState.setReg]
    change stepStmts _ g = _
    refine Eq.trans (stepStmts.cons_some (stepStmt_assign_eq_some (v := Tile.scalar d.val) ?_)) ?_
    · simp [g, f, e, c, b, a, BlockState.setReg, live.rank]
    exact stepStmts.nil
  · simp [out, g, f, e, c, b, a, BlockState.setReg, live.sums, dst, src, bytes]

#axiomsClean assign_arguments
/--
info: Trust assumptions used by assign_arguments:
  none
-/
#guard_msgs in
#print_trust_assumptions assign_arguments

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
