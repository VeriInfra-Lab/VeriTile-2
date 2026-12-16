import bench.dist.moe.all_to_all_single_2d.Proofs.Sender

/-! D1 sender (#1472). Execute the seven assignments up to the compiled
cumsum loop. The typed load reads every split count from the sender's
input view. This prefix needs no bound on a partial sum. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

def loadCode (W : Nat) : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),
   .assign .nat [] "npid" (.numPrograms 0),
   .assign .nat [W] "offset_pos" (.arange W),
   .assign .int [W] "input_splits"
     (.load .int (.region (Region.cast ("input_splits" : RegionName)) (.ref .nat [W] "offset_pos")) .none),
   .assign .int [W] "vt_sum_input0" (.ref .int [W] "input_splits"),
   .assign .nat [W] "vt_sum_offsets0" (.arange W),
   .assign .int [W] "input_splits_cumsum" (.full [W] (.constInt 0))]

theorem compiled_load (rank W M H elemSize : Nat) :
    (match (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
        rank W M H elemSize).nodes with
    | .code stmts :: _ => stmts.take 7
    | _ => []) = loadCode W := rfl

structure Loaded (p : Params) (s : Fin p.W) (sms pid : Nat) (st : BlockState) : Prop where
  pidReg : st.regs .nat [] "pid" = some (Tile.scalar pid)
  npidReg : st.regs .nat [] "npid" = some (Tile.scalar sms)
  input : st.regs .int [p.W] "vt_sum_input0" = some (Tile.vec (fun d => (p.count s d : Int)))
  offsets : st.regs .nat [p.W] "vt_sum_offsets0" = some (Tile.vec (fun d => d.val))
  zero : st.regs .int [p.W] "input_splits_cumsum" = some (Tile.vec (fun _ => (0 : Int)))

theorem load_ready (p : Params) (s : Fin p.W) (sms pid : Nat) :
    ∃ out, stepStmts (loadCode p.W) (view p s sms pid) = some out ∧ Loaded p s sms pid out := by
  let off : Tile .nat [p.W] := Tile.vec (fun d => d.val)
  let counts : Tile .int [p.W] := Tile.vec (fun d => (p.count s d : Int))
  let a := ((view p s sms pid).setReg "pid" .nat [] (Tile.scalar pid)).setReg
    "npid" .nat [] (Tile.scalar sms)
  let b := a.setReg "offset_pos" .nat [p.W] off
  have read : evalOp (.load .int (.region (Region.cast ("input_splits" : RegionName))
      (.ref .nat [p.W] "offset_pos")) .none) b = some counts := by
    unfold b
    rw [evalOp_load_region_none, evalOp_ref_setReg_same]
    apply congrArg some
    apply Tile.ext
    intro i
    change (view p s sms pid).readMemValue .int "input_splits" i.1.val = (p.count s i.1 : Int)
    simp only [BlockState.readMemValue, BlockState.readMemTyped, view, if_true, i.1.isLt, dif_pos]
    rfl
  let c := (b.setReg "input_splits" .int [p.W] counts).setReg "vt_sum_input0" .int [p.W] counts
  let out := (c.setReg "vt_sum_offsets0" .nat [p.W] off).setReg "input_splits_cumsum" .int
    [p.W] (Tile.vec (fun _ => (0 : Int)))
  have loaded : Loaded p s sms pid out := by
    constructor <;> simp [out, c, b, a, counts, off, BlockState.setReg]
  refine ⟨out, ?_, loaded⟩
  have load := stepStmt_assign_eq_some (name := "input_splits") read
  unfold loadCode
  rw [stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_programId _ _)),
    stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_numPrograms _ _)),
    stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _))]
  change stepStmts _ b = _
  rw [stepStmts.cons_some load,
    stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_ref_setReg_same _ _ _ _ _)),
    stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _))]
  rw [stepStmts, stepStmt, evalOp_full, evalOp]
  exact stepStmts.nil

#axiomsClean compiled_load
/--
info: Trust assumptions used by compiled_load:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_load

#axiomsClean load_ready
/--
info: Trust assumptions used by load_ready:
  none
-/
#guard_msgs in
#print_trust_assumptions load_ready

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
