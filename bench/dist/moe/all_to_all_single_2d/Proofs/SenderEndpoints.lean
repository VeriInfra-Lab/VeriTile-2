import bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelectMask
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelectFold

/-! #1472. Execute the D1 sender's zero start, predecessor guard
and two scalar selections. Preserve the cumulative vector, including
across an empty route, for the next target. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

variable {p : Params} {s : Fin p.W} {sms pid : Nat} {st : BlockState}
namespace Select
variable {d : Fin p.W} {prev : Bool}

private theorem init_mask (small : p.W ≤ 2^31) (positive : prev = Bool.true → 0 < d.val)
    (live : Live p s d st) (earlier : prev = Bool.false → left p s d st) :
    ∃ mid, Invariant p s d prev 0 mid ∧
      stepStmts (code p.W prev) st =
        stepForRangeAux (lane prev) 0 p.W 1 (body p.W prev) mid := by
  let a := st.setReg (input prev) .int [p.W]
    (Tile.vec (fun i => (selected p s d prev i : Int)))
  let b := a.setReg (offsets prev) .nat [p.W] (Tile.vec (fun i => i.val))
  let mid := b.setReg (dest prev) .int [] (Tile.scalar (0 : Int))
  refine ⟨mid, ?_, ?_⟩
  · cases prev <;> refine ⟨⟨?_,?_⟩,?_,?_,?_,?_⟩ <;>
      simp [mid,b,a,BlockState.setReg,dest,input,offsets,left,live.rank,live.sums,partialSum]
    simpa [left] using earlier rfl
  · unfold code
    rw [stepStmts.cons_some (stepStmt_assign_eq_some (mask_value small positive live)),
      stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _))]
    have zero : evalOp (.full [] (.constInt 0)) b = some (Tile.scalar (0 : Int)) := by
      rw [evalOp_full,evalOp]; rfl
    rw [stepStmts.cons_some (stepStmt_assign_eq_some zero)]
    change stepStmts [_] mid = _
    rw [stepStmts,stepStmt]
    cases stepForRangeAux _ _ _ _ _ _ <;> simp

private theorem select (small : p.W ≤ 2^31) (fit : p.totalSend s < 2^31)
    (positive : prev = Bool.true → 0 < d.val) (live : Live p s d st)
    (earlier : prev = Bool.false → left p s d st) :
    ∃ out, stepStmts (code p.W prev) st = some out ∧ Live p s d out ∧
      (prev = Bool.false → left p s d out) ∧
      out.regs .int [] (dest prev) = some (Tile.scalar (bound p s d prev : Int)) := by
  obtain ⟨mid,inv,init⟩ := init_mask small positive live earlier
  obtain ⟨out,run,done⟩ := finish (Nat.zero_le _) positive fit inv
  have lt : before d prev < p.W := by unfold before; split <;> omega
  exact ⟨out,init.trans run,done.toLive,done.earlier,
    by simpa [partialSum,lt] using done.acc⟩

private theorem start (small : p.W ≤ 2^31) (fit : p.totalSend s < 2^31)
    (live : Live p s d st) :
    ∃ mid, stepStmts (segment p.W) st = stepStmts (code p.W Bool.false) mid ∧
      Live p s d mid ∧ left p s d mid := by
  let a := st.setReg "input_row_start" .int [] (Tile.scalar (0 : Int))
  have base : Live p s d a := by
    constructor <;> simp [a,BlockState.setReg,live.rank,live.sums]
  have zero : evalOp (.full [] (.constInt 0)) st = some (Tile.scalar (0 : Int)) := by
    rw [evalOp_full,evalOp]; rfl
  have test : evalOp (.gt .nat .nil (.ref .nat [] "tgt_rank") (.constNat 0)) a =
      some (Tile.scalar (decide (0 < d.val))) := by
    simp only [evalOp,base.rank]; rfl
  unfold segment
  rw [List.cons_append, List.cons_append, List.nil_append,
    stepStmts.cons_some (stepStmt_assign_eq_some zero)]
  by_cases pos : 0 < d.val
  · obtain ⟨mid,run,regs,_,first⟩ := select (prev := Bool.true) small fit
      (fun _ => pos) base (by simp)
    refine ⟨mid,?_,regs,first⟩
    apply stepStmts.cons_some
    change stepStmt _ a = _
    rw [stepStmt,test,decide_eq_true pos]
    exact run
  · refine ⟨a,?_,base,?_⟩
    · apply stepStmts.cons_some
      change stepStmt _ a = _
      rw [stepStmt,test,decide_eq_false pos]
      rfl
    · have zeroD : d.val = 0 := by omega
      simp [left,a,BlockState.setReg,Params.sendOffset,zeroD]

theorem endpoints (small : p.W ≤ 2^31) (fit : p.totalSend s < 2^31)
    (live : Live p s d st) :
    ∃ out, stepStmts (segment p.W) st = some out ∧ Live p s d out ∧ left p s d out ∧
      out.regs .int [] "input_row_end" =
        some (Tile.scalar ((p.sendOffset s d + p.count s d : Nat) : Int)) := by
  obtain ⟨mid,eq,regs,first⟩ := start small fit live
  obtain ⟨out,run,ok,kept,stop⟩ := select (prev := Bool.false) small fit (by simp) regs
    (fun _ => first)
  exact ⟨out,eq.trans run,ok,kept rfl,stop⟩

#axiomsClean init_mask
/--
info: Trust assumptions used by init_mask:
  none
-/
#guard_msgs in
#print_trust_assumptions init_mask

#axiomsClean select
/--
info: Trust assumptions used by select:
  none
-/
#guard_msgs in
#print_trust_assumptions select

#axiomsClean start
/--
info: Trust assumptions used by start:
  none
-/
#guard_msgs in
#print_trust_assumptions start

#axiomsClean endpoints
/--
info: Trust assumptions used by endpoints:
  none
-/
#guard_msgs in
#print_trust_assumptions endpoints

end Select
end VeriTile.Bench.MoeAllToAllSingle2D.Sender
