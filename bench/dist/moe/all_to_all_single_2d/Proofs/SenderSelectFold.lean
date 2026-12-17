import bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelect

/-! #1472. Iterate the D1 sender's two masked scalar folds, keeping
the cumulative vector available for every subsequent route. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

variable {p : Params} {s : Fin p.W} {sms pid : Nat} {st : BlockState}
namespace Select
variable {d : Fin p.W} {prev : Bool}

open private masked_max from bench.dist.moe.all_to_all_single_2d.Proofs.SenderPick

private theorem pick_selected {W : Nat} (j : Fin W) (x : Fin W → Nat) (prev : Bool)
    {st : BlockState}
    (xs : st.regs .int [W] (input prev) = some (Tile.vec (fun i => (x i : Int))))
    (idx : st.regs .nat [W] (offsets prev) = some (Tile.vec (fun i => i.val)))
    (atLane : st.regs .nat [] (lane prev) = some (Tile.scalar j.val)) :
    evalOp (pick W prev) st = some (Tile.scalar (x j : Int)) := by
  have pos : 0 < W := Nat.zero_lt_of_lt j.isLt
  unfold pick
  rw [evalOp.eq_def]
  simp [evalOp,xs,idx,atLane,Tile.reduceMaxInt,TileShape.discreteMaximum]
  split
  · apply congrArg some
    apply Tile.ext
    intro _
    exact masked_max j x
  · rename_i empty
    exact (empty pos).elim

private theorem add (j : Fin p.W) (positive : prev = Bool.true → 0 < d.val)
    (fit : p.totalSend s < 2^31) (inv : Invariant p s d prev j.val st) :
    ∃ out, stepStmts (body p.W prev)
          (st.setReg (lane prev) .nat [] (Tile.scalar j.val)) = some out ∧
      Invariant p s d prev (j.val + 1) out := by
  let a := st.setReg (lane prev) .nat [] (Tile.scalar j.val)
  let b := a.setReg (value prev) .int [] (Tile.scalar (selected p s d prev j : Int))
  let out := b.setReg (dest prev) .int [] (Tile.scalar (partialSum p s d prev (j.val + 1) : Int))
  have go := pick_selected (st := a) j (selected p s d prev) prev
    (by cases prev <;> simpa [a,BlockState.setReg,lane,input] using inv.xs)
    (by cases prev <;> simpa [a,BlockState.setReg,lane,offsets] using inv.idx)
    (by simp [a,BlockState.setReg])
  have acc : b.regs .int [] (dest prev) = some (Tile.scalar (partialSum p s d prev j.val : Int)) := by
    cases prev <;> simpa [b,a,BlockState.setReg,lane,value,dest] using inv.acc
  have term : b.regs .int [] (value prev) = some (Tile.scalar (selected p s d prev j : Int)) := by
    simp [b,BlockState.setReg]
  have plus : evalOp (.intToSigned 32 (.add .int .nil
      (.ref .int [] (dest prev)) (.ref .int [] (value prev)))) b =
        some (Tile.scalar (partialSum p s d prev (j.val + 1) : Int)) := by
    rw [eval_intToSigned]
    simp only [evalOp,acc,term,bind,Option.bind_some,pure]
    apply congrArg some
    apply Tile.ext
    intro _
    change (BitVec.ofInt 32 ((partialSum p s d prev j.val : Int) + selected p s d prev j)).toInt = _
    rw [← Nat.cast_add, next_sum positive]
    have limit := partial_fit (d := d) (prev := prev) fit (j.val + 1)
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  refine ⟨out, ?_, ?_⟩
  · unfold body
    rw [stepStmts.cons_some (stepStmt_assign_eq_some go),
      stepStmts.cons_some (stepStmt_assign_eq_some plus), stepStmts.nil]
  · cases prev <;> refine ⟨⟨?_,?_⟩, ?_,?_,?_,?_⟩ <;>
      simp [out,b,a,BlockState.setReg,lane,value,dest,input,offsets,left,
        inv.rank,inv.sums] <;> first
    | simpa [input] using inv.xs
    | simpa [offsets] using inv.idx
    | simpa [left] using inv.earlier rfl

theorem finish {st : BlockState} {k : Nat} (hk : k ≤ p.W)
    (positive : prev = Bool.true → 0 < d.val) (fit : p.totalSend s < 2^31)
    (inv : Invariant p s d prev k st) :
    ∃ out, stepForRangeAux (lane prev) k p.W 1 (body p.W prev) st = some out ∧
      Invariant p s d prev p.W out := by
  rw [stepForRangeAux, if_neg (by decide)]
  split
  · rename_i lt
    obtain ⟨mid,run,next⟩ := add ⟨k,lt⟩ positive fit inv
    obtain ⟨out,rest,done⟩ := finish (k := k+1) lt positive fit next
    refine ⟨out,?_,done⟩
    simp only [run]
    exact rest
  · have eq : k = p.W := by omega
    exact ⟨st,rfl,eq ▸ inv⟩
termination_by p.W - k
decreasing_by omega

#axiomsClean pick_selected
/--
info: Trust assumptions used by pick_selected:
  none
-/
#guard_msgs in
#print_trust_assumptions pick_selected

#axiomsClean add
/--
info: Trust assumptions used by add:
  none
-/
#guard_msgs in
#print_trust_assumptions add

#axiomsClean finish
/--
info: Trust assumptions used by finish:
  none
-/
#guard_msgs in
#print_trust_assumptions finish

end Select
end VeriTile.Bench.MoeAllToAllSingle2D.Sender
