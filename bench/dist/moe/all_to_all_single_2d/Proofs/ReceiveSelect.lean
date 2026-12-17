import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveScan

/-! D1 (#1472). The receive kernel selects the predecessor in the
inclusive output splits. Its exclusive row offset uses the sender's
selection arithmetic on the transposed count matrix. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout
open Sender.Select (pick partialSum)

private def mask (W : Nat) : Op .int [W] :=
  let pred := Op.intToSigned 32 (.sub .int .nil
    (.intToSigned 32 (.castNatToInt (.ref .nat [] "pid"))) (.constInt 1))
  .where (.eq .int .scalarR (.castNatToInt (.arange W)) pred)
    (.ref .int [W] "output_splits_cumsum") (.broadcast (.constInt 0) [W])

private def body (W : Nat) : List Stmt :=
  [.assign .int [] "vt_sum_value1" (pick W Bool.true),
   .assign .int [] "output_row_offset" (.intToSigned 32
     (.add .int .nil (.ref .int [] "output_row_offset") (.ref .int [] "vt_sum_value1")))]

private def fold (W : Nat) : List Stmt :=
  [.assign .int [W] "vt_sum_input1" (mask W),
   .assign .nat [W] "vt_sum_offsets1" (.arange W),
   .assign .int [] "output_row_offset" (.full [] (.constInt 0)),
   .forRange "vt_sum_lane1" 0 W 1 (body W)]

def select (W : Nat) : List Stmt :=
  [.assign .int [] "output_row_offset" (.full [] (.constInt 0)),
   .ifThen (.gt .nat .nil (.ref .nat [] "pid") (.constNat 0)) (fold W)]

variable {p : Params} {d s : Fin p.W} {st : BlockState}

open private predecessor from bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelectMask
open private pick_selected from bench.dist.moe.all_to_all_single_2d.Proofs.SenderSelectFold

private theorem mask_value (small : p.W ≤ 2^31) (pos : 0 < s.val)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val))
    (sums : st.regs .int [p.W] "output_splits_cumsum" =
      some (Tile.vec (fun i => ((p.recvOffset d i + p.count i d : Nat) : Int)))) :
    evalOp (mask p.W) st =
      some (Tile.vec (fun i => (Sender.Select.selected (transpose p) d s Bool.true i : Int))) := by
  simp only [mask, eval_intToSigned, evalOp, sums, pid, bind, Option.bind_some, pure]
  apply congrArg some
  apply Tile.ext
  rintro ⟨i, _⟩
  change (if decide ((i.val : Int) =
    (BitVec.ofInt 32 ((BitVec.ofInt 32 (s.val : Int)).toInt - 1)).toInt)
    then ((p.recvOffset d i + p.count i d : Nat) : Int) else 0) =
      (Sender.Select.selected (transpose p) d s Bool.true i : Int)
  rw [predecessor s small pos]
  simp [Sender.Select.selected, Sender.Select.before, apply_ite (Nat.cast : Nat → Int)]
  rfl

private structure Inv (p : Params) (d s : Fin p.W) (j : Nat) (st : BlockState) : Prop where
  pid : st.regs .nat [] "pid" = some (Tile.scalar s.val)
  nr : st.regs .int [] "n_row" = some (Tile.scalar (p.count s d : Int))
  xs : st.regs .int [p.W] "vt_sum_input1" =
    some (Tile.vec (fun i => (Sender.Select.selected (transpose p) d s Bool.true i : Int)))
  idx : st.regs .nat [p.W] "vt_sum_offsets1" = some (Tile.vec (fun i => i.val))
  acc : st.regs .int [] "output_row_offset" =
    some (Tile.scalar (partialSum (transpose p) d s Bool.true j : Int))

private theorem add (j : Fin p.W) (pos : 0 < s.val) (fit : p.totalRecv d < 2^31)
    (inv : Inv p d s j.val st) :
    ∃ out, stepStmts (body p.W)
          (st.setReg "vt_sum_lane1" .nat [] (Tile.scalar j.val)) = some out ∧
      out.mem = st.mem ∧ Inv p d s (j.val + 1) out := by
  let x := Sender.Select.selected (transpose p) d s Bool.true
  let y := partialSum (transpose p) d s Bool.true
  let a := st.setReg "vt_sum_lane1" .nat [] (Tile.scalar j.val)
  let b := a.setReg "vt_sum_value1" .int [] (Tile.scalar (x j : Int))
  let out := b.setReg "output_row_offset" .int [] (Tile.scalar (y (j.val + 1) : Int))
  have go := pick_selected (st := a) j x Bool.true
    (by simp [a,BlockState.setReg,Sender.Select.input,inv.xs,x]; rfl)
    (by simp [a,BlockState.setReg,Sender.Select.offsets,inv.idx])
    (by simp [a,BlockState.setReg,Sender.Select.lane])
  have acc : b.regs .int [] "output_row_offset" = some (Tile.scalar (y j.val : Int)) := by
    simp [b,a,BlockState.setReg,inv.acc,y]
  have term : b.regs .int [] "vt_sum_value1" = some (Tile.scalar (x j : Int)) := by
    simp [b,BlockState.setReg]
  have plus : evalOp (.intToSigned 32 (.add .int .nil
      (.ref .int [] "output_row_offset") (.ref .int [] "vt_sum_value1"))) b =
        some (Tile.scalar (y (j.val + 1) : Int)) := by
    rw [eval_intToSigned]
    simp only [evalOp,acc,term,bind,Option.bind_some,pure]
    apply congrArg some
    apply Tile.ext
    intro _
    change (BitVec.ofInt 32 ((y j.val : Int) + x j)).toInt = _
    have sum : y j.val + x j = y (j.val + 1) :=
      Sender.Select.next_sum (p := transpose p) (s := d) (d := s) (prev := Bool.true) (fun _ => pos) j
    rw [← Nat.cast_add, sum]
    have limit : y (j.val + 1) < 2^31 :=
      Sender.Select.partial_fit (p := transpose p) (s := d) (d := s) (prev := Bool.true) fit _
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
  refine ⟨out, ?_, rfl, ?_⟩
  · unfold body
    rw [stepStmts.cons_some (stepStmt_assign_eq_some go),
      stepStmts.cons_some (stepStmt_assign_eq_some plus), stepStmts.nil]
  · constructor <;> simp [out,b,a,BlockState.setReg,inv.pid,inv.nr,inv.xs,inv.idx,y]

private theorem finish {st : BlockState} {k : Nat} (hk : k ≤ p.W) (pos : 0 < s.val)
    (fit : p.totalRecv d < 2^31) (inv : Inv p d s k st) :
    ∃ out, stepForRangeAux "vt_sum_lane1" k p.W 1 (body p.W) st = some out ∧
      out.mem = st.mem ∧ Inv p d s p.W out := by
  rw [stepForRangeAux, if_neg (by decide)]
  split
  · rename_i lt
    obtain ⟨mid,run,frame,next⟩ := add ⟨k,lt⟩ pos fit inv
    obtain ⟨out,rest,mem,done⟩ := finish (k := k+1) lt pos fit next
    refine ⟨out,?_,mem.trans frame,done⟩
    simp only [run]
    exact rest
  · have eq : k = p.W := by omega
    exact ⟨st,rfl,rfl,eq ▸ inv⟩
termination_by p.W - k
decreasing_by omega

/-- The zero source skips the reduction. Otherwise the masked fold
returns the sum through the preceding source, leaving the copy extent,
source index and block memory unchanged. -/
theorem selected (p : Params) (d s : Fin p.W) (st : BlockState)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val))
    (nr : st.regs .int [] "n_row" = some (Tile.scalar (p.count s d : Int)))
    (sums : st.regs .int [p.W] "output_splits_cumsum" =
      some (Tile.vec (fun i => ((p.recvOffset d i + p.count i d : Nat) : Int)))) :
    ∃ out, stepStmts (select p.W) st = some out ∧ out.mem = st.mem ∧
      out.regs .nat [] "pid" = some (Tile.scalar s.val) ∧
      out.regs .int [] "n_row" = some (Tile.scalar (p.count s d : Int)) ∧
      out.regs .int [] "output_row_offset" = some (Tile.scalar (p.recvOffset d s : Int)) := by
  let a := st.setReg "output_row_offset" .int [] (Tile.scalar (0 : Int))
  have keep : a.regs .nat [] "pid" = some (Tile.scalar s.val) := by
    simp [a,BlockState.setReg,pid]
  have zero (u : BlockState) : evalOp (.full [] (.constInt 0)) u = some (Tile.scalar (0 : Int)) := by
    rw [evalOp_full,evalOp]; rfl
  have test : evalOp (.gt .nat .nil (.ref .nat [] "pid") (.constNat 0)) a =
      some (Tile.scalar (decide (0 < s.val))) := by
    simp only [evalOp,keep]; rfl
  unfold select
  rw [stepStmts.cons_some (stepStmt_assign_eq_some (zero st))]
  by_cases pos : 0 < s.val
  · have read := mask_value (d := d) small pos keep (by simp [a,BlockState.setReg,sums])
    let b := a.setReg "vt_sum_input1" .int [p.W]
      (Tile.vec (fun i => (Sender.Select.selected (transpose p) d s Bool.true i : Int)))
    let c := b.setReg "vt_sum_offsets1" .nat [p.W] (Tile.vec (fun i => i.val))
    let mid := c.setReg "output_row_offset" .int [] (Tile.scalar (0 : Int))
    have inv : Inv p d s 0 mid := by
      constructor <;> simp [mid,c,b,a,BlockState.setReg,pid,nr,partialSum]
      rfl
    obtain ⟨out,run,mem,done⟩ := finish (Nat.zero_le _) pos fit inv
    refine ⟨out,?_,mem,done.pid,done.nr,?_⟩
    · refine Eq.trans (b := stepStmts [] out) ?_ stepStmts.nil
      apply stepStmts.cons_some
      change stepStmt _ a = _
      rw [stepStmt,test,decide_eq_true pos]
      change stepStmts (fold p.W) a = some out
      unfold fold
      rw [stepStmts.cons_some (stepStmt_assign_eq_some read),
        stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _)),
        stepStmts.cons_some (stepStmt_assign_eq_some (zero _))]
      change stepStmts [_] mid = _
      rw [stepStmts,stepStmt,run]
      simp
    · have lt : Sender.Select.before (p := transpose p) s Bool.true < p.W := by
        change s.val - 1 < p.W
        omega
      have result := done.acc
      rw [partialSum,if_pos lt] at result
      exact result
  · refine ⟨a,?_,rfl,keep,by simp [a,BlockState.setReg,nr],?_⟩
    · refine Eq.trans (b := stepStmts [] a) ?_ stepStmts.nil
      apply stepStmts.cons_some
      change stepStmt _ a = _
      rw [stepStmt,test,decide_eq_false pos]
      rfl
    · have z : s.val = 0 := by omega
      simp [a,BlockState.setReg,Params.recvOffset,z]

#axiomsClean mask_value
/--
info: Trust assumptions used by mask_value:
  none
-/
#guard_msgs in
#print_trust_assumptions mask_value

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

#axiomsClean selected
/--
info: Trust assumptions used by selected:
  none
-/
#guard_msgs in
#print_trust_assumptions selected

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
