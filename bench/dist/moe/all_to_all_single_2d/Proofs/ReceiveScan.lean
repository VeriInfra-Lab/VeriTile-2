import bench.dist.moe.all_to_all_single_2d.Proofs.SenderEndpoints

/-! D1 (#1472). Execute the receive kernel's inclusive split scan.
Its input at destination d is the column of the send matrix indexed by d.
The program uses the receiver's own accumulator register throughout. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout
open private scanned_next from bench.dist.moe.all_to_all_single_2d.Proofs.SenderScan

def transpose (p : Params) : Params := ⟨p.W, p.M, p.H, fun d s => p.count s d⟩

private def addOp (W : Nat) : Op .int [W] :=
  .intToSigned 32 (.add .int (.consSame .nil)
    (.ref .int [W] "output_splits_cumsum")
    (.where (.ge .nat .scalarR (.ref .nat [W] "vt_sum_offsets0") (.ref .nat [] "vt_sum_lane0"))
      (.broadcast (.ref .int [] "vt_sum_value0") [W])
      (.broadcast (.constInt 0) [W])))

private def body (W : Nat) : List Stmt :=
  [.assign .int [] "vt_sum_value0" (Sender.pickOp W),
   .assign .int [W] "output_splits_cumsum" (addOp W)]

def scan (W : Nat) : List Stmt :=
  [.assign .int [W] "vt_sum_input0" (.ref .int [W] "output_splits"),
   .assign .nat [W] "vt_sum_offsets0" (.arange W),
   .assign .int [W] "output_splits_cumsum" (.full [W] (.constInt 0)),
   .forRange "vt_sum_lane0" 0 W 1 (body W)]

/-- The two signed additions differ only in the accumulator name.
The register update on the right is for comparing evaluators only. -/
private theorem rename {W : Nat} (st : BlockState) (y : Tile .int [W])
    (acc : st.regs .int [W] "output_splits_cumsum" = some y) :
    evalOp (addOp W) st =
      evalOp (Sender.sumOp W) (st.setReg "input_splits_cumsum" .int [W] y) := by
  rw [addOp, Sender.sumOp, eval_intToSigned, eval_intToSigned]
  simp [evalOp, BlockState.setReg, acc]

private structure Inv (p : Params) (r : Fin p.W) (pid k : Nat) (st : BlockState) : Prop where
  id : st.regs .nat [] "pid" = some (Tile.scalar pid)
  input : st.regs .int [p.W] "vt_sum_input0" = some (Tile.vec (fun i => (p.count r i : Int)))
  offsets : st.regs .nat [p.W] "vt_sum_offsets0" = some (Tile.vec (fun i => i.val))
  sums : st.regs .int [p.W] "output_splits_cumsum" =
    some (Tile.vec (fun i => (Sender.scanned p r k i : Int)))

variable {p : Params} {r : Fin p.W} {pid : Nat} {st : BlockState}

private theorem one (j : Fin p.W) (fit : p.totalSend r < 2^31) (inv : Inv p r pid j.val st) :
    ∃ out, stepStmts (body p.W) (st.setReg "vt_sum_lane0" .nat [] (Tile.scalar j.val)) =
      some out ∧ out.mem = st.mem ∧ Inv p r pid (j.val + 1) out := by
  let a := st.setReg "vt_sum_lane0" .nat [] (Tile.scalar j.val)
  let b := a.setReg "vt_sum_value0" .int [] (Tile.scalar (p.count r j : Int))
  have pick := Sender.pick_value (s := a) j (p.count r)
    (by simpa [a,BlockState.setReg] using inv.input)
    (by simpa [a,BlockState.setReg] using inv.offsets)
    (by simp [a,BlockState.setReg])
  have safe (i : Fin p.W) : Sender.scanned p r j.val i + p.count r j < 2^31 := by
    have le : Sender.scanned p r j.val i ≤ p.sendOffset r j :=
      prefixSum_mono _ (min_le_left _ _)
    exact lt_of_le_of_lt (Nat.add_le_add_right le _)
      (lt_of_le_of_lt (p.sendOffset_add_le_totalSend r j) fit)
  let y : Tile .int [p.W] := Tile.vec (fun i => (Sender.scanned p r j.val i : Int))
  have acc : b.regs .int [p.W] "output_splits_cumsum" = some y := by
    simpa [b,a,BlockState.setReg] using inv.sums
  have add := Sender.sum_value (st := b.setReg "input_splits_cumsum" .int [p.W] y)
    j (Sender.scanned p r j.val) (p.count r j) safe
    (by simp [BlockState.setReg,y]) (by simpa [b,a,BlockState.setReg] using inv.offsets)
    (by simp [b,a,BlockState.setReg]) (by simp [b,BlockState.setReg])
  rw [← rename b y acc] at add
  simp_rw [← scanned_next] at add
  let out := b.setReg "output_splits_cumsum" .int [p.W]
    (Tile.vec (fun i => (Sender.scanned p r (j.val + 1) i : Int)))
  refine ⟨out, ?_, rfl, ?_⟩
  · change stepStmts (body p.W) a = some out
    unfold body
    rw [stepStmts.cons_some (stepStmt_assign_eq_some pick)]
    change stepStmts _ b = _
    rw [stepStmts.cons_some (stepStmt_assign_eq_some add), stepStmts.nil]
  · constructor <;> simp [out,b,a,BlockState.setReg,inv.id,inv.input,inv.offsets]

private theorem loop {st : BlockState} {k : Nat} (hk : k ≤ p.W) (fit : p.totalSend r < 2^31)
    (inv : Inv p r pid k st) :
    ∃ out, stepForRangeAux "vt_sum_lane0" k p.W 1 (body p.W) st = some out ∧
      out.mem = st.mem ∧ Inv p r pid p.W out := by
  rw [stepForRangeAux, if_neg (by decide)]
  split
  · rename_i lt
    obtain ⟨mid,step,mem,next⟩ := one ⟨k,lt⟩ fit inv
    obtain ⟨out,rest,mem',done⟩ := loop (k := k + 1) lt fit next
    refine ⟨out, ?_, mem'.trans mem, done⟩
    simp only [step]
    exact rest
  · have eq : k = p.W := by omega
    exact ⟨st,rfl,rfl,eq ▸ inv⟩
termination_by p.W - k
decreasing_by omega

/-- Starting after the split-vector load, execute all scan iterations.
The total received count bounds every narrowing. Memory and the source
index in pid are unchanged. -/
theorem scanned (p : Params) (d s : Fin p.W) (st : BlockState)
    (fit : p.totalRecv d < 2^31)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val))
    (xs : st.regs .int [p.W] "output_splits" = some (Tile.vec (fun j => (p.count j d : Int)))) :
    ∃ out, stepStmts (scan p.W) st = some out ∧ out.mem = st.mem ∧
      out.regs .nat [] "pid" = some (Tile.scalar s.val) ∧
      out.regs .int [p.W] "output_splits_cumsum" = some (Sender.cumulative (transpose p) d) := by
  let a := st.setReg "vt_sum_input0" .int [p.W] (Tile.vec (fun j => (p.count j d : Int)))
  let b := a.setReg "vt_sum_offsets0" .nat [p.W] (Tile.vec (fun j => j.val))
  let c := b.setReg "output_splits_cumsum" .int [p.W] (Tile.vec (fun _ => (0 : Int)))
  have base : Inv (transpose p) d s.val 0 c := by
    constructor <;> simp [c,b,a,BlockState.setReg,pid,transpose,Sender.scanned]
  obtain ⟨out,run,mem,done⟩ := loop (p := transpose p) (r := d) (Nat.zero_le _) fit base
  refine ⟨out, ?_, mem, done.id, ?_⟩
  · have input : evalOp (.ref .int [p.W] "output_splits") st = _ := (evalOp_ref ..).trans xs
    have zero : evalOp (.full [p.W] (.constInt 0)) b =
        some (Tile.vec (fun _ => (0 : Int))) := by rw [evalOp_full,evalOp]; rfl
    unfold scan
    rw [stepStmts.cons_some (stepStmt_assign_eq_some input),
      stepStmts.cons_some (stepStmt_assign_eq_some (evalOp_arange _ _))]
    change stepStmts _ b = _
    rw [stepStmts.cons_some (stepStmt_assign_eq_some zero)]
    have code : stepStmt (.forRange "vt_sum_lane0" 0 p.W 1 (body p.W)) c = some out := by
      rw [stepStmt]; exact run
    rw [stepStmts.cons_some code, stepStmts.nil]
  · simpa [Sender.cumulative, Sender.scanned_done] using done.sums

#axiomsClean rename
/--
info: Trust assumptions used by rename:
  none
-/
#guard_msgs in
#print_trust_assumptions rename

#axiomsClean one
/--
info: Trust assumptions used by one:
  none
-/
#guard_msgs in
#print_trust_assumptions one

#axiomsClean loop
/--
info: Trust assumptions used by loop:
  none
-/
#guard_msgs in
#print_trust_assumptions loop

#axiomsClean scanned
/--
info: Trust assumptions used by scanned:
  none
-/
#guard_msgs in
#print_trust_assumptions scanned

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
