import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveEntry

/-! #1472. Compare the receiver's successful and failed tile folds
with the compiled CTA evaluator. A two-rank specialization supplies
a nonempty fold with a successful terminal cut. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

open private execute from bench.dist.moe.all_to_all_single_2d.Proofs.CopyGrid

/-- The exact memory result, including failure, of the inter-node CTA evaluator. -/
theorem fold_eq (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState)
    (pid : st.pids 0 = s.val) (splits : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31)
    (pos : 0 < rows) (safe : p.count s d + rows - 1 < 2^31) :
    ∃ b, b.mem = st.mem ∧ Ready p d s rows cols b ∧
      execute stepStmts (root p d rows cols) st =
        (tiles p d s rows cols b).map BlockState.mem ∧
      ∀ out, tiles p d s rows cols b = some out →
        ∃ ev, (root p d rows cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
          ev.state = out := by
  have rank : (entered st).regs .nat [] "pid" = some (Tile.scalar s.val) := by
    simp [entered,BlockState.setReg,branch,pid]
  obtain ⟨b,run,mem,regs⟩ := setup_run p d s rows cols (entered st) rank splits small fit
  have eq : stepStmt (loop rows (tileBody p d rows cols)) b = tiles p d s rows cols b :=
    loop_trips pos safe regs.nr _
  refine ⟨b,mem,regs,?_,fun out h => prepared p d s rows cols st out ?_⟩
  · obtain ⟨sel,lanes,intra,nodes,call,_⟩ := compiled p d rows cols
    have beginCopy : stepStmts init (st.setReg role .bool [] (Tile.scalar Bool.false)) =
        some (entered st) := by
      simp [init,stepStmts,stepStmt,evalOp,entered,BlockState.setReg]
    have test : (entered st).regs .bool [] branch = some (Tile.scalar Bool.false) := by
      simp [entered,BlockState.setReg]
    simp only [execute,nodes,call,beq_self_eq_true,guard_true,bind,Option.bind_some,beginCopy,
      test,show (Tile.scalar (dtype := .bool) Bool.false).data PUnit.unit = Bool.false by rfl,
      Bool.not_false,stepStmts.append_some run,stepStmts,eq]
    cases tiles p d s rows cols b <;> rfl
  · rw [stepStmts.append_some run,stepStmts.cons_some (eq.trans h),stepStmts.nil]

theorem two_rank (d s : Fin 2) (recv out : Nat → MemCell) :
    let p := Sender.two
    let st := CopyGrid.entry d s recv out
    ∃ b final ev, Ready p d s 1024 2 b ∧ tiles p d s 1024 2 b = some final ∧
      (root p d 1024 2).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
      ev.state = final ∧ final.mem = CopyGrid.expect d s recv out := by
  intro p st
  have splits : Splits p d st := by
    intro i
    change Fin 2 at i
    fin_cases i <;> rfl
  have fit : Sender.two.totalRecv d < 2^31 := by fin_cases d <;> decide
  have safe : Sender.two.count s d + 1024 - 1 < 2^31 := by
    simp [Sender.two]; split <;> decide
  obtain ⟨b,_,r,eq,finish⟩ := fold_eq p d s 1024 2 st rfl splits (by change 2 ≤ 2^31; decide) fit
    (by decide) safe
  have success : (tiles p d s 1024 2 b).map BlockState.mem = some (CopyGrid.expect d s recv out) :=
    eq.symm.trans (CopyGrid.exact_cta d s recv out)
  obtain ⟨final,hit,same⟩ := Option.map_eq_some_iff.mp success
  obtain ⟨ev,h,c⟩ := finish final hit
  exact ⟨b,final,ev,r,hit,h,c,same⟩

#axiomsClean fold_eq
/--
info: Trust assumptions used by fold_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions fold_eq

#axiomsClean two_rank
/--
info: Trust assumptions used by two_rank:
  none
-/
#guard_msgs in
#print_trust_assumptions two_rank

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
