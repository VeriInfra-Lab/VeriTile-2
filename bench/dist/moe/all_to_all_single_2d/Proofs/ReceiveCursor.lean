import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveRoot

/-! #1472. The compiled inter-node CTA makes no K11 call. A successful
copy loop yields a terminal Cursor.prepare with the same memory. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

open private visitWork visitNodes visitNode visitSite Prefix.run lowerSite writeCode noAtomicStmt
  stepPrefixCode stepPrefixStmt Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments

def args (p : Params) (d s : Fin p.W) : LaunchArgs where
  agent := .cta ⟨d.val,[s.val]⟩
  numRanks := p.W
  symmetric := isSymm
  waitReading := .eq
  order _ _ := Equiv.refl _
  wholeCta := Bool.true

def entered (st : BlockState) : BlockState :=
  ((st.setReg role .bool [] (Tile.scalar Bool.false)).setReg "pid" .nat []
    (Tile.scalar (st.pids 0))).setReg branch .bool [] (Tile.scalar Bool.false)

theorem prepared (p : Params) (d s : Fin p.W) (rows cols : Nat) (st out : BlockState)
    (success : stepStmts (setup p rows cols ++ [loop rows (tileBody p d rows cols)])
      (entered st) = some out) :
    ∃ ev, (root p d rows cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
      ev.state = out := by
  obtain ⟨sel,lanes,intra,nodes,call,whole,free,_⟩ := compiled p d rows cols
  have beginRole : stepStmts [.assign .bool [] role (.constBool Bool.false)] st =
      some (st.setReg role .bool [] (Tile.scalar Bool.false)) := by
    simp [stepStmts,stepStmt,evalOp]
  have checkRole : (st.setReg role .bool [] (Tile.scalar Bool.false)).regs .bool [] role =
      some (Tile.scalar Bool.false) := by simp [BlockState.setReg]
  have beginCopy : stepStmts init (st.setReg role .bool [] (Tile.scalar Bool.false)) =
      some (entered st) := by
    simp [init,stepStmts,stepStmt,evalOp,entered,BlockState.setReg]
  have checkBranch : (entered st).regs .bool [] branch = some (Tile.scalar Bool.false) := by
    simp [entered,BlockState.setReg]
  have initFree : noAtomicStmts init = Bool.true := rfl
  simp only [Body.start, Cursor.prepare, nodes, whole, args, Agent.cta?, Agent.rankOf,
    Option.isSome_some, d.isLt, decide_true, Bool.and_true, Bool.not_false,
    Bool.true_or, guard_true, Cursor.enter, visitWork, visitNode, visitNodes, visitSite,
    lowerSite, call, writeCode, Prefix.run, Bind.bind, pure,
    Option.bind_some, Option.map_some, stepPrefixCode_eq, initFree, free,
    show noAtomicStmts [.assign .bool [] role (.constBool Bool.false)] = Bool.true from rfl,
    beginRole,checkRole,beginCopy,checkBranch,success,
    show (Tile.scalar (dtype := .bool) Bool.false).data PUnit.unit = Bool.false by rfl,
    Bool.false_eq_true, ↓reduceIte]
  exact ⟨_,rfl,rfl⟩

theorem at_loop (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState)
    (pid : st.pids 0 = s.val) (splits : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31) :
    ∃ b, b.mem = st.mem ∧ Ready p d s rows cols b ∧
      ∀ out, stepStmt (loop rows (tileBody p d rows cols)) b = some out →
        ∃ ev, (root p d rows cols).start.prepare (args p d s) st = some ⟨ev,none⟩ ∧
          ev.state = out := by
  have rank : (entered st).regs .nat [] "pid" = some (Tile.scalar s.val) := by
    simp [entered,BlockState.setReg,branch,pid]
  obtain ⟨b,run,mem,regs⟩ := setup_run p d s rows cols (entered st) rank splits small fit
  refine ⟨b,mem,regs,fun out finish => prepared p d s rows cols st out ?_⟩
  rw [stepStmts.append_some run,stepStmts.cons_some finish,stepStmts.nil]

#axiomsClean prepared
/--
info: Trust assumptions used by prepared:
  none
-/
#guard_msgs in
#print_trust_assumptions prepared

#axiomsClean at_loop
/--
info: Trust assumptions used by at_loop:
  none
-/
#guard_msgs in
#print_trust_assumptions at_loop

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
