import bench.dist.moe.all_to_all_single_2d.Proofs.CopyGrid
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveTile
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveScan
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveSelect
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveTrip

/-! #1472. Unfold the CTA role of the compiled D1 inter-node receiver.
The selected PID is the source rank. The loop body remains the one in
the quotation, including its load and masked store. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

def root (p : Params) (d : Fin p.W) (rows cols : Nat) : Body :=
  cp_from_recv_buf "intra_node_sync_buf" "output" "recv_buf" "output_splits"
    d d p.W p.W p.M p.H rows cols Bool.false

def role : RegName := "__triton_dist_role"
def branch : RegName := "__triton_dist_control_1_condition"
def init : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),.assign .bool [] branch (.constBool Bool.false)]

def setup (p : Params) (rows cols : Nat) : List Stmt :=
  load p.W ++ scan p.W ++ (rowCount :: select p.W) ++ dimensions p.H rows cols

def tileBody (p : Params) (d : Fin p.W) (rows cols : Nat) : List Stmt :=
  match (root p d rows cols).nodes with
  | [.site _,.branch _ _ [.code _,_,.code code]] =>
    match code.getLast? with
    | some (.forRangeInt _ _ _ _ body) => body
    | _ => []
  | _ => []

def loop (rows : Nat) (body : List Stmt) : Stmt :=
  .forRangeInt "vt_range_index0" (.castNatToInt (.constNat 0)) (stop rows) (.constNat 1) body

theorem compiled (p : Params) (d : Fin p.W) (rows cols : Nat) :
    ∃ site lanes intra,
      (root p d rows cols).nodes =
        [.site site,.branch role lanes [.code init,.branch branch intra [],
          .code (setup p rows cols ++ [loop rows (tileBody p d rows cols)])]] ∧
      site.call = .selectRole role ∧ (root p d rows cols).wholeSimt = Bool.false ∧
      noAtomicStmts (setup p rows cols ++ [loop rows (tileBody p d rows cols)]) = Bool.true ∧
      (tileBody p d rows cols).length = 3 :=
  ⟨_,_,_,rfl,rfl,rfl,rfl,rfl⟩

theorem setup_run (p : Params) (d s : Fin p.W) (rows cols : Nat) (st : BlockState)
    (pid : st.regs .nat [] "pid" = some (Tile.scalar s.val)) (h : Splits p d st)
    (small : p.W ≤ 2^31) (fit : p.totalRecv d < 2^31) :
    ∃ out, stepStmts (setup p rows cols) st = some out ∧
      out.mem = st.mem ∧ Ready p d s rows cols out := by
  obtain ⟨a,ha,ma,pa,xs⟩ := loaded p d s st pid h
  obtain ⟨b,hb,mb,pb,sums⟩ := scanned p d s a fit pa xs
  have colsAt : Splits p d b := by intro i; rw [mb,ma]; exact h i
  obtain ⟨c,hc,mc,pc,nr,col⟩ := counted p d s b pb colsAt sums
  obtain ⟨e,he,me,pe,nre,base⟩ := selected p d s c small fit pc nr col
  obtain ⟨out,ho,mo,ok⟩ := ready p d s e rows cols pe nre base
  refine ⟨out,?_,mo.trans (me.trans (mc.trans (mb.trans ma))),ok⟩
  rw [setup,List.append_assoc,List.append_assoc,stepStmts.append_some ha,
    stepStmts.append_some hb,List.cons_append,stepStmts.cons_some hc,
    stepStmts.append_some he,ho]

#axiomsClean compiled
/--
info: Trust assumptions used by compiled:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled

#axiomsClean setup_run
/--
info: Trust assumptions used by setup_run:
  none
-/
#guard_msgs in
#print_trust_assumptions setup_run

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
