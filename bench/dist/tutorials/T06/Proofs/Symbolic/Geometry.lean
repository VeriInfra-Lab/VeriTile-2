import Mathlib.Logic.Equiv.Fin.Basic
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K12's node-major rank layout. Reindexing by node works for any number
of nodes. The one-packet schedule below specializes it to two nodes. -/
namespace VeriTile.Bench.T06.Symbolic
variable {N L : Nat}

/-- Change the node, retaining the source rank's index within its node. -/
def onNode (r : Fin (N*L)) (n : Fin N) : Fin (N*L) :=
  finProdFinEquiv (n, (finProdFinEquiv.symm r).2)

theorem onNode_val (r : Fin (N*L)) (n : Fin N) :
    (onNode r n).val = r.val % L + n.val * L := by
  rw [Nat.mul_comm n.val]
  rfl

theorem onNode_parts (r : Fin (N*L)) (n : Fin N) :
    (onNode r n).val / L = n.val ∧ (onNode r n).val % L = r.val % L := by
  have h : finProdFinEquiv.symm (onNode r n) = (n, (finProdFinEquiv.symm r).2) :=
    finProdFinEquiv.symm_apply_apply _
  exact ⟨congrArg (fun x => x.1.val) h, congrArg (fun x => x.2.val) h⟩

def node (r : Fin (2*L)) : Fin 2 := (finProdFinEquiv.symm r).1
def localRank (r : Fin (2*L)) : Fin L := (finProdFinEquiv.symm r).2
def rankAt (n : Fin 2) (k : Fin L) : Fin (2*L) := finProdFinEquiv (n,k)
def other (n : Fin 2) : Fin 2 := ⟨(1+n.val)%2, Nat.mod_lt _ (by decide)⟩
def peer (r : Fin (2*L)) : Fin (2*L) := rankAt (other (node r)) (localRank r)

theorem node_val (r : Fin (2*L)) : (node r).val = r.val / L := by rfl
theorem localRank_val (r : Fin (2*L)) : (localRank r).val = r.val % L := by rfl

theorem node_rankAt (n : Fin 2) (k : Fin L) : node (rankAt n k) = n := by
  exact congrArg Prod.fst (finProdFinEquiv.symm_apply_apply (n,k))

theorem localRank_rankAt (n : Fin 2) (k : Fin L) : localRank (rankAt n k) = k := by
  exact congrArg Prod.snd (finProdFinEquiv.symm_apply_apply (n,k))

theorem rankAt_node_localRank (r : Fin (2*L)) : rankAt (node r) (localRank r) = r := by
  exact finProdFinEquiv.apply_symm_apply r

theorem other_other (n : Fin 2) : other (other n) = n := by
  revert n
  decide

theorem other_ne (n : Fin 2) : other n ≠ n := by
  revert n
  decide

theorem peer_val (r : Fin (2*L)) :
    (peer r).val = r.val % L + ((1+r.val/L)%2)*L := by
  exact onNode_val r (other (node r))

theorem peer_node (r : Fin (2*L)) : node (peer r) = other (node r) := by
  exact node_rankAt _ _

theorem peer_localRank (r : Fin (2*L)) : localRank (peer r) = localRank r := by
  exact localRank_rankAt _ _

theorem peer_peer (r : Fin (2*L)) : peer (peer r) = r := by
  rw [peer, peer_node, peer_localRank, other_other, rankAt_node_localRank]

theorem peer_ne (r : Fin (2*L)) : peer r ≠ r := by
  intro h
  exact other_ne (node r) ((peer_node r).symm.trans (congrArg node h))

#axiomsClean onNode_val
/--
info: Trust assumptions used by onNode_val:
  none
-/
#guard_msgs in
#print_trust_assumptions onNode_val
#axiomsClean onNode_parts
/--
info: Trust assumptions used by onNode_parts:
  none
-/
#guard_msgs in
#print_trust_assumptions onNode_parts
#axiomsClean node_val
/--
info: Trust assumptions used by node_val:
  none
-/
#guard_msgs in
#print_trust_assumptions node_val
#axiomsClean localRank_val
/--
info: Trust assumptions used by localRank_val:
  none
-/
#guard_msgs in
#print_trust_assumptions localRank_val
#axiomsClean node_rankAt
/--
info: Trust assumptions used by node_rankAt:
  none
-/
#guard_msgs in
#print_trust_assumptions node_rankAt
#axiomsClean localRank_rankAt
/--
info: Trust assumptions used by localRank_rankAt:
  none
-/
#guard_msgs in
#print_trust_assumptions localRank_rankAt
#axiomsClean rankAt_node_localRank
/--
info: Trust assumptions used by rankAt_node_localRank:
  none
-/
#guard_msgs in
#print_trust_assumptions rankAt_node_localRank
#axiomsClean other_other
/--
info: Trust assumptions used by other_other:
  none
-/
#guard_msgs in
#print_trust_assumptions other_other
#axiomsClean other_ne
/--
info: Trust assumptions used by other_ne:
  none
-/
#guard_msgs in
#print_trust_assumptions other_ne
#axiomsClean peer_val
/--
info: Trust assumptions used by peer_val:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_val
#axiomsClean peer_node
/--
info: Trust assumptions used by peer_node:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_node
#axiomsClean peer_localRank
/--
info: Trust assumptions used by peer_localRank:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_localRank
#axiomsClean peer_peer
/--
info: Trust assumptions used by peer_peer:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_peer
#axiomsClean peer_ne
/--
info: Trust assumptions used by peer_ne:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_ne

end VeriTile.Bench.T06.Symbolic
