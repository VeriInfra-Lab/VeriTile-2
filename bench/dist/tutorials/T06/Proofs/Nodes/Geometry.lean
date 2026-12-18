import bench.dist.tutorials.T06.Proofs.Symbolic.Geometry

/-! K12–K14 rank coordinates for #1860. The node count and the ranks
per node are independent. The packet routes preserve the local rank. -/
namespace VeriTile.Bench.T06.Nodes
variable {N L : Nat}

export VeriTile.Bench.T06.Symbolic (onNode onNode_val onNode_parts)

def node (r : Fin (N*L)) : Fin N := (finProdFinEquiv.symm r).1
def localRank (r : Fin (N*L)) : Fin L := (finProdFinEquiv.symm r).2
def rankAt (n : Fin N) (k : Fin L) : Fin (N*L) := finProdFinEquiv (n,k)
theorem node_val (r : Fin (N*L)) : (node r).val = r.val / L := by rfl
theorem localRank_val (r : Fin (N*L)) : (localRank r).val = r.val % L := by rfl

theorem node_rankAt (n : Fin N) (k : Fin L) : node (rankAt n k) = n := by
  exact congrArg Prod.fst (finProdFinEquiv.symm_apply_apply (n,k))

theorem localRank_rankAt (n : Fin N) (k : Fin L) : localRank (rankAt n k) = k := by
  exact congrArg Prod.snd (finProdFinEquiv.symm_apply_apply (n,k))

theorem rankAt_node_localRank (r : Fin (N*L)) : rankAt (node r) (localRank r) = r := by
  exact finProdFinEquiv.apply_symm_apply r


theorem node_onNode (r : Fin (N*L)) (n : Fin N) : node (onNode r n) = n :=
  node_rankAt n (localRank r)

theorem localRank_onNode (r : Fin (N*L)) (n : Fin N) : localRank (onNode r n) = localRank r :=
  localRank_rankAt n (localRank r)

theorem onNode_self (r : Fin (N*L)) : onNode r (node r) = r :=
  rankAt_node_localRank r

theorem onNode_onNode (r : Fin (N*L)) (i j : Fin N) :
    onNode (onNode r i) j = onNode r j := by
  change rankAt j (localRank (onNode r i)) = rankAt j (localRank r)
  rw [localRank_onNode]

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

#axiomsClean node_onNode
/--
info: Trust assumptions used by node_onNode:
  none
-/
#guard_msgs in
#print_trust_assumptions node_onNode

#axiomsClean localRank_onNode
/--
info: Trust assumptions used by localRank_onNode:
  none
-/
#guard_msgs in
#print_trust_assumptions localRank_onNode

#axiomsClean onNode_self
/--
info: Trust assumptions used by onNode_self:
  none
-/
#guard_msgs in
#print_trust_assumptions onNode_self

#axiomsClean onNode_onNode
/--
info: Trust assumptions used by onNode_onNode:
  none
-/
#guard_msgs in
#print_trust_assumptions onNode_onNode

end VeriTile.Bench.T06.Nodes
