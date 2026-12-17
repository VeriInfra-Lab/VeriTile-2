import bench.dist.tutorials.T06.Proofs.Nodes.Geometry

/-! The host iterates from the next node up to (but excluding) its
own node, which it handles with a local copy. -/
namespace VeriTile.Bench.T06.Nodes
variable {N L : Nat}

def remote (n : Fin N) (i : Fin (N-1)) : Fin N :=
  ⟨(i.val + 1 + n.val) % N, Nat.mod_lt _ (Nat.zero_lt_of_lt n.isLt)⟩

def peer (r : Fin (N*L)) (i : Fin (N-1)) : Fin (N*L) :=
  onNode r (remote (node r) i)

theorem peer_val (r : Fin (N*L)) (i : Fin (N-1)) :
    (peer r i).val = r.val % L + ((i.val + 1 + r.val / L) % N)*L :=
  onNode_val r (remote (node r) i)

theorem peer_node (r : Fin (N*L)) (i : Fin (N-1)) :
    node (peer r i) = remote (node r) i := node_onNode _ _

theorem peer_localRank (r : Fin (N*L)) (i : Fin (N-1)) :
    localRank (peer r i) = localRank r := localRank_onNode _ _

theorem remote_val (n : Fin N) (i : Fin (N-1)) :
    (remote n i).val = if i.val + 1 + n.val < N then i.val + 1 + n.val
      else i.val + 1 + n.val - N := by
  unfold remote
  dsimp only
  split
  · exact Nat.mod_eq_of_lt (by omega)
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]

theorem remote_ne (n : Fin N) (i : Fin (N-1)) : remote n i ≠ n := by
  have := remote_val n i
  split at this <;> omega

theorem remote_inj (n : Fin N) {i j : Fin (N-1)} (h : remote n i = remote n j) : i = j := by
  have hi := remote_val n i
  have hj := remote_val n j
  split at hi <;> split at hj <;> omega

theorem remote_hits (n t : Fin N) (h : t ≠ n) : ∃ i : Fin (N-1), remote n i = t := by
  let i : Fin (N-1) := ⟨if n.val < t.val then t.val - n.val - 1
    else N + t.val - n.val - 1, by split <;> omega⟩
  refine ⟨i, Fin.ext ?_⟩
  rw [remote_val]
  simp only [i]
  split_ifs <;> omega

/-- The destination rank and source-node slot determine the unique
K12 sender and offset, including wraps at the last node. -/
theorem route_inj {r q : Fin (N*L)} {i j : Fin (N-1)} (same : peer r i = peer q j)
    (slot : node r = node q) : r = q ∧ i = j := by
  have localEq := congrArg localRank same
  rw [peer_localRank, peer_localRank] at localEq
  have eq : r = q := by
    calc
      r = rankAt (node r) (localRank r) := (rankAt_node_localRank r).symm
      _ = q := by rw [slot, localEq, rankAt_node_localRank]
  subst q
  have hn := congrArg node same
  rw [peer_node,peer_node] at hn
  exact ⟨rfl,remote_inj _ hn⟩

theorem route_hits (d : Fin (N*L)) (n : Fin N) (h : n ≠ node d) :
    ∃ i : Fin (N-1), peer (onNode d n) i = d := by
  obtain ⟨i,hi⟩ := remote_hits n (node d) (Ne.symm h)
  exact ⟨i, by rw [peer, node_onNode, hi, onNode_onNode, onNode_self]⟩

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

#axiomsClean remote_val
/--
info: Trust assumptions used by remote_val:
  none
-/
#guard_msgs in
#print_trust_assumptions remote_val

#axiomsClean remote_ne
/--
info: Trust assumptions used by remote_ne:
  none
-/
#guard_msgs in
#print_trust_assumptions remote_ne

#axiomsClean remote_inj
/--
info: Trust assumptions used by remote_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions remote_inj

#axiomsClean remote_hits
/--
info: Trust assumptions used by remote_hits:
  none
-/
#guard_msgs in
#print_trust_assumptions remote_hits

#axiomsClean route_inj
/--
info: Trust assumptions used by route_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions route_inj

#axiomsClean route_hits
/--
info: Trust assumptions used by route_hits:
  none
-/
#guard_msgs in
#print_trust_assumptions route_hits

end VeriTile.Bench.T06.Nodes
