import bench.dist.moe.all_to_all_single_2d.Proofs.GridPost

/-! #1472. Each D1 receive cell has at most one delivery writer,
even when the issuer serves several destinations. The wait covers
every physical delivery, not just the last one. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

theorem no_second_write (cap : p.FitsCapacity)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {s d i j : Fin p.W} {x y u v : Nat} (lt : x < y)
    (first : f.history[x]? = some (.delivered (sendAgent s i) (transfer p s i d) u))
    (next : f.history[y]? = some (.delivered (sendAgent s j) (transfer p s j d) v))
    (ti : d ∈ targets p.W sms i) (tj : d ∈ targets p.W sms j)
    (k : Nat) (hk : k < p.count s d * p.H) : False := by
  have same : i = j := by
    simp only [targets, List.mem_filter, beq_iff_eq] at ti tj
    exact Fin.ext (ti.2.symm.trans tj.2)
  subst j
  have pairs := (List.pairwise_append.mp (sender_disjoint cap run s i)).2.1
  unfold deliveries at pairs
  obtain ⟨hx, atX⟩ := List.getElem?_eq_some_iff.mp first
  obtain ⟨hy, atY⟩ := List.getElem?_eq_some_iff.mp next
  have apart := List.pairwise_iff_getElem.mp (List.pairwise_filterMap.mp pairs) x y hx hy lt
  rw [atX, atY] at apart
  have mem : p.recvCell s d k ∈ (transfer p s i d).dst :=
    List.mem_map_of_mem (f := p.recvCell s d) (List.mem_range.mpr hk)
  exact apart _ (by simp) _ (by simp) _ mem mem

theorem delivery_lt (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {s d i : Fin p.W} {x j ticket : Nat} {b : Agent}
    (hit : f.history[x]? = some (.delivered (sendAgent s i) (transfer p s i d) ticket))
    (obs : f.history[j]? = some (.issued b ⟨b, .wait (.delivered (sendAgent s i)) .ge
      (targets p.W sms i).length (.shmem .acquire), .noValue⟩)) :
    x < j := by
  by_contra! ge
  have last := (wait_covers_plan run s i obs).2.2
  have later : (f.history.drop j)[x-j]? = some (.delivered (sendAgent s i)
      (transfer p s i d) ticket) := by
    rw [List.getElem?_drop, Nat.add_sub_of_le ge, hit]
  have mem : transfer p s i d ∈ deliveries (sendAgent s i) (f.history.drop j) :=
    List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? later, by simp⟩
  simp [last] at mem

#axiomsClean no_second_write
/--
info: Trust assumptions used by no_second_write:
  none
-/
#guard_msgs in
#print_trust_assumptions no_second_write

#axiomsClean delivery_lt
/--
info: Trust assumptions used by delivery_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_lt

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
