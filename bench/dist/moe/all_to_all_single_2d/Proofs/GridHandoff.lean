import bench.dist.moe.all_to_all_single_2d.Proofs.GridPrograms
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCompleted

/-! #1472. Firing the copy's acquire requires its rank's real mid
release. Even one such release rules out every pending delivery. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midBook midMarker)
open private ordinary ordinary_plan midPlan marker_prefix
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private wait_in from bench.dist.moe.all_to_all_single_2d.Proofs.GridCompleted
open private trace_balance from bench.dist.moe.all_to_all_single_2d.Proofs.GridClear

theorem marker_clear (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Nat) : ¬ InFlight f.trace (midMarker r) := by
  rintro ⟨t, outstanding, hit⟩
  have counts := trace_balance run t
  change f.trace.countP (fun x => x.2 = .initiate t) =
    f.trace.countP (fun x => x.2 = .complete t) + f.pending.countP (fun o => o.transfer = t) at counts
  unfold Transfer.pending at outstanding
  have pos : 0 < f.pending.countP (fun o => o.transfer = t) := by omega
  obtain ⟨o, ho, eq⟩ := List.countP_pos_iff.mp pos
  obtain ⟨s, i, d, _, _, tr⟩ := pending_route run o ho
  rw [← of_decide_eq_true eq, tr] at hit
  obtain ⟨_, _, bad⟩ := List.mem_map.mp hit
  have reg := congrArg Addr.region bad
  simp [midMarker, Params.recvCell, recvAddr] at reg

/-- The mid release follows every issuer's wait, including those with
multiple destinations. Read the evidence from this actual prefix. -/
theorem release_waits (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Fin p.W) (released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history)
    (s i : Fin p.W) (active : i.val < sms) :
    ∃ j : Nat, f.history[j]? = some (.issued (midProxyOf r) ⟨midProxyOf r,
      .wait (.delivered (sendAgent s i)) .ge (targets p.W sms i).length
        (.shmem .acquire), .noValue⟩) := by
  have pre := marker_prefix run r
  have whole : midPlan p sms r <+: agentEvents (midProxyOf r) f.history := by
    apply List.prefix_of_prefix_length_le (List.prefix_append _ _) pre
    by_contra! small
    have sub := List.prefix_of_prefix_length_le pre (List.prefix_append _ _) small.le
    have bad := ordinary_plan (midCall r 0) (midTeam p.W 0) (issued p.W sms) midRound
      _ (sub.subset released)
    simp [ordinary, midBook, CurrentStreamOrder.Bookkeeping.release] at bad
  have cnt := (threshold p.W sms s i).1
  rw [if_pos (lt_min i.isLt active)] at cnt
  have hit : i ∈ targets p.W sms i := by simp [targets, Nat.mod_eq_of_lt active]
  obtain ⟨start, prog, noPut⟩ := observer_plan p sms w false r
  apply List.mem_iff_getElem?.mp
  apply (proxy_state run start prog noPut).issued
  apply whole.subset
  exact List.mem_append_left _ (List.mem_flatMap.mpr ⟨midCall s 0, List.mem_map.mpr
    ⟨s, List.mem_range.mpr s.isLt, rfl⟩, wait_in cnt (List.length_pos_of_mem hit)⟩)

theorem release_drained (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Fin p.W) (released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history) :
    f.pending = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro o ho
  obtain ⟨s, i, d, own, target, _⟩ := pending_route run o ho
  have active : i.val < sms := by
    have eq := beq_iff_eq.mp (List.mem_filter.mp target).2
    rw [← eq]
    exact Nat.mod_lt _ pos
  obtain ⟨_, hit⟩ := release_waits run r released s i active
  have pending := (wait_covers_plan run s i hit).2.1
  have mem : o.transfer ∈ pendingFor (sendAgent s i) f.pending :=
    List.mem_filterMap.mpr ⟨o,ho,by simp [own]⟩
  simp [pending] at mem

#axiomsClean marker_clear
/--
info: Trust assumptions used by marker_clear:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_clear

#axiomsClean release_waits
/--
info: Trust assumptions used by release_waits:
  none
-/
#guard_msgs in
#print_trust_assumptions release_waits

#axiomsClean release_drained
/--
info: Trust assumptions used by release_drained:
  none
-/
#guard_msgs in
#print_trust_assumptions release_drained

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
