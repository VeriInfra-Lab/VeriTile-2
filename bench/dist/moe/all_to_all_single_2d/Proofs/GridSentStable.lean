import bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

/-! D1 (#1472). After the physical senders halt with the engine empty,
a continuation cannot reintroduce a pending transfer. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- Each physical sender's complete multiset of deliveries already
uses its entire budget. A later pending packet would exceed it. -/
theorem Sent.stable {ys : Schedule} {g : Config PC}
    (sent : Sent p sms w f)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (rest : Run (launch p sms w) f ys g) : Sent p sms w g := by
  have reached := chain run rest
  have empty : g.pending = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro o ho
    obtain ⟨s, pid, _, own, _, _⟩ := pending_route reached o ho
    have mem : o.transfer ∈ pendingFor (sendAgent s pid) g.pending :=
      List.mem_filterMap.mpr ⟨o, ho, by simp [own]⟩
    have pos := List.length_pos_of_mem mem
    obtain ⟨_, perm⟩ := sender_packets reached s pid
    have len := perm.length_eq
    obtain ⟨ext, he⟩ := rest.history_ext
    rw [← (sent.2 s pid).2.2.1.length_eq, he] at len
    simp only [deliveries, List.filterMap_append, List.length_append] at len
    omega
  refine ⟨empty, ?_⟩
  intro s pid
  have halted := stays_finished rest (sent.2 s pid).1
  have seq := sender_finished reached s pid halted
  have perm := deliveries_of_issued reached s pid seq empty
  refine ⟨halted, seq, perm, ?_⟩
  rw [counter_exact reached, perm.length_eq]
  simp [planned]

theorem event_stays {ys : Schedule} {g : Config PC} {a : Agent} {e : Event}
    (rest : Run (launch p sms w) f ys g) (h : e ∈ agentEvents a f.history) :
    e ∈ agentEvents a g.history := by
  obtain ⟨ext, he⟩ := rest.history_ext
  rw [he]
  simp only [agentEvents, List.filterMap_append]
  exact List.mem_append_left _ h

#axiomsClean Sent.stable
/--
info: Trust assumptions used by Sent.stable:
  none
-/
#guard_msgs in
#print_trust_assumptions Sent.stable

#axiomsClean event_stays
/--
info: Trust assumptions used by event_stays:
  none
-/
#guard_msgs in
#print_trust_assumptions event_stays

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
