import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyPlan
import bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
import bench.dist.moe.all_to_all_single_2d.Proofs.GridRendezvous
import bench.dist.moe.all_to_all_single_2d.Proofs.GridClear

/-! #1472. Actual firing steps for the two phases of a proxy sweep.
The rendezvous wait needs all arrivals. Its delivery waits do not. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- The first phase can reach the arrival without waiting for other
ranks to arrive. After every arrival the remainder can also fire. -/
theorem observer_ready (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init)
    (trail : Bool) (r : Fin p.W) (h : Emission) (t : List Emission) (k)
    (pc : f.pc (observer trail r) = some (.waiting h t k))
    (phase : (agentEvents (observer trail r) f.history).length <
      (throughArrival trail p.W sms).length ∨
      ∀ j : Fin p.W, arrival trail ∈ agentEvents (observer trail j) f.history) :
    ∃ u, step (launch p sms w) f (.agent (observer trail r)) u := by
  obtain ⟨start, prog, noPut⟩ := observer_plan p sms w trail r
  obtain ⟨actor, data, rfl, hit, _⟩ := (proxy_state run start prog noPut).waiting h t k pc
  cases h with
  | mk a e v =>
    change a = observer trail r at actor
    change v = .noValue at data
    subst a v
    let a := observer trail r
    have own : ∀ x ∈ ([⟨a, e, .noValue⟩] : List Emission), x.actor.within a := by
      intro x hx
      obtain rfl := List.mem_singleton.mp hx
      cases trail <;> rfl
    have clear : ¬ PendingFence f.toMachine ⟨a, e, .noValue⟩ := by
      simp [PendingFence, sent.1]
    let i := (agentEvents a f.history).length
    change (eventsOf trail p.W sms r)[i]? = some e at hit
    unfold eventsOf at hit
    by_cases early : i < (throughArrival trail p.W sms).length
    · rw [List.getElem?_append_left early] at hit
      rcases List.mem_append.mp (List.mem_of_getElem? hit) with wait | bump
      · obtain ⟨s, pid, rfl⟩ := obligation_issuer wait
        exact ⟨_, step.fire pc own
          (.cons (fun _ _ _ h => by simp [Event.accesses] at h)
            (fun _ _ _ h => by simp [Event.accesses] at h) clear
            (.wait a _ .ge _ (.shmem .acquire) _ (sent.2 s pid).2.2.2 (Nat.le_refl _))
            (.nil _))⟩
      · obtain rfl := List.mem_singleton.mp bump
        exact ⟨_, step.fire pc own
          (.cons (fun _ _ _ h => by cases trail <;> simp [arrival, meeting,
              Event.accesses, Bump.accesses, midCounter, trailCounter,
              VeriTile.Dist.HostBarrier.counter] at h)
            (fun _ _ _ _ => clear_of_empty run sent.1 _) clear
            (.bump a _ (Counter.value (fun _ => 0) f.trace (meeting trail))
              (by cases trail <;> exact fun _ => rfl)) (.nil _))⟩
    · have all := phase.resolve_left early
      rw [List.getElem?_append_right (Nat.le_of_not_lt early)] at hit
      rcases List.mem_cons.mp (List.mem_of_getElem? hit) with rfl | release
      · have threshold : ∃ n, f.count? (launch p sms w).initialCount (meeting trail) =
            some n ∧ p.W ≤ n := by
          cases trail
          · exact mid_arrivals_count run all
          · exact trail_arrivals_count run all
        obtain ⟨n, read, ge⟩ := threshold
        exact ⟨_, step.fire pc own
          (.cons (fun _ _ _ h => by cases trail <;> simp [Event.accesses, meeting,
              midCounter, trailCounter, VeriTile.Dist.HostBarrier.counter] at h)
            (fun _ _ _ _ => clear_of_empty run sent.1 _) clear
            (.wait a _ .ge _ (.shmem .acquire) n read ge) (.nil _))⟩
      · cases trail
        · obtain rfl := List.mem_singleton.mp release
          exact ⟨_, step.fire pc own
            (.cons (fun _ _ _ h => by
              simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release,
                Event.accesses, Bump.accesses] at h
              obtain ⟨_, rfl, _⟩ := h
              exact ⟨trivial, Or.inl rfl⟩)
              (fun _ _ _ _ => clear_of_empty run sent.1 _) clear
              (.bump a _ _ (fun _ => marker_value run fresh r)) (.nil _))⟩
        · simp at release

#axiomsClean observer_ready
/--
info: Trust assumptions used by observer_ready:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_ready

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
