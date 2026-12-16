import bench.dist.moe.all_to_all_single_2d.Proofs.GridConflict

/-! #1472. No store, delivery or resetting counter operation can
interfere with either side of the mid-stream marker handoff. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midMarker midBook)
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers

private theorem segment_avoids {a : Agent} (pc : PC) (mem : DistState) (r : Nat) :
    midMarker r ∉ (((launch p sms w).program a).segment pc).writes mem := by
  simp only [launch, withRoutes, program]
  rcases roleOf_cases (W := p.W) a with ⟨src,i,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | hn
  · simp only [roleOf_send]
    unfold sender
    split <;> exact fun h => h
  · simp only [roleOf_mid]
    exact fun h => h
  · simp only [roleOf_copy, launch_program_copy]
    cases pc <;> try exact fun h => h
    rintro ⟨_,_,_,_,_,bad⟩
    have h := congrArg Addr.region bad
    simp [regAddr, midMarker] at h
  · simp only [roleOf_trail]
    exact fun h => h
  · simp only [hn, launch_program_dummy_of_role p w hn]
    exact fun h => h

theorem marker_adds (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Nat) : ∀ x ∈ f.history, x.onlyAddsTo (.word (midMarker r)) := by
  let l := launch p sms w
  let ok := fun (z : Config PC) => ∀ x ∈ z.history, x.onlyAddsTo (.word (midMarker r))
  have one {u v c xs} (past : Run l (l.initial init) xs u) (mv : step l u c v) (old : ok u) :
      ok v := by
    intro x hx
    cases mv with
    | @segment a pc seg m _ code =>
      rcases List.mem_append.mp hx with last | last
      · exact old _ last
      obtain rfl := List.mem_singleton.mp last
      rw [code]
      intro q eq
      cases eq
      exact segment_avoids pc u.mem r
    | @fire a h t k final vs cursor _ grp =>
      obtain ⟨_, _, rfl, kind⟩ := waiting_kind past cursor
      cases grp with
      | cons _ _ _ action tail =>
        cases tail
        rcases List.mem_append.mp hx with last | last
        · exact old _ last
        obtain rfl := List.mem_singleton.mp last
        change h.event.onlyAddsTo _
        rcases kind with ⟨_,eq⟩ | ⟨_,_,_,_,eq⟩ | ⟨_,_,eq,rv⟩ | ⟨_,_,eq⟩
        · rw [eq]; trivial
        · rw [eq]; trivial
        · simp [eq, Event.onlyAddsTo, rv]
        · simp [eq, Event.onlyAddsTo, midBook, CurrentStreamOrder.Bookkeeping.release]
    | @deliver front back o b oldValue pend =>
      rcases List.mem_append.mp hx with last | last
      · exact old _ last
      obtain rfl := List.mem_singleton.mp last
      obtain ⟨s,i,d,_,_,tr⟩ := pending_route past o (by simp [pend])
      simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, tr, transfer, sendTransfer, Params.recvCell,
        recvAddr, midMarker]
  have go {u v xs ys} (rest : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction rest generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun h => ih (append_step past mv) (one past mv h)
  exact go run (.nil _) (by simp [ok, Launch.initial])

#axiomsClean segment_avoids
/--
info: Trust assumptions used by segment_avoids:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_avoids

#axiomsClean marker_adds
/--
info: Trust assumptions used by marker_adds:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_adds

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
