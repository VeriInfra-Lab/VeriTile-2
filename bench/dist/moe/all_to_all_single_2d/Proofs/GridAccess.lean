import bench.dist.moe.all_to_all_single_2d.Proofs.GridFrame
import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyPlan
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyFinish

/-! D1 (#1472). Classify each access in any reachable grid prefix.
Only the copy segment, the release and acquire of a stream marker,
and deliveries on a sender's strided route contribute accesses. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (sendAgent midBook midMarker)
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private stays_finished Issuing.plan issuing from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
open private Sending.waiting from bench.dist.moe.all_to_all_single_2d.Proofs.GridSenderPrefix

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem proxy_access {W r : Nat} {trail : Bool} {e : Event} {k q m}
    (mem : e ∈ eventsOf trail W sms r) (hit : (k,q,m) ∈ e.accesses) :
    trail = false ∧ e = (midBook r).release := by
  rcases List.mem_append.mp mem with early | late
  · rcases List.mem_append.mp early with wait | arrive
    · obtain ⟨s, pid, rfl⟩ := obligation_issuer wait
      contradiction
    · obtain rfl := List.mem_singleton.mp arrive
      cases trail <;> contradiction
  · rcases List.mem_cons.mp late with rfl | release
    · cases trail <;> contradiction
    · cases trail
      · exact ⟨rfl, List.mem_singleton.mp release⟩
      · contradiction

private theorem issued_access
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {a h t cont k q m} (pc : f.pc a = some (.waiting h t cont))
    (hit : (k,q,m) ∈ h.event.accesses) :
    (∃ d : Fin p.W, a = midProxyOf d ∧ h.event = (midBook d).release) ∨
    (∃ d : Fin p.W, a = copyAgentOf d ∧ h.event = (midBook d).acquire) := by
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · have atPlan := (Sending.waiting (Issuing.plan (issuing run s i)) _ _ _ _ pc).2 rfl
    obtain ⟨tr, htr, eq⟩ := List.mem_map.mp (List.mem_of_getElem? atPlan.1)
    obtain ⟨d, _, rfl⟩ := List.mem_map.mp htr
    rw [← eq] at hit
    contradiction
  · obtain ⟨start, prog, noPut⟩ := observer_plan p sms w Bool.false r
    obtain ⟨_, _, _, atPlan, _⟩ := (proxy_state run start prog noPut).waiting h t cont pc
    exact .inl ⟨r, rfl, (proxy_access (List.mem_of_getElem? atPlan) hit).2⟩
  · obtain ⟨n, hn, pos⟩ := copy_cursor run r
    rw [pos] at pc
    rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
      simp [copyCursor] at pc
    obtain ⟨rfl, _, _⟩ := pc
    exact .inr ⟨r, rfl, rfl⟩
  · obtain ⟨start, prog, noPut⟩ := observer_plan p sms w Bool.true r
    obtain ⟨_, _, _, atPlan, _⟩ := (proxy_state run start prog noPut).waiting h t cont pc
    cases (proxy_access (List.mem_of_getElem? atPlan) hit).1
  · have inactive := stays_finished (a := a) run (by
      simp [Launch.initial, launch, withRoutes, start, hn, launch_start_none_of_role p w hn])
    rw [pc] at inactive
    contradiction

private theorem segment_access {a : Agent} {pc : PC} {s : DistState} {seg : Segment} {q k m}
    (code : seg = ((launch p sms w).program a).segment pc)
    (acc : (Occurrence.segment a (seg.reads s) (seg.writes s)).access q k m) :
    ∃ d : Fin p.W, a = copyAgentOf d ∧ seg = p.copyAllSeg d "output" := by
  have nonidle : ∀ b, seg ≠ idleSeg b := by
    rintro b rfl
    cases k <;> cases m <;> simp [Occurrence.access, idleSeg] at acc
  simp only [launch, withRoutes, program] at code
  rcases roleOf_cases (W := p.W) a with ⟨src,i,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | hn
  · simp only [roleOf_send] at code
    unfold sender at code
    split at code <;> exact (nonidle _ code).elim
  · simp only [roleOf_mid] at code
    exact (nonidle _ code).elim
  · simp only [roleOf_copy, launch_program_copy] at code
    cases pc <;> first | exact (nonidle _ code).elim | exact ⟨d, rfl, code⟩
  · simp only [roleOf_trail] at code
    exact (nonidle _ code).elim
  · simp only [hn, launch_program_dummy_of_role p w hn] at code
    exact (nonidle _ code).elim

private def AccessShape (p : Params) (sms : Nat) (x : Occurrence) : Prop :=
  (∃ d : Fin p.W, x = .segment (copyAgentOf d) (p.copyAllReads d) (p.copyAllWrites d "output")) ∨
  (∃ d : Fin p.W, x = .issued (midProxyOf d) ⟨midProxyOf d, (midBook d).release, .noValue⟩) ∨
  (∃ d : Fin p.W, x = .issued (copyAgentOf d) ⟨copyAgentOf d, (midBook d).acquire, .noValue⟩) ∨
  ∃ s d pid : Fin p.W, ∃ start,
    x = .delivered (sendAgent s pid) (transfer p s pid d) start ∧ d ∈ targets p.W sms pid

private theorem history_shape
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {x : Occurrence} {q k m} (mem : x ∈ f.history) (acc : x.access q k m) :
    AccessShape p sms x := by
  let l := launch p sms w
  let ok := fun (v : Config PC) => x ∈ v.history → AccessShape p sms x
  have one {u v xs c} (pre : Run l (l.initial init) xs u) (mv : step l u c v) (old : ok u) :
      ok v := by
    intro hit
    cases mv with
    | @segment a pc seg _ _ code =>
      rcases List.mem_append.mp hit with prior | last
      · exact old prior
      obtain rfl := List.mem_singleton.mp last
      obtain ⟨d, rfl, rfl⟩ := segment_access code acc
      exact .inl ⟨d, rfl⟩
    | @fire a h t cont _ _ pc _ grp =>
      obtain ⟨actor, data, rfl, _⟩ := waiting_kind pre pc
      cases grp with
      | cons _ _ _ _ rest =>
        cases rest
        rcases List.mem_append.mp hit with prior | last
        · exact old prior
        obtain rfl := List.mem_singleton.mp last
        obtain ⟨b, e, v⟩ := h
        dsimp only at actor data
        subst b v
        rcases issued_access pre pc acc with ⟨d, rfl, eq⟩ | ⟨d, rfl, eq⟩
        · change e = _ at eq
          subst e
          exact .inr (.inl ⟨d, rfl⟩)
        · change e = _ at eq
          subst e
          exact .inr (.inr (.inl ⟨d, rfl⟩))
    | @deliver front back o b oldCount pend =>
      rcases List.mem_append.mp hit with prior | last
      · exact old prior
      obtain rfl := List.mem_singleton.mp last
      obtain ⟨s, pid, d, own, target, tr⟩ := pending_route pre o (by simp [pend])
      exact .inr (.inr (.inr ⟨s, d, pid, o.start, by rw [own, tr], target⟩))
  have go {u v xs ys} (steps : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction steps generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun old => ih (append_step past mv) (one past mv old)
  exact go run (.nil _) (by simp [ok, Launch.initial]) mem

/-- An access in a grid history has the same footprint as the single-call
model. A packet also identifies the physical PID responsible for its destination. -/
theorem classify_access
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : f.history[i]? = some x) (hacc : x.access q k m) :
    -- Case 1: `copyAllSeg d` reading `recv_buf` or writing `output`
    (∃ d : Fin p.W, x = .segment (copyAgentOf d) (p.copyAllReads d) (p.copyAllWrites d "output") ∧
      ((k = .load ∧ m = .plain ∧ q ∈ p.copyAllReads d) ∨
       (k = .store ∧ m = .plain ∧ q ∈ p.copyAllWrites d "output"))) ∨
    -- Case 2: `midProxy d` releasing `midMarker d`
    (∃ d : Fin p.W, x = .issued (midProxyOf d) ⟨midProxyOf d, (HostBarrier.midBook d.val).release, .noValue⟩ ∧
      q = HostBarrier.midMarker d.val ∧ k = .update ∧ m = .atomic .gpu .release) ∨
    -- Case 3: `copyAgent d` acquiring `midMarker d`
    (∃ d : Fin p.W, x = .issued (copyAgentOf d) ⟨copyAgentOf d, (HostBarrier.midBook d.val).acquire, .noValue⟩ ∧
      q = HostBarrier.midMarker d.val ∧ k = .load ∧ m = .atomic .gpu .acquire) ∨
    -- Case 4: delivery from the physical sender for this strided destination
    (∃ s d pid : Fin p.W, ∃ start, x = .delivered (sendAgent s pid) (transfer p s pid d) start ∧
      d ∈ targets p.W sms pid ∧
      ((k = .store ∧ m = .plain ∧ ∃ idx < p.count s d * p.H, q = p.recvCell s d idx) ∨
       (k = .load ∧ m = .plain ∧ ∃ idx < p.count s d * p.H, q = p.sendCell s d idx))) := by
  rcases history_shape run (List.mem_of_getElem? hi) hacc with
    ⟨d, rfl⟩ | ⟨d, rfl⟩ | ⟨d, rfl⟩ | ⟨s, d, pid, start, rfl, target⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · exact Or.inl ⟨d, rfl, Or.inl ⟨rfl, rfl, hacc⟩⟩
    · exact Or.inl ⟨d, rfl, Or.inr ⟨rfl, rfl, hacc⟩⟩
  · simp only [Occurrence.access, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release,
      Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inl ⟨d, rfl, rfl, rfl, rfl⟩)
  · simp only [Occurrence.access, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire,
      Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inl ⟨d, rfl, rfl, rfl, rfl⟩))
  · simp only [Occurrence.access, Event.accesses, transfer, sendTransfer, List.mem_append, List.mem_map,
      List.mem_range, Option.map_some, Option.getD_some, Bump.accesses, List.not_mem_nil, or_false] at hacc
    rcases hacc with (⟨_, ⟨idx, hidx, rfl⟩, heq⟩ | hsrc)
    · simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inr (Or.inr (Or.inr ⟨s, d, pid, start, rfl, target, Or.inl ⟨rfl, rfl, idx, hidx, rfl⟩⟩))
    · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
      obtain ⟨_, ⟨idx, hidx, rfl⟩, heq⟩ := hsrc
      simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inr (Or.inr (Or.inr ⟨s, d, pid, start, rfl, target, Or.inr ⟨rfl, rfl, idx, hidx, rfl⟩⟩))

#axiomsClean proxy_access
/--
info: Trust assumptions used by proxy_access:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_access

#axiomsClean issued_access
/--
info: Trust assumptions used by issued_access:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_access

#axiomsClean segment_access
/--
info: Trust assumptions used by segment_access:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_access

#axiomsClean history_shape
/--
info: Trust assumptions used by history_shape:
  none
-/
#guard_msgs in
#print_trust_assumptions history_shape

#axiomsClean classify_access
/--
info: Trust assumptions used by classify_access:
  none
-/
#guard_msgs in
#print_trust_assumptions classify_access

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
