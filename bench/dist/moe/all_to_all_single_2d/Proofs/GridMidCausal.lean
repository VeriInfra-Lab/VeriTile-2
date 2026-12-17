import bench.dist.moe.all_to_all_single_2d.Proofs.GridHandoff

/-! D1 (#1472). Locate each active sender's full delivery wait and the
rendezvous wait in the actual history before a mid proxy releases its
marker. The conclusion is a strict ordering of scheduler positions. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midBook)
open private next_agentEvent from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC}

private theorem before_in_history {h : History} {a : Agent} {i j : Nat}
    (lt : (agentEvents a (h.take i)).length < (agentEvents a (h.take j)).length) :
    i < j := by
  by_contra! ge
  have pre := List.prefix_of_prefix_length_le (List.take_prefix j h) (List.take_prefix i h)
    (by simp only [List.length_take]; omega)
  obtain ⟨tail, eq⟩ := pre
  rw [← eq] at lt
  simp [agentEvents] at lt

/-- A program event in a projected prefix has the same position in the
plan as in that projection. Split off its last two entries. -/
private theorem locate {h : History} {a : Agent} {i : Nat} {e : Emission}
    {es : List Event} {rv rel : Event}
    (pre : agentEvents a h <+: es ++ [rv, rel])
    (hit : h[i]? = some (.issued a e)) :
    let k := (agentEvents a (h.take i)).length
    (k < es.length ∧ e.event ∈ es) ∨
    (k = es.length ∧ e.event = rv) ∨ (k = es.length + 1 ∧ e.event = rel) := by
  let k := (agentEvents a (h.take i)).length
  have pos : (es ++ [rv,rel])[k]? = some e.event := by
    have ix := next_agentEvent hit
    obtain ⟨tail, eq⟩ := pre
    rw [← eq, List.getElem?_append_left (List.getElem?_eq_some_iff.mp ix).1]
    exact ix
  by_cases lt : k < es.length
  · rw [List.getElem?_append_left lt] at pos
    exact .inl ⟨lt,List.mem_of_getElem? pos⟩
  have limit : k < es.length + 2 := by
    simpa using (List.getElem?_eq_some_iff.mp pos).1
  rw [List.getElem?_append_right (Nat.le_of_not_lt lt)] at pos
  by_cases eq : k = es.length
  · rw [eq, Nat.sub_self] at pos
    exact .inr (.inl ⟨eq, (Option.some.inj pos).symm⟩)
  · rw [show k - es.length = 1 by omega] at pos
    exact .inr (.inr ⟨show k = es.length + 1 by omega, (Option.some.inj pos).symm⟩)

private theorem outside_arrival {W sms d : Nat} {e : Event}
    (hit : e ∈ throughArrival false W sms) :
    e ≠ .wait midCounter .ge W (.shmem .acquire) ∧ e ≠ (midBook d).release := by
  rcases List.mem_append.mp hit with item | last
  · obtain ⟨s, pid, rfl⟩ := obligation_issuer item
    simp [midCounter, VeriTile.Dist.HostBarrier.counter, midBook, CurrentStreamOrder.Bookkeeping.release]
  · obtain rfl := List.mem_singleton.mp last
    simp [arrival, meeting, midCounter, VeriTile.Dist.HostBarrier.counter, midBook,
      CurrentStreamOrder.Bookkeeping.release]

/-- Every fired mid release follows this same proxy's rendezvous wait,
which follows each active issuer's wait for its full strided loop. -/
theorem mid_causal (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s d pid : Fin p.W) (active : pid.val < sms) (irel : Nat)
    (rel : f.history[irel]? = some (.issued (midProxyOf d)
      ⟨midProxyOf d, (midBook d.val).release, .noValue⟩)) :
    ∃ iw irv : Nat, iw < irv ∧ irv < irel ∧
      f.history[iw]? = some (.issued (midProxyOf d) ⟨midProxyOf d,
        .wait (.delivered (sendAgent s pid)) .ge (targets p.W sms pid).length
          (.shmem .acquire), .noValue⟩) ∧
      f.history[irv]? = some (.issued (midProxyOf d)
        ⟨midProxyOf d, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩) := by
  let a := midProxyOf d
  let rv := Event.wait midCounter .ge p.W (.shmem .acquire)
  let es := throughArrival false p.W sms
  let idx := fun i => (agentEvents a (f.history.take i)).length
  obtain ⟨start, prog, noPut⟩ := observer_plan p sms w false d
  have st := proxy_state run start prog noPut
  have pre : agentEvents a f.history <+: es ++ [rv, (midBook d).release] := st.pre
  have last : idx irel = es.length + 1 := by
    rcases locate pre rel with ⟨_,bad⟩ | ⟨_,bad⟩ | ⟨eq,_⟩
    · exact False.elim ((outside_arrival (d := d) bad).2 rfl)
    · simp [rv, midBook, CurrentStreamOrder.Bookkeeping.release] at bad
    · exact eq
  have mem : rv ∈ agentEvents a f.history := by
    have lt := (List.getElem?_eq_some_iff.mp (next_agentEvent rel)).1
    change idx irel < (agentEvents a f.history).length at lt
    rw [last] at lt
    obtain ⟨tail, eq⟩ := pre
    apply List.mem_of_getElem? (i := es.length)
    rw [← List.getElem?_append_left (l₂ := tail) (by omega), eq]
    simp
  obtain ⟨irv, rvAt⟩ := List.mem_iff_getElem?.mp (st.issued rv mem)
  have mid : idx irv = es.length := by
    rcases locate pre rvAt with ⟨_,bad⟩ | ⟨eq,_⟩ | ⟨_,bad⟩
    · exact False.elim ((outside_arrival (d := d) bad).1 rfl)
    · exact eq
    · cases bad
  obtain ⟨iw, waitAt⟩ := release_waits run d (List.mem_of_getElem? (next_agentEvent rel))
    s pid active
  have early : idx iw < es.length := by
    rcases locate pre waitAt with ⟨lt,_⟩ | ⟨_,bad⟩ | ⟨_,bad⟩
    · exact lt
    · simp [rv, midCounter, VeriTile.Dist.HostBarrier.counter] at bad
    · cases bad
  exact ⟨iw, irv, before_in_history (show idx iw < idx irv by omega),
    before_in_history (show idx irv < idx irel by omega), waitAt, rvAt⟩

#axiomsClean before_in_history
/--
info: Trust assumptions used by before_in_history:
  none
-/
#guard_msgs in
#print_trust_assumptions before_in_history

#axiomsClean locate
/--
info: Trust assumptions used by locate:
  none
-/
#guard_msgs in
#print_trust_assumptions locate

#axiomsClean outside_arrival
/--
info: Trust assumptions used by outside_arrival:
  none
-/
#guard_msgs in
#print_trust_assumptions outside_arrival

#axiomsClean mid_causal
/--
info: Trust assumptions used by mid_causal:
  none
-/
#guard_msgs in
#print_trust_assumptions mid_causal

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
