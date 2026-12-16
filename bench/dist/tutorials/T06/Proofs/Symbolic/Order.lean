import bench.dist.tutorials.T06.Proofs.Symbolic.Waits

/-! #1811. A sender starts at most one packet. The destination's proxy
reads that delivery directly at its per-issuer wait. The rest of the path
to this proxy's marker release is program order. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (waitFor)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private agentEvents from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section

variable {L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

theorem delivery_bound
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (r : Fin (2*L)) : (deliveries (Symbolic.sender r) f.history).length ≤ 1 := by
  obtain ⟨suffix, h⟩ := agentEvents_prefix run (Symbolic.sender r)
  have plan : (script L tma rows cols (Symbolic.sender r)).filterMap started =
      [Symbolic.packet r (rows * cols)] := by
    by_cases pos : 0 < numReaders tma rows cols
    · rw [script_sender_pos tma rows cols pos r]; rfl
    · rw [script_sender_zero tma rows cols (by omega) r]; rfl
  have len := congrArg List.length plan
  rw [← h, List.filterMap_append, List.length_append, List.length_singleton] at len
  have eq := (balance run (Symbolic.sender r)).length_eq
  rw [List.length_append] at eq
  omega

theorem no_second_delivery
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (r : Fin (2*L)) {i j m n : Nat} {t u : Transfer} (lt : i < j)
    (one : f.history[i]? = some (.delivered (Symbolic.sender r) t m))
    (two : f.history[j]? = some (.delivered (Symbolic.sender r) u n)) : False := by
  have late : (f.history.drop (i+1))[j-(i+1)]? = some (.delivered (Symbolic.sender r) u n) := by
    rw [List.getElem?_drop, Nat.add_sub_of_le lt, two]
  have mem : u ∈ deliveries (Symbolic.sender r) (f.history.drop (i+1)) :=
    List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? late, by simp⟩
  have pos := List.length_pos_of_mem mem
  have bound := delivery_bound run r
  obtain ⟨hlt, hit⟩ := List.getElem?_eq_some_iff.mp one
  conv at bound =>
    lhs; arg 1; arg 2; rw [← List.take_append_drop i f.history, List.drop_eq_getElem_cons hlt, hit]
  simp [deliveries] at bound
  unfold deliveries at pos
  omega

theorem delivery_hb_wait
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (r : Fin (2*L)) {p : Addr} (hp : p.space = .global r.val) {j : Nat}
    (wait : f.history[j]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitFor (peer r).val, .noValue⟩)) :
    ∃ i ticket : Nat,
      f.history[i]? = some (.delivered (Symbolic.sender (peer r))
        (Symbolic.packet (peer r) (rows * cols)) ticket) ∧
      HB (launch L tma rows cols w) f.history p i j := by
  obtain ⟨i, ticket, lt, hit⟩ := delivery_before_wait run (peer r) wait
  refine ⟨i, ticket, hit, SyncEdge.hb_of_readsFrom
    (rel := (Symbolic.sender (peer r), Event.complete (Symbolic.packet (peer r) (rows * cols))))
    (acq := (proxy tma rows cols r.val, waitFor (peer r).val))
    (c := .delivered (Symbolic.sender (peer r))) (m := .shmem .release) ?_ ?_ ?_ ?_ ?_⟩
  · refine ⟨.delivered (Symbolic.sender (peer r)), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
    · simp [Event.releaseOf?, packet_completion, Symbolic.finished]
    · simp [Event.acquireOf?, waitFor, WorldBarrier.issuer, Symbolic.sender]
    · exact ⟨rfl, rfl, Or.inr hp⟩
  · simp [hit, Occurrence.event?]
  · simp [wait, Occurrence.event?]
  · simp [Event.releaseOf?, packet_completion, Symbolic.finished]
  · refine ⟨lt, fun k o hik _ hko => ?_, by simp [Counter.IsBarrier]⟩
    intro ae hae b hb hcnt
    cases o with
    | segment => cases hae
    | issued a e =>
      cases Option.some.inj hae
      have mem : e.event ∈ agentEvents a f.history :=
        List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hko, by simp⟩
      have hm := (agentEvents_prefix run a).subset mem
      have act : isActive L tma rows cols a = Bool.true := by
        cases ha : isActive L tma rows cols a
        · rw [script_inactive tma rows cols a ha] at hm; contradiction
        · rfl
      exact ((script_transfers act hm).1 b hb _ hcnt).elim
    | delivered a t start =>
      obtain ⟨q, rfl, rfl⟩ := origin run (List.mem_of_getElem? hko)
      cases Option.some.inj hae
      change (Event.complete _).bump? = some b at hb
      simp only [Event.bump?, packet_completion, Option.some.injEq] at hb
      subst b
      have same : Symbolic.sender q = Symbolic.sender (peer r) :=
        Counter.delivered.inj hcnt
      cases sender_inj same
      exact (no_second_delivery run _ hik hit hko).elim

/-- The payload ordering here stops at the destination's release.
A further marker edge is necessary for each reader. -/
theorem completed_delivery_hb_release
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (2*L)) {p : Addr} (hp : p.space = .global r.val) :
    ∃ i ticket j : Nat,
      f.history[i]? = some (.delivered (Symbolic.sender (peer r))
        (Symbolic.packet (peer r) (rows * cols)) ticket) ∧
      f.history[j]? = some (.issued (proxy tma rows cols r.val) (release tma rows cols r)) ∧
      HB (launch L tma rows cols w) f.history p i j := by
  obtain ⟨idx, inc, waits, _, _, rel⟩ := completed_proxy run done r
  obtain ⟨i, ticket, hit, edge⟩ := delivery_hb_wait run r hp (waits (peer r))
  have lt : (peer r).val < 2*L+2 := by have := (peer r).isLt; omega
  refine ⟨i, ticket, _, hit, rel, edge.tail ?_⟩
  exact ⟨_, _, waits (peer r), rel, inc lt, Or.inl ⟨_, rfl, rfl⟩⟩

end

#axiomsClean delivery_bound
/--
info: Trust assumptions used by delivery_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_bound

#axiomsClean no_second_delivery
/--
info: Trust assumptions used by no_second_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions no_second_delivery

#axiomsClean delivery_hb_wait
/--
info: Trust assumptions used by delivery_hb_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_hb_wait

#axiomsClean completed_delivery_hb_release
/--
info: Trust assumptions used by completed_delivery_hb_release:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_delivery_hb_release

end VeriTile.Bench.T06.Symbolic.Grid
