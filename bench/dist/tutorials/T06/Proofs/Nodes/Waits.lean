import bench.dist.tutorials.T06.Proofs.Nodes.Delivery

/-! #1860. A K12 issuer wait cannot fire until all N−1 packets
from that sender have been delivered. No completion or progress assumption is needed. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders)
open private agentEvents counter_append_one from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section

variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

/-- A script may start a packet but cannot directly bump a delivery counter. -/
theorem script_transfers {a : Agent} {e : Event} (act : isActive N L tma rows cols a = Bool.true)
    (mem : e ∈ script N L tma rows cols a) :
    (∀ b, e.bump? = some b → ∀ z, b.counter ≠ .delivered z) ∧
    (∀ t, e ≠ .complete t) ∧
    (∀ t, e = .initiate t → ∃ q : Fin (N*L), ∃ i : Fin (N-1), a = Nodes.sender q ∧
      t = Nodes.packet q i (rows * cols)) := by
  rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos, hlt, rfl⟩ | ⟨q, rfl⟩
  · by_cases hn : 0 < numReaders tma rows cols
    · rw [script_sender_pos tma rows cols hn q] at mem
      simp only [List.mem_append, List.mem_singleton, issue_iff] at mem
      rcases mem with ⟨i,rfl⟩ | rfl
      · exact ⟨by simp [Event.bump?], by simp, fun _ h => ⟨q, i, rfl, (Event.initiate.inj h).symm⟩⟩
      · simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?]
    · rw [script_sender_zero tma rows cols (by omega) q, issue_iff] at mem
      obtain ⟨i,rfl⟩ := mem
      exact ⟨by simp [Event.bump?], by simp, fun _ h => ⟨q, i, rfl, (Event.initiate.inj h).symm⟩⟩
  · rw [script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at mem
    subst e
    simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?]
  · rw [script_proxy] at mem
    rcases List.mem_append.mp mem with hw | ht
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hw
      simp [waitFor, Event.bump?]
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with rfl | rfl | rfl <;>
        simp [arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release, Event.bump?]

/-- Every delivery in the history is a K12 packet issued by its own sender. -/
theorem origin
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    {a t i} (mem : Occurrence.delivered a t i ∈ f.history) :
    ∃ q : Fin (N*L), ∃ i : Fin (N-1), a = Nodes.sender q ∧ t = Nodes.packet q i (rows * cols) := by
  have hr : (a, Event.complete t) ∈ f.trace :=
    List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  rcases Run.sources_within (closed_active (N := N) (L := L) tma rows cols w) run _ hr with
    ⟨x, hx, eq⟩ | ⟨x, d, hx, hi, eq⟩
  · obtain ⟨act, hm⟩ := emits_within_mem hx
    exact ((script_transfers act hm).2.1 t (congrArg Prod.snd eq).symm).elim
  · obtain ⟨act, hm⟩ := emits_within_mem hx
    obtain ⟨q, i, hq, hd⟩ := (script_transfers act hm).2.2 d hi
    exact ⟨q, i, (congrArg Prod.fst eq).trans hq, (Event.complete.inj (congrArg Prod.snd eq)).trans hd⟩

theorem delivery_count
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (a : Agent) (h : History) (sub : ∀ o ∈ h, o ∈ f.history) :
    Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) (.delivered a) =
      (deliveries a h).length := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    have prior := ih (fun o ho => sub o (List.mem_append_left _ ho))
    have last := sub x (List.mem_append_right _ List.mem_cons_self)
    rw [List.filterMap_append]
    unfold deliveries at prior ⊢
    rw [List.filterMap_append, List.length_append]
    cases x with
    | segment => simpa [Occurrence.event?] using prior
    | issued b e =>
      have mem : e.event ∈ agentEvents b f.history :=
        List.mem_filterMap.mpr ⟨_, last, by simp⟩
      have hm := (agentEvents_prefix run b).subset mem
      have act : isActive N L tma rows cols b = Bool.true := by
        cases ha : isActive N L tma rows cols b
        · rw [script_inactive tma rows cols b ha] at hm; contradiction
        · rfl
      simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
        List.length_nil, Nat.add_zero]
      rw [counter_append_one]
      cases eq : e.event.bump? with
      | none => exact prior
      | some bump =>
        simp only [if_neg ((script_transfers act hm).1 bump eq a)]
        exact prior
    | delivered b t start =>
      obtain ⟨q, _, rfl, rfl⟩ := origin run last
      simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil]
      rw [counter_append_one]
      by_cases he : Nodes.sender q = a <;>
        simp [Event.bump?, packet_completion, Nodes.finished, he, SignalOp.apply] <;> exact prior

/-- Complete the permutation of the issued stream with the unexecuted
suffix. Once a proxy sees N−1 releases there can be no missing packet,
regardless of the delivery order or payload values. -/
theorem delivery_cover
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (i : Nat) :
    ∃ rest, List.Perm (deliveries (Nodes.sender r) (f.history.take i) ++ rest)
      (packets r (rows*cols)) := by
  obtain ⟨suffix, split⟩ := agentEvents_prefix run (Nodes.sender r)
  have eq := balance run (Nodes.sender r)
  rw [← plan_packets tma rows cols r, ← split, List.filterMap_append]
  have hd : deliveries (Nodes.sender r) f.history =
      deliveries (Nodes.sender r) (f.history.take i) ++ deliveries (Nodes.sender r) (f.history.drop i) := by
    unfold deliveries
    rw [← List.filterMap_append, List.take_append_drop]
  rw [hd] at eq
  have perm := (List.perm_append_comm.trans eq).append_right (suffix.filterMap started)
  simp only [List.append_assoc] at perm
  exact ⟨_, perm⟩

theorem delivery_before_wait
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (off : Fin (N-1)) {b : Agent} {i : Nat}
    (wait : f.history[i]? = some (.issued b ⟨b, waitFor N r.val, .noValue⟩)) :
    ∃ j ticket : Nat, j < i ∧
      f.history[j]? = some (.delivered (Nodes.sender r) (Nodes.packet r off (rows * cols)) ticket) := by
  have tr : f.trace = (f.history.take i).filterMap Occurrence.event? ++
      (b, Event.wait (.delivered (Nodes.sender r)) .ge (N-1) (.shmem .acquire)) ::
      (f.history.drop (i+1)).filterMap Occurrence.event? := by
    unfold Machine.trace
    obtain ⟨lt, atWait⟩ := List.getElem?_eq_some_iff.mp wait
    conv => lhs; rw [← List.take_append_drop i f.history, List.drop_eq_getElem_cons lt, atWait]
    rw [List.filterMap_append]
    rfl
  have pos : N-1 ≤ (deliveries (Nodes.sender r) (f.history.take i)).length := by
    rw [← delivery_count run _ _ (fun _ h => List.mem_of_mem_take h)]
    exact run.waits_held tr (fun _ h => by cases h)
  obtain ⟨rest,perm⟩ := delivery_cover run r i
  have bound := perm.length_eq
  rw [List.length_append, packets, List.length_map, List.length_finRange] at bound
  have empty : rest = [] := List.length_eq_zero_iff.mp (by omega)
  rw [empty, List.append_nil] at perm
  have hm := perm.symm.subset (packet_mem r _ off)
  obtain ⟨o, ho, hit⟩ := List.mem_filterMap.mp hm
  cases o with
  | delivered a d ticket =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hit
    obtain ⟨rfl,rfl⟩ := hit
    obtain ⟨j, hj, he⟩ := List.mem_iff_getElem.mp ho
    rw [List.length_take] at hj
    have bound := lt_of_lt_of_le hj (min_le_right _ _)
    exact ⟨j, ticket, lt_of_lt_of_le hj (min_le_left _ _), by
      rw [List.getElem?_eq_getElem bound, ← List.getElem_take (h := by simpa using hj)]
      exact congrArg some he⟩
  | _ => contradiction

/-- Observe the full delivery-to-release chain in a completed history.
The order here is by occurrence index, with no HB conclusion. -/
theorem completed_order
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r q : Fin (N*L)) (off : Fin (N-1)) :
    let a := WholeGrid.proxy tma rows cols r.val
    ∃ d ticket i j k m : Nat, d < i ∧ i < j ∧ j < k ∧ k < m ∧
      f.history[d]? = some (.delivered (Nodes.sender q) (Nodes.packet q off (rows * cols)) ticket) ∧
      f.history[i]? = some (.issued a ⟨a, waitFor N q.val, .noValue⟩) ∧
      f.history[j]? = some (.issued a ⟨a, arrive, .noValue⟩) ∧
      f.history[k]? = some (.issued a ⟨a, waitAll N L, .noValue⟩) ∧
      f.history[m]? = some (.issued a (release tma rows cols r)) := by
  obtain ⟨p, inc, waits, arr, team, rel⟩ := completed_proxy run done r
  obtain ⟨d, ticket, lt, hit⟩ := delivery_before_wait run q off (waits q)
  exact ⟨d, ticket, _, _, _, _, lt, inc q.isLt, inc (Nat.lt_succ_self _),
    inc (Nat.lt_succ_self _), hit, waits q, arr, team, rel⟩

end

#axiomsClean script_transfers
/--
info: Trust assumptions used by script_transfers:
  none
-/
#guard_msgs in
#print_trust_assumptions script_transfers

#axiomsClean origin
/--
info: Trust assumptions used by origin:
  none
-/
#guard_msgs in
#print_trust_assumptions origin

#axiomsClean delivery_count
/--
info: Trust assumptions used by delivery_count:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_count

#axiomsClean delivery_cover
/--
info: Trust assumptions used by delivery_cover:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_cover

#axiomsClean delivery_before_wait
/--
info: Trust assumptions used by delivery_before_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_before_wait

#axiomsClean completed_order
/--
info: Trust assumptions used by completed_order:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_order

end VeriTile.Bench.T06.Nodes.Grid
