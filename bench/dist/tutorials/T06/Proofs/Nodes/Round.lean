import bench.dist.tutorials.T06.Proofs.Nodes.Handoff
import bench.dist.tutorials.T06.Proofs.Nodes.Roster

/-! When a proxy's team wait fires, every member has arrived.
The ordering also holds before the remaining readers have started. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private agentEvents agentEvents_append agentEvents_mem_iff next_agentEvent
  from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

private theorem rendezvous_writer
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    {o : Occurrence} (mem : o ∈ f.history) {ae : Agent × Event} (ev : o.event? = some ae)
    {b : Bump} (bump : ae.2.bump? = some b) (eq : b.counter = .rendezvous 1) :
    ae.1 ∈ (ranks N L).map (proxy tma rows cols) ∧ ae.2 = arrive ∧
      o = .issued ae.1 ⟨ae.1, arrive, .noValue⟩ := by
  have seen : ae ∈ f.trace := List.mem_filterMap.mpr ⟨_, mem, ev⟩
  obtain ⟨q, actor⟩ : ∃ q : Fin (N*L), ae.1 = proxy tma rows cols q.val := by
    by_contra! absent
    have quiet := (non_proxy_quiet run seen absent).1 b bump
    rw [eq] at quiet
    exact quiet trivial
  have proj : ae ∈ f.trace.filter (fun y => decide (y.1 = proxy tma rows cols q.val)) :=
    List.mem_filter.mpr ⟨seen, decide_eq_true actor⟩
  rw [trace_filter_proxy run q] at proj
  obtain ⟨e, eMem, same⟩ := List.mem_map.mp proj
  have plan := (agentEvents_prefix run _).subset eMem
  rw [script_proxy] at plan
  have isArr : ae.2 = arrive := by
    rw [← same] at bump ⊢
    change e.bump? = some b at bump
    rcases List.mem_append.mp plan with waits | tail
    · obtain ⟨u,_,rfl⟩ := List.mem_map.mp waits
      cases bump
    simp only [List.mem_cons, List.not_mem_nil, or_false] at tail
    rcases tail with rfl | rfl | rfl
    · rfl
    · cases bump
    · simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?, Option.some.injEq] at bump
      subst b; cases eq
  refine ⟨List.mem_map.mpr ⟨q.val, List.mem_range.mpr q.isLt, actor.symm⟩, isArr, ?_⟩
  cases o with
  | segment => cases ev
  | delivered => cases Option.some.inj ev; cases isArr
  | issued a x =>
    cases Option.some.inj ev
    have value := issued_shape run a x mem
    change x.event = arrive at isArr
    rw [isArr] at value
    rw [value]

/-- The prefix before a fired team wait has an actual arrival from each proxy.
Take the earliest witness to match the exact arrival index used by RoundEdge. -/
theorem rendezvous_round
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) {p : Addr} (hp : p.space = .global r.val) {j : Nat}
    (wait : f.history[j]? = some (.issued (proxy tma rows cols r.val)
      ⟨proxy tma rows cols r.val, waitAll N L, .noValue⟩)) (k : Fin (N*L)) :
    ∃ i < j, f.history[i]? = some (.issued (proxy tma rows cols k.val)
      ⟨proxy tma rows cols k.val, arrive, .noValue⟩) ∧
      RoundEdge (launch N L tma rows cols w) f.history p i j := by
  classical
  let members := (ranks N L).map (proxy tma rows cols)
  let pre := (f.history.take j).filterMap Occurrence.event?
  let post := (f.history.drop (j+1)).filterMap Occurrence.event?
  have tr : f.trace = pre ++ (proxy tma rows cols r.val, waitAll N L) :: post := by
    obtain ⟨lt, hit⟩ := List.getElem?_eq_some_iff.mp wait
    unfold Machine.trace
    conv_lhs => arg 2; rw [← List.take_append_drop j f.history, List.drop_eq_getElem_cons lt, hit]
    rw [List.filterMap_append]
    rfl
  have roster : (launch N L tma rows cols w).roster (.rendezvous 1) = some members := by
    simp [launch, members]
  have mem (q : Fin (N*L)) : proxy tma rows cols q.val ∈ members :=
    List.mem_map.mpr ⟨q.val, List.mem_range.mpr q.isLt, rfl⟩
  have nodup : members.Nodup :=
    List.nodup_range.map (by intro x y h; simpa [proxy] using h)
  have pos := ((whole_grid_rosters run pre _ post tr (.rendezvous 1) trivial).2
    .ge (N*L) (.shmem .acquire) members rfl roster).2.2.1
  have all (a : Agent) (ha : a ∈ members) :
      ∃ i < j, f.history[i]? = some (.issued a ⟨a, arrive, .noValue⟩) := by
    have lag := (whole_grid_sound N L tma rows cols w).no_lag run (c := .rendezvous 1) trivial roster pre
      (proxy tma rows cols r.val) .ge (N*L) (.shmem .acquire) post tr a ha
    have z := lt_of_lt_of_le pos lag
    obtain ⟨ae,hm,hb⟩ := List.countP_pos_iff.mp z
    obtain ⟨actor, ctr⟩ := of_decide_eq_true hb
    obtain ⟨b,bump,eq⟩ := Option.map_eq_some_iff.mp ctr
    obtain ⟨o, occ, ev⟩ := List.mem_filterMap.mp hm
    have hit := (rendezvous_writer run (List.mem_of_mem_take occ) ev bump eq).2.2
    rw [actor] at hit
    obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp occ
    have h := (List.getElem?_eq_some_iff.mp hi).1
    rw [List.length_take] at h
    have lt := lt_of_lt_of_le h (min_le_left _ _)
    rw [List.getElem?_take_of_lt lt] at hi
    exact ⟨i,lt,by rw [hi,hit]⟩
  have witness := all _ (mem k)
  let i := Nat.find witness
  obtain ⟨lt, hit⟩ := Nat.find_spec witness
  change f.history[i]? = some (.issued (proxy tma rows cols k.val)
    ⟨proxy tma rows cols k.val, arrive, .noValue⟩) at hit
  refine ⟨i, lt, hit, .rendezvous 1, proxy tma rows cols k.val, proxy tma rows cols r.val,
    .shmem .release, .shmem .acquire, members, 1, trivial, roster, nodup, mem k, mem r,
    rfl, by decide, lt, by simp [hit, Occurrence.event?, arrive],
    by simp [wait, Occurrence.event?, waitAll, members, ranks], ?_, ⟨?_, ?_⟩, ⟨rfl,rfl,Or.inr hp⟩⟩
  · intro o ho ae ev b bump eq
    obtain ⟨hm,ha,_⟩ := rendezvous_writer run (List.mem_of_mem_take ho) ev bump eq
    exact ⟨hm,ha⟩
  · have zero : ((f.history.take i).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = proxy tma rows cols k.val ∧
          ae.2.bump? = some ⟨.rendezvous 1, .add, 1, .shmem .release⟩)) = 0 := by
      apply List.countP_eq_zero.mpr
      intro ae hmem hb
      obtain ⟨actor,bump⟩ := of_decide_eq_true hb
      obtain ⟨o,occ,ev⟩ := List.mem_filterMap.mp hmem
      have earlier := (rendezvous_writer run (List.mem_of_mem_take occ) ev bump rfl).2.2
      rw [actor] at earlier
      obtain ⟨u,hu⟩ := List.mem_iff_getElem?.mp occ
      have h := (List.getElem?_eq_some_iff.mp hu).1
      rw [List.length_take] at h
      have ult := lt_of_lt_of_le h (min_le_left _ _)
      rw [List.getElem?_take_of_lt ult] at hu
      exact Nat.find_min witness ult ⟨lt_trans ult lt, by rw [hu, earlier]⟩
    dsimp only
    rw [List.take_add_one, hit, List.filterMap_append, List.countP_append, zero]
    simp [Occurrence.event?, arrive, Event.bump?]
  · intro a ha
    obtain ⟨u,ult,hu⟩ := all a ha
    apply List.countP_pos_iff.mpr
    refine ⟨(a, arrive), List.mem_filterMap.mpr
      ⟨Occurrence.issued a ⟨a, arrive, .noValue⟩, ?_, rfl⟩, by simp [arrive, Event.bump?]⟩
    exact List.mem_of_getElem? (by rw [List.getElem?_take_of_lt ult]; exact hu)

private theorem issue_after_prefix
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    {a : Agent} {i : Nat} {e : Event} (hit : f.history[i]? = some (.issued a ⟨a,e,.noValue⟩))
    (xs ys : List Event) (plan : script N L tma rows cols a = xs ++ ys)
    (away : e ∉ xs) {prior : Event} (has : prior ∈ xs) :
    ∃ j < i, f.history[j]? = some (.issued a ⟨a,prior,.noValue⟩) := by
  let n := (agentEvents a (f.history.take i)).length
  have seen : (agentEvents a f.history)[n]? = some e := next_agentEvent hit
  obtain ⟨suffix, same⟩ := agentEvents_prefix run a
  have next : (xs ++ ys)[n]? = some e := by
    rw [← plan, ← same, List.getElem?_append_left (List.getElem?_eq_some_iff.mp seen).1]
    exact seen
  have le : xs.length ≤ n := by
    by_contra! lt
    rw [List.getElem?_append_left lt] at next
    exact away (List.mem_of_getElem? next)
  obtain ⟨k, kth⟩ := List.mem_iff_getElem?.mp has
  have lt := (List.getElem?_eq_some_iff.mp kth).1
  have early : (agentEvents a (f.history.take i))[k]? = some prior := by
    conv_lhs at same => arg 1; arg 2; rw [← List.take_append_drop i f.history]
    rw [agentEvents_append, List.append_assoc, plan] at same
    rw [← List.getElem?_append_left (l₂ := agentEvents a (f.history.drop i) ++ suffix)
        (lt_of_lt_of_le lt le), same, List.getElem?_append_left lt]
    exact kth
  have shape : ∀ o ∈ f.history.take i, ∀ b x, o = .issued b x → x = ⟨b, x.event, .noValue⟩ := by
    rintro o mem b x rfl
    exact issued_shape run b x (List.mem_of_mem_take mem)
  obtain ⟨j,hj⟩ := (agentEvents_mem_iff shape).mp (List.mem_of_getElem? early)
  have bound := (List.getElem?_eq_some_iff.mp hj).1
  rw [List.length_take] at bound
  have hji := lt_of_lt_of_le bound (min_le_left _ _)
  rw [List.getElem?_take_of_lt hji] at hj
  exact ⟨j,hji,hj⟩

/-- The proxy's team wait is ordered after all N*L arrivals, even on a
prefix. At the reading rank, every sender's delivery of each offset
is ordered before the nonempty reader segment via that same wait. -/
theorem whole_grid_delivery_hb_reader
    (fresh : ∀ r : Fin (N*L), (init.cell (marker r)).readAs .nat = some 0)
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r src : Fin (N*L)) (off : Fin (N-1)) {pid readIdx : Nat} {p : Addr}
    (hp : p.space = .global r.val)
    (hread : f.history[readIdx]? = some (readerOcc tma rows cols pid r))
    (hne : Readers.reads r (rows * cols) ≠ ∅ ∨ Readers.writes tma r rows cols pid ≠ ∅) :
    ∃ delIdx start waitIdx arrIdx geIdx relIdx acqIdx,
      delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < geIdx ∧ geIdx < relIdx ∧
      relIdx < acqIdx ∧ acqIdx < readIdx ∧
      f.history[delIdx]? = some (.delivered (Nodes.sender src) (Nodes.packet src off (rows * cols)) start) ∧
      f.history[waitIdx]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, waitFor N src.val, .noValue⟩) ∧
      f.history[arrIdx]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, arrive, .noValue⟩) ∧
      f.history[geIdx]? = some (.issued (proxy tma rows cols r.val)
        ⟨proxy tma rows cols r.val, waitAll N L, .noValue⟩) ∧
      f.history[relIdx]? = some (.issued (proxy tma rows cols r.val) (release tma rows cols r)) ∧
      f.history[acqIdx]? = some (.issued (Readers.actor r pid) (acquire tma rows cols r pid)) ∧
      (∀ k : Fin (N*L), ∃ arrK, RoundEdge (launch N L tma rows cols w) f.history p arrK geIdx ∧
        f.history[arrK]? = some (.issued (proxy tma rows cols k.val)
          ⟨proxy tma rows cols k.val, arrive, .noValue⟩)) ∧
      HB (launch N L tma rows cols w) f.history p delIdx readIdx := by
  obtain ⟨q,pid',_,same,_,_,aq,ltA,acq⟩ :=
    segment_after_acquire run hread (fun h => hne.elim (· h.1) (· h.2))
  obtain ⟨hr,hpid⟩ := actor_inj same
  subst r; subst pid
  obtain ⟨rel,ltR,releaseHit⟩ := marker_precedes run q (fresh q) pid' aq acq
  obtain ⟨ge,ltG,geHit⟩ := issue_after_prefix run (a := proxy tma rows cols q.val) (e := (book tma rows cols q).release) releaseHit
    ((ranks N L).map (waitFor N) ++ [arrive, waitAll N L]) [(book tma rows cols q).release]
    (by rw [script_proxy, List.append_assoc]; rfl)
    (by simp [waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release])
    (prior := waitAll N L) (by simp)
  obtain ⟨ar,ltAr,arrHit,round⟩ := rendezvous_round run q hp geHit q
  obtain ⟨wait,ltW,waitHit⟩ := issue_after_prefix run arrHit
    ((ranks N L).map (waitFor N)) [arrive, waitAll N L, (book tma rows cols q).release]
    (script_proxy tma rows cols q) (by simp [waitFor, arrive])
    (prior := waitFor N src.val) (List.mem_map.mpr ⟨_,List.mem_range.mpr src.isLt,rfl⟩)
  obtain ⟨d,ticket,delivered,edge⟩ := delivery_hb_wait run q src off hp waitHit
  have ltD : d < wait := edge.lt
  refine ⟨d,ticket,wait,ar,ge,rel,aq,ltD,ltW,ltAr,ltG,ltR,ltA,
    delivered,waitHit,arrHit,geHit,releaseHit,acq,?_,?_⟩
  · intro k
    obtain ⟨i,_,hi,hr⟩ := rendezvous_round run q hp geHit k
    exact ⟨i,hr,hi⟩
  · have arrival := edge.tail ⟨_,_,waitHit,arrHit,ltW,Or.inl ⟨_,rfl,rfl⟩⟩
    have team := arrival.tail ⟨_,_,arrHit,geHit,ltAr,Or.inr (Or.inl round)⟩
    have releasedEdge := team.tail ⟨_,_,geHit,releaseHit,ltG,Or.inl ⟨_,rfl,rfl⟩⟩
    exact (releasedEdge.trans (marker_hb run q pid' ltR releaseHit acq)).tail
      ⟨_,_,acq,hread,ltA,Or.inl ⟨_,rfl,rfl⟩⟩

end

#axiomsClean rendezvous_writer
/--
info: Trust assumptions used by rendezvous_writer:
  none
-/
#guard_msgs in
#print_trust_assumptions rendezvous_writer

#axiomsClean rendezvous_round
/--
info: Trust assumptions used by rendezvous_round:
  none
-/
#guard_msgs in
#print_trust_assumptions rendezvous_round

#axiomsClean issue_after_prefix
/--
info: Trust assumptions used by issue_after_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_after_prefix

#axiomsClean whole_grid_delivery_hb_reader
/--
info: Trust assumptions used by whole_grid_delivery_hb_reader:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_delivery_hb_reader

end VeriTile.Bench.T06.Nodes.Grid

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.Grid.whole_grid_delivery_hb_reader ⊆
  [VeriTile.Bench.T06.Nodes.Grid.acquire, VeriTile.Bench.T06.Nodes.Grid.launch,
   VeriTile.Bench.T06.Nodes.Grid.marker, VeriTile.Bench.T06.Nodes.Grid.readerOcc,
   VeriTile.Bench.T06.Nodes.Grid.release, VeriTile.Bench.T06.Nodes.Grid.waitAll,
   VeriTile.Bench.T06.Nodes.Grid.waitFor, VeriTile.Bench.T06.Nodes.Readers.actor,
   VeriTile.Bench.T06.Nodes.Readers.reads, VeriTile.Bench.T06.Nodes.Readers.writes,
   VeriTile.Bench.T06.Nodes.packet, VeriTile.Bench.T06.Nodes.sender, VeriTile.Bench.T06.WholeGrid.proxy,
   VeriTile.Bench.T06.WorldBarrier.arrive, VeriTile.Dist.AccessValue.noValue, VeriTile.Dist.Addr,
   VeriTile.Dist.Addr.space, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Emission.mk, VeriTile.Dist.HB, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.delivered,
   VeriTile.Dist.Occurrence.issued, VeriTile.Dist.RoundEdge, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.Space, VeriTile.Dist.Space.global, VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]
