import bench.dist.tutorials.T06.Proofs.Nodes.Inputs

/-! #1860. A delivered shard is no longer pending. Every local marker
remains readable and a proxy release makes it positive. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private run_append_dist run_step_one run_transferBalanced transferBalanced agentEvents
  from bench.dist.tutorials.T06.Proofs.WholeGrid
open private bumpMem from VeriTile.Dist.Exec

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

/-- Each sender has at most N−1 packets, pending and delivered together. -/
theorem packet_bound
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) :
    (pendingFor (Nodes.sender r) f.pending).length +
      (deliveries (Nodes.sender r) f.history).length ≤ N-1 := by
  obtain ⟨suffix, h⟩ := agentEvents_prefix run (Nodes.sender r)
  have len := congrArg List.length (plan_packets tma rows cols r)
  rw [← h, List.filterMap_append, List.length_append, packets, List.length_map, List.length_finRange] at len
  have eq := (balance run (Nodes.sender r)).length_eq
  rw [List.length_append] at eq
  omega

theorem retired
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) {b : Agent} {i : Nat}
    (wait : f.history[i]? = some (.issued b ⟨b, waitFor N r.val, .noValue⟩)) :
    (pendingFor (Nodes.sender r) f.pending).length = 0 := by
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
  have h := packet_bound run r
  have cut : deliveries (Nodes.sender r) f.history =
      deliveries (Nodes.sender r) (f.history.take i) ++ deliveries (Nodes.sender r) (f.history.drop i) := by
    unfold deliveries
    rw [← List.filterMap_append, List.take_append_drop]
  rw [cut, List.length_append] at h
  omega

theorem no_inflight
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    {p : Addr}
    (safe : ∀ r : Fin (N*L), 0 < (pendingFor (Nodes.sender r) f.pending).length →
      ∀ (off : Fin (N-1)) (j : Fin (rows * cols)), p ≠ Nodes.dest r off (rows * cols) j) :
    ¬ InFlight f.trace p := by
  rintro ⟨tr, hlive, hdst⟩
  have hbal := run_transferBalanced run tr (by simp [transferBalanced, Launch.initial, Machine.trace])
  unfold transferBalanced at hbal; unfold Transfer.pending at hlive
  have hpos : 0 < f.pending.countP (fun o => o.transfer = tr) := by omega
  obtain ⟨o, ho, ht⟩ := List.countP_pos_iff.mp hpos
  have htr : o.transfer = tr := of_decide_eq_true ht
  obtain ⟨r, off, eq⟩ := (inputs_of_run run).pending o ho
  have howner : o.owner = Nodes.sender r := by rw [eq]; rfl
  have mem : o.transfer ∈ pendingFor (Nodes.sender r) f.pending :=
    List.mem_filterMap.mpr ⟨o, ho, by simp [howner]⟩
  have hp : tr = Nodes.packet r off (rows * cols) := by rw [← htr, eq]; rfl
  rw [hp, packet_dst] at hdst
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hdst
  exact safe r (List.length_pos_of_mem mem) off ⟨j, List.mem_range.mp hj⟩ rfl

theorem marker_value
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (fresh : (init.cell (marker r)).readAs .nat = some 0) :
    ∃ n, (f.mem.cell (marker r)).readAs .nat = some n ∧
      (released tma rows cols r ∈ f.history → 1 ≤ n) := by
  let rel := released tma rows cols r
  let P (s : Config Nat) := ∃ n, (s.mem.cell (marker r)).readAs .nat = some n ∧
    (rel ∈ s.history → 1 ≤ n)
  have advance {s u : Config Nat} {ch ds}
      (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) ds s)
      (h : P s) (mv : step (launch N L tma rows cols w) s ch u) : P u := by
    obtain ⟨o, append, frame, _⟩ := marker_step pre mv r
    by_cases hit : o = rel
    · subst o
      cases mv with
      | segment | deliver =>
        have bad := List.append_cancel_left append
        simp [rel, released] at bad
      | @fire a e es k final vs atPC _ group =>
        have pos := run_agentPos pre a
        rw [atPC] at pos
        obtain ⟨_,ev,_,rfl,rfl,_,_⟩ := pos
        cases group with
        | cons _ _ _ fire rest =>
          cases rest
          have eq := List.singleton_inj.mp (List.append_cancel_left append)
          simp only [rel, released, release, Occurrence.issued.injEq, Emission.mk.injEq] at eq
          obtain ⟨rfl,_,rfl,_⟩ := eq
          cases fire with
          | bump _ _ old _ =>
            refine ⟨old + 1, ?_, fun _ => Nat.succ_pos old⟩
            change ((w.put s.mem (marker r) (.of .nat (old+1))).cell _).readAs .nat = _
            rw [w.read_same]; rfl
    · obtain ⟨n, read, pos⟩ := h
      refine ⟨n, by rw [frame hit]; exact read, ?_⟩
      rw [append, List.mem_append, List.mem_singleton]
      exact fun mem => pos (mem.resolve_right (Ne.symm hit))
  have go {s z : Config Nat} {ys ds}
      (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) ds s)
      (path : Run (launch N L tma rows cols w) s ys z) (h : P s) : P z := by
    induction path generalizing ds with
    | nil => exact h
    | cons one _ ih => exact ih (run_append_dist pre (run_step_one one)) (advance pre h one)
  exact go (.nil _) run ⟨0, fresh, by simp [Launch.initial]⟩

end

#axiomsClean packet_bound
/--
info: Trust assumptions used by packet_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_bound

#axiomsClean retired
/--
info: Trust assumptions used by retired:
  none
-/
#guard_msgs in
#print_trust_assumptions retired

#axiomsClean no_inflight
/--
info: Trust assumptions used by no_inflight:
  none
-/
#guard_msgs in
#print_trust_assumptions no_inflight

#axiomsClean marker_value
/--
info: Trust assumptions used by marker_value:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_value

end VeriTile.Bench.T06.Nodes.Grid
