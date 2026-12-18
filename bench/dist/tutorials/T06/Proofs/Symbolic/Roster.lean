import bench.dist.tutorials.T06.Proofs.Symbolic.Positions

/-! Each T06 proxy visits every issuer, then contributes exactly one
arrival and waits for all 2*L proxies. The delivery waits are not arrivals. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist
open VeriTile.Dist.HostBarrier hiding agentEvents
open VeriTile.Bench.T06.WorldBarrier (waitFor arrive issued round)
open VeriTile.Bench.T06.WholeGrid (proxy)
open private agentEvents next_agentEvent arrivalPred from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {L : Nat}

private theorem proxy_plan_roster (tma : Bool) (rows cols : Nat) (w : CellWrites) (r : Fin (2*L)) :
    RosterDiscipline (launch L tma rows cols w)
      (((ranks L).map waitFor ++ [arrive, waitAll L]).map (proxy tma rows cols r.val, ·)) := by
  let a := proxy tma rows cols r.val
  let waits := ((ranks L).map waitFor).map (a, ·)
  have hmem : a ∈ (ranks L).map (proxy tma rows cols) :=
    List.mem_map.mpr ⟨r.val, List.mem_range.mpr r.isLt, rfl⟩
  have hrost : (launch L tma rows cols w).roster (.rendezvous 1) =
      some ((ranks L).map (proxy tma rows cols)) := by simp [launch]
  have hnodup : ((ranks L).map (proxy tma rows cols)).Nodup :=
    List.nodup_range.map (by intro x y h; simpa [proxy] using h)
  have hzero : Trace.arrivals waits a (.rendezvous 1) = 0 := by
    simp [Trace.arrivals, waits, waitFor, Event.bump?]
  rw [List.map_append]
  change RosterDiscipline _ (waits ++ [(a, arrive), (a, waitAll L)])
  refine RosterDiscipline.of_entries fun i hi c barrier => ?_
  by_cases h : i < waits.length
  · rw [List.getElem_append_left h]
    have he : ∃ q : Rank, waits[i] = (a, waitFor q) := by
      simp only [waits, List.getElem_map]
      exact ⟨_, rfl⟩
    obtain ⟨q, hq⟩ := he
    rw [hq]
    refine ⟨fun b hb => by simp [waitFor, Event.bump?] at hb, fun cmp n m ms hw _ => ?_⟩
    simp only [waitFor, Event.wait.injEq] at hw
    obtain ⟨rfl, -⟩ := hw
    simp [Counter.IsBarrier] at barrier
  rw [List.getElem_append_right (Nat.le_of_not_lt h)]
  simp only [List.length_append, List.length_cons, List.length_nil] at hi
  rcases show i = waits.length ∨ i = waits.length + 1 by omega with rfl | rfl
  · simp only [Nat.sub_self, List.getElem_cons_zero, List.take_append_length]
    refine ⟨fun b hb hc => ?_, fun cmp n m ms hw => by simp [arrive] at hw⟩
    simp only [arrive, Event.bump?, Option.some.injEq] at hb
    subst hb; subst hc
    exact ⟨_, _, hrost, hnodup, rfl, hmem, rfl, .inl hzero⟩
  · simp only [Nat.add_sub_cancel_left, List.getElem_cons_succ, List.getElem_cons_zero,
      List.take_length_add_append, List.take_succ_cons, List.take_zero]
    refine ⟨fun b hb => by simp [waitAll, Event.bump?] at hb, fun cmp n m ms hw hr => ?_⟩
    simp only [waitAll, Event.wait.injEq] at hw
    obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hrost, Option.some.injEq] at hr
    subst hr
    have hone : Trace.arrivals (waits ++ [(a, arrive)]) a (.rendezvous 1) = 1 := by
      unfold Trace.arrivals at hzero ⊢
      rw [List.countP_append, hzero]
      simp [arrive, Event.bump?]
    exact ⟨hmem, rfl, by rw [hone]; decide, by simp [hone, ranks]⟩

/-- Unconditional M2 `RosterDiscipline` on every reachable run of `Grid.launch`. -/
theorem whole_grid_rosters {tma rows cols w init cs f}
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f) :
    RosterDiscipline (launch L tma rows cols w) f.trace := by
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases px : ∃ r : Fin (2*L), x = proxy tma rows cols r.val
  · obtain ⟨r, rfl⟩ := px
    rw [trace_filter_proxy run r]
    have hpre : agentEvents (proxy tma rows cols r.val) f.history <+:
        ((ranks L).map waitFor ++ [arrive, waitAll L]) ++ [(book tma rows cols r).release] := by
      have h := agentEvents_prefix run (proxy tma rows cols r.val)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    refine RosterDiscipline.of_prefix ?_ (hpre.map _)
    rw [List.map_append]
    exact (proxy_plan_roster tma rows cols w r).append_quiet fun y hy => by
      simp only [List.map_cons, List.map_nil, List.mem_singleton] at hy
      subst hy
      exact ⟨fun b hb => by
        simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump?, Option.some.injEq] at hb
        subst hb; simp [Counter.IsBarrier],
        fun _ _ _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.release] at h⟩
  · refine RosterDiscipline.of_quiet fun y hy => ?_
    obtain ⟨hy, hx⟩ := List.mem_filter.mp hy
    have hx : y.1 = x := of_decide_eq_true hx
    exact non_proxy_quiet run hy fun r e => px ⟨r, hx.symm.trans e⟩

/-- Unconditional `SoundLaunch` for the whole-grid K12 → §5.9 barrier → K13/K14 launch. -/
theorem whole_grid_sound (L : Nat) (tma : Bool) (rows cols : Nat) (w : CellWrites) :
    SoundLaunch (launch L tma rows cols w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a pc
    simp only [launch]
    cases a with
    | cta c =>
      rcases c with ⟨rk, pids⟩
      cases pids with
      | nil => exact Tests.FetchAddObservation.emptySound _
      | cons pid rest =>
        cases rest with
        | nil =>
          dsimp only
          split_ifs with h1 h2
          · exact Readers.footprint (L := L) tma ⟨rk, h1⟩ rows cols pid
          · exact Tests.FetchAddObservation.emptySound _
          · exact Tests.FetchAddObservation.emptySound _
        | cons _ _ => exact Tests.FetchAddObservation.emptySound _
    | rank _ => exact Tests.FetchAddObservation.emptySound _
    | group _ _ => exact Tests.FetchAddObservation.emptySound _
    | thread _ _ _ => exact Tests.FetchAddObservation.emptySound _
  pidLength := by
    intro a c hstart hca
    simp only [launch] at hstart
    cases ha : isActive L tma rows cols a
    · simp [ha] at hstart
    · rcases active_cases ha with ⟨r, rfl⟩ | ⟨r, pid, _, _, rfl⟩ | ⟨r, rfl⟩ <;>
        cases hca <;> rfl
  groups := by
    intro a pc s h t k hnext
    simp only [launch] at hnext
    cases he : (script L tma rows cols a)[pc]? with
    | none => simp [he] at hnext
    | some e =>
      simp only [he, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      exact ⟨Or.inl rfl, by simpa using Tests.FetchAddObservation.own a⟩
  nestedPath := by
    intro s cs f run x hx y hy a px py
    rw [run_ownership run x hx a px, run_ownership run y hy a py]
    exact Or.inl (Tests.FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t ox oy a b px py
    exact (run_ownership run x hx a px).symm.trans (ox.trans (oy.symm.trans (run_ownership run y hy b py)))
  rosters := fun _ _ _ run => whole_grid_rosters run

/-- §5.9 `HostBarrier.Call.RunAdmitted` holds on every reachable history of the whole-grid
launch under the registered same-rank stream-join assumption (`same_rank_stream_join_order`). -/
theorem whole_grid_reachable_admission {tma rows cols w init cs f} (r : Fin (2*L))
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (joins : ∀ k ∈ world L tma rows cols, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call tma rows cols r.val).RunAdmitted (world L tma rows cols) issued round
      (launch L tma rows cols w) f.history := by
  have hown := run_ownership run
  have hmemWorld : ∀ k ∈ world L tma rows cols, ∃ q : Fin (2*L), k = call tma rows cols q.val := by
    intro k hk
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    exact ⟨⟨q, List.mem_range.mp hq⟩, rfl⟩
  refine ⟨team_admitted L tma rows cols r joins, ?_, rfl, ?_, ?_⟩
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : agentEvents (proxy tma rows cols q.val) f.history <+:
        (call tma rows cols q.val).plan (world L tma rows cols) issued round ++ [(book tma rows cols q).release] := by
      rw [call_plan L tma rows cols q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    constructor
    · intro i a e hit act
      have ho := hown (.issued a e) (List.mem_of_getElem? hit) a rfl
      exact ho.symm.trans act
    · intro i x hit prog bound
      change x.program? = some (proxy tma rows cols q.val) at prog
      cases x with
      | delivered => trivial
      | segment a R W =>
        cases Option.some.inj prog
        exact run_proxy_empty_segments run q R W (List.mem_of_getElem? hit)
      | issued a e =>
        cases Option.some.inj prog
        have ho := hown (.issued (proxy tma rows cols q.val) e) (List.mem_of_getElem? hit)
          (proxy tma rows cols q.val) rfl
        refine ⟨ho, ?_⟩
        have h := next_agentEvent hit
        obtain ⟨more, eqn⟩ := hpre
        have hlt := (List.getElem?_eq_some_iff.mp h).1
        change (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length + 1 <
          ((call tma rows cols q.val).plan (world L tma rows cols) issued round).length at bound
        change ((call tma rows cols q.val).plan (world L tma rows cols) issued round)[
          (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length]? = some e.event
        rw [← List.getElem?_append_left (l₂ := [(book tma rows cols q).release]) (by omega),
          ← eqn, List.getElem?_append_left hlt]
        exact h
  · simp [launch, HostBarrier.counter, WorldBarrier.round, world, call]
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : f.trace.filter (fun y => decide (y.1 = proxy tma rows cols q.val)) <+:
        (((ranks L).map waitFor ++ [arrive, waitAll L] ++ [(book tma rows cols q).release]).map
          (proxy tma rows cols q.val, ·)) := by
      rw [trace_filter_proxy run q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      exact (by simpa [List.append_assoc] using h : _ <+: _).map _
    have hcnt := List.IsPrefix.countP_le (p := arrivalPred) hpre
    have hquiet : ([(book tma rows cols q).release].map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
      simp [arrivalPred, book, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
    have hone : (((ranks L).map waitFor ++ [arrive, waitAll L] ++ [(book tma rows cols q).release]).map
        (proxy tma rows cols q.val, ·)).countP arrivalPred = 1 := by
      rw [List.map_append, List.countP_append, hquiet]
      have hnone : (((ranks L).map waitFor).map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
        simp [waitFor, arrivalPred, Event.bump?]
      rw [List.map_append, List.countP_append, hnone]
      simp [arrive, waitAll, arrivalPred, Event.bump?]
    rw [hone, List.countP_filter] at hcnt
    simpa only [barrierArrivals, Machine.trace, arrivalPred, Bool.and_comm] using hcnt

end
#axiomsClean proxy_plan_roster
/--
info: Trust assumptions used by proxy_plan_roster:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_plan_roster
#axiomsClean whole_grid_rosters
/--
info: Trust assumptions used by whole_grid_rosters:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_rosters
#axiomsClean whole_grid_sound
/--
info: Trust assumptions used by whole_grid_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_sound
#axiomsClean whole_grid_reachable_admission
/--
info: Trust assumptions used by whole_grid_reachable_admission:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions whole_grid_reachable_admission

end VeriTile.Bench.T06.Symbolic.Grid

#stmtSurfaceSubset VeriTile.Bench.T06.Symbolic.Grid.whole_grid_reachable_admission ⊆
  [VeriTile.Bench.T06.Symbolic.Grid.call, VeriTile.Bench.T06.Symbolic.Grid.launch,
   VeriTile.Bench.T06.Symbolic.Grid.world, VeriTile.Bench.T06.WorldBarrier.issued,
   VeriTile.Bench.T06.WorldBarrier.round, VeriTile.Dist.Assumption.same_rank_stream_join_order,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.HostBarrier.Call, VeriTile.Dist.HostBarrier.Call.RunAdmitted,
   VeriTile.Dist.HostBarrier.Call.joins, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.StreamJoinOrder.Use]
