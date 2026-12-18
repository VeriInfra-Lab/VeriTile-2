import bench.dist.tutorials.T06.Proofs.Nodes.Roster
import bench.dist.tutorials.T06.Proofs.Nodes.World

namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Dist.HostBarrier hiding agentEvents
open VeriTile.Bench.T06.WorldBarrier (arrive round)
open VeriTile.Bench.T06.WholeGrid (proxy)
open private agentEvents next_agentEvent arrivalPred from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat}

/-- §5.9 `HostBarrier.Call.RunAdmitted` holds on every reachable history of the whole-grid
launch under the registered same-rank stream-join assumption (`same_rank_stream_join_order`). -/
theorem whole_grid_reachable_admission (hn : 2 ≤ N) {tma rows cols w init cs f} (r : Fin (N*L))
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (joins : ∀ k ∈ world N L tma rows cols, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call N tma rows cols r.val).RunAdmitted (world N L tma rows cols) (issued N) round
      (launch N L tma rows cols w) f.history := by
  have hown := run_ownership run
  have hmemWorld : ∀ k ∈ world N L tma rows cols, ∃ q : Fin (N*L), k = call N tma rows cols q.val := by
    intro k hk
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    exact ⟨⟨q, List.mem_range.mp hq⟩, rfl⟩
  refine ⟨team_admitted N L hn tma rows cols r joins, ?_, rfl, ?_, ?_⟩
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : agentEvents (proxy tma rows cols q.val) f.history <+:
        (call N tma rows cols q.val).plan (world N L tma rows cols) (issued N) round ++ [(book tma rows cols q).release] := by
      rw [call_plan N L hn tma rows cols q]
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
          ((call N tma rows cols q.val).plan (world N L tma rows cols) (issued N) round).length at bound
        change ((call N tma rows cols q.val).plan (world N L tma rows cols) (issued N) round)[
          (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length]? = some e.event
        rw [← List.getElem?_append_left (l₂ := [(book tma rows cols q).release]) (by omega),
          ← eqn, List.getElem?_append_left hlt]
        exact h
  · simp [launch, HostBarrier.counter, WorldBarrier.round, world, call]
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : f.trace.filter (fun y => decide (y.1 = proxy tma rows cols q.val)) <+:
        (((ranks N L).map (waitFor N) ++ [arrive, waitAll N L] ++ [(book tma rows cols q).release]).map
          (proxy tma rows cols q.val, ·)) := by
      rw [trace_filter_proxy run q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      exact (by simpa [List.append_assoc] using h : _ <+: _).map _
    have hcnt := List.IsPrefix.countP_le (p := arrivalPred) hpre
    have hquiet : ([(book tma rows cols q).release].map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
      simp [arrivalPred, book, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
    have hone : (((ranks N L).map (waitFor N) ++ [arrive, waitAll N L] ++ [(book tma rows cols q).release]).map
        (proxy tma rows cols q.val, ·)).countP arrivalPred = 1 := by
      rw [List.map_append, List.countP_append, hquiet]
      have hnone : (((ranks N L).map (waitFor N)).map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
        simp [waitFor, arrivalPred, Event.bump?]
      rw [List.map_append, List.countP_append, hnone]
      simp [arrive, waitAll, arrivalPred, Event.bump?]
    rw [hone, List.countP_filter] at hcnt
    simpa only [barrierArrivals, Machine.trace, arrivalPred, Bool.and_comm] using hcnt

end
#axiomsClean whole_grid_reachable_admission
/--
info: Trust assumptions used by whole_grid_reachable_admission:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions whole_grid_reachable_admission

end VeriTile.Bench.T06.Nodes.Grid

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.Grid.whole_grid_reachable_admission ⊆
  [VeriTile.Bench.T06.Nodes.Grid.call, VeriTile.Bench.T06.Nodes.Grid.issued,
   VeriTile.Bench.T06.Nodes.Grid.launch, VeriTile.Bench.T06.Nodes.Grid.world,
   VeriTile.Bench.T06.WorldBarrier.round, VeriTile.Dist.Assumption.same_rank_stream_join_order,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.HostBarrier.Call, VeriTile.Dist.HostBarrier.Call.RunAdmitted,
   VeriTile.Dist.HostBarrier.Call.joins, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.StreamJoinOrder.Use]
