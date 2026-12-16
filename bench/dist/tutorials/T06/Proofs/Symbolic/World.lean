import bench.dist.tutorials.T06.Proofs.Symbolic.Readers
import bench.dist.tutorials.T06.Contract

/-! T06:398 on two nodes with `L` ranks each. The local trace has one K12
issuer per rank. Every proxy waits on each such issuer before the rendezvous.
Admission is conditional on B3(b) for the joins used in those prefixes. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist
open VeriTile.Dist.HostBarrier
open VeriTile.Bench.T06.WorldBarrier (issuer waitFor arrive issued round)
open VeriTile.Bench.T06.WholeGrid (proxy proxyPid proxyPid_ne_zero)
open private act stream trace submit join from tests.lean.dist.HostBarrier

noncomputable section

def ranks (L : Nat) : List Rank := List.range (2 * L)

def waitAll (L : Nat) : Event :=
  .wait (.rendezvous 1) .ge (2 * L) (.shmem .acquire)

/-- Reuse the T06 joined trace with a proxy PID outside the final grid. -/
def call (tma : Bool) (rows cols : Nat) (r : Rank) : HostBarrier.Call :=
  { WorldBarrier.call Bool.true r with proxy := proxy tma rows cols r }

def world (L : Nat) (tma : Bool) (rows cols : Nat) : List HostBarrier.Call :=
  (ranks L).map (call tma rows cols)

set_option maxHeartbeats 700000 in
set_option maxRecDepth 4000 in
/-- Only the joined T06:366 issues a transfer, regardless of the rank. -/
theorem prefix_issues (tma : Bool) (rows cols : Nat) (r : Rank) :
    (call tma rows cols r).covered.flatMap issued = [(issuer r, 1)] := by
  change ((coveredAt (trace r) (stream r 0) 15).dedup).flatMap issued = _
  simp [coveredAt, StreamJoinOrder.submissions, trace, submit, join, stream]
  simp [issued, act, Agent.rankOf]

theorem call_plan (L : Nat) (tma : Bool) (rows cols : Nat) (r : Fin (2 * L)) :
    (call tma rows cols r.val).plan (world L tma rows cols) issued round =
      (ranks L).map waitFor ++ [arrive, waitAll L] := by
  have hwaits (q : Rank) : (call tma rows cols q).waits issued = [waitFor q] := by
    simp [HostBarrier.Call.waits, HostBarrier.Call.issuers, HostBarrier.Call.count,
      prefix_issues, waitFor]
  unfold HostBarrier.Call.plan world
  rw [List.length_map, show (ranks L).length = 2 * L from List.length_range]
  have mapWait (xs : List Rank) : xs.flatMap (fun q => [waitFor q]) = xs.map waitFor := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp only [List.flatMap_cons, List.singleton_append, List.map_cons, ih]
  simp only [List.flatMap_map, hwaits, mapWait]
  simp [Frontend.TritonDist.Shmem.Barrier.events, Frontend.TritonDist.Shmem.Barrier.counter,
    WorldBarrier.round, arrive, waitAll]

theorem team_admitted (L : Nat) (tma : Bool) (rows cols : Nat) (r : Fin (2 * L))
    (joins : ∀ k ∈ world L tma rows cols, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call tma rows cols r.val).TeamAdmitted (world L tma rows cols) issued := by
  refine ⟨List.mem_map.mpr ⟨r.val, List.mem_range.mpr r.isLt, rfl⟩, ?_, ?_⟩
  · unfold world
    rw [List.map_map]
    change ((ranks L).map id).Nodup
    rw [List.map_id]
    exact List.nodup_range
  · intro k hk
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    refine ⟨rfl, ⟨[proxyPid tma rows cols], rfl⟩, ⟨act q "T06:398", ?_⟩, joins _ hk, ?_, ?_⟩
    · exact List.mem_cons_self
    · intro x hx e he
      have he' : e ∈ (call tma rows cols q).covered.flatMap issued :=
        List.mem_flatMap.mpr ⟨x, hx, he⟩
      rw [prefix_issues, List.mem_singleton] at he'
      subst e
      rfl
    · intro x hx e he
      have he' : e ∈ (call tma rows cols q).covered.flatMap issued :=
        List.mem_flatMap.mpr ⟨x, hx, he⟩
      rw [prefix_issues, List.mem_singleton] at he'
      subst e
      change issuer q ≠ proxy tma rows cols q
      simp [issuer, proxy, Ne.symm (proxyPid_ne_zero tma rows cols)]

#axiomsClean prefix_issues
/--
info: Trust assumptions used by prefix_issues:
  none
-/
#guard_msgs in
#print_trust_assumptions prefix_issues
#axiomsClean call_plan
/--
info: Trust assumptions used by call_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions call_plan
#axiomsClean team_admitted
/--
info: Trust assumptions used by team_admitted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions team_admitted

end
end VeriTile.Bench.T06.Symbolic.Grid
