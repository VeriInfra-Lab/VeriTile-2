import bench.dist.tutorials.T06.Proofs.WorldRun
import VeriTile.Meta.StatementAudit

/-! #1181, re-review of #1190. Precondition (d) on T06's real plan: each of
the four barrier proxies issues its four delivery waits, then its arrive;
the rendezvous waits follow. The clause that orders the waits is exercised,
so (d) is not vacuous on T06's plan; `t06_run_admitted` adds the reach, roster and
arrival conjuncts on `WorldRun`'s launch. The history is hand-built, not a `Run`. -/

namespace VeriTile.Tests.HostBarrierPrefixT06
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Bench.T06.WorldBarrier

private def iss (a : Agent) (e : Event) : Occurrence := .issued a ⟨a, e, .noValue⟩

def hT : List Occurrence :=
  ranks.flatMap (fun r => (ranks.map waitFor ++ [arrive]).map (iss (proxy r))) ++
    ranks.map (fun r => iss (proxy r) waitAll)

theorem t06_runs_plan_first : Call.TeamRunsPlanFirst (world Bool.true) issued round hT := by
  have px (r : Rank) : (call Bool.true r).proxy = proxy r := by unfold call; rfl
  intro k hk
  simp only [world, ranks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 24 := by have := (List.getElem?_eq_some_iff.mp hx).1; simpa [hT, ranks] using this
    interval_cases i <;> simp [hT, ranks, iss] at hx <;> obtain ⟨rfl, rfl⟩ := hx <;>
      rcases hk with rfl|rfl|rfl|rfl <;> simp_all +decide [proxy]
  · have bound : i < 24 := by have := (List.getElem?_eq_some_iff.mp hx).1; simpa [hT, ranks] using this
    have pl (r : Rank) (hr : r < 4) :
        (call Bool.true r).plan (world Bool.true) issued round = ranks.map waitFor ++ [arrive, waitAll] :=
      (plans ⟨r, hr⟩).1
    rcases hk with rfl|rfl|rfl|rfl <;>
      [rw [pl 0 (by decide)]; rw [pl 1 (by decide)]; rw [pl 2 (by decide)]; rw [pl 3 (by decide)]] <;>
      interval_cases i <;> simp [hT, ranks] at hx <;> subst hx <;>
      simp [Occurrence.program?, iss, px, proxy] at own <;>
      simp +decide [iss, proxy]

#axiomsClean t06_runs_plan_first

/-- `RunAdmitted` on T06's real plan and `WorldRun`'s launch, given B3(b) for the joins. -/
theorem t06_run_admitted (w : CellWrites)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true 0).RunAdmitted (world Bool.true) issued round (launch Bool.true w) hT := by
  have px (r : Rank) : (call Bool.true r).proxy = proxy r := by unfold call; rfl
  refine ⟨admitted 0 joins, t06_runs_plan_first, rfl, ?_, ?_⟩
  · simp [launch, counter, VeriTile.Bench.T06.WorldBarrier.round, world, ranks, px]
  · intro k hk
    simp only [world, ranks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl|rfl|rfl|rfl <;> simp only [px] <;> decide

#axiomsClean t06_run_admitted

end VeriTile.Tests.HostBarrierPrefixT06
