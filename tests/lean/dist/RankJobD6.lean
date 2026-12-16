import VeriTile.Dist.RankJob
import bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite

/-! #1787. One D6 consumer launch per rank. The signed consumer is a
single-rank slice of a job. Its erased body has no front-end arguments.
We also check the front-end configuration and its three cuts separately. -/

namespace VeriTile.Tests.RankJobD6

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer

noncomputable section

/-- One nonempty slice per rank. Here each launch has its own start map,
unlike RankJob's single combined start map. -/
def Slices (n : Nat) (l : Fin n → Launch P) (s : DistState) : Prop :=
  0 < n ∧ s.numRanks = n ∧ ∀ r,
    (∀ a, ((l r).start a).isSome → a.rankOf = r.val) ∧
      ∃ a, ((l r).start a).isSome

/-- The rank check is performed against the job width even at rank zero. -/
def jobArgs (g : Shape) (r : Fin g.w) (p : Nat) (symm : RegionName → Bool) : LaunchArgs :=
  { consumerArgs r.val p symm with numRanks := g.w }

variable (g : Shape) (a b c bar sorted experts tiled segS segE ntiles : RegionName)
  (BM BN G N sam sak sbe sbk sbn scm scn grid : Nat)
  (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)

/-- The original front-end start map and body, with the job width supplied
to the actual local agent program at every active CTA. -/
def jobLaunch (r : Fin g.w) : Launch Cursor :=
  { rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn r.val grid symm reach w with
    program := fun ag => match ag with
    | .cta ⟨rank, [p]⟩ =>
      if rank = r.val ∧ p < grid then agentProgramLocal (jobArgs g r p symm)
      else idleCursorProgram ag
    | _ => idleCursorProgram ag }

/-- Both views of the same rank roster. This does not combine the
per-rank memory judgments into a single concurrent execution. -/
def d6Job (n : Nat) (s : DistState) : Prop :=
  n = g.w ∧
  Slices g.w (fun r => consumerLaunch a b c sorted experts tiled ntiles BM BN g.bk G g.topk
    g.M N g.K sam sak sbe sbk sbn scm scn r.val grid symm reach w) s ∧
  Slices g.w (jobLaunch g a b c bar sorted experts tiled segS segE ntiles BM BN G N sam sak
    sbe sbk sbn scm scn grid symm reach w) s ∧
  ∀ (r : Fin g.w) (p : Nat), p < grid →
    (jobArgs g r p symm).numRanks = n ∧
    (jobLaunch g a b c bar sorted experts tiled segS segE ntiles BM BN G N sam sak
      sbe sbk sbn scm scn grid symm reach w r).program (gridAgent r.val p) =
      agentProgramLocal (jobArgs g r p symm)

theorem d6_job (s : DistState) (pos : 0 < g.w) (nonempty : 0 < grid) (size : s.numRanks = g.w) :
    d6Job g a b c bar sorted experts tiled segS segE ntiles BM BN G N sam sak sbe sbk sbn scm scn
      grid symm reach w g.w s := by
  refine ⟨rfl, ⟨pos, size, ?_⟩, ⟨pos, size, ?_⟩, ?_⟩
  · intro r
    refine ⟨?_, gridAgent r.val 0, ?_⟩
    · intro actor active
      cases actor <;> simp [consumerLaunch, pureGridLaunch, Agent.rankOf] at active ⊢
      exact active.1
    · simp [consumerLaunch, pureGridLaunch, gridAgent, gridCta, nonempty]
  · intro r
    refine ⟨?_, gridAgent r.val 0, ?_⟩
    · intro actor active
      match actor with
      | .cta ⟨rank, [p]⟩ =>
        simp [jobLaunch, rawFrontendLaunch] at active
        exact active.1
      | .cta ⟨_, []⟩ | .cta ⟨_, _ :: _ :: _⟩ | .group .. | .thread .. | .rank .. =>
        contradiction
    · simp [jobLaunch, rawFrontendLaunch, gridAgent, gridCta, nonempty]
  · intro r p hp
    exact ⟨rfl, by simp [jobLaunch, gridAgent, gridCta, hp]⟩

/-- At each reachable stage of this particular fixed consumer, preparing
the next cut with the full job width gives exactly the old result. -/
theorem d6_prepare (r : Fin g.w) (p : Nat) (pc : BarrierPC) (s : BlockState) :
    let cursor := barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
      g.topk g.M N g.K sam sak sbe sbk sbn scm scn r.val p pc
    cursor.prepare (jobArgs g r p symm) s = cursor.prepare (consumerArgs r.val p symm) s := by
  intro cursor
  unfold cursor
  cases pc <;>
    simp only [barrierCursor, fixedBody, Body.start, Cursor.prepare, jobArgs, consumerArgs,
      gridAgent, gridCta, Agent.cta?, Agent.rankOf, Nat.lt_succ_self, r.isLt, decide_true] <;> rfl

/-- The two-rank data fixture previously used a single-rank state. Keep
its cells, supply the correct job count, and test the non-last rank. -/
theorem d6_two :
    let s := { DistState.single valState with numRanks := fixture.w }
    d6Job fixture ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
      1 1 1 1 1 1 1 1 1 1 1 2 symm reach w 2 s ∧
    (consumerArgs 0 0 symm).numRanks = 1 ∧ (jobArgs fixture ⟨0, by decide⟩ 0 symm).numRanks = 2 := by
  exact ⟨d6_job fixture _ _ _ _ _ _ _ _ _ _ 1 1 1 1 1 1 1 1 1 1 1 2 symm reach w _
    (by decide) (by decide) rfl, rfl, rfl⟩

#axiomsClean d6_job
/--
info: Trust assumptions used by d6_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d6_job
#axiomsClean d6_prepare
/--
info: Trust assumptions used by d6_prepare:
  none
-/
#guard_msgs in
#print_trust_assumptions d6_prepare
#axiomsClean d6_two
/--
info: Trust assumptions used by d6_two:
  none
-/
#guard_msgs in
#print_trust_assumptions d6_two

end
end VeriTile.Tests.RankJobD6
