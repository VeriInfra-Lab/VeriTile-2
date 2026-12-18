import VeriTile.Dist.RankJob
import tests.lean.dist.D3LoweredSim

/-! #1787. Rank-job predicate for the signed D3 launches (`all_to_all_vdev_2d_offset_inter_node`,
rows 315–322): `sourceExactSingleLaunch` (`has_input_off = false`, R1–R4 `_onModel`) and
`sourceExactCallerLaunch 1` (`has_input_off = true`, R1–R4 `_onCaller`). Both launches share the
start map of `sourceExactLaunch`: the metadata CTA and the push CTA of each of the four ranks
(2 nodes × 2 local ranks). The predicate constrains only that start map and `DistState.numRanks`.
It adds no premise to a signed statement, and no signed statement uses it. The signed rows
themselves put no condition on `init.numRanks`. -/

namespace VeriTile.Tests.RankJobD3

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Tests.Dist.D3WholeLaunch (sampleParams sampleHostLaunch dirtySampleInit dirtySampleInit_valid)
open VeriTile.Tests.Dist.D3LoweredSim (sampleCallerHostLaunch callerSampleInit callerSampleInit_valid
  callerSampleInit_prefix)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- Both signed D3 launches form one `n`-rank job on `s`. -/
def d3Job (n : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (sourceExactSingleLaunch reach p w) s ∧ RankJob n (sourceExactCallerLaunch 1 reach p w) s

/-- An agent starts exactly when it decodes to a role (`metaCta r` or `pushCta r`). -/
theorem start_isSome_iff (K : Nat) (flags : SourceExactFlags) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (a : Agent) :
    ((sourceExactLaunch K flags reach p w).start a).isSome = (agentRole a).isSome := by
  cases h : (agentRole a).isSome <;> simp [sourceExactLaunch, h]

theorem rankOf_lt_of_role {a : Agent} (h : (agentRole a).isSome = Bool.true) : a.rankOf < 4 := by
  obtain ⟨⟨b, r⟩, hr⟩ := Option.isSome_iff_exists.mp h
  rw [agentRole_eq_some_iff.mp hr]
  cases b <;> simp [metaCta, pushCta, Agent.rankOf]

/-- Any launch with the start map of a source-exact model is a four-rank job when
`s.numRanks = 4`. Both signed launches have that start map by `rfl`. -/
theorem rankJob_of_start {l : Launch Nat} (K : Nat) (flags : SourceExactFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) (hst : l.start = (sourceExactLaunch K flags reach p w).start)
    {s : DistState} (size : s.numRanks = 4) : RankJob 4 l s := by
  refine ⟨by decide, size, fun a ha => rankOf_lt_of_role ?_, fun r => ⟨metaCta r, rfl, ?_⟩⟩
  · rw [hst, start_isSome_iff] at ha; exact ha
  · rw [hst, start_isSome_iff]; simp

/-- Symbolic constructor at any parameters, reach and cell port. -/
theorem d3Job_of_size (reach : ShmemReach) (p : Params) (w : CellWrites) {s : DistState}
    (size : s.numRanks = 4) : d3Job 4 reach p w s :=
  ⟨rankJob_of_start (l := sourceExactSingleLaunch reach p w) 1 .repaired reach p w rfl size,
    rankJob_of_start (l := sourceExactCallerLaunch 1 reach p w) 1 .repaired reach p w rfl size⟩

/-- Every rank starts both of its CTAs in both signed launches. -/
theorem d3_active_roles (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) :
    (sourceExactSingleLaunch reach p w).start (metaCta r) = some 0 ∧
    (sourceExactSingleLaunch reach p w).start (pushCta r) = some 0 ∧
    (sourceExactCallerLaunch 1 reach p w).start (metaCta r) = some 0 ∧
    (sourceExactCallerLaunch 1 reach p w).start (pushCta r) = some 0 := by
  simp [sourceExactCallerLaunch, sourceExactLaunch]

/-- Changing `numRanks` alone cannot make the D3 launches a job of another width:
rank 3 always starts and rank 4 never does. -/
theorem d3Job_four_only {n : Nat} {reach : ShmemReach} {p : Params} {w : CellWrites} {s : DistState}
    (job : d3Job n reach p w s) : n = 4 := by
  have fixed : RankJob 4 (sourceExactSingleLaunch reach p w) { s with numRanks := 4 } :=
    rankJob_of_start 1 .repaired reach p w rfl rfl
  obtain ⟨a, ha, alive⟩ := fixed.represented ⟨3, by decide⟩
  have lo := job.1.bounded a alive
  change a.rankOf = 3 at ha
  rw [ha] at lo
  change 3 < n at lo
  by_contra ne
  obtain ⟨b, hb, active⟩ := job.1.represented ⟨4, by omega⟩
  have hi := fixed.bounded b active
  change b.rankOf = 4 at hb
  rw [hb] at hi
  change 4 < 4 at hi
  exact Nat.lt_irrefl 4 hi

/-- Non-vacuous witness: every premise of rows 315–322 except A23 (an opaque registered
proposition) holds at `sampleParams` with the minimum buffer sizes, and the job holds on both
routes' initial states (`dirtySampleInit`, `callerSampleInit`, both with `numRanks = 4`). -/
theorem d3Job_witness (reach : ShmemReach) :
    D3HostLaunch2x2 sampleParams 40 8 (7 * (sampleParams.maxNumToken * sampleParams.H)) ∧
    ValidInit sampleParams dirtySampleInit ∧
    d3Job 4 reach sampleParams putCellWrites dirtySampleInit ∧
    D3HostLaunch2x2Caller sampleParams 40 8 (7 * (sampleParams.maxNumToken * sampleParams.H)) ∧
    ValidInit sampleParams callerSampleInit ∧
    CallerInOffsetsExclusivePrefix sampleParams callerSampleInit ∧
    d3Job 4 reach sampleParams putCellWrites callerSampleInit :=
  ⟨sampleHostLaunch, dirtySampleInit_valid, d3Job_of_size reach _ _ rfl,
    sampleCallerHostLaunch, callerSampleInit_valid, callerSampleInit_prefix, d3Job_of_size reach _ _ rfl⟩

/-- Negative checks: wrong rank counts (2 and 5, with matching `numRanks`), a state count of 2
for a four-rank job, and either launch with rank 3's slice removed. -/
theorem d3Job_negatives (reach : ShmemReach) :
    ¬ d3Job 2 reach sampleParams putCellWrites { dirtySampleInit with numRanks := 2 } ∧
    ¬ d3Job 5 reach sampleParams putCellWrites { dirtySampleInit with numRanks := 5 } ∧
    ¬ d3Job 4 reach sampleParams putCellWrites { dirtySampleInit with numRanks := 2 } ∧
    ¬ RankJob 4
        { sourceExactSingleLaunch reach sampleParams putCellWrites with
          start := fun a =>
            if a.rankOf = 3 then none
            else (sourceExactSingleLaunch reach sampleParams putCellWrites).start a }
        dirtySampleInit ∧
    ¬ RankJob 4
        { sourceExactCallerLaunch 1 reach sampleParams putCellWrites with
          start := fun a =>
            if a.rankOf = 3 then none
            else (sourceExactCallerLaunch 1 reach sampleParams putCellWrites).start a }
        callerSampleInit := by
  refine ⟨fun h => absurd (d3Job_four_only h) (by decide),
    fun h => absurd (d3Job_four_only h) (by decide),
    fun h => by have hs := h.1.size; simp at hs, ?_, ?_⟩ <;>
  · intro h
    obtain ⟨a, ha, active⟩ := h.represented ⟨3, by decide⟩
    change a.rankOf = 3 at ha
    simp [ha] at active

#axiomsClean start_isSome_iff
/--
info: Trust assumptions used by start_isSome_iff:
  none
-/
#guard_msgs in
#print_trust_assumptions start_isSome_iff
#axiomsClean rankOf_lt_of_role
/--
info: Trust assumptions used by rankOf_lt_of_role:
  none
-/
#guard_msgs in
#print_trust_assumptions rankOf_lt_of_role
#axiomsClean rankJob_of_start
/--
info: Trust assumptions used by rankJob_of_start:
  none
-/
#guard_msgs in
#print_trust_assumptions rankJob_of_start
#axiomsClean d3Job_of_size
/--
info: Trust assumptions used by d3Job_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions d3Job_of_size
#axiomsClean d3_active_roles
/--
info: Trust assumptions used by d3_active_roles:
  none
-/
#guard_msgs in
#print_trust_assumptions d3_active_roles
#axiomsClean d3Job_four_only
/--
info: Trust assumptions used by d3Job_four_only:
  none
-/
#guard_msgs in
#print_trust_assumptions d3Job_four_only
#axiomsClean d3Job_witness
/--
info: Trust assumptions used by d3Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d3Job_witness
#axiomsClean d3Job_negatives
/--
info: Trust assumptions used by d3Job_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions d3Job_negatives

end VeriTile.Tests.RankJobD3
