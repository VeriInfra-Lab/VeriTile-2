import bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound
import tests.lean.dist.D5MultiRank
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for the Parametric D5 `MultiRank` Step Bound (`#1939`)

Exercises only public exports (zero `open private`) of
`bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound` and `tests.lean.dist.D5MultiRank`.
Sits beside `tests/lean/dist/FiniteTrust.lean` and `tests/lean/dist/D5MultiRank.lean`.

1. **Concrete `R = 4` fixture (`geo4`: `R = 4, C = 2, T = 2, K = 2, P = 2`, bound = `312`):**
   - `r4_step_bound`: every finite run of `repMultiRankLaunch geo4 sampleInputs4 reach directWrites`
     from `sampleInit4` has `sched.length ≤ 312`.
   - `r4_ownRank_witness` and `r4_global_witness`: non-vacuous completed race-free runs attaining
     exact length `312` under `.ownRank` and `.global` reach.
   - `r4_bound_not_311`: refutation proving `311` is not a valid upper bound at `geo4`.
   - `r4_complete_of_no_step`: every terminal prefix at `geo4` is `Complete`.

2. **Concrete `R = 8` fixture (`geo8`: `R = 8, C = 1, T = 1, K = 2, P = 2`, bound = `384`):**
   - `r8_step_bound`: every finite run of `repMultiRankLaunch geo8 sampleInputs8 reach directWrites`
     from `sampleInit8` has `sched.length ≤ 384`.
   - `r8_ownRank_witness` and `r8_global_witness`: non-vacuous completed race-free runs attaining
     exact length `384` under `.ownRank` and `.global` reach.
   - `r8_bound_not_383`: refutation proving `383` is not a valid upper bound at `geo8`.
   - `r8_complete_of_no_step`: every terminal prefix at `geo8` is `Complete`.

3. **Pinned trust-assumption and axiom audits:**
   `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` on the candidate
   `multiRank_step_bound` and on every client theorem. -/

namespace VeriTile.Tests.D5MultiRankStepBound

open VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.MultiRank
open VeriTile.Tests.Dist.D5MultiRank
  (directWrites geo4 sampleInputs4 sampleInit4 sampleInit4_cleared
   geo8 sampleInputs8 sampleInit8 sampleInit8_cleared)

/-! ### 1. Concrete `R = 4` (`geo4`) instance: exact bound `312` -/

theorem r4_step_bound (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo4)}
    (hrun : Run (repMultiRankLaunch geo4 sampleInputs4 reach directWrites)
      ((repMultiRankLaunch geo4 sampleInputs4 reach directWrites).initial sampleInit4)
      sched final) :
    sched.length ≤ 312 :=
  multiRank_step_bound geo4 sampleInputs4 reach directWrites sampleInit4_cleared hrun

theorem r4_ownRank_witness :
    ∃ sched final,
      Run (repMultiRankLaunch geo4 sampleInputs4 .ownRank directWrites)
        ((repMultiRankLaunch geo4 sampleInputs4 .ownRank directWrites).initial sampleInit4)
        sched final ∧
      Complete final ∧
      sched.length = 312 ∧
      sched.length ≤ 312 := by
  obtain ⟨sched, final, hrun, hcomp, hlen⟩ :=
    multiRank_step_bound_sharp geo4 sampleInputs4 .ownRank directWrites sampleInit4_cleared
  have hle := r4_step_bound .ownRank hrun
  exact ⟨sched, final, hrun, hcomp, hlen, hle⟩

theorem r4_global_witness :
    ∃ sched final,
      Run (repMultiRankLaunch geo4 sampleInputs4 .global directWrites)
        ((repMultiRankLaunch geo4 sampleInputs4 .global directWrites).initial sampleInit4)
        sched final ∧
      Complete final ∧
      sched.length = 312 ∧
      sched.length ≤ 312 := by
  obtain ⟨sched, final, hrun, hcomp, hlen⟩ :=
    multiRank_step_bound_sharp geo4 sampleInputs4 .global directWrites sampleInit4_cleared
  have hle := r4_step_bound .global hrun
  exact ⟨sched, final, hrun, hcomp, hlen, hle⟩

theorem r4_bound_not_311 (reach : ShmemReach) :
    ¬ ∀ (sched : Schedule) (final : Config (PC geo4)),
      Run (repMultiRankLaunch geo4 sampleInputs4 reach directWrites)
        ((repMultiRankLaunch geo4 sampleInputs4 reach directWrites).initial sampleInit4)
        sched final →
      sched.length ≤ 311 := by
  intro hbad
  obtain ⟨sched, final, hrun, _, hlen⟩ :=
    multiRank_step_bound_sharp geo4 sampleInputs4 reach directWrites sampleInit4_cleared
  have hle := hbad sched final hrun
  simp at hlen
  omega

theorem r4_complete_of_no_step (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo4)}
    (hrun : Run (repMultiRankLaunch geo4 sampleInputs4 reach directWrites)
      ((repMultiRankLaunch geo4 sampleInputs4 reach directWrites).initial sampleInit4)
      sched final)
    (hterm : ∀ c next, ¬ step (repMultiRankLaunch geo4 sampleInputs4 reach directWrites) final c next) :
    Complete final :=
  multiRank_complete_of_no_step geo4 sampleInputs4 reach directWrites sampleInit4_cleared hrun hterm

/-! ### 2. Concrete `R = 8` (`geo8`) instance: exact bound `384` -/

theorem r8_step_bound (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo8)}
    (hrun : Run (repMultiRankLaunch geo8 sampleInputs8 reach directWrites)
      ((repMultiRankLaunch geo8 sampleInputs8 reach directWrites).initial sampleInit8)
      sched final) :
    sched.length ≤ 384 :=
  multiRank_step_bound geo8 sampleInputs8 reach directWrites sampleInit8_cleared hrun

theorem r8_ownRank_witness :
    ∃ sched final,
      Run (repMultiRankLaunch geo8 sampleInputs8 .ownRank directWrites)
        ((repMultiRankLaunch geo8 sampleInputs8 .ownRank directWrites).initial sampleInit8)
        sched final ∧
      Complete final ∧
      sched.length = 384 ∧
      sched.length ≤ 384 := by
  obtain ⟨sched, final, hrun, hcomp, hlen⟩ :=
    multiRank_step_bound_sharp geo8 sampleInputs8 .ownRank directWrites sampleInit8_cleared
  have hle := r8_step_bound .ownRank hrun
  exact ⟨sched, final, hrun, hcomp, hlen, hle⟩

theorem r8_global_witness :
    ∃ sched final,
      Run (repMultiRankLaunch geo8 sampleInputs8 .global directWrites)
        ((repMultiRankLaunch geo8 sampleInputs8 .global directWrites).initial sampleInit8)
        sched final ∧
      Complete final ∧
      sched.length = 384 ∧
      sched.length ≤ 384 := by
  obtain ⟨sched, final, hrun, hcomp, hlen⟩ :=
    multiRank_step_bound_sharp geo8 sampleInputs8 .global directWrites sampleInit8_cleared
  have hle := r8_step_bound .global hrun
  exact ⟨sched, final, hrun, hcomp, hlen, hle⟩

theorem r8_bound_not_383 (reach : ShmemReach) :
    ¬ ∀ (sched : Schedule) (final : Config (PC geo8)),
      Run (repMultiRankLaunch geo8 sampleInputs8 reach directWrites)
        ((repMultiRankLaunch geo8 sampleInputs8 reach directWrites).initial sampleInit8)
        sched final →
      sched.length ≤ 383 := by
  intro hbad
  obtain ⟨sched, final, hrun, _, hlen⟩ :=
    multiRank_step_bound_sharp geo8 sampleInputs8 reach directWrites sampleInit8_cleared
  have hle := hbad sched final hrun
  simp at hlen
  omega

theorem r8_complete_of_no_step (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo8)}
    (hrun : Run (repMultiRankLaunch geo8 sampleInputs8 reach directWrites)
      ((repMultiRankLaunch geo8 sampleInputs8 reach directWrites).initial sampleInit8)
      sched final)
    (hterm : ∀ c next, ¬ step (repMultiRankLaunch geo8 sampleInputs8 reach directWrites) final c next) :
    Complete final :=
  multiRank_complete_of_no_step geo8 sampleInputs8 reach directWrites sampleInit8_cleared hrun hterm

/-! ### 3. Axiom hygiene & pinned trust-assumption review surface -/

#axiomsClean VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound
#axiomsClean r4_step_bound
#axiomsClean r4_ownRank_witness
#axiomsClean r4_global_witness
#axiomsClean r4_bound_not_311
#axiomsClean r4_complete_of_no_step
#axiomsClean r8_step_bound
#axiomsClean r8_ownRank_witness
#axiomsClean r8_global_witness
#axiomsClean r8_bound_not_383
#axiomsClean r8_complete_of_no_step

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_complete_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_complete_steps

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound_sharp

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_complete_of_no_step:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_complete_of_no_step

/--
info: Trust assumptions used by r4_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions r4_step_bound

/--
info: Trust assumptions used by r4_ownRank_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions r4_ownRank_witness

/--
info: Trust assumptions used by r4_global_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions r4_global_witness

/--
info: Trust assumptions used by r4_bound_not_311:
  none
-/
#guard_msgs in
#print_trust_assumptions r4_bound_not_311

/--
info: Trust assumptions used by r4_complete_of_no_step:
  none
-/
#guard_msgs in
#print_trust_assumptions r4_complete_of_no_step

/--
info: Trust assumptions used by r8_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions r8_step_bound

/--
info: Trust assumptions used by r8_ownRank_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions r8_ownRank_witness

/--
info: Trust assumptions used by r8_global_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions r8_global_witness

/--
info: Trust assumptions used by r8_bound_not_383:
  none
-/
#guard_msgs in
#print_trust_assumptions r8_bound_not_383

/--
info: Trust assumptions used by r8_complete_of_no_step:
  none
-/
#guard_msgs in
#print_trust_assumptions r8_complete_of_no_step

end VeriTile.Tests.D5MultiRankStepBound
