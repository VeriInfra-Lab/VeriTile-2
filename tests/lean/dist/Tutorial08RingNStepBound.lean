import bench.dist.tutorials.T08.Proofs.RingNStepBound
import bench.dist.tutorials.T08.Proofs.RingHandoffN
import tests.lean.dist.Tutorial08RingHandoffN

/-!
# Tutorial 08: Symbolic-`N` Repaired Ring Step-Bound Client (#1941)

Public sibling client (zero `open private`) instantiating
`VeriTile.Bench.T08.RingHandoffN.ringN_step_bound` (`cs.length ≤ 15 * N * N - 4 * N`)
and the companion gate-checked exactness theorem `ringN_completed_length` at:
- **`N = 3`** (primary witness): non-vacuous completed run attaining `123` choices
  (`15 * 3 * 3 - 4 * 3 = 123`), together with a formal sharpness refutation
  `¬ ∀ cs f, Run ... → cs.length ≤ 122`.
- **`N = 4`** (comparison with `#1802`'s fixed four-rank bound `256`): completed run
  attaining `224` choices (`224 ≤ 256`, exact gap `32 = 2 * 4 * 4` because at most one
  producer per `(r, s)` counter observes old value `1` and executes `.prodSet`),
  together with a formal sharpness refutation `¬ ∀ cs f, Run ... → cs.length ≤ 223`.
- **`N = 2`** (minimum ring size `2 ≤ N`, boundary `N - 2 = 0`): completed run
  attaining `52` choices, together with a formal sharpness refutation of `51`.

Every theorem below is A24-free (`#print_trust_assumptions` prints `none`, pinned by
`#guard_msgs`) and passes `#axiomsClean`.
-/

namespace VeriTile.Tests.T08RingNStepBound

open VeriTile VeriTile.Dist
open VeriTile.Bench.T08.RingHandoffN
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.T08RingHandoffN (concreteVals cleanInit cleanInit_cleared cleanInit_k21Env)

noncomputable section

/-- Non-vacuous `N = 3` completed run witness: instantiates `ringN_step_bound`
(`cs.length ≤ 15 * 3 * 3 - 4 * 3 = 123`) and attains exact length `123`. -/
theorem n3_step_bound_witness :
    ∃ cs f,
      Run (launch (N := 3) (by decide) putCellWrites (concreteVals 3))
        ((launch (N := 3) (by decide) putCellWrites (concreteVals 3)).initial (cleanInit 3)) cs f ∧
      Complete f ∧ cs.length = 123 ∧ cs.length ≤ 15 * 3 * 3 - 4 * 3 := by
  have hprog := ringN_can_complete_from_every_prefix (N := 3) (hN := by decide)
    (w := putCellWrites) (vals := concreteVals 3) (cleanInit_cleared 3) (cleanInit_k21Env 3)
  obtain ⟨cs, f, hrun, hdone⟩ := hprog [] _ (.nil _)
  have hle := ringN_step_bound (N := 3) (by decide) putCellWrites (concreteVals 3) (cleanInit 3) hrun
  have heq := ringN_completed_length (N := 3) (by decide) putCellWrites (concreteVals 3)
    (cleanInit 3) (cleanInit_cleared 3) hrun hdone
  exact ⟨cs, f, hrun, hdone, heq, hle⟩

/-- Formal sharpness refutation at `N = 3`: no uniform bound `≤ 122` holds for all runs
of `launch (N := 3)` from `cleanInit 3`. -/
theorem n3_step_bound_sharp :
    ¬ ∀ cs f,
      Run (launch (N := 3) (by decide) putCellWrites (concreteVals 3))
        ((launch (N := 3) (by decide) putCellWrites (concreteVals 3)).initial (cleanInit 3)) cs f →
      cs.length ≤ 122 := by
  intro hall
  obtain ⟨cs, f, hrun, _, heq, _⟩ := n3_step_bound_witness
  have hle := hall cs f hrun
  omega

/-- Non-vacuous `N = 4` completed run witness: instantiates `ringN_step_bound` and
`ringN_step_bound_four_le_256`, attaining `224` choices (`224 ≤ 256`, `32` below
`#1802`'s fixed four-rank bound `256`). -/
theorem n4_step_bound_witness :
    ∃ cs f,
      Run (launch (N := 4) (by decide) putCellWrites (concreteVals 4))
        ((launch (N := 4) (by decide) putCellWrites (concreteVals 4)).initial (cleanInit 4)) cs f ∧
      Complete f ∧ cs.length = 224 ∧ cs.length ≤ 256 := by
  have hprog := ringN_can_complete_from_every_prefix (N := 4) (hN := by decide)
    (w := putCellWrites) (vals := concreteVals 4) (cleanInit_cleared 4) (cleanInit_k21Env 4)
  obtain ⟨cs, f, hrun, hdone⟩ := hprog [] _ (.nil _)
  have hle256 := ringN_step_bound_four_le_256 putCellWrites (concreteVals 4) (cleanInit 4) hrun
  have heq := ringN_completed_length (N := 4) (by decide) putCellWrites (concreteVals 4)
    (cleanInit 4) (cleanInit_cleared 4) hrun hdone
  exact ⟨cs, f, hrun, hdone, heq, hle256⟩

/-- Formal sharpness refutation at `N = 4`: no uniform bound `≤ 223` holds for all runs
of `launch (N := 4)` from `cleanInit 4`. -/
theorem n4_step_bound_sharp :
    ¬ ∀ cs f,
      Run (launch (N := 4) (by decide) putCellWrites (concreteVals 4))
        ((launch (N := 4) (by decide) putCellWrites (concreteVals 4)).initial (cleanInit 4)) cs f →
      cs.length ≤ 223 := by
  intro hall
  obtain ⟨cs, f, hrun, _, heq, _⟩ := n4_step_bound_witness
  have hle := hall cs f hrun
  omega

/-- Non-vacuous `N = 2` boundary (`N - 2 = 0`) completed run witness attaining `52` choices. -/
theorem n2_step_bound_witness :
    ∃ cs f,
      Run (launch (N := 2) (by decide) putCellWrites (concreteVals 2))
        ((launch (N := 2) (by decide) putCellWrites (concreteVals 2)).initial (cleanInit 2)) cs f ∧
      Complete f ∧ cs.length = 52 ∧ cs.length ≤ 15 * 2 * 2 - 4 * 2 := by
  have hprog := ringN_can_complete_from_every_prefix (N := 2) (hN := by decide)
    (w := putCellWrites) (vals := concreteVals 2) (cleanInit_cleared 2) (cleanInit_k21Env 2)
  obtain ⟨cs, f, hrun, hdone⟩ := hprog [] _ (.nil _)
  have hle := ringN_step_bound (N := 2) (by decide) putCellWrites (concreteVals 2) (cleanInit 2) hrun
  have heq := ringN_completed_length (N := 2) (by decide) putCellWrites (concreteVals 2)
    (cleanInit 2) (cleanInit_cleared 2) hrun hdone
  exact ⟨cs, f, hrun, hdone, heq, hle⟩

/-- Formal sharpness refutation at `N = 2`: no uniform bound `≤ 51` holds. -/
theorem n2_step_bound_sharp :
    ¬ ∀ cs f,
      Run (launch (N := 2) (by decide) putCellWrites (concreteVals 2))
        ((launch (N := 2) (by decide) putCellWrites (concreteVals 2)).initial (cleanInit 2)) cs f →
      cs.length ≤ 51 := by
  intro hall
  obtain ⟨cs, f, hrun, _, heq, _⟩ := n2_step_bound_witness
  have hle := hall cs f hrun
  omega

#axiomsClean n3_step_bound_witness
#axiomsClean n3_step_bound_sharp
#axiomsClean n4_step_bound_witness
#axiomsClean n4_step_bound_sharp
#axiomsClean n2_step_bound_witness
#axiomsClean n2_step_bound_sharp

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.ringN_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.ringN_step_bound

/--
info: Trust assumptions used by n3_step_bound_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions n3_step_bound_witness

/--
info: Trust assumptions used by n3_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions n3_step_bound_sharp

/--
info: Trust assumptions used by n4_step_bound_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_step_bound_witness

/--
info: Trust assumptions used by n4_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_step_bound_sharp

/--
info: Trust assumptions used by n2_step_bound_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_step_bound_witness

/--
info: Trust assumptions used by n2_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_step_bound_sharp

end

end VeriTile.Tests.T08RingNStepBound
