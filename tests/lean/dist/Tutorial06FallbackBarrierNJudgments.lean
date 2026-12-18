import bench.dist.tutorials.T06.Proofs.FallbackBarrierNJudgments
import tests.lean.dist.Tutorial06FallbackBarrierN
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit

/-! #1940: Public concrete client (zero `open private`) for the symbolic-rank-count
(`N : Nat`, `hN : 2 ≤ N`) K15/K16 fallback barrier judgment theorems
(`FallbackBarrierNJudgments.lean`), sitting **beside** the unchanged signed
fixed-configuration (`N = 2`) rows in `FallbackBarrier.lean` and the `#1814`/`#1882`
symbolic-`N` `SoundLaunch`/`barrier_hb`/`completes` theorems.

Instantiates all four lifted judgment families (`DRF`, `¬ Fault`,
`CanCompleteFromEveryPrefix`, and exact step bounds `17 * N * N` / `33 * N * N`) with
non-vacuous completed run witnesses and formal `bound - 1` sharpness refutations at:
- `N = 3` (odd rank count: bounds `153` and `297`, refuted at `152` and `296`),
- `N = 4` (4-rank intra-node: bounds `272` and `528`, refuted at `271` and `527`),
- `N = 2` (standalone comparison with `#1802`'s `68` and `132`, refuted at `67` and `131`). -/

namespace VeriTile.Tests.Tutorial06FallbackBarrierNJudgments

open VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Bench.T06.Proofs.FallbackBarrierN
open VeriTile.Tests.Tutorial06FallbackBarrierN
  (k15ZeroInitN k15ZeroInitN_flagsZero payload1N payload2N
   prePayloadSegN midPayloadSegN postPayloadSegN payloadSegsN payloadSegsN_total)

/-! ## 1. `PhaseDisjoint` proof for concrete `payloadSegsN N` -/

private theorem flagAddrN_ne_payload1N' {N : Nat} (r' r l : Fin N) (k : Nat) :
    flagAddrN r' k ≠ payload1N r l := by
  intro h; unfold flagAddrN payload1N at h; injection h with _ hreg; exact absurd hreg (by decide)

private theorem flagAddrN_ne_payload2N' {N : Nat} (r' r l : Fin N) (k : Nat) :
    flagAddrN r' k ≠ payload2N r l := by
  intro h; unfold flagAddrN payload2N at h; injection h with _ hreg; exact absurd hreg (by decide)

private theorem payload1N_ne_payload2N {N : Nat} (r₁ l₁ r₂ l₂ : Fin N) :
    payload1N r₁ l₁ ≠ payload2N r₂ l₂ := by
  intro h; unfold payload1N payload2N at h; injection h with _ hreg; exact absurd hreg (by decide)

private theorem payload1N_inj {N : Nat} {r₁ l₁ r₂ l₂ : Fin N}
    (h : payload1N r₁ l₁ = payload1N r₂ l₂) : r₁ = r₂ ∧ l₁ = l₂ := by
  unfold payload1N at h
  injection h with hsp _ hl
  injection hsp with hr
  exact ⟨Fin.ext hr, Fin.ext hl⟩

private theorem payload2N_inj {N : Nat} {r₁ l₁ r₂ l₂ : Fin N}
    (h : payload2N r₁ l₁ = payload2N r₂ l₂) : r₁ = r₂ ∧ l₁ = l₂ := by
  unfold payload2N at h
  injection h with hsp _ hl
  injection hsp with hr
  exact ⟨Fin.ext hr, Fin.ext hl⟩

/-- Concrete non-flag payload caller segments `payloadSegsN N` satisfy `PhaseDisjoint`. -/
theorem payloadSegsN_phaseDisjoint (N : Nat) : (payloadSegsN N).PhaseDisjoint where
  preNoFlagRead _ _ _ _ _ h := by simp [payloadSegsN, prePayloadSegN, writeConstSegN] at h
  midNoFlagRead r l _ r' k h := by
    simp only [payloadSegsN, midPayloadSegN, copyCellSegN, Set.mem_singleton_iff] at h
    exact flagAddrN_ne_payload1N' r' l r k h
  postNoFlagRead r l _ r' k h := by
    simp only [payloadSegsN, postPayloadSegN, readOnlySegN, Set.mem_singleton_iff] at h
    exact flagAddrN_ne_payload2N' r' l r k h
  preDisjoint r₁ l₁ r₂ l₂ hne _ _ p hp := by
    simp only [payloadSegsN, prePayloadSegN, writeConstSegN, Set.mem_singleton_iff] at hp
    subst hp
    refine ⟨by simp [payloadSegsN, prePayloadSegN, writeConstSegN], ?_⟩
    simp only [payloadSegsN, prePayloadSegN, writeConstSegN, Set.mem_singleton_iff]
    intro heq
    obtain ⟨hr, hl⟩ := payload1N_inj heq
    exact hne (Prod.ext hr hl)
  midDisjoint r₁ l₁ r₂ l₂ hne _ _ p hp := by
    simp only [payloadSegsN, midPayloadSegN, copyCellSegN, Set.mem_singleton_iff] at hp
    subst hp
    refine ⟨?_, ?_⟩
    · simp only [payloadSegsN, midPayloadSegN, copyCellSegN, Set.mem_singleton_iff]
      intro heq
      exact payload1N_ne_payload2N l₂ r₂ r₁ l₁ heq.symm
    · simp only [payloadSegsN, midPayloadSegN, copyCellSegN, Set.mem_singleton_iff]
      intro heq
      obtain ⟨hr, hl⟩ := payload2N_inj heq
      exact hne (Prod.ext hr hl)
  postDisjoint _ _ _ _ _ _ _ _ hp := by
    simp [payloadSegsN, postPayloadSegN, readOnlySegN] at hp

/-! ## 2. Parametric concrete judgment witness bundles for any `N ≥ 2` -/

/-- Full one-round judgment bundle at rank count `N` (`hN : 2 ≤ N`): `DRF`, `¬ Fault`,
`CanCompleteFromEveryPrefix`, `Safe`, step bound `17 * N * N`, non-vacuous complete run
attaining `17 * N * N`, and formal refutation of `17 * N * N - 1`. -/
def OneRoundJudgmentsProp (N : Nat) (_hN : 2 ≤ N) : Prop :=
  DRF (k15CursorLaunchN N putCellWrites) (k15ZeroInitN N) ∧
  (∀ sched final,
    Run (k15CursorLaunchN N putCellWrites)
      ((k15CursorLaunchN N putCellWrites).initial (k15ZeroInitN N)) sched final →
    ¬ Fault (k15CursorLaunchN N putCellWrites) final) ∧
  CanCompleteFromEveryPrefix (k15CursorLaunchN N putCellWrites) (k15ZeroInitN N) ∧
  (∀ sched final,
    Run (k15CursorLaunchN N putCellWrites)
      ((k15CursorLaunchN N putCellWrites).initial (k15ZeroInitN N)) sched final →
    sched.length ≤ 17 * N * N) ∧
  Safe (k15CursorLaunchN N putCellWrites) (k15ZeroInitN N) ∧
  (∃ sched final,
    Run (k15CursorLaunchN N putCellWrites)
      ((k15CursorLaunchN N putCellWrites).initial (k15ZeroInitN N)) sched final ∧
    Complete final ∧
    ¬ DataRace (k15CursorLaunchN N putCellWrites) final.history ∧
    ¬ Fault (k15CursorLaunchN N putCellWrites) final ∧
    sched.length = 17 * N * N) ∧
  ¬ (∀ sched final,
    Run (k15CursorLaunchN N putCellWrites)
      ((k15CursorLaunchN N putCellWrites).initial (k15ZeroInitN N)) sched final →
    sched.length ≤ 17 * N * N - 1)

theorem k15N_oneRound_judgments_witness (N : Nat) (hN : 2 ≤ N) :
    OneRoundJudgmentsProp N hN := by
  have hdrf := k15CursorLaunchN_drf N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  have hnf := fun sched final hrun =>
    k15CursorLaunchN_no_fault N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N) sched final hrun
  have hcc := k15CursorLaunchN_can_complete_from_every_prefix N hN putCellWrites
    (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  have hsb := fun sched final hrun =>
    k15CursorLaunchN_step_bound N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N) sched final hrun
  have hsafe : Safe (k15CursorLaunchN N putCellWrites) (k15ZeroInitN N) :=
    ⟨k15CursorLaunchN_sound N hN putCellWrites, hdrf, hnf⟩
  obtain ⟨sched, final, hrun, hcomp, hlen⟩ :=
    k15CursorLaunchN_step_bound_attained N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  have hsharp :=
    k15CursorLaunchN_step_bound_sharp N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  exact ⟨hdrf, hnf, hcc, hsb, hsafe,
    ⟨sched, final, hrun, hcomp, hdrf sched final hrun, hnf sched final hrun, hlen⟩,
    hsharp⟩

/-- Full two-round judgment bundle at rank count `N` (`hN : 2 ≤ N`) with concrete payload
caller segments `payloadSegsN N`: `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Safe`,
step bound `33 * N * N`, non-vacuous complete run attaining `33 * N * N`, and formal
refutation of `33 * N * N - 1`. -/
def TwoRoundJudgmentsProp (N : Nat) (_hN : 2 ≤ N) : Prop :=
  DRF (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) ∧
  (∀ sched final,
    Run (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N))
      ((k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)).initial (k15ZeroInitN N)) sched final →
    ¬ Fault (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) final) ∧
  CanCompleteFromEveryPrefix (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) ∧
  (∀ sched final,
    Run (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N))
      ((k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)).initial (k15ZeroInitN N)) sched final →
    sched.length ≤ 33 * N * N) ∧
  Safe (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) ∧
  (∃ sched final,
    Run (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N))
      ((k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)).initial (k15ZeroInitN N)) sched final ∧
    Complete final ∧
    ¬ DataRace (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) final.history ∧
    ¬ Fault (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) final ∧
    sched.length = 33 * N * N) ∧
  ¬ (∀ sched final,
    Run (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N))
      ((k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)).initial (k15ZeroInitN N)) sched final →
    sched.length ≤ 33 * N * N - 1)

theorem k15N_twoRound_judgments_witness (N : Nat) (hN : 2 ≤ N) :
    TwoRoundJudgmentsProp N hN := by
  have hdrf := k15TwoRoundLaunchN_drf N hN putCellWrites (payloadSegsN N)
    (payloadSegsN_phaseDisjoint N) (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  have hnf := fun sched final hrun =>
    k15TwoRoundLaunchN_no_fault N hN putCellWrites (payloadSegsN N) (payloadSegsN_total N)
      (k15ZeroInitN N) (k15ZeroInitN_flagsZero N) sched final hrun
  have hcc := k15TwoRoundLaunchN_can_complete_from_every_prefix N hN putCellWrites
    (payloadSegsN N) (payloadSegsN_total N) (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  have hsb := fun sched final hrun =>
    k15TwoRoundLaunchN_step_bound N hN putCellWrites (payloadSegsN N)
      (k15ZeroInitN N) (k15ZeroInitN_flagsZero N) sched final hrun
  have hsafe : Safe (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) :=
    ⟨k15TwoRoundLaunchN_sound N hN putCellWrites (payloadSegsN N), hdrf, hnf⟩
  obtain ⟨sched, final, hrun, hcomp, hlen⟩ :=
    k15TwoRoundLaunchN_step_bound_attained N hN putCellWrites (payloadSegsN N) (payloadSegsN_total N)
      (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  have hsharp :=
    k15TwoRoundLaunchN_step_bound_sharp N hN putCellWrites (payloadSegsN N) (payloadSegsN_total N)
      (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  exact ⟨hdrf, hnf, hcc, hsb, hsafe,
    ⟨sched, final, hrun, hcomp, hdrf sched final hrun, hnf sched final hrun, hlen⟩,
    hsharp⟩

/-! ## 3. Concrete instances at `N = 3`, `N = 4`, and `N = 2` (comparison with `68` / `132`) -/

/-- Concrete `N = 3` single-round judgment bundle (`17 * 3 * 3 = 153`, sharp against `152`). -/
theorem k15N_oneRound_judgments_N3 : OneRoundJudgmentsProp 3 (by omega) :=
  k15N_oneRound_judgments_witness 3 (by omega)

/-- Concrete `N = 3` single-round sharpness refutation: `152` fails. -/
theorem k15N_oneRound_sharp_N3 :
    ¬ (∀ sched final,
      Run (k15CursorLaunchN 3 putCellWrites)
        ((k15CursorLaunchN 3 putCellWrites).initial (k15ZeroInitN 3)) sched final →
      sched.length ≤ 152) :=
  k15N_oneRound_judgments_N3.2.2.2.2.2.2

/-- Concrete `N = 4` single-round judgment bundle (`17 * 4 * 4 = 272`, sharp against `271`). -/
theorem k15N_oneRound_judgments_N4 : OneRoundJudgmentsProp 4 (by omega) :=
  k15N_oneRound_judgments_witness 4 (by omega)

/-- Concrete `N = 4` single-round sharpness refutation: `271` fails. -/
theorem k15N_oneRound_sharp_N4 :
    ¬ (∀ sched final,
      Run (k15CursorLaunchN 4 putCellWrites)
        ((k15CursorLaunchN 4 putCellWrites).initial (k15ZeroInitN 4)) sched final →
      sched.length ≤ 271) :=
  k15N_oneRound_judgments_N4.2.2.2.2.2.2

/-- Concrete `N = 2` single-round judgment bundle (`17 * 2 * 2 = 68`, matching `#1802`'s `68`). -/
theorem k15N_oneRound_judgments_N2 : OneRoundJudgmentsProp 2 (by omega) :=
  k15N_oneRound_judgments_witness 2 (by omega)

/-- Concrete `N = 3` two-round judgment bundle (`33 * 3 * 3 = 297`, sharp against `296`). -/
theorem k15N_twoRound_judgments_N3 : TwoRoundJudgmentsProp 3 (by omega) :=
  k15N_twoRound_judgments_witness 3 (by omega)

/-- Concrete `N = 3` two-round sharpness refutation: `296` fails. -/
theorem k15N_twoRound_sharp_N3 :
    ¬ (∀ sched final,
      Run (k15TwoRoundLaunchN 3 putCellWrites (payloadSegsN 3))
        ((k15TwoRoundLaunchN 3 putCellWrites (payloadSegsN 3)).initial (k15ZeroInitN 3)) sched final →
      sched.length ≤ 296) :=
  k15N_twoRound_judgments_N3.2.2.2.2.2.2

/-- Concrete `N = 4` two-round judgment bundle (`33 * 4 * 4 = 528`, sharp against `527`). -/
theorem k15N_twoRound_judgments_N4 : TwoRoundJudgmentsProp 4 (by omega) :=
  k15N_twoRound_judgments_witness 4 (by omega)

/-- Concrete `N = 4` two-round sharpness refutation: `527` fails. -/
theorem k15N_twoRound_sharp_N4 :
    ¬ (∀ sched final,
      Run (k15TwoRoundLaunchN 4 putCellWrites (payloadSegsN 4))
        ((k15TwoRoundLaunchN 4 putCellWrites (payloadSegsN 4)).initial (k15ZeroInitN 4)) sched final →
      sched.length ≤ 527) :=
  k15N_twoRound_judgments_N4.2.2.2.2.2.2

/-- Concrete `N = 2` two-round judgment bundle (`33 * 2 * 2 = 132`, matching `#1802`'s `132`). -/
theorem k15N_twoRound_judgments_N2 : TwoRoundJudgmentsProp 2 (by omega) :=
  k15N_twoRound_judgments_witness 2 (by omega)

/-- Direct `N = 2` numerical match against `#1802`'s `68` (`k15_single_bound`) and `132`
(`k15_double_bound`) on standalone `N = 2` instances of the symbolic-`N` launches. -/
theorem k15N_step_bounds_N2_match_1802 :
    (∀ sched final,
      Run (k15CursorLaunchN 2 putCellWrites)
        ((k15CursorLaunchN 2 putCellWrites).initial (k15ZeroInitN 2)) sched final →
      sched.length ≤ 68) ∧
    (∀ sched final,
      Run (k15TwoRoundLaunchN 2 putCellWrites (payloadSegsN 2))
        ((k15TwoRoundLaunchN 2 putCellWrites (payloadSegsN 2)).initial (k15ZeroInitN 2)) sched final →
      sched.length ≤ 132) :=
  ⟨fun sched final hrun =>
    k15CursorLaunchN_step_bound_at_2 putCellWrites (k15ZeroInitN 2) (k15ZeroInitN_flagsZero 2)
      sched final hrun,
   fun sched final hrun =>
    k15TwoRoundLaunchN_step_bound_at_2 putCellWrites (payloadSegsN 2) (k15ZeroInitN 2)
      (k15ZeroInitN_flagsZero 2) sched final hrun⟩

/-! ## 4. Axiom cleanliness and pinned trust prints -/

#axiomsClean payloadSegsN_phaseDisjoint
#axiomsClean k15N_oneRound_judgments_witness
#axiomsClean k15N_twoRound_judgments_witness
#axiomsClean k15N_oneRound_judgments_N3
#axiomsClean k15N_oneRound_sharp_N3
#axiomsClean k15N_oneRound_judgments_N4
#axiomsClean k15N_oneRound_sharp_N4
#axiomsClean k15N_oneRound_judgments_N2
#axiomsClean k15N_twoRound_judgments_N3
#axiomsClean k15N_twoRound_sharp_N3
#axiomsClean k15N_twoRound_judgments_N4
#axiomsClean k15N_twoRound_sharp_N4
#axiomsClean k15N_twoRound_judgments_N2
#axiomsClean k15N_step_bounds_N2_match_1802

/--
info: Trust assumptions used by k15N_oneRound_judgments_N3:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_judgments_N3

/--
info: Trust assumptions used by k15N_oneRound_sharp_N3:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_sharp_N3

/--
info: Trust assumptions used by k15N_oneRound_judgments_N4:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_judgments_N4

/--
info: Trust assumptions used by k15N_oneRound_sharp_N4:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_sharp_N4

/--
info: Trust assumptions used by k15N_oneRound_judgments_N2:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_judgments_N2

/--
info: Trust assumptions used by k15N_twoRound_judgments_N3:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_judgments_N3

/--
info: Trust assumptions used by k15N_twoRound_sharp_N3:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_sharp_N3

/--
info: Trust assumptions used by k15N_twoRound_judgments_N4:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_judgments_N4

/--
info: Trust assumptions used by k15N_twoRound_sharp_N4:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_sharp_N4

/--
info: Trust assumptions used by k15N_twoRound_judgments_N2:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_judgments_N2

/--
info: Trust assumptions used by k15N_step_bounds_N2_match_1802:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_step_bounds_N2_match_1802

/-! ### Pinned trust prints of the eight symbolic-`N` judgment candidate statements (`#1940`) -/

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_drf

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_no_fault

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_drf

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_no_fault

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_step_bound

end VeriTile.Tests.Tutorial06FallbackBarrierNJudgments
