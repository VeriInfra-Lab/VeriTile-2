import bench.dist.tutorials.T06.Proofs.FallbackBarrierN
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit

/-! #1814: Public concrete client (zero `open private`) for the symbolic-rank-count
(`N : Nat`, `hN : 2 ≤ N`) K15/K16 fallback barrier theorems (`FallbackBarrierN.lean`),
sitting **beside** the unchanged signed fixed-configuration (`N = 2`) rows.

Instantiates the symbolic-`N` single-round (`k15CursorLaunchN`) and two-round
(`k15TwoRoundLaunchN`) whole-launch results, non-vacuous completing runs, and the
T06 host `N`-word OOB finding concretely at:
- `N = 2` (the signed rank count, as a standalone concrete instance sitting beside
  the signed rows),
- `N = 3` (odd rank count),
- `N = 4` (4-rank intra-node),
- `N = 8` (8-rank intra-node). -/

namespace VeriTile.Tests.Tutorial06FallbackBarrierN

open VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Bench.T06.Fallback
open VeriTile.Bench.T06.Proofs.FallbackBarrier (SegmentAt)
open VeriTile.Bench.T06.Proofs.FallbackBarrierN

/-! ## 1. Parametric concrete zero-init state and payload caller segments -/

/-- Concrete `N`-rank `DistState` whose symmetric flag words start at `0`. -/
noncomputable def k15ZeroInitN (N : Nat) : DistState :=
  { numRanks := N
    context := (DistState.single default).context
    cell := fun _ => MemCell.of .nat 0 }

theorem k15ZeroInitN_flagsZero (N : Nat) : FlagsInitZeroN N (k15ZeroInitN N) :=
  fun _ _ => rfl

/-- Concrete non-flag round-1 and round-2 payload cells on rank `r`, lane `l`. -/
def payload1N {N : Nat} (r l : Fin N) : Addr := ⟨.global r.val, "payload1", l.val⟩
def payload2N {N : Nat} (r l : Fin N) : Addr := ⟨.global r.val, "payload2", l.val⟩

private theorem flagAddrN_ne_payload1N {N : Nat} (r' r l : Fin N) (k : Nat) :
    flagAddrN r' k ≠ payload1N r l := by
  intro h; unfold flagAddrN payload1N at h; injection h with _ hreg; exact absurd hreg (by decide)

private theorem flagAddrN_ne_payload2N {N : Nat} (r' r l : Fin N) (k : Nat) :
    flagAddrN r' k ≠ payload2N r l := by
  intro h; unfold flagAddrN payload2N at h; injection h with _ hreg; exact absurd hreg (by decide)

/-- Pre-round-1 caller segment: writes `payload1N r l := 100 * r + l + 1`. -/
def prePayloadSegN {N : Nat} (r l : Fin N) : Segment :=
  writeConstSegN r l (payload1N r l) (.of .nat (100 * r.val + l.val + 1))

/-- Between-round caller segment: copies peer's `payload1N l r` into `payload2N r l`. -/
def midPayloadSegN {N : Nat} (r l : Fin N) : Segment :=
  copyCellSegN r l (payload1N l r) (payload2N r l)

/-- Post-round-2 caller segment: reads peer's `payload2N l r`, writes nothing. -/
def postPayloadSegN {N : Nat} (r l : Fin N) : Segment :=
  readOnlySegN r l (payload2N l r)

/-- Concrete non-flag caller segment bundle for `k15TwoRoundLaunchN N`. -/
def payloadSegsN (N : Nat) : K15CallerSegmentsN N where
  preSeg := prePayloadSegN
  midSeg := midPayloadSegN
  postSeg := postPayloadSegN
  preAgent _ _ := rfl
  midAgent _ _ := rfl
  postAgent _ _ := rfl
  preSound r l := writeConstSegN_sound r l (payload1N r l) _ ⟨r.val, rfl⟩
  midSound r l := copyCellSegN_sound r l (payload1N l r) (payload2N r l) ⟨r.val, rfl⟩
  postSound r l := readOnlySegN_sound r l (payload2N l r)
  preNoFlag r l _ r' k h := by
    simp only [prePayloadSegN, writeConstSegN, Set.mem_singleton_iff] at h
    exact flagAddrN_ne_payload1N r' r l k h
  midNoFlag r l _ r' k h := by
    simp only [midPayloadSegN, copyCellSegN, Set.mem_singleton_iff] at h
    exact flagAddrN_ne_payload2N r' r l k h
  postNoFlag _ _ _ _ _ h := by simp [postPayloadSegN, readOnlySegN] at h

theorem payloadSegsN_total (N : Nat) : (payloadSegsN N).Total where
  preRun r l σ := ⟨_, rfl⟩
  midRun r l σ := ⟨_, rfl⟩
  postRun r l σ := ⟨_, rfl⟩
  preAcc r l σ p hp := by
    rcases hp with h | h
    · simp [payloadSegsN, prePayloadSegN, writeConstSegN] at h
    · simp only [payloadSegsN, prePayloadSegN, writeConstSegN, Set.mem_singleton_iff] at h
      subst h; exact ⟨trivial, Or.inr rfl⟩
  midAcc r l σ p hp := by
    rcases hp with h | h
    · simp only [payloadSegsN, midPayloadSegN, copyCellSegN, Set.mem_singleton_iff] at h
      subst h; exact ⟨trivial, Or.inr rfl⟩
    · simp only [payloadSegsN, midPayloadSegN, copyCellSegN, Set.mem_singleton_iff] at h
      subst h; exact ⟨trivial, Or.inr rfl⟩
  postAcc r l σ p hp := by
    rcases hp with h | h
    · simp only [payloadSegsN, postPayloadSegN, readOnlySegN, Set.mem_singleton_iff] at h
      subst h; exact ⟨trivial, Or.inr rfl⟩
    · simp [payloadSegsN, postPayloadSegN, readOnlySegN] at h

/-! ## 2. Reusable concrete instantiation bundle for any `N ≥ 2` -/

/-- Specification of the non-vacuous single-round concrete witness at rank count `N` (`hN : 2 ≤ N`). -/
def OneRoundWitnessProp (N : Nat) (hN : 2 ≤ N) : Prop :=
  let r0 : Fin N := ⟨0, by omega⟩
  let rLast : Fin N := ⟨N - 1, by omega⟩
  SoundLaunch (k15CursorLaunchN N putCellWrites) ∧
  ∃ sched final,
    Run (k15CursorLaunchN N putCellWrites)
      ((k15CursorLaunchN N putCellWrites).initial (k15ZeroInitN N)) sched final ∧
    Complete final ∧
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 1) ∧
    (∃ pos : Fin N → Fin N → Fin 8 → Nat,
      HB (k15CursorLaunchN N putCellWrites) final.history (payload1N r0 r0)
        (pos r0 r0 ⟨2, by omega⟩)
        (pos rLast rLast ⟨7, by omega⟩) ∧
      HB (k15CursorLaunchN N putCellWrites) final.history (payload1N rLast r0)
        (pos rLast r0 ⟨2, by omega⟩)
        (pos r0 rLast ⟨7, by omega⟩) ∧
      (∀ r l : Fin N,
        final.history[pos r l ⟨4, by omega⟩]? =
          some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l ⟨4, by omega⟩)) ∧
        final.history[pos r l ⟨5, by omega⟩]? =
          some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l ⟨5, by omega⟩)) ∧
        (checkedWord N (k15RoundEmN N 0 1 r l ⟨4, by omega⟩)).isOk = Bool.false ∧
        (checkedWord N (k15RoundEmN N 0 1 r l ⟨5, by omega⟩)).isOk = Bool.false ∧
        (checkedWord (2 * N) (k15RoundEmN N 0 1 r l ⟨4, by omega⟩)).isOk = Bool.true ∧
        (checkedWord (2 * N) (k15RoundEmN N 0 1 r l ⟨5, by omega⟩)).isOk = Bool.true))

/-- Non-vacuous single-round concrete witness at rank count `N` (`hN : 2 ≤ N`):
`SoundLaunch`, an explicit complete run from `k15ZeroInitN N`, terminal flag value `1`
across all `2 * N` flags on all `N` ranks, cross-rank `HB` from rank `0` to rank `N - 1`
and back, plus bank-1 OOB under `checkedWord N` vs acceptance under `checkedWord (2 * N)`. -/
theorem k15N_oneRound_witness (N : Nat) (hN : 2 ≤ N) :
    OneRoundWitnessProp N hN := by
  dsimp only [OneRoundWitnessProp]
  refine ⟨k15CursorLaunchN_sound N hN putCellWrites, ?_⟩
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    k15CursorLaunchN_completes N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  obtain ⟨hflags, pos, hiss, _, hhb⟩ :=
    k15CursorLaunchN_barrier_hb N hN putCellWrites (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
      sched final hrun hcomp
  let r0 : Fin N := ⟨0, by omega⟩
  let rLast : Fin N := ⟨N - 1, by omega⟩
  refine ⟨sched, final, hrun, hcomp, hflags, pos, ?_, ?_, ?_⟩
  · exact hhb r0 r0 rLast rLast (payload1N r0 r0)
      (pos r0 r0 ⟨2, by omega⟩) (pos rLast rLast ⟨7, by omega⟩)
      (le_refl _) (by rw [(hiss r0 r0 ⟨2, by omega⟩).2]; rfl)
      (le_refl _) (by rw [(hiss rLast rLast ⟨7, by omega⟩).2]; rfl)
  · exact hhb rLast r0 r0 rLast (payload1N rLast r0)
      (pos rLast r0 ⟨2, by omega⟩) (pos r0 rLast ⟨7, by omega⟩)
      (le_refl _) (by rw [(hiss rLast r0 ⟨2, by omega⟩).2]; rfl)
      (le_refl _) (by rw [(hiss r0 rLast ⟨7, by omega⟩).2]; rfl)
  · intro r l
    obtain ⟨ho4, ho5⟩ := k15RoundN_bank1_oob_host_n N hN 0 1 r l
    obtain ⟨_, _, hw4, hw5⟩ := k15RoundN_flags_within_2n N hN 0 1 r l
    exact ⟨(hiss r l ⟨4, by omega⟩).2, (hiss r l ⟨5, by omega⟩).2, ho4, ho5, hw4, hw5⟩

/-- Specification of the non-vacuous two-round concrete witness at rank count `N` (`hN : 2 ≤ N`). -/
def TwoRoundWitnessProp (N : Nat) (hN : 2 ≤ N) : Prop :=
  let r0 : Fin N := ⟨0, by omega⟩
  let rLast : Fin N := ⟨N - 1, by omega⟩
  SoundLaunch (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) ∧
  ∃ sched final,
    Run (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N))
      ((k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)).initial (k15ZeroInitN N)) sched final ∧
    Complete final ∧
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 2) ∧
    ∃ (prePos midPos postPos : Fin N → Fin N → Nat)
      (pos1 pos2 : Fin N → Fin N → Fin 8 → Nat),
      (∀ r l : Fin N,
        pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
      SegmentAt (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) sched final
        (laneAgentN r0 r0) (prePayloadSegN r0 r0) (prePos r0 r0) ∧
      SegmentAt (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) sched final
        (laneAgentN rLast rLast) (midPayloadSegN rLast rLast) (midPos rLast rLast) ∧
      SegmentAt (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) (k15ZeroInitN N) sched final
        (laneAgentN r0 r0) (postPayloadSegN r0 r0) (postPos r0 r0) ∧
      HB (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) final.history
        (payload1N r0 r0) (prePos r0 r0) (midPos rLast rLast) ∧
      HB (k15TwoRoundLaunchN N putCellWrites (payloadSegsN N)) final.history
        (payload2N rLast rLast) (midPos rLast rLast) (postPos r0 r0)

/-- Non-vacuous two-round concrete witness at rank count `N` (`hN : 2 ≤ N`):
`SoundLaunch`, an explicit complete run from `k15ZeroInitN N` with concrete payload
caller segments `payloadSegsN N`, terminal flag value `2` across all `2 * N` flags on
all `N` ranks, bank-1 alternation across both rounds, memory-tied `SegmentAt` footprints,
and cross-rank payload `HB` (`prePos 0 0 → midPos (N-1) (N-1) → postPos 0 0`). -/
theorem k15N_twoRound_witness (N : Nat) (hN : 2 ≤ N) :
    TwoRoundWitnessProp N hN := by
  dsimp only [TwoRoundWitnessProp]
  refine ⟨k15TwoRoundLaunchN_sound N hN putCellWrites (payloadSegsN N), ?_⟩
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    k15TwoRoundLaunchN_completes N hN putCellWrites (payloadSegsN N) (payloadSegsN_total N)
      (k15ZeroInitN N) (k15ZeroInitN_flagsZero N)
  obtain ⟨hflags, prePos, midPos, postPos, pos1, pos2, _, hposMono, _, hnonOver, hsegs, hhb1, hhb2⟩ :=
    k15TwoRoundN_barrier_hb N hN putCellWrites (payloadSegsN N) (k15ZeroInitN N)
      (k15ZeroInitN_flagsZero N) sched final hrun hcomp
  let r0 : Fin N := ⟨0, by omega⟩
  let rLast : Fin N := ⟨N - 1, by omega⟩
  have hpreSat := (hsegs r0 r0).2.1
  have hmidSat := (hsegs rLast rLast).2.2.2.2.1
  have hpostSat := (hsegs r0 r0).2.2.2.2.2.2.2.2.1
  have hpreGet : final.history[prePos r0 r0]? =
      some (.segment (laneAgentN r0 r0) ∅ {payload1N r0 r0}) := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, h, _⟩ := hpreSat
    simpa [payloadSegsN, prePayloadSegN, writeConstSegN] using h
  have hmidGet : final.history[midPos rLast rLast]? =
      some (.segment (laneAgentN rLast rLast) {payload1N rLast rLast} {payload2N rLast rLast}) := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, h, _⟩ := hmidSat
    simpa [payloadSegsN, midPayloadSegN, copyCellSegN] using h
  have hpostGet : final.history[postPos r0 r0]? =
      some (.segment (laneAgentN r0 r0) {payload2N r0 r0} ∅) := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, h, _⟩ := hpostSat
    simpa [payloadSegsN, postPayloadSegN, readOnlySegN] using h
  have hpreLt : prePos r0 r0 < pos1 r0 r0 ⟨0, by omega⟩ := (hsegs r0 r0).2.2.1
  have hmidLt1 : pos1 rLast rLast ⟨7, by omega⟩ < midPos rLast rLast := (hsegs rLast rLast).2.2.2.2.2.1
  have hmidLt2 : midPos rLast rLast < pos2 rLast rLast ⟨0, by omega⟩ := (hsegs rLast rLast).2.2.2.2.2.2.1
  have hpostGt : pos2 r0 r0 ⟨7, by omega⟩ < postPos r0 r0 := (hsegs r0 r0).2.2.2.2.2.2.2.2.2
  have h02_1 : pos1 r0 r0 ⟨0, by omega⟩ < pos1 r0 r0 ⟨2, by omega⟩ :=
    (hposMono r0 r0 ⟨0, by omega⟩ ⟨2, by omega⟩ (by dsimp; omega)).1
  have h02_2 : pos2 rLast rLast ⟨0, by omega⟩ < pos2 rLast rLast ⟨2, by omega⟩ :=
    (hposMono rLast rLast ⟨0, by omega⟩ ⟨2, by omega⟩ (by dsimp; omega)).2
  refine ⟨sched, final, hrun, hcomp, hflags, prePos, midPos, postPos, pos1, pos2,
    hnonOver, hpreSat, hmidSat, hpostSat, ?_, ?_⟩
  · exact hhb1 r0 r0 rLast rLast (payload1N r0 r0) (prePos r0 r0) (midPos rLast rLast)
      (by omega) (by rw [hpreGet]; rfl) (le_of_lt hmidLt1) (by rw [hmidGet]; rfl)
  · exact hhb2 rLast rLast r0 r0 (payload2N rLast rLast) (midPos rLast rLast) (postPos r0 r0)
      (by omega) (by rw [hmidGet]; rfl) (le_of_lt hpostGt) (by rw [hpostGet]; rfl)

/-! ## 3. Concrete instances at `N = 2`, `N = 3`, `N = 4`, and `N = 8` -/

/-- Concrete `N = 2` single-round instance (standalone instance at the signed rank count,
sitting beside the unchanged signed `N = 2` rows). -/
theorem k15N_oneRound_N2 : OneRoundWitnessProp 2 (by omega) :=
  k15N_oneRound_witness 2 (by omega)

/-- Concrete `N = 3` single-round instance (odd rank count). -/
theorem k15N_oneRound_N3 : OneRoundWitnessProp 3 (by omega) :=
  k15N_oneRound_witness 3 (by omega)

/-- Concrete `N = 4` single-round instance (4-rank intra-node). -/
theorem k15N_oneRound_N4 : OneRoundWitnessProp 4 (by omega) :=
  k15N_oneRound_witness 4 (by omega)

/-- Concrete `N = 8` single-round instance (8-rank intra-node). -/
theorem k15N_oneRound_N8 : OneRoundWitnessProp 8 (by omega) :=
  k15N_oneRound_witness 8 (by omega)

/-- Concrete `N = 2` two-round instance (standalone instance at the signed rank count,
sitting beside the unchanged signed `N = 2` rows). -/
theorem k15N_twoRound_N2 : TwoRoundWitnessProp 2 (by omega) :=
  k15N_twoRound_witness 2 (by omega)

/-- Concrete `N = 3` two-round instance (odd rank count). -/
theorem k15N_twoRound_N3 : TwoRoundWitnessProp 3 (by omega) :=
  k15N_twoRound_witness 3 (by omega)

/-- Concrete `N = 4` two-round instance (4-rank intra-node). -/
theorem k15N_twoRound_N4 : TwoRoundWitnessProp 4 (by omega) :=
  k15N_twoRound_witness 4 (by omega)

/-- Concrete `N = 8` two-round instance (8-rank intra-node). -/
theorem k15N_twoRound_N8 : TwoRoundWitnessProp 8 (by omega) :=
  k15N_twoRound_witness 8 (by omega)

#axiomsClean k15N_oneRound_witness
#axiomsClean k15N_twoRound_witness
#axiomsClean k15N_oneRound_N2
#axiomsClean k15N_oneRound_N3
#axiomsClean k15N_oneRound_N4
#axiomsClean k15N_oneRound_N8
#axiomsClean k15N_twoRound_N2
#axiomsClean k15N_twoRound_N3
#axiomsClean k15N_twoRound_N4
#axiomsClean k15N_twoRound_N8

/--
info: Trust assumptions used by k15N_oneRound_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_witness

/--
info: Trust assumptions used by k15N_twoRound_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_witness

/--
info: Trust assumptions used by k15N_oneRound_N2:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_N2

/--
info: Trust assumptions used by k15N_oneRound_N3:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_N3

/--
info: Trust assumptions used by k15N_oneRound_N4:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_N4

/--
info: Trust assumptions used by k15N_oneRound_N8:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_oneRound_N8

/--
info: Trust assumptions used by k15N_twoRound_N2:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_N2

/--
info: Trust assumptions used by k15N_twoRound_N3:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_N3

/--
info: Trust assumptions used by k15N_twoRound_N4:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_N4

/--
info: Trust assumptions used by k15N_twoRound_N8:
  none
-/
#guard_msgs in
#print_trust_assumptions k15N_twoRound_N8

/-! ### Pinned trust prints of the eight symbolic-`N` candidate statements (`#1814`) -/

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n

end VeriTile.Tests.Tutorial06FallbackBarrierN
