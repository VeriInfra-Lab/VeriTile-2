import bench.dist.tutorials.T06.Proofs.FallbackBarrierNTwoRound
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1814: Symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) K15/K16 fallback barrier
whole-launch theorems, sitting **beside** the unchanged signed fixed-configuration
(`N = 2`) rows in `FallbackBarrier.lean` and `K15CursorLaunch.lean`.

Candidate headline theorems in `VeriTile.Bench.T06.Proofs.FallbackBarrierN`:
1. `k15CursorLaunchN_sound`: unconditional `SoundLaunch` for the single-round
   `N`-rank K15 cursor launch (`k15CursorLaunchN N w`).
2. `k15CursorLaunchN_barrier_hb`: single-round K15/K16 barrier happens-before and
   terminal flag value `1` on every complete run from `FlagsInitZeroN N init`.
3. `k15CursorLaunchN_completes`: non-vacuous completion of `k15CursorLaunchN N w`
   from any `FlagsInitZeroN N init`.
4. `k15TwoRoundLaunchN_sound`: unconditional `SoundLaunch` for the two-round
   sequential `N`-rank K15 cursor launch (`k15TwoRoundLaunchN N w segs`).
5. `k15TwoRoundN_barrier_hb`: two-round sequential K15/K16 barrier happens-before,
   bank-1 non-overtaking across rounds, memory-tied `SegmentAt` caller segments,
   and terminal flag value `2` on every complete run from `FlagsInitZeroN N init`.
6. `k15TwoRoundLaunchN_completes`: non-vacuous completion of `k15TwoRoundLaunchN N w segs`
   for any total caller segments `segs.Total` from any `FlagsInitZeroN N init`.

Also provided for the T06 host `N`-word allocation finding (symbolic in `N`):
- `k15RoundN_flags_within_2n`: all four flag accesses per K15 round pass
  `Fallback.checkedWord (2 * N)`.
- `k15RoundN_bank1_oob_host_n`: both bank-1 flag accesses fail `Fallback.checkedWord N`. -/

namespace VeriTile.Bench.T06.Proofs.FallbackBarrierN

open VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06.Fallback
open VeriTile.Bench.T06.Proofs.FallbackBarrier (SegmentAt)

/-- Candidate signed theorem 1 (`#1814`): unconditional `SoundLaunch` for the
symbolic-`N` single-round K15 cursor launch (`N : Nat`, `hN : 2 ≤ N`), sitting
beside the unchanged signed `N = 2` rows. -/
theorem k15CursorLaunchN_sound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites) :
    SoundLaunch (k15CursorLaunchN N w) :=
  k15CursorLaunchN_sound_aux N w

/-- Candidate signed theorem 2 (`#1814`): symbolic-`N` single-round K15/K16
barrier happens-before on `k15CursorLaunchN N w` (`N : Nat`, `hN : 2 ≤ N`),
sitting beside the unchanged signed `N = 2` `k15CursorLaunch_barrier_hb`. -/
theorem k15CursorLaunchN_barrier_hb (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 1) ∧
    ∃ pos : Fin N → Fin N → Fin 8 → Nat,
      (∀ r l k, pos r l k < final.history.length ∧
        final.history[pos r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val → pos r l k₁ < pos r l k₂) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ p : Addr, ∀ iBefore iAfter : Nat,
        iBefore ≤ pos r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15CursorLaunchN N w) final.history p iBefore iAfter) :=
  k15CursorLaunchN_barrier_hb_aux N hN w init hzero sched final hrun hcomp

/-- Candidate signed theorem 3 (`#1814`): symbolic-`N` single-round completion
witness (`N : Nat`, `hN : 2 ≤ N`), showing `k15CursorLaunchN N w` admits a
complete run from every `FlagsInitZeroN N init`. -/
theorem k15CursorLaunchN_completes (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final ∧
      Complete final :=
  k15CursorLaunchN_completes_aux N hN w init hzero

/-- Candidate signed theorem 4 (`#1814`): unconditional `SoundLaunch` for the
symbolic-`N` two-round sequential K15 cursor launch (`N : Nat`, `hN : 2 ≤ N`),
sitting beside the unchanged signed `N = 2` `k15TwoRoundLaunch_sound`. -/
theorem k15TwoRoundLaunchN_sound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) :
    SoundLaunch (k15TwoRoundLaunchN N w segs) :=
  k15TwoRoundLaunchN_sound_aux N w segs

/-- Candidate signed theorem 5 (`#1814`): symbolic-`N` two-round sequential K15/K16
barrier happens-before on `k15TwoRoundLaunchN N w segs` (`N : Nat`, `hN : 2 ≤ N`),
sitting beside the unchanged signed `N = 2` `k15TwoRound_barrier_hb`. -/
theorem k15TwoRoundN_barrier_hb (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 2) ∧
    ∃ (prePos midPos postPos : Fin N → Fin N → Nat)
      (pos1 pos2 : Fin N → Fin N → Fin 8 → Nat),
      (∀ r l (k : Fin 8),
        pos1 r l k < final.history.length ∧
        final.history[pos1 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k)) ∧
        pos2 r l k < final.history.length ∧
        final.history[pos2 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 1 2 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val →
        pos1 r l k₁ < pos1 r l k₂ ∧ pos2 r l k₁ < pos2 r l k₂) ∧
      (∀ r l, pos1 r l ⟨7, by omega⟩ < pos2 r l ⟨0, by omega⟩) ∧
      (∀ r l, pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
      (∀ r l,
        prePos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.preSeg r l) (prePos r l) ∧
        prePos r l < pos1 r l ⟨0, by omega⟩ ∧
        midPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.midSeg r l) (midPos r l) ∧
        pos1 r l ⟨7, by omega⟩ < midPos r l ∧ midPos r l < pos2 r l ⟨0, by omega⟩ ∧
        postPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.postSeg r l) (postPos r l) ∧
        pos2 r l ⟨7, by omega⟩ < postPos r l) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos1 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos1 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos2 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos2 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter) :=
  k15TwoRoundN_barrier_hb_aux N hN w segs init hzero sched final hrun hcomp

/-- Candidate signed theorem 6 (`#1814`): symbolic-`N` two-round completion
witness (`N : Nat`, `hN : 2 ≤ N`), showing `k15TwoRoundLaunchN N w segs` admits a
complete run for every total caller segment bundle `segs.Total` from every
`FlagsInitZeroN N init`. -/
theorem k15TwoRoundLaunchN_completes (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final ∧
      Complete final :=
  k15TwoRoundLaunchN_completes_aux N hN w segs htot init hzero

/-- Symbolic `2N`-word pointer-extent check (all four flag accesses in both K16
banks pass `Fallback.checkedWord (2 * N)` for every `N ≥ 2` and every `r, l : Fin N`). -/
theorem k15RoundN_flags_within_2n (N : Nat) (_hN : 2 ≤ N) (epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨0, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨1, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.true :=
  k15RoundN_flags_within_2n_aux N epoch target r l

/-- Symbolic T06 host `N`-word allocation finding (both bank-1 flag accesses fail
`Fallback.checkedWord N` for every `N ≥ 2` and every `r, l : Fin N`). -/
theorem k15RoundN_bank1_oob_host_n (N : Nat) (_hN : 2 ≤ N) (epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.false ∧
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.false :=
  k15RoundN_bank1_oob_host_n_aux N epoch target r l

#axiomsClean k15CursorLaunchN_sound
#axiomsClean k15CursorLaunchN_barrier_hb
#axiomsClean k15CursorLaunchN_completes
#axiomsClean k15TwoRoundLaunchN_sound
#axiomsClean k15TwoRoundN_barrier_hb
#axiomsClean k15TwoRoundLaunchN_completes
#axiomsClean k15RoundN_flags_within_2n
#axiomsClean k15RoundN_bank1_oob_host_n

/--
info: Trust assumptions used by k15CursorLaunchN_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_sound

/--
info: Trust assumptions used by k15CursorLaunchN_barrier_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_barrier_hb

/--
info: Trust assumptions used by k15CursorLaunchN_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunchN_completes

/--
info: Trust assumptions used by k15TwoRoundLaunchN_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_sound

/--
info: Trust assumptions used by k15TwoRoundN_barrier_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundN_barrier_hb

/--
info: Trust assumptions used by k15TwoRoundLaunchN_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunchN_completes

/--
info: Trust assumptions used by k15RoundN_flags_within_2n:
  none
-/
#guard_msgs in
#print_trust_assumptions k15RoundN_flags_within_2n

/--
info: Trust assumptions used by k15RoundN_bank1_oob_host_n:
  none
-/
#guard_msgs in
#print_trust_assumptions k15RoundN_bank1_oob_host_n

end VeriTile.Bench.T06.Proofs.FallbackBarrierN

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.SoundLaunch]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.flagAddrN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb._proof_2,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundEmN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.laneAgentN,
   VeriTile.Dist.Addr,
   VeriTile.Dist.Agent,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell,
   VeriTile.Dist.HB,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.issued,
   VeriTile.Dist.Occurrence.program?,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15StateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.SoundLaunch]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrier.SegmentAt,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.midSeg,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.postSeg,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.preSeg,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.flagAddrN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb._proof_2,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundEmN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_2,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_3,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.laneAgentN,
   VeriTile.Dist.Addr,
   VeriTile.Dist.Agent,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell,
   VeriTile.Dist.HB,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.issued,
   VeriTile.Dist.Occurrence.program?,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes ⊆
  [VeriTile.Bench.T06.Proofs.FallbackBarrierN.FlagsInitZeroN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.Total,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15TwoRoundStateN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n ⊆
  [VeriTile.Bench.T06.Fallback.checkedWord,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundEmN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_1,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_2,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_3,
   VeriTile.Dist.Frontend.TritonExt.PointerCasts.Access]

#stmtSurfaceSubset VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n ⊆
  [VeriTile.Bench.T06.Fallback.checkedWord,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundEmN,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_2,
   VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb._proof_3,
   VeriTile.Dist.Frontend.TritonExt.PointerCasts.Access]
