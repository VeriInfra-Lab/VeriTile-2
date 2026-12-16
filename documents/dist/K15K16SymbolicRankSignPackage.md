# K15 / K16 Symbolic-Rank-Count Draft Sign Package (`#1814`)

> **Status:** Draft sign package awaiting coordinator pre-review and owner signature.
> Base revision: `fork/main` `9b16413f5`. Tracked `FrozenStatements.tsv`, `FrozenDefinitions.tsv`, and `FrozenWitnesses.tsv` are **untouched** by this branch; unsigned K15/K16 notes sit beside the signed `N = 2` rows in `documents/TargetLedger.md`.

## For the owner

This draft sign package proposes new symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) K15/K16 whole-launch theorems in [FallbackBarrierN.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierN.lean), sitting **beside** the three unchanged signed fixed-configuration (`N = 2`) rows in [FrozenStatements.tsv](FrozenStatements.tsv) (`k15CursorLaunch_barrier_hb`, `k15TwoRound_barrier_hb`, `k15TwoRoundLaunch_sound`). The signed `N = 2` rows and their defining modules (`FallbackBarrier.lean`, `K15CursorLaunch.lean`) are untouched.

### What stays unchanged

- **Ledger status (`findings only`, `#1701` option B, `#1737`):** K15 (`barrier_all_intra_node_non_atomic_block`, `CO:184`) and K16 (`_barrier_all_intra_node_non_atomic_once_block`, `CO:172`) remain `findings only` in [TargetLedger.md](../TargetLedger.md).
- **Hardware-atomicity boundary (A8 / [PrimitiveSources.md](PrimitiveSources.md) I10):** The model reads K15's system-scope flag accesses as atomic between GPUs, which holds on a platform only under A8. A8 is not a premise of these theorems (`#print_trust_assumptions` prints `none` for all eight declarations and all ten client theorems, pinned with `#guard_msgs` in both `FallbackBarrierN.lean` and `Tutorial06FallbackBarrierN.lean`). On a platform without native P2P atomics (the fallback path that launches K15 in tutorial 06), these theorems do not establish correctness of the tutorial 06 fallback configuration.
- **Unrepaired T06 host `N`-word allocation finding (`T06:223`, `CO:238-243`):** The shipped T06 host allocates `N` int32 flag words per rank while K15's two K16 banks access `2 * N` words (`[0, N)` then `[N, 2 * N)`). For every `N ≥ 2` and every `r, l : Fin N`, `k15RoundN_bank1_oob_host_n` proves both bank-1 flag accesses fail `Fallback.checkedWord N` while `k15RoundN_flags_within_2n` proves all four flag accesses per round pass `Fallback.checkedWord (2 * N)`.

### Scope and side conditions

All eight declarations are stated for an arbitrary symbolic rank count `N : Nat` with explicit hypothesis `hN : 2 ≤ N`:

- **Geometry & launch shape:** single node (`local_rank = rank`, `local_world_size = N`), one CTA per rank (`gridRank = 1`), `N` active thread lanes per CTA (`threadCount := N`, higher lanes unlaunched), `reach := .ownRank`, arbitrary `w : CellWrites`. The model does not bound `N` by the GPU count of one node; GPU runs use fixed sizes.
- **Quoted kernel execution:** executes the unrepaired pinned quoted `k15Body "flag" r r N target` (which inlines K16 twice, bank 0 on `[0, N)` and bank 1 on `[N, 2 * N)`) directly via staging `agentProgramLocal`.
- **Initial-state precondition:** `FlagsInitZeroN N init` requires all `2 * N` int32 flag words on every rank `r : Fin N` to start at `0` in natural signal-word view. As in the signed `N = 2` rows, the model does not enforce buffer allocation extents during execution, so K15's documented `2N`-word precondition appears in the execution theorems as these `2 * N` zero-initialized flag cells.
- **Two-round sequential launch:** `k15TwoRoundLaunchN N w segs` runs two sequential K15 calls (`target = 1` on CTA phase epoch `0`, `target = 2` on CTA phase epoch `1`) over the same `2 * N` flags, flanked by arbitrary `FootprintSound` non-flag caller segments (`segs : K15CallerSegmentsN N`: `preSeg`, `midSeg`, `postSeg`).
- **What is not claimed:** `DRF`, fault freedom, `ImplementsAll`, and `CanCompleteFromEveryPrefix` are not claimed in general (matching the boundary of the signed `N = 2` K15/K16 barrier theorems); completion is proved via explicit witness theorems (`k15CursorLaunchN_completes` and `k15TwoRoundLaunchN_completes`, the latter requiring `segs.Total`). Integer flag words only; no floating-point claim; no counter-overflow claim.

### Decisions for the owner

1. **Candidate set to sign:**
   - **(a) Sign all 6 whole-launch rows** (`k15CursorLaunchN_sound`, `k15CursorLaunchN_barrier_hb`, `k15CursorLaunchN_completes`, `k15TwoRoundLaunchN_sound`, `k15TwoRoundN_barrier_hb`, `k15TwoRoundLaunchN_completes`) and keep the 2 extent/host-OOB finding theorems (`k15RoundN_flags_within_2n`, `k15RoundN_bank1_oob_host_n`) gate-checked like their `N = 2` counterparts; or
   - **(b) Sign all 8 rows** including the two symbolic extent / host-OOB finding theorems.
2. **Ledger status:** Confirm K15 and K16 remain `findings only` (keeping the `#1701` option B / `#1737` disposition intact).

---

## Candidate declaration statements

Module: `bench.dist.tutorials.T06.Proofs.FallbackBarrierN` ([FallbackBarrierN.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierN.lean)).
Supporting modules: [FallbackBarrierNLaunch.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNLaunch.lean), [FallbackBarrierNOneRound.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNOneRound.lean), [FallbackBarrierNTwoRound.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNTwoRound.lean).

### 1. `k15CursorLaunchN_sound`

```lean
theorem k15CursorLaunchN_sound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites) :
    SoundLaunch (k15CursorLaunchN N w)
```

### 2. `k15CursorLaunchN_barrier_hb`

```lean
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
        HB (k15CursorLaunchN N w) final.history p iBefore iAfter)
```

### 3. `k15CursorLaunchN_completes`

```lean
theorem k15CursorLaunchN_completes (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final ∧
      Complete final
```

### 4. `k15TwoRoundLaunchN_sound`

```lean
theorem k15TwoRoundLaunchN_sound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) :
    SoundLaunch (k15TwoRoundLaunchN N w segs)
```

### 5. `k15TwoRoundN_barrier_hb`

```lean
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
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter)
```

### 6. `k15TwoRoundLaunchN_completes`

```lean
theorem k15TwoRoundLaunchN_completes (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final ∧
      Complete final
```

### 7. `k15RoundN_flags_within_2n` (symbolic `2N`-word extent check)

```lean
theorem k15RoundN_flags_within_2n (N : Nat) (_hN : 2 ≤ N) (epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨0, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨1, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.true
```

### 8. `k15RoundN_bank1_oob_host_n` (symbolic T06 host `N`-word OOB finding)

```lean
theorem k15RoundN_bank1_oob_host_n (N : Nat) (_hN : 2 ≤ N) (epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.false ∧
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.false
```

---

## Candidate SHA-256 fingerprints and definition closure

Computed read-only via [check_frozen_statements.py](../../scripts/check_frozen_statements.py) (`--jobs 1`) against `fork/main` `9b16413f5` on standalone temporary copies outside the repository; tracked [FrozenStatements.tsv](FrozenStatements.tsv) (`288` rows, last line `296`) and [FrozenDefinitions.tsv](FrozenDefinitions.tsv) (`4,945` rows) remain completely untouched (`check_frozen_base.py --main fork/main`: 0 changed, 0 new rows). At `9b16413f5`, the next lines of `FrozenStatements.tsv` are `297–302` (option (a), 6 rows) or `297–304` (option (b), 8 rows).

| Declaration (`VeriTile.Bench.T06.Proofs.FallbackBarrierN.*`) | Candidate SHA-256 | `#axiomsClean` | `#print_trust_assumptions` |
|---|---|---|---|
| `k15CursorLaunchN_sound` | `a970732011375a47f42fbc679e3ee362e289b0e5c59fcb2936f107dcf0198933` | standard base only | `none` |
| `k15CursorLaunchN_barrier_hb` | `d21a40957be3e08be5f0c8daeed8774b2fe39c70ef956f0df42dd7a9b5a377fe` | standard base only | `none` |
| `k15CursorLaunchN_completes` | `800a9887897d69cb3912d39ae7cf04cdb36ce0b60d0666535e807bb5e6dfa0cb` | standard base only | `none` |
| `k15TwoRoundLaunchN_sound` | `90a5a31fade37e42f8725ef92bbe115e3f454403df5359d344b081ea83c2b6b9` | standard base only | `none` |
| `k15TwoRoundN_barrier_hb` | `dbbfa0fb6bbc79a652c9e4fb0c8a0a8b2975795b4007aa34112d576896b568b6` | standard base only | `none` |
| `k15TwoRoundLaunchN_completes` | `7ecec4494f7dc679132d0d2df1bf82d72b0c770ae46d16a7eb2fbb43f9db13f5` | standard base only | `none` |
| `k15RoundN_flags_within_2n` | `d0fc311a5eec62c4d8ba61553a6e28200b21d8ec583fec2786c790eedc33d5bc` | standard base only | `none` |
| `k15RoundN_bank1_oob_host_n` | `8f5de2992f2fa095e6b32469911a1c581b79d8ccbc2f611c906052d4c8da2afb` | standard base only | `none` |

- **Standalone check result:** `[ok] 8 frozen statement(s) and 1604 definition(s) under them match their recorded fingerprints` (`--jobs 1`, 0 FAIL).
- **Comparison against tracked `FrozenDefinitions.tsv`:** 1,469 existing tracked definitions reused with identical SHA-256 digests; **0 existing definitions changed**; 135 new definitions introduced across the 8-row closure (new `FallbackBarrierN` definitions plus `Fallback`/`PointerCasts` definitions referenced by `k15RoundN_flags_within_2n` and `k15RoundN_bank1_oob_host_n`).

---

## Non-vacuous public client evidence

Public client module: [Tutorial06FallbackBarrierN.lean](../../tests/lean/dist/Tutorial06FallbackBarrierN.lean) (zero `open private`, verified by `scripts/check_test_sorry.py --compiled` and `--sources`).

- Reusable concrete witnesses: `k15N_oneRound_witness` and `k15N_twoRound_witness` (instantiating `SoundLaunch`, explicit completing runs from `k15ZeroInitN N`, terminal flag values `1` and `2` on all `2 * N` flag words across all `N` ranks, cross-rank `HB` between rank `0` and rank `N - 1`, bank-1 non-overtaking across rounds, memory-tied `SegmentAt` footprints for concrete payload segments `prePayloadSegN` / `midPayloadSegN` / `postPayloadSegN`, and the `checkedWord N` OOB vs `checkedWord (2 * N)` in-bounds checks).
- Concrete standalone instances at four rank counts:
  - **`N = 2`** (`k15N_oneRound_N2`, `k15N_twoRound_N2`) — standalone concrete instance at the signed rank count, sitting beside the unchanged signed `N = 2` rows;
  - **`N = 3`** (`k15N_oneRound_N3`, `k15N_twoRound_N3`) — odd rank count;
  - **`N = 4`** (`k15N_oneRound_N4`, `k15N_twoRound_N4`) — 4-rank intra-node;
  - **`N = 8`** (`k15N_oneRound_N8`, `k15N_twoRound_N8`) — 8-rank intra-node.
- All 10 client theorems and all 8 candidate theorems pass `#axiomsClean` (`⊆ standard base`) and have their `#print_trust_assumptions` output (`none`) pinned with `#guard_msgs` in both `FallbackBarrierN.lean` and `Tutorial06FallbackBarrierN.lean`.

---

## Proposed `FrozenWitnesses.tsv` rows (for coordinator on signing)

If signed, each candidate row is witnessed by `tests.lean.dist.Tutorial06FallbackBarrierN` (e.g. `k15N_oneRound_N4` / `k15N_twoRound_N4` or `k15N_oneRound_N8` / `k15N_twoRound_N8`, plus standalone `N = 2` and `N = 3` instances):

```tsv
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Symbolic-N single-round K15 cursor launch instantiated concretely at N = 4 (with standalone instances also at N = 2, 3, 8): SoundLaunch, complete run from k15ZeroInitN 4, all 8 flag words on all 4 ranks end at 1, cross-rank HB between rank 0 and rank 3, and bank-1 checkedWord 4 OOB vs checkedWord 8 acceptance.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 single-round instance (and N = 2, 3, 8): terminal flag value 1 across all 2*N flags on every rank and cross-rank HB from rank 0 to rank N-1 and back.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 single-round instance (and N = 2, 3, 8): explicit completing schedule and configuration from k15ZeroInitN N.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_twoRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Symbolic-N two-round sequential K15 cursor launch with concrete payload caller segments payloadSegsN 4 instantiated at N = 4 (and N = 2, 3, 8): SoundLaunch, complete run, all 2*N flags end at 2, bank-1 non-overtaking across both rounds, SegmentAt footprints, and cross-rank payload HB pre(0,0) -> mid(N-1,N-1) -> post(0,0).
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_twoRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 two-round instance (and N = 2, 3, 8): terminal flag value 2, bank-1 alternation across rounds, memory-tied SegmentAt footprints, and two-round cross-rank payload HB.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_twoRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 two-round instance (and N = 2, 3, 8): explicit completing schedule and configuration for payloadSegsN N from k15ZeroInitN N.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Concrete N = 4 single-round instance (and N = 2, 3, 8): all four flag accesses per round pass checkedWord (2 * N).
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Concrete N = 4 single-round instance (and N = 2, 3, 8): both bank-1 flag accesses fail checkedWord N while passing checkedWord (2 * N).
```

---

## Live RED mutation audit

Each headline theorem in `FallbackBarrierN.lean` and the launch definition `k15CursorLaunchN` in `FallbackBarrierNLaunch.lean` were mutated on purpose, checked with `lake env lean` (all exited `1`), and reverted cleanly:

| Mutation | Target | Exit | Observed Lean error |
|---|---|---|---|
| `L1` | `k15CursorLaunchN` in `FallbackBarrierNLaunch.lean` (drop CTA phase roster to `none`) | `1` | `FallbackBarrierNLaunch.lean:684:84: error: unsolved goals (⊢ False)` |
| `M1` | `k15CursorLaunchN_sound` (`roster := fun _ => none`) | `1` | `FallbackBarrierN.lean:39:2: error: Type mismatch` (`SoundLaunch (k15CursorLaunchN N w)` vs mutated launch) |
| `M2` | `k15CursorLaunchN_barrier_hb` (reverse `HB` direction `iBefore`/`iAfter`) | `1` | `FallbackBarrierN.lean:60:2: error: Type mismatch` |
| `M3` | `k15CursorLaunchN_completes` (negate `Complete final`) | `1` | `FallbackBarrierN.lean:70:2: error: Type mismatch` |
| `M4` | `k15TwoRoundLaunchN_sound` (`roster := fun _ => none`) | `1` | `FallbackBarrierN.lean:78:2: error: Type mismatch` (`SoundLaunch (k15TwoRoundLaunchN N w segs)` vs mutated launch) |
| `M5` | `k15TwoRoundN_barrier_hb` (reverse bank-1 round-1/round-2 non-overtaking) | `1` | `FallbackBarrierN.lean:124:2: error: Type mismatch` |
| `M6` | `k15TwoRoundLaunchN_completes` (drop `segs.Total` hypothesis) | `1` | `FallbackBarrierN.lean:136:47: error(lean.unknownIdentifier): Unknown identifier htot` |
| `M7` | `k15RoundN_flags_within_2n` (tighten bank-1 extent `2 * N` to `N`) | `1` | `FallbackBarrierN.lean:145:2: error: Type mismatch` |
| `M8` | `k15RoundN_bank1_oob_host_n` (flip bank-1 `checkedWord N` OOB `false` to `true`) | `1` | `FallbackBarrierN.lean:152:2: error: Type mismatch` |
