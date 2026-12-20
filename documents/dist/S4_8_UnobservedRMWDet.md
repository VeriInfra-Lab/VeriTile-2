# S4.8 Option (b): Determinism for Launches Whose Atomic RMW Results Are Unobserved (#2381)

Status: **unsigned candidate analysis**. Nothing here is signed or entered in the target ledger; the owner decides whether any statement enters the ledger.

Companion Lean module: [`tests/lean/dist/UnobservedRMWDet.lean`](../../tests/lean/dist/UnobservedRMWDet.lean) (all headline theorems `#axiomsClean` and `#guard_msgs`-pinned to `#print_trust_assumptions: none`).

## Question

After #54 (C3, part 2) was refuted by the fetch-add counterexample of #2335 ([`tests/lean/dist/FetchAddObservation.lean`](../../tests/lean/dist/FetchAddObservation.lean)), Issue #2381 asks whether a true, non-vacuous replacement determinism statement holds over the existing `VeriTile.Dist` semantics when **atomic RMW return values are unobserved** ("no thread reads the return value of any atomic, so every atomic acts as a blind commutative update").

## 1. Exact Definitions Over `VeriTile.Dist`

In [`VeriTile/Dist/Exec.lean`](../../VeriTile/Dist/Exec.lean), an agent program emits groups `.emitGroup h t k` where `k : List (Option MemCell) → P` receives the return values produced by `FireGroup`.

- **Atomic RMW (`isAtomicRMW`)**: an emission whose event is `.access .update _ m` with `m ≠ .plain` (`Mode.atomic _ _` or `Mode.shmem _`), or `.bump b` with `b.op = .add` and `b.mode ≠ .plain`.
- **Unobserved RMW return values (`IgnoresRMW l`)**: for every emitted group `h :: t` with continuation `k`, varying the return list at atomic-RMW indices leaves `k` unchanged.
- **Unobserved all return values (`IgnoresAllReturns l`)**: stronger predicate requiring `k vs₁ = k vs₂` for all equal-length return lists `vs₁, vs₂`.
- **Pairwise-commuting atomic RMWs (`CommutingRMWs l`)**: for any two atomic RMWs emitted by `l` to the same word `p` (via `.access .update` or `.bump ⟨.word p, .add, n, m⟩`), their cell-update functions `f, g : MemCell → MemCell` commute pointwise (`∀ c, f (g c) = g (f c)`).
- **Singleton emission groups (`SingletonGroups l`)**: every `.emitGroup h t k` has `t = []` (excluding multi-event `CASGroup`s).
- **Equal final memory**: `EqualFinalMemory l s` (`f.mem = g.mem`, matching the original C3 candidate) and the weaker physical-cell equality `EqualFinalCells l s` (`f.mem.cell = g.mem.cell`).

We analyze three progressively stronger candidates:

1. **`UnobservedRMWDet`**: `Safe l s → DetRaceFree l s → IgnoresRMW l → EqualFinalMemory l s`.
2. **`BlindCommutativeRMWDet`**: `Safe l s → DetRaceFree l s → IgnoresAllReturns l → CommutingRMWs l → EqualFinalMemory l s`.
3. **`SingletonBlindCommutativeRMWDet`**: `Safe l s → DetRaceFree l s → IgnoresAllReturns l → CommutingRMWs l → SingletonGroups l → EqualFinalMemory l s`.

## 2. Summary of Kernel-Checked Results

| Launch | `Safe` | `DetRaceFree` | `IgnoresRMW` | `IgnoresAllReturns` | `CommutingRMWs` | `SingletonGroups` | Final Memory | Theorem |
|---|---|---|---|---|---|---|---|---|
| #2335 (`FetchAddObservation`) | yes | yes | **no** | **no** | yes | yes | differs (`0` vs `1`) | `fetchAdd_fails_ignoresRMW` |
| #53 (`AtomicSetRuns`) | DRF only | **no** | yes | yes | (opaque private event) | yes | differs (`2` vs `1`) | `atomicSet_control` |
| `BlindUpdate` | yes | yes | yes | yes | **no** | yes | **differs (`2` vs `1`)** | `BlindUpdate.blindUpdate_refutes`, `not_unobservedRMWDet` |
| `CasMutex` | yes | yes | yes | yes | yes | **no** | **differs (`2` vs `1`)** | `CasMutex.casMutex_refutes`, `not_blindCommutativeRMWDet` |
| `BlindDiscardedAdds` | yes | yes | yes | yes | yes | yes | **equal (`3` on all complete runs)** | `BlindDiscardedAdds.witness` |

## 3. Why Candidates 1 and 2 Are Refuted, and the Obstacle for Candidate 3

1. **Candidate 1 (`UnobservedRMWDet`) is non-vacuous and FALSE (`not_unobservedRMWDet`)**:
   Ignoring the return value of an atomic RMW does **not** make its memory update commutative. In `BlindUpdate`, two CTAs each emit a single `.access .update word (.atomic .sys .acqRel)` with constant update function `fun _ => .of .nat 1` vs `fun _ => .of .nat 2` and constant continuation `fun _ => true`. Every reachable pair of updates is ordered by `ReadsFrom` + `SyncEdge` in whichever direction the schedule ran them, so `Safe`, `DetRaceFree`, `IgnoresAllReturns`, `SingletonGroups`, and `Completes` all hold, yet `first ++ second` leaves `2` and `second ++ first` leaves `1` (`f.mem.cell ≠ g.mem.cell`).

2. **Candidate 2 (`BlindCommutativeRMWDet`) is non-vacuous and STILL FALSE (`not_blindCommutativeRMWDet`)**:
   Even when every continuation ignores **all** return values (`IgnoresAllReturns`) and every `.update`/`.add` atomic RMW commutes (`CommutingRMWs`), `SoundLaunch` permits multi-event `CASGroup`s (`wait (.word lock) .eq 0 (.atomic .sys .acquire)` paired with `bump ⟨.word lock, .set, 1, .atomic .sys .relaxed⟩`). In `CasMutex`, two CTAs contend for a shared lock using `CASGroup`, execute plain stores `data := 1` vs `data := 2` in the critical section, and release the lock with `.set 0 (.atomic .sys .release)`. Blocked acquisition satisfies `BlockedGroup` (so `Safe` holds), and every pair of issued events across both CTAs is totally ordered by `HB` along the lock release-to-acquire handoff (so `DetRaceFree` holds). Yet `first ++ second` leaves `data = 2` and `second ++ first` leaves `data = 1` (`f.mem.cell ≠ g.mem.cell`). Thus a `CASGroup` acts as a blocking, non-commutative atomic RMW whose control-flow blocking breaks determinism without reading any return value.

3. **Candidate 3 (`SingletonBlindCommutativeRMWDet`) is non-vacuous (`BlindDiscardedAdds.witness`); general proof obstacle**:
   Excluding `CASGroup` via `SingletonGroups` eliminates both `BlindUpdate` and `CasMutex`. `BlindDiscardedAdds` witnesses non-vacuity of all five premises simultaneously (`Safe`, `DetRaceFree`, `IgnoresAllReturns`, `CommutingRMWs`, `SingletonGroups`) with two distinct executed commuting atomic RMWs (`add 1` and `add 2` with `.discardAddResult`), and satisfies `EqualFinalMemory` on every complete run (`counter = 3`). Proving `SingletonBlindCommutativeRMWDet` in general remains blocked on the S4.7 schedule-normalization / `StepComm` suffix-simulation machinery (commuting adjacent steps across discarded-add pairs, delivery-ticket renamings, and reads-from updates).
