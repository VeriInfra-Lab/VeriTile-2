# S4.8 Option (b): Commuting Unobserved-RMW Determinism Candidate (#2381)

Status: **unsigned candidate analysis**. Nothing here is signed or entered in the target ledger; the owner decides whether any statement enters the ledger.

Companion Lean module: [`tests/lean/dist/UnobservedRMWDet.lean`](../../tests/lean/dist/UnobservedRMWDet.lean) (all 10 headline theorems `#axiomsClean` and `#guard_msgs`-pinned to `#print_trust_assumptions: none`).

## Question (#2381, scope update 7881339848)

After #54 (C3, part 2) was refuted by the fetch-add counterexample of #2335 ([`tests/lean/dist/FetchAddObservation.lean`](../../tests/lean/dist/FetchAddObservation.lean)) and the plain "results unobserved" version (`UnobservedCandidate.Claim` on `codex/54-canonical-controls`) was refuted by Codex's constant-set control (`7881051281`), scope update `7881339848` asks for the **commuting** version:

- Every atomic RMW return value is unobserved, **and** all atomic writes to the same word commute.
- The statement must exclude both #2335 (`FetchAddObservation`) and Codex's constant-set control (`BlindUpdate`), with an explicit exclusion lemma for each, plus a non-vacuity witness and a proof, refutation, or specific obstacle report.

## 1. Exact Definitions Over `VeriTile.Dist`

In [`VeriTile/Dist/Exec.lean`](../../VeriTile/Dist/Exec.lean), an agent program emits groups `.emitGroup h t k` where `k : List (Option MemCell) → P` receives the return values produced by `FireGroup`.

- **Atomic RMW (`isAtomicRMW`)**: `.access .update _ m` with `m ≠ .plain`, or `.bump b` with `b.op = .add` and `b.mode ≠ .plain`.
- **Unobserved RMW returns (`IgnoresRMW l`)**: varying the result list at `isAtomicRMW` indices leaves `k` unchanged.
- **Unobserved all returns (`IgnoresAllReturns l`)**: `k vs₁ = k vs₂` for all equal-length result lists `vs₁, vs₂` (implies `IgnoresRMW l` via `ignoresRMW_of_ignoresAllReturns`).
- **Full atomic write function (`atomicWriteFn? p x`)**: maps **every** atomic write emission to word `p` to its `MemCell → MemCell` effect:
  - `.access .update p m` with `.update f` (`m ≠ .plain`) → `some f`
  - `.access .store p m` with `.store v` (`m ≠ .plain`) → `some (fun _ => v)`
  - `.bump ⟨.word p, .add, n, m⟩` (`m ≠ .plain`) → `some (addCell n)`
  - `.bump ⟨.word p, .set, n, m⟩` (`m ≠ .plain`, including inside `CASGroup`s) → `some (fun _ => .of .nat n)`
  - `.initiate tr` with `tr.completion = some ⟨.word p, .add/.set, n, m⟩` (`m ≠ .plain`) → `some (addCell n)` / `some (fun _ => .of .nat n)`
- **Full atomic write commutativity (`CommutingAtomicWrites l`)**: for every pair of emissions `x, y` emitted by `l` and every word `p`, if `atomicWriteFn? p x = some f` and `atomicWriteFn? p y = some g`, then `∀ c : MemCell, f (g c) = g (f c)`.
- **Narrow update/add-only commutativity (`CommutingUpdateAddOnly l`, via `updateAddRmwFn?`)**: intentionally omits `.bump .set` and atomic `.access .store` only to show via `CasMutex` why the commuting premise must cover `.bump .set` and `CASGroup`s.
- **Singleton emission groups (`SingletonGroups l`)**: every `.emitGroup h t k` has `t = []` (excluding multi-event `CASGroup`s).
- **Equal final memory (`EqualFinalMemory l s`)**: any two complete runs from `l.initial s` end with `f.mem = g.mem` (`EqualFinalCells` is its projection to `f.mem.cell = g.mem.cell`).

## 2. The Named Commuting Statement (`CommutingUnobservedRMWDet`)

```lean
def CommutingUnobservedRMWDet : Prop :=
  ∀ {P : Type} (l : Launch P) (s : DistState),
    SoundLaunch l → DetRaceFree l s → IgnoresAllReturns l →
    CommutingAtomicWrites l → SingletonGroups l → EqualFinalMemory l s
```

**Choice of `SoundLaunch` vs `Safe`:** `CommutingUnobservedRMWDet` uses `SoundLaunch l` to match Codex's `UnobservedCandidate.Claim` (`tests/lean/Dist/Reduction.lean` on `codex/54-canonical-controls`). `DetRaceFree l s` already includes `DRF l s` (`VeriTile/Staging/Dist/JudgmentSpec.lean:57`), and `Fault` (missing/bad-type/out-of-bounds access or dangling pending transfer) is orthogonal to comparing `Complete` runs. Every refutation (`BlindUpdate`, `CasMutex`) and the positive witness (`BlindDiscardedAdds`) additionally prove the stronger `Safe l s` (`SoundLaunch ∧ DRF ∧ ¬ Fault`), so the controls and witness hold under both formulations.

## 3. Controls, Refutations of Weaker Versions, and Non-Vacuity Witness

| Statement / Control | Theorem | Result |
| --- | --- | --- |
| #2335 (`FetchAddObservation`) exclusion | `fetchAdd_fails_ignoresAllReturns`, `fetchAdd_fails_ignoresRMW` | Proves `¬ IgnoresAllReturns` and `¬ IgnoresRMW` (while `CommutingAtomicWrites` and `SingletonGroups` hold) |
| Codex constant-set control (`BlindUpdate`) exclusion | `BlindUpdate.not_commutingAtomicWrites` | Proves `¬ CommutingAtomicWrites` (`const 1` vs `const 2` do not commute) |
| Plain unobserved RMW (`UnobservedRMWDet`, no commutativity) | `BlindUpdate.blindUpdate_refutes`, `not_unobservedRMWDet` | **Refuted** (non-vacuous; reproduces Codex's #54 refutation: `Safe ∧ DetRaceFree ∧ IgnoresAllReturns ∧ SingletonGroups`, yet `2 ≠ 1`) |
| #53 (`AtomicSetRuns`) control | `atomicSet_control` | Satisfies `IgnoresRMW`, `IgnoresAllReturns`, `SingletonGroups`, `DRF`; fails `DetRaceFree` |
| Narrow update/add-only commutation (`BlindUpdateAddOnlyDet`) | `CasMutex.casMutex_refutes`, `not_blindUpdateAddOnlyDet`, `CasMutex.not_commutingAtomicWrites` | **Refuted** via `CASGroup [wait eq 0, set 1]` + `set 0` (`data = 2 ≠ 1`); proves `CasMutex` falls outside the full `CommutingAtomicWrites` (`set 1` vs `set 0` do not commute) and outside `SingletonGroups` |
| Positive non-vacuity witness for `CommutingUnobservedRMWDet` (`BlindDiscardedAdds`) | `BlindDiscardedAdds.witness` | Proves `SoundLaunch`, `Safe`, `DetRaceFree`, `IgnoresRMW`, `IgnoresAllReturns`, `CommutingAtomicWrites`, `SingletonGroups`, `Completes`, `EqualFinalMemory` (`counter = 3`), and two genuine commuting RMWs (`addCell 1`, `addCell 2`) |

## 4. Specific Lemma-Level Obstacle Analysis for `CommutingUnobservedRMWDet`

Proving `CommutingUnobservedRMWDet` in full generality over `VeriTile.Dist` is **open**. Inspecting the existing commutation libraries shows exactly what is covered and which specific lemmas are missing:

1. **What existing `StepComm*` lemmas cover (and where they stop):**
   - `VeriTile.Dist.step_comm_canonical_reachable` ([`VeriTile/Staging/Dist/StepComm.lean:534`](../../VeriTile/Staging/Dist/StepComm.lean)) commutes two agent steps.
   - `VeriTile.Dist.comm_agent_delivery`, `comm_delivery_agent`, `comm_delivery_delivery`, `step_comm_choices`, and `step_diamond_choices` ([`VeriTile/Staging/Dist/StepCommDelivery.lean:400,490,603,1003,1028`](../../VeriTile/Staging/Dist/StepCommDelivery.lean); test client [`tests/lean/dist/StepCommDelivery.lean`](../../tests/lean/dist/StepCommDelivery.lean)) extend single-step commutation and diamond persistence to transfer deliveries.
   - `VeriTile.Dist.step_comm_sim` and `StepCommSim.match_run` / `sim_run` ([`VeriTile/Staging/Dist/StepCommSim.lean:270,309,697`](../../VeriTile/Staging/Dist/StepCommSim.lean); test client [`tests/lean/dist/StepCommSim.lean`](../../tests/lean/dist/StepCommSim.lean)) rotate delivery tickets via `StepCommSim.rotate` (`StepCommSim.lean:18`) and preserve `InFlight`, `count?`, `PendingFence`, and `Complete` (`sim_complete`, `StepCommSim.lean:316`).
   - **Exact failure point:** every one of these theorems requires `Independent ra rb` ([`VeriTile/Staging/Dist/JudgmentSpec.lean:67`](../../VeriTile/Staging/Dist/JudgmentSpec.lean)), which demands **disjoint writes** (`Disjoint ra.writes (rb.reads ∪ rb.writes)`) and **disjoint counters** (`Disjoint ra.counters rb.counters`). Two commuting discarded word-adds on the same word `p` (as in `BlindDiscardedAdds`) both place `p ∈ writes` and `.word p ∈ counters` (`Reserves`, `JudgmentSpec.lean:72-86`), so `Independent ra rb` is false. Likewise, `StepCommDelivery.bumpMem_set` (`StepCommDelivery.lean:807`) only handles `b.op = .set`, and `StepCommSim.count_swapped` (`StepCommSim.lean:589`) relies on `StepCommSim.skip` (`c ∉ ra.counters`) rather than commutativity of `SignalOp.apply`.
2. **Missing lemma 1 — same-word commuting-RMW swap & `Aligned` generalization:**
   - Needed: a swap lemma `comm_commuting_rmw` (for agent/agent, agent/delivery-completion, and delivery-completion/delivery-completion pairs targeting the same word `p` with `CommutingAtomicWrites` and `IgnoresAllReturns`) showing that `mem.cell p` is preserved by `f (g c) = g (f c)` and `count? init (.word p)` is preserved by `add_comm` on `Counter.value`.
   - For `.discardedAddAt p` pairs, no `SyncEdge` connects the two adds, so `StepCommSim.Aligned` only needs `count_swapped` generalized from disjoint counters to commuting bumps. For non-discarded `.acqRel` commuting `.update` pairs, swapping reverses the `ReadsFrom` / `SyncEdge` between them in `history`, so suffix simulation also requires generalizing `StepCommSim.Aligned` (`StepCommSim.lean:55`) to a relation preserved under reversing `ReadsFrom` between commuting updates.
3. **Missing lemma 2 — `wait` on a commuted word IS an observation boundary:**
   - Even under `IgnoresAllReturns`, `Fire.wait` observes intermediate counts of a commuted word `p` through **enabledness/blocking** rather than its return value.
   - Moving `add p 1` right past `wait p .ge 1` can disable the wait (`0 < 1`), breaking diamond persistence (`StepCommDelivery.persist_aa`, `StepCommDelivery.lean:841`); moving `add p 2` left past `wait p .eq 1` disables the wait (`2 ≠ 1`), turning a completing schedule into deadlock and breaking `StepCommSim.sim_complete` (`StepCommSim.lean:316`).
   - Consequently, a general normalization proof must either **(a)** add a premise forbidding `wait` on words targeted by multiple concurrent commuting writes, or **(b)** restrict such waits to monotone thresholds (`.ge` / `.gt`) under `CountMonotone` (C2, [`VeriTile/Dist/WaitMonotone.lean`](../../VeriTile/Dist/WaitMonotone.lean)) and prove a one-directional left-mover lemma (shifting `add` left past `wait`, never right past `wait`).
4. **Missing lemma 3 — canonical `CellWrites` and global normalization measure (`NormalizesTo`):**
   - `StepComm.lean`, `StepCommDelivery.lean`, and `StepCommSim.lean` all require canonical cell writes (`∀ s p v, l.cells.put s p v = s.putCell p v`), because [`tests/lean/dist/StepCommAbstractWriter.lean`](../../tests/lean/dist/StepCommAbstractWriter.lean) refutes C1 for abstract `CellWrites`; `CommutingUnobservedRMWDet` would need that canonical-writer hypothesis if proved via `StepComm*`.
   - Finally, `VeriTile.Dist.detRaceFree_complete_eq_canonical` (`JudgmentSpec.lean:165`) requires `NormalizesTo` (`normalize_of_decreasing_swap`, `JudgmentSpec.lean:141`), i.e., a well-founded decreasing swap measure from every complete schedule to a canonical schedule. Constructing such a global measure over the extended swap relation (independent steps + same-word commuting RMWs + left-moving adds past monotone waits) remains open.
