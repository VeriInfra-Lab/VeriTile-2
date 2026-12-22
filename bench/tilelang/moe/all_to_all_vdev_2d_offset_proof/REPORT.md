# K-M.20 (#285): TileScale `all_to_all_vdev_2d_offset` — Universal S4 + S7 Correctness Proof

This directory proves universal distributed correctness (S4 `Safe`, `SoundLaunch`, `DRF`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, closed-form universal step bound, and output uniqueness) of the TileScale `all_to_all_vdev_2d_offset` kernel (`#284`, [bench/tilelang/moe/all_to_all_vdev_2d_offset/](../all_to_all_vdev_2d_offset/REPORT.md)) against the D2 variable-length 2D-offset all-to-all specification and signed S7 `AllToAllV`, together with the required negative controls demonstrating that reading an offset table before its synchronizing wait fails.

## Module Inventory

| Module | Role |
| --- | --- |
| [Model.lean](Model.lean) | Symbolic S4 launch `tsLaunch P w` (`tsLaunchCfg P normalCfg w`) for arbitrary rank count `W`, valid `Params W`, and `CellWrites`; parameterized by `TSSyncConfig` (`metaWait`, `gridWait0`); correspondence theorem `tsStepNext_matches_284_lowerings` linking every communication primitive to `#284`'s `Kernels.lean`; `tsLaunch_sound` (`SoundLaunch`). |
| [Invariant.lean](Invariant.lean) | Reachable-state ghost-phase invariant `InvAt` / `RunInv`, per-phase ownership predicates, happens-before tag classification (`AccessTag`), and closed-form remaining-step measure `totalRem` / `tsStepBound`. |
| [Step.lean](Step.lean) | Step preservation (`InvAt.step`, `InvAt.of_run`, `RunInv.of_run`) and universal closed-form step bound `ts_step_bound` (`sched.length ≤ tsStepBound P`). |
| [Correctness.lean](Correctness.lean) | Universal S4 + S7 correctness: `ts_drf`, `ts_noFault`, `ts_safe`, `ts_canComplete`, `ts_completes`, `ts_post`, `ts_implementsAll`, `ts_unique_outputs`, and bundled `ts_correct`. |
| [Negative.lean](Negative.lean) | Concrete 2-rank × 2-expert asymmetric fixture (`fixtureParams`, `fixtureInit`), verified kernel-reducible step simulator (`simExec_sound`), and both offset-read-before-wait negative controls (`skipGridWait0Cfg` and `skipMetaWaitCfg`). |
| [Check.lean](Check.lean) | Zero-binder concrete witnesses (2-rank asymmetric positive witness, 3-rank `W = 3, E = 2` positive witness, and both offset-read-before-wait negative witnesses) backed by physical `DistState.putCell` (`distCellWrites`). |

## Main Universal Theorems

All theorems below hold symbolically for arbitrary rank count `W : Nat`, arbitrary `P : Params W`, arbitrary `w : CellWrites`, and every initial state satisfying `TSPre P init` (all `in_splits` and `in_offset` tables match `P`; `meta_flags`, `comp_flags`, and `grid_barrier` start at `0`), with `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and `#print_trust_assumptions: none`:

- **`tsStepNext_matches_284_lowerings`** ([Model.lean](Model.lean)): Links every communication and synchronization emission of `tsStepNext` (`exStoreSplit`, `exStoreOff`, `metaRel`, `metaWait`, `gridArr0`, `gridWait0`, `gridArr1`, `gridWait1`, `compRel`, `compWait`, `pullRowLoad`, `pullRowStore`) directly to the lowered TileScale `T.st` (`"gpu"`/`"weak"` and `"sys"`/`"release"`), `T.wait_eq` (`"sys"`/`"acquire"` and `"gpu"`/`"acquire"`), `T.atom_add` (`"gpu"`/`"release"`), and `T.get_block` events proved in `#284` ([Kernels.lean](../all_to_all_vdev_2d_offset/Kernels.lean)).
- **`tsLaunch_sound`** ([Model.lean](Model.lean)): `SoundLaunch (tsLaunch P w)`.
- **`ts_step_bound`** ([Step.lean](Step.lean)): Every reachable schedule `sched` satisfies `sched.length ≤ tsStepBound P`.
- **`ts_drf`** ([Correctness.lean](Correctness.lean)): `DRF (tsLaunch P w) init` using only same-CTA program order and CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom` on `meta_flags` (`sys` release/acquire), `grid_barrier[0]` / `grid_barrier[1]` (`gpu` release/acquire), and `comp_flags` (`sys` release/acquire) — zero `CountingEdge`s.
- **`ts_noFault`**, **`ts_safe`** ([Correctness.lean](Correctness.lean)): Absence of `Fault` on every reachable configuration and full `Safe (tsLaunch P w) init`.
- **`ts_canComplete`**, **`ts_completes`** ([Correctness.lean](Correctness.lean)): Every finite reachable prefix extends to a complete, race-free run (`CanCompleteFromEveryPrefix` and `Completes`).
- **`ts_post`**, **`ts_implementsAll`** ([Correctness.lean](Correctness.lean)): Every complete run satisfies `TSPost P init final`:
  1. Exact payload delivery `Delivered P init final.mem`,
  2. Signed S7 `AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)` for every decoding `dec` and every expert `e < P.E`,
  3. Exact metadata tables across all ranks `d : Fin W` and tasks `k < P.nsplits`: `out_splits[d, k] = outSplits d k`, post-`cw` `source_offset[d, k] = localOff d k`, and `local_split_offset[d, k] = localOff d k`,
  4. Terminal sync flags (`meta_flags = 1`, `comp_flags = 1`, `grid_barrier = 2`),
  5. Frame preservation (`final.mem.cell q = init.cell q` for every `q` with `¬ TSTouched P q`).
- **`ts_unique_outputs`**, **`ts_correct`** ([Correctness.lean](Correctness.lean)): Every two complete runs agree cell-for-cell on all delivered `recv_data` rows, all metadata tables, and all frame cells.

## Required Negative Controls ("An Offset Table Read Before Its Wait Fails")

Both failure modes are proved for arbitrary `w : CellWrites` on the concrete 2-rank × 2-expert asymmetric fixture (`fixtureParams` with `rankInRow = false`, `inSplits 0 = [1, 0, 1, 1]`, `inSplits 1 = [1, 1, 0, 0]`, `send_data[0] = [10, 11, 12]`, `send_data[1] = [20, 21]`):

1. **Same-rank grid wait omitted (`skipGridWait0Cfg` — CTA 1 reads `local_split_offset` before `grid_barrier[0]` wait):**
   - `skipGridWait0_dataRace` / `skipGridWait0_not_drf` / `skipGridWait0_not_safe`: Reachable prefix exhibits a `DataRace` on `localOffCell 0 1` between CTA `(0, 0)`'s plain scan store and CTA `(0, 1)`'s plain pull load.
   - `skipGridWait0_stale_wrong_output` / `skipGridWait0_not_implementsAll`: Reachable **complete** run where CTA `(0, 1)` reads stale `local_split_offset[0, 1] = 0` and writes `11` to `recv_data[0, 0]` (later overwritten by CTA 0 with `10`), leaving `recv_data[0, 1] = 0 ≠ 11`, refuting `Delivered`, signed S7 `AllToAllV`, `TSPost`, and `ImplementsAll`.

2. **Cross-rank metadata wait omitted (`skipMetaWaitCfg` — CTA 0 reads `out_splits` before `meta_flags` wait):**
   - `skipMetaWait_dataRace` / `skipMetaWait_not_drf` / `skipMetaWait_not_safe`: Reachable prefix exhibits a cross-rank `DataRace` on `outSplitsCell 0 2` between CTA `(1, 0)`'s plain exchange store and CTA `(0, 0)`'s plain scan load.
   - `skipMetaWait_stale_wrong_output` / `skipMetaWait_not_implementsAll`: Reachable **complete** run where CTA `(0, 0)` reads stale `out_splits[0, 2] = 0` before rank 1 publishes its split table, skipping rank 1's row `send_data[1, 0] = 20`, leaving `recv_data[0, 2] = 0 ≠ 20`, refuting `Delivered`, signed S7 `AllToAllV`, `TSPost`, and `ImplementsAll`.

## Trust Assumptions & Honest Scope Limits

- **Trust assumptions:** Every theorem in this library is `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and pinned with `#guard_msgs in #print_trust_assumptions` reporting `none`.
- **Scope limits:**
  1. **Abstract model / hand-written CTA-level transcription (DL-31, A14):** `tsLaunch P w` is a hand-written CTA-level S4 launch (one agent per CTA `(r, pid)`) whose emitted events are linked to `#284`'s lowered primitives by `tsStepNext_matches_284_lowerings`. Although `#print_trust_assumptions` reports `none` on the hand model itself, representing the authored TileScale source ([all_to_all_vdev_2d_offset.py](../all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py)) rests on **DL-31** (hand-written transcription; `#1606` TileScale front-end admission landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented) and **A14** (collapsing the authored source's thread-strided exchange `idx = step * threads + tx`, per-peer `if tx == peer:` signal/wait guarded by `T.sync_threads()`, and `if tx == 0:` grid barrier into a single CTA agent per `(r, pid)`).
  2. **Authored port, not upstream / not GPU-run:** Models the authored TileScale D2 port at API pin `71e71457` ([all_to_all_vdev_2d_offset.py](../all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py)), not an upstream TileScale file and not a GPU run.
  3. **Parameter and arithmetic scope:** Covers `MAJOR_ALIGN ≤ 1` (flat exclusive scan), `has_input_off = true`, `num_pid = 2` CTAs per rank, single-call execution from zeroed synchronization flags (`TSFlagsZero`), and row-level token cells (no byte-stride overflow or floating-point rounding claim).
