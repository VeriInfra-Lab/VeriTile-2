# K-M.20 (#285): Multi-Rank Equivalence — Triton-Distributed D2 ≡ TileScale `all_to_all_vdev_2d_offset`

This directory proves multi-rank distributed equivalence between the Triton-distributed D2 kernel (`d2Launch P (perThreadComp T hT P) reach w` from `#184` / `#1812`) and the TileScale `all_to_all_vdev_2d_offset` kernel (`tsLaunch P w` from `#284` / `#285`), using both the signed V0.1 `DistEquiv` judgment ([VeriTile/Equiv/Judgment.lean](../../../VeriTile/Equiv/Judgment.lean)) and the V2.2 `DistCrossFrontendEquiv` judgment ([VeriTile/Equiv/CrossFrontendSegments.lean](../../../VeriTile/Equiv/CrossFrontendSegments.lean)).

## Module Inventory

| Module | Role |
| --- | --- |
| [Equiv.lean](Equiv.lean) | Symbolic multi-rank equivalence (`tritonDist_tileScale_agree_on_shared`, `tritonDist_tileScale_both_safe_and_complete`, `tritonDist_tileScale_distEquiv_general`, `tritonDist_tileScale_distEquiv`, `tritonDist_tileScale_distEquiv_allToAllV`, `tritonDist_tileScale_distCrossFrontendEquiv`) for arbitrary `W`, `T ≥ W`, valid `Params W`, `reach : ShmemReach`, `w : CellWrites`, and every `JointPre P init`. |
| [Negative.lean](Negative.lean) | Three negative equivalence controls refuting both `DistEquiv` and `DistCrossFrontendEquiv`: (1) `skipGridWait0Cfg` (reading `local_split_offset` before `grid_barrier[0]` wait), (2) `skipMetaWaitCfg` (reading `out_splits` before `meta_flags` wait), and (3) `fixtureParamsMisrouted` (a `Safe`, `DRF`, `Completes` TileScale launch with flipped `rankInRow`). |
| [Check.lean](Check.lean) | Zero-binder concrete witnesses: 2-rank asymmetric positive witness (`twoRank_equiv_witness`), 3-rank `W = 3, T = 4, E = 2` positive witness (`threeRank_equiv_witness`), and all three negative equivalence controls (`negative_equiv_witnesses`). |

## Shared Observable Surface vs. Private Synchronization Regions

Under `JointPre P init := D2Pre P init ∧ TSFlagsZero W init`, every complete run of Triton-distributed D2 and every complete run of TileScale D2 agree cell-for-cell on every address in `SharedCell P`:

- **Declared shared outputs (`sharedOutputAddrs P`):**
  1. Every delivered receive row `recvCell d (P.localOff d k + i)` for `d : Fin W`, `k < P.nsplits`, `i < P.route.outSplits P.inSplits d k` (matching the signed S7 `AllToAllV (P.route.layout ... e)` tensors for every decoding `dec` and expert `e < P.E`),
  2. `outSplitsCell d k` (`out_splits`),
  3. Post-`cw` `srcOffCell d k` (`source_offset`, overwritten with `localOff d k`),
  4. `localOffCell d k` (`local_split_offset`).
- **Shared frame cells:** Every cell `q` with `¬ WrittenCell P q ∧ ¬ TSTouched P q` (including `in_splits`, `in_offset`, `send_data`, and any unrelated memory) is preserved identically to `init.cell q` by both launches.
- **Private synchronization / scratch regions excluded from the shared observation:**
  - Triton-distributed D2 private state: `signal_pad`, `partial_sum`, and non-global CTA 0 spaces (`shared`/`simt_region_handoff`, `fragment`, `local`, `barrier`, `tmem`), plus NVSHMEM/rendezvous counter state.
  - TileScale D2 private state: `meta_flags`, `comp_flags`, and `grid_barrier`.

## Negative Controls

All three controls are proved in [Negative.lean](Negative.lean) against `d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w` on `fixtureInit` (`W = 2, E = 2`) for arbitrary `T ≥ 2`, `reach : ShmemReach`, and `w : CellWrites`:

1. **`skipGridWait0Cfg` (`skipGridWait0_not_distEquiv`, `skipGridWait0_not_distCrossFrontendEquiv`):** Reading `local_split_offset` before `grid_barrier[0]` wait admits a complete run with `recv_data[0, 1] = 0`, whereas every complete Triton-distributed D2 run produces `11`.
2. **`skipMetaWaitCfg` (`skipMetaWait_not_distEquiv`, `skipMetaWait_not_distCrossFrontendEquiv`):** Reading `out_splits` before `meta_flags` wait admits a complete run with `recv_data[0, 2] = 0`, whereas every complete Triton-distributed D2 run produces `20`.
3. **Safe/DRF misrouted TileScale launch (`misrouted_tileScale_safe_and_completes`, `misrouted_not_distEquiv`, `misrouted_not_distCrossFrontendEquiv`):** `tsLaunch fixtureParamsMisrouted w` (`rankInRow = true`) is `Safe`, `DRF`, `Completes`, and `CanCompleteFromEveryPrefix` on `fixtureInit`, yet fails both `DistEquiv` and `DistCrossFrontendEquiv` (even with the identical declared output list `sharedOutputAddrs fixtureParams`) because every complete misrouted run writes `out_splits[0, 2] = 0`, whereas every complete Triton-distributed D2 run writes `1`.

## Adequacy Boundary & Trust Assumptions

- **Adequacy-by-construction boundary:** Matching [VeriTile/Equiv/CrossFrontend.lean](../../../VeriTile/Equiv/CrossFrontend.lean), `tritonDistD2Frontend` / `tritonDistD2Projection` and `tileScaleD2Frontend` / `tileScaleD2Projection` define each frontend's `complete` relation directly through its lowered S4 launch (`d2Launch` and `tsLaunchCfg`, respectively). `tritonDist_tileScale_distCrossFrontendEquiv` therefore establishes cross-frontend equivalence of the two lowered S4 launches over `sharedOutputAddrs P`; it does not introduce an independent Python/TIR operational semantics or end-to-end compiler refinement from unabstracted Python source.
- **Trust assumptions:** Every theorem in [Equiv.lean](Equiv.lean), [Negative.lean](Negative.lean), and [Check.lean](Check.lean) is `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and pinned via `#guard_msgs in #print_trust_assumptions` reporting:
  ```text
  none
  ```
- **Scope limits:** Inherits the shared D2/TileScale modeling scope (`MAJOR_ALIGN ≤ 1`, `has_input_off = true`, `num_pid = 2` CTAs per rank, single call from cleared flags under `JointPre`, row-level token cells, no GPU execution claim), including the **DL-31 / A14** boundary on the TileScale side (hand-written CTA-level transcription collapsing thread-strided exchange, `if tx == peer:` + `T.sync_threads()`, and `if tx == 0:` grid barrier into one agent per CTA).
