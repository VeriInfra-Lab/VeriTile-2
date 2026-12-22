# K-M.21 (#286): Inter-Node Equivalence — Triton-Distributed D3 ≡ TileScale `all_to_all_vdev_2d_offset_inter_node`

This directory proves inter-node distributed equivalence between the Triton-distributed D3 single-call kernel (`owner-signed D3 rows 315–318 (`d3Lowered_R1_safe_onModel` … `d3Lowered_R4_canComplete_onModel` over `sourceExactSingleLaunch`, carrying `D3HostLaunch2x2` and `Assumption.d3_signal_wait_acquire` A23) reach p w` from [bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/](../../dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md), imported read-only) and the project-authored TileScale `all_to_all_vdev_2d_offset_inter_node` kernel (`tsLaunch hasInputOff p w` from [bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/](../../tilelang/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md)), using both the signed V0.1 `DistEquiv` judgment ([VeriTile/Equiv/Judgment.lean](../../../VeriTile/Equiv/Judgment.lean)) and the V2.2 `DistCrossFrontendEquiv` judgment ([VeriTile/Equiv/CrossFrontendSegments.lean](../../../VeriTile/Equiv/CrossFrontendSegments.lean)).

## Module Inventory

| Module | Role |
| --- | --- |
| [Equiv.lean](Equiv.lean) | Symbolic inter-node equivalence (`tritonDist_tileScale_agree_on_shared`, `tritonDist_tileScale_both_safe_and_complete`, `tritonDist_tileScale_distEquiv_general`, `tritonDist_tileScale_distEquiv`, `tritonDist_tileScale_distEquiv_allToAllV`, `tritonDist_tileScale_distCrossFrontendEquiv`) covering **both** `hasInputOff = false` and `hasInputOff = true`, arbitrary `p : Params` (`p.FitsRelay`, `0 < p.H`), arbitrary D3 `reach : ShmemReach` (`.ownRank` and `.global`), arbitrary `w : CellWrites`, and every `JointPre hasInputOff p init`. |
| [Negative.lean](Negative.lean) | Four negative equivalence controls refuting both `DistEquiv` and `DistCrossFrontendEquiv` against Triton-distributed D3: (1) `skipMetaWaitCfg`, (2) `skipFwdWaitCfg`, (3) `skipGridWait1Cfg`, and (4) safe/DRF misrouted `fixtureParamsWrongH` (`H = 1` vs D3 `H = 2`). |
| [Check.lean](Check.lean) | Zero-binder concrete witnesses covering both `hasInputOff = false` (`fixtureInitZeroInOff`) and `hasInputOff = true` (`fixtureInit`) at both D3 `reach = .ownRank` and `reach = .global`, plus all four negative equivalence controls backed by `distCellWrites`. |

## Shared Observable Surface vs. Private Synchronization Regions

Under `JointPre hasInputOff p init` (D3 `ValidInit p init` + TileScale `in_offsets` precondition when `hasInputOff = true` + `TSFlagsZero init`), every complete run of Triton-distributed D3 and every complete run of TileScale agree cell-for-cell on every address in `SharedCell hasInputOff p`:

- **Declared shared outputs (`sharedOutputAddrs p`):**
  1. Every routed `output` cell `p.outputDataCell s d k` (`s d : Fin 4`, `k < p.count s d * p.H`), matching the signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)` tensor (`tritonDist_tileScale_distEquiv_allToAllV`),
  2. Every output metadata cell `outSplitsCell d s` (`out_splits`) and `outOffCell d s` (`out_offsets`),
  3. Every received metadata cell `exactRecvSplitsCell 0 d s` and `exactRecvOffsetsCell 0 d s` (`recv_splits_offsets`),
  4. Every relay and forward staging cell `p.relayDataCell 0 s d k` (`transfer_buffer`) and `p.recvDataCell 0 s d k` (`fwd_buffer`).
- **Shared frame cells:** Every cell `q` with `¬ ExactWrittenCell 1 p q ∧ ¬ TSTouched hasInputOff p q` (including `in_splits`, `input`, and unrelated memory) is preserved identically to `init.cell q` by both launches.
- **Private synchronization / scratch regions excluded from the shared observation:**
  - Triton-distributed D3 private state: NVSHMEM signal pads, intra-node barrier buffers, and D3-private scratch metadata.
  - TileScale private state: `ts_meta_flags`, `ts_relay_flags`, `ts_fwd_flags`, `ts_comp_flags`, `ts_grid_flags`, `per_node_offsets`, `ts_relay_splits`, `ts_relay_offsets`, and (when `hasInputOff = false`) computed `in_offsets`.

## Negative Controls

All four controls are proved in [Negative.lean](Negative.lean) against `sourceExactSingleLaunch reach ... w` for arbitrary `reach : ShmemReach` and arbitrary `w : CellWrites`:

1. **`skipMetaWaitCfg` (`skipMetaWait_not_distEquiv`, `skipMetaWait_not_distCrossFrontendEquiv`):** Reading `recv_splits_offsets` before `meta_flags` wait admits a complete run with `output[0, 1] = 0`, whereas every complete Triton-distributed D3 run produces `30`.
2. **`skipFwdWaitCfg` (`skipFwdWait_not_distEquiv`, `skipFwdWait_not_distCrossFrontendEquiv`):** Pulling from `fwd_buffer` before `fwd_flags` wait admits a complete run with `output[3, 0] = 0`, whereas every complete Triton-distributed D3 run produces `14`.
3. **`skipGridWait1Cfg` (`skipGridWait1_not_distEquiv`, `skipGridWait1_not_distCrossFrontendEquiv`):** Pulling before the intra-rank GR2 barrier admits a complete run with `output[0, 0] = 0`, whereas every complete Triton-distributed D3 run produces `20`.
4. **Safe/DRF misrouted TileScale launch (`misrouted_tileScale_safe_and_completes`, `misrouted_not_distEquiv`, `misrouted_not_distCrossFrontendEquiv`):** `tsLaunch false fixtureParamsWrongH w` (`H = 1`) is `Safe`, `DRF`, `Completes`, and `CanCompleteFromEveryPrefix` on `fixtureInit`, yet fails both `DistEquiv` and `DistCrossFrontendEquiv` (even with the identical declared output list `sharedOutputAddrs fixtureParams`) because every complete misrouted run writes `output[0, 1] = 30`, whereas every complete Triton-distributed D3 run (`H = 2`) writes `11`.

## Adequacy Boundary, Trust Assumptions & Honest Scope Limits

- **Adequacy-by-construction boundary:** Matching [VeriTile/Equiv/CrossFrontend.lean](../../../VeriTile/Equiv/CrossFrontend.lean) and [bench/equiv/moe_vdev_2d_offset/REPORT.md](../moe_vdev_2d_offset/REPORT.md), `tritonDistD3Frontend` / `tritonDistD3Projection` and `tileScaleD3Frontend` / `tileScaleD3Projection` define each frontend's `complete` relation directly through its lowered S4 launch (`sourceExactSingleLaunch` and `tsLaunchCfg`, respectively). `tritonDist_tileScale_distCrossFrontendEquiv` establishes cross-frontend equivalence of the two lowered S4 launches over `sharedOutputAddrs p`; it does not introduce an independent Python/TIR operational semantics or compiler refinement from unabstracted Python source.
- **Trust assumptions:** Every theorem in [Equiv.lean](Equiv.lean), [Negative.lean](Negative.lean), and [Check.lean](Check.lean) is `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and pinned via `#guard_msgs in #print_trust_assumptions` reporting `none`.
- **Honest scope limits (both sides):**
  - **TileScale side (`DL-31`, `A14`):** Hand-written CTA-level S4 transcription (`DL-31`, `#1606` TileScale front-end admission landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented) collapsing per-CTA thread-strided loops, `T.sync_threads()`, and `if tx == 0:` barrier/signal logic into one agent per CTA (`A14`); project-authored at API pin `71e71457` (not vendored from upstream TileScale, not GPU-run).
  - **Triton-distributed D3 side (inherited read-only):** Single-call (`K = 1`) instance of D3's repaired `sourceExactRepLaunch` (`2` nodes × `2` local ranks × `2` CTAs per rank, `p.FitsRelay`, `0 < p.H`), with D3's documented abstract local compute segments and CTA-level metadata puts (D3's `K ≥ 1` multi-call reuse and `C8` zeroing proof remain in D3's own read-only library).

- **Discriminating positive witness on `negInit` (`Check.lean`):** `interNode_equiv_negInit_positive_witness` proves the unmodified Triton-distributed D3 ≡ TileScale pair passes `Safe`, `DistEquiv`, and `DistCrossFrontendEquiv` on the exact same start state (`negParams`, `negInit`) where `skipMetaWaitCfg`, `skipFwdWaitCfg`, and `skipGridWait1Cfg` fail.
