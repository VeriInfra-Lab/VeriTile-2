# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — Implementation & S4/S7 Correctness Proof

This directory contains the project-authored TileScale implementation and universal S4 + S7 distributed correctness proof of `all_to_all_vdev_2d_offset_inter_node`, targeting the 2-node × 2-local-rank (4-rank, 2-CTA-per-rank) two-level inter-node variable-length 2D-offset all-to-all protocol established by Triton-distributed D3 ([bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md](../../../dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md)).

## Provenance

- **Project-authored at TileScale API pin `71e71457` (not vendored from upstream):** Upstream TileScale at `71e71457` contains no inter-node `all_to_all_vdev_2d_offset` kernel. [all_to_all_vdev_2d_offset_inter_node.py](all_to_all_vdev_2d_offset_inter_node.py) is authored in this repository against the TileScale `71e71457` distributed DSL (`T.st`, `T.wait_eq`, `T.get_block`, `T.put_block`, `T.barrier_blocks`, `T.sync_threads`) with `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})`.
- **Two `has_input_off` routes:** Both `has_input_off = False` (Phase 1 computes `in_offsets` by exclusive prefix sum over `in_splits`) and `has_input_off = True` (caller-supplied `in_offsets`, verified read-only) are implemented, quoted verbatim in [Kernels.lean](Kernels.lean), simulated in [test_internode.py](test_internode.py), and proved end-to-end in Lean.
- **No GPU execution claim:** Verified by pure-Python simulation ([test_internode.py](test_internode.py)), verbatim source-check + mutation self-test ([check_sources.py](check_sources.py)), and machine-checked Lean S4 + S7 proofs; not executed on multi-node GPU hardware.

## Module Inventory

| File | Role |
| --- | --- |
| [all_to_all_vdev_2d_offset_inter_node.py](all_to_all_vdev_2d_offset_inter_node.py) | Project-authored TileScale kernel (`TL_ENABLE_FAST_MATH: False`), `INTER_NODE_2X2_FIXTURE`, and pure-Python reference simulation covering both `has_input_off = False` and `has_input_off = True`. |
| [test_internode.py](test_internode.py) | Standalone unit tests checking both `has_input_off` routes, asymmetric cross-node routing, relay staging, and metadata/offset tables against the reference specification. |
| [check_sources.py](check_sources.py) | Verbatim quotation sync checker between [all_to_all_vdev_2d_offset_inter_node.py](all_to_all_vdev_2d_offset_inter_node.py) and [Kernels.lean](Kernels.lean), plus `--self-test` with negative mutation controls. |
| [Kernels.lean](Kernels.lean) | Verbatim `tilelang { ... }` / `tilescale { ... }` quotations, `Program.accepted`, `fastMath = some false`, and §5.5 TileScale distributed lowering theorems (`VeriTile/TileLang/Dist/Lowering.lean`). |
| [Model.lean](Model.lean) | Symbolic S4 launch `tsLaunch hasInputOff p w` (`tsLaunchCfg hasInputOff normalCfg p w`) parameterized by `hasInputOff : Bool`, `cfg : TSSyncConfig`, valid `p : Params`, and `w : CellWrites`; exhaustive `tsStepNext_matches_lowerings` linking **every** communication and synchronization PC to §5.5 TileScale lowerings; `tsLaunch_sound` (`SoundLaunch`). |
| [Invariant.lean](Invariant.lean) | Reachable-state ghost-phase invariant `InvAt` / `RunInv`, per-phase ownership predicates, happens-before tag classification (`AccessTag`), and closed-form remaining-step measure `totalBudget` / `tsStepBound`. |
| [Step.lean](Step.lean) | Step preservation (`InvAt.step`, `InvAt.of_run`, `RunInv.of_run`) and universal closed-form step bound `ts_step_bound` (`sched.length ≤ tsStepBound hasInputOff p`). |
| [Correctness.lean](Correctness.lean) | Universal S4 + S7 correctness: `ts_drf`, `ts_noFault`, `ts_safe`, `ts_canComplete`, `ts_completes`, `ts_post`, `ts_implementsAll`, `ts_unique_outputs`, and bundled `ts_correct`. |
| [Negative.lean](Negative.lean) | Concrete 2-node × 2-local-rank fixtures (`fixtureParams`, `fixtureParamsWrongH`, `fixtureInit`, `fixtureInitZeroInOff`, `negParams`, `negInit`), verified kernel-reducible simulator (`simRunBlocks_sound`, zero `native_decide`), and all four negative controls. |
| [Check.lean](Check.lean) | Zero-binder concrete witnesses (positive `hasInputOff = false` and `hasInputOff = true` witnesses with exact cross-node readbacks, plus all four negative control witnesses) backed by `distCellWrites` (`DistState.putCell`). |

## Main Universal Theorems

All theorems below hold symbolically for **both** `hasInputOff = false` and `hasInputOff = true`, arbitrary `p : Params` with `p.FitsRelay` and `0 < p.H`, arbitrary `w : CellWrites`, and every initial state satisfying `TSPre hasInputOff p init`, with `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and `#print_trust_assumptions: none`:

- **`tsStepNext_matches_lowerings`** ([Model.lean](Model.lean)): Exhaustively links **every** communication and synchronization PC emitted by `tsStepNext` (`exStoreSplit`, `exStoreOff`, `metaRel`, `metaWait`, `gridRel`, `gridWait`, `hop1DescStoreSplit`, `hop1DescStoreOff`, `hop1ElemStore`, `relayRel`, `relayWait`, `hop2ElemLoad`, `hop2ElemStore`, `fwdRel`, `fwdWait`, `pullElemLoad`, `pullElemStore`, `compRel`, `compWait`) directly to the lowered TileScale `T.st` (`"gpu"`/`"weak"`, `"gpu"`/`"release"`, `"sys"`/`"release"`), `T.wait_eq` (`"gpu"`/`"acquire"`, `"sys"`/`"acquire"`), `T.put_block`, and `T.get_block` events proved in `VeriTile/TileLang/Dist/Lowering.lean` and [Kernels.lean](Kernels.lean).
- **`tsLaunch_sound`** ([Model.lean](Model.lean)): `SoundLaunch (tsLaunchCfg hasInputOff cfg p w)`.
- **`ts_step_bound`** ([Step.lean](Step.lean)): Every reachable schedule satisfies `sched.length ≤ tsStepBound hasInputOff p`.
- **`ts_drf`** ([Correctness.lean](Correctness.lean)): `DRF (tsLaunch hasInputOff p w) init` using only same-CTA program order and CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom` on `tsMetaFlagCell` (`.sys`), `tsRelayFlagCell` (`.sys`), `tsFwdFlagCell` (`.sys`), `tsCompFlagCell` (`.sys`), and `tsGridFlagCell` (`.gpu`) — zero `CountingEdge`s.
- **`ts_noFault`**, **`ts_safe`** ([Correctness.lean](Correctness.lean)): Absence of `Fault` on every reachable configuration and full `Safe (tsLaunch hasInputOff p w) init`.
- **`ts_canComplete`**, **`ts_completes`** ([Correctness.lean](Correctness.lean)): Every reachable prefix extends to a complete, race-free run (`CanCompleteFromEveryPrefix` and `Completes`).
- **`ts_post`**, **`ts_implementsAll`** ([Correctness.lean](Correctness.lean)): Every complete run satisfies `TSPost hasInputOff p init final`:
  1. Exact metadata tables (`recv_splits_offsets`, `out_splits`, `out_offsets`, and computed `in_offsets` when `hasInputOff = false`),
  2. Exact relay and forward staging buffers (`transfer_buffer`, `fwd_buffer`),
  3. Exact final routed `output` cells for every `(s, d, k)` with `k < p.count s d * p.H`,
  4. Signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`,
  5. Terminal sync flags and frame preservation (`final.mem.cell q = init.cell q` for every `¬ TSTouched hasInputOff p q`).
- **`ts_unique_outputs`**, **`ts_correct`** ([Correctness.lean](Correctness.lean)): Every two complete runs agree cell-for-cell on all output, metadata, staging, and frame cells.

## Negative Controls

The unmodified kernel is also proved to pass on the negatives' exact start state (`negParams`, `negInit`) in `Check.lean` (`interNode_negInit_positive_witness`: `DRF`, `Safe`, `Completes`, `ImplementsAll`, and exact readbacks `out_splits[0,2] = 1`, `output[0,1] = 30`, `output[3,0] = 14`, `output[0,0] = 20`), showing that all four negative controls discriminate on the same state.

All four negative controls are proved for arbitrary `w : CellWrites` in [Negative.lean](Negative.lean) and instantiated with `distCellWrites` in [Check.lean](Check.lean) (zero `native_decide`, zero `open private`):

1. **Missing inter-node metadata wait / offset-read-before-wait (`skipMetaWaitCfg`):**
   - `skipMetaWait_dataRace` / `skipMetaWait_not_drf` / `skipMetaWait_not_safe`: Cross-rank `DataRace` on `exactRecvSplitsCell 0 0 2` between rank 0's plain scan load and rank 2's plain exchange store.
   - `skipMetaWait_stale_wrong_output` / `skipMetaWait_not_implementsAll`: Complete run produces stale `out_splits[0, 2] = 0` and wrong `output[0, 1] = 0 ≠ 30`.
2. **Missing Hop-2 forward signal wait (`skipFwdWaitCfg`):**
   - `skipFwdWait_dataRace` / `skipFwdWait_not_drf` / `skipFwdWait_not_safe`: Cross-rank `DataRace` on `negParams.recvDataCell 0 0 3 0` between rank 3's pull load and relay rank 2's Hop-2 store.
   - `skipFwdWait_stale_wrong_output` / `skipFwdWait_not_implementsAll`: Complete run leaves `output[3, 0] = 0 ≠ 14` even after `fwd_buffer` receives `14`.
3. **Missing intra-rank GR2 barrier (`skipGridWait1Cfg`):**
   - `skipGridWait1_dataRace` / `skipGridWait1_not_drf` / `skipGridWait1_not_safe`: Intra-rank `DataRace` on `outSplitsCell 0 1` between CTA `(0, 1)`'s pull load and CTA `(0, 0)`'s output-scan store.
   - `skipGridWait1_stale_wrong_output` / `skipGridWait1_not_implementsAll`: Complete run leaves `output[0, 0] = 0 ≠ 20` even though `out_splits[0, 1] = 1`.
4. **Weakened `.sys → .gpu` cross-rank scope (`gpuScopeCfg` — W6 model counterexample):**
   - `gpuScope_dataRace` / `gpuScope_not_drf` / `gpuScope_not_safe` / `gpuScope_not_implementsAll`: Even when rank 2's `.gpu`-release on `tsMetaFlagCell 0 2` completes before rank 0's `.gpu`-acquire, `.gpu` scope does not cover distinct ranks (`2 ≠ 0`), so `hb_preserves_rank_of_gpuOnly` proves there is no happens-before edge and exhibits a `DataRace` on `exactRecvSplitsCell 0 0 2`.
   - **Important scope note:** This is explicitly a **W6 model counterexample** in VeriTile's operational memory model, **not** an empirical hardware observation.

## Trust Assumptions & Honest Scope Limits

- **Trust assumptions:** Every public theorem and every witness in `Kernels.lean`, `Model.lean`, `Step.lean`, `Correctness.lean`, `Negative.lean`, and `Check.lean` passes `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and `#guard_msgs in #print_trust_assumptions` reporting `none`.
- **Scope limits:**
  1. **Hand-written CTA-level transcription (`DL-31`, `A14`):** `tsLaunch hasInputOff p w` is a hand-written CTA-level S4 launch (one agent per CTA `(r, pid)`) whose emitted events are linked to §5.5 TileScale lowerings by `tsStepNext_matches_lowerings`. Representing the authored TileScale Python source ([all_to_all_vdev_2d_offset_inter_node.py](all_to_all_vdev_2d_offset_inter_node.py)) rests on **DL-31** (hand-written transcription; `#1606` TileScale front-end admission landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented) and **A14** (CTA-collapse boundary: collapsing the authored source's intra-CTA thread-strided loops, per-lane `T.sync_threads()`, and `if tx == 0:` barrier/signal logic into a single CTA agent per `(r, pid)`).
  2. **Topology and protocol scope:** Matches D3's 2-node × 2-local-rank (4-rank, `2` CTAs per rank) two-level relay forwarding topology, single-call execution from cleared flags (`TSFlagsZero`), flat row/lane natural-number cells (no byte-stride overflow or floating-point rounding claim), and `p.FitsRelay` + `0 < p.H`.
  3. **Project-authored kernel, not GPU-run:** Authored against TileScale API pin `71e71457` (not vendored from upstream TileScale, and not run on multi-node GPU hardware).
