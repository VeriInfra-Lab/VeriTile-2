# GPU Batch `tilescale-t05-cas-barrier-001` (Refs #2587, K11)

Protocol-1 distributed GPU batch for the project-authored TileScale port of Tutorial 05 K11 (`bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py`), mirroring Triton-distributed `barrier_all_intra_node_atomic_cas_block` (`bench/dist/tutorials/T05/common_ops_k11.py`). Pinned TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b` has no Tutorial 05 K11 barrier tutorial and does not expose device-side `atomic_cas`; this port uses the closest admitted system-scope `T.wait_eq` (`acquire`) + `T.st` (`release`) + `T.sync_threads()` barrier while preserving K11's single-CTA, per-peer-thread (`tx < LOCAL_WORLD_SIZE`), two-phase arrival/reset protocol.

## Environment and resource requirements

- **Target:** `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`
- **Free memory per GPU:** `free_memory_per_gpu_gib: 1`
- **Exclusive pair:** `no` (no timing measurements, small tensors)
- **Assumptions checked:** `A8` (`p2p_native_atomic_supported` via `platform_facts.a8_link_failures` in `judge.py`)
- **Pinned runtime modules:** `modules.json` (15 TileScale `71e71457` modules verified via `importlib.import_module` + `verify_pinned_module`)

## Proved Lean theorems vs GPU batch geometry

> **Note (#3092):** PR #3092 superseded the `Common.lean` proofs listed below, migrating `K11Correct.lean` onto the shared per-agent front end (`Scale.Nested.threadLaunchAt` + `ReachWrap.wrapLaunch`) across all 384 threads with executed trailing `T.sync_threads()` under `k11Roster` (A5(a)), `k11_soundLaunch`, and `k11_hb_cta_join` (see `bench/tilelang/tutorials/T05/REPORT.md` and `DL-95`).

The AST-derived S4 proofs live in `bench/tilelang/tutorials/T05/K11Correct.lean` (built on the verbatim quotation in `bench/tilelang/tutorials/T05/References/K11AtomicCasBarrier.lean`):

- **AST-derived S4 theorems:** `k11Spec_valid`, `k11_barriers_lower`, `k11_inactive_thread_empty`, `k11_body_eq`, `k11_launch_eq`, `k11_drf`, `k11_no_fault`, `k11_hb_arrival_before_acquire` (zero `CountingEdge`s), `k11_post`, `k11_implementsAll_completes`, `k11_concrete_witness`.
- **Single-change AST negative controls:** `k11_neg_scope_gpu` (`scope="gpu"`), `k11_neg_volatile_wait` (`semantics="volatile"`), `k11_neg_nonzero_reset` (`RESET_VALUE=2`).

**Geometry boundary:** **This GPU batch does NOT run the proved Lean instance.** `K11Correct.lean` proves a reduced 3-rank single-round instance (`LOCAL_WORLD_SIZE=3, SIGNAL_VALUE=1, RESET_VALUE=0, THREADS=128`, 9 active thread actors). This GPU batch runs 2-rank geometries (`LOCAL_WORLD_SIZE=2, THREADS=128`, single-round and 4-round reuse) on two H800 GPUs.


## Port deviations and S4 proof boundaries (`DL-95`)

- **Deviations from `common_ops_k11.py::barrier_all_intra_node_atomic_cas_block`:**
  - (g) `local_rank_offset = rank - local_rank` is dropped and the flag is indexed by global `rank` (single node only where `rank == local_rank`).
  - (h) Each atomic CAS loop becomes `T.wait_eq` followed by a separate `T.st` (sound here only because each flag word has one writer per phase).
  - (i) Phase 1 carries an `acquire` wait in addition to the `release` store (CAS used release only).
- **S4 proof boundary (`DL-95`):** `K11FreshFlags` and `K11FlagsZero` have the identical body (`∀ r p, flag = 0`), so `k11_post` and `k11_implementsAll_completes` alone would also hold for a no-op kernel; barrier content is carried solely by the per-`(src, dst)` thread-pair happens-before theorem `k11_hb_arrival_before_acquire`. The trailing `T.sync_threads()` is erased from the S4 launch under `Common.lean`'s A5(a) convention (only its call site is checked by `k11_barriers_lower`), so the CTA-wide barrier-all join is not proved in S4.

## Test cases and negative control

1. **`k11_barrier/single_round`** (positive, exact `int32`):
   - Single invocation (`rounds=1, SIGNAL_VALUE=1, RESET_VALUE=0`); predicted outcome: `pass` with `flags == [0, 0]` on both ranks across 5/5 repeats.
2. **`k11_barrier/multi_round_reuse`** (positive, exact `int32`):
   - Four consecutive kernel invocations (`rounds=4, SIGNAL_VALUE=1, RESET_VALUE=0`) on the same symmetric `symm_flag` buffer without host re-zeroing; predicted outcome: `pass` with `flags == [0, 0]` on both ranks across 5/5 repeats.
3. **`k11_barrier/negative_nonzero_reset`** (deterministic negative control):
   - Launch-parameter change (`RESET_VALUE=2`, `rounds=1`) on the **unmodified** `barrier_all_intra_node_kernel` source (NOT the Lean AST source mutants `k11_neg_scope_gpu` or `k11_neg_volatile_wait` in `K11Correct.lean`).
   - Terminates cleanly and deterministically leaves `flags == [2, 2]` instead of `[0, 0]`; predicted outcome: `expected_mismatch` on 5/5 repeats.

## Rule 10.6 cross-front-end note

Triton-distributed K11 (`barrier_all_intra_node_atomic_cas_block`) is a synchronization barrier invoked inside T05 (`dist-tutorials-002` has no standalone K11 output tensor), so standalone judging uses the pure-Python reference tied by unit tests to `bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py::reference_barrier_all_intra_node`.

## Regenerating and verifying `batch.json`

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t05-cas-barrier-001/harness.py --write --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t05-cas-barrier-001 -p 'test_*.py'
```
