# TileScale Tutorial 05 (K10 and K11) — Intra-Node Ring Reduce and Peer Atomic Barrier

Part 3A of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Project-authored ports targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; the pinned upstream TileScale tree has no Tutorial 05 ring-reduce or K11 barrier tutorial; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Files

Each kernel has its own dedicated Python source file, dedicated Lean reference module, dedicated Lean S4 proof module, and dedicated Protocol-1 distributed GPU batch:

- **K10 (`kernel_ring_reduce`):**
  - Python source: [k10_ring_reduce.py](k10_ring_reduce.py) (`kernel_ring_reduce`, pure-Python references `reference_ring_reduce` and `reference_reduce_scatter`)
  - Lean reference: [References/K10RingReduce.lean](References/K10RingReduce.lean)
  - S4 proof: [K10Correct.lean](K10Correct.lean)
  - GPU batch: [tilescale-t05-ring-reduce-001](../../../../experiments/interp_gpu/batches/tilescale-t05-ring-reduce-001/README.md)
- **K11 (`barrier_all_intra_node_kernel`):**
  - Python source: [k11_atomic_cas_barrier.py](k11_atomic_cas_barrier.py) (`barrier_all_intra_node_kernel`, pure-Python reference `reference_barrier_all_intra_node`)
  - Lean reference: [References/K11AtomicCasBarrier.lean](References/K11AtomicCasBarrier.lean)
  - S4 proof: [K11Correct.lean](K11Correct.lean)
  - GPU batch: [tilescale-t05-cas-barrier-001](../../../../experiments/interp_gpu/batches/tilescale-t05-cas-barrier-001/README.md)
- Shared per-agent TileScale front end: [Scale.Nested.threadLaunchAt](../../../../VeriTile/TileLang/Scale/NestedLaunchAt.lean) (`ScaleArgs.ofProgram` + `Scale.Cursor` + `SyncCut` / `MemCut` / `WaitCut`) with [ReachWrap.wrapLaunch](../../deepep_v1/ReachWrap.lean) (neither `K10Correct.lean` nor `K11Correct.lean` imports `bench/tilelang/tutorials/Common.lean`)
- Umbrella reference import: [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digests, verbatim Python-to-Lean AST equality for both K10 and K11, TileScale `71e71457` conventions, Lean anchors, 3-rank pure-Python references, and 8 single-edit negative mutations)

## Correspondence and Honest Surface Limitations

- **K10 (`k10_ring_reduce.py`):** Mirrors repaired Triton-distributed T05 [05-intra-node-reduce-scatter-fixed.py](../../../dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py) (`kernel_ring_reduce`). Purely local consumer operating on the pre-gathered scatter buffer `c_buf` of shape `(M_PER_RANK * NUM_SPLITS, N)` and writing `out_buf` of shape `(M_PER_RANK, N)` in cyclic ring order starting from `cur_rank = (begin_idx + 1) % NUM_SPLITS` with `begin_idx = (rank + BEGIN_OFFSET) % NUM_SPLITS`. Contains zero remote peer communication or synchronization calls.
- **K11 (`k11_atomic_cas_barrier.py`):** Mirrors Triton-distributed K11 [common_ops_k11.py](../../../dist/tutorials/T05/common_ops_k11.py) (`barrier_all_intra_node_atomic_cas_block`). **Surface disclosure:** pinned TileScale `71e71457` (`tilelang.language.distributed.comm` / `sync`, [Accepted.lean](../../../../VeriTile/TileLang/DSL/Accepted.lean), [Mem.lean](../../../../VeriTile/TileLang/Scale/Mem.lean)) does **not** expose a device-side `atomic_cas` primitive in its distributed language surface. This port therefore implements the closest admitted TileScale `71e71457` single-block intra-node peer atomic barrier using `T.wait_eq(..., scope="sys", semantics="acquire")` and `T.st(..., scope="sys", sem="release")` around `T.sync_threads()`, preserving K11's one-CTA launch, per-peer thread assignment (`tx < LOCAL_WORLD_SIZE`), zero-initialized flag precondition, two-phase arrival (`0 → SIGNAL_VALUE`) and acquire/reset (`SIGNAL_VALUE → RESET_VALUE`, defaulting to `1 → 0`) lifecycle, and trailing CTA barrier.
- **No `T.barrier_blocks` / `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).**

## Proved Reduced Instances vs GPU Geometries

- **K10 Lean S4 proof ([K10Correct.lean](K10Correct.lean)):**
  - Symbolic theorems for arbitrary `num_splits ≥ 1` and `begin_idx`: `k10_ringShard_bijective` and `k10_ringAccum_eq_sum`.
  - Shared per-agent front-end S4 proof lowered directly from `References.K10RingReduce.program` via `ScaleArgs.ofProgram`, `Scale.Nested.threadLaunchAt`, and `ReachWrap.wrapLaunch` (zero bench-local AST lowering — the bench only extracts `k10KernelBody` — and does not import `Common.lean`) on the reduced 3-rank exact-integer geometry (`NUM_SPLITS = 3`, `M_PER_RANK = 2`, `N = 2`, `BLOCK_M = 1`, `BLOCK_N = 2`, `THREADS = 2`, `BEGIN_OFFSET = 0`, `dtype = "int32"`, 12 thread actors, `reach := .global`, symbolic bounded `int32` inputs `K10Pre val init` with `-2^29 ≤ val < 2^29`): `k10Spec_valid`, `k10_soundLaunch`, `k10_drf` (covering real S4 `c_buf` read + `out_buf` write footprints), `k10_no_fault`, `k10_post` (linked directly to `k10_ringAccum_eq_sum`), `k10_implementsAll_completes`, `k10_initState_pre`, `k10_initial_not_result`, `k10_concrete_witness`, plus three single-change AST negative controls (`k10_neg_dropped_iter`, `k10_neg_wrong_ring_index`, `k10_neg_tile_collision_race`) directly on `k10LaunchOf`. No BF16/FP32 rounding claim.
  - GPU batch `tilescale-t05-ring-reduce-001` runs on 2× H800 NVLink (`ranks = 2`, `256×64` exact BF16 aligned matching `dist-tutorials-002` `t05/exact_aligned`, `64×64` BF16 normal, and `NUM_SPLITS = 1` unmodified-kernel negative control) — **distinct from the proved reduced 3-rank `int32` instance**.
- **K11 Lean S4 proof ([K11Correct.lean](K11Correct.lean)):**
  - Shared per-agent front-end S4 proof lowered directly from `References.K11AtomicCasBarrier.program` via `ScaleArgs.ofProgram`, `Scale.Nested.threadLaunchAt`, and `ReachWrap.wrapLaunch` (zero bench-local AST lowering — the bench only extracts `k11RawBody` and prepends `MemCut.declareRanks 3` and `SyncCut.declareThreads 128` — and does not import `Common.lean`) on the reduced 3-rank single-round geometry (`LOCAL_WORLD_SIZE = 3`, `SIGNAL_VALUE = 1`, `RESET_VALUE = 0`, `THREADS = 128`, all 384 thread actors across 3 CTAs with 9 active peer-signaling threads and 375 inactive threads executing the real trailing `T.sync_threads()` under 128-thread per-CTA roster `k11Roster`, `reach := .global`, `K11FreshFlags init`): `k11Spec_valid`, `k11_soundLaunch`, `k11_drf`, `k11_no_fault`, `k11_hb_arrival_before_acquire` (pure CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`, zero `CountingEdge`s), `k11_hb_cta_join` (CTA-wide barrier-all join chaining every peer arrival through acquire, reset, program order, and `RoundEdge` via `SoundLaunch.no_lag`, zero `CountingEdge`s), `k11_post`, `k11_implementsAll_completes`, `k11_witness_fresh`, `k11_concrete_witness`, plus three single-change AST negative controls (`k11_neg_scope_gpu`, `k11_neg_volatile_wait`, `k11_neg_nonzero_reset`) directly on `k11LaunchOf`. Multi-round reuse is tested on GPU only, not proved in `K11Correct.lean`.
  - GPU batch `tilescale-t05-cas-barrier-001` runs on 2× H800 NVLink (`ranks = 2`, 1 round, 4 consecutive reuse rounds, and `RESET_VALUE = 2` unmodified-kernel negative control) — **distinct from the proved reduced 3-rank single-round instance**.
- All public theorems in `References/K10RingReduce.lean`, `References/K11AtomicCasBarrier.lean`, `K10Correct.lean`, and `K11Correct.lean` pass `#axiomsClean` and `#print_trust_assumptions: none`. Status: `unsigned` (`no-run` GPU).

## Complete Port Deviations vs Triton-Distributed T05

- **K10 (`k10_ring_reduce.py` vs `05-intra-node-reduce-scatter-fixed.py::kernel_ring_reduce`):**
  - (a) Persistent grid-stride loop (`for tile_id in range(pid, total_tiles, num_pid)`) and the second `num_sms`-capped launch branch become one tile per CTA.
  - (b) `tl.cdiv` tile counts with descriptor boundary handling become floor division (`M_PER_RANK // BLOCK_M`, `N // BLOCK_N`), requiring `M_PER_RANK % BLOCK_M == 0` and `N % BLOCK_N == 0` (tail tiles are silently dropped otherwise).
  - (c) Register-tile accumulator with a single store becomes an in-place read-modify-write on global `out_buf` (`NUM_SPLITS` stores per element).
  - (d) Runtime argument `begin_idx` is recomputed as `(T.get_rank() + BEGIN_OFFSET) % NUM_SPLITS`, matching T05's `local_rank` only on a single node with `BEGIN_OFFSET = 0`.
  - (e) TMA descriptor tile loads become per-thread scalar accesses.
  - (f) Default block shape is `16x64` instead of `256x64` or `256x128`.
- **K11 (`k11_atomic_cas_barrier.py` vs `common_ops_k11.py::barrier_all_intra_node_atomic_cas_block`):**
  - (g) `local_rank_offset = rank - local_rank` is dropped and the flag is indexed by the global `rank` (single node only where `rank == local_rank`).
  - (h) Each atomic CAS loop becomes `T.wait_eq` followed by a separate `T.st`, which is sound here only because each flag word has a single writer per phase.
  - (i) Phase 1 carries an `acquire` wait in addition to the `release` store (Triton-distributed CAS used release only).

## Proof Scope Boundaries (`K10Correct.lean`, `K11Correct.lean`, `DL-95`)

- **K10 S4 boundary (migrated onto `Scale.Nested.threadLaunchAt` + `ReachWrap.wrapLaunch` in `#2774`):**
  1. `K10Pre val init` is symbolic over arbitrary bounded `int32` `c_buf` inputs (`-2^29 ≤ val < 2^29`) rather than a single concrete input vector, each thread's `.segment` carries real S4 `c_buf` read and `out_buf` write footprints (so `k10_drf` covers read-write as well as write-write races), and `k10_post` links the S4 final `out_buf` cells directly to `k10_ringAccum_eq_sum`.
  2. The S4 launch remains on the reduced 3-rank exact `int32` geometry (`NUM_SPLITS = 3`, `M_PER_RANK = 2`, `N = 2`, `BLOCK_M = 1`, `BLOCK_N = 2`, `THREADS = 2`, `BEGIN_OFFSET = 0`, 12 thread actors, `reach := .global`), with no BF16/FP32 rounding claim.
- **K11 S4 boundary (migrated onto `Scale.Nested.threadLaunchAt` + `ReachWrap.wrapLaunch` in `#2774`; `DL-95`):**
  1. `K11FreshFlags` and `K11FlagsZero` still have the identical body (`∀ r p, flag = 0`), so `k11_post` and `k11_implementsAll_completes` alone would also hold for a no-op kernel; the barrier content is carried by `k11_hb_arrival_before_acquire` (per-`(src, dst)` arrival-to-acquire happens-before) and `k11_hb_cta_join` (CTA-wide barrier-all join).
  2. Trailing `T.sync_threads()` is now executed in S4 by all 384 threads across 3 CTAs under `SyncCut`'s 128-thread per-CTA roster `k11Roster`, discharging `k11_soundLaunch` and proving the full CTA barrier-all join (`k11_hb_cta_join`, zero `CountingEdge`s); `SyncCut`'s CTA-barrier lowering rests on registered assumption **A5(a)** (`tilescale_barrier_orders_memory`, [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md)).
  3. The S4 launch remains on the reduced 3-rank single-round geometry (`LOCAL_WORLD_SIZE = 3`, `SIGNAL_VALUE = 1`, `RESET_VALUE = 0`, `THREADS = 128`, `reach := .global`); multi-round reuse is tested on GPU only.
