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
- Shared AST-to-S4 engine: [../Common.lean](../Common.lean)
- Umbrella reference import: [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digests, verbatim Python-to-Lean AST equality for both K10 and K11, TileScale `71e71457` conventions, Lean anchors, 3-rank pure-Python references, and 8 single-edit negative mutations)

## Correspondence and Honest Surface Limitations

- **K10 (`k10_ring_reduce.py`):** Mirrors repaired Triton-distributed T05 [05-intra-node-reduce-scatter-fixed.py](../../../dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py) (`kernel_ring_reduce`). Purely local consumer operating on the pre-gathered scatter buffer `c_buf` of shape `(M_PER_RANK * NUM_SPLITS, N)` and writing `out_buf` of shape `(M_PER_RANK, N)` in cyclic ring order starting from `cur_rank = (begin_idx + 1) % NUM_SPLITS` with `begin_idx = (rank + BEGIN_OFFSET) % NUM_SPLITS`. Contains zero remote peer communication or synchronization calls.
- **K11 (`k11_atomic_cas_barrier.py`):** Mirrors Triton-distributed K11 [common_ops_k11.py](../../../dist/tutorials/T05/common_ops_k11.py) (`barrier_all_intra_node_atomic_cas_block`). **Surface disclosure:** pinned TileScale `71e71457` (`tilelang.language.distributed.comm` / `sync`, [Accepted.lean](../../../../VeriTile/TileLang/DSL/Accepted.lean), [Mem.lean](../../../../VeriTile/TileLang/Scale/Mem.lean)) does **not** expose a device-side `atomic_cas` primitive in its distributed language surface. This port therefore implements the closest admitted TileScale `71e71457` single-block intra-node peer atomic barrier using `T.wait_eq(..., scope="sys", semantics="acquire")` and `T.st(..., scope="sys", sem="release")` around `T.sync_threads()`, preserving K11's one-CTA launch, per-peer thread assignment (`tx < LOCAL_WORLD_SIZE`), zero-initialized flag precondition, two-phase arrival (`0 → SIGNAL_VALUE`) and acquire/reset (`SIGNAL_VALUE → RESET_VALUE`, defaulting to `1 → 0`) lifecycle, and trailing CTA barrier.
- **No `T.barrier_blocks` / `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).**

## Proved Reduced Instances vs GPU Geometries

- **K10 Lean S4 proof ([K10Correct.lean](K10Correct.lean)):**
  - Symbolic theorems for arbitrary `num_splits ≥ 1` and `begin_idx`: `k10_ringShard_bijective` and `k10_ringAccum_eq_sum`.
  - Bench-local AST-derived S4 proof lowered directly from `References.K10RingReduce.program` via [../Common.lean](../Common.lean) (**not** `Scale.Cursor.program`) on one reduced 3-rank exact-integer instance (`NUM_SPLITS = 3`, `M_PER_RANK = 2`, `N = 2`, `BLOCK_M = 1`, `BLOCK_N = 2`, `THREADS = 2`, `BEGIN_OFFSET = 0`, `dtype = "int32"`, 12 thread actors, `reach := .global`, fixed 36-cell `K10Pre init`): `k10Spec_valid`, `k10_body_eq`, `k10_launch_eq`, `k10_drf`, `k10_no_fault`, `k10_post`, `k10_implementsAll_completes`, `k10_concrete_witness`, plus three single-change AST negative controls (`k10_neg_dropped_iter`, `k10_neg_wrong_ring_index`, `k10_neg_tile_collision_race`). No BF16/FP32 rounding claim.
  - GPU batch `tilescale-t05-ring-reduce-001` runs on 2× H800 NVLink (`ranks = 2`, `256×64` exact BF16 aligned matching `dist-tutorials-002` `t05/exact_aligned`, `64×64` BF16 normal, and `NUM_SPLITS = 1` unmodified-kernel negative control) — **distinct from the proved reduced 3-rank `int32` instance**.
- **K11 Lean S4 proof ([K11Correct.lean](K11Correct.lean)):**
  - Bench-local AST-derived S4 proof lowered directly from `References.K11AtomicCasBarrier.program` via [../Common.lean](../Common.lean) (**not** `Scale.Cursor.program`) on one reduced 3-rank single-round instance (`LOCAL_WORLD_SIZE = 3`, `SIGNAL_VALUE = 1`, `RESET_VALUE = 0`, `THREADS = 128`, 9 active thread actors + `k11_inactive_thread_empty`, `reach := .global`, `K11FreshFlags init`): `k11Spec_valid`, `k11_barriers_lower` (`Statement.syncOp` + signed `TileLangSync.blockBarrier`), `k11_body_eq`, `k11_launch_eq`, `k11_drf`, `k11_no_fault`, `k11_hb_arrival_before_acquire` (pure CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`, zero `CountingEdge`s), `k11_post`, `k11_implementsAll_completes`, `k11_concrete_witness`, plus three single-change AST negative controls (`k11_neg_scope_gpu`, `k11_neg_volatile_wait`, `k11_neg_nonzero_reset`). Multi-round reuse is tested on GPU only, not proved in `K11Correct.lean`.
  - GPU batch `tilescale-t05-cas-barrier-001` runs on 2× H800 NVLink (`ranks = 2`, 1 round, 4 consecutive reuse rounds, and `RESET_VALUE = 2` unmodified-kernel negative control) — **distinct from the proved reduced 3-rank single-round instance**.
- All public theorems in `References/K10RingReduce.lean`, `References/K11AtomicCasBarrier.lean`, `K10Correct.lean`, and `K11Correct.lean` pass `#axiomsClean` and `#print_trust_assumptions: none`. Status: `unsigned` (`no-run` GPU).
