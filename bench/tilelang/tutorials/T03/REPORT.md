# TileScale Tutorial 03 (K3 and K4) — Intra-Node 1D and 2D Push AllGather

Parts 1 and 2 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Project-authored ports targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; the pinned upstream TileScale tree has no such tutorials; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Scope Boundary (E-TS1)

Per [PrimitiveSources.md §4.4 E-TS1](../../../../documents/dist/PrimitiveSources.md), TileScale `71e71457` provides single-node, multi-GPU CUDA IPC/VMM peer operations; physical multi-node RDMA and NVSHMEM execution are outside TileScale scope. Accordingly:

- **K3 (`all_gather_push_1d_kernel`)** ports and proves the intra-node 1D push all-gather protocol (`WORLD_SIZE = 3`, `ELEMS_PER_RANK = 2`, `SIGNAL_VALUE = 11`, `THREADS = 128`, `reach := .global`).
- **K4 (`all_gather_push_2d_kernel`)** ports and proves the complete 2D push-relay algorithm over intra-node GPUs organized into `NNODES` logical nodes of `LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES` ranks each (proved at `NNODES = 2`, `WORLD_SIZE = 4`, `2 × 2` logical nodes including all 4 Hop-1 transfers, all 4 intra-node direct transfers, all 4 diagonal Hop-2 relays, and all 12 waiting threads, matching [K4Grid.lean](../../../dist/tutorials/T03/Proofs/K4Grid.lean)). Physical multi-node transport is outside TileScale `71e71457`.
- **`dtype` specialization:** In both K3 and K4, the factory parameter `dtype` is specialized to `"int32"` in the Lean S4 proofs so `ScaleArgs.ofProgram` admits the tensor declarations directly (the 6 admitted `Params.DType` values do not include `int8`).

## Files

Each kernel has its own dedicated Python source file, dedicated Lean reference module, and dedicated Lean proof module so neither cell shares source or proof evidence in [FrontendCoverage.md](../../../../documents/FrontendCoverage.md):

- K3 Python source: [all_gather_push_1d.py](all_gather_push_1d.py) (`all_gather_push_1d_kernel`, `reference_all_gather_push_1d`)
- K3 Lean reference: [References/K3AllGatherPush1D.lean](References/K3AllGatherPush1D.lean)
- K3 S4 proof: [K3Correct.lean](K3Correct.lean)
- K4 Python source: [all_gather_push_2d.py](all_gather_push_2d.py) (`all_gather_push_2d_kernel`, `reference_all_gather_push_2d`)
- K4 Lean reference: [References/K4AllGatherPush2D.lean](References/K4AllGatherPush2D.lean)
- K4 S4 proof: [K4Correct.lean](K4Correct.lean)
- Shared AST-to-S4 engine: [../Common.lean](../Common.lean)
- Umbrella reference import: [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digests, verbatim Python-to-Lean AST equality for both K3 and K4, TileScale `71e71457` call conventions, Lean anchors, 4-rank `1×4` and `2×2` references, and 8 single-edit negative mutations)

## Protocol and Correspondence with Repaired T03

Both kernels mirror [03-inter-node-allgather-fixed.py](../../../dist/tutorials/T03/03-inter-node-allgather-fixed.py) and its repaired host preconditions:

- Per-bank `symm_flag` has length `WORLD_SIZE` (never the original `(1,)` out-of-bounds allocation) and is zero-initialized before a host barrier.
- `WORLD_SIZE <= THREADS` (default `THREADS = 128`) so the waiting CTA (`pid == rank`) assigns one thread `tx` per remote peer `tx != rank`.
- Every `T.put_block` is followed by `T.sync_threads()` before thread 0 issues a system-scope release `T.st(..., scope="sys", sem="release", dst_pe=...)`, and every `T.wait_eq(..., scope="sys", semantics="acquire")` is followed by `T.sync_threads()`.
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status and Pending Work

- **Complete (Parts 1 & 2):**
  - Verbatim `tilescale { ... }` Lean quotations for K3 and K4, `program_accepted`, `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
  - **K3 bench-local AST-derived S4 proof** ([K3Correct.lean](K3Correct.lean), lowered via [../Common.lean](../Common.lean) reusing `#2595`/`#2655` argument/row lowerers — **not** `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or `wait_eq`; reduced 3-rank instance; `T.sync_threads` emits no runtime instruction under A5(a) while verified via `TileLangSync.blockBarrier`, sender CTAs at `tx = 0`, `T.put_block` → per-cell `.copy`, `T.serial` fuel 64): `k3Spec_valid`, `k3_barriers_lower`, `k3_inactive_wait_thread_empty`, `k3_body_eq`, `k3_drf`, `k3_no_fault`, `k3_hb_delivery_before_wait` (pure CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom`, zero `CountingEdge`s), `k3_post`, `k3_implementsAll_completes`, `k3_concrete_witness`, and AST negative controls (one kind of change, applied to every matching site) `k3_neg_scope_gpu` and `k3_neg_volatile_wait`.
  - **K4 bench-local AST-derived S4 proof** ([K4Correct.lean](K4Correct.lean), same bench-local AST lowering via `Common.lean`, reduced `2×2` logical-node instance): `k4Spec_valid`, `k4_barriers_lower`, `k4_inactive_wait_thread_empty`, `k4_body_eq`, `k4_drf` (including genuine 2-hop relay payload DRF via Hop-1 release → Hop-2 acquire wait), `k4_no_fault`, `k4_post` (all 4 ranks × 4 segments including all 4 diagonal 2-hop relays), `k4_implementsAll_completes`, `k4_concrete_witness`, and AST negative controls (one kind of change, applied to every matching site) `k4_neg_scope_gpu` and `k4_neg_volatile_wait` (both exhibiting reachable 2-hop relay payload `DataRace`s on `symm_buf`). All theorems pass `#axiomsClean` and `#print_trust_assumptions: none`. Status: `unsigned` (`no-run` GPU).
- **Remaining `#2587` follow-up:** T05 (K10/K11) and local TileLang K5/K7/K9 ports remain for a separate follow-up PR on [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587).
- **GPU batches (prepared, `[gpu]` pending coordinator requests):** [`experiments/interp_gpu/batches/tilescale-t03-push1d-001`](../../../../experiments/interp_gpu/batches/tilescale-t03-push1d-001/README.md) (K3: `WORLD_SIZE = 2`, `64`/`512` elements plus matched-geometry `xfe_t03_fixed_one_node` at `32` elements comparing against `tutorials-repaired-001`) and [`experiments/interp_gpu/batches/tilescale-t03-push2d-001`](../../../../experiments/interp_gpu/batches/tilescale-t03-push2d-001/README.md) (K4: `WORLD_SIZE = 2`, `NNODES = 1` or `2` plus matched-geometry `xfe_t03_fixed_one_node` and `xfe_t03_fixed_logical_nodes` comparing against `tutorials-repaired-001` — exercising intra-node and Hop-1 push only, not the proved `2 × 2` 2-hop relay instance which requires `WORLD_SIZE >= 4`). Both run on a 2-GPU H800 NVLink pair at different geometries from the reduced proved instances, judge offline against each port's pure-Python reference (and optionally bit-for-bit against `tutorials-repaired-001` via `--triton-bundle`), and use unmodified-kernel flipped-payload negative controls (not source mutants of `k3_neg_*`/`k4_neg_*`).
