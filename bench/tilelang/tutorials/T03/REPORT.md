# TileScale Tutorial 03 (K3 and K4) — Intra-Node 1D and 2D Push AllGather

Part 1 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Authored project kernels targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Scope Boundary (E-TS1)

Per [PrimitiveSources.md §4.4 E-TS1](../../../../documents/dist/PrimitiveSources.md), TileScale `71e71457` provides single-node, multi-GPU CUDA IPC/VMM peer operations; physical multi-node RDMA and NVSHMEM execution are outside TileScale scope. Accordingly:

- **K3 (`all_gather_push_1d_kernel`)** ports the intra-node 1D push all-gather protocol.
- **K4 (`all_gather_push_2d_kernel`)** ports the complete 2D push-relay algorithm over intra-node GPUs organized into `NNODES` logical nodes of `LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES` ranks each (covering both pure intra-node `NNODES = 1` and logical-node 2D topologies such as `2 × 2` on 4 GPUs, matching [K4Grid.lean](../../../dist/tutorials/T03/Proofs/K4Grid.lean)). Physical multi-node transport is outside TileScale `71e71457`.

## Files

Each kernel has its own dedicated Python source file and dedicated Lean reference module so neither cell shares source evidence in [FrontendCoverage.md](../../../../documents/FrontendCoverage.md):

- K3 Python source: [all_gather_push_1d.py](all_gather_push_1d.py) (`all_gather_push_1d_kernel`, `reference_all_gather_push_1d`)
- K3 Lean reference: [References/K3AllGatherPush1D.lean](References/K3AllGatherPush1D.lean)
- K4 Python source: [all_gather_push_2d.py](all_gather_push_2d.py) (`all_gather_push_2d_kernel`, `reference_all_gather_push_2d`)
- K4 Lean reference: [References/K4AllGatherPush2D.lean](References/K4AllGatherPush2D.lean)
- Umbrella import: [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digests, verbatim Python-to-Lean AST equality for both K3 and K4, TileScale `71e71457` call conventions, Lean anchors, 4-rank `1×4` and `2×2` references, and 8 single-edit negative mutations)

## Protocol and Correspondence with Repaired T03

Both kernels mirror [03-inter-node-allgather-fixed.py](../../../dist/tutorials/T03/03-inter-node-allgather-fixed.py) and its repaired host preconditions:

- Per-bank `symm_flag` has length `WORLD_SIZE` (never the original `(1,)` out-of-bounds allocation) and is zero-initialized before a host barrier.
- `WORLD_SIZE <= THREADS` (default `THREADS = 128`) so the waiting CTA (`pid == rank`) assigns one thread `tx` per remote peer `tx != rank`.
- Every `T.put_block` is followed by `T.sync_threads()` before thread 0 issues a system-scope release `T.st(..., scope="sys", sem="release", dst_pe=...)`, and every `T.wait_eq(..., scope="sys", semantics="acquire")` is followed by `T.sync_threads()`.
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status and Pending Work

- **Complete in Part 1:** verbatim `tilescale { ... }` Lean quotations for K3 and K4, `program_accepted` (`Program.accepted = true`), `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
- **Pending #2655 (step 2.5):** No hand-written S4 launch is added here. Per #2587, separate K3 and K4 proofs wait for the TileScale per-agent front end (#2655) and will be proved directly on `K3AllGatherPush1D.program` and `K4AllGatherPush2D.program`.
- **Pending GPU batch (`[gpu]`):** A `[gpu]` request ticket (labelled `gpu:request`, under the `<= 4` open `gpu:request` cap) comparing TileScale K3 and K4 (on 4 GPUs, `1×4` and logical `2×2`) against the Triton-distributed T03 repaired variants — including at least one expected-fail control (e.g. mismatched `SIGNAL_VALUE` or skipped hop-2 relay) — will be opened once these ports land on `main`.
