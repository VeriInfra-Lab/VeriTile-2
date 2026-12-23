# TileScale Tutorial 02 (K2) — Intra-Node AllGather

Part 1 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Authored project kernel targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Files

- Python source: [intra_node_allgather.py](intra_node_allgather.py) (`all_gather_2d_put_block_kernel`, pure-Python reference `reference_intra_node_allgather`)
- Lean reference: [References/K2AllGather.lean](References/K2AllGather.lean), re-exported by [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 4-rank repaired reference plus self-put control, and 6 single-edit negative mutations)

## Protocol and Correspondence with Repaired T02

Mirrors the repaired device push phase of Triton-distributed T02 ([02-intra-node-allgather-fixed.py](../../../dist/tutorials/T02/02-intra-node-allgather-fixed.py)):

- Host stages each rank's `(M_PER_RANK, N)` slice into `ag_buffer[rank * M_PER_RANK : (rank + 1) * M_PER_RANK, :]`, clears `signal_buffer`, sets the self-ready flag `signal_buffer[rank] = SIGNAL_TARGET`, and runs a host barrier.
- Device kernel launches `WORLD_SIZE` CTAs with `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1` so only remote peers `peer = (rank + pid + 1) % world_size` are targeted (never a self-put, avoiding the original T02 dispatch self-overlap race).
- Each active CTA transfers `M_PER_RANK * N` elements via `T.put_block(T.address_of(ag_buffer[rank * M_PER_RANK, 0]), T.address_of(ag_buffer[rank * M_PER_RANK, 0]), M_PER_RANK * N, dst_pe=peer)`, joins via `T.sync_threads()`, and has thread 0 release `signal_buffer[rank] = SIGNAL_TARGET` on `dst_pe=peer` at system scope (`T.st(..., scope="sys", sem="release", dst_pe=peer)`).
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status and Pending Work

- **Complete in Part 1:** verbatim `tilescale { ... }` Lean quotation, `program_accepted` (`Program.accepted = true`), `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
- **Pending #2655 (step 2.5):** No hand-written S4 launch is added here. Per #2587, proofs wait for the TileScale per-agent front end (#2655) and will be proved directly on `References.K2AllGather.program`.
- **Pending GPU batch (`[gpu]`):** A `[gpu]` request ticket (labelled `gpu:request`, under the `<= 4` open `gpu:request` cap) comparing this TileScale port against the Triton-distributed T02 repaired variant — including at least one expected-fail control (e.g. `DISPATCH_BLOCK_NUM = WORLD_SIZE - 2` missing one peer slice) — will be opened once these ports land on `main`.
