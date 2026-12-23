# TileScale Tutorial 01 (K1) — Distributed Notify and Wait

Part 1 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Authored project kernel targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Files

- Python source: [notify_wait.py](notify_wait.py) (`producer_consumer_kernel`, pure-Python reference `reference_notify_wait`)
- Lean reference: [References/K1NotifyWait.lean](References/K1NotifyWait.lean), re-exported by [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 3-rank wrap-around reference, and 6 single-edit negative mutations)

## Protocol and Correspondence with Repaired T01

Mirrors the repaired scope-consistent Triton-distributed producer-consumer ring ([01-distributed-notify-wait-fixed.py](../../../dist/tutorials/T01/01-distributed-notify-wait-fixed.py)):

- Grid: `NUM_PRODUCER_SMS + NUM_CONSUMER_SMS` CTAs (default 16 producers + 4 consumers), `THREADS` threads per CTA (default 128).
- Producer CTAs (`pid < NUM_PRODUCER_SMS`) wait with system-scope acquire (`T.wait_eq(..., peer=peer_rank, scope="sys", semantics="acquire")`) for `signal_buf[queue_offset] == queue_repeat * 2` on successor rank `(rank + 1) % num_ranks`, join via `T.sync_threads()`, transfer `BLOCK_SIZE` elements via `T.put_block(T.address_of(input_buf[i, 0]), T.address_of(queue_buf[queue_offset, 0]), BLOCK_SIZE, dst_pe=peer_rank)`, join via `T.sync_threads()`, and publish `queue_repeat * 2 + 1` via `T.st(..., scope="sys", sem="release", dst_pe=peer_rank)`.
- Consumer CTAs (`pid >= NUM_PRODUCER_SMS`) wait with system-scope acquire on local `signal_buf[queue_offset] == queue_repeat * 2 + 1`, join via `T.sync_threads()`, copy `BLOCK_SIZE` elements locally via `T.put_block(..., dst_pe=-1)`, join via `T.sync_threads()`, and release `queue_repeat * 2 + 2` via `T.st(..., scope="sys", sem="release", dst_pe=-1)`.
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status and Pending Work

- **Complete in Part 1:** verbatim `tilescale { ... }` Lean quotation, `program_accepted` (`Program.accepted = true`), `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
- **Pending #2655 (step 2.5):** No hand-written S4 launch is added here. Per #2587, distributed correctness, race-freedom, and progress proofs wait for the TileScale per-agent front end (#2655) and will be proved directly on `References.K1NotifyWait.program`.
- **Pending GPU batch (`[gpu]`):** A `[gpu]` request ticket (labelled `gpu:request`, under the `<= 4` open `gpu:request` cap) comparing this TileScale port against the Triton-distributed T01 repaired variant — including at least one expected-fail control (e.g. weakened `scope="gpu"` wait or swapped signal parity) — will be opened once these ports land on `main`.
