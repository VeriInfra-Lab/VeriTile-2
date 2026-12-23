# TileScale Tutorial 01 (K1) — Distributed Notify and Wait

Parts 1 and 2 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Project-authored port targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; the pinned upstream TileScale tree has no such tutorial; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Files

- Python source: [notify_wait.py](notify_wait.py) (`producer_consumer_kernel`, pure-Python reference `reference_notify_wait`)
- Lean reference: [References/K1NotifyWait.lean](References/K1NotifyWait.lean), re-exported by [References.lean](References.lean)
- Shared AST-to-S4 lowering & protocol engine: [../Common.lean](../Common.lean)
- S4 correctness & negative-control proofs: [Correct.lean](Correct.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 3-rank wrap-around reference, and 6 single-edit negative mutations)

## Protocol and Correspondence with Repaired T01

Mirrors the repaired scope-consistent Triton-distributed producer-consumer ring ([01-distributed-notify-wait-fixed.py](../../../dist/tutorials/T01/01-distributed-notify-wait-fixed.py)):

- Grid: `NUM_PRODUCER_SMS + NUM_CONSUMER_SMS` CTAs (default 16 producers + 4 consumers), `THREADS` threads per CTA (default 128).
- Producer CTAs (`pid < NUM_PRODUCER_SMS`) wait with system-scope acquire (`T.wait_eq(..., peer=peer_rank, scope="sys", semantics="acquire")`) for `signal_buf[queue_offset] == queue_repeat * 2` on successor rank `(rank + 1) % num_ranks`, join via `T.sync_threads()`, transfer `BLOCK_SIZE` elements via `T.put_block(T.address_of(input_buf[i, 0]), T.address_of(queue_buf[queue_offset, 0]), BLOCK_SIZE, dst_pe=peer_rank)`, join via `T.sync_threads()`, and publish `queue_repeat * 2 + 1` via `T.st(..., scope="sys", sem="release", dst_pe=peer_rank)`.
- Consumer CTAs (`pid >= NUM_PRODUCER_SMS`) wait with system-scope acquire on local `signal_buf[queue_offset] == queue_repeat * 2 + 1`, join via `T.sync_threads()`, copy `BLOCK_SIZE` elements locally via `T.put_block(..., dst_pe=-1)`, join via `T.sync_threads()`, and release `queue_repeat * 2 + 2` via `T.st(..., scope="sys", sem="release", dst_pe=-1)`.
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status, Scope Disclosure, and Pending Work

- **Complete (Parts 1 & 2):**
  - Verbatim `tilescale { ... }` Lean quotation, `program_accepted`, `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
  - Bench-local AST-derived S4 proof in [Correct.lean](Correct.lean) lowered from `References.K1NotifyWait.program` via [../Common.lean](../Common.lean) reusing `#2595`/`#2655`'s argument, expression, and row lowerers (`ScaleArgs.ofProgram`, `evalAddressRange`, `evalRegionOperand`, `evalPeerOperand`, `ScaleArgs.putArgs`/`memArgs`/`waitArgs`, `Scale.Mem.lower`, `Scale.Comm.lowerWait`, `Rows.TileScale.«put_block»`, `Cursor.site`, and `Statement.syncOp` + signed `TileLangSync.blockBarrier` — **not** `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or `wait_eq`): `k1Spec_valid`, `k1_barriers_lower`, `k1_body_eq`, `k1_drf`, `k1_no_fault`, `k1_post`, `k1_implementsAll_completes` (`ImplementsAll ∧ Completes`, zero `CountingEdge`s, `reach := .global`), concrete 16-input 2-epoch witness `k1_concrete_witness`, and AST negative controls (one kind of change, applied to every matching site) `k1_neg_scope_gpu` (`scope="sys"` → `"gpu"`, payload `DataRace`) and `k1_neg_volatile_wait` (`semantics="acquire"` → `"volatile"`, payload `DataRace`). All theorems pass `#axiomsClean` and `#print_trust_assumptions: none`.
- **Scope disclosure:** Project-authored port proved on a reduced 2-rank, 2-slot, 4-input (`NUM_INPUTS = 4`, `QUEUE_SIZE = 2`, `BLOCK_SIZE = 2`, `NUM_PRODUCER_SMS = 1`, `NUM_CONSUMER_SMS = 1`, `THREADS = 128`, `dtype = "float32"`) 2-epoch wrap-around ring using the bench-local AST lowerer in `Common.lean` (`T.sync_threads` emits no runtime instruction under A5(a) CTA abstraction while all 4 barrier sites are lowered via `TileLangSync.blockBarrier`; CTA actors run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64). Status: `unsigned` (`no-run` GPU).
- **Remaining `#2587` follow-up:** T05 (K10/K11) and local TileLang K5/K7/K9 ports remain for a separate follow-up PR on [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587).
- **GPU batch (prepared, `[gpu]` pending coordinator request):** [`experiments/interp_gpu/batches/tilescale-t01-notify-wait-001`](../../../../experiments/interp_gpu/batches/tilescale-t01-notify-wait-001/README.md) runs on a 2-GPU H800 NVLink pair (`NUM_INPUTS = 64`/`48`, `QUEUE_SIZE = 16`, `BLOCK_SIZE = 128`, `4 + 4` CTAs — larger than the reduced proved instance), judges offline against the port's pure-Python reference, and uses an unmodified-kernel input-rotation negative control (`notify_wait/negative_shifted_input`, not a source mutant of `k1_neg_*`).
