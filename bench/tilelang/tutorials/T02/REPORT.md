# TileScale Tutorial 02 (K2) — Intra-Node AllGather

Parts 1 and 2 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Project-authored port targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; the pinned upstream TileScale tree has no such tutorial; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Files

- Python source: [intra_node_allgather.py](intra_node_allgather.py) (`all_gather_2d_put_block_kernel`, pure-Python reference `reference_intra_node_allgather`)
- Lean reference: [References/K2AllGather.lean](References/K2AllGather.lean), re-exported by [References.lean](References.lean)
- Shared AST-to-S4 lowering & protocol engine: [../Common.lean](../Common.lean)
- S4 correctness & negative-control proofs: [Correct.lean](Correct.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 4-rank repaired reference plus self-put control, and 6 single-edit negative mutations)

## Protocol and Correspondence with Repaired T02

Mirrors the repaired device push phase of Triton-distributed T02 ([02-intra-node-allgather-fixed.py](../../../dist/tutorials/T02/02-intra-node-allgather-fixed.py)):

- Host stages each rank's `(M_PER_RANK, N)` slice into `ag_buffer[rank * M_PER_RANK : (rank + 1) * M_PER_RANK, :]`, clears `signal_buffer`, sets the self-ready flag `signal_buffer[rank] = SIGNAL_TARGET`, and runs a host barrier.
- Device kernel launches `WORLD_SIZE` CTAs with `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1` so only remote peers `peer = (rank + pid + 1) % world_size` are targeted (never a self-put, avoiding the original T02 dispatch self-overlap race).
- Each active CTA transfers `M_PER_RANK * N` elements via `T.put_block(T.address_of(ag_buffer[rank * M_PER_RANK, 0]), T.address_of(ag_buffer[rank * M_PER_RANK, 0]), M_PER_RANK * N, dst_pe=peer)`, joins via `T.sync_threads()`, and has thread 0 release `signal_buffer[rank] = SIGNAL_TARGET` on `dst_pe=peer` at system scope (`T.st(..., scope="sys", sem="release", dst_pe=peer)`).
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status, Scope Disclosure, and Pending Work

- **Complete (Parts 1 & 2):**
  - Verbatim `tilescale { ... }` Lean quotation, `program_accepted`, `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
  - Bench-local AST-derived S4 proof in [Correct.lean](Correct.lean) lowered from `References.K2AllGather.program` via [../Common.lean](../Common.lean) reusing `#2595`/`#2655`'s argument, expression, and row lowerers (**not** `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or `wait_eq`): `k2Spec_repaired_valid`, `k2_barriers_lower`, `k2_repaired_body_eq`, `k2_drf`, `k2_no_fault`, `k2_post` (against S7 `VeriTile.Dist.allGather`), `k2_implementsAll_completes` (`ImplementsAll ∧ Completes`, zero `CountingEdge`s, `reach := .global`), concrete 6-input witness `k2_concrete_witness`, and launch-parameter negative controls directly on `K2AllGather.program`: `k2_neg_self_put_race` (`DISPATCH_BLOCK_NUM = 3`, reachable S4 `DataRace`) and `k2_neg_missing_peer` (`DISPATCH_BLOCK_NUM = 1`, missing peer slice). All theorems pass `#axiomsClean` and `#print_trust_assumptions: none`.
- **Scope disclosure:** Project-authored port proved on a reduced 3-rank intra-node ring (`WORLD_SIZE = 3`, `M_PER_RANK = 1`, `N = 2`, `DISPATCH_BLOCK_NUM = 2`, `SIGNAL_TARGET = 1`, `THREADS = 128`, `dtype = "float16"`) using the bench-local AST lowerer in `Common.lean` (`T.sync_threads` emits no runtime instruction under A5(a) CTA abstraction while verified via `TileLangSync.blockBarrier`; CTA actors run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64). Status: `unsigned` (`no-run` GPU).
- **Remaining `#2587` follow-up:** T05 (K10/K11) and local TileLang K5/K7/K9 ports remain for a separate follow-up PR on [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587).
- **GPU batch (prepared, `[gpu]` pending coordinator request):** [`experiments/interp_gpu/batches/tilescale-t02-allgather-001`](../../../../experiments/interp_gpu/batches/tilescale-t02-allgather-001/README.md) runs on a 2-GPU H800 NVLink pair (`WORLD_SIZE = 2`, `16 × 64` — different geometry from the reduced 3-rank proved instance), judges offline against the port's pure-Python reference, and uses an unmodified-kernel launch-parameter negative control (`DISPATCH_BLOCK_NUM = 0`, not a source mutant of `k2_neg_*`).
