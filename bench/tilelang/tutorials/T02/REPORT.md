# TileScale Tutorial 02 (K2) — Intra-Node AllGather

Parts 1 and 2 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Project-authored port targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; the pinned upstream TileScale tree has no such tutorial; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Files

- Python source: [intra_node_allgather.py](intra_node_allgather.py) (`all_gather_2d_put_block_kernel`, pure-Python reference `reference_intra_node_allgather`)
- Lean reference: [References/K2AllGather.lean](References/K2AllGather.lean), re-exported by [References.lean](References.lean)
- Shared per-agent TileScale front end: `VeriTile/TileLang/Scale/ResolverProgram.lean` (`Nested.programWithPutBlock` / `Nested.threadLaunchWithPutBlock`), `VeriTile/TileLang/Scale/PutBlockCut.lean`, `ScaleArgs.ofProgram`, and `Program.threadBody` (no `bench/tilelang/tutorials/Common.lean` dependency)
- S4 correctness & negative-control proofs: [Correct.lean](Correct.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 4-rank repaired reference plus self-put control, and 6 single-edit negative mutations)

## Protocol and Correspondence with Repaired T02

Mirrors the repaired device push phase of Triton-distributed T02 ([02-intra-node-allgather-fixed.py](../../../dist/tutorials/T02/02-intra-node-allgather-fixed.py)):

- Host stages each rank's `(M_PER_RANK, N)` slice into `ag_buffer[rank * M_PER_RANK : (rank + 1) * M_PER_RANK, :]`, clears `signal_buffer`, sets the self-ready flag `signal_buffer[rank] = SIGNAL_TARGET`, and runs a host barrier.
- Device kernel launches `WORLD_SIZE` CTAs with `DISPATCH_BLOCK_NUM = WORLD_SIZE - 1` so only remote peers `peer = (rank + pid + 1) % world_size` are targeted (never a self-put, avoiding the original T02 dispatch self-overlap race).
- Each active CTA transfers `M_PER_RANK * N` elements via `T.put_block(T.address_of(ag_buffer[rank * M_PER_RANK, 0]), T.address_of(ag_buffer[rank * M_PER_RANK, 0]), M_PER_RANK * N, dst_pe=peer)`, joins via `T.sync_threads()`, and has thread 0 release `signal_buffer[rank] = SIGNAL_TARGET` on `dst_pe=peer` at system scope (`T.st(..., scope="sys", sem="release", dst_pe=peer)`).
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status, Scope Disclosure, and Pending Work

- **Complete (Parts 1 & 2, migrated onto the shared per-agent TileScale front end under `#2774`):**
  - Verbatim `tilescale { ... }` Lean quotation, `program_accepted`, `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
  - Shared-front-end S4 proof in [Correct.lean](Correct.lean) lowered directly from `References.K2AllGather.program` via `Program.bind` + `ScaleArgs.ofProgram` + `Program.threadBody` + `Nested.threadLaunchWithPutBlock` (`Nested.programWithPutBlock` + `PutBlockCut.resolvePutBlock`, **zero** `Common.lean` import):
    - Front-end binding & lowering: `k2Spec_repaired_valid`, `k2ThreadBody_repaired`, `k2Args_ofProgram_repaired`, `k2_putBlock_elems` (showing thread `t = 0` owns elements `0..7` and thread `t = 1` owns elements `8..15` across two 16-byte chunks of 8 `float16` elements).
    - Positive S4 & S7 theorems on `k2CursorLaunch 2 w` (`reach := .global`, zero `CountingEdge`s): `k2_soundLaunch`, `k2_drf`, `k2_no_fault`, `k2_post` (against S7 `VeriTile.Dist.allGather`), `k2_signal_publishes_payload` (multi-thread CTA barrier publication invariant: once thread 0 issues its system-scope release `T.st`, all 16 payload cells from both thread 0 and thread 1 are written and happen-before the signal store via `PO` or `PO ; RoundEdge ; PO`), `k2_implementsAll_completes` (`ImplementsAll ∧ Completes`), and concrete 48-element input witness `k2_concrete_witness`.
    - Four negative controls:
      1. `k2_neg_self_put_refused` (`DISPATCH_BLOCK_NUM = 3`): shared front end refuses the self-put with `.error "put_block ranges are not disjoint"`.
      2. `k2_neg_missing_peer` (`DISPATCH_BLOCK_NUM = 1`): shared-front-end launch completes cleanly with a missing peer slice (`¬ K2Result`).
      3. `k2_neg_no_sync_premature_signal` (semantic control on `k2NoSyncLaunch`, passes `Nested.programWithPutBlock` via `k2NoSync_frontend_ok`): deleting `T.sync_threads()` reaches a state where `signal_buffer[1, 0] = 1` while thread 1's payload cell `ag_buffer[1, 8]` still holds stale `0`.
      4. `k2_neg_gpu_scope_no_cross_rank_sync` (semantic control on `k2GpuScopeLaunch`, passes `Nested.programWithPutBlock` via `k2GpuScope_frontend_ok`): weakening `scope="sys"` to `scope="gpu"` on `T.st` lowers cleanly yet admits no cross-rank `SyncEdge` against any peer-rank acquire.
    - All headline theorems pass `#axiomsClean` (standard base only) and `#print_trust_assumptions: none`.
- **Scope disclosure:** Project-authored port proved on a reduced 3-rank intra-node ring (`WORLD_SIZE = 3`, `M_PER_RANK = 1`, `N = 16`, `DISPATCH_BLOCK_NUM = 2`, `SIGNAL_TARGET = 1`, `THREADS = 2`, `dtype = "float16"`) through the shared per-agent TileScale front end (`Nested.threadLaunchWithPutBlock` / `Nested.programWithPutBlock` + `PutBlockCut.resolvePutBlock`). Both threads per CTA are non-empty (`c = 8` elements per 16-byte chunk), synchronize at `T.sync_threads()` through the rostered 2-thread CTA phase barrier (`k2Roster`), and gate `T.st` on `tx == 0`. Status: `unsigned` (`no-run` GPU).
- **Remaining `#2587` follow-up:** T05 (K10/K11) and local TileLang K5/K7/K9 ports remain for a separate follow-up PR on [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587).
- **GPU batch (prepared, `[gpu]` pending coordinator request):** [`experiments/interp_gpu/batches/tilescale-t02-allgather-001`](../../../../experiments/interp_gpu/batches/tilescale-t02-allgather-001/README.md) runs on a 2-GPU H800 NVLink pair with a distinct geometry (`WORLD_SIZE = 2`, `M_PER_RANK = 16`, `N = 64`) rather than the bumped reduced Lean instance (`WORLD_SIZE = 3`, `M_PER_RANK = 1`, `N = 16`, `THREADS = 2`), judges offline against the port's pure-Python reference, and uses an unmodified-kernel launch-parameter negative control (`DISPATCH_BLOCK_NUM = 0`, not a source mutant of `k2_neg_*`). Status remains GPU-pending.
