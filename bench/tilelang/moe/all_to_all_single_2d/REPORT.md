# TileScale MoE D1 — `all_to_all_single_2d` (`#193`, K-M.14)

This directory contains a newly written TileScale implementation of MoE D1 (`all_to_all_single_2d`) matching the two-phase data flow of the repaired Triton-distributed D1 reference ([all_to_all_single_2d_fixed.py](../../../dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py)), together with verbatim `tilescale { ... }` quotations, AST-checked §5.5 primitive lowerings, a hand-written S4 event-level transcription, an S4 + S7 correctness bundle, a two-rank asymmetric witness, and two negative controls.

- **Implementation:** [all_to_all_single_2d_tilescale.py](all_to_all_single_2d_tilescale.py)
- **Quotations & S4 launch transcription:** [Kernels.lean](Kernels.lean)
- **S4 + S7 proofs & negative controls:** [Proofs.lean](Proofs.lean)
- **Source correspondence checker:** [check_sources.py](check_sources.py)
- **Public test client:** [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean)

## Source status, TileScale pin (`71e71457`), and hand-written transcription (`#1606`)

Pinned TileScale (`71e71457d40ed6e6a2dad297936bfdbff21d104b`, API pin) has no `all_to_all_single_2d` source file (recorded as a source-evidence gap in [targets.tsv](../../../../scripts/census/targets.tsv) and [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md#distributed-moe-ports)). Accordingly, [all_to_all_single_2d_tilescale.py](all_to_all_single_2d_tilescale.py) is a newly written TileScale port authored in this repository to match D1's slotted-send then compact-unpack data flow, targeting TileScale pin **`71e71457`** (`71e71457d40ed6e6a2dad297936bfdbff21d104b`) as **evidence only** (`documents/TargetLedger.md`).

- **Pin boundary (`71e71457` vs `9ba8a605`):** this kernel targets `71e71457` only and does **not** run at the DeepEP v1 pin `9ba8a605` (`9ba8a605d347f600a95d0275e2639cb00122c084`), where `T.wait_eq` accepts no `scope` or `semantics` keyword arguments.
- **Bridge non-coverage:** the DeepEP v1 bridge assumption `deepep_v1_calls_read_by_main_rows` does **not** cover these calls.
- **TileScale `71e71457` call conventions (enforced by [check_sources.py](check_sources.py)):**
  - Every cross-rank `T.st` passes `dst_pe=<peer>` explicitly (`dst_pe=tgt_rank` in `all_to_all_single_2d_send`, `dst_pe=pid` in `cp_from_recv_buf`); omitting `dst_pe` defaults to local PE (`dst_pe=-1`).
  - `T.put_block` takes `(T.address_of(src), T.address_of(dst), HIDDEN_DIM, dst_pe=...)` — source FIRST, destination SECOND, with compile-time constant element count `HIDDEN_DIM` inside a per-row `for row in T.serial(n_rows):` loop (never bytes, never a runtime tensor expression).
  - `T.st` and `T.wait_eq` apply `address_of` internally and take the indexed buffer element directly (`sync_flags[rank]`, `sync_flags[pid]`, `done_flags[rank]`, `done_flags[pid]`), without an outer `T.address_of(...)`.

TileScale front-end admission (`#1606`, admitting parsed `tilescale { ... }` communication calls inside `Program.accepted`) landed on 2026-12-20 via [#2375](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2375); lowering an admitted program to a `Dist.Launch` is not implemented. Therefore:

1. Both `@T.prim_func` factories (`all_to_all_single_2d_send` and `cp_from_recv_buf`) are quoted verbatim through the public `tilescale { ... }` parser in [Kernels.lean](Kernels.lean) (`sendProgram`, `recvProgram`), checked for exact Python AST correspondence and `71e71457` call conventions against [all_to_all_single_2d_tilescale.py](all_to_all_single_2d_tilescale.py) by [check_sources.py](check_sources.py) (with 8 single-edit rejection controls), and checked against the E-TS5 noncoherent-load gate (`programs_noncoherent_ok`).
2. The S4 distributed `Launch` (`launchCfg` / `launch` in [Kernels.lean](Kernels.lean)) is a **hand-written transcription**, reviewed by hand against [all_to_all_single_2d_tilescale.py](all_to_all_single_2d_tilescale.py); [check_sources.py](check_sources.py) checks the `tilescale { ... }` quotations against that file, and kernel-proved theorems `parsed_sync_calls_lower` and `put_block_lowers_to_plain_ld_st` tie the quoted calls to the emitted events (zero `#guard`-only claims).

## Data flow matching D1

The two `@T.prim_func` kernels mirror the repaired D1 two-phase layout:

1. **Phase 1 — `all_to_all_single_2d_send`:**
   - Grid `(NUM_SM,)`, each CTA `bx` iterates `for tgt_rank in T.serial(bx, world_size, NUM_SM):`.
   - Computes the exclusive prefix sum `input_row_start = sum_{k < tgt_rank} input_splits[k]` and slice length `n_rows = input_splits[tgt_rank]`.
   - Iterates `for row in T.serial(n_rows):` and copies each row of compile-time constant `HIDDEN_DIM` BF16 elements from local `send_buf[input_row_start + row, 0]` to peer `tgt_rank`'s slotted buffer `recv_buf[rank * MAX_M + row, 0]` via `T.put_block(T.address_of(send_buf[...]), T.address_of(recv_buf[...]), HIDDEN_DIM, dst_pe=tgt_rank)`.
   - Calls `T.sync_threads()`, then lane 0 (`if tx == 0:`) publishes a system-scope release flag `T.st(sync_flags[rank], 1, scope="sys", sem="release", dst_pe=tgt_rank)`.
2. **Phase 2 — `cp_from_recv_buf`:**
   - Grid `(WORLD_SIZE,)`, CTA `pid` unpacks source slot `pid`.
   - Lane 0 waits with system-scope acquire on `T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")`, followed by `T.sync_threads()`.
   - Computes `output_row_offset = sum_{k < pid} output_splits[k]` and `n_rows = output_splits[pid]`.
   - Iterates `for row in T.serial(n_rows):` and copies each row of compile-time constant `HIDDEN_DIM` BF16 elements from local `recv_buf[pid * MAX_M + row, 0]` into compact `output[output_row_offset + row, 0]` via local `T.put_block(T.address_of(recv_buf[...]), T.address_of(output[...]), HIDDEN_DIM, dst_pe=-1)`.
   - Calls `T.sync_threads()`, then lane 0 completes the trailing reuse-synchronization handshake matching D1's trailing barrier: `T.st(done_flags[rank], 1, scope="sys", sem="release", dst_pe=pid)` followed by `T.wait_eq(done_flags[pid], 1, scope="sys", semantics="acquire")`.

## Primitive inventory (§5.5 & `TileScaleSubset.md`)

All primitive readings refer to [PrimitiveSources.md §5.5](../../../../documents/dist/PrimitiveSources.md#55-tilescale-kernel-side) and [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md).

| TileScale call | Role in kernel | S2 / `VeriTile.TileLang.Scale` row | Evidence & treatment |
| --- | --- | --- | --- |
| `T.get_rank()`, `T.get_num_ranks()` | Rank and world-size queries | `Rows.TileScale.get_rank`, `get_num_ranks` (`Scale.Comm.get_rank_eq_dl`, `get_num_ranks_eq_dl`; no event) | E-TS2, documented |
| `T.put_block(src, dst, size, dst_pe=...)` | Peer-remapped scatter (`dst_pe=tgt_rank`) and local unpack (`dst_pe=-1`) | `Rows.TileScale.put_block` (`Scale.Comm.copy_lane_eq_ld_st`: plain per-cell load then store) | E-TS1, E-TS3, W1 |
| `T.address_of(...)` | Address operand constructor for `T.put_block` | No distributed event | [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md) |
| `T.st(flag, 1, scope="sys", sem="release", dst_pe=...)` | Publish per-peer `sync_flags` and `done_flags` | `Scale.Mem.lower .tileScale71e7145 .st "sys" "release"` → `.access .store flag (.atomic .sys .release)` | E-TS5, E-TS13, A1(c), A8 |
| `T.wait_eq(flag, 1, scope="sys", semantics="acquire")` | Acquire per-peer `sync_flags` and `done_flags` | `Scale.Comm.lowerWait .eq "sys" "acquire"` → `.wait (.word flag) .eq 1 (.atomic .sys .acquire)` | E-TS6, E-TS13, A1(c), A8 |
| `T.sync_threads()` | Whole-block synchronization between `T.put_block` and lane-0 `T.st`/`T.wait_eq` | Intra-CTA barrier under A5(a) (abstracted in the CTA-level launch model) | E-TS15, A5(a) |

`T.barrier_blocks` is intentionally not used: under E-TS8 it emits a system-scope release on entry and no acquire on exit, so it does not order peer reads after the rendezvous on its own. NVSHMEM calls are not used (E-TS1: TileScale peer operations use CUDA IPC/VMM mappings and do not call NVSHMEM).

## Verification and two-rank witness

- **Parametric S4 + S7 correctness (`launch_correct` in [Proofs.lean](Proofs.lean)):** for arbitrary `p : Params` (`p.FitsCapacity`, `0 < p.H`), arbitrary `w : CellWrites`, and cleared initial flags (`FreshFlags p.W init`) under TileScale's single-node peer-visible memory (`reach := .global`, E-TS1, with no NVSHMEM events), proves `SoundLaunch`, `DRF` (zero `CountingEdge`s; every `recv_buf` conflict is ordered by the 3-hop chain `sendStore` → PO → `sync_flags` `sys`-release → `SyncEdge.hb_of_readsFrom` → `sync_flags` `sys`-acquire → PO → `recvLoad`), fault freedom (`¬ Fault`), `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against signed S7 `AllToAllV p.slottedLayout` (on `"recv_buf"`), signed S7 `AllToAllV p.compactLayout` (on `"output"`), exact physical cell equalities, `sync_flags` / `done_flags` completion (`= 1`), and frame preservation on untouched cells.
- **Concrete two-rank asymmetric witness (`twoRank_asymmetric_witness` in [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean)):** instantiates `W = 2, M = 3, H = 2` with asymmetric splits `[[1, 2], [3, 0]]` (covering self-route, cross-rank multi-row routes, and the empty `n_rows = 0` route) and distinct non-zero BF16-representable payloads `[11, 13, 17, 19, 23, 29]` (rank 0) and `[31, 37, 41, 43, 47, 53]` (rank 1), proving exact post-exchange BF16 outputs across all 4 rows of rank 0 (`[11, 13], [31, 37], [41, 43], [47, 53]`) and both rows of rank 1 (`[17, 19], [23, 29]`), all `sync_flags` and `done_flags` equal to `1`, exterior sentinel preservation (`97`, `101`), and unused output tail preservation (`0`). All audited theorems pass `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).
- **Negative controls ([Proofs.lean](Proofs.lean), [TileScaleAllToAllSingle2D.lean](../../../../tests/lean/tilelang/TileScaleAllToAllSingle2D.lean)):**
  1. `noWait_dataRace_and_wrong_output` (`negative_dropped_wait_breaks_drf_and_output`): dropping `T.wait_eq(sync_flags[pid], 1, ...)` produces a completed two-rank run exhibiting both a concrete `DataRace` (`¬ DRF`) on rank 1's `recv_buf[0]` and stale output `0 ≠ 17`, violating signed S7 `AllToAllV`.
  2. `gpuScope_no_syncEdge_and_dataRace` (`negative_gpu_scope_breaks_drf`): weakening `scope="sys"` to `scope="gpu"` produces a completed two-rank run with a concrete cross-rank `DataRace` (`¬ DRF`) even when all senders finish before any receiver starts, because `.gpu` scope creates no cross-rank `SyncEdge`.

## Scope limits and deferred work

- **TileScale admission (`#1606`) without lowering:** `launchCfg` is a hand-written transcription, reviewed by hand against [all_to_all_single_2d_tilescale.py](all_to_all_single_2d_tilescale.py); [check_sources.py](check_sources.py) checks the `tilescale { ... }` quotations against that file, and `parsed_sync_calls_lower` / `put_block_lowers_to_plain_ld_st` tie the quoted calls to the emitted events. `#1606` admission landed via #2375; automated lowering from `tilescale { ... }` to `Dist.Launch` is not implemented.
- **Single-node peer-visible memory (E-TS1, A8):** TileScale peer operations cover intra-node CUDA IPC/VMM peer-visible allocations only, and cross-GPU system-scope atomics require platform support A8 (`p2p_native_atomic_supported`).
- **CTA-level abstraction (A5(a)):** `launch` models one CTA per `(s, d)` route (`NUM_SM = W`), with each `T.put_block` lowered to sequential per-cell plain load/store emissions; intra-CTA thread interleavings around `T.sync_threads()` (A5(a)) and `NUM_SM < W` multi-peer loops are not modeled here.
- **Single-call scope and dtype erasure:** single-call execution from cleared flags (`FreshFlags`); no floating-point arithmetic is performed (BF16 payload copy is observed through dtype-erased real projections).
- **GPU execution (separate batch):** this ticket ran no GPU batch; in the later batch `tilescale-moe-004` ([#2481](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2481), judged under [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197)) the four D1 entries passed on 2x H800 and agreed bit for bit with Triton-distributed D1. The batch judge of record exits 1 (FAIL) because the seven D2/D4 entries hit `compile_error`; they were rerun as [#2544](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2544). This is evidence, not a theorem.
