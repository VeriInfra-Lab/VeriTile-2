# TileScale Tutorial 04 (K6) — DeepSeek-Style Low-Latency All-to-All

Part 1 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Authored project kernel targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Scope Boundary (BF16 Dispatch & Combine vs Optional Inline FP8)

This port covers the complete repaired BF16 Dispatch (`MODE = 0`) and Combine (`MODE = 1`) protocol of [04-deepseek-infer-all2all-fixed.py](../../../dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py) (`all_to_all_kernel`) and [bench/dist/tutorials/T04/Kernels.lean](../../../dist/tutorials/T04/Kernels.lean).

The optional `--online_quant_fp8` inline quantization branch of `04-deepseek-infer-all2all-fixed.py` lines 186–216 and 250–259 (which reinterprets a computed BF16 `data_src_ptr` via `tl.cast(data_src_ptr, tl.pointer_type(tl.float8e4nv))`) is not ported here: TileScale `71e71457` `T.Tensor` parameters do not expose raw computed-pointer element-type casts, matching the verified Triton-distributed K6 scope in [T04/REPORT.md](../../../dist/tutorials/T04/REPORT.md). Standalone FP8 quantization and dequantization belong to K8 and K9.

## Files

- Python source: [deepseek_infer_all2all.py](deepseek_infer_all2all.py) (`all_to_all_kernel`, pure-Python reference `reference_dispatch_combine`)
- Lean reference: [References/K6AllToAll.lean](References/K6AllToAll.lean), re-exported by [References.lean](References.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 3-rank 6-expert dispatch-combine round-trip reference on both double-buffer banks, and 7 single-edit negative mutations)

## Protocol and Correspondence with Repaired T04

- Grid: `WORLD_SIZE` CTAs; CTA `pid` handles traffic with peer `pid`.
- Both modes preserve the two added CTA barriers of repaired T04 (`04-deepseek-infer-all2all-fixed.py:233, 264`): an entry `T.sync_threads()` after local staging into symmetric buffers and before remote `T.put_block` calls, and an exit `T.sync_threads()` after all remote `T.put_block` calls and before thread 0's signal release.
- Every `T.put_block` uses compile-time constant element counts (`HIDDEN` per row inside `T.serial(num_rows_cur_block)`, and `EXPERTS_PER_RANK + 1` for the dispatch split header) with `T.address_of` on both `src` and `dst`.
- Exit handshake uses system-scope `T.st(signal[ACT_POS * WORLD_SIZE + rank], CALL_COUNT, scope="sys", sem="release", dst_pe=pid)` and `T.wait_eq(signal[ACT_POS * WORLD_SIZE + pid], CALL_COUNT, scope="sys", semantics="acquire")`, followed by `T.sync_threads()`.
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status and Pending Work

- **Complete in Part 1:** verbatim `tilescale { ... }` Lean quotation, `program_accepted` (`Program.accepted = true`), `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
- **Pending #2655 (step 2.5):** No hand-written S4 launch is added here. Per #2587, proofs wait for the TileScale per-agent front end (#2655) and will be proved directly on `References.K6AllToAll.program`.
- **Pending GPU batch (`[gpu]`):** A `[gpu]` request ticket (labelled `gpu:request`, under the `<= 4` open `gpu:request` cap) comparing TileScale K6 BF16 dispatch+combine against Triton-distributed T04 repaired BF16 — including at least one expected-fail control (e.g. dropped split-header put or wrong `ACT_POS`) — will be opened once these ports land on `main`.
