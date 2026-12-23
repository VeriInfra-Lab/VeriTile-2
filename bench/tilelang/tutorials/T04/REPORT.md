# TileScale Tutorial 04 (K6) — DeepSeek-Style Low-Latency All-to-All

Parts 1 and 2 of [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587). Project-authored port targeting the pinned TileScale API (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; the pinned upstream TileScale tree has no such tutorial; [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md), [PrimitiveSources.md §§5.5–5.6](../../../../documents/dist/PrimitiveSources.md)).

## Scope Boundary (BF16 Dispatch & Combine vs Optional Inline FP8)

This port covers the complete repaired BF16 Dispatch (`MODE = 0`) and Combine (`MODE = 1`) protocol of [04-deepseek-infer-all2all-fixed.py](../../../dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py) (`all_to_all_kernel`) and [bench/dist/tutorials/T04/Kernels.lean](../../../dist/tutorials/T04/Kernels.lean).

The optional `--online_quant_fp8` inline quantization branch of `04-deepseek-infer-all2all-fixed.py` lines 186–216 and 250–259 (which reinterprets a computed BF16 `data_src_ptr` via `tl.cast(data_src_ptr, tl.pointer_type(tl.float8e4nv))`) is not ported here: TileScale `71e71457` `T.Tensor` parameters do not expose raw computed-pointer element-type casts, matching the verified Triton-distributed K6 scope in [T04/REPORT.md](../../../dist/tutorials/T04/REPORT.md). Standalone FP8 quantization and dequantization belong to K8 and K9.

## Files

- Python source: [deepseek_infer_all2all.py](deepseek_infer_all2all.py) (`all_to_all_kernel`, pure-Python reference `reference_dispatch_combine`)
- Lean reference: [References/K6AllToAll.lean](References/K6AllToAll.lean), re-exported by [References.lean](References.lean)
- Shared AST-to-S4 engine: [../Common.lean](../Common.lean)
- S4 correctness, round-trip & negative-control proofs: [Correct.lean](Correct.lean)
- Source checker: [check_sources.py](check_sources.py) (`--self-test` verifies SHA-256 digest, verbatim Python-to-Lean AST equality, TileScale `71e71457` call conventions, Lean anchors, 3-rank 6-expert dispatch-combine round-trip reference on both double-buffer banks, and 7 single-edit negative mutations)

## Protocol and Correspondence with Repaired T04

- Grid: `WORLD_SIZE` CTAs; CTA `pid` handles traffic with peer `pid`.
- Both modes preserve the two added CTA barriers of repaired T04 (`04-deepseek-infer-all2all-fixed.py:233, 264`): an entry `T.sync_threads()` after local staging into symmetric buffers and before remote `T.put_block` calls, and an exit `T.sync_threads()` after all remote `T.put_block` calls and before thread 0's signal release.
- Every `T.put_block` uses compile-time constant element counts (`HIDDEN` per row inside `T.serial(num_rows_cur_block)`, and `EXPERTS_PER_RANK + 1` for the dispatch split header) with `T.address_of` on both `src` and `dst`.
- Exit handshake uses system-scope `T.st(signal[ACT_POS * WORLD_SIZE + rank], CALL_COUNT, scope="sys", sem="release", dst_pe=pid)` and `T.wait_eq(signal[ACT_POS * WORLD_SIZE + pid], CALL_COUNT, scope="sys", semantics="acquire")`, followed by `T.sync_threads()`.
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19) and no `T.ld(..., nc=True)` (E-TS5).

## Verification Status, Scope Disclosure, and Pending Work

- **Complete (Parts 1 & 2):**
  - Verbatim `tilescale { ... }` Lean quotation, `program_accepted`, `program_noncoherent_ok` (E-TS5), AST call-shape and §5.5 lowering checks (`parsed_sync_calls_lower`), and `check_sources.py --self-test`.
  - Bench-local AST-derived S4 proofs in [Correct.lean](Correct.lean) lowered directly against the run's initial state `init` from `References.K6AllToAll.program` via [../Common.lean](../Common.lean) reusing `#2595`/`#2655`'s argument, expression, and row lowerers (**not** `Scale.Cursor.program`, which cannot yet resolve `put_block`, `st`, or `wait_eq`; with constant shape-conditional folding in `Program.foldStaticParamConds`, leaving all kernel body statements untouched): `k6Spec_valid`, `k6_barriers_lower`, `k6_dispatch_body_eq`, `k6_combine_body_eq`, `k6_dispatch_implementsAll_completes` (exact BF16 token delivery + `splits_dst` headers + `signal = 2` under `K6DispatchMeta init ∧ K6FreshSignals init`), `k6_combine_implementsAll_completes` (exact restored BF16 rows + `signal = 2` under `K6CombineMeta init ∧ K6FreshSignals init`), `k6_roundTrip_correct` (composing any completed dispatch run with any completed combine run restores every original BF16 row verbatim), `k6_concrete_roundTrip_witness` (8 distinct BF16 inputs with populated `send_splits_cumsum` and `recv_offset` metadata across 1-row, 2-row, and 0-row asymmetric routes), and AST negative controls (one kind of change, applied to every matching site) `k6_neg_scope_gpu` and `k6_neg_volatile_wait`. All theorems pass `#axiomsClean` and `#print_trust_assumptions: none`.
- **Scope disclosure:** Project-authored port proved on one reduced 2-rank BF16 Dispatch (`MODE = 0`) and Combine (`MODE = 1`) instance (`WORLD_SIZE = 2`, `HIDDEN = 2`, `MAX_M = 2`, `NUM_TOT_EXPERTS = 2`, `CALL_COUNT = 2`, `ACT_POS = 0`, `THREADS = 128`, `dtype = "bfloat16"`, `reach := .global`) for **one fixed 1/1/2/0 asymmetric routing instance** (`K6DispatchMeta init` / `K6CombineMeta init`, not arbitrary dynamic split tables), lowered via the bench-local lowerer in `Common.lean` (`T.sync_threads` emits no runtime instruction under A5(a) CTA abstraction while all 4 barrier sites are lowered via `TileLangSync.blockBarrier`; CTA actors run at `tx = 0`; `T.put_block` expands to per-cell `.copy`; `T.serial` fuel 64). Inline FP8 quantization is outside TileScale `71e71457` scope. Status: `unsigned` (`no-run` GPU).
- **Remaining `#2587` follow-up:** T05 (K10/K11) and local TileLang K5/K7/K9 ports remain for a separate follow-up PR on [#2587](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2587).
- **GPU batch (prepared, `[gpu]` pending coordinator request):** [`experiments/interp_gpu/batches/tilescale-t04-all2all-001`](../../../../experiments/interp_gpu/batches/tilescale-t04-all2all-001/README.md) runs on a 2-GPU H800 NVLink pair (`HIDDEN = 64`, `MAX_M = 8`, `4` experts, two split tables, plus matched-geometry `xfe_t04_fixed_normal` matching `tutorials-repaired-001` `t04/fixed/normal` at `HIDDEN = 128`, `MAX_M = 16`, `8` experts — all larger than the reduced proved instance), judges offline against the port's pure-Python reference (and optionally bit-for-bit against `tutorials-repaired-001` via `--triton-bundle`), and uses an unmodified-kernel permuted-splits negative control (`deepseek_infer_all2all/negative_wrong_splits`, not a source mutant of `k6_neg_*`).
