# `t06-fallback-barrier-002` — K15/K16 Non-Atomic Fallback Barrier and the T06 `n`-Word Host Allocation

Protocol-1 distributed GPU batch superseding `t06-fallback-barrier-001` for Issue `#2532` (judgement `7910214146`; original Issue `#2496`, owner list 63 item 7). Identical to `t06-fallback-barrier-001` except per-test `timeout_s: 900` (batch `timeout_s: 1800`) because at `300 s` repeat 10 of `two_n_word_control` reached the cumulative per-test deadline after ~30 s per launch × 10. `t06-fallback-barrier-001` is left untouched.
Measurements are pending; only a completed GPU result bundle at the merged
request commit supplies empirical hardware evidence. No file under
`experiments/interp_gpu/reports/` is created until a judged GPU result bundle
exists.

## Purpose and Ledger Links

This batch tests the unrepaired T06 host allocation finding recorded in
[TargetLedger.md](../../../../documents/TargetLedger.md) on rows **K15**
(`barrier_all_intra_node_non_atomic_block`, `CO:184`) and **K16**
(`_barrier_all_intra_node_non_atomic_once_block`, `CO:172`), tracked as Finding
**F05** in [FindingRecords.md](../../../../documents/dist/FindingRecords.md) and
proved in Lean as `k15_host_n_word_allocation_oob`
([Tutorial06FallbackBarrier.lean](../../../../tests/lean/dist/Tutorial06FallbackBarrier.lean)),
`k15Round_bank1_oob_host_n`
([FallbackBarrier.lean](../../../../bench/dist/tutorials/T06/Proofs/FallbackBarrier.lean)),
`k15RoundN_bank1_oob_host_n`
([FallbackBarrierN.lean](../../../../bench/dist/tutorials/T06/Proofs/FallbackBarrierN.lean)),
and `host_extent_client`
([Fallback.lean](../../../../bench/dist/tutorials/T06/Proofs/Fallback.lean)):

- In the pinned T06 host ([06-inter-node-reduce-scatter.py](../../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py),
  `T06:223`) and barrier context ([common_ops_fallback.py](../../../../bench/dist/tutorials/T06/common_ops_fallback.py),
  `CO:238-243`), `BarrierAllContext(True)` allocates `symm_barrier` with only
  **`n = num_local_ranks`** `int32` words (`nvshmem_create_tensor((self.num_local_ranks,), torch.int32)`).
- When `supports_p2p_native_atomic()` returns `False`, `barrier_all_on_stream`
  (`CO:250-262`) launches K15 (`barrier_all_intra_node_non_atomic_block`,
  `CO:184-196`), which documents a precondition of at least `2 * n` `int32`
  words and calls K16 twice per invocation: bank 0 on `symm_flags` (offsets
  `[0, n)`) and bank 1 on `symm_flags + num_ranks` (offsets `[n, 2n)`), then
  increments `ctx.target_value` (`1 -> 2 -> 3`).

## Platform, Allocation, and Scheduling

- **Platform requirements:** `mode: "dist"`, `ranks: 2`, `nodes: 1`, `sm: 90`
  (2× H800), `env: "triton-dist"` (Triton-distributed `7908e4ea`),
  `launcher: "triton-dist"`, `supersedes: "t06-fallback-barrier-001"`.
- **Exclusive pair: no, no timing** — this batch performs no timing measurements and uses
  `<1 GiB` per GPU, so it may run on a partially occupied NVLink pair per owner
  list 63 item 5.
- **Repeats and timeouts:** **10 fresh repeats** per test (`2` consecutive
  `barrier_all_on_stream` rounds per repeat), per-test `timeout_s: 900`, batch
  `timeout_s: 1800`.
- **DL-03 platform evidence:** [judge.py](judge.py) enforces
  `platform_facts.require_platform` on every result bundle.

## Harness-Only In-Memory Dispatch Patch and Pinned Sources

[harness.py](harness.py) verifies every SHA-256 digest below before initializing
distributed state or launching any kernel (using `importlib.import_module` +
`verify_pinned_module` for installed `triton_dist` modules):

| File / module | Role | Pinned SHA-256 |
| --- | --- | --- |
| [common_ops_fallback.py](../../../../bench/dist/tutorials/T06/common_ops_fallback.py) | Vendored T06 K15/K16 and `BarrierAllContext` / `barrier_all_on_stream` excerpt (`CO:171-196,227-262`) | `fdd22a5e98e19a467746809857bceb1d9ad4d2bb7b5a1cee3f68e48240f36698` |
| [06-inter-node-reduce-scatter.py](../../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py) | Vendored pinned T06 host (`T06:223`, `T06:344`) | `c1ce47290b0d0795b73bae0a65027684985824383e26b3822134c152aa70b8c1` |
| `triton_dist/utils.py` (`7908e4ea`) | Installed runtime module | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| `triton_dist/kernels/nvidia/common_ops.py` (`7908e4ea`) | Installed runtime module containing `BarrierAllContext`, `barrier_all_on_stream`, K15, and K16 | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |

To force `barrier_all_on_stream` onto the K15/K16 non-atomic fallback branch on
an H800 NVLink pair (`sm_90`), [harness.py](harness.py) applies a **harness-only
in-memory monkeypatch** setting `supports_p2p_native_atomic -> False` on the
loaded `common_ops` and `triton_dist.utils` modules (restored unconditionally
via `ExitStack` on exit; no repository or installed file is ever modified on
disk). Transparent launch observers and the `dispatch` output tensor verify on
every repeat that:

1. The unmodified `common_ops.BarrierAllContext(True)` allocates `n = 2` `int32`
   words (`host_ctx_alloc_words == 2`).
2. `supports_p2p_native_atomic()` returns `False` (`0`) during dispatch and is
   queried once per barrier round (`2` times).
3. `barrier_all_intra_node_non_atomic_block` (K15) executes `2` times and
   `barrier_all_intra_node_atomic_cas_block` (K11) executes `0` times.
4. `ctx.target_value` starts at `1` and ends at `3`.

## Tests and Pre-Run Predictions

Both tests allocate one contiguous symmetric `int32` backing buffer of length
`alloc_words + 6` via `nvshmem_create_tensor`, initialize `backing[:alloc_words]`
to `0` and `backing[alloc_words:]` to distinct nonzero guard canaries
`[999001, 999002, 999003, 999004, 999005, 999006]`, synchronize with
`nvshmem_barrier_all_on_stream` before launching K15, assign
`ctx.symm_barrier = backing[:alloc_words]`, execute 2 consecutive calls to
`common_ops.barrier_all_on_stream(ctx, stream)`, and snapshot `flags_final` and
`guard_final`.

| Test ID | `symm_barrier` view (`alloc_words`) | Guard words (`guard_words = 6`) | Predicted outcome (stated before run) | Ledger / Lean reference |
| --- | --- | --- | --- | --- |
| `t06_fallback_barrier/n_word_oob_repro` | `backing[:2]` (`n = 2`, matching pinned T06 host `BarrierAllContext(True)`) | `backing[2:8]` immediately after `n` | **`guard_overwritten_as_modeled`:** K15 bank 1 (`symm_flags + 2`) writes past `n = 2`, overwriting guard words `0..1` (offsets `[2, 3]`) from `[999001, 999002]` to `[2, 2]` on both ranks across all 10 repeats while guard words `2..5` stay `[999003..999006]` | K15 (`CO:184`), K16 (`CO:172`), Finding F05, `k15_host_n_word_allocation_oob`, `k15Round_bank1_oob_host_n`, `k15RoundN_bank1_oob_host_n` |
| `t06_fallback_barrier/two_n_word_control` | `backing[:4]` (`2n = 4`, matching K15 documented `num_ranks * 2` precondition) | `backing[4:10]` immediately after `2n` | **`pass`:** clean 2-round barrier completion (`flags_final = [2, 2, 2, 2]`), all 6 guard words untouched at `[999001..999006]`, zero flakiness across all 10 repeats | K15 (`CO:187-191`), `k15TwoRound_barrier_hb`, `k15Round_flags_within_2n`, `k15RoundN_flags_within_2n` |

## Offline Judge Verdicts and `#1709` Candidate Boundary

[judge.py](judge.py) classifies each completed protocol-1 bundle into one of
five batch verdicts:

- **`oob_reproduced_with_clean_control` (exit `0`):** `n_word_oob_repro`
  overwrites guard words `0..1` (offsets `[2, 3]`) to `2` with `0` writes past
  `2n` across all `10` repeats × `2` ranks AND `two_n_word_control` passes with
  `0` guard overwrites and `0` flakiness across all `10` repeats × `2` ranks,
  with valid DL-03 platform metadata and verified K15 fallback dispatch.
  Supplies **`#1709` observed-failure evidence** for
  `k15_host_n_word_allocation_oob` on the recorded platform.
- **`oob_not_reproduced` (exit `1`):** control passes cleanly and repro
  completes cleanly with verified K15 fallback dispatch, but `0` guard words are
  overwritten in `n_word_oob_repro`.
- **`control_violation` (exit `1`):** `two_n_word_control` observes guard-word
  corruption or flakiness across repeats.
- **`inconclusive` (exit `1`):** either test has `short_repeats` (`< 10` clean
  ok repeats).
- **`error` (exit `1`):** compile error, runtime error, timeout, `skipped_env`,
  `input_mismatch`, untouched protocol-1 sentinel (`0x80000000`), dispatch/flag/
  topology protocol error, or unexpected guard corruption past `2n`.
- **`BundleError` (exit `2`):** missing `DONE`, corrupt JSON, wrong `batch_id`
  or `--request-commit`, missing/invalid DL-03 platform metadata, or corrupt
  tensor files.

**Interpretation boundary:** empirical GPU evidence only. Out-of-bounds bank-1
stores are intentionally contained inside a harness-allocated symmetric guard
buffer (no claim of live heap corruption under the upstream host is made). A
clean `two_n_word_control` on H800 does not discharge A8 or prove correctness of
any T06 configuration running K15 on hardware without native P2P atomics. No
floating-point claim is made.

## Offline Judging and Self-Test

```sh
python3 -B -m unittest discover \
    -s experiments/interp_gpu/batches/t06-fallback-barrier-002 -p 'test_*.py' -v
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t06-fallback-barrier-002/judge.py \
    <bundle-dir> --request-commit <40-hex>
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution and DL-03 platform metadata rules and
[T06 REPORT.md](../../../../bench/dist/tutorials/T06/REPORT.md) for K15/K16
findings and proofs.
