# Tutorials 05 and 07 on sm_90 (`dist-tutorials-002`)

[Issue #144](https://github.com/VeriInfra-Lab/VeriTile-2/issues/144) · [Batch](../batches/dist-tutorials-002/batch.json) · [Harness](../batches/dist-tutorials-002/harness.py) · [Judge](../batches/dist-tutorials-002/judge.py) · [Unit tests](../batches/dist-tutorials-002/test_dist_tutorials_002.py)

Status: **Awaiting GPU-side execution.** The protocol 1 `dist` manifest, per-rank
launch harness, development-side offline judge, and unit tests are ready in this
repository (`Refs #144`). No `results/dist-tutorials-002` bundle exists on
`gpu-results` yet. Once merged to `main`, GPU execution is triggered by opening
a `[gpu] dist-tutorials-002` announcement issue with label `gpu:request` under
the [GPU exchange protocol](../../../documents/GpuExchangeProtocol.md).

## Scope and pinned tutorial sources

This batch covers two distributed tutorials from Triton-distributed (`7908e4ea`)
on one NVLink pair (2 local ranks, `sm_90`, `triton-dist` environment, 5 fresh
repeats per test):

- **Tutorial 05 (intra-node reduce-scatter):**
  [`05-intra-node-reduce-scatter-fixed.py`](../../../bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py)
  (SHA-256 `417acfcb23b6ba3bd0d15d0c0d1160d820af02583382b731cc3e473799351881`).
  As documented in the [T05 report](../../../bench/dist/tutorials/T05/REPORT.md),
  the unmodified original references a `__main__`-scoped global `dtype` on line
  211 and raises `NameError` when `reduce_scatter_intra_node` is called from an
  imported harness; the fixed file changes only that one line to `input.dtype`.
- **Tutorial 07 (overlapping all-gather + GEMM):**
  [`07-overlapping-allgather-gemm-fixed.py`](../../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py)
  (SHA-256 `b65dedaed6d147c6b2a2cc9f7f4512e59feebd652a937872155ea211512e73bf`).
  As documented in the [T07 report](../../../bench/dist/tutorials/T07/REPORT.md),
  the unmodified original mixes CUDA device-scoped `dl.wait` with NVSHMEM
  signals, passes raw pointers with wrong arities to host helpers, and exits on
  single-node launches; the fixed file is the repaired single-family NVSHMEM
  producer/consumer variant (`publish_ready`, `put_segment_signal`, and
  per-tile `signal_wait_until` in `kernel_consumer_gemm_persistent`).

The harness verifies both SHA-256 digests before loading either module.

## Batch matrix

| Test ID | Tutorial | Ranks | Repeats | Input(s) | Output (per rank) | Sentinel | Model comparison rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `t05/exact_aligned` | T05 | 2 | 5 | `x`: `int8[2, 512, 64]` (normal, seed 5001, cast to `bf16`) | `reduced`: `bf16[256, 64]` | `0x7fcd` | Bitwise exact against S7 reduce-scatter |
| `t05/bf16_boundary` | T05 | 2 | 5 | `x`: `bf16[2, 514, 72]` (boundary, seed 5002) | `reduced`: `bf16[257, 72]` | `0x7fcd` | Protocol §7 gate vs rotated BF16 fold |
| `t07/aligned` | T07 | 2 | 5 | `A`: `fp16[2, 128, 64]` (seed 7001), `B`: `fp16[2, 128, 64]` (seed 7002) | `C`: `fp16[256, 128]` | `0x7ead` | Protocol §7 gate vs `allGatherGemm` |
| `t07/straddle_boundary` | T07 | 2 | 5 | `A`: `fp16[2, 129, 128]` (seed 7003), `B`: `fp16[2, 128, 128]` (seed 7004) | `C`: `fp16[258, 128]` | `0x7ead` | Protocol §7 gate vs `allGatherGemm` |

- `t05/exact_aligned` uses integers in `[-100, 100]` cast to `bf16`; every sum of
  two lies in `[-200, 200]`, which `bf16` represents exactly without rounding.
- `t05/bf16_boundary` exercises both a partial bottom row tile (`257 % 256 = 1`)
  and a partial right column tile (`72 % 64 = 8`) while preserving 16-byte TMA
  row-stride alignment (`72 * 2 = 144` bytes).
- `t07/straddle_boundary` exercises persistent multi-turn CTA execution
  (`NUM_SMS = 2`, 3 row tiles) and a straddling row tile (`rows = 129`,
  `BLOCK_M = 128`) whose consumer CTA waits on both ranks' ready signals across
  two `K` tiles (`K = 128`, `BLOCK_K = 64`).

## Sampled schedules and model-allowed output sets

Exhaustive schedule enumeration over the full GPU tile dimensions (`512 x 64`,
`514 x 72`, `256 x 128 x 64`, and `258 x 128 x 128` across concurrent producer,
barrier, and persistent consumer CTAs) is too large for exhaustive state-space
search. Instead, the model-allowed output sets combine:

1. **Signed all-schedules theorems:**
   - For T05, the signed `source_ordered_launch` / `source_model` proofs in the
     [T05 report](../../../bench/dist/tutorials/T05/REPORT.md) establish that
     every complete race-free schedule computes the unique S7 reduce-scatter
     output (`reduced[r] = sum_s x[s][r * rows : (r + 1) * rows]`), with
     rotated sender order `(r + 1) % R, ..., r` matching `kernel_ring_reduce`.
   - For T07, the signed `t07_implementsAll` / `t07_completes` proofs in the
     [T07 report](../../../bench/dist/tutorials/T07/REPORT.md) establish that
     every complete schedule computes the unique S7.1 `allGatherGemm` output
     (`C[r] = concat(A[0], ..., A[R - 1]) @ B[r].T`).
2. **Sampled explorer schedules:**
   When a variant permits multiple observable final states or an instance is
   explored with seeded random schedules via
   [`VeriTile.Dist.Explore.Sample.sampledFinals`](../../../VeriTile/Dist/Explore/Sample.lean)
   (`sampledFinals_sub`), the offline judge accepts an optional
   `--allowed-states <dir>` directory of explorer-exported `.tensor` states and
   merges them into each `(test, rank, output)` allowed set.

## Judging criteria and escalation policy

[`judge.py`](../batches/dist-tutorials-002/judge.py) checks every GPU bundle on
the development side (never on the GPU server):

- **Bundle integrity (exit code 2 on violation):** requires `DONE`, valid
  `manifest.json` (`protocol: 1`, `mode: "dist"`, `batch_id: "dist-tutorials-002"`,
  expected `--request-commit`, `limits_exceeded: false`, empty `env_mismatch`),
  `env.json` satisfying `requires`, regenerated input SHA-256 agreement,
  complete `runs` and `distinct` counts, and on-disk `.tensor` SHA-256/dtype/shape
  verification.
- **Model-set membership:**
  - `t05/exact_aligned`: every observed repeat on every rank must match a state
    in the model-allowed set **bitwise** (`exact_bytes: true`, zero ULP).
  - `t05/bf16_boundary`, `t07/aligned`, `t07/straddle_boundary`: every observed
    repeat on every rank must pass
    [`interp.compare`](../../../scripts/interp/compare.py) against at least one
    state in the model-allowed set (`footprint == 0`, `nan_inf == 0`,
    `gate == 0` under `|gpu - ref| <= 1e-2 + 1e-2 * |ref|`).
- **Per-tutorial verdicts and escalation (exit code 1 on mismatch/failure):**
  Each tutorial (`T05`, `T07`) receives an explicit verdict (`pass`, `escalate`,
  or `not_ok`). Any observed output outside the model-allowed set on any rank or
  repeat is recorded under `outside_model_set` with full comparison diagnostics
  and triggers `escalate: true` for user review.

## Current verdict table

| Tutorial | Test ID | GPU status | Distinct observed | Verdict | Escalation |
| --- | --- | --- | --- | --- | --- |
| T05 | `t05/exact_aligned` | pending GPU run | — | pending | — |
| T05 | `t05/bf16_boundary` | pending GPU run | — | pending | — |
| T07 | `t07/aligned` | pending GPU run | — | pending | — |
| T07 | `t07/straddle_boundary` | pending GPU run | — | pending | — |

## Offline verification and replay

Run the unit tests on the development host:

```sh
PYTHONPATH=scripts python3 -m unittest experiments/interp_gpu/batches/dist-tutorials-002/test_dist_tutorials_002.py
```

Once a GPU result bundle is published at `results/dist-tutorials-002` on
`gpu-results`, judge it on the development host:

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/dist-tutorials-002/judge.py \
    <path-to-results/dist-tutorials-002> --request-commit <40-hex-commit-sha>
```
