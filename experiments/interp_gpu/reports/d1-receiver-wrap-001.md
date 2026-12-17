# D1 Receiver Int32 Ceiling Check on sm_90 (`d1-receiver-wrap-001`)

[GPU Issue #2004](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2004) · [Batch Issue #1936](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1936) · [Batch PR #1947](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1947) · [Candidate Issue #1924](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1924) · [Batch manifest](../batches/d1-receiver-wrap-001/batch.json) · [Harness](../batches/d1-receiver-wrap-001/harness.py) · [Judge](../batches/d1-receiver-wrap-001/judge.py) · [Unit tests](../batches/d1-receiver-wrap-001/test_judge.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: CONFIRMED, as predicted. Accepted as a GPU result** ([GPU issue #2004](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2004#issuecomment-7797975073), coordinator GPU judgement (delegated), 2026-12-17). The bundle [`results/d1-receiver-wrap-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/782590b36f18b4176a9f1149e8bc9a13792364c9/results/d1-receiver-wrap-001) is on `gpu-results` commit `782590b36f18b4176a9f1149e8bc9a13792364c9`, request commit `0aae830d3837c6f323d2c43e0cca8b07846dc3e2` (`0aae830d3`). The batch judge returns `confirmed` and exits `0` (`--json` gives the same verdicts and exits `0`). The control (`count` = 2³¹ − 1024) copies row zero (`copy observed`), and the candidate (`count` = 2³¹ − 1023) leaves all 12 sampled rows unchanged, with row zero still at `(−127, −127)` (`skip observed`). `gpurun check-platform` passes (`exit 0`), and both tests carry the DL-03 platform record for their single repeat and single rank. **On one H800, the pinned `cp_from_recv_buf` silently skips the whole copy at the candidate count**, raising no fault and writing nothing in any sampled row, matching `Receive.host_skipped`. This is shown only for the synthetic extreme split, through a direct kernel launch that bypasses the wrapper, the transport, and the optional barrier; the pinned caller's random generator never produces this split. This report does not classify it as an upstream issue or change the finding count; counting and `#1709` classification remain the coordinator's decision under the paper-scope rule. **Separate, uncounted observation:** in the control's informational samples, the control does not copy rows at or above 2³⁰ into place; those rows land at signed-wrapped negative offsets below both views, consistent with an int32 `row × H` product wrapping at 2³¹ elements. That observation is reported separately and does not affect the verdict.

## `d1-receiver-wrap-001` GPU result

- **Result bundle:** [`results/d1-receiver-wrap-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/782590b36f18b4176a9f1149e8bc9a13792364c9/results/d1-receiver-wrap-001) on `gpu-results` commit `782590b36f18b4176a9f1149e8bc9a13792364c9` (parent `b57b71cf3`, the `d4-ring-a21-a22-litmus-001` publication; ancestor of `gpu-results` head `1f7ec3dd6`): 19 files, 3,274 bytes, `DONE` present, manifest SHA-256 `c0923205539396e42cbc292639818d1692024c61203e4bf29955d76dcd87dc5a`. All 10 tensor files match the SHA-256 recorded in their `meta.json` (re-hashed on the development side, 0 mismatches).
- **Request:** commit `0aae830d3837c6f323d2c43e0cca8b07846dc3e2` (`0aae830d3`, ancestor of fork `main` `9841961a8`; the batch directory is identical at both commits). The issue body carries the three machine-read lines and has never been edited. The judge, the platform check, and the batch's unit tests (`test_judge.py`, 9 tests, all pass) ran under `python3 -I` from a source export of `0aae830d3`, outside the bundle.
- **Run and timing:** 2026-12-17, `05:02:52` to `05:03:01` UTC; `protocol: 1`, `mode: "compare"`, 1 repeat, 1 rank, `env_mismatch: []`, `limits_exceeded: []`, both tests `ok` (each with `meta.json`, `stdout.log`, an empty `stderr.log`, and the 5 outputs `rows`, `splits`, `source`, `before`, and `after`). Timing was `3.9 s` (`receiver/candidate`) and `5.1 s` (`receiver/control`) against `timeout_s: 600`, with no timeout and no fault; each stdout log has the 3 expected lines through `D1 synchronized`.
- **Environment (`env.json`):** 1 visible GPU, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`). (The GPU environment has NVSHMEM library `3.6.5` and bindings `0.3.0`, though this batch runs on a single GPU without an NVSHMEM launcher.)
- **Platform record (DL-03, `meta.json.platform`):** **present in both tests**, no `platform_error`. `devices` is `[0]` (no device pair), so `cudaDevP2PAttrNativeAtomicSupported` and `nvlink` are `{}` (the required set), and `nvshmem_transport` is `null` (as required without an NVSHMEM launcher). 1 repeat × 1 rank checked in each test. `gpurun check-platform` passes (**exit 0**, no output; a negative control on a missing bundle exits `2`).
- **Physical GPU:** GPU 3 (`CUDA_VISIBLE_DEVICES=3`, `GPURUN_NODES=1`, with 81,103 MiB free and no other compute processes at launch). The bundle records only CUDA-visible index `[0]`.
- **Judge:** `python3 -I experiments/interp_gpu/batches/d1-receiver-wrap-001/judge.py <bundle> --request-commit 0aae830d3837c6f323d2c43e0cca8b07846dc3e2` exits `0`, and also exits `0` with `--json` (the judge adds `scripts/` to its own path).

## Per-test judge verdicts

| Test | `count` (`splits`) | Row zero: source → before → after | Rows, splits, sentinels | Judge verdict | Predicted (`#2004` body, REPORT `#1936`) |
| --- | --- | --- | --- | --- | --- |
| `receiver/control` | 2³¹ − 1024 (`[2147482624, 0]`) | `(1, 2)` → `(−127, −127)` → **`(1, 2)`** | exact rows and splits, no unwritten sentinel | **copy observed** | copy observed |
| `receiver/candidate` | 2³¹ − 1023 (`[2147482625, 0]`) | `(1, 2)` → `(−127, −127)` → **`(−127, −127)`**; `after` is byte-identical to `before` (`2a504d4a…`) | exact rows and splits, no unwritten sentinel | **skip observed** | skip observed |
| **Overall** | | | | **confirmed** | confirmed |

The `source` tensors are byte-identical between the two tests (`7aac5074…`), and so are the `before` tensors (`2a504d4a…`).

## Informational samples (separate, uncounted observation; not part of the verdict)

| Group | Sampled row | Control `after` | Candidate `after` |
| --- | --- | --- | --- |
| first tile edge | `1023`, `1024` | copied `(3, 4)`, `(5, 6)` | unchanged |
| sign boundary | 2³⁰ − 1 | copied `(7, 8)` | unchanged |
| sign boundary | 2³⁰ | **unchanged** `(−127)` | unchanged |
| tail | `count` − 1, `count` | **unchanged** `(−127)`, unchanged | unchanged |
| negative padding | −2³⁰, −2³⁰ + 1023, `count` − 1 − 2³¹ (`= −1025`) | **written** with the source at the same offsets: `(15, 16)`, `(17, 18)`, `(19, 20)` | unchanged |
| negative padding | `count` − 2³¹ (`= −1024`), `−1` | unchanged | unchanged |

In the control, row 2³⁰ − 1 is in place and rows 2³⁰ and `count` − 1 are not. The three written negative-padding rows are exactly rows 2³⁰, 2³⁰ + 1023, and `count` − 1, each moved by −2³¹ elements; the first row past `count` is not written. This pattern fits an int32 `row × H` product that wraps once it reaches 2³¹ elements, in both the read from `recv_buf` and the write to `output`. It is inferred from samples. The harness's 2³¹-element padding kept these accesses inside allocated storage; with an unpadded allocation they would fall before both buffers. These are sampled rows only; the batch makes no full-memory claim.

The proofs already exclude this region: `ReceiveWhole` requires `(offset + trips × rows) × H ≤ 2³¹` for both the source and the destination. The control's count at `H = 2` violates both bounds, so this observation contradicts no proved statement. It aligns with the hazard named in the harness docstring ("An int32 product `row * H` … can go negative at row `2^30` even in the control") and refines the D1 [REPORT.md](../../../bench/dist/moe/all_to_all_single_2d/REPORT.md#receiver-ceiling-candidate-1936) line "Completion of this copy is unchecked": on hardware, the control's copy does not complete in place.

## Pinned source

Before allocating, [harness.py](../batches/d1-receiver-wrap-001/harness.py) hashes the loaded `triton_dist/kernels/nvidia/all_to_all_single_2d.py` against its pin and raises on mismatch. Both logs print `D1 allocate` after that check and both `stderr.log` files are empty, so the pin matched at run time (inferred from the logs). On the development side, the vendored repository copy hashes to the exact same digest.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| D1 | Original (`cp_from_recv_buf`, direct kernel launch) | [`all_to_all_single_2d.py`](../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py) (installed `triton_dist/kernels/nvidia/all_to_all_single_2d.py`, `7908e4ea`) | `a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6` |

## What this means

- **`#1936` acceptance item (3):** **met.** The batch (`#1947`) has been judged on hardware (`confirmed`); closing `#1936` is the coordinator's decision.
- **D1 ledger row ([TargetLedger.md](../../../documents/TargetLedger.md)):** Updated to cite `d1-receiver-wrap-001` (`#2004`, `gpu-results` `782590b36`) as confirmed on one H800 for the synthetic split through a direct kernel launch, while keeping it excluded from the finding count pending the coordinator's decision on counting and `#1709` classification, and recording the control-row int32 placement from row 2³⁰ as a separate, uncounted observation.
- **`#1677–#1691`:** Nothing to refer (no floating-point tolerance question).

## What is not shown

| Claim | What the bundle shows |
| --- | --- |
| At `H = 2`, `W = 2`, `MAX_M = 2³¹ − 1023`, and int32 splits `[2³¹ − 1023, 0]`, the compiled CTA zero exits without copying | Yes, on one H800, 1 run. The sampled rows are unchanged and no fault occurs. |
| The adjacent control copies | The sampled rows `0`, `1023`, `1024`, and 2³⁰ − 1 are copied in place. The sampled rows 2³⁰ and `count` − 1 are not (see informational samples above). |
| A full-memory "no write" for the candidate | **Not shown.** 12 sampled rows only. |
| The wrapper path (`all_to_all_single_2d` → `cp_from_recv_buf`, default `IS_INTRA_NODE`, transport, barrier) | **Not covered.** Direct kernel launch with `IS_INTRA_NODE=False`. |
| A real caller reaches these magnitudes | **Not shown.** The int32 dtype comes from the pinned caller; the split magnitudes are synthetic. |
| Paper finding count or upstream issue classification | **Not claimed.** Counting and `#1709` classification remain the coordinator's decision under the paper-scope rule. |

## Validation and replay

```sh
# CPU-only validation of manifest, harness helpers, and judge (9 unit tests):
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/d1-receiver-wrap-001 -p 'test_*.py'

# Replay the judgement of d1-receiver-wrap-001 (#2004): check out request commit 0aae830d3,
# extract results/d1-receiver-wrap-001 from gpu-results commit 782590b36, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/d1-receiver-wrap-001 <path-to-results/d1-receiver-wrap-001>
python3 -I experiments/interp_gpu/batches/d1-receiver-wrap-001/judge.py \
  <path-to-results/d1-receiver-wrap-001> --request-commit 0aae830d3837c6f323d2c43e0cca8b07846dc3e2
```
