# D4 Ring Cross-Rank Handoff Litmus (A21 and A22) on sm_90 (`d4-ring-a21-a22-litmus-001`)

[GPU Issue #1998](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1998) · [Batch Issue #1590](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1590) · [Batch PR #1933](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1933) · [Field rename #1959](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1959) · [PR #1978](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1978) · [Batch manifest](../batches/d4-ring-a21-a22-litmus-001/batch.json) · [Batch README](../batches/d4-ring-a21-a22-litmus-001/README.md) · [Harness](../batches/d4-ring-a21-a22-litmus-001/harness.py) · [Kernels](../batches/d4-ring-a21-a22-litmus-001/kernels.py) · [Judge](../batches/d4-ring-a21-a22-litmus-001/judge.py) · [Unit tests](../batches/d4-ring-a21-a22-litmus-001/test_d4_ring_a21_a22_litmus_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: `observed_consistent` on all 5 tests. Accepted as a GPU result. No counterexample was observed** ([GPU issue #1998](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1998#issuecomment-7806810770), coordinator GPU judgement (delegated), 2026-12-17). The bundle [`results/d4-ring-a21-a22-litmus-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/b57b71cf3963b4821a8dc8cfcf9b4a52949a7100/results/d4-ring-a21-a22-litmus-001) is on `gpu-results` commit `b57b71cf3963b4821a8dc8cfcf9b4a52949a7100`, request commit `1de5635423be3fe6f983f52435884c20fe52ca2e` (`1de563542`). The batch judge reports `ok` for every test, `counterexample_observed` false everywhere, and exits `0` (`--json` gives the same verdicts and also exits `0`). `gpurun check-platform` passes (`exit 0`). Every test's `meta.json` carries the DL-03 platform record, and every repeat on both ranks of every test exited `0` (3 of 3). Each test ran 12,288 handoff trials (61,440 trials total) with 0 stale initial-sentinel cells, 0 protocol errors, and 0 warm-up mismatches. **The batch did not demonstrate sensitivity.** The negative control `a21_cumulative_fence/no_fence_control` (the pinned original's `release` counter with no writer fence) is also `observed_consistent`, with 0 stale initial-sentinel cells in 12,288 trials. Under the batch's own claim boundary (`#1933`), the `observed_consistent` results on the tests under assumption therefore show nothing about A21 or A22 on this platform. They cannot prove hardware ordering, and they do not discharge or narrow A21 or A22. Any change to A21 or A22 needs an owner decision. Nothing in this bundle is classified as an upstream finding or changes any finding class.

## `d4-ring-a21-a22-litmus-001` GPU result

- **Result bundle:** [`results/d4-ring-a21-a22-litmus-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/b57b71cf3963b4821a8dc8cfcf9b4a52949a7100/results/d4-ring-a21-a22-litmus-001) on `gpu-results` commit `b57b71cf3963b4821a8dc8cfcf9b4a52949a7100` (parent `e5b656f10`, the `d6-ag-group-gemm-001` publication; ancestor of `gpu-results` head `bdace53a1`): 58 files, 413,183 bytes, `DONE` present, manifest SHA-256 `0b5f351f1c9a174f2f6cbec3fcafa207cdef27690677ba0f6e68335641ff9e5e`. All 40 tensor files are named by the SHA-256 of their contents, and the set of files equals the set of output digests in each test's `meta.json` (re-hashed on the development side, 0 mismatches). Per the GPU-side publication comment, 75 IP address occurrences in 5 logs were replaced with `<ip>` for publication only.
- **Request:** commit `1de5635423be3fe6f983f52435884c20fe52ca2e` (`1de563542`, ancestor of fork `main` `57dd8fa54`; the batch directory is identical at both commits). The issue body carries the three machine-read lines and has never been edited (0 content edits). The judge, the platform check, and the batch's unit tests (`test_d4_ring_a21_a22_litmus_001.py`, 20 unit tests, all pass) ran from a source export of `1de563542`, outside the bundle.
- **Run and timing:** 2026-12-17, `04:21:04` to `04:25:29` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 of 3 repeats per test, `env_mismatch: []`, `limits_exceeded: []`, all 5 of 5 required cases `ok` (each with `meta.json`, both logs, and per-rank `config`, `stats`, `first_witness`, and `topology` outputs). Each repeat took `13.9 s` to `24.7 s` against `timeout_s: 600` (the first repeat of each test is the slowest, `23.6 s` to `24.7 s`), with no timeout. The only stderr warning is the torch device-id `UserWarning` (6 per test), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** **present in all 5 tests**, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0` (A8 passes on both used links), `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` has 3 repeats × 2 ranks of records in every test, all `P2P`. `gpurun check-platform` passes (**exit 0**, no output).
- **Physical GPU pair:** physical GPUs 2 and 3 (`CUDA_VISIBLE_DEVICES=2,3`; no compute processes on either GPU at launch). The bundle records only CUDA-visible indices `[0, 1]`.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/judge.py <bundle> --request-commit 1de5635423be3fe6f983f52435884c20fe52ca2e` exits `0` (`ok` on every test, `counterexample_observed` false everywhere), and `--json` gives the same verdicts and exits `0`.

## Per-test results

Each test ran 3 fresh 2-rank repeats × 4 alternating-direction rounds (`0->1`, `1->0`) × 1,024 fresh slots, so 12,288 handoff trials per test (61,440 trials across all 5 tests).

| Test | Role | Assumptions | Observation | Trials | Cells checked | Stale trials | Stale initial-sentinel cells | Other mismatch | Warm-up mismatch | `ok` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `a21_cumulative_fence/fixed` | `assumption_under_test` | A21 | `observed_consistent` | 12,288 | 9,437,184 | 0 | 0 | 0 | 0 | yes |
| `a21_cumulative_fence/no_fence_control` | `negative_control` | A21 | `observed_consistent` | 12,288 | 9,437,184 | 0 | 0 | 0 | 0 | yes |
| `a22_signal_wait_acquire/no_post_wait_fence` | `assumption_under_test` | A22 | `observed_consistent` | 12,288 | 1,572,864 | 0 | 0 | 0 | 0 | yes |
| `a22_signal_wait_acquire/with_post_wait_fence_control` | `strong_control` | A22 | `observed_consistent` | 12,288 | 1,572,864 | 0 | 0 | 0 | 0 | yes |
| `a21_a22_combined_ring/fixed` | `assumption_under_test` | A21, A22 | `observed_consistent` | 12,288 | 9,437,184 | 0 | 0 | 0 | 0 | yes |

No test recorded a first witness. The strong control shows no `control_anomaly`, and no test shows a `protocol_error`.

**Comparison with the stated outcome classes (`#1933`):** `#1933` stated outcome classes rather than a predicted verdict. All 5 tests fall in `observed_consistent`. No result is `observed_reordering`, `control_anomaly`, or `protocol_error`, so no `#1709` classification is needed and there is nothing to confirm.

## Sensitivity and claim boundary

**The batch did not demonstrate sensitivity.** The negative control `a21_cumulative_fence/no_fence_control` (matching pinned original `moe_reduce_rs.py:724-730`, using a `release` counter with no writer-side fence) also recorded `observed_consistent`, with 0 stale initial-sentinel cells across 12,288 trials (9,437,184 cells checked). Because the negative control did not observe reordering, the batch has not shown that it can detect reordering on this platform, and the `observed_consistent` outcomes on the tests under assumption do not prove hardware ordering and do not discharge or narrow A21 or A22.

## Pinned sources

Before any GPU work runs, [harness.py](../batches/d4-ring-a21-a22-litmus-001/harness.py) hashes the three repository D4 files and the installed `triton_dist/utils.py` against its pins and raises on mismatch. Every repeat exited `0` with no traceback in any log, so all pins matched at run time (inferred from the exit codes). On the development side, the three repository copies at `1de563542` hash to these exact digests; the installed `triton_dist/utils.py` pin matched at run time (inferred from the exit codes) and was not re-hashed locally.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| D4 | Repaired (`moe_reduce_rs_fixed.py`, `L688-691`, `L724-731`) | [`moe_reduce_rs_fixed.py`](../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) | `50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79` |
| D4 | Pinned original (`moe_reduce_rs.py`, `L724-730`) | [`moe_reduce_rs.py`](../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py) | `7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333` |
| D4 | Shared MoE utility (`moe_utils.py`, `L435`, `L438`) | [`moe_utils.py`](../../../bench/dist/moe/moe_reduce_rs/moe_utils.py) | `d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b` |
| Runtime | Installed `triton_dist/utils.py` (`7908e4ea`) | installed on GPU host | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |

## What this means

- **A21 and A22:** unchanged. They stay assumptions with their current statements in [PrimitiveSources.md](../../../documents/dist/PrimitiveSources.md) and [LitmusResults.md](../../../documents/dist/LitmusResults.md). This bundle gives no basis to narrow or discharge either without an owner decision.
- **D4 ledger row ([TargetLedger.md](../../../documents/TargetLedger.md)):** adds the one-line GPU litmus note citing `d4-ring-a21-a22-litmus-001` (`#1998`): `observed_consistent` on all 5 tests, sensitivity not demonstrated (negative control also consistent). No class changes.
- **`#1590` Part 1:** the batch has run and is judged. Whether a more sensitive litmus is wanted (more CTAs, more trials, a different schedule) is a separate decision; it is not needed to accept this result.

## What the bundle does and does not show

| Claim | What the bundle shows |
| --- | --- |
| The litmus harness runs cleanly on one NVLink pair, with every invariant holding | Yes. 0 protocol errors and 0 warm-up mismatches in 61,440 trials. |
| The strong control behaves as expected | Yes. 0 stale reads with fences on both sides. |
| The batch can detect reordering on this platform | **No.** The negative control observed no stale read. |
| A21 (writer-side cumulative fence) holds on H800 | Not shown. `observed_consistent` without demonstrated sensitivity. |
| A22 (`signal_wait_until` acquire with no post-wait fence) holds on H800 | Not shown, for the same reason. |
| The original's missing writer fence is harmless | Not shown. The negative control's 0 stale reads are consistent with `sm_90` masking the reordering at these sizes and this schedule. |
| Other GPUs, drivers, NVSHMEM versions, multi-node | Not covered. |

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, and judge (20 unit tests):
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001 -p 'test_*.py'

# Replay the judgement of d4-ring-a21-a22-litmus-001 (#1998): check out request commit 1de563542,
# extract results/d4-ring-a21-a22-litmus-001 from gpu-results commit b57b71cf3, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001 <path-to-results/d4-ring-a21-a22-litmus-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/judge.py \
  <path-to-results/d4-ring-a21-a22-litmus-001> --request-commit 1de5635423be3fe6f983f52435884c20fe52ca2e
```
