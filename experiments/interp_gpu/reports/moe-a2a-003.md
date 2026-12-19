# MoE All-to-All D1 Original, Trailing-Only, and Fixed Control on sm_90 (`moe-a2a-003`)

[GPU Issue #2213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2213) · [Report Issue #2221](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2221) · [Batch Issue #2076](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2076) · [Batch PR #2091](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2091) · [Follows `moe-a2a-002`](moe-a2a-002.md) ([GPU Issue #2014](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2014)) · [Batch manifest](../batches/moe-a2a-003/batch.json) · [Batch README](../batches/moe-a2a-003/README.md) · [Trailing-only patch](../batches/moe-a2a-003/all_to_all_single_2d_trailing_only.patch) · [Harness](../batches/moe-a2a-003/harness.py) · [Judge](../batches/moe-a2a-003/judge.py) · [Unit tests](../batches/moe-a2a-003/test_moe_a2a_003.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: PASS against the predictions. Accepted as a GPU result. All 10 test verdicts fall inside the predicted verdicts** ([GPU issue #2213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2213#issuecomment-7855576256), coordinator GPU judgement (delegated), 2026-12-18). The bundle [`results/moe-a2a-003`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/364deb8d5a378adc7b1356ed3fd8fb9c3173fe3c/results/moe-a2a-003) is on `gpu-results` commit `364deb8d5a378adc7b1356ed3fd8fb9c3173fe3c`, request commit `502270b86d79ca87c0b9f2a7f7b5fe20ce1a381c` (`502270b86`). The unmodified batch judge reports `All verdicts within predictions: yes` and exits `1` because row D1 is `mismatch` (the predicted outcome; exit `2` would mean rejected evidence). `gpurun check-platform` passes (`exit 0`), and all 19 batch CPU self-tests pass. Every test's `meta.json` carries the DL-03 platform record, and every repeat on both ranks of all 10 tests exited `0` (10 of 10). **Original D1 on the `IS_INTRA_NODE=False` logical-node path returned wrong round-0 output in 20 of 20 repeats** (10 of 10 `normal`, 10 of 10 `boundary`), with **exactly one rank wrong per repeat** (rank 0 in 7 of 10, rank 1 in 3 of 10 on each test) and every differing element matching the peer's round-1 `tokens_r1` slice (`round1_payload_signature`, `non_r1_diff_elements = 0`). **The `trailing_only` variant** (pinned original plus only `nvshmem_barrier_all_on_stream()` before `return output_tensor`) **returned 0 of 20 wrong repeats** on the exact same logical-node inputs, matching the `fixed` control (`0` of 20 wrong). Matching repeats do not show race freedom for `trailing_only`, `fixed`, or `original/one_node/*`, and two logical nodes on one physical host (`local_world_size = 1`, NVSHMEM `P2P`) are not a physical inter-node run. **#1709 classification:** no class change; TargetLedger D1 stays `model counterexample` (1b, `Negatives.NoTrail.launch`), and the logical-node observation remains draft-only pending the owner's `#1709` placement decision. Nothing here is described as a confirmed upstream bug.

## `moe-a2a-003` GPU result

- **Result bundle:** [`results/moe-a2a-003`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/364deb8d5a378adc7b1356ed3fd8fb9c3173fe3c/results/moe-a2a-003) on `gpu-results` commit `364deb8d5a378adc7b1356ed3fd8fb9c3173fe3c` (parent `7872ac3f4`): 157 files (2,826,614 bytes, including 124 tensors), `DONE` present, manifest SHA-256 `7823385f39e8fd212ea805522b5f927da3a9ddc7202e0c0a96b72512ccdb3a11`, `env.json` SHA-256 `32933df6…`. Per the GPU-side publication comment, 500 IP address occurrences in 10 logs were replaced with `<ip>` for publication only; `stdout.log` files retain only the runner's random temporary run-directory names with no user name, host name, or IP address; all other files are unchanged.
- **Request:** commit `502270b86d79ca87c0b9f2a7f7b5fe20ce1a381c` (`502270b86`), an ancestor of fork `main`. No later commit modifies the batch directory or `scripts/gpurun`, and the issue body of [#2213](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2213) has never been edited. The 19 CPU unit tests (`test_moe_a2a_003.py`, registered in `scripts/local_gate.sh`) pass.
- **Run and timing:** 2026-12-18, `20:54:25` to `21:19:59` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 10 of 10 fresh repeats per test with 2 context-reused rounds per repeat, `request_commit` matches, `env_mismatch: []`, `limits_exceeded: []`, all 10 of 10 tests `ok`. Each repeat took `14.1 s` to `19.2 s` (`146 s` to `159 s` per test against `timeout_s: 1200`), with no timeout, hang, traceback, or error line in any log.
- **Environment (`env.json`, SHA-256 `32933df6…`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes: 1`, driver `565.57.01`, CUDA runtime `12.6`, Python `3.11.17`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** present in all 10 tests, no `platform_error`. `devices: [0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`, `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` is `P2P` on both ranks in every repeat of every test. `gpurun check-platform` passes (**exit 0**, no output).
- **Physical GPU pair:** physical GPUs 2 and 3 (`CUDA_VISIBLE_DEVICES=2,3`, `GPURUN_NODES=1`, `NCCL_SOCKET_IFNAME=enp34s0f0`, no compute processes on either GPU at launch per the operator; the bundle records only CUDA-visible indices `[0, 1]`).
- **Judge:** `PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/moe-a2a-003/judge.py <bundle> --request-commit 502270b86d79ca87c0b9f2a7f7b5fe20ce1a381c` exits **`1`** (row D1 `mismatch`, `All verdicts within predictions: yes`; also exits `1` with `--json`).

## Per-test verdicts (10 repeats × 2 rounds)

`d1_path` records `[IS_INTRA_NODE rank 0, rank 1, host barriers round 0, round 1]`. Every test's recorded `d1_path` matches the expected path byte for byte, `launch_mode` and `copy_launch_mode` match on both ranks across all repeats, and `out_r1` is exact in every repeat of every test (including all failing repeats).

| Test | `d1_path` | Prediction (README / `batch.json` on main) | Observed (10 repeats × 2 rounds) | Agrees |
| --- | --- | --- | --- | --- |
| `d1/original/one_node/normal` | `[1, 1, 0, 0]` | pass or mismatch (flaky/payload) | pass, 10/10 exact, bit-identical | yes |
| `d1/original/one_node/boundary` | `[1, 1, 0, 0]` | pass or mismatch (flaky/payload) | pass, 10/10 exact | yes |
| `d1/original/logical_nodes/normal` | `[0, 0, 1, 1]` | mismatch (`round1_payload_signature`) | **mismatch in 10/10 repeats**, exactly one rank wrong per repeat (rank 0 in 7, rank 1 in 3); classes `value_mismatch`, `round1_payload_signature`, `flaky` | yes |
| `d1/original/logical_nodes/boundary` | `[0, 0, 1, 1]` | mismatch (`round1_payload_signature`) | **mismatch in 10/10 repeats**, exactly one rank wrong per repeat (rank 0 in 7, rank 1 in 3); same classes | yes |
| `d1/trailing_only/one_node/normal` | `[1, 1, 1, 1]` | pass | pass, 10/10 exact | yes |
| `d1/trailing_only/one_node/boundary` | `[1, 1, 1, 1]` | pass | pass, 10/10 exact | yes |
| `d1/trailing_only/logical_nodes/normal` | `[0, 0, 2, 2]` | pass | pass, 10/10 exact | yes |
| `d1/trailing_only/logical_nodes/boundary` | `[0, 0, 2, 2]` | pass | pass, 10/10 exact | yes |
| `d1/fixed/logical_nodes/normal` | `[0, 0, 2, 2]` | pass | pass, 10/10 exact | yes |
| `d1/fixed/logical_nodes/boundary` | `[0, 0, 2, 2]` | pass | pass, 10/10 exact | yes |

## Per-repeat wrong-rank pattern and round-1 signature

- **Wrong-rank distribution across 20 logical-node repeats:** Every one of the 20 repeats of `d1/original/logical_nodes/{normal,boundary}` failed on **exactly one rank** (never both ranks and never neither): **rank 0 in 7 of 10** repeats and **rank 1 in 3 of 10** repeats on both `normal` and `boundary`. There are two distinct wrong output digests per test (one for rank 0, one for rank 1).
- **Signature (`round1_payload_signature`):** In every wrong `out_r0`, the judge attributes 100 % of differing elements to the peer rank's round-1 `tokens_r1` slice (`non_r1_diff_elements = 0`, `peer_only = true`):
  - `normal`: rank 0 rows 3–4 hold rank 1's round-1 rows 0–1; rank 1 rows 0–1 hold rank 0's round-1 rows 6–7 (64 columns each).
  - `boundary`: rank 0 rows 0–1 hold rank 1's round-1 rows 0–1; rank 1 row 0 holds rank 0's round-1 row 4 (48 columns).
- **Comparison with `moe-a2a-002` ([#2014](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2014), [moe-a2a-002.md](moe-a2a-002.md)):** `moe-a2a-002` observed the same signature in 6 of 6 logical-node repeats (3 per test); `moe-a2a-003` observes it in 20 of 20 repeats with the same inputs, pins, and judge rules. The rate in this configuration is a count over 20 fresh launches, not a probability estimate.

## Trailing-only contrast and limits

- **Contrast (`0/20` vs `20/20`):** On the identical logical-node inputs, `d1/trailing_only/logical_nodes/*` (which takes the pinned original file and adds **only** `nvshmem_barrier_all_on_stream()` before `return output_tensor`, keeping `d1_path = [0, 0, 2, 2]`) produced **0 of 20** wrong repeats, matching `d1/fixed/logical_nodes/*` (`0` of 20), against **20 of 20** wrong repeats for `d1/original/logical_nodes/*`. (Inference: for two launch populations of this size, the contrast is far outside chance — one-sided Fisher exact `1 / C(20, 10) = 5.4e-6` per test — so on this host the missing trailing barrier is the operative difference, matching the model counterexample `NoTrail.missing_trailing_barrier_not_drf` in [D1 REPORT.md](../../../bench/dist/moe/all_to_all_single_2d/REPORT.md).)
- **Intra-node path (`one_node`):** `d1/original/one_node/*` (`IS_INTRA_NODE=True`, K11 barrier under A8, no host barrier, `d1_path = [1, 1, 0, 0]`) passed 20 of 20 repeats. Passing repeats rule out nothing about other schedules on that path.
- **Limits:**
  - **Matching repeats do not show race freedom** for `trailing_only`, `fixed`, or `original/one_node/*`. Any race-freedom claim rests on the Lean proofs cited in [D1 REPORT.md](../../../bench/dist/moe/all_to_all_single_2d/REPORT.md).
  - **Logical nodes on one host are not a physical inter-node run.** Every logical-node test ran on one physical H800 node with `local_world_size = 1`, `IS_INTRA_NODE=False`, and NVSHMEM `P2P` transport over NVLink; no physical inter-host transport was exercised.
  - **Classification (`#1709`):** No class change here. TargetLedger D1 stays `model counterexample` (1b, `Negatives.NoTrail.launch`), and [UpstreamReportPackage.md](../../../documents/dist/UpstreamReportPackage.md) keeps the logical-node observation as a draft-only observation pending the owner's `#1709` placement decision.

## Pinned sources

Before launch, [harness.py](../batches/moe-a2a-003/harness.py) verifies the SHA-256 digests of the vendored D1 sources, the trailing-only patch, and the installed `triton_dist` `7908e4ea` modules, raising on any mismatch.

| Role | Source | SHA-256 |
| --- | --- | --- |
| D1 original (vendored) | [`all_to_all_single_2d.py`](../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py) | `a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6` |
| D1 trailing-only patch | [`all_to_all_single_2d_trailing_only.patch`](../batches/moe-a2a-003/all_to_all_single_2d_trailing_only.patch) | `1e23b4389b23a555776319f2d725e045c173857730a48f1933721e008e576723` |
| D1 repaired (host-only repair) | [`all_to_all_single_2d_fixed.py`](../../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py) | `6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4` |
| Runtime `triton_dist/utils.py` (`7908e4ea`) | installed on GPU host | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Runtime `triton_dist/kernels/nvidia/common_ops.py` (`7908e4ea`) | installed on GPU host | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, trailing-only patch, and judge (19 unit tests):
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-003 -p 'test_*.py'

# Replay the judgement of moe-a2a-003 (#2213): check out request commit 502270b86,
# extract results/moe-a2a-003 from gpu-results commit 364deb8d5, then
# (check-platform exits 0; judge.py exits 1 because row D1 contains the 2 predicted mismatches):
PYTHONPATH=scripts python3 -B -m gpurun check-platform \
  experiments/interp_gpu/batches/moe-a2a-003 <path-to-results/moe-a2a-003>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/moe-a2a-003/judge.py \
  <path-to-results/moe-a2a-003> --request-commit 502270b86d79ca87c0b9f2a7f7b5fe20ce1a381c
```
