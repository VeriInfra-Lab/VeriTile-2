# D5 (`moe_reduce_ar`) K-Tail Masked Loads Without `other=` on sm_90 (`moe-reduce-002`)

[GPU Issue #2147](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2147) · [Batch Issue #2085](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2085) · [Batch PR #2129](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2129) · [Batch manifest](../batches/moe-reduce-002/batch.json) · [Batch README](../batches/moe-reduce-002/README.md) · [Harness](../batches/moe-reduce-002/harness.py) · [Judge](../batches/moe-reduce-002/judge.py) · [Unit tests](../batches/moe-reduce-002/test_moe_reduce_002.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: `observed_consistent` (candidate not reproduced on this hardware). Accepted as a GPU result; all 6 tests are `observed_consistent`, and so is the batch as a whole** ([GPU issue #2147](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2147#issuecomment-7833294935), coordinator GPU judgement (delegated), 2026-12-18). The bundle [`results/moe-reduce-002`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/a3f773bd22124aa440871984d7109b7196f5be61/results/moe-reduce-002) is on `gpu-results` commit `a3f773bd22124aa440871984d7109b7196f5be61`, request commit `567c0534a0ed4f457f779841d8a702f62b708d1b` (`567c0534a`, merge of `#2146`). The judge exits `0` (and `--json` exits `0`), both variants (`D5/original` and `D5/fixed`) are `observed_consistent`, and no test has an error class. Every test's `meta.json` has status `ok` and carries the DL-03 platform record, and `gpurun check-platform` passes (exit `0`). All 3 repeats of every test exited `0` on both ranks. On every rank, every `reduced` output is bit-identical across the 3 repeats and equals the judge's independent zero-filled K-tail reference exactly: `0` of `16,384` elements differ, with no sentinel values and no NaN or Inf.

**Scope.** These results come from one node and one NVLink pair of two H800 GPUs (`sm_90`), with Triton-distributed `7908e4ea` (Triton `3.7.1`). They cover `K = 65` and `K = 72`, against a `K = 64` control, and only the nonpersistent producer `moe_gather_ar_grouped_gemm_kernel` with `BLOCK_SIZE_K = 64`. The inputs are exact BF16 values in `{-1, +1}`, with `ntokens = 32`, `topk = 2`, `N = 512`, `n_chunks = 2`, `3` repeats, and `2` rounds per repeat. This does not define what Triton does with masked-off lanes. It also does not discharge the Lean precondition `BLOCK_SIZE_K | K` of `compiledGemm_implements_all`, on this or any other compiler build, schedule, or GPU. Nothing in this bundle is called a bug.

## `moe-reduce-002` GPU result

- **Result bundle:** [`results/moe-reduce-002`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/a3f773bd22124aa440871984d7109b7196f5be61/results/moe-reduce-002) on `gpu-results` commit `a3f773bd22124aa440871984d7109b7196f5be61` (parent `b6db17306`): 45 files, 878,204 bytes, `DONE` present, manifest SHA-256 `4e9c7501cb9f8a83240fb49e4800820f356a6e1f19f9efa78bf32d7521e1bf4b`. All 24 tensor files are named by the SHA-256 of their contents (re-hashed on the development side, 24 of 24 match), and each equals the single value recorded for it in `meta.json` (`distinct`, 3 repeats each). Per the GPU-side publication comment, 90 IP address occurrences in 6 logs were replaced with `<ip>`; the judge does not read the logs.
- **Request:** commit `567c0534a0ed4f457f779841d8a702f62b708d1b` (`567c0534a`, merge of `#2146`), reachable from fork `main` (which contains the batch from `#2129`). The issue body carries the three machine-read lines (`protocol: 1`, `commit`, `batch`) and has never been edited. The judge, platform check, and batch self-test (`test_moe_reduce_002.py`, 15 unit tests, registered in `scripts/local_gate.sh`) ran from a checkout of `567c0534a` and pass.
- **Run and timing:** 2026-12-18, `07:00:58` to `07:05:32` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 fresh repeats per test with 2 rounds per repeat, on one NVLink pair of one physical node. 6 of 6 required cases are present, each with `meta.json`, both logs, and `launch_mode` and `reduced` outputs for both ranks; all 6 tests are `ok`, with `env_mismatch: []` and `limits_exceeded: []`. Each repeat took `14.3 s` to `16.0 s` against `timeout_s: 300`, and each test took `44.7 s` to `46.8 s`, with no timeout or hang. stderr has no error or traceback; the only warning is a torch `UserWarning` about the device id (6 per test), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`, SHA-256 `32933df6…`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes: 1`, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** present in all 6 tests, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`, `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` has one P2P record per rank for each of the 3 repeats. `gpurun check-platform` passes (**exit 0**, no output). D5 cites A8; both links `0->1` and `1->0` satisfy native peer atomics in every test and the judge reports no A8 failure.
- **Physical GPU pair:** the GPU operator set `CUDA_VISIBLE_DEVICES=0,1`, `GPURUN_NODES=1`, and `NCCL_SOCKET_IFNAME=enp34s0f0` (no `eth0` on the node), with no compute processes on either GPU at launch. The bundle records only CUDA-visible indices `[0, 1]`.
- **Pinned inputs:** 18 of 18 inputs (`x_codes`, `w_codes`, `chosen_experts` across all 6 tests) record `match: true` against `batch.json` pins; `judge.build_batch_spec()` regenerates `batch.json` exactly.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-002/judge.py <bundle> --request-commit 567c0534a0ed4f457f779841d8a702f62b708d1b` exits **0** (both with `--json` and without `--request-commit`). A test is classified `observed_inconsistent` only when its variant's `K = 64` control is consistent and a K-tail case differs from the independent pure-Python zero-filled reference (`k in [K, 128)` zero-filled, the `other=0.0` semantics).

## Per-test verdicts

Launch-mode vector fields (recorded for the consumer reduction kernel `reduce_topk_allreduce_kernel`, not for the producer GEMM): `[rank, ranks, triton_major, triton_minor, support_launch_cooperative_grid, options carry launch_cooperative_grid=True, observed kwarg launch_cooperative_grid, observed kwarg use_cooperative, observed grid[0], compiled metadata.launch_cooperative_grid]`.

| Test | Variant | `K` (`K % 64`, masked-off lanes) | Recorded `launch_mode` (all 6 rank-repeats) | `reduced` bf16 `[32, 512]`, each rank, 3 of 3 repeats | Judge verdict |
| --- | --- | --- | --- | --- | --- |
| `d5/original/control_k64` | original | 64 (0, 0) | `[r, 2, 3, 7, 1, 1, 1, 1, 32, 1]` | 1 distinct value (`5a5a4de9…`), equal to the reference, 0 of 16,384 elements differ, values 82 to 108 | **`observed_consistent`** |
| `d5/original/ktail_k72` | original | 72 (8, 56) | `[r, 2, 3, 7, 1, 1, 1, 1, 32, 1]` | 1 distinct value (`c3fdacd4…`), equal to the zero-filled reference, 0 of 16,384 differ, values 72 to 120 | **`observed_consistent`** |
| `d5/original/ktail_k65` | original | 65 (1, 63) | `[r, 2, 3, 7, 1, 1, 1, 1, 32, 1]` | 1 distinct value (`ff28fdb0…`), equal to the zero-filled reference, 0 of 16,384 differ, values 80 to 112 | **`observed_consistent`** |
| `d5/fixed/control_k64` | fixed | 64 (0, 0) | `[r, 2, 3, 7, 1, 1, 1, 1, 32, 1]` | `5a5a4de9…`, as for the original | **`observed_consistent`** |
| `d5/fixed/ktail_k72` | fixed | 72 (8, 56) | `[r, 2, 3, 7, 1, 1, 1, 1, 32, 1]` | `c3fdacd4…`, as for the original | **`observed_consistent`** |
| `d5/fixed/ktail_k65` | fixed | 65 (1, 63) | `[r, 2, 3, 7, 1, 1, 1, 1, 32, 1]` | `ff28fdb0…`, as for the original | **`observed_consistent`** |

| Variant | Verdict |
| --- | --- |
| `D5/original` | `observed_consistent` |
| `D5/fixed` | `observed_consistent` |
| Batch | `observed_consistent` (judge exit 0) |

Bit-identity across repeats: every output has exactly 1 distinct value across the 3 repeats on each rank. Both ranks hold the same `reduced` tensor, as an allreduce should. Each original and `_fixed` pair is byte-identical, matching their identical nonpersistent producer lines (L370–395, including the masked loads at L382–383 without `other=`).

## Pinned sources

Before loading, [harness.py](../batches/moe-reduce-002/harness.py) hashes the D5 file it runs and the 3 installed `triton_dist` `7908e4ea` modules against its pins and raises on mismatch. Every repeat exited 0, so the pins matched at run time (inferred from exit codes). On the development side, the repository copies at `567c0534a` hash to the harness digests; no local copy of the 3 installed runtime modules was re-hashed.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| D5 | Original (vendored) | [`moe_reduce_ar.py`](../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py) | `eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488` |
| D5 | Repaired (vendored) | [`moe_reduce_ar_fixed.py`](../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |
| Runtime | Installed `triton_dist/utils.py` (`7908e4ea`) | installed on GPU host | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Runtime | Installed `triton_dist/kernels/nvidia/common_ops.py` (`7908e4ea`) | installed on GPU host | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| Runtime | Installed `triton_dist/kernels/nvidia/moe_utils.py` (`7908e4ea`) | installed on GPU host | `889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d` |

## Could this batch have seen the candidate?

On the development side, each K-tail case was re-run through the judge's reference function (`compute_d5_reference`) with its leakage parameters and compared with both the zero-filled reference and the GPU output:

| Leakage model for masked-off lanes | `K = 72` and `K = 65`: elements that differ from the zero-filled reference | GPU output equals the model |
| --- | --- | --- |
| Stale reuse of the k-tile 0 lane values (`reuse_k0_tail`) | 16,384 of 16,384 | no |
| Constant `a = -1`, `b = +1` | 16,384 of 16,384 | no |
| Constant `a = +1`, `b = +1` | leaves the exact BF16 range (sums up to 320 and 350); the GPU maximum is 120 and 112 | no (inferred from the range) |
| Constant `a = +1`, `b = 0` (one operand only) | 0 of 16,384 | yes, so this model cannot be told apart |

The batch would therefore have detected masked-off lanes that leak a non-zero value on both operands, which is the model of the `compiledGemm_kTail_corrupts_output` negative control. It cannot detect leakage on only one operand (the product is still zero), and it cannot detect leaked products that cancel out. The run records `persistent=False` and uses the source's own `get_auto_triton_config`, which sets `BLOCK_SIZE_K = 64`. The bundle does not record the producer kernel's launch itself; that inference rests on the SHA-pinned source and its `persistent=False` branch (L539).

## Comparison with the predicted verdicts (README, written before the run)

| Test | Predicted | Observed | Agrees |
| --- | --- | --- | --- |
| `control_k64` (both variants) | `observed_consistent`, exit 0 | `observed_consistent` | yes |
| `ktail_k72`, `ktail_k65` (both variants) | not determined; `observed_consistent` likely, `observed_inconsistent` possible | `observed_consistent` | yes, the likely outcome |
| Batch | `observed_consistent` (exit 0) likely; `unavailable` not predicted | `observed_consistent`, exit 0 | yes |

No result is unexpected and nothing is inconsistent, so the result has no `#1709` class. **`#1709` classification: none. The `#2073` candidate was not reproduced on this hardware.** It is not a confirmed finding, and no limits-register entry is needed.

## What this means for `#2085` and D5

- **Lean side unchanged:** `compiledGemm_implements_all` keeps `BLOCK_SIZE_K | K` as a precondition, and the negative control `compiledGemm_kTail_corrupts_output` still stands as a statement about the model. One consistent observation on one platform does not justify dropping the precondition or treating the K-tail as safe on other compiler builds, schedules, or GPUs.
- **Disposition:** Close `#2085` as **not reproduced** on this hardware once this report is merged; add no limits-register finding.

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, and judge (15 unit tests):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-reduce-002 -p 'test_*.py'

# Replay the judgement of moe-reduce-002 (#2147): check out request commit 567c0534a,
# extract results/moe-reduce-002 from gpu-results commit a3f773bd2, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/moe-reduce-002 <path-to-results/moe-reduce-002>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/moe-reduce-002/judge.py \
  <path-to-results/moe-reduce-002> --request-commit 567c0534a0ed4f457f779841d8a702f62b708d1b
```
