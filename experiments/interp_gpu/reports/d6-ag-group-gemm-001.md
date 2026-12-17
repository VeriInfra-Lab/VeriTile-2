# MoE AllGather Grouped GEMM (D6) Original and Repaired on sm_90 (`d6-ag-group-gemm-001`)

[GPU Issue #1986](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1986) · [Batch Issue #1943](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1943) · [Batch PR #1951](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1951) · [Batch manifest](../batches/d6-ag-group-gemm-001/batch.json) · [Batch README](../batches/d6-ag-group-gemm-001/README.md) · [Harness](../batches/d6-ag-group-gemm-001/harness.py) · [Judge](../batches/d6-ag-group-gemm-001/judge.py) · [Unit tests](../batches/d6-ag-group-gemm-001/test_d6_ag_group_gemm_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: PASS, as predicted. Accepted as a GPU result. All 5 tests pass under the batch judge** ([GPU issue #1986](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1986#issuecomment-7806811160), coordinator GPU judgement (delegated), 2026-12-17). The bundle [`results/d6-ag-group-gemm-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/e5b656f101ff60e9890c92cf0a44f979fa64521f/results/d6-ag-group-gemm-001) is on `gpu-results` commit `e5b656f101ff60e9890c92cf0a44f979fa64521f`, request commit `87e8c56cb6f3bc5602953b943580af549371a41d` (`87e8c56cb`). The judge reports `pass` for every test, finds no mismatch classes, and exits `0` (`--json` also exits `0` with `ok: true`). `gpurun check-platform` passes (`exit 0`). Every test's `meta.json` carries the DL-03 platform record, and every repeat on both ranks of every test exited `0` (3 of 3). **The grouped-GEMM output `c` matches the host reference byte for byte.** On every rank of the 4 functional tests (original and repaired at both normal and boundary geometries), `c` has exactly 1 distinct value across the 3 repeats, and that value equals the reference: `max_abs` `0`, 0 mismatched elements, no sentinel footprint, no NaN or Inf. `ntiles`, `expert_ids`, and `launch_mode` are bit-identical across repeats, and every repeat's routing tables pass the bucket checks. The expected refusal `d6/repaired/refusal_k_not_div_bk` records the `BLOCK_K must divide K` (`BLOCK_K ∤ K`) refusal before routing or consumer launch, identically on every repeat and rank. Inputs are integer-exact FP16, so nothing goes to `#1677–#1691`. The original passes too, which is one of the two predicted outcomes; that does not discharge D6 finding (I) (only CTA 0 enters the all-PE barrier before the peer pull) or the I6/W2 `undocumented reliance`. Matching repeats do not show race freedom. Nothing in this bundle is classified as an upstream finding or changes any finding class.

## `d6-ag-group-gemm-001` GPU result

- **Result bundle:** [`results/d6-ag-group-gemm-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/e5b656f101ff60e9890c92cf0a44f979fa64521f/results/d6-ag-group-gemm-001) on `gpu-results` commit `e5b656f101ff60e9890c92cf0a44f979fa64521f` (parent `c4d741352`; ancestor of `gpu-results` head `bdace53a1`): 83 files, 1,332,197 bytes, `DONE` present, manifest SHA-256 `35edfda06635b8281b683d465b6d8a2593f970366dcdb2e233681b43b6dd2971`. All 65 tensor files are named by the SHA-256 of their contents, and the set of files equals the set of output digests in each test's `meta.json` (re-hashed on the development side, 0 mismatches). Per the GPU-side publication comment, 75 IP address occurrences in 5 logs were replaced with `<ip>` for publication only.
- **Request:** commit `87e8c56cb6f3bc5602953b943580af549371a41d` (`87e8c56cb`, ancestor of fork `main` `57dd8fa54`; the batch directory is identical at both commits). The issue body carries the three machine-read lines and has never been edited (0 content edits). The judge, the platform check, and the batch's unit tests (`test_d6_ag_group_gemm_001.py`, 17 unit tests, all pass) ran from a source export of `87e8c56cb`, outside the bundle.
- **Issue summary versus batch:** The `#1986` issue summary listed four cases under `d6/fixed/`. The pinned batch at the request commit has five cases, under `d6/repaired/`, including `d6/repaired/refusal_k_not_div_bk`. The batch at the request commit is authoritative, and all five ran as written; the difference is in the issue summary text only.
- **Run and timing:** 2026-12-17, `02:44:07` to `02:47:53` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 of 3 repeats per test, `env_mismatch: []`, `limits_exceeded: []`, all 5 of 5 required cases `ok` (each functional test has `meta.json`, both logs, and `c`, `sorted_token_ids`, `expert_ids`, `tiled_m`, `ntiles`, and `launch_mode` for both ranks; the refusal test has `refusal` for both ranks; inputs `A`, `B`, and `topk_ids` match their expected SHA-256 in every test). Each repeat took `13.7 s` to `16.0 s` against `timeout_s: 600`, with no timeout. Stderr has the torch device-id `UserWarning` (6 per test) and, in `d6/original/normal` only, 2 Triton deprecation warnings ("builtin min on non-scalar tensor values"), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** **present in all 5 tests**, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0` (A8 passes on both used links), `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` has 3 repeats × 2 ranks of records in every test, all `P2P`. `gpurun check-platform` passes (**exit 0**, no output).
- **Physical GPU pair:** physical GPUs 2 and 3 (`CUDA_VISIBLE_DEVICES=2,3`; no compute processes on either GPU at launch). The bundle records only CUDA-visible indices `[0, 1]`. The operator used the GPU working directory for temporary files because the system temporary filesystem was full; this does not affect any output.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d6-ag-group-gemm-001/judge.py <bundle> --request-commit 87e8c56cb6f3bc5602953b943580af549371a41d` exits `0`, and also exits `0` with `--json` (`ok: true`).

## Per-test results

`launch_mode` is `[rank, world, all_gather_method, variant_code, triton_major, triton_minor, coop_supported, coop_option]`.

| Test | Geometry | Rank | `c` vs reference (SHA-256) | `c` distinct / 3 | Routing (`m_pad`, `ntiles`) | `sorted_token_ids` distinct / 3 | `launch_mode` | Judge |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- |
| `d6/original/normal` | M=512, N=128, K=128 | 0 | exact (`bb8d43fe…`) | 1 | pass (768, 6) | 3 | `[0,2,1,0,3,7,1,1]` | **pass** |
| | | 1 | exact (`22fcb34d…`) | 1 | pass (768, 6) | 3 | `[1,2,1,0,3,7,1,1]` | |
| `d6/original/boundary` | M=260, N=144, K=192 | 0 | exact (`68f11385…`) | 1 | pass (512, 4) | 3 | `[0,2,1,0,3,7,1,1]` | **pass** |
| | | 1 | exact (`727379df…`) | 1 | pass (512, 4) | 3 | `[1,2,1,0,3,7,1,1]` | |
| `d6/repaired/normal` | M=512, N=128, K=128 | 0 | exact (`bb8d43fe…`) | 1 | pass (768, 6) | 3 | `[0,2,1,1,3,7,1,1]` | **pass** |
| | | 1 | exact (`22fcb34d…`) | 1 | pass (768, 6) | 3 | `[1,2,1,1,3,7,1,1]` | |
| `d6/repaired/boundary` | M=260, N=144, K=192 | 0 | exact (`68f11385…`) | 1 | pass (512, 4) | 3 | `[0,2,1,1,3,7,1,1]` | **pass** |
| | | 1 | exact (`727379df…`) | 1 | pass (512, 4) | 2 | `[1,2,1,1,3,7,1,1]` | |
| `d6/repaired/refusal_k_not_div_bk` | M=256, N=128, K=96, BK=64 | 0 / 1 | refusal record `[r,2,1,1,1,0,0,96,64]` = expected, 1 distinct / 3 | — | — | — | — | **pass** |

**Cross-variant identity:** For each size and rank, `c` is byte-identical between `original` and `repaired`, and both equal the host reference.

**Informational `sorted_token_ids` order variation:** `sorted_token_ids` has 2 or 3 distinct values per rank across the 3 repeats. The judge checks it as a set per expert bucket, with the padding lanes and the sentinel tail, on every repeat, and every repeat passes. Only the order inside a bucket varies. This is informational and does not affect the verdict.

## Comparison with predicted verdicts (`#1951`, batch notes)

| Test | Predicted | Observed |
| --- | --- | --- |
| `d6/original/normal`, `d6/original/boundary` | observational pass or stale-payload mismatch | pass |
| `d6/repaired/normal`, `d6/repaired/boundary` | pass | pass |
| `d6/repaired/refusal_k_not_div_bk` | clean refusal at `allgather_group_gemm_fixed.py:441` | clean refusal |

No result is unexpected, so no `#1709` classification is needed.

## Pinned sources

Before loading, [harness.py](../batches/d6-ag-group-gemm-001/harness.py) hashes the vendored D6 files and the imported pinned `triton_dist` modules against its pins and raises on mismatch. Every repeat exited `0` with no traceback in any log, so all pins matched at run time (inferred from the exit codes). On the development side, the two repository copies at `87e8c56cb` hash to these exact digests; the four installed module pins matched at run time (inferred from the exit codes) and were not re-hashed locally.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| D6 | Original (vendored, with 3-line header) | [`allgather_group_gemm.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py) | `1cd2b4c722ae0c91643634c152a7616651052a6f395e236e97cbeccc7362074e` |
| D6 | Repaired (vendored) | [`allgather_group_gemm_fixed.py`](../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py) | `221cad86eed14aace295b8e360bee8a232aa524daa1f44875c973a54f120f935` |
| Runtime | Installed `triton_dist/utils.py` (`7908e4ea`) | installed on GPU host | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| Runtime | Installed `triton_dist/kernels/nvidia/common_ops.py` (`7908e4ea`) | installed on GPU host | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| Runtime | Installed `triton_dist/kernels/nvidia/allgather.py` (`7908e4ea`) | installed on GPU host | `cc307dad7c15462897158bf2600632c7795dca820393dd7555aae5ab33ba99c7` |
| Runtime | Installed `triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py` (`7908e4ea`) | installed on GPU host | `3c410b39955401dd862d757281191962eb8f08cb5ef8a23a04acfd101f46a81f` |

## What this means

- **Owner list 40 item 16 for D6:** met for the repaired file `allgather_group_gemm_fixed.py`, together with the original for comparison.
- **DL-52:** `allgather_group_gemm_fixed.py` moves from "repaired files without an accepted GPU run" into the accepted-run list in [TargetLedger.md](../../../documents/TargetLedger.md), citing `d6-ag-group-gemm-001` (`#1986`).
- **D6 ledger row ([TargetLedger.md](../../../documents/TargetLedger.md)):** adds the one-line GPU note citing `d6-ag-group-gemm-001` (`#1986`): repaired and original pass, exact; refusal guard observed. Finding (I) and the I6/W2 `undocumented reliance` keep their classes.
- **`#1677–#1691`:** nothing to refer (inputs are integer-exact FP16).

## What the bundle does and does not show

| Claim | What the bundle shows |
| --- | --- |
| The repaired host entry (synchronous gather, routing, grouped GEMM) produces the reference on GPU | Yes, on one NVLink pair, 3 of 3 repeats, exact byte for byte, at a normal and a boundary geometry (non-divisible M, N tail, 3-tile K). |
| The `#190` Q2 (b1) `BLOCK_K ∤ K` guard refuses before any launch | Yes, on every repeat and rank. |
| The original is race-free (finding (I), I6/W2) | Not shown. The original also passes, which is consistent with the race not manifesting at these sizes on `sm_90`. |
| Part 2 external swizzle (`#1446`) | Not discharged. The swizzle kernel ran, and the routing tables pass, but a run is not a proof. |
| Multi-node, repeated calls and buffer reuse (DL-28) | Not covered. One call per repeat. |
| FP accuracy | Not claimed. Inputs are integer-exact. |

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, and judge (17 unit tests):
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/d6-ag-group-gemm-001 -p 'test_*.py'

# Replay the judgement of d6-ag-group-gemm-001 (#1986): check out request commit 87e8c56cb,
# extract results/d6-ag-group-gemm-001 from gpu-results commit e5b656f10, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/d6-ag-group-gemm-001 <path-to-results/d6-ag-group-gemm-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/d6-ag-group-gemm-001/judge.py \
  <path-to-results/d6-ag-group-gemm-001> --request-commit 87e8c56cb6f3bc5602953b943580af549371a41d
```
