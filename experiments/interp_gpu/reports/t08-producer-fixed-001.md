# Tutorial 08 Producer-Only Repaired File on sm_90 (`t08-producer-fixed-001`)

[GPU Issue #2015](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2015) · [Batch Issue #1966](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1966) · [Batch PR #1979](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1979) · [Batch manifest](../batches/t08-producer-fixed-001/batch.json) · [Batch README](../batches/t08-producer-fixed-001/README.md) · [Harness](../batches/t08-producer-fixed-001/harness.py) · [Judge](../batches/t08-producer-fixed-001/judge.py) · [Unit tests](../batches/t08-producer-fixed-001/test_t08_producer_fixed_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: PASS. Accepted as a GPU result. All 4 tests pass under the batch judge** ([GPU issue #2015](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2015#issuecomment-7797761665), coordinator GPU judgement (delegated), 2026-12-17). The bundle [`results/t08-producer-fixed-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/1f7ec3dd6594e730170665708571ecd076090154/results/t08-producer-fixed-001) is on `gpu-results` commit `1f7ec3dd6594e730170665708571ecd076090154`, request commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`). The judge reports `pass` for both variants (`producer_fixed`, `original`) and for every test, finds no mismatch classes, and exits `0` (`--json` also exits `0` with `passed: true`). `gpurun check-platform` passes (`exit 0`). Every test's `meta.json` carries the DL-03 platform record, and every repeat on both ranks of every test exited `0` (3 of 3). **`reduced` matches the reference exactly:** on every rank, `reduced` has 1 distinct value across the 3 repeats and equals one of the 16 explored reference schedules (`max_abs` `0`, `max_ulp` `0`, `gate` `0`, no sentinel footprint, no NaN/Inf, exact band replication). **No test reports `tolerance`**, so nothing goes to `#1677–#1691`. **K21 (`add_continuous_kernel`, ring arm) did not run**: the full-mesh branch `reduce_scatter_for_each_node` ran instead of the ring path because `has_fullmesh_nvlink()` was `True`. **The use of the installed `nv_utils` file is not confirmed**: the harness imports `nv_utils` via `from triton_dist import nv_utils` and records neither `nv_utils.__file__` nor a hash. The original control passes too; that does not discharge the K19 `undocumented reliance` (`sem="release"` at `T08:279`) or the open consumer gaps (the W1/E-TD17 host-driver wait and the peer DMA visibility edge). Matching repeats do not show race freedom. Nothing in this bundle is called a bug.

## `t08-producer-fixed-001` GPU result

- **Result bundle:** [`results/t08-producer-fixed-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/1f7ec3dd6594e730170665708571ecd076090154/results/t08-producer-fixed-001) on `gpu-results` commit `1f7ec3dd6594e730170665708571ecd076090154` (parent `1d581612b`, the `moe-a2a-002` publication): 31 files, 1,380,941 bytes, `DONE` present, manifest SHA-256 `be34522c06e858d98e85b0f3a1d7c0b7b220d389cb50aa15bb769d2bbc18ecc7`. All 16 tensor files are named by the SHA-256 of their contents (re-hashed on the development side, 0 mismatches). Per the GPU-side publication comment, 60 IP address occurrences in 4 logs were replaced with `<ip>` for publication only; all other files are unchanged.
- **Request:** commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`, fork `main` containing PR `#1979`). The issue body carries the three machine-read lines and has never been edited. The judge, the platform check, and the batch self-test (`test_t08_producer_fixed_001.py`, 15 unit tests, all pass) ran from a source export of `9841961a8`.
- **Run and timing:** 2026-12-17, `06:31:28` to `06:34:32` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 of 3 repeats per test with one call per repeat from cleared flags, `env_mismatch: []`, `limits_exceeded: []`, all 4 of 4 required cases `ok` (each with `meta.json`, both logs, and `reduced` and `topology` outputs for both ranks). Each repeat took `13.6 s` to `20.0 s` against `timeout_s: 240`, with no timeout or `liveness` class. The only stderr warning is the torch device-id `UserWarning` (24 occurrences), plus NCCL and NVSHMEM informational lines.
- **Environment (`env.json`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes` 1, CUDA `12.6`, driver `565.57.01`, torch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea` (pin `7908e4ea`), NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Platform record (DL-03, `meta.json.platform`):** **present in all 4 tests**, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`, `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` has 3 repeats × 2 ranks of records in every test, all `P2P`. `gpurun check-platform` passes (**exit 0**, no output).
- **Physical GPU pair:** physical GPUs 2 and 3 (`CUDA_VISIBLE_DEVICES=2,3`, `GPURUN_NODES=1`, `NCCL_SOCKET_IFNAME=enp34s0f0`; the same pair as `moe-a2a-002`, `#2014`; no compute processes on either GPU at launch). The bundle records only CUDA-visible indices `[0, 1]`.
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t08-producer-fixed-001/judge.py <bundle> --request-commit 9841961a8bcc535a46089753900f2829e4227537` exits `0`, and also exits `0` with `--json` (`passed: true`). On the development side it ran under `python3 -I` (the judge adds `scripts/` to its own path).

## Per-test verdicts (per repeat and rank)

| Test | Source run | rep 0 r0 / r1 | rep 1 r0 / r1 | rep 2 r0 / r1 | `reduced`: distinct over 3 repeats | Footprint / NaN-Inf | `max_ulp` / `max_abs` / `gate` | Band replication | Judge verdict | Predicted (`#1966`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `t08/producer_fixed/normal` | `producer-fixed.py` (`acq_rel` at L279), `K_local=64` | ok / ok | ok / ok | ok / ok | 1 per rank | 0 / 0 | 0 / 0 / 0 | exact | **pass** | pass |
| `t08/producer_fixed/boundary` | same, `K_local=72` | ok / ok | ok / ok | ok / ok | 1 per rank | 0 / 0 | 0 / 0 / 0 | exact | **pass** | pass |
| `t08/original/normal` | pinned original (`release` at L279), `K_local=64` | ok / ok | ok / ok | ok / ok | 1 per rank | 0 / 0 | 0 / 0 / 0 | exact | **pass** | pass |
| `t08/original/boundary` | same, `K_local=72` | ok / ok | ok / ok | ok / ok | 1 per rank | 0 / 0 | 0 / 0 / 0 | exact | **pass** | pass |

`topology` is exact on every rank and repeat. Each test explored 16 reference schedules.

**Cross-bundle identity:** For each size and rank, `reduced` is byte-identical between `producer_fixed` and `original`. All 4 values (normal: `31611936…` / `462d952c…`; boundary: `898052b5…` / `b38eb42e…`) are also byte-identical to `tutorials-repaired-001` `t08/mesh_fixed` (`#1894`, [tutorials-repaired-001.md](tutorials-repaired-001.md)), which used the same sizes and inputs with the repaired mesh consumer.

## Consumer path and `from triton_dist import nv_utils`

- **Full-mesh consumer branch ran; K21 did not run:** On every rank of every repeat of every test (24 of 24 log lines), [harness.py](../batches/t08-producer-fixed-001/harness.py) printed `has_fullmesh_nvlink()=True consumer_path=reduce_scatter_for_each_node`. The executed consumer path is therefore full-mesh `reduce_scatter_for_each_node` with `nnodes=1` (host-driver wait, peer DMA, barrier, then K13 `kernel_ring_reduce_tma`). **K21 (`add_continuous_kernel`, ring arm) did not run**, because `has_fullmesh_nvlink()` was `True`.
- **Use of the installed `nv_utils` file is not confirmed:** The harness loads `reduce_scatter` through `importlib.import_module` and checks `ModuleType` and `__file__`, then verifies that the loaded tutorial binds the same `create_reduce_scater_2d_ctx` and `reduce_scatter_2d_op` objects as the verified installed module. However, harness line 164 imports `nv_utils` via `from triton_dist import nv_utils` without those checks. The call worked without traceback (unlike `#1961`, where package-attribute shadowing raised `AttributeError`) and returned `True` (expected on a 2-GPU NVLink pair with P2P transport), **but the bundle does not record `nv_utils.__file__` or a hash, so this judgement cannot confirm that the object came from the installed `triton_dist/nv_utils.py`**. That value only selects which consumer branch the harness reports; upstream `reduce_scatter_multi_node` makes its own dispatch call inside the verified installed `reduce_scatter.py` module. The batch is frozen (`#2015` ran), so this import stays as it is; the `#1989` sweep lists the batch as an announced exception, and any added check needs a superseding batch.

## Pinned sources

Before loading, [harness.py](../batches/t08-producer-fixed-001/harness.py) hashes the tutorial file and the installed `triton_dist/kernels/nvidia/reduce_scatter.py` against its pins and raises on mismatch. Every repeat exited `0` with no traceback in any log, so all pins matched at run time (inferred from the exit codes). On the development side, the two repository tutorial files at `9841961a8` hash to these exact digests and differ only in header line 3 and line 279 (`sem="release"` → `sem="acq_rel"`); the installed `reduce_scatter.py` pin matched at run time (inferred from the exit codes) and was not re-hashed locally.

| Row | Role | Source | SHA-256 |
| --- | --- | --- | --- |
| T08 | Producer-only repaired (`acq_rel` at L279) | [`08-overlapping-gemm-reduce-scatter-producer-fixed.py`](../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) | `80ecffb1e890c95aaf52b8b7301ebe1e1944fefe7f6623c914df33a5a0ae35b2` |
| T08 | Original (`release` at L279) | [`08-overlapping-gemm-reduce-scatter.py`](../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py) | `af627854762a23bc2e6e07dc88d5370efc45c5c905d5c50d63f500f8ffc2b896` |
| Runtime | Installed `triton_dist/kernels/nvidia/reduce_scatter.py` (`7908e4ea`) | installed on GPU host | `3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423` |

## What this means

- **Owner list 40 item 16 for T08:** **met for the producer-only repaired file.** The original ran in `tutorial-04-08` (`#1865`, [tutorial-04-08.md](tutorial-04-08.md)), and the full repaired files ran in `tutorials-repaired-001` (`#1894`, [tutorials-repaired-001.md](tutorials-repaired-001.md), where `ring_reduce_scatter_repaired.py` is **our own newly written single-CTA fused ring, not the upstream form**). This bundle adds the intermediate file `08-overlapping-gemm-reduce-scatter-producer-fixed.py` running on its own with the unmodified upstream consumer.
- **DL-52:** `08-overlapping-gemm-reduce-scatter-producer-fixed.py` moves into the accepted-run list in [TargetLedger.md](../../../documents/TargetLedger.md).
- **K19 / K13 / K21 rows:** K19's `undocumented reliance` class for the original is unchanged. K13 and K21 rows are unchanged because K21 did not run.
- **`#1677–#1691`:** Nothing to refer (no `tolerance` outcome).

## What is not shown

| Claim | What the bundle shows |
| --- | --- |
| The producer-only repaired file runs on its own with the unmodified upstream consumer and produces the reference | Yes, on one NVLink pair, from cleared flags, 3 of 3 repeats, exact against one explored schedule. |
| The K19 `acq_rel` change alters the result | No difference is observable. Outputs are byte-identical to the original's. |
| The original's K19 `undocumented reliance` is harmless | **Not shown.** The original also passes, which is consistent with `sm_90` masking it. The finding stays at documentation level. |
| Consumer path (K21 ring arm) | Full-mesh `reduce_scatter_for_each_node` with `nnodes=1` ran. **K21 (`add_continuous_kernel`, ring arm) did not run**, because `has_fullmesh_nvlink()` was `True`. |
| Use of the installed `nv_utils` file | **Not confirmed.** Neither `nv_utils.__file__` nor its hash was recorded; only that `has_fullmesh_nvlink` returned `True` is confirmed. |
| W1/E-TD17 host-driver wait and peer DMA visibility (K13 consumer) | **Not discharged.** |
| Multi-node (K20, `RS:540`) | **Not covered.** One physical node, one NVLink pair (`CUDA_VISIBLE_DEVICES=2,3`). |
| Repeated calls and flag reuse (DL-28) | **Not covered.** One call per repeat from cleared flags. |
| Race freedom, FP accuracy | **Not shown. Not claimed.** Any race-freedom claim rests on the Lean proofs cited in [T08 REPORT.md](../../../bench/dist/tutorials/T08/REPORT.md). |

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, model, and judge (15 unit tests):
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/t08-producer-fixed-001 -p 'test_*.py'

# Replay the judgement of t08-producer-fixed-001 (#2015): check out request commit 9841961a8,
# extract results/t08-producer-fixed-001 from gpu-results commit 1f7ec3dd6, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/t08-producer-fixed-001 <path-to-results/t08-producer-fixed-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/t08-producer-fixed-001/judge.py \
  <path-to-results/t08-producer-fixed-001> --request-commit 9841961a8bcc535a46089753900f2829e4227537
```
