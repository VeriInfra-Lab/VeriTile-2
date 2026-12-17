# Distributed GPU comparison for Tutorials 04 and 08

[Issue #279](https://github.com/VeriInfra-Lab/VeriTile-2/issues/279) · [Request](../batches/tutorial-04-08/batch.json) · [Harness](../batches/tutorial-04-08/harness.py) · [Offline judge](../batches/tutorial-04-08/judge.py) · [Unit tests](../batches/tutorial-04-08/test_tutorial_04_08.py)

**Judged: T04 and T08 pass; all 6 tests pass under the batch judge, at 0 ULP on finite elements; `tutorial08/special` checks NaN propagation only** ([GPU issue #1865](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1865), coordinator GPU judgement (delegated), 2026-12-16). The bundle [`results/tutorial-04-08`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/24faab982b1c8a7bb82a9988e49945f953e1c00f/results/tutorial-04-08) is on `gpu-results` commit `24faab982b1c8a7bb82a9988e49945f953e1c00f`, request commit `88fcd2d4e6712b8e699abc640148193943240d2a`. The allowed-output set comes from the judge's **independent Python re-implementation** of the explored-schedule model (`_explore_t04_schedules`, `_explore_t08_schedules`), not from the VeriTile interpreter or the Lean explorer; the interpreter comparison that `#279` asks for remains open ([#1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889), item 2). Only the original kernels ran, and neither is proved race-free, so matching outputs do not show race freedom. Nothing in this bundle is called a bug. See [`tutorial-04-08` GPU result](#tutorial-04-08-gpu-result).

## `tutorial-04-08` GPU result

- **Result bundle:** [`results/tutorial-04-08`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/24faab982b1c8a7bb82a9988e49945f953e1c00f/results/tutorial-04-08) on `gpu-results` commit `24faab982b1c8a7bb82a9988e49945f953e1c00f` (63 files, `DONE` present, manifest SHA-256 `3e1c000dcc38806234efbc665c5ff8351c296502dfe5f81cbcd4632005d4ad77`). All 42 tensor file names equal the SHA-256 of their contents.
- **Request:** announcement commit `88fcd2d4e6712b8e699abc640148193943240d2a`. `batch.json`, `harness.py` and `judge.py` under `batches/tutorial-04-08/`, `scripts/gpurun/` and `scripts/interp/` are byte-identical at that commit and at the `main` this report was written on.
- **Run:** 2026-12-16, 17:44:16 to 17:52:12 UTC; 2 ranks on one NVLink pair of one physical node, 5 fresh repeats per test, every repeat on both ranks exited 0 (13.7 s to 35.2 s each against `timeout_s` 600). Manifest `env_mismatch` and `limits_exceeded` are empty.
- **Environment (`env.json`):** 2 × NVIDIA H800 PCIe (`sm_90`), `nodes` 1, CUDA 12.6, driver 565.57.01, Python 3.11.17, torch 2.8.0+cu126, Triton 3.7.1, `triton_dist` 3.7.1+git7908e4ea, NVSHMEM library 3.6.5, NVSHMEM bindings 0.3.0.
- **Platform record (DL-03, `meta.json.platform`):** present in all 6 tests, no `platform_error`. The GPU side ran on physical GPUs 4 and 5 (`CUDA_VISIBLE_DEVICES=4,5`), which the record lists as visible devices `[0, 1]`; `cudaDevP2PAttrNativeAtomicSupported` is `true` for 0->1 and 1->0; `nvlink` is 8 for 0->1 and 1->0. `gpurun check-platform` on the bundle passes (exit 0). No test in this batch cites A8.
- **Source pin:** the harness hashes the installed T04, T08 and `reduce_scatter.py` sources against the pins [below](#pinned-sources-and-tutorial-04-08-manifest) before loading them and raises on a mismatch; every repeat exited 0, so the pins matched at run time (inferred from the exit codes).
- **Judge:** `judge.py <bundle> --request-commit 88fcd2d4e6712b8e699abc640148193943240d2a` reports `Tutorial 04: pass` and `Tutorial 08: pass` with no mismatch classes and exits 0. Every output had one distinct value across the 5 repeats, and that value is in the allowed set, so no test is flaky.

| Test | Explored schedules | Judge verdict | Per-rank result (5 of 5 repeats, 1 distinct value each) |
| --- | ---: | --- | --- |
| `tutorial04/normal` | 24 | **pass** | all outputs bit-identical to an allowed state, 0 ULP |
| `tutorial04/boundary` | 24 | **pass** | all outputs bit-identical to an allowed state, 0 ULP |
| `tutorial04/special` | 24 | **pass** | all outputs bit-identical to an allowed state, 0 ULP |
| `tutorial08/normal` | 16 | **pass** | `reduced`, `topology` bit-identical to an allowed state, 0 ULP |
| `tutorial08/boundary` | 16 | **pass** | `reduced`, `topology` bit-identical to an allowed state, 0 ULP |
| `tutorial08/special` | 16 | **pass** (NaN propagation only) | `topology` bit-identical. `reduced`: all 65,536 elements are NaN in the outputs and in the reference, on both ranks; the comparator counts NaN against NaN as a match. The NaN encodings differ: the GPU writes `0x7FFF`, the reference `0x7FC0` |

**Scope of the evidence.**

- `tutorial08/special` checks NaN propagation only, not values. The numerical evidence for T08 is `normal` and `boundary`, which are bitwise.
- The allowed set comes from the judge's Python model. The comparison with the VeriTile interpreter over the explored schedules is open ([#1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889), item 2).
- Only the original kernels ran (T04 K6/K7 in default BF16 mode; T08 K19 with `reduce_scatter_2d_op`). Neither original is proved race-free: the T04 report records the verbatim folded dispatch and combine launches as rejected source programs, and the T08 report records that the release-only counter gives no happens-before path in a hand-assembled history. Matching outputs therefore do not show race freedom. The repaired files (`04-deepseek-infer-all2all-fixed.py`, `08-overlapping-gemm-reduce-scatter-fixed.py`, `08-overlapping-gemm-reduce-scatter-producer-fixed.py`) did not run in this batch. `04-deepseek-infer-all2all-fixed.py` (BF16 only), `08-overlapping-gemm-reduce-scatter-fixed.py` with `reduce_scatter_mesh_fixed.py`, and the repaired K19 producer with `ring_reduce_scatter_repaired.py` (our own newly written single-CTA fused ring, not the upstream form) subsequently ran and were judged `pass` against the judge's independent Python explored-schedule model (0 ULP, all finite, 3/3 repeats, not evidence of race freedom) in batch `tutorials-repaired-001` ([#1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894); see [tutorials-repaired-001.md](tutorials-repaired-001.md)). `08-overlapping-gemm-reduce-scatter-producer-fixed.py` is not run on its own; its repaired K19 producer runs through `08-overlapping-gemm-reduce-scatter-fixed.py` (batch README).
- The run used 2 ranks on one NVLink pair of one host. K8/K9 FP8 quantization is outside the batch.

## Existing `gpu-results` evidence (`t08-path-001`)

Branch `gpu-results` (commit `a1e06c7ea`, request commit `e9f584b00a8f10640282c0aded32fca52e552651`, executed `2026-12-06T05:54:56Z`–`05:58:07Z`) already holds empirical evidence for Tutorial 08 from batch [t08-path-001](../batches/t08-path-001/batch.json) on 4× NVIDIA H800 PCIe (`sm_90`, CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist 3.7.1+git7908e4ea`, `nvshmem_library 3.6.5`, `nvshmem_bindings 0.3.0`). See also [GpuInterNodeRuns.md](../../../documents/GpuInterNodeRuns.md).

| Family | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: |
| Tutorial 08 (`t08-path-001`) | 0 | 4 | 2 |
| Total | 0 | 4 | 2 |

These 4 `ok` runs passed Tutorial 08's own `assert_close(atol=6e-2, rtol=6e-2)` check (six times looser than the protocol's `1e-2` gate) with no raw-byte comparison against a reference tensor (`reference.kind == "none"`); the 2 `Failed` runs are the predicted `runtime_error` failures on `logical_nodes/forced_ring` and `logical_nodes/forced_ring_heap_2e9`.

| Test in `t08-path-001` | Launcher / ranks | GPU status | Observed behaviour |
| --- | --- | --- | --- |
| `one_node/tutorial` | `triton-dist`, 4 ranks | `ok` | All 4 ranks reported `has_fullmesh_nvlink()=False`; all 120 calls entered `reduce_scatter_for_each_node_ring` (`nnodes=1`) and passed T08's built-in `assert_close(atol=6e-2, rtol=6e-2)`. |
| `one_node/tutorial_heap_2e9` | `triton-dist`, 4 ranks, 2e9 heap | `ok` | Identical path and `ok` completion as default heap. |
| `logical_nodes/tutorial` | `triton-dist-logical-nodes`, 2×2 ranks | `ok` | Each logical node saw one NVLink pair (`has_fullmesh_nvlink()=True`); all 120 calls entered `reduce_scatter_for_each_node` (`nnodes=2`) and passed built-in `assert_close`. Logical-node coverage only. |
| `logical_nodes/tutorial_heap_2e9` | `triton-dist-logical-nodes`, 2×2 ranks, 2e9 heap | `ok` | Identical path and `ok` completion as default heap. |
| `logical_nodes/forced_ring` | `triton-dist-logical-nodes`, 2×2 ranks, `force_ring=true` | `runtime_error` | Failed on every rank with `AttributeError: 'NoneType' object has no attribute 'data_ptr'` in `reduce_scatter_for_each_node_ring` (`out_each_node=None` when `nnodes > 1`), matching the predicted host defect. |
| `logical_nodes/forced_ring_heap_2e9` | `triton-dist-logical-nodes`, 2×2 ranks, `force_ring=true`, 2e9 heap | `runtime_error` | Same predicted `AttributeError` on every rank. |

**Why `tutorial-04-08` was required for `#279`:**

1. Before `tutorial-04-08`, `gpu-results` contained **no** GPU run of Tutorial 04 (`04-deepseek-infer-all2all.py`).
2. `t08-path-001` ran Tutorial 08 as `__main__` on 4 GPUs with randomly generated `16384 × 12288 × 49152` inputs and returned only a 10-element `int32` path-metadata vector (`path`); it did not return raw output tensors on fixed-seed inputs for development-side comparison on a two-GPU NVLink pair.

## Pinned sources and `tutorial-04-08` manifest

The harness verifies the exact SHA-256 of each installed file from Triton-distributed `7908e4ea` before executing any kernel:

| Pinned file (`Triton-distributed@7908e4ea`) | SHA-256 |
| --- | --- |
| `tutorials/04-deepseek-infer-all2all.py` | `8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e` |
| `tutorials/08-overlapping-gemm-reduce-scatter.py` | `a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb` |
| `python/triton_dist/kernels/nvidia/reduce_scatter.py` | `3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423` |

Batch `tutorial-04-08` (`protocol: 1`, `mode: "dist"`, `requires: {sm: 90, gpus: 2, nodes: 1, env: "triton-dist"}`, `timeout_s: 600`) defines 6 tests, each running `ranks: 2`, `launcher: "triton-dist"`, `repeats: 5`:

| Test ID | Tutorial & kernels | Geometry & input class | Outputs per rank | Status |
| --- | --- | --- | --- | --- |
| `tutorial04/normal` | T04 K6 (`all_to_all_kernel`) + K7 (`calc_gather_index`), BF16 | `M=8, N=128, G=8, topk=2, rounds=3` (`MAX_M=16 = BM`), `normal` | `topology[6]`, `gather_index[16]`, `dispatch_splits[10]`, `dispatch_buf[32,128]`, `combined[16,128]` | pass, 5/5 repeats (#1865) |
| `tutorial04/boundary` | T04 K6 + K7, BF16 | `M=5, N=128, G=4, topk=3, rounds=3` (`MAX_M=15`, non-multiple of `BM=16`), `boundary` | `topology[6]`, `gather_index[15]`, `dispatch_splits[6]`, `dispatch_buf[30,128]`, `combined[15,128]` | pass, 5/5 repeats (#1865) |
| `tutorial04/special` | T04 K6 + K7, BF16 | `M=8, N=128, G=8, topk=2, rounds=3`, `special` BF16 tokens + valid `exp_indices` in `0..7` | `topology[6]`, `gather_index[16]`, `dispatch_splits[10]`, `dispatch_buf[32,128]`, `combined[16,128]` | pass, 5/5 repeats (#1865) |
| `tutorial08/normal` | T08 K19 (`kernel_gemm_rs_producer_persistent`) + `reduce_scatter_2d_op` | `M=256, N=512, K_local=64` (`BLOCK_M=128, BLOCK_N=256, BLOCK_K=64`, 2 N-tiles/chunk, `row_repeat=32, col_repeat=64`), `normal` | `topology[6]`, `reduced[128,512]` | pass, 5/5 repeats (#1865) |
| `tutorial08/boundary` | T08 K19 + `reduce_scatter_2d_op` | `M=256, N=512, K_local=72` (non-multiple of `BLOCK_K=64`, 16-byte TMA aligned), `boundary` | `topology[6]`, `reduced[128,512]` | pass, 5/5 repeats (#1865) |
| `tutorial08/special` | T08 K19 + `reduce_scatter_2d_op` | `M=256, N=512, K_local=64`, `special` BF16 `A, B` | `topology[6]`, `reduced[128,512]` | pass, 5/5 repeats (#1865) |

### Known static and formal scope boundaries

- **Tutorial 04** ([T04 REPORT](../../../bench/dist/tutorials/T04/REPORT.md)): the batch runs unmodified K6/K7 in default BF16 mode (`ONLINE_QUANT_FP8=False`), zeroing symmetric buffers and barrier-synchronizing before round 1. Unmodified K6 lacks CTA `__syncthreads()` before `putmem_nbi_block` (T04:233) and after `fence()` (T04:261), omits `quiet()` before `signal_op` (LIT-c05), and uses `NVSHMEM_CMP_EQ` (liveness hazard across rounds). K8/K9 FP8 quantization is outside this batch; K8 has a proved scale-mask row-bound overrun when `m % 16 != 0`.
- **Tutorial 08** ([T08 REPORT](../../../bench/dist/tutorials/T08/REPORT.md)): the batch runs unmodified `gemm_rs_multi_node` from cleared initial flags (`reset_barriers()` + barrier, matching single-call cleared-flags scope) with `M=256, N=512` so two CTAs update each chunk's `workspace` counter (`tiled_n = 2`). Unmodified K19 uses `sem="release"` on `tl.atomic_add`, and `reduce_scatter_2d_op` waits via `cuStreamWaitValue64` (W1).

## Independent Python explored-schedule model and judging criteria

[judge.py](../batches/tutorial-04-08/judge.py) validates protocol-v1 bundle integrity (`DONE`, `manifest.json`, `env.json`, `--request-commit`, per-test `meta.json`, input SHA-256 checks, raw `.tensor` digests, and `distinct` repeat counts) and compares every observed rank output across all 5 repeats against an **independent Python re-implementation** of the explored-schedule model (`_explore_t04_schedules` and `_explore_t08_schedules`). Neither the VeriTile interpreter nor the Lean explorer produces the allowed output set in this PR, so the interpreter comparison required by `#279` remains open ([#1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889), item 2):

- **Tutorial 04**: explores all `4! = 24` peer-CTA delivery schedules across the 2×2 rank grid for each dispatch and combine phase across 3 double-buffered rounds, together with K7's stable argsort gather index. All 24 schedules are confluent; BF16 outputs (`dispatch_buf`, `combined`) carry zero arithmetic, so finite elements require exact bit equality (`max_ulp == 0`) in addition to the protocol-v1 checks.
- **Tutorial 08**: explores producer N-tile arrival orders, K-accumulation modes (flat and `BLOCK_K=64` chunked IEEE-754 FP32), all `2! = 2` peer reduction permutations, and both K19-faithful BF16-intermediate reduction (`bf16(P_0) + bf16(P_1)`) and single-rounded FP32 reduction (`16` schedule combinations total). Outputs are checked with [compare.py](../../../scripts/interp/compare.py) (exact footprint, exact NaN/Inf positions, finite float gate `|gpu - ref| <= 1e-2 + 1e-2 * |ref|`) plus intra-band replication consistency (`row_repeat=32, col_repeat=64`) to catch torn tile writes.
- **Mismatch classification** (per [GpuExchangeProtocol.md §7](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only)):
  - `semantics`: footprint violation, exact integer/split/index mismatch, NaN/Inf mismatch, T04 BF16 bit corruption, T08 torn band replication, or finite error beyond the BF16 tolerance band.
  - `tolerance`: finite float difference exceeding `1e-2 + 1e-2 * |ref|` while remaining within the BF16 rounding band (`0.1 + 0.05 * max(|ref|)`) with intact band replication.
  - `flaky`: more than one distinct output hash observed across the 5 repeats.
  - `environment`: `skipped_env`, `input_mismatch`, or unexpected `topology` vector.
  - `liveness` / `runtime`: `timeout` or `compile_error` / `runtime_error` on the GPU side.

## Replay and judgment commands

```sh
# CPU-only validation of manifest, harness mocks, model, and judge:
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorial-04-08 -p 'test_*.py'

# Replay the judgement of tutorial-04-08 (#1865): check out request commit 88fcd2d4e,
# extract results/tutorial-04-08 from gpu-results commit 24faab982, then:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/tutorial-04-08 <path-to-results/tutorial-04-08>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tutorial-04-08/judge.py \
  <path-to-results/tutorial-04-08> --request-commit 88fcd2d4e6712b8e699abc640148193943240d2a
```

## Verdict summary

| Tutorial | Status | Verdict |
| --- | --- | --- |
| Tutorial 04 (`04-deepseek-infer-all2all.py`) | `tutorial-04-08` (#1865) ran the original K6/K7 on 2× H800, 5/5 repeats per test; repaired `04-deepseek-infer-all2all-fixed.py` (BF16) judged `pass` in [tutorials-repaired-001.md](tutorials-repaired-001.md) (#1894); VeriTile interpreter comparison open ([#1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889)) | **pass** against the Python model, 0 ULP; not evidence of race freedom |
| Tutorial 08 (`08-overlapping-gemm-reduce-scatter.py`) | 4-GPU path run `t08-path-001` (`a1e06c7ea`) `ok` on 1-node ring & 2×2 full-mesh; `tutorial-04-08` (#1865) ran the original K19 on 2× H800, 5/5 repeats per test; repaired `mesh_fixed` and `ring_repaired` (our own newly written single-CTA fused ring, not the upstream form) judged `pass` in [tutorials-repaired-001.md](tutorials-repaired-001.md) (#1894); VeriTile interpreter comparison open ([#1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889)) | **pass** against the Python model, 0 ULP (`special` checks NaN propagation only); not evidence of race freedom |
