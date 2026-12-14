# Distributed GPU comparison for Tutorials 04 and 08

[Issue #279](https://github.com/VeriInfra-Lab/VeriTile-2/issues/279) · [Request](../batches/tutorial-04-08/batch.json) · [Harness](../batches/tutorial-04-08/harness.py) · [Offline judge](../batches/tutorial-04-08/judge.py) · [Unit tests](../batches/tutorial-04-08/test_tutorial_04_08.py)

**Awaiting GPU results for `tutorial-04-08` (`Refs #279`).** Full two-GPU verdicts for Tutorial 04 (all-to-all) and Tutorial 08 (overlapping GEMM + reduce-scatter) await merging this batch to `main`, announcing `[gpu] tutorial-04-08` per [GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md), and judging the returned `results/tutorial-04-08` bundle offline. Existing 4-GPU path evidence for Tutorial 08 (`t08-path-001`) is recorded below; no GPU bundle exists yet on `gpu-results` for Tutorial 04.

## Existing `gpu-results` evidence (`t08-path-001`)

Branch `gpu-results` (commit `a1e06c7ea`, request commit `e9f584b00a8f10640282c0aded32fca52e552651`, executed `2026-12-06T05:54:56Z`–`05:58:07Z`) already holds empirical evidence for Tutorial 08 from batch [t08-path-001](../batches/t08-path-001/batch.json) on 4× NVIDIA H800 PCIe (`sm_90`, CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist 3.7.1+git7908e4ea`, `nvshmem_library 3.6.5`, `nvshmem_bindings 0.3.0`). See also [GpuInterNodeRuns.md](../../../documents/GpuInterNodeRuns.md).

| Test in `t08-path-001` | Launcher / ranks | GPU status | Observed behaviour |
| --- | --- | --- | --- |
| `one_node/tutorial` | `triton-dist`, 4 ranks | `ok` | All 4 ranks reported `has_fullmesh_nvlink()=False`; all 120 calls entered `reduce_scatter_for_each_node_ring` (`nnodes=1`) and passed T08's built-in `assert_close(atol=6e-2, rtol=6e-2)`. |
| `one_node/tutorial_heap_2e9` | `triton-dist`, 4 ranks, 2e9 heap | `ok` | Identical path and `ok` completion as default heap. |
| `logical_nodes/tutorial` | `triton-dist-logical-nodes`, 2×2 ranks | `ok` | Each logical node saw one NVLink pair (`has_fullmesh_nvlink()=True`); all 120 calls entered `reduce_scatter_for_each_node` (`nnodes=2`) and passed built-in `assert_close`. Logical-node coverage only. |
| `logical_nodes/tutorial_heap_2e9` | `triton-dist-logical-nodes`, 2×2 ranks, 2e9 heap | `ok` | Identical path and `ok` completion as default heap. |
| `logical_nodes/forced_ring` | `triton-dist-logical-nodes`, 2×2 ranks, `force_ring=true` | `runtime_error` | Failed on every rank with `AttributeError: 'NoneType' object has no attribute 'data_ptr'` in `reduce_scatter_for_each_node_ring` (`out_each_node=None` when `nnodes > 1`), matching the predicted host defect. |
| `logical_nodes/forced_ring_heap_2e9` | `triton-dist-logical-nodes`, 2×2 ranks, `force_ring=true`, 2e9 heap | `runtime_error` | Same predicted `AttributeError` on every rank. |

**Why `tutorial-04-08` is still required for `#279`:**

1. `gpu-results` contains **no** GPU run of Tutorial 04 (`04-deepseek-infer-all2all.py`).
2. `t08-path-001` ran Tutorial 08 as `__main__` on 4 GPUs with randomly generated `16384 × 12288 × 49152` inputs and returned only a 10-element `int32` path-metadata vector (`path`); it did not return raw output tensors on fixed-seed inputs for development-side comparison against the explored-schedule model on a two-GPU NVLink pair.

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
| `tutorial04/normal` | T04 K6 (`all_to_all_kernel`) + K7 (`calc_gather_index`), BF16 | `M=8, N=128, G=8, topk=2, rounds=3` (`MAX_M=16 = BM`), `normal` | `topology[6]`, `gather_index[16]`, `dispatch_splits[10]`, `dispatch_buf[32,128]`, `combined[16,128]` | awaiting GPU run |
| `tutorial04/boundary` | T04 K6 + K7, BF16 | `M=5, N=128, G=4, topk=3, rounds=3` (`MAX_M=15`, non-multiple of `BM=16`), `boundary` | `topology[6]`, `gather_index[15]`, `dispatch_splits[6]`, `dispatch_buf[30,128]`, `combined[15,128]` | awaiting GPU run |
| `tutorial04/special` | T04 K6 + K7, BF16 | `M=8, N=128, G=8, topk=2, rounds=3`, `special` BF16 tokens + valid `exp_indices` in `0..7` | `topology[6]`, `gather_index[16]`, `dispatch_splits[10]`, `dispatch_buf[32,128]`, `combined[16,128]` | awaiting GPU run |
| `tutorial08/normal` | T08 K19 (`kernel_gemm_rs_producer_persistent`) + `reduce_scatter_2d_op` | `M=256, N=512, K_local=64` (`BLOCK_M=128, BLOCK_N=256, BLOCK_K=64`, 2 N-tiles/chunk, `row_repeat=32, col_repeat=64`), `normal` | `topology[6]`, `reduced[128,512]` | awaiting GPU run |
| `tutorial08/boundary` | T08 K19 + `reduce_scatter_2d_op` | `M=256, N=512, K_local=72` (non-multiple of `BLOCK_K=64`, 16-byte TMA aligned), `boundary` | `topology[6]`, `reduced[128,512]` | awaiting GPU run |
| `tutorial08/special` | T08 K19 + `reduce_scatter_2d_op` | `M=256, N=512, K_local=64`, `special` BF16 `A, B` | `topology[6]`, `reduced[128,512]` | awaiting GPU run |

### Known static and formal scope boundaries

- **Tutorial 04** ([T04 REPORT](../../../bench/dist/tutorials/T04/REPORT.md)): the batch runs unmodified K6/K7 in default BF16 mode (`ONLINE_QUANT_FP8=False`), zeroing symmetric buffers and barrier-synchronizing before round 1. Unmodified K6 lacks CTA `__syncthreads()` before `putmem_nbi_block` (T04:233) and after `fence()` (T04:261), omits `quiet()` before `signal_op` (LIT-c05), and uses `NVSHMEM_CMP_EQ` (liveness hazard across rounds). K8/K9 FP8 quantization is outside this batch; K8 has a proved scale-mask row-bound overrun when `m % 16 != 0`.
- **Tutorial 08** ([T08 REPORT](../../../bench/dist/tutorials/T08/REPORT.md)): the batch runs unmodified `gemm_rs_multi_node` from cleared initial flags (`reset_barriers()` + barrier, matching single-call cleared-flags scope) with `M=256, N=512` so two CTAs update each chunk's `workspace` counter (`tiled_n = 2`). Unmodified K19 uses `sem="release"` on `tl.atomic_add`, and `reduce_scatter_2d_op` waits via `cuStreamWaitValue64` (W1).

## Explored-schedule model and judging criteria

[judge.py](../batches/tutorial-04-08/judge.py) validates protocol-v1 bundle integrity (`DONE`, `manifest.json`, `env.json`, `--request-commit`, per-test `meta.json`, input SHA-256 checks, raw `.tensor` digests, and `distinct` repeat counts) and compares every observed rank output across all 5 repeats against the explored-schedule model:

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

# Once results/tutorial-04-08 is fetched from gpu-results:
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tutorial-04-08/judge.py \
  results/tutorial-04-08 --request-commit <40-hex-request-commit>
```

## Verdict summary

| Tutorial | Status | Verdict |
| --- | --- | --- |
| Tutorial 04 (`04-deepseek-infer-all2all.py`) | Awaiting `[gpu] tutorial-04-08` run on 2× H800 | Pending |
| Tutorial 08 (`08-overlapping-gemm-reduce-scatter.py`) | 4-GPU path run `t08-path-001` (`a1e06c7ea`) `ok` on 1-node ring & 2×2 full-mesh; awaiting `[gpu] tutorial-04-08` 2-GPU tensor run | Pending |
