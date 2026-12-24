# GPU batch `tilescale-t06-k14-ring-nontma-003` (Refs #2587, K14)

Protocol-1 distributed GPU batch for the **project-written** TileScale kernel for K14, [k14_ring_reduce_non_tma.py](../../../../bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py). It mirrors Triton-distributed `kernel_ring_reduce_non_tma` ([reduce_scatter_final.py](../../../../bench/dist/tutorials/T06/reduce_scatter_final.py), `RS:639`). Neither pinned TileScale tree (`71e71457`, `9ba8a605`) has a non-TMA reduce-scatter fallback (#2683); owner list 79 item 3c asked for a project-written source.

No proof covers the source yet. The proof waits for the #2597 approach, so this batch is evidence for the source only.

## Supersedes -002

This batch supersedes [tilescale-t06-k14-ring-nontma-002](../tilescale-t06-k14-ring-nontma-002/README.md), itself an exact copy of [tilescale-t06-k14-ring-nontma-001](../tilescale-t06-k14-ring-nontma-001/README.md). Both runs, -001 in #2866 and -002 in #2890, failed in the harness before the kernel launched: rank 0's `dist.all_to_all_single` scatter raised `NCCL Error 1: unhandled cuda error`. The pairs had 1,257 and 2,647 MiB free (#2866) and 1,285 and 2,303 MiB free (#2890) against a stated 1 GiB. That memory is the cause is an inference the judge comments did not check.

Two things change, and nothing else:

- `free_memory_per_gpu_gib` goes from 1 to 8. The batch's tensors and the 4 MiB TileScale allocator need under 16 MiB per GPU, but each rank process also holds a CUDA context, the torch allocator, the NCCL communicator and its buffers, and the TileLang JIT; together about 1 to 2 GiB. 8 GiB leaves a margin of about four times and excludes the nearly full pairs of the failed runs.
- Each rank sets `NCCL_DEBUG=WARN` before the process group starts, unless the operator already set it (the protocol has no per-batch environment field, so `harness.py::run` sets it). A third failure then leaves the CUDA failure behind the NCCL error (for example `Cuda failure 'out of memory'`) in the rank logs. `NCCL_DEBUG=INFO` is not used: its INIT lines log the network interface address on every run, and `gpurun` scrubs the host name and user name but not addresses, so those logs could not be published.

The source, the cases, the inputs, the predictions, the judge and the tests are those of -002.

## Environment

- `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`, `free_memory_per_gpu_gib: 8` (raised from 1; see above).
- Exclusive pair: no (no timing, under 16 MiB per GPU).
- Assumption checked: `A8` (`p2p_native_atomic_supported`, `platform_facts.a8_link_failures`).
- Runtime modules: [modules.json](modules.json) (15 TileScale `71e71457` modules, each verified by SHA-256 before use).

## Inputs and launch

Inputs, the band expansion and the geometry are those of [t06-ring-nontma-002](../t06-ring-nontma-002/README.md): each rank expands its `int8` band `[32, N]` (values in `[-90, 90]`) into `[M, N]` with a per-band shift in `[-7, 7]`, so every 2-rank sum is exact in BF16. The harness scatters with `dist.all_to_all_single` (the T06 intra-node scatter on one node) and launches 16 programs with `BLOCK_SIZE = 32768` and 128 threads per program. A 32768-word guard filled with 992.0 follows the output and must stay untouched.

| Test | `M`, `N` | Prediction | Predicted verdict |
| --- | --- | --- | --- |
| `k14_ring_nontma/normal` | 576, 2048 (18 full blocks) | sum of both shards | `pass`; agrees with Triton-distributed |
| `k14_ring_nontma/boundary` | 526, 2050 (last block masked) | sum of both shards, guard untouched | `pass`; agrees with Triton-distributed |
| `k14_ring_nontma/negative_single_split` | 576, 2048 with `NUM_SPLITS = 1` | rank 0's shard only, against the 2-shard prediction | `expected_mismatch` on 5/5 |

The control runs the unmodified kernel; only a launch parameter changes. A control that matches the prediction is `unexpected_match` and fails the batch.

## Rule 10.6 comparison

Pass `--triton-bundle <results/t06-ring-nontma-002> --triton-request-commit <40-hex>` to `judge.py`. The judge validates that bundle with its own judge and compares `output` of `t06_ring_nontma/normal` and `t06_ring_nontma/boundary` bit for bit with `normal` and `boundary` on each rank.

## Checks

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-003/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-003 -p 'test_*.py'
```

The unit tests build synthetic bundles: an agreeing bundle passes, and each disagreeing positive case, a control matching the prediction, flaky outputs, a touched guard, an A8 violation and a wrong commit fail. `test_judge_fails_a_disagreeing_positive_case` fails if the judge's positive branch always passes.
