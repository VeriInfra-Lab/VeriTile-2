# GPU batch `tilescale-t06-k14-ring-nontma-002` (Refs #2587, K14)

Protocol-1 distributed GPU batch for the **project-written** TileScale kernel for K14, [k14_ring_reduce_non_tma.py](../../../../bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py). It mirrors Triton-distributed `kernel_ring_reduce_non_tma` ([reduce_scatter_final.py](../../../../bench/dist/tutorials/T06/reduce_scatter_final.py), `RS:639`). Neither pinned TileScale tree (`71e71457`, `9ba8a605`) has a non-TMA reduce-scatter fallback (#2683); owner list 79 item 3c asked for a project-written source.

No proof covers the source yet. The proof waits for the #2597 approach, so this batch is evidence for the source only.

## Rerun of -001

This batch is an exact copy of [tilescale-t06-k14-ring-nontma-001](../tilescale-t06-k14-ring-nontma-001/README.md) under a new batch id. The first run of -001 (#2866) failed in the harness before the kernel launched: the `dist.all_to_all_single` scatter raised NCCL "unhandled cuda error". Its rerun under the same batch id (#2871) failed at bundle sanitize because the bundle directory already existed, so a new batch id is needed. Nothing else differs: the source, the cases, the inputs, the predictions, the judge and the memory figure are those of -001.

## Environment

- `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`, `free_memory_per_gpu_gib: 1`.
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
python3 -B experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-002/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-002 -p 'test_*.py'
```

The unit tests build synthetic bundles: an agreeing bundle passes, and each disagreeing positive case, a control matching the prediction, flaky outputs, a touched guard, an A8 violation and a wrong commit fail. `test_judge_fails_a_disagreeing_positive_case` fails if the judge's positive branch always passes.
