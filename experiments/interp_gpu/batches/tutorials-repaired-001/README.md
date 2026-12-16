# `tutorials-repaired-001` — Repaired Tutorial GPU Batch

Protocol-1 distributed GPU batch for Issue `#1867` (owner list 41 item 3).
Measurements are pending; only a GPU result bundle at the merged request commit
supplies empirical evidence. The five already-announced batches
(`moe-coop-launch-001`, `dist-tutorials-001`, `dist-tutorials-002`,
`tutorial-03-06`, `tutorial-04-08`) are left unmodified.

## Audit of T01–T08 against the five announced batches

| Tutorial | Repaired variant file(s) in `bench/dist/tutorials/` | Repaired case in the 5 announced batches? | Status in `tutorials-repaired-001` |
| --- | --- | --- | --- |
| T01 | [01-distributed-notify-wait-fixed.py](../../../../bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py) | Yes — `dist-tutorials-001` (`tutorial01/fixed`) | Already covered |
| T02 | [02-intra-node-allgather-fixed.py](../../../../bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py) | Yes — `dist-tutorials-001` (`tutorial02/fixed`) | Already covered |
| T03 | [03-inter-node-allgather-fixed.py](../../../../bench/dist/tutorials/T03/03-inter-node-allgather-fixed.py), [03-inter-node-allgather-chunked.py](../../../../bench/dist/tutorials/T03/03-inter-node-allgather-chunked.py) | No — `tutorial-03-06` runs unmodified upstream `03-inter-node-allgather.py` | **Included** (`t03/fixed/*`, `t03/chunked/*`) |
| T04 | [04-deepseek-infer-all2all-fixed.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py) | No — `tutorial-04-08` runs unmodified upstream `04-deepseek-infer-all2all.py` | **Included** (`t04/fixed/*`) |
| T05 | [05-intra-node-reduce-scatter-fixed.py](../../../../bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py) | Yes — `dist-tutorials-002` (`t05/exact_aligned`, `t05/bf16_boundary`) | Already covered |
| T06 | [06-inter-node-reduce-scatter-fixed.py](../../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py) | No — `tutorial-03-06` loads only the unmodified upstream `06-inter-node-reduce-scatter.py`; its `harness_context` cases rebuild the context inside the harness with the same node-local index (`rank % local_world_size`), but no case runs the repaired file or its `create_reduce_scater_2d_ctx` | **Included** (`t06/fixed/*`, A8-checked) |
| T07 | [07-overlapping-allgather-gemm-fixed.py](../../../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py) | Yes — `dist-tutorials-002` (`t07/aligned`, `t07/straddle_boundary`) | Already covered |
| T08 | [08-overlapping-gemm-reduce-scatter-fixed.py](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py) + [reduce_scatter_mesh_fixed.py](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py), [08-overlapping-gemm-reduce-scatter-producer-fixed.py](../../../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-producer-fixed.py) (intermediate producer-only repair), [ring_reduce_scatter_repaired.py](../../../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py) | No — `tutorial-04-08` runs unmodified upstream `08-overlapping-gemm-reduce-scatter.py` | **Included** (`t08/mesh_fixed/*`, `t08/ring_repaired/*`) |

## Cases included

All 14 tests run under protocol 1 on one NVLink pair (`sm_90`, `gpus=2`,
`nodes=1`, `env="triton-dist"`, 3 fresh 2-rank repeats each). Tests launched
with `triton-dist-logical-nodes` (`logical_nodes=2`) provide single-host
logical-node coverage only and never count as physical multi-node runs.

- **T03 (`t03/fixed/*`, `t03/chunked/*`)**: `push_1d` and `push_2d` on
  `03-inter-node-allgather-fixed.py` (single-node and 2 logical nodes) and
  `03-inter-node-allgather-chunked.py` (2 logical nodes).
- **T04 (`t04/fixed/normal`, `t04/fixed/boundary`)**: `04-deepseek-infer-all2all-fixed.py`
  repaired K6 + K7 in default BF16 mode (`ONLINE_QUANT_FP8=False`) across 3
  double-buffered rounds.
- **T06 (`t06/fixed/one_node`, `t06/fixed/logical_nodes`)**: `06-inter-node-reduce-scatter-fixed.py`
  calling its repaired `create_reduce_scater_2d_ctx` directly under both
  `triton-dist` and `triton-dist-logical-nodes`. On `t06/fixed/one_node` (2 ranks
  on one node), `rank % local_world_size == rank`, so only `t06/fixed/logical_nodes`
  (`local_world_size = 1`) exercises the node-local index repair. T06 cites A8
  (`K12`/`K13`/`K14`), so the judge enforces `cudaDevP2PAttrNativeAtomicSupported`
  on both directed links (`0->1`, `1->0`).
- **T08 (`t08/mesh_fixed/*`, `t08/ring_repaired/*`)**:
  - `t08/mesh_fixed/normal` and `t08/mesh_fixed/boundary` run
    `08-overlapping-gemm-reduce-scatter-fixed.py` with `reduce_scatter_mesh_fixed.py`
    (repaired K19 `acq_rel` counter + repaired full-mesh signal zero-init and
    `wait_for_gemm_shard` device acquire). The intermediate producer-only file
    `08-overlapping-gemm-reduce-scatter-producer-fixed.py` is not run on its own;
    its repaired K19 `acq_rel` producer runs in both T08 variants through
    `08-overlapping-gemm-reduce-scatter-fixed.py`.
  - `t08/ring_repaired/normal` and `t08/ring_repaired/boundary` pair the
    repaired K19 `acq_rel` producer with
    [ring_reduce_scatter_repaired.py](../../../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py),
    which is **our own newly written single-CTA fused ring, not the upstream form**.

## Offline judging and self-test

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/tutorials-repaired-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorials-repaired-001 -p 'test_*.py'
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules.
