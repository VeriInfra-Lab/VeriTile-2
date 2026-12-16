# Inter-node Tutorials 03 and 06 on Single-Host H800

[Issue #280](https://github.com/VeriInfra-Lab/VeriTile-2/issues/280) · [Epic #306](https://github.com/VeriInfra-Lab/VeriTile-2/issues/306) · [Hardware Ticket #353](https://github.com/VeriInfra-Lab/VeriTile-2/issues/353) · [Combined Request](../batches/tutorial-03-06/batch.json) · [Judge](../batches/tutorial-03-06/judge.py) · [Single-Host Coverage Note](../../../documents/GpuInterNodeRuns.md)

GPU results are empirical evidence only and never define semantics ([exchange protocol](../../../documents/GpuExchangeProtocol.md)).

## Summary and coverage classification

No second physical node is arranged for this project (user decision, 2026-11-12; [#353](https://github.com/VeriInfra-Lab/VeriTile-2/issues/353)). Under coordinator rule `6790800538`, runs under `triton-dist` (`NNODES=1`) count strictly as **single-node coverage** and are never reported as inter-node results; runs under `triton-dist-logical-nodes` (`meta.json` `"topology": "logical-nodes"`) run on one physical host (`GPURUN_NODES=1`) to exercise `nnodes > 1` program branches without inter-host NIC, RDMA/IBGDA, or host-isolation coverage; and any batch requiring `requires.nodes >= 2` returns `skipped_env`.

| Tutorial | Single-node control (`NNODES=1`) | Single-host logical nodes (`topology: "logical-nodes"`) | Physical 2-node (`requires.nodes: 2`) | Overall Ticket #280 disposition |
| --- | --- | --- | --- | --- |
| **Tutorial 03** (`03-inter-node-allgather.py`, K3 & K4) | **Pass** (single-node coverage only): 1×2 in [#434](https://github.com/VeriInfra-Lab/VeriTile-2/issues/434) and 1×4 in [#466](https://github.com/VeriInfra-Lab/VeriTile-2/issues/466), both `push_1d` and `push_2d`, exact byte match in every rank and repeat. | **Pass** (logical-node coverage only): 2×1 in [#434](https://github.com/VeriInfra-Lab/VeriTile-2/issues/434) (cross-node NBI put) and 2×2 in [#466](https://github.com/VeriInfra-Lab/VeriTile-2/issues/466) (cross-node NBI put + intra-node receive-then-forward relay), exact byte match in every rank and repeat. | **Hardware reason (`skipped_env`)**: host exposes `GPURUN_NODES=1`; no second physical node arranged. | **Verdict recorded + hardware reason recorded.** Unmodified K3/K4 kernels pass under both single-node and 2×1/2×2 logical-node topologies with harness-allocated `WORLD_SIZE`-word signal tensors (tutorial host's confirmed `(1,)` OOB allocation at `T03:276-278` is documented and avoided by the harness). |
| **Tutorial 06** (`06-inter-node-reduce-scatter.py`, K12 + `reduce_scatter_2d_op`) | **Pass** (single-node coverage only): 1×2 `tutorial_context` and `harness_context` in [#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435), 1×4 `harness_context` (global NVSHMEM barrier) in [#511](https://github.com/VeriInfra-Lab/VeriTile-2/issues/511), exact BF16 match in every rank and repeat. | **Classified mismatch on tutorial constructor + pass with harness context** (logical-node coverage only): unmodified `create_reduce_scater_2d_ctx` fails as predicted (`IndexError: list index out of range` on rank 1 at `T06:202`, `timeout` in [#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435)); harness context (`signal_bufs[rank % local_world_size]`, kernels unchanged) passes exact BF16 checks in 2×1 ([#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435)) and 2×2 with global NVSHMEM barrier ([#511](https://github.com/VeriInfra-Lab/VeriTile-2/issues/511)). | **Hardware reason (`skipped_env`)**: host exposes `GPURUN_NODES=1`; no second physical node arranged. | **Verdict, classified mismatch, and hardware reason recorded.** User decision (2026-11-13) counts the harness-context run as the logical-node run of Tutorial 06 while keeping the host-index defect recorded. |
| **Tutorial 03a** (`03a-inter-node-allgather.py`) | Out of scope | Out of scope | Out of scope | **Dropped (out of scope)**: AMD ROCSHMEM (`pyrocshmem`) program at the pin; unavailable on H800/CUDA (user decision, 2026-11-11). |

## Recorded GPU results and development-side verdicts

All four batches below ran on the single-node NVIDIA H800 PCIe (`sm_90`, `nodes=1`) server with CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea`, NVSHMEM library `3.6.5`, and NVSHMEM bindings `0.3.0`. Each bundle was re-verified on the development side with [judge.py](../batches/tutorial-03-06/judge.py) (`--suite-ref fork/gpu-results`), checking `DONE`, manifest digest, request commit, environment pins, `nodes == 1`, topology labels, regenerated input hashes, per-repeat output hashes, and exact byte equality against standard-library references (zero tolerance; all BF16 sums have magnitude ≤ 256 and are exact in BF16).

| Family | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: |
| Tutorial 03 (`ag03`) | 8 | 0 | 0 |
| Tutorial 06 (`rs06`) | 5 | 0 | 1 |
| Total | 13 | 0 | 1 |

The single failed Tutorial 06 run is the predicted host-index `IndexError`/`timeout` on unmodified `logical_nodes/tutorial_context`.

| Batch | Issue | Test ID | Ranks | Launcher / Topology | Coverage class | GPU status | Repeats | Wall (s) | Dev-side verdict |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| [`internode-logical-ag03-001`](../batches/internode-logical-ag03-001/batch.json) | [#434](https://github.com/VeriInfra-Lab/VeriTile-2/issues/434) | `one_node/push_1d` | 2 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 36.547 | `equal` (exact) |
| [`internode-logical-ag03-001`](../batches/internode-logical-ag03-001/batch.json) | [#434](https://github.com/VeriInfra-Lab/VeriTile-2/issues/434) | `one_node/push_2d` | 2 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 36.946 | `equal` (exact) |
| [`internode-logical-ag03-001`](../batches/internode-logical-ag03-001/batch.json) | [#434](https://github.com/VeriInfra-Lab/VeriTile-2/issues/434) | `logical_nodes/push_1d` | 2 | `triton-dist-logical-nodes` / `logical-nodes` (2×1) | `logical_nodes_single_host` | `ok` | 2 | 81.221 | `equal` (exact) |
| [`internode-logical-ag03-001`](../batches/internode-logical-ag03-001/batch.json) | [#434](https://github.com/VeriInfra-Lab/VeriTile-2/issues/434) | `logical_nodes/push_2d` | 2 | `triton-dist-logical-nodes` / `logical-nodes` (2×1) | `logical_nodes_single_host` | `ok` | 2 | 85.379 | `equal` (exact) |
| [`internode-logical-ag03-2x2-001`](../batches/internode-logical-ag03-2x2-001/batch.json) | [#466](https://github.com/VeriInfra-Lab/VeriTile-2/issues/466) | `one_node/push_1d` | 4 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 43.157 | `equal` (exact) |
| [`internode-logical-ag03-2x2-001`](../batches/internode-logical-ag03-2x2-001/batch.json) | [#466](https://github.com/VeriInfra-Lab/VeriTile-2/issues/466) | `one_node/push_2d` | 4 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 44.108 | `equal` (exact) |
| [`internode-logical-ag03-2x2-001`](../batches/internode-logical-ag03-2x2-001/batch.json) | [#466](https://github.com/VeriInfra-Lab/VeriTile-2/issues/466) | `logical_nodes/push_1d` | 4 | `triton-dist-logical-nodes` / `logical-nodes` (2×2) | `logical_nodes_single_host` | `ok` | 2 | 61.385 | `equal` (exact) |
| [`internode-logical-ag03-2x2-001`](../batches/internode-logical-ag03-2x2-001/batch.json) | [#466](https://github.com/VeriInfra-Lab/VeriTile-2/issues/466) | `logical_nodes/push_2d` | 4 | `triton-dist-logical-nodes` / `logical-nodes` (2×2) | `logical_nodes_single_host` | `ok` | 2 | 63.891 | `equal` (exact) |
| [`internode-logical-rs06-001`](../batches/internode-logical-rs06-001/batch.json) | [#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435) | `one_node/tutorial_context` | 2 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 36.595 | `equal` (exact) |
| [`internode-logical-rs06-001`](../batches/internode-logical-rs06-001/batch.json) | [#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435) | `one_node/harness_context` | 2 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 30.467 | `equal` (exact) |
| [`internode-logical-rs06-001`](../batches/internode-logical-rs06-001/batch.json) | [#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435) | `logical_nodes/harness_context` | 2 | `triton-dist-logical-nodes` / `logical-nodes` (2×1) | `logical_nodes_single_host` | `ok` | 2 | 83.275 | `equal` (exact) |
| [`internode-logical-rs06-001`](../batches/internode-logical-rs06-001/batch.json) | [#435](https://github.com/VeriInfra-Lab/VeriTile-2/issues/435) | `logical_nodes/tutorial_context` | 2 | `triton-dist-logical-nodes` / `logical-nodes` (2×1) | `logical_nodes_single_host` | `timeout` (`[None, 'runtime_error']`) | 1 | 239.856 | `failed as predicted` (`IndexError` at `T06:202`) |
| [`internode-logical-rs06-2x2-002`](../batches/internode-logical-rs06-2x2-002/batch.json) | [#511](https://github.com/VeriInfra-Lab/VeriTile-2/issues/511) | `one_node/harness_context` | 4 | `triton-dist` / none | `single_node_control` | `ok` | 2 | 45.571 | `equal` (exact, barrier `[-1, -1, 2]`) |
| [`internode-logical-rs06-2x2-002`](../batches/internode-logical-rs06-2x2-002/batch.json) | [#511](https://github.com/VeriInfra-Lab/VeriTile-2/issues/511) | `logical_nodes/harness_context` | 4 | `triton-dist-logical-nodes` / `logical-nodes` (2×2) | `logical_nodes_single_host` | `ok` | 2 | 51.330 | `equal` (exact, barrier `[-1, -1, 2]`) |

## Classified mismatches, deviations, and unexercised paths

1. **Tutorial 03 host signal allocation (`T03:276-278`, source defect, not executed as written):** The pinned tutorial allocates `symm_signals` with shape `(1,)` (one 8-byte word) while K3 and K4 index `symm_flag + k` for `0 <= k < WORLD_SIZE`, accessing out-of-bounds memory whenever `WORLD_SIZE > 1`. The file also lacks a `__main__` guard (`T03:256-299`). The [harness](../internode_logical/harness.py) loads only top-level definitions and allocates `WORLD_SIZE` signal words per buffer so that the unmodified K3 and K4 kernels execute cleanly.
2. **Tutorial 06 context constructor (`T06:202`, confirmed runtime mismatch, classified):** `create_reduce_scater_2d_ctx` indexes `signal_bufs[rank]` into a `local_world_size`-element list returned by `nvshmem_create_tensors`, raising `IndexError: list index out of range` on every rank outside node 0 before any kernel runs. Observed directly in `internode-logical-rs06-001` (`logical_nodes/tutorial_context`, rank 1 `runtime_error`, rank 0 stalled at `T06:205` until the 240 s timeout). The harness workaround (`signal_bufs[rank % local_world_size]`) leaves every Tutorial 06 kernel unchanged.
3. **Tutorial 06 4-rank intra-node barrier deviation:** On 4 GPUs spanning two NVLink pairs over PCIe, NVSHMEM's host-hash node team groups all 4 ranks into one team, so `BarrierAllContext(True)` would run compare-and-swap over PCIe outside its docstring preconditions. The 4-rank replacement batch `internode-logical-rs06-2x2-002` therefore selects `BarrierAllContext(False)` (global NVSHMEM stream barrier, reporting `[-1, -1, 2]`). Tutorial 06's atomic CAS barrier across nodes and the library's `putmem_on_stream` path (not called by Tutorial 06) remain unexercised empirically.
4. **Physical multi-node boundary (`requires.nodes: 2`):** Under `GPURUN_NODES=1`, both `gpurun.env.mismatches` (`needs 2 nodes; GPURUN_NODES allows 1`, also exercised by [`env-check-multinode-001`](../batches/env-check-multinode-001/batch.json)) and `gpurun.dist.refusals` (`starts ranks on one node; the batch requires 2`) return `skipped_env`. NIC/RDMA/IBGDA transport, cross-host rendezvous/bootstrap, host isolation, and network latency/failure modes are outside what single-host logical nodes test.

## Combined ticket batch (`tutorial-03-06`)

[`experiments/interp_gpu/batches/tutorial-03-06/batch.json`](../batches/tutorial-03-06/batch.json) packages the standard one-NVLink-pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: "triton-dist"`) coverage for both Tutorial 03 and Tutorial 06 into a single protocol-v1 `dist` manifest of 8 tests:

- `t03/one_node/push_1d`, `t03/one_node/push_2d` (`triton-dist`, `NNODES=1` single-node controls)
- `t03/logical_nodes/push_1d`, `t03/logical_nodes/push_2d` (`triton-dist-logical-nodes`, 2×1 logical nodes)
- `t06/one_node/tutorial_context`, `t06/one_node/harness_context` (`triton-dist`, `NNODES=1` single-node controls)
- `t06/logical_nodes/harness_context` (`triton-dist-logical-nodes`, 2×1 logical nodes)
- `t06/logical_nodes/tutorial_context` (`triton-dist-logical-nodes`, 2×1 logical nodes, `repeats: 1`, `timeout_s: 240`, predicted failure last and bounded)

This combined batch uses 2 GPUs (no 4-GPU operator exception required) and is validated offline by `gpurun.run.load_batch` and [test_tutorial_03_06.py](../batches/tutorial-03-06/test_tutorial_03_06.py). It has not been announced as a separate GPU issue because its 8 test cases are already covered (alongside 4-GPU 2×2 coverage) by the four recorded `gpu-results` bundles above; if the coordinator announces `tutorial-03-06`, [judge.py](../batches/tutorial-03-06/judge.py) judges the returned bundle directly.

## Relation to Lean proofs

The empirical results align with, and do not substitute for, the Lean proof artifacts in [T03/REPORT.md](../../../bench/dist/tutorials/T03/REPORT.md) and [T06/REPORT.md](../../../bench/dist/tutorials/T06/REPORT.md):

- For Tutorial 03, the signed 4-rank K3 and K4 full-grid theorems (`k3_implementsAll`, `k4_implementsAll`) and the repaired host variant (`03-inter-node-allgather-fixed.py`) address the same `(1,)` signal-buffer OOB defect avoided by the GPU harness, and the 2×2 GPU run confirms exact byte delivery along K4's two-hop cross-node + intra-node relay path.
- For Tutorial 06, the signed K12/host theorems (`FullHost.full_judgment`, `FullHost.full_s7`) and repaired constructor (`06-inter-node-reduce-scatter-fixed.py`) address the exact `signal_bufs[rank]` `IndexError` confirmed by `logical_nodes/tutorial_context`, while the GPU harness-context runs confirm exact BF16 reduce-scatter sums on both 2×1 and 2×2 logical topologies.

## Provenance and replay

| Batch | Request commit | Result commit (`gpu-results`) | Manifest SHA-256 |
| --- | --- | --- | --- |
| `internode-logical-ag03-001` | `4e9a91a52577f00649442e2454b8bb51cbab42a7` | `c8bc3631b45c9b2071ddf52e0b9de0394d4c6425` | `fab1302cec2d3d50a35efd8b6d3a640e91ad71f483c174d09e6b35f4923c6d53` |
| `internode-logical-ag03-2x2-001` | `7ba67107219a2f0b9b9ce57d19a2c58e5fb4cdc1` | `5ec495c7ca599c22fbe546a2351bb0d47524ca14` | `f7dca6e6bae8807d2c958195f4ae1fa7f629a2f5ecf7b6d0121a6506397f7641` |
| `internode-logical-rs06-001` | `4e9a91a52577f00649442e2454b8bb51cbab42a7` | `326fa57e4a063af67062a4b3cf48865824b3609c` | `c7d6f5d84cafdcf1055d23da3de84c2bc964d5a627ae2017917223afa5339e24` |
| `internode-logical-rs06-2x2-002` | `dc341e6d83ad054d647224b6752466e6dee8ba97` | `73a5723130934b1e59d93c5750b4d9d0e9cccd7d` | `9cb3eb09a4e02c36148ddccf403afb5402b2f87db5c2680ba36b277c08ea9792` |

To replay the self-tests and re-verify all four recorded `gpu-results` bundles from the repository root:

```sh
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorial-03-06 -p 'test_*.py' -v
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/internode_logical -p 'test_*.py'
git fetch fork gpu-results
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tutorial-03-06/judge.py --suite-ref fork/gpu-results
```

To judge a newly returned `tutorial-03-06` bundle at a pinned 40-hex request commit:

```sh
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tutorial-03-06/judge.py \
  --bundle <path-to-results/tutorial-03-06> --request-commit <40-hex-request-commit>
```
