# `tilescale-t08-k20-inter-node-p2p-001`

Refs `#2587` (K20, owner list 79 item 3c). Project-written (项目自写) source; not an upstream
TileScale kernel.

## Scope

Protocol-1 distributed GPU batch for the project-written TileScale source
[`bench/tilelang/tutorials/T08/k20_inter_node_p2p.py`](../../../../bench/tilelang/tutorials/T08/k20_inter_node_p2p.py)
(`inter_node_p2p_for_same_local_rank_kernel`). It targets one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`, `launcher: tilescale`,
`repeats: 5` fresh launches per test, `assumptions: ["A8"]`). Exclusive pair: no. Suggested `[gpu]`
request `free_memory_per_gpu_gib`: `1`.

## Origin and evidence boundary

- **Why project-written:** neither pinned TileScale tree (`71e71457`, `9ba8a605`) has a full-mesh
  or ring-mesh reduce-scatter (#2683). The source mirrors Triton-distributed
  `kernel_inter_node_p2p_for_same_local_rank` in
  [`reduce_scatter_mesh_fixed.py`](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py)
  (RS:475-490); its docstring lists the deviations (`T.put_block` with source first and an element
  count; compile-time `OFFSET`).
- **No Lean proof.** The cell stays unproved; the proof waits for the #2597 approach. This batch is
  runtime evidence for the source in the pinned TileScale environment only.
- **Logical nodes only.** The two ranks are two logical nodes of one GPU each
  (`LOCAL_WORLD_SIZE = 1`), so the put crosses NVLink, not an inter-node transport.
- **Not covered:** the intra-node scatter and ring reduction that produce `rs_per_node_buf`
  upstream; the batch stages that buffer from generated inputs. Completion relies on kernel end,
  `torch.cuda.synchronize()` and a host `dist.barrier`, where upstream uses
  `nvshmem_barrier_all_on_stream`.

## Rule 10.6 cross-front-end comparison

Reference-only scope: the judge compares against the source's pure-Python reference
(`reference_inter_node_p2p`). It does not compare against the Triton-distributed T08 GPU evidence
([#1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894)), which runs the whole mesh
reduce-scatter at another geometry.

## Tests and pre-run predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `k20_p2p/exact` | `WORLD_SIZE=2, LOCAL_WORLD_SIZE=1, M_PER_RANK=16, N=64, OFFSET=0, NUM_CTAS=1`, exact integer `int8` -> `bf16` | Bit-identical `pass` (rank 1's `p2p_buf` rows 0–15 hold rank 0's `rs_per_node_buf` rows 16–31, rank 0's rows 16–31 hold rank 1's rows 0–15, all else 0; 5/5 repeats) |
| `k20_p2p/normal` | as above with `NUM_CTAS=2` (both CTAs put the same bytes, as upstream), normal `bf16` | Bit-identical `pass` (5/5 repeats) |
| `k20_p2p/negative_self_put` | control: unmodified kernel with `OFFSET=1` (each rank puts its own shard to itself) | Deterministic `expected_mismatch` on 5/5 repeats (matches the self-put reference, rejects flaky) |

The control is a launch-parameter change, not a source mutant. The source mutants are in
[`check_sources.py`](../../../../bench/tilelang/tutorials/T08/check_sources.py) `--self-test`.

## Verification commands

- Regenerate or check the request: `python3 -B experiments/interp_gpu/batches/tilescale-t08-k20-inter-node-p2p-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t08-k20-inter-node-p2p-001 -p 'test_*.py'`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t08-k20-inter-node-p2p-001/judge.py <bundle> --request-commit <40-hex>`
