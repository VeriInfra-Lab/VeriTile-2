# `tilescale-t03-push2d-001`

Refs `#2587` (K4, TileScale port of Tutorial 03: 2D Push-Relay AllGather).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T03/all_gather_push_2d.py`](../../../../bench/tilelang/tutorials/T03/all_gather_push_2d.py)
(`all_gather_push_2d_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no. Suggested `[gpu]` request `free_memory_per_gpu_gib`: `1` (16 MiB symmetric
allocator and kilobyte-scale tensors).

## Lean Evidence and Scope Disclosure

- **Port origin:** `bench/tilelang/tutorials/T03/all_gather_push_2d.py` is a project-authored
  TileScale port mirroring the repaired Triton-distributed tutorial
  (`03-inter-node-allgather-fixed.py`, intra-node/logical-node 2D K4 slice under E-TS1), not the
  original; the pinned TileScale tree (`71e71457`) has no such tutorial.
- **Lean theorems on `main`:** `k4_implementsAll_completes` and `k4_post` in
  [`bench/tilelang/tutorials/T03/K4Correct.lean`](../../../../bench/tilelang/tutorials/T03/K4Correct.lean).
- **Proved instance vs. GPU geometry:** the Lean proof covers a reduced `2 × 2` logical-node
  instance (`WORLD_SIZE = 4`, `NNODES = 2`, including the diagonal 2-hop relays). This batch runs
  on `WORLD_SIZE = 2` (`NNODES = 1` or `2`, one rank per logical node, no 2-hop relay) and does
  **not** run the proved `2 × 2` instance; it is runtime evidence for the source and the TileScale
  environment, not a GPU run of the proved instance.
- **Negative control scope:** `all_gather_push_2d/negative_flipped_payload` is an input-data
  change (`-x - 1` staged payload) on the unmodified kernel showing that the judge separates
  outputs. It is **not** a source mutant corresponding to the Lean negative theorems
  (`k4_neg_scope_gpu`, `k4_neg_volatile_wait`).

> Scope disclosure: on one 2-GPU NVLink pair (`WORLD_SIZE=2`), `nnodes1_intra` (`NNODES=1`)
> exercises the intra-node push path and `nnodes2_hop1` (`NNODES=2`) exercises the Hop-1
> cross-logical-node push path; the 2-hop relay branch (`peer_node_id != node_id` inside
> `peer_local_rank != local_rank`) requires `WORLD_SIZE >= 4` with all-to-all CUDA P2P.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `all_gather_push_2d/nnodes1_intra` | `WORLD_SIZE=2, NNODES=1, ELEMS_PER_RANK=128, SIGNAL_VALUE=11`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_2d/nnodes2_hop1` | `WORLD_SIZE=2, NNODES=2, ELEMS_PER_RANK=128, SIGNAL_VALUE=17`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_2d/xfe_t03_fixed_one_node` | `WORLD_SIZE=2, NNODES=1, ELEMS_PER_RANK=32, SIGNAL_VALUE=10`, exact `tutorials-repaired-001` `t03/fixed/one_node/push_2d` input `x: int8[64]` (`seed=3010`) | Bit-identical `pass` (`5/5` repeats) and bit-identical cross-front-end match against `tutorials-repaired-001` `gathered` |
| `all_gather_push_2d/xfe_t03_fixed_logical_nodes` | `WORLD_SIZE=2, NNODES=2, ELEMS_PER_RANK=32, SIGNAL_VALUE=10`, exact `tutorials-repaired-001` `t03/fixed/logical_nodes/push_2d` input `x: int8[64]` (`seed=3010`) | Bit-identical `pass` (`5/5` repeats) and bit-identical cross-front-end match against `tutorials-repaired-001` `gathered` |
| `all_gather_push_2d/negative_flipped_payload` | Unmodified `NNODES=1` kernel with staged payload `(-x - 1)` | Deterministic `expected_mismatch` on `5/5` repeats (matches flipped reference, rejects flaky) |

## Cross-Front-End Comparison (Rule 10.6)

- Pass `--triton-bundle <tutorials-repaired-001-bundle>` to `judge.py` to compare
  `all_gather_push_2d/xfe_t03_fixed_one_node` and `all_gather_push_2d/xfe_t03_fixed_logical_nodes`
  (`symm_buf`, `int8[2, 32]`) bit-for-bit against Triton-distributed `tutorials-repaired-001`
  `t03/fixed/one_node/push_2d` and `t03/fixed/logical_nodes/push_2d` (`gathered`, `int8[64]`) on
  both ranks.

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push2d-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t03-push2d-001/test_tilescale_t03_push2d_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push2d-001/judge.py <bundle> --request-commit <40-hex>`
