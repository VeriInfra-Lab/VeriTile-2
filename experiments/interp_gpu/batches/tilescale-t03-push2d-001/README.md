# `tilescale-t03-push2d-001`

Refs `#2587` (K4, TileScale port of Tutorial 03: 2D Push-Relay AllGather).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T03/all_gather_push_2d.py`](../../../../bench/tilelang/tutorials/T03/all_gather_push_2d.py)
(`all_gather_push_2d_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no.

> Scope disclosure: on one 2-GPU NVLink pair (`WORLD_SIZE=2`), `nnodes1_intra` (`NNODES=1`)
> exercises the intra-node push path and `nnodes2_hop1` (`NNODES=2`) exercises the Hop-1
> cross-logical-node push path; the 2-hop relay branch (`peer_node_id != node_id` inside
> `peer_local_rank != local_rank`) requires `WORLD_SIZE >= 4` with all-to-all CUDA P2P.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `all_gather_push_2d/nnodes1_intra` | `WORLD_SIZE=2, NNODES=1, ELEMS_PER_RANK=128, SIGNAL_VALUE=11`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_2d/nnodes2_hop1` | `WORLD_SIZE=2, NNODES=2, ELEMS_PER_RANK=128, SIGNAL_VALUE=17`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_2d/negative_flipped_payload` | Unmodified `NNODES=1` kernel with staged payload `(-x - 1)` | Deterministic `expected_mismatch` on `5/5` repeats (matches flipped reference, rejects flaky) |

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push2d-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t03-push2d-001/test_tilescale_t03_push2d_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push2d-001/judge.py <bundle> --request-commit <40-hex>`
