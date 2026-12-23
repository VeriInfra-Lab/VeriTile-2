# `tilescale-t02-allgather-001`

Refs `#2587` (K2, TileScale port of Tutorial 02: Intra-Node AllGather).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T02/intra_node_allgather.py`](../../../../bench/tilelang/tutorials/T02/intra_node_allgather.py)
(`all_gather_2d_put_block_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `intra_node_allgather/exact` | `WORLD_SIZE=2, M_PER_RANK=16, N=64, DISPATCH_BLOCK_NUM=1, SIGNAL_TARGET=1`, exact integer `int8` -> `fp16` | Bit-identical `pass` (`0 ULP`, `signal_buffer == [1, 1]`, `5/5` repeats) |
| `intra_node_allgather/normal` | `WORLD_SIZE=2, M_PER_RANK=16, N=64, DISPATCH_BLOCK_NUM=1, SIGNAL_TARGET=7`, normal `fp16` | Bit-identical `pass` (`0 ULP`, `signal_buffer == [7, 7]`, `5/5` repeats) |
| `intra_node_allgather/negative_zero_dispatch` | Unmodified kernel with `DISPATCH_BLOCK_NUM=0` (zero remote pushes) | Deterministic `expected_mismatch` on `5/5` repeats (matches zero-dispatch reference, rejects flaky) |

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t02-allgather-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t02-allgather-001/test_tilescale_t02_allgather_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t02-allgather-001/judge.py <bundle> --request-commit <40-hex>`
