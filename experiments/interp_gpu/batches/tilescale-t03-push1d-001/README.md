# `tilescale-t03-push1d-001`

Refs `#2587` (K3, TileScale port of Tutorial 03: Intra-Node 1D Push AllGather).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T03/all_gather_push_1d.py`](../../../../bench/tilelang/tutorials/T03/all_gather_push_1d.py)
(`all_gather_push_1d_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `all_gather_push_1d/exact_64b` | `WORLD_SIZE=2, ELEMS_PER_RANK=64, SIGNAL_VALUE=11`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_1d/exact_512b` | `WORLD_SIZE=2, ELEMS_PER_RANK=512, SIGNAL_VALUE=23`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_1d/negative_flipped_payload` | Unmodified kernel on `exact_64b` with staged payload `(-x - 1)` | Deterministic `expected_mismatch` on `5/5` repeats (matches flipped reference, rejects flaky) |

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push1d-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t03-push1d-001/test_tilescale_t03_push1d_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push1d-001/judge.py <bundle> --request-commit <40-hex>`
