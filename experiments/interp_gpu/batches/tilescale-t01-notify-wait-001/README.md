# `tilescale-t01-notify-wait-001`

Refs `#2587` (K1, TileScale port of Tutorial 01: Distributed Notify and Wait).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T01/notify_wait.py`](../../../../bench/tilelang/tutorials/T01/notify_wait.py)
(`producer_consumer_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `notify_wait/exact_wrap` | `NUM_INPUTS=64, QUEUE_SIZE=16, BLOCK_SIZE=128` (4 wrap-arounds), exact integer `int8` -> `fp32` | Bit-identical `pass` (`0 ULP`, `signal == 8` on every slot, `5/5` repeats) |
| `notify_wait/normal_wrap` | `NUM_INPUTS=48, QUEUE_SIZE=16, BLOCK_SIZE=128` (3 wrap-arounds), normal `fp32` | Bit-identical `pass` (`0 ULP`, `signal == 6` on every slot, `5/5` repeats) |
| `notify_wait/negative_shifted_input` | Unmodified kernel on `exact_wrap` geometry with `input_buf` row-rotated by `+1` | Deterministic `expected_mismatch` on `5/5` repeats (matches shifted reference, rejects flaky) |

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t01-notify-wait-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t01-notify-wait-001/test_tilescale_t01_notify_wait_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t01-notify-wait-001/judge.py <bundle> --request-commit <40-hex>`
