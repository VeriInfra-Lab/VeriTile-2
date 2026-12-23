# `tilescale-t01-notify-wait-001`

Refs `#2587` (K1, TileScale port of Tutorial 01: Distributed Notify and Wait).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T01/notify_wait.py`](../../../../bench/tilelang/tutorials/T01/notify_wait.py)
(`producer_consumer_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no. Suggested `[gpu]` request `free_memory_per_gpu_gib`: `1` (16 MiB symmetric
allocator and kilobyte-scale tensors).

## Lean Evidence and Scope Disclosure

- **Port origin:** `bench/tilelang/tutorials/T01/notify_wait.py` is a project-authored TileScale
  port mirroring the repaired Triton-distributed tutorial (`01-distributed-notify-wait-fixed.py`),
  not the original; the pinned TileScale tree (`71e71457`) has no such tutorial.
- **Lean theorems on `main`:** `k1_implementsAll_completes` and `k1_post` in
  [`bench/tilelang/tutorials/T01/Correct.lean`](../../../../bench/tilelang/tutorials/T01/Correct.lean).
- **Proved instance vs. GPU geometry:** the Lean proof covers a reduced instance (`2` ranks,
  `NUM_INPUTS = 4`, `QUEUE_SIZE = 2`, `BLOCK_SIZE = 2`, `1` producer + `1` consumer CTA). This
  batch runs larger geometries (`NUM_INPUTS = 64` or `48`, `QUEUE_SIZE = 16`, `BLOCK_SIZE = 128`,
  `4 + 4` CTAs) and does **not** run the proved instance; it is runtime evidence for the source
  and the TileScale environment, not a GPU run of the proved instance.
- **Negative control scope:** `notify_wait/negative_shifted_input` is an input-data change
  (row-rotated `input_buf`) on the unmodified kernel showing that the judge separates outputs.
  It is **not** a source mutant corresponding to the Lean negative theorems
  (`k1_neg_scope_gpu`, `k1_neg_volatile_wait`).

## Cross-Front-End Comparison (Rule 10.6)

- **Accepted reference-only scope (coordinator decision on `#2781`):** this batch judges offline
  against the port's pure-Python reference (`reference_notify_wait`) and does **not** compare
  against `dist-tutorials-001` (`tutorial01/fixed`, `#1862`). Reason: `dist-tutorials-001` runs
  an asymmetric `16` producer + `4` consumer CTA geometry (`num_inputs = 2025`, `queue_size = 32`,
  `259,200` `fp32` elements, `int64` signals), whereas this TileScale port uses `int32` signals
  and symmetric `4 + 4` CTAs on smaller wrap geometries (`NUM_INPUTS = 64`/`48`, `QUEUE_SIZE = 16`).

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
