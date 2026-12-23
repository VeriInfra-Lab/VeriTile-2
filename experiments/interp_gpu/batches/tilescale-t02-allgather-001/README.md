# `tilescale-t02-allgather-001`

Refs `#2587` (K2, TileScale port of Tutorial 02: Intra-Node AllGather).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T02/intra_node_allgather.py`](../../../../bench/tilelang/tutorials/T02/intra_node_allgather.py)
(`all_gather_2d_put_block_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no. Suggested `[gpu]` request `free_memory_per_gpu_gib`: `1` (16 MiB symmetric
allocator and kilobyte-scale tensors).

## Lean Evidence and Scope Disclosure

- **Port origin:** `bench/tilelang/tutorials/T02/intra_node_allgather.py` is a project-authored
  TileScale port mirroring the repaired Triton-distributed tutorial
  (`02-intra-node-allgather-fixed.py`), not the original; the pinned TileScale tree (`71e71457`)
  has no such tutorial.
- **Lean theorems on `main`:** `k2_implementsAll_completes` and `k2_post` in
  [`bench/tilelang/tutorials/T02/Correct.lean`](../../../../bench/tilelang/tutorials/T02/Correct.lean).
- **Proved instance vs. GPU geometry:** the Lean proof covers a reduced instance
  (`WORLD_SIZE = 3`, `M_PER_RANK = 1`, `N = 2`). This batch runs a different geometry
  (`WORLD_SIZE = 2`, `M_PER_RANK = 16`, `N = 64`) and does **not** run the proved instance; it is
  runtime evidence for the source and the TileScale environment, not a GPU run of the proved
  instance.
- **Negative control scope:** `intra_node_allgather/negative_zero_dispatch` is a launch-parameter
  change (`DISPATCH_BLOCK_NUM = 0`) on the unmodified kernel showing that the judge separates
  outputs. It is **not** a source mutant corresponding to the Lean negative theorems
  (`k2_neg_scope_gpu`, `k2_neg_volatile_wait`, `k2_neg_missing_peer`).

## Cross-Front-End Comparison (Rule 10.6)

- **Accepted reference-only scope (coordinator decision on `#2781`):** this batch judges offline
  against the port's pure-Python reference (`reference_allgather`) and does **not** compare
  against `dist-tutorials-001` (`tutorial02/fixed`, `#1862`). Reason: `dist-tutorials-001` runs
  `M = 512, N = 512` (`256 × 512` `fp16` per rank) with `int64` signals, whereas this TileScale
  batch runs `16 × 64` `fp16` per rank with `int32` signals.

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
