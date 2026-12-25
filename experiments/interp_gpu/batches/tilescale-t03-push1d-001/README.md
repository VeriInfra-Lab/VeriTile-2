# `tilescale-t03-push1d-001`

Refs `#2587` (K3, TileScale port of Tutorial 03: Intra-Node 1D Push AllGather).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T03/all_gather_push_1d.py`](../../../../bench/tilelang/tutorials/T03/all_gather_push_1d.py)
(`all_gather_push_1d_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no. Suggested `[gpu]` request `free_memory_per_gpu_gib`: `1` (16 MiB symmetric
allocator and kilobyte-scale tensors).

## Lean Evidence and Scope Disclosure

- **Port origin:** `bench/tilelang/tutorials/T03/all_gather_push_1d.py` is a project-authored
  TileScale port mirroring the repaired Triton-distributed tutorial
  (`03-inter-node-allgather-fixed.py`, intra-node K3 slice under E-TS1), not the original; the
  pinned TileScale tree (`71e71457`) has no such tutorial.
- **Lean theorems on `main`:** `k3_implementsAll_completes` and `k3_post` in
  [`bench/tilelang/tutorials/T03/K3Correct.lean`](../../../../bench/tilelang/tutorials/T03/K3Correct.lean).
- **Proved instance vs. GPU geometry:** the Lean proof covers a reduced instance
  (`WORLD_SIZE = 3`, `2` elements per rank). This batch runs a different geometry
  (`WORLD_SIZE = 2`, `64` or `512` elements per rank) and does **not** run the proved instance;
  it is runtime evidence for the source and the TileScale environment, not a GPU run of the proved
  instance.
- **Negative control scope:** `all_gather_push_1d/negative_flipped_payload` is an input-data
  change (`-x - 1` staged payload) on the unmodified kernel showing that the judge separates
  outputs. It is **not** a source mutant corresponding to the Lean negative theorems
  (`k3_neg_scope_gpu`, `k3_neg_volatile_wait`).

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `all_gather_push_1d/exact_64b` | `WORLD_SIZE=2, ELEMS_PER_RANK=64, SIGNAL_VALUE=11`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_1d/exact_512b` | `WORLD_SIZE=2, ELEMS_PER_RANK=512, SIGNAL_VALUE=23`, `int8 [-64, 64]` | Bit-identical `pass` (`5/5` repeats) |
| `all_gather_push_1d/xfe_t03_fixed_one_node` | `WORLD_SIZE=2, ELEMS_PER_RANK=32, SIGNAL_VALUE=10`, exact `tutorials-repaired-001` `t03/fixed/one_node/push_1d` input `x: int8[64]` (`seed=3010`) | Bit-identical `pass` (`5/5` repeats) and bit-identical cross-front-end match against `tutorials-repaired-001` `gathered` |
| `all_gather_push_1d/negative_flipped_payload` | Unmodified kernel on `exact_64b` with staged payload `(-x - 1)` | Deterministic `expected_mismatch` on `5/5` repeats (matches flipped reference, rejects flaky) |

## Cross-Front-End Comparison (Rule 10.6)

- Pass `--triton-bundle <tutorials-repaired-001-bundle>` to `judge.py` to compare
  `all_gather_push_1d/xfe_t03_fixed_one_node` (`symm_buf`, `int8[2, 32]`) bit-for-bit against
  Triton-distributed `tutorials-repaired-001` `t03/fixed/one_node/push_1d` (`gathered`, `int8[64]`)
  on both ranks.

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push1d-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t03-push1d-001/test_tilescale_t03_push1d_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t03-push1d-001/judge.py <bundle> --request-commit <40-hex>`
