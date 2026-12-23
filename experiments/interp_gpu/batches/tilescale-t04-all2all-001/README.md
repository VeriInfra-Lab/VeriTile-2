# `tilescale-t04-all2all-001`

Refs `#2587` (K6, TileScale port of Tutorial 04: DeepSeek-Style Low-Latency All-to-All).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T04/deepseek_infer_all2all.py`](../../../../bench/tilelang/tutorials/T04/deepseek_infer_all2all.py)
(`all_to_all_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no. Suggested `[gpu]` request `free_memory_per_gpu_gib`: `1` (16 MiB symmetric
allocator and kilobyte-scale tensors).

## Lean Evidence and Scope Disclosure

- **Port origin:** `bench/tilelang/tutorials/T04/deepseek_infer_all2all.py` is a project-authored
  TileScale port mirroring the repaired Triton-distributed tutorial
  (`04-deepseek-infer-all2all-fixed.py`), not the original; the pinned TileScale tree (`71e71457`)
  has no such tutorial.
- **Lean theorems on `main`:** `k6_roundTrip_correct`, `k6_dispatch_implementsAll_completes`,
  and `k6_combine_implementsAll_completes` in
  [`bench/tilelang/tutorials/T04/Correct.lean`](../../../../bench/tilelang/tutorials/T04/Correct.lean).
- **Proved instance vs. GPU geometry:** the Lean proof covers a reduced instance (`HIDDEN = 2`,
  `MAX_M = 2`, `2` experts, one fixed `1/1/2/0` routing). This batch runs a larger geometry
  (`HIDDEN = 64`, `MAX_M = 8`, `4` experts, two other split tables) and does **not** run the
  proved instance; it is runtime evidence for the source and the TileScale environment, not a GPU
  run of the proved instance.
- **Negative control scope:** `deepseek_infer_all2all/negative_wrong_splits` is a launch-input
  change (permuted splits table `[[1, 0, 2, 1], [1, 2, 1, 0]]`) on the unmodified kernel showing
  that the judge separates outputs. It is **not** a source mutant corresponding to the Lean
  negative theorems (`k6_neg_scope_gpu`, `k6_neg_volatile_wait`).

Each test runs the full Dispatch (`MODE=0, CALL_COUNT=2`) -> host unpack -> zero `symm_send_buf` ->
Combine (`MODE=1, CALL_COUNT=3`) round-trip and exports `dispatched`, `dispatched_count`,
`combined`, `signals`, and `topology`.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `deepseek_infer_all2all/exact_asym` | `WORLD_SIZE=2, HIDDEN=64, MAX_M=8, NUM_TOT_EXPERTS=4, ACT_POS=0`, splits `[[1, 2, 0, 1], [2, 0, 1, 1]]`, `int8` -> `bf16` | Bit-identical `pass` (`0 ULP`, `5/5` repeats) |
| `deepseek_infer_all2all/normal_bank1` | `WORLD_SIZE=2, HIDDEN=64, MAX_M=8, NUM_TOT_EXPERTS=4, ACT_POS=1`, splits `[[1, 0, 2, 1], [1, 2, 1, 0]]`, normal `bf16` | Bit-identical `pass` (`0 ULP`, `5/5` repeats) |
| `deepseek_infer_all2all/xfe_t04_fixed_normal` | `WORLD_SIZE=2, HIDDEN=128, MAX_M=16, NUM_TOT_EXPERTS=8, M=8, topk=2, ACT_POS=0`, exact `tutorials-repaired-001` `t04/fixed/normal` inputs (`tokens: bf16[2,8,128]` `seed=4110`, `exp_indices: int32[2,8,2]` `seed=4120`) | Bit-identical `pass` (`0 ULP`, `5/5` repeats) and bit-identical cross-front-end match against `tutorials-repaired-001` `dispatch_splits`, `dispatch_buf`, and `combined` |
| `deepseek_infer_all2all/negative_wrong_splits` | Unmodified Dispatch + Combine run with permuted splits `[[1, 0, 2, 1], [1, 2, 1, 0]]` against `exact_asym` reference | Deterministic `expected_mismatch` on `5/5` repeats (matches permuted-splits reference, rejects flaky) |

## Cross-Front-End Comparison (Rule 10.6)

- Pass `--triton-bundle <tutorials-repaired-001-bundle>` to `judge.py` to compare
  `deepseek_infer_all2all/xfe_t04_fixed_normal` (`dispatch_splits`, `dispatch_buf`, `combined`)
  bit-for-bit against Triton-distributed `tutorials-repaired-001` `t04/fixed/normal` on both ranks.

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t04-all2all-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t04-all2all-001/test_tilescale_t04_all2all_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t04-all2all-001/judge.py <bundle> --request-commit <40-hex>`
