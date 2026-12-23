# `tilescale-t04-all2all-001`

Refs `#2587` (K6, TileScale port of Tutorial 04: DeepSeek-Style Low-Latency All-to-All).

## Scope

Protocol-1 distributed GPU batch for the project-authored TileScale source
[`bench/tilelang/tutorials/T04/deepseek_infer_all2all.py`](../../../../bench/tilelang/tutorials/T04/deepseek_infer_all2all.py)
(`all_to_all_kernel`), targeting one H800 NVLink pair (`sm_90`, `gpus: 2`,
`nodes: 1`, `env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`launcher: tilescale`, `repeats: 5` fresh launches per test, `assumptions: ["A8"]`).
Exclusive pair: no.

Each test runs the full Dispatch (`MODE=0, CALL_COUNT=2`) -> host unpack -> zero `symm_send_buf` ->
Combine (`MODE=1, CALL_COUNT=3`) round-trip and exports `dispatched`, `dispatched_count`,
`combined`, `signals`, and `topology`.

## Tests and Pre-Run Predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `deepseek_infer_all2all/exact_asym` | `WORLD_SIZE=2, HIDDEN=64, MAX_M=8, NUM_TOT_EXPERTS=4, ACT_POS=0`, splits `[[1, 2, 0, 1], [2, 0, 1, 1]]`, `int8` -> `bf16` | Bit-identical `pass` (`0 ULP`, `5/5` repeats) |
| `deepseek_infer_all2all/normal_bank1` | `WORLD_SIZE=2, HIDDEN=64, MAX_M=8, NUM_TOT_EXPERTS=4, ACT_POS=1`, splits `[[1, 0, 2, 1], [1, 2, 1, 0]]`, normal `bf16` | Bit-identical `pass` (`0 ULP`, `5/5` repeats) |
| `deepseek_infer_all2all/negative_wrong_splits` | Unmodified Dispatch + Combine run with permuted splits `[[1, 0, 2, 1], [1, 2, 1, 0]]` against `exact_asym` reference | Deterministic `expected_mismatch` on `5/5` repeats (matches permuted-splits reference, rejects flaky) |

## Verification Commands

- Regenerate / validate request: `python3 -B experiments/interp_gpu/batches/tilescale-t04-all2all-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest experiments/interp_gpu/batches/tilescale-t04-all2all-001/test_tilescale_t04_all2all_001.py`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t04-all2all-001/judge.py <bundle> --request-commit <40-hex>`
