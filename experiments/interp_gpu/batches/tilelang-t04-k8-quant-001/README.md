# Tutorial 04 K8 (`_quant_kernel`) TileLang Single-GPU Compare Batch (`tilelang-t04-k8-quant-001`, Refs #2587)

This Protocol 1 `compare` batch runs the **project-authored** single-GPU TileLang port
([k8_quant.py](../../../../bench/tilelang/tutorials/T04_local/k8_quant.py))
mirroring the repaired K8 `_quant_kernel` in Tutorial 04
([04-deepseek-infer-all2all-fixed.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py),
lines 339–376, which adds the missing `off_m[:, None] < m` row bound to `scale_mask`
relative to `04-deepseek-infer-all2all.py` lines 336–372).
There is no upstream TileLang counterpart at pinned
`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.
No GPU request issue is opened here; no GPU result is attached.

- **Exclusive pair:** no (single-GPU local block-scaled quantization, `gpus: 1`, `nodes: 1`, `sm: 90`, `env: tilelang`, `free_memory_per_gpu_gib: 1`).

## Held Invariants

1. **Pinned source integrity:** [runner.py](runner.py) and [judge.py](judge.py) verify the exact SHA-256 of [k8_quant.py](../../../../bench/tilelang/tutorials/T04_local/k8_quant.py) (`27ac6b3c1f364f53c15b906c7eb4f95a9eda2b527b725f9d0f1f7ff1494f8f34`) before loading or judging.
2. **No shipped inputs:** Every input tensor is generated deterministically from `gen` by `scripts/interp/gen_inputs.py` and verified by SHA-256 on both GPU and development sides.
3. **Fast math disabled:** Every kernel carries `TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options` and enforced against `meta.json` by `judge.py`.
4. **Zero sentinel residue and guard-row frame check:** Active output cells (`out` and `out_scale[:M, :]`) start at Protocol 1 `fp32` sentinel `0x7fc0dead` and must contain zero sentinel residue after launch; on padded-grid cases (`SCALE_ROWS > M`), trailing guard rows `out_scale[M:SCALE_ROWS, :]` are pre-seeded with `999.0` (`0x4479c000`) and checked bit-for-bit.
5. **Independent dev-side judging and DL-03 platform verification:** `judge.py` enforces `require_platform` (`gpurun check-platform`) and H800 `sm_90` / `tilelang` environment checks before inspecting results, and recomputes the positive and negative-control FP32 references on the development side from regenerated `gen` inputs rather than relying solely on the GPU-side Torch reference.
6. **Nonzero group absmax on all test inputs:** Every 128-element group in all 5 cases has strictly positive `absmax` (`>= 2.125` on normal/boundary inputs and `>= 56.0` on `t04_fp8_matched`), avoiding the unmodeled hardware `0 / 0` NaN corner.
7. **Positive-case pass rules (per case and per output):**
   - `k8_quant/quant_kernel/normal` (`out`, `out_scale`) and `k8_quant/quant_kernel/oob_grid_m` (`out`, `out_scale`): `judge.py` accepts `match_within_tolerance` under the Protocol 1 default float gate in `scripts/interp/compare.py` (`|gpu - ref| <= 1e-2 + 1e-2 * |ref|`), checked against both Torch and the dev-side recomputation (in addition, `oob_grid_m` requires bit-for-bit equality against canary `999.0` on guard rows `out_scale[M:SCALE_ROWS, :]`). These two cases do **not** pin the quantization constant (`1/448`), since a `1/447` mutant passes them (`max_rel = 0.0022`).
   - `k8_quant/quant_kernel/t04_fp8_matched` (`out`, `out_scale`): judged bit-for-bit (`0 ULP` / `bit_identical`) against the `t04-fp8-001` exact offline model (in addition to Torch and the dev-side recomputation); this is the case that pins the quantization constant (`1/448`).

## Scope (5 cases: 3 positive incl. OOB guard & Rule 10.6 `t04_fp8_matched` + 2 deterministic negative controls)

- `k8_quant/quant_kernel/normal` (`positive`, `M=16, N=256, NUM_GROUPS=2, FP8_GSIZE=128, GRID_M=16, SCALE_ROWS=16`, BF16 input -> FP32 `out` & `out_scale`)
- `k8_quant/quant_kernel/oob_grid_m` (`positive`, `M=10, N=256, NUM_GROUPS=2, FP8_GSIZE=128, GRID_M=16, SCALE_ROWS=16`, pre-seeded canary `999.0` / `0x4479c000` in `out_scale[10:16, :]`; verifies `if row < M:` preserves all 12 guard cells bit-for-bit, matching `k8_quant_cta_oob_row_preserves_global`)
- `k8_quant/quant_kernel/t04_fp8_matched` (`positive`, **Rule 10.6 matched geometry**, `M=8, N=512, NUM_GROUPS=4, FP8_GSIZE=128, GRID_M=8, SCALE_ROWS=8`): reuses `t04-fp8-001` `t04_fp8/fixed/normal`'s exact `token_codes` input (`int8 [2, 8, 512]`, `seed=4801`, `low=1`, `high=15`, SHA-256 `01739a777b8fc342d3d0836eac3e7b3a1b866deaad44d94c387acb5556409fa9`), builds rank-0 exact BF16 tokens matching `t04-fp8-001/harness.py::build_exact_fp8_tokens`, and judges BOTH `out` (exact pre-FP8 integer values `±448.0`, `±1..±15`) and `out_scale` (exact `GROUP_SCALES = (0.125, 0.25, 0.5, 1.0)`) bit-for-bit (`0 ULP`) against `t04-fp8-001/judge.py`'s exact offline model (and as the exact dual of `tilelang-t04-k9-dequant-001` `t04_fp8_matched`)
- `k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m` (`negative`, `M=10, N=256, NUM_GROUPS=2, FP8_GSIZE=128, GRID_M=16, SCALE_ROWS=16`, drops `if row < M:` around `OutScale[row, g] = scale`; leaves `out` matching positive while deterministically overwriting all 12 guard cells `out_scale[10:16, :]` from `999.0` to `0.0`, matching `k8_quant_neg_drop_scale_row_guard_clobbers_guard`)
- `k8_quant/quant_neg_no_fp8_max_inv/normal` (`negative`, `M=16, N=256, NUM_GROUPS=2, FP8_GSIZE=128, GRID_M=16, SCALE_ROWS=16`, drops `* (1.0 / 448.0)`; deterministically disagrees on both `out_scale` (448x larger) and `out` (448x smaller) and matches `negative_expected_tensors`)

## Deviations from Tutorial 04

- **Divisibility / tail columns (`N % FP8_GSIZE != 0`):** This port matches Tutorial 04 **only
  when `FP8_GSIZE | N` (`N % FP8_GSIZE == 0`, `NUM_GROUPS == N // FP8_GSIZE`)**. When
  `N % FP8_GSIZE != 0`, Tutorial 04 sets `NUM_GROUPS = N // FP8_GSIZE` (floor) and masks partial
  tail columns. The Lean theorems (`k8_quant_cta`, `k8_quant_grid`) explicitly restrict to
  `0 < fp8Gsize` and `numGroups * fp8Gsize = n`.
- **Grid / tile / parameter structure:** Tutorial 04's `BM = 16` row tile, `UNROLL_FACTOR = 4`
  `tl.static_range` loop, and reshapes are replaced by one CTA per `(row, g)` group on a
  `(GRID_M, NUM_GROUPS)` grid (`threads=128`, `M <= GRID_M`, `M <= SCALE_ROWS`), with
  `NUM_GROUPS`, `GRID_M`, and `SCALE_ROWS` passed as explicit kernel parameters.
- **FP8 / exact-real boundary:** Because FP8 (`float8_e4m3fn`) is outside the six admitted
  TileLang DSL tensor dtypes and `scripts/interp/gen_inputs.py`, `Input` is BF16 (`T.bfloat16`),
  `OutScale` is FP32 (`[SCALE_ROWS, NUM_GROUPS]`), and `Out` carries pre-FP8-cast FP32 values
  (`group.to(tl.float32) / scale`, matching the dual of `k9_dequant.py`). Exact reals (`ℝ`) with
  abstract cast/store rounding (`RoundingModel`) only in Lean; no claim is made about
  IEEE-754/BF16/FP8 E4M3 rounding, clamping, subnormals, or all-zero group `0 / 0` NaN behavior
  (in Lean's exact reals `0 / 0 = 0`, whereas hardware produces NaN).

## Lean Theorems, Proved Geometry vs GPU Test Geometry

- **Quotations & acceptance:** [Kernels.lean](../../../../bench/tilelang/tutorials/T04_local/Kernels.lean) (`k8QuantKernel`, `k8QuantNegDropScaleRowGuardKernel`, `k8QuantNegNoFp8MaxInvKernel`), checked against `k8_quant.py` by [check_correspondence.py](../../../../bench/tilelang/tutorials/T04_local/check_correspondence.py).
- **Correctness theorems:** [Correct.lean](../../../../bench/tilelang/tutorials/T04_local/Correct.lean):
  - `k8_quant_cta`, `k8_quant_cta_oob_row_preserves_global`, `k8_quant_grid`, and `k8_quant_grid_triv`: proved for all `m <= gridM`, `m <= scaleRows`, `m < 2^31`, `n < 2^31`, `0 < fp8Gsize < 2^31`, `0 < gridM <= 2^31`, `0 < numGroups <= 2^31` with `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`), arbitrary `inp : Fin m -> Fin n -> R`, any `RoundingModel R`, and every `Nodup` covering 2-D CTA schedule via `Program.execCta` using signed A5.2 `T.copy` and signed A5.5 `T.clear` / `T.reduce_absmax`.
  - Negative controls: `k8_quant_neg_drop_scale_row_guard_oob_fails` (fails out-of-bounds when `scaleRows = m`), `k8_quant_neg_drop_scale_row_guard_clobbers_guard` (overwrites guard sentinel `OutScale[row, g]` to `0` when `m <= row < gridM <= scaleRows`), and `k8_quant_neg_no_fp8_max_inv_disagrees` (omitting `* (1 / 448)` disagrees on both `OutScale` and `Out`).
- **Concrete zero-binder witnesses:** [Check.lean](../../../../bench/tilelang/tutorials/T04_local/Check.lean) (`witness_k8_quant_reversed`, `witness_k8_neg_drop_scale_row_guard_oob`, `witness_k8_neg_drop_scale_row_guard_clobber`, `witness_k8_neg_no_fp8_max_inv`: `M=2, N=4, FP8_GSIZE=2, NUM_GROUPS=2, GRID_M=3, SCALE_ROWS=3`, `OutScale = [[1, 1/2], [1, 2]]`, `Out = [[224, -448, 224, 448], [-448, 0, 112, -448]]`, guard sentinels `OutScale[4] = 77`, `OutScale[5] = 88`, `Out[8] = 99`, `Other[0] = 42` preserved).
- **GPU test geometry:** `M=16, N=256, FP8_GSIZE=128, NUM_GROUPS=2, GRID_M=16, SCALE_ROWS=16` (`normal` and `quant_neg_no_fp8_max_inv`), `M=10, N=256, FP8_GSIZE=128, NUM_GROUPS=2, GRID_M=16, SCALE_ROWS=16` (`oob_grid_m` and `quant_neg_drop_scale_row_guard`), and `M=8, N=512, FP8_GSIZE=128, NUM_GROUPS=4, GRID_M=8, SCALE_ROWS=8` (`t04_fp8_matched`), all satisfying `NUM_GROUPS * FP8_GSIZE = N`, `M <= GRID_M`, and `M <= SCALE_ROWS`.
- **Reference note:** `runner.py::reference` is a PyTorch re-implementation of `k8QuantScaleSpec` / `k8QuantOutSpec` (not mechanically extracted from Lean), and `runner.py::positive_expected_tensors` recomputes the FP32 reference independently on the development host. Committed CPU unit tests in [test_tilelang_t04_k8_quant.py](test_tilelang_t04_k8_quant.py) check the reference, `t04_fp8_matched` (bit-identical to `t04-fp8-001/judge.py`'s exact offline model), guard canary preservation/clobber, and negative controls numerically against `Check.lean`.

## Model Boundaries and Harness Notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- Output sentinel is `0x7fc0dead` (Protocol 1 default `fp32` sentinel) on both `out` and `out_scale`.

## Reproduction and Offline Judging

```sh
B=experiments/interp_gpu/batches/tilelang-t04-k8-quant-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After the GPU bundle returns on `gpu-results`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$COMMIT" --format markdown
```
