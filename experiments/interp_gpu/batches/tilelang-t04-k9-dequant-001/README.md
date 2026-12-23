# Tutorial 04 K9 (`_dequant_kernel`) TileLang Single-GPU Compare Batch (`tilelang-t04-k9-dequant-001`, Refs #2587)

This Protocol 1 `compare` batch runs the **project-authored** single-GPU TileLang port
([k9_dequant.py](../../../../bench/tilelang/tutorials/T04_local/k9_dequant.py))
mirroring K9 `_dequant_kernel` in the repaired Tutorial 04 source
([04-deepseek-infer-all2all-fixed.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py),
lines 379–412; textually identical to `04-deepseek-infer-all2all.py` lines 375–408, shifted by +4 lines).
There is no upstream TileLang counterpart at pinned `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.
No GPU request issue is opened here; no GPU result is attached.

- **Exclusive pair:** no (single-GPU local block-scaled dequantization, `gpus: 1`, `nodes: 1`, `sm: 90`, `env: tilelang`, `free_memory_per_gpu_gib: 1`).

## Scope (5 cases: 3 positive incl. Rule 10.6 `t04_fp8_matched` + 2 deterministic negative controls)

- `k9_dequant/dequant_kernel/normal` (`positive`, `M=16, N=256, NUM_GROUPS=2, FP8_GSIZE=128`, FP32 inputs -> BF16 output)
- `k9_dequant/dequant_kernel/multi_group` (`positive`, `M=8, N=512, NUM_GROUPS=4, FP8_GSIZE=128`, FP32 inputs -> BF16 output)
- `k9_dequant/dequant_kernel/t04_fp8_matched` (`positive`, **Rule 10.6 matched geometry**, `M=8, N=512, NUM_GROUPS=4, FP8_GSIZE=128`): reuses `t04-fp8-001` `t04_fp8/fixed/normal`'s exact `token_codes` input (`int8 [2, 8, 512]`, `seed=4801`, `low=1`, `high=15`, SHA-256 `01739a777b8fc342d3d0836eac3e7b3a1b866deaad44d94c387acb5556409fa9`), derives rank-0 unpacked FP8 values and exact `GROUP_SCALES = (0.125, 0.25, 0.5, 1.0)` matching `t04-fp8-001/harness.py::build_exact_fp8_tokens`, and is judged bit-for-bit (`0 ULP`) against both Torch and `t04-fp8-001/judge.py`'s offline exact FP8 model
- `k9_dequant/dequant_neg_wrong_group/normal` (`negative`, `M=16, N=256, NUM_GROUPS=2, FP8_GSIZE=128`, reads `Scales[m, 0]` for all columns, verified offline to disagree on group 1 and match `negative_expected_tensors`)
- `k9_dequant/dequant_neg_no_scale/normal` (`negative`, `M=16, N=256, NUM_GROUPS=2, FP8_GSIZE=128`, drops `* scale`, verified offline to disagree and match `negative_expected_tensors`)

## Deviations from Tutorial 04

- **Tail columns when `N % FP8_GSIZE != 0`:** This port matches Tutorial 04 **only when
  `FP8_GSIZE | N` (`N % FP8_GSIZE == 0`, `NUM_GROUPS == N // FP8_GSIZE`)**. When
  `N % FP8_GSIZE != 0`, Tutorial 04 computes `NUM_GROUPS = N // FP8_GSIZE` (floor) and masks
  partial tail-group scales to `0` (`val * 0`), whereas this port indexes `Scales[m, n // FP8_GSIZE]`
  directly. Both Lean correctness theorems (`k9_dequant_cta`, `k9_dequant_grid`) explicitly
  restrict to `numGroups * fp8Gsize = n` (hence `N % FP8_GSIZE = 0`).
- **Tile / unroll / mask / parameter structure:** Tutorial 04's `BM = 16` row tile,
  `UNROLL_FACTOR = 4` `tl.static_range` loop, reshapes, and row mask `off_m < m` are replaced by
  one single-thread CTA per `(m, n)` element on an exact `(M, N)` grid, and `NUM_GROUPS` is passed
  as a free kernel parameter rather than computed as `N // FP8_GSIZE`.
- **FP8 / exact-real boundary:** Because FP8 (`float8_e4m3fn`) is outside the six admitted
  TileLang DSL tensor dtypes and `scripts/interp/gen_inputs.py`, `input` carries pre-unpacked FP32
  values (`group.to(tl.float32)`) and `out` is BF16 (`T.bfloat16`, matching
  `04-deepseek-infer-all2all-fixed.py:405`). Exact reals (`ℝ`) only in Lean; no IEEE-754/BF16
  rounding claim or FP8 bit-decoding claim is made here.

## Lean Theorems, Proved Geometry vs GPU Test Geometry

- **Quotations & acceptance:** [Kernels.lean](../../../../bench/tilelang/tutorials/T04_local/Kernels.lean) (`k9DequantKernel`, `k9DequantNegWrongGroupKernel`, `k9DequantNegNoScaleKernel`), checked against `k9_dequant.py` by [check_correspondence.py](../../../../bench/tilelang/tutorials/T04_local/check_correspondence.py).
- **Correctness theorems:** [Correct.lean](../../../../bench/tilelang/tutorials/T04_local/Correct.lean):
  - `k9_dequant_cta` and `k9_dequant_grid`: proved for all `m <= 2^31`, `n < 2^31`, `0 < fp8Gsize < 2^31`, `numGroups` with `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`), arbitrary `inp : Fin m -> Fin n -> R`, `scales : Fin m -> Fin numGroups -> R`, any `RoundingModel R`, and every `Nodup` covering 2-D CTA schedule via `Program.evalFloatThread R` (exact reals with abstract store rounding; no floating-point rounding bound claim).
  - Negative controls: `k9_dequant_neg_wrong_group_disagrees` (always reads `Scales[m, 0]`) and `k9_dequant_neg_no_scale_disagrees` (drops `* scale`).
- **Concrete zero-binder witnesses:** [Check.lean](../../../../bench/tilelang/tutorials/T04_local/Check.lean) (`witness_k9_dequant_reversed`, `witness_k9_neg_wrong_group`, `witness_k9_neg_no_scale`: `M=2, N=4, FP8_GSIZE=2, NUM_GROUPS=2`, `Out = [[1, -2, 18, 24], [2, 10, -0.5, 1]]`, exterior sentinels untouched).
- **GPU test geometry:** `M=16, N=256, FP8_GSIZE=128, NUM_GROUPS=2` (`normal`) and `M=8, N=512, FP8_GSIZE=128, NUM_GROUPS=4` (`multi_group` and `t04_fp8_matched`), all satisfying `NUM_GROUPS * FP8_GSIZE = N`.
- **Reference note:** `runner.py::reference` is a PyTorch re-implementation of `k9DequantSpec` (not mechanically extracted from Lean). Committed CPU unit tests in [test_tilelang_t04_k9_dequant.py](test_tilelang_t04_k9_dequant.py) check the reference, `t04_fp8_matched` (byte-identical to `t04-fp8-001/judge.py`'s exact offline model), and negative controls numerically against `Check.lean`.

## Model Boundaries and Harness Notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- Output sentinel is `0x7fcd` (Protocol 1 default `bf16` sentinel).

## Reproduction and Offline Judging

```sh
B=experiments/interp_gpu/batches/tilelang-t04-k9-dequant-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After the GPU bundle returns on `gpu-results`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$COMMIT" --format markdown
```
