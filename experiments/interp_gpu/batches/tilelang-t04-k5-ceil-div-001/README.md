# Tutorial 04 K5 (`ceil_div`) TileLang Single-GPU Compare Batch (`tilelang-t04-k5-ceil-div-001`, Refs #2587)

This Protocol 1 `compare` batch runs the **project-authored** single-GPU TileLang port
([k5_ceil_div.py](../../../../bench/tilelang/tutorials/T04_local/k5_ceil_div.py))
mirroring K5 `ceil_div(a, b) = (a + b - 1) // b` in Tutorial 04
([04-deepseek-infer-all2all.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py), lines 78–79).
There is no upstream TileLang counterpart at pinned `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.
No GPU request issue is opened here; no GPU result is attached.

- **Exclusive pair:** no (single-GPU local helper, `gpus: 1`, `nodes: 1`, `sm: 90`, `env: tilelang`, `free_memory_per_gpu_gib: 1`).

## Scope (3 cases: 2 positive + 1 deterministic negative control)

- `k5_ceil_div/ceil_div_kernel/normal` (`positive`, `N=256`, `int32`, `a ∈ [0, 200]`, `b ∈ [1, 16]`)
- `k5_ceil_div/ceil_div_kernel/boundary` (`positive`, `N=100`, `int32`, `a ∈ [0, 512]`, `b ∈ [1, 16]`)
- `k5_ceil_div/ceil_div_neg_off_by_one/normal` (`negative`, `N=256`, `int32`, drops `- 1` to compute `(a + b) // b`, verified offline to disagree on every lane where `b ∣ a` and match `negative_expected_tensors`)

## Lean Theorems, Proved Geometry vs GPU Test Geometry

- **Quotations & acceptance:** [Kernels.lean](../../../../bench/tilelang/tutorials/T04_local/Kernels.lean) (`k5CeilDivKernel`, `k5CeilDivNegOffByOneKernel`), checked against `k5_ceil_div.py` by [check_correspondence.py](../../../../bench/tilelang/tutorials/T04_local/check_correspondence.py).
- **Correctness theorems:** [Correct.lean](../../../../bench/tilelang/tutorials/T04_local/Correct.lean):
  - `k5_ceil_div_cta` and `k5_ceil_div_grid`: proved for all `n ≤ 2^31`, arbitrary `as bs : Fin n → Nat` with `0 < bs i` and `as i + bs i < 2^31`, and every `Nodup` covering CTA schedule via `Program.evalExprThread` (exact signed int32; no floating-point claim).
  - `k5_ceil_div_neg_off_by_one_disagrees`: proves `ceil_div_neg_off_by_one` disagrees with `k5CeilDivSpec` whenever `b ∣ a`.
- **Concrete zero-binder witnesses:** [Check.lean](../../../../bench/tilelang/tutorials/T04_local/Check.lean) (`witness_k5_ceil_div_reversed`, `witness_k5_ceil_div_neg_off_by_one`: `N = 4`, `A = [0, 7, 8, 9]`, `B = [4, 4, 4, 4]`, `Out = [0, 2, 2, 3]`, negative lane 2 writes `3 ≠ 2`).
- **GPU test geometry:** `N = 256` (`normal`, `a ∈ [0, 200]`, `b ∈ [1, 16]`) and `N = 100` (`boundary`, `a ∈ [0, 512]`, `b ∈ [1, 16]`), both inside the proved `a + b < 2^31` envelope.
- **Reference note:** `runner.py::reference` is a PyTorch re-implementation of `k5CeilDivSpec` (not mechanically extracted from Lean). Committed CPU unit tests in [test_tilelang_t04_k5_ceil_div.py](test_tilelang_t04_k5_ceil_div.py) check the reference and negative control numerically against `Check.lean` and verify offline that the negative control disagrees on the generated `batch.json` inputs.

## Model Boundaries and Harness Notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- Output sentinel is `0x80000000` (Protocol 1 default `int32` sentinel).

## Reproduction and Offline Judging

```sh
B=experiments/interp_gpu/batches/tilelang-t04-k5-ceil-div-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After the GPU bundle returns on `gpu-results`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$COMMIT" --format markdown
```
