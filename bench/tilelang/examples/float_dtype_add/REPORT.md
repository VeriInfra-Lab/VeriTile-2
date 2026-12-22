# TileLang Single-GPU Example: FloatDTypeAdd (`#2585`, Part A)

**Status:** UNSIGNED (project-authored TileLang counterpart to `bench/examples/FloatDTypeAdd/`; no GPU run or exported TVM TIR in this report).
**Claim class:** `proved on an abstract model` — verified directly against TileLang's AST-driven evaluator `Program.evalFloatThread` and arbitrary `Nodup` covering CTA schedules (`runSchedule`).

## Scope and Deliverables

- `kernels.py`: `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})` kernels `float_add`, `float_add_commuted` (staging the FP32 result through `out_fp32 = T.alloc_fragment([1], T.float32)` before the global FP32 store, mirroring Triton's explicit `output.to(tl.float32)`), plus negative control `float_sub`, and stdlib pure-Python references.
- `Kernels.lean`: Verbatim `tilelang { ... }` quotations, symbolic `Program.bind`, `accepted = true`, and `fastMath = some false` proofs.
- `Correct.lean`: Per-CTA and arbitrary `Nodup` covering-schedule whole-grid correctness proofs for `float_add` and `float_add_commuted`, global exterior frame preservation, and negative-control theorem `float_sub_disagrees_spec`.
- `Check.lean`: Closed zero-binder concrete witnesses (`N = 3`, reversed schedule `[2, 1, 0]`, outputs `[15, 4, 0]`, exterior sentinels `Out[3] = 99` and `Other[0] = 42`, and `float_sub` negative witness), audited with `#axiomsClean` and `#print_trust_assumptions`.
- `check_correspondence.py` and `test_kernels.py`: Source AST correspondence (`--self-test` with 4 mutation negative controls), Lean `--typed` round-trip check (verifying `out_fp32` fragment allocation), and stdlib unit tests.

## Honest Boundaries

1. Exact real arithmetic (`ℝ`) and abstract `RoundingModel` only; floating-point rounding/precision bounds are out of scope here.
2. No exported TVM TIR correspondence check and no GPU execution are performed in this report.
