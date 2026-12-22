# TileLang Single-GPU Example: AdamUpdateGridLaunch (`#2585`, Part A)

**Status:** UNSIGNED (project-authored TileLang counterpart to `bench/examples/AdamUpdateGridLaunch/`; no GPU run or exported TVM TIR in this report).
**Claim class:** `proved on an abstract model` — verified directly against TileLang's AST-driven evaluator `Program.evalFloatThread` and arbitrary `Nodup` covering CTA schedules (`runSchedule`).

## Scope and Deliverables

- `kernels.py`: `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})` kernels `adam_update` and `adam_update_commuted` (implementing the Lion parameter and momentum updates with decoupled weight decay on active lanes `i < N` and preserving inactive tail lanes `N <= i < M` in `P`, `ExpAvg`, and returned mirror `POut`), plus negative controls `adam_update_wrong_sign` and `adam_update_unmasked`, and stdlib pure-Python references.
- `Kernels.lean`: Verbatim `tilelang { ... }` quotations, symbolic `Program.bind`, `accepted = true`, and `fastMath = some false` proofs.
- `Correct.lean`: Per-CTA and arbitrary `Nodup` covering-schedule whole-grid proofs against `TiledOptimizer.lionParam` and `TiledOptimizer.lionMomentum`, tail preservation, full exterior frame preservation, and negative-control theorems (`adam_update_wrong_sign_disagrees_spec`, `adam_update_unmasked_corrupts_tail`).
- `Check.lean`: Closed zero-binder concrete witnesses (`M = 4`, `N = 3`, reversed schedule `[3, 2, 1, 0]`, exercising all three Lion sign branches `update > 0`, `update < 0`, `update = 0`, preserved tail `P[3] = 99`, `ExpAvg[3] = -55`, exterior sentinels `P[4] = 77`, `Other[0] = 42`, and both negative controls), audited with `#axiomsClean` and `#print_trust_assumptions`.
- `check_correspondence.py` and `test_kernels.py`: Source AST correspondence (`--self-test` with 5 mutation negative controls), Lean `--typed` round-trip check, and stdlib unit tests.

## Honest Boundaries

1. Exact real arithmetic (`ℝ`) and abstract `RoundingModel` only; floating-point rounding/precision bounds and GPU execution are out of scope here.
2. Hyperparameters `[lr, wd, beta1, beta2]` are passed via `Params : T.Tensor([4], T.float32)`. Tail lanes `N <= i < M` use short-circuiting `T.if_then_else(i < N, ...)` guards (requiring readable `.fp32` initial tail cells in `P` and `ExpAvg`, matching the tail-handling contract documented in `FlatVectorAdd`).
3. No exported TVM TIR correspondence check is performed.
