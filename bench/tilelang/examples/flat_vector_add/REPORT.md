# TileLang Single-GPU Example: FlatVectorAdd (`#2585`, Part A)

**Status:** UNSIGNED (project-authored TileLang counterpart to `bench/examples/FlatVectorAdd/`; no GPU run or exported TVM TIR in this report).
**Claim class:** `proved on an abstract model` — verified directly against TileLang's AST-driven evaluator `Program.evalFloatThread` and arbitrary `Nodup` covering CTA schedules (`runSchedule`).

## Tail-Handling Contract Difference vs Triton

- **Triton (`bench/examples/FlatVectorAdd/FlatVectorAdd.py`):**
  `tl.load(xReg + offsets, mask=mask)` and `tl.load(yReg + offsets, mask=mask)` perform hardware-masked vector loads across all `blockSize` lanes, producing undefined/masked values on inactive tail lanes `i >= nElements`. `tl.store(outReg + offsets, output, mask=mask)` skips the store entirely on inactive tail lanes, leaving `out[i]` neither read nor written (with no requirement on the initial cell tag of inactive tail lanes).
- **TileLang (`bench/tilelang/examples/flat_vector_add/kernels.py`):**
  The admitted scalar/expression DSL has no hardware-masked vector load/store primitive; instead, tail lanes `N <= i < M` are handled by explicit short-circuiting `T.if_then_else(i < N, ...)` guards:
  1. `x = T.if_then_else(i < N, X[i], 0.0)` and `y = T.if_then_else(i < N, Y[i], 0.0)` avoid indexing `X[i]` or `Y[i]` when `i >= N`, returning the defined fallback `0.0` rather than Triton's undefined masked-load value.
  2. `Out[i] = T.if_then_else(i < N, x + y, Out[i])` preserves inactive tail lanes `N <= i < M` by reading back and rewriting `Out[i]` through `Expr.storeCell R (.global 0) .fp32 .fp32`. Consequently, TileLang requires inactive tail lanes `Out[N..M-1]` to hold readable `.fp32` cells in the initial state (and passes them through `storeCell` under a non-trivial `RoundingModel R`), whereas Triton skips them completely.
  3. Under exact real arithmetic (`RoundingModel.triv`), whenever initial tail cells `Out[N..M-1]` hold `.real` / `.fp32` values (`htail`), both frontends produce cell-for-cell identical final memories on active lanes `i < N`, inactive tail lanes `N <= i < M`, and all exterior addresses (`bench/equiv/examples/List71Pointwise.lean`).

## Scope and Deliverables

- `kernels.py`: `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})` kernels `flat_vector_add`, `flat_vector_add_commuted`, plus negative controls `flat_vector_add_unmasked` and `flat_vector_sub`, and stdlib pure-Python references.
- `Kernels.lean`: Verbatim `tilelang { ... }` quotations, symbolic `Program.bind`, `accepted = true`, and `fastMath = some false` proofs.
- `Correct.lean`: Per-CTA and arbitrary `Nodup` covering-schedule whole-grid proofs for `flat_vector_add` and `flat_vector_add_commuted`, exterior frame preservation, and negative-control theorems (`flat_vector_add_unmasked_corrupts_tail`, `flat_vector_sub_disagrees_spec`).
- `Check.lean`: Closed zero-binder concrete witnesses (`M = 4`, `N = 3`, reversed schedule `[3, 2, 1, 0]`, active outputs `[15, 4, 0]`, preserved tail `Out[3] = 99`, exterior sentinels `Out[4] = 77` and `Other[0] = 42`, and both negative controls), audited with `#axiomsClean` and `#print_trust_assumptions`.
- `check_correspondence.py` and `test_kernels.py`: Source AST correspondence (`--self-test` with 5 mutation negative controls), Lean `--typed` round-trip check, and stdlib unit tests.

## Honest Boundaries

1. Exact real arithmetic (`ℝ`) and abstract `RoundingModel` only; no IEEE-754 rounding bound or GPU execution claim is made here.
2. No exported TVM TIR correspondence check is performed; `--typed` checks typed Lean-to-Python AST round-trip and bound signature/allocation/tileOp structure.
