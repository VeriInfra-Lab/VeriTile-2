# K-L.5 TileLang Example: Welford (`#232`)

**Status:** UNSIGNED (project-authored TileLang example; no GPU run; no exported TVM TIR).
**Claim class:** `proved on an abstract model` — verified against the bench-local AST-driven executor `execTileLangCta` / `runSchedule` (which serialises CTAs in `Nodup` list order) and `runLoopIters` (which executes both `T.Serial` and `T.Parallel` in index order).

## Scope and Deliverables

- `kernels.py`: Project-authored `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})`
  TileLang kernels for `welford_online` (explicitly exercising **loop-carried fragment buffers**
  `cnt_f`, `mean_f`, `m2_f` initialized via `T.clear` and threaded across `for i in T.Serial(N):`)
  and `welford_twopass` (`T.copy`, `T.fill(ones_f, 1)`, `T.reduce_sum`, `T.Parallel(N)`,
  `T.reduce_sum`), plus AST-driven negative controls `welford_online_sq_delta` (`delta * delta`
  instead of `delta * delta2`) and `welford_online_reset_in_loop` (`T.clear(m2_f)` inside
  `T.Serial(N)` destroying the loop-carried accumulator).
- `Kernels.lean`: Verbatim `tilelang { ... }` quotations, symbolic `Program.bind` theorems,
  `Program.accepted = true`, `fastMath = some false` (and `welfordOnlineFastMathKernel`
  with `TL_ENABLE_FAST_MATH: True`), `allocations`, `tileOps`, and `loops` (`.serial` vs
  `.parallel`).
- `Correct.lean`: AST-driven TileLang CTA executor (`execTileLangCta`, `runSchedule`)
  supporting `T.Serial` loop-carried fragment state and `T.Parallel` via `runLoopIters`,
  signed A5.2 `Ops.copyContract`, signed A5.5 `TileOpCall.run Ops.reduceLibrary` (`T.clear`,
  `T.fill`, `T.reduce_sum`), and A3.4-f `Expr.step`. Separately applies signed A5.7
  `Parallel.runAll_perm` (`welford_twopass_parallel_perm`) to the hand-written segment model
  `sqDevSeg` of the `T.Parallel(N)` loop body (not derived from the quotation and not linked
  to `runLoopIters`). Proves the Welford loop-invariant recurrence
  (`mean_k = (∑_{i < k} x_i) / k`, `m2_k = ∑_{i < k} (x_i - mean_k)^2`), per-CTA and arbitrary
  `Nodup` covering-schedule whole-grid correctness for both `welford_online` and `welford_twopass`
  with full global exterior frame preservation, cell-for-cell agreement across `Mean`, `M2`, and
  `Var` for every `RoundingModel R`, cross-frontend agreement with
  `bench/examples/Welford/RealCorrect.lean` at `M = 1` (address `0` per-program contract), and
  AST-driven negative controls (`sq_delta`, `reset_in_loop`, `fast_math`).
- `Check.lean`: Closed zero-binder public client (`0` `open private`, `0` `native_decide`,
  `0` `sorry`, all `#axiomsClean` and `#print_trust_assumptions: none`) with 2-row reversed-schedule
  `[1, 0]` exact rational readbacks (`[1, 3, 5, 7]` → `Mean = 4, M2 = 20, Var = 5`;
  `[2, 2, 6, 10]` → `Mean = 5, M2 = 44, Var = 11`), untouched exterior sentinels
  (`Mean[2] = 99`, `M2[2] = 88`, `Var[2] = 77`, `Other[0] = 42`), a reversed-order permutation
  witness on the hand-written `sqDevSeg` segment model, and concrete negative witnesses
  (`sq_delta` `M2 = 30`, `reset_in_loop` `M2 = 12`, `fast_math` rejected).
- `check_correspondence.py` and `test_welford.py`: Pure-Python AST correspondence check
  (`--self-test` with 7 mutation negative controls), Lean `--typed` round-trip and bound-structure
  check, and stdlib mathematical unit tests.

## Honest Boundaries

1. **Abstract executor & hand-written A5.7 segment model (`proved on an abstract model`):**
   Correctness is proved against the bench-local executor `execTileLangCta` / `runSchedule`
   (which serialises CTAs in `Nodup` list order) with `runLoopIters` executing both `T.Serial`
   and `T.Parallel` in index order. `welford_twopass_parallel_perm` applies signed A5.7
   `Parallel.runAll_perm` to the hand-written segment model `sqDevSeg` of the loop body rather
   than deriving the segment from the quoted `T.Parallel` AST or linking it to `runLoopIters`.
2. **Exact real arithmetic / `RoundingModel` only:** Proofs are over exact reals (`ℝ`) and
   `RoundingModel` (FP32 global/fragment storage, BF16 global `Mean`/`Var` output stores, FP32
   `M2` output store). No IEEE-754 rounding, catastrophic cancellation, or `FPEquiv` claim is
   made here (floating-point claims belong to `#1677`–`#1691`).
3. **Non-empty row precondition (`0 < N`):** Both `welford_online` and `welford_twopass` require
   `0 < N` so division by `cnt_f[0] = N` is finite and `T.reduce_sum` is non-empty.
4. **Relationship to `bench/examples/Welford/Welford.py` (`SELECTION.md` row 9):** The Triton
   counterpart writes scalar `Mean`/`Var` outputs at address `0` for a single program. Here,
   indexing `Mean[row]`, `M2[row]`, `Var[row]` recovers the exact address-`0` per-program contract
   at `M = 1` (proved in `welford_agrees_with_triton_spec`) while enabling race-free multi-CTA
   `Nodup` covering-schedule execution for `M > 1`.
5. **Loop-carried fragment state:** `welford_online` carries `cnt_f`, `mean_f`, and `m2_f`
   sequentially across `T.Serial(N)` iterations; no cross-thread parallelization of the serial
   Welford loop is claimed.
6. **Source provenance and runtime boundary:** All TileLang kernels in `kernels.py` are
   project-authored ("Written by us" per `bench/tilelang/examples/SELECTION.md`). No exported
   TVM TIR correspondence check and no GPU execution are performed.
