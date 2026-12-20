# K-L.7 Cross-Frontend Equivalence Report (`#234`): K-L.5 Pairs (`StableLogSumExp` & `Welford`)

**Status:** UNSIGNED (benchmark-layer cross-frontend equivalence; frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` used read-only).
**Claim class:** `proved on an abstract model` — verified at exact real arithmetic (`RoundingModel.triv`) against the bench-local direct AST-driven TileLang executors `LogSumExp.execTileLangCta` (`execTileLangStmt`, `execParallelLoop`) and `Welford.execTileLangCta` (`execTileLangStmts`, `runLoopIters`), and the dtype-erased Triton `tritonFrontend` / `tritonProjection` (`ComputeKernel.toAlgorithm?` + `execR`). Zero new floating-point rules (`#1677`–`#1691`), no GPU execution, and no exported TVM TIR correspondence are claimed.
**Library target:** `EquivKLExamples` (`globs = ["bench.equiv.examples.+"]`).

## Scope

This package completes the remaining two K-L.5 pairs for `#234` alongside the 7 K-L.2/K-L.3/K-L.4 pairs already in `bench/equiv/examples/` (zero edits to any existing K-L.7 file):

- **Pair 8 — `StableLogSumExp` (`LogSumExp.lean`):**
  - Triton `(StableLogSumExpCorrect.directIO N).kernel` and `(StableLogSumExpCorrect.optimizedIO N).kernel` (from [bench/examples/StableLogSumExp/RealCorrect.lean](../../examples/StableLogSumExp/RealCorrect.lean))
  - TileLang `directLogSumExpKernel`, `stableLogSumExpKernel`, and `guardedLogSumExpKernel` (from [bench/tilelang/examples/logsumexp/Kernels.lean](../../tilelang/examples/logsumexp/Kernels.lean) and [bench/tilelang/examples/logsumexp/Correct.lean](../../tilelang/examples/logsumexp/Correct.lean)), universally covering all three guarded branch regimes (`keep`, `simplify`, `fallback`).
- **Pair 9 — `Welford` (`Welford.lean`):**
  - Triton `(WelfordCorrect.onlineIO N stride).kernel` and `(WelfordCorrect.twopassIO N stride).kernel` (from [bench/examples/Welford/RealCorrect.lean](../../examples/Welford/RealCorrect.lean))
  - TileLang `welfordOnlineKernel` (loop-carried fragment buffers `cnt_f`, `mean_f`, `m2_f` across `T.Serial(N)`) and `welfordTwoPassKernel` (`T.Parallel(N)` + `T.reduce_sum`) (from [bench/tilelang/examples/welford/Kernels.lean](../../tilelang/examples/welford/Kernels.lean) and [bench/tilelang/examples/welford/Correct.lean](../../tilelang/examples/welford/Correct.lean)) on the shared single-row domain (`s.pids 0 = 0`, `0 < M`, arbitrary `stride : Nat`, matching K-L.5's `welford_agrees_with_triton_spec` and Triton's address-`0` scalar output contract).

## Direct AST-Driven Executors & Honest Model Boundaries

Unlike the pin-guarded runners in K-L.3 (`Reduce.runCTA`) and K-L.4 (`Softmax.runCTA`), **both** K-L.5 TileLang `FrontendSemantics Program` definitions in this package are **direct AST-driven** (no bound-form pin check and no tag dispatch in `FrontendSemantics.run`):

1. **TileLang `StableLogSumExp` (`tilelangLogSumExpFrontend M N` in `LogSumExp.lean`):**
   - Enforces the exact-math admission gate `p.fastMath == some Bool.false`.
   - Specializes symbolic `(M, N)` via `Program.bind`.
   - Executes CTA `⟨0, [s.pids 0]⟩` directly statement-by-statement via K-L.5's bench-local `LogSumExp.execTileLangCta .triv`, which parses `Params.readPrelude`, `p.kernelContext`, and `p.allocations`, and steps through `body` with `LogSumExp.execTileLangStmt` (signed A5.2 `Ops.copyContract`, signed A5.5 `TileOpCall.run Ops.reduceLibrary`, `LogSumExp.execParallelLoop` running `T.Parallel` in index order, and A3.4-f `Expr.step`).
   - `tilelangLogSumExpProjection` lowers the three verified positive quotations (`directLogSumExpKernel`, `stableLogSumExpKernel`, `guardedLogSumExpKernel`) onto `tilelangLogSumExpAlg M N` and returns `none` on other quotations; adequacy (`Projection.adequate`) is proved for **every** `RoundingModel R` and **every** `BlockState s` (both in-bounds `s.pids 0 < M` via K-L.5's `direct_logsumexp_cta` / `stable_logsumexp_cta` / `guarded_logsumexp_cta`, and out-of-bounds `¬ s.pids 0 < M`).
2. **TileLang `Welford` (`tilelangWelfordFrontend M N` in `Welford.lean`):**
   - Enforces the exact-math admission gate `p.fastMath == some Bool.false`.
   - Specializes symbolic `(M, N)` via `Program.bind`.
   - Executes CTA `⟨0, [s.pids 0]⟩` directly statement-by-statement via K-L.5's bench-local `Welford.execTileLangCta .triv`, which steps through `body` with `Welford.execTileLangStmts` and `Welford.runLoopIters` (executing both `T.Serial` with loop-carried fragment state and `T.Parallel` in index order), signed A5.2 `Ops.copyContract`, signed A5.5 `TileOpCall.run Ops.reduceLibrary`, and A3.4-f `Expr.step`.
   - `tilelangWelfordProjection` lowers the two verified positive quotations (`welfordOnlineKernel`, `welfordTwoPassKernel`) onto `tilelangWelfordAlg M N` and returns `none` on other quotations; adequacy (`Projection.adequate`) is proved for **every** `RoundingModel R` and **every** `BlockState s` (both in-bounds via `welford_online_cta` / `welford_twopass_cta` and out-of-bounds).
3. **Triton side (`tritonFrontend` / `tritonProjection`):**
   - Uses public `VeriTile.Equiv.CrossFrontend.tritonFrontend` and `tritonProjection` over the unmodified dtype-erased kernels in `bench/examples/StableLogSumExp/IO.lean` and `bench/examples/Welford/IO.lean`, reusing their landed lowering (`direct_projection`, `candidate_projection`, `twopass_projection`, `online_projection`) and execution proofs (`welford_loop_run`, `twopass_algorithm`, `online_algorithm`).

### Honest Boundaries

- **Exact real arithmetic (`RoundingModel.triv`):** All `CrossFrontendEquiv` theorems are proved at `R = .triv`. No IEEE-754 finite-precision error bound, overflow/underflow claim, or `FPEquiv` rule (`#1677`–`#1691`) is claimed here.
- **Sequential `T.Parallel` model:** Both K-L.5 executors (`LogSumExp.execParallelLoop`, `Welford.runLoopIters`) execute `T.Parallel` loops sequentially in index order. K-L.5's signed A5.7 `Parallel.runAll_perm` theorems (`stable_logsumexp_parallel_perm`, `welford_twopass_parallel_perm`) apply to separate hand-written segment models (`shiftedExpSeg`, `sqDevSeg`) not linked to `execParallelLoop` / `runLoopIters`.
- **Single-row shared domain & omitted `M2` output for `Welford`:** Triton's `Welford` writes scalar outputs at address `0` on two output ports `[⟨"mean"⟩, ⟨"var"⟩]`, whereas TileLang's `Welford` indexes `Mean[row]`, `M2[row]`, `Var[row]`. `projectWelfordDist` projects `Mean` → `"mean"` and `Var` → `"var"` (omitting TileLang's auxiliary third output `M2`), and cross-frontend equivalence is proved on the shared single-row domain `s.pids 0 = 0` (`0 < M`, arbitrary `stride : Nat`).
- **Base-2 transcendentals via `Consts`:** TileLang's `StableLogSumExp` encodes `exp` and `log` via `T.exp2` and `T.log2` using host-supplied exact constants `Consts = [1 / ln 2, ln 2]` supplied by `liftLogSumExpDist`.

## Theorem Inventory

### Positive Universal Symbolic Theorems (`LogSumExp.lean` & `Welford.lean`)

| File | Theorem | Triton Side | TileLang Side |
| --- | --- | --- | --- |
| `LogSumExp.lean` | `directLogSumExp_crossFrontend_equiv` | `StableLogSumExpCorrect.directIO N` | `directLogSumExpKernel` |
| `LogSumExp.lean` | `stableLogSumExp_crossFrontend_equiv` | `StableLogSumExpCorrect.directIO N` | `stableLogSumExpKernel` |
| `LogSumExp.lean` | `guardedLogSumExp_crossFrontend_equiv` | `StableLogSumExpCorrect.optimizedIO N` | `guardedLogSumExpKernel` (all 3 branches) |
| `LogSumExp.lean` | `direct_vs_guarded_logSumExp_crossFrontend_equiv` | `StableLogSumExpCorrect.directIO N` | `guardedLogSumExpKernel` |
| `LogSumExp.lean` | `optimized_vs_stable_logSumExp_crossFrontend_equiv` | `StableLogSumExpCorrect.optimizedIO N` | `stableLogSumExpKernel` |
| `LogSumExp.lean` | `optimized_vs_direct_logSumExp_crossFrontend_equiv` | `StableLogSumExpCorrect.optimizedIO N` | `directLogSumExpKernel` |
| `Welford.lean` | `welfordOnline_crossFrontend_equiv` | `WelfordCorrect.onlineIO N stride` | `welfordOnlineKernel` (`T.Serial` fragments) |
| `Welford.lean` | `welfordTwoPass_crossFrontend_equiv` | `WelfordCorrect.twopassIO N stride` | `welfordTwoPassKernel` |
| `Welford.lean` | `welfordOnline_vs_twoPass_crossFrontend_equiv` | `WelfordCorrect.onlineIO N stride` | `welfordTwoPassKernel` |
| `Welford.lean` | `welfordTwoPass_vs_online_crossFrontend_equiv` | `WelfordCorrect.twopassIO N stride` | `welfordOnlineKernel` |

### Same-State Passing Positives & Universal (`∀ P₂`) Negative Controls (`KL5Negative.lean`)

| Family | Theorem | Kind / Refutation Mechanism |
| --- | --- | --- |
| `StableLogSumExp` | `pos_logsumexp_same_state` | Same-state passing positive on `negLseState` (`[2, 2, 2]` → `y[0] = 2 + ln 3`, sentinel `y[1] = 99`) |
| `StableLogSumExp` | `neg_logsumexp_missing_max` | Mutated quotation preserving admission & `tileOps`, `lower = none`, AST execution gives `ln 3 ≠ 2 + ln 3`, universal `∀ P₂` |
| `StableLogSumExp` | `neg_logsumexp_wrong_reduce` | `T.reduce_max` instead of `T.reduce_sum`, `lower = none`, AST execution gives `2 ≠ 2 + ln 3`, universal `∀ P₂` |
| `StableLogSumExp` | `neg_logsumexp_changed_block_size_bound` | `#234` changed block size bound (`N = 2` vs Triton `3`): `2 + ln 2 ≠ 2 + ln 3`, universal `∀ P₂` |
| `StableLogSumExp` | `neg_logsumexp_fast_math_rejected` | `TL_ENABLE_FAST_MATH: True` (admitted, same `tileOps`), `run = none`, universal `∀ P₂` |
| `Welford` | `pos_welford_same_state` | Same-state passing positive on `negWelfordState` (`[1, 3, 5, 7]` → `mean[0] = 4, var[0] = 5`, sentinels `99, 77`) |
| `Welford` | `neg_welford_sq_delta` | Mutated quotation (`delta * delta`) preserving admission & `tileOps`, `lower = none`, AST execution gives `var = 15/2 ≠ 5`, universal `∀ P₂` |
| `Welford` | `neg_welford_reset_in_loop` | `T.clear(m2_f)` inside `T.Serial(N)`, `lower = none`, AST execution gives `var = 3 ≠ 5`, universal `∀ P₂` |
| `Welford` | `neg_welford_changed_block_size_bound` | `#234` changed block size bound (`N = 2` vs Triton `4`): `mean = 2 ≠ 4`, universal `∀ P₂` |
| `Welford` | `neg_welford_fast_math_rejected` | `TL_ENABLE_FAST_MATH: True` (admitted, same `tileOps`), `run = none`, universal `∀ P₂` |

### Public Closed Client (`KL5Check.lean`)

`bench/equiv/examples/KL5Check.lean` imports only public modules (zero `open private`, zero `native_decide`, zero `sorry`) and proves 4 closed, zero-binder client witnesses (`client_pair8_logSumExp_fallback_and_simplify`, `client_pair8_logSumExp_keep_branch`, `client_pair9_welford_all_variants`, `client_kl5_same_state_positives_and_negatives`) exercising all 3 `guarded_logsumexp` branch regimes (`fallback`, `simplify`, `keep`), both `Welford` algorithms and cross-algorithm equivalences, concrete output readbacks with untouched exterior sentinels, same-state passing positives, and all 8 universal (`∀ P₂`) negative controls. Every theorem passes `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and `#guard_msgs in #print_trust_assumptions` (`none`).
