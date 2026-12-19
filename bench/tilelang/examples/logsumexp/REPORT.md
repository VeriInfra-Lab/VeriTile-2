# K-L.5 TileLang Example: StableLogSumExp (`#232`)

**Status:** UNSIGNED (project-authored TileLang example; no GPU run; no exported TVM TIR).
**Claim class:** `proved on an abstract model` — verified against the bench-local AST-driven executor `execTileLangCta` / `runSchedule` (which serialises CTAs in `Nodup` list order) and `execParallelLoop` (which executes `T.Parallel` in index order).

## Scope and Deliverables

- `kernels.py`: Project-authored `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})`
  TileLang kernels for `direct_logsumexp`, `stable_logsumexp`, and `guarded_logsumexp`
  (retaining all three guarded fallback branches `keep`, `simplify`, `fallback` from
  `bench/examples/StableLogSumExp/StableLogSumExp.py`), plus negative controls
  `logsumexp_missing_max` and `logsumexp_wrong_reduce`.
- `Kernels.lean`: Verbatim `tilelang { ... }` quotations, symbolic `Program.bind` theorems,
  `Program.accepted = true`, `fastMath = some false` (and `stableLogSumExpFastMathKernel`
  with `TL_ENABLE_FAST_MATH: True`), `allocations`, `tileOps`, and `loops` (`ParallelObligation`).
- `Correct.lean`: AST-driven TileLang CTA executor (`execTileLangStmt`, `execTileLangCta`,
  `execParallelLoop`, `runSchedule`) using signed A5.2 `Ops.copyContract`, signed A5.5
  `TileOpCall.run Ops.reduceLibrary` (`T.reduce_max`, `T.reduce_sum`), and A3.4-f `Expr.step`.
  Separately applies signed A5.7 `Parallel.runAll_perm` (`stable_logsumexp_parallel_perm`) to
  the hand-written segment model `shiftedExpSeg` of the `T.Parallel(N)` loop body (not derived
  from the quotation and not linked to `execParallelLoop`).
  Proves shift invariance (`logSumExpSpec_shift`, `stable_logSumExp_identity`), per-CTA and
  arbitrary `Nodup` covering-schedule whole-grid correctness for all three positive variants
  with full global exterior frame preservation, cell-for-cell agreement across all three variants
  for every `RoundingModel R`, cross-frontend agreement with
  `bench/examples/StableLogSumExp/RealCorrect.lean` at `M = 1`, and AST-driven negative controls
  (`logsumexp_missing_max`, `logsumexp_wrong_reduce`, and `TL_ENABLE_FAST_MATH: True`).
- `Check.lean`: Closed zero-binder public client (`0` `open private`, `0` `native_decide`,
  `0` `sorry`, all `#axiomsClean` and `#print_trust_assumptions: none`) exercising all three
  guarded branch regimes (`fallback`, `simplify`, `keep`), reversed CTA schedule `[1, 0]`,
  a reversed-order permutation witness on the hand-written `shiftedExpSeg` segment model,
  untouched exterior sentinels, and concrete negative witnesses.
- `check_correspondence.py` and `test_logsumexp.py`: Pure-Python AST correspondence check
  (`--self-test` with 7 mutation negative controls), Lean `--typed` round-trip and bound-structure
  check, and stdlib mathematical unit tests.

## Honest Boundaries

1. **Abstract executor & hand-written A5.7 segment model (`proved on an abstract model`):**
   Correctness is proved against the bench-local executor `execTileLangCta` / `runSchedule`
   (which serialises CTAs in `Nodup` list order) with `execParallelLoop` running `T.Parallel`
   in index order. `stable_logsumexp_parallel_perm` applies signed A5.7 `Parallel.runAll_perm`
   to the hand-written segment model `shiftedExpSeg` of the loop body rather than deriving the
   segment from the quoted `T.Parallel` AST or linking it to `execParallelLoop`.
2. **Exact real arithmetic / `RoundingModel` only:** Proofs are over exact reals (`ℝ`) and
   `RoundingModel` (FP32 global/fragment storage, BF16 global output store). No IEEE-754
   rounding, overflow, underflow, or `FPEquiv` claim is made here (floating-point claims belong
   to `#1677`–`#1691`).
3. **Non-empty row precondition (`0 < N`):** `T.reduce_max(..., dim=-1, clear=True)` and
   `T.reduce_sum(..., dim=-1, clear=True)` require `0 < N`; masked `-∞` empty-row reductions do
   not arise under this complete-tile contract.
4. **Base-2 transcendentals via `Consts`:** TileLang's admitted DSL exposes `T.exp2` and `T.log2`
   (not `T.exp`/`T.log`), so exact real `exp(u)` and `log(s)` are encoded with host-supplied
   `Consts = [1 / ln 2, ln 2]`.
5. **Source provenance and runtime boundary:** All TileLang kernels in `kernels.py` are
   project-authored ("Written by us" per `bench/tilelang/examples/SELECTION.md`). No exported
   TVM TIR correspondence check and no GPU execution are performed.
