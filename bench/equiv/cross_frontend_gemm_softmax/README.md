# V3.6 (#254): Cross-Frontend Equivalence — Triton ≡ TileLang (GEMM & Softmax)

## Summary

This benchmark proves cross-frontend semantic equivalence between genuine Triton
(`triton { ... }`) and genuine TileLang (`tilelang { ... }`, with
`TL_ENABLE_FAST_MATH: False`) implementations of two algorithms **outside
nanoGPT** (distinct from nanoGPT items K-N.25 / K-N.26):

1. **Pair 1 — Tiled GEMM (`C[M, N] = A[M, K] @ B[K, N]`, FP16 I/O, FP32 accumulation):**
   - **Triton (`tritonGemmKernel`):** 2D grid `(N / BN, M / BM)` tiled matmul
     using `tl.zeros`, a `K`-tile loop, `tl.load`, `tl.dot(a, b, acc)`, and
     `.to(tl.float16)` store.
   - **TileLang (`tilelangGemmTemplate`):** 2D grid `(T.ceildiv(N, block_N),
     T.ceildiv(M, block_M))` tiled matmul using `T.alloc_shared`,
     `T.alloc_fragment`, `T.clear`, `T.Pipelined(T.ceildiv(K, block_K),
     num_stages=num_stages)`, `T.copy`, and `T.gemm(A_shared, B_shared,
     C_local)` admitted by `supportConservative`, driven directly from the
     quoted AST via `parseTileLangGemm` / `execTileLangGemmCta` and connected
     to pipelined erasure in [bench/equiv/gemm_params](../gemm_params/Launch.lean).
2. **Pair 2 — Row-Wise Stable Softmax (`Y[row, j] = exp2((X[row, j] - m) * Scale[0]) / ∑_k ...`, BF16 I/O, FP32 compute):**
   - **Triton (`tritonSoftmaxKernel`):** 1D row grid `(M)` using `tl.load(...).to(tl.float32)`,
     `tl.max`, `tl.exp2`, `tl.sum`, `/`, and `.to(tl.bfloat16)` store.
   - **TileLang (`tilelangSoftmaxTemplate`):** 1D row grid `(M)` staging `X[row, :]`
     and `Scale[0:1]` into FP32 shared memory via signed A5.2 `T.copy`, computing
     row max via signed A5.5 `T.reduce_max`, shifted `T.exp2` via A3.4-f `Expr.step`
     + signed A5.7 `T.Parallel`, row sum via signed A5.5 `T.reduce_sum`, and row
     normalization via `T.Parallel` into BF16 `Y`.
   - At `Scale[0] = log₂(e) = 1 / Real.log 2` and `R = .triv`, both sides compute
     exact natural stable softmax `Real.exp (x j) / ∑ k, Real.exp (x k)`, matching
     [SoftmaxStable/RealCorrect.lean](../../examples/SoftmaxStable/RealCorrect.lean).

## Shared-Base Projection Boundary

Both frontends project onto the shared VeriTile semantic base **before**
comparison, exercised at both V2 layers:

- **V2.1 Frozen `CrossFrontendEquiv` (shared `AlgKernel` / `BlockState` base):**
  - Triton projects `ComputeKernel` via the public
    `VeriTile.Equiv.CrossFrontend.tritonProjection` (`ComputeKernel.toAlgorithm?`).
  - TileLang defines explicit AST-driven `FrontendSemantics` whose source
    execution parses the quoted `Program` AST (including `T.copy` offset
    expressions and `num_stages` for GEMM, and all TileLang body statements
    for Softmax) and runs the **real signed A5 TileLang contracts**
    (`execTileLangGemmCta` via `GemmTileConfig.runPipelinedKernel` for GEMM;
    `execTileLangSoftmaxCta` for Softmax), proving a non-vacuous
    `Projection.adequate` theorem against its lowered `AlgKernel` for every
    `RoundingModel R` and every `BlockState s`.
  - Equivalence is proved via frozen `VeriTile.Equiv.CrossFrontendEquiv`.
- **V2.2 Multi-CTA `DistCrossFrontendEquiv` (shared `VeriTile.Dist.Launch` / `DistState` base):**
  - Triton projects `ComputeKernel` via `toAlgorithm?` onto a multi-CTA
    `Launch Unit` (`tritonGemmLaunch`, `tritonSoftmaxLaunch`).
  - TileLang projects `Program` via A5 contracts onto a multi-CTA `Launch Unit`
    (`gemmLaunch`, `tilelangSoftmaxLaunch`).
  - Both launches are proved `SoundLaunch`, `DRF`, `Safe`,
    `CanCompleteFromEveryPrefix`, and `Completes`, and compared via V2.2
    `VeriTile.Equiv.DistCrossFrontendEquiv` and V1 `VeriTile.Equiv.DistEquiv`
    across arbitrary complete schedules (and across **arbitrary different** tile
    configurations `cfgT cfgL : GemmConfig sh` for GEMM).

## Module Structure

- [Kernels.lean](Kernels.lean): Triton and TileLang source quotations for both
  pairs and all five negative controls (including TileLang-side
  `tilelangGemmSwappedBOffsetsTemplate` and `T.Pipelined(..., num_stages=num_stages)`),
  plus Triton `.toAlgorithm?` projections and TileLang `accepted = true`,
  `fastMath = some false`, `bind`, and `tileOps` theorems.
- [GemmEquiv.lean](GemmEquiv.lean): Pair 1 closed-form Triton execution,
  AST-driven TileLang GEMM parser/executor (`parseTileLangGemm`,
  `execTileLangGemmCta`, `tilelangAstGemmLaunch`), V2.1
  `gemm_crossFrontend_equiv`, V2.2 `gemm_distCrossFrontend_equiv` (arbitrary
  cross-tiling and arbitrary `num_stages` in the quoted AST), and negative
  controls (`neg_gemm_wrong_transpose_not_crossFrontend`,
  `neg_gemm_dropped_ktile_not_crossFrontend`, plus TileLang-side regression
  `tilelangGemmSingleFrontend_swappedB_runs` &
  `neg_gemm_tilelang_swapped_b_offsets_not_crossFrontend`).
- [SoftmaxEquiv.lean](SoftmaxEquiv.lean): Pair 2 closed-form Triton execution,
  AST-driven A5 TileLang CTA executor (`tilelangSoftmax_cta_exact`), signed A5.7
  `tilelangSoftmax_parallel_perm`, V2.1 `softmax_crossFrontend_equiv`, V2.2
  `softmax_distCrossFrontend_equiv`, natural stable softmax specialization
  (`softmax_at_log2e_equals_natural_stable`), omitted-normalization negative
  control (`neg_softmax_no_norm_not_crossFrontend`), and the FP16 max-shift
  isolation pair (`pos_softmax_with_max_fp16_crossFrontend` vs
  `neg_softmax_no_max_fp16_not_crossFrontend` on the same overflow state and
  `fp16ClampModel`).
- [Check.lean](Check.lean): Zero-`open private` public client instantiating
  closed multi-tile (`4×4×4` cross-tiling with `numStages = 2` in the quoted
  AST) and multi-row (`2×2`) positive witnesses, untouched exterior sentinels,
  all five negative controls, and the positive FP16 Softmax counterpart,
  audited with `#axiomsClean` and `#print_trust_assumptions` (`none`).
- [kernels.py](kernels.py) & [test_agreement.py](test_agreement.py): CPU-only
  reference implementations, numerical cross-checks across shapes and tilings,
  negative control checks, and Lean symbol correspondence tests.

## Scope, Limits, and V3.12 Note

- **UNSIGNED:** All theorems in this benchmark directory are unsigned benchmark
  proofs built on the signed V0.1/V2.1/A5 contracts.
- **Exact real arithmetic / abstract rounding (`RoundingModel R`):** GEMM
  cross-frontend equivalence holds under exact real arithmetic
  (`RoundingModel.triv`; `tilelangGemmSingleProjection.adequate` holds for every
  `RoundingModel R`). Softmax `tilelangSoftmaxSingleProjection.adequate` holds
  for every `RoundingModel R` and every `BlockState s`, and Softmax
  cross-frontend equivalence (`softmax_crossFrontend_equiv` and
  `softmax_distCrossFrontend_equiv`) holds for every `RoundingModel R` with
  exact FP32 staging (`hfp32 : ∀ x : ℝ, R.round .fp32 x = x`, including `.triv`,
  `fp16ClampModel`, and any BF16/FP16-only rounding model — reflecting that
  Triton's `tl.load(...).to(tl.float32)` lowers to exact reals `.real` while
  TileLang's `T.copy` into `T.alloc_shared(..., T.float32)` rounds at `.fp32`).
  No IEEE-754 ULP rounding bound or reduction-order floating-point equality is
  claimed. TileLang Softmax theorems carry TileLang's signed-int32 grid and
  loop-extent bounds (`M ≤ 2^31`, `0 < B < 2^31`).
- **Softmax `Scale[0]` constant:** Because TileLang's admitted scalar expression
  subset exposes `T.exp2` (matching hardware `ex2.approx` lowering), both
  softmax kernels accept a 1-element `Scale` tensor; specializing `Scale[0]` to
  exact `log₂(e) = 1 / Real.log 2` yields exact natural stable softmax.
- **GPU scope.** V3.6 remains outside the historical V3.12 decision (#260).
  The separate [#2673](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2673)
  requests exercise the new [Triton](kernels_triton.py) and
  [TileLang](kernels_tilelang.py) sources. The [CPU model](kernels.py) is
  used only by [test_agreement.py](test_agreement.py).

## Source comparison and device fixtures

Run `python3 -B bench/equiv/check_fusion_sources.py` from the repository root.
The checker compares the JIT functions with their Lean quotations, including
decorators and argument lists. It checks the device bodies, not JIT lowering.
The [client](Check.lean) instantiates both equivalences and their negative
controls. The two operations run independently.

| Operation | Fixture | Observation |
| --- | --- | --- |
| GEMM | FP16 inputs of shapes 64 × 64 and 64 × 192, 32 × 64 × 32 tiles | FP16 output over a 3 × 2 grid and two K tiles |
| Softmax | Four BF16 rows of width 128, BF16 scale | BF16 output using the rounded scale in both the launch and CPU formula |
| Softmax control | Zero scale on TileLang only | Uniform output must disagree with the unmodified Triton result |

Run `python3 -B bench/tilelang/examples/paired_gpu.py` to check both manifests.
After both GPU receipts arrive, use the [paired judge](../../tilelang/examples/judge_paired.py)
with their directories, the common request commit and the recorded sharing.
The judge checks both outputs against independent formulas as well as each
other. The requests alone establish no hardware result.

```sh
python3 -B bench/tilelang/examples/judge_paired.py GemmSoftmax "$TILELANG" "$TRITON" "$COMMIT" --sharing "$SHARING"
```

## Reproduction

```bash
lake build EquivCrossFrontendGemmSoftmax
python3 -B bench/equiv/cross_frontend_gemm_softmax/test_agreement.py
```
