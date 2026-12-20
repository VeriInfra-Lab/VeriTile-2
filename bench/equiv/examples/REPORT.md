# K-L.7 Cross-Frontend Equivalence Report (`#234`): Triton ≡ TileLang for K-L Examples

**Status:** UNSIGNED (benchmark-layer cross-frontend equivalence; frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` used read-only).
**Claim class:** `proved on an abstract model` — verified against bench-local single-block/CTA TileLang executors (`execBoundElemProgram` / `runSchedule` via `Program.evalFloatThread`, `runTiledVectorAddCta`, `Reduce.runCTA`, and `Softmax.runCTA`).
**Library target:** `EquivKLExamples` (`globs = ["bench.equiv.examples.+"]`).

## Scope

This package proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` between the Triton worked examples under `bench/examples/` and their quoted TileLang counterparts under `bench/tilelang/examples/` for all **9 pairs** across **K-L.2**, **K-L.3**, **K-L.4** (`#2328`), and **K-L.5** (Pairs 8–9, documented in [KL5_REPORT.md](KL5_REPORT.md)):

- **K-L.2 (Elementwise — `Elementwise.lean`):**
  1. `VectorAdd` (`addIO` ↔ `vectorAddKernel`, `vectorAddCommutedKernel`, `vectorAddBound`, `vectorAddTiledKernel`)
  2. `FusedSiLU` (`fusedIO` ↔ `fusedSiLUKernel`)
  3. `FusedSwiglu` (`fusedIO` ↔ `fusedSwigluKernel`, with boundary masks and tail preservation)
- **K-L.3 (Row Reductions — `Reduce.lean`):**
  4. `RowWiseSum` (`rowWiseSumIO` / `reversedIO` ↔ `rowWiseSumKernel` / `rowWiseSumReversedKernel`, plus cross-order forward ≡ reversed)
  5. `RowWiseMax` (`rowWiseMaxIO` / `inlinedIO` ↔ `rowWiseMaxKernel` / `rowWiseMaxInlinedKernel`)
- **K-L.4 (Softmax — `Softmax.lean`):**
  6. `SoftmaxStable` (`stableIO` / `naiveIO` ↔ `Softmax.stableKernel` / `Softmax.naiveKernel`)
  7. `OnlineSoftmax` (`batchSoftmaxIO` / `onlineSoftmaxIO` ↔ `Softmax.batchKernel` / `Softmax.onlineKernel`)

- **K-L.5 (StableLogSumExp & Welford — `LogSumExp.lean`, `Welford.lean`, `KL5Negative.lean`, `KL5Check.lean`; see [KL5_REPORT.md](KL5_REPORT.md)):**
  8. `StableLogSumExp` (`directIO` / `optimizedIO` ↔ `directLogSumExpKernel` / `stableLogSumExpKernel` / `guardedLogSumExpKernel`, covering all three guarded branch regimes)
  9. `Welford` (`onlineIO` / `twopassIO` ↔ `welfordOnlineKernel` / `welfordTwoPassKernel`, on the shared single-row domain `s.pids 0 = 0`)

## AST-Driven and Pin-Guarded Correspondence (`#2295` / `#2309` / `#2312` Rules)

Each TileLang `FrontendSemantics Program` in this package falls into one of two categories (matching the B1(a) acceptance of `#2309` and `#2312`):

- **Direct AST-evaluated non-tiled element-wise kernels (`Elementwise.lean`):** `execElemProgram` binds symbolic shape parameters into the quoted `Program` (`Program.bind`), extracts the grid bound from the AST's `with T.Kernel(...)` statement (`parseGrid1D`), and executes every CTA directly through `Program.evalFloatThread` (`runSchedule`). No pin is used; mutating any store expression, mask, or bound breaks the proof directly.
- **Pin-guarded model runners (`Elementwise.lean` tiled VectorAdd, `Reduce.lean`, `Softmax.lean`):**
  - **Tiled VectorAdd (`Elementwise.lean`):** `tilelangVectorAddTiledFrontend` checks `p.bind` against the pinned `vectorAddTiledBound` / `vectorAddTiledCommutedBound` AST (`parseVectorAddTiled`) and then runs `runTiledVectorAddCta` (signed A5.2 `copyContract` + A5.7 `Parallel`).
  - **Row Reductions (`Reduce.lean`):** `tilelangReduceFrontend` delegates to the landed K-L.3 `Reduce.runCTA` model, which accepts only the pinned `specialized` (`MatchesForm`) bound form and then executes the K-L.3 model using signed A5.5 `reduceContract`.
  - **Softmax (`Softmax.lean`):** `tilelangSoftmaxFrontend` delegates to the landed K-L.4 `Softmax.runCTA` model, which accepts only the pinned `Shape.bound` (including `Shape.onlineBody`) bound form and then executes the K-L.4 model using signed A5.5 `reduceLibrary`.

For every pin-guarded pair, the pin is part of the interpreter: a quotation mutation that does not match the pin fails to resolve (`none`) and breaks `EquivKLExamples` (witnessed by five committed controls in `Negative.lean`, modeled on `#2309`'s `doubled_store_fails`), whereas changing the source, quotation, and pin together changes the pinned program being modeled.

### BlockState ↔ DistState Bridge

Triton's `bench/examples/*` `AlgKernel`s operate on `.real` `MemCell`s in `BlockState`, whereas TileLang `Program`s operate on typed `.fp32` / `.bf16` `MemCell`s in `DistState`.

- For non-output-reading kernels (`VectorAdd`, `FusedSiLU`, `RowWiseSum`, `RowWiseMax`, `SoftmaxStable`, `OnlineSoftmax`), lifting initializes global `Out` cells in `DistState` to the non-float sentinel `MemCell.of .nat 0`. After running the quoted TileLang AST, any written `Out` cell carries `.fp32` or `.bf16` (never `.nat`), so projection maps written float cells via `MemCell.eraseDType` to `MemCell.real v` and restores unwritten sentinel cells to `s.mem r o`. This makes `Projection.adequate` hold universally for every `RoundingModel R` and every `BlockState s`, and ensures truncated block-size bounds visibly leave tail cells untouched.
- For `FusedSwiglu` (whose quoted AST reads `Out[i]` on inactive tail lanes `n ≤ i < B`), `liftElemDist (some .bf16) B s` initializes `Out[o]` for `o < B` to `.of .bf16 (some (s.readMem "out" o))` and `o ≥ B` to `.of .nat 0`. Equivalence (`fusedSwiglu_crossFrontend_equiv`) assumes inactive tail cells `n ≤ o < B` hold `.real` values (`htail`), establishing cell-for-cell equality with Triton's masked store.

## Theorem Inventory

### Positive Cross-Frontend Equivalence Theorems (`VeriTile.Equiv.CrossFrontendEquiv`)

| Module | Theorem | Triton Kernel | TileLang Quoted `Program` |
| --- | --- | --- | --- |
| `Elementwise.lean` | `vectorAdd_crossFrontend_equiv` | `VectorAdd.addIO B` | `vectorAddKernel` |
| `Elementwise.lean` | `vectorAddCommuted_crossFrontend_equiv` | `VectorAdd.addIO B` | `vectorAddCommutedKernel` |
| `Elementwise.lean` | `vectorAddBound_crossFrontend_equiv` | `VectorAdd.addIO B` | `vectorAddBound B` |
| `Elementwise.lean` | `vectorAddTiled_crossFrontend_equiv` | `VectorAdd.addIO block` | `vectorAddTiledKernel` |
| `Elementwise.lean` | `fusedSiLU_crossFrontend_equiv` | `FusedSiLUCorrect.fusedIO B` | `fusedSiLUKernel` |
| `Elementwise.lean` | `fusedSwiglu_crossFrontend_equiv` | `FusedSwigluCorrect.fusedIO n B` | `fusedSwigluKernel` |
| `Reduce.lean` | `rowWiseSum_crossFrontend_equiv` | `RowWiseSum.rowWiseSumIO N B` | `rowWiseSumKernel` |
| `Reduce.lean` | `rowWiseSumReversed_crossFrontend_equiv` | `RowWiseSum.reversedIO N B` | `rowWiseSumReversedKernel` |
| `Reduce.lean` | `rowWiseSum_vs_reversed_crossFrontend_equiv` | `RowWiseSum.rowWiseSumIO N B` | `rowWiseSumReversedKernel` |
| `Reduce.lean` | `rowWiseMax_crossFrontend_equiv` | `RowWiseMax.rowWiseMaxIO N B` | `rowWiseMaxKernel` |
| `Reduce.lean` | `rowWiseMaxInlined_crossFrontend_equiv` | `RowWiseMax.inlinedIO N B` | `rowWiseMaxInlinedKernel` |
| `Softmax.lean` | `softmaxStable_crossFrontend_equiv` | `SoftmaxStableCorrect.stableIO B` | `Softmax.stableKernel` |
| `Softmax.lean` | `softmaxNaive_crossFrontend_equiv` | `SoftmaxStableCorrect.naiveIO B` | `Softmax.naiveKernel` |
| `Softmax.lean` | `batchSoftmax_crossFrontend_equiv` | `OnlineSoftmax.batchSoftmaxIO B` | `Softmax.batchKernel` |
| `Softmax.lean` | `onlineSoftmax_crossFrontend_equiv` | `OnlineSoftmax.onlineSoftmaxIO B` | `Softmax.onlineKernel` |

### Universal Negative Controls (`Negative.lean`, proved for **every** `Projection P₂`)

| Category | Theorem | Refutation Mechanism |
| --- | --- | --- |
| `#234` changed block size bound (quoted AST) | `neg_changed_block_size_bound_vectorAdd_quoted` | Literal quoted `vectorAddChangedBlockBoundKernel` (`T.Kernel(2, threads=1)`) vs Triton `addIO 4`: `out[2] = 33 ≠ 0` |
| `#234` changed block size bound (parameterized) | `neg_changed_block_size_bound_vectorAdd_param` | `vectorAddKernel` bound to `N = 2` vs Triton `addIO 4`: `out[2] = 33 ≠ 0` |
| `#234` changed block size bound (Reduce) | `neg_changed_block_size_bound_rowWiseSum` | `rowWiseSumKernel` at `B = 2` vs Triton `rowWiseSumIO 4 4`: `y[0] = 10 ≠ 3` |
| `#234` changed block size bound (Softmax) | `neg_changed_block_size_bound_softmax` | `Softmax.stableKernel` at `B = 2` vs Triton `stableIO 4`: `y[0] = 1/4 ≠ 1/2` |
| Mutated store expression | `neg_mutated_store_vectorSub_not_crossFrontend` | `vectorSubKernel` (`x - y`) vs Triton `addIO 1`: `out[0] = 13 ≠ 7` |
| Dropped residual | `neg_dropped_residual_fusedSiLU_not_crossFrontend` | `fusedSiLUNoResidualKernel` vs Triton `fusedIO 1`: `out[0] = 5 ≠ 0` |
| Unmasked tail store | `neg_unmasked_tail_fusedSwiglu_not_crossFrontend` | `fusedSwigluUnmaskedKernel` (`n = 0, B = 1`) vs Triton `fusedIO 0 1`: `out[0] = 7 ≠ 0` |
| Wrong reduction axis | `neg_wrong_axis_rowWiseSum_not_crossFrontend` | `rowWiseSumWrongAxisKernel` (`dim = 0`) fails `Reduce.runCTA` (`none`) |
| Mutated quotation vs old pin (RowWiseSum) | `neg_pin_rejects_rowWiseSum_doubledStore` | `rowWiseSumDoubledStoreKernel` (`Acc[0] * 2.0`, same `tileOps`) fails `Reduce.runCTA` (`none`) |
| Mutated quotation vs old pin (RowWiseMax) | `neg_pin_rejects_rowWiseMax_doubledStore` | `rowWiseMaxDoubledStoreKernel` (`result * 2.0`, same `tileOps`) fails `Reduce.runCTA` (`none`) |
| Mutated quotation vs old pin (SoftmaxStable) | `neg_pin_rejects_softmaxStable_wrongNorm` | `softmaxStableWrongNormKernel` (`E[0, j] * Total[0]`, same `tileOps`) fails `Softmax.runCTA` (`none`) |
| Mutated quotation vs old pin (OnlineSoftmax) | `neg_pin_rejects_onlineSoftmax_missingRescale` | `onlineSoftmaxMissingRescaleKernel` (`Total[0] + term`, same `tileOps`) fails `Softmax.runCTA` (`none`) |
| Mutated quotation vs old pin (Tiled VectorAdd) | `neg_pin_rejects_vectorAddTiled_sub` | `vectorAddTiledSubKernel` (`A_shared[j] - B_shared[j]`, same `tileOps`) fails `parseVectorAddTiled` (`none`) |

### Public Closed Client (`Check.lean`)

`bench/equiv/examples/Check.lean` imports only public modules (zero `open private`, zero `native_decide`, zero `sorry`) and instantiates 8 closed, zero-binder witnesses (`client_pair1_vectorAdd_all_variants` through `client_pair7_onlineSoftmax_and_batch` plus `client_negative_controls_all`) with concrete non-trivial inputs, exact output readbacks, and exterior/tail sentinel preservation. Every theorem passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).

## Honest Boundaries

- **Exact real arithmetic (`R = .triv`) and NaN boundary:** All cross-frontend equivalence theorems in this package are stated and proved at `R = .triv` (exact real arithmetic). No IEEE-754 finite-precision rounding bound is claimed here; Triton's `bench/examples/*` kernels already erase dtype to `.real` for algorithmic equivalence. Because the Lean semantics is real-valued, NaN inputs lie **outside the model** (`#2372` tier-A decision).
- **Single-block V2.1 scope:** Equivalence uses frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` (single ambient block / CTA). Elementwise single-block theorems (`VectorAdd` direct/commuted/bound, `FusedSiLU`, `FusedSwiglu`) compare `s.pids 0 = 0`; `vectorAddTiled_crossFrontend_equiv` compares any in-bounds CTA `s.pids 0 < cdiv n block` (where `block` divides `n`); `Reduce` and `Softmax` compare any in-bounds row `s.pids 0 < M`.
- **Adequacy-by-construction boundary:** Each `Projection` is adequate against its own AST-driven or pin-guarded `FrontendSemantics` for all `R` and `s`, while the `BlockState` ↔ `DistState` lift/project bridge maps `.real` cells to `.fp32`/`.bf16` and uses `.nat 0` as the unwritten-output sentinel.
- **Unsigned benchmark artifact:** All declarations live in `bench/equiv/examples/` (UNSIGNED); no frozen contract or core library file is modified.

## Wave 1 GPU Evidence for K-L.2 Pairs (`#2353`, `#2357`, `#2361`)

Empirical H800 (`sm_90`, CUDA 12.6, TileLang `35850c068`, Triton `3.5.1`)
execution at request commit `6e0da2bc70b106325a0993a20ca61a6a7db51425`
corroborates the landed **K-L.2** elementwise pairs (Pairs 1–3:
`VectorAdd`, `FusedSiLU`, `FusedSwiglu`; evidence only, with no ledger
row change):

- **TileLang compare ([`#2353`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2353#issuecomment-7879328436), `gpu-results` [`a2e46b8dc`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/a2e46b8dc0624a4c8601260d75a28783e955f4c9/results/tilelang-examples-001)):** all 15/15 K-L.2 entries (including the 3 negative controls) are `match_bit_identical` against the GPU Torch reference (batch total: 30/31 agree, 1 K-L.6 compile-refusal candidate on `families/rotary_transform/fixed_normal` classified in [families/REPORT.md](../../tilelang/examples/families/REPORT.md), 0 value disagreements, 0 forbidden outcomes).
- **TileLang variant agreement ([`#2357`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2357#issuecomment-7879331212), `gpu-results` [`9f93267bc`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/9f93267bc62e4b926e6bf03aacbc85adbf1f59ea/results/tilelang-examples-agree-001)):** all 7/7 K-L.2 original-vs-variant pairs (`vector_add` vs commuted x2, tiled vs commuted, scalar vs tiled, fused vs unfused SiLU, fused vs unfused SwiGLU x2) agree bit-identically with 0 footprint differences, 0 value disagreements, and 0 candidates.
- **Triton compare & cross-front-end pair ([`#2361`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2361#issuecomment-7879332504), `gpu-results` [`bcecc98a1`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/bcecc98a1d9f7fde99d344c920f8bba467a318bd/results/tilelang-examples-triton-001)):** all 12/12 K-L.2 Triton entries are `match_bit_identical` against the GPU Torch reference (batch total: 28/28 pass), and all 12/12 K-L.2 Triton-vs-TileLang cross-front-end pairs are `agree_bit_identical` on byte-identical inputs (paired batch total: 18 `agree_bit_identical`, 9 `agree_within_tolerance`, 1 `tilelang_compile_rejected` on K-L.6 `families/rotary_transform/fixed_normal`, 0 value disagreements).

GPU evidence for Wave 2 (Pairs 4–7: K-L.3 `Reduce`, K-L.4 `Softmax`, and K-L.5) is tracked separately.

## Wave 2 GPU Evidence for K-L.3–K-L.5 Pairs (`#2368`, `#2369`, `#2370`, `#2372`)

Empirical H800 (`sm_90`, CUDA 12.6, TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`,
Triton `3.5.1`) execution at request commit `c195008fd8e71f34cdd78a41799f289c05064163`
corroborates the landed **K-L.3** (`RowWiseSum`, `RowWiseMax`), **K-L.4**
(`SoftmaxStable`, `OnlineSoftmax`), and **K-L.5** (`StableLogSumExp`, `Welford`)
pairs (evidence only, with no ledger row change; 0 forbidden outcomes, 0
Triton-vs-TileLang value disagreements):

- **TileLang compare ([`#2368`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2368#issuecomment-7880305545), `gpu-results` [`ae278c2c8`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/ae278c2c86069d7b804d0e471e9b9c75cade6c08/results/tilelang-examples-w2-001)):** 31/35 entries agreed (`19 match_bit_identical`, `7 match_within_tolerance`, `4 expected_negative_disagreement`, `1 expected_compile_rejected`), with two `#1709` candidates (class not assigned): (A) `reduce/row_wise_max/special` dropped NaN on row 3 (`1.395751953125`, outside the real-valued Lean model; see [reduce/REPORT.md](../../tilelang/examples/reduce/REPORT.md)), and (B) all 3 `welford_twopass` entries were refused by TileLang `LayoutInference` on fragment `ones_f` at pinned commit `35850c06875bcc84751417982bf7b4d662bafdbc` (see [welford/REPORT.md](../../tilelang/examples/welford/REPORT.md)).
- **TileLang variant agreement ([`#2369`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2369#issuecomment-7880306184), `gpu-results` [`e533bc08e`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/e533bc08e539b018f514d5b9406f71c632cd307d/results/tilelang-examples-w2-agree-001)):** 11/13 pairs agreed (`10` bit-identical, `1` within tolerance at max 2 ULP), and the 2 `welford/online_vs_twopass` pairs exited `compile_error` with the same `ones_f` layout-inference refusal on the `welford_twopass` side.
- **Triton compare and cross-front-end pairing ([`#2370`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2370#issuecomment-7880306896), `gpu-results` [`44b2ba3e9`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/44b2ba3e96905b866e40fd6fcfb41bfb6970c97a/results/tilelang-examples-w2-triton-001)):** 27/28 Triton entries agreed (`23` bit-identical, `4` within tolerance) and paired cross-front-end against `#2368` with `21 agree_bit_identical`, `4 agree_within_tolerance`, `0` value disagreements, `1` byte-identical NaN-drop row (`reduce/row_wise_max/special`, SHA-256 `176fe2f53246a8964a89f429a00f0fa51582de4d168cf4030d2a0c89209720aa`), and `2` TileLang `welford_twopass` compile refusals (Triton `welford_twopass` matched bit-for-bit).

Per `#2372`, the quoted sources and PyTorch reference remain unchanged, and the
superseding `-002` batches (`tilelang-examples-w2-002`,
`tilelang-examples-w2-triton-002`, `tilelang-examples-w2-agree-002`) report
`reduce/row_wise_max/special` as `out_of_model_scope` and `welford_twopass`
layout-inference refusals as `compile_refusal`, apart from agree and disagree.
