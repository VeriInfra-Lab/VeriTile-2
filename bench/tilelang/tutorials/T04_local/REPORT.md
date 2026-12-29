# TileLang Single-GPU Ports for Tutorial 04 Local Kernels K5, K7, K8, and K9 (`#2587`)

**Status:** UNSIGNED (`no-run`, GPU batches pending). Project-authored single-GPU TileLang ports mirroring the four event-free local kernels of [04-deepseek-infer-all2all-fixed.py](../../../dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py) (lines 78–79, 299–316, 339–376, 379–412). There is no upstream TileLang counterpart at pinned `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.

## Scope and Deliverables

| Kernel | T04 Origin | Authored TileLang Source | Lean Quotation & Proofs | Protocol-1 GPU Batch |
| --- | --- | --- | --- | --- |
| **K5** (`ceil_div`) | `04-deepseek-infer-all2all-fixed.py:78–79` | [k5_ceil_div.py](k5_ceil_div.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | [`tilelang-t04-k5-ceil-div-001`](../../../../experiments/interp_gpu/batches/tilelang-t04-k5-ceil-div-001/README.md) |
| **K7** (`calc_gather_index._kernel`) | `04-deepseek-infer-all2all-fixed.py:299–316` | [k7_gather_index.py](k7_gather_index.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | [`tilelang-t04-k7-gather-index-001`](../../../../experiments/interp_gpu/batches/tilelang-t04-k7-gather-index-001/README.md) |
| **K8** (`_quant_kernel`, repaired) | `04-deepseek-infer-all2all-fixed.py:339–376` | [k8_quant.py](k8_quant.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | pending (Tier-2 GPU batch deferred) |
| **K9** (`_dequant_kernel`) | `04-deepseek-infer-all2all-fixed.py:379–412` | [k9_dequant.py](k9_dequant.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | [`tilelang-t04-k9-dequant-001`](../../../../experiments/interp_gpu/batches/tilelang-t04-k9-dequant-001/README.md) |

- Source correspondence: [check_correspondence.py](check_correspondence.py) (`--self-test` verifies pinned SHA-256 digests, `TL_ENABLE_FAST_MATH: False`, verbatim Python-to-Lean AST equality across all 11 `@tilelang.jit` functions, and 10 single-edit negative mutations; `--typed` runs Lean typed AST round-trip) and [test_correspondence.py](test_correspondence.py).

## Proved Geometries vs GPU Test Geometries

### K5 (`ceil_div_kernel`)
- **Proved (`Correct.lean`, `Check.lean`):**
  - Parametric over all `n ≤ 2^31`, arbitrary `as bs : Fin n → Nat` with `0 < bs i` and `as i + bs i < 2^31`, and every `Nodup` covering CTA schedule (`k5_ceil_div_cta`, `k5_ceil_div_grid`) via `Program.evalExprThread` (pure executable signed int32 layer).
  - Negative control: `k5_ceil_div_neg_off_by_one_disagrees` proves `(a + b) // b` disagrees with `(a + b - 1) // b` whenever `b ∣ a`.
  - Concrete zero-binder witness (`Check.lean`): `N = 4`, `A = [0, 7, 8, 9]`, `B = [4, 4, 4, 4]`, reversed schedule `[3, 2, 1, 0]` (`Out = [0, 2, 2, 3]`, exterior sentinels untouched).
- **GPU batch (`tilelang-t04-k5-ceil-div-001`):**
  - Positive: `N = 256` (`normal`, `a ∈ [0, 200]`, `b ∈ [1, 16]`) and `N = 100` (`boundary`, `a ∈ [0, 512]`, `b ∈ [1, 16]`).
  - Negative control: `ceil_div_neg_off_by_one` on `N = 256` (`normal`).

### K7 (`gather_index_kernel`)
- **Proved (`Correct.lean`, `Check.lean`):**
  - Parametric over all `ntokens, topk, rowStart, rowEnd, outLen` with `0 < ntokens * topk < 2^31`, `0 < topk < 2^31`, `rowStart ≤ rowEnd ≤ ntokens * topk`, `outLen = rowEnd - rowStart`, any host sort permutation `sortedPos : Equiv.Perm (Fin (ntokens * topk))`, and every `Nodup` covering CTA schedule (`k7_gather_index_cta`, `k7_gather_index_grid`) via `Program.execCta` (`Exec.prepare` + `execStmts`).
  - Negative controls: `k7_gather_index_neg_drop_row_start_disagrees` (drops `- ROW_START`) and `k7_gather_index_neg_no_topk_div_disagrees` (drops `// TOPK`).
  - Concrete zero-binder witnesses (`Check.lean`): `witness_k7_gather_index_reversed` and `witness_k7_neg_no_topk_div` use `ntokens = 3, topk = 2, rowStart = 2, rowEnd = 5, outLen = 3` (`GatherIndex = [2, 0, 1]`, exterior sentinels untouched); `witness_k7_neg_drop_row_start` uses a widened buffer `outLen = 5` (`rowEnd ≤ outLen`; in the kernel's own `outLen = rowEnd - rowStart` geometry that control writes out of bounds). `k7GatherIndexSpec_eq_tritonDist` proves definitional equality with Triton-distributed `gatherIndexSpec`.
- **GPU batch (`tilelang-t04-k7-gather-index-001`):**
  - Positive: `ntokens = 32, topk = 4` (`TOTAL = 128, ROW_START = 32, ROW_END = 96, OUT_LEN = 64`) and `ntokens = 25, topk = 4` (`TOTAL = 100, ROW_START = 17, ROW_END = 73, OUT_LEN = 56`).
  - Negative control: `gather_index_neg_no_topk_div` on `ntokens = 32, topk = 4` (memory-safe, deterministic, writes every slot of `GatherIndex`).

### K8 (`quant_kernel`)
- **Proved (`Correct.lean`, `Check.lean`):**
  - Parametric over all `m ≤ gridM`, `m ≤ scaleRows`, `m < 2^31`, `n < 2^31`, `0 < fp8Gsize < 2^31`, `0 < gridM ≤ 2^31`, `0 < numGroups ≤ 2^31` with `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`), arbitrary `inp : Fin m → Fin n → ℝ`, any `RoundingModel R`, and every `Nodup` covering 2-D CTA schedule (`k8_quant_cta`, `k8_quant_cta_oob_row_preserves_global`, `k8_quant_grid`, `k8_quant_grid_triv`) via `Program.execCta` using signed A5.2 `T.copy` (`BF16 -> FP32` fragment) and signed A5.5 `T.clear` / `T.reduce_absmax`.
  - Proves exact `OutScale[row, g] = absmax(group) * (1 / 448)` and `Out[row, g * G + j] = group[j] / scale` for `row < m`, and exact global-memory frame preservation on all guard rows `m ≤ row < scaleRows` and all exterior global addresses.
  - Negative controls: `k8_quant_neg_drop_scale_row_guard_oob_fails` (dropping `if row < M:` on `OutScale` fails with `"element index outside region"` when `scaleRows = m`), `k8_quant_neg_drop_scale_row_guard_clobbers_guard` (overwrites guard sentinel `OutScale[row, g]` with `0` when `m ≤ row < gridM ≤ scaleRows`, mirroring T04's unrepaired `scale_mask`), and `k8_quant_neg_no_fp8_max_inv_disagrees` (omitting `* (1 / 448)` disagrees on both `OutScale` and `Out` on any nonzero group).
  - Concrete zero-binder witnesses (`Check.lean`): `M = 2, N = 4, FP8_GSIZE = 2, NUM_GROUPS = 2, GRID_M = 3, SCALE_ROWS = 3`, reversed 2-D schedule (`OutScale = [[1, 1/2], [1, 2]]`, `Out = [[224, -448, 224, 448], [-448, 0, 112, -448]]`, guard sentinels `OutScale[4] = 77`, `OutScale[5] = 88`, `Out[8] = 99`, `Other[0] = 42` untouched), plus negative-control witnesses (`witness_k8_neg_drop_scale_row_guard_oob`, `witness_k8_neg_drop_scale_row_guard_clobber`, `witness_k8_neg_no_fp8_max_inv`).
- **GPU batch:** Pending (no GPU batch requested yet; Tier-2 GPU work deferred).

### K9 (`dequant_kernel`)
- **Proved (`Correct.lean`, `Check.lean`):**
  - Parametric over all `m ≤ 2^31`, `n < 2^31`, `0 < fp8Gsize < 2^31`, `numGroups` with `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`, matching Tutorial 04's non-partial-tail regime), arbitrary `inp : Fin m → Fin n → ℝ`, `scales : Fin m → Fin numGroups → ℝ`, any `RoundingModel R`, and every `Nodup` covering 2-D CTA schedule (`k9_dequant_cta`, `k9_dequant_grid`) via `Program.evalFloatThread R`.
  - Negative controls: `k9_dequant_neg_wrong_group_disagrees` (reads `Scales[m, 0]`) and `k9_dequant_neg_no_scale_disagrees` (drops `* scale`).
  - Concrete zero-binder witness (`Check.lean`): `M = 2, N = 4, FP8_GSIZE = 2, NUM_GROUPS = 2`, reversed 2-D schedule (`Out = [[1, -2, 18, 24], [2, 10, -0.5, 1]]`, exterior sentinels untouched).
- **GPU batch (`tilelang-t04-k9-dequant-001`):**
  - Positive: `M = 16, N = 256, FP8_GSIZE = 128, NUM_GROUPS = 2` (`normal`), `M = 8, N = 512, FP8_GSIZE = 128, NUM_GROUPS = 4` (`multi_group`), and Rule 10.6 `t04_fp8_matched` (`M = 8, N = 512, FP8_GSIZE = 128, NUM_GROUPS = 4`, reusing `t04-fp8-001` `t04_fp8/fixed/normal`'s exact `token_codes` input and judged bit-for-bit against `t04-fp8-001`'s offline model).
  - Negative controls: `dequant_neg_wrong_group` and `dequant_neg_no_scale` on `M = 16, N = 256, FP8_GSIZE = 128, NUM_GROUPS = 2`.

## Honest Limitations

1. **Project-authored single-GPU ports:** No upstream TileLang counterparts exist at `35850c06875b`; these ports mirror the four local helpers in repaired Triton-distributed Tutorial 04 ([04-deepseek-infer-all2all-fixed.py](../../../dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py), where K5 `:78`, K7 `:299–316`, and K9 `:379–412` are textually identical to `04-deepseek-infer-all2all.py` `:78`, `:296–313`, `:375–408`, and K8 `:339–376` adds the `off_m[:, None] < m` row bound to `scale_mask`).
2. **K5 & K7 integer arithmetic:** Proved over exact signed 32-bit integers under explicit non-overflow bounds (`a + b < 2^31`, `ntokens * topk < 2^31`). No floating-point claim.
3. **K7 nested `if` encoding:** Because `and` in `if` conditions is a TileScale-only syntax operator in `VeriTile.TileLang`, `s >= ROW_START and s < ROW_END` is written as semantically equivalent nested `if s >= ROW_START: if s < ROW_END:`.
4. **K8 & K9 exact reals / FP8 boundary:** FP8 (`float8_e4m3fn`) is outside the six admitted TileLang DSL tensor dtypes and `scripts/interp/gen_inputs.py`. K8 takes BF16 `Input`, writes FP32 `OutScale`, and writes pre-FP8-cast FP32 quantized values to `Out`; K9 takes unpacked FP32 `Input` and writes BF16 `Out`. Proofs hold in exact reals (`ℝ`) with abstract cast/store rounding `RoundingModel`; no IEEE-754/BF16/FP8 E4M3 rounding, clamping, subnormal, bit-decoding, or all-zero-group `0 / 0` NaN claim is made here (in Lean's exact reals `0 / 0 = 0`, whereas hardware produces NaN).
5. **No GPU run attached yet:** The K5, K7, and K9 Protocol-1 GPU batches are verified offline via unit tests and `runner.py --check`; live GPU execution and a K8 GPU batch await dispatch after Tier-1 work lands.
6. **All theorems audited:** Every public theorem in `Kernels.lean`, `Correct.lean`, and `Check.lean` passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions: none`.

## Complete Deviation List vs Repaired Tutorial 04 (`04-deepseek-infer-all2all-fixed.py`)

- **K5 (`ceil_div`):** Tutorial `ceil_div` (`:78`) is an inlined scalar `@triton.jit` helper called on loop bounds (`:198`, `:223`); this port is a standalone elementwise `int32` kernel over 1-D arrays. TileLang `//` is floor division while Triton integer `//` rounds toward zero — they agree only on the proved domain (`a ≥ 0`, `b > 0`, `a + b < 2^31`). Rule 10.6 gap: K5 has no Triton-distributed GPU batch, so standalone Torch comparison is used.
- **K7 (`calc_gather_index._kernel`):** Tutorial K7 (`:299–316`) runs `BLOCK_SIZE = 1024` lanes per program with mask `offset < ntokens * topk` and `other=-1`, on a 2-D `scatter_index` and a host-zeroed `gather_index` (`torch.zeros`). This port runs one single-thread CTA per offset with no lane mask on a flattened 1-D `ScatterIndex`, allocates `T.empty` output (relying on the permutation premise to write every cell), binds `TOPK`, `ROW_START`, `ROW_END` as compile-time parameters, and encodes `s >= ROW_START and s < ROW_END` as nested `if` statements. `k7_gather_index_neg_drop_row_start_disagrees` assumes a widened output buffer (`rowEnd ≤ outLen`, witness `outLen = 5`); the GPU control `gather_index_neg_no_topk_div` stays in-geometry and memory-safe. Rule 10.6 gap: K7 is internal to `t04-fp8-001`'s pipeline without a standalone sliced output tensor, so standalone Torch comparison is used (and `k7GatherIndexSpec_eq_tritonDist` proves spec identity).
- **K8 (`_quant_kernel`, repaired):** Tutorial K8 (`:339–376`) uses a `BM = 16` row tile, `UNROLL_FACTOR = 4` `tl.static_range` loop, reshapes, and `tl.float8e4nv` output cast, and computes `NUM_GROUPS = N // FP8_GSIZE` (floor) with column masks on partial tails when `N % FP8_GSIZE != 0`. This port runs one CTA per `(row, g)` group on a `(GRID_M, NUM_GROUPS)` grid (`M <= GRID_M`, `M <= SCALE_ROWS`, `threads=128`), uses `T.clear`, `if row < M: T.copy(...)` (`BF16 -> FP32` fragment), `T.reduce_absmax`, `scale = absmax_frag[0] * (1.0 / 448.0)`, guarded `T.Parallel(FP8_GSIZE)` FP32 `Out` stores, and guarded `OutScale[row, g] = scale` store. It matches Tutorial 04 **only when `FP8_GSIZE ∣ N` (`numGroups * fp8Gsize = n`)**, in exact reals without FP8 E4M3 rounding/clamping or all-zero-group `0 / 0` NaN modeling.
- **K9 (`_dequant_kernel`):** Tutorial K9 (`:379–412`) uses a `BM = 16` row tile, `UNROLL_FACTOR = 4` `tl.static_range` loop, reshapes, and row mask `off_m < m`, and computes `NUM_GROUPS = N // FP8_GSIZE` (floor) with `scale_mask` loading `0` on partial tail columns when `N % FP8_GSIZE != 0`. This port uses one single-thread CTA per element on an exact `(M, N)` grid, takes `NUM_GROUPS` as a free kernel parameter, takes unpacked FP32 `Input` instead of `float8_e4m3fn`, and matches Tutorial 04 **only when `FP8_GSIZE ∣ N` (`numGroups * fp8Gsize = n`)** — enforced directly in `k9_dequant_cta` and `k9_dequant_grid`. Rule 10.6: `tilelang-t04-k9-dequant-001` includes `t04_fp8_matched` reusing `t04-fp8-001`'s exact `token_codes` input and offline BF16 model.
