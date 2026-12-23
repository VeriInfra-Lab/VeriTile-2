# TileLang Single-GPU Ports for Tutorial 04 Local Kernels K5, K7, and K9 (`#2587`, Part 3B)

**Status:** UNSIGNED (`no-run`, GPU batches pending). Project-authored single-GPU TileLang ports mirroring the three event-free local kernels of [04-deepseek-infer-all2all.py](../../../dist/tutorials/T04/04-deepseek-infer-all2all.py) (lines 78–79, 296–313, 375–408). There is no upstream TileLang counterpart at pinned `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.

## Scope and Deliverables

| Kernel | T04 Origin | Authored TileLang Source | Lean Quotation & Proofs | Protocol-1 GPU Batch |
| --- | --- | --- | --- | --- |
| **K5** (`ceil_div`) | `04-deepseek-infer-all2all.py:78–79` | [k5_ceil_div.py](k5_ceil_div.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | [`tilelang-t04-k5-ceil-div-001`](../../../../experiments/interp_gpu/batches/tilelang-t04-k5-ceil-div-001/README.md) |
| **K7** (`calc_gather_index._kernel`) | `04-deepseek-infer-all2all.py:296–313` | [k7_gather_index.py](k7_gather_index.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | [`tilelang-t04-k7-gather-index-001`](../../../../experiments/interp_gpu/batches/tilelang-t04-k7-gather-index-001/README.md) |
| **K9** (`_dequant_kernel`) | `04-deepseek-infer-all2all.py:375–408` | [k9_dequant.py](k9_dequant.py) | [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), [Check.lean](Check.lean) | [`tilelang-t04-k9-dequant-001`](../../../../experiments/interp_gpu/batches/tilelang-t04-k9-dequant-001/README.md) |

- Source correspondence: [check_correspondence.py](check_correspondence.py) (`--self-test` verifies pinned SHA-256 digests, `TL_ENABLE_FAST_MATH: False`, verbatim Python-to-Lean AST equality across all 8 `@tilelang.jit` functions, and 7 single-edit negative mutations; `--typed` runs Lean typed AST round-trip) and [test_correspondence.py](test_correspondence.py).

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
  - Concrete zero-binder witness (`Check.lean`): `ntokens = 3`, `topk = 2`, `rowStart = 2`, `rowEnd = 5`, `outLen = 3`, reversed schedule (`GatherIndex = [2, 0, 1]`, exterior sentinels untouched).
- **GPU batch (`tilelang-t04-k7-gather-index-001`):**
  - Positive: `ntokens = 32, topk = 4` (`TOTAL = 128, ROW_START = 32, ROW_END = 96, OUT_LEN = 64`) and `ntokens = 25, topk = 4` (`TOTAL = 100, ROW_START = 17, ROW_END = 73, OUT_LEN = 56`).
  - Negative control: `gather_index_neg_no_topk_div` on `ntokens = 32, topk = 4` (memory-safe, deterministic, writes every slot of `GatherIndex`).

### K9 (`dequant_kernel`)
- **Proved (`Correct.lean`, `Check.lean`):**
  - Parametric over all `m ≤ 2^31`, `n < 2^31`, `0 < fp8Gsize < 2^31`, `numGroups` with `∀ col : Fin n, col / fp8Gsize < numGroups`, arbitrary `inp : Fin m → Fin n → ℝ`, `scales : Fin m → Fin numGroups → ℝ`, any `RoundingModel R`, and every `Nodup` covering 2-D CTA schedule (`k9_dequant_cta`, `k9_dequant_grid`) via `Program.evalFloatThread R`.
  - Negative controls: `k9_dequant_neg_wrong_group_disagrees` (reads `Scales[m, 0]`) and `k9_dequant_neg_no_scale_disagrees` (drops `* scale`).
  - Concrete zero-binder witness (`Check.lean`): `M = 2, N = 4, FP8_GSIZE = 2, NUM_GROUPS = 2`, reversed 2-D schedule (`Out = [[1, -2, 18, 24], [2, 10, -0.5, 1]]`, exterior sentinels untouched).
- **GPU batch (`tilelang-t04-k9-dequant-001`):**
  - Positive: `M = 16, N = 256, FP8_GSIZE = 128, NUM_GROUPS = 2` (`normal`) and `M = 8, N = 512, FP8_GSIZE = 128, NUM_GROUPS = 4` (`multi_group`).
  - Negative controls: `dequant_neg_wrong_group` and `dequant_neg_no_scale` on `M = 16, N = 256, FP8_GSIZE = 128, NUM_GROUPS = 2`.

## Honest Limitations

1. **Project-authored single-GPU ports:** No upstream TileLang counterparts exist at `35850c06875b`; these ports mirror the three local helpers in Triton-distributed Tutorial 04 (`04-deepseek-infer-all2all.py`).
2. **K5 & K7 integer arithmetic:** Proved over exact signed 32-bit integers under explicit non-overflow bounds (`a + b < 2^31`, `ntokens * topk < 2^31`). No floating-point claim.
3. **K7 nested `if` encoding:** Because `and` in `if` conditions is a TileScale-only syntax operator in `VeriTile.TileLang`, `s >= ROW_START and s < ROW_END` is written as semantically equivalent nested `if s >= ROW_START: if s < ROW_END:`.
4. **K9 exact reals / FP8 boundary:** FP8 (`float8_e4m3fn`) is outside the six admitted TileLang DSL tensor dtypes and `scripts/interp/gen_inputs.py`; `Input` carries unpacked FP32 values (`group.to(tl.float32)`) and `Out` is BF16 (`T.bfloat16`). Proofs hold in exact reals (`ℝ`) with abstract store rounding `RoundingModel`; no IEEE-754/BF16 rounding bound or FP8 bit-decoding claim is made here.
5. **No GPU run attached yet:** All three Protocol-1 GPU batches are verified offline via unit tests and `runner.py --check`; live GPU execution awaits `[gpu]` ticket dispatch after merge.
6. **All theorems audited:** Every public theorem in `Kernels.lean`, `Correct.lean`, and `Check.lean` passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions: none`.
