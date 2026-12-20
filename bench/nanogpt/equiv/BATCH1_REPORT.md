# nanoGPT Batch-1 Triton ≡ TileLang Cross-Frontend Equivalence Report (`#222`)

- **Issue:** VeriInfra-Lab/VeriTile-2 `#222` (`[K-N.25] Triton ≡ TileLang consistency, batch 1`) + Coordinator Refill `7875211818`
- **Claim class:** **`proved on an abstract model`** (**UNSIGNED**)
- **Equivalence relation:** Frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` (`original ≡[R] candidate` at `R = RoundingModel.triv`) through the shared `AlgKernel` base (`VeriTile.Equiv.CrossFrontend`)
- **Arithmetic & floating-point boundary:** Exact real arithmetic (`RoundingModel.triv`) only; **zero new floating-point rule** introduced. IEEE-754 floating-point error bounds and non-trivial rounding models are tracked separately in `#1677`–`#1691`.
- **Hardware execution:** **No GPU run.** All proofs are Lean 4 kernel-checked over the repository's abstract semantics (`BlockState`, `DistState`, `execR`, and bench-local TileLang/Triton executors).
- **Status:** **UNSIGNED** (bench-local cross-frontend equivalence; not part of the frozen signed base `VeriTile/`).

---

## 1. Architecture: Direct AST Evaluation vs Compiled Plan Model (`7875211818` / `#2328` / `#2338` Pattern)

Following the `#2328` / `#2338` execution-mechanism disclosure rule, `Batch1` explicitly separates its TileLang `FrontendSemantics` into two groups (with **zero `if p = expected` tag dispatch** and **zero hand-copied expected values** in either group):

1. **Direct evaluation of the quoted `Program` AST:**
   - **Embedding forward:** `parseEmbFwdDims` checks shape metadata while leaving the kernel body free, then executes `Program.evalFloatThread` per thread.
   - **Embedding backward:** `Expr.step` and `evalAtomicAddStmt` step directly over the parsed body under arbitrary CTA schedules.
   - **LayerNorm forward, backwardX, and backwardAffine:** directly executes landed `LayerNorm.Tile.execTileLangCta R p`.
   - **GELU forward/backward and Residual single/grid:** directly executes `Program.evalFloatThread`.
2. **Compiled plan model (compile-then-run over signed A5 contracts):**
   - **Linear forward:** bench-local `compileForwardProgram` (`Batch1/Linear.lean`) structurally checks every statement and reduces the quoted program to a plan (dims, dtype, `hasBias`, `numStages`, `transA`/`transB`/`clearAccum`); `runCompiledForwardCta` then executes the A5 contract model `Forward.runLinearCtaPipelined` (with unsigned `#102` pipelining erasure).
   - **Linear backward (`dX`, `dW`, `dB`):** uses landed `Backward.compileGemmProgram`/`runGemmProgramGrid` and `Backward.compileReduceProgram`/`runReduceProgramGrid` in the same compile-then-run style (with unsigned `#102` pipelining erasure on `dX`/`dW`), backed by committed compiled-model controls (`neg_linear_forward_untransposed_w_not_crossFrontend`, `neg_linear_bwd_{dx_wrong_trans,dw_no_trans,db_clear_true}_not_crossFrontend`).

Mutating a store, op, transpose flag, or loop inside any landed TileLang kernel breaks `lake build NanoGPTEquivBatch1`.

To keep `Projection.adequate` true for **every** `RoundingModel R` without introducing any new floating-point axiom or rule, TileLang `AlgKernel` lowerings include explicit representability guards (`guardConstExact`, `guardVecExact`, `guardIntRangeStmt`) and output rounding (`roundVia`) that match each landed TileLang theorem's exact rounding hypotheses and become vacuously exact at `R = RoundingModel.triv`.

Zero edits were made to any file under `bench/nanogpt/{embedding,layernorm,linear,gelu,residual}/`, `VeriTile/`, `bench/dist/`, `bench/tilelang/`, or `documents/dist/Frozen*`.

---

## 2. Bench-Local Executors & Serialisations Used

| Family | Triton Side (Landed) | TileLang Side (Landed / Stacked) | Notes / Unsigned Infrastructure |
|---|---|---|---|
| **1. Embedding** (`Batch1/Embedding.lean`) | Forward: `Embedding.fwd` via grid `exec` (`runTritonEmbFwdGrid`, `forward_correct`). Backward: `Embedding.bwd` via `Kernel.AtomicTraceStatefulList` (`tritonEmbBwdAllEvents`, `applyTritonEmbBwdTrace`, `backward_trace`). | Forward: `Embedding.Tile.forwardKernel` parsed by `parseEmbFwdDims`, run via `Embedding.Tile.execTileLangCta` (`forward_cta`). Backward: `Embedding.Tile.backwardKernel` parsed by `parseEmbBwdDims`, run via `Embedding.Tile.backwardLaunch` (`Run`, `backward_launch_sound`). | Both forward and backward are proved in full; `embedding_backward_schedule_equiv` additionally proves schedule independence across arbitrary CTA interleavings. |
| **2. LayerNorm** (`Batch1/LayerNorm.lean`) | Single-row `Source._forward` (nobias & bias), single-row `Source._backward_x`, single-column `Source._backward_affine` (nobias & bias) via `exec` (`forwardStats_exec`, `forward_exec`, `backwardX_exec`, `AffineExec.backward_affine_exec`) projected onto written row/column (`projectLNFwdTriton`, `projectLNBwdXTriton`, `projectLNBwdAffTriton`). | `LayerNorm.Tile.{forwardKernel, backwardXKernel, backwardAffineKernel}` parsed by `parseLN{Fwd,BwdX,BwdAff}Dims`, run directly via `LayerNorm.Tile.execTileLangCta` (`forward_cta`, `backwardX_cta`, `backwardAffine_cta`). | Single-row (`s.pids 0 < m`) / single-column (`s.pids 0 < n`) CTA equivalence; backward requires saved stats to match forward stats (`rowStatsMatch` / `allRowStatsMatch`), matching both landed frontends. |
| **3. Linear** (`Batch1/Linear.lean`) | `Linear.Triton.Kernel.{forward, gradX, gradW, gradB}` via 2D/1D grid `exec` (`runTriton2DGrid`, `runTriton1DGrid`, `forward_writes`, `gradX_writes`, `gradW_writes`, `gradB_writes`). | Forward (`#204`): `Forward.forwardKernel` (nobias & bias, `fp16`/`bf16`/`fp32`, all `numStages`) parsed by `compileForwardProgram`, run via `runCompiledForwardCta` / `Forward.runLinearCtaPipelined` (`linear_forward_grid_canonical`). Backward (`#205` / `#2314`): `Backward.{dxKernel, dwKernel, dbKernel}` run directly via `Backward.{compileGemmProgram, runGemmProgramGrid, compileReduceProgram, runReduceProgramGrid}` (`linear_bwd_{dx,dw,db}_grid_canonical`). | **Unsigned `#102` pipelining note:** Linear TileLang `T.Pipelined` loops (`Forward` and `Backward` `dX`/`dW`) use **unsigned `#102` `EraseGemm` / `LoopForm.erasePipelining`** — this is **NOT** signed A5.8. |
| **4. GELU** (`Batch1/GELU.lean`) | `GELU.Source.{gelu_forward, gelu_backward}` directly through `VeriTile.Equiv.CrossFrontend.tritonFrontend` / `tritonProjection`. | `GELU.Tile.{forwardBound, backwardBound}` parsed by `parseGelu{Fwd,Bwd}Dims`, run directly via `GELU.Tile.execTileLangCta` (`forward_cta`, `backward_cta`). | Single-element CTA (`s.pids 0 < n`), exact-real `tanh` approximation matching both frontends. |
| **5. Residual** (`Batch1/Residual.lean`) | Single-CTA: `Residual.residualKernel` directly through `tritonFrontend` / `tritonProjection`. Whole-grid: `runTritonResidualGrid` + ordinary launch / dropout-at-`p = 0` link (`residual_grid_agrees_with_ordinary_launch`). | `Residual.Tile.residualAddKernel` parsed by `parseResidualDims`, run directly via `Residual.Tile.execTileLangCta` (`residual_add_cta`, `residual_add_grid`, `residual_add_dropout_zero_grid`). | Covers both single-CTA and whole-grid equivalence plus dropout-at-`p = 0` agreement. |

---

## 3. Headline Theorem Inventory (All `#axiomsClean` & `#print_trust_assumptions: none`)

### Family 1: Embedding (`bench/nanogpt/equiv/Batch1/Embedding.lean`)
1. `embedding_forward_crossFrontend_equiv`
2. `embedding_backward_crossFrontend_equiv`
3. `embedding_backward_schedule_equiv`

### Family 2: LayerNorm (`bench/nanogpt/equiv/Batch1/LayerNorm.lean`)
4. `layernorm_forward_crossFrontend_equiv` (parameterized by `hasBias : Bool`, covers both nobias and bias)
5. `layernorm_backwardX_crossFrontend_equiv`
6. `layernorm_backwardAffine_crossFrontend_equiv` (parameterized by `hasBias : Bool`, covers both nobias and bias)

### Family 3: Linear (`bench/nanogpt/equiv/Batch1/Linear.lean`)
7. `linear_forward_crossFrontend_equiv` (all `d : Forward.LinearDType`, all `numStages`, both `hasBias ∈ {false, true}`)
8. `linear_bwd_dx_crossFrontend_equiv` (all `d : Backward.LinearDType`, all `numStages`)
9. `linear_bwd_dw_crossFrontend_equiv` (all `d : Backward.LinearDType`, all `numStages`)
10. `linear_bwd_db_crossFrontend_equiv` (all `d : Backward.LinearDType`)

### Family 4: GELU (`bench/nanogpt/equiv/Batch1/GELU.lean`)
11. `gelu_forward_crossFrontend_equiv`
12. `gelu_backward_crossFrontend_equiv`

### Family 5: Residual (`bench/nanogpt/equiv/Batch1/Residual.lean`)
13. `residual_single_crossFrontend_equiv`
14. `residual_grid_crossFrontend_equiv`
15. `residual_grid_agrees_with_ordinary_launch` (links whole-grid residual to landed ordinary launch & dropout-at-`p = 0`)

---

## 4. Discriminating Negative Controls (`∀ P₂`, Paired with Passing Positive on the Exact Same `negInit*`)

Every universal (`∀ P₂ : Projection ...`) negative control is verified in `bench/nanogpt/equiv/Batch1Check.lean` alongside a **passing positive `CrossFrontendEquiv` witness on the exact same start state (`negInit*`)**:

| # | Family | Shared Start State | Passing Positive Witness (`Batch1Check.lean`) | Universal `∀ P₂` Negative Refutation (`Batch1Check.lean`) | Mutated TileLang Bug |
|---|---|---|---|---|---|
| 1 | Residual | `negInitResidual` | `witness_residual_single_pos` (`residualAddKernel 4`) | `witness_residual_single_neg` (`neg_residual_single_sub_not_crossFrontend`) | `residualSubKernel 4` (`X - Y` instead of `X + Y`) |
| 2 | GELU bwd | `negInitGeluBwd` | `witness_gelu_backward_pos` (`backwardBound 2`) | `witness_gelu_backward_neg` (`neg_gelu_backward_drop_density_not_crossFrontend`) | `backwardDropDensityBound 2` (omits `x * sech²` density term) |
| 3 | Embedding fwd | `negInitEmbFwd` | `witness_embedding_forward_pos` (`forwardKernel 1 1 2 1`) | `witness_embedding_forward_neg` (`neg_embedding_forward_no_pos_not_crossFrontend`) | `noPosForwardKernel 1 1 2 1` (drops positional embedding `Wpe`) |
| 4 | Embedding bwd | `negInitEmbBwd` | `witness_embedding_backward_pos` (`backwardKernel 2 2 2 1`) | `witness_embedding_backward_neg` (`neg_embedding_backward_store_scatter_not_crossFrontend`) | `storeScatterBackwardKernel 2 2 2 1` (plain store loses repeated-ID updates) |
| 5 | LayerNorm fwd | `negInitLn` | `witness_layernorm_forward_bias_pos` (`forwardKernel 1 2 true`) | `witness_layernorm_forward_neg` (`neg_layernorm_forward_nobias_vs_bias_not_crossFrontend`) | `forwardKernel 1 2 false` vs biased Triton forward (`b[0] = 3 ≠ 0`) |
| 6 | LayerNorm bwdAff | `negInitLn` | `witness_layernorm_backwardAffine_bias_pos` (`backwardAffineKernel 1 2 true`) | `witness_layernorm_backwardAffine_neg` (`neg_layernorm_backwardAffine_nobias_vs_bias_not_crossFrontend`) | `backwardAffineKernel 1 2 false` vs biased Triton backwardAffine (`dbOut[0]`) |
| 7 | Linear fwd | `negInitLinear` | `witness_linear_forward_nobias_pos` (`forwardKernel 1 1 2 1 1 2 0 .fp16 false`) | `witness_linear_forward_neg` (`neg_linear_forward_untransposed_w_not_crossFrontend`) | `forwardNoTransWKernel 1 1 2 1 1 2 0 .fp16` (drops `transpose_B = True`) |
| 8 | Linear bwd `dX` | `negInitLinear` | `witness_linear_bwd_dx_pos` (`dxKernel 1 2 2 1 2 2 0 .fp16`) | `witness_linear_bwd_dx_neg` (`neg_linear_bwd_dx_wrong_trans_not_crossFrontend`) | `dxWrongTransKernel 1 2 2 1 2 2 0 .fp16` (flips `transpose_B = True`, `11 ≠ 17`) |
| 9 | Linear bwd `dW` | `negInitLinear` | `witness_linear_bwd_dw_pos` (`dwKernel 2 1 1 2 1 1 0 .fp16`) | `witness_linear_bwd_dw_neg` (`neg_linear_bwd_dw_no_trans_not_crossFrontend`) | `dwNoTransKernel 2 1 1 2 1 1 0 .fp16` (drops `transpose_A = True` on `2 ≠ 1` tiles) |
| 10 | Linear bwd `dB` | `negInitLinear` | `witness_linear_bwd_db_pos` (`dbKernel 2 1 1 1 .fp16`) | `witness_linear_bwd_db_neg` (`neg_linear_bwd_db_clear_true_not_crossFrontend`) | `dbClearTrueKernel 2 1 1 1 .fp16` (`clear = True` overwrites row 0) |

Concrete numerical readback witnesses (`witness_residual_readback`: `Out[0] = 8`; `witness_linear_forward_readback`: `y[0] = 7`) are also proved in `Batch1Check.lean`.

---

## 5. Verification & Trust Audit Summary

- **Closed public client (`Batch1Check.lean`):** `0` `open private`, `0` `native_decide`, `0` `sorry`, all 28 witnesses `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`), all 15 headline theorems verified with `#guard_msgs in #print_trust_assumptions` = `none`.
- **Two-sided RED mutation verification:** Verified live against `lake build NanoGPTEquivBatch1` (both landed TileLang AST mutation and `Batch1Check.lean` readback witness mutation fail compilation, and clean rebuild passes after restoring).
- **Library target:** `NanoGPTEquivBatch1` registered append-only in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh` (completely disjoint from `#223`'s `Batch2*`).
