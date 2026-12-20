# NanoGPT Linear Backward in TileLang (K-N.8, #205)

## Summary

Project-authored TileLang backward kernels for nanoGPT `nn.Linear` (`Y = X @ W^T + bias`, weight layout `W : [N, K]`, matching the shared specification `bench/nanogpt/linear/Spec.lean` and forward lane K-N.7 / #204), with **AST-driven** parametric real-semantics correctness proofs, A5.8 pipelining erasure, adjoint/derivative identities, closed multi-tile concrete witnesses, and wrong-transpose negative controls.

Status: **UNSIGNED** (benchmark/proof artifact; no signed core files modified).

## Kernels (`kernels.py` & `Kernels.lean`)

All four `@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})` kernels in `kernels.py` are quoted verbatim in `Kernels.lean` (`tilelang { ... }`) and verified for exact CPython AST equality and elaborated Lean `Program` round-trip equality:

1. **`linear_bwd_dx`** (`dxTemplate` / `dxKernel`): `dX = dY @ W` (`[M, N] @ [N, K] -> [M, K]`).
   - Pipelined `ss` tiled GEMM (`T.Pipelined(T.ceildiv(N, block_N), num_stages=num_stages)`, `A_shared`, `B_shared`, `C_local` in `T.float32`, `T.gemm(A_shared, B_shared, C_local)` with `transpose_A=False`, `transpose_B=False`).
2. **`linear_bwd_dw`** (`dwTemplate` / `dwKernel`): `dW = dY^T @ X` (`[N, M] @ [M, K] -> [N, K]`).
   - Pipelined `ss` tiled GEMM (`T.Pipelined(T.ceildiv(M, block_M), num_stages=num_stages)`, `T.gemm(A_shared, B_shared, C_local, transpose_A=True)`). Uses `ss` operands because `supportConservative` rejects `rs` (`fragment × shared`) with `transpose_A=True`.
3. **`linear_bwd_db`** (`dbTemplate` / `dbKernel`): `dB[o] = ∑_r dY[r, o]` (`[M, N] -> [N]`).
   - Tiled column reduction (`T.clear(db_local)`, `T.Serial(T.ceildiv(M, block_M))`, `T.copy` into `dY_shared`, `T.reduce_sum(dY_shared, db_local, dim=0, clear=False)`, epilogue `T.copy(db_local, dB[...])`).
4. **`linear_bwd_dx_wrong_trans`** (`dxWrongTransTemplate` / `dxWrongTransKernel`): required negative control kernel identical to `linear_bwd_dx` except flipping `transpose_B=True` on `T.gemm`.

Parametric theorems in `Kernels.lean` prove `Program.bind` specialization, `fastMath = some false`, `Program.accepted = true`, `Program.loops` / `erasePipelining`, `Program.tileOps`, and `Program.allocations` for all `(M, N, K, block_M, block_N, block_K, num_stages)` and all storage dtypes `{fp16, bf16, fp32}`.

## AST-Driven Correspondence (`Correspondence.lean`)

There is zero manual-comparison gap between the quoted `Program` AST and the verified contract execution:

- `compileGemmProgram` and `compileReduceProgram` deterministically inspect the quoted `Program` AST (`fastMath = some false`, `T.Kernel` grid/binders, `T.alloc_shared` / `T.alloc_fragment` shapes & dtypes, `T.clear`, `T.Pipelined` / `T.Serial` loop header and `num_stages`, `T.copy` buffer names and slice expressions, `T.gemm` `transpose_A` / `transpose_B` flags, `T.reduce_sum` `dim` and `clear` flags, and epilogue `T.copy`).
- `runGemmProgramCta` / `runGemmProgramGrid` and `runReduceProgramCta` / `runReduceProgramGrid` are bench-local executors that serialise the CTA grid (`Nodup` list order) and serialise each CTA's `T.Pipelined` loop (no async copy overlap; 128 threads folded into tile contracts), executing the compiled plan directly through signed A5 contracts (`clearContract`, `copyContract R`, `gemmContract supportConservative`, `reduceContract .sum`) and unsigned `#102` `EraseGemm` (`runPipelinedKernel`, `runSerialKernel`, `pipelinedGemmKernel_eq_serialGemmKernel`) and `LoopForm.erasePipelining`, as in the merged forward (only `runSteps_eq_of_perm` / `pipelineSteps_eq_serial` underneath are signed).
- `compile_dxKernel_eq`, `compile_dwKernel_eq`, `compile_dbKernel_eq`, `compile_dxWrongTransKernel_eq`, `compile_dwNoTransKernel_eq`, `compile_dbClearTrueKernel_eq`, and `compile_dxWrongTrans_ne_dx` bind every proof directly to the quoted ASTs.

## Main Theorems (`Correct.lean`)

- **Pipelining erasure (unsigned `#102` `EraseGemm` and `LoopForm.erasePipelining`, as in the merged forward):** `dx_cta_pipelined_eq_serial`, `dw_cta_pipelined_eq_serial` for all `numStages : Nat`.
- **Per-CTA and whole-grid correctness (arbitrary `Nodup` covering CTA schedule + full global frame preservation):**
  - `linear_bwd_dx_cta_correct`, `linear_bwd_dx_grid`, `linear_bwd_dx_grid_canonical` against `Spec.gradX`.
  - `linear_bwd_dw_cta_correct`, `linear_bwd_dw_grid`, `linear_bwd_dw_grid_canonical` against `Spec.gradW`.
  - `linear_bwd_db_cta_correct`, `linear_bwd_db_grid`, `linear_bwd_db_grid_canonical` against `Spec.gradB`.
- **Adjoint & derivative identities (`Spec.forward` ↔ `Spec.gradX` / `gradW` / `gradB`):**
  - `gradX_adjoint`, `forward_hasDerivAt_x`, `gradW_adjoint`, `forward_hasDerivAt_w`, `gradB_adjoint`, `forward_hasDerivAt_bias`.
- **Negative controls (all AST-driven):**
  - `negative_dx_wrong_trans_cta_disagrees` (square tiles: `transpose_B=True` silently computes wrong dot products disagreeing with `Spec.gradX`).
  - `negative_dx_wrong_trans_nonsquare_fails` (non-square tiles `blockN ≠ blockK`: `runGemmProgramCta = none` via `gemmDims? = none`).
  - `negative_dw_no_trans_nonsquare_fails` (live AST mutation dropping `transpose_A=True` from `dwKernel`: `runGemmProgramCta = none` when `blockM ≠ blockN`).
  - `negative_db_clear_true_disagrees` (live AST mutation `clear=True` on `T.reduce_sum`: retains only the last `M`-tile and disagrees with `Spec.gradB`).
  - `negative_dw_rs_transA_rejected` (`supportConservative` rejects `rs` with `transpose_A=true`).
  - `negative_fastMath_gemm_fails`, `negative_fastMath_reduce_fails` (`TL_ENABLE_FAST_MATH: True` rejected).

## Closed Public Client (`Check.lean`)

Public-only imports, kernel-checked proofs only (no private-access escape hatches, unproven holes, custom axioms, or unverified evaluation), and zero `#guard`-only region-name premises. All 9 closed concrete witnesses (4×4×4 multi-CTA reversed-schedule `dX`/`dW`/`dB`, square-tile wrong-transpose `14 ≠ -1`, non-square wrong-transpose `none`, `dwNoTrans` `none`, `dbClearTrue` `1 ≠ 4`, `rs` `transpose_A=true` rejected, and AST-correspondence/fast-math rejection) pass `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`) and `#print_trust_assumptions: none`.

## Honest Claim Boundaries

- **Arithmetic model:** Exact real-valued arithmetic with storage rounding abstracted via `RoundingModel R` (concrete witnesses use `RoundingModel.triv`). No IEEE-754 finite-precision rounding error bound or NaN/Inf/subnormal behavior is claimed.
- **Provenance & runtime:** Project-authored TileLang kernels (not an upstream TileLang example). On the CPU host, correspondence is verified by CPython AST equality, elaborated Lean `Program` round-trip, live `compileGemmProgram`/`compileReduceProgram` inspection, and live RED mutation testing. On the GPU host (DL-74 / `#2276`, structural check only, with no ledger row change), [`#2371`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2371#issuecomment-7880307679) (`tilelang-tir-002`, `gpu-results` [`cfc083756`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/cfc083756294612ef4c4302ec444a58b06c3fff9/results/tilelang-tir-002) at request commit `c195008fd8e71f34cdd78a41799f289c05064163`) verified `3/3` structural `frontend.get_tir`/pre-`LowerTileOp` correspondence for `linear_dx`, `linear_dw`, and `linear_db`.
- **Divisibility:** Whole-grid correctness assumes tile-divisible dimensions `(gridM * blockM, gridN * blockN, gridK * blockK)`.
