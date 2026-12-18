# V3.4 (`#252`): TileLang GEMM across Block Sizes and `num_stages`

## Goal

Prove one parametric equivalence theorem: **any two admitted configurations of the TileLang GEMM
are equivalent**, quantifying over problem dimensions `(M, N, K)`, arbitrary positive block
sizes `(blockM, blockN, blockK)` dividing `(M, N, K)`, and arbitrary pipeline stage depths
`numStages : Nat`, under VeriTile's V1 equivalence judgment (`VeriTile.Equiv.DistEquiv`) and
A5.8's TileLang GEMM surface + pipelining erasure (`VeriTile.TileLang.EraseGemm`).

## Architecture

- **`bench/equiv/gemm_params/Config.lean`**
  - Defines `GemmShape` (`0 < M`, `0 < N`, `0 < K`) and `GemmConfig sh` (arbitrary
    `(blockM, blockN, blockK, numStages)` with positivity `0 < blockM`, `0 < blockN`,
    `0 < blockK` and divisibility `blockM ∣ M`, `blockN ∣ N`, `blockK ∣ K`).
  - Connects every `cfg : GemmConfig sh` directly to A5.8's quoted TileLang GEMM
    (`quotedGemmPipelined` / `quotedGemmSerial` matching pinned `examples/gemm/example_gemm.py`
    root 8): admission (`quotedGemmPipelined_accepted`), `LoopForm.erasePipelining` erasure to
    serial (`quotedGemm_erasePipelining_eq_serial`), `[T.copy, T.copy, T.gemm]` body elaboration
    (`quotedGemm_body_tileOps`), and Q5c checked pipeline schedule (`scheduleChecked_eq_some`).
  - Instantiates `GemmTileConfig` for every CTA `(bx, by_)` in the `(N / blockN) × (M / blockM)`
    grid and proves parametric A5 admission (`clear_runs`, `copyA_admits`, `copyB_admits`,
    `gemm_admits` under `supportConservative`, and `epilogue_copy_admits`) for all block sizes
    and version slots.
  - Defines the exact mathematical specification `gemmSpecReal` / `gemmSpecCell` for an
    arbitrary `RoundingModel R`.

- **`bench/equiv/gemm_params/TileProof.lean`**
  - Proves `cta_serial_spec`: for every `cfg`, `R`, CTA `(bx, by_)`, and `σ`, the single-buffer
    serial A5 GEMM kernel succeeds, accumulates `Σ_{k < K} aVal(r, k) * bVal(k, c)` into
    `C_local` across `K / blockK` tiles via `Finset.sum_range_add` (using `blockK ∣ K`), and
    writes `gemmSpecCell R sh σ` into `tileC`.
  - Proves `cta_pipelined_spec`: composes with A5.8's `pipelinedGemmKernel_eq_serialGemmKernel`
    so the `cfg.numStages`-pipelined A5 GEMM kernel succeeds and produces identical `tileC` and
    non-shared state for every `numStages : Nat`.
  - Packages each CTA's pipelined kernel as an S3 `Segment` (`ctaSegment`), proves
    `ctaSegment_footprintSound` (`FootprintSound`), and proves cross-CTA footprint
    non-interference (`ctaSegment_disjoint`).

- **`bench/equiv/gemm_params/Launch.lean`**
  - Defines `gemmLaunch w R cfg : Launch Unit`, launching the `(N / blockN) × (M / blockM)` 2D
    grid of CTAs on rank 0 where each CTA executes `ctaSegment R cfg bx by_`.
  - Proves `gemmLaunch_soundLaunch`, `gemmLaunch_drf`, `gemmLaunch_no_fault`, `gemmLaunch_safe`,
    `gemmLaunch_canCompleteFromEveryPrefix`, `gemmLaunch_completes`, and
    `gemmLaunch_complete_global` (all-schedules cell-by-cell output and global frame).
  - Proves the headline parametric theorem **`tilelang_gemm_params_equiv`**: for every
    `sh : GemmShape`, `w : CellWrites`, `R : RoundingModel`, `init : DistState`, and any two
    admitted configurations `cfg₁ cfg₂ : GemmConfig sh`:
    1. Both pass A5.8 quoted surface admission and `LoopForm.erasePipelining` erasure to serial;
    2. Both launches are `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, and
       `Completes`;
    3. Both satisfy V1 `DistEquiv` on `observeC sh` and on every `GlobalObserver`;
    4. Every pair of complete schedules agrees cell-for-cell on all `M × N` cells of `C`
       (`gemmSpecCell R sh init`) and preserves every global cell outside `matCSet sh`.

- **`bench/equiv/gemm_params/Concrete.lean`**
  - **Concrete `4 × 4 × 4` multi-configuration readback (`concrete_4x4x4_three_configs_equiv`):**
    Compares three distinct configurations — `(2, 2, 2, num_stages=1)` (`2×2` grid, 2 K-tiles,
    serial), `(4, 2, 4, num_stages=3)` (`1×2` grid, 1 K-tile, 3 stages), and
    `(1, 4, 1, num_stages=4)` (`4×1` grid, 4 K-tiles, 4 stages; genuinely reorders via
    `cfg_1x4x1_s4_genuinely_reorders`) — verifying pairwise `DistEquiv`, all 16 exact nonzero
    FP16 outputs (`30..192`), and sentinel frame preservation (`neighborAddr = 42`).
  - **GPU-scale instantiation (`gpu_scale_256_equiv`):** Instantiates `tilelang_gemm_params_equiv`
    at `256 × 256 × 128` comparing `(64, 64, 32, num_stages=2)` against
    `(128, 128, 64, num_stages=3)` for arbitrary `R` and `init`.
  - **Negative Control 1 (`truncatedM_not_equiv`):** Proves `blockM ∣ M` is load-bearing: on
    `3 × 2 × 2` (`2 ∤ 3`), a floor-divided grid `gridM = 3 / 2 = 1` with `blockM = 2` completes
    with `C[2, 0] = 0` whereas valid `(1, 2, 2, 1)` outputs `C[2, 0] = 2`, giving `¬ DistEquiv`.
  - **Negative Control 2 (`truncatedK_not_equiv`):** Proves `blockK ∣ K` is load-bearing: on
    `2 × 2 × 3` (`2 ∤ 3`), a floor-divided K-loop `numKTiles = 3 / 2 = 1` with `blockK = 2`
    drops `k = 2` and outputs `C[0, 0] = 2` whereas valid `(2, 2, 1, 2)` outputs `C[0, 0] = 3`,
    giving `¬ DistEquiv`.
  - **Negative Control 3 (`bad_pipeline_stage_negative`):** Re-exports A5.8's broken pipeline
    stage lists (`stage = [1, 1, 0]` for all `numStages`, and single-buffer `numStages = 1` with
    `stage = [0, 0, 1]`), showing that invalid stage schedules fail the commutation obligation.

- **`tests/lean/equiv/GemmParams.lean`**
  - Zero-`open private` public client instantiating the fully quantified parametric theorem
    (`client_tilelang_gemm_params_equiv`), the GPU-scale instantiation, the concrete `4×4×4`
    multi-configuration readback, and all three negative controls. Every public theorem passes
    `#axiomsClean` and `#print_trust_assumptions` (`none`).

## Front-End Admission, Trust, and Scope Notes

- **What is front-end admitted via A5.8 vs hand-written harness:**
  - The TileLang GEMM surface program (`quotedGemmPipelined` / `quotedGemmSerial`, matching
    pinned `examples/gemm/example_gemm.py` root 8), its admission (`accepted = true`), its
    `T.Pipelined` erasure (`LoopForm.erasePipelining`), its `[T.copy, T.copy, T.gemm]` body
    elaboration (`Statement.tileOp`), its Q5c checked pipeline schedule (`scheduleChecked`),
    and its per-CTA contract execution (`clearContract`, `copyContract`, `gemmContract`,
    `pipelinedGemmKernel_eq_serialGemmKernel`) all come directly from A5.8
    (`VeriTile.TileLang.EraseGemm`) and A5.2 / A5.3 / A5.5 (`VeriTile.TileLang.Ops`).
  - Because TileLang does not yet have a whole-kernel statement-to-`Launch` compiler in the
    model, the outer 2D grid launch harness (`gemmLaunch`, mapping `(N / blockN) × (M / blockM)`
    CTAs to their per-CTA `GemmTileConfig.runPipelinedKernel` segments) is a hand-written
    transcription checked against the pinned `with T.Kernel(T.ceildiv(N, block_N),
    T.ceildiv(M, block_M), threads=128) as (bx, by)` header in `quotedGemmPipelined` under exact
    divisibility (`T.ceildiv(M, block_M) = M / block_M`, `T.ceildiv(N, block_N) = N / block_N`,
    `T.ceildiv(K, block_K) = K / block_K`).
- **Real-carrier & floating-point rounding boundary:**
  - `tilelang_gemm_params_equiv` holds for an arbitrary `RoundingModel R` on the A5 contract
    semantics: `copyContract` applies `R.round .fp16` on global→shared tile loads and on the
    final fragment→global epilogue store, while `gemmContract` accumulates exact real sums over
    `WithBot ℝ` (abstracting hardware FMA rounding and K-reduction summation order).
  - Bit-level IEEE-754 floating-point rounding differences across different `blockK` values or
    accumulation trees are therefore outside this theorem's real-carrier model and belong to the
    separate floating-point rounding track (`#1677`–`#1691`).
  - This bench does not use the `ReduceOrder` representation of `#17` and makes no claim about it.
- **Exact divisibility boundary:**
  - `GemmConfig sh` requires `blockM ∣ M`, `blockN ∣ N`, and `blockK ∣ K` (no partial boundary
    tiles or predication). Negative controls 1 and 2 confirm that floor-divided grids/K-loops
    without divisibility violate `DistEquiv`.
- **Axioms and trust:**
  - Every headline and public client theorem passes `#axiomsClean` (standard Lean base only:
    `propext`, `Quot.sound`, `Classical.choice`) and `#print_trust_assumptions` (`none`), with
    zero `sorry`, `admit`, `axiom`, `native_decide`, or staging imports.
- **GPU agreement runs deferred:**
  - Hardware GPU agreement execution (V3.12 / `#260`) is explicitly out of scope for `#252` and
    deferred to a separate batch at the end.

## Reproduction

```bash
lake build EquivGemmParams tests.lean.equiv.GemmParams
python3 -B scripts/check_test_sorry.py --compiled \
  bench.equiv.gemm_params.Config \
  bench.equiv.gemm_params.TileProof \
  bench.equiv.gemm_params.Launch \
  bench.equiv.gemm_params.Concrete \
  tests.lean.equiv.GemmParams \
  --sources
python3 -B scripts/check_concrete_dtype_representable.py
python3 -B scripts/check_bench_staging_imports.py
```
