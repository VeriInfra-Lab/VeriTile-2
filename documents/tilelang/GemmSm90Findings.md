# TileLang `sm_90` GEMM and Fragment-Copy Findings (A5.4, `#98`)

[Issue #98](https://github.com/VeriInfra-Lab/VeriTile-2/issues/98) · [GPU batch announcement #2270](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2270) · [Batch specification](../../experiments/interp_gpu/batches/tilelang-gemm-sm90-001/README.md) · [Lean support predicate](../../VeriTile/TileLang/Ops/GemmSupportSm90.lean) · [Regression client](../../tests/lean/TileLangGemmSupportSm90.lean)

> **Empirical evidence only.** Under [Protocol 1 section 7](../GpuExchangeProtocol.md#7-judging-dev-side-only), GPU results are empirical evidence only and never define Lean semantics. The support predicates [`supportSm90`](../../VeriTile/TileLang/Ops/GemmSupportSm90.lean) and [`copySupportSm90`](../../VeriTile/TileLang/Ops/GemmSupportSm90.lean) encode the owner's decision on `#98` (owner list 56 item 7, option (a)) to admit every passing combination of `tilelang-gemm-sm90-001` as explicit rows while leaving [`supportConservative`](../../VeriTile/TileLang/Ops/GemmSupportConservative.lean) and [`copyContract`](../../VeriTile/TileLang/Ops/Copy.lean) unchanged.

## Batch summary and provenance

- **Batch ID:** `tilelang-gemm-sm90-001` (Protocol 1, `mode: "compare"`, `reference.kind: "torch"`)
- **Announcement issue:** `#2270`
- **Request commit (`main`):** [`5b2a412cf05798589b6cb7a2e5cffed5d69314ac`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/5b2a412cf05798589b6cb7a2e5cffed5d69314ac) (`5b2a412cf`)
- **Result commit (`gpu-results`):** [`e94de6c55d59ac23fefff3b4f5303d976f3c3955`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/e94de6c55d59ac23fefff3b4f5303d976f3c3955/results/tilelang-gemm-sm90-001) (`e94de6c55`)
- **Result `manifest.json` SHA-256:** `511269d5befe1f238a0cc378f4ed560f61c9ef9f2f27235f7dcc2e1f387be850`
- **Run window (UTC):** `2026-12-19T11:50:16Z` to `2026-12-19T11:51:44Z`
- **Platform (`env.json`, DL-03 verified by `gpurun check-platform` exit `0`):**
  - Hardware: 1× `NVIDIA H800 PCIe` (`sm_90`, `devices: [0]`, `nodes: 1`)
  - Stack: CUDA `12.6`, driver `565.57.01`, PyTorch `2.9.1+cu126`, TileLang `0.1.15+cuda.git35850c06` (pinned commit [`35850c06875bcc84751417982bf7b4d662bafdbc`](https://github.com/tile-ai/tilelang/commit/35850c06875bcc84751417982bf7b4d662bafdbc)), Triton `3.5.1`, Python `3.11.17`, `Ubuntu 20.04.6 LTS` (`5.15.0-70-generic`)
- **Judge verdict (`experiments/interp_gpu/batches/tilelang-gemm-sm90-001/judge.py`, exit `0`):**
  - **24 cases total:** **23 `ok`** (19 `match_within_tolerance` GEMMs + 4 `match_bit_identical` fragment copies) and **1 `compile_rejected`** (`frag-copy-remap-thread-fp16`).
  - **0** untagged `compile_error`, **0** `numerical_mismatch`, **0** `footprint_mismatch`, **0** `runtime_error`, **0** `timeout`, **0** `input_mismatch`, **0** `skipped_env`.
  - `conservative_controls_passed: true`, `all_clean: true`.

All 19 GEMM cases ran a single warpgroup (`M = 64`, `N = 128`, `K = 32`, `threads = 128`, `T.clear(c_tile)` followed by `T.gemm`) against the bundled GPU Torch FP32 reference (`a.float() @ b.float()`, transposed when requested, stored in the declared accumulator dtype). All 5 fragment-copy cases ran shape `(64, 32)`, `threads = 128` (16 elements per thread) against `outputs["out"].copy_(inputs["x"])`. Protocol 1 section 7 requires zero footprint mismatches, zero NaN/Inf position mismatches, and `|gpu - ref| <= 1e-2 + 1e-2 * |ref|` (`gate`); `fp32` outputs also report the diagnostic `1e-5 + 1e-4 * |ref|` (`strict`).

## Decision summary (owner list 56 item 7, option (a))

1. **`supportSm90` (`VeriTile/TileLang/Ops/GemmSupportSm90.lean`):** admits all 19 passing GEMM combinations from `tilelang-gemm-sm90-001` as explicit rows (`sm90GemmRows`), each citing its batch `test_id`, result commit `e94de6c55`, and request commit `5b2a412cf`:
   - **`sr` (`shared`, `fragment`), `transA=F`, `transB=F`** (3 rows): `fp16→fp32`, `fp16→fp16`, `bf16→fp32`.
   - **`rr` (`fragment`, `fragment`), `transA=F`, `transB=F`** (3 rows): `fp16→fp32`, `fp16→fp16`, `bf16→fp32`.
   - **`rs` (`fragment`, `shared`), `transA=F` and `transA=T`, `transB=F`** (6 rows): `fp16→fp32`, `fp16→fp16`, `bf16→fp32` for both `transA=F` and `transA=T`.
   - **`ss` (`shared`, `shared`)** (7 rows): `nn` (`fp16→fp32`, `fp16→fp16`, `bf16→fp32`), `nt` (`fp16→fp32`, `bf16→fp32`), `tn` (`fp16→fp32`), and `tt` (`fp16→fp16`).
   - Every `fp32`-accumulator GEMM (13 cases) passed both the `1e-2` gate and the strict `1e-5 + 1e-4 * |ref|` diagnostic (`max_abs <= 7.63e-06`). Every `fp16`-accumulator GEMM (6 cases) passed the `1e-2` gate (`max_abs = 0.015625`, matching the earlier `tilelang-gemm-smoke-002` baseline in [`tilelang-gemm-sm90.md`](../../experiments/interp_gpu/reports/tilelang-gemm-sm90.md)).
   - Untested combinations (such as `fp32→fp32` GEMM, `sr`/`rr` with `transA=T` or `transB=T`, `rs` with `transB=T`, and untested `ss` transpose/dtype combinations) remain rejected by `supportSm90` because they were not exercised in `tilelang-gemm-sm90-001`.
2. **`copySupportSm90` (`VeriTile/TileLang/Ops/GemmSupportSm90.lean`):** admits the 4 passing fragment-to-fragment copy combinations (`sm90FragmentCopyRows`, all bit-identical to Torch with `max_abs = 0`, `max_rel = 0`, `max_ulp = 0`):
   - `same`: `frag-copy-same-fp32-fp32`, `frag-copy-same-fp16-fp16`;
   - `cast`: `frag-copy-cast-fp32-fp16`;
   - `remapReg`: `frag-copy-remap-reg-fp16` (same thread ownership per element, intra-thread register permutation).
3. **Cross-thread fragment copy (`remapThread`):** `copySupportSm90 .remapThread` returns `false` (`copySupportSm90_remapThread_false`). For this probe, a compile-time rejection was observed in the batch (`frag-copy-remap-thread-fp16`: `compile_rejected`, TileLang layout check, not round-tripping). It is not a finding.
   Specifically, `tilelang.transform.LayoutInference` refused the shifted layout `(_i, _j, _k) -> (_i // 16 * 4 + _j // 8, (_i % 16 * 8 + _j % 8 + 1) % 128)` with `tvm.error.InternalError` because its inferred inverse does not round-trip logical coordinate `[0, 0, 0]`, exiting cleanly with `COMPILE_ERROR_EXIT` (`3`) via the tagged `TileLangCompileError` wrapper.

## Complete 24-row batch table

Every row of `tilelang-gemm-sm90-001` is listed below in batch order. `Gate` is the count of elements failing `1e-2 + 1e-2 * |ref|`; `Strict` is the count of elements failing `1e-5 + 1e-4 * |ref|` (`-` for `fp16` outputs or non-running cases). Every `ok` row had `footprint = 0` and `nan_inf = 0`.

| # | `test_id` | Operation (placement / transpose / dtype or copy mode) | GPU status (classification) | Max abs | Max rel | Max ULP | Gate | Strict | Decision (owner list 56 item 7 (a)) | Result commit | Request commit |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | `ss-nn-fp16-fp32` | GEMM `ss`, `transA=F`, `transB=F`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `5.72e-06` | `0.000752` | `8192` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 2 | `sr-nn-fp16-fp32` | GEMM `sr`, `transA=F`, `transB=F`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `5.72e-06` | `0.000752` | `8192` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 3 | `sr-nn-fp16-fp16` | GEMM `sr`, `transA=F`, `transB=F`, `fp16→fp16` | `ok` (`match_within_tolerance`) | `0.0156` | `0.502` | `667` | `0` | `-` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 4 | `sr-nn-bf16-fp32` | GEMM `sr`, `transA=F`, `transB=F`, `bf16→fp32` | `ok` (`match_within_tolerance`) | `2.86e-06` | `3.24e-05` | `384` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 5 | `rr-nn-fp16-fp32` | GEMM `rr`, `transA=F`, `transB=F`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `5.72e-06` | `0.000752` | `8192` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 6 | `rr-nn-fp16-fp16` | GEMM `rr`, `transA=F`, `transB=F`, `fp16→fp16` | `ok` (`match_within_tolerance`) | `0.0156` | `0.502` | `667` | `0` | `-` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 7 | `rr-nn-bf16-fp32` | GEMM `rr`, `transA=F`, `transB=F`, `bf16→fp32` | `ok` (`match_within_tolerance`) | `2.86e-06` | `3.24e-05` | `384` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 8 | `rs-nn-fp16-fp32` | GEMM `rs`, `transA=F`, `transB=F`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `5.72e-06` | `0.000752` | `8192` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 9 | `rs-tn-fp16-fp32` | GEMM `rs`, `transA=T`, `transB=F`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `7.63e-06` | `0.000129` | `2048` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 10 | `rs-nn-fp16-fp16` | GEMM `rs`, `transA=F`, `transB=F`, `fp16→fp16` | `ok` (`match_within_tolerance`) | `0.0156` | `0.502` | `667` | `0` | `-` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 11 | `rs-tn-fp16-fp16` | GEMM `rs`, `transA=T`, `transB=F`, `fp16→fp16` | `ok` (`match_within_tolerance`) | `0.0156` | `0.336` | `565` | `0` | `-` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 12 | `rs-nn-bf16-fp32` | GEMM `rs`, `transA=F`, `transB=F`, `bf16→fp32` | `ok` (`match_within_tolerance`) | `2.86e-06` | `3.24e-05` | `384` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 13 | `rs-tn-bf16-fp32` | GEMM `rs`, `transA=T`, `transB=F`, `bf16→fp32` | `ok` (`match_within_tolerance`) | `1.91e-06` | `3.76e-05` | `512` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 14 | `ss-nn-fp16-fp16` | GEMM `ss`, `transA=F`, `transB=F`, `fp16→fp16` | `ok` (`match_within_tolerance`) | `0.0156` | `0.502` | `667` | `0` | `-` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 15 | `ss-nn-bf16-fp32` | GEMM `ss`, `transA=F`, `transB=F`, `bf16→fp32` | `ok` (`match_within_tolerance`) | `2.86e-06` | `3.24e-05` | `384` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 16 | `ss-nt-fp16-fp32` | GEMM `ss`, `transA=F`, `transB=T`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `3.81e-06` | `0.00495` | `65536` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 17 | `ss-tn-fp16-fp32` | GEMM `ss`, `transA=T`, `transB=F`, `fp16→fp32` | `ok` (`match_within_tolerance`) | `7.63e-06` | `0.000129` | `2048` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 18 | `ss-tt-fp16-fp16` | GEMM `ss`, `transA=T`, `transB=T`, `fp16→fp16` | `ok` (`match_within_tolerance`) | `0.0156` | `5.06` | `2703` | `0` | `-` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 19 | `ss-nt-bf16-fp32` | GEMM `ss`, `transA=F`, `transB=T`, `bf16→fp32` | `ok` (`match_within_tolerance`) | `3.81e-06` | `1.7e-05` | `160` | `0` | `0` | admitted in `supportSm90` | `e94de6c55` | `5b2a412cf` |
| 20 | `frag-copy-same-fp32-fp32` | Fragment copy `same`, `fp32→fp32` | `ok` (`match_bit_identical`) | `0` | `0` | `0` | `0` | `0` | admitted in `copySupportSm90` | `e94de6c55` | `5b2a412cf` |
| 21 | `frag-copy-same-fp16-fp16` | Fragment copy `same`, `fp16→fp16` | `ok` (`match_bit_identical`) | `0` | `0` | `0` | `0` | `-` | admitted in `copySupportSm90` | `e94de6c55` | `5b2a412cf` |
| 22 | `frag-copy-cast-fp32-fp16` | Fragment copy `cast`, `fp32→fp16` | `ok` (`match_bit_identical`) | `0` | `0` | `0` | `0` | `-` | admitted in `copySupportSm90` | `e94de6c55` | `5b2a412cf` |
| 23 | `frag-copy-remap-reg-fp16` | Fragment copy `remapReg`, `fp16→fp16` | `ok` (`match_bit_identical`) | `0` | `0` | `0` | `0` | `-` | admitted in `copySupportSm90` | `e94de6c55` | `5b2a412cf` |
| 24 | `frag-copy-remap-thread-fp16` | Fragment copy `remapThread`, `fp16→fp16` | `compile_error` (`compile_rejected`) | `-` | `-` | `-` | `-` | `-` | not admitted — compile-time rejection observed in batch (not a finding) | `e94de6c55` | `5b2a412cf` |

## Kernels using `supportSm90` / `copySupportSm90`

Per Issue `#98` acceptance criteria, the new `sm_90` support predicates are used **only** by the clients listed below:

- [`tests/lean/TileLangGemmSupportSm90.lean`](../../tests/lean/TileLangGemmSupportSm90.lean) — unit and regression client covering all 19 admitted GEMM rows, all 4 admitted fragment-copy rows, `remapThread` rejection, untested-combination rejections, and `gemmContract supportSm90` / `gemmLibrary supportSm90` execution.

No benchmark kernel under `bench/` currently switches from [`supportConservative`](../../VeriTile/TileLang/Ops/GemmSupportConservative.lean) to `supportSm90`. Any future benchmark kernel adopting `supportSm90` or `copySupportSm90` must be added to this list explicitly.

## Replay procedure

Re-run platform validation and judging from the repository root against `gpu-results` commit `e94de6c55`:

```sh
TMP=$(mktemp -d /tmp/sm90-98-XXXXXX)
git archive e94de6c55 results/tilelang-gemm-sm90-001 | tar -x -C "$TMP"
B=experiments/interp_gpu/batches/tilelang-gemm-sm90-001
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$TMP/results/tilelang-gemm-sm90-001"
python3 -B "$B/judge.py" "$TMP/results/tilelang-gemm-sm90-001" \
  --request-commit 5b2a412cf05798589b6cb7a2e5cffed5d69314ac --format markdown
rm -rf "$TMP"
```
