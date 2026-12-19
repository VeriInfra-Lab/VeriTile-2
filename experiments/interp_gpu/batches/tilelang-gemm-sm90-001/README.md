# `tilelang-gemm-sm90-001` — A5.4 (`#98`) sm_90 GEMM and Fragment-Copy GPU Batch

Protocol 1 `compare` GPU batch for Issue `#98` (A5.4: sm_90 GEMM findings and
support predicate). Measurements are pending: this README, [`batch.json`](batch.json),
[`runner.py`](runner.py), and [`judge.py`](judge.py) commit the request matrix,
pre-run predictions, and judging rules before execution. Only the coordinator
posts the `[gpu]` announcement issue after review and merge. No GPU result is
attached, and neither `GemmSupportSm90.lean` nor `GemmSm90Findings.md` is
written until the bundle returns and the owner approves the combinations.

## Request parameters

- **Protocol:** `1` ([`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md))
- **Batch ID:** `tilelang-gemm-sm90-001`
- **Mode:** `compare` (`reference.kind = "torch"`)
- **Hardware / environment:** `requires: {"sm": 90, "gpus": 1, "env": "tilelang"}`
  (one NVIDIA H800 `sm_90`, TileLang pinned at
  `35850c06875bcc84751417982bf7b4d662bafdbc`, `git35850c0`)
- **Isolation:** each of the 24 tests runs in its own `gpurun` child process
  with `timeout_s = 300`. Compile/lowering exceptions inside `tilelang.compile`
  are wrapped in `TileLangCompileError`, which `gpurun.child_main` maps to
  `COMPILE_ERROR_EXIT` (`3` -> `status: "compile_error"`), while launch/device
  failures remain `status: "runtime_error"`. A compile or runtime failure in one
  case never stops the batch.
- **No compiled artifacts:** no `.ptx` or `.ttir` files are saved.

## Relation to A5.2, A5.3, and `tilelang-gemm-smoke-002`

- [`Gemm.lean`](../../../../VeriTile/TileLang/Ops/Gemm.lean) and
  [`GemmSupportConservative.lean`](../../../../VeriTile/TileLang/Ops/GemmSupportConservative.lean)
  (A5.3, `#97`) parameterize `T.gemm` over a `GemmSupport` predicate.
  `supportConservative` admits `ss` (both operands in shared memory) and `rs`
  with `transpose_A = false` (fragment `A`, shared `B`), and rejects `sr`, `rr`,
  and `rs` with `transpose_A = true`.
- [`Copy.lean`](../../../../VeriTile/TileLang/Ops/Copy.lean) (A5.2, `#96`)
  admits fragment-to-fragment `T.copy` only when the logical region axes match
  (and covers same-dtype copies as well as `fp32`/`fp16`/`bf16` casts such as
  FlashAttention's `T.copy(acc_s, acc_s_cast)`), deferring fragment thread-layout
  differences to A5.4 (`#98`).
- The earlier smoke batch [`tilelang-gemm-smoke-002`](../../reports/tilelang-gemm-sm90.md)
  (`#137`/`#1533`) predates DL-03 platform evidence and covered only
  `fp16->fp16` and `bf16->fp32` with `transpose_B = false`, plus intra-thread
  register-remapped same-dtype fragment copies. It did not test `fp16->fp32`
  across `ss`/`sr`/`rr`/`rs`, `transpose_B = true` (`nt`/`tt`), `ss`
  `transpose_A = true` (`tn`), `fp32->fp16` fragment-to-fragment cast copy, or
  cross-thread fragment-layout changes, and used `T.alloc_shared(..., scope="local.fragment")`
  rather than literal `T.alloc_fragment`.
- This batch tests all five `#98` combinations with explicit `@T.prim_func`
  factories using literal `T.alloc_shared` / `T.alloc_fragment`, DL-03 platform
  evidence, tagged compile-failure attribution, and `torch` FP32 references.

## Case matrix (24 cases)

### Scope of `#98` decision-carrying rows vs. controls and extra probes

Issue `#98` asks for five combinations on `sm_90`: `sr`, `rr`, `rs` with and
without `transpose_A`, `ss` in `fp16->fp16` and `bf16->fp32`, and
fragment-to-fragment copy. The decision-carrying `#98` rows are therefore the
13 cases covering those five combinations in the two `#98` dtype pairs plus
fragment-to-fragment copy:
- `sr`: `sr-nn-fp16-fp16`, `sr-nn-bf16-fp32`;
- `rr`: `rr-nn-fp16-fp16`, `rr-nn-bf16-fp32`;
- `rs` with and without `transpose_A`: `rs-nn-fp16-fp16`, `rs-tn-fp16-fp16`,
  `rs-nn-bf16-fp32`, `rs-tn-bf16-fp32`;
- `ss`: `ss-nn-fp16-fp16`, `ss-nn-bf16-fp32`;
- fragment-to-fragment copy: `frag-copy-same-fp16-fp16`,
  `frag-copy-remap-reg-fp16`, `frag-copy-remap-thread-fp16`.

The remaining 11 rows are controls or extra probes with no `#98` decision of
their own: the `fp16->fp32` GEMM rows (`ss-nn-fp16-fp32`, `sr-nn-fp16-fp32`,
`rr-nn-fp16-fp32`, `rs-nn-fp16-fp32`, `rs-tn-fp16-fp32`), the `ss` transpose
controls (`ss-nt-fp16-fp32`, `ss-tn-fp16-fp32`, `ss-tt-fp16-fp16`,
`ss-nt-bf16-fp32`), and the additional fragment-copy controls
(`frag-copy-same-fp32-fp32`, `frag-copy-cast-fp32-fp16`).

All GEMM cases use a single warpgroup (`M = 64`, `N = 128`, `K = 32`, `threads = 128`,
`T.clear(c_tile)` followed by `T.gemm(a_tile, b_tile, c_tile, transpose_A=..., transpose_B=...)`)
against `outputs["out"].copy_(a.float() @ b.float())` (with `.T` applied to `a`
or `b` when transposed). All fragment-copy cases use shape `(64, 32)`, `threads = 128`
(16 elements per thread) against `outputs["out"].copy_(inputs["x"])`.

| # | Case ID | Group | Model admits (`supportConservative` / `copyAdmits`) | Operation details |
| --- | --- | --- | --- | --- |
| 1 | `ss-nn-fp16-fp32` | `baseline_control` | yes | `ss` (`shared`, `shared`), `transA=F`, `transB=F`, `fp16->fp32` |
| 2 | `sr-nn-fp16-fp32` | `sr` | no | `sr` (`shared`, `fragment`), `transA=F`, `transB=F`, `fp16->fp32` |
| 3 | `sr-nn-fp16-fp16` | `sr` | no | `sr` (`shared`, `fragment`), `transA=F`, `transB=F`, `fp16->fp16` |
| 4 | `sr-nn-bf16-fp32` | `sr` | no | `sr` (`shared`, `fragment`), `transA=F`, `transB=F`, `bf16->fp32` |
| 5 | `rr-nn-fp16-fp32` | `rr` | no | `rr` (`fragment`, `fragment`), `transA=F`, `transB=F`, `fp16->fp32` |
| 6 | `rr-nn-fp16-fp16` | `rr` | no | `rr` (`fragment`, `fragment`), `transA=F`, `transB=F`, `fp16->fp16` |
| 7 | `rr-nn-bf16-fp32` | `rr` | no | `rr` (`fragment`, `fragment`), `transA=F`, `transB=F`, `bf16->fp32` |
| 8 | `rs-nn-fp16-fp32` | `rs_control` | yes | `rs` (`fragment`, `shared`), `transA=F`, `transB=F`, `fp16->fp32` |
| 9 | `rs-tn-fp16-fp32` | `rs_trans_a` | no | `rs` (`fragment`, `shared`), `transA=T`, `transB=F`, `fp16->fp32` |
| 10 | `rs-nn-fp16-fp16` | `rs_control` | yes | `rs` (`fragment`, `shared`), `transA=F`, `transB=F`, `fp16->fp16` |
| 11 | `rs-tn-fp16-fp16` | `rs_trans_a` | no | `rs` (`fragment`, `shared`), `transA=T`, `transB=F`, `fp16->fp16` |
| 12 | `rs-nn-bf16-fp32` | `rs_control` | yes | `rs` (`fragment`, `shared`), `transA=F`, `transB=F`, `bf16->fp32` |
| 13 | `rs-tn-bf16-fp32` | `rs_trans_a` | no | `rs` (`fragment`, `shared`), `transA=T`, `transB=F`, `bf16->fp32` |
| 14 | `ss-nn-fp16-fp16` | `ss_variants` | yes | `ss`, `transA=F`, `transB=F`, `fp16->fp16` |
| 15 | `ss-nn-bf16-fp32` | `ss_variants` | yes | `ss`, `transA=F`, `transB=F`, `bf16->fp32` |
| 16 | `ss-nt-fp16-fp32` | `ss_variants` | yes | `ss`, `transA=F`, `transB=T`, `fp16->fp32` |
| 17 | `ss-tn-fp16-fp32` | `ss_variants` | yes | `ss`, `transA=T`, `transB=F`, `fp16->fp32` |
| 18 | `ss-tt-fp16-fp16` | `ss_variants` | yes | `ss`, `transA=T`, `transB=T`, `fp16->fp16` |
| 19 | `ss-nt-bf16-fp32` | `ss_variants` | yes | `ss`, `transA=F`, `transB=T`, `bf16->fp32` |
| 20 | `frag-copy-same-fp32-fp32` | `fragment_copy` | yes | `T.copy(frag, frag)`, unannotated same layout, `fp32->fp32` |
| 21 | `frag-copy-same-fp16-fp16` | `fragment_copy` | yes | `T.copy(frag, frag)`, unannotated same layout, `fp16->fp16` |
| 22 | `frag-copy-cast-fp32-fp16` | `fragment_copy` | yes | `T.copy(frag, frag)`, unannotated same layout, `fp32->fp16` cast |
| 23 | `frag-copy-remap-reg-fp16` | `fragment_copy` | no (annotated remap) | `T.copy(frag, frag)`, same thread map `8*(i%16)+j%8`, transposed reg map `4*(i//16)+j//8` vs `4*(j//8)+i//16` |
| 24 | `frag-copy-remap-thread-fp16` | `fragment_copy` | no (cross-thread remap) | `T.copy(frag, frag)`, thread map shifted `+1 mod 128`, same reg map |

## Predictions before the run

These predictions are recorded before any GPU execution of `tilelang-gemm-sm90-001`.
Empirical GPU outcomes inform `#98` and owner review; they never define Lean
semantics by themselves.

1. **`supportConservative` controls (`ss-nn-fp16-fp32`, `rs-nn-*`, `ss-*`):**
   - Predicted outcome (`ok_match`): `ok`, matching Torch within the protocol gate
     (`|gpu - ref| <= 1e-2 + 1e-2 * |ref|`).
   - `fp32` accumulator cases (`fp16->fp32`, `bf16->fp32`) are predicted to also
     pass the strict FP32 diagnostic (`1e-5 + 1e-4 * |ref|`), as observed for
     `bf16->fp32` in `tilelang-gemm-smoke-002`.
   - `fp16` accumulator cases (`ss-nn-fp16-fp16`, `rs-nn-fp16-fp16`,
     `ss-tt-fp16-fp16`) are predicted to pass the `1e-2` gate with finite
     rounding differences (up to ~`1.6e-2` max abs on normal inputs, matching
     `tilelang-gemm-smoke-002`).
   - Any failure on a `supportConservative` control would be recorded as a
     mismatch and classified under protocol section 7 before `#98` states any
     finding.

2. **`sr` (shared A x fragment B) and `rr` (fragment A x fragment B):**
   - `supportConservative` rejects both because Hopper WGMMA (`gemm_wgmma.py`)
     requires `B` in shared memory (`ss` or `rs`).
   - However, TileLang `35850c06` can fall back from WGMMA to MMA (`gemm_mma.py`)
     or stage fragment operands when lowering `sr`/`rr`, and `tilelang-gemm-smoke-002`
     already observed `ok` + Torch match for `sr`/`rr` on `fp16->fp16` and
     `bf16->fp32` using `scope="local.fragment"`.
   - Predicted outcome (`ok_or_compile_rejected`) with literal
     `T.alloc_fragment`: either `ok` matching Torch within tolerance (via
     TileLang's fallback/staging lowering) OR clean `compile_rejected` if
     literal `T.alloc_fragment` triggers a stricter WGMMA scope check. A
     `numerical_mismatch` or `runtime_error` would be recorded as a mismatch
     and classified under protocol section 7 before `#98` states any finding.

3. **`rs` with `transpose_A = True` (`rs-tn-fp16-fp32`, `rs-tn-fp16-fp16`, `rs-tn-bf16-fp32`):**
   - `supportConservative` rejects `rs` with `transpose_A = True` because native
     Hopper `rs` WGMMA expects `A` in non-transposed register layout.
   - `tilelang-gemm-smoke-002` observed `ok` + Torch match on `rs-tn-fp16-fp16`
     and `rs-tn-bf16-fp32` (TileLang lowered `rs` + `transpose_A=True` without
     rejecting it).
   - Predicted outcome (`ok_or_compile_rejected`): either `ok` matching Torch
     within tolerance across all three dtype pairs (including the previously
     untested `rs-tn-fp16-fp32`), OR clean `compile_rejected`. Any
     `numerical_mismatch` (for example a silently un-transposed `A` fragment)
     would be recorded as a mismatch and classified under protocol section 7
     before `#98` states any finding.

4. **`fragment-to-fragment copy` (`frag-copy-*`):**
   - `frag-copy-same-fp32-fp32` and `frag-copy-same-fp16-fp16`: predicted
     `ok_match` (matching Torch bit-identically; identical default layouts and
     dtypes).
   - `frag-copy-cast-fp32-fp16`: predicted `ok_match` (matching Torch
     bit-identically or within tolerance if rounding differs on ties, though
     both GPU `cvt.rn.f16.f32` and PyTorch use round-to-nearest-even).
   - `frag-copy-remap-reg-fp16`: predicted `ok_match` (matching Torch
     bit-identically; same thread owner per element, intra-thread register
     permutation; previously succeeded with zero error in
     `tilelang-gemm-smoke-002`).
   - `frag-copy-remap-thread-fp16`: **primary open probe for `Copy.lean` / `#98`**.
     Because every element `(i, j)` changes owning thread (`t -> (t + 1) % 128`),
     TileLang `35850c06` cannot lower this as per-thread register moves alone.
     Predicted outcome (`compile_rejected_or_ok`): **`compile_rejected`**
     (lowering refuses cross-thread fragment-to-fragment copy), OR `ok`
     matching Torch bit-identically if TileLang automatically inserts
     shared-memory/warp-shuffle routing. A `numerical_mismatch` (for example
     copying thread `t`'s registers directly into thread `t`'s destination
     without accounting for the shifted thread map) would be recorded as a
     mismatch and classified under protocol section 7 before `#98` states any
     finding.

## Reproduction and judging

Regenerate or verify `batch.json` and run CPU-only unit tests (stdlib Python 3,
no Torch/TileLang/CUDA required):

```sh
B=experiments/interp_gpu/batches/tilelang-gemm-sm90-001
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py' -v
```

After the coordinator announces the merged request and the GPU side pushes the
bundle to `gpu-results`, judge on the development host (`BUNDLE` = raw
`results/tilelang-gemm-sm90-001` directory, `REQUEST_COMMIT` = 40-hex SHA):

```sh
B=experiments/interp_gpu/batches/tilelang-gemm-sm90-001
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT"
```

Add `--format markdown` to render a Markdown findings table.

### Judge exit codes

- `0`: Valid bundle (`manifest.json`, `DONE`, DL-03 `platform`, `sm_90`,
  `tilelang` pin `git35850c0`, all input/output hashes verified); every
  `supportConservative` / logical-copy control matched Torch within protocol
  criteria, and every non-conservative probe either matched Torch or recorded a
  tagged `compile_rejected` refusal.
- `1`: Valid bundle, but at least one control failed or at least one probe
  reported `numerical_mismatch`, `footprint_mismatch`, `runtime_error`,
  `timeout`, `input_mismatch`, `skipped_env`, or untagged `compile_error`.
- `2`: Invalid or incomplete evidence (hash/commit/platform/environment mismatch
  or manifest drift).
