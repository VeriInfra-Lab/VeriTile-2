# V3.1 (#249): Naive 4-Pass Softmax ≡ Fused Softmax

## Summary

This benchmark proves whole-grid functional equivalence between a four-pass
unfused row-wise softmax pipeline (`max` → `exp` → `sum` → `div`) and a single
register-fused stable softmax kernel over every legal block order of a
multi-row 1D grid (`rowGrid M := ⟨[M]⟩`, tile width `B > 0`), parameterized by an
arbitrary abstract `RoundingModel R`.

It also connects the fused kernel and four-pass pipeline directly to the
existing `SoftmaxStable` and `OnlineSoftmax` benchmarks at `RoundingModel.triv`,
provides a non-vacuous concrete 2-row readback under both exact and finite-range
FP16 rounding, and establishes a concrete negative example proving that omitting
max subtraction (`exp(x) / sum(exp(x))`) breaks equivalence under finite-range
FP16 overflow rounding.

## Kernel Pair and Negative Control

All kernels are authored in the Triton DSL (`bench/equiv/softmax_fusion/Kernels.lean`)
and lowered to `AlgKernel` via `.toAlgKernel`:

| Kernel | Role | Global reads | Global writes |
| --- | --- | --- | --- |
| `maxKernel` | Pass 1: per-row maximum | `x[pid * B + 0..B)` (fp32) | `m[pid]` (fp32) |
| `expKernel` | Pass 2: shifted `exp(x - m).to(fp16)` | `x[pid * B + 0..B)`, `m[pid]` | `e[pid * B + 0..B)` (fp16) |
| `sumKernel` | Pass 3: `sum(e.to(fp32))` | `e[pid * B + 0..B)` (fp16) | `s[pid]` (fp32) |
| `divKernel` | Pass 4: `e.to(fp32) / s` | `e[pid * B + 0..B)`, `s[pid]` | `y[pid * B + 0..B)` (fp32) |
| `fusedKernel` | Single-pass on-chip stable softmax (keeps `m`, FP16-quantized `e`, `s` in registers) | `x[pid * B + 0..B)` (fp32) | `y[pid * B + 0..B)` (fp32) |
| `fusedNoMaxKernel` | Negative control: single-pass softmax omitting max subtraction (`exp(x).to(fp16)` / sum) | `x[pid * B + 0..B)` (fp32) | `y[pid * B + 0..B)` (fp32) |

Staged sequential compositions (`maxExpStagedAlg`, `maxExpSumStagedAlg`,
`fourPassStagedAlg`) are also defined so the public client can fuse the four
passes iteratively using `#240`'s `VeriTile.Equiv.Optimization.fusion` before
eliminating intermediate buffers (`m`, `e`, `s`) via `GridEquiv.of_tiles`.

## Module Structure

- `bench/equiv/softmax_fusion/Kernels.lean`: Triton DSL definitions of the four
  unfused kernels, `fusedKernel`, `fusedNoMaxKernel`, staged compositions, and
  re-exports of `SoftmaxStable` and `OnlineSoftmax` kernels.
- `bench/equiv/softmax_fusion/Exec.lean`: Per-block `execR R` closed forms for
  every kernel and staged composition, grid/cell footprint helpers, and
  per-row agreement between `fourPassStagedAlg` and `fusedAlg` for arbitrary `R`.
- `bench/equiv/softmax_fusion/Frames.lean`: `GridAccessFrame` and `Independent`
  witnesses for all four passes, `fusedKernel`, `fusedNoMaxKernel`,
  `fourPassStagedAlg`, and the reused `OnlineSoftmax` / `SoftmaxStable` kernels
  (directly reusing `OnlineSoftmax.batchSoftmax_region_run`,
  `OnlineSoftmax.online_normalizer_run`, `OnlineSoftmax.online_output_run`,
  `OnlineSoftmax.online_softmax_recurrence_eq_batch`, and
  `SoftmaxStableCorrect.stable_projection`).
- `bench/equiv/softmax_fusion/Equiv.lean`: Headline theorems, `fp16OverflowModel`
  (with `MonoRounding`, `OddRounding`, and `GridNested` instances), concrete
  2-row readback, negative control, and `#axiomsClean` / `#print_trust_assumptions`.
- `bench/equiv/softmax_fusion/Source.lean` (#2673): the five JIT entries of
  `experiments/interp_gpu/batches/v3-agree-001/softmax.py` quoted with their own
  names, each shown to have the hand kernel's per-block memory effect, and
  `source_four_pass_equiv_fused`: the four batch launches and the fused batch
  launch observe the same rounded stable softmax rows. `check_source.py` compares
  the quotations with the batch file (`python3 -B bench/equiv/softmax_fusion/check_source.py`).
- `tests/lean/equiv/SoftmaxFusion.lean`: Zero-`open private` public client
  applying `#240`'s `VeriTile.Equiv.Optimization.fusion` three times iteratively
  (`step1_fusion_max_exp`, `step2_fusion_maxExp_sum`,
  `step3_fusion_maxExpSum_div`), chaining with `fourPassStaged_gridEquiv_fused`,
  and instantiating every headline theorem with `#axiomsClean` and
  `#print_trust_assumptions`.

## Headline Theorems

### Benchmark (`VeriTile.Bench.Equiv.SoftmaxFusion`)

1. `fourPassStaged_gridEquiv_fused`: `GridEquiv R` (via `GridEquiv.of_tiles`)
   eliminating scratch buffers `m`, `e`, `s` between `fourPassStagedAlg` and
   `fusedAlg` for arbitrary `R`, `M`, `0 < B`, `s`.
2. `four_pass_equiv_fused`: All-orders totality (`AllOrdersSucceed`),
   `BlocksIndependent` for every pass and `fusedAlg`, `GridEquiv`, and exact
   whole-grid output-set equivalence `FourPassOutput ↔ GridOutput` over every
   legal block order of `rowGrid M` for arbitrary `RoundingModel R`.
3. `fused_equiv_softmaxStable_and_onlineSoftmax`: At `RoundingModel.triv`,
   whole-grid `GridEquiv` tying `fusedAlg` (and `FourPassOutput`) to
   `OnlineSoftmax.Kernels.stableSoftmaxKernel`,
   `OnlineSoftmax.Kernels.onlineSoftmaxKernel.eraseDType`, and
   `SoftmaxStable.Kernels.stable_softmaxKernel.eraseDType`.
4. `concrete_two_row_softmax_readback`: Non-vacuous concrete 2-row (`M = 2, B = 2`)
   readback on row 0 = `[0, 0]` and row 1 = `[0, log 3]`, producing exact
   entries `(1/2, 1/2)` and `(1/4, 3/4)` for the 4-pass pipeline, `fusedAlg`,
   reused `SoftmaxStable` / `OnlineSoftmax` batch kernel, and reused
   `OnlineSoftmax` online kernel at `RoundingModel.triv`, and for the 4-pass
   pipeline and `fusedAlg` at `fp16OverflowModel`.
5. `fused_no_max_not_equiv_under_overflow`: Concrete negative example under
   `fp16OverflowModel` (clamping non-`.real` dtypes to IEEE-754 FP16 range
   `[-65504, 65504]`, satisfying `MonoRounding`, `OddRounding`, `GridNested`).
   On input row 0 = `[17, 16]`, both `exp(17)` and `exp(16)` exceed `65504` and
   clamp equally so `fusedNoMaxAlg` outputs `1/2`, while max-subtracted
   `fusedAlg` and the 4-pass pipeline evaluate `exp(0) = 1` and `exp(-1) ∈ (0, 1)`
   without overflow and output `1 / (1 + exp(-1)) ≠ 1/2`. Concludes both
   `¬ GridEquiv` against `fusedAlg` and non-equivalence against `FourPassOutput`.
6. `fused_no_max_equiv_at_triv`: Contrast theorem proving `GridEquiv .triv`
   between `fusedAlg` and `fusedNoMaxAlg` (via `TiledSoftmax.naive_eq_stable`),
   isolating finite-range rounding `R` as the reason max subtraction is required.

### Public Client (`VeriTile.Tests.Equiv.SoftmaxFusion`)

- `step1_fusion_max_exp`, `step2_fusion_maxExp_sum`, `step3_fusion_maxExpSum_div`:
  Three direct applications of `VeriTile.Equiv.Optimization.fusion` (#240).
- `client_four_pass_equiv_fused_via_opt_fusion`: Derives the full
  `FourPassOutput ↔ GridOutput fusedAlg` equivalence by composing the three
  `Optimization.fusion` steps with `fourPassStaged_gridEquiv_fused`.
- `client_reuses_softmaxStable_and_onlineSoftmax`,
  `client_concrete_two_row_readback`, `client_no_max_negative_control`.

Every headline and client theorem passes `#axiomsClean` (standard axioms only:
`propext`, `Quot.sound`, `Classical.choice`) and `#print_trust_assumptions`
(`none`).

## Scope and Limitations

- **Proof-only scope:** Hardware GPU agreement execution (V3.12 / `#260`) is
  tracked separately and not part of this benchmark.
- **What "arbitrary `R`" covers:** In this semantics only the explicit
  `.to(tl.float16)` casts and the FP16 store of `e` go through `R`; the FP32
  loads, max, sum, and division are exact. `fusedKernel` also carries the FP16
  round trip on `e` mirroring the four-pass FP16 buffer, so a fused kernel that
  keeps `exp(x - m)` in FP32 is not covered.
- **FP16 overflow model:** `fp16OverflowModel` models finite-range saturation
  at `±65504` (satisfying `RoundingModel`, `MonoRounding`, `OddRounding`,
  `GridNested`) rather than bit-exact IEEE-754 mantissa rounding or `±∞`/`NaN`
  propagation. (Informal remark, not proved: under IEEE-754 `inf / inf = NaN`,
  unshifted `exp(17)` similarly diverges from max-subtracted softmax.)
- **Staging import boundary:** No module under `bench/equiv/softmax_fusion/`
  imports `VeriTile.Staging.*`; `#240`'s `VeriTile.Equiv.Optimization.fusion` is
  imported and exercised exclusively from `tests/lean/equiv/SoftmaxFusion.lean`.

## Reproduction

```bash
lake build bench.equiv.softmax_fusion.Kernels \
           bench.equiv.softmax_fusion.Exec \
           bench.equiv.softmax_fusion.Frames \
           bench.equiv.softmax_fusion.Equiv \
           tests.lean.equiv.SoftmaxFusion
python3 scripts/check_test_sorry.py --compiled \
  bench.equiv.softmax_fusion.Kernels \
  bench.equiv.softmax_fusion.Exec \
  bench.equiv.softmax_fusion.Frames \
  bench.equiv.softmax_fusion.Equiv \
  tests.lean.equiv.SoftmaxFusion
python3 scripts/check_bench_staging_imports.py
```
