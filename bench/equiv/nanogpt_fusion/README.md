# V3.9 (#257): nanoGPT Fused ≡ Non-Fused Kernels

## Summary

This benchmark proves whole-grid semantic equivalence between two-pass non-fused
nanoGPT pipelines and single-pass fused matmul-epilogue kernels for two pairs
selected from the [K-N.1 kernel map](../../../documents/nanogpt/KernelMap.md):

1. **Pair 1 (`MLP.c_fc` → `nn.GELU()`, KernelMap §3 & §5):**
   - Non-fused pass 1 (`linearToScratch`): reuses `VeriTile.NanoGPT.Linear.Triton.dot`
     (`bench/nanogpt/linear/triton/Kernels.lean`) writing intermediate activations
     to scratch region `"z"` over a 2D grid `⟨[rows, outputs]⟩`.
   - Non-fused pass 2 (`geluPass`): directly reuses
     `VeriTile.Bench.NanoGPT.GELU.Source.gelu_forward`
     (`bench/nanogpt/gelu/triton/SourceKernels.lean`) reading `"z"` and writing
     exact-erf GELU to `"y"` over a 1D flattened grid `⟨[rows * outputs]⟩`.
   - Fused kernel (`fusedLinearGelu`): single-pass matmul + optional bias +
     exact-erf GELU epilogue writing directly to `"y"` on `⟨[rows, outputs]⟩`
     with no intermediate global buffer.
2. **Pair 2 (`c_proj` → Residual Add at `dropout = 0.0`, `Block.forward`, KernelMap §3 & §6):**
   - Non-fused pass 1 (`linearToScratch`): same Linear pass writing `"z"`.
   - Non-fused pass 2 (`residualAddPass`): 1D element-wise residual addition
     `res + z → y` on `⟨[rows * outputs]⟩` (matching nanoGPT `train.py`'s
     default `dropout = 0.0`, where dropout is identity).
   - Fused kernel (`fusedLinearResidual`): single-pass matmul + optional bias +
     residual addition epilogue writing directly to `"y"` on `⟨[rows, outputs]⟩`.

## Module Structure

- [Kernels.lean](Kernels.lean): Triton DSL definitions of all passes, fused
  kernels, and negative-control kernels, plus `.toAlgorithm?` projection and
  `.eraseDType` theorems across every `FloatDType`.
- [Exec.lean](Exec.lean): Exact per-block closed-form execution (`ExecWrites`)
  for all 7 kernels and mathematical specs `linearGeluSpec`,
  `linearTanhGeluSpec`, `residualAddSpec`, and `linearResidualSpec` linking to
  `VeriTile.NanoGPT.Linear.forward` ([Spec.lean](../../nanogpt/linear/Spec.lean))
  and `VeriTile.Bench.NanoGPT.GELU.forward` ([Spec.lean](../../nanogpt/gelu/Spec.lean)).
- [Frames.lean](Frames.lean): `GridAccessFrame .triv`,
  `GridAccessFrame.Independent` (`BlocksIndependent`), `AllOrdersSucceed`,
  deterministic `runPartition .triv` readback, and generic
  `Kernel.GridLaunchedOrdinary` launch lemmas for all 7 kernels.
- [Equiv.lean](Equiv.lean): Headline whole-grid equivalence theorems
  (`TwoPassOutput ↔ GridOutput` over arbitrary independent `BlockOrder`
  schedules AND `TwoPassOrdinaryLaunch` vs `Kernel.GridLaunchedOrdinary`) plus
  all three load-bearing negative controls, audited with `#axiomsClean` and
  `#guard_msgs in #print_trust_assumptions` (`none`).
- [Check.lean](Check.lean): Zero-`open private` public client instantiating
  concrete non-vacuous 2×2×2 witnesses (with and without bias, including padded
  `block = 4 > inputs = 2`), untouched exterior sentinels (`"y"[4] = 99`,
  `"z"[0] = 77`, `"other"[0] = 42`), and all three negative controls.
- [kernels.py](kernels.py) & [test_agreement.py](test_agreement.py): CPU-only
  standard-library reference implementations, numerical agreement tests across
  rectangular/padded/empty/nanoGPT shapes, negative controls, and Lean source
  symbol presence checks.

## Headline Theorems

| Theorem | Role |
| --- | --- |
| `pair1_twoPass_equiv_fused` | Pair 1 `AllOrdersSucceed`, `BlocksIndependent`, and `TwoPassOutput ↔ GridOutput` over arbitrary independent legal block orders |
| `pair1_ordinary_launch_equiv` | Pair 1 `TwoPassOrdinaryLaunch` vs `Kernel.GridLaunchedOrdinary` cell-for-cell agreement, direct link to `linearGeluSpec`, and frame preservation |
| `pair1_twoPass_links_upstream_gelu_grid` | Explicit bridge applying upstream `GELU.Triton.forward_grid` to pass 1's intermediate state |
| `pair2_twoPass_equiv_fused` | Pair 2 `AllOrdersSucceed`, `BlocksIndependent`, and `TwoPassOutput ↔ GridOutput` over arbitrary independent legal block orders |
| `pair2_ordinary_launch_equiv` | Pair 2 `TwoPassOrdinaryLaunch` vs `Kernel.GridLaunchedOrdinary` cell-for-cell agreement, direct link to `linearResidualSpec`, and frame preservation |
| `neg_pair1_dropped_gelu_not_equiv` | Negative control 1A: dropping GELU breaks both `GridEquiv` and `TwoPassOutput ↔ GridOutput` on concrete 2×2×2 `witnessState` |
| `neg_pair2_dropped_residual_not_equiv` | Negative control 2A: dropping residual add breaks both `GridEquiv` and `TwoPassOutput ↔ GridOutput` on concrete 2×2×2 `witnessState` |
| `neg_pair1_tanh_gelu_not_equiv` | Negative control 1B: substituting cubic-tanh GELU epilogue breaks whole-grid equivalence against exact-erf GELU on the explicit concrete counterexample state `tanhCounterexampleState` (`z₀ = 7`), alongside `GELU.pytorch_tanh_not_exact` |

Every headline and public client theorem passes `#axiomsClean` (standard Lean
axioms only) and `#guard_msgs in #print_trust_assumptions` (`none`).

## Scope and Claim Boundary

- **Single-tile `K`-reduction limit (`inputs ≤ block`):** Both the baseline
  `linearToScratch` pass (reusing `VeriTile.NanoGPT.Linear.Triton.dot`) and the
  fused kernels reduce the inner dimension in a single masked vector tile
  `tl.arange(0, block)` with **no `K` loop**. Consequently, the mathematical
  specification links (`linearVal_eq_forward`, `pair1_ordinary_launch_equiv`,
  `pair2_ordinary_launch_equiv`) require `inputs ≤ block`, which means
  `block ≥ n_embd` (for `MLP.c_fc`, e.g. `≥ 768` at GPT-2 small) or
  `block ≥ 4·n_embd` (for `MLP.c_proj`, e.g. `≥ 3072` at GPT-2 small) at
  nanoGPT sizes, rather than iterating over a `K` loop with smaller `BLOCK_K`.
- **Real-arithmetic semantics (`RoundingModel.triv` / `.eraseDType`):** All
  equivalence theorems are proved under exact real-arithmetic Triton semantics.
  IEEE-754 floating-point rounding and precision divergence between fused and
  unfused epilogues are outside this real-semantics equivalence claim.
- **Dropout scope:** Pair 2 covers residual addition at `dropout = 0.0` (the
  `train.py` default in nanoGPT, where dropout is identity). Stochastic dropout
  with `p > 0` is out of scope.
- **Device comparison.** The [batch](../../../experiments/interp_gpu/batches/v3-nanogpt-fusion-001/kernels_triton.py)
  passed its eight positive pairs and three controls in [#2518](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2518).
  The [checker](../check_fusion_sources.py) compares the four JIT definitions
  with seven specializations in [Kernels.lean](Kernels.lean). It reconstructs
  the unbiased GELU aliases and hoists the independent residual read before
  the bias branch, as in the batch. It does not check compiler scheduling.
  Both sides are Triton.
- **TileLang side (project-written, 项目自写).** TileLang `35850c06` has no fused
  linear+GELU or linear+residual entry, so [tilelang/kernels.py](tilelang/kernels.py)
  holds two kernels written for this project (#2673, owner list 78 item 5d (b)).
  They are not upstream TileLang kernels. [tilelang/check_source.py](tilelang/check_source.py)
  compares them with [tilelang/Kernels.lean](tilelang/Kernels.lean), and
  [tilelang/Correct.lean](tilelang/Correct.lean) proves that each CTA writes the
  rounded `linearGeluSpec` or `linearResidualSpec` cell on the shared executor and
  states it next to the fused Triton launch at exact reals. The GPU batch
  [tilelang-nanogpt-fusion-001](../../../experiments/interp_gpu/batches/tilelang-nanogpt-fusion-001/README.md)
  has not run yet.

## Reproduction

```bash
lake build EquivNanoGPTFusion
python3 -B bench/equiv/check_fusion_sources.py
python3 -B bench/equiv/nanogpt_fusion/test_agreement.py
python3 -B scripts/check_test_sorry.py --compiled \
  bench.equiv.nanogpt_fusion.Kernels \
  bench.equiv.nanogpt_fusion.Exec \
  bench.equiv.nanogpt_fusion.Frames \
  bench.equiv.nanogpt_fusion.Equiv \
  bench.equiv.nanogpt_fusion.Check --sources
```
