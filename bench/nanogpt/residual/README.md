# Residual addition and dropout at `p = 0` for nanoGPT (K-N.15, #212)

Both front ends (Triton and TileLang) are proved against one shared exact-real
specification in [Spec.lean](Spec.lean), together with the theorem that PyTorch's
`nn.Dropout(p)` at nanoGPT `train.py`'s default `p = 0.0` is the identity in both
training and evaluation modes.

- [nanoGPT residual sites (`model.py` L104–L105)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L104-L105)
- [nanoGPT `train.py` default `dropout = 0.0` (`train.py` L55)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L55)
- [PyTorch 2.8 `torch.nn.Dropout`](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Dropout.html)

## Layout

- [Spec.lean](Spec.lean): shared `residualAddScalar` / `residualAdd`, `dropoutTrainCell` /
  `dropoutCell` / `dropout` with `bernoulliKeep`, identity theorems `dropoutCell_zero_eq_id`,
  `dropout_zero_eq_id`, `dropout_zero_rand_eq_id`, `residualAdd_dropout_zero`, and negative
  controls for `p > 0` (dropped and kept lanes), subtraction, and dropping the residual branch.
- [triton/Correct.lean](triton/Correct.lean) and [triton/Grid.lean](triton/Grid.lean):
  directly reuses `VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel`
  ([VectorAdd/Kernels.lean](../../examples/VectorAdd/Kernels.lean)) without re-implementing it;
  proves `KernelIO₂` (`residual_io_correct`, `residual_dropout_zero_io_correct`), single-block
  (`residual_block_run`, `residual_block_traceSafe`, `residual_block_flattenOk`), and
  whole-grid `Kernel.GridLaunchedOrdinary` correctness (`residual_grid`,
  `residual_dropout_zero_grid`) over `numBlocks` blocks of size `B`.
- [tilelang/residual.py](tilelang/residual.py), [tilelang/Kernels.lean](tilelang/Kernels.lean),
  [tilelang/Correct.lean](tilelang/Correct.lean), and
  [tilelang/test_residual.py](tilelang/test_residual.py):
  parameterized TileLang kernel `residual_add(X, Y, N)` (`TL_ENABLE_FAST_MATH: False`) bound
  via `Program.bind` for any `N ≤ 2^31`, AST correspondence checker with mutation self-tests,
  per-CTA `Program.evalFloatThread` correctness (`residual_add_cta`), arbitrary-order
  whole-grid composition (`residual_add_grid`, `residual_add_dropout_zero_grid`), and negative
  control (`sub_expr_fails_spec`).
- [Check.lean](Check.lean): cross-frontend agreement (`triton_and_tilelang_agree_on_spec`,
  under `RoundingModel.triv`), closed multi-block/multi-CTA concrete witnesses
  (`witness_triton_grid`, `witness_tilelang_grid`), conditional asymmetric TileLang
  specialization (`witness_tilelang_grid_asymmetric`, which takes `s`/`hx`/`hy` as
  hypotheses because the Lean kernel cannot reduce ``(`X).toString ≠ (`Y).toString``),
  negative controls (`witness_triton_sub_fails`, `witness_dropout_p0_vs_pos`), and
  `#axiomsClean` / `#print_trust_assumptions` audits. Note that `witness_tilelang_grid`
  uses offset-keyed `tlInput4` (`X = Y`), so it alone does not distinguish `X[b] + Y[b]`
  from `X[b] + X[b]` or `2 * Y[b]` (the universal `residual_add_grid` rules those out).

## Claim boundaries

- Real-arithmetic semantics: Triton executes over exact reals; TileLang evaluates floating
  expressions over exact reals with store rounding abstracted via `RoundingModel R`.
  Cross-frontend agreement (`triton_and_tilelang_agree_on_spec`) holds only under
  `RoundingModel.triv`.
- Dropout at `p = 0` is proved for the specification's own dropout model
  (`bernoulliKeep p u := decide (p ≤ u)`, same distribution as PyTorch's `u < 1 - p`,
  with only its `p = 0` behavior relied on), not for PyTorch's runtime.
- IEEE-754 floating-point rounding error bounds are tracked separately (#1677–#1691).
- Non-zero dropout (`p > 0`) is tracked separately under K-N.16 (#213) and K-N.28 (#225).
- No claim is made about GPU hardware execution or PyTorch's runtime RNG stream.

## Validation

~~~sh
lake build NanoGPTResidual
python3 -B bench/nanogpt/residual/tilelang/test_residual.py --self-test
~~~
