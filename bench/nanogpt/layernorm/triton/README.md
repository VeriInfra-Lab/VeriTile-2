# nanoGPT LayerNorm

`layernorm.forward(x, weight, bias=None)` returns the affine output and one mean
and reciprocal standard deviation per row. `layernorm.backward(dy, x, weight,
mean, rstd, has_bias)` returns the input and weight gradients, and a bias gradient
only when the forward had a bias. Pass the statistics from that forward. Both
entry points take contiguous FP32 tensors on a common device. The last dimension
has 1–65536 features. Leading dimensions are flattened into rows; empty batches
return empty outputs and zero parameter gradients.

The [pinned nanoGPT call](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L18-L27)
uses population variance and ε = 1/100000. [Kernels.lean](Kernels.lean) contains
the three native Triton bodies. The source checker compares them to the actual
Python functions, including the bias branches, the masks, the 64-bit indices
and the parameter-gradient loop. The runtime row count uses the integer ABI selected by Triton for the host value. The LayerNorm real-semantics results refer
to the dtype-erased projections of those bodies.

[RowKernels.lean](RowKernels.lean) proves the forward output, both saved
statistics and the input gradient. The forward pads to a power-of-two block
and masks values again after centering. The proof covers all logical widths
that fit in the block, including 768 features in 1024 lanes, and both choices
of bias. The dx proof consumes the two saved statistics from its input memory.
[AffineKernel.lean](AffineKernel.lean) proves execution of the quoted parameter-gradient
kernel, including masked rows in the last chunk, both output stores, and preservation of
the old bias buffer when bias is disabled. The mathematical derivative and parameter sums are in
[Backward.lean](Backward.lean) and [Reductions.lean](Reductions.lean).

[Spec.lean](../Spec.lean) also exposes the imported regional FusedLayerNorm
reference. Its sequential grid theorem covers row orders that visit every row.
The source-level statements in RowKernels use the actual masked implementation
that nanoGPT launches. The numerical test compares all outputs to PyTorch
autograd on the Triton CPU interpreter.

From the repository root, run the two commands registered in the central gate:

```bash
lake build NanoGPTLayerNorm
bash bench/nanogpt/layernorm/triton/check.sh
```

With Python 3.11, Triton 3.5.1, NumPy 2.4.6 and CPU PyTorch 2.9.1, run:

```bash
TRITON_INTERPRET=1 python bench/nanogpt/layernorm/triton/test_layernorm.py -v
```

To reproduce the mean-gradient negative, copy the two Python files to a temporary
directory, change `g - mean_g - z * mean_gz` to `g - z * mean_gz` in that copy,
and run `test_layernorm.py LayerNormTest.test_input_gradient_cancels_on_a_constant_row`
with the same interpreter. All seven values of dx change from zero to about 316.23.
