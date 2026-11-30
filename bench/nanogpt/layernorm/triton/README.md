# nanoGPT LayerNorm

`layernorm.forward(x, weight, bias=None)` returns the affine output and one mean
and reciprocal standard deviation per row. `layernorm.backward(dy, x, weight,
mean, rstd, has_bias)` returns the input and weight gradients, and a bias gradient
only when the forward had a bias. Pass the statistics from that forward. Both
entry points take contiguous FP32 tensors on a common device. The last dimension
has 1–65536 features. Leading dimensions are flattened into rows; empty batches
return empty outputs and zero parameter gradients.

The [pinned nanoGPT call](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L18-L27)
uses population variance and ε = 1/100000. The imported FusedLayerNorm forward
specializes to those real values; its physical β port receives zero in the
no-bias case. The new FP32 source uses the same two-pass population statistics,
saves them for backward, skips the optional bias load, and excludes padded lanes
after centering. Thus the 768 logical features of GPT-2 small fit a 1024-lane
Triton block. One backward program owns each row of dx. A separate program owns
each weight/bias column and visits batches in 32-row chunks.

[Spec.lean](../Spec.lean) proves the original regional kernel's output on every
covering row order and imports the real masked-reduction and gradient proofs.
The latter take the derivative of the forward function in an arbitrary real
direction. The affine reductions include the last partial batch and the optional
bias result. The Python/Lean correspondence of the new kernel bodies is manual.
Numerical tests execute the Python sources in Triton's CPU interpreter against
PyTorch autograd. GPU execution and an FP32 error bound are separate checks.

From the repository root, build the proof dependencies and the public client:

```bash
lake build bench.examples.FusedLayerNorm.RealCorrect
base=bench/nanogpt/layernorm
out=.lake/build/lib/lean
mkdir -p "$out/$base/triton"
for module in triton/Backward triton/Reductions Spec; do
  lake env lean -o "$out/$base/$module.olean" "$base/$module.lean" || exit 1
done
lake env lean "$base/triton/Check.lean"
```

With Python 3.11, Triton 3.5.1, NumPy 2.4.6 and CPU PyTorch 2.9.1, run:

```bash
TRITON_INTERPRET=1 python bench/nanogpt/layernorm/triton/test_layernorm.py -v
```

To reproduce the mean-gradient negative, copy the two Python files to a temporary
directory, change `g - mean_g - z * mean_gz` to `g - z * mean_gz` in that copy,
and run `test_layernorm.py LayerNormTest.test_input_gradient_cancels_on_a_constant_row`
with the same interpreter. All seven values of dx change from zero to about 316.23.
