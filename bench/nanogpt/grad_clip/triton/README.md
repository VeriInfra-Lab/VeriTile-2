# Triton gradient clipping for nanoGPT

The caller passes parameters after any loss-scale unscaling. The operation
returns the pre-clip global L2 norm and updates each present gradient using
the same coefficient. The shared exact-real spec uses the pinned coefficient
min(1, max_norm / (norm + 1e-6)).
[nanoGPT call site](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L307-L309)
· [PyTorch v2.8.0 reference](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/nn/utils/clip_grad.py#L133-L159)
· [Decided acceptance boundary (tier A)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/218#issuecomment-7345189892)

The launcher accepts contiguous, nonoverlapping FP32 gradients on one CUDA
device. Logical lengths may differ. It skips absent gradients and
dispatches no CTAs for a zero-length tensor. The signed-32-bit launch bounds
and the nonnegative finite FP32 threshold are checked before writing. Inputs
must have finite FP32 sums of squares; outside this finite precondition,
`tl.minimum` and `torch.clamp` may differ on NaN. The supported operation is L2.
The proof interprets arithmetic over the reals. The runtime accumulates and
scales in FP32, and the Python comparison checks that path against the fixed
PyTorch release.

Each first-pass CTA stores a masked sum of squares in its assigned scratch
slot. The same kernel sums groups of slots at each subsequent pass.
The scalar kernel writes the norm and coefficient before any scale CTA
launches. Each reduce grid, the 1-CTA coefficient launch, and each scale grid
are proved over the shared `Kernel.GridLaunchedOrdinary` surface (existence,
every ordinary grid launch, and cell-for-cell agreement with `runGrid` for
reduce/scale and `exec` for coefficient). Because `GridLaunchedOrdinary` runs
every CTA from the launch state and does not track read footprints, the
standalone per-grid theorems omit non-aliasing hypotheses and do not model
aliased hardware runs; the composed multi-launch theorems (`clip_ordinary_*`
over `AlgorithmExecution` of `clipStages`, and `clip_correct` over `runClip`)
require injective `regions` (no aliasing). The Python host loop in
`grad_clip.py` is matched to that multi-launch schedule by hand. The proof covers all valid lanes, the
common precomputed coefficient, and the memory frame outside live inputs and
the internal scratch and result buffers. The identity theorem includes the
equality boundary at norm + 1e-6 = max_norm. The regression checks actual
shrinkage when the norm lies strictly between max_norm - 1e-6 and max_norm.

## Validation

~~~sh
lake build NanoGPTGradClip
python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/grad_clip/triton --check
~~~

The runtime tests require PyTorch 2.8.0, Triton 3.4.0 and NumPy. On a
machine with no CUDA device, run the Triton CPU interpreter.

~~~sh
TRITON_INTERPRET=1 python3 -B bench/nanogpt/grad_clip/triton/test_grad_clip.py
~~~
