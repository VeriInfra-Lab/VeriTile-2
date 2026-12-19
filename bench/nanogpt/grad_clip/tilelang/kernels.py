"""TileLang L2 gradient clipping for contiguous FP32 nanoGPT gradients.

Reference implementation of PyTorch / nanoGPT `clip_grad_norm_` at norm type 2
(`train.py` at `karpathy/nanoGPT@3adf61e`, `bench/nanogpt/grad_clip/Spec.lean`,
issue #219).

Device kernels (all compiled with `TL_ENABLE_FAST_MATH: False`):
- `reduce_tile`: CTA-level tile reduction over a 1D tensor into `Partial[BASE + pid]`.
  With `SQUARE=True`, computes the per-tile sum of squares for Pass 1 over each
  present gradient tensor; with `SQUARE=False`, sums partial tile sums during
  Pass 2+ tree reductions. Uses `T.alloc_fragment`, `T.clear`, `T.Parallel`,
  `T.reduce_sum`, and `T.copy`.
- `coefficient`: single-CTA kernel reading `Total[0]` (global sum of squares) and
  `MaxNorm[0]`, writing `Norm[0] = Total[0] ** 0.5` and returning
  `Coeff[0] = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6))`.
- `scale`: CTA-level in-place gradient scaling `Grad[i] = Coeff[0] * Grad[i]`
  guarded by `pid * BLOCK + i < N` inside `T.Parallel(BLOCK)`.

The Lean proofs in `Kernels.lean`, `Correct.lean`, and `Check.lean` cover exact
real semantics against `VeriTile.Bench.NanoGPT.GradClip` (`Spec.lean`).
`coefficient` is proved directly through `Program.evalFloatThread`; `reduce_tile`
and `scale` are proved on a composed signed-A5 contract model (`clearContract`,
`Parallel`, `reduceContract .sum`, `copyContract`, `writeContract`) tied to the
quoted `Program` AST (`accepted`, `fastMath`, `bind`, `expand`, `tileOps`,
`loops`). No claim is made about IEEE-754 rounding or GPU execution.
"""
import math

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def reduce_tile(N, BLOCK, BASE, NUM_BLOCKS, OUT_LEN, SQUARE):
    @T.prim_func
    def main(
        X: T.Tensor([N], T.float32),
        Partial: T.Tensor([OUT_LEN], T.float32),
    ):
        with T.Kernel(NUM_BLOCKS, threads=128) as pid:
            tile = T.alloc_fragment([BLOCK], T.float32)
            acc = T.alloc_fragment([1], T.float32)
            T.clear(tile)
            for i in T.Parallel(BLOCK):
                if pid * BLOCK + i < N:
                    if SQUARE:
                        tile[i] = X[pid * BLOCK + i] * X[pid * BLOCK + i]
                    else:
                        tile[i] = X[pid * BLOCK + i]
            T.reduce_sum(tile, acc, dim=0)
            T.copy(acc, Partial[BASE + pid : BASE + pid + 1])
    return main


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def coefficient(Total, MaxNorm, Norm):
    Total: T.Tensor([1], T.float32)
    MaxNorm: T.Tensor([1], T.float32)
    Norm: T.Tensor([1], T.float32)
    Coeff = T.empty([1], T.float32)
    with T.Kernel(1, threads=1) as pid:
        norm = Total[0] ** 0.5
        coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6))
        Norm[0] = norm
        Coeff[0] = coeff
    return Coeff


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def scale(N, BLOCK, NUM_BLOCKS):
    @T.prim_func
    def main(
        Grad: T.Tensor([N], T.float32),
        Coeff: T.Tensor([1], T.float32),
    ):
        with T.Kernel(NUM_BLOCKS, threads=128) as pid:
            for i in T.Parallel(BLOCK):
                if pid * BLOCK + i < N:
                    Grad[pid * BLOCK + i] = Coeff[0] * Grad[pid * BLOCK + i]
    return main


@torch.no_grad()
def clip_grad_norm_(parameters, max_norm, *, block_size=1024):
    """Return the pre-clip L2 norm and scale each present gradient in-place.

    Gradients must be finite, dense, disjoint FP32 tensors on one CUDA device,
    with a finite sum of squares in FP32.
    """
    max_norm = float(max_norm)
    if not math.isfinite(max_norm) or not 0 <= max_norm <= torch.finfo(torch.float32).max:
        raise ValueError("max_norm must be nonnegative and finite in FP32")
    if type(block_size) is not int or not 2 <= block_size <= 1024 or block_size & (block_size - 1):
        raise ValueError("block_size must be a power of two in [2, 1024]")

    if isinstance(parameters, torch.Tensor):
        parameters = (parameters,)
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return torch.tensor(0.0, dtype=torch.float32)
    device = gradients[0].device
    if device.type != "cuda":
        raise ValueError("gradients must be on a CUDA device")

    tiles = []
    spans = []
    max_length = (1 << 31) - block_size
    for gradient in gradients:
        if (
            gradient.device != device
            or gradient.dtype != torch.float32
            or gradient.layout != torch.strided
            or not gradient.is_contiguous()
        ):
            raise ValueError("gradients must be contiguous FP32 tensors on one device")
        length = gradient.numel()
        if length > max_length:
            raise ValueError("gradient exceeds the signed 32-bit launch index range")
        if length:
            blocks = (length + block_size - 1) // block_size
            tiles.append((gradient, length, blocks))
            start = gradient.data_ptr()
            spans.append((start, start + length * gradient.element_size()))

    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("gradient buffers overlap")
    count = sum(blocks for _, _, blocks in tiles)
    if count > max_length:
        raise ValueError("partial buffer exceeds the signed 32-bit launch index range")
    if count == 0:
        return torch.zeros((), dtype=torch.float32, device=device)

    with torch.cuda.device(device):
        partial = torch.empty(count, dtype=torch.float32, device=device)
        base = 0
        for gradient, length, blocks in tiles:
            reduce_tile(length, block_size, base, blocks, count, True)(
                gradient.view(-1), partial
            )
            base += blocks

        while count > 1:
            blocks = (count + block_size - 1) // block_size
            output = torch.empty(blocks, dtype=torch.float32, device=device)
            reduce_tile(count, block_size, 0, blocks, blocks, False)(partial, output)
            partial, count = output, blocks

        max_norm_buf = torch.tensor([max_norm], dtype=torch.float32, device=device)
        norm_buf = torch.empty(1, dtype=torch.float32, device=device)
        coeff_buf = coefficient(partial, max_norm_buf, norm_buf)
        for gradient, length, blocks in tiles:
            scale(length, block_size, blocks)(gradient.view(-1), coeff_buf)
        return norm_buf.squeeze(0)
