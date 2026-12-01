"""One nanoGPT grouped AdamW update. Arrays are contiguous FP32 tensors."""
import math
import operator

import torch
import triton
import triton.language as tl


@triton.jit
def adamw_kernel(theta, gradient, first, second, lr, decay, beta1, beta2, corr1, corr2, eps):
    i = tl.program_id(0)
    p = tl.load(theta + i)
    g = tl.load(gradient + i)
    m = tl.load(first + i)
    v = tl.load(second + i)
    m1 = beta1 * m + (1.0 - beta1) * g
    v1 = beta2 * v + (1.0 - beta2) * (g * g)
    p1 = p * (1.0 - lr * decay) - lr * (m1 / corr1) / (tl.sqrt(v1 / corr2) + eps)
    tl.store(theta + i, p1)
    tl.store(first + i, m1)
    tl.store(second + i, v1)


def step_(theta, gradient, first, second, *, step, lr, betas, eps, weight_decay):
    """Update theta, first and second in-place. Step counts from one.

    nanoGPT groups parameters by the number of dimensions before flattening.
    The two bias corrections use the current step supplied by the optimizer.
    The real-valued specification assumes a nonnegative second moment and
    a nonzero corrected denominator when epsilon is zero.
    """
    step = operator.index(step)
    beta1, beta2 = betas
    if step < 1 or not all(math.isfinite(value) for value in (lr, weight_decay, beta1, beta2, eps)):
        raise ValueError("expected a positive step and finite optimizer options")
    if lr < 0 or weight_decay < 0 or eps < 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError("invalid AdamW learning rate, weight decay, betas or epsilon")
    tensors = (theta, gradient, first, second)
    if any(t.shape != theta.shape or t.device != theta.device or
           t.dtype != torch.float32 or not t.is_contiguous() for t in tensors):
        raise ValueError("expected equally shaped contiguous FP32 tensors on one device")
    if theta.numel() == 0:
        return
    starts = sorted(t.data_ptr() for t in tensors)
    size = theta.numel() * theta.element_size()
    if any(left + size > right for left, right in zip(starts, starts[1:])):
        raise ValueError("expected disjoint parameter, gradient and moment buffers")
    decay = weight_decay if theta.ndim >= 2 else 0.0
    adamw_kernel[(theta.numel(),)](
        theta, gradient, first, second, lr, decay, beta1, beta2,
        1.0 - beta1 ** step, 1.0 - beta2 ** step, eps, enable_fp_fusion=False,
    )
