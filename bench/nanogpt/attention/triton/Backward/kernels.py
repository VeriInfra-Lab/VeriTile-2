# Source: VeriInfra-Lab/VeriTile-2@97d72bffcdf4cd5e50268b0efc4dbe39db3a08fd VeriTile/Examples/FlashAttention1/Backward.lean:423-467
# Licence: MIT
# Changes: rewritten as a minimal example; FP32 Python Triton port with a per-head square zero-dropout SDPA launch
import math

import torch
import triton
import triton.language as tl


@triton.jit
def causal_backward(qReg, kReg, vReg, dOReg, lseReg, dQReg, dKReg, dVReg, scale,
                    M: tl.constexpr, D: tl.constexpr, Bk: tl.constexpr, N_CTX: tl.constexpr):
    block_n = tl.program_id(0)
    offs_m = tl.arange(0, M)
    offs_b = block_n * Bk + tl.arange(0, Bk)
    offs_n = tl.arange(0, N_CTX)
    offs_d = tl.arange(0, D)

    q_ptrs = offs_m[:, None] * D + offs_d[None, :]
    do_ptrs = offs_m[:, None] * D + offs_d[None, :]
    k_block_ptrs = offs_b[:, None] * D + offs_d[None, :]
    v_block_ptrs = offs_b[:, None] * D + offs_d[None, :]
    k_all_ptrs = offs_n[:, None] * D + offs_d[None, :]
    v_all_ptrs = offs_n[:, None] * D + offs_d[None, :]

    q = tl.load(qReg + q_ptrs)
    dO = tl.load(dOReg + do_ptrs)
    lse = tl.load(lseReg + offs_m)
    k_block = tl.load(kReg + k_block_ptrs)
    v_block = tl.load(vReg + v_block_ptrs)
    k_all = tl.load(kReg + k_all_ptrs)
    v_all = tl.load(vReg + v_all_ptrs)

    scores_all_raw = tl.dot(q, tl.trans(k_all)) * scale
    causal_all = offs_m[:, None] >= offs_n[None, :]
    scores_all = tl.where(causal_all, scores_all_raw, float("-inf"))
    p_all = tl.exp(scores_all - lse[:, None])
    dP_all = tl.dot(dO, tl.trans(v_all))
    corr = tl.sum(p_all * dP_all, axis=1)

    scores_block_raw = tl.dot(q, tl.trans(k_block)) * scale
    causal_block = offs_m[:, None] >= offs_b[None, :]
    scores_block = tl.where(causal_block, scores_block_raw, float("-inf"))
    p_block = tl.exp(scores_block - lse[:, None])
    dV_block = tl.dot(tl.trans(p_block), dO)
    dP_block = tl.dot(dO, tl.trans(v_block))
    dS_block = p_block * (dP_block - corr[:, None])
    dQ_part = tl.dot(dS_block, k_block) * scale
    dK_block = tl.dot(tl.trans(dS_block), q) * scale

    tl.atomic_add(dQReg + q_ptrs, dQ_part)
    tl.store(dKReg + k_block_ptrs, dK_block)
    tl.store(dVReg + v_block_ptrs, dV_block)


def backward(q, k, v, dout):
    """Gradients of square causal SDPA for FP32 [batch, head, token, feature] with dropout disabled.

    Each (batch, head) slice is one launch with one program per key/value block. Every program
    reads the whole query sequence, so the token count and head width must be powers of two.
    """
    if q.ndim != 4 or any(t.shape != q.shape for t in (k, v, dout)) or min(q.shape) <= 0:
        raise ValueError("q, k, v and dout must have the same nonempty four-dimensional shape")
    if any(t.dtype != torch.float32 or t.device != q.device for t in (q, k, v, dout)):
        raise ValueError("q, k, v and dout must be FP32 on the same device")
    batch, heads, tokens, width = q.shape
    if tokens & (tokens - 1) or width & (width - 1):
        raise ValueError("the token count and head width must be powers of two")
    scale = 1 / math.sqrt(width)
    # The kernel takes the causal log-sum-exp of each query row; the forward kernel does not store it.
    future = torch.ones(tokens, tokens, dtype=torch.bool, device=q.device).triu(diagonal=1)
    lse = torch.logsumexp((q @ k.transpose(-2, -1) * scale).masked_fill(future, float("-inf")), dim=-1)
    dq = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
    dk = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dv = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    bk = min(16, tokens)
    for b in range(batch):
        for h in range(heads):
            causal_backward[(tokens // bk,)](
                q[b, h].contiguous(), k[b, h].contiguous(), v[b, h].contiguous(),
                dout[b, h].contiguous(), lse[b, h].contiguous(), dq[b, h], dk[b, h], dv[b, h],
                scale, tokens, width, bk, tokens,
            )
    return dq, dk, dv
