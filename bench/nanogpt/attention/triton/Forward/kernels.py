# Source: VeriInfra-Lab/VeriTile-2@d211322c0963df6b23bf000550fb2447aedacf65 VeriTile/Examples/FlashAttention1/Common/Kernels.lean:433-498
# Licence: MIT
# Changes: rewritten as a minimal example; FP32 Python Triton port with a square zero-dropout SDPA launch
import math

import torch
import triton
import triton.language as tl


@triton.jit
def causal_forward(qReg, kReg, vReg, outReg, scale,
                  M: tl.constexpr, Bd: tl.constexpr, Bk: tl.constexpr, numKVBlocks: tl.constexpr,
                  S_q: tl.constexpr, S_k: tl.constexpr, D: tl.constexpr, stride_qb: tl.constexpr,
                  stride_qh: tl.constexpr, stride_qs: tl.constexpr, stride_qd: tl.constexpr,
                  stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr,
                  stride_kd: tl.constexpr, stride_vb: tl.constexpr, stride_vh: tl.constexpr,
                  stride_vn: tl.constexpr, stride_vd: tl.constexpr, stride_ob: tl.constexpr,
                  stride_oh: tl.constexpr, stride_om: tl.constexpr, stride_od: tl.constexpr):
    pid_qb = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    q_base_off = pid_b * stride_qb + pid_h * stride_qh
    k_base_off = pid_b * stride_kb + pid_h * stride_kh
    v_base_off = pid_b * stride_vb + pid_h * stride_vh
    o_base_off = pid_b * stride_ob + pid_h * stride_oh

    offs_m = pid_qb * M + tl.arange(0, M)
    offs_d = tl.arange(0, Bd)

    q_ptrs = q_base_off + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd
    q_seq_mask = (offs_m[:, None] + offs_d[None, :] * 0) < S_q
    q_d_mask = (offs_m[:, None] * 0 + offs_d[None, :]) < D
    q_mask = q_seq_mask & q_d_mask
    q = tl.load(qReg + q_ptrs, mask=q_mask, other=0)

    m_i = tl.full([M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M], tl.float32)
    o_acc = tl.zeros([M, Bd], tl.float32)

    for n in range(numKVBlocks):
        offs_n = n * Bk + tl.arange(0, Bk)
        k_ptrs = k_base_off + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = v_base_off + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        kv_seq_mask = (offs_n[:, None] + offs_d[None, :] * 0) < S_k
        kv_d_mask = (offs_n[:, None] * 0 + offs_d[None, :]) < D
        kv_mask = kv_seq_mask & kv_d_mask
        k = tl.load(kReg + k_ptrs, mask=kv_mask, other=0)
        v = tl.load(vReg + v_ptrs, mask=kv_mask, other=0)

        scores_raw = tl.dot(q, tl.trans(k)) * scale
        causal = offs_m[:, None] >= offs_n[None, :]
        causal_scores = tl.where(causal, scores_raw, float("-inf"))
        score_mask = (offs_m[:, None] * 0 + offs_n[None, :]) < S_k
        scores = tl.where(score_mask, causal_scores, float("-inf"))
        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_new = alpha * l_i + tl.sum(p, axis=1)
        o_acc = alpha[:, None] * o_acc + tl.dot(p, v)
        m_i = m_new
        l_i = l_new

    out = o_acc / l_i[:, None]
    o_ptrs = o_base_off + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    o_seq_mask = (offs_m[:, None] + offs_d[None, :] * 0) < S_q
    o_d_mask = (offs_m[:, None] * 0 + offs_d[None, :]) < D
    o_mask = o_seq_mask & o_d_mask
    tl.store(outReg + o_ptrs, out, mask=o_mask)


def forward(q, k, v):
    """Square causal SDPA for FP32 [batch, head, token, feature] with dropout disabled."""
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or min(q.shape) <= 0:
        raise ValueError("q, k and v must have the same nonempty four-dimensional shape")
    if any(t.dtype != torch.float32 or t.device != q.device for t in (q, k, v)):
        raise ValueError("q, k and v must be FP32 on the same device")
    batch, heads, tokens, width = q.shape
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    m = bk = 16
    bd = max(16, triton.next_power_of_2(width))
    causal_forward[(triton.cdiv(tokens, m), heads, batch)](
        q, k, v, out, 1 / math.sqrt(width), m, bd, bk, triton.cdiv(tokens, bk),
        tokens, tokens, width, *q.stride(), *k.stride(), *v.stride(), *out.stride(),
    )
    return out
