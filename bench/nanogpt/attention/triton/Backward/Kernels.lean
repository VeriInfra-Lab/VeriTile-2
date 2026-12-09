-- Source: VeriInfra-Lab/VeriTile-2@97d72bffcdf4cd5e50268b0efc4dbe39db3a08fd VeriTile/Examples/FlashAttention1/Backward.lean:423-467
-- Licence: MIT
-- Changes: transcribed to Lean; typed quotation of the FP32 Python Triton body
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.ImplicitAtomicAdd

namespace VeriTile.Bench.NanoGPT.Attention.Backward
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("qReg", .fp32), ("kReg", .fp32), ("vReg", .fp32), ("dOReg", .fp32),
    ("lseReg", .fp32), ("dQReg", .fp32), ("dKReg", .fp32), ("dVReg", .fp32)]
  scalars := [("scale", .fp32)]
  constexpr := ["M", "D", "Bk", "N_CTX"]
  readPorts := ["qReg", "kReg", "vReg", "dOReg", "lseReg", "dQReg"]
  writePorts := ["dQReg", "dKReg", "dVReg"]

def causal_backward (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName) (scale : ℝ)
    (M D Bk N_CTX : Nat) : ComputeKernel :=
  with_triton_call signature call_args [scale := scale] in triton {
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
  }

end VeriTile.Bench.NanoGPT.Attention.Backward
