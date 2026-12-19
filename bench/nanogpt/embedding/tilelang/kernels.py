"""TileLang kernels for nanoGPT's token and position embedding (K-N.3, #200).

Written for this ticket; no third-party source. `Kernels.lean` transcribes both
`@tilelang.jit` kernels verbatim in `tilelang { ... }` quotations, and
`check_correspondence.py` verifies exact Python-to-Lean AST and typed
round-trip correspondence.

Semantics follow the shared signed specification `bench/nanogpt/embedding/Spec.lean`
and nanoGPT `3adf61e` `model.py`:
- Forward (`L179`): `out[n, c] = wte[ids[n], c] + wpe[n % T_seq, c]`
- Backward (`L138` tied `wte.weight = lm_head.weight`):
  scatter-add of `dOut[n, c]` into `dWte[ids[n], c]` (starting from `dLmHead`
  for tied weights, or zero for untied `wteGrad`) and `dWpe[n % T_seq, c]` via
  `T.atomic_add`, handling repeated token IDs and position wrap-around cleanly.

Token IDs must lie in `[0, V)` (`Spec.IdsInRange`). The Lean proofs in
`Correct.lean` cover real-arithmetic semantics (with store rounding abstracted
by `RoundingModel` on forward and exact real atomic addition via signed A5.6
`VeriTile.TileLang.Ops.atomicRMW` in S3 `VeriTile.Dist.Exec` on backward); no
claim is made about IEEE-754 rounding error or GPU runtime execution.
"""
from __future__ import annotations

import tilelang
import tilelang.language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def embedding_forward(Idx, Wte, Wpe, N, T_seq, V, C):
    Idx: T.Tensor([N], T.int64)
    Wte: T.Tensor([V, C], T.float32)
    Wpe: T.Tensor([T_seq, C], T.float32)
    Out = T.empty([N, C], T.float32)
    with T.Kernel(N, C, threads=1) as (n, c):
        tok = Idx[n]
        pos = n % T_seq
        Out[n, c] = Wte[tok, c] + Wpe[pos, c]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def embedding_backward(N, T_seq, V, C):
    @T.prim_func
    def main(
        Idx: T.Tensor([N], T.int64),
        dOut: T.Tensor([N, C], T.float32),
        dWte: T.Tensor([V, C], T.float32),
        dWpe: T.Tensor([T_seq, C], T.float32),
    ):
        with T.Kernel(N, C, threads=1) as (n, c):
            tok = Idx[n]
            pos = n % T_seq
            g = dOut[n, c]
            T.atomic_add(dWte[tok, c], g)
            T.atomic_add(dWpe[pos, c], g)

    return main


def embedding_forward_launch(idx, wte, wpe):
    """Host wrapper launching `embedding_forward` on contiguous PyTorch tensors."""
    import torch

    if idx.dtype != torch.int64:
        raise ValueError("expected int64 token IDs")
    if wte.dtype != torch.float32 or wpe.dtype != torch.float32:
        raise ValueError("expected float32 embedding tables")
    if idx.ndim != 2:
        raise ValueError("expected idx of shape (B, T)")
    B, T_seq = idx.shape
    V, C = wte.shape
    if wpe.shape != (T_seq, C):
        raise ValueError("expected wpe of shape (T, C)")
    if T_seq <= 0 or T_seq >= (1 << 31):
        raise ValueError("T_seq must satisfy 0 < T_seq < 2**31")
    N = B * T_seq
    if N > (1 << 31) or C > (1 << 31):
        raise ValueError("grid extents exceed TileLang int32 limit 2**31")
    if N == 0 or C == 0:
        return torch.empty((B, T_seq, C), dtype=torch.float32, device=wte.device)
    flat_idx = idx.contiguous().view(N)
    if bool((flat_idx < 0).any() or (flat_idx >= V).any()):
        raise ValueError("token IDs violate Spec.IdsInRange [0, V)")
    out = embedding_forward(flat_idx, wte.contiguous(), wpe.contiguous(), N, T_seq, V, C)
    return out.view(B, T_seq, C)


def embedding_backward_launch(idx, dout, dwte, dwpe):
    """Host wrapper launching `embedding_backward` in-place on `dwte` and `dwpe`.

    On entry `dwte` holds `dLmHead` (for tied weights, `Spec.wteGradTied`) or zeros
    (for untied `Spec.wteGrad`), and `dwpe` holds zeros (for `Spec.wpeGrad`).
    """
    import torch

    if idx.dtype != torch.int64:
        raise ValueError("expected int64 token IDs")
    if (
        dout.dtype != torch.float32
        or dwte.dtype != torch.float32
        or dwpe.dtype != torch.float32
    ):
        raise ValueError("expected float32 gradient tensors")
    if idx.ndim != 2:
        raise ValueError("expected idx of shape (B, T)")
    B, T_seq = idx.shape
    V, C = dwte.shape
    if dout.shape != (B, T_seq, C) or dwpe.shape != (T_seq, C):
        raise ValueError("gradient tensor shape mismatch")
    if T_seq <= 0 or T_seq >= (1 << 31):
        raise ValueError("T_seq must satisfy 0 < T_seq < 2**31")
    N = B * T_seq
    if N > (1 << 31) or C > (1 << 31):
        raise ValueError("grid extents exceed TileLang int32 limit 2**31")
    if N == 0 or C == 0:
        return dwte, dwpe
    flat_idx = idx.contiguous().view(N)
    if bool((flat_idx < 0).any() or (flat_idx >= V).any()):
        raise ValueError("token IDs violate Spec.IdsInRange [0, V)")
    kernel = embedding_backward(N, T_seq, V, C)
    kernel(flat_idx, dout.contiguous().view(N, C), dwte, dwpe)
    return dwte, dwpe
