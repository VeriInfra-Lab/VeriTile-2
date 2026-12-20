"""Cross-entropy forward and backward kernels in TileLang for nanoGPT (#215).

Matches nanoGPT's `F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)`
with default `reduction='mean'` (`bench/nanogpt/cross_entropy/Spec.lean`).

Structure:
- Stage 1 (`cross_entropy_row_fwd`): one CTA per row `i < N`. Copies `Logits[i, 0:V]`
  into fragment `x_f` (`T.copy`), finds the row maximum (`T.reduce_max`), computes
  shifted exponentials via `T.exp2((x_f[c] - m_f[0]) * Consts[0])` in `T.Parallel(V)`
  (where `Consts = [1 / ln 2, ln 2]`), sums exponentials (`T.reduce_sum`), extracts the
  target logit via `T.Parallel(V)` + `T.reduce_sum`, writes `Lse[i]` and `Active[i]`
  (`1.0` if active else `0.0`), and returns `RowLoss` (`0.0` when `Targets[i] == -1`).
- Stage 2 (`cross_entropy_mean`): single CTA reducing `RowLoss[0..N)` and `Active[0..N)`
  via `T.copy` + `T.reduce_sum`, writing `ActiveCount[0]` and returning
  `Out[0] = total_loss / total_cnt` when `total_cnt > 0.0` else `0.0`.
  When all rows are ignored (`ActiveCount[0] == 0.0`), `Spec.forward` is `none`.
- Stage 3 (`cross_entropy_bwd`): one CTA per row `i < N`. Copies `Logits[i, 0:V]` into
  `x_f`, reads saved `Lse[i]`, `ActiveCount[0]`, and `DLoss[0]`, computes
  `((softmax(x_i)_c - 1_{c == target}) * scale)` on active rows and `0.0` on ignored rows
  or all-ignored batches (`ActiveCount[0] == 0.0`) inside `T.Parallel(V)`, and copies
  `dx_f` back to `DLogits[i, 0:V]`.
- Negative control (`cross_entropy_mean_count_all`): counts all `N` rows via
  `T.fill(ones_f, 1)` + `T.reduce_sum` instead of `Active`, dividing by `N` instead of
  `activeCount`. Strictly disagrees with `Spec.forward` and `Spec.backward` whenever
  ignored rows are present in a batch with active rows (`V >= 2`).

No claim is made about IEEE-754 rounding of host constants or GPU execution.
"""
import math

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def cross_entropy_row_fwd(Logits, Targets, Consts, Active, Lse, N, V):
    Logits: T.Tensor([N, V], T.float32)
    Targets: T.Tensor([N], T.int64)
    Consts: T.Tensor([2], T.float32)
    Active: T.Tensor([N], T.float32)
    Lse: T.Tensor([N], T.float32)
    RowLoss = T.empty([N], T.float32)
    with T.Kernel(N, threads=128) as i:
        x_f = T.alloc_fragment([V], T.float32)
        e_f = T.alloc_fragment([V], T.float32)
        y_f = T.alloc_fragment([V], T.float32)
        m_f = T.alloc_fragment([1], T.float32)
        s_f = T.alloc_fragment([1], T.float32)
        yv_f = T.alloc_fragment([1], T.float32)
        T.copy(Logits[i, 0:V], x_f)
        T.reduce_max(x_f, m_f, dim=0)
        for c in T.Parallel(V):
            e_f[c] = T.exp2((x_f[c] - m_f[0]) * Consts[0])
        T.reduce_sum(e_f, s_f, dim=0)
        for c in T.Parallel(V):
            y_f[c] = x_f[c] if c == Targets[i] else 0.0
        T.reduce_sum(y_f, yv_f, dim=0)
        lse = T.log2(s_f[0]) * Consts[1] + m_f[0]
        is_active = Targets[i] != -1
        Lse[i] = lse
        RowLoss[i] = (lse - yv_f[0]) if is_active else 0.0
        Active[i] = 1.0 if is_active else 0.0
    return RowLoss


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def cross_entropy_mean(RowLoss, Active, ActiveCount, N):
    RowLoss: T.Tensor([N], T.float32)
    Active: T.Tensor([N], T.float32)
    ActiveCount: T.Tensor([1], T.float32)
    Out = T.empty([1], T.float32)
    with T.Kernel(1, threads=128) as bx:
        loss_f = T.alloc_fragment([N], T.float32)
        cnt_f = T.alloc_fragment([N], T.float32)
        total_loss = T.alloc_fragment([1], T.float32)
        total_cnt = T.alloc_fragment([1], T.float32)
        T.copy(RowLoss, loss_f)
        T.copy(Active, cnt_f)
        T.reduce_sum(loss_f, total_loss, dim=0)
        T.reduce_sum(cnt_f, total_cnt, dim=0)
        ActiveCount[0] = total_cnt[0]
        Out[0] = (total_loss[0] / total_cnt[0]) if total_cnt[0] > 0.0 else 0.0
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def cross_entropy_bwd(Logits, Targets, Lse, DLoss, ActiveCount, Consts, N, V):
    Logits: T.Tensor([N, V], T.float32)
    Targets: T.Tensor([N], T.int64)
    Lse: T.Tensor([N], T.float32)
    DLoss: T.Tensor([1], T.float32)
    ActiveCount: T.Tensor([1], T.float32)
    Consts: T.Tensor([2], T.float32)
    DLogits = T.empty([N, V], T.float32)
    with T.Kernel(N, threads=128) as i:
        x_f = T.alloc_fragment([V], T.float32)
        dx_f = T.alloc_fragment([V], T.float32)
        T.copy(Logits[i, 0:V], x_f)
        target = Targets[i]
        lse = Lse[i]
        cnt = ActiveCount[0]
        dloss = DLoss[0]
        is_active = target != -1
        scale = (dloss / cnt) if cnt > 0.0 else 0.0
        for c in T.Parallel(V):
            prob = T.exp2((x_f[c] - lse) * Consts[0])
            one_hot = 1.0 if c == target else 0.0
            dx_f[c] = ((prob - one_hot) * scale) if is_active else 0.0
        T.copy(dx_f, DLogits[i, 0:V])
    return DLogits


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def cross_entropy_mean_count_all(RowLoss, ActiveCount, N):
    RowLoss: T.Tensor([N], T.float32)
    ActiveCount: T.Tensor([1], T.float32)
    Out = T.empty([1], T.float32)
    with T.Kernel(1, threads=128) as bx:
        loss_f = T.alloc_fragment([N], T.float32)
        ones_f = T.alloc_fragment([N], T.float32)
        total_loss = T.alloc_fragment([1], T.float32)
        total_cnt = T.alloc_fragment([1], T.float32)
        T.copy(RowLoss, loss_f)
        T.fill(ones_f, 1)
        T.reduce_sum(loss_f, total_loss, dim=0)
        T.reduce_sum(ones_f, total_cnt, dim=0)
        ActiveCount[0] = total_cnt[0]
        Out[0] = total_loss[0] / total_cnt[0]
    return Out


def cross_entropy_forward_backward(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dloss: torch.Tensor | None = None,
):
    """Run the three TileLang cross-entropy stages in order (`ignore_index = -1`).

    Returns `(out, active_count, d_logits)`. When `active_count == 0`, `Spec.forward`
    is `none` (all-ignored batch) and `d_logits` is identically zero.
    """
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must have shape (N, V) and targets shape (N,)")
    if logits.dtype != torch.float32 or targets.dtype != torch.int64:
        raise ValueError("expected float32 logits and int64 targets")
    if not logits.is_contiguous() or not targets.is_contiguous():
        raise ValueError("logits and targets must be contiguous")
    n, v = logits.shape
    if n <= 0 or v <= 0:
        raise ValueError("batch size N and vocabulary size V must be positive")
    if n >= (1 << 31) or v >= (1 << 31):
        raise ValueError("N and V must fit in signed int32")
    if dloss is None:
        dloss = torch.ones((1,), dtype=torch.float32, device=logits.device)
    else:
        if dloss.shape != (1,) or dloss.dtype != torch.float32 or not dloss.is_contiguous():
            raise ValueError("dloss must be a contiguous float32 tensor of shape (1,)")

    ln2 = math.log(2.0)
    consts = logits.new_tensor([1.0 / ln2, ln2], dtype=torch.float32)
    active = torch.empty((n,), dtype=torch.float32, device=logits.device)
    lse = torch.empty((n,), dtype=torch.float32, device=logits.device)
    active_count = torch.empty((1,), dtype=torch.float32, device=logits.device)

    row_loss = cross_entropy_row_fwd(logits, targets, consts, active, lse, n, v)
    out = cross_entropy_mean(row_loss, active, active_count, n)
    d_logits = cross_entropy_bwd(logits, targets, lse, dloss, active_count, consts, n, v)
    return out, active_count, d_logits
