"""Triton cross-entropy loss kernels for nanoGPT (#214).

Written for this ticket; no third-party source. Matches nanoGPT's
`F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)`
with default `reduction='mean'`.

Structure (owner decisions 1a, 2b on #214):
- Forward is a two-stage composition:
  1. `cross_entropy_row_fwd_kernel`: one program per row `row < N`, power-of-two
     `BLOCK_V >= V` (e.g., `V = 50257 <= 65536`), computing the shifted
     log-sum-exp per-row loss (`0.0` on ignored rows) and a per-row active
     indicator (`1.0` if `target != ignore_index`, else `0.0`).
  2. `cross_entropy_mean_kernel`: reduces `RowLoss[0..N)` and `Active[0..N)`
     over `CHUNKS` tiles of size `TILE` (`N <= CHUNKS * TILE`), storing the
     active count `OutCount` and the mean loss `Out = total_loss / total_cnt`.
     When all rows are ignored (`total_cnt == 0`), `OutCount` is `0.0` and
     `Out` is `0.0 / 0.0` (`NaN` in FP32, corresponding to `none` in `Option R`).
- Backward (`cross_entropy_bwd_kernel`): one program per row `row < N`,
  power-of-two `BLOCK_V >= V`. Reads `ActiveCount` from Stage 2; writes
  `dloss * (softmax(x)_c - 1_{c == target}) / count` on active rows and `0.0`
  on ignored rows or when `count == 0`.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def cross_entropy_row_fwd_kernel(
    Logits,
    Targets,
    RowLoss,
    Active,
    ignore_index,
    V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(Targets + row)
    is_active = target != ignore_index
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V
    x0 = tl.load(Logits + row * V)
    x = tl.load(Logits + row * V + cols, mask=mask, other=x0)
    m = tl.max(x, axis=0)
    e = tl.where(mask, tl.exp(x - m), 0.0)
    s = tl.sum(e, axis=0)
    is_target = mask & (cols.to(tl.int64) == target)
    y_val = tl.sum(tl.where(is_target, x, 0.0), axis=0)
    loss = tl.where(is_active, tl.log(s) + m - y_val, 0.0)
    active_f = tl.where(is_active, 1.0, 0.0)
    tl.store(RowLoss + row, loss)
    tl.store(Active + row, active_f)


@triton.jit
def cross_entropy_mean_kernel(
    RowLoss,
    Active,
    Out,
    OutCount,
    N,
    TILE: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    lanes = tl.arange(0, TILE)
    loss_acc = tl.full([TILE], 0.0, dtype=tl.float32)
    cnt_acc = tl.full([TILE], 0.0, dtype=tl.float32)
    for chunk in range(CHUNKS):
        rr = lanes.to(tl.int64) + chunk * TILE
        live = rr < N
        loss_acc += tl.load(RowLoss + rr, mask=live, other=0.0)
        cnt_acc += tl.load(Active + rr, mask=live, other=0.0)
    total_loss = tl.sum(loss_acc, axis=0)
    total_cnt = tl.sum(cnt_acc, axis=0)
    tl.store(OutCount, total_cnt)
    tl.store(Out, total_loss / total_cnt)


@triton.jit
def cross_entropy_bwd_kernel(
    Logits,
    Targets,
    DLoss,
    ActiveCount,
    DLogits,
    ignore_index,
    V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(Targets + row)
    is_active = target != ignore_index
    count = tl.load(ActiveCount)
    dloss = tl.load(DLoss)
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V
    x0 = tl.load(Logits + row * V)
    x = tl.load(Logits + row * V + cols, mask=mask, other=x0)
    m = tl.max(x, axis=0)
    e = tl.where(mask, tl.exp(x - m), 0.0)
    s = tl.sum(e, axis=0)
    probs = e / s
    is_target = cols.to(tl.int64) == target
    row_grad = probs - tl.where(is_target, 1.0, 0.0)
    scale = tl.where(count > 0.0, dloss / count, 0.0)
    grad = tl.where(is_active, row_grad * scale, 0.0)
    tl.store(DLogits + row * V + cols, grad, mask=mask)


def cross_entropy_forward_backward(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dloss: torch.Tensor | None = None,
    *,
    ignore_index: int = -1,
    block_v: int | None = None,
    tile: int = 256,
):
    """Launch the three cross-entropy stages in `fullStages` order.

    Grid schedule:
    1. `cross_entropy_row_fwd_kernel[(N,)]`
    2. `cross_entropy_mean_kernel[(1,)]`
    3. `cross_entropy_bwd_kernel[(N,)]`
    """
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must have shape (N, V) and targets shape (N,)")
    if not logits.is_contiguous() or not targets.is_contiguous():
        raise ValueError("logits and targets must be contiguous")
    N, V = logits.shape
    if V <= 0:
        raise ValueError("vocabulary size V must be positive")
    BLOCK_V = triton.next_power_of_2(V) if block_v is None else block_v
    if BLOCK_V <= 0 or (BLOCK_V & (BLOCK_V - 1)) != 0 or V > BLOCK_V:
        raise ValueError("BLOCK_V must be a power of two with V <= BLOCK_V")
    if tile <= 0 or (tile & (tile - 1)) != 0:
        raise ValueError("tile must be a positive power of two")
    CHUNKS = max(1, triton.cdiv(N, tile))
    assert V <= BLOCK_V and (BLOCK_V & (BLOCK_V - 1)) == 0
    assert N <= CHUNKS * tile

    device = logits.device
    row_loss = torch.empty((N,), dtype=torch.float32, device=device)
    active = torch.empty((N,), dtype=torch.float32, device=device)
    out = torch.empty((1,), dtype=torch.float32, device=device)
    out_count = torch.empty((1,), dtype=torch.float32, device=device)
    d_logits = torch.empty((N, V), dtype=torch.float32, device=device)
    if dloss is None:
        dloss = torch.ones((1,), dtype=torch.float32, device=device)
    else:
        dloss = dloss.contiguous()

    cross_entropy_row_fwd_kernel[(N,)](
        logits, targets, row_loss, active, ignore_index, V=V, BLOCK_V=BLOCK_V
    )
    cross_entropy_mean_kernel[(1,)](
        row_loss, active, out, out_count, N, TILE=tile, CHUNKS=CHUNKS
    )
    cross_entropy_bwd_kernel[(N,)](
        logits, targets, dloss, out_count, d_logits, ignore_index, V=V, BLOCK_V=BLOCK_V
    )
    return out, out_count, d_logits
