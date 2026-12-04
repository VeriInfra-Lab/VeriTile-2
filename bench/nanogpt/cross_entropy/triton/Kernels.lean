import VeriTile.Triton.DSL.CallSignature

/-! Exact Triton source quotations for nanoGPT cross-entropy (#214), matching
`cross_entropy.py` and verified by `jit-correspondence.json`.

Forward is a two-stage composition:
1. `cross_entropy_row_fwd_kernel`: one program per row, power-of-two
   `BLOCK_V ≥ V`, producing per-row masked loss and active indicator.
2. `cross_entropy_mean_kernel`: looped tile reduction over `N` rows
   (`N ≤ CHUNKS * TILE`), storing the active count and mean loss.
Backward (`cross_entropy_bwd_kernel`): one program per row, power-of-two
`BLOCK_V ≥ V`, producing the gradient w.r.t. logits. -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy.Source

open VeriTile Triton

def rowFwdSignature : CallSignature where
  pointers := [("Logits", .fp32), ("Targets", .i64), ("RowLoss", .fp32), ("Active", .fp32)]
  scalars := [("ignore_index", .integer)]
  constexpr := ["V", "BLOCK_V"]
  readPorts := ["Logits", "Targets"]
  writePorts := ["RowLoss", "Active"]

def cross_entropy_row_fwd_kernel (Logits Targets RowLoss Active : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) : ComputeKernel :=
  with_triton_call rowFwdSignature call_args [ignore_index := ignore_index] in triton {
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
  }

def meanSignature : CallSignature where
  pointers := [("RowLoss", .fp32), ("Active", .fp32), ("Out", .fp32), ("OutCount", .fp32)]
  scalars := [("N", .integer)]
  constexpr := ["TILE", "CHUNKS"]
  readPorts := ["RowLoss", "Active"]
  writePorts := ["Out", "OutCount"]

def cross_entropy_mean_kernel (RowLoss Active Out OutCount : RegionName)
    (N : Int) (TILE CHUNKS : Nat) : ComputeKernel :=
  with_triton_call meanSignature call_args [N := N] in triton {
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
  }

def bwdSignature : CallSignature where
  pointers := [("Logits", .fp32), ("Targets", .i64), ("DLoss", .fp32),
               ("ActiveCount", .fp32), ("DLogits", .fp32)]
  scalars := [("ignore_index", .integer)]
  constexpr := ["V", "BLOCK_V"]
  readPorts := ["Logits", "Targets", "DLoss", "ActiveCount"]
  writePorts := ["DLogits"]

def cross_entropy_bwd_kernel (Logits Targets DLoss ActiveCount DLogits : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) : ComputeKernel :=
  with_triton_call bwdSignature call_args [ignore_index := ignore_index] in triton {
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
  }

end VeriTile.Bench.NanoGPT.CrossEntropy.Source
