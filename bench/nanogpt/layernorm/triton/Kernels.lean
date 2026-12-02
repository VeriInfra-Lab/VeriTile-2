import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL.CallSignature

/-! Exact source quotations for the three active FP32 LayerNorm entry points.
    The Python registry and these signatures bind the same runtime and constexpr arguments. -/
namespace VeriTile.Bench.NanoGPT.LayerNorm.Source
open VeriTile Triton

def _forwardSignature : CallSignature where
  pointers := [("X", .fp32), ("W", .fp32), ("B", .fp32), ("Y", .fp32), ("Mean", .fp32), ("Rstd", .fp32)]
  scalars := []
  constexpr := ["N", "BLOCK", "HAS_BIAS"]
  readPorts := ["X", "W", "B"]
  writePorts := ["Y", "Mean", "Rstd"]

def _forward (X W B Y Mean Rstd : RegionName) (N BLOCK : Nat) (HAS_BIAS : Bool) : ComputeKernel :=
  with_triton_call _forwardSignature call_args [] in triton {
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    live = col < N
    x = tl.load(X + row * N + col, live, other=0.)
    mu = tl.sum(x, 0) / N
    centered = tl.where(live, x - mu, 0.)
    var = tl.sum(centered * centered, 0) / N
    rstd = 1. / tl.sqrt(var + 1.e-5)
    w = tl.load(W + col, live, other=0.)
    y = centered * rstd * w
    if HAS_BIAS:
        y += tl.load(B + col, live, other=0.)
    tl.store(Y + row * N + col, y, live)
    tl.store(Mean + row, mu)
    tl.store(Rstd + row, rstd)
  }

def _backward_xSignature : CallSignature where
  pointers := [("DY", .fp32), ("X", .fp32), ("W", .fp32), ("Mean", .fp32), ("Rstd", .fp32), ("DX", .fp32)]
  scalars := []
  constexpr := ["N", "BLOCK"]
  readPorts := ["DY", "X", "W", "Mean", "Rstd"]
  writePorts := ["DX"]

def _backward_x (DY X W Mean Rstd DX : RegionName) (N BLOCK : Nat) : ComputeKernel :=
  with_triton_call _backward_xSignature call_args [] in triton {
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    live = col < N
    mu = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)
    x = tl.load(X + row * N + col, live, other=0.)
    z = (x - mu) * rstd
    dy = tl.load(DY + row * N + col, live, other=0.)
    w = tl.load(W + col, live, other=0.)
    g = dy * w
    mean_g = tl.sum(g, 0) / N
    mean_gz = tl.sum(tl.where(live, g * z, 0.), 0) / N
    dx = (g - mean_g - z * mean_gz) * rstd
    tl.store(DX + row * N + col, dx, live)
  }

def _backward_affineSignature : CallSignature where
  pointers := [("DY", .fp32), ("X", .fp32), ("Mean", .fp32), ("Rstd", .fp32), ("DW", .fp32), ("DB", .fp32)]
  scalars := [("rows", .integer)]
  constexpr := ["N", "TILE", "CHUNKS", "HAS_BIAS"]
  readPorts := ["DY", "X", "Mean", "Rstd"]
  writePorts := ["DW", "DB"]

def _backward_affine (DY X Mean Rstd DW DB : RegionName) (rows N TILE CHUNKS : Nat) (HAS_BIAS : Bool) : ComputeKernel :=
  with_triton_call _backward_affineSignature call_args [rows := rows] in triton {
    col = tl.program_id(0)
    lanes = tl.arange(0, TILE)
    dw = tl.full([TILE], 0., dtype=tl.float32)
    db = tl.full([TILE], 0., dtype=tl.float32)
    for chunk in range(CHUNKS):
        rr = lanes.to(tl.int64) + chunk * TILE
        live = rr < rows
        idx = rr * N + col
        x = tl.load(X + idx, live, other=0.)
        dy = tl.load(DY + idx, live, other=0.)
        mu = tl.load(Mean + rr, live, other=0.)
        rstd = tl.load(Rstd + rr, live, other=0.)
        dw += dy * ((x - mu) * rstd)
        if HAS_BIAS:
            db += dy
    tl.store(DW + col, tl.sum(dw, 0))
    if HAS_BIAS:
        tl.store(DB + col, tl.sum(db, 0))
  }
end VeriTile.Bench.NanoGPT.LayerNorm.Source
