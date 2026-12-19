import VeriTile.TileLang
import VeriTile.TileLang.Ops.Reduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K-L.4 (#231). Complete native counterparts of the two selected softmax
pairs, with explicit base conversion for the admitted T.exp2 primitive. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.TileLang

def naiveKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def naive_softmax(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      E = T.alloc_fragment([1, B], T.float32);
      Total = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      for j in T.serial(B): {
        E[0, j] = T.exp2(Row[0, j] * Consts[0])
      };
      T.reduce_sum(E, Total, dim=1, clear=True);
      for j in T.serial(B): {
        Out[i, j] = E[0, j] / Total[0]
      }
    };
    return Out
  }
}

def stableKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def stable_softmax(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      E = T.alloc_fragment([1, B], T.float32);
      Total = T.alloc_fragment([1], T.float32);
      Peak = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Peak, dim=1, clear=True);
      for j in T.serial(B): {
        E[0, j] = T.exp2((Row[0, j] - Peak[0]) * Consts[0])
      };
      T.reduce_sum(E, Total, dim=1, clear=True);
      for j in T.serial(B): {
        Out[i, j] = E[0, j] / Total[0]
      }
    };
    return Out
  }
}

def batchKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def stableSoftmaxKernel(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      E = T.alloc_fragment([1, B], T.float32);
      Total = T.alloc_fragment([1], T.float32);
      Peak = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Peak, dim=1, clear=True);
      for j in T.serial(B): {
        E[0, j] = T.exp2((Row[0, j] - Peak[0]) * Consts[0])
      };
      T.reduce_sum(E, Total, dim=1, clear=True);
      for j in T.serial(B): {
        Out[i, j] = E[0, j] / Total[0]
      }
    };
    return Out
  }
}

def onlineKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def onlineSoftmaxKernel(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Peak = T.alloc_local([1], T.float32);
      Total = T.alloc_local([1], T.float32);
      Peak[0] = Consts[1];
      Total[0] = 0.0;
      for j in T.serial(B): {
        x = X[i, j];
        next_peak = T.if_then_else(Peak[0] < x, x, Peak[0]);
        scale = T.exp2((Peak[0] - next_peak) * Consts[0]);
        term = T.exp2((x - next_peak) * Consts[0]);
        Total[0] = scale * Total[0] + term;
        Peak[0] = next_peak
      };
      for j in T.serial(B): {
        Out[i, j] = T.exp2((X[i, j] - Peak[0]) * Consts[0]) / Total[0]
      }
    };
    return Out
  }
}

end VeriTile.Bench.TileLang.Examples.Softmax
