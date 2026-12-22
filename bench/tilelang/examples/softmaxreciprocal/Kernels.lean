import VeriTile.TileLang

namespace VeriTile.Bench.TileLang.Examples.SoftmaxReciprocal
open VeriTile.TileLang

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def direct : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def stable_softmax(X, Consts, M, B): {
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

def reciprocal : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def reciprocal_softmax(X, Consts, M, B): {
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
      inv = 1.0 / Total[0];
      for j in T.serial(B): {
        Out[i, j] = E[0, j] * inv
      }
    };
    return Out
  }
}

end VeriTile.Bench.TileLang.Examples.SoftmaxReciprocal
