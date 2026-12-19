import VeriTile.TileLang
import VeriTile.TileLang.Ops.Reduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K-L.3 (#230). Native quotations of all four counterparts and the axis control
in kernels.py. The extra singleton dimension makes both axes valid indices. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.TileLang

def rowWiseSumKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_sum(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_sum(Row, Acc, dim=1, clear=True);
      Out[i] = Acc[0]
    };
    return Out
  }
}

def rowWiseSumReversedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_sum_reversed(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, B - 1 - j]
      };
      T.reduce_sum(Row, Acc, dim=1, clear=True);
      Out[i] = Acc[0]
    };
    return Out
  }
}

def rowWiseMaxKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_max(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Acc, dim=1, clear=True);
      result = Acc[0];
      Out[i] = result
    };
    return Out
  }
}

def rowWiseMaxInlinedKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_max_inlined(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Acc, dim=1, clear=True);
      Out[i] = Acc[0]
    };
    return Out
  }
}

def rowWiseSumWrongAxisKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_sum_wrong_axis(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_sum(Row, Acc, dim=0, clear=True);
      Out[i] = Acc[0]
    };
    return Out
  }
}

end VeriTile.Bench.TileLang.Examples.Reduce
