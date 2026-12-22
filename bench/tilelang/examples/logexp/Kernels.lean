import VeriTile.TileLang

namespace VeriTile.Bench.TileLang.Examples.LogExp
open VeriTile.TileLang

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def direct : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def log_exp(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      for j in T.serial(B): {
        x = X[i, j];
        Y[i, j] = T.log2(T.exp2(x * Consts[0])) * Consts[1]
      }
    };
    return Y
  }
}

def guarded : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def log_exp_guarded(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Y = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      for j in T.serial(B): {
        x = X[i, j];
        abs_x = T.if_then_else(x < 0.0, -x, x);
        simplify = T.if_then_else(0.5 < abs_x, abs_x <= 80.0, False);
        safe = T.if_then_else(simplify, 0.0, x);
        fallback = T.log2(T.exp2(safe * Consts[0])) * Consts[1];
        Y[i, j] = T.if_then_else(simplify, x, fallback)
      }
    };
    return Y
  }
}

end VeriTile.Bench.TileLang.Examples.LogExp
