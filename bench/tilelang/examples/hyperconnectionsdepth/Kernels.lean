import VeriTile.TileLang

namespace VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth
open VeriTile.TileLang

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def scalarKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def scalarKernel(Res, Branch, Post, Tau, Consts, M): {
    Res: T.Tensor([M], T.float32);
    Branch: T.Tensor([M], T.float32);
    Post: T.Tensor([1], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as b: {
      mix = T.exp2(Post[0] / Tau[0] * Consts[0]) * Branch[b];
      Out[b] = Res[b] + mix
    };
    return Out
  }
}

def matrixKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def matrixKernel(Res, Branch, Post, Tau, Consts, M, S, N, D, Iters): {
    Res: T.Tensor([M, S, D], T.float32);
    Branch: T.Tensor([M, N, D], T.float32);
    Post: T.Tensor([N, S], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, S, D], T.float32);
    with T.Kernel(M, threads=1) as b: {
      PZ = T.alloc_local([N, S], T.float32);
      PU = T.alloc_local([N], T.float32);
      PV = T.alloc_local([S], T.float32);
      PAcc = T.alloc_local([1], T.float32);
      for i in T.serial(N): {
        PU[i] = 0.0;
        for j in T.serial(S): {
          PZ[i, j] = Post[i, j] / Tau[0]
        }
      };
      for j in T.serial(S): {
        PV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(N): {
          PAcc[0] = 0.0;
          for j in T.serial(S): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PV[j]) * Consts[0])
          };
          PU[i] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        };
        for j in T.serial(S): {
          PAcc[0] = 0.0;
          for i in T.serial(N): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PU[i]) * Consts[0])
          };
          PV[j] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(N): {
        for j in T.serial(S): {
          PZ[i, j] = T.exp2((PZ[i, j] + PU[i] + PV[j]) * Consts[0])
        }
      };
      Mix = T.alloc_local([1], T.float32);
      for j in T.serial(S): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for i in T.serial(N): {
            Mix[0] = Mix[0] + PZ[i, j] * Branch[b, i, d]
          };
          Out[b, j, d] = Res[b, j, d] + Mix[0]
        }
      }
    };
    return Out
  }
}

def scalarOptimized : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def scalarOptimized(Res, Branch, Post, Tau, Consts, M): {
    Res: T.Tensor([M], T.float32);
    Branch: T.Tensor([M], T.float32);
    Post: T.Tensor([1], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as b: {
      mix = T.exp2(Post[0] / Tau[0] * Consts[0]) * Branch[b];
      Out[b] = mix + Res[b]
    };
    return Out
  }
}

def matrixOptimized : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def matrixOptimized(Res, Branch, Post, Tau, Consts, M, S, N, D, Iters): {
    Res: T.Tensor([M, S, D], T.float32);
    Branch: T.Tensor([M, N, D], T.float32);
    Post: T.Tensor([N, S], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, S, D], T.float32);
    with T.Kernel(M, threads=1) as b: {
      PZ = T.alloc_local([N, S], T.float32);
      PU = T.alloc_local([N], T.float32);
      PV = T.alloc_local([S], T.float32);
      PAcc = T.alloc_local([1], T.float32);
      for i in T.serial(N): {
        PU[i] = 0.0;
        for j in T.serial(S): {
          PZ[i, j] = Post[i, j] / Tau[0]
        }
      };
      for j in T.serial(S): {
        PV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(N): {
          PAcc[0] = 0.0;
          for j in T.serial(S): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PV[j]) * Consts[0])
          };
          PU[i] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        };
        for j in T.serial(S): {
          PAcc[0] = 0.0;
          for i in T.serial(N): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PU[i]) * Consts[0])
          };
          PV[j] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(N): {
        for j in T.serial(S): {
          PZ[i, j] = T.exp2((PZ[i, j] + PU[i] + PV[j]) * Consts[0])
        }
      };
      Mix = T.alloc_local([1], T.float32);
      for j in T.serial(S): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for i in T.serial(N): {
            Mix[0] = Mix[0] + PZ[i, j] * Branch[b, i, d]
          };
          Out[b, j, d] = Mix[0] + Res[b, j, d]
        }
      }
    };
    return Out
  }
}

end VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth
