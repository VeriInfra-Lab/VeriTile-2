import VeriTile.TileLang

namespace VeriTile.Bench.TileLang.Examples.HyperConnectionsWidth
open VeriTile.TileLang

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def scalarKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def scalarKernel(Res, Logits, Pre, Tau, Consts, M): {
    Res: T.Tensor([M], T.float32);
    Logits: T.Tensor([1], T.float32);
    Pre: T.Tensor([1], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, 2], T.float32);
    with T.Kernel(M, threads=1) as b: {
      Out[b, 0] = T.exp2(Logits[0] / Tau[0] * Consts[0]) * Res[b];
      Out[b, 1] = T.exp2(Pre[0] / Tau[0] * Consts[0]) * Res[b]
    };
    return Out
  }
}

def matrixKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def matrixKernel(Res, Logits, Pre, Tau, Consts, M, S, N, D, Iters): {
    Res: T.Tensor([M, S, D], T.float32);
    Logits: T.Tensor([S, S], T.float32);
    Pre: T.Tensor([S, N], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, S + N, D], T.float32);
    with T.Kernel(M, threads=1) as b: {
      RZ = T.alloc_local([S, S], T.float32);
      RU = T.alloc_local([S], T.float32);
      RV = T.alloc_local([S], T.float32);
      RAcc = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        RU[i] = 0.0;
        for j in T.serial(S): {
          RZ[i, j] = Logits[i, j] / Tau[0]
        }
      };
      for j in T.serial(S): {
        RV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(S): {
          RAcc[0] = 0.0;
          for j in T.serial(S): {
            RAcc[0] = RAcc[0] + T.exp2((RZ[i, j] + RV[j]) * Consts[0])
          };
          RU[i] = 0.0 - T.log2(RAcc[0]) * Consts[1]
        };
        for j in T.serial(S): {
          RAcc[0] = 0.0;
          for i in T.serial(S): {
            RAcc[0] = RAcc[0] + T.exp2((RZ[i, j] + RU[i]) * Consts[0])
          };
          RV[j] = 0.0 - T.log2(RAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(S): {
        for j in T.serial(S): {
          RZ[i, j] = T.exp2((RZ[i, j] + RU[i] + RV[j]) * Consts[0])
        }
      };
      PZ = T.alloc_local([S, N], T.float32);
      PU = T.alloc_local([S], T.float32);
      PV = T.alloc_local([N], T.float32);
      PAcc = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        PU[i] = 0.0;
        for j in T.serial(N): {
          PZ[i, j] = Pre[i, j] / Tau[0]
        }
      };
      for j in T.serial(N): {
        PV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(S): {
          PAcc[0] = 0.0;
          for j in T.serial(N): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PV[j]) * Consts[0])
          };
          PU[i] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        };
        for j in T.serial(N): {
          PAcc[0] = 0.0;
          for i in T.serial(S): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PU[i]) * Consts[0])
          };
          PV[j] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(S): {
        for j in T.serial(N): {
          PZ[i, j] = T.exp2((PZ[i, j] + PU[i] + PV[j]) * Consts[0])
        }
      };
      Mix = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for j in T.serial(S): {
            Mix[0] = Mix[0] + RZ[i, j] * Res[b, j, d]
          };
          Out[b, i, d] = Mix[0]
        }
      };
      for j in T.serial(N): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for i in T.serial(S): {
            Mix[0] = Mix[0] + PZ[i, j] * Res[b, i, d]
          };
          Out[b, S + j, d] = Mix[0]
        }
      }
    };
    return Out
  }
}

def scalarMiddle : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def scalarMiddle(Res, Logits, Pre, Tau, Consts, M): {
    Res: T.Tensor([M], T.float32);
    Logits: T.Tensor([1], T.float32);
    Pre: T.Tensor([1], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, 2], T.float32);
    with T.Kernel(M, threads=1) as b: {
      Out[b, 0] = Res[b] * T.exp2(Logits[0] / Tau[0] * Consts[0]);
      Out[b, 1] = T.exp2(Pre[0] / Tau[0] * Consts[0]) * Res[b]
    };
    return Out
  }
}

def matrixMiddle : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def matrixMiddle(Res, Logits, Pre, Tau, Consts, M, S, N, D, Iters): {
    Res: T.Tensor([M, S, D], T.float32);
    Logits: T.Tensor([S, S], T.float32);
    Pre: T.Tensor([S, N], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, S + N, D], T.float32);
    with T.Kernel(M, threads=1) as b: {
      RZ = T.alloc_local([S, S], T.float32);
      RU = T.alloc_local([S], T.float32);
      RV = T.alloc_local([S], T.float32);
      RAcc = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        RU[i] = 0.0;
        for j in T.serial(S): {
          RZ[i, j] = Logits[i, j] * (1.0 / Tau[0])
        }
      };
      for j in T.serial(S): {
        RV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(S): {
          RAcc[0] = 0.0;
          for j in T.serial(S): {
            RAcc[0] = RAcc[0] + T.exp2((RZ[i, j] + RV[j]) * Consts[0])
          };
          RU[i] = 0.0 - T.log2(RAcc[0]) * Consts[1]
        };
        for j in T.serial(S): {
          RAcc[0] = 0.0;
          for i in T.serial(S): {
            RAcc[0] = RAcc[0] + T.exp2((RZ[i, j] + RU[i]) * Consts[0])
          };
          RV[j] = 0.0 - T.log2(RAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(S): {
        for j in T.serial(S): {
          RZ[i, j] = T.exp2((RZ[i, j] + RU[i] + RV[j]) * Consts[0])
        }
      };
      PZ = T.alloc_local([S, N], T.float32);
      PU = T.alloc_local([S], T.float32);
      PV = T.alloc_local([N], T.float32);
      PAcc = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        PU[i] = 0.0;
        for j in T.serial(N): {
          PZ[i, j] = Pre[i, j] / Tau[0]
        }
      };
      for j in T.serial(N): {
        PV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(S): {
          PAcc[0] = 0.0;
          for j in T.serial(N): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PV[j]) * Consts[0])
          };
          PU[i] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        };
        for j in T.serial(N): {
          PAcc[0] = 0.0;
          for i in T.serial(S): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PU[i]) * Consts[0])
          };
          PV[j] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(S): {
        for j in T.serial(N): {
          PZ[i, j] = T.exp2((PZ[i, j] + PU[i] + PV[j]) * Consts[0])
        }
      };
      Mix = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for j in T.serial(S): {
            Mix[0] = Mix[0] + RZ[i, j] * Res[b, j, d]
          };
          Out[b, i, d] = Mix[0]
        }
      };
      for j in T.serial(N): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for i in T.serial(S): {
            Mix[0] = Mix[0] + PZ[i, j] * Res[b, i, d]
          };
          Out[b, S + j, d] = Mix[0]
        }
      }
    };
    return Out
  }
}

def scalarOptimized : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def scalarOptimized(Res, Logits, Pre, Tau, Consts, M): {
    Res: T.Tensor([M], T.float32);
    Logits: T.Tensor([1], T.float32);
    Pre: T.Tensor([1], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, 2], T.float32);
    with T.Kernel(M, threads=1) as b: {
      Out[b, 0] = Res[b] * T.exp2(Logits[0] / Tau[0] * Consts[0]);
      Out[b, 1] = Res[b] * T.exp2(Pre[0] / Tau[0] * Consts[0])
    };
    return Out
  }
}

def matrixOptimized : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def matrixOptimized(Res, Logits, Pre, Tau, Consts, M, S, N, D, Iters): {
    Res: T.Tensor([M, S, D], T.float32);
    Logits: T.Tensor([S, S], T.float32);
    Pre: T.Tensor([S, N], T.float32);
    Tau: T.Tensor([1], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, S + N, D], T.float32);
    with T.Kernel(M, threads=1) as b: {
      RZ = T.alloc_local([S, S], T.float32);
      RU = T.alloc_local([S], T.float32);
      RV = T.alloc_local([S], T.float32);
      RAcc = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        RU[i] = 0.0;
        for j in T.serial(S): {
          RZ[i, j] = Logits[i, j] * (1.0 / Tau[0])
        }
      };
      for j in T.serial(S): {
        RV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(S): {
          RAcc[0] = 0.0;
          for j in T.serial(S): {
            RAcc[0] = RAcc[0] + T.exp2((RZ[i, j] + RV[j]) * Consts[0])
          };
          RU[i] = 0.0 - T.log2(RAcc[0]) * Consts[1]
        };
        for j in T.serial(S): {
          RAcc[0] = 0.0;
          for i in T.serial(S): {
            RAcc[0] = RAcc[0] + T.exp2((RZ[i, j] + RU[i]) * Consts[0])
          };
          RV[j] = 0.0 - T.log2(RAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(S): {
        for j in T.serial(S): {
          RZ[i, j] = T.exp2((RZ[i, j] + RU[i] + RV[j]) * Consts[0])
        }
      };
      PZ = T.alloc_local([S, N], T.float32);
      PU = T.alloc_local([S], T.float32);
      PV = T.alloc_local([N], T.float32);
      PAcc = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        PU[i] = 0.0;
        for j in T.serial(N): {
          PZ[i, j] = Pre[i, j] * (1.0 / Tau[0])
        }
      };
      for j in T.serial(N): {
        PV[j] = 0.0
      };
      for step in T.serial(Iters): {
        for i in T.serial(S): {
          PAcc[0] = 0.0;
          for j in T.serial(N): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PV[j]) * Consts[0])
          };
          PU[i] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        };
        for j in T.serial(N): {
          PAcc[0] = 0.0;
          for i in T.serial(S): {
            PAcc[0] = PAcc[0] + T.exp2((PZ[i, j] + PU[i]) * Consts[0])
          };
          PV[j] = 0.0 - T.log2(PAcc[0]) * Consts[1]
        }
      };
      for i in T.serial(S): {
        for j in T.serial(N): {
          PZ[i, j] = T.exp2((PZ[i, j] + PU[i] + PV[j]) * Consts[0])
        }
      };
      Mix = T.alloc_local([1], T.float32);
      for i in T.serial(S): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for j in T.serial(S): {
            Mix[0] = Mix[0] + RZ[i, j] * Res[b, j, d]
          };
          Out[b, i, d] = Mix[0]
        }
      };
      for j in T.serial(N): {
        for d in T.serial(D): {
          Mix[0] = 0.0;
          for i in T.serial(S): {
            Mix[0] = Mix[0] + PZ[i, j] * Res[b, i, d]
          };
          Out[b, S + j, d] = Mix[0]
        }
      }
    };
    return Out
  }
}

end VeriTile.Bench.TileLang.Examples.HyperConnectionsWidth
