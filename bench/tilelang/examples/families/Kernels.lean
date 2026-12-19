import VeriTile.TileLang

/-! TileLang counterparts of the selected I10.1 originals (#233).
A1 reuses the existing vectorAddTiledKernel on exactly the active prefix. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.TileLang
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

def transposeProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def transpose(X, M, D): {
    X: T.Tensor([M, D], T.float16);
    Out = T.empty([D, M], T.float16);
    with T.Kernel(1, threads=128) as bx: {
      for row, col in T.Parallel(M, D): {
        Out[col, row] = X[row, col]
      }
    };
    return Out
  }
}

example : transposeProgram.accepted = true := by decide +kernel

def row_softmaxProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def row_softmax(X, Mask, Log2e, Rows, N, Masked): {
    X: T.Tensor([Rows, N], T.float32);
    Mask: T.Tensor([Rows, N], T.float32);
    Log2e: T.Tensor([1], T.float32);
    Out = T.empty([Rows, N], T.float32);
    with T.Kernel(Rows, threads=1) as row: {
      peak = T.alloc_fragment([1], T.float32);
      total = T.alloc_fragment([1], T.float32);
      peak[0] = X[row, 0];
      for col in T.Serial(N): {
        peak[0] = T.max(peak[0], X[row, col])
      };
      total[0] = 0.0;
      for col in T.Serial(N): {
        z = X[row, col] - peak[0];
        inc = T.if_then_else(Masked, Mask[row, col], 0.0);
        total[0] = total[0] + T.exp2((z + inc) * Log2e[0])
      };
      for col in T.Serial(N): {
        z2 = X[row, col] - peak[0];
        inc2 = T.if_then_else(Masked, Mask[row, col], 0.0);
        Out[row, col] = T.exp2((z2 + inc2) * Log2e[0]) / total[0]
      }
    };
    return Out
  }
}

example : row_softmaxProgram.accepted = true := by decide +kernel

def productProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def product(X, Y, M, N, K, SX, SK, SY, SN, SZ, SO, LX, LY, LZ): {
    X: T.Tensor([LX], T.float32);
    Y: T.Tensor([LY], T.float32);
    Out = T.empty([LZ], T.float32);
    with T.Kernel(T.ceildiv(M, 32) * T.ceildiv(N, 32), threads=128) as pid: {
      a = T.alloc_shared([32, 32], T.float32);
      b = T.alloc_shared([32, 32], T.float32);
      acc = T.alloc_fragment([32, 32], T.float32);
      row0 = pid // T.ceildiv(N, 32) * 32;
      col0 = pid % T.ceildiv(N, 32) * 32;
      T.clear(acc);
      for tile in T.Serial(T.ceildiv(K, 32)): {
        for i, j in T.Parallel(32, 32): {
          a[i, j] = T.if_then_else(row0 + i < M, T.if_then_else(tile * 32 + j < K, X[(row0 + i) * SX + (tile * 32 + j) * SK], 0.0), 0.0);
          b[i, j] = T.if_then_else(col0 + j < N, T.if_then_else(tile * 32 + i < K, Y[(tile * 32 + i) * SY + (col0 + j) * SN], 0.0), 0.0)
        };
        T.gemm(a, b, acc)
      };
      for i, j in T.Parallel(32, 32): {
        if row0 + i < M: {
          if col0 + j < N: {
            Out[(row0 + i) * SZ + (col0 + j) * SO] = acc[i, j]
          }
        }
      }
    };
    return Out
  }
}

example : productProgram.accepted = true := by decide +kernel

def attentionProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def attention(Q, K, V, QS, KS, BH, N): {
    Q: T.Tensor([BH, N, 96], T.float32);
    K: T.Tensor([BH, N, 96], T.float32);
    V: T.Tensor([BH, N, 96], T.float32);
    QS: T.Tensor([BH, T.ceildiv(N, 128)], T.float32);
    KS: T.Tensor([BH, T.ceildiv(N, 64)], T.float32);
    Out = T.empty([BH, N, 96], T.bfloat16);
    with T.Kernel(N, BH, threads=1) as (row, bh): {
      peak = T.alloc_fragment([1], T.float32);
      den = T.alloc_fragment([1], T.float32);
      acc = T.alloc_fragment([96], T.float32);
      dots = T.alloc_fragment([64], T.float32);
      next_peak = T.alloc_fragment([1], T.float32);
      weight = T.alloc_fragment([1], T.float16);
      val = T.alloc_fragment([1], T.float16);
      partial = T.alloc_fragment([96], T.float16);
      peak[0] = 0.0;
      den[0] = 0.0;
      T.clear(acc);
      for tile in T.Serial(T.ceildiv(N, 64)): {
        next_peak[0] = peak[0];
        for j in T.Serial(64): {
          if tile * 64 + j < N: {
            dots[j] = 0.0;
            for d in T.Serial(96): {
              dots[j] = dots[j] + Q[bh, row, d] * K[bh, tile * 64 + j, d]
            };
            dots[j] = dots[j] * QS[bh, row // 128] * KS[bh, tile];
            next_peak[0] = T.if_then_else(tile * 64 + j == 0, dots[j], T.max(next_peak[0], dots[j]))
          }
        };
        alpha = T.if_then_else(tile == 0, 0.0, T.exp2(peak[0] - next_peak[0]));
        den[0] = den[0] * alpha;
        T.clear(partial);
        for j in T.Serial(64): {
          if tile * 64 + j < N: {
            p = T.exp2(dots[j] - next_peak[0]);
            den[0] = den[0] + p;
            weight[0] = p;
            for d in T.Serial(96): {
              val[0] = V[bh, tile * 64 + j, d];
              partial[d] = partial[d] + weight[0] * val[0]
            }
          }
        };
        for d in T.Serial(96): {
          acc[d] = acc[d] * alpha + partial[d]
        };
        peak[0] = next_peak[0]
      };
      for d in T.Serial(96): {
        Out[bh, row, d] = acc[d] / den[0]
      }
    };
    return Out
  }
}

example : attentionProgram.accepted = true := by decide +kernel

def rotaryProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def rotary(B, Tokens, Heads, D, Half, Rows, Fixed, Shift, Varlen, PerBatch, Interleaved, Conjugate, CuType, OffsetType): {
    @T.prim_func def main(X: T.Tensor([Tokens, Heads, D], T.float32), Cos: T.Tensor([Rows, Half], T.float32), Sin: T.Tensor([Rows, Half], T.float32), Starts: T.Tensor([B + 1], CuType), Offsets: T.Tensor([B], OffsetType), Out: T.Tensor([Tokens, Heads, D], T.float32)): {
      with T.Kernel(B, Heads, threads=1) as (batch, head): {
        first = T.if_then_else(Varlen, Starts[batch], batch * Fixed);
        stop = T.if_then_else(Varlen, Starts[batch + 1], (batch + 1) * Fixed);
        shift = T.if_then_else(PerBatch, Offsets[batch], Shift);
        for row in T.Serial(stop - first): {
          for k in T.Serial(Half): {
            left = T.if_then_else(Interleaved, 2 * k, k);
            right = T.if_then_else(Interleaved, 2 * k + 1, k + Half);
            a = X[first + row, head, left];
            b = X[first + row, head, right];
            co = T.if_then_else(row + shift < Rows, Cos[row + shift, k], 1.0);
            sn = T.if_then_else(row + shift < Rows, Sin[row + shift, k], 0.0);
            signed = T.if_then_else(Conjugate, -sn, sn);
            Out[first + row, head, left] = a * co - b * signed;
            Out[first + row, head, right] = a * signed + b * co
          }
        }
      }
    };
    return main
  }
}

example : rotaryProgram.accepted = true := by decide +kernel

end VeriTile.Bench.TileLang.Examples.Families
