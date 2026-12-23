-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/online_softmax/online_softmax.py:7-45; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/gemm/example_gemm_persistent.py:35-83; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/convolution/example_convolution.py:19-50; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/gemm_streamk/example_tilelang_gemm_streamk.py:57-143; tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc testing/python/language/test_tilelang_language_reduce.py:50-61,479-496
-- Licence: MIT
-- Changes: transcribed to Lean; pinned texts kept as source strings where the TileLang parser refuses them, with controls that change only the named constructs
import VeriTile.TileLang
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2687, matched batch 2). Check five pinned TileLang entries at the
census pin. `scripts/test_tilelang_counterparts2.py` compares each pinned text
here with the AST of the verified upstream blob, and each control with its
pinned text after the listed replacements. A refusal is a front-end diagnostic
for the pinned text. A control is not upstream source and carries no claim
about the kernel; it only locates the refusal. No numerical, GPU or
cross-language claim, and no Triton counterpart is asserted to be equivalent. -/
namespace VeriTile.Bench.TileLangCounterparts.Batch2
open Lean VeriTile.TileLang
set_option maxHeartbeats 16000000
set_option maxRecDepth 16384

/-- The parser's diagnostic for a quoted source, or `none` when it parses. -/
def parseError (env : Environment) (src : String) : Option String :=
  match Parser.runParserCategory env `term src with
  | .ok _ => none
  | .error e => some e

/-- Fail unless the parser refuses `src` with exactly `expected`. -/
def expectRefusal (src expected : String) : Elab.Command.CommandElabM Unit := do
  let got := parseError (← getEnv) src
  unless got == some expected do throwError "expected the refusal {expected}, got {got}"

/-! ### Online softmax (softmax_optimize, softmax_triton1, softmax_triton2, triton_softmax)
`examples/online_softmax/online_softmax.py:7-45`. The parser admits only a
`T.Tensor` annotation on a parameter and refuses `dtype: T.dtype`. That
annotation is the only refused construct: without it the body is admitted. -/

def softmaxPinned : String := r#"tilelang {
  @tilelang.jit def softmax_kernel(X, BLOCK_M=1, BLOCK_N=8192, dtype: T.dtype=T.float16): {
    X: T.Tensor([M, N], dtype);
    Y = T.empty([M, N], dtype);
    accum_dtype = T.float32;
    scale = 1.44269504;
    with T.Kernel(T.ceildiv(M, BLOCK_M), threads=128) as i_m: {
      x = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype);
      y = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype);
      lse = T.alloc_fragment([BLOCK_M], accum_dtype);
      max_x = T.alloc_fragment([BLOCK_M], dtype);
      exp_x = T.alloc_fragment([BLOCK_M, BLOCK_N], accum_dtype);
      sum_exp_x = T.alloc_fragment([BLOCK_M], accum_dtype);
      T.fill(lse, -T.infinity(accum_dtype));
      for i_n in T.Pipelined(T.ceildiv(N, BLOCK_N)): {
        T.copy(X[i_m * BLOCK_M, i_n * BLOCK_N], x);
        T.reduce_max(x, max_x, dim=1, clear=True);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          exp_x[i, j] = T.exp2(x[i, j] * scale - max_x[i] * scale)
        };
        T.reduce_sum(exp_x, sum_exp_x, dim=1, clear=True);
        for i in T.Parallel(BLOCK_M): {
          lse[i] = max_x[i] * scale + T.log2(T.exp2(lse[i] - max_x[i] * scale) + sum_exp_x[i])
        }
      };
      for i_n in T.Pipelined(T.ceildiv(N, BLOCK_N)): {
        T.copy(X[i_m * BLOCK_M, i_n * BLOCK_N], x);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          y[i, j] = T.exp2(x[i, j] * scale - lse[i])
        };
        T.copy(y, Y[i_m * BLOCK_M, i_n * BLOCK_N])
      }
    };
    return Y
  }
}"#

run_cmd expectRefusal softmaxPinned "<input>:2:70: expected 'T.Tensor'"

def softmaxControl : Program := tilelang {
  @tilelang.jit def softmax_kernel(X, BLOCK_M=1, BLOCK_N=8192, dtype=T.float16): {
    X: T.Tensor([M, N], dtype);
    Y = T.empty([M, N], dtype);
    accum_dtype = T.float32;
    scale = 1.44269504;
    with T.Kernel(T.ceildiv(M, BLOCK_M), threads=128) as i_m: {
      x = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype);
      y = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype);
      lse = T.alloc_fragment([BLOCK_M], accum_dtype);
      max_x = T.alloc_fragment([BLOCK_M], dtype);
      exp_x = T.alloc_fragment([BLOCK_M, BLOCK_N], accum_dtype);
      sum_exp_x = T.alloc_fragment([BLOCK_M], accum_dtype);
      T.fill(lse, -T.infinity(accum_dtype));
      for i_n in T.Pipelined(T.ceildiv(N, BLOCK_N)): {
        T.copy(X[i_m * BLOCK_M, i_n * BLOCK_N], x);
        T.reduce_max(x, max_x, dim=1, clear=True);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          exp_x[i, j] = T.exp2(x[i, j] * scale - max_x[i] * scale)
        };
        T.reduce_sum(exp_x, sum_exp_x, dim=1, clear=True);
        for i in T.Parallel(BLOCK_M): {
          lse[i] = max_x[i] * scale + T.log2(T.exp2(lse[i] - max_x[i] * scale) + sum_exp_x[i])
        }
      };
      for i_n in T.Pipelined(T.ceildiv(N, BLOCK_N)): {
        T.copy(X[i_m * BLOCK_M, i_n * BLOCK_N], x);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          y[i, j] = T.exp2(x[i, j] * scale - lse[i])
        };
        T.copy(y, Y[i_m * BLOCK_M, i_n * BLOCK_N])
      }
    };
    return Y
  }
}

theorem softmaxControl_accepted : softmaxControl.accepted = true := by decide +kernel
#axiomsClean softmaxControl_accepted

/-! ### Persistent GEMM (matmul_persistent_triton)
`examples/gemm/example_gemm_persistent.py:35-83`. Two refusals: the host query
`driver.get_num_sms()` is outside the call grammar, and the guard
`bx * block_M < M and by * block_N < N` uses `and`, which TileLang mode
refuses as a TileScale control operator. With the SM count as a symbolic
constant and the guard split into two nested `if`s, the body is admitted. -/

def persistentPinned : String := r#"tilelang {
  @tilelang.jit def matmul_persistent(A, B, block_M, block_N, block_K, threads, num_stages, dtype=T.float16, accum_dtype=T.float32, use_persistent_primitive=True): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    sm_num = driver.get_num_sms();
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N, block_N);
    waves = T.ceildiv(m_blocks * n_blocks, sm_num);
    group_size = 8;
    with T.Kernel(sm_num, threads=threads) as block_id: {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      C_shared = T.alloc_shared((block_M, block_N), dtype);
      if use_persistent_primitive: {
        for bx, by in T.Persistent([T.ceildiv(M, block_M), T.ceildiv(N, block_N)], sm_num, block_id): {
          T.clear(C_local);
          for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
            T.copy(A[bx * block_M, k * block_K], A_shared);
            T.copy(B[k * block_K, by * block_N], B_shared);
            T.gemm(A_shared, B_shared, C_local)
          };
          T.copy(C_local, C_shared);
          T.copy(C_shared, C[bx * block_M, by * block_N])
        }
      } else: {
        for w in T.serial(waves): {
          tile_id = sm_num * w + block_id;
          bx = tile_id // group_size % m_blocks;
          by = tile_id % group_size + tile_id // group_size // m_blocks * group_size;
          if bx * block_M < M and by * block_N < N: {
            T.clear(C_local);
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
              T.copy(A[bx * block_M, k * block_K], A_shared);
              T.copy(B[k * block_K, by * block_N], B_shared);
              T.gemm(A_shared, B_shared, C_local)
            };
            T.copy(C_local, C_shared);
            T.copy(C_shared, C[bx * block_M, by * block_N])
          }
        }
      }
    };
    return C
  }
}"#

run_cmd expectRefusal persistentPinned "<input>:7:32: expected token"

def persistentConst : String := r#"tilelang {
  @tilelang.jit def matmul_persistent(A, B, block_M, block_N, block_K, threads, num_stages, dtype=T.float16, accum_dtype=T.float32, use_persistent_primitive=True): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    sm_num = T.const("sm_num");
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N, block_N);
    waves = T.ceildiv(m_blocks * n_blocks, sm_num);
    group_size = 8;
    with T.Kernel(sm_num, threads=threads) as block_id: {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      C_shared = T.alloc_shared((block_M, block_N), dtype);
      if use_persistent_primitive: {
        for bx, by in T.Persistent([T.ceildiv(M, block_M), T.ceildiv(N, block_N)], sm_num, block_id): {
          T.clear(C_local);
          for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
            T.copy(A[bx * block_M, k * block_K], A_shared);
            T.copy(B[k * block_K, by * block_N], B_shared);
            T.gemm(A_shared, B_shared, C_local)
          };
          T.copy(C_local, C_shared);
          T.copy(C_shared, C[bx * block_M, by * block_N])
        }
      } else: {
        for w in T.serial(waves): {
          tile_id = sm_num * w + block_id;
          bx = tile_id // group_size % m_blocks;
          by = tile_id % group_size + tile_id // group_size // m_blocks * group_size;
          if bx * block_M < M and by * block_N < N: {
            T.clear(C_local);
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
              T.copy(A[bx * block_M, k * block_K], A_shared);
              T.copy(B[k * block_K, by * block_N], B_shared);
              T.gemm(A_shared, B_shared, C_local)
            };
            T.copy(C_local, C_shared);
            T.copy(C_shared, C[bx * block_M, by * block_N])
          }
        }
      }
    };
    return C
  }
}"#

run_cmd expectRefusal persistentConst "<input>:48:0: TileScale control operators require tilescale mode"

def persistentControl : Program := tilelang {
  @tilelang.jit def matmul_persistent(A, B, block_M, block_N, block_K, threads, num_stages, dtype=T.float16, accum_dtype=T.float32, use_persistent_primitive=True): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    sm_num = T.const("sm_num");
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N, block_N);
    waves = T.ceildiv(m_blocks * n_blocks, sm_num);
    group_size = 8;
    with T.Kernel(sm_num, threads=threads) as block_id: {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      C_shared = T.alloc_shared((block_M, block_N), dtype);
      if use_persistent_primitive: {
        for bx, by in T.Persistent([T.ceildiv(M, block_M), T.ceildiv(N, block_N)], sm_num, block_id): {
          T.clear(C_local);
          for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
            T.copy(A[bx * block_M, k * block_K], A_shared);
            T.copy(B[k * block_K, by * block_N], B_shared);
            T.gemm(A_shared, B_shared, C_local)
          };
          T.copy(C_local, C_shared);
          T.copy(C_shared, C[bx * block_M, by * block_N])
        }
      } else: {
        for w in T.serial(waves): {
          tile_id = sm_num * w + block_id;
          bx = tile_id // group_size % m_blocks;
          by = tile_id % group_size + tile_id // group_size // m_blocks * group_size;
          if bx * block_M < M: {
            if by * block_N < N: {
            T.clear(C_local);
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
              T.copy(A[bx * block_M, k * block_K], A_shared);
              T.copy(B[k * block_K, by * block_N], B_shared);
              T.gemm(A_shared, B_shared, C_local)
            };
            T.copy(C_local, C_shared);
            T.copy(C_shared, C[bx * block_M, by * block_N])
            }
          }
        }
      }
    };
    return C
  }
}

theorem persistentControl_accepted : persistentControl.accepted = true := by decide +kernel
#axiomsClean persistentControl_accepted

/-! ### Convolution (triton_conv2d_fwd)
`examples/convolution/example_convolution.py:19-50`. The pinned text parses and
admission refuses it. Each of `T.im2col` and the two in-kernel
`T.Tensor(shape, dtype, buffer.data)` views is refused on its own; the probe
that replaces both is admitted. The probe reads a different tile from the
pinned kernel. -/

def convPinned : Program := tilelang {
  @tilelang.jit def convolution(data, kernel, S, D, P, block_M, block_N, block_K, num_stages, threads, dtype=T.float16, accum_dtype=T.float32): {
    N, C, H, W, F, K = T.const("N, C, H, W, F, K");
    KH, KW = (K, K);
    OH = (H + 2 * P - D * (K - 1) - 1) // S + 1;
    OW = (W + 2 * P - D * (K - 1) - 1) // S + 1;
    dtype = T.float16;
    accum_dtype = T.float32;
    data: T.Tensor((N, H, W, C), dtype);
    kernel: T.Tensor((KH, KW, C, F), dtype);
    out = T.empty((N, OH, OW, F), dtype);
    with T.Kernel(T.ceildiv(F, block_N), T.ceildiv(N * OH * OW, block_M), threads=threads) as (bx, by): {
      data_shared = T.alloc_shared((block_M, block_K), dtype);
      kernel_shared = T.alloc_shared((block_K, block_N), dtype);
      out_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      out_shared = T.alloc_shared((block_M, block_N), dtype);
      kernel_flat = T.Tensor((KH * KW * C, F), dtype, kernel.data);
      out_flat = T.Tensor((N * OH * OW, F), dtype, out.data);
      T.clear(out_local);
      for k_iter in T.Pipelined(T.ceildiv(KH * KW * C, block_K), num_stages=num_stages): {
        T.im2col(data, data_shared, by, k_iter, KH, S, D, P);
        T.copy(kernel_flat[k_iter * block_K, bx * block_N], kernel_shared);
        T.gemm(data_shared, kernel_shared, out_local)
      };
      T.copy(out_local, out_shared);
      T.copy(out_shared, out_flat[by * block_M, bx * block_N])
    };
    return out
  }
}

theorem convPinned_refused : convPinned.accepted = false := by decide +kernel
#axiomsClean convPinned_refused

def convNoIm2col : Program := tilelang {
  @tilelang.jit def convolution(data, kernel, S, D, P, block_M, block_N, block_K, num_stages, threads, dtype=T.float16, accum_dtype=T.float32): {
    N, C, H, W, F, K = T.const("N, C, H, W, F, K");
    KH, KW = (K, K);
    OH = (H + 2 * P - D * (K - 1) - 1) // S + 1;
    OW = (W + 2 * P - D * (K - 1) - 1) // S + 1;
    dtype = T.float16;
    accum_dtype = T.float32;
    data: T.Tensor((N, H, W, C), dtype);
    kernel: T.Tensor((KH, KW, C, F), dtype);
    out = T.empty((N, OH, OW, F), dtype);
    with T.Kernel(T.ceildiv(F, block_N), T.ceildiv(N * OH * OW, block_M), threads=threads) as (bx, by): {
      data_shared = T.alloc_shared((block_M, block_K), dtype);
      kernel_shared = T.alloc_shared((block_K, block_N), dtype);
      out_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      out_shared = T.alloc_shared((block_M, block_N), dtype);
      kernel_flat = T.Tensor((KH * KW * C, F), dtype, kernel.data);
      out_flat = T.Tensor((N * OH * OW, F), dtype, out.data);
      T.clear(out_local);
      for k_iter in T.Pipelined(T.ceildiv(KH * KW * C, block_K), num_stages=num_stages): {
        T.copy(data[by * block_M, k_iter * block_K], data_shared);
        T.copy(kernel_flat[k_iter * block_K, bx * block_N], kernel_shared);
        T.gemm(data_shared, kernel_shared, out_local)
      };
      T.copy(out_local, out_shared);
      T.copy(out_shared, out_flat[by * block_M, bx * block_N])
    };
    return out
  }
}

theorem convNoIm2col_refused : convNoIm2col.accepted = false := by decide +kernel

def convNoViews : Program := tilelang {
  @tilelang.jit def convolution(data, kernel, S, D, P, block_M, block_N, block_K, num_stages, threads, dtype=T.float16, accum_dtype=T.float32): {
    N, C, H, W, F, K = T.const("N, C, H, W, F, K");
    KH, KW = (K, K);
    OH = (H + 2 * P - D * (K - 1) - 1) // S + 1;
    OW = (W + 2 * P - D * (K - 1) - 1) // S + 1;
    dtype = T.float16;
    accum_dtype = T.float32;
    data: T.Tensor((N, H, W, C), dtype);
    kernel: T.Tensor((KH, KW, C, F), dtype);
    out = T.empty((N, OH, OW, F), dtype);
    with T.Kernel(T.ceildiv(F, block_N), T.ceildiv(N * OH * OW, block_M), threads=threads) as (bx, by): {
      data_shared = T.alloc_shared((block_M, block_K), dtype);
      kernel_shared = T.alloc_shared((block_K, block_N), dtype);
      out_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      out_shared = T.alloc_shared((block_M, block_N), dtype);
      T.clear(out_local);
      for k_iter in T.Pipelined(T.ceildiv(KH * KW * C, block_K), num_stages=num_stages): {
        T.im2col(data, data_shared, by, k_iter, KH, S, D, P);
        T.copy(kernel[k_iter * block_K, bx * block_N], kernel_shared);
        T.gemm(data_shared, kernel_shared, out_local)
      };
      T.copy(out_local, out_shared);
      T.copy(out_shared, out[by * block_M, bx * block_N])
    };
    return out
  }
}

theorem convNoViews_refused : convNoViews.accepted = false := by decide +kernel

def convControl : Program := tilelang {
  @tilelang.jit def convolution(data, kernel, S, D, P, block_M, block_N, block_K, num_stages, threads, dtype=T.float16, accum_dtype=T.float32): {
    N, C, H, W, F, K = T.const("N, C, H, W, F, K");
    KH, KW = (K, K);
    OH = (H + 2 * P - D * (K - 1) - 1) // S + 1;
    OW = (W + 2 * P - D * (K - 1) - 1) // S + 1;
    dtype = T.float16;
    accum_dtype = T.float32;
    data: T.Tensor((N, H, W, C), dtype);
    kernel: T.Tensor((KH, KW, C, F), dtype);
    out = T.empty((N, OH, OW, F), dtype);
    with T.Kernel(T.ceildiv(F, block_N), T.ceildiv(N * OH * OW, block_M), threads=threads) as (bx, by): {
      data_shared = T.alloc_shared((block_M, block_K), dtype);
      kernel_shared = T.alloc_shared((block_K, block_N), dtype);
      out_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      out_shared = T.alloc_shared((block_M, block_N), dtype);
      T.clear(out_local);
      for k_iter in T.Pipelined(T.ceildiv(KH * KW * C, block_K), num_stages=num_stages): {
        T.copy(data[by * block_M, k_iter * block_K], data_shared);
        T.copy(kernel[k_iter * block_K, bx * block_N], kernel_shared);
        T.gemm(data_shared, kernel_shared, out_local)
      };
      T.copy(out_local, out_shared);
      T.copy(out_shared, out[by * block_M, bx * block_N])
    };
    return out
  }
}

theorem convControl_accepted : convControl.accepted = true := by decide +kernel
#axiomsClean convControl_accepted

/-! ### Stream-K GEMM (streamk_matmul)
`examples/gemm_streamk/example_tilelang_gemm_streamk.py:57-143`. The body uses
`while`, `not` and `and`, which TileLang mode refuses as TileScale control
operators. The same text parses in `tilescale` mode. Its admission there, and
the reading of the module-level scheduling globals, are not claimed. -/

def streamkPinned : String := r#"tilelang {
  @tilelang.jit def tl_matmul_streamk(A, B, C, streamk_tiles, block_M, block_N, block_K, trans_A, trans_B, dtypeAB, dtypeC, accum_dtype, num_stages, threads): {
    assert not trans_A;
    M, N, K = T.const("M, N, K");
    A_shape = (M, K) if not trans_A else (K, M);
    B_shape = (K, N) if not trans_B else (N, K);
    A_shared_shape = (block_M, block_K) if not trans_A else (block_K, block_M);
    B_shared_shape = (block_K, block_N) if not trans_B else (block_N, block_K);
    A: T.Tensor(A_shape, dtypeAB);
    B: T.Tensor(B_shape, dtypeAB);
    C: T.Tensor((M, N), dtypeC);
    with T.Kernel(streamk_programs, threads=threads) as pid: {
      A_shared = T.alloc_shared(A_shared_shape, dtypeAB);
      B_shared = T.alloc_shared(B_shared_shape, dtypeAB);
      A_shared_full_tiles = T.alloc_shared(A_shared_shape, dtypeAB);
      B_shared_full_tiles = T.alloc_shared(B_shared_shape, dtypeAB);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      start_iter = T.alloc_fragment((1,), T.int32, "local");
      end_iter = T.alloc_fragment((1,), T.int32, "local");
      start_iter[0] = pid * streamk_full_tiles + T.min(pid, streamk_partial_tiles);
      last_iter = (pid + 1) * streamk_full_tiles + T.min(pid + 1, streamk_partial_tiles);
      while start_iter[0] < last_iter: {
        end_iter[0] = T.min(start_iter[0] + (iters_per_tile - start_iter[0] % iters_per_tile), last_iter);
        tile_id = start_iter[0] // iters_per_tile;
        remain_iters = start_iter[0] % iters_per_tile;
        pid_m = tile_id // T.ceildiv(N, block_N);
        pid_n = tile_id % T.ceildiv(N, block_N);
        T.clear(C_local);
        for k in T.Pipelined(end_iter[0] - start_iter[0], num_stages=num_stages): {
          T.copy(A[pid_m * block_M, (k + start_iter[0] % iters_per_tile) * block_K], A_shared);
          T.copy(B[pid_n * block_N, (k + start_iter[0] % iters_per_tile) * block_K], B_shared);
          T.gemm(A_shared, B_shared, C_local, transpose_B=trans_B)
        };
        if remain_iters == 0 and end_iter[0] % iters_per_tile == 0: {
          T.copy(C_local, C[pid_m * block_M, pid_n * block_N])
        } else: {
          for i, j in T.Parallel(block_M, block_N): {
            T.atomic_add(C[pid_m * block_M + i, pid_n * block_N + j], C_local[i, j])
          }
        };
        start_iter[0] = end_iter[0]
      };
      if sm_patition_factor > 0: {
        for p in T.serial(sm_patition_factor): {
          tile_id = pid + streamk_tiles + p * total_sm;
          pid_m = tile_id // T.ceildiv(N, block_N);
          pid_n = tile_id % T.ceildiv(N, block_N);
          T.clear(C_local);
          for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=1): {
            T.copy(A[pid_m * block_M, k * block_K], A_shared_full_tiles);
            T.copy(B[pid_n * block_N, k * block_K], B_shared_full_tiles);
            T.gemm(A_shared_full_tiles, B_shared_full_tiles, C_local, transpose_B=trans_B)
          };
          T.copy(C_local, C[pid_m * block_M, pid_n * block_N])
        }
      }
    }
  }
}"#

run_cmd expectRefusal streamkPinned "<input>:59:0: TileScale control operators require tilescale mode"

def streamkScale : String := r#"tilescale {
  @tilelang.jit def tl_matmul_streamk(A, B, C, streamk_tiles, block_M, block_N, block_K, trans_A, trans_B, dtypeAB, dtypeC, accum_dtype, num_stages, threads): {
    assert not trans_A;
    M, N, K = T.const("M, N, K");
    A_shape = (M, K) if not trans_A else (K, M);
    B_shape = (K, N) if not trans_B else (N, K);
    A_shared_shape = (block_M, block_K) if not trans_A else (block_K, block_M);
    B_shared_shape = (block_K, block_N) if not trans_B else (block_N, block_K);
    A: T.Tensor(A_shape, dtypeAB);
    B: T.Tensor(B_shape, dtypeAB);
    C: T.Tensor((M, N), dtypeC);
    with T.Kernel(streamk_programs, threads=threads) as pid: {
      A_shared = T.alloc_shared(A_shared_shape, dtypeAB);
      B_shared = T.alloc_shared(B_shared_shape, dtypeAB);
      A_shared_full_tiles = T.alloc_shared(A_shared_shape, dtypeAB);
      B_shared_full_tiles = T.alloc_shared(B_shared_shape, dtypeAB);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      start_iter = T.alloc_fragment((1,), T.int32, "local");
      end_iter = T.alloc_fragment((1,), T.int32, "local");
      start_iter[0] = pid * streamk_full_tiles + T.min(pid, streamk_partial_tiles);
      last_iter = (pid + 1) * streamk_full_tiles + T.min(pid + 1, streamk_partial_tiles);
      while start_iter[0] < last_iter: {
        end_iter[0] = T.min(start_iter[0] + (iters_per_tile - start_iter[0] % iters_per_tile), last_iter);
        tile_id = start_iter[0] // iters_per_tile;
        remain_iters = start_iter[0] % iters_per_tile;
        pid_m = tile_id // T.ceildiv(N, block_N);
        pid_n = tile_id % T.ceildiv(N, block_N);
        T.clear(C_local);
        for k in T.Pipelined(end_iter[0] - start_iter[0], num_stages=num_stages): {
          T.copy(A[pid_m * block_M, (k + start_iter[0] % iters_per_tile) * block_K], A_shared);
          T.copy(B[pid_n * block_N, (k + start_iter[0] % iters_per_tile) * block_K], B_shared);
          T.gemm(A_shared, B_shared, C_local, transpose_B=trans_B)
        };
        if remain_iters == 0 and end_iter[0] % iters_per_tile == 0: {
          T.copy(C_local, C[pid_m * block_M, pid_n * block_N])
        } else: {
          for i, j in T.Parallel(block_M, block_N): {
            T.atomic_add(C[pid_m * block_M + i, pid_n * block_N + j], C_local[i, j])
          }
        };
        start_iter[0] = end_iter[0]
      };
      if sm_patition_factor > 0: {
        for p in T.serial(sm_patition_factor): {
          tile_id = pid + streamk_tiles + p * total_sm;
          pid_m = tile_id // T.ceildiv(N, block_N);
          pid_n = tile_id % T.ceildiv(N, block_N);
          T.clear(C_local);
          for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=1): {
            T.copy(A[pid_m * block_M, k * block_K], A_shared_full_tiles);
            T.copy(B[pid_n * block_N, k * block_K], B_shared_full_tiles);
            T.gemm(A_shared_full_tiles, B_shared_full_tiles, C_local, transpose_B=trans_B)
          };
          T.copy(C_local, C[pid_m * block_M, pid_n * block_N])
        }
      }
    }
  }
}"#

run_cmd do
  unless parseError (← getEnv) streamkScale == none do throwError "streamkScale should parse"

/-! ### Row maximum (matrix_reduction)
`testing/python/language/test_tilelang_language_reduce.py:479-496` with the
helper `_reduce_op` at lines 50-61 specialized to `op = "max"` and `batch = 1`.
Three refusals, in parse order: `out_idx=-1` (the parser takes a list), a
`T.Kernel` without `as`, and the `disable_tma` keyword of `T.copy`, which is
outside its admitted signature. Without all three the body is admitted. -/

def reducePinned : String := r#"tilelang {
  @tilelang.jit(out_idx=-1) def kernel(M, N, dtype, op, src_scope, dst_scope, threads, batch): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)): {
      with T.Kernel(1, threads=threads): {
        if src_scope == "fragment": {
          src = T.alloc_fragment((M, N), dtype)
        } else: {
          src = T.alloc_shared((M, N), dtype)
        };
        if dst_scope == "fragment": {
          dst = T.alloc_fragment((M,), dtype)
        } else: {
          dst = T.alloc_shared((M,), dtype)
        };
        T.copy(A, src, disable_tma=src_scope == "shared");
        T.reduce_max(src, dst, dim=1);
        T.copy(dst, B)
      }
    };
    return main
  }
}"#

run_cmd expectRefusal reducePinned "<input>:2:24: expected '['"

def reduceOutIdx : String := r#"tilelang {
  @tilelang.jit(out_idx=[1]) def kernel(M, N, dtype, op, src_scope, dst_scope, threads, batch): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)): {
      with T.Kernel(1, threads=threads): {
        if src_scope == "fragment": {
          src = T.alloc_fragment((M, N), dtype)
        } else: {
          src = T.alloc_shared((M, N), dtype)
        };
        if dst_scope == "fragment": {
          dst = T.alloc_fragment((M,), dtype)
        } else: {
          dst = T.alloc_shared((M,), dtype)
        };
        T.copy(A, src, disable_tma=src_scope == "shared");
        T.reduce_max(src, dst, dim=1);
        T.copy(dst, B)
      }
    };
    return main
  }
}"#

run_cmd expectRefusal reduceOutIdx "<input>:4:39: expected 'as'"

def reduceKernelAs : Program := tilelang {
  @tilelang.jit(out_idx=[1]) def kernel(M, N, dtype, op, src_scope, dst_scope, threads, batch): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)): {
      with T.Kernel(1, threads=threads) as bx: {
        if src_scope == "fragment": {
          src = T.alloc_fragment((M, N), dtype)
        } else: {
          src = T.alloc_shared((M, N), dtype)
        };
        if dst_scope == "fragment": {
          dst = T.alloc_fragment((M,), dtype)
        } else: {
          dst = T.alloc_shared((M,), dtype)
        };
        T.copy(A, src, disable_tma=src_scope == "shared");
        T.reduce_max(src, dst, dim=1);
        T.copy(dst, B)
      }
    };
    return main
  }
}

theorem reduceKernelAs_refused : reduceKernelAs.accepted = false := by decide +kernel

def reduceControl : Program := tilelang {
  @tilelang.jit(out_idx=[1]) def kernel(M, N, dtype, op, src_scope, dst_scope, threads, batch): {
    @T.prim_func def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)): {
      with T.Kernel(1, threads=threads) as bx: {
        if src_scope == "fragment": {
          src = T.alloc_fragment((M, N), dtype)
        } else: {
          src = T.alloc_shared((M, N), dtype)
        };
        if dst_scope == "fragment": {
          dst = T.alloc_fragment((M,), dtype)
        } else: {
          dst = T.alloc_shared((M,), dtype)
        };
        T.copy(A, src);
        T.reduce_max(src, dst, dim=1);
        T.copy(dst, B)
      }
    };
    return main
  }
}

theorem reduceControl_accepted : reduceControl.accepted = true := by decide +kernel
#axiomsClean reduceControl_accepted

end VeriTile.Bench.TileLangCounterparts.Batch2
