-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/gemm/example_gemm_persistent.py:36-83
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/gemm_streamk/example_tilelang_gemm_streamk.py:58-143
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/convolution/example_convolution.py:20-50
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc testing/python/language/test_tilelang_language_reduce.py:480-496
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/minference/example_vertical_slash_sparse_attn.py:75-317
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/linear_attention/example_linear_attn_fwd.py:16-82
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/linear_attention/example_linear_attn_bwd.py:13-120
-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc benchmark/compile_speed/kernel_zoo.py:134-153
-- Licence: MIT. Sparse attention copyright (c) 2024-2025 Microsoft.
-- Changes: TileLang DSL delimiters, no return type on the two linear attention
-- factories, no docstring in silu_gate.
import VeriTile.TileLang

/-! UNSIGNED (#2687). These are refusal checks on pinned entries. For
matrix_reduction the quoted kernel is the test factory before dispatch to
the max arm. No refused factory has a kernel execution claim. -/

open Lean VeriTile.TileLang
namespace PinnedMoreRoots
set_option maxHeartbeats 8000000
set_option maxRecDepth 16000

private def root0 := r#"tilelang {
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

private def root1 := r#"tilelang {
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

private def root2 := r#"tilelang {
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
}"#

private def root3 := r#"tilelang {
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
        _reduce_op(T, op, src, dst, dim=1, batch=batch);
        T.copy(dst, B)
      }
    };
    return main
  }
}"#

private def root4 := r#"tilelang {
  @tilelang.jit(out_idx=[3]) def _tl_vs_sparse_flashattn(batch, heads, seq_len, dim, vertical_size, slash_size): {
    block_M = 64;
    block_N = 64;
    num_stages = 2;
    threads = 128;
    scale = (1.0 / dim) ** 0.5 * 1.44269504;
    shape = [batch, heads, seq_len, dim];
    seq_blocks = (seq_len + block_M - 1) // block_M;
    count_shape = [batch, heads, seq_blocks];
    offset_shape = count_shape + [slash_size];
    index_shape = count_shape + [vertical_size];
    vertical_size_round, slash_size_round = (tilelang.next_power_of_2(vertical_size), tilelang.next_power_of_2(slash_size));
    dtype = T.float16;
    accum_dtype = T.float32;
    int_dtype = T.int32;
    def kernel_func(block_M, block_N, num_stages, threads): {
      @T.macro def Prefetch(K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, column_index: T.SharedBuffer([vertical_size_round], int_dtype), column_count: T.int32, k: T.int32, bz: T.int32, by: T.int32): {
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          K_shared[stage, i, j] = T.if_then_else(k + i < column_count, K[bz, by, column_index[k + i], j], 0)
        };
        for i, j in T.Parallel(block_N, dim, prefer_async=True, annotations={"parallel_async_without_async_commit_wait": True}): {
          V_shared[stage, i, j] = T.if_then_else(k + i < column_count, V[bz, by, column_index[k + i], j], 0)
        };
        T.ptx_commit_group()
      };
      @T.macro def Compute(acc_s: T.FragmentBuffer([block_M, block_N], accum_dtype), acc_s_cast: T.FragmentBuffer([block_M, block_N], dtype), acc_o: T.FragmentBuffer([block_M, dim], accum_dtype), scores_max: T.FragmentBuffer([block_M], accum_dtype), scores_max_prev: T.FragmentBuffer([block_M], accum_dtype), k: T.int32, column_count: T.int32, Q_shared: T.SharedBuffer([block_M, dim], dtype), K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, scores_scale: T.FragmentBuffer([block_M], accum_dtype), scores_sum: T.FragmentBuffer([block_M], accum_dtype), logsum: T.FragmentBuffer([block_M], accum_dtype), count: T.int32): {
        T.ptx_wait_group(count);
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.if_then_else(k + j < column_count, 0, -T.infinity(acc_s.dtype))
        };
        T.gemm(Q_shared, K_shared[stage, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
        T.copy(scores_max, scores_max_prev);
        T.reduce_max(acc_s, scores_max, dim=1, clear=False);
        for i in T.Parallel(block_M): {
          scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        };
        for i in T.Parallel(block_M): {
          scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, block_N): {
          acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        };
        for i, j in T.Parallel(block_M, dim): {
          acc_o[i, j] = acc_o[i, j] * scores_scale[i]
        };
        T.copy(acc_s, acc_s_cast);
        T.gemm(acc_s_cast, V_shared[stage, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
        T.reduce_sum(acc_s, scores_sum, dim=1);
        for i in T.Parallel(block_M): {
          logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
        }
      };
      @T.prim_func def vs_sparse_flashattn_ws(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), Output: T.Tensor(shape, dtype), BlockCount: T.Tensor(count_shape, int_dtype), BlockOffset: T.Tensor(offset_shape, int_dtype), ColumnCount: T.Tensor(count_shape, int_dtype), ColumnIndex: T.Tensor(index_shape, int_dtype)): {
        with T.Kernel(T.ceildiv(seq_len, block_M), heads, batch, threads=256) as (bc, by, bz): {
          bx = T.ceildiv(seq_len, block_M) - 1 - bc;
          Q_shared = T.alloc_shared([block_M, dim], dtype);
          K_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          V_shared = T.alloc_shared([num_stages, block_N, dim], dtype);
          O_shared = T.alloc_shared([block_M, dim], dtype);
          acc_s = T.alloc_fragment([block_M, block_N], accum_dtype);
          acc_s_cast = T.alloc_fragment([block_M, block_N], dtype);
          acc_o = T.alloc_fragment([block_M, dim], accum_dtype);
          scores_max = T.alloc_fragment([block_M], accum_dtype);
          scores_max_prev = T.alloc_fragment([block_M], accum_dtype);
          scores_scale = T.alloc_fragment([block_M], accum_dtype);
          scores_sum = T.alloc_fragment([block_M], accum_dtype);
          logsum = T.alloc_fragment([block_M], accum_dtype);
          block_count = T.alloc_var(dtype=int_dtype);
          block_offset = T.alloc_shared([slash_size_round], int_dtype, scope="shared");
          column_count = T.alloc_var(dtype=int_dtype);
          column_index = T.alloc_shared([vertical_size_round], int_dtype, scope="shared");
          mbars = T.alloc_barrier([128] * 9);
          block_count = BlockCount[bz, by, bx];
          column_count = ColumnCount[bz, by, bx];
          for vi in T.Parallel(slash_size_round): {
            if vi < slash_size: {
              block_offset[vi] = BlockOffset[bz, by, bx, vi]
            }
          };
          for vi in T.Parallel(vertical_size_round): {
            if vi < vertical_size: {
              column_index[vi] = ColumnIndex[bz, by, bx, vi]
            }
          };
          tid = T.get_thread_binding();
          if tid >= 128: {
            T.annotate_producer_reg_dealloc();
            T.tma_copy(Q[bz, by, bx * block_M:(bx + 1) * block_M, :], Q_shared, barrier=mbars[8]);
            T.mbarrier_arrive(mbarrier=mbars[8]);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 4], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(K[bz, by, k:k + block_N, :], K_shared[bi % 2, :, :], barrier=mbars[bi % 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2]);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 6], parity=(bi & 3) >> 1 ^ 1);
              T.tma_copy(V[bz, by, k:k + block_N, :], V_shared[bi % 2, :, :], barrier=mbars[bi % 2 + 2]);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 2])
            }
          } else: {
            T.annotate_consumer_reg_alloc();
            T.fill(acc_o, 0);
            T.fill(logsum, 0);
            T.fill(scores_max, -T.infinity(accum_dtype));
            T.mbarrier_wait_parity(mbarrier=mbars[8], parity=0);
            for bi in T.serial(block_count): {
              k = block_offset[bi];
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.if_then_else(bx * block_M + i >= k + j, 0, -T.infinity(acc_s.dtype))
              };
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2], parity=(bi & 3) >> 1);
              T.gemm(Q_shared, K_shared[bi % 2, :, :], acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 4]);
              T.copy(scores_max, scores_max_prev);
              T.reduce_max(acc_s, scores_max, dim=1, clear=False);
              for i in T.Parallel(block_M): {
                scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
              };
              for i in T.Parallel(block_M): {
                scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, block_N): {
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
              };
              for i, j in T.Parallel(block_M, dim): {
                acc_o[i, j] = acc_o[i, j] * scores_scale[i]
              };
              T.copy(acc_s, acc_s_cast);
              T.mbarrier_wait_parity(mbarrier=mbars[bi % 2 + 2], parity=(bi & 3) >> 1);
              T.gemm(acc_s_cast, V_shared[bi % 2, :, :], acc_o, policy=T.GemmWarpPolicy.FullRow);
              T.mbarrier_arrive(mbarrier=mbars[bi % 2 + 6]);
              T.reduce_sum(acc_s, scores_sum, dim=1);
              for i in T.Parallel(block_M): {
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
              }
            };
            if column_count != 0: {
              Prefetch(K, V, K_shared, V_shared, 0, column_index, column_count, 0, bz, by);
              for bi in T.serial(T.ceildiv(column_count, block_N) - 1): {
                k = bi * block_N;
                Prefetch(K, V, K_shared, V_shared, (bi + 1) % num_stages, column_index, column_count, k + block_N, bz, by);
                Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, Q_shared, K_shared, V_shared, bi % num_stages, scores_scale, scores_sum, logsum, 1)
              };
              last_stage = (T.ceildiv(column_count, block_N) - 1) % num_stages;
              Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, T.ceildiv(column_count, block_N) * block_N - block_N, column_count, Q_shared, K_shared, V_shared, last_stage, scores_scale, scores_sum, logsum, 0)
            };
            for i, j in T.Parallel(block_M, dim): {
              acc_o[i, j] /= logsum[i]
            };
            T.copy(acc_o, O_shared);
            T.copy(O_shared, Output[bz, by, bx * block_M:(bx + 1) * block_M, :])
          }
        }
      };
      return vs_sparse_flashattn_ws
    };
    return kernel_func(block_M, block_N, num_stages, threads)
  }
}"#

private def root5 := r#"tilelang {
  @tilelang.jit(out_idx=[4], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_fwd_kernel(B, S, H, DK, DV, dtype: T.dtype=T.float16, scale: float=None): {
    if scale is None: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_fwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), O: T.Tensor([B, S, H, DV], accum_dtype), final_state: T.Tensor([B, H, DK, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BK, BV], accum_dtype);
        h_shared = T.alloc_shared([BK, BV], dtype);
        s = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        s_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        o = T.alloc_fragment([chunk_size, BV], accum_dtype);
        o_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        T.use_swizzle(10);
        T.clear(h);
        for i in T.Pipelined(0, NT): {
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, i * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.gemm(q, k, s, clear_accum=True, transpose_B=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            s_shared[row, col] = T.if_then_else(row >= col, s[row, col], 0)
          };
          T.gemm(s_shared, v, o, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(k, v, h, transpose_A=True);
          T.gemm(q, h_shared, o);
          T.copy(o, o_shared);
          T.atomic_add(O[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], o_shared)
        };
        T.copy(h, final_state[i_b, i_h, i_k * BK:(i_k + 1) * BK, i_v * BV:(i_v + 1) * BV])
      }
    };
    return fused_chunk_linear_attn_fwd
  }
}"#

private def root6 := r#"tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}) def tl_fused_chunk_bwd_kernel(B, S, H, DK, DV, dtype: T.dtype=T.float16, scale: float=None): {
    if scale is None: {
      scale = DK ** (-0.5)
    };
    accum_dtype = T.float32;
    chunk_size = 64;
    BK = BV = 64;
    assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);
    NK = tilelang.cdiv(DK, BK);
    NV = tilelang.cdiv(DV, BV);
    NT = tilelang.cdiv(S, chunk_size);
    @T.prim_func def fused_chunk_linear_attn_bwd(Q: T.Tensor([B, S, H, DK], dtype), K: T.Tensor([B, S, H, DK], dtype), V: T.Tensor([B, S, H, DV], dtype), dO: T.Tensor([B, S, H, DV], dtype), dQ: T.Tensor([B, S, H, DK], accum_dtype), dK: T.Tensor([B, S, H, DK], accum_dtype), dV: T.Tensor([B, S, H, DV], accum_dtype)): {
      with T.Kernel(NV, NK, B * H) as (i_v, i_k, i_bh): {
        i_b = i_bh // H;
        i_h = i_bh % H;
        ds = T.alloc_fragment([chunk_size, chunk_size], accum_dtype);
        ds_shared = T.alloc_shared([chunk_size, chunk_size], dtype);
        dq = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dq_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dk = T.alloc_fragment([chunk_size, BK], accum_dtype);
        dk_shared = T.alloc_shared([chunk_size, BK], accum_dtype);
        dv = T.alloc_fragment([chunk_size, BV], accum_dtype);
        dv_shared = T.alloc_shared([chunk_size, BV], accum_dtype);
        q = T.alloc_shared([chunk_size, BK], dtype);
        k = T.alloc_shared([chunk_size, BK], dtype);
        v = T.alloc_shared([chunk_size, BV], dtype);
        do = T.alloc_shared([chunk_size, BV], dtype);
        h = T.alloc_fragment([BV, BK], accum_dtype);
        h_shared = T.alloc_shared([BV, BK], dtype);
        dh = T.alloc_fragment([BK, BV], accum_dtype);
        dh_shared = T.alloc_shared([BK, BV], dtype);
        T.use_swizzle(10);
        T.clear(h);
        T.clear(dh);
        for i in T.Pipelined(0, NT): {
          T.copy(K[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row >= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, k, dq, clear_accum=True);
          T.copy(h, h_shared);
          T.gemm(do, h_shared, dq);
          T.gemm(v, k, h, transpose_A=True);
          for row, col in T.Parallel(chunk_size, BK): {
            dq[row, col] *= scale
          };
          T.copy(dq, dq_shared);
          T.atomic_add(dQ[i_b, i * chunk_size:(i + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dq_shared)
        };
        for i in T.Pipelined(1, NT + 1): {
          start = NT - i;
          for row, col in T.Parallel(chunk_size, BK): {
            q[row, col] = Q[i_b, start * chunk_size + row, i_h, i_k * BK + col] * scale
          };
          T.copy(K[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], k);
          T.copy(V[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], v);
          T.copy(dO[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], do);
          T.gemm(v, do, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, q, dk, clear_accum=True);
          T.copy(dh, dh_shared);
          T.gemm(v, dh_shared, dk, transpose_B=True);
          T.gemm(k, q, ds, transpose_B=True, clear_accum=True);
          for row, col in T.Parallel(chunk_size, chunk_size): {
            ds_shared[row, col] = T.if_then_else(row <= col, ds[row, col], 0)
          };
          T.gemm(ds_shared, do, dv, clear_accum=True);
          T.gemm(k, dh_shared, dv);
          T.gemm(q, do, dh, transpose_A=True);
          T.copy(dk, dk_shared);
          T.atomic_add(dK[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_k * BK:(i_k + 1) * BK], dk_shared);
          T.copy(dv, dv_shared);
          T.atomic_add(dV[i_b, start * chunk_size:(start + 1) * chunk_size, i_h, i_v * BV:(i_v + 1) * BV], dv_shared)
        }
      }
    };
    return fused_chunk_linear_attn_bwd
  }
}"#

private def root7 := r#"tilelang {
  def silu_gate(M, N, block_M, block_N, dtype="float16"): {
    @T.prim_func def main(Gate: T.Tensor((M, N), dtype), Up: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
        g = T.alloc_fragment((block_M, block_N), dtype);
        u = T.alloc_fragment((block_M, block_N), dtype);
        T.copy(Gate[by * block_M, bx * block_N], g);
        T.copy(Up[by * block_M, bx * block_N], u);
        for i, j in T.Parallel(block_M, block_N): {
          x = g[i, j].astype("float32");
          g[i, j] = (x * (1.0 / (1.0 + T.exp2(-x * 1.44269504)))).astype(dtype) * u[i, j]
        };
        T.copy(g, Out[by * block_M, bx * block_N])
      }
    };
    return main
  }
}"#

private def refusal (src expected : String) : Elab.Command.CommandElabM Unit := do
  match Parser.runParserCategory (← getEnv) `term src with
  | .ok _ => throwError "pinned input unexpectedly parsed"
  | .error e => unless e == "<input>:" ++ expected do throwError "different refusal: {e}"

private def rejectedAfterParsing (src : String) : Elab.Command.CommandElabM Unit := do
  let cmd := "#guard (" ++ src ++ ").accepted == false"
  match Parser.runParserCategory (← getEnv) `command cmd with
  | .ok parsed => Elab.Command.elabCommand parsed
  | .error e => throwError "convolution did not parse: {e}"

run_cmd refusal root0 "7:32: expected token"
run_cmd refusal root1 "59:0: TileScale control operators require tilescale mode"
run_cmd rejectedAfterParsing root2
run_cmd refusal root3 "2:24: expected '['"
run_cmd refusal root4 "13:83: expected ','"
run_cmd refusal root5 "2:156: expected 'T.Tensor'"
run_cmd refusal root6 "2:143: expected 'T.Tensor'"
run_cmd refusal root7 "10:21: expected '}'"
end PinnedMoreRoots
