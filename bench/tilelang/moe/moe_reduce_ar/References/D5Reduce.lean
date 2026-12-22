import VeriTile.TileLang

/-! #2582. Source projection of `moe_reduce_ar.py`, `reduce_topk_allreduce_kernel.main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.D5Reduce
open VeriTile.TileLang

def program : Program := tilescale {
  def reduce_topk_allreduce_kernel(ntokens, N, WORLD_SIZE, N_CHUNKS, TOPK, BLOCK_M=1, BLOCK_N=2, dtype="bfloat16", accum_dtype="float32", threads=32): {
    n_per_chunk = N // N_CHUNKS;
    @T.prim_func def main(grouped_gemm_out: T.Tensor((ntokens * TOPK, N), dtype), symm_reduce_buffer: T.Tensor((ntokens, N), dtype), symm_output_buffer: T.Tensor((ntokens, N), dtype), gemm_done_flag: T.Tensor((N_CHUNKS,), "int32"), topk_done_flag: T.Tensor((WORLD_SIZE, WORLD_SIZE), "int32")): {
      with T.Kernel(1, threads=threads) as pid: {
        rank = T.get_rank();
        num_ranks = T.get_num_ranks();
        tx = T.get_thread_binding(0);
        local_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype);
        local_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype);
        peer_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype);
        final_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype);
        final_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype);
        for n_chunk in T.serial(N_CHUNKS): {
          if tx == 0: {
            T.wait_eq(gemm_done_flag[n_chunk], 1, scope="gpu", semantics="acquire")
          };
          T.sync_threads();
          col_base = n_chunk * n_per_chunk;
          for m_tile in T.serial(T.ceildiv(ntokens, BLOCK_M)): {
            for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)): {
              T.clear(local_acc);
              for k in T.serial(TOPK): {
                for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                  tok = m_tile * BLOCK_M + i;
                  col = col_base + n_tile * BLOCK_N + j;
                  local_acc[i, j] = local_acc[i, j] + T.cast(grouped_gemm_out[tok * TOPK + k, col], accum_dtype)
                }
              };
              T.copy(local_acc, local_stage);
              for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                symm_reduce_buffer[m_tile * BLOCK_M + i, col_base + n_tile * BLOCK_N + j] = local_stage[i, j]
              }
            }
          }
        };
        T.sync_threads();
        if tx == 0: {
          for peer in T.serial(num_ranks): {
            if peer != rank: {
              T.st(topk_done_flag[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)
            }
          };
          for src_rank in T.serial(num_ranks): {
            if src_rank != rank: {
              T.wait_eq(topk_done_flag[rank, src_rank], 1, scope="sys", semantics="acquire")
            }
          }
        };
        T.sync_threads();
        for n_chunk in T.serial(N_CHUNKS): {
          col_base = n_chunk * n_per_chunk;
          for m_tile in T.serial(T.ceildiv(ntokens, BLOCK_M)): {
            for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)): {
              T.clear(final_acc);
              for src_rank in T.serial(num_ranks): {
                T.sync_threads();
                T.get_block(T.address_of(symm_reduce_buffer[m_tile * BLOCK_M, col_base + n_tile * BLOCK_N]), T.address_of(peer_stage[0, 0]), BLOCK_M * BLOCK_N, src_rank);
                T.sync_threads();
                for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                  final_acc[i, j] = final_acc[i, j] + T.cast(peer_stage[i, j], accum_dtype)
                }
              };
              T.copy(final_acc, final_stage);
              for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                symm_output_buffer[m_tile * BLOCK_M + i, col_base + n_tile * BLOCK_N + j] = final_stage[i, j]
              }
            }
          }
        }
      }
    };
    return main
  }
}

end VeriTile.Bench.References.D5Reduce
