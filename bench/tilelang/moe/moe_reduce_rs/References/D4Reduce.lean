import VeriTile.TileLang

/-! #2582. Source projection of `moe_reduce_rs.py`, `reduce_topk_reduce_scatter_a2a_kernel.main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.D4Reduce
open VeriTile.TileLang

def program : Program := tilescale {
  def reduce_topk_reduce_scatter_a2a_kernel(ntokens, N, WORLD_SIZE, N_CHUNKS, TOPK, BLOCK_M=1, BLOCK_N=2, dtype="bfloat16", accum_dtype="float32", threads=32): {
    ntokens_per_rank = ntokens // WORLD_SIZE;
    n_per_chunk = N // N_CHUNKS;
    @T.prim_func def main(grouped_gemm_out: T.Tensor((ntokens * TOPK, N), dtype), symm_reduced_topk: T.Tensor((ntokens, N), dtype), output: T.Tensor((ntokens_per_rank, N), dtype), gemm_done_flag: T.Tensor((N_CHUNKS,), "int32"), symm_ready: T.Tensor((WORLD_SIZE, WORLD_SIZE), "int32")): {
      with T.Kernel(1, threads=threads) as pid: {
        rank = T.get_rank();
        num_ranks = T.get_num_ranks();
        tx = T.get_thread_binding(0);
        local_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype);
        local_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype);
        final_acc = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype);
        final_stage = T.alloc_shared((BLOCK_M, BLOCK_N), dtype);
        for n_chunk in T.serial(N_CHUNKS): {
          if tx == 0: {
            T.wait_eq(gemm_done_flag[n_chunk], 1, scope="gpu", semantics="acquire")
          };
          T.sync_threads();
          col_base = n_chunk * n_per_chunk;
          for peer in T.serial(num_ranks): {
            src_token_base = peer * ntokens_per_rank;
            dst_row_base = rank * ntokens_per_rank;
            for m_tile in T.serial(T.ceildiv(ntokens_per_rank, BLOCK_M)): {
              for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)): {
                T.clear(local_acc);
                for k in T.serial(TOPK): {
                  for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                    tok = src_token_base + m_tile * BLOCK_M + i;
                    col = col_base + n_tile * BLOCK_N + j;
                    local_acc[i, j] = local_acc[i, j] + T.cast(grouped_gemm_out[tok * TOPK + k, col], accum_dtype)
                  }
                };
                T.copy(local_acc, local_stage);
                T.sync_threads();
                T.put_block(T.address_of(local_stage[0, 0]), T.address_of(symm_reduced_topk[dst_row_base + m_tile * BLOCK_M, col_base + n_tile * BLOCK_N]), BLOCK_M * BLOCK_N, peer);
                T.sync_threads()
              }
            }
          }
        };
        T.sync_threads();
        if tx == 0: {
          for peer in T.serial(num_ranks): {
            if peer != rank: {
              T.st(symm_ready[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)
            }
          };
          for src_rank in T.serial(num_ranks): {
            if src_rank != rank: {
              T.wait_eq(symm_ready[rank, src_rank], 1, scope="sys", semantics="acquire")
            }
          }
        };
        T.sync_threads();
        for n_chunk in T.serial(N_CHUNKS): {
          col_base = n_chunk * n_per_chunk;
          for m_tile in T.serial(T.ceildiv(ntokens_per_rank, BLOCK_M)): {
            for n_tile in T.serial(T.ceildiv(n_per_chunk, BLOCK_N)): {
              T.clear(final_acc);
              for src_rank in T.serial(num_ranks): {
                for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                  row = src_rank * ntokens_per_rank + m_tile * BLOCK_M + i;
                  col = col_base + n_tile * BLOCK_N + j;
                  final_acc[i, j] = final_acc[i, j] + T.cast(symm_reduced_topk[row, col], accum_dtype)
                }
              };
              T.copy(final_acc, final_stage);
              for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
                output[m_tile * BLOCK_M + i, col_base + n_tile * BLOCK_N + j] = final_stage[i, j]
              }
            }
          }
        }
      }
    };
    return main
  }
}

end VeriTile.Bench.References.D4Reduce
