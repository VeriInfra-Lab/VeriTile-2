import VeriTile.TileLang

/-! #2582. Source projection of `moe_reduce_rs.py`, `moe_gather_rs_grouped_gemm_kernel.main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.D4Gather
open VeriTile.TileLang

def program : Program := tilescale {
  def moe_gather_rs_grouped_gemm_kernel(M, N, K, E, N_CHUNKS, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, dtype="bfloat16", accum_dtype="float32", threads=128): {
    num_block_m = T.ceildiv(M, BLOCK_M);
    num_block_n = T.ceildiv(N, BLOCK_N);
    group_size_n = T.ceildiv(num_block_n, N_CHUNKS);
    total_blocks = num_block_m * num_block_n;
    @T.prim_func def main(A: T.Tensor((M, K), dtype), B: T.Tensor((E, K, N), dtype), C: T.Tensor((M, N), dtype), gather_index: T.Tensor((M,), "int32"), expert_index: T.Tensor((num_block_m,), "int32"), gemm_counter: T.Tensor((N_CHUNKS,), "uint32"), gemm_done_flag: T.Tensor((N_CHUNKS,), "int32")): {
      with T.Kernel(total_blocks, threads=threads) as pid: {
        nblocks_per_group = group_size_n * num_block_m;
        group_id = pid // nblocks_per_group;
        remainder = pid - group_id * nblocks_per_group;
        pid_m = remainder // group_size_n;
        pid_n = remainder % group_size_n + group_id * group_size_n;
        tiles_n_this_group = T.min(group_size_n, num_block_n - group_id * group_size_n);
        tiles_per_group = num_block_m * tiles_n_this_group;
        A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), dtype);
        B_shared = T.alloc_shared((BLOCK_K, BLOCK_N), dtype);
        C_local = T.alloc_fragment((BLOCK_M, BLOCK_N), accum_dtype);
        C_shared = T.alloc_shared((BLOCK_M, BLOCK_N), dtype);
        expert_id = expert_index[pid_m];
        T.clear(C_local);
        for ko in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2): {
          for i, k in T.Parallel(BLOCK_M, BLOCK_K): {
            A_shared[i, k] = A[gather_index[pid_m * BLOCK_M + i], ko * BLOCK_K + k]
          };
          T.copy(B[expert_id, ko * BLOCK_K:(ko + 1) * BLOCK_K, pid_n * BLOCK_N:(pid_n + 1) * BLOCK_N], B_shared);
          T.gemm(A_shared, B_shared, C_local)
        };
        T.copy(C_local, C_shared);
        for i, j in T.Parallel(BLOCK_M, BLOCK_N): {
          row_idx = gather_index[pid_m * BLOCK_M + i];
          C[row_idx, pid_n * BLOCK_N + j] = C_shared[i, j]
        };
        T.sync_threads();
        tx = T.get_thread_binding(0);
        if tx == 0: {
          old_cnt = atom_add(gemm_counter[group_id], 1, scope="gpu", sem="acq_rel");
          if T.cast(old_cnt, "int32") == tiles_per_group - 1: {
            T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release");
            T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")
          }
        }
      }
    };
    return main
  }
}

end VeriTile.Bench.References.D4Gather
