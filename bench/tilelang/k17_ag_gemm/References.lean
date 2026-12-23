-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:48-157
-- Licence: MIT
-- Changes: transcribed to Lean; verbatim tilescale quotations of gemm_kernel.main and gemm_kernel.main_persistent
import VeriTile.TileLang

/-!
# K17 TileScale Counterpart (`#2683`): Source Quotations (`References.lean`)

Dedicated TileScale `tilescale { ... }` quotations of `gemm_kernel.main` and
`gemm_kernel.main_persistent` from `bench/tilelang/k17_ag_gemm/gemm_kernel.py`
(pinned at `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:48-157`).

Full Python AST parity against `gemm_kernel.py` is checked by
`bench/tilelang/k17_ag_gemm/check_sources.py`.
-/
namespace VeriTile.Bench.TileScale.K17AGGemm.References
open VeriTile.TileLang

/-- Verbatim `tilescale { ... }` quotation of `gemm_kernel.main` (lines 48–111, 157). -/
def mainProgram : Program := tilescale {
  def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, group_size_m, persistent=False, dtype=T.bfloat16, accum_dtype=T.float32): {
    sm_num = get_num_sms();
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N // num_local_rank, block_N);
    waves = T.ceildiv(m_blocks * n_blocks, sm_num);
    M_per_rank = T.ceildiv(M, num_local_rank);
    GROUP_SIZE_M = group_size_m;
    @T.prim_func def main(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N // num_local_rank), dtype), signal_buffer: T.Tensor(num_local_rank, T.uint32), C: T.Tensor((M, N // num_local_rank), dtype)): {
      with T.Kernel(T.ceildiv(M, block_M) * T.ceildiv(N // num_local_rank, block_N), threads=threads) as bid: {
        local_rank = T.get_rank();
        A_shared = T.alloc_shared((block_M, block_K), dtype);
        B_shared = T.alloc_shared((block_K, block_N), dtype);
        C_shared = T.alloc_shared((block_M, block_N), dtype);
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
        num_pid_m = T.ceildiv(M, block_M);
        num_pid_n = T.ceildiv(N // num_local_rank, block_N);
        num_pid_in_group = GROUP_SIZE_M * num_pid_n;
        group_id = bid // num_pid_in_group;
        first_pid_m = group_id * GROUP_SIZE_M;
        group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M);
        pid_m_ = first_pid_m + bid % num_pid_in_group % group_size_m;
        pid_n_ = bid % num_pid_in_group // group_size_m;
        m_offset = M_per_rank * local_rank;
        pid_m_offset = T.ceildiv(m_offset, block_M);
        pid_m = (pid_m_ + pid_m_offset) % num_pid_m;
        pid_n = pid_n_;
        T.clear(C_local);
        owner_rank = pid_m * block_M // M_per_rank;
        if owner_rank != local_rank: {
          T.wait_eq(signal_buffer[owner_rank], 1);
          T.sync_threads()
        };
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3): {
          T.copy(A[pid_m * block_M, k * block_K], A_shared);
          T.copy(B[k * block_K, pid_n * block_N], B_shared);
          T.gemm(A_shared, B_shared, C_local)
        };
        T.copy(C_local, C_shared);
        T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])
      }
    };
    return main
  }
}

/-- Verbatim `tilescale { ... }` quotation of `gemm_kernel.main_persistent` (lines 48–69, 112–157). -/
def mainPersistentProgram : Program := tilescale {
  def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, group_size_m, persistent=False, dtype=T.bfloat16, accum_dtype=T.float32): {
    sm_num = get_num_sms();
    m_blocks = T.ceildiv(M, block_M);
    n_blocks = T.ceildiv(N // num_local_rank, block_N);
    waves = T.ceildiv(m_blocks * n_blocks, sm_num);
    M_per_rank = T.ceildiv(M, num_local_rank);
    GROUP_SIZE_M = group_size_m;
    @T.prim_func def main_persistent(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N // num_local_rank), dtype), signal_buffer: T.Tensor(num_local_rank, T.uint32), C: T.Tensor((M, N // num_local_rank), dtype)): {
      with T.Kernel(sm_num, threads=threads) as bid: {
        local_rank = T.get_rank();
        A_shared = T.alloc_shared((block_M, block_K), dtype);
        B_shared = T.alloc_shared((block_K, block_N), dtype);
        C_shared = T.alloc_shared((block_M, block_N), dtype);
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
        for w in T.serial(waves): {
          tile_id = bid + w * sm_num;
          num_pid_m = T.ceildiv(M, block_M);
          num_pid_n = T.ceildiv(N // num_local_rank, block_N);
          num_pid_in_group = GROUP_SIZE_M * num_pid_n;
          group_id = tile_id // num_pid_in_group;
          first_pid_m = group_id * GROUP_SIZE_M;
          group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M);
          pid_m_ = first_pid_m + tile_id % num_pid_in_group % group_size_m;
          pid_n_ = tile_id % num_pid_in_group // group_size_m;
          m_offset = M_per_rank * local_rank;
          pid_m_offset = T.ceildiv(m_offset, block_M);
          pid_m = (pid_m_ + pid_m_offset) % num_pid_m;
          pid_n = pid_n_;
          if pid_n_ * block_N < N // num_local_rank and pid_m_ * block_M < M: {
            T.clear(C_local);
            owner_rank = pid_m * block_M // M_per_rank;
            if owner_rank != local_rank: {
              T.wait_eq(signal_buffer[owner_rank], 1);
              T.sync_threads()
            };
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3): {
              T.copy(A[pid_m * block_M, k * block_K], A_shared);
              T.copy(B[k * block_K, pid_n * block_N], B_shared);
              T.gemm(A_shared, B_shared, C_local)
            };
            T.copy(C_local, C_shared);
            T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])
          }
        }
      }
    };
    return main_persistent
  }
}

end VeriTile.Bench.TileScale.K17AGGemm.References
