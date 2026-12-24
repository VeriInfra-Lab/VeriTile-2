extern "C" __global__ void get_dispatch_layout_main_kernel(signed char* __restrict__ is_token_in_rank, int* __restrict__ num_tokens_per_expert, int* __restrict__ num_tokens_per_rank, const int64_t* __restrict__ topk_idx, int num_tokens);
extern "C" __global__ void __launch_bounds__(256, 1) get_dispatch_layout_main_kernel(signed char* __restrict__ is_token_in_rank, int* __restrict__ num_tokens_per_expert, int* __restrict__ num_tokens_per_rank, const int64_t* __restrict__ topk_idx, int num_tokens) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  int expert_begin_idx = 0;
  int expert_end_idx = 0;
  int sum = 0;
  int expert_idx = 0;
  int sm_begin = 0;
  int rank_begin_idx = 0;
  int rank_end_idx = 0;
  int expert_begin = 0;
  int expert_end = 0;
  int sum_1 = 0;
  int is_in_rank[8];
  int expert_idx_1 = 0;
  int rank_idx = 0;
  *(int4*)(((int*)buf_dyn_shmem) + (((int)threadIdx.x) * 4)) = make_int4(0, 0, 0, 0);
  expert_begin_idx = (((int)blockIdx.x) * 4);
  expert_end_idx = min((expert_begin_idx + 4), 8);
  __syncthreads();
  if (expert_begin_idx < expert_end_idx) {
    for (int _tmp = 0; _tmp < (((num_tokens + 255) - ((int)threadIdx.x)) >> 8); ++_tmp) {
      for (int j = 0; j < 2; ++j) {
        expert_idx = ((int)topk_idx[(((((int64_t)_tmp) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + ((int64_t)j))]);
        if ((expert_begin_idx <= expert_idx) && (expert_idx < expert_end_idx)) {
          ((int*)buf_dyn_shmem)[(((((int64_t)((int)threadIdx.x)) * (int64_t)4) + ((int64_t)expert_idx)) - ((int64_t)expert_begin_idx))] = (((int*)buf_dyn_shmem)[(((((int64_t)((int)threadIdx.x)) * (int64_t)4) + ((int64_t)expert_idx)) - ((int64_t)expert_begin_idx))] + 1);
        }
      }
    }
    __syncthreads();
    if ((expert_begin_idx + ((int)threadIdx.x)) < expert_end_idx) {
      sum = 0;
      for (int i = 0; i < 256; ++i) {
        sum = (sum + ((int*)buf_dyn_shmem)[((i * 4) + ((int)threadIdx.x))]);
      }
      if (0 <= (expert_begin_idx + ((int)threadIdx.x))) {
        if ((expert_begin_idx + ((int)threadIdx.x)) < 8) {
          num_tokens_per_expert[(expert_begin_idx + ((int)threadIdx.x))] = sum;
        }
      }
    }
  }
  sm_begin = 2;
  rank_begin_idx = ((((int)blockIdx.x) * 8) - (sm_begin * 8));
  rank_end_idx = min((rank_begin_idx + 8), 2);
  __syncthreads();
  if ((0 <= rank_begin_idx) && (rank_begin_idx < rank_end_idx)) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      *(int4*)(((int*)buf_dyn_shmem) + (((i_1 * 1024) + (((int)threadIdx.x) * 4)) + 1024)) = make_int4(0, 0, 0, 0);
    }
    expert_begin = (rank_begin_idx * 4);
    expert_end = (rank_end_idx * 4);
    __syncthreads();
    for (int _tmp_1 = 0; _tmp_1 < (((num_tokens + 255) - ((int)threadIdx.x)) >> 8); ++_tmp_1) {
      for (int i_2 = 0; i_2 < 2; ++i_2) {
        *(int4*)(is_in_rank + (i_2 * 4)) = make_int4(0, 0, 0, 0);
      }
      for (int j_1 = 0; j_1 < 2; ++j_1) {
        expert_idx_1 = ((int)topk_idx[(((((int64_t)_tmp_1) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + ((int64_t)j_1))]);
        if ((expert_begin <= expert_idx_1) && (expert_idx_1 < expert_end)) {
          rank_idx = ((expert_idx_1 >> 2) - rank_begin_idx);
          is_in_rank[rank_idx] = (is_in_rank[rank_idx] + 1);
        }
      }
      for (int j_2 = rank_begin_idx; j_2 < rank_end_idx; ++j_2) {
        if (0 < is_in_rank[(((int64_t)j_2) - ((int64_t)rank_begin_idx))]) {
          if (j_2 < 2) {
            is_token_in_rank[(((((int64_t)_tmp_1) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + ((int64_t)j_2))] = (signed char)1;
          }
          ((int*)buf_dyn_shmem)[((((((int64_t)((int)threadIdx.x)) * (int64_t)8) + ((int64_t)j_2)) + (int64_t)1024) - ((int64_t)rank_begin_idx))] = (((int*)buf_dyn_shmem)[((((((int64_t)((int)threadIdx.x)) * (int64_t)8) + ((int64_t)j_2)) + (int64_t)1024) - ((int64_t)rank_begin_idx))] + 1);
        } else {
          if (j_2 < 2) {
            is_token_in_rank[(((((int64_t)_tmp_1) * (int64_t)512) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + ((int64_t)j_2))] = (signed char)0;
          }
        }
      }
    }
    __syncthreads();
    if ((rank_begin_idx + ((int)threadIdx.x)) < rank_end_idx) {
      sum_1 = 0;
      for (int i_3 = 0; i_3 < 256; ++i_3) {
        sum_1 = (sum_1 + ((int*)buf_dyn_shmem)[(((i_3 * 8) + ((int)threadIdx.x)) + 1024)]);
      }
      if ((rank_begin_idx + ((int)threadIdx.x)) < 2) {
        num_tokens_per_rank[(rank_begin_idx + ((int)threadIdx.x))] = sum_1;
      }
    }
  }
}
