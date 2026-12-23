-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py:1-154
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations
import VeriTile.TileLang

/-! #2582. Source projection of `get_dispatch_layout.py`, `get_dispatch_layout_kernel.get_dispatch_layout_main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.GetDispatchLayout
open VeriTile.TileLang

def program : Program := tilescale {
  def get_dispatch_layout_kernel(num_topk, num_experts, num_ranks): {
    threads = 256;
    experts_per_sm = 4;
    ranks_per_sm = 8;
    num_sms = T.ceildiv(num_experts, experts_per_sm) + T.ceildiv(num_ranks, ranks_per_sm);
    experts_per_rank = num_experts // num_ranks;
    num_tokens = T.dynamic("num_tokens");
    @T.prim_func def get_dispatch_layout_main(topk_idx: T.Tensor([num_tokens, num_topk], "int64"), num_tokens_per_rank: T.Tensor([num_ranks], "int32"), num_tokens_per_expert: T.Tensor([num_experts], "int32"), is_token_in_rank: T.Tensor([num_tokens, num_ranks], "bool")): {
      with T.Kernel(num_sms, threads=threads) as bx: {
        tx = T.get_thread_binding();
        tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm], "int32");
        T.clear(tokens_per_expert_per_thread);
        expert_begin_idx = T.alloc_var("int32");
        expert_begin_idx = bx * experts_per_sm;
        expert_end_idx = T.alloc_var("int32");
        expert_end_idx = T.min(expert_begin_idx + experts_per_sm, num_experts);
        if expert_begin_idx < expert_end_idx: {
          for i in T.serial(tx, num_tokens, threads): {
            for j in T.serial(num_topk): {
              expert_idx = T.alloc_var("int32");
              expert_idx = topk_idx[i, j];
              if expert_begin_idx <= expert_idx and expert_idx < expert_end_idx: {
                tokens_per_expert_per_thread[tx, expert_idx - expert_begin_idx] += 1
              }
            }
          };
          if expert_begin_idx + tx < expert_end_idx: {
            sum = T.alloc_var("int32");
            sum = 0;
            for i in T.serial(threads): {
              sum += tokens_per_expert_per_thread[i, tx]
            };
            num_tokens_per_expert[expert_begin_idx + tx] = sum
          }
        };
        sm_begin = T.alloc_var("int32");
        sm_begin = T.ceildiv(num_experts, experts_per_sm);
        rank_begin_idx = T.alloc_var("int32");
        rank_begin_idx = (bx - sm_begin) * ranks_per_sm;
        rank_end_idx = T.alloc_var("int32");
        rank_end_idx = T.min(rank_begin_idx + ranks_per_sm, num_ranks);
        if rank_begin_idx >= 0 and rank_begin_idx < rank_end_idx: {
          tokens_per_rank_per_thread = T.alloc_shared([threads, ranks_per_sm], "int32");
          T.clear(tokens_per_rank_per_thread);
          expert_begin = T.alloc_var("int32");
          expert_begin = rank_begin_idx * experts_per_rank;
          expert_end = T.alloc_var("int32");
          expert_end = rank_end_idx * experts_per_rank;
          for i in T.serial(tx, num_tokens, threads): {
            is_in_rank = T.alloc_local([ranks_per_sm], "int32");
            T.clear(is_in_rank);
            for j in T.serial(num_topk): {
              expert_idx = T.alloc_var("int32");
              rank_idx = T.alloc_var("int32");
              expert_idx = topk_idx[i, j];
              if expert_begin <= expert_idx and expert_idx < expert_end: {
                rank_idx = expert_idx // experts_per_rank - rank_begin_idx;
                is_in_rank[rank_idx] += 1
              }
            };
            for j in T.serial(rank_begin_idx, rank_end_idx): {
              if is_in_rank[j - rank_begin_idx] > 0: {
                is_token_in_rank[i, j] = True;
                tokens_per_rank_per_thread[tx, j - rank_begin_idx] += 1
              } else: {
                is_token_in_rank[i, j] = False
              }
            }
          };
          if rank_begin_idx + tx < rank_end_idx: {
            sum = T.alloc_var("int32");
            sum = 0;
            for i in T.serial(threads): {
              sum += tokens_per_rank_per_thread[i, tx]
            };
            num_tokens_per_rank[rank_begin_idx + tx] = sum
          }
        }
      }
    };
    return get_dispatch_layout_main
  }
}

end VeriTile.Bench.References.GetDispatchLayout
