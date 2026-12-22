-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/combine.py:1-415
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations
import VeriTile.TileLang

/-! #2582. Source projection of `combine.py`, `cached_notify_combine_kernel.cached_notify_combine_main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.CachedNotifyCombine
open VeriTile.TileLang

def program : Program := tilescale {
  def cached_notify_combine_kernel(num_ranks, num_sms): {
    num_channels = num_sms // 2;
    threads = max(128, 32 * num_ranks);
    num_recv_tokens = T.dynamic("num_recv_tokens");
    @T.prim_func def cached_notify_combine_main(send_head: T.Tensor([num_recv_tokens, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32"), barrier_signal: T.Tensor((num_ranks,), "int32")): {
      with T.Kernel(num_channels + 1, threads=threads) as bx: {
        tx = T.get_thread_binding();
        if bx == 0: {
          T.sync_blocks(barrier_signal);
          T.clear(channel_head_idx);
          T.clear(channel_tail_idx);
          T.barrier_blocks(barrier_signal)
        } else: {
          channel_id = bx - 1;
          rank_id = tx // 32;
          lane_id = tx % 32;
          if rank_id >= num_ranks: {
            T.thread_return()
          };
          tokens_per_channel = T.ceildiv(num_recv_tokens, num_channels);
          token_start_idx = T.min(tokens_per_channel * channel_id, num_recv_tokens);
          token_end_idx = T.min(token_start_idx + tokens_per_channel, num_recv_tokens);
          last_head = T.alloc_var("int32", init=2 ** 25);
          for token_idx_tail in T.serial(token_end_idx - 1, token_start_idx - 1, -32): {
            token_idx = token_idx_tail - lane_id;
            current_head = T.alloc_var("int32");
            if token_idx >= token_start_idx: {
              T.ld(send_head[token_idx, rank_id], current_head, nc=True)
            } else: {
              current_head = -1
            };
            expected_head = T.alloc_var("int32");
            expected_head = 0;
            for j in T.serial(T.min(32, token_idx_tail - token_start_idx + 1)): {
              head = T.tvm_warp_shuffle(-1, current_head, j, 32, 32);
              if head < 0: {
                if lane_id == j: {
                  expected_head = -last_head - 1
                }
              } else: {
                last_head = head
              }
            };
            if current_head < 0 and token_idx >= token_start_idx: {
              send_head[token_idx, rank_id] = expected_head
            }
          }
        }
      }
    };
    return cached_notify_combine_main
  }
}

end VeriTile.Bench.References.CachedNotifyCombine
