-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/combine.py:1-415
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations
import VeriTile.TileLang

/-! #2582. Source projection of `combine.py`, `combine_kernel.combine_main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.Combine
open VeriTile.TileLang

/-- The quotation text. `NcAdmission` elaborates it with named parse rewrites (#2622). -/
def text : String := r#"def program : Program := tilescale {
  def combine_kernel(num_ranks, num_max_send_tokens, num_recv_buffer_tokens, hidden, num_topk, num_sms, dtype="bfloat16"): {
    num_tokens = T.dynamic("num_tokens");
    num_recv_tokens = T.dynamic("num_recv_tokens");
    num_channels = num_sms // 2;
    threads = 768;
    warps = threads // 32;
    warps_per_rank = warps // num_ranks;
    threads_per_rank = threads // num_ranks;
    TMABytesPerWarp = 4096;
    smem_size = TMABytesPerWarp * (threads // 32);
    num_stages = 8;
    assert hidden % 8 == 0;
    @T.prim_func def combine_main(rank: T.int32, x: T.Tensor([num_tokens, hidden], dtype), topk_weights: T.Tensor([num_tokens, num_topk], "float32"), src_idx: T.Tensor([num_tokens], "int32"), recv_x: T.Tensor([num_recv_tokens, hidden], dtype), recv_topk_weights: T.Tensor([num_recv_tokens, num_topk], "float32"), rank_prefix_matrix: T.Tensor([num_ranks, num_ranks], "int32"), channel_prefix_matrix: T.Tensor([num_ranks, num_channels], "int32"), send_head: T.Tensor([num_recv_tokens, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_x_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, hidden], dtype), channel_src_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens], "int32"), channel_topk_weights_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, num_topk], "float32")): {
      with T.Kernel(num_sms, threads=threads) as bx: {
        tx = T.get_thread_binding();
        lane_id = tx % 32;
        warp_id = tx // 32;
        responsible_channel = bx // 2;
        if bx % 2 == 0: {
          send_rank_id = (responsible_channel + warp_id) % num_ranks;
          send_warp_id_in_rank = warp_id // num_ranks;
          rank_offset = T.if_then_else(send_rank_id > 0, rank_prefix_matrix[send_rank_id - 1, rank], 0);
          num_rank_tokens = rank_prefix_matrix[send_rank_id, rank] - rank_offset;
          channel_offset = channel_prefix_matrix[send_rank_id, responsible_channel];
          num_channel_tokens = T.if_then_else(responsible_channel == num_channels - 1, num_rank_tokens, channel_prefix_matrix[send_rank_id, responsible_channel + 1]) - channel_offset;
          token_start_idx = rank_offset + channel_offset;
          token_end_idx = token_start_idx + num_channel_tokens;
          current_channel_tail_idx = T.alloc_var("int32");
          current_channel_tail_idx = 0;
          token_idx = T.alloc_var("int32");
          token_idx = token_start_idx;
          while token_idx < token_end_idx: {
            num_round_tokens = T.min(num_max_send_tokens, token_end_idx - token_idx);
            if T.shuffle_elect(32): {
              T.wait_ge(channel_head_idx[responsible_channel, rank], current_channel_tail_idx + num_round_tokens - num_recv_buffer_tokens, peer=send_rank_id)
            };
            T.sync_warp();
            for i in T.serial(send_warp_id_in_rank, num_round_tokens, warps_per_rank): {
              dst_slot_idx = T.alloc_var("int32");
              dst_slot_idx = (current_channel_tail_idx + i) % num_recv_buffer_tokens;
              T.put_warp(T.address_of(x[token_idx + i, 0]), T.address_of(channel_x_buffers[responsible_channel, rank, dst_slot_idx, 0]), hidden, dst_pe=send_rank_id, unroll_factor=4, enable_aggressive_vectorize=True);
              idx = T.alloc_var("int32");
              if T.shuffle_elect(32): {
                T.ld(src_idx[token_idx + i], idx, nc=True);
                T.st(channel_src_idx_buffers[responsible_channel, rank, dst_slot_idx], idx, dst_pe=send_rank_id)
              };
              if num_topk > 0 and lane_id < num_topk: {
                weight = T.alloc_var("float32");
                T.ld(topk_weights[token_idx + i, lane_id], weight, nc=True);
                T.st(channel_topk_weights_buffers[responsible_channel, rank, dst_slot_idx, lane_id], weight, dst_pe=send_rank_id)
              }
            };
            token_idx += num_round_tokens;
            current_channel_tail_idx += num_round_tokens;
            T.sync_threads(send_rank_id, threads_per_rank);
            if T.shuffle_elect(96): {
              T.st(channel_tail_idx[responsible_channel, rank], current_channel_tail_idx, scope="sys", sem="release", dst_pe=send_rank_id)
            }
          }
        } else: {
          warp_channel_head_idx = T.alloc_shared([warps, num_ranks], "int32", scope="shared");
          shared_channel_tail_idx = T.alloc_shared([32], "int32", scope="shared");
          warp_retired = T.alloc_shared([warps], "bool", scope="shared");
          if tx < warps: {
            warp_retired[tx] = False
          };
          if lane_id < num_ranks: {
            warp_channel_head_idx[warp_id, lane_id] = 0
          };
          if tx < 32: {
            shared_channel_tail_idx[tx] = 0
          };
          T.sync_threads();
          if tx < 32: {
            last_head = T.alloc_var("int32");
            last_head = 0;
            while lane_id < num_ranks: {
              retired = T.alloc_var("bool");
              retired = True;
              for i in T.serial(1, warps): {
                retired = retired and warp_retired[i]
              };
              if retired: {
                break
              };
              new_tail = T.alloc_var("int32");
              T.ld(channel_tail_idx[responsible_channel, lane_id], new_tail, sem="acquire", scope="sys");
              T.st(shared_channel_tail_idx[lane_id], new_tail, sem="release", scope="cta");
              min_head = T.alloc_var("int32");
              min_head = 2 ** 31 - 1;
              for i in T.serial(1, warps): {
                if not warp_retired[i]: {
                  min_head = T.min(min_head, warp_channel_head_idx[i, lane_id])
                }
              };
              if min_head != 2 ** 31 - 1 and min_head > last_head: {
                last_head = min_head;
                T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="relaxed", scope="sys")
              }
            }
          } else: {
            num_tokens_per_channel = T.truncdiv(num_recv_tokens + num_channels - 1, num_channels);
            token_start_idx = T.min(num_tokens_per_channel * responsible_channel, num_recv_tokens);
            token_end_idx = T.min(token_start_idx + num_tokens_per_channel, num_recv_tokens);
            for token_idx in T.serial(token_start_idx + warp_id - 1, token_end_idx, warps - 1): {
              expected_head = T.alloc_var("int32");
              expected_head = -1;
              if lane_id < num_ranks: {
                T.ld(send_head[token_idx, lane_id], expected_head, nc=True)
              };
              condvar = T.alloc_var("int32");
              T.ld(shared_channel_tail_idx[lane_id], condvar, sem="acquire", scope="cta");
              while T.warp_any(condvar <= expected_head and expected_head >= 0): {
                T.ld(shared_channel_tail_idx[lane_id], condvar, sem="acquire", scope="cta");
                continue
              };
              T.sync_warp();
              num_topk_ranks = T.alloc_var("int32");
              num_topk_ranks = 0;
              topk_ranks = T.alloc_local([num_ranks], "int32");
              slot_indices = T.alloc_local([num_ranks], "int32");
              for i in T.serial(num_ranks): {
                expected_head_i = T.tvm_warp_shuffle(-1, expected_head, i, 32, 32);
                if expected_head_i >= 0: {
                  slot_indices[num_topk_ranks] = expected_head_i % num_recv_buffer_tokens;
                  topk_ranks[num_topk_ranks] = i;
                  num_topk_ranks += 1
                }
              };
              recv_value = T.alloc_local([num_ranks, 8], dtype);
              values = T.alloc_local([8], "float32");
              for i in T.serial(lane_id, hidden // 8, 32): {
                T.clear(values);
                for j in T.serial(num_topk_ranks): {
                  for k in T.vectorized(8): {
                    T.ld(channel_x_buffers[responsible_channel, topk_ranks[j], slot_indices[j], i * 8 + k], recv_value[j, k], nc=True)
                  }
                };
                for j in T.serial(num_topk_ranks): {
                  for k in T.vectorized(8): {
                    values[k] += recv_value[j, k]
                  }
                };
                for j in T.vectorized(8): {
                  recv_x[token_idx, i * 8 + j] = values[j]
                }
              };
              if lane_id < num_topk: {
                weight_sum = T.alloc_var("float32");
                weight_sum = 0;
                for i in T.serial(num_topk_ranks): {
                  weight = T.alloc_var("float32");
                  T.ld(channel_topk_weights_buffers[responsible_channel, topk_ranks[i], slot_indices[i], lane_id], weight, nc=True);
                  weight_sum += weight
                };
                recv_topk_weights[token_idx, lane_id] = weight_sum
              };
              if lane_id < num_ranks: {
                warp_channel_head_idx[warp_id, lane_id] = T.if_then_else(expected_head < 0, -expected_head - 1, expected_head + 1)
              }
            };
            T.sync_warp();
            if T.shuffle_elect(32): {
              warp_retired[warp_id] = True
            }
          }
        }
      }
    };
    return combine_main
  }
}"#

-- The actual scalar annotation stops the parser before elaboration.
run_cmd do
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:14:40: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"
  let control := text.replace "rank: T.int32" "rank: T.Tensor((1,), T.int32)"
  if let .error msg := Lean.Parser.runParserCategory env `command control then
    throwError "tensor parameter control: {msg}"

end VeriTile.Bench.References.Combine
