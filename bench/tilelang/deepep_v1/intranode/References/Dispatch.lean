-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations
import VeriTile.TileLang

/-! #2582. Source projection of `dispatch.py`, `dispatch_kernel.dispatch_main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.Dispatch
open VeriTile.TileLang

/-- The quotation text. `NcAdmission` elaborates it with named parse rewrites (#2622). -/
def text : String := r#"def program : Program := tilescale {
  def dispatch_kernel(num_ranks, num_max_send_tokens, num_recv_buffer_tokens, hidden, num_topk, num_experts, num_sms, dtype="bfloat16"): {
    threads = 768;
    TMABytesPerWarp = 8192;
    smem_size = TMABytesPerWarp * threads // 32;
    num_threads_per_rank = threads // num_ranks;
    num_channels = num_sms // 2;
    num_local_experts = num_experts // num_ranks;
    num_warps = threads // 32;
    num_warps_per_rank = num_warps // num_ranks;
    num_tokens = T.dynamic("num_tokens");
    num_recv_tokens = T.dynamic("num_recv_tokens");
    @T.prim_func def dispatch_main(rank: T.int32, recv_x: T.Tensor((num_recv_tokens, hidden), dtype), recv_src_idx: T.Tensor((num_recv_tokens,), "int32"), recv_topk_idx: T.Tensor((num_recv_tokens, num_topk), "int64"), recv_topk_weights: T.Tensor((num_recv_tokens, num_topk), "float"), recv_channel_offset: T.Tensor([num_ranks, num_channels], "int32"), send_head: T.Tensor([num_tokens, num_ranks], "int32"), x: T.Tensor([num_tokens, hidden], dtype), topk_idx: T.Tensor([num_tokens, num_topk], "int64"), topk_weights: T.Tensor([num_tokens, num_topk], "float32"), is_token_in_rank: T.Tensor([num_tokens, num_ranks], "bool"), rank_prefix_matrix: T.Tensor([num_ranks, num_ranks], "int32"), channel_prefix_matrix: T.Tensor([num_ranks, num_channels], "int32"), channel_start_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_end_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_x_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, hidden], dtype), channel_src_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens], "int32"), channel_topk_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, num_topk], "int64"), channel_topk_weights_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, num_topk], "float32")): {
      with T.Kernel(num_sms, threads=threads) as bx: {
        tx = T.get_thread_binding();
        lane_id = tx % 32;
        responsible_rank = tx // num_threads_per_rank;
        responsible_channel = bx // 2;
        if bx % 2 == 0: {
          send_warp_id_in_rank = tx % num_threads_per_rank // 32;
          if send_warp_id_in_rank == 0 and T.shuffle_elect(32): {
            value = T.alloc_var("int32");
            value = T.if_then_else(responsible_channel > 0, channel_prefix_matrix[responsible_rank, responsible_channel - 1], 0);
            T.st(channel_start_offset[responsible_channel, rank], -value - 1, scope="sys", sem="relaxed", dst_pe=responsible_rank);
            value = channel_prefix_matrix[responsible_rank, responsible_channel];
            T.st(channel_end_offset[responsible_channel, rank], -value - 1, scope="sys", sem="relaxed", dst_pe=responsible_rank)
          };
          T.sync_warp();
          num_tokens_per_channel = T.truncdiv(num_tokens + num_channels - 1, num_channels);
          token_start_idx = T.alloc_var("int32");
          token_start_idx = T.min(num_tokens_per_channel * responsible_channel, num_tokens);
          token_end_idx = T.alloc_var("int32");
          token_end_idx = T.min(token_start_idx + num_tokens_per_channel, num_tokens);
          cached_channel_tail_idx = T.alloc_var("int32");
          cached_channel_tail_idx = 0;
          token_idx = T.alloc_var("int32");
          token_idx = token_start_idx;
          while token_idx < token_end_idx: {
            if T.shuffle_elect(32): {
              T.wait_ge(channel_head_idx[responsible_channel, rank], num_max_send_tokens + cached_channel_tail_idx - num_recv_buffer_tokens, responsible_rank)
            };
            T.sync_warp();
            chunk_token_idx = T.alloc_var("int32");
            chunk_token_idx = 0;
            while chunk_token_idx < num_max_send_tokens and token_idx < token_end_idx: {
              if token_idx % num_warps_per_rank == send_warp_id_in_rank and T.shuffle_elect(32): {
                send_head[token_idx, responsible_rank] = T.if_then_else(is_token_in_rank[token_idx, responsible_rank], cached_channel_tail_idx, -1)
              };
              if not is_token_in_rank[token_idx, responsible_rank]: {
                token_idx += 1;
                continue
              };
              dst_slot_idx = T.alloc_var("int32");
              dst_slot_idx = cached_channel_tail_idx % num_recv_buffer_tokens;
              cached_channel_tail_idx += 1;
              if cached_channel_tail_idx % num_warps_per_rank == send_warp_id_in_rank: {
                T.put_warp(T.address_of(x[token_idx, 0]), T.address_of(channel_x_buffers[responsible_channel, rank, dst_slot_idx, 0]), hidden, dst_pe=responsible_rank, unroll_factor=4, enable_aggressive_vectorize=True);
                if T.shuffle_elect(32): {
                  T.st(channel_src_idx_buffers[responsible_channel, rank, dst_slot_idx], token_idx, dst_pe=responsible_rank)
                };
                if lane_id < num_topk: {
                  recv_expert_begin = responsible_rank * num_local_experts;
                  recv_expert_end = recv_expert_begin + num_local_experts;
                  idx_value = T.alloc_var("int64");
                  T.ld(topk_idx[token_idx, lane_id], idx_value, nc=True);
                  idx_value = T.if_then_else(recv_expert_begin <= T.cast(idx_value, "int32") < recv_expert_end, idx_value - recv_expert_begin, -1);
                  T.st(channel_topk_idx_buffers[responsible_channel, rank, dst_slot_idx, lane_id], idx_value, dst_pe=responsible_rank);
                  weight_value = T.alloc_var("float32");
                  T.ld(topk_weights[token_idx, lane_id], weight_value, nc=True);
                  weight_value = T.if_then_else(idx_value >= 0, weight_value, 0);
                  T.st(channel_topk_weights_buffers[responsible_channel, rank, dst_slot_idx, lane_id], weight_value, dst_pe=responsible_rank)
                }
              };
              chunk_token_idx += 1;
              token_idx += 1
            };
            T.sync_threads(responsible_rank, num_threads_per_rank);
            if send_warp_id_in_rank == 0 and T.shuffle_elect(32): {
              T.st(channel_tail_idx[responsible_channel, rank], cached_channel_tail_idx, scope="sys", sem="release", dst_pe=responsible_rank)
            }
          }
        } else: {
          recv_thread_id_in_rank = tx % num_threads_per_rank;
          recv_warp_id_in_rank = recv_thread_id_in_rank // 32;
          rank_offset = T.if_then_else(responsible_rank > 0, rank_prefix_matrix[responsible_rank - 1, rank], 0);
          total_offset = T.alloc_var("int32");
          num_tokens_to_recv = T.alloc_var("int32");
          if T.shuffle_elect(32): {
            T.wait_ne(channel_start_offset[responsible_channel, responsible_rank], 0);
            T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem="volatile");
            T.wait_ne(channel_end_offset[responsible_channel, responsible_rank], 0);
            T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem="volatile");
            total_offset = -total_offset - 1;
            num_tokens_to_recv = -num_tokens_to_recv - 1;
            if recv_warp_id_in_rank == 0: {
              recv_channel_offset[responsible_rank, responsible_channel] = total_offset
            };
            num_tokens_to_recv -= total_offset
          };
          total_offset = T.tvm_warp_shuffle(-1, total_offset, 0, 32, 32);
          total_offset += rank_offset;
          num_tokens_to_recv = T.tvm_warp_shuffle(-1, num_tokens_to_recv, 0, 32, 32);
          shared_channel_tail_idx = T.alloc_shared([num_ranks], "int32");
          cached_channel_head_idx = T.alloc_var("int32");
          cached_channel_head_idx = 0;
          cached_channel_tail_idx = T.alloc_var("int32");
          cached_channel_tail_idx = 0;
          while num_tokens_to_recv > 0: {
            while recv_thread_id_in_rank == 0: {
              T.ld(channel_tail_idx[responsible_channel, responsible_rank], cached_channel_tail_idx, sem="acquire", scope="sys");
              if cached_channel_head_idx != cached_channel_tail_idx: {
                shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx;
                break
              }
            };
            T.sync_threads(responsible_rank, num_threads_per_rank);
            cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];
            num_cur_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
            for chunk_idx in T.serial(recv_warp_id_in_rank, num_cur_recv_tokens, num_warps_per_rank): {
              token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
              T.put_warp(T.address_of(channel_x_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, 0]), T.address_of(recv_x[total_offset + chunk_idx, 0]), hidden, -1, 5, enable_aggressive_vectorize=True)
            };
            for chunk_idx in T.serial(cached_channel_head_idx + recv_thread_id_in_rank, cached_channel_tail_idx, num_threads_per_rank): {
              local_src_idx = T.alloc_var("int32");
              T.ld(channel_src_idx_buffers[responsible_channel, responsible_rank, chunk_idx % num_recv_buffer_tokens], local_src_idx, nc=True);
              recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] = local_src_idx
            };
            for idx in T.serial(recv_thread_id_in_rank, num_cur_recv_tokens * num_topk, num_threads_per_rank): {
              chunk_idx = idx // num_topk;
              token_topk_idx = idx % num_topk;
              token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
              recv_topk_idx[total_offset + chunk_idx, token_topk_idx] = channel_topk_idx_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, token_topk_idx];
              recv_topk_weights[total_offset + chunk_idx, token_topk_idx] = channel_topk_weights_buffers[responsible_channel, responsible_rank, token_idx_in_buffer, token_topk_idx]
            };
            cached_channel_head_idx += num_cur_recv_tokens;
            total_offset += num_cur_recv_tokens;
            T.sync_threads(responsible_rank, num_threads_per_rank);
            if recv_warp_id_in_rank == num_warps_per_rank - 1 and T.shuffle_elect(32): {
              T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="relaxed")
            };
            num_tokens_to_recv -= num_cur_recv_tokens
          }
        }
      }
    };
    return dispatch_main
  }
}"#

-- The actual scalar annotation stops the parser before elaboration.
run_cmd do
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:13:41: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"
  let control := text.replace "rank: T.int32" "rank: T.Tensor((1,), T.int32)"
  -- A tensor gets past the signature. The full body still stops at the chained comparison.
  match Lean.Parser.runParserCategory env `command control with
  | .ok _ => throwError "unexpected acceptance of the chained comparison"
  | .error msg =>
    unless msg == "<input>:66:93: expected ')' or ','" do
      throwError "unexpected body diagnostic: {msg}"
  let [header, _] := control.splitOn "with T.Kernel" | throwError "expected one kernel"
  let stub := header ++ "with T.Kernel(1, threads=1) as bx: { T.sync_threads() } }; return dispatch_main } }"
  if let .error msg := Lean.Parser.runParserCategory env `command stub then
    throwError "tensor signature control: {msg}"

end VeriTile.Bench.References.Dispatch
