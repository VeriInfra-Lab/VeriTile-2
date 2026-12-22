-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations
import VeriTile.TileLang

/-! #2582. Source projection of `dispatch.py`, `notify_dispatch_kernel.notify_dispatch_main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.NotifyDispatch
open VeriTile.TileLang

-- The actual scalar annotation stops the parser before elaboration.
run_cmd do
  let text := r#"def program : Program := tilescale {
  def notify_dispatch_kernel(num_ranks, num_experts, num_channels, expert_alignment): {
    threads = 128;
    num_local_experts = num_experts // num_ranks;
    num_warps = threads // 32;
    num_tokens = T.dynamic("num_tokens");
    @T.prim_func def notify_dispatch_main(rank: T.int32, num_tokens_per_rank: T.Tensor((num_ranks,), "int32"), num_tokens_per_expert: T.Tensor((num_experts,), "int32"), is_token_in_rank: T.Tensor((num_tokens, num_ranks), "bool"), moe_recv_counter_mapped: T.Tensor((1,), "int32"), moe_recv_expert_counter_mapped: T.Tensor((num_local_experts,), "int32"), per_rank_buffer: T.Tensor((num_ranks, num_ranks), "int32"), per_expert_buffer: T.Tensor((num_ranks, num_local_experts), "int32"), barrier_signal: T.Tensor((num_ranks,), "int32"), rank_prefix_matrix: T.Tensor((num_ranks, num_ranks), "int32"), channel_prefix_matrix: T.Tensor((num_ranks, num_channels), "int32"), channel_start_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_end_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32")): {
      with T.Kernel(num_ranks + 1, threads=threads) as bx: {
        tx = T.get_thread_binding();
        (lane_id, warp_id) = (tx % 32, tx // 32);
        if bx == 0: {
          T.sync_blocks(barrier_signal);
          if tx < num_ranks: {
            T.st(per_rank_buffer[rank, tx], num_tokens_per_rank[tx], dst_pe=tx);
            for i in T.serial(num_local_experts): {
              T.st(per_expert_buffer[rank, i], num_tokens_per_expert[tx * num_local_experts + i], dst_pe=tx)
            }
          };
          T.barrier_blocks(barrier_signal);
          if tx < num_ranks: {
            for i in T.serial(1, num_ranks): {
              per_rank_buffer[i, tx] += per_rank_buffer[i - 1, tx]
            };
            if tx == rank: {
              moe_recv_counter_mapped[0] = per_rank_buffer[num_ranks - 1, rank]
            }
          };
          if tx < num_local_experts: {
            sum = T.alloc_local([1], "int32");
            sum[0] = 0;
            for i in T.serial(0, num_ranks): {
              sum[0] += per_expert_buffer[i, tx]
            };
            sum[0] = T.ceildiv(sum[0], expert_alignment) * expert_alignment;
            moe_recv_expert_counter_mapped[tx] = sum[0]
          };
          T.sync_threads();
          T.copy(per_rank_buffer, rank_prefix_matrix);
          T.clear(channel_start_offset);
          T.clear(channel_end_offset);
          T.clear(channel_head_idx);
          T.clear(channel_tail_idx);
          T.barrier_blocks(barrier_signal)
        } else: {
          dst_rank = bx - 1;
          for channel_id in T.serial(warp_id, num_channels, num_warps): {
            num_tokens_per_channel = T.truncdiv(num_tokens + num_channels - 1, num_channels);
            token_start_idx = T.min(num_tokens_per_channel * channel_id, num_tokens);
            token_end_idx = T.min(token_start_idx + num_tokens_per_channel, num_tokens);
            cnt = T.alloc_var("int32");
            cnt = 0;
            for i in T.serial(token_start_idx + lane_id, token_end_idx, 32): {
              cnt += is_token_in_rank[i, dst_rank]
            };
            cnt = T.warp_reduce_sum(cnt);
            if T.shuffle_elect(32): {
              channel_prefix_matrix[dst_rank, channel_id] = cnt
            }
          };
          T.sync_threads();
          if tx == 0: {
            for i in T.serial(1, num_channels): {
              channel_prefix_matrix[dst_rank, i] += channel_prefix_matrix[dst_rank, i - 1]
            }
          }
        }
      }
    };
    return notify_dispatch_main
  }
}"#
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:7:48: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"
  let control := text.replace "rank: T.int32" "rank: T.Tensor((1,), T.int32)"
  -- A tensor gets past the signature. The full body still stops at the tuple assignment.
  match Lean.Parser.runParserCategory env `command control with
  | .ok _ => throwError "unexpected acceptance of the tuple assignment"
  | .error msg =>
    unless msg == "<input>:10:8: expected token" do
      throwError "unexpected body diagnostic: {msg}"
  let [header, _] := control.splitOn "with T.Kernel" | throwError "expected one kernel"
  let stub := header ++ "with T.Kernel(1, threads=1) as bx: { T.sync_threads() } }; return notify_dispatch_main } }"
  if let .error msg := Lean.Parser.runParserCategory env `command stub then
    throwError "tensor signature control: {msg}"

end VeriTile.Bench.References.NotifyDispatch
