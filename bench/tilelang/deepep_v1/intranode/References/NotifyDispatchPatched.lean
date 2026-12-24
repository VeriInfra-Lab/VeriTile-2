-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations; patched by notify-barrier-acquire.patch (system-scope acquire after the T.barrier_blocks exits at DD:70 and DD:99)
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! # #2804 F9 (K23): quoted patched reference of `notify_dispatch_main`

The quotation is `notify_dispatch_kernel.notify_dispatch_main` of the pinned `dispatch.py` after
`notify-barrier-acquire.patch`, the K23 repaired variant. It is the unpatched `NotifyDispatch`
quotation plus the two inserted exit-acquire blocks (patched lines 71–74 and 104–107).
`scripts/check_frontend_references.py` applies the patch to the pinned source, checks the patched
SHA-256, compares the Python ASTs and checks every pair of `patchedLines` against the patched
source. The unpatched `NotifyDispatch` quotation is unchanged.

**Admitted here.** `DD:57`, quoted as `(lane_id, warp_id) = (…)`, reads as the same
`Place.unpack` as the unparenthesised `lane_id, warp_id = …`, the same Python AST. The
parentheses come from the quotation's spelling; the pinned `DD:57` has none.

**Still refused (DL-150).** The scalar prim_func parameter `rank: T.int32`. The signed A3.1
type `Parameter` has no scalar constructor, so admitting it changes a signed row. Until the owner
decides, `programP1` elaborates the exact text after the named rewrite `P1` of #2622
(`rank: T.int32` becomes `rank: T.Tensor((1,), T.int32)`), which changes one parameter annotation
and no statement.

This is a front-end admission and quotation step only. It makes no execution, simulation or
hardware claim and changes no ledger row. -/
namespace VeriTile.Bench.References.NotifyDispatchPatched
open VeriTile.TileLang VeriTile.Bench.References.NcAdmission

/-- The quotation text. -/
def text : String := r#"def program : Program := tilescale {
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
          barrier_acq = T.alloc_var("int32");
          if tx < num_ranks: {
            T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")
          };
          T.sync_threads();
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
          T.barrier_blocks(barrier_signal);
          barrier_acq = T.alloc_var("int32");
          if tx < num_ranks: {
            T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")
          };
          T.sync_threads()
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

/-- Line ids in the patched `dispatch.py` and the source statement on each line. -/
def patchedLines : List (Nat × String) :=
  [(57, "lane_id, warp_id = tx % 32, tx // 32"),
   (70, "T.barrier_blocks(barrier_signal)"),
   (71, "barrier_acq = T.alloc_var(\"int32\")"),
   (72, "if tx < num_ranks:"),
   (73, "T.ld(barrier_signal[tx], barrier_acq, sem=\"acquire\", scope=\"sys\")"),
   (74, "T.sync_threads()"),
   (103, "T.barrier_blocks(barrier_signal)"),
   (104, "barrier_acq = T.alloc_var(\"int32\")"),
   (105, "if tx < num_ranks:"),
   (106, "T.ld(barrier_signal[tx], barrier_acq, sem=\"acquire\", scope=\"sys\")"),
   (107, "T.sync_threads()")]

/- Every quoted patched line occurs in the quotation, in its brace spelling for the tuple. -/
#guard (patchedLines.filter (·.1 != 57)).all fun (_, code) => (text.splitOn code).length > 1
#guard (text.splitOn "(lane_id, warp_id) = (tx % 32, tx // 32)").length == 2
#guard (text.splitOn "T.ld(barrier_signal[tx], barrier_acq, sem=\"acquire\", scope=\"sys\")").length == 3

-- The exact text still stops at the scalar annotation (DL-150).
run_cmd do
  match Lean.Parser.runParserCategory (← Lean.getEnv) `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:7:48: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"

run_cmd defineProgram "programP1" text [p1]

/- DD:57 elaborates: the second statement of the launch body unpacks the lane and warp ids. -/
#guard match programP1.definition with
  | .factory _ _ prim _ => prim.body.any fun
    | .kernel _ _ (_ :: s :: _) => s == .assign (.unpack [`lane_id, `warp_id])
        (.tuple [.binary .mod (.ident `tx) (.integer 32), .binary .floorDiv (.ident `tx) (.integer 32)])
    | _ => false
  | _ => false

end VeriTile.Bench.References.NotifyDispatchPatched
