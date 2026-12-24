-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations; patched by dispatch-release.patch (system-scope volatile reads at DD:432 and DD:434, release head store at DD:511)
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! # #2804 F9 (K25): quoted patched reference of `dispatch_main`

The quotation is `dispatch_kernel.dispatch_main` of the pinned `dispatch.py` after the
`dispatch.py` hunks of `experiments/interp_gpu/deepep_v1/dispatch-release.patch`, the K25 repaired
variant. It is the unpatched `Dispatch` quotation with three patched lines: `DD:432` and `DD:434`
gain `scope="sys"`, and `DD:511` stores with `sem="release"`. The patch replaces lines one for
one, so the patched line ids equal the pinned ones. `scripts/check_frontend_references.py`
applies the patch to the pinned source with `git apply`, checks the patched SHA-256 (the value
`check_sources.py` records), compares the Python ASTs and checks every pair of `patchedLines`
against the patched source. The unpatched `Dispatch` quotation is unchanged.

**Still refused.**
- `DD:271`, the scalar `rank: T.int32` (DL-150): the signed A3.1 type `Parameter` has no scalar
  constructor. The owner decides (tier B).
- `DD:385`, the chained comparison `recv_expert_begin <= T.cast(idx_value, "int32") < recv_expert_end`
  (DL-151). The subset rejects Python comparison chains, as `tests/lean/TileLangPrecedence` checks.
  At the pinned TVM `23bce012`, `ExprEvaluator._eval_compare` evaluates each operand once and
  combines the pairwise comparisons with `And`, so the chain is `(a <= b) and (b < c)` and P2
  matches the toolchain.

`programP1P2` elaborates the exact text after the named rewrites `P1` (`rank` becomes a
one-element tensor) and `P2` (the chain becomes `a <= b and b < c`, the Python reading) of #2622.
Neither rewrite changes a statement outside `DD:271` and `DD:385`.

This is a front-end admission and quotation step only. It makes no execution, simulation or
hardware claim and changes no ledger row. -/
namespace VeriTile.Bench.References.DispatchPatched
open VeriTile.TileLang VeriTile.Bench.References.NcAdmission

/-- The quotation text. -/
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
            T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem="volatile", scope="sys");
            T.wait_ne(channel_end_offset[responsible_channel, responsible_rank], 0);
            T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem="volatile", scope="sys");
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
              T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="release")
            };
            num_tokens_to_recv -= num_cur_recv_tokens
          }
        }
      }
    };
    return dispatch_main
  }
}"#

/-- Line ids in the patched `dispatch.py` and the source statement on each line. -/
def patchedLines : List (Nat × String) :=
  [(271, "rank: T.int32,"),
   (385, "recv_expert_begin <= T.cast(idx_value, \"int32\") < recv_expert_end, idx_value - recv_expert_begin, -1"),
   (432, "T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem=\"volatile\", scope=\"sys\")"),
   (434, "T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem=\"volatile\", scope=\"sys\")"),
   (511, "T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope=\"sys\", sem=\"release\")")]

/- Every quoted patched line occurs once in the quotation. -/
#guard patchedLines.all fun (_, code) => (text.splitOn code).length == 2

-- The exact text stops at the scalar annotation (DL-150). With a tensor `rank`, it stops at
-- the chained comparison of DD:385 (DL-151).
run_cmd do
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:13:41: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"
  match Lean.Parser.runParserCategory env `command (← rewriteOnce text p1) with
  | .ok _ => throwError "unexpected acceptance of the chained comparison"
  | .error msg =>
    unless msg == "<input>:66:93: expected ')' or ','" do
      throwError "unexpected body diagnostic: {msg}"

run_cmd defineProgram "programP1P2" text [p1, p2]

/- The three patched operands elaborate. Against the unpatched `NcAdmission.k25Original`, the
memory-order strings change exactly as the patch says: two more `"sys"` scopes (DD:432, DD:434)
and one `"relaxed"` turned `"release"` (DD:511). -/
def count (p : Program) (s : String) : Nat := ((reprStr p).splitOn s).length - 1
#guard count programP1P2 "\"sys\"" == count NcAdmission.k25Original "\"sys\"" + 2
#guard count programP1P2 "\"release\"" == count NcAdmission.k25Original "\"release\"" + 1
#guard count programP1P2 "\"relaxed\"" + 1 == count NcAdmission.k25Original "\"relaxed\""
#guard count programP1P2 "\"volatile\"" == count NcAdmission.k25Original "\"volatile\""

end VeriTile.Bench.References.DispatchPatched
