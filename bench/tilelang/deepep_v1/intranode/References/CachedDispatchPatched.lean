-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations; patched by dispatch-release.patch (system-scope volatile reads at DD:674 and DD:676, release head store at DD:740)
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! # #2804 F9 (K26): quoted patched reference of `cached_dispatch_main`

The quotation is `cached_dispatch_kernel.cached_dispatch_main` of the pinned `dispatch.py` after
the `dispatch.py` hunks of `experiments/interp_gpu/deepep_v1/dispatch-release.patch`, the K26
repaired variant. It is the unpatched `CachedDispatch` quotation with three patched lines:
`DD:674` and `DD:676` gain `scope="sys"`, and `DD:740` stores with `sem="release"`. The patch
replaces lines one for one, so the patched line ids equal the pinned ones.
`scripts/check_frontend_references.py` applies the patch to the pinned source with `git apply`,
checks the patched SHA-256 (the value `check_sources.py` records), compares the Python ASTs and
checks every pair of `patchedLines` against the patched source. The unpatched `CachedDispatch`
quotation is unchanged.

**Still refused (DL-150).** `DD:548`, the scalar `rank: T.int32`: the signed A3.1 type
`Parameter` has no scalar constructor. The owner decides (tier B). Until then `programP1`
elaborates the exact text after the named rewrite `P1` of #2622 (`rank` becomes a one-element
tensor), which changes one parameter annotation and no statement.

This is a front-end admission and quotation step only. It makes no execution, simulation or
hardware claim and changes no ledger row. -/
namespace VeriTile.Bench.References.CachedDispatchPatched
open VeriTile.TileLang VeriTile.Bench.References.NcAdmission

/-- The quotation text. -/
def text : String := r#"def program : Program := tilescale {
  def cached_dispatch_kernel(num_ranks, num_tokens, num_max_send_tokens, num_recv_buffer_tokens, hidden, num_sms, dtype="bfloat16"): {
    threads = 768;
    TMABytesPerWarp = 8192;
    smem_size = TMABytesPerWarp * threads // 32;
    num_threads_per_rank = threads // num_ranks;
    num_channels = num_sms // 2;
    num_warps = threads // 32;
    num_warps_per_rank = num_warps // num_ranks;
    num_recv_tokens = T.dynamic("num_recv_tokens");
    @T.prim_func def cached_dispatch_main(rank: T.int32, recv_x: T.Tensor((num_recv_tokens, hidden), dtype), recv_src_idx: T.Tensor((num_recv_tokens,), "int32"), recv_channel_offset: T.Tensor([num_ranks, num_channels], "int32"), send_head: T.Tensor([num_tokens, num_ranks], "int32"), x: T.Tensor([num_tokens, hidden], dtype), is_token_in_rank: T.Tensor([num_tokens, num_ranks], "bool"), rank_prefix_matrix: T.Tensor([num_ranks, num_ranks], "int32"), channel_prefix_matrix: T.Tensor([num_ranks, num_channels], "int32"), channel_start_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_end_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_x_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens, hidden], dtype), channel_src_idx_buffers: T.Tensor([num_channels, num_ranks, num_recv_buffer_tokens], "int32")): {
      with T.Kernel(num_sms, threads=threads) as bx: {
        tx = T.get_thread_binding();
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
          num_tokens_per_channel = T.alloc_var("int32", init=T.ceildiv(num_tokens, num_channels));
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
                }
              };
              chunk_token_idx += 1;
              token_idx += 1
            };
            T.sync_threads(responsible_rank, num_threads_per_rank);
            if T.shuffle_elect(96): {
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
            cached_channel_head_idx += num_cur_recv_tokens;
            total_offset += num_cur_recv_tokens;
            T.sync_threads(responsible_rank, num_threads_per_rank);
            if T.shuffle_elect(96): {
              T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="release")
            };
            num_tokens_to_recv -= num_cur_recv_tokens
          }
        }
      }
    };
    return cached_dispatch_main
  }
}"#

/-- Line ids in the patched `dispatch.py` and the source statement on each line. -/
def patchedLines : List (Nat × String) :=
  [(548, "rank: T.int32,"),
   (674, "T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem=\"volatile\", scope=\"sys\")"),
   (676, "T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem=\"volatile\", scope=\"sys\")"),
   (740, "T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope=\"sys\", sem=\"release\")")]

/- Every quoted patched line occurs once in the quotation. -/
#guard patchedLines.all fun (_, code) => (text.splitOn code).length == 2

-- The exact text stops at the scalar annotation (DL-150); with a tensor `rank` it parses.
run_cmd do
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:11:48: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"

run_cmd defineProgram "programP1" text [p1]

/- The three patched operands elaborate. Against the unpatched `NcAdmission.k26Original`, the
memory-order strings change exactly as the patch says: two more `"sys"` scopes (DD:674, DD:676)
and one `"relaxed"` turned `"release"` (DD:740). -/
def count (p : Program) (s : String) : Nat := ((reprStr p).splitOn s).length - 1
#guard count programP1 "\"sys\"" == count NcAdmission.k26Original "\"sys\"" + 2
#guard count programP1 "\"release\"" == count NcAdmission.k26Original "\"release\"" + 1
#guard count programP1 "\"relaxed\"" + 1 == count NcAdmission.k26Original "\"relaxed\""
#guard count programP1 "\"volatile\"" == count NcAdmission.k26Original "\"volatile\""

end VeriTile.Bench.References.CachedDispatchPatched
