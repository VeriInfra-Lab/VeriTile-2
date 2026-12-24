-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/combine.py:1-415
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations; patched by dispatch-release.patch (release head store at DC:265) and then combine-cta.patch (int32 retirement flag, CTA-scoped acquire loads and release stores on the shared arrays)
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! # #2804 F9 (K28): quoted patched reference of `combine_main`

The quotation is `combine_kernel.combine_main` of the pinned `combine.py` after the `combine.py`
hunk of `experiments/interp_gpu/deepep_v1/dispatch-release.patch` and then
`experiments/interp_gpu/deepep_v1/combine-cta.patch`, in the order `dispatch_variant.py` applies
them. That is the K28 repaired variant (G3 + G2(a)) of the #2597 plan. It is the unpatched
`Combine` quotation with these changes:
- `DC:265` (patched line 271) stores the channel head with `sem="release"`;
- `DC:230` and `DC:232`: the retirement flag `warp_retired` is an int32 array, cleared to 0;
- `DC:245–249` and `DC:259–264` (patched lines 247–249 and 263–268): every read of
  `warp_retired` and `warp_channel_head_idx` is an explicit `T.ld(…, sem="acquire", scope="cta")`;
- `DC:341–352` (patched lines 349–351 and 356): the head update and the retirement store are
  `T.st(…, sem="release", scope="cta")`.
`combine-cta.patch` inserts lines, so `patchedLines` uses line ids of the patched `combine.py`.
`scripts/check_frontend_references.py` applies both patches to the pinned source with
`git apply`, checks the patched SHA-256 (the value `check_sources.py` records for the CTA
variant), compares the Python ASTs and checks every pair of `patchedLines` against the patched
source. The unpatched `Combine` quotation is unchanged.

**Still refused (DL-150).** `DC:121`, the scalar `rank: T.int32`: the signed A3.1 type
`Parameter` has no scalar constructor. The owner decides (tier B). Until then `programP1`
elaborates the exact text after the named rewrite `P1` of #2622 (`rank` becomes a one-element
tensor), which changes one parameter annotation and no statement.

The `nc=True` loads of `DC:312` and `DC:333` (the #2605 repair, `NcAdmission.k28Repaired`) are a
different variant and stay in this quotation.

This is a front-end admission and quotation step only. It makes no execution, simulation or
hardware claim and changes no ledger row. -/
namespace VeriTile.Bench.References.CombinePatched
open VeriTile.TileLang VeriTile.Bench.References.NcAdmission

/-- The quotation text. -/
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
          warp_retired = T.alloc_shared([warps], "int32", scope="shared");
          if tx < warps: {
            warp_retired[tx] = 0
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
                retired_i = T.alloc_var("int32");
                T.ld(warp_retired[i], retired_i, sem="acquire", scope="cta");
                retired = retired and retired_i != 0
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
                retired_i = T.alloc_var("int32");
                T.ld(warp_retired[i], retired_i, sem="acquire", scope="cta");
                if retired_i == 0: {
                  head_i = T.alloc_var("int32");
                  T.ld(warp_channel_head_idx[i, lane_id], head_i, sem="acquire", scope="cta");
                  min_head = T.min(min_head, head_i)
                }
              };
              if min_head != 2 ** 31 - 1 and min_head > last_head: {
                last_head = min_head;
                T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="release", scope="sys")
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
                T.st(warp_channel_head_idx[warp_id, lane_id], T.if_then_else(expected_head < 0, -expected_head - 1, expected_head + 1), sem="release", scope="cta")
              }
            };
            T.sync_warp();
            if T.shuffle_elect(32): {
              T.st(warp_retired[warp_id], 1, sem="release", scope="cta")
            }
          }
        }
      }
    };
    return combine_main
  }
}"#

/-- Line ids in the patched `combine.py` and the source statement on each line. -/
def patchedLines : List (Nat × String) :=
  [(121, "rank: T.int32,"),
   (230, "warp_retired = T.alloc_shared([warps], \"int32\", scope=\"shared\")"),
   (232, "warp_retired[tx] = 0"),
   (247, "retired_i = T.alloc_var(\"int32\")"),
   (248, "T.ld(warp_retired[i], retired_i, sem=\"acquire\", scope=\"cta\")"),
   (249, "retired = retired and retired_i != 0"),
   (263, "retired_i = T.alloc_var(\"int32\")"),
   (264, "T.ld(warp_retired[i], retired_i, sem=\"acquire\", scope=\"cta\")"),
   (265, "if retired_i == 0:"),
   (266, "head_i = T.alloc_var(\"int32\")"),
   (267, "T.ld(warp_channel_head_idx[i, lane_id], head_i, sem=\"acquire\", scope=\"cta\")"),
   (268, "min_head = T.min(min_head, head_i)"),
   (271, "T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem=\"release\", scope=\"sys\")"),
   (349, "T.st(warp_channel_head_idx[warp_id, lane_id],"),
   (350, "T.if_then_else(expected_head < 0, -expected_head - 1, expected_head + 1),"),
   (351, "sem=\"release\", scope=\"cta\")"),
   (356, "T.st(warp_retired[warp_id], 1, sem=\"release\", scope=\"cta\")")]

/- Every quoted patched line occurs in the quotation; the brace spelling drops the trailing `:`
of line 265 and joins the three source lines 349–351 of one call. -/
#guard (patchedLines.filter (·.1 != 265)).all fun (_, code) => (text.splitOn code).length > 1
#guard (text.splitOn "if retired_i == 0: {").length == 2
#guard (text.splitOn "T.ld(warp_retired[i], retired_i, sem=\"acquire\", scope=\"cta\")").length == 3
#guard (text.splitOn "T.st(warp_channel_head_idx[warp_id, lane_id], T.if_then_else(expected_head < 0, -expected_head - 1, expected_head + 1), sem=\"release\", scope=\"cta\")").length == 2

-- The exact text stops at the scalar annotation (DL-150); with a tensor `rank` it parses.
run_cmd do
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of scalar rank"
  | .error msg =>
    unless msg == "<input>:14:40: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"

run_cmd defineProgram "programP1" text [p1]

/- The patched operands elaborate. Against the unpatched `NcAdmission.k28Original`, the
memory-order strings change exactly as the patches say: three more `"acquire"` loads and two more
`"release"` stores, all CTA-scoped (five more `"cta"`), and one `"relaxed"` turned `"release"`
(DC:265). -/
def count (p : Program) (s : String) : Nat := ((reprStr p).splitOn s).length - 1
#guard count programP1 "\"acquire\"" == count NcAdmission.k28Original "\"acquire\"" + 3
#guard count programP1 "\"release\"" == count NcAdmission.k28Original "\"release\"" + 3
#guard count programP1 "\"cta\"" == count NcAdmission.k28Original "\"cta\"" + 5
#guard count programP1 "\"relaxed\"" + 1 == count NcAdmission.k28Original "\"relaxed\""
#guard count programP1 "\"sys\"" == count NcAdmission.k28Original "\"sys\""

/- The #2605 `nc=True` loads are not part of this variant: E-TS5 still refuses `DC:312` and
`DC:333` here, as in the unpatched quotation. -/
#guard programP1.noncoherentViolations == NcAdmission.k28Original.noncoherentViolations

end VeriTile.Bench.References.CombinePatched
