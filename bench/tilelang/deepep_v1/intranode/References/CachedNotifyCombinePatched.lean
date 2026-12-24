-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/combine.py:1-415
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations; patched by notify-combine-barrier-acquire.patch (system-scope acquire after the T.barrier_blocks exit at DC:39)
import bench.tilelang.deepep_v1.intranode.NcAdmission
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombine

/-! # #2804 F13 (K27): quoted patched reference of `cached_notify_combine_main`

The quotation is `cached_notify_combine_kernel.cached_notify_combine_main` of the pinned
`combine.py` after `notify-combine-barrier-acquire.patch`, the K27 repaired variant of the #2597
K27 plan. It is the unpatched `CachedNotifyCombine` quotation plus the exit-acquire block after
`DC:39` (patched lines 40–43). The patch inserts lines, so later line ids move by four.
`scripts/check_frontend_references.py` applies the patch to the pinned source, checks the patched
SHA-256 (the value `deepep_v1_combine/check_sources.py` records), compares the Python ASTs and
checks every pair of `patchedLines` against the patched source. The unpatched
`CachedNotifyCombine` quotation is unchanged.

K27 has no scalar `rank` parameter, so the exact text elaborates with no rewrite.

This is a front-end admission and quotation step only. It makes no execution, simulation or
hardware claim and changes no ledger row. -/
namespace VeriTile.Bench.References.CachedNotifyCombinePatched
open VeriTile.TileLang VeriTile.Bench.References.NcAdmission

/-- The quotation text. -/
def text : String := r#"def program : Program := tilescale {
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
          T.barrier_blocks(barrier_signal);
          barrier_acq = T.alloc_var("int32");
          if tx < num_ranks: {
            T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")
          };
          T.sync_threads()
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
}"#

/-- Line ids in the patched `combine.py` and the source statement on each line. -/
def patchedLines : List (Nat × String) :=
  [(39, "T.barrier_blocks(barrier_signal)"),
   (40, "barrier_acq = T.alloc_var(\"int32\")"),
   (41, "if tx < num_ranks:"),
   (42, "T.ld(barrier_signal[tx], barrier_acq, sem=\"acquire\", scope=\"sys\")"),
   (43, "T.sync_threads()"),
   (60, "T.ld(send_head[token_idx, rank_id], current_head, nc=True)")]

/- Every quoted patched line occurs once in the quotation. -/
#guard patchedLines.all fun (_, code) => (text.splitOn code).length == 2

run_cmd defineProgram "program" text []

/- The patched operands elaborate. Against the unpatched `CachedNotifyCombine.program`, the
memory-order strings change exactly as the patch says: one more `"acquire"` load, at system
scope (one more `"sys"`), and nothing else. -/
def count (p : Program) (s : String) : Nat := ((reprStr p).splitOn s).length - 1
#guard count program "\"acquire\"" == count CachedNotifyCombine.program "\"acquire\"" + 1
#guard count program "\"sys\"" == count CachedNotifyCombine.program "\"sys\"" + 1
#guard count program "\"release\"" == count CachedNotifyCombine.program "\"release\""
#guard count program "\"relaxed\"" == count CachedNotifyCombine.program "\"relaxed\""

/- E-TS5 gives the same verdict as on the unpatched quotation: the inserted load is coherent, and
the `DC:56` (patched line 60) `nc=True` read of `send_head` is unchanged. -/
#guard program.noncoherentViolations == CachedNotifyCombine.program.noncoherentViolations

end VeriTile.Bench.References.CachedNotifyCombinePatched
