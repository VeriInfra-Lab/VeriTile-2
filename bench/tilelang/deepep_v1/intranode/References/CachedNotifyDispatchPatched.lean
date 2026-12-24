-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations; patched by notify-barrier-acquire.patch (thread binding and system-scope acquire after the T.barrier_blocks exit at DD:208)
import bench.tilelang.deepep_v1.intranode.NcAdmission
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatch

/-! # #2804 F13 (K24): quoted patched reference of `cached_notify_dispatch_main`

The quotation is `cached_notify_dispatch_kernel.cached_notify_dispatch_main` of the pinned
`dispatch.py` after `notify-barrier-acquire.patch`, the K24 repaired variant of the #2597 K24 plan.
It is the unpatched `CachedNotifyDispatch` quotation plus the third and fourth hunks of that
patch: the thread binding `tx` (patched line 209) and the exit-acquire block after `DD:208`
(patched lines 217–221).
The first two hunks of the patch are K23's (`NotifyDispatchPatched`).
`scripts/check_frontend_references.py` applies the patch to the pinned source, checks the patched
SHA-256 (the value `check_sources.py` records), compares the Python ASTs and checks every pair of
`patchedLines` against the patched source. The unpatched `CachedNotifyDispatch` quotation is
unchanged.

K24 has no scalar `rank` parameter, so the exact text elaborates with no rewrite.

This is a front-end admission and quotation step only. It makes no execution, simulation or
hardware claim and changes no ledger row. -/
namespace VeriTile.Bench.References.CachedNotifyDispatchPatched
open VeriTile.TileLang VeriTile.Bench.References.NcAdmission

/-- The quotation text. -/
def text : String := r#"def program : Program := tilescale {
  def cached_notify_dispatch_kernel(num_ranks, num_channels): {
    @T.prim_func def cached_notify_dispatch_main(barrier_signal: T.Tensor((num_ranks,), "int32"), channel_start_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_end_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32")): {
      with T.Kernel(1, threads=128) as unused_pid: {
        tx = T.get_thread_binding();
        T.sync_blocks(barrier_signal);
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
      }
    };
    return cached_notify_dispatch_main
  }
}"#

/-- Line ids in the patched `dispatch.py` and the source statement on each line. -/
def patchedLines : List (Nat × String) :=
  [(209, "tx = T.get_thread_binding()"),
   (217, "T.barrier_blocks(barrier_signal)"),
   (218, "barrier_acq = T.alloc_var(\"int32\")"),
   (219, "if tx < num_ranks:"),
   (220, "T.ld(barrier_signal[tx], barrier_acq, sem=\"acquire\", scope=\"sys\")"),
   (221, "T.sync_threads()")]

/- Every quoted patched line occurs once in the quotation. -/
#guard patchedLines.all fun (_, code) => (text.splitOn code).length == 2

run_cmd defineProgram "program" text []

/- The patched operands elaborate. Against the unpatched `CachedNotifyDispatch.program`, the
memory-order strings change exactly as the patch says: one more `"acquire"` load, at system
scope (one more `"sys"`), and nothing else. -/
def count (p : Program) (s : String) : Nat := ((reprStr p).splitOn s).length - 1
#guard count program "\"acquire\"" == count CachedNotifyDispatch.program "\"acquire\"" + 1
#guard count program "\"sys\"" == count CachedNotifyDispatch.program "\"sys\"" + 1
#guard count program "\"release\"" == count CachedNotifyDispatch.program "\"release\""
#guard count program "\"relaxed\"" == count CachedNotifyDispatch.program "\"relaxed\""

end VeriTile.Bench.References.CachedNotifyDispatchPatched
