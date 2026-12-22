-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/dispatch.py:1-911
-- Licence: MIT
-- Changes: transcribed to Lean, one factory without host JIT options or outer annotations
import VeriTile.TileLang

/-! #2582. Source projection of `dispatch.py`, `cached_notify_dispatch_kernel.cached_notify_dispatch_main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.CachedNotifyDispatch
open VeriTile.TileLang

def program : Program := tilescale {
  def cached_notify_dispatch_kernel(num_ranks, num_channels): {
    @T.prim_func def cached_notify_dispatch_main(barrier_signal: T.Tensor((num_ranks,), "int32"), channel_start_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_end_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32")): {
      with T.Kernel(1, threads=128) as unused_pid: {
        T.sync_blocks(barrier_signal);
        T.clear(channel_start_offset);
        T.clear(channel_end_offset);
        T.clear(channel_head_idx);
        T.clear(channel_tail_idx);
        T.barrier_blocks(barrier_signal)
      }
    };
    return cached_notify_dispatch_main
  }
}

end VeriTile.Bench.References.CachedNotifyDispatch
