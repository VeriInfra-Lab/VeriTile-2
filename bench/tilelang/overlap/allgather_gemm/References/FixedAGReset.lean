-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351
-- Licence: MIT
-- Changes: transcribed to Lean, repaired pull and wait variant, one factory projection without host JIT options
import VeriTile.TileLang

/-! #2582. Source projection of `example_allgather_gemm_overlapped_fixed.py`, `reset_signal_kernel._reset_signal_kernel`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.FixedAGReset
open VeriTile.TileLang

def program : Program := tilescale {
  def reset_signal_kernel(num_local_ranks, threads): {
    @T.prim_func def _reset_signal_kernel(signal_buffer: T.Tensor(num_local_ranks, T.uint32)): {
      with T.Kernel(1, threads=threads) as unused_pid: {
        tx = T.get_thread_binding(0);
        if tx < num_local_ranks: {
          signal_buffer[tx] = 0
        }
      }
    };
    return _reset_signal_kernel
  }
}

end VeriTile.Bench.References.FixedAGReset
