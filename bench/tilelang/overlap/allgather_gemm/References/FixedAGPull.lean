-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351
-- Licence: MIT
-- Changes: transcribed to Lean, repaired pull and wait variant, one factory projection without host JIT options
import VeriTile.TileLang

/-! #2582. Source projection of `example_allgather_gemm_overlapped_fixed.py`, `allgather_pull_producer_kernel.main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.FixedAGPull
open VeriTile.TileLang

-- A scalar prim_func parameter is outside the tensor-only grammar. Test the
-- actual parser since a syntax error occurs before elaboration can guard it.
run_cmd do
  let text := r#"def program : Program := tilescale {
  def allgather_pull_producer_kernel(M, K, num_local_rank, threads, dtype=T.bfloat16): {
    M_per_rank = M // num_local_rank;
    @T.prim_func def main(ag_buffer: T.Tensor((M, K), dtype), signal_buffer: T.Tensor(num_local_rank, T.uint32), signal_target: T.uint32): {
      with T.Kernel(1, threads=threads) as unused_pid: {
        local_rank = T.get_rank();
        tx = T.get_thread_binding(0);
        for step in T.serial(num_local_rank): {
          src_rank = (local_rank + step) % num_local_rank;
          if src_rank != local_rank: {
            T.get_block(src=T.address_of(ag_buffer[src_rank * M_per_rank, 0]), dst=T.address_of(ag_buffer[src_rank * M_per_rank, 0]), size=M_per_rank * K, src_pe=src_rank);
            T.sync_threads();
            if tx == 0: {
              T.st(signal_buffer[src_rank], signal_target, scope="sys", sem="release")
            };
            T.sync_threads()
          }
        }
      }
    };
    return main
  }
}"#
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of a scalar parameter"
  | .error msg =>
    unless msg == "<input>:4:128: expected 'T.Tensor'" do
      throwError "unexpected diagnostic: {msg}"
  -- Syntax control only. This does not replace the scalar in the reference.
  let control := text.replace "signal_target: T.uint32" "signal_target: T.Tensor((1,), T.uint32)"
  if let .error msg := Lean.Parser.runParserCategory env `command control then
    throwError "tensor parameter control: {msg}"

end VeriTile.Bench.References.FixedAGPull
