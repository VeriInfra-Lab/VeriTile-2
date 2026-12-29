-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351
-- Licence: MIT
-- Changes: transcribed to Lean, repaired pull and wait variant, one factory projection without host JIT options, Option (b) host-premise lift of scalar signal_target to factory parameter
import VeriTile.TileLang

/-! #2582 (Owner List 85 Option (b), `DL-176`). Source projection of
`example_allgather_gemm_overlapped_fixed.py`, `allgather_pull_producer_kernel.main`.

Under the declared Option (b) host-premise rewrite (`DL-176`, analogous to `DL-166`), the scalar
`@T.prim_func` parameter `signal_target: T.uint32` is lifted to a factory parameter of
`allgather_pull_producer_kernel(M, K, num_local_rank, threads, signal_target, dtype=T.bfloat16)`,
keeping signed row 85 (`VeriTile.TileLang.Parameter`) unchanged and every device statement
identical to the pinned Python source. Host premise (`DL-176`): the host driver
(`example_allgather_gemm_overlapped_fixed.py:293,305,218`) passes constant `signal_target = 1`.

The `run_cmd` block below preserves the live parser-refusal regression check for the raw
un-lifted scalar `@T.prim_func` parameter `signal_target: T.uint32`.
The AST comparison (for both `program` and `rawProgram`) is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.FixedAGPull
open VeriTile.TileLang

def program : Program := tilescale {
  def allgather_pull_producer_kernel(M, K, num_local_rank, threads, signal_target, dtype=T.bfloat16): {
    M_per_rank = M // num_local_rank;
    @T.prim_func def main(ag_buffer: T.Tensor((M, K), dtype), signal_buffer: T.Tensor(num_local_rank, T.uint32)): {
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
}

-- Regression witness (#2580 / DL-176): a raw scalar prim_func parameter
-- (`signal_target: T.uint32`) remains outside the tensor-only grammar of signed
-- row 85 (`VeriTile.TileLang.Parameter`). Test the actual parser directly.
run_cmd do
  let text := r#"def rawProgram : Program := tilescale {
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
