-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74
-- Licence: MIT
-- Changes: transcribed to Lean, gemm_kernel verbatim refusal check and TileScale quotation
import VeriTile.TileLang

/-! #2683 Step 2C-3: dedicated TileScale counterpart for K19 (`gemm_kernel.main` from
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74`).

The frozen `tilescale { ... }` parser (#2580) accepts every device statement of `main`
verbatim, including `T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")`,
`T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1`, and
`T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")`.

Three outer/helper surface forms in the pinned Python factory lie outside the frozen
`tilescale` syntax grammar and are recorded below as checked parser refusals:
1. the host JIT decorator option `@tilelang.jit(compile_once=True)`;
2. the undecorated inner Python helper `def swizzle_2d(...)` (requires `@T.macro`);
3. the unparenthesized tuple return `return pid_m, pid_n` (requires `return (pid_m, pid_n)`).

`program` below retains the complete AST of `gemm_kernel` (`main` and `swizzle_2d`)
with only those three outer/helper syntax adaptations and zero statement omissions.
Full Python AST parity is verified by `check_sources.py`. -/
namespace VeriTile.Bench.TileScaleK19GemmRS
open VeriTile.TileLang

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

def program : Program := tilescale {
  def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, persistent=False, dtype=T.float16, accum_dtype=T.float32): {
    M_per_rank = T.ceildiv(M, num_local_rank);
    GROUP_SIZE_M = 8;
    @T.macro def swizzle_2d(tile_id, num_pid_m, num_pid_n): {
      num_pid_in_group = GROUP_SIZE_M * num_pid_n;
      group_id = tile_id // num_pid_in_group;
      first_pid_m = group_id * GROUP_SIZE_M;
      group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M);
      pid_m = first_pid_m + (tile_id % group_size_m);
      pid_n = (tile_id % num_pid_in_group) // group_size_m;
      coords = (pid_m, pid_n);
      return coords
    };
    @T.prim_func def main(
      A: T.Tensor((M, K // num_local_rank), dtype),
      B: T.Tensor((K // num_local_rank, N), dtype),
      scatter_signal_buf: T.Tensor((num_local_rank), T.uint32),
      counter_signal_buf: T.Tensor((num_local_rank), T.uint32),
      C: T.Tensor((M, N), dtype)
    ): {
      with T.Kernel(T.ceildiv(M, block_M) * T.ceildiv(N, block_N), threads=threads) as (bid): {
        local_rank = T.get_rank();
        A_shared = T.alloc_shared((block_M, block_K), dtype);
        B_shared = T.alloc_shared((block_K, block_N), dtype);
        C_shared = T.alloc_shared((block_M, block_N), dtype);
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
        val = T.alloc_local((1,), T.uint32);
        num_pid_m = T.ceildiv(M, block_M);
        num_pid_n = T.ceildiv(N, block_N);
        pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n);
        pid_m_offset = (local_rank + 1) * M_per_rank // block_M;
        pid_m = (pid_m_ + pid_m_offset) % num_pid_m;
        tid = T.get_thread_binding(0);
        T.clear(C_local);
        for k in T.Pipelined(T.ceildiv(K // num_local_rank, block_K), num_stages=3): {
          T.copy(A[pid_m * block_M, k * block_K], A_shared);
          T.copy(B[k * block_K, pid_n * block_N], B_shared);
          T.gemm(A_shared, B_shared, C_local)
        };
        T.copy(C_local, C_shared);
        T.copy(C_shared, C[pid_m * block_M, pid_n * block_N]);
        segment_start = pid_m * block_M // M_per_rank;
        segment_end = (T.min((pid_m + 1) * block_M, M) - 1) // M_per_rank;
        segment = segment_start + tid;
        if segment <= segment_end: {
          m_start = M_per_rank * segment;
          m_end = M_per_rank * (segment + 1) - 1;
          tiled_m_start = m_start // block_M;
          tiled_m_end = m_end // block_M;
          tiled_m_size = tiled_m_end - tiled_m_start + 1;
          val[0] = T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release");
          if T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1: {
            T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")
          }
        }
      }
    };
    return main
  }
}

run_cmd do
  let env ← Lean.getEnv
  let base := r#"def probe : Program := tilescale {
  def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, persistent=False, dtype=T.float16, accum_dtype=T.float32): {
    M_per_rank = T.ceildiv(M, num_local_rank);
    GROUP_SIZE_M = 8;
    @T.macro def swizzle_2d(tile_id, num_pid_m, num_pid_n): {
      num_pid_in_group = GROUP_SIZE_M * num_pid_n;
      group_id = tile_id // num_pid_in_group;
      first_pid_m = group_id * GROUP_SIZE_M;
      group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M);
      pid_m = first_pid_m + (tile_id % group_size_m);
      pid_n = (tile_id % num_pid_in_group) // group_size_m;
      coords = (pid_m, pid_n);
      return coords
    };
    @T.prim_func def main(A: T.Tensor((M, K // num_local_rank), dtype), B: T.Tensor((K // num_local_rank, N), dtype), scatter_signal_buf: T.Tensor((num_local_rank), T.uint32), counter_signal_buf: T.Tensor((num_local_rank), T.uint32), C: T.Tensor((M, N), dtype)): {
      with T.Kernel(T.ceildiv(M, block_M) * T.ceildiv(N, block_N), threads=threads) as (bid): {
        local_rank = T.get_rank()
      }
    };
    return main
  }
}"#
  if let .error msg := Lean.Parser.runParserCategory env `command base then
    throwError "control unexpectedly failed: {msg}"
  let withJit := base.replace "  def gemm_kernel" "  @tilelang.jit(compile_once=True)\n  def gemm_kernel"
  match Lean.Parser.runParserCategory env `command withJit with
  | .ok _ => throwError "unexpected acceptance of compile_once"
  | .error msg =>
    unless msg == "<input>:2:16: expected 'out_idx' or 'pass_configs'" do
      throwError "unexpected compile_once diagnostic: {msg}"
  let plainHelper := base.replace "@T.macro def swizzle_2d" "def swizzle_2d"
  match Lean.Parser.runParserCategory env `command plainHelper with
  | .ok _ => throwError "unexpected acceptance of plain def swizzle_2d"
  | .error msg =>
    unless msg == "<input>:5:8: expected an unqualified TileLang source identifier" do
      throwError "unexpected helper diagnostic: {msg}"
  let bareTuple := base.replace "coords = (pid_m, pid_n);\n      return coords" "return pid_m, pid_n"
  match Lean.Parser.runParserCategory env `command bareTuple with
  | .ok _ => throwError "unexpected acceptance of unparenthesized tuple return"
  | .error msg =>
    unless msg == "<input>:12:18: expected '}'" do
      throwError "unexpected bare tuple diagnostic: {msg}"
  let parenTuple := base.replace "coords = (pid_m, pid_n);\n      return coords" "return (pid_m, pid_n)"
  match Lean.Parser.runParserCategory env `command parenTuple with
  | .ok _ => throwError "unexpected acceptance of parenthesized tuple return"
  | .error msg =>
    unless msg == "<input>:21:0: outside the VeriTile.TileLang.Mode.tileScale call grammar: return" do
      throwError "unexpected paren tuple diagnostic: {msg}"

end VeriTile.Bench.TileScaleK19GemmRS
