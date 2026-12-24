import VeriTile.TileLang
import VeriTile.Meta.StatementAudit

/-! #2587 (Part 3A). Verbatim `tilescale { ... }` reference for Tutorial 05 (K10):
`bench/tilelang/tutorials/T05/k10_ring_reduce.py`, `kernel_ring_reduce.main`.

Project-authored port targeting TileScale `71e71457` (the pinned upstream TileScale tree has no
Tutorial 05 ring-reduce tutorial). Checked by `bench/tilelang/tutorials/T05/check_sources.py`. -/
namespace VeriTile.Bench.TileScaleTutorials.T05.References.K10RingReduce
open Lean VeriTile.TileLang

def program : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
  def kernel_ring_reduce(
    M_PER_RANK,
    N,
    NUM_SPLITS,
    BLOCK_M=16,
    BLOCK_N=64,
    THREADS=128,
    BEGIN_OFFSET=0,
    dtype="bfloat16"
  ): {
    NUM_TILES_M = M_PER_RANK // BLOCK_M;
    NUM_TILES_N = N // BLOCK_N;
    TOTAL_TILES = NUM_TILES_M * NUM_TILES_N;
    TILE_ELEMS = BLOCK_M * BLOCK_N;
    @T.prim_func def main(
      c_buf: T.Tensor((M_PER_RANK * NUM_SPLITS, N), dtype),
      out_buf: T.Tensor((M_PER_RANK, N), dtype)
    ): {
      with T.Kernel(TOTAL_TILES, threads=THREADS) as pid: {
        rank = T.get_rank();
        tx = T.get_thread_binding(0);
        tile_m = pid // NUM_TILES_N;
        tile_n = pid % NUM_TILES_N;
        begin_idx = (rank + BEGIN_OFFSET) % NUM_SPLITS;
        for elem in T.serial(tx, TILE_ELEMS, THREADS): {
          local_m = elem // BLOCK_N;
          local_n = elem % BLOCK_N;
          row = tile_m * BLOCK_M + local_m;
          col = tile_n * BLOCK_N + local_n;
          cur_rank = (begin_idx + 1) % NUM_SPLITS;
          out_buf[row, col] = c_buf[cur_rank * M_PER_RANK + row, col];
          for i in T.serial(1, NUM_SPLITS): {
            cur_rank = (i + begin_idx + 1) % NUM_SPLITS;
            out_buf[row, col] = out_buf[row, col] + c_buf[cur_rank * M_PER_RANK + row, col]
          }
        }
      }
    };
    return main
  }
}

/-- The verbatim K10 TileScale quotation passes full DSL admission (`Program.accepted`). -/
theorem program_accepted : program.accepted = Bool.true := by
  decide +kernel

/-- The verbatim K10 TileScale quotation passes the E-TS5 noncoherent-load check. -/
theorem program_noncoherent_ok :
    program.noncoherentLoadsAccepted = Bool.true ∧
    program.noncoherentViolations = [] ∧
    program.checkNoncoherentLoads = .ok () := by
  decide +kernel

private def collectStmtFuel : Nat → Statement → List (Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke f as => [(f, as)]
    | .branch _ yes no => yes.flatMap (collectStmtFuel fuel) ++ no.flatMap (collectStmtFuel fuel)
    | .loop _ _ _ body => body.flatMap (collectStmtFuel fuel)
    | .kernel _ _ body => body.flatMap (collectStmtFuel fuel)
    | .role _ body => body.flatMap (collectStmtFuel fuel)
    | .whileLoop _ body => body.flatMap (collectStmtFuel fuel)
    | _ => []

private def collectLoopsFuel : Nat → Statement → List (List Name × Name)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .loop bs it _ body => (bs, it) :: body.flatMap (collectLoopsFuel fuel)
    | .branch _ yes no => yes.flatMap (collectLoopsFuel fuel) ++ no.flatMap (collectLoopsFuel fuel)
    | .kernel _ _ body | .role _ body | .whileLoop _ body => body.flatMap (collectLoopsFuel fuel)
    | _ => []

private def programInvokes : Program → List (Name × List Argument)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectStmtFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectStmtFuel 16)

private def programLoops : Program → List (List Name × Name)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectLoopsFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectLoopsFuel 16)

/-- K10 has zero statement-level communication/sync calls and two nested `T.serial` loops
(`elem` over tile elements, `i` over cyclic ring shards). -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst = [] ∧
    programLoops program = [([`elem], `T.serial), ([`i], `T.serial)] := by
  decide +kernel

#axiomsClean program_accepted
#axiomsClean program_noncoherent_ok
#axiomsClean program_calls_shape

end VeriTile.Bench.TileScaleTutorials.T05.References.K10RingReduce
