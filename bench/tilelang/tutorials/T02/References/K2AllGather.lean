import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit

/-! #2587 (Part 1). Verbatim `tilescale { ... }` reference for Tutorial 02 (K2):
`bench/tilelang/tutorials/T02/intra_node_allgather.py`, `all_gather_2d_put_block_kernel.main`.

Source reference, admission (`Program.accepted`, E-TS5 `checkNoncoherentLoads`), and AST-level
§5.5 lowering checks only. Proofs wait for #2655 (step 2.5, TileScale per-agent front end);
no hand-written S4 launch is added here. Checked by `bench/tilelang/tutorials/T02/check_sources.py`. -/
namespace VeriTile.Bench.TileScaleTutorials.T02.References.K2AllGather
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

def program : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
  def all_gather_2d_put_block_kernel(
    WORLD_SIZE,
    M_PER_RANK,
    N,
    DISPATCH_BLOCK_NUM,
    SIGNAL_TARGET=1,
    THREADS=128,
    dtype="float16"
  ): {
    @T.prim_func def main(
      ag_buffer: T.Tensor((WORLD_SIZE * M_PER_RANK, N), dtype),
      signal_buffer: T.Tensor((WORLD_SIZE,), "int32")
    ): {
      with T.Kernel(WORLD_SIZE, threads=THREADS) as pid: {
        rank = T.get_rank();
        world_size = T.get_num_ranks();
        tx = T.get_thread_binding(0);
        if pid < DISPATCH_BLOCK_NUM: {
          peer = (rank + pid + 1) % world_size;
          T.put_block(
            T.address_of(ag_buffer[rank * M_PER_RANK, 0]),
            T.address_of(ag_buffer[rank * M_PER_RANK, 0]),
            M_PER_RANK * N,
            dst_pe=peer
          );
          T.sync_threads();
          if tx == 0: {
            T.st(
              signal_buffer[rank],
              SIGNAL_TARGET,
              scope="sys",
              sem="release",
              dst_pe=peer
            )
          }
        }
      }
    };
    return main
  }
}

/-- The verbatim K2 TileScale quotation passes full DSL admission (`Program.accepted`). -/
theorem program_accepted : program.accepted = Bool.true := by
  decide +kernel

/-- The verbatim K2 TileScale quotation passes the E-TS5 noncoherent-load check. -/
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

private def programInvokes : Program → List (Name × List Argument)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectStmtFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectStmtFuel 16)

private def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

private def lowerParsedSt (args : List Argument) (a : Args) : Option Instance := do
  let sc ← kwString? `scope args
  let sm ← kwString? `sem args
  Mem.lower .tileScale71e7145 .st sc sm a

/-- Exact statement-level TileScale call sequence of K2. -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst =
      [`T.put_block, `T.sync_threads, `T.st] := by
  decide +kernel

/-- The `T.st` publication lowers to a system-scope release store under the `71e71457` §5.5 row. -/
theorem parsed_sync_calls_lower (flag : Addr) (issuer : Agent) (v : Nat) :
    let stArgs : Args := { issuer, cells := [flag], src := [], dst := [], word := flag, value := v }
    ((programInvokes program).filter (·.1 == `T.st)).map (fun p => lowerParsedSt p.2 stArgs) =
      [some (.lanes [[.access .store flag (.atomic .sys .release)]])] := by
  rfl

#axiomsClean program_accepted
#axiomsClean program_noncoherent_ok
#axiomsClean program_calls_shape
#axiomsClean parsed_sync_calls_lower

end VeriTile.Bench.TileScaleTutorials.T02.References.K2AllGather
