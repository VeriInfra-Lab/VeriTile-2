import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit

/-! #2587 (Part 3A). Verbatim `tilescale { ... }` reference for Tutorial 05 (K11):
`bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py`, `barrier_all_intra_node_kernel.main`.

Project-authored port targeting TileScale `71e71457` (the pinned upstream TileScale tree has no
Tutorial 05 K11 barrier tutorial and lacks device-side `atomic_cas`, so this port uses admitted
`T.wait_eq` + `T.st` system-scope release/acquire + `T.sync_threads()`). Checked by
`bench/tilelang/tutorials/T05/check_sources.py`. -/
namespace VeriTile.Bench.TileScaleTutorials.T05.References.K11AtomicCasBarrier
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

def program : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
  def barrier_all_intra_node_kernel(
    LOCAL_WORLD_SIZE,
    SIGNAL_VALUE=1,
    RESET_VALUE=0,
    THREADS=128
  ): {
    @T.prim_func def main(
      symm_flag: T.Tensor((LOCAL_WORLD_SIZE,), "int32")
    ): {
      with T.Kernel(1, threads=THREADS) as pid: {
        rank = T.get_rank();
        tx = T.get_thread_binding(0);
        if tx < LOCAL_WORLD_SIZE: {
          T.wait_eq(
            symm_flag[rank],
            0,
            peer=tx,
            scope="sys",
            semantics="acquire"
          );
          T.st(
            symm_flag[rank],
            SIGNAL_VALUE,
            scope="sys",
            sem="release",
            dst_pe=tx
          )
        };
        if tx < LOCAL_WORLD_SIZE: {
          T.wait_eq(
            symm_flag[tx],
            SIGNAL_VALUE,
            scope="sys",
            semantics="acquire"
          );
          T.st(
            symm_flag[tx],
            RESET_VALUE,
            scope="sys",
            sem="release",
            dst_pe=-1
          )
        };
        T.sync_threads()
      }
    };
    return main
  }
}

/-- The verbatim K11 TileScale quotation passes full DSL admission (`Program.accepted`). -/
theorem program_accepted : program.accepted = Bool.true := by
  decide +kernel

/-- The verbatim K11 TileScale quotation passes the E-TS5 noncoherent-load check. -/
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

private def lowerParsedWaitEq (args : List Argument) (a : Args) : Option Instance := do
  let sc ← kwString? `scope args
  let sm ← kwString? `semantics args
  Comm.lowerWait .eq sc sm a

/-- Exact statement-level TileScale call sequence of K11 (Phase 1 arrival wait+release,
Phase 2 local acquire+reset, trailing CTA barrier). -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst =
      [`T.wait_eq, `T.st, `T.wait_eq, `T.st, `T.sync_threads] := by
  decide +kernel

/-- Both `T.st` sites lower to system-scope release stores and both `T.wait_eq` sites lower
to system-scope acquire waits under the TileScale `71e71457` §5.5 rows. -/
theorem parsed_sync_calls_lower (flag : Addr) (issuer : Agent) (v : Nat) :
    let stArgs : Args := { issuer, cells := [flag], src := [], dst := [], word := flag, value := v }
    let waitArgs : Args := { issuer, cells := [], src := [], dst := [], word := flag, value := v }
    ((programInvokes program).filter (·.1 == `T.st)).map (fun p => lowerParsedSt p.2 stArgs) =
      [some (.lanes [[.access .store flag (.atomic .sys .release)]]),
       some (.lanes [[.access .store flag (.atomic .sys .release)]])] ∧
    ((programInvokes program).filter (·.1 == `T.wait_eq)).map
        (fun p => lowerParsedWaitEq p.2 waitArgs) =
      [some (.events [.wait (.word flag) .eq v (.atomic .sys .acquire)]),
       some (.events [.wait (.word flag) .eq v (.atomic .sys .acquire)])] := by
  refine ⟨?_, ?_⟩ <;> rfl

#axiomsClean program_accepted
#axiomsClean program_noncoherent_ok
#axiomsClean program_calls_shape
#axiomsClean parsed_sync_calls_lower

end VeriTile.Bench.TileScaleTutorials.T05.References.K11AtomicCasBarrier
