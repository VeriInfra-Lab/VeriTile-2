import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit

/-! #2587 (Part 1). Verbatim `tilescale { ... }` reference for Tutorial 03 (K4):
`bench/tilelang/tutorials/T03/all_gather_push_2d.py`, `all_gather_push_2d_kernel.main`.

Intra-node / logical-node 2D TileScale port (E-TS1: single-node multi-GPU IPC/VMM; physical
multi-node RDMA/NVSHMEM is outside TileScale scope). Source reference, admission
(`Program.accepted`, E-TS5 `checkNoncoherentLoads`), and AST-level §5.5 lowering checks only.
Proofs wait for #2655 (step 2.5, TileScale per-agent front end); no hand-written S4 launch is
added here. Checked by `bench/tilelang/tutorials/T03/check_sources.py`. -/
namespace VeriTile.Bench.TileScaleTutorials.T03.References.K4AllGatherPush2D
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

def program : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
  def all_gather_push_2d_kernel(
    NNODES,
    WORLD_SIZE,
    ELEMS_PER_RANK,
    SIGNAL_VALUE=11,
    THREADS=128,
    dtype="int8"
  ): {
    LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES;
    @T.prim_func def main(
      symm_buf: T.Tensor((WORLD_SIZE, ELEMS_PER_RANK), dtype),
      symm_flag: T.Tensor((WORLD_SIZE,), "int32")
    ): {
      with T.Kernel(WORLD_SIZE, threads=THREADS) as pid: {
        rank = T.get_rank();
        tx = T.get_thread_binding(0);
        node_id = rank // LOCAL_WORLD_SIZE;
        local_rank = rank % LOCAL_WORLD_SIZE;
        peer_node_id = pid // LOCAL_WORLD_SIZE;
        peer_local_rank = pid % LOCAL_WORLD_SIZE;
        if peer_local_rank == local_rank: {
          if pid != rank: {
            peer = peer_node_id * LOCAL_WORLD_SIZE + local_rank;
            T.put_block(
              T.address_of(symm_buf[rank, 0]),
              T.address_of(symm_buf[rank, 0]),
              ELEMS_PER_RANK,
              dst_pe=peer
            );
            T.sync_threads();
            if tx == 0: {
              T.st(
                symm_flag[rank],
                SIGNAL_VALUE,
                scope="sys",
                sem="release",
                dst_pe=peer
              )
            }
          } else: {
            if tx < WORLD_SIZE and tx != rank: {
              T.wait_eq(
                symm_flag[tx],
                SIGNAL_VALUE,
                scope="sys",
                semantics="acquire"
              )
            };
            T.sync_threads()
          }
        } else: {
          peer = node_id * LOCAL_WORLD_SIZE + peer_local_rank;
          segment = peer_node_id * LOCAL_WORLD_SIZE + local_rank;
          if peer_node_id != node_id: {
            if tx == 0: {
              T.wait_eq(
                symm_flag[segment],
                SIGNAL_VALUE,
                scope="sys",
                semantics="acquire"
              )
            };
            T.sync_threads()
          };
          T.put_block(
            T.address_of(symm_buf[segment, 0]),
            T.address_of(symm_buf[segment, 0]),
            ELEMS_PER_RANK,
            dst_pe=peer
          );
          T.sync_threads();
          if tx == 0: {
            T.st(
              symm_flag[segment],
              SIGNAL_VALUE,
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

/-- The verbatim K4 TileScale quotation passes full DSL admission (`Program.accepted`). -/
theorem program_accepted : program.accepted = Bool.true := by
  decide +kernel

/-- The verbatim K4 TileScale quotation passes the E-TS5 noncoherent-load check. -/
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

/-- Exact statement-level TileScale call sequence of K4 (hop-1, wait CTA, hop-2 relay). -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst =
      [`T.put_block, `T.sync_threads, `T.st,
       `T.wait_eq, `T.sync_threads,
       `T.wait_eq, `T.sync_threads, `T.put_block, `T.sync_threads, `T.st] := by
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

end VeriTile.Bench.TileScaleTutorials.T03.References.K4AllGatherPush2D
