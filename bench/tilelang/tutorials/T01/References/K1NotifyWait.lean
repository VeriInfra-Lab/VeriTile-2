import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit

/-! #2587 (Part 1). Verbatim `tilescale { ... }` reference for Tutorial 01 (K1):
`bench/tilelang/tutorials/T01/notify_wait.py`, `producer_consumer_kernel.main`.

Source reference, admission (`Program.accepted`, E-TS5 `checkNoncoherentLoads`), and AST-level
§5.5 lowering checks only. Proofs wait for #2655 (step 2.5, TileScale per-agent front end);
no hand-written S4 launch is added here. Checked by `bench/tilelang/tutorials/T01/check_sources.py`. -/
namespace VeriTile.Bench.TileScaleTutorials.T01.References.K1NotifyWait
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

def program : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
  def producer_consumer_kernel(
    NUM_INPUTS,
    QUEUE_SIZE=32,
    BLOCK_SIZE=128,
    NUM_PRODUCER_SMS=16,
    NUM_CONSUMER_SMS=4,
    THREADS=128,
    dtype="float32"
  ): {
    NUM_SMS = NUM_PRODUCER_SMS + NUM_CONSUMER_SMS;
    @T.prim_func def main(
      input_buf: T.Tensor((NUM_INPUTS, BLOCK_SIZE), dtype),
      output_buf: T.Tensor((NUM_INPUTS, BLOCK_SIZE), dtype),
      queue_buf: T.Tensor((QUEUE_SIZE, BLOCK_SIZE), dtype),
      signal_buf: T.Tensor((QUEUE_SIZE,), "int32")
    ): {
      with T.Kernel(NUM_SMS, threads=THREADS) as pid: {
        rank = T.get_rank();
        num_ranks = T.get_num_ranks();
        tx = T.get_thread_binding(0);
        if pid < NUM_PRODUCER_SMS: {
          peer_rank = (rank + 1) % num_ranks;
          for i in T.serial(pid, NUM_INPUTS, NUM_PRODUCER_SMS): {
            queue_offset = i % QUEUE_SIZE;
            queue_repeat = i // QUEUE_SIZE;
            if tx == 0: {
              T.wait_eq(
                signal_buf[queue_offset],
                queue_repeat * 2,
                peer=peer_rank,
                scope="sys",
                semantics="acquire"
              )
            };
            T.sync_threads();
            T.put_block(
              T.address_of(input_buf[i, 0]),
              T.address_of(queue_buf[queue_offset, 0]),
              BLOCK_SIZE,
              dst_pe=peer_rank
            );
            T.sync_threads();
            if tx == 0: {
              T.st(
                signal_buf[queue_offset],
                queue_repeat * 2 + 1,
                scope="sys",
                sem="release",
                dst_pe=peer_rank
              )
            }
          }
        } else: {
          cid = pid - NUM_PRODUCER_SMS;
          for i in T.serial(cid, NUM_INPUTS, NUM_CONSUMER_SMS): {
            queue_offset = i % QUEUE_SIZE;
            queue_repeat = i // QUEUE_SIZE;
            if tx == 0: {
              T.wait_eq(
                signal_buf[queue_offset],
                queue_repeat * 2 + 1,
                scope="sys",
                semantics="acquire"
              )
            };
            T.sync_threads();
            T.put_block(
              T.address_of(queue_buf[queue_offset, 0]),
              T.address_of(output_buf[i, 0]),
              BLOCK_SIZE,
              dst_pe=-1
            );
            T.sync_threads();
            if tx == 0: {
              T.st(
                signal_buf[queue_offset],
                queue_repeat * 2 + 2,
                scope="sys",
                sem="release",
                dst_pe=-1
              )
            }
          }
        }
      }
    };
    return main
  }
}

/-- The verbatim K1 TileScale quotation passes full DSL admission (`Program.accepted`). -/
theorem program_accepted : program.accepted = Bool.true := by
  decide +kernel

/-- The verbatim K1 TileScale quotation passes the E-TS5 noncoherent-load check. -/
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

/-- Exact statement-level TileScale call sequence of K1 (producer branch then consumer branch). -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst =
      [`T.wait_eq, `T.sync_threads, `T.put_block, `T.sync_threads, `T.st,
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

end VeriTile.Bench.TileScaleTutorials.T01.References.K1NotifyWait
