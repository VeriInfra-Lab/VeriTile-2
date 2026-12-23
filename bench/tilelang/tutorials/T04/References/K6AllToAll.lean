import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit

/-! #2587 (Part 1). Verbatim `tilescale { ... }` reference for Tutorial 04 (K6):
`bench/tilelang/tutorials/T04/deepseek_infer_all2all.py`, `all_to_all_kernel.main`.

Covers the repaired BF16 Dispatch (`MODE=0`) and Combine (`MODE=1`) protocol; the optional
inline `--online_quant_fp8` pointer-reinterpretation branch (`04-deepseek-infer-all2all-fixed.py`
lines 186-216, 250-259) is outside TileScale `71e71457` `T.Tensor` typing (as in T04's verified
Triton-distributed K6 launches). Source reference, admission (`Program.accepted`, E-TS5
`checkNoncoherentLoads`), and AST-level §5.5 lowering checks only. Proofs wait for #2655
(step 2.5, TileScale per-agent front end); no hand-written S4 launch is added here. Checked by
`bench/tilelang/tutorials/T04/check_sources.py`. -/
namespace VeriTile.Bench.TileScaleTutorials.T04.References.K6AllToAll
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

def program : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
  def all_to_all_kernel(
    WORLD_SIZE,
    HIDDEN,
    MAX_M,
    NUM_TOT_EXPERTS,
    MODE=0,
    CALL_COUNT=2,
    ACT_POS=0,
    THREADS=128,
    dtype="bfloat16"
  ): {
    EXPERTS_PER_RANK = NUM_TOT_EXPERTS // WORLD_SIZE;
    SPLITS_STRIDE = NUM_TOT_EXPERTS + WORLD_SIZE;
    DATA_BANK_ROWS = WORLD_SIZE * MAX_M;
    SEND_ROWS = MAX_M if MODE == 0 else DATA_BANK_ROWS;
    DATA_SRC_ROWS = MAX_M if MODE == 0 else 2 * DATA_BANK_ROWS;
    DATA_DST_ROWS = 2 * DATA_BANK_ROWS if MODE == 0 else MAX_M;
    SPLITS_SRC_LEN = SPLITS_STRIDE if MODE == 0 else 2 * SPLITS_STRIDE;
    SPLITS_DST_LEN = 2 * SPLITS_STRIDE if MODE == 0 else SPLITS_STRIDE;
    @T.prim_func def main(
      send_tensor: T.Tensor((SEND_ROWS, HIDDEN), dtype),
      data_src: T.Tensor((DATA_SRC_ROWS, HIDDEN), dtype),
      data_dst: T.Tensor((DATA_DST_ROWS, HIDDEN), dtype),
      splits_src: T.Tensor((SPLITS_SRC_LEN,), "int32"),
      splits_dst: T.Tensor((SPLITS_DST_LEN,), "int32"),
      signal: T.Tensor((2 * WORLD_SIZE,), "int32"),
      send_splits_cumsum: T.Tensor((NUM_TOT_EXPERTS + 1,), "int32"),
      recv_offset: T.Tensor((WORLD_SIZE,), "int32")
    ): {
      with T.Kernel(WORLD_SIZE, threads=THREADS) as pid: {
        rank = T.get_rank();
        tx = T.get_thread_binding(0);
        exp_st = pid * EXPERTS_PER_RANK;
        exp_ed = exp_st + EXPERTS_PER_RANK;
        m_st = send_splits_cumsum[exp_st];
        m_ed = send_splits_cumsum[exp_ed];
        num_rows_cur_block = m_ed - m_st;
        if MODE == 0: {
          split_src_base = exp_st + pid;
          split_dst_base = ACT_POS * SPLITS_STRIDE + rank * (EXPERTS_PER_RANK + 1);
          for e in T.serial(tx, EXPERTS_PER_RANK, THREADS): {
            splits_src[split_src_base + e] = send_splits_cumsum[exp_st + e + 1] - send_splits_cumsum[exp_st + e]
          };
          if tx == 0: {
            splits_src[split_src_base + EXPERTS_PER_RANK] = m_st
          };
          for row in T.serial(num_rows_cur_block): {
            T.put_block(
              T.address_of(send_tensor[m_st + row, 0]),
              T.address_of(data_src[m_st + row, 0]),
              HIDDEN,
              dst_pe=-1
            )
          };
          T.sync_threads();
          dst_row_base = ACT_POS * DATA_BANK_ROWS + rank * MAX_M;
          for row in T.serial(num_rows_cur_block): {
            T.put_block(
              T.address_of(data_src[m_st + row, 0]),
              T.address_of(data_dst[dst_row_base + row, 0]),
              HIDDEN,
              dst_pe=pid
            )
          };
          T.put_block(
            T.address_of(splits_src[split_src_base]),
            T.address_of(splits_dst[split_dst_base]),
            EXPERTS_PER_RANK + 1,
            dst_pe=pid
          )
        } else: {
          src_row_base = ACT_POS * DATA_BANK_ROWS + pid * MAX_M;
          dst_row_base = recv_offset[pid];
          for row in T.serial(num_rows_cur_block): {
            T.put_block(
              T.address_of(send_tensor[m_st + row, 0]),
              T.address_of(data_src[src_row_base + row, 0]),
              HIDDEN,
              dst_pe=-1
            )
          };
          T.sync_threads();
          for row in T.serial(num_rows_cur_block): {
            T.put_block(
              T.address_of(data_src[src_row_base + row, 0]),
              T.address_of(data_dst[dst_row_base + row, 0]),
              HIDDEN,
              dst_pe=pid
            )
          }
        };
        T.sync_threads();
        if tx == 0: {
          T.st(
            signal[ACT_POS * WORLD_SIZE + rank],
            CALL_COUNT,
            scope="sys",
            sem="release",
            dst_pe=pid
          );
          T.wait_eq(
            signal[ACT_POS * WORLD_SIZE + pid],
            CALL_COUNT,
            scope="sys",
            semantics="acquire"
          )
        };
        T.sync_threads()
      }
    };
    return main
  }
}

/-- The verbatim K6 TileScale quotation passes full DSL admission (`Program.accepted`). -/
theorem program_accepted : program.accepted = Bool.true := by
  decide +kernel

/-- The verbatim K6 TileScale quotation passes the E-TS5 noncoherent-load check. -/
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

/-- Exact statement-level TileScale call sequence of K6 (dispatch, combine, exit handshake). -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst =
      [`T.put_block, `T.sync_threads, `T.put_block, `T.put_block,
       `T.put_block, `T.sync_threads, `T.put_block,
       `T.sync_threads, `T.st, `T.wait_eq, `T.sync_threads] := by
  decide +kernel

/-- The `T.st` site lowers to a system-scope release store and the `T.wait_eq` site lowers
to a system-scope acquire wait under the TileScale `71e71457` §5.5 rows. -/
theorem parsed_sync_calls_lower (flag : Addr) (issuer : Agent) (v : Nat) :
    let stArgs : Args := { issuer, cells := [flag], src := [], dst := [], word := flag, value := v }
    let waitArgs : Args := { issuer, cells := [], src := [], dst := [], word := flag, value := v }
    ((programInvokes program).filter (·.1 == `T.st)).map (fun p => lowerParsedSt p.2 stArgs) =
      [some (.lanes [[.access .store flag (.atomic .sys .release)]])] ∧
    ((programInvokes program).filter (·.1 == `T.wait_eq)).map
        (fun p => lowerParsedWaitEq p.2 waitArgs) =
      [some (.events [.wait (.word flag) .eq v (.atomic .sys .acquire)])] := by
  refine ⟨?_, ?_⟩ <;> rfl

#axiomsClean program_accepted
#axiomsClean program_noncoherent_ok
#axiomsClean program_calls_shape
#axiomsClean parsed_sync_calls_lower

end VeriTile.Bench.TileScaleTutorials.T04.References.K6AllToAll
