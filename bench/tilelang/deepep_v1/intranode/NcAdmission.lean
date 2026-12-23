import bench.tilelang.deepep_v1.intranode.References.Dispatch
import bench.tilelang.deepep_v1.intranode.References.CachedDispatch
import bench.tilelang.deepep_v1.intranode.References.Combine

/-! # E-TS5 on the DeepEP K25, K26 and K28 quotations (#2622)

The #2582 references `Dispatch` (K25, `dispatch_main`), `CachedDispatch` (K26,
`cached_dispatch_main`) and `Combine` (K28, `combine_main`) hold quotation texts that
`scripts/check_frontend_references.py` compares with the pinned TileScale `9ba8a605` Python
ASTs. The parser refuses each of them before E-TS5 runs: the prim_func signature has the
scalar `rank: T.int32`, and K25 also has the chained comparison at `DD:385`.

This module elaborates each text after named parse rewrites, then runs E-TS5
(`Program.noncoherentViolations`) on the result:

- `P1`: `rank: T.int32` becomes `rank: T.Tensor((1,), T.int32)`, the reference modules'
  own control;
- `P2` (K25 only): `a <= b < c` becomes `a <= b and b < c`.

E-TS5 reads only the procedure bodies' calls and subscript writes. `P1` changes a parameter
annotation, and `P2` changes a branch condition that contains no write and no `T.ld`, so
neither rewrite can change a verdict. Each rewrite must match exactly once.

The repaired quotations follow #2605: they drop `nc=True` at the four peer-written reads,
`DD:485` (K25), `DD:726` (K26), `DC:312` and `DC:333` (K28). The other six `nc=True` reads
(`DD:383`, `DD:395`, `DC:56`, `DC:201`, `DC:207`, `DC:281`) stay, and E-TS5 accepts them.

This is a front-end admission check only. It makes no execution, equivalence or hardware
claim, and it changes neither the model reading of `nc=True` (W1) nor any ledger row. -/
namespace VeriTile.Bench.References.NcAdmission
open Lean Elab Command VeriTile.TileLang

/-- Replace the single occurrence of `old` in `text`, failing unless it occurs exactly once. -/
def rewriteOnce (text : String) (rw : String × String) : CommandElabM String := do
  unless (text.splitOn rw.1).length == 2 do
    throwError "expected exactly one occurrence of {rw.1}"
  return text.replace rw.1 rw.2

/-- Elaborate a reference text as `def <name> : Program` after the given rewrites. -/
def defineProgram (name : String) (text : String) (rws : List (String × String)) :
    CommandElabM Unit := do
  let text ← (("def program : Program", s!"def {name} : Program") :: rws).foldlM rewriteOnce text
  match Parser.runParserCategory (← getEnv) `command text with
  | .ok stx => elabCommand stx
  | .error msg => throwError "{name}: {msg}"

def p1 : String × String := ("rank: T.int32", "rank: T.Tensor((1,), T.int32)")
def p2 : String × String :=
  ("recv_expert_begin <= T.cast(idx_value, \"int32\") < recv_expert_end",
   "recv_expert_begin <= T.cast(idx_value, \"int32\") and T.cast(idx_value, \"int32\") < recv_expert_end")

/-- `DD:485` (K25) and `DD:726` (K26): the same call text in both kernels. -/
def dd485_726 : String × String :=
  ("T.ld(channel_src_idx_buffers[responsible_channel, responsible_rank, chunk_idx % num_recv_buffer_tokens], local_src_idx, nc=True)",
   "T.ld(channel_src_idx_buffers[responsible_channel, responsible_rank, chunk_idx % num_recv_buffer_tokens], local_src_idx)")
/-- `DC:312` (K28). -/
def dc312 : String × String :=
  ("T.ld(channel_x_buffers[responsible_channel, topk_ranks[j], slot_indices[j], i * 8 + k], recv_value[j, k], nc=True)",
   "T.ld(channel_x_buffers[responsible_channel, topk_ranks[j], slot_indices[j], i * 8 + k], recv_value[j, k])")
/-- `DC:333` (K28). -/
def dc333 : String × String :=
  ("T.ld(channel_topk_weights_buffers[responsible_channel, topk_ranks[i], slot_indices[i], lane_id], weight, nc=True)",
   "T.ld(channel_topk_weights_buffers[responsible_channel, topk_ranks[i], slot_indices[i], lane_id], weight)")

run_cmd defineProgram "k25Original" Dispatch.text [p1, p2]
run_cmd defineProgram "k25Repaired" Dispatch.text [p1, p2, dd485_726]
run_cmd defineProgram "k26Original" CachedDispatch.text [p1]
run_cmd defineProgram "k26Repaired" CachedDispatch.text [p1, dd485_726]
run_cmd defineProgram "k28Original" Combine.text [p1]
run_cmd defineProgram "k28Repaired" Combine.text [p1, dc312, dc333]
/- Control: repairing `DC:312` alone leaves the `DC:333` refusal. -/
run_cmd defineProgram "k28OnlyDC312" Combine.text [p1, dc312]

/-- K25 original: E-TS5 refuses exactly `DD:485`, the `nc=True` read of
`channel_src_idx_buffers`, which the peer's `T.st` at `DD:374` writes. -/
theorem k25_original_refused :
    k25Original.noncoherentViolations =
      [⟨`dispatch_main, some `channel_src_idx_buffers, true, false, .peerWrittenBuffer `T.st⟩] := by
  decide +kernel

/-- K26 original: E-TS5 refuses exactly `DD:726`, the `nc=True` read of
`channel_src_idx_buffers`, which the peer's `T.st` at `DD:643` writes. -/
theorem k26_original_refused :
    k26Original.noncoherentViolations =
      [⟨`cached_dispatch_main, some `channel_src_idx_buffers, true, false,
        .peerWrittenBuffer `T.st⟩] := by
  decide +kernel

/-- K28 original: E-TS5 refuses exactly `DC:312` (`channel_x_buffers`, written by the peer's
`T.put_warp` at `DC:189`) and `DC:333` (`channel_topk_weights_buffers`, written by the peer's
`T.st` at `DC:208`). -/
theorem k28_original_refused :
    k28Original.noncoherentViolations =
      [⟨`combine_main, some `channel_x_buffers, true, false, .peerWrittenBuffer `T.put_warp⟩,
       ⟨`combine_main, some `channel_topk_weights_buffers, true, false,
        .peerWrittenBuffer `T.st⟩] := by
  decide +kernel

/-- The #2605 repairs pass E-TS5 for all three kernels. -/
theorem repaired_accepted :
    k25Repaired.checkNoncoherentLoads = .ok () ∧
    k26Repaired.checkNoncoherentLoads = .ok () ∧
    k28Repaired.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-- Control: E-TS5 still refuses K28 at `DC:333` when only `DC:312` is repaired. -/
theorem k28_only_dc312_refused :
    k28OnlyDC312.noncoherentViolations =
      [⟨`combine_main, some `channel_topk_weights_buffers, true, false,
        .peerWrittenBuffer `T.st⟩] := by
  decide +kernel

end VeriTile.Bench.References.NcAdmission
