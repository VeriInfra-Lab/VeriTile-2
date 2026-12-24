import VeriTile.TileLang
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.Meta.StatementAudit

/-! #2804 F1. The `T.ld`/`T.st` cut arms of the TileScale cursor on DeepEP sites, at
TileScale `9ba8a605` (the DeepEP pin). The defaults of both calls (`scope="gpu"`,
`sem="weak"`, `na=False`, `nc=False`, PE `-1`) are the same at `9ba8a605`
(`builtin.py:1015–1083`) and at `71e71457` (`comm.py:69–117`).

- **Positive, K24 patched line 220.** `T.ld(barrier_signal[tx], barrier_acq, sem="acquire",
  scope="sys")` of `cached_notify_dispatch`, after the thread-body rewrite of the
  `T.alloc_var` scalar `barrier_acq` to `barrier_acq[0]`. The enclosing `if tx < num_ranks:`
  is left out, since a nested site is F7. Thread 3 issues one system-scope acquire load of
  `barrier_signal[3]`; given the value 7, the continuation first assigns 7 to its private
  cell.
- **Positive, K23 `DD:66`.** `T.st(per_rank_buffer[rank, tx], num_tokens_per_rank[tx],
  dst_pe=tx)`. `MemCut.hoistStores` moves the memory-reading value into the segment, so the
  cut is the store of the bound value. On rank 1 with 4 ranks, thread 3 stores to
  `per_rank_buffer[1, 3]` on rank 3.
- **Order.** With `z = 1` after line 220, the load assignment is the head of the rest.
- **Refusals.** The float load of K25 `DD:395` (DL-111); `DD:66` without the hoist; a peer
  operand outside the world size; a peer operand without the declared world size; a load by
  a CTA agent; a global load destination; an explicit `None` PE operand.
- **Mutation.** Dropping `dst_pe` keeps the store on rank 1, which the `DD:66` test rules out. -/

namespace VeriTile.Tests.TileLangScaleMemCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell)

private def cta : Cta := ⟨1, [0]⟩

private def thread : Agent := .thread cta 0 3

def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 3)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def global (name : String) (shape : List Nat) (dtype : Triton.TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- The launch of rank 1 of 4, thread 3, with the DeepEP pin declared. -/
def input : Expr.Frame :=
  { memory := .single default, fixed := [], floats := none,
    names := [(`tx, .integer 3), (`rank, .integer 1), (`lane_id, .integer 3), (`token_idx, .integer 0),
      (MemCut.ranksName, .integer 4), (MemCut.deepEPName, .boolean Bool.true),
      (`barrier_signal, global "barrier_signal" [4] .int),
      (`barrier_acq, .region ⟨⟨.local cta 3, ⟨"barrier_acq"⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩),
      (`per_rank_buffer, global "per_rank_buffer" [4, 4] .int),
      (`num_tokens_per_rank, global "num_tokens_per_rank" [4] .int),
      (`topk_weights, global "topk_weights" [1, 8] .fp32),
      (`weight_value, .region ⟨⟨.local cta 3, ⟨"weight_value"⟩, 0⟩, [⟨1, 1⟩], .fp32, Bool.false⟩)] }

/-! ## K24 patched line 220 -/

/-- Patched line 220, with `barrier_acq` rewritten to `barrier_acq[0]`. -/
def ld220 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
    .pos (.index `barrier_acq [.atIndex (.integer 0)]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]

def pld : Cursor := Cursor.start input [ld220]

theorem pld_rest : pld.rest = [ld220] := by rfl

/-- **K24 patched line 220.** One system-scope acquire load of `barrier_signal[3]` by thread 3;
the returned 7 is assigned to the private cell before the rest. -/
theorem ld220_cut :
    (match pld.cutAfter ctx layout input with
      | .ok (.emitGroup ⟨a, e, _⟩ [] k) =>
        some (a, e, (k [some (.of .int 7)]).toOption.map (·.todo))
      | _ => none) =
    some (thread, .access .load ⟨.global 1, ⟨"barrier_signal"⟩, 3⟩ (.atomic .sys .acquire),
      some [.assign (.index `barrier_acq [.atIndex (.integer 0)]) (.integer 7)]) := by
  rfl'

/-- The load needs exactly one returned cell. -/
example : (match pld.cutAfter ctx layout input with
      | .ok (.emitGroup _ [] k) => (k []).toOption.isNone
      | _ => Bool.false) = Bool.true := by
  rfl'

/-- A statement after the load: `z = 1`. -/
def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- The load assignment runs at the head of the rest, before `z = 1`. -/
theorem ld220_order :
    (match (Cursor.start input [ld220, z1]).cutAfter ctx layout input with
      | .ok (.emitGroup _ [] k) => (k [some (.of .int 7)]).toOption.map (·.todo)
      | _ => none) =
    some [.assign (.index `barrier_acq [.atIndex (.integer 0)]) (.integer 7), z1] := by
  rfl'

/-! ## K23 `DD:66` -/

/-- `DD:66`. -/
def dd66 : Statement :=
  .invoke `T.st [.pos (.index `per_rank_buffer [.atIndex (.ident `rank), .atIndex (.ident `tx)]),
    .pos (.index `num_tokens_per_rank [.atIndex (.ident `tx)]), .keyword `dst_pe (.ident `tx)]

def hoisted : List Statement := MemCut.hoistStores [dd66]

def st66 : Statement :=
  .invoke `T.st [.pos (.index `per_rank_buffer [.atIndex (.ident `rank), .atIndex (.ident `tx)]),
    .pos (.ident MemCut.valueName), .keyword `dst_pe (.ident `tx)]

theorem hoisted_eq :
    hoisted = [.assign (.variable MemCut.valueName) (.index `num_tokens_per_rank [.atIndex (.ident `tx)]),
      st66] := by rfl

def pst : Cursor := Cursor.start input hoisted

/-- The read of `num_tokens_per_rank[tx]` is the segment; the store is the cut. -/
theorem pst_split : pst.code = hoisted.take 1 ∧ pst.rest = [st66] := ⟨rfl, rfl⟩

/-- The frame after the segment, with `num_tokens_per_rank[3] = 5`. -/
def after66 : Expr.Frame := {input with names := (MemCut.valueName, .integer 5) :: input.names}

/-- **K23 `DD:66`.** Thread 3 of rank 1 stores 5 to `per_rank_buffer[1, 3]` on rank 3, a plain
store, and continues with the rest. -/
theorem dd66_cut :
    (match pst.cutAfter ctx layout after66 with
      | .ok (.emitGroup ⟨a, e, .store c⟩ [] k) => some (a, e, c, (k []).toOption.map (·.todo))
      | _ => none) =
    some (thread, .access .store ⟨.global 3, ⟨"per_rank_buffer"⟩, 7⟩ .plain, .of .int 5, some []) := by
  rfl'

/-! ## Refusals -/

/-- **K25 `DD:395`**, `T.ld(topk_weights[token_idx, lane_id], weight_value, nc=True)`: a float
cell is refused (DL-111). -/
example : (Cursor.start input []).resolveCut (.invoke `T.ld
      [.pos (.index `topk_weights [.atIndex (.ident `token_idx), .atIndex (.ident `lane_id)]),
       .pos (.index `weight_value [.atIndex (.integer 0)]), .keyword `nc (.boolean Bool.true)])
      thread layout = .error "expected one int32 cell" := by
  rfl'

/-- `DD:66` without the hoist: the stored value reads memory. -/
example : (Cursor.start input []).resolveCut dd66 thread layout = .error "st value reads memory" := by
  rfl'

/-- A peer operand outside the world size. -/
example : (Cursor.start {after66 with names := (`tx, .integer 4) :: after66.names} []).resolveCut
      (.invoke `T.st [.pos (.index `num_tokens_per_rank [.atIndex (.integer 0)]),
        .pos (.ident MemCut.valueName), .keyword `dst_pe (.ident `tx)]) thread layout =
    .error "peer rank outside world size" := by
  rfl'

/-- A peer operand needs the declared world size. -/
example : (Cursor.start {after66 with names := [(`tx, .integer 3), (MemCut.valueName, .integer 5),
        (`per_rank_buffer, global "per_rank_buffer" [4, 4] .int), (`rank, .integer 1)]} []).resolveCut
      st66 thread layout = .error "peer access needs the world size" := by
  rfl'

/-- A load by a CTA agent is refused: the result needs a thread. -/
example : (Cursor.start input []).resolveCut ld220 (.cta cta) layout = .error "ld result needs a thread" := by
  rfl'

/-- A global load destination is refused. -/
example : (Cursor.start input []).resolveCut (.invoke `T.ld
      [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
       .pos (.index `num_tokens_per_rank [.atIndex (.integer 0)])]) thread layout =
    .error "expected a thread-private ld destination" := by
  rfl'

/-- An explicit `None` PE operand is refused, at either arm. -/
example :
    (match (Cursor.start after66 []).resolveCut (.invoke `T.st
        [.pos (.index `per_rank_buffer [.atIndex (.ident `rank), .atIndex (.ident `tx)]),
         .pos (.ident MemCut.valueName), .keyword `dst_pe (.ident `None)]) thread layout,
      (Cursor.start input []).resolveCut (.invoke `T.ld
        [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
         .pos (.index `barrier_acq [.atIndex (.integer 0)]), .keyword `src_pe (.ident `None)]) thread layout with
      | .error _, .error _ => Bool.true
      | _, _ => Bool.false) = Bool.true := by
  rfl'

/-- **Mutation.** Without `dst_pe`, the same store stays on rank 1, so it is not the `DD:66` event. -/
example :
    (match (Cursor.start after66 []).resolveCut (.invoke `T.st
        [.pos (.index `per_rank_buffer [.atIndex (.ident `rank), .atIndex (.ident `tx)]),
         .pos (.ident MemCut.valueName)]) thread layout with
      | .ok (.emitGroup ⟨_, e, _⟩ [] _) => some e
      | _ => none) = some (.access .store ⟨.global 1, ⟨"per_rank_buffer"⟩, 7⟩ .plain) ∧
    (Event.access .store ⟨.global 1, ⟨"per_rank_buffer"⟩, 7⟩ .plain : Event) ≠
      .access .store ⟨.global 3, ⟨"per_rank_buffer"⟩, 7⟩ .plain := by
  refine ⟨by rfl', by decide⟩

#axiomsClean VeriTile.TileLang.Scale.Cursor.lower_st
#axiomsClean VeriTile.TileLang.Scale.Cursor.lower_ld
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveLd_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveLd_validWork
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveLd_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveLd_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.peer_eq_resolvePeAddr
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_st
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_ld
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.ld220_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd66_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.ld220_order

end VeriTile.Tests.TileLangScaleMemCut
