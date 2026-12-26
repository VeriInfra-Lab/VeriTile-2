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

/-! ## #2804 F1c: declared signal words in their counting view

On a declared signal word, `T.st` stores the word's counting-view cell (its 32 bits as a
natural, `MemCut.signalCell`) and `T.ld` reads such a cell back as its int32 value. A wait
reads exactly that cell (`Machine.count?`), so it fires on a word that only `T.st` wrote,
including DeepEP's negative `-value - 1` words. The receiver ranks below are of K25. -/

/-- Rank 1 of 4 again, with the K25 channel words and the `alloc_var` cells after the rewrite. -/
def input1c : Expr.Frame :=
  {input with names := [(`responsible_channel, .integer 1), (`responsible_rank, .integer 2),
      (`value, .integer 4), (`cached_channel_head_idx, .integer 7),
      (`channel_start_offset, global "channel_start_offset" [2, 4] .int),
      (`channel_end_offset, global "channel_end_offset" [2, 4] .int),
      (`channel_head_idx, global "channel_head_idx" [2, 4] .int),
      (`num_tokens_to_recv, .region ⟨⟨.local cta 3, ⟨"num_tokens_to_recv"⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩)] ++
    input.names}

def signals1c : List Name := [`channel_start_offset, `channel_end_offset, `channel_head_idx]

/-- K25 `DD:314`: `T.st(channel_start_offset[responsible_channel, rank], -value - 1, scope="sys",
sem="relaxed", dst_pe=responsible_rank)`. -/
def dd314 : Statement :=
  .invoke `T.st [.pos (.index `channel_start_offset [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]),
    .pos (.binary .sub (.neg (.ident `value)) (.integer 1)),
    .keyword `scope (.string "sys"), .keyword `sem (.string "relaxed"), .keyword `dst_pe (.ident `responsible_rank)]

/-- The word `channel_start_offset[1, 1]` on rank 2. -/
def p314 : Addr := ⟨.global 2, ⟨"channel_start_offset"⟩, 5⟩

/-- `-4 - 1` as its 32 bits. -/
def c314 : MemCell := .of .nat 4294967291

/-- **K25 `DD:314`.** Thread 3 of rank 1 stores `-5` to `channel_start_offset[1, 1]` on rank 2,
as the counting-view cell `2^32 - 5`. -/
theorem dd314_cut :
    (match (Cursor.start input1c [dd314] signals1c).cutAfter ctx layout input1c with
      | .ok (.emitGroup ⟨a, e, .store c⟩ [] _) => some (a, e, c)
      | _ => none) =
    some (thread, .access .store p314 (.atomic .sys .relaxed), c314) := by
  rfl'

/-- The same store with the word undeclared keeps the F1 int32 cell. -/
theorem dd314_undeclared :
    (match (Cursor.start input1c [dd314]).cutAfter ctx layout input1c with
      | .ok (.emitGroup ⟨_, _, .store c⟩ [] _) => some c
      | _ => none) = some (.of .int (-5)) := by
  rfl'

/-- **K25 `DD:431`.** `T.wait_ne(channel_start_offset[…], 0)` is the event of the signed
`wait_ne` row (`Comm.lowerWait`, the event the F2 wait cut emits). On a machine whose word holds
what `DD:314` stored, it fires and returns the word. -/
theorem dd431_fires_after_dd314 {P : Type} (l : Launch P) (s : Machine) (a : Agent) (m : Dist.Mode)
    (h : s.mem.cell p314 = c314) :
    Fire l s ⟨a, .wait (.word p314) .ne 0 m, .noValue⟩ s.mem s.pending (some c314) :=
  .wait a _ _ _ m 4294967291 (by simp [Machine.count?, h, c314]) (by simp [Cmp.holds])

/-- Under F1's int32 tag the same wait could never fire: the word has no counting view. -/
theorem dd431_stuck_on_int_tag {P : Type} (l : Launch P) (s : Machine) (a : Agent) (m : Dist.Mode)
    (h : s.mem.cell p314 = .of .int (-5)) :
    ¬ ∃ σ ps r, Fire l s ⟨a, .wait (.word p314) .ne 0 m, .noValue⟩ σ ps r := by
  rintro ⟨_, _, _, hf⟩
  cases hf with
  | wait _ _ _ _ _ _ read _ => simp [Machine.count?, h, MemCell.of, MemCell.readAs] at read

/-- K25 `DD:434` (patched `scope="sys"`): `T.ld(channel_end_offset[responsible_channel,
responsible_rank], num_tokens_to_recv, sem="volatile", scope="sys")`, after the `alloc_var`
rewrite. A counting-view `-5` loads back as the int32 `-5`. -/
def dd434 : Statement :=
  .invoke `T.ld [.pos (.index `channel_end_offset [.atIndex (.ident `responsible_channel), .atIndex (.ident `responsible_rank)]),
    .pos (.index `num_tokens_to_recv [.atIndex (.integer 0)]),
    .keyword `sem (.string "volatile"), .keyword `scope (.string "sys")]

theorem dd434_cut :
    (match (Cursor.start input1c [dd434] signals1c).cutAfter ctx layout input1c with
      | .ok (.emitGroup ⟨a, e, _⟩ [] k) => some (a, e, (k [some c314]).toOption.map (·.todo))
      | _ => none) =
    some (thread, .access .load ⟨.global 1, ⟨"channel_end_offset"⟩, 6⟩ (.atomic .sys .relaxed),
      some [.assign (.index `num_tokens_to_recv [.atIndex (.integer 0)]) (MemCut.literal (-5))]) := by
  rfl'

/-- K25 `DD:511`: `T.st(channel_head_idx[responsible_channel, responsible_rank],
cached_channel_head_idx, scope="sys", sem="release")` (patched order), by a receiver thread. -/
def dd511 : Statement :=
  .invoke `T.st [.pos (.index `channel_head_idx [.atIndex (.ident `responsible_channel), .atIndex (.ident `responsible_rank)]),
    .pos (.ident `cached_channel_head_idx), .keyword `scope (.string "sys"), .keyword `sem (.string "release")]

def p511 : Addr := ⟨.global 1, ⟨"channel_head_idx"⟩, 6⟩

/-- **K25 `DD:511`.** The head store is the counting-view `7`. -/
theorem dd511_cut :
    (match (Cursor.start input1c [dd511] signals1c).cutAfter ctx layout input1c with
      | .ok (.emitGroup ⟨a, e, .store c⟩ [] _) => some (a, e, c)
      | _ => none) =
    some (thread, .access .store p511 (.atomic .sys .release), .of .nat 7) := by
  rfl'

/-- **`T.st` then `T.wait_ge` (K25 `DD:511` then `DD:334`).** After the head store, the
sender's `wait_ge` on that word fires for every threshold up to the stored `7`; the event
is the signed `wait_ge` row's. -/
theorem dd334_fires_after_dd511 {P : Type} (l : Launch P) (s : Machine) (a : Agent) (m : Dist.Mode)
    {n : Nat} (hn : n ≤ 7) (h : s.mem.cell p511 = .of .nat 7) :
    Fire l s ⟨a, .wait (.word p511) .ge n m, .noValue⟩ s.mem s.pending (some (.of .nat 7)) :=
  .wait a _ _ _ m 7 (by simp [Machine.count?, h]) (by simpa [Cmp.holds] using hn)

/-- The signed `wait_ge` row lowers to exactly that event. -/
example : Comm.lowerWait .ge "sys" "acquire" {MemCut.args thread p511 with value := 7} =
    some (.events [.wait (.word p511) .ge 7 (.atomic .sys .acquire)]) := by
  rfl

/-! ### F1c refusals and the `na` literal -/

/-- A store of a value outside int32 to a declared word is refused. -/
example : (match (Cursor.start {input1c with names := (`value, .integer (2^31)) :: input1c.names} []
      signals1c).resolveCut dd314 thread layout with
      | .error _ => Bool.true
      | .ok _ => Bool.false) = Bool.true := by
  rfl'

/-- A non-literal `na` is refused at either arm (F1 review). -/
example :
    (match (Cursor.start input1c [] signals1c).resolveCut (.invoke `T.st
        [.pos (.index `channel_head_idx [.atIndex (.integer 0), .atIndex (.integer 0)]),
         .pos (.integer 1), .keyword `na (.ident `foo)]) thread layout,
      (Cursor.start input1c [] signals1c).resolveCut (.invoke `T.ld
        [.pos (.index `channel_end_offset [.atIndex (.integer 0), .atIndex (.integer 0)]),
         .pos (.index `num_tokens_to_recv [.atIndex (.integer 0)]), .keyword `na (.ident `foo)]) thread layout with
      | .error "expected a literal st na", .error "expected a literal ld na" => Bool.true
      | _, _ => Bool.false) = Bool.true := by
  rfl'

/-- A literal `na=True` is accepted and has no effect on the event. -/
example :
    (match (Cursor.start input1c [] signals1c).resolveCut (.invoke `T.st
        [.pos (.index `channel_head_idx [.atIndex (.integer 1), .atIndex (.integer 2)]),
         .pos (.integer 7), .keyword `na (.boolean Bool.true)]) thread layout with
      | .ok (.emitGroup ⟨_, e, .store c⟩ [] _) => some (e, c)
      | _ => none) = some (.access .store p511 .plain, .of .nat 7) := by
  rfl'

/-- A load result that is neither an int nor a counting word is refused. -/
example : MemCut.loadValue (.of .bool Bool.true) = .error "expected an int32 ld result" := by
  rfl

/-- A counting word at or above `2^32` is not an int32 word. -/
example : MemCut.loadValue (.of .nat (2^32)) = .error "ld result outside int32" := by
  rfl'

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
#axiomsClean VeriTile.TileLang.Scale.Cursor.subscripts_nil
#axiomsClean VeriTile.TileLang.Scale.Cursor.subscripts_ident
#axiomsClean VeriTile.TileLang.Scale.Cursor.select_dense2
#axiomsClean VeriTile.TileLang.Scale.Cursor.memCell_eq
#axiomsClean VeriTile.TileLang.Scale.Cursor.peArg_ident
#axiomsClean VeriTile.TileLang.Scale.Cursor.ranksOf_eq
#axiomsClean VeriTile.TileLang.Scale.Cursor.peer_some_eq
#axiomsClean VeriTile.TileLang.Scale.Cursor.storeCell_integer
#axiomsClean VeriTile.TileLang.Scale.Cursor.lower_st_gpu_weak
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_dstPe_eq
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.ld220_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd66_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.ld220_order

#axiomsClean VeriTile.TileLang.Scale.Cursor.toInt_ofInt_bits
#axiomsClean VeriTile.TileLang.Scale.Cursor.signalCell_fromStorage
#axiomsClean VeriTile.TileLang.Scale.Cursor.loadValue_toStorage
#axiomsClean VeriTile.TileLang.Scale.Cursor.loadValue_signalCell
#axiomsClean VeriTile.TileLang.Scale.Cursor.signalCell_count
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_signal
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd314_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd314_undeclared
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd431_fires_after_dd314
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd431_stuck_on_int_tag
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd434_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd511_cut
#axiomsClean VeriTile.Tests.TileLangScaleMemCut.dd334_fires_after_dd511

end VeriTile.Tests.TileLangScaleMemCut
