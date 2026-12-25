import VeriTile.TileLang
import VeriTile.TileLang.Scale.WaitCutMeta
import VeriTile.Meta.StatementAudit

/-! #2804 F2. The `T.wait_*` cut arms of the TileScale cursor on DeepEP sites, at TileScale
`9ba8a605` (the DeepEP pin), and one call at `71e71457`.

At `9ba8a605` the waits take `(value, expected, peer=-1)` and spin on `ld_volatile_global`
(`sync.h:187–245`), the `VOLATILE` reading. A6 (`deepep_v1_wait_scope_order`) reads
`wait_ge` and `wait_ne` of the port as system-scope acquires; the launch states it with
`WaitCut.declareA6`.

- **Positive, K25 `DD:334`.** `T.wait_ge(channel_head_idx[responsible_channel, rank],
  num_max_send_tokens + cached_channel_tail_idx - num_recv_buffer_tokens, responsible_rank)`.
  Under A6: one system-scope acquire `ge` wait on the peer's head word. A negative threshold
  is `ge 0`.
- **Positive, K25 `DD:431`.** `T.wait_ne(channel_start_offset[responsible_channel,
  responsible_rank], 0)`, on the local word. Under A6 an acquire; without A6 a plain poll.
- **Positive, K28 `DC:175–179`.** `T.wait_ge(channel_head_idx[responsible_channel, rank],
  current_channel_tail_idx + num_round_tokens - num_recv_buffer_tokens, peer=send_rank_id)`.
- **`71e71457`.** `scope="gpu"` gives a GPU-scope acquire; `semantics="volatile"` a plain poll.
- **Pre-rewrite only.** The `DD:334` and `DC:175` tests bind the `T.alloc_var` locals
  `cached_channel_tail_idx` and `current_channel_tail_idx` as names. The thread-body rewrite
  turns each use into the cell read `x[0]`, and on that form the cut refuses the wait
  (`dd334_rewritten`, `dc175_rewritten`, DL-112); F2b admits it.
- **Refusals.** A scope or semantics keyword at `9ba8a605`; `wait_eq` with a negative
  threshold (DL-112); a threshold outside int32; a buffer that is not a declared signal; a
  threshold that reads memory; a uint32 or int64 word; a word without the `int32` layout; a
  non-literal peer operand equal to `-1`; an explicit `None` peer operand.
- **Mutation.** Dropping the peer operand of `DD:334` keeps the wait on rank 1. -/

namespace VeriTile.Tests.TileLangScaleWaitCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta : Cta := ⟨1, [0]⟩

private def thread : Agent := .thread cta 0 3

def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 3)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : Triton.TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

def signals : List Name := [`channel_head_idx, `channel_start_offset, `peer_flag]

/-- Rank 1 of 4, thread 3, without the pin tag or A6. -/
def base : List (Name × Expr.Scalar) :=
  [(`rank, .integer 1), (`responsible_channel, .integer 1), (`responsible_rank, .integer 2),
   (`send_rank_id, .integer 2), (`num_max_send_tokens, .integer 6),
   (`cached_channel_tail_idx, .integer 10), (`num_recv_buffer_tokens, .integer 8),
   (`current_channel_tail_idx, .integer 10), (`num_round_tokens, .integer 6), (`m1, .integer (-1)),
   (MemCut.ranksName, .integer 4),
   (`channel_head_idx, global "channel_head_idx" [2, 4] .int),
   (`channel_start_offset, global "channel_start_offset" [2, 4] .int),
   (`peer_flag, global "peer_flag" [4] .nat), (`counts, global "counts" [4] .int)]

def frame (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  { memory := .single default, fixed := [], floats := none, names }

/-- The DeepEP pin with A6. -/
def input : Expr.Frame :=
  frame ((WaitCut.a6Name, .boolean Bool.true) :: (MemCut.deepEPName, .boolean Bool.true) :: base)

/-- The DeepEP pin without A6. -/
def pinOnly : Expr.Frame := frame ((MemCut.deepEPName, .boolean Bool.true) :: base)

/-- `71e71457`. -/
def api : Expr.Frame := frame base

/-- The event and the continuation's rest of a cut at `s`. -/
noncomputable def cut (f : Expr.Frame) (s : Statement) (l := layout) :
    Except String (Agent × Event × Option (List Statement)) :=
  match (Cursor.start f [s] signals).cutAfter ctx l f with
  | .ok (.emitGroup ⟨a, e, _⟩ [] k) => .ok (a, e, (k []).toOption.map (·.todo))
  | .ok _ => .error "not one member"
  | .error msg => .error msg

def headWord : Value := .index `channel_head_idx [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]

/-! ## K25 `DD:334` -/

def dd334 (tail : Value) : Statement :=
  .invoke `T.wait_ge [.pos headWord,
    .pos (.binary .sub (.binary .add (.ident `num_max_send_tokens) tail) (.ident `num_recv_buffer_tokens)),
    .pos (.ident `responsible_rank)]

/-- **K25 `DD:334`, A6, pre-rewrite form** (the local bound as a name). Thread 3 waits, by a system-scope acquire, until the head word
`channel_head_idx[1, 1]` of rank 2 is at least `6 + 10 - 8 = 8`, and continues with the rest. -/
theorem dd334_cut :
    cut input (dd334 (.ident `cached_channel_tail_idx)) = .ok (thread,
      .wait (.word ⟨.global 2, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire), some []) := by
  rfl'

/-- A negative threshold, `6 + 0 - 8`, always holds: the wait is `ge 0`. -/
theorem dd334_negative :
    cut input (dd334 (.integer 0)) = .ok (thread,
      .wait (.word ⟨.global 2, ⟨"channel_head_idx"⟩, 5⟩) .ge 0 (.atomic .sys .acquire), some []) := by
  rfl'

/-! ## K25 `DD:431` -/

def dd431 : Statement :=
  .invoke `T.wait_ne [.pos (.index `channel_start_offset
    [.atIndex (.ident `responsible_channel), .atIndex (.ident `responsible_rank)]), .pos (.integer 0)]

/-- **K25 `DD:431`, A6.** A system-scope acquire `ne 0` wait on the local word
`channel_start_offset[1, 2]`. -/
theorem dd431_cut :
    cut input dd431 = .ok (thread,
      .wait (.word ⟨.global 1, ⟨"channel_start_offset"⟩, 6⟩) .ne 0 (.atomic .sys .acquire), some []) := by
  rfl'

/-- **K25 `DD:431`, pin only.** Without A6 the wait is the volatile poll of `sync.h`: plain. -/
theorem dd431_pin :
    cut pinOnly dd431 = .ok (thread,
      .wait (.word ⟨.global 1, ⟨"channel_start_offset"⟩, 6⟩) .ne 0 .plain, some []) := by
  rfl'

/-! ## K28 `DC:175–179` -/

def dc175 : Statement :=
  .invoke `T.wait_ge [.pos headWord,
    .pos (.binary .sub (.binary .add (.ident `current_channel_tail_idx) (.ident `num_round_tokens))
      (.ident `num_recv_buffer_tokens)),
    .keyword `peer (.ident `send_rank_id)]

/-- **K28 `DC:175–179`, A6, pre-rewrite form.** The same head wait, with the peer as a keyword. -/
theorem dc175_cut :
    cut input dc175 = .ok (thread,
      .wait (.word ⟨.global 2, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire), some []) := by
  rfl'

/-! ## The rewritten form -/

private def localCell (name : String) : Expr.Scalar :=
  .region ⟨⟨.local cta 3, ⟨name⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩

/-- The launch's input after the thread-body rewrite: both `T.alloc_var` locals are
one-cell thread-private buffers. -/
def rewritten : Expr.Frame :=
  {input with names := (`cached_channel_tail_idx, localCell "cached_channel_tail_idx") ::
    (`current_channel_tail_idx, localCell "current_channel_tail_idx") :: input.names}

def cell (n : Name) : Value := .index n [.atIndex (.integer 0)]

/-- **`DD:334` after the rewrite.** The threshold reads `cached_channel_tail_idx[0]`, so the
wait is refused (DL-112, F2b). -/
theorem dd334_rewritten :
    cut rewritten (dd334 (cell `cached_channel_tail_idx)) = .error "wait threshold reads memory" := by
  rfl'

/-- **`DC:175` after the rewrite.** The same refusal for `current_channel_tail_idx[0]`. -/
theorem dc175_rewritten :
    cut rewritten (.invoke `T.wait_ge [.pos headWord,
      .pos (.binary .sub (.binary .add (cell `current_channel_tail_idx) (.ident `num_round_tokens))
        (.ident `num_recv_buffer_tokens)),
      .keyword `peer (.ident `send_rank_id)]) = .error "wait threshold reads memory" := by
  rfl'

/-! ## `71e71457` -/

example : cut api (.invoke `T.wait_eq [.pos headWord, .pos (.integer 1), .keyword `scope (.string "gpu")]) =
    .ok (thread, .wait (.word ⟨.global 1, ⟨"channel_head_idx"⟩, 5⟩) .eq 1 (.atomic .gpu .acquire), some []) := by
  rfl'

example : cut api (.invoke `T.wait_eq [.pos headWord, .pos (.integer 1),
      .keyword `semantics (.string "volatile")]) =
    .ok (thread, .wait (.word ⟨.global 1, ⟨"channel_head_idx"⟩, 5⟩) .eq 1 .plain, some []) := by
  rfl'

/-! ## Refusals -/

/-- `9ba8a605` waits take no scope or semantics. -/
example : cut input (.invoke `T.wait_ne [.pos headWord, .pos (.integer 0), .keyword `scope (.string "sys")]) =
    .error "9ba8a605 waits take no scope or semantics" := by
  rfl'

/-- A negative threshold of `wait_eq` never holds (DL-112). -/
example : cut input (.invoke `T.wait_eq [.pos headWord, .pos (.ident `m1)]) =
    .error "negative wait threshold never holds" := by
  rfl'

/-- The word must be a declared signal. -/
example : cut input (.invoke `T.wait_ne [.pos (.index `counts [.atIndex (.integer 0)]), .pos (.integer 0)]) =
    .error "expected a declared signal" := by
  rfl'

/-- The threshold must not read memory. -/
example : cut input (.invoke `T.wait_ge [.pos headWord, .pos (.index `counts [.atIndex (.integer 0)])]) =
    .error "wait threshold reads memory" := by
  rfl'

/-- A uint32 word is refused. -/
example : cut input (.invoke `T.wait_ne [.pos (.index `peer_flag [.atIndex (.integer 0)]), .pos (.integer 0)]) =
    .error "expected an int32 signal word" := by
  rfl'

/-- An int64 word is refused. -/
example : cut {input with names := (`peer_flag,
      .region ⟨⟨.global 1, ⟨"peer_flag"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.true⟩) :: input.names}
      (.invoke `T.wait_ne [.pos (.index `peer_flag [.atIndex (.integer 0)]), .pos (.integer 0)]) =
    .error "expected an int32 signal word" := by
  rfl'

/-- A threshold outside int32 is refused, already when the lexical value is evaluated;
`WaitCut.threshold` refuses it again. -/
example : cut input (.invoke `T.wait_ge [.pos headWord, .pos (.integer (2^31))]) =
    .error "literal outside signed int32" := by
  rfl'

/-- A `semantics` keyword is refused at `9ba8a605` as well. -/
example : cut input (.invoke `T.wait_ge [.pos headWord, .pos (.integer 0),
      .keyword `semantics (.string "acquire")]) = .error "9ba8a605 waits take no scope or semantics" := by
  rfl'

/-- The word needs the `int32` signal layout. -/
example : cut input dd431 (fun _ => none) = .error "signal layout mismatch" := by
  rfl'

/-- Only the literal `-1` is local at both pins (`WaitOpNode::is_distributed`). -/
example : cut input (.invoke `T.wait_ne [.pos headWord, .pos (.integer 0), .pos (.ident `m1)]) =
    .error "non-literal peer -1" := by
  rfl'

/-- An explicit `None` peer operand is refused. -/
example : (match cut input (.invoke `T.wait_ne [.pos headWord, .pos (.integer 0), .keyword `peer (.ident `None)]) with
      | .error _ => Bool.true
      | _ => Bool.false) = Bool.true := by
  rfl'

/-! ## #2804 F2b: thresholds that read the thread's `alloc_var` cell

`WaitCut.hoistThresholds` binds a memory-reading threshold to `WaitCut.thresholdName` in the
segment just before the wait, so the cut reads the lexical binding. On the launch's actual
input (after the thread-body rewrite) the `DD:334`, `DD:603` and `DC:175` thresholds read the
private cell `x[0]`; after the hoist they are admitted. The `DD:603` site of K26 has the text
of `DD:334`, so `hoisted334` covers it. -/

def hoisted334 : List Statement := WaitCut.hoistThresholds [dd334 (cell `cached_channel_tail_idx)]

def threshold334 : Value :=
  .binary .sub (.binary .add (.ident `num_max_send_tokens) (cell `cached_channel_tail_idx))
    (.ident `num_recv_buffer_tokens)

/-- The `DD:334` wait whose whole threshold is the bound name. -/
def dd334Bound : Statement :=
  .invoke `T.wait_ge [.pos headWord, .pos (.ident WaitCut.thresholdName), .pos (.ident `responsible_rank)]

/-- The hoist: the threshold is bound first, then the same wait reads the binding. -/
theorem hoisted334_eq :
    hoisted334 = [.assign (.variable WaitCut.thresholdName) threshold334, dd334Bound] := by
  simp only [hoisted334, dd334]
  rw [WaitCut.hoistThresholds_wait _ (by rfl) (by rfl) (by rfl)]
  rfl

/-- The binding (which reads `cached_channel_tail_idx[0]`) is the segment, the wait is the cut. -/
theorem hoisted334_split :
    (Cursor.start rewritten hoisted334 signals).code = [.assign (.variable WaitCut.thresholdName) threshold334] ∧
      (Cursor.start rewritten hoisted334 signals).rest = [dd334Bound] := by
  rw [hoisted334_eq]
  exact ⟨by rfl', by rfl'⟩

/-- The frame after the segment, with `cached_channel_tail_idx[0] = 10`: `6 + 10 - 8 = 8`. -/
def after334 : Expr.Frame := {rewritten with names := (WaitCut.thresholdName, .integer 8) :: rewritten.names}

/-- **K25 `DD:334` (and K26 `DD:603`) on the rewritten input.** One system-scope acquire `ge 8`
wait on the head word of rank 2, as for the pre-rewrite form. -/
theorem dd334_hoisted_cut :
    (match (Cursor.start rewritten hoisted334 signals).cutAfter ctx layout after334 with
      | .ok (.emitGroup ⟨a, e, _⟩ [] k) => some (a, e, (k []).toOption.map (·.todo))
      | _ => none) =
    some (thread, .wait (.word ⟨.global 2, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire), some []) := by
  rfl'

def dc175Rewritten : Statement :=
  .invoke `T.wait_ge [.pos headWord,
    .pos (.binary .sub (.binary .add (cell `current_channel_tail_idx) (.ident `num_round_tokens))
      (.ident `num_recv_buffer_tokens)),
    .keyword `peer (.ident `send_rank_id)]

/-- **K28 `DC:175` on the rewritten input.** With `current_channel_tail_idx[0] = 10`, the
same `ge 8` wait; the keyword peer operand is kept by the hoist. -/
theorem dc175_hoisted_cut :
    (match WaitCut.hoistThresholds [dc175Rewritten] with
      | [b, w] => (match (Cursor.start rewritten [b, w] signals).cutAfter ctx layout after334 with
          | .ok (.emitGroup ⟨a, e, _⟩ [] _) => some (b, a, e)
          | _ => none)
      | _ => none) =
    some (.assign (.variable WaitCut.thresholdName)
        (.binary .sub (.binary .add (cell `current_channel_tail_idx) (.ident `num_round_tokens))
          (.ident `num_recv_buffer_tokens)),
      thread, .wait (.word ⟨.global 2, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire)) := by
  rfl'

/-- A keyword `expected` threshold is hoisted too. -/
example : WaitCut.hoistThresholds [.invoke `T.wait_ne [.pos headWord, .keyword `expected (cell `cached_channel_tail_idx)]] =
    [.assign (.variable WaitCut.thresholdName) (cell `cached_channel_tail_idx),
     .invoke `T.wait_ne [.pos headWord, .keyword `expected (.ident WaitCut.thresholdName)]] := by rfl

/-- A lexical threshold is left alone. -/
example : WaitCut.hoistThresholds [dd334 (.ident `cached_channel_tail_idx)] =
    [dd334 (.ident `cached_channel_tail_idx)] := by rfl

/-! ### F2b refusals -/

/-- The hoisted threshold is still checked: a bound value outside int32 is refused. -/
example : (match (Cursor.start rewritten hoisted334 signals).cutAfter ctx layout
      {rewritten with names := (WaitCut.thresholdName, .integer (2^31)) :: rewritten.names} with
      | .error "wait threshold outside int32" => Bool.true
      | _ => Bool.false) = Bool.true := by
  rfl'

/-- A hoisted negative threshold of `wait_eq` is refused, as for a lexical one (DL-112). -/
example : (match (Cursor.start rewritten (WaitCut.hoistThresholds [.invoke `T.wait_eq
        [.pos headWord, .pos (cell `cached_channel_tail_idx)]]) signals).cutAfter ctx layout
      {rewritten with names := (WaitCut.thresholdName, .integer (-3)) :: rewritten.names} with
      | .error "negative wait threshold never holds" => Bool.true
      | _ => Bool.false) = Bool.true := by
  rfl'

/-- A wait nested in a branch is not hoisted (top level only), so the cursor still refuses it. -/
example : WaitCut.hoistThresholds [.branch (.ident `c) [dd334 (cell `cached_channel_tail_idx)] []] =
    [.branch (.ident `c) [dd334 (cell `cached_channel_tail_idx)] []] := by rfl

/-- **Mutation guard.** If the binding were placed after the wait, the cut would see an
unbound threshold name: it is refused, so `hoisted334_eq` fixes the order. -/
example : (match (Cursor.start rewritten [dd334Bound,
        .assign (.variable WaitCut.thresholdName) threshold334] signals).cutAfter ctx layout rewritten with
      | .error _ => Bool.true
      | _ => Bool.false) = Bool.true := by
  rfl'

/-! ## Mutation -/

/-- **Mutation.** Without the peer operand, the `DD:334` wait stays on rank 1, which is not the
`DD:334` event. -/
example :
    cut input (.invoke `T.wait_ge [.pos headWord, .pos (.integer 8)]) =
      .ok (thread, .wait (.word ⟨.global 1, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire), some []) ∧
    (Event.wait (.word ⟨.global 1, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire) : Event) ≠
      .wait (.word ⟨.global 2, ⟨"channel_head_idx"⟩, 5⟩) .ge 8 (.atomic .sys .acquire) := by
  refine ⟨by rfl', by decide⟩

#axiomsClean VeriTile.TileLang.Scale.WaitCut.threshold_holds
#axiomsClean VeriTile.TileLang.Scale.WaitCut.strings_deepEP
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveWait_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveWait_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveWait_readFree
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dd334_rewritten
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dc175_rewritten
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_wait_eq
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_wait_ne
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_wait_ge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_wait_le
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_wait_gt
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_wait_lt
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dd334_cut
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dd334_negative
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dd431_cut
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dd431_pin
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dc175_cut

#axiomsClean VeriTile.TileLang.Scale.WaitCut.hoistThresholds_wait
#axiomsClean VeriTile.TileLang.Scale.WaitCut.hoistThresholds_keep
#axiomsClean VeriTile.TileLang.Scale.WaitCut.expectedOf_setExpected_pos
#axiomsClean VeriTile.TileLang.Scale.WaitCut.thresholdName_lexical
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.hoisted334_eq
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.hoisted334_split
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dd334_hoisted_cut
#axiomsClean VeriTile.Tests.TileLangScaleWaitCut.dc175_hoisted_cut

end VeriTile.Tests.TileLangScaleWaitCut
