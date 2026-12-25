import VeriTile.TileLang.Exec.SegmentSeq
import VeriTile.Dist.Frontend.SignalRegion
import VeriTile.TileLang.Scale.CursorEvent
import VeriTile.TileLang.DSL.Elab
import VeriTile.TileLang.Scale.SyncCut
import VeriTile.TileLang.Scale.BlocksCut
import VeriTile.TileLang.Scale.MemCut
import VeriTile.TileLang.Scale.WaitCut
import VeriTile.TileLang.Scale.PutCut
import VeriTile.TileLang.Scale.PutVecCut
import VeriTile.TileLang.Scale.PutBlockCut

/-! UNSIGNED (#2637). CTA or thread cursor for a specialized TileScale statement stream.
A cut retains the source site for lowering, not an event inferred from its name.
The caller supplies the current memory on every visit. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- An indexed RMW result. The local write runs at the start of the next
segment, once Fire has provided the old word. `.nat` stores its unsigned bits. -/
structure LocalWord where
  dst : Addr
  value : BitVec 32

namespace LocalWord

def cell (x : LocalWord) : VeriTile.Triton.MemCell := .of .nat x.value.toNat

private def store (x : LocalWord) : Fx where
  run f := .ok { f with memory := f.memory.putCell x.dst x.cell }
  reads _ := ∅
  writes _ := {x.dst}

open private within_putCell sameLocal_applyWrite applyWrite_agree from VeriTile.TileLang.Exec.Footprint in
private theorem store_sound {ctx : Worker} (x : LocalWord) (hv : ViewName.Visible ctx.agent x.dst) :
    x.store.Sound ctx where
  keeps _ _ hs h := by cases h; exact hs
  frame f _ h p hp := by cases h; exact DistState.cell_putCell_ne _ hp _
  within _ _ _ h := by cases h; exact within_putCell hv _
  determine f σ _ hl := by
    refine ⟨rfl, rfl, fun g h => ?_⟩
    cases h
    exact ⟨σ.putCell x.dst x.cell, rfl, applyWrite_agree (some (x.dst, x.cell)) _ _,
      sameLocal_applyWrite hl (some (x.dst, x.cell))⟩

def writeback (ctx : Worker) (pending : Option LocalWord) : Fx :=
  match pending with
  | none => Fx.ok
  | some x => match ctx.thread with
    | some (_, t) => if x.dst.space = .local ctx.cta t then x.store
        else Fx.fail "foreign atomic result cell"
    | none => Fx.fail "atomic result needs a thread"

theorem writeback_sound (ctx : Worker) (pending : Option LocalWord) :
    (writeback ctx pending).Sound ctx := by
  unfold writeback
  split
  · exact Fx.ok_sound _
  split
  · split
    · apply store_sound
      rw [ViewName.visible_iff_accessible]
      simp_all [Accessible, Worker.agent]
    · exact Fx.fail_sound _ _
  · exact Fx.fail_sound _ _

end LocalWord

/-- UNSIGNED (#2664). A finite tail of resolved cuts. A copy cannot issue
its store before the load has returned the value to forward. -/
inductive Cursor.Action where
  | copy (src dst : Addr)
  | issue (e : Event) (data : AccessValue := .noValue)

/-- Lexical state and an optional returned word cross a communication site.
The terminal resolver receives no pre-event memory snapshot. -/
structure Cursor where
  names : List (Name × Expr.Scalar)
  fixed : List Name
  floats : Option Expr.Floats
  todo : List Statement
  signals : List Name := []
  pending : Option LocalWord := none
  /-- A source lowerer may attach a terminal sequence after the entire local
  prefix. Its resolver sees the post-prefix bindings with memory erased. -/
  terminal : Option (Expr.Frame → Except String (List Cursor.Action)) := none

namespace Cursor

def start (f : Expr.Frame) (code : List Statement) (signals : List Name := []) : Cursor :=
  ⟨f.names, f.fixed, f.floats, code, signals, none, none⟩

def frame (p : Cursor) (σ : DistState) : Expr.Frame :=
  ⟨σ, p.names, p.fixed, p.floats⟩

/-- Classify the cut only. Admission and argument checking belong to the
primitive's lowerer. A local copy without a peer stays in the segment. -/
def site (signals : List Name) : Statement → Bool
  | .branch cond .. | .whileLoop cond _ => (Params.valueRefs cond).any signals.contains
  | .assign _ (.call `T.atom_add _) | .assign _ (.call `atom_add _) => Bool.true
  | .invoke `T.copy args => args.any fun
      | .keyword n _ => n == `src_pe || n == `dst_pe
      | _ => Bool.false
  | s@(.invoke n _) => Elab.isSyncCall s ||
      [`T.ld, `T.st, `T.atom_add, `T.atomic_add, `T.put_block, `T.put_warp,
       `T.wait_eq, `T.wait_ne, `T.wait_ge, `T.wait_le, `T.wait_gt, `T.wait_lt,
       `T.multimem_ld_reduce, `T.multimem_st, `T.barrier_blocks, `T.sync_blocks].contains n
  | _ => Bool.false

def code (p : Cursor) := p.todo.takeWhile fun s => !site p.signals s

def rest (p : Cursor) := p.todo.dropWhile fun s => !site p.signals s

/-- A local loop or branch cannot hide a communication site, even on an untaken
path. A signal branch itself ends the segment and is handled by the cut. -/
def localPrefix (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (site p.signals) p.code then
    .error "nested communication site inside local control flow"
  else .ok p.code

/-- The library defaults to the executor's `libraryAt` (F10b, #2804). -/
noncomputable def effect (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match p.localPrefix with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

theorem effect_sound {ctx : Worker} (p : Cursor) (ha : AllocsScoped ctx) :
    (p.effect ctx).Sound ctx := by
  unfold effect
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound ctx (contractsSound ctx) ha _)

noncomputable def segment (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Segment :=
  (p.effect ctx lib).segment ctx (p.frame (.single default))

theorem segment_sound {ctx : Worker} {p : Cursor} (ha : AllocsScoped ctx)
    (hs : Expr.Scoped ctx.agent p.names) : (p.segment ctx).FootprintSound :=
  (p.effect_sound ha).segment (p.frame (.single default)) hs

/-- Recover the full post-segment frame from the *pre*-segment state. A
failure is distinct from reaching the end of a successful source stream. -/
noncomputable def after (ctx : Worker) (p : Cursor) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Except String Expr.Frame :=
  (p.effect ctx lib).run (p.frame σ)

theorem after_memory (ctx : Worker) (p : Cursor) (σ : DistState) :
    (p.segment ctx).run σ = (p.after ctx σ).toOption.map (·.memory) := rfl

/-- The continuation sees identical scalar bindings, regions, fixed names and
floating semantics when the segment's input reads and agent-local state agree. -/
theorem after_determine {ctx : Worker} {p : Cursor} (ha : AllocsScoped ctx)
    {σ τ : DistState} (hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) {f : Expr.Frame}
    (h : p.after ctx σ = .ok f) :
    ∃ υ, p.after ctx τ = .ok {f with memory := υ} ∧
      DistState.AgreesOn ((p.segment ctx).writes σ) f.memory υ ∧
      DistState.SameLocal ctx.agent f.memory υ := by
  have hs := p.effect_sound ha
  unfold after at h ⊢
  exact (hs.determine (p.frame σ) τ hag hl).2.2 f h

/-- The head of `rest` is the unevaluated communication site. The tail starts
in the recovered lexical environment. Lowering and scheduling are separate. -/
noncomputable def next (ctx : Worker) (p : Cursor) (σ : DistState) :
    Except String (Option (Statement × Cursor)) := do
  let f ← p.after ctx σ
  match p.rest with
  | [] => return none
  | s :: ss => return some (s, start f ss p.signals)

theorem next_determine {ctx : Worker} {p : Cursor} (ha : AllocsScoped ctx)
    {σ τ : DistState} (hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) {f : Expr.Frame}
    (h : p.after ctx σ = .ok f) : p.next ctx τ = p.next ctx σ := by
  obtain ⟨υ, hυ, -⟩ := after_determine ha hag hl h
  simp only [next, h, hυ, bind, Except.bind]
  cases p.rest <;> rfl

/-- Resolve a projected signed flag in a temporary frame containing only the
event's result. Even for an indirect subscript, accept only an expression
whose complete read footprint is the single resolved address. -/
noncomputable def guardValue (q : Cursor) (p : Addr) (reading : Frontend.SignalRegion.Reading)
    (cond : Value) (old : VeriTile.Triton.MemCell) : Except String Bool := by
  classical
  exact do
    let cell ← reading.toStorage "guard" old
    let f := q.frame ((DistState.single default).putCell p cell)
    unless Expr.evalReads f cond = {p} do throw "guard must read exactly one signal word"
    let .boolean b ← Expr.eval f cond | throw "expected a boolean guard"
    return b

/-- Reconstructing a one-word guard from the reported load is exact on
any typed memory in which that word has the returned storage value. -/
theorem guardValue_of_eval (q : Cursor) (p : Addr) (reading : Frontend.SignalRegion.Reading)
    (cond : Value) (old : VeriTile.Triton.MemCell) (σ : DistState) (b : Bool)
    (hread : reading.toStorage "guard" old = .ok (σ.cell p))
    (hone : Expr.evalReads (q.frame σ) cond = {p})
    (heval : Expr.eval (q.frame σ) cond = .ok (.boolean b)) :
    q.guardValue p reading cond old = .ok b := by
  let τ := (DistState.single default).putCell p (σ.cell p)
  have hag : DistState.AgreesOn (Expr.evalReads (q.frame σ) cond) σ τ := by
    rw [hone]
    intro x hx
    obtain rfl : x = p := hx
    simp [τ]
  obtain ⟨hv, hr⟩ := Expr.eval_congr (q.frame σ) τ cond hag
  have hv' : Expr.eval (q.frame τ) cond = .ok (.boolean b) := hv.trans heval
  have hr' : Expr.evalReads (q.frame τ) cond = {p} := hr.trans hone
  simp only [guardValue, hread, bind, Except.bind, ← show τ =
    (DistState.single default).putCell p (σ.cell p) from rfl, hr', if_true, pure, Except.pure, hv']

/-- A resolved signal guard consumes one load. A successful loop iteration
returns to the same source guard, so the next test has a new load. Only a
unit-increment scalar counter against an indexed signal bound is admitted. -/
noncomputable def guardCut (q : Cursor) (s : Statement) (a : Agent) (p : Addr)
    (reading : Frontend.SignalRegion.Reading) (mode : Dist.Mode) :
    Except String (Next (Except String Cursor)) := do
  unless site q.signals s do throw "undeclared signal guard"
  let (cond, yes, no) ← match s with
    | .branch cond yes no => pure (cond, yes, no)
    | .whileLoop cond body => do
      let .binary .lt (.ident i) (.index n _) := cond | throw "expected a counter signal guard"
      unless q.signals.contains n do throw "expected a signal bound"
      let _ ← counterShape (.binary .lt (.ident i) (.integer 0)) body
      pure (cond, body ++ [s], [])
    | _ => throw "expected a signal guard"
  return CursorEvent.signalGuard a p mode (q.guardValue p reading cond) fun b =>
    .ok {q with todo := (if b then yes else no) ++ q.todo}

/-- A statement discards the old word. A scalar binding gets the actual
old word in the supported int32 range. The event layer retains all 32 bits.
Indexed destinations are resolved separately by resolveAtom. -/
noncomputable def atomCut (q : Cursor) (s : Statement) (a : Agent) (p : Addr)
    (scope sem : String) (delta : BitVec 32) :
    Option (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.atom_add _ => CursorEvent.atomAdd a p scope sem delta fun _ => .ok q
  | .assign (.variable n) (.call `T.atom_add _) =>
    CursorEvent.atomAdd a p scope sem delta fun old => do
      unless old.toNat < 2^31 do throw "atom_add result outside signed int32"
      let f ← Expr.step (q.frame (.single default)) (.assign (.variable n) (.integer old.toNat))
      return start f q.todo q.signals
  | _ => none

/-! ## Source-resolved cuts (#2648) -/

open private atomAddSig scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted

/-- Resolve one cell using the continuation's bindings. Indices must already
be scalar expressions: a memory operand needs its own segment or cut. -/
private noncomputable def wordAt (q : Cursor) (v : Value) : Except String Expr.Region := do
  let .index n cs := v | throw "expected an indexed word"
  unless q.signals.contains n do throw "expected a declared signal"
  unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do
    throw "expected scalar signal indices"
  let some (.region view) := q.names.lookup n | throw "unbound signal"
  let r ← view.select (← Expr.subscripts (q.frame (.single default)) cs)
  unless r.axes.isEmpty && (r.dtype == .int || r.dtype == .nat) do throw "expected one integer signal cell"
  return r

/-- The syntax checker and the cursor share Python argument binding. The
defaults are the ones in TileScale 71e71457, comm.py:122. -/
private noncomputable def resolveAtom (q : Cursor) (s : Statement) (a : Agent) (args : List Argument)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) := do
  unless atomAddSig.binds args do throw "invalid atom_add arguments"
  let some target := scaleArg? args `target 0 | throw "missing atom_add target"
  let some value := scaleArg? args `value 1 | throw "missing atom_add value"
  let .string scope := (scaleArg? args `scope 2).getD (.string "gpu")
    | throw "expected a literal atom_add scope"
  let .string sem := (scaleArg? args `sem 3).getD (.string "relaxed")
    | throw "expected a literal atom_add order"
  let r ← q.wordAt target
  if r.int64 then throw "expected a 32-bit atom_add target"
  -- The uint32 source region supplies the word type. Reading.int32 is the
  -- signed counting projection and cannot represent the upper half.
  if r.dtype == .nat then
    unless (layout r.base).isNone do throw "uint32 conflicts with a signed signal layout"
  else
    unless layout r.base = some .int32 do throw "signal layout mismatch"
  unless (Params.valueNames value).isEmpty do throw "expected a scalar atom_add value"
  let .integer delta ← Expr.eval (q.frame (.single default)) value
    | throw "expected an integer atom_add value"
  if let .assign (.unpack _) _ := s then throw "atom_add cannot unpack its result"
  let word := BitVec.ofInt 32 delta
  if let .assign (.index n cs) _ := s then
    let .thread c _ t := a | throw "atomic result needs a thread"
    unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do throw "expected scalar result indices"
    let some (.region dst) := q.names.lookup n | throw "unbound atomic result buffer"
    let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) cs)
    unless slot.axes.isEmpty && slot.dtype == .nat && slot.base.space == .local c t do
      throw "expected a thread-private uint32 result cell"
    let some cut := CursorEvent.atomAdd a r.base scope sem word (fun old =>
        .ok {q with pending := some ⟨slot.base, old⟩})
      | throw "unsupported atom_add order or scope"
    return cut
  let some cut := q.atomCut s a r.base scope sem word
    | throw "unsupported atom_add order, scope or destination"
  return cut

/-- The plain indexed guard carries no acquire annotation. Resolve its sole
signal operand and verify the declared storage width before emitting the load. -/
private noncomputable def resolveGuard (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (cond : Value) :
    Except String (Next (Except String Cursor)) := do
  let target ← match cond with
    | .binary _ x@(.index ..) y => do
      unless (Params.valueNames y).isEmpty do throw "guard needs one word"
      pure x
    | .binary _ x y@(.index ..) => do
      unless (Params.valueNames x).isEmpty do throw "guard needs one word"
      pure y
    | _ => throw "expected a comparison with one indexed signal"
  let r ← q.wordAt target
  if r.dtype == .nat then throw "uint32 guard requires an explicit conversion"
  let reading := if r.int64 then Frontend.SignalRegion.Reading.int64 else .int32
  unless layout r.base = some reading do throw "signal layout mismatch"
  q.guardCut s a r.base reading .plain

/-! ## `T.ld` and `T.st` cuts (#2804 F1) -/

/-- One int32 cell of a bound buffer, with lexical indices only. -/
noncomputable def memCell (q : Cursor) (v : Value) : Except String Expr.Region := do
  let .index n cs := v | throw "expected an indexed cell"
  unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do throw "expected scalar cell indices"
  let some (.region view) := q.names.lookup n | throw "unbound buffer"
  let r ← view.select (← Expr.subscripts (q.frame (.single default)) cs)
  unless r.axes.isEmpty && r.dtype == .int && !r.int64 do throw "expected one int32 cell"
  return r

/-- A PE operand, evaluated from lexical bindings only. -/
noncomputable def peArg (q : Cursor) : Option Value → Except String (Option Int)
  | none => .ok none
  | some v => do
    unless (Params.valueNames v).isEmpty do throw "expected a scalar peer operand"
    let .integer k ← Expr.eval (q.frame (.single default)) v | throw "expected an integer peer operand"
    return some k

/-- `T.st(dst, value, scope="gpu", sem="weak", na=False, dst_pe=-1)` (comm.py, 71e71457):
one store of the resolved cell. The value is lexical; the continuation is unchanged. A
declared signal word gets its counting-view cell (`MemCut.signalCell`, #2804 F1c). -/
noncomputable def resolveSt (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  unless (TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args) do
    throw "invalid st arguments"
  let some dst := scaleArg? args `dst 0 | throw "missing st destination"
  let some value := scaleArg? args `value 1 | throw "missing st value"
  let .string scope := (scaleArg? args `scope 2).getD (.string "gpu") | throw "expected a literal st scope"
  let .string sem := (scaleArg? args `sem 3).getD (.string "weak") | throw "expected a literal st order"
  unless MemCut.naLiteral (scaleArg? args `na 4) do throw "expected a literal st na"
  unless (Params.valueNames value).isEmpty do throw "st value reads memory"
  let r ← q.memCell dst
  let p ← MemCut.peer a q.names r.base (← q.peArg (scaleArg? args `dst_pe 5))
  -- #2804 F1c: a declared signal word is stored in its counting view.
  let signal := match dst with | .index n _ => q.signals.contains n | _ => Bool.false
  let cell ← (if signal then MemCut.signalCell else MemCut.storeCell)
    (← Expr.eval (q.frame (.single default)) value)
  let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf q.names) .st scope sem (MemCut.args a p)
    | throw "unsupported st order or scope"
  return .emitGroup ⟨a, e, .store cell⟩ [] fun _ => .ok q

/-- `T.ld(src, value, scope="gpu", sem="weak", na=False, nc=False, src_pe=-1)`: one load
of the resolved cell. The continuation first assigns the returned int32 to the
thread-private destination cell, in its next segment, as a source assignment. -/
noncomputable def resolveLd (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  unless (TileSignature.binds ⟨[`src, `value, `scope, `sem, `na, `nc, `src_pe], 2, 7⟩ args &&
      ncDefaultsOK args) do throw "invalid ld arguments"
  let some src := scaleArg? args `src 0 | throw "missing ld source"
  let some (.index n cs) := scaleArg? args `value 1 | throw "expected an indexed ld destination"
  let .string scope := (scaleArg? args `scope 2).getD (.string "gpu") | throw "expected a literal ld scope"
  let .string sem := (scaleArg? args `sem 3).getD (.string "weak") | throw "expected a literal ld order"
  let nc ← match scaleArg? args `nc 5 with
    | none | some (.boolean Bool.false) => pure Bool.false
    | some (.boolean Bool.true) => pure Bool.true
    | _ => throw "expected a literal nc"
  unless MemCut.naLiteral (scaleArg? args `na 4) do throw "expected a literal ld na"
  let .thread c _ t := a | throw "ld result needs a thread"
  let slot ← q.memCell (.index n cs)
  unless slot.base.space == .local c t do throw "expected a thread-private ld destination"
  let r ← q.memCell src
  let p ← MemCut.peer a q.names r.base (← q.peArg (scaleArg? args `src_pe 6))
  let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf q.names) (.ld nc) scope sem (MemCut.args a p)
    | throw "unsupported ld order or scope"
  return .emitGroup ⟨a, e, .noValue⟩ [] fun
    | [some cell] => do
      let v ← MemCut.loadValue cell
      return {q with todo := .assign (.index n cs) v :: q.todo}
    | _ => .error "expected a single ld result"

/-! ## `T.wait_*` cuts (#2804 F2) -/

/-- `T.wait_<rel>(value, expected, peer=-1, *, scope, semantics)`: one wait on a declared int32
signal word in its counting view, moved to the peer. `WaitCut` gives the pin reading and the
natural threshold. Both pins remap the word unless the peer operand is the literal `-1`. -/
noncomputable def resolveWait (q : Cursor) (a : Agent) (rel : Comm.Relation) (args : List Argument)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) := do
  unless (TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩ args &&
      (args.drop 3).all fun | .keyword .. => Bool.true | _ => Bool.false) do
    throw "invalid wait arguments"
  let some word := scaleArg? args `value 0 | throw "missing wait word"
  let some expected := scaleArg? args `expected 1 | throw "missing wait threshold"
  let (scope, sem) ← WaitCut.strings q.names rel (scaleArg? args `scope 3) (scaleArg? args `semantics 4)
  unless (Params.valueNames expected).isEmpty do throw "wait threshold reads memory"
  let .integer e ← Expr.eval (q.frame (.single default)) expected | throw "expected an integer wait threshold"
  let (r, n) ← WaitCut.threshold rel e
  let w ← q.wordAt word
  unless w.dtype == .int && !w.int64 do throw "expected an int32 signal word"
  let peerArg := scaleArg? args `peer 2
  let pe ← q.peArg peerArg
  -- Matched, not compared: the derived `BEq Value` does not reduce in the kernel.
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let p ← MemCut.peer a q.names w.base pe
  unless layout p = some .int32 do throw "signal layout mismatch"
  let some (.events [e]) := Comm.lowerWait r scope sem {MemCut.args a p with value := n}
    | throw "unsupported wait scope or semantics"
  return .emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok q

/-! ## `T.put_warp` cut (#2804 F3) -/

/-- `T.put_warp(src, dst, size, dst_pe=-1, unroll_factor=4, enable_aggressive_vectorize=False)`
(`tilelang/language/distributed/common.py` at `9ba8a605`): the source range on this rank and the
destination range, moved to the peer. `size` and `unroll_factor` are template arguments of
`cp_warp`, so they must be literals; the unroll factor changes only the order (DL-113). The
vectorized copy is refused. The two ranges must be disjoint. -/
noncomputable def putPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String PutCut.Plan := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `dst_pe, `unroll_factor,
      `enable_aggressive_vectorize], 3, 6⟩ args) do throw "invalid put_warp arguments"
  match scaleArg? args `enable_aggressive_vectorize 5 with
    | none | some (.boolean Bool.false) => pure ()
    | some (.boolean Bool.true) => throw "vectorized put_warp is not modelled (DL-113)"
    | some _ => throw "expected a literal enable_aggressive_vectorize"
  match scaleArg? args `unroll_factor 4 with
    | none => pure ()
    | some (.integer u) => unless 0 < u do throw "expected a positive unroll factor"
    | some _ => throw "expected a literal unroll factor"
  let some src := scaleArg? args `src 0 | throw "missing put_warp source"
  let some dst := scaleArg? args `dst 1 | throw "missing put_warp destination"
  let some (.integer n) := scaleArg? args `size 2 | throw "expected a literal put_warp size"
  let s ← PutCut.range (q.frame (.single default)) src n
  let d ← PutCut.range (q.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "put_warp source and destination dtypes differ"
  unless PutCut.supported s.dtype do throw "unsupported put_warp dtype"
  let s0 ← MemCut.peer a q.names s.base none
  let peerArg := scaleArg? args `dst_pe 3
  let pe ← q.peArg peerArg
  -- `PutOpNode::is_distributed`: only the literal `-1` is local.
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let d0 ← MemCut.peer a q.names d.base pe
  unless PutCut.disjoint s0 d0 n do throw "put_warp ranges are not disjoint"
  return ⟨s0, d0, n⟩

/-- The call stays at the head, with event `k` next and the pending loaded value `v`. -/
def putNext (q : Cursor) (s : Statement) (k : Nat) (v : Option Expr.Scalar) : Cursor :=
  {q with names := PutCut.bind k v (PutCut.clear q.names), todo := s :: q.todo}

/-- After the lane's last store: no reserved binding, and the rest resumes. -/
def putDone (q : Cursor) : Cursor := {q with names := PutCut.clear q.names}

/-- One event of thread `t`'s pairs, lane `t % 32`. The plan is resolved from the bindings
without the reserved ones, so it is the same at every event of the call. -/
noncomputable def resolvePutWarp (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "put_warp needs a thread agent"
  let P ← q.putDone.putPlan a args
  PutCut.step a P (t % 32) (← PutCut.stepOf q.names) (q.names.lookup PutCut.valueName)
    (q.putNext s) q.putDone

/-! ## Vectorized `T.put_warp` cut (#2804 F3b) -/

/-- The `size` operand: a literal, or a launch binder bound to a natural (the #2580 admission
style: the caller binds the factory constant, here `hidden`, and no statement can rebind it). -/
noncomputable def putSize (q : Cursor) : Option Value → Except String Nat
  | some (.integer n) => .ok n
  | some (.ident h) =>
    if h ∈ q.fixed then
      match q.names.lookup h with
      | some (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative put_warp size"
      | _ => .error "unbound put_warp size"
    else .error "unbound put_warp size"
  | _ => .error "expected a literal or launch-bound put_warp size"

/-- `putPlan` for `enable_aggressive_vectorize=True` (`cp_warp<N, U, true>`, `copy.h:230–242`):
the plan and the chunk length `16 / sizeof(dtype)`. The size must be a whole number of chunks
and both start offsets chunk-aligned; the region bases are assumed 16-byte aligned (DL-157). -/
noncomputable def putPlanVec (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (PutCut.Plan × Nat) := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `dst_pe, `unroll_factor,
      `enable_aggressive_vectorize], 3, 6⟩ args) do throw "invalid put_warp arguments"
  match scaleArg? args `unroll_factor 4 with
    | none => pure ()
    | some (.integer u) => unless 0 < u do throw "expected a positive unroll factor"
    | some _ => throw "expected a literal unroll factor"
  let some src := scaleArg? args `src 0 | throw "missing put_warp source"
  let some dst := scaleArg? args `dst 1 | throw "missing put_warp destination"
  let n ← q.putSize (scaleArg? args `size 2)
  let s ← PutCut.range (q.frame (.single default)) src n
  let d ← PutCut.range (q.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "put_warp source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported vectorized put_warp dtype"
  unless n % c = 0 do throw "vectorized put_warp size is not a multiple of 16 bytes"
  let s0 ← MemCut.peer a q.names s.base none
  let peerArg := scaleArg? args `dst_pe 3
  let pe ← q.peArg peerArg
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let d0 ← MemCut.peer a q.names d.base pe
  unless s0.offset % c = 0 && d0.offset % c = 0 do throw "vectorized put_warp range is not 16-byte aligned"
  unless PutCut.disjoint s0 d0 n do throw "put_warp ranges are not disjoint"
  return (⟨s0, d0, n⟩, c)

/-- One event of thread `t`'s pairs: element `PutVec.elem c (t % 32) (k / 2)`, in the chunks of
lane `t % 32`. The reserved bindings and the resumption are those of `resolvePutWarp`. -/
noncomputable def resolvePutWarpVec (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "put_warp needs a thread agent"
  let (P, c) ← q.putDone.putPlanVec a args
  PutVec.step a P c (t % 32) (← PutCut.stepOf q.names) (q.names.lookup PutCut.valueName)
    (q.putNext s) q.putDone

/-! ## `T.put_block` cut (#2774) -/

/-- `T.put_block(src, dst, size, dst_pe=-1)` (`tilelang/language/distributed/common.py` at
`71e71457`, lowered to `tl::cp_block<size>`): the source range on this rank, the destination
range moved to the peer, and the chunk length `16 / sizeof(dtype)`. `size` is a template
argument, so it is a literal or a launch-bound natural, and positive. Both start offsets must
be chunk-aligned (the bases are assumed 16-byte aligned, `PutBlockCut`), and the two ranges
disjoint. -/
noncomputable def putBlockPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (PutCut.Plan × Nat) := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩ args) do
    throw "invalid put_block arguments"
  let some src := scaleArg? args `src 0 | throw "missing put_block source"
  let some dst := scaleArg? args `dst 1 | throw "missing put_block destination"
  let n ← q.putSize (scaleArg? args `size 2)
  unless 0 < n do throw "put_block size must be positive"
  let s ← PutCut.range (q.frame (.single default)) src n
  let d ← PutCut.range (q.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "put_block source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported put_block dtype"
  let s0 ← MemCut.peer a q.names s.base none
  let peerArg := scaleArg? args `dst_pe 3
  let pe ← q.peArg peerArg
  -- `PutOpNode::is_distributed`: only the literal `-1` is local.
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let d0 ← MemCut.peer a q.names d.base pe
  unless s0.offset % c = 0 && d0.offset % c = 0 do throw "put_block range is not 16-byte aligned"
  unless PutCut.disjoint s0 d0 n do throw "put_block ranges are not disjoint"
  return (⟨s0, d0, n⟩, c)

/-- One event of thread `t`'s elements (`PutBlockCut.owner`) in a block of
`SyncCut.threadsOf` threads. The reserved bindings and the resumption are those of
`resolvePutWarp`. -/
noncomputable def resolvePutBlock (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "put_block needs a thread agent"
  let B ← SyncCut.threadsOf q.names
  unless t < B do throw "put_block thread outside the block"
  let (P, c) ← q.putDone.putBlockPlan a args
  PutBlockCut.step a P (PutBlockCut.elems B c P.size t) (← PutCut.stepOf q.names)
    (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone

/-- #2804 F5. `T.sync_threads()` is the two events of the signed D8 row: the
arrival, then the return. Between them the same statement stays at the head of
the continuation, so the return is resolved at that site after an empty segment.
Only the barrier phase binding changes. -/
def barrierNext (q : Cursor) (s : Statement) (k : Nat) : Cursor :=
  {q with names := (SyncCut.phaseName, .integer (k + 1)) :: q.names
          todo := if k % 2 = 0 then s :: q.todo else q.todo}

def resolveBlockBarrier (q : Cursor) (s : Statement) (a : Agent) :
    Except String (Next (Except String Cursor)) := do
  let threads ← SyncCut.threadsOf q.names
  let k ← SyncCut.phaseOf q.names
  let e ← SyncCut.blockEvent a threads k
  return .emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok (q.barrierNext s k)

/-- #2804 F4. A block rendezvous on the barrier tensor `n` is two events, the arrival
and then the return. Between them the same statement stays at the head of the
continuation. Only the rendezvous phase binding of `n` changes. -/
def rendezvousNext (q : Cursor) (s : Statement) (n : Name) (k : Nat) : Cursor :=
  {q with names := (BlocksCut.phaseName n, .integer (k + 1)) :: q.names
          todo := if k % 2 = 0 then s :: q.todo else q.todo}

/-- The checked operands of a rendezvous call on the barrier tensor `n`. -/
def rendezvousSite (q : Cursor) (a : Agent) (n : Name) : Except String BlocksCut.Site :=
  match q.names.lookup n with
  | some (.region view) =>
    match view.axes, view.dtype, view.int64 with
    | [⟨extent, stride⟩], .int, Bool.false =>
      if view.base.space = .global a.rankOf ∧ a.rankOf < extent then do
        let key ← BlocksCut.natOf q.names (BlocksCut.keyName n) "key"
        let count ← BlocksCut.countOf q.names n
        let phase ← BlocksCut.phaseOf q.names n
        let peers ← BlocksCut.peers a extent
        return ⟨view, extent, stride, key, count, phase, peers⟩
      else .error "expected this rank's rendezvous barrier"
    | _, _, _ => .error "expected a one-dimensional int32 rendezvous barrier"
  | _ => .error "unbound rendezvous barrier"

/-- #2804 F21. Binds the number of word releases issued on `n` in the current round. -/
def withWords (q : Cursor) (n : Name) (j : Nat) : Cursor :=
  {q with names := (BlocksCut.wordsName n, .integer j) :: q.names}

/-- #2804 F21. After word release `j` the same statement stays at the head of the
continuation, at the same phase. -/
def wordNext (q : Cursor) (s : Statement) (n : Name) (j : Nat) : Cursor :=
  {q.withWords n (j + 1) with todo := s :: q.todo}

/-- `T.sync_blocks(n)` (`release = false`) and `T.barrier_blocks(n)` (`release = true`).
The key and the epoch count are per tensor `n`, so both calls on one tensor share them.
Before its arrival, `T.barrier_blocks` releases into the words of `n` (DL-140), one word per
group (#2804 F21). -/
def resolveRendezvous (q : Cursor) (s : Statement) (a : Agent) (release : Bool) (n : Name) :
    Except String (Next (Except String Cursor)) := do
  let x ← q.rendezvousSite a n
  let j := BlocksCut.wordsOf q.names n
  match x.nextRelease a release j with
  | some m => return .emitGroup m [] fun _ => .ok (q.wordNext s n j)
  | none =>
    let e ← BlocksCut.roundEvent release a x.view.base x.key x.count x.phase
    return .emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok ((q.rendezvousNext s n x.phase).withWords n 0)

/-- The caller supplies the physical layout and actor only. The source and
lexical continuation determine the word, delta, scope and order. -/
noncomputable def resolveCut (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.atom_add args | .assign _ (.call `T.atom_add args)
  | .assign _ (.call `atom_add args) => q.resolveAtom s a args layout
  | .branch cond .. | .whileLoop cond _ => q.resolveGuard s a layout cond
  | .invoke `T.st args => q.resolveSt a args
  | .invoke `T.ld args => q.resolveLd a args
  | .invoke `T.wait_eq args => q.resolveWait a .eq args layout
  | .invoke `T.wait_ne args => q.resolveWait a .ne args layout
  | .invoke `T.wait_ge args => q.resolveWait a .ge args layout
  | .invoke `T.wait_le args => q.resolveWait a .le args layout
  | .invoke `T.wait_gt args => q.resolveWait a .gt args layout
  | .invoke `T.wait_lt args => q.resolveWait a .lt args layout
  | .invoke `T.put_warp args =>
    if PutVec.vectorized (scaleArg? args `enable_aggressive_vectorize 5) then q.resolvePutWarpVec s a args
    else q.resolvePutWarp s a args
  | .invoke `T.put_block args => q.resolvePutBlock s a args
  | .invoke `T.sync_threads [] => q.resolveBlockBarrier s a
  -- DL-110: the named form has only the unsigned #1557 reading.
  | .invoke `T.sync_threads (_ :: _) => .error "named sync_threads has no signed reading"
  | .invoke `T.sync_blocks [.pos (.ident n)] | .invoke `T.sync_blocks [.keyword `barrier (.ident n)] =>
    q.resolveRendezvous s a Bool.false n
  | .invoke `T.barrier_blocks [.pos (.ident n)] | .invoke `T.barrier_blocks [.keyword `barrier (.ident n)] =>
    q.resolveRendezvous s a Bool.true n
  | _ => .error "unsupported communication site"

/-- A resumed tail has no local prefix to replay. -/
def resumeActions (ops : List Action) : Cursor :=
  {names := [], fixed := [], floats := none, todo := [], terminal := some fun _ => .ok ops}

def emitActions (a : Agent) : List Action → Next (Except String Cursor)
  | [] => .finish
  | .issue e v :: tail => .emitGroup ⟨a, e, v⟩ [] fun _ => .ok (resumeActions tail)
  | .copy p q :: tail => .emitGroup ⟨a, .access .load p .plain, .noValue⟩ [] fun
    | [some v] => .ok (resumeActions (.issue (.access .store q .plain) (.store v) :: tail))
    | _ => .error "put_block needs exactly one load result"

/-- Resolve only the first site after the local prefix. The result has no
dependence on the template's memory: `start` retains only lexical state. -/
noncomputable def cutAfter (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.rest with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCut s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve {f with memory := .single default}
    return emitActions ctx.agent ops

/-- A refused site must also fail its segment. Otherwise an unrepresentable
next event could be mistaken for successful termination. -/
noncomputable def checkedEffect (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effect ctx lib) (Fx.cond (p.cutAfter ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

theorem checkedEffect_sound {ctx : Worker} (p : Cursor) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffect ctx layout).Sound ctx :=
  Fx.seq_sound (p.effect_sound ha) (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩)
    (fun _ _ => Fx.ok_sound _))

theorem checked_run (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ : DistState) :
    (p.checkedEffect ctx layout).run (p.frame σ) =
      (do let f ← p.after ctx σ
          let _ ← p.cutAfter ctx layout f
          pure f) := rfl

/-- A rejected continuation stays blocked. In particular, the default
`.finish` below cannot advance the PC if resolving the site failed. -/
noncomputable def program (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (do let p ← pc
        let f ← p.after ctx σ lib
        p.cutAfter ctx layout f).toOption.getD .finish

theorem program_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (p.checkedEffect_sound ha layout).segment _ (hs p rfl)

/-- The only executable next event is the cut resolved in the actual
post-prefix frame. Both computations use the same pre-segment memory. -/
theorem program_run {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((program ctx layout).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ p.after ctx σ = .ok f ∧ f.memory = τ ∧
      p.cutAfter ctx layout f = .ok ((program ctx layout).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffect ctx layout).run (p.frame σ)).toOption.map (·.memory) = some τ at h
    rw [checked_run] at h
    cases hf : p.after ctx σ with
    | error _ => simp [hf, bind, Except.bind, Except.toOption] at h
    | ok f =>
      cases hc : p.cutAfter ctx layout f with
      | error _ => simp [hf, hc, bind, Except.bind, Except.toOption] at h
      | ok e =>
        refine ⟨p, f, rfl, hf, ?_, ?_⟩
        · simpa [hf, hc, bind, Except.bind, pure, Except.pure, Except.toOption] using h
        · simp [program, hf, hc, bind, Except.bind, Except.toOption]

end Cursor
end VeriTile.TileLang.Scale
