import VeriTile.TileLang.Scale.PutBlockCut
import VeriTile.TileLang.Scale.ResolverProgram

/-! UNSIGNED (#2596). Per-thread element ownership and one event for the `T.get_block` cut
arm of the TileScale cursor (`Cursor.resolveGetBlock`), plus the additive site-aware resolver
and cursor/nested/unroll wrappers (`Cursor.resolveCutWithGetBlock`,
`Cursor.cutAfterWithGetBlock`, `Cursor.programWithGetBlock`, `Nested.programWithGetBlock`,
`Nested.threadLaunchWithGetBlock`, `Unroll.programWithGetBlock`,
`Unroll.threadLaunchWithGetBlock`) leaving `Cursor.lean`, `CursorNested.lean`,
`CursorLoop.lean`, `ResolverProgram.lean`, and every frozen definition untouched.

At the tutorial pin `71e71457`, `T.get_block(src, dst, size, src_pe=-1)`
(`tilelang/language/distributed/comm.py:62-66`) pulls `size` elements from remote `src` on
`src_pe` (or the caller's own rank/CTA when `src_pe` is omitted or the literal `-1`, matching
`GetOpNode::is_distributed`) into local `dst` on the caller's rank or CTA (including CTA
shared staging buffers as in `D5Reduce`). It lowers to `tl::cp_block<N>` →
`tl::threadgroup_cp<N>(dst, src, thread_id, block_size)` with the exact same 16-byte chunk
ownership as `T.put_block` (`PutBlockCut.owner` / `PutBlockCut.elems`): with
`c = 16 / sizeof(dtype)` elements per chunk, element `i` belongs to thread `(i / c) % B` when
`i < (N / c) * c` and to thread `0` otherwise.

Each thread issues its owned elements in increasing order, each as one plain load of the
(possibly remote) source element and then one plain store of the loaded cell to the local
destination element, read off the signed row `Rows.TileScale.«get_block»` (W1, zero
`SyncEdge`). Because frozen `Cursor.site` does not recognize `T.get_block`, this module
provides the strictly additive site predicate `Cursor.siteWithGetBlock` and site-aware
`Cursor`, `Nested`, and `Unroll` layers so `T.get_block` works at top level, inside branches,
and inside `T.serial` loops. -/

namespace VeriTile.TileLang.Scale.GetBlockCut
open Lean VeriTile.Dist

/-- The thread of a `B`-thread block that copies element `i` of an `n`-element `cp_block`
whose 16-byte chunks hold `c` elements (shared with `PutBlockCut.owner`). -/
abbrev owner (B c n i : Nat) : Nat := PutBlockCut.owner B c n i

/-- The elements thread `t` copies, in the order it copies them (shared with `PutBlockCut.elems`). -/
abbrev elems (B c n t : Nat) : List Nat := PutBlockCut.elems B c n t

/-- Event `k` of a thread whose elements are `es`: the plain load from `P.src` (even `k`) or
the plain store to `P.dst` (odd `k`) of element `es[k / 2]`, read off the signed row
`Rows.TileScale.«get_block»`. After a store, `again` continues with the next element, or
`done` resumes after the last. A thread with no element is refused. -/
def step {α : Type} (a : Agent) (P : PutCut.Plan) (es : List Nat) (k : Nat)
    (value : Option Expr.Scalar) (again : Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let some i := es[k / 2]? | throw "get_block thread has no element"
  let some (.lanes [[ld, st]]) := Primitive.Rows.TileScale.«get_block».instantiate (P.args a i)
    | throw "unexpected get_block row instance"
  if k % 2 = 0 then
    return .emitGroup ⟨a, ld, .noValue⟩ [] (PutCut.loadResult (again (k + 1)))
  else
    let some v := value | throw "missing get_block value"
    let some c := PutCut.ofScalar v | throw "unsupported get_block value"
    return .emitGroup ⟨a, st, .store c⟩ [] fun _ =>
      .ok (if k / 2 + 1 < es.length then again (k + 1) none else done)

/-- The row's one lane is the plain load of the source cell and the plain store of the
destination cell. -/
theorem row_args (P : PutCut.Plan) (a : Agent) (i : Nat) :
    Primitive.Rows.TileScale.«get_block».instantiate (P.args a i) =
      some (.lanes [[.access .load (PutCut.shift P.src i) .plain,
        .access .store (PutCut.shift P.dst i) .plain]]) :=
  rfl

/-- Every element has exactly one owner, and it is a thread of the block. -/
theorem owner_lt {B c n i : Nat} (hB : 0 < B) : owner B c n i < B :=
  PutBlockCut.owner_lt hB

/-- **Partition.** Element `i < n` is copied by thread `t` exactly when `t` is its owner. -/
theorem mem_elems {B c n t i : Nat} : i ∈ elems B c n t ↔ i < n ∧ owner B c n i = t :=
  PutBlockCut.mem_elems

end VeriTile.TileLang.Scale.GetBlockCut

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open private scaleArg? from VeriTile.TileLang.DSL.Accepted

/-- Additive site classifier extending frozen `Cursor.site` with `T.get_block`. -/
def siteWithGetBlock (signals : List Name) : Statement → Bool
  | .invoke `T.get_block _ => Bool.true
  | s => site signals s

theorem siteWithGetBlock_getBlock (signals : List Name) (args : List Argument) :
    siteWithGetBlock signals (.invoke `T.get_block args) = Bool.true := rfl

theorem siteWithGetBlock_other (signals : List Name) (s : Statement)
    (h : ∀ args, s ≠ .invoke `T.get_block args) :
    siteWithGetBlock signals s = site signals s := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.get_block
    · exact absurd (by subst hfn; rfl) (h args)
    · unfold siteWithGetBlock; simp
  | _ => rfl

/-- Local prefix before the first `siteWithGetBlock` communication site. -/
def codeWithGetBlock (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithGetBlock p.signals s

/-- Remainder starting at the first `siteWithGetBlock` communication site. -/
def restWithGetBlock (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithGetBlock p.signals s

/-- A local prefix cannot hide a `siteWithGetBlock` site inside local control flow. -/
def localPrefixWithGetBlock (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithGetBlock p.signals) p.codeWithGetBlock then
    .error "nested communication site inside local control flow"
  else .ok p.codeWithGetBlock

/-- Local segment effect using `localPrefixWithGetBlock`. -/
noncomputable def effectWithGetBlock (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match p.localPrefixWithGetBlock with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

/-- Post-segment frame using `effectWithGetBlock`. -/
noncomputable def afterWithGetBlock (ctx : Worker) (p : Cursor) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String Expr.Frame :=
  (p.effectWithGetBlock ctx lib).run (p.frame σ)

/-- Template `size` operand of `T.get_block`: a literal, a launch-bound natural, or a closed
arithmetic expression over literals and launch-bound `q.fixed` identifiers (`M_per_rank * K`,
`BLOCK_M * BLOCK_N`, `token_stride`). Evaluates via `Expr.eval` on a memory-free frame without
modifying frozen `Cursor.putSize` or `Params.dim`. -/
noncomputable def getBlockSize (q : Cursor) : Option Value → Except String Nat
  | some (.integer n) => .ok n
  | some (.ident h) =>
    if h ∈ q.fixed then
      match q.names.lookup h with
      | some (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative get_block size"
      | _ => .error "unbound get_block size"
    else .error "unbound get_block size"
  | some v =>
    if isStaticSizeExpr q.fixed v then
      match Expr.eval (q.frame (.single default)) v with
      | .ok (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative get_block size"
      | .ok _ => .error "expected an integer get_block size"
      | .error e => .error e
    else .error "expected a literal or launch-bound get_block size"
  | none => .error "expected a literal or launch-bound get_block size"

/-- `T.get_block(src, dst, size, src_pe=-1)` (`tilelang/language/distributed/comm.py` at
`71e71457`, lowered to `tl::cp_block<size>`): the source range moved to `src_pe` (or local
when `src_pe` is omitted or literal `-1`), the local destination range on the caller's rank
or CTA, and the chunk length `16 / sizeof(dtype)`. `size` is evaluated by `getBlockSize` and
must be positive. Both start offsets must be chunk-aligned and the two ranges disjoint. -/
noncomputable def getBlockPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (PutCut.Plan × Nat) := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `src_pe], 3, 4⟩ args) do
    throw "invalid get_block arguments"
  let some src := scaleArg? args `src 0 | throw "missing get_block source"
  let some dst := scaleArg? args `dst 1 | throw "missing get_block destination"
  let n ← q.getBlockSize (scaleArg? args `size 2)
  unless 0 < n do throw "get_block size must be positive"
  let s ← PutCut.range (q.frame (.single default)) src n
  let d ← PutCut.range (q.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "get_block source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported get_block dtype"
  let peerArg := scaleArg? args `src_pe 3
  let pe ← q.peArg peerArg
  -- `GetOpNode::is_distributed`: only the literal `-1` is local.
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let s0 ← MemCut.peer a q.names s.base pe
  let d0 ← MemCut.peer a q.names d.base none
  unless s0.offset % c = 0 && d0.offset % c = 0 do throw "get_block range is not 16-byte aligned"
  unless PutCut.disjoint s0 d0 n do throw "get_block ranges are not disjoint"
  return (⟨s0, d0, n⟩, c)

/-- One event of thread `t`'s elements (`GetBlockCut.owner`) in a block of `SyncCut.threadsOf`
threads. The reserved bindings and resumption are those of `resolvePutWarp` / `resolvePutBlock`. -/
noncomputable def resolveGetBlock (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "get_block needs a thread agent"
  let B ← SyncCut.threadsOf q.names
  unless t < B do throw "get_block thread outside the block"
  let (P, c) ← q.putDone.getBlockPlan a args
  GetBlockCut.step a P (GetBlockCut.elems B c P.size t) (← PutCut.stepOf q.names)
    (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone

/-- Additive cut resolver extending untouched `Cursor.resolveCut` with `T.get_block`
(`resolveGetBlock`). Every non-`T.get_block` statement delegates directly to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithGetBlock (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.get_block args => q.resolveGetBlock s a args
  | _ => q.resolveCut s a layout

/-- Combined additive cut resolver supporting both `T.put_block` and `T.get_block`, delegating
every other statement directly to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithBlockTransfer (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.put_block args => q.resolvePutBlock s a args
  | .invoke `T.get_block args => q.resolveGetBlock s a args
  | _ => q.resolveCut s a layout

/-- On every non-`T.get_block` statement, `resolveCutWithGetBlock` agrees with `Cursor.resolveCut`. -/
theorem resolveCutWithGetBlock_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : ∀ args, s ≠ .invoke `T.get_block args) :
    q.resolveCutWithGetBlock s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.get_block
    · exact absurd (by subst hfn; rfl) (h args)
    · unfold resolveCutWithGetBlock; simp
  | _ => rfl

/-- On every statement other than `T.put_block` and `T.get_block`, `resolveCutWithBlockTransfer`
agrees with `Cursor.resolveCut`. -/
theorem resolveCutWithBlockTransfer_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hp : ∀ args, s ≠ .invoke `T.put_block args)
    (hg : ∀ args, s ≠ .invoke `T.get_block args) :
    q.resolveCutWithBlockTransfer s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hfp : fn = `T.put_block
    · exact absurd (by subst hfp; rfl) (hp args)
    · by_cases hfg : fn = `T.get_block
      · exact absurd (by subst hfg; rfl) (hg args)
      · unfold resolveCutWithBlockTransfer; simp
  | _ => rfl

/-- `Cursor.cutAfter` using `restWithGetBlock` and `resolveCutWithGetBlock`. -/
noncomputable def cutAfterWithGetBlock (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.restWithGetBlock with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithGetBlock s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- Resolving a cut reads no memory. -/
theorem cutAfterWithGetBlock_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfterWithGetBlock ctx layout { f with memory := σ } =
      p.cutAfterWithGetBlock ctx layout f := rfl

/-- Checked local effect using `effectWithGetBlock` and `cutAfterWithGetBlock`. -/
noncomputable def checkedEffectWithGetBlock (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effectWithGetBlock ctx lib)
    (Fx.cond (p.cutAfterWithGetBlock ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

/-- Cursor `AgentProgram` supporting `T.get_block` alongside every `Cursor.resolveCut` site. -/
noncomputable def programWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (p.checkedEffectWithGetBlock ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (p.effectWithGetBlock ctx lib).run (p.frame σ) >>=
      p.cutAfterWithGetBlock ctx layout).toOption.getD .finish

end VeriTile.TileLang.Scale.Cursor

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

def blockedGetBlock (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- `Nested.check` for `cutAfterWithGetBlock`. -/
noncomputable def checkWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfterWithGetBlock ctx layout f

/-- `Nested.flat` for `checkedEffectWithGetBlock` and `restWithGetBlock`. -/
noncomputable def flatWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.restWithGetBlock) <$> (p.checkedEffectWithGetBlock ctx layout lib).run f,
    (p.checkedEffectWithGetBlock ctx layout lib).reads,
    (p.checkedEffectWithGetBlock ctx layout lib).writes⟩

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Nested.plain` using `Cursor.siteWithGetBlock`. -/
noncomputable def plainWithGetBlock (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Cursor.siteWithGetBlock signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (Cursor.siteWithGetBlock signals) s then .fail loopRefusal
  else .seq (stmtFx ctx s lib) K

mutual
/-- `Nested.walkS` using `Cursor.siteWithGetBlock`. -/
noncomputable def walkSWithGetBlock : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.siteWithGetBlock signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (Cursor.siteWithGetBlock signals) yes ||
        Macro.anyNestedList (Cursor.siteWithGetBlock signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithGetBlock yes after K lib
        | .boolean Bool.false => walkLWithGetBlock no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithGetBlock ctx signals chk s after K lib

/-- `Nested.walkL` using `Cursor.siteWithGetBlock`. -/
noncomputable def walkLWithGetBlock : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithGetBlock s (ss ++ after) (walkLWithGetBlock ss after K lib) lib
end

end

/-- `Nested.walk` recognizing `T.get_block` inside local branches. -/
noncomputable def walkWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetBlock ctx p.signals (checkWithGetBlock ctx layout p) p.todo []
        (.leaf (checkWithGetBlock ctx layout p []) []) lib)
  else flatWithGetBlock ctx layout p lib

/-- `Nested.program` supporting branch-nested `T.get_block`. -/
noncomputable def programWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithGetBlock ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithGetBlock ctx layout fr.1).toOption.getD .finish

/-- `Nested.threadLaunch` with `Nested.programWithGetBlock`. -/
noncomputable def threadLaunchWithGetBlock (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetBlock a.worker a.signalRegion (lib a)
        else blockedGetBlock actor
      | none => blockedGetBlock actor }

end VeriTile.TileLang.Scale.Nested

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open private mapNext from VeriTile.TileLang.Scale.CursorLoop

def blockedGetBlock (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

private theorem mem_of_dropWhile_eq_cons' {α : Type} {p : α → Bool} {l : List α}
    {t : α} {S : List α} (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

private theorem sizeOf_append_right'' {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem takeWhile_all' (p : Statement → Bool) :
    ∀ l : List Statement, (l.takeWhile p).all p = Bool.true
  | [] => rfl
  | s :: ss => by
    cases h : p s
    · simp [List.takeWhile, h]
    · simp [List.takeWhile, h, takeWhile_all' p ss]

/-- `Unroll.unitHead?` using `Cursor.siteWithGetBlock`. -/
def unitHeadWithGetBlock? (signals : List Name) :
    Statement → Option (Name × Nat × List Statement × Statement × List Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body =>
    match hdrop : body.dropWhile replayable with
    | t :: S =>
      if w == v + 1 && v + 1 < 2^31 &&
          ((Cursor.siteWithGetBlock signals t && (Macro.rebinds t).isEmpty) ||
           (unitHeadWithGetBlock? signals t).isSome) then
        some (i, v, body.takeWhile replayable, t, S)
      else none
    | [] => none
  | _ => none
termination_by s => sizeOf s
decreasing_by
  have hlt := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons' hdrop)
  simp only [Statement.loop.sizeOf_spec]
  omega

/-- Where the `Unroll` walk stops: a `siteWithGetBlock` site or a unit iteration around one. -/
def stopWithGetBlock (signals : List Name) (s : Statement) : Bool :=
  Cursor.siteWithGetBlock signals s || (unitHeadWithGetBlock? signals s).isSome

theorem unitHeadWithGetBlock_spec {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : unitHeadWithGetBlock? signals s = some (i, v, Rb, t, S)) :
    s = unit i v (Rb ++ t :: S) ∧ Rb.all replayable = Bool.true ∧ v + 1 < 2^31 := by
  unfold unitHeadWithGetBlock? at h
  split at h
  · rename_i i' v' w body
    split at h
    · rename_i t' S' hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨hw, hv⟩, -⟩ := hc
        cases h
        refine ⟨?_, takeWhile_all' _ _, hv⟩
        rw [← hd, List.takeWhile_append_dropWhile, hw]
        rfl
      · cases h
    · cases h
  · cases h

theorem unitHeadWithGetBlock_site {signals : List Name} {s : Statement}
    (h : Cursor.siteWithGetBlock signals s = Bool.true) :
    unitHeadWithGetBlock? signals s = none := by
  cases s
  case loop => simp [Cursor.siteWithGetBlock, Cursor.site] at h
  all_goals simp [unitHeadWithGetBlock?]

/-- `Unroll.dynamicCells?` using `stopWithGetBlock`. -/
def dynamicCellsWithGetBlock? (cells signals : List Name) :
    Statement → Option (LoopForm × Name × List Statement)
  | s@(.loop _ _ _ body) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Macro.anyNestedList (stopWithGetBlock signals) body && headerAdmitted cells l body &&
            constantStep r.step
        then some (l, r.binder, body) else none
      | _, _ => none
    | .error _ => none
  | _ => none

/-- `Unroll.cutIn` using `unitHeadWithGetBlock?`, `Cursor.resolveCutWithGetBlock`, and
`Cursor.cutAfterWithGetBlock`. -/
noncomputable def cutInWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, _htodo : p.todo with
  | none, s :: ss => match _hu : unitHeadWithGetBlock? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g => mapNext (fun c => c >>= exitAt f g i v Rb ss) <$>
            if (unitHeadWithGetBlock? p.signals t).isSome then
              cutInWithGetBlock ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              (Cursor.start g S p.signals).resolveCutWithGetBlock t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWithGetBlock ctx layout f
  | _, _ => p.cutAfterWithGetBlock ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHeadWithGetBlock_spec _hu).1
  have hle := sizeOf_append_right'' Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [_htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

/-- `Unroll.check` for `cutInWithGetBlock`. -/
noncomputable def checkWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithGetBlock ctx layout (Nested.resume p r) f

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Unroll.iterCont` using `Cursor.siteWithGetBlock` and `unitHeadWithGetBlock?`. -/
noncomputable def iterContWithGetBlock (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (Cursor.siteWithGetBlock signals t && (Macro.rebinds t).isEmpty) ||
        (unitHeadWithGetBlock? signals t).isSome then
      .cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- `Unroll.dynK` using `iterContWithGetBlock`. -/
noncomputable def dynKWithGetBlock (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs =>
    scopeW i v Wb (iterContWithGetBlock ctx signals chk i v (units i B vs ++ after)
      (dynKWithGetBlock i B Wb after K vs))

/-- `Unroll.plain` using `stopWithGetBlock` and `dynamicCellsWithGetBlock?`. -/
noncomputable def plainWithGetBlock (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library) (Wb : Walk) : Walk :=
  if stopWithGetBlock signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCellsWithGetBlock? (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) =>
      .cond (dynPlan l i) (planReads · l) (dynKWithGetBlock ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stopWithGetBlock signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Unroll.walkS` using `stopWithGetBlock`. -/
noncomputable def walkSWithGetBlock : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stopWithGetBlock signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stopWithGetBlock signals) yes ||
        Macro.anyNestedList (stopWithGetBlock signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithGetBlock yes after K lib
        | .boolean Bool.false => walkLWithGetBlock no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plainWithGetBlock ctx signals chk s after K lib (walkLWithGetBlock body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithGetBlock ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- `Unroll.walkL` using `stopWithGetBlock`. -/
noncomputable def walkLWithGetBlock : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithGetBlock s (ss ++ after) (walkLWithGetBlock ss after K lib) lib
end

end

/-- `Unroll.walk` supporting `T.get_block` inside local branches and `T.serial` loops. -/
noncomputable def walkWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetBlock ctx p.signals (checkWithGetBlock ctx layout p) p.todo []
        (.leaf (checkWithGetBlock ctx layout p []) []) lib)
  else Nested.flatWithGetBlock ctx layout p lib

/-- `Unroll.program` supporting `T.get_block` inside local branches and `T.serial` loops. -/
noncomputable def programWithGetBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithGetBlock ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

/-- `Unroll.threadLaunch` with `Unroll.programWithGetBlock`. -/
noncomputable def threadLaunchWithGetBlock (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetBlock a.worker a.signalRegion
        else blockedGetBlock actor
      | none => blockedGetBlock actor }

/-- `Unroll.threadLaunchLib` with `Unroll.programWithGetBlock`. -/
noncomputable def threadLaunchLibWithGetBlock (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetBlock a.worker a.signalRegion (lib a)
        else blockedGetBlock actor
      | none => blockedGetBlock actor }

end VeriTile.TileLang.Scale.Unroll

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- `Nested.threadLaunchAt` with `Unroll.threadLaunchLibWithGetBlock`. -/
noncomputable def threadLaunchAtWithGetBlock (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLibWithGetBlock env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

end VeriTile.TileLang.Scale.Nested
