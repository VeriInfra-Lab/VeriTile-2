import VeriTile.TileLang.Scale.PutBlockCut
import VeriTile.TileLang.Scale.ResolverProgram

/-! UNSIGNED (#2596). Per-lane element ownership and one event for the `T.get_warp` cut
arm of the TileScale cursor (`Cursor.resolveGetWarp`), plus the additive site-aware resolver
and cursor/nested/unroll wrappers (`Cursor.resolveCutWithGetWarp`,
`Cursor.cutAfterWithGetWarp`, `Cursor.programWithGetWarp`, `Nested.programWithGetWarp`,
`Nested.threadLaunchWithGetWarp`, `Nested.threadLaunchAtWithGetWarp`,
`Unroll.programWithGetWarp`, `Unroll.threadLaunchWithGetWarp`,
`Unroll.threadLaunchLibWithGetWarp`) leaving `Cursor.lean`, `CursorNested.lean`,
`CursorLoop.lean`, `ResolverProgram.lean`, `PutCut.lean`, `GetBlockCut.lean`, and every
frozen definition untouched.

At the tutorial pin `71e71457`, `T.get_warp(src, dst, size, src_pe=-1, unroll_factor=4,
enable_aggressive_vectorize=False)` (`tilelang/language/distributed/comm.py:31-52`,
`src/op/remote_copy.cc:180-200`, `src/tl_templates/cuda/distributed/copy.h:27-69`) pulls
`size` elements from remote `src` on `src_pe` (or the caller's own rank/CTA when `src_pe` is
omitted or the literal `-1`, matching `GetOpNode::is_distributed`) into local `dst` on the
caller's rank or CTA (including CTA shared staging buffers).

At pin `71e71457`, `T.get_warp` always lowers to `tl::cp_warp<N, U, flag>` -> `cp_warp_impl`
moving 16-byte `int4` vectorized chunks (DL-157): with `c = 16 / sizeof(dtype)` elements per
chunk (`PutVec.chunk`), the transfer consists of `size / c` whole chunks (`size % c = 0`,
equivalently `sizeof(dtype) * size % 16 = 0`; non-whole-chunk sizes are refused fail-closed).
Lane `lane = t % 32` of a 32-thread warp owns chunk `j < size / c` iff `j % 32 = lane` (so
element `i < size` belongs to lane `(i / c) % 32`), and issues its chunks in increasing order,
each chunk as `c` plain load/store pairs (element indices `j * c + r` for `r < c`, matching
`PutVec.elem c lane m`), read off the signed W1 row `Rows.TileScale.«get_warp»` (zero
`SyncEdge`, no cross-lane completion). Passing `enable_aggressive_vectorize=True` is refused
conservatively. Because frozen `Cursor.site` does not recognize `T.get_warp`, this module
provides the strictly additive site predicate `Cursor.siteWithGetWarp` and site-aware
`Cursor`, `Nested`, and `Unroll` layers so `T.get_warp` works at top level, inside branches,
and inside `T.serial` loops. -/

namespace VeriTile.TileLang.Scale.GetWarpCut
open Lean VeriTile.Dist

/-- Extract a positional or keyword argument by name and 0-based index (identical to
`Accepted.scaleArg?`). -/
def arg? (args : List Argument) (key : Name) (index : Nat) : Option Value :=
  match args[index]? with
  | some (.pos v) => some v
  | _ => args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

/-- The warp lane (`0 .. 31`) that copies element `i` of a 16-byte chunked `T.get_warp`
whose chunks hold `c = 16 / sizeof(dtype)` elements (`(i / c) % 32`, DL-157). -/
def owner (c i : Nat) : Nat := (i / c) % 32

/-- The elements lane `lane` copies in an `n`-element `T.get_warp` with `c` elements per
16-byte chunk, in increasing order. -/
def elems (c n lane : Nat) : List Nat := (List.range n).filter fun i => owner c i == lane

/-- Event `k` of a lane whose owned elements are `es`: the plain load from (possibly remote)
`P.src` (even `k`) or the plain store to local `P.dst` (odd `k`) of element `es[k / 2]`, read
off the signed W1 row `Rows.TileScale.«get_warp»`. After a store, `again` continues with the
lane's next element, or `done` resumes after its last. A lane with no element is refused. -/
def step {α : Type} (a : Agent) (P : PutCut.Plan) (es : List Nat) (k : Nat)
    (value : Option Expr.Scalar) (again : Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let some i := es[k / 2]? | throw "get_warp lane has no element"
  let some (.lanes [[ld, st]]) := Primitive.Rows.TileScale.«get_warp».instantiate (P.args a i)
    | throw "unexpected get_warp row instance"
  if k % 2 = 0 then
    return .emitGroup ⟨a, ld, .noValue⟩ [] (PutCut.loadResult (again (k + 1)))
  else
    let some v := value | throw "missing get_warp value"
    let some x := PutCut.ofScalar v | throw "unsupported get_warp value"
    return .emitGroup ⟨a, st, .store x⟩ [] fun _ =>
      .ok (if k / 2 + 1 < es.length then again (k + 1) none else done)

/-- The row's one lane is the plain load of the source cell and the plain store of the
destination cell (`Comm.copy_lane_eq_ld_st`). -/
theorem row_args (P : PutCut.Plan) (a : Agent) (i : Nat) :
    Primitive.Rows.TileScale.«get_warp».instantiate (P.args a i) =
      some (.lanes [[.access .load (PutCut.shift P.src i) .plain,
        .access .store (PutCut.shift P.dst i) .plain]]) :=
  rfl

/-- Every element's owner is a lane of a 32-thread warp. -/
theorem owner_lt (c i : Nat) : owner c i < 32 :=
  Nat.mod_lt _ (by omega)

/-- **Partition.** Element `i < n` is copied by lane `lane` exactly when `owner c i = lane`. -/
theorem mem_elems {c n lane i : Nat} : i ∈ elems c n lane ↔ i < n ∧ owner c i = lane := by
  simp [elems]

/-- **Agreement with `PutVec.lane_elem_iff`.** For `0 < c` and `lane < 32`, `elems c n lane`
holds exactly the elements `PutVec.elem c lane m < n` (the `c`-element chunks `j` with
`j % 32 = lane`, DL-157). -/
theorem mem_elems_iff_lane_elem {c n lane i : Nat} (hc : 0 < c) (hl : lane < 32) :
    i ∈ elems c n lane ↔ (∃ m, i = PutVec.elem c lane m) ∧ i < n := by
  rw [mem_elems, owner, ← PutVec.lane_elem_iff hc hl]

end VeriTile.TileLang.Scale.GetWarpCut

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Additive site classifier extending frozen `Cursor.site` with `T.get_warp`. -/
def siteWithGetWarp (signals : List Name) : Statement → Bool
  | .invoke `T.get_warp _ => Bool.true
  | s => site signals s

theorem siteWithGetWarp_getWarp (signals : List Name) (args : List Argument) :
    siteWithGetWarp signals (.invoke `T.get_warp args) = Bool.true := rfl

theorem siteWithGetWarp_other (signals : List Name) (s : Statement)
    (h : ∀ args, s ≠ .invoke `T.get_warp args) :
    siteWithGetWarp signals s = site signals s := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.get_warp
    · exact absurd (by subst hfn; rfl) (h args)
    · unfold siteWithGetWarp; simp
  | _ => rfl

/-- Local prefix before the first `siteWithGetWarp` communication site. -/
def codeWithGetWarp (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithGetWarp p.signals s

/-- Remainder starting at the first `siteWithGetWarp` communication site. -/
def restWithGetWarp (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithGetWarp p.signals s

/-- A local prefix cannot hide a `siteWithGetWarp` site inside local control flow. -/
def localPrefixWithGetWarp (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithGetWarp p.signals) p.codeWithGetWarp then
    .error "nested communication site inside local control flow"
  else .ok p.codeWithGetWarp

/-- Local segment effect using `localPrefixWithGetWarp`. -/
noncomputable def effectWithGetWarp (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match p.localPrefixWithGetWarp with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

/-- Post-segment frame using `effectWithGetWarp`. -/
noncomputable def afterWithGetWarp (ctx : Worker) (p : Cursor) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String Expr.Frame :=
  (p.effectWithGetWarp ctx lib).run (p.frame σ)

/-- Template `size` operand of `T.get_warp`: a literal, a launch-bound natural, or a closed
arithmetic expression over literals and launch-bound `q.fixed` identifiers. Evaluates via
`Expr.eval` on a memory-free frame without modifying frozen `Cursor.putSize` or `Params.dim`. -/
noncomputable def getWarpSize (q : Cursor) : Option Value → Except String Nat
  | some (.integer n) => .ok n
  | some (.ident h) =>
    if h ∈ q.fixed then
      match q.names.lookup h with
      | some (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative get_warp size"
      | _ => .error "unbound get_warp size"
    else .error "unbound get_warp size"
  | some v =>
    if isStaticSizeExpr q.fixed v then
      match Expr.eval (q.frame (.single default)) v with
      | .ok (.integer n) => if 0 ≤ n then .ok n.toNat else .error "negative get_warp size"
      | .ok _ => .error "expected an integer get_warp size"
      | .error e => .error e
    else .error "expected a literal or launch-bound get_warp size"
  | none => .error "expected a literal or launch-bound get_warp size"

/-- `T.get_warp(src, dst, size, src_pe=-1, unroll_factor=4, enable_aggressive_vectorize=False)`
(`tilelang/language/distributed/comm.py:31-52`, `src/op/remote_copy.cc:180-200`,
`src/tl_templates/cuda/distributed/copy.h:27-69` at `71e71457`): the source range moved to
`src_pe` (or local when `src_pe` is omitted or literal `-1`), the local destination range on
the caller's rank or CTA (including CTA shared staging buffers), and the 16-byte chunk length
`c = 16 / sizeof(dtype)` (`PutVec.chunk`, DL-157). `size` is evaluated by `getWarpSize`, must
be positive, and must be a whole multiple of 16 bytes (`size % c = 0`, equivalently
`sizeof(dtype) * size % 16 = 0`); `unroll_factor` (when present) must be a positive literal;
`enable_aggressive_vectorize=True` is refused conservatively. Both start offsets must be
16-byte chunk-aligned (`offset % c = 0`) and the two ranges disjoint. -/
noncomputable def getWarpPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String (PutCut.Plan × Nat) := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `src_pe, `unroll_factor,
      `enable_aggressive_vectorize], 3, 6⟩ args) do
    throw "invalid get_warp arguments"
  match GetWarpCut.arg? args `enable_aggressive_vectorize 5 with
  | none | some (.boolean Bool.false) => pure ()
  | some (.boolean Bool.true) => throw "aggressive vectorization for get_warp is not modelled"
  | some _ => throw "expected a literal enable_aggressive_vectorize"
  match GetWarpCut.arg? args `unroll_factor 4 with
  | none => pure ()
  | some (.integer u) => unless 0 < u do throw "expected a positive unroll factor"
  | some _ => throw "expected a literal unroll factor"
  let some src := GetWarpCut.arg? args `src 0 | throw "missing get_warp source"
  let some dst := GetWarpCut.arg? args `dst 1 | throw "missing get_warp destination"
  let n ← q.getWarpSize (GetWarpCut.arg? args `size 2)
  unless 0 < n do throw "get_warp size must be positive"
  let s ← PutCut.range (q.frame (.single default)) src n
  let d ← PutCut.range (q.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "get_warp source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported get_warp dtype"
  unless n % c = 0 do throw "get_warp size is not a multiple of 16 bytes"
  let peerArg := GetWarpCut.arg? args `src_pe 3
  let pe ← q.peArg peerArg
  -- `GetOpNode::is_distributed`: only the literal `-1` is local.
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let s0 ← MemCut.peer a q.names s.base pe
  let d0 ← MemCut.peer a q.names d.base none
  unless s0.offset % c = 0 && d0.offset % c = 0 do throw "get_warp range is not 16-byte aligned"
  unless PutCut.disjoint s0 d0 n do throw "get_warp ranges are not disjoint"
  return (⟨s0, d0, n⟩, c)

/-- One event of thread `t`'s lane `t % 32` (`GetWarpCut.elems c P.size (t % 32)`) in a block
of whole 32-thread warps (`SyncCut.threadsOf`, `B % 32 = 0`, `t < B`). The reserved bindings
and resumption are those of `resolvePutWarpVec`. -/
noncomputable def resolveGetWarp (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "get_warp needs a thread agent"
  let B ← SyncCut.threadsOf q.names
  unless B % 32 = 0 do throw "get_warp needs a block of whole warps"
  unless t < B do throw "get_warp thread outside the block"
  let (P, c) ← q.putDone.getWarpPlan a args
  GetWarpCut.step a P (GetWarpCut.elems c P.size (t % 32)) (← PutCut.stepOf q.names)
    (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone

/-- Additive cut resolver extending untouched `Cursor.resolveCut` with `T.get_warp`
(`resolveGetWarp`). Every non-`T.get_warp` statement delegates directly to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithGetWarp (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.get_warp args => q.resolveGetWarp s a args
  | _ => q.resolveCut s a layout

/-- On every non-`T.get_warp` statement, `resolveCutWithGetWarp` agrees with `Cursor.resolveCut`. -/
theorem resolveCutWithGetWarp_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : ∀ args, s ≠ .invoke `T.get_warp args) :
    q.resolveCutWithGetWarp s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.get_warp
    · exact absurd (by subst hfn; rfl) (h args)
    · unfold resolveCutWithGetWarp; simp
  | _ => rfl

/-- `Cursor.cutAfter` using `restWithGetWarp` and `resolveCutWithGetWarp`. -/
noncomputable def cutAfterWithGetWarp (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.restWithGetWarp with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithGetWarp s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- Resolving a cut reads no memory. -/
theorem cutAfterWithGetWarp_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfterWithGetWarp ctx layout { f with memory := σ } =
      p.cutAfterWithGetWarp ctx layout f := rfl

/-- Checked local effect using `effectWithGetWarp` and `cutAfterWithGetWarp`. -/
noncomputable def checkedEffectWithGetWarp (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effectWithGetWarp ctx lib)
    (Fx.cond (p.cutAfterWithGetWarp ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

/-- Cursor `AgentProgram` supporting `T.get_warp` alongside every `Cursor.resolveCut` site. -/
noncomputable def programWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (p.checkedEffectWithGetWarp ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (p.effectWithGetWarp ctx lib).run (p.frame σ) >>=
      p.cutAfterWithGetWarp ctx layout).toOption.getD .finish

end VeriTile.TileLang.Scale.Cursor

namespace VeriTile.TileLang.Scale.GetWarpCut

/-- Namespace alias for `Cursor.getWarpPlan`. -/
noncomputable abbrev getWarpPlan := Cursor.getWarpPlan

end VeriTile.TileLang.Scale.GetWarpCut

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

def blockedGetWarp (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- `Nested.check` for `cutAfterWithGetWarp`. -/
noncomputable def checkWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfterWithGetWarp ctx layout f

/-- `Nested.flat` for `checkedEffectWithGetWarp` and `restWithGetWarp`. -/
noncomputable def flatWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.restWithGetWarp) <$> (p.checkedEffectWithGetWarp ctx layout lib).run f,
    (p.checkedEffectWithGetWarp ctx layout lib).reads,
    (p.checkedEffectWithGetWarp ctx layout lib).writes⟩

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Nested.plain` using `Cursor.siteWithGetWarp`. -/
noncomputable def plainWithGetWarp (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Cursor.siteWithGetWarp signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (Cursor.siteWithGetWarp signals) s then .fail loopRefusal
  else .seq (stmtFx ctx s lib) K

mutual
/-- `Nested.walkS` using `Cursor.siteWithGetWarp`. -/
noncomputable def walkSWithGetWarp : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.siteWithGetWarp signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (Cursor.siteWithGetWarp signals) yes ||
        Macro.anyNestedList (Cursor.siteWithGetWarp signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithGetWarp yes after K lib
        | .boolean Bool.false => walkLWithGetWarp no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithGetWarp ctx signals chk s after K lib

/-- `Nested.walkL` using `Cursor.siteWithGetWarp`. -/
noncomputable def walkLWithGetWarp : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithGetWarp s (ss ++ after) (walkLWithGetWarp ss after K lib) lib
end

end

/-- `Nested.walk` recognizing `T.get_warp` inside local branches. -/
noncomputable def walkWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetWarp ctx p.signals (checkWithGetWarp ctx layout p) p.todo []
        (.leaf (checkWithGetWarp ctx layout p []) []) lib)
  else flatWithGetWarp ctx layout p lib

/-- `Nested.program` supporting branch-nested `T.get_warp`. -/
noncomputable def programWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithGetWarp ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithGetWarp ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithGetWarp ctx layout fr.1).toOption.getD .finish

/-- `Nested.threadLaunch` with `Nested.programWithGetWarp`. -/
noncomputable def threadLaunchWithGetWarp (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetWarp a.worker a.signalRegion (lib a)
        else blockedGetWarp actor
      | none => blockedGetWarp actor }

end VeriTile.TileLang.Scale.Nested

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

def blockedGetWarp (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Map the continuation of a `Next` value (identical to `CursorLoop`'s `mapNext`). -/
def mapNextGetWarp {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

private theorem mem_of_dropWhile_eq_cons_gw {α : Type} {p : α → Bool} {l : List α}
    {t : α} {S : List α} (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

private theorem sizeOf_append_right_gw {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem takeWhile_all_gw (p : Statement → Bool) :
    ∀ l : List Statement, (l.takeWhile p).all p = Bool.true
  | [] => rfl
  | s :: ss => by
    cases h : p s
    · simp [List.takeWhile, h]
    · simp [List.takeWhile, h, takeWhile_all_gw p ss]

/-- `Unroll.unitHead?` using `Cursor.siteWithGetWarp`. -/
def unitHeadWithGetWarp? (signals : List Name) :
    Statement → Option (Name × Nat × List Statement × Statement × List Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body =>
    match hdrop : body.dropWhile replayable with
    | t :: S =>
      if w == v + 1 && v + 1 < 2^31 &&
          ((Cursor.siteWithGetWarp signals t && (Macro.rebinds t).isEmpty) ||
           (unitHeadWithGetWarp? signals t).isSome) then
        some (i, v, body.takeWhile replayable, t, S)
      else none
    | [] => none
  | _ => none
termination_by s => sizeOf s
decreasing_by
  have hlt := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_gw hdrop)
  simp only [Statement.loop.sizeOf_spec]
  omega

/-- Where the `Unroll` walk stops: a `siteWithGetWarp` site or a unit iteration around one. -/
def stopWithGetWarp (signals : List Name) (s : Statement) : Bool :=
  Cursor.siteWithGetWarp signals s || (unitHeadWithGetWarp? signals s).isSome

theorem unitHeadWithGetWarp_spec {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : unitHeadWithGetWarp? signals s = some (i, v, Rb, t, S)) :
    s = unit i v (Rb ++ t :: S) ∧ Rb.all replayable = Bool.true ∧ v + 1 < 2^31 := by
  unfold unitHeadWithGetWarp? at h
  split at h
  · rename_i i' v' w body
    split at h
    · rename_i t' S' hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨hw, hv⟩, -⟩ := hc
        cases h
        refine ⟨?_, takeWhile_all_gw _ _, hv⟩
        rw [← hd, List.takeWhile_append_dropWhile, hw]
        rfl
      · cases h
    · cases h
  · cases h

theorem unitHeadWithGetWarp_site {signals : List Name} {s : Statement}
    (h : Cursor.siteWithGetWarp signals s = Bool.true) :
    unitHeadWithGetWarp? signals s = none := by
  cases s
  case loop => simp [Cursor.siteWithGetWarp, Cursor.site] at h
  all_goals simp [unitHeadWithGetWarp?]

/-- `Unroll.dynamicCells?` using `stopWithGetWarp`. -/
def dynamicCellsWithGetWarp? (cells signals : List Name) :
    Statement → Option (LoopForm × Name × List Statement)
  | s@(.loop _ _ _ body) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Macro.anyNestedList (stopWithGetWarp signals) body && headerAdmitted cells l body &&
            constantStep r.step
        then some (l, r.binder, body) else none
      | _, _ => none
    | .error _ => none
  | _ => none

/-- `Unroll.cutIn` using `unitHeadWithGetWarp?`, `Cursor.resolveCutWithGetWarp`, and
`Cursor.cutAfterWithGetWarp`. -/
noncomputable def cutInWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, _htodo : p.todo with
  | none, s :: ss => match _hu : unitHeadWithGetWarp? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g => mapNextGetWarp (fun c => c >>= exitAt f g i v Rb ss) <$>
            if (unitHeadWithGetWarp? p.signals t).isSome then
              cutInWithGetWarp ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              (Cursor.start g S p.signals).resolveCutWithGetWarp t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWithGetWarp ctx layout f
  | _, _ => p.cutAfterWithGetWarp ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHeadWithGetWarp_spec _hu).1
  have hle := sizeOf_append_right_gw Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [_htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

/-- `Unroll.check` for `cutInWithGetWarp`. -/
noncomputable def checkWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithGetWarp ctx layout (Nested.resume p r) f

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Unroll.iterCont` using `Cursor.siteWithGetWarp` and `unitHeadWithGetWarp?`. -/
noncomputable def iterContWithGetWarp (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (Cursor.siteWithGetWarp signals t && (Macro.rebinds t).isEmpty) ||
        (unitHeadWithGetWarp? signals t).isSome then
      .cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- `Unroll.dynK` using `iterContWithGetWarp`. -/
noncomputable def dynKWithGetWarp (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs =>
    scopeW i v Wb (iterContWithGetWarp ctx signals chk i v (units i B vs ++ after)
      (dynKWithGetWarp i B Wb after K vs))

/-- `Unroll.plain` using `stopWithGetWarp` and `dynamicCellsWithGetWarp?`. -/
noncomputable def plainWithGetWarp (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library) (Wb : Walk) : Walk :=
  if stopWithGetWarp signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCellsWithGetWarp? (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) =>
      .cond (dynPlan l i) (planReads · l) (dynKWithGetWarp ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stopWithGetWarp signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Unroll.walkS` using `stopWithGetWarp`. -/
noncomputable def walkSWithGetWarp : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stopWithGetWarp signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stopWithGetWarp signals) yes ||
        Macro.anyNestedList (stopWithGetWarp signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithGetWarp yes after K lib
        | .boolean Bool.false => walkLWithGetWarp no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plainWithGetWarp ctx signals chk s after K lib (walkLWithGetWarp body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithGetWarp ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- `Unroll.walkL` using `stopWithGetWarp`. -/
noncomputable def walkLWithGetWarp : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithGetWarp s (ss ++ after) (walkLWithGetWarp ss after K lib) lib
end

end

/-- `Unroll.walk` supporting `T.get_warp` inside local branches and `T.serial` loops. -/
noncomputable def walkWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetWarp ctx p.signals (checkWithGetWarp ctx layout p) p.todo []
        (.leaf (checkWithGetWarp ctx layout p []) []) lib)
  else Nested.flatWithGetWarp ctx layout p lib

/-- `Unroll.program` supporting `T.get_warp` inside local branches and `T.serial` loops. -/
noncomputable def programWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithGetWarp ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithGetWarp ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetWarp ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

/-- `Unroll.threadLaunch` with `Unroll.programWithGetWarp`. -/
noncomputable def threadLaunchWithGetWarp (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetWarp a.worker a.signalRegion
        else blockedGetWarp actor
      | none => blockedGetWarp actor }

/-- `Unroll.threadLaunchLib` with `Unroll.programWithGetWarp`. -/
noncomputable def threadLaunchLibWithGetWarp (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetWarp a.worker a.signalRegion (lib a)
        else blockedGetWarp actor
      | none => blockedGetWarp actor }

end VeriTile.TileLang.Scale.Unroll

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- `Nested.threadLaunchAt` with `Unroll.threadLaunchLibWithGetWarp`. -/
noncomputable def threadLaunchAtWithGetWarp (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLibWithGetWarp env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

end VeriTile.TileLang.Scale.Nested
