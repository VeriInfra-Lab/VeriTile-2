import VeriTile.TileLang.DSL.Accepted

/-! A3.5 (#87). Typed loop forms of an admitted TileLang `for` statement.

`Statement.loopForm` elaborates a loop header to one range (`start`, `stop`, `step`) per
binder and a schedule. The bounds and annotations stay source values: nothing is evaluated here,
so `T.Pipelined(n, num_stages=k)` keeps `k` symbolic. Signatures follow
`tilelang/language/loop.py` at tile-ai/tilelang@35850c06: `serial`/`Serial` and
Python `range` take `(start, stop, step)` with `stop` optional (L190, L298);
`vectorized`/`Vectorized` take `(start, stop)` (L323, L350); `Pipelined` takes
`(start, stop, num_stages=0)` (L113); `Parallel` takes the extents (L13);
`Persistent` takes `(domain, wave_size, index, group_size=8)` (L83).

`T.Parallel` carries the hook that A5.7 (#101) uses for its non-interference
obligation. `T.Pipelined` keeps `num_stages` as a marker that `LoopForm.erasePipelining`
erases (A5.8, #102). `T.Persistent` keeps its operands as markers; their meaning is #1552. -/
namespace VeriTile.TileLang
open Lean

/-- How a loop's iterations are scheduled. The operand of `pipelined` is a scheduling
annotation (A5.8, #102). What the operands of `persistent` mean is #1552. -/
inductive LoopSchedule where
  | serial
  | parallel
  | vectorized
  | pipelined (numStages : Value)
  | persistent (waveSize index groupSize : Value)
  deriving Repr, BEq, Inhabited

/-- The source operands `start`, `stop` and `step` of one binder. What the step means (a
negative step counts down; a zero step is a frontend error at the pin) is not modelled
here and belongs to A5. -/
structure LoopRange where
  binder : Name
  start : Value
  stop : Value
  step : Value
  deriving Repr, BEq, Inhabited

structure LoopForm where
  schedule : LoopSchedule
  /-- Outermost first: one range per binder. -/
  ranges : List LoopRange
  body : List Statement
  deriving Repr, BEq, Inhabited

namespace LoopForm

private def keyword (args : List Argument) (key : Name) : Option Value :=
  args.findSome? fun | .keyword k v => if k == key then some v else none | _ => none

/-- `(stop)`, `(start, stop)` or `(start, stop, step)`, as Python `range` reads them. -/
private def span (step : Bool) : List Value → Except String (Value × Value × Value)
  | [stop] => pure (.integer 0, stop, .integer 1)
  | [start, stop] => pure (start, stop, .integer 1)
  | [start, stop, by_] => if step then pure (start, stop, by_) else throw "this loop form takes no step"
  | _ => throw "a loop range takes one to three operands"

private def single (binders : List Name) (schedule : LoopSchedule) (body : List Statement)
    (r : Value × Value × Value) : Except String LoopForm := do
  let [i] := binders | throw "this loop form binds exactly one name"
  return ⟨schedule, [⟨i, r.1, r.2.1, r.2.2⟩], body⟩

private def extents (binders : List Name) (schedule : LoopSchedule) (body : List Statement)
    (stops : List Value) : Except String LoopForm := do
  unless binders.length == stops.length && !stops.isEmpty do
    throw "a loop binds one name per extent"
  return ⟨schedule, (binders.zip stops).map fun (i, e) => ⟨i, .integer 0, e, .integer 1⟩, body⟩

end LoopForm

/-- Elaborate one `for` statement. Admission (`Program.accepted`) decides which headers
reach here. This function rejects headers outside the pinned loop signatures, but not
every header that admission rejects: for example, it accepts a three-extent `T.Parallel`
and duplicate binders. -/
def Statement.loopForm : Statement → Except String LoopForm
  | .loop bs iter args body => do
    let pos := args.filterMap fun | .pos v => some v | _ => none
    let keys := args.filterMap fun | .keyword k _ => some k | _ => none
    let only (allowed : List Name) : Except String Unit := do
      unless keys.Nodup && keys.all allowed.contains do throw s!"unsupported keyword for {iter}"
    match iter with
    | `range | `T.Serial | `T.serial =>
      only []; LoopForm.single bs .serial body (← LoopForm.span true pos)
    | `T.Vectorized | `T.vectorized =>
      only []; LoopForm.single bs .vectorized body (← LoopForm.span false pos)
    | `T.Pipelined =>
      only [`num_stages]
      let stages := (LoopForm.keyword args `num_stages).getD (.integer 0)
      LoopForm.single bs (.pipelined stages) body (← LoopForm.span false pos)
    | `T.Parallel => only []; LoopForm.extents bs .parallel body pos
    | `T.Persistent =>
      only [`group_size]
      let (domain, wave, index, group) ← match pos, LoopForm.keyword args `group_size with
        | [.list d, w, i], g => pure (d, w, i, g.getD (.integer 8))
        | [.list d, w, i, g], none => pure (d, w, i, g)
        | _, _ => throw "T.Persistent takes a domain list, wave_size, index and group_size"
      LoopForm.extents bs (.persistent wave index group) body domain
    | _ => throw s!"{iter} is not a TileLang loop form"
  | _ => throw "not a loop"

/-- Every `for` statement of a statement, outer loops before the loops they contain. -/
def Statement.loops : Statement → List Statement
  | s@(.loop _ _ _ body) => s :: body.attach.flatMap fun ⟨x, _⟩ => x.loops
  | .kernel _ _ body | .role _ body | .whileLoop _ body => body.attach.flatMap fun ⟨x, _⟩ => x.loops
  | .branch _ a b => a.attach.flatMap (fun ⟨x, _⟩ => x.loops) ++ b.attach.flatMap fun ⟨x, _⟩ => x.loops
  | _ => []
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- The loop forms of an admitted program, in source order: the outer function,
then each macro, then the `prim_func`. -/
def Program.loops (p : Program) : Except String (List LoopForm) := do
  unless p.accepted do throw "program outside the admitted TileLang syntax"
  let procs := match p.definition with
    | .direct f => [f]
    | .factory f macros primFunc _ => f :: macros ++ [primFunc]
  (procs.flatMap fun f => f.body.flatMap Statement.loops).mapM Statement.loopForm

/-- The A5.7 (#101) hook: the iteration space and body of a `T.Parallel` loop, on which
A5.7 states the non-interference obligation. Other schedules carry none. -/
structure ParallelObligation where
  ranges : List LoopRange
  body : List Statement
  deriving Repr, BEq

def LoopForm.parallelObligation? (l : LoopForm) : Option ParallelObligation :=
  if l.schedule == .parallel then some ⟨l.ranges, l.body⟩ else none

/-- The A5.8 (#102) marker erasure for pipelining: the same ranges and body as a serial
loop. `T.Persistent` is not erased here, because one block's persistent loop does not
visit the whole domain; its meaning is #1552. -/
def LoopForm.erasePipelining (l : LoopForm) : LoopForm :=
  match l.schedule with
  | .pipelined _ => {l with schedule := .serial}
  | _ => l

end VeriTile.TileLang
