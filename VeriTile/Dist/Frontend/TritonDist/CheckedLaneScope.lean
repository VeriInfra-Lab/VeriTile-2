import VeriTile.Dist.Frontend.TritonDist.Segments

/-! Checked lane-source call scope (ck(b), #1097), the A14 lane-source call clause.
This is a fork-side source check, not a new primitive or an extension of A13.
It is used only by the explicit checked procedure adapter: the ordinary
explicit and implicit region frontends retain their existing refusal rules.
The generated region names come from that adapter's fresh lexical bindings,
not from a source spelling. Before that adapter emits any synthetic region,
each reachable source path must provide the entry and closing evidence.

The clause, signed on 2026-12-06 (#183), is quoted in
documents/dist/PrimitiveSources.md, A14; its source is
https://github.com/VeriInfra-Lab/VeriTile-2/issues/1097#issuecomment-7438974766 .
The checked source paths are straight-line code, launch-determined
branches and CTA loops `for i in range(…)` whose header is
launch-determined (clause item 4, #1476 Q2 (i)). A loop body is
path-checked from the loop entry and again from the state at its own end;
both passes must emit the same body and end in the same state, so every
iteration is the second one. The continuation is checked after zero trips
and after one or more; when the two differ, the loop is guarded by its
trip condition (`n > 0` or `a < b`), and refused for a stepped range.
Other loops containing a scope/barrier are rejected. Two A13 readings of
#1476 Q1 (b), signed by the owner on 2026-12-12 with scope (B), are checked
here syntactically: a barrier with no event and no memory
access since the previous barrier on its path does no work, and a thread-0
branch immediately followed by `__syncthreads()` is closed by that barrier.
A launch premise `launch_positive [x]` (D3 `nnodes ≥ 1`, accepted by the owner
on 2026-12-12) guards the kernel by `x > 0` from the first statement after the
single top-level binding of `x` that is not an assignment, and prunes the
zero-trip continuation of `range(x)` loops. The existing lane-body uniform-loop check
still applies inside the helper. CTA early returns are refused, and the A9
flag must specialize to the literal true. The adapter also conservatively
refuses lane-derived scalar bindings between the call and closer, an
unconsumed separating CTA barrier before an ordinary explicit region, and
data-dependent branch work before a checked call unless a separator
discharges that work. These are source acceptance limitations, not
additional assumptions in the signed clause.

A13 reading 3 (#1476, D3 repairs C8 and C11; signed 2026-12-15, owner list 34) is applied
only in a declaration that sets `tritonDist.a13Reading3`, which
`scripts/check_implicit_region_exceptions.py` allows only on the repaired D3
quotation and on this reading's tests (Coverage). Where it is enabled, a branch
`if t == 0:` (`t` bound by `tid(0)`) whose body has a `signal_op`, with a CTA
`quiet` later in its statement list, is checked by
`reading3`: a body of `NVSHMEM_SIGNAL_SET` calls and `range` loops with
launch-determined arguments; entry (a), an opening `__syncthreads` immediately
before it in the same statement list (`Flow.prevBarrier`), or entry (b), no CTA
work since the kernel start (`Flow.worked`); exit, a CTA `quiet` next on the
path and then an exit barrier. A CTA `__syncthreads` exit barrier is consumed
only when the branch, the `quiet` and the barrier are consecutive statements of
one list (`Flow.armEnds` marks the ends of split `if` arms); a cooperative
`barrier_on_this_grid` keeps its A9 events. The opening and a consumed exit
barrier emit nothing. The branch is emitted after the reserved marker binding
`reading3Marker`, which the region front end (`forkBlock`) requires before it
issues the branch as thread 0's signals on a region path. Each refusal names
its own condition. A consumed exit barrier does not set the reading-1 `quiet`
flag. Where the reading is not enabled, the target shape is refused with its
own message.
-/
namespace VeriTile.Dist.Frontend.TritonDist.CheckedLaneScope
open Lean Elab Term VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist
open private regionSyntax? isCtaBarrier scalarExpr branchCondition? arms replaceArms
  sourceNames threadIndexBinding rangeLoop? threadZeroBranch threadZeroWait checkedExitMarker
  reading3Marker isReading3Marker
  from VeriTile.Dist.Frontend.TritonDist.Segments

open private allWrites from VeriTile.Dist.Frontend.TritonDist.SignedIntegers

private abbrev Statement := TSyntax `tritonStmt
private abbrev Operand := TSyntax `tritonExpr

private def names (raw : Syntax) : List Name :=
  (sourceNames raw).map Name.eraseMacroScopes

private def k11Args? (raw : Syntax) : Option (Array Operand) := do
  guard (raw.isOfKind ``commonStmt)
  let `(commonCallStmt| barrier_all_intra_node_atomic_cas_block(
    $a:tritonExpr, $b:tritonExpr, $c:tritonExpr, $d:tritonExpr)) :=
    (⟨raw[0]⟩ : TSyntax `commonCallStmt) | none
  return #[a,b,c,d]

private def explicitRegion (raw : Syntax) : Bool :=
  (regionSyntax? raw).isSome || (k11Args? raw).isSome

private def checkedRegion (ids : List Name) (raw : Syntax) : Bool :=
  (regionSyntax? raw).any fun (i, _, _) => ids.contains i.getId.eraseMacroScopes

private def gridArgs? (raw : Syntax) : Option (Operand × Operand) := do
  guard (raw.isOfKind ``commonStmt)
  match (⟨raw[0]⟩ : TSyntax `commonCallStmt) with
  | `(commonCallStmt| barrier_on_this_grid($ptr:tritonExpr, $flag:tritonExpr))
  | `(commonCallStmt| barrier_on_this_grid($ptr:tritonExpr, use_cooperative=$flag:tritonExpr)) => some (ptr,flag)
  | _ => none

/-- A conservative, structural scalar-expression subset. In addition to
the existing replayable arithmetic, admit explicit pure casts and integer
scalar min/max/cdiv. Every identifier must then have scalar or pointer
provenance; this does not silently classify a vector alias as a scalar. -/
private partial def pureScalar (e : Operand) : Bool :=
  if scalarExpr e then Bool.true else
  match e with
  | `(tritonExpr| true) | `(tritonExpr| false) => Bool.true
  | `(tritonExpr| ($a:tritonExpr)) | `(tritonExpr| -$a:tritonExpr)
  | `(tritonExpr| not $a:tritonExpr)
  | `(tritonExpr| tl.cast($a:tritonExpr, $_:tritonDType)) => pureScalar a
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr == $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) | `(tritonExpr| $a:tritonExpr < $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr and $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) => pureScalar a && pureScalar b
  | _ => Bool.false

private def knownScalar (known : List Name) (e : Operand) : Bool :=
  pureScalar e && (names e.raw).all known.contains

private structure Flow where
  /-- CTA's own work since an admissible separating source barrier. Ordered
  work *inside* an explicit region does not clear earlier CTA-own work. -/
  dirty : Bool := Bool.false
  visited : Bool := Bool.false
  ordinary : Bool := Bool.false
  pending : Bool := Bool.false
  /-- An actual source barrier held until it is consumed as entry evidence
  or emitted as an ordinary barrier. Only pure bindings/guards can intervene. -/
  separator : Option Syntax := none
  launch : List Name := []
  scalars : List Name := []
  laneAliases : List Name := []
  /-- No event and no memory access since the last CTA barrier on this path
  (#1476 Q1 (b), narrow exception; signed 2026-12-12). -/
  quiet : Bool := Bool.false
  /-- The held separator closes a thread-0 branch (#1476 Q1 (b), L293 reading;
  signed 2026-12-12); it is not an ordinary barrier. -/
  closer : Bool := Bool.false
  /-- Names bound by `tid(0)`. -/
  threadIndices : List Name := []
  /-- Launch-determined branch conditions decided on this path, with the arm
  taken. A fact is dropped when one of its names is written. -/
  facts : List (Syntax × Bool) := []
  /-- Launch premises of the adapter (`launch_positive`): names whose single
  top-level binding is assumed positive. Constant along the walk. -/
  premises : List Name := []
  /-- Trip guards `(x) > 0` of the launch premises whose guard encloses this
  point. Only these prune a zero-trip loop continuation. -/
  assumed : List Syntax := []
  /-- A13 reading 3 is enabled for this declaration. Constant along the walk. -/
  reading3 : Bool := Bool.false
  /-- Reading 3: the lengths of the continuations of the split `if` arms that
  enclose this point. A statement whose continuation has one of these lengths is
  the last statement of such an arm. Reset in a loop body. -/
  armEnds : List Nat := []
  /-- Reading 3: the previous statement in the same statement list was a CTA
  `__syncthreads`: `0` held as the separator, `1` dropped under reading 1,
  `2` a closing barrier of a lane-source call or of reading 2. -/
  prevBarrier : Option Nat := none
  /-- Reading 3 entry (b): the CTA did work on this path since the kernel start. -/
  worked : Bool := Bool.false
  /-- Reading 3 is not enabled: the next statement is checked by the old rules only. -/
  oldRules : Bool := Bool.false
  /-- Reading 3 entry (b): names bound, outside the walk's scalars, to a value that is
  not work (`r3Value`), unchanged since. -/
  r3Values : List Name := []
  /-- The integer constexprs of the kernel. Constant along the walk. -/
  r3Constants : List Name := []
  /-- Reading 3: the last barrier on this path was a consumed exit barrier. It selects
  the refusal message only (owner list 19); no check depends on it. -/
  r3Exit : Bool := Bool.false

private abbrev CheckM := StateT Nat TermElabM

/-- The may-join of the end states of a loop body's paths. Each check of the
walk is monotone in these fields. The emitted text depends on `pending` and
`separator`, which every joined state has cleared, and on `quiet`, `closer` and
`facts`: `quiet` is kept only when both are quiet, `closer` resets with the
separator, and only facts of both are kept, so the join drops fewer barriers
and prunes fewer arms than either path. -/
private def Flow.join (a b : Flow) : Flow :=
  { dirty := a.dirty || b.dirty, visited := a.visited || b.visited
    ordinary := a.ordinary || b.ordinary, quiet := a.quiet && b.quiet
    launch := a.launch.filter b.launch.contains, scalars := a.scalars.filter b.scalars.contains
    laneAliases := (a.laneAliases ++ b.laneAliases).eraseDups
    threadIndices := a.threadIndices.filter b.threadIndices.contains
    facts := a.facts.filter b.facts.contains, premises := a.premises
    assumed := a.assumed.filter b.assumed.contains
    reading3 := a.reading3, armEnds := a.armEnds, worked := a.worked || b.worked, r3Exit := a.r3Exit || b.r3Exit
    r3Values := a.r3Values.filter b.r3Values.contains, r3Constants := a.r3Constants }

private def Flow.same (a b : Flow) : Bool :=
  let eq (x y : List Name) := x.all y.contains && y.all x.contains
  a.dirty == b.dirty && a.visited == b.visited && a.ordinary == b.ordinary && a.quiet == b.quiet &&
    eq a.threadIndices b.threadIndices &&
    a.facts.all b.facts.contains && b.facts.all a.facts.contains &&
    a.assumed.all b.assumed.contains && b.assumed.all a.assumed.contains &&
    !a.pending && !b.pending && a.separator.isNone && b.separator.isNone &&
    eq a.launch b.launch && eq a.scalars b.scalars && eq a.laneAliases b.laneAliases &&
    a.worked == b.worked && eq a.r3Values b.r3Values

/-- The condition that a `range` loop runs at least once, when it is a
single comparison: `range(n)` and `range(0, n)` give `n > 0`, `range(a, b)`
gives `a < b`. Other forms have none. -/
private def tripGuard? (zeroStart : Bool) (header : Array Operand) : CheckM (Option Operand) := do
  match header.toList with
  | [n] => return some (← `(tritonExpr| ($n:tritonExpr) > 0))
  | [a, b] => if zeroStart then return none else return some (← `(tritonExpr| ($a:tritonExpr) < ($b:tritonExpr)))
  | _ => return none

private def assignment (raw : Syntax) : Bool :=
  match (⟨raw⟩ : Statement) with
  | `(tritonStmt| $_:ident = $_:tritonExpr) => Bool.true
  | _ => Bool.false

/-- A binding of the procedure inliner's fresh alias for a pointer actual (`DistProcedures.fresh`). -/
private def procAlias (raw : Syntax) : Bool :=
  match (⟨raw⟩ : Statement) with
  | `(tritonStmt| $id:ident = $_:tritonExpr) => id.getId.eraseMacroScopes.toString.startsWith "vt_dist_proc_"
  | _ => Bool.false

private def missingExit : String :=
  "TritonDist: implicit region requires a closing __syncthreads before CTA work"

private def ordinaryBarrier : String :=
  "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"

private def flush (s : Flow) : CheckM (Array Statement × Flow) := do
  let some barrier := s.separator | return (#[], s)
  if s.closer then return (#[⟨barrier⟩], {s with separator := none, closer := Bool.false})
  if s.visited then throwError ordinaryBarrier
  return (#[⟨barrier⟩], {s with separator := none, ordinary := Bool.true})

/-- Only source operations at CTA scope enter this classifier. A real
explicit region is one operation here, not a tree of CTA statements. -/
private partial def hasScope (raw : Syntax) : Bool :=
  explicitRegion raw || isCtaBarrier raw || (gridArgs? raw).isSome ||
    raw.getArgs.any hasScope

/-- The continuation walk covers branches and explicit regions, not early
function exit. Reject a return in the selected CTA source rather than
assuming that its lexical continuation is reached. Stored lane procedures
already require implicit return. -/
private partial def hasReturn (raw : Syntax) : Bool :=
  (raw.isAtom && raw.getAtomVal == "return") || raw.getArgs.any hasReturn

private def forget (s : Flow) (raw : Syntax) : Flow :=
  let changed := allWrites raw ++ ((regionSyntax? raw).map (fun (i,n,_) => [i.getId.eraseMacroScopes,n.getId.eraseMacroScopes])).getD []
  {s with
    launch := s.launch.filter (!changed.contains ·)
    scalars := s.scalars.filter (!changed.contains ·)
    laneAliases := s.laneAliases.filter (!changed.contains ·)
    threadIndices := s.threadIndices.filter (!changed.contains ·)
    r3Values := s.r3Values.filter (!changed.contains ·)
    facts := s.facts.filter fun f => !(names f.1).any changed.contains}


/-! A13 reading 3 (#1476, D3 repairs C8 and C11; signed 2026-12-15, owner list 34). -/

private def r3Msg (what : String) : String := s!"TritonDist: A13 reading 3 {what}"
private def r3NotEnabled : String :=
  "TritonDist: A13 reading 3 is not enabled in this declaration (tritonDist.a13Reading3)"
private def r3BodyMsg : String :=
  r3Msg "requires an elected branch body of NVSHMEM_SIGNAL_SET signal_op calls and range loops only"
private def r3ArgsMsg : String :=
  r3Msg "requires signal arguments and loop headers that read no memory, thread index or lane alias"
private def r3EntryMsg : String :=
  r3Msg "requires an opening __syncthreads immediately before the elected branch in the same statement list, or no CTA work before it"
private def r3ClosingMsg : String :=
  r3Msg "does not take the closing barrier of a lane-source call or of reading 2 as the opening barrier"
private def r3QuietMsg : String := r3Msg "requires a CTA quiet immediately after the elected branch"
private def r3ExitMsg : String :=
  r3Msg "requires the quiet after the elected branch to be followed immediately by an exit barrier"
private def r3ListMsg : String :=
  r3Msg "does not consume a CTA __syncthreads reached after leaving an enclosing if (not an exit barrier)"
private def r3GridMsg : String :=
  r3Msg "requires a cooperative barrier_on_this_grid exit with a launch-determined pointer"
private def laneDependent : String :=
  "TritonDist: unsupported region control or lane-dependent CTA statement"

private def r3Quiet (raw : Syntax) : Bool :=
  raw.isOfKind ``pendingShmemStmt &&
    match (⟨raw[0]⟩ : TSyntax `shmemCallStmt) with
    | `(shmemCallStmt| libshmem_device.quiet()) => Bool.true
    | _ => Bool.false

private def r3Signal? (raw : Syntax) : Option (Array Operand × Operand) := do
  guard (raw.isOfKind ``pendingShmemStmt)
  let `(shmemCallStmt| libshmem_device.signal_op($p:tritonExpr, $v:tritonExpr, $op:tritonExpr, $pe:tritonExpr)) :=
    (⟨raw[0]⟩ : TSyntax `shmemCallStmt) | none
  return (#[p, v, pe], op)

/-- The operands of a reading-3 body (signal arguments and loop headers), each
with the indices of its enclosing loops in the body; `none` when the body has a
statement other than a `NVSHMEM_SIGNAL_SET` `signal_op` or a `range` loop of such. -/
private partial def r3Body (loops : List Name) (body : Array Syntax) : Option (List (Operand × List Name)) := do
  let mut out := []
  for st in body do
    if let some (args, op) := r3Signal? st then
      let `(tritonExpr| $o:ident) := op | none
      guard (o.getId.eraseMacroScopes == `libshmem_device.NVSHMEM_SIGNAL_SET)
      out := out ++ args.toList.map (·, loops)
    else
      let some (i, _, header, inner) := rangeLoop? st | none
      out := out ++ header.toList.map (·, loops) ++ (← r3Body (i.eraseMacroScopes :: loops) inner)
  return out

/-- A branch `if t == 0:` (no `else`) with `t` bound by `tid(0)`, whose body has a
`signal_op` and is not a reading-2 wait. -/
private def r3Candidate (s : Flow) (raw : Syntax) : Option (Array Syntax) := do
  let t ← s.threadIndices.find? fun t => (threadZeroBranch t ⟨raw⟩).isSome
  let body ← threadZeroBranch t ⟨raw⟩
  guard (!threadZeroWait (t :: s.laneAliases) body)
  guard (raw.find? fun n => (r3Signal? n).isSome).isSome
  return body.map (·.raw)

private partial def r3Store (raw : Syntax) : Bool :=
  let h := if raw.getNumArgs > 0 && raw[0].isAtom then raw[0].getAtomVal.trimAscii.toString else ""
  ["st", "st(", "tl.store", "tl.store(", "atomic_add", "atomic_cas"].contains h || h.startsWith "tl.atomic_" ||
    raw.getArgs.any r3Store

private partial def r3Load (raw : Syntax) : Bool :=
  let h := if raw.getNumArgs > 0 && raw[0].isAtom then raw[0].getAtomVal.trimAscii.toString else ""
  ["ld", "ld(", "tl.load", "tl.load("].contains h || raw.getArgs.any r3Load

/-- `tl.constexpr(p.dtype.element_ty.primitive_bitwidth)` of a pointer `p` (the element width). -/
private def r3Width (s : Flow) (e : Operand) : Bool :=
  let a := if e.raw.getKind == choiceKind then e.raw[0] else e.raw
  a.getKind.componentsRev.head? == some `constexprCall &&
    match names a with
    | [.str (.str (.str p "dtype") "element_ty") "primitive_bitwidth"] =>
      s.scalars.contains p && !s.laneAliases.contains p
    | _ => Bool.false

/-- Reading 3 entry (b): a value whose binding is not work, beyond the walk's scalar
bindings: built from scalars, names already bound to such values, `tl.cast`,
arithmetic, an element width `tl.constexpr(…)`, and `x if c else y` with `c` built
from literals and constexprs only. -/
private partial def r3Value (s : Flow) (e : Operand) : Bool :=
  let ok := fun (x : Name) => (s.scalars.contains x || s.r3Values.contains x) && !s.laneAliases.contains x
  if pureScalar e && (names e.raw).all ok then Bool.true else
  match e with
  | `(tritonExpr| ($x:tritonExpr if $c:tritonExpr else $y:tritonExpr)) =>
    pureScalar c && (names c.raw).all s.r3Constants.contains && r3Value s x && r3Value s y
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) =>
    r3Value s a && r3Value s b
  | `(tritonExpr| ($a:tritonExpr)) | `(tritonExpr| tl.cast($a:tritonExpr, $_:tritonDType)) => r3Value s a
  | _ => r3Width s e

/-- The refusal for a statement between the elected branch and its `quiet`. -/
private def r3Between (q : Syntax) : String :=
  if (q.find? explicitRegion).isSome then r3Msg "refuses a procedure call between the elected branch and its quiet"
  else if (q.find? fun n => (branchCondition? n).isSome).isSome then
    r3Msg "refuses a branch between the elected branch and its quiet"
  else if r3Store q then r3Msg "refuses a store between the elected branch and its quiet"
  else if assignment q && r3Load q then r3Msg "refuses a load between the elected branch and its quiet"
  -- The inliner's alias of a pointer actual (`vt_dist_proc_…`) starts a CTA procedure call (R20).
  else if assignment q && !procAlias q then
    r3Msg "refuses a binding between the elected branch and its quiet"
  else r3QuietMsg

/-- The target shape: the branch, a CTA `quiet`, then a `__syncthreads` or a grid barrier. -/
private def r3Shape (rest : List Syntax) : Bool :=
  match rest with
  | q :: e :: _ => r3Quiet q && (isCtaBarrier e || (gridArgs? e).isSome)
  | _ => Bool.false

/-- A barrier whose continuation is `rest` is adjacent to the next statement only
when it does not end a split `if` arm. -/
private def adjacent (s : Flow) (rest : List Syntax) (kind : Nat) : Option Nat :=
  if s.armEnds.contains rest.length then none else some kind

/-- Check the actual inlined caller with its lexical continuation. Splitting
at a launch-determined branch carries the continuation into each arm:
each concrete path evaluates the same guards and CTA operations in source
order, with no dynamic duplication. This is necessary when a scan in one
arm is closed in a later arm, but that same barrier on another path is
ordinary CTA work. It avoids guessing the relation between program_id and
num_programs from an unconstrained model state. The only moved operations
are already-checked handoffs and separators across pure bindings/guards.
We fail closed if the bounded planning pass would become too large. -/
private partial def walk (ids : List Name) (s : Flow) (body : List Syntax)
    (k : Flow → CheckM (Array Statement)) : CheckM (Array Statement) := do
  let budget ← get
  if budget == 0 then throwError "TritonDist: checked source scope path budget exceeded"
  set (budget - 1)
  match body with
  | [] => k s
  | raw :: rest =>
    let adj := s.prevBarrier
    let old := s.oldRules
    -- Reading 3: an arm whose continuation is longer than `rest` has been left (an
    -- enclosing arm's continuation is never longer). Without this, a sibling `if` exited
    -- earlier whose continuation length equals `rest.length` (D3 L195 against L302) would
    -- mark this statement as an arm end.
    let s := {s with prevBarrier := none, oldRules := Bool.false, armEnds := s.armEnds.filter (· ≤ rest.length)}
    -- C2 routing (#1621, coordinator tier A): a branch with no CTA `quiet` later in its
    -- statement list (D3 L242) is outside the reading and stays under the old rules.
    if !old && rest.any r3Quiet then if let some body := r3Candidate s raw then
      if !s.reading3 then
        if r3Shape rest then
          -- The target shape where the reading is not enabled: the old rules decide, with this message.
          return ← tryCatch (walk ids {s with prevBarrier := adj, oldRules := Bool.true} (raw :: rest) k) fun ex => do
            if [ordinaryBarrier, laneDependent].contains (← ex.toMessageData.toString) then
              throwErrorAt raw r3NotEnabled
            throw ex
      else
        if s.pending then throwErrorAt raw missingExit
        let some operands := r3Body [] body | throwErrorAt raw r3BodyMsg
        let allowed := (s.scalars ++ s.r3Values).filter fun x => !s.laneAliases.contains x && !s.threadIndices.contains x
        unless operands.all (fun (e, loops) => knownScalar (loops ++ allowed) e) do throwErrorAt raw r3ArgsMsg
        if adj == some 2 then throwErrorAt raw r3ClosingMsg
        unless adj.isSome || !s.worked do throwErrorAt raw r3EntryMsg
        -- Entry (a): the held opening barrier is consumed. A barrier dropped under
        -- reading 1 leaves the earlier held barrier to the usual rules.
        let (before, s) ← if adj == some 0 then pure (#[], {s with separator := none, closer := Bool.false}) else flush s
        let some q := rest.head? | throwErrorAt raw r3QuietMsg
        unless r3Quiet q do throwErrorAt q (r3Between q)
        let some exit := rest.tail.head? | throwErrorAt q r3ExitMsg
        let rest' := rest.drop 2
        let markerId := mkIdent reading3Marker
        let marker ← `(tritonStmt| $markerId:ident = 0)
        let s := { (forget s raw) with dirty := Bool.true, quiet := Bool.false, worked := Bool.true }
        let out := before ++ #[marker, ⟨raw⟩, ⟨q⟩]
        if isCtaBarrier exit then
          unless !s.armEnds.contains rest.length && !s.armEnds.contains rest'.length.succ do
            throwErrorAt exit r3ListMsg
          -- Consumed: emits nothing and separates like any barrier (item 1), but it is
          -- not a previous barrier of reading 1, so `quiet` stays false.
          return out ++ (← walk ids {s with dirty := Bool.false, r3Exit := Bool.true} rest' k)
        if let some (ptr, flag) := gridArgs? exit then
          unless knownScalar s.scalars ptr && (match flag with | `(tritonExpr| true) => Bool.true | _ => Bool.false) do
            throwErrorAt exit r3GridMsg
          -- The grid barrier keeps its A9 events.
          return out ++ (← walk ids s (exit :: rest') k)
        throwErrorAt exit r3ExitMsg
    if explicitRegion raw then
      if s.pending then throwErrorAt raw missingExit
      if let some actuals := k11Args? raw then
        unless actuals.all (knownScalar s.scalars) do
          throwErrorAt raw "TritonDist: checked region requires effect-free explicit-region actuals"
      let actualChecked := checkedRegion ids raw
      if actualChecked then
        if s.dirty then
          throwErrorAt raw (if s.r3Exit then
            "TritonDist: implicit region requires a separating __syncthreads after CTA work (the last barrier was an exit barrier consumed by A13 reading 3)"
            else "TritonDist: implicit region requires a separating __syncthreads after CTA work")
        if s.ordinary then throwErrorAt raw ordinaryBarrier
        -- A held source separator represents the entry, never another
        -- region's closing barrier. The checked call's closing evidence
        -- is still mandatory even though its generated handoff is here.
        let next := { (forget s raw) with
          separator := none, visited := Bool.true, pending := Bool.true, quiet := Bool.false, worked := Bool.true, r3Exit := Bool.false }
        return #[⟨raw⟩] ++ (← walk ids next rest k)
      else
        if s.ordinary || s.separator.isSome then throwErrorAt raw ordinaryBarrier
        -- The explicit region's own ordered work does not make a clean
        -- CTA path dirty, nor does it clear an earlier CTA-owned access.
        return #[⟨raw⟩] ++ (← walk ids { (forget s raw) with visited := Bool.true, quiet := Bool.false, worked := Bool.true } rest k)
    if isCtaBarrier raw then
      if s.pending then
        -- The source barrier is consumed by precisely this call; no
        -- separator is left for a second call. The reserved marker tells
        -- `forkBlock` that the call's exit is clean (#1534); it emits nothing.
        let next := {s with pending := Bool.false, dirty := Bool.false, quiet := Bool.true, worked := Bool.true, r3Exit := Bool.false}
        let marker := mkIdent checkedExitMarker
        return #[← `(tritonStmt| $marker:ident = 0)] ++
          (← walk ids {next with prevBarrier := adjacent s rest 2} rest k)
      -- #1476 Q1 (b), narrow exception (signed 2026-12-12): a barrier with no event
      -- and no memory access since the previous barrier on this path does no work.
      if s.quiet then return ← walk ids {s with prevBarrier := adjacent s rest 1} rest k
      let (before, next) ← flush s
      let next := {next with dirty := Bool.false, separator := some raw, r3Exit := Bool.false}
      let next := {next with closer := Bool.false, quiet := Bool.true, worked := Bool.true}
      return before ++ (← walk ids {next with prevBarrier := adjacent s rest 0} rest k)
    if let some (ptr,flag) := gridArgs? raw then
      if s.pending then
        unless knownScalar s.scalars ptr do throwErrorAt raw missingExit
        unless (match flag with | `(tritonExpr| true) => Bool.true | _ => Bool.false) do
          throwErrorAt raw "TritonDist: checked region grid exit requires cooperative A9"
        -- A9 is retained. The region exit handoff is before the A9 event,
        -- not a claim about the implementation of the grid helper.
        return #[⟨raw⟩] ++ (← walk ids {s with pending := Bool.false, dirty := Bool.true, quiet := Bool.false, worked := Bool.true} rest k)
    if let some cond := branchCondition? raw then
      let alternatives := arms raw
      let relevant := s.pending || s.separator.isSome || hasScope raw || rest.any hasScope
      if relevant && knownScalar s.launch cond then
        let arm (yes : Bool) := (if yes then alternatives[0]! else alternatives[1]?.getD #[]).toList ++ rest
        -- A repeated test of a decided condition whose names are unchanged
        -- (e.g. `pid == 0` at D3 L137, L183 and L235) takes the known arm only.
        -- Reading 3: the arm's last statement is followed by `rest` (`Flow.armEnds`).
        let s := {s with armEnds := rest.length :: s.armEnds}
        if let some (_, taken) := s.facts.find? (·.1 == cond.raw) then
          return ← walk ids s (arm taken) k
        let yes ← walk ids {s with facts := (cond.raw, Bool.true) :: s.facts} (arm Bool.true) k
        let no ← walk ids {s with facts := (cond.raw, Bool.false) :: s.facts} (arm Bool.false) k
        let branch ← `(tritonStmt| if $cond:tritonExpr { $yes* } else { $no* })
        return #[branch]
      if s.pending || s.separator.isSome || hasScope raw then
        if (names cond.raw).any s.laneAliases.contains then
          throwErrorAt raw "TritonDist: unsupported region control or lane-dependent CTA statement"
        throwErrorAt raw "TritonDist: region requires launch-determined control"
    if let `(tritonStmt| $id:ident : tl.constexpr = $rhs:tritonExpr) := (⟨raw⟩ : Statement) then
      unless knownScalar s.launch rhs do
        throwErrorAt raw "TritonDist: checked region constexpr requires launch-determined value"
      let id := id.getId.eraseMacroScopes
      let next := {s with
        launch := id :: s.launch.erase id
        scalars := id :: s.scalars.erase id
        facts := s.facts.filter fun f => !(names f.1).contains id }
      return #[⟨raw⟩] ++ (← walk ids next rest k)
    if let `(tritonStmt| $id:ident = $rhs:tritonExpr) := (⟨raw⟩ : Statement) then
      if knownScalar s.scalars rhs then
        let id := id.getId.eraseMacroScopes
        let dependsOnLane := (names rhs.raw).any s.laneAliases.contains
        if s.pending && dependsOnLane then
          throwErrorAt raw "TritonDist: unsupported region control or lane-dependent CTA statement"
        let next := {s with
          launch := if knownScalar s.launch rhs then id :: s.launch.erase id else s.launch.erase id
          scalars := id :: s.scalars.erase id
          laneAliases := if dependsOnLane then id :: s.laneAliases.erase id else s.laneAliases.erase id
          facts := s.facts.filter fun f => !(names f.1).contains id }
        -- Launch premise (`launch_positive`, D3 `nnodes ≥ 1`, owner 2026-12-12):
        -- the kernel runs on only under `id > 0`, from the first statement after
        -- the assignments that follow this binding; a launch that breaks the
        -- premise runs that prefix of the source and stops. The assignments stay
        -- outside the guard because a pointer parameter rebound under a runtime
        -- `if` is refused (D3 L131). The fact prunes zero-trip continuations of
        -- `range(id)` loops (`tripGuard?` builds the same test).
        if s.premises.contains id then
          unless knownScalar s.launch rhs && !dependsOnLane do
            throwErrorAt raw "TritonDist: launch premise requires a launch-determined binding"
          let ident := mkIdent id
          let bound : Operand ← `(tritonExpr| $ident:ident)
          let some guard ← tripGuard? Bool.false #[bound]
            | throwErrorAt raw "TritonDist: launch premise requires a launch-determined binding"
          let pre := rest.takeWhile assignment
          let guarded (t : Flow) : CheckM (Array Statement) := do
            let inner : Flow := { t with facts := (guard.raw, Bool.true) :: t.facts, assumed := guard.raw :: t.assumed }
            let taken ← walk ids inner (rest.drop pre.length) k
            return #[← `(tritonStmt| if $guard:tritonExpr { $taken* })]
          return #[⟨raw⟩] ++ (← walk ids next pre guarded)
        return #[⟨raw⟩] ++ (← walk ids next rest k)
      if s.premises.contains id.getId.eraseMacroScopes then
        throwErrorAt raw "TritonDist: launch premise requires a launch-determined binding"
    if let some id := threadIndexBinding ⟨raw⟩ then
      if s.pending then throwErrorAt raw "TritonDist: unsupported region control or lane-dependent CTA statement"
      return #[⟨raw⟩] ++ (← walk ids { (forget s raw) with
        scalars := id.eraseMacroScopes :: s.scalars.erase id.eraseMacroScopes
        laneAliases := id.eraseMacroScopes :: s.laneAliases.erase id.eraseMacroScopes
        threadIndices := id.eraseMacroScopes :: s.threadIndices.erase id.eraseMacroScopes } rest k)
    -- Any other loop containing a checked scope or a closing barrier is not
    -- treated as a scalar statement: zero trips, repeated consumption and
    -- loop-carried control would otherwise escape the path check.
    if s.pending && !((arms raw).isEmpty) then
      throwErrorAt raw "TritonDist: region requires launch-determined control"
    if let some (i, zeroStart, header, loopBody) := rangeLoop? raw then
      -- A header of literals only is unrolled by the control-flow normalizer,
      -- and the region frontend does not plan the unrolled form: such loops
      -- keep the refusal below (list cr, cr.1).
      if hasScope raw && header.any (fun e => !(names e.raw).isEmpty) then
        let i := i.eraseMacroScopes
        unless header.all (knownScalar s.launch) do
          throwErrorAt raw "TritonDist: region requires launch-determined control"
        -- The index is launch-determined in each iteration; it is not bound after the loop.
        let enter (t : Flow) : Flow := { t with
          launch := i :: t.launch.erase i, scalars := i :: t.scalars.erase i
          laneAliases := t.laneAliases.erase i, threadIndices := t.threadIndices.erase i
          facts := t.facts.filter fun f => !(names f.1).contains i,
          armEnds := [], prevBarrier := none }
        let leave (t : Flow) : Flow := let t := forget t raw
          { t with launch := t.launch.erase i, scalars := t.scalars.erase i, armEnds := s.armEnds, prevBarrier := none }
        let ends ← IO.mkRef ([] : List Flow)
        let close : Flow → CheckM (Array Statement) := fun e => do
          if e.pending then throwErrorAt raw missingExit
          let (barrier, e) ← flush e
          ends.modify (e :: ·)
          return barrier
        let pass (t : Flow) : CheckM (Array Statement × Flow) := do
          ends.set []
          let out ← walk ids (enter t) loopBody.toList close
          let e :: es ← ends.get | throwErrorAt raw "TritonDist: checked loop body has no path"
          return (out, es.foldl Flow.join e)
        let (first, e1) ← pass s
        let (second, e2) ← pass e1
        unless first.map (·.raw) == second.map (·.raw) && e1.same e2 do
          throwErrorAt raw "TritonDist: checked loop body requires a loop-invariant source path"
        let loop : Statement := ⟨replaceArms raw #[first.map (·.raw)]⟩
        let some_ ← walk ids (leave e1) rest k
        -- A trip condition assumed by a launch premise leaves no zero-trip
        -- continuation. A fact from an enclosing test does not prune: that
        -- would widen acceptance beyond the owner's premise (#1476, tier A).
        if let some guard ← tripGuard? zeroStart header then
          if s.assumed.contains guard.raw then return #[loop] ++ some_
        let none_ ← walk ids (leave s) rest k
        if some_.map (·.raw) == none_.map (·.raw) then return #[loop] ++ some_
        let some guard ← tripGuard? zeroStart header
          | throwErrorAt raw "TritonDist: checked loop continuation depends on the trip count"
        let taken := #[loop] ++ some_
        return #[← `(tritonStmt| if $guard:tritonExpr { $taken* } else { $none_* })]
    if hasScope raw && (gridArgs? raw).isNone then
      throwErrorAt raw "TritonDist: checked region requires a supported launch-determined source path"
    if s.pending then throwErrorAt raw missingExit
    let (before, next) ← flush s
    -- #1476 Q1 (b), L293 reading (signed 2026-12-12): `if idx == 0: W` with `idx`
    -- bound by `tid(0)`, W only waiting and reading no lane alias
    -- (`threadZeroWait`), immediately followed by `__syncthreads()`. W is CTA
    -- work as before; the barrier is its closing barrier, not an ordinary one.
    if let some idx := s.threadIndices.find? fun idx =>
        (threadZeroBranch idx ⟨raw⟩).any (threadZeroWait (idx :: s.laneAliases)) then
      if let barrier :: rest' := rest then
        if isCtaBarrier barrier && !hasScope raw then
          let _ := idx
          let after := { (forget next raw) with
            dirty := Bool.false, separator := some barrier, closer := Bool.true, quiet := Bool.true }
          return before.push ⟨raw⟩ ++ (← walk ids {after with prevBarrier := adjacent s rest' 2, worked := Bool.true} rest' k)
    -- Reading 3 entry (b): a binding of a value that is not work (`r3Value`) keeps `worked`.
    let value := match (⟨raw⟩ : Statement) with
      | `(tritonStmt| $id:ident = $rhs:tritonExpr) => if r3Value s rhs then some id.getId.eraseMacroScopes else none
      | _ => none
    let after := forget next raw
    let after := { after with worked := next.worked || value.isNone, r3Values := value.toList ++ after.r3Values }
    return before.push ⟨raw⟩ ++ (← walk ids { after with dirty := Bool.true, quiet := Bool.false } rest k)

/-- The fresh region IDs are supplied solely by the checked lexical
procedure expansion, never inferred from names in the user's input.
The whole-lane root form is deliberately not part of this pass. -/
def prepare (ids constants abi : List Name) (body : Array Statement) (premises : List Name := []) :
    TermElabM (Array Statement) := do
  unless !ids.isEmpty do return body
  if let some stmt := body.find? (fun stmt => hasReturn stmt.raw) then
    throwErrorAt stmt "TritonDist: checked region does not support early return"
  if let some stmt := body.find? (fun stmt => (stmt.raw.find? isReading3Marker).isSome) then
    throwErrorAt stmt "TritonDist: the name {reading3Marker} is reserved for A13 reading 3"
  -- Each premise names exactly one write in the body: a top-level scalar binding.
  for p in premises do
    let top := body.filter fun stmt => match stmt with
      | `(tritonStmt| $id:ident = $_:tritonExpr) => id.getId.eraseMacroScopes == p
      | _ => Bool.false
    let all := (body.toList.flatMap (allWrites ·.raw)).filter (· == p)
    unless top.size == 1 && all.length == 1 do
      throwError "TritonDist: launch premise {p} requires a single top-level binding"
  let finish (s : Flow) : CheckM (Array Statement) := do
    if s.pending then throwError missingExit
    return (← flush s).1
  let reading3 := tritonDist.a13Reading3.get (← getOptions)
  let init : Flow := { launch := constants, scalars := abi ++ constants, premises, reading3 }
  let (result, _) ← (walk ids { init with r3Constants := constants }
    (body.toList.map (·.raw)) finish).run 8192
  return result

end VeriTile.Dist.Frontend.TritonDist.CheckedLaneScope
