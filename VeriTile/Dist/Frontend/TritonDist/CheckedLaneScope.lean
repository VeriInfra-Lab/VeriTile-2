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
-/
namespace VeriTile.Dist.Frontend.TritonDist.CheckedLaneScope
open Lean Elab Term VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist
open private regionSyntax? isCtaBarrier scalarExpr branchCondition? arms replaceArms
  sourceNames threadIndexBinding rangeLoop? threadZeroBranch threadZeroWait checkedExitMarker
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
    assumed := a.assumed.filter b.assumed.contains }

private def Flow.same (a b : Flow) : Bool :=
  let eq (x y : List Name) := x.all y.contains && y.all x.contains
  a.dirty == b.dirty && a.visited == b.visited && a.ordinary == b.ordinary && a.quiet == b.quiet &&
    eq a.threadIndices b.threadIndices &&
    a.facts.all b.facts.contains && b.facts.all a.facts.contains &&
    a.assumed.all b.assumed.contains && b.assumed.all a.assumed.contains &&
    !a.pending && !b.pending && a.separator.isNone && b.separator.isNone &&
    eq a.launch b.launch && eq a.scalars b.scalars && eq a.laneAliases b.laneAliases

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
    facts := s.facts.filter fun f => !(names f.1).any changed.contains}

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
    if explicitRegion raw then
      if s.pending then throwErrorAt raw missingExit
      if let some actuals := k11Args? raw then
        unless actuals.all (knownScalar s.scalars) do
          throwErrorAt raw "TritonDist: checked region requires effect-free explicit-region actuals"
      let actualChecked := checkedRegion ids raw
      if actualChecked then
        if s.dirty then
          throwErrorAt raw "TritonDist: implicit region requires a separating __syncthreads after CTA work"
        if s.ordinary then throwErrorAt raw ordinaryBarrier
        -- A held source separator represents the entry, never another
        -- region's closing barrier. The checked call's closing evidence
        -- is still mandatory even though its generated handoff is here.
        let next := { (forget s raw) with
          separator := none, visited := Bool.true, pending := Bool.true, quiet := Bool.false }
        return #[⟨raw⟩] ++ (← walk ids next rest k)
      else
        if s.ordinary || s.separator.isSome then throwErrorAt raw ordinaryBarrier
        -- The explicit region's own ordered work does not make a clean
        -- CTA path dirty, nor does it clear an earlier CTA-owned access.
        return #[⟨raw⟩] ++ (← walk ids { (forget s raw) with visited := Bool.true, quiet := Bool.false } rest k)
    if isCtaBarrier raw then
      if s.pending then
        -- The source barrier is consumed by precisely this call; no
        -- separator is left for a second call. The reserved marker tells
        -- `forkBlock` that the call's exit is clean (#1534); it emits nothing.
        let marker := mkIdent checkedExitMarker
        return #[← `(tritonStmt| $marker:ident = 0)] ++
          (← walk ids {s with pending := Bool.false, dirty := Bool.false, quiet := Bool.true} rest k)
      -- #1476 Q1 (b), narrow exception (signed 2026-12-12): a barrier with no event
      -- and no memory access since the previous barrier on this path does no work.
      if s.quiet then return ← walk ids s rest k
      let (before, next) ← flush s
      let next := {next with dirty := Bool.false, separator := some raw}
      return before ++ (← walk ids {next with closer := Bool.false, quiet := Bool.true} rest k)
    if let some (ptr,flag) := gridArgs? raw then
      if s.pending then
        unless knownScalar s.scalars ptr do throwErrorAt raw missingExit
        unless (match flag with | `(tritonExpr| true) => Bool.true | _ => Bool.false) do
          throwErrorAt raw "TritonDist: checked region grid exit requires cooperative A9"
        -- A9 is retained. The region exit handoff is before the A9 event,
        -- not a claim about the implementation of the grid helper.
        return #[⟨raw⟩] ++ (← walk ids {s with pending := Bool.false, dirty := Bool.true, quiet := Bool.false} rest k)
    if let some cond := branchCondition? raw then
      let alternatives := arms raw
      let relevant := s.pending || s.separator.isSome || hasScope raw || rest.any hasScope
      if relevant && knownScalar s.launch cond then
        let arm (yes : Bool) := (if yes then alternatives[0]! else alternatives[1]?.getD #[]).toList ++ rest
        -- A repeated test of a decided condition whose names are unchanged
        -- (e.g. `pid == 0` at D3 L137, L183 and L235) takes the known arm only.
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
          facts := t.facts.filter fun f => !(names f.1).contains i }
        let leave (t : Flow) : Flow := let t := forget t raw
          { t with launch := t.launch.erase i, scalars := t.scalars.erase i }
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
          return before.push ⟨raw⟩ ++ (← walk ids { (forget next raw) with
            dirty := Bool.false, separator := some barrier, closer := Bool.true, quiet := Bool.true } rest' k)
    return before.push ⟨raw⟩ ++ (← walk ids { (forget next raw) with dirty := Bool.true, quiet := Bool.false } rest k)

/-- The fresh region IDs are supplied solely by the checked lexical
procedure expansion, never inferred from names in the user's input.
The whole-lane root form is deliberately not part of this pass. -/
def prepare (ids constants abi : List Name) (body : Array Statement) (premises : List Name := []) :
    TermElabM (Array Statement) := do
  unless !ids.isEmpty do return body
  if let some stmt := body.find? (fun stmt => hasReturn stmt.raw) then
    throwErrorAt stmt "TritonDist: checked region does not support early return"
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
  let (result, _) ← (walk ids { launch := constants, scalars := abi ++ constants, premises } (body.toList.map (·.raw)) finish).run 8192
  return result

end VeriTile.Dist.Frontend.TritonDist.CheckedLaneScope
