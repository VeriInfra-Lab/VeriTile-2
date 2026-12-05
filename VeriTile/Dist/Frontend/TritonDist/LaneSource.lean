import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers

/-! Explicit lane-source binding for a pasted JIT procedure executed by each
lane in an admitted SIMT region. It does not change the implicit-region
refusal, M7, or the warp roster checks. In particular, it refuses CTA-only
collectives and barriers under lane-dependent control. Compile-time boolean
cases are selected before distributed cuts are assigned.

The generated region is a representation of the **entire** all-lane Body.
Its synthetic A14 entry/exit handoffs are harmless only because there is
no source CTA work before or after them (the CTA arm is precisely entry
and exit). This is not authority to insert either handoff at a subroutine
call site: a lane-source fragment inside a caller must first establish
A14's signed implicit-region conditions at that site, or have an owner
decision. In particular, no synthetic exit may order surrounding CTA
memory or event work absent the source barrier. -/
namespace VeriTile.Dist.Frontend.TritonDist.LaneSource
open Lean Elab Term Meta Parser VeriTile.Triton VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open private branchCondition? arms isCtaBarrier sourceNames assignedNames
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private rejectArgumentMutation from VeriTile.Triton.DSL.CallSignature
open private boolean? from VeriTile.Triton.DSL.ClosedBooleanCalls

namespace PythonConditional
-- Keep the equivalent PastedControlSource grammar local: importing that
-- module would register its unscoped expression productions in all clients.
/-- A Python conditional expression cannot consume a later control statement. -/
def inlineOnly : Parser where
  info := epsilonInfo
  fn := fun _ state => if checkTailLinebreak state.stxStack.back then
    state.mkError "conditional expression must continue on the same line" else state
@[combinator_formatter inlineOnly]
def inlineOnlyFormatter : PrettyPrinter.Formatter := pure ()
@[combinator_parenthesizer inlineOnly]
def inlineOnlyParenthesizer : PrettyPrinter.Parenthesizer := pure ()
attribute [run_parser_attribute_hooks] inlineOnly
scoped syntax:10 (name := conditionalExpr) tritonExpr:11 inlineOnly " if " tritonExpr:11 " else " tritonExpr:10 : tritonExpr
open scoped VeriTile.Dist.Frontend.TritonDist.LaneSource.PythonConditional
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers


end PythonConditional
open scoped PythonConditional

private abbrev Operand := TSyntax `tritonExpr
private abbrev Statement := TSyntax `tritonStmt

private partial def parts? (raw : Syntax) : Option (Operand × Operand × Operand) := do
  if raw.getKind == choiceKind then return ← raw.getArgs.findSome? parts?
  let `(tritonExpr| $yes:tritonExpr if $cond:tritonExpr else $no:tritonExpr) := raw | none
  return (yes,cond,no)

/-- Direct conditional assignments become real control-flow branches, so a
distributed load in one arm is never hoisted before the guard. A pure
conditional operand retains the existing parenthesized expression form. -/
private partial def lower (values : List (Name × Bool)) (raw : Syntax) :
    MacroM (Array Syntax) := do
  if let `(tritonExpr| $id:ident) := raw then
    if let some value := values.lookup id.getId.eraseMacroScopes then
      let expr ← if value then `(tritonExpr| true) else `(tritonExpr| false)
      return #[expr.raw]
  if let `(tritonStmt| $dst:ident = $rhs:tritonExpr) := raw then
    if let some (yes,cond,no) := parts? rhs.raw then
      let a ← `(tritonStmt| $dst:ident = $yes:tritonExpr)
      let b ← `(tritonStmt| $dst:ident = $no:tritonExpr)
      let stmt ← `(tritonStmt| if $cond:tritonExpr { $a } else { $b })
      return ← lower values stmt.raw
  if let some (yes,cond,no) := parts? raw then
    if [yes.raw,cond.raw,no.raw].any fun s =>
        (s.find? fun n => (family? n.getKind).isSome).isSome then
      Macro.throwErrorAt raw "distributed conditional expression requires a direct assignment"
    let y : Operand := ⟨(← lower values yes.raw)[0]!⟩
    let c : Operand := ⟨(← lower values cond.raw)[0]!⟩
    let n : Operand := ⟨(← lower values no.raw)[0]!⟩
    if let some b := boolean? c then return #[if b then y.raw else n.raw]
    let e ← `(tritonExpr| ($y if $c else $n))
    return #[e.raw]
  if raw.getKind == choiceKind then return ← lower values raw[0]!
  if let some condition := branchCondition? raw then
    let lowered ← lower values condition.raw
    let alternatives := arms raw
    if let some selected := boolean? ⟨lowered[0]!⟩ then
      let chosen := if selected then alternatives[0]! else alternatives[1]?.getD #[]
      let mut result := #[]
      for st in chosen do result := result ++ (← lower values st)
      return result
  let mut children := #[]
  for child in raw.getArgs do children := children ++ (← lower values child)
  return #[raw.setArgs children]

/-- The explicit lane scope is not an opt-out for CTA work. Unknown helpers
are rejected; the bound warp helper is lane-local but has no numerical value
rule. The two launch queries are the only admitted DL forms in this scope. -/
private def uniformDL (raw : Syntax) : Bool :=
  if raw.isOfKind ``dlExpr then
    match (⟨raw[0]⟩ : TSyntax `distributedCallExpr) with
    | `(distributedCallExpr| dl.rank()) | `(distributedCallExpr| dl.num_ranks()) => Bool.true
    | _ => Bool.false
  else Bool.false

private def laneDependent (tainted : List Name) (raw : Syntax) : Bool :=
  (sourceNames raw).any tainted.contains ||
    (raw.find? fun n => (n.isOfKind ``pendingExtraExpr) ||
      (n.isOfKind ``StatementJitFunctions.helperCall && n[0].getId.eraseMacroScopes == `warp_prefix_sum_kernel) ||
      (n.isOfKind ``dlExpr && !uniformDL n)).isSome

private def unsupportedLaneCall (raw : Syntax) : Bool :=
  raw.isOfKind ``pendingShmemStmt || raw.isOfKind ``shmemWaitExpr || raw.isOfKind ``commonStmt ||
  raw.isOfKind ``dlStmt || (raw.isOfKind ``dlExpr && !uniformDL raw) ||
  raw.isOfKind ``ProcedureJitFunctions.effectCall ||
  (raw.isOfKind ``StatementJitFunctions.helperCall &&
    raw[0].getId.eraseMacroScopes != `warp_prefix_sum_kernel) ||
  (raw.isAtom && (["tl.load", "tl.load(", "tl.store", "tl.store(", "tl.debug_barrier", "tl.debug_barrier("].contains
    raw.getAtomVal.trimAscii.toString || ["tl.atomic_", "tl.async_"].any
      (fun stem => raw.getAtomVal.trimAscii.toString.startsWith stem)))

/-- Conservatively close lane dependence over all local writes, including
joins and loop-carried registers. Only the barrier check consumes this
classification; refusing an unknown control shape cannot fabricate an event. -/
private partial def flow (stmts : Array Syntax) (initial : List Name)
    (divergent : Bool) (checking : Bool) : Except String (List Name) := do
  let mut tainted := initial
  for raw in stmts do
    if checking && isCtaBarrier raw && divergent then
      throw "TritonDist: lane source barrier requires uniform control"
    let children := arms raw
    if children.isEmpty then
      if divergent || laneDependent tainted raw then
        tainted := (tainted ++ assignedNames raw).eraseDups
    else
      -- The brace header contains the branch condition or loop bounds; it
      -- excludes both arms and therefore cannot be tainted by their contents.
      let header := raw.getArgs.toList.takeWhile (fun a => !(a.isAtom && a.getAtomVal == "{"))
      let isLoop := raw[0].isAtom && ["for", "tl.for", "tl.static_range"].contains raw[0].getAtomVal.trimAscii.toString
      let isBranch := (branchCondition? raw).isSome
      let childDivergent := divergent || (!isBranch && !isLoop) ||
        header.any (laneDependent tainted)
      if isLoop && childDivergent && raw[1].isIdent then
        tainted := (tainted ++ [raw[1].getId]).eraseDups
      for block in children do
        tainted := (tainted ++ (← flow block tainted childDivergent checking)).eraseDups
  return tainted

private def validateLane (stmts : Array Statement) : TermElabM Unit := do
  let raw := stmts.map (·.raw)
  if raw.any fun st => (st.find? unsupportedLaneCall).isSome then
    throwError "TritonDist: lane source cannot issue a CTA-only or unbound collective"
  let available := (raw.toList.flatMap sourceNames).eraseDups
  let mut tainted : List Name := []
  for _ in [:available.length+1] do
    let next ← match flow raw tainted Bool.false Bool.false with
      | .ok next => pure next
      | .error msg => throwError "{msg}"
    if next.all tainted.contains then break
    tainted := next
  match flow raw tainted Bool.false Bool.true with
  | .ok _ => pure ()
  | .error msg => throwError "{msg}"

private def constexprStmt (stmt : Statement) : Bool :=
  match stmt with
  | `(tritonStmt| $_:ident : tl.constexpr = $_:tritonExpr) => Bool.true
  | _ => Bool.false

/-- Explicit whole-Body source binding outside the authoritative Python body.
Only pure compile-time declarations precede the generated SIMT scope. This
wrapper is not a composable procedure fragment. The user's source is unchanged,
including tid/laneid and every barrier. -/
scoped syntax (name := laneSource) "with_lane_source " "in " term:lead : term

@[term_elab laneSource] def elaborate : TermElab := fun wrapper expected => do
  let caller := wrapper[2]
  unless caller.isOfKind ``CallSignature.withSignature do
    throwErrorAt caller "lane source requires a pasted call signature"
  let raw := caller.getArgs.back!
  let source ← match RawPython.normalize? (← getEnv) raw.getAtomVal with
    | .ok (some source) => pure source
    | .ok none => match RawSourceText.normalize raw.getAtomVal with
      | .ok source => pure source
      | .error msg => throwErrorAt raw "{msg}"
    | .error msg => throwErrorAt raw "{msg}"
  let env := Parser.parserExtension.activateScoped (← getEnv)
    `VeriTile.Dist.Frontend.TritonDist.LaneSource.PythonConditional
  let parsed ← match Parser.runParserCategory env `term ("triton {\n" ++ source ++ "\n}") with
    | .ok parsed => pure parsed
    | .error msg => throwErrorAt raw "{msg}"
  let (constants, abi) ← signatureNames caller[1]
  let profile ← instantiateMVars (← elabTermEnsuringType caller[1] (mkConst ``CallSignature))
  let mut booleans : List (Name × Expr) := []
  for name in constants do
    let value ← elabTerm (mkIdent name) none
    if ← isDefEq (← inferType value) (mkConst ``Bool) then
      booleans := booleans ++ [(name,value)]
  rejectArgumentMutation (booleans.map Prod.fst) parsed
  let boolNames ← mkListLit (mkConst ``String) (booleans.map fun p => mkStrLit p.1.toString)
  let selected ← exprToSyntax (← mkAppM ``ClosedBooleanCalls.withoutBooleans #[profile,boolNames])
  let used := (sourceNames parsed ++ abi).eraseDups
  let rec emit (remaining : List (Name × Expr)) (values : List (Name × Bool)) :
      TermElabM (TSyntax `term) := do
    match remaining with
    | (name,value) :: rest =>
      let closed ← whnf value
      if closed.isConstOf ``Bool.true then return ← emit rest ((name,Bool.true)::values)
      if closed.isConstOf ``Bool.false then return ← emit rest ((name,Bool.false)::values)
      let yes ← emit rest ((name,Bool.true)::values)
      let no ← emit rest ((name,Bool.false)::values)
      let flag ← exprToSyntax value
      `(if $flag then $yes else $no)
    | [] =>
      -- Parsing operates on normalized raw text with synthetic positions;
      -- re-anchor lowering failures at the actual pasted quotation.
      let next ← try liftMacroM (lower values parsed)
        catch e => throwErrorAt raw "{e.toMessageData}"
      let `(triton { $stmts:tritonStmt* }) := next[0]! | throwError "invalid lane source"
      let declarations := stmts.toList.takeWhile constexprStmt
      let runtime := stmts.toList.drop declarations.length
      if runtime.any constexprStmt then throwError "lane source constexpr declarations must precede runtime work"
      validateLane runtime.toArray
      let mut stem := "vt_lane_scope_"
      while used.any (fun name => name.toString.startsWith stem) do stem := stem ++ "_"
      let index := mkIdent (stem ++ "index").toName
      let size := mkIdent (stem ++ "size").toName
      let body := runtime.toArray
      let region ← `(tritonStmt| with dl.simt_exec_region() as ($index:ident, $size:ident) {
        $body* })
      let text := String.intercalate "\n" ((declarations ++ [region]).map (PythonFullConstructors.render ·.raw))
      let arg := Syntax.atom raw.getHeadInfo ("{\n" ++ text ++ "\n}")
      let next := caller.setArg 1 selected.raw
      let t : TSyntax `term := ⟨next.setArg (next.getNumArgs-1) arg⟩
      `(with_local_jit_helpers in $t)
  elabTerm (← emit booleans []) expected

end VeriTile.Dist.Frontend.TritonDist.LaneSource
