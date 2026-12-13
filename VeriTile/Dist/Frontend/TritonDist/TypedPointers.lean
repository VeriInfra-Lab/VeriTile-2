import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonDist.RawKeywordConstants
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Triton.DSL.CallSignature

/-! Fixed-storage call signatures for distributed pointer expressions. The type of a
peer address or a wait-dependent address comes from its first operand. The original
distributed call remains in the body that is elaborated into event sites. This adapter
uses private call-signature helpers; renaming one upstream requires rebuilding this module. -/
namespace VeriTile.Dist.Frontend.TritonDist.TypedPointers

open Lean Elab Term Meta VeriTile.Triton VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist
open private bindings dtypeValue scalarTypeValue listValues stringValue normalizeRawBody
  withoutTerminalReturn rejectBodyMetadata rejectArgumentMutation staticNatBound specializeRanges checkTupleReads storeValues
  from VeriTile.Triton.DSL.CallSignature
open private lowerRange from VeriTile.Dist.Frontend.TritonExt.Range
open private containsCall from VeriTile.Dist.Frontend.TritonExt.Constexpr

-- Only the typed Python-source parser activates this spelling. The closed
-- low-level language_extra grammar retains its original set of primitives.
scoped syntax (name := annexFence) (priority := high) lookahead(ident) &"__fence" "(" str "," str ")" : tritonStmt
open scoped VeriTile.Dist.Frontend.TritonDist.TypedPointers

private abbrev Aliases := List (Name × VeriTile.Triton.SourceDType)
private abbrev Value := TSyntax `tritonExpr
private abbrev Statement := TSyntax `tritonStmt

private def operand? (raw : Syntax) : Option Value := do
  guard (raw.isOfKind ``dlExpr)
  match (⟨raw[0]⟩ : TSyntax `distributedCallExpr) with
  | `(distributedCallExpr| dl.symm_at($p:tritonExpr, $_:tritonExpr))
  | `(distributedCallExpr| dl.consume_token($p:tritonExpr, $_:tritonExpr)) => some p
  | _ => none

private partial def storage? (env : Aliases) (value : Value) : Option VeriTile.Triton.SourceDType :=
  match value with
  | `(tritonExpr| $x:ident) => env.lookup x.getId.eraseMacroScopes
  | `(tritonExpr| ($p:tritonExpr)) | `(tritonExpr| $p:tritonExpr + $_:tritonExpr)
  | `(tritonExpr| tl.advance($p:tritonExpr, ($_:tritonExpr,*))) => storage? env p
  | `(tritonExpr| tl.make_block_ptr($_:ident=$p:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*), $_:ident=($_:num,*)))
  | `(tritonExpr| tl.make_block_ptr($_:ident=$p:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*))) => storage? env p
  | _ => (operand? value.raw).bind (storage? env)

/-- A bare external region in value position otherwise defaults to a scalar.
Give the first operand an explicit pointer form, preserving both the offset
and the token operand. Local pointer registers, including block descriptors,
already have their own carrier and remain unchanged. -/
private partial def typeOperands (bareRegions : List Name) (env : Aliases) (s : Syntax) : MacroM Syntax := do
  let s := s.setArgs (← s.getArgs.mapM (typeOperands bareRegions env))
  if let `(tritonExpr| $p:tritonExpr + $n:num) := s then
    if (storage? env p).isSome then
      return (← `(tritonExpr| $p:tritonExpr + $(($n : Nat)))).raw
  if s.isOfKind ``dlExpr then
    if let `(distributedCallExpr| dl.symm_at($p:tritonExpr, $_:tritonExpr)) :=
        (⟨s[0]⟩ : TSyntax `distributedCallExpr) then
      unless (storage? env p).isSome do
        Macro.throwErrorAt p "dl.symm_at: expected a pointer of known storage dtype"
    if let `(distributedCallExpr| dl.consume_token($p:tritonExpr, $tok:tritonExpr)) :=
        (⟨s[0]⟩ : TSyntax `distributedCallExpr) then
      if let `(tritonExpr| $x:ident) := p then
        if bareRegions.contains x.getId.eraseMacroScopes then
          return (← `(tritonExpr| dl.consume_token($x:ident + $((0 : Nat)), $tok:tritonExpr))).raw
  return s

private def assigns (name : Name) (raw : Syntax) : Bool :=
  (raw.find? (fun st => match (⟨st⟩ : Statement) with
    | `(tritonStmt| $x:ident = $_:tritonExpr)
    | `(tritonStmt| $x:ident := $_:tritonExpr) => x.getId.eraseMacroScopes == name
    | _ => Bool.false)).isSome

private def storeValue (env : Aliases) (p value : Value) : MacroM Value := do
  let some kind := storage? env p
    | Macro.throwErrorAt p "cannot determine tl.store destination dtype from the call signature"
  if kind == .boolean then return ← DSL.SourceDType.storeValue kind value
  let some dt ← dtypeSyntaxOfName? (DSL.SourceDType.dtypeName kind)
    | Macro.throwErrorAt p "unsupported implicit store dtype"
  `(tritonExpr| tl.implicit_store_cast($value:tritonExpr, $dt:tritonDType))

private partial def lower (bareRegions : List Name) (env : Aliases) (stmts : List Statement) : MacroM (List Statement) := do
  let s :: rest := stmts | return []
  let mut next := env
  let s ← match s with
    | `(tritonStmt| __fence($order:str, $scope:str)) => do
        unless order.getString == "acq_rel" && scope.getString == "sys" do
          Macro.throwErrorAt s "__fence: expected the reviewed acq_rel, sys source spelling"
        `(tritonStmt| membar(scope="sys"))
    | `(tritonStmt| $x:ident = $rhs:tritonExpr) => do
        let name := x.getId.eraseMacroScopes
        let ty := storage? env rhs
        if let some old := env.lookup name then
          unless ty == some old do
            Macro.throwErrorAt x "distributed pointer alias changes its storage dtype"
        next := env.filter (fun entry => entry.1 != name)
        if let some dt := ty then next := (name, dt) :: next
        -- A standalone external region is otherwise read as a natural
        -- scalar by the base expression expander. Use the existing zero
        -- element-offset pointer form only for known, unmodified regions.
        let stmt ← match rhs with
          | `(tritonExpr| $src:ident) =>
            if bareRegions.contains src.getId.eraseMacroScopes && ty.isSome then
              `(tritonStmt| $x:ident = $src:ident + $((0 : Nat)))
            else pure s
          | _ => pure s
        pure (⟨← typeOperands bareRegions env stmt.raw⟩ : Statement)
    | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr)) => do
        let v ← storeValue env p v
        pure ⟨← typeOperands bareRegions env (← `(tritonStmt| tl.store($p, $v))).raw⟩
    | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $k:tritonMemKwarg $[, $ks:tritonMemKwarg]*)) => do
        let v ← storeValue env p v
        pure ⟨← typeOperands bareRegions env (← `(tritonStmt| tl.store($p, $v:tritonExpr, $k:tritonMemKwarg $[, $ks:tritonMemKwarg]*))).raw⟩
    | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $mask:tritonExpr $[, $ks:tritonMemKwarg]*)) => do
        let v ← storeValue env p v
        pure ⟨← typeOperands bareRegions env (← `(tritonStmt| tl.store($p, $v:tritonExpr, $mask:tritonExpr $[, $ks:tritonMemKwarg]*))).raw⟩
    | `(tritonStmt| if $c:tritonExpr { $a:tritonStmt* } else { $b:tritonStmt* }) => do
        let a := (← lower bareRegions env a.toList).toArray
        let b := (← lower bareRegions env b.toList).toArray
        `(tritonStmt| if $c { $a* } else { $b* })
    | `(tritonStmt| if $c:tritonExpr { $a:tritonStmt* }) => do
        let a := (← lower bareRegions env a.toList).toArray
        `(tritonStmt| if $c { $a* })
    | `(tritonStmt| for $i:ident in range($stop:tritonExpr) { $a:tritonStmt* }) => do
        let a := (← lower bareRegions env a.toList).toArray
        `(tritonStmt| for $i in range($stop) { $a* })
    | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $step:tritonExpr) { $a:tritonStmt* }) => do
        let a := (← lower bareRegions env a.toList).toArray
        `(tritonStmt| for $i in range($start, $stop, $step) { $a* })
    | _ => do
        if env.any (fun entry => assigns entry.1 s.raw) then
          Macro.throwErrorAt s "unsupported control flow rebinds a typed distributed pointer"
        unless (storeValues s.raw).isEmpty do Macro.throwErrorAt s "unsupported store control flow"
        pure ⟨← typeOperands bareRegions env s.raw⟩
  return s :: (← lower bareRegions next rest)

/-- The Python compiler evaluates a sum of immutable Nat constexprs (or a
constexpr and an integer literal) before the enclosing runtime operation. -/
private partial def foldNatSums (ids : List Name) (raw : Syntax) : TermElabM Syntax := do
  let next := raw.setArgs (← raw.getArgs.mapM (foldNatSums ids))
  if let `(tritonExpr| $a:tritonExpr + $b:tritonExpr) := next then
    if (raw.find? (fun s => s.isIdent && ids.contains s.getId.eraseMacroScopes)).isSome then
      if let some x ← staticNatBound ids [] a then
        if let some y ← staticNatBound ids [] b then
          return (← `(tritonExpr| $(($x:term + $y:term : Nat)))).raw
  return next

@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature]
def elaborate : TermElab := fun stx expected => do
  let some goal := expected | throwUnsupportedSyntax
  unless (← whnf goal).isConstOf ``Body do throwUnsupportedSyntax
  let raw := stx.getArgs.back!
  let .ok source := RawSourceText.normalize raw.getAtomVal | throwUnsupportedSyntax
  let parserEnv := Parser.parserExtension.activateScoped (← getEnv) `VeriTile.Dist.Frontend.TritonDist.TypedPointers
  let .ok parsed := Parser.runParserCategory parserEnv `term ("triton {\n" ++ source ++ "\n}")
    | throwUnsupportedSyntax
  -- Resolve source dtype/constexpr queries before applying pointer lowering.
  -- In particular, a source alias has not yet been turned into a pointer
  -- addition, and a finite source dtype has not yet been specialized.
  if containsCall parsed then throwUnsupportedSyntax
  unless (parsed.find? (fun s => (operand? s).isSome || s.isOfKind ``annexFence)).isSome do throwUnsupportedSyntax
  let parsed ← liftMacroM (lowerRange parsed)
  let `(triton { $stmts:tritonStmt* }) := parsed | throwUnsupportedSyntax
  let sig ← instantiateMVars (← elabTermEnsuringType stx[1] (mkConst ``Triton.CallSignature))
  for fld in [``Triton.CallSignature.floatingPointers, ``Triton.CallSignature.sourceConstants,
      ``Triton.CallSignature.unaryImports, ``Triton.CallSignature.readPorts, ``Triton.CallSignature.writePorts] do
    unless (← listValues (← mkAppM fld #[sig])).isEmpty do throwUnsupportedSyntax
  let ptrs ← bindings dtypeValue (← mkAppM ``Triton.CallSignature.pointers #[sig])
  let scalars ← bindings scalarTypeValue (← mkAppM ``Triton.CallSignature.scalars #[sig])
  let constants ← (← listValues (← mkAppM ``Triton.CallSignature.constexpr #[sig])).mapM stringValue
  let names := ptrs.map Prod.fst ++ scalars.map Prod.fst ++ constants
  unless names.eraseDups.length == names.length do throwError "duplicate name in call signature"
  let stmts := withoutTerminalReturn stmts
  for stmt in stmts do rejectBodyMetadata stmt.raw
  let env ← getEnv
  let ids := constants.map Name.mkSimple
  for stmt in stmts do rejectArgumentMutation ids stmt.raw
  let stmts ← stmts.mapM fun s => do return (⟨← foldNatSums ids s.raw⟩ : Statement)
  let (consts, stmts) ← liftMacroM <| RawPython.prepareConstants ids stmts.toList
  let stmts ← liftMacroM <| stmts.mapM fun s => do
    let raw ← normalizeRawBody env (← PositionalBlockPointer.normalize (← RawBodyControl.normalize s.raw))
    checkTupleReads raw
    return (⟨← PythonConstants.lower raw⟩ : Statement)
  let (reads, writes) := Metadata.blockRegions stmts
  for region in reads ++ writes do
    let `(term| $id:ident) := region | throwErrorAt region "call signature requires named pointer parameters"
    unless (ptrs.map Prod.fst).contains id.getId.eraseMacroScopes.toString do
      throwErrorAt region "pointer parameter {id} is missing from the call signature"
  let term ← liftMacroM do
    let mut declarations := #[← `(tritonStmt| tl.call_signature)]
    for (name, kind) in ptrs do
      let id := mkIdent (Name.mkSimple name)
      let some dtype ← dtypeSyntaxOfName? (DSL.SourceDType.dtypeName kind)
        | Macro.throwError "unsupported pointer dtype"
      declarations := declarations.push (← `(tritonStmt| tl.region $id = $dtype:tritonDType))
    for (name, kind) in scalars do
      let id := mkIdent (Name.mkSimple name)
      let dtName ← match kind with
        | .fp32 => pure `tl.float32 | .fp64 => pure `tl.float64
        | .integer | .i64 => pure `tl.int64
        | .i32 => Macro.throwError "int32 runtime arguments require an explicit call_args binding"
      let some dtype ← dtypeSyntaxOfName? dtName | Macro.throwError "unsupported scalar dtype"
      declarations := declarations.push (← `(tritonStmt| tl.param $id : $dtype:tritonDType))
    -- An incoming pointer that is also a loop-carried local needs its original
    -- value even on the first iteration or on a path that skips the assignment.
    let mut bareRegions := []
    for (name, _) in ptrs do
      let id := mkIdent (Name.mkSimple name)
      if stmts.any (fun s => assigns id.getId s.raw) then
        declarations := declarations.push (← `(tritonStmt| $id:ident = $id:ident + $((0 : Nat))))
      else
        bareRegions := id.getId :: bareRegions
    let body ← lower bareRegions (ptrs.map fun (n,k) => (Name.mkSimple n,k)) stmts
    let body ← RawBodyNestedLoads.lower body
    let all := declarations ++ body.toArray
    `(triton { $all* })
  let term ← liftMacroM <| consts.reverse.foldlM (init:=term) fun body (name, value) =>
    `(let $name:ident : Nat := $value:term; $body:term)
  elabTerm (← specializeRanges ids [] term.raw) expected

private partial def identsIn (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap identsIn

/-- Names that `raw` rebinds at any depth: assignment targets (`=`, `:=`,
augmented and tuple forms) and loop variables. A keyword argument's name
(`mask=`) is not a binding. -/
private partial def rebinds (raw : Syntax) : List Name :=
  match raw with
  | `(tritonKwarg| $_:ident = $v:tritonExpr) | `(tritonMemKwarg| $_:ident = $v:tritonExpr)
  | `(tritonReduceKwarg| $_:ident = $v:tritonExpr) => rebinds v
  | _ =>
    let lhs := raw.getArgs.toList.takeWhile fun a =>
      !(a.isAtom && ["=", ":=", "+=", "-=", "*=", "/="].contains a.getAtomVal.trimAscii.toString)
    let targets := if lhs.length == raw.getNumArgs then [] else lhs.flatMap identsIn
    let loop := if raw.getNumArgs > 1 && raw[0].isAtom && raw[1].isIdent &&
      ["for", "tl.for"].contains raw[0].getAtomVal.trimAscii.toString then [raw[1].getId.eraseMacroScopes] else []
    targets ++ loop ++ raw.getArgs.toList.flatMap rebinds

/-- `x = p` for a pointer parameter `p` that `raw` and its enclosing
statements do not rebind; the caller drops `p` after its first rebinding in
program order. -/
private partial def bareAliases (ptrs : List Name) (raw : Syntax) : MacroM (Syntax × Bool) := do
  let ptrs := ptrs.filter fun p => !(rebinds raw).contains p
  if let `(tritonStmt| $x:ident = $src:ident) := raw then
    if ptrs.contains src.getId.eraseMacroScopes then
      return ((← `(tritonStmt| $x:ident = $src:ident + 0)).raw, Bool.true)
  let mut changed := Bool.false
  let mut args := #[]
  for a in raw.getArgs do
    let (a, c) ← bareAliases ptrs a
    args := args.push a
    changed := changed || c
  return (raw.setArgs args, changed)

/-- #1534 §5 item 4: a plain alias `x = p` of a pointer parameter is a pointer,
as in Triton. Without a peer address the adapter above does not run, and the
base expander reads the bare region as a natural scalar (`tl.load pointer:
dtype mismatch` at the first load through `x`). Spell it in the zero
element-offset pointer form, then elaborate as before. Only aliases that read
`p` while it still names the parameter are rewritten: once a statement rebinds
`p` (or inside a loop or branch that rebinds it), `x = p` is left to the base
expander, so a body with a shadowed name elaborates as without this adapter. -/
@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature]
def elaborateBareAliases : TermElab := fun stx expected => do
  let some goal := expected | throwUnsupportedSyntax
  unless (← whnf goal).isConstOf ``Body do throwUnsupportedSyntax
  let raw := stx.getArgs.back!
  let .ok source := RawSourceText.normalize raw.getAtomVal | throwUnsupportedSyntax
  let parserEnv := Parser.parserExtension.activateScoped (← getEnv) `VeriTile.Dist.Frontend.TritonDist.TypedPointers
  let .ok parsed := Parser.runParserCategory parserEnv `term ("triton {\n" ++ source ++ "\n}")
    | throwUnsupportedSyntax
  -- Bodies the adapter above takes keep its typed zero, and source
  -- dtype/constexpr queries are resolved first, as there.
  if containsCall parsed || (parsed.find? (fun s => (operand? s).isSome || s.isOfKind ``annexFence)).isSome then
    throwUnsupportedSyntax
  let `(triton { $stmts:tritonStmt* }) := parsed | throwUnsupportedSyntax
  let sig ← instantiateMVars (← elabTermEnsuringType stx[1] (mkConst ``Triton.CallSignature))
  let ptrs := (← bindings dtypeValue (← mkAppM ``Triton.CallSignature.pointers #[sig])).map (Name.mkSimple ·.1)
  let mut changed := Bool.false
  let mut lowered := #[]
  let mut live := ptrs
  for s in stmts do
    let (s', c) ← liftMacroM <| bareAliases live s.raw
    live := live.filter fun p => !(rebinds s.raw).contains p
    lowered := lowered.push s'
    changed := changed || c
  unless changed do throwUnsupportedSyntax
  let source := String.intercalate "\n" (lowered.toList.map PythonFullConstructors.render)
  let replacement := Syntax.atom raw.getHeadInfo ("{\n" ++ source ++ "\n}")
  elabTerm (stx.setArgs (stx.getArgs.set! (stx.getArgs.size - 1) replacement)) expected

end VeriTile.Dist.Frontend.TritonDist.TypedPointers
