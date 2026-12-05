import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor

/-! An immutable `dtype = ptr.dtype.element_ty` in a Python call is dtype metadata.
K17 and K19 cast tensor registers to this value. With this scope open,
A pointer's element type may also appear directly at a tuple-shaped zeros
constructor (K17) or numeric cast (D2). These forms use the pointer's storage
type in the call signature. -/
namespace VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
open Lean Elab Term Meta VeriTile.Triton VeriTile.Triton.DSL
open private bindings dtypeValue listValues stringValue scalarTypeValue rejectArgumentMutation from VeriTile.Triton.DSL.CallSignature

/-- A dtype reference at a Python tuple-shaped zeros constructor or cast. -/
def pointerElementDType : Lean.Parser.Parser :=
  Parser.ident >> Parser.checkStackTop (fun s => match s.getId.eraseMacroScopes with
    | .str (.str _ "dtype") "element_ty" => Bool.true
    | _ => Bool.false) "expected ptr.dtype.element_ty"

scoped syntax (name := pointerZeros) "tl.zeros(" "(" tritonExpr,* ")" ", " ident "="
  pointerElementDType ")" : tritonExpr

scoped syntax (name := pointerCast) "tl.cast(" tritonExpr "," pointerElementDType ")" : tritonExpr

private partial def first (s : Syntax) : Syntax :=
  if s.getKind == choiceKind then first s[0]! else s.setArgs (s.getArgs.map first)

private def binding? (s : TSyntax `tritonStmt) : Option (Name × Name) := do
  let `(tritonStmt| $name:ident = $rhs:ident) := s | none
  let .str (.str pointer "dtype") "element_ty" := rhs.getId.eraseMacroScopes | none
  return (name.getId.eraseMacroScopes, pointer)

private partial def mentions (name : Name) (s : Syntax) : Bool :=
  (s.isIdent && name.isPrefixOf s.getId.eraseMacroScopes) || s.getArgs.any (mentions name)

private partial def casts (aliases : List (Name × TSyntax `tritonDType)) (raw : Syntax) :
    MacroM Syntax := do
  if raw.isOfKind ``StatementJitFunctions.helperCall then
    if let .str receiver "to" := raw[0].getId.eraseMacroScopes then
      let #[arg] := raw[2].getArgs | return raw.setArgs (← raw.getArgs.mapM (casts aliases))
      if let `(tritonExpr| $target:ident) := arg[0] then
        if let some dt := aliases.lookup target.getId.eraseMacroScopes then
          if aliases.any (fun a => a.1.isPrefixOf receiver) then
            Macro.throwErrorAt raw "pointer element dtype alias cannot be a tensor"
          let x := mkIdentFrom raw receiver
          return (← `(tritonExpr| tl.cast($x:ident, $dt:tritonDType))).raw
  if raw.isIdent && aliases.any (fun a => a.1.isPrefixOf raw.getId.eraseMacroScopes) then
    Macro.throwErrorAt raw "pointer element dtype alias may only be used as a tensor cast target"
  if let `(tritonStmt| $name:ident = $_:tritonExpr) := raw then
    if (aliases.lookup name.getId.eraseMacroScopes).isSome then
      Macro.throwErrorAt name "pointer element dtype alias cannot be rebound"
  let args := raw.getArgs
  let mut out := #[]
  for i in [:args.size] do
    let a := args[i]!
    -- Identifiers before '=' in call arguments name keywords, e.g. dtype=tl.float32.
    let kw := a.isIdent && (args[i+1]?).any (fun next => next.isAtom && next.getAtomVal.trimAscii.toString == "=")
    out := out.push (← if kw then pure a else casts aliases a)
  return raw.setArgs out

private def resolvePointerType (pointers : List (String × SourceDType)) (parsed ty : Syntax) :
    TermElabM (TSyntax `tritonDType) := do
  let .str (.str pointer "dtype") "element_ty" := ty.getId.eraseMacroScopes
    | throwErrorAt ty "expected ptr.dtype.element_ty"
  let some storage := pointers.lookup pointer.toString
    | throwErrorAt ty "element dtype requires a pointer from the call signature"
  rejectArgumentMutation [pointer] parsed
  let some dtype ← liftMacroM <| dtypeSyntaxOfName? (SourceDType.dtypeName storage)
    | throwErrorAt ty "pointer element dtype is unsupported"
  return dtype

private partial def resolveDirectTypes (pointers : List (String × SourceDType)) (parsed s : Syntax) :
    TermElabM Syntax := do
  if s.isOfKind ``pointerZeros then
    let #[_,_,shape,_,_,kw,_,ty,_] := s.getArgs
      | throwErrorAt s "expected a tuple-shaped zeros constructor"
    unless kw.getId == `dtype do throwErrorAt kw "expected dtype keyword"
    let dims ← shape.getSepArgs.mapM fun d =>
      return (⟨← resolveDirectTypes pointers parsed d⟩ : TSyntax `tritonExpr)
    let dtype ← resolvePointerType pointers parsed ty
    return (← `(tritonExpr| tl.zeros(($dims,*), dtype=$dtype:tritonDType))).raw
  if s.isOfKind ``pointerCast then
    let #[_,value,_,ty,_] := s.getArgs | throwErrorAt s "expected a pointer element cast"
    let value : TSyntax `tritonExpr := ⟨← resolveDirectTypes pointers parsed value⟩
    let dtype ← resolvePointerType pointers parsed ty
    return (← `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType))).raw
  return s.setArgs (← s.getArgs.mapM (resolveDirectTypes pointers parsed))


@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature,
  term_elab VeriTile.Triton.DSL.CallSignature.withCall]
def elaborate : TermElab := fun stx expected => do
  let original := stx.getArgs.back!
  let .ok source := RawSourceText.normalize original.getAtomVal | throwUnsupportedSyntax
  let .ok parsed := Parser.runParserCategory (← getEnv) `term ("triton {\n" ++ PythonCallSyntax.normalize source ++ "\n}") | throwUnsupportedSyntax
  let `(triton { $body:tritonStmt* }) := first parsed | throwUnsupportedSyntax
  unless body.any (fun stmt => (binding? stmt).isSome || (stmt.raw.find? (fun s => s.isOfKind ``pointerZeros || s.isOfKind ``pointerCast)).isSome) do
    throwUnsupportedSyntax
  let sig ← instantiateMVars (← elabTermEnsuringType stx[1] (mkConst ``CallSignature))
  let pointers ← bindings dtypeValue (← mkAppM ``CallSignature.pointers #[sig])
  let scalarNames := (← bindings scalarTypeValue (← mkAppM ``CallSignature.scalars #[sig])).map Prod.fst
  let params := pointers.map Prod.fst ++ scalarNames ++ (← (← listValues (← mkAppM ``CallSignature.constexpr #[sig])).mapM stringValue)
  let mut aliases : List (Name × TSyntax `tritonDType) := []
  let mut out := #[]
  for stmt in body do
    if let some (name,pointer) := binding? stmt then
      if params.contains name.toString || (aliases.lookup name).isSome || out.any (mentions name) then
        throwErrorAt stmt "pointer element dtype alias needs a fresh local name"
      let some storage := pointers.lookup pointer.toString
        | throwErrorAt stmt "element dtype requires a pointer from the call signature"
      rejectArgumentMutation [pointer] parsed
      let some dt ← liftMacroM (dtypeSyntaxOfName? (SourceDType.dtypeName storage))
        | throwErrorAt stmt "pointer element dtype is unsupported"
      aliases := (name, dt) :: aliases
    else
      let stmt ← resolveDirectTypes pointers parsed stmt.raw
      out := out.push (← liftMacroM (casts aliases stmt))
  let text := "{\n" ++ String.intercalate "\n" (out.toList.map PythonFullConstructors.render) ++ "\n}"
  let arg := Syntax.atom original.getHeadInfo text
  elabTerm (stx.setArgs (stx.getArgs.set! (stx.getArgs.size - 1) arg)) expected

end VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
