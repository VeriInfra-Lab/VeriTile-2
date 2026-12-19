import VeriTile.Dist.Frontend.TritonExt.SourceHelpers

namespace VeriTile.Dist.Frontend.TritonExt.MoeDType
open Lean Elab Term Meta
open VeriTile.Triton VeriTile.Triton.DSL

/-- Source dtype on the right side of the pinned int8 guard. -/
scoped syntax (name := int8Value) "tl.int8" : tritonExpr

private partial def entries (xs : Expr) : TermElabM (List Expr) := do
  let xs ← whnf xs
  if xs.isAppOfArity ``List.nil 1 then return []
  if xs.isAppOfArity ``List.cons 3 then return xs.getAppArgs[1]! :: (← entries xs.getAppArgs[2]!)
  throwError "MoE dtype guard needs a concrete pointer table"

/-- The canonical source dtype, or none when the ABI already guarantees a floating pointer. -/
def pointerType (signature : Syntax) (name : String) : TermElabM (Option Expr) := do
  let profile ← elabTermEnsuringType signature (mkConst ``CallSignature)
  let mut found := #[]
  for field in [``CallSignature.pointers, ``CallSignature.floatingPointers] do
    for entry in ← entries (← mkAppM field #[profile]) do
      let .lit (.strVal key) ← whnf (← mkAppM ``Prod.fst #[entry])
        | throwError "MoE dtype guard needs concrete pointer names"
      if key == name then
        if field == ``CallSignature.floatingPointers then found := found.push none
        else found := found.push (some (← whnf (← mkAppM ``Prod.snd #[entry])))
  let #[dtype] := found | throwError "MoE control requires exactly one pointer named '{name}'"
  return dtype

private def isInt8 (signature : Syntax) (name : String) : TermElabM Bool := do
  let some dtype ← pointerType signature name | return Bool.false
  if let .const ctor _ := dtype then
    if let .ctorInfo info ← getConstInfo ctor then
      if info.induct == ``VeriTile.Triton.SourceDType then return ctor == ``VeriTile.Triton.SourceDType.i8
  throwError "MoE dtype guard needs a concrete element type for {name}"

private partial def mentions (s : Syntax) (name : Name) : Bool :=
  (s.isIdent && s.getId.eraseMacroScopes == name) || s.getArgs.any (mentions · name)

partial def writes (s : Syntax) (name : Name) : Bool := Id.run do
  let args := s.getArgs.toList
  let binders := args.takeWhile fun a =>
    ! (["=", ":=", "+=", "-=", "*=", "/=", "//=", "in"].contains a.getAtomVal.trimAscii.toString)
  if binders.length < args.length && binders.any (mentions · name) then return Bool.true
  return args.any (writes · name)

private def guard? (c : TSyntax `tritonExpr) : Option Name := do
  let `(tritonExpr| $id:ident == tl.int8) := c | none
  let spelling := id.getId.eraseMacroScopes.toString
  guard (spelling.endsWith ".dtype.element_ty")
  return (spelling.dropEnd ".dtype.element_ty".length).toString.toName

/-- Fold an unshadowed ABI pointer's element-type test before lowering runtime control. -/
def prepare (signature : Syntax) (parsed : Syntax) : TermElabM Syntax := do
  let `(triton { $stmts:tritonStmt* }) := parsed | throwError "expected a Triton quotation"
  let mut result := #[]
  for s in stmts do
    if let `(tritonStmt| if $c:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) := s then
      if let some ptr := guard? c then
        if result.any (fun prev => writes prev.raw ptr) then throwErrorAt c "rebound dtype guard pointer {ptr}"
        let body := if ← isInt8 signature ptr.toString then yes else no
        for active in body do
          if let `(tritonStmt| tl.static_assert($pred:tritonExpr, $msg:str)) := active then
            if ["False", "false"].contains (PythonFullConstructors.render pred.raw) then
              throwErrorAt active "static assertion failed: {msg.getString}"
        result := result ++ body
        continue
    result := result.push s
  return (← `(triton { $result:tritonStmt* })).raw

end VeriTile.Dist.Frontend.TritonExt.MoeDType
