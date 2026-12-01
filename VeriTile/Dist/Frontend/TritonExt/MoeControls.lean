import VeriTile.Dist.Frontend.TritonExt.MoeDType
import VeriTile.Dist.Frontend.TritonExt.MoeCdiv
import VeriTile.Dist.Frontend.TritonExt.MoeReturn

namespace VeriTile.Dist.Frontend.TritonExt.MoeControls
open Lean Elab Term Meta
open VeriTile.Triton VeriTile.Triton.DSL

/-- Specialize control in a pasted MoE body using the same signature as its ordinary elaborator. -/
scoped syntax (name := moeControls) "with_moe_controls " "in " term:lead : term

/-- Each supplied UInt64 is the caller's physical address word for the named region.
Triton casts a scalar pointer predicate by comparing this entire word with zero. -/
scoped syntax (name := moeControlWords) "with_moe_controls " "pointer_words "
  "[" ident,* "]" " from " term " in " term:lead : term

private partial def replaceGuards (ptr fresh : Name) (s : Syntax) : TermElabM Syntax := do
  if s.getKind == choiceKind then return s.setArgs (← s.getArgs.mapM (replaceGuards ptr fresh))
  let expanded := s.setArgs (← s.getArgs.mapM (replaceGuards ptr fresh))
  if let `(tritonStmt| if $c:ident { $yes:tritonStmt* } else { $no:tritonStmt* }) := expanded then
    if c.getId.eraseMacroScopes == ptr then
      let c := mkIdent fresh
      return (← `(tritonStmt| if $c:ident { $yes* } else { $no* })).raw
  if let `(tritonStmt| if $c:ident { $yes:tritonStmt* }) := expanded then
    if c.getId.eraseMacroScopes == ptr then
      let c := mkIdent fresh
      return (← `(tritonStmt| if $c:ident { $yes* })).raw
  return expanded

private partial def mentions (s : Syntax) (n : Name) : Bool :=
  (s.isIdent && s.getId.eraseMacroScopes == n) || s.getArgs.any (mentions · n)

private def bindWords (signature : Syntax) (addressOf : Expr) (bindings : List Syntax) (body : Syntax)
    (k : Syntax → TermElabM Expr) : TermElabM Expr := do
  match bindings with
  | [] => k body
  | b :: bs =>
    let name := b.getId.eraseMacroScopes
    if bs.any (fun next => next.getId.eraseMacroScopes == name) then throwErrorAt b "duplicate pointer word"
    -- Resolve the name in the same pointer table used to build memory accesses.
    let _ ← MoeDType.pointerType signature name.toString
    if MoeDType.writes body name then throwErrorAt b "cannot test a rebound pointer word"
    let region ← elabTermEnsuringType b (mkConst ``RegionName)
    let word := mkApp addressOf region
    let pred ← mkAppM ``bne #[word, ← mkAppOptM ``OfNat.ofNat #[some (mkConst ``UInt64), some (mkNatLit 0), none]]
    let mut fresh := Name.anonymous
    repeat
      fresh := Name.mkSimple ("vt_moe_word_" ++ ((← mkFreshId).toString.map fun c => if c.isAlphanum then c else '_'))
      unless mentions body fresh || ((← getLCtx).findFromUserName? fresh).isSome do break
    withLetDecl fresh (mkConst ``Bool) pred fun x => do
      let expanded ← replaceGuards name fresh body
      mkLetFVars #[x] (← bindWords signature addressOf bs expanded k)

@[term_elab moeControlWords, term_elab moeControls] def elaborate : TermElab := fun wrapper expected => do
  let helper := wrapper.getArgs.back!
  unless helper.isOfKind ``SourceHelpers.sourceHelpers do
    throwErrorAt helper "expected with_local_jit_helpers and a pasted call signature"
  let caller := helper[2]
  unless caller.isOfKind ``CallSignature.withCall || caller.isOfKind ``CallSignature.withSignature do
    throwErrorAt caller "expected a pasted call signature"
  let raw := caller.getArgs.back!
  let .ok text := RawSourceText.normalize raw.getAtomVal | throwErrorAt raw "invalid MoE source"
  let env := Parser.parserExtension.activateScoped (← getEnv) `VeriTile.Dist.Frontend.TritonExt.MoeDType
  let parsed ← match Parser.runParserCategory env `term ("triton {\n" ++ text ++ "\n}") with
    | .ok parsed => pure parsed
    | .error e => throwErrorAt raw "{e}"
  let parsed ← MoeDType.prepare caller[1] parsed
  let parsed ← MoeCdiv.prepare caller[1] parsed
  let finish := fun parsed => do
    let parsed ← MoeReturn.prepare parsed
    let `(triton { $stmts:tritonStmt* }) := parsed | throwErrorAt raw "invalid MoE body"
    let text := String.intercalate "\n" (stmts.toList.map (PythonFullConstructors.render ·.raw))
    let body := Syntax.atom raw.getHeadInfo ("{\n" ++ text ++ "\n}")
    let caller := caller.setArg (caller.getNumArgs - 1) body
    elabTerm (helper.setArg 2 caller) expected
  if wrapper.isOfKind ``moeControlWords then
    let addressOf ← elabTermEnsuringType wrapper[6] (← mkArrow (mkConst ``RegionName) (mkConst ``UInt64))
    bindWords caller[1] addressOf wrapper[3].getSepArgs.toList parsed finish
  else finish parsed

end VeriTile.Dist.Frontend.TritonExt.MoeControls
