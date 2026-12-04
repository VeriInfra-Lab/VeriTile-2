import VeriTile.Triton.DSL.SourceProcedures
import VeriTile.Triton.DSL.PythonFullConstructors

/-!
Base CUDA launch-query adapter (#991, split from #77; confirmed by the #81
tier-A scope decision and `documents/dist/TritonDistSubset.md:58`).

Supports the three zero-argument launch-query calls assigned to this adapter:
* `tl.extra.cuda.num_threads()` -> lowers to the call-signature launch constant
  `num_threads`;
* `tl.extra.cuda.num_warps()` -> lowers to the call-signature launch constant
  `num_warps`;
* `tl.extra.cuda.utils.num_warps()` -> lowers to the call-signature launch
  constant `num_warps`.

Documented meanings (accessed 2026-12-04):
* Triton v3.5.1 `third_party/nvidia/language/cuda/utils.py:16-23`:
  `num_threads()` returns `core.constexpr(_semantic.builder.options.num_warps * 32)`
  (total threads per CTA) and `num_warps()` returns
  `core.constexpr(_semantic.builder.options.num_warps)` (warps per CTA):
  https://github.com/triton-lang/triton/blob/v3.5.1/third_party/nvidia/language/cuda/utils.py#L16-L23
* Triton v3.5.1 `third_party/nvidia/language/cuda/__init__.py:3`:
  re-exports `num_threads` and `num_warps` from `.utils`, so
  `tl.extra.cuda.num_warps` and `tl.extra.cuda.utils.num_warps` name the same
  builtin:
  https://github.com/triton-lang/triton/blob/v3.5.1/third_party/nvidia/language/cuda/__init__.py#L3
* Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`,
  `python/triton_dist/kernels/nvidia/allreduce.py:41,644,675` imports
  `num_warps` from `triton.language.extra.cuda.utils`.

Per `documents/dist/TritonDistSubset.md:58`, `num_threads` and `num_warps` are
treated as independent launch constants supplied by the `CallSignature`
(`constexpr` with Lean type `Nat`, or `sourceConstants` with a natural-number
literal string). Callers requiring CUDA's `num_threads = num_warps * 32`
relation supply matching constants in their call signature. Unqualified
`num_threads()` / `num_warps()` (the separate `language_extra` registry entries)
and any other `tl.extra.cuda.*` call (such as `tl.extra.cuda.num_ctas()`) remain
rejected.

Import this module and open `VeriTile.Dist.Frontend.TritonExt.LaunchQuery` to
enable these spellings; importing alone leaves their tokens inactive.
-/
namespace VeriTile.Dist.Frontend.TritonExt.LaunchQuery
open Lean Elab Term Meta
open VeriTile.Triton VeriTile.Triton.DSL

scoped syntax (name := cudaNumThreads) "tl.extra.cuda.num_threads(" ")" : tritonExpr
scoped syntax (name := cudaNumWarps) "tl.extra.cuda.num_warps(" ")" : tritonExpr
scoped syntax (name := cudaUtilsNumWarps) "tl.extra.cuda.utils.num_warps(" ")" : tritonExpr

private abbrev SourceStmt := TSyntax `tritonStmt

private def isLaunchQueryNode (raw : Syntax) : Bool :=
  raw.getKind == ``cudaNumThreads || raw.getKind == ``cudaNumWarps ||
    raw.getKind == ``cudaUtilsNumWarps

private def selectLaunchQueryNode (raw : Syntax) : Syntax :=
  if raw.getKind == choiceKind then (raw.getArgs.find? isLaunchQueryNode).getD raw else raw

private partial def containsLaunchQuery (raw : Syntax) : Bool :=
  isLaunchQueryNode raw || raw.getArgs.any containsLaunchQuery

private def queryInfo? (raw : Syntax) : Option (String × String) :=
  let node := selectLaunchQueryNode raw
  if node.getKind == ``cudaNumThreads then
    some ("tl.extra.cuda.num_threads()", "num_threads")
  else if node.getKind == ``cudaNumWarps then
    some ("tl.extra.cuda.num_warps()", "num_warps")
  else if node.getKind == ``cudaUtilsNumWarps then
    some ("tl.extra.cuda.utils.num_warps()", "num_warps")
  else
    none

private def key (raw : Syntax) : Name := raw.getId.eraseMacroScopes

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [key raw] else raw.getArgs.toList.flatMap identifiers

private partial def assignedNames (raw : Syntax) : List Name :=
  let args := raw.getArgs
  let own :=
    if args.size ≥ 2 && args[0]!.isAtom &&
        ["for", "tl.for", "tl.static_range"].contains args[0]!.getAtomVal.trimAscii.toString &&
        args[1]!.isIdent then [key args[1]!]
    else if let `(tritonStmt| $id:ident : tl.constexpr = $_:tritonExpr) := raw then [key id.raw]
    else if args.size ≥ 2 && args[0]!.isIdent then
      match args.findIdx? (fun arg => arg.isAtom &&
          ["=", ":=", "+=", "-=", "*=", "/=", "//=", "%="].contains arg.getAtomVal.trimAscii.toString) with
      | some index => (args.toList.take index).flatMap identifiers
      | none => []
    else []
  own ++ args.toList.flatMap assignedNames

private partial def listEntries (value : Expr) : TermElabM (List Expr) := do
  let value ← whnf value
  if value.isAppOfArity ``List.nil 1 then return []
  if value.isAppOfArity ``List.cons 3 then
    return value.getAppArgs[1]! :: (← listEntries value.getAppArgs[2]!)
  throwError "launch query requires a statically known call signature"

private def stringValue (value : Expr) : TermElabM String := do
  let .lit (.strVal s) ← whnf value
    | throwError "call signature names and source constants must be literal strings"
  return s

private structure LaunchConstants where
  constexpr : List String
  sourceConstants : List (String × String)
  assigned : List Name

private def signatureLaunchConstants (rawProfile : Syntax) (stmts : Array SourceStmt) :
    TermElabM LaunchConstants := do
  let profile ← elabTermEnsuringType rawProfile (mkConst ``CallSignature)
  let constexpr ← (← listEntries (← mkAppM ``CallSignature.constexpr #[profile])).mapM stringValue
  let rawSource ← listEntries (← mkAppM ``CallSignature.sourceConstants #[profile])
  let sourceConstants ← rawSource.mapM fun pair => do
    let name ← stringValue (← mkAppM ``Prod.fst #[pair])
    let value ← stringValue (← mkAppM ``Prod.snd #[pair])
    return (name, value)
  return {
    constexpr
    sourceConstants
    assigned := stmts.toList.flatMap (assignedNames ·.raw)
  }

private def validateConstant (ctx : LaunchConstants) (raw : Syntax)
    (queryName constName : String) : TermElabM Unit := do
  let name := Name.mkSimple constName
  if ctx.assigned.contains name then
    throwErrorAt raw "launch constant '{constName}' cannot be shadowed or reassigned in the kernel body"
  if ctx.constexpr.contains constName then
    let value ← elabTerm (mkIdent name) none
    unless ← isDefEq (← inferType value) (mkConst ``Nat) do
      throwErrorAt raw "launch constant '{constName}' for {queryName} must have type Nat"
    return
  if let some literal := ctx.sourceConstants.lookup constName then
    unless literal.toNat?.isSome do
      throwErrorAt raw "launch constant '{constName}' for {queryName} must be a natural number literal"
    return
  throwErrorAt raw "{queryName} requires launch constant '{constName}' in the call signature"

private partial def lower (ctx : LaunchConstants) (raw : Syntax) : TermElabM Syntax := do
  if let some (queryName, constName) := queryInfo? raw then
    validateConstant ctx raw queryName constName
    let id := mkIdent (Name.mkSimple constName)
    return (← liftMacroM `(tritonExpr| $id:ident)).raw
  let args ← raw.getArgs.mapM (lower ctx)
  return raw.setArgs args

@[term_elab VeriTile.Triton.DSL.tritonBlock]
def elaborateBlock : TermElab := fun stx _ => do
  unless containsLaunchQuery stx do throwUnsupportedSyntax
  throwErrorAt stx "CUDA launch queries require a call signature supplying 'num_threads' or 'num_warps'"

@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature,
  term_elab VeriTile.Triton.DSL.CallSignature.withCall]
def elaborateSource : TermElab := fun stx expected => do
  let original := stx.getArgs.back!
  let .ok normalized := RawSourceText.normalize original.getAtomVal | throwUnsupportedSyntax
  let .ok parsed := Parser.runParserCategory (← getEnv) `term ("triton {\n" ++ normalized ++ "\n}")
    | throwUnsupportedSyntax
  let `(triton { $stmts:tritonStmt* }) := parsed | throwUnsupportedSyntax
  unless stmts.any (containsLaunchQuery ·.raw) do throwUnsupportedSyntax
  let ctx ← signatureLaunchConstants stx[1] stmts
  let lowered ← stmts.mapM fun st => return (⟨← lower ctx st.raw⟩ : SourceStmt)
  let source := String.intercalate "\n" (lowered.toList.map (PythonFullConstructors.render ·.raw))
  let replacement := Syntax.atom original.getHeadInfo ("{\n" ++ source ++ "\n}")
  elabTerm (stx.setArgs (stx.getArgs.set! (stx.getArgs.size - 1) replacement)) expected

end VeriTile.Dist.Frontend.TritonExt.LaunchQuery
