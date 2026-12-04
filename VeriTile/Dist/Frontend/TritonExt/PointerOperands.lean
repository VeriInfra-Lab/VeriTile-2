/-
Two operand forms of Tutorial 04 that the upstream expander reads with the wrong
pointer role (#993). Import this module to enable both rewrites of
`with_triton_signature` bodies; the upstream expander is unchanged.

1. **A constexpr sum as a factor.** The upstream expander treats a name that is
   not a register as a pointer base when it leads a sum, so
   `act_pos * (NUM_TOT_EXPERTS + WORLD_SIZE)` (T04:157) and
   `(EXPERTS_PER_RANK + 1) * 4` (T04:245) fail with a dtype mismatch. In Triton
   3.5.1 both names are `tl.constexpr` integers and the sum is an integer. The
   rewrite marks such a leading name, when it is a constexpr of the call
   signature or of the body, as the natural constant the expander already
   produces for the same name elsewhere (`Op.constNat`). Nothing else changes.
2. **Pointer minus scalar.** `gather_index + scatter_idx - row_start` (T04:311)
   is `(gather_index + scatter_idx) - row_start`. Triton lowers both steps to
   `addptr` on element offsets, so the address is `gather_index` plus
   `scatter_idx - row_start` elements. The rewrite regroups the offsets as
   `gather_index + (scatter_idx - row_start)`, the form the expander already
   types (signed offset, element type of the pointer parameter). The regrouping
   is exact only on signed operands: a natural `a - c` (for example on
   `tl.arange`) truncates at 0, where Triton addresses below `p + a`. So it applies
   only when the sum is rooted at a pointer parameter of the call signature that
   the body never rebinds, and the body is refused if a regrouped subtraction
   elaborates as a natural `Op.sub`. On hardware the regrouping agrees whenever
   `scatter_idx - row_start` fits the offset's int32 dtype.

Sources (accessed 2026-12-04):
- Triton v3.5.1 `semantic.add`/`sub` (pointer plus or minus integer is `addptr`, negated for `sub`):
  https://github.com/triton-lang/triton/blob/v3.5.1/python/triton/language/semantic.py#L177-L232
- Triton v3.5.1 `constexpr` arithmetic:
  https://github.com/triton-lang/triton/blob/v3.5.1/python/triton/language/core.py#L171-L260
- Tutorial 04 at Triton-distributed 7908e4ea9010bb2238f9f05b28c904fd4b71c60a,
  `tutorials/04-deepseek-infer-all2all.py:157,245,311`.
-/
import VeriTile.Triton.DSL.PythonFullConstructors

namespace VeriTile.Dist.Frontend.TritonExt.PointerOperands
open Lean Elab Term Meta
open VeriTile.Triton.DSL

private abbrev Operand := TSyntax `tritonExpr

/-- The name leading a parenthesized sum, as `A` in `(A + B + 1)`. -/
private partial def leading? : Operand → Option Ident
  | `(tritonExpr| ($x:tritonExpr)) => leading? x
  | `(tritonExpr| $x:tritonExpr + $_:tritonExpr) => match x with
    | `(tritonExpr| $id:ident) => some id
    | _ => leading? x
  | _ => none

/-- Replace the leading name of a sum by the typed natural constant it denotes. -/
private partial def markLeading (constants : List Name) (e : Operand) : MacroM Operand := do
  match e with
  | `(tritonExpr| ($x:tritonExpr)) => do
    let x ← markLeading constants x
    `(tritonExpr| ($x:tritonExpr))
  | `(tritonExpr| $x:tritonExpr + $y:tritonExpr) => match x with
    | `(tritonExpr| $id:ident) =>
      if constants.contains id.getId.eraseMacroScopes then
        let t ← `((VeriTile.Triton.DSL.CallValue.natural $id:ident : Nat))
        `(tritonExpr| $($t:term) + $y:tritonExpr)
      else pure e
    | _ => do
      let x ← markLeading constants x
      `(tritonExpr| $x:tritonExpr + $y:tritonExpr)
  | _ => pure e

private partial def rooted (pointers : List Name) : Operand → Bool
  | `(tritonExpr| $id:ident) => pointers.contains id.getId.eraseMacroScopes
  | `(tritonExpr| ($x:tritonExpr)) => rooted pointers x
  | `(tritonExpr| $x:tritonExpr + $_:tritonExpr) => rooted pointers x
  | _ => Bool.false

/-- With `drop`, `p + a - c` becomes `p + a`: the control body whose natural
subtractions are those of the regrouped body minus the regrouped ones. -/
private partial def rewrite (pointers constants : List Name) (drop : Bool) (raw : Syntax) : MacroM Syntax := do
  let raw := raw.setArgs (← raw.getArgs.mapM (rewrite pointers constants drop))
  match (⟨raw⟩ : Operand) with
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
    if (leading? a).isSome || (leading? b).isSome then
      let a ← markLeading constants a
      let b ← markLeading constants b
      return (← `(tritonExpr| $a:tritonExpr * $b:tritonExpr)).raw
    return raw
  | `(tritonExpr| $p:tritonExpr + $a:tritonExpr - $c:tritonExpr) =>
    if rooted pointers p then
      if drop then return (← `(tritonExpr| $p:tritonExpr + $a:tritonExpr)).raw
      return (← `(tritonExpr| $p:tritonExpr + ($a:tritonExpr - $c:tritonExpr))).raw
    return raw
  | _ => return raw

/-- Names assigned anywhere in the body, including augmented assignments and loop counters. -/
private partial def assigned (raw : Syntax) : List Name := Id.run do
  let args := raw.getArgs.toList
  let ops := ["=", ":=", "+=", "-=", "*=", "/=", "%=", "//="]
  let here := match args.findIdx? (fun a => a.isAtom && ops.contains a.getAtomVal.trimAscii.toString) with
    | some i => (args.take i).filter (·.isIdent) |>.map (·.getId.eraseMacroScopes)
    | none => []
  let counter := match args with
    | first :: id :: _ => if first.isAtom && ["for", "tl.for"].contains first.getAtomVal.trimAscii.toString &&
        id.isIdent then [id.getId.eraseMacroScopes] else []
    | _ => []
  return here ++ counter ++ args.flatMap assigned

/-- Natural subtractions `Op.sub` at `TileDType.nat` in an elaborated term. -/
private partial def natSubs (e : Expr) : Nat :=
  match e with
  | .app .. =>
    let args := e.getAppArgs
    let here := if e.getAppFn.isConstOf ``VeriTile.Triton.Op.sub &&
      args.any (·.isConstOf ``VeriTile.Triton.TileDType.nat) then 1 else 0
    args.foldl (fun n x => n + natSubs x) (here + natSubs e.getAppFn)
  | .lam _ t b _ | .forallE _ t b _ => natSubs t + natSubs b
  | .letE _ t v b _ => natSubs t + natSubs v + natSubs b
  | .mdata _ b | .proj _ _ b => natSubs b
  | _ => 0

private partial def listValues (value : Expr) : TermElabM (List Expr) := do
  let value ← whnf value
  if value.isAppOfArity ``List.nil 1 then return []
  if value.isAppOfArity ``List.cons 3 then
    return value.getAppArgs[1]! :: (← listValues value.getAppArgs[2]!)
  throwError "call signature must be a statically known list"

private def names (values : List Expr) (pair : Bool) : TermElabM (List Name) :=
  values.mapM fun v => do
    let v ← whnf v
    let v ← if pair then whnf v.getAppArgs[2]! else pure v
    let .lit (.strVal s) := v | throwError "call signature names must be string literals"
    return Name.mkSimple s

@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature]
def elaborate : TermElab := fun stx expected => do
  let profile ← instantiateMVars (← elabTermEnsuringType stx[1] (mkConst ``VeriTile.Triton.CallSignature))
  let pointers ← names (← listValues (← mkAppM ``VeriTile.Triton.CallSignature.pointers #[profile])) Bool.true
  let declared ← names (← listValues (← mkAppM ``VeriTile.Triton.CallSignature.constexpr #[profile])) Bool.false
  -- Only natural constexprs; other carriers are bound as typed constants upstream.
  let declared ← declared.filterM fun n => do
    let some v ← observing? (withoutErrToSorry (elabTerm (mkIdent n) none)) | pure Bool.false
    isDefEq (← inferType v) (mkConst ``Nat)
  let raw := stx.getArgs.back!
  let .ok source := RawSourceText.normalize raw.getAtomVal | throwUnsupportedSyntax
  let .ok parsed := Parser.runParserCategory (← getEnv) `term ("triton {\n" ++ source ++ "\n}")
    | throwUnsupportedSyntax
  let `(triton { $body:tritonStmt* }) := parsed | throwUnsupportedSyntax
  let bodyConstants := body.toList.filterMap fun st => match st with
    | `(tritonStmt| $id:ident : tl.constexpr = $_:tritonExpr) => some id.getId.eraseMacroScopes
    | _ => none
  -- A rebound name no longer denotes the parameter's address.
  let rebound := body.toList.flatMap (assigned ·.raw)
  let pointers := pointers.filter (!rebound.contains ·)
  let render (drop : Bool) : TermElabM String := do
    let lowered ← liftMacroM (body.mapM fun st => rewrite pointers (declared ++ bodyConstants) drop st.raw)
    return String.intercalate "\n" (lowered.toList.map PythonFullConstructors.render)
  let source ← render Bool.false
  if source == String.intercalate "\n" (body.toList.map (PythonFullConstructors.render ·.raw)) then
    throwUnsupportedSyntax
  let withSource (text : String) :=
    stx.setArgs (stx.getArgs.set! (stx.getArgs.size - 1) (Syntax.atom raw.getHeadInfo ("{\n" ++ text ++ "\n}")))
  let result ← elabTerm (withSource source) expected
  let control ← render Bool.true
  -- Regrouped subtractions must be signed: compare with the body that drops them.
  unless control == source do
    let dropped ← elabTerm (withSource control) expected
    synthesizeSyntheticMVarsNoPostponing
    if natSubs (← instantiateMVars result) != natSubs (← instantiateMVars dropped) then
      throwErrorAt stx "TritonExt: `p + a - b` regroups as `p + (a - b)` only on signed operands; this subtraction is natural and would truncate at 0"
  return result

end VeriTile.Dist.Frontend.TritonExt.PointerOperands
