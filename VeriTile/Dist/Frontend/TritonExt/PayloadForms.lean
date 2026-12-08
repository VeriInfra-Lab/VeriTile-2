/-
The Tutorial 04 quantizer and dequantizer forms (#1290, owner decision c2 (a):
no floating-point claims). #993 refused four forms; K8 and K9 also put a product
of natural constexprs at a shape position. Open
`VeriTile.Dist.Frontend.TritonExt.PayloadForms` to rewrite these shapes of a
`with_triton_signature` body before the upstream expander; nothing else changes,
and every other use of the four forms is refused with the reason below.

1. **`NAME = tl.constexpr(e)`** (T04:344), where `e` is built from numeric
   literals with `+ - * /`, binds `NAME = e`, an ordinary floating scalar. The
   value is not interpreted further: no statement about it is made.
2. **`tl.cast(p, tl.pointer_type(tl.float8e4nv))`** (T04:350, 387), where `p` is
   a pointer parameter of the call signature that the body neither rebinds nor
   uses anywhere else. In Triton the cast changes the pointee type only. The
   compute frontend has one cell type per region, so the rewrite declares `p`'s
   region with FP8 cells for the whole body and drops the cast: offsets through
   it count FP8 elements, that is bytes. The FP8 values are uninterpreted
   payloads; no rounding or value claim follows.
3. **`for i in tl.static_range(a, b, c)`** (T04:354, 392), each of `a`, `b`, `c`
   a numeral or a natural constexpr of the signature or the body, is
   `range(a, b, c)`: the same counter values, unrolled at compile time.
4. **`tl.load(p, mask, other)`** (T04:358, 397, 399) with a numeral `other` is
   `tl.load(p, mask=mask, other=other)`.
5. **A product of natural constexprs** (numerals or names) as a `tl.arange`
   endpoint or a `tl.reshape` entry (T04:348, 359, 364, 386, 398, 400, 403) becomes
   the Lean natural it denotes. Runtime names stay refused.

Sources (accessed 2026-12-08):
- Triton v3.5.1 `cast` (pointer to pointer is a pointer bitcast), `constexpr`,
  `static_range` and `load(pointer, mask, other, ...)`:
  https://github.com/triton-lang/triton/blob/v3.5.1/python/triton/language/core.py
- Tutorial 04 at Triton-distributed 7908e4ea9010bb2238f9f05b28c904fd4b71c60a,
  `tutorials/04-deepseek-infer-all2all.py:336-408`.
-/
import VeriTile.Triton.DSL.PythonFullConstructors
import VeriTile.Triton.DSL.PythonTensorTuples

namespace VeriTile.Dist.Frontend.TritonExt.PayloadForms
open Lean Elab Term Meta
open VeriTile.Triton.DSL

scoped syntax (name := constexprCall) "tl.constexpr(" tritonExpr ")" : tritonExpr
scoped syntax (name := pointerCast) "tl.cast(" tritonExpr "," "tl.pointer_type(" tritonDType ")" ")" : tritonExpr
scoped syntax (name := staticRange3) "for " ident " in " "tl.static_range(" tritonExpr ", " tritonExpr ", "
  tritonExpr ")" " { " tritonStmt* " }" : tritonStmt
scoped syntax (name := loadOther) "tl.load(" tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr

private abbrev Operand := TSyntax `tritonExpr

private partial def literal : Operand → Bool
  | `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific) => Bool.true
  | `(tritonExpr| ($x:tritonExpr)) => literal x
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) =>
    literal a && literal b
  | _ => Bool.false

private def natural (constants : List Name) : Operand → Bool
  | `(tritonExpr| $_:num) => Bool.true
  | `(tritonExpr| $id:ident) => constants.contains id.getId.eraseMacroScopes
  | _ => Bool.false

private def term (e : Operand) : MacroM (TSyntax `term) := do
  let t : TSyntax `term := ⟨e.raw⟩
  `(($t : Nat))

/-- `A * B * …` over numerals and natural constexprs, as a Lean natural. -/
private partial def product? (constants : List Name) : Operand → Option (MacroM (TSyntax `term))
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
    let x ← if natural constants a then some (term a) else product? constants a
    guard (natural constants b)
    some do
      let x ← x
      let y ← term b
      `($x * $y)
  | _ => none

private def shapeEntry (constants : List Name) (e : Operand) : MacroM Operand := do
  match product? constants e with
  | some t =>
    let t ← t
    `(tritonExpr| $($t:term))
  | none => pure e

structure Found where
  casts : List Name := []
  changed : Bool := Bool.false

private def refuse {α} (at_ : Syntax) (msg : String) : StateT Found MacroM α :=
  Macro.throwErrorAt at_ s!"TritonExt PayloadForms: {msg}"

private partial def rewrite (pointers constants : List Name) (uses : Name → Nat) (raw : Syntax) :
    StateT Found MacroM Syntax := do
  if let `(tritonStmt| $id:ident = tl.constexpr($e:tritonExpr)) := raw then
    unless literal e do refuse raw "`tl.constexpr(e)` requires `e` built from numerals with + - * /"
    modify ({ · with changed := Bool.true })
    return (← `(tritonStmt| $id:ident = $e:tritonExpr)).raw
  if raw.isOfKind ``constexprCall then
    refuse raw "`tl.constexpr(...)` is accepted only as a statement `NAME = tl.constexpr(e)`"
  if raw.isOfKind ``pointerCast then
    let p : Operand := ⟨raw[1]⟩
    unless raw[4] matches `(tritonDType| tl.float8e4nv) do
      refuse raw "a pointer cast is accepted only to `tl.pointer_type(tl.float8e4nv)`"
    let `(tritonExpr| $id:ident) := p
      | refuse raw "a pointer cast is accepted only of a pointer parameter"
    let n := id.getId.eraseMacroScopes
    unless pointers.contains n do refuse raw "a pointer cast is accepted only of a pointer parameter"
    unless uses n == 1 do
      refuse raw s!"the cast pointer parameter `{n}` must not be used or rebound elsewhere in the body: its region holds one cell type"
    modify fun f => { f with casts := n :: f.casts, changed := Bool.true }
    return id.raw
  if raw.isOfKind ``staticRange3 then
    let bounds : List Operand := [⟨raw[4]⟩, ⟨raw[6]⟩, ⟨raw[8]⟩]
    unless bounds.all (natural constants) do
      refuse raw "three-argument `tl.static_range` requires numerals or natural constexpr names"
    let i : Ident := ⟨raw[1]⟩
    let body ← raw[11].getArgs.mapM (rewrite pointers constants uses)
    let body : Array (TSyntax `tritonStmt) := body.map (⟨·⟩)
    modify ({ · with changed := Bool.true })
    let (a, b, c) := (bounds[0]!, bounds[1]!, bounds[2]!)
    return (← `(tritonStmt| for $i:ident in range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr) { $body* })).raw
  if raw.isOfKind ``loadOther then
    let o : Operand := ⟨raw[5]⟩
    unless o.raw matches `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific) do
      refuse raw "a positional `other` of `tl.load` is accepted only as a numeral"
    let p : Operand := ⟨← rewrite pointers constants uses raw[1]⟩
    let m : Operand := ⟨← rewrite pointers constants uses raw[3]⟩
    modify ({ · with changed := Bool.true })
    let mask ← `(tritonMemKwarg| mask = $m:tritonExpr)
    let other ← `(tritonMemKwarg| other = $o:tritonExpr)
    return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonMemKwarg, $other:tritonMemKwarg))).raw
  let raw := raw.setArgs (← raw.getArgs.mapM (rewrite pointers constants uses))
  let entry (e : Operand) : StateT Found MacroM Operand := do
    let e' ← liftM (shapeEntry constants e : MacroM Operand)
    if e' != e then modify ({ · with changed := Bool.true })
    return e'
  match (⟨raw⟩ : Operand) with
  | `(tritonExpr| tl.arange($a:tritonExpr, $b:tritonExpr)) =>
    let a ← entry a
    let b ← entry b
    return (← `(tritonExpr| tl.arange($a:tritonExpr, $b:tritonExpr))).raw
  | `(tritonExpr| tl.reshape($x:tritonExpr, ($ds:tritonExpr,*))) =>
    let ds ← ds.getElems.mapM entry
    return (← `(tritonExpr| tl.reshape($x, ($ds,*)))).raw
  | `(tritonExpr| tl.reshape($x:tritonExpr, [$ds:tritonExpr,*])) =>
    let ds ← ds.getElems.mapM entry
    return (← `(tritonExpr| tl.reshape($x, [$ds,*]))).raw
  | _ => return raw

private partial def listValues (value : Expr) : TermElabM (List Expr) := do
  let value ← whnf value
  if value.isAppOfArity ``List.nil 1 then return []
  if value.isAppOfArity ``List.cons 3 then
    return value.getAppArgs[1]! :: (← listValues value.getAppArgs[2]!)
  throwError "call signature must be a statically known list"

private def stringOf (v : Expr) : TermElabM String := do
  let .lit (.strVal s) ← whnf v | throwError "call signature names must be string literals"
  return s

private partial def occurrences (n : Name) (raw : Syntax) : Nat :=
  (if raw.isIdent && raw.getId.eraseMacroScopes == n then 1 else 0) +
    raw.getArgs.foldl (fun k a => k + occurrences n a) 0

@[scoped term_elab VeriTile.Triton.DSL.CallSignature.withSignature]
def elaborate : TermElab := fun stx expected => do
  let profile ← instantiateMVars (← elabTermEnsuringType stx[1] (mkConst ``VeriTile.Triton.CallSignature))
  let entries ← (← listValues (← mkAppM ``VeriTile.Triton.CallSignature.pointers #[profile])).mapM fun v => do
    let v ← whnf v
    return (← stringOf v.getAppArgs[2]!, v.getAppArgs[3]!)
  let declared ← (← listValues (← mkAppM ``VeriTile.Triton.CallSignature.constexpr #[profile])).mapM stringOf
  -- Only natural constexprs; other carriers are bound as typed constants upstream.
  let declared ← declared.filterM fun n => do
    let some v ← observing? (withoutErrToSorry (elabTerm (mkIdent (Name.mkSimple n)) none)) | pure Bool.false
    isDefEq (← inferType v) (mkConst ``Nat)
  let raw := stx.getArgs.back!
  let .ok source := RawSourceText.normalize raw.getAtomVal | throwUnsupportedSyntax
  let .ok parsed := Parser.runParserCategory (← getEnv) `term ("triton {\n" ++ source ++ "\n}")
    | throwUnsupportedSyntax
  let `(triton { $body:tritonStmt* }) := parsed | throwUnsupportedSyntax
  let bodyConstants := body.toList.filterMap fun st => match st with
    | `(tritonStmt| $id:ident : tl.constexpr = $_:tritonExpr) => some id.getId.eraseMacroScopes
    | _ => none
  let constants := declared.map Name.mkSimple ++ bodyConstants
  let pointers := entries.map (Name.mkSimple ·.1)
  let uses (n : Name) := body.foldl (fun k st => k + occurrences n st.raw) 0
  let (lowered, found) ← liftMacroM <|
    (body.mapM fun st => rewrite pointers constants uses st.raw).run {}
  unless found.changed do throwUnsupportedSyntax
  let text := String.intercalate "\n" (lowered.toList.map PythonFullConstructors.render)
  let mut stx := stx.setArgs (stx.getArgs.set! (stx.getArgs.size - 1)
    (Syntax.atom raw.getHeadInfo ("{\n" ++ text ++ "\n}")))
  unless found.casts.isEmpty do
    let items ← entries.mapM fun (n, dt) => do
      let dt ← if found.casts.contains (Name.mkSimple n) then `(VeriTile.Triton.SourceDType.f8e4)
        else exprToSyntax dt
      let q : TSyntax `term := quote n
      `(($q, $dt))
    let sig : TSyntax `term := ⟨stx[1]⟩
    let items := items.toArray
    stx := stx.setArg 1 (← `(({ $sig with pointers := [$items,*] } : VeriTile.Triton.CallSignature)))
  elabTerm stx expected

end VeriTile.Dist.Frontend.TritonExt.PayloadForms
