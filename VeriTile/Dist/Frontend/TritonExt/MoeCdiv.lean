import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Dist.Frontend.TritonExt.SignedSum

/-! The pinned MoE GEMMs read a scalar signed int32 tile count from memory.
Triton's `standard.cdiv` computes `(x + d - 1) // d`. For a positive signed
int32 divisor the numerator wraps to int32 before signed division. The MoE host
allocates M_pad as torch.int32 (moe_utils.py:321,354 at 7908e4ea). Triton’s
standard.py:32–41 and semantic.py:252,269,320 at 0add6826 define the arithmetic. -/
namespace VeriTile.Dist.Frontend.TritonExt.MoeCdiv
open Lean Elab Term Meta
open VeriTile.Triton

private partial def entries (e : Expr) : TermElabM (List Expr) := do
  let e ← whnf e
  if e.isAppOfArity ``List.nil 1 then return []
  if e.isAppOfArity ``List.cons 3 then return e.getAppArgs[1]! :: (← entries e.getAppArgs[2]!)
  throwError "MoE cdiv requires a static call signature"

private partial def mentions (s : Syntax) (n : Name) : Bool :=
  if s.isIdent then s.getId.eraseMacroScopes == n else s.getArgs.any (mentions · n)

/-- The operand must be a positive signed int32 tile size. Check the concrete host specialization. -/
private def checkDivisor (w : TSyntax `tritonExpr) (constants : List Name) : TermElabM Unit := do
  let width ← match w with
    | `(tritonExpr| $n:num) => pure (mkNatLit n.getNat)
    | `(tritonExpr| $id:ident) => do
        unless constants.contains id.getId.eraseMacroScopes do
          throwErrorAt w "signed int32 cdiv requires a literal or immutable constexpr divisor"
        elabTermEnsuringType id (mkConst ``Nat)
    | _ => throwErrorAt w "signed int32 cdiv requires a literal or immutable constexpr divisor"
  let value ← if width.isFVar then
    pure (((← width.fvarId!.getDecl).value? (allowNondep := Bool.true)).getD width)
    else pure width
  if let some n ← getNatValue? (← whnf value) then
    if 0 < n && n < 2^31 then return
  throwErrorAt w "signed int32 cdiv requires a concrete divisor in 1..2147483647"

/-- Normalize scalar signed-load cdiv assignments in the straight-line source
prefix. Rebinding kills the old dtype. On other statements, conservatively
discard facts for every mentioned name, including writes nested in branches. -/
partial def prepare (signature body : Syntax) : TermElabM Syntax := do
  if body.getKind == choiceKind then return body.setArgs (← body.getArgs.mapM (prepare signature))
  let `(triton { $stmts:tritonStmt* }) := body | return body
  let profile ← elabTermEnsuringType signature (mkConst ``CallSignature)
  let mut ptrs := []
  for pair in ← entries (← mkAppM ``CallSignature.pointers #[profile]) do
    let .lit (.strVal name) ← whnf (← mkAppM ``Prod.fst #[pair]) | throwError "expected pointer name"
    if (← whnf (← mkAppM ``Prod.snd #[pair])).isAppOf ``SourceDType.i32 then
      ptrs := name.toName :: ptrs
  let mut constants := (← SourceHelpers.signatureNames signature).1
  let mut loaded : List Name := []
  let mut out := #[]
  for stmt in stmts do
    if let `(tritonStmt| $dst:ident = $rhs:tritonExpr) := stmt then
      let mut next := stmt
      let mut signedLoad := Bool.false
      if let `(tritonExpr| tl.load($p:ident)) := rhs then
        signedLoad := ptrs.contains p.getId.eraseMacroScopes
      if let `(tritonExpr| tl.cdiv($x:ident, $w:tritonExpr)) := rhs then
        if loaded.contains x.getId.eraseMacroScopes then
          checkDivisor w constants
          next ← `(tritonStmt| $dst:ident = tl.cast(
            tl.cast($x:ident + $w:tritonExpr - 1, tl.int32) // tl.cast($w:tritonExpr, tl.int32), tl.int32))
      let name := dst.getId.eraseMacroScopes
      loaded := loaded.erase name
      ptrs := ptrs.erase name
      constants := constants.erase name
      if signedLoad then loaded := name :: loaded
      out := out.push next
    else
      loaded := loaded.filter fun n => !(mentions stmt.raw n)
      ptrs := ptrs.filter fun n => !(mentions stmt.raw n)
      constants := constants.filter fun n => !(mentions stmt.raw n)
      out := out.push stmt
  return (← `(triton { $out:tritonStmt* })).raw

end VeriTile.Dist.Frontend.TritonExt.MoeCdiv
