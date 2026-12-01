import VeriTile.Dist.Frontend.TritonExt.SourceHelpers

namespace VeriTile.Dist.Frontend.TritonExt.MoeReturn
open Lean Elab Term
open VeriTile.Triton VeriTile.Triton.DSL

private partial def bare (s : Syntax) : Bool :=
  if s.getKind == choiceKind then s.getArgs.any bare
  else if s.getKind == ``tritonReturn then Bool.true
  else match (⟨s⟩ : TSyntax `tritonStmt) with
    | `(tritonStmt| return $xs:tritonExpr,*) => xs.getElems.isEmpty
    | _ => Bool.false

private partial def hasReturn (s : Syntax) : Bool :=
  (s.isAtom && s.getAtomVal == "return") || s.getArgs.any hasReturn

private partial def guarded? (s : Syntax) : Option (TSyntax `tritonExpr) := do
  if s.getKind == choiceKind then return ← s.getArgs.findSome? guarded?
  let `(tritonStmt| if $cond:tritonExpr { $body:tritonStmt* }) := s | none
  let [only] := body.toList | none
  guard (bare only.raw)
  return cond

/-- Guard the whole function continuation, including distributed sites. The
source kernel has a top-level scalar guard with a sole bare return. A return
from a nested loop or branch would need a different continuation. -/
partial def prepare (parsed : Syntax) : TermElabM Syntax := do
  if parsed.getKind == choiceKind then
    return parsed.setArgs (← parsed.getArgs.mapM prepare)
  let `(triton { $stmts:tritonStmt* }) := parsed | throwErrorAt parsed "expected a Triton body"
  let mut result : Array (TSyntax `tritonStmt) := #[]
  for stmt in stmts.reverse do
    if let some cond := guarded? stmt.raw then
      result := #[← `(tritonStmt| if tl.logical_not($cond:tritonExpr) { $result:tritonStmt* })]
    else
      if hasReturn stmt.raw then
        throwErrorAt stmt "MoE early return requires a top-level guard whose sole statement is a bare return"
      result := #[stmt] ++ result
  return (← `(triton { $result:tritonStmt* })).raw

end VeriTile.Dist.Frontend.TritonExt.MoeReturn
