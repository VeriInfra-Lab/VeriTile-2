import VeriTile.Dist.Frontend.TritonDist.RawPython
import VeriTile.Triton.DSL.StatementJitFunctions

/-! Keep general JIT argument syntax out of the closed distributed parser.
Only source adapters which already use the JIT call grammar need this
constexpr check. The raw colon reader itself has no such dependency. -/
namespace VeriTile.Dist.Frontend.TritonDist.RawPython
open Lean Elab Term VeriTile.Triton.DSL

private def keywordLabelKind : Name := `VeriTile.Dist.Frontend.TritonDist.RawPython.keywordLabel

/-- The upstream constexpr check walks every syntax node containing "=",
including named helper arguments. Temporarily hide only a parsed argument's
label (not its value). The complete original label syntax is restored after
the upstream check; this is not a source or binding rewrite. -/
private partial def hideKeywordLabels (raw : Syntax) : StateM (Array Syntax) Syntax := do
  if let `(statementJitArgument| $key:ident = $value:tritonExpr) := raw then
    let labels ← get
    set (labels.push key.raw)
    let label := mkNode keywordLabelKind #[Syntax.mkNumLit (toString labels.size)]
    let actual ← hideKeywordLabels value.raw
    return raw.setArg 0 label |>.setArg 2 actual
  return raw.setArgs (← raw.getArgs.mapM hideKeywordLabels)

private partial def restoreKeywordLabels (labels : Array Syntax) (raw : Syntax) : Syntax :=
  if raw.isOfKind keywordLabelKind then
    labels[(⟨raw[0]⟩ : TSyntax `num).getNat]!
  else raw.setArgs (raw.getArgs.map (restoreKeywordLabels labels))

/-- Delegate alias and mutation checking to the upstream checker, after
disambiguating exactly the helper argument grammar from runtime assignments. -/
def prepareConstants (constants : List Name) (stmts : List (TSyntax `tritonStmt)) :
    MacroM (List (Ident × TSyntax `term) × List (TSyntax `tritonStmt)) := do
  let (masked, labels) := (stmts.mapM fun st => hideKeywordLabels st.raw).run #[]
  let (bindings, body) ← RawBodyConstants.prepare constants [] (masked.map fun raw => ⟨raw⟩)
  return (bindings, body.map fun st => ⟨restoreKeywordLabels labels st.raw⟩)

end VeriTile.Dist.Frontend.TritonDist.RawPython
