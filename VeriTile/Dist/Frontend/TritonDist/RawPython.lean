import VeriTile.Dist.Frontend.TritonDist.Syntax
import VeriTile.Triton.DSL.CallSignature

/-! The raw reader is upstream-owned. Extend only the colon-suite spelling
of the already admitted `dl.simt_exec_region` construct (#1097), reusing
the upstream lexical-line and indentation checks. No lowering or source
semantics change here. The general JIT argument checker is deliberately
kept in a separate typed-source module. -/
namespace VeriTile.Dist.Frontend.TritonDist.RawPython
open Lean Elab Term Parser VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist
open private logicalLines suite from VeriTile.Triton.DSL.RawSourceText

private def simtHeader? (env : Environment) (text : String) : Bool := Id.run do
  unless text.startsWith "with dl.simt_exec_region" && text.endsWith ":" do return Bool.false
  let header := (text.dropEnd 1).toString
  -- A statement is required to validate the header against the existing
  -- grammar. The probe is parsed only, never inserted into the source.
  let .ok parsed := Parser.runParserCategory env `term
    ("triton { " ++ header ++ " { vt_header_check = 1 } }")
    | return Bool.false
  let `(triton { $st:tritonStmt }) := parsed | return Bool.false
  unless st.raw.isOfKind ``VeriTile.Dist.Frontend.TritonDist.dlStmt do return Bool.false
  match (⟨st.raw[0]⟩ : TSyntax `distributedCallStmt) with
  | `(distributedCallStmt| with dl.simt_exec_region() as ($_:ident, $_:ident) { $_:tritonStmt* }) =>
    return Bool.true
  | _ => return Bool.false

/-- Reuse the upstream logical-line reader and suite checker, replacing only
exact distributed suite headers with collision-free temporary if headers. -/
def normalize? (env : Environment) (raw : String) : Except String (Option String) := do
  unless raw.contains "dl.simt_exec_region" do return none
  let source := ((raw.drop 1).dropEnd 1).toString
  -- Other brace quotations may contain Lean antiquotation syntax. If the
  -- Python lexical reader cannot read them, leave them to the normal path.
  let .ok lines := logicalLines source | return none
  let mut normalized : Array RawSourceText.Line := #[]
  let mut headers : Array (String × String) := #[]
  let joined := String.intercalate "\n" (lines.toList.map (·.text))
  let mut index := 0
  for line in lines do
    if simtHeader? env line.text then
      let mut key := s!"__veritile_dist_suite_{index}"
      while joined.contains key do
        index := index + 1
        key := s!"__veritile_dist_suite_{index}"
      index := index + 1
      let head := (line.text.dropEnd 1).toString
      normalized := normalized.push {line with text := "if " ++ key ++ ":"}
      headers := headers.push ("if " ++ key ++ " {", head ++ " {")
    else
      normalized := normalized.push line
  if headers.isEmpty then return none
  let (body,after) ← suite normalized 0 normalized[0]!.indent
  unless after == normalized.size do throw "unmatched else/elif or inconsistent source indentation"
  return some (headers.foldl (fun body (key,head) => body.replace key head) body)

@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature,
  term_elab VeriTile.Triton.DSL.CallSignature.withCall]
def elaborate : TermElab := fun stx expected => do
  let raw := stx.getArgs.back!
  let source ← match normalize? (← getEnv) raw.getAtomVal with
    | .ok (some text) => pure text
    | .ok none => throwUnsupportedSyntax
    | .error message => throwErrorAt raw "{message}"
  let arg := Syntax.atom raw.getHeadInfo ("{\n" ++ source ++ "\n}")
  elabTerm (stx.setArgs (stx.getArgs.set! (stx.getArgs.size-1) arg)) expected

end VeriTile.Dist.Frontend.TritonDist.RawPython
