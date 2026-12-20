import Lean

/-! Fork-side adaptations for the pinned TritonBench quotations. Keep the pasted
bodies intact. Reject stale edits when a source fragment changes or repeats. -/
namespace VeriTile.Bench.PortCalls
open Lean

def adapt (t : TSyntax `term) (edits : List (String × String)) : MacroM (TSyntax `term) := do
  let raw := t.raw.getArgs.back!
  unless raw.isAtom do Macro.throwErrorAt t "expected a pasted Triton body"
  let mut text := raw.getAtomVal
  for (old, new) in edits do
    let [pre, post] := text.splitOn old
      | Macro.throwErrorAt t s!"expected exactly one occurrence of {old}"
    text := pre ++ new ++ post
  return ⟨t.raw.setArg (t.raw.getNumArgs - 1) (Syntax.atom raw.getHeadInfo text)⟩

-- The two Python procedures run sequentially with separate local variables.
-- In the inlined form their b_* and p_* registers would otherwise meet at a loop join
-- even though the query and key/value helpers have different tile layouts.
scoped macro "query_registers " t:term : term => do
  let raw := t.raw.getArgs.back!
  let body := raw.getAtomVal
  if body.contains "query_b_" || body.contains "query_p_" || !body.contains "b_do =" then
    Macro.throwErrorAt t "expected fresh query registers"
  let renamed := (body.replace "b_" "query_b_").replace "p_" "query_p_"
  return ⟨t.raw.setArg (t.raw.getNumArgs - 1) (Syntax.atom raw.getHeadInfo renamed)⟩

end VeriTile.Bench.PortCalls
