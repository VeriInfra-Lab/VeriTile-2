import Lean
import VeriTile.Triton.DSL.Syntax

/-! Known limitation (#5). Importing the pinned Triton syntax reserves
`true`, `false`, `tanh(` and `silu(` in ordinary Lean terms too. Whitespace
before the parenthesis avoids the two compound tokens. This control pins
the collision until an exact upstream port scopes the keywords. -/

run_cmd
  let env ← Lean.getEnv
  for (dsl, ordinary) in [("true", "Bool.true"), ("false", "Bool.false"),
                           ("tanh(1)", "tanh (1)"), ("silu(1)", "silu (1)")] do
    unless (Lean.Parser.runParserCategory env `tritonExpr dsl).isOk do
      throwError "expected a Triton expression: {dsl}"
    unless (Lean.Parser.runParserCategory env `term ordinary).isOk do
      throwError "expected an ordinary Lean term: {ordinary}"
    if (Lean.Parser.runParserCategory env `term dsl).isOk then
      throwError "keyword collision changed for {dsl}, revisit #5"
