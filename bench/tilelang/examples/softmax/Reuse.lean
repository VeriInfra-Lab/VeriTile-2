import bench.examples.SoftmaxStable.RealCorrect
import bench.examples.OnlineSoftmax.RealCorrect
import bench.tilelang.examples.softmax.RealCorrect

/-! #231. E.4 input for these two pairs. Count source lines occupied by theorems
reachable from the real-output proofs. A declaration shared by multiple proofs
is charged once. Imports, matching names and uses in statement types do not count. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax.Reuse

open Lean

private def relevant (m : Name) : Bool :=
  [`bench.examples.OnlineSoftmax, `bench.examples.SoftmaxStable,
   `bench.tilelang.examples.softmax, `bench.tilelang.examples.reduce,
   `VeriTile.Triton.Math].any (·.isPrefixOf m)

/-- Follow the proof terms only inside the examples and their math layer.
Count a physical module/line at most once, even for nested proof helpers. -/
private def lines (roots : List Name) :
    Elab.Command.CommandElabM (Std.HashSet (Name × Nat)) := do
  let env ← getEnv
  let modules := env.header.moduleNames
  let mut todo := roots
  let mut seen : NameSet := {}
  let mut covered : Std.HashSet (Name × Nat) := {}
  repeat
    let n :: tail := todo | break
    todo := tail
    if seen.contains n then continue
    seen := seen.insert n
    let some idx := env.getModuleIdxFor? n | continue
    let m := modules[idx.toNat]!
    if !relevant m then continue
    let some (.thmInfo thm) := env.find? n | continue
    todo := thm.value.getUsedConstants.toList ++ todo
    let some loc ← findDeclarationRanges? n | continue
    for i in [loc.selectionRange.pos.line : loc.range.endPos.line + 1] do
      covered := covered.insert (m, i)
  for n in [``VeriTile.Triton.TiledSoftmax.naive_eq_stable,
      ``VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch] do
    unless seen.contains n do throwError "missing softmax proof dependency {n}"
  return covered

open VeriTile.Bench.Examples

run_cmd do
  let tritonLines ← lines [``SoftmaxStableCorrect.naive_softmax_correct,
    ``SoftmaxStableCorrect.stable_softmax_correct, ``OnlineSoftmax.online_softmax_correctness,
    ``OnlineSoftmax.online_softmax_output_correctness]
  let tileLines ← lines [``naive_softmax, ``stable_softmax, ``batch_softmax, ``online_softmax]
  let shared := tileLines.filter tritonLines.contains
  let union := tileLines.union tritonLines
  logInfo m!"E.4 softmax lemma lines: Triton {tritonLines.size}, TileLang {tileLines.size}, shared {shared.size}, union {union.size}"
  if shared.isEmpty then throwError "expected shared softmax proof lines"

end VeriTile.Bench.TileLang.Examples.Softmax.Reuse
