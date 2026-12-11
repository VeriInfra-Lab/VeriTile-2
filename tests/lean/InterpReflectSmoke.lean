/-
tests.lean.InterpReflectSmoke

`reflect_kernel` (`VeriTile.Interp.Reflect`) on two bench kernels and on one
kernel that has every supported literal form, and the kernels it must reject.
-/
import Mathlib.Data.Real.Sqrt
import VeriTile.Interp.Reflect
import bench.examples.LogExp.Kernels
import tests.lean.InterpEvalSmoke

namespace VeriTile.Tests.InterpReflectSmoke

open VeriTile Triton VeriTile.Interp
open VeriTile.Bench.Examples

/-! ## Bench kernels -/

-- `originalKernel` is `add_kernel` at three fixed regions, and `add_kernel` renames its
-- parameters with `let`. Reuse the mirror declared by the execution smoke test.

example (blockSize : Nat) :
    (VectorAdd.Kernels.originalKernel.mirror blockSize).toReal
      = VectorAdd.Kernels.originalKernel blockSize :=
  VectorAdd.Kernels.originalKernel.toReal_mirror blockSize

-- The mirror is computable.
#guard match VectorAdd.Kernels.originalKernel.mirror 4 with
  | .mk inputs outputs body => (inputs.length, outputs.length, body.length) == (2, 1, 6)

-- `LogExp.log_exp_guardedKernel` has what `VectorAdd` lacks: the literals `0.5`, `80.0` and `0.0`,
-- comparisons, `boolAnd`, `where`, `broadcast`, `absFloat`, `castFloat` and two intrinsics.
reflect_kernel LogExp.log_exp_guardedKernel

example (xReg yReg : RegionName) (blockSize : Nat) :
    (LogExp.log_exp_guardedKernel.mirror xReg yReg blockSize).toReal
      = LogExp.log_exp_guardedKernel xReg yReg blockSize :=
  LogExp.log_exp_guardedKernel.toReal_mirror xReg yReg blockSize

/--
info: 'VeriTile.Bench.Examples.LogExp.log_exp_guardedKernel.toReal_mirror' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in
#print axioms LogExp.log_exp_guardedKernel.toReal_mirror

/-! ## Literal forms, a loop and an algorithm-level statement -/

noncomputable def literalForms (n : Nat) (q : ℚ) : ComputeKernel :=
  .mk [] [] [.forLoop "i" n [
    .assign .real [] "a" (.alg (.add .real .nil (.const (1 / 3 - 2 * 0.25)) (.const (-2.5e-3)))),
    .alg (.assign FloatDType.fp32.toTileDType [] "b" (.constFloat .fp32 q))]]

reflect_kernel literalForms

example (n : Nat) (q : ℚ) : literalForms.mirror n q = .mk [] [] [.forLoop "i" n [
    .assign .real [] "a" (.alg (.add .real .nil (.const (1 / 3 - 2 * 0.25)) (.const (-2.5e-3)))),
    .alg (.assign FloatDType.fp32.toTileDType [] "b" (.constFloat .fp32 q))]] := rfl

example (n : Nat) (q : ℚ) : (literalForms.mirror n q).toReal = literalForms n q :=
  literalForms.toReal_mirror n q

def realParameter (ε : ℝ) : ComputeKernel :=
  .mk [] [] [.assign .real [] "a" (.alg (.const ε))]

reflect_kernel realParameter

example (q : ℚ) : (realParameter.mirror q).toReal = realParameter (q : ℝ) :=
  realParameter.toReal_mirror q

/-! ## Projection-function and closed data eliminator lowering -/

private structure BasePorts where
  dst : RegionName
  unusedReal : ℝ

private structure ExtendedPorts extends BasePorts where
  offset : Nat

-- `noncomputable` (like benchmark parameter records carrying `ℝ` fields):
-- `reflect_kernel` must lower its field projections before compiling `.mirror`.
private noncomputable def smokePorts : ExtendedPorts where
  dst := "out"
  unusedReal := 0.25
  offset := 3

private inductive SumTree where
  | leaf (value : ℝ)
  | node (left right : SumTree)

private noncomputable def evalSumTreeBrec : SumTree → Op .real []
  | .leaf v => .const v
  | .node l r => .add .real .nil (evalSumTreeBrec l) (evalSumTreeBrec r)

private noncomputable def evalSumTreeRec (t : SumTree) : Op .real [] :=
  @SumTree.rec (fun _ => Op .real [])
    (fun v => .const v)
    (fun _ _ l r => .add .real .nil l r)
    t

private noncomputable def smokeTree : SumTree :=
  .node (.leaf 0.5) (.node (.leaf (1 / 4)) (.leaf (1 / 8)))

-- Exercises: (1) structure projection functions (`ExtendedPorts.toBasePorts`, `BasePorts.dst`,
-- `ExtendedPorts.offset`) on a noncomputable record via `isField`; (2) structural recursion
-- (`SumTree.brecOn`) and direct recursor elimination (`SumTree.rec`) over a closed non-AST
-- inductive via `isEliminator`.
noncomputable def projAndElimSmoke : ComputeKernel :=
  let base := ExtendedPorts.toBasePorts smokePorts
  let dst := BasePorts.dst base
  let off := ExtendedPorts.offset smokePorts
  let total := Op.add .real .nil (evalSumTreeBrec smokeTree) (evalSumTreeRec smokeTree)
  .mk [] [dst] [.store .real [] (.region dst (.constNat off)) (.alg total) .none]

reflect_kernel projAndElimSmoke

example : projAndElimSmoke.mirror.toReal = projAndElimSmoke :=
  projAndElimSmoke.toReal_mirror

example : projAndElimSmoke.mirror =
    .mk [] ["out"] [.store .real [] (.region "out" (.constNat 3)) (.alg
      (.add .real .nil
        (.add .real .nil (.const 0.5) (.add .real .nil (.const (1 / 4)) (.const (1 / 8))))
        (.add .real .nil (.const 0.5) (.add .real .nil (.const (1 / 4)) (.const (1 / 8)))))) .none] := rfl

#guard match projAndElimSmoke.mirror with
  | .mk inputs outputs body => (inputs.map (·.name), outputs.map (·.name), body.length) == ([], ["out"], 1)

/--
info: 'VeriTile.Tests.InterpReflectSmoke.projAndElimSmoke.toReal_mirror' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in
#print axioms projAndElimSmoke.toReal_mirror

/-! ## Negative examples: kernels that must be rejected -/

noncomputable def irrationalLiteral : ComputeKernel :=
  .mk [] [] [.assign .real [] "a" (.alg (.add .real .nil (.const (1 / 3)) (.const (Real.sqrt 2))))]

/-- error: reflect_kernel: non-rational literal √2 -/
#guard_msgs in
reflect_kernel irrationalLiteral

def swapPorts : ComputeKernel → ComputeKernel
  | .mk inputs outputs body => .mk outputs inputs body

def computedKernel : ComputeKernel := swapPorts (.mk [] [] [])

/-- error: reflect_kernel: unsupported constructor VeriTile.Triton.ComputeKernel.rec -/
#guard_msgs in
reflect_kernel computedKernel

end VeriTile.Tests.InterpReflectSmoke
