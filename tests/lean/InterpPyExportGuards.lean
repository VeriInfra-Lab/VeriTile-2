import VeriTile.Triton.DSL
import VeriTile.Interp.Carrier.PyExport
import VeriTile.Interp.Carrier.FPValue
import VeriTile.Interp.Reflect
import VeriTile.Meta.StatementAudit

/-! NumPy mirror exporter regressions for the #1752 guard constructors:
`natRequire`, `intRequire`, zero-stride range loops (`forRange`, `forRangeDyn`,
`forRangeInt`), and DSL-lowered kernels with runtime integer divisors. -/
namespace VeriTile.Tests.InterpPyExportGuards
open VeriTile.Triton VeriTile.Interp Lean

/-- Parse the `PROGRAM = json.loads("...")` JSON object emitted by `exportPython`. -/
private def exportedPlan (k : QKernel) : Except String Json := do
  let source ← Carrier.exportPython k
  let afterLoads := match source.splitOn "PROGRAM = json.loads(" with
    | [_, rest] => rest
    | _ => ""
  let quoted := match afterLoads.splitOn ")\n\ndef run" with
    | [q, _] => q
    | _ => ""
  let rawJson ← Json.parse quoted
  let planStr ← rawJson.getStr?
  Json.parse planStr

private def hasSubstr (haystack needle : String) : Bool :=
  (haystack.splitOn needle).length > 1

private def discreteState (ints : RegionName → Nat → Int := fun _ _ => 0)
    (nats : RegionName → Nat → Nat := fun _ _ => 0)
    (isInt : RegionName → Bool := fun _ => Bool.false) : State (Option (FP.Value .fp32)) where
  init := fun r i =>
    if isInt r then .mk .int (ints r i) else .mk .nat (nats r i)
  pids _ := 0
  numPids _ := 1
  undef d _ _ := FP.Structural.defaultValue d

private def runDiscrete (k : QKernel) (s : State (Option (FP.Value .fp32))) :
    Option (State (Option (FP.Value .fp32))) :=
  interp (FPValue.partialAlgebra .fp32) k s

/-! ### 1. `natRequire` (scalar, tile, empty tile) -/

private def natGuardScalar : QKernel := Id.run do
  let a : QOp .nat [] := .load .nat (.region "A" (.constNat 0)) .none
  let b : QOp .nat [] := .load .nat (.region "B" (.constNat 0)) .none
  let diff : QOp .nat [] := .natRequire (.ge .nat .nil a b) (.sub .nat .nil a b)
  return .mk ["A", "B"] ["O"] [.store .nat [] (.region "O" (.constNat 0)) (.alg diff) .none]

private def natGuardTile : QKernel := Id.run do
  let a : QOp .nat [4] := .load .nat (.region "A" (.arange 4)) .none
  let b : QOp .nat [] := .load .nat (.region "B" (.constNat 0)) .none
  let diff : QOp .nat [4] := .natRequire (.ge .nat .scalarR a b) (.sub .nat .scalarR a b)
  return .mk ["A", "B"] ["O"] [.store .nat [4] (.region "O" (.arange 4)) (.alg diff) .none]

private def natGuardEmpty : QKernel := Id.run do
  let empty : QOp .nat [0] := .arange 0
  let cond : QOp .bool [0] := .lt .nat .scalarR empty (.constNat 0)
  return .mk [] [] [.assign .nat [0] "e" (.alg (.natRequire cond empty))]

#guard (exportedPlan natGuardScalar).isOk
#guard match exportedPlan natGuardScalar with
  | .ok plan => hasSubstr plan.compress "[\"natRequire\",\"nat\",[]"
  | .error _ => Bool.false
#guard (exportedPlan natGuardTile).isOk
#guard match exportedPlan natGuardTile with
  | .ok plan => hasSubstr plan.compress "[\"natRequire\",\"nat\",[4]"
  | .error _ => Bool.false
#guard (exportedPlan natGuardEmpty).isOk
-- Accepted scalar: 7 - 2 = 5; refused scalar: 2 - 7 = none.
#guard ((runDiscrete natGuardScalar (discreteState (nats := fun r _ => if r == "A" then 7 else 2))).map
    fun s => (s.read "O" 0).read .nat) == some 5
#guard (runDiscrete natGuardScalar (discreteState (nats := fun r _ => if r == "A" then 2 else 7))).isNone
-- Accepted tile: [4,5,6,7] - 4 = [0,1,2,3]; refused tile: [4,3,6,7] - 4 = none.
#guard ((runDiscrete natGuardTile (discreteState (nats := fun r i =>
    if r == "A" then 4 + i else 4))).map
    fun s => (List.range 4).map fun i => (s.read "O" i).read .nat) == some [0, 1, 2, 3]
#guard (runDiscrete natGuardTile (discreteState (nats := fun r i =>
    if r == "A" then (if i == 1 then 3 else 4 + i) else 4))).isNone
-- Empty tile guard is vacuously satisfied.
#guard (runDiscrete natGuardEmpty (discreteState)).isSome

/-! ### 2. `intRequire` (scalar and tile) -/

private def intGuardScalar : QKernel := Id.run do
  let d : QOp .int [] := .load .int (.region "D" (.constNat 0)) .none
  let safe : QOp .int [] := .intRequire (.ne .int .nil d (.constInt 0)) d
  return .mk ["D"] ["O"] [.store .int [] (.region "O" (.constNat 0)) (.alg safe) .none]

private def intGuardTile : QKernel := Id.run do
  let d : QOp .int [4] := .load .int (.region "D" (.arange 4)) .none
  let safe : QOp .int [4] := .intRequire (.ne .int .scalarR d (.constInt 0)) d
  return .mk ["D"] ["O"] [.store .int [4] (.region "O" (.arange 4)) (.alg safe) .none]

#guard (exportedPlan intGuardScalar).isOk
#guard match exportedPlan intGuardScalar with
  | .ok plan => hasSubstr plan.compress "[\"intRequire\",\"int\",[]"
  | .error _ => Bool.false
#guard (exportedPlan intGuardTile).isOk
#guard match exportedPlan intGuardTile with
  | .ok plan => hasSubstr plan.compress "[\"intRequire\",\"int\",[4]"
  | .error _ => Bool.false
-- Accepted scalar: d = -3; refused scalar: d = 0.
#guard ((runDiscrete intGuardScalar (discreteState (ints := fun _ _ => -3) (isInt := fun _ => Bool.true))).map
    fun s => (s.read "O" 0).read .int) == some (-3)
#guard (runDiscrete intGuardScalar (discreteState (ints := fun _ _ => 0) (isInt := fun _ => Bool.true))).isNone
-- Accepted tile: [-2, 1, 3, -5]; refused tile with a single zero lane: [-2, 0, 3, -5].
#guard ((runDiscrete intGuardTile (discreteState
    (ints := fun _ i => match i with | 0 => -2 | 1 => 1 | 2 => 3 | _ => -5)
    (isInt := fun _ => Bool.true))).map
    fun s => (List.range 4).map fun i => (s.read "O" i).read .int) == some [-2, 1, 3, -5]
#guard (runDiscrete intGuardTile (discreteState
    (ints := fun _ i => match i with | 0 => -2 | 1 => 0 | 2 => 3 | _ => -5)
    (isInt := fun _ => Bool.true))).isNone

/-! ### 3. Zero-stride range checks (`forRange`, `forRangeDyn`, `forRangeInt`) -/

private def staticRangeKernel (lo hi stride : Nat) : QKernel :=
  .mk [] ["O"] [
    .assign .nat [] "acc" (.alg (.constNat 0)),
    .forRange "i" lo hi stride [
      .assign .nat [] "acc" (.alg (.add .nat .nil (.ref .nat [] "acc") (.ref .nat [] "i")))],
    .store .nat [] (.region "O" (.constNat 0)) (.alg (.ref .nat [] "acc")) .none]

private def dynRangeKernel : QKernel := Id.run do
  let lo : QOp .nat [] := .load .nat (.region "LO" (.constNat 0)) .none
  let hi : QOp .nat [] := .load .nat (.region "HI" (.constNat 0)) .none
  let step : QOp .nat [] := .load .nat (.region "STEP" (.constNat 0)) .none
  return .mk ["LO", "HI", "STEP"] ["O"] [
    .assign .nat [] "acc" (.alg (.constNat 0)),
    .forRangeDyn "i" lo hi step [
      .assign .nat [] "acc" (.alg (.add .nat .nil (.ref .nat [] "acc") (.ref .nat [] "i")))],
    .store .nat [] (.region "O" (.constNat 0)) (.alg (.ref .nat [] "acc")) .none]

private def intRangeKernel : QKernel := Id.run do
  let lo : QOp .int [] := .load .int (.region "LO" (.constNat 0)) .none
  let hi : QOp .int [] := .load .int (.region "HI" (.constNat 0)) .none
  let step : QOp .nat [] := .load .nat (.region "STEP" (.constNat 0)) .none
  return .mk ["LO", "HI", "STEP"] ["O"] [
    .assign .int [] "acc" (.alg (.constInt 0)),
    .forRangeInt "i" lo hi step [
      .assign .int [] "acc" (.alg (.add .int .nil (.ref .int [] "acc") (.ref .int [] "i")))],
    .store .int [] (.region "O" (.constNat 0)) (.alg (.ref .int [] "acc")) .none]

#guard (exportedPlan (staticRangeKernel 1 5 2)).isOk
#guard (exportedPlan (staticRangeKernel 5 1 0)).isOk
#guard (exportedPlan dynRangeKernel).isOk
#guard (exportedPlan intRangeKernel).isOk
-- Positive stride works (non-empty and empty); zero stride fails even when `lo >= hi`.
#guard ((runDiscrete (staticRangeKernel 1 5 2) discreteState).map fun s => (s.read "O" 0).read .nat) == some 4
#guard ((runDiscrete (staticRangeKernel 5 1 2) discreteState).map fun s => (s.read "O" 0).read .nat) == some 0
#guard (runDiscrete (staticRangeKernel 1 5 0) discreteState).isNone
#guard (runDiscrete (staticRangeKernel 5 1 0) discreteState).isNone
#guard ((runDiscrete dynRangeKernel (discreteState (nats := fun r _ =>
    if r == "LO" then 1 else if r == "HI" then 6 else 2))).map fun s => (s.read "O" 0).read .nat) == some 9
#guard (runDiscrete dynRangeKernel (discreteState (nats := fun r _ =>
    if r == "LO" then 6 else if r == "HI" then 1 else 0))).isNone
#guard ((runDiscrete intRangeKernel (discreteState
    (ints := fun r _ => if r == "LO" then -3 else 0)
    (nats := fun _ _ => 1)
    (isInt := fun r => r != "STEP"))).map fun s => (s.read "O" 0).read .int) == some (-6)
#guard (runDiscrete intRangeKernel (discreteState
    (ints := fun r _ => if r == "LO" then 0 else -3)
    (nats := fun _ _ => 0)
    (isInt := fun r => r != "STEP"))).isNone

/-! ### 4. DSL kernels with runtime divisors (`triton { ... }` + `reflect_kernel`) -/

def signedRuntimeDiv (X D Q R : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, D = tl.int32, Q = tl.int32, R = tl.int32
  x = tl.load(X)
  d = tl.load(D)
  q = x // d
  r = x % d
  tl.store(Q, q)
  tl.store(R, r)
}

def natRuntimeDiv (X D Q R : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32, D = tl.uint32, Q = tl.uint32, R = tl.uint32
  x = tl.load(X)
  d = tl.load(D)
  q = x // d
  r = x % d
  tl.store(Q, q)
  tl.store(R, r)
}

reflect_kernel signedRuntimeDiv
reflect_kernel natRuntimeDiv

private def signedDivMirror : QKernel := signedRuntimeDiv.mirror "X" "D" "Q" "R"
private def natDivMirror : QKernel := natRuntimeDiv.mirror "X" "D" "Q" "R"

-- Both DSL-lowered runtime-divisor kernels export cleanly with their guard nodes.
#guard match exportedPlan signedDivMirror with
  | .ok plan => hasSubstr plan.compress "\"intRequire\""
  | .error _ => Bool.false
#guard match exportedPlan natDivMirror with
  | .ok plan => hasSubstr plan.compress "\"natRequire\""
  | .error _ => Bool.false

-- Nonzero signed divisor matches C truncation; zero divisor refuses (`none`).
#guard ((runDiscrete signedDivMirror (discreteState
    (ints := fun r _ => if r == "X" then -7 else if r == "D" then 3 else 0)
    (isInt := fun _ => Bool.true))).map fun s => ((s.read "Q" 0).read .int, (s.read "R" 0).read .int))
  == some (-2, -1)
#guard (runDiscrete signedDivMirror (discreteState
    (ints := fun r _ => if r == "X" then -7 else 0)
    (isInt := fun _ => Bool.true))).isNone

-- Nonzero natural divisor succeeds; zero divisor refuses (`none`).
#guard ((runDiscrete natDivMirror (discreteState
    (nats := fun r _ => if r == "X" then 17 else if r == "D" then 5 else 0))).map
    fun s => ((s.read "Q" 0).read .nat, (s.read "R" 0).read .nat))
  == some (3, 2)
#guard (runDiscrete natDivMirror (discreteState
    (nats := fun r _ => if r == "X" then 17 else 0))).isNone

#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Tests.InterpPyExportGuards
