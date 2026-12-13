/- Native executable registry. Reflected example kernels live outside the
interpreter target. The host binary32 fragment serves the registered entries
until the general-purpose carriers are registered. -/
import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.Main
import VeriTile.Interp.Run.GridOrder
import tests.interp.HyperConnections
import tests.interp.FamilyA1
import tests.interp.FamilyA2
import tests.interp.FamilyB1
import tests.interp.FamilyB2
import tests.interp.FamilyC1
import tests.interp.FamilyC2
import bench.examples.FlatVectorAdd.Kernels
import bench.examples.FloatDTypeAdd.Kernels
import bench.examples.VectorAdd.Kernels
import bench.examples.OnlineSoftmax.Kernels

open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Interp.Run
open VeriTile.Bench.Examples

namespace VeriTile.Interp.Run

-- Give the executable's fixed port bindings their own names, so its mirrors
-- can be imported alongside the reflection and execution regression modules.
def vectorProgram (block : Nat) := VectorAdd.Kernels.originalKernel block
def softmaxProgram (cols : Nat) := OnlineSoftmax.Kernels.onlineSoftmaxKernel "x" "y" cols

def flatVectorProgram (width length : Nat) :=
  FlatVectorAdd.Kernels.flat_vector_addKernel "x" "y" "out" width length
def floatAddProgram (width : Nat) := FloatDTypeAdd.Kernels.float_addKernel "x" "y" "out" width

reflect_kernel flatVectorProgram
reflect_kernel floatAddProgram
reflect_kernel vectorProgram
reflect_kernel softmaxProgram

-- An unsupported numeric operation produces no value. No numeric placeholder
-- can reach a result file. The table below admits only the reflected registry kernels.
private def fp32 : CAlgebra (Option Float32) where
  literal := fun _ _ q => if q == 0 then some 0 else none
  negInf := some (-1 / 0)
  binary := fun _ _ op a b => do
    let x ← a
    let y ← b
    match op with
    | .add => some (x + y) | .sub => some (x - y) | .mul => some (x * y)
    | .div => some (x / y) | .max => some (max x y) | .pow => none
  unary := fun _ op a => match op with
    | .exp | .libdeviceExp => a.map Float32.exp
    | _ => none
  cast := fun _ src dst a => if src == dst then a else none
  fromNat := fun _ n => some n.toFloat32
  fromInt := fun _ i => some (Float32.ofInt i)
  fp32Bits := fun b => some (Float32.ofBits b.bits.toNat.toUInt32)
  fp32Load := id
  reduceMax := fun _ {_} _ _ _ _ => none
  reduceSum := fun _ {_} _ _ _ _ => none

private def readWord (data : ByteArray) (i : Nat) : UInt32 :=
  (data.extract (4*i) (4*i+4)).data.foldr (fun b w => (w <<< 8) ||| b.toUInt32) 0

private def runFP32 : RunCarrier := fun grid k inputs out shape => do
  unless inputs.all (fun (_, t) => t.dtype == .fp32) do throw "fp32-basic needs fp32 tensors"
  let count := elementCount shape
  let sentinel := readWord (← sentinelBytes .fp32) 0
  let initial : State (Option Float32) := {
    init := fun reg i => .mk .real do
      if reg == out && i < count then return Float32.ofBits sentinel
      let t ← inputs.lookup reg
      guard (4*i+4 ≤ t.data.size)
      return Float32.ofBits (readWord t.data i)
    pids := fun _ => 0, numPids := fun _ => 1
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let some state := runGrid fp32 k grid initial | throw "kernel execution failed"
  if state.cells.toList.any (fun ((region, offset), _) => region == out && offset ≥ count) then
    throw s!"kernel wrote outside output {out.name}"
  let mut bytes := ByteArray.empty
  for i in [:count] do
    let some cell := state.cells[(out,i)]? | throw s!"kernel did not write {out.name}[{i}]"
    let some value := cell.read .real | throw s!"unsupported value at {out.name}[{i}]"
    if value.toBits == sentinel then throw s!"output retains the sentinel at {out.name}[{i}]"
    for j in [:4] do bytes := bytes.push (value.toBits >>> (8*j).toUInt32).toUInt8
  return ⟨.fp32, shape, bytes⟩

-- Incomplete writes and unsupported arithmetic must fail before persistence.
#guard !(runFP32 [1] (.mk [] [] []) [] "out" [1]).isOk
#guard !(runFP32 [1] (.mk [] [] [.store .real [] (.region "out" (.constNat 0))
  (.alg (.const (1/3))) .none]) [] "out" [1]).isOk

-- Even if every declared output was written, an unmasked tail store is an error.
#guard !(runFP32 [1] (.mk [] [] [
  .store .real [] (.region "out" (.constNat 0)) (.alg (.const 0)) .none,
  .store .real [] (.region "out" (.constNat 1)) (.alg (.const 0)) .none]) [] "out" [1]).isOk

private def programs (dims : List Nat) : Except String Nat := do
  let x := dims.headD 0
  unless x > 0 && dims.tail.all (· == 1) do throw "these kernels require a positive one-dimensional grid"
  return x

private def gridProbeState : State (Option Float32) := {
  init := fun _ _ => .mk .nat 0, pids := fun _ => 0, numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d }

-- Literal schedules check both padding and axis order independently of the index formula.
example : launchOrder [2, 3] =
    [(0, 0, 0), (0, 1, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0)] := by decide
example : launchOrder [2, 2, 2] =
    [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
     (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)] := by decide
example : launchOrder [3] = [(0, 0, 0), (1, 0, 0), (2, 0, 0)] := by decide
example : launchOrder [2, 0, 3] = [] := by decide

-- Check the three-dimensional schedule against a noncommutative accumulation
-- of the eight linearized program ids. A different order or lost predecessor memory fails.
#guard Id.run do
  let addr : QMemAccess .nat [] := .region "trace" (.constNat 0)
  let digit : QOp .nat [] := .add .nat .nil (.programId 0) (.mul .nat .nil (.numPrograms 0)
    (.add .nat .nil (.programId 1) (.mul .nat .nil (.numPrograms 1) (.programId 2))))
  let step : QOp .nat [] := .add .nat .nil (.mul .nat .nil (.load .nat addr .none) (.constNat 10)) digit
  let probe : QKernel := .mk [] [] [.store .nat [] addr (.alg step) .none]
  return (runGrid fp32 probe [2, 2, 2] gridProbeState).map
    (fun t => (t.read "trace" 0).read .nat) == some 4261537

-- Each program reads the initial register before overwriting it. The second
-- program would store 9 if the first program's registers leaked through.
#guard Id.run do
  let probe : QKernel := .mk [] [] [
    .store .nat [] (.region "seen" (.programId 0)) (.alg (.ref .nat [] "local")) .none,
    .assign .nat [] "local" (.alg (.constNat 9))]
  let initial := gridProbeState.setReg "local" .nat [] (fun _ => 7)
  return (runGrid fp32 probe [2] initial).map (fun t => (t.read "seen" 1).read .nat) == some 7

private def vectorAdd (kernel : Nat → QKernel) : KernelEntry where
  inputs := ["x", "y"]
  output := "out"
  bind := fun dims shape => do
    let x ← programs dims
    let [size] := shape | throw "VectorAdd needs vectors"
    unless size > 0 && size % x == 0 do throw "vector length must be a positive multiple of grid X"
    return kernel (size / x)

private def softmax (kernel : Nat → QKernel) : KernelEntry where
  inputs := ["x"]
  output := "y"
  bind := fun dims shape => do
    let x ← programs dims
    let [rows, cols] := shape | throw "OnlineSoftmax needs a matrix"
    unless rows == x && cols > 0 do throw "OnlineSoftmax needs one program per row and a nonempty row"
    return kernel cols

private def vectorLength (shape : List Nat) : Except String Nat := do
  let [length] := shape | throw "expected one-dimensional vector inputs"
  unless length > 0 do throw "expected nonempty vector inputs"
  return length

private def flatVectorAdd (kernel : Nat → Nat → QKernel) : KernelEntry where
  inputs := ["x", "y"]
  output := "out"
  bind := fun _ _ => throw "FlatVectorAdd requires blockSize and nElements"
  bindConstants := fun constants dims shape => do
    let blocks ← programs dims
    let size ← vectorLength shape
    let some width := constants.lookup "blockSize" | throw "FlatVectorAdd requires blockSize"
    let some length := constants.lookup "nElements" | throw "FlatVectorAdd requires nElements"
    unless constants.length == 2 && width > 0 && length == size && blocks == (length + width - 1) / width do
      throw "FlatVectorAdd needs nElements equal to the tensor length and grid X = ceil(nElements/blockSize)"
    return kernel width length

private def floatDTypeAdd (kernel : Nat → QKernel) : KernelEntry where
  inputs := ["x", "y"]
  output := "out"
  bind := fun _ _ => throw "FloatDTypeAdd requires BLOCK_SIZE"
  bindConstants := fun constants dims shape => do
    let blocks ← programs dims
    let size ← vectorLength shape
    let [("BLOCK_SIZE", width)] := constants | throw "FloatDTypeAdd requires only BLOCK_SIZE"
    unless width > 0 && blocks * width == size do
      throw "FloatDTypeAdd needs grid X * BLOCK_SIZE equal to the tensor length"
    return kernel width

private def basicExamples : List (String × ExampleBinding KernelEntry) := [
  ("VectorAdd", bind_example% vectorProgram => vectorAdd),
  ("OnlineSoftmax", bind_example% softmaxProgram => softmax),
  ("FlatVectorAdd", bind_example% flatVectorProgram => flatVectorAdd),
  ("FloatDTypeAdd", bind_example% floatAddProgram => floatDTypeAdd)]

private def exampleCliWithFiles (files : List (String × ExampleBinding FileEntry))
    (args : List String) (families : List (String × ExampleBinding FileEntry) := []) : IO UInt32 := do
  let runners {α : Type} (entries : List (String × ExampleBinding α)) : List (String × α) :=
    entries.map fun (key, entry) => (key, entry.entry)
  let allFiles := files ++ families
  if args == ["--example-sources"] then
    match validateFileRegistry (runners allFiles) with
    | .error message =>
      IO.eprintln message
      return 1
    | .ok () => pure ()
    let sources {α : Type} (entries : List (String × ExampleBinding α)) : List (String × Lean.Json) :=
      entries.map fun (key, entry) => (key, Lean.Json.str entry.source)
    IO.println (Lean.Json.mkObj (sources basicExamples ++ sources files)).compress
    return 0
  if args == ["--family-sources"] then
    match validateFileRegistry (runners allFiles) with
    | .error message =>
      IO.eprintln message
      return 1
    | .ok () => pure ()
    let sources {α : Type} (entries : List (String × ExampleBinding α)) : List (String × Lean.Json) :=
      entries.map fun (key, entry) => (key, Lean.Json.str entry.source)
    IO.println (Lean.Json.mkObj (sources families)).compress
    return 0
  runCli (runners basicExamples) [("fp32-basic", runFP32)] args (runners allFiles)

def exampleCli (args : List String) : IO UInt32 :=
  let a2 := FamilyA2.entries.map fun (name, source, entry) => (name, ExampleBinding.mk source entry)
  let b1 := FamilyB1.entries.map fun (name, source, entry) => (name, ExampleBinding.mk source entry)
  let c1 := FamilyC1.entries.map fun (name, source, entry) => (name, ExampleBinding.mk source entry)
  let c2 := FamilyC2.entries.map fun (name, source, entry) => (name, ExampleBinding.mk source entry)
  exampleCliWithFiles (Examples.tensorExamples ++ Examples.hyperExamples) args
    (Examples.FamilyA1.familyA1 ++ a2 ++ b1 ++ Examples.FamilyB2.familyB2 ++ c1 ++ c2)

-- Pin both actual CLI startup paths with a registry that must never execute.
private def invalidFileBinding : ExampleBinding FileEntry where
  source := "unused"
  entry := {
    inputs := [], outputs := [], carrier := "source-rounded"
    sourceRoundedProbe := some (.mk [] [] [
      .assign .real [] "bad" (.alg (.add .real .nil (.const 1) (.const 2)))])
    run := fun _ _ _ => .error "must not launch" }

/--
info: invalid: kernel outside source-rounded precision/operation fragment
---
info: 1
-/
#guard_msgs in
#eval runCli [] [] ["--help"] [("invalid", invalidFileBinding.entry)]

/--
info: invalid: kernel outside source-rounded precision/operation fragment
---
info: 1
-/
#guard_msgs in
#eval exampleCliWithFiles [("invalid", invalidFileBinding)] ["--example-sources"]

end VeriTile.Interp.Run

def main (args : List String) : IO UInt32 := exampleCli args
