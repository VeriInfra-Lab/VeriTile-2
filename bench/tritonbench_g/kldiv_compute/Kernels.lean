-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/kldiv_compute/Kernels.lean:1-58
-- Licence: MIT
-- Changes: patched against the pinned source; classify x/y pairs before specializing the original quotations
import VeriTile.Triton.DSL.CallSignature
import bench.tritonbench_g.kldiv_compute.Proofs.Support.Parameters

/-! All retained floating storage profiles share these two unchanged raw
Python bodies. Invocation metadata supplies dtypes; the existing support
classifier continues to distinguish unsupported native fp8-input pairs. -/
namespace VeriTile.Bench.Repairs.KldivCompute.KernelDSL
open VeriTile.Triton
open VeriTile.Bench.TritonBenchG.KldivCompute.TypedSource

def callSignature (xType yType outType : Storage) : CallSignature where
  pointers := [("x_ptr",match xType with | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16 | .fp64 => .fp64 | .f8e4 => .f8e4 | .f8e5 => .f8e5),
    ("y_ptr",match yType with | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16 | .fp64 => .fp64 | .f8e4 => .f8e4 | .f8e5 => .f8e5),
    ("output_ptr",match outType with | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16 | .fp64 => .fp64 | .f8e4 => .f8e4 | .f8e5 => .f8e5)]
  scalars := [("n_elements",.integer)]
  constexpr := ["BLOCK_SIZE"]

inductive Wide where
  | fp32 | fp16 | bf16 | fp64
  deriving DecidableEq

def Wide.storage : Wide → Storage
  | .fp32 => .fp32
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .fp64 => .fp64

inductive Narrow where
  | f8e4 | f8e5
  deriving DecidableEq

def Narrow.storage : Narrow → Storage
  | .f8e4 => .f8e4
  | .f8e5 => .f8e5

-- A pair with at least one non-FP8 operand. Output storage is independent.
inductive Inputs where
  | left (x : Wide) (y : Storage)
  | right (x : Narrow) (y : Wide)
  deriving DecidableEq

private def classify : Storage → Sum Wide Narrow
  | .fp32 => .inl .fp32
  | .fp16 => .inl .fp16
  | .bf16 => .inl .bf16
  | .fp64 => .inl .fp64
  | .f8e4 => .inr .f8e4
  | .f8e5 => .inr .f8e5

def inputs (x y : Storage) : Except String Inputs :=
  match classify x, classify y with
  | .inl a, _ => .ok (.left a y)
  | .inr a, .inl b => .ok (.right a b)
  | .inr _, .inr _ => .error "kldiv_compute: two FP8 inputs are unsupported for x * log(x / y)"

#guard (inputs .fp32 .f8e5).toOption == some (.left .fp32 .f8e5)
#guard (inputs .f8e4 .fp16).toOption == some (.right .f8e4 .fp16)
#guard [Storage.f8e4, .f8e5].all fun x => [Storage.f8e4, .f8e5].all fun y =>
  match inputs x y with
  | .error e => e == "kldiv_compute: two FP8 inputs are unsupported for x * log(x / y)"
  | _ => Bool.false

open Lean in
local macro "input_pair " pair:ident output:ident t:term : term => do
  let left : TSyntax `term := ⟨t.raw.setArg 1 (← `(callSignature x.storage y $output)).raw⟩
  let right : TSyntax `term := ⟨t.raw.setArg 1 (← `(callSignature x.storage y.storage $output)).raw⟩
  `(match $pair:ident with
    | Inputs.left x y => $left
    | Inputs.right x y => $right)

set_option maxHeartbeats 1000000 in
def originalForInputs (pair : Inputs) (outType : Storage) (x_ptr y_ptr output_ptr : RegionName)
    (N BLOCK_SIZE : Nat) : ComputeKernel :=
  input_pair pair outType with_triton_call (callSignature xType yType outType) call_args [n_elements := N] in
  triton {
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x * tl.log(x / y)
    tl.store(output_ptr + offsets, output, mask=mask)
  }

set_option maxHeartbeats 1000000 in
def commutedForInputs (pair : Inputs) (outType : Storage) (x_ptr y_ptr output_ptr : RegionName)
    (N BLOCK_SIZE : Nat) : ComputeKernel :=
  input_pair pair outType with_triton_call (callSignature xType yType outType) call_args [n_elements := N] in
  triton {
    pid = tl.program_id(axis=0)
    block_start = BLOCK_SIZE * pid
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x * tl.log(x / y)
    tl.store(output_ptr + offsets, output, mask=mask)
  }

def originalForKernel (x : Wide) (y out : Storage) := originalForInputs (.left x y) out
def commutedForKernel (x : Wide) (y out : Storage) := commutedForInputs (.left x y) out

def family (xType yType outType : Storage) (version : Bool) :
    Except String (RegionName → RegionName → RegionName → Nat → Nat → ComputeKernel) := do
  let pair ← inputs xType yType
  return if version then commutedForInputs pair outType else originalForInputs pair outType

def kernel (p : Parameters) : ComputeKernel :=
  originalForKernel .fp32 .fp32 .fp32 p.x p.y p.output p.n p.block

def commutedKernel (p : Parameters) : ComputeKernel :=
  commutedForKernel .fp32 .fp32 .fp32 p.x p.y p.output p.n p.block
end VeriTile.Bench.Repairs.KldivCompute.KernelDSL
