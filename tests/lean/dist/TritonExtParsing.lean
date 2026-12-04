import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
import VeriTile.Dist.Frontend.TritonDist.Segments

import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.Dist.TritonExtParsing
open VeriTile Triton

open VeriTile.Dist.Frontend.TritonExt

-- Opening the parent namespace must leave upstream tokens and identifiers unchanged.
run_cmd do
  let tokens := Lean.Parser.getTokenTable (← Lean.getEnv)
  for token in ["step=", "loop_unroll_factor=", "pass", "tl.range(", ".sum("] do
    if (tokens.find? token).isSome then
      throwError "adapter token leaked before opening its scope: {token}"

private def stepFn : StatementJitFunction := triton_function (x, step) constexpr_args [] {
  total = x + step
  return total
}
private def stepSignature : CallSignature where
  scalars := [("a", .fp32), ("b", .fp32)]
example : (with_triton_call stepSignature call_args [] jit_functions [h := stepFn] in triton {
  c = h(a, step=b)
} : ComputeKernel) = with_triton_call stepSignature call_args [] jit_functions [h := stepFn] in triton {
  c = h(a, b)
} := rfl

example : ComputeKernel := triton {
  step=1
  x = step + 1
}
example : ComputeKernel := triton {
  pass = 1
  x = pass + 1
}
private def pass : Nat := 1
example : pass = 1 := rfl

open VeriTile.Dist.Frontend.TritonExt.Range

-- M7: the K17 product adapter leaves an ordinary two-bound range intact.
open private lowerRange from VeriTile.Dist.Frontend.TritonExt.Range in
open Lean Elab Command Term VeriTile.Triton.DSL in
run_cmd liftTermElabM <| liftMacroM do
  let ordinary ← `(tritonStmt| for k in range(0, limit) { x = k })
  unless (← lowerRange ordinary.raw) == ordinary.raw do
    Macro.throwError "a non-product upper bound must retain the two-argument range"

def rangeTest : ComputeKernel := triton {
  for i in tl.range(1, 4, 1) {
    x = i + 1
  }
}

example : rangeTest = (triton {
  for i in range(1, 4, 1) {
    x = i + 1
  }
} : ComputeKernel) := rfl

private def profile : CallSignature where
  constexpr := ["N"]

def namedStep (N : Nat) : ComputeKernel :=
  with_triton_signature profile in triton {
    for i in tl.range(0, N, step=1, loop_unroll_factor=1):
      x = i + 1
  }

def pythonStep (N : Nat) : ComputeKernel :=
  with_triton_signature profile in triton {
    for i in range(0, N, 1):
      x = i + 1
  }

example (N : Nat) : namedStep N = pythonStep N := rfl

-- A single bound is the stop even when a separate named step is supplied.
example (N : Nat) : (with_triton_signature profile in triton {
  for i in tl.range(N, step=2):
    x = i
} : ComputeKernel) = with_triton_signature profile in triton {
  for i in range(0, N, 2):
    x = i
} := rfl

example (N : Nat) : (with_triton_signature profile in triton {
  for i in range(0, N, step=2):
    for j in range(1, N, step=3):
      x = i + j
} : ComputeKernel) = with_triton_signature profile in triton {
  for i in range(0, N, 2):
    for j in range(1, N, 3):
      x = i + j
} := rfl

-- Pinned range documentation says factors below two disable unrolling;
-- larger factors are also hints and leave the sequential program unchanged.
example : (triton {
  for i in tl.range(4, loop_unroll_factor=0) { x = i }
  for j in tl.range(4, loop_unroll_factor=4) { y = j }
} : ComputeKernel) = triton {
  for i in range(4) { x = i }
  for j in range(4) { y = j }
} := rfl

-- All positional arities, nesting, a runtime bound and a runtime stride use
-- precisely the existing range AST; no trip count is guessed by the adapter.
example : (triton {
  stop = tl.num_programs(0)
  stride = tl.program_id(0) + 1
  for i in tl.range(stop) {
    for j in tl.range(1, stop) {
      for k in tl.range(1, stop, stride) { x = i + j + k }
    }
  }
} : ComputeKernel) = triton {
  stop = tl.num_programs(0)
  stride = tl.program_id(0) + 1
  for i in range(stop) {
    for j in range(1, stop) {
      for k in range(1, stop, stride) { x = i + j + k }
    }
  }
} := rfl

-- The target also uses the Python range spelling with a named step. Both
-- keyword orders and the call-binding entrypoint preserve constexpr lowering.
example (N : Nat) : (with_triton_call profile call_args [] in triton {
  for i in tl.range(0, N, loop_unroll_factor=1, step=1):
    for j in range(0, N, step=1):
      x = i + j
} : ComputeKernel) = with_triton_call profile call_args [] in triton {
  for i in range(0, N, 1):
    for j in range(0, N, 1):
      x = i + j
} := rfl

example (N : Nat) : (with_triton_signature profile in triton {
  for i in tl.range(tl.cast(0, tl.int64), tl.cast(N, tl.int64), tl.cast(1, tl.int64)):
    x = i
} : ComputeKernel) = with_triton_signature profile in triton {
  for i in range(tl.cast(0, tl.int64), tl.cast(N, tl.int64), tl.cast(1, tl.int64)):
    x = i
} := rfl

/-- error: duplicate tl.range step -/
#guard_msgs in
example : ComputeKernel := triton {
  for i in tl.range(0, 4, step=1, step=2) { x = i }
}

/-- error: duplicate tl.range loop_unroll_factor -/
#guard_msgs in
example : ComputeKernel := triton {
  for i in tl.range(4, loop_unroll_factor=1, loop_unroll_factor=1) { x = i }
}

/-- error: positional tl.range bound after keyword -/
#guard_msgs in
example : ComputeKernel := triton {
  for i in tl.range(0, step=1, 4) { x = i }
}

/-- error: tl.range requires one to three bounds and at most one step -/
#guard_msgs in
example : ComputeKernel := triton {
  for i in tl.range(0, 4, 1, step=1) { x = i }
}

-- Capture parser errors inside elaboration so #guard_msgs can check them;
-- putting unparseable syntax directly after #guard_msgs aborts command parsing.
private def parseBody (body : String) : Lean.Elab.Command.CommandElabM Unit := do
  match Lean.Parser.runParserCategory (← Lean.getEnv) `term ("triton { " ++ body ++ " }") with
  | .ok _ => pure ()
  | .error message => throwError "{message}"

/-- error: <input>:1:40: expected ')' -/
#guard_msgs in
run_cmd parseBody "for i in tl.range(4, num_stages=2) { x = i }"

/-- error: <input>:1:45: expected ')' -/
#guard_msgs in
run_cmd parseBody "for i in tl.range(4, warp_specialize=True) { x = i }"

/-- error: <input>:1:34: expected ')' -/
#guard_msgs in
run_cmd parseBody "for i in tl.range(4, arg2=8) { x = i }"

/-- error: <input>:1:55: expected ')' -/
#guard_msgs in
run_cmd parseBody "for i in tl.range(4, disallow_acc_multi_buffer=True) { x = i }"

/-- error: <input>:1:37: expected ')' -/
#guard_msgs in
run_cmd parseBody "for i in tl.range(4, flatten=True) { x = i }"

/-- error: <input>:1:42: expected ')' -/
#guard_msgs in
run_cmd parseBody "for i in tl.range(4, disable_licm=True) { x = i }"

/-- error: <input>:1:9: expected '}' -/
#guard_msgs in
run_cmd parseBody "break"

/-- error: <input>:1:9: expected '}' -/
#guard_msgs in
run_cmd parseBody "continue"

example : (triton {
  pass
  for i in tl.range(4) { pass }
} : ComputeKernel) = triton { for i in range(4) { } } := rfl

-- Unsupported constructs must fail during parsing, even with the scope open.
private def rejectBody (body : String) : Lean.Elab.Command.CommandElabM Unit := do
  match Lean.Parser.runParserCategory (← Lean.getEnv) `term ("triton { " ++ body ++ " }") with
  | .error _ => throwError "unsupported syntax (parse failure)"
  | .ok _ => pure ()

/-- error: unsupported syntax (parse failure) -/
#guard_msgs in
run_cmd rejectBody "x = v.sum(axis=0)"

-- The free-function sum remains the upstream operation.
example : ComputeKernel := triton {
  v = tl.full([4], 1.0)
  x = tl.sum(v, axis=0)
}

-- Distributed SIMT-region semantics are tracked by #79 (the #78 subset);
-- the current main has no such lowering, so preserve rejection at both entries.
/-- error: unsupported syntax (parse failure) -/
#guard_msgs in
run_cmd rejectBody "with dl.simt_exec_region() as (thread_idx, block_size) { x = 1 }"

/-- error: unsupported compound statement in Triton body -/
#guard_msgs in
example : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  with dl.simt_exec_region() as (thread_idx, block_size):
    x = 1
}

example (N : Nat) : (with_triton_signature profile in triton {
  i = 0
  while i < N:
    pass
    i += 1
} : ComputeKernel) = with_triton_signature profile in triton {
  i = 0
  while i < N:
    i += 1
} := rfl

-- Non-affine polling control still needs the separately tracked Dist control
-- representation; accepting pass must not turn such a loop into a no-op.
/-- error: affine while requires a scalar counter < unchanged bound -/
#guard_msgs in
example : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  while 1 != 0:
    pass
}

-- The conditional census rows already use existing annotation/augmentation
-- forms. Exercise them with a new spelling so the adapter cannot discard them.
example (N : Nat) : (with_triton_signature profile in triton {
  count: tl.constexpr = N
  x = 4
  for i in tl.range(count):
    x += 2
    x -= 1
} : ComputeKernel) = with_triton_signature profile in triton {
  count: tl.constexpr = N
  x = 4
  for i in range(count):
    x += 2
    x -= 1
} := rfl

-- Procedure validation sees the same ordinary range binder; instantiation and
-- calls still use the existing ABI, scope and immutable-parameter checks.
def rangeProcedure : SourceProcedure :=
  with_triton_params (N) constexpr_args [N] in triton {
    for i in tl.range(N, step=2, loop_unroll_factor=1):
      x = i
  }

def explicitRangeProcedure : SourceProcedure :=
  triton_source_procedure (N) constexpr_args [N] fp32_constants [] {
    for i in tl.range(N, step=2, loop_unroll_factor=1):
      x = i
  }

def baselineProcedure : SourceProcedure :=
  with_triton_params (N) constexpr_args [N] in triton {
    for i in range(0, N, 2):
      x = i
  }

example (N : Nat) :
    (instantiate_source_procedure rangeProcedure signature profile procedure_args [N := N] : ComputeKernel) =
    instantiate_source_procedure baselineProcedure signature profile procedure_args [N := N] := rfl

example (N : Nat) :
    (instantiate_source_procedure explicitRangeProcedure signature profile procedure_args [N := N] : ComputeKernel) =
    instantiate_source_procedure baselineProcedure signature profile procedure_args [N := N] := rfl

example (N : Nat) :
    (with_triton_call profile call_args [] source_procedures [helper := rangeProcedure] in triton {
      helper(N)
    } : ComputeKernel) =
    with_triton_call profile call_args [] source_procedures [helper := baselineProcedure] in triton {
      helper(N)
    } := rfl

/-- error: procedure loop cannot rebind a parameter -/
#guard_msgs in
example : SourceProcedure := with_triton_params (N) constexpr_args [N] in triton {
  for N in tl.range(4):
    x = N
}

/-- error: source constexpr parameters remain immutable -/
#guard_msgs in
example : SourceProcedure :=
  triton_source_procedure (N) constexpr_args [N] fp32_constants [] {
    for i in tl.range(N):
      N = i
  }

section ProductLoop
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor

private def runtimeDims : CallSignature := {
  scalars := [("K", .integer), ("M", .integer)]
  constexpr := ["BLOCK_SIZE_K", "BLOCK_SIZE_M", "NUM_SMS"] }

/-- The K19 trip count is computed from the runtime shape before entering the loop. -/
private def sourceLoop (BLOCK_SIZE_K BLOCK_SIZE_M NUM_SMS : Nat) : Body :=
  with_triton_signature runtimeDims in triton {
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    tiles_per_SM = tl.cdiv(M, BLOCK_SIZE_M) // NUM_SMS
    for i in range(0, k_tiles * tiles_per_SM):
      rank = dl.rank()
  }

private def oneArgument (BLOCK_SIZE_K BLOCK_SIZE_M NUM_SMS : Nat) : Body :=
  with_triton_signature runtimeDims in triton {
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    tiles_per_SM = tl.cdiv(M, BLOCK_SIZE_M) // NUM_SMS
    for i in range(k_tiles * tiles_per_SM):
      rank = dl.rank()
  }

example (bk bm sms : Nat) : sourceLoop bk bm sms = oneArgument bk bm sms := rfl

example (bk bm sms : Nat) : (sourceLoop bk bm sms).nodes.any (fun
    | .loop _ (.intRange ..) _ => Bool.true
    | _ => Bool.false) = Bool.true := rfl

private def conditionalCount (BLOCK_SIZE_K BLOCK_SIZE_M NUM_SMS : Nat) : Body :=
  with_triton_signature runtimeDims in triton {
    rank = dl.rank()
    start_pid = tl.program_id(axis=0)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = tl.cdiv(M, BLOCK_SIZE_M) * k_tiles
    tiles_per_SM = num_tiles // NUM_SMS
    if start_pid < num_tiles % NUM_SMS:
      tiles_per_SM += 1
    for i in range(0, k_tiles * tiles_per_SM):
      r = dl.rank()
  }

private def explicitCount (BLOCK_SIZE_K BLOCK_SIZE_M NUM_SMS : Nat) : Body :=
  with_triton_signature runtimeDims in triton {
    rank = dl.rank()
    start_pid = tl.program_id(axis=0)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = tl.cdiv(M, BLOCK_SIZE_M) * k_tiles
    tiles_per_SM = num_tiles // NUM_SMS
    if start_pid < num_tiles % NUM_SMS:
      tiles_per_SM = tiles_per_SM + $((1 : Int))
    for i in range(0, k_tiles * tiles_per_SM):
      r = dl.rank()
  }

/-- The conditional source update preserves the signed quotient used by range. -/
theorem conditionalCount_signed (bk bm sms : Nat) :
    conditionalCount bk bm sms = explicitCount bk bm sms := rfl

#axiomsClean conditionalCount_signed

/-- error: nat expression identifier `left`: dtype mismatch -/
#guard_msgs in
example (BLOCK_SIZE_K BLOCK_SIZE_M NUM_SMS : Nat) : Body := with_triton_signature runtimeDims in triton {
  left = tl.cast(K, tl.float32)
  right = tl.cast(M, tl.float32)
  for i in range(0, left * right):
    rank = dl.rank()
}

example : (with_triton_signature ({} : CallSignature) in triton {
  a = tl.zeros([2, 3], dtype=tl.float32)
  b = tl.zeros([4, 3], dtype=tl.float32)
  acc = tl.zeros([2, 4], dtype=tl.float32)
  product = tl.dot(a, b.T, acc)
} : ComputeKernel) = with_triton_signature ({} : CallSignature) in triton {
  a = tl.zeros([2, 3], dtype=tl.float32)
  b = tl.zeros([4, 3], dtype=tl.float32)
  acc = tl.zeros([2, 4], dtype=tl.float32)
  product = tl.dot(a, tl.permute(b, [1, 0]), acc)
} := rfl

/-- error: tl.permute: permutation length 2 does not match rank 3 -/
#guard_msgs in
example : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  b = tl.zeros([2, 2, 3], dtype=tl.float32)
  t = b.T
}

/-- error: tl.permute: permutation length 2 does not match rank 3 -/
#guard_msgs in
example : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  acc = tl.zeros([2,2,3], dtype=tl.float32)
  acc = tl.permute(acc, (0,2))
}
private def fp16Port : CallSignature := {pointers := [("c_ptr", .fp16)]}
private def bf16Port : CallSignature := {pointers := [("c_ptr", .bf16)]}

private def storedType (c_ptr : RegionName) : Body := with_triton_signature fp16Port in triton {
  dtype = c_ptr.dtype.element_ty
  a = tl.zeros([2], dtype=tl.float32)
  c = a.to(dtype)
  who = dl.rank()
}

private def fp16Cast (c_ptr : RegionName) : Body := with_triton_signature fp16Port in triton {
  a = tl.zeros([2], dtype=tl.float32)
  c = tl.cast(a, tl.float16)
  who = dl.rank()
}

example (c_ptr : RegionName) : storedType c_ptr = fp16Cast c_ptr := rfl

private def calledType (c_ptr : RegionName) : ComputeKernel :=
  with_triton_call bf16Port call_args [] in triton {
    dtype = c_ptr.dtype.element_ty
    a = tl.zeros([2], dtype=tl.float32)
    c = a.to(dtype)
  }
private def bf16Cast (c_ptr : RegionName) : ComputeKernel :=
  with_triton_call bf16Port call_args [] in triton {
    a = tl.zeros([2], dtype=tl.float32)
    c = tl.cast(a, tl.bfloat16)
  }
example (c_ptr : RegionName) : calledType c_ptr = bf16Cast c_ptr := rfl

/-- error: element dtype requires a pointer from the call signature -/
#guard_msgs in
example (c_ptr : RegionName) : Body := with_triton_signature fp16Port in triton {
  dtype = absent.dtype.element_ty
  who = dl.rank()
}

/-- error: pointer element dtype alias may only be used as a tensor cast target -/
#guard_msgs in
example (c_ptr : RegionName) : Body := with_triton_signature fp16Port in triton {
  dtype = c_ptr.dtype.element_ty
  number = dtype + 1
  who = dl.rank()
}

/-- error: pointer element dtype alias cannot be rebound -/
#guard_msgs in
example (c_ptr : RegionName) : Body := with_triton_signature fp16Port in triton {
  dtype = c_ptr.dtype.element_ty
  dtype = 2
  who = dl.rank()
}

end ProductLoop

end VeriTile.Tests.Dist.TritonExtParsing

namespace VeriTile.Tests.Dist.K19Tuple
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
private def sig : CallSignature where
  scalars := [("count", .integer)]
private def epilogue : Body := with_triton_signature sig in triton {
  who = dl.rank()
  a = tl.zeros((2, 4), dtype=tl.float32)
  for _ in range(0, count * count):
      if count == 1:
          acc = tl.reshape(a, (2, 2, 2))
          pair = tl.permute(acc, (0, 2, 1))
          lo, hi = tl.split(pair)
}
private def sides : Body := with_triton_signature sig in triton {
  who = dl.rank()
  a = tl.zeros((2, 4), dtype=tl.float32)
  for _ in range(count * count):
      if count == 1:
          acc = tl.reshape(a, [2, 2, 2])
          pair = tl.permute(acc, [0, 2, 1])
          __veritile_split_operand_0 = pair
          lo = tl.split(__veritile_split_operand_0, 0)
          hi = tl.split(__veritile_split_operand_0, 1)
}
theorem equalEpilogue : epilogue = sides := rfl
#axiomsClean equalEpilogue

/-- error: tl.reshape: literal element-count mismatch (8 input elements vs 12 output elements) -/
#guard_msgs in
example : Body := with_triton_signature sig in triton {
  who = dl.rank()
  a = tl.zeros((2, 4), dtype=tl.float32)
  for _ in range(0, count * count):
      acc = tl.reshape(a, (2, 2, 3))
}
end VeriTile.Tests.Dist.K19Tuple

namespace VeriTile.Tests.Dist.K19EpilogueWidth
open VeriTile VeriTile.Triton
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor

private def sig : CallSignature where
  pointers := [("dst", .fp32)]
  constexpr := ["SUB"]
private def ep (dst : RegionName) (SUB : Bool) : ComputeKernel :=
  with_triton_signature sig in triton {
    d = tl.make_tensor_descriptor(dst, shape=[8, 8], strides=[8, 1], block_shape=[2, 4 if not SUB else 2])
    if SUB:
        v = tl.zeros((2, 2), dtype=tl.float32)
        d.store([0, 0], v)
        d.store([0, 2], v)
    else:
        v = tl.zeros((2, 4), dtype=tl.float32)
        d.store([0, 0], v)
  }
private def halves (dst : RegionName) : ComputeKernel :=
  with_triton_signature ({pointers := [("dst", .fp32)]} : CallSignature) in triton {
    d = tl.make_tensor_descriptor(dst, shape=[8, 8], strides=[8, 1], block_shape=[2, 2])
    v = tl.zeros((2, 2), dtype=tl.float32)
    d.store([0, 0], v)
    d.store([0, 2], v)
  }
private def wholeStore (dst : RegionName) : ComputeKernel :=
  with_triton_signature ({pointers := [("dst", .fp32)]} : CallSignature) in triton {
    d = tl.make_tensor_descriptor(dst, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
    v = tl.zeros((2, 4), dtype=tl.float32)
    d.store([0, 0], v)
  }
/-- Half width selects two stores on adjacent tiles. -/
theorem halfWidth (dst : RegionName) : ep dst Bool.true = halves dst := rfl
/-- Full width selects the single store issued by the pinned caller. -/
theorem fullWidth (dst : RegionName) : ep dst Bool.false = wholeStore dst := rfl

#axiomsClean halfWidth
#axiomsClean fullWidth

/-- error: tl.store value: incompatible shapes -/
#guard_msgs in
example (dst : RegionName) (SUB : Bool) : ComputeKernel := with_triton_signature sig in triton {
  d = tl.make_tensor_descriptor(dst, shape=[8, 8], strides=[8, 1], block_shape=[2, 4 if not SUB else 2])
  if SUB:
      v = tl.zeros((2, 4), dtype=tl.float32)
      d.store([0, 0], v)
  else:
      v = tl.zeros((2, 4), dtype=tl.float32)
      d.store([0, 0], v)
}
end VeriTile.Tests.Dist.K19EpilogueWidth

namespace VeriTile.Tests.Dist.K19RankLimit
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
private def source : Body := triton {
    worlds = dl.num_ranks()
    last = worlds - 1
}
private def reference : Body := triton {
    worlds = dl.num_ranks()
    last = tl.cast(tl.cast(worlds, tl.int32) - $((1 : Int)), tl.int32)
}
theorem signedLimit : source = reference := rfl
private def args (world : Nat) : LaunchArgs where
  agent := .cta ⟨0,[0]⟩
  numRanks := world
  symmetric _ := Bool.true
  wholeCta := Bool.true
  waitReading := .eq
  order _ _ := Equiv.refl _
private noncomputable def count (world : Nat) : Option Int := do
  let prepared ← source.start.prepare (args world) default
  let value ← prepared.evaluated.state.regs .int [] "last"
  return value.data ()
set_option maxRecDepth 8000 in
theorem three : count 3 = some 2 := by rfl'
set_option maxRecDepth 8000 in
theorem emptyWorld : count 0 = none := by rfl'
#axiomsClean signedLimit
#axiomsClean three
#axiomsClean emptyWorld
end VeriTile.Tests.Dist.K19RankLimit
