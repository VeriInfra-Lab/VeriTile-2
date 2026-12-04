/-
Descriptor call sites from Triton-distributed 7908e4ea9010bb2238f9f05b28c904fd4b71c60a:
- tutorials/07-overlapping-allgather-gemm.py:107–128,190–206
- tutorials/08-overlapping-gemm-reduce-scatter.py:167–188,241–257
- python/triton_dist/kernels/nvidia/allgather_gemm.py:220–241,289–304
- python/triton_dist/kernels/nvidia/gemm_reduce_scatter.py:262–270,302–318
https://github.com/ByteDance-Seed/Triton-distributed/tree/7908e4ea9010bb2238f9f05b28c904fd4b71c60a
Read 2026-11-13. Constructors, a/b loads and c stores are verbatim; host dimensions
and synthetic c loads supply intermediate values outside the distributed kernel.
-/
import VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.Float.ProgramIO
import VeriTile.Meta.StatementAudit

-- Importing the adapter must not activate its descriptor or identifier-led rules.
open Lean Elab Command in
run_cmd do
  for token in ["tl.make_tensor_descriptor(", "tl.load_tensor_descriptor(", "tl.store_tensor_descriptor("] do
    if (Parser.getTokenTable (← getEnv)).find? token |>.isSome then
      throwError "descriptor token unexpectedly active without open: {token}"
  for source in [
    "triton { d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2,4]) }",
    "triton { v = d.load([0,0]) }", "triton { d.store([0,0],v) }"] do
    match Parser.runParserCategory (← getEnv) `term source with
    | .ok _ => throwError "descriptor syntax unexpectedly active without open: {source}"
    | .error _ => pure ()

namespace VeriTile.Tests.Dist.TensorDescriptorSource
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor

open Lean Elab Command in
run_cmd do
  for token in ["tl.load_tensor_descriptor(", "tl.store_tensor_descriptor("] do
    if (Parser.getTokenTable (← getEnv)).find? token |>.isSome then
      throwError "unused descriptor function has a token rule: {token}"
open VeriTile Triton

private def signature : CallSignature where
  pointers := [("a_ptr", .fp32), ("b_ptr", .fp32), ("c_ptr", .fp32)]
  scalars := []
  constexpr := ["M", "N", "K", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"]

def tutorialCalls (a_ptr b_ptr c_ptr : RegionName) (EPILOGUE_SUBTILE : Bool) : ComputeKernel :=
  let M := 8
  let N := 8
  let K := 8
  let BLOCK_SIZE_M := 2
  let BLOCK_SIZE_N := 4
  let BLOCK_SIZE_K := 4
  with_triton_signature signature in triton {
    a_desc = tl.make_tensor_descriptor(
        a_ptr,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr,
        shape=[N, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
    )
    c_desc = tl.make_tensor_descriptor(
        c_ptr,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[
            BLOCK_SIZE_M,
            BLOCK_SIZE_N if not EPILOGUE_SUBTILE else BLOCK_SIZE_N // 2,
        ],
    )
    offs_am = tl.program_id(0) * BLOCK_SIZE_M
    offs_bn = tl.program_id(1) * BLOCK_SIZE_N
    offs_k = tl.program_id(2) * BLOCK_SIZE_K
    a = a_desc.load([offs_am, offs_k])
    b = b_desc.load([offs_bn, offs_k])
    c0 = c_desc.load([offs_am, offs_bn])
    c1 = c_desc.load([offs_am, offs_bn])
    c = c_desc.load([offs_am, offs_bn])
    c_desc.store([offs_am, offs_bn], c0)
    c_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], c1)
    c_desc.store([offs_am, offs_bn], c)
  }

private def conditionalBlock (x : RegionName) (FLAG : Bool) : ComputeKernel :=
  with_triton_signature ({ pointers := [("x", .fp32)] } : CallSignature) in triton {
    d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4 if not FLAG else 2])
    v = d.load([0, 0])
  }

example (x : RegionName) : conditionalBlock x Bool.false =
    with_triton_signature ({ pointers := [("x", .fp32)] } : CallSignature) in triton {
      d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
      v = d.load([0, 0])
    } := rfl

example (x : RegionName) : conditionalBlock x Bool.true =
    with_triton_signature ({ pointers := [("x", .fp32)] } : CallSignature) in triton {
      d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 2])
      v = d.load([0, 0])
    } := rfl

/-- The descriptor methods preserve the corresponding block-pointer program. -/
def methods (x : Region .fp32) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
  row = tl.program_id(0) * 2
  v = d.load([row, 4])
  d.store([row, 0], v)
}

def blockPointers (x : Region .fp32) : ComputeKernel := triton {
  d = tl.make_block_ptr(base=x, shape=(8, 8), strides=(8, 1), offsets=(0, 0), block_shape=(2, 4))
  row = tl.program_id(0) * 2
  v = tl.load(tl.advance(d, [row, 4]), boundary_check=([0, 1] : List Nat), padding_option="zero")
  tl.store(tl.advance(d, [row, 0]), v, boundary_check=([0, 1] : List Nat))
}

-- Worked case: every statement, port, dtype and boundary check agrees. Thus the
-- descriptor load is the corresponding tl.load, not just a matching output.
example (x : Region .fp32) : methods x = blockPointers x := rfl

-- A wrong offset is a different program, even when tile shapes agree.
def wrongOffset (x : Region .fp32) : ComputeKernel := triton {
  d = tl.make_block_ptr(base=x, shape=(8, 8), strides=(8, 1), offsets=(0, 0), block_shape=(2, 4))
  row = tl.program_id(0) * 2
  v = tl.load(tl.advance(d, [row, 0]), boundary_check=([0, 1] : List Nat), padding_option="zero")
  tl.store(tl.advance(d, [row, 0]), v, boundary_check=([0, 1] : List Nat))
}
example (x : Region .fp32) : methods x ≠ wrongOffset x := by
  intro h
  cases h

/-- error: <input>:2:81: expected ')' -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4], padding_option="zero")
}

/-- error: tensor descriptor: shape, strides and block_shape must have the same rank (2–5) -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8], block_shape=[2, 4])
}

/-- error: tensor descriptor: one offset is required per dimension -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
  v = d.load([0])
}

/-- error: tensor descriptor: receiver must have a make_tensor_descriptor binding -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := triton {
  v = x.load([0, 0])
}

/-- error: tensor descriptor: descriptor names cannot be rebound to other values -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
  d = tl.make_block_ptr(base=x, shape=(8, 8, 8), strides=(64, 8, 1), offsets=(0, 0, 0), block_shape=(2, 2, 2))
  v = d.load([0, 0])
}

private def loopSignature : CallSignature where
  pointers := [("x", .fp32)]
  scalars := []
  constexpr := ["M", "N", "BM", "BN"]

def descriptorLoop (x : RegionName) (M N BM BN : Nat) : ComputeKernel :=
  with_triton_signature loopSignature in triton {
    d = tl.make_tensor_descriptor(x, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    for row in range(0, M, BM) {
      v = d.load([row, 0])
      d.store([row, 0], v)
    }
  }

def pointerLoop (x : RegionName) (M N BM BN : Nat) : ComputeKernel :=
  with_triton_signature loopSignature in triton {
    d = tl.make_block_ptr(base=x, shape=(M, N), strides=(N, 1), offsets=(0, 0), block_shape=(BM, BN))
    for row in range(0, M, BM) {
      v = tl.load(tl.advance(d, (row, 0)), boundary_check=([0, 1] : List Nat), padding_option="zero")
      tl.store(tl.advance(d, (row, 0)), v, boundary_check=([0, 1] : List Nat))
    }
  }

-- Early lowering preserves signature validation, store conversion and loop specialization.
example (x : RegionName) (M N BM BN : Nat) :
    descriptorLoop x M N BM BN = pointerLoop x M N BM BN := rfl

/-- error: pointer parameter x is missing from the call signature -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
  v = d.load([0, 0])
}

-- The method spelling also preserves signature-aware call-argument lowering.
def descriptorCall (x : RegionName) : ComputeKernel :=
  with_triton_call ({pointers := [("x", .fp32)]} : CallSignature) call_args [] in triton {
    d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
    v = d.load([0, 0])
    d.store([0, 0], v)
  }

def pointerCall (x : RegionName) : ComputeKernel :=
  with_triton_call ({pointers := [("x", .fp32)]} : CallSignature) call_args [] in triton {
    d = tl.make_block_ptr(base=x, shape=(8, 8), strides=(8, 1), offsets=(0, 0), block_shape=(2, 4))
    v = tl.load(tl.advance(d, (0, 0)), boundary_check=([0, 1] : List Nat), padding_option="zero")
    tl.store(tl.advance(d, (0, 0)), v, boundary_check=([0, 1] : List Nat))
  }
example (x : RegionName) : descriptorCall x = pointerCall x := rfl

-- Triton v3.5.1 core.py:2247 supports ranks 2–5; exercise the upper bound.
example (x : Region .fp32) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8, 8, 8, 8], strides=[4096, 512, 64, 8, 1], block_shape=[2, 2, 2, 2, 4])
  v = d.load([0, 0, 0, 0, 0])
  d.store([0, 0, 0, 0, 0], v)
}

/-- error: tensor descriptor: shape, strides and block_shape must have the same rank (2–5) -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8], strides=[1], block_shape=[4])
}

/-- error: tensor descriptor: a name cannot change rank -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
  d = tl.make_tensor_descriptor(x, shape=[8, 8, 8], strides=[64, 8, 1], block_shape=[2, 2, 4])
}

def rebound (x y : Region .fp32) : ComputeKernel := triton {
  d = tl.make_tensor_descriptor(x, shape=[8, 8], strides=[8, 1], block_shape=[2, 4])
  d = tl.make_tensor_descriptor(y, shape=[16, 16], strides=[16, 1], block_shape=[2, 4])
  v = d.load([0, 4])
}
def reboundPointer (x y : Region .fp32) : ComputeKernel := triton {
  d = tl.make_block_ptr(base=x, shape=(8, 8), strides=(8, 1), offsets=(0, 0), block_shape=(2, 4))
  d = tl.make_block_ptr(base=y, shape=(16, 16), strides=(16, 1), offsets=(0, 0), block_shape=(2, 4))
  v = tl.load(tl.advance(d, (0, 4)), boundary_check=([0, 1] : List Nat), padding_option="zero")
}
example (x y : Region .fp32) : rebound x y = reboundPointer x y := rfl

-- Existing list-argument builtins and the admitted scalar source helper still parse.
example (word : Nat) : ComputeKernel := triton {
  zeros = tl.zeros([4])
  filled = tl.full([4], 1)
  tl.source_helper uint_to_uniform_float = tl.uint_to_uniform_float
  word_arg = $((word : Nat))
  tl.source_integer word_arg = tl.uint32
  uniform = uint_to_uniform_float(word_arg)
}

-- Source procedures retain the destination ABI's implicit FP16 store conversion.
def descriptorProcedure : SourceProcedure :=
  with_triton_params (x_ptr,y_ptr) constexpr_args [] in triton {
    d = tl.make_tensor_descriptor(x_ptr, shape=[4,4], strides=[4,1], block_shape=[2,4])
    v = d.load([0,0])
    out = tl.make_tensor_descriptor(y_ptr, shape=[4,4], strides=[4,1], block_shape=[2,4])
    out.store([0,0],v)
  }
def legacyDescriptorProcedure : SourceProcedure :=
  triton_source_procedure (x_ptr,y_ptr) constexpr_args [] fp32_constants [] {
    d = tl.make_tensor_descriptor(x_ptr, shape=[4,4], strides=[4,1], block_shape=[2,4])
    v = d.load([0,0])
    out = tl.make_tensor_descriptor(y_ptr, shape=[4,4], strides=[4,1], block_shape=[2,4])
    out.store([0,0],v)
  }
def pointerProcedure : SourceProcedure :=
  triton_source_procedure (x_ptr,y_ptr) constexpr_args [] fp32_constants [] {
    d = tl.make_block_ptr(base=x_ptr, shape=(4,4), strides=(4,1), offsets=(0,0), block_shape=(2,4))
    v = tl.load(tl.advance(d,(0,0)), boundary_check=[0,1], padding_option="zero")
    out = tl.make_block_ptr(base=y_ptr, shape=(4,4), strides=(4,1), offsets=(0,0), block_shape=(2,4))
    tl.store(tl.advance(out,(0,0)),v,boundary_check=[0,1])
  }
private def procedureSignature : CallSignature where
  pointers := [("x_ptr",.fp32),("y_ptr",.fp16)]
def procedureInstance (x_ptr y_ptr : RegionName) : ComputeKernel :=
  instantiate_source_procedure descriptorProcedure signature procedureSignature
    procedure_args [x_ptr := x_ptr,y_ptr := y_ptr]
def pointerInstance (x_ptr y_ptr : RegionName) : ComputeKernel :=
  instantiate_source_procedure pointerProcedure signature procedureSignature
    procedure_args [x_ptr := x_ptr,y_ptr := y_ptr]
example (x y : RegionName) : procedureInstance x y = pointerInstance x y := rfl
def legacyProcedureInstance (x_ptr y_ptr : RegionName) : ComputeKernel :=
  instantiate_source_procedure legacyDescriptorProcedure signature procedureSignature
    procedure_args [x_ptr := x_ptr,y_ptr := y_ptr]
example (x y : RegionName) : legacyProcedureInstance x y = pointerInstance x y := rfl

/-- error: procedure ABI must cover exactly its original parameters and constexprs -/
#guard_msgs in
example (x_ptr y_ptr : RegionName) : ComputeKernel :=
  instantiate_source_procedure descriptorProcedure
    signature ({pointers := [("x_ptr",.fp32)]} : CallSignature)
    procedure_args [x_ptr := x_ptr,y_ptr := y_ptr]

def procedureCaller (x_ptr y_ptr : RegionName) : ComputeKernel :=
  with_triton_call procedureSignature call_args [] source_procedures [helper := descriptorProcedure] in triton {
    helper(x_ptr=x_ptr,y_ptr=y_ptr)
  }
def pointerCaller (x_ptr y_ptr : RegionName) : ComputeKernel :=
  with_triton_call procedureSignature call_args [] source_procedures [helper := pointerProcedure] in triton {
    helper(x_ptr=x_ptr,y_ptr=y_ptr)
  }
example (x y : RegionName) : procedureCaller x y = pointerCaller x y := rfl

-- #449: stored procedures reject generated conditional dimensions; they must
-- not silently accept a descriptor whose dtype/shape specialization is missing.
/-- error: Lean expressions cannot occur in a source procedure -/
#guard_msgs in
example : SourceProcedure :=
  with_triton_params (x, FLAG) constexpr_args [FLAG] in triton {
    d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2, 8 if not FLAG else 4])
    v = d.load([0,0])
  }

-- Unused names have no descriptor syntax rule, even with this scope open.
/-- error: <input>:2:33: expected tritonExpr -/
#guard_msgs in
example (d : RegionName) : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  v = tl.load_tensor_descriptor(d, [0, 0])
}

/-- error: <input>:2:30: expected tritonExpr -/
#guard_msgs in
example (d : RegionName) : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  tl.store_tensor_descriptor(d, [0, 0], v)
}

/-- error: random source helper requires an explicit tl.source_helper binding -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  d = tl.tensor_descriptor(x)
}

-- Tutorial 07:186 / allgather_gemm.py:279 at the pinned revision; #79 owns dl.consume_token.
/-- error: tensor descriptor: descriptor names cannot be rebound to other values -/
#guard_msgs in
example (x : RegionName) : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  a_desc = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2,4])
  a_desc = dl.consume_token(a_desc, token)
}

section Distributed
open VeriTile.Dist.Frontend.TritonDist

private def ports : CallSignature := {pointers := [("x", .fp16), ("ready", .i64)]}

/-- K17's original token guards the descriptor subsequently used for the load. -/
def tokenDescriptor (x ready : RegionName) : Body := with_triton_signature ports in triton {
  d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2,4])
  token = dl.wait(ready, 1, "gpu", "acquire", waitValue=1)
  d = dl.consume_token(d, token)
  v = d.load([0,0])
}

example (x ready : RegionName) :
    ((tokenDescriptor x ready).nodes.filterMap fun
       | .site s => some s.waitSource
       | _ => none) = [none, some 0] := rfl

private def loopPorts : CallSignature := {ports with scalars := [("count", .integer)]}

/-- The guarded source rebind keeps the block pointer and its wait dependency. -/
private def nested (x ready : RegionName) : Body := with_triton_signature loopPorts in triton {
  d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2,4])
  for i in range(0, count, 1):
      token = dl.wait(ready, 1, "gpu", "acquire", waitValue=1)
      if i == 0:
          d = dl.consume_token(d, token)
      v = d.load([0,0])
}
private def summarize (ns : List Node) :=
  ns.filterMap fun | .site s => some (s.id, s.waitSource, s.dest.map (·.dtype)) | _ => none
private def loopBody (ns : List Node) := ns.flatMap fun | .loop _ _ body => body | _ => []
private def thenBody (ns : List Node) := ns.flatMap fun | .branch _ yes _ => yes | _ => []
theorem guardedDescriptorWait (x ready : RegionName) :
    let ns := loopBody (nested x ready).nodes
    summarize ns = [(0, none, some .nat)] ∧
      summarize (thenBody ns) = [(1, some 0, some .blockPtr)] := ⟨rfl, rfl⟩

#axiomsClean guardedDescriptorWait

/-- error: dl.consume_token: expected a token bound by an earlier dl.wait in this agent -/
#guard_msgs in
example (x ready : RegionName) : Body := with_triton_signature ports in triton {
  d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2,4])
  d = dl.consume_token(d, missing)
}

/-- error: tensor descriptor: descriptor names cannot be rebound to other values -/
#guard_msgs in
example (x ready : RegionName) : Body := with_triton_signature ports in triton {
  d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[8,1], block_shape=[2,4])
  token = dl.wait(ready, 1, "gpu", "acquire", waitValue=1)
  d = dl.consume_token(x, token)
}

/-- error: tensor descriptor: shape, strides and block_shape must have the same rank (2–5) -/
#guard_msgs in
example (x ready : RegionName) : Body := with_triton_signature ports in triton {
  d = tl.make_tensor_descriptor(x, shape=[8,8], strides=[1], block_shape=[2,4])
  token = dl.wait(ready, 1, "gpu", "acquire", waitValue=1)
}

section K17ZeroFill
open VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
private def typedSource : CallSignature := { pointers := [("p", .bf16)] }

/-- The repaired K17 fallback follows pointer storage at the zeros constructor,
including a non-FP16 specialization. -/
private def viaPointer (p : RegionName) : Body :=
  with_triton_signature typedSource in triton {
    v = tl.zeros((2,4), dtype=p.dtype.element_ty)
    r = dl.rank()
  }
private def explicitBf16 (p : RegionName) : Body :=
  with_triton_signature typedSource in triton {
    v = tl.zeros((2,4), dtype=tl.bfloat16)
    r = dl.rank()
  }
theorem zerosFromStorage (p : RegionName) : viaPointer p = explicitBf16 p := rfl
#axiomsClean zerosFromStorage

/-- error: element dtype requires a pointer from the call signature -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_triton_signature typedSource in triton {
    v = tl.zeros((2,4), dtype=unlisted.dtype.element_ty)
    r = dl.rank()
  }
end K17ZeroFill

section D2PointerElementCast
open VeriTile.Dist.Frontend.TritonExt.PointerElementAlias

private def castPorts : CallSignature := {
  pointers := [("split_ptr", .i32), ("wide_ptr", .i64)]
}

private def scalarCastPorts : CallSignature := { castPorts with
  scalars := [("nonpointer", .integer)]
}

private def viaPointerCast (split_ptr wide_ptr : RegionName) : Body :=
  with_triton_signature castPorts in triton {
    split = tl.cast(0, split_ptr.dtype.element_ty)
    wide = tl.cast(split, wide_ptr.dtype.element_ty)
    r = dl.rank()
  }

private def explicitCast (split_ptr wide_ptr : RegionName) : Body :=
  with_triton_signature castPorts in triton {
    split = tl.cast(0, tl.int32)
    wide = tl.cast(split, tl.int64)
    r = dl.rank()
  }

theorem castFromStorage (split_ptr wide_ptr : RegionName) :
    viaPointerCast split_ptr wide_ptr = explicitCast split_ptr wide_ptr := rfl
#axiomsClean castFromStorage

/-- error: element dtype requires a pointer from the call signature -/
#guard_msgs in
example (split_ptr wide_ptr : RegionName) (nonpointer : Nat) : Body :=
  with_triton_signature scalarCastPorts in triton {
    split = tl.cast(0, nonpointer.dtype.element_ty)
    r = dl.rank()
  }

/-- error: element dtype requires a pointer from the call signature -/
#guard_msgs in
example (split_ptr wide_ptr : RegionName) : Body :=
  with_triton_signature castPorts in triton {
    split = tl.cast(0, unknown_ptr.dtype.element_ty)
    r = dl.rank()
  }
end D2PointerElementCast

private def epilogueTuple : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  acc = tl.zeros([2,2,3], dtype=tl.float32)
  acc = tl.permute(acc, (0,2,1))
}

private def epilogueList : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  acc = tl.zeros([2,2,3], dtype=tl.float32)
  acc = tl.permute(acc, [0,2,1])
}

example : epilogueTuple = epilogueList := rfl

/-- error: tl.permute: axes must be a permutation of 0..2 -/
#guard_msgs in
example : ComputeKernel := with_triton_signature ({} : CallSignature) in triton {
  acc = tl.zeros([2,2,3], dtype=tl.float32)
  acc = tl.permute(acc, (0,2,2))
}
end Distributed

namespace ShapeIndexed
private def signature : CallSignature where
  pointers := [("x", .fp32)]
  scalars := [("M", .integer), ("N", .integer), ("K", .integer)]

def kernel (x : RegionName) (M N K : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    a = tl.make_tensor_descriptor(x, shape=[M, K], strides=[K, 1], block_shape=[2, 4])
    b = tl.make_tensor_descriptor(x, shape=[N, K], strides=[K, 1], block_shape=[2, 4])
    c = tl.make_tensor_descriptor(x, shape=[M, N], strides=[N, 1], block_shape=[2, 4])
    mt = tl.cdiv(M, 2)
    nt = tl.cdiv(N, 2)
    kt = tl.cdiv(K, 4)
  }

private def descriptor (r : RegionName) (d : RegName) (shape : TileShape) (stride : RegName) :
    ComputeStmt :=
  .assign .blockPtr [2, 4] d (.alg (.makeBlockPtrDynMetadata r (.constNat 0)
    shape [2, 4] [(Op.ref .int [] stride).castIntToNat, .constNat 1] [.constNat 0, .constNat 0]))
private def cdiv (dst src : RegName) (b : Int) : ComputeStmt :=
  .assign .int [] dst (.alg (.tritonDiv .int .nil
    (.add .int .nil (.ref .int [] src) (.sub .int .nil (.constInt b) (.constInt 1))) (.constInt b)))
theorem quotation (x : RegionName) (M N K : Nat) : (kernel x M N K).surfaceBody =
    [descriptor x "a" [M, K] "K", descriptor x "b" [N, K] "K", descriptor x "c" [M, N] "N",
     cdiv "mt" "M" 2, cdiv "nt" "N" 2, cdiv "kt" "K" 4] := rfl

open FP.Structural
/-- Launch-side signed values are supplied separately from the static shape indices. -/
private def invocation {α : Type} (backend : Algebra α) (x : RegionName)
    (M N K : Nat) (m n k : Int) : Invocation α where
  kernel := kernel x M N K
  backend := backend
  arguments := [⟨"M", .int, [], fun _ => m⟩, ⟨"N", .int, [], fun _ => n⟩,
                ⟨"K", .int, [], fun _ => k⟩]
  pids := fun _ => 0
private def agrees {α : Type} (s : State α) (M N K : Nat) : Prop :=
  s.regs .int [] "M" = some (fun _ => (M : Int)) ∧
  s.regs .int [] "N" = some (fun _ => (N : Int)) ∧
  s.regs .int [] "K" = some (fun _ => (K : Int))
theorem launchAgrees {α : Type} (backend : Algebra α) (s : State α) (x : RegionName)
    (M N K : Nat) (m n k : Int) (hm : m = M) (hn : n = N) (hk : k = K) :
    agrees ((invocation backend x M N K m n k).initial s) M N K := by
  subst m
  subst n
  subst k
  simp [agrees, invocation, Invocation.initial, bindRegisters, State.setReg]
example {α : Type} (backend : Algebra α) (s : State α) (x : RegionName) :
    ¬ agrees ((invocation backend x 3 4 5 2 4 5).initial s) 3 4 5 := by
  simp [agrees, invocation, Invocation.initial, bindRegisters, State.setReg]
  intro eq
  have h := congrFun eq (PUnit.unit)
  exact (by decide : (2 : Int) ≠ 3) h
#axiomsClean quotation
#axiomsClean launchAgrees
end ShapeIndexed

end VeriTile.Tests.Dist.TensorDescriptorSource
