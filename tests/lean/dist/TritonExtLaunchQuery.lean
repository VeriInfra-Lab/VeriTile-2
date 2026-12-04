import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.LaunchQuery

namespace VeriTile.Tests.Dist.TritonExtLaunchQuery
open VeriTile.Triton

-- Importing the module without opening its scope must not add tokens to the table.
run_cmd do
  let tokens := Lean.Parser.getTokenTable (← Lean.getEnv)
  for token in ["tl.extra.cuda.num_threads(", "tl.extra.cuda.num_warps(",
                "tl.extra.cuda.utils.num_warps("] do
    if (tokens.find? token).isSome then
      throwError "launch-query token leaked before opening its scope: {token}"

private def bothSig : CallSignature where
  constexpr := ["num_warps", "num_threads"]

-- With the scope closed, the launch queries are not active.
/-- error: unexpected syntax
  triton {tl.call_signature x = tl.extra.cuda.num_warps()} -/
#guard_msgs in
example (num_warps num_threads : Nat) : ComputeKernel :=
  with_triton_signature bothSig in triton {
    x = tl.extra.cuda.num_warps()
  }

open VeriTile.Dist.Frontend.TritonExt.LaunchQuery

private def threadsSig : CallSignature where
  constexpr := ["num_threads"]

private def warpsSig : CallSignature where
  constexpr := ["num_warps"]

-- 1. rfl regression for `tl.extra.cuda.num_threads()` (symbolic launch constant).
def numThreadsKernel (num_threads : Nat) : ComputeKernel :=
  with_triton_signature threadsSig in triton {
    block_dim = tl.extra.cuda.num_threads()
    for i in range(0, tl.extra.cuda.num_threads()):
      x = i + block_dim
  }

def numThreadsBaseline (num_threads : Nat) : ComputeKernel :=
  with_triton_signature threadsSig in triton {
    block_dim = num_threads
    for i in range(0, num_threads):
      x = i + block_dim
  }

theorem num_threads_eq (num_threads : Nat) :
    numThreadsKernel num_threads = numThreadsBaseline num_threads := rfl

-- 2. rfl regression for `tl.extra.cuda.num_warps()` (symbolic launch constant).
def numWarpsKernel (num_warps : Nat) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    block_dim = tl.extra.cuda.num_warps() * 32
  }

def numWarpsBaseline (num_warps : Nat) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    block_dim = num_warps * 32
  }

theorem num_warps_eq (num_warps : Nat) :
    numWarpsKernel num_warps = numWarpsBaseline num_warps := rfl

-- 3. rfl regression for `tl.extra.cuda.utils.num_warps()` (allreduce.py:644,675 pattern).
def utilsNumWarpsKernel (num_warps : Nat) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    block_dim = tl.extra.cuda.utils.num_warps() * 32
  }

theorem utils_num_warps_eq (num_warps : Nat) :
    utilsNumWarpsKernel num_warps = numWarpsBaseline num_warps := rfl

-- `tl.extra.cuda.num_warps()` and `tl.extra.cuda.utils.num_warps()` name the same builtin.
theorem utils_num_warps_eq_num_warps (num_warps : Nat) :
    utilsNumWarpsKernel num_warps = numWarpsKernel num_warps := rfl

-- Non-degeneracy: distinct launch constants yield distinct elaborated kernels.
theorem num_threads_nondegenerate : numThreadsKernel 128 ≠ numThreadsKernel 64 := by
  intro h
  have hbody := congrArg ComputeKernel.surfaceBody h
  dsimp [numThreadsKernel] at hbody
  cases hbody

theorem num_warps_nondegenerate : numWarpsKernel 4 ≠ numWarpsKernel 8 := by
  intro h
  have hbody := congrArg ComputeKernel.surfaceBody h
  dsimp [numWarpsKernel] at hbody
  cases hbody

theorem utils_num_warps_nondegenerate : utilsNumWarpsKernel 4 ≠ utilsNumWarpsKernel 8 := by
  simpa [utils_num_warps_eq_num_warps] using num_warps_nondegenerate

-- Independence: `num_threads` and `num_warps` are independent launch constants supplied
-- by the call signature (not synthesized from each other), and work via `with_triton_call`
-- and `sourceConstants` as well.
example (num_warps num_threads : Nat) :
    (with_triton_signature bothSig in triton {
      t = tl.extra.cuda.num_threads()
      w = tl.extra.cuda.num_warps()
      u = tl.extra.cuda.utils.num_warps()
      s = t + w + u
    } : ComputeKernel) =
    with_triton_signature bothSig in triton {
      t = num_threads
      w = num_warps
      u = num_warps
      s = t + w + u
    } := rfl

private def concreteSig : CallSignature where
  scalars := [("elems", .integer)]
  sourceConstants := [("num_warps", "4"), ("num_threads", "128")]

example (elemsVal : Nat) :
    (with_triton_call concreteSig call_args [elems := elemsVal] in triton {
      block_dim = tl.extra.cuda.utils.num_warps() * 32
      threads = tl.extra.cuda.num_threads()
      span = elems + block_dim + threads
    } : ComputeKernel) =
    with_triton_call concreteSig call_args [elems := elemsVal] in triton {
      block_dim = num_warps * 32
      threads = num_threads
      span = elems + block_dim + threads
    } := rfl

-- Negative test: a call outside the table (`tl.extra.cuda.num_ctas()`) is rejected.
/-- error: unexpected syntax
  triton {tl.call_signature x = tl.extra.cuda.num_ctas()} -/
#guard_msgs in
example (num_warps num_threads : Nat) : ComputeKernel :=
  with_triton_signature bothSig in triton {
    x = tl.extra.cuda.num_ctas()
  }

-- Negative test: unqualified `num_warps()` remains rejected (distinct `language_extra` entry).
/-- error: unexpected syntax
  triton {tl.call_signature x = num_warps()} -/
#guard_msgs in
example (num_warps : Nat) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    x = num_warps()
  }

-- Negative test: bare `triton { ... }` without a call signature is rejected.
/-- error: CUDA launch queries require a call signature supplying 'num_threads' or 'num_warps' -/
#guard_msgs in
example : ComputeKernel := triton {
  x = tl.extra.cuda.num_warps()
}

-- Negative test: missing launch constant in the call signature is rejected.
/-- error: tl.extra.cuda.num_warps() requires launch constant 'num_warps' in the call signature -/
#guard_msgs in
example (num_threads : Nat) : ComputeKernel :=
  with_triton_signature threadsSig in triton {
    x = tl.extra.cuda.num_warps()
  }

/-- error: tl.extra.cuda.utils.num_warps() requires launch constant 'num_warps' in the call signature -/
#guard_msgs in
example (num_threads : Nat) : ComputeKernel :=
  with_triton_signature threadsSig in triton {
    x = tl.extra.cuda.utils.num_warps()
  }

/-- error: tl.extra.cuda.num_threads() requires launch constant 'num_threads' in the call signature -/
#guard_msgs in
example (num_warps : Nat) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    x = tl.extra.cuda.num_threads()
  }

-- Negative test: non-Nat launch constant in the call signature is rejected.
/-- error: launch constant 'num_warps' for tl.extra.cuda.num_warps() must have type Nat -/
#guard_msgs in
example (num_warps : Bool) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    x = tl.extra.cuda.num_warps()
  }

-- Negative test: reassigning the launch constant in the kernel body is rejected.
/-- error: launch constant 'num_warps' cannot be shadowed or reassigned in the kernel body -/
#guard_msgs in
example (num_warps : Nat) : ComputeKernel :=
  with_triton_signature warpsSig in triton {
    num_warps = 8
    x = tl.extra.cuda.num_warps()
  }

-- Negative test: non-natural `sourceConstants` literal is rejected.
private def badSourceSig : CallSignature where
  sourceConstants := [("num_warps", "-4")]

/-- error: launch constant 'num_warps' for tl.extra.cuda.utils.num_warps() must be a natural number literal -/
#guard_msgs in
example : ComputeKernel :=
  with_triton_signature badSourceSig in triton {
    x = tl.extra.cuda.utils.num_warps()
  }

-- Negative test: passing an argument to a zero-argument launch query is a parse failure.
/-- error: <input>:1:37: expected ')' -/
#guard_msgs in
run_cmd do
  match Lean.Parser.runParserCategory (← Lean.getEnv) `term
      "triton { x = tl.extra.cuda.num_warps(0) }" with
  | .ok _ => pure ()
  | .error msg => throwError "{msg}"

#axiomsClean num_threads_eq
#axiomsClean num_warps_eq
#axiomsClean utils_num_warps_eq
#axiomsClean utils_num_warps_eq_num_warps
#axiomsClean num_threads_nondegenerate
#axiomsClean num_warps_nondegenerate
#axiomsClean utils_num_warps_nondegenerate

end VeriTile.Tests.Dist.TritonExtLaunchQuery
