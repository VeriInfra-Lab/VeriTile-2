import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.Erasure
import bench.nanogpt.linear.Spec
import bench.nanogpt.linear.triton.Kernels
import bench.nanogpt.gelu.Spec
import bench.nanogpt.gelu.triton.SourceKernels

/-!
# nanoGPT Fused vs. Non-Fused Kernels (V3.9 / #257)

Defines the Triton DSL kernels for two nanoGPT fusion pairs drawn from the
K-N.1 kernel map (`documents/nanogpt/KernelMap.md` §3, §5, §6):

1. **Pair 1 (`MLP.c_fc` → `nn.GELU()`):**
   - Non-fused pass 1 (`linearToScratch`): reuses `VeriTile.NanoGPT.Linear.Triton.dot`
     writing row-major intermediate activations to `"z"`.
   - Non-fused pass 2 (`geluPass`): directly reuses `VeriTile.Bench.NanoGPT.GELU.Source.gelu_forward`
     reading `"z"` and writing exact-erf GELU to `"y"`.
   - Fused kernel (`fusedLinearGelu`): single-pass matmul + optional bias + exact-erf GELU
     epilogue writing directly to `"y"` with no intermediate global buffer.
   - Negative controls:
     * `fusedLinearNoGelu`: drops the GELU epilogue (upstream `Linear.Triton.Kernel.forward`).
     * `fusedLinearTanhGelu`: substitutes the cubic-tanh GELU approximation
       (`2 * sigmoid(2u) - 1`, matching `VeriTile.Examples.approxGeLUScalar`)
       in place of nanoGPT's exact-erf GELU.

2. **Pair 2 (`c_proj` → Residual Add at `dropout = 0.0`, `Block.forward`):**
   - Non-fused pass 1 (`linearToScratch`): same Linear pass writing `"z"`.
   - Non-fused pass 2 (`residualAddPass`): 1D element-wise residual addition `res + z → y`
     (matching nanoGPT `train.py`'s `dropout = 0.0` where dropout is identity).
   - Fused kernel (`fusedLinearResidual`): single-pass matmul + optional bias + residual add
     epilogue writing directly to `"y"` with no intermediate global buffer.
   - Negative control: `fusedLinearNoResidual` (drops the residual add epilogue).

Every source kernel's `.toAlgorithm?` succeeds for every storage `FloatDType`, and its
real-semantics projection is obtained via `.eraseDType`.
-/

namespace VeriTile.Bench.Equiv.NanoGPTFusion

open VeriTile.Triton

private def fusedGeluSignature (precision : FloatDType) : CallSignature where
  floatingPointers := [("lhs", precision), ("rhs", precision), ("bias", precision), ("out", precision)]
  constexpr := ["inputs", "outputs", "block"]
  scalars := []

private def residualAddSignature (precision : FloatDType) : CallSignature where
  floatingPointers := [("res", precision), ("zReg", precision), ("out", precision)]
  constexpr := []
  scalars := []

private def fusedResidualSignature (precision : FloatDType) : CallSignature where
  floatingPointers :=
    [("lhs", precision), ("rhs", precision), ("bias", precision), ("res", precision), ("out", precision)]
  constexpr := ["inputs", "outputs", "block"]
  scalars := []

/-! ## Pair 1: Linear → exact-erf GELU vs. Fused Linear+GELU epilogue -/

/-- Non-fused pass 1 (shared by Pair 1 and Pair 2): nanoGPT Linear forward
writing intermediate activations into scratch region `"z"`. Reuses the exact
`VeriTile.NanoGPT.Linear.Triton.dot` kernel. -/
def linearToScratch (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  VeriTile.NanoGPT.Linear.Triton.dot ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"z"⟩
    inputs block inputs 1 inputs 1 outputs addBias

/-- Non-fused pass 2 for Pair 1: nanoGPT exact-erf GELU reading scratch `"z"`
and writing `"y"`. Directly reuses `VeriTile.Bench.NanoGPT.GELU.Source.gelu_forward`. -/
def geluPass : ComputeKernel :=
  VeriTile.Bench.NanoGPT.GELU.Source.gelu_forward ⟨"z"⟩ ⟨"y"⟩

/-- Source Triton kernel for fused Linear + exact-erf GELU epilogue at an
arbitrary storage precision `precision`. Computes `GELU(x @ wᵀ + b)` (or
`GELU(x @ wᵀ)` when `addBias = false`) in registers and writes directly to `out`. -/
def sourceFusedLinearGelu (precision : FloatDType) (lhs rhs bias out : RegionName)
    (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  if addBias then
    with_triton_signature (fusedGeluSignature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      b = tl.load(bias + c).to(tl.float32)
      z = v + b
      cdf = (1.0 + tl.erf(z / tl.sqrt(2.0))) / 2.0
      tl.store(out + r * outputs + c, z * cdf)
    }
  else
    with_triton_signature (fusedGeluSignature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      cdf = (1.0 + tl.erf(v / tl.sqrt(2.0))) / 2.0
      tl.store(out + r * outputs + c, v * cdf)
    }

/-- Real-semantics projection of `sourceFusedLinearGelu` on regions `"x"`, `"w"`, `"b"`, `"y"`. -/
def fusedLinearGelu (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  (sourceFusedLinearGelu .fp32 ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ inputs outputs block addBias).eraseDType

/-- Negative control 1A (dropped GELU epilogue): nanoGPT Linear forward writing
directly to `"y"` without applying GELU. -/
def fusedLinearNoGelu (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  VeriTile.NanoGPT.Linear.Triton.Kernel.forward inputs outputs block addBias

/-- Negative control 1B (tanh-GELU epilogue): same fused Linear matmul + optional
bias, but applying the cubic-tanh GELU approximation (`2 * sigmoid(2u) - 1`,
matching `VeriTile.Examples.approxGeLUScalar`) instead of exact-erf GELU. -/
def sourceFusedLinearTanhGelu (precision : FloatDType) (lhs rhs bias out : RegionName)
    (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  if addBias then
    with_triton_signature (fusedGeluSignature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      b = tl.load(bias + c).to(tl.float32)
      z = v + b
      z3 = z * z * z
      cConst = 7978845608028654.0 / 10000000000000000.0
      kConst = 44715.0 / 1000000.0
      u = cConst * (z + kConst * z3)
      tanh_u = 2.0 * tl.sigmoid(2.0 * u) - 1.0
      tl.store(out + r * outputs + c, (1.0 / 2.0) * z * (1.0 + tanh_u))
    }
  else
    with_triton_signature (fusedGeluSignature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      v3 = v * v * v
      cConst = 7978845608028654.0 / 10000000000000000.0
      kConst = 44715.0 / 1000000.0
      u = cConst * (v + kConst * v3)
      tanh_u = 2.0 * tl.sigmoid(2.0 * u) - 1.0
      tl.store(out + r * outputs + c, (1.0 / 2.0) * v * (1.0 + tanh_u))
    }

/-- Real-semantics projection of `sourceFusedLinearTanhGelu`. -/
def fusedLinearTanhGelu (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  (sourceFusedLinearTanhGelu .fp32 ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ inputs outputs block addBias).eraseDType

/-! ## Pair 2: Linear → Residual Add (`dropout = 0.0`) vs. Fused Linear+Residual epilogue -/

/-- Source Triton kernel for 1D element-wise residual addition (`res + z → out`),
matching nanoGPT `Block.forward` with `train.py` default `dropout = 0.0`. -/
def sourceResidualAdd (precision : FloatDType) (res zReg out : RegionName) : ComputeKernel :=
  with_triton_signature (residualAddSignature precision) in triton {
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(res + i).to(tl.float32)
    z = tl.load(zReg + i).to(tl.float32)
    tl.store(out + i, r + z)
  }

/-- Real-semantics projection of `sourceResidualAdd` on regions `"res"`, `"z"`, `"y"`. -/
def residualAddPass : ComputeKernel :=
  (sourceResidualAdd .fp32 ⟨"res"⟩ ⟨"z"⟩ ⟨"y"⟩).eraseDType

/-- Source Triton kernel for fused Linear + Residual Add (`dropout = 0.0`) epilogue.
Computes `res + (x @ wᵀ + b)` (or `res + x @ wᵀ` when `addBias = false`) in one pass
and writes directly to `out`. -/
def sourceFusedLinearResidual (precision : FloatDType) (lhs rhs bias res out : RegionName)
    (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  if addBias then
    with_triton_signature (fusedResidualSignature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      b = tl.load(bias + c).to(tl.float32)
      resVal = tl.load(res + r * outputs + c).to(tl.float32)
      tl.store(out + r * outputs + c, resVal + (v + b))
    }
  else
    with_triton_signature (fusedResidualSignature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      resVal = tl.load(res + r * outputs + c).to(tl.float32)
      tl.store(out + r * outputs + c, resVal + v)
    }

/-- Real-semantics projection of `sourceFusedLinearResidual` on `"x"`, `"w"`, `"b"`, `"res"`, `"y"`. -/
def fusedLinearResidual (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  (sourceFusedLinearResidual .fp32 ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"res"⟩ ⟨"y"⟩ inputs outputs block addBias).eraseDType

/-- Negative control 2A (dropped residual add epilogue): nanoGPT Linear forward
writing directly to `"y"` without adding the residual tensor `"res"`. -/
def fusedLinearNoResidual (inputs outputs block : Nat) (addBias : Bool) : ComputeKernel :=
  VeriTile.NanoGPT.Linear.Triton.Kernel.forward inputs outputs block addBias

/-! ## Lowered `AlgKernel` views -/

abbrev linearToScratchAlg (inputs outputs block : Nat) (addBias : Bool) : AlgKernel :=
  (linearToScratch inputs outputs block addBias).toAlgKernel

abbrev geluPassAlg : AlgKernel :=
  geluPass.toAlgKernel

abbrev fusedLinearGeluAlg (inputs outputs block : Nat) (addBias : Bool) : AlgKernel :=
  (fusedLinearGelu inputs outputs block addBias).toAlgKernel

abbrev fusedLinearNoGeluAlg (inputs outputs block : Nat) (addBias : Bool) : AlgKernel :=
  (fusedLinearNoGelu inputs outputs block addBias).toAlgKernel

abbrev fusedLinearTanhGeluAlg (inputs outputs block : Nat) (addBias : Bool) : AlgKernel :=
  (fusedLinearTanhGelu inputs outputs block addBias).toAlgKernel

abbrev residualAddPassAlg : AlgKernel :=
  residualAddPass.toAlgKernel

abbrev fusedLinearResidualAlg (inputs outputs block : Nat) (addBias : Bool) : AlgKernel :=
  (fusedLinearResidual inputs outputs block addBias).toAlgKernel

abbrev fusedLinearNoResidualAlg (inputs outputs block : Nat) (addBias : Bool) : AlgKernel :=
  (fusedLinearNoResidual inputs outputs block addBias).toAlgKernel

/-! ## Frontend projection & precision-erasure theorems -/

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  VeriTile.Triton.Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def VeriTile.Triton.eraseDType
  NumericDType.eraseDType ComparableDType.eraseDType IntegralDType.eraseDType ComputeDType.eraseDType

@[simp] private theorem ok_bind {α β ε : Type _} (x : α) (f : α → Except ε β) :
    (Except.ok x : Except ε α) >>= f = f x := rfl

theorem sourceFusedLinearGelu_projects (p : FloatDType) (lhs rhs bias out : RegionName)
    (inputs outputs block : Nat) (addBias : Bool) :
    (sourceFusedLinearGelu p lhs rhs bias out inputs outputs block addBias).toAlgorithm? =
      .ok (sourceFusedLinearGelu p lhs rhs bias out inputs outputs block addBias).toAlgKernel := by
  cases addBias <;> cases p <;> rfl

theorem sourceFusedLinearTanhGelu_projects (p : FloatDType) (lhs rhs bias out : RegionName)
    (inputs outputs block : Nat) (addBias : Bool) :
    (sourceFusedLinearTanhGelu p lhs rhs bias out inputs outputs block addBias).toAlgorithm? =
      .ok (sourceFusedLinearTanhGelu p lhs rhs bias out inputs outputs block addBias).toAlgKernel := by
  cases addBias <;> cases p <;> rfl

theorem sourceResidualAdd_projects (p : FloatDType) (res zReg out : RegionName) :
    (sourceResidualAdd p res zReg out).toAlgorithm? =
      .ok (sourceResidualAdd p res zReg out).toAlgKernel := by
  cases p <;> rfl

theorem sourceFusedLinearResidual_projects (p : FloatDType) (lhs rhs bias res out : RegionName)
    (inputs outputs block : Nat) (addBias : Bool) :
    (sourceFusedLinearResidual p lhs rhs bias res out inputs outputs block addBias).toAlgorithm? =
      .ok (sourceFusedLinearResidual p lhs rhs bias res out inputs outputs block addBias).toAlgKernel := by
  cases addBias <;> cases p <;> rfl

theorem sourceFusedLinearGelu_math (p : FloatDType) (inputs outputs block : Nat) (addBias : Bool) :
    (sourceFusedLinearGelu p ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ inputs outputs block addBias).eraseDType =
      fusedLinearGelu inputs outputs block addBias := by
  cases addBias <;> cases p <;> simp [fusedLinearGelu, sourceFusedLinearGelu]

theorem sourceFusedLinearTanhGelu_math (p : FloatDType) (inputs outputs block : Nat) (addBias : Bool) :
    (sourceFusedLinearTanhGelu p ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ inputs outputs block addBias).eraseDType =
      fusedLinearTanhGelu inputs outputs block addBias := by
  cases addBias <;> cases p <;> simp [fusedLinearTanhGelu, sourceFusedLinearTanhGelu]

theorem sourceResidualAdd_math (p : FloatDType) :
    (sourceResidualAdd p ⟨"res"⟩ ⟨"z"⟩ ⟨"y"⟩).eraseDType = residualAddPass := by
  cases p <;> simp [residualAddPass, sourceResidualAdd]

theorem sourceFusedLinearResidual_math (p : FloatDType) (inputs outputs block : Nat) (addBias : Bool) :
    (sourceFusedLinearResidual p ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"res"⟩ ⟨"y"⟩ inputs outputs block addBias).eraseDType =
      fusedLinearResidual inputs outputs block addBias := by
  cases addBias <;> cases p <;> simp [fusedLinearResidual, sourceFusedLinearResidual]

#axiomsClean sourceFusedLinearGelu_projects
#axiomsClean sourceFusedLinearTanhGelu_projects
#axiomsClean sourceResidualAdd_projects
#axiomsClean sourceFusedLinearResidual_projects
#axiomsClean sourceFusedLinearGelu_math
#axiomsClean sourceFusedLinearTanhGelu_math
#axiomsClean sourceResidualAdd_math
#axiomsClean sourceFusedLinearResidual_math

end VeriTile.Bench.Equiv.NanoGPTFusion
