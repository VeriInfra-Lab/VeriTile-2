import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.Erasure
import bench.examples.OnlineSoftmax.Kernels
import bench.examples.SoftmaxStable.Kernels

/-! # Softmax fusion kernels (V3.1 / #249)

Four separate row-wise Triton kernels (max, exp, sum, divide) implementing
numerically stable softmax across a 1D grid of rows, paired with:

* staged sequential compositions (`maxExpStagedKernel`, `maxExpSumStagedKernel`,
  `fourPassStagedKernel`) that mirror `#240`'s step-by-step producer-consumer
  fusion while keeping intermediate buffers explicit;
* `fusedKernel`, the single-pass on-chip fused kernel that keeps row max,
  FP16-quantized exponentials, and row sum in registers and writes only `y`;
* `fusedNoMaxKernel`, the negative-control fused kernel omitting max
  subtraction (`exp(x) / sum(exp(x))`), which overflows/clamps under finite-range
  FP16 rounding models while the max-subtracted kernels stay finite and exact.

Reuses `OnlineSoftmax.Kernels.{stableSoftmaxKernel, onlineSoftmaxKernel}` and
`SoftmaxStable.Kernels.{stable_softmaxKernel, naive_softmaxKernel}` on the exact
real channel (`RoundingModel.triv`).
-/

namespace VeriTile.Bench.Equiv.SoftmaxFusion
open VeriTile Triton

/-- Call signature for pass 1: row-wise maximum (`x -> m`). -/
def maxSignature : CallSignature where
  pointers := [("xReg", .fp32), ("mReg", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["xReg"]
  writePorts := ["mReg"]

/-- Call signature for pass 2: shifted FP16 exponentials (`x, m -> e`). -/
def expSignature : CallSignature where
  pointers := [("xReg", .fp32), ("mReg", .fp32), ("eReg", .fp16)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["xReg", "mReg"]
  writePorts := ["eReg"]

/-- Call signature for pass 3: row-wise sum of FP16 exponentials (`e -> s`). -/
def sumSignature : CallSignature where
  pointers := [("eReg", .fp16), ("sReg", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["eReg"]
  writePorts := ["sReg"]

/-- Call signature for pass 4: row-wise normalization (`e, s -> y`). -/
def divSignature : CallSignature where
  pointers := [("eReg", .fp16), ("sReg", .fp32), ("yReg", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["eReg", "sReg"]
  writePorts := ["yReg"]

/-- Call signature for the single-pass fused kernels (`x -> y`). -/
def fusedSignature : CallSignature where
  pointers := [("xReg", .fp32), ("yReg", .fp32)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["xReg"]
  writePorts := ["yReg"]

/-- Pass 1 (max): load row `pid` of `xReg` and store its maximum at `mReg[pid]`. -/
def maxKernel (xReg mReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature maxSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    x = tl.load(xReg + offs)
    m = tl.max(x, axis=0)
    tl.store(mReg + pid, m)
  }

/-- Pass 2 (exp): load row `pid` of `xReg` and `mReg[pid]`, quantize
`exp(x - m)` to FP16, and store to row `pid` of `eReg`. -/
def expKernel (xReg mReg eReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature expSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    x = tl.load(xReg + offs)
    m = tl.load(mReg + pid)
    e = libdevice.exp(x - m).to(tl.float16)
    tl.store(eReg + offs, e)
  }

/-- Pass 3 (sum): load FP16 row `pid` of `eReg`, upcast to FP32, and store its
row sum at `sReg[pid]`. -/
def sumKernel (eReg sReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature sumSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    e = tl.load(eReg + offs)
    e32 = e.to(tl.float32)
    s = tl.sum(e32, axis=0)
    tl.store(sReg + pid, s)
  }

/-- Pass 4 (divide): load FP16 row `pid` of `eReg` and `sReg[pid]`, upcast `e`
to FP32, divide by `s`, and store row `pid` to `yReg`. -/
def divKernel (eReg sReg yReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature divSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    e = tl.load(eReg + offs)
    e32 = e.to(tl.float32)
    s = tl.load(sReg + pid)
    y = e32 / s
    tl.store(yReg + offs, y)
  }

/-- Single-pass fused stable softmax kernel keeping `m`, FP16-quantized `e`, and
`s` on chip and writing only `yReg`. Only the explicit `.to(tl.float16)` cast goes
through `R` (the FP32 loads, max, sum, and division are exact), and `fusedKernel`
carries the same FP16 round trip on `e` as the four-pass FP16 buffer, so a fused
kernel that keeps `exp(x - m)` in FP32 is not covered. -/
def fusedKernel (xReg yReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature fusedSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    x = tl.load(xReg + offs)
    m = tl.max(x, axis=0)
    e = libdevice.exp(x - m).to(tl.float16)
    e32 = e.to(tl.float32)
    s = tl.sum(e32, axis=0)
    y = e32 / s
    tl.store(yReg + offs, y)
  }

/-- Negative-control fused softmax kernel without max subtraction: identical to
`fusedKernel` except `exp(x)` is quantized to FP16 directly without shifting by
the row maximum. -/
def fusedNoMaxKernel (xReg yReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature fusedSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    x = tl.load(xReg + offs)
    e = libdevice.exp(x).to(tl.float16)
    e32 = e.to(tl.float32)
    s = tl.sum(e32, axis=0)
    y = e32 / s
    tl.store(yReg + offs, y)
  }

/-- Lowered `AlgKernel` views of the four separate passes. -/
def maxAlg (xReg mReg : RegionName) (B : Nat) : AlgKernel :=
  (maxKernel xReg mReg B).toAlgKernel

def expAlg (xReg mReg eReg : RegionName) (B : Nat) : AlgKernel :=
  (expKernel xReg mReg eReg B).toAlgKernel

def sumAlg (eReg sReg : RegionName) (B : Nat) : AlgKernel :=
  (sumKernel eReg sReg B).toAlgKernel

def divAlg (eReg sReg yReg : RegionName) (B : Nat) : AlgKernel :=
  (divKernel eReg sReg yReg B).toAlgKernel

/-- Lowered `AlgKernel` views of the on-chip fused kernel and negative control. -/
def fusedAlg (xReg yReg : RegionName) (B : Nat) : AlgKernel :=
  (fusedKernel xReg yReg B).toAlgKernel

def fusedNoMaxAlg (xReg yReg : RegionName) (B : Nat) : AlgKernel :=
  (fusedNoMaxKernel xReg yReg B).toAlgKernel

/-- Staged sequential composition of pass 1 (`max`) and pass 2 (`exp`). -/
def maxExpStagedAlg (xReg mReg eReg : RegionName) (B : Nat) : AlgKernel :=
  ⟨[xReg], [mReg, eReg], (maxAlg xReg mReg B).body ++ (expAlg xReg mReg eReg B).body⟩

/-- Staged sequential composition of passes 1–3 (`max`, `exp`, `sum`). -/
def maxExpSumStagedAlg (xReg mReg eReg sReg : RegionName) (B : Nat) : AlgKernel :=
  ⟨[xReg], [mReg, eReg, sReg],
    (maxExpStagedAlg xReg mReg eReg B).body ++ (sumAlg eReg sReg B).body⟩

/-- Staged sequential composition of all 4 passes (`max`, `exp`, `sum`, `div`).
Each pass initializes every register it reads, so sequential body composition
matches per-block monadic composition of the four launches. -/
def fourPassStagedAlg (xReg mReg eReg sReg yReg : RegionName) (B : Nat) : AlgKernel :=
  ⟨[xReg], [mReg, eReg, sReg, yReg],
    (maxExpSumStagedAlg xReg mReg eReg sReg B).body ++ (divAlg eReg sReg yReg B).body⟩

/-- Reused batch stable softmax kernel from `bench.examples.OnlineSoftmax`. -/
abbrev reusedBatchStableAlg (xReg yReg : RegionName) (B : Nat) : AlgKernel :=
  (VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel xReg yReg B).toAlgKernel

/-- Reused dtype-erased two-pass online softmax kernel from `bench.examples.OnlineSoftmax`. -/
abbrev reusedOnlineSoftmaxAlg (xReg yReg : RegionName) (B : Nat) : AlgKernel :=
  (VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel xReg yReg B).eraseDType.toAlgKernel

/-- Reused dtype-erased stable softmax kernel from `bench.examples.SoftmaxStable`. -/
abbrev reusedSoftmaxStableErasedAlg (xReg yReg : RegionName) (B : Nat) : AlgKernel :=
  (VeriTile.Bench.Examples.SoftmaxStable.Kernels.stable_softmaxKernel xReg yReg B).eraseDType.toAlgKernel

end VeriTile.Bench.Equiv.SoftmaxFusion
