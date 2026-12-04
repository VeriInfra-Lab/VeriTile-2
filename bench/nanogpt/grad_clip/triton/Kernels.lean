import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.FP32CallValues

/-! Original Triton implementations of the gradient clipping stages.
The two reduction specializations square the gradient values in the first
pass and sum the partials in every later pass. -/
namespace VeriTile.Bench.NanoGPT.GradClip.TritonSource

open VeriTile.Triton

noncomputable section

def reduceSignature : CallSignature where
  pointers := [("X", .fp32), ("Partial", .fp32)]
  scalars := []
  constexpr := ["N", "BLOCK", "BASE", "SQUARE"]
  readPorts := ["X"]
  writePorts := ["Partial"]

def reduce_tile_kernel (X Partial : RegionName) (N BLOCK BASE : Nat) (SQUARE : Bool) : ComputeKernel :=
  with_triton_signature reduceSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, mask=offsets < N, other=0.0)
    if SQUARE:
        values = values * values
    total = tl.sum(values, axis=0)
    tl.store(Partial + BASE + pid, total)
  }

def coefficientSignature : CallSignature where
  pointers := [("Total", .fp32), ("Norm", .fp32), ("Coeff", .fp32)]
  scalars := [("max_norm", .fp32)]
  constexpr := []
  readPorts := ["Total"]
  writePorts := ["Norm", "Coeff"]

def coefficient_kernel (Total Norm Coeff : RegionName) (max_norm : ℝ) : ComputeKernel :=
  with_triton_call coefficientSignature call_args [max_norm := max_norm] in triton {
    sum_squares = tl.load(Total)
    norm = tl.sqrt(sum_squares)
    coefficient = tl.minimum(1.0, max_norm / (norm + 1.0e-6))
    tl.store(Norm, norm)
    tl.store(Coeff, coefficient)
  }

def scaleSignature : CallSignature where
  pointers := [("Grad", .fp32), ("Coeff", .fp32)]
  scalars := []
  constexpr := ["N", "BLOCK"]
  readPorts := ["Grad", "Coeff"]
  writePorts := ["Grad"]

def scale_kernel (Grad Coeff : RegionName) (N BLOCK : Nat) : ComputeKernel :=
  with_triton_signature scaleSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    active = offsets < N
    values = tl.load(Grad + offsets, mask=active, other=0.0)
    coefficient = tl.load(Coeff)
    tl.store(Grad + offsets, coefficient * values, mask=active)
  }

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
