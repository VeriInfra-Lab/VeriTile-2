import VeriTile.Triton.DSL.ModuleMathConstants

/-! Native source quotations. The PI source tag has real denotation Real.pi.
Python evaluates math.pi as a finite host float before Triton precision selection. -/
namespace VeriTile.Bench.NanoGPT.GELU.Source
open VeriTile Triton

def forwardSignature : CallSignature where
  pointers := [("X", .fp32), ("OUT", .fp32)]
  scalars := []
  constexpr := []
  readPorts := ["X"]
  writePorts := ["OUT"]

def gelu_forward (X OUT : RegionName) : ComputeKernel :=
  with_triton_call forwardSignature call_args [] in triton {
    i = tl.program_id(0)
    x = tl.load(X + i)
    cdf = (1.0 + tl.erf(x / tl.sqrt(2.0))) / 2.0
    tl.store(OUT + i, x * cdf)
  }

def backwardSignature : CallSignature where
  pointers := [("X", .fp32), ("DY", .fp32), ("DX", .fp32)]
  sourceConstants := [("PI", "math.pi")]
  scalars := []
  constexpr := []
  readPorts := ["X", "DY"]
  writePorts := ["DX"]

noncomputable def gelu_backward (X DY DX : RegionName) : ComputeKernel :=
  with_triton_call backwardSignature call_args [] in triton {
    i = tl.program_id(0)
    x = tl.load(X + i)
    dy = tl.load(DY + i)
    cdf = (1.0 + tl.erf(x / tl.sqrt(2.0))) / 2.0
    density = tl.exp(-(x * x) / 2.0) / tl.sqrt(2.0 * PI)
    tl.store(DX + i, dy * (cdf + x * density))
  }
end VeriTile.Bench.NanoGPT.GELU.Source
