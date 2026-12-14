import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.IntegerCallArguments

/-! Exact Triton source quotation of `sample_kernel` in `sample.py` (#226),
checked by `jit-correspondence.json`. -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample.Source

open VeriTile Triton

def sampleSignature : CallSignature where
  pointers := [("Probs", .fp32), ("Out", .fp32)]
  scalars := [("seed", .integer)]
  constexpr := ["V", "BLOCK_V"]
  readPorts := ["Probs"]
  writePorts := ["Out"]

def sample_kernel (Probs Out : RegionName) (seed : IntegerArgument)
    (V BLOCK_V : Nat) : ComputeKernel :=
  with_triton_call sampleSignature call_args []
    integer_args [seed := seed] arange_args [] in triton {
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V
    p = tl.load(Probs + pid * V + cols, mask=mask, other=0.0)
    cdf = tl.cumsum(p, axis=0)
    u = tl.rand(seed, pid)
    idx = tl.sum(tl.where(mask & (cdf <= u), 1.0, 0.0), axis=0)
    tl.store(Out + pid, idx)
  }

end VeriTile.Bench.NanoGPT.Generate.Sample.Source
