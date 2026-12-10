import VeriTile.Triton.DSL.CallSignature

/-! Exact Triton source quotation of `topk_filter_kernel` in `topk.py` (#224),
checked by `jit-correspondence.json`. -/
namespace VeriTile.Bench.NanoGPT.Generate.TopK.Source

open VeriTile Triton

def filterSignature : CallSignature where
  pointers := [("Logits", .fp32), ("Out", .fp32)]
  scalars := [("temperature", .fp32), ("top_k", .fp32)]
  constexpr := ["V", "BLOCK_V"]
  readPorts := ["Logits"]
  writePorts := ["Out"]

def topk_filter_kernel (Logits Out : RegionName) (temperature : ℝ) (top_k : ℝ)
    (V BLOCK_V : Nat) : ComputeKernel :=
  with_triton_call filterSignature call_args [temperature := temperature, top_k := top_k] in triton {
    pid = tl.program_id(0)
    row = pid // V
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V
    x = tl.load(Logits + row * V + cols, mask=mask, other=0.0)
    scaled = x / temperature
    own = tl.load(Logits + pid) / temperature
    above = tl.sum(tl.where(mask & (scaled > own), 1.0, 0.0), axis=0)
    out = tl.where(above < top_k, own, float("-inf"))
    tl.store(Out + pid, out)
  }

end VeriTile.Bench.NanoGPT.Generate.TopK.Source
