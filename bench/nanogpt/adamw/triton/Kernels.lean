import VeriTile.Triton.DSL.CallSignature
import bench.nanogpt.adamw.Spec

namespace VeriTile.NanoGPT.AdamW
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("theta", .fp32), ("gradient", .fp32), ("first", .fp32), ("second", .fp32)]
  scalars := [("lr", .fp32), ("decay", .fp32), ("beta1", .fp32), ("beta2", .fp32),
    ("corr1", .fp32), ("corr2", .fp32), ("eps", .fp32)]
  constexpr := []
  readPorts := ["theta", "gradient", "first", "second"]
  writePorts := ["theta", "first", "second"]

/-- One program per element, with the two step-dependent bias corrections and
the group's weight decay supplied by the host. See the matching Python launch. -/
def adamwKernel (theta gradient first second : RegionName)
    (lr decay beta1 beta2 corr1 corr2 eps : ℝ) : ComputeKernel :=
  with_triton_call signature call_args [lr := lr, decay := decay, beta1 := beta1, beta2 := beta2,
    corr1 := corr1, corr2 := corr2, eps := eps] in
  triton {
    i = tl.program_id(0)
    p = tl.load(theta + i)
    g = tl.load(gradient + i)
    m = tl.load(first + i)
    v = tl.load(second + i)
    m1 = beta1 * m + (1.0 - beta1) * g
    v1 = beta2 * v + (1.0 - beta2) * (g * g)
    p1 = p * (1.0 - lr * decay) - lr * (m1 / corr1) / (tl.sqrt(v1 / corr2) + eps)
    tl.store(theta + i, p1)
    tl.store(first + i, m1)
    tl.store(second + i, v1)
  }

/-- The host passes the current step's corrections. Step, lr and decay are
runtime choices at each launch; step is shared across the parameter tensor. -/
noncomputable def launchKernel (o : Options) (step rank : Nat) : ComputeKernel :=
  adamwKernel "theta" "gradient" "first" "second" o.lr (groupDecay o rank) o.beta1 o.beta2
    (1 - o.beta1 ^ step) (1 - o.beta2 ^ step) o.eps

end VeriTile.NanoGPT.AdamW
