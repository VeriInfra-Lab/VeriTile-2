import bench.nanogpt.gelu.triton.Kernels

namespace VeriTile.Bench.NanoGPT.GELU.Tests
open VeriTile.Triton
open VeriTile.Bench.NanoGPT.GELU.Triton

private noncomputable def input : BlockState :=
  ((default : BlockState).writeMem "x" 0 0).writeMem "dy" 0 6

example : ∃ t, exec (Source.gelu_forward "x" "out").toAlgKernel input = some t ∧
    t.mem = (input.writeMemTyped .real "out" 0 (some 0)).mem := by
  simpa [forward_eq] using forward_exec "x" "out" input 0 (by rfl)

example : ∃ t, exec (Source.gelu_backward "x" "dy" "out").toAlgKernel input = some t ∧
    t.mem = (input.writeMemTyped .real "out" 0 (some 3)).mem := by
  have h := backward_exec "x" "dy" "out" input 0 6 (by rfl) (by rfl)
  norm_num [backward, normalCdf] at h ⊢
  exact h

#print axioms forward_projects
#print axioms backward_projects
#print axioms forward_hasDerivAt
#print axioms backward_eq_deriv
#print axioms tanh_not_exact
#print axioms forward_exec
#print axioms backward_exec

end VeriTile.Bench.NanoGPT.GELU.Tests
