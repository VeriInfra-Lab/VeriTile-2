import bench.nanogpt.gelu.triton.Kernels

namespace VeriTile.Bench.NanoGPT.GELU.Tests
open VeriTile.Triton
open VeriTile.Bench.NanoGPT.GELU.Triton

private def x : Region .real := ⟨"x"⟩
private def dy : Region .real := ⟨"dy"⟩
private def out : Region .real := ⟨"out"⟩
private noncomputable def input : BlockState :=
  ((default : BlockState).writeMem "x" 0 0).writeMem "dy" 0 6

example : exec (forwardKernel x out) input =
    some (input.writeMemTyped .real "out" 0 (some 0)) := by
  have h := forward_exec x out input 0 (by rfl)
  simpa [forward_eq, out, Region.cast] using h

example : exec (backwardKernel x dy out) input =
    some (input.writeMemTyped .real "out" 0 (some 3)) := by
  have h := backward_exec x dy out input 0 6 (by rfl) (by rfl)
  norm_num [backward, normalCdf, VeriTile.Math.realErf_zero, out, Region.cast] at h ⊢
  exact h

#print axioms forward_hasDerivAt
#print axioms backward_eq_deriv
#print axioms tanh_not_exact
#print axioms forward_exec
#print axioms backward_exec

end VeriTile.Bench.NanoGPT.GELU.Tests
