import VeriTile.Meta.StatementAudit
import bench.nanogpt.gelu.triton.Grid

namespace VeriTile.Bench.NanoGPT.GELU.Tests
open VeriTile.Triton
open VeriTile.Bench.NanoGPT.GELU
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

-- Constant-independent tanh witnesses (#901): exact √(2/π) constant and even a
-- cubic coefficient matching both the first and third derivatives at 0.
example : tanhApprox (Real.sqrt (2 / Real.pi)) (44715 / 1000000) ≠ forward :=
  pytorch_tanh_not_exact

example : tanhApprox (Real.sqrt (2 / Real.pi)) (2 / (3 * Real.pi) - 1 / 6) ≠ forward :=
  tanhApprox_ne_forward _ _

-- Concrete 2-program grid instances for forward_grid and backward_grid (#901).
private noncomputable def gridInput : BlockState :=
  ((((((default : BlockState).writeMem "x" 0 0).writeMem "x" 1 1).writeMem "dy" 0 6).writeMem
    "dy" 1 2).writeMem "out" 2 99).writeMem "other" 0 42

private def xs2 : Fin 2 → ℝ := ![0, 1]
private def dys2 : Fin 2 → ℝ := ![6, 2]

private theorem gridInput_x (j : Fin 2) : gridInput.readMemValue .real "x" j.val = some (xs2 j) := by
  fin_cases j <;> rfl

private theorem gridInput_dy (j : Fin 2) : gridInput.readMemValue .real "dy" j.val = some (dys2 j) := by
  fin_cases j <;> rfl

example :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_forward "x" "out").toAlgKernel
      ⟨[2]⟩ gridInput final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary (Source.gelu_forward "x" "out").toAlgKernel
      ⟨[2]⟩ gridInput sFinal →
    sFinal.mem "out" 0 = MemCell.of .real (some 0) ∧
    sFinal.readMemValue .real "out" 1 = some (forward 1) ∧
    sFinal.mem "out" 2 = gridInput.mem "out" 2 ∧
    sFinal.mem "other" 0 = gridInput.mem "other" 0 := by
  obtain ⟨hex, hall⟩ := forward_grid "x" "out" 2 gridInput xs2 gridInput_x
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨hmem, hout, hframe⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, hframe "out" 2 (Or.inr (by decide)),
    hframe "other" 0 (Or.inl (by decide))⟩
  · have h0 := hmem ⟨0, by decide⟩
    simpa [xs2, forward_eq] using h0
  · simpa [xs2] using hout ⟨1, by decide⟩

example :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_backward "x" "dy" "dx").toAlgKernel
      ⟨[2]⟩ gridInput final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary (Source.gelu_backward "x" "dy" "dx").toAlgKernel
      ⟨[2]⟩ gridInput sFinal →
    sFinal.mem "dx" 0 = MemCell.of .real (some 3) ∧
    sFinal.readMemValue .real "dx" 1 = some (backward 1 2) ∧
    sFinal.mem "out" 2 = gridInput.mem "out" 2 ∧
    sFinal.mem "other" 0 = gridInput.mem "other" 0 := by
  obtain ⟨hex, hall⟩ :=
    backward_grid "x" "dy" "dx" 2 gridInput xs2 dys2 gridInput_x gridInput_dy
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨hmem, hdx, hframe⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, hframe "out" 2 (Or.inl (by decide)),
    hframe "other" 0 (Or.inl (by decide))⟩
  · have h0 := hmem ⟨0, by decide⟩
    norm_num [xs2, dys2, backward, normalCdf] at h0
    exact h0
  · simpa [xs2, dys2] using hdx ⟨1, by decide⟩

#axiomsClean forward_projects
#axiomsClean backward_projects
#axiomsClean forward_hasDerivAt
#axiomsClean backward_eq_deriv
#axiomsClean tanhApprox_ne_forward
#axiomsClean pytorch_tanh_not_exact
#axiomsClean tanh_not_exact
#axiomsClean forward_exec
#axiomsClean backward_exec
#axiomsClean forward_grid
#axiomsClean backward_grid

end VeriTile.Bench.NanoGPT.GELU.Tests
