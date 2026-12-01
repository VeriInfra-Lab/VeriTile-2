import VeriTile.Meta.StatementAudit
import bench.nanogpt.layernorm.Spec
import bench.nanogpt.layernorm.triton.RowKernels
import bench.nanogpt.layernorm.triton.AffineKernel

open VeriTile.Bench.NanoGPT.LayerNorm

-- Omitting the only scheduled row leaves the output at zero while beta is two.
example :
    let s : VeriTile.Triton.BlockState := { (default : VeriTile.Triton.BlockState) with
        mem := fun r _ => .real (if r = ("beta" : VeriTile.Triton.RegionName) then 2 else 0) }
    runRows (m := 1) 1 [] s = some s ∧
      s.readMem "y" 0 ≠ affine (n := 1) (fun _ => 0) (fun _ => 0) (some (fun _ => 2)) 0 := by
  dsimp [runRows, affine]
  refine ⟨rfl, ?_⟩
  simp only [mul_zero, zero_add]
  change (0 : ℝ) ≠ 2
  norm_num

-- GPT-2 small: 768 logical features fit in a masked 1024-lane block.
example (x w dy h : Row 768) (b : Option (Row 768)) :
    HasDerivAt (fun t => ∑ i, dy i * maskedForward 1024 (fun j => x j + t * h j) w b i)
      (∑ i, maskedDX 1024 x w dy i * h i) 0 :=
  maskedInputDerivative (by decide) (by decide) x w dy h b

-- Batch of 35: the two chunks cover three rows in the second chunk.
example (x dy : Fin 35 → Row 7) (i : Fin 7) :
    affineGradients 2 32 8 x dy Bool.false i = (weightGrad x dy i, none) :=
  affineGradients_correct (by decide) (by decide) x dy Bool.false i

example (x dy : Fin 35 → Row 7) (i : Fin 7) :
    affineGradients 2 32 8 x dy Bool.true i = (weightGrad x dy i, some (biasGrad dy i)) :=
  affineGradients_correct (by decide) (by decide) x dy Bool.true i

#axiomsClean fusedForward_correct
#axiomsClean forwardGrid_correct
#axiomsClean optionalForward_run
#axiomsClean inputGrad_correct
#axiomsClean weightGrad_correct
#axiomsClean biasGrad_correct
#axiomsClean dropping_mean_fails
#axiomsClean maskedSum_eq
#axiomsClean saved_statistics
#axiomsClean maskedForward_correct
#axiomsClean maskedDX_correct
#axiomsClean chunkedSum_eq
#axiomsClean affineGradients_correct
#axiomsClean maskedInputDerivative

open VeriTile.Triton in
private def lastFeature : BlockState :=
  { (default : BlockState) with
    mem := fun r k => .real (if r = "b" ∧ k = 767 then 11 else if r = "y" then 99 else 0) }

-- The last live lane changes its old output (99) to the actual bias (11).
open VeriTile.Triton in
example : (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 768 1024 Bool.true).eraseDType.toAlgKernel
    lastFeature).map (fun t => t.readMem "y" 767) = some 11 := by
  have h := forward768_exec lastFeature Bool.true ⟨767, by decide⟩
  simpa only [affine, show lastFeature.pids 0 = 0 by rfl, Nat.zero_mul, Nat.zero_add,
    show lastFeature.readMem "w" 767 = 0 by rfl, mul_zero, zero_add] using h

open VeriTile.Triton in
example : (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 768 1024 Bool.false).eraseDType.toAlgKernel
    lastFeature).map (fun t => t.readMem "y" 767) = some 0 := by
  have h := forward768_exec lastFeature Bool.false ⟨767, by decide⟩
  simpa only [affine, show lastFeature.pids 0 = 0 by rfl, Nat.zero_mul, Nat.zero_add,
    show lastFeature.readMem "w" 767 = 0 by rfl, mul_zero, zero_add] using h

#axiomsClean forward_exec
#axiomsClean forward768_exec
#axiomsClean forwardStats_exec
#axiomsClean backwardX_exec

#axiomsClean AffineExec.backward_affine_exec

namespace VeriTile.Bench.NanoGPT.LayerNorm.Tests
open VeriTile.Triton
noncomputable section

private def xRow (j : Fin 2) : ℝ := if j.val = 0 then -1 else 1
private def demoState : BlockState := { (default : BlockState) with
  pids := fun _ => 0
  mem := fun p offset => .real (if p = ("x" : RegionName) then xRow ⟨offset % 2, by omega⟩
    else if p = ("dy" : RegionName) then ((offset / 2 + 1 : Nat) : ℝ)
    else if p = ("mean" : RegionName) then mean xRow
    else if p = ("rstd" : RegionName) then invStd xRow else 7) }

-- Three rows occupy two chunks of two lanes. The last lane is masked.
example (bias : Bool) : ∃ u, exec
      (Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" 3 2 2 2 bias).eraseDType.toAlgKernel demoState = some u ∧
    u.readMem "dwOut" 0 = weightGrad (m := 3) (fun _ => xRow) (fun r _ => (r.val + 1 : Nat)) 0 ∧
    u.readMem "dbOut" 0 = (if bias then 6 else 7) := by
  obtain ⟨u, h, w, b⟩ := AffineExec.backward_affine_exec (m := 3) (n := 2) (tile := 2) (chunks := 2)
    (by decide) bias demoState (fun _ => xRow) (fun r _ => (r.val + 1 : Nat)) 0 rfl
    (by intro r j; fin_cases r <;> fin_cases j <;> rfl) (by intro r j; fin_cases r <;> fin_cases j <;> rfl)
    (by intro r; rfl) (by intro r; rfl)
  refine ⟨u,h,w,?_⟩
  change u.readMem "dbOut" 0 =
    (if bias then biasGrad (m := 3) (n := 2) (fun r _ => (r.val + 1 : Nat)) 0 else demoState.readMem "dbOut" 0) at b
  rw [b]
  cases bias
  · rfl
  · norm_num [biasGrad, Fin.sum_univ_three]

end
end VeriTile.Bench.NanoGPT.LayerNorm.Tests
