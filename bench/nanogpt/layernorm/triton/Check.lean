import bench.nanogpt.layernorm.Spec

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

#print axioms fusedForward_correct
#print axioms forwardGrid_correct
#print axioms optionalForward_run
#print axioms inputGrad_correct
#print axioms weightGrad_correct
#print axioms biasGrad_correct
#print axioms dropping_mean_fails
#print axioms maskedSum_eq
#print axioms saved_statistics
#print axioms maskedForward_correct
#print axioms maskedDX_correct
#print axioms chunkedSum_eq
#print axioms affineGradients_correct
#print axioms maskedInputDerivative
