import VeriTile.Equiv.Judgment

/-! Rule soundness on a kernel fragment and the two rule judgments of V0.1
(#236), moved from staging by #242, which instantiates `RulesSound` for
reduction trees in `VeriTile.Equiv.Reorder`. -/
namespace VeriTile.Equiv
open Triton Dist
noncomputable section

/-- Signed (#236, V0.1). Used by: #242. The selected upstream rules imply numerical equality on
this fragment under this rounding model. The rules need not derive every
semantic equivalence. The output window observes only `.real` cells. -/
def RulesSound (fragment : KernelIO₁ → Prop) (rules : Spec.Assumptions ComputeStmt)
    (R : RoundingModel) : Prop :=
  ∀ {a b}, fragment a → fragment b → Spec.Equiv a b rules → KernelIO₁.Equiv a b R

/-- Signed (#236, V0.1). Proof: #242. Rule derivation implies the grid single-program contract. The output window observes only `.real` cells. -/
theorem grid_single_rules (sound : RulesSound F rules R) (ha : F a) (hb : F b)
    (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (GridSingle a b R) :=
  (grid_single_io a b R).mpr (sound ha hb derivation)

/-- Signed (#236, V0.1). Proof: #242. Rule derivation implies the distributed single-program contract. The output window observes only `.real` cells. -/
theorem dist_single_rules (sound : RulesSound F rules R) (ha : F a) (hb : F b)
    (w : CellWrites) (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (DistSingle a b R w) :=
  (dist_single_io a b R w).mpr (sound ha hb derivation)

end
end VeriTile.Equiv
