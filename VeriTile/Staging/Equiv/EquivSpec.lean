import VeriTile.Equiv.Judgment
import VeriTile.Staging.Dist.JudgmentSpec

/-! Remaining V0.1 staging declarations. The signed output judgments and their structural proofs live in VeriTile.Equiv.Judgment. -/
namespace VeriTile.Equiv
open Triton Dist
noncomputable section

/-- Signed (V1 fs-4, #1249). Kept out of the V0.1 freeze (#236) until #48 and #49 settled `Completes` and `DataRace`; `Completes` was signed in list bv (PR #1044) and `DataRace` is a frozen definition under it.
Used by: tests/lean/equiv/EquivSpecStubs; planned for #244. U3(b)'s stronger pairwise comparison, for the counterexample client. -/
def PairwiseOutputs (x : Launch P) (y : Launch Q) (s : DistState) (observe : (Addr → MemCell) → O) : Prop :=
  ∀ a b, CompleteOutput x s observe a → CompleteOutput y s observe b → a = b

/-- Signed (V1 fs-4, #1249). Kept out of the V0.1 freeze (#236) until #48 and #49 settled `Completes` and `DataRace`; `Completes` was signed in list bv (PR #1044) and `DataRace` is a frozen definition under it.
Used by: tests/lean/equiv/EquivSpecStubs; planned for #244. When each launch can complete, universal pairwise
agreement is precisely equal result sets with a unique output. Set equality
makes the choice of the left set in the uniqueness clause immaterial. -/
theorem pairwise_iff_distEquiv_unique (x : Launch P) (y : Launch Q) (s : DistState)
    (observe : (Addr → MemCell) → O) (cx : Completes x s) (cy : Completes y s) :
    PairwiseOutputs x y s observe ↔
      DistEquiv x y s observe ∧ ∃! out, CompleteOutput x s observe out := by
  obtain ⟨xs,xf,xrun,xdone,_⟩ := cx
  obtain ⟨ys,yf,yrun,ydone,_⟩ := cy
  have left : CompleteOutput x s observe (observe xf.mem.cell) := ⟨xs,xf,xrun,xdone,rfl⟩
  have right : CompleteOutput y s observe (observe yf.mem.cell) := ⟨ys,yf,yrun,ydone,rfl⟩
  constructor
  · intro pair
    refine ⟨fun out => ⟨fun h => ?_,fun h => ?_⟩,?_⟩
    · exact (pair _ _ h right) ▸ right
    · exact (pair _ _ left h) ▸ left
    · exact ⟨_,left,fun out h => (pair _ _ h right).trans (pair _ _ left right).symm⟩
  · rintro ⟨eqv,out,_,unique⟩ a b ha hb
    exact (unique a ha).trans (unique b ((eqv b).mpr hb)).symm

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
