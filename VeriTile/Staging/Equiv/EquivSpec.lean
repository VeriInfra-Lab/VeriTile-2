import VeriTile.Equiv.RulesSound
import VeriTile.Staging.Dist.JudgmentSpec

/-! Remaining V0.1 staging declarations. The signed output judgments and their structural proofs live in VeriTile.Equiv.Judgment; `RulesSound` and the two rule judgments live in VeriTile.Equiv.RulesSound (#242). -/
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

end
end VeriTile.Equiv
