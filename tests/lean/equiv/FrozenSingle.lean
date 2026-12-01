import tests.lean.equiv.JudgmentBlindNat
open VeriTile VeriTile.Equiv VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.JudgmentBlindNat
namespace VeriTile.Tests.FrozenSingle

private def pairCase := c0 [saveR 7] [saveR 0, saveR 7]

/-- Both different programs run on the same genuine flat allocation and
overwrite the physical output with the same defined real 7. -/
def BothStoredSeven (R : RoundingModel) : Prop :=
  ∃ l r, pairCase.run R (mk [saveR 7]) = some l ∧
    pairCase.run R (mk [saveR 0, saveR 7]) = some r ∧
    l.mem A0.flat (A0.addr "y" 0) = MemCell.real 7 ∧
    r.mem A0.flat (A0.addr "y" 0) = MemCell.real 7

theorem bothStoredSeven (R : RoundingModel) : BothStoredSeven R := by
  have pid : (pairCase.alloc.flattenState pairCase.initial).pids 0 = 0 := rfl
  refine ⟨_,_,runR1 R A0 _ 7,runR2 R A0 _ 0 7,?_,?_⟩ <;>
    simp [BlockState.writeMem, A0, FlatAlloc.addr, pid]

theorem gridVisible (R : RoundingModel) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (GridSingle _ _ R) ∧ BothStoredSeven R :=
  ⟨(grid_single_io _ _ R).mpr (real_equiv R), bothStoredSeven R⟩

theorem distVisible (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingle _ _ R w) ∧ BothStoredSeven R :=
  ⟨(dist_single_io _ _ R w).mpr (real_equiv R), bothStoredSeven R⟩

#axiomsClean gridVisible
#axiomsClean distVisible
end VeriTile.Tests.FrozenSingle
