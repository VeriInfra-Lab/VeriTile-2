import tests.lean.equiv.JudgmentClients
import tests.lean.equiv.CellJudgment
import VeriTile.Meta.StatementAudit

open VeriTile.Equiv VeriTile.Triton VeriTile.Dist
namespace VeriTile.Tests.Equiv.FrozenLaws
open private once twice save once_runs twice_runs from tests.lean.equiv.JudgmentClients
open VeriTile.Tests.JudgmentClients
noncomputable section

private def outWord (m : RegionName → Nat → MemCell) := (m "out" 0).readAs .nat

private def third : AlgKernel := ⟨[],["out"],[save 6,save 2,save 1]⟩
private theorem third_runs (s : BlockState) :
    execR .triv third s = some (((s.writeMemTyped .nat "out" 0 6).writeMemTyped .nat "out" 0 2).writeMemTyped .nat "out" 0 1) := by
  rw [execR_triv]; simp [exec,third,save,stepStmts,stepStmt]

/-- Three distinct store programs have the same attainable output. The middle
program really runs and observes 1; an observation of 2 is rejected. -/
theorem grid_laws (s : BlockState) :
    GridEquiv .triv once once .single .single s outWord ∧
    GridEquiv .triv twice once .single .single s outWord ∧
    GridEquiv .triv once third .single .single s outWord ∧
    GridOutput .triv twice .single s outWord (some 1) ∧
    ¬ GridOutput .triv third .single s outWord (some 2) := by
  have left := distinct_programs_grid s
  have right : GridEquiv .triv twice third .single .single s outWord := by
    intro v; simp [ambientOutput,twice_runs,third_runs,outWord,BlockState.writeMemTyped]
  refine ⟨GridEquiv.refl .triv once .single s outWord, GridEquiv.symm _ _ _ _ _ _ _ left,
    GridEquiv.trans _ _ _ _ _ _ _ _ _ left right,?_,?_⟩ <;>
    simp [ambientOutput,twice_runs,third_runs,outWord,BlockState.writeMemTyped]

/-- The same programs run to completion in actual one-actor distributed
launches. A complete run observes 1 and no complete run of the last program
observes its temporary 2. -/
theorem dist_laws (s : BlockState) (w : CellWrites) :
    let launch := fun k => singleLaunch w .triv k s
    let init := singleInitial s
    let observe := fun cells => outWord (rankZeroMemory cells)
    DistEquiv (launch once) (launch once) init observe ∧
    DistEquiv (launch twice) (launch once) init observe ∧
    DistEquiv (launch once) (launch third) init observe ∧
    CompleteOutput (launch twice) init observe (some 1) ∧
    ¬ CompleteOutput (launch third) init observe (some 2) := by
  dsimp only
  have left := distinct_programs_dist w s
  have right : DistEquiv (singleLaunch w .triv twice s) (singleLaunch w .triv third s)
      (singleInitial s) (fun cells => outWord (rankZeroMemory cells)) := by
    intro v; rw [oneActorOutputs w (twice_runs s) outWord,oneActorOutputs w (third_runs s) outWord]
    simp [outWord,BlockState.writeMemTyped]
  refine ⟨DistEquiv.refl _ _ _,DistEquiv.symm _ _ _ _ left,
    DistEquiv.trans _ _ _ _ _ left right,?_,?_⟩
  · rw [oneActorOutputs w (twice_runs s) outWord]; rfl
  · rw [oneActorOutputs w (third_runs s) outWord]; simp [outWord,BlockState.writeMemTyped]

open CellExamples
open private storeStructural from tests.lean.equiv.CellJudgment
/-- Both signed rules operate on the nonempty real-store fragment and its
unconditional structural derivation. At each admissible input both distinct
kernels return with the output frame; their numerical observations agree. -/
theorem signed_rules (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0,saveR 7]) R (GridSingle _ _ R) ∧
    AtSingleIO (mk [saveR 7]) (mk [saveR 0,saveR 7]) R (DistSingle _ _ R w) := by
  have sound : RulesSound (pair (mk [saveR 7]) (mk [saveR 0,saveR 7]))
      [entry [saveR 7] [saveR 0,saveR 7]] R :=
    fun ha hb d => (good_rule_sound_cell R ha hb d).toEquiv
  exact ⟨grid_single_rules sound (Or.inl rfl) (Or.inr rfl) (storeStructural _),
    dist_single_rules sound (Or.inl rfl) (Or.inr rfl) w (storeStructural _)⟩

/-- Instantiate both signed rules on the real one-cell output window. Both
source programs return a raw real 7 inside the actual allocated frame. -/
theorem rules_readback (R : RoundingModel) (w : CellWrites) :
    ∃ (c : IOCase (mk [saveR 7]) (mk [saveR 0,saveR 7])) (l r : BlockState),
      c.run R (mk [saveR 7]) = some l ∧ c.run R (mk [saveR 0,saveR 7]) = some r ∧
      cellWindow c l.mem ⟨0,Nat.one_pos⟩ = MemCell.real 7 ∧
      cellWindow c r.mem ⟨0,Nat.one_pos⟩ = MemCell.real 7 ∧
      c.frame (mk [saveR 7]) l ∧ c.frame (mk [saveR 0,saveR 7]) r ∧
      GridSingle _ _ R c ∧ DistSingle _ _ R w c := by
  obtain ⟨c,l,r,left,right,vl,vr⟩ := window_is_7 R
  obtain ⟨⟨l',hl,fl⟩,⟨r',hr,fr⟩,grid⟩ := (signed_rules R w).1 c
  have eql := Option.some.inj (left.symm.trans hl)
  have eqr := Option.some.inj (right.symm.trans hr)
  subst l'; subst r'
  exact ⟨c,l,r,left,right,vl,vr,fl,fr,grid,((signed_rules R w).2 c).2.2⟩

#axiomsClean rules_readback
#axiomsClean grid_laws
#axiomsClean dist_laws
#axiomsClean signed_rules
end
end VeriTile.Tests.Equiv.FrozenLaws
