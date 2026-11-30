import VeriTile.Equiv.Judgment
import VeriTile.Staging.Dist.JudgmentSpec

/-! Remaining V0.1 staging declarations. The signed output judgments and their structural proofs live in VeriTile.Equiv.Judgment. -/
namespace VeriTile.Equiv
open Triton Dist
noncomputable section

/-- Unsigned (#236): to be signed once Completes and DataRace are settled by #48 and #49.
Used by: #244. U3(b)'s stronger pairwise comparison, for the counterexample client. -/
def PairwiseOutputs (x : Launch P) (y : Launch Q) (s : DistState) (observe : (Addr → MemCell) → O) : Prop :=
  ∀ a b, CompleteOutput x s observe a → CompleteOutput y s observe b → a = b

/-- Unsigned (#236): to be signed once Completes and DataRace are settled by #48 and #49.
Used by: #244. When each launch can complete, universal pairwise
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
semantic equivalence. -/
def RulesSound (fragment : KernelIO₁ → Prop) (rules : Spec.Assumptions ComputeStmt)
    (R : RoundingModel) : Prop :=
  ∀ {a b}, fragment a → fragment b → Spec.Equiv a b rules → KernelIO₁.Equiv a b R

/-- Signed (#236, V0.1). Proof: #242. Rule derivation implies the grid single-program contract. -/
theorem grid_single_rules (sound : RulesSound F rules R) (ha : F a) (hb : F b)
    (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (GridSingle a b R) := sorry

/-- Signed (#236, V0.1). Proof: #242. Rule derivation implies the distributed single-program contract. -/
theorem dist_single_rules (sound : RulesSound F rules R) (ha : F a) (hb : F b)
    (w : CellWrites) (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (DistSingle a b R w) := sorry

/-- Carry safety and an actual completing execution on each side through a
segment replacement. Equality needs to hold only of owners, observed runs,
read/write footprints and continuations; source syntax may differ. -/
theorem DistEquiv.segment_congr (l : Launch P) (prog : Agent → AgentProgram P)
    (owner : ∀ a p, ((l.program a).segment p).agent = ((prog a).segment p).agent)
    (run : ∀ a p d, ((l.program a).segment p).run d = ((prog a).segment p).run d)
    (reads : ∀ a p d, ((l.program a).segment p).reads d = ((prog a).segment p).reads d)
    (writes : ∀ a p d, ((l.program a).segment p).writes d = ((prog a).segment p).writes d)
    (next : ∀ a p d, (l.program a).next p d = (prog a).next p d)
    (s : DistState) (observe : (Addr → MemCell) → O)
    (safe : Dist.Safe l s) (completes : Dist.Completes l s) :
    let other : Launch P := {l with program := prog}
    Dist.Safe l s ∧ Dist.Completes l s ∧ Dist.Safe other s ∧ Dist.Completes other s ∧
      DistEquiv l other s observe := by
  dsimp only
  rw [← launch_eq_of_segment_congr l prog owner run reads writes next]
  exact ⟨safe, completes, safe, completes, DistEquiv.refl l s observe⟩


end
end VeriTile.Equiv
