import VeriTile.Staging.Dist.StepComm
import VeriTile.Dist.Roster

/-! Audit probe: the premises of the repaired C1 are jointly satisfiable with a real
two-step run (two CTAs, one idle segment each), so the proved theorem is not vacuous. -/
namespace VeriTile.Tests.FrozenStepComm
open VeriTile.Dist VeriTile.Triton

def a := Agent.cta ⟨0,[0]⟩
def b := Agent.cta ⟨0,[1]⟩
theorem ab : a ≠ b := by decide

def canonical : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

def idle (u : Agent) : Segment := ⟨u,some,fun _ => ∅,fun _ => ∅⟩

theorem idle_sound (u : Agent) : (idle u).FootprintSound := by
  constructor
  · intro s t run; cases run; intro _ _; rfl
  · intro s t run; cases run
    exact ⟨⟨s.view u,(s.setView_view u).symm⟩,fun _ _ _ => rfl⟩
  · intro s t _ same
    refine ⟨rfl,rfl,?_⟩; intro z run; cases run
    exact ⟨t,rfl,fun _ h => h.elim,same⟩

def launch : Launch Unit where
  program u := ⟨fun _ => idle u,fun _ _ => .finish⟩
  start u := if u = a ∨ u = b then some () else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := canonical

def Inv (f : Config Unit) : Prop :=
  f.pending = [] ∧ (∀ x ∈ f.history, ∃ u, x = .segment u ∅ ∅) ∧
  ∀ u c, f.pc u = some c → c = .ready ()

theorem inv_step {s t : Config Unit} {c : Choice} (inv : Inv s) (mv : step launch s c t) : Inv t := by
  obtain ⟨pend,hist,pcs⟩ := inv
  cases mv with
  | @segment u pc seg mem atPC code owner access success =>
    subst code
    refine ⟨pend,?_,?_⟩
    · intro x hx
      rcases List.mem_append.1 hx with hx | hx
      · exact hist x hx
      · exact ⟨u,List.mem_singleton.1 hx⟩
    · intro v c hc
      by_cases e : v = u
      · subst e; simp [launch,Next.cursor] at hc
      · dsimp only at hc; rw [Function.update_of_ne e] at hc; exact pcs v c hc
  | fire atPC _ _ => cases pcs _ _ atPC
  | deliver outstanding _ _ _ _ _ _ => simp [pend] at outstanding

theorem inv_run {s t : Config Unit} {cs : Schedule} (run : Run launch s cs t) (inv : Inv s) : Inv t := by
  induction run with
  | nil => exact inv
  | cons mv _ ih => exact ih (inv_step inv mv)

theorem inv_initial (σ : DistState) : Inv (launch.initial σ) := by
  refine ⟨rfl,by simp [Launch.initial],?_⟩
  intro u c hc
  simp only [Launch.initial,Option.map_eq_some_iff] at hc
  obtain ⟨_,_,rfl⟩ := hc; rfl

theorem sound : SoundLaunch launch := by
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro u _; exact idle_sound u
  · intro u c active isC
    by_cases h : u = a ∨ u = b
    · rcases h with rfl | rfl <;> (cases isC; rfl)
    · simp [launch,h] at active
  · intro u pc s h es k e; change Next.finish = _ at e; cases e
  · intro s cs f run x hx y hy u px py
    obtain ⟨v,rfl⟩ := (inv_run run (inv_initial s)).2.1 x hx
    obtain ⟨w,rfl⟩ := (inv_run run (inv_initial s)).2.1 y hy
    cases px; cases py
    exact Or.inl (StepComm.within_refl _)
  · intro s cs f run x hx y hy c g t ox oy u w px py
    obtain ⟨v,rfl⟩ := (inv_run run (inv_initial s)).2.1 x hx
    obtain ⟨z,rfl⟩ := (inv_run run (inv_initial s)).2.1 y hy
    cases px; cases py; cases ox; cases oy; rfl
  · -- #818 B: both idle segments finish without an emission.
    exact Launch.BarrierFree.rosters fun x ⟨_,_,_,_,_,_,e,_⟩ => by change Next.finish = _ at e; cases e

def mid (σ : DistState) : Config Unit :=
  { mem := σ, history := [.segment a ∅ ∅], pending := [],
    pc := Function.update (launch.initial σ).pc a none }
def fin (σ : DistState) : Config Unit :=
  { mem := σ, history := [.segment a ∅ ∅,.segment b ∅ ∅], pending := [],
    pc := Function.update (mid σ).pc b none }

theorem stepA (σ : DistState) : step launch (launch.initial σ) (.agent a) (mid σ) :=
  step.segment (l := launch) (s := launch.initial σ) (a := a) (pc := ()) (by simp [Launch.initial,launch])
    rfl rfl (by intro p hp; simp [launch,idle] at hp) rfl

theorem stepB (σ : DistState) : step launch (mid σ) (.agent b) (fin σ) :=
  step.segment (l := launch) (s := mid σ) (a := b) (pc := ())
    (by simp [mid,Launch.initial,launch,Function.update_of_ne ab.symm])
    rfl rfl (by intro p hp; simp [launch,idle] at hp) rfl

theorem forward (σ : DistState) : Run launch (launch.initial σ) [.agent a,.agent b] (fin σ) :=
  .cons (stepA σ) (.cons (stepB σ) (.nil _))

def res (u : Agent) : Resources := ⟨{u},∅,∅,∅,∅⟩

theorem reserve (σ : DistState) (u : Agent) (h : u = a ∨ u = b) :
    Reserves launch (launch.initial σ) (.agent u) (res u) := by
  have pcu : (launch.initial σ).pc u = some (.ready ()) := by simp [Launch.initial,launch,h]
  simp only [Reserves,pcu]
  exact ⟨rfl,by simp [launch,idle],by simp [launch,idle]⟩

theorem separate : Independent (res a) (res b) := by
  simp [Independent,res]; decide

/-- The repaired theorem applied to a real run: all premises hold together. -/
theorem commutingSteps (σ : DistState) : ∃ swapped, Run launch (launch.initial σ) [.agent b,.agent a] swapped ∧
    swapped.mem = (fin σ).mem ∧ swapped.pc = (fin σ).pc :=
  VeriTile.Dist.step_comm_canonical_reachable sound (fun _ _ _ => rfl) (.nil _) (forward σ)
    (res a) (res b) (reserve σ a (.inl rfl)) (reserve σ b (.inr rfl)) separate

#print axioms sound
#print axioms forward
#print axioms commutingSteps
end VeriTile.Tests.FrozenStepComm

#print axioms VeriTile.Dist.step_comm_canonical_reachable
