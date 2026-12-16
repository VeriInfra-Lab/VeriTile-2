import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! Conservatively reserve the rank-local partial-sum scratch space at
every outer segment of its owning CTA. Both footprint sets include it.
The scratch is private to the compiled scan and is not copied out. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton
noncomputable section

def reserve (a : Agent) : Set Addr :=
  {q | q.region = "partial_sum" ∧ ∃ r : Nat, a = .cta ⟨r,[0]⟩ ∧ q.space = .global r}

def widen : Occurrence → Occurrence
  | .segment a rs ws => .segment a (rs ∪ reserve a) (ws ∪ reserve a)
  | o => o

def wide (l : Launch Nat) : Launch Nat :=
  { l with program := fun a =>
    { l.program a with segment := fun i =>
      let sg := (l.program a).segment i
      {sg with reads := fun s => sg.reads s ∪ reserve a,
               writes := fun s => sg.writes s ∪ reserve a} } }

def liftMachine (m : Machine) : Machine := {m with history := m.history.map widen}
def liftCfg (s : Config Nat) : Config Nat := {s with history := s.history.map widen}

def ScratchFree (h : History) : Prop :=
  ∀ o ∈ h, ∀ p k m, o.access p k m → p.region ≠ "partial_sum"

def FlightFree (l : Launch Nat) : Prop :=
  ∀ init sc f, Run l (l.initial init) sc f → ∀ p : Addr, p.region = "partial_sum" → ¬ InFlight f.trace p

@[simp] theorem widen_event (x : Occurrence) : (widen x).event? = x.event? := by cases x <;> rfl
@[simp] theorem widen_prog (x : Occurrence) : (widen x).program? = x.program? := by cases x <;> rfl
@[simp] theorem widen_owner (x : Occurrence) : (widen x).owner = x.owner := by cases x <;> rfl
@[simp] theorem widen_trace (h : History) :
    (h.map widen).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  induction h <;> simp_all [List.filterMap_cons]
@[simp] theorem lift_trace (m : Machine) : (liftMachine m).trace = m.trace := widen_trace _
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
