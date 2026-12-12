import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Judgment

/-! E.2 (#265). Replay a concrete branch of the S4 explorer and discharge the
universal output judgment with its actual final configuration. -/
namespace VeriTile.Dist.Eval
open Explore

variable {P : Type} {l : Launch P}

/-- The counterexamples here need only agent steps. A disabled choice,
a premature stop or an unfinished transfer with a completion rejects the replay. -/
def replay (X : Explorable l) : List Agent → Config P → Option (Config P)
  | [], s => if X.done s then some s else none
  | a :: rest, s => (X.move s a).bind (replay X rest)

theorem replay_sound (X : Explorable l) {s f : Config P} (w : X.Within s)
    {actors : List Agent} (h : replay X actors s = some f) :
    Run l s (actors.map Choice.agent) f ∧ Complete f := by
  induction actors generalizing s with
  | nil =>
    simp only [replay] at h
    split at h
    · cases h
      exact ⟨.nil _, (X.done_iff w).mp (by assumption)⟩
    · contradiction
  | cons a rest ih =>
    simp only [replay, Option.bind_eq_some_iff] at h
    obtain ⟨t, m, tail⟩ := h
    have mv := X.move_sound m
    obtain ⟨run, fin⟩ := ih (X.within_step w mv) tail
    exact ⟨.cons mv run, fin⟩

/-- Includes the witness schedule, so the failure cannot be due solely to
an unrelated safety obligation or an empty set of complete runs. -/
def Violates (l : Launch P) (σ : DistState) (cs : Schedule) (spec : Config P → Prop) : Prop :=
  ∃ f, Run l (l.initial σ) cs f ∧ Complete f ∧ ¬ spec f

theorem Violates.refutes {σ : DistState} {cs : Schedule} {spec : Config P → Prop}
    (bad : Violates l σ cs spec) : ¬ ImplementsAll l σ spec := by
  obtain ⟨f, run, fin, wrong⟩ := bad
  exact fun ok => wrong (ok.2 cs f run fin)

theorem replay_violates (X : Explorable l) (σ : DistState) (actors : List Agent)
    (read : Config P → Option Nat) {seen expected : Nat}
    (h : (replay X actors (l.initial σ)).bind read = some seen) (hne : seen ≠ expected) :
    Violates l σ (actors.map Choice.agent) (fun f => read f = some expected) := by
  obtain ⟨f, m, value⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨run, fin⟩ := replay_sound X (X.within_initial σ) m
  exact ⟨f, run, fin, fun good => hne (Option.some.inj (value.symm.trans good))⟩

end VeriTile.Dist.Eval
