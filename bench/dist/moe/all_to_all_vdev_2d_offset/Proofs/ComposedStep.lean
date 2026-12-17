import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! Transfer a launch proof through a change to segment execution and the
following event. A successful new cut must realize the old one. Conversely,
the proof must establish success on every reachable old cut from the given
input. In particular a failed read check cannot silently discard a run. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist

structure Cut (a : Agent) (p : AgentProgram Nat) (pc : Nat) where
  exec : DistState → Option DistState
  next : DistState → Next Nat
  footprint : {p.segment pc with run := exec}.FootprintSound
  localNext : ∀ s t, DistState.AgreesOn ((p.segment pc).reads s) s t →
    DistState.SameLocal (p.segment pc).agent s t → next s = next t
  groups : ∀ s h t k, next s = .emitGroup h t k →
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a
  realize : ∀ s t, exec s = some t →
    (p.segment pc).run s = some t ∧ next s = p.next pc s

abbrev Cuts (l : Launch Nat) := ∀ a pc, Cut a (l.program a) pc

variable {l : Launch Nat} (c : Cuts l)

def install (l : Launch Nat) (c : Cuts l) : Launch Nat :=
  { l with program := fun a =>
    { segment := fun pc => {(l.program a).segment pc with run := (c a pc).exec}
      next := fun pc => (c a pc).next } }

/-- A domain obligation on the old launch, discharged by its table invariant. -/
def Enabled (s : DistState) : Prop :=
  ∀ sc f, Run l (l.initial s) sc f → ∀ a pc, f.pc a = some (.ready pc) →
    (c a pc).exec f.mem = ((l.program a).segment pc).run f.mem

private theorem fire_change {a : Agent} {m n : Machine} {xs vs}
    (p : Agent → AgentProgram Nat) (h : FireGroup l a m xs n vs) :
    FireGroup {l with program := p} a m xs n vs := by
  induction h with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    refine .cons access available ordered ?_ ih
    cases fire <;> constructor <;> assumption

theorem old_step {s t : Config Nat} {i} (h : step (install l c) s i t) : step l s i t := by
  cases h with
  | @segment a pc sg mem atPC code owner access success =>
    subst sg
    obtain ⟨ok, ne⟩ := (c a pc).realize _ _ success
    unfold install
    dsimp only
    rw [ne]
    exact .segment atPC rfl owner access ok
  | fire atPC owned events =>
    exact .fire atPC owned (fire_change (l := install l c) l.program events)
  | deliver out b cnt ord dis acc free =>
    exact .deliver out b cnt ord dis acc free

theorem old_run {s t : Config Nat} {sc} (h : Run (install l c) s sc t) : Run l s sc t := by
  induction h with
  | nil => exact .nil _
  | cons a _ ih => exact .cons (old_step c a) ih

theorem sound (h : SoundLaunch l) : SoundLaunch (install l c) where
  localNext a pc := (c a pc).localNext
  footprints a pc := (c a pc).footprint
  pidLength := h.pidLength
  groups a pc := (c a pc).groups
  nestedPath _ sc f run := h.nestedPath _ sc f (old_run c run)
  uniqueThreadPath _ sc f run := h.uniqueThreadPath _ sc f (old_run c run)
  rosters _ sc f run := h.rosters _ sc f (old_run c run)

variable {init : DistState}

theorem new_step (domain : Enabled c init) {sc s t i}
    (pre : Run l (l.initial init) sc s) (h : step l s i t) : step (install l c) s i t := by
  cases h with
  | @segment a pc sg mem atPC code owner access success =>
    subst sg
    have ok := (domain _ _ pre a pc atPC).trans success
    rw [← ((c a pc).realize _ _ ok).2]
    exact .segment (seg := ((install l c).program a).segment pc) atPC rfl owner access ok
  | fire atPC owned events =>
    exact .fire atPC owned (fire_change (install l c).program events)
  | deliver out b cnt ord dis acc free =>
    exact .deliver out b cnt ord dis acc free

private theorem snoc {s t u : Config Nat} {sc i} (p : Run l s sc t) (q : step l t i u) :
    Run l s (sc ++ [i]) u := by
  induction p with
  | nil => exact .cons q (.nil _)
  | cons h _ ih => exact .cons h (ih q)

theorem new_run (domain : Enabled c init) {sc s t rest}
    (pre : Run l (l.initial init) sc s) (h : Run l s rest t) :
    Run (install l c) s rest t := by
  induction h generalizing sc with
  | nil => exact .nil _
  | cons a _ ih => exact .cons (new_step c domain pre a) (ih (snoc pre a))

theorem safe (domain : Enabled c init) (h : Safe l init) : Safe (install l c) init := by
  refine ⟨sound c h.1, fun sc f run => h.2.1 sc f (old_run c run), ?_⟩
  intro sc f run fault
  have pre : Run l (l.initial init) sc f := old_run c run
  apply h.2.2 sc f pre
  rcases fault with ⟨a, cur, pc, stuck, bad⟩ | pending
  · refine .inl ⟨a, cur, pc, fun ⟨t, st⟩ => stuck ⟨t, new_step c domain pre st⟩, ?_⟩
    cases cur with
    | ready => trivial
    | waiting =>
      rintro ⟨own, xs, x, ys, mid, vs, eq, ev, b⟩
      exact bad ⟨own, xs, x, ys, mid, vs, eq, fire_change (install l c).program ev, b⟩
  · exact .inr pending

#axiomsClean safe

end VeriTile.Bench.AllToAllVdev2DOffset.Composed
