/- Negative examples for C2 (S4.6, #52): a wait on a non-monotone flag can be
disabled again, and an equality wait can be disabled even by adds. Each
hypothesis of `wait_enabled_mono` and `threshold_stays_enabled` is refuted by
dropping it. The state-level launch is `tests/lean/dist/AtomicSetRuns.lean`:
two CTAs each set one word, so the later set can lower it. -/
import VeriTile.Dist.WaitMonotone
import tests.lean.dist.AtomicSetRuns

namespace VeriTile.Tests.WaitMonotone
open VeriTile.Dist
open VeriTile.Triton (MemCell)

/-! ## Trace level: `wait_enabled_mono` -/

def flag : Addr := ⟨.global 0, "flag", 0⟩
def raise : Agent × Event := (.cta ⟨0, [0]⟩, .bump ⟨.word flag, .set, 1, .plain⟩)
def lower : Agent × Event := (.cta ⟨0, [1]⟩, .bump ⟨.word flag, .set, 0, .plain⟩)
def incr : Agent × Event := (.cta ⟨0, [0]⟩, .bump ⟨.word flag, .add, 1, .plain⟩)
def zero : Counter → Nat := fun _ => 0

/-- A `ge 1` wait on the flag holds after `raise` and fails after `lower`. -/
theorem flag_disabled :
    Cmp.ge.holds ((Counter.word flag).value zero [raise]) 1 ∧
    ¬ Cmp.ge.holds ((Counter.word flag).value zero [raise, lower]) 1 := by
  simp [Counter.value, raise, lower, zero, Cmp.holds, Event.bump?, SignalOp.apply]

/-- The flag's sets are not monotone, so `wait_enabled_mono` does not apply. -/
theorem flag_not_monotone : ¬ (Counter.word flag).SetsMonotone zero [raise, lower] := by
  intro mono
  have := mono [raise] lower [] _ rfl rfl rfl rfl
  simp [Counter.value, raise, zero, Event.bump?, SignalOp.apply] at this

/-- Mutation: `wait_enabled_mono` without its `monotone` hypothesis is false. -/
theorem wait_enabled_mono_needs_monotone :
    ¬ ∀ (init : Counter → Nat) (c : Counter) (n : Nat) (pre post : Trace),
      pre <+: post → Cmp.ge.holds (c.value init pre) n → Cmp.ge.holds (c.value init post) n :=
  fun claim => flag_disabled.2
    (claim zero (.word flag) 1 [raise] [raise, lower] ⟨[lower], rfl⟩ flag_disabled.1)

/-- Mutation: an `eq` wait is disabled by a second add, although the counter
only increases. -/
theorem eq_wait_disabled :
    (Counter.word flag).SetsMonotone zero [incr, incr] ∧
    Cmp.eq.holds ((Counter.word flag).value zero [incr]) 1 ∧
    ¬ Cmp.eq.holds ((Counter.word flag).value zero [incr, incr]) 1 := by
  refine ⟨?_, by simp [Counter.value, incr, zero, Cmp.holds, Event.bump?, SignalOp.apply]⟩
  intro pre x post b split bump _ set
  have : x = incr := by
    rcases pre with _ | ⟨y, _ | ⟨z, rest⟩⟩ <;> simp at split
    · exact split.1.symm
    · exact split.2.1.symm
  subst this
  simp [incr, Event.bump?] at bump
  subst bump
  cases set

theorem wait_enabled_mono_needs_ge :
    ¬ ∀ (init : Counter → Nat) (c : Counter) (n : Nat) (pre post : Trace),
      pre <+: post → c.SetsMonotone init post →
      Cmp.eq.holds (c.value init pre) n → Cmp.eq.holds (c.value init post) n :=
  fun claim => eq_wait_disabled.2.2
    (claim zero (.word flag) 1 [incr] [incr, incr] ⟨[incr], rfl⟩ eq_wait_disabled.1 eq_wait_disabled.2.1)

/-! ## State level: `threshold_stays_enabled` -/

open VeriTile.Tests.AtomicSetRuns (launch choices first second word atomicSetSchedules)

def putCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- The word starts at 5; both CTAs then set it, to 2 and to 1. -/
def five : DistState := (DistState.single default).putCell word (.of .nat 5)

/-- A `ge 5` threshold holds at the initial configuration and fails at the
end of a complete run: the sets lower the word. -/
theorem threshold_disabled :
    ∃ g, Run (launch putCellWrites) ((launch putCellWrites).initial five)
        (choices second ++ choices first) g ∧
      ((launch putCellWrites).initial five).count? (launch putCellWrites).initialCount (.word word) = some 5 ∧
      g.count? (launch putCellWrites).initialCount (.word word) = some 1 := by
  obtain ⟨_, g, _, run, _, _, _, _, _, last, _⟩ := atomicSetSchedules putCellWrites five
  refine ⟨g, run, ?_, ?_⟩
  · simp [Machine.count?, Launch.initial, five]
  · simp [Machine.count?, last]

/-- The launch does not satisfy `CountMonotone` for the word: otherwise
`threshold_stays_enabled` would keep the `ge 5` threshold. -/
theorem not_countMonotone : ¬ CountMonotone (launch putCellWrites) five (.word word) := by
  intro mono
  obtain ⟨g, run, seen, last⟩ := threshold_disabled
  obtain ⟨v, ge, found⟩ := threshold_stays_enabled (n := 5) mono (.nil _) run seen le_rfl
  rw [last] at found
  cases found
  omega

/-- Mutation: `threshold_stays_enabled` without its `CountMonotone` hypothesis is false. -/
theorem threshold_stays_enabled_needs_mono :
    ¬ ∀ {P : Type} {l : Launch P} {σ₀ : DistState} {c : Counter} {s t : Config P}
      {pre sched} {n old : Nat}, Run l (l.initial σ₀) pre s → Run l s sched t →
      s.count? l.initialCount c = some old → n ≤ old →
      ∃ v ≥ n, t.count? l.initialCount c = some v := by
  intro claim
  obtain ⟨g, run, seen, last⟩ := threshold_disabled
  obtain ⟨v, ge, found⟩ := claim (n := 5) (.nil _) run seen le_rfl
  rw [last] at found
  cases found
  omega

#print axioms wait_enabled_mono_needs_monotone
#print axioms wait_enabled_mono_needs_ge
#print axioms not_countMonotone
#print axioms threshold_stays_enabled_needs_mono

end VeriTile.Tests.WaitMonotone
