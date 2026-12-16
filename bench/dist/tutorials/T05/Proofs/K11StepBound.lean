import bench.dist.tutorials.T05.Proofs.BarrierSpec
import VeriTile.Dist.FiniteRuns

/-! #1786. A bound for every prefix of the quoted K11 launch. -/

namespace VeriTile.Bench.T05.BarrierSpec
open VeriTile.Dist
open private K11BarrierInv K11BarrierInv.preInv K11BarrierInv.laneInv K11BarrierInv.histOwn
  K11BarrierInv.pending K11BarrierInv.live k11BarrierInv_initial k11BarrierInv_step groupEntries
  groupEntries_take_prefix from bench.dist.tutorials.T05.Proofs.BarrierSpec

private abbrev Worker (n : Nat) := Fin n × Option (Fin 128)

private def agent {n : Nat} : Worker n → Agent
  | (r, none) => preAgent r.val
  | (r, some t) => laneAgent r.val t.val

private def issuedCount {n : Nat} (s : Config (K11BarrierState n)) (a : Agent) : Nat :=
  (s.trace.filter (fun y => decide (y.1 = a))).length

/-- At most eight trace entries per lane, including the two wait/set pairs.
Charging each entry as if it were its own group gives a conservative bound. -/
private theorem count_le {n : Nat} {s : Config (K11BarrierState n)}
    (inv : K11BarrierInv n s) (i : Worker n) : issuedCount s (agent i) ≤ 8 := by
  rcases i with ⟨r, _ | t⟩
  · obtain ⟨j, _, tr, _⟩ := K11BarrierInv.preInv inv r
    unfold issuedCount
    rw [agent, tr]
    refine le_trans (groupEntries_take_prefix _ _).length_le ?_
    simp [groupEntries]
  · obtain ⟨j, _, tr, _⟩ := K11BarrierInv.laneInv inv r t
    unfold issuedCount
    rw [agent, tr]
    refine le_trans (groupEntries_take_prefix _ _).length_le ?_
    unfold laneFullGroups k11ExpectedGroups
    split <;> simp [groupEntries]

private def credit {P} : Option (Cursor P) → Nat
  | some (.ready _) => 1
  | _ => 0

private def budget {n : Nat} (s : Config (K11BarrierState n)) (i : Worker n) : Nat :=
  2 * (8 - issuedCount s (agent i)) + credit (s.pc (agent i))

private theorem fired_history {P} {a : Agent} {l : Launch P} {s f : Machine} {xs vs}
    (g : FireGroup l a s xs f vs) :
    f.history = s.history ++ xs.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

private theorem budget_step {n : Nat} {w : CellWrites}
    {s u : Config (K11BarrierState n)} {ch}
    (inv : K11BarrierInv n s) (st : step (k11BarrierLaunch n w) s ch u) :
    ∑ i, budget u i < ∑ i, budget s i := by
  have live (a : Agent) (ha : (s.pc a).isSome) : ∃ i : Worker n, agent i = a := by
    rcases K11BarrierInv.live inv a ha with ⟨r,rfl⟩ | ⟨r,t,rfl⟩
    · exact ⟨(r,none),rfl⟩
    · exact ⟨(r,some t),rfl⟩
  have after := k11BarrierInv_step inv st
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    obtain ⟨i, hi⟩ := live a (by simp [atPC])
    apply Finset.sum_lt_sum
    · intro j _
      by_cases h : agent j = a
      · simp only [budget, h, issuedCount, Machine.trace, List.filterMap_append,
          List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil,
          Function.update_apply, atPC]
        cases ((k11BarrierLaunch n w).program a).next pc s.mem <;> simp [Next.cursor,credit]
      · simp [budget, issuedCount, Machine.trace, Occurrence.event?, Function.update_of_ne h]
    · refine ⟨i, Finset.mem_univ _, ?_⟩
      simp only [budget, hi, issuedCount, Machine.trace, List.filterMap_append,
        List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil,
        Function.update_apply, atPC]
      cases ((k11BarrierLaunch n w).program a).next pc s.mem <;> simp [Next.cursor,credit]
  | @fire a h t k final values atPC owned events =>
    obtain ⟨i, hi⟩ := live a (by simp [atPC])
    have hh := fired_history events
    have ha : h.actor = a :=
      (K11BarrierInv.histOwn after (.issued a h) (by change _ ∈ final.history; simp [hh])).1 a rfl
    have grow (b : Agent) :
        (final.trace.filter (fun y => decide (y.1 = b))).length =
          issuedCount s b + (if a = b then 1 else 0) +
          (((t.map (.issued a)).filterMap Occurrence.event?).filter
            (fun y => decide (y.1 = b))).length := by
      by_cases hab : a = b <;>
        simp [issuedCount, Machine.trace, hh, Occurrence.event?, ha, hab, Nat.add_assoc, Nat.add_comm 1]
    have decrease (j : Worker n) (hj : agent j = a) :
        2 * (8 - (final.trace.filter (fun y => decide (y.1 = agent j))).length) +
          credit (Function.update s.pc a (some (.ready (k values))) (agent j)) < budget s j := by
      have le := count_le after j
      unfold issuedCount at le
      simp only [budget, hj, Function.update_apply, atPC, credit, grow, ↓reduceIte] at le ⊢
      omega
    apply Finset.sum_lt_sum
    · intro j _
      by_cases hj : agent j = a
      · exact (decrease j hj).le
      · simp only [budget, issuedCount, Function.update_of_ne hj]
        rw [grow]
        unfold issuedCount
        omega
    · exact ⟨i, Finset.mem_univ _, decrease i hi⟩
  | deliver queue =>
    rw [K11BarrierInv.pending inv] at queue
    simp at queue

/-- The signed K11 launch has one host agent and 128 lanes at each rank.
Each segment consumes one ready cursor. A firing group adds at least one
trace entry and restores one ready cursor. No delivery is possible. -/
theorem k11BarrierLaunch_step_bound (n : Nat) (w : CellWrites) (s : DistState)
    {cs f} (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) cs f) :
    cs.length ≤ n * 129 * 17 := by
  let initial := (k11BarrierLaunch n w).initial s
  apply le_trans (b := ∑ i, budget initial i)
  · refine Run.length_le_of_decreasing
      (fun u k => K11BarrierInv n u ∧ k = ∑ i, budget u i) ?_ run
      ⟨k11BarrierInv_initial n w s, rfl⟩
    rintro c k ch d ⟨inv, rfl⟩ mv
    exact ⟨_, budget_step inv mv, k11BarrierInv_step inv mv, rfl⟩
  · calc
      _ ≤ ∑ _ : Worker n, 17 := by
        refine Finset.sum_le_sum fun i _ => ?_
        have h : credit (initial.pc (agent i)) ≤ 1 := by unfold credit; split <;> decide
        unfold budget
        omega
      _ = _ := by simp [Worker, Fintype.card_prod, Fintype.card_option]

#axiomsClean count_le
#print_trust_assumptions count_le
#axiomsClean fired_history
#print_trust_assumptions fired_history
#axiomsClean budget_step
#print_trust_assumptions budget_step
#axiomsClean k11BarrierLaunch_step_bound
#print_trust_assumptions k11BarrierLaunch_step_bound
end VeriTile.Bench.T05.BarrierSpec
