import bench.dist.tutorials.T01.Proofs.Symbolic.Safety

/-! Detect actual wait firings on the compiled launch. The remaining-step
budget crosses every valid wait phase on the way to retirement. A segment,
delivery or step by another actor cannot make that crossing. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open ConsumerOutput (physicalWriter)
open SlotProtocol (Cursors Ordered)

variable {g : Cfg}

/-- In every completed run, every valid iteration of each CTA issued
the physical wait for its slot and generation. -/
theorem complete_wait_issued (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch g rd physicalWriter) ((hostLaunch g rd physicalWriter).initial initial) cs f)
    (hcomp : Complete f) (q : CTA g) {j : Nat} (hj : j < iterCount q) :
    Occurrence.issued (ctaAgent q) (waitEv rd q j) ∈ f.history := by
  let occ := Occurrence.issued (ctaAgent q) (waitEv rd q j)
  let bound := remaining q (.iter j .waitWait)
  suffices aux : ∀ {s : Config Cursor} {schedule : Schedule} {t : Config Cursor} {ph : CTA g → Phase},
      StateInv (g := g) rd initial s ph → Run (hostLaunch g rd physicalWriter) s schedule t →
      (bound ≤ remaining q (ph q) ∨ occ ∈ s.history) → Complete t → occ ∈ t.history by
    exact aux (stateInv_init rd hinit) run
      (Or.inl (by simp [bound, remaining, StepKind.ord]; omega)) hcomp
  intro s schedule t ph inv steps
  induction steps generalizing ph with
  | nil =>
    intro earlier done_
    rcases earlier with h | hit
    · have retired := done_.1 (ctaAgent q)
      rw [(inv.ctas q).2.1] at retired
      have hd : ph q = .done := by
        cases he : ph q with
        | done => rfl
        | entry => rw [he] at retired; cases retired
        | iter _ k => rw [he] at retired; cases k <;> simp [expectedPC] at retired
      rw [hd] at h
      simp [bound, remaining, StepKind.ord] at h
    · exact hit
  | @cons s u t c cs st _ ih =>
    intro earlier done_
    obtain ⟨ph', inv', q0, unchanged, dec⟩ := stateInv_step inv st
    refine ih inv' ?_ done_
    rcases earlier with h | hit
    · by_cases other : q ≠ q0
      · exact Or.inl (by rw [unchanged q other]; exact h)
      have hq : q = q0 := not_not.mp other
      subst q0
      by_cases still : bound ≤ remaining q (ph' q)
      · exact Or.inl still
      right
      have crossing : ph q = .iter j .waitWait :=
        phase_step_unique (inv.ctas q).1 hj (by change remaining q (ph q) = bound; omega)
      have parked := (inv.ctas q).2.1
      rw [crossing] at parked
      have changed : u.pc (ctaAgent q) ≠ s.pc (ctaAgent q) := by
        rw [(inv'.ctas q).2.1, (inv.ctas q).2.1]
        exact expectedPC_ne_of_remaining_dec dec
      cases st with
      | deliver => exact False.elim (changed rfl)
      | @segment a _ _ _ atPC _ _ _ _ =>
        have actor : ctaAgent q = a := by
          by_contra hne
          exact changed (Function.update_of_ne hne ..)
        rw [← actor, parked] at atPC
        cases atPC
      | @fire a _ _ _ _ _ atPC _ events =>
        have actor : ctaAgent q = a := by
          by_contra hne
          exact changed (Function.update_of_ne hne ..)
        subst a
        rw [parked] at atPC
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at atPC
        obtain ⟨rfl, rfl, _⟩ := atPC
        cases events with
        | cons _ _ _ _ rest =>
          cases rest with
          | nil => exact List.mem_append_right _ (List.mem_singleton_self _)
    · obtain ⟨ext, hext⟩ := st.keeps.1
      exact Or.inr (by rw [hext]; exact List.mem_append_left _ hit)

/-- The producer's remote slot-zero wait and its peer's matching consumer
wait both fire in the same completed fixture run for either wait reading.
Their thresholds are zero and one respectively. -/
theorem host_wait_witness (g : Cfg) (rd : DL.WaitReading) (r : Fin g.n) :
    ∃ cs f, Run (hostLaunch g rd physicalWriter)
      ((hostLaunch g rd physicalWriter).initial (hostState g)) cs f ∧
      Complete f ∧ nextRank g r ≠ r ∧
      Occurrence.issued (.cta ⟨r.val, [0]⟩)
        ⟨.cta ⟨r.val, [0]⟩, firstWait rd (nextRank g r).val 0 0, .noValue⟩ ∈ f.history ∧
      Occurrence.issued (.cta ⟨(nextRank g r).val, [16]⟩)
        ⟨.cta ⟨(nextRank g r).val, [16]⟩, firstWait rd (nextRank g r).val 0 1, .noValue⟩ ∈ f.history := by
  have hinit := hostInit_hostState g
  obtain ⟨cs, f, run, hcomp, _⟩ := hostLaunch_completes rd hinit
  refine ⟨cs, f, run, hcomp, nextRank_ne g r, ?_, ?_⟩
  · simpa [waitEv, ctaAgent, ctaOf, isProd, itemOf, destRank, slots, producers, rolePid] using
      complete_wait_issued rd hinit run hcomp (r, 0) (iterCount_pos _)
  · simpa [waitEv, ctaAgent, ctaOf, isProd, itemOf, destRank, slots, producers, rolePid] using
      complete_wait_issued rd hinit run hcomp (nextRank g r, 16) (iterCount_pos _)

#axiomsClean complete_wait_issued
#print_trust_assumptions complete_wait_issued
#axiomsClean host_wait_witness
#print_trust_assumptions host_wait_witness

end VeriTile.Bench.T01.Symbolic
