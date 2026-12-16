import bench.dist.tutorials.T01.Proofs.Symbolic.SourceCursor

/-! Wait accessibility, unique phase budgets and the cursor parity argument used
to recover the stepping CTA from the source invariant. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open ConsumerOutput (physicalWriter)
open SlotProtocol (Cursors Ordered)

variable {g : Cfg}

theorem waitEv_accessible (rd : DL.WaitReading) (q : CTA g) (j : Nat) :
    (waitEv rd q j).event.AccessibleBy (hostLaunch g rd physicalWriter).symm (ctaAgent q) := by
  intro _ _ _ hmem
  simp only [waitEv, firstWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨_, rfl, _⟩ := hmem
  refine ⟨trivial, Or.inr ?_⟩
  change (launchArgs rd g.n 0 0).symmetric "signal" = Bool.true
  cases rd <;> rfl'

theorem phase_step_unique {q : CTA g} {ph1 ph2 : Phase}
    (hv1 : ph1.valid q) (hv2 : ph2.valid q)
    (hrem : remaining q ph1 = remaining q ph2) : ph1 = ph2 := by
  cases ph1 <;> cases ph2
  · rfl
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv2; omega
  · simp [remaining] at hrem
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv1; omega
  · rename_i j1 k1 j2 k2
    have h1 : j1 < iterCount q := hv1
    have h2 : j2 < iterCount q := hv2
    have hk1 : k1.ord ≤ 11 := by cases k1 <;> decide
    have hk2 : k2.ord ≤ 11 := by cases k2 <;> decide
    simp [remaining] at hrem
    have hj : j1 = j2 := by omega
    have hk : k1.ord = k2.ord := by omega
    subst hj
    have hkeq : k1 = k2 := by cases k1 <;> cases k2 <;> simp [StepKind.ord] at hk <;> rfl
    subst hkeq; rfl
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv1; omega
  · simp [remaining] at hrem
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv2; omega
  · rfl

/-- An odd step budget marks a ready segment. A waiting or retired
cursor has an even budget. This also covers the last CTA step. -/
theorem remaining_parity (rd : DL.WaitReading) (q : CTA g) (ph : Phase) :
    remaining q ph % 2 = (match expectedPC rd q ph with
      | some (.ready _) => 1
      | _ => 0) := by
  cases ph with
  | entry => simp only [expectedPC, remaining]; omega
  | iter j k => cases k <;> simp only [expectedPC, remaining, StepKind.ord] <;> omega
  | done => rfl

theorem expectedPC_ne_of_remaining_dec {rd : DL.WaitReading} {q : CTA g} {ph1 ph2 : Phase}
    (hdec : remaining q ph2 + 1 = remaining q ph1) :
    expectedPC rd q ph2 ≠ expectedPC rd q ph1 := by
  intro heq
  have h := remaining_parity rd q ph2
  rw [heq, ← remaining_parity] at h
  omega

#axiomsClean waitEv_accessible
#print_trust_assumptions waitEv_accessible
#axiomsClean phase_step_unique
#print_trust_assumptions phase_step_unique
#axiomsClean remaining_parity
#print_trust_assumptions remaining_parity
#axiomsClean expectedPC_ne_of_remaining_dec
#print_trust_assumptions expectedPC_ne_of_remaining_dec

end VeriTile.Bench.T01.Symbolic
