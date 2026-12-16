import bench.nanogpt.attention.triton.Backward.RealCorrect
import bench.nanogpt.attention.triton.Backward.CausalNonzero
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! The source kernel on the two-token instance of `CausalNonzero`: Q = dO = 1,
K = V = (0, 1), scale 1 and the true causal log-sum-exp. -/

namespace VeriTile.Bench.NanoGPT.Attention.Backward.Tests
open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (rowOff)
open VeriTile.Bench.NanoGPT.Attention.CausalNonzero

def first : TileIndex [2,1] := (0,0,PUnit.unit)

/-- The log-sum-exp of both query rows when query 0 may also see key 1. -/
noncomputable def lookaheadLse (_ : Fin 2) : ℝ := Real.log (1 + Real.exp 1)

/-- Query 0 sees only key 0, so its causal dQ is zero. -/
theorem causal_first_zero :
    (attentionBackwardRealCausal ones keys keys ones lse 1).dQ first = 0 := by
  simp [attentionBackwardRealCausal, attentionBackwardRealMasked, dSMasked,
    rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
    ones, keys, lse, first, Fin.sum_univ_two]

/-- If query 0 may see key 1, its dQ is `exp 1 / (1 + exp 1)^2`. -/
theorem lookahead_first :
    (attentionBackwardReal ones keys keys ones lookaheadLse 1).dQ first =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  have h : 0 < 1 + Real.exp 1 := by positivity
  simp [attentionBackwardReal, dS, rowCorrection, probability, dP,
    StreamingAccumulator.scaledScore, ones, keys, lookaheadLse, first, Fin.sum_univ_two,
    Real.exp_sub, Real.exp_log h]
  field_simp
  ring

theorem lookahead_lse (i : Fin 2) :
    lookaheadLse i = Real.log (∑ j : Fin 2, Real.exp (StreamingAccumulator.scaledScore ones keys 1 i j)) := by
  fin_cases i <;> norm_num [lookaheadLse, Fin.sum_univ_two, StreamingAccumulator.scaledScore, ones, keys]

/-- Negative example. Both source programs complete, and in every schedule the dQ cell of
query 0 stays at real 0, while the lookahead gradient there is positive. -/
theorem lookahead_fails :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (kernel regions sample).toAlgKernel (tokenGrid 2) initial i,
      ∀ sched : Trace, sched.Perm (allEvents runs) →
        initial.readMem regions.dQ (rowOff first) +
            sched.atomicAddRealSum (regions.dQ, rowOff first) = 0 ∧
        initial.readMem regions.dQ (rowOff first) +
            sched.atomicAddRealSum (regions.dQ, rowOff first) ≠
          (attentionBackwardReal ones keys keys ones lookaheadLse 1).dQ first := by
  classical
  have r := backward_correct regions sample initial sample_inputs (by decide) (by decide)
    (by decide) (fun _ => rfl)
  let runs := fun i => Classical.choice (r.1 i)
  refine ⟨runs, fun sched order => ?_⟩
  have h : initial.readMem regions.dQ (rowOff first) +
      sched.atomicAddRealSum (regions.dQ, rowOff first) = 0 :=
    ((r.2 runs).1 sched order first).trans causal_first_zero
  refine ⟨h, ?_⟩
  rw [h, lookahead_first]
  exact ne_of_lt (by positivity)

/-- Witness. In every schedule the source kernel's dQ cell of query 1 is the positive
causal gradient `exp 1 / (1 + exp 1)^2`. -/
theorem backward_correct_witness :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (kernel regions sample).toAlgKernel (tokenGrid 2) initial i,
      ∀ sched : Trace, sched.Perm (allEvents runs) →
        initial.readMem regions.dQ (rowOff last) +
          sched.atomicAddRealSum (regions.dQ, rowOff last) = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  classical
  have r := backward_correct regions sample initial sample_inputs (by decide) (by decide)
    (by decide) (fun _ => rfl)
  exact ⟨fun i => Classical.choice (r.1 i), fun sched order =>
    ((r.2 _).1 sched order last).trans grad_exact⟩

#axiomsClean causal_first_zero
#axiomsClean lookahead_first
#axiomsClean lookahead_lse
#axiomsClean lookahead_fails
#axiomsClean backward_correct_witness
#print_trust_assumptions VeriTile.Bench.NanoGPT.Attention.Backward.backward_correct

end VeriTile.Bench.NanoGPT.Attention.Backward.Tests
