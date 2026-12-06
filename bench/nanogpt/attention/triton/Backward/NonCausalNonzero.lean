import bench.nanogpt.attention.triton.Backward.NonCausalEvents
import VeriTile.Meta.StatementAudit

/-! Concrete non-vacuous nonzero witness and negative check for non-causal
FA-1 backward (rows 144/158, #790 Q1(b)). -/

namespace VeriTile.Bench.NanoGPT.Attention.NonCausalNonzero
open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff)
open VeriTile.Bench.NanoGPT.Attention.NonCausalEvents VeriTile.Bench.NanoGPT.Embedding
open scoped BigOperators

def ones : TileIndex [2, 1] → ℝ := fun _ => 1
def keys : TileIndex [2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
noncomputable def lse (_i : Fin 2) : ℝ := Real.log (1 + Real.exp 1)
def last : TileIndex [2, 1] := (1, 0, PUnit.unit)
noncomputable def grad :=
  (attentionBackwardReal ones keys keys ones lse 1).dQ last

theorem stored_lse (i : Fin 2) :
    lse i = Real.log (∑ j : Fin 2, Real.exp (StreamingAccumulator.scaledScore ones keys 1 i j)) := by
  fin_cases i <;>
    norm_num [lse, Fin.sum_univ_two, StreamingAccumulator.scaledScore, ones, keys]

theorem grad_exact : grad = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  have h : 0 < 1 + Real.exp 1 := by positivity
  simp [grad, attentionBackwardReal, dS, rowCorrection, probability, dP,
    StreamingAccumulator.scaledScore, ones, keys, lse, last, Fin.sum_univ_two,
    Real.exp_sub, Real.exp_log h]
  field_simp
  ring

theorem grad_positive : 0 < grad := by rw [grad_exact]; positivity

def regions : Regions := ⟨"Q", "K", "V", "dO", "LSE", "dQ", "dK", "dV"⟩
noncomputable def sample : Tensors 2 1 1 2 := ⟨ones, keys, keys, ones, lse, 1⟩

noncomputable def initial : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" then 1
    else if n = "K" ∨ n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then Real.log (1 + Real.exp 1)
    else 0) }

theorem sample_inputs : Inputs regions sample initial := by
  constructor
  all_goals first
    | rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
    | rintro ⟨i, u⟩; fin_cases i <;> rfl

/-- Both non-causal programs complete and every permutation of their computed
events accumulates the strictly positive gradient `exp 1 / (1 + exp 1)^2`. -/
theorem nonzero_run :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (kernel regions sample)
        (tokenGrid 2) initial i,
      0 < (allEvents runs).atomicAddRealSum (regions.dQ, rowOff last) ∧
      ∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum (regions.dQ, rowOff last) = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  classical
  let runs := fun i => Classical.choice (completes regions sample initial i sample_inputs
      (by decide) (by decide) (by decide))
  refine ⟨runs, ?_, ?_⟩
  · rw [dq_all_schedules regions sample initial sample_inputs runs _ (List.Perm.refl _) last]
    exact grad_positive
  · intro tr h
    rw [dq_all_schedules regions sample initial sample_inputs runs tr h last]
    exact grad_exact

/-- Negative check: dropping block 1's trace leaves `0 ≠ grad`, confirming block 1
is the nonzero contributor at `(dQ, 1)`. -/
theorem skip_last_block (runs : (i : GridIndex (tokenGrid 2)) →
    Kernel.ProgramRun (kernel regions sample) (tokenGrid 2) initial i) :
    (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum (regions.dQ, rowOff last) = 0 ∧
    (runs ((gridEquiv 2).symm 1)).trace.atomicAddRealSum (regions.dQ, rowOff last) =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  constructor
  · rw [run_trace regions sample initial _ sample_inputs, events_sum]
    norm_num [sample, dQBlockContribution, StreamingAccumulator.blockIndex,
      tokenOf, gridEquiv, last, keys]
  · rw [run_trace regions sample initial _ sample_inputs, events_sum]
    rw [← grad_exact]
    simp [sample, dQBlockContribution, StreamingAccumulator.blockIndex,
      tokenOf, gridEquiv, grad, attentionBackwardReal, ones, keys, last, Fin.sum_univ_two]

private theorem first_key_values :
    (attentionBackwardReal ones keys keys ones lse 1).dK (0, 0, PUnit.unit) =
        -(2 * Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
    (attentionBackwardReal ones keys keys ones lse 1).dV (0, 0, PUnit.unit) =
        2 / (1 + Real.exp 1) := by
  have h : 0 < 1 + Real.exp 1 := by positivity
  constructor <;>
    (norm_num [attentionBackwardReal, dS, rowCorrection, probability, dP,
      StreamingAccumulator.scaledScore, ones, keys, lse, Fin.sum_univ_two,
      Real.exp_sub, Real.exp_log h];
     field_simp)

/-- Owner reads back concrete `dK`/`dV`, peer preserves both physical cells
byte-for-byte, and both programs preserve all five physical input tensors. -/
theorem owner_and_peer :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (kernel regions sample)
        (tokenGrid 2) initial i,
      let owner := (runs ((gridEquiv 2).symm 0)).final
      let peer := (runs ((gridEquiv 2).symm 1)).final
      owner.readMem regions.dK 0 = -(2 * Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner.readMem regions.dV 0 = 2 / (1 + Real.exp 1) ∧
      peer.mem regions.dK 0 = initial.mem regions.dK 0 ∧
      peer.mem regions.dV 0 = initial.mem regions.dV 0 ∧
      ∀ i, Inputs regions sample (runs i).final := by
  classical
  have result := noncausal_correct regions sample initial sample_inputs (by decide)
    (by decide) (by decide) (fun _ => rfl)
  let runs := fun i => Classical.choice (result.1 i)
  have out := (result.2 runs).2.1 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have different : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have peers := out.2.2 ((gridEquiv 2).symm 1) different
  exact ⟨runs, out.1.trans first_key_values.1, out.2.1.trans first_key_values.2,
    peers.1, peers.2, (result.2 runs).2.2⟩

#axiomsClean stored_lse
#axiomsClean grad_exact
#axiomsClean grad_positive
#axiomsClean sample_inputs
#axiomsClean nonzero_run
#axiomsClean skip_last_block
#axiomsClean owner_and_peer
end VeriTile.Bench.NanoGPT.Attention.NonCausalNonzero
