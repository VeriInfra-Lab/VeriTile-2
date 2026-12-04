import bench.nanogpt.attention.triton.Backward.Events
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.NanoGPT.Attention.CausalNonzero
open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Bench.NanoGPT.Attention.CausalEvents VeriTile.Bench.NanoGPT.Embedding
open scoped BigOperators

def ones : TileIndex [2,1] → ℝ := fun _ => 1
def keys : TileIndex [2,1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
noncomputable def lse (i : Fin 2) : ℝ := if i.val = 0 then 0 else Real.log (1 + Real.exp 1)
def last : TileIndex [2,1] := (1,0,PUnit.unit)
noncomputable def grad :=
  (attentionBackwardRealCausal ones keys keys ones lse 1).dQ last

theorem stored_lse (i : Fin 2) :
    lse i = Real.log (∑ j : Fin 2, if j.val ≤ i.val then
      Real.exp (StreamingAccumulator.scaledScore ones keys 1 i j) else 0) := by
  fin_cases i <;>
    norm_num [lse, Fin.sum_univ_two,StreamingAccumulator.scaledScore,ones,keys]

theorem grad_exact : grad = Real.exp 1 / (1 + Real.exp 1)^2 := by
  have h : 0 < 1 + Real.exp 1 := by positivity
  simp [grad,attentionBackwardRealCausal,attentionBackwardRealMasked,dSMasked,
    rowCorrectionMasked,probabilityMasked,probability,dP,StreamingAccumulator.scaledScore,
    ones,keys,lse,last,Fin.sum_univ_two,Real.exp_sub,Real.exp_log h]
  field_simp
  ring

theorem grad_positive : 0 < grad := by rw [grad_exact]; positivity

#axiomsClean stored_lse
#axiomsClean grad_exact
#axiomsClean grad_positive
def regions : Regions := ⟨"Q","K","V","dO","LSE","dQ","dK","dV"⟩
noncomputable def sample : Tensors 2 1 1 2 := ⟨ones,keys,keys,ones,lse,1⟩

noncomputable def initial : BlockState := { (default : BlockState) with
  mem := fun n off => MemCell.real (
    if n = "Q" ∨ n = "dO" then 1
    else if n = "K" ∨ n = "V" then (if off = 0 then 0 else 1)
    else if n = "LSE" then (if off = 0 then 0 else Real.log (1 + Real.exp 1))
    else 0) }

theorem sample_inputs : Inputs regions sample initial := by
  constructor
  all_goals first
    | rintro ⟨i,d,u⟩; fin_cases i <;> fin_cases d <;> rfl
    | rintro ⟨i,u⟩; fin_cases i <;> rfl

theorem initial_dq : initial.readMem regions.dQ (rowOff last) = 0 := rfl

/-- Both programs actually complete. Their observed events at (dQ,1) have a strictly positive
sum in every permutation, including the recorded order itself. -/
theorem nonzero_run :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (kernel regions sample)
        (tokenGrid 2) initial i,
      0 < (allEvents runs).atomicAddRealSum (regions.dQ, rowOff last) ∧
      ∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum (regions.dQ,rowOff last) = Real.exp 1 / (1+Real.exp 1)^2 := by
  classical
  let runs := fun i => Classical.choice (completes regions sample initial i sample_inputs
      (by decide) (by decide) (by decide))
  refine ⟨runs, ?_, ?_⟩
  · rw [dq_all_schedules regions sample initial sample_inputs runs _ (List.Perm.refl _) last]
    exact grad_positive
  · intro tr h
    rw [dq_all_schedules regions sample initial sample_inputs runs tr h last]
    exact grad_exact

/-- Keeping only the first real program's trace loses the nonzero dQ update; the
second key/value block is the only contributor at this destination. -/
theorem skip_last_block (runs : (i : GridIndex (tokenGrid 2)) →
    Kernel.ProgramRun (kernel regions sample) (tokenGrid 2) initial i) :
    (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum (regions.dQ,rowOff last) = 0 ∧
    (runs ((gridEquiv 2).symm 1)).trace.atomicAddRealSum (regions.dQ,rowOff last) =
      Real.exp 1 / (1+Real.exp 1)^2 := by
  constructor
  · rw [run_trace regions sample initial _ sample_inputs, events_sum]
    norm_num [sample,dQBlockContributionCausal,dQBlockContributionMasked,
      StreamingAccumulator.blockIndex,tokenOf,gridEquiv,last,keys]
  · rw [run_trace regions sample initial _ sample_inputs, events_sum]
    rw [← grad_exact]
    simp [sample,dQBlockContributionCausal,dQBlockContributionMasked,
      StreamingAccumulator.blockIndex,tokenOf,gridEquiv,grad,attentionBackwardRealCausal,
      attentionBackwardRealMasked,ones,keys,last,Fin.sum_univ_two]

private theorem first_key_values :
    (attentionBackwardRealCausal ones keys keys ones lse 1).dK (0,0,PUnit.unit) =
        -(Real.exp 1 / (1 + Real.exp 1)^2) ∧
    (attentionBackwardRealCausal ones keys keys ones lse 1).dV (0,0,PUnit.unit) =
        1 + 1 / (1 + Real.exp 1) := by
  have h : 0 < 1 + Real.exp 1 := by positivity
  constructor <;> norm_num [attentionBackwardRealCausal,attentionBackwardRealMasked,dSMasked,
    rowCorrectionMasked,probabilityMasked,probability,dP,StreamingAccumulator.scaledScore,
    ones,keys,lse,Fin.sum_univ_two,Real.exp_sub,Real.exp_log h]
  field_simp

/-- The first key's actual owner writes a negative dK and positive dV. The other
program preserves the very same two physical cells, and both preserve all five source inputs. -/
theorem owner_and_peer :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (kernel regions sample)
        (tokenGrid 2) initial i,
      let owner := (runs ((gridEquiv 2).symm 0)).final
      let peer := (runs ((gridEquiv 2).symm 1)).final
      owner.readMem regions.dK 0 = -(Real.exp 1 / (1 + Real.exp 1)^2) ∧
      owner.readMem regions.dV 0 = 1 + 1 / (1 + Real.exp 1) ∧
      peer.mem regions.dK 0 = initial.mem regions.dK 0 ∧
      peer.mem regions.dV 0 = initial.mem regions.dV 0 ∧
      ∀ i, Inputs regions sample (runs i).final := by
  classical
  have result := causal_correct regions sample initial sample_inputs (by decide)
    (by decide) (by decide) (fun _ => rfl)
  let runs := fun i => Classical.choice (result.1 i)
  have out := (result.2 runs).2.1 ((gridEquiv 2).symm 0) (0,0,PUnit.unit)
  have different : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 := by
    exact (gridEquiv 2).symm.injective.ne (by decide)
  have peers := out.2.2 ((gridEquiv 2).symm 1) different
  exact ⟨runs,out.1.trans first_key_values.1,out.2.1.trans first_key_values.2,
    peers.1,peers.2,(result.2 runs).2.2⟩

#axiomsClean owner_and_peer

#axiomsClean skip_last_block

#axiomsClean sample_inputs
#axiomsClean nonzero_run

end VeriTile.Bench.NanoGPT.Attention.CausalNonzero
