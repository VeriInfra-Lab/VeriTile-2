import bench.nanogpt.attention.triton.Backward.Concurrent
import bench.nanogpt.attention.triton.Backward.CausalNonzero
import VeriTile.Dist.Protocol.Basic

/-! UNSIGNED (#2638). Both one-key CTAs of the existing causal fixture run.
Use the actual nonzero sample, including its stored log-sum-exp. -/
namespace VeriTile.Bench.NanoGPT.Attention.ConcurrentWitness
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Protocol
open CausalEvents CausalNonzero Concurrent
open private first_key_values from bench.nanogpt.attention.triton.Backward.CausalNonzero

noncomputable def runs : Runs regions sample initial := fun i =>
  Classical.choice (completes regions sample initial i sample_inputs (by decide) (by decide) (by decide))

noncomputable abbrev body := (scatter runs).body
noncomputable abbrev wlaunch := launch (Examples.exampleEnv Examples.writes) body

private theorem wlaunch_sound : SoundLaunch wlaunch := by
  refine launch_sound _ _ ?_ (launch_rosters _ _ ?_)
  · intro a c active hc
    simp only [body, AtomicScatter.Mixed.body] at active
    split at active
    · rename_i hm
      obtain ⟨n, -, rfl⟩ := List.mem_map.mp hm
      cases hc
      rfl
    · cases active
  · intro a entry active
    simp only [body, AtomicScatter.Mixed.body] at active
    split at active
    · cases active
      simp [BarrierFreeCode, AtomicScatter.Mixed.instrs, AtomicScatter.Mixed.instr,
        List.all_map, touchesBarrier]
    · cases active

/-- All schedules that complete have the nonzero final dQ and both ordinary
store values, even though dQ is shared by the two CTAs. -/
theorem backward_concurrent_witness :
    Outcome wlaunch (DistState.single initial) (fun f =>
      f.cell (addr regions.dQ 1) = .real (Real.exp 1 / (1 + Real.exp 1)^2) ∧
      f.cell (addr regions.dK 0) = .real (-(Real.exp 1 / (1 + Real.exp 1)^2)) ∧
      f.cell (addr regions.dV 0) = .real (1 + 1 / (1 + Real.exp 1))) := by
  have h := backward_concurrent_correct runs sample_inputs (by decide)
    (by intro k hk; simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
        rcases hk with rfl | rfl | rfl <;> decide)
    (fun _ => rfl) wlaunch wlaunch_sound rfl (launch_realizes _ _)
  refine ⟨⟨h.1.1, fun sched f run complete => ?_⟩, h.2⟩
  obtain ⟨dq, kv⟩ := h.1.2 sched f run complete
  obtain ⟨dk, dv⟩ := kv 0 (0, 0, PUnit.unit)
  exact ⟨(dq last).trans (congrArg MemCell.real grad_exact),
    dk.trans (congrArg MemCell.real first_key_values.1),
    dv.trans (congrArg MemCell.real first_key_values.2)⟩

#axiomsClean backward_concurrent_witness
end VeriTile.Bench.NanoGPT.Attention.ConcurrentWitness
