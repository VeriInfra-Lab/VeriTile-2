import bench.nanogpt.embedding.triton.Concurrent
import bench.nanogpt.embedding.triton.Witness

/-! Closed instance of `backward_concurrent_correct` (#2603 step 1) on the
repeated-id fixture of `backward_correct_witness`: `N = 3`, `T = 2`, `V = 3`,
`C = 2`, `BLOCK = 4`, ids `![1, 2, 1]`. The client launch of the protocol core
realizes the generated bodies; all premises hold, so a complete schedule exists,
and every complete schedule ends with `dwte[1, 1] = 2 + 5 + 17 = 24`,
`dwte[2, 0] = 2 + 7 = 9` and `dwpe[0, 0] = 3 + 13 = 16`. -/

namespace VeriTile.Bench.NanoGPT.Embedding.ConcurrentWitness
open VeriTile.Triton VeriTile.Bench.NanoGPT.Embedding Witness Concurrent
open VeriTile.Dist VeriTile.Dist.Protocol

/-- The generated bodies of the fixture. -/
noncomputable abbrev body : Agent → Option (List Instr) :=
  (scatter idxR doutR dwteR dwpeR 2 2 4 3 (DistState.single bwdState)).body

/-- The protocol-core client launch of these bodies on the two-rank example
environment (cell writer `Examples.writes`, one program-id axis). -/
noncomputable abbrev wlaunch : Launch (List Instr) := launch (Examples.exampleEnv Examples.writes) body

private theorem body_cta {a : Agent} (h : (body a).isSome) : ∃ n : Fin 3, a = .cta ⟨0, [n.val]⟩ := by
  simp only [body, AtomicScatter.body] at h
  split at h
  · rename_i hm
    obtain ⟨n, -, rfl⟩ := List.mem_map.mp hm
    exact ⟨n, rfl⟩
  · cases h

private theorem wlaunch_sound : SoundLaunch wlaunch := by
  refine launch_sound _ _ ?_ (launch_rosters _ _ ?_)
  · intro a c active hc
    obtain ⟨n, rfl⟩ := body_cta active
    cases hc
    rfl
  · intro a entry active
    simp only [body, AtomicScatter.body] at active
    split at active
    · cases active
      simp [BarrierFreeCode, AtomicScatter.instrs, AtomicScatter.instr, List.all_map, touchesBarrier]
    · cases active

private theorem state_hLmHead :
    ∀ (v : Fin 3) (c : Fin 2), bwdState.mem dwteR (v * 2 + c) = .real (dLmHead3 v c) := by
  intro v c
  simp [bwdState, idxR, doutR, dwteR, dLmHead3]

private theorem state_hWpe :
    ∀ (t : Fin 2) (c : Fin 2), bwdState.mem dwpeR (t * 2 + c) = .real 0 := by
  intro t c
  simp [bwdState, idxR, doutR, dwteR, dwpeR]

private theorem state_hIdx : ∀ n : Fin 3, bwdState.readMemValue .int idxR n = raw3 n := by
  intro n; fin_cases n <;> rfl

private theorem state_hDout :
    ∀ (n : Fin 3) (c : Fin 2), bwdState.readMem doutR (n * 2 + c) = dout3 n c := by
  intro n c
  fin_cases n <;> fin_cases c <;>
    simp [bwdState, BlockState.readMem, idxR, doutR, dout3]

/-- All premises of `backward_concurrent_correct` hold on the fixture: some
schedule completes, and every complete schedule ends at the gradients. -/
theorem backward_concurrent_witness :
    Completes wlaunch (DistState.single bwdState) ∧
    ∀ sched f, Run wlaunch (wlaunch.initial (DistState.single bwdState)) sched f → Complete f →
      f.mem.cell ⟨.global 0, dwteR, 3⟩ = .real 24 ∧
      f.mem.cell ⟨.global 0, dwteR, 4⟩ = .real 9 ∧
      f.mem.cell ⟨.global 0, dwpeR, 0⟩ = .real 16 := by
  have h := backward_concurrent_correct (N := 3) (T := 2) (V := 3) (C := 2) (BLOCK := 4)
    idxR doutR dwteR dwpeR bwdState (by decide) (by decide) (by decide) (fun _ => by decide)
    raw3 hRange3 state_hIdx dout3 state_hDout dLmHead3 state_hLmHead (fun _ _ => 0) state_hWpe
    wlaunch wlaunch_sound rfl (launch_realizes _ _)
  refine ⟨h.2.2, fun sched f run done => ?_⟩
  obtain ⟨hw, hp, -⟩ := h.2.1.2 sched f run done
  have hspec11 : Spec.wteGradTied dLmHead3 (Spec.ids raw3 hRange3) dout3 1 1 = 24 := by
    simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, raw3, dLmHead3, dout3,
      Finset.sum_filter, Fin.sum_univ_three]
    norm_num
  have hspec20 : Spec.wteGradTied dLmHead3 (Spec.ids raw3 hRange3) dout3 2 0 = 9 := by
    simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, raw3, dLmHead3, dout3,
      Finset.sum_filter, Fin.sum_univ_three]
    norm_num
  have hspecp00 : (0 : ℝ) + Spec.wpeGrad (T := 2) dout3 0 0 = 16 := by
    simp [Spec.wpeGrad, dout3, Finset.sum_filter, Fin.sum_univ_three]
    norm_num
  have h11 := hw 1 1
  have h20 := hw 2 0
  have h00 := hp 0 0
  rw [hspec11] at h11
  rw [hspec20] at h20
  rw [hspecp00] at h00
  exact ⟨h11, h20, h00⟩

#axiomsClean backward_concurrent_witness

end VeriTile.Bench.NanoGPT.Embedding.ConcurrentWitness
