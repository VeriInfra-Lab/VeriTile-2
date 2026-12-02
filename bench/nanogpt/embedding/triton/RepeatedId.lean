import bench.nanogpt.embedding.triton.Negative

/-! A non-vacuous repeated-id instance of `backward_correct` and `storeScatter_fails`
(#796, required before #199 is signed).

`N = 2`, `T = 1`, `V = 2`, `C = BLOCK = 1`, `idx = [1, 1]`, `dout = [3, 5]`, and every
`dwte` cell is initially `7`. Both tokens hit cell `dwte[1]`. The spec value there is
`7 + 3 + 5 = 15`. Under every schedule the atomic kernel's adds there sum to `8`, so the
event-level value (initial value plus atomic-add sum) is `15`. The plain-store scatter's
atomic adds sum to `0`, so its event-level value is `7 + 0 = 7`, not `15`; its ordinary
stores are not counted. It also has no ordinary launch: both programs write `dwte[1]`.
Program runs exist for both kernels, so neither claim holds vacuously. -/

namespace VeriTile.Bench.NanoGPT.Embedding.RepeatedId
open VeriTile.Triton VeriTile.Bench.NanoGPT.Embedding

def idxR : RegionName := ⟨"idx"⟩
def doutR : RegionName := ⟨"dout"⟩
def dwteR : RegionName := ⟨"dwte"⟩
def dwpeR : RegionName := ⟨"dwpe"⟩

/-- `idx = [1, 1]` as `int64`, `dout = [3, 5]`, `dwte = [7, 7]`, `dwpe = [0]`. -/
noncomputable def s0 : BlockState :=
  { mem := fun r o =>
      if r = idxR then MemCell.of .int 1
      else if r = doutR then MemCell.real (if o = 0 then 3 else 5)
      else if r = dwteR then MemCell.real 7
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

def raw : Fin 2 → ℤ := ![1, 1]
theorem hRange : Spec.IdsInRange 2 raw := by decide
noncomputable def dout : Fin 2 → Fin 1 → ℝ := fun n _ => if n = 0 then 3 else 5
noncomputable def dLmHead : Fin 2 → Fin 1 → ℝ := fun _ _ => 7

theorem hRegs : [idxR, doutR, dwteR, dwpeR].Nodup := by decide
theorem hIdx : ∀ n : Fin 2, s0.readMemValue .int idxR n = raw n := by
  intro n; fin_cases n <;> rfl
theorem hDout : ∀ (n : Fin 2) (c : Fin 1), s0.readMem doutR (n * 1 + c) = dout n c := by
  intro n c; fin_cases n <;> fin_cases c <;> simp [s0, dout, BlockState.readMem, idxR, doutR]
theorem hLmHead : ∀ (v : Fin 2) (c : Fin 1), s0.readMem dwteR (v * 1 + c) = dLmHead v c := by
  intro v c; simp [s0, dLmHead, BlockState.readMem, idxR, doutR, dwteR]

/-- The spec value at the shared cell: `7 + 3 + 5`. -/
theorem spec_value : Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout 1 0 = 15 := by
  simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, raw, dLmHead, dout, Finset.sum_filter,
    Fin.sum_univ_two]
  norm_num

/-- The atomic kernel: runs exist, and under every schedule the adds at `dwte[1]`
sum to `8`, so the event-level value is the spec value `15`. -/
theorem atomic_instance :
    Nonempty ((i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (bwd idxR doutR dwteR dwpeR 1 1 1) (tokenGrid 2) s0 i) ∧
    ∀ (runs : (i : GridIndex (tokenGrid 2)) →
          Kernel.ProgramRun (bwd idxR doutR dwteR dwpeR 1 1 1) (tokenGrid 2) s0 i)
      (sched : Trace), sched.Perm (allEvents runs) →
      Trace.atomicAddRealSum sched (dwteR, 1) = 8 ∧
      s0.readMem dwteR 1 + Trace.atomicAddRealSum sched (dwteR, 1) = 15 := by
  have h := backward_correct (T := 1) (BLOCK := 1) idxR doutR dwteR dwpeR s0 hRegs le_rfl raw hRange hIdx
    dout hDout dLmHead hLmHead
  refine ⟨⟨fun i => ?_⟩, fun runs sched hPerm => ?_⟩
  · exact ⟨_, _, (h.1 i).choose_spec.choose_spec⟩
  · have hCell := (h.2 runs sched hPerm).1 1 0
    simp only [Fin.val_one, Fin.val_zero, one_mul, add_zero, spec_value] at hCell
    have h7 : s0.readMem dwteR 1 = 7 := by simp [s0, BlockState.readMem, idxR, doutR, dwteR]
    refine ⟨?_, hCell⟩
    rw [h7] at hCell
    linarith

/-- The plain-store scatter: runs exist, and under every schedule its atomic adds at
`dwte[1]` sum to `0`, so the event-level value is `7 + 0 = 7`, not `15`. -/
theorem store_instance :
    Nonempty ((i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (sto idxR doutR dwteR dwpeR 1 1 1) (tokenGrid 2) s0 i) ∧
    ∀ (runs : (i : GridIndex (tokenGrid 2)) →
          Kernel.ProgramRun (sto idxR doutR dwteR dwpeR 1 1 1) (tokenGrid 2) s0 i)
      (sched : Trace), sched.Perm (allEvents runs) →
      Trace.atomicAddRealSum sched (dwteR, 1) = 0 ∧
      s0.readMem dwteR 1 + Trace.atomicAddRealSum sched (dwteR, 1) ≠ 15 := by
  have h := storeScatter_fails (N := 2) (V := 2) (C := 1) (BLOCK := 1) (T := 1) idxR doutR dwteR dwpeR
    (by decide) le_rfl s0 raw hRange hIdx 0 1 (by decide) rfl 0
    (by simp [s0, raw, BlockState.readMem, idxR, doutR, dwteR])
    (by simp [s0, raw, BlockState.readMem, idxR, doutR, dwteR])
  refine ⟨⟨fun i => ?_⟩, fun runs sched hPerm => ?_⟩
  · exact ⟨_, _, (h.1 i).choose_spec⟩
  · have h0 := h.2.1 runs sched hPerm (dwteR, 1)
    have h7 : s0.readMem dwteR 1 = 7 := by simp [s0, BlockState.readMem, idxR, doutR, dwteR]
    refine ⟨h0, ?_⟩
    rw [h0, h7]
    norm_num

/-- The plain-store scatter has no ordinary launch from `s0`: both programs must write
`dwte[1]`, and an ordinary launch needs disjoint writes. -/
theorem store_no_launch (sFinal : BlockState) :
    IsEmpty (Kernel.GridLaunchedOrdinary (sto idxR doutR dwteR dwpeR 1 1 1) (tokenGrid 2) s0 sFinal) :=
  (storeScatter_fails (N := 2) (V := 2) (C := 1) (BLOCK := 1) (T := 1) idxR doutR dwteR dwpeR
    (by decide) le_rfl s0 raw hRange hIdx 0 1 (by decide) rfl 0
    (by simp [s0, raw, BlockState.readMem, idxR, doutR, dwteR])
    (by simp [s0, raw, BlockState.readMem, idxR, doutR, dwteR])).2.2 sFinal

#axiomsClean spec_value
#axiomsClean atomic_instance
#axiomsClean store_instance
#axiomsClean store_no_launch

end VeriTile.Bench.NanoGPT.Embedding.RepeatedId
