import bench.nanogpt.embedding.triton.Negative

/-! A non-vacuous repeated-id instance of `backward_correct` and `storeScatter_fails`
(#796, required before #199 was signed).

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

/-- The event-level/spec mismatch is present at the repeated ID and absent
at the untouched row, in a realizable schedule of the same plain-store kernel. -/
theorem store_tied_rows :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (sto idxR doutR dwteR dwpeR 1 1 1) (tokenGrid 2) s0 i,
      (s0.readMem dwteR 1 + Trace.atomicAddRealSum (allEvents runs) (dwteR, 1) ≠
        Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout 1 0) ∧
      (s0.readMem dwteR 0 + Trace.atomicAddRealSum (allEvents runs) (dwteR, 0) =
        Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout 0 0) := by
  obtain ⟨runs⟩ := store_instance.1
  refine ⟨runs, ?_⟩
  have memIds : (fun n : Fin 2 => s0.readMemValue .int idxR n) = raw := funext hIdx
  have valid : Spec.IdsInRange 2 (fun n : Fin 2 => s0.readMemValue .int idxR n) := by
    rw [memIds]; exact hRange
  have typed : Spec.ids _ valid = Spec.ids raw hRange :=
    funext fun n => Fin.ext (congrArg Int.toNat (hIdx n))
  have memDout : (fun (n : Fin 2) (j : Fin 1) => s0.readMem doutR (n*1+j)) = dout :=
    funext fun n => funext (hDout n)
  have memWeight : (fun (v : Fin 2) (j : Fin 1) => s0.readMem dwteR (v*1+j)) = dLmHead :=
    funext fun v => funext (hLmHead v)
  have hit := storeScatter_misses_tied_iff idxR doutR dwteR dwpeR s0 valid runs _ (List.Perm.refl _) 1 0
  have miss := storeScatter_misses_tied_iff idxR doutR dwteR dwpeR s0 valid runs _ (List.Perm.refl _) 0 0
  simp only [typed, memDout, memWeight] at hit miss
  constructor
  · apply hit.mpr
    norm_num [Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_two, raw, dout]
  · apply not_ne_iff.mp
    intro wrong
    have ne := miss.mp wrong
    simp [Spec.wteGrad, Spec.ids, Finset.sum_filter, Fin.sum_univ_two, raw] at ne

#axiomsClean store_tied_rows

/-- Real kernel runs for every pid, including the edge cases in the frame checks. -/
private noncomputable def fixtureRun (n t : Nat) (s : BlockState) (i : GridIndex (tokenGrid n)) :
    Kernel.ProgramRun (bwd idxR doutR dwteR dwpeR t 1 1) (tokenGrid n) s i := by
  have h := backward_trace idxR doutR dwteR dwpeR t 1 1
    (Kernel.threadIdOf i) (s.withGridIndex i)
  exact ⟨_, h.choose, h.choose_spec⟩

/-- A preceding output update changed the live token-gradient cell from 7 to 41. -/
private noncomputable def afterOutput : BlockState :=
  { s0 with mem := fun r o => if r = dwteR ∧ o = 1 then MemCell.real 41 else s0.mem r o }

/-- Token 0 emits the same complete trace in two states with different live output
values. Its atomic add at that very address carries the nonzero gradient 3. -/
theorem trace_across_output :
    let i := (gridEquiv 2).symm (0 : Fin 2)
    let before := fixtureRun 2 1 s0 i
    let later := fixtureRun 2 1 afterOutput i
    s0.readMem dwteR 1 = 7 ∧ afterOutput.readMem dwteR 1 = 41 ∧
      before.trace = later.trace ∧ before.trace.atomicAddRealSum (dwteR,1) = 3 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [s0, BlockState.readMem, idxR, doutR, dwteR]
  · simp [afterOutput, BlockState.readMem]
  · apply program_trace_of_inputs
    · rfl
    · intro j _
      rfl
  · have h := prog_wte idxR doutR dwteR dwpeR s0 (by decide) (by decide) raw hRange hIdx dout
      hDout _ (fixtureRun 2 1 s0 ((gridEquiv 2).symm 0)) 1 (0 : Fin 1)
    simpa [gridEquiv, tokenOf, raw, dout] using h

/-- Both first out-of-table cells have zero atomic sum even on the reversed
schedule. The adjacent in-bounds token-gradient cell actually receives 8. -/
theorem reversed_frame :
    let runs := fixtureRun 2 1 s0
    let sched : Trace := (allEvents runs).reverse
    sched.atomicAddRealSum (dwteR,1) = 8 ∧ sched.atomicAddRealSum (dwteR,2) = 0 ∧
      sched.atomicAddRealSum (dwpeR,1) = 0 := by
  let runs := fixtureRun 2 1 s0
  have perm := (allEvents runs).reverse_perm
  have frame := backward_correct_frame s0 (by decide : dwteR ≠ dwpeR) raw hRange hIdx runs _ perm
  exact ⟨(atomic_instance.2 runs _ perm).1, frame.1 2 (by decide), frame.2 (positions_of_host_geometry (B := 2) rfl) 1 (by decide)⟩

/-- With a token and T=0, natural remainder selects row 0 outside the empty
position table. Its atomic-add sum is 3, so an unconditional position frame
would fail on an admitted input of the signed event-level theorem. -/
theorem zero_positions_write :
    (allEvents (fixtureRun 1 0 s0)).atomicAddRealSum (dwpeR,0) = 3 := by
  rw [allEvents_sum]
  let g : Fin 1 → Fin 1 → ℝ := fun _ _ => 3
  have hg (n : Fin 1) (c : Fin 1) : s0.readMem doutR (n * 1 + c) = g n c := by
    fin_cases n; fin_cases c
    simp [g, s0, BlockState.readMem, doutR, idxR]
  have cell (i : GridIndex (tokenGrid 1)) :
      (fixtureRun 1 0 s0 i).trace.atomicAddRealSum (dwpeR,0) = 3 := by
    have p := prog_wpe idxR doutR dwteR dwpeR s0 (by decide) (by decide) g hg i
      (fixtureRun 1 0 s0 i) 0 (0 : Fin 1)
    have zero : (tokenOf i).val = 0 := by have := (tokenOf i).isLt; omega
    simpa [zero,g] using p
  simp only [cell, Finset.sum_const, Finset.card_univ, Fintype.card_congr (gridEquiv 1), Fintype.card_fin]
  norm_num

#axiomsClean trace_across_output
#axiomsClean reversed_frame
#axiomsClean zero_positions_write

end VeriTile.Bench.NanoGPT.Embedding.RepeatedId
