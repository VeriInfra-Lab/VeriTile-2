import bench.nanogpt.embedding.triton.RepeatedId

/-! Sign-off witnesses and independent refutation for `#199` (nanoGPT Triton
embedding forward and backward).

Covers every signed `specification` headline (`forward_correct`,
`forward_fails_without_block`, `backward_correct`, `storeScatter_fails`) on
non-degenerate concrete instances, plus an independent refutation showing that
dropping `hRegs` (`dwte ≠ dwpe`) breaks `backward_correct`.

### Free-parameter inventory of the four signed statements (decision bz, #1151)
1. `forward_correct`:
   - `N T V C BLOCK : Nat` (batch token count, sequence length, vocab size,
     embedding width, power-of-two block width) with `hT : 0 < T`, `hC : C ≤ BLOCK`.
   - `idx wte wpe out : RegionName` with `_hOut : out ∉ [idx, wte, wpe]`.
   - `s : BlockState`, `raw : Fin N → ℤ` with `hRange : Spec.IdsInRange V raw`
     and `hIdx`, `wteV : Fin V → Fin C → ℝ` with `hWte`, `wpeV : Fin T → Fin C → ℝ`
     with `hWpe`.
   - Witness fixes `N = 3, T = 2, V = 3, C = 2, BLOCK = 4`, `raw = ![1, 2, 1]`,
     distinct nonzero `wteV`/`wpeV`, and initial `out = 99` (distinct from all
     final outputs `13, 24, 130, 240`).
2. `forward_fails_without_block`:
   - `N T C BLOCK : Nat`, `idx wte wpe out : RegionName`, `s sFinal : BlockState`,
     `hL : GridLaunchedOrdinary (fwd ...) (tokenGrid N) s sFinal`, `n : Fin N`,
     `c : Fin C`, `hc : BLOCK ≤ c`.
   - Witness fixes `N = 1, T = 1, V = 1, C = 3, BLOCK = 2`, `c = 2`, constructs
     an actual `GridLaunchedOrdinary` via `fwdFrames`, and shows sentinel `99`
     remains instead of `Spec.forward ... = 11`.
3. `backward_correct`:
   - `N T V C BLOCK : Nat`, `idx doutR dwte dwpe : RegionName`, `s : BlockState`,
     `hRegs : [idx, doutR, dwte, dwpe].Nodup`, `hC : C ≤ BLOCK`, `raw` with
     `hRange`/`hIdx`, `dout` with `hDout`, `dLmHead` with `hLmHead`.
   - Witness fixes `N = 3, T = 2, V = 3, C = 2, BLOCK = 4`, `raw = ![1, 2, 1]`,
     distinct nonzero `dout`, initial tied `dLmHead = 2`, checking repeated-id
     accumulation (`dwte[1, 1]`: `2 + 5 + 17 = 24`), position wrap-around
     (`dwpe[0, 0]`: `3 + 13 = 16`), and distinct token (`dwte[2, 0]`: `2 + 7 = 9`).
4. `storeScatter_fails`:
   - `N V C BLOCK T : Nat`, `idx doutR dwte dwpe : RegionName`, `hReg : dwte ≠ dwpe`,
     `hC : C ≤ BLOCK`, `s : BlockState`, `raw` with `hRange`/`hIdx`, distinct
     `n₁ ≠ n₂ : Fin N` with `raw n₁ = raw n₂`, `c : Fin C`, `h₁`, `h₂`.
   - Witness fixes the same `N = 3, T = 2, V = 3, C = 2, BLOCK = 4`, `raw = ![1, 2, 1]`
     state at `n₁ = 0, n₂ = 2, c = 1`, proving runs exist, every schedule sums
     to `0` (`2 + 0 = 2 ≠ 24`), and no ordinary launch exists. -/

namespace VeriTile.Bench.NanoGPT.Embedding.Witness
open VeriTile.Triton VeriTile.Bench.NanoGPT.Embedding

def idxR : RegionName := ⟨"idx"⟩
def wteR : RegionName := ⟨"wte"⟩
def wpeR : RegionName := ⟨"wpe"⟩
def outR : RegionName := ⟨"out"⟩
def doutR : RegionName := ⟨"dout"⟩
def dwteR : RegionName := ⟨"dwte"⟩
def dwpeR : RegionName := ⟨"dwpe"⟩

/-! ### Shared multi-token, multi-channel, repeated-id forward/backward fixture -/

def raw3 : Fin 3 → ℤ := ![1, 2, 1]
theorem hRange3 : Spec.IdsInRange 3 raw3 := by decide

noncomputable def wte3 : Fin 3 → Fin 2 → ℝ :=
  ![![1, 2], ![10, 20], ![100, 200]]

noncomputable def wpe2 : Fin 2 → Fin 2 → ℝ :=
  ![![3, 4], ![30, 40]]

noncomputable def fwdState : BlockState :=
  { mem := fun r o =>
      if r = idxR then
        if h : o < 3 then MemCell.of .int (raw3 ⟨o, h⟩) else MemCell.of .int 0
      else if r = wteR then
        if h : o / 2 < 3 then MemCell.real (wte3 ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else if r = wpeR then
        if h : o / 2 < 2 then MemCell.real (wpe2 ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

private theorem fwdState_hIdx : ∀ n : Fin 3, fwdState.readMemValue .int idxR n = raw3 n := by
  intro n; fin_cases n <;> rfl

private theorem fwdState_hWte :
    ∀ (v : Fin 3) (c : Fin 2), fwdState.readMem wteR (v * 2 + c) = wte3 v c := by
  intro v c
  fin_cases v <;> fin_cases c <;>
    simp [fwdState, BlockState.readMem, idxR, wteR, wte3]

private theorem fwdState_hWpe :
    ∀ (t : Fin 2) (c : Fin 2), fwdState.readMem wpeR (t * 2 + c) = wpe2 t c := by
  intro t c
  fin_cases t <;> fin_cases c <;>
    simp [fwdState, BlockState.readMem, idxR, wteR, wpeR, wpe2]

/-- Committed non-degenerate witness for `forward_correct`: `N = 3`, `T = 2`,
`V = 3`, `C = 2`, `BLOCK = 4`, `raw = ![1, 2, 1]`, initial `out = 99`.
An ordinary launch exists, and every ordinary launch overwrites `99` with
`13, 24` (token 0, id 1, pos 0), `130, 240` (token 1, id 2, pos 1), and
`13, 24` (token 2, id 1, pos `2 % 2 = 0`). -/
theorem forward_correct_witness :
    (∃ sFinal, Nonempty (Kernel.GridLaunchedOrdinary
      (fwd idxR wteR wpeR outR 2 2 4) (tokenGrid 3) fwdState sFinal)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (fwd idxR wteR wpeR outR 2 2 4) (tokenGrid 3) fwdState sFinal →
      sFinal.readMem outR 0 = 13 ∧ sFinal.readMem outR 1 = 24 ∧
      sFinal.readMem outR 2 = 130 ∧ sFinal.readMem outR 3 = 240 ∧
      sFinal.readMem outR 4 = 13 ∧ sFinal.readMem outR 5 = 24 ∧
      sFinal.readMem outR 0 ≠ fwdState.readMem outR 0 := by
  have h := forward_correct (N := 3) (T := 2) (V := 3) (C := 2) (BLOCK := 4)
    (by decide) (by decide) idxR wteR wpeR outR (by decide) fwdState
    raw3 hRange3 fwdState_hIdx wte3 fwdState_hWte wpe2 fwdState_hWpe
  refine ⟨h.1, fun sFinal hL => ?_⟩
  have h00 := h.2 sFinal hL 0 0
  have h01 := h.2 sFinal hL 0 1
  have h10 := h.2 sFinal hL 1 0
  have h11 := h.2 sFinal hL 1 1
  have h20 := h.2 sFinal hL 2 0
  have h21 := h.2 sFinal hL 2 1
  simp only [Spec.forward, Spec.ids, raw3, wte3, wpe2, Fin.val_zero, Fin.val_one, Fin.val_two] at h00 h01 h10 h11 h20 h21
  have h00' : sFinal.readMem outR 0 = 13 := by simpa using h00.trans (by norm_num)
  have h01' : sFinal.readMem outR 1 = 24 := by simpa using h01.trans (by norm_num)
  have h10' : sFinal.readMem outR 2 = 130 := by
    have hidx1 : (raw3 1).toNat = 2 := rfl
    have hw20 : wte3 2 0 = 100 := rfl
    have hp10 : wpe2 1 0 = 30 := rfl
    simpa [hidx1, hw20, hp10] using (h.2 sFinal hL 1 0).trans (by
      simp only [Spec.forward, Spec.ids, Fin.val_one]
      simp [hidx1, hw20, hp10]; norm_num)
  have h11' : sFinal.readMem outR 3 = 240 := by
    have hidx1 : (raw3 1).toNat = 2 := rfl
    have hw21 : wte3 2 1 = 200 := rfl
    have hp11 : wpe2 1 1 = 40 := rfl
    simpa [hidx1, hw21, hp11] using (h.2 sFinal hL 1 1).trans (by
      simp only [Spec.forward, Spec.ids, Fin.val_one]
      simp [hidx1, hw21, hp11]; norm_num)
  have h20' : sFinal.readMem outR 4 = 13 := by
    have hidx2 : (raw3 2).toNat = 1 := rfl
    have hw10 : wte3 1 0 = 10 := rfl
    have hp00 : wpe2 0 0 = 3 := rfl
    simpa [hidx2, hw10, hp00] using (h.2 sFinal hL 2 0).trans (by
      simp only [Spec.forward, Spec.ids, Fin.val_two]
      simp [hidx2, hw10, hp00]; norm_num)
  have h21' : sFinal.readMem outR 5 = 24 := by
    have hidx2 : (raw3 2).toNat = 1 := rfl
    have hw11 : wte3 1 1 = 20 := rfl
    have hp01 : wpe2 0 1 = 4 := rfl
    simpa [hidx2, hw11, hp01] using (h.2 sFinal hL 2 1).trans (by
      simp only [Spec.forward, Spec.ids, Fin.val_two]
      simp [hidx2, hw11, hp01]; norm_num)
  have h99 : fwdState.readMem outR 0 = 99 := by
    simp [fwdState, BlockState.readMem, idxR, wteR, wpeR, outR]
  refine ⟨h00', h01', h10', h11', h20', h21', ?_⟩
  rw [h00', h99]
  norm_num

/-! ### Witness for `forward_fails_without_block` (`C = 3, BLOCK = 2`) -/

def raw1 : Fin 1 → ℤ := ![0]
theorem hRange1 : Spec.IdsInRange 1 raw1 := by decide
noncomputable def wte1x3 : Fin 1 → Fin 3 → ℝ := fun _ c => if c.val = 2 then 10 else 0
noncomputable def wpe1x3 : Fin 1 → Fin 3 → ℝ := fun _ c => if c.val = 2 then 1 else 0

noncomputable def truncState : BlockState :=
  { mem := fun r o =>
      if r = idxR then MemCell.of .int 0
      else if r = wteR then MemCell.real (if o = 2 then 10 else 0)
      else if r = wpeR then MemCell.real (if o = 2 then 1 else 0)
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Committed non-degenerate witness for `forward_fails_without_block`: on
`N = 1, T = 1, V = 1, C = 3, BLOCK = 2`, an ordinary launch exists (so the
statement is non-vacuous) and leaves lane `c = 2` at sentinel `99`, differing
from `Spec.forward ... = 11`. -/
theorem forward_fails_without_block_witness :
    ∃ sFinal, Nonempty (Kernel.GridLaunchedOrdinary
        (fwd idxR wteR wpeR outR 1 3 2) (tokenGrid 1) truncState sFinal) ∧
      sFinal.mem outR 2 = MemCell.real 99 ∧
      sFinal.readMem outR 2 ≠ Spec.forward (N := 1) (T := 1) (V := 1) (C := 3)
        (by decide) (Spec.ids raw1 hRange1) wte1x3 wpe1x3 0 ⟨2, by decide⟩ := by
  let frames := fwdFrames (N := 1) idxR wteR wpeR outR 1 3 2 truncState
  let hDisj := fwdFrames_disjoint (N := 1) idxR wteR wpeR outR 1 3 2 truncState
  have hEx : ∃ sFinal, Nonempty (Kernel.GridLaunchedOrdinary
      (fwd idxR wteR wpeR outR 1 3 2) (tokenGrid 1) truncState sFinal) :=
    ⟨_, ⟨⟨frames, hDisj, rfl⟩⟩⟩
  obtain ⟨sFinal, ⟨hL⟩⟩ := hEx
  have hkeep := forward_fails_without_block (N := 1) (T := 1) (C := 3) (BLOCK := 2)
    idxR wteR wpeR outR truncState sFinal hL 0 ⟨2, by decide⟩ (by decide)
  have hmem : sFinal.mem outR 2 = MemCell.real 99 := by
    simpa [truncState, idxR, wteR, wpeR, outR] using hkeep
  refine ⟨sFinal, ⟨hL⟩, hmem, ?_⟩
  have hread : sFinal.readMem outR 2 = 99 := by simp [BlockState.readMem, hmem]
  have hspec : Spec.forward (N := 1) (T := 1) (V := 1) (C := 3)
      (by decide) (Spec.ids raw1 hRange1) wte1x3 wpe1x3 0 ⟨2, by decide⟩ = 11 := by
    simp [Spec.forward, wte1x3, wpe1x3]
    norm_num
  rw [hread, hspec]
  norm_num

/-! ### Witnesses for `backward_correct` and `storeScatter_fails` -/

noncomputable def dout3 : Fin 3 → Fin 2 → ℝ :=
  ![![3, 5], ![7, 11], ![13, 17]]

noncomputable def dLmHead3 : Fin 3 → Fin 2 → ℝ := fun _ _ => 2

noncomputable def bwdState : BlockState :=
  { mem := fun r o =>
      if r = idxR then
        if h : o < 3 then MemCell.of .int (raw3 ⟨o, h⟩) else MemCell.of .int 0
      else if r = doutR then
        if h : o / 2 < 3 then MemCell.real (dout3 ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else if r = dwteR then MemCell.real 2
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

private theorem bwdState_hIdx : ∀ n : Fin 3, bwdState.readMemValue .int idxR n = raw3 n := by
  intro n; fin_cases n <;> rfl

private theorem bwdState_hDout :
    ∀ (n : Fin 3) (c : Fin 2), bwdState.readMem doutR (n * 2 + c) = dout3 n c := by
  intro n c
  fin_cases n <;> fin_cases c <;>
    simp [bwdState, BlockState.readMem, idxR, doutR, dout3]

private theorem bwdState_hLmHead :
    ∀ (v : Fin 3) (c : Fin 2), bwdState.readMem dwteR (v * 2 + c) = dLmHead3 v c := by
  intro v c
  simp [bwdState, BlockState.readMem, idxR, doutR, dwteR, dLmHead3]

/-- Committed non-degenerate witness for `backward_correct`: `N = 3`, `T = 2`,
`V = 3`, `C = 2`, `BLOCK = 4`, `raw = ![1, 2, 1]`, `dout = [[3, 5], [7, 11], [13, 17]]`,
and initial tied `dLmHead = 2`. Exercises repeated-id accumulation (`dwte[1, 1]`:
`2 + 5 + 17 = 24`), position wrap-around (`dwpe[0, 0]`: `3 + 13 = 16`), and a
distinct token (`dwte[2, 0]`: `2 + 7 = 9`) across every event permutation. -/
theorem backward_correct_witness :
    Nonempty ((i : GridIndex (tokenGrid 3)) →
      Kernel.ProgramRun (bwd idxR doutR dwteR dwpeR 2 2 4) (tokenGrid 3) bwdState i) ∧
    ∀ (runs : (i : GridIndex (tokenGrid 3)) →
          Kernel.ProgramRun (bwd idxR doutR dwteR dwpeR 2 2 4) (tokenGrid 3) bwdState i)
      (sched : Trace), sched.Perm (allEvents runs) →
      bwdState.readMem dwteR 3 + Trace.atomicAddRealSum sched (dwteR, 3) = 24 ∧
      bwdState.readMem dwteR 4 + Trace.atomicAddRealSum sched (dwteR, 4) = 9 ∧
      Trace.atomicAddRealSum sched (dwpeR, 0) = 16 := by
  have h := backward_correct (N := 3) (T := 2) (V := 3) (C := 2) (BLOCK := 4)
    idxR doutR dwteR dwpeR bwdState (by decide) (by decide) (fun _ => by decide)
    raw3 hRange3 bwdState_hIdx dout3 bwdState_hDout dLmHead3 bwdState_hLmHead
  refine ⟨⟨fun i => ⟨_, _, (h.1 i).choose_spec.choose_spec⟩⟩, fun runs sched hPerm => ?_⟩
  have hw11 := (h.2 runs sched hPerm).1 1 1
  have hw20 := (h.2 runs sched hPerm).1 2 0
  have hp00 := (h.2 runs sched hPerm).2 0 0
  have hspec11 : Spec.wteGradTied dLmHead3 (Spec.ids raw3 hRange3) dout3 1 1 = 24 := by
    simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, raw3, dLmHead3, dout3,
      Finset.sum_filter, Fin.sum_univ_three]
    norm_num
  have hspec20 : Spec.wteGradTied dLmHead3 (Spec.ids raw3 hRange3) dout3 2 0 = 9 := by
    simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, raw3, dLmHead3, dout3,
      Finset.sum_filter, Fin.sum_univ_three]
    norm_num
  have hspecp00 : Spec.wpeGrad (T := 2) dout3 0 0 = 16 := by
    simp [Spec.wpeGrad, dout3, Finset.sum_filter, Fin.sum_univ_three]
    norm_num
  refine ⟨?_, ?_, ?_⟩
  · simpa [hspec11] using hw11
  · simpa [hspec20] using hw20
  · simpa [hspecp00] using hp00

/-- Committed non-degenerate witness for `storeScatter_fails` on the same
`N = 3, T = 2, V = 3, C = 2, BLOCK = 4` repeated-id fixture (`n₁ = 0, n₂ = 2`,
shared id `1`, channel `c = 1`). Program runs exist, every schedule sums to `0`
(`2 + 0 ≠ 24`), and no ordinary launch exists. -/
theorem storeScatter_fails_witness :
    Nonempty ((i : GridIndex (tokenGrid 3)) →
      Kernel.ProgramRun (sto idxR doutR dwteR dwpeR 2 2 4) (tokenGrid 3) bwdState i) ∧
    (∀ (runs : (i : GridIndex (tokenGrid 3)) →
          Kernel.ProgramRun (sto idxR doutR dwteR dwpeR 2 2 4) (tokenGrid 3) bwdState i)
      (sched : Trace), sched.Perm (allEvents runs) →
      Trace.atomicAddRealSum sched (dwteR, 3) = 0 ∧
      bwdState.readMem dwteR 3 + Trace.atomicAddRealSum sched (dwteR, 3) ≠ 24) ∧
    ∀ sFinal, IsEmpty (Kernel.GridLaunchedOrdinary
      (sto idxR doutR dwteR dwpeR 2 2 4) (tokenGrid 3) bwdState sFinal) := by
  have h1 : bwdState.readMem doutR ((0 : Fin 3) * 2 + (1 : Fin 2)) ≠
      bwdState.readMem dwteR ((raw3 0).toNat * 2 + (1 : Fin 2)) := by
    simp [bwdState, BlockState.readMem, idxR, doutR, dwteR, dout3, raw3]
  have h2 : bwdState.readMem doutR ((2 : Fin 3) * 2 + (1 : Fin 2)) ≠
      bwdState.readMem dwteR ((raw3 0).toNat * 2 + (1 : Fin 2)) := by
    simp [bwdState, BlockState.readMem, idxR, doutR, dwteR, dout3, raw3]
  have h := storeScatter_fails (N := 3) (V := 3) (C := 2) (BLOCK := 4) (T := 2)
    idxR doutR dwteR dwpeR (by decide) (by decide) (by decide) bwdState raw3 hRange3 bwdState_hIdx
    0 2 (by decide) rfl 1 h1 h2
  refine ⟨⟨fun i => ⟨_, _, (h.1 i).choose_spec⟩⟩, fun runs sched hPerm => ?_, h.2.2⟩
  have h0 := h.2.1 runs sched hPerm (dwteR, 3)
  have hinit : bwdState.readMem dwteR 3 = 2 := by
    simp [bwdState, BlockState.readMem, idxR, doutR, dwteR]
  refine ⟨h0, ?_⟩
  rw [h0, hinit]
  norm_num

/-! ### Independent refutation attempt: aliasing `dwte = dwpe` violates `backward_correct` -/

def sharedR : RegionName := ⟨"shared"⟩
def rawAlias : Fin 2 → ℤ := ![0, 0]
theorem hRangeAlias : Spec.IdsInRange 2 rawAlias := by decide
noncomputable def doutAlias : Fin 2 → Fin 1 → ℝ := fun n _ => if n = 0 then 3 else 5
noncomputable def dLmHeadAlias : Fin 2 → Fin 1 → ℝ := fun _ _ => 0

noncomputable def aliasState : BlockState :=
  { mem := fun r o =>
      if r = idxR then MemCell.of .int 0
      else if r = doutR then MemCell.real (if o = 0 then 3 else 5)
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Independent refutation attempt: dropping `hRegs` (`[idx, doutR, dwte, dwpe].Nodup`)
by aliasing `dwte = dwpe = "shared"` refutes the `backward_correct` postcondition.
On `N = 2, T = 1, V = 2, C = BLOCK = 1`, `idx = [0, 0]`, `dout = [3, 5]`,
`dLmHead = 0`, program runs exist, yet every event schedule adds both `wte` and
`wpe` updates into `("shared", 0)`, yielding `16 ≠ 8 = Spec.wteGradTied ...`. -/
theorem refute_backward_aliased_dwte_dwpe :
    Nonempty ((i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (bwd idxR doutR sharedR sharedR 1 1 1) (tokenGrid 2) aliasState i) ∧
    ∀ (runs : (i : GridIndex (tokenGrid 2)) →
          Kernel.ProgramRun (bwd idxR doutR sharedR sharedR 1 1 1) (tokenGrid 2) aliasState i)
      (sched : Trace), sched.Perm (allEvents runs) →
      aliasState.readMem sharedR 0 + Trace.atomicAddRealSum sched (sharedR, 0) = 16 ∧
      aliasState.readMem sharedR 0 + Trace.atomicAddRealSum sched (sharedR, 0) ≠
        Spec.wteGradTied dLmHeadAlias (Spec.ids rawAlias hRangeAlias) doutAlias 0 0 := by
  refine ⟨⟨fun i => ?_⟩, fun runs sched hPerm => ?_⟩
  · let hF := backward_trace idxR doutR sharedR sharedR 1 1 1
      (Kernel.threadIdOf i) (aliasState.withGridIndex i) (by decide)
    exact ⟨_, hF.choose, hF.choose_spec⟩
  · have hsum : Trace.atomicAddRealSum sched (sharedR, 0) = 16 := by
      rw [SumLemmas.atomicAddRealSum_perm hPerm, allEvents_sum]
      have hterm : ∀ i : GridIndex (tokenGrid 2),
          Trace.atomicAddRealSum (runs i).trace (sharedR, 0) =
            2 * doutAlias (tokenOf i) 0 := by
        intro i
        rw [run_trace, SumLemmas.atomicAddRealSum_append, rowEvents_sum, rowEvents_sum]
        have hi0 : aliasState.readMemValue .int idxR (tokenOf i) = 0 := rfl
        have hdo : aliasState.readMem doutR (tokenOf i).val = doutAlias (tokenOf i) 0 := by
          generalize tokenOf i = n
          fin_cases n <;> simp [aliasState, doutAlias, BlockState.readMem, idxR, doutR]
        simp only [hi0, Fin.sum_univ_one, Fin.val_zero, zero_mul, add_zero, mul_one,
          Nat.mod_one, zero_lt_one, true_and, ↓reduceIte]
        change (if (sharedR, 0) = (sharedR, 0) then aliasState.readMem doutR (tokenOf i).val else 0) +
            aliasState.readMem doutR (tokenOf i).val = 2 * doutAlias (tokenOf i) 0
        rw [if_pos rfl, hdo]
        ring
      simp only [hterm]
      rw [Fintype.sum_equiv (gridEquiv 2) (fun i => 2 * doutAlias (tokenOf i) 0)
        (fun n => 2 * doutAlias n 0) (fun _ => rfl)]
      simp [Fin.sum_univ_two, doutAlias]
      norm_num
    have h0 : aliasState.readMem sharedR 0 = 0 := by
      simp [aliasState, BlockState.readMem, idxR, doutR, sharedR]
    have hspec : Spec.wteGradTied dLmHeadAlias (Spec.ids rawAlias hRangeAlias) doutAlias 0 0 = 8 := by
      simp [Spec.wteGradTied, Spec.wteGrad, Spec.ids, rawAlias, dLmHeadAlias, doutAlias,
        Finset.sum_filter, Fin.sum_univ_two]
      norm_num
    rw [h0, hsum, hspec]
    constructor <;> norm_num

#axiomsClean forward_correct_witness
#axiomsClean forward_fails_without_block_witness
#axiomsClean backward_correct_witness
#axiomsClean storeScatter_fails_witness
#axiomsClean refute_backward_aliased_dwte_dwpe

end VeriTile.Bench.NanoGPT.Embedding.Witness
