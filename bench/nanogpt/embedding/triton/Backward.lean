import bench.nanogpt.embedding.triton.Kernels
import VeriTile.Triton.Concurrency.Atomic
import bench.nanogpt.embedding.Spec
import VeriTile.Meta.Specification
import VeriTile.Meta.StatementAudit

/-! Backward kernel: each program's atomic events, computed from the kernel, and the
Real sum of the payloads at every cell over every order of all programs' events. -/

namespace VeriTile.Bench.NanoGPT.Embedding
open VeriTile.Triton Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

/-- A masked scatter of memory writes leaves the registers unchanged. -/
@[simp] theorem foldl_writeMem_regs {α : Type} (l : List α) (p : α → Prop) [DecidablePred p]
    (r : RegionName) (o : α → Nat) (v : BlockState → α → ℝ) (s : BlockState) :
    (l.foldl (fun acc i => if p i then acc.writeMem r (o i) (v acc i) else acc) s).regs = s.regs := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih => by_cases h : p a <;> simp only [List.foldl_cons, h, if_true, if_false, ih]; rfl

/-- The atomic-add events of program `n` into `dst`: lane `j < C` adds
`dout[n * C + j]` at offset `off j`. -/
noncomputable def rowEvents (tid : ThreadId) (dst dout : RegionName) (off : Nat → Nat) (n C BLOCK : Nat)
    (s : BlockState) : Trace :=
  (TileShape.allIndices [BLOCK]).filterMap fun i =>
    if (i.1 : Nat) < C then
      some (Stmt.atomicTraceEvent tid dst (off i.1) .real (some (s.readMem dout (n * C + i.1))))
    else none

theorem backward_trace (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) (tid : ThreadId)
    (s : BlockState) :
    ∃ F, Kernel.AtomicTraceStatefulList tid (backwardKernel idx dout dwte dwpe T C BLOCK).toAlgKernel.body s
      = some (rowEvents tid dwte dout (fun j => Int.toNat (s.readMemValue .int idx (s.pids 0) * C + j))
                (s.pids 0) C BLOCK s ++
              rowEvents tid dwpe dout (fun j => s.pids 0 % T * C + j) (s.pids 0) C BLOCK s, F) := by
  simp only [backwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [Kernel.AtomicTraceStatefulList, Stmt.atomicTraceEvents, stepStmt,
    Stmt.evalMask, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt, rowEvents]
  congr 1 <;> apply List.filterMap_congr <;> intro x _ <;> split_ifs <;> simp_all

/-! ### Real sums of atomic-add payloads -/

namespace SumLemmas

theorem foldl_add_eq {α : Type} (f : α → ℝ) (l : List α) (a : ℝ) :
    l.foldl (fun acc x => acc + f x) a = a + (l.map f).sum := by
  induction l generalizing a with
  | nil => simp
  | cons x l ih => simp [ih, add_assoc]

theorem atomicAddRealSum_eq (t : Trace) (cell : MemCellAddr) :
    t.atomicAddRealSum cell = ((t.atomicAddValues cell).map MemCell.realPayload).sum := by
  simp [Trace.atomicAddRealSum, foldl_add_eq]

theorem atomicAddRealSum_append (t₁ t₂ : Trace) (cell : MemCellAddr) :
    (t₁ ++ t₂).atomicAddRealSum cell = t₁.atomicAddRealSum cell + t₂.atomicAddRealSum cell := by
  simp [atomicAddRealSum_eq, Trace.atomicAddValues, Trace.rmwValuesAt, List.filterMap_append]

/-- The sum does not depend on the order of the events. -/
theorem atomicAddRealSum_perm {t₁ t₂ : Trace} (h : t₁.Perm t₂) (cell : MemCellAddr) :
    t₁.atomicAddRealSum cell = t₂.atomicAddRealSum cell := by
  simp only [atomicAddRealSum_eq, Trace.atomicAddValues, Trace.rmwValuesAt]
  exact ((h.filterMap _).map _).sum_eq

theorem atomicAddRealSum_flatMap {α : Type} (l : List α) (f : α → Trace) (cell : MemCellAddr) :
    Trace.atomicAddRealSum (l.flatMap f) cell = (l.map fun a => (f a).atomicAddRealSum cell).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [List.flatMap_cons, atomicAddRealSum_append, ih]

theorem atomicAddRealSum_filterMap {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (e : α → TraceEvent) (cell : MemCellAddr) :
    Trace.atomicAddRealSum (l.filterMap fun a => if P a then some (e a) else none) cell =
      (l.map fun a => if P a then Trace.atomicAddRealSum [e a] cell else 0).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
      by_cases h : P a
      · rw [List.filterMap_cons, if_pos h]
        dsimp only
        rw [show e a :: l.filterMap _ = [e a] ++ l.filterMap _ from rfl, atomicAddRealSum_append, ih]
        simp [h]
      · rw [List.filterMap_cons, if_neg h]
        simp [h, ih]

theorem atomicAddRealSum_single (tid : ThreadId) (r : RegionName) (o : Nat) (x : ℝ)
    (cell : MemCellAddr) :
    Trace.atomicAddRealSum [Stmt.atomicTraceEvent tid r o .real (some x)] cell =
      if (r, o) = cell then x else 0 := by
  by_cases h : (r, o) = cell
  · subst h; rw [if_pos rfl]; exact Trace.atomicAddRealSum_single_real tid r o x
  · rw [if_neg h]
    obtain ⟨r', o'⟩ := cell
    simp only [Prod.mk.injEq] at h
    unfold Trace.atomicAddRealSum Trace.atomicAddValues Trace.rmwValuesAt TraceEvent.rmwValue?
      MemoryEvent.rmwValue? Stmt.atomicTraceEvent
    simp only [List.filterMap_cons, List.filterMap_nil]
    simp [h]

end SumLemmas

open SumLemmas

theorem allIndices_one (B : Nat) :
    TileShape.allIndices [B] = (List.finRange B).map fun j => (j, PUnit.unit) := by
  simp only [TileShape.allIndices]
  induction List.finRange B <;> simp_all

theorem rowEvents_sum (tid : ThreadId) (dst dout : RegionName) (off : Nat → Nat)
    (n C BLOCK : Nat) (s : BlockState) (cell : MemCellAddr) :
    (rowEvents tid dst dout off n C BLOCK s).atomicAddRealSum cell =
      ∑ j : Fin BLOCK, if (j : Nat) < C ∧ (dst, off j) = cell then s.readMem dout (n * C + j) else 0 := by
  rw [rowEvents, atomicAddRealSum_filterMap, allIndices_one, Fin.sum_univ_def, List.map_map]
  congr 1
  apply List.map_congr_left
  intro j _
  simp only [Function.comp, atomicAddRealSum_single]
  by_cases h1 : (j : Nat) < C <;> by_cases h2 : (dst, off j) = cell <;> simp [h1, h2]

/-! ### The token grid -/

/-- One program per token. -/
abbrev tokenGrid (N : Nat) : Grid := { dims := [N] }

theorem axis_eq_zero {N : Nat} (a : Fin (tokenGrid N).rank) : a.val = 0 := by
  have h := a.isLt
  change a.val < 1 at h
  omega

/-- The token of a program. -/
def tokenOf {N : Nat} (i : GridIndex (tokenGrid N)) : Fin N := i ⟨0, by simp⟩

def gridEquiv (N : Nat) : GridIndex (tokenGrid N) ≃ Fin N where
  toFun := tokenOf
  invFun n := fun a => ⟨n.val, by simp⟩
  left_inv i := by
    funext a
    obtain ⟨a, ha⟩ := a
    obtain rfl : a = 0 := by simpa using ha
    rfl
  right_inv n := rfl

@[simp] theorem withGridIndex_pids_zero {N : Nat} (s : BlockState) (i : GridIndex (tokenGrid N)) :
    (s.withGridIndex i).pids 0 = (tokenOf i).val := by
  simp [BlockState.withGridIndex, tokenOf, GridIndex.toPids]

@[simp] theorem withGridIndex_readMem {g : Grid} (s : BlockState) (i : GridIndex g) (r : RegionName)
    (o : Nat) : (s.withGridIndex i).readMem r o = s.readMem r o := rfl

@[simp] theorem withGridIndex_readMemValue {g : Grid} (s : BlockState) (i : GridIndex g)
    (d : TileDType) (r : RegionName) (o : Nat) :
    (s.withGridIndex i).readMemValue d r o = s.readMemValue d r o := rfl

/-! ### Row arithmetic -/

theorem row_eq {a b j c C : Nat} (hj : j < C) (hc : c < C) (h : a * C + j = b * C + c) :
    a = b ∧ j = c := by
  have hm := congrArg (· % C) h
  simp only [add_comm (a * C), add_comm (b * C), Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt hj, Nat.mod_eq_of_lt hc] at hm
  subst hm
  exact ⟨Nat.eq_of_mul_eq_mul_right (by omega) (Nat.add_right_cancel h), rfl⟩

theorem toNat_row (z : ℤ) (hz : 0 ≤ z) (C j : Nat) : (z * C + j).toNat = z.toNat * C + j := by
  have : z * C + j = ((z.toNat * C + j : ℕ) : ℤ) := by
    push_cast [Int.toNat_of_nonneg hz]; ring
  rw [this, Int.toNat_natCast]

/-- Exactly lane `c` of a program whose row is `a` hits cell `v * C + c`, and only if `a = v`. -/
theorem row_sum (dst : RegionName) (a v c C BLOCK : Nat) (hc : c < C) (hCB : C ≤ BLOCK)
    (val : Fin BLOCK → ℝ) :
    (∑ j : Fin BLOCK, if (j : Nat) < C ∧ (dst, a * C + j) = (dst, v * C + c) then val j else 0) =
      if a = v then val ⟨c, by omega⟩ else 0 := by
  rw [Finset.sum_eq_single ⟨c, by omega⟩]
  · simp only [hc, true_and, Prod.mk.injEq]
    by_cases h : a = v
    · subst h; simp
    · rw [if_neg, if_neg h]
      exact fun hEq => h (row_eq hc hc hEq).1
  · intro j _ hj
    rw [if_neg]
    rintro ⟨hjC, hEq⟩
    simp only [Prod.mk.injEq, true_and] at hEq
    exact hj (Fin.ext (row_eq hjC hc hEq).2)
  · simp

theorem region_sum_zero (dst r : RegionName) (h : dst ≠ r) (BLOCK C : Nat) (off : Fin BLOCK → Nat)
    (o : Nat) (val : Fin BLOCK → ℝ) :
    (∑ j : Fin BLOCK, if (j : Nat) < C ∧ (dst, off j) = (r, o) then val j else 0) = 0 := by
  apply Finset.sum_eq_zero
  intro j _
  simp [h]

/-! ### The backward kernel over every schedule of its atomic events -/

/-- All atomic events of a launch, in some order. -/
noncomputable def allEvents {k : Kernel} {g : Grid} {s : BlockState}
    (runs : (i : GridIndex g) → Kernel.ProgramRun k g s i) : Trace :=
  (Finset.univ : Finset (GridIndex g)).toList.flatMap fun i => (runs i).trace

theorem allEvents_sum {k : Kernel} {g : Grid} {s : BlockState}
    (runs : (i : GridIndex g) → Kernel.ProgramRun k g s i) (cell : MemCellAddr) :
    Trace.atomicAddRealSum (allEvents runs) cell =
      ∑ i, Trace.atomicAddRealSum (runs i).trace cell := by
  rw [allEvents, atomicAddRealSum_flatMap, Finset.sum_map_toList]

abbrev bwd (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) : Kernel :=
  (backwardKernel idx dout dwte dwpe T C BLOCK).toAlgKernel

theorem run_trace (idx dout dwte dwpe : RegionName) (T C BLOCK N : Nat) (s : BlockState)
    (i : GridIndex (tokenGrid N))
    (run : Kernel.ProgramRun (bwd idx dout dwte dwpe T C BLOCK) (tokenGrid N) s i) :
    run.trace =
      rowEvents (Kernel.threadIdOf i) dwte dout
          (fun j => Int.toNat (s.readMemValue .int idx (tokenOf i) * C + j)) (tokenOf i) C BLOCK s ++
        rowEvents (Kernel.threadIdOf i) dwpe dout (fun j => (tokenOf i).val % T * C + j)
          (tokenOf i) C BLOCK s := by
  have h := run.h_trace
  obtain ⟨F, hF⟩ := backward_trace idx dout dwte dwpe T C BLOCK (Kernel.threadIdOf i) (s.withGridIndex i)
  unfold Kernel.AtomicTraceStateful at h
  rw [hF] at h
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  rw [← h.1]
  simp only [withGridIndex_pids_zero, withGridIndex_readMemValue, rowEvents, withGridIndex_readMem]

section Headline

variable {N T V C BLOCK : Nat} (idx doutR dwte dwpe : RegionName) (s : BlockState)

theorem prog_wte (hReg : dwte ≠ dwpe) (hC : C ≤ BLOCK) (raw : Fin N → ℤ)
    (hRange : Spec.IdsInRange V raw) (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (dout : Fin N → Fin C → ℝ) (hDout : ∀ (n : Fin N) (c : Fin C), s.readMem doutR (n * C + c) = dout n c)
    (i : GridIndex (tokenGrid N))
    (run : Kernel.ProgramRun (bwd idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s i)
    (v : Nat) (c : Fin C) :
    Trace.atomicAddRealSum run.trace (dwte, v * C + c) =
      if (raw (tokenOf i)).toNat = v then dout (tokenOf i) c else 0 := by
  rw [run_trace, atomicAddRealSum_append, rowEvents_sum, rowEvents_sum,
    region_sum_zero _ _ (Ne.symm hReg), add_zero]
  simp only [hIdx, toNat_row _ (hRange _).1]
  rw [row_sum _ _ _ _ _ _ c.isLt hC]
  exact if_congr Iff.rfl (hDout _ c) rfl

theorem prog_wpe (hReg : dwte ≠ dwpe) (hC : C ≤ BLOCK)
    (dout : Fin N → Fin C → ℝ) (hDout : ∀ (n : Fin N) (c : Fin C), s.readMem doutR (n * C + c) = dout n c)
    (i : GridIndex (tokenGrid N))
    (run : Kernel.ProgramRun (bwd idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s i)
    (t : Nat) (c : Fin C) :
    Trace.atomicAddRealSum run.trace (dwpe, t * C + c) =
      if (tokenOf i).val % T = t then dout (tokenOf i) c else 0 := by
  rw [run_trace, atomicAddRealSum_append, rowEvents_sum, rowEvents_sum,
    region_sum_zero _ _ hReg, zero_add, row_sum _ _ _ _ _ _ c.isLt hC]
  exact if_congr Iff.rfl (hDout _ c) rfl

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
The backward kernel, one program per token, under every
schedule of its atomic adds.

* **Completion:** every program runs to the end, and its atomic events are those
  of the kernel (`Kernel.AtomicTraceStateful`).
* **Every schedule:** the programs read only `idx` and `dout`, which no program
  writes, so their events do not depend on the schedule. For every order `sched`
  of all programs' events, a cell ends at its initial value plus the Real sum of
  the `atomic_add` payloads at it (`Trace.atomicAddRealSum`).
* **Tied weights:** the `wte` gradient buffer holds the `lm_head` weight gradient
  on entry, so it ends at `Spec.wteGradTied`; `dwpe` gains `Spec.wpeGrad`.

The ids satisfy the precondition `Spec.IdsInRange`; nothing is claimed for other
ids. The four regions are distinct (`hRegs`), so no program writes what another
reads. No floating-point claim is made. -/
specification backward_correct (hRegs : [idx, doutR, dwte, dwpe].Nodup) (hC : C ≤ BLOCK)
    (raw : Fin N → ℤ)
    (hRange : Spec.IdsInRange V raw) (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (dout : Fin N → Fin C → ℝ) (hDout : ∀ (n : Fin N) (c : Fin C), s.readMem doutR (n * C + c) = dout n c)
    (dLmHead : Fin V → Fin C → ℝ)
    (hLmHead : ∀ (v : Fin V) (c : Fin C), s.readMem dwte (v * C + c) = dLmHead v c) :
    (∀ i : GridIndex (tokenGrid N), ∃ trace final,
        Kernel.AtomicTraceStateful (bwd idx doutR dwte dwpe T C BLOCK) (Kernel.threadIdOf i)
          (s.withGridIndex i) trace final) ∧
    ∀ (runs : (i : GridIndex (tokenGrid N)) →
          Kernel.ProgramRun (bwd idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s i)
      (sched : Trace), sched.Perm (allEvents runs) →
      (∀ (v : Fin V) (c : Fin C),
        s.readMem dwte (v * C + c) + Trace.atomicAddRealSum sched (dwte, v * C + c) =
          Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout v c) ∧
      (∀ (t : Fin T) (c : Fin C),
        Trace.atomicAddRealSum sched (dwpe, t * C + c) = Spec.wpeGrad dout t c) := by
  have hReg : dwte ≠ dwpe := by simp_all
  refine ⟨fun i => ?_, fun runs sched hPerm => ⟨fun v c => ?_, fun t c => ?_⟩⟩
  · obtain ⟨F, hF⟩ := backward_trace idx doutR dwte dwpe T C BLOCK (Kernel.threadIdOf i) (s.withGridIndex i)
    exact ⟨_, F, hF⟩
  · rw [atomicAddRealSum_perm hPerm, allEvents_sum, hLmHead, Spec.wteGradTied, Spec.wteGrad,
      Finset.sum_filter]
    congr 1
    refine Fintype.sum_equiv (gridEquiv N) _ _ (fun i => ?_)
    rw [prog_wte idx doutR dwte dwpe s hReg hC raw hRange hIdx dout hDout i (runs i) v c]
    simp [gridEquiv, Spec.ids, Fin.ext_iff]
  · rw [atomicAddRealSum_perm hPerm, allEvents_sum, Spec.wpeGrad, Finset.sum_filter]
    refine Fintype.sum_equiv (gridEquiv N) _ _ (fun i => ?_)
    rw [prog_wpe idx doutR dwte dwpe s hReg hC dout hDout i (runs i) t c]
    simp [gridEquiv]

end Headline

#axiomsClean backward_correct

/-- Each active lane reads one upstream-gradient cell. Agreeing on those
cells suffices for equal row events, including their values and addresses. -/
private theorem rowEvents_congr {tid dst dout off n C BLOCK} {s t : BlockState}
    (agree : ∀ j : Fin BLOCK, j.val < C → s.readMem dout (n * C + j) = t.readMem dout (n * C + j)) :
    rowEvents tid dst dout off n C BLOCK s = rowEvents tid dst dout off n C BLOCK t := by
  unfold rowEvents
  apply List.filterMap_congr
  intro j _
  by_cases h : j.1.val < C
  · simp [h, agree j.1 h]
  · simp [h]

/-- Two actual runs at the same pid have the same ordered atomic events
if the chosen token ID and its active upstream-gradient lanes agree.
Registers and memory outside those reads may differ. -/
theorem program_trace_of_inputs {idx dout dwte dwpe T C BLOCK N} {s t : BlockState}
    (i : GridIndex (tokenGrid N))
    (left : Kernel.ProgramRun (bwd idx dout dwte dwpe T C BLOCK) (tokenGrid N) s i)
    (right : Kernel.ProgramRun (bwd idx dout dwte dwpe T C BLOCK) (tokenGrid N) t i)
    (idEq : s.readMemValue .int idx (tokenOf i) = t.readMemValue .int idx (tokenOf i))
    (gradEq : ∀ j : Fin BLOCK, j.val < C →
      s.readMem dout ((tokenOf i).val * C + j) = t.readMem dout ((tokenOf i).val * C + j)) :
    left.trace = right.trace := by
  rw [run_trace _ _ _ _ _ _ _ _ _ _ left, run_trace _ _ _ _ _ _ _ _ _ _ right, idEq]
  exact congrArg₂ List.append (rowEvents_congr gradEq) (rowEvents_congr gradEq)

private theorem outside_sum {dst : RegionName} {row rows C BLOCK o : Nat}
    (inRange : row < rows) (outside : rows*C ≤ o) (val : Fin BLOCK → ℝ) :
    (∑ j : Fin BLOCK, if (j : Nat) < C ∧ (dst, row*C+j) = (dst,o) then val j else 0) = 0 := by
  apply Finset.sum_eq_zero
  intro j _
  rw [if_neg]
  rintro ⟨active, cell⟩
  have eq := congrArg Prod.snd cell
  change row*C+j = o at eq
  have limit := Nat.mul_le_mul_right C (Nat.succ_le_of_lt inRange)
  rw [Nat.succ_mul] at limit
  omega

/-- Frame companion to the signed `backward_correct`: outside the allocated
token and position rows the sum of atomic-add payloads is zero in every
permutation of all programs' events. A nonempty position launch needs T>0.
The proof permits an empty launch, padded CTAs and C=0. -/
theorem backward_correct_frame {N T V C BLOCK : Nat} {idx dout dwte dwpe : RegionName}
    (s : BlockState) (distinct : dwte ≠ dwpe) (raw : Fin N → ℤ)
    (range : Spec.IdsInRange V raw) (ids : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (bwd idx dout dwte dwpe T C BLOCK) (tokenGrid N) s i)
    (sched : Trace) (order : sched.Perm (allEvents runs)) :
    (∀ o, V*C ≤ o → sched.atomicAddRealSum (dwte,o) = 0) ∧
    ((0 < N → 0 < T) → ∀ o, T*C ≤ o → sched.atomicAddRealSum (dwpe,o) = 0) := by
  constructor
  · intro o outside
    rw [atomicAddRealSum_perm order, allEvents_sum]
    apply Finset.sum_eq_zero
    intro i _
    rw [run_trace, atomicAddRealSum_append, rowEvents_sum, rowEvents_sum,
      region_sum_zero _ _ distinct.symm, add_zero]
    simp only [ids, toNat_row _ (range _).1]
    exact outside_sum (Spec.ids raw range (tokenOf i)).isLt outside _
  · intro positions o outside
    rw [atomicAddRealSum_perm order, allEvents_sum]
    apply Finset.sum_eq_zero
    intro i _
    have pos := positions (Nat.zero_lt_of_lt (tokenOf i).isLt)
    rw [run_trace, atomicAddRealSum_append, rowEvents_sum, rowEvents_sum,
      region_sum_zero _ _ distinct, zero_add]
    exact outside_sum (Nat.mod_lt _ pos) outside _

/-- For the host token grid N=B*T, any nonempty launch has a positive
position extent, as required by the position frame. -/
theorem positions_of_host_geometry {N B T : Nat} (host : N = B*T) : 0 < N → 0 < T := by
  subst N
  intro live
  by_contra h
  have zero : T = 0 := by omega
  simp [zero] at live

#axiomsClean positions_of_host_geometry
#axiomsClean program_trace_of_inputs
#axiomsClean backward_correct_frame

end VeriTile.Bench.NanoGPT.Embedding
