/-
tests/lean/GridAtomicVacuity

Regression for #790. `ExecFrame` frames one program's whole run, including its
own atomics, so a cell that the program's atomic changes lies in that frame's
write footprint. `GridLaunchedAtomic.observeAtomicCell` needs the same cell
outside the grid footprint. For the repo's split-K smoke kernel with at least
two programs, the launch witness and `hNoOrdinaryWrite` of row 30
(`splitKAtomicAdd_launched_sum`) therefore cannot hold together. For row 159
(the causal FA-1 backward kernel) at any size, the same hypotheses force every
block's dQ contribution to zero (`Row159` below).

If this file stops compiling because the contradiction is gone, the relation
was repaired: revisit the #790 annotations in `scripts/kernel-manifest.tsv`.
-/

import tests.lean.GridComposition
import VeriTile.Examples.FlashAttention1.Backward

namespace VeriTile.Bench.Examples.GridAtomicVacuity

open VeriTile.Triton
open VeriTile.Bench.Examples.GridComposition

/-- Any cell that program `idx`'s own framed run changes is in the grid write
footprint, for every launch witness. -/
theorem atomic_change_forces_footprint
    {k : Kernel} {g : Grid} {s sFinal : BlockState}
    (h : Kernel.GridLaunchedAtomic k g s sFinal)
    (idx : GridIndex g) (r : RegionName) (o : Nat)
    (hne : (h.frames idx).final.mem r o ≠ s.mem r o) :
    Kernel.GridWriteFootprint h.frames (r, o) := by
  refine Classical.byContradiction fun hnot => hne ?_
  have hw : ¬ (h.frames idx).writes (r, o) := fun hw => hnot ⟨idx, hw⟩
  exact (h.frames idx).mem_eq_of_not_written hw

-- Same term as the private `Grid1` of `tests.lean.GridComposition`; the final
-- `example` checks that row 30 accepts it.
abbrev G1 (n : Nat) : Grid := { dims := [n] }

def g1Index {n : Nat} (i : Fin n) : GridIndex (G1 n) :=
  fun a => match a with
    | ⟨0, _⟩ => i
    | ⟨_ + 1, h⟩ => absurd h (by simp [Grid.rank])

theorem g1Index_pid {n : Nat} (s : BlockState) (i : Fin n) :
    (s.withGridIndex (g1Index i)).pids 0 = i.val := by
  have h : (0 : Nat) < (G1 n).rank := by simp [Grid.rank]
  exact (BlockState.withGridIndex_pids_in_rank s (g1Index i) ⟨0, h⟩).trans rfl

/-- One run of `splitKAtomicAddKernel` adds its program id to the cell. -/
theorem splitK_exec_readMem (outReg : RegionName) (s f : BlockState)
    (h : exec (splitKAtomicAddKernel outReg) s = some f) :
    f.readMem outReg 0 = s.readMem outReg 0 + (s.pids 0 : ℝ) := by
  simp [exec, splitKAtomicAddKernel, stepStmts, stepStmt] at h
  subst h
  simp
  rfl

theorem splitK_changes (outReg : RegionName) (s f : BlockState)
    (h : exec (splitKAtomicAddKernel outReg) s = some f) (hp : s.pids 0 ≠ 0) :
    f.mem outReg 0 ≠ s.mem outReg 0 := by
  intro heq
  have h1 := splitK_exec_readMem outReg s f h
  have h2 : f.readMem outReg 0 = s.readMem outReg 0 := by
    simp [BlockState.readMem, heq]
  rw [h2] at h1
  have : (s.pids 0 : ℝ) = 0 := by linarith
  exact hp (by exact_mod_cast this)

/-- Row 30's launch witness and `hNoOrdinaryWrite` are jointly unsatisfiable
once the grid has at least two programs (program 1 adds 1 to the cell). -/
theorem splitK_hyps_unsat (outReg : RegionName) (n : Nat) (hn : 2 ≤ n)
    (s sFinal : BlockState)
    (hLaunch : Kernel.GridLaunchedAtomic (splitKAtomicAddKernel outReg) (G1 n) s sFinal)
    (hNoOrdinaryWrite : ¬ Kernel.GridWriteFootprint hLaunch.frames (outReg, 0)) :
    False := by
  let idx : GridIndex (G1 n) := g1Index ⟨1, hn⟩
  apply hNoOrdinaryWrite
  apply atomic_change_forces_footprint hLaunch idx
  exact splitK_changes outReg (s.withGridIndex idx) _ (hLaunch.frames idx).h_exec
    (by rw [g1Index_pid]; simp)

/-- The n = 2 instance. -/
theorem splitK_two_hyps_unsat (outReg : RegionName) (s sFinal : BlockState)
    (hLaunch : Kernel.GridLaunchedAtomic (splitKAtomicAddKernel outReg) (G1 2) s sFinal)
    (hNoOrdinaryWrite : ¬ Kernel.GridWriteFootprint hLaunch.frames (outReg, 0)) :
    False :=
  splitK_hyps_unsat outReg 2 le_rfl s sFinal hLaunch hNoOrdinaryWrite

-- Row 30's statement accepts this grid, so its hypotheses are the ones refuted above.
example (outReg : RegionName) (n : Nat) (s sFinal : BlockState)
    (hLaunch : Kernel.GridLaunchedAtomic (splitKAtomicAddKernel outReg) (G1 n) s sFinal)
    (contrib : GridIndex (G1 n) → ℝ)
    (h1 : ¬ Kernel.GridWriteFootprint hLaunch.frames (outReg, 0))
    (h2 : ∀ idx ∈ hLaunch.contributors,
        (hLaunch.runs idx).trace.atomicAddRealSum (outReg, 0) = contrib idx) :
    sFinal.readMem outReg 0 = s.readMem outReg 0 + hLaunch.contributors.sum contrib :=
  splitKAtomicAdd_launched_sum outReg n s sFinal hLaunch contrib h1 h2

#axiomsClean atomic_change_forces_footprint
#axiomsClean splitK_hyps_unsat
#axiomsClean splitK_two_hyps_unsat

/-! ### Row 159 at any size

`fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct` (manifest row
159): its launch witness, `hNoOrdinaryDQ`, owner/input and dK/dV write
hypotheses force every block's dQ contribution to zero, for all `M`, `D`, `Bk`
and `numKVBlocks`. So the row certifies only an identically zero dQ. -/

namespace Row159

open VeriTile.Examples VeriTile.Examples.FA1Backward
open BigOperators

theorem stepStmts_nil_some {s f : BlockState} (h : stepStmts [] s = some f) : f = s := by
  unfold stepStmts at h
  simpa using h.symm

theorem stepStmts_cons_some {st : Stmt} {rest : List Stmt} {s f : BlockState}
    (h : stepStmts (st :: rest) s = some f) :
    ∃ mid, stepStmt st s = some mid ∧ stepStmts rest mid = some f := by
  unfold stepStmts at h
  cases hst : stepStmt st s <;> simp [hst] at h
  exact ⟨_, rfl, h⟩

theorem stepStmts_append_some : ∀ (l₁ l₂ : List Stmt) (s mid f : BlockState),
    stepStmts l₁ s = some mid → stepStmts (l₁ ++ l₂) s = some f → stepStmts l₂ mid = some f := by
  intro l₁
  induction l₁ with
  | nil =>
      intro l₂ s mid f h1 h2
      have := stepStmts_nil_some h1
      subst this
      simpa using h2
  | cons st rest ih =>
      intro l₂ s mid f h1 h2
      obtain ⟨m1, hs1, hr1⟩ := stepStmts_cons_some h1
      rw [List.cons_append] at h2
      obtain ⟨m2, hs2, hr2⟩ := stepStmts_cons_some h2
      rw [hs1] at hs2
      cases hs2
      exact ih l₂ m1 mid f hr1 hr2

def isAssign : Stmt → Bool
  | .assign .. => Bool.true
  | _ => Bool.false

theorem stepStmt_assign_mem {st : Stmt} {s s' : BlockState} (ha : isAssign st = Bool.true)
    (h : stepStmt st s = some s') : s'.mem = s.mem := by
  cases st <;> simp [isAssign] at ha
  rename_i dtype shape name e
  unfold stepStmt at h
  cases hv : evalOp e s <;> simp [hv] at h
  subst h
  rfl

theorem stepStmts_assigns_mem : ∀ (l : List Stmt) (s s' : BlockState),
    (∀ st ∈ l, isAssign st = Bool.true) → stepStmts l s = some s' → s'.mem = s.mem := by
  intro l
  induction l with
  | nil =>
      intro s s' _ h
      rw [stepStmts_nil_some h]
  | cons st rest ih =>
      intro s s' ha h
      obtain ⟨mid, hs, hr⟩ := stepStmts_cons_some h
      exact (ih mid s' (fun x hx => ha x (List.mem_cons_of_mem _ hx)) hr).trans
        (stepStmt_assign_mem (ha st (List.mem_cons_self ..)) hs)

theorem foldl_mem_miss {α : Type} (f : BlockState → α → BlockState) (r : RegionName) (o : Nat) :
    ∀ (l : List α) (s : BlockState), (∀ acc, ∀ i ∈ l, (f acc i).mem r o = acc.mem r o) →
      (l.foldl f s).mem r o = s.mem r o := by
  intro l
  induction l with
  | nil => intro s _; rfl
  | cons hd tl ih =>
      intro s h
      rw [List.foldl_cons, ih _ (fun acc i hi => h acc i (List.mem_cons_of_mem _ hi))]
      exact h s hd (List.mem_cons_self ..)

theorem fold_add_readMem_miss {α : Type} (r : RegionName) (off : α → Nat) (x : α → ℝ) (o : Nat) :
    ∀ (l : List α) (s : BlockState), (∀ i ∈ l, off i ≠ o) →
      (l.foldl (fun acc i => acc.writeMem r (off i) (acc.readMem r (off i) + x i)) s).readMem r o
        = s.readMem r o := by
  intro l
  induction l with
  | nil => intro s _; rfl
  | cons hd tl ih =>
      intro s h
      rw [List.foldl_cons, ih _ (fun i hi => h i (List.mem_cons_of_mem _ hi))]
      rw [BlockState.writeMem_readMem, if_neg]
      rintro ⟨_, ho⟩
      exact h hd (List.mem_cons_self ..) ho.symm

theorem fold_add_readMem {α : Type} (r : RegionName) (off : α → Nat) (x : α → ℝ)
    (hinj : Function.Injective off) :
    ∀ (l : List α), l.Nodup → ∀ (s : BlockState) (i0 : α), i0 ∈ l →
      (l.foldl (fun acc i => acc.writeMem r (off i) (acc.readMem r (off i) + x i)) s).readMem r (off i0)
        = s.readMem r (off i0) + x i0 := by
  intro l
  induction l with
  | nil => intro _ s i0 hi0; simp at hi0
  | cons hd tl ih =>
      intro hnd s i0 hi0
      rw [List.nodup_cons] at hnd
      rw [List.foldl_cons]
      rcases List.mem_cons.1 hi0 with rfl | hmem
      · rw [fold_add_readMem_miss r off x (off i0) tl _ (fun i hi hEq => hnd.1 (hinj hEq ▸ hi))]
        simp
      · rw [ih hnd.2 _ i0 hmem]
        have hne : off i0 ≠ off hd := fun hEq => hnd.1 (hinj hEq ▸ hmem)
        rw [BlockState.writeMem_readMem, if_neg (fun h => hne h.2)]

theorem rowMajor_inj (M D : Nat) :
    Function.Injective (Offset.rowMajor2D (rows := M) (cols := D) 0 D) := by
  rintro ⟨a, b, ⟨⟩⟩ ⟨a', b', ⟨⟩⟩ h
  have h' : a.val * D + b.val = a'.val * D + b'.val := by
    simpa [Offset.rowMajor2D, Offset.strided] using h
  have hb := b.isLt
  have hb' := b'.isLt
  have hD : 0 < D := by omega
  have h1 : (a.val * D + b.val) / D = a.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hD, Nat.div_eq_of_lt hb, Nat.zero_add]
  have h2 : (a'.val * D + b'.val) / D = a'.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hD, Nat.div_eq_of_lt hb', Nat.zero_add]
  have ha : a.val = a'.val := by rw [← h1, ← h2, h']
  have hbb : b.val = b'.val := by
    rw [ha] at h'
    exact Nat.add_left_cancel h'
  have e1 : a = a' := Fin.ext ha
  have e2 : b = b' := Fin.ext hbb
  subst e1 e2
  rfl

theorem atomic_step_eq {M D : Nat} (dQReg : RegionName) (s sA : BlockState)
    (off : TileIndex [M, D] → Nat) (vals : TileIndex [M, D] → ℝ)
    (hPtrs : s.regs .nat [M, D] "q_ptrs" = some (⟨off⟩ : Tile .nat [M, D]))
    (hVal : s.regs .real [M, D] "dQ_part" = some (Tile.ofReal vals))
    (hstep : stepStmt (Stmt.atomicAdd NumericDType.real [M, D]
        (MemAccess.region dQReg (Op.ref .nat [M, D] "q_ptrs"))
        (Op.ref .real [M, D] "dQ_part") MaskOpt.none) s = some sA) :
    sA = (TileShape.allIndices [M, D]).foldl
      (fun acc i => acc.writeMem dQReg (off i) (acc.readMem dQReg (off i) + vals i)) s := by
  unfold stepStmt at hstep
  simp [hPtrs, hVal, Tile.ofReal, NumericDType.add, FloatDType.storeValue] at hstep
  exact hstep.symm

theorem store_step_mem_miss {Bk D : Nat} (reg : RegionName) (pn vn : RegName) (s s' : BlockState)
    (r : RegionName) (o : Nat) (hmiss : Bk = 0 ∨ r ≠ reg)
    (hstep : stepStmt (Stmt.store .real [Bk, D] (MemAccess.region reg (Op.ref .nat [Bk, D] pn))
        (Op.ref .real [Bk, D] vn) MaskOpt.none) s = some s') :
    s'.mem r o = s.mem r o := by
  unfold stepStmt at hstep
  cases hv : s.regs .real [Bk, D] vn <;> cases hp : s.regs .nat [Bk, D] pn <;>
    simp [hv, hp] at hstep
  subst hstep
  apply foldl_mem_miss
  intro acc i _
  rcases hmiss with rfl | hne
  · exact i.1.elim0
  · simp [BlockState.writeMem_mem, hne]

theorem take33_assigns
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (M D Bk numKVBlocks : Nat) (scale : ℝ) :
    ∀ st ∈ (fa1BackwardAtomicDQCausalKernel qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
      M D Bk numKVBlocks scale).toAlgKernel.body.take 33, isAssign st = Bool.true := by
  have h : ((fa1BackwardAtomicDQCausalKernel qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
      M D Bk numKVBlocks scale).toAlgKernel.body.take 33).all isAssign = Bool.true := by
    simp [fa1BackwardAtomicDQCausalKernel, isAssign]
  exact fun st hst => List.all_eq_true.1 h st hst


/-- Per-program fact (sequential semantics, general sizes): if a program that owns KV block
`block` runs the causal atomic kernel from a state with the stated inputs, and its own run
leaves the dQ cell `idx` unchanged, then its dQ contribution at that cell is zero. -/
theorem owner_contribution_zero {M D Bk numKVBlocks : Nat}
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName) (scale : ℝ)
    (s0 final : BlockState)
    (Q : TileIndex [M, D] → ℝ)
    (K V : TileIndex [Bk * numKVBlocks, D] → ℝ)
    (dO : TileIndex [M, D] → ℝ) (LSE : Fin M → ℝ)
    (block : Fin numKVBlocks)
    (hPid : s0.pids 0 = block.val)
    (hQ : InputAt s0 qReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D) Q)
    (hK : InputAt s0 kReg (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) K)
    (hV : InputAt s0 vReg (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) V)
    (hdO : InputAt s0 dOReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D) dO)
    (hLSE : InputAt (shape := [M]) s0 lseReg
        (fun idx : TileIndex [M] => idx.1.val) (fun idx : TileIndex [M] => LSE idx.1))
    (hexec : exec (fa1BackwardAtomicDQCausalKernel qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
        M D Bk numKVBlocks scale).toAlgKernel s0 = some final)
    (hSep : Bk = 0 ∨ (dQReg ≠ dKReg ∧ dQReg ≠ dVReg))
    (idx : TileIndex [M, D])
    (hUnch : final.mem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) =
      s0.mem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx)) :
    dQBlockContributionCausal Q K V dO LSE scale block idx = 0 := by
  have hPre := fa1BackwardAtomicDQCausalPreAtomic_step qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
    Q K V dO LSE scale block s0 hPid hQ hK hV hdO hLSE
  have hPtrs := fa1BackwardAtomicDQCausalPreAtomic_qPtrs qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
    Q K V dO LSE scale block s0 hPid hQ hK hV hdO hLSE
  have hVal := fa1BackwardAtomicDQCausalPreAtomic_dQPart qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
    Q K V dO LSE scale block s0 hPid hQ hK hV hdO hLSE
  generalize fa1BackwardAtomicDQCausalPreAtomicState qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
    M D Bk numKVBlocks scale s0 = sPre at hPre hPtrs hVal
  have hsplit : stepStmts
      ((fa1BackwardAtomicDQCausalKernel qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
          M D Bk numKVBlocks scale).toAlgKernel.body.take 33 ++
        (fa1BackwardAtomicDQCausalKernel qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
          M D Bk numKVBlocks scale).toAlgKernel.body.drop 33) s0 = some final := by
    rw [List.take_append_drop]
    exact hexec
  have hTail := stepStmts_append_some _ _ s0 sPre final hPre hsplit
  rw [fa1BackwardAtomicDQCausalKernel_drop33] at hTail
  obtain ⟨sA, hA, h1⟩ := stepStmts_cons_some hTail
  obtain ⟨sB, hB, h2⟩ := stepStmts_cons_some h1
  obtain ⟨sC, hC, h3⟩ := stepStmts_cons_some h2
  have hfin : final = sC := stepStmts_nil_some h3
  have hMemPre : sPre.mem = s0.mem :=
    stepStmts_assigns_mem _ s0 sPre
      (take33_assigns qReg kReg vReg dOReg lseReg dQReg dKReg dVReg M D Bk numKVBlocks scale) hPre
  have hEqA := atomic_step_eq dQReg sPre sA (Offset.rowMajor2D (rows := M) (cols := D) 0 D)
    (dQBlockContributionCausal Q K V dO LSE scale block) hPtrs hVal hA
  have hReadA : sA.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) =
      sPre.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) +
        dQBlockContributionCausal Q K V dO LSE scale block idx := by
    rw [hEqA]
    exact fold_add_readMem dQReg _ _ (rowMajor_inj M D) _ (TileShape.allIndices_nodup _) sPre idx
      (TileShape.mem_allIndices _ _)
  have hB' := store_step_mem_miss dKReg _ _ sA sB dQReg
    (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) (hSep.imp id (·.1)) hB
  have hC' := store_step_mem_miss dVReg _ _ sB sC dQReg
    (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) (hSep.imp id (·.2)) hC
  have hmemEq : sA.mem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) =
      sPre.mem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) := by
    rw [← hB', ← hC', ← hfin, hUnch, hMemPre]
  have hread : sA.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) =
      sPre.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) := by
    unfold BlockState.readMem
    rw [hmemEq]
  linarith

/-- Row 159 (`fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct`), general sizes:
its launch witness, `hNoOrdinaryDQ`, the owner/input hypotheses and the dK/dV write hypotheses
force every block's dQ contribution to vanish at every dQ cell. -/
theorem row159_block_contribution_zero
    {M D Bk numKVBlocks : Nat}
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (scale : ℝ) (s sFinal : BlockState)
    (Q : TileIndex [M, D] → ℝ)
    (K V : TileIndex [Bk * numKVBlocks, D] → ℝ)
    (dO : TileIndex [M, D] → ℝ) (LSE : Fin M → ℝ)
    (g : Grid)
    (hLaunch :
      Kernel.GridLaunchedAtomic
        (fa1BackwardAtomicDQCausalKernel
          qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
          M D Bk numKVBlocks scale).toAlgKernel g s sFinal)
    (hNoOrdinaryDQ :
      ∀ idx : TileIndex [M, D],
        ¬ Kernel.GridWriteFootprint hLaunch.frames
          (dQReg, Offset.rowMajor2D (rows := M) (cols := D) 0 D idx))
    (owner : Fin numKVBlocks → GridIndex g)
    (hOwnerPid : ∀ block, (s.withGridIndex (owner block)).pids 0 = block.val)
    (hQ : ∀ block, InputAt (s.withGridIndex (owner block)) qReg
        (Offset.rowMajor2D (rows := M) (cols := D) 0 D) Q)
    (hK : ∀ block, InputAt (s.withGridIndex (owner block)) kReg
        (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) K)
    (hV : ∀ block, InputAt (s.withGridIndex (owner block)) vReg
        (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) V)
    (hdO : ∀ block, InputAt (s.withGridIndex (owner block)) dOReg
        (Offset.rowMajor2D (rows := M) (cols := D) 0 D) dO)
    (hLSE : ∀ block, InputAt (shape := [M]) (s.withGridIndex (owner block)) lseReg
        (fun idx : TileIndex [M] => idx.1.val)
        (fun idx : TileIndex [M] => LSE idx.1))
    (hDKWrite : ∀ block idx,
      (hLaunch.frames (owner block)).writes
        (dKReg, Offset.rowMajor2D (rows := Bk) (cols := D)
          (block.val * Bk * D) D idx))
    (hDVWrite : ∀ block idx,
      (hLaunch.frames (owner block)).writes
        (dVReg, Offset.rowMajor2D (rows := Bk) (cols := D)
          (block.val * Bk * D) D idx)) :
    ∀ (block : Fin numKVBlocks) (idx : TileIndex [M, D]),
      dQBlockContributionCausal Q K V dO LSE scale block idx = 0 := by
  intro block idx
  by_cases hSep : Bk = 0 ∨ (dQReg ≠ dKReg ∧ dQReg ≠ dVReg)
  · refine owner_contribution_zero qReg kReg vReg dOReg lseReg dQReg dKReg dVReg scale
      (s.withGridIndex (owner block)) (hLaunch.frames (owner block)).final Q K V dO LSE block
      (hOwnerPid block) (hQ block) (hK block) (hV block) (hdO block) (hLSE block)
      (hLaunch.frames (owner block)).h_exec hSep idx ?_
    have hw : ¬ (hLaunch.frames (owner block)).writes
        (dQReg, Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) :=
      fun hw => hNoOrdinaryDQ idx ⟨owner block, hw⟩
    exact (hLaunch.frames (owner block)).mem_eq_of_not_written hw
  · exfalso
    have hBk : 0 < Bk := Nat.pos_of_ne_zero fun h => hSep (Or.inl h)
    have hAlias : dQReg = dKReg ∨ dQReg = dVReg := by
      by_cases h1 : dQReg = dKReg
      · exact Or.inl h1
      · by_cases h2 : dQReg = dVReg
        · exact Or.inr h2
        · exact absurd (Or.inr ⟨h1, h2⟩) hSep
    obtain ⟨i, d, _⟩ := idx
    have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
    have hD : 0 < D := Nat.lt_of_le_of_lt (Nat.zero_le _) d.isLt
    have hN : 0 < numKVBlocks := Nat.lt_of_le_of_lt (Nat.zero_le _) block.isLt
    have hcell : Offset.rowMajor2D (rows := Bk) (cols := D)
          ((⟨0, hN⟩ : Fin numKVBlocks).val * Bk * D) D ((⟨0, hBk⟩, ⟨0, hD⟩, PUnit.unit) : TileIndex [Bk, D]) =
        Offset.rowMajor2D (rows := M) (cols := D) 0 D ((⟨0, hM⟩, ⟨0, hD⟩, PUnit.unit) : TileIndex [M, D]) := by
      simp [Offset.rowMajor2D, Offset.strided]
    apply hNoOrdinaryDQ (⟨0, hM⟩, ⟨0, hD⟩, PUnit.unit)
    refine ⟨owner ⟨0, hN⟩, ?_⟩
    rcases hAlias with h | h
    · subst h
      have := hDKWrite ⟨0, hN⟩ (⟨0, hBk⟩, ⟨0, hD⟩, PUnit.unit)
      rw [hcell] at this
      exact this
    · subst h
      have := hDVWrite ⟨0, hN⟩ (⟨0, hBk⟩, ⟨0, hD⟩, PUnit.unit)
      rw [hcell] at this
      exact this

/-- Row 159's own hypotheses (verbatim binder list) plus "some dQ cell has a nonzero total
block contribution" are jointly unsatisfiable. -/
theorem row159_hyps_unsat
    {M D Bk numKVBlocks : Nat}
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (scale : ℝ) (s sFinal : BlockState)
    (Q : TileIndex [M, D] → ℝ)
    (K V : TileIndex [Bk * numKVBlocks, D] → ℝ)
    (dO : TileIndex [M, D] → ℝ) (LSE : Fin M → ℝ)
    (g : Grid)
    (hLaunch :
      Kernel.GridLaunchedAtomic
        (fa1BackwardAtomicDQCausalKernel
          qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
          M D Bk numKVBlocks scale).toAlgKernel g s sFinal)
    (_hInitialDQ :
      ∀ idx : TileIndex [M, D],
        s.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) = 0)
    (hNoOrdinaryDQ :
      ∀ idx : TileIndex [M, D],
        ¬ Kernel.GridWriteFootprint hLaunch.frames
          (dQReg, Offset.rowMajor2D (rows := M) (cols := D) 0 D idx))
    (_hAtomicContrib :
      ∀ idx : TileIndex [M, D],
        hLaunch.contributors.sum
            (fun gridIdx =>
              (hLaunch.runs gridIdx).trace.atomicAddRealSum
                (dQReg, Offset.rowMajor2D (rows := M) (cols := D) 0 D idx)) =
          Finset.univ.sum
            (fun block : Fin numKVBlocks =>
              dQBlockContributionCausal Q K V dO LSE scale block idx))
    (owner : Fin numKVBlocks → GridIndex g)
    (hOwnerPid : ∀ block, (s.withGridIndex (owner block)).pids 0 = block.val)
    (hQ : ∀ block, InputAt (s.withGridIndex (owner block)) qReg
        (Offset.rowMajor2D (rows := M) (cols := D) 0 D) Q)
    (hK : ∀ block, InputAt (s.withGridIndex (owner block)) kReg
        (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) K)
    (hV : ∀ block, InputAt (s.withGridIndex (owner block)) vReg
        (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) V)
    (hdO : ∀ block, InputAt (s.withGridIndex (owner block)) dOReg
        (Offset.rowMajor2D (rows := M) (cols := D) 0 D) dO)
    (hLSE : ∀ block, InputAt (shape := [M]) (s.withGridIndex (owner block)) lseReg
        (fun idx : TileIndex [M] => idx.1.val)
        (fun idx : TileIndex [M] => LSE idx.1))
    (hDKWrite : ∀ block idx,
      (hLaunch.frames (owner block)).writes
        (dKReg, Offset.rowMajor2D (rows := Bk) (cols := D)
          (block.val * Bk * D) D idx))
    (hDVWrite : ∀ block idx,
      (hLaunch.frames (owner block)).writes
        (dVReg, Offset.rowMajor2D (rows := Bk) (cols := D)
          (block.val * Bk * D) D idx))
    (_hdKdV : dKReg ≠ dVReg)
    (hNonzero : ∃ (block : Fin numKVBlocks) (idx : TileIndex [M, D]),
      dQBlockContributionCausal Q K V dO LSE scale block idx ≠ 0) : False := by
  obtain ⟨block, idx, h⟩ := hNonzero
  exact h (row159_block_contribution_zero qReg kReg vReg dOReg lseReg dQReg dKReg dVReg scale
    s sFinal Q K V dO LSE g hLaunch hNoOrdinaryDQ owner hOwnerPid hQ hK hV hdO hLSE
    hDKWrite hDVWrite block idx)

/-- Consequence through row 159 itself: whenever its hypotheses hold, the dQ it certifies
is identically zero. -/
theorem row159_certified_dQ_zero
    {M D Bk numKVBlocks : Nat}
    (qReg kReg vReg dOReg lseReg dQReg dKReg dVReg : RegionName)
    (scale : ℝ) (s sFinal : BlockState)
    (Q : TileIndex [M, D] → ℝ)
    (K V : TileIndex [Bk * numKVBlocks, D] → ℝ)
    (dO : TileIndex [M, D] → ℝ) (LSE : Fin M → ℝ)
    (g : Grid)
    (hLaunch :
      Kernel.GridLaunchedAtomic
        (fa1BackwardAtomicDQCausalKernel
          qReg kReg vReg dOReg lseReg dQReg dKReg dVReg
          M D Bk numKVBlocks scale).toAlgKernel g s sFinal)
    (hInitialDQ :
      ∀ idx : TileIndex [M, D],
        s.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) = 0)
    (hNoOrdinaryDQ :
      ∀ idx : TileIndex [M, D],
        ¬ Kernel.GridWriteFootprint hLaunch.frames
          (dQReg, Offset.rowMajor2D (rows := M) (cols := D) 0 D idx))
    (hAtomicContrib :
      ∀ idx : TileIndex [M, D],
        hLaunch.contributors.sum
            (fun gridIdx =>
              (hLaunch.runs gridIdx).trace.atomicAddRealSum
                (dQReg, Offset.rowMajor2D (rows := M) (cols := D) 0 D idx)) =
          Finset.univ.sum
            (fun block : Fin numKVBlocks =>
              dQBlockContributionCausal Q K V dO LSE scale block idx))
    (owner : Fin numKVBlocks → GridIndex g)
    (hOwnerPid : ∀ block, (s.withGridIndex (owner block)).pids 0 = block.val)
    (hQ : ∀ block, InputAt (s.withGridIndex (owner block)) qReg
        (Offset.rowMajor2D (rows := M) (cols := D) 0 D) Q)
    (hK : ∀ block, InputAt (s.withGridIndex (owner block)) kReg
        (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) K)
    (hV : ∀ block, InputAt (s.withGridIndex (owner block)) vReg
        (Offset.rowMajor2D (rows := Bk * numKVBlocks) (cols := D) 0 D) V)
    (hdO : ∀ block, InputAt (s.withGridIndex (owner block)) dOReg
        (Offset.rowMajor2D (rows := M) (cols := D) 0 D) dO)
    (hLSE : ∀ block, InputAt (shape := [M]) (s.withGridIndex (owner block)) lseReg
        (fun idx : TileIndex [M] => idx.1.val)
        (fun idx : TileIndex [M] => LSE idx.1))
    (hDKWrite : ∀ block idx,
      (hLaunch.frames (owner block)).writes
        (dKReg, Offset.rowMajor2D (rows := Bk) (cols := D)
          (block.val * Bk * D) D idx))
    (hDVWrite : ∀ block idx,
      (hLaunch.frames (owner block)).writes
        (dVReg, Offset.rowMajor2D (rows := Bk) (cols := D)
          (block.val * Bk * D) D idx))
    (hdKdV : dKReg ≠ dVReg) :
    ∀ idx : TileIndex [M, D],
      (attentionBackwardRealCausal Q K V dO LSE scale).dQ idx = 0 ∧
      sFinal.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) = 0 := by
  intro idx
  have hzero := row159_block_contribution_zero qReg kReg vReg dOReg lseReg dQReg dKReg dVReg scale
    s sFinal Q K V dO LSE g hLaunch hNoOrdinaryDQ owner hOwnerPid hQ hK hV hdO hLSE
    hDKWrite hDVWrite
  have hrow := (fa1BackwardAtomicDQCausalKernel_gridLaunched_backward_correct
    qReg kReg vReg dOReg lseReg dQReg dKReg dVReg scale s sFinal Q K V dO LSE g hLaunch
    hInitialDQ hNoOrdinaryDQ hAtomicContrib owner hOwnerPid hQ hK hV hdO hLSE
    hDKWrite hDVWrite hdKdV).1 idx
  have hobs := hLaunch.observeAtomicCell dQReg
    (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) (hNoOrdinaryDQ idx)
  rw [hInitialDQ idx, hAtomicContrib idx,
    Finset.sum_eq_zero (fun block _ => hzero block idx)] at hobs
  have hobs' : sFinal.readMem dQReg (Offset.rowMajor2D (rows := M) (cols := D) 0 D idx) = 0 := by
    simpa using hobs
  simp only [observeTileAt, Option.map_some, Option.some.injEq] at hrow
  exact ⟨by rw [← hrow, hobs'], hobs'⟩

end Row159

#axiomsClean Row159.owner_contribution_zero
#axiomsClean Row159.row159_block_contribution_zero
#axiomsClean Row159.row159_hyps_unsat
#axiomsClean Row159.row159_certified_dQ_zero

end VeriTile.Bench.Examples.GridAtomicVacuity
