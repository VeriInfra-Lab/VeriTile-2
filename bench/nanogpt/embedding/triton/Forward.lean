import bench.nanogpt.embedding.triton.Backward

/-! Forward kernel: whole-grid correctness over every ordinary launch, whose
per-program stores are disjoint, and existence of such a launch. -/

namespace VeriTile.Bench.NanoGPT.Embedding
open VeriTile.Triton Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

/-! ### Masked scatter stores -/

theorem foldl_store_preserve {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℝ) (r' : RegionName) (o : Nat)
    (h : ∀ i ∈ l, P i → ¬(r' = r ∧ o = f i)) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMem r (f i) (v i) else acc) s).mem r' o = s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
      rw [List.foldl_cons, ih (fun i hi => h i (List.mem_cons_of_mem a hi))]
      by_cases hP : P a
      · rw [if_pos hP, BlockState.writeMem_mem, if_neg (h a List.mem_cons_self hP)]
      · rw [if_neg hP]

theorem foldl_store_hit {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℝ) (i₀ : α) (hmem : i₀ ∈ l) (hP : P i₀)
    (hnd : l.Nodup) (hinj : ∀ i ∈ l, P i → f i = f i₀ → i = i₀) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMem r (f i) (v i) else acc) s).mem r (f i₀) =
      MemCell.real (v i₀) := by
  induction l generalizing s with
  | nil => simp at hmem
  | cons a l ih =>
      rw [List.foldl_cons]
      rcases List.nodup_cons.mp hnd with ⟨ha, hnd'⟩
      by_cases hai : a = i₀
      · subst hai
        rw [foldl_store_preserve _ _ _ _ _ _ _ ?_, if_pos hP, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
        intro i hi hPi ⟨_, hfi⟩
        exact ha (hinj i (List.mem_cons_of_mem _ hi) hPi hfi.symm ▸ hi)
      · exact ih ((List.mem_cons.mp hmem).resolve_left (Ne.symm hai)) hnd'
          (fun i hi => hinj i (List.mem_cons_of_mem a hi)) _

/-- Lane `j < C` of a program whose row is `row` (a power-of-two block `BLOCK ≥ C`). -/
def lane {BLOCK C : Nat} (hC : C ≤ BLOCK) (j : Fin C) : TileIndex [BLOCK] :=
  (⟨j, by omega⟩, PUnit.unit)

theorem row_store_hit (C BLOCK : Nat) (hC : C ≤ BLOCK) (r : RegionName) (row : Nat)
    (v : TileIndex [BLOCK] → ℝ) (j : Fin C) (s : BlockState) :
    ((TileShape.allIndices [BLOCK]).foldl
        (fun acc i => if (i.1 : Nat) < C then acc.writeMem r (row * C + i.1) (v i) else acc) s).mem
        r (row * C + j) = MemCell.real (v (lane hC j)) :=
  foldl_store_hit _ (fun i : TileIndex [BLOCK] => (i.1 : Nat) < C) r (fun i => row * C + i.1) v
    (lane hC j) (TileShape.mem_allIndices _ _) j.isLt (TileShape.allIndices_nodup _)
    (fun i _ _ h => Prod.ext (Fin.ext (by simpa [lane] using h)) rfl) s

theorem row_store_preserve (C BLOCK : Nat) (r : RegionName) (row : Nat)
    (v : TileIndex [BLOCK] → ℝ) (r' : RegionName) (o : Nat)
    (h : r' ≠ r ∨ ∀ j, j < C → j < BLOCK → o ≠ row * C + j) (s : BlockState) :
    ((TileShape.allIndices [BLOCK]).foldl
        (fun acc i => if (i.1 : Nat) < C then acc.writeMem r (row * C + i.1) (v i) else acc) s).mem
        r' o = s.mem r' o :=
  foldl_store_preserve _ _ r _ v r' o (fun i _ hP ⟨hr, ho⟩ =>
    h.elim (· hr) (fun hj => hj i.1 hP i.1.isLt ho)) s

/-! ### One program -/

abbrev fwd (idx wte wpe out : RegionName) (T C BLOCK : Nat) : Kernel :=
  (forwardKernel idx wte wpe out T C BLOCK).toAlgKernel

/-- The value program `n` stores at lane `i`. -/
noncomputable def fwdValue (idx wte wpe : RegionName) (T C BLOCK : Nat) (s : BlockState) (n : Nat)
    (i : TileIndex [BLOCK]) : ℝ :=
  WithBot.unbotD 0 (Option.map₂ (fun x1 x2 => x1 + x2)
    (if (i.1 : Nat) < C then some (s.readMem wte (Int.toNat (s.readMemValue .int idx n * C + (i.1 : Nat))))
     else some (s.undef wte (Int.toNat (s.readMemValue .int idx n * C + (i.1 : Nat)))))
    (if (i.1 : Nat) < C then some (s.readMem wpe (n % T * C + i.1))
     else some (s.undef wpe (n % T * C + i.1))))

private theorem fwd_pos_of_launch {N T C BLOCK : Nat} {idx wte wpe out : RegionName}
    {s sFinal : BlockState}
    (h : Kernel.GridLaunchedOrdinary (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s sFinal)
    (n : Fin N) : 0 < T := by
  by_contra! hzero
  have hz : T = 0 := by omega
  subst T
  have run := (h.frames ((gridEquiv N).symm n)).h_exec
  simp [exec, fwd, forwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind, stepStmts, stepStmt, evalOp] at run

theorem fwd_exec (idx wte wpe out : RegionName) (T C BLOCK : Nat) (s : BlockState) (hT : 0 < T := by first | assumption | solve_by_elim [fwd_pos_of_launch]) :
    ∃ F, exec (fwd idx wte wpe out T C BLOCK) s = some F ∧
      (∀ (hC : C ≤ BLOCK) (j : Fin C), F.mem out (s.pids 0 * C + j) =
        MemCell.real (fwdValue idx wte wpe T C BLOCK s (s.pids 0) (lane hC j))) ∧
      (∀ r' o, (r' ≠ out ∨ ∀ j, j < C → j < BLOCK → o ≠ s.pids 0 * C + j) →
        F.mem r' o = s.mem r' o) := by
  simp only [fwd, forwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    ComparableDType.ne, hT.ne', show TileShape.allIndices [] = [PUnit.unit] from rfl, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta]
  refine ⟨fun hC j => ?_, fun r' o h => ?_⟩
  · exact row_store_hit C BLOCK hC out (s.pids 0) _ j _
  · rw [row_store_preserve C BLOCK out (s.pids 0) _ r' o h]
    rfl

/-! ### The whole grid -/

/-- Row `n` of `out`, the cells program `n` stores. -/
def rowFootprint (out : RegionName) (C n : Nat) : WriteFootprint :=
  fun a => a.1 = out ∧ ∃ j : Fin C, a.2 = n * C + j

theorem not_rowFootprint {out r : RegionName} {C n o : Nat} (h : ¬ rowFootprint out C n (r, o)) :
    r ≠ out ∨ ∀ j : Fin C, o ≠ n * C + j := by
  by_cases hr : r = out
  · exact Or.inr fun j hj => h ⟨hr, j, hj⟩
  · exact Or.inl hr

theorem tokenOf_inj {N : Nat} {i₁ i₂ : GridIndex (tokenGrid N)} (h : tokenOf i₁ = tokenOf i₂) :
    i₁ = i₂ :=
  (gridEquiv N).injective h

/-- The frames of the forward launch: program `n` stores row `n`. -/
noncomputable def fwdFrames {N : Nat} (idx wte wpe out : RegionName) (T C BLOCK : Nat)
    (s : BlockState) (hT : 0 < T := by first | assumption | decide) :
    Kernel.GridFrames (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s :=
  fun i =>
    let h := fwd_exec idx wte wpe out T C BLOCK (s.withGridIndex i)
    { final := h.choose
      writes := rowFootprint out C (tokenOf i)
      h_exec := h.choose_spec.1
      h_writeWithin := fun r o hn =>
        (h.choose_spec.2.2 r o (by
          simpa using (not_rowFootprint hn).imp id fun hj j hjC _ => hj ⟨j, hjC⟩)).symm }

theorem fwdFrames_disjoint {N : Nat} (idx wte wpe out : RegionName) (T C BLOCK : Nat)
    (s : BlockState) (hT : 0 < T := by first | assumption | decide) :
    Kernel.GridWritesDisjoint (fwdFrames (N := N) idx wte wpe out T C BLOCK s) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, h₁⟩ ⟨_, j₂, h₂⟩
  exact hne (tokenOf_inj (Fin.ext (row_eq j₁.isLt j₂.isLt (h₁.symm.trans h₂)).1))

theorem readMem_real (s : BlockState) (r : RegionName) (o : Nat) (x : ℝ)
    (h : s.mem r o = MemCell.real x) : s.readMem r o = x := by
  simp [BlockState.readMem, h]

theorem fwdValue_eq {N T V C BLOCK : Nat} (hT : 0 < T) (idx wte wpe : RegionName) (s : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (wteV : Fin V → Fin C → ℝ) (hWte : ∀ (v : Fin V) (c : Fin C), s.readMem wte (v * C + c) = wteV v c)
    (wpeV : Fin T → Fin C → ℝ) (hWpe : ∀ (t : Fin T) (c : Fin C), s.readMem wpe (t * C + c) = wpeV t c)
    (hC : C ≤ BLOCK) (n : Fin N) (c : Fin C) :
    fwdValue idx wte wpe T C BLOCK s n (lane hC c) =
      Spec.forward hT (Spec.ids raw hRange) wteV wpeV n c := by
  have hw := hWte (Spec.ids raw hRange n) c
  have hp := hWpe ⟨n % T, Nat.mod_lt _ hT⟩ c
  simp only [Spec.ids] at hw
  simp only [fwdValue, lane, c.isLt, if_true, hIdx, toNat_row _ (hRange n).1, Spec.forward, Spec.ids]
  simp [hw, hp]

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
The forward kernel, one program per token, over the whole grid.
An ordinary launch exists (the programs store disjoint rows), and every ordinary
launch ends with `out[n, c] = Spec.forward …`. The ids satisfy the precondition
`Spec.IdsInRange`; nothing is claimed for other ids. No floating-point claim is made.
`_hOut` is not used by the proof: ordinary launches do not track read footprints,
so the statement excludes an `out` that aliases an input. -/
specification forward_correct {N T V C BLOCK : Nat} (hT : 0 < T) (hC : C ≤ BLOCK)
    (idx wte wpe out : RegionName) (_hOut : out ∉ [idx, wte, wpe]) (s : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (wteV : Fin V → Fin C → ℝ) (hWte : ∀ (v : Fin V) (c : Fin C), s.readMem wte (v * C + c) = wteV v c)
    (wpeV : Fin T → Fin C → ℝ) (hWpe : ∀ (t : Fin T) (c : Fin C), s.readMem wpe (t * C + c) = wpeV t c) :
    (∃ sFinal, Nonempty (Kernel.GridLaunchedOrdinary (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s sFinal)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s sFinal →
      ∀ (n : Fin N) (c : Fin C),
        sFinal.readMem out (n * C + c) = Spec.forward hT (Spec.ids raw hRange) wteV wpeV n c := by
  refine ⟨⟨_, ⟨⟨fwdFrames idx wte wpe out T C BLOCK s, fwdFrames_disjoint idx wte wpe out T C BLOCK s,
    rfl⟩⟩⟩, fun sFinal hLaunch n c => ?_⟩
  let i := (gridEquiv N).symm n
  have hti : tokenOf i = n := (gridEquiv N).apply_symm_apply n
  -- the final state of any frame is the kernel's run
  have hFinal : ∀ m, ∃ F, (hLaunch.frames m).final = F ∧
      (∀ j : Fin C, F.mem out ((tokenOf m) * C + j) =
        MemCell.real (fwdValue idx wte wpe T C BLOCK s (tokenOf m) (lane hC j))) ∧
      (∀ r' o, (r' ≠ out ∨ ∀ j, j < C → j < BLOCK → o ≠ (tokenOf m) * C + j) →
        F.mem r' o = s.mem r' o) := by
    intro m
    obtain ⟨F, hEx, hHit, hPres⟩ := fwd_exec idx wte wpe out T C BLOCK (s.withGridIndex m)
    have h := (hLaunch.frames m).h_exec
    rw [hEx, Option.some.injEq] at h
    simp only [withGridIndex_pids_zero] at hHit hPres
    refine ⟨F, h.symm, ?_, ?_⟩
    · intro j; rw [hHit hC j]; simp [fwdValue]
    · intro r' o hro; rw [hPres r' o (by simpa using hro)]; rfl
  obtain ⟨F, hF, hHit, -⟩ := hFinal i
  have hval := hHit c
  rw [hti] at hval
  apply readMem_real
  rw [← fwdValue_eq hT idx wte wpe s raw hRange hIdx wteV hWte wpeV hWpe hC n c, ← hval]
  by_cases hw : (hLaunch.frames i).writes (out, n * C + c)
  · rw [hLaunch.observeOrdinaryCell i _ _ hw, hF]
  · have hs : s.mem out (n * C + c) = F.mem out (n * C + c) := by
      rw [← hF]; exact (Kernel.execFrame_mem_eq_initial_of_not_writes i (hLaunch.frames i) _ _ hw).symm
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (out, n * C + c)
    · obtain ⟨m, hm⟩ := hfp
      have hmi : m ≠ i := fun h => hw (h ▸ hm)
      obtain ⟨Fm, hFm, -, hPresm⟩ := hFinal m
      rw [hLaunch.observeOrdinaryCell m _ _ hm, hFm, hPresm _ _ (Or.inr fun j hjC _ hj => hmi ?_), hs]
      exact tokenOf_inj ((Fin.ext (row_eq c.isLt hjC hj).1).symm.trans hti.symm)
    · rw [hLaunch.observeUnwrittenCell _ _ hfp, hs]

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
Negative example for `forward_correct`: without `C ≤ BLOCK`,
a lane `c ≥ BLOCK` is never stored, so under every ordinary launch `out[n, c]`
keeps its initial value instead of `Spec.forward …`. -/
specification forward_fails_without_block {N T C BLOCK : Nat} (idx wte wpe out : RegionName)
    (s sFinal : BlockState)
    (hL : Kernel.GridLaunchedOrdinary (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s sFinal)
    (n : Fin N) (c : Fin C) (hc : BLOCK ≤ c) :
    sFinal.mem out (n * C + c) = s.mem out (n * C + c) := by
  by_cases hfp : Kernel.GridWriteFootprint hL.frames (out, n * C + c)
  · obtain ⟨m, hm⟩ := hfp
    obtain ⟨F, hEx, -, hPres⟩ := fwd_exec idx wte wpe out T C BLOCK (s.withGridIndex m)
    have h := (hL.frames m).h_exec
    rw [hEx, Option.some.injEq] at h
    rw [hL.observeOrdinaryCell m _ _ hm, ← h, hPres _ _ (Or.inr fun j hjC hjB hj => ?_)]
    · rfl
    · have := (row_eq c.isLt hjC hj).2; omega
  · exact hL.observeUnwrittenCell _ _ hfp

#axiomsClean forward_correct
#axiomsClean forward_fails_without_block

end VeriTile.Bench.NanoGPT.Embedding
