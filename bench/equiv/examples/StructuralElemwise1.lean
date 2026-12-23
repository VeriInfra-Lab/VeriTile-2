import VeriTile.Triton
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.add_example.Kernels
import bench.tritonbench_g.add_value.Kernels
import bench.tritonbench_g.vector_addition.Kernels
import bench.tritonbench_g.vector_addition_custom.Kernels
import bench.tritonbench_g.triton_mul2.Kernels
import bench.tritonbench_g.relu_triton_kernel.Kernels
import bench.tritonbench_g.relu_strided_buffer.Kernels
import bench.tritonbench_g.sin_kernel.Kernels
import bench.tritonbench_g.sin_computation.Kernels
import bench.tritonbench_g.square_matrix.Kernels

/-! # Structural Elementwise Triton Proofs (Batch 1)

Separable structural proofs with opaque floating-point payloads for 10 elementwise
Triton rows (`add_example`, `add_value`, `vector_addition`, `vector_addition_custom`,
`triton_mul2`, `relu_triton_kernel`, `relu_strided_buffer`, `sin_kernel`,
`sin_computation`, `square_matrix`).

For every row we prove directly on the quoted `ComputeKernel.toAlgKernel`:
1. Pairwise cross-program write-disjointness (`Kernel.GridWritesDisjoint`),
2. Existence of an ordinary whole-grid launch (`Kernel.GridLaunchedOrdinary`),
3. In-bounds and masked write frame (every cell outside the active output footprint
   is preserved across every ordinary launch),
4. Exact active output coverage and read-footprint-tied index map (every active
   output cell receives a typed floating-point cell determined solely by its mapped
   input cell(s), making zero floating-point arithmetic value claims).
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralElemwise1

open VeriTile.Triton

section Helpers

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind

/-! ### 1D grid indexing helpers -/

/-- One-dimensional Triton launch grid with `G` programs along axis 0. -/
def grid1D (G : Nat) : Grid := ⟨[G]⟩

/-- Program index along axis 0 of a 1D launch grid. -/
def pid0 {G : Nat} (idx : GridIndex (grid1D G)) : Fin G :=
  idx ⟨0, Nat.lt_succ_self 0⟩

private def mkGrid1D {G : Nat} (p : Fin G) : GridIndex (grid1D G) :=
  fun ax =>
    have h : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
      apply Fin.ext
      have hlt := ax.isLt
      change ax.val < 1 at hlt
      change ax.val = 0
      omega
    h ▸ p

private theorem pid0_mkGrid1D {G : Nat} (p : Fin G) : pid0 (mkGrid1D p) = p := rfl

private theorem pid0_injective {G : Nat} {i₁ i₂ : GridIndex (grid1D G)}
    (h : pid0 i₁ = pid0 i₂) : i₁ = i₂ := by
  funext ax
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
    apply Fin.ext
    have hlt := ax.isLt
    change ax.val < 1 at hlt
    change ax.val = 0
    omega
  subst hax
  exact h

private theorem withGridIndex_pids_zero {G : Nat} (s : BlockState)
    (idx : GridIndex (grid1D G)) :
    (s.withGridIndex idx).pids 0 = (pid0 idx).val := by
  simpa [pid0] using BlockState.withGridIndex_pids_in_rank s idx ⟨0, Nat.lt_succ_self 0⟩

private theorem withGridIndex_numPids_zero {G : Nat} (s : BlockState)
    (idx : GridIndex (grid1D G)) :
    (s.withGridIndex idx).numPids 0 = G := by
  simpa [grid1D] using BlockState.withGridIndex_numPids_in_rank s idx (Nat.lt_succ_self 0)

/-! ### Masked typed-store fold lemmas -/

private theorem writeMemAs_mem (s : BlockState) (d : FloatDType) (r : RegionName) (o : Nat)
    (v : TileCarrier d.toTileDType) (r' : RegionName) (o' : Nat) :
    (s.writeMemAs d r o v).mem r' o' =
      if r' = r ∧ o' = o then MemCell.of d.toTileDType (d.ofReal (d.storeValue v))
      else s.mem r' o' := rfl

private theorem foldl_writeMemAs_preserve {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (d : FloatDType) (r : RegionName) (f : α → Nat) (v : α → TileCarrier d.toTileDType)
    (r' : RegionName) (o : Nat)
    (h : ∀ i ∈ l, P i → ¬ (r' = r ∧ o = f i)) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemAs d r (f i) (v i) else acc) s).mem r' o =
      s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih (fun i hi => h i (List.mem_cons_of_mem a hi))]
    by_cases hP : P a
    · rw [if_pos hP, writeMemAs_mem, if_neg (h a List.mem_cons_self hP)]
    · rw [if_neg hP]

private theorem foldl_writeMemAs_hit {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (d : FloatDType) (r : RegionName) (f : α → Nat) (v : α → TileCarrier d.toTileDType)
    (i₀ : α) (hmem : i₀ ∈ l) (hP : P i₀) (hnd : l.Nodup)
    (hinj : ∀ i ∈ l, P i → f i = f i₀ → i = i₀) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemAs d r (f i) (v i) else acc) s).mem r (f i₀) =
      MemCell.of d.toTileDType (d.ofReal (d.storeValue (v i₀))) := by
  induction l generalizing s with
  | nil => simp at hmem
  | cons a rest ih =>
    rw [List.foldl_cons]
    rcases List.nodup_cons.mp hnd with ⟨ha, hnd'⟩
    by_cases hai : a = i₀
    · subst hai
      rw [foldl_writeMemAs_preserve _ _ _ _ _ _ _ _ ?_, if_pos hP, writeMemAs_mem, if_pos ⟨rfl, rfl⟩]
      intro i hi hPi ⟨_, hfi⟩
      exact ha (hinj i (List.mem_cons_of_mem _ hi) hPi hfi.symm ▸ hi)
    · exact ih ((List.mem_cons.mp hmem).resolve_left (Ne.symm hai)) hnd'
        (fun i hi => hinj i (List.mem_cons_of_mem a hi)) _

private theorem foldl_writeMem_preserve {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℝ)
    (r' : RegionName) (o : Nat)
    (h : ∀ i ∈ l, P i → ¬ (r' = r ∧ o = f i)) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMem r (f i) (v i) else acc) s).mem r' o =
      s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih (fun i hi => h i (List.mem_cons_of_mem a hi))]
    by_cases hP : P a
    · rw [if_pos hP, BlockState.writeMem_mem, if_neg (h a List.mem_cons_self hP)]
    · rw [if_neg hP]

private theorem foldl_writeMem_hit {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℝ)
    (i₀ : α) (hmem : i₀ ∈ l) (hP : P i₀) (hnd : l.Nodup)
    (hinj : ∀ i ∈ l, P i → f i = f i₀ → i = i₀) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMem r (f i) (v i) else acc) s).mem r (f i₀) =
      MemCell.real (v i₀) := by
  induction l generalizing s with
  | nil => simp at hmem
  | cons a rest ih =>
    rw [List.foldl_cons]
    rcases List.nodup_cons.mp hnd with ⟨ha, hnd'⟩
    by_cases hai : a = i₀
    · subst hai
      rw [foldl_writeMem_preserve _ _ _ _ _ _ _ ?_, if_pos hP, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
      intro i hi hPi ⟨_, hfi⟩
      exact ha (hinj i (List.mem_cons_of_mem _ hi) hPi hfi.symm ▸ hi)
    · exact ih ((List.mem_cons.mp hmem).resolve_left (Ne.symm hai)) hnd'
        (fun i hi => hinj i (List.mem_cons_of_mem a hi)) _

private theorem foldl_writeMemAs_regs {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (d : FloatDType) (r : RegionName) (f : α → Nat) (v : α → TileCarrier d.toTileDType)
    (dt : TileDType) (sh : TileShape) (name : RegName) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemAs d r (f i) (v i) else acc) s).regs dt sh name =
      s.regs dt sh name := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih]
    by_cases hP : P a
    · rw [if_pos hP]; rfl
    · rw [if_neg hP]

private theorem foldl_writeMemAs_pids {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (d : FloatDType) (r : RegionName) (f : α → Nat) (v : α → TileCarrier d.toTileDType)
    (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemAs d r (f i) (v i) else acc) s).pids =
      s.pids := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih]
    by_cases hP : P a
    · rw [if_pos hP]; rfl
    · rw [if_neg hP]

private theorem foldl_writeMemAs_numPids {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (d : FloatDType) (r : RegionName) (f : α → Nat) (v : α → TileCarrier d.toTileDType)
    (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemAs d r (f i) (v i) else acc) s).numPids =
      s.numPids := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih]
    by_cases hP : P a
    · rw [if_pos hP]; rfl
    · rw [if_neg hP]

/-! ### Generic ordinary-grid structural extraction -/

private noncomputable def mkGridFrames {k : Kernel} {g : Grid} {s : BlockState}
    (fp : GridIndex g → WriteFootprint)
    (hExec : ∀ i : GridIndex g,
      ∃ F, exec k (s.withGridIndex i) = some F ∧
        ∀ r o, ¬ fp i (r, o) → F.mem r o = s.mem r o) :
    Kernel.GridFrames k g s :=
  fun i =>
    { final := (hExec i).choose
      writes := fp i
      h_exec := (hExec i).choose_spec.1
      h_writeWithin := fun r o hnot => ((hExec i).choose_spec.2 r o hnot).symm }

private theorem ordinary_frame_outside {k : Kernel} {g : Grid} {s F : BlockState}
    (fp : GridIndex g → WriteFootprint)
    (hExec : ∀ i : GridIndex g,
      ∃ F', exec k (s.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = s.mem r o)
    (hL : Kernel.GridLaunchedOrdinary k g s F)
    {r : RegionName} {o : Nat}
    (hout : ∀ i : GridIndex g, ¬ fp i (r, o)) :
    F.mem r o = s.mem r o := by
  by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
  · obtain ⟨m, hm⟩ := hfp
    obtain ⟨Fm, hExm, hPresm⟩ := hExec m
    have hEq := (hL.frames m).h_exec
    rw [hExm, Option.some.injEq] at hEq
    rw [hL.observeOrdinaryCell m r o hm, ← hEq, hPresm r o (hout m)]
  · exact hL.observeUnwrittenCell r o hfp

private theorem ordinary_observe_active {k : Kernel} {g : Grid} {s F : BlockState}
    (fp : GridIndex g → WriteFootprint)
    (hDisj : ∀ i₁ i₂ : GridIndex g, i₁ ≠ i₂ → WriteFootprint.disjoint (fp i₁) (fp i₂))
    (hExec : ∀ i : GridIndex g,
      ∃ F', exec k (s.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = s.mem r o)
    (hL : Kernel.GridLaunchedOrdinary k g s F)
    (i : GridIndex g) {r : RegionName} {o : Nat} (hin : fp i (r, o))
    {Fi : BlockState} (hExi : exec k (s.withGridIndex i) = some Fi) :
    F.mem r o = Fi.mem r o := by
  have hEqI : Fi = (hL.frames i).final := by
    have h := (hL.frames i).h_exec
    rw [hExi, Option.some.injEq] at h
    exact h
  by_cases hw : (hL.frames i).writes (r, o)
  · rw [hL.observeOrdinaryCell i r o hw, ← hEqI]
  · have hEqS : s.mem r o = Fi.mem r o := by
      rw [hEqI]
      exact (Kernel.execFrame_mem_eq_initial_of_not_writes i (hL.frames i) r o hw).symm
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      have hmi : m ≠ i := fun h => hw (h ▸ hm)
      obtain ⟨Fm, hExm, hPresm⟩ := hExec m
      have hEqM := (hL.frames m).h_exec
      rw [hExm, Option.some.injEq] at hEqM
      have hnotm : ¬ fp m (r, o) := fun hfm => hDisj m i hmi (r, o) hfm hin
      rw [hL.observeOrdinaryCell m r o hm, ← hEqM, hPresm r o hnotm, hEqS]
    · rw [hL.observeUnwrittenCell r o hfp, hEqS]

/-! ### Shared 1D contiguous block footprint & structural lift -/

/-- Active write footprint of one 1D block program: region `O` at offsets
`pid * B + j` for `j < B` and `pid * B + j < n`. -/
def block1DFootprint (O : RegionName) (n B pid : Nat) : WriteFootprint :=
  fun a => a.1 = O ∧ ∃ j : Fin B, pid * B + j.val < n ∧ a.2 = pid * B + j.val

private theorem block1DFootprint_disjoint {G : Nat} (O : RegionName) (n B : Nat) :
    ∀ i₁ i₂ : GridIndex (grid1D G), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (block1DFootprint O n B (pid0 i₁).val)
        (block1DFootprint O n B (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, _, h₁⟩ ⟨_, j₂, _, h₂⟩
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) j₁.isLt
  have heq : (pid0 i₁).val * B + j₁.val = (pid0 i₂).val * B + j₂.val := h₁.symm.trans h₂
  have hdiv := congrArg (· / B) heq
  dsimp only at hdiv
  rw [Nat.mul_comm _ B, Nat.mul_comm _ B, Nat.mul_add_div hB, Nat.mul_add_div hB,
    Nat.div_eq_of_lt j₁.isLt, Nat.div_eq_of_lt j₂.isLt, Nat.add_zero, Nat.add_zero] at hdiv
  exact hne (pid0_injective (Fin.ext hdiv))

private theorem not_block1DFootprint_of_outside {G : Nat} (O : RegionName) (n B : Nat)
    {r : RegionName} {o : Nat} (hout : r ≠ O ∨ n ≤ o ∨ G * B ≤ o) :
    ∀ i : GridIndex (grid1D G), ¬ block1DFootprint O n B (pid0 i).val (r, o) := by
  intro i ⟨hr, j, hlt, ho⟩
  rcases hout with hne | hge | hgrid
  · exact hne hr
  · omega
  · have hp : (pid0 i).val + 1 ≤ G := (pid0 i).isLt
    have hmul : ((pid0 i).val + 1) * B ≤ G * B := Nat.mul_le_mul_right B hp
    have hstep : (pid0 i).val * B + j.val < ((pid0 i).val + 1) * B := by
      rw [Nat.add_mul, Nat.one_mul]
      exact Nat.add_lt_add_left j.isLt _
    omega

private theorem block1D_decompose {G B o : Nat} (ho : o < G * B) :
    0 < B ∧ o / B < G ∧ o % B < B ∧ (o / B) * B + o % B = o := by
  have hB : 0 < B := by
    by_contra h
    have hz : B = 0 := by omega
    subst hz
    simp at ho
  refine ⟨hB, (Nat.div_lt_iff_lt_mul hB).2 ho, Nat.mod_lt o hB, ?_⟩
  rw [Nat.mul_comm]
  exact Nat.div_add_mod o B

private theorem block1D_unary_structural_of_exec {k : Kernel} {X O : RegionName} {n B G : Nat}
    (op : WithBot ℝ → WithBot ℝ)
    (hStep : ∀ s : BlockState,
      ∃ F, exec k s = some F ∧
        (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
        (∀ j : Fin B, s.pids 0 * B + j.val < n →
          F.mem O (s.pids 0 * B + j.val) =
            MemCell.real (WithBot.unbotD 0 (op (s.readMemValue .real X (s.pids 0 * B + j.val))))))
    (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary k (grid1D G) s' F' →
          s'.mem X o = s.mem X o → F'.mem O o = F.mem O o) := by
  have hExec (st : BlockState) : ∀ i : GridIndex (grid1D G),
      ∃ F', exec k (st.withGridIndex i) = some F' ∧
        ∀ r o, ¬ block1DFootprint O n B (pid0 i).val (r, o) → F'.mem r o = st.mem r o := by
    intro i
    obtain ⟨F', hEx, hPres, _⟩ := hStep (st.withGridIndex i)
    refine ⟨F', hEx, fun r o hnot => ?_⟩
    rw [withGridIndex_pids_zero] at hPres
    exact (hPres r o hnot).trans rfl
  have hDisj := block1DFootprint_disjoint (G := G) O n B
  refine ⟨⟨_, ⟨⟨mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) (hExec s),
      hDisj, rfl⟩⟩⟩, ?_, ?_⟩
  · intro F hL r o hout
    exact ordinary_frame_outside (fun i => block1DFootprint O n B (pid0 i).val) (hExec s) hL
      (not_block1DFootprint_of_outside O n B hout)
  · intro F hL o hon hoG
    obtain ⟨_, hp, hmod, hrec⟩ := block1D_decompose hoG
    let i : GridIndex (grid1D G) := mkGrid1D ⟨o / B, hp⟩
    let j : Fin B := ⟨o % B, hmod⟩
    have hin : block1DFootprint O n B (pid0 i).val (O, o) := by
      refine ⟨rfl, j, ?_, ?_⟩
      · simpa [i, j, pid0_mkGrid1D, hrec] using hon
      · simpa [i, j, pid0_mkGrid1D] using hrec.symm
    obtain ⟨Fi, hExi, _, hHiti⟩ := hStep (s.withGridIndex i)
    have hObs := ordinary_observe_active (fun i => block1DFootprint O n B (pid0 i).val)
      hDisj (hExec s) hL i hin hExi
    have hCell : F.mem O o =
        MemCell.real (WithBot.unbotD 0 (op (s.readMemValue .real X o))) := by
      rw [hObs]
      have h := hHiti j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hon)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    refine ⟨⟨_, hCell⟩, fun s' F' hL' hMemX => ?_⟩
    obtain ⟨Fi', hExi', _, hHiti'⟩ := hStep (s'.withGridIndex i)
    have hObs' := ordinary_observe_active (fun i => block1DFootprint O n B (pid0 i).val)
      hDisj (hExec s') hL' i hin hExi'
    have hCell' : F'.mem O o =
        MemCell.real (WithBot.unbotD 0 (op (s'.readMemValue .real X o))) := by
      rw [hObs']
      have h := hHiti' j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hon)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    rw [hCell', hCell]
    have hRead : s'.readMemValue .real X o = s.readMemValue .real X o :=
      BlockState.readMemValue_congr .real hMemX
    rw [hRead]

private theorem block1D_binary_structural_of_exec {k : Kernel} {X Y O : RegionName} {n B G : Nat}
    (op : WithBot ℝ → WithBot ℝ → WithBot ℝ)
    (hStep : ∀ s : BlockState,
      ∃ F, exec k s = some F ∧
        (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
        (∀ j : Fin B, s.pids 0 * B + j.val < n →
          F.mem O (s.pids 0 * B + j.val) =
            MemCell.real (WithBot.unbotD 0
              (op (s.readMemValue .real X (s.pids 0 * B + j.val))
                  (s.readMemValue .real Y (s.pids 0 * B + j.val))))))
    (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary k (grid1D G) s' F' →
          s'.mem X o = s.mem X o → s'.mem Y o = s.mem Y o → F'.mem O o = F.mem O o) := by
  have hExec (st : BlockState) : ∀ i : GridIndex (grid1D G),
      ∃ F', exec k (st.withGridIndex i) = some F' ∧
        ∀ r o, ¬ block1DFootprint O n B (pid0 i).val (r, o) → F'.mem r o = st.mem r o := by
    intro i
    obtain ⟨F', hEx, hPres, _⟩ := hStep (st.withGridIndex i)
    refine ⟨F', hEx, fun r o hnot => ?_⟩
    rw [withGridIndex_pids_zero] at hPres
    exact (hPres r o hnot).trans rfl
  have hDisj := block1DFootprint_disjoint (G := G) O n B
  refine ⟨⟨_, ⟨⟨mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) (hExec s),
      hDisj, rfl⟩⟩⟩, ?_, ?_⟩
  · intro F hL r o hout
    exact ordinary_frame_outside (fun i => block1DFootprint O n B (pid0 i).val) (hExec s) hL
      (not_block1DFootprint_of_outside O n B hout)
  · intro F hL o hon hoG
    obtain ⟨_, hp, hmod, hrec⟩ := block1D_decompose hoG
    let i : GridIndex (grid1D G) := mkGrid1D ⟨o / B, hp⟩
    let j : Fin B := ⟨o % B, hmod⟩
    have hin : block1DFootprint O n B (pid0 i).val (O, o) := by
      refine ⟨rfl, j, ?_, ?_⟩
      · simpa [i, j, pid0_mkGrid1D, hrec] using hon
      · simpa [i, j, pid0_mkGrid1D] using hrec.symm
    obtain ⟨Fi, hExi, _, hHiti⟩ := hStep (s.withGridIndex i)
    have hObs := ordinary_observe_active (fun i => block1DFootprint O n B (pid0 i).val)
      hDisj (hExec s) hL i hin hExi
    have hCell : F.mem O o =
        MemCell.real (WithBot.unbotD 0
          (op (s.readMemValue .real X o) (s.readMemValue .real Y o))) := by
      rw [hObs]
      have h := hHiti j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hon)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    refine ⟨⟨_, hCell⟩, fun s' F' hL' hMemX hMemY => ?_⟩
    obtain ⟨Fi', hExi', _, hHiti'⟩ := hStep (s'.withGridIndex i)
    have hObs' := ordinary_observe_active (fun i => block1DFootprint O n B (pid0 i).val)
      hDisj (hExec s') hL' i hin hExi'
    have hCell' : F'.mem O o =
        MemCell.real (WithBot.unbotD 0
          (op (s'.readMemValue .real X o) (s'.readMemValue .real Y o))) := by
      rw [hObs']
      have h := hHiti' j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hon)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    rw [hCell', hCell]
    have hReadX : s'.readMemValue .real X o = s.readMemValue .real X o :=
      BlockState.readMemValue_congr .real hMemX
    have hReadY : s'.readMemValue .real Y o = s.readMemValue .real Y o :=
      BlockState.readMemValue_congr .real hMemY
    rw [hReadX, hReadY]

private theorem ceiling_grid_covers (n B : Nat) (hB : 0 < B) : n ≤ ((n + B - 1) / B) * B := by
  have h1 : n + B - 1 < ((n + B - 1) / B + 1) * B := by
    rw [Nat.add_mul, Nat.one_mul]
    have := Nat.div_add_mod (n + B - 1) B
    have hmod := Nat.mod_lt (n + B - 1) hB
    rw [Nat.mul_comm] at this
    omega
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

private theorem block1D_foldl_preserve (O : RegionName) (n B pid : Nat)
    (v : TileIndex [B] → ℝ) (r : RegionName) (o : Nat)
    (hnot : ¬ block1DFootprint O n B pid (r, o)) (s : BlockState) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) =>
        if pid * B + i.1.val < n then
          acc.writeMem O (pid * B + i.1.val) (v i)
        else acc) s).mem r o = s.mem r o := by
  apply foldl_writeMem_preserve
  intro i _ hP ⟨hr, ho⟩
  exact hnot ⟨hr, i.1, hP, ho⟩

private theorem block1D_foldl_hit (O : RegionName) (n B pid : Nat)
    (v : TileIndex [B] → ℝ) (j : Fin B) (hjn : pid * B + j.val < n) (s : BlockState) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) =>
        if pid * B + i.1.val < n then
          acc.writeMem O (pid * B + i.1.val) (v i)
        else acc) s).mem O (pid * B + j.val) =
      MemCell.real (v (j, PUnit.unit)) :=
  foldl_writeMem_hit (TileShape.allIndices [B])
    (fun i : TileIndex [B] => pid * B + i.1.val < n)
    O (fun i => pid * B + i.1.val) v (j, PUnit.unit)
    (TileShape.mem_allIndices _ _) hjn (TileShape.allIndices_nodup _)
    (fun i _ _ heq => by simp only at heq; exact Prod.ext (Fin.ext (by change i.1.val = j.val; omega)) rfl) s

/-! ### Row 1: `add_example` -/

private theorem add_example_step (X Y O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel X Y O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realAdd
              (s.readMemValue .real X (s.pids 0 * B + j.val))
              (s.readMemValue .real Y (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 1 (`add_example`): explicit per-program write frames over a 1D grid. -/
noncomputable def add_example_frames (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := add_example_step X Y O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 1 (`add_example`): distinct programs in the 1D grid have disjoint write footprints. -/
theorem add_example_writes_disjoint (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (add_example_frames X Y O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 1 (`add_example`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map. -/
theorem add_example_structural (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.AddExample.Contiguous.add_kernel X Y O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → s'.mem Y o = s.mem Y o → F'.mem O o = F.mem O o) :=
  block1D_binary_structural_of_exec WithBot.realAdd (add_example_step X Y O n B) s

/-- Row 1 (`add_example`): specialization to `originalKernel n` on its ceiling launch grid. -/
theorem add_example_original_structural (n : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.AddExample.Contiguous.gridCount n)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.AddExample.Contiguous.gridCount n)) s F →
      ∀ (r : RegionName) o, (r ≠ "out" ∨ n ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.AddExample.Contiguous.gridCount n)) s F →
      ∀ o, o < n →
        (∃ v : ℝ, F.mem "out" o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.AddExample.Contiguous.originalKernel n).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.AddExample.Contiguous.gridCount n)) s' F' →
          s'.mem "x" o = s.mem "x" o → s'.mem "y" o = s.mem "y" o →
          F'.mem "out" o = F.mem "out" o) := by
  have hcov : n ≤ VeriTile.Bench.Repairs.AddExample.Contiguous.gridCount n *
      VeriTile.Bench.Repairs.AddExample.Contiguous.blockSize :=
    ceiling_grid_covers n 4 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := add_example_structural "x" "y" "out" n
    VeriTile.Bench.Repairs.AddExample.Contiguous.blockSize
    (VeriTile.Bench.Repairs.AddExample.Contiguous.gridCount n) s
  exact ⟨hEx, fun F hL r o hout => hFr F hL r o (hout.imp id Or.inl),
    fun F hL o ho => hAct F hL o ho (Nat.lt_of_lt_of_le ho hcov)⟩

/-! ### Row 2: `add_value` -/

private theorem add_value_step (X O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel X O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realAdd (s.readMemValue .real X (s.pids 0 * B + j.val)) (some 10)))) := by
  simp only [VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 2 (`add_value`): explicit per-program write frames over a 1D grid. -/
noncomputable def add_value_frames (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := add_value_step X O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 2 (`add_value`): distinct programs in the 1D grid have disjoint write footprints. -/
theorem add_value_writes_disjoint (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (add_value_frames X O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 2 (`add_value`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map. -/
theorem add_value_structural (X O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel X O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → F'.mem O o = F.mem O o) :=
  block1D_unary_structural_of_exec (fun x => WithBot.realAdd x (some 10))
    (add_value_step X O n B) s

/-- Row 2 (`add_value`): specialization to `originalKernel n` on its ceiling launch grid. -/
theorem add_value_original_structural (n : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.AddValue.Contiguous.gridCount n)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.AddValue.Contiguous.gridCount n)) s F →
      ∀ (r : RegionName) o, (r ≠ "out" ∨ n ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.AddValue.Contiguous.gridCount n)) s F →
      ∀ o, o < n →
        (∃ v : ℝ, F.mem "out" o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.AddValue.Contiguous.originalKernel n).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.AddValue.Contiguous.gridCount n)) s' F' →
          s'.mem "x" o = s.mem "x" o → F'.mem "out" o = F.mem "out" o) := by
  have hcov : n ≤ VeriTile.Bench.Repairs.AddValue.Contiguous.gridCount n *
      VeriTile.Bench.Repairs.AddValue.Contiguous.blockSize :=
    ceiling_grid_covers n 1024 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := add_value_structural "x" "out" n
    VeriTile.Bench.Repairs.AddValue.Contiguous.blockSize
    (VeriTile.Bench.Repairs.AddValue.Contiguous.gridCount n) s
  exact ⟨hEx, fun F hL r o hout => hFr F hL r o (hout.imp id Or.inl),
    fun F hL o ho => hAct F hL o ho (Nat.lt_of_lt_of_le ho hcov)⟩

/-! ### Row 3: `vector_addition` -/

private theorem vector_addition_step (X Y O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel X Y O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realAdd
              (s.readMemValue .real X (s.pids 0 * B + j.val))
              (s.readMemValue .real Y (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 3 (`vector_addition`): explicit per-program write frames over a 1D grid. -/
noncomputable def vector_addition_frames (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := vector_addition_step X Y O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 3 (`vector_addition`): distinct programs in the 1D grid have disjoint write footprints. -/
theorem vector_addition_writes_disjoint (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (vector_addition_frames X Y O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 3 (`vector_addition`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map. -/
theorem vector_addition_structural (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel X Y O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → s'.mem Y o = s.mem Y o → F'.mem O o = F.mem O o) :=
  block1D_binary_structural_of_exec WithBot.realAdd (vector_addition_step X Y O n B) s

/-- Row 3 (`vector_addition`): specialization to `originalKernel n` on its ceiling launch grid. -/
theorem vector_addition_original_structural (n : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.VectorAddition.Contiguous.gridCount n)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.VectorAddition.Contiguous.gridCount n)) s F →
      ∀ (r : RegionName) o, (r ≠ "out" ∨ n ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.VectorAddition.Contiguous.gridCount n)) s F →
      ∀ o, o < n →
        (∃ v : ℝ, F.mem "out" o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.VectorAddition.Contiguous.originalKernel n).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.VectorAddition.Contiguous.gridCount n)) s' F' →
          s'.mem "x" o = s.mem "x" o → s'.mem "y" o = s.mem "y" o →
          F'.mem "out" o = F.mem "out" o) := by
  have hcov : n ≤ VeriTile.Bench.Repairs.VectorAddition.Contiguous.gridCount n *
      VeriTile.Bench.Repairs.VectorAddition.Contiguous.blockSize :=
    ceiling_grid_covers n 1024 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := vector_addition_structural "x" "y" "out" n
    VeriTile.Bench.Repairs.VectorAddition.Contiguous.blockSize
    (VeriTile.Bench.Repairs.VectorAddition.Contiguous.gridCount n) s
  exact ⟨hEx, fun F hL r o hout => hFr F hL r o (hout.imp id Or.inl),
    fun F hL o ho => hAct F hL o ho (Nat.lt_of_lt_of_le ho hcov)⟩

/-! ### Row 4: `vector_addition_custom` -/

private theorem vector_addition_custom_step (X Y O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel X Y O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realAdd
              (s.readMemValue .real X (s.pids 0 * B + j.val))
              (s.readMemValue .real Y (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 4 (`vector_addition_custom`): explicit per-program write frames over a 1D grid. -/
noncomputable def vector_addition_custom_frames (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := vector_addition_custom_step X Y O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 4 (`vector_addition_custom`): distinct programs in the 1D grid have disjoint write footprints. -/
theorem vector_addition_custom_writes_disjoint (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (vector_addition_custom_frames X Y O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 4 (`vector_addition_custom`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map. -/
theorem vector_addition_custom_structural (X Y O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel X Y O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel X Y O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → s'.mem Y o = s.mem Y o → F'.mem O o = F.mem O o) :=
  block1D_binary_structural_of_exec WithBot.realAdd (vector_addition_custom_step X Y O n B) s

/-- Row 4 (`vector_addition_custom`): specialization to `originalKernel n` on its ceiling launch grid. -/
theorem vector_addition_custom_original_structural (n : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.gridCount n)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.gridCount n)) s F →
      ∀ (r : RegionName) o, (r ≠ "out" ∨ n ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.gridCount n)) s F →
      ∀ o, o < n →
        (∃ v : ℝ, F.mem "out" o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.originalKernel n).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.gridCount n)) s' F' →
          s'.mem "x" o = s.mem "x" o → s'.mem "y" o = s.mem "y" o →
          F'.mem "out" o = F.mem "out" o) := by
  have hcov : n ≤ VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.gridCount n *
      VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.blockSize :=
    ceiling_grid_covers n 16 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := vector_addition_custom_structural "x" "y" "out" n
    VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.blockSize
    (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.gridCount n) s
  exact ⟨hEx, fun F hL r o hout => hFr F hL r o (hout.imp id Or.inl),
    fun F hL o ho => hAct F hL o ho (Nat.lt_of_lt_of_le ho hcov)⟩

/-! ### Row 5: `triton_mul2` (out-of-place and in-place) -/

private theorem triton_mul2_step (X O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.TritonMul2.sourceKernel X O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realMul (some 2) (s.readMemValue .real X (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.TritonMul2.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

private theorem triton_mul2_inplace_step (X : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel X n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint X n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem X (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realMul (some 2) (s.readMemValue .real X (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve X n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit X n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 5 (`triton_mul2`, out-of-place): explicit per-program write frames over a 1D grid. -/
noncomputable def triton_mul2_frames (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.TritonMul2.sourceKernel X O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := triton_mul2_step X O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 5 (`triton_mul2`, out-of-place): distinct programs have disjoint write footprints. -/
theorem triton_mul2_writes_disjoint (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (triton_mul2_frames X O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 5 (`triton_mul2`, out-of-place): structural ordinary-grid launch, write frame,
active coverage, and opaque read-footprint-tied index map. -/
theorem triton_mul2_structural (X O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.TritonMul2.sourceKernel X O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → F'.mem O o = F.mem O o) :=
  block1D_unary_structural_of_exec (WithBot.realMul (some 2)) (triton_mul2_step X O n B) s

/-- Row 5 (`triton_mul2`, in-place): explicit per-program write frames over a 1D grid. -/
noncomputable def triton_mul2_inplace_frames (X : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel X n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint X n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := triton_mul2_inplace_step X n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 5 (`triton_mul2`, in-place): distinct programs have disjoint write footprints. -/
theorem triton_mul2_inplace_writes_disjoint (X : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (triton_mul2_inplace_frames X n B G s) :=
  block1DFootprint_disjoint X n B

/-- Row 5 (`triton_mul2`, in-place): structural ordinary-grid launch, write frame,
active coverage, and opaque read-footprint-tied index map. -/
theorem triton_mul2_inplace_structural (X : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel X n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel X n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ X ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel X n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem X o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel X n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → F'.mem X o = F.mem X o) :=
  block1D_unary_structural_of_exec (WithBot.realMul (some 2)) (triton_mul2_inplace_step X n B) s

/-! ### Row 6: `relu_triton_kernel` -/

/-- Active write footprint for `relu_triton_kernel` with caller cell coordinates `(ob, eb)`. -/
def scaledBlock1DFootprint (O : RegionName) (ob eb N B pid : Nat) : WriteFootprint :=
  fun a => a.1 = O ∧ ∃ j : Fin B, pid * B + j.val < N ∧ a.2 = ob + eb * (pid * B + j.val)

private theorem scaledBlock1DFootprint_disjoint {G : Nat} (O : RegionName) (ob eb N B : Nat)
    (heb : 0 < eb) :
    ∀ i₁ i₂ : GridIndex (grid1D G), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (scaledBlock1DFootprint O ob eb N B (pid0 i₁).val)
        (scaledBlock1DFootprint O ob eb N B (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, _, h₁⟩ ⟨_, j₂, _, h₂⟩
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) j₁.isLt
  have hmul : eb * ((pid0 i₁).val * B + j₁.val) = eb * ((pid0 i₂).val * B + j₂.val) := by
    have := h₁.symm.trans h₂
    omega
  have heq : (pid0 i₁).val * B + j₁.val = (pid0 i₂).val * B + j₂.val :=
    Nat.eq_of_mul_eq_mul_left heb hmul
  have hdiv := congrArg (· / B) heq
  dsimp only at hdiv
  rw [Nat.mul_comm _ B, Nat.mul_comm _ B, Nat.mul_add_div hB, Nat.mul_add_div hB,
    Nat.div_eq_of_lt j₁.isLt, Nat.div_eq_of_lt j₂.isLt, Nat.add_zero, Nat.add_zero] at hdiv
  exact hne (pid0_injective (Fin.ext hdiv))

private theorem relu_triton_kernel_step (X O : RegionName) (ib ob eb N B : Nat) (heb : 0 < eb)
    (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel s = some F ∧
      (∀ r o, ¬ scaledBlock1DFootprint O ob eb N B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < N →
        F.mem O (ob + eb * (s.pids 0 * B + j.val)) =
          MemCell.real (WithBot.unbotD 0
            (if ComparableDType.real.ge (s.readMemValue .real X (ib + eb * (s.pids 0 * B + j.val))) (some 0) then
              s.readMemValue .real X (ib + eb * (s.pids 0 * B + j.val))
            else some 0))) := by
  simp only [VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, Tile.select,
    NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · apply (foldl_writeMem_preserve (TileShape.allIndices [B]) _ O _ _ r o ?_ _).trans rfl
    intro i _ hP ⟨hr, ho⟩
    exact hnot ⟨hr, i.1, hP, ho⟩
  · rw [foldl_writeMem_hit (TileShape.allIndices [B])
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val < N)
      O (fun i => ob + eb * (s.pids 0 * B + i.1.val)) _ (j, PUnit.unit)
      (TileShape.mem_allIndices _ _) hjn (TileShape.allIndices_nodup _)
      (fun i _ _ heq => by
        simp only at heq
        have hmul : eb * (s.pids 0 * B + i.1.val) = eb * (s.pids 0 * B + j.val) := by omega
        have hidx := Nat.eq_of_mul_eq_mul_left heb hmul
        exact Prod.ext (Fin.ext (by change i.1.val = j.val; omega)) rfl)]
    simp [hjn]; norm_num

/-- Row 6 (`relu_triton_kernel`): explicit per-program write frames over a 1D grid. -/
noncomputable def relu_triton_kernel_frames (X O : RegionName) (ib ob eb N B G : Nat)
    (heb : 0 < eb) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => scaledBlock1DFootprint O ob eb N B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := relu_triton_kernel_step X O ib ob eb N B heb (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 6 (`relu_triton_kernel`): distinct programs have disjoint write footprints whenever `0 < eb`. -/
theorem relu_triton_kernel_writes_disjoint (X O : RegionName) (ib ob eb N B G : Nat)
    (heb : 0 < eb) (s : BlockState) :
    Kernel.GridWritesDisjoint (relu_triton_kernel_frames X O ib ob eb N B G heb s) :=
  scaledBlock1DFootprint_disjoint O ob eb N B heb

/-- Row 6 (`relu_triton_kernel`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map mapping `(X, ib + eb * k)` to `(O, ob + eb * k)`. -/
theorem relu_triton_kernel_structural (X O : RegionName) (ib ob eb N B G : Nat)
    (heb : 0 < eb) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ ∀ k, k < N → k < G * B → o ≠ ob + eb * k) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel
      (grid1D G) s F →
      ∀ k, k < N → k < G * B →
        (∃ v : ℝ, F.mem O (ob + eb * k) = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X (ib + eb * k) = s.mem X (ib + eb * k) →
          F'.mem O (ob + eb * k) = F.mem O (ob + eb * k)) := by
  let fp (i : GridIndex (grid1D G)) := scaledBlock1DFootprint O ob eb N B (pid0 i).val
  have hExec (st : BlockState) : ∀ i : GridIndex (grid1D G),
      ∃ F', exec (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel X O ib ob eb N B).toAlgKernel
        (st.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = st.mem r o := by
    intro i
    obtain ⟨F', hEx, hPres, _⟩ := relu_triton_kernel_step X O ib ob eb N B heb (st.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F', hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩
  have hDisj := scaledBlock1DFootprint_disjoint (G := G) O ob eb N B heb
  refine ⟨⟨_, ⟨⟨mkGridFrames fp (hExec s), hDisj, rfl⟩⟩⟩, ?_, ?_⟩
  · intro F hL r o hout
    apply ordinary_frame_outside fp (hExec s) hL
    intro i ⟨hr, j, hlt, ho⟩
    rcases hout with hne | hall
    · exact hne hr
    · have hp : (pid0 i).val + 1 ≤ G := (pid0 i).isLt
      have hmul : ((pid0 i).val + 1) * B ≤ G * B := Nat.mul_le_mul_right B hp
      have hstep : (pid0 i).val * B + j.val < ((pid0 i).val + 1) * B := by
        rw [Nat.add_mul, Nat.one_mul]
        exact Nat.add_lt_add_left j.isLt _
      exact hall ((pid0 i).val * B + j.val) hlt (Nat.lt_of_lt_of_le hstep hmul) ho
  · intro F hL k hkN hkG
    obtain ⟨_, hp, hmod, hrec⟩ := block1D_decompose hkG
    let i : GridIndex (grid1D G) := mkGrid1D ⟨k / B, hp⟩
    let j : Fin B := ⟨k % B, hmod⟩
    have hin : fp i (O, ob + eb * k) := by
      refine ⟨rfl, j, ?_, ?_⟩
      · simpa [i, j, pid0_mkGrid1D, hrec] using hkN
      · simp [i, j, pid0_mkGrid1D, hrec]
    obtain ⟨Fi, hExi, _, hHiti⟩ := relu_triton_kernel_step X O ib ob eb N B heb (s.withGridIndex i)
    have hObs := ordinary_observe_active fp hDisj (hExec s) hL i hin hExi
    have hCell : F.mem O (ob + eb * k) =
        MemCell.real (WithBot.unbotD 0
          (if ComparableDType.real.ge (s.readMemValue .real X (ib + eb * k)) (some 0) then
            s.readMemValue .real X (ib + eb * k)
          else some 0)) := by
      rw [hObs]
      have h := hHiti j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hkN)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    refine ⟨⟨_, hCell⟩, fun s' F' hL' hMemX => ?_⟩
    obtain ⟨Fi', hExi', _, hHiti'⟩ := relu_triton_kernel_step X O ib ob eb N B heb (s'.withGridIndex i)
    have hObs' := ordinary_observe_active fp hDisj (hExec s') hL' i hin hExi'
    have hCell' : F'.mem O (ob + eb * k) =
        MemCell.real (WithBot.unbotD 0
          (if ComparableDType.real.ge (s'.readMemValue .real X (ib + eb * k)) (some 0) then
            s'.readMemValue .real X (ib + eb * k)
          else some 0)) := by
      rw [hObs']
      have h := hHiti' j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hkN)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    rw [hCell', hCell, BlockState.readMemValue_congr .real hMemX]

/-- Row 6 (`relu_triton_kernel`): specialization to `originalKernel N` on its ceiling launch grid. -/
theorem relu_triton_kernel_original_structural (N : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.originalKernel N).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.ReluTritonKernel.gridCount N)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.originalKernel N).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.ReluTritonKernel.gridCount N)) s F →
      ∀ (r : RegionName) o, (r ≠ "out" ∨ N ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.originalKernel N).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.ReluTritonKernel.gridCount N)) s F →
      ∀ k, k < N →
        (∃ v : ℝ, F.mem "out" k = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.ReluTritonKernel.originalKernel N).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.ReluTritonKernel.gridCount N)) s' F' →
          s'.mem "x" k = s.mem "x" k → F'.mem "out" k = F.mem "out" k) := by
  have hcov : N ≤ VeriTile.Bench.Repairs.ReluTritonKernel.gridCount N *
      VeriTile.Bench.Repairs.ReluTritonKernel.blockSize :=
    ceiling_grid_covers N 1024 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := relu_triton_kernel_structural "x" "out" 0 0 1 N
    VeriTile.Bench.Repairs.ReluTritonKernel.blockSize
    (VeriTile.Bench.Repairs.ReluTritonKernel.gridCount N) (by decide) s
  refine ⟨hEx, fun F hL r o hout => hFr F hL r o ?_, fun F hL k hk => ?_⟩
  · rcases hout with hne | hge
    · exact Or.inl hne
    · exact Or.inr fun k hkN _ => by omega
  · simpa using hAct F hL k hk (Nat.lt_of_lt_of_le hk hcov)

/-! ### Row 7: `relu_strided_buffer` (monolithic one-tile and grid-stride loop) -/

/-- Signed strided cell offset `(base + c * stride).toNat` for logical coordinate `c`. -/
def stridedOffset (base stride : Int) (c : Nat) : Nat :=
  (base + (c : Int) * stride).toNat

private theorem stridedOffset_inj {base stride : Int} {s0 : Nat} (hstride : stride ≠ 0)
    (hnonneg : ∀ c, c < s0 → 0 ≤ base + (c : Int) * stride)
    {c₁ c₂ : Nat} (h₁ : c₁ < s0) (h₂ : c₂ < s0)
    (heq : stridedOffset base stride c₁ = stridedOffset base stride c₂) :
    c₁ = c₂ := by
  have hnn1 := hnonneg c₁ h₁
  have hnn2 := hnonneg c₂ h₂
  have hint : base + (c₁ : Int) * stride = base + (c₂ : Int) * stride := by
    have h1 : ((stridedOffset base stride c₁ : Nat) : Int) = base + (c₁ : Int) * stride :=
      Int.toNat_of_nonneg hnn1
    have h2 : ((stridedOffset base stride c₂ : Nat) : Int) = base + (c₂ : Int) * stride :=
      Int.toNat_of_nonneg hnn2
    rw [← h1, ← h2, heq]
  have hmul : ((c₁ : Int) - (c₂ : Int)) * stride = 0 := by
    rw [Int.sub_mul]
    omega
  have hsub : (c₁ : Int) - (c₂ : Int) = 0 := (Int.mul_eq_zero.mp hmul).resolve_right hstride
  omega

/-- Active write footprint for one monolithic tile of `relu_strided_buffer`. -/
def stridedOneTileFootprint (O : RegionName) (ob os : Int) (s0 ts pid : Nat) : WriteFootprint :=
  fun a => a.1 = O ∧ ∃ j : Fin ts, pid * ts + j.val < s0 ∧
    a.2 = stridedOffset ob os (pid * ts + j.val)

/-- Active write footprint for one grid-stride program of `relu_strided_buffer`. -/
def stridedGridStrideFootprint (O : RegionName) (ob os : Int) (s0 G tpc ts pid : Nat) :
    WriteFootprint :=
  fun a => a.1 = O ∧ ∃ m : Fin tpc, ∃ j : Fin ts,
    (pid + m.val * G) * ts + j.val < s0 ∧
    a.2 = stridedOffset ob os ((pid + m.val * G) * ts + j.val)

private noncomputable def fp32ReluPayload (x : TileCarrier .fp32) : TileCarrier .fp32 :=
  let v := FloatDType.fp32.cast .fp32 x
  FloatDType.fp32.cast .fp32
    (if FloatDType.fp32.comparableDType.gt v (FloatDType.real.cast .fp32 (some 0.0)) then
      v
    else FloatDType.real.cast .fp32 (some 0.0))

private theorem stridedOneTileFootprint_disjoint {G : Nat} (O : RegionName) (ob os : Int)
    (s0 ts : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os) :
    ∀ i₁ i₂ : GridIndex (grid1D G), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (stridedOneTileFootprint O ob os s0 ts (pid0 i₁).val)
        (stridedOneTileFootprint O ob os s0 ts (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, hlt₁, h₁⟩ ⟨_, j₂, hlt₂, h₂⟩
  have hts : 0 < ts := Nat.lt_of_le_of_lt (Nat.zero_le _) j₁.isLt
  have hc := stridedOffset_inj hos hnn hlt₁ hlt₂ (h₁.symm.trans h₂)
  have hdiv := congrArg (· / ts) hc
  dsimp only at hdiv
  rw [Nat.mul_comm _ ts, Nat.mul_comm _ ts, Nat.mul_add_div hts, Nat.mul_add_div hts,
    Nat.div_eq_of_lt j₁.isLt, Nat.div_eq_of_lt j₂.isLt, Nat.add_zero, Nat.add_zero] at hdiv
  exact hne (pid0_injective (Fin.ext hdiv))

private theorem stridedGridStrideFootprint_disjoint {G : Nat} (O : RegionName) (ob os : Int)
    (s0 tpc ts : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os) :
    ∀ i₁ i₂ : GridIndex (grid1D G), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (stridedGridStrideFootprint O ob os s0 G tpc ts (pid0 i₁).val)
        (stridedGridStrideFootprint O ob os s0 G tpc ts (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, m₁, j₁, hlt₁, h₁⟩ ⟨_, m₂, j₂, hlt₂, h₂⟩
  have hts : 0 < ts := Nat.lt_of_le_of_lt (Nat.zero_le _) j₁.isLt
  have hc := stridedOffset_inj hos hnn hlt₁ hlt₂ (h₁.symm.trans h₂)
  have hdiv := congrArg (· / ts) hc
  dsimp only at hdiv
  rw [Nat.mul_comm _ ts, Nat.mul_comm _ ts, Nat.mul_add_div hts, Nat.mul_add_div hts,
    Nat.div_eq_of_lt j₁.isLt, Nat.div_eq_of_lt j₂.isLt, Nat.add_zero, Nat.add_zero] at hdiv
  have hmod := congrArg (· % G) hdiv
  dsimp only at hmod
  rw [Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt (pid0 i₁).isLt, Nat.mod_eq_of_lt (pid0 i₂).isLt] at hmod
  exact hne (pid0_injective (Fin.ext hmod))

private theorem evalOp_castFloat_fp32_fp32 {shape : TileShape}
    (a : Op .fp32 shape) (s : BlockState) :
    evalOp (dtype := .fp32) (Op.castFloat .fp32 .fp32 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => FloatDType.fp32.cast .fp32 (va.data i)⟩) := by
  simpa using evalOp_castFloat .fp32 .fp32 a s

private theorem evalOp_castFloat_real_fp32 {shape : TileShape}
    (a : Op .real shape) (s : BlockState) :
    evalOp (dtype := .fp32) (Op.castFloat .real .fp32 a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => FloatDType.real.cast .fp32 (va.data i)⟩) := by
  simpa using evalOp_castFloat .real .fp32 a s

private theorem evalOp_withPrecision_fp32 (p : IndexComputePrecision) {shape : TileShape}
    (a : Op .fp32 shape) (s : BlockState) :
    evalOp (dtype := .fp32) (Op.withPrecision .fp32 p a) s = evalOp a s := by
  conv_lhs => unfold evalOp
  rfl

private theorem relu_strided_oneTile_step (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
      X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel s = some F ∧
      (∀ r o, ¬ stridedOneTileFootprint O ob os s0 ts (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin ts, s.pids 0 * ts + j.val < s0 →
        F.mem O (stridedOffset ob os (s.pids 0 * ts + j.val)) =
          MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
            (fp32ReluPayload (s.readMemValue .fp32 X (stridedOffset ib is (s.pids 0 * ts + j.val))))))) := by
  simp only [VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, Except.bind, bind]
  simp (config := { maxSteps := 20000000 }) [exec, stepStmts, stepStmt, evalOp,
    evalOp_castFloat_fp32_fp32, evalOp_castFloat_real_fp32, evalOp_withPrecision_fp32,
    Tile.ptrAdd, Tile.bop, Tile.cop, Tile.select, NumericDType.add, NumericDType.sub,
    NumericDType.mul, NumericDType.div, ComparableDType.lt, ComparableDType.ge,
    Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta, Tile.vec, BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · apply (foldl_writeMemAs_preserve (TileShape.allIndices [ts]) _ .fp32 O _ _ r o ?_ _).trans rfl
    intro i _ hP ⟨hr, ho⟩
    have hlt : s.pids 0 * ts + i.1.val < s0 := by
      have h' : (0 : Int) ≤ (s.pids 0 : Int) * (ts : Int) + (i.1.val : Int) ∧
          (s.pids 0 : Int) * (ts : Int) + (i.1.val : Int) < (s0 : Int) := by
        simpa using hP
      omega
    exact hnot ⟨hr, i.1, hlt, by simpa [stridedOffset, Int.natCast_add, Int.natCast_mul] using ho⟩
  · have hP0 : (0 : Int) ≤ (s.pids 0 : Int) * (ts : Int) + (j.val : Int) ∧
        (s.pids 0 : Int) * (ts : Int) + (j.val : Int) < (s0 : Int) := by
      have hcast : (s.pids 0 : Int) * (ts : Int) = ((s.pids 0 * ts : Nat) : Int) := by push_cast; rfl
      rw [hcast]
      constructor <;> omega
    simp only [stridedOffset, Int.natCast_add, Int.natCast_mul]
    rw [foldl_writeMemAs_hit (TileShape.allIndices [ts])
      (fun i : TileIndex [ts] =>
        (0 : Int) ≤ (s.pids 0 : Int) * (ts : Int) + (i.1.val : Int) ∧
        (s.pids 0 : Int) * (ts : Int) + (i.1.val : Int) < (s0 : Int))
      .fp32 O
      (fun i => (ob + ((s.pids 0 : Int) * (ts : Int) + (i.1.val : Int)) * os).toNat)
      _ (j, PUnit.unit)
      (TileShape.mem_allIndices _ _) hP0 (TileShape.allIndices_nodup _)
      (fun i _ hPi heq => by
        simp only at hPi heq
        have hcast : (s.pids 0 : Int) * (ts : Int) = ((s.pids 0 * ts : Nat) : Int) := by push_cast; rfl
        have hlti : s.pids 0 * ts + i.1.val < s0 := by rw [hcast] at hPi; omega
        have hc := stridedOffset_inj hos hnn hlti hjn
          (by simpa [stridedOffset, Int.natCast_add, Int.natCast_mul] using heq)
        exact Prod.ext (Fin.ext (by change i.1.val = j.val; omega)) rfl)]
    simp [fp32ReluPayload, hP0]
    rfl

/-- Row 7 (`relu_strided_buffer`, monolithic `one_tile_per_cta = true`):
explicit per-program write frames over a 1D grid. -/
noncomputable def relu_strided_buffer_oneTile_frames (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts G : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => stridedOneTileFootprint O ob os s0 ts (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ :=
      relu_strided_oneTile_step X O ib ob is os s0 nt tpc ts hos hnn (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 7 (`relu_strided_buffer`, `one_tile_per_cta = true`):
distinct programs have disjoint strided write footprints. -/
theorem relu_strided_buffer_oneTile_writes_disjoint (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts G : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    Kernel.GridWritesDisjoint
      (relu_strided_buffer_oneTile_frames X O ib ob is os s0 nt tpc ts G hos hnn s) :=
  stridedOneTileFootprint_disjoint O ob os s0 ts hos hnn

/-- Row 7 (`relu_strided_buffer`, `one_tile_per_cta = true`):
structural ordinary-grid launch, strided write frame, active coverage, and opaque
FP32 read-footprint-tied index map from `stridedOffset ib is c` to `stridedOffset ob os c`. -/
theorem relu_strided_buffer_oneTile_structural (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts G : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ ∀ c, c < s0 → c < G * ts → o ≠ stridedOffset ob os c) →
        F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel
      (grid1D G) s F →
      ∀ c, c < s0 → c < G * ts →
        (∃ v : TileCarrier .fp32, F.mem O (stridedOffset ob os c) = MemCell.of .fp32 v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
            X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X (stridedOffset ib is c) = s.mem X (stridedOffset ib is c) →
          F'.mem O (stridedOffset ob os c) = F.mem O (stridedOffset ob os c)) := by
  let k := (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
    X O ib ob is os s0 nt tpc ts Bool.true).toAlgKernel
  let fp (i : GridIndex (grid1D G)) := stridedOneTileFootprint O ob os s0 ts (pid0 i).val
  have hExec (st : BlockState) : ∀ i : GridIndex (grid1D G),
      ∃ F', exec k (st.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = st.mem r o := by
    intro i
    obtain ⟨F', hEx, hPres, _⟩ :=
      relu_strided_oneTile_step X O ib ob is os s0 nt tpc ts hos hnn (st.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F', hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩
  have hDisj := stridedOneTileFootprint_disjoint (G := G) O ob os s0 ts hos hnn
  refine ⟨⟨_, ⟨⟨mkGridFrames fp (hExec s), hDisj, rfl⟩⟩⟩, ?_, ?_⟩
  · intro F hL r o hout
    apply ordinary_frame_outside fp (hExec s) hL
    intro i ⟨hr, j, hlt, ho⟩
    rcases hout with hne | hall
    · exact hne hr
    · have hp : (pid0 i).val + 1 ≤ G := (pid0 i).isLt
      have hmul : ((pid0 i).val + 1) * ts ≤ G * ts := Nat.mul_le_mul_right ts hp
      have hstep : (pid0 i).val * ts + j.val < ((pid0 i).val + 1) * ts := by
        rw [Nat.add_mul, Nat.one_mul]
        exact Nat.add_lt_add_left j.isLt _
      exact hall ((pid0 i).val * ts + j.val) hlt (Nat.lt_of_lt_of_le hstep hmul) ho
  · intro F hL c hcs0 hcG
    obtain ⟨_, hp, hmod, hrec⟩ := block1D_decompose hcG
    let i : GridIndex (grid1D G) := mkGrid1D ⟨c / ts, hp⟩
    let j : Fin ts := ⟨c % ts, hmod⟩
    have hin : fp i (O, stridedOffset ob os c) := by
      refine ⟨rfl, j, ?_, ?_⟩
      · simpa [i, j, pid0_mkGrid1D, hrec] using hcs0
      · simp [i, j, pid0_mkGrid1D, hrec]
    obtain ⟨Fi, hExi, _, hHiti⟩ :=
      relu_strided_oneTile_step X O ib ob is os s0 nt tpc ts hos hnn (s.withGridIndex i)
    have hObs := ordinary_observe_active fp hDisj (hExec s) hL i hin hExi
    have hCell : F.mem O (stridedOffset ob os c) =
        MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
          (fp32ReluPayload (s.readMemValue .fp32 X (stridedOffset ib is c))))) := by
      rw [hObs]
      have h := hHiti j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hcs0)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    refine ⟨⟨_, hCell⟩, fun s' F' hL' hMemX => ?_⟩
    obtain ⟨Fi', hExi', _, hHiti'⟩ :=
      relu_strided_oneTile_step X O ib ob is os s0 nt tpc ts hos hnn (s'.withGridIndex i)
    have hObs' := ordinary_observe_active fp hDisj (hExec s') hL' i hin hExi'
    have hCell' : F'.mem O (stridedOffset ob os c) =
        MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
          (fp32ReluPayload (s'.readMemValue .fp32 X (stridedOffset ib is c))))) := by
      rw [hObs']
      have h := hHiti' j (by simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec] using hcs0)
      simpa [i, j, withGridIndex_pids_zero, pid0_mkGrid1D, hrec, BlockState.readMemValue] using h
    rw [hCell', hCell, BlockState.readMemValue_congr .fp32 hMemX]

private def reluStridedLoopBody (X O : RegionName) (ib ob is os : Int) (s0 ts : Nat) : List Stmt :=
  [Stmt.assign TileDType.nat [] "tile_id"
      (Op.add NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid")
        (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "j")
          (Op.ref TileDType.nat [] "num_ctas"))),
    Stmt.assign TileDType.nat [] "tile_id0" (Op.ref TileDType.nat [] "tile_id"),
    Stmt.assign TileDType.nat [] "offset0"
      (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "tile_id0") (Op.constNat ts)),
    Stmt.assign TileDType.int [ts] "__veritile_block_6"
      (Op.add NumericDType.int Broadcast.scalarL (Op.ref TileDType.nat [] "offset0").castNatToInt
        (Op.arange ts).castNatToInt),
    Stmt.assign TileDType.bool [ts] "__veritile_block_7"
      (Op.boolAnd Broadcast.nil.consSame
        (Op.ge ComparableDType.int Broadcast.scalarR (Op.ref TileDType.int [ts] "__veritile_block_6")
          (Op.constInt 0))
        (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref TileDType.int [ts] "__veritile_block_6")
          (Op.constNat s0).castNatToInt)),
    Stmt.assign TileDType.ptr [ts] "in0_bptr"
      (Op.ptrAdd Broadcast.scalarL (Op.ptrBase X)
        (Op.add NumericDType.int Broadcast.scalarL (Op.constInt ib)
            (Op.mul NumericDType.int Broadcast.scalarR
              (Op.ref TileDType.int [ts] "__veritile_block_6") (Op.constInt is))).castIntToNat),
    Stmt.assign TileDType.fp32 [ts] "__veritile_load_1"
      (Op.load TileDType.fp32 (MemAccess.ptr (Op.ref TileDType.ptr [ts] "in0_bptr"))
        (MaskOpt.mask (Op.ref TileDType.bool [ts] "__veritile_block_7"))),
    Stmt.assign TileDType.fp32 [ts] "in0"
      (Op.castFloat FloatDType.fp32 FloatDType.fp32
        (Op.withPrecision FloatDType.fp32 IndexComputePrecision.fp32
          (Op.ref TileDType.fp32 [ts] "__veritile_load_1"))),
    Stmt.assign TileDType.fp32 [ts] "__veritile_block_8" (Op.ref TileDType.fp32 [ts] "in0"),
    Stmt.assign TileDType.fp32 [ts] "__veritile_block_9"
      ((Op.gt FloatDType.fp32.comparableDType Broadcast.scalarR
            (Op.ref TileDType.fp32 [ts] "__veritile_block_8")
            (Op.castFloat FloatDType.real FloatDType.fp32 (Op.const 0.0))).where
        (Op.ref TileDType.fp32 [ts] "__veritile_block_8")
        ((Op.castFloat FloatDType.real FloatDType.fp32 (Op.const 0.0)).broadcast [ts])),
    Stmt.assign TileDType.fp32 [ts] "out0" (Op.ref TileDType.fp32 [ts] "__veritile_block_9"),
    Stmt.assign TileDType.int [ts] "__veritile_block_10"
      (Op.add NumericDType.int Broadcast.scalarL (Op.ref TileDType.nat [] "offset0").castNatToInt
        (Op.arange ts).castNatToInt),
    Stmt.assign TileDType.bool [ts] "__veritile_block_11"
      (Op.boolAnd Broadcast.nil.consSame
        (Op.ge ComparableDType.int Broadcast.scalarR (Op.ref TileDType.int [ts] "__veritile_block_10")
          (Op.constInt 0))
        (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref TileDType.int [ts] "__veritile_block_10")
          (Op.constNat s0).castNatToInt)),
    Stmt.assign TileDType.ptr [ts] "out0_bptr"
      (Op.ptrAdd Broadcast.scalarL (Op.ptrBase O)
        (Op.add NumericDType.int Broadcast.scalarL (Op.constInt ob)
            (Op.mul NumericDType.int Broadcast.scalarR
              (Op.ref TileDType.int [ts] "__veritile_block_10") (Op.constInt os))).castIntToNat),
    Stmt.store TileDType.fp32 [ts] (MemAccess.ptr (Op.ref TileDType.ptr [ts] "out0_bptr"))
      (Op.castFloat FloatDType.fp32 FloatDType.fp32
        (Op.withPrecision FloatDType.fp32 IndexComputePrecision.fp32
          (Op.ref TileDType.fp32 [ts] "out0")))
      (MaskOpt.mask (Op.ref TileDType.bool [ts] "__veritile_block_11"))]

private theorem relu_strided_loop_iter (X O : RegionName) (ib ob is os : Int)
    (s0 ts pid G iter : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (st : BlockState)
    (hpid : st.regs .nat [] "pid" = some (Tile.scalar pid))
    (hctas : st.regs .nat [] "num_ctas" = some (Tile.scalar G)) :
    ∃ st', stepStmts (reluStridedLoopBody X O ib ob is os s0 ts)
        (st.setReg "j" .nat [] (Tile.scalar iter)) = some st' ∧
      st'.regs .nat [] "pid" = some (Tile.scalar pid) ∧
      st'.regs .nat [] "num_ctas" = some (Tile.scalar G) ∧
      (∀ r o, ¬ stridedOneTileFootprint O ob os s0 ts (pid + iter * G) (r, o) →
        st'.mem r o = st.mem r o) ∧
      (∀ j : Fin ts, (pid + iter * G) * ts + j.val < s0 →
        st'.mem O (stridedOffset ob os ((pid + iter * G) * ts + j.val)) =
          MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
            (fp32ReluPayload (st.readMemValue .fp32 X (stridedOffset ib is ((pid + iter * G) * ts + j.val))))))) := by
  simp (config := { maxSteps := 20000000 }) [reluStridedLoopBody, stepStmts, stepStmt, evalOp,
    evalOp_castFloat_fp32_fp32, evalOp_castFloat_real_fp32, evalOp_withPrecision_fp32,
    Tile.ptrAdd, Tile.bop, Tile.cop, Tile.select, NumericDType.add, NumericDType.mul,
    ComparableDType.lt, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta, Tile.vec, BlockState.writeMemTyped, hpid, hctas]
  refine ⟨?_, ?_, fun r o hnot => ?_, fun j hjn => ?_⟩
  · rw [foldl_writeMemAs_regs]; simp [hpid]
  · rw [foldl_writeMemAs_regs]; simp [hctas]
  · apply (foldl_writeMemAs_preserve (TileShape.allIndices [ts]) _ .fp32 O _ _ r o ?_ _).trans rfl
    intro i _ hP ⟨hr, ho⟩
    have hcast : ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) =
        (((pid + iter * G) * ts : Nat) : Int) := by push_cast; rfl
    have hlt : (pid + iter * G) * ts + i.1.val < s0 := by
      have h' : (0 : Int) ≤ ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (i.1.val : Int) ∧
          ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (i.1.val : Int) < (s0 : Int) := by
        simpa using hP
      rw [hcast] at h'
      omega
    exact hnot ⟨hr, i.1, hlt, by simpa [stridedOffset, Int.natCast_add, Int.natCast_mul] using ho⟩
  · have hcast : ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) =
        (((pid + iter * G) * ts : Nat) : Int) := by push_cast; rfl
    have hP0 : (0 : Int) ≤ ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (j.val : Int) ∧
        ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (j.val : Int) < (s0 : Int) := by
      rw [hcast]
      constructor <;> omega
    simp only [stridedOffset, Int.natCast_add, Int.natCast_mul]
    rw [foldl_writeMemAs_hit (TileShape.allIndices [ts])
      (fun i : TileIndex [ts] =>
        (0 : Int) ≤ ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (i.1.val : Int) ∧
        ((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (i.1.val : Int) < (s0 : Int))
      .fp32 O
      (fun i => (ob + (((pid : Int) + (iter : Int) * (G : Int)) * (ts : Int) + (i.1.val : Int)) * os).toNat)
      _ (j, PUnit.unit)
      (TileShape.mem_allIndices _ _) hP0 (TileShape.allIndices_nodup _)
      (fun i _ hPi heq => by
        simp only at hPi heq
        have hlti : (pid + iter * G) * ts + i.1.val < s0 := by rw [hcast] at hPi; omega
        have hc := stridedOffset_inj hos hnn hlti hjn
          (by simpa [stridedOffset, Int.natCast_add, Int.natCast_mul] using heq)
        exact Prod.ext (Fin.ext (by change i.1.val = j.val; omega)) rfl)]
    simp [fp32ReluPayload, hP0]
    rfl

private theorem relu_strided_loop_aux (X O : RegionName) (ib ob is os : Int)
    (s0 tpc ts pid G : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (rem cur : Nat) (hrem : cur + rem = tpc) (st : BlockState)
    (hpid : st.regs .nat [] "pid" = some (Tile.scalar pid))
    (hctas : st.regs .nat [] "num_ctas" = some (Tile.scalar G)) :
    ∃ F, stepForRangeAux "j" cur tpc 1 (reluStridedLoopBody X O ib ob is os s0 ts) st = some F ∧
      (∀ r o, (∀ m, cur ≤ m → m < tpc → ¬ stridedOneTileFootprint O ob os s0 ts (pid + m * G) (r, o)) →
        F.mem r o = st.mem r o) ∧
      (X ≠ O → 0 < G →
        ∀ m, cur ≤ m → m < tpc → ∀ j : Fin ts, (pid + m * G) * ts + j.val < s0 →
          F.mem O (stridedOffset ob os ((pid + m * G) * ts + j.val)) =
            MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
              (fp32ReluPayload (st.readMemValue .fp32 X (stridedOffset ib is ((pid + m * G) * ts + j.val))))))) := by
  induction rem generalizing cur st with
  | zero =>
    have hcur : cur = tpc := by omega
    subst hcur
    refine ⟨st, ?_, fun _ _ _ => rfl, fun _ _ m hm1 hm2 => by omega⟩
    unfold stepForRangeAux
    simp
  | succ rem ih =>
    have hlt : cur < tpc := by omega
    obtain ⟨st1, hStep, hpid1, hctas1, hPres1, hHit1⟩ :=
      relu_strided_loop_iter X O ib ob is os s0 ts pid G cur hos hnn st hpid hctas
    obtain ⟨F, hRest, hPresRest, hHitRest⟩ := ih (cur + 1) (by omega) st1 hpid1 hctas1
    refine ⟨F, ?_, ?_, ?_⟩
    · unfold stepForRangeAux
      simp [hlt, hStep, hRest]
    · intro r o hout
      rw [hPresRest r o (fun m hm1 hm2 => hout m (by omega) hm2),
        hPres1 r o (hout cur (Nat.le_refl _) hlt)]
    · intro hXO hG m hm1 hm2 j hjn
      by_cases hmeq : m = cur
      · subst m
        have hnotlater : ∀ m', cur + 1 ≤ m' → m' < tpc →
            ¬ stridedOneTileFootprint O ob os s0 ts (pid + m' * G)
              (O, stridedOffset ob os ((pid + cur * G) * ts + j.val)) := by
          intro m' hm'1 _ ⟨_, j', hlt', heq⟩
          have hts : 0 < ts := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
          have hc := stridedOffset_inj hos hnn hlt' hjn heq.symm
          have hdiv := congrArg (· / ts) hc
          dsimp only at hdiv
          rw [Nat.mul_comm _ ts, Nat.mul_comm _ ts, Nat.mul_add_div hts, Nat.mul_add_div hts,
            Nat.div_eq_of_lt j'.isLt, Nat.div_eq_of_lt j.isLt, Nat.add_zero, Nat.add_zero] at hdiv
          have hmEq : m' * G = cur * G := by omega
          have := Nat.eq_of_mul_eq_mul_right hG hmEq
          omega
        rw [hPresRest _ _ hnotlater, hHit1 j hjn]
      · have hm' : cur + 1 ≤ m := by omega
        have hXpres : st1.mem X (stridedOffset ib is ((pid + m * G) * ts + j.val)) =
            st.mem X (stridedOffset ib is ((pid + m * G) * ts + j.val)) :=
          hPres1 X _ (fun h => hXO h.1)
        rw [hHitRest hXO hG m hm' hm2 j hjn, BlockState.readMemValue_congr .fp32 hXpres]

private theorem relu_strided_gridStride_step (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
      X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel s = some F ∧
      (∀ r o, ¬ stridedGridStrideFootprint O ob os s0 (s.numPids 0) tpc ts (s.pids 0) (r, o) →
        F.mem r o = s.mem r o) ∧
      (X ≠ O → 0 < s.numPids 0 →
        ∀ m : Fin tpc, ∀ j : Fin ts, (s.pids 0 + m.val * s.numPids 0) * ts + j.val < s0 →
          F.mem O (stridedOffset ob os ((s.pids 0 + m.val * s.numPids 0) * ts + j.val)) =
            MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
              (fp32ReluPayload (s.readMemValue .fp32 X
                (stridedOffset ib is ((s.pids 0 + m.val * s.numPids 0) * ts + j.val))))))) := by
  let st0 := ((s.setReg "pid" .nat [] (Tile.scalar (s.pids 0))).setReg "num_tiles0" .nat []
    (Tile.scalar ((s0 + ts - 1) / ts))).setReg "num_ctas" .nat [] (Tile.scalar (s.numPids 0))
  obtain ⟨F, hLoop, hPres, hHit⟩ := relu_strided_loop_aux X O ib ob is os s0 tpc ts
    (s.pids 0) (s.numPids 0) hos hnn tpc 0 (Nat.zero_add tpc) st0 (by simp [st0]) (by simp [st0])
  refine ⟨F, ?_, ?_, ?_⟩
  · simp only [VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, Except.bind, bind]
    simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, NumericDType.add, NumericDType.sub,
      NumericDType.div, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    change (match match stepForRangeAux "j" 0 tpc 1 (reluStridedLoopBody X O ib ob is os s0 ts) st0
      with | some s' => some s' | none => none with | some s' => some s' | none => none) = some F
    rw [hLoop]
  · intro r o hnot
    apply (hPres r o _).trans rfl
    intro m _ hm ⟨hr, j, hlt, ho⟩
    exact hnot ⟨hr, ⟨m, hm⟩, j, hlt, ho⟩
  · intro hXO hG m j hjn
    have h := hHit hXO hG m.val (Nat.zero_le _) m.isLt j hjn
    simpa [st0, BlockState.readMemValue] using h

/-- Row 7 (`relu_strided_buffer`, grid-stride `one_tile_per_cta = false`):
explicit per-program write frames over a 1D grid. -/
noncomputable def relu_strided_buffer_gridStride_frames (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts G : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => stridedGridStrideFootprint O ob os s0 G tpc ts (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ :=
      relu_strided_gridStride_step X O ib ob is os s0 nt tpc ts hos hnn (s.withGridIndex i)
    rw [withGridIndex_pids_zero, withGridIndex_numPids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 7 (`relu_strided_buffer`, grid-stride `one_tile_per_cta = false`):
distinct programs have disjoint strided write footprints across all loop iterations. -/
theorem relu_strided_buffer_gridStride_writes_disjoint (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts G : Nat) (hos : os ≠ 0) (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os)
    (s : BlockState) :
    Kernel.GridWritesDisjoint
      (relu_strided_buffer_gridStride_frames X O ib ob is os s0 nt tpc ts G hos hnn s) :=
  stridedGridStrideFootprint_disjoint O ob os s0 tpc ts hos hnn

/-- Row 7 (`relu_strided_buffer`, grid-stride `one_tile_per_cta = false`):
structural ordinary-grid launch, strided write frame, active coverage, and opaque
FP32 read-footprint-tied index map across the full grid-stride loop. -/
theorem relu_strided_buffer_gridStride_structural (X O : RegionName) (ib ob is os : Int)
    (s0 nt tpc ts G : Nat) (hXO : X ≠ O) (hos : os ≠ 0)
    (hnn : ∀ c, c < s0 → 0 ≤ ob + (c : Int) * os) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ ∀ c, c < s0 → c < tpc * G * ts → o ≠ stridedOffset ob os c) →
        F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel
      (grid1D G) s F →
      ∀ c, c < s0 → c < tpc * G * ts →
        (∃ v : TileCarrier .fp32, F.mem O (stridedOffset ob os c) = MemCell.of .fp32 v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
            X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X (stridedOffset ib is c) = s.mem X (stridedOffset ib is c) →
          F'.mem O (stridedOffset ob os c) = F.mem O (stridedOffset ob os c)) := by
  let k := (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
    X O ib ob is os s0 nt tpc ts Bool.false).toAlgKernel
  let fp (i : GridIndex (grid1D G)) := stridedGridStrideFootprint O ob os s0 G tpc ts (pid0 i).val
  have hExec (st : BlockState) : ∀ i : GridIndex (grid1D G),
      ∃ F', exec k (st.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = st.mem r o := by
    intro i
    obtain ⟨F', hEx, hPres, _⟩ :=
      relu_strided_gridStride_step X O ib ob is os s0 nt tpc ts hos hnn (st.withGridIndex i)
    rw [withGridIndex_pids_zero, withGridIndex_numPids_zero] at hPres
    exact ⟨F', hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩
  have hDisj := stridedGridStrideFootprint_disjoint (G := G) O ob os s0 tpc ts hos hnn
  refine ⟨⟨_, ⟨⟨mkGridFrames fp (hExec s), hDisj, rfl⟩⟩⟩, ?_, ?_⟩
  · intro F hL r o hout
    apply ordinary_frame_outside fp (hExec s) hL
    intro i ⟨hr, m, j, hlt, ho⟩
    rcases hout with hne | hall
    · exact hne hr
    · have htid : (pid0 i).val + m.val * G < tpc * G := by
        have h1 : (pid0 i).val + m.val * G < (m.val + 1) * G := by
          rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
          exact Nat.add_lt_add_left (pid0 i).isLt _
        exact Nat.lt_of_lt_of_le h1 (Nat.mul_le_mul_right G m.isLt)
      have hcoord : ((pid0 i).val + m.val * G) * ts + j.val < tpc * G * ts := by
        have h1 : ((pid0 i).val + m.val * G) * ts + j.val < ((pid0 i).val + m.val * G + 1) * ts := by
          rw [Nat.add_mul _ 1 ts, Nat.one_mul]
          exact Nat.add_lt_add_left j.isLt _
        exact Nat.lt_of_lt_of_le h1 (Nat.mul_le_mul_right ts htid)
      exact hall (((pid0 i).val + m.val * G) * ts + j.val) hlt hcoord ho
  · intro F hL c hcs0 hcTot
    have hts : 0 < ts := by
      by_contra h
      have hz : ts = 0 := by omega
      subst hz; simp at hcTot
    have hG : 0 < G := by
      by_contra h
      have hz : G = 0 := by omega
      subst hz; simp at hcTot
    have htid : c / ts < tpc * G := (Nat.div_lt_iff_lt_mul hts).2 hcTot
    have hm : (c / ts) / G < tpc := (Nat.div_lt_iff_lt_mul hG).2 htid
    let i : GridIndex (grid1D G) := mkGrid1D ⟨(c / ts) % G, Nat.mod_lt _ hG⟩
    let m : Fin tpc := ⟨(c / ts) / G, hm⟩
    let j : Fin ts := ⟨c % ts, Nat.mod_lt _ hts⟩
    have hrecTid : (pid0 i).val + m.val * G = c / ts := by
      simp only [i, m, pid0_mkGrid1D]
      rw [Nat.add_comm, Nat.mul_comm]
      exact Nat.div_add_mod (c / ts) G
    have hrec : ((pid0 i).val + m.val * G) * ts + j.val = c := by
      rw [hrecTid, Nat.mul_comm]
      exact Nat.div_add_mod c ts
    have hin : fp i (O, stridedOffset ob os c) := by
      refine ⟨rfl, m, j, ?_, ?_⟩
      · simpa [hrec] using hcs0
      · simp [hrec]
    obtain ⟨Fi, hExi, _, hHiti⟩ :=
      relu_strided_gridStride_step X O ib ob is os s0 nt tpc ts hos hnn (s.withGridIndex i)
    have hObs := ordinary_observe_active fp hDisj (hExec s) hL i hin hExi
    have hCell : F.mem O (stridedOffset ob os c) =
        MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
          (fp32ReluPayload (s.readMemValue .fp32 X (stridedOffset ib is c))))) := by
      rw [hObs]
      have h := hHiti hXO (by simpa [withGridIndex_numPids_zero] using hG) m j
        (by simpa [withGridIndex_pids_zero, withGridIndex_numPids_zero, hrec] using hcs0)
      simpa [withGridIndex_pids_zero, withGridIndex_numPids_zero, hrec, BlockState.readMemValue] using h
    refine ⟨⟨_, hCell⟩, fun s' F' hL' hMemX => ?_⟩
    obtain ⟨Fi', hExi', _, hHiti'⟩ :=
      relu_strided_gridStride_step X O ib ob is os s0 nt tpc ts hos hnn (s'.withGridIndex i)
    have hObs' := ordinary_observe_active fp hDisj (hExec s') hL' i hin hExi'
    have hCell' : F'.mem O (stridedOffset ob os c) =
        MemCell.of .fp32 (FloatDType.fp32.ofReal (FloatDType.fp32.storeValue
          (fp32ReluPayload (s'.readMemValue .fp32 X (stridedOffset ib is c))))) := by
      rw [hObs']
      have h := hHiti' hXO (by simpa [withGridIndex_numPids_zero] using hG) m j
        (by simpa [withGridIndex_pids_zero, withGridIndex_numPids_zero, hrec] using hcs0)
      simpa [withGridIndex_pids_zero, withGridIndex_numPids_zero, hrec, BlockState.readMemValue] using h
    rw [hCell', hCell, BlockState.readMemValue_congr .fp32 hMemX]

/-! ### Row 8: `sin_kernel` -/

private theorem sin_kernel_step (X O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.SinKernel.sourceKernel X O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realSin (s.readMemValue .real X (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.SinKernel.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, Tile.uop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 8 (`sin_kernel`): explicit per-program write frames over a 1D grid. -/
noncomputable def sin_kernel_frames (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.SinKernel.sourceKernel X O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := sin_kernel_step X O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 8 (`sin_kernel`): distinct programs in the 1D grid have disjoint write footprints. -/
theorem sin_kernel_writes_disjoint (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (sin_kernel_frames X O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 8 (`sin_kernel`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map. -/
theorem sin_kernel_structural (X O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.SinKernel.sourceKernel X O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → F'.mem O o = F.mem O o) :=
  block1D_unary_structural_of_exec WithBot.realSin (sin_kernel_step X O n B) s

/-- Row 8 (`sin_kernel`): specialization to `originalKernel n` on its ceiling launch grid. -/
theorem sin_kernel_original_structural (n : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.SinKernel.gridCount n)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.SinKernel.gridCount n)) s F →
      ∀ (r : RegionName) o, (r ≠ "output_ptr" ∨ n ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.SinKernel.gridCount n)) s F →
      ∀ o, o < n →
        (∃ v : ℝ, F.mem "output_ptr" o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.SinKernel.originalKernel n).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.SinKernel.gridCount n)) s' F' →
          s'.mem "x_ptr" o = s.mem "x_ptr" o → F'.mem "output_ptr" o = F.mem "output_ptr" o) := by
  have hcov : n ≤ VeriTile.Bench.Repairs.SinKernel.gridCount n *
      VeriTile.Bench.Repairs.SinKernel.blockSize :=
    ceiling_grid_covers n 1024 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := sin_kernel_structural "x_ptr" "output_ptr" n
    VeriTile.Bench.Repairs.SinKernel.blockSize
    (VeriTile.Bench.Repairs.SinKernel.gridCount n) s
  exact ⟨hEx, fun F hL r o hout => hFr F hL r o (hout.imp id Or.inl),
    fun F hL o ho => hAct F hL o ho (Nat.lt_of_lt_of_le ho hcov)⟩

/-! ### Row 9: `sin_computation` -/

private theorem sin_computation_step (X O : RegionName) (n B : Nat) (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel X O n B).toAlgKernel s = some F ∧
      (∀ r o, ¬ block1DFootprint O n B (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ j : Fin B, s.pids 0 * B + j.val < n →
        F.mem O (s.pids 0 * B + j.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realSin (s.readMemValue .real X (s.pids 0 * B + j.val))))) := by
  simp only [VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop, Tile.uop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun j hjn => ?_⟩
  · exact (block1D_foldl_preserve O n B (s.pids 0) _ r o hnot _).trans rfl
  · rw [block1D_foldl_hit O n B (s.pids 0) _ j hjn]
    simp [hjn]

/-- Row 9 (`sin_computation`): explicit per-program write frames over a 1D grid. -/
noncomputable def sin_computation_frames (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s :=
  mkGridFrames (fun i => block1DFootprint O n B (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := sin_computation_step X O n B (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 9 (`sin_computation`): distinct programs in the 1D grid have disjoint write footprints. -/
theorem sin_computation_writes_disjoint (X O : RegionName) (n B G : Nat) (s : BlockState) :
    Kernel.GridWritesDisjoint (sin_computation_frames X O n B G s) :=
  block1DFootprint_disjoint O n B

/-- Row 9 (`sin_computation`): structural ordinary-grid launch, write frame, active coverage,
and opaque read-footprint-tied index map. -/
theorem sin_computation_structural (X O : RegionName) (n B G : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ r o, (r ≠ O ∨ n ≤ o ∨ G * B ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel X O n B).toAlgKernel
      (grid1D G) s F →
      ∀ o, o < n → o < G * B →
        (∃ v : ℝ, F.mem O o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.SinComputation.Contiguous.sourceKernel X O n B).toAlgKernel
          (grid1D G) s' F' →
          s'.mem X o = s.mem X o → F'.mem O o = F.mem O o) :=
  block1D_unary_structural_of_exec WithBot.realSin (sin_computation_step X O n B) s

/-- Row 9 (`sin_computation`): specialization to `originalKernel n` on its ceiling launch grid. -/
theorem sin_computation_original_structural (n : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.SinComputation.Contiguous.gridCount n)) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.SinComputation.Contiguous.gridCount n)) s F →
      ∀ (r : RegionName) o, (r ≠ "out_ptr" ∨ n ≤ o) → F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.originalKernel n).toAlgKernel
      (grid1D (VeriTile.Bench.Repairs.SinComputation.Contiguous.gridCount n)) s F →
      ∀ o, o < n →
        (∃ v : ℝ, F.mem "out_ptr" o = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.SinComputation.Contiguous.originalKernel n).toAlgKernel
          (grid1D (VeriTile.Bench.Repairs.SinComputation.Contiguous.gridCount n)) s' F' →
          s'.mem "in_ptr0" o = s.mem "in_ptr0" o → F'.mem "out_ptr" o = F.mem "out_ptr" o) := by
  have hcov : n ≤ VeriTile.Bench.Repairs.SinComputation.Contiguous.gridCount n *
      VeriTile.Bench.Repairs.SinComputation.Contiguous.blockSize :=
    ceiling_grid_covers n 4 (by decide)
  obtain ⟨hEx, hFr, hAct⟩ := sin_computation_structural "in_ptr0" "out_ptr" n
    VeriTile.Bench.Repairs.SinComputation.Contiguous.blockSize
    (VeriTile.Bench.Repairs.SinComputation.Contiguous.gridCount n) s
  exact ⟨hEx, fun F hL r o hout => hFr F hL r o (hout.imp id Or.inl),
    fun F hL o ho => hAct F hL o ho (Nat.lt_of_lt_of_le ho hcov)⟩

/-! ### Row 10: `square_matrix` -/

/-- Active write footprint of one row program in `square_matrix`. -/
def rowStridedFootprint (O : RegionName) (cols B outStride row : Nat) : WriteFootprint :=
  fun a => a.1 = O ∧ ∃ col : Fin B, col.val < cols ∧ a.2 = row * outStride + col.val

private theorem rowStridedFootprint_disjoint {rows : Nat} (O : RegionName)
    (cols B outStride : Nat) (hStride : min cols B ≤ outStride) :
    ∀ i₁ i₂ : GridIndex (grid1D rows), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (rowStridedFootprint O cols B outStride (pid0 i₁).val)
        (rowStridedFootprint O cols B outStride (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, c₁, hlt₁, h₁⟩ ⟨_, c₂, hlt₂, h₂⟩
  have hc₁ : c₁.val < outStride := Nat.lt_of_lt_of_le (Nat.lt_min.2 ⟨hlt₁, c₁.isLt⟩) hStride
  have hc₂ : c₂.val < outStride := Nat.lt_of_lt_of_le (Nat.lt_min.2 ⟨hlt₂, c₂.isLt⟩) hStride
  have hS : 0 < outStride := Nat.lt_of_le_of_lt (Nat.zero_le _) hc₁
  have heq : (pid0 i₁).val * outStride + c₁.val = (pid0 i₂).val * outStride + c₂.val :=
    h₁.symm.trans h₂
  have hdiv := congrArg (· / outStride) heq
  dsimp only at hdiv
  rw [Nat.mul_comm _ outStride, Nat.mul_comm _ outStride, Nat.mul_add_div hS, Nat.mul_add_div hS,
    Nat.div_eq_of_lt hc₁, Nat.div_eq_of_lt hc₂, Nat.add_zero, Nat.add_zero] at hdiv
  exact hne (pid0_injective (Fin.ext hdiv))

private theorem square_matrix_step (cols B inStride outStride : Nat) (O X : RegionName)
    (s : BlockState) :
    ∃ F, exec (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
      cols B inStride outStride O X).toAlgKernel s = some F ∧
      (∀ r o, ¬ rowStridedFootprint O cols B outStride (s.pids 0) (r, o) → F.mem r o = s.mem r o) ∧
      (∀ col : Fin B, col.val < cols →
        F.mem O (s.pids 0 * outStride + col.val) =
          MemCell.real (WithBot.unbotD 0
            (WithBot.realMul
              (s.readMemValue .real X (s.pids 0 * inStride + col.val))
              (s.readMemValue .real X (s.pids 0 * inStride + col.val))))) := by
  simp only [VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  simp [exec, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop,
    NumericDType.mul, ComparableDType.lt,
    Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec,
    BlockState.writeMemTyped]
  refine ⟨fun r o hnot => ?_, fun col hcol => ?_⟩
  · apply (foldl_writeMem_preserve (TileShape.allIndices [B]) _ O _ _ r o ?_ _).trans rfl
    intro i _ hP ⟨hr, ho⟩
    exact hnot ⟨hr, i.1, hP, ho⟩
  · rw [foldl_writeMem_hit (TileShape.allIndices [B])
      (fun i : TileIndex [B] => i.1.val < cols)
      O (fun i => s.pids 0 * outStride + i.1.val) _ (col, PUnit.unit)
      (TileShape.mem_allIndices _ _) hcol (TileShape.allIndices_nodup _)
      (fun i _ _ heq => by simp only at heq; exact Prod.ext (Fin.ext (by change i.1.val = col.val; omega)) rfl)]
    simp [hcol]

/-- Row 10 (`square_matrix`): explicit per-program write frames over a row-indexed 1D grid. -/
noncomputable def square_matrix_frames (rows cols B inStride outStride : Nat)
    (O X : RegionName) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
        cols B inStride outStride O X).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => rowStridedFootprint O cols B outStride (pid0 i).val) fun i => by
    obtain ⟨F, hEx, hPres, _⟩ :=
      square_matrix_step cols B inStride outStride O X (s.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 10 (`square_matrix`): distinct row programs have disjoint write footprints whenever
`min cols B ≤ outStride`. -/
theorem square_matrix_writes_disjoint (rows cols B inStride outStride : Nat)
    (O X : RegionName) (hStride : min cols B ≤ outStride) (s : BlockState) :
    Kernel.GridWritesDisjoint (square_matrix_frames rows cols B inStride outStride O X s) :=
  rowStridedFootprint_disjoint O cols B outStride hStride

/-- Row 10 (`square_matrix`): structural ordinary-grid launch, row-strided write frame,
active coverage, and opaque read-footprint-tied index map mapping
`(X, row * inStride + col)` to `(O, row * outStride + col)`. -/
theorem square_matrix_structural (rows cols B inStride outStride : Nat)
    (O X : RegionName) (hStride : min cols B ≤ outStride) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
        cols B inStride outStride O X).toAlgKernel
      (grid1D rows) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
        cols B inStride outStride O X).toAlgKernel
      (grid1D rows) s F →
      ∀ r o, (r ≠ O ∨ ∀ row col, row < rows → col < cols → col < B → o ≠ row * outStride + col) →
        F.mem r o = s.mem r o) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
        cols B inStride outStride O X).toAlgKernel
      (grid1D rows) s F →
      ∀ row col, row < rows → col < cols → col < B →
        (∃ v : ℝ, F.mem O (row * outStride + col) = MemCell.real v) ∧
        ∀ s' F', Kernel.GridLaunchedOrdinary
          (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
            cols B inStride outStride O X).toAlgKernel
          (grid1D rows) s' F' →
          s'.mem X (row * inStride + col) = s.mem X (row * inStride + col) →
          F'.mem O (row * outStride + col) = F.mem O (row * outStride + col)) := by
  let k := (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel
    cols B inStride outStride O X).toAlgKernel
  let fp (i : GridIndex (grid1D rows)) := rowStridedFootprint O cols B outStride (pid0 i).val
  have hExec (st : BlockState) : ∀ i : GridIndex (grid1D rows),
      ∃ F', exec k (st.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = st.mem r o := by
    intro i
    obtain ⟨F', hEx, hPres, _⟩ :=
      square_matrix_step cols B inStride outStride O X (st.withGridIndex i)
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F', hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩
  have hDisj := rowStridedFootprint_disjoint (rows := rows) O cols B outStride hStride
  refine ⟨⟨_, ⟨⟨mkGridFrames fp (hExec s), hDisj, rfl⟩⟩⟩, ?_, ?_⟩
  · intro F hL r o hout
    apply ordinary_frame_outside fp (hExec s) hL
    intro i ⟨hr, c, hlt, ho⟩
    rcases hout with hne | hall
    · exact hne hr
    · exact hall (pid0 i).val c.val (pid0 i).isLt hlt c.isLt ho
  · intro F hL row col hrow hcol hcolB
    let i : GridIndex (grid1D rows) := mkGrid1D ⟨row, hrow⟩
    let c : Fin B := ⟨col, hcolB⟩
    have hin : fp i (O, row * outStride + col) := ⟨rfl, c, hcol, rfl⟩
    obtain ⟨Fi, hExi, _, hHiti⟩ :=
      square_matrix_step cols B inStride outStride O X (s.withGridIndex i)
    have hObs := ordinary_observe_active fp hDisj (hExec s) hL i hin hExi
    have hCell : F.mem O (row * outStride + col) =
        MemCell.real (WithBot.unbotD 0
          (WithBot.realMul
            (s.readMemValue .real X (row * inStride + col))
            (s.readMemValue .real X (row * inStride + col)))) := by
      rw [hObs]
      have h := hHiti c hcol
      simpa [i, c, withGridIndex_pids_zero, pid0_mkGrid1D, BlockState.readMemValue] using h
    refine ⟨⟨_, hCell⟩, fun s' F' hL' hMemX => ?_⟩
    obtain ⟨Fi', hExi', _, hHiti'⟩ :=
      square_matrix_step cols B inStride outStride O X (s'.withGridIndex i)
    have hObs' := ordinary_observe_active fp hDisj (hExec s') hL' i hin hExi'
    have hCell' : F'.mem O (row * outStride + col) =
        MemCell.real (WithBot.unbotD 0
          (WithBot.realMul
            (s'.readMemValue .real X (row * inStride + col))
            (s'.readMemValue .real X (row * inStride + col)))) := by
      rw [hObs']
      have h := hHiti' c hcol
      simpa [i, c, withGridIndex_pids_zero, pid0_mkGrid1D, BlockState.readMemValue] using h
    rw [hCell', hCell, BlockState.readMemValue_congr .real hMemX]

end Helpers

/-! ## Concrete Structural Witnesses

Concrete parameter instantiations verifying launch existence, active output coverage
with exact input-index locality, and untouched exterior cell preservation. -/

section ConcreteWitnesses

/-- Concrete witness for `add_example` (`n = 5`, `B = 4`, `G = 2`): active cell `4`
is written from `("x", 4)` and `("y", 4)`, while tail cell `("out", 5)` and foreign
region `("other", 0)` remain untouched. -/
theorem witness_add_example (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.originalKernel 5).toAlgKernel
      (grid1D 2) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddExample.Contiguous.originalKernel 5).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out" 4 = MemCell.real v) ∧
      F.mem "out" 5 = s.mem "out" 5 ∧
      F.mem "other" 0 = s.mem "other" 0 := by
  obtain ⟨hEx, hFr, hAct⟩ := add_example_original_structural 5 s
  exact ⟨hEx, fun F hL =>
    ⟨(hAct F hL 4 (by decide)).1,
      hFr F hL "out" 5 (Or.inr (by decide)),
      hFr F hL "other" 0 (Or.inl (by decide))⟩⟩

/-- Concrete witness for `add_value` (`n = 5`, `B = 4`, `G = 2`): active cell `3`
is written, tail cell `5` and foreign region `"aux"` are untouched. -/
theorem witness_add_value (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel "x" "out" 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.AddValue.Contiguous.sourceKernel "x" "out" 5 4).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out" 3 = MemCell.real v) ∧
      F.mem "out" 5 = s.mem "out" 5 ∧
      F.mem "aux" 3 = s.mem "aux" 3 := by
  obtain ⟨hEx, hFr, hAct⟩ := add_value_structural "x" "out" 5 4 2 s
  exact ⟨hEx, fun F hL =>
    ⟨(hAct F hL 3 (by decide) (by decide)).1,
      hFr F hL "out" 5 (Or.inr (Or.inl (by decide))),
      hFr F hL "aux" 3 (Or.inl (by decide))⟩⟩

/-- Concrete witness for `vector_addition` (`n = 5`, `B = 4`, `G = 2`). -/
theorem witness_vector_addition (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel "x" "y" "out" 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAddition.Contiguous.add_kernel "x" "y" "out" 5 4).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out" 4 = MemCell.real v) ∧
      F.mem "out" 6 = s.mem "out" 6 := by
  obtain ⟨hEx, hFr, hAct⟩ := vector_addition_structural "x" "y" "out" 5 4 2 s
  exact ⟨hEx, fun F hL =>
    ⟨(hAct F hL 4 (by decide) (by decide)).1,
      hFr F hL "out" 6 (Or.inr (Or.inl (by decide)))⟩⟩

/-- Concrete witness for `vector_addition_custom` (`n = 5`, `B = 4`, `G = 2`). -/
theorem witness_vector_addition_custom (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel "x" "y" "out" 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.add_kernel "x" "y" "out" 5 4).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out" 4 = MemCell.real v) ∧
      F.mem "out" 5 = s.mem "out" 5 := by
  obtain ⟨hEx, hFr, hAct⟩ := vector_addition_custom_structural "x" "y" "out" 5 4 2 s
  exact ⟨hEx, fun F hL =>
    ⟨(hAct F hL 4 (by decide) (by decide)).1,
      hFr F hL "out" 5 (Or.inr (Or.inl (by decide)))⟩⟩

/-- Concrete witness for `triton_mul2` (out-of-place and in-place, `n = 5`, `B = 4`, `G = 2`). -/
theorem witness_triton_mul2 (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.sourceKernel "x" "out" 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel "buf" 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.TritonMul2.inplaceSourceKernel "buf" 5 4).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "buf" 4 = MemCell.real v) ∧
      F.mem "buf" 5 = s.mem "buf" 5 ∧
      F.mem "other" 4 = s.mem "other" 4) := by
  obtain ⟨hEx1, _, _⟩ := triton_mul2_structural "x" "out" 5 4 2 s
  obtain ⟨hEx2, hFr2, hAct2⟩ := triton_mul2_inplace_structural "buf" 5 4 2 s
  exact ⟨hEx1, hEx2, fun F hL =>
    ⟨(hAct2 F hL 4 (by decide) (by decide)).1,
      hFr2 F hL "buf" 5 (Or.inr (Or.inl (by decide))),
      hFr2 F hL "other" 4 (Or.inl (by decide))⟩⟩

/-- Concrete witness for `relu_triton_kernel` with scaled cell view `(ib=2, ob=10, eb=3, N=5, B=4, G=2)`:
active index `k = 4` maps `("x", 14)` to `("out", 22)`, while unaligned cell `("out", 11)`
and tail cell `("out", 25)` stay untouched. -/
theorem witness_relu_triton_kernel (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel "x" "out" 2 10 3 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluTritonKernel.sourceKernel "x" "out" 2 10 3 5 4).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out" 22 = MemCell.real v) ∧
      F.mem "out" 11 = s.mem "out" 11 ∧
      F.mem "out" 25 = s.mem "out" 25 := by
  obtain ⟨hEx, hFr, hAct⟩ := relu_triton_kernel_structural "x" "out" 2 10 3 5 4 2 (by decide) s
  refine ⟨hEx, fun F hL => ⟨?_, ?_, ?_⟩⟩
  · simpa using (hAct F hL 4 (by decide) (by decide)).1
  · exact hFr F hL "out" 11 (Or.inr fun k _ _ => by omega)
  · exact hFr F hL "out" 25 (Or.inr fun k hkN _ => by omega)

/-- Concrete witness for `relu_strided_buffer` (both monolithic and grid-stride branches)
with negative output stride `os = -2`, base `ob = 20`, `s0 = 5`, `ts = 2`, `G = 2`, `tpc = 2`:
logical index `c = 4` writes to offset `12`, while untouched odd offset `13` and tail offset `10`
remain preserved. -/
theorem witness_relu_strided_buffer (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        "in" "out" 10 20 2 (-2) 5 5 2 2 Bool.true).toAlgKernel
      (grid1D 3) s F)) ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        "in" "out" 10 20 2 (-2) 5 5 2 2 Bool.false).toAlgKernel
      (grid1D 2) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.ReluStridedBuffer.originalKernel
        "in" "out" 10 20 2 (-2) 5 5 2 2 Bool.false).toAlgKernel
      (grid1D 2) s F →
      (∃ v : TileCarrier .fp32, F.mem "out" 12 = MemCell.of .fp32 v) ∧
      F.mem "out" 13 = s.mem "out" 13 ∧
      F.mem "out" 10 = s.mem "out" 10) := by
  have hnn : ∀ c : Nat, c < 5 → 0 ≤ (20 : Int) + (c : Int) * (-2) := by intro c hc; omega
  obtain ⟨hEx1, _, _⟩ :=
    relu_strided_buffer_oneTile_structural "in" "out" 10 20 2 (-2) 5 5 2 2 3 (by decide) hnn s
  obtain ⟨hEx2, hFr2, hAct2⟩ :=
    relu_strided_buffer_gridStride_structural "in" "out" 10 20 2 (-2) 5 5 2 2 2
      (by decide) (by decide) hnn s
  refine ⟨hEx1, hEx2, fun F hL => ⟨?_, ?_, ?_⟩⟩
  · simpa [stridedOffset] using (hAct2 F hL 4 (by decide) (by decide)).1
  · exact hFr2 F hL "out" 13 (Or.inr fun c hc _ => by simp [stridedOffset]; omega)
  · exact hFr2 F hL "out" 10 (Or.inr fun c hc _ => by simp [stridedOffset]; omega)

/-- Concrete witness for `sin_kernel` and `sin_computation` (`n = 5`, `B = 4`, `G = 2`). -/
theorem witness_sin_kernels (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinKernel.sourceKernel "x" "out" 5 4).toAlgKernel
      (grid1D 2) s F)) ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.originalKernel 5).toAlgKernel
      (grid1D 2) s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SinComputation.Contiguous.originalKernel 5).toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out_ptr" 4 = MemCell.real v) ∧
      F.mem "out_ptr" 5 = s.mem "out_ptr" 5) := by
  obtain ⟨hEx1, _, _⟩ := sin_kernel_structural "x" "out" 5 4 2 s
  obtain ⟨hEx2, hFr2, hAct2⟩ := sin_computation_original_structural 5 s
  exact ⟨hEx1, hEx2, fun F hL =>
    ⟨(hAct2 F hL 4 (by decide)).1,
      hFr2 F hL "out_ptr" 5 (Or.inr (by decide))⟩⟩

/-- Concrete witness for `square_matrix` (`rows = 2`, `cols = 3`, `B = 4`, `inStride = 5`, `outStride = 4`):
row 1 col 2 writes to offset `6`, while row-0 padding cell `3` and out-of-range row-2 cell `8`
stay untouched. -/
theorem witness_square_matrix (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel 3 4 5 4 "out" "x").toAlgKernel
      (grid1D 2) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.SquareMatrix.fp32Kernel 3 4 5 4 "out" "x").toAlgKernel
      (grid1D 2) s F →
      (∃ v : ℝ, F.mem "out" 6 = MemCell.real v) ∧
      F.mem "out" 3 = s.mem "out" 3 ∧
      F.mem "out" 8 = s.mem "out" 8 := by
  obtain ⟨hEx, hFr, hAct⟩ := square_matrix_structural 2 3 4 5 4 "out" "x" (by decide) s
  refine ⟨hEx, fun F hL => ⟨?_, ?_, ?_⟩⟩
  · simpa using (hAct F hL 1 2 (by decide) (by decide) (by decide)).1
  · exact hFr F hL "out" 3 (Or.inr fun row col hr hc _ => by omega)
  · exact hFr F hL "out" 8 (Or.inr fun row col hr hc _ => by omega)

end ConcreteWitnesses

/-! ## Axiom and Trust-Assumption Audits -/

#axiomsClean add_example_writes_disjoint
#axiomsClean add_example_structural
#axiomsClean add_example_original_structural
#axiomsClean add_value_writes_disjoint
#axiomsClean add_value_structural
#axiomsClean add_value_original_structural
#axiomsClean vector_addition_writes_disjoint
#axiomsClean vector_addition_structural
#axiomsClean vector_addition_original_structural
#axiomsClean vector_addition_custom_writes_disjoint
#axiomsClean vector_addition_custom_structural
#axiomsClean vector_addition_custom_original_structural
#axiomsClean triton_mul2_writes_disjoint
#axiomsClean triton_mul2_structural
#axiomsClean triton_mul2_inplace_writes_disjoint
#axiomsClean triton_mul2_inplace_structural
#axiomsClean relu_triton_kernel_writes_disjoint
#axiomsClean relu_triton_kernel_structural
#axiomsClean relu_triton_kernel_original_structural
#axiomsClean relu_strided_buffer_oneTile_writes_disjoint
#axiomsClean relu_strided_buffer_oneTile_structural
#axiomsClean relu_strided_buffer_gridStride_writes_disjoint
#axiomsClean relu_strided_buffer_gridStride_structural
#axiomsClean sin_kernel_writes_disjoint
#axiomsClean sin_kernel_structural
#axiomsClean sin_kernel_original_structural
#axiomsClean sin_computation_writes_disjoint
#axiomsClean sin_computation_structural
#axiomsClean sin_computation_original_structural
#axiomsClean square_matrix_writes_disjoint
#axiomsClean square_matrix_structural
#axiomsClean witness_add_example
#axiomsClean witness_add_value
#axiomsClean witness_vector_addition
#axiomsClean witness_vector_addition_custom
#axiomsClean witness_triton_mul2
#axiomsClean witness_relu_triton_kernel
#axiomsClean witness_relu_strided_buffer
#axiomsClean witness_sin_kernels
#axiomsClean witness_square_matrix

/--
info: Trust assumptions used by add_example_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions add_example_writes_disjoint

/--
info: Trust assumptions used by add_example_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions add_example_structural

/--
info: Trust assumptions used by add_example_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions add_example_original_structural

/--
info: Trust assumptions used by add_value_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions add_value_writes_disjoint

/--
info: Trust assumptions used by add_value_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions add_value_structural

/--
info: Trust assumptions used by add_value_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions add_value_original_structural

/--
info: Trust assumptions used by vector_addition_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions vector_addition_writes_disjoint

/--
info: Trust assumptions used by vector_addition_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions vector_addition_structural

/--
info: Trust assumptions used by vector_addition_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions vector_addition_original_structural

/--
info: Trust assumptions used by vector_addition_custom_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions vector_addition_custom_writes_disjoint

/--
info: Trust assumptions used by vector_addition_custom_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions vector_addition_custom_structural

/--
info: Trust assumptions used by vector_addition_custom_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions vector_addition_custom_original_structural

/--
info: Trust assumptions used by triton_mul2_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_mul2_writes_disjoint

/--
info: Trust assumptions used by triton_mul2_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_mul2_structural

/--
info: Trust assumptions used by triton_mul2_inplace_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_mul2_inplace_writes_disjoint

/--
info: Trust assumptions used by triton_mul2_inplace_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_mul2_inplace_structural

/--
info: Trust assumptions used by relu_triton_kernel_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_triton_kernel_writes_disjoint

/--
info: Trust assumptions used by relu_triton_kernel_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_triton_kernel_structural

/--
info: Trust assumptions used by relu_triton_kernel_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_triton_kernel_original_structural

/--
info: Trust assumptions used by relu_strided_buffer_oneTile_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_strided_buffer_oneTile_writes_disjoint

/--
info: Trust assumptions used by relu_strided_buffer_oneTile_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_strided_buffer_oneTile_structural

/--
info: Trust assumptions used by relu_strided_buffer_gridStride_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_strided_buffer_gridStride_writes_disjoint

/--
info: Trust assumptions used by relu_strided_buffer_gridStride_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions relu_strided_buffer_gridStride_structural

/--
info: Trust assumptions used by sin_kernel_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions sin_kernel_writes_disjoint

/--
info: Trust assumptions used by sin_kernel_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions sin_kernel_structural

/--
info: Trust assumptions used by sin_kernel_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions sin_kernel_original_structural

/--
info: Trust assumptions used by sin_computation_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions sin_computation_writes_disjoint

/--
info: Trust assumptions used by sin_computation_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions sin_computation_structural

/--
info: Trust assumptions used by sin_computation_original_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions sin_computation_original_structural

/--
info: Trust assumptions used by square_matrix_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions square_matrix_writes_disjoint

/--
info: Trust assumptions used by square_matrix_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions square_matrix_structural

/--
info: Trust assumptions used by witness_add_example:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_add_example

/--
info: Trust assumptions used by witness_add_value:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_add_value

/--
info: Trust assumptions used by witness_vector_addition:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_vector_addition

/--
info: Trust assumptions used by witness_vector_addition_custom:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_vector_addition_custom

/--
info: Trust assumptions used by witness_triton_mul2:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_triton_mul2

/--
info: Trust assumptions used by witness_relu_triton_kernel:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_relu_triton_kernel

/--
info: Trust assumptions used by witness_relu_strided_buffer:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_relu_strided_buffer

/--
info: Trust assumptions used by witness_sin_kernels:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_sin_kernels

/--
info: Trust assumptions used by witness_square_matrix:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_square_matrix

end VeriTile.Bench.Equiv.Examples.StructuralElemwise1
