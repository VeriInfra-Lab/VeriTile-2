import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics
import VeriTile.Triton.Semantics.ProgramRewrite
import bench.nanogpt.cross_entropy.Spec
import bench.nanogpt.cross_entropy.triton.Kernels

/-! Single-program Real-semantics execution and frame lemmas for the three
erased-dtype nanoGPT cross-entropy kernels (`#214`). -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy

open VeriTile VeriTile.Triton

noncomputable section

set_option maxRecDepth 24000
set_option maxHeartbeats 3000000

/-- Erased-dtype Real-semantics kernel for Stage 1 (per-row forward loss & active flag). -/
def rowFwdAlg (Logits Targets RowLoss Active : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) : AlgKernel :=
  (Source.cross_entropy_row_fwd_kernel Logits Targets RowLoss Active ignore_index V BLOCK_V).eraseDType.toAlgKernel

/-- Erased-dtype Real-semantics kernel for Stage 2 (looped tile mean reduction). -/
def meanAlg (RowLoss Active Out OutCount : RegionName)
    (N TILE CHUNKS : Nat) : AlgKernel :=
  (Source.cross_entropy_mean_kernel RowLoss Active Out OutCount (N : Int) TILE CHUNKS).eraseDType.toAlgKernel

/-- Erased-dtype Real-semantics kernel for backward logit gradients. -/
def bwdAlg (Logits Targets DLoss ActiveCount DLogits : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) : AlgKernel :=
  (Source.cross_entropy_bwd_kernel Logits Targets DLoss ActiveCount DLogits ignore_index V BLOCK_V).eraseDType.toAlgKernel

/-! ### Common helpers -/

private theorem intAddr_row_col (r V j : Nat) : Int.toNat ((r : Int) * V + j) = r * V + j := by
  omega

private theorem intAddr_row_zero (r V : Nat) : Int.toNat ((r : Int) * V) = r * V := by
  omega

private theorem intAddr_nat (r : Nat) : Int.toNat (r : Int) = r := by
  omega

private theorem liftSum {B : Nat} (g : Fin B → ℝ) (f : Fin B → WithBot ℝ)
    (h : ∀ j, f j = some (g j)) :
    ∑ j : Fin B, f j = some (∑ j : Fin B, g j) := by
  simp only [h, WithBot.sum_someTerm_eq_some]

private theorem sum_fin_pad {V B : Nat} (hVB : V ≤ B) (f : Nat → ℝ) :
    (∑ j : Fin B, if j.val < V then f j.val else 0) = ∑ c : Fin V, f c.val := by
  rw [Finset.sum_fin_eq_sum_range, Finset.sum_fin_eq_sum_range]
  calc
    (∑ k ∈ Finset.range B, if h : k < B then (if k < V then f k else 0) else 0)
        = ∑ k ∈ Finset.range B, if k < V then f k else 0 := by
          refine Finset.sum_congr rfl fun k hk => ?_
          simp [Finset.mem_range.mp hk]
    _ = ∑ k ∈ Finset.range V, if k < V then f k else 0 := by
          symm
          refine Finset.sum_subset (Finset.range_mono hVB) fun k _ hk => ?_
          have hnot : ¬ k < V := by simpa using hk
          simp [hnot]
    _ = ∑ k ∈ Finset.range V, if h : k < V then f k else 0 := by
          refine Finset.sum_congr rfl fun k hk => ?_
          simp [Finset.mem_range.mp hk]

private theorem sum_select_target {V B : Nat} (hVB : V ≤ B) (x : Nat → ℝ) (k : Fin V) :
    (∑ j : Fin B, if (j.val < V ∧ (j.val : Int) = (k.val : Int)) then x j.val else 0) = x k.val := by
  let kB : Fin B := ⟨k.val, Nat.lt_of_lt_of_le k.isLt hVB⟩
  rw [Finset.sum_eq_single kB]
  · simp [kB, k.isLt]
  · intro j _ hne
    have hval : j.val ≠ k.val := fun h => hne (Fin.ext h)
    have hint : (j.val : Int) ≠ (k.val : Int) := by omega
    simp [hint]
  · intro hnot
    exact False.elim (hnot (Finset.mem_univ kB))

private theorem sum_chunks_eq_fin {N TILE CHUNKS : Nat} (hcover : N ≤ CHUNKS * TILE) (f : Nat → ℝ) :
    (∑ j : Fin TILE, ∑ z ∈ Finset.range CHUNKS,
      if z * TILE + j.val < N then f (z * TILE + j.val) else 0) =
      ∑ i : Fin N, f i.val := by
  by_cases hT : TILE = 0
  · subst hT
    have hN : N = 0 := by omega
    subst hN
    simp
  · rw [Finset.sum_comm]
    have hflat :
        ∀ C, (∑ z ∈ Finset.range C, ∑ j : Fin TILE,
          if z * TILE + j.val < N then f (z * TILE + j.val) else 0) =
        ∑ k ∈ Finset.range (C * TILE), if k < N then f k else 0 := by
      intro C
      induction C with
      | zero => simp
      | succ c ih =>
        rw [Finset.sum_range_succ, ih, Nat.succ_mul, Finset.sum_range_add]
        congr 1
        rw [Finset.sum_fin_eq_sum_range]
        refine Finset.sum_congr rfl fun j hj => ?_
        simp only [Finset.mem_range.mp hj, ↓reduceDIte]
    rw [hflat CHUNKS, Finset.sum_fin_eq_sum_range]
    calc
      (∑ k ∈ Finset.range (CHUNKS * TILE), if k < N then f k else 0)
          = ∑ k ∈ Finset.range N, if k < N then f k else 0 := by
            symm
            refine Finset.sum_subset (Finset.range_mono hcover) fun k _ hk => ?_
            have hnot : ¬ k < N := by simpa using hk
            simp [hnot]
      _ = ∑ k ∈ Finset.range N, if h : k < N then f k else 0 := by
            refine Finset.sum_congr rfl fun k hk => ?_
            simp [Finset.mem_range.mp hk]

private theorem foldl_store_preserve {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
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

private theorem foldl_store_hit {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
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

private def lane {BLOCK V : Nat} (hV : V ≤ BLOCK) (c : Fin V) : TileIndex [BLOCK] :=
  (⟨c.val, Nat.lt_of_lt_of_le c.isLt hV⟩, PUnit.unit)

private theorem row_store_hit (V BLOCK : Nat) (hV : V ≤ BLOCK) (r : RegionName) (row : Nat)
    (v : TileIndex [BLOCK] → ℝ) (c : Fin V) (s : BlockState) :
    ((TileShape.allIndices [BLOCK]).foldl
        (fun acc i => if (i.1 : Nat) < V then acc.writeMem r (row * V + i.1) (v i) else acc) s).mem
        r (row * V + c.val) = MemCell.real (v (lane hV c)) :=
  foldl_store_hit _ (fun i : TileIndex [BLOCK] => (i.1 : Nat) < V) r (fun i => row * V + i.1) v
    (lane hV c) (TileShape.mem_allIndices _ _) c.isLt (TileShape.allIndices_nodup _)
    (fun i _ _ h => Prod.ext (Fin.ext (by simpa [lane] using h)) rfl) s

private theorem row_store_preserve (V BLOCK : Nat) (r : RegionName) (row : Nat)
    (v : TileIndex [BLOCK] → ℝ) (r' : RegionName) (o : Nat)
    (h : r' ≠ r ∨ ∀ j : Fin V, o ≠ row * V + j.val) (s : BlockState) :
    ((TileShape.allIndices [BLOCK]).foldl
        (fun acc i => if (i.1 : Nat) < V then acc.writeMem r (row * V + i.1) (v i) else acc) s).mem
        r' o = s.mem r' o :=
  foldl_store_preserve _ _ r _ v r' o (fun i _ hP ⟨hr, ho⟩ =>
    h.elim (· hr) (fun hj => hj ⟨i.1, hP⟩ ho)) s

private theorem row_store_preserve_block (V BLOCK : Nat) (r : RegionName) (row : Nat)
    (v : TileIndex [BLOCK] → ℝ) (r' : RegionName) (o : Nat)
    (h : r' ≠ r ∨ ∀ j : Fin BLOCK, o ≠ row * V + j.val) (s : BlockState) :
    ((TileShape.allIndices [BLOCK]).foldl
        (fun acc i => if (i.1 : Nat) < V then acc.writeMem r (row * V + i.1) (v i) else acc) s).mem
        r' o = s.mem r' o :=
  foldl_store_preserve _ _ r _ v r' o (fun i _ _ ⟨hr, ho⟩ =>
    h.elim (· hr) (fun hj => hj i.1 ho)) s

private theorem sup'_ite_some {B V : Nat} (hB : 0 < B) (h : (Finset.univ : Finset (Fin B)).Nonempty)
    (f : Fin B → ℝ) (g : ℝ) :
    (@Finset.sup' (WithBot ℝ) (Fin B) _ Finset.univ h fun j =>
      if j.val < V then (some (f j) : WithBot ℝ) else some g) =
      some (Finset.univ.sup' ⟨⟨0, hB⟩, Finset.mem_univ _⟩ fun j : Fin B => if j.val < V then f j else g) := by
  have h1 : @Finset.sup' (WithBot ℝ) (Fin B) _ Finset.univ h
      (fun j => if j.val < V then (some (f j) : WithBot ℝ) else some g) =
      @Finset.sup' (WithBot ℝ) (Fin B) _ Finset.univ ⟨⟨0, hB⟩, Finset.mem_univ _⟩
      (fun j => (some (if j.val < V then f j else g) : WithBot ℝ)) := by
    refine Finset.sup'_congr _ rfl fun j _ => ?_
    by_cases hlt : j.val < V <;> simp [hlt]
  rw [h1, WithBot.sup'_someTerm_eq_some]

local macro "openSource" : tactic => `(tactic| simp only [
  rowFwdAlg, meanAlg, bwdAlg,
  Source.cross_entropy_row_fwd_kernel, Source.cross_entropy_mean_kernel, Source.cross_entropy_bwd_kernel,
  ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody,
  ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
  ComputeOp.toAlgorithm?, ComputeKernel.eraseDType, Kernel.eraseDType,
  Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
  MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
  NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType,
  ComputeKernel.withScalarArguments, ScalarArgument.statement, ScalarArgument.integer,
  Except.bind, bind, List.map, List.append])

/-! ### Stage 1: Per-row forward kernel -/

private theorem sup'_lt_real {B : Nat} (V : Nat) {inst : Fintype (Fin B)}
    (hne : (@Finset.univ (Fin B) inst).Nonempty)
    (f : Fin B → ℝ) (c : ℝ) :
    (@Finset.sup' (TileCarrier .real) (Fin B) _ (@Finset.univ (Fin B) inst) hne fun j =>
      if j.val < V then (some (f j) : TileCarrier .real) else some c) =
      some ((@Finset.univ (Fin B) (Fin.fintype B)).sup'
        (by rw [Subsingleton.elim (Fin.fintype B) inst]; exact hne)
        fun j => if j.val < V then f j else c) := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  have hcongr : (@Finset.sup' (TileCarrier .real) (Fin B) _ Finset.univ hne fun j =>
      if j.val < V then (some (f j) : TileCarrier .real) else some c) =
      @Finset.sup' (WithBot ℝ) (Fin B) _ Finset.univ hne fun j =>
        (some (if j.val < V then f j else c) : WithBot ℝ) := by
    refine Finset.sup'_congr hne rfl fun j _ => ?_
    by_cases h : j.val < V <;> simp [h]
  rw [hcongr]
  exact WithBot.sup'_someTerm_eq_some Finset.univ hne _

private theorem sum_lt_exp_real {B : Nat} (V : Nat) {inst : Fintype (Fin B)}
    (f : Fin B → ℝ) (c m : ℝ) :
    (@Finset.sum (Fin B) (TileCarrier .real) _ (@Finset.univ (Fin B) inst) fun j =>
      @ite (TileCarrier .real) (j.val < V) _
        (WithBot.realExp (Option.map₂ (fun x1 x2 => x1 - x2)
          (@ite (TileCarrier .real) (j.val < V) _ (some (f j)) (some c))
          (some m)))
        (some 0)) =
      some (∑ j : Fin B, if j.val < V then Real.exp ((if j.val < V then f j else c) - m) else 0) := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  have hcongr : (@Finset.sum (Fin B) (TileCarrier .real) _ Finset.univ fun j =>
      @ite (TileCarrier .real) (j.val < V) _
        (WithBot.realExp (Option.map₂ (fun x1 x2 => x1 - x2)
          (@ite (TileCarrier .real) (j.val < V) _ (some (f j)) (some c))
          (some m)))
        (some 0)) =
      @Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ fun j =>
        (some (if j.val < V then Real.exp ((if j.val < V then f j else c) - m) else 0) : WithBot ℝ) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h : j.val < V <;> simp [h, WithBot.realExp]
  rw [hcongr]
  exact WithBot.sum_someTerm_eq_some Finset.univ _

private theorem sum_lt_eq_real {B : Nat} (V : Nat) (y : Int) {inst : Fintype (Fin B)}
    (f : Fin B → ℝ) (c : ℝ) :
    (@Finset.sum (Fin B) (TileCarrier .real) _ (@Finset.univ (Fin B) inst) fun j =>
      @ite (TileCarrier .real) (j.val < V ∧ (j.val : Int) = y) _
        (@ite (TileCarrier .real) (j.val < V) _ (some (f j)) (some c))
        (some 0)) =
      some (∑ j : Fin B, if j.val < V ∧ (j.val : Int) = y then (if j.val < V then f j else c) else 0) := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  have hcongr : (@Finset.sum (Fin B) (TileCarrier .real) _ Finset.univ fun j =>
      @ite (TileCarrier .real) (j.val < V ∧ (j.val : Int) = y) _
        (@ite (TileCarrier .real) (j.val < V) _ (some (f j)) (some c))
        (some 0)) =
      @Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ fun j =>
        (some (if j.val < V ∧ (j.val : Int) = y then (if j.val < V then f j else c) else 0) : WithBot ℝ) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h : j.val < V <;> by_cases he : (j.val : Int) = y <;> simp [h, he]
  rw [hcongr]
  exact WithBot.sum_someTerm_eq_some Finset.univ _

private theorem withBot_realExp_some (r : ℝ) :
    WithBot.realExp (some r) = (some (Real.exp r) : TileCarrier .real) := rfl

private theorem withBot_realLog_some (r : ℝ) :
    WithBot.realLog (some r) = (some (Real.log r) : TileCarrier .real) := rfl

private theorem unbotD_some (a x : ℝ) :
    WithBot.unbotD a (some x) = x := rfl

private theorem withBot_some_lt (a b : ℝ) :
    (@LT.lt (WithBot ℝ) WithBot.instLT (some a) (some b)) ↔ a < b :=
  WithBot.coe_lt_coe

theorem rowFwd_exec (Logits Targets RowLoss Active : RegionName)
    (hSep : RowLoss ≠ Active) (ignore_index : Int) {V BLOCK_V : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (s : BlockState)
    (hvalid : s.readMemValue .int Targets (s.pids 0) ≠ ignore_index →
      0 ≤ s.readMemValue .int Targets (s.pids 0) ∧ s.readMemValue .int Targets (s.pids 0) < V) :
    let row := s.pids 0
    let x : Row V := fun c => s.readMem Logits (row * V + c.val)
    let y : Int := s.readMemValue .int Targets row
    ∃ F, exec (rowFwdAlg Logits Targets RowLoss Active ignore_index V BLOCK_V) s = some F ∧
      F.mem RowLoss row = MemCell.real (maskedRowLoss ignore_index x y) ∧
      F.mem Active row = MemCell.real (if y ≠ ignore_index then 1 else 0) ∧
      ∀ r o, (r ≠ RowLoss ∨ o ≠ row) → (r ≠ Active ∨ o ≠ row) → F.mem r o = s.mem r o := by
  dsimp only
  have hB : 0 < BLOCK_V := Nat.lt_of_lt_of_le hV hVB
  let row := s.pids 0
  let x : Row V := fun c => s.readMem Logits (row * V + c.val)
  let y : Int := s.readMemValue .int Targets row
  have hsumE : ∀ (m : ℝ), (∑ j : Fin BLOCK_V,
      if j.val < V then Real.exp ((if j.val < V then s.readMem Logits (row * V + j.val)
        else s.readMem Logits (row * V)) - m) else 0) =
      sumExp (fun c : Fin V => x c - m) := by
    intro m
    have hcongr : (∑ j : Fin BLOCK_V,
        if j.val < V then Real.exp ((if j.val < V then s.readMem Logits (row * V + j.val)
          else s.readMem Logits (row * V)) - m) else 0) =
        ∑ j : Fin BLOCK_V, if j.val < V then Real.exp (s.readMem Logits (row * V + j.val) - m) else 0 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hlt : j.val < V <;> simp [hlt]
    rw [hcongr, sum_fin_pad hVB (fun c => Real.exp (s.readMem Logits (row * V + c) - m))]
    rfl
  openSource
  simp [exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, ComparableDType.lt,
    ComparableDType.eq, ComparableDType.ne, Option.bind, -Tile.scalar_eta,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    hB, intAddr_row_col, intAddr_row_zero,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num]
  refine ⟨?_, ?_, ?_⟩
  · -- RowLoss[row]
    simp only [BlockState.writeMem_mem, hSep, false_and, ↓reduceIte, true_and]
    congr 1
    by_cases hact : y = ignore_index
    · simp [hact, y, row, maskedRowLoss, targetIndex?]
    · have hact' : s.readMemValue .int Targets (s.pids 0) ≠ ignore_index := hact
      obtain ⟨hy0, hyV⟩ := hvalid hact
      have hy0' : 0 ≤ y := hy0
      have hyV' : y < V := hyV
      let k : Fin V := ⟨y.toNat, by omega⟩
      have hkInt : (k.val : Int) = y := Int.toNat_of_nonneg hy0'
      have hidx : targetIndex? V ignore_index y = some k := by
        simp [targetIndex?, hact, hy0', hyV', k]
      have hsumY : (∑ j : Fin BLOCK_V,
          if j.val < V ∧ (j.val : Int) = y then
            (if j.val < V then s.readMem Logits (row * V + j.val) else s.readMem Logits (row * V))
          else 0) = x k := by
        have hcongr : (∑ j : Fin BLOCK_V,
            if j.val < V ∧ (j.val : Int) = y then
              (if j.val < V then s.readMem Logits (row * V + j.val) else s.readMem Logits (row * V))
            else 0) =
            ∑ j : Fin BLOCK_V, if j.val < V ∧ (j.val : Int) = (k.val : Int) then
              s.readMem Logits (row * V + j.val) else 0 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          by_cases hlt : j.val < V <;> by_cases heq : (j.val : Int) = y <;> simp [hlt, heq, hkInt]
        rw [hcongr]
        exact sum_select_target hVB (fun c => s.readMem Logits (row * V + c)) k
      have hidx' : targetIndex? V ignore_index (s.readMemValue .int Targets (s.pids 0)) = some k := hidx
      simp only [hact', ↓reduceIte, maskedRowLoss, hidx', rowLoss]
      rw [sup'_lt_real V (f := fun j : Fin BLOCK_V => s.readMem Logits (s.pids 0 * V + j.val))
            (c := s.readMem Logits (s.pids 0 * V)),
          sum_lt_exp_real V (f := fun j : Fin BLOCK_V => s.readMem Logits (s.pids 0 * V + j.val))
            (c := s.readMem Logits (s.pids 0 * V)),
          sum_lt_eq_real V (s.readMemValue .int Targets (s.pids 0))
            (f := fun j : Fin BLOCK_V => s.readMem Logits (s.pids 0 * V + j.val))
            (c := s.readMem Logits (s.pids 0 * V))]
      simp only [withBot_realLog_some, Option.map₂_some_some, unbotD_some]
      generalize Finset.univ.sup' _ (fun j : Fin BLOCK_V =>
        if j.val < V then s.readMem Logits (s.pids 0 * V + j.val) else s.readMem Logits (s.pids 0 * V)) = m
      have hE : (∑ j : Fin BLOCK_V,
          if j.val < V then Real.exp ((if j.val < V then s.readMem Logits (s.pids 0 * V + j.val)
            else s.readMem Logits (s.pids 0 * V)) - m) else 0) = sumExp (fun c : Fin V => x c - m) := by
        simpa only [row] using hsumE m
      have hY : (∑ j : Fin BLOCK_V,
          if j.val < V ∧ (j.val : Int) = s.readMemValue .int Targets (s.pids 0) then
            (if j.val < V then s.readMem Logits (s.pids 0 * V + j.val) else s.readMem Logits (s.pids 0 * V))
          else 0) = x k := by
        simpa only [y, row] using hsumY
      erw [hE, hY]
      change logSumExp (fun c => x c - m) + m - x k = logSumExp x - x k
      rw [logSumExp_shift hV x m]
  · -- Active[row]
    simp only [BlockState.writeMem_mem, and_self, ↓reduceIte]
    congr 1
    by_cases hact : s.readMemValue .int Targets (s.pids 0) = ignore_index
    · simp [hact]
    · simp [hact]
  · -- Frame
    intro r o hRL hAct
    have h1 : ¬ (r = Active ∧ o = s.pids 0) := fun ⟨hr, ho⟩ => hAct.elim (· hr) (· ho)
    have h2 : ¬ (r = RowLoss ∧ o = s.pids 0) := fun ⟨hr, ho⟩ => hRL.elim (· hr) (· ho)
    simp [BlockState.writeMem_mem, h1, h2]

/-- Unconditional active-flag write of `rowFwdAlg`: regardless of whether the
target lies in `[0, V)`, `Active[row]` receives `1` iff `target ≠ ignore_index`. -/
theorem rowFwd_active_exec (Logits Targets RowLoss Active : RegionName)
    (ignore_index : Int) {V BLOCK_V : Nat} (hV : 0 < V) (hVB : V ≤ BLOCK_V)
    (s : BlockState) :
    let row := s.pids 0
    let y : Int := s.readMemValue .int Targets row
    ∃ F, exec (rowFwdAlg Logits Targets RowLoss Active ignore_index V BLOCK_V) s = some F ∧
      F.mem Active row = MemCell.real (if y ≠ ignore_index then 1 else 0) := by
  dsimp only
  have hB : 0 < BLOCK_V := Nat.lt_of_lt_of_le hV hVB
  openSource
  simp [exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, ComparableDType.lt,
    ComparableDType.eq, ComparableDType.ne, Option.bind, -Tile.scalar_eta,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    hB, intAddr_row_col, intAddr_row_zero,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num,
    BlockState.writeMem_mem]
  congr 1
  by_cases hact : s.readMemValue .int Targets (s.pids 0) = ignore_index
  · simp [hact]
  · simp [hact]

/-! ### Stage 2: Looped tile mean-reduction kernel -/

private def meanBody (RowLoss Active Out OutCount : RegionName) (N TILE CHUNKS : Nat) : List Stmt :=
  (meanAlg RowLoss Active Out OutCount N TILE CHUNKS).body

private def meanIter (RowLoss Active Out OutCount : RegionName) (N TILE : Nat) : List Stmt :=
  match (meanBody RowLoss Active Out OutCount N TILE 0)[3]? with
  | some (Stmt.forLoop _ _ stmts) => stmts
  | _ => []

private def meanReady (TILE : Nat) (s : BlockState) (lossAcc cntAcc : Fin TILE → ℝ) : Prop :=
  s.regs .nat [TILE] "lanes" = some (Tile.vec (fun i => i.val)) ∧
  s.regs .real [TILE] "loss_acc" = some (Tile.vec (fun i => some (lossAcc i))) ∧
  s.regs .real [TILE] "cnt_acc" = some (Tile.vec (fun i => some (cntAcc i)))

private theorem mean_head (RowLoss Active Out OutCount : RegionName) (N TILE CHUNKS : Nat)
    (s : BlockState) :
    ∃ q, stepStmts ((meanBody RowLoss Active Out OutCount N TILE CHUNKS).take 3) s = some q ∧
      q.mem = s.mem ∧ meanReady TILE q (fun _ => 0) (fun _ => 0) := by
  unfold meanBody
  openSource
  simp [List.take, stepStmts, stepStmt, evalOp.eq_def, Tile.vec, meanReady, BlockState.setReg,
    Option.bind, show (0.0 : ℝ) = 0 by norm_num]

private theorem mean_chunk (RowLoss Active Out OutCount : RegionName) (N TILE k : Nat)
    (s : BlockState) (lossAcc cntAcc : Fin TILE → ℝ)
    (h : meanReady TILE s lossAcc cntAcc) :
    ∃ u, stepStmts (meanIter RowLoss Active Out OutCount N TILE)
          (s.setReg "chunk" .nat [] (Tile.scalar k)) = some u ∧
      u.mem = s.mem ∧
      meanReady TILE u
        (fun j => lossAcc j + if k * TILE + j.val < N then s.readMem RowLoss (k * TILE + j.val) else 0)
        (fun j => cntAcc j + if k * TILE + j.val < N then s.readMem Active (k * TILE + j.val) else 0) := by
  obtain ⟨hl, hloss, hcnt⟩ := h
  unfold meanIter meanBody
  openSource
  simp [stepStmts, stepStmt, evalOp.eq_def, meanReady, hl, hloss, hcnt,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Tile.vec, Option.bind, BlockState.setReg, -Tile.scalar_eta]
  refine ⟨?_, ?_⟩
  all_goals
    funext j
    by_cases live : k * TILE + j.1.val < N
    · have hlive : (j.1.val : Int) + (k : Int) * (TILE : Int) < (N : Int) := by
        have := Int.ofNat_lt.mpr live; push_cast at this; linarith
      simp [live, hlive, Nat.add_comm j.1.val (k * TILE), BlockState.readMem]
    · have hlive : ¬ ((j.1.val : Int) + (k : Int) * (TILE : Int) < (N : Int)) := by
        intro h; apply live; have : ((k * TILE + j.1.val : Nat) : Int) < (N : Int) := by push_cast; linarith
        exact Int.ofNat_lt.mp this
      simp [live, hlive, show (0.0 : ℝ) = 0 by norm_num]

private def accChunk (s : BlockState) (reg : RegionName) (N TILE k : Nat) (j : Fin TILE) : ℝ :=
  ∑ z ∈ Finset.range k, if z * TILE + j.val < N then s.readMem reg (z * TILE + j.val) else 0

private theorem mean_loop (RowLoss Active Out OutCount : RegionName) (N TILE CHUNKS : Nat)
    (initial : BlockState) (k : Nat) (s : BlockState)
    (le : k ≤ CHUNKS) (hm : s.mem = initial.mem)
    (hr : meanReady TILE s (accChunk initial RowLoss N TILE k) (accChunk initial Active N TILE k)) :
    ∃ u, stepForLoopAux "chunk" k CHUNKS (meanIter RowLoss Active Out OutCount N TILE) s = some u ∧
      u.mem = initial.mem ∧
      meanReady TILE u (accChunk initial RowLoss N TILE CHUNKS) (accChunk initial Active N TILE CHUNKS) := by
  by_cases hend : k = CHUNKS
  · subst k
    exact ⟨s, stepForLoopAux.step_eq_self _, hm, hr⟩
  · have hlt : k < CHUNKS := by omega
    obtain ⟨q, hone, hq, rq⟩ := mean_chunk RowLoss Active Out OutCount N TILE k s _ _ hr
    have hrNext : meanReady TILE q (accChunk initial RowLoss N TILE (k + 1))
        (accChunk initial Active N TILE (k + 1)) := by
      have hL : accChunk initial RowLoss N TILE (k + 1) =
          fun j => accChunk initial RowLoss N TILE k j +
            if k * TILE + j.val < N then s.readMem RowLoss (k * TILE + j.val) else 0 := by
        funext j
        simp [accChunk, Finset.sum_range_succ, BlockState.readMem, hm]
      have hC : accChunk initial Active N TILE (k + 1) =
          fun j => accChunk initial Active N TILE k j +
            if k * TILE + j.val < N then s.readMem Active (k * TILE + j.val) else 0 := by
        funext j
        simp [accChunk, Finset.sum_range_succ, BlockState.readMem, hm]
      simpa only [hL, hC] using rq
    obtain ⟨u, hrest, hu, ru⟩ :=
      mean_loop RowLoss Active Out OutCount N TILE CHUNKS initial (k + 1) q (by omega) (hq.trans hm) hrNext
    refine ⟨u, ?_, hu, ru⟩
    rw [stepForLoopAux.step_lt hlt, hone]
    exact hrest
termination_by CHUNKS - k

theorem mean_exec (RowLoss Active Out OutCount : RegionName)
    (hSep : Out ≠ OutCount) {N TILE CHUNKS : Nat} (hcover : N ≤ CHUNKS * TILE)
    (s : BlockState) :
    ∃ F, exec (meanAlg RowLoss Active Out OutCount N TILE CHUNKS) s = some F ∧
      F.mem OutCount 0 = MemCell.real (∑ i : Fin N, s.readMem Active i.val) ∧
      F.mem Out 0 = MemCell.real ((∑ i : Fin N, s.readMem RowLoss i.val) /
        (∑ i : Fin N, s.readMem Active i.val)) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ 0) → (r ≠ OutCount ∨ o ≠ 0) → F.mem r o = s.mem r o := by
  have hsplit : meanBody RowLoss Active Out OutCount N TILE CHUNKS =
      (meanBody RowLoss Active Out OutCount N TILE CHUNKS).take 3 ++
      (Stmt.forLoop "chunk" CHUNKS (meanIter RowLoss Active Out OutCount N TILE) ::
        (meanBody RowLoss Active Out OutCount N TILE CHUNKS).drop 4) := by
    unfold meanIter
    unfold meanBody
    openSource
    simp [List.take, List.drop]
  obtain ⟨q, hq, hqmem, hqready⟩ := mean_head RowLoss Active Out OutCount N TILE CHUNKS s
  have hzeroL : accChunk s RowLoss N TILE 0 = fun _ => 0 := by funext j; simp [accChunk]
  have hzeroC : accChunk s Active N TILE 0 = fun _ => 0 := by funext j; simp [accChunk]
  obtain ⟨u, hu, humem, ⟨_, huloss, hucnt⟩⟩ :=
    mean_loop RowLoss Active Out OutCount N TILE CHUNKS s 0 q (Nat.zero_le _) hqmem
      (by simpa only [hzeroL, hzeroC] using hqready)
  have htail :
      ∃ F, stepStmts ((meanBody RowLoss Active Out OutCount N TILE CHUNKS).drop 4) u = some F ∧
        F.mem OutCount 0 = MemCell.real (∑ i : Fin N, s.readMem Active i.val) ∧
        F.mem Out 0 = MemCell.real ((∑ i : Fin N, s.readMem RowLoss i.val) /
          (∑ i : Fin N, s.readMem Active i.val)) ∧
        ∀ r o, (r ≠ Out ∨ o ≠ 0) → (r ≠ OutCount ∨ o ≠ 0) → F.mem r o = u.mem r o := by
    unfold meanBody
    openSource
    simp [List.drop, stepStmts, stepStmt, evalOp.eq_def, huloss, hucnt,
      Tile.vec, Tile.bop, NumericDType.div, Option.bind, -Tile.scalar_eta,
      TileShape.insertAxisIndex, TileShape.axisDim, WithBot.sum_someTerm_eq_some, accChunk]
    refine ⟨?_, ?_, ?_⟩
    · simp only [BlockState.writeMem_mem, hSep.symm, false_and, ↓reduceIte, true_and]
      congr 1
      exact sum_chunks_eq_fin hcover (fun idx => s.readMem Active idx)
    · simp only [BlockState.writeMem_mem, and_self, ↓reduceIte]
      congr 1
      congr 1
      · exact sum_chunks_eq_fin hcover (fun idx => s.readMem RowLoss idx)
      · exact sum_chunks_eq_fin hcover (fun idx => s.readMem Active idx)
    · intro r o hO hOC
      have h1 : ¬ (r = Out ∧ o = 0) := fun ⟨hr, ho⟩ => hO.elim (· hr) (· ho)
      have h2 : ¬ (r = OutCount ∧ o = 0) := fun ⟨hr, ho⟩ => hOC.elim (· hr) (· ho)
      simp [BlockState.writeMem_mem, h1, h2]
  obtain ⟨F, hF, hFC, hFO, hFframe⟩ := htail
  refine ⟨F, ?_, hFC, hFO, fun r o hO hOC => (hFframe r o hO hOC).trans (congrFun (congrFun humem r) o)⟩
  change stepStmts (meanBody RowLoss Active Out OutCount N TILE CHUNKS) s = some F
  rw [hsplit, ProgramRewrite.append, hq]
  change stepStmts (Stmt.forLoop "chunk" CHUNKS (meanIter RowLoss Active Out OutCount N TILE) :: _) q = some F
  simpa only [stepStmts, stepForLoopAux.forLoop_unfold, hu] using hF

/-! ### Backward kernel -/

theorem bwd_exec (Logits Targets DLoss ActiveCount DLogits : RegionName)
    (ignore_index : Int) {V BLOCK_V : Nat} (hV : 0 < V) (hVB : V ≤ BLOCK_V)
    (s : BlockState)
    (hvalid : s.readMemValue .int Targets (s.pids 0) ≠ ignore_index →
      0 ≤ s.readMemValue .int Targets (s.pids 0) ∧ s.readMemValue .int Targets (s.pids 0) < V)
    (hcntNN : 0 ≤ s.readMem ActiveCount 0) :
    let row := s.pids 0
    let x : Row V := fun c => s.readMem Logits (row * V + c.val)
    let y : Int := s.readMemValue .int Targets row
    let dLoss : ℝ := s.readMem DLoss 0
    let cnt : ℝ := s.readMem ActiveCount 0
    ∃ F, exec (bwdAlg Logits Targets DLoss ActiveCount DLogits ignore_index V BLOCK_V) s = some F ∧
      (∀ c : Fin V, F.mem DLogits (row * V + c.val) = MemCell.real
        (if cnt = 0 then 0
         else match targetIndex? V ignore_index y with
           | none => 0
           | some k => dLoss * rowGrad x k c / cnt)) ∧
      ∀ r o, (r ≠ DLogits ∨ ∀ j : Fin V, o ≠ row * V + j.val) → F.mem r o = s.mem r o := by
  dsimp only
  have hB : 0 < BLOCK_V := Nat.lt_of_lt_of_le hV hVB
  let row := s.pids 0
  let x : Row V := fun c => s.readMem Logits (row * V + c.val)
  let y : Int := s.readMemValue .int Targets row
  let dLoss : ℝ := s.readMem DLoss 0
  let cnt : ℝ := s.readMem ActiveCount 0
  have hsumE : ∀ (m : ℝ), (∑ j : Fin BLOCK_V,
      if j.val < V then Real.exp ((if j.val < V then s.readMem Logits (row * V + j.val)
        else s.readMem Logits (row * V)) - m) else 0) =
      sumExp (fun c : Fin V => x c - m) := by
    intro m
    have hcongr : (∑ j : Fin BLOCK_V,
        if j.val < V then Real.exp ((if j.val < V then s.readMem Logits (row * V + j.val)
          else s.readMem Logits (row * V)) - m) else 0) =
        ∑ j : Fin BLOCK_V, if j.val < V then Real.exp (s.readMem Logits (row * V + j.val) - m) else 0 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hlt : j.val < V <;> simp [hlt]
    rw [hcongr, sum_fin_pad hVB (fun c => Real.exp (s.readMem Logits (row * V + c) - m))]
    rfl
  openSource
  simp [exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.eq, ComparableDType.ne,
    Option.bind, -Tile.scalar_eta,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    hB, intAddr_row_col, intAddr_row_zero,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num]
  refine ⟨?_, ?_⟩
  · intro c
    rw [row_store_hit V BLOCK_V hVB DLogits row _ c]
    congr 1
    simp only [lane, c.isLt, ↓reduceIte]
    rw [sup'_lt_real V (f := fun j : Fin BLOCK_V => s.readMem Logits (s.pids 0 * V + j.val))
          (c := s.readMem Logits (s.pids 0 * V)),
        sum_lt_exp_real V (f := fun j : Fin BLOCK_V => s.readMem Logits (s.pids 0 * V + j.val))
          (c := s.readMem Logits (s.pids 0 * V))]
    simp only [Option.map₂_some_some, withBot_realExp_some, withBot_some_lt]
    generalize Finset.univ.sup' _ (fun j : Fin BLOCK_V =>
      if j.val < V then s.readMem Logits (s.pids 0 * V + j.val) else s.readMem Logits (s.pids 0 * V)) = m
    by_cases hcnt0 : cnt = 0
    · have hcnt0' : s.readMem ActiveCount 0 = 0 := hcnt0
      have hnotgt : ¬ (0 < s.readMem ActiveCount 0) := by linarith
      by_cases hact : y = ignore_index
      · have hact' : s.readMemValue .int Targets (s.pids 0) = ignore_index := hact
        simp [hcnt0', hact']
      · have hact' : s.readMemValue .int Targets (s.pids 0) ≠ ignore_index := hact
        by_cases hce : (c.val : Int) = s.readMemValue .int Targets (s.pids 0) <;>
          simp [hcnt0', hact', hce]
    · have hcnt0' : s.readMem ActiveCount 0 ≠ 0 := hcnt0
      have hgt : 0 < s.readMem ActiveCount 0 := lt_of_le_of_ne hcntNN (Ne.symm hcnt0')
      by_cases hact : y = ignore_index
      · have hact' : s.readMemValue .int Targets (s.pids 0) = ignore_index := hact
        simp [hcnt0', hact', targetIndex?]
      · have hact' : s.readMemValue .int Targets (s.pids 0) ≠ ignore_index := hact
        obtain ⟨hy0, hyV⟩ := hvalid hact
        have hy0' : 0 ≤ y := hy0
        have hyV' : y < V := hyV
        let k : Fin V := ⟨y.toNat, by omega⟩
        have hkInt : (k.val : Int) = y := Int.toNat_of_nonneg hy0'
        have hidx : targetIndex? V ignore_index y = some k := by
          simp [targetIndex?, hact, hy0', hyV', k]
        have hsoft : Real.exp (x c - m) / sumExp (fun j : Fin V => x j - m) = softmax x c := by
          simpa [softmax] using softmax_shift x m c
        have hceq : ((c.val : Int) = y) ↔ c = k := by
          constructor
          · intro h; exact Fin.ext (by omega)
          · intro h; subst h; exact hkInt
        have hidx' : targetIndex? V ignore_index (s.readMemValue .int Targets (s.pids 0)) = some k := hidx
        have hE : (∑ j : Fin BLOCK_V,
            if j.val < V then Real.exp ((if j.val < V then s.readMem Logits (s.pids 0 * V + j.val)
              else s.readMem Logits (s.pids 0 * V)) - m) else 0) = sumExp (fun j : Fin V => x j - m) := by
          simpa only [row] using hsumE m
        simp only [hcnt0', hgt, hact', hidx', ↓reduceIte]
        by_cases hck : c = k
        · have hckI : (c.val : Int) = s.readMemValue .int Targets (s.pids 0) := hceq.mpr hck
          simp only [hckI, ↓reduceIte, Option.map₂_some_some, unbotD_some]
          erw [hE]
          simp only [rowGrad, hck, ↓reduceIte]
          change ((Real.exp (x k - m) / sumExp (fun j : Fin V => x j - m) - 1) * (dLoss / cnt)) =
            dLoss * (softmax x k - 1) / cnt
          rw [← hck, hsoft]
          ring
        · have hckI : ¬ ((c.val : Int) = s.readMemValue .int Targets (s.pids 0)) := fun h => hck (hceq.mp h)
          simp only [hckI, ↓reduceIte, Option.map₂_some_some, unbotD_some]
          erw [hE]
          simp only [rowGrad, hck, ↓reduceIte]
          change ((Real.exp (x c - m) / sumExp (fun j : Fin V => x j - m) - 0) * (dLoss / cnt)) =
            dLoss * (softmax x c - 0) / cnt
          rw [hsoft]
          ring
  · intro r o hro
    rw [row_store_preserve V BLOCK_V DLogits row _ r o hro]
    rfl

/-- Unconditional execution and block-coverage frame of `bwdAlg`: for any
`0 < BLOCK_V` (including `BLOCK_V < V`), `bwdAlg` succeeds and leaves every cell
outside `DLogits[row * V + j]` (`j < BLOCK_V`) unchanged. -/
theorem bwd_exec_block_frame (Logits Targets DLoss ActiveCount DLogits : RegionName)
    (ignore_index : Int) {V BLOCK_V : Nat} (hB : 0 < BLOCK_V) (s : BlockState) :
    ∃ F, exec (bwdAlg Logits Targets DLoss ActiveCount DLogits ignore_index V BLOCK_V) s = some F ∧
      ∀ r o, (r ≠ DLogits ∨ ∀ j : Fin BLOCK_V, o ≠ s.pids 0 * V + j.val) → F.mem r o = s.mem r o := by
  openSource
  simp [exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.eq, ComparableDType.ne,
    Option.bind, -Tile.scalar_eta,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    hB, intAddr_row_col, intAddr_row_zero,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num]
  intro r o hro
  rw [row_store_preserve_block V BLOCK_V DLogits (s.pids 0) _ r o hro]
  rfl

#axiomsClean rowFwd_exec
#axiomsClean mean_exec
#axiomsClean bwd_exec
#axiomsClean bwd_exec_block_frame

end

end VeriTile.Bench.NanoGPT.CrossEntropy
