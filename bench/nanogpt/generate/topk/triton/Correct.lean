import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics
import bench.nanogpt.generate.topk.Spec
import bench.nanogpt.generate.topk.triton.Kernels

namespace VeriTile.Bench.NanoGPT.Generate.TopK

open VeriTile VeriTile.Triton

noncomputable section

set_option maxRecDepth 24000
set_option maxHeartbeats 3000000

/-- Erased-dtype Real-semantics kernel of `topk_filter_kernel`. -/
def filterAlg (Logits Out : RegionName) (temperature topK : ℝ) (V BLOCK_V : Nat) : AlgKernel :=
  (Source.topk_filter_kernel Logits Out temperature topK V BLOCK_V).eraseDType.toAlgKernel

local macro "openSource" : tactic => `(tactic| simp only [
  filterAlg, Source.topk_filter_kernel,
  ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody,
  ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
  ComputeOp.toAlgorithm?, ComputeKernel.eraseDType, Kernel.eraseDType,
  Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
  MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
  NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType,
  ComputeKernel.withScalarArguments, ScalarArgument.statement, ScalarArgument.integer,
  IntegralDType.eraseDType, Except.bind, bind, List.map, List.append])

private theorem sum_fin_pad {M : Type*} [AddCommMonoid M] {V B : Nat} (hVB : V ≤ B)
    (f : Nat → M) : (∑ j : Fin B, if j.val < V then f j.val else 0) = ∑ c : Fin V, f c.val := by
  rw [Fin.sum_univ_eq_sum_range (fun j => if j < V then f j else 0) B,
    Fin.sum_univ_eq_sum_range f V, ← Finset.sum_filter]
  congr 1
  ext j
  simp only [Finset.mem_filter, Finset.mem_range]
  omega

/-- The masked count of the kernel, as a sum of `some 1` and `some 0` lanes. -/
private theorem sum_indicator {B : Nat} {inst : Fintype (Fin B)} (P : Fin B → Prop)
    {dec : DecidablePred P} :
    (@Finset.sum (Fin B) (TileCarrier .real) _ (@Finset.univ (Fin B) inst) fun j =>
      @ite (TileCarrier .real) (P j) (dec j) (some 1) (some 0)) =
      (some ((@Finset.filter (Fin B) P dec (@Finset.univ (Fin B) inst)).card : ℝ) :
        TileCarrier .real) := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  have hcongr : (@Finset.sum (Fin B) (TileCarrier .real) _ Finset.univ fun j =>
      @ite (TileCarrier .real) (P j) (dec j) (some 1) (some 0)) =
      @Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ fun j =>
        (some (@ite ℝ (P j) (dec j) 1 0) : WithBot ℝ) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h : P j <;> simp [h]
  rw [hcongr, WithBot.sum_someTerm_eq_some]
  congr 1
  rw [Finset.sum_boole]

/-- The lanes below `V` that satisfy `Q`, counted over the padded block. -/
private theorem card_pad {B V : Nat} (hVB : V ≤ B) {inst : Fintype (Fin B)} (Q : Nat → Prop)
    [DecidablePred Q] (P : Fin B → Prop) {decP : DecidablePred P}
    (hP : ∀ j : Fin B, P j ↔ j.val < V ∧ Q j.val) :
    (@Finset.filter (Fin B) P decP (@Finset.univ _ inst)).card =
      (Finset.univ.filter fun i : Fin V => Q i.val).card := by
  have hinst : inst = Fin.fintype B := Subsingleton.elim _ _
  subst hinst
  rw [Finset.card_filter, Finset.card_filter]
  rw [Finset.sum_congr rfl (fun (j : Fin B) _ => (show (@ite Nat (P j) (decP j) 1 0) =
      if j.val < V then (if Q j.val then 1 else 0) else 0 by
    by_cases h1 : j.val < V <;> by_cases h2 : Q j.val <;> simp [hP, h1, h2]))]
  exact sum_fin_pad hVB (fun n => if Q n then 1 else 0)

/-- Per-program correctness. Program `pid` of `topk_filter_kernel` reads row
`pid / V`, and stores entry `pid % V` of `temperatureTopK` at `Out[pid]`: the
scaled logit when it is kept, and `⊥` (`-inf`) passed through the model's
finite store fallback (`unbotD 0`) when it is removed. It writes no other cell.
Real semantics of the dtype-erased kernel: no floating-point claim. -/
theorem filter_exec (Logits Out : RegionName) (temperature : ℝ) {V BLOCK_V k : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hk : 1 ≤ k) (hkV : k ≤ V) (s : BlockState) :
    ∃ F, exec (filterAlg Logits Out temperature k V BLOCK_V) s = some F ∧
      F.mem Out (s.pids 0) = MemCell.real ((temperatureTopK temperature k
        (fun c : Fin V => s.readMem Logits (s.pids 0 / V * V + c.val))
        ⟨s.pids 0 % V, Nat.mod_lt _ hV⟩).unbotD 0) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ s.pids 0) → F.mem r o = s.mem r o := by
  have hB : 0 < BLOCK_V := Nat.lt_of_lt_of_le hV hVB
  have hown : s.readMem Logits (s.pids 0) =
      s.readMem Logits (s.pids 0 / V * V + s.pids 0 % V) := by
    rw [Nat.div_add_mod']
  have hcount : (Finset.univ.filter fun i : Fin V =>
      s.readMem Logits (s.pids 0) / temperature <
        s.readMem Logits (s.pids 0 / V * V + i.val) / temperature).card =
      countAbove (scaleRow temperature
        (fun c : Fin V => s.readMem Logits (s.pids 0 / V * V + c.val)))
        ⟨s.pids 0 % V, Nat.mod_lt _ hV⟩ := by
    simp only [countAbove, scaleRow, hown]
    rfl
  openSource
  simp [hV.ne', exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop,
    NumericDType.add, NumericDType.mul, NumericDType.div, ComparableDType.lt, Option.bind,
    -Tile.scalar_eta,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    show (0.0 : ℝ) = 0 by norm_num, show (1.0 : ℝ) = 1 by norm_num]
  refine ⟨?_, fun r o h => ?_⟩
  · rw [BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
    congr 1
    rw [temperatureTopK, topKFilter_eq_count _ hk hkV]
    split_ifs with hc hc1 hc2
    · simp only [scaleRow]
      rw [← hown]
      rfl
    · -- The count is below `k`, so the specification keeps the entry too.
      exfalso
      apply hc1
      have h1 := lt_of_eq_of_lt (sum_indicator _).symm hc
      have h2 := Nat.cast_lt.mp (WithBot.coe_lt_coe.mp h1)
      rw [← hcount]
      refine lt_of_eq_of_lt ?_ h2
      refine (card_pad hVB (fun n => s.readMem Logits (s.pids 0) / temperature <
          s.readMem Logits (s.pids 0 / V * V + n) / temperature) _ ?_).symm
      intro j
      by_cases hj : j.val < V
      · simp [hj]
        exact WithBot.coe_lt_coe
      · simp [hj]
    · -- The specification keeps the entry, so the count is below `k`.
      exfalso
      apply hc
      refine lt_of_eq_of_lt (sum_indicator _) (WithBot.coe_lt_coe.mpr (Nat.cast_lt.mpr ?_))
      refine (card_pad hVB (fun n => s.readMem Logits (s.pids 0) / temperature <
          s.readMem Logits (s.pids 0 / V * V + n) / temperature) _ ?_).trans_lt ?_
      · intro j
        by_cases hj : j.val < V
        · simp [hj]
          exact WithBot.coe_lt_coe
        · simp [hj]
      · beta_reduce
        rw [hcount]
        exact hc2
    · rfl
  · rw [BlockState.writeMem_mem, if_neg (fun h' : r = Out ∧ o = s.pids 0 => by
      rcases h with h | h
      · exact h h'.1
      · exact h h'.2)]
    rfl

end

end VeriTile.Bench.NanoGPT.Generate.TopK
