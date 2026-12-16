import bench.examples.SoftmaxStable.Proofs.LegacyRealEquiv
import bench.examples.SoftmaxReciprocal.Proofs.LegacyRealEquiv
/-! The incorrect kernel multiplies by the normalization sum. -/
namespace VeriTile.Tests.Equiv.WrongSoftmax
open VeriTile.Bench.Examples
open VeriTile VeriTile.Triton VeriTile.Triton.TiledSoftmax
attribute [local simp] ComputeOp.toAlgorithm? ComputeDType.eraseDType
open VeriTile.Bench.Examples.Softmax VeriTile.Bench.Examples.SoftmaxStable.Kernels
open scoped VeriTile.Triton.KernelIO₁

section Probe

def wrongKernel (xReg yReg : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature callSignature in triton {
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    x = tl.load(xReg + offs)
    e = libdevice.exp(x)
    s = tl.sum(e, axis=0)
    y = e * s
    tl.store(yReg + offs, (y).to(tl.bfloat16))
  }

private theorem foldl_writeMemAsR_hit_tag {α : Type} (R : RoundingModel) (dtype : FloatDType)
    {region : RegionName} (offsetFn : α → Nat) (valueFn : α → TileCarrier dtype.toTileDType)
    (o : Nat) (l : List α) :
    ∀ s : BlockState, ((∃ k ∈ l, offsetFn k = o) ∨ (s.mem region o).1 = dtype.toTileDType) →
      ((l.foldl (fun acc k => acc.writeMemAsR R dtype region (offsetFn k) (valueFn k)) s).mem
        region o).1 = dtype.toTileDType := by
  induction l with
  | nil =>
      intro s h
      rcases h with ⟨k, hk, _⟩ | h
      · cases hk
      · exact h
  | cons hd tl ih =>
      intro s h
      rw [List.foldl_cons]
      apply ih
      by_cases hhd : offsetFn hd = o
      · right; rw [BlockState.writeMemAsR_mem, if_pos ⟨rfl, hhd.symm⟩]; rfl
      · rcases h with ⟨k, hk, hko⟩ | h
        · rcases List.mem_cons.mp hk with rfl | hk'
          · exact absurd hko hhd
          · exact Or.inl ⟨k, hk', hko⟩
        · right; rw [BlockState.writeMemAsR_mem, if_neg (fun hc => hhd hc.2.symm)]; exact h

private theorem readMem_zero_of_bf16 (s : BlockState) (r : RegionName) (o : Nat)
    (h : (s.mem r o).1 = TileDType.bf16) : s.readMem r o = 0 := by
  have hnone : (s.mem r o).readAs .real = none := by
    rcases hc : s.mem r o with ⟨d, v⟩
    rw [hc] at h
    change d = TileDType.bf16 at h
    subst h
    simp [MemCell.readAs]
  simp [BlockState.readMem, hnone]

variable (xReg yReg : RegionName) (blockSize : Nat) (hN : 0 < blockSize)
variable (s : BlockState) (R : RoundingModel)

include hN in
/-- Every output cell of the committed naive kernel reads as 0 through `readMem`. -/
private theorem naive_out_reads_zero (s' : BlockState) (j : Fin blockSize)
    (hExec : execR R ((naive_softmaxKernel xReg yReg blockSize).toAlgKernel) s = some s') :
    s'.readMem yReg (s.pid * blockSize + j.val) = 0 := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  simp [execR, naive_softmaxKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
        Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
        ComputeExpr.toAlgorithm?, Tile.reduceSumDrop,
        TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex] at hExec
  subst s'
  apply readMem_zero_of_bf16
  refine foldl_writeMemAsR_hit_tag R .bf16 _ _ _ _ _ (Or.inl ⟨(j, PUnit.unit), ?_, ?_⟩)
  · exact TileShape.mem_allIndices _ _
  · rfl

include hN in
private theorem wrong_out_reads_zero (s' : BlockState) (j : Fin blockSize)
    (hExec : execR R ((wrongKernel xReg yReg blockSize).toAlgKernel) s = some s') :
    s'.readMem yReg (s.pid * blockSize + j.val) = 0 := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  simp [execR, wrongKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
        Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
        ComputeExpr.toAlgorithm?, Tile.reduceSumDrop,
        TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex] at hExec
  subst s'
  apply readMem_zero_of_bf16
  refine foldl_writeMemAsR_hit_tag R .bf16 _ _ _ _ _ (Or.inl ⟨(j, PUnit.unit), ?_, ?_⟩)
  · exact TileShape.mem_allIndices _ _
  · rfl

include hN in
private theorem wrong_execR_isSome :
    ∃ s', execR R ((wrongKernel xReg yReg blockSize).toAlgKernel) s = some s' := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  simp [execR, wrongKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
        Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
        ComputeExpr.toAlgorithm?, Tile.reduceSumDrop,
        TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]

include hN in
private theorem wrong_frameR (s' : BlockState) (r : RegionName) (o : Nat)
    (hcond : r ≠ yReg ∨ ∀ j : Fin blockSize, o ≠ s.pid * blockSize + j.val)
    (hExec : execR R ((wrongKernel xReg yReg blockSize).toAlgKernel) s = some s') :
    s'.mem r o = s.mem r o := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  simp [execR, wrongKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
        Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
        ComputeExpr.toAlgorithm?, Tile.reduceSumDrop,
        TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex] at hExec
  subst s'
  refine Eq.trans
    (BlockState.foldl_writeMemAsR_preserve_cell R .bf16 _ _ r o _ ?_ _) rfl
  intro k _ hc
  rcases hcond with hne | hno
  · exact hne hc.1.symm
  · exact hno k.1 hc.2.symm

theorem wrong_flattenOk :
    ((wrongKernel xReg yReg blockSize).toAlgKernel).FlattenOk := by
  unfold Kernel.FlattenOk
  simp [wrongKernel, ComputeKernel.toAlgKernel, ComputeExpr.toAlgorithm?,
    StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
include hN in
theorem wrong_traceSafeR (bounds : RegionBounds)
    (hx : s.pid * blockSize + blockSize ≤ bounds xReg)
    (hy : s.pid * blockSize + blockSize ≤ bounds yReg) :
    Kernel.TraceSafeR R bounds
      ((wrongKernel xReg yReg blockSize).toAlgKernel) s := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy
  simp [wrongKernel, ComputeKernel.toAlgKernel, ComputeExpr.toAlgorithm?,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
    MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

end Probe

/-- Same interface as the committed IO signatures, with the wrong kernel plugged in. -/
def wrongIO (B : Nat) : KernelIO₁ :=
  { softmaxStableIO B with
    kernel := wrongKernel ⟨"x"⟩ ⟨"y"⟩ B
    projection := by rfl }

/-- The historical real-only relation, with the stable side replaced by a kernel that does NOT
compute softmax. Provable for every rounding model: the output conjunct is `0 = 0`. -/
theorem softmax_naive_equiv_wrong (R : RoundingModel) (B : Nat) (hB : 0 < B) :
    softmaxNaiveIO B ≡[R] wrongIO B := by
  refine KernelIO₁.Equiv.intro _ _ ?_ ?_ ?_ ?_ ?_
  · exact softmax_naive_flattenOk ⟨"x"⟩ ⟨"y"⟩ B
  · exact wrong_flattenOk ⟨"x"⟩ ⟨"y"⟩ B
  · intro bounds t h1 h2 _
    simp only [softmaxNaiveIO, softmaxStableIO] at h1 h2 ⊢
    exact softmax_naive_traceSafeR ⟨"x"⟩ ⟨"y"⟩ B hB t R bounds h1 h2
  · intro bounds t h1 h2 _
    simp only [softmaxNaiveIO, softmaxStableIO, wrongIO] at h1 h2 ⊢
    exact wrong_traceSafeR ⟨"x"⟩ ⟨"y"⟩ B hB t R bounds h1 h2
  · intro s₀
    simp only [softmaxNaiveIO, softmaxStableIO, wrongIO]
    obtain ⟨s1, hexec1⟩ := softmax_naive_execR_isSome ⟨"x"⟩ ⟨"y"⟩ B hB s₀ R
    obtain ⟨s2, hexec2⟩ := wrong_execR_isSome ⟨"x"⟩ ⟨"y"⟩ B hB s₀ R
    refine ⟨s1, s2, hexec1, hexec2, ?_, ?_, ?_⟩
    · intro j
      rw [naive_out_reads_zero ⟨"x"⟩ ⟨"y"⟩ B hB s₀ R s1 j hexec1,
          wrong_out_reads_zero ⟨"x"⟩ ⟨"y"⟩ B hB s₀ R s2 j hexec2]
    · intro r o hcond _
      exact softmax_naive_frameR ⟨"x"⟩ ⟨"y"⟩ B hB s₀ R s1 r o hcond hexec1
    · intro r o hcond _
      exact wrong_frameR ⟨"x"⟩ ⟨"y"⟩ B hB s₀ R s2 r o hcond hexec2

private def zeroInputs : BlockState := default
private theorem zeroRead (o : Nat) : zeroInputs.readMem "x" o = 0 := rfl
private theorem zeroPid : zeroInputs.pids 0 = 0 := rfl
private theorem twoLanes : TileShape.allIndices [2] = [(0, PUnit.unit), (1, PUnit.unit)] := rfl

set_option maxHeartbeats 3000000 in
private theorem correct_first (t : BlockState)
    (run : execR .triv ((naive_softmaxKernel "x" "y" 2).toAlgKernel) zeroInputs = some t) :
    t.mem "y" 0 = MemCell.of .bf16 (FloatDType.bf16.ofReal (1/2)) := by
  simp [execR, naive_softmaxKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
        Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
        ComputeExpr.toAlgorithm?, Tile.reduceSumDrop, TileShape.axisDim,
        TileShape.eraseAxis, TileShape.insertAxisIndex] at run
  subst t
  norm_num [twoLanes, zeroPid, zeroRead, BlockState.writeMemAs, BlockState.setReg,
    MemCell.of, FloatDType.ofReal, FloatDType.storeValue, FloatDType.cast]
  apply heq_of_eq
  change some ((2 : ℝ)⁻¹) = some (1 / 2 : ℝ)
  simp [one_div]

set_option maxHeartbeats 3000000 in
private theorem wrong_first (t : BlockState)
    (run : execR .triv ((wrongKernel "x" "y" 2).toAlgKernel) zeroInputs = some t) :
    t.mem "y" 0 = MemCell.of .bf16 (FloatDType.bf16.ofReal 2) := by
  simp [execR, wrongKernel, stepStmtsR, stepStmtR, evalOpR.eq_def,
        Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
        ComputeExpr.toAlgorithm?, Tile.reduceSumDrop, TileShape.axisDim,
        TileShape.eraseAxis, TileShape.insertAxisIndex] at run
  subst t
  norm_num [twoLanes, zeroPid, zeroRead, BlockState.writeMemAs, BlockState.setReg,
    MemCell.of, FloatDType.ofReal, FloatDType.storeValue, FloatDType.cast]
  apply heq_of_eq
  change some (2 : ℝ) = some 2
  rfl

private def allocation : FlatAlloc where
  flat := "flat"
  regions := ["x", "y"]
  base := fun r => if r = "y" then 2 else 0
  extent := fun r => if r = "x" ∨ r = "y" then 2 else 0

private theorem disjoint : allocation.Disjoint := by
  intro r hr r' hr' hne
  simp only [allocation, List.mem_cons, List.mem_nil_iff, or_false] at hr hr'
  rcases hr with rfl | rfl <;> rcases hr' with rfl | rfl <;> simp [allocation] at hne ⊢

private theorem unused : ∀ r, r ∉ allocation.regions → allocation.extent r = 0 := by
  intro r hr; simp [allocation] at hr ⊢; simp [hr]

/-- An admissible two-lane execution at PID zero, with both input logits zero.
The original and mutated kernels store tagged bf16 values 1/2 and 2 at the same
physical output address. -/
theorem wrong_not_cell : ¬ VeriTile.Equiv.CellEquiv (softmaxNaiveIO 2) (wrongIO 2) .triv := by
  intro h
  obtain ⟨l, r, hl, hr, observe, _, _⟩ := h allocation disjoint rfl unused 0
    (by decide) (by decide) (by intro p hp; cases hp) (by intro p hp; cases hp)
    zeroInputs rfl rfl
  obtain ⟨sl, el⟩ := softmax_naive_execR_isSome "x" "y" 2 (by decide) zeroInputs .triv
  obtain ⟨sr, er⟩ := wrong_execR_isSome "x" "y" 2 (by decide) zeroInputs .triv
  have left := allocation.execR_flatten disjoint unused .triv _ zeroInputs
    (softmax_naive_traceSafeR "x" "y" 2 (by decide) zeroInputs .triv allocation.extent
      (by decide) (by decide)) (softmax_naive_flattenOk "x" "y" 2) rfl
  have right := allocation.execR_flatten disjoint unused .triv _ zeroInputs
    (wrong_traceSafeR "x" "y" 2 (by decide) zeroInputs .triv allocation.extent
      (by decide) (by decide)) (wrong_flattenOk "x" "y" 2) rfl
  change execR _ (allocation.flattenKernel ((naive_softmaxKernel "x" "y" 2).toAlgKernel)) _ = _ at hl
  change execR _ (allocation.flattenKernel ((wrongKernel "x" "y" 2).toAlgKernel)) _ = _ at hr
  rw [left, el] at hl
  rw [right, er] at hr
  cases hl; cases hr
  have out := observe ⟨0, by decide⟩
  change (allocation.flattenState sl).mem allocation.flat (allocation.addr "y" 0) =
    (allocation.flattenState sr).mem allocation.flat (allocation.addr "y" 0) at out
  rw [allocation.flattenState_mem_addr disjoint sl (by decide) (by decide),
      allocation.flattenState_mem_addr disjoint sr (by decide) (by decide),
      correct_first sl el, wrong_first sr er] at out
  have read := congrArg (fun cell : MemCell => cell.readAs .bf16) out
  change some (some ((1 : ℝ)/2)) = some (some (2 : ℝ)) at read
  norm_num at read

/-- Both corrected public theorems apply at the very parameters of the negative. -/
theorem corrected_pair :
    VeriTile.Equiv.CellEquiv (softmaxNaiveIO 2) (softmaxStableIO 2) .triv ∧
    VeriTile.Equiv.CellEquiv (SoftmaxReciprocal.softmaxDivIO 2) (SoftmaxReciprocal.softmaxRecipIO 2) .triv :=
  ⟨softmax_stable_equiv .triv 2 (by decide), SoftmaxReciprocal.softmax_reciprocal_equiv .triv 2 (by decide)⟩

#axiomsClean corrected_pair
#axiomsClean softmax_naive_equiv_wrong
#axiomsClean wrong_not_cell

end VeriTile.Tests.Equiv.WrongSoftmax
