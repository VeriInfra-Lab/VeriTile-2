import bench.nanogpt.equiv.Batch1
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Closed Public Client for nanoGPT Batch-1 Triton ≡ TileLang Equivalence (`#222`)

Zero-binder public client auditing all five nanoGPT Batch-1 kernel families:
- `0` `open private`, `0` `native_decide`, `0` `sorry`.
- Closed concrete positive `CrossFrontendEquiv` witnesses + concrete readback checks
  across all five families (Embedding fwd+bwd, LayerNorm fwd/bwdX/bwdAffine,
  Linear fwd nobias/bias + bwd `dx`/`dw`/`db`, GELU fwd+bwd, Residual single+grid).
- **Discriminating negative-control pairs on the exact same start state (`negInit*`):**
  every universal (`∀ P₂`) negative refutation is paired with a passing positive
  `CrossFrontendEquiv` witness on the **exact same `BlockState`**, proving that each
  negative control fails solely because of the semantic bug and not because of a
  degenerate start state.
- `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`) on every
  headline theorem and witness. -/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1.Check

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.Equiv.Batch1

noncomputable section

/-! ## Helper: closed `BlockState` builders -/

private def mkRealState (pid0 : Nat) (memFn : RegionName → Nat → MemCell) : BlockState where
  pids := fun | 0 => pid0 | _ => 0
  regs := fun _ _ _ => none
  mem := memFn

/-! ## Family 5: Residual (positive + discriminating negative pair on `negInitResidual` + readback) -/

/-- Shared start state for Residual positive & negative pair: `X[0] = 3`, `Y[0] = 5`. -/
def negInitResidual : BlockState :=
  mkRealState 0 fun r o =>
    if r = ⟨"X"⟩ ∧ o = 0 then MemCell.real 3
    else if r = ⟨"Y"⟩ ∧ o = 0 then MemCell.real 5
    else if r = ⟨"X"⟩ ∧ o = 1 then MemCell.real 7
    else if r = ⟨"Y"⟩ ∧ o = 1 then MemCell.real 2
    else MemCell.real 0

/-- Positive witness on `negInitResidual`: Triton `residualKernel` ≡ TileLang `residualAddKernel 4`. -/
theorem witness_residual_single_pos :
    CrossFrontendEquiv
      tritonProjection Residual.tilelangResidualSingleProjection
      (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1)
      (VeriTile.Bench.NanoGPT.Residual.Tile.residualAddKernel 4)
      .triv negInitResidual :=
  Residual.residual_single_crossFrontend_equiv 4 (by omega) negInitResidual (by decide)

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitResidual`**:
`residualSubKernel 4` cannot witness `CrossFrontendEquiv` under ANY `Projection P₂`. -/
theorem witness_residual_single_neg :
    ∀ P₂ : Projection Residual.tilelangResidualSingleFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1)
          (Residual.residualSubKernel 4)
          .triv negInitResidual :=
  Residual.neg_residual_single_sub_not_crossFrontend 4 (by omega) negInitResidual (by decide)
    (by
      have h : negInitResidual.readMem ⟨"Y"⟩ 0 = 5 := by
        simp [negInitResidual, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same]
      change negInitResidual.readMem ⟨"Y"⟩ 0 ≠ 0
      rw [h]; norm_num)

/-- Whole-grid Residual witness on `negInitResidual` (2 blocks × 2 lanes = 4 elements). -/
theorem witness_residual_grid_pos :
    CrossFrontendEquiv
      Residual.tritonResidualGridProjection Residual.tilelangResidualGridProjection
      (2, VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 2)
      (VeriTile.Bench.NanoGPT.Residual.Tile.residualAddKernel (2 * 2))
      .triv negInitResidual :=
  Residual.residual_grid_crossFrontend_equiv 2 2 (by omega) (by omega) negInitResidual

/-- Concrete numerical readback witness on `negInitResidual`: both frontends produce `Out[0] = 8`. -/
theorem witness_residual_readback :
    ∃ u, Residual.tilelangResidualSingleFrontend.run
      (VeriTile.Bench.NanoGPT.Residual.Tile.residualAddKernel 4) .triv negInitResidual = some u ∧
      u.mem ⟨"Out"⟩ 0 = MemCell.real 8 := by
  have hEq := witness_residual_single_pos
  rcases hEq with ⟨k, l, hL, hR, _, _, _, ⟨u, hu⟩, hGrid⟩
  have hTri : tritonProjection.lower
      (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) =
      some (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel := by
    rfl
  have hk : k = (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel :=
    Option.some.inj (hL.symm.trans hTri)
  subst hk
  obtain ⟨fT, hfT, hfOut, _, _⟩ :=
    VeriTile.Bench.NanoGPT.Residual.Triton.residual_block_run ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1
      (by omega) negInitResidual (fun _ => 3) (fun _ => 5)
      (fun j => by
        fin_cases j
        simp [negInitResidual, mkRealState, BlockState.pid, BlockState.readMem,
          MemCell.real, MemCell.readAs_of_same])
      (fun j => by
        fin_cases j
        simp [negInitResidual, mkRealState, BlockState.pid, BlockState.readMem,
          MemCell.real, MemCell.readAs_of_same, show (⟨"Y"⟩ : RegionName) ≠ ⟨"X"⟩ by decide])
  have hExecT : execR .triv (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel
      negInitResidual = some fT := by
    rw [VeriTile.Triton.execR_triv]; exact hfT
  have had := Residual.tilelangResidualSingleProjection.adequate _ l hR .triv negInitResidual
  rw [hu] at had
  cases hExecL : execR .triv l negInitResidual with
  | none => simp [hExecL] at had
  | some vL =>
    simp only [hExecL, Option.map_some, Option.some.injEq] at had
    have hObs := hGrid (fun i o => fT.mem ((tritonFrontend.outputs
      (VeriTile.Bench.NanoGPT.Residual.Triton.residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1)).get i) o)
    simp only [ambientOutput, hExecT, hExecL, Option.some.injEq, exists_eq_left'] at hObs
    have hFun := (hObs.mp trivial).symm
    have hCell := congrFun (congrFun hFun ⟨0, by decide⟩) 0
    rw [had] at hCell
    change fT.mem ⟨"Out"⟩ 0 = u.mem ⟨"Out"⟩ 0 at hCell
    refine ⟨u, hu, ?_⟩
    rw [← hCell]
    have h0 := hfOut ⟨0, by omega⟩
    change fT.mem ⟨"Out"⟩ 0 = MemCell.of .real (some ((3 : ℝ) + 5)) at h0
    have hval : (3 : ℝ) + 5 = 8 := by norm_num
    change fT.mem ⟨"Out"⟩ 0 = MemCell.real 8
    rw [h0, hval]; rfl

/-! ## Family 4: GELU (positive fwd+bwd + discriminating negative pair on `negInitGeluBwd`) -/

/-- Shared start state for GELU positive & negative pair: `X[0] = 1`, `DY[0] = 2`. -/
def negInitGeluBwd : BlockState :=
  mkRealState 0 fun r o =>
    if r = ⟨"X"⟩ ∧ o = 0 then MemCell.real 1
    else if r = ⟨"DY"⟩ ∧ o = 0 then MemCell.real 2
    else MemCell.real 0

/-- Positive GELU forward witness on `negInitGeluBwd`. -/
theorem witness_gelu_forward_pos :
    CrossFrontendEquiv
      tritonProjection GELU.tilelangGeluFwdProjection
      (VeriTile.Bench.NanoGPT.GELU.Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩)
      (VeriTile.Bench.NanoGPT.GELU.TileLang.forwardBound 2)
      .triv negInitGeluBwd :=
  GELU.gelu_forward_crossFrontend_equiv 2 (by omega) negInitGeluBwd (by decide)

/-- Positive GELU backward witness on `negInitGeluBwd`. -/
theorem witness_gelu_backward_pos :
    CrossFrontendEquiv
      tritonProjection GELU.tilelangGeluBwdProjection
      (VeriTile.Bench.NanoGPT.GELU.Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩)
      (VeriTile.Bench.NanoGPT.GELU.TileLang.backwardBound 2)
      .triv negInitGeluBwd :=
  GELU.gelu_backward_crossFrontend_equiv 2 (by omega) negInitGeluBwd (by decide)

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitGeluBwd`**:
`backwardDropDensityBound 2` cannot witness `CrossFrontendEquiv` under ANY `Projection P₂`. -/
theorem witness_gelu_backward_neg :
    ∀ P₂ : Projection GELU.tilelangGeluBwdFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.NanoGPT.GELU.Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩)
          (GELU.backwardDropDensityBound 2)
          .triv negInitGeluBwd :=
  GELU.neg_gelu_backward_drop_density_not_crossFrontend negInitGeluBwd rfl
    (by
      have h : negInitGeluBwd.readMem ⟨"X"⟩ 0 = 1 := by
        simp [negInitGeluBwd, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same]
      rw [h]; norm_num)
    (by
      have h : negInitGeluBwd.readMem ⟨"DY"⟩ 0 = 2 := by
        simp [negInitGeluBwd, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
          show (⟨"DY"⟩ : RegionName) ≠ ⟨"X"⟩ by decide]
      rw [h]; norm_num)

/-! ## Family 1: Embedding (forward + backward + discriminating negative pairs) -/

/-- Shared start state for Embedding forward positive & negative pair:
`Idx[0] = 1`, `Wte[1] = 2`, `Wpe[0] = 5` (nonzero so dropping `Wpe` disagrees). -/
def negInitEmbFwd : BlockState :=
  mkRealState 0 fun r o =>
    if r = ⟨"Idx"⟩ ∧ o = 0 then MemCell.of .int 1
    else if r = ⟨"Wte"⟩ ∧ o = 1 then MemCell.real 2
    else if r = ⟨"Wpe"⟩ ∧ o = 0 then MemCell.real 5
    else MemCell.real 0

private theorem negInitEmbFwd_ids :
    VeriTile.Bench.NanoGPT.Embedding.Spec.IdsInRange 2
      (fun n : Fin 1 => negInitEmbFwd.readMemValue .int ⟨"Idx"⟩ n.val) := by
  intro n
  fin_cases n
  have h : negInitEmbFwd.readMemValue .int ⟨"Idx"⟩ 0 = 1 := by
    simp [negInitEmbFwd, mkRealState, BlockState.readMemValue, BlockState.readMemTyped, MemCell.readAs_of_same]
  change 0 ≤ negInitEmbFwd.readMemValue .int ⟨"Idx"⟩ 0 ∧ negInitEmbFwd.readMemValue .int ⟨"Idx"⟩ 0 < (2 : ℤ)
  rw [h]; decide

/-- Positive Embedding forward witness on `negInitEmbFwd`. -/
theorem witness_embedding_forward_pos :
    CrossFrontendEquiv
      Embedding.tritonEmbeddingFwdProjection Embedding.tilelangEmbeddingFwdProjection
      ⟨1, 1, 2, 1, 4⟩
      (VeriTile.Bench.NanoGPT.Embedding.Tile.forwardKernel 1 1 2 1)
      .triv negInitEmbFwd :=
  Embedding.embedding_forward_crossFrontend_equiv
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    negInitEmbFwd negInitEmbFwd_ids

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitEmbFwd`**:
`noPosForwardKernel 1 1 2 1` cannot witness `CrossFrontendEquiv` under ANY `Projection P₂`. -/
theorem witness_embedding_forward_neg :
    ∀ P₂ : Projection Embedding.tilelangEmbeddingFwdFrontend,
      ¬ CrossFrontendEquiv Embedding.tritonEmbeddingFwdProjection P₂
          ⟨1, 1, 2, 1, 4⟩
          (VeriTile.Bench.NanoGPT.Embedding.Tile.noPosForwardKernel 1 1 2 1)
          .triv negInitEmbFwd :=
  Embedding.neg_embedding_forward_no_pos_not_crossFrontend 4 (by omega)
    negInitEmbFwd negInitEmbFwd_ids
    (by
      have h : negInitEmbFwd.readMem ⟨"Wpe"⟩ 0 = 5 := by
        simp [negInitEmbFwd, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
          show (⟨"Wpe"⟩ : RegionName) ≠ ⟨"Idx"⟩ by decide,
          show (⟨"Wpe"⟩ : RegionName) ≠ ⟨"Wte"⟩ by decide]
      rw [h]; norm_num)

/-- Shared start state for Embedding backward positive & negative pair:
`N = 2, T_seq = 2, V = 2, C = 1`, BOTH tokens map to `Idx[0] = Idx[1] = 0` (repeated token ID!),
`dOut[0] = 3`, `dOut[1] = 4`, initial `dWte = dWpe = 0`. -/
def negInitEmbBwd : BlockState :=
  mkRealState 0 fun r o =>
    if r = ⟨"Idx"⟩ ∧ (o = 0 ∨ o = 1) then MemCell.of .int 0
    else if r = ⟨"dOut"⟩ ∧ o = 0 then MemCell.real 3
    else if r = ⟨"dOut"⟩ ∧ o = 1 then MemCell.real 4
    else MemCell.real 0

private theorem negInitEmbBwd_ids :
    VeriTile.Bench.NanoGPT.Embedding.Spec.IdsInRange 2
      (fun n : Fin 2 => negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ n.val) := by
  intro n
  fin_cases n
  · have h : negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ 0 = 0 := by
      simp [negInitEmbBwd, mkRealState, BlockState.readMemValue, BlockState.readMemTyped, MemCell.readAs_of_same]
    change 0 ≤ negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ 0 ∧ negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ 0 < (2 : ℤ)
    rw [h]; decide
  · have h : negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ 1 = 0 := by
      simp [negInitEmbBwd, mkRealState, BlockState.readMemValue, BlockState.readMemTyped, MemCell.readAs_of_same]
    change 0 ≤ negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ 1 ∧ negInitEmbBwd.readMemValue .int ⟨"Idx"⟩ 1 < (2 : ℤ)
    rw [h]; decide

/-- Positive Embedding backward witness on `negInitEmbBwd` (repeated token IDs, atomic accumulation). -/
theorem witness_embedding_backward_pos :
    CrossFrontendEquiv
      Embedding.tritonEmbeddingBwdProjection Embedding.tilelangEmbeddingBwdProjection
      ⟨2, 2, 2, 1, 4⟩
      (VeriTile.Bench.NanoGPT.Embedding.Tile.backwardKernel 2 2 2 1)
      .triv negInitEmbBwd :=
  Embedding.embedding_backward_crossFrontend_equiv
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    negInitEmbBwd negInitEmbBwd_ids

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitEmbBwd`**:
`storeScatterBackwardKernel 2 2 2 1` (plain store instead of `T.atomic_add`) is rejected under ANY `Projection P₂`. -/
theorem witness_embedding_backward_neg :
    ∀ P₂ : Projection Embedding.tilelangEmbeddingBwdFrontend,
      ¬ CrossFrontendEquiv Embedding.tritonEmbeddingBwdProjection P₂
          ⟨2, 2, 2, 1, 4⟩
          (VeriTile.Bench.NanoGPT.Embedding.Tile.storeScatterBackwardKernel 2 2 2 1)
          .triv negInitEmbBwd :=
  Embedding.neg_embedding_backward_store_scatter_not_crossFrontend
    (BLOCK := 4) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    negInitEmbBwd negInitEmbBwd_ids

/-! ## Family 2: LayerNorm (fwd nobias/bias, bwdX, bwdAffine nobias/bias + 2 discriminating negative pairs) -/

/-- Shared start state for LayerNorm forward, backwardX, and backwardAffine positive & negative pairs:
`m = 1, n = 2`, `x = [1, 1]` (so `mean = 1`, `var = 0`, `rstd = 1 / √ε`),
`w = [1, 1]`, `b = [3, 0]`, `dy = [2, 5]`, `dbOut = [0, 0]`. -/
def negInitLn : BlockState :=
  let rstd0 : ℝ := VeriTile.Bench.NanoGPT.LayerNorm.invStd (fun _ : Fin 2 => (1 : ℝ))
  mkRealState 0 fun r o =>
    if r = ⟨"x"⟩ ∧ (o = 0 ∨ o = 1) then MemCell.real 1
    else if r = ⟨"w"⟩ ∧ (o = 0 ∨ o = 1) then MemCell.real 1
    else if r = ⟨"b"⟩ ∧ o = 0 then MemCell.real 3
    else if r = ⟨"dy"⟩ ∧ o = 0 then MemCell.real 2
    else if r = ⟨"dy"⟩ ∧ o = 1 then MemCell.real 5
    else if r = ⟨"mean"⟩ ∧ o = 0 then MemCell.real 1
    else if r = ⟨"rstd"⟩ ∧ o = 0 then MemCell.real rstd0
    else MemCell.real 0

private theorem negInitLn_rowStats : LayerNorm.rowStatsMatch 2 negInitLn := by
  unfold LayerNorm.rowStatsMatch
  have hx : (fun j : Fin 2 => negInitLn.readMem ⟨"x"⟩ (negInitLn.pids 0 * 2 + j.val)) = (fun _ => (1 : ℝ)) := by
    funext j; fin_cases j <;>
    simp [negInitLn, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same]
  rw [hx]
  constructor
  · have hmu : VeriTile.Bench.NanoGPT.LayerNorm.mean (fun _ : Fin 2 => (1 : ℝ)) = 1 := by
      unfold VeriTile.Bench.NanoGPT.LayerNorm.mean; simp
    rw [hmu]
    simp [negInitLn, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
      show (⟨"mean"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
      show (⟨"mean"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
      show (⟨"mean"⟩ : RegionName) ≠ ⟨"b"⟩ by decide,
      show (⟨"mean"⟩ : RegionName) ≠ ⟨"dy"⟩ by decide]
  · simp [negInitLn, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
      show (⟨"rstd"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
      show (⟨"rstd"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
      show (⟨"rstd"⟩ : RegionName) ≠ ⟨"b"⟩ by decide,
      show (⟨"rstd"⟩ : RegionName) ≠ ⟨"dy"⟩ by decide,
      show (⟨"rstd"⟩ : RegionName) ≠ ⟨"mean"⟩ by decide]

private theorem negInitLn_allRowStats : LayerNorm.allRowStatsMatch 1 2 negInitLn := by
  intro r
  fin_cases r
  exact negInitLn_rowStats

/-- Positive LayerNorm forward witness (nobias) on `negInitLn`. -/
theorem witness_layernorm_forward_nobias_pos :
    CrossFrontendEquiv
      LayerNorm.tritonLayerNormFwdProjection LayerNorm.tilelangLayerNormFwdProjection
      ⟨1, 2, 4, Bool.false⟩
      (VeriTile.Bench.NanoGPT.LayerNorm.Tile.forwardKernel 1 2 Bool.false)
      .triv negInitLn :=
  LayerNorm.layernorm_forward_crossFrontend_equiv (by omega) (by omega) (by omega) (by omega)
    Bool.false negInitLn (by decide)

/-- Positive LayerNorm forward witness (bias) on `negInitLn`. -/
theorem witness_layernorm_forward_bias_pos :
    CrossFrontendEquiv
      LayerNorm.tritonLayerNormFwdProjection LayerNorm.tilelangLayerNormFwdProjection
      ⟨1, 2, 4, Bool.true⟩
      (VeriTile.Bench.NanoGPT.LayerNorm.Tile.forwardKernel 1 2 Bool.true)
      .triv negInitLn :=
  LayerNorm.layernorm_forward_crossFrontend_equiv (by omega) (by omega) (by omega) (by omega)
    Bool.true negInitLn (by decide)

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitLn`**:
bias-free `forwardKernel 1 2 false` vs biased Triton forward is refuted under ANY `Projection P₂`. -/
theorem witness_layernorm_forward_neg :
    ∀ P₂ : Projection LayerNorm.tilelangLayerNormFwdFrontend,
      ¬ CrossFrontendEquiv LayerNorm.tritonLayerNormFwdProjection P₂
          ⟨1, 2, 4, Bool.true⟩
          (VeriTile.Bench.NanoGPT.LayerNorm.Tile.forwardKernel 1 2 Bool.false)
          .triv negInitLn :=
  LayerNorm.neg_layernorm_forward_nobias_vs_bias_not_crossFrontend
    (by omega) (by omega) (by omega) (by omega) negInitLn (by decide) ⟨0, by omega⟩
    (by
      have h : negInitLn.readMem ⟨"b"⟩ 0 = 3 := by
        simp [negInitLn, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
          show (⟨"b"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
          show (⟨"b"⟩ : RegionName) ≠ ⟨"w"⟩ by decide]
      rw [h]; norm_num)

/-- Positive LayerNorm backwardX witness on `negInitLn`. -/
theorem witness_layernorm_backwardX_pos :
    CrossFrontendEquiv
      LayerNorm.tritonLayerNormBwdXProjection LayerNorm.tilelangLayerNormBwdXProjection
      ⟨1, 2, 4⟩
      (VeriTile.Bench.NanoGPT.LayerNorm.Tile.backwardXKernel 1 2)
      .triv negInitLn :=
  LayerNorm.layernorm_backwardX_crossFrontend_equiv (by omega) (by omega) (by omega) (by omega)
    negInitLn (by decide) negInitLn_rowStats

/-- Positive LayerNorm backwardAffine witness (nobias) on `negInitLn`. -/
theorem witness_layernorm_backwardAffine_nobias_pos :
    CrossFrontendEquiv
      LayerNorm.tritonLayerNormBwdAffProjection LayerNorm.tilelangLayerNormBwdAffProjection
      ⟨1, 2, 2, 1, Bool.false⟩
      (VeriTile.Bench.NanoGPT.LayerNorm.Tile.backwardAffineKernel 1 2 Bool.false)
      .triv negInitLn :=
  LayerNorm.layernorm_backwardAffine_crossFrontend_equiv (by omega) (by omega) (by omega) (by omega)
    Bool.false negInitLn (by decide) negInitLn_allRowStats

/-- Positive LayerNorm backwardAffine witness (bias) on `negInitLn`. -/
theorem witness_layernorm_backwardAffine_bias_pos :
    CrossFrontendEquiv
      LayerNorm.tritonLayerNormBwdAffProjection LayerNorm.tilelangLayerNormBwdAffProjection
      ⟨1, 2, 2, 1, Bool.true⟩
      (VeriTile.Bench.NanoGPT.LayerNorm.Tile.backwardAffineKernel 1 2 Bool.true)
      .triv negInitLn :=
  LayerNorm.layernorm_backwardAffine_crossFrontend_equiv (by omega) (by omega) (by omega) (by omega)
    Bool.true negInitLn (by decide) negInitLn_allRowStats

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitLn`**:
bias-free `backwardAffineKernel 1 2 false` vs biased Triton backwardAffine is refuted under ANY `Projection P₂`. -/
theorem witness_layernorm_backwardAffine_neg :
    ∀ P₂ : Projection LayerNorm.tilelangLayerNormBwdAffFrontend,
      ¬ CrossFrontendEquiv LayerNorm.tritonLayerNormBwdAffProjection P₂
          ⟨1, 2, 2, 1, Bool.true⟩
          (VeriTile.Bench.NanoGPT.LayerNorm.Tile.backwardAffineKernel 1 2 Bool.false)
          .triv negInitLn :=
  LayerNorm.neg_layernorm_backwardAffine_nobias_vs_bias_not_crossFrontend
    (by omega) (by omega) (by omega) (by omega) negInitLn (by decide) negInitLn_allRowStats
    (by
      have hdy : negInitLn.readMem ⟨"dy"⟩ 0 = 2 := by
        simp [negInitLn, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
          show (⟨"dy"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
          show (⟨"dy"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
          show (⟨"dy"⟩ : RegionName) ≠ ⟨"b"⟩ by decide]
      have hbg : VeriTile.Bench.NanoGPT.LayerNorm.biasGrad
          (fun (r : Fin 1) (j : Fin 2) => negInitLn.readMem ⟨"dy"⟩ (r.val * 2 + j.val)) ⟨0, by omega⟩ = 2 := by
        unfold VeriTile.Bench.NanoGPT.LayerNorm.biasGrad
        simp only [Fin.sum_univ_one, Fin.val_zero, Nat.zero_mul, Nat.zero_add, hdy]
      have hmem : negInitLn.mem ⟨"dbOut"⟩ 0 = MemCell.real 0 := by
        simp [negInitLn, mkRealState,
          show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
          show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
          show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"b"⟩ by decide,
          show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"dy"⟩ by decide,
          show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"mean"⟩ by decide,
          show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"rstd"⟩ by decide]
      change negInitLn.mem ⟨"dbOut"⟩ 0 ≠ MemCell.real (VeriTile.Bench.NanoGPT.LayerNorm.biasGrad (fun (r : Fin 1) (j : Fin 2) => negInitLn.readMem ⟨"dy"⟩ (r.val * 2 + j.val)) ⟨0, by omega⟩)
      rw [hmem, hbg]
      intro hEq
      have hv := congrArg (fun c => c.readAs .real) hEq
      simp only [MemCell.real, MemCell.readAs_of_same, Option.some.injEq] at hv
      have h02 := Option.some.inj hv
      norm_num at h02)

/-! ## Family 3: Linear (Forward nobias+bias & Backward `dX`/`dW`/`dB` + 4 discriminating negative pairs) -/

/-- Shared start state for Linear forward (nobias & bias), `dX`, `dW`, and `dB`:
- `x = [[1, 2], [3, 4]]` (or `[1, 2]` for `1×2`),
- `w = [[1, 3], [5, 7]]` (asymmetric so `W ≠ W^T`!),
- `b = [10, 20]`,
- `dy = [[2, 3], [4, 5]]` (`dy[0, 0] = 2 ≠ 0`, `dy[0, 1] = 3 ≠ 0`). -/
def negInitLinear : BlockState :=
  mkRealState 0 fun r o =>
    if r = ⟨"x"⟩ ∧ o = 0 then MemCell.real 1
    else if r = ⟨"x"⟩ ∧ o = 1 then MemCell.real 2
    else if r = ⟨"x"⟩ ∧ o = 2 then MemCell.real 3
    else if r = ⟨"x"⟩ ∧ o = 3 then MemCell.real 4
    else if r = ⟨"w"⟩ ∧ o = 0 then MemCell.real 1
    else if r = ⟨"w"⟩ ∧ o = 1 then MemCell.real 3
    else if r = ⟨"w"⟩ ∧ o = 2 then MemCell.real 5
    else if r = ⟨"w"⟩ ∧ o = 3 then MemCell.real 7
    else if r = ⟨"b"⟩ ∧ o = 0 then MemCell.real 10
    else if r = ⟨"b"⟩ ∧ o = 1 then MemCell.real 20
    else if r = ⟨"dy"⟩ ∧ o = 0 then MemCell.real 2
    else if r = ⟨"dy"⟩ ∧ o = 1 then MemCell.real 3
    else if r = ⟨"dy"⟩ ∧ o = 2 then MemCell.real 4
    else if r = ⟨"dy"⟩ ∧ o = 3 then MemCell.real 5
    else MemCell.real 0

/-- Positive Linear forward witness (nobias, fp16, `1×1×2`) on `negInitLinear`. -/
theorem witness_linear_forward_nobias_pos :
    CrossFrontendEquiv
      Linear.tritonLinearFwdProjection Linear.tilelangLinearFwdProjection
      ⟨1 * 1, 1 * 1, 1 * 2, 4, Bool.false⟩
      (VeriTile.Bench.NanoGPT.Linear.TileLang.Forward.forwardKernel (1 * 1) (1 * 1) (1 * 2) 1 1 2 0 .fp16 Bool.false)
      .triv negInitLinear :=
  Linear.linear_forward_crossFrontend_equiv .fp16 Bool.false
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) negInitLinear

/-- Positive Linear forward witness (bias, bf16, `numStages = 3`, `2×2×2`) on `negInitLinear`. -/
theorem witness_linear_forward_bias_pos :
    CrossFrontendEquiv
      Linear.tritonLinearFwdProjection Linear.tilelangLinearFwdProjection
      ⟨1 * 2, 1 * 2, 1 * 2, 4, Bool.true⟩
      (VeriTile.Bench.NanoGPT.Linear.TileLang.Forward.forwardKernel (1 * 2) (1 * 2) (1 * 2) 2 2 2 3 .bf16 Bool.true)
      .triv negInitLinear :=
  Linear.linear_forward_crossFrontend_equiv .bf16 Bool.true
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) negInitLinear

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitLinear`**:
`forwardNoTransWKernel 1 1 2 1 1 2 0 .fp16` (dropping `transpose_B = True`) is refuted under ANY `Projection P₂`. -/
theorem witness_linear_forward_neg :
    ∀ P₂ : Projection Linear.tilelangLinearFwdFrontend,
      ¬ CrossFrontendEquiv Linear.tritonLinearFwdProjection P₂
          ⟨1, 1, 2, 4, Bool.false⟩
          (Linear.forwardNoTransWKernel 1 1 2 1 1 2 0 .fp16)
          .triv negInitLinear :=
  Linear.neg_linear_forward_untransposed_w_not_crossFrontend 4 .fp16 negInitLinear

/-- Concrete numerical readback witness for Linear forward (nobias, `1×1×2`) on `negInitLinear`:
`y[0] = x[0]*w[0] + x[1]*w[1] = 1*1 + 2*3 = 7`. -/
theorem witness_linear_forward_readback :
    ∃ u, Linear.tritonLinearFwdFrontend.run ⟨1, 1, 2, 4, Bool.false⟩ .triv negInitLinear = some u ∧
      u.mem ⟨"y"⟩ 0 = MemCell.real 7 := by
  let xMat : VeriTile.NanoGPT.Linear.Matrix 1 2 := fun r j => negInitLinear.readMem ⟨"x"⟩ (r.val * 2 + j.val)
  let wMat : VeriTile.NanoGPT.Linear.Matrix 1 2 := fun o j => negInitLinear.readMem ⟨"w"⟩ (o.val * 2 + j.val)
  have hw := VeriTile.NanoGPT.Linear.Triton.forward_correct
    negInitLinear xMat wMat none ⟨0, by omega⟩ ⟨0, by omega⟩ 4 (by omega) rfl rfl
    (fun _ _ => rfl) (fun _ _ => rfl) (fun _ hb _ => by cases hb)
  rcases hw with ⟨t, htExec, htVal, _⟩
  let u : BlockState :=
    { negInitLinear with
      mem := fun reg o => if reg = ⟨"y"⟩ ∧ o = 0 then MemCell.real (t.readMem ⟨"y"⟩ 0) else negInitLinear.mem reg o }
  have hfold : Linear.runTriton2DGrid (VeriTile.NanoGPT.Linear.Triton.Kernel.forward 2 1 4 Bool.false)
      ⟨"y"⟩ 1 1 negInitLinear = some u := by
    have hEqS : ∀ (f : Nat → Nat), (∀ i, f i = negInitLinear.pids i) →
        ({ mem := negInitLinear.mem, regs := negInitLinear.regs, pids := f,
           undef := negInitLinear.undef, numPids := negInitLinear.numPids } : BlockState) = negInitLinear := by
      intro f hf; have hf' : f = negInitLinear.pids := funext hf; rw [hf']
    unfold Linear.runTriton2DGrid
    simp only [List.finRange, List.ofFn_succ, List.ofFn_zero, Fin.val_zero,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.foldlM_cons, List.foldlM_nil, Nat.zero_mul, Nat.zero_add, bind, Option.bind, pure]
    rw [hEqS _ (fun i => by rcases i with _ | _ | _ <;> rfl)]
    change exec (VeriTile.NanoGPT.Linear.Triton.Kernel.forward 2 1 4 Bool.false).toAlgKernel negInitLinear = some t at htExec
    rw [htExec]
  refine ⟨u, ?_, ?_⟩
  · dsimp only [Linear.tritonLinearFwdFrontend]
    simp only [show (2 : Nat) ≤ 4 by omega, ↓reduceIte, hfold]
  · have hval : VeriTile.NanoGPT.Linear.forward xMat wMat none ⟨0, by omega⟩ ⟨0, by omega⟩ = 7 := by
      unfold VeriTile.NanoGPT.Linear.forward
      simp only [xMat, wMat, Fin.sum_univ_two, Fin.val_zero, Fin.val_one, Nat.zero_mul, Nat.zero_add]
      have hx0 : negInitLinear.readMem ⟨"x"⟩ 0 = 1 := by
        simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same]
      have hx1 : negInitLinear.readMem ⟨"x"⟩ 1 = 2 := by
        simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same]
      have hw0 : negInitLinear.readMem ⟨"w"⟩ 0 = 1 := by
        simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
          show (⟨"w"⟩ : RegionName) ≠ ⟨"x"⟩ by decide]
      have hw1 : negInitLinear.readMem ⟨"w"⟩ 1 = 3 := by
        simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
          show (⟨"w"⟩ : RegionName) ≠ ⟨"x"⟩ by decide]
      rw [hx0, hx1, hw0, hw1]; norm_num
    simp only [u, and_self, ↓reduceIte]
    change MemCell.real (t.readMem ⟨"y"⟩ (0 * 1 + 0)) = MemCell.real 7
    rw [htVal, hval]

/-- Positive Linear backward `dX` witness on `negInitLinear` (`1×2×2`, fp16). -/
theorem witness_linear_bwd_dx_pos :
    CrossFrontendEquiv
      Linear.tritonLinearDxProjection Linear.tilelangLinearDxProjection
      ⟨1 * 1, 1 * 2, 1 * 2, 4⟩
      (VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dxKernel (1 * 1) (1 * 2) (1 * 2) 1 2 2 0 .fp16)
      .triv negInitLinear :=
  Linear.linear_bwd_dx_crossFrontend_equiv .fp16 (by omega) (by omega) (by omega) (by omega) (by omega) negInitLinear

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitLinear`**:
`dxWrongTransKernel 1 2 2 1 2 2 0 .fp16` (`dy = [2, 3]`, `w = [[1, 3], [5, 7]]` gives `11 ≠ 17`)
is refuted under ANY `Projection P₂`. -/
theorem witness_linear_bwd_dx_neg :
    ∀ P₂ : Projection Linear.tilelangLinearDxFrontend,
      ¬ CrossFrontendEquiv Linear.tritonLinearDxProjection P₂
          ⟨1, 2, 2, 4⟩
          (VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dxWrongTransKernel 1 2 2 1 2 2 0 .fp16)
          .triv negInitLinear :=
  Linear.neg_linear_bwd_dx_wrong_trans_not_crossFrontend 4 (by omega) .fp16 negInitLinear (by
    unfold VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dxWrongTransValue
      VeriTile.NanoGPT.Linear.gradX
    simp only [Fin.sum_univ_one, Fin.sum_univ_two, Fin.val_zero, Fin.val_one,
      Nat.zero_mul, Nat.zero_add, Nat.add_zero]
    have hdy0 : negInitLinear.readMem ⟨"dy"⟩ 0 = 2 := by
      simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"b"⟩ by decide]
    have hdy1 : negInitLinear.readMem ⟨"dy"⟩ 1 = 3 := by
      simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"b"⟩ by decide]
    have hw0 : negInitLinear.readMem ⟨"w"⟩ 0 = 1 := by
      simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
        show (⟨"w"⟩ : RegionName) ≠ ⟨"x"⟩ by decide]
    have hw1 : negInitLinear.readMem ⟨"w"⟩ 1 = 3 := by
      simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
        show (⟨"w"⟩ : RegionName) ≠ ⟨"x"⟩ by decide]
    have hw2 : negInitLinear.readMem ⟨"w"⟩ 2 = 5 := by
      simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
        show (⟨"w"⟩ : RegionName) ≠ ⟨"x"⟩ by decide]
    rw [hdy0, hdy1, hw0, hw1]
    change (2 : ℝ) * 1 + 3 * 3 ≠ ∑ x : Fin 2, negInitLinear.readMem ⟨"dy"⟩ x.val * negInitLinear.readMem ⟨"w"⟩ (x.val * 2)
    rw [Fin.sum_univ_two]
    simp only [Fin.val_zero, Fin.val_one, Nat.zero_mul, Nat.one_mul, hdy0, hdy1, hw0, hw2]
    norm_num)

/-- Positive Linear backward `dW` witness on `negInitLinear` (`2×1×1`, fp16). -/
theorem witness_linear_bwd_dw_pos :
    CrossFrontendEquiv
      Linear.tritonLinearDwProjection Linear.tilelangLinearDwProjection
      ⟨1 * 2, 1 * 1, 1 * 1, 4⟩
      (VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dwKernel (1 * 2) (1 * 1) (1 * 1) 2 1 1 0 .fp16)
      .triv negInitLinear :=
  Linear.linear_bwd_dw_crossFrontend_equiv .fp16 (by omega) (by omega) (by omega) (by omega) (by omega) negInitLinear

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitLinear`**:
`dwNoTransKernel 2 1 1 2 1 1 0 .fp16` (dropping `transpose_A = True`) is refuted under ANY `Projection P₂`. -/
theorem witness_linear_bwd_dw_neg :
    ∀ P₂ : Projection Linear.tilelangLinearDwFrontend,
      ¬ CrossFrontendEquiv Linear.tritonLinearDwProjection P₂
          ⟨2, 1, 1, 4⟩
          (VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dwNoTransKernel 2 1 1 2 1 1 0 .fp16)
          .triv negInitLinear :=
  Linear.neg_linear_bwd_dw_no_trans_not_crossFrontend 4 .fp16 negInitLinear

/-- Positive Linear backward `dB` witness on `negInitLinear` (`2×1`, fp16). -/
theorem witness_linear_bwd_db_pos :
    CrossFrontendEquiv
      Linear.tritonLinearDbProjection Linear.tilelangLinearDbProjection
      ⟨2 * 1, 1 * 1, 4⟩
      (VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dbKernel (2 * 1) (1 * 1) 1 1 .fp16)
      .triv negInitLinear :=
  Linear.linear_bwd_db_crossFrontend_equiv .fp16 (by omega) (by omega) (by omega) negInitLinear

/-- Universal (`∀ P₂`) negative refutation on the **exact same `negInitLinear`**:
`dbClearTrueKernel 2 1 1 1 .fp16` (`clear = True` overwrites row 0 with row 1) is refuted under ANY `Projection P₂`. -/
theorem witness_linear_bwd_db_neg :
    ∀ P₂ : Projection Linear.tilelangLinearDbFrontend,
      ¬ CrossFrontendEquiv Linear.tritonLinearDbProjection P₂
          ⟨2, 1, 4⟩
          (VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.dbClearTrueKernel 2 1 1 1 .fp16)
          .triv negInitLinear :=
  Linear.neg_linear_bwd_db_clear_true_not_crossFrontend 4 (by omega) .fp16 negInitLinear (by
    have hdy0 : negInitLinear.readMem ⟨"dy"⟩ 0 = 2 := by
      simp [negInitLinear, mkRealState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"x"⟩ by decide,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"w"⟩ by decide,
        show (⟨"dy"⟩ : RegionName) ≠ ⟨"b"⟩ by decide]
    rw [hdy0]; norm_num)

/-! ## Axiom Cleanliness & Zero Trust-Assumption Audits (`#guard_msgs`) -/

#axiomsClean witness_residual_single_pos
#axiomsClean witness_residual_single_neg
#axiomsClean witness_residual_grid_pos
#axiomsClean witness_residual_readback
#axiomsClean witness_gelu_forward_pos
#axiomsClean witness_gelu_backward_pos
#axiomsClean witness_gelu_backward_neg
#axiomsClean witness_embedding_forward_pos
#axiomsClean witness_embedding_forward_neg
#axiomsClean witness_embedding_backward_pos
#axiomsClean witness_embedding_backward_neg
#axiomsClean witness_layernorm_forward_nobias_pos
#axiomsClean witness_layernorm_forward_bias_pos
#axiomsClean witness_layernorm_forward_neg
#axiomsClean witness_layernorm_backwardX_pos
#axiomsClean witness_layernorm_backwardAffine_nobias_pos
#axiomsClean witness_layernorm_backwardAffine_bias_pos
#axiomsClean witness_layernorm_backwardAffine_neg
#axiomsClean witness_linear_forward_nobias_pos
#axiomsClean witness_linear_forward_bias_pos
#axiomsClean witness_linear_forward_neg
#axiomsClean witness_linear_forward_readback
#axiomsClean witness_linear_bwd_dx_pos
#axiomsClean witness_linear_bwd_dx_neg
#axiomsClean witness_linear_bwd_dw_pos
#axiomsClean witness_linear_bwd_dw_neg
#axiomsClean witness_linear_bwd_db_pos
#axiomsClean witness_linear_bwd_db_neg

/--
info: Trust assumptions used by Embedding.embedding_forward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Embedding.embedding_forward_crossFrontend_equiv

/--
info: Trust assumptions used by Embedding.embedding_backward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Embedding.embedding_backward_crossFrontend_equiv

/--
info: Trust assumptions used by Embedding.embedding_backward_schedule_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Embedding.embedding_backward_schedule_equiv

/--
info: Trust assumptions used by LayerNorm.layernorm_forward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions LayerNorm.layernorm_forward_crossFrontend_equiv

/--
info: Trust assumptions used by LayerNorm.layernorm_backwardX_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions LayerNorm.layernorm_backwardX_crossFrontend_equiv

/--
info: Trust assumptions used by LayerNorm.layernorm_backwardAffine_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions LayerNorm.layernorm_backwardAffine_crossFrontend_equiv

/--
info: Trust assumptions used by Linear.linear_forward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Linear.linear_forward_crossFrontend_equiv

/--
info: Trust assumptions used by Linear.linear_bwd_dx_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Linear.linear_bwd_dx_crossFrontend_equiv

/--
info: Trust assumptions used by Linear.linear_bwd_dw_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Linear.linear_bwd_dw_crossFrontend_equiv

/--
info: Trust assumptions used by Linear.linear_bwd_db_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Linear.linear_bwd_db_crossFrontend_equiv

/--
info: Trust assumptions used by GELU.gelu_forward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions GELU.gelu_forward_crossFrontend_equiv

/--
info: Trust assumptions used by GELU.gelu_backward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions GELU.gelu_backward_crossFrontend_equiv

/--
info: Trust assumptions used by Residual.residual_single_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Residual.residual_single_crossFrontend_equiv

/--
info: Trust assumptions used by Residual.residual_grid_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Residual.residual_grid_crossFrontend_equiv

/--
info: Trust assumptions used by Residual.residual_grid_agrees_with_ordinary_launch:
  none
-/
#guard_msgs in
#print_trust_assumptions Residual.residual_grid_agrees_with_ordinary_launch

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1.Check
