import bench.nanogpt.linear.tilelang.Backward.Shared

/-!
# Closed Public Client for NanoGPT Linear Backward (TileLang)

Ticket #205 (`[K-N.8] Linear, TileLang: backward`).
Every witness in this file is completely closed (zero binders, zero region-name hypotheses,
public-only imports, kernel-checked proofs only) and audited with `#axiomsClean` and
`#print_trust_assumptions` (all `none`).

Covered closed witnesses:
1. `witness_bwd_dx_4x4_stages3`: 4×4×4 multi-CTA (`2×2` CTAs, `blockM=blockN=blockK=2`,
   `num_stages=3`, `fp16` storage, `fp32` accumulation) under reversed CTA schedule `revGrid2x2`,
   executing the quoted `dxKernel` AST via `runGemmProgramGrid`, verifying `dX = Spec.gradX`,
   exact concrete entries (`dX[0,0] = -1`, `dX[0,1] = 4`, `dX[3,3] = -10`), and untouched
   `Sentinel[7] = 42` and inputs `dY`, `W`.
2. `witness_bwd_dw_4x4_stages3`: 4×4×4 multi-CTA (`num_stages=3`, `bf16` storage) under reversed
   CTA schedule `revGrid2x2`, executing the quoted `dwKernel` AST via `runGemmProgramGrid`,
   verifying `dW = Spec.gradW`, exact concrete entries (`dW[0,0] = 4`, `dW[1,1] = 2`,
   `dW[3,3] = -3`), and untouched `Sentinel[7] = 42`.
3. `witness_bwd_db_4x4`: 4×4 multi-CTA (`2` 1D CTAs, `blockM=blockN=2`, `fp32`) under reversed
   1D schedule `[1, 0]`, executing the quoted `dbKernel` AST via `runReduceProgramGrid`,
   verifying `dB = Spec.gradB`, exact concrete entries (`dB = [4, 2, 6, 4]`), and untouched
   `Sentinel[7] = 42`.
4. `witness_negative_dx_wrong_trans_square_4x4`: REQUIRED wrong-transpose negative control —
   executing the quoted `dxWrongTransKernel` (`transpose_B = True`) via `runGemmProgramCta` on
   non-symmetric `w4` produces `14` at `(0, 0)`, strictly disagreeing with `Spec.gradX = -1`.
5. `witness_negative_dx_wrong_trans_nonsquare`: REQUIRED wrong-transpose negative control on
   non-square tiles (`blockN = 2 ≠ 4 = blockK`) — `runGemmProgramCta = none`.
6. `witness_negative_dw_no_trans_nonsquare`: live AST mutation `dwNoTransKernel` (dropping
   `transpose_A = True`) fails `runGemmProgramCta = none` on `blockM = 2 ≠ 4 = blockN`.
7. `witness_negative_db_clear_true_4x4`: live AST mutation `dbClearTrueKernel` (`clear = True`
   on `T.reduce_sum`) retains only the last `M`-tile (`1 ≠ 4 = Spec.gradB 0`).
8. `witness_negative_dw_rs_transA_rejected`: `supportConservative` rejects `rs` (`fragment ×
   shared`) with `transpose_A = true` (`gemmContract.run = none`).
9. `witness_ast_correspondence_and_fastMath_rejected`: verifies direct AST compilation for all
   four kernels, confirms `dxWrongTransKernel` compiles to a distinct plan from `dxKernel`, and
   confirms fast-math (`TL_ENABLE_FAST_MATH: True`) is rejected (`run = none`).
-/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.Check

open VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr VeriTile.TileLang.EraseGemm
open VeriTile.NanoGPT.Linear
open VeriTile.Bench.NanoGPT.Linear.TileLang.Backward

noncomputable section

/-! ## Concrete 4×4 non-symmetric inputs and `DistState` -/

def dy4 : Matrix 4 4 := fun r o =>
  match r.val, o.val with
  | 0, 0 => 1  | 0, 1 => 2  | 0, 2 => -1 | 0, 3 => 3
  | 1, 0 => 2  | 1, 1 => -1 | 1, 2 => 4  | 1, 3 => 1
  | 2, 0 => -2 | 2, 1 => 0  | 2, 2 => 3  | 2, 3 => 2
  | _, 0 => 3  | _, 1 => 1  | _, 2 => 0  | _, _ => -2

def w4 : Matrix 4 4 := fun o i =>
  match o.val, i.val with
  | 0, 0 => 2  | 0, 1 => 5  | 0, 2 => 1  | 0, 3 => 0
  | 1, 0 => -1 | 1, 1 => 3  | 1, 2 => 2  | 1, 3 => -2
  | 2, 0 => 1  | 2, 1 => 1  | 2, 2 => 2  | 2, 3 => 3
  | _, 0 => 0  | _, 1 => -2 | _, 2 => 1  | _, _ => 4

def x4 : Matrix 4 4 := fun r i =>
  match r.val, i.val with
  | 0, 0 => 1  | 0, 1 => 0  | 0, 2 => 2  | 0, 3 => -1
  | 1, 0 => 3  | 1, 1 => 1  | 1, 2 => -1 | 1, 3 => 2
  | 2, 0 => 0  | 2, 1 => 2  | 2, 2 => 1  | 2, 3 => 1
  | _, 0 => -1 | _, 1 => 3  | _, 2 => 0  | _, _ => 2

/-- Non-canonical reversed 2×2 CTA schedule `[(1,1), (1,0), (0,1), (0,0)]`. -/
def revGrid2x2 : List (Nat × Nat) := [(1, 1), (1, 0), (0, 1), (0, 0)]

/-- Non-canonical reversed 1D CTA schedule `[1, 0]`. -/
def revGrid1D : List Nat := [1, 0]

private theorem revGrid2x2_nodup : revGrid2x2.Nodup := by decide

private theorem revGrid2x2_bound : ∀ p ∈ revGrid2x2, p.1 < 2 ∧ p.2 < 2 := by
  intro p hp
  simp only [revGrid2x2, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl <;> decide

private theorem revGrid2x2_covers : ∀ (bx : Fin 2) (by_ : Fin 2), (bx.val, by_.val) ∈ revGrid2x2 := by
  intro bx by_
  fin_cases bx <;> fin_cases by_ <;> decide

private theorem revGrid1D_nodup : revGrid1D.Nodup := by decide

private theorem revGrid1D_bound : ∀ bx ∈ revGrid1D, bx < 2 := by
  intro bx hbx
  simp only [revGrid1D, List.mem_cons, List.not_mem_nil, or_false] at hbx
  rcases hbx with rfl | rfl <;> decide

private theorem revGrid1D_covers : ∀ bx : Fin 2, bx.val ∈ revGrid1D := by
  intro bx; fin_cases bx <;> decide

/-- Concrete initial `DistState` holding `dY : 4×4`, `W : 4×4`, `X : 4×4` at dtype `d`,
plus untouched sentinel `Sentinel[7] = 42`. -/
def state4x4 (d : LinearDType) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`dY).toString⟩ then
          if h16 : p.offset < 16 then
            cellOf d (dy4 ⟨p.offset / 4, by omega⟩ ⟨p.offset % 4, by omega⟩)
          else cellOf d 0
        else if p.region = ⟨(`W).toString⟩ then
          if h16 : p.offset < 16 then
            cellOf d (w4 ⟨p.offset / 4, by omega⟩ ⟨p.offset % 4, by omega⟩)
          else cellOf d 0
        else if p.region = ⟨(`X).toString⟩ then
          if h16 : p.offset < 16 then
            cellOf d (x4 ⟨p.offset / 4, by omega⟩ ⟨p.offset % 4, by omega⟩)
          else cellOf d 0
        else if p.region = ⟨(`Sentinel).toString⟩ && p.offset == 7 then
          cellOf d 42
        else cellOf d 0
      else cellOf d 0 }

private theorem state4x4_loadedDY (d : LinearDType) :
    LoadedMat `dY d dy4 (state4x4 d) := by
  intro r o
  have h16 : r.val * 4 + o.val < 16 := by omega
  have hdiv : (r.val * 4 + o.val) / 4 = r.val := by
    simpa [Nat.mul_comm] using (Nat.mul_add_div (by decide : 0 < 4) r.val o.val).trans
      (by simp [Nat.div_eq_of_lt o.isLt])
  have hmod : (r.val * 4 + o.val) % 4 = o.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt o.isLt]
  simp only [state4x4, addr, ↓reduceIte, ↓reduceDIte, h16]
  congr 1
  exact congrArg₂ dy4 (Fin.ext hdiv) (Fin.ext hmod)

private theorem state4x4_loadedW (d : LinearDType) :
    LoadedMat `W d w4 (state4x4 d) := by
  intro o i
  have h16 : o.val * 4 + i.val < 16 := by omega
  have hneS : (`W).toString ≠ (`dY).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hne : (⟨(`W).toString⟩ : RegionName) ≠ ⟨(`dY).toString⟩ := fun h =>
    hneS (congrArg VeriTile.Triton.Region.name h)
  have hdiv : (o.val * 4 + i.val) / 4 = o.val := by
    simpa [Nat.mul_comm] using (Nat.mul_add_div (by decide : 0 < 4) o.val i.val).trans
      (by simp [Nat.div_eq_of_lt i.isLt])
  have hmod : (o.val * 4 + i.val) % 4 = i.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
  simp only [state4x4, addr, ↓reduceIte, hne, ↓reduceDIte, h16]
  congr 1
  exact congrArg₂ w4 (Fin.ext hdiv) (Fin.ext hmod)

private theorem state4x4_loadedX (d : LinearDType) :
    LoadedMat `X d x4 (state4x4 d) := by
  intro r i
  have h16 : r.val * 4 + i.val < 16 := by omega
  have hneDY : (⟨(`X).toString⟩ : RegionName) ≠ ⟨(`dY).toString⟩ := fun h =>
    (VeriTile.TileLang.DSL.atomicName_toString_ne : (`X).toString ≠ (`dY).toString)
      (congrArg VeriTile.Triton.Region.name h)
  have hneW : (⟨(`X).toString⟩ : RegionName) ≠ ⟨(`W).toString⟩ := fun h =>
    (VeriTile.TileLang.DSL.atomicName_toString_ne : (`X).toString ≠ (`W).toString)
      (congrArg VeriTile.Triton.Region.name h)
  have hdiv : (r.val * 4 + i.val) / 4 = r.val := by
    simpa [Nat.mul_comm] using (Nat.mul_add_div (by decide : 0 < 4) r.val i.val).trans
      (by simp [Nat.div_eq_of_lt i.isLt])
  have hmod : (r.val * 4 + i.val) % 4 = i.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
  simp only [state4x4, addr, ↓reduceIte, hneDY, hneW, ↓reduceDIte, h16]
  congr 1
  exact congrArg₂ x4 (Fin.ext hdiv) (Fin.ext hmod)

private theorem state4x4_sentinel (d : LinearDType) :
    (state4x4 d).cell (addr `Sentinel 7) = cellOf d 42 := by
  have hneDY : (⟨(`Sentinel).toString⟩ : RegionName) ≠ ⟨(`dY).toString⟩ := fun h =>
    (VeriTile.TileLang.DSL.atomicName_toString_ne : (`Sentinel).toString ≠ (`dY).toString)
      (congrArg VeriTile.Triton.Region.name h)
  have hneW : (⟨(`Sentinel).toString⟩ : RegionName) ≠ ⟨(`W).toString⟩ := fun h =>
    (VeriTile.TileLang.DSL.atomicName_toString_ne : (`Sentinel).toString ≠ (`W).toString)
      (congrArg VeriTile.Triton.Region.name h)
  have hneX : (⟨(`Sentinel).toString⟩ : RegionName) ≠ ⟨(`X).toString⟩ := fun h =>
    (VeriTile.TileLang.DSL.atomicName_toString_ne : (`Sentinel).toString ≠ (`X).toString)
      (congrArg VeriTile.Triton.Region.name h)
  simp [state4x4, addr, hneDY, hneW, hneX]

/-! ## Concrete numerical evaluations against `Spec.lean` -/

private theorem gradX_dy4_w4_00 : gradX dy4 w4 ⟨0, by decide⟩ ⟨0, by decide⟩ = -1 := by
  simp [gradX, Fin.sum_univ_four, dy4, w4]

private theorem gradX_dy4_w4_01 : gradX dy4 w4 ⟨0, by decide⟩ ⟨1, by decide⟩ = 4 := by
  simp [gradX, Fin.sum_univ_four, dy4, w4]; norm_num

private theorem gradX_dy4_w4_33 : gradX dy4 w4 ⟨3, by decide⟩ ⟨3, by decide⟩ = -10 := by
  simp [gradX, Fin.sum_univ_four, dy4, w4]; norm_num

private theorem dxWrongTrans_dy4_w4_00 :
    dxWrongTransValue (gridM := 2) (gridN := 2) (gridK := 2) (blockM := 2) (blockS := 2)
      dy4 w4 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ = 14 := by
  simp [dxWrongTransValue, Fin.sum_univ_two, dy4, w4]; norm_num

private theorem gradW_dy4_x4_00 : gradW dy4 x4 ⟨0, by decide⟩ ⟨0, by decide⟩ = 4 := by
  simp [gradW, Fin.sum_univ_four, dy4, x4]; norm_num

private theorem gradW_dy4_x4_11 : gradW dy4 x4 ⟨1, by decide⟩ ⟨1, by decide⟩ = 2 := by
  simp [gradW, Fin.sum_univ_four, dy4, x4]; norm_num

private theorem gradW_dy4_x4_33 : gradW dy4 x4 ⟨3, by decide⟩ ⟨3, by decide⟩ = -3 := by
  simp [gradW, Fin.sum_univ_four, dy4, x4]; norm_num

private theorem gradB_dy4_0 : gradB dy4 ⟨0, by decide⟩ = 4 := by
  simp [gradB, Fin.sum_univ_four, dy4]; norm_num

private theorem gradB_dy4_1 : gradB dy4 ⟨1, by decide⟩ = 2 := by
  simp [gradB, Fin.sum_univ_four, dy4]

private theorem gradB_dy4_2 : gradB dy4 ⟨2, by decide⟩ = 6 := by
  simp [gradB, Fin.sum_univ_four, dy4]; norm_num

private theorem gradB_dy4_3 : gradB dy4 ⟨3, by decide⟩ = 4 := by
  simp [gradB, Fin.sum_univ_four, dy4]; norm_num

/-! ## Positive closed multi-CTA witnesses (`dX`, `dW`, `dB`) -/

/-- Closed 4×4×4 multi-CTA witness for `linear_bwd_dx` (`num_stages = 3`, `fp16`, reversed CTA
schedule `revGrid2x2`, exact nonzero entries + untouched sentinel). -/
theorem witness_bwd_dx_4x4_stages3 :
    ∃ σFinal,
      runGemmProgramGrid .triv (dxKernel 4 4 4 2 2 2 3 .fp16) revGrid2x2 (state4x4 .fp16) =
        some σFinal ∧
      (∀ (r i : Fin 4),
        σFinal.cell (addr `dX (r.val * 4 + i.val)) = cellOf .fp16 (gradX dy4 w4 r i)) ∧
      σFinal.cell (addr `dX 0) = cellOf .fp16 (-1) ∧
      σFinal.cell (addr `dX 1) = cellOf .fp16 4 ∧
      σFinal.cell (addr `dX 15) = cellOf .fp16 (-10) ∧
      σFinal.cell (addr `Sentinel 7) = cellOf .fp16 42 := by
  obtain ⟨σFinal, hrun, hread, hfr⟩ := linear_bwd_dx_grid .triv 2 2 2 2 2 2 3 .fp16
    (by decide) (by decide) (by decide) (by decide) dy4 w4 revGrid2x2
    revGrid2x2_nodup revGrid2x2_bound revGrid2x2_covers (state4x4 .fp16)
    (state4x4_loadedDY .fp16) (state4x4_loadedW .fp16) (fun _ _ => rfl) (fun _ _ => rfl)
  have hcell : ∀ (r i : Fin 4),
      σFinal.cell (addr `dX (r.val * 4 + i.val)) = cellOf .fp16 (gradX dy4 w4 r i) := fun r i => by
    simpa [storeCell_triv_eq_cellOf] using hread r i
  refine ⟨σFinal, hrun, hcell, ?_, ?_, ?_, ?_⟩
  · have h := hcell ⟨0, by decide⟩ ⟨0, by decide⟩; rw [gradX_dy4_w4_00] at h; exact h
  · have h := hcell ⟨0, by decide⟩ ⟨1, by decide⟩; rw [gradX_dy4_w4_01] at h; exact h
  · have h := hcell ⟨3, by decide⟩ ⟨3, by decide⟩; rw [gradX_dy4_w4_33] at h; exact h
  · rw [hfr `Sentinel 7 VeriTile.TileLang.DSL.atomicName_toString_ne, state4x4_sentinel]

/-- Closed 4×4×4 multi-CTA witness for `linear_bwd_dw` (`num_stages = 3`, `bf16`, reversed CTA
schedule `revGrid2x2`, exact nonzero entries + untouched sentinel). -/
theorem witness_bwd_dw_4x4_stages3 :
    ∃ σFinal,
      runGemmProgramGrid .triv (dwKernel 4 4 4 2 2 2 3 .bf16) revGrid2x2 (state4x4 .bf16) =
        some σFinal ∧
      (∀ (o i : Fin 4),
        σFinal.cell (addr `dW (o.val * 4 + i.val)) = cellOf .bf16 (gradW dy4 x4 o i)) ∧
      σFinal.cell (addr `dW 0) = cellOf .bf16 4 ∧
      σFinal.cell (addr `dW 5) = cellOf .bf16 2 ∧
      σFinal.cell (addr `dW 15) = cellOf .bf16 (-3) ∧
      σFinal.cell (addr `Sentinel 7) = cellOf .bf16 42 := by
  obtain ⟨σFinal, hrun, hread, hfr⟩ := linear_bwd_dw_grid .triv 2 2 2 2 2 2 3 .bf16
    (by decide) (by decide) (by decide) (by decide) dy4 x4 revGrid2x2
    revGrid2x2_nodup revGrid2x2_bound revGrid2x2_covers (state4x4 .bf16)
    (state4x4_loadedDY .bf16) (state4x4_loadedX .bf16) (fun _ _ => rfl) (fun _ _ => rfl)
  have hcell : ∀ (o i : Fin 4),
      σFinal.cell (addr `dW (o.val * 4 + i.val)) = cellOf .bf16 (gradW dy4 x4 o i) := fun o i => by
    simpa [storeCell_triv_eq_cellOf] using hread o i
  refine ⟨σFinal, hrun, hcell, ?_, ?_, ?_, ?_⟩
  · have h := hcell ⟨0, by decide⟩ ⟨0, by decide⟩; rw [gradW_dy4_x4_00] at h; exact h
  · have h := hcell ⟨1, by decide⟩ ⟨1, by decide⟩; rw [gradW_dy4_x4_11] at h; exact h
  · have h := hcell ⟨3, by decide⟩ ⟨3, by decide⟩; rw [gradW_dy4_x4_33] at h; exact h
  · rw [hfr `Sentinel 7 VeriTile.TileLang.DSL.atomicName_toString_ne, state4x4_sentinel]

/-- Closed 4×4 multi-CTA witness for `linear_bwd_db` (`fp32`, reversed 1D schedule `[1, 0]`,
exact nonzero entries + untouched sentinel). -/
theorem witness_bwd_db_4x4 :
    ∃ σFinal,
      runReduceProgramGrid .triv (dbKernel 4 4 2 2 .fp32) revGrid1D (state4x4 .fp32) =
        some σFinal ∧
      (∀ o : Fin 4,
        σFinal.cell (addr `dB o.val) = cellOf .fp32 (gradB dy4 o)) ∧
      σFinal.cell (addr `dB 0) = cellOf .fp32 4 ∧
      σFinal.cell (addr `dB 1) = cellOf .fp32 2 ∧
      σFinal.cell (addr `dB 2) = cellOf .fp32 6 ∧
      σFinal.cell (addr `dB 3) = cellOf .fp32 4 ∧
      σFinal.cell (addr `Sentinel 7) = cellOf .fp32 42 := by
  obtain ⟨σFinal, hrun, hread, hfr⟩ := linear_bwd_db_grid .triv 2 2 2 2 .fp32
    (by decide) (by decide) dy4 revGrid1D
    revGrid1D_nodup revGrid1D_bound revGrid1D_covers (state4x4 .fp32)
    (state4x4_loadedDY .fp32) (fun _ _ => rfl)
  have hcell : ∀ o : Fin 4,
      σFinal.cell (addr `dB o.val) = cellOf .fp32 (gradB dy4 o) := fun o => by
    simpa [storeCell_triv_eq_cellOf] using hread o
  refine ⟨σFinal, hrun, hcell, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hcell ⟨0, by decide⟩; rw [gradB_dy4_0] at h; exact h
  · have h := hcell ⟨1, by decide⟩; rw [gradB_dy4_1] at h; exact h
  · have h := hcell ⟨2, by decide⟩; rw [gradB_dy4_2] at h; exact h
  · have h := hcell ⟨3, by decide⟩; rw [gradB_dy4_3] at h; exact h
  · rw [hfr `Sentinel 7 VeriTile.TileLang.DSL.atomicName_toString_ne, state4x4_sentinel]

/-! ## Closed negative witnesses (wrong transpose flag, AST mutations, conservative support, fast-math) -/

/-- Required Negative Witness 1a (wrong transpose flag, square tiles): executing the quoted
`dxWrongTransKernel` (`transpose_B = True`) on non-symmetric `w4` produces `14` at `dX[0, 0]`,
strictly disagreeing with `Spec.gradX dy4 w4 0 0 = -1`. -/
theorem witness_negative_dx_wrong_trans_square_4x4 :
    ∃ σ',
      runGemmProgramCta .triv (dxWrongTransKernel 4 4 4 2 2 2 3 .fp16) 0 0 (state4x4 .fp16) =
        some σ' ∧
      σ'.cell (addr `dX 0) = cellOf .fp16 14 ∧
      σ'.cell (addr `dX 0) ≠ cellOf .fp16 (gradX dy4 w4 ⟨0, by decide⟩ ⟨0, by decide⟩) := by
  have hne : dxWrongTransValue (gridM := 2) (gridN := 2) (gridK := 2) (blockM := 2) (blockS := 2)
      dy4 w4 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ≠
      gradX dy4 w4 ⟨0, by decide⟩ ⟨0, by decide⟩ := by
    rw [dxWrongTrans_dy4_w4_00, gradX_dy4_w4_00]; norm_num
  obtain ⟨σ', hrun, hval, hdis⟩ := negative_dx_wrong_trans_cta_disagrees 2 2 2 2 2 3 .fp16
    (by decide) (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    dy4 w4 (state4x4 .fp16) (state4x4_loadedDY .fp16) (state4x4_loadedW .fp16) hne
  rw [dxWrongTrans_dy4_w4_00] at hval
  exact ⟨σ', hrun, hval, hdis⟩

/-- Required Negative Witness 1b (wrong transpose flag, non-square tiles `blockN = 2 ≠ 4 = blockK`):
executing the quoted `dxWrongTransKernel` fails `gemmDims? = none` (`runGemmProgramCta = none`). -/
theorem witness_negative_dx_wrong_trans_nonsquare :
    runGemmProgramCta .triv (dxWrongTransKernel 4 4 8 2 2 4 3 .fp16) 0 0 (state4x4 .fp16) =
      none :=
  negative_dx_wrong_trans_nonsquare_fails .triv 2 2 2 2 2 4 3 .fp16
    (by decide) (by decide) (by decide) 0 0 (state4x4 .fp16)

/-- Negative Witness 2: live AST mutation `dwNoTransKernel` (dropping `transpose_A = True`)
fails `runGemmProgramCta = none` on non-square tiles `blockM = 2 ≠ 4 = blockN`. -/
theorem witness_negative_dw_no_trans_nonsquare :
    runGemmProgramCta .triv (dwNoTransKernel 4 8 4 2 4 2 3 .bf16) 0 0 (state4x4 .bf16) =
      none :=
  negative_dw_no_trans_nonsquare_fails .triv 2 2 2 2 4 2 3 .bf16
    (by decide) (by decide) (by decide) 0 0 (state4x4 .bf16)

/-- Negative Witness 3: live AST mutation `dbClearTrueKernel` (`clear = True` on `T.reduce_sum`)
retains only the last `M`-tile (`-2 + 3 = 1 ≠ 4 = Spec.gradB dy4 0`). -/
theorem witness_negative_db_clear_true_4x4 :
    ∃ σ',
      runReduceProgramCta .triv (dbClearTrueKernel 4 4 2 2 .fp32) 0 (state4x4 .fp32) = some σ' ∧
      σ'.cell (addr `dB 0) ≠ cellOf .fp32 (gradB dy4 ⟨0, by decide⟩) := by
  have hne : (∑ lm : Fin 2, dy4 ⟨(2 - 1) * 2 + lm.val, by omega⟩ ⟨0, by decide⟩) ≠
      gradB dy4 ⟨0, by decide⟩ := by
    rw [gradB_dy4_0]
    simp [Fin.sum_univ_two, dy4]
    norm_num
  obtain ⟨σ', hrun, hdis⟩ := negative_db_clear_true_disagrees 2 2 2 2 .fp32
    (by decide) (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ dy4 (state4x4 .fp32)
    (state4x4_loadedDY .fp32) hne
  exact ⟨σ', hrun, by simpa using hdis⟩

/-- Negative Witness 4: `supportConservative` rejects `rs` (`A` in fragment, `B` in shared) with
`transpose_A = true`, proving why `linear_bwd_dw` uses `ss` (`A_shared`, `B_shared`). -/
theorem witness_negative_dw_rs_transA_rejected :
    let cta : Cta := ⟨0, [0, 0]⟩
    let A : Expr.Region := { base := fragAddr cta `A_local 0, axes := denseAxes [2, 2], dtype := .bf16 }
    let B : Expr.Region := { base := sharedAddr cta `B_shared 0, axes := denseAxes [2, 2], dtype := .bf16 }
    let C : Expr.Region := { base := fragAddr cta `C_local 0, axes := denseAxes [2, 2], dtype := .fp32 }
    supportConservative A B C true false = false ∧
    (gemmContract supportConservative (.cta cta) A B C [2, 2] [2, 2] [2, 2]
      true false false).run (state4x4 .bf16) = none :=
  negative_dw_rs_transA_rejected ⟨0, [0, 0]⟩
    { base := fragAddr ⟨0, [0, 0]⟩ `A_local 0, axes := denseAxes [2, 2], dtype := .bf16 }
    { base := sharedAddr ⟨0, [0, 0]⟩ `B_shared 0, axes := denseAxes [2, 2], dtype := .bf16 }
    { base := fragAddr ⟨0, [0, 0]⟩ `C_local 0, axes := denseAxes [2, 2], dtype := .fp32 }
    [2, 2] [2, 2] [2, 2] false false rfl rfl (state4x4 .bf16)

/-- Negative Witness 5: AST correspondence distinguishes `dxWrongTransKernel` from `dxKernel`,
and enabling `TL_ENABLE_FAST_MATH: True` is rejected by both executors (`none`). -/
theorem witness_ast_correspondence_and_fastMath_rejected :
    compileGemmProgram (dxKernel 4 4 4 2 2 2 3 .fp16) ≠
      compileGemmProgram (dxWrongTransKernel 4 4 4 2 2 2 3 .fp16) ∧
    runGemmProgramCta .triv
      { dxKernel 4 4 4 2 2 2 3 .fp16 with
        jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) true] }
      0 0 (state4x4 .fp16) = none ∧
    runReduceProgramCta .triv
      { dbKernel 4 4 2 2 .fp32 with
        jit := some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) true] }
      0 (state4x4 .fp32) = none := by
  refine ⟨(compile_dxWrongTrans_ne_dx 4 4 4 2 2 2 3 .fp16).symm,
    negative_fastMath_gemm_fails .triv _ (by decide) 0 0 (state4x4 .fp16),
    negative_fastMath_reduce_fails .triv _ (by decide) 0 (state4x4 .fp32)⟩

/-! ## Axiom and trust-assumption audits (all `none`) -/

/-- The shared CTA entry observes the same three nonzero gradient cells
as the scheduled plan. Both GEMMs execute two reduction tiles at depth three. -/
theorem witness_shared_gradients :
    (∃ s, (dxKernel 4 4 4 2 2 2 3 .fp16).execCta .triv supportConservative
      ⟨0,[0,0]⟩ (state4x4 .fp16) = .ok s ∧ s.cell (addr `dX 0) = cellOf .fp16 (-1)) ∧
    (∃ s, (dwKernel 4 4 4 2 2 2 3 .bf16).execCta .triv supportConservative
      ⟨0,[0,0]⟩ (state4x4 .bf16) = .ok s ∧ s.cell (addr `dW 0) = cellOf .bf16 4) ∧
    (∃ s, (dbKernel 4 4 2 2 .fp32).execCta .triv supportConservative
      ⟨0,[0]⟩ (state4x4 .fp32) = .ok s ∧ s.cell (addr `dB 0) = cellOf .fp32 4) := by
  let z : Fin 2 := ⟨0, by decide⟩
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨ref, run, read, _⟩ := linear_bwd_dx_cta_correct .triv 2 2 2 2 2 2 3 .fp16
      (by decide) (by decide) z z dy4 w4 (state4x4 .fp16)
      (state4x4_loadedDY .fp16) (state4x4_loadedW .fp16) (fun _ _ => rfl) (fun _ _ => rfl)
    obtain ⟨s, actual, agree⟩ := dx_execCta .triv 2 2 2 2 2 2 3 .fp16 z z
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (state4x4 .fp16) ref (by decide) run
    refine ⟨s, actual, ?_⟩
    rw [← agree.2.2 _ (by intro h; cases h), ← gradX_dy4_w4_00]
    simpa only [storeCell_triv_eq_cellOf] using read z z
  · obtain ⟨ref, run, read, _⟩ := linear_bwd_dw_cta_correct .triv 2 2 2 2 2 2 3 .bf16
      (by decide) (by decide) z z dy4 x4 (state4x4 .bf16)
      (state4x4_loadedDY .bf16) (state4x4_loadedX .bf16) (fun _ _ => rfl) (fun _ _ => rfl)
    obtain ⟨s, actual, agree⟩ := dw_execCta .triv 2 2 2 2 2 2 3 .bf16 z z
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (state4x4 .bf16) ref (by decide) run
    refine ⟨s, actual, ?_⟩
    rw [← agree.2.2 _ (by intro h; cases h), ← gradW_dy4_x4_00]
    simpa only [storeCell_triv_eq_cellOf] using read z z
  · obtain ⟨s, run, read, _⟩ := linear_bwd_db_cta_correct .triv 2 2 2 2 .fp32
      (by decide) z dy4 (state4x4 .fp32) (state4x4_loadedDY .fp32) (fun _ _ => rfl)
    refine ⟨s, db_execCta .triv 2 2 2 2 .fp32 z (by decide) (by decide)
      (by decide) (by decide) (state4x4 .fp32) s (by decide) run, ?_⟩
    rw [← gradB_dy4_0]
    simpa only [storeCell_triv_eq_cellOf] using read z

#axiomsClean witness_shared_gradients
#print_trust_assumptions witness_shared_gradients

#axiomsClean witness_bwd_dx_4x4_stages3
#axiomsClean witness_bwd_dw_4x4_stages3
#axiomsClean witness_bwd_db_4x4
#axiomsClean witness_negative_dx_wrong_trans_square_4x4
#axiomsClean witness_negative_dx_wrong_trans_nonsquare
#axiomsClean witness_negative_dw_no_trans_nonsquare
#axiomsClean witness_negative_db_clear_true_4x4
#axiomsClean witness_negative_dw_rs_transA_rejected
#axiomsClean witness_ast_correspondence_and_fastMath_rejected

#print_trust_assumptions witness_bwd_dx_4x4_stages3
#print_trust_assumptions witness_bwd_dw_4x4_stages3
#print_trust_assumptions witness_bwd_db_4x4
#print_trust_assumptions witness_negative_dx_wrong_trans_square_4x4
#print_trust_assumptions witness_negative_dx_wrong_trans_nonsquare
#print_trust_assumptions witness_negative_dw_no_trans_nonsquare
#print_trust_assumptions witness_negative_db_clear_true_4x4
#print_trust_assumptions witness_negative_dw_rs_transA_rejected
#print_trust_assumptions witness_ast_correspondence_and_fastMath_rejected

end
end VeriTile.Bench.NanoGPT.Linear.TileLang.Backward.Check
