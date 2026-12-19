import bench.nanogpt.linear.tilelang.Forward.Correct

/-!
# Closed Concrete Witnesses for NanoGPT Linear Forward (TileLang)

Ticket #204 (`[K-N.7] Linear, TileLang: forward`).
Every witness in this file is completely closed (zero region-name hypotheses, zero
unverified premises, zero `sorry`) and audited with `#axiomsClean` and
`#print_trust_assumptions` (all `none`).

Covered concrete witnesses:
1. `witness_forward_bias_4x4_stages3`: 4×4×4 multi-CTA (`2×2` CTAs), multi-K-tile
   (`2` K-tiles of `blockM = blockN = blockK = 2`), `num_stages = 3`, `fp16` storage
   with `fp32` accumulation, WITH bias under non-canonical reverse CTA schedule,
   verifying `Y = Spec.forward` and sentinel frame preservation.
2. `witness_forward_nobias_4x4_stages3`: 4×4×4 multi-CTA, multi-K-tile, `num_stages = 3`,
   `bf16` storage, WITHOUT bias, verifying `Y = Spec.forward` and `B` untouched.
3. `witness_forward_rs_nobias_4x4`: 4×4×4 multi-CTA, multi-K-tile `rs` (`A_local`
   fragment, `B_shared` shared, `transpose_A = false`, `transpose_B = true`, `fp32`),
   verifying `supportConservative = true`, `Y = Spec.forward`, and sentinel frame.
4. `witness_negative_supportConservative_rejects_sr_rr_rsTransA`: closed negative control
   proving `supportConservative = false` and `gemmContract.run = none` for `sr`, `rr`,
   and `rs` with `transpose_A = true`.
5. `witness_negative_nobias_vs_biased`: omitting bias disagrees with biased `Spec.forward`.
6. `witness_negative_truncated_k_tiles`: running 1 of 2 K-tiles disagrees with `Spec.forward`.
7. `witness_negative_untransposed_w`: `transpose_B = false` (`X @ W`) disagrees with
   `Spec.forward` (`X @ W^T`) on a non-symmetric 2×2 matrix (`1 ≠ 11`).
8. `witness_negative_pipeline_stage110`: invalid pipeline stage `[1, 1, 0]` fails the
   A5.8 commutation obligation at `num_stages = 3`.
-/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Forward.Check

open VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr VeriTile.TileLang.EraseGemm
open VeriTile.NanoGPT.Linear
open VeriTile.Bench.NanoGPT.Linear.TileLang.Forward

noncomputable section

/-! ## Concrete 4×4×4 non-symmetric inputs and `DistState` -/

def x4 : Matrix 4 4 := fun r k =>
  match r.val, k.val with
  | 0, 0 => 1  | 0, 1 => 2  | 0, 2 => -1 | 0, 3 => 3
  | 1, 0 => 2  | 1, 1 => -1 | 1, 2 => 4  | 1, 3 => 1
  | 2, 0 => -2 | 2, 1 => 0  | 2, 2 => 3  | 2, 3 => 2
  | _, 0 => 3  | _, 1 => 1  | _, 2 => 0  | _, _ => -2

def w4 : Matrix 4 4 := fun o k =>
  match o.val, k.val with
  | 0, 0 => 2  | 0, 1 => -1 | 0, 2 => 1  | 0, 3 => 1
  | 1, 0 => -1 | 1, 1 => 3  | 1, 2 => 2  | 1, 3 => -2
  | 2, 0 => 1  | 2, 1 => 1  | 2, 2 => 2  | 2, 3 => 3
  | _, 0 => 0  | _, 1 => -2 | _, 2 => 1  | _, _ => 4

def b4 : Fin 4 → ℝ := fun o =>
  match o.val with
  | 0 => 5
  | 1 => -3
  | 2 => 7
  | _ => 2

/-- Non-canonical reversed 2×2 CTA launch schedule `[(1,1), (1,0), (0,1), (0,0)]`. -/
def revGrid2x2 : List (Fin 2 × Fin 2) :=
  [(⟨1, by decide⟩, ⟨1, by decide⟩),
   (⟨1, by decide⟩, ⟨0, by decide⟩),
   (⟨0, by decide⟩, ⟨1, by decide⟩),
   (⟨0, by decide⟩, ⟨0, by decide⟩)]

private theorem revGrid2x2_nodup : revGrid2x2.Nodup := by decide

private theorem revGrid2x2_covers : ∀ p : Fin 2 × Fin 2, p ∈ revGrid2x2 := by
  rintro ⟨bx, by_⟩
  fin_cases bx <;> fin_cases by_ <;> decide

/-- Concrete initial `DistState` holding `X : 4×4`, `W : 4×4`, `B : 4` at dtype `d`, plus
a sentinel cell `Sentinel[7] = 42`. -/
def state4x4 (d : LinearDType) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if h : p.space = .global 0 then
        if p.region = ⟨(`X).toString⟩ then
          if h16 : p.offset < 16 then
            cellOf d (x4 ⟨p.offset / 4, by omega⟩ ⟨p.offset % 4, by omega⟩)
          else cellOf d 0
        else if p.region = ⟨(`W).toString⟩ then
          if h16 : p.offset < 16 then
            cellOf d (w4 ⟨p.offset / 4, by omega⟩ ⟨p.offset % 4, by omega⟩)
          else cellOf d 0
        else if p.region = ⟨(`B).toString⟩ then
          if h4 : p.offset < 4 then
            cellOf d (b4 ⟨p.offset, h4⟩)
          else cellOf d 0
        else if p.region = ⟨(`Sentinel).toString⟩ && p.offset == 7 then
          cellOf d 42
        else cellOf d 0
      else cellOf d 0 }

private theorem state4x4_loadedX (d : LinearDType) :
    LoadedX (gridM := 2) (numKTiles := 2) (blockM := 2) (blockK := 2) d x4 (state4x4 d) := by
  intro r k
  have h16 : r.val * 4 + k.val < 16 := by omega
  have hdiv : (r.val * 4 + k.val) / 4 = r.val := by
    simpa [Nat.mul_comm] using Nat.mul_add_div (by decide : 0 < 4) r.val k.val |>.trans
      (by simp [Nat.div_eq_of_lt k.isLt])
  have hmod : (r.val * 4 + k.val) % 4 = k.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  simp only [state4x4, addr, ↓reduceDIte, ↓reduceIte, h16]
  congr 1
  exact congrArg₂ x4 (Fin.ext hdiv) (Fin.ext hmod)

private theorem state4x4_loadedW (d : LinearDType) :
    LoadedW (gridN := 2) (numKTiles := 2) (blockN := 2) (blockK := 2) d w4 (state4x4 d) := by
  intro o k
  have h16 : o.val * 4 + k.val < 16 := by omega
  have hneS : (`W).toString ≠ (`X).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hne : (⟨(`W).toString⟩ : RegionName) ≠ ⟨(`X).toString⟩ := fun h =>
    hneS (congrArg VeriTile.Triton.Region.name h)
  have hdiv : (o.val * 4 + k.val) / 4 = o.val := by
    simpa [Nat.mul_comm] using Nat.mul_add_div (by decide : 0 < 4) o.val k.val |>.trans
      (by simp [Nat.div_eq_of_lt k.isLt])
  have hmod : (o.val * 4 + k.val) % 4 = k.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  simp only [state4x4, addr, ↓reduceDIte, hne, ↓reduceIte, h16]
  congr 1
  exact congrArg₂ w4 (Fin.ext hdiv) (Fin.ext hmod)

private theorem state4x4_loadedB (d : LinearDType) :
    LoadedBias (gridN := 2) (blockN := 2) d (some b4) (state4x4 d) := by
  intro b hb o
  cases hb
  have hneXS : (`B).toString ≠ (`X).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hneWS : (`B).toString ≠ (`W).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hneX : (⟨(`B).toString⟩ : RegionName) ≠ ⟨(`X).toString⟩ := fun h =>
    hneXS (congrArg VeriTile.Triton.Region.name h)
  have hneW : (⟨(`B).toString⟩ : RegionName) ≠ ⟨(`W).toString⟩ := fun h =>
    hneWS (congrArg VeriTile.Triton.Region.name h)
  simp only [state4x4, addr, ↓reduceDIte, hneX, hneW, ↓reduceIte, o.isLt]

private theorem state4x4_sentinel (d : LinearDType) :
    (state4x4 d).cell (addr `Sentinel 7) = cellOf d 42 := by
  have hneXS : (`Sentinel).toString ≠ (`X).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hneWS : (`Sentinel).toString ≠ (`W).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hneBS : (`Sentinel).toString ≠ (`B).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hneX : (⟨(`Sentinel).toString⟩ : RegionName) ≠ ⟨(`X).toString⟩ := fun h =>
    hneXS (congrArg VeriTile.Triton.Region.name h)
  have hneW : (⟨(`Sentinel).toString⟩ : RegionName) ≠ ⟨(`W).toString⟩ := fun h =>
    hneWS (congrArg VeriTile.Triton.Region.name h)
  have hneB : (⟨(`Sentinel).toString⟩ : RegionName) ≠ ⟨(`B).toString⟩ := fun h =>
    hneBS (congrArg VeriTile.Triton.Region.name h)
  simp [state4x4, addr, hneX, hneW, hneB]

/-! ## Positive closed witnesses (`ss` with bias, `ss` without bias, `rs` without bias) -/

/-- Closed 4×4×4 multi-CTA, multi-K-tile forward witness WITH bias (`num_stages = 3`, `fp16`,
reversed CTA schedule `revGrid2x2`, sentinel preserved). -/
theorem witness_forward_bias_4x4_stages3 :
    ∃ σFinal,
      runLinearGridPipelined .triv 2 2 2 2 2 2 3 .fp16 true revGrid2x2 (state4x4 .fp16) =
        some σFinal ∧
      (∀ (r o : Fin 4),
        σFinal.cell (addr `Y (r.val * 4 + o.val)) = cellOf .fp16 (forward x4 w4 (some b4) r o)) ∧
      σFinal.cell (addr `Sentinel 7) = cellOf .fp16 42 := by
  obtain ⟨σFinal, hrun, hY, hfr⟩ :=
    linear_forward_grid .triv 2 2 2 2 2 2 3 .fp16 (by decide) (by decide) (by decide) (by decide)
      true (some b4) rfl x4 w4 revGrid2x2 revGrid2x2_nodup revGrid2x2_covers (state4x4 .fp16)
      (state4x4_loadedX .fp16) (state4x4_loadedW .fp16) (state4x4_loadedB .fp16)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ _ => rfl)
  refine ⟨σFinal, hrun, fun r o => by rw [hY r o, storeCell_triv_eq_cellOf], ?_⟩
  rw [hfr `Sentinel 7 (fun _ _ => addr_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne)]
  exact state4x4_sentinel .fp16

/-- Closed 4×4×4 multi-CTA, multi-K-tile forward witness WITHOUT bias (`num_stages = 3`, `bf16`,
canonical schedule, `B` untouched). -/
theorem witness_forward_nobias_4x4_stages3 :
    ∃ σFinal,
      runLinearGridPipelined .triv 2 2 2 2 2 2 3 .bf16 false (canonicalGrid 2 2) (state4x4 .bf16) =
        some σFinal ∧
      (∀ (r o : Fin 4),
        σFinal.cell (addr `Y (r.val * 4 + o.val)) = cellOf .bf16 (forward x4 w4 none r o)) ∧
      (∀ o : Fin 4, σFinal.cell (addr `B o.val) = cellOf .bf16 (b4 o)) := by
  obtain ⟨σFinal, hrun, hY, hfr⟩ :=
    linear_forward_grid_canonical .triv 2 2 2 2 2 2 3 .bf16 (by decide) (by decide)
      (by decide) (by decide) false none rfl x4 w4 (state4x4 .bf16)
      (state4x4_loadedX .bf16) (state4x4_loadedW .bf16) (fun _ h => by cases h)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => by cases h)
  refine ⟨σFinal, hrun, fun r o => by rw [hY r o, storeCell_triv_eq_cellOf], fun o => ?_⟩
  rw [hfr `B o.val (fun _ _ => addr_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne)]
  exact state4x4_loadedB .bf16 b4 rfl o

/-- Closed 4×4×4 multi-CTA, multi-K-tile `rs` (`A_local` fragment, `B_shared` shared,
`transpose_A = false`, `transpose_B = true`, `fp32`) witness under reversed schedule. -/
theorem witness_forward_rs_nobias_4x4 :
    supportConservative (fragA 2 2 .fp32 0 0) (sharedBRs 2 2 .fp32 0 0) (accumC 2 2 0 0) false true = true ∧
    ∃ σFinal,
      runLinearRsGrid .triv 2 2 2 2 2 2 .fp32 revGrid2x2 (state4x4 .fp32) = some σFinal ∧
      (∀ (r o : Fin 4),
        σFinal.cell (addr `Y (r.val * 4 + o.val)) = cellOf .fp32 (forward x4 w4 none r o)) ∧
      σFinal.cell (addr `Sentinel 7) = cellOf .fp32 42 := by
  obtain ⟨σFinal, hrun, hY, hfr⟩ :=
    linear_rs_grid .triv 2 2 2 2 2 2 .fp32 (by decide) (by decide)
      x4 w4 revGrid2x2 revGrid2x2_nodup revGrid2x2_covers (state4x4 .fp32)
      (state4x4_loadedX .fp32) (state4x4_loadedW .fp32) (fun _ _ => rfl)
  refine ⟨linear_rs_supportConservative (linearCta 0 0) _ _ _ rfl rfl true,
    σFinal, hrun, fun r o => by rw [hY r o, storeCell_triv_eq_cellOf], ?_⟩
  rw [hfr `Sentinel 7 (fun _ _ => addr_ne_of_region VeriTile.TileLang.DSL.atomicName_toString_ne)]
  exact state4x4_sentinel .fp32

/-! ## Closed negative-control witnesses -/

/-- Closed negative control: `supportConservative` rejects `sr`, `rr`, and `rs` with
`transpose_A = true`, and every one fails `gemmContract.run = none`. -/
theorem witness_negative_supportConservative_rejects_sr_rr_rsTransA :
    let cta := linearCta 0 0
    let sA : Expr.Region := { base := sharedAddr cta `A_shared 0, axes := denseAxes [2, 2], dtype := .fp16 }
    let rA : Expr.Region := fragA 2 2 .fp16 0 0
    let sB : Expr.Region := sharedBRs 2 2 .fp16 0 0
    let rB : Expr.Region := { base := fragAddr cta `B_local 0, axes := denseAxes [2, 2], dtype := .fp16 }
    let rC : Expr.Region := accumC 2 2 0 0
    let σ := state4x4 .fp16
    (supportConservative sA rB rC false true = false ∧
      (gemmContract supportConservative (.cta cta) sA rB rC [2, 2] [2, 2] [2, 2] false true false).run σ = none) ∧
    (supportConservative rA rB rC false true = false ∧
      (gemmContract supportConservative (.cta cta) rA rB rC [2, 2] [2, 2] [2, 2] false true false).run σ = none) ∧
    (supportConservative rA sB rC true true = false ∧
      (gemmContract supportConservative (.cta cta) rA sB rC [2, 2] [2, 2] [2, 2] true true false).run σ = none) :=
  ⟨negative_sr_rejected (linearCta 0 0) _ _ _ [2, 2] [2, 2] [2, 2] false true false rfl rfl (state4x4 .fp16),
   negative_rr_rejected (linearCta 0 0) _ _ _ [2, 2] [2, 2] [2, 2] false true false rfl rfl (state4x4 .fp16),
   negative_rs_transA_rejected (linearCta 0 0) _ _ _ [2, 2] [2, 2] [2, 2] true false rfl rfl (state4x4 .fp16)⟩

/-- Closed negative control: running `linear_forward_nobias` on `state4x4` disagrees with
`Spec.forward x4 w4 (some b4) 0 0` because `b4 0 = 5 ≠ 0`. -/
theorem witness_negative_nobias_vs_biased :
    ∃ σFinal,
      runLinearGridPipelined .triv 2 2 2 2 2 2 3 .fp16 false (canonicalGrid 2 2) (state4x4 .fp16) =
        some σFinal ∧
      σFinal.cell (addr `Y 0) ≠ cellOf .fp16 (forward x4 w4 (some b4) 0 0) :=
  negative_nobias_disagrees_biased_spec 2 2 2 2 2 2 3 .fp16 (by decide) (by decide)
    (by decide) (by decide) x4 w4 b4 0 0 (by simp [b4]) (state4x4 .fp16)
    (state4x4_loadedX .fp16) (state4x4_loadedW .fp16)

/-- Closed negative control: running only 1 of 2 K-tiles (`t = 1 < 2`) disagrees with
`Spec.forward x4 w4 none 0 0` (partial sum `0` vs full sum `2`). -/
theorem witness_negative_truncated_k_tiles :
    let cfg := linearGemmCfg 2 2 2 2 2 .fp16 0 0
    ∃ σ₁,
      cfg.runSerialLoop .triv supportConservative 1
        ((clearContract (.cta cfg.cta) cfg.accumC).run (state4x4 .fp16)) = some σ₁ ∧
      σ₁.cell (cfg.accumC.addrAt [0, 0]) ≠ ⟨.fp32, some (forward x4 w4 none 0 0)⟩ := by
  refine negative_truncated_k_tiles_disagrees 2 2 2 2 2 2 .fp16 1 (by decide) x4 w4
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ (state4x4 .fp16)
    (state4x4_loadedX .fp16) (state4x4_loadedW .fp16) ?_
  simp [forward, Fin.sum_univ_four, Fin.sum_univ_two, x4, w4]
  norm_num

/-- Closed negative control: `transpose_B = false` computes `X @ W = 1 ≠ 11 = X @ W^T`. -/
theorem witness_negative_untransposed_w :
    let x : Matrix 2 2 := fun r k => match r.val, k.val with
      | 0, 0 => 1 | 0, 1 => 2 | 1, 0 => 3 | _, _ => 4
    let w : Matrix 2 2 := fun o k => match o.val, k.val with
      | 0, 0 => 1 | 0, 1 => 5 | 1, 0 => 0 | _, _ => 1
    let cta : Cta := linearCta 0 0
    let sA : Expr.Region := { base := sharedAddr cta `A_shared 0, axes := denseAxes [2, 2], dtype := .fp16 }
    let sB : Expr.Region := { base := sharedAddr cta `B_shared 0, axes := denseAxes [2, 2], dtype := .fp16 }
    let rC : Expr.Region := accumC 2 2 0 0
    let σ : DistState :=
      { DistState.single default with
        cell := fun p =>
          if p = sA.addrAt [0, 0] then cellOf .fp16 (x 0 0)
          else if p = sA.addrAt [0, 1] then cellOf .fp16 (x 0 1)
          else if p = sA.addrAt [1, 0] then cellOf .fp16 (x 1 0)
          else if p = sA.addrAt [1, 1] then cellOf .fp16 (x 1 1)
          else if p = sB.addrAt [0, 0] then cellOf .fp16 (w 0 0)
          else if p = sB.addrAt [0, 1] then cellOf .fp16 (w 0 1)
          else if p = sB.addrAt [1, 0] then cellOf .fp16 (w 1 0)
          else if p = sB.addrAt [1, 1] then cellOf .fp16 (w 1 1)
          else ⟨.fp32, some 0⟩ }
    ∃ σ', (gemmContract supportConservative (.cta cta) sA sB rC [2, 2] [2, 2] [2, 2]
        false false true).run σ = some σ' ∧
      σ'.cell (rC.addrAt [0, 0]) = ⟨.fp32, some 1⟩ ∧
      forward x w none 0 0 = 11 ∧
      σ'.cell (rC.addrAt [0, 0]) ≠ ⟨.fp32, some (forward x w none 0 0)⟩ :=
  negative_untransposed_w_disagrees .fp16

/-- Closed negative control: delaying `T.copy` behind `T.gemm` (`stage = [1, 1, 0]`) fails
the A5.8 pipelining commutation obligation at `num_stages = 3`. -/
theorem witness_negative_pipeline_stage110 :
    Erase.ValidStageOrder 3 [0, 1, 2] [1, 1, 0] ∧
    ¬ ∀ x y, [x, y].Sublist (Erase.pipelineSteps 2 3 [0, 1, 2] [1, 1, 0]) →
      [y, x].Sublist (Erase.serialSteps 2 3) →
      Erase.Commutes (concreteGemmCfg.loopStep exactRounding supportConservative 3) x y :=
  negative_pipeline_stage110_fails 3

/-! ## Axiom and trust-assumption audits (all must print `none`) -/

#axiomsClean witness_forward_bias_4x4_stages3
#axiomsClean witness_forward_nobias_4x4_stages3
#axiomsClean witness_forward_rs_nobias_4x4
#axiomsClean witness_negative_supportConservative_rejects_sr_rr_rsTransA
#axiomsClean witness_negative_nobias_vs_biased
#axiomsClean witness_negative_truncated_k_tiles
#axiomsClean witness_negative_untransposed_w
#axiomsClean witness_negative_pipeline_stage110

#print_trust_assumptions witness_forward_bias_4x4_stages3
#print_trust_assumptions witness_forward_nobias_4x4_stages3
#print_trust_assumptions witness_forward_rs_nobias_4x4
#print_trust_assumptions witness_negative_supportConservative_rejects_sr_rr_rsTransA
#print_trust_assumptions witness_negative_nobias_vs_biased
#print_trust_assumptions witness_negative_truncated_k_tiles
#print_trust_assumptions witness_negative_untransposed_w
#print_trust_assumptions witness_negative_pipeline_stage110

end
end VeriTile.Bench.NanoGPT.Linear.TileLang.Forward.Check
