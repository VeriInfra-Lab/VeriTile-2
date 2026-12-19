import bench.nanogpt.layernorm.tilelang.Correct

/-!
# Closed Concrete Witnesses for NanoGPT LayerNorm (TileLang)

Ticket #202 (`[K-N.5] LayerNorm, TileLang: forward and backward`).
Every witness in this file is completely closed (zero region-name hypotheses, zero
unverified premises, zero `sorry`) and audited with `#axiomsClean` and
`#print_trust_assumptions` (all `none`).

Covered concrete witnesses:
1. `witness_forward_bias_grid`: 2-row × 2-feature multi-row forward WITH bias under
   reverse schedule `[1, 0]`, checking `Mean`, `Rstd`, `Y = affine`, and sentinel frame.
2. `witness_forward_nobias_grid`: 2-row × 2-feature multi-row forward WITHOUT bias,
   checking `Mean`, `Rstd`, `Y = affine`, and `B` untouched.
3. `witness_backwardX_grid`: 2-row × 2-feature multi-row backward `dx` under reverse
   schedule `[1, 0]`, checking `DX = inputGrad`, `HasDerivAt`, and sentinel frame.
4. `witness_backwardAffine_bias_grid` and `witness_backwardAffine_nobias_grid`:
   2-row × 2-feature multi-column `dgamma`/`dbeta` under reverse schedule `[1, 0]`.
5. `witness_forward_then_backward_2x2`: full composed `runForwardGrid` → `runBackwardXGrid`
   → `runBackwardAffineGrid` round-trip consuming saved `Mean` and `Rstd`.
6. `witness_negative_drop_mean_in_dx`, `witness_negative_stale_rstd`,
   `witness_negative_bessel_variance`: closed concrete negative-control witnesses.
-/

namespace VeriTile.Bench.NanoGPT.LayerNorm.Tile.Check

open VeriTile.Dist VeriTile.Triton VeriTile.TileLang
open VeriTile.Bench.NanoGPT.LayerNorm.Tile
open VeriTile.Bench.NanoGPT.LayerNorm

noncomputable section

local macro "name_ne" : tactic =>
  `(tactic| exact name_toString_ne (by decide) (by decide) (by decide) (by decide))

/-! ## Concrete 2×2 inputs and state -/

def x2x2 : Fin 2 → Row 2
  | ⟨0, _⟩ => ![-1, 1]
  | ⟨1, _⟩ => ![2, 4]

def dy2x2 : Fin 2 → Row 2
  | ⟨0, _⟩ => ![1, -2]
  | ⟨1, _⟩ => ![3, 1]

def w2 : Row 2 := ![2, 3]
def b2 : Row 2 := ![5, -1]

def revOrder2 : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]

private theorem revOrder2_nodup : revOrder2.Nodup := by
  decide

private theorem revOrder2_covers : ∀ i : Fin 2, i ∈ revOrder2 := by
  intro i; fin_cases i <;> simp [revOrder2]

/-- Concrete single-rank `DistState` holding `X`, `DY`, `W`, `B`, `Mean`, `Rstd`, and a
sentinel cell at `addr `Sentinel 7`. -/
def state2x2 : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some (x2x2 0 0))
      else if a = addr `X 1 then .of .fp32 (some (x2x2 0 1))
      else if a = addr `X 2 then .of .fp32 (some (x2x2 1 0))
      else if a = addr `X 3 then .of .fp32 (some (x2x2 1 1))
      else if a = addr `DY 0 then .of .fp32 (some (dy2x2 0 0))
      else if a = addr `DY 1 then .of .fp32 (some (dy2x2 0 1))
      else if a = addr `DY 2 then .of .fp32 (some (dy2x2 1 0))
      else if a = addr `DY 3 then .of .fp32 (some (dy2x2 1 1))
      else if a = addr `W 0 then .of .fp32 (some (w2 0))
      else if a = addr `W 1 then .of .fp32 (some (w2 1))
      else if a = addr `B 0 then .of .fp32 (some (b2 0))
      else if a = addr `B 1 then .of .fp32 (some (b2 1))
      else if a = addr `Mean 0 then .of .fp32 (some (mean (x2x2 0)))
      else if a = addr `Mean 1 then .of .fp32 (some (mean (x2x2 1)))
      else if a = addr `Rstd 0 then .of .fp32 (some (invStd (x2x2 0)))
      else if a = addr `Rstd 1 then .of .fp32 (some (invStd (x2x2 1)))
      else if a = addr `Sentinel 7 then .of .fp32 (some 42)
      else .of .fp32 (some 0) }

private theorem state2x2_numRanks : 0 < state2x2.numRanks := by
  decide

private theorem state2x2_X (r j : Fin 2) :
    state2x2.cell (addr `X (r.val * 2 + j.val)) = .of .fp32 (some (x2x2 r j)) := by
  fin_cases r <;> fin_cases j <;>
    simp [state2x2, addr_ne_of_offset (by decide : 1 ≠ 0),
      addr_ne_of_offset (by decide : 2 ≠ 0), addr_ne_of_offset (by decide : 2 ≠ 1),
      addr_ne_of_offset (by decide : 3 ≠ 0), addr_ne_of_offset (by decide : 3 ≠ 1),
      addr_ne_of_offset (by decide : 3 ≠ 2)]

private theorem state2x2_DY (r j : Fin 2) :
    state2x2.cell (addr `DY (r.val * 2 + j.val)) = .of .fp32 (some (dy2x2 r j)) := by
  fin_cases r <;> fin_cases j <;>
    simp [state2x2, addr_ne_of_region (by name_ne : (`DY).toString ≠ (`X).toString),
      addr_ne_of_offset (by decide : 1 ≠ 0),
      addr_ne_of_offset (by decide : 2 ≠ 0), addr_ne_of_offset (by decide : 2 ≠ 1),
      addr_ne_of_offset (by decide : 3 ≠ 0), addr_ne_of_offset (by decide : 3 ≠ 1),
      addr_ne_of_offset (by decide : 3 ≠ 2)]

private theorem state2x2_W (j : Fin 2) :
    state2x2.cell (addr `W j.val) = .of .fp32 (some (w2 j)) := by
  fin_cases j <;>
    simp [state2x2,
      addr_ne_of_region (by name_ne : (`W).toString ≠ (`X).toString),
      addr_ne_of_region (by name_ne : (`W).toString ≠ (`DY).toString),
      addr_ne_of_offset (by decide : 1 ≠ 0)]

private theorem state2x2_B (j : Fin 2) :
    state2x2.cell (addr `B j.val) = .of .fp32 (some (b2 j)) := by
  fin_cases j <;>
    simp [state2x2,
      addr_ne_of_region (by name_ne : (`B).toString ≠ (`X).toString),
      addr_ne_of_region (by name_ne : (`B).toString ≠ (`DY).toString),
      addr_ne_of_region (by name_ne : (`B).toString ≠ (`W).toString),
      addr_ne_of_offset (by decide : 1 ≠ 0)]

private theorem state2x2_Mean (r : Fin 2) :
    state2x2.cell (addr `Mean r.val) = .of .fp32 (some (mean (x2x2 r))) := by
  fin_cases r <;>
    simp [state2x2,
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`X).toString),
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`DY).toString),
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`W).toString),
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`B).toString),
      addr_ne_of_offset (by decide : 1 ≠ 0)]

private theorem state2x2_Rstd (r : Fin 2) :
    state2x2.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x2x2 r))) := by
  fin_cases r <;>
    simp [state2x2,
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`X).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`DY).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`W).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`B).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`Mean).toString),
      addr_ne_of_offset (by decide : 1 ≠ 0)]

private theorem state2x2_Sentinel :
    state2x2.cell (addr `Sentinel 7) = .of .fp32 (some 42) := by
  simp [state2x2,
    addr_ne_of_region (by name_ne : (`Sentinel).toString ≠ (`X).toString),
    addr_ne_of_region (by name_ne : (`Sentinel).toString ≠ (`DY).toString),
    addr_ne_of_region (by name_ne : (`Sentinel).toString ≠ (`W).toString),
    addr_ne_of_region (by name_ne : (`Sentinel).toString ≠ (`B).toString),
    addr_ne_of_region (by name_ne : (`Sentinel).toString ≠ (`Mean).toString),
    addr_ne_of_region (by name_ne : (`Sentinel).toString ≠ (`Rstd).toString)]

/-! ## Closed forward witnesses (with and without bias) -/

/-- Closed 2×2 forward LayerNorm witness WITH bias under non-canonical reverse schedule `[1, 0]`. -/
theorem witness_forward_bias_grid :
    ∃ sFinal, runForwardGrid .triv 2 2 true revOrder2 state2x2 = .ok sFinal ∧
      (∀ r : Fin 2, sFinal.cell (addr `Mean r.val) = .of .fp32 (some (mean (x2x2 r)))) ∧
      (∀ r : Fin 2, sFinal.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x2x2 r)))) ∧
      (∀ (r j : Fin 2), sFinal.cell (addr `Y (r.val * 2 + j.val)) =
        .of .fp32 (some (affine (x2x2 r) w2 (some b2) j))) ∧
      sFinal.cell (addr `Sentinel 7) = .of .fp32 (some 42) := by
  obtain ⟨sFinal, hRun, _, hM, hR, hY, hFrame⟩ :=
    forward_grid .triv 2 2 (by decide) (by decide) (by decide) rfl true (some b2) rfl
      x2x2 w2 revOrder2 revOrder2_nodup revOrder2_covers state2x2 state2x2_numRanks
      state2x2_X state2x2_W (fun b hb => by cases hb; exact state2x2_B)
  refine ⟨sFinal, hRun, hM, hR, hY, ?_⟩
  rw [hFrame `Sentinel 7
    (fun _ => addr_ne_of_region (by name_ne))
    (fun _ => addr_ne_of_region (by name_ne))
    (fun _ _ => addr_ne_of_region (by name_ne))]
  exact state2x2_Sentinel

/-- Closed 2×2 forward LayerNorm witness WITHOUT bias, verifying `B` is untouched. -/
theorem witness_forward_nobias_grid :
    ∃ sFinal, runForwardGrid .triv 2 2 false (List.finRange 2) state2x2 = .ok sFinal ∧
      (∀ r : Fin 2, sFinal.cell (addr `Mean r.val) = .of .fp32 (some (mean (x2x2 r)))) ∧
      (∀ r : Fin 2, sFinal.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x2x2 r)))) ∧
      (∀ (r j : Fin 2), sFinal.cell (addr `Y (r.val * 2 + j.val)) =
        .of .fp32 (some (affine (x2x2 r) w2 none j))) ∧
      (∀ j : Fin 2, sFinal.cell (addr `B j.val) = .of .fp32 (some (b2 j))) := by
  obtain ⟨sFinal, hRun, _, hM, hR, hY, hFrame⟩ :=
    forward_grid_canonical .triv 2 2 (by decide) (by decide) (by decide) rfl false none rfl
      x2x2 w2 state2x2 state2x2_numRanks state2x2_X state2x2_W (fun _ h => by cases h)
  refine ⟨sFinal, hRun, hM, hR, hY, ?_⟩
  intro j
  rw [hFrame `B j.val
    (fun _ => addr_ne_of_region (by name_ne))
    (fun _ => addr_ne_of_region (by name_ne))
    (fun _ _ => addr_ne_of_region (by name_ne))]
  exact state2x2_B j

/-! ## Closed backward witnesses (`dx`, `dgamma`, `dbeta`) -/

/-- Closed 2×2 backward `dx` witness under reverse schedule `[1, 0]` with `HasDerivAt`. -/
theorem witness_backwardX_grid :
    ∃ sFinal, runBackwardXGrid .triv 2 2 revOrder2 state2x2 = .ok sFinal ∧
      (∀ (r j : Fin 2), sFinal.cell (addr `DX (r.val * 2 + j.val)) =
        .of .fp32 (some (inputGrad (x2x2 r) w2 (dy2x2 r) j))) ∧
      (∀ (r : Fin 2) (h : Row 2),
        HasDerivAt (fun t => ∑ j, dy2x2 r j * affine (fun k => x2x2 r k + t * h k) w2 (some b2) j)
          (∑ j, inputGrad (x2x2 r) w2 (dy2x2 r) j * h j) 0) ∧
      sFinal.cell (addr `Sentinel 7) = .of .fp32 (some 42) := by
  obtain ⟨sFinal, hRun, _, hDX, hFrame⟩ :=
    backwardX_grid .triv 2 2 (by decide) (by decide) (by decide) rfl
      x2x2 dy2x2 w2 revOrder2 revOrder2_nodup revOrder2_covers state2x2 state2x2_numRanks
      state2x2_X state2x2_DY state2x2_W state2x2_Mean state2x2_Rstd
  refine ⟨sFinal, hRun, hDX, fun r h => inputGrad_correct (by decide) (x2x2 r) w2 (dy2x2 r) h (some b2), ?_⟩
  rw [hFrame `Sentinel 7 (fun _ _ => addr_ne_of_region (by name_ne))]
  exact state2x2_Sentinel

/-- Closed 2×2 backward affine witness WITH bias (`DW` and `DB`) under reverse schedule `[1, 0]`. -/
theorem witness_backwardAffine_bias_grid :
    ∃ sFinal, runBackwardAffineGrid .triv 2 2 true revOrder2 state2x2 = .ok sFinal ∧
      (∀ c : Fin 2, sFinal.cell (addr `DW c.val) = .of .fp32 (some (weightGrad x2x2 dy2x2 c))) ∧
      (∀ c : Fin 2, sFinal.cell (addr `DB c.val) = .of .fp32 (some (biasGrad dy2x2 c))) ∧
      sFinal.cell (addr `Sentinel 7) = .of .fp32 (some 42) := by
  obtain ⟨sFinal, hRun, _, hDW, hDB, hFrame⟩ :=
    backwardAffine_grid .triv 2 2 (by decide) (by decide) (by decide) true
      x2x2 dy2x2 revOrder2 revOrder2_nodup revOrder2_covers state2x2 state2x2_numRanks
      state2x2_X state2x2_DY state2x2_Mean state2x2_Rstd
  refine ⟨sFinal, hRun, hDW, hDB rfl, ?_⟩
  rw [hFrame `Sentinel 7
    (fun _ => addr_ne_of_region (by name_ne))
    (fun _ _ => addr_ne_of_region (by name_ne))]
  exact state2x2_Sentinel

/-- Closed 2×2 backward affine witness WITHOUT bias (`DW` written, `DB` untouched). -/
theorem witness_backwardAffine_nobias_grid :
    ∃ sFinal, runBackwardAffineGrid .triv 2 2 false revOrder2 state2x2 = .ok sFinal ∧
      (∀ c : Fin 2, sFinal.cell (addr `DW c.val) = .of .fp32 (some (weightGrad x2x2 dy2x2 c))) ∧
      sFinal.cell (addr `DB 0) = state2x2.cell (addr `DB 0) := by
  obtain ⟨sFinal, hRun, _, hDW, _, hFrame⟩ :=
    backwardAffine_grid .triv 2 2 (by decide) (by decide) (by decide) false
      x2x2 dy2x2 revOrder2 revOrder2_nodup revOrder2_covers state2x2 state2x2_numRanks
      state2x2_X state2x2_DY state2x2_Mean state2x2_Rstd
  refine ⟨sFinal, hRun, hDW, ?_⟩
  exact hFrame `DB 0 (fun _ => addr_ne_of_region (by name_ne)) (fun h => by cases h)

/-! ## Closed composed Forward → Backward witness -/

/-- Closed end-to-end 2×2 forward → backward witness consuming saved `Mean` and `Rstd`. -/
theorem witness_forward_then_backward_2x2 :
    ∃ s1 s2 s3,
      runForwardGrid .triv 2 2 true revOrder2 state2x2 = .ok s1 ∧
      runBackwardXGrid .triv 2 2 (List.finRange 2) s1 = .ok s2 ∧
      runBackwardAffineGrid .triv 2 2 true revOrder2 s2 = .ok s3 ∧
      (∀ (r j : Fin 2), s3.cell (addr `Y (r.val * 2 + j.val)) =
        .of .fp32 (some (affine (x2x2 r) w2 (some b2) j))) ∧
      (∀ r : Fin 2, s3.cell (addr `Mean r.val) = .of .fp32 (some (mean (x2x2 r)))) ∧
      (∀ r : Fin 2, s3.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x2x2 r)))) ∧
      (∀ (r j : Fin 2), s3.cell (addr `DX (r.val * 2 + j.val)) =
        .of .fp32 (some (inputGrad (x2x2 r) w2 (dy2x2 r) j))) ∧
      (∀ c : Fin 2, s3.cell (addr `DW c.val) = .of .fp32 (some (weightGrad x2x2 dy2x2 c))) ∧
      (∀ c : Fin 2, s3.cell (addr `DB c.val) = .of .fp32 (some (biasGrad dy2x2 c))) := by
  obtain ⟨s1, s2, s3, hF, hBX, hBA, hY, hM, hR, hDX, hDW, hDB⟩ :=
    forward_then_backward_grid 2 2 (by decide) (by decide) (by decide) (by decide)
      true (some b2) rfl x2x2 dy2x2 w2 revOrder2 (List.finRange 2) revOrder2
      revOrder2_nodup revOrder2_covers (List.nodup_finRange 2) List.mem_finRange
      revOrder2_nodup revOrder2_covers state2x2 state2x2_numRanks
      state2x2_X state2x2_DY state2x2_W (fun b hb => by cases hb; exact state2x2_B)
  exact ⟨s1, s2, s3, hF, hBX, hBA, hY, hM, hR, hDX, hDW, hDB rfl⟩

/-! ## Closed negative-control witnesses -/

private def x3Neg : Row 3 := ![-1, 0, 1]
private def w3Neg : Row 3 := ![1, 2, 1]
private def dy3Neg : Row 3 := ![0, 2, 0]

/-- Concrete 1×3 state with stale `Rstd[0] = 0`. -/
def stateStale1x3 : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = addr `X 0 then .of .fp32 (some (x3Neg 0))
      else if a = addr `X 1 then .of .fp32 (some (x3Neg 1))
      else if a = addr `X 2 then .of .fp32 (some (x3Neg 2))
      else if a = addr `DY 0 then .of .fp32 (some (dy3Neg 0))
      else if a = addr `DY 1 then .of .fp32 (some (dy3Neg 1))
      else if a = addr `DY 2 then .of .fp32 (some (dy3Neg 2))
      else if a = addr `W 0 then .of .fp32 (some (w3Neg 0))
      else if a = addr `W 1 then .of .fp32 (some (w3Neg 1))
      else if a = addr `W 2 then .of .fp32 (some (w3Neg 2))
      else if a = addr `Mean 0 then .of .fp32 (some (mean x3Neg))
      else if a = addr `Rstd 0 then .of .fp32 (some 0)
      else .of .fp32 (some 0) }

/-- Closed witness: dropping `- mean_g` in `backwardXBody` disagrees with `inputGrad`. -/
theorem witness_negative_drop_mean_in_dx :
    let x1 : Row 1 := fun _ => 0
    let w1 : Row 1 := fun _ => 1
    let dy1 : Row 1 := fun _ => 1
    let cta : Cta := ⟨0, [0]⟩
    let σ := ((DistState.single default).putCell (fragAddr cta `g_frag 0) (.of .fp32 (some 1))).putCell
      (fragAddr cta `z_frag 0) (.of .fp32 (some (normalized x1 0)))
    let f : Expr.Frame :=
      { memory := σ
        names := [(`j, .integer 0),
                  (`mean_gz, .float .fp32 (some (mean (fun k => dy1 k * w1 k * normalized x1 k)))),
                  (`mean_g, .float .fp32 (some (mean (fun k => dy1 k * w1 k)))),
                  (`rstd, .float .fp32 (some (invStd x1))),
                  (`g_frag, .region { base := fragAddr cta `g_frag 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
                  (`z_frag, .region { base := fragAddr cta `z_frag 0, axes := [⟨1, 1⟩], dtype := .fp32 })]
        floats := some (.real .triv) }
    Expr.eval f
      (.binary .mul
        (.binary .sub
          (.binary .sub (.index `g_frag [.atIndex (.ident `j)]) (.ident `mean_g))
          (.binary .mul (.index `z_frag [.atIndex (.ident `j)]) (.ident `mean_gz)))
        (.ident `rstd)) = .ok (.float .fp32 (some (inputGrad x1 w1 dy1 0))) ∧
    Expr.eval f
      (.binary .mul
        (.binary .sub
          (.index `g_frag [.atIndex (.ident `j)])
          (.binary .mul (.index `z_frag [.atIndex (.ident `j)]) (.ident `mean_gz)))
        (.ident `rstd)) ≠ .ok (.float .fp32 (some (inputGrad x1 w1 dy1 0))) :=
  negative_drop_mean_in_dx .triv (DistState.single default)

/-- Closed end-to-end witness: running `backwardXKernel 1 3` with stale `Rstd[0] = 0`
writes `0` to `DX[0, 1]`, strictly disagreeing with `inputGrad x3Neg w3Neg dy3Neg 1 ≠ 0`. -/
theorem witness_negative_stale_rstd :
    ∃ sFinal, execTileLangCta .triv (backwardXKernel 1 3) ⟨0, [0]⟩ stateStale1x3 = .ok sFinal ∧
      sFinal.cell (addr `DX 1) = .of .fp32 (some 0) ∧
      inputGrad x3Neg w3Neg dy3Neg 1 ≠ 0 := by
  refine negative_stale_rstd_fails .triv rfl rfl stateStale1x3 (by decide) ?_ ?_ ?_ ?_ ?_
  · intro j; fin_cases j <;>
      simp [stateStale1x3, addr_ne_of_offset (by decide : 1 ≠ 0),
        addr_ne_of_offset (by decide : 2 ≠ 0), addr_ne_of_offset (by decide : 2 ≠ 1), x3Neg]
  · intro j; fin_cases j <;>
      simp [stateStale1x3, addr_ne_of_region (by name_ne : (`DY).toString ≠ (`X).toString),
        addr_ne_of_offset (by decide : 1 ≠ 0),
        addr_ne_of_offset (by decide : 2 ≠ 0), addr_ne_of_offset (by decide : 2 ≠ 1), dy3Neg]
  · intro j; fin_cases j <;>
      simp [stateStale1x3,
        addr_ne_of_region (by name_ne : (`W).toString ≠ (`X).toString),
        addr_ne_of_region (by name_ne : (`W).toString ≠ (`DY).toString),
        addr_ne_of_offset (by decide : 1 ≠ 0),
        addr_ne_of_offset (by decide : 2 ≠ 0), addr_ne_of_offset (by decide : 2 ≠ 1), w3Neg]
  · simp [stateStale1x3,
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`X).toString),
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`DY).toString),
      addr_ne_of_region (by name_ne : (`Mean).toString ≠ (`W).toString), x3Neg]
  · simp [stateStale1x3,
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`X).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`DY).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`W).toString),
      addr_ne_of_region (by name_ne : (`Rstd).toString ≠ (`Mean).toString)]

/-- Closed witness: Bessel `N - 1` sample variance disagrees with nanoGPT population variance `N`. -/
theorem witness_negative_bessel_variance :
    let x2 : Row 2 := ![-1, 1]
    let cta : Cta := ⟨0, [0]⟩
    let σ := (DistState.single default).putCell (fragAddr cta `sum_sq 0)
      (.of .fp32 (some (∑ j : Fin 2, (center x2 j) ^ 2)))
    let f : Expr.Frame :=
      { memory := σ
        names := [(`sum_sq, .region { base := fragAddr cta `sum_sq 0, axes := [⟨1, 1⟩], dtype := .fp32 })]
        floats := some (.real .triv) }
    let rstdOf (denom : Nat) : Value :=
      .binary .div (.decimal "1.0")
        (.binary .pow (.binary .add (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer denom))
          (.decimal "1.0e-5")) (.decimal "0.5"))
    Expr.eval f (rstdOf 2) = .ok (.float .fp32 (some (invStd x2))) ∧
    Expr.eval f (rstdOf 1) ≠ .ok (.float .fp32 (some (invStd x2))) :=
  negative_bessel_variance_fails .triv rfl rfl (DistState.single default)

/-! ## Axiom and trust-assumption audits (all must print `none`) -/

#axiomsClean witness_forward_bias_grid
#axiomsClean witness_forward_nobias_grid
#axiomsClean witness_backwardX_grid
#axiomsClean witness_backwardAffine_bias_grid
#axiomsClean witness_backwardAffine_nobias_grid
#axiomsClean witness_forward_then_backward_2x2
#axiomsClean witness_negative_drop_mean_in_dx
#axiomsClean witness_negative_stale_rstd
#axiomsClean witness_negative_bessel_variance

#print_trust_assumptions witness_forward_bias_grid
#print_trust_assumptions witness_forward_nobias_grid
#print_trust_assumptions witness_backwardX_grid
#print_trust_assumptions witness_backwardAffine_bias_grid
#print_trust_assumptions witness_backwardAffine_nobias_grid
#print_trust_assumptions witness_forward_then_backward_2x2
#print_trust_assumptions witness_negative_drop_mean_in_dx
#print_trust_assumptions witness_negative_stale_rstd
#print_trust_assumptions witness_negative_bessel_variance

end
end VeriTile.Bench.NanoGPT.LayerNorm.Tile.Check
