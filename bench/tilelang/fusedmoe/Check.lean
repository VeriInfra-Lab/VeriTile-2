import bench.tilelang.fusedmoe.Correct

/-! # Closed Zero-Binder Public Client for TileLang Fused MoE (`#192`)

Imports ONLY the public facade `bench.tilelang.fusedmoe.Correct` with zero `open private`,
zero `native_decide`, zero `sorry`, and zero extra axioms.

Instantiates all headline positive and negative theorems on concrete multi-tile, multi-expert
instances with `T.use_swizzle(10)`:
1. `witness_shared_moe_4x4x4`: 4×4×4 Shared MoE (`2×2` CTAs, `bt=bdh=bde=2`, `num_stages=2`,
   `fp16`), exact output readback against `sharedMoESpec`, strict positivity of active output,
   and untouched exterior sentinel.
2. `witness_routed_moe_3experts_padded`: 3-expert Routed MoE with `groupSizes = [3, 0, 2]`
   (`groupSum = 5`, `M = 6` CTAs including a partial tile on expert 0, an empty expert 1, a
   full tile on expert 2, and 3 padding CTAs with `actual_rows = 0`; `bf16`), via constructive
   `buildRoutingTable`, proving exact output readback against `routedMoESpec`, distinct expert
   behavior, and preservation of both exterior sentinel `Sentinel[7] = 42` and trailing output
   padding slot `output[5, 0] = 99`.
3. `witness_negative_wrong_expert_index_fails`: closed negative witness executing the quoted
   wrong-expert programs (`moeForwardRoutedStage1WrongExpertProgram` +
   `moeForwardRoutedStage2WrongExpertProgram`) through `execProgramGridSwizzled` on the same
   3-expert state, proving strict disagreement with `routedMoESpec` at row 3 (routed to expert 2).
4. `witness_negative_unweighted_routed_fails`: closed negative witness executing
   `moeForwardRoutedStage2UnweightedProgram` through `execProgramGridSwizzled`, proving omitting
   `* routed_expert_weights[m_start + i]` disagrees with `routedMoEStage2Spec`. -/
namespace VeriTile.Bench.TileLang.FusedMoE.Check

open Lean BigOperators
open VeriTile.Dist VeriTile.Triton VeriTile.TileLang
open VeriTile.Bench.TileLang.FusedMoE VeriTile.Bench.TileLang.FusedMoE.Correct

noncomputable section

/-! ### Helper: Constructive Positivity of `siluExp2` on Positive Inputs -/

private theorem siluExp2_pos_of_pos {x : ℝ} (hx : 0 < x) : 0 < siluExp2 x := by
  unfold siluExp2
  have hden : 0 < 1 + Real.exp (-x * siluScale * Real.log 2) := siluExp2_denom_pos x
  exact mul_pos hx (one_div_pos.mpr hden)

private theorem siluExp2_gt_half_of_pos {x : ℝ} (hx : 0 < x) : x / 2 < siluExp2 x := by
  unfold siluExp2
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hsc : 0 < siluScale := by unfold siluScale; norm_num
  have hneg : -x * siluScale * Real.log 2 < 0 := by nlinarith [mul_pos hsc hlog2]
  have hexp : Real.exp (-x * siluScale * Real.log 2) < 1 := Real.exp_lt_one_iff.mpr hneg
  have hdenPos : 0 < 1 + Real.exp (-x * siluScale * Real.log 2) := siluExp2_denom_pos x
  have hdenLt : 1 + Real.exp (-x * siluScale * Real.log 2) < 2 := by linarith
  have hinv : (1 : ℝ) / 2 < 1 / (1 + Real.exp (-x * siluScale * Real.log 2)) :=
    one_div_lt_one_div_of_lt hdenPos hdenLt
  have hmul := mul_lt_mul_of_pos_left hinv hx
  linarith

private theorem siluExp2_zero : siluExp2 0 = 0 := by
  unfold siluExp2; ring

/-! ### Witness 1: 4×4×4 Multi-Tile Shared MoE (`T.use_swizzle(10)`, `fp16`) -/

private def wSharedInput : Fin 4 → Fin 4 → ℝ := fun t h =>
  if t.val = 0 ∧ h.val = 0 then 2
  else if t.val = 2 ∧ h.val = 3 then 1
  else 0

private def wSharedWGate : Fin 4 → Fin 4 → ℝ := fun e h =>
  if e.val = 0 ∧ h.val = 0 then 1
  else if e.val = 3 ∧ h.val = 3 then 2
  else 0

private def wSharedWUp : Fin 4 → Fin 4 → ℝ := fun e h =>
  if e.val = 0 ∧ h.val = 0 then 3
  else if e.val = 3 ∧ h.val = 3 then 1
  else 0

private def wSharedWDown : Fin 4 → Fin 4 → ℝ := fun h e =>
  if h.val = 0 ∧ e.val = 0 then 1
  else if h.val = 2 ∧ e.val = 3 then 1
  else 0

private def wCtx : Agent → AgentContext :=
  fun _ => { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private def wSharedState : DistState :=
  { numRanks := 1
    context := wCtx
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`input).toString⟩ then
          if h1 : p.offset / 4 < 4 then
            cellOf .fp16 (wSharedInput ⟨p.offset / 4, h1⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .fp16 0
        else if p.region = ⟨(`shared_W_gate).toString⟩ then
          if h1 : p.offset / 4 < 4 then
            cellOf .fp16 (wSharedWGate ⟨p.offset / 4, h1⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .fp16 0
        else if p.region = ⟨(`shared_W_up).toString⟩ then
          if h1 : p.offset / 4 < 4 then
            cellOf .fp16 (wSharedWUp ⟨p.offset / 4, h1⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .fp16 0
        else if p.region = ⟨(`shared_W_down).toString⟩ then
          if h1 : p.offset / 4 < 4 then
            cellOf .fp16 (wSharedWDown ⟨p.offset / 4, h1⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .fp16 0
        else if p.region = ⟨(`Sentinel).toString⟩ ∧ p.offset = 7 then
          intCellOf 42
        else cellOf .fp16 0
      else cellOf .fp16 0 }

private theorem wSharedGeometry : SharedGeometry 2 2 2 2 2 2 :=
  ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

theorem witness_shared_moe_4x4x4 :
    ∃ σ',
      execSharedMoESwizzled .triv 2 2 2 2 2 2 128 2 .fp16 wSharedState = .ok σ' ∧
      (∀ (t : Fin 4) (h : Fin 4),
        σ'.cell (addr `output (t.val * 4 + h.val)) =
          cellOf .fp16 (sharedMoESpec wSharedInput wSharedWGate wSharedWUp wSharedWDown t h)) ∧
      (6 < sharedMoESpec wSharedInput wSharedWGate wSharedWUp wSharedWDown ⟨0, by omega⟩ ⟨0, by omega⟩) ∧
      (sharedMoESpec wSharedInput wSharedWGate wSharedWUp wSharedWDown ⟨1, by omega⟩ ⟨0, by omega⟩ = 0) ∧
      σ'.cell (addr `Sentinel 7) = intCellOf 42 := by
  have hIn : LoadedSharedInput 4 4 .fp16 wSharedInput wSharedState := by
    intro t h
    have hd : (t.val * 4 + h.val) / 4 = t.val := by omega
    have hm : (t.val * 4 + h.val) % 4 = h.val := by omega
    simp [wSharedState, addr, hd, hm, t.isLt]
  have hWg : LoadedSharedWeight2D `shared_W_gate 4 4 .fp16 wSharedWGate wSharedState := by
    intro e h
    have hd : (e.val * 4 + h.val) / 4 = e.val := by omega
    have hm : (e.val * 4 + h.val) % 4 = h.val := by omega
    have hne : (`shared_W_gate).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wSharedState, addr, hne, hd, hm, e.isLt]
  have hWu : LoadedSharedWeight2D `shared_W_up 4 4 .fp16 wSharedWUp wSharedState := by
    intro e h
    have hd : (e.val * 4 + h.val) / 4 = e.val := by omega
    have hm : (e.val * 4 + h.val) % 4 = h.val := by omega
    have h1 : (`shared_W_up).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`shared_W_up).toString ≠ (`shared_W_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wSharedState, addr, h1, h2, hd, hm, e.isLt]
  have hWd : LoadedSharedWeight2D `shared_W_down 4 4 .fp16 wSharedWDown wSharedState := by
    intro h e
    have hd : (h.val * 4 + e.val) / 4 = h.val := by omega
    have hm : (h.val * 4 + e.val) % 4 = e.val := by omega
    have h1 : (`shared_W_down).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`shared_W_down).toString ≠ (`shared_W_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`shared_W_down).toString ≠ (`shared_W_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wSharedState, addr, h1, h2, h3, hd, hm, h.isLt]
  obtain ⟨σ', hrun, hout, hframe⟩ :=
    sharedMoE_end_to_end_correct 2 2 2 2 2 2 128 2 .fp16 wSharedGeometry
      wSharedInput wSharedWGate wSharedWUp wSharedWDown wSharedState hIn hWg hWu hWd
  refine ⟨σ', hrun, hout, ?_, ?_, ?_⟩
  · have hval : sharedMoESpec wSharedInput wSharedWGate wSharedWUp wSharedWDown ⟨0, by omega⟩ ⟨0, by omega⟩ =
        siluExp2 2 * 6 := by
      simp [sharedMoESpec, swigluExpertSpec, expertStage2Spec, expertStage1Spec, gateLogit, upLogit,
        Fin.sum_univ_four, wSharedInput, wSharedWGate, wSharedWUp, wSharedWDown]
      ring
    rw [hval]
    have hgt := siluExp2_gt_half_of_pos (x := (2 : ℝ)) (by norm_num)
    linarith
  · simp [sharedMoESpec, swigluExpertSpec, expertStage2Spec, expertStage1Spec, gateLogit, upLogit,
      wSharedInput, wSharedWGate, wSharedWUp, wSharedWDown, siluExp2_zero]
  · rw [hframe `Sentinel 7 VeriTile.TileLang.DSL.atomicName_toString_ne VeriTile.TileLang.DSL.atomicName_toString_ne]
    have h1 : (`Sentinel).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`Sentinel).toString ≠ (`shared_W_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`Sentinel).toString ≠ (`shared_W_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`Sentinel).toString ≠ (`shared_W_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wSharedState, addr, h1, h2, h3, h4]

/-! ### Witness 2: 3-Expert Padded Routed MoE (`groupSizes = [3, 0, 2]`, `bf16`, `T.use_swizzle(10)`) -/

private def wGroupSizes : Fin 3 → Nat := fun g =>
  match g.val with
  | 0 => 3
  | 1 => 0
  | _ => 2

private theorem wGroupSum_eq : totalGroupSum wGroupSizes = 5 := by
  decide

private def wRoutedTable : RoutingTable 3 (routedGridM (totalGroupSum wGroupSizes) 3 2) :=
  buildRoutingTable 2 (by omega) wGroupSizes

private def wRoutedInput : Fin 5 → Fin 4 → ℝ := fun r h =>
  if h.val = 0 then (r.val + 1 : ℝ) else 0

/-- Expert 0 has zero gate weights; Expert 1 is empty; Expert 2 has active gate weights. -/
private def wRoutedWGate : Fin 3 → Fin 4 → Fin 4 → ℝ := fun g e h =>
  if g.val = 2 ∧ e.val = 0 ∧ h.val = 0 then 1 else 0

private def wRoutedWUp : Fin 3 → Fin 4 → Fin 4 → ℝ := fun g e h =>
  if g.val = 2 ∧ e.val = 0 ∧ h.val = 0 then 1 else 0

private def wRoutedWDown : Fin 3 → Fin 4 → Fin 4 → ℝ := fun g h e =>
  if g.val = 2 ∧ h.val = 0 ∧ e.val = 0 then 1 else 0

/-- Row 3 (first token of expert 2) has routing weight 2 ≠ 1. -/
private def wRoutedWeights : Fin 5 → ℝ := fun r =>
  if r.val = 3 then 2 else 1

private def wRoutedState : DistState :=
  { numRanks := 1
    context := wCtx
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`input).toString⟩ then
          if h1 : p.offset / 4 < 5 then
            cellOf .bf16 (wRoutedInput ⟨p.offset / 4, h1⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .bf16 0
        else if p.region = ⟨(`routed_expert_gate).toString⟩ then
          if h1 : p.offset / 16 < 3 then
            cellOf .bf16 (wRoutedWGate ⟨p.offset / 16, h1⟩
              ⟨(p.offset % 16) / 4, by omega⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .bf16 0
        else if p.region = ⟨(`routed_expert_up).toString⟩ then
          if h1 : p.offset / 16 < 3 then
            cellOf .bf16 (wRoutedWUp ⟨p.offset / 16, h1⟩
              ⟨(p.offset % 16) / 4, by omega⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .bf16 0
        else if p.region = ⟨(`routed_expert_down).toString⟩ then
          if h1 : p.offset / 16 < 3 then
            cellOf .bf16 (wRoutedWDown ⟨p.offset / 16, h1⟩
              ⟨(p.offset % 16) / 4, by omega⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
          else cellOf .bf16 0
        else if p.region = ⟨(`routed_expert_weights).toString⟩ then
          if h1 : p.offset < 5 then cellOf .bf16 (wRoutedWeights ⟨p.offset, h1⟩)
          else cellOf .bf16 0
        else if p.region = ⟨(`group_sizes).toString⟩ then
          if h1 : p.offset < 3 then intCellOf (wRoutedTable.groupSizes ⟨p.offset, h1⟩)
          else intCellOf 0
        else if p.region = ⟨(`group_offsets).toString⟩ then
          if h1 : p.offset < 3 then intCellOf (wRoutedTable.groupOffsets ⟨p.offset, h1⟩)
          else intCellOf 0
        else if p.region = ⟨(`group_padded_offsets).toString⟩ then
          if h1 : p.offset < 3 then intCellOf (wRoutedTable.groupPaddedOffsets ⟨p.offset, h1⟩)
          else intCellOf 0
        else if p.region = ⟨(`group_idx_for_bx).toString⟩ then
          if h1 : p.offset < routedGridM (totalGroupSum wGroupSizes) 3 2 then
            intCellOf (wRoutedTable.groupIdxForBx ⟨p.offset, h1⟩).val
          else intCellOf 0
        else if p.region = ⟨(`output).toString⟩ ∧ p.offset = 20 then
          cellOf .bf16 99
        else if p.region = ⟨(`Sentinel).toString⟩ ∧ p.offset = 7 then
          intCellOf 42
        else cellOf .bf16 0
      else cellOf .bf16 0 }

private theorem wRoutedGeometry :
    RoutedGeometry 3 (totalGroupSum wGroupSizes) 2 2 2 2 2 := by
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega,
          by omega, by omega, by omega, ?_⟩
  rw [wGroupSum_eq]
  unfold routedGridM moeCeilDiv
  omega

private theorem wRouted_loaded_table : LoadedRoutingTable wRoutedTable wRoutedState := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro g
    have h1 : (`group_sizes).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`group_sizes).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`group_sizes).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`group_sizes).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h5 : (`group_sizes).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wRoutedState, addr, h1, h2, h3, h4, h5, g.isLt]
  · intro g
    have h1 : (`group_offsets).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`group_offsets).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`group_offsets).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`group_offsets).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h5 : (`group_offsets).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h6 : (`group_offsets).toString ≠ (`group_sizes).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wRoutedState, addr, h1, h2, h3, h4, h5, h6, g.isLt]
  · intro g
    have h1 : (`group_padded_offsets).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`group_padded_offsets).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`group_padded_offsets).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`group_padded_offsets).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h5 : (`group_padded_offsets).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h6 : (`group_padded_offsets).toString ≠ (`group_sizes).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h7 : (`group_padded_offsets).toString ≠ (`group_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wRoutedState, addr, h1, h2, h3, h4, h5, h6, h7, g.isLt]
  · intro bx
    have h1 : (`group_idx_for_bx).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`group_idx_for_bx).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`group_idx_for_bx).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`group_idx_for_bx).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h5 : (`group_idx_for_bx).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h6 : (`group_idx_for_bx).toString ≠ (`group_sizes).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h7 : (`group_idx_for_bx).toString ≠ (`group_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h8 : (`group_idx_for_bx).toString ≠ (`group_padded_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wRoutedState, addr, h1, h2, h3, h4, h5, h6, h7, h8, bx.isLt]

private theorem wRouted_loaded_input :
    LoadedRoutedRows `input 5 4 (routedGridM 5 3 2 * 2 + 5 + 2) .bf16 wRoutedInput wRoutedState := by
  refine ⟨fun r c => ?_, fun r c hr _ => ?_⟩
  · have hd : (r.val * 4 + c.val) / 4 = r.val := by omega
    have hm : (r.val * 4 + c.val) % 4 = c.val := by omega
    simp [wRoutedState, addr, hd, hm, r.isLt]
  · have hd : ¬ (r * 4 + c.val) / 4 < 5 := by omega
    exact ⟨0, by simp [wRoutedState, addr, hd]⟩

private theorem wRouted_up_tail :
    RoutedTailFinite `up_logits 5 4 (routedGridM 5 3 2 * 2 + 5 + 2) .bf16 wRoutedState := by
  intro r c _ _
  have h1 : (`up_logits).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h2 : (`up_logits).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h3 : (`up_logits).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h4 : (`up_logits).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h5 : (`up_logits).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h6 : (`up_logits).toString ≠ (`group_sizes).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h7 : (`up_logits).toString ≠ (`group_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h8 : (`up_logits).toString ≠ (`group_padded_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h9 : (`up_logits).toString ≠ (`group_idx_for_bx).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h10 : (`up_logits).toString ≠ (`output).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h11 : (`up_logits).toString ≠ (`Sentinel).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  exact ⟨0, by simp [wRoutedState, addr, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11]⟩

private theorem wRouted_loaded_gate :
    LoadedRoutedWeight3D `routed_expert_gate 3 4 4 .bf16 wRoutedWGate wRoutedState := by
  intro g r c
  have h1 : (`routed_expert_gate).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hd : (g.val * 16 + r.val * 4 + c.val) / 16 = g.val := by omega
  have hr : ((g.val * 16 + r.val * 4 + c.val) % 16) / 4 = r.val := by omega
  have hc : (g.val * 16 + r.val * 4 + c.val) % 4 = c.val := by omega
  simp [wRoutedState, addr, h1, hd, hr, hc, g.isLt]

private theorem wRouted_loaded_up :
    LoadedRoutedWeight3D `routed_expert_up 3 4 4 .bf16 wRoutedWUp wRoutedState := by
  intro g r c
  have h1 : (`routed_expert_up).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h2 : (`routed_expert_up).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hd : (g.val * 16 + r.val * 4 + c.val) / 16 = g.val := by omega
  have hr : ((g.val * 16 + r.val * 4 + c.val) % 16) / 4 = r.val := by omega
  have hc : (g.val * 16 + r.val * 4 + c.val) % 4 = c.val := by omega
  simp [wRoutedState, addr, h1, h2, hd, hr, hc, g.isLt]

private theorem wRouted_loaded_down :
    LoadedRoutedWeight3D `routed_expert_down 3 4 4 .bf16 wRoutedWDown wRoutedState := by
  intro g r c
  have h1 : (`routed_expert_down).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h2 : (`routed_expert_down).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h3 : (`routed_expert_down).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have hd : (g.val * 16 + r.val * 4 + c.val) / 16 = g.val := by omega
  have hr : ((g.val * 16 + r.val * 4 + c.val) % 16) / 4 = r.val := by omega
  have hc : (g.val * 16 + r.val * 4 + c.val) % 4 = c.val := by omega
  simp [wRoutedState, addr, h1, h2, h3, hd, hr, hc, g.isLt]

private theorem wRouted_loaded_weights :
    LoadedRoutedExpertWeights 5 .bf16 wRoutedWeights wRoutedState := by
  intro r
  have h1 : (`routed_expert_weights).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h2 : (`routed_expert_weights).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h3 : (`routed_expert_weights).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  have h4 : (`routed_expert_weights).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
  simp [wRoutedState, addr, h1, h2, h3, h4, r.isLt]

private def wRoutedTable5 : RoutingTable 3 (routedGridM 5 3 2) :=
  wGroupSum_eq ▸ wRoutedTable

private theorem wRoutedValid5 : ValidRouting wRoutedTable5 5 2 := by
  have hv := buildRoutingTable_valid 2 (by omega) (by omega) wGroupSizes
  simpa [wRoutedTable5, wRoutedTable, wGroupSum_eq] using hv

private theorem wRouted_expertOfRow_3 :
    wRoutedValid5.expertOfRow ⟨3, by omega⟩ = ⟨2, by omega⟩ := by
  refine wRoutedValid5.expertOfRow_eq_of_mem ⟨3, by omega⟩ ?_
  have h1 : wRoutedTable5.groupOffsets ⟨2, by omega⟩ = 3 := by decide
  have h2 : wRoutedTable5.groupSizes ⟨2, by omega⟩ = 2 := by decide
  rw [h1, h2]; dsimp only; omega

private theorem wRouted_expertOfRow_0 :
    wRoutedValid5.expertOfRow ⟨0, by omega⟩ = ⟨0, by omega⟩ := by
  refine wRoutedValid5.expertOfRow_eq_of_mem ⟨0, by omega⟩ ?_
  have h1 : wRoutedTable5.groupOffsets ⟨0, by omega⟩ = 0 := by decide
  have h2 : wRoutedTable5.groupSizes ⟨0, by omega⟩ = 3 := by decide
  rw [h1, h2]; dsimp only; omega

theorem witness_routed_moe_3experts_padded :
    ∃ σ',
      execRoutedMoESwizzled .triv 3 5 2 2 2 2 2 128 2 .bf16 wRoutedState = .ok σ' ∧
      (∀ (r : Fin 5) (h : Fin 4),
        σ'.cell (addr `output (r.val * 4 + h.val)) =
          cellOf .bf16 (routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
            wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow r h)) ∧
      (16 < routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
        wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow ⟨3, by omega⟩ ⟨0, by omega⟩) ∧
      (routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
        wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow ⟨0, by omega⟩ ⟨0, by omega⟩ = 0) ∧
      σ'.cell (addr `Sentinel 7) = intCellOf 42 ∧
      σ'.cell (addr `output 20) = cellOf .bf16 99 := by
  have hg5 : RoutedGeometry 3 5 2 2 2 2 2 := by
    simpa [wGroupSum_eq] using wRoutedGeometry
  have hRT5 : LoadedRoutingTable wRoutedTable5 wRoutedState := by
    simpa [wRoutedTable5, wGroupSum_eq] using wRouted_loaded_table
  obtain ⟨σ', hrun, hout, hframe, htail⟩ :=
    routedMoE_end_to_end_correct 3 5 2 2 2 2 2 128 2 .bf16 hg5 wRoutedTable5 wRoutedValid5
      wRoutedInput wRoutedWGate wRoutedWUp wRoutedWDown wRoutedWeights wRoutedState
      hRT5 wRouted_loaded_input wRouted_up_tail wRouted_loaded_gate wRouted_loaded_up
      wRouted_loaded_down wRouted_loaded_weights
  refine ⟨σ', hrun, hout, ?_, ?_, ?_, ?_⟩
  · have hval : routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
        wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow ⟨3, by omega⟩ ⟨0, by omega⟩ = siluExp2 4 * 4 * 2 := by
      unfold routedMoESpec
      rw [wRouted_expertOfRow_3]
      simp [swigluExpertSpec, expertStage2Spec, expertStage1Spec, gateLogit, upLogit,
        Fin.sum_univ_four, wRoutedInput, wRoutedWGate, wRoutedWUp, wRoutedWDown, wRoutedWeights]
      norm_num; ring
    rw [hval]
    have hgt := siluExp2_gt_half_of_pos (x := (4 : ℝ)) (by norm_num)
    linarith
  · unfold routedMoESpec
    rw [wRouted_expertOfRow_0]
    simp [swigluExpertSpec, expertStage2Spec, expertStage1Spec, gateLogit, upLogit,
      wRoutedInput, wRoutedWGate, wRoutedWUp, wRoutedWDown, wRoutedWeights, siluExp2_zero]
  · rw [hframe `Sentinel 7 VeriTile.TileLang.DSL.atomicName_toString_ne VeriTile.TileLang.DSL.atomicName_toString_ne]
    have h1 : (`Sentinel).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`Sentinel).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`Sentinel).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`Sentinel).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h5 : (`Sentinel).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h6 : (`Sentinel).toString ≠ (`group_sizes).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h7 : (`Sentinel).toString ≠ (`group_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h8 : (`Sentinel).toString ≠ (`group_padded_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h9 : (`Sentinel).toString ≠ (`group_idx_for_bx).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h10 : (`Sentinel).toString ≠ (`output).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wRoutedState, addr, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10]
  · rw [htail 20 (by omega)]
    have h1 : (`output).toString ≠ (`input).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h2 : (`output).toString ≠ (`routed_expert_gate).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h3 : (`output).toString ≠ (`routed_expert_up).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h4 : (`output).toString ≠ (`routed_expert_down).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h5 : (`output).toString ≠ (`routed_expert_weights).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h6 : (`output).toString ≠ (`group_sizes).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h7 : (`output).toString ≠ (`group_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h8 : (`output).toString ≠ (`group_padded_offsets).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    have h9 : (`output).toString ≠ (`group_idx_for_bx).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simp [wRoutedState, addr, h1, h2, h3, h4, h5, h6, h7, h8, h9]

/-! ### Witness 3: Required Negative Example — Wrong Expert Index Fails -/

theorem witness_negative_wrong_expert_index_fails :
    ∃ σBad,
      execRoutedMoEWrongExpertSwizzled .triv 3 5 2 2 2 2 2 128 2 .bf16 wRoutedState = .ok σBad ∧
      σBad.cell (addr `output (3 * 4 + 0)) ≠
        cellOf .bf16 (routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
          wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow ⟨3, by omega⟩ ⟨0, by omega⟩) := by
  have hg5 : RoutedGeometry 3 5 2 2 2 2 2 := by
    simpa [wGroupSum_eq] using wRoutedGeometry
  have hRT5 : LoadedRoutingTable wRoutedTable5 wRoutedState := by
    simpa [wRoutedTable5, wGroupSum_eq] using wRouted_loaded_table
  have hdiff :
      swigluExpertSpec (wRoutedInput ⟨3, by omega⟩) (wRoutedWGate ⟨0, by omega⟩)
          (wRoutedWUp ⟨0, by omega⟩) (wRoutedWDown ⟨0, by omega⟩) ⟨0, by omega⟩ *
        wRoutedWeights ⟨3, by omega⟩ ≠
      routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
        wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow ⟨3, by omega⟩ ⟨0, by omega⟩ := by
    have h0 : swigluExpertSpec (wRoutedInput ⟨3, by omega⟩) (wRoutedWGate ⟨0, by omega⟩)
          (wRoutedWUp ⟨0, by omega⟩) (wRoutedWDown ⟨0, by omega⟩) ⟨0, by omega⟩ *
        wRoutedWeights ⟨3, by omega⟩ = 0 := by
      simp [swigluExpertSpec, expertStage2Spec, expertStage1Spec, gateLogit, upLogit,
        wRoutedInput, wRoutedWGate, wRoutedWUp, wRoutedWDown, siluExp2_zero]
    have h2 : 16 < routedMoESpec wRoutedInput wRoutedWGate wRoutedWUp
        wRoutedWDown wRoutedWeights wRoutedValid5.expertOfRow ⟨3, by omega⟩ ⟨0, by omega⟩ := by
      unfold routedMoESpec
      rw [wRouted_expertOfRow_3]
      have hval : swigluExpertSpec (wRoutedInput ⟨3, by omega⟩) (wRoutedWGate ⟨2, by omega⟩)
            (wRoutedWUp ⟨2, by omega⟩) (wRoutedWDown ⟨2, by omega⟩) ⟨0, by omega⟩ *
          wRoutedWeights ⟨3, by omega⟩ =
          siluExp2 4 * 4 * 2 := by
        simp [swigluExpertSpec, expertStage2Spec, expertStage1Spec, gateLogit, upLogit,
          Fin.sum_univ_four, wRoutedInput, wRoutedWGate, wRoutedWUp, wRoutedWDown, wRoutedWeights]
        norm_num; ring
      rw [hval]
      have hgt := siluExp2_gt_half_of_pos (x := (4 : ℝ)) (by norm_num)
      linarith
    linarith
  exact routedMoE_wrongExpert_end_to_end_disagrees 3 5 2 2 2 2 2 128 2 .bf16 hg5
    wRoutedTable5 wRoutedValid5 wRoutedInput wRoutedWGate wRoutedWUp wRoutedWDown wRoutedWeights
    wRoutedState hRT5 wRouted_loaded_input wRouted_up_tail wRouted_loaded_gate wRouted_loaded_up
    wRouted_loaded_down wRouted_loaded_weights ⟨3, by omega⟩ ⟨0, by omega⟩ hdiff

/-! ### Witness 4: Negative Example — Omitting Routing Weight Scaling Fails -/

private def wStage2UpLogits : Fin 5 → Fin 4 → ℝ := fun r e =>
  if r.val = 3 ∧ e.val = 0 then 5 else 0

private def wStage2State : DistState :=
  { numRanks := 1
    context := wCtx
    cell := fun p =>
      if p.space = .global 0 ∧ p.region = ⟨(`up_logits).toString⟩ then
        if h1 : p.offset / 4 < 5 then
          cellOf .bf16 (wStage2UpLogits ⟨p.offset / 4, h1⟩ ⟨p.offset % 4, Nat.mod_lt _ (by omega)⟩)
        else cellOf .bf16 0
      else wRoutedState.cell p }

theorem witness_negative_unweighted_routed_fails :
    ∃ σBad,
      execProgramGridSwizzled .triv moeForwardRoutedStage2UnweightedProgram
        (routedBindings .bf16 5 3 2 2 2 128 2)
        (routedDimEnv 4 4 3) ⟨routedGridM 5 3 2, 2, 1⟩ wStage2State = .ok σBad ∧
      σBad.cell (addr `output (3 * 4 + 0)) ≠
        cellOf .bf16 (routedMoEStage2Spec wStage2UpLogits wRoutedWDown
          wRoutedWeights wRoutedValid5.expertOfRow ⟨3, by omega⟩ ⟨0, by omega⟩) := by
  have hg5 : RoutedGeometry 3 5 2 2 2 2 2 := by
    simpa [wGroupSum_eq] using wRoutedGeometry
  have hRT5 : LoadedRoutingTable wRoutedTable5 wStage2State := by
    have hRT0 : LoadedRoutingTable wRoutedTable5 wRoutedState := by
      simpa [wRoutedTable5, wGroupSum_eq] using wRouted_loaded_table
    refine ⟨fun g => ?_, fun g => ?_, fun g => ?_, fun bx => ?_⟩
    · have hne : (`group_sizes).toString ≠ (`up_logits).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
      simpa [wStage2State, addr, hne] using hRT0.1 g
    · have hne : (`group_offsets).toString ≠ (`up_logits).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
      simpa [wStage2State, addr, hne] using hRT0.2.1 g
    · have hne : (`group_padded_offsets).toString ≠ (`up_logits).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
      simpa [wStage2State, addr, hne] using hRT0.2.2.1 g
    · have hne : (`group_idx_for_bx).toString ≠ (`up_logits).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
      simpa [wStage2State, addr, hne] using hRT0.2.2.2 bx
  have hUp : LoadedRoutedRows `up_logits 5 4 (routedGridM 5 3 2 * 2 + 5 + 2) .bf16 wStage2UpLogits wStage2State := by
    refine ⟨fun r c => ?_, fun r c hr _ => ?_⟩
    · have hd : (r.val * 4 + c.val) / 4 = r.val := by omega
      have hm : (r.val * 4 + c.val) % 4 = c.val := by omega
      simp [wStage2State, addr, hd, hm, r.isLt]
    · have hd : ¬ (r * 4 + c.val) / 4 < 5 := by omega
      exact ⟨0, by simp [wStage2State, addr, hd]⟩
  have hWd : LoadedRoutedWeight3D `routed_expert_down 3 4 4 .bf16 wRoutedWDown wStage2State := by
    intro g r c
    have hne : (`routed_expert_down).toString ≠ (`up_logits).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simpa [wStage2State, addr, hne] using wRouted_loaded_down g r c
  have hRw : LoadedRoutedExpertWeights 5 .bf16 wRoutedWeights wStage2State := by
    intro r
    have hne : (`routed_expert_weights).toString ≠ (`up_logits).toString := VeriTile.TileLang.DSL.atomicName_toString_ne
    simpa [wStage2State, addr, hne] using wRouted_loaded_weights r
  have hwNe : wRoutedWeights ⟨3, by omega⟩ ≠ 1 := by
    simp [wRoutedWeights]
  have hnz : expertStage2Spec (wStage2UpLogits ⟨3, by omega⟩)
      (wRoutedWDown (wRoutedValid5.expertOfRow ⟨3, by omega⟩)) ⟨0, by omega⟩ ≠ 0 := by
    rw [wRouted_expertOfRow_3]
    simp [expertStage2Spec, wStage2UpLogits, wRoutedWDown]
  exact routedStage2_unweighted_disagrees 3 5 2 2 2 2 2 128 2 .bf16 hg5 wRoutedTable5 wRoutedValid5
    wStage2UpLogits wRoutedWDown wRoutedWeights wStage2State hRT5 hUp hWd hRw
    ⟨3, by omega⟩ ⟨0, by omega⟩ hwNe hnz

/-! ### Axiom & Trust Audits -/

#axiomsClean witness_shared_moe_4x4x4
#axiomsClean witness_routed_moe_3experts_padded
#axiomsClean witness_negative_wrong_expert_index_fails
#axiomsClean witness_negative_unweighted_routed_fails

#print_trust_assumptions witness_shared_moe_4x4x4
#print_trust_assumptions witness_routed_moe_3experts_padded
#print_trust_assumptions witness_negative_wrong_expert_index_fails
#print_trust_assumptions witness_negative_unweighted_routed_fails

end
end VeriTile.Bench.TileLang.FusedMoE.Check
