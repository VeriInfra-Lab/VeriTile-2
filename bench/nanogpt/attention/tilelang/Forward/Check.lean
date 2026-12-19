import bench.nanogpt.attention.tilelang.Forward.Correct

/-! Closed concrete zero-binder witnesses for nanoGPT TileLang causal attention forward (#208):

1. `witness_multi_tile_causal_forward`: multi-tile (`B = 1, H = 1, T = 4, D = 4, blockM = 2,
   blockN = 2`, 2 query tiles × 2 KV tiles, reversed CTA schedule `[(0,0,1), (0,0,0)]`) with
   distinct non-zero `Q, K, V`:
   - exercises causal block-skip (`causalLoopRange = 1` on `bx = 0` vs `2` on `bx = 1`),
   - exercises multi-tile online-softmax rescaling across `k = 0` and `k = 1` on `bx = 1`,
   - proves exact `.fp16` `Output` cells at rows `0, 1, 2` (`o[0,0] = 1`, `o[1,0] = (1+3e)/(1+e) ∈ (2,3)`,
     `o[2,0] = (1+3e+5e²)/(1+e+e²) ∈ (3,5)`), verifying causal masking blocks future keys `j > i`,
   - proves frame preservation on an unrelated global sentinel cell (`42`).
2. `witness_noncausal_negative_control`: on the same multi-tile fixture at query row `2`
   (`bx = 1, i = 0`), running `runTileLangForward ... false` (`is_causal = False`) attends to
   future key `j = 3` (`K[3,0] = 10, V[3,0] = 100`), raising output above `90` and strictly
   disagreeing with `Spec.sdpa` (`< 5`) via `noncausal_disagrees_with_causal_sdpa`.
3. `witness_reduceMax_finite_agrees_with_a55`: proves `reduceMaxWithBotContract` and signed
   A5.5 `reduceContract .max` (`clear = true`) agree identically on an asymmetric finite 2×2
   tile `[[0, 2], [2, 20]]`.
4. `witness_frontend_admission_and_tileops`: invokes the pinned frontend theorems
   (`flashattnProgram_accepted`, `flashattnProgram_tileOps_names`, `flashattnExpandedSample_*`).

All witnesses are zero-binder, zero-`#guard`-premise theorems audited with `#axiomsClean` and
`#print_trust_assumptions`. -/
namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType TileIndex)
open VeriTile.Bench.NanoGPT.Attention
open VeriTile.Bench.NanoGPT.Attention.TileLang.Forward

noncomputable section

/-- Multi-tile concrete geometry: `B = 1, H = 1, T = 4, D = 4, blockM = 2, blockN = 2`
(`qBlocks = 2, kvBlocks = 2`, exact unpadded `qPhys = kvPhys = 4`, `defaultScale 4 = 1 / 2`). -/
abbrev cfg4 : Config where
  B := 1
  H := 1
  T := 4
  D := 4
  blockM := 2
  blockN := 2
  qBlocks := 2
  kvBlocks := 2
  hB := by decide
  hH := by decide
  hT := by decide
  hD := by decide
  hBM := by decide
  hBN := by decide
  hQCover := by decide
  hKVCover := by decide

/-- Non-zero queries `Q[0, 0, i, 0] = 2`, other channels `0`. -/
def q4 : Tensor 1 1 4 4 := fun (_, _, _, d, _) => if d.val = 0 then 2 else 0

/-- Distinct keys `K[0, 0, j, 0] = [0, 1, 2, 10]` (so `defaultScale 4 * (Q · K[j]) = [0, 1, 2, 10]`). -/
def k4 : Tensor 1 1 4 4 := fun (_, _, j, d, _) =>
  if d.val = 0 then
    if j.val = 0 then 0 else if j.val = 1 then 1 else if j.val = 2 then 2 else 10
  else 0

/-- Distinct values `V[0, 0, j, 0] = [1, 3, 5, 100]`, `V[0, 0, j, 1] = [10, 20, 30, 40]`. -/
def v4 : Tensor 1 1 4 4 := fun (_, _, j, d, _) =>
  if d.val = 0 then
    if j.val = 0 then 1 else if j.val = 1 then 3 else if j.val = 2 then 5 else 100
  else if d.val = 1 then
    if j.val = 0 then 10 else if j.val = 1 then 20 else if j.val = 2 then 30 else 40
  else 0

/-- Global sentinel address outside `"Output"`, initialized to `42`. -/
def sentinelAddr : Addr := ⟨.global 0, ⟨"sentinel"⟩, 7⟩

private def initCellVal (nm : String) (off : Nat) : ℝ :=
  let s := off / 4
  let d := off % 4
  if nm = "Q" then
    if d = 0 then 2 else 0
  else if nm = "K" then
    if d = 0 then
      if s = 0 then 0 else if s = 1 then 1 else if s = 2 then 2 else 10
    else 0
  else if nm = "V" then
    if d = 0 then
      if s = 0 then 1 else if s = 1 then 3 else if s = 2 then 5 else 100
    else if d = 1 then
      if s = 0 then 10 else if s = 1 then 20 else if s = 2 then 30 else 40
    else 0
  else if nm = "sentinel" ∧ off = 7 then 42
  else 0

/-- Initial distributed state for the 4-token multi-tile witness. -/
def σ4 : DistState :=
  { DistState.single default with
    cell := fun p => floatCell .fp16 (some (initCellVal p.region.name p.offset)) }

private theorem inputsLoaded4 : InputsLoaded cfg4 σ4 q4 k4 v4 := by
  constructor
  · intro bz by_ s d hs
    have hs' : s < 4 := hs
    fin_cases bz; fin_cases by_
    refine ⟨initCellVal "Q" (s * 4 + d.val), ?_, fun _ => ?_⟩
    · simp [σ4, cfg4, Config.qGlobalAddr, Config.qStrideB, Config.qStrideH, Config.qPhys]
    · interval_cases s <;> fin_cases d <;> simp [initCellVal, q4]
  · intro bz by_ s d hs
    have hs' : s < 4 := hs
    fin_cases bz; fin_cases by_
    refine ⟨initCellVal "K" (s * 4 + d.val), ?_, fun _ => ?_⟩
    · simp [σ4, cfg4, Config.kvGlobalAddr, Config.kvStrideB, Config.kvStrideH, Config.kvPhys]
    · interval_cases s <;> fin_cases d <;> simp [initCellVal, k4]
  · intro bz by_ s d hs
    have hs' : s < 4 := hs
    fin_cases bz; fin_cases by_
    refine ⟨initCellVal "V" (s * 4 + d.val), ?_, fun _ => ?_⟩
    · simp [σ4, cfg4, Config.kvGlobalAddr, Config.kvStrideB, Config.kvStrideH, Config.kvPhys]
    · interval_cases s <;> fin_cases d <;> simp [initCellVal, v4]

private theorem defaultScale_4 : defaultScale 4 = 1 / 2 := by
  unfold defaultScale
  have h4 : Real.sqrt (4 : ℝ) = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num [h4]

private theorem sdpa4_row0 : sdpa q4 k4 v4 (0, 0, 0, 0, ⟨⟩) = 1 := by
  simp [sdpa, masked, defaultScale_4, q4, k4, v4, Fin.sum_univ_four]

private theorem sdpa4_row1 :
    sdpa q4 k4 v4 (0, 0, 1, 0, ⟨⟩) = (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := by
  simp [sdpa, masked, defaultScale_4, q4, k4, v4, Fin.sum_univ_four]
  ring_nf

private theorem sdpa4_row2 :
    sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) =
      (1 + 3 * Real.exp 1 + 5 * Real.exp 2) / (1 + Real.exp 1 + Real.exp 2) := by
  simp [sdpa, masked, defaultScale_4, q4, k4, v4, Fin.sum_univ_four]
  ring_nf

private theorem unmasked4_row2 :
    masked (fun _ _ => True) q4 k4 v4 (0, 0, 2, 0, ⟨⟩) =
      (1 + 3 * Real.exp 1 + 5 * Real.exp 2 + 100 * Real.exp 10) /
        (1 + Real.exp 1 + Real.exp 2 + Real.exp 10) := by
  simp [masked, defaultScale_4, q4, k4, v4, Fin.sum_univ_four]
  ring_nf

private theorem exp1_gt_two : (2 : ℝ) < Real.exp 1 := by
  have := Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)
  linarith

private theorem exp1_lt_exp2 : Real.exp 1 < Real.exp 2 :=
  Real.exp_lt_exp.mpr (by norm_num)

private theorem exp2_gt_four : (4 : ℝ) < Real.exp 2 := by
  have hpow : (2 : ℝ) ^ 2 < (Real.exp 1) ^ 2 :=
    pow_lt_pow_left₀ exp1_gt_two (by norm_num) (by norm_num)
  rw [← Real.exp_nat_mul] at hpow
  norm_num at hpow
  exact hpow

private theorem exp10_gt_512_exp2 : 256 * Real.exp 2 < Real.exp 10 := by
  have hpow : (2 : ℝ) ^ 8 < (Real.exp 1) ^ 8 :=
    pow_lt_pow_left₀ exp1_gt_two (by norm_num) (by norm_num)
  rw [← Real.exp_nat_mul] at hpow
  norm_num at hpow
  have hmul : Real.exp 10 = Real.exp 2 * Real.exp 8 := by
    rw [← Real.exp_add]; norm_num
  have hpos : (0 : ℝ) < Real.exp 2 := Real.exp_pos 2
  rw [hmul]; nlinarith

/-- Reversed multi-tile CTA schedule `[(0, 0, 1), (0, 0, 0)]` covering both query tiles. -/
def reversedSched4 : List (Fin cfg4.B × Fin cfg4.H × Fin cfg4.qBlocks) :=
  [(0, 0, 1), (0, 0, 0)]

/-- **Closed Witness 1 (Multi-tile causal forward, reversed CTA schedule, active block-skip &
online-softmax rescaling).** -/
theorem witness_multi_tile_causal_forward :
    cfg4.causalLoopRange 0 = 1 ∧
    cfg4.causalLoopRange 1 = 2 ∧
    ∃ σFinal, runTileLangGrid cfg4 true reversedSched4 σ4 = some σFinal ∧
      σFinal.cell (cfg4.qGlobalAddr "Output" 0 0 0 0) = floatCell .fp16 (some 1) ∧
      σFinal.cell (cfg4.qGlobalAddr "Output" 0 0 1 0) =
        floatCell .fp16 (some ((1 + 3 * Real.exp 1) / (1 + Real.exp 1))) ∧
      σFinal.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) =
        floatCell .fp16 (some ((1 + 3 * Real.exp 1 + 5 * Real.exp 2) /
          (1 + Real.exp 1 + Real.exp 2))) ∧
      (2 : ℝ) < sdpa q4 k4 v4 (0, 0, 1, 0, ⟨⟩) ∧
      sdpa q4 k4 v4 (0, 0, 1, 0, ⟨⟩) < 3 ∧
      (3 : ℝ) < sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) ∧
      sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) < 5 ∧
      σFinal.cell sentinelAddr = floatCell .fp16 (some 42) := by
  have hskip0 : cfg4.causalLoopRange 0 = 1 := rfl
  have hskip1 : cfg4.causalLoopRange 1 = 2 := rfl
  have hnd : reversedSched4.Nodup := by decide
  have hcov : ∀ p : Fin cfg4.B × Fin cfg4.H × Fin cfg4.qBlocks, p ∈ reversedSched4 := by
    rintro ⟨bz, by_, bx⟩
    fin_cases bz; fin_cases by_; fin_cases bx <;> decide
  obtain ⟨σFinal, hrun, hout, hframe⟩ :=
    tilelang_causal_forward_grid_correct cfg4 q4 k4 v4 reversedSched4 hnd hcov σ4 inputsLoaded4
  have h0 := (hout 0 0 0 0).trans (by rw [sdpa4_row0])
  have h1 := (hout 0 0 1 0).trans (by rw [sdpa4_row1])
  have h2 := (hout 0 0 2 0).trans (by rw [sdpa4_row2])
  have he1 := exp1_gt_two
  have he2 := exp2_gt_four
  have hden1 : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hden2 : (0 : ℝ) < 1 + Real.exp 1 + Real.exp 2 := by positivity
  have h1lo : (2 : ℝ) < sdpa q4 k4 v4 (0, 0, 1, 0, ⟨⟩) := by
    rw [sdpa4_row1, lt_div_iff₀ hden1]; linarith
  have h1hi : sdpa q4 k4 v4 (0, 0, 1, 0, ⟨⟩) < 3 := by
    rw [sdpa4_row1, div_lt_iff₀ hden1]; linarith
  have h2lo : (3 : ℝ) < sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) := by
    rw [sdpa4_row2, lt_div_iff₀ hden2]; linarith
  have h2hi : sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) < 5 := by
    rw [sdpa4_row2, div_lt_iff₀ hden2]; linarith
  have hsent : σFinal.cell sentinelAddr = floatCell .fp16 (some 42) :=
    (hframe sentinelAddr 0 rfl (by decide)).trans rfl
  exact ⟨hskip0, hskip1, σFinal, hrun, h0, h1, h2, h1lo, h1hi, h2lo, h2hi, hsent⟩

/-- **Closed Witness 2 (Negative control: dropping `is_causal = True` strictly disagrees with
`Spec.sdpa`).** On query row `2` (`bx = 1, i = 0`) of the multi-tile fixture, causal attention
produces `< 5` while `runTileLangForward cfg4 false` attends to future key `j = 3` (`K = 10, V = 100`)
and produces `> 90`, proving strict cell disagreement. -/
theorem witness_noncausal_negative_control :
    (90 : ℝ) < masked (fun _ _ => True) q4 k4 v4 (0, 0, 2, 0, ⟨⟩) ∧
    ∃ σC σNC,
      runTileLangForward cfg4 true 0 0 1 σ4 = some σC ∧
      runTileLangForward cfg4 false 0 0 1 σ4 = some σNC ∧
      σC.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) =
        floatCell .fp16 (some (sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩))) ∧
      σNC.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) =
        floatCell .fp16 (some (masked (fun _ _ => True) q4 k4 v4 (0, 0, 2, 0, ⟨⟩))) ∧
      σNC.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) ≠
        σC.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) := by
  have he1 := exp1_gt_two
  have he1_lt2 := exp1_lt_exp2
  have he2 := exp2_gt_four
  have he10 := exp10_gt_512_exp2
  have hden2 : (0 : ℝ) < 1 + Real.exp 1 + Real.exp 2 := by positivity
  have hdenNC : (0 : ℝ) < 1 + Real.exp 1 + Real.exp 2 + Real.exp 10 := by positivity
  have hlt5 : sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) < 5 := by
    rw [sdpa4_row2, div_lt_iff₀ hden2]; linarith
  have hgt90 : (90 : ℝ) < masked (fun _ _ => True) q4 k4 v4 (0, 0, 2, 0, ⟨⟩) := by
    rw [unmasked4_row2, lt_div_iff₀ hdenNC]; linarith
  have hdiff : masked (fun _ _ => True) q4 k4 v4 (0, 0, 2, 0, ⟨⟩) ≠
      sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) := by linarith
  obtain ⟨σC, hrunC, houtC, _⟩ :=
    tilelang_causal_forward_cta_correct cfg4 0 0 1 q4 k4 v4 σ4 inputsLoaded4
  obtain ⟨σNC, hrunNC, houtNC⟩ :=
    tilelang_noncausal_forward_cta_correct cfg4 0 0 1 q4 k4 v4 σ4 inputsLoaded4
  obtain ⟨σNC', hrunNC', hne⟩ :=
    noncausal_disagrees_with_causal_sdpa cfg4 0 0 1 q4 k4 v4 σ4 inputsLoaded4 0 0 (by decide) hdiff
  have hEqNC : σNC' = σNC := Option.some.inj (hrunNC'.symm.trans hrunNC)
  rw [hEqNC] at hne
  have hC2 : σC.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) =
      floatCell .fp16 (some (sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩))) := houtC 0 0 (by decide)
  have hNC2 : σNC.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) =
      floatCell .fp16 (some (masked (fun _ _ => True) q4 k4 v4 (0, 0, 2, 0, ⟨⟩))) := houtNC 0 0 (by decide)
  refine ⟨hgt90, σC, σNC, hrunC, hrunNC, hC2, hNC2, ?_⟩
  rw [hC2]
  exact hne

/-- **Closed Witness 3 (Agreement between `reduceMaxWithBotContract` and signed A5.5
`reduceContract .max` on an asymmetric finite 2×2 tile).** -/
theorem witness_reduceMax_finite_agrees_with_a55 :
    let ag := cfg4.agent 0 0 1
    let src := cfg4.accS 0 0 1
    let dst := cfg4.scoresMax 0 0 1
    let σFinite : DistState :=
      { DistState.single default with
        cell := fun p =>
          if p.region = ⟨"acc_s"⟩ then
            floatCell .fp32 (some (if p.offset = 0 then 0 else if p.offset = 1 then 2
              else if p.offset = 2 then 2 else 20))
          else floatCell .fp32 ⊥ }
    ∃ σ_wb σ_a55,
      (reduceMaxWithBotContract ag src dst).run σFinite = some σ_wb ∧
      (reduceContract .max ag src dst 1 true).run σFinite = some σ_a55 ∧
      σ_wb.cell (dst.pointAddr [0]) = σ_a55.cell (dst.pointAddr [0]) ∧
      σ_wb.cell (dst.pointAddr [1]) = σ_a55.cell (dst.pointAddr [1]) := by
  intro ag src dst σFinite
  have hok : ReduceOk ag src dst 1 := reduceOk_row cfg4 0 0 1 "scores_max"
  have hwb := (reduceMaxWithBotContract ag src dst).run_eq_some_of_pre (σ := σFinite) hok
  have ha55 := (reduceContract .max ag src dst 1 true).run_eq_some_of_pre (σ := σFinite) hok
  have h0 := reduceMaxWithBot_eq_reduceContract_of_finite ag hok rfl hwb ha55 (o := [0])
    (Expr.mem_indices.2 (by decide)) rfl
    ⟨fun j => if j = 0 then 0 else 2, fun j hj => by
      have : j < 2 := by simpa [src, cfg4, Config.accS, dense2D, Expr.Region.extents] using hj
      interval_cases j <;> rfl⟩
  have h1 := reduceMaxWithBot_eq_reduceContract_of_finite ag hok rfl hwb ha55 (o := [1])
    (Expr.mem_indices.2 (by decide)) rfl
    ⟨fun j => if j = 0 then 2 else 20, fun j hj => by
      have : j < 2 := by simpa [src, cfg4, Config.accS, dense2D, Expr.Region.extents] using hj
      interval_cases j <;> rfl⟩
  exact ⟨_, _, hwb, ha55, h0, h1⟩

/-- **Closed Witness 4 (Pinned frontend admission, A3.6 `tileOps`, and `bind`).** -/
theorem witness_frontend_admission_and_tileops :
    flashattnProgram.accepted = true ∧
    flashattnProgram.fastMath = some true ∧
    flashattnProgram.tileOps.map (·.map (·.contract)) = .ok expectedTileOpNames ∧
    flashattnBoundSample true ≠ flashattnBoundSample false :=
  ⟨flashattnProgram_accepted, flashattnProgram_fastMath,
   flashattnProgram_tileOps_names, flashattnBoundSample_causal_ne_noncausal⟩

end

#axiomsClean witness_multi_tile_causal_forward
#axiomsClean witness_noncausal_negative_control
#axiomsClean witness_reduceMax_finite_agrees_with_a55
#axiomsClean witness_frontend_admission_and_tileops

#print_trust_assumptions witness_multi_tile_causal_forward
#print_trust_assumptions witness_noncausal_negative_control
#print_trust_assumptions witness_reduceMax_finite_agrees_with_a55
#print_trust_assumptions witness_frontend_admission_and_tileops

end VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check
