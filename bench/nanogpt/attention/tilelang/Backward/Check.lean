-- Closed zero-binder concrete witnesses for K-N.12 (#209): TileLang causal attention backward.
-- Zero `open private`, zero `native_decide`, zero `#guard`-only region-name premises.
import VeriTile.Triton.DSL.BoolTerms
import bench.nanogpt.attention.tilelang.Backward.Kernels
import bench.nanogpt.attention.tilelang.Backward.Correct
import bench.nanogpt.attention.tilelang.Backward.Correspondence
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Closed Concrete Witnesses for TileLang Causal Attention Backward (#209)

Five closed, zero-binder concrete witness theorems exercising the full verification stack:
1. `witness_multi_tile_causal_backward`: multi-tile `B=1, H=1, T=4, D=4, blockM=2, blockN=2`,
   reversed KV-CTA schedule `[(0, 0, 1), (0, 0, 0)]`, active causal backward block-skip
   (`causalLoopStart 0 = 0`, `causalLoopStart 1 = 1`), executing the compiled AST
   (`compileFlashAttnBwd flashattnBwdProgram = .ok plan`) through `execCompiledBwdGrid`,
   producing exact nonzero rational readbacks on all three output gradients
   (`dQ[0,0] = 0`, `dQ[1,0] = 1/8`, `dK[1,1] = 95/288`, `dV[1,0] = 13/12`), verifying
   permutation invariance of signed A5.6 `atomicRMW .add` emissions on `es.reverse`, and
   preserving a global sentinel cell `42`.
2. `witness_full_3stage_upstream_pipeline`: full 3-stage compiled pipeline
   (`flashattnBwdPreprocessProgram` → `flashattnBwdProgram` → `flashattnBwdPostprocessProgram`)
   at upstream block sizes (`prepBlk = 32, blockM = 32, blockN = 32, postBlk = 64` on
   `B=1, H=1, T=64, D=64`), matching `FA1Backward.attentionBackwardReal4DCausal` at
   `O = Spec.sdpa q k v` and `lse = lseBase2 (causalLseNat q k)`, with sentinel preservation.
3. `witness_noncausal_lookahead_negative_control`: on the `T=4, D=4` fixture, non-causal
   execution (`is_causal = false`) yields `dQ[0, 0] = 3/32 ≠ 0 = dQ_causal[0, 0]`, proving
   disagreement with `attentionBackwardReal4DCausal`.
4. `witness_missing_delta_negative_control`: on the `T=4, D=4` fixture, omitting `Delta`
   (`Delta = 0`) yields `dQ[1, 0] = 1/4 ≠ 1/8 = dQ_causal[1, 0]`, proving disagreement with
   `attentionBackwardReal4DCausal`.
5. `witness_correspondence_and_two_sided_mutations`: pins in-kernel compilation of all three
   quoted programs, rejection of all 8 AST-side one-line mutations, non-compilation of
   contract-side mutations, and concrete semantic disagreement (`0 ≠ 1/2` at `dQ[0, 0]`)
   between `compiledFlashAttnBwd` and `mutContractNoCausal` on the exact same initial state. -/

namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType RoundingModel TileIndex)
open VeriTile.Bench.NanoGPT.Attention
open VeriTile.Examples (sliceBH)
open VeriTile.Examples.FA1Backward
open VeriTile.Bench.NanoGPT.Attention.TileLang.Backward

noncomputable section

set_option maxRecDepth 16384
set_option maxHeartbeats 16000000

/-! ### Shared `B=1, H=1, T=4, D=4, blockM=2, blockN=2` Multi-Tile Fixture -/

def cfg4 : BwdConfig :=
  { B := 1, H := 1, T := 4, D := 4, blockM := 2, blockN := 2, kvBlocks := 2, qBlocks := 2
    hB := by decide, hH := by decide, hT := by decide, hD := by decide
    hBM := by decide, hBN := by decide, hKVDiv := by decide, hQDiv := by decide }

/-- Reversed KV-CTA schedule covering both KV blocks `(0, 0, 1)` then `(0, 0, 0)`. -/
def sched4Rev : List (Fin cfg4.B × Fin cfg4.H × Fin cfg4.kvBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩),
   (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩)]

private theorem sched4Rev_nodup : sched4Rev.Nodup := by decide

private theorem sched4Rev_cov : ∀ p : Fin cfg4.B × Fin cfg4.H × Fin cfg4.kvBlocks, p ∈ sched4Rev := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
  have hb0 : b = 0 := by omega
  have hh0 : h = 0 := by omega
  subst hb0; subst hh0
  have hk01 : k = 0 ∨ k = 1 := by omega
  rcases hk01 with rfl | rfl <;> simp [sched4Rev]

/-- Orthogonal-support fixture (`Q` on dim `1`, `K`/`V` on token `1` dim `0`, `dO` on dim `0`):
gives `Q · K = 0` identically (exact rational softmax weights) while producing nonzero
closed-form rational values in all three backward gradients (`dQ`, `dK`, `dV`). -/
def qFix : Tensor 1 1 4 4 := fun (_, _, _, d, _) => if d.val = 1 then 1 else 0
def kFix : Tensor 1 1 4 4 := fun (_, _, j, d, _) => if j.val = 1 ∧ d.val = 0 then 1 else 0
def vFix : Tensor 1 1 4 4 := fun (_, _, j, d, _) => if j.val = 1 ∧ d.val = 0 then 1 else 0
def dOFix : Tensor 1 1 4 4 := fun (_, _, _, d, _) => if d.val = 0 then 1 else 0

/-- Global sentinel address outside `{Delta, dQ, dK, dV, dQ_out}`. -/
def sentinelAddr : Addr := ⟨.global 0, ⟨"sentinel"⟩, 7⟩

/-- Build a clean global `DistState` for `cfg4` (`B=1, H=1, T=4, D=4`) holding
`Q, K, V, dO, lse, Delta`, zeroed `dQ`, and sentinel `42`. -/
def mkBwdState4 (q k v dO : Tensor 1 1 4 4)
    (lseNat deltaFn : TileIndex [1, 1, 4] → ℝ) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p = sentinelAddr then floatCell .fp32 (some 42)
      else if p.space = .global 0 then
        if p.region = ⟨"Q"⟩ then
          if hs : p.offset / 4 < 4 then
            floatCell .fp16 (some (q (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset / 4, hs⟩,
              ⟨p.offset % 4, Nat.mod_lt _ (by decide)⟩, ⟨⟩)))
          else floatCell .fp16 (some 0)
        else if p.region = ⟨"K"⟩ then
          if hs : p.offset / 4 < 4 then
            floatCell .fp16 (some (k (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset / 4, hs⟩,
              ⟨p.offset % 4, Nat.mod_lt _ (by decide)⟩, ⟨⟩)))
          else floatCell .fp16 (some 0)
        else if p.region = ⟨"V"⟩ then
          if hs : p.offset / 4 < 4 then
            floatCell .fp16 (some (v (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset / 4, hs⟩,
              ⟨p.offset % 4, Nat.mod_lt _ (by decide)⟩, ⟨⟩)))
          else floatCell .fp16 (some 0)
        else if p.region = ⟨"dO"⟩ then
          if hs : p.offset / 4 < 4 then
            floatCell .fp16 (some (dO (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset / 4, hs⟩,
              ⟨p.offset % 4, Nat.mod_lt _ (by decide)⟩, ⟨⟩)))
          else floatCell .fp16 (some 0)
        else if p.region = ⟨"lse"⟩ then
          if hs : p.offset < 4 then
            floatCell .fp32 (some (lseBase2 lseNat (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset, hs⟩, ⟨⟩)))
          else floatCell .fp32 (some 0)
        else if p.region = ⟨"Delta"⟩ then
          if hs : p.offset < 4 then
            floatCell .fp32 (some (deltaFn (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset, hs⟩, ⟨⟩)))
          else floatCell .fp32 (some 0)
        else floatCell .fp32 (some 0)
      else floatCell .fp32 (some 0) }

private theorem mkBwdState4_sentinel (q k v dO : Tensor 1 1 4 4)
    (lseNat deltaFn : TileIndex [1, 1, 4] → ℝ) :
    (mkBwdState4 q k v dO lseNat deltaFn).cell sentinelAddr = floatCell .fp32 (some 42) := by
  simp [mkBwdState4]

private theorem mkBwdState4_dQZero (q k v dO : Tensor 1 1 4 4)
    (lseNat deltaFn : TileIndex [1, 1, 4] → ℝ) :
    ∀ (b : Fin cfg4.B) (h : Fin cfg4.H) (s : Fin cfg4.T) (d : Fin cfg4.D),
      (mkBwdState4 q k v dO lseNat deltaFn).cell
        (global4DAddr cfg4.H cfg4.T cfg4.D "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0) := by
  intro b h s d
  simp [mkBwdState4, global4DAddr, sentinelAddr]

private theorem mkBwdState4_loaded (q k v dO : Tensor 1 1 4 4)
    (lseNat deltaFn : TileIndex [1, 1, 4] → ℝ) :
    BwdInputsLoaded cfg4 (mkBwdState4 q k v dO lseNat deltaFn) q k v dO lseNat deltaFn := by
  have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
  have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
  have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ x.isLt))
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b h s d
    have hb := hfin1 b; have hh := hfin1 h
    subst hb; subst hh
    change (mkBwdState4 q k v dO lseNat deltaFn).cell (global4DAddr 1 4 4 "Q" 0 0 s.val d.val) = _
    simp [mkBwdState4, global4DAddr, sentinelAddr, hdiv s d, hmod s d]; rfl
  · intro b h s d
    have hb := hfin1 b; have hh := hfin1 h
    subst hb; subst hh
    change (mkBwdState4 q k v dO lseNat deltaFn).cell (global4DAddr 1 4 4 "K" 0 0 s.val d.val) = _
    simp [mkBwdState4, global4DAddr, sentinelAddr, hdiv s d, hmod s d]; rfl
  · intro b h s d
    have hb := hfin1 b; have hh := hfin1 h
    subst hb; subst hh
    change (mkBwdState4 q k v dO lseNat deltaFn).cell (global4DAddr 1 4 4 "V" 0 0 s.val d.val) = _
    simp [mkBwdState4, global4DAddr, sentinelAddr, hdiv s d, hmod s d]; rfl
  · intro b h s d
    have hb := hfin1 b; have hh := hfin1 h
    subst hb; subst hh
    change (mkBwdState4 q k v dO lseNat deltaFn).cell (global4DAddr 1 4 4 "dO" 0 0 s.val d.val) = _
    simp [mkBwdState4, global4DAddr, sentinelAddr, hdiv s d, hmod s d]; rfl
  · intro b h s
    have hb := hfin1 b; have hh := hfin1 h
    subst hb; subst hh
    have hs4 : s.val < 4 := s.isLt
    change (mkBwdState4 q k v dO lseNat deltaFn).cell (global3DAddr 1 4 "lse" 0 0 s.val) = _
    simp [mkBwdState4, global3DAddr, sentinelAddr]; rw [if_pos hs4]; rfl
  · intro b h s
    have hb := hfin1 b; have hh := hfin1 h
    subst hb; subst hh
    have hs4 : s.val < 4 := s.isLt
    change (mkBwdState4 q k v dO lseNat deltaFn).cell (global3DAddr 1 4 "Delta" 0 0 s.val) = _
    simp [mkBwdState4, global3DAddr, sentinelAddr]; rw [if_pos hs4]; rfl

/-! ### Exact Closed-Form Calculations on the `T=4, D=4` Fixture -/

private theorem defaultScale_four : defaultScale 4 = (1 : ℝ) / 2 := by
  unfold defaultScale
  have h4 : Real.sqrt (4 : ℝ) = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
  norm_num [h4]

private theorem qFix_kFix_score_zero (i j : Fin 4) :
    VeriTile.Triton.StreamingAccumulator.scaledScore
      (sliceBH qFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH kFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (defaultScale 4) i j = 0 := by
  unfold VeriTile.Triton.StreamingAccumulator.scaledScore sliceBH
  rw [Fin.sum_univ_four]
  simp [qFix, kFix]

private theorem causalLseNat_fix (i : Fin 4) :
    causalLseNat qFix kFix (⟨0, by decide⟩, ⟨0, by decide⟩, i, ⟨⟩) = Real.log ((i.val : ℝ) + 1) := by
  unfold causalLseNat
  fin_cases i <;> simp [Fin.sum_univ_four, qFix, kFix]
  · congr 1; norm_cast
  · congr 1; norm_cast
  · congr 1; norm_cast

private theorem prob_causal_fix (i j : Fin 4) :
    probabilityMasked (fun a b => decide (b.val ≤ a.val))
      (sliceBH qFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH kFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBHLSE (causalLseNat qFix kFix) ⟨0, by decide⟩ ⟨0, by decide⟩)
      (defaultScale 4) i j =
      if j.val ≤ i.val then (1 : ℝ) / ((i.val : ℝ) + 1) else 0 := by
  unfold probabilityMasked probability sliceBHLSE
  rw [qFix_kFix_score_zero, causalLseNat_fix, zero_sub, Real.exp_neg, Real.exp_log (by positivity)]
  by_cases h : j.val ≤ i.val <;> simp [h]

private theorem dP_fix (i j : Fin 4) :
    dP (sliceBH vFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH dOFix ⟨0, by decide⟩ ⟨0, by decide⟩) i j =
      if j.val = 1 then 1 else 0 := by
  unfold dP sliceBH
  rw [Fin.sum_univ_four]
  fin_cases j <;> simp [vFix, dOFix]

private theorem rowCorr_causal_fix (i : Fin 4) :
    rowCorrectionMasked (fun a b => decide (b.val ≤ a.val))
      (sliceBH qFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH kFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH vFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH dOFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBHLSE (causalLseNat qFix kFix) ⟨0, by decide⟩ ⟨0, by decide⟩)
      (defaultScale 4) i =
      if 1 ≤ i.val then (1 : ℝ) / ((i.val : ℝ) + 1) else 0 := by
  unfold rowCorrectionMasked
  rw [Fin.sum_univ_four]
  simp only [prob_causal_fix, dP_fix]
  fin_cases i <;> norm_num

private theorem dS_causal_fix (i j : Fin 4) :
    dSMasked (fun a b => decide (b.val ≤ a.val))
      (sliceBH qFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH kFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH vFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH dOFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBHLSE (causalLseNat qFix kFix) ⟨0, by decide⟩ ⟨0, by decide⟩)
      (defaultScale 4) i j =
      if j.val ≤ i.val then
        ((1 : ℝ) / ((i.val : ℝ) + 1)) *
          ((if j.val = 1 then (1 : ℝ) else 0) - (if 1 ≤ i.val then (1 : ℝ) / ((i.val : ℝ) + 1) else 0))
      else 0 := by
  unfold dSMasked
  rw [prob_causal_fix, dP_fix, rowCorr_causal_fix]
  by_cases h : j.val ≤ i.val <;> simp [h]

private theorem bw_causal_fix_values :
    let bw := attentionBackwardReal4DCausal qFix kFix vFix dOFix (causalLseNat qFix kFix) (defaultScale 4)
    bw.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = 0 ∧
    bw.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = (1 : ℝ) / 8 ∧
    bw.dK (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨1, by decide⟩, ⟨⟩) = (95 : ℝ) / 288 ∧
    bw.dV (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = (13 : ℝ) / 12 := by
  dsimp only
  unfold attentionBackwardReal4DCausal attentionBackwardReal4DMasked attentionBackwardRealMasked
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp only; rw [Fin.sum_univ_four]; simp only [dS_causal_fix, sliceBH, kFix]; rw [defaultScale_four]; norm_num
  · dsimp only; rw [Fin.sum_univ_four]; simp only [dS_causal_fix, sliceBH, kFix]; rw [defaultScale_four]; norm_num
  · dsimp only; rw [Fin.sum_univ_four]; simp only [dS_causal_fix, sliceBH, qFix]; rw [defaultScale_four]; norm_num
  · dsimp only; rw [Fin.sum_univ_four]; simp only [prob_causal_fix, sliceBH, dOFix]; norm_num

/-! ### Witness 1: Multi-Tile Causal Backward via Compiled AST + Reversed Schedule + Permutation Invariance -/

theorem witness_multi_tile_causal_backward :
    let deltaCausal : TileIndex [1, 1, 4] → ℝ := fun (b, h, i, _) =>
      rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
        (sliceBH qFix b h) (sliceBH kFix b h) (sliceBH vFix b h) (sliceBH dOFix b h)
        (sliceBHLSE (causalLseNat qFix kFix) b h) (defaultScale 4) i
    let σ0 := mkBwdState4 qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
    -- Active causal backward block-skip on 2 KV blocks
    cfg4.causalLoopStart ⟨0, by decide⟩ = 0 ∧
    cfg4.causalLoopStart ⟨1, by decide⟩ = 1 ∧
    -- Compiled AST execution under reversed schedule produces exact nonzero rational outputs,
    -- permutation-invariant A5.6 atomic-add dQ, and preserves global sentinel 42
    ∃ plan σFinal es,
      compileFlashAttnBwd flashattnBwdProgram = .ok plan ∧
      execCompiledBwdGrid plan cfg4 true sched4Rev σ0 = some (σFinal, es) ∧
      σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some 0) ∧
      σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 1 0) = floatCell .fp32 (some ((1 : ℝ) / 8)) ∧
      σFinal.cell (global4DAddr 1 4 4 "dK" 0 0 1 1) = floatCell .fp16 (some ((95 : ℝ) / 288)) ∧
      σFinal.cell (global4DAddr 1 4 4 "dV" 0 0 1 0) = floatCell .fp16 (some ((13 : ℝ) / 12)) ∧
      (applyEmissions es.reverse σ0).cell (global4DAddr 1 4 4 "dQ" 0 0 1 0) =
        floatCell .fp32 (some ((1 : ℝ) / 8)) ∧
      σFinal.cell sentinelAddr = floatCell .fp32 (some 42) := by
  dsimp only
  refine ⟨rfl, rfl, ?_⟩
  let deltaCausal : TileIndex [1, 1, 4] → ℝ := fun (b, h, i, _) =>
    rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
      (sliceBH qFix b h) (sliceBH kFix b h) (sliceBH vFix b h) (sliceBH dOFix b h)
      (sliceBHLSE (causalLseNat qFix kFix) b h) (defaultScale 4) i
  let σ0 := mkBwdState4 qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
  obtain ⟨plan, σFinal, es, hcomp, hrun, _, hvals, hperm, hfr⟩ :=
    compiled_causal_backward_correct cfg4 qFix kFix vFix dOFix (causalLseNat qFix kFix)
      sched4Rev sched4Rev_nodup sched4Rev_cov σ0
      (mkBwdState4_loaded qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)
      (mkBwdState4_dQZero qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)
  obtain ⟨hdQ0, hdQ1, hdK11, hdV10⟩ := bw_causal_fix_values
  refine ⟨plan, σFinal, es, hcomp, hrun, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := (hvals ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
    dsimp only [cfg4] at h; rw [hdQ0] at h; exact h
  · have h := (hvals ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩).1
    dsimp only [cfg4] at h; rw [hdQ1] at h; exact h
  · have h := (hvals ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩).2.1
    dsimp only [cfg4] at h; rw [hdK11] at h; exact h
  · have h := (hvals ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩).2.2
    dsimp only [cfg4] at h; rw [hdV10] at h; exact h
  · have h := hperm es.reverse (List.reverse_perm es)
      ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩
    dsimp only [cfg4] at h; rw [hdQ1] at h; exact h
  · exact (hfr sentinelAddr rfl (by simp [sentinelAddr]) (by simp [sentinelAddr]) (by simp [sentinelAddr])).trans
      (mkBwdState4_sentinel qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)

/-! ### Witness 2: Full 3-Stage Upstream Block-Size Pipeline (`blk=32 / 32 / 64` on `T=64, D=64`) -/

def pipeCfg64 : PipelineConfig :=
  { prep := { B := 1, H := 1, T := 64, D := 64, blk := 32, seqBlocks := 2, dimBlocks := 2
              hB := by decide, hH := by decide, hT := by decide, hD := by decide
              hBlk := by decide, hSeqDiv := by decide, hDimDiv := by decide }
    bwd := { B := 1, H := 1, T := 64, D := 64, blockM := 32, blockN := 32, kvBlocks := 2, qBlocks := 2
             hB := by decide, hH := by decide, hT := by decide, hD := by decide
             hBM := by decide, hBN := by decide, hKVDiv := by decide, hQDiv := by decide }
    post := { B := 1, H := 1, T := 64, D := 64, blk := 64, seqBlocks := 1
              hB := by decide, hH := by decide, hT := by decide, hD := by decide
              hBlk := by decide, hSeqDiv := by decide }
    hB1 := rfl, hH1 := rfl, hT1 := rfl, hD1 := rfl
    hB2 := rfl, hH2 := rfl, hT2 := rfl, hD2 := rfl }

def zeroTensor64 : Tensor 1 1 64 64 := fun _ => 0

def mkPipeState64 : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p = sentinelAddr then floatCell .fp32 (some 42)
      else if hlt : p.space = .global 0 ∧ p.region = ⟨"lse"⟩ ∧ p.offset < 64 then
        floatCell .fp32 (some (lseBase2 (causalLseNat zeroTensor64 zeroTensor64)
          (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset, hlt.2.2⟩, ⟨⟩)))
      else if p.space = .global 0 ∧ (p.region = ⟨"Q"⟩ ∨ p.region = ⟨"K"⟩ ∨
          p.region = ⟨"V"⟩ ∨ p.region = ⟨"O"⟩ ∨ p.region = ⟨"dO"⟩) then
        floatCell .fp16 (some 0)
      else floatCell .fp32 (some 0) }

private theorem sdpa_zero64 : sdpa zeroTensor64 zeroTensor64 zeroTensor64 = zeroTensor64 := by
  funext ⟨b, h, s, d, u⟩
  unfold sdpa masked
  simp only [zeroTensor64, mul_zero, Finset.sum_const_zero, zero_div]

private def prepSched64 : List (Fin pipeCfg64.prep.B × Fin pipeCfg64.prep.H × Fin pipeCfg64.prep.seqBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩),
   (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩)]

private def bwdSched64 : List (Fin pipeCfg64.bwd.B × Fin pipeCfg64.bwd.H × Fin pipeCfg64.bwd.kvBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩),
   (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩)]

private def postSched64 : List (Fin pipeCfg64.post.B × Fin pipeCfg64.post.H × Fin pipeCfg64.post.seqBlocks) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩)]

private theorem prepSched64_nd : prepSched64.Nodup := by decide
private theorem bwdSched64_nd : bwdSched64.Nodup := by decide
private theorem postSched64_nd : postSched64.Nodup := by decide

private theorem prepSched64_cov : ∀ p, p ∈ prepSched64 := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
  have : b = 0 := by omega
  have : h = 0 := by omega
  subst_vars
  have : k = 0 ∨ k = 1 := by omega
  rcases this with rfl | rfl <;> simp [prepSched64]

private theorem bwdSched64_cov : ∀ p, p ∈ bwdSched64 := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
  have : b = 0 := by omega
  have : h = 0 := by omega
  subst_vars
  have : k = 0 ∨ k = 1 := by omega
  rcases this with rfl | rfl <;> simp [bwdSched64]

private theorem postSched64_cov : ∀ p, p ∈ postSched64 := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 1 at hk
  have : b = 0 := by omega
  have : h = 0 := by omega
  have : k = 0 := by omega
  subst_vars; simp [postSched64]

theorem witness_full_3stage_upstream_pipeline :
    let bw := attentionBackwardReal4DCausal zeroTensor64 zeroTensor64 zeroTensor64 zeroTensor64
      (causalLseNat zeroTensor64 zeroTensor64) (defaultScale pipeCfg64.bwd.D)
    ∃ pPrep pBwd pPost σFinal es,
      compileFlashAttnBwdPrep flashattnBwdPreprocessProgram = .ok pPrep ∧
      compileFlashAttnBwd flashattnBwdProgram = .ok pBwd ∧
      compileFlashAttnBwdPost flashattnBwdPostprocessProgram = .ok pPost ∧
      pPrep.blk = 32 ∧ pPost.blk = 64 ∧
      execCompiledPipeline pPrep pBwd pPost pipeCfg64 true prepSched64 bwdSched64 postSched64 mkPipeState64 =
        some (σFinal, es) ∧
      (∀ (b : Fin pipeCfg64.bwd.B) (h : Fin pipeCfg64.bwd.H)
          (s : Fin pipeCfg64.bwd.T) (d : Fin pipeCfg64.bwd.D),
        σFinal.cell (global4DAddr pipeCfg64.bwd.H pipeCfg64.bwd.T pipeCfg64.bwd.D "dQ_out" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dQ (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr pipeCfg64.bwd.H pipeCfg64.bwd.T pipeCfg64.bwd.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dK (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr pipeCfg64.bwd.H pipeCfg64.bwd.T pipeCfg64.bwd.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dV (b, h, s, d, ⟨⟩)))) ∧
      σFinal.cell sentinelAddr = floatCell .fp32 (some 42) := by
  dsimp only
  have hPipeCell : ∀ (nm : String) (b : Fin 1) (h : Fin 1) (s : Fin 64) (d : Fin 64),
      nm ≠ "sentinel" → nm ≠ "lse" →
      nm ∈ (["Q", "K", "V", "O", "dO"] : List String) →
      mkPipeState64.cell (global4DAddr 1 64 64 nm b.val h.val s.val d.val) = floatCell .fp16 (some 0) := by
    intro nm b h s d hns hnl hin
    unfold mkPipeState64
    dsimp only
    rw [if_neg (by intro heq; exact hns (congrArg (fun a => a.region.name) heq))]
    rw [dif_neg (by intro h1; exact hnl (congrArg (fun r => r.name) h1.2.1))]
    rw [if_pos (by
      refine ⟨rfl, ?_⟩
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hin
      rcases hin with rfl | rfl | rfl | rfl | rfl <;> simp [global4DAddr])]
  have hQ : Tensor4DLoaded "Q" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "Q" b h s d (by decide) (by decide) (by decide)
  have hK : Tensor4DLoaded "K" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "K" b h s d (by decide) (by decide) (by decide)
  have hV : Tensor4DLoaded "V" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "V" b h s d (by decide) (by decide) (by decide)
  have hO : Tensor4DLoaded "O" .fp16 mkPipeState64 (sdpa zeroTensor64 zeroTensor64 zeroTensor64) := by
    rw [sdpa_zero64]
    exact fun b h s d => hPipeCell "O" b h s d (by decide) (by decide) (by decide)
  have hDO : Tensor4DLoaded "dO" .fp16 mkPipeState64 zeroTensor64 := fun b h s d =>
    hPipeCell "dO" b h s d (by decide) (by decide) (by decide)
  have hLSE : Tensor3DLoaded "lse" .fp32 mkPipeState64
      (lseBase2 (causalLseNat zeroTensor64 zeroTensor64)) := fun b h s => by
    have hb : b = ⟨0, by decide⟩ := Fin.ext (by omega)
    have hh : h = ⟨0, by decide⟩ := Fin.ext (by omega)
    subst hb; subst hh
    unfold mkPipeState64
    dsimp only
    rw [if_neg (by intro heq; have := congrArg (fun a => a.region.name) heq; simp [global3DAddr, sentinelAddr] at this)]
    have hcond : (global3DAddr 1 64 "lse" 0 0 s.val).space = .global 0 ∧
        (global3DAddr 1 64 "lse" 0 0 s.val).region = ⟨"lse"⟩ ∧
        (global3DAddr 1 64 "lse" 0 0 s.val).offset < 64 := by
      refine ⟨rfl, rfl, ?_⟩
      simp [global3DAddr, s.isLt]
    rw [dif_pos hcond]
    have hsEq : (⟨(global3DAddr 1 64 "lse" 0 0 s.val).offset, hcond.2.2⟩ : Fin 64) = s :=
      Fin.ext (by simp [global3DAddr])
    rw [hsEq]
  have hDQZ : ∀ (b : Fin 1) (h : Fin 1) (s : Fin 64) (d : Fin 64),
      mkPipeState64.cell (global4DAddr 1 64 64 "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0) := by
    intro b h s d
    unfold mkPipeState64
    dsimp only
    rw [if_neg (by intro heq; have := congrArg (fun a => a.region.name) heq; simp [global4DAddr, sentinelAddr] at this)]
    rw [dif_neg (by intro h1; have := congrArg (fun r => r.name) h1.2.1; simp [global4DAddr] at this)]
    rw [if_neg (by intro h1; rcases h1.2 with h2 | h2 | h2 | h2 | h2 <;> (have := congrArg (fun r => r.name) h2; simp [global4DAddr] at this))]
  obtain ⟨pPrep, pBwd, pPost, σFinal, es, hcp, hcb, hcpo, hrun, _, hvals, hfr⟩ :=
    compiled_pipeline_causal_backward_correct pipeCfg64
      zeroTensor64 zeroTensor64 zeroTensor64 zeroTensor64
      prepSched64 bwdSched64 postSched64
      prepSched64_nd prepSched64_cov bwdSched64_nd bwdSched64_cov postSched64_nd postSched64_cov
      mkPipeState64 hQ hK hV hO hDO hLSE hDQZ
  have hblkP : pPrep.blk = 32 :=
    (Except.ok.inj (compileFlashAttnBwdPrep_ok.symm.trans hcp)) ▸ rfl
  have hblkPo : pPost.blk = 64 :=
    (Except.ok.inj (compileFlashAttnBwdPost_ok.symm.trans hcpo)) ▸ rfl
  refine ⟨pPrep, pBwd, pPost, σFinal, es, hcp, hcb, hcpo, hblkP, hblkPo, hrun, hvals, ?_⟩
  exact (hfr sentinelAddr rfl (by simp [sentinelAddr]) (by simp [sentinelAddr])
    (by simp [sentinelAddr]) (by simp [sentinelAddr]) (by simp [sentinelAddr])).trans
    (by unfold mkPipeState64; dsimp only; rw [if_pos rfl])

/-! ### Witness 3: Non-Causal Lookahead Negative Control (`3/32 ≠ 0` at `dQ[0, 0]`) -/

def nonCausalLseFix : TileIndex [1, 1, 4] → ℝ := fun _ => Real.log 4

private theorem prob_noncausal_fix (i j : Fin 4) :
    probability (sliceBH qFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH kFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBHLSE nonCausalLseFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (defaultScale 4) i j = (1 : ℝ) / 4 := by
  unfold probability sliceBHLSE nonCausalLseFix
  rw [qFix_kFix_score_zero, zero_sub, Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

private theorem rowCorr_noncausal_fix (i : Fin 4) :
    rowCorrection (sliceBH qFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH kFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH vFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBH dOFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (sliceBHLSE nonCausalLseFix ⟨0, by decide⟩ ⟨0, by decide⟩)
      (defaultScale 4) i = (1 : ℝ) / 4 := by
  unfold rowCorrection
  rw [Fin.sum_univ_four]
  simp only [prob_noncausal_fix, dP_fix]
  norm_num

private theorem dQ_noncausal_fix_00 :
    (attentionBackwardReal4D qFix kFix vFix dOFix nonCausalLseFix (defaultScale 4)).dQ
      (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = (3 : ℝ) / 32 := by
  unfold attentionBackwardReal4D attentionBackwardReal dS
  dsimp only
  rw [Fin.sum_univ_four]
  simp only [prob_noncausal_fix, dP_fix, rowCorr_noncausal_fix, sliceBH, kFix]
  rw [defaultScale_four]
  norm_num

private theorem floatCell_fp32_ne {a b : ℝ} (hne : a ≠ b) :
    floatCell .fp32 (some a) ≠ floatCell .fp32 (some b) := by
  intro heq
  have hval := congrArg (readFloat .fp32) heq
  simp [floatCell, MemCell.of, readFloat, MemCell.readAs, FloatDType.toWithBot] at hval
  exact hne (Option.some.inj hval)

theorem witness_noncausal_lookahead_negative_control :
    let deltaNC : TileIndex [1, 1, 4] → ℝ := fun (b, h, i, _) =>
      rowCorrection (sliceBH qFix b h) (sliceBH kFix b h) (sliceBH vFix b h) (sliceBH dOFix b h)
        (sliceBHLSE nonCausalLseFix b h) (defaultScale 4) i
    let σNC := mkBwdState4 qFix kFix vFix dOFix nonCausalLseFix deltaNC
    let bwCausal := attentionBackwardReal4DCausal qFix kFix vFix dOFix (causalLseNat qFix kFix) (defaultScale 4)
    ∃ σFinal es,
      runBwdGrid cfg4 false sched4Rev σNC = some (σFinal, es) ∧
      σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some ((3 : ℝ) / 32)) ∧
      σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) ≠
        floatCell .fp32 (some (bwCausal.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨⟩))) := by
  dsimp only
  let deltaNC : TileIndex [1, 1, 4] → ℝ := fun (b, h, i, _) =>
    rowCorrection (sliceBH qFix b h) (sliceBH kFix b h) (sliceBH vFix b h) (sliceBH dOFix b h)
      (sliceBHLSE nonCausalLseFix b h) (defaultScale 4) i
  let σNC := mkBwdState4 qFix kFix vFix dOFix nonCausalLseFix deltaNC
  obtain ⟨σFinal, es, hrun, hvals⟩ :=
    tilelang_noncausal_backward_grid_correct cfg4 qFix kFix vFix dOFix nonCausalLseFix
      sched4Rev sched4Rev_nodup sched4Rev_cov σNC
      (mkBwdState4_loaded qFix kFix vFix dOFix nonCausalLseFix deltaNC)
      (mkBwdState4_dQZero qFix kFix vFix dOFix nonCausalLseFix deltaNC)
  have hcell : σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some ((3 : ℝ) / 32)) := by
    have h := (hvals ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
    dsimp only [cfg4] at h; rw [dQ_noncausal_fix_00] at h; exact h
  refine ⟨σFinal, es, hrun, hcell, ?_⟩
  rw [hcell, bw_causal_fix_values.1]
  exact floatCell_fp32_ne (by norm_num)

/-! ### Witness 4: Missing-`Delta` Negative Control (`1/4 ≠ 1/8` at `dQ[1, 0]`) -/

theorem witness_missing_delta_negative_control :
    let σZeroDel := mkBwdState4 qFix kFix vFix dOFix (causalLseNat qFix kFix) (fun _ => 0)
    let bwCausal := attentionBackwardReal4DCausal qFix kFix vFix dOFix (causalLseNat qFix kFix) (defaultScale 4)
    ∃ σFinal es,
      runBwdGrid cfg4 true sched4Rev σZeroDel = some (σFinal, es) ∧
      σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 1 0) = floatCell .fp32 (some ((1 : ℝ) / 4)) ∧
      σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 1 0) ≠
        floatCell .fp32 (some (bwCausal.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩, ⟨⟩))) := by
  dsimp only
  let σZeroDel := mkBwdState4 qFix kFix vFix dOFix (causalLseNat qFix kFix) (fun _ => 0)
  obtain ⟨σFinal, es, hrun, _, hvals, _, _⟩ :=
    bwd_grid_correct_gen cfg4 true qFix kFix vFix dOFix (causalLseNat qFix kFix) (fun _ => 0)
      sched4Rev sched4Rev_nodup sched4Rev_cov σZeroDel
      (mkBwdState4_loaded qFix kFix vFix dOFix (causalLseNat qFix kFix) (fun _ => 0))
      (mkBwdState4_dQZero qFix kFix vFix dOFix (causalLseNat qFix kFix) (fun _ => 0))
  have hbvT : bwdVisible true = (fun (i j : Fin 4) => decide (j.val ≤ i.val)) := by
    funext i j; rfl
  have hcalc : (defaultScale 4 * Finset.univ.sum fun keyIdx : Fin 4 =>
      bwdDSVal true qFix kFix vFix dOFix (causalLseNat qFix kFix) (fun _ => 0)
        ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ keyIdx *
        kFix (⟨0, by decide⟩, ⟨0, by decide⟩, keyIdx, ⟨0, by decide⟩, ⟨⟩)) = (1 : ℝ) / 4 := by
    rw [Fin.sum_univ_four]
    simp only [bwdDSVal, bwdPVal, hbvT, prob_causal_fix, dP_fix, kFix]
    rw [defaultScale_four]
    norm_num
  have hcell : σFinal.cell (global4DAddr 1 4 4 "dQ" 0 0 1 0) = floatCell .fp32 (some ((1 : ℝ) / 4)) := by
    have h := (hvals ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩).1
    exact h.trans (congrArg (fun x => floatCell .fp32 (some x)) hcalc)
  refine ⟨σFinal, es, hrun, hcell, ?_⟩
  rw [hcell, bw_causal_fix_values.2.1]
  exact floatCell_fp32_ne (by norm_num)

/-! ### Witness 5: End-to-End Correspondence + Two-Sided One-Line Mutation Negative Controls -/

theorem witness_correspondence_and_two_sided_mutations :
    -- All 3 quoted Kernels.lean programs compile in-kernel
    compileFlashAttnBwdPrep flashattnBwdPreprocessProgram = .ok compiledFlashAttnBwdPrep ∧
    compileFlashAttnBwd flashattnBwdProgram = .ok compiledFlashAttnBwd ∧
    compileFlashAttnBwdPost flashattnBwdPostprocessProgram = .ok compiledFlashAttnBwdPost ∧
    -- Side 1: all 8 AST-side one-line mutations are rejected
    (compileFlashAttnBwd mutBwdStrictCausal).isOk = false ∧
    (compileFlashAttnBwd mutBwdDropTransA).isOk = false ∧
    (compileFlashAttnBwd mutBwdDropDelta).isOk = false ∧
    (compileFlashAttnBwd mutBwdDropSmScale).isOk = false ∧
    (compileFlashAttnBwd mutBwdDropAtomicAdd).isOk = false ∧
    (compileFlashAttnBwd mutBwdDropCausalMask).isOk = false ∧
    (compileFlashAttnBwdPrep mutPrepWrongReduceAxis).isOk = false ∧
    (compileFlashAttnBwdPost mutPostWrongDst).isOk = false ∧
    -- Side 2: contract-side mutations are both uncompilable AND semantically distinct (0 ≠ 1/2 at dQ[0,0])
    compileFlashAttnBwd flashattnBwdProgram ≠ .ok mutContractNoCausal ∧
    compileFlashAttnBwd flashattnBwdProgram ≠ .ok mutContractDropDelta ∧
    (let deltaCausal : TileIndex [1, 1, 4] → ℝ := fun (b, h, i, _) =>
      rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
        (sliceBH qFix b h) (sliceBH kFix b h) (sliceBH vFix b h) (sliceBH dOFix b h)
        (sliceBHLSE (causalLseNat qFix kFix) b h) (defaultScale 4) i
     let σ0 := mkBwdState4 qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
     ∃ σGood σBad esGood esBad,
       execCompiledBwdGrid compiledFlashAttnBwd cfg4 true sched4Rev σ0 = some (σGood, esGood) ∧
       execCompiledBwdGrid mutContractNoCausal cfg4 true sched4Rev σ0 = some (σBad, esBad) ∧
       σGood.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some 0) ∧
       σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some ((1 : ℝ) / 2)) ∧
       σGood.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) ≠
         σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0)) := by
  refine ⟨compileFlashAttnBwdPrep_ok, compileFlashAttnBwd_ok, compileFlashAttnBwdPost_ok,
    mutBwdStrictCausal_rejected, mutBwdDropTransA_rejected, mutBwdDropDelta_rejected,
    mutBwdDropSmScale_rejected, mutBwdDropAtomicAdd_rejected, mutBwdDropCausalMask_rejected,
    mutPrepWrongReduceAxis_rejected, mutPostWrongDst_rejected,
    mutContractNoCausal_ne_compiled, mutContractDropDelta_ne_compiled, ?_⟩
  dsimp only
  let deltaCausal : TileIndex [1, 1, 4] → ℝ := fun (b, h, i, _) =>
    rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
      (sliceBH qFix b h) (sliceBH kFix b h) (sliceBH vFix b h) (sliceBH dOFix b h)
      (sliceBHLSE (causalLseNat qFix kFix) b h) (defaultScale 4) i
  let σ0 := mkBwdState4 qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
  have hbvT : bwdVisible true = (fun (i j : Fin 4) => decide (j.val ≤ i.val)) := by
    funext i j; rfl
  have hGoodVal : (defaultScale 4 * Finset.univ.sum fun keyIdx : Fin 4 =>
      bwdDSVal true qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
        ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ keyIdx *
        kFix (⟨0, by decide⟩, ⟨0, by decide⟩, keyIdx, ⟨0, by decide⟩, ⟨⟩)) = 0 := by
    rw [Fin.sum_univ_four]
    simp only [bwdDSVal, bwdPVal, hbvT, prob_causal_fix, dP_fix, deltaCausal, rowCorr_causal_fix, kFix]
    rw [defaultScale_four]
    norm_num
  have hBadVal : (defaultScale 4 * Finset.univ.sum fun keyIdx : Fin 4 =>
      bwdDSVal false qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
        ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ keyIdx *
        kFix (⟨0, by decide⟩, ⟨0, by decide⟩, keyIdx, ⟨0, by decide⟩, ⟨⟩)) = (1 : ℝ) / 2 := by
    have hlse0 : causalLseNat qFix kFix (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = 0 := by
      simpa using causalLseNat_fix ⟨0, by decide⟩
    rw [Fin.sum_univ_four]
    simp only [bwdDSVal, bwdPVal, bwdVisible, probabilityMasked, probability, sliceBHLSE,
      qFix_kFix_score_zero, hlse0, dP_fix, deltaCausal, rowCorr_causal_fix,
      kFix, sub_zero, Real.exp_zero]
    rw [defaultScale_four]
    norm_num
  obtain ⟨σGood, esGood, hrunGood, _, hvalsGood, _, _⟩ :=
    bwd_grid_correct_gen cfg4 true qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
      sched4Rev sched4Rev_nodup sched4Rev_cov σ0
      (mkBwdState4_loaded qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)
      (mkBwdState4_dQZero qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)
  obtain ⟨σBad, esBad, hrunBad, _, hvalsBad, _, _⟩ :=
    bwd_grid_correct_gen cfg4 false qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal
      sched4Rev sched4Rev_nodup sched4Rev_cov σ0
      (mkBwdState4_loaded qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)
      (mkBwdState4_dQZero qFix kFix vFix dOFix (causalLseNat qFix kFix) deltaCausal)
  have hmutGrid : execCompiledBwdGrid mutContractNoCausal cfg4 true sched4Rev σ0 =
      runBwdGrid cfg4 false sched4Rev σ0 := by
    unfold execCompiledBwdGrid runBwdGrid
    congr 1; funext acc c
    rw [execMutContractNoCausal_eq_noncausal]
  have hcG : σGood.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some 0) := by
    have h := (hvalsGood ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
    exact h.trans (congrArg (fun x => floatCell .fp32 (some x)) hGoodVal)
  have hcB : σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some ((1 : ℝ) / 2)) := by
    have h := (hvalsBad ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
    exact h.trans (congrArg (fun x => floatCell .fp32 (some x)) hBadVal)
  refine ⟨σGood, σBad, esGood, esBad,
    (execCompiledBwdGrid_eq_runBwdGrid cfg4 true sched4Rev σ0).trans hrunGood,
    hmutGrid.trans hrunBad, hcG, hcB, ?_⟩
  rw [hcG, hcB]
  exact floatCell_fp32_ne (by norm_num)

end

#axiomsClean witness_multi_tile_causal_backward
#axiomsClean witness_full_3stage_upstream_pipeline
#axiomsClean witness_noncausal_lookahead_negative_control
#axiomsClean witness_missing_delta_negative_control
#axiomsClean witness_correspondence_and_two_sided_mutations

#print_trust_assumptions witness_multi_tile_causal_backward
#print_trust_assumptions witness_full_3stage_upstream_pipeline
#print_trust_assumptions witness_noncausal_lookahead_negative_control
#print_trust_assumptions witness_missing_delta_negative_control
#print_trust_assumptions witness_correspondence_and_two_sided_mutations

end VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check
