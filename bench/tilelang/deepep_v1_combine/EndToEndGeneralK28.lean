/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import bench.tilelang.deepep_v1_combine.EndToEndMultiChannelChain
import bench.tilelang.deepep_v1_combine.ParametricS4General

/-!
# Unbroken End-to-End S4 State Chain with General Non-Blocking K28 (`#2600` Gap 4)

Additive end-to-end composition module upgrading K28 (`combine.py`) in the unbroken multi-channel
DeepEP v1 S4 state chain from `extendedCombineS4Launch` (`ParametricS4Extended.lean`, fixed
coordinator cadence + `retireWH` substitution + `hCap` baked into `ExtendedCombineParams`) to
`generalCombineS4Launch` (`ParametricS4General.lean`, exact non-blocking `DC:239–265` coordinator
loop + real CTA-shared `warp_retired` array `DC:230–232, 350` + safety/liveness decoupling).

## Composed Theorems
1. `deepep_general_k28_state_chain_repaired`: single-iteration unbroken S4 state chain
   `k22MultiRankLaunch → repairedExtK23Launch → extendedDispatchLaunch → applyLocalExpertsExt →
   repairedExtK27Launch → generalCombineS4Launch` with `SoundLaunch`/`Safe`/`DRF`/`¬ Fault`/
   `ImplementsAll` / exact `moeCombine` & `topkExpertEvalExt` / channel drain under the weaker
   `hChunkLeCap : k28Chunk ≤ k28Cap` ONLY (no `hCap` required!).
2. `deepep_general_k28_state_chain_completes`: symbolic existential completeness of the unbroken
   single-iteration chain under `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`.
3. `deepep_general_k28_cached_state_chain_repaired`: two-iteration cached unbroken S4 state chain
   (Iteration 1 ending in `generalCombineS4Launch` → Iteration 2 directly from `f28.mem` via
   `repairedExtK24Launch → extendedCachedDispatchLaunch → applyLocalExpertsExt →
   repairedExtK27Launch → resetK28GeneralSharedMem → generalCombineS4Launch`), under
   `hChunkLeCap : k28Chunk ≤ k28Cap` ONLY.
4. `deepep_general_k28_cached_state_chain_completes`: symbolic existential completeness of the
   two-iteration cached unbroken S4 state chain under `hCap`.
5. Negative controls:
   - `neg_general_k28_hCap_sharp_deadlock`: parametric & concrete sharpness control proving
     `Safe ∧ ImplementsAll ∧ ¬ Completes` whenever `cap < chunk + (numRedWarps - 1)`.
   - `neg_general_k28_controls_composed`: after ANY complete unbroken `K22 → ExtK23 → ExtK25 →
     applyLocalExpertsExt → ExtK27` run yielding `f27.mem`, on any ring-reusing cross-rank channel,
     `headStoreRelaxed := true` (G2(a)), `ctaSharedPlain := true` (G3), `warpRetiredPlain := true`
     (isolated `warp_retired`), two-flag (`headStoreRelaxed := true, ctaSharedPlain := true`) all
     break `DRF`, and `symmOn := false` breaks `Safe`.
6. Zero-binder concrete non-vacuity witnesses:
   - `deepep_general_k28_state_chain_concrete_witness` (2-rank two-iteration cached chain),
   - `deepep_general_k28_threeRank_state_chain_concrete_witness` (3-rank chain),
   - `deepep_general_k28_negative_controls_concrete_witness` (`hCap` sharpness deadlock + composed
     G2(a) / G3 / isolated `warp_retired` / two-flag / `symmOn := false` controls).
-/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Layout
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
open VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (mkGarbageSendHeadState mkNotifyState endOffset_dispatchParams_eq_endOffset)
open VeriTile.Bench.TileScaleDeepEPV1Combine
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain

/-! ## 1. General K28 Parameter Adapter, Shared-Memory Reset, and Stage Bridges -/

/-- Construct `GeneralCombineParams` aligned directly with `ExtendedDispatchParams`'s multi-channel,
multi-hidden geometry under `hChunkLeCap : k28Chunk ≤ k28Cap` ONLY (decoupled from liveness
`hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`). -/
def genCombineParamsOfDispatch (E : ExtendedDispatchParams)
    (R : MoERouting E.numRanks E.numTokens)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel) :
    GeneralCombineParams where
  n := E.numRanks
  T := E.numTokens
  cap := k28Cap
  numChannels := E.numChannels
  hidden := E.hidden
  chunk := k28Chunk
  numRedWarps := numRedWarps
  hChannels := E.hChannels
  hHidden := E.hHidden
  hChunk := hChunk
  hRedWarps := hRedWarps
  hChunkLeCap := hChunkLeCap
  hSentinel := hSentinel
  R := R
  off c s d := E.rankOffset s d + E.chStartOffset c s d

/-- Pure CTA-shared memory initialization for general K28 (`DC:230–237`), zeroing
`shared_channel_tail_idx`, `warp_channel_head_idx`, and `warp_retired` across every CTA while
preserving `numRanks` and every global cell verbatim. -/
def resetK28GeneralSharedMem (σ : DistState) : DistState where
  numRanks := σ.numRanks
  cell p :=
    match p.space with
    | .shared _ =>
      if p.region.name = "shared_channel_tail_idx" ∨
          p.region.name = "warp_channel_head_idx" ∨
          p.region.name = "warp_retired" then
        .of .nat 0
      else σ.cell p
    | _ => σ.cell p
  context := σ.context

theorem resetK28GeneralSharedMem_numRanks (σ : DistState) :
    (resetK28GeneralSharedMem σ).numRanks = σ.numRanks := rfl

theorem resetK28GeneralSharedMem_genStart (G : GeneralCombineParams) (σ : DistState) :
    GenStartS4 G (resetK28GeneralSharedMem σ) :=
  ⟨fun _ _ _ => by simp [resetK28GeneralSharedMem, extSharedTail],
   fun _ _ _ _ => by simp [resetK28GeneralSharedMem, extWarpHead],
   fun _ _ _ => by simp [resetK28GeneralSharedMem, extWarpRetired]⟩

theorem resetK28GeneralSharedMem_cell_global (σ : DistState) (r : Rank)
    (reg : VeriTile.Triton.RegionName) (off : Nat) :
    (resetK28GeneralSharedMem σ).cell ⟨.global r, reg, off⟩ = σ.cell ⟨.global r, reg, off⟩ := rfl

private theorem genDispatch_chPos_chRouteToken_eq (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) :
    (genCombineParamsOfDispatch E E.toDispatchParams.routing k28Cap k28Chunk numRedWarps
        hChunk hRedWarps hChunkLeCap hSentinel).chPos c s d (E.chRouteToken c s d k hk).val = k :=
  extDispatch_chPos_chRouteToken_eq E (k28Chunk + numRedWarps) k28Chunk numRedWarps
    hChunk hRedWarps (by omega) hSentinel c s d k hk

private theorem genDispatch_chCount_eq_chRouteLen (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) :
    (genCombineParamsOfDispatch E E.toDispatchParams.routing k28Cap k28Chunk numRedWarps
        hChunk hRedWarps hChunkLeCap hSentinel).chCount c s d = E.chRouteLen c s d :=
  extDispatch_chCount_eq_chRouteLen E (k28Chunk + numRedWarps) k28Chunk numRedWarps
    hChunk hRedWarps (by omega) hSentinel c s d

private theorem applyLocalExpertsExt_discharges_genRowLayoutS4 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp : DistState)
    (hEval : ∀ (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
      (h : Fin E.hidden),
      E.toDispatchParams.rows d row = some (s, t) →
        evalLocalExpertsExt E expertFn σ_disp d row h =
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenRowLayoutS4 G
      (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2)
      (applyLocalExpertsExt E expertFn σ_disp) := by
  intro G c s d t h hLo hHi hd
  have hChEq : c = E.tokenChannel t := E.token_channel_unique t c hLo hHi
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr hChEq
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
    (E.toDispatchParams.mem_routing_dest s t d).mp hd
  have hMemCh : t ∈ E.chRouteTokens c s d := List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  have hPos : G.chPos c s d t.val = k := by
    have hTok : E.chRouteToken c s d k hk = t := hGet
    rw [← hTok]
    exact genDispatch_chPos_chRouteToken_eq E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel c s d k hk
  obtain ⟨hGlob, hGlobTok⟩ := E.chRouteToken_eq_global c s d k hk
  have hRow : E.toDispatchParams.rows d (E.rankOffset s d + E.chStartOffset c s d + k) = some (s, t) := by
    have hAdd : E.rankOffset s d + E.chStartOffset c s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset c s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    rw [hAdd, E.toDispatchParams.rows_at s d (E.chStartOffset c s d + k) hGlob, hGlobTok]
    exact congrArg (fun x => some (s, x)) hGet
  change (applyLocalExpertsExt E expertFn σ_disp).cell
    (extXAddr E.hidden d.val (E.rankOffset s d + E.chStartOffset c s d + G.chPos c s d t.val) h.val) = _
  rw [hPos, applyLocalExpertsExt_cell_x, hEval d _ s t h hRow]

private theorem k22MultiRank_preserves_genStart (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg) (G : GeneralCombineParams)
    (σ₀ : DistState) (hStart : GenStartS4 G σ₀)
    {sched : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f22)
    (comp22 : Complete f22) :
    GenStartS4 G f22.mem := by
  have hPost := (k22MultiRank_implementsAll P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 {} dl85ClearOrdering_satisfiable σ₀).2 sched f22 run22 comp22
  have hNotWr : ∀ (p : Addr),
      p.region = "shared_channel_tail_idx" ∨ p.region = "warp_channel_head_idx" ∨ p.region = "warp_retired" →
      ¬ IsK22MultiRankWrittenAddr P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe p := by
    intro p hreg ⟨s, hs⟩
    rcases hs with ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h⟩
    all_goals
      subst h
      simp [shExpertAddr, shRankAddr, numTokensPerExpertAddr, numTokensPerRankAddr, isTokenInRankAddr] at hreg
  exact ⟨fun c s d => (hPost.2.2.2.2.2 _ (hNotWr _ (Or.inl rfl))).trans (hStart.sharedTail c s d),
         fun c s d w => (hPost.2.2.2.2.2 _ (hNotWr _ (Or.inr (Or.inl rfl)))).trans (hStart.warpHead c s d w),
         fun c s w => (hPost.2.2.2.2.2 _ (hNotWr _ (Or.inr (Or.inr rfl)))).trans (hStart.warpRetired c s w)⟩

/-- Multi-channel repaired K27 discharges `GenAfterNotifyS4` and preserves `GenRowLayoutS4` and
`GenStartS4` under `hChunkLeCap : k28Chunk ≤ k28Cap` ONLY. -/
theorem repairedExtK27_discharges_genCombine (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden))
    (σ₀ : DistState)
    (hSH : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ₀.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d))
    (hRL : GenRowLayoutS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) back σ₀)
    (hStart : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) σ₀)
    {sched : Schedule} {f27 : Config ExtK27PC}
    (run : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial σ₀)
      sched f27)
    (hComp : Complete f27) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenAfterNotifyS4 G f27.mem ∧ GenRowLayoutS4 G back f27.mem ∧ GenStartS4 G f27.mem := by
  intro G
  obtain ⟨-, hctrl, hsh_out, hframe⟩ :=
    (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens σ₀).2 sched f27 run hComp
  let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
    (k28Chunk + numRedWarps) k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
  refine ⟨⟨fun c s d => (hctrl c s d).1, fun c s d => (hctrl c s d).2, fun c s t d hLo hHi => ?_⟩,
    fun c s d t h hLo hHi hd => (hframe _ (by simp [IsExtK27WrittenRegion, extXAddr])).trans (hRL c s d t h hLo hHi hd),
    ⟨fun c s d => (hframe _ (by simp [IsExtK27WrittenRegion, extSharedTail])).trans (hStart.sharedTail c s d),
     fun c s d w => (hframe _ (by simp [IsExtK27WrittenRegion, extWarpHead])).trans (hStart.warpHead c s d w),
     fun c s w => (hframe _ (by simp [IsExtK27WrittenRegion, extWarpRetired])).trans (hStart.warpRetired c s w)⟩⟩
  change f27.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = .of .int (Ec.chSendHead c s t d)
  rw [hsh_out s t d]
  congr 1
  refine extK27PureScan_correct Ec s d (fun t' d' => ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr s.val t' d'))) ?_ c t hLo hHi
  intro t'
  dsimp only
  rw [hSH s d t']
  simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
    extDispatch_sendHeadVal_matches_chPos E (k28Chunk + numRedWarps) k28Chunk numRedWarps
      hChunk hRedWarps (by omega) hSentinel s d t'

private theorem withPayloadH_tokenToRank_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
  congr 1; funext j
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_routing_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    (E.withPayloadH np).toDispatchParams.routing = E.toDispatchParams.routing := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routing
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  congr 1
  · funext s t; ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact iff_of_eq (congrArg (· = Bool.true) (withPayloadH_tokenToRank_eq' E np s t d))
  · funext s t d
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_endOffset_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.endOffset s d = E.toDispatchParams.endOffset s d := by
  rw [← endOffset_dispatchParams_eq_endOffset (E.withPayloadH np).toDispatchParams s d,
      ← endOffset_dispatchParams_eq_endOffset E.toDispatchParams s d,
      withPayloadH_routing_eq' E np]
  rfl

private theorem withPayloadH_rankOffset_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH np).rankOffset s d = E.rankOffset s d := by
  unfold ExtendedDispatchParams.rankOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  refine Finset.sum_congr rfl fun s' _ => ?_
  congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq' E np s' t d

private theorem withPayloadH_chRouteTokens_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chRouteTokens ch s d = E.chRouteTokens ch s d := by
  unfold ExtendedDispatchParams.chRouteTokens
  apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq' E np s t d

private theorem withPayloadH_chRouteLen_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chRouteLen ch s d = E.chRouteLen ch s d :=
  congrArg List.length (withPayloadH_chRouteTokens_eq' E np ch s d)

private theorem withPayloadH_chStartOffset_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chStartOffset ch s d = E.chStartOffset ch s d := by
  unfold ExtendedDispatchParams.chStartOffset
  refine Finset.sum_congr rfl fun c' _ => withPayloadH_chRouteLen_eq' E np c' s d

private theorem withPayloadH_chRouteToken_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat)
    (hk : k < (E.withPayloadH np).chRouteLen ch s d) :
    (E.withPayloadH np).chRouteToken ch s d k hk =
      E.chRouteToken ch s d k (withPayloadH_chRouteLen_eq' E np ch s d ▸ hk) := by
  unfold ExtendedDispatchParams.chRouteToken
  have hEq := withPayloadH_chRouteTokens_eq' E np ch s d
  have hgo : ∀ (l₁ l₂ : List (Fin E.numTokens)) (hl : l₁ = l₂) (h1 : k < l₁.length),
      l₁[k]'h1 = l₂[k]'(hl ▸ h1) := by intro l₁ l₂ hl h1; subst hl; rfl
  exact hgo _ _ hEq hk

private theorem withPayloadH_localExpertIdx_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH np).toDispatchParams.localExpertIdx s t d j =
      E.toDispatchParams.localExpertIdx s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_localExpertWeight_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH np).toDispatchParams.localExpertWeight s t d j =
      E.toDispatchParams.localExpertWeight s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertWeight
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

/-! ## 2. Headline Single-Iteration & Two-Iteration Cached Unbroken S4 State Chains -/

/-- **Headline single-iteration unbroken S4 state chain with general non-blocking K28
(`hChunkLeCap : k28Chunk ≤ k28Cap` ONLY):**
Composes `k22MultiRankLaunch → repairedExtK23Launch → extendedDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → generalCombineS4Launch` with zero free intermediate
states, proving `SoundLaunch`/`Safe`/`DRF`/`¬ Fault`/`ImplementsAll` and exact `moeCombine` &
`topkExpertEvalExt` outputs across ALL S4 schedules under `k28Chunk ≤ k28Cap` (no `hCap` required). -/
theorem deepep_general_k28_state_chain_repaired
    (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) σ₀)
    {sched22 : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22)
    (comp22 : Complete f22)
    {sched23 : Schedule} {f23 : Config ExtK23PC}
    (run23 : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem))
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched27 : Schedule} {f27 : Config ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
        (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27)
    (comp27 : Complete f27)
    {sched28 : Schedule} {f28 : Config GenCombinePC}
    (run28 : Run (generalCombineS4Launch
        (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch
        (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial f27.mem)
      sched28 f28)
    (comp28 : Complete f28) :
    let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    K22MultiRankPost E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ f22 ∧
    routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing ∧
    AfterNotifyExtDispatchState E f23.mem ∧
    ExtK25DispatchPost E f23.mem f25 ∧
    (∃ baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f25.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered E repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f25.history) ∧
    GenAfterNotifyS4 G f27.mem ∧
    SoundLaunch (generalCombineS4Launch G) ∧
    Safe (generalCombineS4Launch G) f27.mem ∧
    ¬ DataRace (generalCombineS4Launch G) f28.history ∧
    ¬ Fault (generalCombineS4Launch G) f28 ∧
    (∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      ParametricS4.readNatCell (f28.mem.cell (extChannelTail c.val s.val d.val)) = E.chRouteLen c s d) ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G f28.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d
              (fun h' => E.payloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfGenS4State G f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  let _ := hClear
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hPost22 := hK22_all.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hNR22 : f22.mem.numRanks = E.numRanks := hPost22.1.trans hNR
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing :=
    hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 run22 comp22
  have run23' : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing).initial f22.mem)
      sched23 f23 := by simpa [hReq] using run23
  have hAfter23 : AfterNotifyExtDispatchState E f23.mem :=
    repairedExtK23_discharges_extDispatch E (routingOfK22State E.toDispatchParams f22.mem) hReq f22.mem hNR22 run23 comp23
  have hPost23 := (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing f22.mem).2
    sched23 f23 run23' comp23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  have hPost25 : ExtK25DispatchPost E f23.mem f25 :=
    (extendedDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hSite := extendedDispatch_run_site_lowered E repairedExtVariant repairedRingVariant_supported f23.mem sched25 f25 run25
  have hNG25 := (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem run25).2
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hNG25 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans (hPost25.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_genCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp run27 comp27
  dsimp only
  rw [hReq] at run28 ⊢
  let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  have hSafe28 := generalCombineS4_safe G back f27.mem hAN27 hRL27 hST27
  have hImpl28 := generalCombineS4_implementsAll G back f27.mem hAN27 hRL27 hST27
  obtain ⟨hComb, hDrain⟩ := hImpl28.2 sched28 f28 run28 comp28
  refine ⟨hPost22, rfl, hAfter23, hPost25, hSite, hAN27,
    generalCombineS4_soundLaunch G, hSafe28,
    hSafe28.2.1 sched28 f28 run28, hSafe28.2.2 sched28 f28 run28,
    fun c s d => (hDrain c s d).trans (genDispatch_chCount_eq_chRouteLen E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel c s d),
    fun order hCov s t h => ?_⟩
  have hEqOrder := hComb order hCov s t h
  have hEqSum : combineOfGenS4State G f28.mem s (t, h) =
      ∑ d ∈ E.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h :=
    hEqOrder.trans (ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) (hCov s t))
  exact ⟨hEqOrder, hEqSum, fun hDiv => hEqSum.trans (sum_rankExpertContributionExt_eq_topk_sum E hDiv expertFn s t _ h)⟩

/-- **Symbolic existential completeness of the unbroken single-iteration S4 state chain with
general non-blocking K28 (under `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`).** -/
theorem deepep_general_k28_state_chain_completes
    (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel) σ₀) :
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC),
      let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧
      Complete f22 ∧
      ¬ DataRace (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) f22.history ∧
      Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem))
        ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      ¬ DataRace (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem)) f23.history ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      ¬ DataRace (extendedDispatchLaunch E repairedExtVariant) f25.history ∧
      (∀ x ∈ f25.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered E repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f25.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27 ∧ Complete f27 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens) f27.history ∧
      Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (generalCombineS4Launch G) f28.history ∧
      ¬ Fault (generalCombineS4Launch G) f28 ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  obtain ⟨s22, f22, r22, c22, d22⟩ :=
    k22MultiRank_completes E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀
  have hPost22 := (k22MultiRank_implementsAll E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2 s22 f22 r22 c22
  have hNR22 : f22.mem.numRanks = E.numRanks := hPost22.1.trans hNR
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing := hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 r22 c22
  obtain ⟨s23, f23, r23, c23, d23⟩ :=
    repairedExtK23_completes E.numRanks E.numChannels E.numTokens
      (routingOfK22State E.toDispatchParams f22.mem) f22.mem
  have hAfter23 := repairedExtK23_discharges_extDispatch E (routingOfK22State E.toDispatchParams f22.mem) hReq f22.mem hNR22 r23 c23
  have r23' : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing).initial f22.mem)
      s23 f23 := by simpa [hReq] using r23
  have hPost23 := (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing f22.mem).2 s23 f23 r23' c23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  obtain ⟨s25, f25, r25, c25, d25⟩ := extendedDispatch_completes E f23.mem hAfter23
  have hPost25 := (extendedDispatch_implementsAll E f23.mem hAfter23).2 s25 f25 r25 c25
  have hNG25 := (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem r25).2
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hNG25 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans (hPost25.2.2.2.2.2.1 s d t)
  obtain ⟨s27, f27, r27, c27, d27⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E expertFn f25.mem)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_genCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp r27 c27
  let G_eq := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  obtain ⟨s28, f28, r28_eq, c28, -⟩ :=
    generalCombineS4_completes G_eq back f27.mem hCap hAN27 hRL27 hST27
  have r28 : Run (generalCombineS4Launch (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial f27.mem) s28 f28 := by
    simpa [hReq] using r28_eq
  have hChain := deepep_general_k28_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 r22 c22 r23 c23 r25 c25 r27 c27 r28 c28
  obtain ⟨-, -, -, -, ⟨baseOff, hLow, hPaired⟩, -, -, -, hDRF28, hNF28, -, hOut⟩ := hChain
  let order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s t => ReduceOrder.ofList ((routingOfK22State E.toDispatchParams f22.mem).dest s t).toList
  have hCov : ∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t) := by
    intro s t
    refine ⟨?_, ?_⟩
    · simp only [order, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _
    · intro d; simp only [order, ReduceOrder.leaves_ofList]; exact Finset.mem_toList
  refine ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, d23, r25, c25, d25, hLow, hPaired, r27, c27, d27,
    r28, c28, hDRF28, hNF28, fun s t h => ?_⟩
  exact ⟨(hOut order hCov s t h).2.1, (hOut order hCov s t h).2.2⟩

/-- **Headline TWO-ITERATION cached unbroken S4 state chain with general non-blocking K28
(`hChunkLeCap : k28Chunk ≤ k28Cap` ONLY):**
Iteration 1 (`k22MultiRankLaunch → repairedExtK23Launch → extendedDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → generalCombineS4Launch`) followed directly from
`f28.mem` by Iteration 2 (`repairedExtK24Launch → extendedCachedDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → resetK28GeneralSharedMem → generalCombineS4Launch`),
using `generalCombineS4_preserves_numRanks_and_frame` so cached metadata survives K28 verbatim! -/
theorem deepep_general_k28_cached_state_chain_repaired
    (E : ExtendedDispatchParams)
    (newPayloadH : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn1 expertFn2 : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) σ₀)
    -- Iteration 1
    {sched22 : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22)
    (comp22 : Complete f22)
    {sched23 : Schedule} {f23 : Config ExtK23PC}
    (run23 : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem))
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched27 : Schedule} {f27 : Config ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
        (applyLocalExpertsExt E expertFn1 f25.mem)) sched27 f27)
    (comp27 : Complete f27)
    {sched28 : Schedule} {f28 : Config GenCombinePC}
    (run28 : Run (generalCombineS4Launch
        (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch
        (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial f27.mem)
      sched28 f28)
    (comp28 : Complete f28)
    -- Iteration 2 directly from `f28.mem`
    {sched24 : Schedule} {f24 : Config ExtK24PC}
    (run24 : Run (repairedExtK24Launch E.numRanks E.numChannels)
      ((repairedExtK24Launch E.numRanks E.numChannels).initial f28.mem)
      sched24 f24)
    (comp24 : Complete f24)
    {sched26 : Schedule} {f26 : Config ExtPC}
    (run26 : Run (extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant)
      ((extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant).initial f24.mem)
      sched26 f26)
    (comp26 : Complete f26)
    {sched27_2 : Schedule} {f27_2 : Config ExtK27PC}
    (run27_2 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
        (applyLocalExpertsExt (E.withPayloadH newPayloadH) expertFn2 f26.mem)) sched27_2 f27_2)
    (comp27_2 : Complete f27_2)
    {sched28_2 : Schedule} {f28_2 : Config GenCombinePC}
    (run28_2 : Run (generalCombineS4Launch
        (genCombineParamsOfDispatch (E.withPayloadH newPayloadH)
          (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch
        (genCombineParamsOfDispatch (E.withPayloadH newPayloadH)
          (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial
        (resetK28GeneralSharedMem f27_2.mem))
      sched28_2 f28_2)
    (comp28_2 : Complete f28_2) :
    let E' := E.withPayloadH newPayloadH
    let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    AfterNotifyExtCachedDispatchState E' f24.mem ∧
    ExtK26CachedDispatchPost E' f24.mem f26 ∧
    (∃ baseOff2 : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f26.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered E' repairedExtVariant ch s d (baseOff2 ch s d) site e) ∧
      RecvPutWarpHistoryPaired E' baseOff2 f26.history) ∧
    SoundLaunch (generalCombineS4Launch G2) ∧
    Safe (generalCombineS4Launch G2) (resetK28GeneralSharedMem f27_2.mem) ∧
    ¬ DataRace (generalCombineS4Launch G2) f28_2.history ∧
    ¬ Fault (generalCombineS4Launch G2) f28_2 ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G2 f28_2.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d
              (fun h' => newPayloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfGenS4State G2 f28_2.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G2 f28_2.mem s (t, h) =
            topkExpertEvalExt E' expertFn2 s t (fun h' => newPayloadH s t h') h)) := by
  let _ := hClear
  have hIter1 := deepep_general_k28_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 run22 comp22 run23 comp23 run25 comp25 run27 comp27 run28 comp28
  obtain ⟨-, hReq, hAfter23, hPost25, -, -, -, -, -, -, -, -⟩ := hIter1
  have hNR25 : f25.mem.numRanks = E.numRanks :=
    (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem run25).1.trans hAfter23.numRanksEq
  have hPost27 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E expertFn1 f25.mem)).2 sched27 f27 run27 comp27
  have hNR27 : f27.mem.numRanks = E.numRanks := hPost27.1.trans hNR25
  have hFr28 := generalCombineS4_preserves_numRanks_and_frame _ Bool.false Bool.false Bool.false Bool.true f27.mem run28
  have hNR28 : f28.mem.numRanks = E.numRanks := hFr28.1.trans hNR27
  have hKeepMeta : ∀ (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat),
      reg.name ≠ "x" → ¬ IsExtK27WrittenRegion reg →
      reg ≠ "channel_x_buffers" → reg ≠ "channel_tail_idx" →
      reg ≠ "channel_head_idx" → reg ≠ "recv_x" →
      f28.mem.cell ⟨.global r, reg, off⟩ = f25.mem.cell ⟨.global r, reg, off⟩ := by
    intro r reg off hnx h27 h1 h2 h3 h4
    exact (hFr28.2 r reg off h1 h2 h3 h4).trans
      ((hPost27.2.2.2 ⟨.global r, reg, off⟩ h27).trans
        (applyLocalExpertsExt_cell_ne_x E expertFn1 f25.mem ⟨.global r, reg, off⟩ hnx))
  let E' := E.withPayloadH newPayloadH
  have hAfter24 : AfterNotifyExtCachedDispatchState E' f24.mem :=
    repairedExtK24_discharges_extCachedDispatch E' f28.mem hNR28
      (fun s d => by
        rw [withPayloadH_endOffset_eq' E newPayloadH s d]
        exact (hKeepMeta d.val "rank_prefix_matrix" s.val
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans (hPost25.2.2.2.2.2.2.1 s d).2)
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq', withPayloadH_chStartOffset_eq', withPayloadH_chRouteToken_eq',
          withPayloadH_localExpertIdx_eq']
        exact (hKeepMeta d.val "recv_topk_idx" (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.1 ch s d k (withPayloadH_chRouteLen_eq' E newPayloadH ch s d ▸ hk) j))
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq', withPayloadH_chStartOffset_eq', withPayloadH_chRouteToken_eq',
          withPayloadH_localExpertWeight_eq']
        exact (hKeepMeta d.val "recv_topk_weights" (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.2.1 ch s d k (withPayloadH_chRouteLen_eq' E newPayloadH ch s d ▸ hk) j))
      run24 comp24
  have hPost26 : ExtK26CachedDispatchPost E' f24.mem f26 :=
    (extendedCachedDispatch_implementsAll E' f24.mem hAfter24).2 sched26 f26 run26 comp26
  have hSite2 := extendedCachedDispatch_run_site_lowered E' repairedExtVariant repairedRingVariant_supported f24.mem sched26 f26 run26
  let back2 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_genRowLayoutS4 E' expertFn2 k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK26 E' expertFn2 f24.mem hPost26 d row s t hRow h)
  have hSH_exp2 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn2 f26.mem _ (by simp [chSendHeadAddr])).trans (hPost26.2.2.2.2.2.1 s d t)
  have hPost27_2 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E' expertFn2 f26.mem)).2 sched27_2 f27_2 run27_2 comp27_2
  let G2_eq := genCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  let Ec2_eq := extCombineParamsOfDispatch E' E'.toDispatchParams.routing
    (k28Chunk + numRedWarps) k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
  have hAN27_2 : GenAfterNotifyS4 G2_eq (resetK28GeneralSharedMem f27_2.mem) := by
    refine ⟨fun c s d => (resetK28GeneralSharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).1,
      fun c s d => (resetK28GeneralSharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).2,
      fun c s t d hLo hHi => ?_⟩
    change f27_2.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = .of .int (Ec2_eq.chSendHead c s t d)
    rw [hPost27_2.2.2.1 s t d]
    congr 1
    refine extK27PureScan_correct Ec2_eq s d
      (fun t' d' => ParametricS4.readIntCell ((applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t' d')))
      ?_ c t hLo hHi
    intro t'; dsimp only
    rw [hSH_exp2 s d t']
    simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
      extDispatch_sendHeadVal_matches_chPos E' (k28Chunk + numRedWarps) k28Chunk numRedWarps
        hChunk hRedWarps (by omega) hSentinel s d t'
  have hRL27_2 : GenRowLayoutS4 G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) :=
    fun c s d t h hLo hHi hd =>
      (resetK28GeneralSharedMem_cell_global _ _ _ _).trans
        ((hPost27_2.2.2.2 _ (by simp [IsExtK27WrittenRegion])).trans (hRL_exp2 c s d t h hLo hHi hd))
  have hST27_2 : GenStartS4 G2_eq (resetK28GeneralSharedMem f27_2.mem) :=
    resetK28GeneralSharedMem_genStart G2_eq f27_2.mem
  have hReq' : routingOfK22State E.toDispatchParams f22.mem = E'.toDispatchParams.routing :=
    hReq.trans (withPayloadH_routing_eq' E newPayloadH).symm
  dsimp only
  rw [hReq'] at run28_2 ⊢
  have hSafe28_2 := generalCombineS4_safe G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) hAN27_2 hRL27_2 hST27_2
  have hImpl28_2 := generalCombineS4_implementsAll G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) hAN27_2 hRL27_2 hST27_2
  obtain ⟨hComb2, -⟩ := hImpl28_2.2 sched28_2 f28_2 run28_2 comp28_2
  refine ⟨hAfter24, hPost26, hSite2, generalCombineS4_soundLaunch G2_eq, hSafe28_2,
    hSafe28_2.2.1 sched28_2 f28_2 run28_2, hSafe28_2.2.2 sched28_2 f28_2 run28_2,
    fun order hCov s t h => ?_⟩
  have hEqOrder := hComb2 order hCov s t h
  have hEqSum : combineOfGenS4State G2_eq f28_2.mem s (t, h) =
      ∑ d ∈ E'.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h :=
    hEqOrder.trans (ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h) (hCov s t))
  exact ⟨hEqOrder, hEqSum, fun hDiv => hEqSum.trans (sum_rankExpertContributionExt_eq_topk_sum E' hDiv expertFn2 s t _ h)⟩

/-- **Symbolic existential completeness of the full TWO-ITERATION cached unbroken S4 state chain
with general non-blocking K28 (under `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`).** -/
theorem deepep_general_k28_cached_state_chain_completes
    (E : ExtendedDispatchParams)
    (newPayloadH : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn1 expertFn2 : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel) σ₀) :
    let E' := E.withPayloadH newPayloadH
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched24 : Schedule) (f24 : Config ExtK24PC)
      (sched26 : Schedule) (f26 : Config ExtPC)
      (baseOff2 : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat)
      (sched27_2 : Schedule) (f27_2 : Config ExtK27PC)
      (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧
      Complete f22 ∧
      Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem))
        ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn1 f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      Run (repairedExtK24Launch E.numRanks E.numChannels)
        ((repairedExtK24Launch E.numRanks E.numChannels).initial f28.mem)
        sched24 f24 ∧ Complete f24 ∧
      ¬ DataRace (repairedExtK24Launch E.numRanks E.numChannels) f24.history ∧
      Run (extendedCachedDispatchLaunch E' repairedExtVariant)
        ((extendedCachedDispatchLaunch E' repairedExtVariant).initial f24.mem) sched26 f26 ∧ Complete f26 ∧
      ¬ DataRace (extendedCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      (∀ x ∈ f26.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered E' repairedExtVariant ch s d (baseOff2 ch s d) site e) ∧
      RecvPutWarpHistoryPaired E' baseOff2 f26.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E' expertFn2 f26.mem)) sched27_2 f27_2 ∧ Complete f27_2 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens) f27_2.history ∧
      Run (generalCombineS4Launch G2)
        ((generalCombineS4Launch G2).initial (resetK28GeneralSharedMem f27_2.mem)) sched28_2 f28_2 ∧
      Complete f28_2 ∧
      ¬ DataRace (generalCombineS4Launch G2) f28_2.history ∧
      ¬ Fault (generalCombineS4Launch G2) f28_2 ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G1 f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn1 s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G1 f28.mem s (t, h) =
            topkExpertEvalExt E expertFn1 s t (fun h' => E.payloadH s t h') h)) ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G2 f28_2.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G2 f28_2.mem s (t, h) =
            topkExpertEvalExt E' expertFn2 s t (fun h' => newPayloadH s t h') h)) := by
  intro E'
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  obtain ⟨s22, f22, s23, f23, s25, f25, _, s27, f27, s28, f28,
    r22, c22, -, r23, c23, -, r25, c25, -, -, -, r27, c27, -, r28, c28, -, -, hOut1⟩ :=
    deepep_general_k28_state_chain_completes E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
      cfg hDL85 clearCfg hClear σ₀ hNR hStart0
  have hIter1 := deepep_general_k28_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 r22 c22 r23 c23 r25 c25 r27 c27 r28 c28
  obtain ⟨-, hReq, hAfter23, hPost25, -, -, -, -, -, -, -, -⟩ := hIter1
  have hNR25 : f25.mem.numRanks = E.numRanks :=
    (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem r25).1.trans hAfter23.numRanksEq
  have hPost27 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E expertFn1 f25.mem)).2 s27 f27 r27 c27
  have hNR27 : f27.mem.numRanks = E.numRanks := hPost27.1.trans hNR25
  have hFr28 := generalCombineS4_preserves_numRanks_and_frame _ Bool.false Bool.false Bool.false Bool.true f27.mem r28
  have hNR28 : f28.mem.numRanks = E.numRanks := hFr28.1.trans hNR27
  have hKeepMeta : ∀ (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat),
      reg.name ≠ "x" → ¬ IsExtK27WrittenRegion reg →
      reg ≠ "channel_x_buffers" → reg ≠ "channel_tail_idx" →
      reg ≠ "channel_head_idx" → reg ≠ "recv_x" →
      f28.mem.cell ⟨.global r, reg, off⟩ = f25.mem.cell ⟨.global r, reg, off⟩ := by
    intro r reg off hnx h27 h1 h2 h3 h4
    exact (hFr28.2 r reg off h1 h2 h3 h4).trans
      ((hPost27.2.2.2 ⟨.global r, reg, off⟩ h27).trans
        (applyLocalExpertsExt_cell_ne_x E expertFn1 f25.mem ⟨.global r, reg, off⟩ hnx))
  obtain ⟨s24, f24, r24, c24, d24⟩ := repairedExtK24_completes E.numRanks E.numChannels f28.mem
  have hAfter24 : AfterNotifyExtCachedDispatchState E' f24.mem :=
    repairedExtK24_discharges_extCachedDispatch E' f28.mem hNR28
      (fun s d => by
        rw [withPayloadH_endOffset_eq' E newPayloadH s d]
        exact (hKeepMeta d.val "rank_prefix_matrix" s.val
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans (hPost25.2.2.2.2.2.2.1 s d).2)
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq', withPayloadH_chStartOffset_eq', withPayloadH_chRouteToken_eq',
          withPayloadH_localExpertIdx_eq']
        exact (hKeepMeta d.val "recv_topk_idx" (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.1 ch s d k (withPayloadH_chRouteLen_eq' E newPayloadH ch s d ▸ hk) j))
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq', withPayloadH_chStartOffset_eq', withPayloadH_chRouteToken_eq',
          withPayloadH_localExpertWeight_eq']
        exact (hKeepMeta d.val "recv_topk_weights" (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.2.1 ch s d k (withPayloadH_chRouteLen_eq' E newPayloadH ch s d ▸ hk) j))
      r24 c24
  obtain ⟨s26, f26, r26, c26, d26⟩ := extendedCachedDispatch_completes E' f24.mem hAfter24
  have hPost26 := (extendedCachedDispatch_implementsAll E' f24.mem hAfter24).2 s26 f26 r26 c26
  let back2 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_genRowLayoutS4 E' expertFn2 k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK26 E' expertFn2 f24.mem hPost26 d row s t hRow h)
  have hSH_exp2 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn2 f26.mem _ (by simp [chSendHeadAddr])).trans (hPost26.2.2.2.2.2.1 s d t)
  obtain ⟨s27_2, f27_2, r27_2, c27_2, d27_2⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E' expertFn2 f26.mem)
  have hPost27_2 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E' expertFn2 f26.mem)).2 s27_2 f27_2 r27_2 c27_2
  let G2_eq := genCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  let Ec2_eq := extCombineParamsOfDispatch E' E'.toDispatchParams.routing
    (k28Chunk + numRedWarps) k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
  have hAN27_2 : GenAfterNotifyS4 G2_eq (resetK28GeneralSharedMem f27_2.mem) := by
    refine ⟨fun c s d => (resetK28GeneralSharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).1,
      fun c s d => (resetK28GeneralSharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).2,
      fun c s t d hLo hHi => ?_⟩
    change f27_2.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = .of .int (Ec2_eq.chSendHead c s t d)
    rw [hPost27_2.2.2.1 s t d]
    congr 1
    refine extK27PureScan_correct Ec2_eq s d
      (fun t' d' => ParametricS4.readIntCell ((applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t' d')))
      ?_ c t hLo hHi
    intro t'; dsimp only
    rw [hSH_exp2 s d t']
    simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
      extDispatch_sendHeadVal_matches_chPos E' (k28Chunk + numRedWarps) k28Chunk numRedWarps
        hChunk hRedWarps (by omega) hSentinel s d t'
  have hRL27_2 : GenRowLayoutS4 G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) :=
    fun c s d t h hLo hHi hd =>
      (resetK28GeneralSharedMem_cell_global _ _ _ _).trans
        ((hPost27_2.2.2.2 _ (by simp [IsExtK27WrittenRegion])).trans (hRL_exp2 c s d t h hLo hHi hd))
  have hST27_2 : GenStartS4 G2_eq (resetK28GeneralSharedMem f27_2.mem) :=
    resetK28GeneralSharedMem_genStart G2_eq f27_2.mem
  obtain ⟨s28_2, f28_2, r28_2_eq, c28_2, -⟩ :=
    generalCombineS4_completes G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) hCap hAN27_2 hRL27_2 hST27_2
  have hReq' : routingOfK22State E.toDispatchParams f22.mem = E'.toDispatchParams.routing :=
    hReq.trans (withPayloadH_routing_eq' E newPayloadH).symm
  have r28_2 : Run (generalCombineS4Launch (genCombineParamsOfDispatch E'
        (routingOfK22State E.toDispatchParams f22.mem) k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch (genCombineParamsOfDispatch E'
        (routingOfK22State E.toDispatchParams f22.mem) k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial
        (resetK28GeneralSharedMem f27_2.mem)) s28_2 f28_2 := by
    simpa [hReq'] using r28_2_eq
  have hChain2 := deepep_general_k28_cached_state_chain_repaired E newPayloadH k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn1 expertFn2 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0
    r22 c22 r23 c23 r25 c25 r27 c27 r28 c28 r24 c24 r26 c26 r27_2 c27_2 r28_2 c28_2
  obtain ⟨-, -, ⟨baseOff2, hLow2, hPaired2⟩, -, -, hDRF28_2, hNF28_2, hOut2⟩ := hChain2
  let order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s t => ReduceOrder.ofList ((routingOfK22State E.toDispatchParams f22.mem).dest s t).toList
  have hCov : ∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t) := by
    intro s t
    refine ⟨?_, ?_⟩
    · simp only [order, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _
    · intro d; simp only [order, ReduceOrder.leaves_ofList]; exact Finset.mem_toList
  refine ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, baseOff2, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, hLow2, hPaired2, r27_2, c27_2, d27_2,
    r28_2, c28_2, hDRF28_2, hNF28_2, hOut1, fun s t h => ?_⟩
  exact ⟨(hOut2 order hCov s t h).2.1, (hOut2 order hCov s t h).2.2⟩

/-! ## 3. Composed Negative Controls -/

/-- **Composed sharpness negative control (`hCap` is sharp for `Completes`):**
Whenever `chunk ≤ cap < chunk + (numRedWarps - 1)`, `generalCombineS4Launch` on
`sharpCombineParams` remains `Safe` and `ImplementsAll` across every S4 schedule, while
`¬ Completes` (deadlocks on every schedule). -/
theorem neg_general_k28_hCap_sharp_deadlock
    (chunk numRedWarps cap : Nat)
    (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps) (hLe : chunk ≤ cap)
    (hSharp : cap < chunk + (numRedWarps - 1))
    (hSent : ((cap / chunk) + 1) * chunk ≤ k27Sentinel)
    (back : Fin 1 → RankTensor 1 (Fin (((cap / chunk) + 1) * chunk) × Fin 1))
    (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 (sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent) σ₀)
    (hRL : GenRowLayoutS4 (sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent) back σ₀)
    (hST : GenStartS4 (sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent) σ₀) :
    let G := sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent
    Safe (generalCombineS4Launch G) σ₀ ∧
    ImplementsAll (generalCombineS4Launch G) σ₀ (GenCombineS4Post G back) ∧
    ¬ Completes (generalCombineS4Launch G) σ₀ :=
  generalCombineS4_hCap_sharp_safe_and_not_completes chunk numRedWarps cap
    hChunk hRedWarps hLe hSharp hSent back σ₀ hAN hRL hST

/-- **Composed single-change negative controls directly on a reachable post-K27 state `f27.mem`:**
After ANY complete unbroken `K22 → ExtK23 → ExtK25 → applyLocalExpertsExt → ExtK27` run yielding
`f27.mem`, on any ring-reusing cross-rank channel `(c₀, s₀, d₀)` (`s₀ ≠ d₀`, `k28Cap < E.chRouteLen c₀ s₀ d₀`)
under `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`:
1. `headStoreRelaxed := true` (G2(a)) breaks `DRF`,
2. `ctaSharedPlain := true` (G3) breaks `DRF`,
3. `warpRetiredPlain := true` (isolated `warp_retired`) breaks `DRF`,
4. `headStoreRelaxed := true, ctaSharedPlain := true` (two-flag) breaks `DRF`,
5. `symmOn := false` breaks `Safe`. -/
theorem neg_general_k28_controls_composed
    (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel) σ₀)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks)
    (hNe : s₀ ≠ d₀) (hReuse : k28Cap < E.chRouteLen c₀ s₀ d₀)
    {sched22 : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22)
    (comp22 : Complete f22)
    {sched23 : Schedule} {f23 : Config ExtK23PC}
    (run23 : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem))
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched27 : Schedule} {f27 : Config ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
        (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27)
    (comp27 : Complete f27) :
    let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
    ¬ DRF (generalCombineS4LaunchWith G Bool.true Bool.false Bool.false Bool.true) f27.mem ∧
    ¬ DRF (generalCombineS4LaunchWith G Bool.false Bool.true Bool.false Bool.true) f27.mem ∧
    ¬ DRF (generalCombineS4LaunchWith G Bool.false Bool.false Bool.true Bool.true) f27.mem ∧
    ¬ DRF (generalCombineS4LaunchWith G Bool.true Bool.true Bool.false Bool.true) f27.mem ∧
    ¬ Safe (generalCombineS4LaunchWith G Bool.false Bool.false Bool.false Bool.false) f27.mem := by
  let _ := hClear
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hPost22 := hK22_all.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hNR22 : f22.mem.numRanks = E.numRanks := hPost22.1.trans hNR
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing := hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 run22 comp22
  have run23' : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing).initial f22.mem)
      sched23 f23 := by simpa [hReq] using run23
  have hAfter23 := repairedExtK23_discharges_extDispatch E (routingOfK22State E.toDispatchParams f22.mem) hReq f22.mem hNR22 run23 comp23
  have hPost23 := (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing f22.mem).2 sched23 f23 run23' comp23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  have hPost25 := (extendedDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hNG25 := (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem run25).2
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hNG25 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans (hPost25.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_genCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp run27 comp27
  dsimp only
  rw [hReq]
  let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  have hNPos : 0 < G.n := Nat.lt_of_le_of_lt (Nat.zero_le _) s₀.isLt
  have hCntEq : G.chCount c₀ s₀ d₀ = E.chRouteLen c₀ s₀ d₀ :=
    genDispatch_chCount_eq_chRouteLen E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel c₀ s₀ d₀
  have hReuseG : G.cap < G.chCount c₀ s₀ d₀ := by rw [hCntEq]; exact hReuse
  have hPosG : 0 < G.chCount c₀ s₀ d₀ := lt_trans G.cap_pos hReuseG
  exact ⟨generalCombineS4_relaxedHead_not_drf G back f27.mem hCap hAN27 hRL27 hST27 c₀ s₀ d₀ hReuseG,
    generalCombineS4_ctaSharedPlain_not_drf G hNPos back f27.mem hCap hAN27 hRL27 hST27,
    generalCombineS4_warpRetiredPlain_not_drf G hNPos back f27.mem hCap hAN27 hRL27 hST27,
    generalCombineS4_twoFlag_not_drf G hNPos back f27.mem hCap hAN27 hRL27 hST27,
    generalCombineS4_nonSymm_fault G f27.mem c₀ s₀ d₀ hNe hPosG⟩

/-! ## 4. Zero-Binder Concrete Non-Vacuity Witnesses -/

section ConcreteWitnesses

private theorem sum_fin2_gk28 {n : Nat} (hn : n = 2) (f : Fin n → ℝ) :
    (∑ j : Fin n, f j) = f ⟨0, by omega⟩ + f ⟨1, by omega⟩ := by
  subst hn; simp [Fin.sum_univ_two]

private theorem gk28_lt_3_6 : 3 < 6 := by decide
private theorem gk28_lt_1_3 : 1 < 3 := by decide
private theorem gk28_lt_2_3 : 2 < 3 := by decide
private theorem gk28_lt_2_4 : 2 < 4 := by decide
private theorem gk28_lt_3_4 : 3 < 4 := by decide

/-- **Zero-binder concrete witness 1 (2-Rank TWO-ITERATION Cached Unbroken S4 State Chain with
General Non-Blocking K28):**
Executes both Iteration 1 (`K22 → ExtK23 → ExtK25 → E₁ → ExtK27 → generalCombineS4Launch`) and
Iteration 2 directly from `f28.mem` (`ExtK24 → ExtK26 → E₂ → ExtK27 → resetK28GeneralSharedMem →
generalCombineS4Launch`) at `numRanks = 2, numChannels = 2, hidden = 2, k28Chunk = 2,
numRedWarps = 2, k28Cap = 3` from `mkGarbageSendHeadState 2` with `witnessVecExpert2H 4`,
verifying exact outputs across both channels, both hidden coordinates, and both iterations. -/
theorem deepep_general_k28_state_chain_concrete_witness :
    let E := concreteExtWitnessParams
    let E' := E.withPayloadH witnessCachedPayload2H
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched24 : Schedule) (f24 : Config ExtK24PC)
      (sched26 : Schedule) (f26 : Config ExtPC)
      (baseOff2 : Fin 2 → Fin 2 → Fin 2 → Nat)
      (sched27_2 : Schedule) (f27_2 : Config ExtK27PC)
      (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
          (mkGarbageSendHeadState 2)) sched22 f22 ∧ Complete f22 ∧
      Run (repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem))
        ((repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedExtK27Launch 2 2 6)
        ((repairedExtK27Launch 2 2 6).initial
          (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      Run (repairedExtK24Launch 2 2)
        ((repairedExtK24Launch 2 2).initial f28.mem) sched24 f24 ∧ Complete f24 ∧
      ¬ DataRace (repairedExtK24Launch 2 2) f24.history ∧
      Run (extendedCachedDispatchLaunch E' repairedExtVariant)
        ((extendedCachedDispatchLaunch E' repairedExtVariant).initial f24.mem) sched26 f26 ∧ Complete f26 ∧
      ¬ DataRace (extendedCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      RecvPutWarpHistoryPaired E' baseOff2 f26.history ∧
      Run (repairedExtK27Launch 2 2 6)
        ((repairedExtK27Launch 2 2 6).initial
          (applyLocalExpertsExt E' (witnessVecExpert2H 4) f26.mem)) sched27_2 f27_2 ∧ Complete f27_2 ∧
      Run (generalCombineS4Launch G2)
        ((generalCombineS4Launch G2).initial (resetK28GeneralSharedMem f27_2.mem)) sched28_2 f28_2 ∧
      Complete f28_2 ∧
      ¬ DataRace (generalCombineS4Launch G2) f28_2.history ∧
      ¬ Fault (generalCombineS4Launch G2) f28_2 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 5 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 7 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, gk28_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (343 : ℝ) / 2 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, gk28_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 175 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 45 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 47 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, gk28_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (453 : ℝ) / 2 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, gk28_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 230 := by
  intro E E'
  have hdiv : E.numRanks ∣ E.numExperts := ⟨2, rfl⟩
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 2) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, baseOff2, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, -, hPaired2, r27_2, c27_2, -, r28_2, c28_2, d28_2, nf28_2,
    hOut1, hOut2⟩ :=
    deepep_general_k28_cached_state_chain_completes E witnessCachedPayload2H
      3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 4) (witnessVecExpert2H 4)
      256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 2) rfl hStart0
  have h1_00 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 5 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_01 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 7 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_30 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (343 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_31 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 175 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2_00 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 45 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_01 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 47 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_30 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (453 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_31 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 230 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, baseOff2, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, hPaired2, r27_2, c27_2, r28_2, c28_2, d28_2, nf28_2,
    (hOut1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1_00,
    (hOut1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h1_01,
    (hOut1 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1_30,
    (hOut1 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h1_31,
    (hOut2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h2_00,
    (hOut2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2_01,
    (hOut2 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h2_30,
    (hOut2 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2_31⟩

/-- **Zero-binder concrete witness 2 (3-Rank Unbroken S4 State Chain with General Non-Blocking K28):**
`numRanks = 3, numChannels = 2, hidden = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3` from
`mkGarbageSendHeadState 3` with `witnessVecExpert2H 6`. -/
theorem deepep_general_k28_threeRank_state_chain_concrete_witness :
    let E := threeRankExtWitnessParams
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin 2 → Fin 3 → Fin 3 → Nat)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC),
      let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
          (mkGarbageSendHeadState 3)) sched22 f22 ∧ Complete f22 ∧
      ¬ DataRace (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}) f22.history ∧
      Run (repairedExtK23Launch 3 2 4 (routingOfK22State E.toDispatchParams f22.mem))
        ((repairedExtK23Launch 3 2 4 (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      RecvPutWarpHistoryPaired E baseOff f25.history ∧
      Run (repairedExtK27Launch 3 2 4)
        ((repairedExtK27Launch 3 2 4).initial
          (applyLocalExpertsExt E (witnessVecExpert2H 6) f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (generalCombineS4Launch G) f28.history ∧
      ¬ Fault (generalCombineS4Launch G) f28 ∧
      combineOfGenS4State G f28.mem ⟨0, Nat.zero_lt_succ 2⟩ (⟨0, Nat.zero_lt_succ 3⟩, ⟨0, Nat.zero_lt_two⟩) = 6 ∧
      combineOfGenS4State G f28.mem ⟨1, gk28_lt_1_3⟩ (⟨2, gk28_lt_2_4⟩, ⟨0, Nat.zero_lt_two⟩) = (197 : ℝ) / 2 ∧
      combineOfGenS4State G f28.mem ⟨2, gk28_lt_2_3⟩ (⟨3, gk28_lt_3_4⟩, ⟨1, Nat.one_lt_two⟩) = 139 := by
  intro E
  have hdiv : E.numRanks ∣ E.numExperts := ⟨2, rfl⟩
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 3) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, -, r25, c25, -, -, hPaired, r27, c27, -, r28, c28, d28, nf28, hOut⟩ :=
    deepep_general_k28_state_chain_completes E 3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 6) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 3) rfl hStart0
  have h0 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 6 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨1, by decide⟩ ⟨2, by decide⟩
      (fun h' => E.payloadH ⟨1, by decide⟩ ⟨2, by decide⟩ h') ⟨0, by decide⟩ = (197 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨2, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨2, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 139 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, r25, c25, hPaired, r27, c27, r28, c28, d28, nf28,
    (hOut ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h0,
    (hOut ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1,
    (hOut ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2⟩

/-- **Zero-binder concrete witness 3 (Positive Ring-Reuse Chain Ending in `generalCombineS4Launch`):**
Instantiates `concreteExtWitnessParams` with `k28Cap = 2`, `k28Chunk = 1`, `numRedWarps = 2` so
that `k28Cap = 2 < 3 = E.chRouteLen 0 0 1` while `hCap : 1 + (2 - 1) ≤ 2` holds. Proves
`2 < E.chRouteLen ⟨0, _⟩ ⟨0, _⟩ ⟨1, _⟩` and constructs a complete, race-free, fault-free unbroken
S4 chain ending in `generalCombineS4Launch` where the third token's `channel_head_idx ≥ 1` wait
(published only by the non-blocking coordinator `genCoordNext`) fires, producing exact concrete
outputs `(5, 7)` at channel 0 token 0 and `(343/2, 175)` at channel 1 token 3. -/
theorem deepep_general_k28_ring_reuse_concrete_witness :
    let E := concreteExtWitnessParams
    2 < E.chRouteLen ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ∧
    (∃ (sched22 : Schedule) (f22 : Config K22PC)
       (sched23 : Schedule) (f23 : Config ExtK23PC)
       (sched25 : Schedule) (f25 : Config ExtPC)
       (baseOff : Fin 2 → Fin 2 → Fin 2 → Nat)
       (sched27 : Schedule) (f27 : Config ExtK27PC)
       (sched28 : Schedule) (f28 : Config GenCombinePC),
       let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
         2 1 2 (by decide) (by decide) (by decide) (by decide)
       Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
           (by decide) (by decide) (by decide) (by decide) (by decide) {})
         ((k22MultiRankLaunch E.toDispatchParams 256 4 8
           (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
           (mkGarbageSendHeadState 2)) sched22 f22 ∧ Complete f22 ∧
       ¬ DataRace (k22MultiRankLaunch E.toDispatchParams 256 4 8
           (by decide) (by decide) (by decide) (by decide) (by decide) {}) f22.history ∧
       Run (repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem))
         ((repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
         sched23 f23 ∧ Complete f23 ∧
       Run (extendedDispatchLaunch E repairedExtVariant)
         ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
       RecvPutWarpHistoryPaired E baseOff f25.history ∧
       Run (repairedExtK27Launch 2 2 6)
         ((repairedExtK27Launch 2 2 6).initial
           (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem)) sched27 f27 ∧ Complete f27 ∧
       Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial f27.mem) sched28 f28 ∧
       Complete f28 ∧
       ¬ DataRace (generalCombineS4Launch G) f28.history ∧
       ¬ Fault (generalCombineS4Launch G) f28 ∧
       combineOfGenS4State G f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 5 ∧
       combineOfGenS4State G f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 7 ∧
       combineOfGenS4State G f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, gk28_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (343 : ℝ) / 2 ∧
       combineOfGenS4State G f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, gk28_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 175) := by
  intro E
  have hReuse01 : 2 < E.chRouteLen ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ := by
    have hLen : E.chRouteLen ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ = 3 := by
      simp only [ExtendedDispatchParams.chRouteLen, ExtendedDispatchParams.chRouteTokens,
        ExtendedDispatchParams.chSliceTokens, ExtendedDispatchParams.tokenStart,
        ExtendedDispatchParams.tokenEnd, ExtendedDispatchParams.tokensPerChannel,
        VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank,
        VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
        VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts,
        ExtendedDispatchParams.toDispatchParams, E, concreteExtWitnessParams]
      decide
    omega
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      2 1 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 2) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpRetired]⟩
  have hdiv : E.numRanks ∣ E.numExperts := by decide
  obtain ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, -, r25, c25, -, -, hPaired, r27, c27, -, r28, c28, d28, nf28, hOut⟩ :=
    deepep_general_k28_state_chain_completes E 2 1 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 4) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 2) rfl hStart0
  have h00 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 5 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h01 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 7 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h30 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (343 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h31 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 175 := by
    unfold topkExpertEvalExt; rw [sum_fin2_gk28 (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨hReuse01, s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, r25, c25, hPaired, r27, c27, r28, c28, d28, nf28,
    (hOut ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00,
    (hOut ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01,
    (hOut ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h30,
    (hOut ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h31⟩

/-- Initial S4 state for the concrete `hCap` sharpness deadlock instance
(`chunk = 1, numRedWarps = 2, cap = 1, T = 2`, all tokens routed to rank 0 with payload 0). -/
private def mkSharpConcreteState : DistState :=
  mkNotifyState 1 fun p =>
    if p.region.name = "send_head" then .of .int (p.offset : Int)
    else if p.region.name = "x" then MemCell.real 0
    else .of .nat 0

/-- **Zero-binder concrete witness 4 (Sharpness Deadlock + Composed General-K28 Negative Controls):**
1. Concrete `hCap` sharpness deadlock (`chunk = 1, numRedWarps = 2, cap = 1, T = 2`):
   `Safe ∧ ImplementsAll ∧ ¬ Completes` on `mkSharpConcreteState`.
2. Composed single-change negative controls directly on a reachable post-`K22 → ExtK23 → ExtK25 →
   applyLocalExpertsExt → ExtK27` state `f27.mem` (`concreteExtWitnessParams` with `k28Chunk = 1,
   numRedWarps = 2, k28Cap = 2`, where channel `0`, rank `0 → 1` has `chRouteLen = 3 > 2`):
   `headStoreRelaxed := true` (G2(a)), `ctaSharedPlain := true` (G3), `warpRetiredPlain := true`
   (isolated `warp_retired`), two-flag (`headStoreRelaxed := true, ctaSharedPlain := true`) all fail
   `DRF`, and `symmOn := false` fails `Safe`. -/
theorem deepep_general_k28_negative_controls_concrete_witness :
    let GSharp := sharpCombineParams 1 2 1 (by decide) (by decide) (by decide) (by decide)
    let backSharp : Fin 1 → RankTensor 1 (Fin 2 × Fin 1) := fun _ _ _ => 0
    let E := concreteExtWitnessParams
    (Safe (generalCombineS4Launch GSharp) mkSharpConcreteState ∧
      ImplementsAll (generalCombineS4Launch GSharp) mkSharpConcreteState (GenCombineS4Post GSharp backSharp) ∧
      ¬ Completes (generalCombineS4Launch GSharp) mkSharpConcreteState) ∧
    (∃ (sched22 : Schedule) (f22 : Config K22PC)
       (sched23 : Schedule) (f23 : Config ExtK23PC)
       (sched25 : Schedule) (f25 : Config ExtPC)
       (sched27 : Schedule) (f27 : Config ExtK27PC),
       let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
         2 1 2 (by decide) (by decide) (by decide) (by decide)
       Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
           (by decide) (by decide) (by decide) (by decide) (by decide) {})
         ((k22MultiRankLaunch E.toDispatchParams 256 4 8
           (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
           (mkGarbageSendHeadState 2)) sched22 f22 ∧ Complete f22 ∧
       Run (repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem))
         ((repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem)).initial f22.mem)
         sched23 f23 ∧ Complete f23 ∧
       Run (extendedDispatchLaunch E repairedExtVariant)
         ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
       Run (repairedExtK27Launch 2 2 6)
         ((repairedExtK27Launch 2 2 6).initial
           (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem)) sched27 f27 ∧ Complete f27 ∧
       ¬ DRF (generalCombineS4LaunchWith G Bool.true Bool.false Bool.false Bool.true) f27.mem ∧
       ¬ DRF (generalCombineS4LaunchWith G Bool.false Bool.true Bool.false Bool.true) f27.mem ∧
       ¬ DRF (generalCombineS4LaunchWith G Bool.false Bool.false Bool.true Bool.true) f27.mem ∧
       ¬ DRF (generalCombineS4LaunchWith G Bool.true Bool.true Bool.false Bool.true) f27.mem ∧
       ¬ Safe (generalCombineS4LaunchWith G Bool.false Bool.false Bool.false Bool.false) f27.mem) := by
  intro GSharp backSharp E
  have hANSharp : GenAfterNotifyS4 GSharp mkSharpConcreteState := by
    refine ⟨fun _ _ _ => by simp [mkSharpConcreteState, mkNotifyState, extChannelHead],
      fun _ _ _ => by simp [mkSharpConcreteState, mkNotifyState, extChannelTail],
      fun c s t d _ _ => ?_⟩
    fin_cases c; fin_cases s; fin_cases d; fin_cases t
    · simp only [mkSharpConcreteState, mkNotifyState, extSendHeadAddr, ↓reduceIte]; rfl
    · simp only [mkSharpConcreteState, mkNotifyState, extSendHeadAddr, ↓reduceIte]; congr 1; decide
  have hRLSharp : GenRowLayoutS4 GSharp backSharp mkSharpConcreteState :=
    fun _ _ _ _ _ _ _ _ => by simp [mkSharpConcreteState, mkNotifyState, extXAddr, backSharp]
  have hSTSharp : GenStartS4 GSharp mkSharpConcreteState :=
    ⟨fun _ _ _ => by simp [mkSharpConcreteState, mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkSharpConcreteState, mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkSharpConcreteState, mkNotifyState, extWarpRetired]⟩
  have hSharpCtrl := generalCombineS4_hCap_sharp_concrete_not_completes backSharp mkSharpConcreteState
    hANSharp hRLSharp hSTSharp
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      2 1 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 2) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, _, s27, f27, _, _,
    r22, c22, -, r23, c23, -, r25, c25, -, -, -, r27, c27, -, -, -, -, -, -⟩ :=
    deepep_general_k28_state_chain_completes E 2 1 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 4) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 2) rfl hStart0
  have hReuse01 : 2 < E.chRouteLen ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ := by
    have hLen : E.chRouteLen ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ = 3 := by
      simp only [ExtendedDispatchParams.chRouteLen, ExtendedDispatchParams.chRouteTokens,
        ExtendedDispatchParams.chSliceTokens, ExtendedDispatchParams.tokenStart,
        ExtendedDispatchParams.tokenEnd, ExtendedDispatchParams.tokensPerChannel,
        VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank,
        VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
        VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts,
        ExtendedDispatchParams.toDispatchParams, E, concreteExtWitnessParams]
      decide
    omega
  have hCtrls := neg_general_k28_controls_composed E 2 1 2 (by decide) (by decide) (by decide) (by decide)
    (witnessVecExpert2H 4) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
    {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
    (mkGarbageSendHeadState 2) rfl hStart0
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) hReuse01
    r22 c22 r23 c23 r25 c25 r27 c27
  exact ⟨hSharpCtrl, ⟨s22, f22, s23, f23, s25, f25, s27, f27,
    r22, c22, r23, c23, r25, c25, r27, c27, hCtrls⟩⟩

end ConcreteWitnesses

/-! ## 5. Complete Axiom & Trust-Assumption Audits -/

#axiomsClean resetK28GeneralSharedMem_numRanks
#axiomsClean resetK28GeneralSharedMem_genStart
#axiomsClean resetK28GeneralSharedMem_cell_global
#axiomsClean repairedExtK27_discharges_genCombine
#axiomsClean deepep_general_k28_state_chain_repaired
#axiomsClean deepep_general_k28_state_chain_completes
#axiomsClean deepep_general_k28_cached_state_chain_repaired
#axiomsClean deepep_general_k28_cached_state_chain_completes
#axiomsClean neg_general_k28_hCap_sharp_deadlock
#axiomsClean neg_general_k28_controls_composed
#axiomsClean deepep_general_k28_state_chain_concrete_witness
#axiomsClean deepep_general_k28_threeRank_state_chain_concrete_witness
#axiomsClean deepep_general_k28_ring_reuse_concrete_witness
#axiomsClean deepep_general_k28_negative_controls_concrete_witness

/--
info: Trust assumptions used by deepep_general_k28_state_chain_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_state_chain_repaired

/--
info: Trust assumptions used by deepep_general_k28_state_chain_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_state_chain_completes

/--
info: Trust assumptions used by deepep_general_k28_cached_state_chain_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_cached_state_chain_repaired

/--
info: Trust assumptions used by deepep_general_k28_cached_state_chain_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_cached_state_chain_completes

/--
info: Trust assumptions used by neg_general_k28_hCap_sharp_deadlock:
  none
-/
#guard_msgs in #print_trust_assumptions neg_general_k28_hCap_sharp_deadlock

/--
info: Trust assumptions used by neg_general_k28_controls_composed:
  none
-/
#guard_msgs in #print_trust_assumptions neg_general_k28_controls_composed

/--
info: Trust assumptions used by deepep_general_k28_state_chain_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_state_chain_concrete_witness

/--
info: Trust assumptions used by deepep_general_k28_threeRank_state_chain_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_threeRank_state_chain_concrete_witness

/--
info: Trust assumptions used by deepep_general_k28_ring_reuse_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_ring_reuse_concrete_witness

/--
info: Trust assumptions used by deepep_general_k28_negative_controls_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_general_k28_negative_controls_concrete_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
