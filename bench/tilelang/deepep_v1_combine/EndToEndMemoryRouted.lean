/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1_combine.MemoryRoutedK23K25

/-!
# DeepEP v1 Memory-Routed End-to-End S4 State Chains & Concrete Witnesses (`#2600` Gap 5)

UNSIGNED. Composes the memory-routed K23 / K25 / K26 kernels and the two-stage row-major
address-map bridge from `MemoryRoutedK23K25.lean` (`deepepChainAddrMap` for K22/K23 and
`deepepCombineAddrMap` for K27, which differ on `send_head`; one unified map awaits item 6,
in-place `send_head`) into unbroken single-iteration and two-iteration
S4 state chains ending in `generalCombineS4Launch`:

1. **Single-Iteration Memory-Routed Unbroken S4 State Chain:**
   `σ₀ --[k22MultiRankLaunch]--> f22.mem --[memRoutedExtK23Launch (ZERO R!)]--> f23.mem
   --[memRoutedExtDispatchLaunch]--> f25.mem --[applyLocalExpertsExt]--> σ_exp
   --[repairedExtK27Launch]--> f27.mem --[generalCombineS4Launch]--> f28.mem`
   - `deepep_mem_routed_state_chain_repaired`: `SoundLaunch`, `Safe`, `DRF`, `¬ Fault`,
     `ImplementsAll`, exact `moeCombine` / `topkExpertEvalExt` outputs, and row-major
     `MemViewUnderMap` transports under `hChunkLeCap : k28Chunk ≤ k28Cap` ONLY.
   - `deepep_mem_routed_state_chain_completes`: full existential completion witness across all 6
     stages under `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`.

2. **Two-Iteration Cached Memory-Routed Unbroken S4 State Chain:**
   Iteration 1 ending in `f28.mem`, followed directly from `f28.mem` by
   `repairedExtK24Launch → memRoutedExtCachedDispatchLaunch → applyLocalExpertsExt →
   repairedExtK27Launch → resetK28GeneralSharedMem → generalCombineS4Launch`, where Iteration 2's
   `memRoutedExtCachedDispatchLaunch` reads K23's persisted `channel_prefix_matrix` and K22's
   persisted `is_token_in_rank` directly from `f28.mem` → `f24.mem`:
   - `deepep_mem_routed_cached_state_chain_repaired` (`hChunkLeCap` only)
   - `deepep_mem_routed_cached_state_chain_completes` (`hCap`)

3. **Zero-Binder Concrete Witnesses:**
   - 2-rank two-iteration cached memory-routed chain (`numRanks = 2, numChannels = 2, hidden = 2`)
     with row-major `MemViewUnderMap` transport at K22, K23, and K27 (two stage maps differing on
     `send_head`; one map awaits item 6).
   - 3-rank single-iteration memory-routed chain (`numRanks = 3, numChannels = 2, hidden = 2`).
   - Negative-control witness on reachable post-K22 and post-K23 states instantiating dropped
     `DD:70` exit acquire, dropped `DD:114` CTA barrier, corrupted K22 `is_token_in_rank` and
     `num_tokens_per_rank` cells, and inflated `channel_prefix_matrix` causing memory-routed K25
     to hang (`¬ Completes`; the corresponding K26 hang theorem is proved parametrically in
     `MemoryRoutedK23K25.lean`).
-/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMemoryRouted

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Layout
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
  (DispatchParams rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr recvSrcIdxAddr encodeOffset)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
  (ExtendedDispatchParams ExtPC ExtVariant repairedExtVariant
   chStartOff chEndOff chTailAddr chHeadAddr chRecvOffsetAddr chSendHeadAddr
   AfterNotifyExtDispatchState AfterNotifyExtCachedDispatchState
   ExtK25DispatchPost ExtK26CachedDispatchPost concreteExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (mkGarbageSendHeadState mkNotifyState)
open VeriTile.Bench.TileScaleDeepEPV1Combine
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
open VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25

/-! ## 1. Stage-Bridge Helpers for Memory-Routed K25 / K26 / K24 -/

private theorem evalLocalExpertsExt_eq_of_memExtK25 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f25 : Config (MemExtPC E.numTokens)}
    (hPost : MemExtK25DispatchPost E σ₀ f25)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f25.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  let fDummy : Config ExtPC := { mem := f25.mem, history := [], pending := [], pc := fun _ => none }
  have hExt : ExtK25DispatchPost E σ₀ fDummy :=
    ⟨hPost.2.1, hPost.2.2.1, hPost.2.2.2.1, hPost.2.2.2.2.1, hPost.2.2.2.2.2.1,
     hPost.2.2.2.2.2.2.1, hPost.2.2.2.2.2.2.2.1, hPost.2.2.2.2.2.2.2.2.1⟩
  exact evalLocalExpertsExt_eq_of_extK25 E expertFn σ₀ hExt d row s t hRow h

private theorem evalLocalExpertsExt_eq_of_memExtK26 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f26 : Config (MemExtPC E.numTokens)}
    (hPost : MemExtK26CachedDispatchPost E σ₀ f26)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f26.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  let fDummy : Config ExtPC := { mem := f26.mem, history := [], pending := [], pc := fun _ => none }
  have hExt : ExtK26CachedDispatchPost E f26.mem fDummy :=
    ⟨hPost.2.1, hPost.2.2.1,
     fun ch s d k hk j => ⟨rfl, hPost.2.2.2.1 ch s d k hk j⟩,
     fun ch s d k hk j => ⟨rfl, hPost.2.2.2.2.1 ch s d k hk j⟩,
     hPost.2.2.2.2.2.1, hPost.2.2.2.2.2.2.1,
     fun s d => ⟨rfl, (hPost.2.2.2.2.2.2.2.1 s d).2⟩,
     hPost.2.2.2.2.2.2.2.2.1⟩
  exact evalLocalExpertsExt_eq_of_extK26 E expertFn f26.mem hExt d row s t hRow h

private theorem withPayloadH_tokenToRank_mr (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
  congr 1; funext j
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_routing_mr (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    (E.withPayloadH np).toDispatchParams.routing = E.toDispatchParams.routing := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routing
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  congr 1
  · funext s t; ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact iff_of_eq (congrArg (· = Bool.true) (withPayloadH_tokenToRank_mr E np s t d))
  · funext s t d
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_rankOffset_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH p).rankOffset s d = E.rankOffset s d := by
  unfold ExtendedDispatchParams.rankOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  refine Finset.sum_congr rfl fun s' _ => ?_
  congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_mr E p s' t d

private theorem withPayloadH_endOffset_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH p).toDispatchParams.endOffset s d = E.toDispatchParams.endOffset s d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.endOffset
  rw [show (E.withPayloadH p).toDispatchParams.startOffset s d = E.toDispatchParams.startOffset s d from
        withPayloadH_rankOffset_mr E p s d]
  congr 1
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_mr E p s t d

private theorem withPayloadH_chRouteTokens_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH p).chRouteTokens ch s d = E.chRouteTokens ch s d := by
  unfold ExtendedDispatchParams.chRouteTokens
  apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_mr E p s t d

private theorem withPayloadH_chRouteLen_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH p).chRouteLen ch s d = E.chRouteLen ch s d :=
  congrArg List.length (withPayloadH_chRouteTokens_mr E p ch s d)

private theorem withPayloadH_chStartOffset_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH p).chStartOffset ch s d = E.chStartOffset ch s d := by
  unfold ExtendedDispatchParams.chStartOffset
  refine Finset.sum_congr rfl fun c' _ => withPayloadH_chRouteLen_mr E p c' s d

private theorem withPayloadH_chEndOffset_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH p).chEndOffset ch s d = E.chEndOffset ch s d := by
  unfold ExtendedDispatchParams.chEndOffset
  rw [withPayloadH_chStartOffset_mr, withPayloadH_chRouteLen_mr]

private theorem withPayloadH_chRouteToken_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat)
    (hk : k < (E.withPayloadH p).chRouteLen ch s d) :
    (E.withPayloadH p).chRouteToken ch s d k hk =
      E.chRouteToken ch s d k (withPayloadH_chRouteLen_mr E p ch s d ▸ hk) := by
  unfold ExtendedDispatchParams.chRouteToken
  have hEq : (E.withPayloadH p).chRouteTokens ch s d = E.chRouteTokens ch s d :=
    withPayloadH_chRouteTokens_mr E p ch s d
  have hgo : ∀ (l₁ l₂ : List (Fin E.numTokens)) (hl : l₁ = l₂) (h1 : k < l₁.length),
      l₁[k]'h1 = l₂[k]'(hl ▸ h1) := by intro l₁ l₂ hl h1; subst hl; rfl
  exact hgo _ _ hEq hk

private theorem withPayloadH_localExpertIdx_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH p).toDispatchParams.localExpertIdx s t d j =
      E.toDispatchParams.localExpertIdx s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_localExpertWeight_mr (E : ExtendedDispatchParams)
    (p : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH p).toDispatchParams.localExpertWeight s t d j =
      E.toDispatchParams.localExpertWeight s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertWeight
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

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
    exact extDispatch_chPos_chRouteToken_eq E (k28Chunk + numRedWarps) k28Chunk numRedWarps
      hChunk hRedWarps (by omega) hSentinel c s d k hk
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

/-- Repaired K24 preserves K23's `channel_prefix_matrix` and K22's `is_token_in_rank` verbatim,
discharging `AfterNotifyExtCachedDispatchWithChPrefix` for memory-routed K26! -/
theorem repairedExtK24_discharges_extCachedDispatchWithChPrefix (E : ExtendedDispatchParams)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hRP : ∀ s d : Fin E.numRanks,
      σ₀.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d))
    (hTI : ∀ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen ch s d)
      (j : Fin E.topK),
      σ₀.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j))
    (hTW : ∀ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen ch s d)
      (j : Fin E.topK),
      σ₀.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j))
    (hChP : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      σ₀.cell (chPrefixAddr s.val d.val c.val) = .of .nat (E.chEndOffset c s d))
    (hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ₀.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))
    {sched : Schedule} {f24 : Config ExtK24PC}
    (run24 : Run (repairedExtK24Launch E.numRanks E.numChannels)
      ((repairedExtK24Launch E.numRanks E.numChannels).initial σ₀) sched f24)
    (comp24 : Complete f24) :
    AfterNotifyExtCachedDispatchWithChPrefix E f24.mem := by
  have hBase := repairedExtK24_discharges_extCachedDispatch E σ₀ hNR hRP hTI hTW run24 comp24
  have hPost := (repairedExtK24_implementsAll E.numRanks E.numChannels σ₀).2 sched f24 run24 comp24
  refine ⟨hBase, fun c s d => ?_, fun s t d => ?_⟩
  · exact (hPost.2.2 _ (by simp [IsExtCtrlRegion, chPrefixAddr])).trans (hChP c s d)
  · exact (hPost.2.2 _ (by simp [IsExtCtrlRegion, isTokenInRankAddr])).trans (hTok s t d)

/-! ## 2. Headline Single- & Two-Iteration Memory-Routed End-to-End S4 State Chains -/

/-- UNSIGNED. **Headline single-iteration memory-routed unbroken S4 state chain (`hChunkLeCap` ONLY):**
Composes `k22MultiRankLaunch → memRoutedExtK23Launch (ZERO R!) → memRoutedExtDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → generalCombineS4Launch` with zero free intermediate
states, proving `SoundLaunch`/`Safe`/`DRF`/`¬ Fault`/`ImplementsAll`, exact `moeCombine` &
`topkExpertEvalExt` outputs across ALL S4 schedules, and two-stage row-major `MemViewUnderMap`
transports at K22, K23 (`deepepChainAddrMap`), and K27 (`deepepCombineAddrMap`; the two stage maps
differ on `send_head`, and one unified map awaits item 6, in-place `send_head`). -/
theorem deepep_mem_routed_state_chain_repaired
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
    {sched23 : Schedule} {f23 : Config MemK23PC}
    (run23 : Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config (MemExtPC E.numTokens)}
    (run25 : Run (memRoutedExtDispatchLaunch E repairedExtVariant)
      ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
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
    Safe (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens) f22.mem ∧
    AfterNotifyExtDispatchWithChPrefix E f23.mem ∧
    Safe (memRoutedExtDispatchLaunch E repairedExtVariant) f23.mem ∧
    MemExtK25DispatchPost E f23.mem f25 ∧
    GenAfterNotifyS4 G f27.mem ∧
    SoundLaunch (generalCombineS4Launch G) ∧
    Safe (generalCombineS4Launch G) f27.mem ∧
    ¬ DataRace (generalCombineS4Launch G) f28.history ∧
    ¬ Fault (generalCombineS4Launch G) f28 ∧
    K22RowMajorCorePost E.toDispatchParams
      (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f22.mem) ∧
    AfterNotifyExtDispatchWithChPrefixRowMajor E
      (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f23.mem) ∧
    GenAfterNotifyS4RowMajor G
      (transportStateUnderMap (deepepCombineAddrMapInv E.numRanks) f27.mem) ∧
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
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing :=
    hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 run22 comp22
  have hSafe23 := memRoutedExtK23_safe E.numRanks E.numChannels E.numTokens f22.mem
  have hAfter23 : AfterNotifyExtDispatchWithChPrefix E f23.mem :=
    memRoutedExtK23_discharges_of_k22MultiRankPost E threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR hPost22 run23 comp23
  have hPost23 := (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens f22.mem).2
    sched23 f23 run23 comp23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  have hSafe25 := memRoutedExtDispatch_safe E f23.mem hAfter23
  have hPost25 : MemExtK25DispatchPost E f23.mem f25 :=
    (memRoutedExtDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hNG25 := hPost25.2.2.2.2.2.2.2.2.2.2.2
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hNG25 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_memExtK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_genCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp run27 comp27
  dsimp only
  rw [hReq] at run28 ⊢
  let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  have hSafe28 : Safe (generalCombineS4Launch G) f27.mem :=
    generalCombineS4_safe G back f27.mem hAN27 hRL27 hST27
  have hPost28 : GenCombineS4Post G back f28 :=
    (generalCombineS4_implementsAll G back f27.mem hAN27 hRL27 hST27).2 sched28 f28 run28 comp28
  have hView22 := transportStateUnderMap_memView
    (deepepChainAddrMap_leftInvOn E.numRanks E.numChannels E.numTokens) f22.mem
  have hView23 := transportStateUnderMap_memView
    (deepepChainAddrMap_leftInvOn E.numRanks E.numChannels E.numTokens) f23.mem
  have hView27 := transportStateUnderMap_memView
    (deepepCombineAddrMap_leftInvOn E.numRanks E.numChannels) f27.mem
  refine ⟨hPost22, rfl, hSafe23, hAfter23, hSafe25, hPost25, hAN27,
    generalCombineS4_soundLaunch G, hSafe28, hSafe28.2.1 sched28 f28 run28,
    hSafe28.2.2 sched28 f28 run28,
    k22MultiRankPost_to_rowMajor E.toDispatchParams E.numChannels threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR f22 hPost22 _ hView22,
    (memView_afterNotifyExtDispatchWithChPrefix_iff E f23.mem _ hView23).mp hAfter23,
    (memView_genAfterNotifyS4_iff G f27.mem _ hView27).mp hAN27,
    ?_, ?_⟩
  · intro c s d
    exact (hPost28.2 c s d).trans
      (extDispatch_chCount_eq_chRouteLen E (k28Chunk + numRedWarps) k28Chunk numRedWarps
        hChunk hRedWarps (by omega) hSentinel c s d)
  · intro order hCov s t h
    have hComb := hPost28.1 order hCov s t h
    have hSumEq : moeCombine order back s (t, h) =
        ∑ d ∈ E.toDispatchParams.routing.dest s t,
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h :=
      ReduceOrder.eval_eq_sum_of_coversOn
        (fun d => rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) (hCov s t)
    refine ⟨hComb, hComb.trans hSumEq, fun hDiv => ?_⟩
    exact (hComb.trans hSumEq).trans
      (sum_rankExpertContributionExt_eq_topk_sum E hDiv expertFn s t (fun h' => E.payloadH s t h') h)

/-- UNSIGNED. **Headline single-iteration memory-routed completion theorem (`hCap`):**
constructs an explicit complete, race-free, fault-free 6-stage S4 execution witness from `σ₀`
through `k22MultiRankLaunch → memRoutedExtK23Launch (NO R!) → memRoutedExtDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → generalCombineS4Launch`. -/
theorem deepep_mem_routed_state_chain_completes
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
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC E.numTokens))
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
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      ¬ DataRace (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens) f23.history ∧
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (memRoutedExtDispatchLaunch E repairedExtVariant) f25.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27 ∧ Complete f27 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens) f27.history ∧
      Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (generalCombineS4Launch G) f28.history ∧
      ¬ Fault (generalCombineS4Launch G) f28 ∧
      K22RowMajorCorePost E.toDispatchParams
        (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f22.mem) ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E
        (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f23.mem) ∧
      GenAfterNotifyS4RowMajor G
        (transportStateUnderMap (deepepCombineAddrMapInv E.numRanks) f27.mem) ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G f28.mem s (t, h) =
          ∑ d ∈ E.toDispatchParams.routing.dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  obtain ⟨s22, f22, r22, c22, d22⟩ :=
    k22MultiRank_completes E.toDispatchParams threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀
  have hPost22 := (k22MultiRank_implementsAll E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2
    s22 f22 r22 c22
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing :=
    hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 r22 c22
  obtain ⟨s23, f23, r23, c23, d23⟩ :=
    memRoutedExtK23_completes E.numRanks E.numChannels E.numTokens f22.mem
  have hAfter23 := memRoutedExtK23_discharges_of_k22MultiRankPost E threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR hPost22 r23 c23
  have hPost23 := (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens f22.mem).2
    s23 f23 r23 c23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  obtain ⟨s25, f25, r25, c25, d25⟩ := memRoutedExtDispatch_completes E f23.mem hAfter23
  have hPost25 := (memRoutedExtDispatch_implementsAll E f23.mem hAfter23).2 s25 f25 r25 c25
  have hNG25 := hPost25.2.2.2.2.2.2.2.2.2.2.2
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hNG25 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  obtain ⟨s27, f27, r27, c27, d27⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E expertFn f25.mem)
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_memExtK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_genCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp r27 c27
  let G_eq := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  obtain ⟨s28, f28, r28_eq, c28, -⟩ := generalCombineS4_completes G_eq back f27.mem hCap hAN27 hRL27 hST27
  have r28 : Run (generalCombineS4Launch (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial f27.mem)
      s28 f28 := by simpa [hReq] using r28_eq
  have hChain := deepep_mem_routed_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 r22 c22 r23 c23 r25 c25 r27 c27 r28 c28
  obtain ⟨-, -, -, -, -, -, -, -, -, d28, nf28, hRM22, hRM23, hRM27, -, hVals⟩ := hChain
  refine ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, d23, r25, c25, d25, r27, c27, d27, r28, c28, d28, nf28,
    hRM22, hRM23, hRM27, fun s t h => ?_⟩
  let order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s' t' => ReduceOrder.ofList ((routingOfK22State E.toDispatchParams f22.mem).dest s' t').toList
  have hCov : ∀ s' t', (order s' t').CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s' t') := fun s' t' =>
    ⟨by simp only [order, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _,
     fun d => by simp only [order, ReduceOrder.leaves_ofList]; exact Finset.mem_toList⟩
  have hv := hVals order hCov s t h
  rw [hReq] at hv
  exact ⟨hv.2.1, hv.2.2⟩

/-- UNSIGNED. **Headline TWO-ITERATION cached memory-routed unbroken S4 state chain
(`hChunkLeCap` ONLY):**
Iteration 1 (`k22MultiRankLaunch → memRoutedExtK23Launch (NO R!) → memRoutedExtDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → generalCombineS4Launch`) followed directly from
`f28.mem` by Iteration 2 (`repairedExtK24Launch → memRoutedExtCachedDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → resetK28GeneralSharedMem → generalCombineS4Launch`).
K23's `channel_prefix_matrix` and K22's `is_token_in_rank` survive K25, `applyLocalExpertsExt`,
K27, general K28, and K24 verbatim so Iteration 2's cached K26 consumes them directly from S4
memory! -/
theorem deepep_mem_routed_cached_state_chain_repaired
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
    {sched23 : Schedule} {f23 : Config MemK23PC}
    (run23 : Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config (MemExtPC E.numTokens)}
    (run25 : Run (memRoutedExtDispatchLaunch E repairedExtVariant)
      ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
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
    {sched26 : Schedule} {f26 : Config (MemExtPC E.numTokens)}
    (run26 : Run (memRoutedExtCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant)
      ((memRoutedExtCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant).initial f24.mem)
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
    AfterNotifyExtCachedDispatchWithChPrefix E' f24.mem ∧
    Safe (memRoutedExtCachedDispatchLaunch E' repairedExtVariant) f24.mem ∧
    MemExtK26CachedDispatchPost E' f24.mem f26 ∧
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
  have hIter1 := deepep_mem_routed_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 run22 comp22 run23 comp23 run25 comp25 run27 comp27 run28 comp28
  obtain ⟨-, hReq, -, hAfter23, -, hPost25, -, -, -, -, -, -, -, -, -, -⟩ := hIter1
  have hNR25 : f25.mem.numRanks = E.numRanks := hPost25.1.trans hAfter23.base.numRanksEq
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
  have hAfter24 : AfterNotifyExtCachedDispatchWithChPrefix E' f24.mem :=
    repairedExtK24_discharges_extCachedDispatchWithChPrefix E' f28.mem hNR28
      (fun s d => by
        rw [withPayloadH_endOffset_mr E newPayloadH s d]
        exact (hKeepMeta d.val "rank_prefix_matrix" s.val
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans (hPost25.2.2.2.2.2.2.2.1 s d).2)
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_mr, withPayloadH_chStartOffset_mr, withPayloadH_chRouteToken_mr,
          withPayloadH_localExpertIdx_mr]
        exact (hKeepMeta d.val "recv_topk_idx" (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.2.1 ch s d k (withPayloadH_chRouteLen_mr E newPayloadH ch s d ▸ hk) j))
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_mr, withPayloadH_chStartOffset_mr, withPayloadH_chRouteToken_mr,
          withPayloadH_localExpertWeight_mr]
        exact (hKeepMeta d.val "recv_topk_weights" (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.2.2.1 ch s d k (withPayloadH_chRouteLen_mr E newPayloadH ch s d ▸ hk) j))
      (fun c s d => by
        rw [withPayloadH_chEndOffset_mr]
        exact (hKeepMeta s.val "channel_prefix_matrix" (Nat.pair d.val c.val)
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          ((hPost25.2.2.2.2.2.2.2.2.2.1 c s d).trans (hAfter23.chPrefix c s d)))
      (fun s t d => by
        rw [withPayloadH_tokenToRank_mr]
        exact (hKeepMeta s.val "is_token_in_rank" (Nat.pair t.val d.val)
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          ((hPost25.2.2.2.2.2.2.2.2.2.2.1 s t d).trans (hAfter23.isTokenInRank s t d)))
      run24 comp24
  have hSafe26 := memRoutedExtCachedDispatch_safe E' f24.mem hAfter24
  have hPost26 : MemExtK26CachedDispatchPost E' f24.mem f26 :=
    (memRoutedExtCachedDispatch_implementsAll E' f24.mem hAfter24).2 sched26 f26 run26 comp26
  let back2 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_genRowLayoutS4 E' expertFn2 k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_memExtK26 E' expertFn2 f24.mem hPost26 d row s t hRow h)
  have hSH_exp2 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn2 f26.mem _ (by simp [chSendHeadAddr])).trans
      (hPost26.2.2.2.2.2.2.1 s d t)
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
  dsimp only
  have hReq' : routingOfK22State E.toDispatchParams f22.mem = E'.toDispatchParams.routing :=
    hReq.trans (withPayloadH_routing_mr E newPayloadH).symm
  rw [hReq'] at run28_2 ⊢
  have hSafe28_2 := generalCombineS4_safe G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) hAN27_2 hRL27_2 hST27_2
  have hPost28_2 := (generalCombineS4_implementsAll G2_eq back2 (resetK28GeneralSharedMem f27_2.mem)
    hAN27_2 hRL27_2 hST27_2).2 sched28_2 f28_2 run28_2 comp28_2
  refine ⟨hAfter24, hSafe26, hPost26, generalCombineS4_soundLaunch G2_eq, hSafe28_2,
    hSafe28_2.2.1 sched28_2 f28_2 run28_2, hSafe28_2.2.2 sched28_2 f28_2 run28_2, ?_⟩
  intro order hCov s t h
  have hComb := hPost28_2.1 order hCov s t h
  have hSumEq : moeCombine order back2 s (t, h) =
      ∑ d ∈ E'.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h :=
    ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h) (hCov s t)
  refine ⟨hComb, hComb.trans hSumEq, fun hDiv => ?_⟩
  exact (hComb.trans hSumEq).trans
    (sum_rankExpertContributionExt_eq_topk_sum E' hDiv expertFn2 s t (fun h' => newPayloadH s t h') h)

/-- UNSIGNED. **Headline TWO-ITERATION cached memory-routed completion theorem (`hCap`):**
constructs an explicit complete, race-free, fault-free 10-stage S4 execution witness spanning
both Iteration 1 and Iteration 2 directly from `f28.mem`. -/
theorem deepep_mem_routed_cached_state_chain_completes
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
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC E.numTokens))
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched24 : Schedule) (f24 : Config ExtK24PC)
      (sched26 : Schedule) (f26 : Config (MemExtPC E.numTokens))
      (sched27_2 : Schedule) (f27_2 : Config ExtK27PC)
      (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧ Complete f22 ∧
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn1 f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧ Complete f28 ∧
      Run (repairedExtK24Launch E.numRanks E.numChannels)
        ((repairedExtK24Launch E.numRanks E.numChannels).initial f28.mem) sched24 f24 ∧ Complete f24 ∧
      ¬ DataRace (repairedExtK24Launch E.numRanks E.numChannels) f24.history ∧
      Run (memRoutedExtCachedDispatchLaunch E' repairedExtVariant)
        ((memRoutedExtCachedDispatchLaunch E' repairedExtVariant).initial f24.mem) sched26 f26 ∧ Complete f26 ∧
      ¬ DataRace (memRoutedExtCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E' expertFn2 f26.mem)) sched27_2 f27_2 ∧ Complete f27_2 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens) f27_2.history ∧
      Run (generalCombineS4Launch G2)
        ((generalCombineS4Launch G2).initial (resetK28GeneralSharedMem f27_2.mem)) sched28_2 f28_2 ∧ Complete f28_2 ∧
      ¬ DataRace (generalCombineS4Launch G2) f28_2.history ∧
      ¬ Fault (generalCombineS4Launch G2) f28_2 ∧
      K22RowMajorCorePost E.toDispatchParams
        (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f22.mem) ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E
        (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f23.mem) ∧
      GenAfterNotifyS4RowMajor G1
        (transportStateUnderMap (deepepCombineAddrMapInv E.numRanks) f27.mem) ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G1 f28.mem s (t, h) =
          ∑ d ∈ E.toDispatchParams.routing.dest s t,
            rankExpertContributionExt E expertFn1 s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G1 f28.mem s (t, h) =
            topkExpertEvalExt E expertFn1 s t (fun h' => E.payloadH s t h') h)) ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G2 f28_2.mem s (t, h) =
          ∑ d ∈ E'.toDispatchParams.routing.dest s t,
            rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G2 f28_2.mem s (t, h) =
            topkExpertEvalExt E' expertFn2 s t (fun h' => newPayloadH s t h') h)) := by
  intro E'
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, -, r23, c23, -, r25, c25, -, r27, c27, -, r28, c28, -, -, hRM22, hRM23, hRM27, hOut1⟩ :=
    deepep_mem_routed_state_chain_completes E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap
      hSentinel expertFn1 threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe
      hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀ hNR hStart0
  have hIter1 := deepep_mem_routed_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 r22 c22 r23 c23 r25 c25 r27 c27 r28 c28
  obtain ⟨-, hReq, -, hAfter23, -, hPost25, -, -, -, -, -, -, -, -, -, -⟩ := hIter1
  have hNR25 : f25.mem.numRanks = E.numRanks := hPost25.1.trans hAfter23.base.numRanksEq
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
  have hAfter24 : AfterNotifyExtCachedDispatchWithChPrefix E' f24.mem :=
    repairedExtK24_discharges_extCachedDispatchWithChPrefix E' f28.mem hNR28
      (fun s d => by
        rw [withPayloadH_endOffset_mr E newPayloadH s d]
        exact (hKeepMeta d.val "rank_prefix_matrix" s.val
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans (hPost25.2.2.2.2.2.2.2.1 s d).2)
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_mr, withPayloadH_chStartOffset_mr, withPayloadH_chRouteToken_mr,
          withPayloadH_localExpertIdx_mr]
        exact (hKeepMeta d.val "recv_topk_idx" (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.2.1 ch s d k (withPayloadH_chRouteLen_mr E newPayloadH ch s d ▸ hk) j))
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_mr, withPayloadH_chStartOffset_mr, withPayloadH_chRouteToken_mr,
          withPayloadH_localExpertWeight_mr]
        exact (hKeepMeta d.val "recv_topk_weights" (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val).offset
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          (hPost25.2.2.2.2.1 ch s d k (withPayloadH_chRouteLen_mr E newPayloadH ch s d ▸ hk) j))
      (fun c s d => by
        rw [withPayloadH_chEndOffset_mr]
        exact (hKeepMeta s.val "channel_prefix_matrix" (Nat.pair d.val c.val)
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          ((hPost25.2.2.2.2.2.2.2.2.2.1 c s d).trans (hAfter23.chPrefix c s d)))
      (fun s t d => by
        rw [withPayloadH_tokenToRank_mr]
        exact (hKeepMeta s.val "is_token_in_rank" (Nat.pair t.val d.val)
          (by decide) (by simp [IsExtK27WrittenRegion])
          (by decide) (by decide) (by decide) (by decide)).trans
          ((hPost25.2.2.2.2.2.2.2.2.2.2.1 s t d).trans (hAfter23.isTokenInRank s t d)))
      r24 c24
  obtain ⟨s26, f26, r26, c26, d26⟩ := memRoutedExtCachedDispatch_completes E' f24.mem hAfter24
  have hPost26 := (memRoutedExtCachedDispatch_implementsAll E' f24.mem hAfter24).2 s26 f26 r26 c26
  obtain ⟨s27_2, f27_2, r27_2, c27_2, d27_2⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E' expertFn2 f26.mem)
  have hPost27_2 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E' expertFn2 f26.mem)).2 s27_2 f27_2 r27_2 c27_2
  have hSH_exp2 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn2 f26.mem _ (by simp [chSendHeadAddr])).trans
      (hPost26.2.2.2.2.2.2.1 s d t)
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
  have hST27_2 : GenStartS4 G2_eq (resetK28GeneralSharedMem f27_2.mem) :=
    resetK28GeneralSharedMem_genStart G2_eq f27_2.mem
  let back2 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_genRowLayoutS4 E' expertFn2 k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_memExtK26 E' expertFn2 f24.mem hPost26 d row s t hRow h)
  have hRL27_2 : GenRowLayoutS4 G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) := fun c s d t h hLo hHi hd =>
    (resetK28GeneralSharedMem_cell_global _ _ _ _).trans
      ((hPost27_2.2.2.2 _ (by simp [IsExtK27WrittenRegion])).trans
        (hRL_exp2 c s d t h hLo hHi hd))
  obtain ⟨s28_2, f28_2, r28_2_eq, c28_2, -⟩ :=
    generalCombineS4_completes G2_eq back2 (resetK28GeneralSharedMem f27_2.mem) hCap hAN27_2 hRL27_2 hST27_2
  have hReq' : routingOfK22State E.toDispatchParams f22.mem = E'.toDispatchParams.routing :=
    hReq.trans (withPayloadH_routing_mr E newPayloadH).symm
  have r28_2 : Run (generalCombineS4Launch (genCombineParamsOfDispatch E'
        (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch (genCombineParamsOfDispatch E'
        (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial
        (resetK28GeneralSharedMem f27_2.mem))
      s28_2 f28_2 := by simpa [hReq'] using r28_2_eq
  have hChain2 := deepep_mem_routed_cached_state_chain_repaired E newPayloadH
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel expertFn1 expertFn2
    threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0
    r22 c22 r23 c23 r25 c25 r27 c27 r28 c28 r24 c24 r26 c26 r27_2 c27_2 r28_2 c28_2
  obtain ⟨-, -, -, -, -, d28_2, nf28_2, hVals2⟩ := hChain2
  refine ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, r27_2, c27_2, d27_2, r28_2, c28_2, d28_2, nf28_2,
    hRM22, hRM23, hRM27, hOut1, fun s t h => ?_⟩
  let order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s' t' => ReduceOrder.ofList ((routingOfK22State E.toDispatchParams f22.mem).dest s' t').toList
  have hCov : ∀ s' t', (order s' t').CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s' t') := fun s' t' =>
    ⟨by simp only [order, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _,
     fun d => by simp only [order, ReduceOrder.leaves_ofList]; exact Finset.mem_toList⟩
  have hv := hVals2 order hCov s t h
  rw [hReq'] at hv
  exact ⟨hv.2.1, hv.2.2⟩

/-! ## 3. Zero-Binder Concrete Witnesses (2-Rank Cached, 3-Rank, and Negative Controls) -/

private theorem sum_fin2_mr {n : Nat} (hn : n = 2) (f : Fin n → ℝ) :
    (∑ j : Fin n, f j) = f ⟨0, by omega⟩ + f ⟨1, by omega⟩ := by
  subst hn; simp [Fin.sum_univ_two]

private theorem mr_lt_3_6 : 3 < 6 := by decide
private theorem mr_lt_1_3 : 1 < 3 := by decide
private theorem mr_lt_2_3 : 2 < 3 := by decide
private theorem mr_lt_2_4 : 2 < 4 := by decide
private theorem mr_lt_3_4 : 3 < 4 := by decide

/-- UNSIGNED. **Zero-binder concrete witness 1 (2-Rank TWO-ITERATION Memory-Routed Cached Chain +
Row-Major Address-Map Transport):**
Executes both Iteration 1 (`K22 → memRoutedExtK23 (NO R!) → memRoutedExtDispatch → E₁ → K27 →
generalCombineS4`) and Iteration 2 directly from `f28.mem` (`K24 → memRoutedExtCachedDispatch →
E₂ → K27 → resetK28GeneralSharedMem → generalCombineS4`) at `numRanks = 2, numChannels = 2,
hidden = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3` from `mkGarbageSendHeadState 2`, verifying
exact numerical outputs across both iterations AND row-major `MemViewUnderMap` transport! -/
theorem deepep_mem_routed_twoRank_cached_concrete_witness :
    let E := concreteExtWitnessParams
    let E' := E.withPayloadH witnessCachedPayload2H
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC 6))
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched24 : Schedule) (f24 : Config ExtK24PC)
      (sched26 : Schedule) (f26 : Config (MemExtPC 6))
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
      Run (memRoutedExtK23Launch 2 2 6)
        ((memRoutedExtK23Launch 2 2 6).initial f22.mem) sched23 f23 ∧ Complete f23 ∧
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedExtK27Launch 2 2 6)
        ((repairedExtK27Launch 2 2 6).initial
          (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧ Complete f28 ∧
      Run (repairedExtK24Launch 2 2)
        ((repairedExtK24Launch 2 2).initial f28.mem) sched24 f24 ∧ Complete f24 ∧
      ¬ DataRace (repairedExtK24Launch 2 2) f24.history ∧
      Run (memRoutedExtCachedDispatchLaunch E' repairedExtVariant)
        ((memRoutedExtCachedDispatchLaunch E' repairedExtVariant).initial f24.mem) sched26 f26 ∧ Complete f26 ∧
      ¬ DataRace (memRoutedExtCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      Run (repairedExtK27Launch 2 2 6)
        ((repairedExtK27Launch 2 2 6).initial
          (applyLocalExpertsExt E' (witnessVecExpert2H 4) f26.mem)) sched27_2 f27_2 ∧ Complete f27_2 ∧
      Run (generalCombineS4Launch G2)
        ((generalCombineS4Launch G2).initial (resetK28GeneralSharedMem f27_2.mem)) sched28_2 f28_2 ∧ Complete f28_2 ∧
      ¬ DataRace (generalCombineS4Launch G2) f28_2.history ∧
      ¬ Fault (generalCombineS4Launch G2) f28_2 ∧
      K22RowMajorCorePost E.toDispatchParams
        (transportStateUnderMap (deepepChainAddrMapInv 2 2) f22.mem) ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E
        (transportStateUnderMap (deepepChainAddrMapInv 2 2) f23.mem) ∧
      GenAfterNotifyS4RowMajor G1
        (transportStateUnderMap (deepepCombineAddrMapInv 2) f27.mem) ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 5 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 7 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mr_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (343 : ℝ) / 2 ∧
      combineOfGenS4State G1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mr_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 175 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 45 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 47 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mr_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (453 : ℝ) / 2 ∧
      combineOfGenS4State G2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mr_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 230 := by
  intro E E'
  have hdiv : E.numRanks ∣ E.numExperts := ⟨2, rfl⟩
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 2) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, r27_2, c27_2, -, r28_2, c28_2, d28_2, nf28_2,
    hRM22, hRM23, hRM27, hOut1, hOut2⟩ :=
    deepep_mem_routed_cached_state_chain_completes E witnessCachedPayload2H
      3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 4) (witnessVecExpert2H 4)
      256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 2) rfl hStart0
  have h1_00 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 5 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_01 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 7 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_30 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (343 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_31 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 175 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2_00 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 45 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_01 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 47 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_30 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (453 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_31 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 230 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, r27_2, c27_2, r28_2, c28_2, d28_2, nf28_2,
    hRM22, hRM23, hRM27,
    (hOut1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1_00,
    (hOut1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h1_01,
    (hOut1 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1_30,
    (hOut1 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h1_31,
    (hOut2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h2_00,
    (hOut2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2_01,
    (hOut2 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h2_30,
    (hOut2 ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2_31⟩

/-- UNSIGNED. **Zero-binder concrete witness 2 (3-Rank Memory-Routed Unbroken S4 State Chain):**
`numRanks = 3, numChannels = 2, hidden = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3` from
`mkGarbageSendHeadState 3` with `witnessVecExpert2H 6`. -/
theorem deepep_mem_routed_threeRank_concrete_witness :
    let E := threeRankExtWitnessParams
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC 4))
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
      Run (memRoutedExtK23Launch 3 2 4)
        ((memRoutedExtK23Launch 3 2 4).initial f22.mem) sched23 f23 ∧ Complete f23 ∧
      ¬ DataRace (memRoutedExtK23Launch 3 2 4) f23.history ∧
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      ¬ DataRace (memRoutedExtDispatchLaunch E repairedExtVariant) f25.history ∧
      Run (repairedExtK27Launch 3 2 4)
        ((repairedExtK27Launch 3 2 4).initial
          (applyLocalExpertsExt E (witnessVecExpert2H 6) f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial f27.mem) sched28 f28 ∧ Complete f28 ∧
      ¬ DataRace (generalCombineS4Launch G) f28.history ∧
      ¬ Fault (generalCombineS4Launch G) f28 ∧
      combineOfGenS4State G f28.mem ⟨0, Nat.zero_lt_succ 2⟩ (⟨0, Nat.zero_lt_succ 3⟩, ⟨0, Nat.zero_lt_two⟩) = 6 ∧
      combineOfGenS4State G f28.mem ⟨1, mr_lt_1_3⟩ (⟨2, mr_lt_2_4⟩, ⟨0, Nat.zero_lt_two⟩) = (197 : ℝ) / 2 ∧
      combineOfGenS4State G f28.mem ⟨2, mr_lt_2_3⟩ (⟨3, mr_lt_3_4⟩, ⟨1, Nat.one_lt_two⟩) = 139 := by
  intro E
  have hdiv : E.numRanks ∣ E.numExperts := ⟨2, rfl⟩
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 3) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, d23, r25, c25, d25, r27, c27, -, r28, c28, d28, nf28,
    -, -, -, hOut⟩ :=
    deepep_mem_routed_state_chain_completes E 3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 6) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 3) rfl hStart0
  have h0 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 6 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨1, by decide⟩ ⟨2, by decide⟩
      (fun h' => E.payloadH ⟨1, by decide⟩ ⟨2, by decide⟩ h') ⟨0, by decide⟩ = (197 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨2, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨2, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 139 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mr (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, d23, r25, c25, d25, r27, c27, r28, c28, d28, nf28,
    (hOut ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h0,
    (hOut ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1,
    (hOut ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2⟩

/-- UNSIGNED. **Zero-binder concrete witness 3 (Memory-Routed Negative Controls on Reachable
States):**
On the reachable post-K22 (`f22.mem`) and post-K23 (`f23.mem`) states of `concreteExtWitnessParams`:
1. Dropping K23's `DD:70` exit acquire (`droppedExitAcquire := true`) violates `DRF`.
2. Dropping K23's `DD:114` CTA barrier (`droppedChBarrier := true`) violates `DRF`.
3. Flipping ONE K22 `is_token_in_rank` cell in `f22.mem` causes every complete
   `memRoutedExtK23Launch` run to fail `AfterNotifyExtDispatchWithChPrefix` (and a complete run
   exists).
4. Corrupting ONE K22 `num_tokens_per_rank` cell in `f22.mem` causes every complete
   `memRoutedExtK23Launch` run to fail `AfterNotifyExtDispatchWithChPrefix` (and a complete run
   exists).
5. Inflating ONE `channel_prefix_matrix` cell (`chEndOffset + 1`) in `f23.mem` causes
   `memRoutedExtDispatchLaunch` to hang (`¬ Completes`, no complete run exists). -/
theorem deepep_mem_routed_negative_controls_concrete_witness :
    let E := concreteExtWitnessParams
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23PC),
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
          (mkGarbageSendHeadState 2)) sched22 f22 ∧ Complete f22 ∧
      Run (memRoutedExtK23Launch 2 2 6)
        ((memRoutedExtK23Launch 2 2 6).initial f22.mem) sched23 f23 ∧ Complete f23 ∧
      ¬ DRF (memRoutedExtK23LaunchWith 2 2 6 Bool.true Bool.false) f22.mem ∧
      ¬ DRF (memRoutedExtK23LaunchWith 2 2 6 Bool.false Bool.true) f22.mem ∧
      (let σ_badTok : DistState :=
          { f22.mem with
            cell := Function.update f22.mem.cell (isTokenInRankAddr 0 0 0)
              (.of .bool (!E.toDispatchParams.tokenToRank ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩)) };
        Completes (memRoutedExtK23Launch 2 2 6) σ_badTok ∧
        (∀ s f, Run (memRoutedExtK23Launch 2 2 6) ((memRoutedExtK23Launch 2 2 6).initial σ_badTok) s f →
          Complete f → ¬ AfterNotifyExtDispatchWithChPrefix E f.mem)) ∧
      (let σ_badNum : DistState :=
          { f22.mem with
            cell := Function.update f22.mem.cell (numTokensPerRankAddr 0 0)
              (.of .nat (E.toDispatchParams.routeLen ⟨0, by decide⟩ ⟨0, by decide⟩ + 1)) };
        Completes (memRoutedExtK23Launch 2 2 6) σ_badNum ∧
        (∀ s f, Run (memRoutedExtK23Launch 2 2 6) ((memRoutedExtK23Launch 2 2 6).initial σ_badNum) s f →
          Complete f → ¬ AfterNotifyExtDispatchWithChPrefix E f.mem)) ∧
      (let σ_badCh : DistState :=
          { f23.mem with
            cell := Function.update f23.mem.cell (chPrefixAddr 0 0 0)
              (.of .nat (E.chEndOffset ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ + 1)) };
        (∀ s f25, Run (memRoutedExtDispatchLaunch E repairedExtVariant)
            ((memRoutedExtDispatchLaunch E repairedExtVariant).initial σ_badCh) s f25 →
          ¬ Complete f25) ∧
        ¬ Completes (memRoutedExtDispatchLaunch E repairedExtVariant) σ_badCh) := by
  intro E
  obtain ⟨s22, f22, r22, c22, -⟩ :=
    k22MultiRank_completes E.toDispatchParams 256 4 8
      (by decide) (by decide) (by decide) (by decide) (by decide) {} dl85CompilerBarrier_satisfiable
      (mkGarbageSendHeadState 2)
  have hPost22 := (k22MultiRank_implementsAll E.toDispatchParams 256 4 8
    (by decide) (by decide) (by decide) (by decide) (by decide) {} dl85CompilerBarrier_satisfiable
    {} dl85ClearOrdering_satisfiable (mkGarbageSendHeadState 2)).2 s22 f22 r22 c22
  obtain ⟨s23, f23, r23, c23, -⟩ := memRoutedExtK23_completes 2 2 6 f22.mem
  have hAfter23 := memRoutedExtK23_discharges_of_k22MultiRankPost E 256 4 8
    (by decide) (by decide) (by decide) (by decide) (by decide) (mkGarbageSendHeadState 2) rfl
    hPost22 r23 c23
  have hNegCh := neg_memRoutedExtDispatch_corruptedChPrefix_not_completes E f23.mem hAfter23
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    (E.chEndOffset ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ + 1) (by omega)
  exact ⟨s22, f22, s23, f23, r22, c22, r23, c23,
    neg_memRoutedExtK23_droppedExitAcquire_not_drf 2 2 6 (by decide) f22.mem,
    neg_memRoutedExtK23_droppedChBarrier_not_drf 2 2 6 (by decide) (by decide) f22.mem,
    neg_memRoutedExtK23_corruptedIsTokenInRank_fails_post E f22.mem
      (fun s t d => (hPost22.2.2.1 s t d).1) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
    neg_memRoutedExtK23_corruptedNumTokensPerRank_fails_post E f22.mem
      (fun s d => (hPost22.2.1 s d).1) ⟨0, by decide⟩ ⟨0, by decide⟩
      (E.toDispatchParams.routeLen ⟨0, by decide⟩ ⟨0, by decide⟩ + 1) (Nat.succ_ne_self _),
    hNegCh⟩

/-! ## 4. Axiom Footprint & Trust-Assumption Audits -/

#axiomsClean repairedExtK24_discharges_extCachedDispatchWithChPrefix
#axiomsClean deepep_mem_routed_state_chain_repaired
#axiomsClean deepep_mem_routed_state_chain_completes
#axiomsClean deepep_mem_routed_cached_state_chain_repaired
#axiomsClean deepep_mem_routed_cached_state_chain_completes
#axiomsClean deepep_mem_routed_twoRank_cached_concrete_witness
#axiomsClean deepep_mem_routed_threeRank_concrete_witness
#axiomsClean deepep_mem_routed_negative_controls_concrete_witness

/-- info: Trust assumptions used by deepep_mem_routed_state_chain_repaired:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_state_chain_repaired

/-- info: Trust assumptions used by deepep_mem_routed_state_chain_completes:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_state_chain_completes

/-- info: Trust assumptions used by deepep_mem_routed_cached_state_chain_repaired:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_cached_state_chain_repaired

/-- info: Trust assumptions used by deepep_mem_routed_cached_state_chain_completes:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_cached_state_chain_completes

/-- info: Trust assumptions used by deepep_mem_routed_twoRank_cached_concrete_witness:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_twoRank_cached_concrete_witness

/-- info: Trust assumptions used by deepep_mem_routed_threeRank_concrete_witness:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_threeRank_concrete_witness

/-- info: Trust assumptions used by deepep_mem_routed_negative_controls_concrete_witness:
  none -/
#guard_msgs in #print_trust_assumptions deepep_mem_routed_negative_controls_concrete_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMemoryRouted
