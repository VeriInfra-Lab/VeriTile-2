import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.GetDispatchLayoutContract
import bench.tilelang.deepep_v1.NotifyRepairContract
import bench.tilelang.deepep_v1.ParametricDispatchLink
import bench.tilelang.deepep_v1.ParametricDispatchSiteLink
import bench.tilelang.deepep_v1_combine.NotifyCombineContract
import bench.tilelang.deepep_v1_combine.ParametricS4Extended
import bench.tilelang.deepep_v1_combine.EndToEndK22Extended

/-! # DeepEP v1 Unbroken Multi-Channel End-to-End S4 State Chains (`#2600`)

UNSIGNED. Additive sibling module extending `EndToEndK22Extended.lean` without modifying any
existing theorem statement in `EndToEnd.lean`, `EndToEndK22Extended.lean`,
`GetDispatchLayoutContract.lean`, `NotifyRepairContract.lean`, `NotifyCombineContract.lean`,
`ParametricDispatchLink.lean`, `ParametricDispatchSiteLink.lean`, `ParametricS4Extended.lean`,
or any signed/frozen file.

## What This Module Closes (`DL-97` Gaps 1, 2a, and 3)

1. **Concurrent Multi-Rank K22 S4 Launch (§1, closes `DL-97` Gap 2a):**
   `k22MultiRankLaunch` executes all `P.numRanks` ranks' K22 (`get_dispatch_layout_main`) thread
   agents concurrently in ONE S4 `Launch K22PC` on ONE `DistState`. Via rank-disjoint projection
   onto `GetDispatchLayoutContract.k22Launch`, proves `SoundLaunch`, `DRF`, `¬ Fault`,
   `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, exact multi-rank outputs
   (`numTokensPerRankOfK22State = P.routeLen`, `routingOfK22State = P.routing`), and full
   multi-rank frame preservation under `DL85CompilerBarrier cfg` and `DL85ClearOrdering clearCfg`.
2. **Multi-Channel Repaired K23, K24, and K27 S4 Launches (§2, closes `DL-97` Gap 1):**
   - `repairedExtK23Launch`: generalizes `NotifyRepairContract.repairedK23Launch` (block `0` only;
     `bx >= 1` `channel_prefix_matrix` branch unmodelled) to arbitrary `numChannels ≥ 1`,
     discharging the Lean premise `AfterNotifyExtDispatchState E f23.mem` directly from K22's
     final S4 state `f22.mem`. Note: `extK23Next` zeroes the four rank-local control regions
     before the `per_rank_buffer` writes and barrier 1 (state-neutral reorder relative to
     `DD:22–103` and single-channel `k23Next` because no other K23 step touches those slots).
   - `repairedExtK24Launch`: generalizes `NotifyRepairContract.repairedK24Launch` to arbitrary
     `numChannels ≥ 1`, re-zeroing all channel control slots across `c : Fin numChannels` while
     preserving cached `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights`, discharging
     `AfterNotifyExtCachedDispatchState` even after a full first iteration through K27 and K28.
   - `repairedExtK27Launch`: generalizes `NotifyCombineContract.repairedK27Launch` to arbitrary
     `numChannels ≥ 1`, reading `chSendHeadAddr` written by `extendedDispatchLaunch` /
     `extendedCachedDispatchLaunch`, executing the per-channel `DC:51–69` backward scan into
     `extSendHeadAddr`, zeroing `extChannelHead`/`extChannelTail` across all channels under the
     repaired `T.barrier_blocks` rendezvous, and preserving `x`, `rank_prefix_matrix`,
     `recv_topk_idx`, `recv_topk_weights`, and CTA shared memory.
3. **Unbroken Multi-Channel Single- and Two-Iteration End-to-End S4 State Chains (§3, closes
   `DL-97` Gaps 1, 2a, and 3):**
   - `deepep_multichannel_state_chain_repaired` & `_completes`:
     `σ₀ --[k22MultiRankLaunch]--> f22.mem --[repairedExtK23Launch]--> f23.mem
      --[extendedDispatchLaunch (+ K25SiteLowered & RecvPutWarpHistoryPaired)]--> f25.mem
      --[applyLocalExpertsExt]--> σ_exp --[repairedExtK27Launch]--> f27.mem
      --[extendedCombineS4Launch]--> f28.mem`
     with ZERO free intermediate states and ZERO undischarged Lean multi-channel notify premises
     (`channel_prefix_matrix` / K23 `bx >= 1` remains unmodelled; see Residual Boundary 2).
   - `deepep_multichannel_cached_state_chain_repaired` & `_completes`:
     chains a full second cached iteration directly from `f28.mem` (after the entire first
     iteration through K27 and K28):
     `f28.mem --[repairedExtK24Launch]--> f24.mem
      --[extendedCachedDispatchLaunch (+ K26SiteLowered & RecvPutWarpHistoryPaired)]--> f26.mem
      --[applyLocalExpertsExt]--> σ_exp2 --[repairedExtK27Launch]--> f27_2.mem
      --[resetK28SharedMem (CTA shared allocation DC:230–237)]--> --[extendedCombineS4Launch]--> f28_2.mem`.
4. **Negative Controls & Zero-Binder Concrete Non-Vacuity Witnesses (§4–§5):**
   - Single-change negative controls for concurrent multi-rank K22 (`droppedRankBarrierCfg`),
     unrepaired multi-channel K23/K24/K27 barriers, and corrupted K22 `is_token_in_rank`
     breaking `AfterNotifyExtDispatchState`.
   - Zero-binder concrete witnesses at `(numRanks = 2, numChannels = 2, hidden = 2, k25Chunk = 2,
     k28Chunk = 2, numRedWarps = 2, k28Cap = 3)` (full + two-iteration cached chain) and
     `(numRanks = 3, numChannels = 2, hidden = 2)`.

## Remaining Residual Boundaries (Disclosed Honestly)
1. **Unsigned status:** Every theorem in this file is UNSIGNED.
2. **Functional routing parameter & unmodelled `channel_prefix_matrix` (`DL-97`):**
   `repairedExtK23Launch`, `extendedDispatchLaunch`/`extendedCachedDispatchLaunch`, and
   `extendedCombineS4Launch` take routing functionally (`routingOfK22State` / `E`) rather than
   emitting S4 loads from K22's `is_token_in_rank`/`num_tokens_per_rank` cells
   (`repairedExtK27Launch` DOES emit S4 loads of K25/K26's `send_head` cells). Furthermore,
   `ExtK23PC` models only block `0` of `notify_dispatch`: K23's `bx >= 1` branch computing
   `channel_prefix_matrix` from `is_token_in_rank` is not modelled, and K25/K26 take channel
   offsets functionally from `E.chStartOffset` / `E.chEndOffset` rather than emitting S4 loads of
   a K23-written `channel_prefix_matrix`.
3. **Pure expert stage, K28 CTA shared reset, & notify model shapes:** `applyLocalExpertsExt`
   updates global `x` cells purely from `evalLocalExpertsExt`, and `resetK28SharedMem` resets
   K28's CTA-shared scratchpad between iterations (`DC:230–237`). `extK23Next` zeroes rank-local
   control slots before `per_rank_buffer` writes and barrier 1 (state-neutral reorder vs
   `DD:22–103` and single-channel `k23Next`); `extK27Next` runs the backward scan in the single
   notify agent before the barrier into separate `extSendHeadAddr` cells rather than in channel
   CTAs `bx >= 1` concurrently in place on `send_head`.
4. **Composed stage boundaries:** K28 retains the narrower coordinator schedule (`DC:239–265`),
   `retireWH` substitution, `hCap`, and `hSentinel`; K22/K25/K26 retain `DL-85` and `DL-92`;
   hand-written S4 launches (`#1606`, `#2597`, `#2804`, `#1557`) and exact reals (`ℝ`). -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
  (DispatchParams canonicalCellWrites rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr
   recvSrcIdxAddr readRealCell readRealCell_real twoRankFixtureParams)
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (LayoutParams K22PC K22BarrierCfg K22ClearCfg DL85CompilerBarrier DL85ClearOrdering
   layoutCta layoutThread ctaRoster k22EmptySeg k22StartPC k22Next k22Launch
   K22LayoutPost IsK22WrittenAddr
   numTokensPerExpertAddr numTokensPerRankAddr isTokenInRankAddr shExpertAddr shRankAddr
   k22_soundLaunch k22_drf k22_noFault k22_canComplete k22_completes k22_implementsAll
   k22_correct k22_correct_for_dispatchParams
   droppedRankBarrierCfg neg_k22_droppedRankBarrier_not_drf
   dl85CompilerBarrier_satisfiable dl85ClearOrdering_satisfiable)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (NotifyVariant repairedNotifyVariant unrepairedBarrierVariant
   notifyBarrierCounter notifyAgent notifyRoster notifyAgent_injective
   notifyRoster_nodup notifyRoster_length mem_notifyRoster of_mem_notifyRoster
   notifyRank? notifyRank?_notifyAgent notifyRank?_eq_some_iff notifyCellWrites
   agent_within_self Run.trans Run.induction_snoc Run.history_prefix
   SingletonLaunch expectedTwoRoundBar rosterDiscipline_of_expectedTwoRoundBar
   arrivals_of_expectedTwoRoundBar exists_kth_bump_idx_of_noDel exists_history_idx_of_trace_mem
   barrierTraceOf barrierTraceOf_snoc_nonbar barrierTraceOf_snoc_ne barrierTraceOf_snoc_bar_eq
   trace_arrivals_eq_barrierTraceOf roundEdge_of_barrier hb_of_program_order
   hb_same_owner_of_plain_barrier dataRace_of_plain_cross_owner
   counterValue_eq_sum_arrivals sum_ge_mul_length
   repairedBarrierBlocksLower repairedBarrierBlocks_lower_eq
   perRankBufAddr perRankBufAddr_inj rankPrefixAddr_inj rankPrefixAddr_ne_perRankBufAddr
   count endOffset prefixSum prefixSum_zero prefixSum_succ endOffset_eq_prefixSum_succ
   count_dispatchParams_eq_routeLen endOffset_dispatchParams_eq_endOffset
   mkGarbageSendHeadState)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
  (ExtendedDispatchParams ExtPC ExtVariant repairedExtVariant
   SupportedRingVariantModes repairedRingVariant_supported
   chStartOff chEndOff chTailAddr chHeadAddr chRecvOffsetAddr chSendHeadAddr
   chStartOff_inj chEndOff_inj chTailAddr_inj chHeadAddr_inj chSendHeadAddr_inj
   extRecvXAddr extRecvXOfState
   extK25Schema extK26Schema extendedDispatchLaunch extendedCachedDispatchLaunch
   AfterNotifyExtDispatchState AfterNotifyExtCachedDispatchState
   ExtK25DispatchPost ExtK26CachedDispatchPost
   extendedDispatch_correct extendedDispatch_implementsAll extendedDispatch_completes
   extendedCachedDispatch_correct extendedCachedDispatch_implementsAll
   extendedCachedDispatch_completes
   concreteExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink
  (DispatchSite siteAgent K25SiteLowered K26SiteLowered RecvPutWarpHistoryPaired
   extendedDispatch_run_site_lowered extendedCachedDispatch_run_site_lowered)
open VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract
  (K27Variant repairedK27Variant unrepairedK27BarrierVariant k27Sentinel)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
  (ExtendedCombineParams ExtCombinePC
   extXAddr extSendHeadAddr extChannelHead extChannelTail extSharedTail extWarpHead
   extRecvOut extChannelSlot
   extChannelHead_inj extChannelTail_inj
   extendedCombineS4Launch extendedCombineS4LaunchWith
   ExtAfterNotifyS4 ExtRowLayoutS4 ExtStartS4 combineOfExtS4State ExtCombineS4Post
   extendedCombineS4_safe extendedCombineS4_completes extendedCombineS4_implementsAll)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
  (readIntCell readIntCell_of_int)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
  (readBoolCell readBoolCell_of_bool routingOfK22State numTokensPerRankOfK22State
   numTokensPerExpertOfK22State
   rankExpertContributionExt topkExpertEvalExt sum_rankExpertContributionExt_eq_topk_sum
   evalLocalExpertsExt evalLocalExpertsExt_eq_of_extK25 evalLocalExpertsExt_eq_of_extK26
   extCombineParamsOfDispatch extDispatch_chPos_chRouteToken_eq extDispatch_chCount_eq_chRouteLen
   witnessVecExpert2H threeRankExtWitnessParams)

/-! ## 1. Concurrent Multi-Rank K22 S4 Launch (`DL-97` Gap 2a Closure) -/

section MultiRankK22

/-- Helper constructing rank `s`'s `LayoutParams` from `DispatchParams`. -/
abbrev k22RankLayout (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads) : LayoutParams :=
  LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe

/-- UNSIGNED. **Concurrent Multi-Rank K22 S4 Launch (`get_dispatch_layout_main`, `DL:78–154`):**
executes ALL `P.numRanks` ranks' K22 thread agents concurrently in ONE S4 `Launch K22PC` on ONE
`DistState`. Every rank `r < P.numRanks` runs its own independent `k22Next` over `P.topkIdx ⟨r, _⟩`
into rank-local shared memory (`Space.shared ⟨r, [bx]⟩`) and global memory (`Space.global r`). -/
noncomputable def k22MultiRankLaunch (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) : Launch K22PC where
  program a :=
    { segment := fun _ => k22EmptySeg a
      next := fun pc _ =>
        match a with
        | .thread ⟨r, [bx]⟩ 0 tx =>
          if hr : r < P.numRanks then
            let L := k22RankLayout P ⟨r, hr⟩ threads expertsPerSM ranksPerSM
              hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
            if bx < L.numSMs ∧ tx < L.threads then
              k22Next L r cfg bx tx pc
            else .finish
          else .finish
        | _ => .finish }
  start a :=
    match a with
    | .thread ⟨r, [bx]⟩ 0 tx =>
      if hr : r < P.numRanks then
        let L := k22RankLayout P ⟨r, hr⟩ threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
        if bx < L.numSMs ∧ tx < L.threads then
          some (k22StartPC L bx tx)
        else none
      else none
    | _ => none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .phase ⟨r, [bx]⟩ 0 =>
      if hr : r < P.numRanks then
        let L := k22RankLayout P ⟨r, hr⟩ threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
        if bx < L.smBegin then some (ctaRoster L r bx) else none
      else none
    | .phase ⟨r, [bx]⟩ 1 =>
      if hr : r < P.numRanks then
        let L := k22RankLayout P ⟨r, hr⟩ threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
        if L.smBegin ≤ bx ∧ bx < L.numSMs then some (ctaRoster L r bx) else none
      else none
    | _ => none
  cells := canonicalCellWrites

/-- Multi-rank K22 written-address predicate: union across all ranks `s : Fin P.numRanks`. -/
def IsK22MultiRankWrittenAddr (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (p : Addr) : Prop :=
  ∃ s : Fin P.numRanks,
    IsK22WrittenAddr
      (k22RankLayout P s threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
      s.val p

/-- UNSIGNED. Postcondition established on `f.mem` by ANY complete concurrent multi-rank K22 run:
1. Preserves `f.mem.numRanks = σ₀.numRanks`;
2. Populates exact `num_tokens_per_rank`, `is_token_in_rank`, and `num_tokens_per_expert` on every
   rank `s : Fin P.numRanks`;
3. Establishes `routingOfK22State P f.mem = P.routing`;
4. Preserves every memory cell outside `IsK22MultiRankWrittenAddr`. -/
def K22MultiRankPost (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (σ₀ : DistState) (f : Config K22PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ s d : Fin P.numRanks,
    f.mem.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d) ∧
    numTokensPerRankOfK22State P.numRanks f.mem s d = P.routeLen s d) ∧
  (∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d) ∧
    readBoolCell (f.mem.cell (isTokenInRankAddr s.val t.val d.val)) = P.tokenToRank s t d) ∧
  (∀ (s : Fin P.numRanks) (e : Fin P.numExperts),
    f.mem.cell (numTokensPerExpertAddr s.val e.val) =
      .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
        if P.topkIdx s t j = some e then 1 else 0)) ∧
  routingOfK22State P f.mem = P.routing ∧
  (∀ p, ¬ IsK22MultiRankWrittenAddr P threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe p →
    f.mem.cell p = σ₀.cell p)

/-- Rank ownership classifier for addresses touched by K22 (`global r` or `shared ⟨r, _⟩`). -/
private def addrHasRank (r : Rank) (p : Addr) : Bool :=
  match p.space with
  | .global rk => decide (rk = r)
  | .shared c => decide (c.rank = r)
  | _ => Bool.false

/-- Rank ownership classifier for barrier counters touched by K22 (`.phase ⟨r, _⟩ _`). -/
private def counterHasRank (r : Rank) (c : Counter) : Bool :=
  match c with
  | .phase cta _ => decide (cta.rank = r)
  | _ => Bool.false

private theorem addrHasRank_unique {r₁ r₂ : Rank} {p : Addr}
    (h1 : addrHasRank r₁ p = Bool.true) (h2 : addrHasRank r₂ p = Bool.true) : r₁ = r₂ := by
  rcases p with ⟨sp, reg, off⟩
  cases sp with
  | global rk => simp [addrHasRank] at h1 h2; exact h1.symm.trans h2
  | shared c => simp [addrHasRank] at h1 h2; exact h1.symm.trans h2
  | _ => simp [addrHasRank] at h1

private theorem counterHasRank_unique {r₁ r₂ : Rank} {c : Counter}
    (h1 : counterHasRank r₁ c = Bool.true) (h2 : counterHasRank r₂ c = Bool.true) : r₁ = r₂ := by
  cases c with
  | phase cta _ => simp [counterHasRank] at h1 h2; exact h1.symm.trans h2
  | _ => simp [counterHasRank] at h1

/-- Every emission produced by `k22Next L r cfg bx tx pc` is singleton, owned by `layoutThread r bx tx`,
non-transferring, touches only addresses with `addrHasRank r = true`, and touches only counters
with `counterHasRank r = true` (which are `.phase` barrier counters). -/
private theorem k22Next_emit_rank_props (L : LayoutParams) (r : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) (pc : K22PC) {h : Emission} {t : List Emission} {k : List (Option MemCell) → K22PC}
    (hnx : k22Next L r cfg bx tx pc = .emitGroup h t k) :
    t = [] ∧
    h.actor = layoutThread r bx tx ∧
    (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ ak p m, (ak, p, m) ∈ h.event.accesses → addrHasRank r p = Bool.true) ∧
    (∀ b, h.event.bump? = some b → counterHasRank r b.counter = Bool.true ∧ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → counterHasRank r c = Bool.true ∧ c.IsBarrier) ∧
    (∀ c m, h.event.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) := by
  cases pc with
  | expStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      simp [addrHasRank, shExpertAddr, layoutCta]
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw
    · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm
  | expBarArrive =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses, Bump.accesses] at hm
    · intro b hb; simp [Event.bump?] at hb; subst hb
      exact ⟨by simp [counterHasRank, layoutCta], trivial⟩
    · intro c cmp n m hw; cases hw
    · intro c m hr hnb; simp [Event.releaseOf?] at hr; obtain ⟨rfl, -⟩ := hr; exact (hnb trivial).elim
  | expBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw; exact ⟨by simp [counterHasRank, layoutCta], trivial⟩
    · intro c m hr _; simp [Event.releaseOf?] at hr
  | expRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      simp [addrHasRank, shExpertAddr, layoutCta]
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw
    · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr
  | expGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      simp [addrHasRank, numTokensPerExpertAddr]
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw
    · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm
  | rankTokStore tokIdx col =>
    simp only [k22Next] at hnx
    by_cases hTok : tokIdx < (L.stridedTokens tx).length
    · simp only [dif_pos hTok, Next.emitGroup.injEq] at hnx
      obtain ⟨rfl, rfl, _⟩ := hnx
      refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
      · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
        simp [addrHasRank, isTokenInRankAddr]
      · intro b hb; simp [Event.bump?] at hb
      · intro c cmp n m hw; cases hw
      · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm
    · simp only [dif_neg hTok] at hnx; cases hnx
  | rankShStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      simp [addrHasRank, shRankAddr, layoutCta]
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw
    · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm
  | rankBarArrive =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses, Bump.accesses] at hm
    · intro b hb; simp [Event.bump?] at hb; subst hb
      exact ⟨by simp [counterHasRank, layoutCta], trivial⟩
    · intro c cmp n m hw; cases hw
    · intro c m hr hnb; simp [Event.releaseOf?] at hr; obtain ⟨rfl, -⟩ := hr; exact (hnb trivial).elim
  | rankBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw; exact ⟨by simp [counterHasRank, layoutCta], trivial⟩
    · intro c m hr _; simp [Event.releaseOf?] at hr
  | rankRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      simp [addrHasRank, shRankAddr, layoutCta]
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw
    · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr
  | rankGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, rfl, _⟩ := hnx
    refine ⟨rfl, rfl, (fun _ hc => by cases hc), ?_, ?_, ?_, ?_⟩
    · intro ak p m hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
      simp [addrHasRank, numTokensPerRankAddr]
    · intro b hb; simp [Event.bump?] at hb
    · intro c cmp n m hw; cases hw
    · intro c m hr _; simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm
  | done => simp [k22Next] at hnx

/-- Project a multi-rank K22 `Config` onto a single rank `r`: keeps rank `r`'s memory cells
(reverting all other addresses to `σ₀`), rank `r`'s history occurrences, and rank `r`'s PCs. -/
private def projK22Config (σ₀ : DistState) (r : Rank) (f : Config K22PC) : Config K22PC where
  mem :=
    { numRanks := σ₀.numRanks
      cell := fun p => if addrHasRank r p then f.mem.cell p else σ₀.cell p
      context := σ₀.context }
  history := f.history.filter fun o => decide (o.owner.rankOf = r)
  pending := []
  pc a := if a.rankOf = r then f.pc a else none

private theorem projK22Config_trace (σ₀ : DistState) (r : Rank) (f : Config K22PC) :
    (projK22Config σ₀ r f).trace = f.trace.filter (fun ae => decide (ae.1.rankOf = r)) := by
  unfold projK22Config Machine.trace
  dsimp only
  have hgo : ∀ hs : List Occurrence,
      (hs.filter fun o => decide (o.owner.rankOf = r)).filterMap Occurrence.event? =
      (hs.filterMap Occurrence.event?).filter (fun ae => decide (ae.1.rankOf = r)) := by
    intro hs
    induction hs with
    | nil => rfl
    | cons o os ih =>
      simp only [List.filter_cons, List.filterMap_cons]
      cases o with
      | segment a rd wr =>
        by_cases h : a.rankOf = r <;> simp [Occurrence.owner, Occurrence.event?, h] <;> exact ih
      | issued prog em =>
        by_cases h : em.actor.rankOf = r <;> simp [Occurrence.owner, Occurrence.event?, h] <;> exact ih
      | delivered a tr st =>
        by_cases h : a.rankOf = r <;> simp [Occurrence.owner, Occurrence.event?, h] <;> exact ih
  exact hgo f.history

/-- Structural invariant for any reachable `k22MultiRankLaunch` configuration. -/
private def K22MRInv (P : DispatchParams) (σ₀ : DistState) (f : Config K22PC) : Prop :=
  f.pending = [] ∧
  f.mem.numRanks = σ₀.numRanks ∧
  f.mem.context = σ₀.context ∧
  (∀ a, f.pc a ≠ none → a.rankOf < P.numRanks) ∧
  (∀ p, (∀ s : Fin P.numRanks, addrHasRank s.val p = Bool.false) → f.mem.cell p = σ₀.cell p) ∧
  (∀ a h t k, f.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ a.rankOf < P.numRanks ∧
    (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ ak p m, (ak, p, m) ∈ h.event.accesses → addrHasRank a.rankOf p = Bool.true) ∧
    (∀ b, h.event.bump? = some b → counterHasRank a.rankOf b.counter = Bool.true ∧ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → counterHasRank a.rankOf c = Bool.true ∧ c.IsBarrier) ∧
    (∀ c m, h.event.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain)) ∧
  (∀ o ∈ f.history,
    o.owner.rankOf < P.numRanks ∧
    o.program? = some o.owner ∧
    (∀ a tr st, o ≠ .delivered a tr st) ∧
    (∀ a tr, o.event? ≠ some (a, .initiate tr)) ∧
    (∀ p ak m, o.access p ak m → addrHasRank o.owner.rankOf p = Bool.true) ∧
    (∀ a e, o.event? = some (a, e) →
      (∀ b, e.bump? = some b → counterHasRank o.owner.rankOf b.counter = Bool.true ∧ b.counter.IsBarrier) ∧
      (∀ c cmp n m, e = .wait c cmp n m → counterHasRank o.owner.rankOf c = Bool.true ∧ c.IsBarrier) ∧
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain)))

private theorem k22MultiRank_program_emit (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (a : Agent) (pc : K22PC) (σ : DistState)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → K22PC}
    (hnx : ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).program a).next pc σ =
      .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ a.rankOf < P.numRanks ∧
    (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ ak p m, (ak, p, m) ∈ h.event.accesses → addrHasRank a.rankOf p = Bool.true) ∧
    (∀ b, h.event.bump? = some b → counterHasRank a.rankOf b.counter = Bool.true ∧ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → counterHasRank a.rankOf c = Bool.true ∧ c.IsBarrier) ∧
    (∀ c m, h.event.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) := by
  dsimp only [k22MultiRankLaunch] at hnx
  cases a with
  | rank _ | cta _ | group _ _ => simp at hnx
  | thread c g tx =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp at hnx
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at hnx
      | nil =>
        cases g with
        | succ _ => simp at hnx
        | zero =>
          dsimp only at hnx
          by_cases hr : r < P.numRanks
          · simp only [hr, ↓reduceDIte] at hnx
            split at hnx
            · obtain ⟨ht, hact, hni, hacc, hbmp, hwt, hrel⟩ :=
                k22Next_emit_rank_props (k22RankLayout P ⟨r, hr⟩ threads expertsPerSM ranksPerSM hThreads
                  hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) r cfg bx tx pc hnx
              exact ⟨ht, hact, hr, hni, hacc, hbmp, hwt, hrel⟩
            · cases hnx
          · simp only [hr, ↓reduceDIte] at hnx; cases hnx

private theorem k22MultiRank_inv_of_run (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (σ₀ : DistState) {sched : Schedule} {f : Config K22PC}
    (run : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f) :
    K22MRInv P σ₀ f := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  refine Run.induction_snoc (K22MRInv P σ₀) ?_ ?_ run
  · refine ⟨rfl, rfl, rfl, ?_, fun _ _ => rfl, ?_, fun _ ho => by simp [Launch.initial] at ho⟩
    · intro a ha
      simp only [Launch.initial, k22MultiRankLaunch] at ha
      cases a with
      | thread c g tx =>
        rcases c with ⟨r, pid⟩
        cases pid with
        | nil => simp at ha
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp at ha
          | nil =>
            cases g with
            | succ _ => simp at ha
            | zero =>
              dsimp only at ha
              by_cases hr : r < P.numRanks
              · exact hr
              · simp [hr] at ha
      | _ => simp at ha
    · intro a h t k hp
      simp only [Launch.initial] at hp
      cases hs : l.start a with
      | none => simp at hp
      | some pc0 => simp at hp
  · intro cs s u ch _ ⟨hp, hnr, hctx, hdom, hframe, hwait, hhist⟩ mv
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = k22EmptySeg a := by rw [hcode]; rfl
      subst hseg; simp [k22EmptySeg] at hsucc; subst hsucc
      have haLt : a.rankOf < P.numRanks := hdom a (by rw [atPC]; simp)
      refine ⟨hp, hnr, hctx, ?_, hframe, ?_, ?_⟩
      · intro b hb
        by_cases hba : b = a
        · subst hba; exact haLt
        · exact hdom b (by simpa [Function.update_of_ne hba] using hb)
      · intro b h' t' k' hpc
        by_cases hba : b = a
        · subst hba
          simp only [Function.update_self] at hpc
          change (((l.program b).next pc s.mem).cursor) = some (.waiting h' t' k') at hpc
          cases hnx : (l.program b).next pc s.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact k22MultiRank_program_emit P threads expertsPerSM ranksPerSM hThreads
              hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg b pc s.mem hnx
        · simp only [Function.update_of_ne hba] at hpc
          exact hwait b h' t' k' hpc
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hhist o ho
        · refine ⟨haLt, rfl, (fun _ _ _ h => by cases h), (fun _ _ h => by simp [Occurrence.event?] at h),
            (fun p ak m h => by cases ak <;> cases m <;> simp [Occurrence.access, k22EmptySeg] at h),
            (fun _ _ h => by simp [Occurrence.event?] at h)⟩
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨rfl, hact, haLt, hni, hacc, hbmp, hwt, hrel⟩ := hwait a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hmem_props : pend = [] ∧ mem.numRanks = s.mem.numRanks ∧ mem.context = s.mem.context ∧
            (∀ p, (∀ rk : Fin P.numRanks, addrHasRank rk.val p = Bool.false) → mem.cell p = s.mem.cell p) := by
          cases hfire with
          | load => exact ⟨hp, rfl, rfl, fun _ _ => rfl⟩
          | store _ p m v =>
            refine ⟨hp, rfl, rfl, fun q hq => ?_⟩
            have hpRank : addrHasRank a.rankOf p = Bool.true := hacc .store p m (by simp [Event.accesses])
            have hne : q ≠ p := fun h => by
              subst h; have := hq ⟨a.rankOf, haLt⟩; rw [hpRank] at this; cases this
            exact DistState.cell_putCell_ne s.mem hne v
          | update _ p m _ =>
            have hpRank : addrHasRank a.rankOf p = Bool.true := hacc .update p m (by simp [Event.accesses])
            refine ⟨hp, rfl, rfl, fun q hq => ?_⟩
            have hne : q ≠ p := fun h => by
              subst h; have := hq ⟨a.rankOf, haLt⟩; rw [hpRank] at this; cases this
            exact DistState.cell_putCell_ne s.mem hne _
          | fence => exact ⟨hp, rfl, rfl, fun _ _ => rfl⟩
          | wait => exact ⟨hp, rfl, rfl, fun _ _ => rfl⟩
          | bump _ b _ _ =>
            have hbBar := (hbmp b rfl).2
            cases b with
            | mk bc _ _ _ =>
              cases bc with
              | word _ => simp [Counter.IsBarrier] at hbBar
              | phase _ _ | rendezvous _ | delivered _ => exact ⟨hp, rfl, rfl, fun _ _ => rfl⟩
          | discardAdd _ p _ _ _ =>
            have hbBar := (hbmp _ rfl).2; simp [Counter.IsBarrier] at hbBar
          | initiate _ tr _ => exact absurd rfl (hni tr)
        refine ⟨hmem_props.1, hmem_props.2.1.trans hnr, hmem_props.2.2.1.trans hctx, ?_,
          fun p hp0 => (hmem_props.2.2.2 p hp0).trans (hframe p hp0), ?_, ?_⟩
        · intro b hb
          by_cases hba : b = a
          · subst hba; exact haLt
          · exact hdom b (by simpa [Function.update_of_ne hba] using hb)
        · intro b h0 t0 k0 hpc
          by_cases hba : b = a
          · subst hba; simp at hpc
          · simp only [Function.update_of_ne hba] at hpc
            exact hwait b h0 t0 k0 hpc
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho
          · refine ⟨by simp [Occurrence.owner, hact, haLt],
              by simp [Occurrence.program?, Occurrence.owner, hact],
              (fun _ _ _ h => by cases h),
              (fun a' tr hev => by simp [Occurrence.event?] at hev; exact hni tr hev.2),
              (fun p ak m h => by
                simp only [Occurrence.owner, hact]
                exact hacc ak p m h),
              (fun a' e hev => by
                simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
                obtain ⟨rfl, rfl⟩ := hev
                simp only [Occurrence.owner, hact]
                exact ⟨hbmp, hwt, hrel⟩)⟩
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

private theorem counterValue_filter_rank {init : Counter → Nat} {r : Rank} {c : Counter}
    (hc : counterHasRank r c = Bool.true) {tr : Trace}
    (htr : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → counterHasRank x.1.rankOf b.counter = Bool.true) :
    Counter.value init (tr.filter fun ae => decide (ae.1.rankOf = r)) c =
      Counter.value init tr c := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value]
  | append_singleton tr x ih =>
    have ih' := ih (fun y hy => htr y (by simp [hy]))
    rw [List.filter_append, List.filter_cons, List.filter_nil]
    have hstep_full : Counter.value init (tr ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
          else Counter.value init tr c
        | none => Counter.value init tr c := by
      unfold Counter.value; rw [List.foldl_append]; rfl
    by_cases hxr : x.1.rankOf = r
    · simp only [hxr, decide_true, ↓reduceIte]
      have hstep_filt : Counter.value init (tr.filter (fun ae => decide (ae.1.rankOf = r)) ++ [x]) c =
          match x.2.bump? with
          | some b => if b.counter = c then b.op.apply (Counter.value init (tr.filter (fun ae => decide (ae.1.rankOf = r))) c) b.amount
            else Counter.value init (tr.filter (fun ae => decide (ae.1.rankOf = r))) c
          | none => Counter.value init (tr.filter (fun ae => decide (ae.1.rankOf = r))) c := by
        unfold Counter.value; rw [List.foldl_append]; rfl
      rw [hstep_filt, hstep_full, ih']
    · simp only [hxr, decide_false, Bool.false_eq_true, ↓reduceIte, List.append_nil, hstep_full, ih']
      cases hb : x.2.bump? with
      | none => rfl
      | some b =>
        have hne : b.counter ≠ c := fun heq => by
          have h1 := htr x (by simp) b hb
          rw [heq] at h1
          exact hxr (counterHasRank_unique h1 hc)
        simp [hne]

private theorem k22MultiRank_program_eq_rank (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (s : Fin P.numRanks) {a : Agent} (ha : a.rankOf = s.val) :
    (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).program a =
    (k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg).program a := by
  cases a with
  | rank _ | cta _ | group _ _ =>
    simp [k22MultiRankLaunch, k22Launch]
  | thread c g tx =>
    rcases c with ⟨r, pid⟩
    simp only [Agent.rankOf] at ha
    subst ha
    cases pid with
    | nil => simp [k22MultiRankLaunch, k22Launch]
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp [k22MultiRankLaunch, k22Launch]
      | nil =>
        cases g with
        | succ _ => simp [k22MultiRankLaunch, k22Launch]
        | zero =>
          simp [k22MultiRankLaunch, k22Launch, s.isLt]

private theorem k22MultiRank_proj_initial (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (σ₀ : DistState) (s : Fin P.numRanks) :
    projK22Config σ₀ s.val ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) =
    (k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg).initial σ₀ := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  let ls := k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg
  change projK22Config σ₀ s.val (l.initial σ₀) = ls.initial σ₀
  cases hσ : σ₀ with
  | mk nr cl ctx =>
    have hmem : (projK22Config ⟨nr, cl, ctx⟩ s.val (l.initial ⟨nr, cl, ctx⟩)).mem = ⟨nr, cl, ctx⟩ := by
      simp [projK22Config, Launch.initial]
    have hpc : (projK22Config ⟨nr, cl, ctx⟩ s.val (l.initial ⟨nr, cl, ctx⟩)).pc = (ls.initial ⟨nr, cl, ctx⟩).pc := by
      funext a
      simp only [projK22Config, Launch.initial, l, ls, k22MultiRankLaunch, k22Launch]
      cases a with
      | rank _ | cta _ | group _ _ => simp
      | thread c g tx =>
        rcases c with ⟨r, pid⟩
        cases pid with
        | nil => simp
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp
          | nil =>
            cases g with
            | succ _ => simp
            | zero =>
              by_cases hr : r = s.val
              · subst hr; simp [Agent.rankOf, s.isLt]
              · simp [Agent.rankOf, hr]
    unfold projK22Config Launch.initial
    refine Config.mk.injEq .. |>.mpr ⟨Machine.mk.injEq .. |>.mpr ⟨?_, rfl, rfl⟩, hpc⟩
    exact hmem

/-- **Core Rank-Projection Theorem for `k22MultiRankLaunch`:**
any reachable run of `k22MultiRankLaunch` projects onto a valid `Run` of rank `s`'s single-rank
`k22Launch` on `projK22Config σ₀ s.val f`. -/
private theorem k22MultiRank_proj_run (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (σ₀ : DistState) (s : Fin P.numRanks)
    {sched : Schedule} {f : Config K22PC}
    (run : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f) :
    ∃ sched_s,
      Run (k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg)
        ((k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg).initial σ₀)
        sched_s (projK22Config σ₀ s.val f) := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  let ls := k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg
  refine Run.induction_snoc (fun c => ∃ sched_s, Run ls (ls.initial σ₀) sched_s (projK22Config σ₀ s.val c)) ?_ ?_ run
  · exact ⟨[], by rw [k22MultiRank_proj_initial]; exact .nil _⟩
  · intro cs c u ch r_c ⟨sched_s, ih⟩ mv
    have hinv := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ r_c
    obtain ⟨hp, -, -, -, -, hwait, hhist⟩ := hinv
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = k22EmptySeg a := by rw [hcode]; rfl
      subst hseg; simp [k22EmptySeg] at hsucc; subst hsucc
      by_cases har : a.rankOf = s.val
      · have hprog := k22MultiRank_program_eq_rank P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg s har
        let cp := projK22Config σ₀ s.val c
        have hstep : step ls cp (.agent a)
            (projK22Config σ₀ s.val { c with
              history := c.history ++ [Occurrence.segment a ((k22EmptySeg a).reads c.mem) ((k22EmptySeg a).writes c.mem)],
              pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) }) := by
          have hat_p : cp.pc a = some (.ready pc) := by
            simp [cp, projK22Config, har, atPC]
          have hmv := step.segment (l := ls) hat_p rfl rfl (fun p h => by cases h with | inl h => exact h.elim | inr h => exact h.elim) rfl
          have heq_cfg :
              ({ cp with
                history := cp.history ++ [Occurrence.segment a ∅ ∅],
                pc := Function.update cp.pc a (((ls.program a).next pc cp.mem).cursor) } : Config K22PC) =
              projK22Config σ₀ s.val { c with
                history := c.history ++ [Occurrence.segment a ∅ ∅],
                pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) } := by
            have hnext : (ls.program a).next pc cp.mem = (l.program a).next pc c.mem := by
              rw [← hprog]
              rfl
            have hpc_eq : Function.update cp.pc a (((ls.program a).next pc cp.mem).cursor) =
                (projK22Config σ₀ s.val { c with
                  history := c.history ++ [Occurrence.segment a ∅ ∅],
                  pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) }).pc := by
              funext b
              by_cases hba : b = a
              · subst hba
                simp only [Function.update_self, projK22Config, har, ↓reduceIte]
                rw [hnext]
              · simp [cp, projK22Config, Function.update_of_ne hba]
            have hhist_eq : cp.history ++ [Occurrence.segment a ∅ ∅] =
                (projK22Config σ₀ s.val { c with
                  history := c.history ++ [Occurrence.segment a ∅ ∅],
                  pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) }).history := by
              simp [cp, projK22Config, List.filter_append, Occurrence.owner, har]
            exact Config.mk.injEq .. |>.mpr ⟨Machine.mk.injEq .. |>.mpr ⟨rfl, hhist_eq, rfl⟩, hpc_eq⟩
          exact heq_cfg ▸ hmv
        exact ⟨sched_s ++ [.agent a], Run.trans ih (.cons hstep (.nil _))⟩
      · have heq : projK22Config σ₀ s.val { c with
            history := c.history ++ [Occurrence.segment a ((k22EmptySeg a).reads c.mem) ((k22EmptySeg a).writes c.mem)],
            pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) } =
            projK22Config σ₀ s.val c := by
          have hpc_eq : (fun b => if b.rankOf = s.val then Function.update c.pc a (((l.program a).next pc c.mem).cursor) b else none) =
              (fun b => if b.rankOf = s.val then c.pc b else none) := by
            funext b
            by_cases hba : b = a
            · subst hba; simp [har]
            · simp [Function.update_of_ne hba]
          simp [projK22Config, List.filter_append, Occurrence.owner, har, hpc_eq]
        rw [heq]; exact ⟨sched_s, ih⟩
    | @fire a h' t' k' final vals atPC hown hevs =>
      obtain ⟨rfl, hact, haLt, hni, hacc, hbmp, hwt, hrel⟩ := hwait a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend v _ _ _ hacc_ev hnf hnpf hfire hrest =>
        cases hrest
        by_cases har : a.rankOf = s.val
        · -- Rank `s` fired an emission: replay the exact singleton fire in `ls`!
          have hat_p : (projK22Config σ₀ s.val c).pc a = some (.waiting h' [] k') := by
            simp [projK22Config, har, atPC]
          have htr_rank : ∀ x ∈ c.trace, ∀ b, x.2.bump? = some b →
              counterHasRank x.1.rankOf b.counter = Bool.true := by
            intro x hx b hb
            obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hx
            have hown_eq : o.owner = x.1 := by
              cases o with
              | segment => simp [Occurrence.event?] at heo
              | issued _ em =>
                simp only [Occurrence.event?, Option.some.injEq] at heo
                exact congrArg Prod.fst heo
              | delivered _ _ _ => exact absurd rfl ((hhist _ ho).2.2.1 _ _ _)
            rw [← hown_eq]
            exact ((hhist o ho).2.2.2.2.2 x.1 x.2 heo).1 b hb |>.1
          let u_cfg : Config K22PC :=
            { mem := mem, history := c.history ++ [.issued a h'],
              pending := pend, pc := Function.update c.pc a (some (.ready (k' [v]))) }
          have hfire_p : ∃ v', v' = v ∧
              Fire ls (projK22Config σ₀ s.val c).toMachine h'
                (projK22Config σ₀ s.val u_cfg).mem [] v' := by
            cases hfire with
            | load _ p m =>
              have hpR : addrHasRank s.val p = Bool.true := har ▸ hacc .load p m (by simp [Event.accesses])
              refine ⟨some ((projK22Config σ₀ s.val c).mem.cell p), ?_, Fire.load _ p m⟩
              simp [projK22Config, hpR]
            | store _ p m val =>
              have hpR : addrHasRank s.val p = Bool.true := har ▸ hacc .store p m (by simp [Event.accesses])
              have hput : ls.cells.put (projK22Config σ₀ s.val c).mem p val =
                  (projK22Config σ₀ s.val u_cfg).mem := by
                change DistState.putCell (projK22Config σ₀ s.val c).mem p val = _
                dsimp only [u_cfg, projK22Config, l, k22MultiRankLaunch, canonicalCellWrites, DistState.putCell]
                congr 1; funext q
                by_cases hqp : q = p
                · subst hqp; simp [hpR]
                · simp [hqp]
              refine ⟨none, rfl, ?_⟩
              rw [← hput]; exact Fire.store _ p m val
            | update _ p m fup =>
              have hpR : addrHasRank s.val p = Bool.true := har ▸ hacc .update p m (by simp [Event.accesses])
              have hput : ls.cells.put (projK22Config σ₀ s.val c).mem p (fup ((projK22Config σ₀ s.val c).mem.cell p)) =
                  (projK22Config σ₀ s.val u_cfg).mem := by
                change DistState.putCell (projK22Config σ₀ s.val c).mem p _ = _
                dsimp only [u_cfg, projK22Config, l, k22MultiRankLaunch, canonicalCellWrites, DistState.putCell]
                congr 1; funext q
                by_cases hqp : q = p
                · subst hqp; simp [hpR]
                · simp [hqp]
              refine ⟨some ((projK22Config σ₀ s.val c).mem.cell p), by simp [projK22Config, hpR], ?_⟩
              rw [← hput]; exact Fire.update _ p m fup
            | fence _ m => exact ⟨none, rfl, Fire.fence _ m⟩
            | wait _ bc cmp n m old hread henab =>
              obtain ⟨hcR, hcBar⟩ := hwt bc cmp n m rfl
              rw [har] at hcR
              cases bc with
              | word _ => simp [Counter.IsBarrier] at hcBar
              | phase cta idx =>
                have hcnt : (projK22Config σ₀ s.val c).toMachine.count? ls.initialCount (.phase cta idx) = some old := by
                  simp only [Machine.count?, Option.some.injEq] at hread ⊢
                  rw [← hread, projK22Config_trace]
                  exact counterValue_filter_rank hcR htr_rank
                exact ⟨none, rfl, Fire.wait _ (.phase cta idx) cmp n m old hcnt henab⟩
              | rendezvous _ | delivered _ => simp [counterHasRank] at hcR
            | bump _ b old hread =>
              obtain ⟨hcR, hcBar⟩ := hbmp b rfl
              rw [har] at hcR
              cases b with
              | mk bc bop bamt bm =>
                cases bc with
                | word _ => simp [Counter.IsBarrier] at hcBar
                | phase cta idx =>
                  have hcnt : bop = .add →
                      (projK22Config σ₀ s.val c).toMachine.count? ls.initialCount (.phase cta idx) = some old := by
                    intro hop
                    have hr := hread hop
                    simp only [Machine.count?, Option.some.injEq] at hr ⊢
                    rw [← hr, projK22Config_trace]
                    exact counterValue_filter_rank hcR htr_rank
                  exact ⟨if bop = .add then none else none, by cases bop <;> rfl,
                    Fire.bump _ ⟨.phase cta idx, bop, bamt, bm⟩ old hcnt⟩
                | rendezvous _ | delivered _ => simp [counterHasRank] at hcR
            | discardAdd _ p _ _ _ =>
              have := (hbmp _ rfl).2; simp [Counter.IsBarrier] at this
            | initiate _ tr _ => exact absurd rfl (hni tr)
          obtain ⟨v', hv', hfp⟩ := hfire_p
          have hnoInf : ∀ p, ¬ InFlight (projK22Config σ₀ s.val c).trace p := by
            rintro p ⟨tr, hpos, -⟩
            have h0 : (projK22Config σ₀ s.val c).trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
              rw [List.countP_eq_zero]
              intro x hx heq
              rw [projK22Config_trace] at hx
              have hx' := (List.mem_filter.mp hx).1
              obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hx'
              simp only [decide_eq_true_eq] at heq
              exact (hhist o ho).2.2.2.1 x.1 tr (by rw [heo, ← heq])
            unfold Transfer.pending at hpos; rw [h0] at hpos; omega
          have hnoPF : ¬ PendingFence (projK22Config σ₀ s.val c).toMachine h' := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [projK22Config] at ho
          have hfg : FireGroup ls a (projK22Config σ₀ s.val c).toMachine [h']
              { mem := (projK22Config σ₀ s.val u_cfg).mem
                history := (projK22Config σ₀ s.val c).history ++ [.issued a h']
                pending := [] } [v'] :=
            FireGroup.cons hacc_ev (fun _ p _ _ => hnoInf p) hnoPF hfp (FireGroup.nil _)
          have hstep := step.fire hat_p hown hfg
          have heq_u :
              ({ mem := (projK22Config σ₀ s.val u_cfg).mem
                 history := (projK22Config σ₀ s.val c).history ++ [.issued a h']
                 pending := []
                 pc := Function.update (projK22Config σ₀ s.val c).pc a (some (.ready (k' [v']))) } : Config K22PC) =
              projK22Config σ₀ s.val u_cfg := by
            rw [hv']
            have hpc_eq : Function.update (projK22Config σ₀ s.val c).pc a (some (.ready (k' [v]))) =
                (projK22Config σ₀ s.val u_cfg).pc := by
              funext b
              by_cases hba : b = a
              · subst hba; simp [u_cfg, projK22Config, har]
              · simp [u_cfg, projK22Config, Function.update_of_ne hba]
            have hhist_eq : (projK22Config σ₀ s.val c).history ++ [.issued a h'] =
                (projK22Config σ₀ s.val u_cfg).history := by
              simp [u_cfg, projK22Config, List.filter_append, Occurrence.owner, hact, har]
            exact Config.mk.injEq .. |>.mpr ⟨Machine.mk.injEq .. |>.mpr ⟨rfl, hhist_eq, rfl⟩, hpc_eq⟩
          rw [heq_u] at hstep
          exact ⟨sched_s ++ [.agent a], Run.trans ih (.cons hstep (.nil _))⟩
        · -- Another rank `a.rankOf ≠ s.val` fired: `projK22Config σ₀ s.val` is UNCHANGED!
          have hmem_eq : ∀ q, addrHasRank s.val q = Bool.true → mem.cell q = c.mem.cell q := by
            intro q hq
            cases hfire with
            | load => rfl
            | store _ p m val =>
              have hpR : addrHasRank a.rankOf p = Bool.true := hacc .store p m (by simp [Event.accesses])
              have hne : q ≠ p := fun h => by subst h; exact har (addrHasRank_unique hpR hq)
              exact DistState.cell_putCell_ne c.mem hne val
            | update _ p m fup =>
              have hpR : addrHasRank a.rankOf p = Bool.true := hacc .update p m (by simp [Event.accesses])
              have hne : q ≠ p := fun h => by subst h; exact har (addrHasRank_unique hpR hq)
              exact DistState.cell_putCell_ne c.mem hne _
            | fence | wait => rfl
            | bump _ b _ _ =>
              have hbBar := (hbmp b rfl).2
              cases b with | mk bc _ _ _ => cases bc with
              | word _ => simp [Counter.IsBarrier] at hbBar
              | phase _ _ | rendezvous _ | delivered _ => rfl
            | discardAdd => have := (hbmp _ rfl).2; simp [Counter.IsBarrier] at this
            | initiate _ tr _ => exact absurd rfl (hni tr)
          have heq : projK22Config σ₀ s.val
              ({ mem := mem
                 history := c.history ++ [.issued a h']
                 pending := pend
                 pc := Function.update c.pc a (some (.ready (k' [v]))) } : Config K22PC) =
              projK22Config σ₀ s.val c := by
            have hcell : (fun q => if addrHasRank s.val q then mem.cell q else σ₀.cell q) =
                (fun q => if addrHasRank s.val q then c.mem.cell q else σ₀.cell q) := by
              funext q
              by_cases hq : addrHasRank s.val q = Bool.true
              · simp [hq, hmem_eq q hq]
              · simp [hq]
            have hpc : (fun b => if b.rankOf = s.val then Function.update c.pc a (some (.ready (k' [v]))) b else none) =
                (fun b => if b.rankOf = s.val then c.pc b else none) := by
              funext b
              by_cases hba : b = a
              · subst hba; simp [har]
              · simp [Function.update_of_ne hba]
            simp only [projK22Config, hcell, hpc, List.filter_append, List.filter_cons, List.filter_nil,
              Occurrence.owner, hact, har, decide_false, Bool.false_eq_true, ↓reduceIte, List.append_nil]
          rw [heq]; exact ⟨sched_s, ih⟩
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

/-- **Embedding Theorem:** any suffix `Run` of rank `s`'s single-rank `k22Launch` starting from
`projK22Config σ₀ s.val f` replays verbatim inside `k22MultiRankLaunch` from `f`, leaving every
other rank `s' ≠ s` completely unchanged! -/
private theorem k22Single_embed_run (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (σ₀ : DistState) (s : Fin P.numRanks)
    {sched₀ : Schedule} {f₀ : Config K22PC}
    (r₀ : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched₀ f₀)
    {cs_s : Schedule} {g_s : Config K22PC}
    (r_s : Run (k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg)
      (projK22Config σ₀ s.val f₀) cs_s g_s) :
    ∃ g : Config K22PC,
      Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) f₀ cs_s g ∧
      projK22Config σ₀ s.val g = g_s ∧
      (∀ a, a.rankOf ≠ s.val → g.pc a = f₀.pc a) ∧
      (f₀.history = [] → g.history = g_s.history) := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  let ls := k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg
  have hgo : ∀ {u_s : Config K22PC} {cs : Schedule} {g_s' : Config K22PC},
      Run ls u_s cs g_s' →
      ∀ {sched_f : Schedule} {f : Config K22PC},
        Run l (l.initial σ₀) sched_f f →
        projK22Config σ₀ s.val f = u_s →
        ∃ g : Config K22PC,
          Run l f cs g ∧
          projK22Config σ₀ s.val g = g_s' ∧
          (∀ a, a.rankOf ≠ s.val → g.pc a = f.pc a) ∧
          (f.history = u_s.history → g.history = g_s'.history) := by
    intro u_s cs g_s' hrs
    induction hrs with
    | nil _ =>
      intro _ f _ hproj
      exact ⟨f, .nil f, hproj, fun _ _ => rfl, id⟩
    | @cons u₁ u₂ u₃ ch cs' mv rest ih =>
      intro sched_f f rf hproj
      have hinv := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ rf
      obtain ⟨hp, -, -, -, -, hwait, hhist⟩ := hinv
      cases mv with
      | @segment a pc seg mem atPC hcode _ _ hsucc =>
        have hseg : seg = k22EmptySeg a := by rw [hcode]; rfl
        subst hseg; simp [k22EmptySeg] at hsucc; subst hsucc
        have hat_p : (projK22Config σ₀ s.val f).pc a = some (.ready pc) := by rw [hproj]; exact atPC
        have har : a.rankOf = s.val := by
          simp only [projK22Config] at hat_p
          split at hat_p
          · assumption
          · cases hat_p
        have hat_f : f.pc a = some (.ready pc) := by simpa [projK22Config, har] using hat_p
        have hprog := k22MultiRank_program_eq_rank P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg s har
        let f' : Config K22PC :=
          { f with
            history := f.history ++ [Occurrence.segment a ∅ ∅],
            pc := Function.update f.pc a (((l.program a).next pc f.mem).cursor) }
        have hmv_f : step l f (.agent a) f' :=
          step.segment hat_f rfl rfl (fun _ h => by cases h with | inl h => exact h.elim | inr h => exact h.elim) rfl
        have hproj' : projK22Config σ₀ s.val f' =
            { u₁ with
              history := u₁.history ++ [Occurrence.segment a ((k22EmptySeg a).reads u₁.mem) ((k22EmptySeg a).writes u₁.mem)],
              pc := Function.update u₁.pc a (((ls.program a).next pc u₁.mem).cursor) } := by
          rw [← hproj]
          have hnext : (l.program a).next pc f.mem = (ls.program a).next pc (projK22Config σ₀ s.val f).mem := by
            rw [hprog]; rfl
          have hpc_eq : (projK22Config σ₀ s.val f').pc =
              Function.update (projK22Config σ₀ s.val f).pc a (((ls.program a).next pc (projK22Config σ₀ s.val f).mem).cursor) := by
            funext b
            by_cases hba : b = a
            · subst hba
              simp [f', projK22Config, har, hnext]
            · simp [f', projK22Config, Function.update_of_ne hba]
          have hhist_eq : (projK22Config σ₀ s.val f').history =
              (projK22Config σ₀ s.val f).history ++ [Occurrence.segment a ((k22EmptySeg a).reads (projK22Config σ₀ s.val f).mem) ((k22EmptySeg a).writes (projK22Config σ₀ s.val f).mem)] := by
            simp [f', projK22Config, List.filter_append, Occurrence.owner, har, k22EmptySeg]
          exact Config.mk.injEq .. |>.mpr ⟨Machine.mk.injEq .. |>.mpr ⟨rfl, hhist_eq, rfl⟩, hpc_eq⟩
        obtain ⟨g, hrg, hpg, hothg, hhistg⟩ := ih (Run.trans rf (.cons hmv_f (.nil f'))) hproj'
        refine ⟨g, .cons hmv_f hrg, hpg, fun b hne => ?_, fun hfeq => ?_⟩
        · have hba : b ≠ a := fun e => hne (e.symm ▸ har)
          exact (hothg b hne).trans (by simp [f', Function.update_of_ne hba])
        · exact hhistg (by simp [f', hfeq, k22EmptySeg])
      | @fire a h' t' k' final vals atPC hown hevs =>
        have hat_p : (projK22Config σ₀ s.val f).pc a = some (.waiting h' t' k') := by rw [hproj]; exact atPC
        have har : a.rankOf = s.val := by
          simp only [projK22Config] at hat_p
          split at hat_p
          · assumption
          · cases hat_p
        have hat_f : f.pc a = some (.waiting h' t' k') := by simpa [projK22Config, har] using hat_p
        obtain ⟨rfl, hact, haLt, hni, hacc, hbmp, hwt, hrel⟩ := hwait a h' t' k' hat_f
        cases hevs with
        | @cons _ _ mem_s pend_s v_s _ _ _ hacc_ev _ _ hfire_s hrest_s =>
          cases hrest_s
          have htr_rank : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b →
              counterHasRank x.1.rankOf b.counter = Bool.true := by
            intro x hx b hb
            obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hx
            have hown_eq : o.owner = x.1 := by
              cases o with
              | segment => simp [Occurrence.event?] at heo
              | issued _ em =>
                simp only [Occurrence.event?, Option.some.injEq] at heo
                exact congrArg Prod.fst heo
              | delivered _ _ _ => exact absurd rfl ((hhist _ ho).2.2.1 _ _ _)
            rw [← hown_eq]
            exact ((hhist o ho).2.2.2.2.2 x.1 x.2 heo).1 b hb |>.1
          have hstep_fire : ∃ mem_f v_f, v_f = v_s ∧
              Fire l f.toMachine h' mem_f f.pending v_f ∧
              (projK22Config σ₀ s.val
                ({ mem := mem_f
                   history := f.history ++ [.issued a h']
                   pending := []
                   pc := Function.update f.pc a (some (.ready (k' [v_f]))) } : Config K22PC)).mem = mem_s := by
            cases hfire_s with
            | load _ p m =>
              have hpR : addrHasRank s.val p = Bool.true := har ▸ hacc .load p m (by simp [Event.accesses])
              refine ⟨f.mem, some (f.mem.cell p), ?_, Fire.load _ p m, ?_⟩
              · rw [← hproj]; simp [projK22Config, hpR]
              · rw [← hproj]; rfl
            | store _ p m val =>
              have hpR : addrHasRank s.val p = Bool.true := har ▸ hacc .store p m (by simp [Event.accesses])
              refine ⟨l.cells.put f.mem p val, none, rfl, Fire.store _ p m val, ?_⟩
              rw [← hproj]
              change _ = DistState.putCell (projK22Config σ₀ s.val f).mem p val
              dsimp only [projK22Config, l, k22MultiRankLaunch, canonicalCellWrites, DistState.putCell]
              congr 1; funext q
              by_cases hqp : q = p
              · subst hqp; simp [hpR]
              · simp [hqp]
            | update _ p m fup =>
              have hpR : addrHasRank s.val p = Bool.true := har ▸ hacc .update p m (by simp [Event.accesses])
              refine ⟨l.cells.put f.mem p (fup (f.mem.cell p)), some (f.mem.cell p), ?_, Fire.update _ p m fup, ?_⟩
              · rw [← hproj]; simp [projK22Config, hpR]
              · rw [← hproj]
                change _ = DistState.putCell (projK22Config σ₀ s.val f).mem p _
                dsimp only [projK22Config, l, k22MultiRankLaunch, canonicalCellWrites, DistState.putCell]
                congr 1; funext q
                by_cases hqp : q = p
                · subst hqp; simp [hpR]
                · simp [hqp]
            | fence _ m => exact ⟨f.mem, none, rfl, Fire.fence _ m, by rw [← hproj]; rfl⟩
            | wait _ bc cmp n m old hread henab =>
              obtain ⟨hcR, hcBar⟩ := hwt bc cmp n m rfl
              rw [har] at hcR
              cases bc with
              | word _ => simp [Counter.IsBarrier] at hcBar
              | phase cta idx =>
                have hcnt : f.toMachine.count? l.initialCount (.phase cta idx) = some old := by
                  rw [← hproj] at hread
                  simp only [Machine.count?, Option.some.injEq] at hread ⊢
                  rw [← hread, projK22Config_trace]
                  exact (counterValue_filter_rank hcR htr_rank).symm
                exact ⟨f.mem, none, rfl, Fire.wait _ (.phase cta idx) cmp n m old hcnt henab,
                  by rw [← hproj]; rfl⟩
              | rendezvous _ | delivered _ => simp [counterHasRank] at hcR
            | bump _ b old hread =>
              obtain ⟨hcR, hcBar⟩ := hbmp b rfl
              rw [har] at hcR
              cases b with
              | mk bc bop bamt bm =>
                cases bc with
                | word _ => simp [Counter.IsBarrier] at hcBar
                | phase cta idx =>
                  have hcnt : bop = .add → f.toMachine.count? l.initialCount (.phase cta idx) = some old := by
                    intro hop
                    have hr := hread hop
                    rw [← hproj] at hr
                    simp only [Machine.count?, Option.some.injEq] at hr ⊢
                    rw [← hr, projK22Config_trace]
                    exact (counterValue_filter_rank hcR htr_rank).symm
                  exact ⟨f.mem, if bop = .add then none else none, by cases bop <;> rfl,
                    Fire.bump _ ⟨.phase cta idx, bop, bamt, bm⟩ old hcnt, by rw [← hproj]; rfl⟩
                | rendezvous _ | delivered _ => simp [counterHasRank] at hcR
            | discardAdd _ p _ _ _ => have := (hbmp _ rfl).2; simp [Counter.IsBarrier] at this
            | initiate _ tr _ => exact absurd rfl (hni tr)
          obtain ⟨mem_f, v_f, hv_eq, hfire_f, hmem_p⟩ := hstep_fire
          rw [hp] at hfire_f
          have hnoInf : ∀ p, ¬ InFlight f.trace p := by
            rintro p ⟨tr, hpos, -⟩
            have h0 : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
              rw [List.countP_eq_zero]
              intro x hx heq
              obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hx
              simp only [decide_eq_true_eq] at heq
              exact (hhist o ho).2.2.2.1 x.1 tr (by rw [heo, ← heq])
            unfold Transfer.pending at hpos; rw [h0] at hpos; omega
          have hnoPF : ¬ PendingFence f.toMachine h' := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hp] at ho
          let f' : Config K22PC :=
            { mem := mem_f, history := f.history ++ [.issued a h'],
              pending := [], pc := Function.update f.pc a (some (.ready (k' [v_f]))) }
          have hmv_f : step l f (.agent a) f' := by
            have hfg : FireGroup l a f.toMachine [h']
                { mem := mem_f, history := f.history ++ [.issued a h'], pending := [] } [v_f] :=
              FireGroup.cons hacc_ev (fun _ p _ _ => hnoInf p) hnoPF hfire_f (FireGroup.nil _)
            have hs' := step.fire hat_f hown hfg
            exact hs'
          have hproj' : projK22Config σ₀ s.val f' =
              { mem := mem_s, history := u₁.history ++ [.issued a h'], pending := pend_s,
                pc := Function.update u₁.pc a (some (.ready (k' [v_s]))) } := by
            have hpend_s : pend_s = [] := by
              cases hfire_s with
              | initiate _ tr _ => exact absurd rfl (hni tr)
              | _ => rw [← hproj]; rfl
            rw [hpend_s, ← hv_eq]
            have hpc_eq : (projK22Config σ₀ s.val f').pc = Function.update u₁.pc a (some (.ready (k' [v_f]))) := by
              rw [← hproj]; funext b
              by_cases hba : b = a
              · subst hba; simp [f', projK22Config, har]
              · simp [f', projK22Config, Function.update_of_ne hba]
            have hhist_eq : (projK22Config σ₀ s.val f').history = u₁.history ++ [.issued a h'] := by
              rw [← hproj]
              simp [f', projK22Config, List.filter_append, Occurrence.owner, hact, har]
            exact Config.mk.injEq .. |>.mpr ⟨Machine.mk.injEq .. |>.mpr ⟨hmem_p, hhist_eq, rfl⟩, hpc_eq⟩
          obtain ⟨g, hrg, hpg, hothg, hhistg⟩ := ih (Run.trans rf (.cons hmv_f (.nil f'))) hproj'
          refine ⟨g, .cons hmv_f hrg, hpg, fun b hne => ?_, fun hfeq => ?_⟩
          · have hba : b ≠ a := fun e => hne (e.symm ▸ har)
            exact (hothg b hne).trans (by simp [f', Function.update_of_ne hba])
          · exact hhistg (by simp [f', hfeq])
      | deliver hout _ _ _ _ _ _ => rw [← hproj] at hout; simp [projK22Config] at hout
  obtain ⟨g, hrg, hpg, hothg, hhistg⟩ := hgo r_s r₀ rfl
  refine ⟨g, hrg, hpg, hothg, fun hf0 => hhistg ?_⟩
  simp [projK22Config, hf0]

/-! ### Filter-index helpers for lifting `HB` from rank-projected history back to full history -/

private theorem filter_index_map {α : Type} (p : α → Bool) :
    ∀ (l : List α) (i : Nat) (x : α), (l.filter p)[i]? = some x →
      ∃ j < l.length, l[j]? = some x ∧
        ((l.take j).filter p).length = i ∧
        (l.take (j + 1)).filter p = (l.filter p).take (i + 1) := by
  intro l
  induction l with
  | nil => intro i x h; simp at h
  | cons a as ih =>
    intro i x h
    simp only [List.filter_cons] at h
    by_cases ha : p a = Bool.true
    · simp only [ha, ↓reduceIte] at h
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at h
        subst h
        exact ⟨0, by simp, rfl, by simp, by simp [ha]⟩
      | succ i' =>
        simp only [List.getElem?_cons_succ] at h
        obtain ⟨j', hj'_lt, hj'_eq, htake_len, htake_eq⟩ := ih i' x h
        refine ⟨j' + 1, by simp; omega, by simpa using hj'_eq, ?_, ?_⟩
        · simp [ha, htake_len]
        · simp [ha, htake_eq]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte] at h
      obtain ⟨j', hj'_lt, hj'_eq, htake_len, htake_eq⟩ := ih i x h
      refine ⟨j' + 1, by simp; omega, by simpa using hj'_eq, ?_, ?_⟩
      · simp [ha, htake_len]
      · simp [ha, htake_eq]

private theorem filter_index_map_unique {α : Type} (p : α → Bool) :
    ∀ (l : List α) {j₁ j₂ : Nat} {x₁ x₂ : α},
      l[j₁]? = some x₁ → p x₁ = Bool.true →
      l[j₂]? = some x₂ → p x₂ = Bool.true →
      ((l.take j₁).filter p).length = ((l.take j₂).filter p).length →
      j₁ = j₂ := by
  intro l
  induction l with
  | nil => intro j₁ _ _ _ h1; simp at h1
  | cons a as ih =>
    intro j₁ j₂ x₁ x₂ h1 hp1 h2 hp2 hlen
    cases j₁ with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h1
      subst h1
      cases j₂ with
      | zero => rfl
      | succ j₂' =>
        simp [hp1] at hlen
    | succ j₁' =>
      cases j₂ with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at h2
        subst h2
        simp [hp2] at hlen
      | succ j₂' =>
        simp only [List.getElem?_cons_succ] at h1 h2
        simp only [List.take_succ_cons, List.filter_cons] at hlen
        have hlen' : ((as.take j₁').filter p).length = ((as.take j₂').filter p).length := by
          by_cases hpa : p a = Bool.true <;> simp [hpa] at hlen <;> omega
        exact congrArg Nat.succ (ih h1 hp1 h2 hp2 hlen')

private theorem filter_index_map_lt {α : Type} (p : α → Bool) :
    ∀ (l : List α) {j₁ j₂ : Nat} {x₁ x₂ : α},
      l[j₁]? = some x₁ → p x₁ = Bool.true →
      l[j₂]? = some x₂ → p x₂ = Bool.true →
      ((l.take j₁).filter p).length < ((l.take j₂).filter p).length →
      j₁ < j₂ := by
  intro l
  induction l with
  | nil => intro j₁ _ _ _ h1; simp at h1
  | cons a as ih =>
    intro j₁ j₂ x₁ x₂ h1 hp1 h2 hp2 hlt
    cases j₁ with
    | zero =>
      cases j₂ with
      | zero => simp at hlt
      | succ _ => exact Nat.zero_lt_succ _
    | succ j₁' =>
      cases j₂ with
      | zero => simp at hlt
      | succ j₂' =>
        simp only [List.getElem?_cons_succ] at h1 h2
        simp only [List.take_succ_cons, List.filter_cons] at hlt
        have hlt' : ((as.take j₁').filter p).length < ((as.take j₂').filter p).length := by
          by_cases hpa : p a = Bool.true <;> simp [hpa] at hlt <;> omega
        exact Nat.succ_lt_succ (ih h1 hp1 h2 hp2 hlt')

private theorem filter_index_of_full {α : Type} (p : α → Bool) :
    ∀ (l : List α) {j : Nat} {x : α},
      l[j]? = some x → p x = Bool.true →
      (l.filter p)[((l.take j).filter p).length]? = some x := by
  intro l
  induction l with
  | nil => intro j x h; simp at h
  | cons a as ih =>
    intro j x h hpx
    cases j with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      simp [hpx]
    | succ j' =>
      simp only [List.getElem?_cons_succ] at h
      simp only [List.take_succ_cons, List.filter_cons]
      by_cases hpa : p a = Bool.true
      · simp [hpa, ih h hpx]
      · simp [hpa, ih h hpx]

private theorem filter_index_strict_mono {α : Type} (p : α → Bool) :
    ∀ (l : List α) {j₁ j₂ : Nat} {x₁ : α},
      j₁ < j₂ → l[j₁]? = some x₁ → p x₁ = Bool.true →
      ((l.take j₁).filter p).length < ((l.take j₂).filter p).length := by
  intro l
  induction l with
  | nil => intro j₁ _ _ _ h1; simp at h1
  | cons a as ih =>
    intro j₁ j₂ x₁ hlt h1 hp1
    cases j₂ with
    | zero => omega
    | succ j₂' =>
      cases j₁ with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at h1
        subst h1
        simp [hp1]
      | succ j₁' =>
        simp only [List.getElem?_cons_succ] at h1
        simp only [List.take_succ_cons, List.filter_cons]
        have h' := ih (Nat.lt_of_succ_lt_succ hlt) h1 hp1
        cases p a <;> simp <;> omega

private theorem filter_take_eq_take_of_len {α : Type} (p : α → Bool) :
    ∀ (l : List α) (j : Nat),
      (l.take j).filter p = (l.filter p).take ((l.take j).filter p).length := by
  intro l
  induction l with
  | nil => intro _; simp
  | cons a as ih =>
    intro j
    cases j with
    | zero => simp
    | succ j' =>
      simp only [List.take_succ_cons, List.filter_cons]
      by_cases hpa : p a = Bool.true
      · simp only [hpa, ↓reduceIte, List.length_cons, List.take_succ_cons]
        exact congrArg (a :: ·) (ih j')
      · simp only [hpa]
        exact ih j'

/-- UNSIGNED. Unconditional `SoundLaunch` for concurrent multi-rank K22 (`k22MultiRankLaunch`). -/
theorem k22MultiRank_soundLaunch (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) :
    SoundLaunch (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound (k22EmptySeg a)
    constructor
    · intro σ σ' h _ _; simp [k22EmptySeg] at h; subst h; rfl
    · intro σ σ' h; simp [k22EmptySeg] at h; subst h
      exact ⟨⟨σ.view a, (σ.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro σ₁ σ₂ _ hLoc
      refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
      simp [k22EmptySeg] at h; subst h
      exact ⟨σ₂, rfl, fun _ hp => hp.elim, hLoc⟩
  pidLength a c hstart hcta := by
    simp only [k22MultiRankLaunch] at hstart ⊢
    cases a with
    | thread ct g tx =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp at hstart
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at hstart
        | nil =>
          cases g with
          | succ _ => simp at hstart
          | zero =>
            simp only [Agent.cta?, Option.some.injEq] at hcta
            subst hcta; rfl
    | _ => simp at hstart
  groups a pc σ h t k hnx := by
    obtain ⟨rfl, hact, -⟩ := k22MultiRank_program_emit P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg a pc σ hnx
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx; subst hx
    rw [hact]; exact agent_within_self a
  nestedPath σ sched f hrun x hx y hy a hpx hpy := by
    have hhist := (k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ hrun).2.2.2.2.2.2
    rw [(hhist x hx).2.1] at hpx; rw [(hhist y hy).2.1] at hpy
    have hown : x.owner = y.owner := (Option.some.inj hpx).trans (Option.some.inj hpy).symm
    rw [hown]; exact Or.inl (agent_within_self y.owner)
  uniqueThreadPath σ sched f hrun x hx y hy c g t hox hoy a b hpa hpb := by
    have hhist := (k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ hrun).2.2.2.2.2.2
    rw [(hhist x hx).2.1, hox] at hpa; rw [(hhist y hy).2.1, hoy] at hpb
    exact (Option.some.inj hpa).symm.trans (Option.some.inj hpb)
  rosters σ sched f hrun pre x post htr c hbar := by
    have hinv := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ hrun
    have hhist := hinv.2.2.2.2.2.2
    have hx_mem : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨ox, hox, heox⟩ := List.mem_filterMap.mp (show x ∈ f.history.filterMap Occurrence.event? from hx_mem)
    have hox_own : ox.owner = x.1 := by
      cases ox with
      | segment => simp [Occurrence.event?] at heox
      | issued _ em =>
        simp only [Occurrence.event?, Option.some.injEq] at heox
        exact congrArg Prod.fst heox
      | delivered _ _ _ => exact absurd rfl ((hhist _ hox).2.2.1 _ _ _)
    have hx_lt : x.1.rankOf < P.numRanks := hox_own ▸ (hhist ox hox).1
    let s : Fin P.numRanks := ⟨x.1.rankOf, hx_lt⟩
    let ls := k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg
    obtain ⟨sched_s, hrun_s⟩ := k22MultiRank_proj_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ s hrun
    have hros_s := (k22_soundLaunch _ s.val cfg).rosters σ sched_s (projK22Config σ s.val f) hrun_s
    have htr_filt : (projK22Config σ s.val f).trace =
        pre.filter (fun ae => decide (ae.1.rankOf = s.val)) ++
        x :: post.filter (fun ae => decide (ae.1.rankOf = s.val)) := by
      rw [projK22Config_trace, htr, List.filter_append, List.filter_cons]
      simp [s]
    have hdisc_s := hros_s _ x _ htr_filt c hbar
    -- Roster and arrival counts on rank `s`'s counter agree between `l` and `ls`.
    have hroster_eq : ∀ hc : counterHasRank s.val c = Bool.true,
        (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).roster c = ls.roster c := by
      intro hc
      cases c with
      | phase cta idx =>
        rcases cta with ⟨rk, pid⟩
        simp only [counterHasRank, decide_eq_true_eq] at hc
        subst hc
        cases pid with
        | nil => simp [k22MultiRankLaunch, ls, k22Launch]
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp [k22MultiRankLaunch, ls, k22Launch]
          | nil =>
            cases idx with
            | zero => simp [k22MultiRankLaunch, ls, k22Launch, s.isLt]
            | succ idx' =>
              cases idx' with
              | zero => simp [k22MultiRankLaunch, ls, k22Launch, s.isLt]
              | succ _ => simp [k22MultiRankLaunch, ls, k22Launch]
      | _ => simp [counterHasRank] at hc
    have harr_eq : Trace.arrivals (pre.filter fun ae => decide (ae.1.rankOf = s.val)) x.1 c =
        Trace.arrivals pre x.1 c := by
      unfold Trace.arrivals
      rw [List.countP_filter]
      apply List.countP_congr
      intro y _
      by_cases h1 : y.1 = x.1
      · simp [h1, s]
      · simp [h1]
    refine ⟨fun b hb hbc => ?_, fun cmp n m members hw hr => ?_⟩
    · have hcR : counterHasRank s.val c = Bool.true := by
        rw [← hbc]
        have := ((hhist ox hox).2.2.2.2.2 x.1 x.2 heox).1 b hb
        simpa [hox_own, s] using this.1
      obtain ⟨members, m, hrm, hnd, hinit, hmem, hb_eq, hpre⟩ := hdisc_s.1 b hb hbc
      refine ⟨members, m, (hroster_eq hcR).trans hrm, hnd, hinit, hmem, hb_eq, ?_⟩
      rw [← harr_eq]
      exact hpre.imp id (fun ⟨m', hm'⟩ => ⟨m', (List.mem_filter.mp hm').1⟩)
    · have hcR : counterHasRank s.val c = Bool.true := by
        have := ((hhist ox hox).2.2.2.2.2 x.1 x.2 heox).2.1 c cmp n m hw
        simpa [hox_own, s] using this.1
      have hrm : ls.roster c = some members := (hroster_eq hcR).symm.trans hr
      obtain ⟨hmem, hcmp, hpos, hn⟩ := hdisc_s.2 cmp n m members hw hrm
      rw [harr_eq] at hpos hn
      exact ⟨hmem, hcmp, hpos, hn⟩

/-- UNSIGNED. **Concurrent Multi-Rank K22 `DRF`:** under `DL85CompilerBarrier cfg`, concurrent
execution of all `P.numRanks` ranks in `k22MultiRankLaunch` is data-race-free from any `σ₀`. -/
theorem k22MultiRank_drf (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    DRF (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀ := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  intro sched f hrun hrace
  rcases hrace with ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, haccx, haccy, hwr, hnotAt, hnoHB⟩
  have hinv := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ hrun
  have hhist := hinv.2.2.2.2.2.2
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  have hpx : addrHasRank x.owner.rankOf p = Bool.true := (hhist x hx_mem).2.2.2.2.1 p k m haccx
  have hpy : addrHasRank y.owner.rankOf p = Bool.true := (hhist y hy_mem).2.2.2.2.1 p k' m' haccy
  have hsameRank : x.owner.rankOf = y.owner.rankOf := addrHasRank_unique hpx hpy
  let s : Fin P.numRanks := ⟨x.owner.rankOf, (hhist x hx_mem).1⟩
  let ls := k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg
  obtain ⟨sched_s, hrun_s⟩ := k22MultiRank_proj_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ s hrun
  let pred : Occurrence → Bool := fun o => decide (o.owner.rankOf = s.val)
  have hpx_pred : pred x = Bool.true := by simp [pred, s]
  have hpy_pred : pred y = Bool.true := by simp [pred, s, hsameRank]
  let i' := ((f.history.take i).filter pred).length
  let j' := ((f.history.take j).filter pred).length
  have hlt' : i' < j' := filter_index_strict_mono pred f.history hij hx hpx_pred
  have hx' : (projK22Config σ₀ s.val f).history[i']? = some x := filter_index_of_full pred f.history hx hpx_pred
  have hy' : (projK22Config σ₀ s.val f).history[j']? = some y := filter_index_of_full pred f.history hy hpy_pred
  -- Since `ls` is DRF, there MUST be `HB ls (projK22Config σ₀ s.val f).history p i' j'`.
  have hHB_s : HB ls (projK22Config σ₀ s.val f).history p i' j' := by
    by_contra hnoHBs
    exact k22_drf _ s.val cfg hDL85 σ₀ sched_s (projK22Config σ₀ s.val f) hrun_s
      ⟨i', j', x, y, p, k, k', m, m', hlt', hx', hy', haccx, haccy, hwr, hnotAt, hnoHBs⟩
  -- Lift `HB ls (f.history.filter pred) p u v` to `HB l f.history p (idx u) (idx v)`!
  have hLift : ∀ {u v : Nat},
      HB ls (f.history.filter pred) p u v →
      ∀ {ju jv : Nat} {xu xv : Occurrence},
        f.history[ju]? = some xu → pred xu = Bool.true → ((f.history.take ju).filter pred).length = u →
        f.history[jv]? = some xv → pred xv = Bool.true → ((f.history.take jv).filter pred).length = v →
        HB l f.history p ju jv := by
    intro u v hhb
    induction hhb with
    | @single v hd =>
      intro ju jv xu xv hju hpu hlu hjv hpv hlv
      obtain ⟨xu', xv', hxu', hxv', huv, hcases⟩ := hd
      have hxu_eq : xu = xu' := Option.some.inj ((hlu ▸ filter_index_of_full pred f.history hju hpu).symm.trans hxu')
      have hxv_eq : xv = xv' := Option.some.inj ((hlv ▸ filter_index_of_full pred f.history hjv hpv).symm.trans hxv')
      rcases hxu_eq with rfl; rcases hxv_eq with rfl
      have hj_lt : ju < jv := filter_index_map_lt pred f.history hju hpu hjv hpv (by omega)
      have hxu_mem : xu ∈ f.history := List.mem_of_getElem? hju
      have hxv_mem : xv ∈ f.history := List.mem_of_getElem? hjv
      rcases hcases with ⟨a, hpxu, hpxv⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨rel, acq, c, m0, hrel, _, hrelOf, hrf, hsync⟩ |
          hcnt | hbarc | hquiet
      · exact .single ⟨xu, xv, hju, hjv, hj_lt, Or.inl ⟨a, hpxu, hpxv⟩⟩
      · -- `RoundEdge` on `.phase ⟨s.val, [bx]⟩ k` lifts verbatim!
        obtain ⟨c, a, b, m1, m2, members, k0, hcBar, hros, hnd, ha, hb, hinit, hk0, -,
          hsrc, hdst, honly, ⟨harr_u, hall_v⟩, hpairs⟩ := hround
        have hsrc_ev : xu.event? = some (a, .bump ⟨c, .add, 1, m1⟩) := by
          rw [hxu'] at hsrc; simpa using hsrc
        have hdst_ev : xv.event? = some (b, .wait c .ge (k0 * members.length) m2) := by
          rw [hxv'] at hdst; simpa using hdst
        have hcR : counterHasRank s.val c = Bool.true := by
          have hp_u : xu.owner.rankOf = s.val := by simpa [pred] using hpu
          have := ((hhist xu hxu_mem).2.2.2.2.2 a _ hsrc_ev).1 _ rfl
          simpa [hp_u] using this.1
        have hros_l : l.roster c = some members := by
          cases c with
          | phase cta idx =>
            rcases cta with ⟨rk, pid⟩
            simp only [counterHasRank, decide_eq_true_eq] at hcR; subst hcR
            cases pid with
            | nil => simp [ls, k22Launch] at hros
            | cons bx xs =>
              cases xs with
              | cons _ _ => simp [ls, k22Launch] at hros
              | nil =>
                cases idx with
                | zero => simpa [l, ls, k22MultiRankLaunch, k22Launch, s.isLt] using hros
                | succ idx' =>
                  cases idx' with
                  | zero => simpa [l, ls, k22MultiRankLaunch, k22Launch, s.isLt] using hros
                  | succ _ => simp [ls, k22Launch] at hros
          | _ => simp [counterHasRank] at hcR
        -- Every bump to `c` in `f.history` belongs to rank `s` (so passes `pred`).
        have htake_count : ∀ (n : Nat) (who : Agent),
            ((f.history.take n).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) =
            (((f.history.take n).filter pred).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) := by
          intro n who
          have hsub : ∀ xs : List Occurrence,
              (∀ o ∈ xs, ∀ a' e', o.event? = some (a', e') → ∀ bm, e'.bump? = some bm →
                counterHasRank o.owner.rankOf bm.counter = Bool.true) →
              (xs.filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) =
              ((xs.filter pred).filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) := by
            intro xs hxs
            induction xs with
            | nil => rfl
            | cons o os iho =>
              have ih' := iho (fun o' ho' => hxs o' (List.mem_cons_of_mem _ ho'))
              simp only [List.filterMap_cons, List.filter_cons]
              by_cases hp : pred o = Bool.true
              · simp only [hp, ↓reduceIte, List.filterMap_cons]
                cases o.event? with
                | none => exact ih'
                | some ae => simp only [List.countP_cons, ih']
              · simp only [hp]
                cases heo : o.event? with
                | none => exact ih'
                | some ae =>
                  simp only [List.countP_cons, ih']
                  have hfalse : decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩) = Bool.false := by
                    simp only [decide_eq_false_iff_not, not_and]
                    intro _ hbm
                    have hcO := hxs o (List.mem_cons_self ..) ae.1 ae.2 heo _ hbm
                    have hrEq : o.owner.rankOf = s.val := counterHasRank_unique hcO hcR
                    exact hp (by simp [pred, hrEq])
                  simp [hfalse]
          exact hsub (f.history.take n) (fun o ho a' e' heo bm hbm =>
            ((hhist o (List.mem_of_mem_take ho)).2.2.2.2.2 a' e' heo).1 bm hbm |>.1)
        have htake_ju : (f.history.take (ju + 1)).filter pred = (f.history.filter pred).take (u + 1) := by
          have h1 : f.history.take (ju + 1) = f.history.take ju ++ [xu] := by
            rw [List.take_add_one, hju]; simp
          rw [h1, List.filter_append, List.filter_cons, List.filter_nil, if_pos hpu,
            filter_take_eq_take_of_len pred f.history ju, hlu, List.take_add_one, hxu']; simp
        have htake_jv : (f.history.take jv).filter pred = (f.history.filter pred).take v := by
          rw [filter_take_eq_take_of_len pred f.history jv, hlv]
        refine .single ⟨xu, xv, hju, hjv, hj_lt, Or.inr (Or.inl ?_)⟩
        refine ⟨c, a, b, m1, m2, members, k0, hcBar, hros_l, hnd, ha, hb, hinit, hk0, hj_lt,
          by simp [hju, hsrc_ev], by simp [hjv, hdst_ev], ?_, ?_, hpairs⟩
        · intro o ho ae hae bm hbm hbc
          have ho_full := List.mem_of_mem_take ho
          have hcO := ((hhist o ho_full).2.2.2.2.2 ae.1 ae.2 hae).1 bm hbm |>.1
          have hrEq : o.owner.rankOf = s.val := counterHasRank_unique hcO (hbc ▸ hcR)
          have ho_filt : o ∈ (f.history.filter pred).take v := by
            rw [← htake_jv]; exact List.mem_filter.mpr ⟨ho, by simp [pred, hrEq]⟩
          exact honly o ho_filt ae hae bm hbm hbc
        · refine ⟨?_, fun who hwho => ?_⟩
          · dsimp only; rw [htake_count (ju + 1) a, htake_ju]; exact harr_u
          · dsimp only; rw [htake_count jv who, htake_jv]; exact hall_v who hwho
      · exact absurd hdel ((hhist xv hxv_mem).2.2.1 _ _ _)
      · have hm0 : m0 = .plain := ((hhist xu hxu_mem).2.2.2.2.2 rel.1 rel.2 hrel).2.2 c m0 hrelOf hrf.2.2
        subst hm0; exact absurd hsync (not_syncEdge_of_plain (c := c) (Or.inl hrelOf))
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbm, _, _, hnotbar, _⟩ := hcnt
        rw [hxu'] at hsrc; simp at hsrc
        exact absurd (((hhist xu hxu_mem).2.2.2.2.2 _ _ hsrc).1 _ hbm).2 hnotbar
      · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbarc
        rw [hxu'] at hdel
        exact absurd (Option.some.inj hdel) ((hhist xu hxu_mem).2.2.1 _ _ _)
      · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
        rw [hxu'] at hdel
        exact absurd (Option.some.inj hdel) ((hhist xu hxu_mem).2.2.1 _ _ _)
    | @tail w v _ hd ih =>
      intro ju jv xu xv hju hpu hlu hjv hpv hlv
      obtain ⟨xw, xv', hxw, hxv', hwv, hcases⟩ := hd
      obtain ⟨jw, _, hjw_eq, hlw, _⟩ := filter_index_map pred f.history w xw hxw
      have hpw : pred xw = Bool.true := (List.mem_filter.mp (List.mem_of_getElem? hxw)).2
      have h1 := ih hju hpu hlu hjw_eq hpw hlw
      have h2 : HB l f.history p jw jv := by
        have hxv_e : xv = xv' := Option.some.inj ((hlv ▸ filter_index_of_full pred f.history hjv hpv).symm.trans hxv')
        rcases hxv_e with rfl
        have hj_lt : jw < jv := filter_index_map_lt pred f.history hjw_eq hpw hjv hpv (by omega)
        have hxw_mem : xw ∈ f.history := List.mem_of_getElem? hjw_eq
        have hxv_mem : xv ∈ f.history := List.mem_of_getElem? hjv
        rcases hcases with ⟨a, hpxw, hpxv⟩ | hround | ⟨_, _, _, hdel⟩ | ⟨rel, acq, c, m0, hrel, _, hrelOf, hrf, hsync⟩ |
            hcnt | hbarc | hquiet
        · exact .single ⟨xw, xv, hjw_eq, hjv, hj_lt, Or.inl ⟨a, hpxw, hpxv⟩⟩
        · obtain ⟨c, a, b, m1, m2, members, k0, hcBar, hros, hnd, ha, hb, hinit, hk0, -,
            hsrc, hdst, honly, ⟨harr_w, hall_v⟩, hpairs⟩ := hround
          have hsrc_ev : xw.event? = some (a, .bump ⟨c, .add, 1, m1⟩) := by
            rw [hxw] at hsrc; simpa using hsrc
          have hdst_ev : xv.event? = some (b, .wait c .ge (k0 * members.length) m2) := by
            rw [hxv'] at hdst; simpa using hdst
          have hcR : counterHasRank s.val c = Bool.true := by
            have hp_w : xw.owner.rankOf = s.val := by simpa [pred] using hpw
            have := ((hhist xw hxw_mem).2.2.2.2.2 a _ hsrc_ev).1 _ rfl
            simpa [hp_w] using this.1
          have hros_l : l.roster c = some members := by
            cases c with
            | phase cta idx =>
              rcases cta with ⟨rk, pid⟩
              simp only [counterHasRank, decide_eq_true_eq] at hcR; subst hcR
              cases pid with
              | nil => simp [ls, k22Launch] at hros
              | cons bx xs =>
                cases xs with
                | cons _ _ => simp [ls, k22Launch] at hros
                | nil =>
                  cases idx with
                  | zero => simpa [l, ls, k22MultiRankLaunch, k22Launch, s.isLt] using hros
                  | succ idx' =>
                    cases idx' with
                    | zero => simpa [l, ls, k22MultiRankLaunch, k22Launch, s.isLt] using hros
                    | succ _ => simp [ls, k22Launch] at hros
            | _ => simp [counterHasRank] at hcR
          have htake_count : ∀ (n : Nat) (who : Agent),
              ((f.history.take n).filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) =
              (((f.history.take n).filter pred).filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) := by
            intro n who
            have hsub : ∀ xs : List Occurrence,
                (∀ o ∈ xs, ∀ a' e', o.event? = some (a', e') → ∀ bm, e'.bump? = some bm →
                  counterHasRank o.owner.rankOf bm.counter = Bool.true) →
                (xs.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) =
                ((xs.filter pred).filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩)) := by
              intro xs hxs
              induction xs with
              | nil => rfl
              | cons o os iho =>
                have ih' := iho (fun o' ho' => hxs o' (List.mem_cons_of_mem _ ho'))
                simp only [List.filterMap_cons, List.filter_cons]
                by_cases hp : pred o = Bool.true
                · simp only [hp, ↓reduceIte, List.filterMap_cons]
                  cases o.event? with
                  | none => exact ih'
                  | some ae => simp only [List.countP_cons, ih']
                · simp only [hp]
                  cases heo : o.event? with
                  | none => exact ih'
                  | some ae =>
                    simp only [List.countP_cons, ih']
                    have hfalse : decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m1⟩) = Bool.false := by
                      simp only [decide_eq_false_iff_not, not_and]
                      intro _ hbm
                      have hcO := hxs o (List.mem_cons_self ..) ae.1 ae.2 heo _ hbm
                      have hrEq : o.owner.rankOf = s.val := counterHasRank_unique hcO hcR
                      exact hp (by simp [pred, hrEq])
                    simp [hfalse]
            exact hsub (f.history.take n) (fun o ho a' e' heo bm hbm =>
              ((hhist o (List.mem_of_mem_take ho)).2.2.2.2.2 a' e' heo).1 bm hbm |>.1)
          have htake_jw : (f.history.take (jw + 1)).filter pred = (f.history.filter pred).take (w + 1) := by
            have h1 : f.history.take (jw + 1) = f.history.take jw ++ [xw] := by
              rw [List.take_add_one, hjw_eq]; simp
            rw [h1, List.filter_append, List.filter_cons, List.filter_nil, if_pos hpw,
              filter_take_eq_take_of_len pred f.history jw, hlw, List.take_add_one, hxw]; simp
          have htake_jv : (f.history.take jv).filter pred = (f.history.filter pred).take v := by
            rw [filter_take_eq_take_of_len pred f.history jv, hlv]
          refine .single ⟨xw, xv, hjw_eq, hjv, hj_lt, Or.inr (Or.inl ?_)⟩
          refine ⟨c, a, b, m1, m2, members, k0, hcBar, hros_l, hnd, ha, hb, hinit, hk0, hj_lt,
            by simp [hjw_eq, hsrc_ev], by simp [hjv, hdst_ev], ?_, ?_, hpairs⟩
          · intro o ho ae hae bm hbm hbc
            have ho_full := List.mem_of_mem_take ho
            have hcO := ((hhist o ho_full).2.2.2.2.2 ae.1 ae.2 hae).1 bm hbm |>.1
            have hrEq : o.owner.rankOf = s.val := counterHasRank_unique hcO (hbc ▸ hcR)
            have ho_filt : o ∈ (f.history.filter pred).take v := by
              rw [← htake_jv]; exact List.mem_filter.mpr ⟨ho, by simp [pred, hrEq]⟩
            exact honly o ho_filt ae hae bm hbm hbc
          · refine ⟨?_, fun who hwho => ?_⟩
            · dsimp only; rw [htake_count (jw + 1) a, htake_jw]; exact harr_w
            · dsimp only; rw [htake_count jv who, htake_jv]; exact hall_v who hwho
        · exact absurd hdel ((hhist xv hxv_mem).2.2.1 _ _ _)
        · have hm0 : m0 = .plain := ((hhist xw hxw_mem).2.2.2.2.2 rel.1 rel.2 hrel).2.2 c m0 hrelOf hrf.2.2
          subst hm0; exact absurd hsync (not_syncEdge_of_plain (c := c) (Or.inl hrelOf))
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbm, _, _, hnotbar, _⟩ := hcnt
          rw [hxw] at hsrc; simp at hsrc
          exact absurd (((hhist xw hxw_mem).2.2.2.2.2 _ _ hsrc).1 _ hbm).2 hnotbar
        · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbarc
          rw [hxw] at hdel
          exact absurd (Option.some.inj hdel) ((hhist xw hxw_mem).2.2.1 _ _ _)
        · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
          rw [hxw] at hdel
          exact absurd (Option.some.inj hdel) ((hhist xw hxw_mem).2.2.1 _ _ _)
      exact h1.trans h2
  exact hnoHB (hLift hHB_s hx hpx_pred rfl hy hpy_pred rfl)

/-- UNSIGNED. Unconditional `¬ Fault` for concurrent multi-rank K22 (`k22MultiRankLaunch`). -/
theorem k22MultiRank_noFault (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (σ₀ : DistState) :
    ∀ sched f,
      Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f →
      ¬ Fault (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) f := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  intro sched f hrun hfault
  have hinv := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ hrun
  obtain ⟨hp, -, -, hdom, -, hwait, hhist⟩ := hinv
  rcases hfault with ⟨a, cursor, hat, hnostep, hbad⟩ | ⟨o, ho, -⟩
  · have haLt : a.rankOf < P.numRanks := hdom a (by rw [hat]; simp)
    let s : Fin P.numRanks := ⟨a.rankOf, haLt⟩
    let ls := k22Launch (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val cfg
    obtain ⟨sched_s, hrun_s⟩ := k22MultiRank_proj_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ s hrun
    have hnoF_s := k22_noFault _ s.val cfg σ₀ sched_s (projK22Config σ₀ s.val f) hrun_s
    apply hnoF_s
    left
    refine ⟨a, cursor, by simp [projK22Config, s, hat], ?_, ?_⟩
    · rintro ⟨next_s, mv_s⟩
      obtain ⟨g, hrg, -, -, -⟩ := k22Single_embed_run P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ s hrun (.cons mv_s (.nil next_s))
      cases hrg with
      | cons mv_f _ => exact hnostep ⟨_, mv_f⟩
    · cases cursor with
      | ready pc => trivial
      | waiting h' t' k' =>
        intro hblk_s
        apply hbad
        obtain ⟨rfl, hact, -, hni, hacc, hbmp, hwt, hrel⟩ := hwait a h' t' k' hat
        rcases hblk_s with ⟨hown, pre, x, post, mid, vs, heq, hfg, hacc_x, hnoInf_x, hwait_blk⟩
        have hpre_nil : pre = [] := by
          cases pre with
          | nil => rfl
          | cons _ ps =>
            simp only [List.cons_append, List.cons.injEq] at heq
            exact absurd heq.2.symm (List.append_ne_nil_of_right_ne_nil ps (List.cons_ne_nil _ _))
        subst hpre_nil
        simp only [List.nil_append, List.cons.injEq] at heq
        obtain ⟨rfl, rfl⟩ := heq
        cases hfg
        have hnoInf_f : ∀ p, ¬ InFlight f.trace p := by
          rintro p ⟨tr, hpos, -⟩
          have h0 : f.trace.countP (fun y => decide (y.2 = .initiate tr)) = 0 := by
            rw [List.countP_eq_zero]
            intro y hy heq
            obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp (show y ∈ f.history.filterMap Occurrence.event? from hy)
            simp only [decide_eq_true_eq] at heq
            exact (hhist o ho).2.2.2.1 y.1 tr (by rw [heo, ← heq])
          unfold Transfer.pending at hpos; rw [h0] at hpos; omega
        refine ⟨hown, [], h', [], f.toMachine, [], rfl, FireGroup.nil _, hacc_x,
          fun _ p _ _ => hnoInf_f p, ?_⟩
        rcases hwait_blk with hpf | ⟨c, cmp, n, m, old, hdat, hev, hread, hnotHold⟩
        · rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [projK22Config] at ho
        · right
          obtain ⟨hcR, hcBar⟩ := hwt c cmp n m hev
          cases c with
          | word _ => simp [Counter.IsBarrier] at hcBar
          | phase cta idx =>
            have htr_rank : ∀ y ∈ f.trace, ∀ b, y.2.bump? = some b →
                counterHasRank y.1.rankOf b.counter = Bool.true := by
              intro y hy b hb
              obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp (show y ∈ f.history.filterMap Occurrence.event? from hy)
              have hown_eq : o.owner = y.1 := by
                cases o with
                | segment => simp [Occurrence.event?] at heo
                | issued _ em =>
                  simp only [Occurrence.event?, Option.some.injEq] at heo
                  exact congrArg Prod.fst heo
                | delivered _ _ _ => exact absurd rfl ((hhist _ ho).2.2.1 _ _ _)
              rw [← hown_eq]
              exact ((hhist o ho).2.2.2.2.2 y.1 y.2 heo).1 b hb |>.1
            have hread_f : f.toMachine.count? l.initialCount (.phase cta idx) = some old := by
              simp only [Machine.count?, Option.some.injEq] at hread ⊢
              rw [← hread, projK22Config_trace]
              exact (counterValue_filter_rank hcR htr_rank).symm
            exact ⟨.phase cta idx, cmp, n, m, old, hdat, hev, hread_f, hnotHold⟩
          | rendezvous _ | delivered _ => simp [counterHasRank] at hcR
  · simp [hp] at ho

/-- UNSIGNED. **Concurrent Multi-Rank K22 `CanCompleteFromEveryPrefix`:** under
`DL85CompilerBarrier cfg`, EVERY reachable finite prefix of `k22MultiRankLaunch` extends to a
complete execution of all `P.numRanks` ranks. -/
theorem k22MultiRank_canCompleteFromEveryPrefix (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    CanCompleteFromEveryPrefix (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀ := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg
  intro sched f hrun
  -- Complete ranks `0, 1, ..., m - 1` one by one without disturbing already-completed ranks!
  have hDrain : ∀ m (hm : m ≤ P.numRanks),
      ∃ rest g, Run l f rest g ∧ (∀ a, a.rankOf < m → g.pc a = none) := by
    intro m
    induction m with
    | zero => intro _; exact ⟨[], f, .nil f, fun _ h => by omega⟩
    | succ k ih =>
      intro hSk
      have hk : k < P.numRanks := Nat.lt_of_succ_le hSk
      obtain ⟨rest₁, f₁, hr₁, hdone₁⟩ := ih (Nat.le_of_lt hk)
      have hrun₁ := Run.trans hrun hr₁
      let sk : Fin P.numRanks := ⟨k, hk⟩
      obtain ⟨sched_k, hrun_k⟩ := k22MultiRank_proj_run P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ sk hrun₁
      obtain ⟨rest_k, g_k, hr_k, hcomp_k⟩ := k22_canComplete _ k cfg hDL85 σ₀ sched_k _ hrun_k
      obtain ⟨g, hrg, hpg, hothg, -⟩ := k22Single_embed_run P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ sk hrun₁ hr_k
      refine ⟨rest₁ ++ rest_k, g, Run.trans hr₁ hrg, fun a ha => ?_⟩
      by_cases hak : a.rankOf = k
      · have : (projK22Config σ₀ k g).pc a = g.pc a := by simp [projK22Config, hak]
        rw [← this, hpg]; exact hcomp_k.1 a
      · rw [hothg a hak]; exact hdone₁ a (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp ha) hak)
  obtain ⟨rest, g, hrg, hdone⟩ := hDrain P.numRanks (Nat.le_refl _)
  have hinv_g := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ (Run.trans hrun hrg)
  refine ⟨rest, g, hrg, ⟨fun a => ?_, fun o ho => by simp [hinv_g.1] at ho⟩⟩
  by_cases ha : a.rankOf < P.numRanks
  · exact hdone a ha
  · by_contra hne; exact ha (hinv_g.2.2.2.1 a hne)

/-- UNSIGNED. **Concurrent Multi-Rank K22 `Completes`:** there exists a complete, data-race-free
execution of `k22MultiRankLaunch` from any initial state `σ₀`. -/
theorem k22MultiRank_completes (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    Completes (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀ := by
  obtain ⟨sched, f, hrun, hcomp⟩ :=
    k22MultiRank_canCompleteFromEveryPrefix P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀ [] _ (.nil _)
  exact ⟨sched, f, hrun, hcomp,
    k22MultiRank_drf P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀ sched f hrun⟩

/-- UNSIGNED. **Concurrent Multi-Rank K22 `ImplementsAll`:** under `DL85CompilerBarrier cfg` and
`DL85ClearOrdering clearCfg`, EVERY complete execution of `k22MultiRankLaunch` establishes
`K22MultiRankPost` (exact outputs on all `P.numRanks` ranks, `routingOfK22State = P.routing`, and
frame preservation outside `IsK22MultiRankWrittenAddr`). -/
theorem k22MultiRank_implementsAll (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg) (σ₀ : DistState) :
    ImplementsAll (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀
      (K22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀) := by
  refine ⟨⟨k22MultiRank_soundLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg,
    k22MultiRank_drf P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀,
    k22MultiRank_noFault P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀⟩, ?_⟩
  intro sched f hrun hcomp
  have hinv := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ hrun
  have hRankProj : ∀ s : Fin P.numRanks,
      K22LayoutPost (k22RankLayout P s threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val σ₀ (projK22Config σ₀ s.val f) ∧
      ((∀ d : Fin P.numRanks,
          (projK22Config σ₀ s.val f).mem.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d)) ∧
       (∀ (t : Fin P.numTokens) (d : Fin P.numRanks),
          (projK22Config σ₀ s.val f).mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d)) ∧
       (∀ e : Fin P.numExperts,
          (projK22Config σ₀ s.val f).mem.cell (numTokensPerExpertAddr s.val e.val) =
            .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
              if P.topkIdx s t j = some e then 1 else 0))) := by
    intro s
    obtain ⟨sched_s, hrun_s⟩ := k22MultiRank_proj_run P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀ s hrun
    have hcomp_s : Complete (projK22Config σ₀ s.val f) :=
      ⟨fun a => by
        dsimp only [projK22Config]
        split <;> [exact hcomp.1 a; rfl],
       fun o ho => by simp [projK22Config] at ho⟩
    have hPost_s := (k22_implementsAll _ s.val cfg hDL85 σ₀).2 sched_s _ hrun_s hcomp_s
    have hPostDP_s := (k22_correct_for_dispatchParams P s threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2.2.2.2.2
    exact ⟨hPost_s, hPostDP_s sched_s _ hrun_s hcomp_s⟩
  have hRank : ∀ s d : Fin P.numRanks,
      f.mem.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d) ∧
      numTokensPerRankOfK22State P.numRanks f.mem s d = P.routeLen s d := by
    intro s d
    have hc : f.mem.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d) := by
      have h0 := (hRankProj s).2.1 d
      have har : addrHasRank s.val (numTokensPerRankAddr s.val d.val) = Bool.true := by
        simp [addrHasRank, numTokensPerRankAddr]
      simpa [projK22Config, har] using h0
    exact ⟨hc, by simp [numTokensPerRankOfK22State, hc, ParametricS4.readNatCell]⟩
  have hTok : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d) ∧
      readBoolCell (f.mem.cell (isTokenInRankAddr s.val t.val d.val)) = P.tokenToRank s t d := by
    intro s t d
    have hc : f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d) := by
      have h0 := (hRankProj s).2.2.1 t d
      have har : addrHasRank s.val (isTokenInRankAddr s.val t.val d.val) = Bool.true := by
        simp [addrHasRank, isTokenInRankAddr]
      simpa [projK22Config, har] using h0
    exact ⟨hc, by rw [hc, readBoolCell_of_bool]⟩
  have hExp : ∀ (s : Fin P.numRanks) (e : Fin P.numExperts),
      f.mem.cell (numTokensPerExpertAddr s.val e.val) =
        .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
          if P.topkIdx s t j = some e then 1 else 0) := by
    intro s e
    have hc := (hRankProj s).2.2.2 e
    simpa [projK22Config, addrHasRank, numTokensPerExpertAddr] using hc
  have hRout : routingOfK22State P f.mem = P.routing := by
    cases hR : P.routing with
    | mk dest weight =>
      unfold routingOfK22State
      simp only [hR, MoERouting.mk.injEq, and_true]
      funext s t; ext d
      have hMem := P.mem_routing_dest s t d
      rw [hR] at hMem
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, (hTok s t d).1, readBoolCell_of_bool]
      exact hMem.symm
  have hFrame : ∀ p, ¬ IsK22MultiRankWrittenAddr P threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe p →
      f.mem.cell p = σ₀.cell p := by
    intro p hnot
    by_cases hex : ∃ s : Fin P.numRanks, addrHasRank s.val p = Bool.true
    · obtain ⟨s, hs⟩ := hex
      have hnot_s : ¬ IsK22WrittenAddr (k22RankLayout P s threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val p :=
        fun h => hnot ⟨s, h⟩
      have hfr := (hRankProj s).1.2.2.2 p hnot_s
      simpa [projK22Config, hs] using hfr
    · push Not at hex
      exact hinv.2.2.2.2.1 p (fun s => Bool.eq_false_iff.mpr (hex s))
  exact ⟨hinv.2.1, hRank, hTok, hExp, hRout, hFrame⟩

/-- UNSIGNED. Bundled concurrent multi-rank K22 correctness theorem (`DL-97` Gap 2a closure). -/
theorem k22MultiRank_correct (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg) (σ₀ : DistState) :
    SoundLaunch (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) ∧
    DRF (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀ ∧
    (∀ sched f,
      Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f →
      ¬ Fault (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) f) ∧
    CanCompleteFromEveryPrefix (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀ ∧
    Completes (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀ ∧
    ImplementsAll (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) σ₀
      (K22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀) :=
  ⟨k22MultiRank_soundLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg,
   k22MultiRank_drf P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀,
   k22MultiRank_noFault P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg σ₀,
   k22MultiRank_canCompleteFromEveryPrefix P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀,
   k22MultiRank_completes P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀,
   k22MultiRank_implementsAll P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀⟩

/-- UNSIGNED. **Negative Control 1 (Concurrent Multi-Rank K22 dropped rank barrier):**
dropping ONLY K22's rank barrier (`droppedRankBarrierCfg`) breaks `DRF` (`¬ DRF`) of
`k22MultiRankLaunch` for every `1 ≤ P.numRanks` and `2 ≤ threads`. -/
theorem neg_k22MultiRank_droppedRankBarrier_not_drf (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (hR : 1 ≤ P.numRanks) (hT2 : 2 ≤ threads) (σ₀ : DistState) :
    ¬ DRF (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe droppedRankBarrierCfg) σ₀ := by
  let l := k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe droppedRankBarrierCfg
  let s0 : Fin P.numRanks := ⟨0, hR⟩
  let L0 := k22RankLayout P s0 threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
  let l0 := k22Launch L0 0 droppedRankBarrierCfg
  have hneg0 := neg_k22_droppedRankBarrier_not_drf L0 0 σ₀ hR hT2
  intro hdrf_all
  apply hneg0
  intro sched0 f0 hrun0 hrace0
  have hrun0' : Run l0 (projK22Config σ₀ s0.val (l.initial σ₀)) sched0 f0 := by
    rw [k22MultiRank_proj_initial P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe droppedRankBarrierCfg σ₀ s0]
    exact hrun0
  obtain ⟨g, hrg, hpg, -, hhist_eq⟩ := k22Single_embed_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe droppedRankBarrierCfg σ₀ s0 (.nil _) hrun0'
  have hg_hist : g.history = f0.history := hhist_eq rfl
  rcases hrace0 with ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, haccx, haccy, hwr, hnotAt, hnoHB0⟩
  apply hdrf_all sched0 g hrg
  refine ⟨i, j, x, y, p, k, k', m, m', hij, hg_hist ▸ hx, hg_hist ▸ hy, haccx, haccy, hwr, hnotAt, ?_⟩
  intro hHB_all
  rw [hg_hist] at hHB_all
  -- Every occurrence in `f0.history` has `owner.rankOf = 0`, so `HB l f0.history` implies `HB l0 f0.history`!
  have hinv_g := k22MultiRank_inv_of_run P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe droppedRankBarrierCfg σ₀ hrg
  have hhist_g := hinv_g.2.2.2.2.2.2
  have hAll0 : ∀ o ∈ f0.history, o.owner.rankOf = 0 := by
    intro o ho
    have hfilt : f0.history = f0.history.filter (fun o => decide (o.owner.rankOf = 0)) := by
      have := congrArg (fun c : Config K22PC => c.history) hpg
      dsimp only [projK22Config] at this
      rw [hg_hist] at this
      exact this.symm
    rw [hfilt] at ho
    simpa using (List.mem_filter.mp ho).2
  have hDown : ∀ {u v : Nat}, HB l f0.history p u v → HB l0 f0.history p u v := by
    intro u v hhb
    induction hhb with
    | @single v hd =>
      obtain ⟨xu, xv, hxu, hxv, huv, hcases⟩ := hd
      have hxu_mem : xu ∈ g.history := hg_hist ▸ List.mem_of_getElem? hxu
      have hxv_mem : xv ∈ g.history := hg_hist ▸ List.mem_of_getElem? hxv
      rcases hcases with ⟨a, hpxu, hpxv⟩ | hround | ⟨_, _, _, hdel⟩ |
          ⟨rel, acq, c, m0, hrel, _, hrelOf, hrf, hsync⟩ | hcnt | hbarc | hquiet
      · exact .single ⟨xu, xv, hxu, hxv, huv, Or.inl ⟨a, hpxu, hpxv⟩⟩
      · obtain ⟨c, a, b, m1, m2, members, k0, hcBar, hros, hnd, ha, hb, hinit, hk0, -,
          hsrc, hdst, honly, harrs, hpairs⟩ := hround
        have hsrc_ev : xu.event? = some (a, .bump ⟨c, .add, 1, m1⟩) := by rw [hxu] at hsrc; simpa using hsrc
        have hcR : counterHasRank 0 c = Bool.true := by
          have := ((hhist_g xu hxu_mem).2.2.2.2.2 a _ hsrc_ev).1 _ rfl
          simpa [hAll0 xu (List.mem_of_getElem? hxu)] using this.1
        have hros0 : l0.roster c = some members := by
          cases c with
          | phase cta idx =>
            rcases cta with ⟨rk, pid⟩
            simp only [counterHasRank, decide_eq_true_eq] at hcR; subst hcR
            cases pid with
            | nil => simp [l, k22MultiRankLaunch] at hros
            | cons bx xs =>
              cases xs with
              | cons _ _ => simp [l, k22MultiRankLaunch] at hros
              | nil =>
                cases idx with
                | zero =>
                  have h0 : 0 < P.numRanks := hR
                  have : l.roster (.phase ⟨0, [bx]⟩ 0) = l0.roster (.phase ⟨0, [bx]⟩ 0) := by
                    simp [l, l0, k22MultiRankLaunch, k22Launch, h0, L0, s0]
                  exact this.symm.trans hros
                | succ idx' =>
                  cases idx' with
                  | zero =>
                    have h0 : 0 < P.numRanks := hR
                    have : l.roster (.phase ⟨0, [bx]⟩ 1) = l0.roster (.phase ⟨0, [bx]⟩ 1) := by
                      simp [l, l0, k22MultiRankLaunch, k22Launch, h0, L0, s0]
                    exact this.symm.trans hros
                  | succ _ => simp [l, k22MultiRankLaunch] at hros
          | _ => simp [counterHasRank] at hcR
        exact .single ⟨xu, xv, hxu, hxv, huv, Or.inr (Or.inl
          ⟨c, a, b, m1, m2, members, k0, hcBar, hros0, hnd, ha, hb, hinit, hk0, huv,
           hsrc, hdst, honly, harrs, hpairs⟩)⟩
      · exact absurd hdel ((hhist_g xv hxv_mem).2.2.1 _ _ _)
      · have hm0 : m0 = .plain := ((hhist_g xu hxu_mem).2.2.2.2.2 rel.1 rel.2 hrel).2.2 c m0 hrelOf hrf.2.2
        subst hm0; exact absurd hsync (not_syncEdge_of_plain (c := c) (Or.inl hrelOf))
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbm, _, _, hnotbar, _⟩ := hcnt
        rw [hxu] at hsrc; simp at hsrc
        exact absurd (((hhist_g xu hxu_mem).2.2.2.2.2 _ _ hsrc).1 _ hbm).2 hnotbar
      · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbarc
        rw [hxu] at hdel; exact absurd (Option.some.inj hdel) ((hhist_g xu hxu_mem).2.2.1 _ _ _)
      · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
        rw [hxu] at hdel; exact absurd (Option.some.inj hdel) ((hhist_g xu hxu_mem).2.2.1 _ _ _)
    | @tail w v _ hd ih =>
      -- Reuse single-step lift on `hd`
      obtain ⟨xw, xv, hxw, hxv, hwv, hcases⟩ := hd
      have hxw_mem : xw ∈ g.history := hg_hist ▸ List.mem_of_getElem? hxw
      have hxv_mem : xv ∈ g.history := hg_hist ▸ List.mem_of_getElem? hxv
      have hstep : HB l0 f0.history p w v := by
        rcases hcases with ⟨a, hpxw, hpxv⟩ | hround | ⟨_, _, _, hdel⟩ |
            ⟨rel, acq, c, m0, hrel, _, hrelOf, hrf, hsync⟩ | hcnt | hbarc | hquiet
        · exact .single ⟨xw, xv, hxw, hxv, hwv, Or.inl ⟨a, hpxw, hpxv⟩⟩
        · obtain ⟨c, a, b, m1, m2, members, k0, hcBar, hros, hnd, ha, hb, hinit, hk0, -,
            hsrc, hdst, honly, harrs, hpairs⟩ := hround
          have hsrc_ev : xw.event? = some (a, .bump ⟨c, .add, 1, m1⟩) := by rw [hxw] at hsrc; simpa using hsrc
          have hcR : counterHasRank 0 c = Bool.true := by
            have := ((hhist_g xw hxw_mem).2.2.2.2.2 a _ hsrc_ev).1 _ rfl
            simpa [hAll0 xw (List.mem_of_getElem? hxw)] using this.1
          have hros0 : l0.roster c = some members := by
            cases c with
            | phase cta idx =>
              rcases cta with ⟨rk, pid⟩
              simp only [counterHasRank, decide_eq_true_eq] at hcR; subst hcR
              cases pid with
              | nil => simp [l, k22MultiRankLaunch] at hros
              | cons bx xs =>
                cases xs with
                | cons _ _ => simp [l, k22MultiRankLaunch] at hros
                | nil =>
                  cases idx with
                  | zero =>
                    have h0 : 0 < P.numRanks := hR
                    have : l.roster (.phase ⟨0, [bx]⟩ 0) = l0.roster (.phase ⟨0, [bx]⟩ 0) := by
                      simp [l, l0, k22MultiRankLaunch, k22Launch, h0, L0, s0]
                    exact this.symm.trans hros
                  | succ idx' =>
                    cases idx' with
                    | zero =>
                      have h0 : 0 < P.numRanks := hR
                      have : l.roster (.phase ⟨0, [bx]⟩ 1) = l0.roster (.phase ⟨0, [bx]⟩ 1) := by
                        simp [l, l0, k22MultiRankLaunch, k22Launch, h0, L0, s0]
                      exact this.symm.trans hros
                    | succ _ => simp [l, k22MultiRankLaunch] at hros
            | _ => simp [counterHasRank] at hcR
          exact .single ⟨xw, xv, hxw, hxv, hwv, Or.inr (Or.inl
            ⟨c, a, b, m1, m2, members, k0, hcBar, hros0, hnd, ha, hb, hinit, hk0, hwv,
             hsrc, hdst, honly, harrs, hpairs⟩)⟩
        · exact absurd hdel ((hhist_g xv hxv_mem).2.2.1 _ _ _)
        · have hm0 : m0 = .plain := ((hhist_g xw hxw_mem).2.2.2.2.2 rel.1 rel.2 hrel).2.2 c m0 hrelOf hrf.2.2
          subst hm0; exact absurd hsync (not_syncEdge_of_plain (c := c) (Or.inl hrelOf))
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbm, _, _, hnotbar, _⟩ := hcnt
          rw [hxw] at hsrc; simp at hsrc
          exact absurd (((hhist_g xw hxw_mem).2.2.2.2.2 _ _ hsrc).1 _ hbm).2 hnotbar
        · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbarc
          rw [hxw] at hdel; exact absurd (Option.some.inj hdel) ((hhist_g xw hxw_mem).2.2.1 _ _ _)
        · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hquiet
          rw [hxw] at hdel; exact absurd (Option.some.inj hdel) ((hhist_g xw hxw_mem).2.2.1 _ _ _)
      exact ih.trans hstep
  exact hnoHB0 (hDown hHB_all)

end MultiRankK22

/-! ## 2. Multi-Channel Repaired K23, K24, and K27 S4 Launches (`DL-97` Gap 1 Closure) -/

section MultiChannelNotify

/-! ### 2.0 Shared Multi-Channel Address & Barrier-Roster Helpers -/

/-- Multi-channel notify control address selector (`slot ∈ Fin 4` selects `channel_start_offset`,
`channel_end_offset`, `channel_head_idx`, or `channel_tail_idx` on destination rank `d`). -/
def extCtrlAddr (c s d : Nat) (slot : Fin 4) : Addr :=
  match slot with
  | ⟨0, _⟩ => chStartOff c s d
  | ⟨1, _⟩ => chEndOff c s d
  | ⟨2, _⟩ => chHeadAddr c s d
  | ⟨3, _⟩ => chTailAddr c s d

/-- Region classifier for the 4 multi-channel notify control regions. -/
def IsExtCtrlRegion (reg : VeriTile.Triton.RegionName) : Prop :=
  reg = "channel_start_offset" ∨ reg = "channel_end_offset" ∨
  reg = "channel_head_idx" ∨ reg = "channel_tail_idx"

theorem extCtrlAddr_space (c s d : Nat) (slot : Fin 4) :
    (extCtrlAddr c s d slot).space = .global d := by
  fin_cases slot <;> rfl

theorem extCtrlAddr_region (c s d : Nat) (slot : Fin 4) :
    IsExtCtrlRegion (extCtrlAddr c s d slot).region := by
  fin_cases slot <;> simp [extCtrlAddr, IsExtCtrlRegion, chStartOff, chEndOff, chHeadAddr, chTailAddr]

theorem extCtrlAddr_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat} {sl₁ sl₂ : Fin 4}
    (h : extCtrlAddr c₁ s₁ d₁ sl₁ = extCtrlAddr c₂ s₂ d₂ sl₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ sl₁ = sl₂ := by
  fin_cases sl₁ <;> fin_cases sl₂ <;>
    simp [extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr] at h
  · exact ⟨h.2.1, h.2.2, h.1, rfl⟩
  · exact ⟨h.2.1, h.2.2, h.1, rfl⟩
  · exact ⟨h.2.1, h.2.2, h.1, rfl⟩
  · exact ⟨h.2.1, h.2.2, h.1, rfl⟩

theorem extCtrlAddr_ne_perRankBuf (c s d : Nat) (slot : Fin 4) (s' d' : Nat) :
    extCtrlAddr c s d slot ≠ perRankBufAddr s' d' := by
  intro h
  have hr := congrArg Addr.region h
  fin_cases slot <;>
    simp [extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr, perRankBufAddr] at hr

theorem extCtrlAddr_ne_rankPrefix (c s d : Nat) (slot : Fin 4) (s' d' : Nat) :
    extCtrlAddr c s d slot ≠ rankPrefixAddr s' d' := by
  intro h
  have hr := congrArg Addr.region h
  fin_cases slot <;>
    simp [extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr, rankPrefixAddr] at hr

private theorem extCtrlIdx_decode {numChannels numRanks c s : Nat} (hc : c < numChannels)
    (hs : s < numRanks) (slot : Fin 4) :
    let idx := (c * numRanks + s) * 4 + slot.val
    idx < 4 * numChannels * numRanks ∧
    idx % 4 = slot.val ∧
    (idx / 4) / numRanks = c ∧
    (idx / 4) % numRanks = s := by
  have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) hs
  have h1 : (c * numRanks + s) * 4 + slot.val < 4 * numChannels * numRanks := by
    have hmul : c * numRanks + s < numChannels * numRanks := by
      have : (c + 1) * numRanks ≤ numChannels * numRanks := Nat.mul_le_mul_right _ hc
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have h4 : ((c * numRanks + s) + 1) * 4 ≤ (numChannels * numRanks) * 4 :=
      Nat.mul_le_mul_right 4 hmul
    rw [Nat.add_mul, Nat.one_mul] at h4
    have hcomm : 4 * numChannels * numRanks = numChannels * numRanks * 4 := by
      rw [Nat.mul_assoc, Nat.mul_comm 4]
    have hlt := slot.isLt
    omega
  have hmod4 : ((c * numRanks + s) * 4 + slot.val) % 4 = slot.val := by
    rw [Nat.mul_comm (c * numRanks + s) 4, Nat.mul_add_mod, Nat.mod_eq_of_lt slot.isLt]
  have hdiv4 : ((c * numRanks + s) * 4 + slot.val) / 4 = c * numRanks + s := by
    rw [Nat.mul_comm (c * numRanks + s) 4, Nat.mul_add_div (by omega),
      Nat.div_eq_of_lt slot.isLt, Nat.add_zero]
  have hdivR : (c * numRanks + s) / numRanks = c := by
    rw [Nat.mul_comm c numRanks, Nat.mul_add_div hnr, Nat.div_eq_of_lt hs, Nat.add_zero]
  have hmodR : (c * numRanks + s) % numRanks = s := by
    rw [Nat.mul_comm c numRanks, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
  exact ⟨h1, hmod4, by rw [hdiv4, hdivR], by rw [hdiv4, hmodR]⟩

private theorem extPairIdx_decode {A B a b : Nat} (ha : a < A) (hb : b < B) :
    let idx := a * B + b
    idx < A * B ∧ idx / B = a ∧ idx % B = b := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  have h1 : a * B + b < A * B := by
    have : (a + 1) * B ≤ A * B := Nat.mul_le_mul_right B ha
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hdiv : (a * B + b) / B = a := by
    rw [Nat.mul_comm a B, Nat.mul_add_div hB, Nat.div_eq_of_lt hb, Nat.add_zero]
  have hmod : (a * B + b) % B = b := by
    rw [Nat.mul_comm a B, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
  exact ⟨h1, hdiv, hmod⟩

private theorem barrierTraceOf_filter_actor (who : Agent) (tr : Trace) :
    barrierTraceOf who (tr.filter fun y => decide (y.1 = who)) = barrierTraceOf who tr := by
  unfold barrierTraceOf
  rw [List.filter_filter]
  apply List.filter_congr
  intro x _
  by_cases h : x.1 = who <;> simp [h]

private theorem arrivals_filter_actor (who : Agent) (c : Counter) (tr : Trace) :
    Trace.arrivals (tr.filter fun y => decide (y.1 = who)) who c = Trace.arrivals tr who c := by
  unfold Trace.arrivals
  rw [List.countP_filter]
  apply List.countP_congr
  intro x _
  by_cases h : x.1 = who <;> simp [h]

/-- Reusable multi-actor `RosterDiscipline` theorem: if every actor in `tr` belongs to
`notifyRoster numRanks`, every barrier event uses `notifyBarrierCounter` with `.atomic .sys .release`
bumps and `acq` waits, and each rank `r`'s `barrierTraceOf` matches `expectedTwoRoundBar` at some
`st ≤ 4`, then `RosterDiscipline l tr` holds. -/
private theorem rosterDiscipline_of_all_ranks_expectedTwoRoundBar
    {P : Type} {l : Launch P} {tr : Trace} {numRanks : Nat} {acq : Mode}
    (hroster : l.roster notifyBarrierCounter = some (notifyRoster numRanks))
    (hinit : l.initialCount notifyBarrierCounter = 0)
    (honly : ∀ x ∈ tr,
      x.1 ∈ notifyRoster numRanks ∧
      (∀ b, x.2.bump? = some b → b.counter.IsBarrier →
        b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
      (∀ c cmp n m, x.2 = .wait c cmp n m → c.IsBarrier →
        c = notifyBarrierCounter ∧ cmp = .ge ∧ m = acq))
    (hbar : ∀ r : Fin numRanks, ∃ st ≤ 4,
      barrierTraceOf (notifyAgent r) tr = expectedTwoRoundBar numRanks acq (notifyAgent r) st) :
    RosterDiscipline l tr := by
  intro pre x post heq c hbarC
  have hx_mem : x ∈ tr := by rw [heq]; simp
  obtain ⟨hwho_mem, hb_only, hw_only⟩ := honly x hx_mem
  obtain ⟨r, hr_eq⟩ := of_mem_notifyRoster hwho_mem
  obtain ⟨st, hst, hbar_r⟩ := hbar r
  let tr_r := tr.filter fun y => decide (y.1 = notifyAgent r)
  have hdisc_r : RosterDiscipline l tr_r :=
    rosterDiscipline_of_expectedTwoRoundBar hroster hinit (mem_notifyRoster r)
      (fun y hy => by simpa [tr_r] using (List.mem_filter.mp hy).2)
      (fun y hy => let h := honly y (List.mem_filter.mp hy).1; ⟨h.2.1, h.2.2⟩)
      (by simpa [tr_r] using (barrierTraceOf_filter_actor (notifyAgent r) tr).trans hbar_r)
      hst
  have heq_r : tr_r = (pre.filter fun y => decide (y.1 = notifyAgent r)) ++
      x :: (post.filter fun y => decide (y.1 = notifyAgent r)) := by
    simp [tr_r, heq, List.filter_append, hr_eq]
  have hsub := hdisc_r _ x _ heq_r c hbarC
  refine ⟨?_, ?_⟩
  · intro b hb hc
    obtain ⟨members, m, hros, hnd, hini, hmem, hbeq, hprev⟩ := hsub.1 b hb hc
    refine ⟨members, m, hros, hnd, hini, hmem, hbeq, ?_⟩
    rw [hr_eq, arrivals_filter_actor] at hprev
    rw [hr_eq]
    rcases hprev with h0 | ⟨m', hm'⟩
    · exact Or.inl h0
    · exact Or.inr ⟨m', (List.mem_filter.mp hm').1⟩
  · intro cmp n m ms hw hros
    obtain ⟨hmem, hcmp, hpos, hn⟩ := hsub.2 cmp n m ms hw hros
    rw [hr_eq, arrivals_filter_actor] at hpos hn
    rw [hr_eq] at hmem ⊢
    exact ⟨hmem, hcmp, hpos, hn⟩

private theorem notify_accessible_global (symm : Bool) (r : Rank) (reg : VeriTile.Triton.RegionName)
    (off : Nat) (a : Agent) (h : symm = Bool.true ∨ a.rankOf = r) :
    AccessibleAt (fun _ => symm) a ⟨.global r, reg, off⟩ := by
  refine ⟨accessible_global a r, ?_⟩
  rcases h with rfl | hown
  · exact Or.inr rfl
  · exact Or.inl hown.symm

private theorem accessibleBy_notify_access (symm : Bool) (ak : AccessKind) (r : Rank)
    (reg : VeriTile.Triton.RegionName) (off : Nat) (m : Mode) (a : Agent)
    (h : symm = Bool.true ∨ a.rankOf = r) :
    (Event.access ak ⟨.global r, reg, off⟩ m).AccessibleBy (fun _ => symm) a := by
  intro _ _ _ hmem
  simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨-, rfl, -⟩ := hmem
  exact notify_accessible_global symm r reg off a h

private theorem accessibleBy_notify_bump (symm : Bool) (op : SignalOp) (amt : Nat) (m : Mode)
    (a : Agent) :
    (Event.bump ⟨notifyBarrierCounter, op, amt, m⟩).AccessibleBy (fun _ => symm) a := by
  intro _ _ _ hmem
  simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hmem

private theorem accessibleBy_notify_wait (symm : Bool) (cmp : Cmp) (n : Nat) (m : Mode)
    (a : Agent) :
    (Event.wait notifyBarrierCounter cmp n m).AccessibleBy (fun _ => symm) a := by
  intro _ _ _ hmem
  simp [Event.accesses, notifyBarrierCounter] at hmem

/-! ### 2.1 Multi-Channel Repaired K23 (`notify_dispatch_main`, arbitrary `numChannels ≥ 1`) -/

/-- Control-flow states for multi-channel K23 (`notify_dispatch_main`, `DD:22–103`) across
arbitrary `numRanks`, `numChannels ≥ 1`, and `numTokens`. -/
inductive ExtK23PC where
  | zeroCtrl (idx : Nat)
  | writePerRank (peer : Nat)
  | bar1Arrive
  | bar1Wait
  | readPrefix (src acc : Nat)
  | writePrefix (src acc : Nat)
  | bar2Arrive
  | bar2Wait
  | done
  deriving DecidableEq, Repr

/-- Barrier progress stage (`0..4`) of an `ExtK23PC` matching `expectedTwoRoundBar`. -/
def extK23BarStage : ExtK23PC → Nat
  | .zeroCtrl _ => 0
  | .writePerRank _ => 0
  | .bar1Arrive => 0
  | .bar1Wait => 1
  | .readPrefix _ _ => 2
  | .writePrefix _ _ => 2
  | .bar2Arrive => 2
  | .bar2Wait => 3
  | .done => 4

/-- Step function for multi-channel K23 block `0` (`notify_dispatch_main`, `DD:22–103`;
`bx >= 1` `channel_prefix_matrix` computation is unmodelled):
1. Zeroes all `4 * numChannels * numRanks` rank-local channel control slots (`channel_start_offset`,
   `channel_end_offset`, `channel_head_idx`, `channel_tail_idx`) on rank `r`;
2. Writes `count R r peer` to `per_rank_buffer[r]` on every `peer < numRanks` (`DD:67`);
3. Executes `T.barrier_blocks` round 1 (`DD:70`) with exit mode `v.barrierExitMode`;
4. Reads `per_rank_buffer[src]` for every `src < numRanks`, accumulates inclusive prefix sums, and
   writes `rank_prefix_matrix[src]` on rank `r` (`DD:72–97`);
5. Executes `T.barrier_blocks` round 2 (`DD:101`) with exit mode `v.barrierExitMode`.

Model-order note: step 1 (`zeroCtrl`) runs before `writePerRank` and barrier 1, whereas pinned
`DD:22–103` and single-channel `NotifyRepairContract.k23Next` clear those four control regions
after `writePrefix` and before barrier 2. Because the four control regions are rank-local and no
other K23 step reads or writes them, this reorder is state-neutral and preserves every final cell
and postcondition. -/
def extK23Next {numRanks numTokens : Nat} (numChannels : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (r : Fin numRanks) :
    ExtK23PC → Next ExtK23PC
  | .zeroCtrl idx =>
    if idx < 4 * numChannels * numRanks then
      let slot : Fin 4 := ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
      let rem := idx / 4
      let c := rem / numRanks
      let s := rem % numRanks
      let nxt := if idx + 1 < 4 * numChannels * numRanks then .zeroCtrl (idx + 1) else .writePerRank 0
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (extCtrlAddr c s r.val slot) .plain
          data := .store (.of .nat 0) }
        [] (fun _ => nxt)
    else .finish
  | .writePerRank peer =>
    if h : peer < numRanks then
      let nxt := if peer + 1 < numRanks then .writePerRank (peer + 1) else .bar1Arrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (perRankBufAddr r.val peer) .plain
          data := .store (.of .nat (count R r ⟨peer, h⟩)) }
        [] (fun _ => nxt)
    else .finish
  | .bar1Arrive =>
    .emitGroup
      { actor := notifyAgent r
        event := .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ }
      [] (fun _ => .bar1Wait)
  | .bar1Wait =>
    .emitGroup
      { actor := notifyAgent r
        event := .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode }
      [] (fun _ => .readPrefix 0 0)
  | .readPrefix src acc =>
    if src < numRanks then
      .emitGroup
        { actor := notifyAgent r
          event := .access .load (perRankBufAddr src r.val) .plain }
        [] (fun vs =>
          let cnt := ((vs.head?.join.bind (fun c => c.readAs .nat)).getD 0)
          .writePrefix src (acc + cnt))
    else .finish
  | .writePrefix src acc =>
    if src < numRanks then
      let nxt := if src + 1 < numRanks then .readPrefix (src + 1) acc else .bar2Arrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (rankPrefixAddr src r.val) .plain
          data := .store (.of .nat acc) }
        [] (fun _ => nxt)
    else .finish
  | .bar2Arrive =>
    .emitGroup
      { actor := notifyAgent r
        event := .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ }
      [] (fun _ => .bar2Wait)
  | .bar2Wait =>
    .emitGroup
      { actor := notifyAgent r
        event := .wait notifyBarrierCounter .ge (2 * numRanks) v.barrierExitMode }
      [] (fun _ => .done)
  | .done => .finish

/-- UNSIGNED. **Multi-channel Repaired K23 S4 Launch (`notify_dispatch_main`):** generalizes
`NotifyRepairContract.repairedK23Launch` to arbitrary `numChannels ≥ 1`. -/
def repairedExtK23Launch (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant := repairedNotifyVariant) :
    Launch ExtK23PC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        match notifyRank? numRanks a with
        | some r => extK23Next numChannels R v r pc
        | none => .finish }
  start a :=
    match notifyRank? numRanks a with
    | some _ => some (if 0 < numChannels then .zeroCtrl 0 else .writePerRank 0)
    | none => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (notifyRoster numRanks) else none
  cells := notifyCellWrites

theorem repairedExtK23_barrier_matches_lower (numRanks : Nat)
    (hRanks : 0 < numRanks) (args : Primitive.Args) :
    repairedBarrierBlocksLower { args with key := 0, epoch := 1, count := numRanks } =
      some (.barrier
        (.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)
        (.wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire))
        Bool.false) ∧
    repairedBarrierBlocksLower { args with key := 0, epoch := 2, count := numRanks } =
      some (.barrier
        (.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)
        (.wait notifyBarrierCounter .ge (2 * numRanks) (.atomic .sys .acquire))
        Bool.false) :=
  ⟨repairedBarrierBlocks_lower_eq { args with key := 0, epoch := 1, count := numRanks } (by dsimp; omega) hRanks,
   repairedBarrierBlocks_lower_eq { args with key := 0, epoch := 2, count := numRanks } (by dsimp; omega) hRanks⟩

/-- Region predicate for addresses written by `repairedExtK23Launch`. -/
def IsExtK23WrittenRegion (reg : VeriTile.Triton.RegionName) : Prop :=
  IsExtCtrlRegion reg ∨ reg = "per_rank_buffer" ∨ reg = "rank_prefix_matrix"

/-- Exact postcondition of `repairedExtK23Launch` for all complete runs:
all `4 * numChannels * numRanks` channel control slots zeroed, all `rank_prefix_matrix` entries
equal to `endOffset R s d`, `numRanks` preserved, and full frame preservation outside
`IsExtK23WrittenRegion`. -/
def ExtK23Post (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState) (f : Config ExtK23PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks) (slot : Fin 4),
    f.mem.cell (extCtrlAddr c.val s.val d.val slot) = .of .nat 0) ∧
  (∀ (s d : Fin numRanks),
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (endOffset R s d)) ∧
  (∀ p, ¬ IsExtK23WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

private theorem repairedExtK23_singleton (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) :
    SingletonLaunch (repairedExtK23Launch numRanks numChannels numTokens R v) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    dsimp only [repairedExtK23Launch] at hnx
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hnx
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      simp only [hr] at hnx
      cases pc with
      | zeroCtrl idx =>
        dsimp only [extK23Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | writePerRank peer =>
        dsimp only [extK23Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | bar1Arrive => cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
      | bar1Wait => cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
      | readPrefix src acc =>
        dsimp only [extK23Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | writePrefix src acc =>
        dsimp only [extK23Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | bar2Arrive => cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
      | bar2Wait => cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
      | done => cases hnx
  grid a c hstart hcta := by
    dsimp only [repairedExtK23Launch] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hstart
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha; simp [notifyAgent, Agent.cta?] at hcta; subst hcta; rfl
  cells_eq := rfl

/-- `extK23Next` is strictly injective on all emitting PCs: matching `.emitGroup h t k` fixes `pc` uniquely. -/
private theorem extK23Next_emit_inj {numRanks numChannels numTokens : Nat}
    {R : MoERouting numRanks numTokens} {v : NotifyVariant} {r : Fin numRanks}
    {pc₁ pc₂ : ExtK23PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtK23PC}
    (h1 : extK23Next numChannels R v r pc₁ = .emitGroup h t k)
    (h2 : extK23Next numChannels R v r pc₂ = .emitGroup h t k) :
    pc₁ = pc₂ := by
  have heq : extK23Next numChannels R v r pc₁ = extK23Next numChannels R v r pc₂ := h1.trans h2.symm
  cases pc₁ with
  | zeroCtrl idx₁ =>
    dsimp only [extK23Next] at h1 heq
    split at h1; swap; cases h1
    rename_i hlt₁
    rw [if_pos hlt₁] at heq
    cases pc₂ with
    | zeroCtrl idx₂ =>
      dsimp only [extK23Next] at h2 heq
      split at h2; swap; cases h2
      rename_i hlt₂
      rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      obtain ⟨hc, hs, -, hsl⟩ := extCtrlAddr_inj heq.1.2.1.2.1
      have hmod : idx₁ % 4 = idx₂ % 4 := congrArg Fin.val hsl
      have hq : idx₁ / 4 = idx₂ / 4 := by
        rw [← Nat.div_add_mod (idx₁ / 4) numRanks, ← Nat.div_add_mod (idx₂ / 4) numRanks, hc, hs]
      exact congrArg ExtK23PC.zeroCtrl (by omega)
    | writePerRank peer₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [dif_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact absurd heq.1.2.1.2.1 (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
    | writePrefix src₂ acc₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact absurd heq.1.2.1.2.1 (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
    | readPrefix src₂ acc₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq; simp at heq
    | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait | done => simp at heq
  | writePerRank peer₁ =>
    dsimp only [extK23Next] at h1 heq
    split at h1; swap; cases h1
    rename_i hlt₁
    rw [dif_pos hlt₁] at heq
    cases pc₂ with
    | zeroCtrl idx₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact absurd heq.1.2.1.2.1.symm (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
    | writePerRank peer₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [dif_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact congrArg ExtK23PC.writePerRank (perRankBufAddr_inj heq.1.2.1.2.1).2
    | writePrefix src₂ acc₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact absurd heq.1.2.1.2.1.symm (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
    | readPrefix src₂ acc₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq; simp at heq
    | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait | done => simp at heq
  | bar1Arrive =>
    cases pc₂ with
    | bar1Arrive => rfl
    | bar2Arrive =>
      simp only [extK23Next, Next.emitGroup.injEq] at heq
      have hfun := congrFun heq.2.2 []; cases hfun
    | zeroCtrl _ | writePerRank _ | readPrefix _ _ | writePrefix _ _ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; simp [hlt₂] at heq
    | bar1Wait | bar2Wait | done => simp [extK23Next] at heq
  | bar1Wait =>
    cases pc₂ with
    | bar1Wait => rfl
    | bar2Wait =>
      simp only [extK23Next, Next.emitGroup.injEq] at heq
      have hfun := congrFun heq.2.2 []; cases hfun
    | zeroCtrl _ | writePerRank _ | readPrefix _ _ | writePrefix _ _ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; simp [hlt₂] at heq
    | bar1Arrive | bar2Arrive | done => simp [extK23Next] at heq
  | readPrefix src₁ acc₁ =>
    dsimp only [extK23Next] at h1 heq
    split at h1; swap; cases h1
    rename_i hlt₁; rw [if_pos hlt₁] at heq
    cases pc₂ with
    | readPrefix src₂ acc₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      have hs : src₁ = src₂ := (perRankBufAddr_inj heq.1.2.1.2.1).1
      subst hs
      have hfun := congrFun heq.2.2 [none]
      simp only [List.head?_cons, Option.join, ExtK23PC.writePrefix.injEq] at hfun
      exact congrArg (ExtK23PC.readPrefix src₁) hfun.2
    | zeroCtrl _ | writePerRank _ | writePrefix _ _ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; simp [hlt₂] at heq
    | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait | done => simp at heq
  | writePrefix src₁ acc₁ =>
    dsimp only [extK23Next] at h1 heq
    split at h1; swap; cases h1
    rename_i hlt₁; rw [if_pos hlt₁] at heq
    cases pc₂ with
    | zeroCtrl idx₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact absurd heq.1.2.1.2.1.symm (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
    | writePerRank peer₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [dif_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      exact absurd heq.1.2.1.2.1 (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
    | writePrefix src₂ acc₂ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; rw [if_pos hlt₂] at heq
      simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq] at heq
      have hs : src₁ = src₂ := (rankPrefixAddr_inj heq.1.2.1.2.1).1
      have ha : acc₁ = acc₂ := by
        have hd := heq.1.2.2
        simp only [AccessValue.store.injEq] at hd
        have hread := congrArg (fun c => (c.readAs .nat).getD 0) hd
        simpa [MemCell.readAs_of_same] using hread
      rw [hs, ha]
    | readPrefix _ _ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; simp [hlt₂] at heq
    | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait | done => simp at heq
  | bar2Arrive =>
    cases pc₂ with
    | bar2Arrive => rfl
    | bar1Arrive =>
      simp only [extK23Next, Next.emitGroup.injEq] at heq
      have hfun := congrFun heq.2.2 []; cases hfun
    | zeroCtrl _ | writePerRank _ | readPrefix _ _ | writePrefix _ _ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; simp [hlt₂] at heq
    | bar1Wait | bar2Wait | done => simp [extK23Next] at heq
  | bar2Wait =>
    cases pc₂ with
    | bar2Wait => rfl
    | bar1Wait =>
      simp only [extK23Next, Next.emitGroup.injEq] at heq
      have hfun := congrFun heq.2.2 []; cases hfun
    | zeroCtrl _ | writePerRank _ | readPrefix _ _ | writePrefix _ _ =>
      dsimp only [extK23Next] at h2 heq; split at h2; swap; cases h2
      rename_i hlt₂; simp [hlt₂] at heq
    | bar1Arrive | bar2Arrive | done => simp [extK23Next] at heq
  | done => simp [extK23Next] at h1

private theorem repairedExtK23_no_complete (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (σ₀ : DistState)
    {sched : Schedule} {f : Config ExtK23PC}
    (run : Run (repairedExtK23Launch numRanks numChannels numTokens R v)
      ((repairedExtK23Launch numRanks numChannels numTokens R v).initial σ₀) sched f) :
    ∀ o ∈ f.history, ∀ a tr, o.event? ≠ some (a, .complete tr) := by
  let sl := repairedExtK23_singleton numRanks numChannels numTokens R v
  have hgo : ∀ {cs : Schedule} {s : Config ExtK23PC},
      Run (repairedExtK23Launch numRanks numChannels numTokens R v)
        ((repairedExtK23Launch numRanks numChannels numTokens R v).initial σ₀) cs s →
      (∀ o ∈ s.history, ∀ a tr, o.event? ≠ some (a, .complete tr)) ∧
      (∀ a h t k, s.pc a = some (.waiting h t k) → ∀ tr, h.event ≠ .complete tr) := by
    intro cs s rs
    refine Run.induction_snoc (fun s =>
        (∀ o ∈ s.history, ∀ a tr, o.event? ≠ some (a, .complete tr)) ∧
        (∀ a h t k, s.pc a = some (.waiting h t k) → ∀ tr, h.event ≠ .complete tr))
      ⟨fun _ ho => by simp [Launch.initial] at ho,
       fun a _ _ _ hpc => by cases hs : (repairedExtK23Launch numRanks numChannels numTokens R v).start a <;> simp [Launch.initial, hs] at hpc⟩
      ?_ rs
    intro _ s' _ _ r_s ⟨hh, hw⟩ mv
    cases mv with
    | @segment a pc seg _ atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      refine ⟨fun o ho a' tr heo => ?_, fun b h0 t0 k0 hpc tr => ?_⟩
      · simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hh o ho a' tr heo
        · simp [Occurrence.event?] at heo
      · by_cases hb : b = a
        · subst hb
          simp only [Function.update_self, repairedExtK23Launch] at hpc
          cases hr : notifyRank? numRanks b with
          | none => simp [hr, Next.cursor] at hpc
          | some r =>
            simp only [hr] at hpc
            cases hnx : extK23Next numChannels R v r pc with
            | finish => simp [hnx, Next.cursor] at hpc
            | emitGroup h1 t1 k1 =>
              simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
              obtain ⟨rfl, -, -⟩ := hpc
              cases pc with
              | zeroCtrl idx =>
                simp only [extK23Next] at hnx; split at hnx
                · obtain ⟨rfl, -, -⟩ := hnx; intro h; cases h
                · cases hnx
              | writePerRank peer =>
                simp only [extK23Next] at hnx; split at hnx
                · obtain ⟨rfl, -, -⟩ := hnx; intro h; cases h
                · cases hnx
              | readPrefix src acc =>
                simp only [extK23Next] at hnx; split at hnx
                · obtain ⟨rfl, -, -⟩ := hnx; intro h; cases h
                · cases hnx
              | writePrefix src acc =>
                simp only [extK23Next] at hnx; split at hnx
                · obtain ⟨rfl, -, -⟩ := hnx; intro h; cases h
                · cases hnx
              | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait =>
                simp only [extK23Next, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, -⟩ := hnx; intro h; cases h
              | done => simp [extK23Next] at hnx
        · simp only [Function.update_of_ne hb] at hpc; exact hw b h0 t0 k0 hpc tr
    | @fire a h' t' k' _ _ atPC _ hevs =>
      obtain ⟨hact, rfl, -⟩ := (sl.run_invariants r_s).2.2.2 a h' t' k' atPC
      cases hevs with
      | cons _ _ _ _ hrest =>
        cases hrest
        refine ⟨fun o ho a' tr heo => ?_, fun b h0 t0 k0 hpc tr => ?_⟩
        · simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hh o ho a' tr heo
          · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
            exact hw a h' [] k' atPC tr heo.2
        · by_cases hb : b = a
          · subst hb; simp at hpc
          · simp only [Function.update_of_ne hb] at hpc; exact hw b h0 t0 k0 hpc tr
    | deliver hout _ _ _ _ _ _ => rw [sl.no_pending r_s] at hout; simp at hout
  exact (hgo run).1

/-- Helper predicate: PC validity bounds for `extK23Next`. -/
private abbrev extK23PCValid (numRanks numChannels : Nat) : ExtK23PC → Prop
  | .zeroCtrl idx => idx < 4 * numChannels * numRanks
  | .writePerRank peer => peer < numRanks
  | .bar1Arrive => True
  | .bar1Wait => True
  | .readPrefix src _ => src < numRanks
  | .writePrefix src _ => src < numRanks
  | .bar2Arrive => True
  | .bar2Wait => True
  | .done => True

/-- Helper predicate: non-barrier event classification for `repairedExtK23Launch` history entries. -/
private def extK23EventClass (numRanks : Nat) (v : NotifyVariant) (h : History) (idx : Nat)
    (a : Agent) (e : Event) : Prop :=
  (∃ r : Fin numRanks, a = notifyAgent r) ∧
  (∀ b, e.bump? = some b → b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
  (∀ c cmp n m, e = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
  (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
  (∀ ak p m, (ak, p, m) ∈ e.accesses →
    m = .plain ∧
    (∃ r : Fin numRanks, a = notifyAgent r ∧
      ((ak = .store ∧ ∃ c s slot, p = extCtrlAddr c s r.val slot) ∨
       (ak = .store ∧ (∃ d : Fin numRanks, p = perRankBufAddr r.val d.val) ∧
         Trace.arrivals ((h.take idx).filterMap Occurrence.event?) (notifyAgent r) notifyBarrierCounter = 0) ∨
       (ak = .load ∧ (∃ s : Fin numRanks, p = perRankBufAddr s.val r.val) ∧
         ∃ jw < idx, (h[jw]? >>= Occurrence.event?) =
           some (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)) ∨
       (ak = .store ∧ ∃ s : Fin numRanks, p = rankPrefixAddr s.val r.val))))

private theorem extK23EventClass_extend {numRanks : Nat} {v : NotifyVariant} {h : History}
    {o : Occurrence} {idx : Nat} {a : Agent} {e : Event}
    (hlt : idx < h.length) (hc : extK23EventClass numRanks v h idx a e) :
    extK23EventClass numRanks v (h ++ [o]) idx a e := by
  obtain ⟨hr, hb, hw, hrel, hacc⟩ := hc
  refine ⟨hr, hb, hw, hrel, fun ak p m hmem => ?_⟩
  obtain ⟨hm, r, ha, hcases⟩ := hacc ak p m hmem
  refine ⟨hm, r, ha, ?_⟩
  rcases hcases with h1 | ⟨hd, harr⟩ | ⟨hs, jw, hjw, hwait⟩ | h4
  · exact Or.inl h1
  · exact Or.inr (Or.inl ⟨hd, by rw [List.take_append_of_le_length (Nat.le_of_lt hlt)]; exact harr⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨hs, jw, hjw, by rw [List.getElem?_append_left (by omega)]; exact hwait⟩))
  · exact Or.inr (Or.inr (Or.inr h4))

/-- Structural invariant for `repairedExtK23Launch` (no memory-value circularity):
tracks PC validity, exact `barrierTraceOf = expectedTwoRoundBar`, non-barrier event classification,
and frame preservation outside `IsExtK23WrittenRegion`. -/
private def extK23StructInv (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (σ₀ : DistState)
    (f : Config ExtK23PC) : Prop :=
  (∀ a, notifyRank? numRanks a = none → f.pc a = none) ∧
  (∀ r : Fin numRanks,
    match f.pc (notifyAgent r) with
    | some (.ready pc) =>
      extK23PCValid numRanks numChannels pc ∧
      barrierTraceOf (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK23BarStage pc)
    | some (.waiting h t k) =>
      ∃ pc, extK23Next numChannels R v r pc = .emitGroup h t k ∧
        extK23PCValid numRanks numChannels pc ∧
        barrierTraceOf (notifyAgent r) f.trace =
          expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK23BarStage pc)
    | none =>
      barrierTraceOf (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) 4) ∧
  (∀ i (o : Occurrence) a e, f.history[i]? = some o → o.event? = some (a, e) →
    extK23EventClass numRanks v f.history i a e) ∧
  (∀ p, ¬ IsExtK23WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

private theorem extK23StructInv_of_run (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (σ₀ : DistState)
    {sched : Schedule} {f : Config ExtK23PC}
    (run : Run (repairedExtK23Launch numRanks numChannels numTokens R v)
      ((repairedExtK23Launch numRanks numChannels numTokens R v).initial σ₀) sched f) :
    extK23StructInv numRanks numChannels numTokens R v σ₀ f := by
  let l := repairedExtK23Launch numRanks numChannels numTokens R v
  have sl := repairedExtK23_singleton numRanks numChannels numTokens R v
  refine Run.induction_snoc (extK23StructInv numRanks numChannels numTokens R v σ₀) ?_ ?_ run
  · refine ⟨fun a ha => by simp [repairedExtK23Launch, Launch.initial, ha], fun r => ?_,
      fun i _ _ _ hi => by simp [Launch.initial] at hi, fun _ _ => rfl⟩
    simp only [repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent, barrierTraceOf]
    by_cases hc : 0 < numChannels
    · simp only [hc, ↓reduceIte, Option.map_some, extK23PCValid, extK23BarStage, expectedTwoRoundBar,
        List.take_zero]
      have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
      exact ⟨Nat.mul_pos (Nat.mul_pos (by omega) hc) hnr, rfl⟩
    · simp only [hc, ↓reduceIte, Option.map_some, extK23PCValid, extK23BarStage, expectedTwoRoundBar,
        List.take_zero]
      exact ⟨Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt, rfl⟩
  · intro cs s u ch r_s ⟨hnone, hrpc, hhist, hframe⟩ mv
    have hinv_sl := sl.run_invariants r_s
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
      obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha
      have hsr := hrpc r; rw [atPC] at hsr
      obtain ⟨hval, hbar⟩ := hsr
      have htr_eq : ({ s with
          history := s.history ++ [Occurrence.segment (notifyAgent r) ((idleSegment (notifyAgent r)).reads s.mem) ((idleSegment (notifyAgent r)).writes s.mem)],
          pc := Function.update s.pc (notifyAgent r) ((l.program (notifyAgent r)).next pc s.mem).cursor } : Config ExtK23PC).trace =
          s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨fun b hb => ?_, fun r' => ?_, fun i o a' e hi heo => ?_, hframe⟩
      · have hba : b ≠ notifyAgent r := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
        simp [Function.update_of_ne hba, hnone b hb]
      · rw [htr_eq]
        by_cases hrr : r' = r
        · subst hrr
          simp only [Function.update_self, repairedExtK23Launch, notifyRank?_notifyAgent]
          cases hnx : extK23Next numChannels R v r' pc with
          | finish =>
            simp only [Next.cursor]
            cases pc with
            | zeroCtrl idx => simp [extK23Next, hval] at hnx
            | writePerRank peer => simp [extK23Next, hval] at hnx
            | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait => simp [extK23Next] at hnx
            | readPrefix src _ => simp [extK23Next, hval] at hnx
            | writePrefix src _ => simp [extK23Next, hval] at hnx
            | done => exact hbar
          | emitGroup h0 t0 k0 =>
            simp only [Next.cursor]
            exact ⟨pc, hnx, hval, hbar⟩
        · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne]
          exact hrpc r'
      · by_cases hi_lt : i < s.history.length
        · rw [List.getElem?_append_left hi_lt] at hi
          exact extK23EventClass_extend hi_lt (hhist i o a' e hi heo)
        · have heq : i = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
          subst heq
          rw [List.getElem?_append_right (Nat.le_refl _)] at hi
          simp at hi; subst hi; simp [Occurrence.event?] at heo
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, hni⟩ := hinv_sl.2.2.2 a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
        obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
        have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
        subst ha
        have hsr := hrpc r; rw [atPC] at hsr
        obtain ⟨pc, hnx, hval, hbar⟩ := hsr
        have htr_snoc : ({
            mem := mem, history := s.history ++ [.issued (notifyAgent r) h'], pending := pend,
            pc := Function.update s.pc (notifyAgent r) (some (.ready (k' [v_f]))) } : Config ExtK23PC).trace =
            s.trace ++ [(notifyAgent r, h'.event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
        -- Helper: frame & event properties by cases on `pc`
        have hnonbar_bar : ∀ (hnb : (∀ bm, h'.event.bump? = some bm → ¬ bm.counter.IsBarrier) ∧
            (∀ c cmp n m, h'.event = .wait c cmp n m → ¬ c.IsBarrier)),
            ∀ r' : Fin numRanks, barrierTraceOf (notifyAgent r') (s.trace ++ [(notifyAgent r, h'.event)]) =
              barrierTraceOf (notifyAgent r') s.trace :=
          fun hnb r' => barrierTraceOf_snoc_nonbar hnb
        have hbar_other : ∀ r' : Fin numRanks, r' ≠ r →
            barrierTraceOf (notifyAgent r') (s.trace ++ [(notifyAgent r, h'.event)]) =
              barrierTraceOf (notifyAgent r') s.trace :=
          fun r' hne => barrierTraceOf_snoc_ne (fun e => hne (notifyAgent_injective e).symm)
        have hstep_all :
            extK23PCValid numRanks numChannels (k' [v_f]) ∧
            barrierTraceOf (notifyAgent r) (s.trace ++ [(notifyAgent r, h'.event)]) =
              expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK23BarStage (k' [v_f])) ∧
            extK23EventClass numRanks v (s.history ++ [.issued (notifyAgent r) h']) s.history.length
              (notifyAgent r) h'.event ∧
            (∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p) := by
          cases pc with
          | zeroCtrl idx =>
            simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire
              intro q hq
              have hne : q ≠ extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ :=
                fun e => hq (Or.inl (e ▸ extCtrlAddr_region _ _ _ _))
              change (s.mem.putCell _ _).cell q = _
              rw [DistState.cell_putCell_ne _ hne, hframe q hq]
            refine ⟨?_, ?_, ?_, hmem⟩
            · split_ifs with hlt
              · exact hlt
              · exact Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
            · have hstg : extK23BarStage (if idx + 1 < 4 * numChannels * numRanks then .zeroCtrl (idx + 1) else .writePerRank 0) = 0 := by
                split_ifs <;> rfl
              rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel; exact hrel.2.2.symm),
                fun ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact ⟨rfl, r, rfl, Or.inl ⟨rfl, _, _, _, rfl⟩⟩
          | writePerRank peer =>
            simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire
              intro q hq
              have hne : q ≠ perRankBufAddr r.val peer := fun e => hq (Or.inr (Or.inl (by rw [e]; rfl)))
              change (s.mem.putCell _ _).cell q = _
              rw [DistState.cell_putCell_ne _ hne, hframe q hq]
            refine ⟨?_, ?_, ?_, hmem⟩
            · split_ifs with hlt <;> simp [extK23PCValid, hlt]
            · have hstg : extK23BarStage (if peer + 1 < numRanks then .writePerRank (peer + 1) else .bar1Arrive) = 0 := by
                split_ifs <;> rfl
              rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel; exact hrel.2.2.symm),
                fun ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              refine ⟨rfl, r, rfl, Or.inr (Or.inl ⟨rfl, ⟨⟨peer, hval⟩, rfl⟩, ?_⟩)⟩
              rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
              exact arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
          | bar1Arrive =>
            simp only [extK23Next, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire; exact hframe
            refine ⟨trivial, ?_, ?_, hmem⟩
            · dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩), hbar]
              rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simpa [Event.bump?] using hb.symm),
                (fun _ _ _ _ hw => by cases hw),
                (fun c _ hrel hnb => by
                  simp [Event.releaseOf?] at hrel
                  have hb : notifyBarrierCounter.IsBarrier := trivial
                  exact absurd (hrel.1 ▸ hb) hnb),
                (fun _ _ _ hacc => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hacc)⟩
          | bar1Wait =>
            simp only [extK23Next, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire; exact hframe
            refine ⟨r.isLt.trans_le' (Nat.zero_le _), ?_, ?_, hmem⟩
            · dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl⟩), hbar]
              rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb),
                (fun c cmp n m hw => by cases hw; exact ⟨rfl, rfl, rfl⟩),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel),
                (fun _ _ _ hacc => by simp [Event.accesses, notifyBarrierCounter] at hacc)⟩
          | readPrefix src acc =>
            simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire; exact hframe
            have hwait_mem : (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈
                s.history.filterMap Occurrence.event? := by
              have hm : (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈
                  barrierTraceOf (notifyAgent r) s.trace := by
                rw [hbar]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..)
              exact (List.mem_filter.mp hm).1
            obtain ⟨jw, hjw_lt, hjw_eq⟩ := exists_history_idx_of_trace_mem hwait_mem
            refine ⟨hval, ?_, ?_, hmem⟩
            · rw [barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?, AccessKind.writes] at hrel),
                fun ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              refine ⟨rfl, r, rfl, Or.inr (Or.inr (Or.inl ⟨rfl, ⟨⟨src, hval⟩, rfl⟩, jw, hjw_lt, ?_⟩))⟩
              rw [List.getElem?_append_left hjw_lt]; exact hjw_eq
          | writePrefix src acc =>
            simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire
              intro q hq
              have hne : q ≠ rankPrefixAddr src r.val := fun e => hq (Or.inr (Or.inr (by rw [e]; rfl)))
              change (s.mem.putCell _ _).cell q = _
              rw [DistState.cell_putCell_ne _ hne, hframe q hq]
            refine ⟨?_, ?_, ?_, hmem⟩
            · split_ifs with hlt <;> simp [extK23PCValid, hlt]
            · have hstg : extK23BarStage (if src + 1 < numRanks then .readPrefix (src + 1) acc else .bar2Arrive) = 2 := by
                split_ifs <;> rfl
              rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel; exact hrel.2.2.symm),
                fun ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact ⟨rfl, r, rfl, Or.inr (Or.inr (Or.inr ⟨rfl, ⟨src, hval⟩, rfl⟩))⟩
          | bar2Arrive =>
            simp only [extK23Next, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire; exact hframe
            refine ⟨trivial, ?_, ?_, hmem⟩
            · dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩), hbar]
              rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simpa [Event.bump?] using hb.symm),
                (fun _ _ _ _ hw => by cases hw),
                (fun c _ hrel hnb => by
                  simp [Event.releaseOf?] at hrel
                  have hb : notifyBarrierCounter.IsBarrier := trivial
                  exact absurd (hrel.1 ▸ hb) hnb),
                (fun _ _ _ hacc => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hacc)⟩
          | bar2Wait =>
            simp only [extK23Next, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            have hmem : ∀ p, ¬ IsExtK23WrittenRegion p.region → mem.cell p = σ₀.cell p := by
              cases hfire; exact hframe
            refine ⟨trivial, ?_, ?_, hmem⟩
            · dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 2 * numRanks, v.barrierExitMode, rfl⟩), hbar]
              rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb),
                (fun c cmp n m hw => by cases hw; exact ⟨rfl, rfl, rfl⟩),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel),
                (fun _ _ _ hacc => by simp [Event.accesses, notifyBarrierCounter] at hacc)⟩
          | done => simp [extK23Next] at hnx
        obtain ⟨hval', hbar', hev_cls, hframe'⟩ := hstep_all
        refine ⟨fun b hb => ?_, fun r' => ?_, fun i o a' e hi heo => ?_, hframe'⟩
        · have hba : b ≠ notifyAgent r := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
          simp [Function.update_of_ne hba, hnone b hb]
        · rw [htr_snoc]
          by_cases hrr : r' = r
          · subst hrr; simp only [Function.update_self]; exact ⟨hval', hbar'⟩
          · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
            simp only [Function.update_of_ne hne, hbar_other r' hrr]
            exact hrpc r'
        · by_cases hi_lt : i < s.history.length
          · rw [List.getElem?_append_left hi_lt] at hi
            exact extK23EventClass_extend hi_lt (hhist i o a' e hi heo)
          · have heq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
            subst heq
            rw [List.getElem?_append_right (Nat.le_refl _)] at hi
            simp at hi; subst hi
            simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
            obtain ⟨rfl, rfl⟩ := heo
            rw [hact]
            exact hev_cls
    | deliver hout _ _ _ _ _ _ => rw [hinv_sl.1] at hout; simp at hout

/-- UNSIGNED. Unconditional `SoundLaunch` for multi-channel `repairedExtK23Launch`. -/
theorem repairedExtK23_soundLaunch (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) :
    SoundLaunch (repairedExtK23Launch numRanks numChannels numTokens R v) := by
  apply (repairedExtK23_singleton numRanks numChannels numTokens R v).soundLaunch_of_rosters
  intro σ₀ sched f run
  obtain ⟨-, hrpc, hhist, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
  refine rosterDiscipline_of_all_ranks_expectedTwoRoundBar (numRanks := numRanks)
    (acq := v.barrierExitMode) (by simp [repairedExtK23Launch]) rfl ?_ ?_
  · intro x hx
    obtain ⟨i, hi_lt, hi_ev⟩ := exists_history_idx_of_trace_mem hx
    obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hi_ev
    obtain ⟨⟨r, hr⟩, hb, hw, -, -⟩ := hhist i o x.1 x.2 ho heo
    exact ⟨hr ▸ mem_notifyRoster r, fun b hbm _ => hb b hbm, fun c cmp n m hwe _ => hw c cmp n m hwe⟩
  · intro r
    have h := hrpc r
    cases hpc : f.pc (notifyAgent r) with
    | none => rw [hpc] at h; exact ⟨4, Nat.le_refl _, h⟩
    | some cur =>
      rw [hpc] at h
      cases cur with
      | ready pc =>
        refine ⟨extK23BarStage pc, ?_, h.2⟩
        cases pc <;> simp [extK23BarStage]
      | waiting _ _ _ =>
        obtain ⟨pc, -, -, hbar⟩ := h
        refine ⟨extK23BarStage pc, ?_, hbar⟩
        cases pc <;> simp [extK23BarStage]

/-- UNSIGNED. Fault-freedom (`¬ Fault`) for multi-channel `repairedExtK23Launch` whenever
`v.symmetric = true` (including both `repairedNotifyVariant` and `unrepairedBarrierVariant`). -/
theorem repairedExtK23_noFault (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (hsymm : v.symmetric = Bool.true)
    (σ₀ : DistState) {sched : Schedule} {f : Config ExtK23PC}
    (run : Run (repairedExtK23Launch numRanks numChannels numTokens R v)
      ((repairedExtK23Launch numRanks numChannels numTokens R v).initial σ₀) sched f) :
    ¬ Fault (repairedExtK23Launch numRanks numChannels numTokens R v) f := by
  let sl := repairedExtK23_singleton numRanks numChannels numTokens R v
  obtain ⟨hnone, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
  apply sl.noFault_of_waiting run
  intro a h k hat
  have hne : notifyRank? numRanks a ≠ none := fun hn => by rw [hnone a hn] at hat; cases hat
  obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne
  have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
  subst ha
  have hsr := hrpc r; rw [hat] at hsr
  obtain ⟨pc, hnx, hval, -⟩ := hsr
  cases pc with
  | zeroCtrl idx =>
    simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, -, -⟩ := hnx
    refine ⟨?_, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
    have hsp := extCtrlAddr_space ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
    rcases hp : extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ with ⟨sp, reg, off⟩
    simp only [hp] at hsp; subst hsp
    exact accessibleBy_notify_access v.symmetric .store r.val reg off .plain (notifyAgent r) (Or.inl hsymm)
  | writePerRank peer =>
    simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx
    obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .store peer _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
  | bar1Arrive =>
    simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r),
      Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
  | bar1Wait =>
    simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_wait v.symmetric .ge (1 * numRanks) v.barrierExitMode (notifyAgent r),
      Or.inr (Or.inr (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl, rfl⟩))⟩
  | readPrefix src acc =>
    simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .load r.val _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inl ⟨_, _, rfl, rfl⟩⟩
  | writePrefix src acc =>
    simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .store r.val _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
  | bar2Arrive =>
    simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r),
      Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
  | bar2Wait =>
    simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_wait v.symmetric .ge (2 * numRanks) v.barrierExitMode (notifyAgent r),
      Or.inr (Or.inr (Or.inr ⟨2, .ge, 2 * numRanks, v.barrierExitMode, rfl, rfl⟩))⟩
  | done => simp [extK23Next] at hnx

/-- UNSIGNED. **Multi-channel Repaired K23 `DRF`:** for arbitrary `numRanks`, `numChannels`,
`numTokens`, and routing `R`, `repairedExtK23Launch ... repairedNotifyVariant` is unconditionally
`DRF` from EVERY initial state `σ₀`. -/
theorem repairedExtK23_drf (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState) :
    DRF (repairedExtK23Launch numRanks numChannels numTokens R repairedNotifyVariant) σ₀ := by
  let l := repairedExtK23Launch numRanks numChannels numTokens R repairedNotifyVariant
  have sl := repairedExtK23_singleton numRanks numChannels numTokens R repairedNotifyVariant
  have sound := repairedExtK23_soundLaunch numRanks numChannels numTokens R repairedNotifyVariant
  intro sched f run hrace
  obtain ⟨i, j, x, y, p, k₁, k₂, m₁, m₂, hij, hx, hy, haccx, haccy, hwr, -, hnoHB⟩ := hrace
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, hrpc, hhist, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R repairedNotifyVariant σ₀ run
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hnoHB (hb_of_program_order hx hy hij (hinv_sl.2.2.1 x hx_mem).1
      (hown ▸ (hinv_sl.2.2.1 y hy_mem).1))
  · -- Cross-owner conflict: both must be issued events (segments have `∅` accesses)
    have hx_ev : ∃ e₁, x.event? = some (x.owner, e₁) ∧ (k₁, p, m₁) ∈ e₁.accesses := by
      cases x with
      | segment a rd wr =>
        simp only [Occurrence.access] at haccx
        have : rd = ∅ ∧ wr = ∅ := by
          have := hinv_sl.2.2.1 (.segment a rd wr) hx_mem
          -- Every segment in a SingletonLaunch is `idleSegment`, which has empty reads/writes
          have hseg_empty : ∀ o ∈ f.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅ := by
            refine Run.induction_snoc (fun s => ∀ o ∈ s.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅)
              (fun _ ho => by simp [Launch.initial] at ho) ?_ run
            intro _ s _ _ r_s ih mv
            cases mv with
            | @segment a'' pc seg _ _ hcode _ _ _ =>
              rw [sl.seg] at hcode; subst hcode
              intro o ho a' rd' wr' heq
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact ih o ho a' rd' wr' heq
              · cases heq; exact ⟨rfl, rfl⟩
            | @fire a'' h0 t0 k0 _ _ atPC _ hevs =>
              obtain ⟨-, rfl, -⟩ := (sl.run_invariants r_s).2.2.2 a'' h0 t0 k0 atPC
              cases hevs with
              | cons _ _ _ _ hrest =>
                cases hrest
                intro o ho a' rd' wr' heq
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact ih o ho a' rd' wr' heq
                · cases heq
            | deliver hout _ _ _ _ _ _ => rw [sl.no_pending r_s] at hout; simp at hout
          exact hseg_empty _ hx_mem a rd wr rfl
        rcases this with ⟨rfl, rfl⟩
        cases k₁ <;> cases m₁ <;> simp at haccx
      | issued a e =>
        have hact : e.actor = a := by
          have := (hinv_sl.2.2.1 _ hx_mem).1; simp [Occurrence.program?, Occurrence.owner] at this; exact this.symm
        exact ⟨e.event, by simp [Occurrence.event?, Occurrence.owner, hact], haccx⟩
      | delivered a t st => exact absurd rfl ((hinv_sl.2.2.1 _ hx_mem).2.1 a t st)
    have hy_ev : ∃ e₂, y.event? = some (y.owner, e₂) ∧ (k₂, p, m₂) ∈ e₂.accesses := by
      cases y with
      | segment a rd wr =>
        simp only [Occurrence.access] at haccy
        have hseg_empty : ∀ o ∈ f.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅ := by
          refine Run.induction_snoc (fun s => ∀ o ∈ s.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅)
            (fun _ ho => by simp [Launch.initial] at ho) ?_ run
          intro _ s _ _ r_s ih mv
          cases mv with
          | @segment a'' pc seg _ _ hcode _ _ _ =>
            rw [sl.seg] at hcode; subst hcode
            intro o ho a' rd' wr' heq
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact ih o ho a' rd' wr' heq
            · cases heq; exact ⟨rfl, rfl⟩
          | @fire a'' h0 t0 k0 _ _ atPC _ hevs =>
            obtain ⟨-, rfl, -⟩ := (sl.run_invariants r_s).2.2.2 a'' h0 t0 k0 atPC
            cases hevs with
            | cons _ _ _ _ hrest =>
              cases hrest
              intro o ho a' rd' wr' heq
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact ih o ho a' rd' wr' heq
              · cases heq
          | deliver hout _ _ _ _ _ _ => rw [sl.no_pending r_s] at hout; simp at hout
        rcases hseg_empty _ hy_mem a rd wr rfl with ⟨rfl, rfl⟩
        cases k₂ <;> cases m₂ <;> simp at haccy
      | issued a e =>
        have hact : e.actor = a := by
          have := (hinv_sl.2.2.1 _ hy_mem).1; simp [Occurrence.program?, Occurrence.owner] at this; exact this.symm
        exact ⟨e.event, by simp [Occurrence.event?, Occurrence.owner, hact], haccy⟩
      | delivered a t st => exact absurd rfl ((hinv_sl.2.2.1 _ hy_mem).2.1 a t st)
    obtain ⟨e₁, he₁, hmem₁⟩ := hx_ev
    obtain ⟨e₂, he₂, hmem₂⟩ := hy_ev
    obtain ⟨-, r₁, hr₁, hcls₁⟩ := (hhist i x x.owner e₁ hx he₁).2.2.2.2 k₁ p m₁ hmem₁
    obtain ⟨-, r₂, hr₂, hcls₂⟩ := (hhist j y y.owner e₂ hy he₂).2.2.2.2 k₂ p m₂ hmem₂
    have hrne : r₁ ≠ r₂ := fun e => hown (hr₁.trans (congrArg notifyAgent e) |>.trans hr₂.symm)
    -- Helper: connect `perRankBuf` store at `i_s` (owner `s`) to load at `i_l` (owner `d`) via bar1 `RoundEdge`
    have hbar_order : ∀ (s d : Fin numRanks) (i_s i_l jw : Nat) (os ol : Occurrence) (es : Event),
        f.history[i_s]? = some os → os.owner = notifyAgent s →
        os.event? = some (notifyAgent s, es) → es.accesses ≠ [] →
        Trace.arrivals ((f.history.take i_s).filterMap Occurrence.event?) (notifyAgent s) notifyBarrierCounter = 0 →
        f.history[i_l]? = some ol → ol.owner = notifyAgent d →
        jw < i_l →
        (f.history[jw]? >>= Occurrence.event?) =
          some (notifyAgent d, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) →
        i_s < i_l ∧ HB l f.history p i_s i_l := by
      intro s d i_s i_l jw os ol es hos hows heos hacc_ne harr0 hol howd hjw hwait_jw
      obtain ⟨ow, how, hew⟩ := Option.bind_eq_some_iff.mp hwait_jw
      have hjw_lt : jw < f.history.length := (List.getElem?_eq_some_iff.mp how).1
      have hsplit_hist : f.history = f.history.take jw ++ ow :: f.history.drop (jw + 1) := by
        have h1 := List.take_append_drop jw f.history
        have h2 : f.history.drop jw = ow :: f.history.drop (jw + 1) := by
          rw [List.drop_eq_getElem_cons hjw_lt]
          congr 1; exact Option.some.inj ((List.getElem?_eq_getElem hjw_lt).symm.trans how)
        rw [← h2]; exact h1.symm
      have hsplit_tr : f.trace = (f.history.take jw).filterMap Occurrence.event? ++
          (notifyAgent d, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ::
          (f.history.drop (jw + 1)).filterMap Occurrence.event? := by
        unfold Machine.trace
        conv_lhs => rw [hsplit_hist]
        simp [List.filterMap_append, hew]
      have hnolag := sound.no_lag run (c := notifyBarrierCounter) trivial (by simp [repairedExtK23Launch])
        ((f.history.take jw).filterMap Occurrence.event?) (notifyAgent d) .ge (1 * numRanks)
        (.atomic .sys .acquire) _ hsplit_tr (notifyAgent s) (mem_notifyRoster s)
      have hdisc_jw := sound.rosters σ₀ sched f run _ _ _ hsplit_tr notifyBarrierCounter trivial
      have hwait_disc := hdisc_jw.2 .ge (1 * numRanks) (.atomic .sys .acquire) (notifyRoster numRanks) rfl
        (by simp [repairedExtK23Launch])
      have hkd : Trace.arrivals ((f.history.take jw).filterMap Occurrence.event?) (notifyAgent d) notifyBarrierCounter = 1 := by
        have := hwait_disc.2.2.2; rw [notifyRoster_length] at this
        have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) d.isLt
        exact Nat.eq_of_mul_eq_mul_right hnr this.symm
      rw [hkd] at hnolag
      have hcount_ge1 : 1 ≤ ((f.history.take jw).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent s ∧
            ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) := by
        have heq_cnt :
            ((f.history.take jw).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent s ∧
                ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) =
            Trace.arrivals ((f.history.take jw).filterMap Occurrence.event?) (notifyAgent s) notifyBarrierCounter := by
          unfold Trace.arrivals
          apply List.countP_congr
          intro ae hae
          obtain ⟨o', ho', heo'⟩ := List.mem_filterMap.mp hae
          obtain ⟨idx', hidx'_lt, hidx'_eq⟩ := List.mem_iff_getElem.mp (List.mem_of_mem_take ho')
          have hcls := hhist idx' o' ae.1 ae.2 ((List.getElem?_eq_getElem hidx'_lt).trans (congrArg some hidx'_eq)) heo'
          by_cases h1 : ae.1 = notifyAgent s
          · simp only [h1, true_and, decide_eq_true_eq]
            constructor
            · intro h; rw [h]; rfl
            · intro hmap
              obtain ⟨bm, hbm, -⟩ := Option.map_eq_some_iff.mp hmap
              rw [hbm, hcls.2.1 bm hbm]
          · simp [h1]
        rw [heq_cnt]; exact hnolag
      have hnoComp : ∀ o ∈ f.history.take jw, ∀ a' tr, o.event? ≠ some (a', .complete tr) :=
        fun o ho => repairedExtK23_no_complete numRanks numChannels numTokens R repairedNotifyVariant σ₀ run o (List.mem_of_mem_take ho)
      obtain ⟨jb, hjb_lt, hjb_ev, hjb_cnt⟩ := exists_kth_bump_idx_of_noDel (id := 2) (k := 1)
        (a := notifyAgent s) (m := .atomic .sys .release)
        (fun o ho => (hinv_sl.2.2.1 o (List.mem_of_mem_take ho)).2.1) hnoComp (by omega) hcount_ge1
      rw [List.length_take, Nat.min_eq_left (Nat.le_of_lt hjw_lt)] at hjb_lt
      rw [List.getElem?_take_of_lt hjb_lt] at hjb_ev
      rw [List.take_take, Nat.min_eq_left (by omega : jb + 1 ≤ jw)] at hjb_cnt
      have honly_bar : ∀ o ∈ f.history, ∀ ae ∈ o.event?, ∀ bm ∈ ae.2.bump?,
          bm.counter = notifyBarrierCounter →
          ae.1 ∈ notifyRoster numRanks ∧
            ae.2 = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := by
        intro o ho ae hae bm hbm _
        obtain ⟨idx', hidx'_lt, hidx'_eq⟩ := List.mem_iff_getElem.mp ho
        have hcls := hhist idx' o ae.1 ae.2 ((List.getElem?_eq_getElem hidx'_lt).trans (congrArg some hidx'_eq)) hae
        obtain ⟨⟨rs, hrs⟩, hbm_eq, -, -, -⟩ := hcls
        have hbmeq := hbm_eq bm hbm
        have hae_ev : ae.2 = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := by
          cases hev : ae.2 with
          | bump b' =>
            rw [hev] at hbm; simp only [Event.bump?] at hbm
            cases hbm; exact congrArg Event.bump hbmeq
          | complete tr =>
            have hc : o.event? = some (ae.1, .complete tr) := by
              rw [hae]; exact congrArg some (Prod.ext rfl hev)
            exact absurd hc
              (repairedExtK23_no_complete numRanks numChannels numTokens R repairedNotifyVariant σ₀ run o ho ae.1 tr)
          | access _ _ _ | fence _ | wait _ _ _ _ | initiate _ =>
            rw [hev] at hbm; simp [Event.bump?] at hbm
        exact ⟨hrs ▸ mem_notifyRoster rs, hae_ev⟩
      obtain ⟨hjb_jw, -, hhb_mid⟩ := roundEdge_of_barrier sound run (id := 2) (k := 1)
        (a := notifyAgent s) (b := notifyAgent d) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
        (members := notifyRoster numRanks) (p := p)
        (by simp [repairedExtK23Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
        (mem_notifyRoster s) (mem_notifyRoster d) rfl (by omega) hjb_ev
        (by simpa [notifyRoster_length] using hwait_jw)
        honly_bar hjb_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
      obtain ⟨ob, hob, heob⟩ := Option.bind_eq_some_iff.mp hjb_ev
      have his_jb : i_s < jb := by
        by_contra hge
        have hne_idx : i_s ≠ jb := by
          rintro rfl
          rw [hos] at hob; cases hob
          rw [heos] at heob; simp only [Option.some.injEq, Prod.mk.injEq] at heob
          have : es = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := heob.2
          subst this; exact hacc_ne rfl
        have hjb_le : jb + 1 ≤ i_s := by omega
        have hpre : f.history.take (jb + 1) <+: f.history.take i_s := by
          refine ⟨(f.history.take i_s).drop (jb + 1), ?_⟩
          have h1 := List.take_append_drop (jb + 1) (f.history.take i_s)
          rw [List.take_take, Nat.min_eq_left hjb_le] at h1
          exact h1
        have hle_arr :
            ((f.history.take (jb + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent s ∧
                ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) ≤
            Trace.arrivals ((f.history.take i_s).filterMap Occurrence.event?) (notifyAgent s) notifyBarrierCounter := by
          have h1 := (hpre.sublist.filterMap Occurrence.event?).countP_le
            (p := fun ae : Agent × Event => decide (ae.1 = notifyAgent s ∧
              ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩))
          have h2 :
              ((f.history.take i_s).filterMap Occurrence.event?).countP
                (fun ae => decide (ae.1 = notifyAgent s ∧
                  ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) ≤
              Trace.arrivals ((f.history.take i_s).filterMap Occurrence.event?) (notifyAgent s) notifyBarrierCounter := by
            unfold Trace.arrivals
            apply List.countP_mono_left
            intro ae _ hdec
            simp only [decide_eq_true_eq] at hdec ⊢
            exact ⟨hdec.1, by rw [hdec.2]; rfl⟩
          omega
        have hle_1 : 1 ≤ Trace.arrivals ((f.history.take i_s).filterMap Occurrence.event?) (notifyAgent s) notifyBarrierCounter :=
          hjb_cnt ▸ hle_arr
        rw [harr0] at hle_1; omega
      have hob_own : ob.owner = notifyAgent s := by
        cases ob with
        | segment => simp [Occurrence.event?] at heob
        | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heob; exact congrArg Prod.fst heob
        | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hob)).2.1 a' t' st')
      have how_own : ow.owner = notifyAgent d := by
        cases ow with
        | segment => simp [Occurrence.event?] at hew
        | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at hew; exact congrArg Prod.fst hew
        | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
      have hhb1 : HB l f.history p i_s jb :=
        hb_of_program_order hos hob his_jb
          (hows ▸ (hinv_sl.2.2.1 os (List.mem_of_getElem? hos)).1)
          (hob_own ▸ (hinv_sl.2.2.1 ob (List.mem_of_getElem? hob)).1)
      have hhb2 : HB l f.history p jw i_l :=
        hb_of_program_order how hol hjw
          (how_own ▸ (hinv_sl.2.2.1 ow (List.mem_of_getElem? how)).1)
          (howd ▸ (hinv_sl.2.2.1 ol (List.mem_of_getElem? hol)).1)
      exact ⟨by omega, (hhb1.trans hhb_mid).trans hhb2⟩
    rcases hcls₁ with ⟨-, c₁, s₁, sl₁, hp₁⟩ | ⟨-, ⟨d₁, hp₁⟩, harr₁⟩ | ⟨-, ⟨s₁, hp₁⟩, jw₁, hjw₁, hwait₁⟩ | ⟨-, s₁, hp₁⟩
    · rcases hcls₂ with ⟨-, c₂, s₂, sl₂, hp₂⟩ | ⟨-, ⟨d₂, hp₂⟩, -⟩ | ⟨-, ⟨s₂, hp₂⟩, -⟩ | ⟨-, s₂, hp₂⟩
      · exact absurd (Fin.ext (extCtrlAddr_inj (hp₁.symm.trans hp₂)).2.2.1) hrne
      · exact absurd (hp₁.symm.trans hp₂) (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
      · exact absurd (hp₁.symm.trans hp₂) (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
      · exact absurd (hp₁.symm.trans hp₂) (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
    · rcases hcls₂ with ⟨-, c₂, s₂, sl₂, hp₂⟩ | ⟨-, ⟨d₂, hp₂⟩, -⟩ | ⟨-, ⟨s₂, hp₂⟩, jw₂, hjw₂, hwait₂⟩ | ⟨-, s₂, hp₂⟩
      · exact absurd (hp₂.symm.trans hp₁) (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
      · exact absurd (Fin.ext (perRankBufAddr_inj (hp₁.symm.trans hp₂)).1) hrne
      · obtain ⟨-, -⟩ := perRankBufAddr_inj (hp₁.symm.trans hp₂)
        exact hnoHB (hbar_order r₁ r₂ i j jw₂ x y e₁ hx hr₁ (hr₁ ▸ he₁)
          (List.ne_nil_of_mem hmem₁) harr₁ hy hr₂ hjw₂ hwait₂).2
      · exact absurd (hp₂.symm.trans hp₁) (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
    · rcases hcls₂ with ⟨-, c₂, s₂, sl₂, hp₂⟩ | ⟨-, ⟨d₂, hp₂⟩, harr₂⟩ | ⟨-, ⟨s₂, hp₂⟩, -⟩ | ⟨-, s₂, hp₂⟩
      · exact absurd (hp₂.symm.trans hp₁) (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
      · obtain ⟨-, -⟩ := perRankBufAddr_inj (hp₁.symm.trans hp₂)
        have hlt := (hbar_order r₂ r₁ j i jw₁ y x e₂ hy hr₂ (hr₂ ▸ he₂)
          (List.ne_nil_of_mem hmem₂) harr₂ hx hr₁ hjw₁ hwait₁).1
        omega
      · exact absurd (Fin.ext (perRankBufAddr_inj (hp₁.symm.trans hp₂)).2) hrne
      · exact absurd (hp₂.symm.trans hp₁) (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
    · rcases hcls₂ with ⟨-, c₂, s₂, sl₂, hp₂⟩ | ⟨-, ⟨d₂, hp₂⟩, -⟩ | ⟨-, ⟨s₂, hp₂⟩, -⟩ | ⟨-, s₂, hp₂⟩
      · exact absurd (hp₂.symm.trans hp₁) (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
      · exact absurd (hp₁.symm.trans hp₂) (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
      · exact absurd (hp₁.symm.trans hp₂) (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
      · exact absurd (Fin.ext (rankPrefixAddr_inj (hp₁.symm.trans hp₂)).2) hrne

/-- Step-progress measure for `ExtK23PC` within each barrier phase. -/
private def extK23PhaseMeas (numRanks numChannels : Nat) : ExtK23PC → Nat
  | .zeroCtrl idx => (4 * numChannels * numRanks - idx) + numRanks + 1
  | .writePerRank peer => (numRanks - peer) + 1
  | .bar1Arrive => 1
  | .bar1Wait => 2 * numRanks + 2
  | .readPrefix src _ => 2 * (numRanks - src) + 1
  | .writePrefix src _ => 2 * (numRanks - src)
  | .bar2Arrive => 1
  | .bar2Wait => 2
  | .done => 1

/-- UNSIGNED. **Multi-channel K23 `CanCompleteFromEveryPrefix`:** holds for EVERY variant `v`
with `v.symmetric = true` (both repaired and unrepaired-exit negative control). -/
theorem repairedExtK23_canCompleteFromEveryPrefix (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (hsymm : v.symmetric = Bool.true)
    (σ₀ : DistState) :
    CanCompleteFromEveryPrefix (repairedExtK23Launch numRanks numChannels numTokens R v) σ₀ := by
  let l := repairedExtK23Launch numRanks numChannels numTokens R v
  have sl := repairedExtK23_singleton numRanks numChannels numTokens R v
  -- Helper: take one step on rank `r` whenever `r` is not waiting on a barrier with unsatisfied count
  have hstep_rank : ∀ {sched : Schedule} {f : Config ExtK23PC} (r : Fin numRanks),
      Run l (l.initial σ₀) sched f →
      (∀ pc, f.pc (notifyAgent r) = some (.ready pc) →
        (∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
          (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
          (pc = .done → c_next.pc (notifyAgent r) = none) ∧
          (pc ≠ .done → ∃ h k, extK23Next numChannels R v r pc = .emitGroup h [] k ∧
            c_next.pc (notifyAgent r) = some (.waiting h [] k)))) ∧
      (∀ h k, f.pc (notifyAgent r) = some (.waiting h [] k) →
        (∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
          n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter) →
        ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
          (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
          ∃ v_f, c_next.pc (notifyAgent r) = some (.ready (k [v_f]))) := by
    intro sched f r run
    obtain ⟨hnone, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
    constructor
    · intro pc hat
      have hsr := hrpc r; rw [hat] at hsr
      obtain ⟨hval, -⟩ := hsr
      refine ⟨_, sl.step_segment run hat, fun b hne => by simp [Function.update_of_ne hne], ?_, ?_⟩
      · rintro rfl; simp [repairedExtK23Launch, notifyRank?_notifyAgent, extK23Next, Next.cursor]
      · intro hne_done
        cases hnx : extK23Next numChannels R v r pc with
        | finish =>
          cases pc with
          | zeroCtrl idx => simp [extK23Next, hval] at hnx
          | writePerRank peer => simp [extK23Next, hval] at hnx
          | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait => simp [extK23Next] at hnx
          | readPrefix src _ => simp [extK23Next, hval] at hnx
          | writePrefix src _ => simp [extK23Next, hval] at hnx
          | done => exact absurd rfl hne_done
        | emitGroup h0 t0 k0 =>
          have hst := sl.singleton (notifyAgent r) pc f.mem h0 t0 k0 (by simpa [repairedExtK23Launch, notifyRank?_notifyAgent] using hnx)
          rcases hst with ⟨-, rfl, -⟩
          exact ⟨h0, k0, rfl, by simp [repairedExtK23Launch, notifyRank?_notifyAgent, hnx, Next.cursor]⟩
    · intro h k hat hcnt_ok
      have hsr := hrpc r; rw [hat] at hsr
      obtain ⟨pc, hnx, hval, -⟩ := hsr
      have hgo_fire : ∀ {mem : DistState} {v_f : Option MemCell},
          h.event.AccessibleBy l.symm h.actor →
          Fire l f.toMachine h mem f.pending v_f →
          ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
            (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
            ∃ vf, c_next.pc (notifyAgent r) = some (.ready (k [vf])) :=
        fun hacc hfire => ⟨_, sl.step_fire_singleton run hat hacc hfire,
          fun b hne => by simp [Function.update_of_ne hne], _, Function.update_self ..⟩
      cases pc with
      | zeroCtrl idx =>
        simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        have hsp := extCtrlAddr_space ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
        have hacc : (Event.access .store (extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩) .plain).AccessibleBy l.symm (notifyAgent r) := by
          rcases hp : extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ with ⟨sp, reg, off⟩
          simp only [hp] at hsp; subst hsp
          exact accessibleBy_notify_access v.symmetric .store r.val reg off .plain (notifyAgent r) (Or.inl hsymm)
        exact hgo_fire hacc (Fire.store _ _ _ _)
      | writePerRank peer =>
        simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .store peer _ _ .plain (notifyAgent r) (Or.inl hsymm)) (Fire.store _ _ _ _)
      | bar1Arrive =>
        simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r))
          (Fire.bump _ _ (Counter.value l.initialCount f.trace notifyBarrierCounter) (fun _ => rfl))
      | bar1Wait =>
        simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        have hge := hcnt_ok (1 * numRanks) rfl
        exact hgo_fire (accessibleBy_notify_wait v.symmetric .ge (1 * numRanks) v.barrierExitMode (notifyAgent r))
          (Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode _ rfl hge)
      | readPrefix src acc =>
        simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .load r.val _ _ .plain (notifyAgent r) (Or.inl hsymm)) (Fire.load _ _ _)
      | writePrefix src acc =>
        simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .store r.val _ _ .plain (notifyAgent r) (Or.inl hsymm)) (Fire.store _ _ _ _)
      | bar2Arrive =>
        simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r))
          (Fire.bump _ _ (Counter.value l.initialCount f.trace notifyBarrierCounter) (fun _ => rfl))
      | bar2Wait =>
        simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        have hge := hcnt_ok (2 * numRanks) rfl
        exact hgo_fire (accessibleBy_notify_wait v.symmetric .ge (2 * numRanks) v.barrierExitMode (notifyAgent r))
          (Fire.wait _ notifyBarrierCounter .ge (2 * numRanks) v.barrierExitMode _ rfl hge)
      | done => simp [extK23Next] at hnx
  -- Phase 1: advance a single rank `r` until `Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter ≥ 1`
  have hadv1 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK23PC},
      Run l (l.initial σ₀) sched f →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro r
    -- Clean strong induction on `(match pc => 2 * phaseMeas)` for stage 0!
    have hgo1 : ∀ (fuel : Nat) {sched : Schedule} {f : Config ExtK23PC},
        Run l (l.initial σ₀) sched f →
        (∀ pc, f.pc (notifyAgent r) = some (.ready pc) → extK23BarStage pc = 0 →
          2 * extK23PhaseMeas numRanks numChannels pc ≤ fuel) →
        (∀ pc h k, f.pc (notifyAgent r) = some (.waiting h [] k) →
          extK23Next numChannels R v r pc = .emitGroup h [] k → extK23BarStage pc = 0 →
          2 * extK23PhaseMeas numRanks numChannels pc - 1 ≤ fuel) →
        ∃ cs g, Run l f cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched f run hfr hfw
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr
          simp only at ha
          exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr
          cases cur with
          | ready pc =>
            by_cases hs0 : extK23BarStage pc = 0
            · have hm := hfr pc hpc hs0
              have hpos : 0 < extK23PhaseMeas numRanks numChannels pc := by
                cases pc <;> simp [extK23BarStage, extK23PhaseMeas] at hs0 ⊢
              omega
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar⟩ := hsr
            by_cases hs0 : extK23BarStage pc = 0
            · have hm := hfw pc h k hpc hnx hs0
              have hpos : 0 < extK23PhaseMeas numRanks numChannels pc := by
                cases pc <;> simp [extK23BarStage, extK23PhaseMeas] at hs0 ⊢
              omega
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
      | succ fuel ih =>
        intro sched f run hfr hfw
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr
          simp only at ha
          exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr
          cases cur with
          | ready pc =>
            by_cases hs0 : extK23BarStage pc = 0
            · have hm := hfr pc hpc hs0
              have hne_done : pc ≠ .done := by rintro rfl; simp [extK23BarStage] at hs0
              obtain ⟨c1, mv1, hoth1, -, hwait1⟩ := (hstep_rank r run).1 pc hpc
              obtain ⟨h0, k0, hnx0, hpc1⟩ := hwait1 hne_done
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'
                obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by
                  simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              obtain ⟨cs, g, hrg, hothg, harrg, hge1⟩ := ih hrun1
                (fun pc' hpc' => by rw [hpc1] at hpc'; cases hpc')
                (fun pc' h' k' hpc' hnx' _ => by
                  rw [hpc1] at hpc'; simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc'
                  obtain ⟨rfl, -, rfl⟩ := hpc'
                  obtain rfl := extK23Next_emit_inj hnx0 hnx'
                  omega)
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge1⟩
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar⟩ := hsr
            by_cases hs0 : extK23BarStage pc = 0
            · have hm := hfw pc h k hpc hnx hs0
              have hnot_wait : ∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
                  n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
                intro n hw
                cases pc with
                | zeroCtrl idx => simp [extK23Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | writePerRank peer => simp [extK23Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | bar1Arrive => simp [extK23Next] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | _ => simp [extK23BarStage] at hs0
              obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_rank r run).2 h k hpc hnot_wait
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'
                obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by
                  simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              obtain ⟨cs, g, hrg, hothg, harrg, hge1⟩ := ih hrun1
                (fun pc' hpc' hs0' => by
                  rw [hpc1] at hpc'; simp only [Option.some.injEq, Cursor.ready.injEq] at hpc'; subst hpc'
                  cases pc with
                  | zeroCtrl idx =>
                    simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                    obtain ⟨-, -, rfl⟩ := hnx
                    dsimp only at hs0' ⊢
                    split_ifs at hs0' ⊢ with hlt <;> simp [extK23PhaseMeas] at hm ⊢ <;> omega
                  | writePerRank peer =>
                    simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx
                    obtain ⟨-, -, rfl⟩ := hnx
                    dsimp only at hs0' ⊢
                    split_ifs at hs0' ⊢ with hlt <;> simp [extK23PhaseMeas] at hm ⊢ <;> omega
                  | bar1Arrive =>
                    simp only [extK23Next, Next.emitGroup.injEq] at hnx
                    obtain ⟨-, -, rfl⟩ := hnx
                    simp [extK23BarStage] at hs0'
                  | _ => simp [extK23BarStage] at hs0)
                (fun _ _ _ hpc' => by rw [hpc1] at hpc'; cases hpc')
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge1⟩
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
    intro sched f run
    exact hgo1 (2 * (4 * numChannels * numRanks + numRanks + 2)) run
      (fun pc _ hs0 => by cases pc <;> simp [extK23BarStage, extK23PhaseMeas] at hs0 ⊢ <;> omega)
      (fun pc _ _ _ _ hs0 => by cases pc <;> simp [extK23BarStage, extK23PhaseMeas] at hs0 ⊢ <;> omega)
  -- Helper: compute counter lower bound from `∀ r, k ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter`
  have hcnt_ge : ∀ {sched : Schedule} {f : Config ExtK23PC} (k : Nat),
      Run l (l.initial σ₀) sched f →
      (∀ r : Fin numRanks, k ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter) →
      k * numRanks ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
    intro sched f k run hall
    obtain ⟨-, -, hhist, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
    have hadds : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = notifyBarrierCounter →
        x.1 ∈ notifyRoster numRanks ∧ b.op = .add ∧ b.amount = 1 := by
      intro x hx b hb _
      obtain ⟨i, -, hi⟩ := exists_history_idx_of_trace_mem hx
      obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hi
      obtain ⟨⟨r, hr⟩, hbm, -, -, -⟩ := hhist i o x.1 x.2 ho heo
      have heq := hbm b hb
      exact ⟨hr ▸ mem_notifyRoster r, by rw [heq], by rw [heq]⟩
    rw [counterValue_eq_sum_arrivals (notifyRoster_nodup numRanks) hadds]
    have hsum := sum_ge_mul_length (members := notifyRoster numRanks)
      (f := fun z => Trace.arrivals f.trace z notifyBarrierCounter) (k := k)
      (fun z hz => by obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz; exact hall r)
    rw [notifyRoster_length] at hsum
    change k * numRanks ≤ 0 + _
    omega
  -- Phase 2: given `∀ r, 1 ≤ arrivals r`, advance rank `r` until `2 ≤ arrivals r`
  have hadv2 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK23PC},
      Run l (l.initial σ₀) sched f →
      (∀ r' : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        2 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro r
    have hgo2 : ∀ (fuel : Nat) {sched : Schedule} {f : Config ExtK23PC},
        Run l (l.initial σ₀) sched f →
        (∀ r' : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
        (∀ pc, f.pc (notifyAgent r) = some (.ready pc) → extK23BarStage pc ≤ 2 →
          2 * extK23PhaseMeas numRanks numChannels pc ≤ fuel) →
        (∀ pc h k, f.pc (notifyAgent r) = some (.waiting h [] k) →
          extK23Next numChannels R v r pc = .emitGroup h [] k → extK23BarStage pc ≤ 2 →
          2 * extK23PhaseMeas numRanks numChannels pc - 1 ≤ fuel) →
        ∃ cs g, Run l f cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          2 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched f run hall1 hfr hfw
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr
          simp only at ha
          exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr
          cases cur with
          | ready pc =>
            by_cases hs2 : extK23BarStage pc ≤ 2
            · have hm := hfr pc hpc hs2
              have hpos : 0 < extK23PhaseMeas numRanks numChannels pc := by
                cases pc <;> (simp [extK23BarStage, extK23PhaseMeas] at hs2 ⊢; try omega)
              omega
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2
              have hge : 2 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs2 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar⟩ := hsr
            by_cases hs2 : extK23BarStage pc ≤ 2
            · have hm := hfw pc h k hpc hnx hs2
              have hpos : 0 < extK23PhaseMeas numRanks numChannels pc := by
                cases pc <;> (simp [extK23BarStage, extK23PhaseMeas] at hs2 ⊢; try omega)
              omega
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 2 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs2 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
      | succ fuel ih =>
        intro sched f run hall1 hfr hfw
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr
          simp only at ha
          exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr
          cases cur with
          | ready pc =>
            have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2
            have hge1 := hall1 r
            have hne0 : extK23BarStage pc ≠ 0 := by cases pc <;> simp [extK23BarStage] at ha0 ⊢ <;> omega
            by_cases hs2 : extK23BarStage pc ≤ 2
            · have hm := hfr pc hpc hs2
              have hne_done : pc ≠ .done := by rintro rfl; simp [extK23BarStage] at hs2
              obtain ⟨c1, mv1, hoth1, -, hwait1⟩ := (hstep_rank r run).1 pc hpc
              obtain ⟨h0, k0, hnx0, hpc1⟩ := hwait1 hne_done
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'
                obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by
                  simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              obtain ⟨cs, g, hrg, hothg, harrg, hge2⟩ := ih hrun1
                (fun r' => Nat.le_trans (hall1 r') (hle_arr r'))
                (fun pc' hpc' => by rw [hpc1] at hpc'; cases hpc')
                (fun pc' h' k' hpc' hnx' _ => by
                  rw [hpc1] at hpc'; simp only [Option.some.injEq, Cursor.waiting.injEq] at hpc'
                  obtain ⟨rfl, -, rfl⟩ := hpc'
                  obtain rfl := extK23Next_emit_inj hnx0 hnx'
                  omega)
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge2⟩
            · have hge : 2 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs2 ha0 <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar⟩ := hsr
            have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
            have hge1 := hall1 r
            have hne0 : extK23BarStage pc ≠ 0 := by cases pc <;> simp [extK23BarStage] at ha0 ⊢ <;> omega
            by_cases hs2 : extK23BarStage pc ≤ 2
            · have hm := hfw pc h k hpc hnx hs2
              have hwait_ok : ∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
                  n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
                intro n hw
                cases pc with
                | bar1Wait =>
                  simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [Event.wait.injEq] at hw; obtain ⟨-, -, rfl, -⟩ := hw
                  exact hcnt_ge 1 run hall1
                | readPrefix src _ => simp [extK23Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | writePrefix src _ => simp [extK23Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | bar2Arrive => simp [extK23Next] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | _ => simp [extK23BarStage] at hne0 hs2
              obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_rank r run).2 h k hpc hwait_ok
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'
                obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by
                  simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              obtain ⟨cs, g, hrg, hothg, harrg, hge2⟩ := ih hrun1
                (fun r' => Nat.le_trans (hall1 r') (hle_arr r'))
                (fun pc' hpc' hs2' => by
                  rw [hpc1] at hpc'; simp only [Option.some.injEq, Cursor.ready.injEq] at hpc'; subst hpc'
                  cases pc with
                  | bar1Wait =>
                    simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                    simp [extK23PhaseMeas] at hm ⊢; omega
                  | readPrefix src acc =>
                    simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                    simp [extK23PhaseMeas] at hm ⊢; omega
                  | writePrefix src acc =>
                    simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                    dsimp only at hs2' ⊢
                    split_ifs at hs2' ⊢ with hlt <;> simp [extK23PhaseMeas] at hm ⊢ <;> omega
                  | bar2Arrive =>
                    simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                    simp [extK23BarStage] at hs2'
                  | _ => simp [extK23BarStage] at hne0 hs2)
                (fun _ _ _ hpc' => by rw [hpc1] at hpc'; cases hpc')
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge2⟩
            · have hge : 2 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK23BarStage] at hs2 ha0 <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
    intro sched f run hall1
    exact hgo2 (2 * (2 * numRanks + 3)) run hall1
      (fun pc hpc hs2 => by
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
        have hsr := hrpc r; rw [hpc] at hsr
        have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2
        have h1 := hall1 r
        have hne0 : extK23BarStage pc ≠ 0 := by cases pc <;> simp [extK23BarStage] at ha0 ⊢ <;> omega
        cases pc <;> simp [extK23BarStage, extK23PhaseMeas] at hne0 hs2 ⊢ <;> omega)
      (fun pc h k hpc hnx hs2 => by
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run
        have hsr := hrpc r; rw [hpc] at hsr
        obtain ⟨pc', hnx', -, hbar⟩ := hsr
        obtain rfl := extK23Next_emit_inj hnx hnx'
        have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
        have h1 := hall1 r
        have hne0 : extK23BarStage pc ≠ 0 := by cases pc <;> simp [extK23BarStage] at ha0 ⊢ <;> omega
        cases pc <;> simp [extK23BarStage, extK23PhaseMeas] at hne0 hs2 ⊢ <;> omega)
  -- Phase 3: given `∀ r, 2 ≤ arrivals r`, finish rank `r` (`bar2Wait → done → none`)
  have hadv3 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK23PC},
      Run l (l.initial σ₀) sched f →
      (∀ r' : Fin numRanks, 2 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        g.pc (notifyAgent r) = none := by
    intro r sched f run hall2
    have hgo3 : ∀ (fuel : Nat) {sched' : Schedule} {f' : Config ExtK23PC},
        Run l (l.initial σ₀) sched' f' →
        (∀ r' : Fin numRanks, 2 ≤ Trace.arrivals f'.trace (notifyAgent r') notifyBarrierCounter) →
        (match f'.pc (notifyAgent r) with
         | none => 0
         | some (.ready .done) => 1
         | some (.waiting _ _ _) => 2
         | some (.ready .bar2Wait) => 3
         | some (.ready _) => 4) ≤ fuel →
        ∃ cs g, Run l f' cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f'.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f'.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          g.pc (notifyAgent r) = none := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched' f' _ _ hle
        cases hpc : f'.pc (notifyAgent r) with
        | none => exact ⟨[], f', .nil f', fun _ _ => rfl, fun _ => Nat.le_refl _, hpc⟩
        | some cur =>
          rw [hpc] at hle
          cases cur with
          | ready pc => cases pc <;> simp at hle
          | waiting _ _ _ => simp at hle
      | succ fuel ih =>
        intro sched' f' run' hall2' hle
        obtain ⟨-, hrpc, -, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ run'
        have hsr := hrpc r
        cases hpc : f'.pc (notifyAgent r) with
        | none => exact ⟨[], f', .nil f', fun _ _ => rfl, fun _ => Nat.le_refl _, hpc⟩
        | some cur =>
          rw [hpc] at hsr hle
          cases cur with
          | ready pc =>
            have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2
            have h2 := hall2' r
            have hpc_is : pc = .bar2Wait ∨ pc = .done := by
              cases pc <;> simp [extK23BarStage] at ha <;> try omega
              · exact Or.inl rfl
              · exact Or.inr rfl
            rcases hpc_is with rfl | rfl
            · obtain ⟨c1, mv1, hoth1, -, hwait1⟩ := (hstep_rank r run').1 .bar2Wait hpc
              obtain ⟨h0, k0, hnx0, hpc1⟩ := hwait1 (by decide)
              have hrun1 := Run.trans run' (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f'.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'
                obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f'.trace ++ ext.filterMap Occurrence.event? := by
                  simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              obtain ⟨cs, g, hrg, hothg, harrg, hnone_g⟩ := ih hrun1
                (fun r' => Nat.le_trans (hall2' r') (hle_arr r')) (by rw [hpc1]; simp at hle ⊢; omega)
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hnone_g⟩
            · obtain ⟨c1, mv1, hoth1, hdone1, -⟩ := (hstep_rank r run').1 .done hpc
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f'.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'
                obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f'.trace ++ ext.filterMap Occurrence.event? := by
                  simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              exact ⟨[.agent (notifyAgent r)], c1, .cons mv1 (.nil c1), hoth1, hle_arr, hdone1 rfl⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run').2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, -, hbar⟩ := hsr
            have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
            have h2 := hall2' r
            have hpc_is : pc = .bar2Wait := by
              cases pc <;> simp [extK23BarStage] at ha <;> try omega
              · rfl
              · simp [extK23Next] at hnx
            subst hpc_is
            simp only [extK23Next, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_rank r run').2 _ _ hpc (fun n hw => by
              simp only [Event.wait.injEq] at hw; obtain ⟨-, -, rfl, -⟩ := hw
              exact hcnt_ge 2 run' hall2')
            have hrun1 := Run.trans run' (.cons mv1 (.nil c1))
            have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f'.trace (notifyAgent r') notifyBarrierCounter ≤
                Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
              intro r'
              obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
              have htr : c1.trace = f'.trace ++ ext.filterMap Occurrence.event? := by
                simp [Machine.trace, hext, List.filterMap_append]
              unfold Trace.arrivals; rw [htr, List.countP_append]; omega
            obtain ⟨cs, g, hrg, hothg, harrg, hnone_g⟩ := ih hrun1
              (fun r' => Nat.le_trans (hall2' r') (hle_arr r')) (by rw [hpc1]; simp at hle ⊢; omega)
            exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
              fun b hne => (hothg b hne).trans (hoth1 b hne),
              fun r' => Nat.le_trans (hle_arr r') (harrg r'), hnone_g⟩
    exact hgo3 4 run hall2 (by cases f.pc (notifyAgent r) with | none => simp | some c => cases c with | ready pc => cases pc <;> simp | waiting _ _ _ => simp)
  -- Chain Phase 1 across all ranks `0..numRanks`, then Phase 2, then Phase 3!
  intro sched f run
  have hloop1 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l f cs g ∧
        ∀ r : Fin numRanks, r.val < m → 1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro m
    induction m with
    | zero => intro _; exact ⟨[], f, .nil f, fun _ h => by omega⟩
    | succ m ih =>
      intro hm
      obtain ⟨cs1, g1, rg1, hge1⟩ := ih (by omega)
      obtain ⟨cs2, g2, rg2, -, hmono, hrm⟩ := hadv1 ⟨m, hm⟩ (Run.trans run rg1)
      refine ⟨cs1 ++ cs2, g2, Run.trans rg1 rg2, fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · exact Nat.le_trans (hge1 r hlt) (hmono r)
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega)
        subst heq; exact hrm
  obtain ⟨cs1, g1, rg1, hall1⟩ := hloop1 numRanks (Nat.le_refl _)
  have hall1' : ∀ r : Fin numRanks, 1 ≤ Trace.arrivals g1.trace (notifyAgent r) notifyBarrierCounter :=
    fun r => hall1 r r.isLt
  have hloop2 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l g1 cs g ∧
        (∀ r : Fin numRanks, 1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter) ∧
        (∀ r : Fin numRanks, r.val < m → 2 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter) := by
    intro m
    induction m with
    | zero => intro _; exact ⟨[], g1, .nil g1, hall1', fun _ h => by omega⟩
    | succ m ih =>
      intro hm
      obtain ⟨cs', g', rg', h1', h2'⟩ := ih (by omega)
      obtain ⟨cs2, g2, rg2, -, hmono, hrm⟩ := hadv2 ⟨m, hm⟩ (Run.trans run (Run.trans rg1 rg')) h1'
      refine ⟨cs' ++ cs2, g2, Run.trans rg' rg2, fun r => Nat.le_trans (h1' r) (hmono r), fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · exact Nat.le_trans (h2' r hlt) (hmono r)
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega)
        subst heq; exact hrm
  obtain ⟨cs2, g2, rg2, -, hall2⟩ := hloop2 numRanks (Nat.le_refl _)
  have hall2' : ∀ r : Fin numRanks, 2 ≤ Trace.arrivals g2.trace (notifyAgent r) notifyBarrierCounter :=
    fun r => hall2 r r.isLt
  have hloop3 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l g2 cs g ∧
        (∀ r : Fin numRanks, 2 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter) ∧
        (∀ r : Fin numRanks, r.val < m → g.pc (notifyAgent r) = none) := by
    intro m
    induction m with
    | zero => intro _; exact ⟨[], g2, .nil g2, hall2', fun _ h => by omega⟩
    | succ m ih =>
      intro hm
      obtain ⟨cs', g', rg', h2', hnone'⟩ := ih (by omega)
      obtain ⟨cs3, g3, rg3, hoth3, hmono3, hrm⟩ := hadv3 ⟨m, hm⟩ (Run.trans run (Run.trans rg1 (Run.trans rg2 rg'))) h2'
      refine ⟨cs' ++ cs3, g3, Run.trans rg' rg3, fun r => Nat.le_trans (h2' r) (hmono3 r), fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · have hne : notifyAgent r ≠ notifyAgent ⟨m, hm⟩ := fun e => by
          have := congrArg Fin.val (notifyAgent_injective e); dsimp only at this; omega
        rw [hoth3 (notifyAgent r) hne]; exact hnone' r hlt
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega)
        subst heq; exact hrm
  obtain ⟨cs3, g3, rg3, -, hall3⟩ := hloop3 numRanks (Nat.le_refl _)
  have rfull := Run.trans run (Run.trans rg1 (Run.trans rg2 rg3))
  refine ⟨cs1 ++ cs2 ++ cs3, g3, Run.trans (Run.trans rg1 rg2) rg3, ?_, fun o ho => by rw [sl.no_pending rfull] at ho; simp at ho⟩
  intro a
  cases hr : notifyRank? numRanks a with
  | none => exact (extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ rfull).1 a hr
  | some r => rw [notifyRank?_eq_some_iff.mp hr]; exact hall3 r r.isLt

/-- UNSIGNED. Multi-channel Repaired K23 `Completes`. -/
theorem repairedExtK23_completes (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState) :
    Completes (repairedExtK23Launch numRanks numChannels numTokens R repairedNotifyVariant) σ₀ := by
  obtain ⟨sched, f, hrun, hcomp⟩ :=
    repairedExtK23_canCompleteFromEveryPrefix numRanks numChannels numTokens R repairedNotifyVariant rfl σ₀ [] _ (.nil _)
  exact ⟨sched, f, hrun, hcomp, repairedExtK23_drf numRanks numChannels numTokens R σ₀ sched f hrun⟩

/-- Layer 2 memory invariant for `repairedExtK23Launch`: using `repairedExtK23_soundLaunch.no_lag`,
proves exact values of all `extCtrlAddr`, `perRankBufAddr`, `readPrefix`/`writePrefix` accumulators,
and `rankPrefixAddr`! -/
private def extK23PastZero (idx : Nat) : ExtK23PC → Prop
  | .zeroCtrl i => idx < i
  | _ => True

private def extK23PastPerRank (peer : Nat) : ExtK23PC → Prop
  | .zeroCtrl _ => False
  | .writePerRank p => peer < p
  | _ => True

private def extK23PastPrefix (src : Nat) : ExtK23PC → Prop
  | .zeroCtrl _ | .writePerRank _ | .bar1Arrive | .bar1Wait => False
  | .readPrefix s _ => src < s
  | .writePrefix s _ => src < s
  | .bar2Arrive | .bar2Wait | .done => True

private def extK23MemInv (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (f : Config ExtK23PC) : Prop :=
  (∀ r : Fin numRanks,
    match f.pc (notifyAgent r) with
    | some (.ready (.readPrefix src acc)) => acc = prefixSum R src r
    | some (.ready (.writePrefix src acc)) => acc = prefixSum R (src + 1) r
    | some (.waiting h t k) =>
      ∃ pc, extK23Next numChannels R v r pc = .emitGroup h t k ∧
        (∀ src acc, pc = .readPrefix src acc → acc = prefixSum R src r) ∧
        (∀ src acc, pc = .writePrefix src acc → acc = prefixSum R (src + 1) r)
    | _ => True) ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks) (slot : Fin 4),
    (match f.pc (notifyAgent d) with
     | none => True
     | some (.ready pc) => extK23PastZero ((c.val * numRanks + s.val) * 4 + slot.val) pc
     | some (.waiting h t k) => ∃ pc, extK23Next numChannels R v d pc = .emitGroup h t k ∧
         extK23PastZero ((c.val * numRanks + s.val) * 4 + slot.val) pc) →
    f.mem.cell (extCtrlAddr c.val s.val d.val slot) = .of .nat 0) ∧
  (∀ (s d : Fin numRanks),
    (match f.pc (notifyAgent s) with
     | none => True
     | some (.ready pc) => extK23PastPerRank d.val pc
     | some (.waiting h t k) => ∃ pc, extK23Next numChannels R v s pc = .emitGroup h t k ∧
         extK23PastPerRank d.val pc) →
    f.mem.cell (perRankBufAddr s.val d.val) = .of .nat (count R s d)) ∧
  (∀ (s d : Fin numRanks),
    (match f.pc (notifyAgent d) with
     | none => True
     | some (.ready pc) => extK23PastPrefix s.val pc
     | some (.waiting h t k) => ∃ pc, extK23Next numChannels R v d pc = .emitGroup h t k ∧
         extK23PastPrefix s.val pc) →
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (endOffset R s d))

private theorem extK23MemInv_of_run (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (σ₀ : DistState)
    {sched : Schedule} {f : Config ExtK23PC}
    (run : Run (repairedExtK23Launch numRanks numChannels numTokens R v)
      ((repairedExtK23Launch numRanks numChannels numTokens R v).initial σ₀) sched f) :
    extK23MemInv numRanks numChannels numTokens R v f := by
  let l := repairedExtK23Launch numRanks numChannels numTokens R v
  have sl := repairedExtK23_singleton numRanks numChannels numTokens R v
  have sound := repairedExtK23_soundLaunch numRanks numChannels numTokens R v
  refine Run.induction_snoc (extK23MemInv numRanks numChannels numTokens R v) ?_ ?_ run
  · refine ⟨fun r => ?_, fun c s d slot hpast => ?_, fun s d hpast => ?_, fun s d hpast => ?_⟩
    · simp only [repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent]
      split_ifs <;> trivial
    · have hc : 0 < numChannels := Nat.lt_of_le_of_lt (Nat.zero_le _) c.isLt
      simp only [repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent, hc, ↓reduceIte,
        Option.map_some, extK23PastZero] at hpast
      omega
    · simp only [repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent] at hpast
      split_ifs at hpast <;> simp [extK23PastPerRank] at hpast
    · simp only [repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent] at hpast
      split_ifs at hpast <;> simp [extK23PastPrefix] at hpast
  · intro cs s u ch r_s ⟨hacc_inv, hctrl_inv, hpr_inv, hrp_inv⟩ mv
    have hinv_sl := sl.run_invariants r_s
    obtain ⟨hnone, hrpc, hhist, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R v σ₀ r_s
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
      obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha
      have hsr := hrpc r; rw [atPC] at hsr
      obtain ⟨hval, -⟩ := hsr
      have hacc_r := hacc_inv r; rw [atPC] at hacc_r
      -- Notice `s.mem` is unchanged!
      refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
      · by_cases hrr : r' = r
        · subst hrr
          simp only [Function.update_self, repairedExtK23Launch, notifyRank?_notifyAgent]
          cases hnx : extK23Next numChannels R v r' pc with
          | finish => simp [Next.cursor]
          | emitGroup h0 t0 k0 =>
            simp only [Next.cursor]
            refine ⟨pc, hnx, fun src acc heq => by subst heq; exact hacc_r,
              fun src acc heq => by subst heq; exact hacc_r⟩
        · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne]; exact hacc_inv r'
      · apply hctrl_inv c s' d slot
        by_cases hrr : d = r
        · subst hrr
          rw [atPC]
          simp only [Function.update_self, repairedExtK23Launch, notifyRank?_notifyAgent] at hpast
          cases hnx : extK23Next numChannels R v d pc with
          | finish =>
            cases pc with
            | zeroCtrl idx => simp [extK23Next, hval] at hnx
            | writePerRank peer => simp [extK23Next, hval] at hnx
            | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait => simp [extK23Next] at hnx
            | readPrefix _ _ | writePrefix _ _ => simp [extK23Next, hval] at hnx
            | done => trivial
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor] at hpast
            obtain ⟨pc', hnx', hp'⟩ := hpast
            obtain rfl := extK23Next_emit_inj hnx hnx'
            exact hp'
        · have hne : notifyAgent d ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne] at hpast; exact hpast
      · apply hpr_inv s' d
        by_cases hrr : s' = r
        · subst hrr
          rw [atPC]
          simp only [Function.update_self, repairedExtK23Launch, notifyRank?_notifyAgent] at hpast
          cases hnx : extK23Next numChannels R v s' pc with
          | finish =>
            cases pc with
            | zeroCtrl idx => simp [extK23Next, hval] at hnx
            | writePerRank peer => simp [extK23Next, hval] at hnx
            | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait => simp [extK23Next] at hnx
            | readPrefix _ _ | writePrefix _ _ => simp [extK23Next, hval] at hnx
            | done => trivial
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor] at hpast
            obtain ⟨pc', hnx', hp'⟩ := hpast
            obtain rfl := extK23Next_emit_inj hnx hnx'
            exact hp'
        · have hne : notifyAgent s' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne] at hpast; exact hpast
      · apply hrp_inv s' d
        by_cases hrr : d = r
        · subst hrr
          rw [atPC]
          simp only [Function.update_self, repairedExtK23Launch, notifyRank?_notifyAgent] at hpast
          cases hnx : extK23Next numChannels R v d pc with
          | finish =>
            cases pc with
            | zeroCtrl idx => simp [extK23Next, hval] at hnx
            | writePerRank peer => simp [extK23Next, hval] at hnx
            | bar1Arrive | bar1Wait | bar2Arrive | bar2Wait => simp [extK23Next] at hnx
            | readPrefix _ _ | writePrefix _ _ => simp [extK23Next, hval] at hnx
            | done => trivial
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor] at hpast
            obtain ⟨pc', hnx', hp'⟩ := hpast
            obtain rfl := extK23Next_emit_inj hnx hnx'
            exact hp'
        · have hne : notifyAgent d ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne] at hpast; exact hpast
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, hni⟩ := hinv_sl.2.2.2 a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
        obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
        have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
        subst ha
        have hsr := hrpc r; rw [atPC] at hsr
        obtain ⟨pc, hnx, hval, hbar⟩ := hsr
        have hacc_r := hacc_inv r; rw [atPC] at hacc_r
        obtain ⟨pc_a, hnx_a, hread_a, hwrite_a⟩ := hacc_r
        -- Helper: if `mem = s.mem`, all memory invariants carry over directly once `pc` steps
        cases pc with
        | zeroCtrl idx =>
          simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp only [Function.update_self]; split_ifs <;> trivial
            · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
              simp only [Function.update_of_ne hne]; exact hacc_inv r'
          · by_cases hqp : extCtrlAddr c.val s'.val d.val slot =
                extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
            · rw [hqp]; change (s.mem.putCell _ (.of .nat 0)).cell _ = _; simp
            · change (s.mem.putCell _ (.of .nat 0)).cell _ = _
              rw [DistState.cell_putCell_ne _ hqp]
              apply hctrl_inv c s' d slot
              by_cases hrr : d = r
              · subst hrr
                simp only [Function.update_self] at hpast
                have hlt : (c.val * numRanks + s'.val) * 4 + slot.val < idx + 1 := by
                  split_ifs at hpast with hnxt
                  · exact hpast
                  · exact Nat.lt_of_lt_of_le (extCtrlIdx_decode c.isLt s'.isLt slot).1 (by omega)
                have hne_idx : (c.val * numRanks + s'.val) * 4 + slot.val ≠ idx := by
                  intro heq; apply hqp
                  obtain ⟨-, h1, h2, h3⟩ := extCtrlIdx_decode c.isLt s'.isLt slot
                  rw [← heq, h2, h3]; congr 1; exact Fin.ext h1.symm
                rw [atPC]
                exact ⟨.zeroCtrl idx, by simp [extK23Next, hval], by simp [extK23PastZero]; omega⟩
              · have hne : notifyAgent d ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
                simp only [Function.update_of_ne hne] at hpast; exact hpast
          · have hqp : perRankBufAddr s'.val d.val ≠ extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ :=
              (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _).symm
            change (s.mem.putCell _ (.of .nat 0)).cell _ = _
            rw [DistState.cell_putCell_ne _ hqp]
            apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; simp only [Function.update_self] at hpast
              split_ifs at hpast <;> simp [extK23PastPerRank] at hpast
            · have hne : notifyAgent s' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
              simp only [Function.update_of_ne hne] at hpast; exact hpast
          · have hqp : rankPrefixAddr s'.val d.val ≠ extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ :=
              (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _).symm
            change (s.mem.putCell _ (.of .nat 0)).cell _ = _
            rw [DistState.cell_putCell_ne _ hqp]
            apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; simp only [Function.update_self] at hpast
              split_ifs at hpast <;> simp [extK23PastPrefix] at hpast
            · have hne : notifyAgent d ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
              simp only [Function.update_of_ne hne] at hpast; exact hpast
        | writePerRank peer =>
          simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp only [Function.update_self]; split_ifs <;> trivial
            · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
              simp only [Function.update_of_ne hne]; exact hacc_inv r'
          · have hqp : extCtrlAddr c.val s'.val d.val slot ≠ perRankBufAddr r.val peer :=
              extCtrlAddr_ne_perRankBuf _ _ _ _ _ _
            change (s.mem.putCell _ _).cell _ = _
            rw [DistState.cell_putCell_ne _ hqp]
            apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.writePerRank peer, by simp [extK23Next, hval], trivial⟩
            · have hne : notifyAgent d ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
              simp only [Function.update_of_ne hne] at hpast; exact hpast
          · by_cases hqp : perRankBufAddr s'.val d.val = perRankBufAddr r.val peer
            · obtain ⟨hs_eq, hd_eq⟩ := perRankBufAddr_inj hqp
              have hsr' : s' = r := Fin.ext hs_eq
              have hdr' : d = ⟨peer, hval⟩ := Fin.ext hd_eq
              subst hsr'; subst hdr'
              change (s.mem.putCell _ _).cell _ = _; simp
            · change (s.mem.putCell _ _).cell _ = _
              rw [DistState.cell_putCell_ne _ hqp]
              apply hpr_inv s' d
              by_cases hrr : s' = r
              · subst hrr; simp only [Function.update_self] at hpast
                have hne_d : d.val ≠ peer := fun e => hqp (by rw [e])
                have hlt : d.val < peer := by
                  split_ifs at hpast with hnxt
                  · simp [extK23PastPerRank] at hpast; omega
                  · have := d.isLt; omega
                rw [atPC]; exact ⟨.writePerRank peer, by simp [extK23Next, hval], hlt⟩
              · have hne : notifyAgent s' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
                simp only [Function.update_of_ne hne] at hpast; exact hpast
          · have hqp : rankPrefixAddr s'.val d.val ≠ perRankBufAddr r.val peer :=
              rankPrefixAddr_ne_perRankBufAddr _ _ _ _
            change (s.mem.putCell _ _).cell _ = _
            rw [DistState.cell_putCell_ne _ hqp]
            apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; simp only [Function.update_self] at hpast
              split_ifs at hpast <;> simp [extK23PastPrefix] at hpast
            · have hne : notifyAgent d ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
              simp only [Function.update_of_ne hne] at hpast; exact hpast
        | bar1Arrive =>
          simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))]; exact hacc_inv r'
          · apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.bar1Arrive, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; rw [atPC]; exact ⟨.bar1Arrive, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; simp [extK23PastPrefix] at hpast
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
        | bar1Wait =>
          simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp [prefixSum_zero]
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))]; exact hacc_inv r'
          · apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.bar1Wait, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; rw [atPC]; exact ⟨.bar1Wait, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; simp [extK23PastPrefix] at hpast
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
        | readPrefix src acc =>
          have hnx_orig := hnx
          simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          have hacc_eq : acc = prefixSum R src r := by
            have hsrc_eq : pc_a = .readPrefix src acc := extK23Next_emit_inj hnx_a hnx_orig
            exact hread_a src acc hsrc_eq
          have hbar_mem : (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace := by
            have hm : (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈
                barrierTraceOf (notifyAgent r) s.trace := by
              rw [hbar]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..)
            exact (List.mem_filter.mp hm).1
          obtain ⟨pre, post, hsplit_tr⟩ := List.append_of_mem hbar_mem
          have hnolag := sound.no_lag r_s (c := notifyBarrierCounter) trivial (by simp [repairedExtK23Launch])
            pre (notifyAgent r) .ge (1 * numRanks) v.barrierExitMode post hsplit_tr
            (notifyAgent ⟨src, hval⟩) (mem_notifyRoster ⟨src, hval⟩)
          have hdisc := sound.rosters σ₀ cs s r_s pre _ post hsplit_tr notifyBarrierCounter trivial
          have hwd := hdisc.2 .ge (1 * numRanks) v.barrierExitMode (notifyRoster numRanks) rfl
            (by simp [repairedExtK23Launch])
          have hkr : Trace.arrivals pre (notifyAgent r) notifyBarrierCounter = 1 := by
            have := hwd.2.2.2; rw [notifyRoster_length] at this
            have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
            exact Nat.eq_of_mul_eq_mul_right hnr this.symm
          have hsrc_arr : 1 ≤ Trace.arrivals s.trace (notifyAgent ⟨src, hval⟩) notifyBarrierCounter := by
            have hle : Trace.arrivals pre (notifyAgent ⟨src, hval⟩) notifyBarrierCounter ≤
                Trace.arrivals s.trace (notifyAgent ⟨src, hval⟩) notifyBarrierCounter := by
              unfold Trace.arrivals; rw [hsplit_tr, List.countP_append]; omega
            omega
          have hsrc_past : match s.pc (notifyAgent ⟨src, hval⟩) with
              | none => True
              | some (.ready pc_s) => extK23PastPerRank r.val pc_s
              | some (.waiting h_s t_s k_s) => ∃ pc_s, extK23Next numChannels R v ⟨src, hval⟩ pc_s = .emitGroup h_s t_s k_s ∧
                  extK23PastPerRank r.val pc_s := by
            have hsr_s := hrpc ⟨src, hval⟩
            cases hpc_s : s.pc (notifyAgent ⟨src, hval⟩) with
            | none => trivial
            | some cur_s =>
              rw [hpc_s] at hsr_s
              cases cur_s with
              | ready pc_s =>
                have ha_s := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent ⟨src, hval⟩) hsr_s.2
                cases pc_s <;> simp [extK23BarStage] at ha_s <;> try omega
                all_goals trivial
              | waiting h_s t_s k_s =>
                obtain ⟨pc_s, hnx_s, -, hbar_s⟩ := hsr_s
                have ha_s := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent ⟨src, hval⟩) hbar_s
                refine ⟨pc_s, hnx_s, ?_⟩
                cases pc_s <;> simp [extK23BarStage] at ha_s <;> try omega
                all_goals trivial
          have hcell_pr := hpr_inv ⟨src, hval⟩ r hsrc_past
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr
              simp only [Function.update_self, List.head?_cons, Option.join_some, Option.bind_some,
                hcell_pr, MemCell.readAs_of_same, Option.getD_some, hacc_eq]
              exact (prefixSum_succ R src hval r').symm
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))]; exact hacc_inv r'
          · apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.readPrefix src acc, by simp [extK23Next, hval], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; rw [atPC]; exact ⟨.readPrefix src acc, by simp [extK23Next, hval], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; simp only [Function.update_self] at hpast
              exact ⟨.readPrefix src acc, by simp [extK23Next, hval], hpast⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
        | writePrefix src acc =>
          have hnx_orig := hnx
          simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, rfl⟩ := hnx
          have hacc_eq : acc = prefixSum R (src + 1) r :=
            hwrite_a src acc (extK23Next_emit_inj hnx_a hnx_orig)
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp only [Function.update_self]; split_ifs <;> simp [hacc_eq]
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))]; exact hacc_inv r'
          · have hqp : extCtrlAddr c.val s'.val d.val slot ≠ rankPrefixAddr src r.val :=
              extCtrlAddr_ne_rankPrefix _ _ _ _ _ _
            change (s.mem.putCell _ _).cell _ = _
            rw [DistState.cell_putCell_ne _ hqp]
            apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.writePrefix src acc, by simp [extK23Next, hval], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · have hqp : perRankBufAddr s'.val d.val ≠ rankPrefixAddr src r.val :=
              (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm
            change (s.mem.putCell _ _).cell _ = _
            rw [DistState.cell_putCell_ne _ hqp]
            apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; rw [atPC]; exact ⟨.writePrefix src acc, by simp [extK23Next, hval], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · by_cases hqp : rankPrefixAddr s'.val d.val = rankPrefixAddr src r.val
            · obtain ⟨hs_eq, hd_eq⟩ := rankPrefixAddr_inj hqp
              have hsr' : s' = ⟨src, hval⟩ := Fin.ext hs_eq
              have hdr' : d = r := Fin.ext hd_eq
              subst hsr'; subst hdr'
              change (s.mem.putCell _ _).cell _ = _
              simp [hacc_eq, endOffset_eq_prefixSum_succ]
            · change (s.mem.putCell _ _).cell _ = _
              rw [DistState.cell_putCell_ne _ hqp]
              apply hrp_inv s' d
              by_cases hrr : d = r
              · subst hrr; simp only [Function.update_self] at hpast
                have hne_s : s'.val ≠ src := fun e => hqp (by rw [e])
                have hlt : s'.val < src := by
                  split_ifs at hpast with hnxt
                  · simp [extK23PastPrefix] at hpast; omega
                  · have := s'.isLt; omega
                rw [atPC]; exact ⟨.writePrefix src acc, by simp [extK23Next, hval], hlt⟩
              · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
        | bar2Arrive =>
          simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))]; exact hacc_inv r'
          · apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.bar2Arrive, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; rw [atPC]; exact ⟨.bar2Arrive, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.bar2Arrive, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
        | bar2Wait =>
          simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
          cases hfire
          refine ⟨fun r' => ?_, fun c s' d slot hpast => ?_, fun s' d hpast => ?_, fun s' d hpast => ?_⟩
          · by_cases hrr : r' = r
            · subst hrr; simp
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))]; exact hacc_inv r'
          · apply hctrl_inv c s' d slot
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.bar2Wait, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hpr_inv s' d
            by_cases hrr : s' = r
            · subst hrr; rw [atPC]; exact ⟨.bar2Wait, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
          · apply hrp_inv s' d
            by_cases hrr : d = r
            · subst hrr; rw [atPC]; exact ⟨.bar2Wait, by simp [extK23Next], trivial⟩
            · simp [Function.update_of_ne (fun e => hrr (notifyAgent_injective e))] at hpast; exact hpast
        | done => simp [extK23Next] at hnx
    | deliver hout _ _ _ _ _ _ => rw [hinv_sl.1] at hout; simp at hout

/-- UNSIGNED. **Multi-channel Repaired K23 `ImplementsAll`:** every complete run produces
`ExtK23Post` (all `4 * numChannels * numRanks` control cells zeroed, exact `rank_prefix_matrix`,
`numRanks` preserved, and frame preservation outside `IsExtK23WrittenRegion`). -/
theorem repairedExtK23_implementsAll (numRanks numChannels numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState) :
    ImplementsAll (repairedExtK23Launch numRanks numChannels numTokens R repairedNotifyVariant) σ₀
      (ExtK23Post numRanks numChannels numTokens R σ₀) := by
  let l := repairedExtK23Launch numRanks numChannels numTokens R repairedNotifyVariant
  have sl := repairedExtK23_singleton numRanks numChannels numTokens R repairedNotifyVariant
  refine ⟨⟨repairedExtK23_soundLaunch numRanks numChannels numTokens R repairedNotifyVariant,
      repairedExtK23_drf numRanks numChannels numTokens R σ₀,
      fun sched f run => repairedExtK23_noFault numRanks numChannels numTokens R repairedNotifyVariant rfl σ₀ run⟩,
    fun sched f run hcomp => ?_⟩
  have hnr := (sl.run_invariants run).2.1
  have hframe := (extK23StructInv_of_run numRanks numChannels numTokens R repairedNotifyVariant σ₀ run).2.2.2
  obtain ⟨-, hctrl, -, hrp⟩ := extK23MemInv_of_run numRanks numChannels numTokens R repairedNotifyVariant σ₀ run
  exact ⟨hnr,
    fun c s d slot => hctrl c s d slot (by rw [hcomp.1 (notifyAgent d)]; trivial),
    fun s d => hrp s d (by rw [hcomp.1 (notifyAgent d)]; trivial),
    hframe⟩

/-- UNSIGNED. **Multi-channel Repaired K23 discharges `AfterNotifyExtDispatchState`:**
any complete run of `repairedExtK23Launch` starting from `σ₀` with `σ₀.numRanks = E.numRanks`
(e.g. directly from `k22MultiRankLaunch`'s final S4 state `f22.mem`, parameterized by
`routingOfK22State = E.toDispatchParams.routing`) discharges `AfterNotifyExtDispatchState E f23.mem`
with ZERO stand-in premises! -/
theorem repairedExtK23_discharges_extDispatch (E : ExtendedDispatchParams)
    (R : MoERouting E.numRanks E.numTokens) (hR : R = E.toDispatchParams.routing)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    {sched : Schedule} {f23 : Config ExtK23PC}
    (run : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens R repairedNotifyVariant)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens R repairedNotifyVariant).initial σ₀)
      sched f23)
    (hComp : Complete f23) :
    AfterNotifyExtDispatchState E f23.mem := by
  obtain ⟨hnr, hctrl, hrp, -⟩ :=
    (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens R σ₀).2 sched f23 run hComp
  refine ⟨hnr.trans hNR, ⟨fun c s d => hctrl c s d ⟨0, by omega⟩,
    fun c s d => hctrl c s d ⟨1, by omega⟩,
    fun c s d => hctrl c s d ⟨3, by omega⟩,
    fun c s d => hctrl c s d ⟨2, by omega⟩,
    fun s d => ?_⟩⟩
  have h1 := hrp s d
  rw [hR] at h1
  exact h1.trans (congrArg (MemCell.of .nat) (endOffset_dispatchParams_eq_endOffset E.toDispatchParams s d))

/-- UNSIGNED. **Negative Control 2 (Unrepaired Multi-Channel K23 Barrier Exit):**
dropping `T.barrier_blocks` exit mode to `.plain` (`unrepairedBarrierVariant`) in multi-channel
K23 breaks `DRF` (`¬ DRF`) for every `2 ≤ numRanks` and every `numChannels`, `numTokens`, `R`, `σ₀`
— directly on the real post-barrier `readPrefix` read of `perRankBufAddr 0 1`! -/
theorem neg_extK23_droppedExitAcquire_not_drf (numRanks numChannels numTokens : Nat)
    (hRanks : 2 ≤ numRanks) (R : MoERouting numRanks numTokens) (σ₀ : DistState) :
    ¬ DRF (repairedExtK23Launch numRanks numChannels numTokens R unrepairedBarrierVariant) σ₀ := by
  intro hdrf
  let l := repairedExtK23Launch numRanks numChannels numTokens R unrepairedBarrierVariant
  have sl := repairedExtK23_singleton numRanks numChannels numTokens R unrepairedBarrierVariant
  obtain ⟨sched, f, run, hcomp⟩ :=
    repairedExtK23_canCompleteFromEveryPrefix numRanks numChannels numTokens R unrepairedBarrierVariant rfl σ₀ [] _ (.nil _)
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, hrpc, hhist, -⟩ := extK23StructInv_of_run numRanks numChannels numTokens R unrepairedBarrierVariant σ₀ run
  let r0 : Fin numRanks := ⟨0, by omega⟩
  let r1 : Fin numRanks := ⟨1, by omega⟩
  -- Prove by snoc-induction that in any complete run, rank 0 emitted a store to `perRankBufAddr 0 1`
  -- and rank 1 emitted a load from `perRankBufAddr 0 1`!
  have hhas_wr : (notifyAgent r0, .access .store (perRankBufAddr 0 1) .plain) ∈ f.trace := by
    have hgo : ∀ {cs : Schedule} {s : Config ExtK23PC},
        Run l (l.initial σ₀) cs s →
        (match s.pc (notifyAgent r0) with
         | none => True
         | some (.ready pc) => extK23PastPerRank 1 pc
         | some (.waiting h t k) => ∃ pc, extK23Next numChannels R unrepairedBarrierVariant r0 pc = .emitGroup h t k ∧
             extK23PastPerRank 1 pc) →
        (notifyAgent r0, .access .store (perRankBufAddr 0 1) .plain) ∈ s.trace := by
      intro cs s rs
      refine Run.induction_snoc (fun s =>
          (match s.pc (notifyAgent r0) with
           | none => True
           | some (.ready pc) => extK23PastPerRank 1 pc
           | some (.waiting h t k) => ∃ pc, extK23Next numChannels R unrepairedBarrierVariant r0 pc = .emitGroup h t k ∧
               extK23PastPerRank 1 pc) →
          (notifyAgent r0, .access .store (perRankBufAddr 0 1) .plain) ∈ s.trace) ?_ ?_ rs
      · intro hp; simp only [l, repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent] at hp
        split_ifs at hp <;> simp [extK23PastPerRank] at hp
      · intro cs' s' u' ch' r_s' ih mv hp
        have hst := extK23StructInv_of_run numRanks numChannels numTokens R unrepairedBarrierVariant σ₀ r_s'
        have hsl := sl.run_invariants r_s'
        cases mv with
        | @segment a pc seg mem atPC hcode _ _ hsucc =>
          rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
          have htr : ({ s' with
              history := s'.history ++ [Occurrence.segment a ((idleSegment a).reads s'.mem) ((idleSegment a).writes s'.mem)],
              pc := Function.update s'.pc a ((l.program a).next pc s'.mem).cursor } : Config ExtK23PC).trace = s'.trace := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          rw [htr]; apply ih
          by_cases ha : a = notifyAgent r0
          · subst ha; rw [atPC]; simp only [Function.update_self, l, repairedExtK23Launch, notifyRank?_notifyAgent] at hp
            have hval := (hst.2.1 r0); rw [atPC] at hval
            cases hnx : extK23Next numChannels R unrepairedBarrierVariant r0 pc with
            | finish =>
              cases pc <;> simp [extK23Next, hval.1] at hnx
              trivial
            | emitGroup h0 t0 k0 =>
              simp only [hnx, Next.cursor] at hp; obtain ⟨pc', hnx', hp'⟩ := hp
              obtain rfl := extK23Next_emit_inj hnx hnx'
              exact hp'
          · simp only [Function.update_of_ne (Ne.symm ha)] at hp; exact hp
        | @fire a h' t' k' final vals atPC _ hevs =>
          obtain ⟨hact, rfl, -⟩ := hsl.2.2.2 a h' t' k' atPC
          cases hevs with
          | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
            cases hrest
            have htr : ({
                mem := mem, history := s'.history ++ [.issued a h'], pending := pend,
                pc := Function.update s'.pc a (some (.ready (k' [v_f]))) } : Config ExtK23PC).trace =
                s'.trace ++ [(a, h'.event)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
            rw [htr, List.mem_append, List.mem_singleton]
            by_cases ha : a = notifyAgent r0
            · subst ha
              have hsr := hst.2.1 r0; rw [atPC] at hsr
              obtain ⟨pc, hnx, hval, -⟩ := hsr
              cases pc with
              | writePerRank peer =>
                simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                by_cases h1 : peer = 1
                · subst h1; exact Or.inr rfl
                · left; apply ih; rw [atPC]
                  simp only [Function.update_self] at hp
                  have hlt : 1 < peer := by split_ifs at hp <;> simp [extK23PastPerRank] at hp <;> omega
                  exact ⟨.writePerRank peer, by simp [extK23Next, hval], hlt⟩
              | zeroCtrl idx =>
                simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                simp only [Function.update_self] at hp
                split_ifs at hp <;> simp [extK23PastPerRank] at hp
              | bar1Arrive | bar1Wait | readPrefix _ _ | writePrefix _ _ | bar2Arrive | bar2Wait =>
                left; apply ih; rw [atPC]; exact ⟨_, hnx, trivial⟩
              | done => simp [extK23Next] at hnx
            · left; apply ih
              simp only [Function.update_of_ne (Ne.symm ha)] at hp; exact hp
        | deliver hout _ _ _ _ _ _ => rw [hsl.1] at hout; simp at hout
    exact hgo run (by rw [hcomp.1 (notifyAgent r0)]; trivial)
  have hhas_rd : (notifyAgent r1, .access .load (perRankBufAddr 0 1) .plain) ∈ f.trace := by
    let pastRead0 : ExtK23PC → Prop
      | .zeroCtrl _ | .writePerRank _ | .bar1Arrive | .bar1Wait => False
      | .readPrefix src _ => 0 < src
      | .writePrefix _ _ | .bar2Arrive | .bar2Wait | .done => True
    have hgo : ∀ {cs : Schedule} {s : Config ExtK23PC},
        Run l (l.initial σ₀) cs s →
        (match s.pc (notifyAgent r1) with
         | none => True
         | some (.ready pc) => pastRead0 pc
         | some (.waiting h t k) => ∃ pc, extK23Next numChannels R unrepairedBarrierVariant r1 pc = .emitGroup h t k ∧
             pastRead0 pc) →
        (notifyAgent r1, .access .load (perRankBufAddr 0 1) .plain) ∈ s.trace := by
      intro cs s rs
      refine Run.induction_snoc (fun s =>
          (match s.pc (notifyAgent r1) with
           | none => True
           | some (.ready pc) => pastRead0 pc
           | some (.waiting h t k) => ∃ pc, extK23Next numChannels R unrepairedBarrierVariant r1 pc = .emitGroup h t k ∧
               pastRead0 pc) →
          (notifyAgent r1, .access .load (perRankBufAddr 0 1) .plain) ∈ s.trace) ?_ ?_ rs
      · intro hp; simp only [l, repairedExtK23Launch, Launch.initial, notifyRank?_notifyAgent] at hp
        split_ifs at hp <;> simp [pastRead0] at hp
      · intro cs' s' u' ch' r_s' ih mv hp
        have hst := extK23StructInv_of_run numRanks numChannels numTokens R unrepairedBarrierVariant σ₀ r_s'
        have hsl := sl.run_invariants r_s'
        cases mv with
        | @segment a pc seg mem atPC hcode _ _ hsucc =>
          rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
          have htr : ({ s' with
              history := s'.history ++ [Occurrence.segment a ((idleSegment a).reads s'.mem) ((idleSegment a).writes s'.mem)],
              pc := Function.update s'.pc a ((l.program a).next pc s'.mem).cursor } : Config ExtK23PC).trace = s'.trace := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          rw [htr]; apply ih
          by_cases ha : a = notifyAgent r1
          · subst ha; rw [atPC]; simp only [Function.update_self, l, repairedExtK23Launch, notifyRank?_notifyAgent] at hp
            have hval := (hst.2.1 r1); rw [atPC] at hval
            cases hnx : extK23Next numChannels R unrepairedBarrierVariant r1 pc with
            | finish => cases pc <;> simp [extK23Next, hval.1] at hnx; trivial
            | emitGroup h0 t0 k0 =>
              simp only [hnx, Next.cursor] at hp; obtain ⟨pc', hnx', hp'⟩ := hp
              obtain rfl := extK23Next_emit_inj hnx hnx'
              exact hp'
          · simp only [Function.update_of_ne (Ne.symm ha)] at hp; exact hp
        | @fire a h' t' k' final vals atPC _ hevs =>
          obtain ⟨hact, rfl, -⟩ := hsl.2.2.2 a h' t' k' atPC
          cases hevs with
          | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
            cases hrest
            have htr : ({
                mem := mem, history := s'.history ++ [.issued a h'], pending := pend,
                pc := Function.update s'.pc a (some (.ready (k' [v_f]))) } : Config ExtK23PC).trace =
                s'.trace ++ [(a, h'.event)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
            rw [htr, List.mem_append, List.mem_singleton]
            by_cases ha : a = notifyAgent r1
            · subst ha
              have hsr := hst.2.1 r1; rw [atPC] at hsr
              obtain ⟨pc, hnx, hval, -⟩ := hsr
              cases pc with
              | readPrefix src acc =>
                simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                by_cases h0 : src = 0
                · subst h0; exact Or.inr rfl
                · left; apply ih; rw [atPC]
                  exact ⟨.readPrefix src acc, by simp [extK23Next, hval], by simp [pastRead0]; omega⟩
              | writePrefix src acc =>
                left; apply ih; rw [atPC]; exact ⟨.writePrefix src acc, hnx, trivial⟩
              | zeroCtrl idx =>
                simp only [extK23Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx; simp only [Function.update_self] at hp
                split_ifs at hp <;> simp [pastRead0] at hp
              | writePerRank peer =>
                simp only [extK23Next, hval, ↓reduceDIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx; simp only [Function.update_self] at hp
                split_ifs at hp <;> simp [pastRead0] at hp
              | bar1Arrive =>
                simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
                simp [pastRead0] at hp
              | bar1Wait =>
                simp only [extK23Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
                simp [pastRead0] at hp
              | bar2Arrive | bar2Wait =>
                left; apply ih; rw [atPC]; exact ⟨_, hnx, trivial⟩
              | done => simp [extK23Next] at hnx
            · left; apply ih
              simp only [Function.update_of_ne (Ne.symm ha)] at hp; exact hp
        | deliver hout _ _ _ _ _ _ => rw [hsl.1] at hout; simp at hout
    exact hgo run (by rw [hcomp.1 (notifyAgent r1)]; trivial)
  obtain ⟨iw, hiw_lt, hiw_ev⟩ := exists_history_idx_of_trace_mem hhas_wr
  obtain ⟨ir, hir_lt, hir_ev⟩ := exists_history_idx_of_trace_mem hhas_rd
  obtain ⟨ow, how, heow⟩ := Option.bind_eq_some_iff.mp hiw_ev
  obtain ⟨or_, hor, heor⟩ := Option.bind_eq_some_iff.mp hir_ev
  have how_own : ow.owner = notifyAgent r0 := by
    cases ow with
    | segment => simp [Occurrence.event?] at heow
    | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heow; exact congrArg Prod.fst heow
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
  have hor_own : or_.owner = notifyAgent r1 := by
    cases or_ with
    | segment => simp [Occurrence.event?] at heor
    | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heor; exact congrArg Prod.fst heor
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hor)).2.1 a' t' st')
  have hne_own : ow.owner ≠ or_.owner := by
    rw [how_own, hor_own]; intro h; have := congrArg Fin.val (notifyAgent_injective h); simp [r0, r1] at this
  have hne_idx : iw ≠ ir := by rintro rfl; rw [how] at hor; cases hor; exact hne_own rfl
  have hacc_ow : ow.access (perRankBufAddr 0 1) .store .plain := by
    cases ow with
    | segment => simp [Occurrence.event?] at heow
    | issued a' e' =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heow
      simp [Occurrence.access, heow.2, Event.accesses]
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
  have hacc_or : or_.access (perRankBufAddr 0 1) .load .plain := by
    cases or_ with
    | segment => simp [Occurrence.event?] at heor
    | issued a' e' =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heor
      simp [Occurrence.access, heor.2, Event.accesses]
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hor)).2.1 a' t' st')
  have hprog := fun o ho => (hinv_sl.2.2.1 o ho).1
  have hnoDel := fun o ho => (hinv_sl.2.2.1 o ho).2.1
  have hnoInit := fun o ho => (hinv_sl.2.2.1 o ho).2.2
  have hplainWait : ∀ o ∈ f.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain := by
    intro o ho a c cmp n m heo
    obtain ⟨idx', hidx'_lt, hidx'_eq⟩ := List.mem_iff_getElem.mp ho
    have hcls := hhist idx' o a (.wait c cmp n m) ((List.getElem?_eq_getElem hidx'_lt).trans (congrArg some hidx'_eq)) heo
    exact (hcls.2.2.1 c cmp n m rfl).2.2
  have hplainNonBar : ∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier) := by
    intro o ho a e heo
    obtain ⟨idx', hidx'_lt, hidx'_eq⟩ := List.mem_iff_getElem.mp ho
    have hcls := hhist idx' o a e ((List.getElem?_eq_getElem hidx'_lt).trans (congrArg some hidx'_eq)) heo
    exact ⟨hcls.2.2.2.1, fun b hb => by rw [hcls.2.1 b hb]; trivial⟩
  apply hdrf sched f run
  rcases Nat.lt_or_gt_of_ne hne_idx with hlt | hgt
  · exact dataRace_of_plain_cross_owner hprog hnoDel hnoInit hplainWait hplainNonBar hlt how hor
      hacc_ow hacc_or (Or.inl rfl) hne_own
  · exact dataRace_of_plain_cross_owner hprog hnoDel hnoInit hplainWait hplainNonBar hgt hor how
      hacc_or hacc_ow (Or.inr rfl) hne_own.symm

/-! ### 2.2 Multi-Channel Repaired K24 (`cached_notify_dispatch_main`, arbitrary `numChannels ≥ 1`) -/

/-- Control-flow states for multi-channel K24 (`cached_notify_dispatch_main`, `DD:198–221`)
across arbitrary `numRanks` and `numChannels ≥ 1`. -/
inductive ExtK24PC where
  | zeroCtrl (idx : Nat)
  | barArrive
  | barWait
  | peerProbe
  | done
  deriving DecidableEq, Repr

/-- Barrier progress stage (`0..2`) of an `ExtK24PC` matching `expectedTwoRoundBar`. -/
def extK24BarStage : ExtK24PC → Nat
  | .zeroCtrl _ => 0
  | .barArrive => 0
  | .barWait => 1
  | .peerProbe => 2
  | .done => 2

/-- Step function for multi-channel K24 (`cached_notify_dispatch_main`):
1. Re-zeroes all `4 * numChannels * numRanks` local channel control slots (`channel_start_offset`,
   `channel_end_offset`, `channel_head_idx`, `channel_tail_idx`) on rank `r`;
2. Executes repaired `T.barrier_blocks` (`DD:208`) with exit mode `v.barrierExitMode`;
3. Optionally executes a post-barrier peer probe (`probePeer = true`, used exclusively by the
   `extK24PeerProbeLaunch` negative control).
All cached metadata (`rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`) is untouched. -/
def extK24Next (numRanks numChannels : Nat) (v : NotifyVariant) (probePeer : Bool)
    (r : Fin numRanks) : ExtK24PC → Next ExtK24PC
  | .zeroCtrl idx =>
    if idx < 4 * numChannels * numRanks then
      let slot : Fin 4 := ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
      let rem := idx / 4
      let c := rem / numRanks
      let s := rem % numRanks
      let nxt := if idx + 1 < 4 * numChannels * numRanks then .zeroCtrl (idx + 1) else .barArrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (extCtrlAddr c s r.val slot) .plain
          data := .store (.of .nat 0) }
        [] (fun _ => nxt)
    else .finish
  | .barArrive =>
    .emitGroup
      { actor := notifyAgent r
        event := .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ }
      [] (fun _ => .barWait)
  | .barWait =>
    .emitGroup
      { actor := notifyAgent r
        event := .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode }
      [] (fun _ => if probePeer && 0 < numChannels then .peerProbe else .done)
  | .peerProbe =>
    if 0 < numChannels then
      .emitGroup
        { actor := notifyAgent r
          event := .access .load (chHeadAddr 0 0 ((r.val + 1) % numRanks)) .plain }
        [] (fun _ => .done)
    else .finish
  | .done => .finish

/-- Core multi-channel K24 S4 launch parameterized by `probePeer`. -/
def extK24LaunchCore (numRanks numChannels : Nat) (v : NotifyVariant) (probePeer : Bool) :
    Launch ExtK24PC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        match notifyRank? numRanks a with
        | some r => extK24Next numRanks numChannels v probePeer r pc
        | none => .finish }
  start a :=
    match notifyRank? numRanks a with
    | some _ => some (if 0 < numChannels then .zeroCtrl 0 else .barArrive)
    | none => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (notifyRoster numRanks) else none
  cells := notifyCellWrites

/-- UNSIGNED. **Multi-channel Repaired K24 S4 Launch (`cached_notify_dispatch_main`):**
re-zeroes all `4 * numChannels * numRanks` multi-channel control slots under repaired
`T.barrier_blocks` while preserving cached `rank_prefix_matrix`, `recv_topk_idx`, and
`recv_topk_weights`. -/
def repairedExtK24Launch (numRanks numChannels : Nat)
    (v : NotifyVariant := repairedNotifyVariant) : Launch ExtK24PC :=
  extK24LaunchCore numRanks numChannels v Bool.false

/-- UNSIGNED. Multi-channel K24 peer-probe harness (appends a post-barrier peer load of
`chHeadAddr 0 0 ((r + 1) % numRanks)` for the E-TS19 negative control). -/
def extK24PeerProbeLaunch (numRanks numChannels : Nat) (v : NotifyVariant) : Launch ExtK24PC :=
  extK24LaunchCore numRanks numChannels v Bool.true

/-- Exact postcondition of `repairedExtK24Launch`: all `4 * numChannels * numRanks` channel
control slots zeroed, `numRanks` preserved, and EVERY address outside `IsExtCtrlRegion` preserved! -/
def ExtK24Post (numRanks numChannels : Nat) (σ₀ : DistState) (f : Config ExtK24PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks) (slot : Fin 4),
    f.mem.cell (extCtrlAddr c.val s.val d.val slot) = .of .nat 0) ∧
  (∀ p, ¬ IsExtCtrlRegion p.region → f.mem.cell p = σ₀.cell p)

private theorem extK24_singleton (numRanks numChannels : Nat) (v : NotifyVariant)
    (probePeer : Bool) :
    SingletonLaunch (extK24LaunchCore numRanks numChannels v probePeer) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    dsimp only [extK24LaunchCore] at hnx
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hnx
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      simp only [hr] at hnx
      cases pc with
      | zeroCtrl idx =>
        dsimp only [extK24Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | barArrive | barWait => cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
      | peerProbe =>
        dsimp only [extK24Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | done => cases hnx
  grid a c hstart hcta := by
    dsimp only [extK24LaunchCore] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hstart
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha; simp [notifyAgent, Agent.cta?] at hcta; subst hcta; rfl
  cells_eq := rfl

private abbrev extK24PCValid (numRanks numChannels : Nat) (probePeer : Bool) : ExtK24PC → Prop
  | .zeroCtrl idx => idx < 4 * numChannels * numRanks
  | .barArrive | .barWait | .done => True
  | .peerProbe => probePeer = Bool.true ∧ 0 < numChannels

private abbrev extK24PastZero (idx : Nat) : ExtK24PC → Prop
  | .zeroCtrl i => idx < i
  | _ => True

private def extK24Inv (numRanks numChannels : Nat) (v : NotifyVariant) (probePeer : Bool)
    (σ₀ : DistState) (f : Config ExtK24PC) : Prop :=
  (∀ a, notifyRank? numRanks a = none → f.pc a = none) ∧
  (∀ r : Fin numRanks,
    match f.pc (notifyAgent r) with
    | some (.ready pc) =>
      extK24PCValid numRanks numChannels probePeer pc ∧
      barrierTraceOf (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK24BarStage pc) ∧
      (∀ (c : Fin numChannels) (s : Fin numRanks) (slot : Fin 4),
        extK24PastZero ((c.val * numRanks + s.val) * 4 + slot.val) pc →
        f.mem.cell (extCtrlAddr c.val s.val r.val slot) = .of .nat 0 ∧
        (notifyAgent r, .access .store (extCtrlAddr c.val s.val r.val slot) .plain) ∈ f.trace) ∧
      (pc = .done → probePeer = Bool.true → 0 < numChannels →
        (notifyAgent r, .access .load (chHeadAddr 0 0 ((r.val + 1) % numRanks)) .plain) ∈ f.trace)
    | some (.waiting h t k) =>
      ∃ pc, extK24Next numRanks numChannels v probePeer r pc = .emitGroup h t k ∧
        extK24PCValid numRanks numChannels probePeer pc ∧
        barrierTraceOf (notifyAgent r) f.trace =
          expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK24BarStage pc) ∧
        (∀ (c : Fin numChannels) (s : Fin numRanks) (slot : Fin 4),
          extK24PastZero ((c.val * numRanks + s.val) * 4 + slot.val) pc →
          f.mem.cell (extCtrlAddr c.val s.val r.val slot) = .of .nat 0 ∧
          (notifyAgent r, .access .store (extCtrlAddr c.val s.val r.val slot) .plain) ∈ f.trace) ∧
        (pc = .done → probePeer = Bool.true → 0 < numChannels →
          (notifyAgent r, .access .load (chHeadAddr 0 0 ((r.val + 1) % numRanks)) .plain) ∈ f.trace)
    | none =>
      barrierTraceOf (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) 2 ∧
      (∀ (c : Fin numChannels) (s : Fin numRanks) (slot : Fin 4),
        f.mem.cell (extCtrlAddr c.val s.val r.val slot) = .of .nat 0 ∧
        (notifyAgent r, .access .store (extCtrlAddr c.val s.val r.val slot) .plain) ∈ f.trace) ∧
      (probePeer = Bool.true → 0 < numChannels →
        (notifyAgent r, .access .load (chHeadAddr 0 0 ((r.val + 1) % numRanks)) .plain) ∈ f.trace)) ∧
  (∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
    (∃ r : Fin numRanks, a = notifyAgent r) ∧
    (∀ b, e.bump? = some b → b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
    (∀ c cmp n m, e = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
    (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
    (probePeer = Bool.false → ∀ ak p m, (ak, p, m) ∈ e.accesses →
      ∃ r : Fin numRanks, a = notifyAgent r ∧ ak = .store ∧ m = .plain ∧
        ∃ c s slot, p = extCtrlAddr c s r.val slot)) ∧
  (∀ p, ¬ IsExtCtrlRegion p.region → f.mem.cell p = σ₀.cell p)

private theorem extK24Inv_of_run (numRanks numChannels : Nat) (v : NotifyVariant) (probePeer : Bool)
    (σ₀ : DistState) {sched : Schedule} {f : Config ExtK24PC}
    (run : Run (extK24LaunchCore numRanks numChannels v probePeer)
      ((extK24LaunchCore numRanks numChannels v probePeer).initial σ₀) sched f) :
    extK24Inv numRanks numChannels v probePeer σ₀ f := by
  let l := extK24LaunchCore numRanks numChannels v probePeer
  have sl := extK24_singleton numRanks numChannels v probePeer
  refine Run.induction_snoc (extK24Inv numRanks numChannels v probePeer σ₀) ?_ ?_ run
  · refine ⟨fun a ha => by simp [extK24LaunchCore, Launch.initial, ha], fun r => ?_,
      fun _ ho => by simp [Launch.initial] at ho, fun _ _ => rfl⟩
    simp only [extK24LaunchCore, Launch.initial, notifyRank?_notifyAgent, barrierTraceOf]
    by_cases hc : 0 < numChannels
    · simp only [hc, ↓reduceIte, Option.map_some, extK24PCValid, extK24BarStage, expectedTwoRoundBar, List.take_zero]
      have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
      exact ⟨Nat.mul_pos (Nat.mul_pos (by omega) hc) hnr, rfl, fun c s slot hp => by simp [extK24PastZero] at hp,
        fun h => by cases h⟩
    · simp only [hc, ↓reduceIte, Option.map_some, extK24PCValid, extK24BarStage, expectedTwoRoundBar, List.take_zero]
      exact ⟨trivial, rfl, fun c => absurd (Nat.lt_of_le_of_lt (Nat.zero_le _) c.isLt) hc, fun h => by cases h⟩
  · intro cs s u ch r_s ⟨hnone, hrpc, hhist, hframe⟩ mv
    have hinv_sl := sl.run_invariants r_s
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
      obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha
      have hsr := hrpc r; rw [atPC] at hsr
      obtain ⟨hval, hbar, hmem_r, hpr_r⟩ := hsr
      have htr_eq : ({ s with
          history := s.history ++ [Occurrence.segment (notifyAgent r) ((idleSegment (notifyAgent r)).reads s.mem) ((idleSegment (notifyAgent r)).writes s.mem)],
          pc := Function.update s.pc (notifyAgent r) ((l.program (notifyAgent r)).next pc s.mem).cursor } : Config ExtK24PC).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨fun b hb => ?_, fun r' => ?_, fun o ho a' e heo => ?_, hframe⟩
      · have hba : b ≠ notifyAgent r := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
        simp [Function.update_of_ne hba, hnone b hb]
      · rw [htr_eq]
        by_cases hrr : r' = r
        · subst hrr
          simp only [Function.update_self, extK24LaunchCore, notifyRank?_notifyAgent]
          cases hnx : extK24Next numRanks numChannels v probePeer r' pc with
          | finish =>
            simp only [Next.cursor]
            cases pc with
            | zeroCtrl idx => simp [extK24Next, hval] at hnx
            | barArrive | barWait => simp [extK24Next] at hnx
            | peerProbe => simp [extK24Next, hval.2] at hnx
            | done => exact ⟨hbar, fun c s' slot => hmem_r c s' slot trivial, hpr_r rfl⟩
          | emitGroup h0 t0 k0 =>
            simp only [Next.cursor]
            exact ⟨pc, hnx, hval, hbar, hmem_r, hpr_r⟩
        · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne]; exact hrpc r'
      · simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hhist o ho a' e heo
        · simp [Occurrence.event?] at heo
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, hni⟩ := hinv_sl.2.2.2 a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
        obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
        have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
        subst ha
        have hsr := hrpc r; rw [atPC] at hsr
        obtain ⟨pc, hnx, hval, hbar, hmem_r, hpr_r⟩ := hsr
        have htr_snoc : ({
            mem := mem, history := s.history ++ [.issued (notifyAgent r) h'], pending := pend,
            pc := Function.update s.pc (notifyAgent r) (some (.ready (k' [v_f]))) } : Config ExtK24PC).trace =
            s.trace ++ [(notifyAgent r, h'.event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
        have hbar_other : ∀ r' : Fin numRanks, r' ≠ r →
            barrierTraceOf (notifyAgent r') (s.trace ++ [(notifyAgent r, h'.event)]) =
              barrierTraceOf (notifyAgent r') s.trace :=
          fun r' hne => barrierTraceOf_snoc_ne (fun e => hne (notifyAgent_injective e).symm)
        -- Helper: membrane preservation for other ranks `r' ≠ r`
        have hmem_other : ∀ (r' : Fin numRanks), r' ≠ r →
            ∀ (c : Fin numChannels) (s' : Fin numRanks) (slot : Fin 4),
              mem.cell (extCtrlAddr c.val s'.val r'.val slot) = s.mem.cell (extCtrlAddr c.val s'.val r'.val slot) := by
          intro r' hne c s' slot
          cases pc with
          | zeroCtrl idx =>
            simp only [extK24Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
            cases hfire
            have hne_addr : extCtrlAddr c.val s'.val r'.val slot ≠
                extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ :=
              fun heq => hne (Fin.ext (extCtrlAddr_inj heq).2.2.1)
            change (s.mem.putCell _ _).cell _ = _
            exact DistState.cell_putCell_ne _ hne_addr _
          | barArrive => simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hfire; rfl
          | barWait => simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hfire; rfl
          | peerProbe => simp only [extK24Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hfire; rfl
          | done => simp [extK24Next] at hnx
        have htr_mem_mono : ∀ x, x ∈ s.trace → x ∈ s.trace ++ [(notifyAgent r, h'.event)] :=
          fun _ hx => List.mem_append_left _ hx
        have hstep_r :
            extK24PCValid numRanks numChannels probePeer (k' [v_f]) ∧
            barrierTraceOf (notifyAgent r) (s.trace ++ [(notifyAgent r, h'.event)]) =
              expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK24BarStage (k' [v_f])) ∧
            (∀ (c : Fin numChannels) (s' : Fin numRanks) (slot : Fin 4),
              extK24PastZero ((c.val * numRanks + s'.val) * 4 + slot.val) (k' [v_f]) →
              mem.cell (extCtrlAddr c.val s'.val r.val slot) = .of .nat 0 ∧
              (notifyAgent r, .access .store (extCtrlAddr c.val s'.val r.val slot) .plain) ∈
                s.trace ++ [(notifyAgent r, h'.event)]) ∧
            (k' [v_f] = .done → probePeer = Bool.true → 0 < numChannels →
              (notifyAgent r, .access .load (chHeadAddr 0 0 ((r.val + 1) % numRanks)) .plain) ∈
                s.trace ++ [(notifyAgent r, h'.event)]) ∧
            ((∃ r0 : Fin numRanks, notifyAgent r = notifyAgent r0) ∧
             (∀ b, h'.event.bump? = some b → b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
             (∀ c cmp n m, h'.event = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
             (∀ c m, h'.event.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
             (probePeer = Bool.false → ∀ ak p m, (ak, p, m) ∈ h'.event.accesses →
               ∃ r0 : Fin numRanks, notifyAgent r = notifyAgent r0 ∧ ak = .store ∧ m = .plain ∧
                 ∃ c s' slot, p = extCtrlAddr c s' r0.val slot)) ∧
            (∀ p, ¬ IsExtCtrlRegion p.region → mem.cell p = σ₀.cell p) := by
          cases pc with
          | zeroCtrl idx =>
            simp only [extK24Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨by split_ifs with h <;> simp [extK24PCValid, h], ?_, ?_, ?_, ?_, ?_⟩
            · have hstg : extK24BarStage (if idx + 1 < 4 * numChannels * numRanks then .zeroCtrl (idx + 1) else .barArrive) = 0 := by
                split_ifs <;> rfl
              rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · intro c s' slot hpast
              by_cases hqp : extCtrlAddr c.val s'.val r.val slot =
                  extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
              · rw [hqp]; refine ⟨by change (s.mem.putCell _ _).cell _ = _; simp, List.mem_append_right _ (List.mem_singleton_self _)⟩
              · have hlt : (c.val * numRanks + s'.val) * 4 + slot.val < idx + 1 := by
                  split_ifs at hpast with hnxt
                  · exact hpast
                  · exact Nat.lt_of_lt_of_le (extCtrlIdx_decode c.isLt s'.isLt slot).1 (by omega)
                have hne_idx : (c.val * numRanks + s'.val) * 4 + slot.val ≠ idx := by
                  intro heq; apply hqp
                  obtain ⟨-, h1, h2, h3⟩ := extCtrlIdx_decode c.isLt s'.isLt slot
                  rw [← heq, h2, h3]; congr 1; exact Fin.ext h1.symm
                have ⟨h1, h2⟩ := hmem_r c s' slot (by omega)
                refine ⟨?_, List.mem_append_left _ h2⟩
                change (s.mem.putCell _ _).cell _ = _
                rw [DistState.cell_putCell_ne _ hqp, h1]
            · intro hdone; split_ifs at hdone
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel; exact hrel.2.2.symm),
                fun _ ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact ⟨r, rfl, rfl, rfl, _, _, _, rfl⟩
            · intro q hq
              have hne : q ≠ extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ :=
                fun e => hq (e ▸ extCtrlAddr_region _ _ _ _)
              change (s.mem.putCell _ _).cell q = _
              rw [DistState.cell_putCell_ne _ hne, hframe q hq]
          | barArrive =>
            simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨trivial, ?_, fun c s' slot _ => ⟨(hmem_r c s' slot trivial).1, List.mem_append_left _ (hmem_r c s' slot trivial).2⟩,
              (fun h => by cases h), ?_, hframe⟩
            · dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩), hbar]; rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simpa [Event.bump?] using hb.symm), (fun _ _ _ _ hw => by cases hw),
                (fun c _ hrel hnb => by simp [Event.releaseOf?] at hrel; have hb : notifyBarrierCounter.IsBarrier := trivial; exact absurd (hrel.1 ▸ hb) hnb),
                fun _ _ _ _ hacc => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hacc⟩
          | barWait =>
            simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨?_, ?_, fun c s' slot _ => ⟨(hmem_r c s' slot trivial).1, List.mem_append_left _ (hmem_r c s' slot trivial).2⟩,
              ?_, ?_, hframe⟩
            · split_ifs with h <;> simp [extK24PCValid] at h ⊢
              exact h
            · have hstg : extK24BarStage (if probePeer && 0 < numChannels then .peerProbe else .done) = 2 := by
                split_ifs <;> rfl
              rw [hstg]; dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl⟩), hbar]; rfl
            · intro hdone hp hch; simp [hp, hch] at hdone
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun c cmp n m hw => by cases hw; exact ⟨rfl, rfl, rfl⟩),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel),
                fun _ _ _ _ hacc => by simp [Event.accesses, notifyBarrierCounter] at hacc⟩
          | peerProbe =>
            simp only [extK24Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨trivial, ?_, fun c s' slot _ => ⟨(hmem_r c s' slot trivial).1, List.mem_append_left _ (hmem_r c s' slot trivial).2⟩,
              fun _ _ _ => List.mem_append_right _ (List.mem_singleton_self _), ?_, hframe⟩
            · rw [barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?, AccessKind.writes] at hrel),
                fun hpf => absurd (hpf.symm.trans hval.1) (by decide)⟩
          | done => simp [extK24Next] at hnx
        obtain ⟨hval', hbar', hmem', hpr', hev_cls, hframe'⟩ := hstep_r
        refine ⟨fun b hb => ?_, fun r' => ?_, fun o ho a' e heo => ?_, hframe'⟩
        · have hba : b ≠ notifyAgent r := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
          simp [Function.update_of_ne hba, hnone b hb]
        · rw [htr_snoc]
          by_cases hrr : r' = r
          · subst hrr; simp only [Function.update_self]; exact ⟨hval', hbar', hmem', hpr'⟩
          · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
            simp only [Function.update_of_ne hne, hbar_other r' hrr]
            have hsr' := hrpc r'
            cases hpc' : s.pc (notifyAgent r') with
            | none =>
              rw [hpc'] at hsr'
              exact ⟨hsr'.1, fun c s' slot => ⟨(hmem_other r' hrr c s' slot).trans (hsr'.2.1 c s' slot).1, htr_mem_mono _ (hsr'.2.1 c s' slot).2⟩,
                fun hp hc => htr_mem_mono _ (hsr'.2.2 hp hc)⟩
            | some cur' =>
              rw [hpc'] at hsr'
              cases cur' with
              | ready pc' =>
                exact ⟨hsr'.1, hsr'.2.1, fun c s' slot hp => ⟨(hmem_other r' hrr c s' slot).trans (hsr'.2.2.1 c s' slot hp).1, htr_mem_mono _ (hsr'.2.2.1 c s' slot hp).2⟩,
                  fun hd hp hc => htr_mem_mono _ (hsr'.2.2.2 hd hp hc)⟩
              | waiting h0 t0 k0 =>
                obtain ⟨pc', hnx', hval0, hbar0, hmem0, hpr0⟩ := hsr'
                exact ⟨pc', hnx', hval0, hbar0, fun c s' slot hp => ⟨(hmem_other r' hrr c s' slot).trans (hmem0 c s' slot hp).1, htr_mem_mono _ (hmem0 c s' slot hp).2⟩,
                  fun hd hp hc => htr_mem_mono _ (hpr0 hd hp hc)⟩
        · simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho a' e heo
          · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
            obtain ⟨rfl, rfl⟩ := heo
            rw [hact]; exact hev_cls
    | deliver hout _ _ _ _ _ _ => rw [hinv_sl.1] at hout; simp at hout

/-- UNSIGNED. Unconditional `SoundLaunch` for multi-channel K24 (`extK24LaunchCore`). -/
theorem extK24_soundLaunch (numRanks numChannels : Nat) (v : NotifyVariant) (probePeer : Bool) :
    SoundLaunch (extK24LaunchCore numRanks numChannels v probePeer) := by
  apply (extK24_singleton numRanks numChannels v probePeer).soundLaunch_of_rosters
  intro σ₀ sched f run
  obtain ⟨-, hrpc, hhist, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
  refine rosterDiscipline_of_all_ranks_expectedTwoRoundBar (numRanks := numRanks)
    (acq := v.barrierExitMode) (by simp [extK24LaunchCore]) rfl ?_ ?_
  · intro x hx
    obtain ⟨i, -, hi_ev⟩ := exists_history_idx_of_trace_mem hx
    obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hi_ev
    obtain ⟨⟨r, hr⟩, hb, hw, -, -⟩ := hhist o (List.mem_of_getElem? ho) x.1 x.2 heo
    exact ⟨hr ▸ mem_notifyRoster r, fun b hbm _ => hb b hbm, fun c cmp n m hwe _ => hw c cmp n m hwe⟩
  · intro r
    have h := hrpc r
    cases hpc : f.pc (notifyAgent r) with
    | none => rw [hpc] at h; exact ⟨2, by omega, h.1⟩
    | some cur =>
      rw [hpc] at h
      cases cur with
      | ready pc => exact ⟨extK24BarStage pc, by cases pc <;> simp [extK24BarStage], h.2.1⟩
      | waiting _ _ _ => obtain ⟨pc, -, -, hbar, -, -⟩ := h; exact ⟨extK24BarStage pc, by cases pc <;> simp [extK24BarStage], hbar⟩

theorem repairedExtK24_soundLaunch (numRanks numChannels : Nat)
    (v : NotifyVariant := repairedNotifyVariant) :
    SoundLaunch (repairedExtK24Launch numRanks numChannels v) :=
  extK24_soundLaunch numRanks numChannels v Bool.false

/-- UNSIGNED. Fault-freedom (`¬ Fault`) for multi-channel K24 whenever `v.symmetric = true`. -/
theorem extK24_noFault (numRanks numChannels : Nat) (v : NotifyVariant) (probePeer : Bool)
    (hsymm : v.symmetric = Bool.true) (σ₀ : DistState) {sched : Schedule} {f : Config ExtK24PC}
    (run : Run (extK24LaunchCore numRanks numChannels v probePeer)
      ((extK24LaunchCore numRanks numChannels v probePeer).initial σ₀) sched f) :
    ¬ Fault (extK24LaunchCore numRanks numChannels v probePeer) f := by
  let sl := extK24_singleton numRanks numChannels v probePeer
  obtain ⟨hnone, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
  apply sl.noFault_of_waiting run
  intro a h k hat
  have hne : notifyRank? numRanks a ≠ none := fun hn => by rw [hnone a hn] at hat; cases hat
  obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne
  have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
  subst ha
  have hsr := hrpc r; rw [hat] at hsr
  obtain ⟨pc, hnx, hval, -, -, -⟩ := hsr
  cases pc with
  | zeroCtrl idx =>
    simp only [extK24Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    refine ⟨?_, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
    have hsp := extCtrlAddr_space ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
    rcases hp : extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ with ⟨sp, reg, off⟩
    simp only [hp] at hsp; subst hsp
    exact accessibleBy_notify_access v.symmetric .store r.val reg off .plain (notifyAgent r) (Or.inl hsymm)
  | barArrive =>
    simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r),
      Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
  | barWait =>
    simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_wait v.symmetric .ge (1 * numRanks) v.barrierExitMode (notifyAgent r),
      Or.inr (Or.inr (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl, rfl⟩))⟩
  | peerProbe =>
    simp only [extK24Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .load _ _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inl ⟨_, _, rfl, rfl⟩⟩
  | done => simp [extK24Next] at hnx

/-- UNSIGNED. **Multi-channel Repaired K24 `DRF`:** unconditional for arbitrary `numRanks`,
`numChannels`, and initial state `σ₀` (every access is strictly rank-local in `.global r`). -/
theorem repairedExtK24_drf (numRanks numChannels : Nat) (σ₀ : DistState) :
    DRF (repairedExtK24Launch numRanks numChannels repairedNotifyVariant) σ₀ := by
  let l := repairedExtK24Launch numRanks numChannels repairedNotifyVariant
  have sl := extK24_singleton numRanks numChannels repairedNotifyVariant Bool.false
  intro sched f run hrace
  obtain ⟨i, j, x, y, p, k₁, k₂, m₁, m₂, hij, hx, hy, haccx, haccy, -, -, hnoHB⟩ := hrace
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, -, hhist, -⟩ := extK24Inv_of_run numRanks numChannels repairedNotifyVariant Bool.false σ₀ run
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hnoHB (hb_of_program_order hx hy hij (hinv_sl.2.2.1 x hx_mem).1 (hown ▸ (hinv_sl.2.2.1 y hy_mem).1))
  · have hseg_empty : ∀ o ∈ f.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅ := by
      refine Run.induction_snoc (fun s => ∀ o ∈ s.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅)
        (fun _ ho => by simp [Launch.initial] at ho) ?_ run
      intro _ s _ _ r_s ih mv
      cases mv with
      | @segment a'' pc seg _ _ hcode _ _ _ =>
        simp only [repairedExtK24Launch, extK24LaunchCore] at hcode; subst hcode
        intro o ho a' rd' wr' heq
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact ih o ho a' rd' wr' heq
        · cases heq; exact ⟨rfl, rfl⟩
      | @fire a'' h0 t0 k0 _ _ atPC _ hevs =>
        obtain ⟨-, rfl, -⟩ := (sl.run_invariants r_s).2.2.2 a'' h0 t0 k0 atPC
        cases hevs with
        | cons _ _ _ _ hrest =>
          cases hrest; intro o ho a' rd' wr' heq
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact ih o ho a' rd' wr' heq
          · cases heq
      | deliver hout _ _ _ _ _ _ => rw [sl.no_pending r_s] at hout; simp at hout
    have hx_ev : ∃ e₁, x.event? = some (x.owner, e₁) ∧ (k₁, p, m₁) ∈ e₁.accesses := by
      cases x with
      | segment a rd wr =>
        rcases hseg_empty _ hx_mem a rd wr rfl with ⟨rfl, rfl⟩
        cases k₁ <;> cases m₁ <;> simp [Occurrence.access] at haccx
      | issued a e =>
        have hact : e.actor = a := by
          have := (hinv_sl.2.2.1 _ hx_mem).1; simp [Occurrence.program?, Occurrence.owner] at this; exact this.symm
        exact ⟨e.event, by simp [Occurrence.event?, Occurrence.owner, hact], haccx⟩
      | delivered a t st => exact absurd rfl ((hinv_sl.2.2.1 _ hx_mem).2.1 a t st)
    have hy_ev : ∃ e₂, y.event? = some (y.owner, e₂) ∧ (k₂, p, m₂) ∈ e₂.accesses := by
      cases y with
      | segment a rd wr =>
        rcases hseg_empty _ hy_mem a rd wr rfl with ⟨rfl, rfl⟩
        cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at haccy
      | issued a e =>
        have hact : e.actor = a := by
          have := (hinv_sl.2.2.1 _ hy_mem).1; simp [Occurrence.program?, Occurrence.owner] at this; exact this.symm
        exact ⟨e.event, by simp [Occurrence.event?, Occurrence.owner, hact], haccy⟩
      | delivered a t st => exact absurd rfl ((hinv_sl.2.2.1 _ hy_mem).2.1 a t st)
    obtain ⟨e₁, he₁, hmem₁⟩ := hx_ev
    obtain ⟨e₂, he₂, hmem₂⟩ := hy_ev
    obtain ⟨r₁, hr₁, -, -, c₁, s₁, sl₁, hp₁⟩ := (hhist x hx_mem x.owner e₁ he₁).2.2.2.2 rfl k₁ p m₁ hmem₁
    obtain ⟨r₂, hr₂, -, -, c₂, s₂, sl₂, hp₂⟩ := (hhist y hy_mem y.owner e₂ he₂).2.2.2.2 rfl k₂ p m₂ hmem₂
    have hr_eq : r₁ = r₂ := Fin.ext (extCtrlAddr_inj (hp₁.symm.trans hp₂)).2.2.1
    exact hown (hr₁.trans (congrArg notifyAgent hr_eq) |>.trans hr₂.symm)

private theorem extK24Next_emit_inj {numRanks numChannels : Nat} {v : NotifyVariant}
    {probePeer : Bool} {r : Fin numRanks} {pc₁ pc₂ : ExtK24PC} {h : Emission}
    {t : List Emission} {k : List (Option MemCell) → ExtK24PC}
    (h₁ : extK24Next numRanks numChannels v probePeer r pc₁ = .emitGroup h t k)
    (h₂ : extK24Next numRanks numChannels v probePeer r pc₂ = .emitGroup h t k) :
    pc₁ = pc₂ := by
  have hev : ∀ pc, extK24Next numRanks numChannels v probePeer r pc = .emitGroup h t k →
      (match pc with
       | .zeroCtrl i => h.event = .access .store (extCtrlAddr ((i / 4) / numRanks) ((i / 4) % numRanks) r.val ⟨i % 4, Nat.mod_lt _ (by omega)⟩) .plain
       | .barArrive => h.event = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
       | .barWait => h.event = .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode
       | .peerProbe => h.event = .access .load (chHeadAddr 0 0 ((r.val + 1) % numRanks)) .plain
       | .done => False) := by
    intro pc hpc
    cases pc with
    | zeroCtrl i =>
      dsimp only [extK24Next] at hpc
      by_cases hi : i < 4 * numChannels * numRanks
      · simp only [hi, ↓reduceIte, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
      · simp only [hi, ↓reduceIte] at hpc; cases hpc
    | barArrive | barWait =>
      simp only [extK24Next, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
    | peerProbe =>
      dsimp only [extK24Next] at hpc
      by_cases hc : 0 < numChannels
      · simp only [hc, ↓reduceIte, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
      · simp only [hc, ↓reduceIte] at hpc; cases hpc
    | done => cases hpc
  have e1 := hev pc₁ h₁
  have e2 := hev pc₂ h₂
  cases pc₁ with
  | zeroCtrl i1 =>
    cases pc₂ with
    | zeroCtrl i2 =>
      have hEq := e1.symm.trans e2
      simp only [Event.access.injEq] at hEq
      obtain ⟨hc, hs, -, hsl⟩ := extCtrlAddr_inj hEq.2.1
      have hmod : i1 % 4 = i2 % 4 := congrArg Fin.val hsl
      have hq : i1 / 4 = i2 / 4 := by
        rw [← Nat.div_add_mod (i1 / 4) numRanks, ← Nat.div_add_mod (i2 / 4) numRanks, hc, hs]
      exact congrArg ExtK24PC.zeroCtrl (by omega)
    | barArrive | barWait | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | barArrive =>
    cases pc₂ with
    | barArrive => rfl
    | zeroCtrl _ | barWait | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | barWait =>
    cases pc₂ with
    | barWait => rfl
    | zeroCtrl _ | barArrive | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | peerProbe =>
    cases pc₂ with
    | peerProbe => rfl
    | zeroCtrl _ | barArrive | barWait => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | done => exact e1.elim

private def extK24PhaseMeas (numRanks numChannels : Nat) : ExtK24PC → Nat
  | .zeroCtrl idx => (4 * numChannels * numRanks - idx) + 1
  | .barArrive => 1
  | .barWait => 3
  | .peerProbe => 2
  | .done => 1

/-- UNSIGNED. Multi-channel K24 `CanCompleteFromEveryPrefix` (for any `v` with `v.symmetric = true`
and both `probePeer = false` and `probePeer = true`). -/
theorem extK24_canCompleteFromEveryPrefix (numRanks numChannels : Nat)
    (v : NotifyVariant) (probePeer : Bool) (hsymm : v.symmetric = Bool.true) (σ₀ : DistState) :
    CanCompleteFromEveryPrefix (extK24LaunchCore numRanks numChannels v probePeer) σ₀ := by
  let l := extK24LaunchCore numRanks numChannels v probePeer
  have sl := extK24_singleton numRanks numChannels v probePeer
  have hstep_r : ∀ {sched : Schedule} {f : Config ExtK24PC} (r : Fin numRanks),
      Run l (l.initial σ₀) sched f →
      (∀ pc, f.pc (notifyAgent r) = some (.ready pc) →
        ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
          (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
          c_next.pc (notifyAgent r) = (extK24Next numRanks numChannels v probePeer r pc).cursor) ∧
      (∀ h k, f.pc (notifyAgent r) = some (.waiting h [] k) →
        (∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
          n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter) →
        ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
          (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
          ∃ vf, c_next.pc (notifyAgent r) = some (.ready (k [vf]))) := by
    intro sched f r run
    obtain ⟨hnone, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
    constructor
    · intro pc hat
      refine ⟨_, sl.step_segment run hat, fun b hne => by simp [Function.update_of_ne hne], ?_⟩
      simp [extK24LaunchCore, notifyRank?_notifyAgent]
    · intro h k hat hcnt_ok
      have hsr := hrpc r; rw [hat] at hsr
      obtain ⟨pc, hnx, hval, -, -, -⟩ := hsr
      have hgo_fire : ∀ {mem : DistState} {v_f : Option MemCell},
          h.event.AccessibleBy l.symm h.actor → Fire l f.toMachine h mem f.pending v_f →
          ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
            (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
            ∃ vf, c_next.pc (notifyAgent r) = some (.ready (k [vf])) :=
        fun hacc hfire => ⟨_, sl.step_fire_singleton run hat hacc hfire,
          fun b hne => by simp [Function.update_of_ne hne], _, Function.update_self ..⟩
      cases pc with
      | zeroCtrl idx =>
        simp only [extK24Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        have hsp := extCtrlAddr_space ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
        have hacc : (Event.access .store (extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩) .plain).AccessibleBy l.symm (notifyAgent r) := by
          rcases hp : extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ with ⟨sp, reg, off⟩
          simp only [hp] at hsp; subst hsp
          exact accessibleBy_notify_access v.symmetric .store r.val reg off .plain (notifyAgent r) (Or.inl hsymm)
        exact hgo_fire hacc (Fire.store _ _ _ _)
      | barArrive =>
        simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r))
          (Fire.bump _ _ (Counter.value l.initialCount f.trace notifyBarrierCounter) (fun _ => rfl))
      | barWait =>
        simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_wait v.symmetric .ge (1 * numRanks) v.barrierExitMode (notifyAgent r))
          (Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode _ rfl (hcnt_ok (1 * numRanks) rfl))
      | peerProbe =>
        simp only [extK24Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .load _ _ _ .plain (notifyAgent r) (Or.inl hsymm))
          (Fire.load _ _ _)
      | done => simp [extK24Next] at hnx
  -- Phase 1: advance rank `r` until `1 ≤ arrivals r` (stage ≥ 1)
  have hadv1 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK24PC},
      Run l (l.initial σ₀) sched f →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro r
    have hgo : ∀ (fuel : Nat) {sched : Schedule} {f : Config ExtK24PC},
        Run l (l.initial σ₀) sched f →
        (match f.pc (notifyAgent r) with
         | none => True
         | some (.ready pc) => extK24BarStage pc = 0 → 2 * extK24PhaseMeas numRanks numChannels pc ≤ fuel
         | some (.waiting h t k) => ∃ pc, extK24Next numRanks numChannels v probePeer r pc = .emitGroup h t k ∧
             (extK24BarStage pc = 0 → 2 * extK24PhaseMeas numRanks numChannels pc - 1 ≤ fuel)) →
        ∃ cs g, Run l f cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched f run hfuel
        obtain ⟨-, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.1
          simp only at ha; exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr hfuel
          cases cur with
          | ready pc =>
            by_cases hs0 : extK24BarStage pc = 0
            · have hm := hfuel hs0; cases pc <;> simp [extK24BarStage, extK24PhaseMeas] at hs0 hm
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2.1
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK24BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            obtain ⟨pc, hnx, hval, hbar, -, -⟩ := hsr
            obtain ⟨pc', hnx', hm'⟩ := hfuel
            by_cases hs0 : extK24BarStage pc = 0
            · have hpc_eq : pc = pc' := extK24Next_emit_inj hnx hnx'
              subst hpc_eq
              have hm := hm' hs0; cases pc <;> (simp [extK24BarStage, extK24PhaseMeas] at hs0 hm; try omega)
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK24BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
      | succ fuel ih =>
        intro sched f run hfuel
        obtain ⟨-, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.1
          simp only at ha; exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr hfuel
          cases cur with
          | ready pc =>
            by_cases hs0 : extK24BarStage pc = 0
            · have hm := hfuel hs0
              obtain ⟨c1, mv1, hoth1, hpc1⟩ := (hstep_r r run).1 pc hpc
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              have hfuel1 : match c1.pc (notifyAgent r) with
                  | none => True
                  | some (.ready pc') => extK24BarStage pc' = 0 → 2 * extK24PhaseMeas numRanks numChannels pc' ≤ fuel
                  | some (.waiting h t k) => ∃ pc', extK24Next numRanks numChannels v probePeer r pc' = .emitGroup h t k ∧
                      (extK24BarStage pc' = 0 → 2 * extK24PhaseMeas numRanks numChannels pc' - 1 ≤ fuel) := by
                rw [hpc1]
                cases hnx : extK24Next numRanks numChannels v probePeer r pc with
                | finish => trivial
                | emitGroup h0 t0 k0 => exact ⟨pc, hnx, fun _ => by omega⟩
              obtain ⟨cs, g, hrg, hothg, harrg, hge1⟩ := ih hrun1 hfuel1
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge1⟩
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2.1
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK24BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar, -, -⟩ := hsr
            obtain ⟨pc', hnx', hm'⟩ := hfuel
            by_cases hs0 : extK24BarStage pc = 0
            · have hpc_eq : pc = pc' := extK24Next_emit_inj hnx hnx'
              subst hpc_eq
              have hm := hm' hs0
              have hnot_wait : ∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
                  n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
                intro n hw
                cases pc with
                | zeroCtrl idx => simp [extK24Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | barArrive => simp [extK24Next] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | _ => simp [extK24BarStage] at hs0
              obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_r r run).2 h k hpc hnot_wait
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              have hfuel1 : match c1.pc (notifyAgent r) with
                  | none => True
                  | some (.ready pc0) => extK24BarStage pc0 = 0 → 2 * extK24PhaseMeas numRanks numChannels pc0 ≤ fuel
                  | some (.waiting h0 t0 k0) => ∃ pc0, extK24Next numRanks numChannels v probePeer r pc0 = .emitGroup h0 t0 k0 ∧
                      (extK24BarStage pc0 = 0 → 2 * extK24PhaseMeas numRanks numChannels pc0 - 1 ≤ fuel) := by
                rw [hpc1]; intro hs0'
                cases pc with
                | zeroCtrl idx =>
                  simp only [extK24Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                  dsimp only at hs0' ⊢; split_ifs at hs0' ⊢ <;> simp [extK24PhaseMeas] at hm ⊢ <;> omega
                | barArrive =>
                  simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                  simp [extK24BarStage] at hs0'
                | _ => simp [extK24BarStage] at hs0
              obtain ⟨cs, g, hrg, hothg, harrg, hge1⟩ := ih hrun1 hfuel1
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge1⟩
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK24BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
    intro sched f run
    obtain ⟨-, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
    have hsr := hrpc r
    refine hgo (2 * (4 * numChannels * numRanks + 2)) run ?_
    cases hpc : f.pc (notifyAgent r) with
    | none => trivial
    | some cur =>
      rw [hpc] at hsr
      cases cur with
      | ready pc => intro hs0; cases pc <;> (simp [extK24BarStage, extK24PhaseMeas] at hs0 ⊢; try omega)
      | waiting _ _ _ =>
        obtain ⟨pc, hnx, -, -, -, -⟩ := hsr
        exact ⟨pc, hnx, fun hs0 => by cases pc <;> (simp [extK24BarStage, extK24PhaseMeas] at hs0 ⊢; try omega)⟩
  -- Phase 2: given `∀ r, 1 ≤ arrivals r`, finish rank `r` (`barWait → peerProbe? → done → none`)
  have hcnt_ge1 : ∀ {sched : Schedule} {f : Config ExtK24PC},
      Run l (l.initial σ₀) sched f →
      (∀ r : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter) →
      1 * numRanks ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
    intro sched f run hall
    obtain ⟨-, -, hhist, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
    have hadds : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = notifyBarrierCounter →
        x.1 ∈ notifyRoster numRanks ∧ b.op = .add ∧ b.amount = 1 := by
      intro x hx b hb _
      obtain ⟨i, -, hi⟩ := exists_history_idx_of_trace_mem hx
      obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hi
      obtain ⟨⟨r, hr⟩, hbm, -, -, -⟩ := hhist o (List.mem_of_getElem? ho) x.1 x.2 heo
      have heq := hbm b hb
      exact ⟨hr ▸ mem_notifyRoster r, by rw [heq], by rw [heq]⟩
    rw [counterValue_eq_sum_arrivals (notifyRoster_nodup numRanks) hadds]
    have hsum := sum_ge_mul_length (members := notifyRoster numRanks)
      (f := fun z => Trace.arrivals f.trace z notifyBarrierCounter) (k := 1)
      (fun z hz => by obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz; exact hall r)
    rw [notifyRoster_length] at hsum; change 1 * numRanks ≤ 0 + _; omega
  have hadv2 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK24PC},
      Run l (l.initial σ₀) sched f →
      (∀ r' : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        g.pc (notifyAgent r) = none := by
    intro r
    have hgo : ∀ (fuel : Nat) {sched : Schedule} {f : Config ExtK24PC},
        Run l (l.initial σ₀) sched f →
        (∀ r' : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
        (match f.pc (notifyAgent r) with
         | none => True
         | some (.ready pc) => 2 * extK24PhaseMeas numRanks numChannels pc ≤ fuel
         | some (.waiting h t k) => ∃ pc, extK24Next numRanks numChannels v probePeer r pc = .emitGroup h t k ∧
             2 * extK24PhaseMeas numRanks numChannels pc - 1 ≤ fuel) →
        ∃ cs g, Run l f cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          g.pc (notifyAgent r) = none := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched f run _ hfuel
        cases hpc : f.pc (notifyAgent r) with
        | none => exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hpc⟩
        | some cur =>
          rw [hpc] at hfuel
          cases cur with
          | ready pc => cases pc <;> simp [extK24PhaseMeas] at hfuel
          | waiting _ _ _ => obtain ⟨pc, -, hm⟩ := hfuel; cases pc <;> (simp [extK24PhaseMeas] at hm; try omega)
      | succ fuel ih =>
        intro sched f run hall1 hfuel
        obtain ⟨-, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none => exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hpc⟩
        | some cur =>
          rw [hpc] at hsr hfuel
          cases cur with
          | ready pc =>
            obtain ⟨c1, mv1, hoth1, hpc1⟩ := (hstep_r r run).1 pc hpc
            have hrun1 := Run.trans run (.cons mv1 (.nil c1))
            have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
              intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
              have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
              unfold Trace.arrivals; rw [htr, List.countP_append]; omega
            have hfuel1 : match c1.pc (notifyAgent r) with
                | none => True
                | some (.ready pc') => 2 * extK24PhaseMeas numRanks numChannels pc' ≤ fuel
                | some (.waiting h0 t0 k0) => ∃ pc', extK24Next numRanks numChannels v probePeer r pc' = .emitGroup h0 t0 k0 ∧
                    2 * extK24PhaseMeas numRanks numChannels pc' - 1 ≤ fuel := by
              rw [hpc1]
              cases hnx : extK24Next numRanks numChannels v probePeer r pc with
              | finish => trivial
              | emitGroup h0 t0 k0 => exact ⟨pc, hnx, by omega⟩
            obtain ⟨cs, g, hrg, hothg, harrg, hnone_g⟩ := ih hrun1 (fun r' => Nat.le_trans (hall1 r') (hle_arr r')) hfuel1
            exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
              fun b hne => (hothg b hne).trans (hoth1 b hne),
              fun r' => Nat.le_trans (hle_arr r') (harrg r'), hnone_g⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar, -, -⟩ := hsr
            obtain ⟨pc', hnx', hm'⟩ := hfuel
            have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
            have h1 := hall1 r
            have hpc_is : pc = .barWait ∨ pc = .peerProbe := by
              cases pc <;> simp [extK24BarStage] at ha0 <;> try omega
              · exact Or.inl rfl
              · exact Or.inr rfl
              · simp [extK24Next] at hnx
            have hpc_eq : pc = pc' := extK24Next_emit_inj hnx hnx'
            subst hpc_eq
            have hwait_ok : ∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
                n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
              intro n hw
              rcases hpc_is with rfl | rfl
              · simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                simp only [Event.wait.injEq] at hw; obtain ⟨-, -, rfl, -⟩ := hw
                exact hcnt_ge1 run hall1
              · simp only [extK24Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                cases hw
            obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_r r run).2 h k hpc hwait_ok
            have hrun1 := Run.trans run (.cons mv1 (.nil c1))
            have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
              intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
              have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
              unfold Trace.arrivals; rw [htr, List.countP_append]; omega
            have hfuel1 : match c1.pc (notifyAgent r) with
                | none => True
                | some (.ready pc0) => 2 * extK24PhaseMeas numRanks numChannels pc0 ≤ fuel
                | some (.waiting h0 t0 k0) => ∃ pc0, extK24Next numRanks numChannels v probePeer r pc0 = .emitGroup h0 t0 k0 ∧
                    2 * extK24PhaseMeas numRanks numChannels pc0 - 1 ≤ fuel := by
              rw [hpc1]
              rcases hpc_is with rfl | rfl
              · simp only [extK24Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                dsimp only; split_ifs <;> simp [extK24PhaseMeas] at hm' ⊢ <;> omega
              · simp only [extK24Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                simp [extK24PhaseMeas] at hm' ⊢; omega
            obtain ⟨cs, g, hrg, hothg, harrg, hnone_g⟩ := ih hrun1 (fun r' => Nat.le_trans (hall1 r') (hle_arr r')) hfuel1
            exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
              fun b hne => (hothg b hne).trans (hoth1 b hne),
              fun r' => Nat.le_trans (hle_arr r') (harrg r'), hnone_g⟩
    intro sched f run hall1
    obtain ⟨-, hrpc, -, -⟩ := extK24Inv_of_run numRanks numChannels v probePeer σ₀ run
    have hsr := hrpc r
    refine hgo 6 run hall1 ?_
    cases hpc : f.pc (notifyAgent r) with
    | none => trivial
    | some cur =>
      rw [hpc] at hsr
      cases cur with
      | ready pc =>
        have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2.1
        have h1 := hall1 r
        cases pc <;> (simp [extK24BarStage, extK24PhaseMeas] at ha0 ⊢; try omega)
      | waiting _ _ _ =>
        obtain ⟨pc, hnx, -, hbar, -, -⟩ := hsr
        have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
        have h1 := hall1 r
        exact ⟨pc, hnx, by cases pc <;> (simp [extK24BarStage, extK24PhaseMeas] at ha0 ⊢; try omega)⟩
  -- Chain Phase 1 then Phase 2 across all ranks `0..numRanks`
  intro sched f run
  have hloop1 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l f cs g ∧
        ∀ r : Fin numRanks, r.val < m → 1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro m; induction m with
    | zero => intro _; exact ⟨[], f, .nil f, fun _ h => by omega⟩
    | succ m ih =>
      intro hm; obtain ⟨cs1, g1, rg1, hge1⟩ := ih (by omega)
      obtain ⟨cs2, g2, rg2, -, hmono, hrm⟩ := hadv1 ⟨m, hm⟩ (Run.trans run rg1)
      refine ⟨cs1 ++ cs2, g2, Run.trans rg1 rg2, fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · exact Nat.le_trans (hge1 r hlt) (hmono r)
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega); subst heq; exact hrm
  obtain ⟨cs1, g1, rg1, hall1⟩ := hloop1 numRanks (Nat.le_refl _)
  have hall1' : ∀ r : Fin numRanks, 1 ≤ Trace.arrivals g1.trace (notifyAgent r) notifyBarrierCounter := fun r => hall1 r r.isLt
  have hloop2 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l g1 cs g ∧
        (∀ r : Fin numRanks, 1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter) ∧
        (∀ r : Fin numRanks, r.val < m → g.pc (notifyAgent r) = none) := by
    intro m; induction m with
    | zero => intro _; exact ⟨[], g1, .nil g1, hall1', fun _ h => by omega⟩
    | succ m ih =>
      intro hm; obtain ⟨cs', g', rg', h1', hnone'⟩ := ih (by omega)
      obtain ⟨cs2, g2, rg2, hoth2, hmono2, hrm⟩ := hadv2 ⟨m, hm⟩ (Run.trans run (Run.trans rg1 rg')) h1'
      refine ⟨cs' ++ cs2, g2, Run.trans rg' rg2, fun r => Nat.le_trans (h1' r) (hmono2 r), fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · have hne : notifyAgent r ≠ notifyAgent ⟨m, hm⟩ := fun e => by
          have := congrArg Fin.val (notifyAgent_injective e); dsimp only at this; omega
        rw [hoth2 (notifyAgent r) hne]; exact hnone' r hlt
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega); subst heq; exact hrm
  obtain ⟨cs2, g2, rg2, -, hall2⟩ := hloop2 numRanks (Nat.le_refl _)
  have rfull := Run.trans run (Run.trans rg1 rg2)
  refine ⟨cs1 ++ cs2, g2, Run.trans rg1 rg2, ?_, fun o ho => by rw [sl.no_pending rfull] at ho; simp at ho⟩
  intro a
  cases hr : notifyRank? numRanks a with
  | none => exact (extK24Inv_of_run numRanks numChannels v probePeer σ₀ rfull).1 a hr
  | some r => rw [notifyRank?_eq_some_iff.mp hr]; exact hall2 r r.isLt

/-- UNSIGNED. Multi-channel Repaired K24 `Completes`. -/
theorem repairedExtK24_completes (numRanks numChannels : Nat) (σ₀ : DistState) :
    Completes (repairedExtK24Launch numRanks numChannels repairedNotifyVariant) σ₀ := by
  obtain ⟨sched, f, hrun, hcomp⟩ :=
    extK24_canCompleteFromEveryPrefix numRanks numChannels repairedNotifyVariant Bool.false rfl σ₀ [] _ (.nil _)
  exact ⟨sched, f, hrun, hcomp, repairedExtK24_drf numRanks numChannels σ₀ sched f hrun⟩

/-- UNSIGNED. Multi-channel Repaired K24 `ImplementsAll` against `ExtK24Post`. -/
theorem repairedExtK24_implementsAll (numRanks numChannels : Nat) (σ₀ : DistState) :
    ImplementsAll (repairedExtK24Launch numRanks numChannels repairedNotifyVariant) σ₀
      (ExtK24Post numRanks numChannels σ₀) := by
  have sl := extK24_singleton numRanks numChannels repairedNotifyVariant Bool.false
  refine ⟨⟨repairedExtK24_soundLaunch numRanks numChannels repairedNotifyVariant,
      repairedExtK24_drf numRanks numChannels σ₀,
      fun sched f run => extK24_noFault numRanks numChannels repairedNotifyVariant Bool.false rfl σ₀ run⟩,
    fun sched f run hcomp => ?_⟩
  have hnr := (sl.run_invariants run).2.1
  obtain ⟨-, hrpc, -, hframe⟩ := extK24Inv_of_run numRanks numChannels repairedNotifyVariant Bool.false σ₀ run
  refine ⟨hnr, fun c s d slot => ?_, hframe⟩
  have h := hrpc d; rw [hcomp.1 (notifyAgent d)] at h
  exact (h.2.1 c s slot).1

/-- UNSIGNED. **Multi-channel Repaired K24 discharges `AfterNotifyExtCachedDispatchState`:**
given ANY pre-state `σ₀` whose `numRanks`, `rank_prefix_matrix`, `recv_topk_idx`, and
`recv_topk_weights` match `E` (true both directly after `extendedDispatchLaunch` AND directly
after a FULL first iteration `extendedDispatchLaunch → applyLocalExpertsExt → repairedExtK27Launch →
extendedCombineS4Launch`!), every complete run of `repairedExtK24Launch` produces
`AfterNotifyExtCachedDispatchState E f24.mem`! -/
theorem repairedExtK24_discharges_extCachedDispatch (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hNR : σ₀.numRanks = E.numRanks)
    (hRP : ∀ s d : Fin E.numRanks,
      σ₀.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d))
    (hTopkIdx : ∀ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen ch s d)
      (j : Fin E.topK),
      σ₀.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j))
    (hTopkW : ∀ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen ch s d)
      (j : Fin E.topK),
      σ₀.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j))
    {sched : Schedule} {f24 : Config ExtK24PC}
    (run : Run (repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant)
      ((repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant).initial σ₀) sched f24)
    (hComp : Complete f24) :
    AfterNotifyExtCachedDispatchState E f24.mem := by
  obtain ⟨hnr, hctrl, hframe⟩ :=
    (repairedExtK24_implementsAll E.numRanks E.numChannels σ₀).2 sched f24 run hComp
  refine ⟨hnr.trans hNR,
    ⟨fun c s d => hctrl c s d ⟨0, by omega⟩,
     fun c s d => hctrl c s d ⟨1, by omega⟩,
     fun c s d => hctrl c s d ⟨3, by omega⟩,
     fun c s d => hctrl c s d ⟨2, by omega⟩,
     fun s d => (hframe _ (by simp [IsExtCtrlRegion, rankPrefixAddr])).trans (hRP s d)⟩,
    fun ch s d k hk j => (hframe _ (by simp [IsExtCtrlRegion, recvTopkIdxAddr])).trans (hTopkIdx ch s d k hk j),
    fun ch s d k hk j => (hframe _ (by simp [IsExtCtrlRegion, recvTopkWeightAddr])).trans (hTopkW ch s d k hk j)⟩

/-- UNSIGNED. **Negative Control 3 (Unrepaired Multi-Channel K24 Barrier Exit):**
dropping `T.barrier_blocks` exit mode to `.plain` (`unrepairedBarrierVariant`) breaks `DRF`
(`¬ DRF`) on `extK24PeerProbeLaunch` for every `2 ≤ numRanks`, `0 < numChannels`, and `σ₀`. -/
theorem neg_extK24_droppedExitAcquire_not_drf (numRanks numChannels : Nat)
    (hRanks : 2 ≤ numRanks) (hChannels : 0 < numChannels) (σ₀ : DistState) :
    ¬ DRF (extK24PeerProbeLaunch numRanks numChannels unrepairedBarrierVariant) σ₀ := by
  intro hdrf
  let l := extK24PeerProbeLaunch numRanks numChannels unrepairedBarrierVariant
  have sl := extK24_singleton numRanks numChannels unrepairedBarrierVariant Bool.true
  obtain ⟨sched, f, run, hcomp⟩ :=
    extK24_canCompleteFromEveryPrefix numRanks numChannels unrepairedBarrierVariant Bool.true rfl σ₀ [] _ (.nil _)
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, hrpc, hhist, -⟩ := extK24Inv_of_run numRanks numChannels unrepairedBarrierVariant Bool.true σ₀ run
  let r0 : Fin numRanks := ⟨0, by omega⟩
  let r1 : Fin numRanks := ⟨1, by omega⟩
  have h0 := hrpc r0; rw [hcomp.1 (notifyAgent r0)] at h0
  have h1 := hrpc r1; rw [hcomp.1 (notifyAgent r1)] at h1
  have hwr : (notifyAgent r1, .access .store (chHeadAddr 0 0 1) .plain) ∈ f.trace :=
    (h1.2.1 ⟨0, hChannels⟩ r0 ⟨2, by omega⟩).2
  have hrd : (notifyAgent r0, .access .load (chHeadAddr 0 0 1) .plain) ∈ f.trace := by
    have h := h0.2.2 rfl hChannels
    have hmod : (0 + 1) % numRanks = 1 := Nat.mod_eq_of_lt (by omega)
    simpa [r0, hmod] using h
  obtain ⟨iw, -, hiw⟩ := exists_history_idx_of_trace_mem hwr
  obtain ⟨ir, -, hir⟩ := exists_history_idx_of_trace_mem hrd
  obtain ⟨ow, how, heow⟩ := Option.bind_eq_some_iff.mp hiw
  obtain ⟨or_, hor, heor⟩ := Option.bind_eq_some_iff.mp hir
  have how_own : ow.owner = notifyAgent r1 := by
    cases ow with
    | segment => simp [Occurrence.event?] at heow
    | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heow; exact congrArg Prod.fst heow
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
  have hor_own : or_.owner = notifyAgent r0 := by
    cases or_ with
    | segment => simp [Occurrence.event?] at heor
    | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heor; exact congrArg Prod.fst heor
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hor)).2.1 a' t' st')
  have hne_own : ow.owner ≠ or_.owner := by
    rw [how_own, hor_own]; intro h; have := congrArg Fin.val (notifyAgent_injective h); simp [r0, r1] at this
  have hne_idx : iw ≠ ir := by rintro rfl; rw [how] at hor; cases hor; exact hne_own rfl
  have hacc_ow : ow.access (chHeadAddr 0 0 1) .store .plain := by
    cases ow with
    | segment => simp [Occurrence.event?] at heow
    | issued a' e' => simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heow; simp [Occurrence.access, heow.2, Event.accesses]
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
  have hacc_or : or_.access (chHeadAddr 0 0 1) .load .plain := by
    cases or_ with
    | segment => simp [Occurrence.event?] at heor
    | issued a' e' => simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heor; simp [Occurrence.access, heor.2, Event.accesses]
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hor)).2.1 a' t' st')
  have hprog := fun o ho => (hinv_sl.2.2.1 o ho).1
  have hnoDel := fun o ho => (hinv_sl.2.2.1 o ho).2.1
  have hnoInit := fun o ho => (hinv_sl.2.2.1 o ho).2.2
  have hplainWait : ∀ o ∈ f.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain :=
    fun o ho a c cmp n m heo => ((hhist o ho a _ heo).2.2.1 c cmp n m rfl).2.2
  have hplainNonBar : ∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier) :=
    fun o ho a e heo => ⟨(hhist o ho a e heo).2.2.2.1, fun b hb => by rw [(hhist o ho a e heo).2.1 b hb]; trivial⟩
  apply hdrf sched f run
  rcases Nat.lt_or_gt_of_ne hne_idx with hlt | hgt
  · exact dataRace_of_plain_cross_owner hprog hnoDel hnoInit hplainWait hplainNonBar hlt how hor
      hacc_ow hacc_or (Or.inl rfl) hne_own
  · exact dataRace_of_plain_cross_owner hprog hnoDel hnoInit hplainWait hplainNonBar hgt hor how
      hacc_or hacc_ow (Or.inr rfl) hne_own.symm

/-! ### 2.3 Multi-Channel Repaired K27 (`repairedExtK27Launch` — `cached_notify_combine_main`) -/

/-- Ceiling token stride per channel (`DC:270`, matching `ExtendedCombineParams.tokensPerChannel`). -/
def extTokensPerChannel (numChannels numTokens : Nat) : Nat :=
  (numTokens + numChannels - 1) / numChannels

/-- Start token index of channel `c` (`DC:272`). -/
def extChTokenStart (numChannels numTokens c : Nat) : Nat :=
  min (extTokensPerChannel numChannels numTokens * c) numTokens

/-- End token index (exclusive) of channel `c` (`DC:273`). -/
def extChTokenEnd (numChannels numTokens c : Nat) : Nat :=
  min (extChTokenStart numChannels numTokens c + extTokensPerChannel numChannels numTokens) numTokens

/-- Pure per-channel backward scan loop (`DC:51–69`): given channel start `lo`, remaining count
`rem`, running `last_head`, and 1-D token table `sh : Nat → Int`, scans `t = lo + rem - 1` down
to `lo`. -/
def extK27ChannelScanGo (lo : Nat) : Nat → Nat → (Nat → Int) → Nat × (Nat → Int)
  | 0, lh, sh => (lh, sh)
  | k + 1, lh, sh =>
    let t := lo + k
    let v := sh t
    if 0 ≤ v then
      extK27ChannelScanGo lo k v.toNat sh
    else
      extK27ChannelScanGo lo k lh (Function.update sh t (-(lh : Int) - 1))

/-- Full pure multi-channel K27 backward scan (`DC:51–69`) evaluated at token `t` and peer `d`:
identifies the owning channel `c` of token `t` and runs `extK27ChannelScanGo` over
`[extChTokenStart c, extChTokenEnd c)` from `k27Sentinel`. -/
def extK27PureScan (numChannels numTokens : Nat) (sh : Nat → Nat → Int) (t d : Nat) : Int :=
  if 0 < numChannels then
    let tpc := extTokensPerChannel numChannels numTokens
    let c := if 0 < tpc then t / tpc else 0
    let lo := extChTokenStart numChannels numTokens c
    let hi := extChTokenEnd numChannels numTokens c
    (extK27ChannelScanGo lo (hi - lo) k27Sentinel (fun t' => sh t' d)).2 t
  else sh t d

private def expectedChLastHead (Ec : ExtendedCombineParams) (c : Fin Ec.numChannels)
    (s d : Fin Ec.n) (m : Nat) : Nat :=
  if Ec.chPos c s d m < Ec.chCount c s d then Ec.chPos c s d m else k27Sentinel

private theorem expectedChLastHead_end (Ec : ExtendedCombineParams) (c : Fin Ec.numChannels)
    (s d : Fin Ec.n) :
    expectedChLastHead Ec c s d (Ec.chTokenEnd c) = k27Sentinel := by
  simp [expectedChLastHead, ExtendedCombineParams.chCount]

private theorem expectedChLastHead_step_mem (Ec : ExtendedCombineParams) (c : Fin Ec.numChannels)
    (s d : Fin Ec.n) (t : Fin Ec.T)
    (hLo : Ec.chTokenStart c ≤ t.val) (hHi : t.val < Ec.chTokenEnd c) (hmem : d ∈ Ec.R.dest s t) :
    expectedChLastHead Ec c s d t.val = Ec.chPos c s d t.val := by
  have hsucc := Ec.chPos_succ c s d t hLo hHi
  simp only [hmem, ↓reduceIte] at hsucc
  have hle := Ec.chPos_le_chCount c s d (t.val + 1)
  simp [expectedChLastHead, show Ec.chPos c s d t.val < Ec.chCount c s d by omega]

private theorem expectedChLastHead_step_not_mem (Ec : ExtendedCombineParams) (c : Fin Ec.numChannels)
    (s d : Fin Ec.n) (t : Fin Ec.T)
    (hLo : Ec.chTokenStart c ≤ t.val) (hHi : t.val < Ec.chTokenEnd c) (hnd : d ∉ Ec.R.dest s t) :
    expectedChLastHead Ec c s d t.val = expectedChLastHead Ec c s d (t.val + 1) := by
  have hsucc := Ec.chPos_succ c s d t hLo hHi
  simp only [hnd, ↓reduceIte, Nat.add_zero] at hsucc
  simp [expectedChLastHead, hsucc]

private theorem chSendHead_eq_neg_expectedChLastHead (Ec : ExtendedCombineParams)
    (c : Fin Ec.numChannels) (s d : Fin Ec.n) (t : Fin Ec.T) (hnd : d ∉ Ec.R.dest s t) :
    Ec.chSendHead c s t d = -(expectedChLastHead Ec c s d (t.val + 1) : Int) - 1 := by
  unfold ExtendedCombineParams.chSendHead expectedChLastHead
  simp only [hnd, ↓reduceIte]
  split_ifs <;> rfl

private theorem extK27ChannelScanGo_spec (Ec : ExtendedCombineParams) (c : Fin Ec.numChannels)
    (s d : Fin Ec.n) :
    ∀ (k : Nat) (_hk : Ec.chTokenStart c + k ≤ Ec.chTokenEnd c) (sh : Nat → Int),
      (∀ t : Fin Ec.T, Ec.chTokenStart c ≤ t.val → t.val < Ec.chTokenStart c + k →
        (d ∈ Ec.R.dest s t → sh t.val = (Ec.chPos c s d t.val : Int)) ∧
        (d ∉ Ec.R.dest s t → sh t.val < 0)) →
      (∀ t : Fin Ec.T, Ec.chTokenStart c + k ≤ t.val → t.val < Ec.chTokenEnd c →
        sh t.val = Ec.chSendHead c s t d) →
      ∀ t : Fin Ec.T, Ec.chTokenStart c ≤ t.val → t.val < Ec.chTokenEnd c →
        (extK27ChannelScanGo (Ec.chTokenStart c) k
          (expectedChLastHead Ec c s d (Ec.chTokenStart c + k)) sh).2 t.val =
          Ec.chSendHead c s t d := by
  intro k
  induction k with
  | zero =>
    intro _ sh _ hdone t hLo hHi
    simp only [extK27ChannelScanGo]
    exact hdone t (by omega) hHi
  | succ k ih =>
    intro hk sh hpre hdone t hLo hHi
    have hlt_end : Ec.chTokenStart c + k < Ec.chTokenEnd c := by omega
    have hlt_T : Ec.chTokenStart c + k < Ec.T := Nat.lt_of_lt_of_le hlt_end (Ec.chTokenEnd_le_T c)
    let tok : Fin Ec.T := ⟨Ec.chTokenStart c + k, hlt_T⟩
    have htok_lo : Ec.chTokenStart c ≤ tok.val := Nat.le_add_right _ _
    have htok_hi : tok.val < Ec.chTokenEnd c := hlt_end
    have htok_eq : Ec.chTokenStart c + (k + 1) = tok.val + 1 := by simp [tok]; omega
    simp only [extK27ChannelScanGo]
    by_cases hmem : d ∈ Ec.R.dest s tok
    · have hv : sh tok.val = (Ec.chPos c s d tok.val : Int) :=
        (hpre tok htok_lo (by simp [tok])).1 hmem
      have hge0 : (0 : Int) ≤ sh tok.val := by rw [hv]; exact Int.natCast_nonneg _
      change (if 0 ≤ sh tok.val then extK27ChannelScanGo (Ec.chTokenStart c) k (sh tok.val).toNat sh
        else extK27ChannelScanGo (Ec.chTokenStart c) k
          (expectedChLastHead Ec c s d (Ec.chTokenStart c + (k + 1)))
          (Function.update sh tok.val (-(expectedChLastHead Ec c s d (Ec.chTokenStart c + (k + 1)) : Int) - 1))).2 t.val = _
      rw [if_pos hge0]
      have htonat : (sh tok.val).toNat = Ec.chPos c s d tok.val := by rw [hv]; rfl
      rw [htonat, ← expectedChLastHead_step_mem Ec c s d tok htok_lo htok_hi hmem]
      apply ih (by omega) sh
        (fun t' h1 h2 => hpre t' h1 (by omega))
        (fun t' h1 h2 => by
          by_cases heq : t'.val = tok.val
          · have htf : t' = tok := Fin.ext heq; subst htf
            rw [hv]; simp [ExtendedCombineParams.chSendHead, hmem]
          · exact hdone t' (by simp only [tok] at heq; omega) h2)
        t hLo hHi
    · have hv : sh tok.val < 0 := (hpre tok htok_lo (by simp [tok])).2 hmem
      have hnotge0 : ¬ (0 : Int) ≤ sh tok.val := by omega
      change (if 0 ≤ sh tok.val then extK27ChannelScanGo (Ec.chTokenStart c) k (sh tok.val).toNat sh
        else extK27ChannelScanGo (Ec.chTokenStart c) k
          (expectedChLastHead Ec c s d (Ec.chTokenStart c + (k + 1)))
          (Function.update sh tok.val (-(expectedChLastHead Ec c s d (Ec.chTokenStart c + (k + 1)) : Int) - 1))).2 t.val = _
      rw [if_neg hnotge0]
      have hstep : expectedChLastHead Ec c s d tok.val = expectedChLastHead Ec c s d (tok.val + 1) :=
        expectedChLastHead_step_not_mem Ec c s d tok htok_lo htok_hi hmem
      rw [htok_eq, ← hstep]
      apply ih (by omega) (Function.update sh tok.val (-(expectedChLastHead Ec c s d tok.val : Int) - 1))
        (fun t' h1 h2 => by
          have hne : t'.val ≠ tok.val := by simp [tok]; omega
          rw [Function.update_of_ne hne]; exact hpre t' h1 (by omega))
        (fun t' h1 h2 => by
          by_cases heq : t'.val = tok.val
          · have htf : t' = tok := Fin.ext heq; subst htf
            simp only [Function.update_self, hstep]
            exact (chSendHead_eq_neg_expectedChLastHead Ec c s d tok hmem).symm
          · rw [Function.update_of_ne heq]
            exact hdone t' (by simp only [tok] at heq; omega) h2)
        t hLo hHi

/-- UNSIGNED. **Symbolic Multi-Channel K27 Backward-Scan Theorem (`DC:51–69`):**
for ANY `Ec : ExtendedCombineParams`, ranks `s, d`, and input `send_head` table `sh` agreeing
with `Ec.chPos` on routed tokens and negative on unrouted tokens, `extK27PureScan` computes
`Ec.chSendHead c s t d` on every channel `c` and token `t ∈ [chTokenStart c, chTokenEnd c)`. -/
theorem extK27PureScan_correct (Ec : ExtendedCombineParams) (s d : Fin Ec.n)
    (sh : Nat → Nat → Int)
    (hpre : ∀ t : Fin Ec.T,
      (d ∈ Ec.R.dest s t → sh t.val d.val = (Ec.chPos (Ec.tokenChannel t) s d t.val : Int)) ∧
      (d ∉ Ec.R.dest s t → sh t.val d.val < 0))
    (c : Fin Ec.numChannels) (t : Fin Ec.T)
    (hLo : Ec.chTokenStart c ≤ t.val) (hHi : t.val < Ec.chTokenEnd c) :
    extK27PureScan Ec.numChannels Ec.T sh t.val d.val = Ec.chSendHead c s t d := by
  have hT : 0 < Ec.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hP : 0 < Ec.tokensPerChannel := Ec.tokensPerChannel_pos hT
  have hCh : c = Ec.tokenChannel t := Ec.token_channel_unique t c hLo hHi
  have hc_val : t.val / extTokensPerChannel Ec.numChannels Ec.T = c.val := by
    have : (Ec.tokenChannel t).val = c.val := congrArg Fin.val hCh.symm
    simpa [ExtendedCombineParams.tokenChannel, ExtendedCombineParams.tokensPerChannel,
      extTokensPerChannel] using this
  unfold extK27PureScan
  simp only [Ec.hChannels, ↓reduceIte]
  have hP' : 0 < extTokensPerChannel Ec.numChannels Ec.T := hP
  simp only [hP', ↓reduceIte, hc_val]
  have hlo_eq : extChTokenStart Ec.numChannels Ec.T c.val = Ec.chTokenStart c := rfl
  have hhi_eq : extChTokenEnd Ec.numChannels Ec.T c.val = Ec.chTokenEnd c := rfl
  rw [hlo_eq, hhi_eq]
  have hadd : Ec.chTokenStart c + (Ec.chTokenEnd c - Ec.chTokenStart c) = Ec.chTokenEnd c :=
    Nat.add_sub_of_le (Ec.chTokenStart_le_end c)
  have hlast : k27Sentinel = expectedChLastHead Ec c s d (Ec.chTokenStart c + (Ec.chTokenEnd c - Ec.chTokenStart c)) := by
    rw [hadd]; exact (expectedChLastHead_end Ec c s d).symm
  rw [hlast]
  refine extK27ChannelScanGo_spec Ec c s d (Ec.chTokenEnd c - Ec.chTokenStart c)
    (Nat.le_of_eq hadd) (fun t' => sh t' d.val) ?_ ?_ t hLo hHi
  · intro t' h1 h2
    have hCh' : c = Ec.tokenChannel t' := Ec.token_channel_unique t' c h1 (by omega)
    simpa [← hCh'] using hpre t'
  · intro t' h1 h2; omega

/-- Helper bridging `ExtendedDispatchParams.sendHeadVal` (written by K25 and K26 to `chSendHeadAddr`)
into the precondition of `extK27PureScan_correct`! -/
theorem extDispatch_sendHeadVal_matches_chPos (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (s d : Fin E.numRanks) (t : Fin E.numTokens) :
    let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    (d ∈ Ec.R.dest s t →
      E.sendHeadVal (E.tokenChannel t) s t d = (Ec.chPos (Ec.tokenChannel t) s d t.val : Int)) ∧
    (d ∉ Ec.R.dest s t → E.sendHeadVal (E.tokenChannel t) s t d < 0) := by
  intro Ec
  have hChEq : Ec.tokenChannel t = E.tokenChannel t := rfl
  constructor
  · intro hd
    have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
      (E.toDispatchParams.mem_routing_dest s t d).mp hd
    have hMemSlice : t ∈ E.chSliceTokens (E.tokenChannel t) :=
      (E.mem_chSliceTokens_iff (E.tokenChannel t) t).mpr rfl
    have hMemCh : t ∈ E.chRouteTokens (E.tokenChannel t) s d :=
      List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
    obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
    have hTok : E.chRouteToken (E.tokenChannel t) s d k hk = t := hGet
    have h1 := E.sendHeadVal_of_routed (E.tokenChannel t) s d k hk
    have h2 := extDispatch_chPos_chRouteToken_eq E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      (E.tokenChannel t) s d k hk
    rw [hTok] at h1 h2
    rw [hChEq, h1, h2]
  · intro hnd
    have hUnrouted : E.toDispatchParams.tokenToRank s t d = Bool.false := by
      cases h : E.toDispatchParams.tokenToRank s t d
      · rfl
      · exact absurd ((E.toDispatchParams.mem_routing_dest s t d).mpr h) hnd
    rw [E.sendHeadVal_of_unrouted (E.tokenChannel t) s t d hUnrouted]; omega

/-- 2-D table point update used in `ExtK27PC` while loading `chSendHeadAddr`. -/
def set2D (sh : Nat → Nat → Int) (t d : Nat) (v : Int) : Nat → Nat → Int :=
  fun t' d' => if t' = t ∧ d' = d then v else sh t' d'

/-- Program counter for multi-channel K27 (`cached_notify_combine_main`, `DC:25–71`) across
arbitrary `numRanks`, `numChannels ≥ 1`, and `numTokens`. -/
inductive ExtK27PC where
  | zeroCtrl (idx : Nat)
  | loadSH (idx : Nat) (sh : Nat → Nat → Int)
  | storeSH (idx : Nat) (sh : Nat → Nat → Int)
  | barArrive
  | barWait
  | peerProbe
  | done

/-- Barrier progress stage (`0..2`) of an `ExtK27PC` matching `expectedTwoRoundBar`. -/
def extK27BarStage : ExtK27PC → Nat
  | .zeroCtrl _ => 0
  | .loadSH _ _ => 0
  | .storeSH _ _ => 0
  | .barArrive => 0
  | .barWait => 1
  | .peerProbe => 2
  | .done => 2

/-- Address written by `zeroCtrl idx` of `ExtK27PC` on rank `r`:
even `idx` zeroes `extChannelHead c r d`, odd `idx` zeroes `extChannelTail c r d`. -/
def extK27CtrlAddr (numRanks r idx : Nat) : Addr :=
  let rem := idx / 2
  let c := rem / numRanks
  let d := rem % numRanks
  if idx % 2 = 0 then extChannelHead c r d else extChannelTail c r d

private theorem extK27CtrlAddr_space (numRanks r idx : Nat) :
    (extK27CtrlAddr numRanks r idx).space = .global r := by
  unfold extK27CtrlAddr; split_ifs <;> rfl

private theorem extK27CtrlAddr_region (numRanks r idx : Nat) :
    (extK27CtrlAddr numRanks r idx).region = "channel_head_idx" ∨
    (extK27CtrlAddr numRanks r idx).region = "channel_tail_idx" := by
  unfold extK27CtrlAddr; split_ifs <;> simp [extChannelHead, extChannelTail]

private theorem extK27CtrlAddr_inj {numRanks r₁ r₂ idx₁ idx₂ : Nat}
    (h : extK27CtrlAddr numRanks r₁ idx₁ = extK27CtrlAddr numRanks r₂ idx₂) :
    r₁ = r₂ ∧ idx₁ = idx₂ := by
  unfold extK27CtrlAddr at h
  split_ifs at h with h1 h2 h2
  · obtain ⟨hc, hr, hd⟩ := extChannelHead_inj h
    have hq : idx₁ / 2 = idx₂ / 2 := by
      rw [← Nat.div_add_mod (idx₁ / 2) numRanks, ← Nat.div_add_mod (idx₂ / 2) numRanks, hc, hd]
    exact ⟨hr, by omega⟩
  · simp [extChannelHead, extChannelTail] at h
  · simp [extChannelHead, extChannelTail] at h
  · obtain ⟨hc, hr, hd⟩ := extChannelTail_inj h
    have hq : idx₁ / 2 = idx₂ / 2 := by
      rw [← Nat.div_add_mod (idx₁ / 2) numRanks, ← Nat.div_add_mod (idx₂ / 2) numRanks, hc, hd]
    exact ⟨hr, by omega⟩

private theorem extK27CtrlIdx_decode {numRanks numChannels c d b : Nat}
    (hc : c < numChannels) (hd : d < numRanks) (hb : b < 2) :
    (c * numRanks + d) * 2 + b < 2 * numChannels * numRanks ∧
    ((c * numRanks + d) * 2 + b) % 2 = b ∧
    (((c * numRanks + d) * 2 + b) / 2) / numRanks = c ∧
    (((c * numRanks + d) * 2 + b) / 2) % numRanks = d := by
  have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) hd
  have h1 : (c * numRanks + d) * 2 + b < 2 * numChannels * numRanks := by
    have hcm : (c + 1) * numRanks ≤ numChannels * numRanks := Nat.mul_le_mul_right _ hc
    rw [Nat.add_mul, Nat.one_mul] at hcm
    have hlt2 : (c * numRanks + d) * 2 + b < (numChannels * numRanks) * 2 := by omega
    rw [Nat.mul_comm 2 numChannels, Nat.mul_assoc, Nat.mul_comm 2 numRanks, ← Nat.mul_assoc]
    exact hlt2
  have h2 : ((c * numRanks + d) * 2 + b) % 2 = b := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
  have hdiv2 : ((c * numRanks + d) * 2 + b) / 2 = c * numRanks + d := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hb, Nat.add_zero]
  rw [hdiv2]
  have h3 : (c * numRanks + d) / numRanks = c := by
    rw [Nat.mul_comm, Nat.mul_add_div hnr, Nat.div_eq_of_lt hd, Nat.add_zero]
  have h4 : (c * numRanks + d) % numRanks = d := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd]
  exact ⟨h1, h2, h3, h4⟩

/-- Regions written by `repairedExtK27Launch`: ONLY `channel_head_idx`, `channel_tail_idx`, and
`send_head`. Every other region (`x`, `shared_channel_tail_idx`, `warp_channel_head_idx`,
`rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`, etc.) is preserved verbatim! -/
def IsExtK27WrittenRegion (reg : VeriTile.Triton.RegionName) : Prop :=
  reg = "channel_head_idx" ∨ reg = "channel_tail_idx" ∨ reg = "send_head"

/-- Step function for multi-channel K27 (`cached_notify_combine_main`, `DC:25–71`):
1. Zeroes all `2 * numChannels * numRanks` combine control cells (`extChannelHead`, `extChannelTail`)
   on rank `r`;
2. Loads all `numTokens * numRanks` raw K25/K26 `send_head` cells (`chSendHeadAddr r t d`) on rank `r`
   into register table `sh` (before writing any `extSendHeadAddr`, avoiding any offset aliasing
   between `Nat.pair t d` and `t * numRanks + d`!);
3. Stores all `numTokens * numRanks` backward-scanned `send_head` cells (`extK27PureScan` when
   `v.runBackwardScan = true`) to `extSendHeadAddr numRanks r t d` on rank `r`;
4. Executes repaired `T.barrier_blocks` (`DC:39`) with exit mode `v.barrierExitMode`;
5. Optionally executes a post-barrier peer probe (`probePeer = true`, negative control only). -/
def extK27Next (numRanks numChannels numTokens : Nat) (v : K27Variant) (probePeer : Bool)
    (r : Fin numRanks) : ExtK27PC → Next ExtK27PC
  | .zeroCtrl idx =>
    if idx < 2 * numChannels * numRanks then
      let nxt :=
        if idx + 1 < 2 * numChannels * numRanks then .zeroCtrl (idx + 1)
        else if 0 < numTokens then .loadSH 0 (fun _ _ => 0)
        else .barArrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (extK27CtrlAddr numRanks r.val idx) .plain
          data := .store (.of .nat 0) }
        [] (fun _ => nxt)
    else .finish
  | .loadSH idx sh =>
    if idx < numTokens * numRanks then
      let t := idx / numRanks
      let d := idx % numRanks
      .emitGroup
        { actor := notifyAgent r
          event := .access .load (chSendHeadAddr r.val t d) .plain }
        []
        (fun vs =>
          let sh' := set2D sh t d (ParametricS4.readIntCellOpt vs.head?.join)
          if idx + 1 < numTokens * numRanks then .loadSH (idx + 1) sh'
          else .storeSH 0 sh')
    else .finish
  | .storeSH idx sh =>
    if idx < numTokens * numRanks then
      let t := idx / numRanks
      let d := idx % numRanks
      let outVal := if v.runBackwardScan then extK27PureScan numChannels numTokens sh t d else sh t d
      let nxt := if idx + 1 < numTokens * numRanks then .storeSH (idx + 1) sh else .barArrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (extSendHeadAddr numRanks r.val t d) .plain
          data := .store (.of .int outVal) }
        [] (fun _ => nxt)
    else .finish
  | .barArrive =>
    .emitGroup
      { actor := notifyAgent r
        event := .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ }
      [] (fun _ => .barWait)
  | .barWait =>
    .emitGroup
      { actor := notifyAgent r
        event := .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode }
      [] (fun _ => if probePeer && 0 < numChannels then .peerProbe else .done)
  | .peerProbe =>
    if 0 < numChannels then
      .emitGroup
        { actor := notifyAgent r
          event := .access .load (extChannelHead 0 ((r.val + 1) % numRanks) 0) .plain }
        [] (fun _ => .done)
    else .finish
  | .done => .finish

/-- Core multi-channel K27 S4 launch parameterized by `probePeer`. -/
def extK27LaunchCore (numRanks numChannels numTokens : Nat) (v : K27Variant) (probePeer : Bool) :
    Launch ExtK27PC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        match notifyRank? numRanks a with
        | some r => extK27Next numRanks numChannels numTokens v probePeer r pc
        | none => .finish }
  start a :=
    match notifyRank? numRanks a with
    | some _ =>
      some (if 0 < numChannels then .zeroCtrl 0
            else if 0 < numTokens then .loadSH 0 (fun _ _ => 0)
            else .barArrive)
    | none => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (notifyRoster numRanks) else none
  cells := notifyCellWrites

/-- UNSIGNED. **Multi-channel Repaired K27 S4 Launch (`cached_notify_combine_main`):**
zeroes all combine `extChannelHead`/`extChannelTail` across all `numChannels` channels, loads
K25/K26 `send_head` from S4 memory, runs the exact per-channel backward scan (`DC:51–69`), writes
`extSendHeadAddr`, and executes repaired `T.barrier_blocks` (`DC:39`). -/
def repairedExtK27Launch (numRanks numChannels numTokens : Nat)
    (v : K27Variant := repairedK27Variant) : Launch ExtK27PC :=
  extK27LaunchCore numRanks numChannels numTokens v Bool.false

/-- UNSIGNED. Multi-channel K27 peer-probe harness (appends a post-barrier peer load of
`extChannelHead 0 ((r + 1) % numRanks) 0` for the E-TS19 negative control). -/
def extK27PeerProbeLaunch (numRanks numChannels numTokens : Nat) (v : K27Variant) :
    Launch ExtK27PC :=
  extK27LaunchCore numRanks numChannels numTokens v Bool.true

/-- Exact postcondition of `repairedExtK27Launch`:
1. `numRanks` preserved;
2. All `extChannelHead` and `extChannelTail` cells zeroed across all channels `(c, s, d)`;
3. All `extSendHeadAddr` cells hold the per-channel backward scan of `σ₀`'s `chSendHeadAddr` cells;
4. EVERY address outside `IsExtK27WrittenRegion` is preserved verbatim from `σ₀`! -/
def ExtK27Post (numRanks numChannels numTokens : Nat) (σ₀ : DistState) (f : Config ExtK27PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks),
    f.mem.cell (extChannelHead c.val s.val d.val) = .of .nat 0 ∧
    f.mem.cell (extChannelTail c.val s.val d.val) = .of .nat 0) ∧
  (∀ (s : Fin numRanks) (t : Fin numTokens) (d : Fin numRanks),
    f.mem.cell (extSendHeadAddr numRanks s.val t.val d.val) =
      .of .int (extK27PureScan numChannels numTokens
        (fun t' d' => ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr s.val t' d'))) t.val d.val)) ∧
  (∀ p, ¬ IsExtK27WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

private theorem extK27_singleton (numRanks numChannels numTokens : Nat) (v : K27Variant)
    (probePeer : Bool) :
    SingletonLaunch (extK27LaunchCore numRanks numChannels numTokens v probePeer) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    dsimp only [extK27LaunchCore] at hnx
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hnx
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      simp only [hr] at hnx
      cases pc with
      | zeroCtrl idx =>
        dsimp only [extK27Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | loadSH idx sh =>
        dsimp only [extK27Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | storeSH idx sh =>
        dsimp only [extK27Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | barArrive | barWait => cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
      | peerProbe =>
        dsimp only [extK27Next] at hnx; split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ h => by cases h⟩
        · cases hnx
      | done => cases hnx
  grid a c hstart hcta := by
    dsimp only [extK27LaunchCore] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hstart
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha; simp [notifyAgent, Agent.cta?] at hcta; subst hcta; rfl
  cells_eq := rfl

private abbrev extK27PCValid (numRanks numChannels numTokens : Nat) (probePeer : Bool) :
    ExtK27PC → Prop
  | .zeroCtrl idx => idx < 2 * numChannels * numRanks
  | .loadSH idx _ => idx < numTokens * numRanks
  | .storeSH idx _ => idx < numTokens * numRanks
  | .barArrive | .barWait | .done => True
  | .peerProbe => probePeer = Bool.true ∧ 0 < numChannels

private abbrev extK27PastZero (idx : Nat) : ExtK27PC → Prop
  | .zeroCtrl i => idx < i
  | _ => True

private abbrev extK27BeforeStore : ExtK27PC → Prop
  | .zeroCtrl _ | .loadSH _ _ => True
  | _ => False

private abbrev extK27PastStore (idx : Nat) : ExtK27PC → Prop
  | .zeroCtrl _ | .loadSH _ _ => False
  | .storeSH i _ => idx < i
  | _ => True

private abbrev extK27SHAgree (numRanks numTokens : Nat) (σ₀ : DistState) (r : Fin numRanks) :
    ExtK27PC → Prop
  | .loadSH idx sh =>
      ∀ (t : Fin numTokens) (d : Fin numRanks), t.val * numRanks + d.val < idx →
        sh t.val d.val = ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr r.val t.val d.val))
  | .storeSH _ sh =>
      ∀ (t : Fin numTokens) (d : Fin numRanks),
        sh t.val d.val = ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr r.val t.val d.val))
  | _ => True

private theorem extK27PureScan_congr_lt {numChannels numTokens : Nat} {sh₁ sh₂ : Nat → Nat → Int}
    {t d : Nat} (ht : t < numTokens) (h : ∀ t' < numTokens, sh₁ t' d = sh₂ t' d) :
    extK27PureScan numChannels numTokens sh₁ t d = extK27PureScan numChannels numTokens sh₂ t d := by
  unfold extK27PureScan
  by_cases hc : 0 < numChannels
  · simp only [hc, ↓reduceIte]
    have hgo : ∀ (lo k lh : Nat) (f₁ f₂ : Nat → Int),
        lo + k ≤ numTokens →
        (∀ x, x < numTokens → f₁ x = f₂ x) →
        ∀ x, x < numTokens → (extK27ChannelScanGo lo k lh f₁).2 x = (extK27ChannelScanGo lo k lh f₂).2 x := by
      intro lo k
      induction k with
      | zero => intro lh f₁ f₂ _ hf; exact hf
      | succ k ih =>
        intro lh f₁ f₂ hle hf
        have hlt : lo + k < numTokens := by omega
        have heq : f₁ (lo + k) = f₂ (lo + k) := hf _ hlt
        simp only [extK27ChannelScanGo, heq]
        split_ifs with h0
        · exact ih (f₂ (lo + k)).toNat f₁ f₂ (by omega) hf
        · exact ih lh _ _ (by omega) fun x hx => by
            by_cases hxk : x = lo + k <;> simp [Function.update, hxk, hf x hx]
    let c := if 0 < extTokensPerChannel numChannels numTokens then t / extTokensPerChannel numChannels numTokens else 0
    have hlo_le : extChTokenStart numChannels numTokens c ≤ extChTokenEnd numChannels numTokens c := by
      unfold extChTokenEnd; exact le_min (Nat.le_add_right _ _) (Nat.min_le_right _ _)
    have hhi_le : extChTokenEnd numChannels numTokens c ≤ numTokens := Nat.min_le_right _ _
    have hadd : extChTokenStart numChannels numTokens c +
        (extChTokenEnd numChannels numTokens c - extChTokenStart numChannels numTokens c) ≤ numTokens := by
      rw [Nat.add_sub_of_le hlo_le]; exact hhi_le
    exact hgo _ _ k27Sentinel (fun t' => sh₁ t' d) (fun t' => sh₂ t' d) hadd h t ht
  · simp only [hc, ↓reduceIte]; exact h t ht

private def extK27Inv (numRanks numChannels numTokens : Nat) (v : K27Variant) (probePeer : Bool)
    (σ₀ : DistState) (f : Config ExtK27PC) : Prop :=
  (∀ a, notifyRank? numRanks a = none → f.pc a = none) ∧
  (∀ r : Fin numRanks,
    let sh0 : Nat → Nat → Int := fun t' d' => ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr r.val t' d'))
    let outSpec : Nat → Nat → Int := fun t d =>
      if v.runBackwardScan then extK27PureScan numChannels numTokens sh0 t d else sh0 t d
    match f.pc (notifyAgent r) with
    | some (.ready pc) =>
      extK27PCValid numRanks numChannels numTokens probePeer pc ∧
      barrierTraceOf (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK27BarStage pc) ∧
      (∀ (c : Fin numChannels) (d : Fin numRanks) (b : Fin 2),
        extK27PastZero ((c.val * numRanks + d.val) * 2 + b.val) pc →
        f.mem.cell (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) = .of .nat 0 ∧
        (notifyAgent r, .access .store (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) .plain) ∈ f.trace) ∧
      (extK27BeforeStore pc → ∀ (t : Fin numTokens) (d : Fin numRanks),
        f.mem.cell (chSendHeadAddr r.val t.val d.val) = σ₀.cell (chSendHeadAddr r.val t.val d.val)) ∧
      extK27SHAgree numRanks numTokens σ₀ r pc ∧
      (∀ (t : Fin numTokens) (d : Fin numRanks),
        extK27PastStore (t.val * numRanks + d.val) pc →
        f.mem.cell (extSendHeadAddr numRanks r.val t.val d.val) = .of .int (outSpec t.val d.val)) ∧
      (pc = .done → probePeer = Bool.true → 0 < numChannels →
        (notifyAgent r, .access .load (extChannelHead 0 ((r.val + 1) % numRanks) 0) .plain) ∈ f.trace)
    | some (.waiting h t k) =>
      ∃ pc, extK27Next numRanks numChannels numTokens v probePeer r pc = .emitGroup h t k ∧
        extK27PCValid numRanks numChannels numTokens probePeer pc ∧
        barrierTraceOf (notifyAgent r) f.trace =
          expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK27BarStage pc) ∧
        (∀ (c : Fin numChannels) (d : Fin numRanks) (b : Fin 2),
          extK27PastZero ((c.val * numRanks + d.val) * 2 + b.val) pc →
          f.mem.cell (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) = .of .nat 0 ∧
          (notifyAgent r, .access .store (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) .plain) ∈ f.trace) ∧
        (extK27BeforeStore pc → ∀ (t : Fin numTokens) (d : Fin numRanks),
          f.mem.cell (chSendHeadAddr r.val t.val d.val) = σ₀.cell (chSendHeadAddr r.val t.val d.val)) ∧
        extK27SHAgree numRanks numTokens σ₀ r pc ∧
        (∀ (t : Fin numTokens) (d : Fin numRanks),
          extK27PastStore (t.val * numRanks + d.val) pc →
          f.mem.cell (extSendHeadAddr numRanks r.val t.val d.val) = .of .int (outSpec t.val d.val)) ∧
        (pc = .done → probePeer = Bool.true → 0 < numChannels →
          (notifyAgent r, .access .load (extChannelHead 0 ((r.val + 1) % numRanks) 0) .plain) ∈ f.trace)
    | none =>
      barrierTraceOf (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) 2 ∧
      (∀ (c : Fin numChannels) (d : Fin numRanks) (b : Fin 2),
        f.mem.cell (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) = .of .nat 0 ∧
        (notifyAgent r, .access .store (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) .plain) ∈ f.trace) ∧
      (∀ (t : Fin numTokens) (d : Fin numRanks),
        f.mem.cell (extSendHeadAddr numRanks r.val t.val d.val) = .of .int (outSpec t.val d.val)) ∧
      (probePeer = Bool.true → 0 < numChannels →
        (notifyAgent r, .access .load (extChannelHead 0 ((r.val + 1) % numRanks) 0) .plain) ∈ f.trace)) ∧
  (∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
    (∃ r : Fin numRanks, a = notifyAgent r) ∧
    (∀ b, e.bump? = some b → b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
    (∀ c cmp n m, e = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
    (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
    (probePeer = Bool.false → ∀ ak p m, (ak, p, m) ∈ e.accesses →
      ∃ r : Fin numRanks, a = notifyAgent r ∧ p.space = .global r.val)) ∧
  (∀ p, ¬ IsExtK27WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

private theorem extK27Inv_of_run (numRanks numChannels numTokens : Nat) (v : K27Variant)
    (probePeer : Bool) (σ₀ : DistState) {sched : Schedule} {f : Config ExtK27PC}
    (run : Run (extK27LaunchCore numRanks numChannels numTokens v probePeer)
      ((extK27LaunchCore numRanks numChannels numTokens v probePeer).initial σ₀) sched f) :
    extK27Inv numRanks numChannels numTokens v probePeer σ₀ f := by
  let l := extK27LaunchCore numRanks numChannels numTokens v probePeer
  have sl := extK27_singleton numRanks numChannels numTokens v probePeer
  refine Run.induction_snoc (extK27Inv numRanks numChannels numTokens v probePeer σ₀) ?_ ?_ run
  · refine ⟨fun a ha => by simp [extK27LaunchCore, Launch.initial, ha], fun r => ?_,
      fun _ ho => by simp [Launch.initial] at ho, fun _ _ => rfl⟩
    simp only [extK27LaunchCore, Launch.initial, notifyRank?_notifyAgent, barrierTraceOf]
    have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
    by_cases hc : 0 < numChannels
    · simp only [hc, ↓reduceIte, Option.map_some, extK27PCValid, extK27BarStage, expectedTwoRoundBar, List.take_zero]
      exact ⟨Nat.mul_pos (Nat.mul_pos (by omega) hc) hnr, rfl,
        fun c d b hp => by simp [extK27PastZero] at hp, by simp, trivial,
        fun _ _ hp => hp.elim, fun h => by cases h⟩
    · by_cases ht : 0 < numTokens
      · simp only [hc, ht, ↓reduceIte, Option.map_some, extK27PCValid, extK27BarStage, expectedTwoRoundBar, List.take_zero]
        exact ⟨Nat.mul_pos ht hnr, rfl,
          fun c => absurd (Nat.lt_of_le_of_lt (Nat.zero_le _) c.isLt) hc, by simp,
          fun _ _ h => by omega, fun _ _ hp => hp.elim, fun h => by cases h⟩
      · simp only [hc, ht, ↓reduceIte, Option.map_some, extK27PCValid, extK27BarStage, expectedTwoRoundBar, List.take_zero]
        exact ⟨trivial, rfl,
          fun c => absurd (Nat.lt_of_le_of_lt (Nat.zero_le _) c.isLt) hc, fun h => h.elim, trivial,
          fun t => absurd (Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt) ht, fun h => by cases h⟩
  · intro cs s u ch r_s ⟨hnone, hrpc, hhist, hframe⟩ mv
    have hinv_sl := sl.run_invariants r_s
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
      obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      subst ha
      have hsr := hrpc r; rw [atPC] at hsr
      obtain ⟨hval, hbar, hctrl_r, hbef_r, hsh_r, hst_r, hpr_r⟩ := hsr
      have htr_eq : ({ s with
          history := s.history ++ [Occurrence.segment (notifyAgent r) ((idleSegment (notifyAgent r)).reads s.mem) ((idleSegment (notifyAgent r)).writes s.mem)],
          pc := Function.update s.pc (notifyAgent r) ((l.program (notifyAgent r)).next pc s.mem).cursor } : Config ExtK27PC).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨fun b hb => ?_, fun r' => ?_, fun o ho a' e heo => ?_, hframe⟩
      · have hba : b ≠ notifyAgent r := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
        simp [Function.update_of_ne hba, hnone b hb]
      · dsimp only; rw [htr_eq]
        by_cases hrr : r' = r
        · subst hrr
          simp only [Function.update_self, extK27LaunchCore, notifyRank?_notifyAgent]
          cases hnx : extK27Next numRanks numChannels numTokens v probePeer r' pc with
          | finish =>
            simp only [Next.cursor]
            cases pc with
            | zeroCtrl idx => simp [extK27Next, hval] at hnx
            | loadSH idx sh => simp [extK27Next, hval] at hnx
            | storeSH idx sh => simp [extK27Next, hval] at hnx
            | barArrive | barWait => simp [extK27Next] at hnx
            | peerProbe => simp [extK27Next, hval.2] at hnx
            | done => exact ⟨hbar, fun c d b => hctrl_r c d b trivial, fun t d => hst_r t d trivial, hpr_r rfl⟩
          | emitGroup h0 t0 k0 =>
            simp only [Next.cursor]
            exact ⟨pc, hnx, hval, hbar, hctrl_r, hbef_r, hsh_r, hst_r, hpr_r⟩
        · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
          simp only [Function.update_of_ne hne]; exact hrpc r'
      · simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hhist o ho a' e heo
        · simp [Occurrence.event?] at heo
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, hni⟩ := hinv_sl.2.2.2 a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hne_none : notifyRank? numRanks a ≠ none := fun h => by rw [hnone a h] at atPC; cases atPC
        obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne_none
        have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
        subst ha
        have hsr := hrpc r; rw [atPC] at hsr
        obtain ⟨pc, hnx, hval, hbar, hctrl_r, hbef_r, hsh_r, hst_r, hpr_r⟩ := hsr
        have htr_snoc : ({
            mem := mem, history := s.history ++ [.issued (notifyAgent r) h'], pending := pend,
            pc := Function.update s.pc (notifyAgent r) (some (.ready (k' [v_f]))) } : Config ExtK27PC).trace =
            s.trace ++ [(notifyAgent r, h'.event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
        have hbar_other : ∀ r' : Fin numRanks, r' ≠ r →
            barrierTraceOf (notifyAgent r') (s.trace ++ [(notifyAgent r, h'.event)]) =
              barrierTraceOf (notifyAgent r') s.trace :=
          fun r' hne => barrierTraceOf_snoc_ne (fun e => hne (notifyAgent_injective e).symm)
        -- Every write by rank `r` is in `.global r.val`, so every cell with `p.space ≠ .global r.val` is preserved!
        have hmem_other_sp : ∀ p : Addr, p.space ≠ .global r.val → mem.cell p = s.mem.cell p := by
          intro p hsp
          cases pc with
          | zeroCtrl idx =>
            simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
            cases hfire
            have hne : p ≠ extK27CtrlAddr numRanks r.val idx := fun e => hsp (e ▸ extK27CtrlAddr_space numRanks r.val idx)
            change (s.mem.putCell _ _).cell p = _; exact DistState.cell_putCell_ne _ hne _
          | loadSH idx sh =>
            simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
            cases hfire; rfl
          | storeSH idx sh =>
            simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
            cases hfire
            have hne : p ≠ extSendHeadAddr numRanks r.val (idx / numRanks) (idx % numRanks) :=
              fun e => hsp (by rw [e]; rfl)
            change (s.mem.putCell _ _).cell p = _; exact DistState.cell_putCell_ne _ hne _
          | barArrive => simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hfire; rfl
          | barWait => simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hfire; rfl
          | peerProbe => simp only [extK27Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hfire; rfl
          | done => simp [extK27Next] at hnx
        have htr_mem_mono : ∀ x, x ∈ s.trace → x ∈ s.trace ++ [(notifyAgent r, h'.event)] :=
          fun _ hx => List.mem_append_left _ hx
        let sh0 : Nat → Nat → Int := fun t' d' => ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr r.val t' d'))
        let outSpec : Nat → Nat → Int := fun t d =>
          if v.runBackwardScan then extK27PureScan numChannels numTokens sh0 t d else sh0 t d
        have hstep_r :
            extK27PCValid numRanks numChannels numTokens probePeer (k' [v_f]) ∧
            barrierTraceOf (notifyAgent r) (s.trace ++ [(notifyAgent r, h'.event)]) =
              expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) (extK27BarStage (k' [v_f])) ∧
            (∀ (c : Fin numChannels) (d : Fin numRanks) (b : Fin 2),
              extK27PastZero ((c.val * numRanks + d.val) * 2 + b.val) (k' [v_f]) →
              mem.cell (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) = .of .nat 0 ∧
              (notifyAgent r, .access .store (extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)) .plain) ∈
                s.trace ++ [(notifyAgent r, h'.event)]) ∧
            (extK27BeforeStore (k' [v_f]) → ∀ (t : Fin numTokens) (d : Fin numRanks),
              mem.cell (chSendHeadAddr r.val t.val d.val) = σ₀.cell (chSendHeadAddr r.val t.val d.val)) ∧
            extK27SHAgree numRanks numTokens σ₀ r (k' [v_f]) ∧
            (∀ (t : Fin numTokens) (d : Fin numRanks),
              extK27PastStore (t.val * numRanks + d.val) (k' [v_f]) →
              mem.cell (extSendHeadAddr numRanks r.val t.val d.val) = .of .int (outSpec t.val d.val)) ∧
            (k' [v_f] = .done → probePeer = Bool.true → 0 < numChannels →
              (notifyAgent r, .access .load (extChannelHead 0 ((r.val + 1) % numRanks) 0) .plain) ∈
                s.trace ++ [(notifyAgent r, h'.event)]) ∧
            ((∃ r0 : Fin numRanks, notifyAgent r = notifyAgent r0) ∧
             (∀ b, h'.event.bump? = some b → b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
             (∀ c cmp n m, h'.event = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
             (∀ c m, h'.event.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
             (probePeer = Bool.false → ∀ ak p m, (ak, p, m) ∈ h'.event.accesses →
               ∃ r0 : Fin numRanks, notifyAgent r = notifyAgent r0 ∧ p.space = .global r0.val)) ∧
            (∀ p, ¬ IsExtK27WrittenRegion p.region → mem.cell p = σ₀.cell p) := by
          have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
          cases pc with
          | zeroCtrl idx =>
            simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨by split_ifs with h1 h2 <;> simp [extK27PCValid, h1]
                       · exact ⟨h2, hnr⟩,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · have hstg : extK27BarStage (if idx + 1 < 2 * numChannels * numRanks then .zeroCtrl (idx + 1)
                  else if 0 < numTokens then .loadSH 0 (fun _ _ => 0) else .barArrive) = 0 := by
                split_ifs <;> rfl
              rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · intro c d b hpast
              by_cases hqp : extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val) =
                  extK27CtrlAddr numRanks r.val idx
              · rw [hqp]; refine ⟨by change (s.mem.putCell _ _).cell _ = _; simp,
                  List.mem_append_right _ (List.mem_singleton_self _)⟩
              · have hlt : (c.val * numRanks + d.val) * 2 + b.val < idx + 1 := by
                  split_ifs at hpast with h1 h2
                  · exact hpast
                  · exact Nat.lt_of_lt_of_le (extK27CtrlIdx_decode c.isLt d.isLt b.isLt).1 (by omega)
                  · exact Nat.lt_of_lt_of_le (extK27CtrlIdx_decode c.isLt d.isLt b.isLt).1 (by omega)
                have hne_idx : (c.val * numRanks + d.val) * 2 + b.val ≠ idx := fun heq => hqp (by rw [heq])
                have ⟨h1, h2⟩ := hctrl_r c d b (by omega)
                refine ⟨?_, List.mem_append_left _ h2⟩
                change (s.mem.putCell _ _).cell _ = _
                rw [DistState.cell_putCell_ne _ hqp, h1]
            · intro _ t d
              have hne : chSendHeadAddr r.val t.val d.val ≠ extK27CtrlAddr numRanks r.val idx := by
                intro heq; have hrg := extK27CtrlAddr_region numRanks r.val idx
                rw [← heq] at hrg; simp [chSendHeadAddr] at hrg
              change (s.mem.putCell _ _).cell _ = _
              rw [DistState.cell_putCell_ne _ hne, hbef_r trivial t d]
            · dsimp only; split_ifs <;> simp [extK27SHAgree]
            · intro t d hpast
              dsimp only at hpast; split_ifs at hpast with h1 h2
              · exact hpast.elim
              · exact hpast.elim
              · exact absurd (Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt) h2
            · intro hdone; split_ifs at hdone
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel; exact hrel.2.2.symm),
                fun _ ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact ⟨r, rfl, extK27CtrlAddr_space numRanks r.val idx⟩
            · intro q hq
              have hne : q ≠ extK27CtrlAddr numRanks r.val idx := by
                intro heq; rcases extK27CtrlAddr_region numRanks r.val idx with hr | hr
                · exact hq (Or.inl (heq ▸ hr))
                · exact hq (Or.inr (Or.inl (heq ▸ hr)))
              change (s.mem.putCell _ _).cell q = _
              rw [DistState.cell_putCell_ne _ hne, hframe q hq]
          | loadSH idx sh =>
            simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            have hv : idx < numTokens * numRanks := hval
            have htd_lt_T : idx / numRanks < numTokens := (Nat.div_lt_iff_lt_mul hnr).2 hv
            have htd_lt_n : idx % numRanks < numRanks := Nat.mod_lt _ hnr
            have hval_eq : ParametricS4.readIntCellOpt (some (s.mem.cell (chSendHeadAddr r.val (idx / numRanks) (idx % numRanks)))) =
                sh0 (idx / numRanks) (idx % numRanks) := by
              rw [hbef_r trivial ⟨idx / numRanks, htd_lt_T⟩ ⟨idx % numRanks, htd_lt_n⟩]
              rfl
            have hsh_upd : ∀ (t : Fin numTokens) (d : Fin numRanks), t.val * numRanks + d.val < idx + 1 →
                set2D sh (idx / numRanks) (idx % numRanks)
                  (ParametricS4.readIntCellOpt (some (s.mem.cell (chSendHeadAddr r.val (idx / numRanks) (idx % numRanks)))))
                  t.val d.val = sh0 t.val d.val := by
              intro t d hlt
              rw [hval_eq]
              by_cases heq : t.val = idx / numRanks ∧ d.val = idx % numRanks
              · simp [set2D, heq.1, heq.2]
              · simp only [set2D, heq, ↓reduceIte]
                have hne_idx : t.val * numRanks + d.val ≠ idx := by
                  intro hidx; apply heq
                  have h1 : (t.val * numRanks + d.val) / numRanks = t.val := by
                    rw [Nat.mul_comm, Nat.mul_add_div hnr, Nat.div_eq_of_lt d.isLt, Nat.add_zero]
                  have h2 : (t.val * numRanks + d.val) % numRanks = d.val := by
                    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
                  exact ⟨by rw [← hidx, h1], by rw [← hidx, h2]⟩
                exact hsh_r t d (by omega)
            refine ⟨by dsimp only; split_ifs with h1 <;> simp [extK27PCValid, h1]; exact ⟨Nat.lt_of_le_of_lt (Nat.zero_le _) htd_lt_T, hnr⟩,
              ?_, fun c d b _ => ⟨(hctrl_r c d b trivial).1, List.mem_append_left _ (hctrl_r c d b trivial).2⟩,
              fun _ t d => hbef_r trivial t d,
              ?_, ?_, ?_, ?_, hframe⟩
            · have hstg : ∀ a b, extK27BarStage (if idx + 1 < numTokens * numRanks then .loadSH (idx + 1) a else .storeSH 0 b) = 0 :=
                fun _ _ => by split_ifs <;> rfl
              dsimp only; rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · dsimp only; split_ifs with h1
              · exact hsh_upd
              · intro t d
                have hbd : t.val * numRanks + d.val < numTokens * numRanks := by
                  have := Nat.mul_le_mul_right numRanks t.isLt
                  rw [Nat.succ_mul] at this; omega
                exact hsh_upd t d (by omega)
            · intro t d hpast; dsimp only at hpast; split_ifs at hpast <;> simp [extK27PastStore] at hpast
            · intro hdone; dsimp only at hdone; split_ifs at hdone
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?, AccessKind.writes] at hrel),
                fun _ ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact ⟨r, rfl, rfl⟩
          | storeSH idx sh =>
            simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            have hv : idx < numTokens * numRanks := hval
            have htd_lt_T : idx / numRanks < numTokens := (Nat.div_lt_iff_lt_mul hnr).2 hv
            have htd_lt_n : idx % numRanks < numRanks := Nat.mod_lt _ hnr
            have hout_eq : (if v.runBackwardScan then extK27PureScan numChannels numTokens sh (idx / numRanks) (idx % numRanks)
                else sh (idx / numRanks) (idx % numRanks)) = outSpec (idx / numRanks) (idx % numRanks) := by
              dsimp only [outSpec]
              split_ifs with hrun
              · exact extK27PureScan_congr_lt htd_lt_T fun t' ht' => hsh_r ⟨t', ht'⟩ ⟨idx % numRanks, htd_lt_n⟩
              · exact hsh_r ⟨idx / numRanks, htd_lt_T⟩ ⟨idx % numRanks, htd_lt_n⟩
            refine ⟨by dsimp only; split_ifs with h1 <;> simp [extK27PCValid, h1],
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · have hstg : extK27BarStage (if idx + 1 < numTokens * numRanks then .storeSH (idx + 1) sh else .barArrive) = 0 := by
                split_ifs <;> rfl
              rw [hstg, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · intro c d b _
              have hne : extK27CtrlAddr numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val) ≠
                  extSendHeadAddr numRanks r.val (idx / numRanks) (idx % numRanks) := by
                intro heq; have hrg := extK27CtrlAddr_region numRanks r.val ((c.val * numRanks + d.val) * 2 + b.val)
                rw [heq] at hrg; simp [extSendHeadAddr] at hrg
              refine ⟨?_, List.mem_append_left _ (hctrl_r c d b trivial).2⟩
              change (s.mem.putCell _ _).cell _ = _
              rw [DistState.cell_putCell_ne _ hne, (hctrl_r c d b trivial).1]
            · intro hbef; dsimp only at hbef; split_ifs at hbef <;> simp [extK27BeforeStore] at hbef
            · dsimp only; split_ifs <;> [exact hsh_r; exact trivial]
            · intro t d hpast
              by_cases hqp : extSendHeadAddr numRanks r.val t.val d.val =
                  extSendHeadAddr numRanks r.val (idx / numRanks) (idx % numRanks)
              · have hidx_eq : t.val * numRanks + d.val = idx := by
                  simp only [extSendHeadAddr, Addr.mk.injEq, true_and] at hqp
                  have hdm := Nat.div_add_mod idx numRanks; rw [Nat.mul_comm] at hdm; omega
                have ht_eq : t.val = idx / numRanks := by
                  have h1 : (t.val * numRanks + d.val) / numRanks = t.val := by
                    rw [Nat.mul_comm, Nat.mul_add_div hnr, Nat.div_eq_of_lt d.isLt, Nat.add_zero]
                  rw [← h1, hidx_eq]
                have hd_eq : d.val = idx % numRanks := by
                  have h2 : (t.val * numRanks + d.val) % numRanks = d.val := by
                    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
                  rw [← h2, hidx_eq]
                rw [hqp, ht_eq, hd_eq, ← hout_eq]
                change (s.mem.putCell _ _).cell _ = _; simp
              · have hne_idx : t.val * numRanks + d.val ≠ idx := by
                  intro hidx; apply hqp
                  have h1 : (t.val * numRanks + d.val) / numRanks = t.val := by
                    rw [Nat.mul_comm, Nat.mul_add_div hnr, Nat.div_eq_of_lt d.isLt, Nat.add_zero]
                  have h2 : (t.val * numRanks + d.val) % numRanks = d.val := by
                    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
                  rw [← hidx, h1, h2]
                have hlt : t.val * numRanks + d.val < idx + 1 := by
                  dsimp only at hpast; split_ifs at hpast with h1
                  · exact hpast
                  · have := Nat.mul_le_mul_right numRanks t.isLt
                    rw [Nat.succ_mul] at this; omega
                change (s.mem.putCell _ _).cell _ = _
                rw [DistState.cell_putCell_ne _ hqp, hst_r t d (by omega)]
            · intro hdone; dsimp only at hdone; split_ifs at hdone
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel; exact hrel.2.2.symm),
                fun _ ak p m hacc => ?_⟩
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact ⟨r, rfl, rfl⟩
            · intro q hq
              have hne : q ≠ extSendHeadAddr numRanks r.val (idx / numRanks) (idx % numRanks) :=
                fun e => hq (Or.inr (Or.inr (by rw [e]; rfl)))
              change (s.mem.putCell _ _).cell q = _
              rw [DistState.cell_putCell_ne _ hne, hframe q hq]
          | barArrive =>
            simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨trivial, ?_,
              fun c d b _ => ⟨(hctrl_r c d b trivial).1, List.mem_append_left _ (hctrl_r c d b trivial).2⟩,
              (fun h => h.elim), trivial, fun t d _ => hst_r t d trivial, (fun h => by cases h), ?_, hframe⟩
            · dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩), hbar]; rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simpa [Event.bump?] using hb.symm), (fun _ _ _ _ hw => by cases hw),
                (fun c _ hrel hnb => by simp [Event.releaseOf?] at hrel; have hb : notifyBarrierCounter.IsBarrier := trivial; exact absurd (hrel.1 ▸ hb) hnb),
                fun _ _ _ _ hacc => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hacc⟩
          | barWait =>
            simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨by split_ifs with h <;> simp [extK27PCValid] at h ⊢; exact h, ?_,
              fun c d b _ => ⟨(hctrl_r c d b trivial).1, List.mem_append_left _ (hctrl_r c d b trivial).2⟩,
              (fun h => by split_ifs at h <;> exact h.elim),
              by split_ifs <;> exact trivial,
              fun t d _ => hst_r t d trivial,
              (fun hdone hp hch => by simp [hp, hch] at hdone), ?_, hframe⟩
            · have hstg : extK27BarStage (if probePeer && 0 < numChannels then .peerProbe else .done) = 2 := by
                split_ifs <;> rfl
              rw [hstg]; dsimp only [notifyBarrierCounter]
              rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl⟩), hbar]; rfl
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun c cmp n m hw => by cases hw; exact ⟨rfl, rfl, rfl⟩),
                (fun _ _ hrel _ => by simp [Event.releaseOf?] at hrel),
                fun _ _ _ _ hacc => by simp [Event.accesses, notifyBarrierCounter] at hacc⟩
          | peerProbe =>
            simp only [extK27Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, rfl⟩ := hnx
            cases hfire
            refine ⟨trivial, ?_,
              fun c d b _ => ⟨(hctrl_r c d b trivial).1, List.mem_append_left _ (hctrl_r c d b trivial).2⟩,
              (fun h => h.elim), trivial, fun t d _ => hst_r t d trivial,
              (fun _ _ _ => List.mem_append_right _ (List.mem_singleton_self _)), ?_, hframe⟩
            · rw [barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
              exact hbar
            · refine ⟨⟨r, rfl⟩, (fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                (fun _ _ hrel _ => by simp [Event.releaseOf?, AccessKind.writes] at hrel),
                fun hpf => absurd (hpf.symm.trans hval.1) (by decide)⟩
          | done => simp [extK27Next] at hnx
        obtain ⟨hval', hbar', hctrl', hbef', hsh', hst', hpr', hev_cls, hframe'⟩ := hstep_r
        refine ⟨fun b hb => ?_, fun r' => ?_, fun o ho a' e heo => ?_, hframe'⟩
        · have hba : b ≠ notifyAgent r := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
          simp [Function.update_of_ne hba, hnone b hb]
        · dsimp only; rw [htr_snoc]
          by_cases hrr : r' = r
          · subst hrr; simp only [Function.update_self]; exact ⟨hval', hbar', hctrl', hbef', hsh', hst', hpr'⟩
          · have hne : notifyAgent r' ≠ notifyAgent r := fun e => hrr (notifyAgent_injective e)
            have hne_sp : ∀ reg off, (⟨.global r'.val, reg, off⟩ : Addr).space ≠ .global r.val := by
              intro reg off hsp; exact hrr (Fin.ext (Space.global.inj hsp))
            have hctrl_other : ∀ idx, mem.cell (extK27CtrlAddr numRanks r'.val idx) = s.mem.cell (extK27CtrlAddr numRanks r'.val idx) :=
              fun idx => hmem_other_sp _ (by rw [extK27CtrlAddr_space]; intro h; exact hrr (Fin.ext (Space.global.inj h)))
            have hchsh_other : ∀ t d, mem.cell (chSendHeadAddr r'.val t d) = s.mem.cell (chSendHeadAddr r'.val t d) :=
              fun t d => hmem_other_sp _ (hne_sp _ _)
            have hextsh_other : ∀ t d, mem.cell (extSendHeadAddr numRanks r'.val t d) = s.mem.cell (extSendHeadAddr numRanks r'.val t d) :=
              fun t d => hmem_other_sp _ (hne_sp _ _)
            simp only [Function.update_of_ne hne, hbar_other r' hrr]
            have hsr' := hrpc r'
            cases hpc' : s.pc (notifyAgent r') with
            | none =>
              rw [hpc'] at hsr'
              exact ⟨hsr'.1,
                fun c d b => ⟨(hctrl_other _).trans (hsr'.2.1 c d b).1, htr_mem_mono _ (hsr'.2.1 c d b).2⟩,
                fun t d => (hextsh_other t.val d.val).trans (hsr'.2.2.1 t d),
                fun hp hc => htr_mem_mono _ (hsr'.2.2.2 hp hc)⟩
            | some cur' =>
              rw [hpc'] at hsr'
              cases cur' with
              | ready pc' =>
                obtain ⟨hv0, hb0, hc0, hbf0, hs0, hst0, hp0⟩ := hsr'
                exact ⟨hv0, hb0,
                  fun c d b hp => ⟨(hctrl_other _).trans (hc0 c d b hp).1, htr_mem_mono _ (hc0 c d b hp).2⟩,
                  fun hbf t d => (hchsh_other t.val d.val).trans (hbf0 hbf t d),
                  hs0,
                  fun t d hp => (hextsh_other t.val d.val).trans (hst0 t d hp),
                  fun hd hp hc => htr_mem_mono _ (hp0 hd hp hc)⟩
              | waiting h0 t0 k0 =>
                obtain ⟨pc', hnx', hv0, hb0, hc0, hbf0, hs0, hst0, hp0⟩ := hsr'
                exact ⟨pc', hnx', hv0, hb0,
                  fun c d b hp => ⟨(hctrl_other _).trans (hc0 c d b hp).1, htr_mem_mono _ (hc0 c d b hp).2⟩,
                  fun hbf t d => (hchsh_other t.val d.val).trans (hbf0 hbf t d),
                  hs0,
                  fun t d hp => (hextsh_other t.val d.val).trans (hst0 t d hp),
                  fun hd hp hc => htr_mem_mono _ (hp0 hd hp hc)⟩
        · simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho a' e heo
          · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
            obtain ⟨rfl, rfl⟩ := heo
            rw [hact]; exact hev_cls
    | deliver hout _ _ _ _ _ _ => rw [hinv_sl.1] at hout; simp at hout

/-- UNSIGNED. Unconditional `SoundLaunch` for multi-channel K27 (`extK27LaunchCore`). -/
theorem extK27_soundLaunch (numRanks numChannels numTokens : Nat) (v : K27Variant) (probePeer : Bool) :
    SoundLaunch (extK27LaunchCore numRanks numChannels numTokens v probePeer) := by
  apply (extK27_singleton numRanks numChannels numTokens v probePeer).soundLaunch_of_rosters
  intro σ₀ sched f run
  obtain ⟨-, hrpc, hhist, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
  refine rosterDiscipline_of_all_ranks_expectedTwoRoundBar (numRanks := numRanks)
    (acq := v.barrierExitMode) (by simp [extK27LaunchCore]) rfl ?_ ?_
  · intro x hx
    obtain ⟨i, -, hi_ev⟩ := exists_history_idx_of_trace_mem hx
    obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hi_ev
    obtain ⟨⟨r, hr⟩, hb, hw, -, -⟩ := hhist o (List.mem_of_getElem? ho) x.1 x.2 heo
    exact ⟨hr ▸ mem_notifyRoster r, fun b hbm _ => hb b hbm, fun c cmp n m hwe _ => hw c cmp n m hwe⟩
  · intro r
    have h := hrpc r
    cases hpc : f.pc (notifyAgent r) with
    | none => rw [hpc] at h; exact ⟨2, by omega, h.1⟩
    | some cur =>
      rw [hpc] at h
      cases cur with
      | ready pc => exact ⟨extK27BarStage pc, by cases pc <;> simp [extK27BarStage], h.2.1⟩
      | waiting _ _ _ => obtain ⟨pc, -, -, hbar, -⟩ := h; exact ⟨extK27BarStage pc, by cases pc <;> simp [extK27BarStage], hbar⟩

theorem repairedExtK27_soundLaunch (numRanks numChannels numTokens : Nat)
    (v : K27Variant := repairedK27Variant) :
    SoundLaunch (repairedExtK27Launch numRanks numChannels numTokens v) :=
  extK27_soundLaunch numRanks numChannels numTokens v Bool.false

/-- UNSIGNED. Fault-freedom (`¬ Fault`) for multi-channel K27 whenever `v.symmetric = true`. -/
theorem extK27_noFault (numRanks numChannels numTokens : Nat) (v : K27Variant) (probePeer : Bool)
    (hsymm : v.symmetric = Bool.true) (σ₀ : DistState) {sched : Schedule} {f : Config ExtK27PC}
    (run : Run (extK27LaunchCore numRanks numChannels numTokens v probePeer)
      ((extK27LaunchCore numRanks numChannels numTokens v probePeer).initial σ₀) sched f) :
    ¬ Fault (extK27LaunchCore numRanks numChannels numTokens v probePeer) f := by
  let sl := extK27_singleton numRanks numChannels numTokens v probePeer
  obtain ⟨hnone, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
  apply sl.noFault_of_waiting run
  intro a h k hat
  have hne : notifyRank? numRanks a ≠ none := fun hn => by rw [hnone a hn] at hat; cases hat
  obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hne
  have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
  subst ha
  have hsr := hrpc r; rw [hat] at hsr
  obtain ⟨pc, hnx, hval, -⟩ := hsr
  cases pc with
  | zeroCtrl idx =>
    simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    refine ⟨?_, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
    have hsp := extK27CtrlAddr_space numRanks r.val idx
    rcases hp : extK27CtrlAddr numRanks r.val idx with ⟨sp, reg, off⟩
    simp only [hp] at hsp; subst hsp
    exact accessibleBy_notify_access v.symmetric .store r.val reg off .plain (notifyAgent r) (Or.inl hsymm)
  | loadSH idx sh =>
    simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .load _ _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inl ⟨_, _, rfl, rfl⟩⟩
  | storeSH idx sh =>
    simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .store _ _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
  | barArrive =>
    simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r),
      Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
  | barWait =>
    simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_wait v.symmetric .ge (1 * numRanks) v.barrierExitMode (notifyAgent r),
      Or.inr (Or.inr (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl, rfl⟩))⟩
  | peerProbe =>
    simp only [extK27Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
    exact ⟨accessibleBy_notify_access v.symmetric .load _ _ _ .plain (notifyAgent r) (Or.inl hsymm),
      Or.inl ⟨_, _, rfl, rfl⟩⟩
  | done => simp [extK27Next] at hnx

/-- UNSIGNED. **Multi-channel Repaired K27 `DRF`:** unconditional for arbitrary `numRanks`,
`numChannels`, `numTokens`, and `σ₀` (every access is strictly rank-local in `.global r`). -/
theorem repairedExtK27_drf (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    DRF (repairedExtK27Launch numRanks numChannels numTokens repairedK27Variant) σ₀ := by
  have sl := extK27_singleton numRanks numChannels numTokens repairedK27Variant Bool.false
  intro sched f run hrace
  obtain ⟨i, j, x, y, p, k₁, k₂, m₁, m₂, hij, hx, hy, haccx, haccy, -, -, hnoHB⟩ := hrace
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, -, hhist, -⟩ := extK27Inv_of_run numRanks numChannels numTokens repairedK27Variant Bool.false σ₀ run
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hnoHB (hb_of_program_order hx hy hij (hinv_sl.2.2.1 x hx_mem).1 (hown ▸ (hinv_sl.2.2.1 y hy_mem).1))
  · have hseg_empty : ∀ o ∈ f.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅ := by
      refine Run.induction_snoc (fun s => ∀ o ∈ s.history, ∀ a' rd' wr', o = .segment a' rd' wr' → rd' = ∅ ∧ wr' = ∅)
        (fun _ ho => by simp [Launch.initial] at ho) ?_ run
      intro _ s _ _ r_s ih mv
      cases mv with
      | @segment a'' pc seg _ _ hcode _ _ _ =>
        simp only [repairedExtK27Launch, extK27LaunchCore] at hcode; subst hcode
        intro o ho a' rd' wr' heq
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact ih o ho a' rd' wr' heq
        · cases heq; exact ⟨rfl, rfl⟩
      | @fire a'' h0 t0 k0 _ _ atPC _ hevs =>
        obtain ⟨-, rfl, -⟩ := (sl.run_invariants r_s).2.2.2 a'' h0 t0 k0 atPC
        cases hevs with
        | cons _ _ _ _ hrest =>
          cases hrest; intro o ho a' rd' wr' heq
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact ih o ho a' rd' wr' heq
          · cases heq
      | deliver hout _ _ _ _ _ _ => rw [sl.no_pending r_s] at hout; simp at hout
    have hx_ev : ∃ e₁, x.event? = some (x.owner, e₁) ∧ (k₁, p, m₁) ∈ e₁.accesses := by
      cases x with
      | segment a rd wr =>
        rcases hseg_empty _ hx_mem a rd wr rfl with ⟨rfl, rfl⟩
        cases k₁ <;> cases m₁ <;> simp [Occurrence.access] at haccx
      | issued a e =>
        have hact : e.actor = a := by
          have := (hinv_sl.2.2.1 _ hx_mem).1; simp [Occurrence.program?, Occurrence.owner] at this; exact this.symm
        exact ⟨e.event, by simp [Occurrence.event?, Occurrence.owner, hact], haccx⟩
      | delivered a t st => exact absurd rfl ((hinv_sl.2.2.1 _ hx_mem).2.1 a t st)
    have hy_ev : ∃ e₂, y.event? = some (y.owner, e₂) ∧ (k₂, p, m₂) ∈ e₂.accesses := by
      cases y with
      | segment a rd wr =>
        rcases hseg_empty _ hy_mem a rd wr rfl with ⟨rfl, rfl⟩
        cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at haccy
      | issued a e =>
        have hact : e.actor = a := by
          have := (hinv_sl.2.2.1 _ hy_mem).1; simp [Occurrence.program?, Occurrence.owner] at this; exact this.symm
        exact ⟨e.event, by simp [Occurrence.event?, Occurrence.owner, hact], haccy⟩
      | delivered a t st => exact absurd rfl ((hinv_sl.2.2.1 _ hy_mem).2.1 a t st)
    obtain ⟨e₁, he₁, hmem₁⟩ := hx_ev
    obtain ⟨e₂, he₂, hmem₂⟩ := hy_ev
    obtain ⟨r₁, hr₁, hsp₁⟩ := (hhist x hx_mem x.owner e₁ he₁).2.2.2.2 rfl k₁ p m₁ hmem₁
    obtain ⟨r₂, hr₂, hsp₂⟩ := (hhist y hy_mem y.owner e₂ he₂).2.2.2.2 rfl k₂ p m₂ hmem₂
    have hr_eq : r₁ = r₂ := Fin.ext (Space.global.inj (hsp₁.symm.trans hsp₂))
    exact hown (hr₁.trans (congrArg notifyAgent hr_eq) |>.trans hr₂.symm)

private def extK27PhaseMeas (numRanks numChannels numTokens : Nat) : ExtK27PC → Nat
  | .zeroCtrl idx => (2 * numChannels * numRanks - idx) + 2 * (numTokens * numRanks) + 1
  | .loadSH idx _ => (numTokens * numRanks - idx) + numTokens * numRanks + 1
  | .storeSH idx _ => (numTokens * numRanks - idx) + 1
  | .barArrive => 1
  | .barWait => 3
  | .peerProbe => 2
  | .done => 1

private theorem extK27Next_emit_same_meas_stage {numRanks numChannels numTokens : Nat}
    {v : K27Variant} {probePeer : Bool} {r : Fin numRanks} {pc₁ pc₂ : ExtK27PC}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtK27PC}
    (h₁ : extK27Next numRanks numChannels numTokens v probePeer r pc₁ = .emitGroup h t k)
    (h₂ : extK27Next numRanks numChannels numTokens v probePeer r pc₂ = .emitGroup h t k) :
    extK27BarStage pc₁ = extK27BarStage pc₂ ∧
    extK27PhaseMeas numRanks numChannels numTokens pc₁ =
      extK27PhaseMeas numRanks numChannels numTokens pc₂ := by
  have hnr : 0 < numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
  have hev : ∀ pc, extK27Next numRanks numChannels numTokens v probePeer r pc = .emitGroup h t k →
      (match pc with
       | .zeroCtrl i => h.event = .access .store (extK27CtrlAddr numRanks r.val i) .plain
       | .loadSH i _ => h.event = .access .load (chSendHeadAddr r.val (i / numRanks) (i % numRanks)) .plain
       | .storeSH i _ => h.event = .access .store (extSendHeadAddr numRanks r.val (i / numRanks) (i % numRanks)) .plain
       | .barArrive => h.event = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
       | .barWait => h.event = .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode
       | .peerProbe => h.event = .access .load (extChannelHead 0 ((r.val + 1) % numRanks) 0) .plain
       | .done => False) := by
    intro pc hpc
    cases pc with
    | zeroCtrl i =>
      dsimp only [extK27Next] at hpc
      by_cases hi : i < 2 * numChannels * numRanks
      · simp only [hi, ↓reduceIte, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
      · simp only [hi, ↓reduceIte] at hpc; cases hpc
    | loadSH i sh =>
      dsimp only [extK27Next] at hpc
      by_cases hi : i < numTokens * numRanks
      · simp only [hi, ↓reduceIte, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
      · simp only [hi, ↓reduceIte] at hpc; cases hpc
    | storeSH i sh =>
      dsimp only [extK27Next] at hpc
      by_cases hi : i < numTokens * numRanks
      · simp only [hi, ↓reduceIte, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
      · simp only [hi, ↓reduceIte] at hpc; cases hpc
    | barArrive | barWait =>
      simp only [extK27Next, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
    | peerProbe =>
      dsimp only [extK27Next] at hpc
      by_cases hc : 0 < numChannels
      · simp only [hc, ↓reduceIte, Next.emitGroup.injEq] at hpc; rw [← hpc.1]
      · simp only [hc, ↓reduceIte] at hpc; cases hpc
    | done => cases hpc
  have e1 := hev pc₁ h₁
  have e2 := hev pc₂ h₂
  cases pc₁ with
  | zeroCtrl i1 =>
    cases pc₂ with
    | zeroCtrl i2 =>
      have hEq := e1.symm.trans e2; simp only [Event.access.injEq] at hEq
      have hi := (extK27CtrlAddr_inj hEq.2.1).2; subst hi; exact ⟨rfl, rfl⟩
    | storeSH i2 _ =>
      have hEq := e1.symm.trans e2; simp only [Event.access.injEq] at hEq
      have hrg := extK27CtrlAddr_region numRanks r.val i1
      rw [hEq.2.1] at hrg; simp [extSendHeadAddr] at hrg
    | loadSH _ _ | barArrive | barWait | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | loadSH i1 _ =>
    cases pc₂ with
    | loadSH i2 _ =>
      have hEq := e1.symm.trans e2
      simp only [Event.access.injEq, chSendHeadAddr, Addr.mk.injEq, Nat.pair_eq_pair] at hEq
      have hi : i1 = i2 := by
        rw [← Nat.div_add_mod i1 numRanks, ← Nat.div_add_mod i2 numRanks, hEq.2.1.2.2.1, hEq.2.1.2.2.2]
      subst hi; exact ⟨rfl, rfl⟩
    | peerProbe =>
      have hEq := e1.symm.trans e2; simp [chSendHeadAddr, extChannelHead] at hEq
    | zeroCtrl _ | storeSH _ _ | barArrive | barWait => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | storeSH i1 _ =>
    cases pc₂ with
    | storeSH i2 _ =>
      have hEq := e1.symm.trans e2
      simp only [Event.access.injEq, extSendHeadAddr, Addr.mk.injEq] at hEq
      have hdm1 := Nat.div_add_mod i1 numRanks; have hdm2 := Nat.div_add_mod i2 numRanks
      have hi : i1 = i2 := by rw [Nat.mul_comm] at hdm1 hdm2; omega
      subst hi; exact ⟨rfl, rfl⟩
    | zeroCtrl i2 =>
      have hEq := e1.symm.trans e2; simp only [Event.access.injEq] at hEq
      have hrg := extK27CtrlAddr_region numRanks r.val i2
      rw [← hEq.2.1] at hrg; simp [extSendHeadAddr] at hrg
    | loadSH _ _ | barArrive | barWait | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | barArrive =>
    cases pc₂ with
    | barArrive => exact ⟨rfl, rfl⟩
    | zeroCtrl _ | loadSH _ _ | storeSH _ _ | barWait | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | barWait =>
    cases pc₂ with
    | barWait => exact ⟨rfl, rfl⟩
    | zeroCtrl _ | loadSH _ _ | storeSH _ _ | barArrive | peerProbe => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | peerProbe =>
    cases pc₂ with
    | peerProbe => exact ⟨rfl, rfl⟩
    | loadSH _ _ => have hEq := e1.symm.trans e2; simp [chSendHeadAddr, extChannelHead] at hEq
    | zeroCtrl _ | storeSH _ _ | barArrive | barWait => rw [e1] at e2; cases e2
    | done => exact e2.elim
  | done => exact e1.elim

/-- UNSIGNED. Multi-channel K27 `CanCompleteFromEveryPrefix` (for any `v` with `v.symmetric = true`
and both `probePeer = false` and `probePeer = true`). -/
theorem extK27_canCompleteFromEveryPrefix (numRanks numChannels numTokens : Nat)
    (v : K27Variant) (probePeer : Bool) (hsymm : v.symmetric = Bool.true) (σ₀ : DistState) :
    CanCompleteFromEveryPrefix (extK27LaunchCore numRanks numChannels numTokens v probePeer) σ₀ := by
  let l := extK27LaunchCore numRanks numChannels numTokens v probePeer
  have sl := extK27_singleton numRanks numChannels numTokens v probePeer
  have hstep_r : ∀ {sched : Schedule} {f : Config ExtK27PC} (r : Fin numRanks),
      Run l (l.initial σ₀) sched f →
      (∀ pc, f.pc (notifyAgent r) = some (.ready pc) →
        ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
          (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
          c_next.pc (notifyAgent r) = (extK27Next numRanks numChannels numTokens v probePeer r pc).cursor) ∧
      (∀ h k, f.pc (notifyAgent r) = some (.waiting h [] k) →
        (∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
          n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter) →
        ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
          (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
          ∃ vf, c_next.pc (notifyAgent r) = some (.ready (k [vf]))) := by
    intro sched f r run
    obtain ⟨hnone, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
    constructor
    · intro pc hat
      refine ⟨_, sl.step_segment run hat, fun b hne => by simp [Function.update_of_ne hne], ?_⟩
      simp [extK27LaunchCore, notifyRank?_notifyAgent]
    · intro h k hat hcnt_ok
      have hsr := hrpc r; rw [hat] at hsr
      obtain ⟨pc, hnx, hval, -⟩ := hsr
      have hgo_fire : ∀ {mem : DistState} {v_f : Option MemCell},
          h.event.AccessibleBy l.symm h.actor → Fire l f.toMachine h mem f.pending v_f →
          ∃ c_next, step l f (.agent (notifyAgent r)) c_next ∧
            (∀ b, b ≠ notifyAgent r → c_next.pc b = f.pc b) ∧
            ∃ vf, c_next.pc (notifyAgent r) = some (.ready (k [vf])) :=
        fun hacc hfire => ⟨_, sl.step_fire_singleton run hat hacc hfire,
          fun b hne => by simp [Function.update_of_ne hne], _, Function.update_self ..⟩
      cases pc with
      | zeroCtrl idx =>
        simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        have hsp := extK27CtrlAddr_space numRanks r.val idx
        have hacc : (Event.access .store (extK27CtrlAddr numRanks r.val idx) .plain).AccessibleBy l.symm (notifyAgent r) := by
          rcases hp : extK27CtrlAddr numRanks r.val idx with ⟨sp, reg, off⟩
          simp only [hp] at hsp; subst hsp
          exact accessibleBy_notify_access v.symmetric .store r.val reg off .plain (notifyAgent r) (Or.inl hsymm)
        exact hgo_fire hacc (Fire.store _ _ _ _)
      | loadSH idx sh =>
        simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .load _ _ _ .plain (notifyAgent r) (Or.inl hsymm))
          (Fire.load _ _ _)
      | storeSH idx sh =>
        simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .store _ _ _ .plain (notifyAgent r) (Or.inl hsymm))
          (Fire.store _ _ _ _)
      | barArrive =>
        simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_bump v.symmetric .add 1 (.atomic .sys .release) (notifyAgent r))
          (Fire.bump _ _ (Counter.value l.initialCount f.trace notifyBarrierCounter) (fun _ => rfl))
      | barWait =>
        simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_wait v.symmetric .ge (1 * numRanks) v.barrierExitMode (notifyAgent r))
          (Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode _ rfl (hcnt_ok (1 * numRanks) rfl))
      | peerProbe =>
        simp only [extK27Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
        exact hgo_fire (accessibleBy_notify_access v.symmetric .load _ _ _ .plain (notifyAgent r) (Or.inl hsymm))
          (Fire.load _ _ _)
      | done => simp [extK27Next] at hnx
  -- Phase 1: advance rank `r` until `1 ≤ arrivals r` (stage ≥ 1)
  have hadv1 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK27PC},
      Run l (l.initial σ₀) sched f →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro r
    have hgo : ∀ (fuel : Nat) {sched : Schedule} {f : Config ExtK27PC},
        Run l (l.initial σ₀) sched f →
        (match f.pc (notifyAgent r) with
         | none => True
         | some (.ready pc) => extK27BarStage pc = 0 → 2 * extK27PhaseMeas numRanks numChannels numTokens pc ≤ fuel
         | some (.waiting h t k) => ∃ pc, extK27Next numRanks numChannels numTokens v probePeer r pc = .emitGroup h t k ∧
             (extK27BarStage pc = 0 → 2 * extK27PhaseMeas numRanks numChannels numTokens pc - 1 ≤ fuel)) →
        ∃ cs g, Run l f cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched f run hfuel
        obtain ⟨-, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.1
          simp only at ha; exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr hfuel
          cases cur with
          | ready pc =>
            by_cases hs0 : extK27BarStage pc = 0
            · have hm := hfuel hs0; cases pc <;> (simp [extK27BarStage, extK27PhaseMeas] at hs0 hm; try omega)
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2.1
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK27BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            obtain ⟨pc, hnx, hval, hbar, -⟩ := hsr
            obtain ⟨pc', hnx', hm'⟩ := hfuel
            by_cases hs0 : extK27BarStage pc = 0
            · obtain ⟨hstg, hmeas⟩ := extK27Next_emit_same_meas_stage hnx hnx'
              have hm := hm' (hstg ▸ hs0); rw [← hmeas] at hm
              cases pc <;> (simp [extK27BarStage, extK27PhaseMeas] at hs0 hm; try omega)
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK27BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
      | succ fuel ih =>
        intro sched f run hfuel
        obtain ⟨-, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none =>
          rw [hpc] at hsr
          have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.1
          simp only at ha; exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, by omega⟩
        | some cur =>
          rw [hpc] at hsr hfuel
          cases cur with
          | ready pc =>
            by_cases hs0 : extK27BarStage pc = 0
            · have hm := hfuel hs0
              obtain ⟨c1, mv1, hoth1, hpc1⟩ := (hstep_r r run).1 pc hpc
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              have hfuel1 : match c1.pc (notifyAgent r) with
                  | none => True
                  | some (.ready pc') => extK27BarStage pc' = 0 → 2 * extK27PhaseMeas numRanks numChannels numTokens pc' ≤ fuel
                  | some (.waiting h t k) => ∃ pc', extK27Next numRanks numChannels numTokens v probePeer r pc' = .emitGroup h t k ∧
                      (extK27BarStage pc' = 0 → 2 * extK27PhaseMeas numRanks numChannels numTokens pc' - 1 ≤ fuel) := by
                rw [hpc1]
                cases hnx : extK27Next numRanks numChannels numTokens v probePeer r pc with
                | finish => trivial
                | emitGroup h0 t0 k0 => exact ⟨pc, hnx, fun _ => by omega⟩
              obtain ⟨cs, g, hrg, hothg, harrg, hge1⟩ := ih hrun1 hfuel1
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge1⟩
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2.1
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK27BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar, -⟩ := hsr
            obtain ⟨pc', hnx', hm'⟩ := hfuel
            by_cases hs0 : extK27BarStage pc = 0
            · obtain ⟨hstg, hmeas⟩ := extK27Next_emit_same_meas_stage hnx hnx'
              have hm : 2 * extK27PhaseMeas numRanks numChannels numTokens pc - 1 ≤ fuel + 1 := by
                rw [hmeas]; exact hm' (hstg ▸ hs0)
              have hnot_wait : ∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
                  n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
                intro n hw
                cases pc with
                | zeroCtrl idx => simp [extK27Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | loadSH idx sh => simp [extK27Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | storeSH idx sh => simp [extK27Next, hval] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | barArrive => simp [extK27Next] at hnx; obtain ⟨rfl, -, -⟩ := hnx; cases hw
                | _ => simp [extK27BarStage] at hs0
              obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_r r run).2 h k hpc hnot_wait
              have hrun1 := Run.trans run (.cons mv1 (.nil c1))
              have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                  Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
                intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
                have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
                unfold Trace.arrivals; rw [htr, List.countP_append]; omega
              have hfuel1 : match c1.pc (notifyAgent r) with
                  | none => True
                  | some (.ready pc0) => extK27BarStage pc0 = 0 → 2 * extK27PhaseMeas numRanks numChannels numTokens pc0 ≤ fuel
                  | some (.waiting h0 t0 k0) => ∃ pc0, extK27Next numRanks numChannels numTokens v probePeer r pc0 = .emitGroup h0 t0 k0 ∧
                      (extK27BarStage pc0 = 0 → 2 * extK27PhaseMeas numRanks numChannels numTokens pc0 - 1 ≤ fuel) := by
                rw [hpc1]; intro hs0'
                cases pc with
                | zeroCtrl idx =>
                  simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                  dsimp only at hs0' ⊢; split_ifs at hs0' ⊢ <;> (simp [extK27PhaseMeas] at hm ⊢; try omega)
                | loadSH idx sh =>
                  simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                  dsimp only at hs0' ⊢; split_ifs at hs0' ⊢ <;> (simp [extK27PhaseMeas] at hm ⊢; try omega)
                | storeSH idx sh =>
                  simp only [extK27Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                  dsimp only at hs0' ⊢; split_ifs at hs0' ⊢ <;> (simp [extK27PhaseMeas] at hm ⊢; try omega)
                | barArrive =>
                  simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                  simp [extK27BarStage] at hs0'
                | _ => simp [extK27BarStage] at hs0
              obtain ⟨cs, g, hrg, hothg, harrg, hge1⟩ := ih hrun1 hfuel1
              exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
                fun b hne => (hothg b hne).trans (hoth1 b hne),
                fun r' => Nat.le_trans (hle_arr r') (harrg r'), hge1⟩
            · have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
              have hge : 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
                cases pc <;> simp [extK27BarStage] at hs0 ha <;> omega
              exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hge⟩
    intro sched f run
    obtain ⟨-, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
    have hsr := hrpc r
    refine hgo (2 * (2 * numChannels * numRanks + 2 * (numTokens * numRanks) + 2)) run ?_
    cases hpc : f.pc (notifyAgent r) with
    | none => trivial
    | some cur =>
      rw [hpc] at hsr
      cases cur with
      | ready pc => intro hs0; cases pc <;> (simp [extK27BarStage, extK27PhaseMeas] at hs0 ⊢; try omega)
      | waiting _ _ _ =>
        obtain ⟨pc, hnx, -⟩ := hsr
        exact ⟨pc, hnx, fun hs0 => by cases pc <;> (simp [extK27BarStage, extK27PhaseMeas] at hs0 ⊢; try omega)⟩
  -- Phase 2: given `∀ r, 1 ≤ arrivals r`, finish rank `r` (`barWait → peerProbe? → done → none`)
  have hcnt_ge1 : ∀ {sched : Schedule} {f : Config ExtK27PC},
      Run l (l.initial σ₀) sched f →
      (∀ r : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter) →
      1 * numRanks ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
    intro sched f run hall
    obtain ⟨-, -, hhist, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
    have hadds : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = notifyBarrierCounter →
        x.1 ∈ notifyRoster numRanks ∧ b.op = .add ∧ b.amount = 1 := by
      intro x hx b hb _
      obtain ⟨i, -, hi⟩ := exists_history_idx_of_trace_mem hx
      obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hi
      obtain ⟨⟨r, hr⟩, hbm, -, -, -⟩ := hhist o (List.mem_of_getElem? ho) x.1 x.2 heo
      have heq := hbm b hb
      exact ⟨hr ▸ mem_notifyRoster r, by rw [heq], by rw [heq]⟩
    rw [counterValue_eq_sum_arrivals (notifyRoster_nodup numRanks) hadds]
    have hsum := sum_ge_mul_length (members := notifyRoster numRanks)
      (f := fun z => Trace.arrivals f.trace z notifyBarrierCounter) (k := 1)
      (fun z hz => by obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz; exact hall r)
    rw [notifyRoster_length] at hsum; change 1 * numRanks ≤ 0 + _; omega
  have hadv2 : ∀ (r : Fin numRanks) {sched : Schedule} {f : Config ExtK27PC},
      Run l (l.initial σ₀) sched f →
      (∀ r' : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
      ∃ cs g, Run l f cs g ∧
        (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
        (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
          Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
        g.pc (notifyAgent r) = none := by
    intro r
    have hgo : ∀ (fuel : Nat) {sched : Schedule} {f : Config ExtK27PC},
        Run l (l.initial σ₀) sched f →
        (∀ r' : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter) →
        (match f.pc (notifyAgent r) with
         | none => True
         | some (.ready pc) => 2 * extK27PhaseMeas numRanks numChannels numTokens pc ≤ fuel
         | some (.waiting h t k) => ∃ pc, extK27Next numRanks numChannels numTokens v probePeer r pc = .emitGroup h t k ∧
             2 * extK27PhaseMeas numRanks numChannels numTokens pc - 1 ≤ fuel) →
        ∃ cs g, Run l f cs g ∧
          (∀ b, b ≠ notifyAgent r → g.pc b = f.pc b) ∧
          (∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
            Trace.arrivals g.trace (notifyAgent r') notifyBarrierCounter) ∧
          g.pc (notifyAgent r) = none := by
      intro fuel
      induction fuel with
      | zero =>
        intro sched f run _ hfuel
        cases hpc : f.pc (notifyAgent r) with
        | none => exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hpc⟩
        | some cur =>
          rw [hpc] at hfuel
          cases cur with
          | ready pc => cases pc <;> simp [extK27PhaseMeas] at hfuel
          | waiting _ _ _ => obtain ⟨pc, -, hm⟩ := hfuel; cases pc <;> (simp [extK27PhaseMeas] at hm; try omega)
      | succ fuel ih =>
        intro sched f run hall1 hfuel
        obtain ⟨-, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
        have hsr := hrpc r
        cases hpc : f.pc (notifyAgent r) with
        | none => exact ⟨[], f, .nil f, fun _ _ => rfl, fun _ => Nat.le_refl _, hpc⟩
        | some cur =>
          rw [hpc] at hsr hfuel
          cases cur with
          | ready pc =>
            obtain ⟨c1, mv1, hoth1, hpc1⟩ := (hstep_r r run).1 pc hpc
            have hrun1 := Run.trans run (.cons mv1 (.nil c1))
            have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
              intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
              have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
              unfold Trace.arrivals; rw [htr, List.countP_append]; omega
            have hfuel1 : match c1.pc (notifyAgent r) with
                | none => True
                | some (.ready pc') => 2 * extK27PhaseMeas numRanks numChannels numTokens pc' ≤ fuel
                | some (.waiting h0 t0 k0) => ∃ pc', extK27Next numRanks numChannels numTokens v probePeer r pc' = .emitGroup h0 t0 k0 ∧
                    2 * extK27PhaseMeas numRanks numChannels numTokens pc' - 1 ≤ fuel := by
              rw [hpc1]
              cases hnx : extK27Next numRanks numChannels numTokens v probePeer r pc with
              | finish => trivial
              | emitGroup h0 t0 k0 => exact ⟨pc, hnx, by omega⟩
            obtain ⟨cs, g, hrg, hothg, harrg, hnone_g⟩ := ih hrun1 (fun r' => Nat.le_trans (hall1 r') (hle_arr r')) hfuel1
            exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
              fun b hne => (hothg b hne).trans (hoth1 b hne),
              fun r' => Nat.le_trans (hle_arr r') (harrg r'), hnone_g⟩
          | waiting h t k =>
            have hinv := (sl.run_invariants run).2.2.2 (notifyAgent r) h t k hpc
            rcases hinv with ⟨-, rfl, -⟩
            obtain ⟨pc, hnx, hval, hbar, -⟩ := hsr
            obtain ⟨pc', hnx', hm'⟩ := hfuel
            have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
            have h1 := hall1 r
            have hpc_is : pc = .barWait ∨ pc = .peerProbe := by
              cases pc <;> simp [extK27BarStage] at ha0 <;> try omega
              · exact Or.inl rfl
              · exact Or.inr rfl
              · simp [extK27Next] at hnx
            obtain ⟨-, hmeas⟩ := extK27Next_emit_same_meas_stage hnx hnx'
            have hm : 2 * extK27PhaseMeas numRanks numChannels numTokens pc - 1 ≤ fuel + 1 := by
              rw [hmeas]; exact hm'
            have hwait_ok : ∀ n, h.event = .wait notifyBarrierCounter .ge n v.barrierExitMode →
                n ≤ Counter.value l.initialCount f.trace notifyBarrierCounter := by
              intro n hw
              rcases hpc_is with rfl | rfl
              · simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                simp only [Event.wait.injEq] at hw; obtain ⟨-, -, rfl, -⟩ := hw
                exact hcnt_ge1 run hall1
              · simp only [extK27Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                cases hw
            obtain ⟨c1, mv1, hoth1, v_f, hpc1⟩ := (hstep_r r run).2 h k hpc hwait_ok
            have hrun1 := Run.trans run (.cons mv1 (.nil c1))
            have hle_arr : ∀ r' : Fin numRanks, Trace.arrivals f.trace (notifyAgent r') notifyBarrierCounter ≤
                Trace.arrivals c1.trace (notifyAgent r') notifyBarrierCounter := by
              intro r'; obtain ⟨ext, hext⟩ := Run.history_prefix (Run.cons mv1 (.nil c1))
              have htr : c1.trace = f.trace ++ ext.filterMap Occurrence.event? := by simp [Machine.trace, hext, List.filterMap_append]
              unfold Trace.arrivals; rw [htr, List.countP_append]; omega
            have hfuel1 : match c1.pc (notifyAgent r) with
                | none => True
                | some (.ready pc0) => 2 * extK27PhaseMeas numRanks numChannels numTokens pc0 ≤ fuel
                | some (.waiting h0 t0 k0) => ∃ pc0, extK27Next numRanks numChannels numTokens v probePeer r pc0 = .emitGroup h0 t0 k0 ∧
                    2 * extK27PhaseMeas numRanks numChannels numTokens pc0 - 1 ≤ fuel := by
              rw [hpc1]
              rcases hpc_is with rfl | rfl
              · simp only [extK27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                dsimp only; split_ifs <;> simp [extK27PhaseMeas] at hm ⊢ <;> omega
              · simp only [extK27Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                simp [extK27PhaseMeas] at hm ⊢; omega
            obtain ⟨cs, g, hrg, hothg, harrg, hnone_g⟩ := ih hrun1 (fun r' => Nat.le_trans (hall1 r') (hle_arr r')) hfuel1
            exact ⟨.agent (notifyAgent r) :: cs, g, .cons mv1 hrg,
              fun b hne => (hothg b hne).trans (hoth1 b hne),
              fun r' => Nat.le_trans (hle_arr r') (harrg r'), hnone_g⟩
    intro sched f run hall1
    obtain ⟨-, hrpc, -, -⟩ := extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ run
    have hsr := hrpc r
    refine hgo 6 run hall1 ?_
    cases hpc : f.pc (notifyAgent r) with
    | none => trivial
    | some cur =>
      rw [hpc] at hsr
      cases cur with
      | ready pc =>
        have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hsr.2.1
        have h1 := hall1 r
        cases pc <;> (simp [extK27BarStage, extK27PhaseMeas] at ha0 ⊢; try omega)
      | waiting _ _ _ =>
        obtain ⟨pc, hnx, -, hbar, -⟩ := hsr
        have ha0 := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar
        have h1 := hall1 r
        exact ⟨pc, hnx, by cases pc <;> (simp [extK27BarStage, extK27PhaseMeas] at ha0 ⊢; try omega)⟩
  -- Chain Phase 1 then Phase 2 across all ranks `0..numRanks`
  intro sched f run
  have hloop1 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l f cs g ∧
        ∀ r : Fin numRanks, r.val < m → 1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter := by
    intro m; induction m with
    | zero => intro _; exact ⟨[], f, .nil f, fun _ h => by omega⟩
    | succ m ih =>
      intro hm; obtain ⟨cs1, g1, rg1, hge1⟩ := ih (by omega)
      obtain ⟨cs2, g2, rg2, -, hmono, hrm⟩ := hadv1 ⟨m, hm⟩ (Run.trans run rg1)
      refine ⟨cs1 ++ cs2, g2, Run.trans rg1 rg2, fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · exact Nat.le_trans (hge1 r hlt) (hmono r)
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega); subst heq; exact hrm
  obtain ⟨cs1, g1, rg1, hall1⟩ := hloop1 numRanks (Nat.le_refl _)
  have hall1' : ∀ r : Fin numRanks, 1 ≤ Trace.arrivals g1.trace (notifyAgent r) notifyBarrierCounter := fun r => hall1 r r.isLt
  have hloop2 : ∀ (m : Nat) (hm : m ≤ numRanks),
      ∃ cs g, Run l g1 cs g ∧
        (∀ r : Fin numRanks, 1 ≤ Trace.arrivals g.trace (notifyAgent r) notifyBarrierCounter) ∧
        (∀ r : Fin numRanks, r.val < m → g.pc (notifyAgent r) = none) := by
    intro m; induction m with
    | zero => intro _; exact ⟨[], g1, .nil g1, hall1', fun _ h => by omega⟩
    | succ m ih =>
      intro hm; obtain ⟨cs', g', rg', h1', hnone'⟩ := ih (by omega)
      obtain ⟨cs2, g2, rg2, hoth2, hmono2, hrm⟩ := hadv2 ⟨m, hm⟩ (Run.trans run (Run.trans rg1 rg')) h1'
      refine ⟨cs' ++ cs2, g2, Run.trans rg' rg2, fun r => Nat.le_trans (h1' r) (hmono2 r), fun r hr => ?_⟩
      by_cases hlt : r.val < m
      · have hne : notifyAgent r ≠ notifyAgent ⟨m, hm⟩ := fun e => by
          have := congrArg Fin.val (notifyAgent_injective e); dsimp only at this; omega
        rw [hoth2 (notifyAgent r) hne]; exact hnone' r hlt
      · have heq : r = ⟨m, hm⟩ := Fin.ext (by dsimp; omega); subst heq; exact hrm
  obtain ⟨cs2, g2, rg2, -, hall2⟩ := hloop2 numRanks (Nat.le_refl _)
  have rfull := Run.trans run (Run.trans rg1 rg2)
  refine ⟨cs1 ++ cs2, g2, Run.trans rg1 rg2, ?_, fun o ho => by rw [sl.no_pending rfull] at ho; simp at ho⟩
  intro a
  cases hr : notifyRank? numRanks a with
  | none => exact (extK27Inv_of_run numRanks numChannels numTokens v probePeer σ₀ rfull).1 a hr
  | some r => rw [notifyRank?_eq_some_iff.mp hr]; exact hall2 r r.isLt

/-- UNSIGNED. Multi-channel Repaired K27 `Completes`. -/
theorem repairedExtK27_completes (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    Completes (repairedExtK27Launch numRanks numChannels numTokens repairedK27Variant) σ₀ := by
  obtain ⟨sched, f, hrun, hcomp⟩ :=
    extK27_canCompleteFromEveryPrefix numRanks numChannels numTokens repairedK27Variant Bool.false rfl σ₀ [] _ (.nil _)
  exact ⟨sched, f, hrun, hcomp, repairedExtK27_drf numRanks numChannels numTokens σ₀ sched f hrun⟩

/-- UNSIGNED. Multi-channel Repaired K27 `ImplementsAll` against `ExtK27Post`. -/
theorem repairedExtK27_implementsAll (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    ImplementsAll (repairedExtK27Launch numRanks numChannels numTokens repairedK27Variant) σ₀
      (ExtK27Post numRanks numChannels numTokens σ₀) := by
  have sl := extK27_singleton numRanks numChannels numTokens repairedK27Variant Bool.false
  refine ⟨⟨repairedExtK27_soundLaunch numRanks numChannels numTokens repairedK27Variant,
      repairedExtK27_drf numRanks numChannels numTokens σ₀,
      fun sched f run => extK27_noFault numRanks numChannels numTokens repairedK27Variant Bool.false rfl σ₀ run⟩,
    fun sched f run hcomp => ?_⟩
  have hnr := (sl.run_invariants run).2.1
  obtain ⟨-, hrpc, -, hframe⟩ := extK27Inv_of_run numRanks numChannels numTokens repairedK27Variant Bool.false σ₀ run
  refine ⟨hnr, fun c s d => ?_, fun s t d => ?_, hframe⟩
  · have h := hrpc s; rw [hcomp.1 (notifyAgent s)] at h
    have h0 := (h.2.1 c d ⟨0, by omega⟩).1
    have h1 := (h.2.1 c d ⟨1, by omega⟩).1
    obtain ⟨-, hb0, hc0, hd0⟩ := extK27CtrlIdx_decode c.isLt d.isLt (by omega : 0 < 2)
    obtain ⟨-, hb1, hc1, hd1⟩ := extK27CtrlIdx_decode c.isLt d.isLt (by omega : 1 < 2)
    have ha0 : extK27CtrlAddr numRanks s.val ((c.val * numRanks + d.val) * 2 + 0) = extChannelHead c.val s.val d.val := by
      unfold extK27CtrlAddr; simp only [hb0, hc0, hd0, ↓reduceIte]
    have ha1 : extK27CtrlAddr numRanks s.val ((c.val * numRanks + d.val) * 2 + 1) = extChannelTail c.val s.val d.val := by
      unfold extK27CtrlAddr; simp only [hb1, hc1, hd1]; simp
    exact ⟨ha0 ▸ h0, ha1 ▸ h1⟩
  · have h := hrpc s; rw [hcomp.1 (notifyAgent s)] at h
    simpa [repairedK27Variant] using h.2.2.1 t d

/-- UNSIGNED. **Multi-channel Repaired K27 discharges `ExtAfterNotifyS4` AND preserves `ExtRowLayoutS4`
and `ExtStartS4`:** starting directly from ANY post-dispatch + post-expert S4 state `σ₀` whose
`chSendHeadAddr` cells hold K25/K26's `E.sendHeadVal` (and whose `"x"` and CTA-shared cells satisfy
`ExtRowLayoutS4` and `ExtStartS4`), every complete run of `repairedExtK27Launch` yields
`ExtAfterNotifyS4 Ec f27.mem ∧ ExtRowLayoutS4 Ec back f27.mem ∧ ExtStartS4 Ec f27.mem`! -/
theorem repairedExtK27_discharges_extCombine (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden))
    (σ₀ : DistState)
    (hSH : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ₀.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d))
    (hRL : ExtRowLayoutS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) back σ₀)
    (hStart : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ₀)
    {sched : Schedule} {f27 : Config ExtK27PC}
    (run : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial σ₀)
      sched f27)
    (hComp : Complete f27) :
    let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    ExtAfterNotifyS4 Ec f27.mem ∧ ExtRowLayoutS4 Ec back f27.mem ∧ ExtStartS4 Ec f27.mem := by
  intro Ec
  obtain ⟨-, hctrl, hsh_out, hframe⟩ :=
    (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens σ₀).2 sched f27 run hComp
  refine ⟨⟨fun c s d => (hctrl c s d).1, fun c s d => (hctrl c s d).2, fun c s t d hLo hHi => ?_⟩,
    fun c s d t h hLo hHi hd => (hframe _ (by simp [IsExtK27WrittenRegion, extXAddr])).trans (hRL c s d t h hLo hHi hd),
    ⟨fun c s d => (hframe _ (by simp [IsExtK27WrittenRegion, extSharedTail])).trans (hStart.1 c s d),
     fun c s d w => (hframe _ (by simp [IsExtK27WrittenRegion, extWarpHead])).trans (hStart.2 c s d w)⟩⟩
  change f27.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = _
  rw [hsh_out s t d]
  congr 1
  refine extK27PureScan_correct Ec s d (fun t' d' => ParametricS4.readIntCell (σ₀.cell (chSendHeadAddr s.val t' d'))) ?_ c t hLo hHi
  intro t'
  dsimp only
  rw [hSH s d t']
  simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
    extDispatch_sendHeadVal_matches_chPos E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel s d t'

/-- UNSIGNED. **Negative Control 4 (Unrepaired Multi-Channel K27 Barrier Exit):**
dropping `T.barrier_blocks` (`DC:39`) exit mode to `.plain` (`unrepairedK27BarrierVariant`) breaks
`DRF` (`¬ DRF`) on `extK27PeerProbeLaunch` for every `2 ≤ numRanks`, `0 < numChannels`,
`numTokens`, and `σ₀`. -/
theorem neg_extK27_droppedExitAcquire_not_drf (numRanks numChannels numTokens : Nat)
    (hRanks : 2 ≤ numRanks) (hChannels : 0 < numChannels) (σ₀ : DistState) :
    ¬ DRF (extK27PeerProbeLaunch numRanks numChannels numTokens unrepairedK27BarrierVariant) σ₀ := by
  intro hdrf
  let l := extK27PeerProbeLaunch numRanks numChannels numTokens unrepairedK27BarrierVariant
  have sl := extK27_singleton numRanks numChannels numTokens unrepairedK27BarrierVariant Bool.true
  obtain ⟨sched, f, run, hcomp⟩ :=
    extK27_canCompleteFromEveryPrefix numRanks numChannels numTokens unrepairedK27BarrierVariant Bool.true rfl σ₀ [] _ (.nil _)
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, hrpc, hhist, -⟩ := extK27Inv_of_run numRanks numChannels numTokens unrepairedK27BarrierVariant Bool.true σ₀ run
  let r0 : Fin numRanks := ⟨0, by omega⟩
  let r1 : Fin numRanks := ⟨1, by omega⟩
  have h0 := hrpc r0; rw [hcomp.1 (notifyAgent r0)] at h0
  have h1 := hrpc r1; rw [hcomp.1 (notifyAgent r1)] at h1
  have hwr : (notifyAgent r1, .access .store (extChannelHead 0 1 0) .plain) ∈ f.trace := by
    have h := (h1.2.1 ⟨0, hChannels⟩ r0 ⟨0, by omega⟩).2
    have hidx : ((0 * numRanks + 0) * 2 + 0) = 0 := by omega
    have ha : extK27CtrlAddr numRanks 1 0 = extChannelHead 0 1 0 := by
      unfold extK27CtrlAddr; simp
    simpa [r0, r1, hidx, ha] using h
  have hrd : (notifyAgent r0, .access .load (extChannelHead 0 1 0) .plain) ∈ f.trace := by
    have h := h0.2.2.2 rfl hChannels
    have hmod : (0 + 1) % numRanks = 1 := Nat.mod_eq_of_lt (by omega)
    simpa [r0, hmod] using h
  obtain ⟨iw, -, hiw⟩ := exists_history_idx_of_trace_mem hwr
  obtain ⟨ir, -, hir⟩ := exists_history_idx_of_trace_mem hrd
  obtain ⟨ow, how, heow⟩ := Option.bind_eq_some_iff.mp hiw
  obtain ⟨or_, hor, heor⟩ := Option.bind_eq_some_iff.mp hir
  have how_own : ow.owner = notifyAgent r1 := by
    cases ow with
    | segment => simp [Occurrence.event?] at heow
    | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heow; exact congrArg Prod.fst heow
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
  have hor_own : or_.owner = notifyAgent r0 := by
    cases or_ with
    | segment => simp [Occurrence.event?] at heor
    | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at heor; exact congrArg Prod.fst heor
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hor)).2.1 a' t' st')
  have hne_own : ow.owner ≠ or_.owner := by
    rw [how_own, hor_own]; intro h; have := congrArg Fin.val (notifyAgent_injective h); simp [r0, r1] at this
  have hne_idx : iw ≠ ir := by rintro rfl; rw [how] at hor; cases hor; exact hne_own rfl
  have hacc_ow : ow.access (extChannelHead 0 1 0) .store .plain := by
    cases ow with
    | segment => simp [Occurrence.event?] at heow
    | issued a' e' => simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heow; simp [Occurrence.access, heow.2, Event.accesses]
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? how)).2.1 a' t' st')
  have hacc_or : or_.access (extChannelHead 0 1 0) .load .plain := by
    cases or_ with
    | segment => simp [Occurrence.event?] at heor
    | issued a' e' => simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heor; simp [Occurrence.access, heor.2, Event.accesses]
    | delivered a' t' st' => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hor)).2.1 a' t' st')
  have hprog := fun o ho => (hinv_sl.2.2.1 o ho).1
  have hnoDel := fun o ho => (hinv_sl.2.2.1 o ho).2.1
  have hnoInit := fun o ho => (hinv_sl.2.2.1 o ho).2.2
  have hplainWait : ∀ o ∈ f.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain :=
    fun o ho a c cmp n m heo => ((hhist o ho a _ heo).2.2.1 c cmp n m rfl).2.2
  have hplainNonBar : ∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier) :=
    fun o ho a e heo => ⟨(hhist o ho a e heo).2.2.2.1, fun b hb => by rw [(hhist o ho a e heo).2.1 b hb]; trivial⟩
  apply hdrf sched f run
  rcases Nat.lt_or_gt_of_ne hne_idx with hlt | hgt
  · exact dataRace_of_plain_cross_owner hprog hnoDel hnoInit hplainWait hplainNonBar hlt how hor
      hacc_ow hacc_or (Or.inl rfl) hne_own
  · exact dataRace_of_plain_cross_owner hprog hnoDel hnoInit hplainWait hplainNonBar hgt hor how
      hacc_or hacc_ow (Or.inr rfl) hne_own.symm

end MultiChannelNotify

/-! ## 3. Unbroken Multi-Channel Single- & Two-Iteration End-to-End S4 State Chains -/

section UnbrokenMultiChannelChains

open VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink (DispatchSiteLowered)

private theorem fireGroup_history_eq {PC : Type} {l : Launch PC} {a : Agent}
    {xs : List Emission} {m1 m2 : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a m1 xs m2 vs) :
    m2.history = m1.history ++ xs.map (Occurrence.issued a) := by
  induction fg with
  | nil => simp
  | cons _ _ _ _ _ ih => simpa [List.append_assoc] using ih

private theorem run_preserves_numRanks_and_frame_of_history {PC : Type} (l : Launch PC) (P_wr : Addr → Prop)
    (hseg : ∀ a pc, ((l.program a).segment pc).run = some)
    (hcells : l.cells.put = DistState.putCell)
    (σ₀ : DistState) {sched : Schedule} {f : Config PC}
    (run : Run l (l.initial σ₀) sched f)
    (hhist : ∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
      (∀ ak p m, (ak, p, m) ∈ e.accesses → ak.writes = Bool.true → P_wr p) ∧
      (∀ b, e.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
      (∀ tr, e ≠ .initiate tr)) :
    f.mem.numRanks = σ₀.numRanks ∧ (∀ q, ¬ P_wr q → f.mem.cell q = σ₀.cell q) := by
  have hMain := Run.induction_snoc
    (fun s : Config PC =>
      (∀ o ∈ s.history, ∀ a e, o.event? = some (a, e) →
        (∀ ak p m, (ak, p, m) ∈ e.accesses → ak.writes = Bool.true → P_wr p) ∧
        (∀ b, e.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
        (∀ tr, e ≠ .initiate tr)) →
      s.pending = [] ∧ s.mem.numRanks = σ₀.numRanks ∧ (∀ q, ¬ P_wr q → s.mem.cell q = σ₀.cell q))
    (fun _ => ⟨rfl, rfl, fun _ _ => rfl⟩)
    (by
      intro cs s u ch r_s ih mv hhist_w
      cases mv with
      | @segment a pc seg mem atPC hcode _ _ hsucc =>
        have hx := hseg a pc; rw [← hcode] at hx
        rw [hx] at hsucc; cases hsucc
        exact ih fun o ho => hhist_w o (List.mem_append_left _ ho)
      | @fire a h0 t0 k0 final vals atPC _ hfg =>
        have hEqHist := fireGroup_history_eq hfg
        have ⟨hp0, hnr0, hfr0⟩ := ih fun o ho => hhist_w o (by rw [hEqHist]; exact List.mem_append_left _ ho)
        have hxs : ∀ x ∈ h0 :: t0,
            (∀ ak p m, (ak, p, m) ∈ x.event.accesses → ak.writes = Bool.true → P_wr p) ∧
            (∀ b, x.event.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
            (∀ tr, x.event ≠ .initiate tr) := by
          intro x hx
          have hmem : Occurrence.issued a x ∈ final.history := by
            rw [hEqHist]
            exact List.mem_append_right _ (List.mem_map.mpr ⟨x, hx, rfl⟩)
          exact hhist_w (Occurrence.issued a x) hmem x.actor x.event rfl
        have hstep_fg : ∀ {xs : List Emission} {m1 m2 : Machine} {vs : List (Option MemCell)},
            FireGroup l a m1 xs m2 vs →
            m1.pending = [] → m1.mem.numRanks = σ₀.numRanks →
            (∀ q, ¬ P_wr q → m1.mem.cell q = σ₀.cell q) →
            (∀ x ∈ xs,
              (∀ ak p m, (ak, p, m) ∈ x.event.accesses → ak.writes = Bool.true → P_wr p) ∧
              (∀ b, x.event.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
              (∀ tr, x.event ≠ .initiate tr)) →
            m2.pending = [] ∧ m2.mem.numRanks = σ₀.numRanks ∧
              (∀ q, ¬ P_wr q → m2.mem.cell q = σ₀.cell q) := by
          intro xs m1 m2 vs fg
          induction fg with
          | nil => intro hp hn hf _; exact ⟨hp, hn, hf⟩
          | @cons m0 x mem1 pend1 v1 xs' final1 vs1 _ _ _ hfire hrest ihfg =>
            intro hp hn hf hall
            have hx := hall x (List.mem_cons_self ..)
            have h1 : pend1 = [] ∧ mem1.numRanks = σ₀.numRanks ∧
                (∀ q, ¬ P_wr q → mem1.cell q = σ₀.cell q) := by
              cases hfire with
              | load => exact ⟨hp, hn, hf⟩
              | @store _ p m val =>
                have hp_wr : P_wr p := hx.1 .store p m (by simp [Event.accesses]) rfl
                rw [hcells]
                exact ⟨hp, hn, fun q hq => (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)⟩
              | @update _ p m f_u =>
                have hp_wr : P_wr p := hx.1 .update p m (by simp [Event.accesses]) rfl
                rw [hcells]
                exact ⟨hp, hn, fun q hq => (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)⟩
              | fence => exact ⟨hp, hn, hf⟩
              | wait => exact ⟨hp, hn, hf⟩
              | @bump _ b old _ =>
                cases hb : b with
                | mk bc op amt mode =>
                  cases bc with
                  | word p =>
                    have hp_wr : P_wr p := hx.2.1 b (by simp [Event.bump?]) p (by rw [hb])
                    refine ⟨hp, ?_, fun q hq => ?_⟩
                    · change (l.cells.put m0.mem p _).numRanks = _; rw [hcells]; exact hn
                    · change (l.cells.put m0.mem p _).cell q = _; rw [hcells]
                      exact (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)
                  | phase _ _ | rendezvous _ | delivered _ => exact ⟨hp, hn, hf⟩
              | @discardAdd _ p amt m old _ =>
                have hp_wr : P_wr p := hx.2.1 ⟨.word p, .add, amt, m⟩ (by simp [Event.bump?]) p rfl
                rw [hcells]
                exact ⟨hp, hn, fun q hq => (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)⟩
              | @initiate _ tr _ => exact absurd rfl (hx.2.2 tr)
            exact ihfg h1.1 h1.2.1 h1.2.2 (fun y hy => hall y (List.mem_cons_of_mem _ hy))
        exact hstep_fg hfg hp0 hnr0 hfr0 hxs
      | deliver hout _ _ _ _ _ _ =>
        obtain ⟨hp0, -, -⟩ := ih fun o ho => hhist_w o (List.mem_append_left _ ho)
        rw [hp0] at hout; simp at hout)
    run
  exact (hMain hhist).2

private theorem dispatchSiteLowered_writes_global
    {E : ExtendedDispatchParams} {hasTopk : Bool} {v : ExtVariant}
    {ch : Fin E.numChannels} {s d : Fin E.numRanks} {baseOff : Nat}
    {site : DispatchSite} {e : Event}
    (h : DispatchSiteLowered E hasTopk v ch s d baseOff site e) :
    (∀ ak p m, (ak, p, m) ∈ e.accesses → ak.writes = Bool.true → ∃ r, p.space = .global r) ∧
    (∀ b, e.bump? = some b → ∀ p, b.counter = .word p → ∃ r, p.space = .global r) ∧
    (∀ tr, e ≠ .initiate tr) := by
  cases h <;>
    refine ⟨fun ak p m ha _ => ?_, fun b hb => by simp [Event.bump?] at hb, fun tr ht => by cases ht⟩
  all_goals
    simp [Event.accesses] at ha
    exact ⟨_, by rw [ha.2.1]; rfl⟩

private theorem run_preserves_numRanks_and_frame {PC : Type} (l : Launch PC) (P_wr : Addr → Prop)
    (hseg : ∀ a pc, ((l.program a).segment pc).run = some)
    (hcells : l.cells.put = DistState.putCell)
    (hwr : ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
      ∀ x ∈ h :: t,
        (∀ ak p m, (ak, p, m) ∈ x.event.accesses → ak.writes = Bool.true → P_wr p) ∧
        (∀ b, x.event.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
        (∀ tr, x.event ≠ .initiate tr))
    (σ₀ : DistState) {sched : Schedule} {f : Config PC}
    (run : Run l (l.initial σ₀) sched f) :
    f.mem.numRanks = σ₀.numRanks ∧ (∀ q, ¬ P_wr q → f.mem.cell q = σ₀.cell q) := by
  have hMain := Run.induction_snoc
    (fun s : Config PC =>
      s.pending = [] ∧
      (∀ a h t k, s.pc a = some (.waiting h t k) →
        ∀ x ∈ h :: t,
          (∀ ak p m, (ak, p, m) ∈ x.event.accesses → ak.writes = Bool.true → P_wr p) ∧
          (∀ b, x.event.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
          (∀ tr, x.event ≠ .initiate tr)) ∧
      s.mem.numRanks = σ₀.numRanks ∧
      (∀ q, ¬ P_wr q → s.mem.cell q = σ₀.cell q))
    (by
      refine ⟨rfl, fun a h t k hpc => ?_, rfl, fun _ _ => rfl⟩
      simp only [Launch.initial] at hpc
      cases hst : l.start a with
      | none => simp [hst] at hpc
      | some pc0 => simp [hst] at hpc)
    (by
      intro cs s u ch r_s ⟨hp0, hwait, hnr0, hfr0⟩ mv
      cases mv with
      | @segment a pc seg mem atPC hcode _ _ hsucc =>
        have hx := hseg a pc; rw [← hcode] at hx
        rw [hx] at hsucc; cases hsucc
        refine ⟨hp0, fun b h0 t0 k0 hpc => ?_, hnr0, hfr0⟩
        by_cases hba : b = a
        · subst hba; simp only [Function.update_self] at hpc
          cases hnx : (l.program b).next pc s.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h1 t1 k1 =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact hwr b pc s.mem h1 t1 k1 hnx
        · simp only [Function.update_of_ne hba] at hpc
          exact hwait b h0 t0 k0 hpc
      | @fire a h0 t0 k0 final vals atPC _ hfg =>
        have hxs := hwait a h0 t0 k0 atPC
        have hstep_fg : ∀ {xs : List Emission} {m1 m2 : Machine} {vs : List (Option MemCell)},
            FireGroup l a m1 xs m2 vs →
            m1.pending = [] → m1.mem.numRanks = σ₀.numRanks →
            (∀ q, ¬ P_wr q → m1.mem.cell q = σ₀.cell q) →
            (∀ x ∈ xs,
              (∀ ak p m, (ak, p, m) ∈ x.event.accesses → ak.writes = Bool.true → P_wr p) ∧
              (∀ b, x.event.bump? = some b → ∀ p, b.counter = .word p → P_wr p) ∧
              (∀ tr, x.event ≠ .initiate tr)) →
            m2.pending = [] ∧ m2.mem.numRanks = σ₀.numRanks ∧
              (∀ q, ¬ P_wr q → m2.mem.cell q = σ₀.cell q) := by
          intro xs m1 m2 vs fg
          induction fg with
          | nil => intro hp hn hf _; exact ⟨hp, hn, hf⟩
          | @cons m0 x mem1 pend1 v1 xs' final1 vs1 _ _ _ hfire hrest ih =>
            intro hp hn hf hall
            have hx := hall x (List.mem_cons_self ..)
            have h1 : pend1 = [] ∧ mem1.numRanks = σ₀.numRanks ∧
                (∀ q, ¬ P_wr q → mem1.cell q = σ₀.cell q) := by
              cases hfire with
              | load => exact ⟨hp, hn, hf⟩
              | @store _ p m val =>
                have hp_wr : P_wr p := hx.1 .store p m (by simp [Event.accesses]) rfl
                rw [hcells]
                exact ⟨hp, hn, fun q hq => (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)⟩
              | @update _ p m f_u =>
                have hp_wr : P_wr p := hx.1 .update p m (by simp [Event.accesses]) rfl
                rw [hcells]
                exact ⟨hp, hn, fun q hq => (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)⟩
              | fence => exact ⟨hp, hn, hf⟩
              | wait => exact ⟨hp, hn, hf⟩
              | @bump _ b old _ =>
                cases hb : b with
                | mk bc op amt mode =>
                  cases bc with
                  | word p =>
                    have hp_wr : P_wr p := hx.2.1 b (by simp [Event.bump?]) p (by rw [hb])
                    refine ⟨hp, ?_, fun q hq => ?_⟩
                    · change (l.cells.put m0.mem p _).numRanks = _; rw [hcells]; exact hn
                    · change (l.cells.put m0.mem p _).cell q = _; rw [hcells]
                      exact (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)
                  | phase _ _ | rendezvous _ | delivered _ => exact ⟨hp, hn, hf⟩
              | @discardAdd _ p amt m old _ =>
                have hp_wr : P_wr p := hx.2.1 ⟨.word p, .add, amt, m⟩ (by simp [Event.bump?]) p rfl
                rw [hcells]
                exact ⟨hp, hn, fun q hq => (DistState.cell_putCell_ne _ (by rintro rfl; exact hq hp_wr) _).trans (hf q hq)⟩
              | @initiate _ tr _ => exact absurd rfl (hx.2.2 tr)
            exact ih h1.1 h1.2.1 h1.2.2 (fun y hy => hall y (List.mem_cons_of_mem _ hy))
        obtain ⟨hp', hn', hf'⟩ := hstep_fg hfg hp0 hnr0 hfr0 hxs
        refine ⟨hp', fun b h1 t1 k1 hpc => ?_, hn', hf'⟩
        by_cases hba : b = a
        · subst hba; simp at hpc
        · simp only [Function.update_of_ne hba] at hpc; exact hwait b h1 t1 k1 hpc
      | deliver hout _ _ _ _ _ _ => rw [hp0] at hout; simp at hout)
    run
  exact ⟨hMain.2.2.1, hMain.2.2.2⟩

/-- UNSIGNED. Every S4 `Run` of `extendedDispatchLaunch` (for any supported `ExtVariant`) preserves
`numRanks` and all non-`.global` (including CTA `.shared`) cells — in particular, it preserves
`ExtStartS4 Ec`! -/
theorem extendedDispatch_preserves_numRanks_and_nonGlobal (E : ExtendedDispatchParams)
    (v : ExtVariant) (hv : SupportedRingVariantModes v) (σ₀ : DistState) {sched : Schedule} {f : Config ExtPC}
    (run : Run (extendedDispatchLaunch E v) ((extendedDispatchLaunch E v).initial σ₀) sched f) :
    f.mem.numRanks = σ₀.numRanks ∧ (∀ p : Addr, (∀ r, p.space ≠ .global r) → f.mem.cell p = σ₀.cell p) := by
  obtain ⟨baseOff, hSite, -⟩ := extendedDispatch_run_site_lowered E v hv σ₀ sched f run
  have h := run_preserves_numRanks_and_frame_of_history (extendedDispatchLaunch E v)
    (fun p => ∃ r, p.space = .global r) (fun _ _ => rfl) rfl σ₀ run
    (fun o ho a e he => by
      obtain ⟨ch, s, d, site, -, hLower⟩ := hSite o ho a e he
      exact dispatchSiteLowered_writes_global hLower.1)
  exact ⟨h.1, fun p hp => h.2 p fun ⟨r, hr⟩ => hp r hr⟩

/-- UNSIGNED. Every S4 `Run` of `extendedCachedDispatchLaunch` (for any supported `ExtVariant`)
preserves `numRanks` and all non-`.global` cells. -/
theorem extendedCachedDispatch_preserves_numRanks_and_nonGlobal (E : ExtendedDispatchParams)
    (v : ExtVariant) (hv : SupportedRingVariantModes v) (σ₀ : DistState) {sched : Schedule} {f : Config ExtPC}
    (run : Run (extendedCachedDispatchLaunch E v) ((extendedCachedDispatchLaunch E v).initial σ₀) sched f) :
    f.mem.numRanks = σ₀.numRanks ∧ (∀ p : Addr, (∀ r, p.space ≠ .global r) → f.mem.cell p = σ₀.cell p) := by
  obtain ⟨baseOff, hSite, -⟩ := extendedCachedDispatch_run_site_lowered E v hv σ₀ sched f run
  have h := run_preserves_numRanks_and_frame_of_history (extendedCachedDispatchLaunch E v)
    (fun p => ∃ r, p.space = .global r) (fun _ _ => rfl) rfl σ₀ run
    (fun o ho a e he => by
      obtain ⟨ch, s, d, site, -, hLower⟩ := hSite o ho a e he
      exact dispatchSiteLowered_writes_global hLower.1)
  exact ⟨h.1, fun p hp => h.2 p fun ⟨r, hr⟩ => hp r hr⟩

/-- Regions written by `extendedCombineS4Launch`: ONLY the 6 combine ring/control/output/CTA-shared
regions. All cached dispatch metadata (`rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`)
is strictly disjoint and preserved verbatim across K28! -/
def IsExtK28WrittenRegion (reg : VeriTile.Triton.RegionName) : Prop :=
  reg = "channel_x_buffers" ∨ reg = "channel_tail_idx" ∨ reg = "shared_channel_tail_idx" ∨
  reg = "channel_head_idx" ∨ reg = "recv_x" ∨ reg = "warp_channel_head_idx"

/-- UNSIGNED. **Cached-metadata survival across Extended K28 (`DL-97` Gap 3):**
every S4 `Run` of `extendedCombineS4Launch Ec` preserves `numRanks` and EVERY address outside
`IsExtK28WrittenRegion` (including `rankPrefixAddr`, `recvTopkIdxAddr`, and `recvTopkWeightAddr`)! -/
theorem extendedCombineS4_preserves_numRanks_and_frame (Ec : ExtendedCombineParams) (σ₀ : DistState)
    {sched : Schedule} {f : Config ExtCombinePC}
    (run : Run (extendedCombineS4Launch Ec) ((extendedCombineS4Launch Ec).initial σ₀) sched f) :
    f.mem.numRanks = σ₀.numRanks ∧ (∀ p : Addr, ¬ IsExtK28WrittenRegion p.region → f.mem.cell p = σ₀.cell p) := by
  refine run_preserves_numRanks_and_frame (extendedCombineS4Launch Ec)
    (fun p => IsExtK28WrittenRegion p.region) (fun _ _ => rfl) rfl ?_ σ₀ run
  intro a pc σ h0 t0 k0 hnx
  dsimp only [extendedCombineS4Launch, extendedCombineS4LaunchWith,
    ParametricS4Extended.extendedCombineProgram] at hnx
  cases a with
  | rank _ | cta _ => cases hnx
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => cases hnx
    | cons bx rest =>
      cases rest with
      | cons _ _ => cases hnx
      | nil =>
        cases pc with
        | sender ph =>
          dsimp only at hnx; split_ifs at hnx
          cases ph with
          | waitRoom b =>
            dsimp only [ParametricS4Extended.extSenderNext] at hnx; split_ifs at hnx
            cases hnx; intro x hx; simp at hx; subst hx
            exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
          | loadSrc b k h =>
            cases hnx; intro x hx; simp at hx; subst hx
            exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
          | storeSlot b k h val =>
            cases hnx; intro x hx; simp at hx; subst hx
            exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; exact Or.inl rfl),
              (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
          | pubTail b =>
            cases hnx; intro x hx; simp at hx; subst hx
            exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; exact Or.inr (Or.inl rfl)),
              (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
        | red ph =>
          cases g with
          | zero => cases hnx
          | succ w =>
            dsimp only at hnx; split_ifs at hnx
            cases ph with
            | loadSH t d acc sh =>
              dsimp only [ParametricS4Extended.extRedNext] at hnx; split_ifs at hnx
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | waitST _ _ _ _ _ =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | loadSlot _ _ _ _ _ _ =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | storeOut _ _ _ _ =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; exact (by simp [IsExtK28WrittenRegion] : IsExtK28WrittenRegion "recv_x")),
                (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | storeWH _ _ _ =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; simp [IsExtK28WrittenRegion, extWarpHead]),
                (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | retireWH d =>
              dsimp only [ParametricS4Extended.extRedNext] at hnx
              by_cases hd : d < Ec.n
              · simp only [hd, ↓reduceDIte] at hnx; cases hnx; intro x hx; simp at hx; subst hx
                exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; simp [IsExtK28WrittenRegion, extWarpHead]),
                  (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
              · simp only [hd, ↓reduceDIte] at hnx; cases hnx
        | coord _ => cases hnx
  | thread ct w d =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => cases hnx
    | cons bx rest =>
      cases rest with
      | cons _ _ => cases hnx
      | nil =>
        cases w with
        | succ _ => cases hnx
        | zero =>
          cases pc with
          | coord ph =>
            dsimp only at hnx; split_ifs at hnx
            cases ph with
            | waitTail b =>
              dsimp only [ParametricS4Extended.extCoordNext] at hnx; split_ifs at hnx
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | pubShared b =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; exact Or.inr (Or.inr (Or.inl rfl))),
                (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | waitWarpHead b w =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun ak _ _ ha hw => by simp [Event.accesses] at ha; rw [ha.1] at hw; cases hw), (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
            | pubHead b =>
              cases hnx; intro x hx; simp at hx; subst hx
              exact ⟨(fun _ p _ ha _ => by simp [Event.accesses] at ha; rw [ha.2.1]; exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))),
                (fun _ hb => by simp [Event.bump?] at hb), (fun _ ht => by cases ht)⟩
          | _ => cases hnx

/-- UNSIGNED. Pure rank-local multi-hidden expert write-back directly onto `σ`: overwrites ONLY
global `"x"` cells (`extXAddr E.hidden d.val row h.val`) with
`MemCell.real (evalLocalExpertsExt E expertFn σ d row h)`, preserving `numRanks`, `chSendHeadAddr`,
`rankPrefixAddr`, `recvTopkIdxAddr`, `recvTopkWeightAddr`, and all CTA-shared cells verbatim! -/
noncomputable def applyLocalExpertsExt (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ : DistState) : DistState where
  numRanks := σ.numRanks
  cell p :=
    if p.region.name = "x" then
      match p.space with
      | .global d =>
        if hd : d < E.numRanks then
          let row := p.offset / E.hidden
          let h0 := p.offset % E.hidden
          if hh : h0 < E.hidden then
            MemCell.real (evalLocalExpertsExt E expertFn σ ⟨d, hd⟩ row ⟨h0, hh⟩)
          else σ.cell p
        else σ.cell p
      | _ => σ.cell p
    else σ.cell p
  context := σ.context

theorem applyLocalExpertsExt_numRanks (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ)) (σ : DistState) :
    (applyLocalExpertsExt E expertFn σ).numRanks = σ.numRanks := rfl

theorem applyLocalExpertsExt_cell_x (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ)) (σ : DistState)
    (d : Fin E.numRanks) (row : Nat) (h : Fin E.hidden) :
    (applyLocalExpertsExt E expertFn σ).cell (extXAddr E.hidden d.val row h.val) =
      MemCell.real (evalLocalExpertsExt E expertFn σ d row h) := by
  have hdiv : (row * E.hidden + h.val) / E.hidden = row := by
    rw [Nat.mul_comm, Nat.mul_add_div E.hHidden, Nat.div_eq_of_lt h.isLt, Nat.add_zero]
  have hmod : (row * E.hidden + h.val) % E.hidden = h.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h.isLt]
  simp only [applyLocalExpertsExt, extXAddr, d.isLt, h.isLt, hdiv, hmod, ↓reduceIte, ↓reduceDIte]

theorem applyLocalExpertsExt_cell_ne_x (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ)) (σ : DistState)
    (p : Addr) (hne : p.region.name ≠ "x") :
    (applyLocalExpertsExt E expertFn σ).cell p = σ.cell p := by
  simp [applyLocalExpertsExt, hne]

/-- UNSIGNED. Pure CTA-shared scratchpad zeroing (`DC:230–237`) at K28 launch entry: resets ONLY
`.shared` cells in regions `"shared_channel_tail_idx"` and `"warp_channel_head_idx"` to
`.of .nat 0`, preserving ALL `.global` memory (`numRanks`, `ExtAfterNotifyS4`, `ExtRowLayoutS4`,
cached metadata) verbatim! -/
def resetK28SharedMem (σ : DistState) : DistState where
  numRanks := σ.numRanks
  cell p :=
    match p.space with
    | .shared _ =>
      if p.region.name = "shared_channel_tail_idx" ∨ p.region.name = "warp_channel_head_idx" then
        .of .nat 0
      else σ.cell p
    | _ => σ.cell p
  context := σ.context

theorem resetK28SharedMem_numRanks (σ : DistState) : (resetK28SharedMem σ).numRanks = σ.numRanks := rfl

theorem resetK28SharedMem_extStart (Ec : ExtendedCombineParams) (σ : DistState) :
    ExtStartS4 Ec (resetK28SharedMem σ) :=
  ⟨fun c s d => by simp [resetK28SharedMem, extSharedTail],
   fun c s d w => by simp [resetK28SharedMem, extWarpHead]⟩

theorem resetK28SharedMem_cell_global (σ : DistState) (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat) :
    (resetK28SharedMem σ).cell ⟨.global r, reg, off⟩ = σ.cell ⟨.global r, reg, off⟩ := rfl

private theorem withPayloadH_tokenToRank_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
  congr 1; funext j
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_routing_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    (E.withPayloadH np).toDispatchParams.routing = E.toDispatchParams.routing := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routing
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  congr 1
  · funext s t; ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact iff_of_eq (congrArg (· = Bool.true) (withPayloadH_tokenToRank_eq E np s t d))
  · funext s t d
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_endOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.endOffset s d = E.toDispatchParams.endOffset s d := by
  rw [← endOffset_dispatchParams_eq_endOffset (E.withPayloadH np).toDispatchParams s d,
      ← endOffset_dispatchParams_eq_endOffset E.toDispatchParams s d,
      withPayloadH_routing_eq E np]
  rfl

private theorem withPayloadH_rankOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH np).rankOffset s d = E.rankOffset s d := by
  unfold ExtendedDispatchParams.rankOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  refine Finset.sum_congr rfl fun s' _ => ?_
  congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq E np s' t d

private theorem withPayloadH_chRouteTokens_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chRouteTokens ch s d = E.chRouteTokens ch s d := by
  unfold ExtendedDispatchParams.chRouteTokens
  apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq E np s t d

private theorem withPayloadH_chRouteLen_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chRouteLen ch s d = E.chRouteLen ch s d :=
  congrArg List.length (withPayloadH_chRouteTokens_eq E np ch s d)

private theorem withPayloadH_chStartOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chStartOffset ch s d = E.chStartOffset ch s d := by
  unfold ExtendedDispatchParams.chStartOffset
  refine Finset.sum_congr rfl fun c' _ => withPayloadH_chRouteLen_eq E np c' s d

private theorem withPayloadH_chRouteToken_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat)
    (hk : k < (E.withPayloadH np).chRouteLen ch s d) :
    (E.withPayloadH np).chRouteToken ch s d k hk =
      E.chRouteToken ch s d k (withPayloadH_chRouteLen_eq E np ch s d ▸ hk) := by
  unfold ExtendedDispatchParams.chRouteToken
  have hEq : (E.withPayloadH np).chRouteTokens ch s d = E.chRouteTokens ch s d :=
    withPayloadH_chRouteTokens_eq E np ch s d
  have hgo : ∀ (l₁ l₂ : List (Fin E.numTokens)) (hl : l₁ = l₂) (h1 : k < l₁.length),
      l₁[k]'h1 = l₂[k]'(hl ▸ h1) := by intro l₁ l₂ hl h1; subst hl; rfl
  exact hgo _ _ hEq hk

private theorem withPayloadH_localExpertIdx_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH np).toDispatchParams.localExpertIdx s t d j =
      E.toDispatchParams.localExpertIdx s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_localExpertWeight_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH np).toDispatchParams.localExpertWeight s t d j =
      E.toDispatchParams.localExpertWeight s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertWeight
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem applyLocalExpertsExt_discharges_extRowLayoutS4 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp : DistState)
    (hEval : ∀ (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
      (h : Fin E.hidden),
      E.toDispatchParams.rows d row = some (s, t) →
        evalLocalExpertsExt E expertFn σ_disp d row h =
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) :
    let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    ExtRowLayoutS4 Ec
      (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2)
      (applyLocalExpertsExt E expertFn σ_disp) := by
  intro Ec c s d t h hLo hHi hd
  have hChEq : c = E.tokenChannel t := E.token_channel_unique t c hLo hHi
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr hChEq
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
    (E.toDispatchParams.mem_routing_dest s t d).mp hd
  have hMemCh : t ∈ E.chRouteTokens c s d := List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  have hPos : Ec.chPos c s d t.val = k := by
    have hTok : E.chRouteToken c s d k hk = t := hGet
    rw [← hTok]
    exact extDispatch_chPos_chRouteToken_eq E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel c s d k hk
  obtain ⟨hGlob, hGlobTok⟩ := E.chRouteToken_eq_global c s d k hk
  have hRow : E.toDispatchParams.rows d (E.rankOffset s d + E.chStartOffset c s d + k) = some (s, t) := by
    have hAdd : E.rankOffset s d + E.chStartOffset c s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset c s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    rw [hAdd, E.toDispatchParams.rows_at s d (E.chStartOffset c s d + k) hGlob, hGlobTok]
    exact congrArg (fun x => some (s, x)) hGet
  change (applyLocalExpertsExt E expertFn σ_disp).cell
    (extXAddr E.hidden d.val (E.rankOffset s d + E.chStartOffset c s d + Ec.chPos c s d t.val) h.val) = _
  rw [hPos, applyLocalExpertsExt_cell_x, hEval d _ s t h hRow]

private theorem k22MultiRank_preserves_extStart (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg) (Ec : ExtendedCombineParams)
    (σ₀ : DistState) (hStart : ExtStartS4 Ec σ₀)
    {sched : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f22)
    (comp22 : Complete f22) :
    ExtStartS4 Ec f22.mem := by
  have hPost := (k22MultiRank_implementsAll P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 {} dl85ClearOrdering_satisfiable σ₀).2 sched f22 run22 comp22
  have hNotWr : ∀ (p : Addr), p.region = "shared_channel_tail_idx" ∨ p.region = "warp_channel_head_idx" →
      ¬ IsK22MultiRankWrittenAddr P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe p := by
    intro p hreg ⟨s, hs⟩
    rcases hs with ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h⟩
    all_goals
      subst h
      simp [shExpertAddr, shRankAddr, numTokensPerExpertAddr, numTokensPerRankAddr, isTokenInRankAddr] at hreg
  exact ⟨fun c s d => (hPost.2.2.2.2.2 _ (hNotWr _ (Or.inl rfl))).trans (hStart.1 c s d),
         fun c s d w => (hPost.2.2.2.2.2 _ (hNotWr _ (Or.inr rfl))).trans (hStart.2 c s d w)⟩

/-- UNSIGNED (`#2600` — HEADLINE UNBROKEN MULTI-CHANNEL END-TO-END S4 STATE CHAIN, closing `DL-97`
Gaps 1 & 2a!).
Executes ONE genuine unbroken S4 state chain with ZERO free intermediate states and ZERO
undischarged Lean multi-channel notify premises (`channel_prefix_matrix` / K23 `bx >= 1` remains
unmodelled; see Residual Boundary 2) across arbitrary `numRanks`, `numChannels ≥ 1`,
`hidden ≥ 1`, `k25Chunk ≥ 1`, `ringCap ≥ k25Chunk`, `k28Chunk ≥ 1`, `numRedWarps ≥ 1`,
`k28Cap ≥ k28Chunk + (numRedWarps - 1)`, `T ≤ k27Sentinel`, and arbitrary vector expert `expertFn`:

`σ₀ --[k22MultiRankLaunch (concurrent all ranks)]--> f22.mem
    --[repairedExtK23Launch (routingOfK22State)]--> f23.mem
    --[extendedDispatchLaunch (+ PR #2775 K25SiteLowered & RecvPutWarpHistoryPaired)]--> f25.mem
    --[applyLocalExpertsExt]--> σ_exp
    --[repairedExtK27Launch (S4 loads of K25 send_head + per-channel scan)]--> f27.mem
    --[extendedCombineS4Launch (PR #2780)]--> f28.mem`. -/
theorem deepep_multichannel_state_chain_repaired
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
    (hStart0 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ₀)
    {sched22 : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22)
    (comp22 : Complete f22)
    {sched23 : Schedule} {f23 : Config ExtK23PC}
    (run23 : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched27 : Schedule} {f27 : Config ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial
        (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27)
    (comp27 : Complete f27)
    {sched28 : Schedule} {f28 : Config ExtCombinePC}
    (run28 : Run (extendedCombineS4Launch
        (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch
        (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial f27.mem)
      sched28 f28)
    (comp28 : Complete f28) :
    let Ec := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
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
    ExtAfterNotifyS4 Ec f27.mem ∧
    Safe (extendedCombineS4Launch Ec) f27.mem ∧
    ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
    ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
    (∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      ParametricS4.readNatCell (f28.mem.cell (extChannelTail c.val s.val d.val)) = E.chRouteLen c s d) ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec f28.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d
              (fun h' => E.payloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfExtS4State Ec f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  let _ := hClear
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hPost22 := hK22_all.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hNR22 : f22.mem.numRanks = E.numRanks := hPost22.1.trans hNR
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing :=
    hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_extStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 run22 comp22
  have run23' : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing repairedNotifyVariant)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing repairedNotifyVariant).initial f22.mem)
      sched23 f23 := by simpa [hReq] using run23
  have hAfter23 : AfterNotifyExtDispatchState E f23.mem :=
    repairedExtK23_discharges_extDispatch E (routingOfK22State E.toDispatchParams f22.mem) hReq f22.mem hNR22 run23 comp23
  have hPost23 := (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing f22.mem).2
    sched23 f23 run23' comp23
  have hStart23 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.1 c s d),
     fun c s d w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.2 c s d w)⟩
  have hPost25 : ExtK25DispatchPost E f23.mem f25 :=
    (extendedDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hSite := extendedDispatch_run_site_lowered E repairedExtVariant repairedRingVariant_supported f23.mem sched25 f25 run25
  have hNG25 := (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem run25).2
  have hStart25 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.1 c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.2 c s d w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_extRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.1 c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.2 c s d w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans (hPost25.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_extCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp run27 comp27
  dsimp only
  rw [hReq] at run28 ⊢
  let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  have hSafe28 := extendedCombineS4_safe Ec back f27.mem hAN27 hRL27 hST27
  have hImpl28 := extendedCombineS4_implementsAll Ec back f27.mem hAN27 hRL27 hST27
  obtain ⟨hComb, hDrain⟩ := hImpl28.2 sched28 f28 run28 comp28
  refine ⟨hPost22, rfl, hAfter23, hPost25, hSite, hAN27, hSafe28,
    hSafe28.2.1 sched28 f28 run28, hSafe28.2.2 sched28 f28 run28,
    fun c s d => (hDrain c s d).trans (extDispatch_chCount_eq_chRouteLen E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel c s d),
    fun order hCov s t h => ?_⟩
  have hEqOrder := hComb order hCov s t h
  have hEqSum : combineOfExtS4State Ec f28.mem s (t, h) =
      ∑ d ∈ E.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h :=
    hEqOrder.trans (ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) (hCov s t))
  exact ⟨hEqOrder, hEqSum, fun hDiv => hEqSum.trans (sum_rankExpertContributionExt_eq_topk_sum E hDiv expertFn s t _ h)⟩

/-- UNSIGNED (`#2600` — Symbolic existential completeness of the unbroken multi-channel S4 state
chain): for ANY symbolic `E`, valid K22/K28 geometry, `DL85CompilerBarrier`, `DL85ClearOrdering`,
and ANY `σ₀` with `σ₀.numRanks = E.numRanks ∧ ExtStartS4 Ec σ₀`, there EXIST completing, race-free,
fault-free S4 runs of `k22MultiRankLaunch → repairedExtK23Launch → extendedDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → extendedCombineS4Launch` delivering the exact
multi-hidden arbitrary-expert MoE output! -/
theorem deepep_multichannel_state_chain_completes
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
    (hStart0 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ₀) :
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config ExtCombinePC),
      let Ec := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧
      Complete f22 ∧
      ¬ DataRace (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg) f22.history ∧
      Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant)
        ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      ¬ DataRace (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant) f23.history ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (extendedDispatchLaunch E repairedExtVariant) f25.history ∧
      (∀ x ∈ f25.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered E repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f25.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial
          (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27 ∧
      Complete f27 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant) f27.history ∧
      Run (extendedCombineS4Launch Ec) ((extendedCombineS4Launch Ec).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
      ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  obtain ⟨s22, f22, r22, c22, d22⟩ :=
    k22MultiRank_completes E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 σ₀
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hPost22 := hK22_all.2.2.2.2.2.2 s22 f22 r22 c22
  have hNR22 : f22.mem.numRanks = E.numRanks := hPost22.1.trans hNR
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing :=
    hPost22.2.2.2.2.1
  obtain ⟨s23, f23, r23, c23, d23⟩ :=
    repairedExtK23_completes E.numRanks E.numChannels E.numTokens (routingOfK22State E.toDispatchParams f22.mem) f22.mem
  have hAfter23 : AfterNotifyExtDispatchState E f23.mem :=
    repairedExtK23_discharges_extDispatch E (routingOfK22State E.toDispatchParams f22.mem) hReq f22.mem hNR22 r23 c23
  obtain ⟨s25, f25, r25, c25, d25⟩ := extendedDispatch_completes E f23.mem hAfter23
  obtain ⟨s27, f27, r27, c27, d27⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E expertFn f25.mem)
  -- Discharge K28 start predicates to invoke `extendedCombineS4_completes`
  have hStart22 := k22MultiRank_preserves_extStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 _ σ₀ hStart0 r22 c22
  have hPost23 := (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens E.toDispatchParams.routing f22.mem).2
    s23 f23 (by simpa [hReq] using r23) c23
  have hStart23 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.1 c s d),
     fun c s d w => (hPost23.2.2.2 _ (by simp [IsExtK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.2 c s d w)⟩
  have hPost25 := (extendedDispatch_implementsAll E f23.mem hAfter23).2 s25 f25 r25 c25
  have hNG25 := (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem r25).2
  have hStart25 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.1 c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.2 c s d w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_extRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.1 c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.2 c s d w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [chSendHeadAddr])).trans (hPost25.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_discharges_extCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hSH_exp hRL_exp hStart_exp r27 c27
  obtain ⟨s28, f28, r28, c28, d28⟩ :=
    extendedCombineS4_completes (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) back f27.mem hAN27 hRL27 hST27
  have r28' : Run (extendedCombineS4Launch (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial f27.mem) s28 f28 := by
    simpa [hReq] using r28
  have hFull := deepep_multichannel_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel expertFn threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 r22 c22 r23 c23 r25 c25 r27 c27 r28' c28
  rcases hFull with ⟨-, -, -, -, ⟨baseOff, hSite, hPaired⟩, -, -, hDrf28, hNF28, -, hOut⟩
  let ord : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s' t' => ReduceOrder.ofList ((routingOfK22State E.toDispatchParams f22.mem).dest s' t').toList
  have hOrder : ∀ s t, (ord s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t) := by
    intro s t; constructor
    · simp only [ord, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _
    · intro d; simp only [ord, ReduceOrder.leaves_ofList]; exact Finset.mem_toList
  refine ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, d23, r25, c25, d25, hSite, hPaired, r27, c27, d27, r28', c28, hDrf28, hNF28,
    fun s t h => ⟨(hOut ord hOrder s t h).2.1, (hOut ord hOrder s t h).2.2⟩⟩

/-- UNSIGNED (`#2600` — HEADLINE TWO-ITERATION UNBROKEN MULTI-CHANNEL CACHED S4 STATE CHAIN,
closing `DL-97` Gaps 1, 2a, AND 3!).
Proves cached metadata (`rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`) survives ALL
THE WAY across a complete Iteration 1 (`k22MultiRankLaunch → repairedExtK23Launch →
extendedDispatchLaunch → applyLocalExpertsExt → repairedExtK27Launch → extendedCombineS4Launch`)
and feeds directly from Iteration 1's final S4 state `f28.mem` into a complete Iteration 2:

`f28.mem --[repairedExtK24Launch]--> f24.mem
         --[extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) (+ PR #2775 K26SiteLowered & RecvPutWarpHistoryPaired)]--> f26.mem
         --[applyLocalExpertsExt (E.withPayloadH newPayloadH) expertFn2]--> σ_exp2
         --[repairedExtK27Launch]--> f27_2.mem
         --[resetK28SharedMem (CTA shared allocation DC:230–237)]-->
         --[extendedCombineS4Launch]--> f28_2.mem`! -/
theorem deepep_multichannel_cached_state_chain_repaired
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
    (hStart0 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ₀)
    -- Iteration 1: K22 (concurrent) → ExtK23 → ExtK25 → E₁ → ExtK27 → ExtK28
    {sched22 : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22)
    (comp22 : Complete f22)
    {sched23 : Schedule} {f23 : Config ExtK23PC}
    (run23 : Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant)
      ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
        (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant).initial f22.mem)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched27 : Schedule} {f27 : Config ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial
        (applyLocalExpertsExt E expertFn1 f25.mem)) sched27 f27)
    (comp27 : Complete f27)
    {sched28 : Schedule} {f28 : Config ExtCombinePC}
    (run28 : Run (extendedCombineS4Launch
        (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch
        (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial f27.mem)
      sched28 f28)
    (comp28 : Complete f28)
    -- Iteration 2 (directly from `f28.mem`!): ExtK24 → ExtK26 → E₂ → ExtK27 → resetK28SharedMem → ExtK28
    {sched24 : Schedule} {f24 : Config ExtK24PC}
    (run24 : Run (repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant)
      ((repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant).initial f28.mem)
      sched24 f24)
    (comp24 : Complete f24)
    {sched26 : Schedule} {f26 : Config ExtPC}
    (run26 : Run (extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant)
      ((extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant).initial f24.mem)
      sched26 f26)
    (comp26 : Complete f26)
    {sched27_2 : Schedule} {f27_2 : Config ExtK27PC}
    (run27_2 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial
        (applyLocalExpertsExt (E.withPayloadH newPayloadH) expertFn2 f26.mem)) sched27_2 f27_2)
    (comp27_2 : Complete f27_2)
    {sched28_2 : Schedule} {f28_2 : Config ExtCombinePC}
    (run28_2 : Run (extendedCombineS4Launch
        (extCombineParamsOfDispatch (E.withPayloadH newPayloadH)
          (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch
        (extCombineParamsOfDispatch (E.withPayloadH newPayloadH)
          (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial
        (resetK28SharedMem f27_2.mem))
      sched28_2 f28_2)
    (comp28_2 : Complete f28_2) :
    let E' := E.withPayloadH newPayloadH
    let Ec2 := extCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    AfterNotifyExtCachedDispatchState E' f24.mem ∧
    ExtK26CachedDispatchPost E' f24.mem f26 ∧
    (∃ baseOff2 : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f26.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered E' repairedExtVariant ch s d (baseOff2 ch s d) site e) ∧
      RecvPutWarpHistoryPaired E' baseOff2 f26.history) ∧
    Safe (extendedCombineS4Launch Ec2) (resetK28SharedMem f27_2.mem) ∧
    ¬ DataRace (extendedCombineS4Launch Ec2) f28_2.history ∧
    ¬ Fault (extendedCombineS4Launch Ec2) f28_2 ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec2 f28_2.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d
              (fun h' => newPayloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfExtS4State Ec2 f28_2.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec2 f28_2.mem s (t, h) =
            topkExpertEvalExt E' expertFn2 s t (fun h' => newPayloadH s t h') h)) := by
  let _ := hClear
  have hIter1 := deepep_multichannel_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 run22 comp22 run23 comp23 run25 comp25 run27 comp27 run28 comp28
  obtain ⟨-, hReq, hAfter23, hPost25, -, -, -, -, -, -, -⟩ := hIter1
  -- Track `numRanks` and cached metadata (`rankPrefixAddr`, `recvTopkIdxAddr`, `recvTopkWeightAddr`)
  -- from `f25.mem` → `applyLocalExpertsExt` → `f27.mem` → `f28.mem`!
  have hNR25 : f25.mem.numRanks = E.numRanks :=
    (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem run25).1.trans hAfter23.numRanksEq
  have hPost27 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E expertFn1 f25.mem)).2 sched27 f27 run27 comp27
  have hNR27 : f27.mem.numRanks = E.numRanks := hPost27.1.trans hNR25
  have hFr28 := extendedCombineS4_preserves_numRanks_and_frame _ f27.mem run28
  have hNR28 : f28.mem.numRanks = E.numRanks := hFr28.1.trans hNR27
  have hKeepMeta : ∀ p : Addr,
      p.region.name ≠ "x" → ¬ IsExtK27WrittenRegion p.region → ¬ IsExtK28WrittenRegion p.region →
      f28.mem.cell p = f25.mem.cell p := by
    intro p hnx h27 h28
    exact (hFr28.2 p h28).trans ((hPost27.2.2.2 p h27).trans (applyLocalExpertsExt_cell_ne_x E expertFn1 f25.mem p hnx))
  let E' := E.withPayloadH newPayloadH
  have hAfter24 : AfterNotifyExtCachedDispatchState E' f24.mem :=
    repairedExtK24_discharges_extCachedDispatch E' f28.mem hNR28
      (fun s d => by
        rw [withPayloadH_endOffset_eq E newPayloadH s d]
        exact (hKeepMeta _ (by simp [rankPrefixAddr]) (by simp [IsExtK27WrittenRegion, rankPrefixAddr])
          (by simp [IsExtK28WrittenRegion, rankPrefixAddr])).trans (hPost25.2.2.2.2.2.2.1 s d).2)
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq, withPayloadH_chStartOffset_eq, withPayloadH_chRouteToken_eq,
          withPayloadH_localExpertIdx_eq]
        exact (hKeepMeta _ (by simp [recvTopkIdxAddr]) (by simp [IsExtK27WrittenRegion, recvTopkIdxAddr])
          (by simp [IsExtK28WrittenRegion, recvTopkIdxAddr])).trans
          (hPost25.2.2.1 ch s d k (withPayloadH_chRouteLen_eq E newPayloadH ch s d ▸ hk) j))
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq, withPayloadH_chStartOffset_eq, withPayloadH_chRouteToken_eq,
          withPayloadH_localExpertWeight_eq]
        exact (hKeepMeta _ (by simp [recvTopkWeightAddr]) (by simp [IsExtK27WrittenRegion, recvTopkWeightAddr])
          (by simp [IsExtK28WrittenRegion, recvTopkWeightAddr])).trans
          (hPost25.2.2.2.1 ch s d k (withPayloadH_chRouteLen_eq E newPayloadH ch s d ▸ hk) j))
      run24 comp24
  have hPost26 : ExtK26CachedDispatchPost E' f24.mem f26 :=
    (extendedCachedDispatch_implementsAll E' f24.mem hAfter24).2 sched26 f26 run26 comp26
  have hSite2 := extendedCachedDispatch_run_site_lowered E' repairedExtVariant repairedRingVariant_supported f24.mem sched26 f26 run26
  let back2 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_extRowLayoutS4 E' expertFn2 k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK26 E' expertFn2 f24.mem hPost26 d row s t hRow h)
  have hSH_exp2 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn2 f26.mem _ (by simp [chSendHeadAddr])).trans (hPost26.2.2.2.2.2.1 s d t)
  have hPost27_2 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E' expertFn2 f26.mem)).2 sched27_2 f27_2 run27_2 comp27_2
  let Ec2_eq := extCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  have hAN27_2 : ExtAfterNotifyS4 Ec2_eq (resetK28SharedMem f27_2.mem) := by
    refine ⟨fun c s d => (resetK28SharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).1,
      fun c s d => (resetK28SharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).2,
      fun c s t d hLo hHi => ?_⟩
    change f27_2.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = _
    rw [hPost27_2.2.2.1 s t d]
    congr 1
    refine extK27PureScan_correct Ec2_eq s d
      (fun t' d' => ParametricS4.readIntCell ((applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t' d')))
      ?_ c t hLo hHi
    intro t'; dsimp only
    rw [hSH_exp2 s d t']
    simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
      extDispatch_sendHeadVal_matches_chPos E' k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel s d t'
  have hRL27_2 : ExtRowLayoutS4 Ec2_eq back2 (resetK28SharedMem f27_2.mem) :=
    fun c s d t h hLo hHi hd =>
      (resetK28SharedMem_cell_global _ _ _ _).trans
        ((hPost27_2.2.2.2 _ (by simp [IsExtK27WrittenRegion])).trans (hRL_exp2 c s d t h hLo hHi hd))
  have hST27_2 : ExtStartS4 Ec2_eq (resetK28SharedMem f27_2.mem) :=
    resetK28SharedMem_extStart Ec2_eq f27_2.mem
  have hReq' : routingOfK22State E.toDispatchParams f22.mem = E'.toDispatchParams.routing :=
    hReq.trans (withPayloadH_routing_eq E newPayloadH).symm
  dsimp only
  rw [hReq'] at run28_2 ⊢
  have hSafe28_2 := extendedCombineS4_safe Ec2_eq back2 (resetK28SharedMem f27_2.mem) hAN27_2 hRL27_2 hST27_2
  have hImpl28_2 := extendedCombineS4_implementsAll Ec2_eq back2 (resetK28SharedMem f27_2.mem) hAN27_2 hRL27_2 hST27_2
  obtain ⟨hComb2, -⟩ := hImpl28_2.2 sched28_2 f28_2 run28_2 comp28_2
  refine ⟨hAfter24, hPost26, hSite2, hSafe28_2,
    hSafe28_2.2.1 sched28_2 f28_2 run28_2, hSafe28_2.2.2 sched28_2 f28_2 run28_2,
    fun order hCov s t h => ?_⟩
  have hEqOrder := hComb2 order hCov s t h
  have hEqSum : combineOfExtS4State Ec2_eq f28_2.mem s (t, h) =
      ∑ d ∈ E'.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h :=
    hEqOrder.trans (ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h) (hCov s t))
  exact ⟨hEqOrder, hEqSum, fun hDiv => hEqSum.trans (sum_rankExpertContributionExt_eq_topk_sum E' hDiv expertFn2 s t _ h)⟩

/-- UNSIGNED (`#2600` — Symbolic existential completeness of the full TWO-ITERATION unbroken
multi-channel S4 state chain): Iteration 1 (`K22 → ExtK23 → ExtK25 → E₁ → ExtK27 → ExtK28`)
followed directly from `f28.mem` by Iteration 2 (`ExtK24 → ExtK26 → E₂ → ExtK27 →
resetK28SharedMem → ExtK28`), every stage completing, race-free, and delivering exact outputs! -/
theorem deepep_multichannel_cached_state_chain_completes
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
    (hStart0 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ₀) :
    let E' := E.withPayloadH newPayloadH
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config ExtCombinePC)
      (sched24 : Schedule) (f24 : Config ExtK24PC)
      (sched26 : Schedule) (f26 : Config ExtPC)
      (baseOff2 : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat)
      (sched27_2 : Schedule) (f27_2 : Config ExtK27PC)
      (sched28_2 : Schedule) (f28_2 : Config ExtCombinePC),
      let Ec1 := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      let Ec2 := extCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧
      Complete f22 ∧
      Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant)
        ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial
          (applyLocalExpertsExt E expertFn1 f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (extendedCombineS4Launch Ec1) ((extendedCombineS4Launch Ec1).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      Run (repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant)
        ((repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant).initial f28.mem)
        sched24 f24 ∧ Complete f24 ∧
      ¬ DataRace (repairedExtK24Launch E.numRanks E.numChannels repairedNotifyVariant) f24.history ∧
      Run (extendedCachedDispatchLaunch E' repairedExtVariant)
        ((extendedCachedDispatchLaunch E' repairedExtVariant).initial f24.mem) sched26 f26 ∧
      Complete f26 ∧
      ¬ DataRace (extendedCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      (∀ x ∈ f26.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered E' repairedExtVariant ch s d (baseOff2 ch s d) site e) ∧
      RecvPutWarpHistoryPaired E' baseOff2 f26.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant).initial
          (applyLocalExpertsExt E' expertFn2 f26.mem)) sched27_2 f27_2 ∧ Complete f27_2 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens repairedK27Variant) f27_2.history ∧
      Run (extendedCombineS4Launch Ec2)
        ((extendedCombineS4Launch Ec2).initial (resetK28SharedMem f27_2.mem)) sched28_2 f28_2 ∧
      Complete f28_2 ∧
      ¬ DataRace (extendedCombineS4Launch Ec2) f28_2.history ∧
      ¬ Fault (extendedCombineS4Launch Ec2) f28_2 ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec1 f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn1 s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec1 f28.mem s (t, h) =
            topkExpertEvalExt E expertFn1 s t (fun h' => E.payloadH s t h') h)) ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec2 f28_2.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E' expertFn2 s t d (fun h' => newPayloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec2 f28_2.mem s (t, h) =
            topkExpertEvalExt E' expertFn2 s t (fun h' => newPayloadH s t h') h)) := by
  let E' := E.withPayloadH newPayloadH
  obtain ⟨s22, f22, s23, f23, s25, f25, _, s27, f27, s28, f28,
    r22, c22, -, r23, c23, -, r25, c25, -, -, -, r27, c27, -, r28, c28, -, -, hOut1⟩ :=
    deepep_multichannel_state_chain_completes E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
      cfg hDL85 clearCfg hClear σ₀ hNR hStart0
  have hIter1 := deepep_multichannel_state_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel expertFn1 threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0 r22 c22 r23 c23 r25 c25 r27 c27 r28 c28
  obtain ⟨-, hReq, hAfter23, hPost25, -, -, -, -, -, -, -⟩ := hIter1
  obtain ⟨s24, f24, r24, c24, d24⟩ := repairedExtK24_completes E.numRanks E.numChannels f28.mem
  have hNR25 : f25.mem.numRanks = E.numRanks :=
    (extendedDispatch_preserves_numRanks_and_nonGlobal E repairedExtVariant repairedRingVariant_supported f23.mem r25).1.trans hAfter23.numRanksEq
  have hPost27 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E expertFn1 f25.mem)).2 s27 f27 r27 c27
  have hFr28 := extendedCombineS4_preserves_numRanks_and_frame _ f27.mem r28
  have hNR28 : f28.mem.numRanks = E.numRanks := hFr28.1.trans (hPost27.1.trans hNR25)
  have hKeepMeta : ∀ p : Addr,
      p.region.name ≠ "x" → ¬ IsExtK27WrittenRegion p.region → ¬ IsExtK28WrittenRegion p.region →
      f28.mem.cell p = f25.mem.cell p :=
    fun p hnx h27 h28 =>
      (hFr28.2 p h28).trans ((hPost27.2.2.2 p h27).trans (applyLocalExpertsExt_cell_ne_x E expertFn1 f25.mem p hnx))
  have hAfter24 : AfterNotifyExtCachedDispatchState E' f24.mem :=
    repairedExtK24_discharges_extCachedDispatch E' f28.mem hNR28
      (fun s d => by
        rw [withPayloadH_endOffset_eq E newPayloadH s d]
        exact (hKeepMeta _ (by simp [rankPrefixAddr]) (by simp [IsExtK27WrittenRegion, rankPrefixAddr])
          (by simp [IsExtK28WrittenRegion, rankPrefixAddr])).trans (hPost25.2.2.2.2.2.2.1 s d).2)
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq, withPayloadH_chStartOffset_eq, withPayloadH_chRouteToken_eq,
          withPayloadH_localExpertIdx_eq]
        exact (hKeepMeta _ (by simp [recvTopkIdxAddr]) (by simp [IsExtK27WrittenRegion, recvTopkIdxAddr])
          (by simp [IsExtK28WrittenRegion, recvTopkIdxAddr])).trans
          (hPost25.2.2.1 ch s d k (withPayloadH_chRouteLen_eq E newPayloadH ch s d ▸ hk) j))
      (fun ch s d k hk j => by
        rw [withPayloadH_rankOffset_eq, withPayloadH_chStartOffset_eq, withPayloadH_chRouteToken_eq,
          withPayloadH_localExpertWeight_eq]
        exact (hKeepMeta _ (by simp [recvTopkWeightAddr]) (by simp [IsExtK27WrittenRegion, recvTopkWeightAddr])
          (by simp [IsExtK28WrittenRegion, recvTopkWeightAddr])).trans
          (hPost25.2.2.2.1 ch s d k (withPayloadH_chRouteLen_eq E newPayloadH ch s d ▸ hk) j))
      r24 c24
  obtain ⟨s26, f26, r26, c26, d26⟩ := extendedCachedDispatch_completes E' f24.mem hAfter24
  obtain ⟨s27_2, f27_2, r27_2, c27_2, d27_2⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E' expertFn2 f26.mem)
  have hPost26 := (extendedCachedDispatch_implementsAll E' f24.mem hAfter24).2 s26 f26 r26 c26
  let back2 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn2 s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_extRowLayoutS4 E' expertFn2 k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK26 E' expertFn2 f24.mem hPost26 d row s t hRow h)
  have hSH_exp2 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn2 f26.mem _ (by simp [chSendHeadAddr])).trans (hPost26.2.2.2.2.2.1 s d t)
  have hPost27_2 := (repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens
    (applyLocalExpertsExt E' expertFn2 f26.mem)).2 s27_2 f27_2 r27_2 c27_2
  let Ec2_eq := extCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  have hAN27_2 : ExtAfterNotifyS4 Ec2_eq (resetK28SharedMem f27_2.mem) := by
    refine ⟨fun c s d => (resetK28SharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).1,
      fun c s d => (resetK28SharedMem_cell_global _ _ _ _).trans (hPost27_2.2.1 c s d).2,
      fun c s t d hLo hHi => ?_⟩
    change f27_2.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = _
    rw [hPost27_2.2.2.1 s t d]
    congr 1
    refine extK27PureScan_correct Ec2_eq s d
      (fun t' d' => ParametricS4.readIntCell ((applyLocalExpertsExt E' expertFn2 f26.mem).cell (chSendHeadAddr s.val t' d')))
      ?_ c t hLo hHi
    intro t'; dsimp only
    rw [hSH_exp2 s d t']
    simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
      extDispatch_sendHeadVal_matches_chPos E' k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel s d t'
  have hRL27_2 : ExtRowLayoutS4 Ec2_eq back2 (resetK28SharedMem f27_2.mem) :=
    fun c s d t h hLo hHi hd =>
      (resetK28SharedMem_cell_global _ _ _ _).trans
        ((hPost27_2.2.2.2 _ (by simp [IsExtK27WrittenRegion])).trans (hRL_exp2 c s d t h hLo hHi hd))
  obtain ⟨s28_2, f28_2, r28_2, c28_2, -⟩ :=
    extendedCombineS4_completes Ec2_eq back2 (resetK28SharedMem f27_2.mem)
      hAN27_2 hRL27_2 (resetK28SharedMem_extStart Ec2_eq f27_2.mem)
  have hReq' : routingOfK22State E.toDispatchParams f22.mem = E'.toDispatchParams.routing :=
    hReq.trans (withPayloadH_routing_eq E newPayloadH).symm
  have r28_2' : Run (extendedCombineS4Launch (extCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch (extCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial (resetK28SharedMem f27_2.mem))
      s28_2 f28_2 := by
    simpa [hReq'] using r28_2
  have hIter2 := deepep_multichannel_cached_state_chain_repaired E newPayloadH
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel expertFn1 expertFn2
    threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ hNR hStart0
    r22 c22 r23 c23 r25 c25 r27 c27 r28 c28 r24 c24 r26 c26 r27_2 c27_2 r28_2' c28_2
  rcases hIter2 with ⟨-, -, ⟨baseOff2, hSite2, hPaired2⟩, -, hDrf28_2, hNF28_2, hOut2⟩
  let ord : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s' t' => ReduceOrder.ofList ((routingOfK22State E.toDispatchParams f22.mem).dest s' t').toList
  have hOrder : ∀ s t, (ord s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t) := by
    intro s t; constructor
    · simp only [ord, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _
    · intro d; simp only [ord, ReduceOrder.leaves_ofList]; exact Finset.mem_toList
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, baseOff2, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, hSite2, hPaired2, r27_2, c27_2, d27_2, r28_2', c28_2, hDrf28_2, hNF28_2,
    hOut1, fun s t h => ⟨(hOut2 ord hOrder s t h).2.1, (hOut2 ord hOrder s t h).2.2⟩⟩

private theorem corrupted_isTokenInRank_changes_endOffset
    (P : DispatchParams) (σ_k22 : DistState)
    (hGood : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      σ_k22.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d))
    (s₀ : Fin P.numRanks) (t₀ : Fin P.numTokens) (d₀ : Fin P.numRanks) :
    let σ_bad := σ_k22.putCell (isTokenInRankAddr s₀.val t₀.val d₀.val)
      (.of .bool (!(P.tokenToRank s₀ t₀ d₀)))
    routingOfK22State P σ_bad ≠ P.routing ∧
    endOffset (routingOfK22State P σ_bad) s₀ d₀ ≠ P.endOffset s₀ d₀ := by
  intro σ_bad
  have hCellAt : σ_bad.cell (isTokenInRankAddr s₀.val t₀.val d₀.val) =
      .of .bool (!(P.tokenToRank s₀ t₀ d₀)) := by
    simp [σ_bad, DistState.cell_putCell]
  have hCellOther : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      (s ≠ s₀ ∨ t ≠ t₀ ∨ d ≠ d₀) →
      σ_bad.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d) := by
    intro s t d hne
    have hAddrNe : isTokenInRankAddr s.val t.val d.val ≠ isTokenInRankAddr s₀.val t₀.val d₀.val := by
      intro hEq
      simp only [isTokenInRankAddr, Addr.mk.injEq, Space.global.injEq, true_and, Nat.pair_eq_pair] at hEq
      rcases hne with hs | ht | hd
      · exact hs (Fin.ext hEq.1)
      · exact ht (Fin.ext hEq.2.1)
      · exact hd (Fin.ext hEq.2.2)
    rw [DistState.cell_putCell_ne _ hAddrNe, hGood s t d]
  have hMemDest : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      d ∈ P.routing.dest s t ↔ P.tokenToRank s t d = Bool.true :=
    fun s t d => P.mem_routing_dest s t d
  have hNeRouting : routingOfK22State P σ_bad ≠ P.routing := by
    intro hEq
    have hMemEq : d₀ ∈ (routingOfK22State P σ_bad).dest s₀ t₀ ↔ d₀ ∈ P.routing.dest s₀ t₀ :=
      iff_of_eq (congrArg (fun R : MoERouting P.numRanks P.numTokens => d₀ ∈ R.dest s₀ t₀) hEq)
    have hRhs : (d₀ ∈ P.routing.dest s₀ t₀) ↔ (P.tokenToRank s₀ t₀ d₀ = Bool.true) := hMemDest s₀ t₀ d₀
    have hLhs : (d₀ ∈ (routingOfK22State P σ_bad).dest s₀ t₀) ↔ (!(P.tokenToRank s₀ t₀ d₀) = Bool.true) := by
      simp [routingOfK22State, hCellAt]
    have hIff := hLhs.symm.trans (hMemEq.trans hRhs)
    cases hb : P.tokenToRank s₀ t₀ d₀ <;> simp [hb] at hIff
  refine ⟨hNeRouting, fun hNatEq => ?_⟩
  rw [← endOffset_dispatchParams_eq_endOffset P s₀ d₀] at hNatEq
  have hCountOther : ∀ s : Fin P.numRanks, s ≠ s₀ →
      count (routingOfK22State P σ_bad) s d₀ = count P.routing s d₀ := by
    intro s hs
    unfold count VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.pos
    congr 1; ext t
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, routingOfK22State,
      hCellOther s t d₀ (Or.inl hs), readBoolCell_of_bool, hMemDest]
  have hSplitEnd : ∀ (R : MoERouting P.numRanks P.numTokens),
      endOffset R s₀ d₀ = prefixSum R s₀.val d₀ + count R s₀ d₀ :=
    fun R => (endOffset_eq_prefixSum_succ R s₀ d₀).trans (prefixSum_succ R s₀.val s₀.isLt d₀)
  have hPrefixEq : prefixSum (routingOfK22State P σ_bad) s₀.val d₀ = prefixSum P.routing s₀.val d₀ := by
    unfold prefixSum
    refine Finset.sum_congr rfl fun s hs => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hs
    exact hCountOther s (fun hEq => by subst hEq; omega)
  have hCountS0Eq : count (routingOfK22State P σ_bad) s₀ d₀ = count P.routing s₀ d₀ := by
    rw [hSplitEnd (routingOfK22State P σ_bad), hSplitEnd P.routing, hPrefixEq] at hNatEq; omega
  let S_bad : Finset (Fin P.numTokens) :=
    Finset.univ.filter fun t => t.val < P.numTokens ∧ d₀ ∈ (routingOfK22State P σ_bad).dest s₀ t
  let S_good : Finset (Fin P.numTokens) :=
    Finset.univ.filter fun t => t.val < P.numTokens ∧ d₀ ∈ P.routing.dest s₀ t
  have hCardEq : S_bad.card = S_good.card := hCountS0Eq
  have hMemBad : ∀ t : Fin P.numTokens, t ∈ S_bad ↔
      readBoolCell (σ_bad.cell (isTokenInRankAddr s₀.val t.val d₀.val)) = Bool.true := fun t => by
    simp [S_bad, routingOfK22State]
  have hMemGood : ∀ t : Fin P.numTokens, t ∈ S_good ↔ P.tokenToRank s₀ t d₀ = Bool.true := fun t => by
    simp only [S_good, Finset.mem_filter, Finset.mem_univ, true_and, t.isLt]; exact hMemDest s₀ t d₀
  by_cases hb : P.tokenToRank s₀ t₀ d₀ = Bool.true
  · have hEqInsert : S_good = insert t₀ S_bad := by
      ext t; rw [Finset.mem_insert, hMemGood t, hMemBad t]
      by_cases ht : t = t₀
      · subst ht; rw [hCellAt, readBoolCell_of_bool, hb]; simp
      · rw [hCellOther s₀ t d₀ (Or.inr (Or.inl ht)), readBoolCell_of_bool]; simp [ht]
    have hNotMem : t₀ ∉ S_bad := by rw [hMemBad t₀, hCellAt, readBoolCell_of_bool, hb]; decide
    rw [hEqInsert, Finset.card_insert_of_notMem hNotMem] at hCardEq; omega
  · have hbf : P.tokenToRank s₀ t₀ d₀ = Bool.false := Bool.eq_false_iff.mpr hb
    have hEqInsert : S_bad = insert t₀ S_good := by
      ext t; rw [Finset.mem_insert, hMemBad t, hMemGood t]
      by_cases ht : t = t₀
      · subst ht; rw [hCellAt, readBoolCell_of_bool, hbf]; simp
      · rw [hCellOther s₀ t d₀ (Or.inr (Or.inl ht)), readBoolCell_of_bool]; simp [ht]
    have hNotMem : t₀ ∉ S_good := by rw [hMemGood t₀, hbf]; decide
    rw [hEqInsert, Finset.card_insert_of_notMem hNotMem] at hCardEq; omega

/-- UNSIGNED. **Negative Control 5 (Corrupted K22 `is_token_in_rank` breaks Multi-Channel K23 → K25
Bridge):** flipping a single `is_token_in_rank[t₀, d₀]` cell on rank `s₀` after concurrent
`k22MultiRankLaunch` changes `routingOfK22State E.toDispatchParams σ_bad ≠ E.toDispatchParams.routing`
AND causes EVERY complete run of `repairedExtK23Launch` to FAIL `AfterNotifyExtDispatchState E f23.mem`! -/
theorem neg_k22MultiRank_corruptedIsTokenInRank_breaks_extK23_bridge
    (E : ExtendedDispatchParams) (σ_k22 : DistState)
    (_hnum : σ_k22.numRanks = E.numRanks)
    (hGood : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ_k22.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))
    (s₀ : Fin E.numRanks) (t₀ : Fin E.numTokens) (d₀ : Fin E.numRanks) :
    let σ_bad := σ_k22.putCell (isTokenInRankAddr s₀.val t₀.val d₀.val)
      (.of .bool (!(E.toDispatchParams.tokenToRank s₀ t₀ d₀)))
    routingOfK22State E.toDispatchParams σ_bad ≠ E.toDispatchParams.routing ∧
    (∀ sched23 f23,
      Run (repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams σ_bad) repairedNotifyVariant)
        ((repairedExtK23Launch E.numRanks E.numChannels E.numTokens
          (routingOfK22State E.toDispatchParams σ_bad) repairedNotifyVariant).initial σ_bad)
        sched23 f23 →
      Complete f23 →
      ¬ AfterNotifyExtDispatchState E f23.mem) := by
  intro σ_bad
  have ⟨hNeRouting, hNeEnd⟩ :=
    corrupted_isTokenInRank_changes_endOffset E.toDispatchParams σ_k22 hGood s₀ t₀ d₀
  refine ⟨hNeRouting, fun sched23 f23 run23 comp23 hAfter => ?_⟩
  have hK23 := (repairedExtK23_implementsAll E.numRanks E.numChannels E.numTokens
    (routingOfK22State E.toDispatchParams σ_bad) σ_bad).2 sched23 f23 run23 comp23
  have hCellEq := (hK23.2.2.1 s₀ d₀).symm.trans (hAfter.ringInit.rankPrefix s₀ d₀)
  exact hNeEnd (Option.some.inj (by simpa [MemCell.readAs_of_same] using congrArg (fun c => c.readAs .nat) hCellEq))

end UnbrokenMultiChannelChains

/-! ## 4. Zero-Binder Concrete Non-Vacuity Witnesses -/

section ConcreteWitnesses

private theorem sum_fin2_mc {n : Nat} (hn : n = 2) (f : Fin n → ℝ) :
    (∑ j : Fin n, f j) = f ⟨0, by omega⟩ + f ⟨1, by omega⟩ := by
  subst hn
  have h : (Finset.univ : Finset (Fin 2)) = {⟨0, by decide⟩, ⟨1, by decide⟩} := by
    ext ⟨i, hi⟩; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff, Fin.ext_iff]; omega
  rw [h, Finset.sum_pair (by decide)]

private theorem mc_lt_3_6 : 3 < 6 := by decide
private theorem mc_lt_1_3 : 1 < 3 := by decide
private theorem mc_lt_2_3 : 2 < 3 := by decide
private theorem mc_lt_2_4 : 2 < 4 := by decide
private theorem mc_lt_3_4 : 3 < 4 := by decide

/-- Second-iteration payload for the two-iteration cached multi-channel concrete witness
(`payloadH + 10`). -/
noncomputable def witnessCachedPayload2H : Fin 2 → Fin 6 → Fin 2 → ℝ :=
  fun s t h => concreteExtWitnessParams.payloadH s t h + 10

/-- UNSIGNED. **Zero-binder concrete witness 1 (Full Unbroken TWO-ITERATION Multi-Channel S4 State
Chain):**
executes BOTH Iteration 1 (`k22MultiRankLaunch` → `repairedExtK23Launch` → `extendedDispatchLaunch`
→ `applyLocalExpertsExt` → `repairedExtK27Launch` → `extendedCombineS4Launch`) AND Iteration 2
directly from `f28.mem` (`repairedExtK24Launch` → `extendedCachedDispatchLaunch` (+ PR `#2775`
`K26SiteLowered` & `RecvPutWarpHistoryPaired`) → `applyLocalExpertsExt` → `repairedExtK27Launch` →
`resetK28SharedMem` → `extendedCombineS4Launch`) at `numRanks = 2, numChannels = 2, hidden = 2,
k25Chunk = 2, ringCap = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3` starting from garbage `999`
`send_head` (`mkGarbageSendHeadState 2`) with cross-coordinate `witnessVecExpert2H 4`, verifying
exact outputs across BOTH channels, BOTH hidden coordinates, and BOTH iterations! -/
theorem deepep_multichannel_state_chain_concrete_witness :
    let E := concreteExtWitnessParams
    let E' := E.withPayloadH witnessCachedPayload2H
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config ExtCombinePC)
      (sched24 : Schedule) (f24 : Config ExtK24PC)
      (sched26 : Schedule) (f26 : Config ExtPC)
      (baseOff2 : Fin 2 → Fin 2 → Fin 2 → Nat)
      (sched27_2 : Schedule) (f27_2 : Config ExtK27PC)
      (sched28_2 : Schedule) (f28_2 : Config ExtCombinePC),
      let Ec1 := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      let Ec2 := extCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
          (mkGarbageSendHeadState 2)) sched22 f22 ∧ Complete f22 ∧
      Run (repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant)
        ((repairedExtK23Launch 2 2 6 (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedExtK27Launch 2 2 6 repairedK27Variant)
        ((repairedExtK27Launch 2 2 6 repairedK27Variant).initial
          (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (extendedCombineS4Launch Ec1) ((extendedCombineS4Launch Ec1).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      Run (repairedExtK24Launch 2 2 repairedNotifyVariant)
        ((repairedExtK24Launch 2 2 repairedNotifyVariant).initial f28.mem) sched24 f24 ∧ Complete f24 ∧
      ¬ DataRace (repairedExtK24Launch 2 2 repairedNotifyVariant) f24.history ∧
      Run (extendedCachedDispatchLaunch E' repairedExtVariant)
        ((extendedCachedDispatchLaunch E' repairedExtVariant).initial f24.mem) sched26 f26 ∧ Complete f26 ∧
      ¬ DataRace (extendedCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      RecvPutWarpHistoryPaired E' baseOff2 f26.history ∧
      Run (repairedExtK27Launch 2 2 6 repairedK27Variant)
        ((repairedExtK27Launch 2 2 6 repairedK27Variant).initial
          (applyLocalExpertsExt E' (witnessVecExpert2H 4) f26.mem)) sched27_2 f27_2 ∧ Complete f27_2 ∧
      Run (extendedCombineS4Launch Ec2)
        ((extendedCombineS4Launch Ec2).initial (resetK28SharedMem f27_2.mem)) sched28_2 f28_2 ∧
      Complete f28_2 ∧
      ¬ DataRace (extendedCombineS4Launch Ec2) f28_2.history ∧
      ¬ Fault (extendedCombineS4Launch Ec2) f28_2 ∧
      -- Iteration 1 outputs: ch 0 tok 0 -> (5, 7); ch 1 tok 3 -> (343/2, 175)
      combineOfExtS4State Ec1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 5 ∧
      combineOfExtS4State Ec1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 7 ∧
      combineOfExtS4State Ec1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mc_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (343 : ℝ) / 2 ∧
      combineOfExtS4State Ec1 f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mc_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 175 ∧
      -- Iteration 2 (cached!) outputs: ch 0 tok 0 -> (45, 47); ch 1 tok 3 -> (453/2, 230)
      combineOfExtS4State Ec2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 45 ∧
      combineOfExtS4State Ec2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 47 ∧
      combineOfExtS4State Ec2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mc_lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (453 : ℝ) / 2 ∧
      combineOfExtS4State Ec2 f28_2.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, mc_lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 230 := by
  intro E E'
  have hdiv : E.numRanks ∣ E.numExperts := ⟨2, rfl⟩
  have hStart0 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 2) :=
    ⟨fun c s d => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extSharedTail],
     fun c s d w => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpHead]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    s24, f24, s26, f26, baseOff2, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r24, c24, d24, r26, c26, d26, -, hPaired2, r27_2, c27_2, -, r28_2, c28_2, d28_2, nf28_2,
    hOut1, hOut2⟩ :=
    deepep_multichannel_cached_state_chain_completes E witnessCachedPayload2H
      3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 4) (witnessVecExpert2H 4)
      256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 2) rfl hStart0
  have h1_00 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 5 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_01 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 7 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_30 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (343 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1_31 : topkExpertEvalExt E (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 175 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2_00 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 45 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_01 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 47 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_30 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (453 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E'.topK = 2 from rfl)]
    simp only [E', E, concreteExtWitnessParams, witnessCachedPayload2H, witnessVecExpert2H]; norm_num
  have h2_31 : topkExpertEvalExt E' (witnessVecExpert2H 4) ⟨0, by decide⟩ ⟨3, by decide⟩
      (fun h' => witnessCachedPayload2H ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 230 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E'.topK = 2 from rfl)]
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

/-- UNSIGNED. **Zero-binder concrete witness 2 (3-Rank Unbroken Multi-Channel S4 State Chain):**
`numRanks = 3, numChannels = 2, hidden = 2, k25Chunk = 2, ringCap = 2, k28Chunk = 2, numRedWarps = 2,
k28Cap = 3` executing the full unbroken concurrent-K22 → ExtK23 → ExtK25 (+ `K25SiteLowered` &
`RecvPutWarpHistoryPaired`) → `applyLocalExpertsExt` → ExtK27 → ExtK28 state chain from
`mkGarbageSendHeadState 3` with cross-coordinate `witnessVecExpert2H 6`! -/
theorem deepep_multichannel_threeRank_state_chain_concrete_witness :
    let E := threeRankExtWitnessParams
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config ExtK23PC)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin 2 → Fin 3 → Fin 3 → Nat)
      (sched27 : Schedule) (f27 : Config ExtK27PC)
      (sched28 : Schedule) (f28 : Config ExtCombinePC),
      let Ec := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial
          (mkGarbageSendHeadState 3)) sched22 f22 ∧ Complete f22 ∧
      ¬ DataRace (k22MultiRankLaunch E.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}) f22.history ∧
      Run (repairedExtK23Launch 3 2 4 (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant)
        ((repairedExtK23Launch 3 2 4 (routingOfK22State E.toDispatchParams f22.mem) repairedNotifyVariant).initial f22.mem)
        sched23 f23 ∧ Complete f23 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      RecvPutWarpHistoryPaired E baseOff f25.history ∧
      Run (repairedExtK27Launch 3 2 4 repairedK27Variant)
        ((repairedExtK27Launch 3 2 4 repairedK27Variant).initial
          (applyLocalExpertsExt E (witnessVecExpert2H 6) f25.mem)) sched27 f27 ∧ Complete f27 ∧
      Run (extendedCombineS4Launch Ec) ((extendedCombineS4Launch Ec).initial f27.mem) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
      ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
      combineOfExtS4State Ec f28.mem ⟨0, Nat.zero_lt_succ 2⟩ (⟨0, Nat.zero_lt_succ 3⟩, ⟨0, Nat.zero_lt_two⟩) = 6 ∧
      combineOfExtS4State Ec f28.mem ⟨1, mc_lt_1_3⟩ (⟨2, mc_lt_2_4⟩, ⟨0, Nat.zero_lt_two⟩) = (197 : ℝ) / 2 ∧
      combineOfExtS4State Ec f28.mem ⟨2, mc_lt_2_3⟩ (⟨3, mc_lt_3_4⟩, ⟨1, Nat.one_lt_two⟩) = 139 := by
  intro E
  have hdiv : E.numRanks ∣ E.numExperts := ⟨2, rfl⟩
  have hStart0 : ExtStartS4 (extCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 (by decide) (by decide) (by decide) (by decide)) (mkGarbageSendHeadState 3) :=
    ⟨fun c s d => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extSharedTail],
     fun c s d w => by simp [mkGarbageSendHeadState, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.mkNotifyState, extWarpHead]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, -, r25, c25, -, -, hPaired, r27, c27, -, r28, c28, d28, nf28, hOut⟩ :=
    deepep_multichannel_state_chain_completes E 3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 6) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 3) rfl hStart0
  have h0 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => E.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 6 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨1, by decide⟩ ⟨2, by decide⟩
      (fun h' => E.payloadH ⟨1, by decide⟩ ⟨2, by decide⟩ h') ⟨0, by decide⟩ = (197 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2 : topkExpertEvalExt E (witnessVecExpert2H 6) ⟨2, by decide⟩ ⟨3, by decide⟩
      (fun h' => E.payloadH ⟨2, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 139 := by
    unfold topkExpertEvalExt; rw [sum_fin2_mc (show E.topK = 2 from rfl)]
    simp only [E, threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨s22, f22, s23, f23, s25, f25, baseOff, s27, f27, s28, f28,
    r22, c22, d22, r23, c23, r25, c25, hPaired, r27, c27, r28, c28, d28, nf28,
    (hOut ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h0,
    (hOut ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1,
    (hOut ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2⟩

/-- UNSIGNED. **Zero-binder concrete witness 3 (All 5 Negative Controls Simultaneously):**
instantiates all 5 single-change negative controls with zero binders:
1. Concurrent multi-rank K22 with `droppedRankBarrierCfg` fails `DRF`,
2. Unrepaired multi-channel K23 (`.plain` barrier exit) fails `DRF` on real post-barrier `readPrefix`,
3. Unrepaired multi-channel K24 (`.plain` barrier exit) fails `DRF` on `extK24PeerProbeLaunch`,
4. Unrepaired multi-channel K27 (`.plain` barrier exit) fails `DRF` on `extK27PeerProbeLaunch`,
5. Flipping one `is_token_in_rank` cell after concurrent `k22MultiRankLaunch` on `concreteExtWitnessParams`
   breaks `routingOfK22State` and causes EVERY complete `repairedExtK23Launch` run to fail
   `AfterNotifyExtDispatchState`. -/
theorem deepep_multichannel_negative_controls_concrete_witness :
    let σ_zero := mkGarbageSendHeadState 2
    ¬ DRF (k22MultiRankLaunch twoRankFixtureParams 2 2 2
        (by decide) (by decide) (by decide) (by decide) (by decide) droppedRankBarrierCfg) σ_zero ∧
    ¬ DRF (repairedExtK23Launch 2 2 6 concreteExtWitnessParams.toDispatchParams.routing
        unrepairedBarrierVariant) σ_zero ∧
    ¬ DRF (extK24PeerProbeLaunch 2 2 unrepairedBarrierVariant) σ_zero ∧
    ¬ DRF (extK27PeerProbeLaunch 2 2 6 unrepairedK27BarrierVariant) σ_zero ∧
    (∃ (sched22 : Schedule) (f22 : Config K22PC),
      Run (k22MultiRankLaunch concreteExtWitnessParams.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {})
        ((k22MultiRankLaunch concreteExtWitnessParams.toDispatchParams 256 4 8
          (by decide) (by decide) (by decide) (by decide) (by decide) {}).initial σ_zero)
        sched22 f22 ∧ Complete f22 ∧
      let σ_bad := f22.mem.putCell (isTokenInRankAddr 0 0 0)
        (.of .bool (!(concreteExtWitnessParams.toDispatchParams.tokenToRank ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩)))
      routingOfK22State concreteExtWitnessParams.toDispatchParams σ_bad ≠
        concreteExtWitnessParams.toDispatchParams.routing ∧
      (∀ sched23 f23,
        Run (repairedExtK23Launch 2 2 6
            (routingOfK22State concreteExtWitnessParams.toDispatchParams σ_bad) repairedNotifyVariant)
          ((repairedExtK23Launch 2 2 6
            (routingOfK22State concreteExtWitnessParams.toDispatchParams σ_bad) repairedNotifyVariant).initial σ_bad)
          sched23 f23 →
        Complete f23 →
        ¬ AfterNotifyExtDispatchState concreteExtWitnessParams f23.mem)) := by
  intro σ_zero
  have h1 := neg_k22MultiRank_droppedRankBarrier_not_drf twoRankFixtureParams 2 2 2
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) σ_zero
  have h2 := neg_extK23_droppedExitAcquire_not_drf 2 2 6 (by decide)
    concreteExtWitnessParams.toDispatchParams.routing σ_zero
  have h3 := neg_extK24_droppedExitAcquire_not_drf 2 2 (by decide) (by decide) σ_zero
  have h4 := neg_extK27_droppedExitAcquire_not_drf 2 2 6 (by decide) (by decide) σ_zero
  obtain ⟨s22, f22, r22, c22, -⟩ :=
    k22MultiRank_completes concreteExtWitnessParams.toDispatchParams 256 4 8
      (by decide) (by decide) (by decide) (by decide) (by decide) {} dl85CompilerBarrier_satisfiable σ_zero
  have hPost22 := (k22MultiRank_implementsAll concreteExtWitnessParams.toDispatchParams 256 4 8
    (by decide) (by decide) (by decide) (by decide) (by decide) {} dl85CompilerBarrier_satisfiable
    {} dl85ClearOrdering_satisfiable σ_zero).2 s22 f22 r22 c22
  have h5 := neg_k22MultiRank_corruptedIsTokenInRank_breaks_extK23_bridge concreteExtWitnessParams
    f22.mem hPost22.1 (fun s t d => (hPost22.2.2.1 s t d).1) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
  exact ⟨h1, h2, h3, h4, ⟨s22, f22, r22, c22, h5⟩⟩

end ConcreteWitnesses

/-! ## 5. Complete Axiom & Trust-Assumption Audits (Every Headline Theorem & Witness) -/

#axiomsClean k22MultiRank_soundLaunch
#axiomsClean k22MultiRank_drf
#axiomsClean k22MultiRank_noFault
#axiomsClean k22MultiRank_canCompleteFromEveryPrefix
#axiomsClean k22MultiRank_completes
#axiomsClean k22MultiRank_implementsAll
#axiomsClean k22MultiRank_correct
#axiomsClean neg_k22MultiRank_droppedRankBarrier_not_drf
#axiomsClean repairedExtK23_barrier_matches_lower
#axiomsClean repairedExtK23_soundLaunch
#axiomsClean repairedExtK23_noFault
#axiomsClean repairedExtK23_drf
#axiomsClean repairedExtK23_canCompleteFromEveryPrefix
#axiomsClean repairedExtK23_completes
#axiomsClean repairedExtK23_implementsAll
#axiomsClean repairedExtK23_discharges_extDispatch
#axiomsClean neg_extK23_droppedExitAcquire_not_drf
#axiomsClean repairedExtK24_soundLaunch
#axiomsClean repairedExtK24_drf
#axiomsClean repairedExtK24_completes
#axiomsClean repairedExtK24_implementsAll
#axiomsClean repairedExtK24_discharges_extCachedDispatch
#axiomsClean neg_extK24_droppedExitAcquire_not_drf
#axiomsClean extK27PureScan_correct
#axiomsClean repairedExtK27_soundLaunch
#axiomsClean repairedExtK27_drf
#axiomsClean repairedExtK27_completes
#axiomsClean repairedExtK27_implementsAll
#axiomsClean repairedExtK27_discharges_extCombine
#axiomsClean neg_extK27_droppedExitAcquire_not_drf
#axiomsClean extendedDispatch_preserves_numRanks_and_nonGlobal
#axiomsClean extendedCachedDispatch_preserves_numRanks_and_nonGlobal
#axiomsClean extendedCombineS4_preserves_numRanks_and_frame
#axiomsClean deepep_multichannel_state_chain_repaired
#axiomsClean deepep_multichannel_state_chain_completes
#axiomsClean deepep_multichannel_cached_state_chain_repaired
#axiomsClean deepep_multichannel_cached_state_chain_completes
#axiomsClean neg_k22MultiRank_corruptedIsTokenInRank_breaks_extK23_bridge
#axiomsClean deepep_multichannel_state_chain_concrete_witness
#axiomsClean deepep_multichannel_threeRank_state_chain_concrete_witness
#axiomsClean deepep_multichannel_negative_controls_concrete_witness

/--
info: Trust assumptions used by k22MultiRank_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k22MultiRank_correct

/--
info: Trust assumptions used by neg_k22MultiRank_droppedRankBarrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22MultiRank_droppedRankBarrier_not_drf

/--
info: Trust assumptions used by repairedExtK23_discharges_extDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions repairedExtK23_discharges_extDispatch

/--
info: Trust assumptions used by neg_extK23_droppedExitAcquire_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_extK23_droppedExitAcquire_not_drf

/--
info: Trust assumptions used by repairedExtK24_discharges_extCachedDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions repairedExtK24_discharges_extCachedDispatch

/--
info: Trust assumptions used by neg_extK24_droppedExitAcquire_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_extK24_droppedExitAcquire_not_drf

/--
info: Trust assumptions used by repairedExtK27_discharges_extCombine:
  none
-/
#guard_msgs in #print_trust_assumptions repairedExtK27_discharges_extCombine

/--
info: Trust assumptions used by neg_extK27_droppedExitAcquire_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_extK27_droppedExitAcquire_not_drf

/--
info: Trust assumptions used by deepep_multichannel_state_chain_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_state_chain_repaired

/--
info: Trust assumptions used by deepep_multichannel_state_chain_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_state_chain_completes

/--
info: Trust assumptions used by deepep_multichannel_cached_state_chain_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_cached_state_chain_repaired

/--
info: Trust assumptions used by deepep_multichannel_cached_state_chain_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_cached_state_chain_completes

/--
info: Trust assumptions used by neg_k22MultiRank_corruptedIsTokenInRank_breaks_extK23_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22MultiRank_corruptedIsTokenInRank_breaks_extK23_bridge

/--
info: Trust assumptions used by deepep_multichannel_state_chain_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_state_chain_concrete_witness

/--
info: Trust assumptions used by deepep_multichannel_threeRank_state_chain_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_threeRank_state_chain_concrete_witness

/--
info: Trust assumptions used by deepep_multichannel_negative_controls_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_multichannel_negative_controls_concrete_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
