/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1_combine.EndToEndGeneralK28

/-!
# DeepEP v1 Memory-Routed K23 / K25 / K26 & Two-Stage Row-Major Address-Map Bridge (`#2600` Gap 5)

UNSIGNED. Additive module closing the H-layer Gap 5 boundaries without modifying any existing Lean
file or any signed/frozen artifact:

1. **Memory-Routed K23 (`notify_dispatch_main`, `DD:55–120`, ZERO functional routing `R`):**
   - `memRoutedExtK23LaunchWith` / `memRoutedExtK23Launch` execute **both** block `0` (`bx == 0`,
     `notifyAgent r = .cta ⟨r, [0]⟩`) **and** blocks `bx = 1..numRanks` (`dst_rank = bx - 1`,
     per-channel threads `chPrefixAgent s d c = .thread ⟨s, [d + 1]⟩ 0 c`) concurrently in one S4
     launch, parameterized ONLY by `(numRanks, numChannels, numTokens)` and control knobs
     `(droppedExitAcquire, droppedChBarrier)`.
   - Block `0` emits real S4 `.plain` loads of K22's `num_tokens_per_rank` (`numTokensPerRankAddr`),
     stores `per_rank_buffer`, runs `T.barrier_blocks` round 1 (`DD:70`), loads, accumulates, and
     stores inclusive prefix sums into `rank_prefix_matrix` (modelling `DD:74–75, 91`), clears all
     `4 * numChannels * numRanks` channel control slots (`DD:94–97`), and runs `T.barrier_blocks`
     round 2 (`DD:99`). Model abstractions vs pinned source (`DL-97`): block `0` omits the initial
     `T.sync_blocks` (`DD:61`), the `per_expert_buffer` / `moe_recv_*` path (`DD:67–68`,
     `DD:76–86`), the `T.sync_threads()` at `DD:87`, and the in-place prefix with `T.copy`
     (`DD:74–75`, `DD:91`); blocks `bx >= 1` use one agent per channel rather than the source's
     warp-strided channel loop with `T.warp_reduce_sum` / `T.shuffle_elect` (`DD:101–113`).
   - Blocks `bx = 1..numRanks` emit real S4 `.plain` loads of K22's `is_token_in_rank`
     (`isTokenInRankAddr`, `DD:110`), count per-channel routed tokens into `channel_prefix_matrix`
     (`chPrefixAddr`, `DD:113`), execute CTA barrier `T.sync_threads()` (`DD:114`, `.atomic .cta
     .release`/`.acquire` on `.phase ⟨s, [d + 1]⟩ 0`, omitted when `droppedChBarrier := true`), and
     run `tx == 0`'s inclusive prefix sum across channels `1..numChannels-1` (`DD:116–118`).
   - Proves `SoundLaunch`, `NoFault`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
     `ImplementsAll`, and `memRoutedExtK23_discharges_extDispatchWithChPrefix`, plus single-change
     negative controls (`droppedExitAcquire`, `droppedChBarrier`, and corrupted K22
     `is_token_in_rank` / `num_tokens_per_rank` cells failing `AfterNotifyExtDispatchWithChPrefix`
     directly through S4 loads).

2. **Memory-Routed K25 & K26 (`dispatch_main` `DD:313–316, 348/352` & `cached_dispatch_main`
   `DD:583–586, 617/621`):**
   - `memRoutedExtDispatchLaunch` and `memRoutedExtCachedDispatchLaunch` emit genuine S4 `.plain`
     loads of `channel_prefix_matrix[d, c - 1]` (for `c > 0`), `channel_prefix_matrix[d, c]`, and
     `is_token_in_rank[t, d]` from memory and genuinely consume the loaded values to publish
     `channel_start_offset`/`channel_end_offset`, write `send_head[t, d]`, and select/send routed
     tokens through the chunked ring buffer (zero precomputed channel offsets or routing lists in
     the sender transitions).
   - Proves `SoundLaunch`, `NoFault`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
     `ImplementsAll`, and frame preservation of `channel_prefix_matrix` and `is_token_in_rank` via
     a stuttering simulation to `extRingLaunch`, plus single-change hang negative controls showing
     that inflating ONE `channel_prefix_matrix` cell (`E.chEndOffset c s d < v`) before K25 or K26
     makes the launch hang (`¬ Completes`, no complete run exists: the receiver waits indefinitely
     on `channel_tail_idx ≥ v - chStartOffset > chRouteLen` while the sender's tail stops at
     `chRouteLen` from unchanged `is_token_in_rank`).

3. **Two-Stage Row-Major Address-Map Bridge (`deepepChainAddrMap` & `deepepCombineAddrMap`):**
   - Two stage maps that differ on `send_head` (one unified map awaits item 6, in-place `send_head`
     in K27): `deepepChainAddrMap` (K22/K23 stage) maps `is_token_in_rank [T, N]`,
     `channel_prefix_matrix [N, C]`, channel control words `[C, N]`, `rank_prefix_matrix [N, N]`,
     and `chSendHeadAddr` (`Nat.pair t d → t * N + d`) to dense row-major offsets;
     `deepepCombineAddrMap` (K27 stage) agrees on channel control words and is the identity on
     already-dense `extSendHeadAddr`.
   - Proves injectivity on the in-bounds domain (`deepepChainAddrMap_injOn`,
     `deepepCombineAddrMap_injOn`), exact left-inverse round-trips, and `MemViewUnderMap` transport
     equivalences for `K22MultiRankPost`, `AfterNotifyExtDispatchWithChPrefix`, post-dispatch
     `send_head`, and `GenAfterNotifyS4`.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
  (DispatchParams canonicalCellWrites rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr
   recvSrcIdxAddr readRealCell readRealCell_real twoRankFixtureParams encodeOffset decodeOffset)
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (LayoutParams K22PC K22BarrierCfg K22ClearCfg DL85CompilerBarrier DL85ClearOrdering
   k22Launch K22LayoutPost IsK22WrittenAddr
   numTokensPerExpertAddr numTokensPerRankAddr isTokenInRankAddr shExpertAddr shRankAddr
   droppedRankBarrierCfg dl85CompilerBarrier_satisfiable dl85ClearOrdering_satisfiable)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (NotifyVariant repairedNotifyVariant unrepairedBarrierVariant
   notifyBarrierCounter notifyAgent notifyRoster notifyAgent_injective
   notifyRoster_nodup notifyRoster_length mem_notifyRoster of_mem_notifyRoster
   notifyRank? notifyRank?_notifyAgent notifyRank?_eq_some_iff notifyCellWrites
   agent_within_self Run.trans Run.induction_snoc Run.history_prefix
   SingletonLaunch expectedTwoRoundBar
   exists_kth_bump_idx_of_noDel exists_history_idx_of_trace_mem
   roundEdge_of_barrier hb_of_program_order
   hb_same_owner_of_plain_barrier dataRace_of_plain_cross_owner
   counterValue_eq_sum_arrivals sum_ge_mul_length
   perRankBufAddr perRankBufAddr_inj rankPrefixAddr_inj rankPrefixAddr_ne_perRankBufAddr
   count endOffset endOffset_dispatchParams_eq_endOffset
   mkGarbageSendHeadState mkNotifyState)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
  (ExtendedDispatchParams ExtPC ExtVariant repairedExtVariant
   SupportedRingVariantModes repairedRingVariant_supported
   ExtRingSchema ExtRingInit ExtRingPost extRingLaunch extRingProgram extSenderNext extRecvNext
   extSenderGroup extRecvGroup extSenderGroup_inj extRecvGroup_inj extSenderGroup_ne_extRecvGroup
   extRingLaunch_soundLaunch extRingLaunch_drf extRingLaunch_noFault extRingLaunch_canComplete
   extRingLaunch_completes extRingLaunch_implementsAll
   extK25Schema extK26Schema extK25SlotAddr extK25OutAddr extK25ItemVal
   extK26SlotAddr extK26OutAddr extK26ItemVal
   chStartOff chEndOff chTailAddr chHeadAddr chRecvOffsetAddr chSendHeadAddr
   chStartOff_inj chEndOff_inj chTailAddr_inj chHeadAddr_inj chRecvOffsetAddr_inj chSendHeadAddr_inj
   IsExtMetaAddr IsExtCtrlAddr
   extRecvXAddr extRecvXOfState
   extendedDispatchLaunch extendedCachedDispatchLaunch
   AfterNotifyExtDispatchState AfterNotifyExtCachedDispatchState
   ExtK25DispatchPost ExtK26CachedDispatchPost
   extendedDispatch_correct extendedDispatch_implementsAll extendedDispatch_completes
   extendedCachedDispatch_correct extendedCachedDispatch_implementsAll
   extendedCachedDispatch_completes
   concreteExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink
  (DispatchSite siteAgent K25SiteLowered K26SiteLowered RecvPutWarpHistoryPaired
   extendedDispatch_run_site_lowered extendedCachedDispatch_run_site_lowered)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
  (ExtendedCombineParams ExtCombinePC
   extXAddr extSendHeadAddr extChannelHead extChannelTail extSharedTail extWarpHead
   extRecvOut extChannelSlot extChannelHead_inj extChannelTail_inj)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
  (GeneralCombineParams GenCombinePC generalCombineS4Launch generalCombineS4LaunchWith
   GenAfterNotifyS4 GenRowLayoutS4 GenStartS4 combineOfGenS4State GenCombineS4Post
   generalCombineS4_soundLaunch generalCombineS4_safe generalCombineS4_completes
   generalCombineS4_implementsAll generalCombineS4_preserves_numRanks_and_frame
   extWarpRetired)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
  (readBoolCell readBoolCell_of_bool routingOfK22State numTokensPerRankOfK22State
   rankExpertContributionExt topkExpertEvalExt sum_rankExpertContributionExt_eq_topk_sum
   evalLocalExpertsExt evalLocalExpertsExt_eq_of_extK25 evalLocalExpertsExt_eq_of_extK26
   witnessVecExpert2H threeRankExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
  (k22MultiRankLaunch K22MultiRankPost IsK22MultiRankWrittenAddr
   k22MultiRank_correct k22MultiRank_completes k22MultiRank_implementsAll
   extCtrlAddr IsExtCtrlRegion extCtrlAddr_space extCtrlAddr_region extCtrlAddr_inj
   extCtrlAddr_ne_perRankBuf extCtrlAddr_ne_rankPrefix
   ExtK24PC repairedExtK24Launch repairedExtK24_completes repairedExtK24_implementsAll
   repairedExtK24_discharges_extCachedDispatch
   ExtK27PC repairedExtK27Launch repairedExtK27_completes repairedExtK27_implementsAll
   IsExtK27WrittenRegion applyLocalExpertsExt applyLocalExpertsExt_cell_x applyLocalExpertsExt_cell_ne_x
   witnessCachedPayload2H)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
  (genCombineParamsOfDispatch resetK28GeneralSharedMem resetK28GeneralSharedMem_numRanks
   resetK28GeneralSharedMem_genStart resetK28GeneralSharedMem_cell_global
   repairedExtK27_discharges_genCombine)

local instance (c : Cmp) (v n : Nat) : Decidable (c.holds v n) := by
  cases c <;> simp only [Cmp.holds] <;> infer_instance

/-! ## 1. Memory-Routed K23 (`DD:55–120`, Concurrent `bx == 0` & `bx = 1..numRanks`, Zero `R`) -/

section MemRoutedK23

/-- Global address for `channel_prefix_matrix[dst_rank, channel_id]` on source rank `s`
(`DD:48, 113, 118, 313, 315, 583, 585`). -/
def chPrefixAddr (s d c : Nat) : Addr :=
  ⟨.global s, "channel_prefix_matrix", Nat.pair d c⟩

theorem chPrefixAddr_inj {s₁ d₁ c₁ s₂ d₂ c₂ : Nat}
    (h : chPrefixAddr s₁ d₁ c₁ = chPrefixAddr s₂ d₂ c₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ c₁ = c₂ := by
  simp [chPrefixAddr, Nat.pair_eq_pair] at h
  exact ⟨h.1, h.2.1, h.2.2⟩

private theorem extCtrlAddr_ne_chPrefix (c src r : Nat) (slot : Fin 4) (s d ch : Nat) :
    extCtrlAddr c src r slot ≠ chPrefixAddr s d ch := by
  fin_cases slot <;> simp [extCtrlAddr, chPrefixAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr]

/-- CTA `bx = d + 1` on source rank `s` computing `channel_prefix_matrix[d, :]` (`DD:100–118`). -/
def chPrefixCta (s d : Nat) : Cta := ⟨s, [d + 1]⟩

/-- Thread agent `c` in CTA `bx = d + 1` on source rank `s` (`DD:101–118`). -/
def chPrefixAgent (s d c : Nat) : Agent := .thread (chPrefixCta s d) 0 c

/-- Intra-CTA phase barrier counter for `T.sync_threads()` at `DD:114` in CTA `(s, d + 1)`. -/
def chPrefixBarCounter (s d : Nat) : Counter := .phase (chPrefixCta s d) 0

/-- Roster of all `numChannels` threads in CTA `(s, d + 1)` participating in `DD:114`. -/
def chPrefixRoster (numChannels s d : Nat) : List Agent :=
  (List.finRange numChannels).map fun c => chPrefixAgent s d c.val

theorem chPrefixAgent_inj {s₁ d₁ c₁ s₂ d₂ c₂ : Nat}
    (h : chPrefixAgent s₁ d₁ c₁ = chPrefixAgent s₂ d₂ c₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ c₁ = c₂ := by
  simp [chPrefixAgent, chPrefixCta] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem chPrefixAgent_ne_notifyAgent {numRanks : Nat} (s d c : Nat) (r : Fin numRanks) :
    chPrefixAgent s d c ≠ notifyAgent r := by
  intro h; simp [chPrefixAgent, notifyAgent] at h

theorem chPrefixRoster_nodup (numChannels s d : Nat) :
    (chPrefixRoster numChannels s d).Nodup := by
  unfold chPrefixRoster
  refine (List.nodup_finRange numChannels).map ?_
  intro c₁ c₂ h
  exact Fin.ext (chPrefixAgent_inj h).2.2

theorem chPrefixRoster_length (numChannels s d : Nat) :
    (chPrefixRoster numChannels s d).length = numChannels := by
  simp [chPrefixRoster]

theorem mem_chPrefixRoster (numChannels s d : Nat) (c : Fin numChannels) :
    chPrefixAgent s d c.val ∈ chPrefixRoster numChannels s d := by
  unfold chPrefixRoster
  exact List.mem_map.mpr ⟨c, List.mem_finRange c, rfl⟩

/-- Decoder recognizing `bx = 1..numRanks` channel-prefix threads. -/
def chPrefixCoords? (numRanks numChannels : Nat) :
    Agent → Option (Fin numRanks × Fin numRanks × Fin numChannels)
  | .thread ⟨s, [bx]⟩ 0 c =>
    if hs : s < numRanks then
      if hbx : 0 < bx ∧ bx ≤ numRanks then
        if hc : c < numChannels then
          some (⟨s, hs⟩, ⟨bx - 1, by omega⟩, ⟨c, hc⟩)
        else none
      else none
    else none
  | _ => none

theorem chPrefixCoords?_chPrefixAgent {numRanks numChannels : Nat}
    (s d : Fin numRanks) (c : Fin numChannels) :
    chPrefixCoords? numRanks numChannels (chPrefixAgent s.val d.val c.val) = some (s, d, c) := by
  simp [chPrefixCoords?, chPrefixAgent, chPrefixCta, s.isLt, d.isLt, c.isLt]

theorem chPrefixCoords?_notifyAgent {numRanks numChannels : Nat} (r : Fin numRanks) :
    chPrefixCoords? numRanks numChannels (notifyAgent r) = none := rfl

theorem notifyRank?_chPrefixAgent {numRanks : Nat} (s d c : Nat) :
    notifyRank? numRanks (chPrefixAgent s d c) = none := by
  cases h : notifyRank? numRanks (chPrefixAgent s d c) with
  | none => rfl
  | some r => exact absurd (notifyRank?_eq_some_iff.mp h) (chPrefixAgent_ne_notifyAgent s d c r)

theorem chPrefixCoords?_eq_some_iff {numRanks numChannels : Nat} {a : Agent}
    {s d : Fin numRanks} {c : Fin numChannels} :
    chPrefixCoords? numRanks numChannels a = some (s, d, c) ↔
      a = chPrefixAgent s.val d.val c.val := by
  constructor
  · intro h
    cases a with
    | rank _ | cta _ | group _ _ => simp [chPrefixCoords?] at h
    | thread ct g tx =>
      rcases ct with ⟨rk, pid⟩
      cases pid with
      | nil => simp [chPrefixCoords?] at h
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [chPrefixCoords?] at h
        | nil =>
          cases g with
          | succ _ => simp [chPrefixCoords?] at h
          | zero =>
            simp only [chPrefixCoords?] at h
            split_ifs at h with hs hbx hc
            simp only [Option.some.injEq, Prod.mk.injEq, Fin.ext_iff] at h
            rcases h with ⟨rfl, hd, rfl⟩
            have hbx_eq : bx = d.val + 1 := by omega
            subst hbx_eq
            rfl
  · rintro rfl
    exact chPrefixCoords?_chPrefixAgent s d c

/-- Ceildiv tokens per channel (`DD:103`), matching `ExtendedDispatchParams.tokensPerChannel`. -/
def k23TokensPerChannel (numChannels numTokens : Nat) : Nat :=
  (numTokens + numChannels - 1) / numChannels

/-- Start token index of channel `c` (`DD:105`), matching `ExtendedDispatchParams.tokenStart`. -/
def k23TokenStart (numChannels numTokens c : Nat) : Nat :=
  min (k23TokensPerChannel numChannels numTokens * c) numTokens

/-- Exclusive end token index of channel `c` (`DD:106`), matching `ExtendedDispatchParams.tokenEnd`. -/
def k23TokenEnd (numChannels numTokens c : Nat) : Nat :=
  min (k23TokenStart numChannels numTokens c + k23TokensPerChannel numChannels numTokens) numTokens

/-- Helper reading a `Nat` from the singleton `Fire.load` continuation payload. -/
def readNatLoad (vs : List (Option MemCell)) : Nat :=
  ((vs.head?.join.bind (fun c => c.readAs .nat)).getD 0)

/-- Helper reading a `Bool` from the singleton `Fire.load` continuation payload. -/
def readBoolLoad (vs : List (Option MemCell)) : Bool :=
  ((vs.head?.join.bind (fun c => c.readAs .bool)).getD Bool.false)

theorem readNatLoad_of_nat (n : Nat) : readNatLoad [some (.of .nat n)] = n := by
  simp [readNatLoad, MemCell.readAs_of_same]

theorem readBoolLoad_of_bool (b : Bool) : readBoolLoad [some (.of .bool b)] = b := by
  simp [readBoolLoad, MemCell.readAs_of_same]

/-- Program counter for memory-routed K23 (`notify_dispatch_main`, `DD:55–120`) covering both
block `0` (`bx == 0`) and blocks `bx = 1..numRanks` (`dst_rank = bx - 1`) concurrently. -/
inductive MemK23PC where
  -- Block 0 (`bx == 0`, `DD:59–99`)
  | b0LdNumTok (peer : Nat)
  | b0StPerRank (peer cnt : Nat)
  | b0Bar1Arrive
  | b0Bar1Wait
  | b0LdPrefix (src acc : Nat)
  | b0StPrefix (src acc : Nat)
  | b0ZeroCtrl (idx : Nat)
  | b0Bar2Arrive
  | b0Bar2Wait
  -- Blocks `bx = 1..numRanks` (`DD:100–118`)
  | b1LdTok (t acc : Nat)
  | b1StCount (cnt : Nat)
  | b1BarArrive (cnt : Nat)
  | b1BarWait (cnt : Nat)
  | b1PrefixLd (i acc : Nat)
  | b1PrefixSt (i acc : Nat)
  | done
  deriving DecidableEq, Repr

/-- Barrier exit mode for block 0's `T.barrier_blocks` (`DD:70, 99`). -/
def memK23ExitMode (droppedExitAcquire : Bool) : Mode :=
  if droppedExitAcquire then .plain else .atomic .sys .acquire

/-- Block 0 (`bx == 0`, `DD:59–99`) next-event transition function, reading K22's
`num_tokens_per_rank` directly from S4 memory (ZERO functional routing parameter `R`). -/
def memK23Block0Next (numRanks numChannels : Nat) (droppedExitAcquire : Bool)
    (r : Fin numRanks) : MemK23PC → Next MemK23PC
  | .b0LdNumTok peer =>
    if peer < numRanks then
      .emitGroup
        { actor := notifyAgent r
          event := .access .load (numTokensPerRankAddr r.val peer) .plain }
        [] (fun vs => .b0StPerRank peer (readNatLoad vs))
    else .finish
  | .b0StPerRank peer cnt =>
    if peer < numRanks then
      let nxt := if peer + 1 < numRanks then .b0LdNumTok (peer + 1) else .b0Bar1Arrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (perRankBufAddr r.val peer) .plain
          data := .store (.of .nat cnt) }
        [] (fun _ => nxt)
    else .finish
  | .b0Bar1Arrive =>
    .emitGroup
      { actor := notifyAgent r
        event := .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ }
      [] (fun _ => .b0Bar1Wait)
  | .b0Bar1Wait =>
    .emitGroup
      { actor := notifyAgent r
        event := .wait notifyBarrierCounter .ge (1 * numRanks) (memK23ExitMode droppedExitAcquire) }
      [] (fun _ => .b0LdPrefix 0 0)
  | .b0LdPrefix src acc =>
    if src < numRanks then
      .emitGroup
        { actor := notifyAgent r
          event := .access .load (perRankBufAddr src r.val) .plain }
        [] (fun vs => .b0StPrefix src (acc + readNatLoad vs))
    else .finish
  | .b0StPrefix src acc =>
    if src < numRanks then
      let nxt :=
        if src + 1 < numRanks then .b0LdPrefix (src + 1) acc
        else if 0 < numChannels then .b0ZeroCtrl 0
        else .b0Bar2Arrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (rankPrefixAddr src r.val) .plain
          data := .store (.of .nat acc) }
        [] (fun _ => nxt)
    else .finish
  | .b0ZeroCtrl idx =>
    if idx < 4 * numChannels * numRanks then
      let slot : Fin 4 := ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
      let rem := idx / 4
      let c := rem / numRanks
      let s := rem % numRanks
      let nxt := if idx + 1 < 4 * numChannels * numRanks then .b0ZeroCtrl (idx + 1) else .b0Bar2Arrive
      .emitGroup
        { actor := notifyAgent r
          event := .access .store (extCtrlAddr c s r.val slot) .plain
          data := .store (.of .nat 0) }
        [] (fun _ => nxt)
    else .finish
  | .b0Bar2Arrive =>
    .emitGroup
      { actor := notifyAgent r
        event := .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ }
      [] (fun _ => .b0Bar2Wait)
  | .b0Bar2Wait =>
    .emitGroup
      { actor := notifyAgent r
        event := .wait notifyBarrierCounter .ge (2 * numRanks) (memK23ExitMode droppedExitAcquire) }
      [] (fun _ => .done)
  | _ => .finish

/-- Blocks `bx = 1..numRanks` (`dst_rank = bx - 1`, `DD:100–118`) next-event transition function,
reading K22's `is_token_in_rank` directly from S4 memory, counting per-channel routed tokens into
`channel_prefix_matrix`, running CTA barrier `T.sync_threads()` (`DD:114`), and computing
`tx == 0`'s inclusive prefix sum across channels `1..numChannels - 1` (`DD:116–118`). -/
def memK23Block1Next (numRanks numChannels numTokens : Nat) (droppedChBarrier : Bool)
    (s d : Fin numRanks) (c : Fin numChannels) : MemK23PC → Next MemK23PC
  | .b1LdTok t acc =>
    let tEnd := k23TokenEnd numChannels numTokens c.val
    if t < tEnd then
      .emitGroup
        { actor := chPrefixAgent s.val d.val c.val
          event := .access .load (isTokenInRankAddr s.val t d.val) .plain }
        [] (fun vs =>
          let acc' := acc + if readBoolLoad vs then 1 else 0
          if t + 1 < tEnd then .b1LdTok (t + 1) acc' else .b1StCount acc')
    else .finish
  | .b1StCount cnt =>
    let nxt :=
      if droppedChBarrier then
        if c.val = 0 ∧ 1 < numChannels then .b1PrefixLd 1 cnt else .done
      else .b1BarArrive cnt
    .emitGroup
      { actor := chPrefixAgent s.val d.val c.val
        event := .access .store (chPrefixAddr s.val d.val c.val) .plain
        data := .store (.of .nat cnt) }
      [] (fun _ => nxt)
  | .b1BarArrive cnt =>
    .emitGroup
      { actor := chPrefixAgent s.val d.val c.val
        event := .bump ⟨chPrefixBarCounter s.val d.val, .add, 1, .atomic .cta .release⟩ }
      [] (fun _ => .b1BarWait cnt)
  | .b1BarWait cnt =>
    let nxt := if c.val = 0 ∧ 1 < numChannels then .b1PrefixLd 1 cnt else .done
    .emitGroup
      { actor := chPrefixAgent s.val d.val c.val
        event := .wait (chPrefixBarCounter s.val d.val) .ge (1 * numChannels) (.atomic .cta .acquire) }
      [] (fun _ => nxt)
  | .b1PrefixLd i acc =>
    if i < numChannels then
      .emitGroup
        { actor := chPrefixAgent s.val d.val c.val
          event := .access .load (chPrefixAddr s.val d.val i) .plain }
        [] (fun vs => .b1PrefixSt i (acc + readNatLoad vs))
    else .finish
  | .b1PrefixSt i acc =>
    if i < numChannels then
      let nxt := if i + 1 < numChannels then .b1PrefixLd (i + 1) acc else .done
      .emitGroup
        { actor := chPrefixAgent s.val d.val c.val
          event := .access .store (chPrefixAddr s.val d.val i) .plain
          data := .store (.of .nat acc) }
        [] (fun _ => nxt)
    else .finish
  | _ => .finish

/-- Starting PC for thread `(s, d, c)` of `bx = 1..numRanks`. -/
def memK23Block1StartPC (numChannels numTokens c : Nat) : MemK23PC :=
  let tStart := k23TokenStart numChannels numTokens c
  let tEnd := k23TokenEnd numChannels numTokens c
  if tStart < tEnd then .b1LdTok tStart 0 else .b1StCount 0

/-- UNSIGNED. **Memory-Routed Multi-Channel K23 S4 Launch (`notify_dispatch_main`, `DD:55–120`)**
with negative-control knobs `droppedExitAcquire` (`DD:70`) and `droppedChBarrier` (`DD:114`).
Takes **ZERO functional routing parameter `R`**: block `0` reads K22's `num_tokens_per_rank` and
blocks `1..numRanks` concurrently read K22's `is_token_in_rank` directly via S4 `.plain` loads. -/
def memRoutedExtK23LaunchWith (numRanks numChannels numTokens : Nat)
    (droppedExitAcquire : Bool := Bool.false) (droppedChBarrier : Bool := Bool.false) :
    Launch MemK23PC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        match notifyRank? numRanks a with
        | some r => memK23Block0Next numRanks numChannels droppedExitAcquire r pc
        | none =>
          match chPrefixCoords? numRanks numChannels a with
          | some (s, d, c) => memK23Block1Next numRanks numChannels numTokens droppedChBarrier s d c pc
          | none => .finish }
  start a :=
    match notifyRank? numRanks a with
    | some _ => some (.b0LdNumTok 0)
    | none =>
      match chPrefixCoords? numRanks numChannels a with
      | some (_, _, c) => some (memK23Block1StartPC numChannels numTokens c.val)
      | none => none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .rendezvous 2 => some (notifyRoster numRanks)
    | .phase ⟨s, [bx]⟩ 0 =>
      if s < numRanks ∧ 0 < bx ∧ bx ≤ numRanks then
        some (chPrefixRoster numChannels s (bx - 1))
      else none
    | _ => none
  cells := notifyCellWrites

/-- UNSIGNED. **Repaired Memory-Routed Multi-Channel K23 S4 Launch (`DD:55–120`):**
both `bx == 0` and `bx = 1..numRanks` running concurrently with repaired `T.barrier_blocks`
(`DD:70, 99`) and CTA `T.sync_threads()` (`DD:114`), taking ZERO functional routing parameter `R`. -/
abbrev memRoutedExtK23Launch (numRanks numChannels numTokens : Nat) : Launch MemK23PC :=
  memRoutedExtK23LaunchWith numRanks numChannels numTokens Bool.false Bool.false

/-- Region predicate for addresses written by `memRoutedExtK23LaunchWith`.
Notice `is_token_in_rank` and `num_tokens_per_rank` are strictly READ-ONLY. -/
def IsMemK23WrittenRegion (reg : VeriTile.Triton.RegionName) : Prop :=
  IsExtCtrlRegion reg ∨ reg = "per_rank_buffer" ∨ reg = "rank_prefix_matrix" ∨
    reg = "channel_prefix_matrix"

/-- Pure per-channel count computed from initial S4 memory `σ₀`'s `is_token_in_rank` cells
over `[lo, hi)`. -/
def memK23RangeCount (σ₀ : DistState) (s d lo hi : Nat) : Nat :=
  ∑ t ∈ Finset.Ico lo hi, if readBoolCell (σ₀.cell (isTokenInRankAddr s t d)) then 1 else 0

/-- Pure per-channel count for channel `c` from `σ₀`'s `is_token_in_rank` cells (`DD:105–113`). -/
def memK23ChCount (σ₀ : DistState) (numChannels numTokens s d c : Nat) : Nat :=
  memK23RangeCount σ₀ s d (k23TokenStart numChannels numTokens c) (k23TokenEnd numChannels numTokens c)

/-- Pure inclusive channel prefix sum (`channel_prefix_matrix[s][d, c]`) from `σ₀` (`DD:116–118`). -/
def memK23ChPrefixSum (σ₀ : DistState) (numChannels numTokens s d c : Nat) : Nat :=
  ∑ c' ∈ Finset.range (c + 1), memK23ChCount σ₀ numChannels numTokens s d c'

/-- Pure inclusive rank prefix sum (`rank_prefix_matrix[src, dst]`) from `σ₀`'s
`num_tokens_per_rank` cells (`DD:66, 74–75, 91`). -/
def memK23RankPrefixSum (σ₀ : DistState) (src dst : Nat) : Nat :=
  ∑ s' ∈ Finset.range (src + 1),
    ((σ₀.cell (numTokensPerRankAddr s' dst)).readAs .nat).getD 0

/-- Exact postcondition of every complete run of `memRoutedExtK23Launch` starting from ANY `σ₀`:
1. Preserves `f.mem.numRanks = σ₀.numRanks`;
2. Zeroes all `4 * numChannels * numRanks` channel control slots;
3. Populates `rank_prefix_matrix[s, d]` with `memK23RankPrefixSum σ₀ s d`;
4. Populates `channel_prefix_matrix[s][d, c]` with `memK23ChPrefixSum σ₀ numChannels numTokens s d c`;
5. Preserves every cell outside `IsMemK23WrittenRegion` (including `is_token_in_rank` and
   `num_tokens_per_rank`!). -/
def MemK23Post (numRanks numChannels numTokens : Nat) (σ₀ : DistState)
    (f : Config MemK23PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks) (slot : Fin 4),
    f.mem.cell (extCtrlAddr c.val s.val d.val slot) = .of .nat 0) ∧
  (∀ (s d : Fin numRanks),
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (memK23RankPrefixSum σ₀ s.val d.val)) ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks),
    f.mem.cell (chPrefixAddr s.val d.val c.val) =
      .of .nat (memK23ChPrefixSum σ₀ numChannels numTokens s.val d.val c.val)) ∧
  (∀ p, ¬ IsMemK23WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

/-- Strengthened post-K23 precondition for memory-routed K25 (`memRoutedExtDispatchLaunch`):
extends `AfterNotifyExtDispatchState E σ` with exact K23-written `channel_prefix_matrix` and
preserved K22-written `is_token_in_rank`. -/
structure AfterNotifyExtDispatchWithChPrefix (E : ExtendedDispatchParams) (σ : DistState) : Prop where
  base : AfterNotifyExtDispatchState E σ
  chPrefix : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
    σ.cell (chPrefixAddr s.val d.val c.val) = .of .nat (E.chEndOffset c s d)
  isTokenInRank : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
    σ.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d)

/-- Strengthened post-K24 cached precondition for memory-routed K26
(`memRoutedExtCachedDispatchLaunch`): extends `AfterNotifyExtCachedDispatchState E σ` with
persisted `channel_prefix_matrix` (from Iteration 1's K23) and `is_token_in_rank` (from K22). -/
structure AfterNotifyExtCachedDispatchWithChPrefix (E : ExtendedDispatchParams) (σ : DistState) : Prop where
  base : AfterNotifyExtCachedDispatchState E σ
  chPrefix : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
    σ.cell (chPrefixAddr s.val d.val c.val) = .of .nat (E.chEndOffset c s d)
  isTokenInRank : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
    σ.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d)

/-! ### 1.1 Pure Arithmetic Identities Connecting `memK23*` to `ExtendedDispatchParams` -/

private theorem memK23RangeCount_self (σ₀ : DistState) (s d lo : Nat) :
    memK23RangeCount σ₀ s d lo lo = 0 := by
  simp [memK23RangeCount]

private theorem memK23RangeCount_succ (σ₀ : DistState) (s d lo hi : Nat) (h : lo ≤ hi) :
    memK23RangeCount σ₀ s d lo (hi + 1) =
      memK23RangeCount σ₀ s d lo hi +
        (if readBoolCell (σ₀.cell (isTokenInRankAddr s hi d)) then 1 else 0) := by
  unfold memK23RangeCount
  rw [Finset.sum_Ico_succ_top h]

theorem memK23ChCount_eq_chRouteLen (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ₀.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))
    (c : Fin E.numChannels) (s d : Fin E.numRanks) :
    memK23ChCount σ₀ E.numChannels E.numTokens s.val d.val c.val = E.chRouteLen c s d := by
  have hStartEq : k23TokenStart E.numChannels E.numTokens c.val = E.tokenStart c := rfl
  have hEndEq : k23TokenEnd E.numChannels E.numTokens c.val = E.tokenEnd c := rfl
  have hEndLe : E.tokenEnd c ≤ E.numTokens := Nat.min_le_right _ _
  have hStartLeEnd : E.tokenStart c ≤ E.tokenEnd c := by
    unfold ExtendedDispatchParams.tokenEnd ExtendedDispatchParams.tokenStart
    omega
  unfold memK23ChCount memK23RangeCount
  rw [hStartEq, hEndEq]
  -- Convert `Finset.Ico (E.tokenStart c) (E.tokenEnd c)` sum to `Fin E.numTokens` filter card
  have hSumEq :
      (∑ t ∈ Finset.Ico (E.tokenStart c) (E.tokenEnd c),
        if readBoolCell (σ₀.cell (isTokenInRankAddr s.val t d.val)) then 1 else 0) =
      (Finset.univ.filter fun t : Fin E.numTokens =>
        E.tokenStart c ≤ t.val ∧ t.val < E.tokenEnd c ∧ E.toDispatchParams.tokenToRank s t d = Bool.true).card := by
    rw [Finset.card_eq_sum_ones, ← Finset.sum_filter]
    symm
    refine Finset.sum_bij (fun (t : Fin E.numTokens) _ => t.val) ?_ ?_ ?_ ?_
    · intro t ht
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht
      simp only [Finset.mem_filter, Finset.mem_Ico]
      refine ⟨⟨ht.1, ht.2.1⟩, ?_⟩
      rw [hTok s t d, readBoolCell_of_bool, ht.2.2]
    · intro t₁ _ t₂ _ heq
      exact Fin.ext heq
    · intro n hn
      simp only [Finset.mem_filter, Finset.mem_Ico] at hn
      have hnLt : n < E.numTokens := lt_of_lt_of_le hn.1.2 hEndLe
      refine ⟨⟨n, hnLt⟩, ?_, rfl⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      refine ⟨hn.1.1, hn.1.2, ?_⟩
      have hb := hn.2
      rw [hTok s ⟨n, hnLt⟩ d, readBoolCell_of_bool] at hb
      simpa using hb
    · intro _ _; rfl
  rw [hSumEq]
  -- Relate `Finset.univ.filter` card to `(E.chRouteTokens c s d).length`
  unfold ExtendedDispatchParams.chRouteLen ExtendedDispatchParams.chRouteTokens
    ExtendedDispatchParams.chSliceTokens
  rw [List.filter_filter]
  have hLenCard : ∀ (p : Fin E.numTokens → Bool),
      ((List.finRange E.numTokens).filter p).length =
      (Finset.univ.filter fun t : Fin E.numTokens => p t = Bool.true).card := by
    intro p
    have hnd : ((List.finRange E.numTokens).filter p).Nodup := (List.nodup_finRange _).filter _
    rw [← List.toFinset_card_of_nodup hnd]
    congr 1
    ext t
    simp
  rw [hLenCard]
  congr 1
  ext t
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨fun ⟨h1, h2, h3⟩ => ⟨h3, h1, h2⟩, fun ⟨h3, h1, h2⟩ => ⟨h1, h2, h3⟩⟩

theorem memK23ChPrefixSum_eq_chEndOffset (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ₀.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))
    (c : Fin E.numChannels) (s d : Fin E.numRanks) :
    memK23ChPrefixSum σ₀ E.numChannels E.numTokens s.val d.val c.val = E.chEndOffset c s d := by
  unfold memK23ChPrefixSum ExtendedDispatchParams.chEndOffset ExtendedDispatchParams.chStartOffset
  rw [Finset.sum_range_succ, memK23ChCount_eq_chRouteLen E σ₀ hTok c s d]
  congr 1
  symm
  refine Finset.sum_bij (fun (c' : Fin E.numChannels) _ => c'.val) ?_ ?_ ?_ ?_
  · intro c' hc'
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def] at hc'
    exact Finset.mem_range.mpr hc'
  · intro c₁ _ c₂ _ heq; exact Fin.ext heq
  · intro n hn
    have hlt : n < c.val := Finset.mem_range.mp hn
    refine ⟨⟨n, lt_trans hlt c.isLt⟩, ?_, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def]
    exact hlt
  · intro c' _
    exact (memK23ChCount_eq_chRouteLen E σ₀ hTok c' s d).symm

theorem memK23RankPrefixSum_eq_endOffset (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hNum : ∀ (s d : Fin E.numRanks),
      σ₀.cell (numTokensPerRankAddr s.val d.val) = .of .nat (E.toDispatchParams.routeLen s d))
    (s d : Fin E.numRanks) :
    memK23RankPrefixSum σ₀ s.val d.val = E.toDispatchParams.endOffset s d := by
  unfold memK23RankPrefixSum DispatchParams.endOffset DispatchParams.startOffset
  rw [Finset.sum_range_succ, hNum s d]
  simp only [MemCell.readAs_of_same, Option.getD_some]
  congr 1
  symm
  refine Finset.sum_bij (fun (s' : Fin E.numRanks) _ => s'.val) ?_ ?_ ?_ ?_
  · intro s' hs'
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def] at hs'
    exact Finset.mem_range.mpr hs'
  · intro s₁ _ s₂ _ heq; exact Fin.ext heq
  · intro n hn
    have hlt : n < s.val := Finset.mem_range.mp hn
    refine ⟨⟨n, lt_trans hlt s.isLt⟩, ?_, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def]
    exact hlt
  · intro s' _
    rw [hNum s' d]
    simp [MemCell.readAs_of_same]

/-! ### 1.2 Structural Invariants, `SoundLaunch`, `NoFault`, `DRF`, `Completes`, `ImplementsAll` -/

private theorem memRoutedExtK23_singleton (numRanks numChannels numTokens : Nat)
    (droppedExitAcquire droppedChBarrier : Bool) :
    SingletonLaunch (memRoutedExtK23LaunchWith numRanks numChannels numTokens droppedExitAcquire droppedChBarrier) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    dsimp only [memRoutedExtK23LaunchWith] at hnx
    cases hr : notifyRank? numRanks a with
    | some r =>
      have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
      simp only [hr] at hnx
      cases pc <;> simp only [memK23Block0Next] at hnx
      all_goals
        first
        | (cases hnx; try exact ⟨ha.symm, rfl, fun _ h => by cases h⟩)
        | (split at hnx <;> (cases hnx; try exact ⟨ha.symm, rfl, fun _ h => by cases h⟩))
    | none =>
      simp only [hr] at hnx
      cases hc : chPrefixCoords? numRanks numChannels a with
      | none => simp [hc] at hnx
      | some triple =>
        rcases triple with ⟨s, d, c⟩
        have ha : a = chPrefixAgent s.val d.val c.val := chPrefixCoords?_eq_some_iff.mp hc
        simp only [hc] at hnx
        cases pc <;> simp only [memK23Block1Next] at hnx
        all_goals
          first
          | (cases hnx; try exact ⟨ha.symm, rfl, fun _ h => by cases h⟩)
          | (split at hnx <;> (cases hnx; try exact ⟨ha.symm, rfl, fun _ h => by cases h⟩))
  grid a ct hstart hcta := by
    dsimp only [memRoutedExtK23LaunchWith] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | some r =>
      have ha := notifyRank?_eq_some_iff.mp hr; subst ha
      simp [notifyAgent, Agent.cta?] at hcta; subst hcta; rfl
    | none =>
      simp only [hr] at hstart
      cases hc : chPrefixCoords? numRanks numChannels a with
      | none => simp [hc] at hstart
      | some triple =>
        rcases triple with ⟨s, d, c⟩
        have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
        simp [chPrefixAgent, chPrefixCta, Agent.cta?] at hcta; subst hcta; rfl
  cells_eq := rfl

/-- Barrier progress stage (`0..4`) for block 0's `T.barrier_blocks` (`notifyBarrierCounter`). -/
private def memK23B0BarStage : MemK23PC → Nat
  | .b0LdNumTok _ => 0
  | .b0StPerRank _ _ => 0
  | .b0Bar1Arrive => 0
  | .b0Bar1Wait => 1
  | .b0LdPrefix _ _ => 2
  | .b0StPrefix _ _ => 2
  | .b0ZeroCtrl _ => 2
  | .b0Bar2Arrive => 2
  | .b0Bar2Wait => 3
  | _ => 4

/-- Barrier progress stage (`0..2`) for `bx = 1..numRanks`'s CTA `T.sync_threads()`
(`chPrefixBarCounter s d`). -/
private def memK23B1BarStage (droppedChBarrier : Bool) : MemK23PC → Nat
  | .b1LdTok _ _ => 0
  | .b1StCount _ => 0
  | .b1BarArrive _ => 0
  | .b1BarWait _ => 1
  | .b1PrefixLd _ _ => if droppedChBarrier then 0 else 2
  | .b1PrefixSt _ _ => if droppedChBarrier then 0 else 2
  | .done => if droppedChBarrier then 0 else 2
  | _ => 0

/-- Valid PC predicate for block 0 (`bx == 0`). -/
private def MemK23B0Valid (numRanks numChannels : Nat) : MemK23PC → Prop
  | .b0LdNumTok peer => peer < numRanks
  | .b0StPerRank peer _ => peer < numRanks
  | .b0Bar1Arrive => True
  | .b0Bar1Wait => True
  | .b0LdPrefix src _ => src < numRanks
  | .b0StPrefix src _ => src < numRanks
  | .b0ZeroCtrl idx => idx < 4 * numChannels * numRanks
  | .b0Bar2Arrive => True
  | .b0Bar2Wait => True
  | .done => True
  | _ => False

/-- Valid PC predicate for block `bx = 1..numRanks` thread `(s, d, c)`. -/
private def MemK23B1Valid (numChannels numTokens : Nat) (dC : Bool) (c : Fin numChannels) : MemK23PC → Prop
  | .b1LdTok t _ => k23TokenStart numChannels numTokens c.val ≤ t ∧ t < k23TokenEnd numChannels numTokens c.val
  | .b1StCount _ => True
  | .b1BarArrive _ => dC = Bool.false
  | .b1BarWait _ => dC = Bool.false
  | .b1PrefixLd i _ => c.val = 0 ∧ 1 ≤ i ∧ i < numChannels
  | .b1PrefixSt i _ => c.val = 0 ∧ 1 ≤ i ∧ i < numChannels
  | .done => True
  | _ => False

/-- Filter a trace to barrier events (bumps/waits on barrier counters) emitted by `who`. -/
private def actorBarTrace (who : Agent) (tr : Trace) : Trace :=
  tr.filter fun x =>
    decide (x.1 = who) &&
      match x.2 with
      | .bump b => match b.counter with | .phase .. | .rendezvous .. => Bool.true | _ => Bool.false
      | .wait c _ _ _ => match c with | .phase .. | .rendezvous .. => Bool.true | _ => Bool.false
      | .complete t =>
        match t.completion with
        | some b => match b.counter with | .phase .. | .rendezvous .. => Bool.true | _ => Bool.false
        | none => Bool.false
      | _ => Bool.false

private theorem actorBarTrace_append (who : Agent) (t₁ t₂ : Trace) :
    actorBarTrace who (t₁ ++ t₂) = actorBarTrace who t₁ ++ actorBarTrace who t₂ := by
  simp [actorBarTrace, List.filter_append]

private theorem actorBarTrace_singleton_ne {who a : Agent} (h : a ≠ who) (e : Event) :
    actorBarTrace who [(a, e)] = [] := by
  simp [actorBarTrace, h]

private theorem actorBarTrace_singleton_nonbar (who : Agent) (e : Event)
    (hnb : ∀ b, e.bump? = some b → ¬ b.counter.IsBarrier)
    (hnw : ∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier) :
    actorBarTrace who [(who, e)] = [] := by
  cases e with
  | access _ _ _ | fence _ | initiate _ => simp [actorBarTrace]
  | complete t =>
    cases ht : t.completion with
    | none => simp [actorBarTrace, ht]
    | some b =>
      have hb := hnb b (by simp [Event.bump?, ht])
      cases hc : b.counter with
      | phase _ _ | rendezvous _ => exfalso; exact hb (by simp [hc, Counter.IsBarrier])
      | word _ | delivered _ => simp [actorBarTrace, ht, hc]
  | bump b =>
    have hb := hnb b rfl
    cases hc : b.counter with
    | phase _ _ => exfalso; exact hb (by simp [hc, Counter.IsBarrier])
    | rendezvous _ => exfalso; exact hb (by simp [hc, Counter.IsBarrier])
    | word _ => simp [actorBarTrace, hc]
    | delivered _ => simp [actorBarTrace, hc]
  | wait c cmp n m =>
    have hw := hnw c cmp n m rfl
    cases c with
    | phase _ _ => exfalso; exact hw (by simp [Counter.IsBarrier])
    | rendezvous _ => exfalso; exact hw (by simp [Counter.IsBarrier])
    | word _ => simp [actorBarTrace]
    | delivered _ => simp [actorBarTrace]

private theorem actorBarTrace_singleton_bar (who : Agent) (e : Event)
    (hbar : (∃ b, e = .bump b ∧ b.counter.IsBarrier) ∨
      (∃ c cmp n m, e = .wait c cmp n m ∧ c.IsBarrier)) :
    actorBarTrace who [(who, e)] = [(who, e)] := by
  rcases hbar with ⟨b, rfl, hb⟩ | ⟨c, cmp, n, m, rfl, hc⟩
  · cases hbc : b.counter with
    | phase _ _ | rendezvous _ => simp [actorBarTrace, hbc]
    | word _ | delivered _ => simp [hbc, Counter.IsBarrier] at hb
  · cases c with
    | phase _ _ | rendezvous _ => simp [actorBarTrace]
    | word _ | delivered _ => simp [Counter.IsBarrier] at hc

/-- Expected 1-round CTA barrier trace prefix for `chPrefixAgent s d c` at stage `st ∈ 0..2`. -/
private def expectedOneRoundCtaBar (numChannels s d : Nat) (who : Agent) (st : Nat) : Trace :=
  [(who, .bump ⟨chPrefixBarCounter s d, .add, 1, .atomic .cta .release⟩),
   (who, .wait (chPrefixBarCounter s d) .ge (1 * numChannels) (.atomic .cta .acquire))].take st

/-- Structural invariant for `memRoutedExtK23LaunchWith`: tracks per-agent PC validity, exact
barrier traces (2-round rendezvous for `bx == 0`, 1-round CTA phase for `bx = 1..numRanks`),
history event ownership/access/barrier-kind properties, and frame preservation outside
`IsMemK23WrittenRegion`. -/
private def MemK23StructInv (numRanks numChannels numTokens : Nat)
    (dE dC : Bool) (σ₀ : DistState) (f : Config MemK23PC) : Prop :=
  -- 1. Inactive agents stay `none`
  (∀ a, notifyRank? numRanks a = none → chPrefixCoords? numRanks numChannels a = none → f.pc a = none) ∧
  -- 2. Block 0 (`bx == 0`) PC validity & exact 2-round barrier trace
  (∀ r : Fin numRanks,
    match f.pc (notifyAgent r) with
    | none => actorBarTrace (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks (memK23ExitMode dE) (notifyAgent r) 4
    | some (.ready pc) => MemK23B0Valid numRanks numChannels pc ∧
        actorBarTrace (notifyAgent r) f.trace =
          expectedTwoRoundBar numRanks (memK23ExitMode dE) (notifyAgent r) (memK23B0BarStage pc)
    | some (.waiting h t k) => ∃ pc,
        memK23Block0Next numRanks numChannels dE r pc = .emitGroup h t k ∧
        MemK23B0Valid numRanks numChannels pc ∧
        actorBarTrace (notifyAgent r) f.trace =
          expectedTwoRoundBar numRanks (memK23ExitMode dE) (notifyAgent r) (memK23B0BarStage pc)) ∧
  -- 3. Blocks `bx = 1..numRanks` PC validity & exact 1-round CTA barrier trace
  (∀ (s d : Fin numRanks) (c : Fin numChannels),
    match f.pc (chPrefixAgent s.val d.val c.val) with
    | none => actorBarTrace (chPrefixAgent s.val d.val c.val) f.trace =
        expectedOneRoundCtaBar numChannels s.val d.val (chPrefixAgent s.val d.val c.val)
          (if dC then 0 else 2)
    | some (.ready pc) => MemK23B1Valid numChannels numTokens dC c pc ∧
        actorBarTrace (chPrefixAgent s.val d.val c.val) f.trace =
          expectedOneRoundCtaBar numChannels s.val d.val (chPrefixAgent s.val d.val c.val)
            (memK23B1BarStage dC pc)
    | some (.waiting h t k) => ∃ pc,
        memK23Block1Next numRanks numChannels numTokens dC s d c pc = .emitGroup h t k ∧
        MemK23B1Valid numChannels numTokens dC c pc ∧
        actorBarTrace (chPrefixAgent s.val d.val c.val) f.trace =
          expectedOneRoundCtaBar numChannels s.val d.val (chPrefixAgent s.val d.val c.val)
            (memK23B1BarStage dC pc)) ∧
  -- 4. History event classification (barrier discipline + access ownership + read-only regions)
  (∀ (i : Nat) (o : Occurrence) (a : Agent) (e : Event),
    f.history[i]? = some o → o.event? = some (a, e) →
    (∃ r : Fin numRanks, a = notifyAgent r ∧
      (∀ b, e.bump? = some b → e = .bump b ∧ b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
      (∀ c cmp n m, e = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = memK23ExitMode dE) ∧
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ ak p m, (ak, p, m) ∈ e.accesses → m = .plain ∧
        ((ak = .load ∧ ∃ peer, peer < numRanks ∧ p = numTokensPerRankAddr r.val peer) ∨
         (ak = .store ∧ ∃ peer, peer < numRanks ∧ p = perRankBufAddr r.val peer) ∨
         (ak = .load ∧ ∃ src, src < numRanks ∧ p = perRankBufAddr src r.val) ∨
         (ak = .store ∧ ∃ src, src < numRanks ∧ p = rankPrefixAddr src r.val) ∨
         (ak = .store ∧ ∃ c s slot, p = extCtrlAddr c s r.val slot)))) ∨
    (∃ (s d : Fin numRanks) (c : Fin numChannels), a = chPrefixAgent s.val d.val c.val ∧
      (∀ b, e.bump? = some b → dC = Bool.false ∧ e = .bump b ∧
        b = ⟨chPrefixBarCounter s.val d.val, .add, 1, .atomic .cta .release⟩) ∧
      (∀ ctr cmp n m, e = .wait ctr cmp n m → dC = Bool.false ∧
        ctr = chPrefixBarCounter s.val d.val ∧ cmp = .ge ∧ n = 1 * numChannels ∧ m = .atomic .cta .acquire) ∧
      (∀ ctr m, e.releaseOf? = some (ctr, m) → ¬ ctr.IsBarrier → m = .plain) ∧
      (∀ ak p m, (ak, p, m) ∈ e.accesses → m = .plain ∧
        ((ak = .load ∧ ∃ t, p = isTokenInRankAddr s.val t d.val) ∨
         (ak = .store ∧ p = chPrefixAddr s.val d.val c.val) ∨
         (c.val = 0 ∧ ∃ i, 1 ≤ i ∧ i < numChannels ∧ p = chPrefixAddr s.val d.val i))))) ∧
  -- 5. Frame preservation outside `IsMemK23WrittenRegion`
  (∀ p, ¬ IsMemK23WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

/-- Classification of every event emitted by `memK23Block0Next`. -/
private theorem memK23Block0Next_emit_props {numRanks numChannels : Nat} {dE : Bool}
    {r : Fin numRanks} {pc : MemK23PC} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → MemK23PC}
    (hval : MemK23B0Valid numRanks numChannels pc)
    (hnx : memK23Block0Next numRanks numChannels dE r pc = .emitGroup h t k) :
    (∀ b, h.event.bump? = some b → h.event = .bump b ∧ b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → c = notifyBarrierCounter ∧ cmp = .ge ∧ m = memK23ExitMode dE) ∧
    (∀ c m, h.event.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
    (∀ ak p m, (ak, p, m) ∈ h.event.accesses → m = .plain ∧
      ((ak = .load ∧ ∃ peer, peer < numRanks ∧ p = numTokensPerRankAddr r.val peer) ∨
       (ak = .store ∧ ∃ peer, peer < numRanks ∧ p = perRankBufAddr r.val peer) ∨
       (ak = .load ∧ ∃ src, src < numRanks ∧ p = perRankBufAddr src r.val) ∨
       (ak = .store ∧ ∃ src, src < numRanks ∧ p = rankPrefixAddr src r.val) ∨
       (ak = .store ∧ ∃ c s slot, p = extCtrlAddr c s r.val slot))) ∧
    (∀ p m, (AccessKind.store, p, m) ∈ h.event.accesses → IsMemK23WrittenRegion p.region) := by
  cases pc with
  | b0LdNumTok peer =>
    dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw), (by intro _ _ hr _; cases hr),
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inl ⟨rfl, _, hval, rfl⟩⟩,
      fun p m hm => by simp [Event.accesses] at hm⟩
  | b0StPerRank peer cnt =>
    dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw),
      fun c m hr _ => by simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr; exact hr.2.symm,
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inl ⟨rfl, _, hval, rfl⟩)⟩,
      fun p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨-, rfl, -⟩; exact Or.inr (Or.inl rfl)⟩
  | b0Bar1Arrive | b0Bar2Arrive =>
    simp only [memK23Block0Next] at hnx; cases hnx
    refine ⟨fun b hb => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact ⟨rfl, rfl⟩,
      (by intro _ _ _ _ hw; cases hw),
      fun c m hr hnb => by simp only [Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at hr; rcases hr with ⟨rfl, -⟩; exact absurd (show Counter.IsBarrier notifyBarrierCounter from trivial) hnb,
      fun ak p m hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm,
      fun p m hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm⟩
  | b0Bar1Wait | b0Bar2Wait =>
    simp only [memK23Block0Next] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb),
      fun c cmp n m hw => by cases hw; exact ⟨rfl, rfl, rfl⟩,
      (by intro _ _ hr _; cases hr),
      fun ak p m hm => by simp [Event.accesses, notifyBarrierCounter] at hm,
      fun p m hm => by simp [Event.accesses, notifyBarrierCounter] at hm⟩
  | b0LdPrefix src acc =>
    dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw), (by intro _ _ hr _; cases hr),
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨rfl, _, hval, rfl⟩))⟩,
      fun p m hm => by simp [Event.accesses] at hm⟩
  | b0StPrefix src acc =>
    dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw),
      fun c m hr _ => by simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr; exact hr.2.symm,
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, _, hval, rfl⟩)))⟩,
      fun p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨-, rfl, -⟩; exact Or.inr (Or.inr (Or.inl rfl))⟩
  | b0ZeroCtrl idx =>
    dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw),
      fun c m hr _ => by simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr; exact hr.2.symm,
      fun ak p m hm => by
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        rcases hm with ⟨rfl, rfl, rfl⟩
        refine ⟨rfl, Or.inr (Or.inr (Or.inr ?_))⟩
        exact Or.inr ⟨rfl, _, _, _, rfl⟩,
      fun p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨-, rfl, -⟩; exact Or.inl (extCtrlAddr_region _ _ _ _)⟩
  | _ => simp [memK23Block0Next] at hnx

/-- Classification of every event emitted by `memK23Block1Next`. -/
private theorem memK23Block1Next_emit_props {numRanks numChannels numTokens : Nat} {dC : Bool}
    {s d : Fin numRanks} {c : Fin numChannels} {pc : MemK23PC} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → MemK23PC}
    (hval : MemK23B1Valid numChannels numTokens dC c pc)
    (hnx : memK23Block1Next numRanks numChannels numTokens dC s d c pc = .emitGroup h t k) :
    (∀ b, h.event.bump? = some b → dC = Bool.false ∧ h.event = .bump b ∧
      b = ⟨chPrefixBarCounter s.val d.val, .add, 1, .atomic .cta .release⟩) ∧
    (∀ ctr cmp n m, h.event = .wait ctr cmp n m → dC = Bool.false ∧
      ctr = chPrefixBarCounter s.val d.val ∧ cmp = .ge ∧ n = 1 * numChannels ∧ m = .atomic .cta .acquire) ∧
    (∀ ctr m, h.event.releaseOf? = some (ctr, m) → ¬ ctr.IsBarrier → m = .plain) ∧
    (∀ ak p m, (ak, p, m) ∈ h.event.accesses → m = .plain ∧
      ((ak = .load ∧ ∃ tok, p = isTokenInRankAddr s.val tok d.val) ∨
       (ak = .store ∧ p = chPrefixAddr s.val d.val c.val) ∨
       (c.val = 0 ∧ ∃ i, 1 ≤ i ∧ i < numChannels ∧ p = chPrefixAddr s.val d.val i))) ∧
    (∀ p m, (AccessKind.store, p, m) ∈ h.event.accesses → IsMemK23WrittenRegion p.region) := by
  cases pc with
  | b1LdTok tok acc =>
    dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw), (by intro _ _ hr _; cases hr),
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inl ⟨rfl, _, rfl⟩⟩,
      fun p m hm => by simp [Event.accesses] at hm⟩
  | b1StCount cnt =>
    simp only [memK23Block1Next] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw),
      fun ctr m hr _ => by simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr; exact hr.2.symm,
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩,
      fun p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨-, rfl, -⟩; exact Or.inr (Or.inr (Or.inr rfl))⟩
  | b1BarArrive cnt =>
    dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next] at hnx; cases hnx
    refine ⟨fun b hb => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact ⟨hval, rfl, rfl⟩,
      (by intro _ _ _ _ hw; cases hw),
      fun ctr m hr hnb => by simp only [Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at hr; rcases hr with ⟨rfl, -⟩; exact absurd (show Counter.IsBarrier (chPrefixBarCounter s.val d.val) from trivial) hnb,
      fun ak p m hm => by simp [Event.accesses, Bump.accesses, chPrefixBarCounter] at hm,
      fun p m hm => by simp [Event.accesses, Bump.accesses, chPrefixBarCounter] at hm⟩
  | b1BarWait cnt =>
    dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb),
      fun ctr cmp n m hw => by cases hw; exact ⟨hval, rfl, rfl, rfl, rfl⟩,
      (by intro _ _ hr _; cases hr),
      fun ak p m hm => by simp [Event.accesses, chPrefixBarCounter] at hm,
      fun p m hm => by simp [Event.accesses, chPrefixBarCounter] at hm⟩
  | b1PrefixLd i acc =>
    dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2.2, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw), (by intro _ _ hr _; cases hr),
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr ⟨hval.1, _, hval.2.1, hval.2.2, rfl⟩)⟩,
      fun p m hm => by simp [Event.accesses] at hm⟩
  | b1PrefixSt i acc =>
    dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2.2, ↓reduceIte] at hnx; cases hnx
    refine ⟨(by intro b hb; cases hb), (by intro _ _ _ _ hw; cases hw),
      fun ctr m hr _ => by simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr; exact hr.2.symm,
      fun ak p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr ⟨hval.1, _, hval.2.1, hval.2.2, rfl⟩)⟩,
      fun p m hm => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨-, rfl, -⟩; exact Or.inr (Or.inr (Or.inr rfl))⟩
  | _ => simp [memK23Block1Next] at hnx

private theorem memK23StructInv_of_run (numRanks numChannels numTokens : Nat)
    (dE dC : Bool) (σ₀ : DistState) {sched : Schedule} {f : Config MemK23PC}
    (run : Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
      ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched f) :
    MemK23StructInv numRanks numChannels numTokens dE dC σ₀ f := by
  let l := memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens dE dC
  refine Run.induction_snoc (MemK23StructInv numRanks numChannels numTokens dE dC σ₀) ?_ ?_ run
  · refine ⟨?_, ?_, ?_, ?_, fun _ _ => rfl⟩
    · intro a hnr hch; simp [memRoutedExtK23LaunchWith, Launch.initial, hnr, hch]
    · intro r
      simp only [memRoutedExtK23LaunchWith, Launch.initial, notifyRank?_notifyAgent,
        Machine.trace, List.filterMap_nil, actorBarTrace, List.filter_nil,
        MemK23B0Valid, memK23B0BarStage, expectedTwoRoundBar]
      exact ⟨Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt, rfl⟩
    · intro s d c
      have hnr0 : notifyRank? numRanks (chPrefixAgent s.val d.val c.val) = none := by
        cases h : notifyRank? numRanks (chPrefixAgent s.val d.val c.val) with
        | none => rfl
        | some r => exact absurd (notifyRank?_eq_some_iff.mp h) (chPrefixAgent_ne_notifyAgent _ _ _ r)
      simp only [memRoutedExtK23LaunchWith, Launch.initial, hnr0, chPrefixCoords?_chPrefixAgent,
        Machine.trace, List.filterMap_nil, actorBarTrace, List.filter_nil, memK23Block1StartPC]
      by_cases hlt : k23TokenStart numChannels numTokens c.val < k23TokenEnd numChannels numTokens c.val
      · simp only [hlt, ↓reduceIte, Option.map_some]
        exact ⟨⟨Nat.le_refl _, hlt⟩, rfl⟩
      · simp only [hlt, ↓reduceIte, Option.map_some]
        exact ⟨trivial, rfl⟩
    · intro i o a e ho; simp [Launch.initial] at ho
  · intro cs s u ch r_s ⟨hnone, hb0, hb1, hhist, hframe⟩ mv
    have hsl := sl.run_invariants r_s
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      have htr : ({ s with
          history := s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)],
          pc := Function.update s.pc a ((l.program a).next pc s.mem).cursor } : Config MemK23PC).trace =
          s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨?_, ?_, ?_, ?_, hframe⟩
      · intro b hnr hch
        dsimp only
        by_cases hba : b = a
        · subst hba; rw [hnone b hnr hch] at atPC; cases atPC
        · rw [Function.update_of_ne hba]; exact hnone b hnr hch
      · intro r
        dsimp only
        rw [htr]
        by_cases ha : notifyAgent r = a
        · subst ha
          have hsr := hb0 r; rw [atPC] at hsr
          rcases hsr with ⟨hval, hbar⟩
          simp only [Function.update_self, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent]
          cases hnx : memK23Block0Next numRanks numChannels dE r pc with
          | finish =>
            simp only [Next.cursor]
            cases pc <;> dsimp only [MemK23B0Valid] at hval <;>
              simp only [memK23Block0Next] at hnx
            all_goals first | exact hbar | (rw [if_pos hval] at hnx; cases hnx) | cases hnx
          | emitGroup h0 t0 k0 =>
            simp only [Next.cursor]
            exact ⟨pc, hnx, hval, hbar⟩
        · rw [Function.update_of_ne ha]; exact hb0 r
      · intro sr dr cr
        dsimp only
        rw [htr]
        by_cases ha : chPrefixAgent sr.val dr.val cr.val = a
        · subst ha
          have hsr := hb1 sr dr cr; rw [atPC] at hsr
          rcases hsr with ⟨hval, hbar⟩
          have hnr0 : notifyRank? numRanks (chPrefixAgent sr.val dr.val cr.val) = none := by
            cases h : notifyRank? numRanks (chPrefixAgent sr.val dr.val cr.val) with
            | none => rfl
            | some r => exact absurd (notifyRank?_eq_some_iff.mp h) (chPrefixAgent_ne_notifyAgent _ _ _ r)
          simp only [Function.update_self, memRoutedExtK23LaunchWith, hnr0, chPrefixCoords?_chPrefixAgent]
          cases hnx : memK23Block1Next numRanks numChannels numTokens dC sr dr cr pc with
          | finish =>
            simp only [Next.cursor]
            cases pc <;> dsimp only [MemK23B1Valid] at hval <;>
              simp only [memK23Block1Next] at hnx
            all_goals first
              | exact hbar
              | (rw [if_pos hval.2] at hnx; cases hnx)
              | cases hnx
          | emitGroup h0 t0 k0 =>
            simp only [Next.cursor]
            exact ⟨pc, hnx, hval, hbar⟩
        · rw [Function.update_of_ne ha]; exact hb1 sr dr cr
      · intro i o a' e ho heo
        dsimp only at ho
        by_cases hi : i < s.history.length
        · rw [List.getElem?_append_left hi] at ho
          exact hhist i o a' e ho heo
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at ho
          cases hd : i - s.history.length with
          | zero => rw [hd] at ho; simp at ho; subst ho; simp [Occurrence.event?] at heo
          | succ m => rw [hd] at ho; simp at ho
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, hni⟩ := hsl.2.2.2 a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have htr : ({
            mem := mem
            history := s.history ++ [.issued a h']
            pending := pend
            pc := Function.update s.pc a (some (.ready (k' [v_f]))) } : Config MemK23PC).trace =
            s.trace ++ [(a, h'.event)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
        have hmem_pres : ∀ p, (∀ m, (AccessKind.store, p, m) ∉ h'.event.accesses) →
            mem.cell p = s.mem.cell p := by
          intro p hns
          cases hfire with
          | load => rfl
          | store _ p' m' _ =>
            have hne : p ≠ p' := fun heq => hns m' (by subst heq; simp [Event.accesses])
            simp [memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes,
              DistState.putCell, hne]
          | update =>
            exfalso
            cases hr : notifyRank? numRanks a with
            | some r =>
              have ha := notifyRank?_eq_some_iff.mp hr; subst ha
              have hsr := hb0 r; rw [atPC] at hsr
              obtain ⟨pc, hnx, -, -⟩ := hsr
              cases pc <;> simp only [memK23Block0Next] at hnx
              all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
            | none =>
              cases hc : chPrefixCoords? numRanks numChannels a with
              | none => rw [hnone a hr hc] at atPC; cases atPC
              | some triple =>
                rcases triple with ⟨sr, dr, cr⟩
                have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
                have hsr := hb1 sr dr cr; rw [atPC] at hsr
                obtain ⟨pc, hnx, -, -⟩ := hsr
                cases pc <;> simp only [memK23Block1Next] at hnx
                all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
          | fence => rfl
          | wait => rfl
          | bump _ b _ _ =>
            cases b with | mk bc bop bamt bm =>
            cases bc with
            | phase _ _ | rendezvous _ | delivered _ => rfl
            | word p' =>
              exfalso
              cases hr : notifyRank? numRanks a with
              | some r =>
                have ha := notifyRank?_eq_some_iff.mp hr; subst ha
                have hsr := hb0 r; rw [atPC] at hsr
                obtain ⟨pc, hnx, -, -⟩ := hsr
                cases pc <;> simp only [memK23Block0Next, notifyBarrierCounter] at hnx
                all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
              | none =>
                cases hc : chPrefixCoords? numRanks numChannels a with
                | none => rw [hnone a hr hc] at atPC; cases atPC
                | some triple =>
                  rcases triple with ⟨sr, dr, cr⟩
                  have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
                  have hsr := hb1 sr dr cr; rw [atPC] at hsr
                  obtain ⟨pc, hnx, -, -⟩ := hsr
                  cases pc <;> simp only [memK23Block1Next, chPrefixBarCounter] at hnx
                  all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
          | discardAdd =>
            exfalso
            cases hr : notifyRank? numRanks a with
            | some r =>
              have ha := notifyRank?_eq_some_iff.mp hr; subst ha
              have hsr := hb0 r; rw [atPC] at hsr
              obtain ⟨pc, hnx, -, -⟩ := hsr
              cases pc <;> simp only [memK23Block0Next] at hnx
              all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
            | none =>
              cases hc : chPrefixCoords? numRanks numChannels a with
              | none => rw [hnone a hr hc] at atPC; cases atPC
              | some triple =>
                rcases triple with ⟨sr, dr, cr⟩
                have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
                have hsr := hb1 sr dr cr; rw [atPC] at hsr
                obtain ⟨pc, hnx, -, -⟩ := hsr
                cases pc <;> simp only [memK23Block1Next] at hnx
                all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
          | initiate => exact absurd rfl (hni _)
        cases hr : notifyRank? numRanks a with
        | some r =>
          have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hr
          subst ha
          have hsr := hb0 r; rw [atPC] at hsr
          obtain ⟨pc, hnx, hval, hbar⟩ := hsr
          obtain ⟨hb_p, hw_p, hrel_p, hacc_p, hwr_p⟩ := memK23Block0Next_emit_props hval hnx
          refine ⟨?_, ?_, ?_, ?_, fun p hnot => (hmem_pres p (fun m hm => hnot (hwr_p p m hm))).trans (hframe p hnot)⟩
          · intro b hnr hch
            dsimp only
            rw [Function.update_of_ne (fun heq => by subst heq; simp [notifyRank?_notifyAgent] at hnr)]
            exact hnone b hnr hch
          · intro r'
            dsimp only
            rw [htr, actorBarTrace_append]
            by_cases hrr : r' = r
            · subst hrr; simp only [Function.update_self]
              cases pc with
              | b0LdNumTok peer =>
                dsimp only [MemK23B0Valid] at hval
                simp only [memK23Block0Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                  List.append_nil]
                exact ⟨hval, hbar⟩
              | b0StPerRank peer cnt =>
                dsimp only [MemK23B0Valid] at hval
                simp only [memK23Block0Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                  List.append_nil]
                by_cases hlt : peer + 1 < numRanks
                · rw [if_pos hlt]; exact ⟨hlt, hbar⟩
                · rw [if_neg hlt]; exact ⟨trivial, hbar⟩
              | b0Bar1Arrive =>
                simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_bar _ _ (Or.inl ⟨⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, rfl, by simp [notifyBarrierCounter, Counter.IsBarrier]⟩)]
                refine ⟨trivial, ?_⟩
                rw [hbar]; rfl
              | b0Bar1Wait =>
                simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_bar _ _ (Or.inr ⟨notifyBarrierCounter, .ge, 1 * numRanks, memK23ExitMode dE, rfl, by simp [notifyBarrierCounter, Counter.IsBarrier]⟩)]
                refine ⟨Nat.lt_of_le_of_lt (Nat.zero_le _) r'.isLt, ?_⟩
                rw [hbar]; rfl
              | b0LdPrefix src acc =>
                dsimp only [MemK23B0Valid] at hval
                simp only [memK23Block0Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                  List.append_nil]
                exact ⟨hval, hbar⟩
              | b0StPrefix src acc =>
                dsimp only [MemK23B0Valid] at hval
                simp only [memK23Block0Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                  List.append_nil]
                by_cases h1 : src + 1 < numRanks
                · rw [if_pos h1]; exact ⟨h1, hbar⟩
                · rw [if_neg h1]
                  by_cases h2 : 0 < numChannels
                  · rw [if_pos h2]
                    exact ⟨Nat.mul_pos (Nat.mul_pos (by decide) h2) (Nat.lt_of_le_of_lt (Nat.zero_le _) r'.isLt), hbar⟩
                  · rw [if_neg h2]; exact ⟨trivial, hbar⟩
              | b0ZeroCtrl idx =>
                dsimp only [MemK23B0Valid] at hval
                simp only [memK23Block0Next, hval, ↓reduceIte, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                  List.append_nil]
                by_cases hlt : idx + 1 < 4 * numChannels * numRanks
                · rw [if_pos hlt]; exact ⟨hlt, hbar⟩
                · rw [if_neg hlt]; exact ⟨trivial, hbar⟩
              | b0Bar2Arrive =>
                simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_bar _ _ (Or.inl ⟨⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, rfl, by simp [notifyBarrierCounter, Counter.IsBarrier]⟩)]
                refine ⟨trivial, ?_⟩
                rw [hbar]; rfl
              | b0Bar2Wait =>
                simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx
                obtain ⟨rfl, -, rfl⟩ := hnx
                rw [actorBarTrace_singleton_bar _ _ (Or.inr ⟨notifyBarrierCounter, .ge, 2 * numRanks, memK23ExitMode dE, rfl, by simp [notifyBarrierCounter, Counter.IsBarrier]⟩)]
                refine ⟨trivial, ?_⟩
                rw [hbar]; rfl
              | _ => simp [memK23Block0Next] at hnx
            · have hne : notifyAgent r' ≠ notifyAgent r := fun h => hrr (notifyAgent_injective h)
              rw [Function.update_of_ne hne, actorBarTrace_singleton_ne (Ne.symm hne), List.append_nil]
              exact hb0 r'
          · intro sr dr cr
            dsimp only
            rw [htr, actorBarTrace_append,
              Function.update_of_ne (chPrefixAgent_ne_notifyAgent _ _ _ r),
              actorBarTrace_singleton_ne (Ne.symm (chPrefixAgent_ne_notifyAgent _ _ _ r)),
              List.append_nil]
            exact hb1 sr dr cr
          · intro i o a' e ho heo
            dsimp only at ho
            by_cases hi : i < s.history.length
            · rw [List.getElem?_append_left hi] at ho
              exact hhist i o a' e ho heo
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at ho
              cases hd : i - s.history.length with
              | succ m => rw [hd] at ho; simp at ho
              | zero =>
                rw [hd] at ho; simp at ho; subst ho
                simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
                rcases heo with ⟨rfl, rfl⟩
                rw [hact]
                exact Or.inl ⟨r, rfl, hb_p, hw_p, hrel_p, hacc_p⟩
        | none =>
          cases hc : chPrefixCoords? numRanks numChannels a with
          | none => rw [hnone a hr hc] at atPC; cases atPC
          | some triple =>
            rcases triple with ⟨sr, dr, cr⟩
            have ha : a = chPrefixAgent sr.val dr.val cr.val := chPrefixCoords?_eq_some_iff.mp hc
            subst ha
            have hsr := hb1 sr dr cr; rw [atPC] at hsr
            obtain ⟨pc, hnx, hval, hbar⟩ := hsr
            obtain ⟨hb_p, hw_p, hrel_p, hacc_p, hwr_p⟩ := memK23Block1Next_emit_props hval hnx
            refine ⟨?_, ?_, ?_, ?_, fun p hnot => (hmem_pres p (fun m hm => hnot (hwr_p p m hm))).trans (hframe p hnot)⟩
            · intro b hnr hch
              dsimp only
              rw [Function.update_of_ne (fun heq => by subst heq; simp [chPrefixCoords?_chPrefixAgent] at hch)]
              exact hnone b hnr hch
            · intro r'
              dsimp only
              rw [htr, actorBarTrace_append,
                Function.update_of_ne (Ne.symm (chPrefixAgent_ne_notifyAgent _ _ _ r')),
                actorBarTrace_singleton_ne (chPrefixAgent_ne_notifyAgent _ _ _ r'),
                List.append_nil]
              exact hb0 r'
            · intro sr' dr' cr'
              dsimp only
              rw [htr, actorBarTrace_append]
              by_cases heq : chPrefixAgent sr'.val dr'.val cr'.val = chPrefixAgent sr.val dr.val cr.val
              · obtain ⟨hs', hd', hc'⟩ := chPrefixAgent_inj heq
                have hsr' : sr' = sr := Fin.ext hs'
                have hdr' : dr' = dr := Fin.ext hd'
                have hcr' : cr' = cr := Fin.ext hc'
                subst hsr'; subst hdr'; subst hcr'
                simp only [Function.update_self]
                cases pc with
                | b1LdTok t acc =>
                  dsimp only [MemK23B1Valid] at hval
                  simp only [memK23Block1Next, hval.2, ↓reduceIte, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, -, rfl⟩ := hnx
                  rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                    List.append_nil]
                  dsimp only
                  by_cases hlt : t + 1 < k23TokenEnd numChannels numTokens cr'.val
                  · rw [if_pos hlt]; exact ⟨⟨by omega, hlt⟩, hbar⟩
                  · rw [if_neg hlt]; exact ⟨trivial, hbar⟩
                | b1StCount cnt =>
                  simp only [memK23Block1Next, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, -, rfl⟩ := hnx
                  rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                    List.append_nil]
                  cases dC
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    exact ⟨rfl, hbar⟩
                  · simp only [↓reduceIte]
                    by_cases h0 : cr'.val = 0 ∧ 1 < numChannels
                    · rw [if_pos h0]; exact ⟨⟨h0.1, Nat.le_refl _, h0.2⟩, hbar⟩
                    · rw [if_neg h0]; exact ⟨trivial, hbar⟩
                | b1BarArrive cnt =>
                  simp only [memK23Block1Next, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, -, rfl⟩ := hnx
                  rw [actorBarTrace_singleton_bar _ _ (Or.inl ⟨⟨chPrefixBarCounter sr'.val dr'.val, .add, 1, .atomic .cta .release⟩, rfl, by simp [chPrefixBarCounter, Counter.IsBarrier]⟩)]
                  refine ⟨hval, ?_⟩
                  rw [hbar]; rfl
                | b1BarWait cnt =>
                  simp only [memK23Block1Next, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, -, rfl⟩ := hnx
                  rw [actorBarTrace_singleton_bar _ _ (Or.inr ⟨chPrefixBarCounter sr'.val dr'.val, .ge, 1 * numChannels, .atomic .cta .acquire, rfl, by simp [chPrefixBarCounter, Counter.IsBarrier]⟩)]
                  have hdF : dC = Bool.false := hval
                  subst hdF
                  by_cases h0 : cr'.val = 0 ∧ 1 < numChannels
                  · rw [if_pos h0]; refine ⟨⟨h0.1, Nat.le_refl _, h0.2⟩, ?_⟩; rw [hbar]; rfl
                  · rw [if_neg h0]; refine ⟨trivial, ?_⟩; rw [hbar]; rfl
                | b1PrefixLd i acc =>
                  dsimp only [MemK23B1Valid] at hval
                  simp only [memK23Block1Next, hval.2.2, ↓reduceIte, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, -, rfl⟩ := hnx
                  rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                    List.append_nil]
                  exact ⟨hval, hbar⟩
                | b1PrefixSt i acc =>
                  dsimp only [MemK23B1Valid] at hval
                  simp only [memK23Block1Next, hval.2.2, ↓reduceIte, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, -, rfl⟩ := hnx
                  rw [actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ h; cases h),
                    List.append_nil]
                  by_cases hlt : i + 1 < numChannels
                  · rw [if_pos hlt]; exact ⟨⟨hval.1, by omega, hlt⟩, hbar⟩
                  · rw [if_neg hlt]; exact ⟨trivial, hbar⟩
                | _ => simp [memK23Block1Next] at hnx
              · rw [Function.update_of_ne heq, actorBarTrace_singleton_ne (Ne.symm heq), List.append_nil]
                exact hb1 sr' dr' cr'
            · intro i o a' e ho heo
              dsimp only at ho
              by_cases hi : i < s.history.length
              · rw [List.getElem?_append_left hi] at ho
                exact hhist i o a' e ho heo
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at ho
                cases hd : i - s.history.length with
                | succ m => rw [hd] at ho; simp at ho
                | zero =>
                  rw [hd] at ho; simp at ho; subst ho
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
                  rcases heo with ⟨rfl, rfl⟩
                  rw [hact]
                  exact Or.inr ⟨sr, dr, cr, rfl, hb_p, hw_p, hrel_p, hacc_p⟩
    | deliver hout _ _ _ _ _ _ => rw [hsl.1] at hout; simp at hout

/-! ### 1.3 `SoundLaunch`, `NoFault`, `DRF`, `Safe`, `Completes`, `ImplementsAll`, & Discharge -/

private theorem actorBarTrace_arrivals_eq (who : Agent) {c : Counter} (hbar : c.IsBarrier)
    (tr : Trace) :
    Trace.arrivals tr who c = Trace.arrivals (actorBarTrace who tr) who c := by
  unfold Trace.arrivals actorBarTrace
  rw [List.countP_filter]
  refine List.countP_congr fun x _ => ?_
  rcases x with ⟨a, e⟩
  by_cases ha : a = who
  · subst ha
    cases e with
    | bump b =>
      by_cases hbc : b.counter = c
      · cases hc : b.counter with
        | word _ | delivered _ => rw [← hbc, hc] at hbar; simp [Counter.IsBarrier] at hbar
        | phase _ _ | rendezvous _ => simp [Event.bump?, hc]
      · simp [Event.bump?, hbc]
    | complete t =>
      cases ht : t.completion with
      | none => simp [Event.bump?, ht]
      | some b =>
        by_cases hbc : b.counter = c
        · cases hc : b.counter with
          | word _ | delivered _ => rw [← hbc, hc] at hbar; simp [Counter.IsBarrier] at hbar
          | phase _ _ | rendezvous _ => simp [Event.bump?, ht, hc]
        · simp [Event.bump?, ht, hbc]
    | access _ _ _ | fence _ | wait _ _ _ _ | initiate _ =>
      simp [Event.bump?]
  · simp [ha]

private theorem actorBarTrace_mem_wait_iff (who : Agent) {c : Counter} (hbar : c.IsBarrier)
    (n : Nat) (m : Mode) (tr : Trace) :
    (who, .wait c .ge n m) ∈ actorBarTrace who tr ↔ (who, .wait c .ge n m) ∈ tr := by
  cases c with
  | word _ | delivered _ => exact False.elim hbar
  | phase _ _ => simp [actorBarTrace, List.mem_filter]
  | rendezvous _ => simp [actorBarTrace, List.mem_filter]

/-- UNSIGNED. Unconditional `SoundLaunch` for `memRoutedExtK23LaunchWith` (both `bx == 0`
rendezvous barrier AND `bx = 1..numRanks` CTA phase barriers!). -/
theorem memRoutedExtK23_soundLaunch (numRanks numChannels numTokens : Nat)
    (dE dC : Bool) :
    SoundLaunch (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC) := by
  let l := memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC
  apply (memRoutedExtK23_singleton numRanks numChannels numTokens dE dC).soundLaunch_of_rosters
  intro σ₀ sched f run
  obtain ⟨-, hb0, hb1, hhist, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
  intro pre x post htr c hbar
  have hx_mem : x ∈ f.trace := by rw [htr]; simp
  obtain ⟨idx, -, hidx⟩ := exists_history_idx_of_trace_mem hx_mem
  obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hidx
  rcases hhist idx o x.1 x.2 ho heo with
      ⟨r, hr, hbp, hwp, -, -⟩ | ⟨s, d, ch, hch, hbp, hwp, -, -⟩
  · -- Block 0 agent `notifyAgent r` on `notifyBarrierCounter`
    have hstage : ∃ st ≤ 4, actorBarTrace (notifyAgent r) f.trace =
        expectedTwoRoundBar numRanks (memK23ExitMode dE) (notifyAgent r) st := by
      have hsr := hb0 r
      cases hpc : f.pc (notifyAgent r) with
      | none => rw [hpc] at hsr; exact ⟨4, Nat.le_refl _, hsr⟩
      | some cur =>
        rw [hpc] at hsr
        cases cur with
        | ready pc => exact ⟨memK23B0BarStage pc, by cases pc <;> simp [memK23B0BarStage], hsr.2⟩
        | waiting _ _ _ =>
          obtain ⟨pc, -, -, hbar'⟩ := hsr
          exact ⟨memK23B0BarStage pc, by cases pc <;> simp [memK23B0BarStage], hbar'⟩
    obtain ⟨st, hst, hbar_eq⟩ := hstage
    have hbar_split :
        actorBarTrace (notifyAgent r) pre ++ actorBarTrace (notifyAgent r) [x] ++
          actorBarTrace (notifyAgent r) post =
        expectedTwoRoundBar numRanks (memK23ExitMode dE) (notifyAgent r) st := by
      have htr' : f.trace = (pre ++ [x]) ++ post := by simpa using htr
      rw [← hbar_eq, htr', actorBarTrace_append, actorBarTrace_append]
    have hpre_arr : Trace.arrivals pre (notifyAgent r) notifyBarrierCounter =
        Trace.arrivals (actorBarTrace (notifyAgent r) pre) (notifyAgent r) notifyBarrierCounter :=
      actorBarTrace_arrivals_eq (notifyAgent r) (by simp [notifyBarrierCounter, Counter.IsBarrier]) pre
    have hpre_mem : ∀ n, (notifyAgent r, .wait notifyBarrierCounter .ge n (memK23ExitMode dE)) ∈ pre ↔
        (notifyAgent r, .wait notifyBarrierCounter .ge n (memK23ExitMode dE)) ∈ actorBarTrace (notifyAgent r) pre :=
      fun n => (actorBarTrace_mem_wait_iff (notifyAgent r) (by simp [notifyBarrierCounter, Counter.IsBarrier]) n _ pre).symm
    constructor
    · intro b hb hc
      obtain ⟨hx_bump, hb_eq⟩ := hbp b hb
      have hc_eq : c = notifyBarrierCounter := by rw [← hc, hb_eq]
      subst hc_eq
      refine ⟨notifyRoster numRanks, .atomic .sys .release, rfl, notifyRoster_nodup numRanks, rfl,
        hr ▸ mem_notifyRoster r, hb_eq, ?_⟩
      have hx_eq : x = (notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) :=
        Prod.ext hr (hx_bump.trans (congrArg Event.bump hb_eq))
      rw [hx_eq] at hbar_split
      have hxb : actorBarTrace (notifyAgent r) [(notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)] =
          [(notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)] := by
        simp [actorBarTrace, notifyBarrierCounter]
      rw [hxb] at hbar_split
      rw [hr, hpre_arr, notifyRoster_length]
      have hne_bw : ∀ n, (notifyAgent r, Event.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ≠
          (notifyAgent r, Event.wait notifyBarrierCounter .ge n (memK23ExitMode dE)) := fun _ h => by cases h
      match st with
      | 0 => simp [expectedTwoRoundBar] at hbar_split
      | 1 | 2 =>
        cases hpr : actorBarTrace (notifyAgent r) pre with
        | nil => left; simp [Trace.arrivals]
        | cons u us =>
          rw [hpr] at hbar_split
          simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
            List.cons.injEq] at hbar_split
          cases us with
          | nil =>
            simp only [List.nil_append, List.cons_append, List.cons.injEq] at hbar_split
            first
            | (have := congrArg List.length hbar_split.2; simp at this)
            | exact absurd hbar_split.2.1 (hne_bw (1 * numRanks))
          | cons _ _ =>
            have := congrArg List.length hbar_split.2; simp at this
      | 3 | 4 =>
        cases hpr : actorBarTrace (notifyAgent r) pre with
        | nil => left; simp [Trace.arrivals]
        | cons u₁ us₁ =>
          rw [hpr] at hbar_split
          cases us₁ with
          | nil =>
            simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
              List.nil_append, List.cons.injEq] at hbar_split
            exact absurd hbar_split.2.1 (hne_bw (1 * numRanks))
          | cons u₂ us₂ =>
            cases us₂ with
            | nil =>
              right
              simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
                List.nil_append, List.cons.injEq] at hbar_split
              rcases hbar_split with ⟨rfl, rfl, -⟩
              refine ⟨memK23ExitMode dE, ?_⟩
              rw [hpre_mem, hpr]
              simp [Trace.arrivals, Event.bump?]
            | cons u₃ us₃ =>
              simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
                List.cons.injEq] at hbar_split
              cases us₃ with
              | nil =>
                simp only [List.nil_append, List.cons_append, List.cons.injEq] at hbar_split
                first
                | (have := congrArg List.length hbar_split.2.2.2; simp at this)
                | exact absurd hbar_split.2.2.2.1 (hne_bw (2 * numRanks))
              | cons _ _ =>
                have := congrArg List.length hbar_split.2.2.2; simp at this
    · intro cmp n m members hw hrost
      obtain ⟨rfl, rfl, rfl⟩ := hwp c cmp n m hw
      have hmem_eq : members = notifyRoster numRanks := by
        simp [memRoutedExtK23LaunchWith, notifyBarrierCounter] at hrost; exact hrost.symm
      subst hmem_eq
      refine ⟨hr ▸ mem_notifyRoster r, rfl, ?_⟩
      have hx_eq : x = (notifyAgent r, .wait notifyBarrierCounter .ge n (memK23ExitMode dE)) :=
        Prod.ext hr hw
      rw [hx_eq] at hbar_split
      have hxw : actorBarTrace (notifyAgent r) [(notifyAgent r, .wait notifyBarrierCounter .ge n (memK23ExitMode dE))] =
          [(notifyAgent r, .wait notifyBarrierCounter .ge n (memK23ExitMode dE))] := by
        simp [actorBarTrace, notifyBarrierCounter]
      rw [hxw] at hbar_split
      rw [hr, hpre_arr, notifyRoster_length]
      have hne_wb : (notifyAgent r, Event.wait notifyBarrierCounter .ge n (memK23ExitMode dE)) ≠
          (notifyAgent r, Event.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) :=
        fun h => by cases h
      match st with
      | 0 => simp [expectedTwoRoundBar] at hbar_split
      | 1 =>
        cases hpr : actorBarTrace (notifyAgent r) pre with
        | nil =>
          rw [hpr] at hbar_split; simp [expectedTwoRoundBar] at hbar_split
        | cons _ _ =>
          rw [hpr] at hbar_split
          have := congrArg List.length hbar_split; simp [expectedTwoRoundBar] at this
      | 2 =>
        cases hpr : actorBarTrace (notifyAgent r) pre with
        | nil => rw [hpr] at hbar_split; simp [expectedTwoRoundBar] at hbar_split
        | cons u₁ us₁ =>
          rw [hpr] at hbar_split
          cases us₁ with
          | nil =>
            simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
              List.nil_append, List.cons.injEq] at hbar_split
            rcases hbar_split with ⟨rfl, hw2, -⟩
            simp only [Prod.mk.injEq, Event.wait.injEq] at hw2
            refine ⟨by simp [Trace.arrivals, Event.bump?], by simp [Trace.arrivals, Event.bump?, hw2.2.2.2.1]⟩
          | cons _ _ =>
            have := congrArg List.length hbar_split; simp [expectedTwoRoundBar] at this
      | 3 =>
        cases hpr : actorBarTrace (notifyAgent r) pre with
        | nil => rw [hpr] at hbar_split; simp [expectedTwoRoundBar] at hbar_split
        | cons u₁ us₁ =>
          rw [hpr] at hbar_split
          cases us₁ with
          | nil =>
            simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
              List.nil_append, List.cons.injEq] at hbar_split
            rcases hbar_split with ⟨rfl, hw2, -⟩
            simp only [Prod.mk.injEq, Event.wait.injEq] at hw2
            refine ⟨by simp [Trace.arrivals, Event.bump?], by simp [Trace.arrivals, Event.bump?, hw2.2.2.2.1]⟩
          | cons u₂ us₂ =>
            cases us₂ with
            | nil =>
              simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
                List.nil_append, List.cons.injEq] at hbar_split
              exact absurd hbar_split.2.2.1 hne_wb
            | cons _ _ =>
              have := congrArg List.length hbar_split; simp [expectedTwoRoundBar] at this
      | 4 =>
        cases hpr : actorBarTrace (notifyAgent r) pre with
        | nil => rw [hpr] at hbar_split; simp [expectedTwoRoundBar] at hbar_split
        | cons u₁ us₁ =>
          rw [hpr] at hbar_split
          cases us₁ with
          | nil =>
            simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
              List.nil_append, List.cons.injEq] at hbar_split
            rcases hbar_split with ⟨rfl, hw2, -⟩
            simp only [Prod.mk.injEq, Event.wait.injEq] at hw2
            refine ⟨by simp [Trace.arrivals, Event.bump?], by simp [Trace.arrivals, Event.bump?, hw2.2.2.2.1]⟩
          | cons u₂ us₂ =>
            cases us₂ with
            | nil =>
              simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
                List.nil_append, List.cons.injEq] at hbar_split
              exact absurd hbar_split.2.2.1 hne_wb
            | cons u₃ us₃ =>
              cases us₃ with
              | nil =>
                simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.cons_append,
                  List.nil_append, List.cons.injEq] at hbar_split
                rcases hbar_split with ⟨rfl, rfl, rfl, hw2, -⟩
                simp only [Prod.mk.injEq, Event.wait.injEq] at hw2
                refine ⟨by simp [Trace.arrivals, Event.bump?], by simp [Trace.arrivals, Event.bump?, hw2.2.2.2.1]⟩
              | cons _ _ =>
                have := congrArg List.length hbar_split; simp [expectedTwoRoundBar] at this
  · -- Block `bx = d + 1` thread `chPrefixAgent s d ch` on `chPrefixBarCounter s d`
    let a := chPrefixAgent s.val d.val ch.val
    have hstage : ∃ st ≤ 2, actorBarTrace a f.trace =
        expectedOneRoundCtaBar numChannels s.val d.val a st := by
      have hsr := hb1 s d ch
      cases hpc : f.pc a with
      | none =>
        rw [hpc] at hsr
        exact ⟨if dC then 0 else 2, by cases dC <;> decide, hsr⟩
      | some cur =>
        rw [hpc] at hsr
        cases cur with
        | ready pc =>
          exact ⟨memK23B1BarStage dC pc, by cases dC <;> cases pc <;> simp [memK23B1BarStage], hsr.2⟩
        | waiting _ _ _ =>
          obtain ⟨pc, -, -, hbar'⟩ := hsr
          exact ⟨memK23B1BarStage dC pc, by cases dC <;> cases pc <;> simp [memK23B1BarStage], hbar'⟩
    obtain ⟨st, hst, hbar_eq⟩ := hstage
    have hbar_split :
        actorBarTrace a pre ++ actorBarTrace a [x] ++ actorBarTrace a post =
        expectedOneRoundCtaBar numChannels s.val d.val a st := by
      have htr' : f.trace = (pre ++ [x]) ++ post := by simpa using htr
      rw [← hbar_eq, htr', actorBarTrace_append, actorBarTrace_append]
    have hpre_arr : Trace.arrivals pre a (chPrefixBarCounter s.val d.val) =
        Trace.arrivals (actorBarTrace a pre) a (chPrefixBarCounter s.val d.val) :=
      actorBarTrace_arrivals_eq a (by simp [chPrefixBarCounter, Counter.IsBarrier]) pre
    have hrost_eq : l.roster (chPrefixBarCounter s.val d.val) = some (chPrefixRoster numChannels s.val d.val) := by
      simp [l, memRoutedExtK23LaunchWith, chPrefixBarCounter, chPrefixCta, s.isLt, d.isLt]
    constructor
    · intro b hb hc
      obtain ⟨hdC, hx_bump, hb_eq⟩ := hbp b hb
      have hc_eq : c = chPrefixBarCounter s.val d.val := by rw [← hc, hb_eq]
      subst hc_eq
      refine ⟨chPrefixRoster numChannels s.val d.val, .atomic .cta .release, hrost_eq,
        chPrefixRoster_nodup numChannels s.val d.val, rfl, hch ▸ mem_chPrefixRoster numChannels s.val d.val ch,
        hb_eq, ?_⟩
      have hx_eq : x = (a, .bump ⟨chPrefixBarCounter s.val d.val, .add, 1, .atomic .cta .release⟩) :=
        Prod.ext hch (hx_bump.trans (congrArg Event.bump hb_eq))
      rw [hx_eq] at hbar_split
      have hxb : actorBarTrace a [(a, .bump ⟨chPrefixBarCounter s.val d.val, .add, 1, .atomic .cta .release⟩)] =
          [(a, .bump ⟨chPrefixBarCounter s.val d.val, .add, 1, .atomic .cta .release⟩)] := by
        simp [actorBarTrace, chPrefixBarCounter]
      rw [hxb] at hbar_split
      rw [hch, hpre_arr]
      match st with
      | 0 => simp [expectedOneRoundCtaBar] at hbar_split
      | 1 | 2 =>
        cases hpr : actorBarTrace a pre with
        | nil => left; simp [Trace.arrivals]
        | cons u us =>
          rw [hpr] at hbar_split
          simp only [expectedOneRoundCtaBar, List.take_succ_cons, List.take_zero, List.cons_append,
            List.cons.injEq] at hbar_split
          cases us with
          | nil =>
            simp only [List.nil_append, List.cons_append, List.cons.injEq] at hbar_split
            first
            | (have := congrArg List.length hbar_split.2; simp at this)
            | exact absurd hbar_split.2.1 (by intro h; cases h)
          | cons _ _ =>
            have := congrArg List.length hbar_split.2; simp at this
    · intro cmp n m members hw hrost
      obtain ⟨hdC, rfl, rfl, rfl, rfl⟩ := hwp c cmp n m hw
      have hmem_eq : members = chPrefixRoster numChannels s.val d.val := by
        rw [hrost_eq] at hrost; exact Option.some.inj hrost.symm
      subst hmem_eq
      refine ⟨hch ▸ mem_chPrefixRoster numChannels s.val d.val ch, rfl, ?_⟩
      have hx_eq : x = (a, .wait (chPrefixBarCounter s.val d.val) .ge (1 * numChannels) (.atomic .cta .acquire)) :=
        Prod.ext hch hw
      rw [hx_eq] at hbar_split
      have hxw : actorBarTrace a [(a, .wait (chPrefixBarCounter s.val d.val) .ge (1 * numChannels) (.atomic .cta .acquire))] =
          [(a, .wait (chPrefixBarCounter s.val d.val) .ge (1 * numChannels) (.atomic .cta .acquire))] := by
        simp [actorBarTrace, chPrefixBarCounter]
      rw [hxw] at hbar_split
      rw [hch, hpre_arr, chPrefixRoster_length]
      match st with
      | 0 => simp [expectedOneRoundCtaBar] at hbar_split
      | 1 =>
        cases hpr : actorBarTrace a pre with
        | nil => rw [hpr] at hbar_split; simp [expectedOneRoundCtaBar] at hbar_split
        | cons _ _ =>
          rw [hpr] at hbar_split
          have := congrArg List.length hbar_split; simp [expectedOneRoundCtaBar] at this
      | 2 =>
        cases hpr : actorBarTrace a pre with
        | nil => rw [hpr] at hbar_split; simp [expectedOneRoundCtaBar] at hbar_split
        | cons u₁ us₁ =>
          rw [hpr] at hbar_split
          cases us₁ with
          | nil =>
            simp only [expectedOneRoundCtaBar, List.take_succ_cons, List.take_zero, List.cons_append,
              List.nil_append, List.cons.injEq] at hbar_split
            rcases hbar_split with ⟨rfl, -⟩
            exact ⟨by simp [Trace.arrivals, Event.bump?], by simp [Trace.arrivals, Event.bump?]⟩
          | cons _ _ =>
            have := congrArg List.length hbar_split; simp [expectedOneRoundCtaBar] at this

/-- Generic fault-freedom lemma for `SingletonLaunch` supporting both `.rendezvous` and `.phase`
barrier counters. -/
private theorem singleton_noFault_of_waiting_bar {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f)
    (hwell : ∀ a h k, f.pc a = some (.waiting h [] k) →
      h.event.AccessibleBy l.symm h.actor ∧
      ((∃ p m, h.event = .access .load p m ∧ h.data = .noValue) ∨
       (∃ p m val, h.event = .access .store p m ∧ h.data = .store val) ∨
       (∃ c op amt m, c.IsBarrier ∧ h.event = .bump ⟨c, op, amt, m⟩ ∧ h.data = .noValue) ∨
       (∃ c cmp n m, c.IsBarrier ∧ h.event = .wait c cmp n m ∧ h.data = .noValue))) :
    ¬ Fault l f := by
  obtain ⟨hp, -, -, hwait⟩ := sl.run_invariants run
  rintro (⟨a, cursor, hat, hnostep, hbad⟩ | ⟨o, ho, -⟩)
  · cases cursor with
    | ready pc => exact hnostep ⟨_, sl.step_segment run hat⟩
    | waiting h t k =>
      obtain ⟨hact, rfl, -⟩ := hwait a h t k hat
      obtain ⟨hacc, hform⟩ := hwell a h k hat
      rcases hform with ⟨p, m, hev, hdat⟩ | ⟨p, m, val, hev, hdat⟩ |
          ⟨c, op, amt, m, hbar, hev, hdat⟩ | ⟨c, cmp, n, m, hbar, hev, hdat⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        exact hnostep ⟨_, sl.step_fire_singleton run hat hacc (Fire.load _ p m)⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        exact hnostep ⟨_, sl.step_fire_singleton run hat hacc (Fire.store _ p m val)⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        have hcnt : f.count? l.initialCount c = some (Counter.value l.initialCount f.trace c) := by
          cases c <;> simp [Counter.IsBarrier] at hbar <;> rfl
        exact hnostep ⟨_, sl.step_fire_singleton run hat hacc
          (Fire.bump _ ⟨c, op, amt, m⟩ (Counter.value l.initialCount f.trace c) (fun _ => hcnt))⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        have hcnt : f.count? l.initialCount c = some (Counter.value l.initialCount f.trace c) := by
          cases c <;> simp [Counter.IsBarrier] at hbar <;> rfl
        by_cases hholds : cmp.holds (Counter.value l.initialCount f.trace c) n
        · exact hnostep ⟨_, sl.step_fire_singleton run hat hacc
            (Fire.wait _ c cmp n m _ hcnt hholds)⟩
        · apply hbad
          refine ⟨fun x hx => by simp at hx; subst hx; rw [hact]; exact agent_within_self a,
            [], _, [], f.toMachine, [], rfl, FireGroup.nil _, hacc,
            fun _ p _ _ => sl.not_inFlight run p,
            Or.inr ⟨c, cmp, n, m, Counter.value l.initialCount f.trace c, rfl, rfl, hcnt, hholds⟩⟩
  · simp [hp] at ho

/-- UNSIGNED. Fault-freedom (`¬ Fault`) for `memRoutedExtK23LaunchWith` across ALL schedules and
all control-knob settings `(dE, dC)`. -/
theorem memRoutedExtK23_noFault (numRanks numChannels numTokens : Nat)
    (dE dC : Bool) (σ₀ : DistState) {sched : Schedule} {f : Config MemK23PC}
    (run : Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
      ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched f) :
    ¬ Fault (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC) f := by
  let sl := memRoutedExtK23_singleton numRanks numChannels numTokens dE dC
  obtain ⟨hnone, hb0, hb1, -, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
  apply singleton_noFault_of_waiting_bar sl run
  intro a h k hat
  have haccGlobal : ∀ (act : Agent) (kind : AccessKind) (rk : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat) (m : Mode),
      Event.AccessibleBy (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).symm act
        (.access kind ⟨.global rk, reg, off⟩ m) := by
    intro act kind rk reg off m k' p' m' hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with ⟨-, rfl, -⟩
    simp [AccessibleAt, Accessible, memRoutedExtK23LaunchWith]
  cases hr : notifyRank? numRanks a with
  | some r =>
    have ha := notifyRank?_eq_some_iff.mp hr; subst ha
    have hsr := hb0 r; rw [hat] at hsr
    obtain ⟨pc, hnx, hval, -⟩ := hsr
    cases pc with
    | b0LdNumTok peer =>
      dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
      exact ⟨haccGlobal _ _ _ _ _ _, Or.inl ⟨_, _, rfl, rfl⟩⟩
    | b0StPerRank peer cnt =>
      dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
      exact ⟨haccGlobal _ _ _ _ _ _, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
    | b0Bar1Arrive | b0Bar2Arrive =>
      simp only [memK23Block0Next] at hnx; cases hnx
      exact ⟨fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm,
        Or.inr (Or.inr (Or.inl ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release, trivial, rfl, rfl⟩))⟩
    | b0Bar1Wait | b0Bar2Wait =>
      simp only [memK23Block0Next] at hnx; cases hnx
      exact ⟨fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm,
        Or.inr (Or.inr (Or.inr ⟨notifyBarrierCounter, .ge, _, memK23ExitMode dE, trivial, rfl, rfl⟩))⟩
    | b0LdPrefix src acc =>
      dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
      exact ⟨haccGlobal _ _ _ _ _ _, Or.inl ⟨_, _, rfl, rfl⟩⟩
    | b0StPrefix src acc =>
      dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
      exact ⟨haccGlobal _ _ _ _ _ _, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
    | b0ZeroCtrl idx =>
      dsimp only [MemK23B0Valid] at hval; simp only [memK23Block0Next, hval, ↓reduceIte] at hnx; cases hnx
      refine ⟨?_, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
      have hsp := extCtrlAddr_space ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
      rcases hp : extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ with ⟨sp, reg, off⟩
      simp only [hp] at hsp; subst hsp
      exact haccGlobal _ _ _ _ _ _
    | _ => simp [memK23Block0Next] at hnx
  | none =>
    cases hc : chPrefixCoords? numRanks numChannels a with
    | none => rw [hnone a hr hc] at hat; cases hat
    | some triple =>
      rcases triple with ⟨sr, dr, cr⟩
      have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
      have hsr := hb1 sr dr cr; rw [hat] at hsr
      obtain ⟨pc, hnx, hval, -⟩ := hsr
      cases pc with
      | b1LdTok tok acc =>
        dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2, ↓reduceIte] at hnx; cases hnx
        exact ⟨haccGlobal _ _ _ _ _ _, Or.inl ⟨_, _, rfl, rfl⟩⟩
      | b1StCount cnt =>
        simp only [memK23Block1Next] at hnx; cases hnx
        exact ⟨haccGlobal _ _ _ _ _ _, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
      | b1BarArrive cnt =>
        simp only [memK23Block1Next] at hnx; cases hnx
        exact ⟨fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, chPrefixBarCounter] at hm,
          Or.inr (Or.inr (Or.inl ⟨chPrefixBarCounter sr.val dr.val, .add, 1, .atomic .cta .release, trivial, rfl, rfl⟩))⟩
      | b1BarWait cnt =>
        simp only [memK23Block1Next] at hnx; cases hnx
        exact ⟨fun _ _ _ hm => by simp [Event.accesses, chPrefixBarCounter] at hm,
          Or.inr (Or.inr (Or.inr ⟨chPrefixBarCounter sr.val dr.val, .ge, 1 * numChannels, .atomic .cta .acquire, trivial, rfl, rfl⟩))⟩
      | b1PrefixLd i acc =>
        dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2.2, ↓reduceIte] at hnx; cases hnx
        exact ⟨haccGlobal _ _ _ _ _ _, Or.inl ⟨_, _, rfl, rfl⟩⟩
      | b1PrefixSt i acc =>
        dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2.2, ↓reduceIte] at hnx; cases hnx
        exact ⟨haccGlobal _ _ _ _ _ _, Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)⟩
      | _ => simp [memK23Block1Next] at hnx

/-- Reusable `RoundEdge` + `HB` constructor for any rostered `.phase` CTA barrier. -/
private theorem roundEdge_of_cta_barrier {P : Type} {l : Launch P} (sound : SoundLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f)
    {cta : Cta} {id k i j : Nat} {a b : Agent} {m m' : Mode} {members : List Agent} {p : Addr}
    (hroster : l.roster (.phase cta id) = some members)
    (hnodup : members.Nodup)
    (ha : a ∈ members) (hb : b ∈ members)
    (hinit : l.initialCount (.phase cta id) = 0)
    (hk : 0 < k)
    (hi : (f.history[i]? >>= Occurrence.event?) = some (a, .bump ⟨.phase cta id, .add, 1, m⟩))
    (hj : (f.history[j]? >>= Occurrence.event?) =
      some (b, .wait (.phase cta id) .ge (k * members.length) m'))
    (honly : ∀ x ∈ f.history, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = .phase cta id → ae.1 ∈ members ∧ ae.2 = .bump ⟨.phase cta id, .add, 1, m⟩)
    (harr_i : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) = k)
    (hpairs : Mode.Pairs l.reach p a b m m') :
    i < j ∧ RoundEdge l f.history p i j ∧ HB l f.history p i j := by
  obtain ⟨x, hx, hex⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, hey⟩ := Option.bind_eq_some_iff.mp hj
  have hj_lt : j < f.history.length := (List.getElem?_eq_some_iff.mp hy).1
  have hsplit_hist : f.history = f.history.take j ++ y :: f.history.drop (j + 1) := by
    have h1 := List.take_append_drop j f.history
    have h2 : f.history.drop j = y :: f.history.drop (j + 1) := by
      rw [List.drop_eq_getElem_cons hj_lt]
      congr 1
      exact Option.some.inj ((List.getElem?_eq_getElem hj_lt).symm.trans hy)
    rw [← h2]; exact h1.symm
  have hsplit_trace :
      f.trace = (f.history.take j).filterMap Occurrence.event? ++
        (b, .wait (.phase cta id) .ge (k * members.length) m') ::
        (f.history.drop (j + 1)).filterMap Occurrence.event? := by
    unfold Machine.trace
    conv_lhs => rw [hsplit_hist]
    simp [List.filterMap_append, hey]
  let pre := (f.history.take j).filterMap Occurrence.event?
  have hdisc := sound.rosters σ sched f run pre _ _ hsplit_trace (.phase cta id) trivial
  have hwait_disc := hdisc.2 .ge (k * members.length) m' members rfl hroster
  have hlen_pos : 0 < members.length := List.length_pos_of_mem hb
  have hkb : Trace.arrivals pre b (.phase cta id) = k :=
    Nat.eq_of_mul_eq_mul_right hlen_pos hwait_disc.2.2.2.symm
  have hnolag := sound.no_lag run (c := .phase cta id) trivial hroster pre b .ge
    (k * members.length) m' _ hsplit_trace
  have hcount_eq : ∀ (n : Nat) (who : Agent),
      ((f.history.take n).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) =
      Trace.arrivals ((f.history.take n).filterMap Occurrence.event?) who (.phase cta id) := by
    intro n who
    unfold Trace.arrivals
    apply List.countP_congr
    intro ae hae
    obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
    have ho_mem : o ∈ f.history := List.mem_of_mem_take ho
    by_cases hwho : ae.1 = who
    · simp only [hwho, true_and, decide_eq_true_eq]
      constructor
      · intro hbm; simp [hbm]
      · intro hbm
        cases h2 : ae.2.bump? with
        | none => simp [h2] at hbm
        | some b' =>
          simp only [h2, Option.map_some, Option.some.injEq] at hbm
          have hbe := (honly o ho_mem ae heo b' h2 hbm).2
          rw [hbe] at h2; cases h2; rfl
    · simp [hwho]
  have hwho_ge : ∀ who ∈ members, k ≤ ((f.history.take j).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) := by
    intro who hwho
    rw [hcount_eq j who]
    have h1 := hnolag who hwho
    rw [hkb] at h1
    exact h1
  have hij : i < j := by
    by_contra hle
    have hji : j ≤ i := Nat.le_of_not_lt hle
    have hle_arr : ((f.history.take j).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) ≤
      ((f.history.take i).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) := by
      have htake : f.history.take i = f.history.take j ++ (f.history.take i).drop j := by
        have := List.take_append_drop j (f.history.take i)
        rw [List.take_take, Nat.min_eq_left hji] at this
        exact this.symm
      rw [htake, List.filterMap_append, List.countP_append]
      exact Nat.le_add_right _ _
    have hi_lt : i < f.history.length := (List.getElem?_eq_some_iff.mp hx).1
    have htake_succ : f.history.take (i + 1) = f.history.take i ++ [x] := by
      rw [List.take_succ_eq_append_getElem hi_lt]
      congr 2
      exact Option.some.inj ((List.getElem?_eq_getElem hi_lt).symm.trans hx)
    have harr_succ : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) =
      ((f.history.take i).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.phase cta id, .add, 1, m⟩)) + 1 := by
      rw [htake_succ, List.filterMap_append, List.countP_append]
      simp [hex, Event.bump?]
    have hge_a := hwho_ge a ha
    omega
  have hround : RoundEdge l f.history p i j :=
    ⟨.phase cta id, a, b, m, m', members, k, trivial, hroster, hnodup, ha, hb, hinit, hk, hij,
      hi, hj, fun o ho ae heo bump hbm hc => honly o (List.mem_of_mem_take ho) ae heo bump hbm hc,
      ⟨harr_i, hwho_ge⟩, hpairs⟩
  exact ⟨hij, hround, .single ⟨x, y, hx, hy, hij, Or.inr (Or.inl hround)⟩⟩

/-- Ordering invariant for repaired `memRoutedExtK23Launch` (`dE = false, dC = false`):
every pre-barrier store occurs with `0` arrivals on its barrier counter, and every post-barrier
cross-owner access is preceded in the history by the accessing agent's barrier wait! -/
private def MemK23OrderInv (numRanks numChannels _numTokens : Nat) (f : Config MemK23PC) : Prop :=
  -- Block 0: every `perRankBufAddr` store occurs before `notifyAgent r`'s 1st barrier arrival
  (∀ (i : Nat) (r : Fin numRanks) (peer : Nat),
    (f.history[i]? >>= Occurrence.event?) = some (notifyAgent r, .access .store (perRankBufAddr r.val peer) .plain) →
    Trace.arrivals ((f.history.take (i + 1)).filterMap Occurrence.event?) (notifyAgent r) notifyBarrierCounter = 0) ∧
  -- Block 0: every `perRankBufAddr` load is preceded by `notifyAgent r`'s round-1 acquire wait
  (∀ (j : Nat) (r : Fin numRanks) (src : Nat),
    (f.history[j]? >>= Occurrence.event?) = some (notifyAgent r, .access .load (perRankBufAddr src r.val) .plain) →
    ∃ w < j, (f.history[w]? >>= Occurrence.event?) =
      some (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire))) ∧
  -- Blocks `bx = 1..numRanks`: every `b1StCount` store by `c > 0` occurs with `0` CTA arrivals
  (∀ (i : Nat) (s d : Fin numRanks) (c : Fin numChannels), 0 < c.val →
    (f.history[i]? >>= Occurrence.event?) = some (chPrefixAgent s.val d.val c.val, .access .store (chPrefixAddr s.val d.val c.val) .plain) →
    Trace.arrivals ((f.history.take (i + 1)).filterMap Occurrence.event?) (chPrefixAgent s.val d.val c.val) (chPrefixBarCounter s.val d.val) = 0) ∧
  -- Blocks `bx = 1..numRanks`: every access to `chPrefixAddr s d k` (`1 ≤ k`) by `c = 0` is preceded by CTA wait
  (∀ (j : Nat) (s d : Fin numRanks) (c0 : Fin numChannels) (k : Nat) (ak : AccessKind), c0.val = 0 → 1 ≤ k →
    (f.history[j]? >>= Occurrence.event?) = some (chPrefixAgent s.val d.val c0.val, .access ak (chPrefixAddr s.val d.val k) .plain) →
    ∃ w < j, (f.history[w]? >>= Occurrence.event?) =
      some (chPrefixAgent s.val d.val c0.val, .wait (chPrefixBarCounter s.val d.val) .ge (1 * numChannels) (.atomic .cta .acquire)))

private theorem memK23OrderInv_of_run (numRanks numChannels numTokens : Nat) (σ₀ : DistState)
    {sched : Schedule} {f : Config MemK23PC}
    (run : Run (memRoutedExtK23Launch numRanks numChannels numTokens)
      ((memRoutedExtK23Launch numRanks numChannels numTokens).initial σ₀) sched f) :
    MemK23OrderInv numRanks numChannels numTokens f := by
  let l := memRoutedExtK23Launch numRanks numChannels numTokens
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens Bool.false Bool.false
  refine Run.induction_snoc (MemK23OrderInv numRanks numChannels numTokens) ?_ ?_ run
  · refine ⟨fun i _ _ h => by simp [Launch.initial] at h,
      fun j _ _ h => by simp [Launch.initial] at h,
      fun i _ _ _ _ h => by simp [Launch.initial] at h,
      fun j _ _ _ _ _ _ _ h => by simp [Launch.initial] at h⟩
  · intro cs s u ch r_s ⟨ho1, ho2, ho3, ho4⟩ mv
    have hsl := sl.run_invariants r_s
    have hst := memK23StructInv_of_run numRanks numChannels numTokens Bool.false Bool.false σ₀ r_s
    -- Helper: preserving a `take (i + 1)` prefix when appending one occurrence
    have htake_old : ∀ (h : History) (o : Occurrence) (i : Nat),
        i < h.length → (h ++ [o]).take (i + 1) = h.take (i + 1) := by
      intro h o i hi
      rw [List.take_append_of_le_length (by omega)]
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      let o_new := Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro i r peer h
        dsimp only at h ⊢
        by_cases hi : i < s.history.length
        · rw [List.getElem?_append_left hi] at h
          rw [htake_old s.history o_new i hi]; exact ho1 i r peer h
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h
          cases hd : i - s.history.length with
          | zero => rw [hd] at h; simp [Occurrence.event?] at h
          | succ m => rw [hd] at h; simp at h
      · intro j r src h
        dsimp only at h ⊢
        by_cases hj : j < s.history.length
        · rw [List.getElem?_append_left hj] at h
          obtain ⟨w, hw, hew⟩ := ho2 j r src h
          exact ⟨w, hw, by rw [List.getElem?_append_left (lt_trans hw hj)]; exact hew⟩
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hj)] at h
          cases hd : j - s.history.length with
          | zero => rw [hd] at h; simp [Occurrence.event?] at h
          | succ m => rw [hd] at h; simp at h
      · intro i sr dr cr hpos h
        dsimp only at h ⊢
        by_cases hi : i < s.history.length
        · rw [List.getElem?_append_left hi] at h
          rw [htake_old s.history o_new i hi]; exact ho3 i sr dr cr hpos h
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h
          cases hd : i - s.history.length with
          | zero => rw [hd] at h; simp [Occurrence.event?] at h
          | succ m => rw [hd] at h; simp at h
      · intro j sr dr c0 k ak hc0 hk h
        dsimp only at h ⊢
        by_cases hj : j < s.history.length
        · rw [List.getElem?_append_left hj] at h
          obtain ⟨w, hw, hew⟩ := ho4 j sr dr c0 k ak hc0 hk h
          exact ⟨w, hw, by rw [List.getElem?_append_left (lt_trans hw hj)]; exact hew⟩
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hj)] at h
          cases hd : j - s.history.length with
          | zero => rw [hd] at h; simp [Occurrence.event?] at h
          | succ m => rw [hd] at h; simp at h
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, -⟩ := hsl.2.2.2 a h' t' k' atPC
      rcases h' with ⟨hact', hev', hdat'⟩
      dsimp only at hact; subst hact'
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        let o_new := Occurrence.issued a ⟨a, hev', hdat'⟩
        have htake_full : (s.history ++ [o_new]).take (s.history.length + 1) = s.history ++ [o_new] := by
          rw [List.take_of_length_le (by simp)]
        refine ⟨?_, ?_, ?_, ?_⟩
        · intro i r peer h
          dsimp only at h ⊢
          by_cases hi : i < s.history.length
          · rw [List.getElem?_append_left hi] at h
            rw [htake_old s.history o_new i hi]; exact ho1 i r peer h
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h
            cases hd : i - s.history.length with
            | succ m => rw [hd] at h; simp at h
            | zero =>
              have hi_eq : i = s.history.length := by omega
              subst hi_eq
              rw [hd] at h
              simp only [List.getElem?_cons_zero, Bind.bind, Option.bind, Occurrence.event?,
                Option.some.injEq, Prod.mk.injEq] at h
              rcases h with ⟨hown, hev⟩
              subst hown
              have hsr := hst.2.1 r; rw [atPC] at hsr
              obtain ⟨pc, hnx, hval, hbar⟩ := hsr
              have hst0 : memK23B0BarStage pc = 0 := by
                cases pc <;> dsimp only [MemK23B0Valid] at hval <;> simp only [memK23Block0Next] at hnx
                all_goals first
                  | exact False.elim hval
                  | (cases hnx; simp at hev)
                  | cases hnx
                  | (rw [if_pos hval] at hnx; cases hnx;
                     first
                       | rfl
                       | (simp only [Event.access.injEq] at hev; exact absurd hev.2.1 (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _))
                       | (simp [perRankBufAddr, rankPrefixAddr] at hev))
              rw [htake_full, List.filterMap_append]
              change Trace.arrivals (s.trace ++ [(notifyAgent r, hev')]) (notifyAgent r) notifyBarrierCounter = 0
              rw [actorBarTrace_arrivals_eq _ (by simp [notifyBarrierCounter, Counter.IsBarrier]),
                actorBarTrace_append, hbar, hst0, hev,
                actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ hw; cases hw)]
              simp [expectedTwoRoundBar, Trace.arrivals]
        · intro j r src h
          dsimp only at h ⊢
          by_cases hj : j < s.history.length
          · rw [List.getElem?_append_left hj] at h
            obtain ⟨w, hw, hew⟩ := ho2 j r src h
            exact ⟨w, hw, by rw [List.getElem?_append_left (lt_trans hw hj)]; exact hew⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hj)] at h
            cases hd : j - s.history.length with
            | succ m => rw [hd] at h; simp at h
            | zero =>
              have hj_eq : j = s.history.length := by omega
              subst hj_eq
              rw [hd] at h
              simp only [List.getElem?_cons_zero, Bind.bind, Option.bind, Occurrence.event?,
                Option.some.injEq, Prod.mk.injEq] at h
              rcases h with ⟨hown, hev⟩
              subst hown
              have hsr := hst.2.1 r; rw [atPC] at hsr
              obtain ⟨pc, hnx, hval, hbar⟩ := hsr
              have hst2 : memK23B0BarStage pc = 2 := by
                cases pc <;> dsimp only [MemK23B0Valid] at hval <;> simp only [memK23Block0Next] at hnx
                all_goals first
                  | exact False.elim hval
                  | (cases hnx; simp at hev)
                  | cases hnx
                  | (rw [if_pos hval] at hnx; cases hnx;
                     first | rfl | simp [perRankBufAddr, numTokensPerRankAddr] at hev)
              have hw_mem : (notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ s.trace := by
                rw [← actorBarTrace_mem_wait_iff (notifyAgent r) (by simp [notifyBarrierCounter, Counter.IsBarrier]),
                  hbar, hst2]
                simp [expectedTwoRoundBar, memK23ExitMode]
              obtain ⟨w, hw_lt, hew⟩ := exists_history_idx_of_trace_mem hw_mem
              exact ⟨w, hw_lt, by rw [List.getElem?_append_left hw_lt]; exact hew⟩
        · intro i sr dr cr hpos h
          dsimp only at h ⊢
          by_cases hi : i < s.history.length
          · rw [List.getElem?_append_left hi] at h
            rw [htake_old s.history o_new i hi]; exact ho3 i sr dr cr hpos h
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h
            cases hd : i - s.history.length with
            | succ m => rw [hd] at h; simp at h
            | zero =>
              have hi_eq : i = s.history.length := by omega
              subst hi_eq
              rw [hd] at h
              simp only [List.getElem?_cons_zero, Bind.bind, Option.bind, Occurrence.event?,
                Option.some.injEq, Prod.mk.injEq] at h
              rcases h with ⟨hown, hev⟩
              subst hown
              have hsr := hst.2.2.1 sr dr cr; rw [atPC] at hsr
              obtain ⟨pc, hnx, hval, hbar⟩ := hsr
              have hst0 : memK23B1BarStage Bool.false pc = 0 := by
                cases pc with
                | b1LdTok t acc =>
                  dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2, ↓reduceIte] at hnx
                  cases hnx; simp at hev
                | b1StCount cnt => rfl
                | b1BarArrive cnt => simp only [memK23Block1Next] at hnx; cases hnx; simp at hev
                | b1BarWait cnt => simp only [memK23Block1Next] at hnx; cases hnx; simp at hev
                | b1PrefixLd i acc =>
                  dsimp only [MemK23B1Valid] at hval; omega
                | b1PrefixSt i acc =>
                  dsimp only [MemK23B1Valid] at hval; omega
                | done => simp only [memK23Block1Next] at hnx; cases hnx
                | _ => exact False.elim hval
              rw [htake_full, List.filterMap_append]
              change Trace.arrivals (s.trace ++ [(chPrefixAgent sr.val dr.val cr.val, hev')])
                (chPrefixAgent sr.val dr.val cr.val) (chPrefixBarCounter sr.val dr.val) = 0
              rw [actorBarTrace_arrivals_eq _ (by simp [chPrefixBarCounter, Counter.IsBarrier]),
                actorBarTrace_append, hbar, hst0, hev,
                actorBarTrace_singleton_nonbar _ _ (by intro b hb; simp [Event.bump?] at hb) (by intro _ _ _ _ hw; cases hw)]
              simp [expectedOneRoundCtaBar, Trace.arrivals]
        · intro j sr dr c0 k ak hc0 hk h
          dsimp only at h ⊢
          by_cases hj : j < s.history.length
          · rw [List.getElem?_append_left hj] at h
            obtain ⟨w, hw, hew⟩ := ho4 j sr dr c0 k ak hc0 hk h
            exact ⟨w, hw, by rw [List.getElem?_append_left (lt_trans hw hj)]; exact hew⟩
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hj)] at h
            cases hd : j - s.history.length with
            | succ m => rw [hd] at h; simp at h
            | zero =>
              have hj_eq : j = s.history.length := by omega
              subst hj_eq
              rw [hd] at h
              simp only [List.getElem?_cons_zero, Bind.bind, Option.bind, Occurrence.event?,
                Option.some.injEq, Prod.mk.injEq] at h
              rcases h with ⟨hown, hev⟩
              subst hown
              have hsr := hst.2.2.1 sr dr c0; rw [atPC] at hsr
              obtain ⟨pc, hnx, hval, hbar⟩ := hsr
              have hst2 : memK23B1BarStage Bool.false pc = 2 := by
                cases pc with
                | b1LdTok t acc =>
                  dsimp only [MemK23B1Valid] at hval; simp only [memK23Block1Next, hval.2, ↓reduceIte] at hnx
                  cases hnx; simp [isTokenInRankAddr, chPrefixAddr] at hev
                | b1StCount cnt =>
                  simp only [memK23Block1Next] at hnx; cases hnx
                  simp only [Event.access.injEq] at hev
                  obtain ⟨-, -, hce⟩ := chPrefixAddr_inj hev.2.1; omega
                | b1BarArrive cnt => simp only [memK23Block1Next] at hnx; cases hnx; simp at hev
                | b1BarWait cnt => simp only [memK23Block1Next] at hnx; cases hnx; simp at hev
                | b1PrefixLd i acc => rfl
                | b1PrefixSt i acc => rfl
                | done => simp only [memK23Block1Next] at hnx; cases hnx
                | _ => exact False.elim hval
              have hw_mem : (chPrefixAgent sr.val dr.val c0.val,
                  .wait (chPrefixBarCounter sr.val dr.val) .ge (1 * numChannels) (.atomic .cta .acquire)) ∈ s.trace := by
                rw [← actorBarTrace_mem_wait_iff _ (by simp [chPrefixBarCounter, Counter.IsBarrier]),
                  hbar, hst2]
                simp [expectedOneRoundCtaBar]
              obtain ⟨w, hw_lt, hew⟩ := exists_history_idx_of_trace_mem hw_mem
              exact ⟨w, hw_lt, by rw [List.getElem?_append_left hw_lt]; exact hew⟩
    | deliver hout _ _ _ _ _ _ => rw [hsl.1] at hout; simp at hout

/-- UNSIGNED. **`DRF` for Repaired Memory-Routed Multi-Channel K23 (`DD:55–120`):**
both `bx == 0` (cross-rank `per_rank_buffer` ordered by `T.barrier_blocks`) AND `bx = 1..numRanks`
(intra-CTA `channel_prefix_matrix` ordered by `T.sync_threads()`) run concurrently and are
unconditionally `DRF` from EVERY initial state `σ₀`. -/
theorem memRoutedExtK23_drf (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    DRF (memRoutedExtK23Launch numRanks numChannels numTokens) σ₀ := by
  let l := memRoutedExtK23Launch numRanks numChannels numTokens
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens Bool.false Bool.false
  have sound := memRoutedExtK23_soundLaunch numRanks numChannels numTokens Bool.false Bool.false
  intro sched f run hrace
  obtain ⟨i, j, x, y, p, k₁, k₂, m₁, m₂, hij, hx, hy, haccx, haccy, hwr, -, hnoHB⟩ := hrace
  have hinv_sl := sl.run_invariants run
  obtain ⟨-, -, -, hhist, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens Bool.false Bool.false σ₀ run
  obtain ⟨ho1, ho2, ho3, ho4⟩ := memK23OrderInv_of_run numRanks numChannels numTokens σ₀ run
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hnoHB (hb_of_program_order hx hy hij (hinv_sl.2.2.1 x hx_mem).1
      (hown ▸ (hinv_sl.2.2.1 y hy_mem).1))
  · -- Extract issued events (segments have `∅` reads/writes in a `SingletonLaunch`)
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
      | deliver hout _ _ _ _ _ _ => rw [(sl.run_invariants r_s).1] at hout; simp at hout
    have extract_ev : ∀ {o : Occurrence} {k : AccessKind} {m : Mode},
        o ∈ f.history → o.access p k m → ∃ e, o.event? = some (o.owner, e) ∧ (k, p, m) ∈ e.accesses := by
      intro o k m ho hacc
      cases o with
      | segment a rd wr =>
        obtain ⟨rfl, rfl⟩ := hseg_empty _ ho a rd wr rfl
        cases k <;> cases m <;> simp [Occurrence.access] at hacc
      | issued a em =>
        simp only [Occurrence.access] at hacc
        exact ⟨em.event, by simp [Occurrence.event?, Occurrence.owner], hacc⟩
      | delivered a tr st => exact absurd rfl ((hinv_sl.2.2.1 _ ho).2.1 a tr st)
    obtain ⟨e₁, hex₁, ha₁⟩ := extract_ev hx_mem haccx
    obtain ⟨e₂, hex₂, ha₂⟩ := extract_ev hy_mem haccy
    -- Generic helper: find the `k`-th bump index of `(a, c, m)` in any history where `bump?` implies `.bump`
    have exists_kth_bump_any : ∀ (h : History) (c : Counter) (a : Agent) (m : Mode) (k : Nat),
        0 < k →
        (∀ o ∈ h, ∀ a' e, o.event? = some (a', e) → ∀ b, e.bump? = some b → e = .bump b) →
        k ≤ (h.filterMap Occurrence.event?).countP (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) →
        ∃ idx < h.length,
          (h[idx]? >>= Occurrence.event?) = some (a, .bump ⟨c, .add, 1, m⟩) ∧
          ((h.take (idx + 1)).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) = k := by
      intro h c a m k hk hbe hge
      induction h using List.reverseRecOn with
      | nil => simp at hge; omega
      | append_singleton hs o ih =>
        by_cases hprev : k ≤ (hs.filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩))
        · obtain ⟨idx, hi_lt, hi_ev, hi_cnt⟩ :=
            ih (fun o' ho' => hbe o' (List.mem_append_left _ ho')) hprev
          refine ⟨idx, by simp; omega, ?_, ?_⟩
          · rw [List.getElem?_append_left hi_lt]; exact hi_ev
          · rw [List.take_append_of_le_length (by omega)]; exact hi_cnt
        · rw [List.filterMap_append, List.countP_append] at hge
          cases hoe : o.event? with
          | none =>
            simp only [List.filterMap_cons, hoe, List.filterMap_nil, List.countP_nil, Nat.add_zero] at hge
            exact absurd hge hprev
          | some ae =>
            simp only [List.filterMap_cons, hoe, List.filterMap_nil, List.countP_cons,
              List.countP_nil, Nat.zero_add] at hge
            by_cases hmatch : ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩
            · have hcnt_eq : (hs.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) + 1 = k := by
                simp only [hmatch.1, hmatch.2, and_self, decide_true, ↓reduceIte] at hge; omega
              have hev : ae.2 = .bump ⟨c, .add, 1, m⟩ :=
                hbe o (by simp) ae.1 ae.2 hoe _ hmatch.2
              refine ⟨hs.length, by simp, ?_, ?_⟩
              · rw [List.getElem?_append_right (Nat.le_refl _)]
                have hpair : ae = (a, .bump ⟨c, .add, 1, m⟩) := Prod.ext hmatch.1 hev
                simp [hoe, hpair]
              · rw [show (hs ++ [o]).take (hs.length + 1) = hs ++ [o] from List.take_of_length_le (by simp),
                  List.filterMap_append, List.countP_append]
                simp only [List.filterMap_cons, hoe, List.filterMap_nil, List.countP_cons,
                  List.countP_nil, hmatch.1, hmatch.2, and_self, decide_true, ↓reduceIte, Nat.zero_add]
                exact hcnt_eq
            · simp only [hmatch, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hge
              omega
    have hbe_all : ∀ o ∈ f.history, ∀ a' e, o.event? = some (a', e) → ∀ b, e.bump? = some b → e = .bump b := by
      intro o ho a' e heo b hb
      obtain ⟨idx, hidx⟩ := List.mem_iff_getElem?.mp ho
      rcases hhist idx o a' e hidx heo with ⟨_, _, hbp, -, -, -⟩ | ⟨_, _, _, _, hbp, -, -, -⟩
      · exact (hbp b hb).1
      · exact (hbp b hb).2.1
    -- Helper to order a block-0 `perRankBufAddr` store before load via `notifyBarrierCounter`
    have hOrderB0 : ∀ {i_st j_ld : Nat} {x_st y_ld : Occurrence} {src dst : Fin numRanks},
        f.history[i_st]? = some x_st → f.history[j_ld]? = some y_ld →
        x_st.event? = some (notifyAgent src, .access .store (perRankBufAddr src.val dst.val) .plain) →
        y_ld.event? = some (notifyAgent dst, .access .load (perRankBufAddr src.val dst.val) .plain) →
        i_st < j_ld ∧ HB l f.history p i_st j_ld := by
      intro i_st j_ld x_st y_ld src dst hx_s hy_l hex_s hey_l
      have hst_ev : (f.history[i_st]? >>= Occurrence.event?) =
          some (notifyAgent src, .access .store (perRankBufAddr src.val dst.val) .plain) := by
        rw [hx_s]; exact hex_s
      have hld_ev : (f.history[j_ld]? >>= Occurrence.event?) =
          some (notifyAgent dst, .access .load (perRankBufAddr src.val dst.val) .plain) := by
        rw [hy_l]; exact hey_l
      have harr0 := ho1 i_st src dst.val hst_ev
      obtain ⟨w, hw_lt, hwait_w⟩ := ho2 j_ld dst src.val hld_ev
      obtain ⟨yw, hyw, heyw⟩ := Option.bind_eq_some_iff.mp hwait_w
      have hw_len : w < f.history.length := (List.getElem?_eq_some_iff.mp hyw).1
      have hsplit_w : f.trace = (f.history.take w).filterMap Occurrence.event? ++
          (notifyAgent dst, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ::
          (f.history.drop (w + 1)).filterMap Occurrence.event? := by
        unfold Machine.trace
        have h1 := List.take_append_drop w f.history
        have h2 : f.history.drop w = yw :: f.history.drop (w + 1) := by
          rw [List.drop_eq_getElem_cons hw_len]; congr 1
          exact Option.some.inj ((List.getElem?_eq_getElem hw_len).symm.trans hyw)
        conv_lhs => rw [← h1, h2]
        simp [List.filterMap_append, heyw]
      have hdisc_w := sound.rosters σ₀ sched f run _ _ _ hsplit_w notifyBarrierCounter trivial
      have hwd := hdisc_w.2 .ge (1 * numRanks) (.atomic .sys .acquire) (notifyRoster numRanks) rfl rfl
      have hpos_r : 0 < (notifyRoster numRanks).length := List.length_pos_of_mem (mem_notifyRoster dst)
      have hkb : Trace.arrivals ((f.history.take w).filterMap Occurrence.event?) (notifyAgent dst) notifyBarrierCounter = 1 :=
        Nat.eq_of_mul_eq_mul_right hpos_r (by simpa [notifyRoster_length] using hwd.2.2.2.symm)
      have hnolag := sound.no_lag run (c := notifyBarrierCounter) trivial rfl _ (notifyAgent dst) .ge
        (1 * numRanks) (.atomic .sys .acquire) _ hsplit_w (notifyAgent src) (mem_notifyRoster src)
      rw [hkb] at hnolag
      have honly_b0 : ∀ o ∈ f.history, ∀ ae ∈ o.event?, ∀ bump ∈ ae.2.bump?,
          bump.counter = notifyBarrierCounter →
          ae.1 ∈ notifyRoster numRanks ∧ ae.2 = .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ := by
        intro o ho ae heo bump hbm hbc
        obtain ⟨k_idx, hk_eq⟩ := List.mem_iff_getElem?.mp ho
        rcases hhist k_idx o ae.1 ae.2 hk_eq heo with ⟨r', hr', hbp', -, -, -⟩ | ⟨s', d', c', -, hbp', -, -, -⟩
        · obtain ⟨hev', hbeq'⟩ := hbp' bump hbm
          exact ⟨hr' ▸ mem_notifyRoster r', hev'.trans (congrArg Event.bump hbeq')⟩
        · obtain ⟨-, -, hbeq'⟩ := hbp' bump hbm
          rw [hbeq'] at hbc; simp [chPrefixBarCounter, notifyBarrierCounter] at hbc
      have hcnt_w : ((f.history.take w).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent src ∧ ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) =
          Trace.arrivals ((f.history.take w).filterMap Occurrence.event?) (notifyAgent src) notifyBarrierCounter := by
        unfold Trace.arrivals
        apply List.countP_congr
        intro ae hae
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        by_cases hwho : ae.1 = notifyAgent src
        · simp only [hwho, true_and, decide_eq_true_eq]
          constructor
          · intro hbm; simp [hbm]
          · intro hbm
            cases h2 : ae.2.bump? with
            | none => simp [h2] at hbm
            | some b' =>
              simp only [h2, Option.map_some, Option.some.injEq] at hbm
              rw [(honly_b0 o (List.mem_of_mem_take ho) ae heo b' h2 hbm).2] at h2; cases h2; rfl
        · simp [hwho]
      obtain ⟨b, hb_lt, hb_ev, hb_arr⟩ := exists_kth_bump_any (f.history.take w) notifyBarrierCounter
        (notifyAgent src) (.atomic .sys .release) 1 (by omega)
        (fun o ho => hbe_all o (List.mem_of_mem_take ho)) (by rw [hcnt_w]; exact hnolag)
      have hb_w : b < w := lt_of_lt_of_le hb_lt (List.length_take_le w f.history)
      have hb_hist : (f.history[b]? >>= Occurrence.event?) =
          some (notifyAgent src, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) := by
        rw [List.getElem?_take_of_lt hb_w] at hb_ev; exact hb_ev
      have hb_arr_hist : ((f.history.take (b + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent src ∧ ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 1 := by
        rw [List.take_take, Nat.min_eq_left (by omega)] at hb_arr; exact hb_arr
      have hround := roundEdge_of_barrier sound run (id := 2) (k := 1) (i := b) (j := w)
        (a := notifyAgent src) (b := notifyAgent dst) (m := .atomic .sys .release)
        (m' := .atomic .sys .acquire) (members := notifyRoster numRanks) (p := p)
        rfl (notifyRoster_nodup numRanks) (mem_notifyRoster src) (mem_notifyRoster dst) rfl
        (by omega) hb_hist (by simpa [notifyRoster_length] using hwait_w) honly_b0 hb_arr_hist
        (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
      have hi_lt_b : i_st < b := by
        by_contra hle
        have hbi : b + 1 ≤ i_st + 1 := by omega
        have hsub : f.history.take (b + 1) = (f.history.take (i_st + 1)).take (b + 1) := by
          rw [List.take_take, Nat.min_eq_left hbi]
        have hle_cnt : ((f.history.take (b + 1)).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = notifyAgent src ∧ ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) ≤
            Trace.arrivals ((f.history.take (i_st + 1)).filterMap Occurrence.event?) (notifyAgent src) notifyBarrierCounter := by
          have h1 : ((f.history.take (b + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent src ∧ ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) ≤
              ((f.history.take (i_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent src ∧ ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) := by
            have hspl := List.take_append_drop (b + 1) (f.history.take (i_st + 1))
            rw [← hsub] at hspl
            conv_rhs => rw [← hspl]
            rw [List.filterMap_append, List.countP_append]
            exact Nat.le_add_right _ _
          have h2 : ((f.history.take (i_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent src ∧ ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) ≤
              Trace.arrivals ((f.history.take (i_st + 1)).filterMap Occurrence.event?) (notifyAgent src) notifyBarrierCounter := by
            unfold Trace.arrivals
            refine List.countP_mono_left ?_
            intro ae _ hdec
            simp only [decide_eq_true_eq] at hdec ⊢
            exact ⟨hdec.1, by simp [hdec.2]⟩
          exact le_trans h1 h2
        omega
      obtain ⟨xb, hxb, hexb⟩ := Option.bind_eq_some_iff.mp hb_hist
      have hpo1 : HB l f.history p i_st b := by
        have hown_x : x_st.owner = notifyAgent src := by
          cases x_st with
          | segment _ _ _ => simp [Occurrence.event?] at hex_s
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hex_s ⊢; exact hex_s.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hx_s)).2.1 _ _ _)
        have hown_b : xb.owner = notifyAgent src := by
          cases xb with
          | segment _ _ _ => simp [Occurrence.event?] at hexb
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hexb ⊢; exact hexb.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hxb)).2.1 _ _ _)
        exact hb_of_program_order hx_s hxb hi_lt_b
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hx_s)).1, hown_x])
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hxb)).1, hown_b])
      have hpo2 : HB l f.history p w j_ld := by
        have hown_w : yw.owner = notifyAgent dst := by
          cases yw with
          | segment _ _ _ => simp [Occurrence.event?] at heyw
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at heyw ⊢; exact heyw.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hyw)).2.1 _ _ _)
        have hown_y : y_ld.owner = notifyAgent dst := by
          cases y_ld with
          | segment _ _ _ => simp [Occurrence.event?] at hey_l
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hey_l ⊢; exact hey_l.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hy_l)).2.1 _ _ _)
        exact hb_of_program_order hyw hy_l hw_lt
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hyw)).1, hown_w])
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hy_l)).1, hown_y])
      exact ⟨by omega, (hpo1.trans hround.2.2).trans hpo2⟩
    -- Helper to order CTA `chPrefixAddr` store before `c = 0` access via `chPrefixBarCounter s d`
    have hOrderB1 : ∀ {i_st j_acc : Nat} {x_st y_acc : Occurrence} {s d : Fin numRanks}
        {c c0 : Fin numChannels} {ak : AccessKind},
        0 < c.val → c0.val = 0 →
        f.history[i_st]? = some x_st → f.history[j_acc]? = some y_acc →
        x_st.event? = some (chPrefixAgent s.val d.val c.val, .access .store (chPrefixAddr s.val d.val c.val) .plain) →
        y_acc.event? = some (chPrefixAgent s.val d.val c0.val, .access ak (chPrefixAddr s.val d.val c.val) .plain) →
        i_st < j_acc ∧ HB l f.history p i_st j_acc := by
      intro i_st j_acc x_st y_acc s d c c0 ak hc_pos hc0 hx_s hy_a hex_s hey_a
      let ctr := chPrefixBarCounter s.val d.val
      let ac := chPrefixAgent s.val d.val c.val
      let a0 := chPrefixAgent s.val d.val c0.val
      let rost := chPrefixRoster numChannels s.val d.val
      have hrost : l.roster ctr = some rost := by
        simp [l, memRoutedExtK23LaunchWith, ctr, chPrefixBarCounter, chPrefixCta, rost, s.isLt, d.isLt]
      have hst_ev : (f.history[i_st]? >>= Occurrence.event?) =
          some (ac, .access .store (chPrefixAddr s.val d.val c.val) .plain) := by
        rw [hx_s]; exact hex_s
      have hacc_ev : (f.history[j_acc]? >>= Occurrence.event?) =
          some (a0, .access ak (chPrefixAddr s.val d.val c.val) .plain) := by
        rw [hy_a]; exact hey_a
      have harr0 := ho3 i_st s d c hc_pos hst_ev
      obtain ⟨w, hw_lt, hwait_w⟩ := ho4 j_acc s d c0 c.val ak hc0 hc_pos hacc_ev
      obtain ⟨yw, hyw, heyw⟩ := Option.bind_eq_some_iff.mp hwait_w
      have hw_len : w < f.history.length := (List.getElem?_eq_some_iff.mp hyw).1
      have hsplit_w : f.trace = (f.history.take w).filterMap Occurrence.event? ++
          (a0, .wait ctr .ge (1 * numChannels) (.atomic .cta .acquire)) ::
          (f.history.drop (w + 1)).filterMap Occurrence.event? := by
        unfold Machine.trace
        have h1 := List.take_append_drop w f.history
        have h2 : f.history.drop w = yw :: f.history.drop (w + 1) := by
          rw [List.drop_eq_getElem_cons hw_len]; congr 1
          exact Option.some.inj ((List.getElem?_eq_getElem hw_len).symm.trans hyw)
        conv_lhs => rw [← h1, h2]
        simp [List.filterMap_append, heyw, ctr, a0]
      have hdisc_w := sound.rosters σ₀ sched f run _ _ _ hsplit_w ctr trivial
      have hwd := hdisc_w.2 .ge (1 * numChannels) (.atomic .cta .acquire) rost rfl hrost
      have hpos_r : 0 < rost.length := List.length_pos_of_mem (mem_chPrefixRoster numChannels s.val d.val c0)
      have hkb : Trace.arrivals ((f.history.take w).filterMap Occurrence.event?) a0 ctr = 1 :=
        Nat.eq_of_mul_eq_mul_right hpos_r (by simpa [rost, chPrefixRoster_length] using hwd.2.2.2.symm)
      have hnolag := sound.no_lag run (c := ctr) trivial hrost _ a0 .ge
        (1 * numChannels) (.atomic .cta .acquire) _ hsplit_w ac (mem_chPrefixRoster numChannels s.val d.val c)
      rw [hkb] at hnolag
      have honly_b1 : ∀ o ∈ f.history, ∀ ae ∈ o.event?, ∀ bump ∈ ae.2.bump?,
          bump.counter = ctr →
          ae.1 ∈ rost ∧ ae.2 = .bump ⟨ctr, .add, 1, .atomic .cta .release⟩ := by
        intro o ho ae heo bump hbm hbc
        obtain ⟨k_idx, hk_eq⟩ := List.mem_iff_getElem?.mp ho
        rcases hhist k_idx o ae.1 ae.2 hk_eq heo with ⟨_, _, hbp', -, -, -⟩ | ⟨s', d', c', hc', hbp', -, -, -⟩
        · obtain ⟨-, hbeq'⟩ := hbp' bump hbm
          rw [hbeq'] at hbc; simp [ctr, chPrefixBarCounter, notifyBarrierCounter] at hbc
        · obtain ⟨-, hev', hbeq'⟩ := hbp' bump hbm
          rw [hbeq'] at hbc
          simp only [ctr, chPrefixBarCounter, chPrefixCta, Counter.phase.injEq, Cta.mk.injEq,
            List.cons.injEq, Nat.add_right_cancel_iff] at hbc
          have hs' : s' = s := Fin.ext hbc.1.1
          have hd' : d' = d := Fin.ext hbc.1.2.1
          subst s'; subst d'
          exact ⟨hc' ▸ mem_chPrefixRoster numChannels s.val d.val c', hev'.trans (congrArg Event.bump hbeq')⟩
      have hcnt_w : ((f.history.take w).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = ac ∧ ae.2.bump? = some ⟨ctr, .add, 1, .atomic .cta .release⟩)) =
          Trace.arrivals ((f.history.take w).filterMap Occurrence.event?) ac ctr := by
        unfold Trace.arrivals
        apply List.countP_congr
        intro ae hae
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        by_cases hwho : ae.1 = ac
        · simp only [hwho, true_and, decide_eq_true_eq]
          constructor
          · intro hbm; simp [hbm]
          · intro hbm
            cases h2 : ae.2.bump? with
            | none => simp [h2] at hbm
            | some b' =>
              simp only [h2, Option.map_some, Option.some.injEq] at hbm
              rw [(honly_b1 o (List.mem_of_mem_take ho) ae heo b' h2 hbm).2] at h2; cases h2; rfl
        · simp [hwho]
      obtain ⟨b, hb_lt, hb_ev, hb_arr⟩ := exists_kth_bump_any (f.history.take w) ctr
        ac (.atomic .cta .release) 1 (by omega)
        (fun o ho => hbe_all o (List.mem_of_mem_take ho)) (by rw [hcnt_w]; exact hnolag)
      have hb_w : b < w := lt_of_lt_of_le hb_lt (List.length_take_le w f.history)
      have hb_hist : (f.history[b]? >>= Occurrence.event?) =
          some (ac, .bump ⟨ctr, .add, 1, .atomic .cta .release⟩) := by
        rw [List.getElem?_take_of_lt hb_w] at hb_ev; exact hb_ev
      have hb_arr_hist : ((f.history.take (b + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = ac ∧ ae.2.bump? = some ⟨ctr, .add, 1, .atomic .cta .release⟩)) = 1 := by
        rw [List.take_take, Nat.min_eq_left (by omega)] at hb_arr; exact hb_arr
      have hround := roundEdge_of_cta_barrier sound run (cta := chPrefixCta s.val d.val) (id := 0)
        (k := 1) (i := b) (j := w) (a := ac) (b := a0) (m := .atomic .cta .release)
        (m' := .atomic .cta .acquire) (members := rost) (p := p)
        hrost (chPrefixRoster_nodup numChannels s.val d.val)
        (mem_chPrefixRoster numChannels s.val d.val c) (mem_chPrefixRoster numChannels s.val d.val c0)
        rfl (by omega) hb_hist (by simpa [rost, chPrefixRoster_length, ctr] using hwait_w)
        honly_b1 hb_arr_hist
        (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, ac, a0, chPrefixAgent, Agent.cta?])
      have hi_lt_b : i_st < b := by
        by_contra hle
        have hbi : b + 1 ≤ i_st + 1 := by omega
        have hsub : f.history.take (b + 1) = (f.history.take (i_st + 1)).take (b + 1) := by
          rw [List.take_take, Nat.min_eq_left hbi]
        have hle_cnt : ((f.history.take (b + 1)).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = ac ∧ ae.2.bump? = some ⟨ctr, .add, 1, .atomic .cta .release⟩)) ≤
            Trace.arrivals ((f.history.take (i_st + 1)).filterMap Occurrence.event?) ac ctr := by
          have h1 : ((f.history.take (b + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = ac ∧ ae.2.bump? = some ⟨ctr, .add, 1, .atomic .cta .release⟩)) ≤
              ((f.history.take (i_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = ac ∧ ae.2.bump? = some ⟨ctr, .add, 1, .atomic .cta .release⟩)) := by
            have hspl := List.take_append_drop (b + 1) (f.history.take (i_st + 1))
            rw [← hsub] at hspl
            conv_rhs => rw [← hspl]
            rw [List.filterMap_append, List.countP_append]
            exact Nat.le_add_right _ _
          have h2 : ((f.history.take (i_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = ac ∧ ae.2.bump? = some ⟨ctr, .add, 1, .atomic .cta .release⟩)) ≤
              Trace.arrivals ((f.history.take (i_st + 1)).filterMap Occurrence.event?) ac ctr := by
            unfold Trace.arrivals
            refine List.countP_mono_left ?_
            intro ae _ hdec
            simp only [decide_eq_true_eq] at hdec ⊢
            exact ⟨hdec.1, by simp [hdec.2]⟩
          exact le_trans h1 h2
        dsimp only [ac, ctr] at hle_cnt hb_arr_hist
        omega
      obtain ⟨xb, hxb, hexb⟩ := Option.bind_eq_some_iff.mp hb_hist
      have hpo1 : HB l f.history p i_st b := by
        have hown_x : x_st.owner = ac := by
          cases x_st with
          | segment _ _ _ => simp [Occurrence.event?] at hex_s
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hex_s ⊢; exact hex_s.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hx_s)).2.1 _ _ _)
        have hown_b : xb.owner = ac := by
          cases xb with
          | segment _ _ _ => simp [Occurrence.event?] at hexb
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hexb ⊢; exact hexb.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hxb)).2.1 _ _ _)
        exact hb_of_program_order hx_s hxb hi_lt_b
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hx_s)).1, hown_x])
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hxb)).1, hown_b])
      have hpo2 : HB l f.history p w j_acc := by
        have hown_w : yw.owner = a0 := by
          cases yw with
          | segment _ _ _ => simp [Occurrence.event?] at heyw
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at heyw ⊢; exact heyw.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hyw)).2.1 _ _ _)
        have hown_y : y_acc.owner = a0 := by
          cases y_acc with
          | segment _ _ _ => simp [Occurrence.event?] at hey_a
          | issued _ em => simp [Occurrence.event?, Occurrence.owner] at hey_a ⊢; exact hey_a.1
          | delivered _ _ _ => exact absurd rfl ((hinv_sl.2.2.1 _ (List.mem_of_getElem? hy_a)).2.1 _ _ _)
        exact hb_of_program_order hyw hy_a hw_lt
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hyw)).1, hown_w])
          (by rw [(hinv_sl.2.2.1 _ (List.mem_of_getElem? hy_a)).1, hown_y])
      exact ⟨by omega, (hpo1.trans hround.2.2).trans hpo2⟩
    have hacc_eq : ∀ {idx : Nat} {o : Occurrence} {e : Event} {ak : AccessKind} {q : Addr} {m : Mode},
        f.history[idx]? = some o → o.event? = some (o.owner, e) →
        (ak, q, m) ∈ e.accesses → e = .access ak q m := by
      intro idx o e ak q m ho heo hm
      have hno_del := (hinv_sl.2.2.1 _ (List.mem_of_getElem? ho)).2.1
      have hno_init := (hinv_sl.2.2.1 _ (List.mem_of_getElem? ho)).2.2
      cases e with
      | access ak' q' m' =>
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        rcases hm with ⟨rfl, rfl, rfl⟩; rfl
      | bump b =>
        rcases hhist idx o o.owner (.bump b) ho heo with ⟨_, _, hbp, -, -, -⟩ | ⟨_, _, _, _, hbp, -, -, -⟩
        · obtain ⟨-, hb_eq⟩ := hbp b rfl
          rw [hb_eq] at hm; simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm
        · obtain ⟨-, -, hb_eq⟩ := hbp b rfl
          rw [hb_eq] at hm; simp [Event.accesses, Bump.accesses, chPrefixBarCounter] at hm
      | wait ctr cmp n m' =>
        rcases hhist idx o o.owner (.wait ctr cmp n m') ho heo with ⟨_, _, -, hwp, -, -⟩ | ⟨_, _, _, _, -, hwp, -, -⟩
        · obtain ⟨rfl, -, -⟩ := hwp ctr cmp n m' rfl
          simp [Event.accesses, notifyBarrierCounter] at hm
        · obtain ⟨-, rfl, -, -, -⟩ := hwp ctr cmp n m' rfl
          simp [Event.accesses, chPrefixBarCounter] at hm
      | initiate tr => exact absurd heo (hno_init o.owner tr)
      | complete tr =>
        cases o with
        | segment _ _ _ => simp [Occurrence.event?] at heo
        | delivered a' tr' st' => exact absurd rfl (hno_del a' tr' st')
        | issued prog em =>
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heo
          have hcomp_never : ∀ (cs : Schedule) (st : Config MemK23PC),
              Run l (l.initial σ₀) cs st →
              ∀ o' ∈ st.history, ∀ a' tr', o'.event? ≠ some (a', .complete tr') := by
            intro cs st hr
            refine Run.induction_snoc (fun st => ∀ o' ∈ st.history, ∀ a' tr', o'.event? ≠ some (a', .complete tr'))
              (by simp [Launch.initial]) ?_ hr
            intro _ s_k _ _ r_k ih mv
            cases mv with
            | @segment _ _ _ _ _ _ _ _ _ =>
              intro o' ho' a' tr'
              simp only [List.mem_append, List.mem_singleton] at ho'
              rcases ho' with ho' | rfl
              · exact ih o' ho' a' tr'
              · simp [Occurrence.event?]
            | @fire a_f h_f t_f k_f _ _ atPC_f _ hevs =>
              obtain ⟨-, rfl, -⟩ := (sl.run_invariants r_k).2.2.2 a_f h_f t_f k_f atPC_f
              cases hevs with
              | @cons _ _ _ _ _ _ _ _ _ _ _ hfire hrest =>
                cases hrest
                intro o' ho' a' tr'
                simp only [List.mem_append, List.mem_singleton] at ho'
                rcases ho' with ho' | rfl
                · exact ih o' ho' a' tr'
                · cases hfire <;> simp [Occurrence.event?]
            | deliver hout _ _ _ _ _ _ => rw [(sl.run_invariants r_k).1] at hout; simp at hout
          exact absurd heo.2 (by
            have := hcomp_never sched f run (.issued prog em) (List.mem_of_getElem? ho) em.actor tr
            intro h2; exact this (by simp [Occurrence.event?, h2]))
      | fence _ => simp [Event.accesses] at hm
    -- Now case split on `hhist` for `x` and `y`
    rcases hhist i x x.owner e₁ hx hex₁ with ⟨r₁, hr₁, -, -, -, hacc₁⟩ | ⟨s₁, d₁, c₁, hc₁, -, -, -, hacc₁⟩
    · rcases hhist j y y.owner e₂ hy hex₂ with ⟨r₂, hr₂, -, -, -, hacc₂⟩ | ⟨s₂, d₂, c₂, hc₂, -, -, -, hacc₂⟩
      · -- Both Block 0
        obtain ⟨hm₁, hcase₁⟩ := hacc₁ k₁ p m₁ ha₁
        obtain ⟨hm₂, hcase₂⟩ := hacc₂ k₂ p m₂ ha₂
        subst hm₁; subst hm₂
        rcases hcase₁ with ⟨rfl, peer₁, hlt₁, rfl⟩ | ⟨rfl, peer₁, hlt₁, rfl⟩ |
            ⟨rfl, src₁, hlt₁, rfl⟩ | ⟨rfl, src₁, hlt₁, rfl⟩ | ⟨rfl, ch₁, sr₁, sl₁, rfl⟩
        · rcases hcase₂ with ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, sl₂, hp⟩
          · simp [AccessKind.writes] at hwr
          · simp [numTokensPerRankAddr, perRankBufAddr] at hp
          · simp [numTokensPerRankAddr, perRankBufAddr] at hp
          · simp [numTokensPerRankAddr, rankPrefixAddr] at hp
          · have hr := congrArg Addr.region hp; fin_cases sl₂ <;> simp [numTokensPerRankAddr, extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr] at hr
        · rcases hcase₂ with ⟨rfl, _, _, hp⟩ | ⟨rfl, peer₂, _, hp⟩ | ⟨rfl, src₂, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, _, hp⟩
          · simp [perRankBufAddr, numTokensPerRankAddr] at hp
          · obtain ⟨hs, -⟩ := perRankBufAddr_inj hp
            have hEq : notifyAgent r₁ = notifyAgent r₂ := congrArg notifyAgent (Fin.ext hs)
            exact absurd (hr₁.trans (hEq.trans hr₂.symm)) hown
          · obtain ⟨hs, hd⟩ := perRankBufAddr_inj hp
            have he₁ : e₁ = .access .store (perRankBufAddr r₁.val r₂.val) .plain := by
              rw [hacc_eq hx hex₁ ha₁, hd]
            have he₂ : e₂ = .access .load (perRankBufAddr r₁.val r₂.val) .plain := by
              rw [hacc_eq hy hex₂ ha₂, hd]
            exact hnoHB (hOrderB0 hx hy (by rw [hex₁, hr₁, he₁]) (by rw [hex₂, hr₂, he₂])).2
          · exact absurd hp (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm
          · exact absurd hp.symm (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
        · rcases hcase₂ with ⟨rfl, _, _, hp⟩ | ⟨rfl, peer₂, hlt₂, hp⟩ | ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, _, hp⟩
          · simp [perRankBufAddr, numTokensPerRankAddr] at hp
          · obtain ⟨hs, hd⟩ := perRankBufAddr_inj hp
            have he₁ : e₁ = .access .load (perRankBufAddr r₂.val r₁.val) .plain := by
              rw [hacc_eq hx hex₁ ha₁, hs]
            have he₂ : e₂ = .access .store (perRankBufAddr r₂.val r₁.val) .plain := by
              rw [hacc_eq hy hex₂ ha₂, hs]
            have hlt_rev := (hOrderB0 hy hx (by rw [hex₂, hr₂, he₂]) (by rw [hex₁, hr₁, he₁])).1
            omega
          · simp [AccessKind.writes] at hwr
          · exact absurd hp (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm
          · exact absurd hp.symm (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
        · rcases hcase₂ with ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, _, hp⟩
          · simp [rankPrefixAddr, numTokensPerRankAddr] at hp
          · exact absurd hp (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
          · exact absurd hp (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
          · obtain ⟨-, hd⟩ := rankPrefixAddr_inj hp
            have hEq : notifyAgent r₁ = notifyAgent r₂ := congrArg notifyAgent (Fin.ext hd)
            exact absurd (hr₁.trans (hEq.trans hr₂.symm)) hown
          · exact absurd hp.symm (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
        · rcases hcase₂ with ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, hp⟩ | ⟨rfl, _, _, _, hp⟩
          · have hr := congrArg Addr.region hp; fin_cases sl₁ <;> simp [numTokensPerRankAddr, extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr] at hr
          · exact absurd hp (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
          · exact absurd hp (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
          · exact absurd hp (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
          · obtain ⟨-, -, hd, -⟩ := extCtrlAddr_inj hp
            have hEq : notifyAgent r₁ = notifyAgent r₂ := congrArg notifyAgent (Fin.ext hd)
            exact absurd (hr₁.trans (hEq.trans hr₂.symm)) hown
      · -- Block 0 vs Block 1: completely disjoint regions!
        obtain ⟨-, hcase₁⟩ := hacc₁ k₁ p m₁ ha₁
        obtain ⟨-, hcase₂⟩ := hacc₂ k₂ p m₂ ha₂
        have hreg₁ : p.region = "num_tokens_per_rank" ∨ p.region = "per_rank_buffer" ∨
            p.region = "rank_prefix_matrix" ∨ IsExtCtrlRegion p.region := by
          rcases hcase₁ with ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, sl, rfl⟩
          · exact Or.inl rfl
          · exact Or.inr (Or.inl rfl)
          · exact Or.inr (Or.inl rfl)
          · exact Or.inr (Or.inr (Or.inl rfl))
          · exact Or.inr (Or.inr (Or.inr (extCtrlAddr_region _ _ _ sl)))
        have hreg₂ : p.region = "is_token_in_rank" ∨ p.region = "channel_prefix_matrix" := by
          rcases hcase₂ with ⟨-, _, rfl⟩ | ⟨-, rfl⟩ | ⟨-, _, _, _, rfl⟩
          · exact Or.inl rfl
          · exact Or.inr rfl
          · exact Or.inr rfl
        rcases hreg₁ with h1 | h1 | h1 | h1 <;> rcases hreg₂ with h2 | h2
        all_goals
          first
          | (have h12 := h1.symm.trans h2; simp at h12)
          | (rcases h1 with h1 | h1 | h1 | h1 <;> (have h12 := h1.symm.trans h2; simp at h12))
    · rcases hhist j y y.owner e₂ hy hex₂ with ⟨r₂, hr₂, -, -, -, hacc₂⟩ | ⟨s₂, d₂, c₂, hc₂, -, -, -, hacc₂⟩
      · -- Block 1 vs Block 0: completely disjoint regions!
        obtain ⟨-, hcase₁⟩ := hacc₁ k₁ p m₁ ha₁
        obtain ⟨-, hcase₂⟩ := hacc₂ k₂ p m₂ ha₂
        have hreg₁ : p.region = "is_token_in_rank" ∨ p.region = "channel_prefix_matrix" := by
          rcases hcase₁ with ⟨-, _, rfl⟩ | ⟨-, rfl⟩ | ⟨-, _, _, _, rfl⟩
          · exact Or.inl rfl
          · exact Or.inr rfl
          · exact Or.inr rfl
        have hreg₂ : p.region = "num_tokens_per_rank" ∨ p.region = "per_rank_buffer" ∨
            p.region = "rank_prefix_matrix" ∨ IsExtCtrlRegion p.region := by
          rcases hcase₂ with ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, sl, rfl⟩
          · exact Or.inl rfl
          · exact Or.inr (Or.inl rfl)
          · exact Or.inr (Or.inl rfl)
          · exact Or.inr (Or.inr (Or.inl rfl))
          · exact Or.inr (Or.inr (Or.inr (extCtrlAddr_region _ _ _ sl)))
        rcases hreg₁ with h1 | h1 <;> rcases hreg₂ with h2 | h2 | h2 | h2
        all_goals
          first
          | (have h12 := h1.symm.trans h2; simp at h12)
          | (rcases h2 with h2 | h2 | h2 | h2 <;> (have h12 := h1.symm.trans h2; simp at h12))
      · -- Both Block 1
        obtain ⟨hm₁, hcase₁⟩ := hacc₁ k₁ p m₁ ha₁
        obtain ⟨hm₂, hcase₂⟩ := hacc₂ k₂ p m₂ ha₂
        subst hm₁; subst hm₂
        rcases hcase₁ with ⟨rfl, _, rfl⟩ | ⟨rfl, rfl⟩ | ⟨hc10, idx₁, hi1_lo, hi1_hi, rfl⟩
        · rcases hcase₂ with ⟨rfl, _, _⟩ | ⟨rfl, hp⟩ | ⟨-, _, _, _, hp⟩
          · simp [AccessKind.writes] at hwr
          · simp [isTokenInRankAddr, chPrefixAddr] at hp
          · simp [isTokenInRankAddr, chPrefixAddr] at hp
        · rcases hcase₂ with ⟨rfl, _, hp⟩ | ⟨rfl, hp⟩ | ⟨hc20, idx₂, hi2_lo, hi2_hi, hp⟩
          · simp [chPrefixAddr, isTokenInRankAddr] at hp
          · obtain ⟨hs, hd, hc⟩ := chPrefixAddr_inj hp
            have hEq : chPrefixAgent s₁.val d₁.val c₁.val = chPrefixAgent s₂.val d₂.val c₂.val := by
              rw [hs, hd, hc]
            exact absurd (hc₁.trans (hEq.trans hc₂.symm)) hown
          · obtain ⟨hs, hd, hc⟩ := chPrefixAddr_inj hp
            have hs_eq : s₁ = s₂ := Fin.ext hs
            have hd_eq : d₁ = d₂ := Fin.ext hd
            subst hs_eq; subst hd_eq
            have he₁ : e₁ = .access .store (chPrefixAddr s₁.val d₁.val c₁.val) .plain :=
              hacc_eq hx hex₁ ha₁
            have he₂ : e₂ = .access k₂ (chPrefixAddr s₁.val d₁.val c₁.val) .plain :=
              hacc_eq hy hex₂ ha₂
            exact hnoHB (hOrderB1 (s := s₁) (d := d₁) (c := c₁) (c0 := c₂) (by omega) hc20 hx hy
              (by rw [hex₁, hc₁, he₁]) (by rw [hex₂, hc₂, he₂])).2
        · rcases hcase₂ with ⟨rfl, _, hp⟩ | ⟨rfl, hp⟩ | ⟨hc20, _, _, _, hp⟩
          · simp [chPrefixAddr, isTokenInRankAddr] at hp
          · obtain ⟨hs, hd, hc⟩ := chPrefixAddr_inj hp
            have hs_eq : s₁ = s₂ := Fin.ext hs
            have hd_eq : d₁ = d₂ := Fin.ext hd
            subst hs_eq; subst hd_eq
            have he₁ : e₁ = .access k₁ (chPrefixAddr s₁.val d₁.val c₂.val) .plain := by
              rw [hacc_eq hx hex₁ ha₁, hc]
            have he₂ : e₂ = .access .store (chPrefixAddr s₁.val d₁.val c₂.val) .plain := by
              rw [hacc_eq hy hex₂ ha₂, hc]
            have hlt_rev := (hOrderB1 (s := s₁) (d := d₁) (c := c₂) (c0 := c₁) (by omega) hc10 hy hx
              (by rw [hex₂, hc₂, he₂]) (by rw [hex₁, hc₁, he₁])).1
            omega
          · obtain ⟨hs, hd, -⟩ := chPrefixAddr_inj hp
            have hce : c₁.val = c₂.val := hc10.trans hc20.symm
            have hEq : chPrefixAgent s₁.val d₁.val c₁.val = chPrefixAgent s₂.val d₂.val c₂.val := by
              rw [hs, hd, hce]
            exact absurd (hc₁.trans (hEq.trans hc₂.symm)) hown

/-- UNSIGNED. `Safe` for repaired memory-routed multi-channel K23 (`memRoutedExtK23Launch`). -/
theorem memRoutedExtK23_safe (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    Safe (memRoutedExtK23Launch numRanks numChannels numTokens) σ₀ :=
  ⟨memRoutedExtK23_soundLaunch numRanks numChannels numTokens Bool.false Bool.false,
   memRoutedExtK23_drf numRanks numChannels numTokens σ₀,
   fun _ _ run => memRoutedExtK23_noFault numRanks numChannels numTokens Bool.false Bool.false σ₀ run⟩

/-! ### 1.4 Completeness, Memory Invariant, `ImplementsAll`, Discharge, & Negative Controls -/

private def memK23B0PCRem (numRanks numChannels : Nat) : MemK23PC → Nat
  | .b0LdNumTok peer => 2 * (numRanks - peer) + 2 * numRanks + 4 * numChannels * numRanks + 6
  | .b0StPerRank peer _ => 2 * (numRanks - peer) - 1 + 2 * numRanks + 4 * numChannels * numRanks + 6
  | .b0Bar1Arrive => 2 * numRanks + 4 * numChannels * numRanks + 5
  | .b0Bar1Wait => 2 * numRanks + 4 * numChannels * numRanks + 4
  | .b0LdPrefix src _ => 2 * (numRanks - src) + 4 * numChannels * numRanks + 3
  | .b0StPrefix src _ => 2 * (numRanks - src) - 1 + 4 * numChannels * numRanks + 3
  | .b0ZeroCtrl idx => (4 * numChannels * numRanks - idx) + 3
  | .b0Bar2Arrive => 3
  | .b0Bar2Wait => 2
  | .done => 1
  | _ => 0

private def memK23B1PCRem (numChannels numTokens : Nat) (c : Nat) : MemK23PC → Nat
  | .b1LdTok t _ => (k23TokenEnd numChannels numTokens c - t) + 2 * numChannels + 5
  | .b1StCount _ => 2 * numChannels + 4
  | .b1BarArrive _ => 2 * numChannels + 3
  | .b1BarWait _ => 2 * numChannels + 2
  | .b1PrefixLd i _ => 2 * (numChannels - i) + 2
  | .b1PrefixSt i _ => 2 * (numChannels - i) + 1
  | .done => 1
  | _ => 0

open Classical in
private noncomputable def memK23CursorRemB0 (numRanks numChannels : Nat)
    (dE : Bool) (r : Fin numRanks) : Option (Cursor MemK23PC) → Nat
  | none => 0
  | some (.ready pc) => 2 * memK23B0PCRem numRanks numChannels pc
  | some (.waiting h t k) =>
    if hex : ∃ pc, memK23Block0Next numRanks numChannels dE r pc = .emitGroup h t k ∧
        MemK23B0Valid numRanks numChannels pc then
      2 * memK23B0PCRem numRanks numChannels (Classical.choose hex) - 1
    else 0

open Classical in
private noncomputable def memK23CursorRemB1 (numRanks numChannels numTokens : Nat)
    (dC : Bool) (s d : Fin numRanks) (c : Fin numChannels) : Option (Cursor MemK23PC) → Nat
  | none => 0
  | some (.ready pc) => 2 * memK23B1PCRem numChannels numTokens c.val pc
  | some (.waiting h t k) =>
    if hex : ∃ pc, memK23Block1Next numRanks numChannels numTokens dC s d c pc = .emitGroup h t k ∧
        MemK23B1Valid numChannels numTokens dC c pc then
      2 * memK23B1PCRem numChannels numTokens c.val (Classical.choose hex) - 1
    else 0

private theorem memK23Block0Next_eq_pc {numRanks numChannels : Nat} {dE : Bool} {r : Fin numRanks}
    {pc₁ pc₂ : MemK23PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → MemK23PC}
    (hv₁ : MemK23B0Valid numRanks numChannels pc₁)
    (hv₂ : MemK23B0Valid numRanks numChannels pc₂)
    (h1 : memK23Block0Next numRanks numChannels dE r pc₁ = .emitGroup h t k)
    (h2 : memK23Block0Next numRanks numChannels dE r pc₂ = .emitGroup h t k) :
    pc₁ = pc₂ := by
  have heq := h1.trans h2.symm
  cases pc₁ <;> cases pc₂
  all_goals dsimp only [MemK23B0Valid] at hv₁ hv₂
  all_goals simp only [memK23Block0Next] at h1 h2 heq
  all_goals try (rw [if_pos hv₁] at h1 heq)
  all_goals try (rw [if_pos hv₂] at h2 heq)
  all_goals try (simp at h1; done)
  all_goals try (simp at h2; done)
  all_goals try rfl
  all_goals try simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
    Event.wait.injEq, true_and, and_true] at heq
  all_goals try (simp [numTokensPerRankAddr, perRankBufAddr, rankPrefixAddr] at heq; done)
  · simp only [numTokensPerRankAddr, Addr.mk.injEq, true_and] at heq
    exact congrArg MemK23PC.b0LdNumTok heq.1
  · simp only [perRankBufAddr, Addr.mk.injEq, Space.global.injEq, AccessValue.store.injEq, true_and] at heq
    have hread := congrArg (fun c => (c.readAs .nat).getD 0) heq.1.2
    simp only [MemCell.readAs_of_same, Option.getD_some] at hread
    exact congrArg₂ MemK23PC.b0StPerRank heq.1.1.1 hread
  · exact absurd heq.1.1.symm (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
  · have hk := congrFun heq []; simp at hk
  · have hk := congrFun heq.2 []; simp at hk
  · simp only [perRankBufAddr, Addr.mk.injEq, true_and] at heq
    have hk := congrFun heq.2 []
    simp only [MemK23PC.b0StPrefix.injEq] at hk
    exact congrArg₂ MemK23PC.b0LdPrefix heq.1 (by omega)
  · simp only [rankPrefixAddr, Addr.mk.injEq, AccessValue.store.injEq, true_and] at heq
    have hread := congrArg (fun c => (c.readAs .nat).getD 0) heq.1.2
    simp only [MemCell.readAs_of_same, Option.getD_some] at hread
    exact congrArg₂ MemK23PC.b0StPrefix heq.1.1 hread
  · exact absurd heq.1.1.symm (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
  · exact absurd heq.1.1 (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)
  · exact absurd heq.1.1 (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)
  · rename_i n1 n2
    obtain ⟨hc, hs, -, hsl⟩ := extCtrlAddr_inj heq.1
    simp only [Fin.ext_iff] at hsl
    have hEq1 : ∀ n, n = ((n / 4) / numRanks * numRanks + (n / 4) % numRanks) * 4 + n % 4 := by
      intro n; have h1' := Nat.div_add_mod (n / 4) numRanks; have h2' := Nat.div_add_mod n 4
      rw [Nat.mul_comm numRanks] at h1'; omega
    refine congrArg MemK23PC.b0ZeroCtrl ?_
    rw [hEq1 n1, hEq1 n2, hc, hs, hsl]
  · have hk := congrFun heq []; simp at hk
  · have hk := congrFun heq.2 []; simp at hk

private theorem memK23Block1Next_eq_or_wait {numRanks numChannels numTokens : Nat} {dC : Bool}
    {s d : Fin numRanks} {c : Fin numChannels} {pc₁ pc₂ : MemK23PC}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → MemK23PC}
    (hv₁ : MemK23B1Valid numChannels numTokens dC c pc₁)
    (hv₂ : MemK23B1Valid numChannels numTokens dC c pc₂)
    (h1 : memK23Block1Next numRanks numChannels numTokens dC s d c pc₁ = .emitGroup h t k)
    (h2 : memK23Block1Next numRanks numChannels numTokens dC s d c pc₂ = .emitGroup h t k) :
    pc₁ = pc₂ ∨ (¬ (c.val = 0 ∧ 1 < numChannels) ∧ ∃ n₁ n₂, pc₁ = .b1BarWait n₁ ∧ pc₂ = .b1BarWait n₂) := by
  have heq := h1.trans h2.symm
  cases pc₁ <;> cases pc₂
  all_goals dsimp only [MemK23B1Valid] at hv₁ hv₂
  all_goals simp only [memK23Block1Next] at h1 h2 heq
  all_goals try (rw [if_pos hv₁.2] at h1 heq)
  all_goals try (rw [if_pos hv₁.2.2] at h1 heq)
  all_goals try (rw [if_pos hv₂.2] at h2 heq)
  all_goals try (rw [if_pos hv₂.2.2] at h2 heq)
  all_goals try (simp at h1; done)
  all_goals try (simp at h2; done)
  all_goals try simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
    true_and, and_true] at heq
  all_goals try (simp [isTokenInRankAddr, chPrefixAddr] at heq; done)
  · simp only [isTokenInRankAddr, Addr.mk.injEq, Nat.pair_eq_pair, true_and, and_true] at heq
    have ht : _ = _ := heq.1
    have hk := congrFun heq.2 []
    simp only [ht, readBoolLoad, List.head?_nil, Option.join, Option.bind, Option.getD_none,
      Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hk
    split_ifs at hk <;> simp only [MemK23PC.b1LdTok.injEq, MemK23PC.b1StCount.injEq] at hk
    · exact Or.inl (congrArg₂ MemK23PC.b1LdTok ht hk.2)
    · exact Or.inl (congrArg₂ MemK23PC.b1LdTok ht hk)
  · simp only [AccessValue.store.injEq] at heq
    have hread := congrArg (fun x => (x.readAs .nat).getD 0) heq.1
    simp only [MemCell.readAs_of_same, Option.getD_some] at hread
    exact Or.inl (congrArg MemK23PC.b1StCount hread)
  · obtain ⟨-, -, hce⟩ := chPrefixAddr_inj heq.1.1; omega
  · have hk := congrFun heq []; simp only [MemK23PC.b1BarWait.injEq] at hk
    exact Or.inl (congrArg MemK23PC.b1BarArrive hk)
  · have hk := congrFun heq []
    by_cases h0 : c.val = 0 ∧ 1 < numChannels
    · simp only [h0, and_self, ↓reduceIte, MemK23PC.b1PrefixLd.injEq, true_and] at hk
      exact Or.inl (congrArg MemK23PC.b1BarWait hk)
    · exact Or.inr ⟨h0, _, _, rfl, rfl⟩
  · obtain ⟨-, -, hce⟩ := chPrefixAddr_inj heq.1
    have hk := congrFun heq.2 []
    simp only [MemK23PC.b1PrefixSt.injEq] at hk
    exact Or.inl (congrArg₂ MemK23PC.b1PrefixLd hce (by omega))
  · obtain ⟨-, -, hce⟩ := chPrefixAddr_inj heq.1.1; omega
  · obtain ⟨-, -, hce⟩ := chPrefixAddr_inj heq.1.1
    simp only [AccessValue.store.injEq] at heq
    have hread := congrArg (fun x => (x.readAs .nat).getD 0) heq.1.2
    simp only [MemCell.readAs_of_same, Option.getD_some] at hread
    exact Or.inl (congrArg₂ MemK23PC.b1PrefixSt hce hread)

private theorem memK23B0PCRem_eq_of_emit {numRanks numChannels : Nat} {dE : Bool}
    {r : Fin numRanks} {pc₁ pc₂ : MemK23PC} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → MemK23PC}
    (hv₁ : MemK23B0Valid numRanks numChannels pc₁) (hv₂ : MemK23B0Valid numRanks numChannels pc₂)
    (h1 : memK23Block0Next numRanks numChannels dE r pc₁ = .emitGroup h t k)
    (h2 : memK23Block0Next numRanks numChannels dE r pc₂ = .emitGroup h t k) :
    memK23B0PCRem numRanks numChannels pc₁ = memK23B0PCRem numRanks numChannels pc₂ := by
  rw [memK23Block0Next_eq_pc hv₁ hv₂ h1 h2]

private theorem memK23B1PCRem_eq_of_emit {numRanks numChannels numTokens : Nat} {dC : Bool}
    {s d : Fin numRanks} {c : Fin numChannels} {pc₁ pc₂ : MemK23PC} {h : Emission}
    {t : List Emission} {k : List (Option MemCell) → MemK23PC}
    (hv₁ : MemK23B1Valid numChannels numTokens dC c pc₁)
    (hv₂ : MemK23B1Valid numChannels numTokens dC c pc₂)
    (h1 : memK23Block1Next numRanks numChannels numTokens dC s d c pc₁ = .emitGroup h t k)
    (h2 : memK23Block1Next numRanks numChannels numTokens dC s d c pc₂ = .emitGroup h t k) :
    memK23B1PCRem numChannels numTokens c.val pc₁ = memK23B1PCRem numChannels numTokens c.val pc₂ := by
  rcases memK23Block1Next_eq_or_wait hv₁ hv₂ h1 h2 with rfl | ⟨_, n₁, n₂, rfl, rfl⟩
  · rfl
  · rfl

private noncomputable def memK23TotalRem (numRanks numChannels numTokens : Nat)
    (dE dC : Bool) (f : Config MemK23PC) : Nat :=
  (∑ r : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r (f.pc (notifyAgent r))) +
  (∑ s : Fin numRanks, ∑ d : Fin numRanks, ∑ c : Fin numChannels,
    memK23CursorRemB1 numRanks numChannels numTokens dC s d c (f.pc (chPrefixAgent s.val d.val c.val)))

/-- Helper: `Counter.value` on `notifyBarrierCounter` equals sum of arrivals across `notifyRoster`. -/
private theorem memK23_counterValue_b0 {numRanks numChannels numTokens : Nat} {dE dC : Bool}
    {σ₀ : DistState} {sched : Schedule} {f : Config MemK23PC}
    (run : Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
      ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched f) :
    Counter.value (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initialCount
      f.trace notifyBarrierCounter =
      ((notifyRoster numRanks).map fun a => Trace.arrivals f.trace a notifyBarrierCounter).sum := by
  obtain ⟨-, -, -, hhist, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
  rw [counterValue_eq_sum_arrivals (notifyRoster_nodup numRanks) ?_]
  · exact Nat.zero_add _
  · intro x hx b hb hbc
    obtain ⟨idx, -, hidx⟩ := exists_history_idx_of_trace_mem hx
    obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hidx
    rcases hhist idx o x.1 x.2 ho heo with ⟨r, hr, hbp, -, -, -⟩ | ⟨s, d, c, -, hbp, -, -, -⟩
    · obtain ⟨-, hbeq⟩ := hbp b hb
      exact ⟨hr ▸ mem_notifyRoster r, by rw [hbeq], by rw [hbeq]⟩
    · obtain ⟨-, -, hbeq⟩ := hbp b hb
      rw [hbeq] at hbc; simp [chPrefixBarCounter, notifyBarrierCounter] at hbc

/-- Helper: `Counter.value` on `chPrefixBarCounter s d` equals sum of arrivals across `chPrefixRoster`. -/
private theorem memK23_counterValue_b1 {numRanks numChannels numTokens : Nat} {dE dC : Bool}
    {σ₀ : DistState} {sched : Schedule} {f : Config MemK23PC}
    (run : Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
      ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched f)
    (s d : Fin numRanks) :
    Counter.value (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initialCount
      f.trace (chPrefixBarCounter s.val d.val) =
      ((chPrefixRoster numChannels s.val d.val).map fun a =>
        Trace.arrivals f.trace a (chPrefixBarCounter s.val d.val)).sum := by
  obtain ⟨-, -, -, hhist, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
  rw [counterValue_eq_sum_arrivals (chPrefixRoster_nodup numChannels s.val d.val) ?_]
  · exact Nat.zero_add _
  · intro x hx b hb hbc
    obtain ⟨idx, -, hidx⟩ := exists_history_idx_of_trace_mem hx
    obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hidx
    rcases hhist idx o x.1 x.2 ho heo with ⟨r, -, hbp, -, -, -⟩ | ⟨s', d', c', hc', hbp, -, -, -⟩
    · obtain ⟨-, hbeq⟩ := hbp b hb
      rw [hbeq] at hbc; simp [notifyBarrierCounter, chPrefixBarCounter] at hbc
    · obtain ⟨-, -, hbeq⟩ := hbp b hb
      rw [hbeq] at hbc
      simp only [chPrefixBarCounter, chPrefixCta, Counter.phase.injEq, Cta.mk.injEq,
        List.cons.injEq, Nat.add_right_cancel_iff] at hbc
      have hs' : s = s' := Fin.ext hbc.1.1.symm
      have hd' : d = d' := Fin.ext hbc.1.2.1.symm
      rcases hs' with rfl; rcases hd' with rfl
      exact ⟨hc' ▸ mem_chPrefixRoster numChannels s.val d.val c', by rw [hbeq], by rw [hbeq]⟩

/-- UNSIGNED. **Unconditional `CanCompleteFromEveryPrefix` for `memRoutedExtK23LaunchWith`**
across all `(numRanks, numChannels, numTokens, dE, dC)` and every initial state `σ₀`. -/
theorem memRoutedExtK23_canCompleteFromEveryPrefix (numRanks numChannels numTokens : Nat)
    (dE dC : Bool) (σ₀ : DistState) :
    CanCompleteFromEveryPrefix (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC) σ₀ := by
  let l := memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens dE dC
  have hgo : ∀ (n : Nat) (cs : Schedule) (s : Config MemK23PC),
      Run l (l.initial σ₀) cs s → memK23TotalRem numRanks numChannels numTokens dE dC s ≤ n →
      ∃ cs' f, Run l s cs' f ∧ Complete f := by
    intro n
    induction n with
    | zero =>
      intro cs s run hle
      have h0 : memK23TotalRem numRanks numChannels numTokens dE dC s = 0 := Nat.eq_zero_of_le_zero hle
      obtain ⟨hnone, hb0, hb1, -, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
      have hp := (sl.run_invariants run).1
      refine ⟨[], s, .nil s, ?_, fun o ho => by rw [hp] at ho; cases ho⟩
      intro a
      cases hr : notifyRank? numRanks a with
      | some r =>
        have ha := notifyRank?_eq_some_iff.mp hr; subst ha
        have hsum0 : memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) = 0 := by
          unfold memK23TotalRem at h0
          have hle1 : memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) ≤
              ∑ r' : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r' (s.pc (notifyAgent r')) :=
            Finset.single_le_sum (f := fun r' => memK23CursorRemB0 numRanks numChannels dE r' (s.pc (notifyAgent r')))
              (fun _ _ => Nat.zero_le _) (Finset.mem_univ r)
          omega
        have hsr := hb0 r
        cases hpc : s.pc (notifyAgent r) with
        | none => rfl
        | some cur =>
          rw [hpc] at hsr hsum0
          cases cur with
          | ready pc =>
            simp only [memK23CursorRemB0] at hsum0
            cases pc <;> dsimp only [MemK23B0Valid] at hsr <;> simp [memK23B0PCRem] at hsum0 hsr
          | waiting h t k =>
            obtain ⟨pc, hnx, hval, -⟩ := hsr
            have hex : ∃ pc', memK23Block0Next numRanks numChannels dE r pc' = .emitGroup h t k ∧
                MemK23B0Valid numRanks numChannels pc' := ⟨pc, hnx, hval⟩
            simp only [memK23CursorRemB0, hex, ↓reduceDIte] at hsum0
            have hrem_eq := memK23B0PCRem_eq_of_emit (Classical.choose_spec hex).2 hval
              (Classical.choose_spec hex).1 hnx
            rw [hrem_eq] at hsum0
            cases pc <;> dsimp only [MemK23B0Valid] at hval <;> simp [memK23B0PCRem, memK23Block0Next] at hsum0 hval hnx
            all_goals omega
      | none =>
        cases hc : chPrefixCoords? numRanks numChannels a with
        | none => exact hnone a hr hc
        | some triple =>
          rcases triple with ⟨sr, dr, cr⟩
          have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
          have hsum0 : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
              (s.pc (chPrefixAgent sr.val dr.val cr.val)) = 0 := by
            unfold memK23TotalRem at h0
            have h1 : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                (s.pc (chPrefixAgent sr.val dr.val cr.val)) ≤
                ∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr dr c'
                  (s.pc (chPrefixAgent sr.val dr.val c'.val)) :=
              Finset.single_le_sum (f := fun c' => memK23CursorRemB1 numRanks numChannels numTokens dC sr dr c'
                  (s.pc (chPrefixAgent sr.val dr.val c'.val))) (fun _ _ => Nat.zero_le _) (Finset.mem_univ cr)
            have h2 : (∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr dr c'
                  (s.pc (chPrefixAgent sr.val dr.val c'.val))) ≤
                ∑ d' : Fin numRanks, ∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr d' c'
                  (s.pc (chPrefixAgent sr.val d'.val c'.val)) :=
              Finset.single_le_sum (f := fun d' => ∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr d' c'
                  (s.pc (chPrefixAgent sr.val d'.val c'.val))) (fun _ _ => Nat.zero_le _) (Finset.mem_univ dr)
            have h3 : (∑ d' : Fin numRanks, ∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr d' c'
                  (s.pc (chPrefixAgent sr.val d'.val c'.val))) ≤
                ∑ s' : Fin numRanks, ∑ d' : Fin numRanks, ∑ c' : Fin numChannels,
                  memK23CursorRemB1 numRanks numChannels numTokens dC s' d' c'
                    (s.pc (chPrefixAgent s'.val d'.val c'.val)) :=
              Finset.single_le_sum (f := fun s' => ∑ d' : Fin numRanks, ∑ c' : Fin numChannels,
                  memK23CursorRemB1 numRanks numChannels numTokens dC s' d' c'
                    (s.pc (chPrefixAgent s'.val d'.val c'.val))) (fun _ _ => Nat.zero_le _) (Finset.mem_univ sr)
            omega
          have hsr := hb1 sr dr cr
          cases hpc : s.pc (chPrefixAgent sr.val dr.val cr.val) with
          | none => rfl
          | some cur =>
            rw [hpc] at hsr hsum0
            cases cur with
            | ready pc =>
              simp only [memK23CursorRemB1] at hsum0
              cases pc <;> dsimp only [MemK23B1Valid] at hsr <;> simp [memK23B1PCRem] at hsum0 hsr
            | waiting h t k =>
              obtain ⟨pc, hnx, hval, -⟩ := hsr
              have hex : ∃ pc', memK23Block1Next numRanks numChannels numTokens dC sr dr cr pc' = .emitGroup h t k ∧
                  MemK23B1Valid numChannels numTokens dC cr pc' := ⟨pc, hnx, hval⟩
              simp only [memK23CursorRemB1, hex, ↓reduceDIte] at hsum0
              have hrem_eq := memK23B1PCRem_eq_of_emit (Classical.choose_spec hex).2 hval
                (Classical.choose_spec hex).1 hnx
              rw [hrem_eq] at hsum0
              cases pc <;> dsimp only [MemK23B1Valid] at hval <;> simp [memK23B1PCRem, memK23Block1Next] at hsum0 hval hnx
              all_goals omega
    | succ m ih =>
      intro cs s run hle
      by_cases hzm : memK23TotalRem numRanks numChannels numTokens dE dC s ≤ m
      · exact ih cs s run hzm
      · -- `memK23TotalRem s = m + 1 > 0`: find one enabled step that strictly decreases `memK23TotalRem`!
        obtain ⟨hnone, hb0, hb1, -, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
        have hstep_dec : ∀ (c' : Config MemK23PC) (ch : Choice),
            step l s ch c' →
            memK23TotalRem numRanks numChannels numTokens dE dC c' <
              memK23TotalRem numRanks numChannels numTokens dE dC s →
            ∃ cs' f, Run l s cs' f ∧ Complete f := by
          intro c' ch mv hlt
          obtain ⟨cs', f, r', hc'⟩ := ih (cs ++ [ch]) c' (Run.trans run (.cons mv (.nil _))) (by omega)
          exact ⟨ch :: cs', f, .cons mv r', hc'⟩
        have haccGlobal : ∀ (act : Agent) (kind : AccessKind) (rk : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat) (mode : Mode),
            Event.AccessibleBy l.symm act (.access kind ⟨.global rk, reg, off⟩ mode) := by
          intro act kind rk reg off mode k' p' m' hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨-, rfl, -⟩; simp [AccessibleAt, Accessible, l, memRoutedExtK23LaunchWith]
        have hdec_b0 : ∀ (r : Fin numRanks) (newCur : Option (Cursor MemK23PC)),
            memK23CursorRemB0 numRanks numChannels dE r newCur <
              memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) →
            memK23TotalRem numRanks numChannels numTokens dE dC
              { s with pc := Function.update s.pc (notifyAgent r) newCur } <
              memK23TotalRem numRanks numChannels numTokens dE dC s := by
          intro r newCur hlt
          unfold memK23TotalRem
          have hsum_b1 :
              (∑ sr : Fin numRanks, ∑ dr : Fin numRanks, ∑ cr : Fin numChannels,
                memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                  (Function.update s.pc (notifyAgent r) newCur (chPrefixAgent sr.val dr.val cr.val))) =
              (∑ sr : Fin numRanks, ∑ dr : Fin numRanks, ∑ cr : Fin numChannels,
                memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                  (s.pc (chPrefixAgent sr.val dr.val cr.val))) := by
            refine Finset.sum_congr rfl fun sr _ => Finset.sum_congr rfl fun dr _ => Finset.sum_congr rfl fun cr _ => ?_
            rw [Function.update_of_ne (chPrefixAgent_ne_notifyAgent _ _ _ r)]
          dsimp only; rw [hsum_b1]
          have hsum_lt :
              (∑ r' : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r'
                (Function.update s.pc (notifyAgent r) newCur (notifyAgent r'))) <
              (∑ r' : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r' (s.pc (notifyAgent r'))) := by
            refine Finset.sum_lt_sum (fun r' _ => ?_) ⟨r, Finset.mem_univ r, by simpa using hlt⟩
            by_cases hrr : r' = r
            · subst hrr; simp [Nat.le_of_lt hlt]
            · rw [Function.update_of_ne (fun h => hrr (notifyAgent_injective h))]
          omega
        have hdec_b1 : ∀ (sr dr : Fin numRanks) (cr : Fin numChannels) (newCur : Option (Cursor MemK23PC)),
            memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr newCur <
              memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr (s.pc (chPrefixAgent sr.val dr.val cr.val)) →
            memK23TotalRem numRanks numChannels numTokens dE dC
              { s with pc := Function.update s.pc (chPrefixAgent sr.val dr.val cr.val) newCur } <
              memK23TotalRem numRanks numChannels numTokens dE dC s := by
          intro sr dr cr newCur hlt
          unfold memK23TotalRem
          have hsum_b0 :
              (∑ r' : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r'
                (Function.update s.pc (chPrefixAgent sr.val dr.val cr.val) newCur (notifyAgent r'))) =
              (∑ r' : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r' (s.pc (notifyAgent r'))) := by
            refine Finset.sum_congr rfl fun r' _ => ?_
            rw [Function.update_of_ne (Ne.symm (chPrefixAgent_ne_notifyAgent _ _ _ r'))]
          dsimp only; rw [hsum_b0]
          have hlt_c :
              (∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr dr c'
                (Function.update s.pc (chPrefixAgent sr.val dr.val cr.val) newCur (chPrefixAgent sr.val dr.val c'.val))) <
              (∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr dr c'
                (s.pc (chPrefixAgent sr.val dr.val c'.val))) := by
            refine Finset.sum_lt_sum (fun c' _ => ?_) ⟨cr, Finset.mem_univ cr, by simpa using hlt⟩
            by_cases hcc : c' = cr
            · subst hcc; simp [Nat.le_of_lt hlt]
            · rw [Function.update_of_ne (fun h => hcc (Fin.ext (chPrefixAgent_inj h).2.2))]
          have hlt_d :
              (∑ d' : Fin numRanks, ∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr d' c'
                (Function.update s.pc (chPrefixAgent sr.val dr.val cr.val) newCur (chPrefixAgent sr.val d'.val c'.val))) <
              (∑ d' : Fin numRanks, ∑ c' : Fin numChannels, memK23CursorRemB1 numRanks numChannels numTokens dC sr d' c'
                (s.pc (chPrefixAgent sr.val d'.val c'.val))) := by
            refine Finset.sum_lt_sum (fun d' _ => ?_) ⟨dr, Finset.mem_univ dr, hlt_c⟩
            by_cases hdd : d' = dr
            · subst hdd; exact Nat.le_of_lt hlt_c
            · apply le_of_eq; refine Finset.sum_congr rfl fun c' _ => ?_
              rw [Function.update_of_ne (fun h => hdd (Fin.ext (chPrefixAgent_inj h).2.1))]
          have hlt_s :
              (∑ s' : Fin numRanks, ∑ d' : Fin numRanks, ∑ c' : Fin numChannels,
                memK23CursorRemB1 numRanks numChannels numTokens dC s' d' c'
                  (Function.update s.pc (chPrefixAgent sr.val dr.val cr.val) newCur (chPrefixAgent s'.val d'.val c'.val))) <
              (∑ s' : Fin numRanks, ∑ d' : Fin numRanks, ∑ c' : Fin numChannels,
                memK23CursorRemB1 numRanks numChannels numTokens dC s' d' c'
                  (s.pc (chPrefixAgent s'.val d'.val c'.val))) := by
            refine Finset.sum_lt_sum (fun s' _ => ?_) ⟨sr, Finset.mem_univ sr, hlt_d⟩
            by_cases hss : s' = sr
            · subst hss; exact Nat.le_of_lt hlt_d
            · apply le_of_eq; refine Finset.sum_congr rfl fun d' _ => Finset.sum_congr rfl fun c' _ => ?_
              rw [Function.update_of_ne (fun h => hss (Fin.ext (chPrefixAgent_inj h).1))]
          omega
        -- Priority 1: any Block 0 agent at `.ready` or `.waiting` on a non-wait event
        by_cases hB0NonWait : ∃ r : Fin numRanks,
            (∃ pc, s.pc (notifyAgent r) = some (.ready pc)) ∨
            (∃ h k pc, s.pc (notifyAgent r) = some (.waiting h [] k) ∧
              memK23Block0Next numRanks numChannels dE r pc = .emitGroup h [] k ∧
              pc ≠ .b0Bar1Wait ∧ pc ≠ .b0Bar2Wait)
        · rcases hB0NonWait with ⟨r, ⟨pc, hat⟩ | ⟨h, k, pc, hat, hnx, hnw1, hnw2⟩⟩
          · -- Segment step on `notifyAgent r`
            have hsr := hb0 r; rw [hat] at hsr
            have mv := sl.step_segment run hat
            refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
            have hlt : memK23CursorRemB0 numRanks numChannels dE r (((l.program (notifyAgent r)).next pc s.mem).cursor) <
                memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
              rw [hat]
              simp only [l, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent]
              cases hnx : memK23Block0Next numRanks numChannels dE r pc with
              | finish =>
                simp only [Next.cursor, memK23CursorRemB0]
                cases pc <;> dsimp only [MemK23B0Valid] at hsr <;> simp [memK23Block0Next, memK23B0PCRem] at hnx hsr ⊢
              | emitGroup h0 t0 k0 =>
                simp only [Next.cursor, memK23CursorRemB0]
                have hex : ∃ pc', memK23Block0Next numRanks numChannels dE r pc' = .emitGroup h0 t0 k0 ∧
                    MemK23B0Valid numRanks numChannels pc' := ⟨pc, hnx, hsr.1⟩
                rw [dif_pos hex]
                rw [memK23B0PCRem_eq_of_emit (Classical.choose_spec hex).2 hsr.1 (Classical.choose_spec hex).1 hnx]
                cases pc <;> dsimp only [MemK23B0Valid] at hsr <;> simp [memK23B0PCRem] at hsr ⊢
            exact hdec_b0 r _ hlt
          · -- Fire step on `notifyAgent r` (non-wait)
            have hsr := hb0 r; rw [hat] at hsr
            obtain ⟨pc', hnx', hval', -⟩ := hsr
            have hrem_pc : memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) =
                2 * memK23B0PCRem numRanks numChannels pc' - 1 := by
              rw [hat]; simp only [memK23CursorRemB0]
              have hex : ∃ p0, memK23Block0Next numRanks numChannels dE r p0 = .emitGroup h [] k ∧
                  MemK23B0Valid numRanks numChannels p0 := ⟨pc', hnx', hval'⟩
              rw [dif_pos hex]
              rw [memK23B0PCRem_eq_of_emit (Classical.choose_spec hex).2 hval' (Classical.choose_spec hex).1 hnx']
            have hpc_nw1 : pc' ≠ .b0Bar1Wait := by
              intro h1; subst h1
              have heq := hnx.trans hnx'.symm
              cases pc <;> simp only [memK23Block0Next] at hnx heq
              all_goals first | exact hnw1 rfl | exact hnw2 rfl | (split_ifs at hnx heq <;> cases heq) | cases heq
            have hpc_nw2 : pc' ≠ .b0Bar2Wait := by
              intro h2; subst h2
              have heq := hnx.trans hnx'.symm
              cases pc <;> simp only [memK23Block0Next] at hnx heq
              all_goals first | exact hnw1 rfl | exact hnw2 rfl | (split_ifs at hnx heq <;> cases heq) | cases heq
            cases pc' with
            | b0LdNumTok peer =>
              dsimp only [MemK23B0Valid] at hval'; simp only [memK23Block0Next, hval', ↓reduceIte] at hnx'; cases hnx'
              have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.load _ _ _)
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r
                  (some (.ready (.b0StPerRank peer (readNatLoad [some (s.mem.cell (numTokensPerRankAddr r.val peer))])))) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0, memK23B0PCRem]; omega
              exact hdec_b0 r _ hlt
            | b0StPerRank peer cnt =>
              dsimp only [MemK23B0Valid] at hval'; simp only [memK23Block0Next, hval', ↓reduceIte] at hnx'; cases hnx'
              have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.store _ _ _ _)
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r
                  (some (.ready (if peer + 1 < numRanks then .b0LdNumTok (peer + 1) else .b0Bar1Arrive))) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0]
                split_ifs <;> simp only [memK23B0PCRem] <;> omega
              exact hdec_b0 r _ hlt
            | b0Bar1Arrive =>
              simp only [memK23Block0Next] at hnx'; cases hnx'
              have mv := sl.step_fire_singleton run hat
                (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm)
                (Fire.bump _ ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
                  (Counter.value l.initialCount s.trace notifyBarrierCounter) (fun _ => rfl))
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r (some (.ready .b0Bar1Wait)) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0, memK23B0PCRem]; omega
              exact hdec_b0 r _ hlt
            | b0Bar1Wait => exact (hpc_nw1 rfl).elim
            | b0LdPrefix src acc =>
              dsimp only [MemK23B0Valid] at hval'; simp only [memK23Block0Next, hval', ↓reduceIte] at hnx'; cases hnx'
              have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.load _ _ _)
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r
                  (some (.ready (.b0StPrefix src (acc + readNatLoad [some (s.mem.cell (perRankBufAddr src r.val))])))) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0, memK23B0PCRem]; omega
              exact hdec_b0 r _ hlt
            | b0StPrefix src acc =>
              dsimp only [MemK23B0Valid] at hval'; simp only [memK23Block0Next, hval', ↓reduceIte] at hnx'; cases hnx'
              have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.store _ _ _ _)
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r
                  (some (.ready (if src + 1 < numRanks then .b0LdPrefix (src + 1) acc else if 0 < numChannels then .b0ZeroCtrl 0 else .b0Bar2Arrive))) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0]
                split_ifs <;> simp only [memK23B0PCRem] <;> omega
              exact hdec_b0 r _ hlt
            | b0ZeroCtrl idx =>
              dsimp only [MemK23B0Valid] at hval'; simp only [memK23Block0Next, hval', ↓reduceIte] at hnx'; cases hnx'
              have haccZ : Event.AccessibleBy l.symm (notifyAgent r)
                  (.access .store (extCtrlAddr (idx / 4 / numRanks) (idx / 4 % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩) .plain) := by
                have hsp := extCtrlAddr_space (idx / 4 / numRanks) (idx / 4 % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
                rcases hp : extCtrlAddr (idx / 4 / numRanks) (idx / 4 % numRanks) r.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩ with ⟨sp, reg, off⟩
                simp only [hp] at hsp; subst hsp; exact haccGlobal _ _ _ _ _ _
              have mv := sl.step_fire_singleton run hat haccZ (Fire.store _ _ _ _)
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r
                  (some (.ready (if idx + 1 < 4 * numChannels * numRanks then .b0ZeroCtrl (idx + 1) else .b0Bar2Arrive))) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0]
                split_ifs <;> simp only [memK23B0PCRem] <;> omega
              exact hdec_b0 r _ hlt
            | b0Bar2Arrive =>
              simp only [memK23Block0Next] at hnx'; cases hnx'
              have mv := sl.step_fire_singleton run hat
                (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm)
                (Fire.bump _ ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
                  (Counter.value l.initialCount s.trace notifyBarrierCounter) (fun _ => rfl))
              refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
              have hlt : memK23CursorRemB0 numRanks numChannels dE r (some (.ready .b0Bar2Wait)) <
                  memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB0, memK23B0PCRem]; omega
              exact hdec_b0 r _ hlt
            | b0Bar2Wait => exact (hpc_nw2 rfl).elim
            | _ => simp [memK23Block0Next] at hnx'
        -- Priority 2: any Block 1..numRanks agent at `.ready` or `.waiting` on a non-wait event
        · by_cases hB1NonWait : ∃ (sr dr : Fin numRanks) (cr : Fin numChannels),
              (∃ pc, s.pc (chPrefixAgent sr.val dr.val cr.val) = some (.ready pc)) ∨
              (∃ h k pc, s.pc (chPrefixAgent sr.val dr.val cr.val) = some (.waiting h [] k) ∧
                memK23Block1Next numRanks numChannels numTokens dC sr dr cr pc = .emitGroup h [] k ∧
                ∀ cnt, pc ≠ .b1BarWait cnt)
          · rcases hB1NonWait with ⟨sr, dr, cr, ⟨pc, hat⟩ | ⟨h, k, pc, hat, hnx, hnw⟩⟩
            · have hsr := hb1 sr dr cr; rw [hat] at hsr
              have mv := sl.step_segment run hat
              refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
              have hnr0 : notifyRank? numRanks (chPrefixAgent sr.val dr.val cr.val) = none := by
                cases h : notifyRank? numRanks (chPrefixAgent sr.val dr.val cr.val) with
                | none => rfl
                | some r => exact absurd (notifyRank?_eq_some_iff.mp h) (chPrefixAgent_ne_notifyAgent _ _ _ r)
              have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                  (((l.program (chPrefixAgent sr.val dr.val cr.val)).next pc s.mem).cursor) <
                  memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                    (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                rw [hat]
                simp only [l, memRoutedExtK23LaunchWith, hnr0, chPrefixCoords?_chPrefixAgent]
                cases hnx : memK23Block1Next numRanks numChannels numTokens dC sr dr cr pc with
                | finish =>
                  simp only [Next.cursor, memK23CursorRemB1]
                  cases pc <;> dsimp only [MemK23B1Valid] at hsr <;> simp [memK23Block1Next, memK23B1PCRem] at hnx hsr ⊢
                | emitGroup h0 t0 k0 =>
                  simp only [Next.cursor, memK23CursorRemB1]
                  have hex : ∃ pc', memK23Block1Next numRanks numChannels numTokens dC sr dr cr pc' = .emitGroup h0 t0 k0 ∧
                      MemK23B1Valid numChannels numTokens dC cr pc' := ⟨pc, hnx, hsr.1⟩
                  rw [dif_pos hex]
                  rw [memK23B1PCRem_eq_of_emit (Classical.choose_spec hex).2 hsr.1 (Classical.choose_spec hex).1 hnx]
                  cases pc <;> dsimp only [MemK23B1Valid] at hsr <;> simp [memK23B1PCRem] at hsr ⊢
              exact hdec_b1 sr dr cr _ hlt
            · have hsr := hb1 sr dr cr; rw [hat] at hsr
              obtain ⟨pc', hnx', hval', -⟩ := hsr
              have hrem_pc : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                  (s.pc (chPrefixAgent sr.val dr.val cr.val)) =
                  2 * memK23B1PCRem numChannels numTokens cr.val pc' - 1 := by
                rw [hat]; simp only [memK23CursorRemB1]
                have hex : ∃ p0, memK23Block1Next numRanks numChannels numTokens dC sr dr cr p0 = .emitGroup h [] k ∧
                    MemK23B1Valid numChannels numTokens dC cr p0 := ⟨pc', hnx', hval'⟩
                rw [dif_pos hex]
                rw [memK23B1PCRem_eq_of_emit (Classical.choose_spec hex).2 hval' (Classical.choose_spec hex).1 hnx']
              have hpc_nw : ∀ cnt, pc' ≠ .b1BarWait cnt := by
                intro cnt heq'; subst heq'
                have heq := hnx.trans hnx'.symm
                cases pc <;> simp only [memK23Block1Next] at hnx heq
                all_goals first | exact hnw _ rfl | (split_ifs at hnx heq <;> cases heq)
              cases pc' with
              | b1LdTok tok acc =>
                dsimp only [MemK23B1Valid] at hval'; simp only [memK23Block1Next, hval'.2, ↓reduceIte] at hnx'; cases hnx'
                have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.load _ _ _)
                refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
                have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                    (some (.ready (let acc' := acc + if readBoolLoad [some (s.mem.cell (isTokenInRankAddr sr.val tok dr.val))] then 1 else 0
                      if tok + 1 < k23TokenEnd numChannels numTokens cr.val then .b1LdTok (tok + 1) acc' else .b1StCount acc'))) <
                    memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                      (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB1]
                  split_ifs <;> simp only [memK23B1PCRem] <;> omega
                exact hdec_b1 sr dr cr _ hlt
              | b1StCount cnt =>
                simp only [memK23Block1Next] at hnx'; cases hnx'
                have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.store _ _ _ _)
                refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
                have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                    (some (.ready (if dC = Bool.true then (if cr.val = 0 ∧ 1 < numChannels then .b1PrefixLd 1 cnt else .done) else .b1BarArrive cnt))) <
                    memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                      (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB1]
                  split_ifs <;> simp only [memK23B1PCRem] <;> omega
                exact hdec_b1 sr dr cr _ hlt
              | b1BarArrive cnt =>
                simp only [memK23Block1Next] at hnx'; cases hnx'
                have mv := sl.step_fire_singleton run hat
                  (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, chPrefixBarCounter] at hm)
                  (Fire.bump _ ⟨chPrefixBarCounter sr.val dr.val, .add, 1, .atomic .cta .release⟩
                    (Counter.value l.initialCount s.trace (chPrefixBarCounter sr.val dr.val)) (fun _ => rfl))
                refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
                have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr (some (.ready (.b1BarWait cnt))) <
                    memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                      (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB1, memK23B1PCRem]; omega
                exact hdec_b1 sr dr cr _ hlt
              | b1BarWait cnt => exact (hpc_nw cnt rfl).elim
              | b1PrefixLd i acc =>
                dsimp only [MemK23B1Valid] at hval'; simp only [memK23Block1Next, hval'.2.2, ↓reduceIte] at hnx'; cases hnx'
                have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.load _ _ _)
                refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
                have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                    (some (.ready (.b1PrefixSt i (acc + readNatLoad [some (s.mem.cell (chPrefixAddr sr.val dr.val i))])))) <
                    memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                      (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB1, memK23B1PCRem]; omega
                exact hdec_b1 sr dr cr _ hlt
              | b1PrefixSt i acc =>
                dsimp only [MemK23B1Valid] at hval'; simp only [memK23Block1Next, hval'.2.2, ↓reduceIte] at hnx'; cases hnx'
                have mv := sl.step_fire_singleton run hat (haccGlobal _ _ _ _ _ _) (Fire.store _ _ _ _)
                refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
                have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                    (some (.ready (if i + 1 < numChannels then .b1PrefixLd (i + 1) acc else .done))) <
                    memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                      (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB1]
                  split_ifs <;> simp only [memK23B1PCRem] <;> omega
                exact hdec_b1 sr dr cr _ hlt
              | _ => simp [memK23Block1Next] at hnx'
          -- Priority 3: Every live agent is at a barrier wait (`b1BarWait`, `b0Bar1Wait`, or `b0Bar2Wait`)!
          · by_cases hB1Wait : ∃ (sr dr : Fin numRanks) (cr : Fin numChannels) (h : Emission)
                (k : List (Option MemCell) → MemK23PC) (cnt : Nat),
                s.pc (chPrefixAgent sr.val dr.val cr.val) = some (.waiting h [] k) ∧
                memK23Block1Next numRanks numChannels numTokens dC sr dr cr (.b1BarWait cnt) = .emitGroup h [] k
            · rcases hB1Wait with ⟨sr, dr, cr, h, k, cnt, hat, hnx⟩
              have hsr := hb1 sr dr cr; rw [hat] at hsr
              obtain ⟨pc0, hnx0, hval0, -⟩ := hsr
              have hdC_false : dC = Bool.false := by
                have heq := hnx.trans hnx0.symm
                cases pc0 <;> simp only [memK23Block1Next] at hnx0 heq
                all_goals first | exact hval0 | (split_ifs at hnx0 heq <;> cases heq)
              -- Every `c' : Fin numChannels` in CTA `(sr, dr)` has ≥ 1 arrival on `chPrefixBarCounter sr dr`
              have hall_arr : ∀ a ∈ chPrefixRoster numChannels sr.val dr.val,
                  1 ≤ Trace.arrivals s.trace a (chPrefixBarCounter sr.val dr.val) := by
                intro a ha
                obtain ⟨c', -, rfl⟩ := List.mem_map.mp ha
                rw [actorBarTrace_arrivals_eq _ (by simp [chPrefixBarCounter, Counter.IsBarrier])]
                have hsc := hb1 sr dr c'
                cases hpc : s.pc (chPrefixAgent sr.val dr.val c'.val) with
                | none =>
                  rw [hpc] at hsc; rw [hsc, hdC_false]; simp [expectedOneRoundCtaBar, Trace.arrivals, Event.bump?]
                | some cur =>
                  cases cur with
                  | ready pc => exact absurd ⟨sr, dr, c', Or.inl ⟨pc, hpc⟩⟩ hB1NonWait
                  | waiting h' t' k' =>
                    obtain ⟨-, rfl, -⟩ := (sl.run_invariants run).2.2.2 _ h' t' k' hpc
                    rw [hpc] at hsc; obtain ⟨pc', hnx', -, hbar'⟩ := hsc
                    have hmust : ∃ cnt', pc' = .b1BarWait cnt' := by
                      by_contra hno
                      exact hB1NonWait ⟨sr, dr, c', Or.inr ⟨h', k', pc', hpc, hnx', fun cnt' heq => hno ⟨cnt', heq⟩⟩⟩
                    obtain ⟨cnt', rfl⟩ := hmust
                    rw [hbar']; simp [memK23B1BarStage, expectedOneRoundCtaBar, Trace.arrivals, Event.bump?]
              have hge : 1 * numChannels ≤ Counter.value l.initialCount s.trace (chPrefixBarCounter sr.val dr.val) := by
                rw [memK23_counterValue_b1 run sr dr]
                simpa [chPrefixRoster_length] using sum_ge_mul_length hall_arr
              simp only [memK23Block1Next] at hnx; cases hnx
              have mv := sl.step_fire_singleton run hat
                (fun _ _ _ hm => by simp [Event.accesses, chPrefixBarCounter] at hm)
                (Fire.wait _ (chPrefixBarCounter sr.val dr.val) .ge (1 * numChannels) (.atomic .cta .acquire) _ rfl hge)
              refine hstep_dec _ (.agent (chPrefixAgent sr.val dr.val cr.val)) mv ?_
              have hrem_pc : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                  (s.pc (chPrefixAgent sr.val dr.val cr.val)) =
                  2 * memK23B1PCRem numChannels numTokens cr.val (.b1BarWait cnt) - 1 := by
                rw [hat]; simp only [memK23CursorRemB1]
                have hex : ∃ p0, memK23Block1Next numRanks numChannels numTokens dC sr dr cr p0 = .emitGroup _ [] _ ∧
                    MemK23B1Valid numChannels numTokens dC cr p0 := ⟨.b1BarWait cnt, rfl, hdC_false⟩
                rw [dif_pos hex]
                rw [memK23B1PCRem_eq_of_emit (pc₂ := .b1BarWait cnt) (Classical.choose_spec hex).2 hdC_false
                  (Classical.choose_spec hex).1 rfl]
              have hlt : memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                  (some (.ready (if cr.val = 0 ∧ 1 < numChannels then .b1PrefixLd 1 cnt else .done))) <
                  memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                    (s.pc (chPrefixAgent sr.val dr.val cr.val)) := by
                rw [hrem_pc]; simp only [memK23CursorRemB1]
                split_ifs <;> simp only [memK23B1PCRem] <;> omega
              exact hdec_b1 sr dr cr _ hlt
            · -- No Block 1 agent is live; must have a Block 0 agent at `b0Bar1Wait` or `b0Bar2Wait`!
              by_cases hB0W1 : ∃ r : Fin numRanks, ∃ h k,
                  s.pc (notifyAgent r) = some (.waiting h [] k) ∧
                  memK23Block0Next numRanks numChannels dE r .b0Bar1Wait = .emitGroup h [] k
              · rcases hB0W1 with ⟨r, h, k, hat, hnx⟩
                have hall_arr : ∀ a ∈ notifyRoster numRanks,
                    1 ≤ Trace.arrivals s.trace a notifyBarrierCounter := by
                  intro a ha
                  obtain ⟨r', -, rfl⟩ := List.mem_map.mp ha
                  rw [actorBarTrace_arrivals_eq _ (by simp [notifyBarrierCounter, Counter.IsBarrier])]
                  have hsr := hb0 r'
                  cases hpc : s.pc (notifyAgent r') with
                  | none => rw [hpc] at hsr; rw [hsr]; simp [expectedTwoRoundBar, Trace.arrivals, Event.bump?]
                  | some cur =>
                    cases cur with
                    | ready pc => exact absurd ⟨r', Or.inl ⟨pc, hpc⟩⟩ hB0NonWait
                    | waiting h' t' k' =>
                      obtain ⟨-, rfl, -⟩ := (sl.run_invariants run).2.2.2 _ h' t' k' hpc
                      rw [hpc] at hsr; obtain ⟨pc', hnx', -, hbar'⟩ := hsr
                      have hmust : pc' = .b0Bar1Wait ∨ pc' = .b0Bar2Wait := by
                        by_contra hno
                        exact hB0NonWait ⟨r', Or.inr ⟨h', k', pc', hpc, hnx', fun h1 => hno (Or.inl h1), fun h2 => hno (Or.inr h2)⟩⟩
                      rcases hmust with rfl | rfl <;> rw [hbar'] <;> simp [memK23B0BarStage, expectedTwoRoundBar, Trace.arrivals, Event.bump?]
                have hge : 1 * numRanks ≤ Counter.value l.initialCount s.trace notifyBarrierCounter := by
                  rw [memK23_counterValue_b0 run]
                  simpa [notifyRoster_length] using sum_ge_mul_length hall_arr
                simp only [memK23Block0Next] at hnx; cases hnx
                have mv := sl.step_fire_singleton run hat
                  (fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm)
                  (Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) (memK23ExitMode dE) _ rfl hge)
                refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
                have hrem_pc : memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) =
                    2 * memK23B0PCRem numRanks numChannels .b0Bar1Wait - 1 := by
                  rw [hat]; simp only [memK23CursorRemB0]
                  have hex : ∃ p0, memK23Block0Next numRanks numChannels dE r p0 = .emitGroup _ [] _ ∧
                      MemK23B0Valid numRanks numChannels p0 := ⟨.b0Bar1Wait, rfl, trivial⟩
                  rw [dif_pos hex]
                  rw [memK23B0PCRem_eq_of_emit (pc₂ := .b0Bar1Wait) (Classical.choose_spec hex).2 trivial
                    (Classical.choose_spec hex).1 rfl]
                have hlt : memK23CursorRemB0 numRanks numChannels dE r (some (.ready (.b0LdPrefix 0 0))) <
                    memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB0, memK23B0PCRem]; omega
                exact hdec_b0 r _ hlt
              · -- Must have a Block 0 agent at `b0Bar2Wait`!
                have hB0W2 : ∃ r : Fin numRanks, ∃ h k,
                    s.pc (notifyAgent r) = some (.waiting h [] k) ∧
                    memK23Block0Next numRanks numChannels dE r .b0Bar2Wait = .emitGroup h [] k := by
                  by_contra hnone2
                  have hzero : memK23TotalRem numRanks numChannels numTokens dE dC s = 0 := by
                    unfold memK23TotalRem
                    have hz0 : (∑ r : Fin numRanks, memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r))) = 0 := by
                      refine Finset.sum_eq_zero fun r _ => ?_
                      cases hpc : s.pc (notifyAgent r) with
                      | none => rfl
                      | some cur =>
                        cases cur with
                        | ready pc => exact absurd ⟨r, Or.inl ⟨pc, hpc⟩⟩ hB0NonWait
                        | waiting h' t' k' =>
                          obtain ⟨-, rfl, -⟩ := (sl.run_invariants run).2.2.2 _ h' t' k' hpc
                          have hsr := hb0 r; rw [hpc] at hsr
                          obtain ⟨pc', hnx', -, -⟩ := hsr
                          by_cases h1 : pc' = .b0Bar1Wait
                          · subst h1; exact absurd ⟨r, h', k', hpc, hnx'⟩ hB0W1
                          · by_cases h2 : pc' = .b0Bar2Wait
                            · subst h2; exact absurd ⟨r, h', k', hpc, hnx'⟩ hnone2
                            · exact absurd ⟨r, Or.inr ⟨h', k', pc', hpc, hnx', h1, h2⟩⟩ hB0NonWait
                    have hz1 : (∑ sr : Fin numRanks, ∑ dr : Fin numRanks, ∑ cr : Fin numChannels,
                        memK23CursorRemB1 numRanks numChannels numTokens dC sr dr cr
                          (s.pc (chPrefixAgent sr.val dr.val cr.val))) = 0 := by
                      refine Finset.sum_eq_zero fun sr _ => Finset.sum_eq_zero fun dr _ => Finset.sum_eq_zero fun cr _ => ?_
                      cases hpc : s.pc (chPrefixAgent sr.val dr.val cr.val) with
                      | none => rfl
                      | some cur =>
                        cases cur with
                        | ready pc => exact absurd ⟨sr, dr, cr, Or.inl ⟨pc, hpc⟩⟩ hB1NonWait
                        | waiting h' t' k' =>
                          obtain ⟨-, rfl, -⟩ := (sl.run_invariants run).2.2.2 _ h' t' k' hpc
                          have hsr := hb1 sr dr cr; rw [hpc] at hsr
                          obtain ⟨pc', hnx', -, -⟩ := hsr
                          by_cases hw : ∃ cnt, pc' = .b1BarWait cnt
                          · obtain ⟨cnt, rfl⟩ := hw; exact absurd ⟨sr, dr, cr, h', k', cnt, hpc, hnx'⟩ hB1Wait
                          · exact absurd ⟨sr, dr, cr, Or.inr ⟨h', k', pc', hpc, hnx', fun cnt heq => hw ⟨cnt, heq⟩⟩⟩ hB1NonWait
                    omega
                  omega
                rcases hB0W2 with ⟨r, h, k, hat, hnx⟩
                have hall_arr : ∀ a ∈ notifyRoster numRanks,
                    2 ≤ Trace.arrivals s.trace a notifyBarrierCounter := by
                  intro a ha
                  obtain ⟨r', -, rfl⟩ := List.mem_map.mp ha
                  rw [actorBarTrace_arrivals_eq _ (by simp [notifyBarrierCounter, Counter.IsBarrier])]
                  have hsr := hb0 r'
                  cases hpc : s.pc (notifyAgent r') with
                  | none => rw [hpc] at hsr; rw [hsr]; simp [expectedTwoRoundBar, Trace.arrivals, Event.bump?]
                  | some cur =>
                    cases cur with
                    | ready pc => exact absurd ⟨r', Or.inl ⟨pc, hpc⟩⟩ hB0NonWait
                    | waiting h' t' k' =>
                      obtain ⟨-, rfl, -⟩ := (sl.run_invariants run).2.2.2 _ h' t' k' hpc
                      rw [hpc] at hsr; obtain ⟨pc', hnx', -, hbar'⟩ := hsr
                      have hmust : pc' = .b0Bar2Wait := by
                        by_contra h2
                        by_cases h1 : pc' = .b0Bar1Wait
                        · subst h1; exact hB0W1 ⟨r', h', k', hpc, hnx'⟩
                        · exact hB0NonWait ⟨r', Or.inr ⟨h', k', pc', hpc, hnx', h1, h2⟩⟩
                      subst hmust; rw [hbar']; simp [memK23B0BarStage, expectedTwoRoundBar, Trace.arrivals, Event.bump?]
                have hge : 2 * numRanks ≤ Counter.value l.initialCount s.trace notifyBarrierCounter := by
                  rw [memK23_counterValue_b0 run]
                  simpa [notifyRoster_length] using sum_ge_mul_length hall_arr
                simp only [memK23Block0Next] at hnx; cases hnx
                have mv := sl.step_fire_singleton run hat
                  (fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm)
                  (Fire.wait _ notifyBarrierCounter .ge (2 * numRanks) (memK23ExitMode dE) _ rfl hge)
                refine hstep_dec _ (.agent (notifyAgent r)) mv ?_
                have hrem_pc : memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) =
                    2 * memK23B0PCRem numRanks numChannels .b0Bar2Wait - 1 := by
                  rw [hat]; simp only [memK23CursorRemB0]
                  have hex : ∃ p0, memK23Block0Next numRanks numChannels dE r p0 = .emitGroup _ [] _ ∧
                      MemK23B0Valid numRanks numChannels p0 := ⟨.b0Bar2Wait, rfl, trivial⟩
                  rw [dif_pos hex]
                  rw [memK23B0PCRem_eq_of_emit (pc₂ := .b0Bar2Wait) (Classical.choose_spec hex).2 trivial
                    (Classical.choose_spec hex).1 rfl]
                have hlt : memK23CursorRemB0 numRanks numChannels dE r (some (.ready .done)) <
                    memK23CursorRemB0 numRanks numChannels dE r (s.pc (notifyAgent r)) := by
                  rw [hrem_pc]; simp only [memK23CursorRemB0, memK23B0PCRem]; omega
                exact hdec_b0 r _ hlt
  intro cs s run
  exact hgo (memK23TotalRem numRanks numChannels numTokens dE dC s) cs s run (Nat.le_refl _)

/-- UNSIGNED. **Unconditional `Completes` for repaired `memRoutedExtK23Launch`** (exists a
complete, race-free run from EVERY initial state `σ₀`). -/
theorem memRoutedExtK23_completes (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    Completes (memRoutedExtK23Launch numRanks numChannels numTokens) σ₀ := by
  obtain ⟨sched, f, run, comp⟩ :=
    memRoutedExtK23_canCompleteFromEveryPrefix numRanks numChannels numTokens Bool.false Bool.false σ₀ [] _ (.nil _)
  exact ⟨sched, f, run, comp, memRoutedExtK23_drf numRanks numChannels numTokens σ₀ sched f run⟩

/-! ### 1.5 Functional Memory Invariant, `ImplementsAll`, Discharge, & Negative Controls -/

private def b0PastStPerRank (peer : Nat) : MemK23PC → Prop
  | .b0LdNumTok p => peer < p
  | .b0StPerRank p _ => peer < p
  | .b0Bar1Arrive | .b0Bar1Wait | .b0LdPrefix _ _ | .b0StPrefix _ _
  | .b0ZeroCtrl _ | .b0Bar2Arrive | .b0Bar2Wait | .done => True
  | _ => False

private def b0PastStPrefix (src : Nat) : MemK23PC → Prop
  | .b0LdPrefix s _ => src < s
  | .b0StPrefix s _ => src < s
  | .b0ZeroCtrl _ | .b0Bar2Arrive | .b0Bar2Wait | .done => True
  | _ => False

private def b0PastZeroCtrl (idx : Nat) : MemK23PC → Prop
  | .b0ZeroCtrl k => idx < k
  | .b0Bar2Arrive | .b0Bar2Wait | .done => True
  | _ => False

private def b1PastStCount : MemK23PC → Prop
  | .b1BarArrive _ | .b1BarWait _ | .b1PrefixLd _ _ | .b1PrefixSt _ _ | .done => True
  | _ => False

private def b1PastPrefixSt (i : Nat) : MemK23PC → Prop
  | .b1PrefixLd k _ => i < k
  | .b1PrefixSt k _ => i < k
  | .done => True
  | _ => False

private def b0CursorSat (numRanks numChannels : Nat) (r : Fin numRanks)
    (P : MemK23PC → Prop) : Option (Cursor MemK23PC) → Prop
  | none => True
  | some (.ready pc) => P pc
  | some (.waiting h t k) =>
    ∀ pc, memK23Block0Next numRanks numChannels Bool.false r pc = .emitGroup h t k →
      MemK23B0Valid numRanks numChannels pc → P pc

private def b1CursorSat (numRanks numChannels numTokens : Nat) (s d : Fin numRanks)
    (c : Fin numChannels) (P : MemK23PC → Prop) : Option (Cursor MemK23PC) → Prop
  | none => True
  | some (.ready pc) => P pc
  | some (.waiting h t k) =>
    ∀ pc, memK23Block1Next numRanks numChannels numTokens Bool.false s d c pc = .emitGroup h t k →
      MemK23B1Valid numChannels numTokens Bool.false c pc → P pc

/-- Helper: `b0` accumulator correctness predicate for block 0 PCs. -/
private def MemK23B0AccOk (σ₀ : DistState) (r : Fin numRanks) : MemK23PC → Prop
  | .b0StPerRank peer cnt => cnt = ((σ₀.cell (numTokensPerRankAddr r.val peer)).readAs .nat).getD 0
  | .b0LdPrefix src acc =>
    acc = ∑ s' ∈ Finset.range src, ((σ₀.cell (numTokensPerRankAddr s' r.val)).readAs .nat).getD 0
  | .b0StPrefix src acc => acc = memK23RankPrefixSum σ₀ src r.val
  | _ => True

/-- Helper: `b1` accumulator correctness predicate for block `1..numRanks` PCs. -/
private def MemK23B1AccOk (σ₀ : DistState) (numChannels numTokens : Nat)
    (s d : Fin numRanks) (c : Fin numChannels) : MemK23PC → Prop
  | .b1LdTok t acc => acc = memK23RangeCount σ₀ s.val d.val (k23TokenStart numChannels numTokens c.val) t
  | .b1StCount cnt | .b1BarArrive cnt =>
    cnt = memK23ChCount σ₀ numChannels numTokens s.val d.val c.val
  | .b1BarWait cnt =>
    (c.val = 0 ∧ 1 < numChannels) → cnt = memK23ChCount σ₀ numChannels numTokens s.val d.val c.val
  | .b1PrefixLd i acc =>
    acc = ∑ c' ∈ Finset.range i, memK23ChCount σ₀ numChannels numTokens s.val d.val c'
  | .b1PrefixSt i acc =>
    acc = memK23ChPrefixSum σ₀ numChannels numTokens s.val d.val i
  | _ => True

/-- Functional memory invariant for repaired `memRoutedExtK23Launch` from ANY initial state `σ₀`. -/
private def MemK23MemInv (numRanks numChannels numTokens : Nat) (σ₀ : DistState)
    (f : Config MemK23PC) : Prop :=
  -- Block 0 accumulators & written cells
  (∀ r : Fin numRanks, b0CursorSat numRanks numChannels r (MemK23B0AccOk σ₀ r) (f.pc (notifyAgent r))) ∧
  (∀ (r : Fin numRanks) (peer : Fin numRanks),
    b0CursorSat numRanks numChannels r (b0PastStPerRank peer.val) (f.pc (notifyAgent r)) →
    f.mem.cell (perRankBufAddr r.val peer.val) =
      .of .nat (((σ₀.cell (numTokensPerRankAddr r.val peer.val)).readAs .nat).getD 0)) ∧
  (∀ (src r : Fin numRanks),
    b0CursorSat numRanks numChannels r (b0PastStPrefix src.val) (f.pc (notifyAgent r)) →
    f.mem.cell (rankPrefixAddr src.val r.val) = .of .nat (memK23RankPrefixSum σ₀ src.val r.val)) ∧
  (∀ (c : Fin numChannels) (src r : Fin numRanks) (slot : Fin 4),
    b0CursorSat numRanks numChannels r (b0PastZeroCtrl ((c.val * numRanks + src.val) * 4 + slot.val)) (f.pc (notifyAgent r)) →
    f.mem.cell (extCtrlAddr c.val src.val r.val slot) = .of .nat 0) ∧
  -- Block `1..numRanks` accumulators & `channel_prefix_matrix` cells
  (∀ (s d : Fin numRanks) (c : Fin numChannels),
    b1CursorSat numRanks numChannels numTokens s d c
      (MemK23B1AccOk σ₀ numChannels numTokens s d c) (f.pc (chPrefixAgent s.val d.val c.val))) ∧
  (∀ (s d : Fin numRanks) (c : Fin numChannels),
    b1CursorSat numRanks numChannels numTokens s d c b1PastStCount (f.pc (chPrefixAgent s.val d.val c.val)) →
    (c.val = 0 ∨ ∀ c0 : Fin numChannels, c0.val = 0 →
      ¬ b1CursorSat numRanks numChannels numTokens s d c0 (b1PastPrefixSt c.val) (f.pc (chPrefixAgent s.val d.val c0.val))) →
    f.mem.cell (chPrefixAddr s.val d.val c.val) =
      .of .nat (memK23ChCount σ₀ numChannels numTokens s.val d.val c.val)) ∧
  (∀ (s d : Fin numRanks) (c0 c : Fin numChannels), c0.val = 0 → 1 ≤ c.val →
    b1CursorSat numRanks numChannels numTokens s d c0 (b1PastPrefixSt c.val) (f.pc (chPrefixAgent s.val d.val c0.val)) →
    f.mem.cell (chPrefixAddr s.val d.val c.val) =
      .of .nat (memK23ChPrefixSum σ₀ numChannels numTokens s.val d.val c.val))

private theorem extCtrlIdx_decode_mem {numChannels numRanks c s : Nat} (hc : c < numChannels)
    (hs : s < numRanks) (slot : Fin 4) :
    let idx := (c * numRanks + s) * 4 + slot.val
    idx < 4 * numChannels * numRanks ∧
    idx % 4 = slot.val ∧
    (idx / 4) / numRanks = c ∧
    (idx / 4) % numRanks = s := by
  have hsl := slot.isLt
  have h1 : c * numRanks + s < numChannels * numRanks := by
    have hmul : (c + 1) * numRanks ≤ numChannels * numRanks := Nat.mul_le_mul_right numRanks hc
    rw [Nat.add_mul, Nat.one_mul] at hmul; omega
  have h2 : ((c * numRanks + s) * 4 + slot.val) / 4 = c * numRanks + s := by omega
  have h3 : (c * numRanks + s) / numRanks = c := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ (Nat.lt_of_le_of_lt (Nat.zero_le _) hs),
      Nat.div_eq_of_lt hs, Nat.zero_add]
  have h4 : (c * numRanks + s) % numRanks = s := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]
  have h5 : 4 * numChannels * numRanks = 4 * (numChannels * numRanks) := Nat.mul_assoc 4 numChannels numRanks
  refine ⟨by rw [h5]; omega, by omega, by rw [h2, h3], by rw [h2, h4]⟩

private theorem b0CursorSat_waiting_of_emit {numRanks numChannels : Nat} {r : Fin numRanks}
    {P : MemK23PC → Prop} {pc : MemK23PC} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → MemK23PC}
    (hv : MemK23B0Valid numRanks numChannels pc)
    (hnx : memK23Block0Next numRanks numChannels Bool.false r pc = .emitGroup h t k)
    (hP : P pc) :
    b0CursorSat numRanks numChannels r P (some (.waiting h t k)) := by
  intro pc' hnx' hv'
  rw [← memK23Block0Next_eq_pc hv hv' hnx hnx']
  exact hP

private theorem b1CursorSat_waiting_of_eq_or_wait {numRanks numChannels numTokens : Nat}
    {s d : Fin numRanks} {c : Fin numChannels} {P : MemK23PC → Prop}
    {pc : MemK23PC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → MemK23PC}
    (hv : MemK23B1Valid numChannels numTokens Bool.false c pc)
    (hnx : memK23Block1Next numRanks numChannels numTokens Bool.false s d c pc = .emitGroup h t k)
    (hP : P pc)
    (hWait : ∀ n₁ n₂, ¬ (c.val = 0 ∧ 1 < numChannels) → P (.b1BarWait n₁) → P (.b1BarWait n₂)) :
    b1CursorSat numRanks numChannels numTokens s d c P (some (.waiting h t k)) := by
  intro pc' hnx' hv'
  rcases memK23Block1Next_eq_or_wait hv hv' hnx hnx' with rfl | ⟨h0, n₁, n₂, rfl, rfl⟩
  · exact hP
  · exact hWait n₁ n₂ h0 hP

private theorem memK23RangeCount_empty (σ₀ : DistState) (s d lo : Nat) :
    memK23RangeCount σ₀ s d lo lo = 0 := by
  simp [memK23RangeCount]

private theorem memK23RangeCount_step (σ₀ : DistState) (s d lo t : Nat) (hle : lo ≤ t) :
    memK23RangeCount σ₀ s d lo (t + 1) =
      memK23RangeCount σ₀ s d lo t +
        if readBoolCell (σ₀.cell (isTokenInRankAddr s t d)) then 1 else 0 := by
  unfold memK23RangeCount
  rw [Finset.sum_Ico_succ_top hle]

private theorem memK23_b0_wait_implies_all_arrived {numRanks numChannels numTokens : Nat}
    {σ₀ : DistState} {sched : Schedule} {s : Config MemK23PC}
    (run : Run (memRoutedExtK23Launch numRanks numChannels numTokens)
      ((memRoutedExtK23Launch numRanks numChannels numTokens).initial σ₀) sched s)
    (r0 src : Fin numRanks)
    (hWait : (notifyAgent r0,
        Event.wait notifyBarrierCounter .ge (1 * numRanks) (memK23ExitMode Bool.false)) ∈
        actorBarTrace (notifyAgent r0) s.trace) :
    1 ≤ Trace.arrivals s.trace (notifyAgent src) notifyBarrierCounter := by
  have hMemTrace : (notifyAgent r0,
      Event.wait notifyBarrierCounter .ge (1 * numRanks) (memK23ExitMode Bool.false)) ∈ s.trace := by
    unfold actorBarTrace at hWait
    exact (List.mem_filter.mp hWait).1
  obtain ⟨pre, suf, hsplit⟩ := List.append_of_mem hMemTrace
  have sound := memRoutedExtK23_soundLaunch numRanks numChannels numTokens Bool.false Bool.false
  have hrost : (memRoutedExtK23Launch numRanks numChannels numTokens).roster notifyBarrierCounter =
      some (notifyRoster numRanks) := by
    simp [memRoutedExtK23LaunchWith, notifyBarrierCounter]
  have hdisc := sound.rosters σ₀ sched s run pre (notifyAgent r0,
      Event.wait notifyBarrierCounter .ge (1 * numRanks) (memK23ExitMode Bool.false)) suf hsplit
    notifyBarrierCounter trivial
  have hwd := hdisc.2 .ge (1 * numRanks) (memK23ExitMode Bool.false) (notifyRoster numRanks) rfl hrost
  have hpos_r : 0 < (notifyRoster numRanks).length :=
    List.length_pos_of_mem (mem_notifyRoster r0)
  have hkb : Trace.arrivals pre (notifyAgent r0) notifyBarrierCounter = 1 :=
    Nat.eq_of_mul_eq_mul_right hpos_r (by simpa [notifyRoster_length] using hwd.2.2.2.symm)
  have hnolag := sound.no_lag run (c := notifyBarrierCounter) trivial hrost pre (notifyAgent r0) .ge
    (1 * numRanks) (memK23ExitMode Bool.false) suf hsplit (notifyAgent src) (mem_notifyRoster src)
  rw [hkb] at hnolag
  rw [hsplit]
  unfold Trace.arrivals
  rw [List.countP_append]
  exact le_trans hnolag (Nat.le_add_right _ _)

private theorem memK23_b1_wait_implies_all_arrived {numRanks numChannels numTokens : Nat}
    {σ₀ : DistState} {sched : Schedule} {s : Config MemK23PC}
    (run : Run (memRoutedExtK23Launch numRanks numChannels numTokens)
      ((memRoutedExtK23Launch numRanks numChannels numTokens).initial σ₀) sched s)
    (s0 d0 : Fin numRanks) (c0 ci : Fin numChannels)
    (hWait : (chPrefixAgent s0.val d0.val c0.val,
        Event.wait (chPrefixBarCounter s0.val d0.val) .ge (1 * numChannels) (.atomic .cta .acquire)) ∈
        actorBarTrace (chPrefixAgent s0.val d0.val c0.val) s.trace) :
    1 ≤ Trace.arrivals s.trace (chPrefixAgent s0.val d0.val ci.val) (chPrefixBarCounter s0.val d0.val) := by
  have hMemTrace : (chPrefixAgent s0.val d0.val c0.val,
      Event.wait (chPrefixBarCounter s0.val d0.val) .ge (1 * numChannels) (.atomic .cta .acquire)) ∈ s.trace := by
    unfold actorBarTrace at hWait
    exact (List.mem_filter.mp hWait).1
  obtain ⟨pre, suf, hsplit⟩ := List.append_of_mem hMemTrace
  have sound := memRoutedExtK23_soundLaunch numRanks numChannels numTokens Bool.false Bool.false
  have hrost : (memRoutedExtK23Launch numRanks numChannels numTokens).roster (chPrefixBarCounter s0.val d0.val) =
      some (chPrefixRoster numChannels s0.val d0.val) := by
    simp [memRoutedExtK23LaunchWith, chPrefixBarCounter, chPrefixCta, s0.isLt, d0.isLt]
  have hdisc := sound.rosters σ₀ sched s run pre (chPrefixAgent s0.val d0.val c0.val,
      Event.wait (chPrefixBarCounter s0.val d0.val) .ge (1 * numChannels) (.atomic .cta .acquire)) suf hsplit
    (chPrefixBarCounter s0.val d0.val) trivial
  have hwd := hdisc.2 .ge (1 * numChannels) (.atomic .cta .acquire)
    (chPrefixRoster numChannels s0.val d0.val) rfl hrost
  have hpos_r : 0 < (chPrefixRoster numChannels s0.val d0.val).length :=
    List.length_pos_of_mem (mem_chPrefixRoster numChannels s0.val d0.val c0)
  have hkb : Trace.arrivals pre (chPrefixAgent s0.val d0.val c0.val) (chPrefixBarCounter s0.val d0.val) = 1 :=
    Nat.eq_of_mul_eq_mul_right hpos_r (by simpa [chPrefixRoster_length] using hwd.2.2.2.symm)
  have hnolag := sound.no_lag run (c := chPrefixBarCounter s0.val d0.val) trivial hrost pre
    (chPrefixAgent s0.val d0.val c0.val) .ge (1 * numChannels) (.atomic .cta .acquire) suf hsplit
    (chPrefixAgent s0.val d0.val ci.val) (mem_chPrefixRoster numChannels s0.val d0.val ci)
  rw [hkb] at hnolag
  rw [hsplit]
  unfold Trace.arrivals
  rw [List.countP_append]
  exact le_trans hnolag (Nat.le_add_right _ _)

private theorem memK23MemInv_of_run {numRanks numChannels numTokens : Nat} {σ₀ : DistState}
    {sched : Schedule} {f : Config MemK23PC}
    (run : Run (memRoutedExtK23Launch numRanks numChannels numTokens)
      ((memRoutedExtK23Launch numRanks numChannels numTokens).initial σ₀) sched f) :
    MemK23MemInv numRanks numChannels numTokens σ₀ f := by
  let l := memRoutedExtK23Launch numRanks numChannels numTokens
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens Bool.false Bool.false
  refine Run.induction_snoc (MemK23MemInv numRanks numChannels numTokens σ₀) ?_ ?_ run
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro r; simp [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent,
        b0CursorSat, MemK23B0AccOk]
    · intro r peer hsat
      simp [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent,
        b0CursorSat, b0PastStPerRank] at hsat
    · intro src r hsat
      simp [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent,
        b0CursorSat, b0PastStPrefix] at hsat
    · intro c src r slot hsat
      simp [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent,
        b0CursorSat, b0PastZeroCtrl] at hsat
    · intro s d c
      simp only [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent,
        chPrefixCoords?_chPrefixAgent, b1CursorSat, memK23Block1StartPC]
      split_ifs with hlt
      · simp [MemK23B1AccOk, memK23RangeCount_empty]
      · simp only [MemK23B1AccOk, memK23ChCount, memK23RangeCount]
        have hEq : k23TokenEnd numChannels numTokens c.val ≤ k23TokenStart numChannels numTokens c.val := by omega
        simp [Finset.Ico_eq_empty_of_le hEq]
    · intro s d c hsat
      simp only [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent,
        chPrefixCoords?_chPrefixAgent, b1CursorSat, memK23Block1StartPC] at hsat
      split_ifs at hsat <;> simp [b1PastStCount] at hsat
    · intro s d c0 c _ _ hsat
      simp only [Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent,
        chPrefixCoords?_chPrefixAgent, b1CursorSat, memK23Block1StartPC] at hsat
      split_ifs at hsat <;> simp [b1PastPrefixSt] at hsat
  · intro sched' s s' ch prev ih st
    obtain ⟨hnone, hb0, hb1, -, hFrame⟩ :=
      memK23StructInv_of_run numRanks numChannels numTokens Bool.false Bool.false σ₀ prev
    have hDom : ∀ a, s.pc a ≠ none →
        (∃ r : Fin numRanks, a = notifyAgent r) ∨
        (∃ s0 d0 : Fin numRanks, ∃ c0 : Fin numChannels, a = chPrefixAgent s0.val d0.val c0.val) := by
      intro a ha
      cases hr : notifyRank? numRanks a with
      | some r => exact Or.inl ⟨r, notifyRank?_eq_some_iff.mp hr⟩
      | none =>
        cases hc : chPrefixCoords? numRanks numChannels a with
        | some triple => exact Or.inr ⟨triple.1, triple.2.1, triple.2.2, chPrefixCoords?_eq_some_iff.mp hc⟩
        | none => exact absurd (hnone a hr hc) ha
    rcases ih with ⟨hB0Acc, hPerRank, hRankPref, hZeroCtrl, hB1Acc, hChCount, hChPref⟩
    have hstep :
        (∃ a pc h k, s.pc a = some (.ready pc) ∧ (l.program a).next pc s.mem = .emitGroup h [] k ∧
          s' = { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending,
                 pc := Function.update s.pc a (some (.waiting h [] k)) }) ∨
        (∃ a pc, s.pc a = some (.ready pc) ∧ (l.program a).next pc s.mem = .finish ∧
          s' = { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending,
                 pc := Function.update s.pc a none }) ∨
        (∃ a h k σ' v, s.pc a = some (.waiting h [] k) ∧ Fire l s.toMachine h σ' s.pending v ∧
          s' = { mem := σ', history := s.history ++ [.issued a h], pending := s.pending,
                 pc := Function.update s.pc a (some (.ready (k [v]))) }) := by
      cases st with
      | @segment a pc seg mem atPC hcode _ _ hsucc =>
        rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
        cases hnx : (l.program a).next pc s.mem with
        | finish => exact Or.inr (Or.inl ⟨a, pc, atPC, hnx, by simp [Next.cursor, idleSegment]⟩)
        | emitGroup h t k =>
          have ht : t = [] := (sl.singleton a pc s.mem h t k hnx).2.1
          subst ht
          exact Or.inl ⟨a, pc, h, k, atPC, hnx, by simp [Next.cursor, idleSegment]⟩
      | @fire a h t k final vals atPC _ hevs =>
        obtain ⟨-, rfl, hni⟩ := (sl.run_invariants prev).2.2.2 a h t k atPC
        cases hevs with
        | @cons _ _ mem pend v _ _ _ _ _ _ hfire hrest =>
          cases hrest
          have hp_eq : pend = s.pending := by
            cases hfire with
            | initiate => exact absurd rfl (hni _)
            | _ => rfl
          subst hp_eq
          exact Or.inr (Or.inr ⟨a, h, k, mem, v, atPC, hfire, rfl⟩)
      | deliver hout _ _ _ _ _ _ => rw [(sl.run_invariants prev).1] at hout; simp at hout
    rcases hstep with
      ⟨a, pc, h, k, hat, hnx, hs'⟩ |
      ⟨a, pc, hat, hnx, hs'⟩ |
      ⟨a, h, k, σ', v, hat, hfire, hs'⟩
    · -- `emitGroup` step: memory unchanged, only `a`'s cursor moves from `ready pc` to `waiting h [] k`
      subst hs'; dsimp only [MemK23MemInv]
      have hpc_ne : ∀ b, b ≠ a → (Function.update s.pc a (some (.waiting h [] k))) b = s.pc b :=
        fun b hb => Function.update_of_ne hb _ _
      by_cases hA : ∃ r : Fin numRanks, a = notifyAgent r
      · rcases hA with ⟨r0, rfl⟩
        have hv0 : MemK23B0Valid numRanks numChannels pc := by
          have := hb0 r0; rw [hat] at this; exact this.1
        have hnx0 : memK23Block0Next numRanks numChannels Bool.false r0 pc = .emitGroup h [] k := by
          simpa [l, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent] using hnx
        have hAcc0 : MemK23B0AccOk σ₀ r0 pc := by have := hB0Acc r0; rw [hat] at this; exact this
        have hTransB0 : ∀ {P : MemK23PC → Prop},
            b0CursorSat numRanks numChannels r0 P (some (.waiting h [] k)) →
            b0CursorSat numRanks numChannels r0 P (s.pc (notifyAgent r0)) := by
          intro P hw; rw [hat]; exact hw pc hnx0 hv0
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro r
          by_cases hr : r = r0
          · subst r; simp only [Function.update_self]
            exact b0CursorSat_waiting_of_emit hv0 hnx0 hAcc0
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
        · intro r peer hsat
          by_cases hr : r = r0
          · subst r; simp only [Function.update_self] at hsat
            exact hPerRank r0 peer (hTransB0 hsat)
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r peer hsat
        · intro src r hsat
          by_cases hr : r = r0
          · subst r; simp only [Function.update_self] at hsat
            exact hRankPref src r0 (hTransB0 hsat)
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src r hsat
        · intro c src r slot hsat
          by_cases hr : r = r0
          · subst r; simp only [Function.update_self] at hsat
            exact hZeroCtrl c src r0 slot (hTransB0 hsat)
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src r slot hsat
        · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
        · intro s1 d1 c1 hsat hnot
          rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
          exact hChCount s1 d1 c1 hsat (by
            rcases hnot with h0 | hnot
            · exact Or.inl h0
            · exact Or.inr fun c0 hc0 => by
                have := hnot c0 hc0
                rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
        · intro s1 d1 c0 c1 hc0 hc1 hsat
          rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
          exact hChPref s1 d1 c0 c1 hc0 hc1 hsat
      · have hB1 : ∃ (s0 d0 : Fin numRanks) (c0 : Fin numChannels), a = chPrefixAgent s0.val d0.val c0.val := by
          have hdom := hDom a (by rw [hat]; simp)
          rcases hdom with ⟨r, hr⟩ | ⟨s0, d0, c0, hEq⟩
          · exact absurd ⟨r, hr⟩ hA
          · exact ⟨s0, d0, c0, hEq⟩
        rcases hB1 with ⟨s0, d0, c0, rfl⟩
        have hv0 : MemK23B1Valid numChannels numTokens Bool.false c0 pc := by
          have := hb1 s0 d0 c0; rw [hat] at this; exact this.1
        have hnx0 : memK23Block1Next numRanks numChannels numTokens Bool.false s0 d0 c0 pc = .emitGroup h [] k := by
          simpa [l, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent, chPrefixCoords?_chPrefixAgent] using hnx
        have hAcc0 : MemK23B1AccOk σ₀ numChannels numTokens s0 d0 c0 pc := by
          have := hB1Acc s0 d0 c0; rw [hat] at this; exact this
        have hTransB1 : ∀ {P : MemK23PC → Prop},
            b1CursorSat numRanks numChannels numTokens s0 d0 c0 P (some (.waiting h [] k)) →
            b1CursorSat numRanks numChannels numTokens s0 d0 c0 P (s.pc (chPrefixAgent s0.val d0.val c0.val)) := by
          intro P hw; rw [hat]; exact hw pc hnx0 hv0
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
        · intro r peer hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r peer hsat
        · intro src r hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src r hsat
        · intro c src r slot hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src r slot hsat
        · intro s1 d1 c1
          by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
          · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
            have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
            subst hs'; subst hd'; subst hc'
            simp only [Function.update_self]
            exact b1CursorSat_waiting_of_eq_or_wait hv0 hnx0 hAcc0
              (fun _ _ h0 _ h0' => absurd h0' h0)
          · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
        · intro s1 d1 c1 hsat hnot
          have hsat' : b1CursorSat numRanks numChannels numTokens s1 d1 c1 b1PastStCount
              (s.pc (chPrefixAgent s1.val d1.val c1.val)) := by
            by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
            · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
              have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
              subst hs'; subst hd'; subst hc'
              simp only [Function.update_self] at hsat
              exact hTransB1 hsat
            · rwa [hpc_ne _ heq] at hsat
          refine hChCount s1 d1 c1 hsat' ?_
          rcases hnot with hc1 | hnot
          · exact Or.inl hc1
          · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
            by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
            · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
              have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
              subst hs'; subst hd'; subst hc'
              simp only [Function.update_self]
              rw [hat] at hsat_old
              exact b1CursorSat_waiting_of_eq_or_wait hv0 hnx0 hsat_old (fun _ _ _ h' => h')
            · rwa [hpc_ne _ heq]
        · intro s1 d1 cz c1 hcz hc1 hsat
          by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
          · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
            have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
            subst s1; subst d1; subst cz
            simp only [Function.update_self] at hsat
            exact hChPref s0 d0 c0 c1 hcz hc1 (hTransB1 hsat)
          · rw [hpc_ne _ heq] at hsat; exact hChPref s1 d1 cz c1 hcz hc1 hsat
    · -- `finish` step: memory unchanged, `a` moves from `ready .done` to `none`
      subst hs'; dsimp only [MemK23MemInv]
      have hpc_ne : ∀ b, b ≠ a → (Function.update s.pc a none) b = s.pc b :=
        fun b hb => Function.update_of_ne hb _ _
      by_cases hA : ∃ r : Fin numRanks, a = notifyAgent r
      · rcases hA with ⟨r0, rfl⟩
        have hdone : pc = .done := by
          have hv0 : MemK23B0Valid numRanks numChannels pc := by
            have := hb0 r0; rw [hat] at this; exact this.1
          have hnx0 : memK23Block0Next numRanks numChannels Bool.false r0 pc = .finish := by
            simpa [l, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent] using hnx
          cases pc <;> dsimp [MemK23B0Valid] at hv0 <;> try exact False.elim hv0
          all_goals try (simp [memK23Block0Next, hv0] at hnx0)
          rfl
        subst hdone
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro r; by_cases hr : r = r0
          · subst r; simp [b0CursorSat]
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
        · intro r peer hsat; by_cases hr : r = r0
          · subst r; exact hPerRank r0 peer (by rw [hat]; trivial)
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r peer hsat
        · intro src r hsat; by_cases hr : r = r0
          · subst r; exact hRankPref src r0 (by rw [hat]; trivial)
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src r hsat
        · intro c src r slot hsat; by_cases hr : r = r0
          · subst r; exact hZeroCtrl c src r0 slot (by rw [hat]; trivial)
          · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src r slot hsat
        · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
        · intro s1 d1 c1 hsat hnot
          rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
          exact hChCount s1 d1 c1 hsat (by
            rcases hnot with hc1 | hnot
            · exact Or.inl hc1
            · exact Or.inr fun cz hcz => by
                have := hnot cz hcz
                rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
        · intro s1 d1 cz c1 hcz hc1 hsat
          rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
          exact hChPref s1 d1 cz c1 hcz hc1 hsat
      · have hB1 : ∃ (s0 d0 : Fin numRanks) (c0 : Fin numChannels), a = chPrefixAgent s0.val d0.val c0.val := by
          have hdom := hDom a (by rw [hat]; simp)
          rcases hdom with ⟨r, hr⟩ | ⟨s0, d0, c0, hEq⟩
          · exact absurd ⟨r, hr⟩ hA
          · exact ⟨s0, d0, c0, hEq⟩
        rcases hB1 with ⟨s0, d0, c0, rfl⟩
        have hdone : pc = .done := by
          have hv0 : MemK23B1Valid numChannels numTokens Bool.false c0 pc := by
            have := hb1 s0 d0 c0; rw [hat] at this; exact this.1
          have hnx0 : memK23Block1Next numRanks numChannels numTokens Bool.false s0 d0 c0 pc = .finish := by
            simpa [l, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent, chPrefixCoords?_chPrefixAgent] using hnx
          cases pc <;> dsimp [MemK23B1Valid] at hv0 <;> try exact False.elim hv0
          all_goals try (simp [memK23Block1Next, hv0] at hnx0)
          rfl
        subst hdone
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
        · intro r peer hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r peer hsat
        · intro src r hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src r hsat
        · intro c src r slot hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src r slot hsat
        · intro s1 d1 c1
          by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
          · rw [heq, Function.update_self]; trivial
          · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
        · intro s1 d1 c1 hsat hnot
          have hsat' : b1CursorSat numRanks numChannels numTokens s1 d1 c1 b1PastStCount
              (s.pc (chPrefixAgent s1.val d1.val c1.val)) := by
            by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
            · rw [heq, hat]; trivial
            · rwa [hpc_ne _ heq] at hsat
          refine hChCount s1 d1 c1 hsat' ?_
          rcases hnot with hc1 | hnot
          · exact Or.inl hc1
          · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
            by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
            · rw [heq, Function.update_self]; trivial
            · rwa [hpc_ne _ heq]
        · intro s1 d1 cz c1 hcz hc1 hsat
          by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
          · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
            have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
            subst s1; subst d1; subst cz
            exact hChPref s0 d0 c0 c1 hcz hc1 (by rw [hat]; trivial)
          · rw [hpc_ne _ heq] at hsat; exact hChPref s1 d1 cz c1 hcz hc1 hsat
    · -- `fire` step!
      subst hs'; dsimp only [MemK23MemInv]
      have hpc_ne : ∀ b, b ≠ a → (Function.update s.pc a (some (.ready (k [v])))) b = s.pc b :=
        fun b hb => Function.update_of_ne hb _ _
      by_cases hA : ∃ r : Fin numRanks, a = notifyAgent r
      · rcases hA with ⟨r0, rfl⟩
        have hsr := hb0 r0; rw [hat] at hsr
        obtain ⟨pc, hnx0, hv0, hbar0⟩ := hsr
        have hAcc0 : MemK23B0AccOk σ₀ r0 pc := by
          have := hB0Acc r0; rw [hat] at this; exact this pc hnx0 hv0
        cases pc with
        | b0LdNumTok peer =>
          have hv0_lt : peer < numRanks := hv0
          simp only [memK23Block0Next, hv0_lt, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          cases hfire with
          | load _ _ _ =>
            have hvCell : s.mem.cell (numTokensPerRankAddr r0.val peer) =
                σ₀.cell (numTokensPerRankAddr r0.val peer) :=
              hFrame _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, numTokensPerRankAddr])
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat, MemK23B0AccOk, readNatLoad, hvCell]; rfl
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat, b0PastStPerRank] at hsat
                exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) hsat)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src r hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastStPrefix] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src r hsat
            · intro c src r slot hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastZeroCtrl] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0StPerRank peer cnt =>
          have hv0_lt : peer < numRanks := hv0
          simp only [memK23Block0Next, hv0_lt, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B0AccOk] at hAcc0
          cases hfire with
          | store _ _ _ _ =>
            have hcell_ne : ∀ p, p ≠ perRankBufAddr r0.val peer →
                (l.cells.put s.mem (perRankBufAddr r0.val peer) (.of .nat cnt)).cell p = s.mem.cell p :=
              fun p hp => by simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, Function.update_of_ne hp]
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat]
                split_ifs <;> trivial
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat
              by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat] at hsat
                by_cases hp : p'.val = peer
                · rw [hp]; simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, hAcc0]
                · rw [hcell_ne _ (fun heq => hp (by simp [perRankBufAddr] at heq; exact heq))]
                  have hlt : p'.val < peer := by
                    split_ifs at hsat <;> simp [b0PastStPerRank] at hsat <;> omega
                  exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) hlt)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat
                rw [hcell_ne _ (fun heq => hr (Fin.ext (by simp [perRankBufAddr] at heq; exact heq.2)))]
                exact hPerRank r p' hsat
            · intro src r hsat
              rw [hcell_ne _ (by simp [rankPrefixAddr, perRankBufAddr])]
              by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat] at hsat
                split_ifs at hsat <;> simp [b0PastStPrefix] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src r hsat
            · intro c src r slot hsat
              rw [hcell_ne _ (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _)]
              by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat] at hsat
                split_ifs at hsat <;> simp [b0PastZeroCtrl] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hcell_ne _ (by simp [chPrefixAddr, perRankBufAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hcell_ne _ (by simp [chPrefixAddr, perRankBufAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0Bar1Arrive =>
          simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          cases hfire with
          | bump _ _ _ _ =>
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, MemK23B0AccOk]
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat; by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src r hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastStPrefix] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src r hsat
            · intro c src r slot hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastZeroCtrl] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0Bar1Wait =>
          simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          cases hfire with
          | wait _ _ _ _ _ _ _ =>
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, MemK23B0AccOk]
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat; by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src r hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastStPrefix] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src r hsat
            · intro c src r slot hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastZeroCtrl] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0LdPrefix src acc =>
          have hv0_lt : src < numRanks := hv0
          simp only [memK23Block0Next, hv0_lt, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B0AccOk] at hAcc0
          cases hfire with
          | load _ _ _ =>
            -- Because `r0` is past barrier 1 (`1 ≤ memK23B0BarStage`), EVERY rank `srcFin` has already
            -- arrived at barrier 1 (so `srcFin` is past `b0StPerRank`), hence `perRankBufAddr src r0` holds K22's value!
            let srcFin : Fin numRanks := ⟨src, hv0_lt⟩
            have hSrcArr : 1 ≤ Trace.arrivals s.trace (notifyAgent srcFin) notifyBarrierCounter :=
              memK23_b0_wait_implies_all_arrived prev r0 srcFin (by
                rw [hbar0]; simp [memK23B0BarStage, expectedTwoRoundBar])
            have hSrcPast : b0CursorSat numRanks numChannels srcFin (b0PastStPerRank r0.val)
                (s.pc (notifyAgent srcFin)) := by
              have hsrS := hb0 srcFin
              rw [actorBarTrace_arrivals_eq _ (by simp [notifyBarrierCounter, Counter.IsBarrier])] at hSrcArr
              cases hpcS : s.pc (notifyAgent srcFin) with
              | none => trivial
              | some curS =>
                cases curS with
                | ready pcS =>
                  rw [hpcS] at hsrS; rw [hsrS.2] at hSrcArr
                  have hvS := hsrS.1
                  dsimp only [b0CursorSat, b0PastStPerRank]
                  cases pcS <;> dsimp only [MemK23B0Valid] at hvS <;>
                    try exact False.elim hvS
                  all_goals try (simp [memK23B0BarStage, expectedTwoRoundBar, Trace.arrivals] at hSrcArr)
                  all_goals trivial
                | waiting hS tS kS =>
                  rw [hpcS] at hsrS; obtain ⟨pcS, hnxS, hvS, hbarS⟩ := hsrS
                  rw [hbarS] at hSrcArr
                  have hsatS : b0PastStPerRank r0.val pcS := by
                    dsimp only [b0PastStPerRank]
                    cases pcS <;> dsimp only [MemK23B0Valid] at hvS <;>
                      try exact False.elim hvS
                    all_goals try (simp [memK23B0BarStage, expectedTwoRoundBar, Trace.arrivals] at hSrcArr)
                    all_goals trivial
                  exact b0CursorSat_waiting_of_emit hvS hnxS hsatS
            have hCellEq : s.mem.cell (perRankBufAddr src r0.val) =
                .of .nat (((σ₀.cell (numTokensPerRankAddr src r0.val)).readAs .nat).getD 0) :=
              hPerRank srcFin r0 hSrcPast
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat, MemK23B0AccOk, hCellEq, readNatLoad_of_nat]
                rw [hAcc0, memK23RankPrefixSum, Finset.sum_range_succ]
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat; by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat, b0PastStPrefix] at hsat
                exact hRankPref src' r0 (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) hsat)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, b0PastZeroCtrl] at hsat
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0StPrefix src acc =>
          have hv0_lt : src < numRanks := hv0
          simp only [memK23Block0Next, hv0_lt, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B0AccOk] at hAcc0
          cases hfire with
          | store _ _ _ _ =>
            have hcell_ne : ∀ p, p ≠ rankPrefixAddr src r0.val →
                (l.cells.put s.mem (rankPrefixAddr src r0.val) (.of .nat acc)).cell p = s.mem.cell p :=
              fun p hp => by simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, Function.update_of_ne hp]
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat]
                split_ifs <;> simp [MemK23B0AccOk, hAcc0, memK23RankPrefixSum]
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat
              rw [hcell_ne _ (by simp [perRankBufAddr, rankPrefixAddr])]
              by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat
              by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat] at hsat
                by_cases hs' : src'.val = src
                · rw [hs']; simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, hAcc0]
                · rw [hcell_ne _ (fun heq => hs' (by simp [rankPrefixAddr] at heq; exact heq))]
                  have hlt : src'.val < src := by
                    split_ifs at hsat <;> simp [b0PastStPrefix] at hsat <;> omega
                  exact hRankPref src' r0 (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) hlt)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat
                rw [hcell_ne _ (fun heq => hr (Fin.ext (by simp [rankPrefixAddr] at heq; exact heq.1)))]
                exact hRankPref src' r hsat
            · intro c src' r slot hsat
              rw [hcell_ne _ (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _)]
              by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat] at hsat
                have hcLt := c.isLt
                split_ifs at hsat <;> (simp [b0PastZeroCtrl] at hsat; try omega)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hcell_ne _ (by simp [chPrefixAddr, rankPrefixAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hcell_ne _ (by simp [chPrefixAddr, rankPrefixAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0ZeroCtrl idx =>
          have hv0_lt : idx < 4 * numChannels * numRanks := hv0
          simp only [memK23Block0Next, hv0_lt, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          cases hfire with
          | store _ _ _ _ =>
            let pWr := extCtrlAddr ((idx / 4) / numRanks) ((idx / 4) % numRanks) r0.val ⟨idx % 4, Nat.mod_lt _ (by omega)⟩
            have hcell_ne : ∀ p, p ≠ pWr → (l.cells.put s.mem pWr (.of .nat 0)).cell p = s.mem.cell p :=
              fun p hp => by simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, Function.update_of_ne hp]
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat]
                split_ifs <;> trivial
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat
              rw [hcell_ne _ (extCtrlAddr_ne_perRankBuf _ _ _ _ _ _).symm]
              by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat
              rw [hcell_ne _ (extCtrlAddr_ne_rankPrefix _ _ _ _ _ _).symm]
              by_cases hr : r = r0
              · subst r; exact hRankPref src' r0 (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat
              by_cases hr : r = r0
              · subst r; simp only [Function.update_self, b0CursorSat] at hsat
                let idx' := (c.val * numRanks + src'.val) * 4 + slot.val
                by_cases hi : idx' = idx
                · obtain ⟨-, hmod, hdiv1, hdiv2⟩ := extCtrlIdx_decode_mem c.isLt src'.isLt slot
                  have hAddrEq : extCtrlAddr c.val src'.val r0.val slot = pWr := by
                    dsimp only [pWr]
                    rw [← hi, hdiv1, hdiv2]
                    congr 1; exact Fin.ext hmod.symm
                  rw [hAddrEq]; simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, pWr]
                · have hneAddr : extCtrlAddr c.val src'.val r0.val slot ≠ pWr := by
                    intro heq
                    obtain ⟨hc, hs', -, hsl⟩ := extCtrlAddr_inj heq
                    obtain ⟨-, hmod, hdiv1, hdiv2⟩ := extCtrlIdx_decode_mem c.isLt src'.isLt slot
                    simp only [Fin.ext_iff] at hsl
                    have hEq1 : ∀ n, n = ((n / 4) / numRanks * numRanks + (n / 4) % numRanks) * 4 + n % 4 := by
                      intro n; have h1' := Nat.div_add_mod (n / 4) numRanks; have h2' := Nat.div_add_mod n 4
                      rw [Nat.mul_comm numRanks] at h1'; omega
                    apply hi; rw [hEq1 idx', hEq1 idx, hdiv1, hdiv2, hmod, hc, hs', hsl]
                  rw [hcell_ne _ hneAddr]
                  have hlt : idx' < idx := by
                    have hIdxLt : idx' < 4 * numChannels * numRanks := (extCtrlIdx_decode_mem c.isLt src'.isLt slot).1
                    change b0PastZeroCtrl idx' _ at hsat
                    split_ifs at hsat <;> simp [b0PastZeroCtrl] at hsat <;> omega
                  exact hZeroCtrl c src' r0 slot (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next, hv0_lt]) hlt)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat
                rw [hcell_ne _ (fun heq => hr (Fin.ext (extCtrlAddr_inj heq).2.2.1))]
                exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hcell_ne _ (extCtrlAddr_ne_chPrefix _ _ _ _ _ _ _).symm]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hcell_ne _ (extCtrlAddr_ne_chPrefix _ _ _ _ _ _ _).symm]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0Bar2Arrive =>
          simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          cases hfire with
          | bump _ _ _ _ =>
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, MemK23B0AccOk]
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat; by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; by_cases hr : r = r0
              · subst r; exact hRankPref src' r0 (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; by_cases hr : r = r0
              · subst r; exact hZeroCtrl c src' r0 slot (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0Bar2Wait =>
          simp only [memK23Block0Next, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          cases hfire with
          | wait _ _ _ _ _ _ _ =>
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; by_cases hr : r = r0
              · subst r; simp [b0CursorSat, MemK23B0AccOk]
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))]; exact hB0Acc r
            · intro r p' hsat; by_cases hr : r = r0
              · subst r; exact hPerRank r0 p' (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; by_cases hr : r = r0
              · subst r; exact hRankPref src' r0 (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; by_cases hr : r = r0
              · subst r; exact hZeroCtrl c src' r0 slot (by rw [hat]; exact b0CursorSat_waiting_of_emit hv0 (by simp [memK23Block0Next]) trivial)
              · rw [hpc_ne _ (fun heq => hr (notifyAgent_injective heq))] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChCount s1 d1 c1 hsat (by
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · exact Or.inr fun cz hcz => by
                    have := hnot cz hcz
                    rwa [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at this)
            · intro s1 d1 cz c1 hcz hc1 hsat
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _)] at hsat
              exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b1LdTok _ _ | b1StCount _ | b1BarArrive _ | b1BarWait _ | b1PrefixLd _ _ | b1PrefixSt _ _ =>
          exact False.elim hv0
        | done =>
          simp [memK23Block0Next] at hnx0
      · -- Block `1..numRanks` fire step
        have hB1 : ∃ (s0 d0 : Fin numRanks) (c0 : Fin numChannels), a = chPrefixAgent s0.val d0.val c0.val := by
          have hdom := hDom a (by rw [hat]; simp)
          rcases hdom with ⟨r, hr⟩ | ⟨s0, d0, c0, hEq⟩
          · exact absurd ⟨r, hr⟩ hA
          · exact ⟨s0, d0, c0, hEq⟩
        rcases hB1 with ⟨s0, d0, c0, rfl⟩
        have hsr := hb1 s0 d0 c0; rw [hat] at hsr
        obtain ⟨pc, hnx0, hv0, hbar0⟩ := hsr
        have hAcc0 : MemK23B1AccOk σ₀ numChannels numTokens s0 d0 c0 pc := by
          have := hB1Acc s0 d0 c0; rw [hat] at this; exact this pc hnx0 hv0
        cases pc with
        | b1LdTok tok acc =>
          have hv0_v : k23TokenStart numChannels numTokens c0.val ≤ tok ∧ tok < k23TokenEnd numChannels numTokens c0.val := hv0
          simp only [memK23Block1Next, hv0_v.2, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B1AccOk] at hAcc0
          cases hfire with
          | load _ _ _ =>
            have hvCell : s.mem.cell (isTokenInRankAddr s0.val tok d0.val) =
                σ₀.cell (isTokenInRankAddr s0.val tok d0.val) :=
              hFrame _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, isTokenInRankAddr])
            have hStepCnt : acc + (if readBoolLoad [some (s.mem.cell (isTokenInRankAddr s0.val tok d0.val))] then 1 else 0) =
                memK23RangeCount σ₀ s0.val d0.val (k23TokenStart numChannels numTokens c0.val) (tok + 1) := by
              rw [hAcc0, hvCell, memK23RangeCount_step σ₀ s0.val d0.val _ tok hv0_v.1]
              simp [readBoolLoad, readBoolCell]
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
            · intro r p' hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst s1; subst d1; subst c1
                simp only [Function.update_self, b1CursorSat]
                by_cases hlt : tok + 1 < k23TokenEnd numChannels numTokens c0.val
                · rw [if_pos hlt]; exact hStepCnt
                · rw [if_neg hlt]
                  have hEqEnd : tok + 1 = k23TokenEnd numChannels numTokens c0.val := by omega
                  dsimp only [MemK23B1AccOk]; rw [memK23ChCount, ← hEqEnd]
                  exact hStepCnt
              · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst s1; subst d1; subst c1
                simp only [Function.update_self, b1CursorSat] at hsat
                split_ifs at hsat <;> simp [b1PastStCount] at hsat
              · rw [hpc_ne _ heq] at hsat
                refine hChCount s1 d1 c1 hsat ?_
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
                  by_cases heq' : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
                  · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq'
                    have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                    subst s1; subst d1; subst cz
                    rw [hat] at hsat_old
                    exact False.elim (hsat_old _ (by simp [memK23Block1Next, hv0_v.2]) hv0)
                  · rwa [hpc_ne _ heq']
            · intro s1 d1 cz c1 hcz hc1 hsat
              by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
              · rw [heq, Function.update_self] at hsat
                simp only [b1CursorSat] at hsat
                split_ifs at hsat <;> simp [b1PastPrefixSt] at hsat
              · rw [hpc_ne _ heq] at hsat; exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b1StCount cnt =>
          simp only [memK23Block1Next, Bool.false_eq_true, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B1AccOk] at hAcc0
          cases hfire with
          | store _ _ _ _ =>
            have hcell_ne : ∀ p, p ≠ chPrefixAddr s0.val d0.val c0.val →
                (l.cells.put s.mem (chPrefixAddr s0.val d0.val c0.val) (.of .nat cnt)).cell p = s.mem.cell p :=
              fun p hp => by simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, Function.update_of_ne hp]
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
            · intro r p' hsat
              rw [hcell_ne _ (by simp [perRankBufAddr, chPrefixAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat
              rw [hcell_ne _ (by simp [rankPrefixAddr, chPrefixAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat
              rw [hcell_ne _ (extCtrlAddr_ne_chPrefix _ _ _ _ _ _ _)]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst s1; subst d1; subst c1
                simp [b1CursorSat, MemK23B1AccOk, hAcc0]
              · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst s1; subst d1; subst c1
                simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, hAcc0]
              · rw [hpc_ne _ heq] at hsat
                rw [hcell_ne _ (fun hEqA => heq (by
                  obtain ⟨hs, hd, hc⟩ := chPrefixAddr_inj hEqA; rw [hs, hd, hc]))]
                refine hChCount s1 d1 c1 hsat ?_
                rcases hnot with hc1 | hnot
                · exact Or.inl hc1
                · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
                  by_cases heq' : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
                  · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq'
                    have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                    subst s1; subst d1; subst cz
                    rw [hat] at hsat_old
                    exact False.elim (hsat_old _ (by simp [memK23Block1Next]) hv0)
                  · rwa [hpc_ne _ heq']
            · intro s1 d1 cz c1 hcz hc1 hsat
              by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
              · rw [heq, Function.update_self] at hsat; simp [b1CursorSat, b1PastPrefixSt] at hsat
              · rw [hpc_ne _ heq] at hsat
                have hneAddr : chPrefixAddr s1.val d1.val c1.val ≠ chPrefixAddr s0.val d0.val c0.val := by
                  intro hEqA
                  obtain ⟨hs, hd, hc⟩ := chPrefixAddr_inj hEqA
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                  subst s1; subst d1; subst c1
                  -- Impossible: `cz` (with `cz.val = 0`) is already past `b1PrefixSt c0`, so `cz` passed
                  -- the CTA barrier, meaning `c0` already arrived at CTA barrier — contradicting `c0` at `b1StCount`!
                  have hcz_bar : 1 ≤ Trace.arrivals s.trace (chPrefixAgent s0.val d0.val c0.val)
                      (chPrefixBarCounter s0.val d0.val) := by
                    have hsrZ := hb1 s0 d0 cz
                    have hWaitZ : (chPrefixAgent s0.val d0.val cz.val,
                        Event.wait (chPrefixBarCounter s0.val d0.val) .ge (1 * numChannels) (.atomic .cta .acquire)) ∈
                        actorBarTrace (chPrefixAgent s0.val d0.val cz.val) s.trace := by
                      cases hpcZ : s.pc (chPrefixAgent s0.val d0.val cz.val) with
                      | none => rw [hpcZ] at hsrZ; rw [hsrZ]; simp [expectedOneRoundCtaBar]
                      | some curZ =>
                        cases curZ with
                        | ready pcZ =>
                          rw [hpcZ] at hsrZ hsat
                          cases pcZ <;> dsimp only [b1CursorSat, b1PastPrefixSt] at hsat
                          all_goals first
                            | exact False.elim hsat
                            | (rw [hsrZ.2]; simp [memK23B1BarStage, expectedOneRoundCtaBar])
                        | waiting hZ tZ kZ =>
                          rw [hpcZ] at hsrZ hsat
                          obtain ⟨pcZ, hnxZ, hvZ, hbarZ⟩ := hsrZ
                          have hsatZ := hsat pcZ hnxZ hvZ
                          cases pcZ <;> dsimp only [b1PastPrefixSt] at hsatZ
                          all_goals first
                            | exact False.elim hsatZ
                            | (rw [hbarZ]; simp [memK23B1BarStage, expectedOneRoundCtaBar])
                    exact memK23_b1_wait_implies_all_arrived prev s0 d0 cz c0 hWaitZ
                  rw [actorBarTrace_arrivals_eq _ (by simp [chPrefixBarCounter, Counter.IsBarrier]), hbar0] at hcz_bar
                  simp [memK23B1BarStage, expectedOneRoundCtaBar, Trace.arrivals] at hcz_bar
                rw [hcell_ne _ hneAddr]
                exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b1BarArrive cnt =>
          simp only [memK23Block1Next, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B1AccOk] at hAcc0
          cases hfire with
          | bump _ _ _ _ =>
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
            · intro r p' hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst hs'; subst hd'; subst hc'
                simp [b1CursorSat, MemK23B1AccOk, hAcc0]
              · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              have hsat' : b1CursorSat numRanks numChannels numTokens s1 d1 c1 b1PastStCount
                  (s.pc (chPrefixAgent s1.val d1.val c1.val)) := by
                by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                  subst hs'; subst hd'; subst hc'
                  rw [hat]
                  exact b1CursorSat_waiting_of_eq_or_wait hv0 (by simp [memK23Block1Next]) trivial (fun _ _ _ _ => trivial)
                · rwa [hpc_ne _ heq] at hsat
              refine hChCount s1 d1 c1 hsat' ?_
              rcases hnot with hc1 | hnot
              · exact Or.inl hc1
              · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
                by_cases heq' : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq'
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                  subst s1; subst d1; subst cz
                  rw [hat] at hsat_old
                  exact False.elim (hsat_old _ (by simp [memK23Block1Next]) hv0)
                · rwa [hpc_ne _ heq']
            · intro s1 d1 cz c1 hcz hc1 hsat
              by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
              · rw [heq, Function.update_self] at hsat; simp [b1CursorSat, b1PastPrefixSt] at hsat
              · rw [hpc_ne _ heq] at hsat; exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b1BarWait cnt =>
          simp only [memK23Block1Next, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B1AccOk] at hAcc0
          cases hfire with
          | wait _ _ _ _ _ _ _ =>
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
            · intro r p' hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst s1; subst d1; subst c1
                simp only [Function.update_self, b1CursorSat]
                split_ifs with h0
                · simp only [MemK23B1AccOk, Finset.range_one, Finset.sum_singleton]
                  rw [hAcc0 h0, h0.1]
                · trivial
              · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              have hsat' : b1CursorSat numRanks numChannels numTokens s1 d1 c1 b1PastStCount
                  (s.pc (chPrefixAgent s1.val d1.val c1.val)) := by
                by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                  subst s1; subst d1; subst c1
                  rw [hat]
                  exact b1CursorSat_waiting_of_eq_or_wait hv0 (by simp [memK23Block1Next]) trivial (fun _ _ _ _ => trivial)
                · rwa [hpc_ne _ heq] at hsat
              refine hChCount s1 d1 c1 hsat' ?_
              rcases hnot with hc1 | hnot
              · exact Or.inl hc1
              · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
                by_cases heq' : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq'
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                  subst s1; subst d1; subst cz
                  rw [hat] at hsat_old
                  exact False.elim (hsat_old _ (by simp [memK23Block1Next]) hv0)
                · rwa [hpc_ne _ heq']
            · intro s1 d1 cz c1 hcz hc1 hsat
              by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                subst hs'; subst hd'; subst hc'
                simp only [Function.update_self, b1CursorSat] at hsat
                split_ifs at hsat with h0
                · simp [b1PastPrefixSt] at hsat; omega
                · exfalso; exact h0 ⟨hcz, by omega⟩
              · rw [hpc_ne _ heq] at hsat; exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b1PrefixLd i acc =>
          have hv0_v : c0.val = 0 ∧ 1 ≤ i ∧ i < numChannels := hv0
          simp only [memK23Block1Next, hv0_v.2.2, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B1AccOk] at hAcc0
          cases hfire with
          | load _ _ _ =>
            let ci : Fin numChannels := ⟨i, hv0_v.2.2⟩
            -- `c0` has passed CTA barrier, so `ci` already arrived at CTA barrier (thus `b1PastStCount`),
            -- and `c0` is at `b1PrefixLd i` (thus NOT `b1PastPrefixSt i`), so `chPrefixAddr s0 d0 i` holds `memK23ChCount`!
            have hci_arr : 1 ≤ Trace.arrivals s.trace (chPrefixAgent s0.val d0.val ci.val)
                (chPrefixBarCounter s0.val d0.val) := by
              have hWait0 : (chPrefixAgent s0.val d0.val c0.val,
                  Event.wait (chPrefixBarCounter s0.val d0.val) .ge (1 * numChannels) (.atomic .cta .acquire)) ∈
                  actorBarTrace (chPrefixAgent s0.val d0.val c0.val) s.trace := by
                rw [hbar0]; simp [memK23B1BarStage, expectedOneRoundCtaBar]
              exact memK23_b1_wait_implies_all_arrived prev s0 d0 c0 ci hWait0
            have hci_past : b1CursorSat numRanks numChannels numTokens s0 d0 ci b1PastStCount
                (s.pc (chPrefixAgent s0.val d0.val ci.val)) := by
              have hsrI := hb1 s0 d0 ci
              rw [actorBarTrace_arrivals_eq _ (by simp [chPrefixBarCounter, Counter.IsBarrier])] at hci_arr
              cases hpcI : s.pc (chPrefixAgent s0.val d0.val ci.val) with
              | none => trivial
              | some curI =>
                cases curI with
                | ready pcI =>
                  rw [hpcI] at hsrI; rw [hsrI.2] at hci_arr
                  have hvI := hsrI.1
                  dsimp only [b1CursorSat, b1PastStCount]
                  cases pcI <;> dsimp only [MemK23B1Valid] at hvI <;>
                    try exact False.elim hvI
                  all_goals try (simp [memK23B1BarStage, expectedOneRoundCtaBar, Trace.arrivals] at hci_arr)
                  all_goals trivial
                | waiting hI tI kI =>
                  rw [hpcI] at hsrI; obtain ⟨pcI, hnxI, hvI, hbarI⟩ := hsrI
                  rw [hbarI] at hci_arr
                  have hsatI : b1PastStCount pcI := by
                    dsimp only [b1PastStCount]
                    cases pcI <;> dsimp only [MemK23B1Valid] at hvI <;>
                      try exact False.elim hvI
                    all_goals try (simp [memK23B1BarStage, expectedOneRoundCtaBar, Trace.arrivals] at hci_arr)
                    all_goals trivial
                  exact b1CursorSat_waiting_of_eq_or_wait hvI hnxI hsatI (fun _ _ _ _ => trivial)
            have hnot_pref : ∀ cz : Fin numChannels, cz.val = 0 →
                ¬ b1CursorSat numRanks numChannels numTokens s0 d0 cz (b1PastPrefixSt ci.val)
                    (s.pc (chPrefixAgent s0.val d0.val cz.val)) := by
              intro cz hcz hsatZ
              have hEqZ : cz = c0 := Fin.ext (hcz.trans hv0_v.1.symm)
              subst hEqZ; rw [hat] at hsatZ
              have := hsatZ _ (by simp [memK23Block1Next, hv0_v.2.2]) hv0
              simp [b1PastPrefixSt, ci] at this
            have hCellEq : s.mem.cell (chPrefixAddr s0.val d0.val i) =
                .of .nat (memK23ChCount σ₀ numChannels numTokens s0.val d0.val i) :=
              hChCount s0 d0 ci hci_past (Or.inr hnot_pref)
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
            · intro r p' hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst hs'; subst hd'; subst hc'
                simp only [Function.update_self, b1CursorSat, MemK23B1AccOk, hCellEq, readNatLoad_of_nat]
                rw [hAcc0, memK23ChPrefixSum, Finset.sum_range_succ]
              · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              have hsat' : b1CursorSat numRanks numChannels numTokens s1 d1 c1 b1PastStCount
                  (s.pc (chPrefixAgent s1.val d1.val c1.val)) := by
                by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                  subst hs'; subst hd'; subst hc'
                  rw [hat]
                  exact b1CursorSat_waiting_of_eq_or_wait hv0 (by simp [memK23Block1Next, hv0_v.2.2]) trivial (fun _ _ _ _ => trivial)
                · rwa [hpc_ne _ heq] at hsat
              refine hChCount s1 d1 c1 hsat' ?_
              rcases hnot with hc1 | hnot
              · exact Or.inl hc1
              · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
                by_cases heq' : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq'
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                  subst hs'; subst hd'; subst hc'
                  rw [hat] at hsat_old
                  have hlt := hsat_old _ (by simp [memK23Block1Next, hv0_v.2.2]) hv0
                  simp [b1PastPrefixSt] at hlt
                  simp [b1CursorSat, b1PastPrefixSt, hlt]
                · rwa [hpc_ne _ heq']
            · intro s1 d1 cz c1 hcz hc1 hsat
              by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                subst s1; subst d1; subst cz
                simp only [Function.update_self, b1CursorSat, b1PastPrefixSt] at hsat
                exact hChPref s0 d0 c0 c1 hcz hc1 (by
                  rw [hat]
                  exact b1CursorSat_waiting_of_eq_or_wait hv0 (by simp [memK23Block1Next, hv0_v.2.2]) hsat
                    (fun _ _ _ h' => h'))
              · rw [hpc_ne _ heq] at hsat; exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b1PrefixSt i acc =>
          have hv0_v : c0.val = 0 ∧ 1 ≤ i ∧ i < numChannels := hv0
          simp only [memK23Block1Next, hv0_v.2.2, ↓reduceIte, Next.emitGroup.injEq] at hnx0
          obtain ⟨rfl, -, rfl⟩ := hnx0
          dsimp [MemK23B1AccOk] at hAcc0
          cases hfire with
          | store _ _ _ _ =>
            have hcell_ne : ∀ p, p ≠ chPrefixAddr s0.val d0.val i →
                (l.cells.put s.mem (chPrefixAddr s0.val d0.val i) (.of .nat acc)).cell p = s.mem.cell p :=
              fun p hp => by simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, Function.update_of_ne hp]
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro r; rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm]; exact hB0Acc r
            · intro r p' hsat
              rw [hcell_ne _ (by simp [perRankBufAddr, chPrefixAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hPerRank r p' hsat
            · intro src' r hsat
              rw [hcell_ne _ (by simp [rankPrefixAddr, chPrefixAddr])]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hRankPref src' r hsat
            · intro c src' r slot hsat
              rw [hcell_ne _ (extCtrlAddr_ne_chPrefix _ _ _ _ _ _ _)]
              rw [hpc_ne _ (chPrefixAgent_ne_notifyAgent _ _ _ _).symm] at hsat; exact hZeroCtrl c src' r slot hsat
            · intro s1 d1 c1
              by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                subst hs'; subst hd'; subst hc'
                simp only [Function.update_self, b1CursorSat]
                split_ifs <;> simp [MemK23B1AccOk, hAcc0, memK23ChPrefixSum]
              · rw [hpc_ne _ heq]; exact hB1Acc s1 d1 c1
            · intro s1 d1 c1 hsat hnot
              have hneAddr : chPrefixAddr s1.val d1.val c1.val ≠ chPrefixAddr s0.val d0.val i := by
                intro hEqA
                obtain ⟨hs, hd, hc⟩ := chPrefixAddr_inj hEqA
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd
                subst hs'; subst hd'
                rcases hnot with hc1 | hnot
                · omega
                · apply hnot c0 hv0_v.1
                  simp only [Function.update_self, b1CursorSat]
                  split_ifs <;> (simp [b1PastPrefixSt]; try omega)
              rw [hcell_ne _ hneAddr]
              have hsat' : b1CursorSat numRanks numChannels numTokens s1 d1 c1 b1PastStCount
                  (s.pc (chPrefixAgent s1.val d1.val c1.val)) := by
                by_cases heq : chPrefixAgent s1.val d1.val c1.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : c1 = c0 := Fin.ext hc
                  subst hs'; subst hd'; subst hc'
                  rw [hat]
                  exact b1CursorSat_waiting_of_eq_or_wait hv0 (by simp [memK23Block1Next, hv0_v.2.2]) trivial (fun _ _ _ _ => trivial)
                · rwa [hpc_ne _ heq] at hsat
              refine hChCount s1 d1 c1 hsat' ?_
              rcases hnot with hc1 | hnot
              · exact Or.inl hc1
              · refine Or.inr fun cz hcz hsat_old => hnot cz hcz ?_
                by_cases heq' : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
                · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq'
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                  subst hs'; subst hd'; subst hc'
                  rw [hat] at hsat_old
                  have hlt := hsat_old _ (by simp [memK23Block1Next, hv0_v.2.2]) hv0
                  simp only [b1PastPrefixSt] at hlt
                  simp only [Function.update_self, b1CursorSat]
                  split_ifs <;> (simp [b1PastPrefixSt]; try omega)
                · rwa [hpc_ne _ heq']
            · intro s1 d1 cz c1 hcz hc1 hsat
              by_cases heq : chPrefixAgent s1.val d1.val cz.val = chPrefixAgent s0.val d0.val c0.val
              · obtain ⟨hs, hd, hc⟩ := chPrefixAgent_inj heq
                have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd; have hc' : cz = c0 := Fin.ext hc
                subst s1; subst d1; subst cz
                simp only [Function.update_self, b1CursorSat] at hsat
                by_cases hci : c1.val = i
                · rw [hci]; simp [l, memRoutedExtK23LaunchWith, notifyCellWrites, Protocol.Examples.writes, DistState.putCell, hAcc0]
                · rw [hcell_ne _ (fun hEqA => hci (chPrefixAddr_inj hEqA).2.2)]
                  have hlt : c1.val < i := by
                    split_ifs at hsat <;> simp [b1PastPrefixSt] at hsat <;> omega
                  exact hChPref s0 d0 c0 c1 hcz hc1 (by
                    rw [hat]
                    exact b1CursorSat_waiting_of_eq_or_wait hv0 (by simp [memK23Block1Next, hv0_v.2.2]) hlt
                      (fun _ _ _ h' => h'))
              · rw [hpc_ne _ heq] at hsat
                rw [hcell_ne _ (fun hEqA => by
                  obtain ⟨hs, hd, _⟩ := chPrefixAddr_inj hEqA
                  have hs' : s1 = s0 := Fin.ext hs; have hd' : d1 = d0 := Fin.ext hd
                  have hc' : cz = c0 := Fin.ext (hcz.trans hv0_v.1.symm)
                  exact heq (by rw [hs', hd', hc']))]
                exact hChPref s1 d1 cz c1 hcz hc1 hsat
        | b0LdNumTok _ | b0StPerRank _ _ | b0Bar1Arrive | b0Bar1Wait | b0LdPrefix _ _
        | b0StPrefix _ _ | b0ZeroCtrl _ | b0Bar2Arrive | b0Bar2Wait =>
          exact False.elim hv0
        | done =>
          simp [memK23Block1Next] at hnx0

/-- UNSIGNED. **Unconditional `ImplementsAll` for repaired `memRoutedExtK23Launch`:**
from ANY initial state `σ₀` (zero functional routing parameter `R`), every complete run zeroes all
channel control slots, populates `rank_prefix_matrix` from S4 loads of `num_tokens_per_rank`,
populates `channel_prefix_matrix` from S4 loads of `is_token_in_rank`, and preserves every cell
outside `IsMemK23WrittenRegion` (including `is_token_in_rank` and `num_tokens_per_rank`). -/
theorem memRoutedExtK23_implementsAll (numRanks numChannels numTokens : Nat) (σ₀ : DistState) :
    ImplementsAll (memRoutedExtK23Launch numRanks numChannels numTokens) σ₀
      (MemK23Post numRanks numChannels numTokens σ₀) := by
  refine ⟨memRoutedExtK23_safe numRanks numChannels numTokens σ₀, ?_⟩
  intro sched f run comp
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens Bool.false Bool.false
  have hNR := (sl.run_invariants run).2.1
  obtain ⟨-, -, -, -, hFrame⟩ :=
    memK23StructInv_of_run numRanks numChannels numTokens Bool.false Bool.false σ₀ run
  have hMem := memK23MemInv_of_run run
  rcases hMem with ⟨-, -, hRankPref, hZeroCtrl, -, hChCount, hChPref⟩
  refine ⟨hNR, ?_, ?_, ?_, hFrame⟩
  · intro c s d slot
    exact hZeroCtrl c s d slot (by rw [comp.1 (notifyAgent d)]; trivial)
  · intro s d
    exact hRankPref s d (by rw [comp.1 (notifyAgent d)]; trivial)
  · intro c s d
    by_cases hc : c.val = 0
    · have hEq := hChCount s d c (by rw [comp.1 (chPrefixAgent s.val d.val c.val)]; trivial) (Or.inl hc)
      simpa [memK23ChPrefixSum, hc] using hEq
    · have hcPos : 1 ≤ c.val := by omega
      let c0 : Fin numChannels := ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) c.isLt⟩
      exact hChPref s d c0 c rfl hcPos (by rw [comp.1 (chPrefixAgent s.val d.val c0.val)]; trivial)

/-- UNSIGNED. **K22 → Memory-Routed K23 State Discharge (`DD:55–120`):**
starting from ANY state `σ` holding K22's `num_tokens_per_rank` and `is_token_in_rank` cells
(with `σ.numRanks = E.numRanks`), every complete run of `memRoutedExtK23Launch E.numRanks
E.numChannels E.numTokens` (taking ZERO functional routing parameter `R`) discharges
`AfterNotifyExtDispatchWithChPrefix E f23.mem`: zeroed channel control words, exact
`rank_prefix_matrix`, exact `channel_prefix_matrix`, and preserved `is_token_in_rank`. -/
theorem memRoutedExtK23_discharges_extDispatchWithChPrefix (E : ExtendedDispatchParams)
    (σ : DistState) (hNR : σ.numRanks = E.numRanks)
    (hNum : ∀ (s d : Fin E.numRanks),
      σ.cell (numTokensPerRankAddr s.val d.val) = .of .nat (E.toDispatchParams.routeLen s d))
    (hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))
    {sched : Schedule} {f23 : Config MemK23PC}
    (run : Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial σ) sched f23)
    (comp : Complete f23) :
    AfterNotifyExtDispatchWithChPrefix E f23.mem := by
  obtain ⟨hNR23, hZero, hRank, hCh, hFrame⟩ :=
    (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens σ).2 sched f23 run comp
  refine
    { base :=
        { numRanksEq := hNR23.trans hNR
          ringInit :=
            { startOffZero := fun c s d => hZero c s d 0
              endOffZero := fun c s d => hZero c s d 1
              tailZero := fun c s d => hZero c s d 3
              headZero := fun c s d => hZero c s d 2
              rankPrefix := fun s d => by
                rw [hRank s d, memK23RankPrefixSum_eq_endOffset E σ hNum s d]; rfl } }
      chPrefix := fun c s d => by
        rw [hCh c s d, memK23ChPrefixSum_eq_chEndOffset E σ hTok c s d]
      isTokenInRank := fun s t d => by
        rw [hFrame _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, isTokenInRankAddr])]
        exact hTok s t d }

/-- UNSIGNED. Direct corollary discharging `AfterNotifyExtDispatchWithChPrefix` from any complete
multi-rank K22 state satisfying `K22MultiRankPost`. -/
theorem memRoutedExtK23_discharges_of_k22MultiRankPost (E : ExtendedDispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks) {f22 : Config K22PC}
    (hK22 : K22MultiRankPost E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ f22)
    {sched : Schedule} {f23 : Config MemK23PC}
    (run : Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem) sched f23)
    (comp : Complete f23) :
    AfterNotifyExtDispatchWithChPrefix E f23.mem :=
  memRoutedExtK23_discharges_extDispatchWithChPrefix E f22.mem (hK22.1.trans hNR)
    (fun s d => (hK22.2.1 s d).1) (fun s t d => (hK22.2.2.1 s t d).1) run comp

/-! #### Single-Change Negative Controls for Memory-Routed K23 -/

/-- Helper: if NO occurrence in `h` is `.delivered` and every `acquireOf?` mode in `h` is
non-acquiring (`.plain` or `.atomic .sys .release`), then `HB l h p i j` implies `x.owner = y.owner`. -/
private theorem hb_same_owner_of_no_acquire {PC : Type} {l : Launch PC}
    {h : List Occurrence} {p : Addr}
    (hProgOwn : ∀ o ∈ h, o.program? = some o.owner)
    (hNoDel : ∀ o ∈ h, ∀ a tr st, o ≠ .delivered a tr st)
    (hNoAcq : ∀ o ∈ h, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
      m = .plain ∨ m = .atomic .sys .release)
    {i j : Nat} {x y : Occurrence}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hhb : HB l h p i j) :
    x.owner = y.owner := by
  have hNoPair : ∀ {a b m m'}, (m' = .plain ∨ m' = .atomic .sys .release) →
      ¬ Mode.Pairs l.reach p a b m m' := by
    intro a b m m' hm hpairs
    rcases hm with rfl | rfl <;> cases m <;> simp [Mode.Pairs, MemOrder.acquires] at hpairs
  have hDirect : ∀ {u v : Nat} {xu yv : Occurrence},
      h[u]? = some xu → h[v]? = some yv → DirectHB l h p u v → xu.owner = yv.owner := by
    intro u v xu yv hxu hyv hd
    rcases hd with ⟨x', y', hx', hy', -, hcases⟩
    rw [hxu] at hx'; cases hx'; rw [hyv] at hy'; cases hy'
    rcases hcases with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, -, hdel⟩ | ⟨a, b, c, m, -, he2, -, -, hsync⟩ |
        hcnt | hbar | hquiet
    · have h1 := hProgOwn xu (List.mem_of_getElem? hxu)
      have h2 := hProgOwn yv (List.mem_of_getElem? hyv)
      rw [h1] at hpx; rw [h2] at hpy
      exact (Option.some.inj hpx).trans (Option.some.inj hpy).symm
    · rcases hround with ⟨c, a, b, m, m', members, k, -, -, -, -, -, -, -, -, -, hj, -, -, hpairs⟩
      obtain ⟨y', hy', hey'⟩ := Option.bind_eq_some_iff.mp hj
      rw [hyv] at hy'; cases hy'
      have hm' := hNoAcq yv (List.mem_of_getElem? hyv) b _ c m' hey' rfl
      exact False.elim (hNoPair hm' hpairs)
    · exact absurd hdel (hNoDel yv (List.mem_of_getElem? hyv) a t u)
    · rcases hsync with ⟨c', m1, m2, -, hacq', hpairs⟩
      have hm2 := hNoAcq yv (List.mem_of_getElem? hyv) b.1 b.2 c' m2 he2 hacq'
      exact False.elim (hNoPair hm2 hpairs)
    · rcases hcnt with ⟨a, ev, b, c, amt, m, cmp, n, m', -, -, -, hj, -, -, -, hpairs⟩
      obtain ⟨y', hy', hey'⟩ := Option.bind_eq_some_iff.mp hj
      rw [hyv] at hy'; cases hy'
      have hm' := hNoAcq yv (List.mem_of_getElem? hyv) b _ c m' hey' rfl
      exact False.elim (hNoPair hm' hpairs)
    · obtain ⟨a, t, s, hdel⟩ := BarrierCompletionEdge.delivered hbar
      rw [hxu] at hdel; exact absurd (Option.some.inj hdel) (hNoDel xu (List.mem_of_getElem? hxu) a t s)
    · rcases hquiet with ⟨a, t, s, -, -, -, -, -, hdel, -⟩
      rw [hxu] at hdel; exact absurd (Option.some.inj hdel) (hNoDel xu (List.mem_of_getElem? hxu) a t s)
  induction hhb generalizing y with
  | single d => exact hDirect hx hy d
  | tail h1 d ih =>
    rcases id d with ⟨xb, yb, hxb, hyb, -⟩
    exact (ih hxb).trans (hDirect hxb hy d)

/-- Helper stepping one singleton agent through `emitGroup` + `fire` (2 steps) for load/store/bump/wait. -/
private theorem memK23_step_two {numRanks numChannels numTokens : Nat} {dE dC : Bool}
    {σ₀ : DistState} {sched : Schedule} {s : Config MemK23PC}
    (run : Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
      ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched s)
    {a : Agent} {pc : MemK23PC} {h : Emission} (k : List (Option MemCell) → MemK23PC)
    (hat : s.pc a = some (.ready pc))
    (hnx : ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).program a).next pc s.mem =
      .emitGroup h [] k)
    {σ' : DistState} {v : Option MemCell}
    (hfire : Fire (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
      { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending } h σ' s.pending v) :
    ∃ s',
      Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
        ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀)
        (sched ++ [.agent a, .agent a]) s' ∧
      s'.mem = σ' ∧
      s'.history = s.history ++ [.segment a ∅ ∅, .issued a h] ∧
      s'.pc = Function.update s.pc a (some (.ready (k [v]))) := by
  let l := memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens dE dC
  let s1 : Config MemK23PC :=
    { mem := s.mem, history := s.history ++ [.segment a ∅ ∅], pending := s.pending,
      pc := Function.update s.pc a (some (.waiting h [] k)) }
  have h1 : step l s (.agent a) s1 := by
    have mv := sl.step_segment run hat
    simpa [s1, hnx, Next.cursor] using mv
  have run1 : Run l (l.initial σ₀) (sched ++ [.agent a]) s1 :=
    Run.trans run (.cons h1 (.nil _))
  have h2 : step l s1 (.agent a)
      { mem := σ', history := s1.history ++ [.issued a h], pending := s.pending,
        pc := Function.update s1.pc a (some (.ready (k [v]))) } := by
    refine sl.step_fire_singleton run1 (by simp [s1]) ?_ hfire
    intro ak p m hm
    obtain ⟨hnone, hb0, hb1, -, -⟩ := memK23StructInv_of_run numRanks numChannels numTokens dE dC σ₀ run
    cases hr : notifyRank? numRanks a with
    | some r =>
      have ha := notifyRank?_eq_some_iff.mp hr; subst ha
      have hv0 := hb0 r; rw [hat] at hv0
      simp only [memRoutedExtK23LaunchWith, notifyRank?_notifyAgent] at hnx
      have hacc := (memK23Block0Next_emit_props hv0.1 hnx).2.2.2.1 ak p m hm
      rcases hacc.2 with ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, _, _, rfl⟩ | ⟨-, c, s', slot, rfl⟩
      all_goals try simp [AccessibleAt, Accessible, memRoutedExtK23LaunchWith, numTokensPerRankAddr, perRankBufAddr, rankPrefixAddr]
      · have hsp := extCtrlAddr_space c s' r.val slot
        rcases hp : extCtrlAddr c s' r.val slot with ⟨sp, reg, off⟩
        simp only [hp] at hsp; subst hsp; simp
    | none =>
      cases hc : chPrefixCoords? numRanks numChannels a with
      | none => exact absurd (hnone a hr hc) (by rw [hat]; simp)
      | some triple =>
        rcases triple with ⟨s0, d0, c0⟩
        have ha := chPrefixCoords?_eq_some_iff.mp hc; subst ha
        have hv1 := hb1 s0 d0 c0; rw [hat] at hv1
        simp only [memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent, chPrefixCoords?_chPrefixAgent] at hnx
        have hacc := (memK23Block1Next_emit_props hv1.1 hnx).2.2.2.1 ak p m hm
        rcases hacc.2 with ⟨-, _, rfl⟩ | ⟨-, rfl⟩ | ⟨-, _, _, _, rfl⟩
        all_goals simp [AccessibleAt, Accessible, memRoutedExtK23LaunchWith, isTokenInRankAddr, chPrefixAddr]
  have run2 : Run l (l.initial σ₀) ((sched ++ [.agent a]) ++ [.agent a]) _ :=
    Run.trans run1 (.cons h2 (.nil _))
  rw [List.append_assoc] at run2
  refine ⟨_, run2, rfl, ?_, ?_⟩
  · simp [s1, List.append_assoc]
  · simp [s1, Function.update_idem]

/-- Helper stepping one block `0` rank `r` from `.b0LdNumTok k` to `.b0Bar1Arrive` (collecting only
`.plain` loads and stores with zero acquires). -/
private theorem memK23_b0_advance_to_bar1 {numRanks numChannels numTokens : Nat} {dE dC : Bool}
    {σ₀ : DistState} (r : Fin numRanks) :
    ∀ k < numRanks, ∀ {sched : Schedule} {s : Config MemK23PC},
      Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
        ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched s →
      s.pc (notifyAgent r) = some (.ready (.b0LdNumTok k)) →
      (∀ o ∈ s.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
        m = .plain ∨ m = .atomic .sys .release) →
      ∃ sched' s',
        Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC)
          ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE dC).initial σ₀) sched' s' ∧
        s'.pc (notifyAgent r) = some (.ready .b0Bar1Arrive) ∧
        (∀ b, b ≠ notifyAgent r → s'.pc b = s.pc b) ∧
        (∀ o ∈ s.history, o ∈ s'.history) ∧
        (∀ peer, k ≤ peer → peer < numRanks →
          ∃ v, Occurrence.issued (notifyAgent r)
            { actor := notifyAgent r,
              event := .access .store (perRankBufAddr r.val peer) .plain,
              data := .store (.of .nat v) } ∈ s'.history) ∧
        (∀ o ∈ s'.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
          m = .plain ∨ m = .atomic .sys .release) := by
  intro k hk
  induction hrem : numRanks - k generalizing k with
  | zero => omega
  | succ m ih =>
    intro sched s run hat hNoAcq
    have hk_lt : k < numRanks := by omega
    -- Step 1: `b0LdNumTok k`
    obtain ⟨s1, run1, -, hhist1, hpc1⟩ := memK23_step_two run
      (fun vs => .b0StPerRank k (readNatLoad vs)) hat
      (by simp [memRoutedExtK23LaunchWith, notifyRank?_notifyAgent, memK23Block0Next, hk_lt])
      (Fire.load (notifyAgent r) (numTokensPerRankAddr r.val k) .plain)
    let cnt := readNatLoad [some (s.mem.cell (numTokensPerRankAddr r.val k))]
    have hat1 : s1.pc (notifyAgent r) = some (.ready (.b0StPerRank k cnt)) := by
      rw [hpc1, Function.update_self]
    -- Step 2: `b0StPerRank k cnt`
    obtain ⟨s2, run2, -, hhist2, hpc2⟩ := memK23_step_two run1
      (fun _ => if k + 1 < numRanks then .b0LdNumTok (k + 1) else .b0Bar1Arrive) hat1
      (by simp [memRoutedExtK23LaunchWith, notifyRank?_notifyAgent, memK23Block0Next, hk_lt])
      (Fire.store (notifyAgent r) (perRankBufAddr r.val k) .plain (.of .nat cnt))
    have hNoAcq2 : ∀ o ∈ s2.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
        m = .plain ∨ m = .atomic .sys .release := by
      intro o ho a e c md he haq
      rw [hhist2, hhist1, List.mem_append, List.mem_append] at ho
      rcases ho with (ho | ho) | ho
      · exact hNoAcq o ho a e c md he haq
      · simp at ho; rcases ho with rfl | rfl
        · simp [Occurrence.event?] at he
        · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
          simp [Event.acquireOf?, AccessKind.reads] at haq; exact Or.inl haq.2.symm
      · simp at ho; rcases ho with rfl | rfl
        · simp [Occurrence.event?] at he
        · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
          simp [Event.acquireOf?, AccessKind.reads] at haq
    have hMemSt : Occurrence.issued (notifyAgent r)
        { actor := notifyAgent r,
          event := .access .store (perRankBufAddr r.val k) .plain,
          data := .store (.of .nat cnt) } ∈ s2.history := by
      rw [hhist2]; simp
    have hSub2 : ∀ o ∈ s.history, o ∈ s2.history := fun o ho => by
      rw [hhist2, hhist1]; exact List.mem_append_left _ (List.mem_append_left _ ho)
    have hpc2_ne : ∀ b, b ≠ notifyAgent r → s2.pc b = s.pc b := fun b hb => by
      rw [hpc2, Function.update_of_ne hb, hpc1, Function.update_of_ne hb]
    by_cases hlast : k + 1 < numRanks
    · have hat2 : s2.pc (notifyAgent r) = some (.ready (.b0LdNumTok (k + 1))) := by
        rw [hpc2, Function.update_self, if_pos hlast]
      obtain ⟨sched', s', run', hat', hpc', hSub', hSt', hNA'⟩ :=
        ih (k + 1) (by omega) (by omega) run2 hat2 hNoAcq2
      refine ⟨sched', s', run', hat', fun b hb => (hpc' b hb).trans (hpc2_ne b hb),
        fun o ho => hSub' o (hSub2 o ho), ?_, hNA'⟩
      intro peer hge hlt
      by_cases hp : peer = k
      · subst hp; exact ⟨cnt, hSub' _ hMemSt⟩
      · exact hSt' peer (by omega) hlt
    · have hat2 : s2.pc (notifyAgent r) = some (.ready .b0Bar1Arrive) := by
        rw [hpc2, Function.update_self, if_neg hlast]
      refine ⟨_, s2, run2, hat2, hpc2_ne, hSub2, ?_, hNoAcq2⟩
      intro peer hge hlt
      have hp : peer = k := by omega
      subst hp; exact ⟨cnt, hMemSt⟩

/-- Helper stepping one block `1..numRanks` thread `(s, d, c)` from its starting PC through
`b1StCount` (with `droppedChBarrier = Bool.true`, emitting ONLY `.plain` loads and stores). -/
private theorem memK23_b1_advance_to_stCount {numRanks numChannels numTokens : Nat} {dE : Bool}
    {σ₀ : DistState} (sr dr : Fin numRanks) (cr : Fin numChannels) :
    ∀ tok acc, tok ≤ k23TokenEnd numChannels numTokens cr.val →
      ∀ {sched : Schedule} {s : Config MemK23PC},
        Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE Bool.true)
          ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE Bool.true).initial σ₀) sched s →
        s.pc (chPrefixAgent sr.val dr.val cr.val) =
          some (.ready (if tok < k23TokenEnd numChannels numTokens cr.val then .b1LdTok tok acc else .b1StCount acc)) →
        (∀ o ∈ s.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
          m = .plain ∨ m = .atomic .sys .release) →
        ∃ sched' s' cnt,
          Run (memRoutedExtK23LaunchWith numRanks numChannels numTokens dE Bool.true)
            ((memRoutedExtK23LaunchWith numRanks numChannels numTokens dE Bool.true).initial σ₀) sched' s' ∧
          s'.pc (chPrefixAgent sr.val dr.val cr.val) =
            some (.ready (if cr.val = 0 ∧ 1 < numChannels then .b1PrefixLd 1 cnt else .done)) ∧
          (∀ b, b ≠ chPrefixAgent sr.val dr.val cr.val → s'.pc b = s.pc b) ∧
          (∀ o ∈ s.history, o ∈ s'.history) ∧
          Occurrence.issued (chPrefixAgent sr.val dr.val cr.val)
            { actor := chPrefixAgent sr.val dr.val cr.val,
              event := .access .store (chPrefixAddr sr.val dr.val cr.val) .plain,
              data := .store (.of .nat cnt) } ∈ s'.history ∧
          (∀ o ∈ s'.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
            m = .plain ∨ m = .atomic .sys .release) := by
  intro tok acc hle
  induction hrem : k23TokenEnd numChannels numTokens cr.val - tok generalizing tok acc with
  | zero =>
    intro sched s run hat hNoAcq
    have hnotlt : ¬ (tok < k23TokenEnd numChannels numTokens cr.val) := by omega
    rw [if_neg hnotlt] at hat
    obtain ⟨s1, run1, -, hhist1, hpc1⟩ := memK23_step_two run
      (fun _ => if cr.val = 0 ∧ 1 < numChannels then .b1PrefixLd 1 acc else .done) hat
      (by simp [memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent, chPrefixCoords?_chPrefixAgent,
        memK23Block1Next])
      (Fire.store (chPrefixAgent sr.val dr.val cr.val) (chPrefixAddr sr.val dr.val cr.val) .plain (.of .nat acc))
    refine ⟨_, s1, acc, run1, ?_, fun b hb => by rw [hpc1, Function.update_of_ne hb],
      fun o ho => by rw [hhist1]; exact List.mem_append_left _ ho,
      by rw [hhist1]; simp, ?_⟩
    · rw [hpc1, Function.update_self]
    · intro o ho a e c md he haq
      rw [hhist1, List.mem_append] at ho
      rcases ho with ho | ho
      · exact hNoAcq o ho a e c md he haq
      · simp at ho; rcases ho with rfl | rfl
        · simp [Occurrence.event?] at he
        · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
          simp [Event.acquireOf?, AccessKind.reads] at haq
  | succ m ih =>
    intro sched s run hat hNoAcq
    have hlt : tok < k23TokenEnd numChannels numTokens cr.val := by omega
    rw [if_pos hlt] at hat
    obtain ⟨s1, run1, -, hhist1, hpc1⟩ := memK23_step_two run
      (fun vs =>
        let acc' := acc + if readBoolLoad vs then 1 else 0
        if tok + 1 < k23TokenEnd numChannels numTokens cr.val then .b1LdTok (tok + 1) acc' else .b1StCount acc') hat
      (by simp [memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent, chPrefixCoords?_chPrefixAgent,
        memK23Block1Next, hlt])
      (Fire.load (chPrefixAgent sr.val dr.val cr.val) (isTokenInRankAddr sr.val tok dr.val) .plain)
    let acc' := acc + if readBoolLoad [some (s.mem.cell (isTokenInRankAddr sr.val tok dr.val))] then 1 else 0
    have hat1 : s1.pc (chPrefixAgent sr.val dr.val cr.val) =
        some (.ready (if tok + 1 < k23TokenEnd numChannels numTokens cr.val then .b1LdTok (tok + 1) acc' else .b1StCount acc')) := by
      rw [hpc1, Function.update_self]
    have hNoAcq1 : ∀ o ∈ s1.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
        m = .plain ∨ m = .atomic .sys .release := by
      intro o ho a e c md he haq
      rw [hhist1, List.mem_append] at ho
      rcases ho with ho | ho
      · exact hNoAcq o ho a e c md he haq
      · simp at ho; rcases ho with rfl | rfl
        · simp [Occurrence.event?] at he
        · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
          simp [Event.acquireOf?, AccessKind.reads] at haq; exact Or.inl haq.2.symm
    obtain ⟨sched', s', cnt, run', hat', hpc', hSub', hSt', hNA'⟩ :=
      ih (tok + 1) acc' (by omega) (by omega) run1 hat1 hNoAcq1
    refine ⟨sched', s', cnt, run', hat',
      fun b hb => (hpc' b hb).trans (by rw [hpc1, Function.update_of_ne hb]),
      fun o ho => hSub' o (by rw [hhist1]; exact List.mem_append_left _ ho),
      hSt', hNA'⟩

/-- UNSIGNED. **Negative Control 1 (`DD:70` dropped exit-acquire):** setting `droppedExitAcquire :=
Bool.true` breaks `DRF` for every `2 ≤ numRanks` and every `σ₀` (concurrent plain store by rank `0`
and plain load by rank `1` on `perRankBufAddr 0 1` with no acquire edge across barrier 1). -/
theorem neg_memRoutedExtK23_droppedExitAcquire_not_drf (numRanks numChannels numTokens : Nat)
    (hN : 2 ≤ numRanks) (σ₀ : DistState) :
    ¬ DRF (memRoutedExtK23LaunchWith numRanks numChannels numTokens Bool.true Bool.false) σ₀ := by
  intro hdrf
  let l := memRoutedExtK23LaunchWith numRanks numChannels numTokens Bool.true Bool.false
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens Bool.true Bool.false
  -- Advance ALL ranks `0..numRanks-1` through `b0LdNumTok`/`b0StPerRank` AND `b0Bar1Arrive`!
  have hAllArrive : ∀ m ≤ numRanks,
      ∃ sched s,
        Run l (l.initial σ₀) sched s ∧
        (∀ r : Fin numRanks, r.val < m → s.pc (notifyAgent r) = some (.ready .b0Bar1Wait)) ∧
        (∀ r : Fin numRanks, m ≤ r.val → s.pc (notifyAgent r) = some (.ready (.b0LdNumTok 0))) ∧
        (∀ r : Fin numRanks, r.val < m → ∀ peer < numRanks,
          ∃ v, Occurrence.issued (notifyAgent r)
            { actor := notifyAgent r,
              event := .access .store (perRankBufAddr r.val peer) .plain,
              data := .store (.of .nat v) } ∈ s.history) ∧
        (∀ o ∈ s.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
          m = .plain ∨ m = .atomic .sys .release) := by
    intro m hm
    induction m with
    | zero =>
      refine ⟨[], l.initial σ₀, .nil _, fun r hr => by omega, ?_, fun r hr => by omega, by simp [Launch.initial]⟩
      intro r _; simp [l, Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_notifyAgent]
    | succ m ih =>
      obtain ⟨sched, s, run, hDone, hTodo, hSt, hNA⟩ := ih (by omega)
      let rm : Fin numRanks := ⟨m, by omega⟩
      obtain ⟨sched1, s1, run1, hat1, hpc1, hSub1, hSt1, hNA1⟩ :=
        memK23_b0_advance_to_bar1 rm 0 (by omega) run (hTodo rm (Nat.le_refl _)) hNA
      obtain ⟨s2, run2, -, hhist2, hpc2⟩ := memK23_step_two run1 (fun _ => .b0Bar1Wait) hat1
        (by simp [memRoutedExtK23LaunchWith, notifyRank?_notifyAgent, memK23Block0Next])
        (Fire.bump (notifyAgent rm) ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
          (Counter.value l.initialCount ((s1.history ++ [Occurrence.segment (notifyAgent rm) ∅ ∅]).filterMap Occurrence.event?) notifyBarrierCounter)
          (fun _ => rfl))
      refine ⟨_, s2, run2, ?_, ?_, ?_, ?_⟩
      · intro r hr
        by_cases hrm : r.val = m
        · have hEq : r = rm := Fin.ext hrm; subst hEq; rw [hpc2, Function.update_self]
        · have hne : notifyAgent r ≠ notifyAgent rm := fun heq => hrm (congrArg Fin.val (notifyAgent_injective heq))
          rw [hpc2, Function.update_of_ne hne, hpc1 _ hne]
          exact hDone r (by omega)
      · intro r hr
        have hne : notifyAgent r ≠ notifyAgent rm := fun heq => by
          have := congrArg Fin.val (notifyAgent_injective heq); dsimp [rm] at this; omega
        rw [hpc2, Function.update_of_ne hne, hpc1 _ hne]
        exact hTodo r (by omega)
      · intro r hr peer hpeer
        by_cases hrm : r.val = m
        · have hEq : r = rm := Fin.ext hrm; subst hEq
          obtain ⟨v, hv⟩ := hSt1 peer (Nat.zero_le _) hpeer
          exact ⟨v, by rw [hhist2]; exact List.mem_append_left _ hv⟩
        · obtain ⟨v, hv⟩ := hSt r (by omega) peer hpeer
          exact ⟨v, by rw [hhist2]; exact List.mem_append_left _ (hSub1 _ hv)⟩
      · intro o ho a e c md he haq
        rw [hhist2, List.mem_append] at ho
        rcases ho with ho | ho
        · exact hNA1 o ho a e c md he haq
        · simp at ho; rcases ho with rfl | rfl
          · simp [Occurrence.event?] at he
          · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
            simp [Event.acquireOf?] at haq; exact Or.inr haq.2.symm
  obtain ⟨sched, s, run, hWaitAll, -, hStAll, hNA⟩ := hAllArrive numRanks (Nat.le_refl _)
  let r0 : Fin numRanks := ⟨0, by omega⟩
  let r1 : Fin numRanks := ⟨1, by omega⟩
  -- Counter value of `notifyBarrierCounter` is `≥ numRanks` because all `numRanks` ranks arrived!
  have hCtrGe : 1 * numRanks ≤ Counter.value l.initialCount
      ((s.history ++ [Occurrence.segment (notifyAgent r1) ∅ ∅]).filterMap Occurrence.event?) notifyBarrierCounter := by
    have htr_eq : ((s.history ++ [Occurrence.segment (notifyAgent r1) ∅ ∅]).filterMap Occurrence.event?) = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr_eq, memK23_counterValue_b0 run]
    have hall : ∀ a ∈ notifyRoster numRanks, 1 ≤ Trace.arrivals s.trace a notifyBarrierCounter := by
      intro a ha
      obtain ⟨r, -, rfl⟩ := List.mem_map.mp ha
      rw [actorBarTrace_arrivals_eq _ (by simp [notifyBarrierCounter, Counter.IsBarrier])]
      have hsr := (memK23StructInv_of_run numRanks numChannels numTokens Bool.true Bool.false σ₀ run).2.1 r
      rw [hWaitAll r r.isLt] at hsr
      rw [hsr.2]; simp [memK23B0BarStage, expectedTwoRoundBar, Trace.arrivals, Event.bump?]
    simpa [notifyRoster_length] using sum_ge_mul_length hall
  -- Step `r1` across `.b0Bar1Wait` (mode `.plain`!)
  obtain ⟨s1, run1, -, hhist1, hpc1⟩ := memK23_step_two run (fun _ => .b0LdPrefix 0 0) (hWaitAll r1 r1.isLt)
    (by simp [memRoutedExtK23LaunchWith, notifyRank?_notifyAgent, memK23Block0Next])
    (Fire.wait (notifyAgent r1) notifyBarrierCounter .ge (1 * numRanks) (memK23ExitMode Bool.true) _ rfl hCtrGe)
  have hat1 : s1.pc (notifyAgent r1) = some (.ready (.b0LdPrefix 0 0)) := by
    rw [hpc1, Function.update_self]
  -- Step `r1` across `.b0LdPrefix 0 0` (plain load of `perRankBufAddr 0 1`!)
  obtain ⟨s2, run2, -, hhist2, -⟩ := memK23_step_two run1 (fun vs => .b0StPrefix 0 (0 + readNatLoad vs)) hat1
    (by simp [memRoutedExtK23LaunchWith, notifyRank?_notifyAgent, memK23Block0Next, show 0 < numRanks by omega])
    (Fire.load (notifyAgent r1) (perRankBufAddr 0 r1.val) .plain)
  have hNA2 : ∀ o ∈ s2.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
      m = .plain ∨ m = .atomic .sys .release := by
    intro o ho a e c md he haq
    rw [hhist2, hhist1, List.mem_append, List.mem_append] at ho
    rcases ho with (ho | ho) | ho
    · exact hNA o ho a e c md he haq
    · simp at ho; rcases ho with rfl | rfl
      · simp [Occurrence.event?] at he
      · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
        simp [memK23ExitMode, Event.acquireOf?] at haq; exact Or.inl haq.2.symm
    · simp at ho; rcases ho with rfl | rfl
      · simp [Occurrence.event?] at he
      · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
        simp [Event.acquireOf?, AccessKind.reads] at haq; exact Or.inl haq.2.symm
  obtain ⟨v0, hv0⟩ := hStAll r0 (by omega) 1 (by omega)
  have hMemSt : Occurrence.issued (notifyAgent r0)
      { actor := notifyAgent r0,
        event := .access .store (perRankBufAddr 0 1) .plain,
        data := .store (.of .nat v0) } ∈ s2.history := by
    rw [hhist2, hhist1]; exact List.mem_append_left _ (List.mem_append_left _ hv0)
  have hMemLd : Occurrence.issued (notifyAgent r1)
      { actor := notifyAgent r1,
        event := .access .load (perRankBufAddr 0 1) .plain } ∈ s2.history := by
    rw [hhist2]; simp [r1]
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hMemSt
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hMemLd
  have hinv2 := sl.run_invariants run2
  have hne : i ≠ j := by
    intro hEq; subst hEq; rw [hi] at hj; simp at hj
  have hneOwn : notifyAgent r0 ≠ notifyAgent r1 := fun heq => by
    have := congrArg Fin.val (notifyAgent_injective heq); simp [r0, r1] at this
  have hNoHB1 : ¬ HB l s2.history (perRankBufAddr 0 1) i j := fun hhb =>
    hneOwn (hb_same_owner_of_no_acquire (fun o ho => (hinv2.2.2.1 o ho).1)
      (fun o ho => (hinv2.2.2.1 o ho).2.1) hNA2 hi hj hhb)
  have hNoHB2 : ¬ HB l s2.history (perRankBufAddr 0 1) j i := fun hhb =>
    hneOwn.symm (hb_same_owner_of_no_acquire (fun o ho => (hinv2.2.2.1 o ho).1)
      (fun o ho => (hinv2.2.2.1 o ho).2.1) hNA2 hj hi hhb)
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · exact hdrf _ _ run2 ⟨i, j, _, _, perRankBufAddr 0 1, .store, .load, .plain, .plain,
      hlt, hi, hj,
      by simp [Occurrence.access, Event.accesses],
      by simp [Occurrence.access, Event.accesses],
      Or.inl rfl, by simp [Mode.AtomicFor], hNoHB1⟩
  · exact hdrf _ _ run2 ⟨j, i, _, _, perRankBufAddr 0 1, .load, .store, .plain, .plain,
      hlt, hj, hi,
      by simp [Occurrence.access, Event.accesses],
      by simp [Occurrence.access, Event.accesses],
      Or.inr rfl, by simp [Mode.AtomicFor], hNoHB2⟩

/-- UNSIGNED. **Negative Control 2 (`DD:114` dropped CTA `T.sync_threads()` in `bx >= 1`):**
setting `droppedChBarrier := Bool.true` breaks `DRF` for every `0 < numRanks`, `2 ≤ numChannels`,
and every `σ₀` (thread `c = 1` plain-stores `chPrefixAddr 0 0 1` and thread `c = 0` plain-loads
`chPrefixAddr 0 0 1` with zero CTA barrier synchronization). -/
theorem neg_memRoutedExtK23_droppedChBarrier_not_drf (numRanks numChannels numTokens : Nat)
    (hN : 0 < numRanks) (hC : 2 ≤ numChannels) (σ₀ : DistState) :
    ¬ DRF (memRoutedExtK23LaunchWith numRanks numChannels numTokens Bool.false Bool.true) σ₀ := by
  intro hdrf
  let l := memRoutedExtK23LaunchWith numRanks numChannels numTokens Bool.false Bool.true
  have sl := memRoutedExtK23_singleton numRanks numChannels numTokens Bool.false Bool.true
  let s0 : Fin numRanks := ⟨0, hN⟩
  let d0 : Fin numRanks := ⟨0, hN⟩
  let c0 : Fin numChannels := ⟨0, by omega⟩
  let c1 : Fin numChannels := ⟨1, by omega⟩
  -- Step 1: advance thread `c1` through `b1LdTok* → b1StCount` (plain store to `chPrefixAddr 0 0 1`)
  have hInit1 : (l.initial σ₀).pc (chPrefixAgent 0 0 1) =
      some (.ready (if k23TokenStart numChannels numTokens 1 < k23TokenEnd numChannels numTokens 1
        then .b1LdTok (k23TokenStart numChannels numTokens 1) 0 else .b1StCount 0)) := by
    change (l.initial σ₀).pc (chPrefixAgent s0.val d0.val c1.val) = _
    simp only [l, Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent,
      chPrefixCoords?_chPrefixAgent, memK23Block1StartPC]; rfl
  have hStartLeEnd1 : k23TokenStart numChannels numTokens 1 ≤ k23TokenEnd numChannels numTokens 1 := by
    unfold k23TokenStart k23TokenEnd; omega
  obtain ⟨sched1, st1, cnt1, run1, -, hpc1, -, hMemSt1, hNA1⟩ :=
    memK23_b1_advance_to_stCount s0 d0 c1 (k23TokenStart numChannels numTokens 1) 0 hStartLeEnd1
      (.nil _) hInit1 (by simp [Launch.initial])
  -- Step 2: advance thread `c0` through `b1LdTok* → b1StCount` (lands at `.b1PrefixLd 1 cnt0`)
  have hne01 : chPrefixAgent 0 0 0 ≠ chPrefixAgent 0 0 1 := fun h => by
    have := (chPrefixAgent_inj h).2.2; omega
  have hInit0 : st1.pc (chPrefixAgent 0 0 0) =
      some (.ready (if k23TokenStart numChannels numTokens 0 < k23TokenEnd numChannels numTokens 0
        then .b1LdTok (k23TokenStart numChannels numTokens 0) 0 else .b1StCount 0)) := by
    rw [hpc1 _ hne01]
    change (l.initial σ₀).pc (chPrefixAgent s0.val d0.val c0.val) = _
    simp only [l, Launch.initial, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent,
      chPrefixCoords?_chPrefixAgent, memK23Block1StartPC]; rfl
  have hStartLeEnd0 : k23TokenStart numChannels numTokens 0 ≤ k23TokenEnd numChannels numTokens 0 := by
    unfold k23TokenStart k23TokenEnd; omega
  obtain ⟨sched2, st2, cnt0, run2, hat2, -, hSub2, -, hNA2⟩ :=
    memK23_b1_advance_to_stCount s0 d0 c0 (k23TokenStart numChannels numTokens 0) 0 hStartLeEnd0
      run1 hInit0 hNA1
  have hat2' : st2.pc (chPrefixAgent 0 0 0) = some (.ready (.b1PrefixLd 1 cnt0)) := by
    simpa [c0, show 1 < numChannels by omega] using hat2
  -- Step 3: thread `c0` performs plain load of `chPrefixAddr 0 0 1`!
  obtain ⟨st3, run3, -, hhist3, -⟩ := memK23_step_two run2 (fun vs => .b1PrefixSt 1 (cnt0 + readNatLoad vs)) hat2'
    (by
      change (l.program (chPrefixAgent s0.val d0.val c0.val)).next (.b1PrefixLd 1 cnt0) st2.mem = _
      simp only [l, memRoutedExtK23LaunchWith, notifyRank?_chPrefixAgent, chPrefixCoords?_chPrefixAgent,
        memK23Block1Next, show 1 < numChannels by omega, ↓reduceIte]; rfl)
    (Fire.load (chPrefixAgent 0 0 0) (chPrefixAddr 0 0 1) .plain)
  have hNA3 : ∀ o ∈ st3.history, ∀ a e c m, o.event? = some (a, e) → e.acquireOf? = some (c, m) →
      m = .plain ∨ m = .atomic .sys .release := by
    intro o ho a e c md he haq
    rw [hhist3, List.mem_append] at ho
    rcases ho with ho | ho
    · exact hNA2 o ho a e c md he haq
    · simp at ho; rcases ho with rfl | rfl
      · simp [Occurrence.event?] at he
      · simp [Occurrence.event?] at he; rcases he with ⟨-, rfl⟩
        simp [Event.acquireOf?, AccessKind.reads] at haq; exact Or.inl haq.2.symm
  have hSt3 : Occurrence.issued (chPrefixAgent 0 0 1)
      { actor := chPrefixAgent 0 0 1,
        event := .access .store (chPrefixAddr 0 0 1) .plain,
        data := .store (.of .nat cnt1) } ∈ st3.history := by
    rw [hhist3]; exact List.mem_append_left _ (hSub2 _ hMemSt1)
  have hLd3 : Occurrence.issued (chPrefixAgent 0 0 0)
      { actor := chPrefixAgent 0 0 0,
        event := .access .load (chPrefixAddr 0 0 1) .plain } ∈ st3.history := by
    rw [hhist3]; simp
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hSt3
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hLd3
  have hinv3 := sl.run_invariants run3
  have hne : i ≠ j := by
    intro hEq; subst hEq; rw [hi] at hj; simp at hj
  have hNoHB1 : ¬ HB l st3.history (chPrefixAddr 0 0 1) i j := fun hhb =>
    hne01.symm (hb_same_owner_of_no_acquire (fun o ho => (hinv3.2.2.1 o ho).1)
      (fun o ho => (hinv3.2.2.1 o ho).2.1) hNA3 hi hj hhb)
  have hNoHB2 : ¬ HB l st3.history (chPrefixAddr 0 0 1) j i := fun hhb =>
    hne01 (hb_same_owner_of_no_acquire (fun o ho => (hinv3.2.2.1 o ho).1)
      (fun o ho => (hinv3.2.2.1 o ho).2.1) hNA3 hj hi hhb)
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · exact hdrf _ _ run3 ⟨i, j, _, _, chPrefixAddr 0 0 1, .store, .load, .plain, .plain,
      hlt, hi, hj,
      by simp [Occurrence.access, Event.accesses],
      by simp [Occurrence.access, Event.accesses],
      Or.inl rfl, by simp [Mode.AtomicFor], hNoHB1⟩
  · exact hdrf _ _ run3 ⟨j, i, _, _, chPrefixAddr 0 0 1, .load, .store, .plain, .plain,
      hlt, hj, hi,
      by simp [Occurrence.access, Event.accesses],
      by simp [Occurrence.access, Event.accesses],
      Or.inr rfl, by simp [Mode.AtomicFor], hNoHB2⟩

/-- UNSIGNED. **Negative Control 3 (corrupted K22 `is_token_in_rank` cell):** flipping a SINGLE
K22 `is_token_in_rank[t, d]` cell on rank `s` (leaving all other cells intact) causes EVERY
complete run of `memRoutedExtK23Launch` to produce the wrong `channel_prefix_matrix` and fail
`AfterNotifyExtDispatchWithChPrefix` directly through S4 loads (and a complete run exists). -/
theorem neg_memRoutedExtK23_corruptedIsTokenInRank_fails_post (E : ExtendedDispatchParams)
    (σ_good : DistState)
    (hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ_good.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))
    (s d : Fin E.numRanks) (t : Fin E.numTokens) :
    let σ_bad : DistState :=
      { σ_good with
        cell := Function.update σ_good.cell (isTokenInRankAddr s.val t.val d.val)
          (.of .bool (!E.toDispatchParams.tokenToRank s t d)) }
    Completes (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens) σ_bad ∧
    ∀ sched f23,
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial σ_bad) sched f23 →
      Complete f23 →
      ¬ AfterNotifyExtDispatchWithChPrefix E f23.mem := by
  intro σ_bad
  refine ⟨memRoutedExtK23_completes E.numRanks E.numChannels E.numTokens σ_bad, ?_⟩
  intro sched f23 run comp hAfter
  obtain ⟨-, -, -, hCh, -⟩ :=
    (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens σ_bad).2 sched f23 run comp
  let ch := E.tokenChannel t
  have hActual := hCh ch s d
  have hExpect := hAfter.chPrefix ch s d
  rw [hActual] at hExpect
  have hSumEq : memK23ChPrefixSum σ_bad E.numChannels E.numTokens s.val d.val ch.val =
      E.chEndOffset ch s d := by
    have := congrArg (fun c => (c.readAs .nat).getD 0) hExpect
    simpa [MemCell.readAs_of_same] using this
  -- Compare `memK23ChPrefixSum σ_bad` vs `memK23ChPrefixSum σ_good` (which equals `E.chEndOffset ch s d`):
  rw [← memK23ChPrefixSum_eq_chEndOffset E σ_good hTok ch s d] at hSumEq
  unfold memK23ChPrefixSum at hSumEq
  rw [Finset.sum_range_succ, Finset.sum_range_succ] at hSumEq
  -- For every `c' < ch.val`, `t ∉ [start c', end c')`, so `memK23ChCount` is unchanged!
  have hPrevEq :
      (∑ c' ∈ Finset.range ch.val, memK23ChCount σ_bad E.numChannels E.numTokens s.val d.val c') =
      (∑ c' ∈ Finset.range ch.val, memK23ChCount σ_good E.numChannels E.numTokens s.val d.val c') := by
    refine Finset.sum_congr rfl fun c' hc' => ?_
    have hc'Lt : c' < ch.val := Finset.mem_range.mp hc'
    unfold memK23ChCount memK23RangeCount
    refine Finset.sum_congr rfl fun t' ht' => ?_
    have ht'Mem := Finset.mem_Ico.mp ht'
    have hneT : t' ≠ t.val := by
      intro hEq; subst hEq
      have hStartEq : k23TokenStart E.numChannels E.numTokens c' = E.tokenStart ⟨c', lt_trans hc'Lt ch.isLt⟩ := rfl
      have hEndEq : k23TokenEnd E.numChannels E.numTokens c' = E.tokenEnd ⟨c', lt_trans hc'Lt ch.isLt⟩ := rfl
      rw [hStartEq, hEndEq] at ht'Mem
      have hUniq := E.token_channel_unique t ⟨c', lt_trans hc'Lt ch.isLt⟩ ht'Mem.1 ht'Mem.2
      have hValEq : c' = ch.val := congrArg Fin.val hUniq
      omega
    have hCell : σ_bad.cell (isTokenInRankAddr s.val t' d.val) = σ_good.cell (isTokenInRankAddr s.val t' d.val) := by
      dsimp only [σ_bad]
      exact Function.update_of_ne (fun heq => hneT (by simp [isTokenInRankAddr] at heq; exact heq)) _ _
    rw [hCell]
  rw [hPrevEq] at hSumEq
  have hChEq : memK23ChCount σ_bad E.numChannels E.numTokens s.val d.val ch.val =
      memK23ChCount σ_good E.numChannels E.numTokens s.val d.val ch.val := by omega
  -- On channel `ch`, `t.val ∈ Ico (start ch) (end ch)` is the ONLY changed term!
  have hTIn : t.val ∈ Finset.Ico (k23TokenStart E.numChannels E.numTokens ch.val)
      (k23TokenEnd E.numChannels E.numTokens ch.val) := by
    have hB := E.token_mem_own_channel t
    exact Finset.mem_Ico.mpr hB
  unfold memK23ChCount memK23RangeCount at hChEq
  rw [← Finset.add_sum_erase _ _ hTIn, ← Finset.add_sum_erase _ _ hTIn] at hChEq
  have hRestEq :
      (∑ x ∈ (Finset.Ico (k23TokenStart E.numChannels E.numTokens ch.val)
        (k23TokenEnd E.numChannels E.numTokens ch.val)).erase t.val,
        if readBoolCell (σ_bad.cell (isTokenInRankAddr s.val x d.val)) then 1 else 0) =
      (∑ x ∈ (Finset.Ico (k23TokenStart E.numChannels E.numTokens ch.val)
        (k23TokenEnd E.numChannels E.numTokens ch.val)).erase t.val,
        if readBoolCell (σ_good.cell (isTokenInRankAddr s.val x d.val)) then 1 else 0) := by
    refine Finset.sum_congr rfl fun x hx => ?_
    have hneT : x ≠ t.val := (Finset.mem_erase.mp hx).1
    have hCell : σ_bad.cell (isTokenInRankAddr s.val x d.val) = σ_good.cell (isTokenInRankAddr s.val x d.val) := by
      dsimp only [σ_bad]
      exact Function.update_of_ne (fun heq => hneT (by simp [isTokenInRankAddr] at heq; exact heq)) _ _
    rw [hCell]
  rw [hRestEq] at hChEq
  have hFlip : (if readBoolCell (σ_bad.cell (isTokenInRankAddr s.val t.val d.val)) then 1 else 0) =
      (if readBoolCell (σ_good.cell (isTokenInRankAddr s.val t.val d.val)) then 1 else 0) := by omega
  have hGoodCell := hTok s t d
  dsimp only [σ_bad] at hFlip
  simp only [Function.update_self, hGoodCell, readBoolCell,
    MemCell.readAs_of_same, Option.getD_some] at hFlip
  cases hTR : E.toDispatchParams.tokenToRank s t d <;> simp [hTR] at hFlip

/-- UNSIGNED. **Negative Control 4 (corrupted K22 `num_tokens_per_rank` cell):** replacing a SINGLE
K22 `num_tokens_per_rank[s, d]` cell with `v ≠ E.toDispatchParams.routeLen s d` causes EVERY
complete run of `memRoutedExtK23Launch` to produce the wrong `rank_prefix_matrix[s, d]` and fail
`AfterNotifyExtDispatchWithChPrefix` directly through S4 loads (and a complete run exists). -/
theorem neg_memRoutedExtK23_corruptedNumTokensPerRank_fails_post (E : ExtendedDispatchParams)
    (σ_good : DistState)
    (hNum : ∀ (s d : Fin E.numRanks),
      σ_good.cell (numTokensPerRankAddr s.val d.val) = .of .nat (E.toDispatchParams.routeLen s d))
    (s d : Fin E.numRanks) (v : Nat) (hv : v ≠ E.toDispatchParams.routeLen s d) :
    let σ_bad : DistState :=
      { σ_good with
        cell := Function.update σ_good.cell (numTokensPerRankAddr s.val d.val) (.of .nat v) }
    Completes (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens) σ_bad ∧
    ∀ sched f23,
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial σ_bad) sched f23 →
      Complete f23 →
      ¬ AfterNotifyExtDispatchWithChPrefix E f23.mem := by
  intro σ_bad
  refine ⟨memRoutedExtK23_completes E.numRanks E.numChannels E.numTokens σ_bad, ?_⟩
  intro sched f23 run comp hAfter
  obtain ⟨-, -, hRank, -, -⟩ :=
    (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens σ_bad).2 sched f23 run comp
  have hActual := hRank s d
  have hExpect := hAfter.base.ringInit.rankPrefix s d
  rw [hActual] at hExpect
  have hSumEq : memK23RankPrefixSum σ_bad s.val d.val = E.toDispatchParams.endOffset s d := by
    have := congrArg (fun c => (c.readAs .nat).getD 0) hExpect
    simpa [extK25Schema, MemCell.readAs_of_same] using this
  rw [← memK23RankPrefixSum_eq_endOffset E σ_good hNum s d] at hSumEq
  unfold memK23RankPrefixSum at hSumEq
  rw [Finset.sum_range_succ, Finset.sum_range_succ] at hSumEq
  have hPrevEq :
      (∑ s' ∈ Finset.range s.val, ((σ_bad.cell (numTokensPerRankAddr s' d.val)).readAs .nat).getD 0) =
      (∑ s' ∈ Finset.range s.val, ((σ_good.cell (numTokensPerRankAddr s' d.val)).readAs .nat).getD 0) := by
    refine Finset.sum_congr rfl fun s' hs' => ?_
    have hlt : s' < s.val := Finset.mem_range.mp hs'
    have hCell : σ_bad.cell (numTokensPerRankAddr s' d.val) = σ_good.cell (numTokensPerRankAddr s' d.val) := by
      dsimp only [σ_bad]
      exact Function.update_of_ne (fun heq => by
        have hEqS : s' = s.val := by simpa [numTokensPerRankAddr] using heq
        omega) _ _
    rw [hCell]
  rw [hPrevEq] at hSumEq
  have hGoodCell := hNum s d
  dsimp only [σ_bad] at hSumEq
  simp only [Function.update_self, hGoodCell, MemCell.readAs_of_same,
    Option.getD_some] at hSumEq
  exact hv (by omega)

end MemRoutedK23

/-! ## 2. Memory-Routed K25 (`dispatch_main`, `DD:313–316, 348/352`) & K26 (`cached_dispatch_main`, `DD:583–586, 617/621`)

Each channel sender warp group `extSenderGroup c s d` emits genuine S4 `.plain` loads of:
- `channel_prefix_matrix[d, c - 1]` (for `c > 0`; `0` when `c = 0`, matching `DD:313, 583`),
- `channel_prefix_matrix[d, c]` (matching `DD:314, 584`), and
- `is_token_in_rank[t, d]` for each token `t` in channel `c`'s slice (matching `DD:348/352, 617/621`),
and genuinely consumes the loaded values to publish `channel_start_offset`/`channel_end_offset`,
write `send_head[t, d]`, select routed tokens, write slot payloads, and advance `channel_tail_idx`.
The sender transitions take ZERO precomputed channel offsets or routing lists. -/

section MemRoutedK25K26

open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
  (extSenderEnterChunk chSlotXAddr chSlotSrcIdxAddr chSlotTopkIdxAddr chSlotTopkWeightAddr)

/-- Extended ring schema enriched with per-token payload accessor `tokItemVal` and routing
predicate `tokenToRank` (used ONLY to state the initial-state precondition `MemExtRingInit` and
correctness specification — NEVER read by `memExtSenderNext`!). -/
structure MemExtRingSchema extends ExtRingSchema where
  tokenToRank : Fin numRanks → Fin numTokens → Fin numRanks → Bool
  tokItemVal : Fin numRanks → Fin numTokens → Fin numRanks → Fin numFields → MemCell
  chStart_zero : ∀ s d, chStartVal ⟨0, hChannels⟩ s d = 0
  chStart_succ : ∀ (c : Fin numChannels) (_ : 0 < c.val) (s d : Fin numRanks),
    chStartVal c s d = toExtRingSchema.chEndVal ⟨c.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) c.isLt⟩ s d
  chRouteLen_eq_filter : ∀ c s d,
    chRouteLen c s d = ((chSliceTokens c).filter (fun t => tokenToRank s t d)).length
  sendHeadVal_eq : ∀ c s d (idx : Nat) (hIdx : idx < (chSliceTokens c).length),
    let tok := (chSliceTokens c)[idx]'hIdx
    let pre := ((chSliceTokens c).take idx).filter (fun t => tokenToRank s t d)
    sendHeadVal c s tok d = if tokenToRank s tok d then Int.ofNat pre.length else -1
  itemVal_eq : ∀ c s d k (hk : k < chRouteLen c s d) (fld : Fin numFields),
    let filtered := (chSliceTokens c).filter (fun t => tokenToRank s t d)
    itemVal c s d k fld = tokItemVal s (filtered[k]'(by rw [← chRouteLen_eq_filter]; exact hk)) d fld
  slotAddr_ne_chPrefix : ∀ c s d slot fld s' d' c',
    slotAddr c s d slot fld ≠ chPrefixAddr s' d' c'
  slotAddr_ne_isTok : ∀ c s d slot fld s' t' d',
    slotAddr c s d slot fld ≠ isTokenInRankAddr s' t' d'
  outAddr_ne_chPrefix : ∀ d row fld s' d' c',
    outAddr d row fld ≠ chPrefixAddr s' d' c'
  outAddr_ne_isTok : ∀ d row fld s' t' d',
    outAddr d row fld ≠ isTokenInRankAddr s' t' d'

/-- Program counter for the memory-routed extended multi-channel ring engine. Senders hold ONLY
values dynamically loaded from `channel_prefix_matrix` and `is_token_in_rank`. -/
inductive MemExtPC (numTokens : Nat) where
  | sLdChStart
  | sStStartOff (chStart : Nat)
  | sLdChEnd (chStart : Nat)
  | sStEndOff (chStart chEnd : Nat)
  | sScanTok (idx : Nat) (routed : List (Fin numTokens))
  | sSendHead (idx : Nat) (routed : List (Fin numTokens)) (shVal : Int)
  | sWaitHead (routed : List (Fin numTokens)) (b : Nat)
  | sWriteField (routed : List (Fin numTokens)) (b k f : Nat)
  | sTail (routed : List (Fin numTokens)) (b : Nat)
  | rExt (rpc : ExtPC)
  | done

private def mSysRlx : Mode := .atomic .sys .relaxed
private def mSysRel : Mode := .atomic .sys .release
private def mSysAcq : Mode := .atomic .sys .acquire

private def mStNat (a : Agent) (p : Addr) (m : Mode) (n : Nat) : Emission :=
  ⟨a, .access .store p m, .store (.of .nat n)⟩

private def mStInt (a : Agent) (p : Addr) (m : Mode) (z : Int) : Emission :=
  ⟨a, .access .store p m, .store (.of .int z)⟩

private def mStCell (a : Agent) (p : Addr) (m : Mode) (v : MemCell) : Emission :=
  ⟨a, .access .store p m, .store v⟩

private def mLdCell (a : Agent) (p : Addr) (m : Mode) : Emission :=
  ⟨a, .access .load p m, .noValue⟩

private def mWaitGe (a : Agent) (p : Addr) (n : Nat) : Emission :=
  ⟨a, .wait (.word p) .ge n mSysAcq, .noValue⟩

/-- Sender chunk entry helper using dynamically accumulated `routed` list. -/
def memExtSenderEnterChunk (S : MemExtRingSchema) (v : ExtVariant)
    (routed : List (Fin S.numTokens)) (b : Nat) : MemExtPC S.numTokens :=
  if b * S.chunk < routed.length then
    if v.roomWait && decide (S.ringCap < (b + 1) * S.chunk) then
      .sWaitHead routed b
    else if 0 < S.numFields then
      .sWriteField routed b (b * S.chunk) 0
    else
      .sTail routed b
  else
    .done

/-- Memory-routed sender transitions: loads `channel_prefix_matrix` (`DD:313–314, 583–584`) and
`is_token_in_rank` (`DD:348/352, 617/621`) via S4 `.plain` loads and uses the loaded values for every
offset publication, `send_head` store, token selection, payload write, and tail release. -/
def memExtSenderNext (S : MemExtRingSchema) (v : ExtVariant) (c : Fin S.numChannels)
    (s d : Fin S.numRanks) (a : Agent) : MemExtPC S.numTokens → Next (MemExtPC S.numTokens)
  | .sLdChStart =>
    .emitGroup (mLdCell a (chPrefixAddr s.val d.val (c.val - 1)) .plain) []
      (fun vs => .sStStartOff (readNatLoad vs))
  | .sStStartOff chStart =>
    .emitGroup (mStNat a (chStartOff c.val s.val d.val) mSysRlx (encodeOffset chStart)) []
      (fun _ => .sLdChEnd chStart)
  | .sLdChEnd chStart =>
    .emitGroup (mLdCell a (chPrefixAddr s.val d.val c.val) .plain) []
      (fun vs => .sStEndOff chStart (readNatLoad vs))
  | .sStEndOff _chStart chEnd =>
    .emitGroup (mStNat a (chEndOff c.val s.val d.val) mSysRlx (encodeOffset chEnd)) []
      (fun _ =>
        if 0 < (S.chSliceTokens c).length then .sScanTok 0 []
        else memExtSenderEnterChunk S v [] 0)
  | .sScanTok idx routed =>
    if hIdx : idx < (S.chSliceTokens c).length then
      let tok := (S.chSliceTokens c)[idx]'hIdx
      .emitGroup (mLdCell a (isTokenInRankAddr s.val tok.val d.val) .plain) []
        (fun vs =>
          if readBoolLoad vs then
            .sSendHead idx (routed ++ [tok]) (Int.ofNat routed.length)
          else
            .sSendHead idx routed (-1))
    else .finish
  | .sSendHead idx routed shVal =>
    if hIdx : idx < (S.chSliceTokens c).length then
      let tok := (S.chSliceTokens c)[idx]'hIdx
      .emitGroup (mStInt a (chSendHeadAddr s.val tok.val d.val) .plain shVal) []
        (fun _ =>
          if idx + 1 < (S.chSliceTokens c).length then .sScanTok (idx + 1) routed
          else memExtSenderEnterChunk S v routed 0)
    else .finish
  | .sWaitHead routed b =>
    .emitGroup (mWaitGe a (chHeadAddr c.val s.val d.val) ((b + 1) * S.chunk - S.ringCap)) []
      (fun _ =>
        if 0 < S.numFields then .sWriteField routed b (b * S.chunk) 0
        else .sTail routed b)
  | .sWriteField routed b k f =>
    if hf : f < S.numFields then
      if hk : k < routed.length then
        .emitGroup
          (mStCell a (S.slotAddr c.val s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain
            (S.tokItemVal s (routed[k]'hk) d ⟨f, hf⟩)) []
          (fun _ =>
            if f + 1 < S.numFields then .sWriteField routed b k (f + 1)
            else if k + 1 < S.toExtRingSchema.chunkEnd routed.length b then
              .sWriteField routed b (k + 1) 0
            else .sTail routed b)
      else .finish
    else .finish
  | .sTail routed b =>
    if v.tailLeader then
      .emitGroup (mStNat a (chTailAddr c.val s.val d.val) mSysRel (S.toExtRingSchema.chunkEnd routed.length b)) []
        (fun _ => memExtSenderEnterChunk S v routed (b + 1))
    else .finish
  | _ => .finish

/-- Map an `ExtPC` receiver transition into `MemExtPC`. -/
def mapNextExt {n : Nat} : Next ExtPC → Next (MemExtPC n)
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => .rExt (k vs))

def memExtRingProgram (S : MemExtRingSchema) (v : ExtVariant) (a : Agent) :
    AgentProgram (MemExtPC S.numTokens) where
  segment _ := idleSegment a
  next pc _ :=
    match a with
    | .group ⟨r, [bx]⟩ g =>
      let ch := bx / 2
      if hCh : ch < S.numChannels then
        if bx % 2 = 0 then
          if hr : r < S.numRanks then
            if hg : g < S.numRanks then memExtSenderNext S v ⟨ch, hCh⟩ ⟨r, hr⟩ ⟨g, hg⟩ a pc else .finish
          else .finish
        else
          if hr : r < S.numRanks then
            if hg : g < S.numRanks then
              match pc with
              | .rExt rpc => mapNextExt (extRecvNext S.toExtRingSchema v ⟨ch, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ a rpc)
              | _ => .finish
            else .finish
          else .finish
      else .finish
    | _ => .finish

/-- Memory-routed extended multi-channel chunked S4 launch: `2 * numChannels * numRanks^2`
concurrent warp-group agents with real S4 `.plain` loads of `channel_prefix_matrix` and
`is_token_in_rank`. -/
def memExtRingLaunch (S : MemExtRingSchema) (v : ExtVariant) : Launch (MemExtPC S.numTokens) where
  program := memExtRingProgram S v
  start a :=
    match a with
    | .group ⟨r, [bx]⟩ g =>
      let ch := bx / 2
      if ch < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks then
        if bx % 2 = 0 then some (if 0 < ch then .sLdChStart else .sStStartOff 0)
        else some (.rExt (if 0 < g then .rLdRankPrefix else if v.offsetWait then .rWaitStart 0 else .rLdStart 0))
      else none
    | _ => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-- Initial-state precondition for `memExtRingLaunch S repairedExtVariant`:
extends `ExtRingInit` with K23's `channel_prefix_matrix` and K22's `is_token_in_rank`. -/
structure MemExtRingInit (S : MemExtRingSchema) (σ : DistState) : Prop where
  ringInit : ExtRingInit S.toExtRingSchema σ
  chPrefix : ∀ (c : Fin S.numChannels) (s d : Fin S.numRanks),
    σ.cell (chPrefixAddr s.val d.val c.val) = .of .nat (S.toExtRingSchema.chEndVal c s d)
  isTok : ∀ (s : Fin S.numRanks) (t : Fin S.numTokens) (d : Fin S.numRanks),
    σ.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (S.tokenToRank s t d)

/-- `SingletonLaunch` witness for `memExtRingLaunch S v`. -/
private theorem memExtRing_singleton (S : MemExtRingSchema) (v : ExtVariant) :
    SingletonLaunch (memExtRingLaunch S v) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc σ h t k heq := by
    dsimp [memExtRingLaunch, memExtRingProgram] at heq
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp at heq
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp at heq
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at heq
        | nil =>
          dsimp only at heq
          split_ifs at heq
          · cases pc <;> simp only [memExtSenderNext] at heq
            all_goals first
              | (cases heq; try exact ⟨by simp [mLdCell, mStNat, mWaitGe], rfl, fun _ h => by simp [mLdCell, mStNat, mWaitGe] at h⟩)
              | (split_ifs at heq <;> cases heq; all_goals exact ⟨by simp [mLdCell, mStNat, mStInt, mStCell], rfl, fun _ h => by simp [mLdCell, mStNat, mStInt, mStCell] at h⟩)
          · cases pc with
            | rExt rpc =>
              cases rpc <;> simp only [extRecvNext, mapNextExt] at heq
              all_goals first
                | (cases heq; try exact ⟨rfl, rfl, fun _ h => by cases h⟩)
                | (split_ifs at heq <;> cases heq; all_goals exact ⟨rfl, rfl, fun _ h => by cases h⟩)
            | _ => cases heq
  grid a ct hstart hcta := by
    dsimp [memExtRingLaunch] at hstart ⊢
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp at hstart
    | group ct' g =>
      rcases ct' with ⟨r, pid⟩
      cases pid with
      | nil => simp at hstart
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at hstart
        | nil => simp [Agent.cta?] at hcta; subst hcta; rfl
  cells_eq := rfl

/-- UNSIGNED. `SoundLaunch` for `memExtRingLaunch S v` (all schemas and variants). -/
theorem memExtRingLaunch_soundLaunch (S : MemExtRingSchema) (v : ExtVariant) :
    SoundLaunch (memExtRingLaunch S v) := by
  have sl := memExtRing_singleton S v
  apply sl.soundLaunch_of_rosters
  intro σ₀ sched f run pre x post htr c hbar
  refine ⟨fun b hb hbc => False.elim ?_, fun _ _ _ _ _ hrost => by cases hrost⟩
  have hx_mem : x ∈ f.trace := by rw [htr]; simp
  obtain ⟨idx, -, hidx⟩ := exists_history_idx_of_trace_mem hx_mem
  obtain ⟨o, ho, heo⟩ := Option.bind_eq_some_iff.mp hidx
  have hNoBar : ∀ o' ∈ f.history, ∀ a' e', o'.event? = some (a', e') →
      (∀ b, e'.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c' cmp n m, e' = .wait c' cmp n m → ¬ c'.IsBarrier) := by
    refine Run.induction_snoc (fun s => ∀ o' ∈ s.history, ∀ a' e', o'.event? = some (a', e') →
        (∀ b, e'.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ c' cmp n m, e' = .wait c' cmp n m → ¬ c'.IsBarrier))
      (fun o' ho' => by simp [Launch.initial] at ho')
      ?_ run
    intro _ s _ _ prev ih st o' ho' a' e' he'
    cases st with
    | segment _ _ _ _ _ =>
      simp only [List.mem_append, List.mem_singleton] at ho'
      rcases ho' with ho' | rfl
      · exact ih o' ho' a' e' he'
      · simp [Occurrence.event?] at he'
    | @fire a h t k _ _ atPC _ hevs =>
      obtain ⟨hAct, rfl, -⟩ := (sl.run_invariants prev).2.2.2 a h t k atPC
      cases hevs with
      | @cons _ _ _ _ _ _ _ _ _ _ _ hfire hrest =>
        cases hrest
        simp only [List.mem_append, List.mem_singleton] at ho'
        rcases ho' with ho' | rfl
        · exact ih o' ho' a' e' he'
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he'
          rcases he' with ⟨-, rfl⟩
          -- Check that every emitted event of `memExtRingLaunch` has only `.word` counters (never barrier)
          have hIsWaitOrAccess : ∃ pc, ((memExtRingLaunch S v).program a).next pc s.mem = .emitGroup h [] k := by
            revert atPC
            refine Run.induction_snoc (fun s => ∀ a h k, s.pc a = some (.waiting h [] k) →
                ∃ pc, ((memExtRingLaunch S v).program a).next pc s.mem = .emitGroup h [] k)
              (fun a h k hat => by simp [Launch.initial] at hat)
              ?_ prev a h k
            intro _ s0 _ _ prev0 ih0 st0 a0 h0 k0 hat0
            cases st0 with
            | @segment a1 pc1 seg1 mem1 atPC1 hcode _ _ hsucc =>
              rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
              dsimp only at hat0
              by_cases hEq : a0 = a1
              · subst hEq; simp only [Function.update_self] at hat0
                cases hnx1 : ((memExtRingLaunch S v).program a0).next pc1 s0.mem with
                | finish => simp [hnx1, Next.cursor] at hat0
                | emitGroup h1 t1 k1 =>
                  simp [hnx1, Next.cursor] at hat0; rcases hat0 with ⟨rfl, rfl, rfl⟩
                  exact ⟨pc1, hnx1⟩
              · rw [Function.update_of_ne hEq] at hat0
                obtain ⟨pc0, hnx0⟩ := ih0 a0 h0 k0 hat0
                exact ⟨pc0, hnx0⟩
            | @fire a1 h1 t1 k1 _ _ atPC1 _ hevs1 =>
              obtain ⟨-, rfl, -⟩ := (sl.run_invariants prev0).2.2.2 a1 h1 t1 k1 atPC1
              cases hevs1 with
              | @cons _ _ mem1 _ _ _ _ _ _ _ _ _ hrest1 =>
                cases hrest1
                dsimp only at hat0
                by_cases hEq : a0 = a1
                · subst hEq; simp at hat0
                · rw [Function.update_of_ne hEq] at hat0
                  obtain ⟨pc0, hnx0⟩ := ih0 a0 h0 k0 hat0
                  exact ⟨pc0, by rwa [sl.next_indep a0 pc0 s0.mem mem1] at hnx0⟩
            | deliver hout _ _ _ _ _ _ => rw [(sl.run_invariants prev0).1] at hout; simp at hout
          obtain ⟨pc, hnx⟩ := hIsWaitOrAccess
          dsimp [memExtRingLaunch, memExtRingProgram] at hnx
          cases a with
          | rank _ | cta _ | thread _ _ _ => simp at hnx
          | group ct g =>
            rcases ct with ⟨r, pid⟩
            cases pid with
            | nil => simp at hnx
            | cons bx xs =>
              cases xs with
              | cons _ _ => simp at hnx
              | nil =>
                dsimp only at hnx
                split_ifs at hnx
                · cases pc <;> simp only [memExtSenderNext] at hnx
                  all_goals first
                    | (cases hnx; try exact ⟨fun b hb => (by simp [mLdCell, mStNat, mWaitGe, Event.bump?] at hb),
                        fun c' _ _ _ hw => (by simp [mLdCell, mStNat, mWaitGe] at hw; try (rcases hw with ⟨rfl, -, -, -⟩; simp [Counter.IsBarrier]))⟩)
                    | (split_ifs at hnx <;> cases hnx; all_goals exact ⟨fun b hb => (by simp [mLdCell, mStNat, mStInt, mStCell, Event.bump?] at hb),
                        fun c' _ _ _ hw => (by simp [mLdCell, mStNat, mStInt, mStCell] at hw)⟩)
                · cases pc with
                  | rExt rpc =>
                    cases rpc <;> simp only [extRecvNext, mapNextExt] at hnx
                    all_goals first
                      | (cases hnx; try exact ⟨fun b hb => (by cases hb), fun c' _ _ _ hw => (by cases hw; try simp [Counter.IsBarrier])⟩)
                      | (split_ifs at hnx <;> cases hnx; all_goals exact ⟨fun b hb => (by cases hb), fun c' _ _ _ hw => (by cases hw; try simp [Counter.IsBarrier])⟩)
                  | _ => cases hnx
    | deliver hout _ _ _ _ _ _ => rw [(sl.run_invariants prev).1] at hout; simp at hout
  have hnb := hNoBar o (List.mem_of_getElem? ho) x.1 x.2 heo
  exact hnb.1 b hb (by rwa [hbc])

/-! ### Stuttering Simulation: `memExtRingLaunch` → `extRingLaunch` -/

/-- Erase memory-routed sender state back to `ExtPC`. -/
def eraseMemExtPC {n : Nat} : MemExtPC n → ExtPC
  | .sLdChStart => .sStartOff
  | .sStStartOff _ => .sStartOff
  | .sLdChEnd _ => .sEndOff
  | .sStEndOff _ _ => .sEndOff
  | .sScanTok idx _ => .sSendHead idx
  | .sSendHead idx _ _ => .sSendHead idx
  | .sWaitHead _ b => .sWaitHead b
  | .sWriteField _ b k f => .sWriteField b k f
  | .sTail _ b => .sTail b
  | .rExt rpc => rpc
  | .done => .done

/-- Stuttering PC predicate: the three extra `.plain` load states (`channel_prefix_matrix` and
`is_token_in_rank`). -/
def isStutterMemExtPC {n : Nat} : MemExtPC n → Bool
  | .sLdChStart | .sLdChEnd _ | .sScanTok _ _ => Bool.true
  | _ => Bool.false

/-- Exact invariant on sender `MemExtPC` carried values under `MemExtRingInit`. -/
def MemExtSenderPCOk (S : MemExtRingSchema) (c : Fin S.numChannels) (s d : Fin S.numRanks) :
    MemExtPC S.numTokens → Prop
  | .sLdChStart => 0 < c.val
  | .sStStartOff chStart => chStart = S.chStartVal c s d
  | .sLdChEnd chStart => chStart = S.chStartVal c s d
  | .sStEndOff chStart chEnd => chStart = S.chStartVal c s d ∧ chEnd = S.toExtRingSchema.chEndVal c s d
  | .sScanTok idx routed =>
    idx < (S.chSliceTokens c).length ∧
    routed = ((S.chSliceTokens c).take idx).filter (fun t => S.tokenToRank s t d)
  | .sSendHead idx routed shVal =>
    ∃ hIdx : idx < (S.chSliceTokens c).length,
      routed = ((S.chSliceTokens c).take (idx + 1)).filter (fun t => S.tokenToRank s t d) ∧
      shVal = S.sendHeadVal c s ((S.chSliceTokens c)[idx]'hIdx) d
  | .sWaitHead routed b =>
    routed = (S.chSliceTokens c).filter (fun t => S.tokenToRank s t d) ∧ b * S.chunk < routed.length
  | .sWriteField routed _b k _f =>
    routed = (S.chSliceTokens c).filter (fun t => S.tokenToRank s t d) ∧ k < routed.length
  | .sTail routed _b =>
    routed = (S.chSliceTokens c).filter (fun t => S.tokenToRank s t d)
  | .rExt _ => False
  | .done => True

/-- Predicate identifying stuttering occurrences in `memExtRingLaunch`'s history: either an idle
segment or a `.plain` load of the read-only `channel_prefix_matrix` / `is_token_in_rank` tables. -/
def IsMemExtStutterOcc (x : Occurrence) : Prop :=
  (∃ a, x = .segment a ∅ ∅) ∨
  (∃ a p, x = .issued a ⟨a, .access .load p .plain, .noValue⟩ ∧
    (p.region.name = "channel_prefix_matrix" ∨ p.region.name = "is_token_in_rank"))

/-- A stuttering occurrence never writes any address and never bumps any counter, so it trivially
satisfies `Occurrence.extendsRelease` and `Occurrence.onlyAddsTo`. -/
private theorem isMemExtStutterOcc_extendsRelease {x : Occurrence} (hx : IsMemExtStutterOcc x)
    (c : Counter) : x.extendsRelease c := by
  rcases hx with ⟨a, rfl⟩ | ⟨a, p, rfl, -⟩
  · cases c with
    | word q =>
      intro k m hacc _
      cases k <;> cases m <;> simp [Occurrence.access] at hacc
    | _ => simp [Occurrence.extendsRelease, Occurrence.event?]
  · cases c with
    | word q =>
      intro k m hacc hwr
      simp [Occurrence.access, Event.accesses] at hacc
      rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
    | _ => simp [Occurrence.extendsRelease, Occurrence.event?, Event.bump?]

private theorem isMemExtStutterOcc_onlyAddsTo {x : Occurrence} (hx : IsMemExtStutterOcc x)
    (c : Counter) : x.onlyAddsTo c := by
  rcases hx with ⟨a, rfl⟩ | ⟨a, p, rfl, -⟩
  · simp [Occurrence.onlyAddsTo]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, AccessKind.writes]

private theorem isMemExtStutterOcc_no_write {x : Occurrence} (hx : IsMemExtStutterOcc x)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) :
    k.writes = Bool.false ∧ (p.region.name = "channel_prefix_matrix" ∨ p.region.name = "is_token_in_rank") := by
  rcases hx with ⟨a, rfl⟩ | ⟨a, q, rfl, hreg⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, Event.accesses] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact ⟨rfl, hreg⟩

/-- Shared helper: no address is `InFlight` when the trace has no `.initiate` event. -/
private theorem not_inFlight_of_no_initiate {tr : Trace}
    (hNo : ∀ a t, (a, Event.initiate t) ∉ tr) (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, -⟩
  have hzero : tr.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx hEq
    rcases x with ⟨a, e⟩
    have he : e = .initiate t := by simpa using hEq
    subst he
    exact hNo a t hx
  simp [Transfer.pending, hzero] at hpos

/-- Shared helper: transport a single `Fire` step across two launches sharing `cells` and equal
`mem`/`pending`, whenever waits/bumps only touch `.word` counters and there are no `.initiate`s. -/
private theorem fire_transport {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂}
    (hCells : l₁.cells = l₂.cells) {m₁ m₂ : Machine}
    (hMem : m₁.mem = m₂.mem) (hPend : m₁.pending = m₂.pending)
    {e : Emission} {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (hNoIni : ∀ tr, e.event ≠ .initiate tr)
    (hWaitW : ∀ c cmp n m, e.event = .wait c cmp n m → ∃ q, c = .word q)
    (hBumpW : ∀ b, e.event = .bump b → ∃ q, b.counter = .word q)
    (hF : Fire l₁ m₁ e mem' pend' v) : Fire l₂ m₂ e mem' pend' v := by
  cases hF with
  | load a' p' m' => rw [hMem, hPend]; exact Fire.load a' p' m'
  | store a' p' m' val' => rw [hCells, hMem, hPend]; exact Fire.store a' p' m' val'
  | update a' p' m' fn' => rw [hCells, hMem, hPend]; exact Fire.update a' p' m' fn'
  | fence a' m' => rw [hMem, hPend]; exact Fire.fence a' m'
  | wait a' c' cmp' n' m' old' hread' henab' =>
    obtain ⟨q, rfl⟩ := hWaitW c' cmp' n' m' rfl
    have hread2 : m₂.count? l₂.initialCount (.word q) = some old' := by
      simpa [Machine.count?, hMem] using hread'
    rw [hMem, hPend]; exact Fire.wait a' (.word q) cmp' n' m' old' hread2 henab'
  | bump a' b' old' hread' =>
    obtain ⟨q, hq⟩ := hBumpW b' rfl
    have hread2 : b'.op = .add → m₂.count? l₂.initialCount b'.counter = some old' := by
      intro hop; rw [hq]; simpa [Machine.count?, hMem, hq] using hread' hop
    rw [hCells, hMem, hPend]; exact Fire.bump a' b' old' hread2
  | discardAdd a' p' n' m' old' hread' =>
    have hread2 : m₂.count? l₂.initialCount (.word p') = some old' := by
      simpa [Machine.count?, hMem] using hread'
    rw [hCells, hMem, hPend]; exact Fire.discardAdd a' p' n' m' old' hread2
  | initiate => exact absurd rfl (hNoIni _)

/-- Shared emission characterization for `extRingLaunch S.toExtRingSchema v`: every emitted group is
a singleton non-initiate event whose waits/bumps only touch `.word` counters and whose writes stay on
global cells outside `channel_prefix_matrix` and `is_token_in_rank`. -/
private theorem extRingProgram_emit_props (S : MemExtRingSchema) (v : ExtVariant)
    (a : Agent) (pc : ExtPC) (σ : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (hnx : ((extRingLaunch S.toExtRingSchema v).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧
    (∀ tr, h.event ≠ .initiate tr) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ∃ q, c = .word q) ∧
    (∀ b, h.event.bump? = some b → False) ∧
    (∀ ak p m, (ak, p, m) ∈ h.event.accesses → ak.writes = Bool.true →
      p.region.name ≠ "channel_prefix_matrix" ∧ p.region.name ≠ "is_token_in_rank" ∧
      ∃ r, p.space = .global r) := by
  dsimp [extRingLaunch, extRingProgram] at hnx
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at hnx
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at hnx
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at hnx
      | nil =>
        dsimp only at hnx
        by_cases hCh : bx / 2 < S.toExtRingSchema.numChannels
        · rw [dif_pos hCh] at hnx
          by_cases hEv : bx % 2 = 0
          · rw [if_pos hEv] at hnx
            by_cases hr : r < S.toExtRingSchema.numRanks
            · rw [dif_pos hr] at hnx
              by_cases hg : g < S.toExtRingSchema.numRanks
              · rw [dif_pos hg] at hnx
                cases pc with
                | sWriteField _ k0 f0 =>
                  simp only [extSenderNext] at hnx
                  by_cases hf : f0 < S.toExtRingSchema.numFields
                  · rw [dif_pos hf] at hnx
                    cases hnx
                    refine ⟨rfl, fun _ h' => (by cases h'), fun _ _ _ _ hw => (by cases hw),
                      fun _ hb => (by cases hb), fun ak p m hacc hwr => ?_⟩
                    cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      exact ⟨fun hEq => by
                          have hSp := S.slotAddr_space (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩
                          cases hP : S.slotAddr (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ with
                          | mk sp reg off =>
                            rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                            exact S.slotAddr_ne_chPrefix (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ g
                              (Nat.unpair off).1 (Nat.unpair off).2 (by
                                rw [hP, chPrefixAddr]; congr 1
                                · cases reg; dsimp only at hEq; subst hEq; rfl
                                · exact (Nat.pair_unpair off).symm),
                        fun hEq => by
                          have hSp := S.slotAddr_space (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩
                          cases hP : S.slotAddr (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ with
                          | mk sp reg off =>
                            rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                            exact S.slotAddr_ne_isTok (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ g
                              (Nat.unpair off).1 (Nat.unpair off).2 (by
                                rw [hP, isTokenInRankAddr]; congr 1
                                · cases reg; dsimp only at hEq; subst hEq; rfl
                                · exact (Nat.pair_unpair off).symm),
                        ⟨g, S.slotAddr_space _ _ _ _ _⟩⟩
                  · rw [dif_neg hf] at hnx; cases hnx
                | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sTail _ | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _ | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _ | rStHead _ _ _ | done =>
                  simp only [extSenderNext] at hnx
                  first | cases hnx | (split_ifs at hnx <;> cases hnx)
                  all_goals refine ⟨rfl, fun _ h' => (by cases h'),
                    fun _ _ _ _ hw => (by cases hw; try exact ⟨_, rfl⟩),
                    fun _ hb => (by cases hb),
                    fun ak p m hacc hwr => ?_⟩
                  all_goals cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      first
                        | (simp [AccessKind.writes] at hwr; done)
                        | simp [chStartOff, chEndOff, chSendHeadAddr, chTailAddr]
              · rw [dif_neg hg] at hnx; cases hnx
            · rw [dif_neg hr] at hnx; cases hnx
          · rw [if_neg hEv] at hnx
            by_cases hr : r < S.toExtRingSchema.numRanks
            · rw [dif_pos hr] at hnx
              by_cases hg : g < S.toExtRingSchema.numRanks
              · rw [dif_pos hg] at hnx
                cases pc with
                | rStOut baseOff _ _ k0 f0 _ =>
                  simp only [extRecvNext] at hnx
                  by_cases hf : f0 < S.toExtRingSchema.numFields
                  · rw [dif_pos hf] at hnx
                    cases hnx
                    refine ⟨rfl, fun _ h' => (by cases h'), fun _ _ _ _ hw => (by cases hw),
                      fun _ hb => (by cases hb), fun ak p m hacc hwr => ?_⟩
                    cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      exact ⟨fun hEq => by
                          have hSp := S.outAddr_space r (baseOff + k0) ⟨f0, hf⟩
                          cases hP : S.outAddr r (baseOff + k0) ⟨f0, hf⟩ with
                          | mk sp reg off =>
                            rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                            exact S.outAddr_ne_chPrefix r (baseOff + k0) ⟨f0, hf⟩ r
                              (Nat.unpair off).1 (Nat.unpair off).2 (by
                                rw [hP, chPrefixAddr]; congr 1
                                · cases reg; dsimp only at hEq; subst hEq; rfl
                                · exact (Nat.pair_unpair off).symm),
                        fun hEq => by
                          have hSp := S.outAddr_space r (baseOff + k0) ⟨f0, hf⟩
                          cases hP : S.outAddr r (baseOff + k0) ⟨f0, hf⟩ with
                          | mk sp reg off =>
                            rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                            exact S.outAddr_ne_isTok r (baseOff + k0) ⟨f0, hf⟩ r
                              (Nat.unpair off).1 (Nat.unpair off).2 (by
                                rw [hP, isTokenInRankAddr]; congr 1
                                · cases reg; dsimp only at hEq; subst hEq; rfl
                                · exact (Nat.pair_unpair off).symm),
                        ⟨r, S.outAddr_space _ _ _⟩⟩
                  · rw [dif_neg hf] at hnx; cases hnx
                | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _ | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _ | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStHead _ _ _ | done =>
                  simp only [extRecvNext] at hnx
                  first | cases hnx | (split_ifs at hnx; cases hnx)
                  all_goals refine ⟨rfl, fun _ h' => (by cases h'),
                    fun _ _ _ _ hw => (by cases hw; try exact ⟨_, rfl⟩),
                    fun _ hb => (by cases hb),
                    fun ak p m hacc hwr => ?_⟩
                  all_goals cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      first
                        | (simp [AccessKind.writes] at hwr; done)
                        | simp [chRecvOffsetAddr, chHeadAddr]
              · rw [dif_neg hg] at hnx; cases hnx
            · rw [dif_neg hr] at hnx; cases hnx
        · rw [dif_neg hCh] at hnx; cases hnx

/-- Helper: no occurrence in ANY run of `extRingLaunch S v` ever writes `channel_prefix_matrix`,
`is_token_in_rank`, or any non-global (`≠ .global r`) cell; and every waiting cursor is a singleton
non-initiate `.word`-only emission. -/
private theorem extRingLaunch_never_writes_k22k23 (S : MemExtRingSchema) (v : ExtVariant)
    (σ₀ : DistState) {sched : Schedule} {f : Config ExtPC}
    (hRun : Run (extRingLaunch S.toExtRingSchema v) ((extRingLaunch S.toExtRingSchema v).initial σ₀) sched f) :
    (∀ x ∈ f.history, ∀ p k m, x.access p k m → k.writes = Bool.true →
      p.region.name ≠ "channel_prefix_matrix" ∧ p.region.name ≠ "is_token_in_rank" ∧
      ∃ r, p.space = .global r) ∧
    (∀ p, (p.region.name = "channel_prefix_matrix" ∨ p.region.name = "is_token_in_rank" ∨
        ∀ r, p.space ≠ .global r) →
      f.mem.cell p = σ₀.cell p) ∧
    (∀ a h t k, f.pc a = some (.waiting h t k) →
      t = [] ∧
      (∀ tr, h.event ≠ .initiate tr) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ q, c = .word q) ∧
      (∀ b, h.event.bump? = some b → False) ∧
      (∀ ak p m, (ak, p, m) ∈ h.event.accesses → ak.writes = Bool.true →
        p.region.name ≠ "channel_prefix_matrix" ∧ p.region.name ≠ "is_token_in_rank" ∧
        ∃ r, p.space = .global r)) ∧
    f.pending = [] := by
  refine Run.induction_snoc (fun f =>
    (∀ x ∈ f.history, ∀ p k m, x.access p k m → k.writes = Bool.true →
      p.region.name ≠ "channel_prefix_matrix" ∧ p.region.name ≠ "is_token_in_rank" ∧
      ∃ r, p.space = .global r) ∧
    (∀ p, (p.region.name = "channel_prefix_matrix" ∨ p.region.name = "is_token_in_rank" ∨
        ∀ r, p.space ≠ .global r) →
      f.mem.cell p = σ₀.cell p) ∧
    (∀ a h t k, f.pc a = some (.waiting h t k) →
      t = [] ∧
      (∀ tr, h.event ≠ .initiate tr) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ q, c = .word q) ∧
      (∀ b, h.event.bump? = some b → False) ∧
      (∀ ak p m, (ak, p, m) ∈ h.event.accesses → ak.writes = Bool.true →
        p.region.name ≠ "channel_prefix_matrix" ∧ p.region.name ≠ "is_token_in_rank" ∧
        ∃ r, p.space = .global r)) ∧
    f.pending = []) ?_ ?_ hRun
  · refine ⟨fun x hx => by simp [Launch.initial] at hx, fun _ _ => rfl, ?_, rfl⟩
    intro a h t k hpc
    simp only [Launch.initial, extRingLaunch] at hpc
    cases a with
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp at hpc
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at hpc
        | nil => dsimp only at hpc; split_ifs at hpc <;> simp at hpc
    | _ => simp at hpc
  · intro _ s _ _ _ ⟨hHist, hMem, hWait, hPend⟩ st
    cases st with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = ⟨a, some, fun _ => ∅, fun _ => ∅⟩ := by
        simp [extRingLaunch, extRingProgram] at hcode; exact hcode
      subst hseg; simp at hsucc; subst hsucc
      refine ⟨?_, hMem, ?_, hPend⟩
      · intro x hx p k m hacc hwr
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx p k m hacc hwr
        · cases k <;> cases m <;> simp [Occurrence.access] at hacc
      · intro b h t k hpc
        dsimp only at hpc
        by_cases hba : b = a
        · subst hba; simp only [Function.update_self] at hpc
          cases hnx : ((extRingLaunch S.toExtRingSchema v).program b).next pc s.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h' t' k' =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            rcases hpc with ⟨rfl, rfl, _⟩
            exact extRingProgram_emit_props S v b pc s.mem h' t' k' hnx
        · rw [Function.update_of_ne hba] at hpc; exact hWait b h t k hpc
    | @fire a h t k final vals atPC _ hevs =>
      obtain ⟨rfl, hni, -, hnb, hwr_h⟩ := hWait a h t k atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hPend' : pend = s.pending := by
          cases hfire with
          | initiate => exact absurd rfl (hni _)
          | _ => rfl
        rw [hPend', hPend]
        refine ⟨?_, ?_, ?_, rfl⟩
        · intro x hx p ak m hacc hwr
          simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hHist x hx p ak m hacc hwr
          · exact hwr_h ak p m hacc hwr
        · intro p hp
          have hStep : mem.cell p = s.mem.cell p := by
            cases hfire with
            | load => rfl
            | wait => rfl
            | fence => rfl
            | bump _ b _ _ => exact False.elim (hnb b rfl)
            | discardAdd _ _ _ _ _ _ => exact False.elim (hnb _ rfl)
            | store _ q m _ =>
              have hne : p ≠ q := by
                rintro rfl
                have ⟨h1, h2, r0, hr0⟩ := hwr_h .store p m (by simp [Event.accesses]) rfl
                rcases hp with h | h | h
                · exact h1 h
                · exact h2 h
                · exact h r0 hr0
              simp [extRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne]
            | update _ q m _ =>
              have hne : p ≠ q := by
                rintro rfl
                have ⟨h1, h2, r0, hr0⟩ := hwr_h .update p m (by simp [Event.accesses]) rfl
                rcases hp with h | h | h
                · exact h1 h
                · exact h2 h
                · exact h r0 hr0
              simp [extRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne]
            | initiate => exact absurd rfl (hni _)
          exact hStep.trans (hMem p hp)
        · intro b h' t' k' hpc
          dsimp only at hpc
          by_cases hba : b = a
          · subst hba; simp at hpc
          · rw [Function.update_of_ne hba] at hpc; exact hWait b h' t' k' hpc
    | deliver hout _ _ _ _ _ _ => rw [hPend] at hout; simp at hout

/-- Lifting `HB` across a strictly monotone occurrence-preserving history embedding whose
complement consists solely of stuttering occurrences (`IsMemExtStutterOcc`). -/
private theorem hb_lift_stutter {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂}
    {h₁ h₂ : History} {p : Addr}
    (hReach : l₁.reach = l₂.reach)
    (hNoRoster : ∀ c, l₁.roster c = none)
    (hNoDel : ∀ x ∈ h₁, ∀ a t s, x ≠ .delivered a t s)
    (hNoBump : ∀ x ∈ h₁, ∀ a ev b, x.event? = some (a, ev) → ev.bump? = some b → False)
    (emb : Nat → Nat)
    (hMono : ∀ {u v}, u < v → v < h₁.length → emb u < emb v)
    (_hLt : ∀ {u}, u < h₁.length → emb u < h₂.length)
    (hAt : ∀ {u}, u < h₁.length → h₂[emb u]? = h₁[u]?)
    (hComp : ∀ {k}, k < h₂.length →
      (∃ u < h₁.length, emb u = k) ∨ (∃ z, h₂[k]? = some z ∧ IsMemExtStutterOcc z))
    {u v : Nat} (hHB : HB l₁ h₁ p u v) :
    HB l₂ h₂ p (emb u) (emb v) := by
  induction hHB with
  | @single w d =>
    rcases d with ⟨x, y, hx, hy, hlt, hkind⟩
    have hu : u < h₁.length := (List.getElem?_eq_some_iff.mp hx).1
    have hw : w < h₁.length := (List.getElem?_eq_some_iff.mp hy).1
    have hx2 : h₂[emb u]? = some x := (hAt hu).trans hx
    have hy2 : h₂[emb w]? = some y := (hAt hw).trans hy
    have hlt2 : emb u < emb w := hMono hlt hw
    refine .single ⟨x, y, hx2, hy2, hlt2, ?_⟩
    rcases hkind with hPO | hRnd | hDel | hRF | hCnt | hBarC | hQC
    · exact Or.inl hPO
    · obtain ⟨c, _, _, _, _, _, _, _, hRos, _⟩ := hRnd
      rw [hNoRoster c] at hRos; cases hRos
    · rcases hDel with ⟨a, t, -, rfl⟩
      exact absurd rfl (hNoDel _ (List.mem_of_getElem? hy) a t u)
    · rcases hRF with ⟨a, b, c, m, ex, ey, hrel, ⟨_, hMid, hNotBar⟩, hSync⟩
      refine Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, c, m, ex, ey, hrel, ⟨hlt2, ?_, hNotBar⟩, ?_⟩)))
      · intro k z hk1 hk2 hzk
        have hkLt : k < h₂.length := (List.getElem?_eq_some_iff.mp hzk).1
        rcases hComp hkLt with ⟨w', hw', rfl⟩ | ⟨z', hz', hSt⟩
        · have huw' : u < w' := by
            by_contra hle; have hle' : w' ≤ u := Nat.le_of_not_lt hle
            rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
            · omega
            · have := hMono hlt' hu; omega
          have hw'w : w' < w := by
            by_contra hle; have hle' : w ≤ w' := Nat.le_of_not_lt hle
            rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
            · omega
            · have := hMono hlt' hw'; omega
          exact hMid w' z huw' hw'w ((hAt hw').symm.trans hzk)
        · rw [hz'] at hzk; cases hzk
          exact isMemExtStutterOcc_extendsRelease hSt c
      · rwa [← hReach]
    · rcases hCnt with ⟨a, ev, _, _, _, _, _, _, _, _, hAtI, hBump, _⟩
      rw [hx] at hAtI
      exact False.elim (hNoBump x (List.mem_of_getElem? hx) a ev _ hAtI hBump)
    · obtain ⟨a, t, s, _, _, _, hDel, _⟩ := hBarC
      exact absurd rfl (hNoDel _ (List.mem_of_getElem? hDel) a t s)
    · obtain ⟨a, t, s, _, _, _, _, _, hDel, _⟩ := hQC
      exact absurd rfl (hNoDel _ (List.mem_of_getElem? hDel) a t s)
  | @tail w z _ d ih =>
    have hstep : HB l₂ h₂ p (emb w) (emb z) := by
      rcases d with ⟨x, y, hx, hy, hlt, hkind⟩
      have hw : w < h₁.length := (List.getElem?_eq_some_iff.mp hx).1
      have hz : z < h₁.length := (List.getElem?_eq_some_iff.mp hy).1
      have hx2 : h₂[emb w]? = some x := (hAt hw).trans hx
      have hy2 : h₂[emb z]? = some y := (hAt hz).trans hy
      have hlt2 : emb w < emb z := hMono hlt hz
      refine .single ⟨x, y, hx2, hy2, hlt2, ?_⟩
      rcases hkind with hPO | hRnd | hDel | hRF | hCnt | hBarC | hQC
      · exact Or.inl hPO
      · obtain ⟨c, _, _, _, _, _, _, _, hRos, _⟩ := hRnd
        rw [hNoRoster c] at hRos; cases hRos
      · rcases hDel with ⟨a, t, -, rfl⟩
        exact absurd rfl (hNoDel _ (List.mem_of_getElem? hy) a t w)
      · rcases hRF with ⟨a, b, c, m, ex, ey, hrel, ⟨_, hMid, hNotBar⟩, hSync⟩
        refine Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, c, m, ex, ey, hrel, ⟨hlt2, ?_, hNotBar⟩, ?_⟩)))
        · intro k z' hk1 hk2 hzk
          have hkLt : k < h₂.length := (List.getElem?_eq_some_iff.mp hzk).1
          rcases hComp hkLt with ⟨w', hw', rfl⟩ | ⟨z0, hz0, hSt⟩
          · have hww' : w < w' := by
              by_contra hle; have hle' : w' ≤ w := Nat.le_of_not_lt hle
              rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
              · omega
              · have := hMono hlt' hw; omega
            have hw'z : w' < z := by
              by_contra hle; have hle' : z ≤ w' := Nat.le_of_not_lt hle
              rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
              · omega
              · have := hMono hlt' hw'; omega
            exact hMid w' z' hww' hw'z ((hAt hw').symm.trans hzk)
          · rw [hz0] at hzk; cases hzk
            exact isMemExtStutterOcc_extendsRelease hSt c
        · rwa [← hReach]
      · rcases hCnt with ⟨a, ev, _, _, _, _, _, _, _, _, hAtI, hBump, _⟩
        rw [hx] at hAtI
        exact False.elim (hNoBump x (List.mem_of_getElem? hx) a ev _ hAtI hBump)
      · obtain ⟨a, t, s, _, _, _, hDel, _⟩ := hBarC
        exact absurd rfl (hNoDel _ (List.mem_of_getElem? hDel) a t s)
      · obtain ⟨a, t, s, _, _, _, _, _, hDel, _⟩ := hQC
        exact absurd rfl (hNoDel _ (List.mem_of_getElem? hDel) a t s)
    exact Relation.TransGen.trans ih hstep

/-- Cursor correspondence between a `memExtRingLaunch` agent `a` and its `extRingLaunch` image. -/
private def MemExtCursorMatch (S : MemExtRingSchema) (v : ExtVariant) (a : Agent)
    (cM : Option (Cursor (MemExtPC S.numTokens))) (cE : Option (Cursor ExtPC)) : Prop :=
  match a with
  | .group ⟨r, [bx]⟩ g =>
    let ch := bx / 2
    if hCh : ch < S.numChannels then
      if hr : r < S.numRanks then
        if hg : g < S.numRanks then
          if bx % 2 = 0 then
            let cFin : Fin S.numChannels := ⟨ch, hCh⟩
            let sFin : Fin S.numRanks := ⟨r, hr⟩
            let dFin : Fin S.numRanks := ⟨g, hg⟩
            match cM with
            | none => cE = none
            | some (.ready pc) =>
              MemExtSenderPCOk S cFin sFin dFin pc ∧ cE = some (.ready (eraseMemExtPC pc))
            | some (.waiting h t k) =>
              t = [] ∧
              ((∃ pc, isStutterMemExtPC pc = Bool.true ∧
                  MemExtSenderPCOk S cFin sFin dFin pc ∧
                  memExtSenderNext S v cFin sFin dFin a pc = .emitGroup h [] k ∧
                  cE = some (.ready (eraseMemExtPC pc))) ∨
               (∃ pc kE, isStutterMemExtPC pc = Bool.false ∧
                  MemExtSenderPCOk S cFin sFin dFin pc ∧
                  memExtSenderNext S v cFin sFin dFin a pc = .emitGroup h [] k ∧
                  extSenderNext S.toExtRingSchema v cFin sFin dFin a (eraseMemExtPC pc) = .emitGroup h [] kE ∧
                  cE = some (.waiting h [] kE)))
          else
            match cM with
            | none => cE = none
            | some (.ready pc) => ∃ rpc, pc = .rExt rpc ∧ cE = some (.ready rpc)
            | some (.waiting h t k) =>
              t = [] ∧ ∃ kE, k = (fun vs => .rExt (kE vs)) ∧ cE = some (.waiting h [] kE)
        else cM = none ∧ cE = none
      else cM = none ∧ cE = none
    else cM = none ∧ cE = none
  | _ => cM = none ∧ cE = none

/-- Full stuttering simulation bundle pairing a reachable `memExtRingLaunch` configuration `f` with
a reachable `extRingLaunch` configuration `f_ext` having identical memory and a strictly monotone
history embedding whose complement is pure stuttering (`IsMemExtStutterOcc`). -/
private def MemExtSim (S : MemExtRingSchema) (v : ExtVariant) (σ₀ : DistState)
    (f : Config (MemExtPC S.numTokens)) : Prop :=
  ∃ (schedE : Schedule) (fE : Config ExtPC),
    Run (extRingLaunch S.toExtRingSchema v) ((extRingLaunch S.toExtRingSchema v).initial σ₀) schedE fE ∧
    f.mem = fE.mem ∧
    f.pending = [] ∧
    fE.pending = [] ∧
    (∀ a, MemExtCursorMatch S v a (f.pc a) (fE.pc a)) ∧
    ∃ (emb : Nat → Nat),
      (∀ {u w}, u < w → w < fE.history.length → emb u < emb w) ∧
      (∀ {u}, u < fE.history.length → emb u < f.history.length) ∧
      (∀ {u}, u < fE.history.length → f.history[emb u]? = fE.history[u]?) ∧
      (∀ {k}, k < f.history.length →
        (∃ u < fE.history.length, emb u = k) ∨ (∃ z, f.history[k]? = some z ∧ IsMemExtStutterOcc z))

/-- Helper: `memExtSenderEnterChunk` erases to `extSenderEnterChunk` and preserves `MemExtSenderPCOk`. -/
private theorem memExtSenderEnterChunk_sim (S : MemExtRingSchema) (v : ExtVariant)
    (c : Fin S.numChannels) (s d : Fin S.numRanks) (routed : List (Fin S.numTokens)) (b : Nat)
    (hR : routed = (S.chSliceTokens c).filter (fun t => S.tokenToRank s t d)) :
    MemExtSenderPCOk S c s d (memExtSenderEnterChunk S v routed b) ∧
    eraseMemExtPC (memExtSenderEnterChunk S v routed b) =
      extSenderEnterChunk S.toExtRingSchema v (S.chRouteLen c s d) b := by
  have hLen : routed.length = S.chRouteLen c s d := by rw [hR, S.chRouteLen_eq_filter]
  unfold memExtSenderEnterChunk extSenderEnterChunk
  rw [hLen]
  split_ifs with h1 h2 h3
  · exact ⟨⟨hR, by omega⟩, rfl⟩
  · exact ⟨⟨hR, by omega⟩, rfl⟩
  · exact ⟨hR, rfl⟩
  · exact ⟨trivial, rfl⟩

/-- Helper: for any non-stuttering sender `pc` satisfying `MemExtSenderPCOk`, `memExtSenderNext`
emits the EXACT SAME `Emission` as `extSenderNext` at `eraseMemExtPC pc` (or both `.finish`),
and the continuations preserve `MemExtSenderPCOk` and `eraseMemExtPC`. -/
private theorem memExtSenderNext_nonstutter_match (S : MemExtRingSchema) (v : ExtVariant)
    (c : Fin S.numChannels) (s d : Fin S.numRanks) (a : Agent) (pc : MemExtPC S.numTokens)
    (hOk : MemExtSenderPCOk S c s d pc) (hNS : isStutterMemExtPC pc = Bool.false) :
    (memExtSenderNext S v c s d a pc = .finish ∧
     extSenderNext S.toExtRingSchema v c s d a (eraseMemExtPC pc) = .finish) ∨
    (∃ h kM kE,
      memExtSenderNext S v c s d a pc = .emitGroup h [] kM ∧
      extSenderNext S.toExtRingSchema v c s d a (eraseMemExtPC pc) = .emitGroup h [] kE ∧
      ∀ vs, MemExtSenderPCOk S c s d (kM vs) ∧ eraseMemExtPC (kM vs) = kE vs) := by
  cases pc with
  | sLdChStart | sLdChEnd _ | sScanTok _ _ => simp [isStutterMemExtPC] at hNS
  | rExt _ => exact False.elim hOk
  | done => exact Or.inl ⟨rfl, rfl⟩
  | sStStartOff chStart =>
    dsimp [MemExtSenderPCOk] at hOk; subst hOk
    refine Or.inr ⟨_, _, _, rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩
  | sStEndOff chStart chEnd =>
    rcases hOk with ⟨rfl, rfl⟩
    refine Or.inr ⟨_, _, _, rfl, rfl, fun _ => ?_⟩
    by_cases hPos : 0 < (S.chSliceTokens c).length
    · rw [if_pos hPos, if_pos hPos]; exact ⟨⟨hPos, by simp⟩, rfl⟩
    · rw [if_neg hPos, if_neg hPos]
      have hNil : S.chSliceTokens c = [] := List.eq_nil_of_length_eq_zero (by omega)
      exact memExtSenderEnterChunk_sim S v c s d [] 0 (by simp [hNil])
  | sSendHead idx routed shVal =>
    rcases hOk with ⟨hIdx, hR, hSH⟩
    subst hSH
    refine Or.inr ⟨_, _, _, by simp only [memExtSenderNext, dif_pos hIdx]; rfl,
      by simp only [extSenderNext, eraseMemExtPC, dif_pos hIdx]; rfl, fun _ => ?_⟩
    by_cases hNext : idx + 1 < (S.chSliceTokens c).length
    · rw [if_pos hNext, if_pos hNext]; exact ⟨⟨hNext, hR⟩, rfl⟩
    · rw [if_neg hNext, if_neg hNext]
      have hTake : (S.chSliceTokens c).take (idx + 1) = S.chSliceTokens c :=
        List.take_of_length_le (by omega)
      rw [hTake] at hR
      exact memExtSenderEnterChunk_sim S v c s d routed 0 hR
  | sWaitHead routed b =>
    rcases hOk with ⟨hR, hBLt⟩
    refine Or.inr ⟨_, _, _, rfl, rfl, fun _ => ?_⟩
    by_cases hF : 0 < S.numFields
    · rw [if_pos hF, if_pos hF]; exact ⟨⟨hR, hBLt⟩, rfl⟩
    · rw [if_neg hF, if_neg hF]; exact ⟨hR, rfl⟩
  | sWriteField routed b k f =>
    rcases hOk with ⟨hR, hKLt⟩
    by_cases hf : f < S.numFields
    · have hKLtLen : k < S.chRouteLen c s d := by rw [S.chRouteLen_eq_filter, ← hR]; exact hKLt
      have hVal : S.tokItemVal s (routed[k]'hKLt) d ⟨f, hf⟩ = S.itemVal c s d k ⟨f, hf⟩ := by
        have hEq := S.itemVal_eq c s d k hKLtLen ⟨f, hf⟩
        dsimp only at hEq
        rw [hEq]; congr 1
        subst hR; rfl
      have hLen : routed.length = S.chRouteLen c s d := by rw [hR, S.chRouteLen_eq_filter]
      refine Or.inr ⟨_, _, _,
        by simp only [memExtSenderNext, dif_pos hf, dif_pos hKLt, hVal]; rfl,
        by simp only [extSenderNext, eraseMemExtPC, dif_pos hf]; rfl, fun _ => ?_⟩
      by_cases hf1 : f + 1 < S.numFields
      · rw [if_pos hf1, if_pos hf1]; exact ⟨⟨hR, hKLt⟩, rfl⟩
      · rw [if_neg hf1, if_neg hf1, hLen]
        by_cases hk1 : k + 1 < S.toExtRingSchema.chunkEnd (S.chRouteLen c s d) b
        · rw [if_pos hk1, if_pos hk1]
          have hK1Lt : k + 1 < routed.length := by
            rw [hLen]; exact Nat.lt_of_lt_of_le hk1 (Nat.min_le_right _ _)
          exact ⟨⟨hR, hK1Lt⟩, rfl⟩
        · rw [if_neg hk1, if_neg hk1]; exact ⟨hR, rfl⟩
    · exact Or.inl ⟨by simp [memExtSenderNext, hf], by simp [extSenderNext, eraseMemExtPC, hf]⟩
  | sTail routed b =>
    have hLen : routed.length = S.chRouteLen c s d := by rw [hOk, S.chRouteLen_eq_filter]
    by_cases hTL : v.tailLeader = Bool.true
    · refine Or.inr ⟨_, _, _,
        by simp only [memExtSenderNext, hTL, ↓reduceIte, hLen]; rfl,
        by simp only [extSenderNext, eraseMemExtPC, hTL, ↓reduceIte]; rfl,
        fun _ => memExtSenderEnterChunk_sim S v c s d routed (b + 1) hOk⟩
    · exact Or.inl ⟨by simp [memExtSenderNext, hTL], by simp [extSenderNext, eraseMemExtPC, hTL]⟩

/-- Core stuttering simulation theorem: every reachable configuration `f` of
`memExtRingLaunch S repairedExtVariant` (starting from `MemExtRingInit S σ₀`) simulates a
reachable configuration `fE` of `extRingLaunch S.toExtRingSchema repairedExtVariant` with
identical memory and strictly monotone history embedding. -/
private theorem memExtRing_sim (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀) {sched : Schedule} {f : Config (MemExtPC S.numTokens)}
    (hRun : Run (memExtRingLaunch S repairedExtVariant)
      ((memExtRingLaunch S repairedExtVariant).initial σ₀) sched f) :
    MemExtSim S repairedExtVariant σ₀ f := by
  let lM := memExtRingLaunch S repairedExtVariant
  let lE := extRingLaunch S.toExtRingSchema repairedExtVariant
  have slM := memExtRing_singleton S repairedExtVariant
  refine Run.induction_snoc (MemExtSim S repairedExtVariant σ₀) ?_ ?_ hRun
  · refine ⟨[], lE.initial σ₀, .nil _, rfl, rfl, rfl, ?_, id, fun h _ => h, fun h => h, fun _ => rfl,
      fun h => Or.inl ⟨_, h, rfl⟩⟩
    intro a
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp [MemExtCursorMatch, Launch.initial, memExtRingLaunch, lE, extRingLaunch]
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp [MemExtCursorMatch, Launch.initial, memExtRingLaunch, lE, extRingLaunch]
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [MemExtCursorMatch, Launch.initial, memExtRingLaunch, lE, extRingLaunch]
        | nil =>
          dsimp only [MemExtCursorMatch, Launch.initial, memExtRingLaunch, lE, extRingLaunch]
          by_cases hCh : bx / 2 < S.numChannels
          · simp only [dif_pos hCh]
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr]
              by_cases hg : g < S.numRanks
              · simp only [hCh, hr, hg, and_self, ↓reduceIte]
                by_cases hEv : bx % 2 = 0
                · simp only [if_pos hEv]
                  by_cases hPos : 0 < bx / 2
                  · rw [if_pos hPos]; exact ⟨hPos, rfl⟩
                  · rw [if_neg hPos]
                    have hZ : (⟨bx / 2, hCh⟩ : Fin S.numChannels) = ⟨0, S.hChannels⟩ := Fin.ext (by dsimp only; omega)
                    exact ⟨by rw [hZ]; exact (S.chStart_zero ⟨r, hr⟩ ⟨g, hg⟩).symm, rfl⟩
                · simp only [if_neg hEv]
                  exact ⟨_, rfl, rfl⟩
              · simp [hg]
            · simp [hr]
          · simp [hCh]
  · intro _ s s' _ prev ih st
    rcases ih with ⟨schedE, fE, runE, hMemEq, hPendM, hPendE, hPC, emb, hMono, hLt, hAt, hComp⟩
    have hK22K23 := extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ runE
    have hFrameCh : ∀ (c : Fin S.numChannels) (sr dr : Fin S.numRanks),
        s.mem.cell (chPrefixAddr sr.val dr.val c.val) = .of .nat (S.toExtRingSchema.chEndVal c sr dr) := by
      intro c sr dr; rw [hMemEq, hK22K23.2.1 _ (Or.inl (by simp [chPrefixAddr]))]; exact hInit.chPrefix c sr dr
    have hFrameTok : ∀ (sr : Fin S.numRanks) (t : Fin S.numTokens) (dr : Fin S.numRanks),
        s.mem.cell (isTokenInRankAddr sr.val t.val dr.val) = .of .bool (S.tokenToRank sr t dr) := by
      intro sr t dr; rw [hMemEq, hK22K23.2.1 _ (Or.inr (Or.inl (by simp [isTokenInRankAddr])))]; exact hInit.isTok sr t dr
    -- Helper: extending a history with one pure stuttering occurrence (keeping `fE` fixed!)
    have hExtendStutter : ∀ (o : Occurrence) (hSt : IsMemExtStutterOcc o)
        (pcM' : Agent → Option (Cursor (MemExtPC S.numTokens)))
        (hPC' : ∀ b, MemExtCursorMatch S repairedExtVariant b (pcM' b) (fE.pc b)),
        MemExtSim S repairedExtVariant σ₀
          { mem := s.mem, history := s.history ++ [o], pending := s.pending, pc := pcM' } := by
      intro o hSt pcM' hPC'
      refine ⟨schedE, fE, runE, hMemEq, hPendM, hPendE, hPC', emb, hMono,
        fun {u} hu => by simp; have := hLt hu; omega,
        fun {u} hu => by rw [List.getElem?_append_left (hLt hu)]; exact hAt hu, ?_⟩
      intro k hk
      simp only [List.length_append, List.length_singleton] at hk
      by_cases hkl : k < s.history.length
      · rcases hComp hkl with ⟨u, hu, rfl⟩ | ⟨z, hz, hSz⟩
        · exact Or.inl ⟨u, hu, rfl⟩
        · exact Or.inr ⟨z, by rw [List.getElem?_append_left hkl]; exact hz, hSz⟩
      · have hkEq : k = s.history.length := by omega
        subst hkEq
        exact Or.inr ⟨o, by simp, hSt⟩
    -- Helper: extending BOTH `s` and `fE` with one identical occurrence `o`!
    have hExtendBoth : ∀ (o : Occurrence) (chE : Choice) (fE' : Config ExtPC)
        (stE : step lE fE chE fE')
        (hHistE : fE'.history = fE.history ++ [o])
        (hPendE' : fE'.pending = [])
        (mem' : DistState) (hMemEq' : mem' = fE'.mem)
        (pcM' : Agent → Option (Cursor (MemExtPC S.numTokens)))
        (hPC' : ∀ b, MemExtCursorMatch S repairedExtVariant b (pcM' b) (fE'.pc b)),
        MemExtSim S repairedExtVariant σ₀
          { mem := mem', history := s.history ++ [o], pending := s.pending, pc := pcM' } := by
      intro o chE fE' stE hHistE hPendE' mem' hMemEq' pcM' hPC'
      let emb' : Nat → Nat := fun u => if u < fE.history.length then emb u else s.history.length
      refine ⟨schedE ++ [chE], fE', Run.trans runE (.cons stE (.nil _)), hMemEq', hPendM, hPendE', hPC',
        emb', ?_, ?_, ?_, ?_⟩
      · intro u w huw hw
        rw [hHistE, List.length_append, List.length_singleton] at hw
        dsimp only [emb']
        by_cases hwf : w < fE.history.length
        · rw [if_pos (lt_trans huw hwf), if_pos hwf]; exact hMono huw hwf
        · have hwEq : w = fE.history.length := by omega
          have huf : u < fE.history.length := by omega
          rw [if_pos huf, if_neg hwf]; exact hLt huf
      · intro u hu
        rw [hHistE, List.length_append, List.length_singleton] at hu
        simp only [List.length_append, List.length_singleton, emb']
        split_ifs with huf
        · have := hLt huf; omega
        · omega
      · intro u hu
        rw [hHistE, List.length_append, List.length_singleton] at hu
        dsimp only [emb']
        split_ifs with huf
        · rw [List.getElem?_append_left (hLt huf), hHistE, List.getElem?_append_left huf]; exact hAt huf
        · have huEq : u = fE.history.length := by omega
          subst huEq; rw [hHistE]; simp
      · intro k hk
        simp only [List.length_append, List.length_singleton] at hk
        by_cases hkl : k < s.history.length
        · rcases hComp hkl with ⟨u, hu, rfl⟩ | ⟨z, hz, hSz⟩
          · exact Or.inl ⟨u, by rw [hHistE]; simp; omega, by simp [emb', hu]⟩
          · exact Or.inr ⟨z, by rw [List.getElem?_append_left hkl]; exact hz, hSz⟩
        · have hkEq : k = s.history.length := by omega
          subst hkEq
          exact Or.inl ⟨fE.history.length, by rw [hHistE]; simp, by simp [emb']⟩
    cases st with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [slM.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      have hMatchA := hPC a
      cases a with
      | rank _ | cta _ | thread _ _ _ =>
        dsimp [MemExtCursorMatch] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => dsimp [MemExtCursorMatch] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
        | cons bx xs =>
          cases xs with
          | cons _ _ => dsimp [MemExtCursorMatch] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
          | nil =>
            dsimp only [MemExtCursorMatch] at hMatchA
            by_cases hCh : bx / 2 < S.numChannels
            · simp only [dif_pos hCh] at hMatchA
              by_cases hr : r < S.numRanks
              · simp only [dif_pos hr] at hMatchA
                by_cases hg : g < S.numRanks
                · simp only [dif_pos hg] at hMatchA
                  let a : Agent := .group ⟨r, [bx]⟩ g
                  let cFin : Fin S.numChannels := ⟨bx / 2, hCh⟩
                  let sFin : Fin S.numRanks := ⟨r, hr⟩
                  let dFin : Fin S.numRanks := ⟨g, hg⟩
                  have hChE : bx / 2 < S.toExtRingSchema.numChannels := hCh
                  have hrE : r < S.toExtRingSchema.numRanks := hr
                  have hgE : g < S.toExtRingSchema.numRanks := hg
                  by_cases hEv : bx % 2 = 0
                  · simp only [if_pos hEv, atPC] at hMatchA
                    rcases hMatchA with ⟨hOk, hAtE⟩
                    by_cases hSt : isStutterMemExtPC pc = Bool.true
                    · -- Stuttering sender segment (`sLdChStart`, `sLdChEnd`, `sScanTok`)!
                      have hEmit : ∃ h k, memExtSenderNext S repairedExtVariant cFin sFin dFin a pc = .emitGroup h [] k := by
                        cases pc with
                        | sLdChStart => exact ⟨_, _, rfl⟩
                        | sLdChEnd _ => exact ⟨_, _, rfl⟩
                        | sScanTok idx routed =>
                          have hIdx : idx < (S.chSliceTokens cFin).length := hOk.1
                          simp only [memExtSenderNext, dif_pos hIdx]
                          exact ⟨_, _, rfl⟩
                        | _ => simp [isStutterMemExtPC] at hSt
                      obtain ⟨h, k, hnx⟩ := hEmit
                      have hNxM : (lM.program a).next pc s.mem = .emitGroup h [] k := by
                        simp only [lM, memExtRingLaunch, memExtRingProgram, a, dif_pos hCh, if_pos hEv, dif_pos hr, dif_pos hg]
                        exact hnx
                      have hNextCur : ((lM.program a).next pc s.mem).cursor = some (.waiting h [] k) := by
                        rw [hNxM]; rfl
                      have hRes := hExtendStutter (.segment a ∅ ∅) (Or.inl ⟨a, rfl⟩)
                        (Function.update s.pc a (some (.waiting h [] k))) (fun b => by
                          by_cases hba : b = a
                          · subst hba
                            simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                              if_pos hEv, Function.update_self]
                            exact ⟨trivial, Or.inl ⟨pc, hSt, hOk, hnx, hAtE⟩⟩
                          · rw [Function.update_of_ne hba]; exact hPC b)
                      have hNextCur' : ((memExtRingLaunch S repairedExtVariant).program (.group ⟨r, [bx]⟩ g)).next pc s.mem = .emitGroup h [] k := hNxM
                      simpa [a, idleSegment, hNextCur', Next.cursor] using hRes
                    · -- Non-stuttering sender segment: matches `extRingLaunch` step!
                      have hNS : isStutterMemExtPC pc = Bool.false := by
                        cases hb : isStutterMemExtPC pc
                        · rfl
                        · exact absurd hb hSt
                      have hStepE : step lE fE (.agent a)
                          { mem := fE.mem, history := fE.history ++ [.segment a ∅ ∅], pending := fE.pending,
                            pc := Function.update fE.pc a (((lE.program a).next (eraseMemExtPC pc) fE.mem).cursor) } :=
                        step.segment (seg := ⟨a, some, fun _ => ∅, fun _ => ∅⟩) hAtE rfl rfl
                          (fun p hp => by simp at hp) rfl
                      rcases memExtSenderNext_nonstutter_match S repairedExtVariant cFin sFin dFin a pc hOk hNS with
                        ⟨hnxM, hnxE⟩ | ⟨h, kM, kE, hnxM, hnxE, hkMatch⟩
                      · have hNxM' : ((memExtRingLaunch S repairedExtVariant).program (.group ⟨r, [bx]⟩ g)).next pc s.mem = .finish := by
                          simp only [memExtRingLaunch, memExtRingProgram, dif_pos hCh, if_pos hEv, dif_pos hr, dif_pos hg]
                          exact hnxM
                        have hNxE' : (lE.program a).next (eraseMemExtPC pc) fE.mem = .finish := by
                          simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_pos hEv, dif_pos hrE, dif_pos hgE]
                          exact hnxE
                        have hRes := hExtendBoth (.segment a ∅ ∅) (.agent a) _ hStepE rfl hPendE s.mem hMemEq
                          (Function.update s.pc a none) (fun b => by
                            by_cases hba : b = a
                            · subst hba
                              simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                if_pos hEv, Function.update_self, hNxE', Next.cursor]
                            · simp only [Function.update_of_ne hba]; exact hPC b)
                        simpa [a, idleSegment, hNxM', Next.cursor] using hRes
                      · have hNxM' : ((memExtRingLaunch S repairedExtVariant).program (.group ⟨r, [bx]⟩ g)).next pc s.mem = .emitGroup h [] kM := by
                          simp only [memExtRingLaunch, memExtRingProgram, dif_pos hCh, if_pos hEv, dif_pos hr, dif_pos hg]
                          exact hnxM
                        have hNxE' : (lE.program a).next (eraseMemExtPC pc) fE.mem = .emitGroup h [] kE := by
                          simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_pos hEv, dif_pos hrE, dif_pos hgE]
                          exact hnxE
                        have hRes := hExtendBoth (.segment a ∅ ∅) (.agent a) _ hStepE rfl hPendE s.mem hMemEq
                          (Function.update s.pc a (some (.waiting h [] kM))) (fun b => by
                            by_cases hba : b = a
                            · subst hba
                              simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                if_pos hEv, Function.update_self, hNxE', Next.cursor]
                              exact ⟨trivial, Or.inr ⟨pc, kE, hNS, hOk, hnxM, hnxE, rfl⟩⟩
                            · simp only [Function.update_of_ne hba]; exact hPC b)
                        simpa [a, idleSegment, hNxM', Next.cursor] using hRes
                  · -- Receiver segment: identical to `extRingLaunch`!
                    simp only [if_neg hEv, atPC] at hMatchA
                    rcases hMatchA with ⟨rpc, rfl, hAtE⟩
                    have hStepE : step lE fE (.agent a)
                        { mem := fE.mem, history := fE.history ++ [.segment a ∅ ∅], pending := fE.pending,
                          pc := Function.update fE.pc a (((lE.program a).next rpc fE.mem).cursor) } :=
                      step.segment (seg := ⟨a, some, fun _ => ∅, fun _ => ∅⟩) hAtE rfl rfl
                        (fun p hp => by simp at hp) rfl
                    cases hnxE : extRecvNext S.toExtRingSchema repairedExtVariant cFin dFin sFin a rpc with
                    | finish =>
                      have hNxM' : ((memExtRingLaunch S repairedExtVariant).program (.group ⟨r, [bx]⟩ g)).next (.rExt rpc) s.mem = .finish := by
                        simp only [memExtRingLaunch, memExtRingProgram, dif_pos hCh, if_neg hEv, dif_pos hr, dif_pos hg]
                        change mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant cFin dFin sFin a rpc) = .finish
                        rw [hnxE]; rfl
                      have hNxE' : (lE.program a).next rpc fE.mem = .finish := by
                        simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_neg hEv, dif_pos hrE, dif_pos hgE]
                        exact hnxE
                      have hRes := hExtendBoth (.segment a ∅ ∅) (.agent a) _ hStepE rfl hPendE s.mem hMemEq
                        (Function.update s.pc a none) (fun b => by
                          by_cases hba : b = a
                          · subst hba
                            simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                              if_neg hEv, Function.update_self, hNxE', Next.cursor]
                          · simp only [Function.update_of_ne hba]; exact hPC b)
                      simpa [a, idleSegment, hNxM', Next.cursor] using hRes
                    | emitGroup h t kE =>
                      have hNxE' : (lE.program a).next rpc fE.mem = .emitGroup h t kE := by
                        simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_neg hEv, dif_pos hrE, dif_pos hgE]
                        exact hnxE
                      have ht : t = [] :=
                        (extRingProgram_emit_props S repairedExtVariant a rpc fE.mem h t kE hNxE').1
                      subst ht
                      have hNxM' : ((memExtRingLaunch S repairedExtVariant).program (.group ⟨r, [bx]⟩ g)).next (.rExt rpc) s.mem = .emitGroup h [] (fun vs => .rExt (kE vs)) := by
                        simp only [memExtRingLaunch, memExtRingProgram, dif_pos hCh, if_neg hEv, dif_pos hr, dif_pos hg]
                        change mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant cFin dFin sFin a rpc) = _
                        rw [hnxE]; rfl
                      have hRes := hExtendBoth (.segment a ∅ ∅) (.agent a) _ hStepE rfl hPendE s.mem hMemEq
                        (Function.update s.pc a (some (.waiting h [] (fun vs => .rExt (kE vs))))) (fun b => by
                          by_cases hba : b = a
                          · subst hba
                            simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                              if_neg hEv, Function.update_self, hNxE', Next.cursor]
                            exact ⟨trivial, kE, rfl, rfl⟩
                          · simp only [Function.update_of_ne hba]; exact hPC b)
                      simpa [a, idleSegment, hNxM', Next.cursor] using hRes
                · simp only [dif_neg hg] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
              · simp only [dif_neg hr] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
            · simp only [dif_neg hCh] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
    | @fire a h t k final vals atPC hOwned hevs =>
      obtain ⟨hAct, rfl, hni⟩ := (slM.run_invariants prev).2.2.2 a h t k atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ hAccess _ _ hfire hrest =>
        cases hrest
        have hPendEq : pend = s.pending := by
          cases hfire with
          | initiate => exact absurd rfl (hni _)
          | _ => rfl
        subst hPendEq
        have hMatchA := hPC a
        cases a with
        | rank _ | cta _ | thread _ _ _ =>
          dsimp [MemExtCursorMatch] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
        | group ct g =>
          rcases ct with ⟨r, pid⟩
          cases pid with
          | nil => dsimp [MemExtCursorMatch] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
          | cons bx xs =>
            cases xs with
            | cons _ _ => dsimp [MemExtCursorMatch] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
            | nil =>
              dsimp only [MemExtCursorMatch] at hMatchA
              by_cases hCh : bx / 2 < S.numChannels
              · simp only [dif_pos hCh] at hMatchA
                by_cases hr : r < S.numRanks
                · simp only [dif_pos hr] at hMatchA
                  by_cases hg : g < S.numRanks
                  · simp only [dif_pos hg] at hMatchA
                    let a : Agent := .group ⟨r, [bx]⟩ g
                    let cFin : Fin S.numChannels := ⟨bx / 2, hCh⟩
                    let sFin : Fin S.numRanks := ⟨r, hr⟩
                    let dFin : Fin S.numRanks := ⟨g, hg⟩
                    by_cases hEv : bx % 2 = 0
                    · simp only [if_pos hEv, atPC] at hMatchA
                      rcases hMatchA with ⟨-, hStCase | hNSCase⟩
                      · -- Stuttering sender fire (`.plain` load of `channel_prefix_matrix` or `is_token_in_rank`)!
                        rcases hStCase with ⟨pc, hSt, hOk, hnx, hAtE⟩
                        cases pc with
                        | sLdChStart =>
                          simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx
                          obtain ⟨rfl, -, rfl⟩ := hnx
                          cases hfire with
                          | load _ _ _ =>
                            have hCell := hFrameCh ⟨cFin.val - 1, by omega⟩ sFin dFin
                            have hOk' : MemExtSenderPCOk S cFin sFin dFin
                                (.sStStartOff (readNatLoad [some (s.mem.cell (chPrefixAddr sFin.val dFin.val (cFin.val - 1)))])) := by
                              dsimp only [MemExtSenderPCOk]
                              rw [hCell, readNatLoad_of_nat, S.chStart_succ cFin hOk sFin dFin]
                            exact hExtendStutter _ (Or.inr ⟨a, chPrefixAddr sFin.val dFin.val (cFin.val - 1), rfl, Or.inl rfl⟩)
                              (Function.update s.pc a (some (.ready _))) (fun b => by
                                by_cases hba : b = a
                                · subst hba
                                  simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                    if_pos hEv, Function.update_self]
                                  exact ⟨hOk', hAtE⟩
                                · rw [Function.update_of_ne hba]; exact hPC b)
                        | sLdChEnd chStart =>
                          simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx
                          obtain ⟨rfl, -, rfl⟩ := hnx
                          cases hfire with
                          | load _ _ _ =>
                            have hCell := hFrameCh cFin sFin dFin
                            have hOk' : MemExtSenderPCOk S cFin sFin dFin
                                (.sStEndOff chStart (readNatLoad [some (s.mem.cell (chPrefixAddr sFin.val dFin.val cFin.val))])) := by
                              dsimp only [MemExtSenderPCOk]
                              rw [hCell, readNatLoad_of_nat]; exact ⟨hOk, rfl⟩
                            exact hExtendStutter _ (Or.inr ⟨a, chPrefixAddr sFin.val dFin.val cFin.val, rfl, Or.inl rfl⟩)
                              (Function.update s.pc a (some (.ready _))) (fun b => by
                                by_cases hba : b = a
                                · subst hba
                                  simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                    if_pos hEv, Function.update_self]
                                  exact ⟨hOk', hAtE⟩
                                · rw [Function.update_of_ne hba]; exact hPC b)
                        | sScanTok idx routed =>
                          have hIdx : idx < (S.chSliceTokens cFin).length := hOk.1
                          have hOk2 : routed = ((S.chSliceTokens cFin).take idx).filter (fun t => S.tokenToRank sFin t dFin) := hOk.2
                          rw [memExtSenderNext, dif_pos hIdx] at hnx
                          simp only [Next.emitGroup.injEq] at hnx
                          obtain ⟨rfl, -, rfl⟩ := hnx
                          cases hfire with
                          | load _ _ _ =>
                            let tok := (S.chSliceTokens cFin)[idx]'hIdx
                            have hCell := hFrameTok sFin tok dFin
                            have hTakeSucc : ((S.chSliceTokens cFin).take (idx + 1)).filter (fun t => S.tokenToRank sFin t dFin) =
                                routed ++ (if S.tokenToRank sFin tok dFin then [tok] else []) := by
                              rw [List.take_succ_eq_append_getElem hIdx, List.filter_append, ← hOk2]
                              dsimp only [tok]
                              cases h : S.tokenToRank sFin ((S.chSliceTokens cFin)[idx]'hIdx) dFin <;> simp [h]
                            have hSH := S.sendHeadVal_eq cFin sFin dFin idx hIdx
                            dsimp only at hSH
                            have hLenEq : (((S.chSliceTokens cFin).take idx).filter (fun t => S.tokenToRank sFin t dFin)).length =
                                routed.length := congrArg List.length hOk2.symm
                            rw [hLenEq] at hSH
                            have hOk' : MemExtSenderPCOk S cFin sFin dFin
                                (if readBoolLoad [some (s.mem.cell (isTokenInRankAddr sFin.val tok.val dFin.val))] then
                                  .sSendHead idx (routed ++ [tok]) (Int.ofNat routed.length)
                                else .sSendHead idx routed (-1)) := by
                              rw [hCell, show readBoolLoad [some (.of .bool (S.tokenToRank sFin tok dFin))] =
                                S.tokenToRank sFin tok dFin by simp [readBoolLoad, MemCell.readAs_of_same]]
                              cases hb : S.tokenToRank sFin tok dFin
                              · simp only [Bool.false_eq_true, ↓reduceIte, MemExtSenderPCOk]
                                exact ⟨hIdx, by rw [hTakeSucc, hb]; simp, by rw [hSH, hb]; simp⟩
                              · simp only [↓reduceIte, MemExtSenderPCOk]
                                exact ⟨hIdx, by rw [hTakeSucc, hb]; simp, by rw [hSH, hb]; simp⟩
                            have hErase' : ∀ b : Bool,
                                eraseMemExtPC (if b then MemExtPC.sSendHead idx (routed ++ [tok]) (Int.ofNat routed.length)
                                  else MemExtPC.sSendHead idx routed (-1)) = .sSendHead idx := by
                              intro b; cases b <;> rfl
                            exact hExtendStutter _ (Or.inr ⟨a, isTokenInRankAddr sFin.val tok.val dFin.val, rfl, Or.inr rfl⟩)
                              (Function.update s.pc a (some (.ready _))) (fun b => by
                                by_cases hba : b = a
                                · subst hba
                                  simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                    if_pos hEv, Function.update_self]
                                  exact ⟨hOk', by rw [hErase']; exact hAtE⟩
                                · rw [Function.update_of_ne hba]; exact hPC b)
                        | _ => simp [isStutterMemExtPC] at hSt
                      · -- Non-stuttering sender fire: identical `Fire` step on `fE`!
                        rcases hNSCase with ⟨pc, kE, hNS, hOk, hnxM, hnxE, hAtE⟩
                        obtain ⟨-, -, hWaitW, hBumpF, -⟩ := hK22K23.2.2.1 a h [] kE hAtE
                        have hFireE : Fire lE fE.toMachine h mem fE.pending v_f := by
                          have hF := fire_transport (l₁ := lM) (l₂ := lE) rfl
                            (m₁ := s.toMachine) (m₂ := fE.toMachine) hMemEq (hPendM.trans hPendE.symm)
                            hni hWaitW (fun b hb => False.elim (hBumpF b (by rw [hb]; rfl))) hfire
                          rwa [hPendM, ← hPendE] at hF
                        have hNoIniHistE : ∀ p, ¬ InFlight fE.trace p :=
                          not_inFlight_of_no_initiate (by
                            have hNoT : ∀ (u : Config ExtPC) (cs : Schedule),
                                Run lE (lE.initial σ₀) cs u → ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u.trace := by
                              intro u cs rU
                              refine Run.induction_snoc (fun u => ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u.trace)
                                (fun _ _ hm => by simp [Launch.initial, Machine.trace] at hm)
                                ?_ rU
                              intro _ u0 _ _ prev0 ih0 st0 a0 tr0 hm
                              have hW0 := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ prev0).2.2.1
                              have hP0 := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ prev0).2.2.2
                              cases st0 with
                              | segment =>
                                simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm
                                rcases hm with hm | hm
                                · exact ih0 a0 tr0 hm
                                · simp [Occurrence.event?] at hm
                              | @fire b0 h0 t0 k0 _ _ at0 _ hevs0 =>
                                obtain ⟨rfl, hni0, -⟩ := hW0 b0 h0 t0 k0 at0
                                cases hevs0 with
                                | @cons _ _ _ _ _ _ _ _ _ _ _ _ hr0 =>
                                  cases hr0
                                  simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm
                                  rcases hm with hm | hm
                                  · exact ih0 a0 tr0 hm
                                  · simp [Occurrence.event?] at hm; exact hni0 tr0 hm.2.symm
                              | deliver hout0 _ _ _ _ _ _ => rw [hP0] at hout0; simp at hout0
                            exact hNoT fE schedE runE)
                        have hStepE : step lE fE (.agent a)
                            { mem := mem, history := fE.history ++ [.issued a h], pending := fE.pending,
                              pc := Function.update fE.pc a (some (.ready (kE [v_f]))) } :=
                          step.fire hAtE hOwned
                            (FireGroup.cons hAccess (fun _ p _ _ => hNoIniHistE p)
                              (by simp [PendingFence, hPendE]) hFireE (FireGroup.nil _))
                        rcases memExtSenderNext_nonstutter_match S repairedExtVariant cFin sFin dFin a pc hOk hNS with
                          ⟨hnxF, _⟩ | ⟨h', kM', kE', hnxM', hnxE', hkMatch⟩
                        · rw [hnxM] at hnxF; cases hnxF
                        · rw [hnxM] at hnxM'; cases hnxM'
                          rw [hnxE] at hnxE'; cases hnxE'
                          exact hExtendBoth (.issued a h) (.agent a) _ hStepE rfl hPendE mem rfl
                            (Function.update s.pc a (some (.ready (k [v_f])))) (fun b => by
                              by_cases hba : b = a
                              · subst hba
                                simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                  if_pos hEv, Function.update_self]
                                exact ⟨(hkMatch [v_f]).1, congrArg (fun x => some (Cursor.ready x)) (hkMatch [v_f]).2.symm⟩
                              · simp only [Function.update_of_ne hba]; exact hPC b)
                    · -- Receiver fire: identical `Fire` step on `fE`!
                      simp only [if_neg hEv, atPC] at hMatchA
                      rcases hMatchA with ⟨-, kE, rfl, hAtE⟩
                      obtain ⟨-, -, hWaitWR, hBumpFR, -⟩ := hK22K23.2.2.1 a h [] kE hAtE
                      have hFireE : Fire lE fE.toMachine h mem fE.pending v_f := by
                        have hF := fire_transport (l₁ := lM) (l₂ := lE) rfl
                          (m₁ := s.toMachine) (m₂ := fE.toMachine) hMemEq (hPendM.trans hPendE.symm)
                          hni hWaitWR (fun b hb => False.elim (hBumpFR b (by rw [hb]; rfl))) hfire
                        rwa [hPendM, ← hPendE] at hF
                      have hNoIniHistE : ∀ p, ¬ InFlight fE.trace p :=
                        not_inFlight_of_no_initiate (by
                          have hNoT : ∀ (u : Config ExtPC) (cs : Schedule),
                              Run lE (lE.initial σ₀) cs u → ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u.trace := by
                            intro u cs rU
                            refine Run.induction_snoc (fun u => ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u.trace)
                              (fun _ _ hm => by simp [Launch.initial, Machine.trace] at hm)
                              ?_ rU
                            intro _ u0 _ _ prev0 ih0 st0 a0 tr0 hm
                            have hW0 := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ prev0).2.2.1
                            have hP0 := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ prev0).2.2.2
                            cases st0 with
                            | segment =>
                              simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm
                              rcases hm with hm | hm
                              · exact ih0 a0 tr0 hm
                              · simp [Occurrence.event?] at hm
                            | @fire b0 h0 t0 k0 _ _ at0 _ hevs0 =>
                              obtain ⟨rfl, hni0, -⟩ := hW0 b0 h0 t0 k0 at0
                              cases hevs0 with
                              | @cons _ _ _ _ _ _ _ _ _ _ _ _ hr0 =>
                                cases hr0
                                simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm
                                rcases hm with hm | hm
                                · exact ih0 a0 tr0 hm
                                · simp [Occurrence.event?] at hm; exact hni0 tr0 hm.2.symm
                            | deliver hout0 _ _ _ _ _ _ => rw [hP0] at hout0; simp at hout0
                          exact hNoT fE schedE runE)
                      have hStepE : step lE fE (.agent a)
                          { mem := mem, history := fE.history ++ [.issued a h], pending := fE.pending,
                            pc := Function.update fE.pc a (some (.ready (kE [v_f]))) } :=
                        step.fire hAtE hOwned
                          (FireGroup.cons hAccess (fun _ p _ _ => hNoIniHistE p)
                            (by simp [PendingFence, hPendE]) hFireE (FireGroup.nil _))
                      exact hExtendBoth (.issued a h) (.agent a) _ hStepE rfl hPendE mem rfl
                        (Function.update s.pc a (some (.ready (.rExt (kE [v_f]))))) (fun b => by
                          by_cases hba : b = a
                          · subst hba
                            simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                              if_neg hEv, Function.update_self]
                            exact ⟨kE [v_f], rfl, rfl⟩
                          · simp only [Function.update_of_ne hba]; exact hPC b)
                  · simp only [dif_neg hg] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
                · simp only [dif_neg hr] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
              · simp only [dif_neg hCh] at hMatchA; rw [atPC] at hMatchA; cases hMatchA.1
    | deliver hout _ _ _ _ _ _ => rw [hPendM] at hout; simp at hout

/-- Helper: no occurrence in `extRingLaunch` is a `.delivered` or a bump event. -/
private theorem extRingLaunch_no_delivered_or_bump (S : MemExtRingSchema) (σ₀ : DistState)
    {sched : Schedule} {f : Config ExtPC}
    (hRun : Run (extRingLaunch S.toExtRingSchema repairedExtVariant)
      ((extRingLaunch S.toExtRingSchema repairedExtVariant).initial σ₀) sched f) :
    (∀ x ∈ f.history, ∀ a t s, x ≠ .delivered a t s) ∧
    (∀ x ∈ f.history, ∀ a ev b, x.event? = some (a, ev) → ev.bump? = some b → False) := by
  refine Run.induction_snoc (fun f =>
    (∀ x ∈ f.history, ∀ a t s, x ≠ .delivered a t s) ∧
    (∀ x ∈ f.history, ∀ a ev b, x.event? = some (a, ev) → ev.bump? = some b → False))
    ⟨fun _ hx => by simp [Launch.initial] at hx, fun _ hx => by simp [Launch.initial] at hx⟩ ?_ hRun
  intro _ u _ _ prev ⟨ihD, ihB⟩ st
  have hP := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ prev).2.2.2
  cases st with
  | segment =>
    refine ⟨fun x hx a t s => ?_, fun x hx a ev b hev hbp => ?_⟩
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact ihD x hx a t s
      · simp
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact ihB x hx a ev b hev hbp
      · simp [Occurrence.event?] at hev
  | @fire b0 h0 t0 k0 _ _ at0 _ hevs =>
    obtain ⟨rfl, -, -, hnb, -⟩ := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ prev).2.2.1 b0 h0 t0 k0 at0
    cases hevs with
    | @cons _ _ _ _ _ _ _ _ _ _ _ _ hrest =>
      cases hrest
      refine ⟨fun x hx a t s => ?_, fun x hx a ev b hev hbp => ?_⟩
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact ihD x hx a t s
        · simp
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact ihB x hx a ev b hev hbp
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
          rcases hev with ⟨-, rfl⟩
          exact hnb b hbp
  | deliver hout _ _ _ _ _ _ => rw [hP] at hout; simp at hout

/-- UNSIGNED. `DRF` for `memExtRingLaunch S repairedExtVariant` lifted directly from
`extRingLaunch_drf` via the stuttering simulation. -/
theorem memExtRingLaunch_drf (S : MemExtRingSchema) (σ₀ : DistState) (hInit : MemExtRingInit S σ₀) :
    DRF (memExtRingLaunch S repairedExtVariant) σ₀ := by
  intro sched f hRun hRace
  obtain ⟨schedE, fE, runE, _, _, _, _, emb, hMono, hLt, hAt, hComp⟩ := memExtRing_sim S σ₀ hInit hRun
  have hNoWr := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ runE).1
  rcases hRace with ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hna, hnhb⟩
  have hiLt : i < f.history.length := (List.getElem?_eq_some_iff.mp hxi).1
  have hjLt : j < f.history.length := (List.getElem?_eq_some_iff.mp hyj).1
  have hNotStutter : ∀ {idx : Nat} {z : Occurrence} {kz : AccessKind} {mz : Mode},
      f.history[idx]? = some z → z.access p kz mz → IsMemExtStutterOcc z → False := by
    intro idx z kz mz hzi haz hSt
    obtain ⟨hNotW, hReg⟩ := isMemExtStutterOcc_no_write hSt haz
    -- Since `z` is a read on `channel_prefix_matrix`/`is_token_in_rank`, the OTHER endpoint must write `p`!
    -- Impossible because neither stutter occurrences nor `fE.history` occurrences ever write `p`!
    have hNoWriteAnywhere : ∀ (idx' : Nat) (w : Occurrence) (kw : AccessKind) (mw : Mode),
        f.history[idx']? = some w → w.access p kw mw → kw.writes = Bool.true → False := by
      intro idx' w kw mw hw' haw hkw
      have hLt' : idx' < f.history.length := (List.getElem?_eq_some_iff.mp hw').1
      rcases hComp hLt' with ⟨u, hu, rfl⟩ | ⟨z', hz', hSt'⟩
      · have hwE : fE.history[u]? = some w := (hAt hu).symm.trans hw'
        have hnw := hNoWr w (List.mem_of_getElem? hwE) p kw mw haw hkw
        rcases hReg with h1 | h2
        · exact hnw.1 h1
        · exact hnw.2.1 h2
      · rw [hz'] at hw'; cases hw'
        have := (isMemExtStutterOcc_no_write hSt' haw).1
        rw [hkw] at this; cases this
    rcases hwr with hkx | hky
    · exact hNoWriteAnywhere i x k m hxi hax hkx
    · exact hNoWriteAnywhere j y k' m' hyj hay hky
  rcases hComp hiLt with ⟨u, hu, rfl⟩ | ⟨z, hz, hSt⟩
  · rcases hComp hjLt with ⟨v, hv, rfl⟩ | ⟨z, hz, hSt⟩
    · have huv : u < v := by
        by_contra hle; have hle' : v ≤ u := Nat.le_of_not_lt hle
        rcases Nat.eq_or_lt_of_le hle' with rfl | hlt'
        · omega
        · have := hMono hlt' hu; omega
      have hxu : fE.history[u]? = some x := (hAt hu).symm.trans hxi
      have hyv : fE.history[v]? = some y := (hAt hv).symm.trans hyj
      have hHBE : HB (extRingLaunch S.toExtRingSchema repairedExtVariant) fE.history p u v := by
        by_contra hNoHB
        exact extRingLaunch_drf S.toExtRingSchema σ₀ hInit.ringInit schedE fE runE
          ⟨u, v, x, y, p, k, k', m, m', huv, hxu, hyv, hax, hay, hwr, hna, hNoHB⟩
      have hNoDB := extRingLaunch_no_delivered_or_bump S σ₀ runE
      exact hnhb (hb_lift_stutter rfl (fun _ => rfl) hNoDB.1 hNoDB.2
        emb hMono hLt hAt hComp hHBE)
    · exact hNotStutter hyj hay (by rw [hz] at hyj; cases hyj; exact hSt)
  · exact hNotStutter hxi hax (by rw [hz] at hxi; cases hxi; exact hSt)

/-- UNSIGNED. `NoFault` for `memExtRingLaunch S repairedExtVariant` lifted directly from
`extRingLaunch_noFault` via the stuttering simulation. -/
theorem memExtRingLaunch_noFault (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀) :
    ∀ sched f,
      Run (memExtRingLaunch S repairedExtVariant)
        ((memExtRingLaunch S repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (memExtRingLaunch S repairedExtVariant) f := by
  intro sched f hRun hFault
  have slM := memExtRing_singleton S repairedExtVariant
  have hInv := slM.run_invariants hRun
  obtain ⟨schedE, fE, runE, hMemEq, hPendM, hPendE, hPC, _, _, _, _, _⟩ := memExtRing_sim S σ₀ hInit hRun
  have hNoNF := extRingLaunch_noFault S.toExtRingSchema σ₀ hInit.ringInit schedE fE runE
  rcases hFault with ⟨a, cur, hpcA, hNoStep, hNoBlk⟩ | ⟨o, ho, _⟩
  · cases cur with
    | ready pc =>
      exact hNoStep ⟨_, slM.step_segment hRun hpcA⟩
    | waiting h t k =>
      obtain ⟨hAct, rfl, hni⟩ := hInv.2.2.2 a h t k hpcA
      have hMatchA := hPC a
      have hAccLocal : ∀ ak rk reg off m, rk = a.rankOf →
          Event.AccessibleBy (memExtRingLaunch S repairedExtVariant).symm a
            (.access ak ⟨.global rk, reg, off⟩ m) := by
        intro ak rk reg off m hrk _ _ _ hm
        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        rcases hm with ⟨-, rfl, -⟩
        exact ⟨trivial, Or.inl hrk⟩
      have hNoIFM : ∀ p, ¬ InFlight f.trace p :=
        not_inFlight_of_no_initiate (by
          have hNoT : ∀ (u : Config (MemExtPC S.numTokens)) (cs : Schedule),
              Run (memExtRingLaunch S repairedExtVariant)
                ((memExtRingLaunch S repairedExtVariant).initial σ₀) cs u →
              ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u.trace := by
            intro u cs rU
            refine Run.induction_snoc (fun u => ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u.trace)
              (fun _ _ hm' => by simp [Launch.initial, Machine.trace] at hm')
              ?_ rU
            intro _ u0 _ _ prev0 ih0 st0 a0 tr0 hm'
            have hI0 := slM.run_invariants prev0
            cases st0 with
            | segment =>
              simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm'
              rcases hm' with hm' | hm'
              · exact ih0 a0 tr0 hm'
              · simp [Occurrence.event?] at hm'
            | @fire b0 h0 t0 k0 _ _ at0 _ hevs0 =>
              obtain ⟨-, rfl, hni0⟩ := hI0.2.2.2 b0 h0 t0 k0 at0
              cases hevs0 with
              | @cons _ _ _ _ _ _ _ _ _ _ _ _ hr0 =>
                cases hr0
                simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm'
                rcases hm' with hm' | hm'
                · exact ih0 a0 tr0 hm'
                · simp [Occurrence.event?] at hm'; exact hni0 tr0 hm'.2.symm
            | deliver hout0 _ _ _ _ _ _ => rw [hI0.1] at hout0; simp at hout0
          exact hNoT f sched hRun)
      have hK22K23 := extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ runE
      -- Case split on stutter vs non-stutter!
      cases a with
      | rank _ | cta _ | thread _ _ _ =>
        dsimp [MemExtCursorMatch] at hMatchA; rw [hpcA] at hMatchA; cases hMatchA.1
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => dsimp [MemExtCursorMatch] at hMatchA; rw [hpcA] at hMatchA; cases hMatchA.1
        | cons bx xs =>
          cases xs with
          | cons _ _ => dsimp [MemExtCursorMatch] at hMatchA; rw [hpcA] at hMatchA; cases hMatchA.1
          | nil =>
            dsimp only [MemExtCursorMatch] at hMatchA
            by_cases hCh : bx / 2 < S.numChannels
            · simp only [dif_pos hCh] at hMatchA
              by_cases hr : r < S.numRanks
              · simp only [dif_pos hr] at hMatchA
                by_cases hg : g < S.numRanks
                · simp only [dif_pos hg] at hMatchA
                  have hNonStutterNoFault : ∀ kE, fE.pc (.group ⟨r, [bx]⟩ g) = some (.waiting h [] kE) → False := by
                    intro kE hAtE
                    obtain ⟨-, -, hWaitW, hBumpF, -⟩ := hK22K23.2.2.1 (.group ⟨r, [bx]⟩ g) h [] kE hAtE
                    apply hNoNF
                    refine Or.inl ⟨.group ⟨r, [bx]⟩ g, .waiting h [] kE, hAtE, ?_, ?_⟩
                    · -- If `fE` could step `a`, `f` could take the exact same fire step!
                      rintro ⟨uE, stE⟩
                      cases stE with
                      | segment atR _ _ _ _ => rw [hAtE] at atR; cases atR
                      | @fire _ _ _ _ _ _ atW hOwnE hevsE =>
                        rw [hAtE] at atW; cases atW
                        cases hevsE with
                        | @cons _ _ memE pendE vE _ _ _ hAccE _ _ hfireE hrE =>
                          cases hrE
                          have hPendEqE : pendE = fE.pending := by
                            cases hfireE with
                            | initiate => exact absurd rfl (hni _)
                            | _ => rfl
                          have hFireM : Fire (memExtRingLaunch S repairedExtVariant) f.toMachine h memE f.pending vE := by
                            have hPendEq : pendE = f.pending := hPendEqE.trans (hPendE.trans hPendM.symm)
                            rw [← hPendEq]
                            exact fire_transport (l₁ := extRingLaunch S.toExtRingSchema repairedExtVariant)
                              (l₂ := memExtRingLaunch S repairedExtVariant) rfl
                              (m₁ := fE.toMachine) (m₂ := f.toMachine) hMemEq.symm (hPendE.trans hPendM.symm)
                              hni hWaitW (fun b hb => False.elim (hBumpF b (by rw [hb]; rfl))) hfireE
                          exact hNoStep ⟨_, slM.step_fire_singleton hRun hpcA hAccE hFireM⟩
                    · -- If `fE` is blocked at `h`, then `f` is ALSO blocked at `h`!
                      rintro ⟨hOwnB, hBlkE⟩
                      apply hNoBlk
                      refine ⟨hOwnB, ?_⟩
                      rcases hBlkE with ⟨pre, x, post, mid, vs, hEq, hFG, hBM⟩
                      cases pre with
                      | nil =>
                        simp only [List.nil_append, List.cons.injEq] at hEq
                        rcases hEq with ⟨rfl, rfl⟩
                        cases hFG
                        refine ⟨[], h, [], f.toMachine, [], rfl, .nil _, ?_⟩
                        rcases hBM with ⟨hAccB, _, hWhy⟩
                        refine ⟨hAccB, fun _ p _ _ => hNoIFM p, ?_⟩
                        rcases hWhy with hPF | ⟨c, cmp, n, m, act, hdat, hev, hcnt, hdis⟩
                        · simp [PendingFence, hPendE] at hPF
                        · refine Or.inr ⟨c, cmp, n, m, act, hdat, hev, ?_, hdis⟩
                          cases c with
                          | word q => simpa [Config.toMachine, Machine.count?, hMemEq] using hcnt
                          | _ =>
                            obtain ⟨q, hq⟩ := hWaitW _ cmp n m hev
                            cases hq
                      | cons _ pre' => cases pre' <;> simp at hEq
                  by_cases hEv : bx % 2 = 0
                  · simp only [if_pos hEv, hpcA] at hMatchA
                    rcases hMatchA with ⟨-, ⟨pc, hSt, hOk, hnx, -⟩ | ⟨_, kE, -, -, -, -, hAtE⟩⟩
                    · -- Stutter load ALWAYS fires (never faults)!
                      cases pc with
                      | sLdChStart =>
                        simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx
                        obtain ⟨rfl, -, -⟩ := hnx
                        exact hNoStep ⟨_, slM.step_fire_singleton hRun hpcA (hAccLocal _ _ _ _ _ rfl) (Fire.load _ _ _)⟩
                      | sLdChEnd _ =>
                        simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx
                        obtain ⟨rfl, -, -⟩ := hnx
                        exact hNoStep ⟨_, slM.step_fire_singleton hRun hpcA (hAccLocal _ _ _ _ _ rfl) (Fire.load _ _ _)⟩
                      | sScanTok idx routed =>
                        simp only [memExtSenderNext, dif_pos hOk.1, Next.emitGroup.injEq] at hnx
                        obtain ⟨rfl, -, -⟩ := hnx
                        exact hNoStep ⟨_, slM.step_fire_singleton hRun hpcA (hAccLocal _ _ _ _ _ rfl) (Fire.load _ _ _)⟩
                      | _ => simp [isStutterMemExtPC] at hSt
                    · exact hNonStutterNoFault kE hAtE
                  · simp only [if_neg hEv, hpcA] at hMatchA
                    rcases hMatchA with ⟨-, kE, -, hAtE⟩
                    exact hNonStutterNoFault kE hAtE
                · simp only [dif_neg hg] at hMatchA; rw [hpcA] at hMatchA; cases hMatchA.1
              · simp only [dif_neg hr] at hMatchA; rw [hpcA] at hMatchA; cases hMatchA.1
            · simp only [dif_neg hCh] at hMatchA; rw [hpcA] at hMatchA; cases hMatchA.1
  · rw [hPendM] at ho; simp at ho

/-- UNSIGNED. `Safe` for `memExtRingLaunch S repairedExtVariant`. -/
theorem memExtRingLaunch_safe (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀) :
    Safe (memExtRingLaunch S repairedExtVariant) σ₀ :=
  ⟨memExtRingLaunch_soundLaunch S repairedExtVariant,
   memExtRingLaunch_drf S σ₀ hInit,
   memExtRingLaunch_noFault S σ₀ hInit⟩

/-- Helper: given a reachable `memExtRingLaunch` state `s` matching `fE`, any single `extRingLaunch`
step `fE → fE'` can be simulated by 1–3 steps of `memExtRingLaunch` from `s` reaching `s'`
matching `fE'` (flushing 0–2 stuttering load steps first if needed). -/
private theorem memExtRing_replay_extStep (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀)
    {schedM : Schedule} {s : Config (MemExtPC S.numTokens)}
    (rM : Run (memExtRingLaunch S repairedExtVariant)
      ((memExtRingLaunch S repairedExtVariant).initial σ₀) schedM s)
    {schedE : Schedule} {fE fE' : Config ExtPC} {ch : Choice}
    (rE : Run (extRingLaunch S.toExtRingSchema repairedExtVariant)
      ((extRingLaunch S.toExtRingSchema repairedExtVariant).initial σ₀) schedE fE)
    (hMemEq : s.mem = fE.mem)
    (hPC : ∀ a, MemExtCursorMatch S repairedExtVariant a (s.pc a) (fE.pc a))
    (stE : step (extRingLaunch S.toExtRingSchema repairedExtVariant) fE ch fE') :
    ∃ (cs : Schedule) (s' : Config (MemExtPC S.numTokens)),
      Run (memExtRingLaunch S repairedExtVariant) s cs s' ∧
      s'.mem = fE'.mem ∧
      ∀ a, MemExtCursorMatch S repairedExtVariant a (s'.pc a) (fE'.pc a) := by
  let lM := memExtRingLaunch S repairedExtVariant
  let lE := extRingLaunch S.toExtRingSchema repairedExtVariant
  have slM := memExtRing_singleton S repairedExtVariant
  have hInvM := slM.run_invariants rM
  have hPendM : s.pending = [] := hInvM.1
  have hK22K23 := extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ rE
  have hPendE : fE.pending = [] := hK22K23.2.2.2
  have hFrameCh : ∀ (c : Fin S.numChannels) (sr dr : Fin S.numRanks),
      s.mem.cell (chPrefixAddr sr.val dr.val c.val) = .of .nat (S.toExtRingSchema.chEndVal c sr dr) := by
    intro c sr dr; rw [hMemEq, hK22K23.2.1 _ (Or.inl (by simp [chPrefixAddr]))]; exact hInit.chPrefix c sr dr
  have hFrameTok : ∀ (sr : Fin S.numRanks) (t : Fin S.numTokens) (dr : Fin S.numRanks),
      s.mem.cell (isTokenInRankAddr sr.val t.val dr.val) = .of .bool (S.tokenToRank sr t dr) := by
    intro sr t dr; rw [hMemEq, hK22K23.2.1 _ (Or.inr (Or.inl (by simp [isTokenInRankAddr])))]; exact hInit.isTok sr t dr
  have hNoIFM : ∀ (u : Config (MemExtPC S.numTokens)) (cs : Schedule),
      Run lM (lM.initial σ₀) cs u → ∀ p, ¬ InFlight u.trace p :=
    fun u cs rU => not_inFlight_of_no_initiate (by
      have hNoT : ∀ (u0 : Config (MemExtPC S.numTokens)) (cs0 : Schedule),
          Run lM (lM.initial σ₀) cs0 u0 → ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u0.trace := by
        intro u0 cs0 rU0
        refine Run.induction_snoc (fun u0 => ∀ a0 tr0, (a0, Event.initiate tr0) ∉ u0.trace)
          (fun _ _ hm' => by simp [Launch.initial, Machine.trace] at hm')
          ?_ rU0
        intro _ u1 _ _ prev1 ih1 st1 a0 tr0 hm'
        have hI1 := slM.run_invariants prev1
        cases st1 with
        | segment =>
          simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm'
          rcases hm' with hm' | hm'
          · exact ih1 a0 tr0 hm'
          · simp [Occurrence.event?] at hm'
        | @fire b0 h0 t0 k0 _ _ at0 _ hevs0 =>
          obtain ⟨-, rfl, hni0⟩ := hI1.2.2.2 b0 h0 t0 k0 at0
          cases hevs0 with
          | @cons _ _ _ _ _ _ _ _ _ _ _ _ hr0 =>
            cases hr0
            simp only [Machine.trace, List.filterMap_append, List.mem_append] at hm'
            rcases hm' with hm' | hm'
            · exact ih1 a0 tr0 hm'
            · simp [Occurrence.event?] at hm'; exact hni0 tr0 hm'.2.symm
        | deliver hout0 _ _ _ _ _ _ => rw [hI1.1] at hout0; simp at hout0
      exact hNoT u cs rU)
  cases stE with
  | @segment a rpc segE memE atE hcodeE _ _ hsuccE =>
    have hsegE : segE = ⟨a, some, fun _ => ∅, fun _ => ∅⟩ := by
      simp [extRingLaunch, extRingProgram] at hcodeE; exact hcodeE
    subst hsegE; simp at hsuccE; subst hsuccE
    have hMatchA := hPC a
    cases a with
    | rank _ | cta _ | thread _ _ _ =>
      dsimp [MemExtCursorMatch] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => dsimp [MemExtCursorMatch] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
      | cons bx xs =>
        cases xs with
        | cons _ _ => dsimp [MemExtCursorMatch] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
        | nil =>
          dsimp only [MemExtCursorMatch] at hMatchA
          by_cases hCh : bx / 2 < S.numChannels
          · simp only [dif_pos hCh] at hMatchA
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at hMatchA
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at hMatchA
                let a : Agent := .group ⟨r, [bx]⟩ g
                let cFin : Fin S.numChannels := ⟨bx / 2, hCh⟩
                let sFin : Fin S.numRanks := ⟨r, hr⟩
                let dFin : Fin S.numRanks := ⟨g, hg⟩
                have hChE : bx / 2 < S.toExtRingSchema.numChannels := hCh
                have hrE : r < S.toExtRingSchema.numRanks := hr
                have hgE : g < S.toExtRingSchema.numRanks := hg
                by_cases hEv : bx % 2 = 0
                · simp only [if_pos hEv] at hMatchA
                  -- Helper: once `a` is at a non-stutter `ready pc` matching `rpc`, take 1 `segment` step!
                  have hDoNonStutter : ∀ (u : Config (MemExtPC S.numTokens)) (pc : MemExtPC S.numTokens),
                      u.mem = fE.mem → u.pc a = some (.ready pc) →
                      (∀ b, b ≠ a → MemExtCursorMatch S repairedExtVariant b (u.pc b) (fE.pc b)) →
                      MemExtSenderPCOk S cFin sFin dFin pc →
                      isStutterMemExtPC pc = Bool.false →
                      eraseMemExtPC pc = rpc →
                      ∃ s', step lM u (.agent a) s' ∧ s'.mem = fE.mem ∧
                        ∀ b, MemExtCursorMatch S repairedExtVariant b (s'.pc b)
                          (Function.update fE.pc a (((lE.program a).next rpc fE.mem).cursor) b) := by
                    intro u pc huMem huAt huOther hOk hNS hEr
                    subst hEr
                    have stM : step lM u (.agent a)
                        { u with
                          history := u.history ++ [.segment a ∅ ∅],
                          pc := Function.update u.pc a (((lM.program a).next pc u.mem).cursor) } :=
                      step.segment (seg := idleSegment a) huAt rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
                    refine ⟨_, stM, huMem, fun b => ?_⟩
                    by_cases hba : b = a
                    · subst hba
                      simp only [Function.update_self]
                      rcases memExtSenderNext_nonstutter_match S repairedExtVariant cFin sFin dFin a pc hOk hNS with
                        ⟨hnxM, hnxE⟩ | ⟨h, kM, kE, hnxM, hnxE, _⟩
                      · have hNxM' : (lM.program a).next pc u.mem = .finish := by
                          simp only [lM, memExtRingLaunch, memExtRingProgram, a, dif_pos hCh, if_pos hEv, dif_pos hr, dif_pos hg]
                          exact hnxM
                        have hNxE' : (lE.program a).next (eraseMemExtPC pc) fE.mem = .finish := by
                          simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_pos hEv, dif_pos hrE, dif_pos hgE]
                          exact hnxE
                        rw [hNxM', hNxE']
                        simp [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg, Next.cursor]
                      · have hNxM' : (lM.program a).next pc u.mem = .emitGroup h [] kM := by
                          simp only [lM, memExtRingLaunch, memExtRingProgram, a, dif_pos hCh, if_pos hEv, dif_pos hr, dif_pos hg]
                          exact hnxM
                        have hNxE' : (lE.program a).next (eraseMemExtPC pc) fE.mem = .emitGroup h [] kE := by
                          simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_pos hEv, dif_pos hrE, dif_pos hgE]
                          exact hnxE
                        rw [hNxM', hNxE']
                        simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg, if_pos hEv, Next.cursor]
                        exact ⟨trivial, Or.inr ⟨pc, kE, hNS, hOk, hnxM, hnxE, rfl⟩⟩
                    · simp only [Function.update_of_ne hba]; exact huOther b hba
                  -- Helper: from stutter `waiting h [] k` of `pc`, fire the `.plain` load to reach non-stutter `ready pc'`!
                  have hFireStutter : ∀ (u : Config (MemExtPC S.numTokens)) (csU : Schedule)
                      (rU : Run lM (lM.initial σ₀) csU u) (pc : MemExtPC S.numTokens)
                      (h : Emission) (k : List (Option MemCell) → MemExtPC S.numTokens),
                      u.mem = fE.mem → u.pending = [] → u.pc a = some (.waiting h [] k) →
                      isStutterMemExtPC pc = Bool.true →
                      MemExtSenderPCOk S cFin sFin dFin pc →
                      memExtSenderNext S repairedExtVariant cFin sFin dFin a pc = .emitGroup h [] k →
                      ∃ u' pc', step lM u (.agent a) u' ∧ u'.mem = fE.mem ∧ u'.pc a = some (.ready pc') ∧
                        (∀ b, b ≠ a → u'.pc b = u.pc b) ∧
                        MemExtSenderPCOk S cFin sFin dFin pc' ∧
                        isStutterMemExtPC pc' = Bool.false ∧
                        eraseMemExtPC pc' = eraseMemExtPC pc := by
                    intro u csU rU pc h k huMem huPend huAt hSt hOk hnx
                    have hFrameChU : ∀ c' : Fin S.numChannels,
                        u.mem.cell (chPrefixAddr sFin.val dFin.val c'.val) = .of .nat (S.toExtRingSchema.chEndVal c' sFin dFin) := by
                      intro c'; rw [huMem, ← hMemEq]; exact hFrameCh c' sFin dFin
                    have hFrameTokU : ∀ t : Fin S.numTokens,
                        u.mem.cell (isTokenInRankAddr sFin.val t.val dFin.val) = .of .bool (S.tokenToRank sFin t dFin) := by
                      intro t; rw [huMem, ← hMemEq]; exact hFrameTok sFin t dFin
                    cases pc with
                    | sLdChStart =>
                      simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx
                      obtain ⟨rfl, -, rfl⟩ := hnx
                      have hStep : step lM u (.agent a)
                          { mem := u.mem, history := u.history ++ [.issued a _], pending := u.pending,
                            pc := Function.update u.pc a (some (.ready (.sStStartOff (readNatLoad [some (u.mem.cell (chPrefixAddr sFin.val dFin.val (cFin.val - 1)))])))) } :=
                        step.fire huAt (fun x hx => by simp at hx; subst hx; exact agent_within_self a)
                          (FireGroup.cons (fun _ p _ hm => by
                            simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
                            rcases hm with ⟨-, rfl, -⟩
                            exact ⟨trivial, Or.inl rfl⟩)
                            (fun _ p _ _ => hNoIFM u csU rU p) (by simp [PendingFence, huPend])
                            (Fire.load _ _ _) (FireGroup.nil _))
                      refine ⟨_, _, hStep, huMem, Function.update_self _ _ _, fun b hba => Function.update_of_ne hba _ _, ?_, rfl, rfl⟩
                      dsimp only [MemExtSenderPCOk]
                      rw [hFrameChU ⟨cFin.val - 1, by omega⟩, readNatLoad_of_nat, S.chStart_succ cFin hOk sFin dFin]
                    | sLdChEnd chStart =>
                      simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx
                      obtain ⟨rfl, -, rfl⟩ := hnx
                      have hStep : step lM u (.agent a)
                          { mem := u.mem, history := u.history ++ [.issued a _], pending := u.pending,
                            pc := Function.update u.pc a (some (.ready (.sStEndOff chStart (readNatLoad [some (u.mem.cell (chPrefixAddr sFin.val dFin.val cFin.val))])))) } :=
                        step.fire huAt (fun x hx => by simp at hx; subst hx; exact agent_within_self a)
                          (FireGroup.cons (fun _ p _ hm => by
                            simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
                            rcases hm with ⟨-, rfl, -⟩
                            exact ⟨trivial, Or.inl rfl⟩)
                            (fun _ p _ _ => hNoIFM u csU rU p) (by simp [PendingFence, huPend])
                            (Fire.load _ _ _) (FireGroup.nil _))
                      refine ⟨_, _, hStep, huMem, Function.update_self _ _ _, fun b hba => Function.update_of_ne hba _ _, ?_, rfl, rfl⟩
                      dsimp only [MemExtSenderPCOk]
                      rw [hFrameChU cFin, readNatLoad_of_nat]; exact ⟨hOk, rfl⟩
                    | sScanTok idx routed =>
                      have hIdx : idx < (S.chSliceTokens cFin).length := hOk.1
                      have hOk2 : routed = ((S.chSliceTokens cFin).take idx).filter (fun t => S.tokenToRank sFin t dFin) := hOk.2
                      rw [memExtSenderNext, dif_pos hIdx] at hnx
                      simp only [Next.emitGroup.injEq] at hnx
                      obtain ⟨rfl, -, rfl⟩ := hnx
                      let tok := (S.chSliceTokens cFin)[idx]'hIdx
                      have hStep : step lM u (.agent a)
                          { mem := u.mem, history := u.history ++ [.issued a _], pending := u.pending,
                            pc := Function.update u.pc a (some (.ready _)) } :=
                        step.fire huAt (fun x hx => by simp at hx; subst hx; exact agent_within_self a)
                          (FireGroup.cons (fun _ p _ hm => by
                            simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
                            rcases hm with ⟨-, rfl, -⟩
                            exact ⟨trivial, Or.inl rfl⟩)
                            (fun _ p _ _ => hNoIFM u csU rU p) (by simp [PendingFence, huPend])
                            (Fire.load _ _ _) (FireGroup.nil _))
                      have hTakeSucc : ((S.chSliceTokens cFin).take (idx + 1)).filter (fun t => S.tokenToRank sFin t dFin) =
                          routed ++ (if S.tokenToRank sFin tok dFin then [tok] else []) := by
                        rw [List.take_succ_eq_append_getElem hIdx, List.filter_append, ← hOk2]
                        dsimp only [tok]
                        cases h : S.tokenToRank sFin ((S.chSliceTokens cFin)[idx]'hIdx) dFin <;> simp [h]
                      have hSH := S.sendHeadVal_eq cFin sFin dFin idx hIdx
                      dsimp only at hSH
                      have hLenEq : (((S.chSliceTokens cFin).take idx).filter (fun t => S.tokenToRank sFin t dFin)).length =
                          routed.length := congrArg List.length hOk2.symm
                      rw [hLenEq] at hSH
                      refine ⟨_, _, hStep, huMem, Function.update_self _ _ _, fun b hba => Function.update_of_ne hba _ _, ?_, ?_, ?_⟩
                      · rw [hFrameTokU tok, show readBoolLoad [some (.of .bool (S.tokenToRank sFin tok dFin))] =
                          S.tokenToRank sFin tok dFin by simp [readBoolLoad, MemCell.readAs_of_same]]
                        cases hb : S.tokenToRank sFin tok dFin
                        · simp only [Bool.false_eq_true, ↓reduceIte, MemExtSenderPCOk]
                          exact ⟨hIdx, by rw [hTakeSucc, hb]; simp, by rw [hSH, hb]; simp⟩
                        · simp only [↓reduceIte, MemExtSenderPCOk]
                          exact ⟨hIdx, by rw [hTakeSucc, hb]; simp [tok], by rw [hSH, hb]; simp⟩
                      · cases hb : readBoolLoad [some (u.mem.cell (isTokenInRankAddr sFin.val tok.val dFin.val))] <;> simp [isStutterMemExtPC]
                      · cases hb : readBoolLoad [some (u.mem.cell (isTokenInRankAddr sFin.val tok.val dFin.val))] <;> simp [eraseMemExtPC]
                    | _ => simp [isStutterMemExtPC] at hSt
                  cases hpcM : s.pc a with
                  | none => rw [hpcM] at hMatchA; rw [atE] at hMatchA; cases hMatchA
                  | some curM =>
                    cases curM with
                    | ready pc =>
                      rw [hpcM] at hMatchA
                      rcases hMatchA with ⟨hOk, hAtE'⟩
                      rw [atE] at hAtE'; cases hAtE'
                      by_cases hSt : isStutterMemExtPC pc = Bool.true
                      · -- 3 steps: stutter segment → stutter fire → non-stutter segment!
                        have hEmit : ∃ h k, memExtSenderNext S repairedExtVariant cFin sFin dFin a pc = .emitGroup h [] k := by
                          cases pc with
                          | sLdChStart => exact ⟨_, _, rfl⟩
                          | sLdChEnd _ => exact ⟨_, _, rfl⟩
                          | sScanTok idx _ =>
                            have hIdx : idx < (S.chSliceTokens cFin).length := hOk.1
                            simp only [memExtSenderNext, dif_pos hIdx]
                            exact ⟨_, _, rfl⟩
                          | _ => simp [isStutterMemExtPC] at hSt
                        obtain ⟨h, k, hnx⟩ := hEmit
                        have hNxM : (lM.program a).next pc s.mem = .emitGroup h [] k := by
                          simp only [lM, memExtRingLaunch, memExtRingProgram, a, dif_pos hCh, if_pos hEv, dif_pos hr, dif_pos hg]
                          exact hnx
                        let s1 : Config (MemExtPC S.numTokens) :=
                          { s with history := s.history ++ [Occurrence.segment a ∅ ∅],
                                   pc := Function.update s.pc a (some (.waiting h [] k)) }
                        have st1 : step lM s (.agent a) s1 := by
                          have st0 := step.segment (l := lM) (seg := idleSegment a) hpcM rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
                          simpa [s1, idleSegment, hNxM, Next.cursor] using st0
                        have r1 : Run lM (lM.initial σ₀) (schedM ++ [.agent a]) s1 :=
                          Run.trans rM (.cons st1 (.nil _))
                        obtain ⟨s2, pc', st2, hs2Mem, hs2At, hs2Other, hOk', hNS', hEr'⟩ :=
                          hFireStutter s1 (schedM ++ [.agent a]) r1 pc h k hMemEq hPendM (by simp [s1]) hSt hOk hnx
                        obtain ⟨s3, st3, hs3Mem, hs3PC⟩ :=
                          hDoNonStutter s2 pc' hs2Mem hs2At (fun b hba => by
                            rw [hs2Other b hba]; simp only [s1, Function.update_of_ne hba]; exact hPC b) hOk' hNS' hEr'
                        exact ⟨[.agent a, .agent a, .agent a], s3, .cons st1 (.cons st2 (.cons st3 (.nil _))), hs3Mem, hs3PC⟩
                      · have hNS : isStutterMemExtPC pc = Bool.false := by
                          cases hb : isStutterMemExtPC pc
                          · rfl
                          · exact absurd hb hSt
                        obtain ⟨s1, st1, hs1Mem, hs1PC⟩ :=
                          hDoNonStutter s pc hMemEq hpcM (fun b _ => hPC b) hOk hNS rfl
                        exact ⟨[.agent a], s1, .cons st1 (.nil _), hs1Mem, hs1PC⟩
                    | waiting h t k =>
                      rw [hpcM] at hMatchA
                      rcases hMatchA with ⟨rfl, ⟨pc, hSt, hOk, hnx, hAtE'⟩ | ⟨_, _, -, -, -, -, hAtE'⟩⟩
                      · rw [atE] at hAtE'; cases hAtE'
                        obtain ⟨s1, pc', st1, hs1Mem, hs1At, hs1Other, hOk', hNS', hEr'⟩ :=
                          hFireStutter s schedM rM pc h k hMemEq hPendM hpcM hSt hOk hnx
                        obtain ⟨s2, st2, hs2Mem, hs2PC⟩ :=
                          hDoNonStutter s1 pc' hs1Mem hs1At (fun b hba => by
                            rw [hs1Other b hba]; exact hPC b) hOk' hNS' hEr'
                        exact ⟨[.agent a, .agent a], s2, .cons st1 (.cons st2 (.nil _)), hs2Mem, hs2PC⟩
                      · rw [atE] at hAtE'; cases hAtE'
                · -- Receiver segment: 1 step!
                  simp only [if_neg hEv] at hMatchA
                  cases hpcM : s.pc a with
                  | none => rw [hpcM] at hMatchA; rw [atE] at hMatchA; cases hMatchA
                  | some curM =>
                    cases curM with
                    | waiting _ _ _ => rw [hpcM] at hMatchA; obtain ⟨-, _, -, hAtE'⟩ := hMatchA; rw [atE] at hAtE'; cases hAtE'
                    | ready pc =>
                      rw [hpcM] at hMatchA
                      rcases hMatchA with ⟨rpc', rfl, hAtE'⟩
                      rw [atE] at hAtE'; cases hAtE'
                      have stM : step lM s (.agent a)
                          { s with history := s.history ++ [.segment a ∅ ∅],
                                   pc := Function.update s.pc a (((lM.program a).next (.rExt rpc) s.mem).cursor) } :=
                        step.segment (seg := idleSegment a) hpcM rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
                      refine ⟨[.agent a], _, .cons stM (.nil _), hMemEq, fun b => ?_⟩
                      by_cases hba : b = a
                      · subst hba
                        simp only [Function.update_self]
                        cases hnxE : extRecvNext S.toExtRingSchema repairedExtVariant cFin dFin sFin a rpc with
                        | finish =>
                          have hNxM' : (lM.program a).next (.rExt rpc) s.mem = .finish := by
                            simp only [lM, memExtRingLaunch, memExtRingProgram, a, dif_pos hCh, if_neg hEv, dif_pos hr, dif_pos hg]
                            change mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant cFin dFin sFin a rpc) = .finish
                            rw [hnxE]; rfl
                          have hNxE' : (lE.program a).next rpc fE.mem = .finish := by
                            simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_neg hEv, dif_pos hrE, dif_pos hgE]
                            exact hnxE
                          rw [hNxM', hNxE']
                          simp [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg, Next.cursor]
                        | emitGroup h t kE =>
                          have hNxE' : (lE.program a).next rpc fE.mem = .emitGroup h t kE := by
                            simp only [lE, extRingLaunch, extRingProgram, a, dif_pos hChE, if_neg hEv, dif_pos hrE, dif_pos hgE]
                            exact hnxE
                          have ht : t = [] :=
                            (extRingProgram_emit_props S repairedExtVariant a rpc fE.mem h t kE hNxE').1
                          subst ht
                          have hNxM' : (lM.program a).next (.rExt rpc) s.mem = .emitGroup h [] (fun vs => .rExt (kE vs)) := by
                            simp only [lM, memExtRingLaunch, memExtRingProgram, a, dif_pos hCh, if_neg hEv, dif_pos hr, dif_pos hg]
                            change mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant cFin dFin sFin a rpc) = _
                            rw [hnxE]; rfl
                          rw [hNxM', hNxE']
                          simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg, if_neg hEv, Next.cursor]
                          exact ⟨trivial, kE, rfl, Function.update_self _ _ _⟩
                      · have hba' : b ≠ .group ⟨r, [bx]⟩ g := hba
                        simp only [Function.update_of_ne hba, Function.update_of_ne hba']; exact hPC b
              · simp only [dif_neg hg] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
            · simp only [dif_neg hr] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
          · simp only [dif_neg hCh] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
  | @fire a h t kE finalE valsE atE hOwnE hevsE =>
    obtain ⟨rfl, hniE, hWaitWE, hBumpFE, -⟩ := hK22K23.2.2.1 a h t kE atE
    cases hevsE with
    | @cons _ _ memE pendE vE _ _ _ hAccE _ _ hfireE hrE =>
      cases hrE
      have hPendEqE : pendE = fE.pending := by
        cases hfireE with
        | initiate => exact absurd rfl (hniE _)
        | _ => rfl
      subst hPendEqE
      have hFireM : Fire lM s.toMachine h memE s.pending vE := by
        have hF := fire_transport (l₁ := lE) (l₂ := lM) rfl
          (m₁ := fE.toMachine) (m₂ := s.toMachine) hMemEq.symm (hPendE.trans hPendM.symm)
          hniE hWaitWE (fun b hb => False.elim (hBumpFE b (by rw [hb]; rfl))) hfireE
        rwa [hPendE, ← hPendM] at hF
      have hMatchA := hPC a
      cases a with
      | rank _ | cta _ | thread _ _ _ =>
        dsimp [MemExtCursorMatch] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => dsimp [MemExtCursorMatch] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
        | cons bx xs =>
          cases xs with
          | cons _ _ => dsimp [MemExtCursorMatch] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
          | nil =>
            dsimp only [MemExtCursorMatch] at hMatchA
            by_cases hCh : bx / 2 < S.numChannels
            · simp only [dif_pos hCh] at hMatchA
              by_cases hr : r < S.numRanks
              · simp only [dif_pos hr] at hMatchA
                by_cases hg : g < S.numRanks
                · simp only [dif_pos hg] at hMatchA
                  let a : Agent := .group ⟨r, [bx]⟩ g
                  let cFin : Fin S.numChannels := ⟨bx / 2, hCh⟩
                  let sFin : Fin S.numRanks := ⟨r, hr⟩
                  let dFin : Fin S.numRanks := ⟨g, hg⟩
                  by_cases hEv : bx % 2 = 0
                  · simp only [if_pos hEv] at hMatchA
                    cases hpcM : s.pc a with
                    | none => rw [hpcM] at hMatchA; rw [atE] at hMatchA; cases hMatchA
                    | some curM =>
                      cases curM with
                      | ready _ => rw [hpcM] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
                      | waiting hM tM kM =>
                        rw [hpcM] at hMatchA
                        rcases hMatchA with ⟨rfl, ⟨_, -, -, -, hAtE'⟩ | ⟨pc, kE', hNS, hOk, hnxM, hnxE, hAtE'⟩⟩
                        · rw [atE] at hAtE'; cases hAtE'
                        · rw [atE] at hAtE'; cases hAtE'
                          have stM : step lM s (.agent a)
                              { mem := memE, history := s.history ++ [.issued a h], pending := s.pending,
                                pc := Function.update s.pc a (some (.ready (kM [vE]))) } :=
                            step.fire hpcM hOwnE
                              (FireGroup.cons hAccE (fun _ p _ _ => hNoIFM s schedM rM p)
                                (by simp [PendingFence, hPendM]) hFireM (FireGroup.nil _))
                          rcases memExtSenderNext_nonstutter_match S repairedExtVariant cFin sFin dFin a pc hOk hNS with
                            ⟨hnxF, _⟩ | ⟨h', kM', kE'', hnxM', hnxE', hkMatch⟩
                          · rw [hnxM] at hnxF; cases hnxF
                          · rw [hnxM] at hnxM'; cases hnxM'
                            rw [hnxE] at hnxE'; cases hnxE'
                            refine ⟨[.agent a], _, .cons stM (.nil _), rfl, fun b => ?_⟩
                            by_cases hba : b = a
                            · subst hba
                              simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                                if_pos hEv, Function.update_self]
                              exact ⟨(hkMatch [vE]).1, congrArg (fun x => some (Cursor.ready x)) (hkMatch [vE]).2.symm⟩
                            · have hba' : b ≠ .group ⟨r, [bx]⟩ g := hba
                              simp only [Function.update_of_ne hba, Function.update_of_ne hba']; exact hPC b
                  · simp only [if_neg hEv] at hMatchA
                    cases hpcM : s.pc a with
                    | none => rw [hpcM] at hMatchA; rw [atE] at hMatchA; cases hMatchA
                    | some curM =>
                      cases curM with
                      | ready _ => rw [hpcM] at hMatchA; obtain ⟨_, _, hAtE'⟩ := hMatchA; rw [atE] at hAtE'; cases hAtE'
                      | waiting hM tM kM =>
                        rw [hpcM] at hMatchA
                        rcases hMatchA with ⟨rfl, kE', rfl, hAtE'⟩
                        rw [atE] at hAtE'; cases hAtE'
                        have stM : step lM s (.agent a)
                            { mem := memE, history := s.history ++ [.issued a h], pending := s.pending,
                              pc := Function.update s.pc a (some (.ready (.rExt (kE [vE])))) } :=
                          step.fire hpcM hOwnE
                            (FireGroup.cons hAccE (fun _ p _ _ => hNoIFM s schedM rM p)
                              (by simp [PendingFence, hPendM]) hFireM (FireGroup.nil _))
                        refine ⟨[.agent a], _, .cons stM (.nil _), rfl, fun b => ?_⟩
                        by_cases hba : b = a
                        · subst hba
                          simp only [a, MemExtCursorMatch, dif_pos hCh, dif_pos hr, dif_pos hg,
                            if_neg hEv, Function.update_self]
                          exact ⟨kE [vE], rfl, rfl⟩
                        · have hba' : b ≠ .group ⟨r, [bx]⟩ g := hba
                          simp only [Function.update_of_ne hba, Function.update_of_ne hba']; exact hPC b
                · simp only [dif_neg hg] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
              · simp only [dif_neg hr] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
            · simp only [dif_neg hCh] at hMatchA; rw [atE] at hMatchA; cases hMatchA.2
  | deliver houtE _ _ _ _ _ _ => rw [hPendE] at houtE; simp at houtE

/-- UNSIGNED. `CanCompleteFromEveryPrefix` for `memExtRingLaunch S repairedExtVariant`. -/
theorem memExtRingLaunch_canComplete (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀) :
    CanCompleteFromEveryPrefix (memExtRingLaunch S repairedExtVariant) σ₀ := by
  intro sched s hRun
  obtain ⟨schedE, fE, runE, hMemEq, hPendM, _, hPC, _, _, _, _, _⟩ := memExtRing_sim S σ₀ hInit hRun
  obtain ⟨tailE, gE, rTailE, hCompE⟩ := extRingLaunch_canComplete S.toExtRingSchema σ₀ hInit.ringInit schedE fE runE
  -- Replay `rTailE` step-by-step on `memExtRingLaunch`!
  have hReplay : ∀ (csE : Schedule) (uE gE : Config ExtPC)
      (rU : Run (extRingLaunch S.toExtRingSchema repairedExtVariant)
        ((extRingLaunch S.toExtRingSchema repairedExtVariant).initial σ₀) csE uE)
      (tail : Schedule)
      (rT : Run (extRingLaunch S.toExtRingSchema repairedExtVariant) uE tail gE)
      (csM : Schedule) (uM : Config (MemExtPC S.numTokens))
      (rM : Run (memExtRingLaunch S repairedExtVariant)
        ((memExtRingLaunch S repairedExtVariant).initial σ₀) csM uM),
      uM.mem = uE.mem →
      (∀ a, MemExtCursorMatch S repairedExtVariant a (uM.pc a) (uE.pc a)) →
      Complete gE →
      ∃ rest gM, Run (memExtRingLaunch S repairedExtVariant) uM rest gM ∧ Complete gM := by
    intro csE uE gE rU tail rT
    induction rT generalizing csE with
    | nil uE =>
      intro csM uM rM _ hPCM hCompU
      have hPendU := (memExtRing_singleton S repairedExtVariant).run_invariants rM |>.1
      refine ⟨[], uM, .nil _, fun a => ?_, by rw [hPendU]; simp⟩
      have hDoneE := hCompU.1 a
      have hMA := hPCM a
      cases a with
      | rank _ | cta _ | thread _ _ _ => dsimp [MemExtCursorMatch] at hMA; exact hMA.1
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => dsimp [MemExtCursorMatch] at hMA; exact hMA.1
        | cons bx xs =>
          cases xs with
          | cons _ _ => dsimp [MemExtCursorMatch] at hMA; exact hMA.1
          | nil =>
            dsimp only [MemExtCursorMatch] at hMA
            split_ifs at hMA
            · cases hpcM : uM.pc (.group ⟨r, [bx]⟩ g) with
              | none => rfl
              | some cur =>
                cases cur with
                | ready _ => rw [hpcM] at hMA; rw [hDoneE] at hMA; cases hMA.2
                | waiting _ _ _ =>
                  rw [hpcM] at hMA
                  rcases hMA with ⟨-, ⟨_, -, -, -, hE⟩ | ⟨_, _, -, -, -, -, hE⟩⟩ <;>
                    (rw [hDoneE] at hE; cases hE)
            · cases hpcM : uM.pc (.group ⟨r, [bx]⟩ g) with
              | none => rfl
              | some cur =>
                cases cur with
                | ready _ => rw [hpcM] at hMA; obtain ⟨_, _, hE⟩ := hMA; rw [hDoneE] at hE; cases hE
                | waiting _ _ _ => rw [hpcM] at hMA; obtain ⟨-, _, -, hE⟩ := hMA; rw [hDoneE] at hE; cases hE
            · exact hMA.1
            · exact hMA.1
            · exact hMA.1
    | @cons uE uE' gE ch restE stE _ ih =>
      intro csM uM rM huMem huPC hCompG
      obtain ⟨cs1, uM', r1, huMem', huPC'⟩ :=
        memExtRing_replay_extStep S σ₀ hInit rM rU huMem huPC stE
      obtain ⟨cs2, gM, r2, hCompM⟩ :=
        ih (csE ++ [ch]) (Run.trans rU (.cons stE (.nil _))) (csM ++ cs1) uM' (Run.trans rM r1) huMem' huPC' hCompG
      exact ⟨cs1 ++ cs2, gM, Run.trans r1 r2, hCompM⟩
  exact hReplay schedE fE gE runE tailE rTailE sched s hRun hMemEq hPC hCompE

/-- UNSIGNED. `Completes` for `memExtRingLaunch S repairedExtVariant`. -/
theorem memExtRingLaunch_completes (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀) :
    Completes (memExtRingLaunch S repairedExtVariant) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ := memExtRingLaunch_canComplete S σ₀ hInit [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, memExtRingLaunch_drf S σ₀ hInit sched f hRun⟩

/-- Exact postcondition of `memExtRingLaunch S repairedExtVariant`: every clause of `ExtRingPost`
(transferred verbatim via identical final memory!) PLUS `numRanks`, `chStartOff`/`chEndOff`,
and frame preservation of `channel_prefix_matrix`, `is_token_in_rank`, and non-global (CTA-shared)
cells. -/
def MemExtRingPost (S : MemExtRingSchema) (σ₀ : DistState) (f : Config (MemExtPC S.numTokens)) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ k, k < S.chRouteLen ch s d → ∀ fld : Fin S.numFields,
    f.mem.cell (S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + k) fld) = S.itemVal ch s d k fld) ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (S.chStartVal ch s d)) ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ t ∈ S.chSliceTokens ch,
    f.mem.cell (chSendHeadAddr s.val t.val d.val) = .of .int (S.sendHeadVal ch s t d)) ∧
  (∀ s d : Fin S.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (S.rankPrefixVal s d)) ∧
  (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    f.mem.cell (chTailAddr ch.val s.val d.val) = .of .nat (S.chRouteLen ch s d) ∧
    f.mem.cell (chHeadAddr ch.val s.val d.val) = .of .nat (S.chRouteLen ch s d)) ∧
  (∀ p, ¬ IsExtMetaAddr p →
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ sl fld, p ≠ S.slotAddr ch.val s.val d.val sl fld) →
    (∀ ch : Fin S.numChannels, ∀ s d : Fin S.numRanks, ∀ r (_ : r < S.chRouteLen ch s d) fld,
      p ≠ S.outAddr d.val (S.rankOffsetVal s d + S.chStartVal ch s d + r) fld) →
    f.mem.cell p = σ₀.cell p) ∧
  (∀ c : Fin S.numChannels, ∀ s d : Fin S.numRanks,
    f.mem.cell (chPrefixAddr s.val d.val c.val) = σ₀.cell (chPrefixAddr s.val d.val c.val)) ∧
  (∀ s : Fin S.numRanks, ∀ t : Fin S.numTokens, ∀ d : Fin S.numRanks,
    f.mem.cell (isTokenInRankAddr s.val t.val d.val) = σ₀.cell (isTokenInRankAddr s.val t.val d.val)) ∧
  (∀ p, (∀ r, p.space ≠ .global r) → f.mem.cell p = σ₀.cell p)

/-- UNSIGNED. `ImplementsAll` for `memExtRingLaunch S repairedExtVariant`. -/
theorem memExtRingLaunch_implementsAll (S : MemExtRingSchema) (σ₀ : DistState)
    (hInit : MemExtRingInit S σ₀) :
    ImplementsAll (memExtRingLaunch S repairedExtVariant) σ₀ (MemExtRingPost S σ₀) := by
  refine ⟨memExtRingLaunch_safe S σ₀ hInit, ?_⟩
  intro sched f hRun hComp
  have hNR := ((memExtRing_singleton S repairedExtVariant).run_invariants hRun).2.1
  obtain ⟨schedE, fE, runE, hMemEq, _, hPendE, hPC, _, _, _, _, _⟩ := memExtRing_sim S σ₀ hInit hRun
  have hCompE : Complete fE := by
    refine ⟨fun a => ?_, by rw [hPendE]; simp⟩
    have hDoneM := hComp.1 a
    have hMA := hPC a
    cases a with
    | rank _ | cta _ | thread _ _ _ => dsimp [MemExtCursorMatch] at hMA; exact hMA.2
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => dsimp [MemExtCursorMatch] at hMA; exact hMA.2
      | cons bx xs =>
        cases xs with
        | cons _ _ => dsimp [MemExtCursorMatch] at hMA; exact hMA.2
        | nil =>
          dsimp only [MemExtCursorMatch] at hMA
          split_ifs at hMA <;> simp only [hDoneM] at hMA
          · exact hMA
          · exact hMA
          · exact hMA.2
          · exact hMA.2
          · exact hMA.2
  have hPostE := (extRingLaunch_implementsAll S.toExtRingSchema σ₀ hInit.ringInit).2 schedE fE runE hCompE
  rcases hPostE with ⟨hOut, hRCO, hSH, hRP, hDrain, hFrame⟩
  have hK22K23 := (extRingLaunch_never_writes_k22k23 S repairedExtVariant σ₀ runE).2.1
  refine ⟨hNR, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro ch s d k hk fld; rw [hMemEq]; exact hOut ch s d k hk fld
  · intro ch s d; rw [hMemEq]; exact hRCO ch s d
  · intro ch s d t ht; rw [hMemEq]; exact hSH ch s d t ht
  · intro s d; rw [hMemEq]; exact hRP s d
  · intro ch s d; rw [hMemEq]; exact hDrain ch s d
  · intro p hNM hNS hNO; rw [hMemEq]; exact hFrame p hNM hNS hNO
  · intro c s d; rw [hMemEq]; exact hK22K23 _ (Or.inl (by simp [chPrefixAddr]))
  · intro s t d; rw [hMemEq]; exact hK22K23 _ (Or.inr (Or.inl (by simp [isTokenInRankAddr])))
  · intro p hNG; rw [hMemEq]; exact hK22K23 _ (Or.inr (Or.inr hNG))

/-! ### Instantiations for Memory-Routed K25 (`dispatch_main`) & K26 (`cached_dispatch_main`) -/

/-- Helper: `idxOf` of `L[idx]` inside `L.filter p` for a `Nodup` list `L` equals
`((L.take idx).filter p).length`. -/
private theorem list_nodup_filter_idxOf_getElem {α : Type} [DecidableEq α]
    (L : List α) (hNodup : L.Nodup) (p : α → Bool) (idx : Nat) (hIdx : idx < L.length)
    (hp : p (L[idx]'hIdx) = Bool.true) :
    (L.filter p).idxOf (L[idx]'hIdx) = ((L.take idx).filter p).length := by
  let x := L[idx]'hIdx
  have hSplit : L = L.take idx ++ x :: L.drop (idx + 1) := by
    have h1 := (List.take_append_drop idx L).symm
    have h2 : L.drop idx = x :: L.drop (idx + 1) := List.drop_eq_getElem_cons hIdx
    rw [h2] at h1; exact h1
  have hNotMem : x ∉ (L.take idx).filter p := by
    intro hm
    have hInTake : x ∈ L.take idx := (List.mem_filter.mp hm).1
    rw [hSplit] at hNodup
    have hDisj := (List.nodup_append.mp hNodup).2.2 x hInTake
    exact hDisj x List.mem_cons_self rfl
  have hFilt : L.filter p = (L.take idx).filter p ++ x :: (L.drop (idx + 1)).filter p := by
    conv_lhs => rw [hSplit]
    rw [List.filter_append, List.filter_cons, if_pos hp]
  rw [hFilt]
  have hIdxOf : ∀ (pref suf : List α), x ∉ pref → (pref ++ x :: suf).idxOf x = pref.length := by
    intro pref suf hnp
    induction pref with
    | nil => simp [List.idxOf_cons_self]
    | cons y ys ih =>
      have hne : y ≠ x := fun h => hnp (by subst h; exact List.mem_cons_self)
      have hNotYs : x ∉ ys := fun h => hnp (List.mem_cons_of_mem _ h)
      rw [List.cons_append, List.idxOf_cons_ne _ hne, List.length_cons]
      exact congrArg Nat.succ (ih hNotYs)
  exact hIdxOf _ _ hNotMem

/-- Helper: `E.chStartOffset ⟨0, _⟩ s d = 0`. -/
private theorem extDispatch_chStartOffset_zero (E : ExtendedDispatchParams) (s d : Fin E.numRanks) :
    E.chStartOffset ⟨0, E.hChannels⟩ s d = 0 := by
  unfold ExtendedDispatchParams.chStartOffset
  have hEmpty : Finset.univ.filter (fun c' : Fin E.numChannels => c' < ⟨0, E.hChannels⟩) = ∅ := by
    ext c'; simp [Fin.lt_def]
  rw [hEmpty, Finset.sum_empty]

/-- Helper: for `0 < c.val`, `E.chStartOffset c s d = E.chEndOffset ⟨c.val - 1, _⟩ s d`. -/
private theorem extDispatch_chStartOffset_succ (E : ExtendedDispatchParams)
    (c : Fin E.numChannels) (hc : 0 < c.val) (s d : Fin E.numRanks) :
    E.chStartOffset c s d = E.chEndOffset ⟨c.val - 1, Nat.lt_trans (Nat.sub_lt hc Nat.zero_lt_one) c.isLt⟩ s d := by
  unfold ExtendedDispatchParams.chStartOffset ExtendedDispatchParams.chEndOffset
  let prev : Fin E.numChannels := ⟨c.val - 1, Nat.lt_trans (Nat.sub_lt hc Nat.zero_lt_one) c.isLt⟩
  have hSet : Finset.univ.filter (fun c' : Fin E.numChannels => c' < c) =
      insert prev (Finset.univ.filter (fun c' : Fin E.numChannels => c' < prev)) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
      Fin.lt_def, Fin.ext_iff, prev]
    omega
  have hNotMem : prev ∉ Finset.univ.filter (fun c' : Fin E.numChannels => c' < prev) := by simp
  rw [hSet, Finset.sum_insert hNotMem, Nat.add_comm]
  rfl

/-- Per-token field payload for extended K25 (`hidden + 1 + 2 * topK` fields). -/
noncomputable def memExtK25TokItemVal (E : ExtendedDispatchParams)
    (s : Fin E.numRanks) (tok : Fin E.numTokens) (d : Fin E.numRanks)
    (f : Fin (E.hidden + 1 + 2 * E.topK)) : MemCell :=
  if hf : f.val < E.hidden then MemCell.real (E.payloadH s tok ⟨f.val, hf⟩)
  else if hf2 : f.val = E.hidden then .of .nat tok.val
  else
    let n := f.val - (E.hidden + 1)
    let j : Fin E.topK := ⟨n / 2, by dsimp only [n]; have hLt := f.isLt; omega⟩
    if n % 2 = 0 then .of .int (E.toDispatchParams.localExpertIdx s tok d j)
    else MemCell.real (E.toDispatchParams.localExpertWeight s tok d j)

/-- Memory-routed K25 (`dispatch_main`) schema. -/
noncomputable def memExtK25Schema (E : ExtendedDispatchParams) : MemExtRingSchema where
  toExtRingSchema := extK25Schema E
  tokenToRank := E.toDispatchParams.tokenToRank
  tokItemVal := memExtK25TokItemVal E
  chStart_zero := extDispatch_chStartOffset_zero E
  chStart_succ := extDispatch_chStartOffset_succ E
  chRouteLen_eq_filter _ _ _ := rfl
  sendHeadVal_eq c s d idx hIdx := by
    unfold extK25Schema ExtendedDispatchParams.sendHeadVal
    dsimp only
    by_cases hp : E.toDispatchParams.tokenToRank s ((E.chSliceTokens c)[idx]'hIdx) d = Bool.true
    · rw [if_pos hp, if_pos hp]
      exact congrArg Int.ofNat
        (list_nodup_filter_idxOf_getElem (E.chSliceTokens c) (E.chSliceTokens_nodup c) _ idx hIdx hp)
    · rw [if_neg hp, if_neg hp]
  itemVal_eq c s d k hk fld := by
    dsimp only [extK25Schema] at hk ⊢
    unfold extK25ItemVal memExtK25TokItemVal ExtendedDispatchParams.chRouteToken ExtendedDispatchParams.chRouteTokens
    rw [dif_pos hk]; rfl
  slotAddr_ne_chPrefix c s d slot fld s' d' c' := by
    unfold extK25Schema extK25SlotAddr; dsimp only
    split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, chSlotTopkIdxAddr, chSlotTopkWeightAddr, chPrefixAddr]
  slotAddr_ne_isTok c s d slot fld s' t' d' := by
    unfold extK25Schema extK25SlotAddr; dsimp only
    split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, chSlotTopkIdxAddr, chSlotTopkWeightAddr, isTokenInRankAddr]
  outAddr_ne_chPrefix d row fld s' d' c' := by
    unfold extK25Schema extK25OutAddr; dsimp only
    split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr, chPrefixAddr]
  outAddr_ne_isTok d row fld s' t' d' := by
    unfold extK25Schema extK25OutAddr; dsimp only
    split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr, isTokenInRankAddr]

/-- Per-token field payload for extended K26 (`hidden + 1` fields). -/
noncomputable def memExtK26TokItemVal (E : ExtendedDispatchParams)
    (s : Fin E.numRanks) (tok : Fin E.numTokens) (_d : Fin E.numRanks)
    (f : Fin (E.hidden + 1)) : MemCell :=
  if hf : f.val < E.hidden then MemCell.real (E.payloadH s tok ⟨f.val, hf⟩)
  else .of .nat tok.val

/-- Memory-routed K26 (`cached_dispatch_main`) schema. -/
noncomputable def memExtK26Schema (E : ExtendedDispatchParams) : MemExtRingSchema where
  toExtRingSchema := extK26Schema E
  tokenToRank := E.toDispatchParams.tokenToRank
  tokItemVal := memExtK26TokItemVal E
  chStart_zero := extDispatch_chStartOffset_zero E
  chStart_succ := extDispatch_chStartOffset_succ E
  chRouteLen_eq_filter _ _ _ := rfl
  sendHeadVal_eq c s d idx hIdx := by
    unfold extK26Schema ExtendedDispatchParams.sendHeadVal
    dsimp only
    by_cases hp : E.toDispatchParams.tokenToRank s ((E.chSliceTokens c)[idx]'hIdx) d = Bool.true
    · rw [if_pos hp, if_pos hp]
      exact congrArg Int.ofNat
        (list_nodup_filter_idxOf_getElem (E.chSliceTokens c) (E.chSliceTokens_nodup c) _ idx hIdx hp)
    · rw [if_neg hp, if_neg hp]
  itemVal_eq c s d k hk fld := by
    dsimp only [extK26Schema] at hk ⊢
    unfold extK26ItemVal memExtK26TokItemVal ExtendedDispatchParams.chRouteToken ExtendedDispatchParams.chRouteTokens
    rw [dif_pos hk]; rfl
  slotAddr_ne_chPrefix c s d slot fld s' d' c' := by
    unfold extK26Schema extK26SlotAddr; dsimp only
    split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, chPrefixAddr]
  slotAddr_ne_isTok c s d slot fld s' t' d' := by
    unfold extK26Schema extK26SlotAddr; dsimp only
    split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, isTokenInRankAddr]
  outAddr_ne_chPrefix d row fld s' d' c' := by
    unfold extK26Schema extK26OutAddr; dsimp only
    split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, chPrefixAddr]
  outAddr_ne_isTok d row fld s' t' d' := by
    unfold extK26Schema extK26OutAddr; dsimp only
    split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, isTokenInRankAddr]

/-- UNSIGNED. **Memory-routed extended K25 (`dispatch_main`, `DD:313–316, 348/352`) S4 launch.** -/
noncomputable def memRoutedExtDispatchLaunch (E : ExtendedDispatchParams)
    (v : ExtVariant := repairedExtVariant) : Launch (MemExtPC E.numTokens) :=
  memExtRingLaunch (memExtK25Schema E) v

/-- UNSIGNED. **Memory-routed extended K26 (`cached_dispatch_main`, `DD:583–586, 617/621`) S4 launch.** -/
noncomputable def memRoutedExtCachedDispatchLaunch (E : ExtendedDispatchParams)
    (v : ExtVariant := repairedExtVariant) : Launch (MemExtPC E.numTokens) :=
  memExtRingLaunch (memExtK26Schema E) v

/-- Postcondition of `memRoutedExtDispatchLaunch E`: every clause of `ExtK25DispatchPost` (expressed
on `f.mem`) PLUS `numRanks`, preserved `channel_prefix_matrix` and `is_token_in_rank`, and preserved
non-global cells. -/
def MemExtK25DispatchPost (E : ExtendedDispatchParams) (σ₀ : DistState)
    (f : Config (MemExtPC E.numTokens)) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
    (extRecvXOfState E.numRanks E.hidden f.mem) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d),
    f.mem.cell (recvSrcIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k)) =
      .of .nat (E.chRouteToken ch s d k hk).val) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (E.chStartOffset ch s d)) ∧
  (∀ s d : Fin E.numRanks, ∀ t : Fin E.numTokens,
    f.mem.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) ∧
  (∀ s d : Fin E.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chTailAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d) ∧
    f.mem.cell (chHeadAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d)) ∧
  (∀ c : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chPrefixAddr s.val d.val c.val) = σ₀.cell (chPrefixAddr s.val d.val c.val)) ∧
  (∀ s : Fin E.numRanks, ∀ t : Fin E.numTokens, ∀ d : Fin E.numRanks,
    f.mem.cell (isTokenInRankAddr s.val t.val d.val) = σ₀.cell (isTokenInRankAddr s.val t.val d.val)) ∧
  (∀ p, (∀ r, p.space ≠ .global r) → f.mem.cell p = σ₀.cell p)

/-- Postcondition of `memRoutedExtCachedDispatchLaunch E`: fresh `MoEDispatch`, `recv_src_idx`,
`recv_channel_offset`, `send_head`, drained channels, preserved cached `recv_topk_idx`/`recv_topk_weights`/
`rank_prefix_matrix`, AND preserved `channel_prefix_matrix`/`is_token_in_rank`/non-global cells. -/
def MemExtK26CachedDispatchPost (E : ExtendedDispatchParams) (σ₀ : DistState)
    (f : Config (MemExtPC E.numTokens)) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
    (extRecvXOfState E.numRanks E.hidden f.mem) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d),
    f.mem.cell (recvSrcIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k)) =
      .of .nat (E.chRouteToken ch s d k hk).val) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (E.chStartOffset ch s d)) ∧
  (∀ s d : Fin E.numRanks, ∀ t : Fin E.numTokens,
    f.mem.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) ∧
  (∀ s d : Fin E.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chTailAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d) ∧
    f.mem.cell (chHeadAddr ch.val s.val d.val) = .of .nat (E.chRouteLen ch s d)) ∧
  (∀ c : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chPrefixAddr s.val d.val c.val) = σ₀.cell (chPrefixAddr s.val d.val c.val)) ∧
  (∀ s : Fin E.numRanks, ∀ t : Fin E.numTokens, ∀ d : Fin E.numRanks,
    f.mem.cell (isTokenInRankAddr s.val t.val d.val) = σ₀.cell (isTokenInRankAddr s.val t.val d.val)) ∧
  (∀ p, (∀ r, p.space ≠ .global r) → f.mem.cell p = σ₀.cell p)

private theorem memExtRingInit_of_afterNotifyK25 (E : ExtendedDispatchParams) {σ : DistState}
    (h : AfterNotifyExtDispatchWithChPrefix E σ) :
    MemExtRingInit (memExtK25Schema E) σ :=
  ⟨h.base.ringInit, h.chPrefix, h.isTokenInRank⟩

private theorem memExtRingInit_of_afterNotifyK26 (E : ExtendedDispatchParams) {σ : DistState}
    (h : AfterNotifyExtCachedDispatchWithChPrefix E σ) :
    MemExtRingInit (memExtK26Schema E) σ :=
  ⟨h.base.ringInit, h.chPrefix, h.isTokenInRank⟩

theorem memRoutedExtDispatch_soundLaunch (E : ExtendedDispatchParams)
    (v : ExtVariant := repairedExtVariant) :
    SoundLaunch (memRoutedExtDispatchLaunch E v) :=
  memExtRingLaunch_soundLaunch (memExtK25Schema E) v

theorem memRoutedExtDispatch_drf (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    DRF (memRoutedExtDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_drf (memExtK25Schema E) σ₀ (memExtRingInit_of_afterNotifyK25 E hAfter)

theorem memRoutedExtDispatch_noFault (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    ∀ sched f,
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (memRoutedExtDispatchLaunch E repairedExtVariant) f :=
  memExtRingLaunch_noFault (memExtK25Schema E) σ₀ (memExtRingInit_of_afterNotifyK25 E hAfter)

theorem memRoutedExtDispatch_safe (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    Safe (memRoutedExtDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_safe (memExtK25Schema E) σ₀ (memExtRingInit_of_afterNotifyK25 E hAfter)

theorem memRoutedExtDispatch_canComplete (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    CanCompleteFromEveryPrefix (memRoutedExtDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_canComplete (memExtK25Schema E) σ₀ (memExtRingInit_of_afterNotifyK25 E hAfter)

theorem memRoutedExtDispatch_completes (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    Completes (memRoutedExtDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_completes (memExtK25Schema E) σ₀ (memExtRingInit_of_afterNotifyK25 E hAfter)

/-- UNSIGNED. **Full `ImplementsAll` for memory-routed K25 (`memRoutedExtDispatchLaunch`).** -/
theorem memRoutedExtDispatch_implementsAll (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    ImplementsAll (memRoutedExtDispatchLaunch E repairedExtVariant) σ₀ (MemExtK25DispatchPost E σ₀) := by
  have hBase := memExtRingLaunch_implementsAll (memExtK25Schema E) σ₀
    (memExtRingInit_of_afterNotifyK25 E hAfter)
  refine ⟨hBase.1, fun sched f hRun hComp => ?_⟩
  obtain ⟨hNR, hOut, hRCO, hSH, hRP, hDrain, _, hChP, hTok, hNG⟩ := hBase.2 sched f hRun hComp
  refine ⟨hNR, ⟨E.toDispatchParams.rows_assigns, ?_⟩, ?_, ?_, ?_, hRCO, ?_, hRP, hDrain, hChP, hTok, hNG⟩
  · intro d row s t hRow h
    obtain ⟨ch, k, hk, rfl, hTok'⟩ := E.rows_eq_some_ch d row s t hRow
    have hCell := hOut ch s d k hk ⟨h.val, by dsimp only [memExtK25Schema, extK25Schema]; omega⟩
    simp only [memExtK25Schema, extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk,
      dif_pos h.isLt, if_pos h.isLt] at hCell
    simp only [extRecvXOfState, ExtendedDispatchParams.tokensH, hCell, readRealCell_real, hTok']
  · intro ch s d k hk
    have hCell := hOut ch s d k hk ⟨E.hidden, by dsimp only [memExtK25Schema, extK25Schema]; omega⟩
    simp only [memExtK25Schema, extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk,
      lt_irrefl, ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro ch s d k hk j
    have hCell := hOut ch s d k hk ⟨E.hidden + 1 + 2 * j.val, by dsimp only [memExtK25Schema, extK25Schema]; omega⟩
    have hN1 : ¬ (E.hidden + 1 + 2 * j.val < E.hidden) := by omega
    have hN2 : ¬ (E.hidden + 1 + 2 * j.val = E.hidden) := by omega
    have hSub : E.hidden + 1 + 2 * j.val - (E.hidden + 1) = 2 * j.val := by omega
    have hEv : (2 * j.val) % 2 = 0 := by omega
    have hDv : (2 * j.val) / 2 = j.val := by omega
    simp only [memExtK25Schema, extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk,
      hN1, hN2, hSub, hEv, hDv, ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro ch s d k hk j
    have hCell := hOut ch s d k hk ⟨E.hidden + 1 + (2 * j.val + 1), by dsimp only [memExtK25Schema, extK25Schema]; omega⟩
    have hN1 : ¬ (E.hidden + 1 + (2 * j.val + 1) < E.hidden) := by omega
    have hN2 : ¬ (E.hidden + 1 + (2 * j.val + 1) = E.hidden) := by omega
    have hSub : E.hidden + 1 + (2 * j.val + 1) - (E.hidden + 1) = 2 * j.val + 1 := by omega
    have hOd : ¬ ((2 * j.val + 1) % 2 = 0) := by omega
    have hDv : (2 * j.val + 1) / 2 = j.val := by omega
    simp only [memExtK25Schema, extK25Schema, extK25OutAddr, extK25ItemVal, dif_pos hk,
      hN1, hN2, hSub, hOd, hDv, ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro s d t
    exact hSH (E.tokenChannel t) s d t ((E.mem_chSliceTokens_iff _ t).mpr rfl)

theorem memRoutedExtCachedDispatch_soundLaunch (E : ExtendedDispatchParams)
    (v : ExtVariant := repairedExtVariant) :
    SoundLaunch (memRoutedExtCachedDispatchLaunch E v) :=
  memExtRingLaunch_soundLaunch (memExtK26Schema E) v

theorem memRoutedExtCachedDispatch_drf (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    DRF (memRoutedExtCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_drf (memExtK26Schema E) σ₀ (memExtRingInit_of_afterNotifyK26 E hAfter)

theorem memRoutedExtCachedDispatch_noFault (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    ∀ sched f,
      Run (memRoutedExtCachedDispatchLaunch E repairedExtVariant)
        ((memRoutedExtCachedDispatchLaunch E repairedExtVariant).initial σ₀) sched f →
      ¬ Fault (memRoutedExtCachedDispatchLaunch E repairedExtVariant) f :=
  memExtRingLaunch_noFault (memExtK26Schema E) σ₀ (memExtRingInit_of_afterNotifyK26 E hAfter)

theorem memRoutedExtCachedDispatch_safe (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    Safe (memRoutedExtCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_safe (memExtK26Schema E) σ₀ (memExtRingInit_of_afterNotifyK26 E hAfter)

theorem memRoutedExtCachedDispatch_canComplete (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    CanCompleteFromEveryPrefix (memRoutedExtCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_canComplete (memExtK26Schema E) σ₀ (memExtRingInit_of_afterNotifyK26 E hAfter)

theorem memRoutedExtCachedDispatch_completes (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    Completes (memRoutedExtCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  memExtRingLaunch_completes (memExtK26Schema E) σ₀ (memExtRingInit_of_afterNotifyK26 E hAfter)

/-- UNSIGNED. **Full `ImplementsAll` for memory-routed K26 (`memRoutedExtCachedDispatchLaunch`).** -/
theorem memRoutedExtCachedDispatch_implementsAll (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    ImplementsAll (memRoutedExtCachedDispatchLaunch E repairedExtVariant) σ₀
      (MemExtK26CachedDispatchPost E σ₀) := by
  have hBase := memExtRingLaunch_implementsAll (memExtK26Schema E) σ₀
    (memExtRingInit_of_afterNotifyK26 E hAfter)
  refine ⟨hBase.1, fun sched f hRun hComp => ?_⟩
  obtain ⟨hNR, hOut, hRCO, hSH, hRP, hDrain, hFrame, hChP, hTok, hNG⟩ := hBase.2 sched f hRun hComp
  refine ⟨hNR, ⟨E.toDispatchParams.rows_assigns, ?_⟩, ?_, ?_, ?_, hRCO, ?_, hRP, hDrain, hChP, hTok, hNG⟩
  · intro d row s t hRow h
    obtain ⟨ch, k, hk, rfl, hTok'⟩ := E.rows_eq_some_ch d row s t hRow
    have hCell := hOut ch s d k hk ⟨h.val, by dsimp only [memExtK26Schema, extK26Schema]; omega⟩
    simp only [memExtK26Schema, extK26Schema, extK26OutAddr, extK26ItemVal, dif_pos hk,
      dif_pos h.isLt, if_pos h.isLt] at hCell
    simp only [extRecvXOfState, ExtendedDispatchParams.tokensH, hCell, readRealCell_real, hTok']
  · intro ch s d k hk
    have hCell := hOut ch s d k hk ⟨E.hidden, by dsimp only [memExtK26Schema, extK26Schema]; omega⟩
    simp only [memExtK26Schema, extK26Schema, extK26OutAddr, extK26ItemVal, dif_pos hk,
      lt_irrefl, ↓reduceIte, dite_false] at hCell
    exact hCell
  · intro ch s d k hk j
    have hEq := hFrame (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val)
      (by simp [IsExtMetaAddr, recvTopkIdxAddr])
      (fun _ _ _ _ fld => by unfold memExtK26Schema extK26Schema extK26SlotAddr; dsimp only; split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, recvTopkIdxAddr])
      (fun _ _ _ _ _ fld => by unfold memExtK26Schema extK26Schema extK26OutAddr; dsimp only; split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr])
    exact hEq.trans (hAfter.base.cachedRecvTopkIdx ch s d k hk j)
  · intro ch s d k hk j
    have hEq := hFrame (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val)
      (by simp [IsExtMetaAddr, recvTopkWeightAddr])
      (fun _ _ _ _ fld => by unfold memExtK26Schema extK26Schema extK26SlotAddr; dsimp only; split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, recvTopkWeightAddr])
      (fun _ _ _ _ _ fld => by unfold memExtK26Schema extK26Schema extK26OutAddr; dsimp only; split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, recvTopkWeightAddr])
    exact hEq.trans (hAfter.base.cachedRecvTopkWeight ch s d k hk j)
  · intro s d t
    exact hSH (E.tokenChannel t) s d t ((E.mem_chSliceTokens_iff _ t).mpr rfl)

/-! ### Single-Change Negative Controls: Corrupted `channel_prefix_matrix` Before K25 & K26 -/

/-- Helper: `memExtRingLaunch` NEVER writes `channel_prefix_matrix`, and ONLY `extSenderGroup c s d`
writes `chStartOff c s d` / `chEndOff c s d`, ONLY `extRecvGroup c d s` writes
`chRecvOffsetAddr c s d` / `chHeadAddr c s d`. -/
private theorem memExtRingLaunch_emit_write_owner (S : MemExtRingSchema) (a : Agent)
    (pc : MemExtPC S.numTokens) (σ : DistState) (h : Emission) (k : List (Option MemCell) → MemExtPC S.numTokens)
    (hnx : ((memExtRingLaunch S repairedExtVariant).program a).next pc σ = .emitGroup h [] k)
    (p : Addr) (ak : AccessKind) (m : Mode) (hacc : (ak, p, m) ∈ h.event.accesses) (hwr : ak.writes = Bool.true) :
    p.region.name ≠ "channel_prefix_matrix" ∧
    (∀ c s d, p = chStartOff c s d → a = extSenderGroup c s d) ∧
    (∀ c s d, p = chEndOff c s d → a = extSenderGroup c s d) ∧
    (∀ c s d, p = chRecvOffsetAddr c s d → a = extRecvGroup c d s) ∧
    (∀ c s d, p = chHeadAddr c s d → a = extRecvGroup c d s) := by
  dsimp [memExtRingLaunch, memExtRingProgram] at hnx
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at hnx
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at hnx
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at hnx
      | nil =>
        dsimp only at hnx
        by_cases hCh : bx / 2 < S.numChannels
        · simp only [dif_pos hCh] at hnx
          by_cases hEv : bx % 2 = 0
          · simp only [if_pos hEv] at hnx
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at hnx
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at hnx
                have hBx : 2 * (bx / 2) = bx := by omega
                cases pc with
                | sStStartOff _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mStNat, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, rfl, -⟩
                  refine ⟨by simp [chStartOff], fun c s d heq => ?_, fun _ _ _ heq => by simp [chStartOff, chEndOff] at heq,
                    fun _ _ _ heq => by simp [chStartOff, chRecvOffsetAddr] at heq,
                    fun _ _ _ heq => by simp [chStartOff, chHeadAddr] at heq⟩
                  obtain ⟨hc, hs, hd⟩ := chStartOff_inj heq
                  simp [extSenderGroup, ← hc, ← hs, ← hd, hBx]
                | sStEndOff _ _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mStNat, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, rfl, -⟩
                  refine ⟨by simp [chEndOff], fun _ _ _ heq => by simp [chEndOff, chStartOff] at heq,
                    fun c s d heq => ?_,
                    fun _ _ _ heq => by simp [chEndOff, chRecvOffsetAddr] at heq,
                    fun _ _ _ heq => by simp [chEndOff, chHeadAddr] at heq⟩
                  obtain ⟨hc, hs, hd⟩ := chEndOff_inj heq
                  simp [extSenderGroup, ← hc, ← hs, ← hd, hBx]
                | sSendHead idx _ _ =>
                  simp only [memExtSenderNext] at hnx
                  by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens ⟨bx / 2, hCh⟩).length
                  · rw [dif_pos hIdx] at hnx
                    simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    simp only [mStInt, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                    rcases hacc with ⟨rfl, rfl, -⟩
                    exact ⟨by simp [chSendHeadAddr],
                      fun _ _ _ heq => by simp [chSendHeadAddr, chStartOff] at heq,
                      fun _ _ _ heq => by simp [chSendHeadAddr, chEndOff] at heq,
                      fun _ _ _ heq => by simp [chSendHeadAddr, chRecvOffsetAddr] at heq,
                      fun _ _ _ heq => by simp [chSendHeadAddr, chHeadAddr] at heq⟩
                  · rw [dif_neg hIdx] at hnx; cases hnx
                | sWriteField routed b k0 f0 =>
                  simp only [memExtSenderNext] at hnx
                  by_cases hf : f0 < S.numFields
                  · rw [dif_pos hf] at hnx
                    by_cases hk : k0 < routed.length
                    · rw [dif_pos hk] at hnx
                      simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      simp only [mStCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                      rcases hacc with ⟨rfl, rfl, -⟩
                      refine ⟨fun hEq => by
                          have hSp := S.slotAddr_space (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩
                          cases hP : S.slotAddr (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ with
                          | mk sp reg off =>
                            rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                            exact S.slotAddr_ne_chPrefix (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ g
                              (Nat.unpair off).1 (Nat.unpair off).2 (by
                                rw [hP, chPrefixAddr]; congr 1
                                · cases reg; dsimp only at hEq; subst hEq; rfl
                                · exact (Nat.pair_unpair off).symm),
                        fun c s d heq => False.elim (S.slotAddr_not_meta (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [heq]; exact Or.inl rfl)),
                        fun c s d heq => False.elim (S.slotAddr_not_meta (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [heq]; exact Or.inr (Or.inl rfl))),
                        fun c s d heq => False.elim (S.slotAddr_not_meta (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [heq]; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))),
                        fun c s d heq => False.elim (S.slotAddr_not_meta (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [heq]; exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))))⟩
                    · rw [dif_neg hk] at hnx; cases hnx
                  · rw [dif_neg hf] at hnx; cases hnx
                | sTail _ _ =>
                  simp only [memExtSenderNext] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mStNat, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, rfl, -⟩
                  exact ⟨by simp [chTailAddr],
                    fun _ _ _ heq => by simp [chTailAddr, chStartOff] at heq,
                    fun _ _ _ heq => by simp [chTailAddr, chEndOff] at heq,
                    fun _ _ _ heq => by simp [chTailAddr, chRecvOffsetAddr] at heq,
                    fun _ _ _ heq => by simp [chTailAddr, chHeadAddr] at heq⟩
                | sLdChStart | sLdChEnd _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
                | sScanTok idx _ =>
                  simp only [memExtSenderNext] at hnx
                  by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens ⟨bx / 2, hCh⟩).length
                  · rw [dif_pos hIdx] at hnx
                    simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                    rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
                  · rw [dif_neg hIdx] at hnx; cases hnx
                | sWaitHead _ _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mWaitGe, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
                | rExt _ | done => simp [memExtSenderNext] at hnx
              · simp only [dif_neg hg] at hnx; cases hnx
            · simp only [dif_neg hr] at hnx; cases hnx
          · simp only [if_neg hEv] at hnx
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at hnx
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at hnx
                have hBx : 2 * (bx / 2) + 1 = bx := by omega
                cases pc with
                | rExt rpc =>
                  cases rpc with
                  | rStRecvChOff _ _ =>
                    simp only [extRecvNext, mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      refine ⟨by simp [chRecvOffsetAddr],
                        fun _ _ _ heq => by simp [chRecvOffsetAddr, chStartOff] at heq,
                        fun _ _ _ heq => by simp [chRecvOffsetAddr, chEndOff] at heq,
                        fun c s d heq => ?_,
                        fun _ _ _ heq => by simp [chRecvOffsetAddr, chHeadAddr] at heq⟩
                      obtain ⟨hc, hs, hd⟩ := chRecvOffsetAddr_inj heq
                      simp [extRecvGroup, ← hc, ← hs, ← hd, hBx]
                  | rStOut baseOff _ _ k0 f0 _ =>
                    simp only [extRecvNext] at hnx
                    by_cases hf : f0 < S.toExtRingSchema.numFields
                    · rw [dif_pos hf] at hnx
                      simp only [mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      cases hacc with
                      | tail _ h' => cases h'
                      | head =>
                        refine ⟨fun hEq => by
                            have hSp := S.outAddr_space r (baseOff + k0) ⟨f0, hf⟩
                            cases hP : S.outAddr r (baseOff + k0) ⟨f0, hf⟩ with
                            | mk sp reg off =>
                              rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                              exact S.outAddr_ne_chPrefix r (baseOff + k0) ⟨f0, hf⟩ r
                                (Nat.unpair off).1 (Nat.unpair off).2 (by
                                  rw [hP, chPrefixAddr]; congr 1
                                  · cases reg; dsimp only at hEq; subst hEq; rfl
                                  · exact (Nat.pair_unpair off).symm),
                          fun c s d heq => False.elim (S.outAddr_not_meta r (baseOff + k0) ⟨f0, hf⟩ (by rw [heq]; exact Or.inl rfl)),
                          fun c s d heq => False.elim (S.outAddr_not_meta r (baseOff + k0) ⟨f0, hf⟩ (by rw [heq]; exact Or.inr (Or.inl rfl))),
                          fun c s d heq => False.elim (S.outAddr_not_meta r (baseOff + k0) ⟨f0, hf⟩ (by rw [heq]; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))),
                          fun c s d heq => False.elim (S.outAddr_not_meta r (baseOff + k0) ⟨f0, hf⟩ (by rw [heq]; exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))))⟩
                    · rw [dif_neg hf] at hnx; simp [mapNextExt] at hnx
                  | rStHead _ _ _ =>
                    simp only [extRecvNext, mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      refine ⟨by simp [chHeadAddr],
                        fun _ _ _ heq => by simp [chHeadAddr, chStartOff] at heq,
                        fun _ _ _ heq => by simp [chHeadAddr, chEndOff] at heq,
                        fun _ _ _ heq => by simp [chHeadAddr, chRecvOffsetAddr] at heq,
                        fun c s d heq => ?_⟩
                      obtain ⟨hc, hs, hd⟩ := chHeadAddr_inj heq
                      simp [extRecvGroup, ← hc, ← hs, ← hd, hBx]
                  | rLdField _ _ _ _ _ =>
                    simp only [extRecvNext] at hnx; split_ifs at hnx
                    · simp only [mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      cases hacc with
                      | tail _ h' => cases h'
                      | head => simp [AccessKind.writes] at hwr
                    · simp [mapNextExt] at hnx
                  | rLdRankPrefix | rLdStart _ | rLdEnd _ _ | rWaitStart _ | rWaitEnd _ _ | rWaitTail _ _ _ =>
                    simp only [extRecvNext, mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    cases hacc with
                    | tail _ h' => cases h'
                    | head => simp [AccessKind.writes] at hwr
                  | _ => simp [extRecvNext, mapNextExt] at hnx
                | _ => cases hnx
              · simp only [dif_neg hg] at hnx; cases hnx
            · simp only [dif_neg hr] at hnx; cases hnx
        · simp only [dif_neg hCh] at hnx; cases hnx

/-- Helper: no emission of `memExtRingLaunch` is a `.bump`. -/
private theorem memExtRingProgram_no_bump (S : MemExtRingSchema) (a : Agent)
    (pc : MemExtPC S.numTokens) (σ : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → MemExtPC S.numTokens)
    (hnx : ((memExtRingLaunch S repairedExtVariant).program a).next pc σ = .emitGroup h t k) :
    ∀ b, h.event = .bump b → False := by
  dsimp [memExtRingLaunch, memExtRingProgram] at hnx
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at hnx
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at hnx
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at hnx
      | nil =>
        dsimp only at hnx; split_ifs at hnx
        · cases pc <;> simp only [memExtSenderNext] at hnx
          all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
          all_goals exact (fun _ hb => by cases hb)
        · cases pc with
          | rExt rpc =>
            cases rpc <;> simp only [extRecvNext, mapNextExt] at hnx
            all_goals first | cases hnx | (split_ifs at hnx <;> cases hnx)
            all_goals exact (fun _ hb => by cases hb)
          | _ => cases hnx

private lemma addr_ne_of_region_ne {p q : Addr} (h : p.region.name ≠ q.region.name) : p ≠ q :=
  fun heq => h (congrArg (fun a => a.region.name) heq)

private lemma chStartOff_ne_chEndOff (c s d c' s' d' : Nat) :
    chStartOff c s d ≠ chEndOff c' s' d' :=
  addr_ne_of_region_ne (by simp [chStartOff, chEndOff])

private lemma chEndOff_ne_chStartOff (c s d c' s' d' : Nat) :
    chEndOff c s d ≠ chStartOff c' s' d' :=
  (chStartOff_ne_chEndOff c' s' d' c s d).symm

private lemma chStartOff_ne_chSendHeadAddr (c s d s' t' d' : Nat) :
    chStartOff c s d ≠ chSendHeadAddr s' t' d' :=
  addr_ne_of_region_ne (by simp [chStartOff, chSendHeadAddr])

private lemma chEndOff_ne_chSendHeadAddr (c s d s' t' d' : Nat) :
    chEndOff c s d ≠ chSendHeadAddr s' t' d' :=
  addr_ne_of_region_ne (by simp [chEndOff, chSendHeadAddr])

private lemma chStartOff_ne_chTailAddr (c s d c' s' d' : Nat) :
    chStartOff c s d ≠ chTailAddr c' s' d' :=
  addr_ne_of_region_ne (by simp [chStartOff, chTailAddr])

private lemma chEndOff_ne_chTailAddr (c s d c' s' d' : Nat) :
    chEndOff c s d ≠ chTailAddr c' s' d' :=
  addr_ne_of_region_ne (by simp [chEndOff, chTailAddr])

private lemma chRecvOffsetAddr_ne_chHeadAddr (c s d c' s' d' : Nat) :
    chRecvOffsetAddr c s d ≠ chHeadAddr c' s' d' :=
  addr_ne_of_region_ne (by simp [chRecvOffsetAddr, chHeadAddr])

private lemma chHeadAddr_ne_chRecvOffsetAddr (c s d c' s' d' : Nat) :
    chHeadAddr c s d ≠ chRecvOffsetAddr c' s' d' :=
  (chRecvOffsetAddr_ne_chHeadAddr c' s' d' c s d).symm

private lemma chStartOff_ne_chPrefixAddr (c s d s' d' c' : Nat) :
    chStartOff c s d ≠ chPrefixAddr s' d' c' :=
  addr_ne_of_region_ne (by simp [chStartOff, chPrefixAddr])

private lemma chEndOff_ne_chPrefixAddr (c s d s' d' c' : Nat) :
    chEndOff c s d ≠ chPrefixAddr s' d' c' :=
  addr_ne_of_region_ne (by simp [chEndOff, chPrefixAddr])

private lemma chHeadAddr_ne_chPrefixAddr (c s d s' d' c' : Nat) :
    chHeadAddr c s d ≠ chPrefixAddr s' d' c' :=
  addr_ne_of_region_ne (by simp [chHeadAddr, chPrefixAddr])

/-- Unconditional per-`(c, s, d)` offset-publication & receiver-decoding invariant for ANY initial
state `σ₀` (even with corrupted `channel_prefix_matrix`!). Tracks:
- `channel_prefix_matrix` is never overwritten;
- `extSenderGroup c s d` publishes `chStartOff = encodeOffset vStart` and `chEndOff = encodeOffset vEnd`;
- when `chStartOff`, `chEndOff`, `chHeadAddr` start at `0`, `extRecvGroup c d s` decodes `vStart`
  into `chRecvOffsetAddr` and `vEnd - vStart` into `chHeadAddr`. -/
private theorem memExtRingLaunch_channel_uncond_inv (S : MemExtRingSchema) (hFields : 0 < S.numFields)
    (σ₀ : DistState) (c : Fin S.numChannels) (s d : Fin S.numRanks)
    {sched : Schedule} {f : Config (MemExtPC S.numTokens)}
    (hRun : Run (memExtRingLaunch S repairedExtVariant)
      ((memExtRingLaunch S repairedExtVariant).initial σ₀) sched f) :
    let vStart := if 0 < c.val then ((σ₀.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0
    let vEnd := ((σ₀.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0
    let aS := extSenderGroup c.val s.val d.val
    let aR := extRecvGroup c.val d.val s.val
    -- 1. `channel_prefix_matrix` unchanged
    (∀ s' d' c', f.mem.cell (chPrefixAddr s' d' c') = σ₀.cell (chPrefixAddr s' d' c')) ∧
    -- 2. Every waiting cursor on any agent came from a valid `next` emission
    (∀ b h t k, f.pc b = some (.waiting h t k) →
      t = [] ∧ ∃ pc, ((memExtRingLaunch S repairedExtVariant).program b).next pc f.mem = .emitGroup h [] k) ∧
    -- 3. Sender `aS` stage tracking `chStartOff` and `chEndOff`
    (match f.pc aS with
     | none =>
       f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
       f.mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)
     | some (.ready pc) =>
       match pc with
       | .sLdChStart =>
         0 < c.val ∧
         f.mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
         f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
       | .sStStartOff chSt =>
         chSt = vStart ∧
         f.mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
         f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
       | .sLdChEnd _ =>
         f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
         f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
       | .sStEndOff _ chEn =>
         chEn = vEnd ∧
         f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
         f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
       | _ =>
         f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
         f.mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)
     | some (.waiting h t k) =>
       t = [] ∧
       ∃ pc, memExtSenderNext S repairedExtVariant c s d aS pc = .emitGroup h [] k ∧
         match pc with
         | .sLdChStart =>
           0 < c.val ∧
           f.mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
           f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
         | .sStStartOff chSt =>
           chSt = vStart ∧
           f.mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
           f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
         | .sLdChEnd _ =>
           f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
           f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
         | .sStEndOff _ chEn =>
           chEn = vEnd ∧
           f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
           f.mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
         | _ =>
           f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
           f.mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) ∧
    -- 4. Receiver `aR` decoding `vStart` into `chRecvOffsetAddr` (when `chStartOff` starts at 0)
    --    and `vEnd - vStart` into `chHeadAddr` (when `chStartOff`, `chEndOff`, `chHeadAddr` start at 0)
    (σ₀.cell (chStartOff c.val s.val d.val) = .of .nat 0 →
      match f.pc aR with
      | none =>
        f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
        (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
          σ₀.cell (chHeadAddr c.val s.val d.val) = .of .nat 0 →
          f.mem.cell (chHeadAddr c.val s.val d.val) = .of .nat (vEnd - vStart))
      | some (.ready pc) =>
        ∃ rpc, pc = .rExt rpc ∧
          match rpc with
          | .rLdRankPrefix | .rWaitStart _ =>
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdStart _ =>
            f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rStRecvChOff _ chSt =>
            chSt = vStart ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitEnd _ chSt =>
            chSt = vStart ∧ f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdEnd _ chSt =>
            chSt = vStart ∧ f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
              f.mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitTail _ rem _ | .rStHead _ rem _ =>
            f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .rLdField _ rem _ _ f0 | .rStOut _ rem _ _ f0 _ =>
            f0 < S.numFields ∧
            f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .done =>
            f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
              σ₀.cell (chHeadAddr c.val s.val d.val) = .of .nat 0 →
              f.mem.cell (chHeadAddr c.val s.val d.val) = .of .nat (vEnd - vStart))
          | _ => False
      | some (.waiting h t k) =>
        t = [] ∧
        ∃ rpc kE, k = (fun vs => .rExt (kE vs)) ∧
          extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc = .emitGroup h [] kE ∧
          match rpc with
          | .rLdRankPrefix | .rWaitStart _ =>
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdStart _ =>
            f.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rStRecvChOff _ chSt =>
            chSt = vStart ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitEnd _ chSt =>
            chSt = vStart ∧ f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdEnd _ chSt =>
            chSt = vStart ∧ f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
              f.mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) ∧
            f.mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitTail _ rem _ | .rStHead _ rem _ =>
            f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .rLdField _ rem _ _ f0 | .rStOut _ rem _ _ f0 _ =>
            f0 < S.numFields ∧
            f.mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .done => False
          | _ => False) := by
  intro vStart vEnd aS aR
  let lM := memExtRingLaunch S repairedExtVariant
  have slM := memExtRing_singleton S repairedExtVariant
  have hSNext : ∀ pc σ, ((memExtRingLaunch S repairedExtVariant).program aS).next pc σ =
      memExtSenderNext S repairedExtVariant c s d aS pc := by
    intro pc σ; simp [memExtRingLaunch, memExtRingProgram, aS, extSenderGroup, c.isLt, s.isLt, d.isLt]
  have hRNext : ∀ rpc σ, ((memExtRingLaunch S repairedExtVariant).program aR).next (.rExt rpc) σ =
      mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc) := by
    intro rpc σ
    have hDiv : (2 * c.val + 1) / 2 = c.val := by omega
    have hMod : (2 * c.val + 1) % 2 ≠ 0 := by omega
    simp [memExtRingLaunch, memExtRingProgram, aR, extRecvGroup, hDiv, c.isLt, s.isLt, d.isLt]
  -- Helper: from sender stage `3`, `chStartOff` is ALWAYS either `σ₀` or `encodeOffset vStart`,
  -- and `chEndOff` is ALWAYS either `σ₀` or `encodeOffset vEnd`!
  let SenderStage : Option (Cursor (MemExtPC S.numTokens)) → DistState → Prop := fun cur mem =>
    match cur with
    | none =>
      mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
      mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)
    | some (.ready pc) =>
      match pc with
      | .sLdChStart =>
        0 < c.val ∧
        mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
        mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
      | .sStStartOff chSt =>
        chSt = vStart ∧
        mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
        mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
      | .sLdChEnd _ =>
        mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
        mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
      | .sStEndOff _ chEn =>
        chEn = vEnd ∧
        mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
        mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
      | _ =>
        mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
        mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)
    | some (.waiting h t k) =>
      t = [] ∧
      ∃ pc, memExtSenderNext S repairedExtVariant c s d aS pc = .emitGroup h [] k ∧
        match pc with
        | .sLdChStart =>
          0 < c.val ∧
          mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
          mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
        | .sStStartOff chSt =>
          chSt = vStart ∧
          mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∧
          mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
        | .sLdChEnd _ =>
          mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
          mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
        | .sStEndOff _ chEn =>
          chEn = vEnd ∧
          mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
          mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val)
        | _ =>
          mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
          mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)
  have hSenderMemCases : ∀ cur mem, SenderStage cur mem →
      (mem.cell (chStartOff c.val s.val d.val) = σ₀.cell (chStartOff c.val s.val d.val) ∨
       mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart)) ∧
      (mem.cell (chEndOff c.val s.val d.val) = σ₀.cell (chEndOff c.val s.val d.val) ∨
       mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) := by
    intro cur mem hS
    cases cur with
    | none => exact ⟨Or.inr hS.1, Or.inr hS.2⟩
    | some c0 =>
      cases c0 with
      | ready pc =>
        cases pc <;> dsimp [SenderStage] at hS
        · exact ⟨Or.inl hS.2.1, Or.inl hS.2.2⟩
        · exact ⟨Or.inl hS.2.1, Or.inl hS.2.2⟩
        · exact ⟨Or.inr hS.1, Or.inl hS.2⟩
        · exact ⟨Or.inr hS.2.1, Or.inl hS.2.2⟩
        all_goals exact ⟨Or.inr hS.1, Or.inr hS.2⟩
      | waiting h t k =>
        rcases hS with ⟨-, pc, -, hP⟩
        cases pc <;> dsimp at hP
        · exact ⟨Or.inl hP.2.1, Or.inl hP.2.2⟩
        · exact ⟨Or.inl hP.2.1, Or.inl hP.2.2⟩
        · exact ⟨Or.inr hP.1, Or.inl hP.2⟩
        · exact ⟨Or.inr hP.2.1, Or.inl hP.2.2⟩
        all_goals exact ⟨Or.inr hP.1, Or.inr hP.2⟩
  let RecvStage : Option (Cursor (MemExtPC S.numTokens)) → DistState → Prop := fun cur mem =>
    σ₀.cell (chStartOff c.val s.val d.val) = .of .nat 0 →
      match cur with
      | none =>
        mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
        (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
          σ₀.cell (chHeadAddr c.val s.val d.val) = .of .nat 0 →
          mem.cell (chHeadAddr c.val s.val d.val) = .of .nat (vEnd - vStart))
      | some (.ready pc) =>
        ∃ rpc, pc = .rExt rpc ∧
          match rpc with
          | .rLdRankPrefix | .rWaitStart _ =>
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdStart _ =>
            mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rStRecvChOff _ chSt =>
            chSt = vStart ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitEnd _ chSt =>
            chSt = vStart ∧ mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdEnd _ chSt =>
            chSt = vStart ∧ mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
              mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitTail _ rem _ | .rStHead _ rem _ =>
            mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .rLdField _ rem _ _ f0 | .rStOut _ rem _ _ f0 _ =>
            f0 < S.numFields ∧
            mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .done =>
            mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
              σ₀.cell (chHeadAddr c.val s.val d.val) = .of .nat 0 →
              mem.cell (chHeadAddr c.val s.val d.val) = .of .nat (vEnd - vStart))
          | _ => False
      | some (.waiting h t k) =>
        t = [] ∧
        ∃ rpc kE, k = (fun vs => .rExt (kE vs)) ∧
          extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc = .emitGroup h [] kE ∧
          match rpc with
          | .rLdRankPrefix | .rWaitStart _ =>
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdStart _ =>
            mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rStRecvChOff _ chSt =>
            chSt = vStart ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitEnd _ chSt =>
            chSt = vStart ∧ mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rLdEnd _ chSt =>
            chSt = vStart ∧ mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 →
              mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) ∧
            mem.cell (chHeadAddr c.val s.val d.val) = σ₀.cell (chHeadAddr c.val s.val d.val)
          | .rWaitTail _ rem _ | .rStHead _ rem _ =>
            mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .rLdField _ rem _ _ f0 | .rStOut _ rem _ _ f0 _ =>
            f0 < S.numFields ∧
            mem.cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart ∧
            (σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0 → rem = vEnd - vStart)
          | .done => False
          | _ => False
  have hSenderPres : ∀ cur mem₁ mem₂,
      mem₂.cell (chStartOff c.val s.val d.val) = mem₁.cell (chStartOff c.val s.val d.val) →
      mem₂.cell (chEndOff c.val s.val d.val) = mem₁.cell (chEndOff c.val s.val d.val) →
      SenderStage cur mem₁ → SenderStage cur mem₂ := by
    intro cur mem₁ mem₂ h1 h2 hS
    cases cur with
    | none => exact ⟨h1.trans hS.1, h2.trans hS.2⟩
    | some c0 =>
      cases c0 with
      | ready pc =>
        cases pc <;> dsimp [SenderStage] at hS ⊢
        · exact ⟨hS.1, h1.trans hS.2.1, h2.trans hS.2.2⟩
        · exact ⟨hS.1, h1.trans hS.2.1, h2.trans hS.2.2⟩
        · exact ⟨h1.trans hS.1, h2.trans hS.2⟩
        · exact ⟨hS.1, h1.trans hS.2.1, h2.trans hS.2.2⟩
        all_goals exact ⟨h1.trans hS.1, h2.trans hS.2⟩
      | waiting h t k =>
        rcases hS with ⟨rfl, pc, hnx, hP⟩
        refine ⟨rfl, pc, hnx, ?_⟩
        cases pc <;> dsimp at hP ⊢
        · exact ⟨hP.1, h1.trans hP.2.1, h2.trans hP.2.2⟩
        · exact ⟨hP.1, h1.trans hP.2.1, h2.trans hP.2.2⟩
        · exact ⟨h1.trans hP.1, h2.trans hP.2⟩
        · exact ⟨hP.1, h1.trans hP.2.1, h2.trans hP.2.2⟩
        all_goals exact ⟨h1.trans hP.1, h2.trans hP.2⟩
  have hRecvPres : ∀ cur mem₁ mem₂,
      (mem₁.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) →
       mem₂.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart)) →
      (mem₁.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) →
       mem₂.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd)) →
      mem₂.cell (chRecvOffsetAddr c.val s.val d.val) = mem₁.cell (chRecvOffsetAddr c.val s.val d.val) →
      mem₂.cell (chHeadAddr c.val s.val d.val) = mem₁.cell (chHeadAddr c.val s.val d.val) →
      RecvStage cur mem₁ → RecvStage cur mem₂ := by
    intro cur mem₁ mem₂ h1 h2 h3 h4 hR hStZ
    have hR0 := hR hStZ
    cases cur with
    | none => exact ⟨h3.trans hR0.1, fun hEZ hHZ => h4.trans (hR0.2 hEZ hHZ)⟩
    | some c0 =>
      cases c0 with
      | ready pc =>
        rcases hR0 with ⟨rpc, rfl, hP⟩
        refine ⟨rpc, rfl, ?_⟩
        cases rpc <;> dsimp at hP ⊢
        · exact h4.trans hP
        · exact h4.trans hP
        · exact ⟨h1 hP.1, h4.trans hP.2⟩
        · exact ⟨hP.1, h4.trans hP.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, h4.trans hP.2.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, fun hEZ => h2 (hP.2.2.1 hEZ), h4.trans hP.2.2.2⟩
        · exact ⟨h3.trans hP.1, hP.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, hP.2.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, hP.2.2⟩
        · exact ⟨h3.trans hP.1, hP.2⟩
        · exact ⟨h3.trans hP.1, fun hEZ hHZ => h4.trans (hP.2 hEZ hHZ)⟩
      | waiting h t k =>
        rcases hR0 with ⟨rfl, rpc, kE, rfl, hnx, hP⟩
        refine ⟨rfl, rpc, kE, rfl, hnx, ?_⟩
        cases rpc <;> dsimp at hP ⊢
        · exact h4.trans hP
        · exact h4.trans hP
        · exact ⟨h1 hP.1, h4.trans hP.2⟩
        · exact ⟨hP.1, h4.trans hP.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, h4.trans hP.2.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, fun hEZ => h2 (hP.2.2.1 hEZ), h4.trans hP.2.2.2⟩
        · exact ⟨h3.trans hP.1, hP.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, hP.2.2⟩
        · exact ⟨hP.1, h3.trans hP.2.1, hP.2.2⟩
        · exact ⟨h3.trans hP.1, hP.2⟩
  refine Run.induction_snoc (fun f =>
    (∀ s' d' c', f.mem.cell (chPrefixAddr s' d' c') = σ₀.cell (chPrefixAddr s' d' c')) ∧
    (∀ b h t k, f.pc b = some (.waiting h t k) →
      t = [] ∧ ∃ pc, (lM.program b).next pc f.mem = .emitGroup h [] k) ∧
    SenderStage (f.pc aS) f.mem ∧
    RecvStage (f.pc aR) f.mem) ?_ ?_ hRun
  · refine ⟨fun _ _ _ => rfl, ?_, ?_, ?_⟩
    · intro b h t k hpc
      simp only [Launch.initial, memExtRingLaunch] at hpc
      cases b with
      | group ct g =>
        rcases ct with ⟨r, pid⟩
        cases pid with
        | nil => simp at hpc
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp at hpc
          | nil => dsimp only at hpc; split_ifs at hpc <;> simp at hpc
      | _ => simp at hpc
    · dsimp only [SenderStage, Launch.initial, lM, memExtRingLaunch, aS, extSenderGroup]
      have hDiv : (2 * c.val) / 2 = c.val := by omega
      have hMod : (2 * c.val) % 2 = 0 := by omega
      simp only [hDiv, hMod, c.isLt, s.isLt, d.isLt, and_self, ↓reduceIte, Option.map_some]
      by_cases hcPos : 0 < c.val
      · rw [if_pos hcPos]; exact ⟨hcPos, trivial⟩
      · rw [if_neg hcPos]; exact ⟨by simp [vStart, hcPos], trivial⟩
    · intro _
      dsimp only [RecvStage, Launch.initial, lM, memExtRingLaunch, aR, extRecvGroup]
      have hDiv : (2 * c.val + 1) / 2 = c.val := by omega
      have hMod : ¬ ((2 * c.val + 1) % 2 = 0) := by omega
      simp only [hDiv, hMod, c.isLt, s.isLt, d.isLt, and_self, ↓reduceIte, Option.map_some]
      refine ⟨_, rfl, ?_⟩
      split_ifs <;> trivial
  · intro _ st0 st1 _ prev ⟨hChP, hWait, hS, hR⟩ mv
    have hInv0 := slM.run_invariants prev
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [slM.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      refine ⟨hChP, ?_, ?_, ?_⟩
      · intro b h t k hpc
        dsimp only at hpc
        by_cases hba : b = a
        · subst hba; simp only [Function.update_self] at hpc
          cases hnx : ((memExtRingLaunch S repairedExtVariant).program b).next pc st0.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h' t' k' =>
            have ht : t' = [] := (slM.singleton b pc st0.mem h' t' k' hnx).2.1
            subst ht
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            rcases hpc with ⟨rfl, rfl, rfl⟩
            exact ⟨rfl, pc, hnx⟩
        · rw [Function.update_of_ne hba] at hpc; exact hWait b h t k hpc
      · by_cases ha : a = aS
        · subst ha
          dsimp only [SenderStage] at hS ⊢
          rw [atPC] at hS
          simp only [Function.update_self, hSNext]
          cases hnx : memExtSenderNext S repairedExtVariant c s d aS pc with
          | finish =>
            simp only [Next.cursor]
            cases pc <;> simp [memExtSenderNext] at hnx
            all_goals (dsimp only at hS; exact hS)
          | emitGroup h t k =>
            have ht : t = [] := (slM.singleton aS pc st0.mem h t k (by rw [hSNext]; exact hnx)).2.1
            subst ht
            simp only [Next.cursor]
            exact ⟨by simp, pc, hnx, hS⟩
        · simp only [Function.update_of_ne (Ne.symm ha)]; exact hS
      · intro hStZ
        by_cases ha : a = aR
        · subst ha
          have hR0 := hR hStZ
          rw [atPC] at hR0
          rcases hR0 with ⟨rpc, rfl, hP⟩
          simp only [Function.update_self, hRNext]
          cases hnx : extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc with
          | finish =>
            simp only [mapNextExt, Next.cursor]
            cases rpc <;> simp [extRecvNext] at hnx
            all_goals first | exact False.elim hP | omega
          | emitGroup h t kE =>
            have ht : t = [] := (extRingProgram_emit_props S repairedExtVariant aR rpc st0.mem h t kE (by
              have hDiv : (2 * c.val + 1) / 2 = c.val := by omega
              have hMod : ¬ ((2 * c.val + 1) % 2 = 0) := by omega
              have hChE : (2 * c.val + 1) / 2 < S.toExtRingSchema.numChannels := by rw [hDiv]; exact c.isLt
              have hdE : d.val < S.toExtRingSchema.numRanks := d.isLt
              have hsE : s.val < S.toExtRingSchema.numRanks := s.isLt
              simp only [extRingLaunch, extRingProgram, aR, extRecvGroup, dif_pos hChE, if_neg hMod, dif_pos hdE, dif_pos hsE]
              simpa [hDiv] using hnx)).1
            subst ht
            simp only [mapNextExt, Next.cursor]
            refine ⟨by simp, rpc, kE, rfl, hnx, ?_⟩
            cases rpc <;> simp [extRecvNext] at hnx
            all_goals (dsimp only at hP; exact hP)
        · simp only [Function.update_of_ne (Ne.symm ha)]; exact hR hStZ
    | @fire a h t k final vals atPC _ hevs =>
      obtain ⟨rfl, pc_a, hnx_a⟩ := hWait a h t k atPC
      obtain ⟨-, -, hni⟩ := hInv0.2.2.2 a h [] k atPC
      cases hevs with
      | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hWriteOwn : ∀ p, mem.cell p ≠ st0.mem.cell p →
            p.region.name ≠ "channel_prefix_matrix" ∧
            (∀ c' s' d', p = chStartOff c' s' d' → a = extSenderGroup c' s' d') ∧
            (∀ c' s' d', p = chEndOff c' s' d' → a = extSenderGroup c' s' d') ∧
            (∀ c' s' d', p = chRecvOffsetAddr c' s' d' → a = extRecvGroup c' d' s') ∧
            (∀ c' s' d', p = chHeadAddr c' s' d' → a = extRecvGroup c' d' s') := by
          intro p hne
          cases hfire with
          | load => exact absurd rfl hne
          | wait => exact absurd rfl hne
          | fence => exact absurd rfl hne
          | store _ q m _ =>
            have hq : p = q := by
              by_contra hneq; exact hne (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneq])
            subst hq
            exact memExtRingLaunch_emit_write_owner S a pc_a st0.mem _ k hnx_a p .store m (by simp [Event.accesses]) rfl
          | update _ q m _ =>
            have hq : p = q := by
              by_contra hneq; exact hne (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneq])
            subst hq
            exact memExtRingLaunch_emit_write_owner S a pc_a st0.mem _ k hnx_a p .update m (by simp [Event.accesses]) rfl
          | bump _ b _ _ =>
            exact False.elim (memExtRingProgram_no_bump S a pc_a st0.mem _ [] k hnx_a b rfl)
          | discardAdd _ _ _ _ _ _ =>
            exact False.elim (memExtRingProgram_no_bump S a pc_a st0.mem _ [] k hnx_a _ rfl)
          | initiate => exact absurd rfl (hni _)
        have hChP' : ∀ s' d' c', mem.cell (chPrefixAddr s' d' c') = σ₀.cell (chPrefixAddr s' d' c') := by
          intro s' d' c'
          by_cases hEq : mem.cell (chPrefixAddr s' d' c') = st0.mem.cell (chPrefixAddr s' d' c')
          · exact hEq.trans (hChP s' d' c')
          · exact absurd rfl (hWriteOwn _ hEq).1
        have hWait' : ∀ b h' t' k', (Function.update st0.pc a (some (.ready (k [v_f])))) b = some (.waiting h' t' k') →
            t' = [] ∧ ∃ pc', (lM.program b).next pc' mem = .emitGroup h' [] k' := by
          intro b h' t' k' hpc
          by_cases hba : b = a
          · subst hba; simp at hpc
          · rw [Function.update_of_ne hba] at hpc
            exact hWait b h' t' k' hpc
        have hStPres : a ≠ aS → mem.cell (chStartOff c.val s.val d.val) = st0.mem.cell (chStartOff c.val s.val d.val) ∧
            mem.cell (chEndOff c.val s.val d.val) = st0.mem.cell (chEndOff c.val s.val d.val) := by
          intro hne
          constructor
          · by_contra hdiff; exact hne ((hWriteOwn _ hdiff).2.1 c.val s.val d.val rfl)
          · by_contra hdiff; exact hne ((hWriteOwn _ hdiff).2.2.1 c.val s.val d.val rfl)
        have hRPres : a ≠ aR → mem.cell (chRecvOffsetAddr c.val s.val d.val) = st0.mem.cell (chRecvOffsetAddr c.val s.val d.val) ∧
            mem.cell (chHeadAddr c.val s.val d.val) = st0.mem.cell (chHeadAddr c.val s.val d.val) := by
          intro hne
          constructor
          · by_contra hdiff; exact hne ((hWriteOwn _ hdiff).2.2.2.1 c.val s.val d.val rfl)
          · by_contra hdiff; exact hne ((hWriteOwn _ hdiff).2.2.2.2 c.val s.val d.val rfl)
        refine ⟨hChP', hWait', ?_, ?_⟩
        · -- Update `SenderStage`
          by_cases ha : a = aS
          · subst ha
            dsimp only [SenderStage] at hS ⊢
            rw [atPC] at hS
            rcases hS with ⟨-, pcS, hnxS, hPS⟩
            simp only [Function.update_self]
            cases pcS with
            | sLdChStart =>
              simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
              obtain ⟨rfl, -, rfl⟩ := hnxS
              cases hfire with
              | load _ _ _ =>
                refine ⟨?_, hPS.2.1, hPS.2.2⟩
                simp [vStart, if_pos hPS.1, readNatLoad, hChP]
            | sStStartOff chSt =>
              simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
              obtain ⟨rfl, -, rfl⟩ := hnxS
              cases hfire with
              | store _ _ _ _ =>
                refine ⟨?_, ?_⟩
                · simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, hPS.1]
                · rw [show (lM.cells.put st0.mem (chStartOff c.val s.val d.val) _).cell (chEndOff c.val s.val d.val) =
                    st0.mem.cell (chEndOff c.val s.val d.val) by
                      simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne (chEndOff_ne_chStartOff c.val s.val d.val c.val s.val d.val)]]
                  exact hPS.2.2
            | sLdChEnd chSt =>
              simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
              obtain ⟨rfl, -, rfl⟩ := hnxS
              cases hfire with
              | load _ _ _ =>
                refine ⟨?_, hPS.1, hPS.2⟩
                simp [vEnd, readNatLoad, hChP]
            | sStEndOff chSt chEn =>
              simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
              obtain ⟨rfl, -, rfl⟩ := hnxS
              cases hfire with
              | store _ _ _ _ =>
                have hBoth : (lM.cells.put st0.mem (chEndOff c.val s.val d.val) (.of .nat (encodeOffset chEn))).cell
                      (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
                    (lM.cells.put st0.mem (chEndOff c.val s.val d.val) (.of .nat (encodeOffset chEn))).cell
                      (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) := by
                  constructor
                  · rw [show (lM.cells.put st0.mem (chEndOff c.val s.val d.val) _).cell (chStartOff c.val s.val d.val) =
                      st0.mem.cell (chStartOff c.val s.val d.val) by
                        simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                          Function.update_of_ne (chStartOff_ne_chEndOff c.val s.val d.val c.val s.val d.val)]]
                    exact hPS.2.1
                  · simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell, hPS.1]
                split_ifs
                · exact hBoth
                · unfold memExtSenderEnterChunk; split_ifs <;> exact hBoth
            | sScanTok idx routed =>
              simp only [memExtSenderNext] at hnxS
              by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
              · rw [dif_pos hIdx] at hnxS
                simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with
                | load _ _ _ => dsimp only; split_ifs <;> exact hPS
              · rw [dif_neg hIdx] at hnxS; cases hnxS
            | sSendHead idx routed shVal =>
              simp only [memExtSenderNext] at hnxS
              by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
              · rw [dif_pos hIdx] at hnxS
                simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with
                | store _ _ _ _ =>
                  have hBoth : (lM.cells.put st0.mem (chSendHeadAddr s.val ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val) (.of .int shVal)).cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
                      (lM.cells.put st0.mem (chSendHeadAddr s.val ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val) (.of .int shVal)).cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) := by
                    simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                      Function.update_of_ne (chStartOff_ne_chSendHeadAddr c.val s.val d.val s.val ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val),
                      Function.update_of_ne (chEndOff_ne_chSendHeadAddr c.val s.val d.val s.val ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val), hPS.1, hPS.2]
                  dsimp only
                  split_ifs
                  · exact hBoth
                  · unfold memExtSenderEnterChunk; split_ifs <;> exact hBoth
              · rw [dif_neg hIdx] at hnxS; cases hnxS
            | sWaitHead routed b =>
              simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
              obtain ⟨rfl, -, rfl⟩ := hnxS
              cases hfire with | wait _ _ _ _ _ _ _ => dsimp only; split_ifs; exact hPS
            | sWriteField routed b k0 f0 =>
              simp only [memExtSenderNext] at hnxS
              by_cases hf : f0 < S.numFields
              · rw [dif_pos hf] at hnxS
                by_cases hk : k0 < routed.length
                · rw [dif_pos hk] at hnxS
                  simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                  cases hfire with
                  | store _ _ _ _ =>
                    have hne1 : chStartOff c.val s.val d.val ≠ S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ :=
                      fun heq => S.slotAddr_not_meta c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [← heq]; exact Or.inl rfl)
                    have hne2 : chEndOff c.val s.val d.val ≠ S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ :=
                      fun heq => S.slotAddr_not_meta c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [← heq]; exact Or.inr (Or.inl rfl))
                    have hBoth : (lM.cells.put st0.mem (S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩) (S.tokItemVal s (routed[k0]'hk) d ⟨f0, hf⟩)).cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
                        (lM.cells.put st0.mem (S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩) (S.tokItemVal s (routed[k0]'hk) d ⟨f0, hf⟩)).cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) := by
                      simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne hne1, Function.update_of_ne hne2, hPS.1, hPS.2]
                    dsimp only; split_ifs <;> exact hBoth
                · rw [dif_neg hk] at hnxS; cases hnxS
              · rw [dif_neg hf] at hnxS; cases hnxS
            | sTail routed b =>
              simp only [memExtSenderNext, repairedExtVariant] at hnxS
              obtain ⟨rfl, -, rfl⟩ := hnxS
              cases hfire with
              | store _ _ _ _ =>
                have hBoth : (lM.cells.put st0.mem (chTailAddr c.val s.val d.val) (.of .nat (S.toExtRingSchema.chunkEnd routed.length b))).cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) ∧
                    (lM.cells.put st0.mem (chTailAddr c.val s.val d.val) (.of .nat (S.toExtRingSchema.chunkEnd routed.length b))).cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) := by
                  simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                    Function.update_of_ne (chStartOff_ne_chTailAddr c.val s.val d.val c.val s.val d.val),
                    Function.update_of_ne (chEndOff_ne_chTailAddr c.val s.val d.val c.val s.val d.val), hPS.1, hPS.2]
                dsimp only; unfold memExtSenderEnterChunk; split_ifs <;> exact hBoth
            | rExt _ | done => simp [memExtSenderNext] at hnxS
          · simp only [Function.update_of_ne (Ne.symm ha)]
            obtain ⟨h1, h2⟩ := hStPres ha
            exact hSenderPres _ st0.mem mem h1 h2 hS
        · -- Update `RecvStage`
          by_cases ha : a = aR
          · subst ha
            intro hStZ
            have hR0 := hR hStZ
            rw [atPC] at hR0
            rcases hR0 with ⟨-, rpc, kE, rfl, hnxR, hPR⟩
            have hSameSE := hStPres (extSenderGroup_ne_extRecvGroup c.val s.val d.val c.val d.val s.val).symm
            simp only [Function.update_self]
            refine ⟨kE [v_f], rfl, ?_⟩
            cases rpc with
            | rLdRankPrefix =>
              simp only [extRecvNext, repairedExtVariant, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with | load _ _ _ => exact hPR
            | rWaitStart rOff =>
              simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | wait _ _ _ _ _ old hread henab =>
                refine ⟨?_, hPR⟩
                simp only [Machine.count?] at hread
                have hne0 : old ≠ 0 := by simpa [Cmp.holds] using henab
                rcases (hSenderMemCases _ _ hS).1 with hZ | hV
                · rw [hZ, hStZ, MemCell.readAs_of_same] at hread; cases hread; exact absurd rfl hne0
                · exact hV
            | rLdStart rOff =>
              simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | load _ _ _ =>
                refine ⟨?_, hPR.2⟩
                rw [hPR.1]
                rfl
            | rStRecvChOff rOff chSt =>
              simp only [extRecvNext, repairedExtVariant, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | store _ _ _ _ =>
                refine ⟨hPR.1, ?_, ?_⟩
                · simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, hPR.1]
                · rw [show (lM.cells.put st0.mem (chRecvOffsetAddr c.val s.val d.val) _).cell (chHeadAddr c.val s.val d.val) =
                    st0.mem.cell (chHeadAddr c.val s.val d.val) by
                      simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne (chHeadAddr_ne_chRecvOffsetAddr c.val s.val d.val c.val s.val d.val)]]
                  exact hPR.2
            | rWaitEnd rOff chSt =>
              simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | wait _ _ _ _ _ old hread henab =>
                refine ⟨hPR.1, hPR.2.1, fun hEZ => ?_, hPR.2.2⟩
                simp only [Machine.count?] at hread
                have hne0 : old ≠ 0 := by simpa [Cmp.holds] using henab
                rcases (hSenderMemCases _ _ hS).2 with hZ | hV
                · rw [hZ, hEZ, MemCell.readAs_of_same] at hread; cases hread; exact absurd rfl hne0
                · exact hV
            | rLdEnd rOff chSt =>
              simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | load _ _ _ =>
                dsimp only
                split_ifs with hrem
                · refine ⟨hPR.2.1, fun hEZ => ?_⟩
                  rw [hPR.2.2.1 hEZ, hPR.1]
                  rfl
                · refine ⟨hPR.2.1, fun hEZ hHZ => ?_⟩
                  have hRem0 : vEnd - vStart = 0 := by
                    rw [hPR.2.2.1 hEZ, hPR.1] at hrem
                    exact Nat.eq_zero_of_not_pos hrem
                  rw [hRem0, hPR.2.2.2, hHZ]
            | rWaitTail baseOff rem b =>
              simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | wait _ _ _ _ _ _ _ =>
                dsimp only
                rw [if_pos hFields]
                exact ⟨hFields, hPR⟩
            | rLdField baseOff rem b k0 f0 =>
              simp only [extRecvNext] at hnxR
              by_cases hf : f0 < S.toExtRingSchema.numFields
              · rw [dif_pos hf] at hnxR
                simp only [Next.emitGroup.injEq] at hnxR; obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with | load _ _ _ => exact hPR
              · rw [dif_neg hf] at hnxR; cases hnxR
            | rStOut baseOff rem b k0 f0 val =>
              simp only [extRecvNext] at hnxR
              by_cases hf : f0 < S.toExtRingSchema.numFields
              · rw [dif_pos hf] at hnxR
                simp only [Next.emitGroup.injEq] at hnxR; obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with
                | store _ _ _ _ =>
                  have hneRCO : chRecvOffsetAddr c.val s.val d.val ≠ S.outAddr d.val (baseOff + k0) ⟨f0, hf⟩ :=
                    fun heq => S.outAddr_not_meta d.val (baseOff + k0) ⟨f0, hf⟩ (by rw [← heq]; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
                  have hRCO' : (lM.cells.put st0.mem (S.outAddr d.val (baseOff + k0) ⟨f0, hf⟩) val).cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart := by
                    simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneRCO, hPR.2.1]
                  dsimp only
                  split_ifs with hf1 hk1
                  · exact ⟨hf1, hRCO', hPR.2.2⟩
                  · exact ⟨hFields, hRCO', hPR.2.2⟩
                  · exact ⟨hRCO', hPR.2.2⟩
              · rw [dif_neg hf] at hnxR; cases hnxR
            | rStHead baseOff rem b =>
              simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
              obtain ⟨rfl, -, rfl⟩ := hnxR
              cases hfire with
              | store _ _ _ _ =>
                have hRCO' : (lM.cells.put st0.mem (chHeadAddr c.val s.val d.val) (.of .nat (S.toExtRingSchema.chunkEnd rem b))).cell (chRecvOffsetAddr c.val s.val d.val) = .of .nat vStart := by
                  simp [lM, memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                    Function.update_of_ne (chRecvOffsetAddr_ne_chHeadAddr c.val s.val d.val c.val s.val d.val), hPR.1]
                split_ifs with hMore
                · exact ⟨hRCO', hPR.2⟩
                · refine ⟨hRCO', fun hEZ _ => ?_⟩
                  have hEqRem := hPR.2 hEZ
                  have hMin : S.toExtRingSchema.chunkEnd rem b = rem := by
                    unfold ExtRingSchema.chunkEnd; omega
                  simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell]
                  rw [hMin, hEqRem]
            | _ => exact False.elim hPR
          · simp only [Function.update_of_ne (Ne.symm ha)]
            obtain ⟨h3, h4⟩ := hRPres ha
            have h1 : st0.mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) →
                mem.cell (chStartOff c.val s.val d.val) = .of .nat (encodeOffset vStart) := by
              intro hEq
              by_cases haS : a = aS
              · subst haS
                -- Even if `aS` fired, once `chStartOff` is `encodeOffset vStart` (`≠ 0`), `aS` never overwrites it with anything else!
                -- Wait: `aS` only writes `chStartOff` at `.sStStartOff vStart` with `encodeOffset vStart`!
                by_cases hdiff : mem.cell (chStartOff c.val s.val d.val) = st0.mem.cell (chStartOff c.val s.val d.val)
                · exact hdiff.trans hEq
                · rw [atPC] at hS
                  rcases hS with ⟨-, pcS, hnxS, hPS⟩
                  cases pcS with
                  | sStStartOff chSt =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, hPS.1]
                  | sStEndOff _ _ =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne (chStartOff_ne_chEndOff c.val s.val d.val c.val s.val d.val)]) hdiff
                  | sSendHead idx _ _ =>
                    simp only [memExtSenderNext] at hnxS
                    by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                    · rw [dif_pos hIdx] at hnxS
                      simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                      cases hfire with
                      | store _ _ _ _ =>
                        exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                          Function.update_of_ne (chStartOff_ne_chSendHeadAddr c.val s.val d.val s.val ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val)]) hdiff
                    · rw [dif_neg hIdx] at hnxS; cases hnxS
                  | sWriteField routed _ k0 f0 =>
                    simp only [memExtSenderNext] at hnxS
                    by_cases hf : f0 < S.numFields
                    · rw [dif_pos hf] at hnxS
                      by_cases hk : k0 < routed.length
                      · rw [dif_pos hk] at hnxS
                        simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                        cases hfire with
                        | store _ _ _ _ =>
                          have hne : chStartOff c.val s.val d.val ≠ S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ :=
                            fun heq => S.slotAddr_not_meta c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [← heq]; exact Or.inl rfl)
                          exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                            Function.update_of_ne hne]) hdiff
                      · rw [dif_neg hk] at hnxS; cases hnxS
                    · rw [dif_neg hf] at hnxS; cases hnxS
                  | sTail _ _ =>
                    simp only [memExtSenderNext, repairedExtVariant] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne (chStartOff_ne_chTailAddr c.val s.val d.val c.val s.val d.val)]) hdiff
                  | sLdChStart | sLdChEnd _ =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with | load _ _ _ => exact absurd rfl hdiff
                  | sScanTok idx _ =>
                    simp only [memExtSenderNext] at hnxS
                    by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                    · rw [dif_pos hIdx] at hnxS
                      simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                      cases hfire with | load _ _ _ => exact absurd rfl hdiff
                    · rw [dif_neg hIdx] at hnxS; cases hnxS
                  | sWaitHead _ _ =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with | wait _ _ _ _ _ _ _ => exact absurd rfl hdiff
                  | rExt _ | done => simp [memExtSenderNext] at hnxS
              · exact (hStPres haS).1.trans hEq
            have h2 : st0.mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) →
                mem.cell (chEndOff c.val s.val d.val) = .of .nat (encodeOffset vEnd) := by
              intro hEq
              by_cases haS : a = aS
              · subst haS
                by_cases hdiff : mem.cell (chEndOff c.val s.val d.val) = st0.mem.cell (chEndOff c.val s.val d.val)
                · exact hdiff.trans hEq
                · rw [atPC] at hS
                  rcases hS with ⟨-, pcS, hnxS, hPS⟩
                  cases pcS with
                  | sStEndOff _ chEn =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, hPS.1]
                  | sStStartOff _ =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne (chEndOff_ne_chStartOff c.val s.val d.val c.val s.val d.val)]) hdiff
                  | sSendHead idx _ _ =>
                    simp only [memExtSenderNext] at hnxS
                    by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                    · rw [dif_pos hIdx] at hnxS
                      simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                      cases hfire with
                      | store _ _ _ _ =>
                        exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                          Function.update_of_ne (chEndOff_ne_chSendHeadAddr c.val s.val d.val s.val ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val)]) hdiff
                    · rw [dif_neg hIdx] at hnxS; cases hnxS
                  | sWriteField routed _ k0 f0 =>
                    simp only [memExtSenderNext] at hnxS
                    by_cases hf : f0 < S.numFields
                    · rw [dif_pos hf] at hnxS
                      by_cases hk : k0 < routed.length
                      · rw [dif_pos hk] at hnxS
                        simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                        cases hfire with
                        | store _ _ _ _ =>
                          have hne : chEndOff c.val s.val d.val ≠ S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ :=
                            fun heq => S.slotAddr_not_meta c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ (by rw [← heq]; exact Or.inr (Or.inl rfl))
                          exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                            Function.update_of_ne hne]) hdiff
                      · rw [dif_neg hk] at hnxS; cases hnxS
                    · rw [dif_neg hf] at hnxS; cases hnxS
                  | sTail _ _ =>
                    simp only [memExtSenderNext, repairedExtVariant] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne (chEndOff_ne_chTailAddr c.val s.val d.val c.val s.val d.val)]) hdiff
                  | sLdChStart | sLdChEnd _ =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with | load _ _ _ => exact absurd rfl hdiff
                  | sScanTok idx _ =>
                    simp only [memExtSenderNext] at hnxS
                    by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                    · rw [dif_pos hIdx] at hnxS
                      simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                      cases hfire with | load _ _ _ => exact absurd rfl hdiff
                    · rw [dif_neg hIdx] at hnxS; cases hnxS
                  | sWaitHead _ _ =>
                    simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS
                    obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with | wait _ _ _ _ _ _ _ => exact absurd rfl hdiff
                  | rExt _ | done => simp [memExtSenderNext] at hnxS
              · exact (hStPres haS).2.trans hEq
            exact hRecvPres _ st0.mem mem h1 h2 h3 h4 hR
    | deliver hout _ _ _ _ _ _ => rw [hInv0.1] at hout; simp at hout

private theorem memExtRingLaunch_emit_tail_tok_owner (S : MemExtRingSchema) (a : Agent)
    (pc : MemExtPC S.numTokens) (σ : DistState) (h : Emission) (k : List (Option MemCell) → MemExtPC S.numTokens)
    (hnx : ((memExtRingLaunch S repairedExtVariant).program a).next pc σ = .emitGroup h [] k)
    (p : Addr) (ak : AccessKind) (m : Mode) (hacc : (ak, p, m) ∈ h.event.accesses) (hwr : ak.writes = Bool.true) :
    p.region.name ≠ "is_token_in_rank" ∧
    (∀ c s d, p = chTailAddr c s d → a = extSenderGroup c s d) := by
  dsimp [memExtRingLaunch, memExtRingProgram] at hnx
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at hnx
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at hnx
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at hnx
      | nil =>
        dsimp only at hnx
        by_cases hCh : bx / 2 < S.numChannels
        · simp only [dif_pos hCh] at hnx
          by_cases hEv : bx % 2 = 0
          · simp only [if_pos hEv] at hnx
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at hnx
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at hnx
                have hBx : 2 * (bx / 2) = bx := by omega
                cases pc with
                | sStStartOff _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mStNat, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, rfl, -⟩
                  exact ⟨by simp [chStartOff], fun _ _ _ heq => by simp [chStartOff, chTailAddr] at heq⟩
                | sStEndOff _ _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mStNat, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, rfl, -⟩
                  exact ⟨by simp [chEndOff], fun _ _ _ heq => by simp [chEndOff, chTailAddr] at heq⟩
                | sSendHead idx _ _ =>
                  simp only [memExtSenderNext] at hnx
                  by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens ⟨bx / 2, hCh⟩).length
                  · rw [dif_pos hIdx] at hnx
                    simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    simp only [mStInt, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                    rcases hacc with ⟨rfl, rfl, -⟩
                    exact ⟨by simp [chSendHeadAddr], fun _ _ _ heq => by simp [chSendHeadAddr, chTailAddr] at heq⟩
                  · rw [dif_neg hIdx] at hnx; cases hnx
                | sWriteField routed _ k0 f0 =>
                  simp only [memExtSenderNext] at hnx
                  by_cases hf : f0 < S.numFields
                  · rw [dif_pos hf] at hnx
                    by_cases hk : k0 < routed.length
                    · rw [dif_pos hk] at hnx
                      simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      simp only [mStCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                      rcases hacc with ⟨rfl, rfl, -⟩
                      refine ⟨fun hEq => by
                          have hSp := S.slotAddr_space (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩
                          cases hP : S.slotAddr (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ with
                          | mk sp reg off =>
                            rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                            exact S.slotAddr_ne_isTok (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩ g
                              (Nat.unpair off).1 (Nat.unpair off).2 (by
                                rw [hP, isTokenInRankAddr]; congr 1
                                · cases reg; dsimp only at hEq; subst hEq; rfl
                                · exact (Nat.pair_unpair off).symm),
                        fun c s d heq => False.elim (S.slotAddr_not_meta (bx / 2) r g (k0 % S.ringCap) ⟨f0, hf⟩
                          (by rw [heq]; exact Or.inr (Or.inr (Or.inl rfl))))⟩
                    · rw [dif_neg hk] at hnx; cases hnx
                  · rw [dif_neg hf] at hnx; cases hnx
                | sTail _ _ =>
                  simp only [memExtSenderNext, repairedExtVariant] at hnx
                  obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mStNat, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, rfl, -⟩
                  refine ⟨by simp [chTailAddr], fun c s d heq => ?_⟩
                  obtain ⟨hc, hs, hd⟩ := chTailAddr_inj heq
                  simp [extSenderGroup, ← hc, ← hs, ← hd, hBx]
                | sLdChStart | sLdChEnd _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
                | sScanTok idx _ =>
                  simp only [memExtSenderNext] at hnx
                  by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens ⟨bx / 2, hCh⟩).length
                  · rw [dif_pos hIdx] at hnx
                    simp only [Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    simp only [mLdCell, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                    rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
                  · rw [dif_neg hIdx] at hnx; cases hnx
                | sWaitHead _ _ =>
                  simp only [memExtSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                  simp only [mWaitGe, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  rcases hacc with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hwr
                | rExt _ | done => simp [memExtSenderNext] at hnx
              · simp only [dif_neg hg] at hnx; cases hnx
            · simp only [dif_neg hr] at hnx; cases hnx
          · simp only [if_neg hEv] at hnx
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at hnx
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at hnx
                cases pc with
                | rExt rpc =>
                  cases rpc with
                  | rStRecvChOff _ _ =>
                    simp only [extRecvNext, mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      exact ⟨by simp [chRecvOffsetAddr], fun _ _ _ heq => by simp [chRecvOffsetAddr, chTailAddr] at heq⟩
                  | rStOut baseOff _ _ k0 f0 _ =>
                    simp only [extRecvNext] at hnx
                    by_cases hf : f0 < S.toExtRingSchema.numFields
                    · rw [dif_pos hf] at hnx
                      simp only [mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      cases hacc with
                      | tail _ h' => cases h'
                      | head =>
                        refine ⟨fun hEq => by
                            have hSp := S.outAddr_space r (baseOff + k0) ⟨f0, hf⟩
                            cases hP : S.outAddr r (baseOff + k0) ⟨f0, hf⟩ with
                            | mk sp reg off =>
                              rw [hP] at hSp hEq; dsimp only at hSp hEq; subst hSp
                              exact S.outAddr_ne_isTok r (baseOff + k0) ⟨f0, hf⟩ r
                                (Nat.unpair off).1 (Nat.unpair off).2 (by
                                  rw [hP, isTokenInRankAddr]; congr 1
                                  · cases reg; dsimp only at hEq; subst hEq; rfl
                                  · exact (Nat.pair_unpair off).symm),
                          fun c s d heq => False.elim (S.outAddr_not_meta r (baseOff + k0) ⟨f0, hf⟩
                            (by rw [heq]; exact Or.inr (Or.inr (Or.inl rfl))))⟩
                    · rw [dif_neg hf] at hnx; simp [mapNextExt] at hnx
                  | rStHead _ _ _ =>
                    simp only [extRecvNext, mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    cases hacc with
                    | tail _ h' => cases h'
                    | head =>
                      exact ⟨by simp [chHeadAddr], fun _ _ _ heq => by simp [chHeadAddr, chTailAddr] at heq⟩
                  | rLdField _ _ _ _ _ =>
                    simp only [extRecvNext] at hnx; split_ifs at hnx
                    · simp only [mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      cases hacc with
                      | tail _ h' => cases h'
                      | head => simp [AccessKind.writes] at hwr
                    · simp [mapNextExt] at hnx
                  | rLdRankPrefix | rLdStart _ | rLdEnd _ _ | rWaitStart _ | rWaitEnd _ _ | rWaitTail _ _ _ =>
                    simp only [extRecvNext, mapNextExt, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                    cases hacc with
                    | tail _ h' => cases h'
                    | head => simp [AccessKind.writes] at hwr
                  | _ => simp [extRecvNext, mapNextExt] at hnx
                | _ => cases hnx
              · simp only [dif_neg hg] at hnx; cases hnx
            · simp only [dif_neg hr] at hnx; cases hnx
        · simp only [dif_neg hCh] at hnx; cases hnx

/-- Upward-corrupted `channel_prefix_matrix` hang lemma: if channel `(c, s, d)` starts with
zeroed `chStartOff`/`chEndOff`/`chTailAddr`, valid `is_token_in_rank` cells on `(s, d)`, and
`S.chRouteLen c s d < vEnd - vStart`, then `memExtRingLaunch S repairedExtVariant` admits NO
complete run from `σ₀`: the sender's `channel_tail_idx` never exceeds `S.chRouteLen c s d`
(computed from the unchanged `is_token_in_rank`), while the receiver drains `rem = vEnd - vStart`
and blocks indefinitely on `channel_tail_idx ≥ chunkEnd rem b` before reaching `.done`. -/
private theorem memExtRingLaunch_upwardChPrefix_not_complete (S : MemExtRingSchema)
    (hFields : 0 < S.numFields) (σ₀ : DistState)
    (c : Fin S.numChannels) (s d : Fin S.numRanks)
    (hStZ : σ₀.cell (chStartOff c.val s.val d.val) = .of .nat 0)
    (hEnZ : σ₀.cell (chEndOff c.val s.val d.val) = .of .nat 0)
    (hTailZ : σ₀.cell (chTailAddr c.val s.val d.val) = .of .nat 0)
    (hHdZ : σ₀.cell (chHeadAddr c.val s.val d.val) = .of .nat 0)
    (hIsTok : ∀ t : Fin S.numTokens,
      σ₀.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (S.tokenToRank s t d))
    (hRemGt : S.chRouteLen c s d <
      ((σ₀.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0 -
      (if 0 < c.val then ((σ₀.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0))
    {sched : Schedule} {f : Config (MemExtPC S.numTokens)}
    (hRun : Run (memExtRingLaunch S repairedExtVariant)
      ((memExtRingLaunch S repairedExtVariant).initial σ₀) sched f) :
    ¬ Complete f := by
  let lM := memExtRingLaunch S repairedExtVariant
  have slM := memExtRing_singleton S repairedExtVariant
  let aS := extSenderGroup c.val s.val d.val
  let aR := extRecvGroup c.val d.val s.val
  let vStart := if 0 < c.val then ((σ₀.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0
  let vEnd := ((σ₀.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0
  have hSNext : ∀ pc σ, ((memExtRingLaunch S repairedExtVariant).program aS).next pc σ =
      memExtSenderNext S repairedExtVariant c s d aS pc := by
    intro pc σ
    have hDiv : (2 * c.val) / 2 = c.val := by omega
    have hMod : (2 * c.val) % 2 = 0 := by omega
    have hCh' : (2 * c.val) / 2 < S.numChannels := by rw [hDiv]; exact c.isLt
    simp only [memExtRingLaunch, memExtRingProgram, aS, extSenderGroup,
      dif_pos hCh', if_pos hMod, dif_pos s.isLt, dif_pos d.isLt]
    congr 1; exact Fin.ext hDiv
  have hRNext : ∀ rpc σ, ((memExtRingLaunch S repairedExtVariant).program aR).next (.rExt rpc) σ =
      mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc) := by
    intro rpc σ
    have hDiv : (2 * c.val + 1) / 2 = c.val := by omega
    have hMod : ¬ ((2 * c.val + 1) % 2 = 0) := by omega
    have hCh' : (2 * c.val + 1) / 2 < S.numChannels := by rw [hDiv]; exact c.isLt
    simp only [memExtRingLaunch, memExtRingProgram, aR, extRecvGroup,
      dif_pos hCh', if_neg hMod, dif_pos d.isLt, dif_pos s.isLt]
    congr 1; congr 1; exact Fin.ext hDiv
  let SenderBoundPC : MemExtPC S.numTokens → Prop
    | .sScanTok idx routed =>
      routed = ((S.chSliceTokens c).take idx).filter (fun t => S.tokenToRank s t d)
    | .sSendHead idx routed _ =>
      routed = ((S.chSliceTokens c).take (idx + 1)).filter (fun t => S.tokenToRank s t d)
    | .sWaitHead routed _ | .sWriteField routed _ _ _ | .sTail routed _ =>
      routed.length ≤ S.chRouteLen c s d
    | _ => True
  let SenderBound : Option (Cursor (MemExtPC S.numTokens)) → Prop
    | none => True
    | some (.ready pc) => SenderBoundPC pc
    | some (.waiting h t k) =>
      t = [] ∧ ∃ pc, memExtSenderNext S repairedExtVariant c s d aS pc = .emitGroup h [] k ∧
        SenderBoundPC pc
  let RecvBlockedPC : ExtPC → DistState → Prop
    | .rLdRankPrefix, mem | .rWaitStart _, mem | .rLdStart _, mem
    | .rStRecvChOff _ _, mem | .rWaitEnd _ _, mem | .rLdEnd _ _, mem =>
      mem.cell (chHeadAddr c.val s.val d.val) = .of .nat 0
    | .rWaitTail _ _ _, _ => True
    | .rLdField _ rem b _ f0, _ | .rStOut _ rem b _ f0 _, _ =>
      f0 < S.numFields ∧ rem = vEnd - vStart ∧ S.toExtRingSchema.chunkEnd rem b ≤ S.chRouteLen c s d
    | .rStHead _ rem b, _ =>
      rem = vEnd - vStart ∧ S.toExtRingSchema.chunkEnd rem b ≤ S.chRouteLen c s d
    | .done, _ => False
    | _, _ => False
  let RecvBlocked : Option (Cursor (MemExtPC S.numTokens)) → DistState → Prop
    | none, _ => False
    | some (.ready pc), mem => ∃ rpc, pc = .rExt rpc ∧ RecvBlockedPC rpc mem
    | some (.waiting h t k), mem =>
      t = [] ∧ ∃ rpc kE, k = (fun vs => .rExt (kE vs)) ∧
        extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc = .emitGroup h [] kE ∧
        RecvBlockedPC rpc mem
  have hRecvBlockedPres : ∀ cur mem₁ mem₂,
      mem₂.cell (chHeadAddr c.val s.val d.val) = mem₁.cell (chHeadAddr c.val s.val d.val) →
      RecvBlocked cur mem₁ → RecvBlocked cur mem₂ := by
    intro cur mem₁ mem₂ hHd hRB
    cases cur with
    | none => exact False.elim hRB
    | some c0 =>
      cases c0 with
      | ready pc =>
        rcases hRB with ⟨rpc, rfl, hP⟩
        refine ⟨rpc, rfl, ?_⟩
        cases rpc <;> dsimp only [RecvBlockedPC] at hP ⊢
        all_goals first | exact hHd.trans hP | exact hP
      | waiting h t k =>
        rcases hRB with ⟨rfl, rpc, kE, rfl, hnx, hP⟩
        refine ⟨rfl, rpc, kE, rfl, hnx, ?_⟩
        cases rpc <;> dsimp only [RecvBlockedPC] at hP ⊢
        all_goals first | exact hHd.trans hP | exact hP
  have hInv :
      (∀ t : Fin S.numTokens, f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (S.tokenToRank s t d)) ∧
      (∃ n, n ≤ S.chRouteLen c s d ∧ f.mem.cell (chTailAddr c.val s.val d.val) = .of .nat n) ∧
      SenderBound (f.pc aS) ∧
      RecvBlocked (f.pc aR) f.mem := by
    refine Run.induction_snoc (fun st =>
      (∀ t : Fin S.numTokens, st.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (S.tokenToRank s t d)) ∧
      (∃ n, n ≤ S.chRouteLen c s d ∧ st.mem.cell (chTailAddr c.val s.val d.val) = .of .nat n) ∧
      SenderBound (st.pc aS) ∧
      RecvBlocked (st.pc aR) st.mem) ?_ ?_ hRun
    · refine ⟨hIsTok, ⟨0, Nat.zero_le _, hTailZ⟩, ?_, ?_⟩
      · dsimp only [SenderBound, SenderBoundPC, Launch.initial, memExtRingLaunch, aS, extSenderGroup]
        have hDiv : (2 * c.val) / 2 = c.val := by omega
        have hMod : (2 * c.val) % 2 = 0 := by omega
        simp only [hDiv, hMod, c.isLt, s.isLt, d.isLt, and_self, ↓reduceIte, Option.map_some]
        split_ifs <;> trivial
      · dsimp only [RecvBlocked, RecvBlockedPC, Launch.initial, memExtRingLaunch, aR, extRecvGroup]
        have hDiv : (2 * c.val + 1) / 2 = c.val := by omega
        have hMod : ¬ ((2 * c.val + 1) % 2 = 0) := by omega
        simp only [hDiv, hMod, c.isLt, s.isLt, d.isLt, and_self, ↓reduceIte, Option.map_some]
        refine ⟨_, rfl, ?_⟩
        split_ifs <;> exact hHdZ
    · intro _ st0 st1 _ prev ⟨hTok, hTail, hSB, hRB⟩ mv
      have hInv0 := slM.run_invariants prev
      have hUncond := memExtRingLaunch_channel_uncond_inv S hFields σ₀ c s d prev
      have hUncond1 := memExtRingLaunch_channel_uncond_inv S hFields σ₀ c s d (Run.trans prev (Run.cons mv (.nil _)))
      cases mv with
      | @segment a pc seg mem atPC hcode _ _ hsucc =>
        rw [slM.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
        refine ⟨hTok, hTail, ?_, ?_⟩
        · by_cases ha : a = aS
          · subst ha
            dsimp only [SenderBound] at hSB ⊢
            rw [atPC] at hSB
            simp only [Function.update_self, hSNext]
            cases hnx : memExtSenderNext S repairedExtVariant c s d aS pc with
            | finish => simp [Next.cursor]
            | emitGroup h t k =>
              have ht : t = [] := (slM.singleton aS pc st0.mem h t k (by rw [hSNext]; exact hnx)).2.1
              subst ht
              simp only [Next.cursor]
              exact ⟨by simp, pc, hnx, hSB⟩
          · simp only [Function.update_of_ne (Ne.symm ha)]; exact hSB
        · by_cases ha : a = aR
          · subst ha
            dsimp only [RecvBlocked] at hRB ⊢
            rw [atPC] at hRB
            rcases hRB with ⟨rpc, rfl, hRP⟩
            simp only [Function.update_self, hRNext]
            cases hnx : extRecvNext S.toExtRingSchema repairedExtVariant c s d aR rpc with
            | finish =>
              cases rpc <;> simp [extRecvNext] at hnx
              all_goals first | exact False.elim hRP | exact absurd hRP.1 (by omega)
            | emitGroup h t kE =>
              have ht : t = [] := (extRingProgram_emit_props S repairedExtVariant aR rpc st0.mem h t kE (by
                have hDiv : (2 * c.val + 1) / 2 = c.val := by omega
                have hMod : ¬ ((2 * c.val + 1) % 2 = 0) := by omega
                have hChE : (2 * c.val + 1) / 2 < S.toExtRingSchema.numChannels := by rw [hDiv]; exact c.isLt
                simp only [extRingLaunch, extRingProgram, aR, extRecvGroup, dif_pos hChE, if_neg hMod,
                  dif_pos d.isLt, dif_pos s.isLt]
                simpa [hDiv] using hnx)).1
              subst ht
              simp only [mapNextExt, Next.cursor]
              exact ⟨by simp, rpc, kE, rfl, hnx, hRP⟩
          · simp only [Function.update_of_ne (Ne.symm ha)]; exact hRB
      | @fire a h t k final vals atPC _ hevs =>
        obtain ⟨rfl, pc_a, hnx_a⟩ := hUncond.2.1 a h t k atPC
        obtain ⟨-, -, hni⟩ := hInv0.2.2.2 a h [] k atPC
        cases hevs with
        | @cons _ _ mem pend v_f _ _ _ _ _ _ hfire hrest =>
          cases hrest
          have hWriteOwn : ∀ p, mem.cell p ≠ st0.mem.cell p →
              p.region.name ≠ "is_token_in_rank" ∧
              (∀ c' s' d', p = chTailAddr c' s' d' → a = extSenderGroup c' s' d') ∧
              (∀ c' s' d', p = chHeadAddr c' s' d' → a = extRecvGroup c' d' s') := by
            intro p hne
            cases hfire with
            | load => exact absurd rfl hne
            | wait => exact absurd rfl hne
            | fence => exact absurd rfl hne
            | store _ q m _ =>
              have hq : p = q := by
                by_contra hneq
                exact hne (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneq])
              subst hq
              have h1 := memExtRingLaunch_emit_tail_tok_owner S a pc_a st0.mem _ k hnx_a p .store m (by simp [Event.accesses]) rfl
              have h2 := memExtRingLaunch_emit_write_owner S a pc_a st0.mem _ k hnx_a p .store m (by simp [Event.accesses]) rfl
              exact ⟨h1.1, h1.2, h2.2.2.2.2⟩
            | update _ q m _ =>
              have hq : p = q := by
                by_contra hneq
                exact hne (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneq])
              subst hq
              have h1 := memExtRingLaunch_emit_tail_tok_owner S a pc_a st0.mem _ k hnx_a p .update m (by simp [Event.accesses]) rfl
              have h2 := memExtRingLaunch_emit_write_owner S a pc_a st0.mem _ k hnx_a p .update m (by simp [Event.accesses]) rfl
              exact ⟨h1.1, h1.2, h2.2.2.2.2⟩
            | bump _ b _ _ =>
              exact False.elim (memExtRingProgram_no_bump S a pc_a st0.mem _ [] k hnx_a b rfl)
            | discardAdd _ _ _ _ _ _ =>
              exact False.elim (memExtRingProgram_no_bump S a pc_a st0.mem _ [] k hnx_a _ rfl)
            | initiate => exact absurd rfl (hni _)
          have hTok' : ∀ t' : Fin S.numTokens,
              mem.cell (isTokenInRankAddr s.val t'.val d.val) = .of .bool (S.tokenToRank s t' d) := by
            intro t'
            by_cases hEq : mem.cell (isTokenInRankAddr s.val t'.val d.val) = st0.mem.cell (isTokenInRankAddr s.val t'.val d.val)
            · exact hEq.trans (hTok t')
            · exact absurd rfl (hWriteOwn _ hEq).1
          have hTail' : ∃ n, n ≤ S.chRouteLen c s d ∧ mem.cell (chTailAddr c.val s.val d.val) = .of .nat n := by
            by_cases hEq : mem.cell (chTailAddr c.val s.val d.val) = st0.mem.cell (chTailAddr c.val s.val d.val)
            · rcases hTail with ⟨n, hn, hnc⟩; exact ⟨n, hn, hEq.trans hnc⟩
            · have haS : a = aS := (hWriteOwn _ hEq).2.1 c.val s.val d.val rfl
              subst haS
              dsimp only [SenderBound] at hSB; rw [atPC] at hSB
              rcases hSB with ⟨-, pcS, hnxS, hPS⟩
              cases pcS with
              | sTail routed b =>
                simp only [memExtSenderNext, repairedExtVariant] at hnxS
                obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with
                | store _ _ _ _ =>
                  refine ⟨S.toExtRingSchema.chunkEnd routed.length b, ?_, by
                    simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell]⟩
                  unfold ExtRingSchema.chunkEnd
                  exact le_trans (Nat.min_le_right _ _) hPS
              | sStStartOff _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with
                | store _ _ _ _ =>
                  have hne : chTailAddr c.val s.val d.val ≠ chStartOff c.val s.val d.val := by
                    simp [chTailAddr, chStartOff]
                  exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                    Function.update_of_ne hne]) hEq
              | sStEndOff _ _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with
                | store _ _ _ _ =>
                  have hne : chTailAddr c.val s.val d.val ≠ chEndOff c.val s.val d.val := by
                    simp [chTailAddr, chEndOff]
                  exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                    Function.update_of_ne hne]) hEq
              | sSendHead idx _ _ =>
                simp only [memExtSenderNext] at hnxS
                by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                · rw [dif_pos hIdx] at hnxS
                  simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                  cases hfire with
                  | store _ _ _ _ =>
                    have hne : chTailAddr c.val s.val d.val ≠ chSendHeadAddr s.val
                        ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx).val d.val := by
                      simp [chTailAddr, chSendHeadAddr]
                    exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                      Function.update_of_ne hne]) hEq
                · rw [dif_neg hIdx] at hnxS; cases hnxS
              | sWriteField routed _ k0 f0 =>
                simp only [memExtSenderNext] at hnxS
                by_cases hf : f0 < S.numFields
                · rw [dif_pos hf] at hnxS
                  by_cases hk : k0 < routed.length
                  · rw [dif_pos hk] at hnxS
                    simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                    cases hfire with
                    | store _ _ _ _ =>
                      have hne : chTailAddr c.val s.val d.val ≠ S.slotAddr c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩ :=
                        fun heq => S.slotAddr_not_meta c.val s.val d.val (k0 % S.ringCap) ⟨f0, hf⟩
                          (by rw [← heq]; exact Or.inr (Or.inr (Or.inl rfl)))
                      exact absurd (by simp [memExtRingLaunch, canonicalCellWrites, DistState.putCell,
                        Function.update_of_ne hne]) hEq
                  · rw [dif_neg hk] at hnxS; cases hnxS
                · rw [dif_neg hf] at hnxS; cases hnxS
              | sLdChStart | sLdChEnd _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with | load _ _ _ => exact absurd rfl hEq
              | sScanTok idx _ =>
                simp only [memExtSenderNext] at hnxS
                by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                · rw [dif_pos hIdx] at hnxS
                  simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                  cases hfire with | load _ _ _ => exact absurd rfl hEq
                · rw [dif_neg hIdx] at hnxS; cases hnxS
              | sWaitHead _ _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                cases hfire with | wait _ _ _ _ _ _ _ => exact absurd rfl hEq
              | rExt _ | done => simp [memExtSenderNext] at hnxS
          refine ⟨hTok', hTail', ?_, ?_⟩
          · by_cases ha : a = aS
            · subst ha
              dsimp only [SenderBound] at hSB ⊢; rw [atPC] at hSB
              rcases hSB with ⟨-, pcS, hnxS, hPS⟩
              simp only [Function.update_self]
              cases pcS with
              | sLdChStart | sStStartOff _ | sLdChEnd _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                trivial
              | sStEndOff _ _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                dsimp only
                split_ifs
                · dsimp only [SenderBoundPC]; simp
                · unfold memExtSenderEnterChunk; split_ifs <;> simp [SenderBoundPC]
              | sScanTok idx routed =>
                simp only [memExtSenderNext] at hnxS
                by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                · rw [dif_pos hIdx] at hnxS
                  simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                  cases hfire with
                  | load _ _ _ =>
                    let tok := (S.toExtRingSchema.chSliceTokens c)[idx]'hIdx
                    have hTakeSucc : ((S.chSliceTokens c).take (idx + 1)).filter (fun t => S.tokenToRank s t d) =
                        routed ++ (if S.tokenToRank s tok d then [tok] else []) := by
                      rw [List.take_succ_eq_append_getElem hIdx, List.filter_append, ← hPS]
                      dsimp only [tok]
                      cases hb : S.tokenToRank s ((S.toExtRingSchema.chSliceTokens c)[idx]'hIdx) d <;> simp [hb]
                    dsimp only
                    rw [hTok tok, readBoolLoad_of_bool]
                    cases hb : S.tokenToRank s tok d
                    · simp only [Bool.false_eq_true, ↓reduceIte, SenderBoundPC]
                      simpa [hb] using hTakeSucc.symm
                    · simp only [↓reduceIte, SenderBoundPC]
                      simpa [hb] using hTakeSucc.symm
                · rw [dif_neg hIdx] at hnxS; cases hnxS
              | sSendHead idx routed _ =>
                simp only [memExtSenderNext] at hnxS
                by_cases hIdx : idx < (S.toExtRingSchema.chSliceTokens c).length
                · rw [dif_pos hIdx] at hnxS
                  simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                  dsimp only
                  by_cases hNext : idx + 1 < (S.toExtRingSchema.chSliceTokens c).length
                  · rw [if_pos hNext]; exact hPS
                  · rw [if_neg hNext]
                    have hFull : (S.chSliceTokens c).take (idx + 1) = S.chSliceTokens c :=
                      List.take_of_length_le (by omega)
                    have hLen : routed.length ≤ S.chRouteLen c s d := by
                      rw [hPS, hFull, S.chRouteLen_eq_filter]
                    unfold memExtSenderEnterChunk
                    split_ifs <;> simp [SenderBoundPC, hLen]
                · rw [dif_neg hIdx] at hnxS; cases hnxS
              | sWaitHead routed _ =>
                simp only [memExtSenderNext, Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                dsimp only; rw [if_pos hFields]; exact hPS
              | sWriteField routed _ k0 f0 =>
                simp only [memExtSenderNext] at hnxS
                by_cases hf : f0 < S.numFields
                · rw [dif_pos hf] at hnxS
                  by_cases hk : k0 < routed.length
                  · rw [dif_pos hk] at hnxS
                    simp only [Next.emitGroup.injEq] at hnxS; obtain ⟨rfl, -, rfl⟩ := hnxS
                    dsimp only; split_ifs <;> exact hPS
                  · rw [dif_neg hk] at hnxS; cases hnxS
                · rw [dif_neg hf] at hnxS; cases hnxS
              | sTail routed _ =>
                simp only [memExtSenderNext, repairedExtVariant] at hnxS
                obtain ⟨rfl, -, rfl⟩ := hnxS
                dsimp only; unfold memExtSenderEnterChunk
                split_ifs <;> simp [SenderBoundPC, hPS]
              | rExt _ | done => simp [memExtSenderNext] at hnxS
            · simp only [Function.update_of_ne (Ne.symm ha)]; exact hSB
          · by_cases ha : a = aR
            · subst ha
              dsimp only [RecvBlocked] at hRB ⊢; rw [atPC] at hRB
              rcases hRB with ⟨-, rpc, kE, rfl, hnxR, hRP⟩
              have hR1 := hUncond1.2.2.2 hStZ
              simp only [Function.update_self] at hR1 ⊢
              refine ⟨kE [v_f], rfl, ?_⟩
              cases rpc with
              | rLdRankPrefix =>
                simp only [extRecvNext, repairedExtVariant, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with | load _ _ _ => exact hRP
              | rWaitStart _ =>
                simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with | wait _ _ _ _ _ _ _ => exact hRP
              | rLdStart _ =>
                simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with | load _ _ _ => exact hRP
              | rStRecvChOff _ _ =>
                simp only [extRecvNext, repairedExtVariant, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with
                | store _ _ _ _ =>
                  have hne : chHeadAddr c.val s.val d.val ≠ chRecvOffsetAddr c.val s.val d.val := by
                    simp [chHeadAddr, chRecvOffsetAddr]
                  dsimp only
                  split_ifs <;> simp only [RecvBlockedPC, memExtRingLaunch, canonicalCellWrites,
                    DistState.putCell, Function.update_of_ne hne, hRP]
              | rWaitEnd _ _ =>
                simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with | wait _ _ _ _ _ _ _ => exact hRP
              | rLdEnd rOff chSt =>
                simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with
                | load _ _ _ =>
                  dsimp only [aR] at hR1 ⊢
                  rw [Function.update_self] at hR1
                  split_ifs with hrem
                  · trivial
                  · rw [if_neg hrem] at hR1
                    rcases hR1 with ⟨rpc1, hEq1, hRP1⟩
                    cases hEq1
                    have hHdEq := hRP1.2 hEnZ hHdZ
                    rw [hRP] at hHdEq
                    have hVal := congrArg (fun x => (x.readAs .nat).getD 0) hHdEq
                    simp only [MemCell.readAs_of_same, Option.getD_some] at hVal
                    have hZero : ((σ₀.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0 -
                        (if 0 < c.val then ((σ₀.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0) = 0 :=
                      hVal.symm
                    rw [hZero] at hRemGt
                    exact Nat.not_lt_zero _ hRemGt
              | rWaitTail baseOff rem b =>
                simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                cases hfire with
                | wait _ _ _ _ _ old hRead hEn =>
                  rcases hTail with ⟨n, hnLe, hTailCell⟩
                  have hOldEq : old = n := by
                    simp only [Machine.count?, hTailCell, MemCell.readAs_of_same, Option.some.injEq] at hRead
                    exact hRead.symm
                  have hChunkLe : S.toExtRingSchema.chunkEnd rem b ≤ S.chRouteLen c s d := by
                    simp only [Cmp.holds] at hEn
                    omega
                  dsimp only [aR] at hR1 ⊢
                  rw [Function.update_self, if_pos hFields] at hR1
                  rw [if_pos hFields]
                  rcases hR1 with ⟨rpc1, hEq1, hRP1⟩
                  cases hEq1
                  exact ⟨hFields, hRP1.2.2 hEnZ, hChunkLe⟩
              | rLdField baseOff rem b k0 f0 =>
                simp only [extRecvNext] at hnxR
                by_cases hf : f0 < S.toExtRingSchema.numFields
                · rw [dif_pos hf] at hnxR
                  simp only [Next.emitGroup.injEq] at hnxR; obtain ⟨rfl, -, rfl⟩ := hnxR
                  exact hRP
                · rw [dif_neg hf] at hnxR; cases hnxR
              | rStOut baseOff rem b k0 f0 val =>
                simp only [extRecvNext] at hnxR
                by_cases hf : f0 < S.toExtRingSchema.numFields
                · rw [dif_pos hf] at hnxR
                  simp only [Next.emitGroup.injEq] at hnxR; obtain ⟨rfl, -, rfl⟩ := hnxR
                  dsimp only
                  split_ifs with hf1 hk1
                  · exact ⟨hf1, hRP.2.1, hRP.2.2⟩
                  · exact ⟨hFields, hRP.2.1, hRP.2.2⟩
                  · exact ⟨hRP.2.1, hRP.2.2⟩
                · rw [dif_neg hf] at hnxR; cases hnxR
              | rStHead baseOff rem b =>
                simp only [extRecvNext, Next.emitGroup.injEq] at hnxR
                obtain ⟨rfl, -, rfl⟩ := hnxR
                have hLtRem : S.toExtRingSchema.chunkEnd rem b < rem :=
                  lt_of_le_of_lt hRP.2 (by rw [hRP.1]; exact hRemGt)
                have hMore : (b + 1) * S.chunk < rem := by
                  unfold ExtRingSchema.chunkEnd at hLtRem
                  omega
                dsimp only
                rw [if_pos hMore]
                trivial
              | _ => simp [extRecvNext] at hnxR
            · simp only [Function.update_of_ne (Ne.symm ha)]
              have hHdPres : mem.cell (chHeadAddr c.val s.val d.val) = st0.mem.cell (chHeadAddr c.val s.val d.val) := by
                by_contra hdiff; exact ha ((hWriteOwn _ hdiff).2.2 c.val s.val d.val rfl)
              exact hRecvBlockedPres _ _ _ hHdPres hRB
      | deliver hout _ _ _ _ _ _ => rw [hInv0.1] at hout; simp at hout
  intro hComp
  have hDoneR := hComp.1 aR
  have hRB := hInv.2.2.2
  rw [hDoneR] at hRB
  exact hRB

/-- UNSIGNED. **Negative Control 5 (inflated `channel_prefix_matrix` before memory-routed K25 →
hang / `¬ Completes`):**
inflating a SINGLE `channel_prefix_matrix[s, d, c]` cell to `v > E.chEndOffset c s d` before
`memRoutedExtDispatchLaunch E` causes the launch to hang (`¬ Completes`, no complete run exists):
the receiver reads `rem = v - E.chStartOffset c s d > E.chRouteLen c s d` from S4 memory and waits
indefinitely on `channel_tail_idx ≥ chunkEnd rem b`, while the sender's tail stops at
`E.chRouteLen c s d` computed from the unchanged `is_token_in_rank`. -/
theorem neg_memRoutedExtDispatch_corruptedChPrefix_not_completes (E : ExtendedDispatchParams)
    (σ_good : DistState) (hAfter : AfterNotifyExtDispatchWithChPrefix E σ_good)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) (v : Nat) (hv : E.chEndOffset c s d < v) :
    let σ_bad : DistState :=
      { σ_good with
        cell := Function.update σ_good.cell (chPrefixAddr s.val d.val c.val) (.of .nat v) }
    (∀ sched f25,
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial σ_bad) sched f25 →
      ¬ Complete f25) ∧
    ¬ Completes (memRoutedExtDispatchLaunch E repairedExtVariant) σ_bad := by
  intro σ_bad
  have hNoComp : ∀ sched f25,
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial σ_bad) sched f25 →
      ¬ Complete f25 := by
    intro sched f25 hRun
    have hFields : 0 < (memExtK25Schema E).numFields := by
      dsimp [memExtK25Schema, extK25Schema]; omega
    have hStZ : σ_bad.cell (chStartOff c.val s.val d.val) = .of .nat 0 := by
      simp [σ_bad, Function.update_of_ne (chStartOff_ne_chPrefixAddr c.val s.val d.val s.val d.val c.val),
        hAfter.base.ringInit.startOffZero c s d]
    have hEnZ : σ_bad.cell (chEndOff c.val s.val d.val) = .of .nat 0 := by
      simp [σ_bad, Function.update_of_ne (chEndOff_ne_chPrefixAddr c.val s.val d.val s.val d.val c.val),
        hAfter.base.ringInit.endOffZero c s d]
    have hTailZ : σ_bad.cell (chTailAddr c.val s.val d.val) = .of .nat 0 := by
      have hne : chTailAddr c.val s.val d.val ≠ chPrefixAddr s.val d.val c.val := by
        simp [chTailAddr, chPrefixAddr]
      simp [σ_bad, Function.update_of_ne hne, hAfter.base.ringInit.tailZero c s d]
    have hHdZ : σ_bad.cell (chHeadAddr c.val s.val d.val) = .of .nat 0 := by
      simp [σ_bad, Function.update_of_ne (chHeadAddr_ne_chPrefixAddr c.val s.val d.val s.val d.val c.val),
        hAfter.base.ringInit.headZero c s d]
    have hIsTok : ∀ t : Fin (memExtK25Schema E).numTokens,
        σ_bad.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool ((memExtK25Schema E).tokenToRank s t d) := by
      intro t
      have hne : isTokenInRankAddr s.val t.val d.val ≠ chPrefixAddr s.val d.val c.val := by
        simp [isTokenInRankAddr, chPrefixAddr]
      simp [σ_bad, Function.update_of_ne hne, hAfter.isTokenInRank s t d, memExtK25Schema]
    have hBadCell : ((σ_bad.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0 = v := by
      simp [σ_bad, MemCell.readAs_of_same]
    have hStartEq : (if 0 < c.val then ((σ_bad.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0) =
        E.chStartOffset c s d := by
      split_ifs with hcp
      · have hne : chPrefixAddr s.val d.val (c.val - 1) ≠ chPrefixAddr s.val d.val c.val :=
          fun heq => by have := (chPrefixAddr_inj heq).2.2; omega
        simp only [σ_bad, Function.update_of_ne hne,
          hAfter.chPrefix ⟨c.val - 1, by omega⟩ s d, MemCell.readAs_of_same, Option.getD_some]
        exact (extDispatch_chStartOffset_succ E c hcp s d).symm
      · have hZ : c = ⟨0, E.hChannels⟩ := Fin.ext (Nat.eq_zero_of_not_pos hcp)
        rw [hZ, extDispatch_chStartOffset_zero]
    have hRemGt : (memExtK25Schema E).chRouteLen c s d <
        ((σ_bad.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0 -
        (if 0 < c.val then ((σ_bad.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0) := by
      rw [hBadCell, hStartEq]
      change E.chRouteLen c s d < v - E.chStartOffset c s d
      unfold ExtendedDispatchParams.chEndOffset at hv
      omega
    exact memExtRingLaunch_upwardChPrefix_not_complete (memExtK25Schema E) hFields σ_bad c s d
      hStZ hEnZ hTailZ hHdZ hIsTok hRemGt hRun
  exact ⟨hNoComp, fun ⟨sched, f25, hRun, hComp, _⟩ => hNoComp sched f25 hRun hComp⟩

/-- UNSIGNED. **Negative Control 6 (inflated `channel_prefix_matrix` before memory-routed K26 →
hang / `¬ Completes`):**
inflating a SINGLE `channel_prefix_matrix[s, d, c]` cell to `v > E.chEndOffset c s d` before
`memRoutedExtCachedDispatchLaunch E` causes the launch to hang (`¬ Completes`, no complete run
exists): the receiver reads `rem = v - E.chStartOffset c s d > E.chRouteLen c s d` from S4 memory
and waits indefinitely on `channel_tail_idx ≥ chunkEnd rem b`, while the sender's tail stops at
`E.chRouteLen c s d` computed from the unchanged `is_token_in_rank`. -/
theorem neg_memRoutedExtCachedDispatch_corruptedChPrefix_not_completes (E : ExtendedDispatchParams)
    (σ_good : DistState) (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ_good)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) (v : Nat) (hv : E.chEndOffset c s d < v) :
    let σ_bad : DistState :=
      { σ_good with
        cell := Function.update σ_good.cell (chPrefixAddr s.val d.val c.val) (.of .nat v) }
    (∀ sched f26,
      Run (memRoutedExtCachedDispatchLaunch E repairedExtVariant)
        ((memRoutedExtCachedDispatchLaunch E repairedExtVariant).initial σ_bad) sched f26 →
      ¬ Complete f26) ∧
    ¬ Completes (memRoutedExtCachedDispatchLaunch E repairedExtVariant) σ_bad := by
  intro σ_bad
  have hNoComp : ∀ sched f26,
      Run (memRoutedExtCachedDispatchLaunch E repairedExtVariant)
        ((memRoutedExtCachedDispatchLaunch E repairedExtVariant).initial σ_bad) sched f26 →
      ¬ Complete f26 := by
    intro sched f26 hRun
    have hFields : 0 < (memExtK26Schema E).numFields := by
      dsimp [memExtK26Schema, extK26Schema]; omega
    have hStZ : σ_bad.cell (chStartOff c.val s.val d.val) = .of .nat 0 := by
      simp [σ_bad, Function.update_of_ne (chStartOff_ne_chPrefixAddr c.val s.val d.val s.val d.val c.val),
        hAfter.base.ringInit.startOffZero c s d]
    have hEnZ : σ_bad.cell (chEndOff c.val s.val d.val) = .of .nat 0 := by
      simp [σ_bad, Function.update_of_ne (chEndOff_ne_chPrefixAddr c.val s.val d.val s.val d.val c.val),
        hAfter.base.ringInit.endOffZero c s d]
    have hTailZ : σ_bad.cell (chTailAddr c.val s.val d.val) = .of .nat 0 := by
      have hne : chTailAddr c.val s.val d.val ≠ chPrefixAddr s.val d.val c.val := by
        simp [chTailAddr, chPrefixAddr]
      simp [σ_bad, Function.update_of_ne hne, hAfter.base.ringInit.tailZero c s d]
    have hHdZ : σ_bad.cell (chHeadAddr c.val s.val d.val) = .of .nat 0 := by
      simp [σ_bad, Function.update_of_ne (chHeadAddr_ne_chPrefixAddr c.val s.val d.val s.val d.val c.val),
        hAfter.base.ringInit.headZero c s d]
    have hIsTok : ∀ t : Fin (memExtK26Schema E).numTokens,
        σ_bad.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool ((memExtK26Schema E).tokenToRank s t d) := by
      intro t
      have hne : isTokenInRankAddr s.val t.val d.val ≠ chPrefixAddr s.val d.val c.val := by
        simp [isTokenInRankAddr, chPrefixAddr]
      simp [σ_bad, Function.update_of_ne hne, hAfter.isTokenInRank s t d, memExtK26Schema]
    have hBadCell : ((σ_bad.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0 = v := by
      simp [σ_bad, MemCell.readAs_of_same]
    have hStartEq : (if 0 < c.val then ((σ_bad.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0) =
        E.chStartOffset c s d := by
      split_ifs with hcp
      · have hne : chPrefixAddr s.val d.val (c.val - 1) ≠ chPrefixAddr s.val d.val c.val :=
          fun heq => by have := (chPrefixAddr_inj heq).2.2; omega
        simp only [σ_bad, Function.update_of_ne hne,
          hAfter.chPrefix ⟨c.val - 1, by omega⟩ s d, MemCell.readAs_of_same, Option.getD_some]
        exact (extDispatch_chStartOffset_succ E c hcp s d).symm
      · have hZ : c = ⟨0, E.hChannels⟩ := Fin.ext (Nat.eq_zero_of_not_pos hcp)
        rw [hZ, extDispatch_chStartOffset_zero]
    have hRemGt : (memExtK26Schema E).chRouteLen c s d <
        ((σ_bad.cell (chPrefixAddr s.val d.val c.val)).readAs .nat).getD 0 -
        (if 0 < c.val then ((σ_bad.cell (chPrefixAddr s.val d.val (c.val - 1))).readAs .nat).getD 0 else 0) := by
      rw [hBadCell, hStartEq]
      change E.chRouteLen c s d < v - E.chStartOffset c s d
      unfold ExtendedDispatchParams.chEndOffset at hv
      omega
    exact memExtRingLaunch_upwardChPrefix_not_complete (memExtK26Schema E) hFields σ_bad c s d
      hStZ hEnZ hTailZ hHdZ hIsTok hRemGt hRun
  exact ⟨hNoComp, fun ⟨sched, f26, hRun, hComp, _⟩ => hNoComp sched f26 hRun hComp⟩

end MemRoutedK25K26

/-! ## 3. Two-Stage Row-Major Address-Map Bridge (`deepepChainAddrMap` & `deepepCombineAddrMap`, `8059652563` §5 item 2)

Provides two stage maps that differ on `send_head` (one unified map awaits item 6, in-place
`send_head` in K27), translating H's `Nat.pair` / split-region addresses to G's dense row-major
layout across all 5 cross-kernel interfaces:
1. `is_token_in_rank [T, N]`: `Nat.pair t d` ↔ `t * N + d`
2. `channel_prefix_matrix [N, C]`: `Nat.pair d c` ↔ `d * C + c`
3. channel control words `[C, N]` (`channel_start_offset`, `channel_end_offset`,
   `channel_head_idx`, `channel_tail_idx`): `Nat.pair c s` ↔ `c * N + s`
4. `rank_prefix_matrix [N, N]`: per-`(s, d)` offset `s` on `.global d` ↔ `s * N + d` on `.global d`
5. `send_head [T, N]`: `deepepChainAddrMap` (K22/K23 stage) maps `chSendHeadAddr` (`Nat.pair t d`)
   to dense `t * N + d`, while `deepepCombineAddrMap` (K27 stage) agrees on channel control words
   and is the identity on already-dense `extSendHeadAddr` (`t * N + d`), bridging `GenAfterNotifyS4`
   to its row-major counterpart! -/

section ChainAddrMapBridge

/-- Dense row-major address for `is_token_in_rank[t, d]` on rank `s` (`shape [T, N]`). -/
def rowMajorIsTokenInRankAddr (N s t d : Nat) : Addr :=
  ⟨.global s, "is_token_in_rank", t * N + d⟩

/-- Dense row-major address for `channel_prefix_matrix[d, c]` on rank `s` (`shape [N, C]`). -/
def rowMajorChPrefixAddr (C s d c : Nat) : Addr :=
  ⟨.global s, "channel_prefix_matrix", d * C + c⟩

/-- Dense row-major address for channel control word `reg[c, peer]` on rank `r` (`shape [C, N]`). -/
def rowMajorChCtrlAddr (N : Nat) (reg : VeriTile.Triton.RegionName) (r c peer : Nat) : Addr :=
  ⟨.global r, reg, c * N + peer⟩

/-- Dense row-major address for `rank_prefix_matrix[s, d]` on rank `d` (`shape [N, N]`). -/
def rowMajorRankPrefixAddr (N s d : Nat) : Addr :=
  ⟨.global d, "rank_prefix_matrix", s * N + d⟩

/-- K22/K23-stage row-major address translation mapping H's `Nat.pair`/split-region layout to G's
dense row-major layout across the 5 cross-kernel regions (paired with `deepepCombineAddrMap` at
the K27 stage, which differs on `send_head`; one unified map awaits item 6, in-place `send_head`). -/
def deepepChainAddrMap (N C : Nat) (p : Addr) : Addr :=
  match p.space with
  | .global r =>
    if p.region.name = "is_token_in_rank" then
      let td := Nat.unpair p.offset
      ⟨.global r, p.region, td.1 * N + td.2⟩
    else if p.region.name = "channel_prefix_matrix" then
      let dc := Nat.unpair p.offset
      ⟨.global r, p.region, dc.1 * C + dc.2⟩
    else if p.region.name = "channel_start_offset" ∨
        p.region.name = "channel_end_offset" ∨
        p.region.name = "channel_head_idx" ∨
        p.region.name = "channel_tail_idx" then
      let cs := Nat.unpair p.offset
      ⟨.global r, p.region, cs.1 * N + cs.2⟩
    else if p.region.name = "rank_prefix_matrix" then
      ⟨.global r, p.region, p.offset * N + r⟩
    else if p.region.name = "send_head" then
      let td := Nat.unpair p.offset
      ⟨.global r, p.region, td.1 * N + td.2⟩
    else p
  | _ => p

/-- Exact left-inverse of `deepepChainAddrMap N C` on the in-bounds domain. -/
def deepepChainAddrMapInv (N C : Nat) (q : Addr) : Addr :=
  match q.space with
  | .global r =>
    if q.region.name = "is_token_in_rank" then
      ⟨.global r, q.region, Nat.pair (q.offset / N) (q.offset % N)⟩
    else if q.region.name = "channel_prefix_matrix" then
      ⟨.global r, q.region, Nat.pair (q.offset / C) (q.offset % C)⟩
    else if q.region.name = "channel_start_offset" ∨
        q.region.name = "channel_end_offset" ∨
        q.region.name = "channel_head_idx" ∨
        q.region.name = "channel_tail_idx" then
      ⟨.global r, q.region, Nat.pair (q.offset / N) (q.offset % N)⟩
    else if q.region.name = "rank_prefix_matrix" then
      ⟨.global r, q.region, q.offset / N⟩
    else if q.region.name = "send_head" then
      ⟨.global r, q.region, Nat.pair (q.offset / N) (q.offset % N)⟩
    else q
  | _ => q

/-- In-bounds H-layout domain for `deepepChainAddrMap N C` (all coordinates within `[T, N, C]`). -/
def DeepepChainHLayoutDom (N C T : Nat) (p : Addr) : Prop :=
  match p.space with
  | .global r =>
    if p.region.name = "is_token_in_rank" then
      (Nat.unpair p.offset).1 < T ∧ (Nat.unpair p.offset).2 < N
    else if p.region.name = "channel_prefix_matrix" then
      (Nat.unpair p.offset).1 < N ∧ (Nat.unpair p.offset).2 < C
    else if p.region.name = "channel_start_offset" ∨
        p.region.name = "channel_end_offset" ∨
        p.region.name = "channel_head_idx" ∨
        p.region.name = "channel_tail_idx" then
      (Nat.unpair p.offset).1 < C ∧ (Nat.unpair p.offset).2 < N
    else if p.region.name = "rank_prefix_matrix" then
      r < N ∧ p.offset < N
    else if p.region.name = "send_head" then
      (Nat.unpair p.offset).1 < T ∧ (Nat.unpair p.offset).2 < N
    else True
  | _ => True

/-- Combine-stage address translation for `GenAfterNotifyS4` (where `send_head` is already at dense
`extSendHeadAddr N s t d`, while `channel_head_idx` and `channel_tail_idx` use `Nat.pair c d`). -/
def deepepCombineAddrMap (N : Nat) (p : Addr) : Addr :=
  match p.space with
  | .global r =>
    if p.region.name = "channel_head_idx" ∨ p.region.name = "channel_tail_idx" then
      let cd := Nat.unpair p.offset
      ⟨.global r, p.region, cd.1 * N + cd.2⟩
    else p
  | _ => p

/-- Exact left-inverse of `deepepCombineAddrMap N` on `DeepepCombineHLayoutDom`. -/
def deepepCombineAddrMapInv (N : Nat) (q : Addr) : Addr :=
  match q.space with
  | .global r =>
    if q.region.name = "channel_head_idx" ∨ q.region.name = "channel_tail_idx" then
      ⟨.global r, q.region, Nat.pair (q.offset / N) (q.offset % N)⟩
    else q
  | _ => q

/-- In-bounds H-layout domain for `deepepCombineAddrMap N`. -/
def DeepepCombineHLayoutDom (N C : Nat) (p : Addr) : Prop :=
  match p.space with
  | .global _ =>
    if p.region.name = "channel_head_idx" ∨ p.region.name = "channel_tail_idx" then
      (Nat.unpair p.offset).1 < C ∧ (Nat.unpair p.offset).2 < N
    else True
  | _ => True

private theorem div_mod_rowMajor {a b M : Nat} (hb : b < M) :
    (a * M + b) / M = a ∧ (a * M + b) % M = b := by
  have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  constructor
  · rw [Nat.mul_comm a M, Nat.mul_add_div hM, Nat.div_eq_of_lt hb, Nat.add_zero]
  · rw [Nat.mul_comm a M, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]

/-- UNSIGNED. Exact left-inverse round-trip of `deepepChainAddrMap` on `DeepepChainHLayoutDom`. -/
theorem deepepChainAddrMap_leftInvOn (N C T : Nat) :
    ∀ p, DeepepChainHLayoutDom N C T p → deepepChainAddrMapInv N C (deepepChainAddrMap N C p) = p := by
  intro p hp
  cases p with | mk sp reg off =>
  cases sp with
  | global r =>
    unfold deepepChainAddrMap
    unfold DeepepChainHLayoutDom at hp
    dsimp only at hp ⊢
    by_cases h1 : reg.name = "is_token_in_rank"
    · simp only [h1, ↓reduceIte] at hp ⊢
      obtain ⟨hdiv, hmod⟩ := div_mod_rowMajor (a := (Nat.unpair off).1) hp.2
      simp only [deepepChainAddrMapInv, h1, ↓reduceIte, hdiv, hmod, Nat.pair_unpair]
    · simp only [h1, ↓reduceIte] at hp ⊢
      by_cases h2 : reg.name = "channel_prefix_matrix"
      · simp only [h2, ↓reduceIte] at hp ⊢
        obtain ⟨hdiv, hmod⟩ := div_mod_rowMajor (a := (Nat.unpair off).1) hp.2
        simp [deepepChainAddrMapInv, h2, hdiv, hmod, Nat.pair_unpair]
      · simp only [h2, ↓reduceIte] at hp ⊢
        by_cases h3 : reg.name = "channel_start_offset" ∨ reg.name = "channel_end_offset" ∨
            reg.name = "channel_head_idx" ∨ reg.name = "channel_tail_idx"
        · simp only [h3, ↓reduceIte] at hp ⊢
          obtain ⟨hdiv, hmod⟩ := div_mod_rowMajor (a := (Nat.unpair off).1) hp.2
          simp [deepepChainAddrMapInv, h1, h2, h3, hdiv, hmod, Nat.pair_unpair]
        · simp only [h3, ↓reduceIte] at hp ⊢
          by_cases h4 : reg.name = "rank_prefix_matrix"
          · simp only [h4, ↓reduceIte] at hp ⊢
            obtain ⟨hdiv, _⟩ := div_mod_rowMajor (a := off) hp.1
            simp [deepepChainAddrMapInv, h4, hdiv]
          · simp only [h4, ↓reduceIte] at hp ⊢
            by_cases h5 : reg.name = "send_head"
            · simp only [h5, ↓reduceIte] at hp ⊢
              obtain ⟨hdiv, hmod⟩ := div_mod_rowMajor (a := (Nat.unpair off).1) hp.2
              simp [deepepChainAddrMapInv, h5, hdiv, hmod, Nat.pair_unpair]
            · simp [deepepChainAddrMapInv, h1, h2, h3, h4, h5]
  | _ => rfl

/-- UNSIGNED. **Injectivity of `deepepChainAddrMap` on `DeepepChainHLayoutDom N C T`.** -/
theorem deepepChainAddrMap_injOn (N C T : Nat) :
    Set.InjOn (deepepChainAddrMap N C) {p | DeepepChainHLayoutDom N C T p} := by
  intro p₁ hp₁ p₂ hp₂ hEq
  rw [← deepepChainAddrMap_leftInvOn N C T p₁ hp₁,
      ← deepepChainAddrMap_leftInvOn N C T p₂ hp₂, hEq]

/-- UNSIGNED. Exact left-inverse round-trip of `deepepCombineAddrMap` on `DeepepCombineHLayoutDom`. -/
theorem deepepCombineAddrMap_leftInvOn (N C : Nat) :
    ∀ p, DeepepCombineHLayoutDom N C p → deepepCombineAddrMapInv N (deepepCombineAddrMap N p) = p := by
  intro p hp
  cases p with | mk sp reg off =>
  cases sp with
  | global r =>
    unfold deepepCombineAddrMap
    unfold DeepepCombineHLayoutDom at hp
    dsimp only at hp ⊢
    by_cases h1 : reg.name = "channel_head_idx" ∨ reg.name = "channel_tail_idx"
    · simp only [h1, ↓reduceIte] at hp ⊢
      obtain ⟨hdiv, hmod⟩ := div_mod_rowMajor (a := (Nat.unpair off).1) hp.2
      simp only [deepepCombineAddrMapInv, h1, ↓reduceIte, hdiv, hmod, Nat.pair_unpair]
    · simp only [deepepCombineAddrMapInv, h1, ↓reduceIte]
  | _ => rfl

/-- UNSIGNED. **Injectivity of `deepepCombineAddrMap` on `DeepepCombineHLayoutDom N C`.** -/
theorem deepepCombineAddrMap_injOn (N C : Nat) :
    Set.InjOn (deepepCombineAddrMap N) {p | DeepepCombineHLayoutDom N C p} := by
  intro p₁ hp₁ p₂ hp₂ hEq
  rw [← deepepCombineAddrMap_leftInvOn N C p₁ hp₁,
      ← deepepCombineAddrMap_leftInvOn N C p₂ hp₂, hEq]

/-- Pointwise evaluation lemmas showing `deepepChainAddrMap` lands on the exact row-major address
for each of the 5 cross-kernel interfaces. -/
theorem deepepChainAddrMap_isTokenInRank (N C s t d : Nat) :
    deepepChainAddrMap N C (isTokenInRankAddr s t d) = rowMajorIsTokenInRankAddr N s t d := by
  simp [deepepChainAddrMap, isTokenInRankAddr, rowMajorIsTokenInRankAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_chPrefix (N C s d c : Nat) :
    deepepChainAddrMap N C (chPrefixAddr s d c) = rowMajorChPrefixAddr C s d c := by
  simp [deepepChainAddrMap, chPrefixAddr, rowMajorChPrefixAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_chStartOff (N C c s d : Nat) :
    deepepChainAddrMap N C (chStartOff c s d) = rowMajorChCtrlAddr N "channel_start_offset" d c s := by
  simp [deepepChainAddrMap, chStartOff, rowMajorChCtrlAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_chEndOff (N C c s d : Nat) :
    deepepChainAddrMap N C (chEndOff c s d) = rowMajorChCtrlAddr N "channel_end_offset" d c s := by
  simp [deepepChainAddrMap, chEndOff, rowMajorChCtrlAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_chHead (N C c s d : Nat) :
    deepepChainAddrMap N C (chHeadAddr c s d) = rowMajorChCtrlAddr N "channel_head_idx" d c s := by
  simp [deepepChainAddrMap, chHeadAddr, rowMajorChCtrlAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_chTail (N C c s d : Nat) :
    deepepChainAddrMap N C (chTailAddr c s d) = rowMajorChCtrlAddr N "channel_tail_idx" d c s := by
  simp [deepepChainAddrMap, chTailAddr, rowMajorChCtrlAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_rankPrefix (N C s d : Nat) :
    deepepChainAddrMap N C (rankPrefixAddr s d) = rowMajorRankPrefixAddr N s d := by
  simp [deepepChainAddrMap, rankPrefixAddr, rowMajorRankPrefixAddr]

theorem deepepChainAddrMap_sendHead (N C s t d : Nat) :
    deepepChainAddrMap N C (chSendHeadAddr s t d) = extSendHeadAddr N s t d := by
  simp [deepepChainAddrMap, chSendHeadAddr, extSendHeadAddr, Nat.unpair_pair]

theorem deepepChainAddrMap_numTokensPerRank (N C s d : Nat) :
    deepepChainAddrMap N C (numTokensPerRankAddr s d) = numTokensPerRankAddr s d := by
  simp [deepepChainAddrMap, numTokensPerRankAddr]

/-- Memory-view correspondence between an H-layout `DistState` `σ_H` and a G-layout `DistState` `σ_G`
across address translation `φ` on domain `Dom`. -/
def MemViewUnderMap (φ : Addr → Addr) (σ_H σ_G : DistState) (Dom : Addr → Prop) : Prop :=
  σ_G.numRanks = σ_H.numRanks ∧ ∀ p, Dom p → σ_G.cell (φ p) = σ_H.cell p

/-- Canonical state transport pulling back `σ_H` along `φInv`. -/
def transportStateUnderMap (φInv : Addr → Addr) (σ_H : DistState) : DistState where
  numRanks := σ_H.numRanks
  cell q := σ_H.cell (φInv q)
  context := σ_H.context

/-- UNSIGNED. `transportStateUnderMap` canonically realizes `MemViewUnderMap` whenever `φInv` is a
left inverse of `φ` on `Dom`. -/
theorem transportStateUnderMap_memView {φ φInv : Addr → Addr} {Dom : Addr → Prop}
    (hLeft : ∀ p, Dom p → φInv (φ p) = p) (σ_H : DistState) :
    MemViewUnderMap φ σ_H (transportStateUnderMap φInv σ_H) Dom :=
  ⟨rfl, fun p hp => by simp [transportStateUnderMap, hLeft p hp]⟩

/-- Row-major generated-layout counterpart of K22's core outputs (`num_tokens_per_rank` and
row-major `is_token_in_rank [T, N]`). -/
def K22RowMajorCorePost (P : DispatchParams) (σ_G : DistState) : Prop :=
  σ_G.numRanks = P.numRanks ∧
  (∀ s d : Fin P.numRanks,
    σ_G.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d)) ∧
  (∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    σ_G.cell (rowMajorIsTokenInRankAddr P.numRanks s.val t.val d.val) = .of .bool (P.tokenToRank s t d))

/-- Row-major generated-layout counterpart of `AfterNotifyExtDispatchWithChPrefix E`. -/
def AfterNotifyExtDispatchWithChPrefixRowMajor (E : ExtendedDispatchParams) (σ_G : DistState) : Prop :=
  σ_G.numRanks = E.numRanks ∧
  (∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
    σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_start_offset" d.val c.val s.val) = .of .nat 0 ∧
    σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_end_offset" d.val c.val s.val) = .of .nat 0 ∧
    σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_tail_idx" d.val c.val s.val) = .of .nat 0 ∧
    σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_head_idx" d.val c.val s.val) = .of .nat 0) ∧
  (∀ s d : Fin E.numRanks,
    σ_G.cell (rowMajorRankPrefixAddr E.numRanks s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d)) ∧
  (∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
    σ_G.cell (rowMajorChPrefixAddr E.numChannels s.val d.val c.val) = .of .nat (E.chEndOffset c s d)) ∧
  (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
    σ_G.cell (rowMajorIsTokenInRankAddr E.numRanks s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d))

/-- Row-major generated-layout counterpart of `GenAfterNotifyS4 G` (`channel_head_idx [C, N]`,
`channel_tail_idx [C, N]`, and dense `send_head [T, N]`). -/
def GenAfterNotifyS4RowMajor (G : GeneralCombineParams) (σ_G : DistState) : Prop :=
  (∀ (c : Fin G.numChannels) (s d : Fin G.n),
    σ_G.cell (rowMajorChCtrlAddr G.n "channel_head_idx" s.val c.val d.val) = .of .nat 0) ∧
  (∀ (c : Fin G.numChannels) (s d : Fin G.n),
    σ_G.cell (rowMajorChCtrlAddr G.n "channel_tail_idx" s.val c.val d.val) = .of .nat 0) ∧
  (∀ (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n),
    G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c →
    σ_G.cell (extSendHeadAddr G.n s.val t.val d.val) = .of .int (G.chSendHead c s t d))

/-- UNSIGNED. **Bridge 1 (K22 core outputs ↔ row-major K22 outputs under `deepepChainAddrMap`).** -/
theorem memView_k22Core_iff (P : DispatchParams) (C : Nat) (σ_H σ_G : DistState)
    (hView : MemViewUnderMap (deepepChainAddrMap P.numRanks C) σ_H σ_G
      (DeepepChainHLayoutDom P.numRanks C P.numTokens)) :
    (σ_H.numRanks = P.numRanks ∧
      (∀ s d : Fin P.numRanks, σ_H.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d)) ∧
      (∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
        σ_H.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d))) ↔
    K22RowMajorCorePost P σ_G := by
  have hNumEq : ∀ s d : Fin P.numRanks,
      σ_G.cell (numTokensPerRankAddr s.val d.val) = σ_H.cell (numTokensPerRankAddr s.val d.val) := by
    intro s d
    have h := hView.2 (numTokensPerRankAddr s.val d.val) (by simp [DeepepChainHLayoutDom, numTokensPerRankAddr])
    simpa [deepepChainAddrMap_numTokensPerRank] using h
  have hTokEq : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      σ_G.cell (rowMajorIsTokenInRankAddr P.numRanks s.val t.val d.val) =
      σ_H.cell (isTokenInRankAddr s.val t.val d.val) := by
    intro s t d
    have h := hView.2 (isTokenInRankAddr s.val t.val d.val)
      (by simp [DeepepChainHLayoutDom, isTokenInRankAddr, Nat.unpair_pair, t.isLt, d.isLt])
    simpa [deepepChainAddrMap_isTokenInRank] using h
  constructor
  · rintro ⟨hNR, hN, hT⟩
    exact ⟨hView.1.trans hNR, fun s d => (hNumEq s d).trans (hN s d),
      fun s t d => (hTokEq s t d).trans (hT s t d)⟩
  · rintro ⟨hNR, hN, hT⟩
    exact ⟨hView.1.symm.trans hNR, fun s d => (hNumEq s d).symm.trans (hN s d),
      fun s t d => (hTokEq s t d).symm.trans (hT s t d)⟩

/-- UNSIGNED. **Bridge 1b (`K22MultiRankPost` → row-major K22 outputs under `deepepChainAddrMap`).** -/
theorem k22MultiRankPost_to_rowMajor (P : DispatchParams) (C threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (σ₀ : DistState)
    (hNR₀ : σ₀.numRanks = P.numRanks) (f22 : Config K22PC)
    (hK22 : K22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ f22)
    (σ_G : DistState)
    (hView : MemViewUnderMap (deepepChainAddrMap P.numRanks C) f22.mem σ_G
      (DeepepChainHLayoutDom P.numRanks C P.numTokens)) :
    K22RowMajorCorePost P σ_G :=
  (memView_k22Core_iff P C f22.mem σ_G hView).mp
    ⟨hK22.1.trans hNR₀, fun s d => (hK22.2.1 s d).1, fun s t d => (hK22.2.2.1 s t d).1⟩

/-- UNSIGNED. **Bridge 2 (`AfterNotifyExtDispatchWithChPrefix E` ↔ row-major counterpart under
`deepepChainAddrMap`).** -/
theorem memView_afterNotifyExtDispatchWithChPrefix_iff (E : ExtendedDispatchParams)
    (σ_H σ_G : DistState)
    (hView : MemViewUnderMap (deepepChainAddrMap E.numRanks E.numChannels) σ_H σ_G
      (DeepepChainHLayoutDom E.numRanks E.numChannels E.numTokens)) :
    AfterNotifyExtDispatchWithChPrefix E σ_H ↔
    AfterNotifyExtDispatchWithChPrefixRowMajor E σ_G := by
  have hStEq : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_start_offset" d.val c.val s.val) =
      σ_H.cell (chStartOff c.val s.val d.val) := fun c s d => by
    simpa [deepepChainAddrMap_chStartOff] using
      hView.2 (chStartOff c.val s.val d.val)
        (by simp [DeepepChainHLayoutDom, chStartOff, Nat.unpair_pair, c.isLt, s.isLt])
  have hEnEq : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_end_offset" d.val c.val s.val) =
      σ_H.cell (chEndOff c.val s.val d.val) := fun c s d => by
    simpa [deepepChainAddrMap_chEndOff] using
      hView.2 (chEndOff c.val s.val d.val)
        (by simp [DeepepChainHLayoutDom, chEndOff, Nat.unpair_pair, c.isLt, s.isLt])
  have hTlEq : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_tail_idx" d.val c.val s.val) =
      σ_H.cell (chTailAddr c.val s.val d.val) := fun c s d => by
    simpa [deepepChainAddrMap_chTail] using
      hView.2 (chTailAddr c.val s.val d.val)
        (by simp [DeepepChainHLayoutDom, chTailAddr, Nat.unpair_pair, c.isLt, s.isLt])
  have hHdEq : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      σ_G.cell (rowMajorChCtrlAddr E.numRanks "channel_head_idx" d.val c.val s.val) =
      σ_H.cell (chHeadAddr c.val s.val d.val) := fun c s d => by
    simpa [deepepChainAddrMap_chHead] using
      hView.2 (chHeadAddr c.val s.val d.val)
        (by simp [DeepepChainHLayoutDom, chHeadAddr, Nat.unpair_pair, c.isLt, s.isLt])
  have hRpEq : ∀ s d : Fin E.numRanks,
      σ_G.cell (rowMajorRankPrefixAddr E.numRanks s.val d.val) =
      σ_H.cell (rankPrefixAddr s.val d.val) := fun s d => by
    simpa [deepepChainAddrMap_rankPrefix] using
      hView.2 (rankPrefixAddr s.val d.val)
        (by simp [DeepepChainHLayoutDom, rankPrefixAddr, s.isLt, d.isLt])
  have hCpEq : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      σ_G.cell (rowMajorChPrefixAddr E.numChannels s.val d.val c.val) =
      σ_H.cell (chPrefixAddr s.val d.val c.val) := fun c s d => by
    simpa [deepepChainAddrMap_chPrefix] using
      hView.2 (chPrefixAddr s.val d.val c.val)
        (by simp [DeepepChainHLayoutDom, chPrefixAddr, Nat.unpair_pair, d.isLt, c.isLt])
  have hTkEq : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ_G.cell (rowMajorIsTokenInRankAddr E.numRanks s.val t.val d.val) =
      σ_H.cell (isTokenInRankAddr s.val t.val d.val) := fun s t d => by
    simpa [deepepChainAddrMap_isTokenInRank] using
      hView.2 (isTokenInRankAddr s.val t.val d.val)
        (by simp [DeepepChainHLayoutDom, isTokenInRankAddr, Nat.unpair_pair, t.isLt, d.isLt])
  constructor
  · intro hH
    refine ⟨hView.1.trans hH.base.numRanksEq,
      fun c s d => ⟨(hStEq c s d).trans (hH.base.ringInit.startOffZero c s d),
        (hEnEq c s d).trans (hH.base.ringInit.endOffZero c s d),
        (hTlEq c s d).trans (hH.base.ringInit.tailZero c s d),
        (hHdEq c s d).trans (hH.base.ringInit.headZero c s d)⟩,
      fun s d => (hRpEq s d).trans (hH.base.ringInit.rankPrefix s d),
      fun c s d => (hCpEq c s d).trans (hH.chPrefix c s d),
      fun s t d => (hTkEq s t d).trans (hH.isTokenInRank s t d)⟩
  · rintro ⟨hNR, hCtrl, hRP, hCP, hTK⟩
    exact
      { base :=
          { numRanksEq := hView.1.symm.trans hNR
            ringInit :=
              { startOffZero := fun c s d => (hStEq c s d).symm.trans (hCtrl c s d).1
                endOffZero := fun c s d => (hEnEq c s d).symm.trans (hCtrl c s d).2.1
                tailZero := fun c s d => (hTlEq c s d).symm.trans (hCtrl c s d).2.2.1
                headZero := fun c s d => (hHdEq c s d).symm.trans (hCtrl c s d).2.2.2
                rankPrefix := fun s d => (hRpEq s d).symm.trans (hRP s d) } }
        chPrefix := fun c s d => (hCpEq c s d).symm.trans (hCP c s d)
        isTokenInRank := fun s t d => (hTkEq s t d).symm.trans (hTK s t d) }

/-- UNSIGNED. **Bridge 3 (Post-dispatch `chSendHeadAddr` ↔ dense `extSendHeadAddr` under
`deepepChainAddrMap`).** -/
theorem memView_sendHead_iff (E : ExtendedDispatchParams) (σ_H σ_G : DistState)
    (hView : MemViewUnderMap (deepepChainAddrMap E.numRanks E.numChannels) σ_H σ_G
      (DeepepChainHLayoutDom E.numRanks E.numChannels E.numTokens)) :
    (∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ_H.cell (chSendHeadAddr s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) ↔
    (∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ_G.cell (extSendHeadAddr E.numRanks s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) := by
  have hEq : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ_G.cell (extSendHeadAddr E.numRanks s.val t.val d.val) =
      σ_H.cell (chSendHeadAddr s.val t.val d.val) := fun s d t => by
    simpa [deepepChainAddrMap_sendHead] using
      hView.2 (chSendHeadAddr s.val t.val d.val)
        (by simp [DeepepChainHLayoutDom, chSendHeadAddr, Nat.unpair_pair, t.isLt, d.isLt])
  exact ⟨fun h s d t => (hEq s d t).trans (h s d t),
         fun h s d t => (hEq s d t).symm.trans (h s d t)⟩

/-- UNSIGNED. **Bridge 4 (`GenAfterNotifyS4 G` ↔ row-major `GenAfterNotifyS4RowMajor G` under
`deepepCombineAddrMap G.n`).** -/
theorem memView_genAfterNotifyS4_iff (G : GeneralCombineParams) (σ_H σ_G : DistState)
    (hView : MemViewUnderMap (deepepCombineAddrMap G.n) σ_H σ_G
      (DeepepCombineHLayoutDom G.n G.numChannels)) :
    GenAfterNotifyS4 G σ_H ↔ GenAfterNotifyS4RowMajor G σ_G := by
  have hHdEq : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      σ_G.cell (rowMajorChCtrlAddr G.n "channel_head_idx" s.val c.val d.val) =
      σ_H.cell (extChannelHead c.val s.val d.val) := fun c s d => by
    simpa [deepepCombineAddrMap, extChannelHead, rowMajorChCtrlAddr, Nat.unpair_pair] using
      hView.2 (extChannelHead c.val s.val d.val)
        (by simp [DeepepCombineHLayoutDom, extChannelHead, Nat.unpair_pair, c.isLt, d.isLt])
  have hTlEq : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      σ_G.cell (rowMajorChCtrlAddr G.n "channel_tail_idx" s.val c.val d.val) =
      σ_H.cell (extChannelTail c.val s.val d.val) := fun c s d => by
    simpa [deepepCombineAddrMap, extChannelTail, rowMajorChCtrlAddr, Nat.unpair_pair] using
      hView.2 (extChannelTail c.val s.val d.val)
        (by simp [DeepepCombineHLayoutDom, extChannelTail, Nat.unpair_pair, c.isLt, d.isLt])
  have hShEq : ∀ (s : Fin G.n) (t : Fin G.T) (d : Fin G.n),
      σ_G.cell (extSendHeadAddr G.n s.val t.val d.val) =
      σ_H.cell (extSendHeadAddr G.n s.val t.val d.val) := fun s t d => by
    simpa [deepepCombineAddrMap, extSendHeadAddr] using
      hView.2 (extSendHeadAddr G.n s.val t.val d.val)
        (by simp [DeepepCombineHLayoutDom, extSendHeadAddr])
  constructor
  · intro hH
    exact ⟨fun c s d => (hHdEq c s d).trans (hH.head c s d),
      fun c s d => (hTlEq c s d).trans (hH.tail c s d),
      fun c s t d hLo hHi => (hShEq s t d).trans (hH.sendHead c s t d hLo hHi)⟩
  · rintro ⟨hHd, hTl, hSh⟩
    exact
      { head := fun c s d => (hHdEq c s d).symm.trans (hHd c s d)
        tail := fun c s d => (hTlEq c s d).symm.trans (hTl c s d)
        sendHead := fun c s t d hLo hHi => (hShEq s t d).symm.trans (hSh c s t d hLo hHi) }

end ChainAddrMapBridge

/-! ## 4. Axiom Footprint & Trust-Assumption Audits -/

-- Section 1 (Memory-Routed K23)
#axiomsClean chPrefixAddr_inj
#axiomsClean chPrefixAgent_inj
#axiomsClean chPrefixAgent_ne_notifyAgent
#axiomsClean chPrefixRoster_nodup
#axiomsClean chPrefixRoster_length
#axiomsClean mem_chPrefixRoster
#axiomsClean chPrefixCoords?_chPrefixAgent
#axiomsClean chPrefixCoords?_eq_some_iff
#axiomsClean notifyRank?_chPrefixAgent
#axiomsClean chPrefixCoords?_notifyAgent
#axiomsClean memK23ChCount_eq_chRouteLen
#axiomsClean memK23ChPrefixSum_eq_chEndOffset
#axiomsClean memK23RankPrefixSum_eq_endOffset
#axiomsClean memRoutedExtK23_soundLaunch
#axiomsClean memRoutedExtK23_noFault
#axiomsClean memRoutedExtK23_drf
#axiomsClean memRoutedExtK23_safe
#axiomsClean memRoutedExtK23_canCompleteFromEveryPrefix
#axiomsClean memRoutedExtK23_completes
#axiomsClean memRoutedExtK23_implementsAll
#axiomsClean memRoutedExtK23_discharges_extDispatchWithChPrefix
#axiomsClean memRoutedExtK23_discharges_of_k22MultiRankPost
#axiomsClean neg_memRoutedExtK23_droppedExitAcquire_not_drf
#axiomsClean neg_memRoutedExtK23_droppedChBarrier_not_drf
#axiomsClean neg_memRoutedExtK23_corruptedIsTokenInRank_fails_post
#axiomsClean neg_memRoutedExtK23_corruptedNumTokensPerRank_fails_post

-- Section 2 (Memory-Routed K25 & K26)
#axiomsClean readNatLoad_of_nat
#axiomsClean readBoolLoad_of_bool
#axiomsClean memExtRingLaunch_soundLaunch
#axiomsClean memExtRingLaunch_drf
#axiomsClean memExtRingLaunch_noFault
#axiomsClean memExtRingLaunch_safe
#axiomsClean memExtRingLaunch_canComplete
#axiomsClean memExtRingLaunch_completes
#axiomsClean memExtRingLaunch_implementsAll
#axiomsClean memRoutedExtDispatch_soundLaunch
#axiomsClean memRoutedExtDispatch_drf
#axiomsClean memRoutedExtDispatch_noFault
#axiomsClean memRoutedExtDispatch_safe
#axiomsClean memRoutedExtDispatch_canComplete
#axiomsClean memRoutedExtDispatch_completes
#axiomsClean memRoutedExtDispatch_implementsAll
#axiomsClean memRoutedExtCachedDispatch_soundLaunch
#axiomsClean memRoutedExtCachedDispatch_drf
#axiomsClean memRoutedExtCachedDispatch_noFault
#axiomsClean memRoutedExtCachedDispatch_safe
#axiomsClean memRoutedExtCachedDispatch_canComplete
#axiomsClean memRoutedExtCachedDispatch_completes
#axiomsClean memRoutedExtCachedDispatch_implementsAll
#axiomsClean neg_memRoutedExtDispatch_corruptedChPrefix_not_completes
#axiomsClean neg_memRoutedExtCachedDispatch_corruptedChPrefix_not_completes

-- Section 3 (Two-Stage Row-Major Address-Map Bridge)
#axiomsClean deepepChainAddrMap_leftInvOn
#axiomsClean deepepChainAddrMap_injOn
#axiomsClean deepepCombineAddrMap_leftInvOn
#axiomsClean deepepCombineAddrMap_injOn
#axiomsClean deepepChainAddrMap_isTokenInRank
#axiomsClean deepepChainAddrMap_chPrefix
#axiomsClean deepepChainAddrMap_chStartOff
#axiomsClean deepepChainAddrMap_chEndOff
#axiomsClean deepepChainAddrMap_chHead
#axiomsClean deepepChainAddrMap_chTail
#axiomsClean deepepChainAddrMap_rankPrefix
#axiomsClean deepepChainAddrMap_sendHead
#axiomsClean deepepChainAddrMap_numTokensPerRank
#axiomsClean transportStateUnderMap_memView
#axiomsClean memView_k22Core_iff
#axiomsClean k22MultiRankPost_to_rowMajor
#axiomsClean memView_afterNotifyExtDispatchWithChPrefix_iff
#axiomsClean memView_sendHead_iff
#axiomsClean memView_genAfterNotifyS4_iff

/-- info: Trust assumptions used by memRoutedExtK23_implementsAll:
  none -/
#guard_msgs in #print_trust_assumptions memRoutedExtK23_implementsAll

/-- info: Trust assumptions used by memRoutedExtK23_discharges_extDispatchWithChPrefix:
  none -/
#guard_msgs in #print_trust_assumptions memRoutedExtK23_discharges_extDispatchWithChPrefix

/-- info: Trust assumptions used by memRoutedExtDispatch_implementsAll:
  none -/
#guard_msgs in #print_trust_assumptions memRoutedExtDispatch_implementsAll

/-- info: Trust assumptions used by memRoutedExtCachedDispatch_implementsAll:
  none -/
#guard_msgs in #print_trust_assumptions memRoutedExtCachedDispatch_implementsAll

/-- info: Trust assumptions used by deepepChainAddrMap_injOn:
  none -/
#guard_msgs in #print_trust_assumptions deepepChainAddrMap_injOn

/-- info: Trust assumptions used by neg_memRoutedExtK23_droppedChBarrier_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions neg_memRoutedExtK23_droppedChBarrier_not_drf

/-- info: Trust assumptions used by neg_memRoutedExtDispatch_corruptedChPrefix_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions neg_memRoutedExtDispatch_corruptedChPrefix_not_completes

/-- info: Trust assumptions used by neg_memRoutedExtCachedDispatch_corruptedChPrefix_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions neg_memRoutedExtCachedDispatch_corruptedChPrefix_not_completes

end VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25
