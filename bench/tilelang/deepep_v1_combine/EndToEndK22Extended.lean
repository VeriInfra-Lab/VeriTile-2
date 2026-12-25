import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.GetDispatchLayoutContract
import bench.tilelang.deepep_v1.ParametricDispatchSiteLink
import bench.tilelang.deepep_v1_combine.EndToEnd
import bench.tilelang.deepep_v1_combine.ParametricS4Extended

/-! # DeepEP v1 K22-Composed & Extended Multi-Channel End-to-End S4 Pipeline (`#2600`)

UNSIGNED. Sibling composition module extending `EndToEnd.lean` without modifying any existing
theorem statement in `EndToEnd.lean`, `GetDispatchLayoutContract.lean`, `ParametricS4Extended.lean`,
`ParametricDispatchLink.lean`, `ParametricDispatchSiteLink.lean`, or any signed/frozen file.

## What This Module Proves

1. **Genuine K22 multi-rank S4 execution & memory-to-routing bridge (§1):**
   - `K22AllRanksRun` chains `GetDispatchLayoutContract.k22Launch` sequentially across every rank
     `s : Fin P.numRanks` directly on one evolving S4 `DistState`, from raw `P.topkIdx`, carrying
     explicit `DL85CompilerBarrier cfg` (`DL:103`, `DL:147`) and `DL85ClearOrdering clearCfg`
     (`DL:89`, `DL:120`; see residual boundaries below).
   - `routingOfK22State P σ_k22` and `numTokensPerRankOfK22State P.numRanks σ_k22` read K22's
     final S4 memory cells (`is_token_in_rank`, `num_tokens_per_rank`) directly out of `σ_k22`.
   - `k22AllRanksRun_correct` proves `σ_k22.numRanks = σ₀.numRanks`, exact K22 memory outputs on
     every rank, `numTokensPerRankOfK22State P.numRanks σ_k22 s d = P.routeLen s d`, and
     `routingOfK22State P σ_k22 = P.routing`, while `k22AllRanksRun_completes` proves symbolic
     existence and per-rank `DRF` / `¬ Fault`.
2. **Full & cached single-channel K22-composed pipelines (§2):**
   - `deepep_k22_end_to_end_repaired` and `deepep_k22_end_to_end_repaired_completes`:
     `K22 (all ranks, from raw topk_idx) → K23 → K25 (payload + send_head) → evalLocalExperts → K27 → S4 K28`,
     where K23 starts directly from K22's final S4 state `σ_k22`, and K23, K25 `send_head`, and K28
     are parameterized by `routingOfK22State P σ_k22`.
   - `deepep_k22_cached_end_to_end_repaired` and `deepep_k22_cached_end_to_end_repaired_completes`:
     `K22 (all ranks) → K23 → K25 → K24 → K26 (payload + send_head) → evalLocalExperts → K27 → S4 K28`.
3. **Single-channel K22 → K23 → K25 → E → K27 → Extended K28 (§3):**
   - `deepep_k22_singleChannel_extK28_repaired` and `deepep_k22_singleChannel_extK28_completes`:
     composes K22, K23, K25, `evalLocalExperts`, and K27 directly with `ParametricS4Extended.lean`'s
     `extendedCombineS4Launch` at `numChannels = 1, hidden = 1` with **arbitrary `chunk ≥ 1`,
     `numRedWarps ≥ 1`, and `cap ≥ chunk + (numRedWarps - 1)`**, discharging `ExtAfterNotifyS4`
     from repaired K27 (`AfterNotifyCombineState`) with zero undischarged notify premises.
4. **Multi-channel, multi-hidden, chunked, multi-reduction-warp value-level composition (§4):**
   - `deepep_k22_extended_end_to_end` and `deepep_k22_extended_end_to_end_completes` (plus cached
     `deepep_k22_extended_cached_end_to_end`): unlike the genuine single-channel state chains in
     §2 and §3, here K22 is composed **by value only** (through the routing equality
     `routingOfK22State E.toDispatchParams σ_k22 = E.toDispatchParams.routing`). The extended
     K25/K26 dispatch start state (`σ_ext25` / `σ_ext26`) is a free variable constrained only by
     the multi-channel K23/K24 stand-in premise (`AfterNotifyExtDispatchState` /
     `AfterNotifyExtCachedDispatchState`) and need not come from `σ_k22`; likewise, the extended
     K28 combine start state (`σ_k28`) is a free variable constrained only by
     `MultiChannelExtCombineBridge` (the multi-channel K27 stand-in `ExtAfterNotifyS4` plus `x`
     cells populated from `evalLocalExpertsExt` on `f25.mem` / `f26.mem`). Together with PR `#2775`'s
     `ParametricDispatchSiteLink.lean` (`K25SiteLowered`/`K26SiteLowered` and
     `RecvPutWarpHistoryPaired`) and PR `#2780`'s `ParametricS4Extended.lean`, this establishes the
     extended multi-channel/multi-hidden/chunked/multi-reduction-warp value composition.
5. **Negative controls (§5) and zero-binder concrete non-vacuity witnesses (§6):**
   - K22 DL-85 dropped barrier controls (`droppedRankBarrierCfg` / `droppedExpertBarrierCfg` break
     `DRF` and K22 output counts), corrupted K22 `is_token_in_rank` breaking `routingOfK22State` and
     causing repaired K23 to fail K25's `AfterNotifyDispatchState`, multi-channel K25 dropped chunk
     room wait (`¬ DRF`), and extended K28 G2(a) / G3 / `symmOn := false` controls (`¬ DRF` /
     `Fault ∧ ¬ Safe`).
   - Zero-binder concrete witnesses executing: (a) the full `K22 → K23 → K25 → E → K27 → K28` chain
     on `twoRankFixtureParams` with non-identity outputs `57/2, 40, 43, 117/2`; (b) the multi-channel
     `numChannels = 2, hidden = 2, chunk = 2, numRedWarps = 2, k28Cap = 3` chain with a cross-coordinate
     vector expert and PR `#2775` call-site/pairing link; (c) a 3-rank (`numRanks = 3 > 2`) extended
     multi-channel witness; and (d) simultaneous concrete instantiation of all negative controls.

## Explicit Residual Boundaries (Disclosed Honestly)

1. **Unsigned status:** Every theorem in this file is UNSIGNED and does not replace or alter any
   frozen/signed ledger row.
2. **DL-85 K22 compiler-lowering premises (`GetDispatchLayoutContract.lean`):**
   - `DL85CompilerBarrier cfg` is an active Lean premise asserting that TileLang/TileScale lowering
     inserts CTA-scope `ThreadSync("shared")` before `DL:103` and `DL:147` (or that the explicit
     barriers from `layout-explicit-barriers.patch` are present).
   - `DL85ClearOrdering clearCfg` (`DL:89`, `DL:120`) is carried explicitly alongside
     `DL85CompilerBarrier cfg` as a source-to-model record for idealization (a) (own-row `T.clear`
     or post-clear CTA barrier); it has no Lean proof content (`k22Launch` does not take `clearCfg`,
     and callers may discharge it with `{}` / `dl85ClearOrdering_satisfiable`).
   - **Sequential per-rank K22 execution (`DL-97`):** `K22AllRanksRun` executes the per-rank K22
     launches sequentially, rank after rank, on one evolving `DistState`; concurrent multi-rank K22
     execution is not modeled (although writes are rank-disjoint via
     `not_isK22WrittenAddr_of_global_ne`).
   - **Functional routing parameter instead of S4 loads in K23, K25/K26, `send_head`, and K28 (`DL-97`):**
     `routingOfK22State P σ_k22` reads K22's `is_token_in_rank` cells out of `σ_k22` as a Lean
     value and passes that routing as a launch parameter to K23 (`repairedK23Launch`), K25
     `send_head` (`k25SendHeadLaunch`), and K28 (`parametricCombineS4Launch` /
     `extendedCombineS4Launch`); similarly, K25/K26 (`parametricDispatchLaunch`,
     `extendedDispatchLaunch`, and cached counterparts) take `P` / `E` functionally. None of K23,
     K25/K26, `send_head`, or K28 emits S4 load events reading `is_token_in_rank` or
     `num_tokens_per_rank` cells from memory (even though K23 `notify_dispatch` reads those cells
     in the source); the bridge proves exact value equality between `σ_k22`'s K22 output cells and
     `P.tokenToRank` / `P.routeLen` / `P.routing`.
3. **Narrower K28 coordinator schedule (`DC:239–265`) and retirement substitution
   (`ParametricS4.lean:69–78`, `ParametricS4Extended.lean:50–76`):**
   Both `parametricCombineS4Launch` and `extendedCombineS4Launch` model a narrower per-chunk
   coordinator schedule than `DC:239–265` (blocking `.wait` for warps to reach the fixed lagging
   target `chChunkEnd - (numRedWarps - 1)`, no final head publish, `retireWH` storing `chCount`
   into `warp_channel_head_idx` in place of `warp_retired`). Positive theorems cover the repaired
   G2(a) + G3 (`#636`) variant, not pinned `combine.py` as written, and omit `src_idx`/`topk_weights`
   combine transfers.
4. **Extended K28 side conditions (`hCap`, `hSentinel`):**
   `extendedCombineS4Launch` requires `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap` and
   `hSentinel : T ≤ k27Sentinel` (`2^25`), neither of which is a host assert in `combine.py`.
5. **Multi-channel value-only composition and notify stand-ins (`numChannels > 1`, `DL-97`):**
   In §4 (`deepep_k22_extended_end_to_end*`, `deepep_k22_extended_cached_end_to_end`), K22 is
   composed by value only (not as a state chain from `σ_k22`): `σ_ext25` (`σ_ext26`) and `σ_k28`
   are free start states constrained only by the multi-channel stand-in premises below (whereas the
   single-channel theorems in §2 and §3 are genuine state chains `σ_k22 → f23.mem → f25.mem →
   f25sh.mem → f27.mem → σ_k28`).
   `NotifyRepairContract.repairedK23Launch`, `repairedK24Launch`, and
   `NotifyCombineContract.repairedK27Launch` are proved for single-channel geometry (`num_sms = 2`,
   1 channel). For `numChannels = 1`, K23, K24, and K27 are fully discharged (§2 and §3). For
   general `numChannels ≥ 1` (§4), `AfterNotifyExtDispatchState` (multi-channel K23),
   `AfterNotifyExtCachedDispatchState` (multi-channel K24), and `ExtAfterNotifyS4` (multi-channel
   K27, including routing consistency of `rank_prefix_matrix` / `channel_prefix_matrix` with `R`)
   remain explicit named premises (proved satisfiable by `afterNotifyExtDispatch_satisfiable`,
   `afterNotifyExtCachedDispatch_satisfiable`, and `mkMultiChannelExtCombineStartState_satisfies_bridge`).
6. **DL-92 K25/K26 call-site & receiver-slot boundaries (`ParametricDispatchSiteLink.lean:75–96`):**
   `extendedDispatch_run_site_lowered` / `extendedCachedDispatch_run_site_lowered` verify every
   emitted S4 event against `References.{Dispatch,CachedDispatch}.text` and pair every receiver
   `rPutWarpLdX`/`rPutWarpStX` via `RecvPutWarpHistoryPaired`, while retaining the DL-92 boundaries:
   no automated AST-to-S4 compiler pass (`#1606`, `#2582`, `#2622`), polling `rWaitTail` modeled as
   one blocking `.wait .ge`, and unmodeled sender local input loads (`x`, `topk_idx`, `topk_weights`,
   so `sPutWarpX` fixes sender round `k` only modulo `E.ringCap` when `chRouteLen > ringCap`).
7. **Cached-path start state, pure expert stage, & exact reals:**
   The cached single-channel path starts from `K25DispatchPost` immediately after K25 (not after
   `K25 send_head → K27 → K28`). Expert computation (`evalLocalExperts` / `evalLocalExpertsExt`) is
   a pure rank-local function over S4 memory rather than an S4 kernel launch, payloads are exact
   reals (`ℝ`), and unrepaired K22–K28 remain stated boundaries in `TargetLedger.md`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
  (DispatchParams RingPC RingVariant RingSchema ringLaunch repairedRingVariant
   parametricDispatchLaunch parametricCachedDispatchLaunch
   K25DispatchPost K26CachedDispatchPost recvXOfState readRealCell readRealCell_real
   twoRankFixtureParams canonicalCellWrites rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr)
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (LayoutParams K22PC K22BarrierCfg K22ClearCfg DL85CompilerBarrier DL85ClearOrdering
   k22Launch K22LayoutPost IsK22WrittenAddr
   numTokensPerExpertAddr numTokensPerRankAddr isTokenInRankAddr
   shExpertAddr shRankAddr
   k22_soundLaunch k22_drf k22_noFault k22_completes k22_implementsAll k22_correct
   k22_correct_for_dispatchParams
   droppedExpertBarrierCfg droppedRankBarrierCfg
   neg_k22_droppedExpertBarrier_not_drf neg_k22_droppedExpertBarrier_wrong_output
   neg_k22_droppedRankBarrier_not_drf neg_k22_droppedRankBarrier_wrong_output
   dl85CompilerBarrier_satisfiable dl85ClearOrdering_satisfiable)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (K23PC K24PC K25SendHeadPC repairedNotifyVariant
   repairedK23Launch repairedK24Launch k25SendHeadLaunch
   repairedK23_implementsAll repairedK23_completes repairedK23_discharges_parametricDispatch
   repairedK24_completes k25_then_repairedK24_discharges_parametricCachedDispatch
   k25SendHead_completes k25SendHead_implementsAll
   PostDispatchSendHeadState mkGarbageSendHeadState
   count_dispatchParams_eq_routeLen endOffset_dispatchParams_eq_endOffset)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
  (ExtendedDispatchParams ExtPC ExtVariant repairedExtVariant droppedRoomWaitExtVariant
   SupportedRingVariantModes repairedRingVariant_supported
   extendedDispatchLaunch extendedCachedDispatchLaunch
   AfterNotifyExtDispatchState witnessExtDispatchState afterNotifyExtDispatch_satisfiable
   AfterNotifyExtCachedDispatchState witnessExtCachedDispatchState
   afterNotifyExtCachedDispatch_satisfiable
   ExtK25DispatchPost ExtK26CachedDispatchPost extRecvXOfState extRecvXAddr
   extendedDispatch_correct extendedDispatch_implementsAll extendedDispatch_completes
   extendedCachedDispatch_correct extendedCachedDispatch_implementsAll
   extendedCachedDispatch_completes
   neg_ext_k25_droppedRoomWait_not_drf concreteExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink
  (DispatchSite siteAgent K25SiteLowered K26SiteLowered RecvPutWarpHistoryPaired
   extendedDispatch_run_site_lowered extendedCachedDispatch_run_site_lowered)
open VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract
  (K27PC repairedK27Variant repairedK27Launch AfterNotifyCombineState
   k27SendHead_eq_parametric repairedK27_completes repairedK27_implementsAll)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
  (S4PC xAddr channelHead channelTail
   parametricCombineS4Launch AfterNotifyS4 RowLayoutS4 StartS4 combineOfS4State)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
  (ExtendedCombineParams ExtCombinePC
   extXAddr extSendHeadAddr extChannelHead extChannelTail extSharedTail extWarpHead
   extendedCombineS4Launch extendedCombineS4LaunchWith
   ExtAfterNotifyS4 ExtRowLayoutS4 ExtStartS4 combineOfExtS4State ExtCombineS4Post
   extendedCombineS4_safe extendedCombineS4_completes extendedCombineS4_implementsAll
   extendedCombineS4_relaxedHead_not_drf extendedCombineS4_ctaSharedPlain_not_drf
   extendedCombineS4_twoFlag_not_drf extendedCombineS4_nonSymm_fault)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
  (rankExpertContribution topkExpertEval sum_rankExpertContribution_eq_topk_sum
   readIntCell readIntCell_of_int evalLocalExperts
   evalLocalExperts_eq_rankExpertContribution_of_k25
   evalLocalExperts_eq_rankExpertContribution_of_k26
   k25SendHead_preserves_evalLocalExperts
   afterNotifyCombineState_to_s4 dispatchParams_pos_routeToken_eq
   dispatch_with_expert_satisfies_rowLayoutS4 ringLaunch_run_numRanks
   CombineStageS4Bridge mkCombineS4StartState mkCombineS4StartState_satisfies_bridge
   deepep_end_to_end_repaired deepep_end_to_end_repaired_completes
   deepep_cached_end_to_end_repaired deepep_cached_end_to_end_repaired_completes
   witnessExpertId witnessExpertNonId witnessCachedPayload)

/-! ## 1. Genuine K22 Multi-Rank S4 Execution & Memory-to-Routing Bridge -/

/-- UNSIGNED. Decode a `Bool` cell out of S4 memory (defaulting to `false`). -/
def readBoolCell (c : MemCell) : Bool :=
  (c.readAs .bool).getD Bool.false

@[simp] theorem readBoolCell_of_bool (b : Bool) : readBoolCell (.of .bool b) = b := by
  simp [readBoolCell, MemCell.readAs_of_same]

/-- UNSIGNED. Extract the destination-rank `MoERouting` **directly from K22's final S4 memory**
`σ`, reading `is_token_in_rank[t, d]` at `isTokenInRankAddr s.val t.val d.val` on every rank `s`. -/
noncomputable def routingOfK22State (P : DispatchParams) (σ : DistState) :
    MoERouting P.numRanks P.numTokens where
  dest s t := Finset.univ.filter fun d : Fin P.numRanks =>
    readBoolCell (σ.cell (isTokenInRankAddr s.val t.val d.val)) = Bool.true
  weight := P.routing.weight

/-- UNSIGNED. Read `num_tokens_per_rank[d]` written by K22 on rank `s` directly from S4 memory. -/
def numTokensPerRankOfK22State (numRanks : Nat) (σ : DistState)
    (s d : Fin numRanks) : Nat :=
  ParametricS4.readNatCell (σ.cell (numTokensPerRankAddr s.val d.val))

/-- UNSIGNED. Read `num_tokens_per_expert[e]` written by K22 on rank `s` directly from S4 memory. -/
def numTokensPerExpertOfK22State (numExperts : Nat) (σ : DistState)
    (s : Nat) (e : Fin numExperts) : Nat :=
  ParametricS4.readNatCell (σ.cell (numTokensPerExpertAddr s e.val))

private theorem foldl_putCell_numRanks_k22 (L : List (Addr × MemCell)) (σ : DistState) :
    (L.foldl (fun acc (pv : Addr × MemCell) => canonicalCellWrites.put acc pv.1 pv.2) σ).numRanks =
      σ.numRanks := by
  induction L generalizing σ with
  | nil => rfl
  | cons _ tl ih => exact ih _

private theorem fire_canonical_numRanks_k22 {P : Type} {l : Launch P}
    (hcells : l.cells = canonicalCellWrites) {s : Machine} {x : Emission}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire l s x mem pend v) :
    mem.numRanks = s.mem.numRanks := by
  cases hf with
  | load => rfl
  | store => rw [hcells]; rfl
  | update => rw [hcells]; rfl
  | fence => rfl
  | wait => rfl
  | bump _ b _ _ =>
    rw [hcells]
    cases b with
    | mk bc _ _ _ =>
      cases bc with
      | word _ => rfl
      | phase _ _ => rfl
      | rendezvous _ => rfl
      | delivered _ => rfl
  | discardAdd => rw [hcells]; rfl
  | initiate => rfl

private theorem fireGroup_canonical_numRanks_k22 {P : Type} {l : Launch P}
    (hcells : l.cells = canonicalCellWrites) {a : Agent} {s : Machine} {xs : List Emission}
    {final : Machine} {vs : List (Option MemCell)}
    (hfg : FireGroup l a s xs final vs) :
    final.mem.numRanks = s.mem.numRanks := by
  induction hfg with
  | nil => rfl
  | cons _ _ _ hf _ ih => exact ih.trans (fire_canonical_numRanks_k22 hcells hf)

/-- UNSIGNED. Every S4 `Run` of K22 (`k22Launch L rank cfg`) preserves `mem.numRanks`. -/
theorem k22Launch_run_numRanks (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (σ : DistState) {sched : Schedule} {f : Config K22PC}
    (run : Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ) sched f) :
    f.mem.numRanks = σ.numRanks := by
  have hgo : ∀ {s u : Config K22PC} {cs : Schedule},
      Run (k22Launch L rank cfg) s cs u → u.mem.numRanks = s.mem.numRanks := by
    intro s u cs r
    induction r with
    | nil _ => rfl
    | @cons s t u ch cs mv _ ih =>
      refine ih.trans ?_
      cases mv with
      | segment _ hcode _ _ hsucc =>
        rw [hcode] at hsucc
        simp only [k22Launch, VeriTile.Bench.TileScaleDeepEPV1.Layout.k22EmptySeg, Option.some.injEq] at hsucc
        rw [hsucc]
      | fire _ _ hfg =>
        exact fireGroup_canonical_numRanks_k22 rfl hfg
      | @deliver pre post o b old _ _ _ _ _ _ _ =>
        cases b with
        | mk bc _ _ _ =>
          cases bc with
          | word _ => exact foldl_putCell_numRanks_k22 _ s.mem
          | phase _ _ => exact foldl_putCell_numRanks_k22 _ s.mem
          | rendezvous _ => exact foldl_putCell_numRanks_k22 _ s.mem
          | delivered _ => exact foldl_putCell_numRanks_k22 _ s.mem
  exact hgo run

private theorem not_isK22WrittenAddr_of_global_ne (L : LayoutParams) {r1 r2 : Rank}
    (hne : r1 ≠ r2) (reg : VeriTile.Triton.RegionName) (off : Nat) :
    ¬ IsK22WrittenAddr L r2 ⟨.global r1, reg, off⟩ := by
  rintro (⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h⟩)
  · simp [shExpertAddr] at h
  · simp [shRankAddr] at h
  · simp [numTokensPerExpertAddr] at h; exact hne h.1
  · simp [numTokensPerRankAddr] at h; exact hne h.1
  · simp [isTokenInRankAddr] at h; exact hne h.1

/-- UNSIGNED. Sequential multi-rank S4 execution of K22 (`get_dispatch_layout_main`) across ranks
`0, 1, ..., k - 1` directly on one evolving `DistState`: each rank `r` executes `k22Launch` from
its own `P.topkIdx ⟨r, hr⟩` table into `Space.global r`, handing its final S4 memory directly to
the next rank (and after all `P.numRanks` ranks, directly to K23). -/
inductive K22AllRanksRun (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) : Nat → DistState → DistState → Prop where
  | nil (σ₀ : DistState) :
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg 0 σ₀ σ₀
  | snoc {k : Nat} (hk : k < P.numRanks) {σ₀ σ_k : DistState}
      (hprev : K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg k σ₀ σ_k)
      (sched : Schedule) (f : Config K22PC)
      (hrun : Run (k22Launch
          (LayoutParams.ofDispatchParams P ⟨k, hk⟩ threads expertsPerSM ranksPerSM
            hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
          k cfg)
        ((k22Launch
          (LayoutParams.ofDispatchParams P ⟨k, hk⟩ threads expertsPerSM ranksPerSM
            hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
          k cfg).initial σ_k) sched f)
      (hcomp : Complete f) :
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg (k + 1) σ₀ f.mem

/-- UNSIGNED. Postcondition established on `σ_k22` after all `P.numRanks` ranks complete K22:
preserves `numRanks`, populates `num_tokens_per_rank`, `is_token_in_rank`, and
`num_tokens_per_expert` on every rank `s`, and proves `routingOfK22State P σ_k22 = P.routing`. -/
def K22AllRanksPost (P : DispatchParams) (σ₀ σ_k22 : DistState) : Prop :=
  σ_k22.numRanks = σ₀.numRanks ∧
  (∀ s d : Fin P.numRanks,
    σ_k22.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d) ∧
    numTokensPerRankOfK22State P.numRanks σ_k22 s d = P.routeLen s d) ∧
  (∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    σ_k22.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d) ∧
    readBoolCell (σ_k22.cell (isTokenInRankAddr s.val t.val d.val)) = P.tokenToRank s t d) ∧
  (∀ (s : Fin P.numRanks) (e : Fin P.numExperts),
    σ_k22.cell (numTokensPerExpertAddr s.val e.val) =
      .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
        if P.topkIdx s t j = some e then 1 else 0)) ∧
  routingOfK22State P σ_k22 = P.routing

private theorem routingOfK22State_eq_of_cells (P : DispatchParams) {σ : DistState}
    (hTok : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      σ.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d)) :
    routingOfK22State P σ = P.routing := by
  cases hR : P.routing with
  | mk dest weight =>
    unfold routingOfK22State
    simp only [hR, MoERouting.mk.injEq, and_true]
    funext s t
    ext d
    have hMem := P.mem_routing_dest s t d
    rw [hR] at hMem
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, hTok s t d, readBoolCell_of_bool]
    exact hMem.symm

/-- UNSIGNED. **Multi-rank K22 correctness & memory-to-routing bridge (`#2600`):**
under `DL85CompilerBarrier cfg` and `DL85ClearOrdering clearCfg`, EVERY completing multi-rank
K22 S4 run (`K22AllRanksRun ... P.numRanks σ₀ σ_k22`) populates exact `num_tokens_per_rank`,
`is_token_in_rank`, and `num_tokens_per_expert` on all ranks, preserves `σ_k22.numRanks = σ₀.numRanks`,
and satisfies `routingOfK22State P σ_k22 = P.routing`. -/
theorem k22AllRanksRun_correct (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    {σ₀ σ_k22 : DistState}
    (hRunAll : K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22) :
    K22AllRanksPost P σ₀ σ_k22 := by
  let _ := hClear
  have hPrefix : ∀ (m : Nat) {σ_m : DistState},
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg m σ₀ σ_m →
      σ_m.numRanks = σ₀.numRanks ∧
      (∀ (s : Fin P.numRanks), s.val < m →
        (∀ d : Fin P.numRanks,
          σ_m.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d)) ∧
        (∀ (t : Fin P.numTokens) (d : Fin P.numRanks),
          σ_m.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d)) ∧
        (∀ e : Fin P.numExperts,
          σ_m.cell (numTokensPerExpertAddr s.val e.val) =
            .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
              if P.topkIdx s t j = some e then 1 else 0))) := by
    clear hRunAll
    intro m σ_m hR
    induction hR with
    | nil _ => exact ⟨rfl, fun s hs => absurd hs (Nat.not_lt_zero _)⟩
    | @snoc k hk σ₀' σ_k hprev sched f hrun hcomp ih =>
      obtain ⟨hnum_k, hcells_k⟩ := ih
      let L_k := LayoutParams.ofDispatchParams P ⟨k, hk⟩ threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
      have hnum_f : f.mem.numRanks = σ₀'.numRanks :=
        (k22Launch_run_numRanks L_k k cfg σ_k hrun).trans hnum_k
      have hPostRaw : K22LayoutPost L_k k σ_k f :=
        (k22_implementsAll L_k k cfg hDL85 σ_k).2 sched f hrun hcomp
      have hPostDP :=
        (k22_correct_for_dispatchParams P ⟨k, hk⟩ threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
          cfg hDL85 clearCfg hClear σ_k).2.2.2.2.2 sched f hrun hcomp
      refine ⟨hnum_f, fun s hs => ?_⟩
      by_cases hsk : s.val = k
      · have hsEq : s = ⟨k, hk⟩ := Fin.ext hsk
        subst hsEq
        exact hPostDP
      · have hslt : s.val < k := by omega
        obtain ⟨hR_prev, hT_prev, hE_prev⟩ := hcells_k s hslt
        refine ⟨fun d => ?_, fun t d => ?_, fun e => ?_⟩
        · exact (hPostRaw.2.2.2 _ (not_isK22WrittenAddr_of_global_ne L_k hsk _ _)).trans (hR_prev d)
        · exact (hPostRaw.2.2.2 _ (not_isK22WrittenAddr_of_global_ne L_k hsk _ _)).trans (hT_prev t d)
        · exact (hPostRaw.2.2.2 _ (not_isK22WrittenAddr_of_global_ne L_k hsk _ _)).trans (hE_prev e)
  obtain ⟨hnum, hAll⟩ := hPrefix P.numRanks hRunAll
  have hRank : ∀ s d : Fin P.numRanks,
      σ_k22.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d) ∧
      numTokensPerRankOfK22State P.numRanks σ_k22 s d = P.routeLen s d := by
    intro s d
    have hc := (hAll s s.isLt).1 d
    exact ⟨hc, by simp [numTokensPerRankOfK22State, hc, ParametricS4.readNatCell]⟩
  have hTok : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      σ_k22.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d) ∧
      readBoolCell (σ_k22.cell (isTokenInRankAddr s.val t.val d.val)) = P.tokenToRank s t d := by
    intro s t d
    have hc := (hAll s s.isLt).2.1 t d
    exact ⟨hc, by rw [hc, readBoolCell_of_bool]⟩
  have hExp : ∀ (s : Fin P.numRanks) (e : Fin P.numExperts),
      σ_k22.cell (numTokensPerExpertAddr s.val e.val) =
        .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
          if P.topkIdx s t j = some e then 1 else 0) :=
    fun s e => (hAll s s.isLt).2.2 e
  exact ⟨hnum, hRank, hTok, hExp, routingOfK22State_eq_of_cells P (fun s t d => (hTok s t d).1)⟩

/-- UNSIGNED. Symbolic completeness of multi-rank K22 (`K22AllRanksRun`): for every `P`, valid K22
launch geometry, `DL85CompilerBarrier cfg`, `DL85ClearOrdering clearCfg`, and any initial `σ₀`,
there exists `σ_k22` reachable by completing all `P.numRanks` K22 launches (each satisfying
`SoundLaunch ∧ DRF ∧ NoFault`) and satisfying `K22AllRanksPost P σ₀ σ_k22`. -/
theorem k22AllRanksRun_completes (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) :
    ∃ σ_k22 : DistState,
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22 ∧
      K22AllRanksPost P σ₀ σ_k22 ∧
      (∀ (s : Fin P.numRanks) (σ : DistState),
        let L := LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
        SoundLaunch (k22Launch L s.val cfg) ∧
        DRF (k22Launch L s.val cfg) σ ∧
        (∀ sched f, Run (k22Launch L s.val cfg) ((k22Launch L s.val cfg).initial σ) sched f →
          ¬ Fault (k22Launch L s.val cfg) f)) := by
  have hGo : ∀ m (hm : m ≤ P.numRanks), ∃ σ_m : DistState,
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg m σ₀ σ_m := by
    intro m
    induction m with
    | zero => intro _; exact ⟨σ₀, .nil σ₀⟩
    | succ k ih =>
      intro hSk
      have hk : k < P.numRanks := Nat.lt_of_succ_le hSk
      obtain ⟨σ_k, hprev⟩ := ih (Nat.le_of_lt hk)
      let L_k := LayoutParams.ofDispatchParams P ⟨k, hk⟩ threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
      obtain ⟨sched, f, hrun, hcomp, _⟩ := k22_completes L_k k cfg hDL85 σ_k
      exact ⟨f.mem, .snoc hk hprev sched f hrun hcomp⟩
  obtain ⟨σ_k22, hRunAll⟩ := hGo P.numRanks (Nat.le_refl _)
  refine ⟨σ_k22, hRunAll,
    k22AllRanksRun_correct P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear hRunAll,
    fun s σ => ?_⟩
  let L := LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
  exact ⟨k22_soundLaunch L s.val cfg, k22_drf L s.val cfg hDL85 σ, k22_noFault L s.val cfg σ⟩

/-! ## 2. K22-Composed Single-Channel Full & Cached End-to-End S4 Pipelines -/

private theorem pos_eq_card_filter {n T : Nat} (R : MoERouting n T) (s d : Fin n) (m : Nat) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d m =
      (Finset.univ.filter fun t : Fin T => t.val < m ∧ d ∈ R.dest s t).card := by
  induction m with
  | zero => simp [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos]
  | succ m ih =>
    rw [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos, ih]
    by_cases hm : m < T
    · by_cases hd : d ∈ R.dest s ⟨m, hm⟩
      · have hset :
            Finset.univ.filter (fun t : Fin T => t.val < m + 1 ∧ d ∈ R.dest s t) =
              insert ⟨m, hm⟩ (Finset.univ.filter fun t : Fin T => t.val < m ∧ d ∈ R.dest s t) := by
          ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
          constructor
          · rintro ⟨hlt, hmem⟩
            by_cases hx : x.val = m
            · exact Or.inl (Fin.ext hx)
            · exact Or.inr ⟨by omega, hmem⟩
          · rintro (rfl | ⟨hlt, hmem⟩)
            · exact ⟨Nat.lt_succ_self m, hd⟩
            · exact ⟨by omega, hmem⟩
        rw [hset, Finset.card_insert_of_notMem (by simp)]; simp [hm, hd]
      · have hset :
            Finset.univ.filter (fun t : Fin T => t.val < m + 1 ∧ d ∈ R.dest s t) =
              Finset.univ.filter (fun t : Fin T => t.val < m ∧ d ∈ R.dest s t) := by
          ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
          constructor
          · rintro ⟨hlt, hmem⟩
            refine ⟨?_, hmem⟩
            by_contra hge
            have hx : x = ⟨m, hm⟩ := Fin.ext (by simp only; omega)
            exact hd (hx ▸ hmem)
          · rintro ⟨hlt, hmem⟩; exact ⟨by omega, hmem⟩
        rw [hset]; simp [hm, hd]
    · have hset :
          Finset.univ.filter (fun t : Fin T => t.val < m + 1 ∧ d ∈ R.dest s t) =
            Finset.univ.filter (fun t : Fin T => t.val < m ∧ d ∈ R.dest s t) := by
        ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        have := x.isLt
        constructor <;> rintro ⟨_, h⟩ <;> exact ⟨by omega, h⟩
      rw [hset]; simp [hm]

private theorem parametric_count_eq_routeLen (P : DispatchParams) (s d : Fin P.numRanks) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count P.routing s d = P.routeLen s d := by
  rw [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count, pos_eq_card_filter]
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
  rw [← List.toFinset_card_of_nodup (P.routeTokens_nodup s d)]
  congr 1; ext t
  simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens, P.mem_routing_dest]

private theorem withPayload_tokenToRank (P : DispatchParams)
    (np : Fin P.numRanks → Fin P.numTokens → ℝ)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks) :
    (P.withPayload np).tokenToRank s t d = P.tokenToRank s t d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
  congr 1; funext j
  cases P.topkIdx s t j <;> rfl

private theorem withPayload_routing (P : DispatchParams)
    (np : Fin P.numRanks → Fin P.numTokens → ℝ) :
    (P.withPayload np).routing = P.routing := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routing
  congr 1
  · funext s t; ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    rw [withPayload_tokenToRank]
  · funext s t d
    refine Finset.sum_congr rfl fun j _ => ?_
    cases P.topkIdx s t j with
    | none => rfl
    | some e =>
      dsimp only
      by_cases h : P.ownsExpert d e
      · have h' : (P.withPayload np).ownsExpert d e := h
        rw [if_pos h', if_pos h]
      · have h' : ¬ (P.withPayload np).ownsExpert d e := h
        rw [if_neg h', if_neg h]

private theorem withPayload_startOffset (P : DispatchParams)
    (np : Fin P.numRanks → Fin P.numTokens → ℝ) :
    (P.withPayload np).startOffset = P.startOffset := by
  funext s d
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
  refine Finset.sum_congr rfl fun s' _ => ?_
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  congr 1
  apply List.filter_congr
  intro t _
  exact withPayload_tokenToRank P np s' t d

private theorem withPayloadH_routing (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    (E.withPayloadH np).toDispatchParams.routing = E.toDispatchParams.routing :=
  withPayload_routing E.toDispatchParams (fun s t => np s t ⟨0, E.hHidden⟩)

/-- UNSIGNED (`#2600` Item 1 — FULL K22-COMPOSED S4 PIPELINE).
**End-to-end repaired DeepEP v1 S4 composition with K22 directly in the chain:**
`K22 (all ranks, from raw P.topkIdx) → K23 (from σ_k22 & routingOfK22State P σ_k22) →
 K25 (payload + send_head) → evalLocalExperts P E → K27 → S4 K28`.

- K23 starts directly from K22's final S4 memory `σ_k22`, and K23, K25 `send_head`, and K28 are
  parameterized by `routingOfK22State P σ_k22` (extracted directly from K22's `is_token_in_rank`
  cells in `σ_k22`).
- Carries explicit `DL85CompilerBarrier cfg` (`DL:103`, `DL:147`) and `DL85ClearOrdering clearCfg`
  (`DL:89`, `DL:120`; source-to-model record only, satisfiable via `{}` /
  `dl85ClearOrdering_satisfiable`).
- Residual boundaries: K25 (`parametricDispatchLaunch P`) reads `P.tokenToRank` functionally from
  `P` (proved equal to `σ_k22`'s K22 `is_token_in_rank` cells); K28 uses `#2670`'s narrower
  coordinator schedule (`ParametricS4.lean:69–78`) and single-channel geometry (relaxed in §3–§4). -/
theorem deepep_k22_end_to_end_repaired
    (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ σ_k22 : DistState) (hnum : σ₀.numRanks = P.numRanks)
    (runK22 : K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant).initial σ_k22)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched25sh : Schedule} {f25sh : Config K25SendHeadPC}
    (run25sh : Run (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22))
      ((k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)).initial f25.mem)
      sched25sh f25sh)
    (comp25sh : Complete f25sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : CombineStageS4Bridge P E f25sh.mem f27.mem σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
        (routingOfK22State P σ_k22) (fun d s => P.startOffset s d))
      ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap
        (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    K22AllRanksPost P σ₀ σ_k22 ∧
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem ∧
    K25DispatchPost P f23.mem f25 ∧
    PostDispatchSendHeadState P.numRanks P.numTokens (routingOfK22State P σ_k22) f25sh.mem ∧
    AfterNotifyCombineState P.numRanks P.numTokens (routingOfK22State P σ_k22) f27.mem ∧
    AfterNotifyS4 P.numRanks P.numTokens (routingOfK22State P σ_k22) σ_k28 ∧
    Safe (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
      (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) σ_k28 ∧
    ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
      (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28.history ∧
    ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
      (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28 ∧
    (∀ s d : Fin P.numRanks,
      ParametricS4.readNatCell (f28.mem.cell (channelTail s.val d.val)) =
        numTokensPerRankOfK22State P.numRanks σ_k22 s d) ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State P σ_k22).dest s t)) →
      ∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          moeCombine order
            (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) s (t, ()) ∧
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ (routingOfK22State P σ_k22).dest s t,
            rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
            topkExpertEval P E s t (P.payload s t))) := by
  have hK22 := k22AllRanksRun_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear runK22
  have hnumK22 : σ_k22.numRanks = P.numRanks := hK22.1.trans hnum
  have hReq : routingOfK22State P σ_k22 = P.routing := hK22.2.2.2.2
  rw [hReq] at run23 run25sh run28 ⊢
  have hE2E := deepep_end_to_end_repaired P cap hcap E σ_k22 hnumK22
    run23 comp23 run25 comp25 run25sh comp25sh run27 comp27 σ_k28 hBridge run28 comp28
  rcases hE2E with ⟨h23, h25, h25sh, h27, hAS4, hSafe, hDrf, hNF, hDrain, hOut⟩
  refine ⟨hK22, h23, h25, h25sh, h27, hAS4, hSafe, hDrf, hNF, ?_, hOut⟩
  intro s d
  rw [hDrain s d, (hK22.2.1 s d).2]
  exact parametric_count_eq_routeLen P s d

/-- UNSIGNED (`#2600` Item 1). **Symbolic completeness of the full K22-composed S4 pipeline:**
for ANY symbolic `P : DispatchParams`, `cap > 0`, `E`, valid K22 geometry, `DL85CompilerBarrier`,
`DL85ClearOrdering`, and ANY `σ₀` with `σ₀.numRanks = P.numRanks`, there EXIST completing,
race-free S4 runs of K22 (all ranks) → K23 → K25 → K25 `send_head` → `E` → K27 → S4 K28
delivering the exact arbitrary-expert MoE output. -/
theorem deepep_k22_end_to_end_repaired_completes
    (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ∃ (σ_k22 : DistState)
      (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config S4PC),
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22 ∧
      K22AllRanksPost P σ₀ σ_k22 ∧
      Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant).initial σ_k22)
        sched23 f23 ∧ Complete f23 ∧
      ¬ DataRace (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
        f23.history ∧
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (parametricDispatchLaunch P repairedRingVariant) f25.history ∧
      Run (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22))
        ((k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)).initial f25.mem)
        sched25sh f25sh ∧ Complete f25sh ∧
      ¬ DataRace (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)) f25sh.history ∧
      Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
        ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem)
        sched27 f27 ∧ Complete f27 ∧
      ¬ DataRace (repairedK27Launch P.numRanks P.numTokens repairedK27Variant) f27.history ∧
      Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d))
        ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)).initial
          (mkCombineS4StartState P E f25sh.mem f27.mem)) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28.history ∧
      ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28 ∧
      (∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ (routingOfK22State P σ_k22).dest s t,
            rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
            topkExpertEval P E s t (P.payload s t))) := by
  obtain ⟨σ_k22, hRunK22, hPostK22, _⟩ :=
    k22AllRanksRun_completes P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hnumK22 : σ_k22.numRanks = P.numRanks := hPostK22.1.trans hnum
  have hReq : routingOfK22State P σ_k22 = P.routing := hPostK22.2.2.2.2
  obtain ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
    r23, c23, d23, r25, c25, d25, r25sh, c25sh, d25sh, r27, c27, d27, r28, c28, d28, nf28, hout⟩ :=
    deepep_end_to_end_repaired_completes P cap hcap E σ_k22 hnumK22
  refine ⟨σ_k22, s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28, hRunK22, hPostK22, ?_⟩
  rw [hReq]
  exact ⟨r23, c23, d23, r25, c25, d25, r25sh, c25sh, d25sh, r27, c27, d27, r28, c28, d28, nf28, hout⟩

/-- UNSIGNED (`#2600` Item 1 — CACHED K22-COMPOSED S4 PIPELINE).
Composes `K22 (all ranks) → K23 → K25 → K24 → K26 (payload + send_head) → evalLocalExperts → K27 → S4 K28`,
with K22's final S4 state `σ_k22` feeding `routingOfK22State P σ_k22` through both the initial
layout/notify/dispatch pass and the cached K24 → K26 → K27 → K28 pass.
Residual boundary: K24 starts directly from `f25.mem` (state immediately after K25, not after a
first iteration's `K25 send_head → K27 → K28`). -/
theorem deepep_k22_cached_end_to_end_repaired
    (P : DispatchParams) (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ σ_k22 : DistState) (hnum : σ₀.numRanks = P.numRanks)
    (runK22 : K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant).initial σ_k22)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched24 : Schedule} {f24 : Config K24PC}
    (run24 : Run (repairedK24Launch P.numRanks repairedNotifyVariant)
      ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched24 f24)
    (comp24 : Complete f24)
    {sched26 : Schedule} {f26 : Config RingPC}
    (run26 : Run (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant)
      ((parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant).initial f24.mem)
      sched26 f26)
    (comp26 : Complete f26)
    {sched26sh : Schedule} {f26sh : Config K25SendHeadPC}
    (run26sh : Run (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22))
      ((k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)).initial f26.mem)
      sched26sh f26sh)
    (comp26sh : Complete f26sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f26sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : CombineStageS4Bridge (P.withPayload newPayload) E f26sh.mem f27.mem σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
        (routingOfK22State P σ_k22) (fun d s => P.startOffset s d))
      ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap
        (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    K22AllRanksPost P σ₀ σ_k22 ∧
    K25DispatchPost P f23.mem f25 ∧
    K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
    Safe (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
      (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) σ_k28 ∧
    ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
      (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28.history ∧
    ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
      (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State P σ_k22).dest s t)) →
      ∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          moeCombine order
            (fun s' d i => rankExpertContribution (P.withPayload newPayload) E s' i.1 d (newPayload s' i.1))
            s (t, ()) ∧
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ (routingOfK22State P σ_k22).dest s t,
            rankExpertContribution (P.withPayload newPayload) E s t d (newPayload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
            topkExpertEval (P.withPayload newPayload) E s t (newPayload s t))) := by
  have hK22 := k22AllRanksRun_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear runK22
  have hnumK22 : σ_k22.numRanks = P.numRanks := hK22.1.trans hnum
  have hReq : routingOfK22State P σ_k22 = P.routing := hK22.2.2.2.2
  rw [hReq] at run23 run26sh run28 ⊢
  have hAfter23 := (repairedK23_discharges_parametricDispatch P σ_k22 hnumK22).2 sched23 f23 run23 comp23
  have hK25Post : K25DispatchPost P f23.mem f25 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem run25).trans hAfter23.numRanksEq
  have hCached := deepep_cached_end_to_end_repaired P f23.mem newPayload cap hcap E hK25Post hnum25
    run24 comp24 run26 comp26
    (by rw [withPayload_routing]; exact run26sh) comp26sh
    run27 comp27
    σ_k28 hBridge
    (by rw [withPayload_routing, withPayload_startOffset]; exact run28) comp28
  rcases hCached with ⟨-, hK26Post, -, -, -, hSafe, hDrf, hNF, -, hOut⟩
  rw [withPayload_routing, withPayload_startOffset] at hSafe hDrf hNF
  rw [withPayload_routing] at hOut
  exact ⟨hK22, hK25Post, hK26Post, hSafe, hDrf, hNF, hOut⟩

/-- UNSIGNED (`#2600` Item 1). Symbolic completeness of the cached K22-composed S4 pipeline. -/
theorem deepep_k22_cached_end_to_end_repaired_completes
    (P : DispatchParams) (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ∃ (σ_k22 : DistState)
      (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched24 : Schedule) (f24 : Config K24PC)
      (sched26 : Schedule) (f26 : Config RingPC)
      (sched26sh : Schedule) (f26sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config S4PC),
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22 ∧
      K22AllRanksPost P σ₀ σ_k22 ∧
      Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant).initial σ_k22)
        sched23 f23 ∧ Complete f23 ∧
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (repairedK24Launch P.numRanks repairedNotifyVariant)
        ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched24 f24 ∧ Complete f24 ∧
      Run (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant)
        ((parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant).initial f24.mem)
        sched26 f26 ∧ Complete f26 ∧
      Run (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22))
        ((k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)).initial f26.mem)
        sched26sh f26sh ∧ Complete f26sh ∧
      Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
        ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f26sh.mem)
        sched27 f27 ∧ Complete f27 ∧
      Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d))
        ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)).initial
          (mkCombineS4StartState (P.withPayload newPayload) E f26sh.mem f27.mem)) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28.history ∧
      ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap
          (routingOfK22State P σ_k22) (fun d s => P.startOffset s d)) f28 ∧
      K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
      (∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ (routingOfK22State P σ_k22).dest s t,
            rankExpertContribution (P.withPayload newPayload) E s t d (newPayload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
            topkExpertEval (P.withPayload newPayload) E s t (newPayload s t))) := by
  obtain ⟨σ_k22, hRunK22, hPostK22, _⟩ :=
    k22AllRanksRun_completes P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hnumK22 : σ_k22.numRanks = P.numRanks := hPostK22.1.trans hnum
  have hReq : routingOfK22State P σ_k22 = P.routing := hPostK22.2.2.2.2
  obtain ⟨s23, f23, s25, f25, s24, f24, s26, f26, s26sh, f26sh, s27, f27, s28, f28,
    r23, c23, r25, c25, r24, c24, -, r26, c26, -, r26sh, c26sh, r27, c27, -,
    r28, c28, d28, nf28, hK26Post, hout⟩ :=
    deepep_cached_end_to_end_repaired_completes P newPayload cap hcap E σ_k22 hnumK22
  rw [withPayload_routing] at r26sh hout
  rw [withPayload_routing, withPayload_startOffset] at r28 d28 nf28
  refine ⟨σ_k22, s23, f23, s25, f25, s24, f24, s26, f26, s26sh, f26sh, s27, f27, s28, f28,
    hRunK22, hPostK22, ?_⟩
  rw [hReq]
  exact ⟨r23, c23, r25, c25, r24, c24, r26, c26, r26sh, c26sh, r27, c27, r28, c28, d28, nf28,
    hK26Post, hout⟩

/-! ## 3. Single-Channel K22 → K23 → K25 → E → K27 → Extended K28 (Arbitrary `chunk`, `numRedWarps`, `cap`) -/

/-- UNSIGNED. Extended K28 parameter bundle at `numChannels = 1, hidden = 1` with **arbitrary**
`chunk ≥ 1`, `numRedWarps ≥ 1`, and `cap ≥ chunk + (numRedWarps - 1)`, routed by `R`
(instantiated below with `routingOfK22State P σ_k22`). -/
def singleChannelExtCombineParams (P : DispatchParams) (R : MoERouting P.numRanks P.numTokens)
    (cap chunk numRedWarps : Nat)
    (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel) :
    ExtendedCombineParams where
  n := P.numRanks
  T := P.numTokens
  cap := cap
  numChannels := 1
  hidden := 1
  chunk := chunk
  numRedWarps := numRedWarps
  hChannels := Nat.zero_lt_one
  hHidden := Nat.zero_lt_one
  hChunk := hChunk
  hRedWarps := hRedWarps
  hCap := hCap
  hSentinel := hSentinel
  R := R
  off := fun _ s d => P.startOffset s d

private theorem singleChannelExt_chPos_eq (P : DispatchParams) (R : MoERouting P.numRanks P.numTokens)
    (cap chunk numRedWarps : Nat) (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (s d : Fin P.numRanks) (t : Nat) (ht : t ≤ P.numTokens) :
    (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel).chPos
        ⟨0, Nat.zero_lt_one⟩ s d t =
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d t := by
  have hStart : (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel).chTokenStart
      ⟨0, Nat.zero_lt_one⟩ = 0 := by
    simp [singleChannelExtCombineParams, ExtendedCombineParams.chTokenStart]
  have hEnd : (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel).chTokenEnd
      ⟨0, Nat.zero_lt_one⟩ = P.numTokens := by
    simp [singleChannelExtCombineParams, ExtendedCombineParams.chTokenEnd,
      ExtendedCombineParams.chTokenStart, ExtendedCombineParams.tokensPerChannel]
  rw [ExtendedCombineParams.chPos, hStart, hEnd]
  change VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d (min t P.numTokens) -
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d 0 =
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d t
  rw [Nat.min_eq_left ht, show VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d 0 = 0 from rfl,
    Nat.sub_zero]

private theorem singleChannelExt_chCount_eq (P : DispatchParams) (R : MoERouting P.numRanks P.numTokens)
    (cap chunk numRedWarps : Nat) (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (s d : Fin P.numRanks) :
    (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel).chCount
        ⟨0, Nat.zero_lt_one⟩ s d =
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count R s d := by
  have hEnd : (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel).chTokenEnd
      ⟨0, Nat.zero_lt_one⟩ = P.numTokens := by
    simp [singleChannelExtCombineParams, ExtendedCombineParams.chTokenEnd,
      ExtendedCombineParams.chTokenStart, ExtendedCombineParams.tokensPerChannel]
  unfold ExtendedCombineParams.chCount VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count
  rw [hEnd]
  exact singleChannelExt_chPos_eq P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel s d P.numTokens (Nat.le_refl _)

private theorem singleChannelExt_chSendHead_eq (P : DispatchParams) (R : MoERouting P.numRanks P.numTokens)
    (cap chunk numRedWarps : Nat) (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks) :
    (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel).chSendHead
        ⟨0, Nat.zero_lt_one⟩ s t d =
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27SendHead R s t d := by
  unfold ExtendedCombineParams.chSendHead VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27SendHead
  rw [singleChannelExt_chPos_eq P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel s d t.val (Nat.le_of_lt t.isLt),
      singleChannelExt_chPos_eq P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel s d (t.val + 1) t.isLt,
      singleChannelExt_chCount_eq P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel s d]
  dsimp only [singleChannelExtCombineParams]
  by_cases hd : d ∈ R.dest s t
  · split_ifs <;> first | rfl | contradiction
  · have hp : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d (t.val + 1) =
        VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d t.val := by
      rw [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos_succ]; simp [hd]
    split_ifs <;> first | contradiction | (rw [hp]) | rfl

/-- UNSIGNED. Single-channel inter-stage S4 bridge connecting K25 + `evalLocalExperts` (`σ_disp`)
and repaired K27 (`σ_k27`) directly into `ParametricS4Extended.extendedCombineS4Launch` at
`numChannels = 1, hidden = 1` for arbitrary `chunk ≥ 1` and `numRedWarps ≥ 1`.
Note: `extSendHeadAddr` is inherited verbatim from `σ_k27`, while `channelHead`/`channelTail`
map from single-channel `d` to `Nat.pair 0 d` in `extChannelHead`/`extChannelTail`. -/
structure SingleChannelExtCombineBridge (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (Ec : ExtendedCombineParams)
    (hN : Ec.n = P.numRanks) (hH : Ec.hidden = 1)
    (σ_disp σ_k27 σ_k28 : DistState) : Prop where
  headEq : ∀ s d : Fin P.numRanks,
    σ_k28.cell (extChannelHead 0 s.val d.val) = σ_k27.cell (channelHead s.val d.val)
  tailEq : ∀ s d : Fin P.numRanks,
    σ_k28.cell (extChannelTail 0 s.val d.val) = σ_k27.cell (channelTail s.val d.val)
  sendHeadEq : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    σ_k28.cell (extSendHeadAddr P.numRanks s.val t.val d.val) =
      σ_k27.cell (ParametricS4.sendHeadAddr P.numRanks s.val t.val d.val)
  expertXEq : ∀ (d : Fin P.numRanks) (row : Nat),
    σ_k28.cell (extXAddr 1 d.val row 0) = MemCell.real (evalLocalExperts P E σ_disp d row)
  k28Start : ExtStartS4 Ec σ_k28

/-- UNSIGNED. Canonical extended-K28 start state at `numChannels = 1, hidden = 1` built directly
from `σ_disp` and repaired K27's final state `σ_k27`. Proves `SingleChannelExtCombineBridge` is
always inhabited for every symbolic `(P, E, chunk, numRedWarps, cap)`. -/
noncomputable def mkSingleChannelExtCombineStartState (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 : DistState) : DistState where
  numRanks := σ_k27.numRanks
  cell p :=
    if p.region.name = "x" then
      match p.space with
      | .global d =>
        if hd : d < P.numRanks then MemCell.real (evalLocalExperts P E σ_disp ⟨d, hd⟩ p.offset)
        else σ_k27.cell p
      | _ => σ_k27.cell p
    else if p.region.name = "channel_head_idx" then
      match p.space with
      | .global s => σ_k27.cell (channelHead s (Nat.unpair p.offset).2)
      | _ => σ_k27.cell p
    else if p.region.name = "channel_tail_idx" then
      match p.space with
      | .global s => σ_k27.cell (channelTail s (Nat.unpair p.offset).2)
      | _ => σ_k27.cell p
    else if p.region.name = "shared_channel_tail_idx" ∨ p.region.name = "warp_channel_head_idx" then
      .of .nat 0
    else σ_k27.cell p
  context := σ_k27.context

/-- UNSIGNED. `mkSingleChannelExtCombineStartState` satisfies `SingleChannelExtCombineBridge`. -/
theorem mkSingleChannelExtCombineStartState_satisfies_bridge (P : DispatchParams)
    (R : MoERouting P.numRanks P.numTokens) (E : Fin P.numExperts → ℝ → ℝ)
    (cap chunk numRedWarps : Nat) (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp σ_k27 : DistState) :
    SingleChannelExtCombineBridge P E
      (singleChannelExtCombineParams P R cap chunk numRedWarps hChunk hRedWarps hCap hSentinel)
      rfl rfl σ_disp σ_k27 (mkSingleChannelExtCombineStartState P E σ_disp σ_k27) where
  headEq s d := by simp [mkSingleChannelExtCombineStartState, extChannelHead, Nat.unpair_pair]
  tailEq s d := by simp [mkSingleChannelExtCombineStartState, extChannelTail, Nat.unpair_pair]
  sendHeadEq s t d := by simp [mkSingleChannelExtCombineStartState, extSendHeadAddr, ParametricS4.sendHeadAddr]
  expertXEq d row := by simp [mkSingleChannelExtCombineStartState, extXAddr, d.isLt]
  k28Start := {
    sharedTail := fun c s d => by simp [mkSingleChannelExtCombineStartState, extSharedTail]
    warpHead := fun c s d w => by simp [mkSingleChannelExtCombineStartState, extWarpHead]
  }

/-- UNSIGNED (`#2600` Item 1 + Item 2 — SINGLE-CHANNEL K22 → K23 → K25 → E → K27 → EXTENDED K28).
Composes K22 (all ranks), repaired K23, repaired K25 (payload + `send_head`), rank-local
`evalLocalExperts P E`, repaired K27, and PR `#2780`'s `ParametricS4Extended.extendedCombineS4Launch`
with **arbitrary `chunk ≥ 1`, `numRedWarps ≥ 1`, and `cap ≥ chunk + (numRedWarps - 1)`** (and
`P.numTokens ≤ k27Sentinel`), with **zero undischarged notify premises**. -/
theorem deepep_k22_singleChannel_extK28_repaired
    (P : DispatchParams) (cap chunk numRedWarps : Nat)
    (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (E : Fin P.numExperts → ℝ → ℝ)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ σ_k22 : DistState) (hnum : σ₀.numRanks = P.numRanks)
    (runK22 : K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant).initial σ_k22)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched25sh : Schedule} {f25sh : Config K25SendHeadPC}
    (run25sh : Run (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22))
      ((k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)).initial f25.mem)
      sched25sh f25sh)
    (comp25sh : Complete f25sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : SingleChannelExtCombineBridge P E
      (singleChannelExtCombineParams P (routingOfK22State P σ_k22) cap chunk numRedWarps
        hChunk hRedWarps hCap hSentinel) rfl rfl f25sh.mem f27.mem σ_k28)
    {sched28 : Schedule} {f28 : Config ExtCombinePC}
    (run28 : Run (extendedCombineS4Launch
        (singleChannelExtCombineParams P (routingOfK22State P σ_k22) cap chunk numRedWarps
          hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch
        (singleChannelExtCombineParams P (routingOfK22State P σ_k22) cap chunk numRedWarps
          hChunk hRedWarps hCap hSentinel)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    let Ec := singleChannelExtCombineParams P (routingOfK22State P σ_k22) cap chunk numRedWarps
      hChunk hRedWarps hCap hSentinel
    K22AllRanksPost P σ₀ σ_k22 ∧
    ExtAfterNotifyS4 Ec σ_k28 ∧
    Safe (extendedCombineS4Launch Ec) σ_k28 ∧
    ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
    ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
    (∀ s d : Fin P.numRanks,
      ParametricS4.readNatCell (f28.mem.cell (extChannelTail 0 s.val d.val)) =
        numTokensPerRankOfK22State P.numRanks σ_k22 s d) ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State P σ_k22).dest s t)) →
      ∀ s t,
        combineOfExtS4State Ec f28.mem s (t, ⟨0, Nat.zero_lt_one⟩) =
          moeCombine order
            (fun s' d (i : Fin P.numTokens × Fin 1) =>
              rankExpertContribution P E s' i.1 d (P.payload s' i.1)) s (t, ⟨0, Nat.zero_lt_one⟩) ∧
        combineOfExtS4State Ec f28.mem s (t, ⟨0, Nat.zero_lt_one⟩) =
          ∑ d ∈ (routingOfK22State P σ_k22).dest s t,
            rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfExtS4State Ec f28.mem s (t, ⟨0, Nat.zero_lt_one⟩) =
            topkExpertEval P E s t (P.payload s t))) := by
  have hK22 := k22AllRanksRun_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear runK22
  have hnumK22 : σ_k22.numRanks = P.numRanks := hK22.1.trans hnum
  have hReq : routingOfK22State P σ_k22 = P.routing := hK22.2.2.2.2
  dsimp only
  rw [hReq] at run23 run25sh hBridge run28 ⊢
  let Ec := singleChannelExtCombineParams P P.routing cap chunk numRedWarps
    hChunk hRedWarps hCap hSentinel
  have hAfter23 := (repairedK23_discharges_parametricDispatch P σ_k22 hnumK22).2 sched23 f23 run23 comp23
  have hK25Post : K25DispatchPost P f23.mem f25 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem run25).trans hAfter23.numRanksEq
  have hPostSH :=
    ((k25SendHead_implementsAll P.numRanks P.numTokens P.routing f25.mem hnum25).2
      sched25sh f25sh run25sh comp25sh).1
  have hK27End :=
    (repairedK27_implementsAll P.numRanks P.numTokens P.routing f25sh.mem hPostSH).2
      sched27 f27 run27 comp27
  have hAN : ExtAfterNotifyS4 Ec σ_k28 := {
    head := fun c s d => by
      have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
      subst hc0
      rw [hBridge.headEq s d]
      exact (hK27End.1.2.1 d s).1
    tail := fun c s d => by
      have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
      subst hc0
      rw [hBridge.tailEq s d]
      exact (hK27End.1.2.1 d s).2
    sendHead := fun c s t d _ _ => by
      have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
      subst hc0
      change σ_k28.cell (extSendHeadAddr P.numRanks s.val t.val d.val) = _
      rw [hBridge.sendHeadEq s t d, singleChannelExt_chSendHead_eq,
          ← k27SendHead_eq_parametric P.routing s t d]
      exact hK27End.1.2.2 s t d
  }
  let back : Fin P.numRanks → RankTensor P.numRanks (Fin P.numTokens × Fin 1) :=
    fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)
  have hRL : ExtRowLayoutS4 Ec back σ_k28 := by
    intro c s d t h _ _ hd
    have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
    have hh0 : h = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp h.isLt)
    subst hc0; subst hh0
    have hMem : t ∈ P.routeTokens s d := (P.mem_routeTokens s d t).mpr hd
    obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMem
    have hPos : Ec.chPos ⟨0, Nat.zero_lt_one⟩ s d t.val = k := by
      rw [singleChannelExt_chPos_eq P P.routing cap chunk numRedWarps hChunk hRedWarps hCap hSentinel
        s d t.val (Nat.le_of_lt t.isLt)]
      have hTok : P.routeToken s d k hk = t := hGet
      rw [← hTok]
      exact dispatchParams_pos_routeToken_eq P s d k hk
    have hRow : P.rows d (P.startOffset s d + k) = some (s, t) := by
      rw [P.rows_at s d k hk]
      exact congrArg (fun x => some (s, x)) hGet
    change σ_k28.cell (extXAddr 1 d.val (P.startOffset s d + Ec.chPos ⟨0, Nat.zero_lt_one⟩ s d t.val) 0) = _
    rw [hPos, hBridge.expertXEq d (P.startOffset s d + k),
        k25SendHead_preserves_evalLocalExperts P E f25.mem run25sh d (P.startOffset s d + k),
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d
          (P.startOffset s d + k) s t hRow]
  have hImpl := extendedCombineS4_implementsAll Ec back σ_k28 hAN hRL hBridge.k28Start
  have hSafe := hImpl.1
  have hPost := hImpl.2 sched28 f28 run28 comp28
  refine ⟨hK22, hAN, hSafe, hSafe.2.1 sched28 f28 run28, hSafe.2.2 sched28 f28 run28, ?_, ?_⟩
  · intro s d
    have hDr := hPost.2 ⟨0, Nat.zero_lt_one⟩ s d
    rw [hDr, singleChannelExt_chCount_eq, (hK22.2.1 s d).2]
    exact parametric_count_eq_routeLen P s d
  · intro order hcov s t
    have hEq := hPost.1 order hcov s t ⟨0, Nat.zero_lt_one⟩
    have hSum : combineOfExtS4State Ec f28.mem s (t, ⟨0, Nat.zero_lt_one⟩) =
        ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t) :=
      hEq.trans (ReduceOrder.eval_eq_sum_of_coversOn
        (fun d => rankExpertContribution P E s t d (P.payload s t)) (hcov s t))
    exact ⟨hEq, hSum, fun hdiv => hSum.trans (sum_rankExpertContribution_eq_topk_sum P hdiv E s t (P.payload s t))⟩

/-- UNSIGNED (`#2600`). Symbolic completeness of the single-channel K22 → K23 → K25 → E → K27 →
Extended K28 pipeline for arbitrary `chunk ≥ 1`, `numRedWarps ≥ 1`, and `cap ≥ chunk + (numRedWarps - 1)`. -/
theorem deepep_k22_singleChannel_extK28_completes
    (P : DispatchParams) (cap chunk numRedWarps : Nat)
    (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : P.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (E : Fin P.numExperts → ℝ → ℝ)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ∃ (σ_k22 : DistState)
      (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config ExtCombinePC),
      let Ec := singleChannelExtCombineParams P (routingOfK22State P σ_k22) cap chunk numRedWarps
        hChunk hRedWarps hCap hSentinel
      K22AllRanksRun P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg P.numRanks σ₀ σ_k22 ∧
      K22AllRanksPost P σ₀ σ_k22 ∧
      Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_k22) repairedNotifyVariant).initial σ_k22)
        sched23 f23 ∧ Complete f23 ∧
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      Run (k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22))
        ((k25SendHeadLaunch P.numRanks P.numTokens (routingOfK22State P σ_k22)).initial f25.mem)
        sched25sh f25sh ∧ Complete f25sh ∧
      Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
        ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem)
        sched27 f27 ∧ Complete f27 ∧
      Run (extendedCombineS4Launch Ec)
        ((extendedCombineS4Launch Ec).initial
          (mkSingleChannelExtCombineStartState P E f25sh.mem f27.mem)) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
      ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
      (∀ s t,
        combineOfExtS4State Ec f28.mem s (t, ⟨0, Nat.zero_lt_one⟩) =
          ∑ d ∈ (routingOfK22State P σ_k22).dest s t,
            rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfExtS4State Ec f28.mem s (t, ⟨0, Nat.zero_lt_one⟩) =
            topkExpertEval P E s t (P.payload s t))) := by
  obtain ⟨σ_k22, hRunK22, hPostK22, _⟩ :=
    k22AllRanksRun_completes P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hnumK22 : σ_k22.numRanks = P.numRanks := hPostK22.1.trans hnum
  have hReq : routingOfK22State P σ_k22 = P.routing := hPostK22.2.2.2.2
  obtain ⟨s23, f23, r23, c23, _⟩ := repairedK23_completes P.numRanks P.numTokens P.routing σ_k22
  have hAfter23 := (repairedK23_discharges_parametricDispatch P σ_k22 hnumK22).2 s23 f23 r23 c23
  obtain ⟨s25, f25, r25, c25, _⟩ :=
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_completes P f23.mem hAfter23
  have hK25Post :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      s25 f25 r25 c25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem r25).trans hAfter23.numRanksEq
  obtain ⟨s25sh, f25sh, r25sh, c25sh, _⟩ := k25SendHead_completes P.numRanks P.numTokens P.routing f25.mem
  have hPostSH :=
    ((k25SendHead_implementsAll P.numRanks P.numTokens P.routing f25.mem hnum25).2 s25sh f25sh r25sh c25sh).1
  obtain ⟨s27, f27, r27, c27, _⟩ := repairedK27_completes P.numRanks P.numTokens f25sh.mem
  have hK27End :=
    (repairedK27_implementsAll P.numRanks P.numTokens P.routing f25sh.mem hPostSH).2 s27 f27 r27 c27
  let Ec := singleChannelExtCombineParams P P.routing cap chunk numRedWarps
    hChunk hRedWarps hCap hSentinel
  let σ_k28 := mkSingleChannelExtCombineStartState P E f25sh.mem f27.mem
  have hBridge := mkSingleChannelExtCombineStartState_satisfies_bridge P P.routing E
    cap chunk numRedWarps hChunk hRedWarps hCap hSentinel f25sh.mem f27.mem
  have hAN : ExtAfterNotifyS4 Ec σ_k28 := {
    head := fun c s d => by
      have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
      subst hc0; rw [hBridge.headEq s d]; exact (hK27End.1.2.1 d s).1
    tail := fun c s d => by
      have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
      subst hc0; rw [hBridge.tailEq s d]; exact (hK27End.1.2.1 d s).2
    sendHead := fun c s t d _ _ => by
      have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
      subst hc0
      change σ_k28.cell (extSendHeadAddr P.numRanks s.val t.val d.val) = _
      rw [hBridge.sendHeadEq s t d, singleChannelExt_chSendHead_eq,
        ← k27SendHead_eq_parametric P.routing s t d]; exact hK27End.1.2.2 s t d
  }
  let back : Fin P.numRanks → RankTensor P.numRanks (Fin P.numTokens × Fin 1) :=
    fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)
  have hRL : ExtRowLayoutS4 Ec back σ_k28 := by
    intro c s d t h _ _ hd
    have hc0 : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
    have hh0 : h = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp h.isLt)
    subst hc0; subst hh0
    have hMem : t ∈ P.routeTokens s d := (P.mem_routeTokens s d t).mpr hd
    obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMem
    have hPos : Ec.chPos ⟨0, Nat.zero_lt_one⟩ s d t.val = k := by
      rw [singleChannelExt_chPos_eq P P.routing cap chunk numRedWarps hChunk hRedWarps hCap hSentinel
        s d t.val (Nat.le_of_lt t.isLt)]
      have hTok : P.routeToken s d k hk = t := hGet
      rw [← hTok]; exact dispatchParams_pos_routeToken_eq P s d k hk
    have hRow : P.rows d (P.startOffset s d + k) = some (s, t) := by
      rw [P.rows_at s d k hk]; exact congrArg (fun x => some (s, x)) hGet
    change σ_k28.cell (extXAddr 1 d.val (P.startOffset s d + Ec.chPos ⟨0, Nat.zero_lt_one⟩ s d t.val) 0) = _
    rw [hPos, hBridge.expertXEq d (P.startOffset s d + k),
        k25SendHead_preserves_evalLocalExperts P E f25.mem r25sh d (P.startOffset s d + k),
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d
          (P.startOffset s d + k) s t hRow]
  obtain ⟨s28, f28, r28, c28, d28⟩ :=
    extendedCombineS4_completes Ec back σ_k28 hAN hRL hBridge.k28Start
  have hMain := deepep_k22_singleChannel_extK28_repaired P cap chunk numRedWarps
    hChunk hRedWarps hCap hSentinel E threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ σ_k22 hnum hRunK22
    (by rw [hReq]; exact r23) c23 r25 c25 (by rw [hReq]; exact r25sh) c25sh r27 c27
    σ_k28 (by rw [hReq]; exact hBridge) (by rw [hReq]; exact r28) c28
  refine ⟨σ_k22, s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28, hRunK22, hPostK22, ?_⟩
  have hnf28 := hMain.2.2.2.2.1
  have hout := hMain.2.2.2.2.2.2
  rw [hReq] at hnf28 hout ⊢
  refine ⟨r23, c23, r25, c25, r25sh, c25sh, r27, c27, r28, c28, d28, hnf28, fun s t => ?_⟩
  let ord : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks) :=
    fun s' t' => ReduceOrder.ofList (P.routing.dest s' t').toList
  have hcov : ∀ s' t', (ord s' t').CoversOn (P.routing.dest s' t') := fun s' t' =>
    ⟨by simp [ord, ReduceOrder.leaves_ofList, Finset.nodup_toList],
     fun d => by simp [ord, ReduceOrder.leaves_ofList]⟩
  obtain ⟨-, hsum, htopk⟩ := hout ord hcov s t
  exact ⟨hsum, htopk⟩

/-! ## 4. Full Multi-Channel, Multi-Hidden, Chunked, Multi-Reduction-Warp Composition
(`K22 → Extended K25/K26 (+ PR #2775 Site Link) → Multi-Hidden Vector Expert → Extended K28`) -/

/-- UNSIGNED. Per-rank gated contribution for a **vector** per-expert transform
`expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ)` mixing arbitrarily across
all `E.hidden` coordinates of each token. -/
noncomputable def rankExpertContributionExt (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks)
    (x : Fin E.hidden → ℝ) (h : Fin E.hidden) : ℝ :=
  ∑ j : Fin E.topK,
    match E.topkIdx s t j with
    | some e => if E.toDispatchParams.ownsExpert d e then E.topkWeight s t j * expertFn e x h else 0
    | none => 0

/-- UNSIGNED. Global top-k multi-hidden MoE evaluation formula for token `(s, t)` at hidden
coordinate `h`. -/
noncomputable def topkExpertEvalExt (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (s : Fin E.numRanks) (t : Fin E.numTokens)
    (x : Fin E.hidden → ℝ) (h : Fin E.hidden) : ℝ :=
  ∑ j : Fin E.topK,
    match E.topkIdx s t j with
    | some e => E.topkWeight s t j * expertFn e x h
    | none => 0

/-- UNSIGNED. Under `E.numRanks ∣ E.numExperts`, summing `rankExpertContributionExt` over all
destination ranks `d ∈ E.toDispatchParams.routing.dest s t` equals `topkExpertEvalExt` at every
hidden coordinate `h : Fin E.hidden`. -/
theorem sum_rankExpertContributionExt_eq_topk_sum (E : ExtendedDispatchParams)
    (hdiv : E.numRanks ∣ E.numExperts)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (s : Fin E.numRanks) (t : Fin E.numTokens) (x : Fin E.hidden → ℝ) (h : Fin E.hidden) :
    ∑ d ∈ E.toDispatchParams.routing.dest s t,
      rankExpertContributionExt E expertFn s t d x h =
      topkExpertEvalExt E expertFn s t x h := by
  have h1 := sum_rankExpertContribution_eq_topk_sum E.toDispatchParams hdiv
    (fun e _ => expertFn e x h) s t 0
  unfold rankExpertContribution topkExpertEval at h1
  dsimp only at h1
  unfold rankExpertContributionExt topkExpertEvalExt
  refine (Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun j _ => ?_).trans
    (h1.trans (Finset.sum_congr rfl fun j _ => ?_))
  · cases hsel : E.topkIdx s t j with
    | none =>
      have hsel' : E.toDispatchParams.topkIdx s t j = none := hsel
      rw [hsel']
    | some e =>
      have hsel' : E.toDispatchParams.topkIdx s t j = some e := hsel
      rw [hsel']; rfl
  · cases hsel : E.topkIdx s t j with
    | none =>
      have hsel' : E.toDispatchParams.topkIdx s t j = none := hsel
      rw [hsel']
    | some e =>
      have hsel' : E.toDispatchParams.topkIdx s t j = some e := hsel
      rw [hsel']; rfl

/-- UNSIGNED. Multi-hidden rank-local expert evaluation reading ONLY rank `d`'s S4 cells
(`recv_x[row, 0..hidden-1]`, `recv_topk_idx[row, j]`, `recv_topk_weights[row, j]`). -/
noncomputable def evalLocalExpertsExt (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ : DistState) (d : Fin E.numRanks) (row : Nat) (h : Fin E.hidden) : ℝ :=
  let x : Fin E.hidden → ℝ := fun h' => extRecvXOfState E.numRanks E.hidden σ d (row, h')
  ∑ j : Fin E.topK,
    let idx := readIntCell (σ.cell (recvTopkIdxAddr d.val row j.val))
    let w := readRealCell (σ.cell (recvTopkWeightAddr d.val row j.val))
    if _ : 0 ≤ idx then
      let ge := d.val * E.toDispatchParams.numLocalExperts + idx.toNat
      if hlt : ge < E.numExperts then w * expertFn ⟨ge, hlt⟩ x h else 0
    else 0

private theorem evalLocalExpertsExt_eq_of_cells (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ : DistState) (d : Fin E.numRanks) (row : Nat)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden)
    (hx : ∀ h' : Fin E.hidden, extRecvXOfState E.numRanks E.hidden σ d (row, h') = E.payloadH s t h')
    (hidx : ∀ j : Fin E.topK,
      σ.cell (recvTopkIdxAddr d.val row j.val) = .of .int (E.toDispatchParams.localExpertIdx s t d j))
    (hwt : ∀ j : Fin E.topK,
      σ.cell (recvTopkWeightAddr d.val row j.val) =
        MemCell.real (E.toDispatchParams.localExpertWeight s t d j)) :
    evalLocalExpertsExt E expertFn σ d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  unfold evalLocalExpertsExt rankExpertContributionExt
  have hxFun : (fun h' => extRecvXOfState E.numRanks E.hidden σ d (row, h')) =
      (fun h' => E.payloadH s t h') := funext hx
  simp only [hxFun]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hidx j, hwt j, readIntCell_of_int, readRealCell_real]
  cases hsel : E.topkIdx s t j with
  | none =>
    have hsel' : E.toDispatchParams.topkIdx s t j = none := hsel
    have h1 : E.toDispatchParams.localExpertIdx s t d j = -1 := by
      simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx, hsel']
    rw [h1]; simp
  | some e =>
    have hsel' : E.toDispatchParams.topkIdx s t j = some e := hsel
    by_cases hown : E.toDispatchParams.ownsExpert d e
    · have h1 : E.toDispatchParams.localExpertIdx s t d j =
          ((e.val - d.val * E.toDispatchParams.numLocalExperts : Nat) : Int) := by
        simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx, hsel', hown]
      have h2 : E.toDispatchParams.localExpertWeight s t d j = E.topkWeight s t j := by
        unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertWeight
        rw [hsel']; dsimp only; rw [if_pos hown]; rfl
      have hge_eq : d.val * E.toDispatchParams.numLocalExperts +
          (e.val - d.val * E.toDispatchParams.numLocalExperts) = e.val :=
        Nat.add_sub_of_le hown.1
      have hlt : d.val * E.toDispatchParams.numLocalExperts +
          (e.val - d.val * E.toDispatchParams.numLocalExperts) < E.numExperts := by
        rw [hge_eq]; exact e.isLt
      have hfin : (⟨d.val * E.toDispatchParams.numLocalExperts +
          (e.val - d.val * E.toDispatchParams.numLocalExperts), hlt⟩ : Fin E.numExperts) = e :=
        Fin.ext hge_eq
      rw [h1, h2]
      simp only [Nat.cast_nonneg, ↓reduceDIte, Int.toNat_natCast, hlt, hfin, if_pos hown]
    · have h1 : E.toDispatchParams.localExpertIdx s t d j = -1 := by
        simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx, hsel', hown]
      rw [h1]; simp [hown]

/-- UNSIGNED. On EVERY complete multi-channel K25 post-state (`ExtK25DispatchPost`),
`evalLocalExpertsExt` equals `rankExpertContributionExt` at every assigned row and every hidden
coordinate `h : Fin E.hidden`. -/
theorem evalLocalExpertsExt_eq_of_extK25 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f25 : Config ExtPC}
    (hK25 : ExtK25DispatchPost E σ₀ f25)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f25.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  obtain ⟨ch, k, hk, rfl, hTok⟩ := E.rows_eq_some_ch d row s t hRow
  refine evalLocalExpertsExt_eq_of_cells E expertFn f25.mem d _ s t h
    (fun h' => hK25.1.2 d _ s t hRow h')
    (fun j => by rw [← hTok]; exact hK25.2.2.1 ch s d k hk j)
    (fun j => by rw [← hTok]; exact hK25.2.2.2.1 ch s d k hk j)

/-- UNSIGNED. On EVERY complete multi-channel K26 post-state (`ExtK26CachedDispatchPost`),
`evalLocalExpertsExt` reads fresh `recv_x` across all `hidden` coordinates and cached
`recv_topk_idx`/`recv_topk_weights`, equalling `rankExpertContributionExt`. -/
theorem evalLocalExpertsExt_eq_of_extK26 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f26 : Config ExtPC}
    (hK26 : ExtK26CachedDispatchPost E σ₀ f26)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f26.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  obtain ⟨ch, k, hk, rfl, hTok⟩ := E.rows_eq_some_ch d row s t hRow
  refine evalLocalExpertsExt_eq_of_cells E expertFn f26.mem d _ s t h
    (fun h' => hK26.1.2 d _ s t hRow h')
    (fun j => by rw [← hTok]; exact (hK26.2.2.1 ch s d k hk j).2)
    (fun j => by rw [← hTok]; exact (hK26.2.2.2.1 ch s d k hk j).2)

/-- UNSIGNED. Construct `ParametricS4Extended.ExtendedCombineParams` aligned directly with
`ExtendedDispatchParams`'s multi-channel, multi-hidden geometry (`off c s d = E.rankOffset s d + E.chStartOffset c s d`),
routed by `R` (instantiated below with `routingOfK22State E.toDispatchParams σ_k22`). -/
def extCombineParamsOfDispatch (E : ExtendedDispatchParams)
    (R : MoERouting E.numRanks E.numTokens)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel) :
    ExtendedCombineParams where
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
  hCap := hCap
  hSentinel := hSentinel
  R := R
  off c s d := E.rankOffset s d + E.chStartOffset c s d

private theorem chRouteLen_eq_card (E : ExtendedDispatchParams) (c : Fin E.numChannels)
    (s d : Fin E.numRanks) :
    E.chRouteLen c s d =
      (Finset.univ.filter fun t : Fin E.numTokens =>
        E.tokenStart c ≤ t.val ∧ t.val < E.tokenEnd c ∧ d ∈ E.toDispatchParams.routing.dest s t).card := by
  unfold ExtendedDispatchParams.chRouteLen
  rw [← List.toFinset_card_of_nodup (E.chRouteTokens_nodup c s d)]
  congr 1
  ext t
  simp only [List.mem_toFinset, ExtendedDispatchParams.chRouteTokens, ExtendedDispatchParams.chSliceTokens,
    List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq, Finset.mem_filter, Finset.mem_univ]
  have hMemR : (d ∈ E.toDispatchParams.routing.dest s t) ↔ (E.toDispatchParams.tokenToRank s t d = Bool.true) :=
    E.toDispatchParams.mem_routing_dest s t d
  rw [← hMemR]
  exact and_assoc

private theorem pos_tokenStart_eq_chStartOffset (E : ExtendedDispatchParams)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos E.toDispatchParams.routing s d (E.tokenStart c) =
      E.chStartOffset c s d := by
  rw [pos_eq_card_filter]
  unfold ExtendedDispatchParams.chStartOffset
  have hDisj : Set.PairwiseDisjoint
      (↑(Finset.univ.filter fun c' : Fin E.numChannels => c' < c) : Set (Fin E.numChannels))
      (fun c' => Finset.univ.filter fun t : Fin E.numTokens =>
        E.tokenStart c' ≤ t.val ∧ t.val < E.tokenEnd c' ∧ d ∈ E.toDispatchParams.routing.dest s t) := by
    intro c1 _ c2 _ hne
    refine Finset.disjoint_left.mpr fun t ht1 ht2 => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht1 ht2
    exact hne ((E.token_channel_unique t c1 ht1.1 ht1.2.1).trans
      (E.token_channel_unique t c2 ht2.1 ht2.2.1).symm)
  have hUnion :
      (Finset.univ.filter fun t : Fin E.numTokens =>
        t.val < E.tokenStart c ∧ d ∈ E.toDispatchParams.routing.dest s t) =
      (Finset.univ.filter fun c' : Fin E.numChannels => c' < c).biUnion
        (fun c' => Finset.univ.filter fun t : Fin E.numTokens =>
          E.tokenStart c' ≤ t.val ∧ t.val < E.tokenEnd c' ∧ d ∈ E.toDispatchParams.routing.dest s t) := by
    ext t
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_biUnion]
    constructor
    · rintro ⟨hlt, hd⟩
      refine ⟨E.tokenChannel t, ?_, (E.token_mem_own_channel t).1, (E.token_mem_own_channel t).2, hd⟩
      have hStartOwn := (E.token_mem_own_channel t).1
      have hC : E.tokenStart (E.tokenChannel t) < E.tokenStart c := Nat.lt_of_le_of_lt hStartOwn hlt
      unfold ExtendedDispatchParams.tokenStart at hC
      have hMulLt : E.tokensPerChannel * (E.tokenChannel t).val < E.tokensPerChannel * c.val := by omega
      exact Fin.lt_def.mpr (Nat.lt_of_mul_lt_mul_left hMulLt)
    · rintro ⟨c', hc', hLo, hHi, hd⟩
      refine ⟨?_, hd⟩
      have hEnd : E.tokenEnd c' ≤ E.tokenStart c := by
        rw [E.tokenEnd_eq_min_mul_succ]
        unfold ExtendedDispatchParams.tokenStart
        have hle : c'.val + 1 ≤ c.val := hc'
        have hmul : E.tokensPerChannel * (c'.val + 1) ≤ E.tokensPerChannel * c.val :=
          Nat.mul_le_mul_left _ hle
        omega
      omega
  change (Finset.univ.filter fun t : Fin E.numTokens =>
      t.val < E.tokenStart c ∧ d ∈ E.toDispatchParams.routing.dest s t).card = _
  rw [hUnion, Finset.card_biUnion hDisj]
  refine Finset.sum_congr rfl fun c' _ => (chRouteLen_eq_card E c' s d).symm

/-- UNSIGNED. **Exact multi-channel position identity (`#2671` ↔ `#2780`):**
for every symbolic `E : ExtendedDispatchParams`, channel `c`, route `(s, d)`, and channel-local
index `k < E.chRouteLen c s d`, `ExtendedCombineParams.chPos` evaluated at `E.chRouteToken c s d k hk`
equals `k`. -/
theorem extDispatch_chPos_chRouteToken_eq (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) :
    (extCombineParamsOfDispatch E E.toDispatchParams.routing k28Cap k28Chunk numRedWarps
        hChunk hRedWarps hCap hSentinel).chPos c s d (E.chRouteToken c s d k hk).val = k := by
  have hMem : E.chRouteToken c s d k hk ∈ E.chSliceTokens c :=
    (List.mem_filter.mp (List.getElem_mem hk)).1
  have hChEq : c = E.tokenChannel (E.chRouteToken c s d k hk) :=
    (E.mem_chSliceTokens_iff c _).mp hMem
  have hHi : (E.chRouteToken c s d k hk).val < E.tokenEnd c := by
    simpa [← hChEq] using (E.token_mem_own_channel (E.chRouteToken c s d k hk)).2
  obtain ⟨hGlob, hTokEq⟩ := E.chRouteToken_eq_global c s d k hk
  have hPosGlob : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos E.toDispatchParams.routing
      s d (E.chRouteToken c s d k hk).val = E.chStartOffset c s d + k := by
    rw [← hTokEq]
    exact dispatchParams_pos_routeToken_eq E.toDispatchParams s d (E.chStartOffset c s d + k) hGlob
  change VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos E.toDispatchParams.routing s d
      (min (E.chRouteToken c s d k hk).val (E.tokenEnd c)) -
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos E.toDispatchParams.routing s d
      (E.tokenStart c) = k
  rw [Nat.min_eq_left (Nat.le_of_lt hHi), hPosGlob, pos_tokenStart_eq_chStartOffset]
  omega

/-- UNSIGNED. **Exact multi-channel count identity (`#2671` ↔ `#2780`):**
`ExtendedCombineParams.chCount c s d = E.chRouteLen c s d` on every channel `(c, s, d)`. -/
theorem extDispatch_chCount_eq_chRouteLen (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) :
    (extCombineParamsOfDispatch E E.toDispatchParams.routing k28Cap k28Chunk numRedWarps
        hChunk hRedWarps hCap hSentinel).chCount c s d = E.chRouteLen c s d := by
  change VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos E.toDispatchParams.routing s d
      (min (E.tokenEnd c) (E.tokenEnd c)) -
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos E.toDispatchParams.routing s d
      (E.tokenStart c) = E.chRouteLen c s d
  rw [Nat.min_self, pos_eq_card_filter, pos_eq_card_filter, chRouteLen_eq_card]
  have hStartLe : E.tokenStart c ≤ E.tokenEnd c := by
    unfold ExtendedDispatchParams.tokenEnd ExtendedDispatchParams.tokenStart; omega
  have hDisj : Disjoint
      (Finset.univ.filter fun t : Fin E.numTokens =>
        t.val < E.tokenStart c ∧ d ∈ E.toDispatchParams.routing.dest s t)
      (Finset.univ.filter fun t : Fin E.numTokens =>
        E.tokenStart c ≤ t.val ∧ t.val < E.tokenEnd c ∧ d ∈ E.toDispatchParams.routing.dest s t) := by
    refine Finset.disjoint_left.mpr fun t h1 h2 => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2
    omega
  have hUnion :
      (Finset.univ.filter fun t : Fin E.numTokens =>
        t.val < E.tokenEnd c ∧ d ∈ E.toDispatchParams.routing.dest s t) =
      (Finset.univ.filter fun t : Fin E.numTokens =>
        t.val < E.tokenStart c ∧ d ∈ E.toDispatchParams.routing.dest s t) ∪
      (Finset.univ.filter fun t : Fin E.numTokens =>
        E.tokenStart c ≤ t.val ∧ t.val < E.tokenEnd c ∧ d ∈ E.toDispatchParams.routing.dest s t) := by
    ext t
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union]
    constructor
    · rintro ⟨hlt, hd⟩
      by_cases h2 : t.val < E.tokenStart c
      · exact Or.inl ⟨h2, hd⟩
      · exact Or.inr ⟨by omega, hlt, hd⟩
    · rintro (⟨h1, hd⟩ | ⟨_, h2, hd⟩)
      · exact ⟨by omega, hd⟩
      · exact ⟨h2, hd⟩
  change (Finset.univ.filter fun t : Fin E.numTokens =>
      t.val < E.tokenEnd c ∧ d ∈ E.toDispatchParams.routing.dest s t).card -
    (Finset.univ.filter fun t : Fin E.numTokens =>
      t.val < E.tokenStart c ∧ d ∈ E.toDispatchParams.routing.dest s t).card = _
  rw [hUnion, Finset.card_union_of_disjoint hDisj]
  omega

/-- UNSIGNED. **Multi-channel inter-stage bridge (`Extended K25/K26 + Multi-Hidden Expert → Extended K28`):**
explicitly exposes the residual multi-channel K27 premise `afterNotify : ExtAfterNotifyS4 Ec σ_k28`
(for `numChannels > 1`, where `NotifyCombineContract.repairedK27Launch` is single-channel only),
places `evalLocalExpertsExt E expertFn σ_disp d row h` at `extXAddr E.hidden d.val row h.val`
(automatically discharging `ExtRowLayoutS4`), and carries `ExtStartS4 Ec σ_k28`. -/
structure MultiChannelExtCombineBridge (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ_disp : DistState) (Ec : ExtendedCombineParams)
    (σ_k28 : DistState) : Prop where
  afterNotify : ExtAfterNotifyS4 Ec σ_k28
  expertXEq : ∀ (d : Fin E.numRanks) (row : Nat) (h : Fin E.hidden),
    σ_k28.cell (extXAddr E.hidden d.val row h.val) =
      MemCell.real (evalLocalExpertsExt E expertFn σ_disp d row h)
  k28Start : ExtStartS4 Ec σ_k28

/-- UNSIGNED. Canonical start state for extended multi-channel K28 built from `σ_disp` and `Ec`,
proving `MultiChannelExtCombineBridge` is always inhabited for every symbolic `E`, `expertFn`,
`σ_disp`, and `Ec`. -/
noncomputable def mkMultiChannelExtCombineStartState (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ_disp : DistState) (Ec : ExtendedCombineParams)
    (_hN : Ec.n = E.numRanks) (_hT : Ec.T = E.numTokens) : DistState where
  numRanks := E.numRanks
  cell p :=
    if p.region.name = "x" then
      match p.space with
      | .global d =>
        if hd : d < E.numRanks then
          let row := p.offset / E.hidden
          let h0 := p.offset % E.hidden
          if hh : h0 < E.hidden then
            MemCell.real (evalLocalExpertsExt E expertFn σ_disp ⟨d, hd⟩ row ⟨h0, hh⟩)
          else .of .nat 0
        else .of .nat 0
      | _ => .of .nat 0
    else if p.region.name = "send_head" then
      match p.space with
      | .global s =>
        if hs : s < Ec.n then
          if _hn : 0 < Ec.n then
            let t0 := p.offset / Ec.n
            let d0 := p.offset % Ec.n
            if ht : t0 < Ec.T then
              if hd : d0 < Ec.n then
                .of .int (Ec.chSendHead (Ec.tokenChannel ⟨t0, ht⟩) ⟨s, hs⟩ ⟨t0, ht⟩ ⟨d0, hd⟩)
              else .of .nat 0
            else .of .nat 0
          else .of .nat 0
        else .of .nat 0
      | _ => .of .nat 0
    else .of .nat 0
  context := σ_disp.context

/-- UNSIGNED. `mkMultiChannelExtCombineStartState` satisfies `MultiChannelExtCombineBridge` for
every symbolic `E`, `expertFn`, `σ_disp`, and aligned `Ec`. -/
theorem mkMultiChannelExtCombineStartState_satisfies_bridge (E : ExtendedDispatchParams)
    (R : MoERouting E.numRanks E.numTokens)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp : DistState) :
    let Ec := extCombineParamsOfDispatch E R k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    MultiChannelExtCombineBridge E expertFn σ_disp Ec
      (mkMultiChannelExtCombineStartState E expertFn σ_disp Ec rfl rfl) := by
  intro Ec
  refine ⟨⟨fun c s d => by simp [mkMultiChannelExtCombineStartState, extChannelHead],
           fun c s d => by simp [mkMultiChannelExtCombineStartState, extChannelTail],
           fun c s t d hLo hHi => ?_⟩,
          fun d row h => ?_,
          ⟨fun c s d => by simp [mkMultiChannelExtCombineStartState, extSharedTail],
           fun c s d w => by simp [mkMultiChannelExtCombineStartState, extWarpHead]⟩⟩
  · have hn : 0 < Ec.n := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
    have hdiv : (t.val * Ec.n + d.val) / Ec.n = t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt d.isLt, Nat.add_zero]
    have hmod : (t.val * Ec.n + d.val) % Ec.n = d.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
    have hChEq : c = Ec.tokenChannel t := Ec.token_channel_unique t c hLo hHi
    simp only [mkMultiChannelExtCombineStartState, extSendHeadAddr, hn, s.isLt, t.isLt, d.isLt,
      hdiv, hmod, ↓reduceIte, ↓reduceDIte, hChEq, show ("send_head" = "x") = False by decide]
  · have hH : 0 < E.hidden := E.hHidden
    have hdiv : (row * E.hidden + h.val) / E.hidden = row := by
      rw [Nat.mul_comm, Nat.mul_add_div hH, Nat.div_eq_of_lt h.isLt, Nat.add_zero]
    have hmod : (row * E.hidden + h.val) % E.hidden = h.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h.isLt]
    simp only [mkMultiChannelExtCombineStartState, extXAddr, d.isLt, h.isLt, hdiv, hmod,
      ↓reduceIte, ↓reduceDIte]

private theorem extDispatch_bridge_discharges_extRowLayoutS4 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp σ_k28 : DistState)
    (hEval : ∀ (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
      (h : Fin E.hidden),
      E.toDispatchParams.rows d row = some (s, t) →
        evalLocalExpertsExt E expertFn σ_disp d row h =
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h)
    (hX : ∀ (d : Fin E.numRanks) (row : Nat) (h : Fin E.hidden),
      σ_k28.cell (extXAddr E.hidden d.val row h.val) =
        MemCell.real (evalLocalExpertsExt E expertFn σ_disp d row h)) :
    let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    ExtRowLayoutS4 Ec
      (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2)
      σ_k28 := by
  intro Ec c s d t h hLo hHi hd
  have hChEq : c = E.tokenChannel t := E.token_channel_unique t c hLo hHi
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr hChEq
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
    (E.toDispatchParams.mem_routing_dest s t d).mp hd
  have hMemCh : t ∈ E.chRouteTokens c s d :=
    List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  have hPos : Ec.chPos c s d t.val = k := by
    have hTok : E.chRouteToken c s d k hk = t := hGet
    rw [← hTok]
    exact extDispatch_chPos_chRouteToken_eq E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel c s d k hk
  obtain ⟨hGlob, hGlobTok⟩ := E.chRouteToken_eq_global c s d k hk
  have hRow : E.toDispatchParams.rows d (E.rankOffset s d + E.chStartOffset c s d + k) = some (s, t) := by
    have hAdd : E.rankOffset s d + E.chStartOffset c s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset c s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    rw [hAdd, E.toDispatchParams.rows_at s d (E.chStartOffset c s d + k) hGlob, hGlobTok]
    exact congrArg (fun x => some (s, x)) hGet
  change σ_k28.cell (extXAddr E.hidden d.val (E.rankOffset s d + E.chStartOffset c s d + Ec.chPos c s d t.val) h.val) = _
  rw [hPos, hX d _ h, hEval d _ s t h hRow]

/-- UNSIGNED (`#2600` Item 1 + Item 2 — HEADLINE MULTI-CHANNEL, MULTI-HIDDEN, CHUNKED,
MULTI-REDUCTION-WARP END-TO-END THEOREM).
Combines (with K22 composed **by value only** via routing equality, not as a state chain; see `DL-97`):
1. **K22 (`GetDispatchLayoutContract.k22Launch`)** across all ranks `s : Fin E.numRanks` (from raw
   `E.topkIdx`, under `DL85CompilerBarrier cfg` and `DL85ClearOrdering clearCfg`), producing `σ_k22`
   and `routingOfK22State E.toDispatchParams σ_k22`;
2. **Extended Multi-Channel K25 (`ParametricDispatchLink.extendedDispatchLaunch E repairedExtVariant`)**
   **simultaneously with PR `#2775`'s call-site and receiver `put_warp` pairing theorem**
   (`ParametricDispatchSiteLink.extendedDispatch_run_site_lowered`: every emitted event matches a
   reference-line-verified `K25SiteLowered` site and `RecvPutWarpHistoryPaired` holds);
3. **Rank-local multi-hidden vector expert evaluation (`evalLocalExpertsExt E expertFn f25.mem`)**;
4. **Extended Multi-Channel, Multi-Hidden, Chunked, Multi-Reduction-Warp S4 K28**
   (`ParametricS4Extended.extendedCombineS4Launch Ec`, PR `#2780`, parameterized by
   `routingOfK22State E.toDispatchParams σ_k22`).

**Composition Scope (`DL-97` — value-level, NOT a state chain):**
Unlike the single-channel state chains in §2 and §3, K22 is composed here **by value only**
(through the routing equality `routingOfK22State E.toDispatchParams σ_k22 = E.toDispatchParams.routing`):
`σ_ext25` is a free start state constrained only by the multi-channel K23 stand-in premise
`hAfterExt25 : AfterNotifyExtDispatchState E σ_ext25` (and need not come from `σ_k22`), and
`σ_k28` is a free start state constrained only by `hBridge : MultiChannelExtCombineBridge` (the
multi-channel K27 stand-in `ExtAfterNotifyS4 Ec σ_k28` plus `x` cells from `f25.mem`).

**Explicit Residual Boundaries (named directly in premises / `DL-97`):**
- `hDL85 : DL85CompilerBarrier cfg` & `hClear : DL85ClearOrdering clearCfg` (DL-85); sequential
  rank-by-rank `K22AllRanksRun` on one state; functional routing parameter rather than S4 loads;
- `hAfterExt25 : AfterNotifyExtDispatchState E σ_ext25` (free start state, multi-channel K23
  stand-in for `numChannels > 1`; discharged as a state chain at `numChannels = 1` in §2–§3);
- `hBridge.afterNotify : ExtAfterNotifyS4 Ec σ_k28` (free start state, multi-channel K27 stand-in
  for `numChannels > 1`; discharged as a state chain at `numChannels = 1` in §2–§3);
- `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap` & `hSentinel : E.numTokens ≤ k27Sentinel`;
- Narrower K28 coordinator schedule (`DC:239–265`) and DL-92 K25/K26 sender local-load / polling
  wait / hand-written model link boundaries. -/
theorem deepep_k22_extended_end_to_end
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
    (σ₀ σ_k22 : DistState)
    (runK22 : K22AllRanksRun E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg E.numRanks σ₀ σ_k22)
    (σ_ext25 : DistState) (hAfterExt25 : AfterNotifyExtDispatchState E σ_ext25)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial σ_ext25) sched25 f25)
    (comp25 : Complete f25)
    (σ_k28 : DistState)
    (hBridge : MultiChannelExtCombineBridge E expertFn f25.mem
      (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ_k28)
    {sched28 : Schedule} {f28 : Config ExtCombinePC}
    (run28 : Run (extendedCombineS4Launch
        (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch
        (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial σ_k28)
      sched28 f28)
    (comp28 : Complete f28) :
    let Ec := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    K22AllRanksPost E.toDispatchParams σ₀ σ_k22 ∧
    ExtK25DispatchPost E σ_ext25 f25 ∧
    (∃ baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat,
      (∀ x ∈ f25.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered E repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f25.history) ∧
    Safe (extendedCombineS4Launch Ec) σ_k28 ∧
    ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
    ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
    (∀ (c : Fin E.numChannels) (s d : Fin E.numRanks),
      ParametricS4.readNatCell (f28.mem.cell (extChannelTail c.val s.val d.val)) =
        E.chRouteLen c s d) ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams σ_k22).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec f28.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d
              (fun h' => E.payloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfExtS4State Ec f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams σ_k22).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  have hK22 := k22AllRanksRun_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear runK22
  have hReq : routingOfK22State E.toDispatchParams σ_k22 = E.toDispatchParams.routing := hK22.2.2.2.2
  have hK25Post : ExtK25DispatchPost E σ_ext25 f25 :=
    (extendedDispatch_implementsAll E σ_ext25 hAfterExt25).2 sched25 f25 run25 comp25
  have hSiteLink := extendedDispatch_run_site_lowered E repairedExtVariant
    repairedRingVariant_supported σ_ext25 sched25 f25 run25
  dsimp only
  rw [hReq] at hBridge run28 ⊢
  let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL : ExtRowLayoutS4 Ec back σ_k28 :=
    extDispatch_bridge_discharges_extRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel f25.mem σ_k28
      (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn σ_ext25 hK25Post d row s t hRow h)
      hBridge.expertXEq
  have hImpl := extendedCombineS4_implementsAll Ec back σ_k28 hBridge.afterNotify hRL hBridge.k28Start
  have hSafe := hImpl.1
  have hPost := hImpl.2 sched28 f28 run28 comp28
  refine ⟨hK22, hK25Post, hSiteLink, hSafe, hSafe.2.1 sched28 f28 run28, hSafe.2.2 sched28 f28 run28,
    ?_, ?_⟩
  · intro c s d
    rw [hPost.2 c s d]
    exact extDispatch_chCount_eq_chRouteLen E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel c s d
  · intro order hcov s t h
    have hEq := hPost.1 order hcov s t h
    have hSum : combineOfExtS4State Ec f28.mem s (t, h) =
        ∑ d ∈ E.toDispatchParams.routing.dest s t,
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h :=
      hEq.trans (ReduceOrder.eval_eq_sum_of_coversOn
        (fun d => rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) (hcov s t))
    exact ⟨hEq, hSum, fun hdiv =>
      hSum.trans (sum_rankExpertContributionExt_eq_topk_sum E hdiv expertFn s t (fun h' => E.payloadH s t h') h)⟩

/-- UNSIGNED (`#2600` Item 1 + Item 2). **Symbolic completeness of the multi-channel,
multi-hidden, chunked, multi-reduction-warp value-level composition** (`DL-97`: K22 composed by
value via routing equality; extended K25 and K28 start states instantiated via stand-in witnesses
rather than a multi-channel K23/K27 state chain; includes PR `#2775` site link & `put_warp`
pairing + `evalLocalExpertsExt` + Extended K28). -/
theorem deepep_k22_extended_end_to_end_completes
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
    (σ₀ : DistState) :
    ∃ (σ_k22 : DistState)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin E.numChannels → Fin E.numRanks → Fin E.numRanks → Nat)
      (sched28 : Schedule) (f28 : Config ExtCombinePC),
      let Ec := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
      let σ_ext25 := witnessExtDispatchState E σ_k22
      let σ_k28 := mkMultiChannelExtCombineStartState E expertFn f25.mem Ec rfl rfl
      K22AllRanksRun E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg E.numRanks σ₀ σ_k22 ∧
      K22AllRanksPost E.toDispatchParams σ₀ σ_k22 ∧
      Run (extendedDispatchLaunch E repairedExtVariant)
        ((extendedDispatchLaunch E repairedExtVariant).initial σ_ext25) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (extendedDispatchLaunch E repairedExtVariant) f25.history ∧
      (∀ x ∈ f25.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E.numChannels) (s d : Fin E.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered E repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E baseOff f25.history ∧
      Run (extendedCombineS4Launch Ec)
        ((extendedCombineS4Launch Ec).initial σ_k28) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
      ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams σ_k22).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  obtain ⟨σ_k22, hRunK22, hPostK22, _⟩ :=
    k22AllRanksRun_completes E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hReq : routingOfK22State E.toDispatchParams σ_k22 = E.toDispatchParams.routing := hPostK22.2.2.2.2
  let σ_ext25 := witnessExtDispatchState E σ_k22
  have hAfterExt25 := afterNotifyExtDispatch_satisfiable E σ_k22
  obtain ⟨s25, f25, r25, c25, d25⟩ := extendedDispatch_completes E σ_ext25 hAfterExt25
  have hK25Post := (extendedDispatch_implementsAll E σ_ext25 hAfterExt25).2 s25 f25 r25 c25
  obtain ⟨baseOff, hSite, hPaired⟩ := extendedDispatch_run_site_lowered E repairedExtVariant
    repairedRingVariant_supported σ_ext25 s25 f25 r25
  let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  let σ_k28 := mkMultiChannelExtCombineStartState E expertFn f25.mem Ec rfl rfl
  have hBridge := mkMultiChannelExtCombineStartState_satisfies_bridge E E.toDispatchParams.routing
    expertFn k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel f25.mem
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL : ExtRowLayoutS4 Ec back σ_k28 :=
    extDispatch_bridge_discharges_extRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel f25.mem σ_k28
      (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn σ_ext25 hK25Post d row s t hRow h)
      hBridge.expertXEq
  obtain ⟨s28, f28, r28, c28, d28⟩ :=
    extendedCombineS4_completes Ec back σ_k28 hBridge.afterNotify hRL hBridge.k28Start
  have hMain := deepep_k22_extended_end_to_end E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hCap hSentinel expertFn threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    cfg hDL85 clearCfg hClear σ₀ σ_k22 hRunK22 σ_ext25 hAfterExt25 r25 c25
    σ_k28 (by rw [hReq]; exact hBridge) (by rw [hReq]; exact r28) c28
  have hnf28 := hMain.2.2.2.2.2.1
  have hout := hMain.2.2.2.2.2.2.2
  refine ⟨σ_k22, s25, f25, baseOff, s28, f28, hRunK22, hPostK22, r25, c25, d25, hSite, hPaired, ?_⟩
  dsimp only
  rw [hReq] at hnf28 hout ⊢
  refine ⟨r28, c28, d28, hnf28, fun s t h => ?_⟩
  let ord : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s' t' => ReduceOrder.ofList (E.toDispatchParams.routing.dest s' t').toList
  have hcov : ∀ s' t', (ord s' t').CoversOn (E.toDispatchParams.routing.dest s' t') := by
    intro s' t'
    constructor
    · simp only [ord, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _
    · intro d; simp only [ord, ReduceOrder.leaves_ofList]; exact Finset.mem_toList
  obtain ⟨-, hsum, htopk⟩ := hout ord hcov s t h
  exact ⟨hsum, htopk⟩

/-- UNSIGNED (`#2600` Item 1 + Item 2 — CACHED MULTI-CHANNEL, MULTI-HIDDEN, CHUNKED,
MULTI-REDUCTION-WARP VALUE-LEVEL COMPOSITION).
Unlike the single-channel state chains in §2 and §3, K22 is composed here **by value only** (via
the routing equality `routingOfK22State = routing`, `DL-97`): `σ_ext26` is a free start state
constrained only by the multi-channel K24 stand-in `AfterNotifyExtCachedDispatchState` (not tied
to `σ_k22`), and `σ_k28` is a free start state constrained only by `MultiChannelExtCombineBridge`
(the multi-channel K27 stand-in `ExtAfterNotifyS4` plus `x` cells from `f26.mem`). Pairs K22 (by
value), Extended Cached K26 (`extendedCachedDispatchLaunch` + PR `#2775` `K26SiteLowered` with
zero K25-only top-k sites and `RecvPutWarpHistoryPaired`), `evalLocalExpertsExt`, and Extended K28
(`extendedCombineS4Launch`). -/
theorem deepep_k22_extended_cached_end_to_end
    (E : ExtendedDispatchParams)
    (newPayloadH : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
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
    (σ₀ σ_k22 : DistState)
    (runK22 : K22AllRanksRun E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg E.numRanks σ₀ σ_k22)
    (σ_ext26 : DistState)
    (hAfterExt26 : AfterNotifyExtCachedDispatchState (E.withPayloadH newPayloadH) σ_ext26)
    {sched26 : Schedule} {f26 : Config ExtPC}
    (run26 : Run (extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant)
      ((extendedCachedDispatchLaunch (E.withPayloadH newPayloadH) repairedExtVariant).initial σ_ext26)
      sched26 f26)
    (comp26 : Complete f26)
    (σ_k28 : DistState)
    (hBridge : MultiChannelExtCombineBridge (E.withPayloadH newPayloadH) expertFn f26.mem
      (extCombineParamsOfDispatch (E.withPayloadH newPayloadH)
        (routingOfK22State E.toDispatchParams σ_k22)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ_k28)
    {sched28 : Schedule} {f28 : Config ExtCombinePC}
    (run28 : Run (extendedCombineS4Launch
        (extCombineParamsOfDispatch (E.withPayloadH newPayloadH)
          (routingOfK22State E.toDispatchParams σ_k22)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel))
      ((extendedCombineS4Launch
        (extCombineParamsOfDispatch (E.withPayloadH newPayloadH)
          (routingOfK22State E.toDispatchParams σ_k22)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel)).initial σ_k28)
      sched28 f28)
    (comp28 : Complete f28) :
    let E' := E.withPayloadH newPayloadH
    let Ec := extCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams σ_k22)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    K22AllRanksPost E.toDispatchParams σ₀ σ_k22 ∧
    ExtK26CachedDispatchPost E' σ_ext26 f26 ∧
    (∃ baseOff : Fin E'.numChannels → Fin E'.numRanks → Fin E'.numRanks → Nat,
      (∀ x ∈ f26.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin E'.numChannels) (s d : Fin E'.numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K26SiteLowered E' repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired E' baseOff f26.history) ∧
    Safe (extendedCombineS4Launch Ec) σ_k28 ∧
    ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
    ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams σ_k22).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfExtS4State Ec f28.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E' expertFn s' i.1 d
              (fun h' => newPayloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfExtS4State Ec f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams σ_k22).dest s t,
            rankExpertContributionExt E' expertFn s t d (fun h' => newPayloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfExtS4State Ec f28.mem s (t, h) =
            topkExpertEvalExt E' expertFn s t (fun h' => newPayloadH s t h') h)) := by
  let E' := E.withPayloadH newPayloadH
  have hK22 := k22AllRanksRun_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear runK22
  have hReq : routingOfK22State E.toDispatchParams σ_k22 = E'.toDispatchParams.routing :=
    hK22.2.2.2.2.trans (withPayloadH_routing E newPayloadH).symm
  have hK26Post : ExtK26CachedDispatchPost E' σ_ext26 f26 :=
    (extendedCachedDispatch_implementsAll E' σ_ext26 hAfterExt26).2 sched26 f26 run26 comp26
  have hSiteLink := extendedCachedDispatch_run_site_lowered E' repairedExtVariant
    repairedRingVariant_supported σ_ext26 sched26 f26 run26
  dsimp only
  rw [hReq] at hBridge run28 ⊢
  let Ec := extCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  let back : Fin E'.numRanks → RankTensor E'.numRanks (Fin E'.numTokens × Fin E'.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn s' i.1 d (fun h' => newPayloadH s' i.1 h') i.2
  have hRL : ExtRowLayoutS4 Ec back σ_k28 :=
    extDispatch_bridge_discharges_extRowLayoutS4 E' expertFn k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel f26.mem σ_k28
      (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK26 E' expertFn σ_ext26 hK26Post d row s t hRow h)
      hBridge.expertXEq
  have hImpl := extendedCombineS4_implementsAll Ec back σ_k28 hBridge.afterNotify hRL hBridge.k28Start
  have hSafe := hImpl.1
  have hPost := hImpl.2 sched28 f28 run28 comp28
  refine ⟨hK22, hK26Post, hSiteLink, hSafe, hSafe.2.1 sched28 f28 run28, hSafe.2.2 sched28 f28 run28, ?_⟩
  intro order hcov s t h
  have hEq := hPost.1 order hcov s t h
  have hSum : combineOfExtS4State Ec f28.mem s (t, h) =
      ∑ d ∈ E'.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E' expertFn s t d (fun h' => newPayloadH s t h') h :=
    hEq.trans (ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E' expertFn s t d (fun h' => newPayloadH s t h') h) (hcov s t))
  exact ⟨hEq, hSum, fun hdiv =>
    hSum.trans (sum_rankExpertContributionExt_eq_topk_sum E' hdiv expertFn s t (fun h' => newPayloadH s t h') h)⟩

/-! ## 5. Negative Controls (K22 Barriers, Corrupted K22 Bridge, Extended K25, Extended K28) -/

/-- UNSIGNED. **K22 DL-85 negative controls:**
1. Dropping the K22 rank-reduction barrier (`droppedRankBarrierCfg`) breaks K22 `DRF` AND produces
   a complete K22 execution whose `numTokensPerRankOfK22State` differs from `P.routeLen s 0`
   (corrupting the K22 → K23 count output).
2. Dropping the K22 expert-reduction barrier (`droppedExpertBarrierCfg`) breaks K22 `DRF` AND
   produces a complete K22 execution with wrong `num_tokens_per_expert[0]`. -/
theorem neg_k22_droppedBarriers_break_drf_and_outputs (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (σ₀ : DistState)
    (hT2 : 2 ≤ threads) (hE0 : 0 < P.numExperts) (hR0 : 0 < P.numRanks)
    (hExpPos : 0 < (LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).threadExpertCount 0 1 0)
    (hRankPos : 0 < (LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).threadRankCount
      (LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).smBegin 1 0)
    (hZeroExp : ∀ bx tx col, σ₀.cell (shExpertAddr s.val bx tx col) = .of .nat 0)
    (hZeroRank : ∀ bx tx col, σ₀.cell (shRankAddr s.val bx tx col) = .of .nat 0) :
    let L := LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    ¬ DRF (k22Launch L s.val droppedRankBarrierCfg) σ₀ ∧
    (∃ sched f,
      Run (k22Launch L s.val droppedRankBarrierCfg)
        ((k22Launch L s.val droppedRankBarrierCfg).initial σ₀) sched f ∧
      Complete f ∧
      f.mem.cell (numTokensPerRankAddr s.val 0) ≠ .of .nat (P.routeLen s ⟨0, hR0⟩)) ∧
    ¬ DRF (k22Launch L s.val droppedExpertBarrierCfg) σ₀ ∧
    (∃ sched f,
      Run (k22Launch L s.val droppedExpertBarrierCfg)
        ((k22Launch L s.val droppedExpertBarrierCfg).initial σ₀) sched f ∧
      Complete f ∧
      f.mem.cell (numTokensPerExpertAddr s.val 0) ≠ .of .nat (L.specNumTokensPerExpert ⟨0, hE0⟩)) := by
  intro L
  have hT2' : 2 ≤ L.threads := hT2
  have hR0' : 1 ≤ L.numRanks := hR0
  have hE0' : 1 ≤ L.numExperts := hE0
  obtain ⟨⟨schedR, fR, runR, compR, hNeR⟩, _⟩ :=
    neg_k22_droppedRankBarrier_wrong_output L s.val σ₀ hR0' hT2' hRankPos
      (fun i _ _ => hZeroRank L.smBegin i 0)
  obtain ⟨⟨schedE, fE, runE, compE, hNeE⟩, _⟩ :=
    neg_k22_droppedExpertBarrier_wrong_output L s.val σ₀ hE0' hT2' hExpPos
      (fun i _ _ => hZeroExp 0 i 0)
  have hSpec : L.specNumTokensPerRank ⟨0, hR0'⟩ = P.routeLen s ⟨0, hR0⟩ :=
    LayoutParams.ofDispatchParams_specNumTokensPerRank_eq P s threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe ⟨0, hR0⟩
  rw [hSpec] at hNeR
  exact ⟨neg_k22_droppedRankBarrier_not_drf L s.val σ₀ hR0' hT2',
    ⟨schedR, fR, runR, compR, hNeR⟩,
    neg_k22_droppedExpertBarrier_not_drf L s.val σ₀ hE0' hT2',
    ⟨schedE, fE, runE, compE, hNeE⟩⟩

/-- UNSIGNED. **K22 → K23 → K25 load-bearing bridge negative control:**
flipping a single `is_token_in_rank[t₀, d₀]` cell on rank `s₀` in `σ_k22` (representing a corrupted
K22 output or mismatched `topk_idx`) changes `routingOfK22State P σ_bad ≠ P.routing` AND causes
EVERY complete run of repaired K23 (`repairedK23Launch ... (routingOfK22State P σ_bad)`) to FAIL
K25's `Parametric.AfterNotifyDispatchState P f23.mem` (`rank_prefix_matrix` disagrees with
`P.endOffset s₀ d₀`)! -/
theorem neg_k22_corruptedIsTokenInRank_breaks_k23_to_k25_bridge
    (P : DispatchParams) (σ_k22 : DistState)
    (hnum : σ_k22.numRanks = P.numRanks)
    (hGood : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      σ_k22.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d))
    (s₀ : Fin P.numRanks) (t₀ : Fin P.numTokens) (d₀ : Fin P.numRanks) :
    let σ_bad := σ_k22.putCell (isTokenInRankAddr s₀.val t₀.val d₀.val)
      (.of .bool (!(P.tokenToRank s₀ t₀ d₀)))
    routingOfK22State P σ_bad ≠ P.routing ∧
    (∀ sched23 f23,
      Run (repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_bad) repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens (routingOfK22State P σ_bad) repairedNotifyVariant).initial σ_bad)
        sched23 f23 →
      Complete f23 →
      ¬ VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem) := by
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
  have hNeRouting : routingOfK22State P σ_bad ≠ P.routing := by
    intro hEq
    have hMemEq : d₀ ∈ (routingOfK22State P σ_bad).dest s₀ t₀ ↔ d₀ ∈ P.routing.dest s₀ t₀ := by
      rw [hEq]
    simp only [routingOfK22State, Finset.mem_filter, Finset.mem_univ, true_and, hCellAt,
      readBoolCell_of_bool, P.mem_routing_dest] at hMemEq
    cases hb : P.tokenToRank s₀ t₀ d₀ <;> simp [hb] at hMemEq
  refine ⟨hNeRouting, fun sched23 f23 run23 comp23 hAfter => ?_⟩
  have hnumBad : σ_bad.numRanks = P.numRanks := hnum
  have hK23 := (repairedK23_implementsAll P.numRanks P.numTokens (routingOfK22State P σ_bad)
    σ_bad hnumBad).2 sched23 f23 run23 comp23
  have hRP_bad := hK23.2.2 s₀ d₀
  have hRP_good := hAfter.rankPrefix s₀ d₀
  have hCellEq := hRP_bad.symm.trans hRP_good
  have hNatEq : VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.endOffset
      (routingOfK22State P σ_bad) s₀ d₀ = P.endOffset s₀ d₀ :=
    Option.some.inj (by simpa [MemCell.readAs_of_same] using congrArg (fun c => c.readAs .nat) hCellEq)
  rw [← endOffset_dispatchParams_eq_endOffset P s₀ d₀] at hNatEq
  -- Compare `endOffset (routingOfK22State P σ_bad) s₀ d₀` vs `endOffset P.routing s₀ d₀`:
  -- they agree on every `s < s₀` and differ by 1 at `s = s₀`!
  have hCountOther : ∀ s : Fin P.numRanks, s ≠ s₀ →
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.count (routingOfK22State P σ_bad) s d₀ =
        VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.count P.routing s d₀ := by
    intro s hs
    unfold VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.count
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.pos
    congr 1; ext t
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, routingOfK22State,
      hCellOther s t d₀ (Or.inl hs), readBoolCell_of_bool, P.mem_routing_dest]
  have hSplitEnd : ∀ (R : MoERouting P.numRanks P.numTokens),
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.endOffset R s₀ d₀ =
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.prefixSum R s₀.val d₀ +
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.count R s₀ d₀ := by
    intro R
    unfold VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.endOffset
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.prefixSum
    have hSet : Finset.univ.filter (fun s' : Fin P.numRanks => s'.val ≤ s₀.val) =
        insert s₀ (Finset.univ.filter fun s' : Fin P.numRanks => s'.val < s₀.val) := by
      ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
      omega
    rw [hSet, Finset.sum_insert (by simp), Nat.add_comm]
  have hPrefixEq : VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.prefixSum
      (routingOfK22State P σ_bad) s₀.val d₀ =
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.prefixSum P.routing s₀.val d₀ := by
    unfold VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.prefixSum
    refine Finset.sum_congr rfl fun s hs => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hs
    exact hCountOther s (fun hEq => by subst hEq; omega)
  have hCountS0Eq : VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.count
      (routingOfK22State P σ_bad) s₀ d₀ =
      VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.count P.routing s₀ d₀ := by
    rw [hSplitEnd (routingOfK22State P σ_bad), hSplitEnd P.routing, hPrefixEq] at hNatEq
    omega
  -- But at `s₀`, the filtered token sets differ by exactly `t₀`!
  let S_bad := Finset.univ.filter fun t : Fin P.numTokens => t.val < P.numTokens ∧ d₀ ∈ (routingOfK22State P σ_bad).dest s₀ t
  let S_good := Finset.univ.filter fun t : Fin P.numTokens => t.val < P.numTokens ∧ d₀ ∈ P.routing.dest s₀ t
  have hCardEq : S_bad.card = S_good.card := hCountS0Eq
  by_cases hb : P.tokenToRank s₀ t₀ d₀ = Bool.true
  · have hEqInsert : S_good = insert t₀ S_bad := by
      ext t
      simp only [S_bad, S_good, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, t.isLt]
      by_cases ht : t = t₀
      · subst ht
        simp [routingOfK22State, hCellAt, hb, P.mem_routing_dest]
      · simp [routingOfK22State, hCellOther s₀ t d₀ (Or.inr (Or.inl ht)), P.mem_routing_dest, ht]
    have hNotMem : t₀ ∉ S_bad := by
      simp [S_bad, routingOfK22State, hCellAt, hb]
    rw [hEqInsert, Finset.card_insert_of_notMem hNotMem] at hCardEq
    omega
  · have hbf : P.tokenToRank s₀ t₀ d₀ = Bool.false := Bool.eq_false_iff.mpr hb
    have hEqInsert : S_bad = insert t₀ S_good := by
      ext t
      simp only [S_bad, S_good, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, t.isLt]
      by_cases ht : t = t₀
      · subst ht
        simp [routingOfK22State, hCellAt, hbf, P.mem_routing_dest]
      · simp [routingOfK22State, hCellOther s₀ t d₀ (Or.inr (Or.inl ht)), P.mem_routing_dest, ht]
    have hNotMem : t₀ ∉ S_good := by
      simp [S_good, P.mem_routing_dest, hbf]
    rw [hEqInsert, Finset.card_insert_of_notMem hNotMem] at hCardEq
    omega

/-- UNSIGNED. **Direct re-export of `ParametricDispatchLink.neg_ext_k25_droppedRoomWait_not_drf`:**
re-exposes the standalone multi-channel K25 dropped chunk-room-wait (`droppedRoomWaitExtVariant`)
`¬ DRF` control in this namespace (for any wrapping channel `E.ringCap < E.chRouteLen c₀ s₀ d₀`);
this theorem does not itself compose another stage (its name keeps `_composed` only to preserve the
existing statement identifier unchanged). -/
theorem neg_ext_k25_droppedRoomWait_not_drf_composed (E : ExtendedDispatchParams)
    (σ_ext25 : DistState) (hAfter : AfterNotifyExtDispatchState E σ_ext25)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks)
    (hWrap : E.ringCap < E.chRouteLen c₀ s₀ d₀) :
    ¬ DRF (extendedDispatchLaunch E droppedRoomWaitExtVariant) σ_ext25 :=
  neg_ext_k25_droppedRoomWait_not_drf E σ_ext25 hAfter c₀ s₀ d₀ hWrap

/-- UNSIGNED. **Extended K28 negative controls (composed after K22 → Extended K25 → Multi-Hidden Expert):**
even after complete K22 (all ranks), complete Extended K25, `evalLocalExpertsExt`, and
`MultiChannelExtCombineBridge`, on any channel `(c₀, s₀, d₀)` with ring reuse
(`k28Cap < E.chRouteLen c₀ s₀ d₀`):
1. G2(a) `headStoreRelaxed := true` breaks `DRF`,
2. G3 `ctaSharedPlain := true` breaks `DRF`,
3. Two-flag `headStoreRelaxed := true, ctaSharedPlain := true` breaks `DRF`,
4. `symmOn := false` causes a 1-step `Fault` and `¬ Safe` whenever `s₀ ≠ d₀`. -/
theorem neg_ext_k28_controls_composed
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
    (σ₀ σ_k22 : DistState)
    (runK22 : K22AllRanksRun E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg E.numRanks σ₀ σ_k22)
    (σ_ext25 : DistState) (hAfterExt25 : AfterNotifyExtDispatchState E σ_ext25)
    {sched25 : Schedule} {f25 : Config ExtPC}
    (run25 : Run (extendedDispatchLaunch E repairedExtVariant)
      ((extendedDispatchLaunch E repairedExtVariant).initial σ_ext25) sched25 f25)
    (comp25 : Complete f25)
    (σ_k28 : DistState)
    (hBridge : MultiChannelExtCombineBridge E expertFn f25.mem
      (extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel) σ_k28)
    (c₀ : Fin E.numChannels) (s₀ d₀ : Fin E.numRanks)
    (hne : s₀ ≠ d₀) (hReuse : k28Cap < E.chRouteLen c₀ s₀ d₀) :
    let Ec := extCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams σ_k22)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
    ¬ DRF (extendedCombineS4LaunchWith Ec Bool.true Bool.false Bool.true) σ_k28 ∧
    ¬ DRF (extendedCombineS4LaunchWith Ec Bool.false Bool.true Bool.true) σ_k28 ∧
    ¬ DRF (extendedCombineS4LaunchWith Ec Bool.true Bool.true Bool.true) σ_k28 ∧
    ¬ Safe (extendedCombineS4LaunchWith Ec Bool.false Bool.false Bool.false) σ_k28 := by
  have hK22 := k22AllRanksRun_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear runK22
  have hReq : routingOfK22State E.toDispatchParams σ_k22 = E.toDispatchParams.routing := hK22.2.2.2.2
  have hK25Post := (extendedDispatch_implementsAll E σ_ext25 hAfterExt25).2 sched25 f25 run25 comp25
  dsimp only
  rw [hReq] at hBridge ⊢
  let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hCap hSentinel
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL : ExtRowLayoutS4 Ec back σ_k28 :=
    extDispatch_bridge_discharges_extRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel f25.mem σ_k28
      (fun d row s t h hRow => evalLocalExpertsExt_eq_of_extK25 E expertFn σ_ext25 hK25Post d row s t hRow h)
      hBridge.expertXEq
  have hChCount : Ec.chCount c₀ s₀ d₀ = E.chRouteLen c₀ s₀ d₀ :=
    extDispatch_chCount_eq_chRouteLen E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hCap hSentinel c₀ s₀ d₀
  have hReuseEc : Ec.cap < Ec.chCount c₀ s₀ d₀ := by
    change k28Cap < Ec.chCount c₀ s₀ d₀; rw [hChCount]; exact hReuse
  have hPosEc : 0 < Ec.chCount c₀ s₀ d₀ := by
    have : 0 < k28Cap := by omega
    rw [hChCount]; omega
  exact ⟨extendedCombineS4_relaxedHead_not_drf Ec back σ_k28 hBridge.afterNotify hRL hBridge.k28Start
      c₀ s₀ d₀ hReuseEc,
    extendedCombineS4_ctaSharedPlain_not_drf Ec back σ_k28 hBridge.afterNotify hRL hBridge.k28Start
      c₀ s₀ d₀ hReuseEc,
    extendedCombineS4_twoFlag_not_drf Ec back σ_k28 hBridge.afterNotify hRL hBridge.k28Start
      c₀ s₀ d₀ hReuseEc,
    (extendedCombineS4_nonSymm_fault Ec σ_k28 c₀ s₀ d₀ hne hPosEc).2⟩

/-! ## 6. Zero-Binder Concrete Non-Vacuity Witnesses -/

private theorem sum_fin2 {n : Nat} (hn : n = 2) (f : Fin n → ℝ) :
    (∑ j : Fin n, f j) = f ⟨0, by omega⟩ + f ⟨1, by omega⟩ := by
  subst hn
  have h : (Finset.univ : Finset (Fin 2)) = {⟨0, by decide⟩, ⟨1, by decide⟩} := by
    ext ⟨i, hi⟩; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff, Fin.ext_iff]; omega
  rw [h, Finset.sum_pair (by decide)]

private theorem lt_3_6 : 3 < 6 := by decide
private theorem lt_1_3 : 1 < 3 := by decide
private theorem lt_2_3 : 2 < 3 := by decide
private theorem lt_2_4 : 2 < 4 := by decide
private theorem lt_3_4 : 3 < 4 := by decide

/-- UNSIGNED. **Zero-binder concrete witness (Full K22-Composed Single-Channel Chain):**
actually executes K22 (`K22AllRanksRun` with exact source constants `256 / 4 / 8`) on BOTH ranks
of `twoRankFixtureParams` starting from uninitialized garbage `999` `send_head` memory, proves
K22's final memory cells (`is_token_in_rank`, `num_tokens_per_rank`) match the fixture, feeds
`σ_k22` and `routingOfK22State twoRankFixtureParams σ_k22` through K23 → K25 → K25 `send_head` →
`witnessExpertNonId` → K27 → S4 K28 (`¬ DataRace`, `¬ Fault`), and proves the exact combined
outputs `57/2, 40, 43, 117/2` differ from initial state (`0`) and identity outputs (`11, 13, 21, 23`). -/
theorem deepep_k22_full_chain_concrete_witness :
    ∃ (σ_k22 : DistState)
      (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config S4PC),
      K22AllRanksRun twoRankFixtureParams 256 4 8
        (by decide) (by decide) (by decide) (by decide) (by decide) {}
        2 (mkGarbageSendHeadState 2) σ_k22 ∧
      K22AllRanksPost twoRankFixtureParams (mkGarbageSendHeadState 2) σ_k22 ∧
      numTokensPerRankOfK22State 2 σ_k22 0 0 = 1 ∧
      numTokensPerRankOfK22State 2 σ_k22 0 1 = 2 ∧
      numTokensPerRankOfK22State 2 σ_k22 1 0 = 2 ∧
      numTokensPerRankOfK22State 2 σ_k22 1 1 = 1 ∧
      Run (repairedK23Launch 2 2 (routingOfK22State twoRankFixtureParams σ_k22) repairedNotifyVariant)
        ((repairedK23Launch 2 2 (routingOfK22State twoRankFixtureParams σ_k22) repairedNotifyVariant).initial σ_k22)
        sched23 f23 ∧ Complete f23 ∧
      Run (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
        ((parametricDispatchLaunch twoRankFixtureParams repairedRingVariant).initial f23.mem)
        sched25 f25 ∧ Complete f25 ∧
      Run (k25SendHeadLaunch 2 2 (routingOfK22State twoRankFixtureParams σ_k22))
        ((k25SendHeadLaunch 2 2 (routingOfK22State twoRankFixtureParams σ_k22)).initial f25.mem)
        sched25sh f25sh ∧ Complete f25sh ∧
      Run (repairedK27Launch 2 2 repairedK27Variant)
        ((repairedK27Launch 2 2 repairedK27Variant).initial f25sh.mem)
        sched27 f27 ∧ Complete f27 ∧
      Run (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (routingOfK22State twoRankFixtureParams σ_k22)
          (fun d s => twoRankFixtureParams.startOffset s d))
        ((parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (routingOfK22State twoRankFixtureParams σ_k22)
          (fun d s => twoRankFixtureParams.startOffset s d)).initial
          (mkCombineS4StartState twoRankFixtureParams witnessExpertNonId f25sh.mem f27.mem))
        sched28 f28 ∧ Complete f28 ∧
      ¬ DataRace (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (routingOfK22State twoRankFixtureParams σ_k22)
          (fun d s => twoRankFixtureParams.startOffset s d)) f28.history ∧
      ¬ Fault (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (routingOfK22State twoRankFixtureParams σ_k22)
          (fun d s => twoRankFixtureParams.startOffset s d)) f28 ∧
      combineOfS4State 2 2 f28.mem 0 (0, ()) = (57 : ℝ) / 2 ∧
      combineOfS4State 2 2 f28.mem 0 (1, ()) = 40 ∧
      combineOfS4State 2 2 f28.mem 1 (0, ()) = 43 ∧
      combineOfS4State 2 2 f28.mem 1 (1, ()) = (117 : ℝ) / 2 ∧
      combineOfS4State 2 2 f28.mem 0 (0, ()) ≠ 0 ∧
      combineOfS4State 2 2 f28.mem 0 (0, ()) ≠ 11 := by
  have hdiv : twoRankFixtureParams.numRanks ∣ twoRankFixtureParams.numExperts := ⟨1, rfl⟩
  obtain ⟨σ_k22, s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
    hRunK22, hPostK22, r23, c23, -, r25, c25, -, r25sh, c25sh, -, r27, c27, -,
    r28, c28, d28, nf28, hout⟩ :=
    deepep_k22_end_to_end_repaired_completes twoRankFixtureParams 1 Nat.zero_lt_one
      witnessExpertNonId 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (mkGarbageSendHeadState 2) rfl
  have hEval00 : topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨0, by decide⟩ ⟨0, by decide⟩
      (twoRankFixtureParams.payload ⟨0, by decide⟩ ⟨0, by decide⟩) = (57 : ℝ) / 2 := by
    unfold topkExpertEval; rw [sum_fin2 (show twoRankFixtureParams.topK = 2 from rfl)]
    simp only [twoRankFixtureParams, witnessExpertNonId, VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
    norm_num
  have hEval01 : topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨0, by decide⟩ ⟨1, by decide⟩
      (twoRankFixtureParams.payload ⟨0, by decide⟩ ⟨1, by decide⟩) = 40 := by
    unfold topkExpertEval; rw [sum_fin2 (show twoRankFixtureParams.topK = 2 from rfl)]
    simp only [twoRankFixtureParams, witnessExpertNonId, VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
    norm_num
  have hEval10 : topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨1, by decide⟩ ⟨0, by decide⟩
      (twoRankFixtureParams.payload ⟨1, by decide⟩ ⟨0, by decide⟩) = 43 := by
    unfold topkExpertEval; rw [sum_fin2 (show twoRankFixtureParams.topK = 2 from rfl)]
    simp only [twoRankFixtureParams, witnessExpertNonId, VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
    norm_num
  have hEval11 : topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨1, by decide⟩ ⟨1, by decide⟩
      (twoRankFixtureParams.payload ⟨1, by decide⟩ ⟨1, by decide⟩) = (117 : ℝ) / 2 := by
    unfold topkExpertEval; rw [sum_fin2 (show twoRankFixtureParams.topK = 2 from rfl)]
    simp only [twoRankFixtureParams, witnessExpertNonId, VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
    norm_num
  have e00 : combineOfS4State 2 2 f28.mem 0 (0, ()) = (57 : ℝ) / 2 :=
    (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans hEval00
  have e01 : combineOfS4State 2 2 f28.mem 0 (1, ()) = 40 :=
    (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans hEval01
  have e10 : combineOfS4State 2 2 f28.mem 1 (0, ()) = 43 :=
    (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans hEval10
  have e11 : combineOfS4State 2 2 f28.mem 1 (1, ()) = (117 : ℝ) / 2 :=
    (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans hEval11
  have hRL00 : twoRankFixtureParams.routeLen ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by decide
  have hRL01 : twoRankFixtureParams.routeLen ⟨0, by decide⟩ ⟨1, by decide⟩ = 2 := by decide
  have hRL10 : twoRankFixtureParams.routeLen ⟨1, by decide⟩ ⟨0, by decide⟩ = 2 := by decide
  have hRL11 : twoRankFixtureParams.routeLen ⟨1, by decide⟩ ⟨1, by decide⟩ = 1 := by decide
  exact ⟨σ_k22, s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
    hRunK22, hPostK22,
    (hPostK22.2.1 ⟨0, by decide⟩ ⟨0, by decide⟩).2.trans hRL00,
    (hPostK22.2.1 ⟨0, by decide⟩ ⟨1, by decide⟩).2.trans hRL01,
    (hPostK22.2.1 ⟨1, by decide⟩ ⟨0, by decide⟩).2.trans hRL10,
    (hPostK22.2.1 ⟨1, by decide⟩ ⟨1, by decide⟩).2.trans hRL11,
    r23, c23, r25, c25, r25sh, c25sh, r27, c27, r28, c28, d28, nf28,
    e00, e01, e10, e11, by rw [e00]; norm_num, by rw [e00]; norm_num⟩

/-- UNSIGNED. Cross-coordinate vector expert for `hidden = 2, numExperts = 4`:
expert `e` maps `(x₀, x₁) ↦ ((e + 2) * x₀ + x₁, (e + 2) * x₁ + x₀)` (mixing both coordinates!). -/
noncomputable def witnessVecExpert2H (nExp : Nat) : Fin nExp → (Fin 2 → ℝ) → (Fin 2 → ℝ) :=
  fun e x h => ((e.val + 2 : Nat) : ℝ) * x h + x ⟨1 - h.val, by omega⟩

/-- UNSIGNED. **Zero-binder concrete witness (Multi-Channel, Multi-Hidden, Chunked,
Multi-Reduction-Warp Chain with PR `#2775` Call-Site Link & `put_warp` Pairing):**
executes K22 (all ranks) → Extended K25 (`numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`,
with `K25SiteLowered` and `RecvPutWarpHistoryPaired`) → cross-coordinate `witnessVecExpert2H 4` →
Extended K28 (`numChannels = 2, hidden = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3`, `¬ DataRace`,
`¬ Fault`) on `concreteExtWitnessParams`, verifying concrete non-zero combined outputs across
BOTH channels (token `0` in channel 0, token `3` in channel 1) and BOTH hidden coordinates
(`h = 0, 1`)! -/
theorem deepep_k22_extended_multichannel_concrete_witness :
    ∃ (σ_k22 : DistState)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin 2 → Fin 2 → Fin 2 → Nat)
      (sched28 : Schedule) (f28 : Config ExtCombinePC),
      let Ec := extCombineParamsOfDispatch concreteExtWitnessParams
        (routingOfK22State concreteExtWitnessParams.toDispatchParams σ_k22)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      K22AllRanksRun concreteExtWitnessParams.toDispatchParams 256 4 8
        (by decide) (by decide) (by decide) (by decide) (by decide) {}
        2 (mkGarbageSendHeadState 2) σ_k22 ∧
      K22AllRanksPost concreteExtWitnessParams.toDispatchParams (mkGarbageSendHeadState 2) σ_k22 ∧
      Run (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtDispatchState concreteExtWitnessParams σ_k22)) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f25.history ∧
      (∀ x ∈ f25.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin 2) (s d : Fin 2) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          K25SiteLowered concreteExtWitnessParams repairedExtVariant ch s d (baseOff ch s d) site e) ∧
      RecvPutWarpHistoryPaired concreteExtWitnessParams baseOff f25.history ∧
      Run (extendedCombineS4Launch Ec)
        ((extendedCombineS4Launch Ec).initial
          (mkMultiChannelExtCombineStartState concreteExtWitnessParams (witnessVecExpert2H 4) f25.mem Ec rfl rfl))
        sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
      ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
      -- Channel 0, rank 0, token 0 (payload = (1, 2), experts 0 & 2 with weights 1/2 each):
      -- h=0: 1/2*(2*1+2) + 1/2*(4*1+2) = 5;  h=1: 1/2*(2*2+1) + 1/2*(4*2+1) = 7
      combineOfExtS4State Ec f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨0, Nat.zero_lt_two⟩) = 5 ∧
      combineOfExtS4State Ec f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨0, Nat.zero_lt_succ 5⟩, ⟨1, Nat.one_lt_two⟩) = 7 ∧
      -- Channel 1, rank 0, token 3 (payload = (31, 32), experts 2 & 3 with weights 1/2 each):
      -- h=0: 1/2*(4*31+32) + 1/2*(5*31+32) = 343/2;  h=1: 1/2*(4*32+31) + 1/2*(5*32+31) = 175
      combineOfExtS4State Ec f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, lt_3_6⟩, ⟨0, Nat.zero_lt_two⟩) = (343 : ℝ) / 2 ∧
      combineOfExtS4State Ec f28.mem ⟨0, Nat.zero_lt_two⟩ (⟨3, lt_3_6⟩, ⟨1, Nat.one_lt_two⟩) = 175 := by
  have hdiv : concreteExtWitnessParams.numRanks ∣ concreteExtWitnessParams.numExperts := ⟨2, rfl⟩
  obtain ⟨σ_k22, s25, f25, baseOff, s28, f28,
    hRunK22, hPostK22, r25, c25, d25, hSite, hPaired, r28, c28, d28, nf28, hout⟩ :=
    deepep_k22_extended_end_to_end_completes concreteExtWitnessParams
      3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 4) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable (mkGarbageSendHeadState 2)
  have h00 : topkExpertEvalExt concreteExtWitnessParams (witnessVecExpert2H 4)
      ⟨0, by decide⟩ ⟨0, by decide⟩ (fun h' => concreteExtWitnessParams.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 5 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show concreteExtWitnessParams.topK = 2 from rfl)]
    simp only [concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h01 : topkExpertEvalExt concreteExtWitnessParams (witnessVecExpert2H 4)
      ⟨0, by decide⟩ ⟨0, by decide⟩ (fun h' => concreteExtWitnessParams.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨1, by decide⟩ = 7 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show concreteExtWitnessParams.topK = 2 from rfl)]
    simp only [concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h30 : topkExpertEvalExt concreteExtWitnessParams (witnessVecExpert2H 4)
      ⟨0, by decide⟩ ⟨3, by decide⟩ (fun h' => concreteExtWitnessParams.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨0, by decide⟩ = (343 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show concreteExtWitnessParams.topK = 2 from rfl)]
    simp only [concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have h31 : topkExpertEvalExt concreteExtWitnessParams (witnessVecExpert2H 4)
      ⟨0, by decide⟩ ⟨3, by decide⟩ (fun h' => concreteExtWitnessParams.payloadH ⟨0, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 175 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show concreteExtWitnessParams.topK = 2 from rfl)]
    simp only [concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨σ_k22, s25, f25, baseOff, s28, f28,
    hRunK22, hPostK22, r25, c25, d25, hSite, hPaired, r28, c28, d28, nf28,
    (hout ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00,
    (hout ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01,
    (hout ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h30,
    (hout ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h31⟩

/-- UNSIGNED. Concrete 3-rank (`numRanks = 3 > 2`), 2-channel, 2-hidden, chunk-2, 2-reduction-warp
parameter bundle (`numExperts = 6`, 2 local experts per rank, `numTokens = 4`, `topK = 2`). -/
noncomputable def threeRankExtWitnessParams : ExtendedDispatchParams where
  numRanks := 3
  numChannels := 2
  hChannels := by decide
  numTokens := 4
  hidden := 2
  hHidden := by decide
  numExperts := 6
  topK := 2
  ringCap := 2
  hCap := by decide
  chunk := 2
  hChunkPos := by decide
  hChunkLeCap := by decide
  topkIdx s t j :=
    match s.val, t.val, j.val with
    | 0, _, 0 => some ⟨0, by decide⟩
    | 0, _, 1 => some ⟨4, by decide⟩  -- rank 0 → rank 2 (cross-rank!)
    | 1, _, 0 => some ⟨2, by decide⟩
    | 1, _, 1 => some ⟨5, by decide⟩  -- rank 1 → rank 2
    | 2, _, 0 => some ⟨1, by decide⟩  -- rank 2 → rank 0
    | 2, _, 1 => some ⟨3, by decide⟩  -- rank 2 → rank 1
    | _, _, _ => none
  topkWeight _ _ _ := 1 / 2
  payloadH s t h := (10 * s.val + 2 * t.val + h.val + 1 : Nat)

/-- UNSIGNED. **Zero-binder concrete witness (`ranks = 3 > 2`, `channels = 2 > 1`, `hidden = 2 > 1`,
`chunk = 2 > 1`, `numRedWarps = 2 > 1`, `k28Cap = 3`):**
simultaneously exercises ALL FIVE relaxed dimensions (`ranks > 2`, `channels > 1`, `hidden > 1`,
`chunk > 1`, `reduceWarps > 1`), executing K22 on all 3 ranks → Extended K25 (+ PR `#2775`
`K25SiteLowered` & `RecvPutWarpHistoryPaired`) → `witnessVecExpert2H 6` → Extended K28 (`¬ DataRace`,
`¬ Fault`), and verifying exact non-zero combined outputs on rank 0, rank 1, and rank 2! -/
theorem deepep_k22_extended_threeRank_concrete_witness :
    ∃ (σ_k22 : DistState)
      (sched25 : Schedule) (f25 : Config ExtPC)
      (baseOff : Fin 2 → Fin 3 → Fin 3 → Nat)
      (sched28 : Schedule) (f28 : Config ExtCombinePC),
      let Ec := extCombineParamsOfDispatch threeRankExtWitnessParams
        (routingOfK22State threeRankExtWitnessParams.toDispatchParams σ_k22)
        3 2 2 (by decide) (by decide) (by decide) (by decide)
      K22AllRanksRun threeRankExtWitnessParams.toDispatchParams 256 4 8
        (by decide) (by decide) (by decide) (by decide) (by decide) {}
        3 (mkGarbageSendHeadState 3) σ_k22 ∧
      K22AllRanksPost threeRankExtWitnessParams.toDispatchParams (mkGarbageSendHeadState 3) σ_k22 ∧
      Run (extendedDispatchLaunch threeRankExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch threeRankExtWitnessParams repairedExtVariant).initial
          (witnessExtDispatchState threeRankExtWitnessParams σ_k22)) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (extendedDispatchLaunch threeRankExtWitnessParams repairedExtVariant) f25.history ∧
      RecvPutWarpHistoryPaired threeRankExtWitnessParams baseOff f25.history ∧
      Run (extendedCombineS4Launch Ec)
        ((extendedCombineS4Launch Ec).initial
          (mkMultiChannelExtCombineStartState threeRankExtWitnessParams (witnessVecExpert2H 6) f25.mem Ec rfl rfl))
        sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (extendedCombineS4Launch Ec) f28.history ∧
      ¬ Fault (extendedCombineS4Launch Ec) f28 ∧
      -- Rank 0, token 0 (payload = (1, 2), experts 0 & 4): h=0 -> 1/2*(2*1+2) + 1/2*(6*1+2) = 6
      combineOfExtS4State Ec f28.mem ⟨0, Nat.zero_lt_succ 2⟩ (⟨0, Nat.zero_lt_succ 3⟩, ⟨0, Nat.zero_lt_two⟩) = 6 ∧
      -- Rank 1, token 2 (channel 1, payload = (15, 16), experts 2 & 5):
      -- h=0 -> 1/2*(4*15+16) + 1/2*(7*15+16) = 197/2
      combineOfExtS4State Ec f28.mem ⟨1, lt_1_3⟩ (⟨2, lt_2_4⟩, ⟨0, Nat.zero_lt_two⟩) = (197 : ℝ) / 2 ∧
      -- Rank 2, token 3 (channel 1, payload = (27, 28), experts 1 & 3):
      -- h=1 -> 1/2*(3*28+27) + 1/2*(5*28+27) = 139
      combineOfExtS4State Ec f28.mem ⟨2, lt_2_3⟩ (⟨3, lt_3_4⟩, ⟨1, Nat.one_lt_two⟩) = 139 := by
  have hdiv : threeRankExtWitnessParams.numRanks ∣ threeRankExtWitnessParams.numExperts := ⟨2, rfl⟩
  obtain ⟨σ_k22, s25, f25, baseOff, s28, f28,
    hRunK22, hPostK22, r25, c25, d25, _, hPaired, r28, c28, d28, nf28, hout⟩ :=
    deepep_k22_extended_end_to_end_completes threeRankExtWitnessParams
      3 2 2 (by decide) (by decide) (by decide) (by decide)
      (witnessVecExpert2H 6) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable (mkGarbageSendHeadState 3)
  have h0 : topkExpertEvalExt threeRankExtWitnessParams (witnessVecExpert2H 6)
      ⟨0, by decide⟩ ⟨0, by decide⟩
      (fun h' => threeRankExtWitnessParams.payloadH ⟨0, by decide⟩ ⟨0, by decide⟩ h') ⟨0, by decide⟩ = 6 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show threeRankExtWitnessParams.topK = 2 from rfl)]
    simp only [threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h1 : topkExpertEvalExt threeRankExtWitnessParams (witnessVecExpert2H 6)
      ⟨1, by decide⟩ ⟨2, by decide⟩
      (fun h' => threeRankExtWitnessParams.payloadH ⟨1, by decide⟩ ⟨2, by decide⟩ h') ⟨0, by decide⟩ = (197 : ℝ) / 2 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show threeRankExtWitnessParams.topK = 2 from rfl)]
    simp only [threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have h2 : topkExpertEvalExt threeRankExtWitnessParams (witnessVecExpert2H 6)
      ⟨2, by decide⟩ ⟨3, by decide⟩
      (fun h' => threeRankExtWitnessParams.payloadH ⟨2, by decide⟩ ⟨3, by decide⟩ h') ⟨1, by decide⟩ = 139 := by
    unfold topkExpertEvalExt; rw [sum_fin2 (show threeRankExtWitnessParams.topK = 2 from rfl)]
    simp only [threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨σ_k22, s25, f25, baseOff, s28, f28,
    hRunK22, hPostK22, r25, c25, d25, hPaired, r28, c28, d28, nf28,
    (hout ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h0,
    (hout ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h1,
    (hout ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h2⟩

/-- UNSIGNED. **Zero-binder concrete witness instantiating ALL negative controls simultaneously:**
1. K22 dropped rank/expert barriers break `DRF` and output counts on `twoRankFixtureParams`
   (`threads = 2, expertsPerSM = 2, ranksPerSM = 2`),
2. Flipping a single K22 `is_token_in_rank` output cell in `σ_k22` breaks `routingOfK22State` and
   causes every complete repaired K23 run to fail K25's `AfterNotifyDispatchState`,
3. Multi-channel K25 `droppedRoomWaitExtVariant` breaks `DRF` on `concreteExtWitnessParams`
   (channel 0 wraps `3 > ringCap = 2`),
4. Extended K28 G2(a) (`headStoreRelaxed := true`), G3 (`ctaSharedPlain := true`), two-flag, and
   `symmOn := false` controls all fire on `concreteExtWitnessParams` (`k28Cap = 2, k28Chunk = 1,
   numRedWarps = 2`, channel 0 wraps `3 > k28Cap = 2`). -/
theorem deepep_k22_negative_controls_concrete_witness :
    let L := LayoutParams.ofDispatchParams twoRankFixtureParams ⟨0, by decide⟩ 2 2 2
      (by decide) (by decide) (by decide) (by decide) (by decide)
    let σ_zero : DistState :=
      { numRanks := 2, cell := fun _ => .of .nat 0
        context := fun _ => { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 } }
    ¬ DRF (k22Launch L 0 droppedRankBarrierCfg) σ_zero ∧
    ¬ DRF (k22Launch L 0 droppedExpertBarrierCfg) σ_zero ∧
    (∃ σ_k22 : DistState,
      K22AllRanksRun twoRankFixtureParams 2 2 2
        (by decide) (by decide) (by decide) (by decide) (by decide) {} 2 σ_zero σ_k22 ∧
      let σ_bad := σ_k22.putCell (isTokenInRankAddr 0 0 0)
        (.of .bool (!(twoRankFixtureParams.tokenToRank ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩)))
      routingOfK22State twoRankFixtureParams σ_bad ≠ twoRankFixtureParams.routing ∧
      (∀ sched23 f23,
        Run (repairedK23Launch 2 2 (routingOfK22State twoRankFixtureParams σ_bad) repairedNotifyVariant)
          ((repairedK23Launch 2 2 (routingOfK22State twoRankFixtureParams σ_bad) repairedNotifyVariant).initial σ_bad)
          sched23 f23 →
        Complete f23 →
        ¬ VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState twoRankFixtureParams f23.mem)) ∧
    ¬ DRF (extendedDispatchLaunch concreteExtWitnessParams droppedRoomWaitExtVariant)
        (witnessExtDispatchState concreteExtWitnessParams σ_zero) ∧
    (∃ (σ_k22 : DistState) (sched25 : Schedule) (f25 : Config ExtPC),
      let Ec := extCombineParamsOfDispatch concreteExtWitnessParams
        (routingOfK22State concreteExtWitnessParams.toDispatchParams σ_k22)
        2 1 2 (by decide) (by decide) (by decide) (by decide)
      let σ_k28 := mkMultiChannelExtCombineStartState concreteExtWitnessParams (witnessVecExpert2H 4) f25.mem Ec rfl rfl
      K22AllRanksRun concreteExtWitnessParams.toDispatchParams 256 4 8
        (by decide) (by decide) (by decide) (by decide) (by decide) {} 2 σ_zero σ_k22 ∧
      Run (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtDispatchState concreteExtWitnessParams σ_k22)) sched25 f25 ∧
      Complete f25 ∧
      ¬ DRF (extendedCombineS4LaunchWith Ec Bool.true Bool.false Bool.true) σ_k28 ∧
      ¬ DRF (extendedCombineS4LaunchWith Ec Bool.false Bool.true Bool.true) σ_k28 ∧
      ¬ DRF (extendedCombineS4LaunchWith Ec Bool.true Bool.true Bool.true) σ_k28 ∧
      ¬ Safe (extendedCombineS4LaunchWith Ec Bool.false Bool.false Bool.false) σ_k28) := by
  intro L σ_zero
  -- 1. K22 dropped rank/expert barriers
  have hK22NegR := neg_k22_droppedRankBarrier_not_drf L 0 σ_zero (by decide) (by decide)
  have hK22NegE := neg_k22_droppedExpertBarrier_not_drf L 0 σ_zero (by decide) (by decide)
  -- 2. Corrupted K22 `is_token_in_rank` breaks K23 -> K25 bridge
  obtain ⟨σ_k22_a, hRunK22_a, hPostK22_a, _⟩ :=
    k22AllRanksRun_completes twoRankFixtureParams 2 2 2
      (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable σ_zero
  have hCorrupt := neg_k22_corruptedIsTokenInRank_breaks_k23_to_k25_bridge twoRankFixtureParams σ_k22_a
    hPostK22_a.1 (fun s t d => (hPostK22_a.2.2.1 s t d).1) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
  -- 3. Multi-channel K25 dropped room wait
  have hWrap3 : 2 < concreteExtWitnessParams.chRouteLen ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ := by
    unfold ExtendedDispatchParams.chRouteLen ExtendedDispatchParams.chRouteTokens
      ExtendedDispatchParams.chSliceTokens ExtendedDispatchParams.tokenStart
      ExtendedDispatchParams.tokenEnd ExtendedDispatchParams.tokensPerChannel
      ExtendedDispatchParams.toDispatchParams
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts
      concreteExtWitnessParams
    decide
  have hK25Neg := neg_ext_k25_droppedRoomWait_not_drf_composed concreteExtWitnessParams
    (witnessExtDispatchState concreteExtWitnessParams σ_zero)
    (afterNotifyExtDispatch_satisfiable concreteExtWitnessParams σ_zero)
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ hWrap3
  -- 4. Composed extended K28 negative controls (k28Cap = 2, k28Chunk = 1, numRedWarps = 2; 2 < 3)
  obtain ⟨σ_k22_b, hRunK22_b, hPostK22_b, _⟩ :=
    k22AllRanksRun_completes concreteExtWitnessParams.toDispatchParams 256 4 8
      (by decide) (by decide) (by decide) (by decide) (by decide)
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable σ_zero
  have hAfter25_b := afterNotifyExtDispatch_satisfiable concreteExtWitnessParams σ_k22_b
  obtain ⟨s25_b, f25_b, r25_b, c25_b, _⟩ :=
    extendedDispatch_completes concreteExtWitnessParams
      (witnessExtDispatchState concreteExtWitnessParams σ_k22_b) hAfter25_b
  have hBridge_b := mkMultiChannelExtCombineStartState_satisfies_bridge concreteExtWitnessParams
    (routingOfK22State concreteExtWitnessParams.toDispatchParams σ_k22_b)
    (witnessVecExpert2H 4) 2 1 2 (by decide) (by decide) (by decide) (by decide) f25_b.mem
  have hK28Neg := neg_ext_k28_controls_composed concreteExtWitnessParams
    2 1 2 (by decide) (by decide) (by decide) (by decide)
    (witnessVecExpert2H 4) 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)
    {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
    σ_zero σ_k22_b hRunK22_b (witnessExtDispatchState concreteExtWitnessParams σ_k22_b)
    hAfter25_b r25_b c25_b _ hBridge_b
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) hWrap3
  exact ⟨hK22NegR, hK22NegE, ⟨σ_k22_a, hRunK22_a, hCorrupt⟩, hK25Neg,
    ⟨σ_k22_b, s25_b, f25_b, hRunK22_b, r25_b, c25_b, hK28Neg⟩⟩

/-! ## 7. Complete Axiom & Trust-Assumption Audits (Every Public Theorem) -/

#axiomsClean readBoolCell_of_bool
#axiomsClean k22Launch_run_numRanks
#axiomsClean k22AllRanksRun_correct
#axiomsClean k22AllRanksRun_completes
#axiomsClean deepep_k22_end_to_end_repaired
#axiomsClean deepep_k22_end_to_end_repaired_completes
#axiomsClean deepep_k22_cached_end_to_end_repaired
#axiomsClean deepep_k22_cached_end_to_end_repaired_completes
#axiomsClean mkSingleChannelExtCombineStartState_satisfies_bridge
#axiomsClean deepep_k22_singleChannel_extK28_repaired
#axiomsClean deepep_k22_singleChannel_extK28_completes
#axiomsClean sum_rankExpertContributionExt_eq_topk_sum
#axiomsClean evalLocalExpertsExt_eq_of_extK25
#axiomsClean evalLocalExpertsExt_eq_of_extK26
#axiomsClean extDispatch_chPos_chRouteToken_eq
#axiomsClean extDispatch_chCount_eq_chRouteLen
#axiomsClean mkMultiChannelExtCombineStartState_satisfies_bridge
#axiomsClean deepep_k22_extended_end_to_end
#axiomsClean deepep_k22_extended_end_to_end_completes
#axiomsClean deepep_k22_extended_cached_end_to_end
#axiomsClean neg_k22_droppedBarriers_break_drf_and_outputs
#axiomsClean neg_k22_corruptedIsTokenInRank_breaks_k23_to_k25_bridge
#axiomsClean neg_ext_k25_droppedRoomWait_not_drf_composed
#axiomsClean neg_ext_k28_controls_composed
#axiomsClean deepep_k22_full_chain_concrete_witness
#axiomsClean deepep_k22_extended_multichannel_concrete_witness
#axiomsClean deepep_k22_extended_threeRank_concrete_witness
#axiomsClean deepep_k22_negative_controls_concrete_witness

/--
info: Trust assumptions used by readBoolCell_of_bool:
  none
-/
#guard_msgs in #print_trust_assumptions readBoolCell_of_bool

/--
info: Trust assumptions used by k22Launch_run_numRanks:
  none
-/
#guard_msgs in #print_trust_assumptions k22Launch_run_numRanks

/--
info: Trust assumptions used by k22AllRanksRun_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k22AllRanksRun_correct

/--
info: Trust assumptions used by k22AllRanksRun_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k22AllRanksRun_completes

/--
info: Trust assumptions used by deepep_k22_end_to_end_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_end_to_end_repaired

/--
info: Trust assumptions used by deepep_k22_end_to_end_repaired_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_end_to_end_repaired_completes

/--
info: Trust assumptions used by deepep_k22_cached_end_to_end_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_cached_end_to_end_repaired

/--
info: Trust assumptions used by deepep_k22_cached_end_to_end_repaired_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_cached_end_to_end_repaired_completes

/--
info: Trust assumptions used by mkSingleChannelExtCombineStartState_satisfies_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions mkSingleChannelExtCombineStartState_satisfies_bridge

/--
info: Trust assumptions used by deepep_k22_singleChannel_extK28_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_singleChannel_extK28_repaired

/--
info: Trust assumptions used by deepep_k22_singleChannel_extK28_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_singleChannel_extK28_completes

/--
info: Trust assumptions used by sum_rankExpertContributionExt_eq_topk_sum:
  none
-/
#guard_msgs in #print_trust_assumptions sum_rankExpertContributionExt_eq_topk_sum

/--
info: Trust assumptions used by evalLocalExpertsExt_eq_of_extK25:
  none
-/
#guard_msgs in #print_trust_assumptions evalLocalExpertsExt_eq_of_extK25

/--
info: Trust assumptions used by evalLocalExpertsExt_eq_of_extK26:
  none
-/
#guard_msgs in #print_trust_assumptions evalLocalExpertsExt_eq_of_extK26

/--
info: Trust assumptions used by extDispatch_chPos_chRouteToken_eq:
  none
-/
#guard_msgs in #print_trust_assumptions extDispatch_chPos_chRouteToken_eq

/--
info: Trust assumptions used by extDispatch_chCount_eq_chRouteLen:
  none
-/
#guard_msgs in #print_trust_assumptions extDispatch_chCount_eq_chRouteLen

/--
info: Trust assumptions used by mkMultiChannelExtCombineStartState_satisfies_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions mkMultiChannelExtCombineStartState_satisfies_bridge

/--
info: Trust assumptions used by deepep_k22_extended_end_to_end:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_extended_end_to_end

/--
info: Trust assumptions used by deepep_k22_extended_end_to_end_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_extended_end_to_end_completes

/--
info: Trust assumptions used by deepep_k22_extended_cached_end_to_end:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_extended_cached_end_to_end

/--
info: Trust assumptions used by neg_k22_droppedBarriers_break_drf_and_outputs:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_droppedBarriers_break_drf_and_outputs

/--
info: Trust assumptions used by neg_k22_corruptedIsTokenInRank_breaks_k23_to_k25_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_corruptedIsTokenInRank_breaks_k23_to_k25_bridge

/--
info: Trust assumptions used by neg_ext_k25_droppedRoomWait_not_drf_composed:
  none
-/
#guard_msgs in #print_trust_assumptions neg_ext_k25_droppedRoomWait_not_drf_composed

/--
info: Trust assumptions used by neg_ext_k28_controls_composed:
  none
-/
#guard_msgs in #print_trust_assumptions neg_ext_k28_controls_composed

/--
info: Trust assumptions used by deepep_k22_full_chain_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_full_chain_concrete_witness

/--
info: Trust assumptions used by deepep_k22_extended_multichannel_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_extended_multichannel_concrete_witness

/--
info: Trust assumptions used by deepep_k22_extended_threeRank_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_extended_threeRank_concrete_witness

/--
info: Trust assumptions used by deepep_k22_negative_controls_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_k22_negative_controls_concrete_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
