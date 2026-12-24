# DeepEP v1 Intranode End-to-End Repaired Pipeline Composition (`#2600`)

- **Ticket:** VeriInfra-Lab/VeriTile-2 `#2600` (Owner List 72 Item 2.7 + Owner List 73 Waiting Item 30).
- **Library / Modules:** `TileScaleDeepEPV1Combine` — [EndToEnd.lean](EndToEnd.lean) (baseline single-channel K23–K28 composition, untouched), [EndToEndK22Extended.lean](EndToEndK22Extended.lean) (K22-composed single-channel state chains & value-level multi-channel composition, untouched), and [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) (additive sibling module closing `DL-97` multi-channel state-chain, concurrent multi-rank K22, and two-iteration cached-chain boundaries).
- **Status:** Kernel-checked UNSIGNED end-to-end S4 compositions of the repaired DeepEP v1 intranode dispatch and combine pipelines:
  1. [EndToEnd.lean](EndToEnd.lean): `K23 → K25 (payload + send_head) → E → K27 → K28` and cached `K25 post → K24 → K26 (payload + send_head) → E → K27 → K28` (single-channel `#2613`/`#2640`/`#2670`; K22 is a boundary in `EndToEnd.lean`).
  2. [EndToEndK22Extended.lean](EndToEndK22Extended.lean): directly composes **K22** (`GetDispatchLayoutContract.lean::k22_correct_for_dispatchParams`) sequentially across ranks into both full and cached single-channel chains and single-channel extended K28, plus a **value-level** multi-channel composition under stand-in notify premises (`DL-97`).
  3. [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean): closes the multi-channel state-chain, concurrent multi-rank K22, and full-iteration cached-chain boundaries with ONE concurrent multi-rank K22 S4 launch (`k22MultiRankLaunch`), multi-channel repaired K23/K24/K27 S4 launches (`repairedExtK23Launch`, `repairedExtK24Launch`, `repairedExtK27Launch`), and unbroken single- and two-iteration multi-channel end-to-end S4 state chains (`deepep_multichannel_state_chain_repaired`/`_completes`, `deepep_multichannel_cached_state_chain_repaired`/`_completes`) with zero free intermediate states and zero undischarged multi-channel notify premises (remaining boundaries in §4c, §7, and `DL-97`).
  Zero `sorry`, zero `native_decide`, zero `open private`, zero new `CountingEdge`s, and `#axiomsClean` + `#guard_msgs in #print_trust_assumptions: none` on every public theorem across all three modules.

## 1. End-to-End S4 Pipelines Proved

Both pipelines hold for **symbolic** `P : DispatchParams` (unrestricted `numRanks`, `numTokens`, `numExperts`, `topK`, `ringCap ≥ 1`, `topkIdx`, `topkWeight`, `payload`), **arbitrary** per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, **every** complete S4 schedule of every composed stage (under `#2670`'s narrower K28 coordinator schedule, §7.2), and **every** reduction tree `order` covering `P.routing.dest s t`:

1. **Full repaired pipeline (`deepep_end_to_end_repaired`):**
   `Repaired K23 → Repaired K25 (payload + send_head) → Local Expert E → Repaired K27 → Repaired S4 K28`
   - **Explicit premises:**
     - `P : DispatchParams`, `cap : Nat`, `hcap : 0 < cap`, `E : Fin P.numExperts → ℝ → ℝ`,
     - initial S4 state `σ₀ : DistState` with `hnum : σ₀.numRanks = P.numRanks` (no `AfterNotifyDispatchState` premise and no `InitSendHeadNeg` premise; matches `torch.empty` at `DD:841`),
     - complete S4 runs `run23`/`comp23` (`repairedK23Launch`), `run25`/`comp25` (`parametricDispatchLaunch`), `run25sh`/`comp25sh` (`k25SendHeadLaunch`), `run27`/`comp27` (`repairedK27Launch`),
     - inter-stage S4 bridge `hBridge : CombineStageS4Bridge P E f25sh.mem f27.mem σ_k28` on a K28 start state `σ_k28 : DistState` (inheriting `channel_head_idx`, `channel_tail_idx`, and `send_head` from `f27.mem` so `AfterNotifyS4` is discharged; writing each rank `d`'s `MemCell.real (evalLocalExperts P E f25sh.mem d row)` to `xAddr d row` so `RowLayoutS4` is discharged; and satisfying `StartS4 P.numRanks σ_k28` for K28's own CTA-shared zeroing at `DC:230–237`; proved inhabited by `mkCombineS4StartState_satisfies_bridge`),
     - complete S4 run `run28`/`comp28` of `#2670`'s `parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing (fun d s => P.startOffset s d)` from `σ_k28`,
     - and `P.numRanks ∣ P.numExperts` for the global top-k sum corollary (`topkExpertEval`).
   - **Proved conclusions:**
     - Repaired K23 (`repairedK23Launch`) discharges `#2613`'s `AfterNotifyDispatchState P f23.mem`.
     - Repaired K25 (`parametricDispatchLaunch`) establishes `K25DispatchPost P f23.mem f25` (including frozen `MoEDispatch`, `recv_src_idx`, `recv_topk_idx`, `recv_topk_weights`, `rank_prefix_matrix`, and channel drain) and preserves `f25.mem.numRanks = P.numRanks` (`ringLaunch_run_numRanks`).
     - K25 `send_head` (`k25SendHeadLaunch`) establishes `PostDispatchSendHeadState` while frame-preserving every non-`"send_head"` cell (`k25SendHead_preserves_evalLocalExperts`).
     - Rank-local expert evaluation `evalLocalExperts P E f25sh.mem d row` reads ONLY rank `d`'s delivered S4 cells (`recv_x`, `recv_topk_idx`, `recv_topk_weights`) and equals `rankExpertContribution P E s t d (P.payload s t)` on every assigned row (`evalLocalExperts_eq_rankExpertContribution_of_k25`).
     - Repaired K27 (`repairedK27Launch`) discharges `AfterNotifyCombineState` on `f27.mem` and `#2670`'s `AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28` (`afterNotifyCombineState_to_s4`), and the bridged expert output discharges `RowLayoutS4` (`dispatch_with_expert_satisfies_rowLayoutS4`).
     - Repaired S4 K28 (`parametricCombineS4Launch` / `parametricCombineS4_safe` / `parametricCombineS4_implementsAll`) satisfies `Safe` (`SoundLaunch`, `DRF`, `¬ Fault`), `¬ DataRace _ f28.history`, `¬ Fault _ f28`, channel tail drain, and for every covering `ReduceOrder`:
       - `combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) = moeCombine order (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) s (t, ())`,
       - `combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) = ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t)`,
       - and whenever `P.numRanks ∣ P.numExperts`, `combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) = topkExpertEval P E s t (P.payload s t)`.
   - Companion theorems: `deepep_end_to_end_repaired_general` (arbitrary per-token function `expert : Fin numRanks → Fin numTokens → Fin numRanks → ℝ → ℝ`), `deepep_end_to_end_repaired_identity` (exact recovery of signed `#70` weighting `P.routing.weight s t d * P.payload s t` when `E = fun _ v => v`), and `deepep_end_to_end_repaired_completes` (symbolic existential completeness with S4 `¬ DataRace` on every stage and `¬ Fault` on S4 K28).

2. **Cached repaired pipeline (`deepep_cached_end_to_end_repaired`):**
   `K25 post → Repaired K24 → Repaired K26 (payload + send_head) → Local Expert E → Repaired K27 → Repaired S4 K28`
   - **Explicit premises:**
     - Starts from `hK25 : K25DispatchPost P σ_k25 f25` and `hnum25 : f25.mem.numRanks = P.numRanks` — the state **immediately after K25** (NOT after a full first iteration `K25 send_head → K27 → K28`; survival of cached `recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix` across those stages is not proved here, §7.5),
     - arbitrary `newPayload : Fin P.numRanks → Fin P.numTokens → ℝ`, `cap : Nat`, `hcap : 0 < cap`, `E : Fin P.numExperts → ℝ → ℝ`,
     - complete S4 runs of repaired K24 (`repairedK24Launch`), repaired K26 (`parametricCachedDispatchLaunch`), K26 `send_head` (`k25SendHeadLaunch`), repaired K27 (`repairedK27Launch`),
     - inter-stage S4 bridge `hBridge : CombineStageS4Bridge (P.withPayload newPayload) E f26sh.mem f27.mem σ_k28` (carrying `AfterNotifyS4` from `f27.mem`, `RowLayoutS4` from `evalLocalExperts` on `f26sh.mem`, and `StartS4`),
     - complete S4 run of `#2670`'s `parametricCombineS4Launch` from `σ_k28`, and `P.numRanks ∣ P.numExperts` for `topkExpertEval`.
   - **Proved conclusions:**
     - Repaired K24 re-zeroes dirty channel control words while preserving cached `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights`, discharging `#2613`'s `AfterNotifyCachedDispatchState (P.withPayload newPayload) f24.mem`.
     - Repaired K26 transfers fresh `recv_x` (`newPayload`) and `recv_src_idx` while preserving cached `recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix`; `evalLocalExperts` consumes both the fresh `recv_x` and the cached top-k metadata (`evalLocalExperts_eq_rankExpertContribution_of_k26`).
     - K26 `send_head` + repaired K27 discharge `AfterNotifyCombineState` and `#2670`'s `AfterNotifyS4`, and repaired S4 K28 satisfies `Safe`, `¬ DataRace`, `¬ Fault`, and delivers the exact arbitrary-expert MoE output on `newPayload`.
   - Companion theorems: `deepep_cached_end_to_end_repaired_general` and `deepep_cached_end_to_end_repaired_completes`.

## 2. Generalised `#70` MoE Algebra, Per-Expert Transform & S4 Bridge

| Theorem / Definition | File | Role |
| --- | --- | --- |
| `moeCombine_of_moeDispatch_general` | [EndToEnd.lean](EndToEnd.lean) | Generalises signed `#70` [MoE.lean](../../../VeriTile/Dist/Spec/MoE.lean) `moeCombine_of_moeDispatch` to any per-token `expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ` |
| `moeCombine_token_general` | [EndToEnd.lean](EndToEnd.lean) | Per-token Finset-sum corollary when `(order s t).CoversOn (R.dest s t)` |
| `moeCombine_of_moeDispatch_general_identity` | [EndToEnd.lean](EndToEnd.lean) | Exact specialisation recovering signed `#70` (`R.weight s t d * x`) |
| `rankExpertContribution` / `rankExpertContribution_id` | [EndToEnd.lean](EndToEnd.lean) | Per-rank gated sum for arbitrary `E : Fin P.numExperts → ℝ → ℝ`, specialising to `P.routing.weight s t d * x` for `E = fun _ v => v` |
| `topkExpertEval` / `sum_rankExpertContribution_eq_topk_sum` | [EndToEnd.lean](EndToEnd.lean) | Under `P.numRanks ∣ P.numExperts`, summing `rankExpertContribution` across `d ∈ P.routing.dest s t` equals `∑ j : Fin P.topK, ...` |
| `evalLocalExperts` | [EndToEnd.lean](EndToEnd.lean) | Reads only rank `d`'s S4 `recv_x`, `recv_topk_idx`, and `recv_topk_weights` cells; proved equal to `rankExpertContribution` on K25 and K26 post-states |
| `afterNotifyCombineState_to_s4` | [EndToEnd.lean](EndToEnd.lean) | Discharges `#2670`'s `ParametricS4.AfterNotifyS4` directly from `#2640`'s `AfterNotifyCombineState` on `f27.mem` |
| `dispatchParams_pos_routeToken_eq` / `dispatch_with_expert_satisfies_rowLayoutS4` | [EndToEnd.lean](EndToEnd.lean) | Proves `#2613`'s channel positions and receive rows satisfy `#2670`'s `ParametricS4.RowLayoutS4` |
| `CombineStageS4Bridge` / `mkCombineS4StartState_satisfies_bridge` | [EndToEnd.lean](EndToEnd.lean) | Explicit K25/K26 + `E` + K27 → S4 K28 `DistState` bridge, proved inhabited for all symbolic inputs |

## 3. Discharge of `#2640` Notify Contracts & `#2670` S4 K28 Composition

All three former Part 1 draft hypotheses (`K23NotifyHypothesis`, `K24CachedNotifyHypothesis`, `K27NotifyCombineHypothesis`) are removed and discharged directly from the landed `#2640` (`#2599`) modules, and K28 is composed directly through landed `#2670`:

| Former Draft Hypothesis / Stage | Landed Contract Imported Read-Only | Discharged Interface |
| --- | --- | --- |
| `K23NotifyHypothesis` | [NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean) (`repairedK23_discharges_parametricDispatch`, `repairedK23_completes`) | `#2613` `Parametric.AfterNotifyDispatchState P f23.mem` |
| `K24CachedNotifyHypothesis` | [NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean) (`k25_then_repairedK24_discharges_parametricCachedDispatch`, `repairedK24_completes`) | `#2613` `Parametric.AfterNotifyCachedDispatchState (P.withPayload newPayload) f24.mem` |
| `K27NotifyCombineHypothesis` | [NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean) (`k25SendHead_implementsAll`, `k25SendHead_frame`) + [NotifyCombineContract.lean](NotifyCombineContract.lean) (`repairedK27_implementsAll`) | `#2670` `ParametricS4.AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28` via `afterNotifyCombineState_to_s4` |
| K28 (`combine_main`) | [ParametricS4.lean](ParametricS4.lean) (`parametricCombineS4Launch`, `parametricCombineS4_safe`, `parametricCombineS4_completes`, `parametricCombineS4_implementsAll`) | S4 `Safe` (`SoundLaunch`, `DRF`, `¬ Fault`), `Completes`, and `ImplementsAll` (routed through `#2607` `Parametric.parametricCombine_correct`) |

## 4. K22 Composition (`EndToEndK22Extended.lean`) & Repair Patch Artifact (`layout-explicit-barriers.patch`)

- **K22 baseline vs composed sibling module:** In [EndToEnd.lean](EndToEnd.lean) (untouched), K22 (`get_dispatch_layout_main`) is a stated boundary. In sibling module [EndToEndK22Extended.lean](EndToEndK22Extended.lean), K22 is composed directly into the end-to-end S4 chain via `GetDispatchLayoutContract.k22_correct_for_dispatchParams` (`#2665` / `#2680`):
  - `K22AllRanksRun` executes `k22Launch` sequentially across all ranks `s : Fin P.numRanks` directly on one evolving S4 `DistState`, starting from raw `P.topkIdx` under explicit `DL85CompilerBarrier cfg` and `DL85ClearOrdering clearCfg`, producing `σ_k22`.
  - `routingOfK22State P σ_k22` and `numTokensPerRankOfK22State P.numRanks σ_k22` read K22's final S4 memory cells (`is_token_in_rank`, `num_tokens_per_rank`) directly out of `σ_k22`. `k22AllRanksRun_correct` proves `σ_k22.numRanks = σ₀.numRanks`, exact K22 memory outputs on every rank, `numTokensPerRankOfK22State = P.routeLen`, and `routingOfK22State P σ_k22 = P.routing`.
  - `deepep_k22_end_to_end_repaired` / `deepep_k22_end_to_end_repaired_completes` and `deepep_k22_cached_end_to_end_repaired` / `deepep_k22_cached_end_to_end_repaired_completes` hand `σ_k22` directly to repaired K23 and parameterize K23, K25/K26 `send_head`, and K28 by `routingOfK22State P σ_k22` (with K28 drain equal to `numTokensPerRankOfK22State P.numRanks σ_k22 s d`).
- **Pinned upstream source:** `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`, `examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` (MIT; registered in [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md) and `DERIVED_SOURCES` in [check_docs.py](../../../scripts/check_docs.py)).
- **Patch artifact:** [layout-explicit-barriers.patch](layout-explicit-barriers.patch) — explicit unified diff inserting two `T.sync_threads()` barriers before the two cross-thread shared-memory reductions (`DL:101 → DL:107` before divergent `DL:103`, and `DL:143 → DL:151` before divergent `DL:147`), removing reliance on compiler `ThreadSync("shared")` insertion (DL-85).

| Artifact | SHA-256 |
| --- | --- |
| Original `intranode/get_dispatch_layout.py` (`9ba8a605`) | `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd` |
| [layout-explicit-barriers.patch](layout-explicit-barriers.patch) | `6c3785bf8de3a7ea21ca19f6709cf72c280113f6d992e13313f9b5bd5dca3a00` |
| Patched `intranode/get_dispatch_layout.py` (2 explicit `T.sync_threads()` calls) | `bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc` |

## 4b. Extended K28 (PR `#2780`) & Multi-Channel K25/K26 Call-Site (PR `#2775`) Integration (`EndToEndK22Extended.lean`)

[EndToEndK22Extended.lean](EndToEndK22Extended.lean) also integrates PR `#2780` ([ParametricS4Extended.lean](ParametricS4Extended.lean)) and PR `#2775` ([ParametricDispatchSiteLink.lean](../deepep_v1/ParametricDispatchSiteLink.lean)) into the end-to-end chain:

| Composition Theorem / Bridge | Scope & Parameters | Key Conclusions |
| --- | --- | --- |
| `deepep_k22_singleChannel_extK28_repaired` / `_completes` | Single-channel (`numChannels = 1`, `hidden = 1`), **arbitrary `chunk ≥ 1`, `numRedWarps ≥ 1`, `cap ≥ chunk + (numRedWarps - 1)`**, `T ≤ k27Sentinel` | Full `K22 → K23 → K25 → evalLocalExperts → K27 → extendedCombineS4Launch` with **zero undischarged notify premises** (`AfterNotifyCombineState` discharges `ExtAfterNotifyS4`) |
| `extDispatch_chPos_chRouteToken_eq` / `extDispatch_chCount_eq_chRouteLen` | Arbitrary `numChannels ≥ 1`, `hidden ≥ 1`, `ranks`, `tokens` | Exact geometric identity aligning `ExtendedDispatchParams` rows (`rankOffset s d + chStartOffset c s d + k`) with `ExtendedCombineParams.chPos` and `chCount` |
| `evalLocalExpertsExt` / `_eq_of_extK25` / `_eq_of_extK26` / `sum_rankExpertContributionExt_eq_topk_sum` | Arbitrary cross-coordinate vector expert `Fin numExperts → (Fin hidden → ℝ) → (Fin hidden → ℝ)` | Rank-local multi-hidden expert evaluation reading only rank `d`'s S4 `recv_x`, `recv_topk_idx`, and `recv_topk_weights` cells |
| `deepep_k22_extended_end_to_end` / `_completes` | Arbitrary `numRanks`, `numChannels ≥ 1`, `hidden ≥ 1`, `chunk ≥ 1`, `numRedWarps ≥ 1`, `k28Cap ≥ k28Chunk + (numRedWarps - 1)`, `T ≤ k27Sentinel` | Value-level `K22 (by value) + Extended K25 (+ PR #2775 K25SiteLowered & RecvPutWarpHistoryPaired) + evalLocalExpertsExt + Extended K28` (free `σ_ext25`/`σ_k28` under multi-channel K23/K27 stand-ins; NOT a state chain from `σ_k22`; `DL-97`) (`Safe`, `¬ DataRace`, `¬ Fault`, per-channel drain, exact multi-hidden `moeCombine` & `topkExpertEvalExt`) |
| `deepep_k22_extended_cached_end_to_end` | Arbitrary `newPayloadH` on extended multi-channel geometry | Value-level `K22 (by value) + Extended Cached K26 (+ PR #2775 K26SiteLowered with zero K25-only top-k sites & RecvPutWarpHistoryPaired) + evalLocalExpertsExt + Extended K28` (free `σ_ext26`/`σ_k28` under multi-channel K24/K27 stand-ins; NOT a state chain from `σ_k22`; `DL-97`) |

## 4c. Unbroken Multi-Channel S4 State Chains & Concurrent Multi-Rank K22 (`EndToEndMultiChannelChain.lean`)

[EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) closes the multi-channel state-chain, concurrent multi-rank K22, and two-iteration cached-chain boundaries left open in [EndToEndK22Extended.lean](EndToEndK22Extended.lean):

| Deliverable / Theorem | Scope & Parameters | Key Conclusions |
| --- | --- | --- |
| `k22MultiRankLaunch` / `k22MultiRank_correct` / `k22MultiRank_completes` / `k22MultiRank_implementsAll` | Arbitrary `P : DispatchParams`, valid K22 geometry, `DL85CompilerBarrier cfg`, `DL85ClearOrdering clearCfg` | ONE concurrent multi-rank S4 launch executing all `P.numRanks` ranks' K22 thread agents concurrently on one `DistState`; proves `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, `numTokensPerRankOfK22State = P.routeLen`, `routingOfK22State = P.routing`, and multi-rank frame preservation |
| `repairedExtK23Launch` / `repairedExtK23_discharges_extDispatch` / `repairedExtK23_barrier_matches_lower` | Arbitrary `numRanks`, `numChannels ≥ 1`, `numTokens`, `R` | Multi-channel repaired K23 clearing all `4 * numChannels * numRanks` control slots and writing `rank_prefix_matrix` under repaired `T.barrier_blocks`; discharges `AfterNotifyExtDispatchState E f23.mem` directly from `f22.mem` with zero stand-in premises |
| `repairedExtK24Launch` / `repairedExtK24_discharges_extCachedDispatch` | Arbitrary `numRanks`, `numChannels ≥ 1` | Multi-channel repaired K24 re-zeroing all `4 * numChannels * numRanks` control slots while preserving `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights`; discharges `AfterNotifyExtCachedDispatchState` directly from Iteration 1's final `f28.mem` |
| `repairedExtK27Launch` / `extK27PureScan_correct` / `repairedExtK27_discharges_extCombine` | Arbitrary `numRanks`, `numChannels ≥ 1`, `numTokens` | Multi-channel repaired K27 emitting S4 loads of K25/K26's `chSendHeadAddr` cells, executing the per-channel `DC:51–69` backward scan into `extSendHeadAddr`, zeroing all `extChannelHead`/`extChannelTail` under repaired `T.barrier_blocks`, and discharging `ExtAfterNotifyS4 ∧ ExtRowLayoutS4 ∧ ExtStartS4` while preserving `"x"`, CTA-shared memory, and cached metadata |
| `deepep_multichannel_state_chain_repaired` / `_completes` | Arbitrary `E : ExtendedDispatchParams`, `k28Chunk ≥ 1`, `numRedWarps ≥ 1`, `k28Cap ≥ k28Chunk + (numRedWarps - 1)`, `T ≤ k27Sentinel`, arbitrary vector `expertFn` | Unbroken multi-channel S4 state chain `σ₀ --[k22MultiRankLaunch]--> f22.mem --[repairedExtK23Launch]--> f23.mem --[extendedDispatchLaunch (+ K25SiteLowered & RecvPutWarpHistoryPaired)]--> f25.mem --[applyLocalExpertsExt]--> σ_exp --[repairedExtK27Launch]--> f27.mem --[extendedCombineS4Launch]--> f28.mem` with zero free intermediate states and zero stand-in notify premises |
| `deepep_multichannel_cached_state_chain_repaired` / `_completes` & `extendedCombineS4_preserves_numRanks_and_frame` | Full two-iteration chain with arbitrary `newPayloadH` and `expertFn1`/`expertFn2` | Proves cached `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights` survive across `applyLocalExpertsExt`, `repairedExtK27Launch`, and `extendedCombineS4Launch`, chaining Iteration 2 (`repairedExtK24Launch → extendedCachedDispatchLaunch (+ K26SiteLowered & RecvPutWarpHistoryPaired) → applyLocalExpertsExt → repairedExtK27Launch → resetK28SharedMem → extendedCombineS4Launch`) directly from Iteration 1's `f28.mem` |

## 5. Single-Change Negative Controls (K23, K24, K25, K26, K27, K28)

| Stage | Theorem in [EndToEnd.lean](EndToEnd.lean) | Single Change / Failure Proved |
| --- | --- | --- |
| K23 | `neg_e2e_k23_droppedBarrierExitAcquire_not_drf` | Dropping `DD:70` barrier-exit acquire to `.plain` breaks cross-rank `DRF` (`¬ DRF`) for every `2 ≤ P.numRanks` |
| K24 | `neg_e2e_k24_droppedBarrierExitAcquire_no_hb_and_not_drf` | Dropping `DD:208` barrier-exit acquire loses cross-rank `HB` and breaks `DRF` on `k24PeerProbeLaunch` |
| K25 | `neg_e2e_k25_droppedHeadRelease_not_drf` | Dropping `DD:511` `channel_head_idx` store from `release` to `relaxed` breaks `DRF` on any ring-wrapping cross-rank route even after repaired K23 |
| K26 | `neg_e2e_k26_droppedHeadRelease_not_drf` | Dropping `DD:740` `channel_head_idx` store from `release` to `relaxed` breaks `DRF` on any ring-wrapping cross-rank route even after K25 → repaired K24 |
| K27 | `neg_e2e_k27_controls` | Dropping `DC:39` barrier-exit acquire loses cross-rank `HB` and breaks `DRF` on `k27PeerProbeLaunch`; omitting K25/K26 `send_head` writes fails `AfterNotifyCombine` on every routed token |
| K28 | `neg_e2e_k28_droppedHeadRelease_not_drf` | Even after complete K23 → K25 → `send_head` → K27 → `CombineStageS4Bridge`, toggling `DC:265` `channel_head_idx` store from `release` to `relaxed` (`headStoreRelaxed := true` in `parametricCombineS4LaunchWith`) breaks S4 `DRF` (`¬ DRF`) on any ring-reusing channel (`cap < count P.routing s₀ d₀`) |
| K28 | `neg_e2e_k28_nonSymm_fault` | Toggling `symmOn := false` in `parametricCombineS4LaunchWith` causes a 1-step S4 `Fault` (`¬ Safe`) on any cross-rank routed channel |
| K22 | `neg_k22_droppedBarriers_break_drf_and_outputs` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | Dropping K22's rank barrier (`droppedRankBarrierCfg`) breaks K22 `DRF` and produces a complete run whose `num_tokens_per_rank[0]` disagrees with `P.routeLen s 0`; dropping the expert barrier (`droppedExpertBarrierCfg`) breaks `DRF` and corrupts `num_tokens_per_expert[0]` |
| K22 → K23 → K25 | `neg_k22_corruptedIsTokenInRank_breaks_k23_to_k25_bridge` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | Flipping a single K22 `is_token_in_rank[t₀, d₀]` cell in `σ_k22` breaks `routingOfK22State P σ_bad ≠ P.routing` and causes EVERY complete run of repaired K23 (`repairedK23Launch ... (routingOfK22State P σ_bad)`) to fail K25's `AfterNotifyDispatchState P f23.mem` |
| Ext K25 | `neg_ext_k25_droppedRoomWait_not_drf_composed` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | Direct re-export of `ParametricDispatchLink.neg_ext_k25_droppedRoomWait_not_drf` (does not itself compose another stage): dropping the multi-channel chunk room wait (`droppedRoomWaitExtVariant`) breaks `DRF` on any wrapping channel (`E.ringCap < E.chRouteLen c₀ s₀ d₀`) |
| Ext K28 | `neg_ext_k28_controls_composed` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | Even after `K22 (by value) + Extended K25 + evalLocalExpertsExt + MultiChannelExtCombineBridge`, toggling G2(a) (`headStoreRelaxed := true`), G3 (`ctaSharedPlain := true`), or both breaks `DRF` on any ring-reusing channel, and `symmOn := false` causes a 1-step `Fault` (`¬ Safe`) |
| Concurrent K22 | `neg_k22MultiRank_droppedRankBarrier_not_drf` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | Dropping the rank-reduction CTA barrier (`droppedRankBarrierCfg`) breaks `DRF` (`¬ DRF`) on concurrent `k22MultiRankLaunch` |
| Multi-Ch K23 | `neg_extK23_droppedExitAcquire_not_drf` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | Dropping `DD:70` barrier exit to `.plain` (`unrepairedBarrierVariant`) breaks `DRF` (`¬ DRF`) on `repairedExtK23Launch` directly on the real post-barrier `readPrefix` read |
| Multi-Ch K24 | `neg_extK24_droppedExitAcquire_not_drf` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | Dropping `DD:208` barrier exit to `.plain` breaks `DRF` (`¬ DRF`) on `extK24PeerProbeLaunch` |
| Multi-Ch K27 | `neg_extK27_droppedExitAcquire_not_drf` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | Dropping `DC:39` barrier exit to `.plain` (`unrepairedK27BarrierVariant`) breaks `DRF` (`¬ DRF`) on `extK27PeerProbeLaunch` |
| Concurrent K22 → Multi-Ch K23 | `neg_k22MultiRank_corruptedIsTokenInRank_breaks_extK23_bridge` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | Flipping a single K22 `is_token_in_rank` cell after concurrent `k22MultiRankLaunch` breaks `routingOfK22State` and causes every complete `repairedExtK23Launch` run to fail `AfterNotifyExtDispatchState` |

## 6. Zero-Binder Concrete Non-Vacuity Witnesses

Baseline witnesses in [EndToEnd.lean](EndToEnd.lean) instantiate K23–K28 on `twoRankFixtureParams` (`numRanks = 2`, `numTokens = 2`, `numExperts = 2`, `topK = 2`, `ringCap = 1`, `cap = 1`), starting from uninitialized garbage (`999`) in `send_head` (`mkGarbageSendHeadState 2`); sibling witnesses in [EndToEndK22Extended.lean](EndToEndK22Extended.lean) additionally execute K22 across all ranks and instantiate the extended multi-channel, multi-hidden, chunked, multi-reduction-warp, and 3-rank pipelines:

| Witness Theorem | Geometry & Expert Function | Exact End-to-End S4 Outputs & Checks |
| --- | --- | --- |
| `deepep_end_to_end_repaired_concrete_witness` ([EndToEnd.lean](EndToEnd.lean)) | `twoRankFixtureParams`; `witnessExpertId` & `witnessExpertNonId` | Identity: `11, 13, 21, 23`; Non-identity: `57/2, 40, 43, 117/2` (all proved `≠` identity) |
| `deepep_cached_end_to_end_repaired_concrete_witness` ([EndToEnd.lean](EndToEnd.lean)) | `twoRankFixtureParams`, `payload + 100`; `witnessExpertNonId` | `557/2, 340, 243, 617/2` with preserved cached top-k metadata |
| `deepep_k22_full_chain_concrete_witness` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | `twoRankFixtureParams` (`256/4/8` K22 constants); `witnessExpertNonId` | Executes `K22 (ranks 0, 1) → K23 → K25 → E → K27 → K28` from `mkGarbageSendHeadState 2`; K22 `num_tokens_per_rank = [[1, 2], [2, 1]]`; final outputs `57/2, 40, 43, 117/2` (proved `≠ 0` and `≠ 11`) |
| `deepep_k22_extended_multichannel_concrete_witness` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | `concreteExtWitnessParams`: `ranks = 2, channels = 2, hidden = 2, chunk = 2, ringCap = 2, numRedWarps = 2, k28Cap = 3`; cross-coordinate `witnessVecExpert2H 4` | Executes `K22 → Extended K25 (+ K25SiteLowered & RecvPutWarpHistoryPaired) → evalLocalExpertsExt → Extended K28` (`¬ DataRace`, `¬ Fault`); channel 0 token 0: `(5, 7)`; channel 1 token 3: `(343/2, 175)` |
| `deepep_k22_extended_threeRank_concrete_witness` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | `threeRankExtWitnessParams`: **`ranks = 3 > 2`, `channels = 2`, `hidden = 2`, `chunk = 2`, `numRedWarps = 2`, `k28Cap = 3`**; `witnessVecExpert2H 6` | Executes all 5 relaxed dimensions (`K22` on ranks 0, 1, 2 → `Extended K25` + `RecvPutWarpHistoryPaired` → `Extended K28`); rank 0 tok 0 `h=0`: `6`; rank 1 tok 2 `h=0`: `197/2`; rank 2 tok 3 `h=1`: `139` |
| `deepep_k22_negative_controls_concrete_witness` ([EndToEndK22Extended.lean](EndToEndK22Extended.lean)) | `twoRankFixtureParams` & `concreteExtWitnessParams` | Simultaneously instantiates K22 dropped rank/expert barrier `¬ DRF`, corrupted K22 `is_token_in_rank` failing K23→K25 `AfterNotifyDispatchState`, multi-channel K25 dropped room wait `¬ DRF`, and composed extended K28 G2(a)/G3/two-flag `¬ DRF` + `symmOn := false` `¬ Safe` |
| `deepep_multichannel_state_chain_concrete_witness` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | `concreteExtWitnessParams` (`ranks = 2, channels = 2, hidden = 2, k25Chunk = 2, ringCap = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3`), `witnessVecExpert2H 4`, `witnessCachedPayload2H` (`+10`) | Executes the FULL unbroken TWO-ITERATION multi-channel S4 state chain from `mkGarbageSendHeadState 2`: Iteration 1 outputs ch 0 tok 0 `(5, 7)`, ch 1 tok 3 `(343/2, 175)`; Iteration 2 (directly from `f28.mem`, with `RecvPutWarpHistoryPaired` on K26!) outputs ch 0 tok 0 `(45, 47)`, ch 1 tok 3 `(453/2, 230)` |
| `deepep_multichannel_threeRank_state_chain_concrete_witness` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | `threeRankExtWitnessParams` (`ranks = 3, channels = 2, hidden = 2, k25Chunk = 2, ringCap = 2, k28Chunk = 2, numRedWarps = 2, k28Cap = 3`), `witnessVecExpert2H 6` | Executes the unbroken 3-rank concurrent-K22 → ExtK23 → ExtK25 (+ `RecvPutWarpHistoryPaired`) → `applyLocalExpertsExt` → ExtK27 → ExtK28 state chain from `mkGarbageSendHeadState 3`: rank 0 tok 0 `h=0`: `6`; rank 1 tok 2 `h=0`: `197/2`; rank 2 tok 3 `h=1`: `139` |
| `deepep_multichannel_negative_controls_concrete_witness` ([EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean)) | `twoRankFixtureParams` & `concreteExtWitnessParams` | Simultaneously instantiates concurrent-K22 dropped rank barrier `¬ DRF`, unrepaired multi-channel K23/K24/K27 barrier `¬ DRF`, and corrupted K22 `is_token_in_rank` failing `AfterNotifyExtDispatchState` |

## 7. Explicit Premises & Honest Residual Scope Boundaries

1. **Unsigned status:** Every theorem in [EndToEnd.lean](EndToEnd.lean), [EndToEndK22Extended.lean](EndToEndK22Extended.lean), and [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) is UNSIGNED and does not alter any signed result in [TargetLedger.md](../../../documents/TargetLedger.md) or any frozen table.
2. **K22 DL-85 premises & functional vs memory-load routing read (`GetDispatchLayoutContract.lean`):**
   - `DL85CompilerBarrier cfg` (`DL:103`, `DL:147`) is an active Lean premise asserting that TileLang/TileScale lowering inserts CTA-scope `ThreadSync("shared")` before both cross-thread reductions (or that the explicit `T.sync_threads()` barriers from [layout-explicit-barriers.patch](layout-explicit-barriers.patch) are present).
   - `DL85ClearOrdering clearCfg` (`DL:89`, `DL:120`) is carried explicitly alongside `DL85CompilerBarrier cfg` as a source-to-model record for idealization (a) (own-row `T.clear` or post-clear CTA barrier); `k22Launch` / `k22MultiRankLaunch` do not take `clearCfg` and the Lean proofs do not use `clearCfg` (callers may discharge it with `{}` and `dl85ClearOrdering_satisfiable`).
   - **Concurrent vs sequential multi-rank K22 (`DL-97`):** [EndToEndK22Extended.lean](EndToEndK22Extended.lean) uses sequential per-rank `K22AllRanksRun` (kept untouched); [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) closes this gap with `k22MultiRankLaunch`, executing all `P.numRanks` ranks' K22 thread agents concurrently in one S4 `Launch K22PC`.
   - **Functional routing parameter instead of S4 loads (`DL-97`):** In both [EndToEndK22Extended.lean](EndToEndK22Extended.lean) and [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean), `routingOfK22State` reads K22's `is_token_in_rank` cells out of `f22.mem` as a Lean value and supplies that routing functionally to K23 (`repairedK23Launch` / `repairedExtK23Launch`) and K28 (`parametricCombineS4Launch` / `extendedCombineS4Launch`), while K25/K26 take `P` / `E` functionally. None of K23 (`notify_dispatch`, which reads these cells in the source), K25/K26, or K28 emits S4 load events reading `is_token_in_rank` or `num_tokens_per_rank` (`repairedExtK27Launch` in [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) DOES emit S4 loads of K25/K26's `send_head` cells).
3. **Narrower K28 coordinator schedule (`DC:239–265`) & retirement substitution (`ParametricS4.lean:69–78`, `ParametricS4Extended.lean:50–76`):**
   Both `parametricCombineS4Launch` and `extendedCombineS4Launch` cover a narrower set of coordinator schedules than `DC:239–265`: `extCoordNext` waits per chunk for `channel_tail_idx ≥ chChunkEnd`, then waits until every reduction warp reaches the fixed lagging target `chChunkEnd - (numRedWarps - 1)` before publishing that target, and publishes no final head; `retireWH` stores `chCount` into `warp_channel_head_idx` in place of the source's `warp_retired` flag (`DC:230–232`, `DC:350`). Positive K28 theorems prove the repaired G2(a) + G3 (`#636`) variant (not pinned `combine.py` as written) and omit auxiliary `src_idx` and `topk_weights` combine transfers (`DC:198–210`, `DC:327–339`).
4. **Extended K28 side conditions (`hCap`, `hSentinel`):**
   `extendedCombineS4Launch` requires `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap` (sufficient for liveness under this coordinator) and `hSentinel : T ≤ k27Sentinel` (`2^25`), neither of which is a host assert in `combine.py`.
5. **Multi-channel state chains vs earlier value-only module (`DL-97`):**
   In [EndToEndK22Extended.lean](EndToEndK22Extended.lean) §4 (kept untouched), multi-channel composition is value-only with stand-in notify premises. [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) closes this gap with multi-channel repaired K23, K24, and K27 S4 launches and unbroken single- and two-iteration multi-channel S4 state chains (`deepep_multichannel_state_chain_repaired*`, `deepep_multichannel_cached_state_chain_repaired*`) with zero free intermediate states and zero stand-in notify premises.
6. **DL-92 K25/K26 call-site & receiver-slot boundaries (`ParametricDispatchSiteLink.lean:75–96`) & generated-launch simulation (`#2597`/`#2804`/`#1557`):**
   `extendedDispatch_run_site_lowered` and `extendedCachedDispatch_run_site_lowered` verify every emitted S4 event against `References.{Dispatch,CachedDispatch}.text` and pair every receiver `rPutWarpLdX`/`rPutWarpStX` via `RecvPutWarpHistoryPaired`, while retaining the DL-92 boundaries and hand-written S4 launches (generated-launch simulation awaits `#2597`/`#2804`/`#1557`).
7. **Pure expert stage, CTA-shared reset, & arithmetic:**
   [EndToEndMultiChannelChain.lean](EndToEndMultiChannelChain.lean) closes the cached-pipeline start-state boundary by chaining Iteration 2 directly from Iteration 1's post-K28 state `f28.mem` (`extendedCombineS4_preserves_numRanks_and_frame`), using pure `applyLocalExpertsExt` to write rank-local expert outputs to global `"x"` and pure `resetK28SharedMem` between Iteration 1's K28 and Iteration 2's K28 to model fresh K28 CTA-shared scratchpad allocation (`DC:230–237`). Expert evaluation (`evalLocalExperts` / `evalLocalExpertsExt` / `applyLocalExpertsExt`) is a pure rank-local function over S4 memory rather than an S4 kernel launch. Payloads and expert outputs are exact reals (`ℝ`); floating-point rounding is outside scope. Unrepaired K22–K28 result values and limit states remain unchanged in [TargetLedger.md](../../../documents/TargetLedger.md); all end-to-end composition boundaries are recorded in [LimitsRegister.md](../../../documents/LimitsRegister.md) (`DL-97`, alongside `DL-85` and `DL-92`).

## 8. Replay Commands

```bash
LEAN_NUM_THREADS=12 lake build bench.tilelang.deepep_v1_combine.EndToEnd bench.tilelang.deepep_v1_combine.EndToEndK22Extended bench.tilelang.deepep_v1_combine.EndToEndMultiChannelChain TileScaleDeepEPV1Combine
python3 -B scripts/check_test_sorry.py --compiled bench.tilelang.deepep_v1_combine.EndToEnd
python3 -B scripts/check_test_sorry.py --compiled bench.tilelang.deepep_v1_combine.EndToEndK22Extended
python3 -B scripts/check_test_sorry.py --compiled bench.tilelang.deepep_v1_combine.EndToEndMultiChannelChain
python3 -B bench/tilelang/deepep_v1_combine/check_sources.py --self-test
python3 -B bench/tilelang/deepep_v1/check_sources.py --self-test
python3 -B scripts/check_sys_transfer_launches.py
PYTHONPATH=scripts python3 -B -m unittest test_check_sys_transfer_launches -v
python3 -B scripts/check_tilescale_pins.py
PYTHONPATH=scripts python3 -B -m unittest test_check_tilescale_pins -v
python3 -B scripts/check_docs.py
PYTHONPATH=scripts python3 -B -m unittest test_check_docs -v
python3 -B scripts/check_frontend_coverage.py
PYTHONPATH=scripts python3 -B -m unittest test_check_frontend_coverage -v
python3 -B scripts/check_counting_edges.py
python3 -B scripts/check_forbidden_references.py
python3 -B scripts/check_frozen_base.py --main fork/main
python3 -B scripts/check_frozen_impact.py --base fork/main
python3 -B scripts/check_test_sorry.py --sources
```
