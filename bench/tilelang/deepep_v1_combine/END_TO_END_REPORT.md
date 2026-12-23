# DeepEP v1 Intranode End-to-End Repaired Pipeline Composition (`#2600`)

- **Ticket:** VeriInfra-Lab/VeriTile-2 `#2600` (Owner List 72 Item 2.7 + Owner List 73 Waiting Item 30).
- **Library / Module:** `TileScaleDeepEPV1Combine` — [EndToEnd.lean](EndToEnd.lean).
- **Status:** Kernel-checked end-to-end S4 composition of the repaired DeepEP v1 intranode dispatch and combine pipelines (`K23 → K25 (payload + send_head) → E → K27 → K28` and cached `K25 post → K24 → K26 (payload + send_head) → E → K27 → K28`), with all three former Part 1 notify placeholder hypotheses discharged by landed `#2640` (`#2599`) and K28 composed through landed `#2670`'s parametric N-agent S4 launch (`ParametricS4.lean`). Zero `sorry`, zero `native_decide`, zero `open private`, zero new `CountingEdge`s, and `#print_trust_assumptions: none` on every public theorem. K22 (`get_dispatch_layout_main`) is NOT composed here and is stated as an explicit boundary (§4, §7).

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

## 4. K22 Boundary & Repair Patch Artifact (`layout-explicit-barriers.patch`)

- **K22 boundary:** K22 (`get_dispatch_layout_main`) is **not** composed into the end-to-end theorems in [EndToEnd.lean](EndToEnd.lean). K23 and K25 read `P.routing` directly rather than K22's `is_token_in_rank`/`num_tokens_per_rank` outputs, and neither concrete witness runs a K22 stage. The full K22 S4/functional proof (`k22_correct_for_dispatchParams`, which explicitly models both DL-85 and the block-wide `T.clear` ordering premise `DL85ClearOrdering` at `DL:89`, `DL:120`) lives separately in `#2680` (`#2665`).
- **Pinned upstream source:** `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`, `examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` (MIT; registered in [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md) and `DERIVED_SOURCES` in [check_docs.py](../../../scripts/check_docs.py)).
- **Patch artifact:** [layout-explicit-barriers.patch](layout-explicit-barriers.patch) — explicit unified diff inserting two `T.sync_threads()` barriers before the two cross-thread shared-memory reductions (`DL:101 → DL:107` before divergent `DL:103`, and `DL:143 → DL:151` before divergent `DL:147`), removing reliance on compiler `ThreadSync("shared")` insertion (DL-85).

| Artifact | SHA-256 |
| --- | --- |
| Original `intranode/get_dispatch_layout.py` (`9ba8a605`) | `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd` |
| [layout-explicit-barriers.patch](layout-explicit-barriers.patch) | `6c3785bf8de3a7ea21ca19f6709cf72c280113f6d992e13313f9b5bd5dca3a00` |
| Patched `intranode/get_dispatch_layout.py` (2 explicit `T.sync_threads()` calls) | `bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc` |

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

## 6. Zero-Binder Concrete Non-Vacuity Witnesses

Both zero-binder witnesses instantiate the complete S4 pipelines (including `#2670`'s `parametricCombineS4Launch` with `¬ DataRace` and `¬ Fault`) on `twoRankFixtureParams` (`numRanks = 2`, `numTokens = 2`, `numExperts = 2`, `topK = 2`, `ringCap = 1`, `cap = 1`), starting from uninitialized garbage (`999`) in `send_head` (`mkGarbageSendHeadState 2`):

| Witness Theorem | Expert Function `E` | Input Payloads `(0,0), (0,1), (1,0), (1,1)` | Exact End-to-End S4 K28 Outputs `combineOfS4State 2 2 f28.mem s (t, ())` |
| --- | --- | --- | --- |
| `deepep_end_to_end_repaired_concrete_witness` (part 1) | `witnessExpertId`: `v ↦ v` | `11, 13, 21, 23` | `11, 13, 21, 23` |
| `deepep_end_to_end_repaired_concrete_witness` (part 2) | `witnessExpertNonId`: `e ↦ (e + 2) * v + 1` | `11, 13, 21, 23` | `57/2, 40, 43, 117/2` (all proved `≠` identity outputs) |
| `deepep_cached_end_to_end_repaired_concrete_witness` | `witnessExpertNonId`: `e ↦ (e + 2) * v + 1` | `111, 113, 121, 123` (`payload + 100`) | `557/2, 340, 243, 617/2` (with preserved cached top-k metadata) |

## 7. Explicit Premises & Scope Boundaries

1. **Stage-level S4 composition & fixed single-channel geometry (`#1606` / `#2671`):** K23, K24, K25, K26, K27, and K28 are composed via their landed S4 all-schedule launches ([NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean), [ParametricDispatchContract.lean](../deepep_v1/ParametricDispatchContract.lean), [CachedDispatchContract.lean](../deepep_v1/CachedDispatchContract.lean), [NotifyCombineContract.lean](NotifyCombineContract.lean), [ParametricS4.lean](ParametricS4.lean)). K25/K26's payload transfer (`#2613`) and `send_head` write pass (`#2640`) are factored into two launches with disjoint write footprints (`"send_head"` vs non-`"send_head"`), connected by frame preservation (`k25SendHead_preserves_evalLocalExperts`). K25/K26 and K28 use the fixed single-channel `#2613` / `#2670` geometry (`num_sms = 2`, 1 channel, `num_max_send_tokens = 1`); the multi-channel and chunked K25/K26 contracts (`#2671`) are outside this chain. No automated front-end translation link (`#1606` / `#2610`) connects the pinned TileScale Python/CUDA source (`9ba8a605` or patched variants) to the hand-written Lean stage launches.
2. **K28 S4 coordinator schedule restriction (`ParametricS4.lean`, lines 69–78):** K28 is composed through landed `#2670` (`parametricCombineS4Launch`), which inherits a narrower coordinator schedule than `DC:239–265`: in `coordNext`, lane `d` performs `pubShared newTail` and then, when `newTail < count`, a blocking `.wait` on `warp_channel_head_idx ≥ newTail` (`.cta .acquire`) before publishing `newTail` to `channel_head_idx`, and when `newTail = count` exits without publishing a final head (whereas `DC:239–265` polls non-blockingly and publishes the running minimum whenever it grows). The K28 S4 judgments (`DRF`, `¬ Fault`, `Safe`, `Completes`, `ImplementsAll`) therefore cover a narrower set of coordinator schedules than the source.
3. **Explicit K25/K26 + `E` + K27 → S4 K28 inter-stage bridge (`CombineStageS4Bridge`):** The expert computation is modelled as a pure rank-local function `evalLocalExperts P E` reading rank `d`'s S4 `recv_x`, `recv_topk_idx`, and `recv_topk_weights` cells rather than an S4 kernel launch writing memory. The headline theorems take a free K28 start state `σ_k28 : DistState` satisfying `CombineStageS4Bridge`: `channel_head_idx`, `channel_tail_idx`, and `send_head` copied from `f27.mem` (discharging `AfterNotifyS4`), `xAddr d row` holding `MemCell.real (evalLocalExperts P E σ_disp d row)` (discharging `RowLayoutS4`), and `StartS4 P.numRanks σ_k28` for K28's own CTA-shared zeroing of `shared_channel_tail_idx` and `warp_channel_head_idx` (`DC:230–237`). `mkCombineS4StartState_satisfies_bridge` proves this bridge is always inhabited.
4. **K22 is a boundary (not composed):** K22 (`get_dispatch_layout_main`) is outside the composed chain; K23/K25 consume `P.routing` directly. Full K22 modelling (including both DL-85 and the block-wide `T.clear` ordering premise at `DL:89`, `DL:120`) lives in `#2680` (`k22_correct_for_dispatchParams`); [layout-explicit-barriers.patch](layout-explicit-barriers.patch) is retained as the explicit-barrier repair patch artifact against `9ba8a605`.
5. **Cached pipeline start-state boundary:** `deepep_cached_end_to_end_repaired*` starts from `K25DispatchPost P σ_k25 f25` (`f25.mem.numRanks = P.numRanks`), which is the state immediately after K25 — NOT after a full first iteration (`K25 send_head → K27 → K28`). The proof does not show that cached `recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix` survive `K25 send_head`, `K27`, and `K28`.
6. **Remaining explicit premises & arithmetic:** Headline theorems take stage `Run`/`Complete` hypotheses for every composed stage, `0 < cap`, `σ₀.numRanks = P.numRanks` (or `f25.mem.numRanks = P.numRanks`), and `P.numRanks ∣ P.numExperts` for the `topkExpertEval` corollary. Token payloads and expert outputs are exact reals (`ℝ`) with arbitrary `E : Fin P.numExperts → ℝ → ℝ`; floating-point rounding is outside scope.
7. **Stated boundaries preserved:** Unrepaired K22–K28 remain stated boundaries in [TargetLedger.md](../../../documents/TargetLedger.md) (untouched).

## 8. Replay Commands

```bash
LEAN_NUM_THREADS=12 lake build bench.tilelang.deepep_v1_combine.EndToEnd TileScaleDeepEPV1Combine
python3 -B scripts/check_test_sorry.py --compiled bench.tilelang.deepep_v1_combine.EndToEnd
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
python3 -B scripts/check_test_sorry.py --sources
```
