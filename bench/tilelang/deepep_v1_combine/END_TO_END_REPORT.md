# DeepEP v1 Intranode End-to-End Repaired Pipeline Composition (`#2600`)

- **Ticket:** VeriInfra-Lab/VeriTile-2 `#2600` (Owner List 72 Item 2.7 + Owner List 73 Waiting Item 30).
- **Library / Module:** `TileScaleDeepEPV1Combine` — [EndToEnd.lean](EndToEnd.lean).
- **Status:** Unconditional kernel-checked end-to-end composition of the repaired DeepEP v1 intranode dispatch and combine pipelines (`K22 → K23 → K25 → E → K27 → K28` and cached `K25 post → K24 → K26 → E → K27 → K28`) with **zero placeholder notify hypotheses** (all three Part 1 draft hypotheses are discharged unconditionally by landed PR `#2640` / `#2599`), zero `sorry`, zero `native_decide`, zero `open private`, zero new `CountingEdge`s, and `#print_trust_assumptions: none` on every public theorem.

## 1. End-to-End Pipelines Proved

Both pipelines hold for **symbolic** `P : DispatchParams` (unrestricted `numRanks`, `numTokens`, `numExperts`, `topK`, `ringCap ≥ 1`, `topkIdx`, `topkWeight`, `payload`), **arbitrary** per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, **every** complete schedule of every stage, and **every** reduction tree `order` covering `P.routing.dest s t`:

1. **Full repaired pipeline (`deepep_end_to_end_repaired`):**
   `Repaired K22 → Repaired K23 → Repaired K25 (payload + send_head) → Local Expert E → Repaired K27 → K28`
   - Starts from ANY initial S4 state `σ₀` with `σ₀.numRanks = P.numRanks` (no `AfterNotifyDispatchState` premise and no `InitSendHeadNeg` premise; matches `torch.empty` at `DD:841`).
   - Proves:
     - Repaired K22 (`repairedK22_computes_layout`) establishes explicit CTA-barrier visibility (`K22CrossThreadVisible {} threads`) and exact `K22LayoutResult P s` matching `P.tokenToRank`, `P.routeLen`, and the expert histogram for every rank `s`.
     - Repaired K23 (`repairedK23Launch`) unconditionally discharges `#2613`'s `AfterNotifyDispatchState P f23.mem`.
     - Repaired K25 (`parametricDispatchLaunch`) establishes `K25DispatchPost P f23.mem f25` (including frozen `MoEDispatch`, `recv_src_idx`, `recv_topk_idx`, `recv_topk_weights`, `rank_prefix_matrix`, and channel drain) and preserves `f25.mem.numRanks = P.numRanks` (`ringLaunch_run_numRanks`).
     - K25 `send_head` (`k25SendHeadLaunch`) establishes `PostDispatchSendHeadState` while frame-preserving every non-`"send_head"` cell (`k25SendHead_preserves_evalLocalExperts`).
     - Rank-local expert evaluation `evalLocalExperts P E f25sh.mem d row` reads ONLY rank `d`'s delivered S4 cells (`recv_x`, `recv_topk_idx`, `recv_topk_weights`) and equals `rankExpertContribution P E s t d (P.payload s t)` on every assigned row (`evalLocalExperts_eq_rankExpertContribution_of_k25`).
     - Repaired K27 (`repairedK27Launch`) unconditionally discharges `AfterNotifyCombineState` and `#2607`'s `Parametric.AfterNotify P.routing st0`.
     - K28 (`Parametric.parametricCombine_correct`) delivers, for every covering `ReduceOrder`:
       - `st28.out s t () = moeCombine order (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) s (t, ())`,
       - `st28.out s t () = ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t)`,
       - and whenever `P.numRanks ∣ P.numExperts`, `st28.out s t () = topkExpertEval P E s t (P.payload s t)`.
   - Companion theorems: `deepep_end_to_end_repaired_general` (arbitrary per-token function `expert : Fin numRanks → Fin numTokens → Fin numRanks → ℝ → ℝ`), `deepep_end_to_end_repaired_identity` (exact recovery of signed `#70` weighting `P.routing.weight s t d * P.payload s t` when `E = fun _ v => v`), and `deepep_end_to_end_repaired_completes` (unconditional symbolic existential completeness across every stage).

2. **Cached repaired pipeline (`deepep_cached_end_to_end_repaired`):**
   `K25 post → Repaired K24 → Repaired K26 (payload + send_head) → Local Expert E → Repaired K27 → K28`
   - Starts from ANY complete K25 post-state `f25` (`K25DispatchPost P σ_k25 f25`, `f25.mem.numRanks = P.numRanks`) and ANY new symbolic real payload `newPayload`.
   - Repaired K24 (`repairedK24Launch`) re-zeroes dirty channel control words while preserving cached `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights`, discharging `#2613`'s `AfterNotifyCachedDispatchState (P.withPayload newPayload) f24.mem`.
   - Repaired K26 (`parametricCachedDispatchLaunch`) transfers fresh `recv_x` (`newPayload`) and `recv_src_idx` while preserving cached `recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix`; `evalLocalExperts` consumes both the fresh `recv_x` and the cached top-k metadata (`evalLocalExperts_eq_rankExpertContribution_of_k26`).
   - K26 `send_head` + repaired K27 discharge `#2607`'s `Parametric.AfterNotify`, and K28 delivers the exact arbitrary-expert MoE output on `newPayload`.
   - Companion theorems: `deepep_cached_end_to_end_repaired_general` and `deepep_cached_end_to_end_repaired_completes`.

## 2. Generalised `#70` MoE Algebra & Per-Expert Transform

| Theorem / Definition | File | Role |
| --- | --- | --- |
| `moeCombine_of_moeDispatch_general` | [EndToEnd.lean](EndToEnd.lean) | Generalises signed `#70` [MoE.lean](../../../VeriTile/Dist/Spec/MoE.lean) `moeCombine_of_moeDispatch` to any per-token `expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ` |
| `moeCombine_token_general` | [EndToEnd.lean](EndToEnd.lean) | Per-token Finset-sum corollary when `(order s t).CoversOn (R.dest s t)` |
| `moeCombine_of_moeDispatch_general_identity` | [EndToEnd.lean](EndToEnd.lean) | Exact specialisation recovering signed `#70` (`R.weight s t d * x`) |
| `rankExpertContribution` / `rankExpertContribution_id` | [EndToEnd.lean](EndToEnd.lean) | Per-rank gated sum for arbitrary `E : Fin P.numExperts → ℝ → ℝ`, specialising to `P.routing.weight s t d * x` for `E = fun _ v => v` |
| `topkExpertEval` / `sum_rankExpertContribution_eq_topk_sum` | [EndToEnd.lean](EndToEnd.lean) | Under `P.numRanks ∣ P.numExperts`, summing `rankExpertContribution` across `d ∈ P.routing.dest s t` equals `∑ j : Fin P.topK, ...` |
| `evalLocalExperts` | [EndToEnd.lean](EndToEnd.lean) | Reads only rank `d`'s S4 `recv_x`, `recv_topk_idx`, and `recv_topk_weights` cells; proved equal to `rankExpertContribution` on K25 and K26 post-states |
| `dispatchParams_pos_routeToken_eq` / `dispatch_with_expert_satisfies_rowLayout` | [EndToEnd.lean](EndToEnd.lean) | Proves `#2613`'s channel positions and receive rows satisfy `#2607`'s `Parametric.RowLayout` |
| `CombineStageBridge` / `mkCombineStartState_satisfies_bridge` | [EndToEnd.lean](EndToEnd.lean) | Explicit K25/K26 + `E` + K27 → K28 start-state bridge, proved inhabited for all symbolic inputs |

## 3. Unconditional Discharge of `#2640` Notify Contracts

All three former Part 1 draft hypotheses (`K23NotifyHypothesis`, `K24CachedNotifyHypothesis`, `K27NotifyCombineHypothesis`) are removed and discharged directly from the landed `#2640` (`#2599`) modules:

| Former Draft Hypothesis | Landed `#2640` Contract Imported Read-Only | Discharged Interface |
| --- | --- | --- |
| `K23NotifyHypothesis` | [NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean) (`repairedK23_discharges_parametricDispatch`, `repairedK23_completes`) | `#2613` `Parametric.AfterNotifyDispatchState P f23.mem` |
| `K24CachedNotifyHypothesis` | [NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean) (`k25_then_repairedK24_discharges_parametricCachedDispatch`, `repairedK24_completes`) | `#2613` `Parametric.AfterNotifyCachedDispatchState (P.withPayload newPayload) f24.mem` |
| `K27NotifyCombineHypothesis` | [NotifyRepairContract.lean](../deepep_v1/NotifyRepairContract.lean) (`k25SendHead_implementsAll`, `k25SendHead_frame`) + [NotifyCombineContract.lean](NotifyCombineContract.lean) (`repairedK27_implementsAll`, `afterNotifyCombine_to_parametric`) | `#2607` `Parametric.AfterNotify P.routing st0` |

## 4. Repaired K22 Patch (`layout-explicit-barriers.patch`) & Attribution

- **Pinned upstream source:** `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`, `examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` (MIT; registered in [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md) and `DERIVED_SOURCES` in [check_docs.py](../../../scripts/check_docs.py)).
- **Patch artifact:** [layout-explicit-barriers.patch](layout-explicit-barriers.patch) — inserts two explicit `T.sync_threads()` barriers before the two cross-thread shared-memory reductions (`DL:101 → DL:107` before divergent `DL:103`, and `DL:143 → DL:151` before divergent `DL:147`), removing reliance on compiler `ThreadSync("shared")` insertion (DL-85).

| Artifact | SHA-256 |
| --- | --- |
| Original `intranode/get_dispatch_layout.py` (`9ba8a605`) | `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd` |
| [layout-explicit-barriers.patch](layout-explicit-barriers.patch) | `6c3785bf8de3a7ea21ca19f6709cf72c280113f6d992e13313f9b5bd5dca3a00` |
| Patched `intranode/get_dispatch_layout.py` (2 explicit `T.sync_threads()` calls) | `bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc` |

## 5. Single-Change Negative Controls

| Stage | Theorem in [EndToEnd.lean](EndToEnd.lean) | Single Change / Failure Proved |
| --- | --- | --- |
| K22 | `neg_k22_droppedBarrier_breaks_visibility` | Dropping either `T.sync_threads()` (`expertSync := false` or `rankSync := false`) breaks `K22CrossThreadVisible` for every `2 ≤ threads` |
| K23 | `neg_e2e_k23_droppedBarrierExitAcquire_not_drf` | Dropping `DD:70` barrier-exit acquire to `.plain` breaks cross-rank `DRF` (`¬ DRF`) for every `2 ≤ P.numRanks` |
| K24 | `neg_e2e_k24_droppedBarrierExitAcquire_no_hb_and_not_drf` | Dropping `DD:208` barrier-exit acquire loses cross-rank `HB` and breaks `DRF` on `k24PeerProbeLaunch` |
| K25 | `neg_e2e_k25_droppedHeadRelease_not_drf` | Dropping `DD:511` `channel_head_idx` store from `release` to `relaxed` breaks `DRF` on any ring-wrapping cross-rank route even after repaired K23 |
| K26 | `neg_e2e_k26_droppedHeadRelease_not_drf` | Dropping `DD:740` `channel_head_idx` store from `release` to `relaxed` breaks `DRF` on any ring-wrapping cross-rank route even after K25 → repaired K24 |
| K27 | `neg_e2e_k27_controls` | Dropping `DC:39` barrier-exit acquire loses cross-rank `HB` and breaks `DRF` on `k27PeerProbeLaunch`; omitting K25/K26 `send_head` writes fails `AfterNotifyCombine` on every routed token |

## 6. Zero-Binder Concrete Non-Vacuity Witnesses

Both zero-binder witnesses instantiate the complete pipelines on `twoRankFixtureParams` (`numRanks = 2`, `numTokens = 2`, `numExperts = 2`, `topK = 2`, `ringCap = 1`, `threads = 256`, `cap = 1`), starting from uninitialized garbage (`999`) in `send_head` (`mkGarbageSendHeadState 2`):

| Witness Theorem | Expert Function `E` | Input Payloads `(0,0), (0,1), (1,0), (1,1)` | Exact End-to-End K28 Outputs `st28.out s t ()` |
| --- | --- | --- | --- |
| `deepep_end_to_end_repaired_concrete_witness` (part 1) | `witnessExpertId`: `v ↦ v` | `11, 13, 21, 23` | `11, 13, 21, 23` |
| `deepep_end_to_end_repaired_concrete_witness` (part 2) | `witnessExpertNonId`: `e ↦ (e + 2) * v + 1` | `11, 13, 21, 23` | `57/2, 40, 43, 117/2` (all proved `≠` identity outputs) |
| `deepep_cached_end_to_end_repaired_concrete_witness` | `witnessExpertNonId`: `e ↦ (e + 2) * v + 1` | `111, 113, 121, 123` (`payload + 100`) | `557/2, 340, 243, 617/2` (with preserved cached top-k metadata) |

## 7. Explicit Scope Boundaries

1. **Stage-level composition through landed contracts:** K23, K24, K25, K26, and K27 are composed via their landed S4 all-schedule launches (`NotifyRepairContract.lean`, `ParametricDispatchContract.lean`, `CachedDispatchContract.lean`, `NotifyCombineContract.lean`). K25/K26's payload transfer (`#2613`) and `send_head` write pass (`#2640`) are factored into two launches with disjoint write footprints (`"send_head"` vs non-`"send_head"`), connected by frame preservation (`k25SendHead_preserves_evalLocalExperts`).
2. **K28 protocol contract vs S4 N-agent launch:** K28 is composed via `#2607`'s landed parametric protocol model ([Parametric.lean](Parametric.lean)), bridged from K27's S4 final state and `evalLocalExperts` via `CombineStageBridge` (proved non-empty by `mkCombineStartState_satisfies_bridge`). A full S4 N-agent K28 launch is separate (`#2670`).
3. **Repaired K22 model:** Uses the explicit-barrier K22 model from Part 1 matching [layout-explicit-barriers.patch](layout-explicit-barriers.patch) without relying on DL-85 compiler-inserted barriers. A full S4 K22 launch is separate (`#2680`).
4. **Arithmetic:** Token payloads and expert outputs are exact reals (`ℝ`) with arbitrary `E : Fin P.numExperts → ℝ → ℝ`; floating-point rounding is outside scope.
5. **No automated source-to-launch translation (`#1606` / `#2610`):** No theorem automatically elaborates the pinned TileScale Python/CUDA source (`9ba8a605` or patched variants) into the hand-written Lean stage models.
6. **Stated boundaries preserved:** Unrepaired K22–K28 remain stated boundaries in [TargetLedger.md](../../../documents/TargetLedger.md) (untouched).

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
