# DeepEP v1 Intranode Dispatch Path (TileScale `9ba8a605`, Part 1 — `#179`)

Status: Part 1 of `[K-D.14]` (`#179`) — intranode dispatch path (`K23`–`K26`) hand-written
transcription, S2 primitive-lowering proofs, stated-boundary negative controls, and a
kernel-checked two-rank S4 dispatch contract (`SoundLaunch`, `DRF`, `¬ Fault`,
`CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against frozen `MoEDispatch`,
plus five single-change kernel-checked negative controls; zero `#guard`-only all-runs claims).

## 1. Pinned Sources and `#1606` Transcription Disclosure

- **Pinned repository and commit:**
  `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`
  (branch `wt/deepep-internode`, `examples/distributed/deepseek_deepep/intranode/dispatch.py`,
  abbreviated `DD`).
- **Front-end admission (`#1606`) without lowering:** TileScale front-end admission (`#1606`)
  landed on 2026-12-20 via #2375 (`71e71457` surface), but lowering an admitted program to a
  `Dist.Launch` is not implemented. Accordingly, `Kernels.lean` and `DispatchContract.lean` are
  **hand-written Lean transcriptions** checked against the pinned `9ba8a605` metadata and
  line citations already committed in this repository:
  - [DeepEPInventory.md](../../../documents/dist/DeepEPInventory.md) (§4.2)
  - [EventControlFlow.md](../../../documents/dist/EventControlFlow.md) (§4.2, §5 K23–K26)
  - [TileScaleSubset.md](../../../documents/dist/TileScaleSubset.md)
  - [PrimitiveSources.md](../../../documents/dist/PrimitiveSources.md) (E-TS5–E-TS8, E-TS16, E-TS19, A4–A10)
  - [ModelLimitations.md](../../../documents/dist/ModelLimitations.md) (ML2)
  - [DispatchVariant.md](../../../experiments/interp_gpu/deepep_v1/DispatchVariant.md)
  - [dispatch-release.patch](../../../experiments/interp_gpu/deepep_v1/dispatch-release.patch)
  - [source-sha256.json](../../../experiments/interp_gpu/deepep_v1/source-sha256.json)
- **Pinned SHA-256 digests (`source-sha256.json`, verified by `check_sources.py`):**

| File (`examples/distributed/deepseek_deepep/...`) | Variant | SHA-256 |
| --- | --- | --- |
| `intranode/dispatch.py` | Original (`9ba8a605`) | `39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb` |
| `intranode/dispatch.py` | Patched (`dispatch-release.patch`, `deepep-v1-variant-intranode-001`) | `702ab6eea39a1888f34bee2134641e4dbf3fe659a710820634c62361b7897cd4` |
| `intranode/combine.py` | Original (`9ba8a605`) | `3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768` |
| `intranode/get_dispatch_layout.py` | Original (`9ba8a605`) | `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd` |
| `buffer.py` | Original (`9ba8a605`) | `0995a22fe843f13c3c1e51ecbe31c3ee82b33394c58bc933b84ad8501b4cdaf2` |
| `deepep_utils.py` | Original (`9ba8a605`) | `f9a36515a811feaa96b883c5923df3092ff41ada0047b9088314dcc22a99951b` |

- **`TargetLedger.md` stated-boundary preservation:** Links to `bench/tilelang/deepep_v1/`
  (`REPORT.md`, `Kernels.lean`, `DispatchContract.lean`, `Client.lean`) are added to the Evidence
  column of rows K23–K26 in [TargetLedger.md](../../../documents/TargetLedger.md), strictly
  keeping `"Stated boundary. No kernel correctness theorem is claimed."` and all Result/Findings
  counts unchanged.

## 2. Stated Boundary: K23/K24 `T.barrier_blocks` Missing Exit Acquire (E-TS8 / E-TS19)

Per owner list 46 item 5 (`#2134`), K22–K28 are stated boundaries. In particular:

1. **No proof in this package depends on an exit acquire on `T.barrier_blocks`**
   (`DD:70`, `DD:99` in K23 `notify_dispatch_main`; `DD:208` in K24 `cached_notify_dispatch_main`).
2. Under E-TS7 / E-TS8 / E-TS19 (`PrimitiveSources.md`), `T.barrier_blocks` emits a
   system-scope release on entry and **no acquire on exit** (`.plain` wait), and
   `T.sync_blocks` (`DD:61`, `DD:201`) provides no memory ordering in either direction.
3. `Kernels.lean` proves this boundary directly against the signed S2 instantiation table:
   - `notify_barrier_blocks_lower`: instantiates `Rows.TileScale.«barrier_blocks»` to
     `.atomic .sys .release` on entry and `.plain` on exit;
   - `notify_barrier_blocks_in_noCounterpart`: records `sync_blocks` and `barrier_blocks`
     in `Scale.Comm.noCounterpart`;
   - `notify_barrier_blocks_no_exit_acquire` (negative control): proves `¬ SyncEdge` for the
     `.plain` exit wait of `T.barrier_blocks` for any reach, cell, and agents;
   - `notify_sync_blocks_no_syncEdge` (negative control): proves `¬ SyncEdge` in both
     directions for `T.sync_blocks`.
4. **Post-notify precondition:** `DispatchContract.lean` takes the post-notify channel state
   (`dispatchInit`: zeroed `channel_{start,end}_offset`, `channel_head_idx`, `channel_tail_idx`,
   and host-known per-route prefix offsets) as an explicit **stated boundary / start-state
   precondition** separating K23/K24 from K25/K26.

## 3. Unmodified Port Findings vs Repaired `dispatch-release.patch` Variant

Two synchronization findings on K25 (`dispatch_main`) and K26 (`cached_dispatch_main`) at
`9ba8a605` are explicitly modeled and contrasted with the repaired variant in
`experiments/interp_gpu/deepep_v1/dispatch-release.patch`:

1. **Offset-handshake `scope="gpu"` volatile loads (`DD:432, 434` and `DD:674, 676`):**
   - At `9ba8a605`, the four receiver `T.ld(..., sem="volatile")` offset loads omit `scope`,
     defaulting to `scope="gpu"` (A7). Under the S2 source model, a cross-rank `gpu`-relaxed
     load conflicts with the sender's `scope="sys"` offset store (`DD:314, 316, 584, 586`) and
     forms no cross-rank `SyncEdge` (`dispatch_offset_ld_unmodified_cross_rank_negative`).
   - Note [ML2](../../../documents/dist/ModelLimitations.md#ml2-volatile-offset-loads-in-k25-and-k26):
     at the pinned PTX template level (`ldst.h:195-198`), both `gpu` and `sys` lower to
     `ld.volatile.global` (system-scope relaxed), so the scope mismatch disappears in the
     template while remaining a conflict in the A7 source model.
   - `dispatch-release.patch` adds explicit `scope="sys"` at all four sites (`DD:432, 434, 674, 676`),
     yielding `Mode.AtomicFor` across ranks (`dispatch_offset_ld_repaired_atomic_cross_rank`).
2. **G2(a) relaxed head-pointer stores (`DD:511` and `DD:740`):**
   - At `9ba8a605`, the receiver publishes `channel_head_idx` with `sem="relaxed"` (`DD:511` in
     K25, `DD:740` in K26). Because a relaxed store has no release side, it forms **no `SyncEdge`**
     with the sender's `T.wait_ge` room wait (`DD:334–338, 603–607`) when ring slots are reused
     (`dispatch_head_store_unrepaired_no_syncEdge`).
   - `dispatch-release.patch` upgrades both sites to `sem="release"` (`scope="sys"`), forming a
     positive cross-rank `SyncEdge` with `T.wait_ge` (`dispatch_head_repaired_syncEdge`).
3. **Third repair: coherent source-index loads (`DD:485–489` and `DD:726–730`, owner list 72 item 2.2):**
   - At `9ba8a605`, the K25 and K26 receivers read `channel_src_idx_buffers`, which the peer's
     sender writes during the kernel (`DD:374`, `DD:643`), with `T.ld(..., nc=True)`. The
     TileScale documentation at `71e71457` (`comm.py:80–85`, applied to this pin through A10)
     says that `nc=True` lowers to `ld.global.nc` and must not be used on memory a peer may
     write during the kernel. Under E-TS5 (#1606 1A, unchanged) the front end refuses such reads; these kernels are not yet quoted through it (#2582).
   - The repaired version drops `nc=True` at both calls. [NcRepair.lean](NcRepair.lean) proves
     that both forms lower to the same plain load (`dd485_726_src_idx_ld_nc_lower`,
     `dd485_726_src_idx_ld_coherent_lower`). The S4 launch of `DispatchContract.lean` does not
     model the source index, so no event and no theorem of the repaired launch changes. The same
     equality is a model limitation: the model reads `nc=True` as a coherent plain load (W1). The model therefore cannot distinguish the original from the repaired load: it lowers `nc=True` as the coherent load (W1), so every model theorem above holds for both versions, and only the E-TS5 admission refusal separates them.
   - **Finding candidate (class to be decided by the owner, not counted):** the original reads a
     peer-written buffer with `nc=True`, contrary to the documented restriction. This claims
     nothing about the hardware outcome.

## 4. Line-by-Line Source Correspondence (`DD:37–747`)

| Kernel & Source Site (`DD`) | Source Call (`9ba8a605` / `dispatch-release.patch`) | S2 / S4 Formalization | Module & Theorem / Def |
| --- | --- | --- | --- |
| K23 `DD:37–120`, `DD:61` | `T.sync_blocks(barrier_signal)` | `.barrier (.plain) (.plain)` | `Kernels.notify_sync_blocks_lower`, `notify_sync_blocks_no_syncEdge` |
| K23 `DD:70, 99` | `T.barrier_blocks(barrier_signal)` | `.barrier (.atomic .sys .release) (.plain)` (E-TS19 boundary) | `Kernels.notify_barrier_blocks_lower`, `notify_barrier_blocks_no_exit_acquire` |
| K24 `DD:192–210`, `DD:201, 208` | `T.sync_blocks` / `T.barrier_blocks` | Same rendezvous rows; E-TS19 boundary | `Kernels.notify_sync_blocks_lower`, `notify_barrier_blocks_no_exit_acquire` |
| K25 `DD:314, 316` / K26 `DD:584, 586` | `T.st(channel_{start,end}_offset, ..., scope="sys", sem="relaxed")` | `.access .store p (.atomic .sys .relaxed)` | `Kernels.dispatch_offset_store_lower`, `DispatchContract.senderNext` (`.sStartOff`, `.sEndOff`) |
| K25 `DD:431, 433` / K26 `DD:673, 675` | `T.wait_ne(channel_{start,end}_offset, 0)` (A6) | `.wait (.word p) .ne 0 (.atomic .sys .acquire)` | `Kernels.dispatch_offset_wait_ne_lower`, `dispatch_offset_wait_ne_no_dl`, `DispatchContract.recvNext` (`.rWaitStart`, `.rWaitEnd`) |
| K25 `DD:432, 434` / K26 `DD:674, 676` | Unmodified `T.ld(..., sem="volatile")` (default `scope="gpu"`) vs patched `scope="sys"` | `.atomic .gpu .relaxed` (A7 conflict) vs `.atomic .sys .relaxed` | `Kernels.dispatch_offset_ld_unmodified_cross_rank_negative`, `dispatch_offset_ld_repaired_lower`, `dispatch_offset_ld_repaired_atomic_cross_rank`, `DispatchContract.neg_unmodifiedOffsetLd_dataRace` |
| K25 `DD:334–338` / K26 `DD:603–607` | `T.wait_ge(channel_head_idx, ..., peer=...)` (A6) | `.wait (.word p) .ge n (.atomic .sys .acquire)` | `Kernels.dispatch_head_wait_ge_lower`, `DispatchContract.senderNext` (`.sWaitHead1`) |
| K25 `DD:363–370, 471–478` / K26 `DD:632–639, 712–719` | `T.put_warp` | Plain load + plain store lanes (W1) | `Kernels.dispatch_put_warp_lower`, `DispatchContract.{senderNext,recvNext}` (`.sSlot0`, `.sSlot1`, `.rLdSlot0`, `.rStOut0`, `.rLdSlot1`, `.rStOut1`) |
| K25 `DD:412–418` / K26 `DD:654–660` | `T.st(channel_tail_idx, ..., scope="sys", sem="release")` | `.access .store p (.atomic .sys .release)` | `Kernels.dispatch_tail_release_lower`, `dispatch_tail_syncEdge`, `dispatch_tail_wait_syncEdge` |
| K25 `DD:453` / K26 `DD:695` | `T.ld(channel_tail_idx, sem="acquire", scope="sys")` | `.access .load p (.atomic .sys .acquire)` (exit wait in S4 contract) | `Kernels.dispatch_tail_acquire_lower`, `dispatch_tail_syncEdge`, `DispatchContract.recvNext` (`.rWaitTail1`, `.rWaitTail2`) |
| K25 `DD:511` / K26 `DD:740` | Unrepaired `sem="relaxed"` vs patched G2(a) `sem="release"` | Unrepaired `¬ SyncEdge` & S4 `DataRace`; repaired positive `SyncEdge` with `T.wait_ge` | `Kernels.dispatch_head_store_unrepaired_no_syncEdge`, `dispatch_head_repaired_syncEdge`, `DispatchContract.neg_unrepairedHeadMode_dataRace` |

## 5. Kernel-Checked Two-Rank S4 `MoEDispatch` Contract (`DispatchContract.lean`)

Configuration: `WORLD_SIZE = 2`, `num_sms = 2` (1 channel: even block `0` = sender, odd block `1` = receiver per rank, `gridRank := 1` matching 1-element pids `[0]`/`[1]`), **8 concurrent per-peer warp-group agents** (`senderGroup s d := .group ⟨s, [0]⟩ d`, `recvGroup d s := .group ⟨d, [1]⟩ s`, matching `num_threads_per_rank` / per-`responsible_rank` warp groups at `DD:306, 420`), singleton event groups (`t = []` at every step), 2 tokens per rank, 4 experts (`{0,1}` on rank 0, `{2,3}` on rank 1), `top_k = 2`, 1-slot ring buffer per `(src, dst)` queue (forcing ring-slot reuse on both cross-rank routes).

### Routing and BF16-Exact Payloads

| Source `(s, t)` | Selected Experts | Destination Ranks (`twoRankRouting.dest`) | Payload (`fixtureTokenVal`) | Exact BF16 Bits (`twoRankPayloads_bf16_exact`) |
| --- | --- | --- | ---: | --- |
| `(0, 0)` | `[0, 2]` | `{0, 1}` | `11` | `0x4130` |
| `(0, 1)` | `[2, 3]` | `{1}` | `13` | `0x4150` |
| `(1, 0)` | `[0, 1]` | `{0}` | `21` | `0x41A8` |
| `(1, 1)` | `[1, 3]` | `{0, 1}` | `23` | `0x41B8` |

### Deterministic DeepEP v1 Receive Layout & Channel Counters

| Route `s → d` | Offset Range `[start, end)` | Tokens Sent | Ring Capacity | Positive `T.wait_ge` Reuse Wait | Final `tail` / `head` |
| --- | --- | ---: | ---: | --- | --- |
| `0 → 0` | `[0, 1)` | `1` (`11`) | `1` | none | `1` / `1` |
| `0 → 1` | `[0, 2)` | `2` (`11, 13`) | `1` | `head ≥ 1` before token `13` | `2` / `2` |
| `1 → 0` | `[1, 3)` | `2` (`21, 23`) | `1` | `head ≥ 1` before token `23` | `2` / `2` |
| `1 → 1` | `[2, 3)` | `1` (`23`) | `1` | none | `1` / `1` |

- **Destination rank 0 (`recv_x`):** row `0 = 11` from `(0,0)`, row `1 = 21` from `(1,0)`, row `2 = 23` from `(1,1)`.
- **Destination rank 1 (`recv_x`):** row `0 = 11` from `(0,0)`, row `1 = 13` from `(0,1)`, row `2 = 23` from `(1,1)`.
- **Frozen spec agreement:** `twoRankFixture_meets_moeDispatch` and `expectedDispatchObs_implies_moeDispatch` prove exact agreement with `VeriTile.Dist.MoEDispatch`.

### Positive Contract & Five Single-Change Negative Controls (`DispatchContract.lean` & `Client.lean`)

1. **Repaired G2(a) + `scope="sys"` (`repairedVariant` — unconditional kernel-checked bundle `twoRankDispatch_correct`):**
   - `twoRankDispatch_soundLaunch` (all `v`): proves `SoundLaunch` (singleton `CASGroup` at every step, `gridRank = 1` matching 1-element pids, empty-footprint segments, nested paths, no barrier-roster violations).
   - `twoRankDispatch_drf`: proves `DRF` across every reachable run (zero `CountingEdge`s; every `slotAddr` conflict is ordered by `W0 <PO tail=1 <Sync waitGe(tail,1) <PO R0 <PO head=1 <Sync waitGe(head,1) <PO W1 <PO tail=2 <Sync waitGe(tail,2) <PO R1`).
   - `twoRankDispatch_noFault`: proves `¬ Fault` on every reachable configuration.
   - `twoRankDispatch_canComplete` & `twoRankDispatch_completes`: proves `CanCompleteFromEveryPrefix` and `Completes`.
   - `twoRankDispatch_implementsAll`: proves `ImplementsAll` against `expectedDispatchObs` and frozen `MoEDispatch` for every complete S4 run from `dispatchInit`.
2. **Negative control (i) (`droppedOffsetSyncVariant`, single change `offsetWait := false`):** `neg_droppedOffsetSync_breaks_moeDispatch` exhibits a kernel-checked complete run where `recvGroup 0 1` reads stale offset `0` before `senderGroup 1 0` writes, leaving `r0_row2 = 99` (`¬ MoEDispatch`).
3. **Negative control (ii) (`droppedRoomWaitVariant`, single change `roomWait := false`):** `neg_droppedRoomWait_breaks_moeDispatch` exhibits a kernel-checked complete run where `senderGroup 0 1` overwrites `slot[0,1]` with `13` before `recvGroup 1 0` drains round 0, yielding `r1_row0 = 13 ≠ 11` (`¬ MoEDispatch`).
4. **Negative control (iii) (`unrepairedHeadModeVariant`, single change `headMode := .atomic .sys .relaxed`, G2(a)):** `neg_unrepairedHeadMode_dataRace` proves `¬ DRF` on an explicit 28-step run of route `(0, 1)`: the relaxed head store forms no `SyncEdge` out of `recvGroup 1 0`, creating a concrete cross-rank `DataRace` between `rLdSlot0` and `sSlot1`.
5. **Negative control (iv) (`unmodifiedOffsetLdVariant`, single change `offsetLdMode := .atomic .gpu .relaxed`, A7):** `neg_unmodifiedOffsetLd_dataRace` proves `¬ DRF` on an explicit 6-step run of route `(1, 0)`: `Scope.gpu` does not cover cross-rank `(senderGroup 1 0, recvGroup 0 1)`, creating a concrete cross-rank `DataRace` on `startOff 1 0`.
6. **Negative control (v) (`nonSymmetricVariant`, single change `symmetric := false`):** `neg_nonSymmetric_fault` proves a concrete 1-step S4 `Fault` (`¬ Safe`) when `senderGroup 0 1` attempts a cross-rank store to `startOff 0 1`.

## 5a. Fully Symbolic Parametric K25 & Dedicated K26 Contracts (`#2598`)

Existing signed statements in `DispatchContract.lean` (`twoRankDispatch_correct` and its five negative controls) remain untouched. Three new modules add fully symbolic contracts where **all six parameters are unrestricted symbolic variables** (none fixed to a constant):

- `ParametricRing.lean`: shared `DispatchParams` parameter bundle, block expert ownership (`numLocalExperts = numExperts / numRanks`, `DD:261, 379–396`), canonical prefix-sum `MoERows` construction (`DispatchParams.rows_assigns`), local expert filtering (`DispatchParams.sum_localExpertWeight_eq_routing_weight`), and parametric per-route ring-buffer S4 machine (`ringLaunch`) with unconditional inductive proofs of `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` (including frame preservation), and six generic single-change negative controls.
- `ParametricDispatchContract.lean`: fully symbolic K25 (`dispatch_main`, `DD:270–516`) contract transferring all `2 + 2 * topK` fields per routed token (`recv_x`, `recv_src_idx`, destination-filtered rank-local `recv_topk_idx` `e - d * numLocalExperts` or `-1` per `DD:261, 379–386`, and destination-filtered `recv_topk_weights` per `DD:396`), premise witness `afterNotifyDispatch_satisfiable`, plus concrete instantiation bridge (`twoRankFixtureParams`) reproducing `twoRankRouting`, `twoRankRows`, and `twoRankTokens`.
- `CachedDispatchContract.lean`: dedicated fully symbolic K26 (`cached_dispatch_main`, `DD:547–747`) contract separate from K25, transferring only the 2 payload/index fields (`recv_x`, `recv_src_idx`) while proving explicit frame preservation of cached `recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix` from `σ₀`, premise witness `afterNotifyCachedDispatch_satisfiable`, and the K25 → K24 → K26 handoff bridge (`k25_post_rezero_satisfies_afterNotifyCached`).

No theorem links `parametricDispatchLaunch` / `parametricCachedDispatchLaunch` to the S4 launch of `Kernels.lean` or to the pinned source; faithfulness rests on the cited `DD` lines. That link is `#2610`. Unlike `#2607`, `SoundLaunch`, `DRF`, and `¬ Fault` are proved here for `N` agents (covering `#2610`'s first bullet for dispatch).

### Symbolic Parameter List (`DispatchParams`)

| Parameter | Type / Constraint | Role in Contract |
| --- | --- | --- |
| `numRanks` | `Nat` (arbitrary) | Rank count; `Fin numRanks × Fin numRanks` concurrent per-peer warp-group agents |
| `numTokens` | `Nat` (arbitrary) | Tokens per source rank (`Fin numTokens`) |
| `numExperts` | `Nat` (arbitrary) | Expert count; block-owned per rank via `numLocalExperts = numExperts / numRanks` (`DD:261, 379–386`) |
| `topK` | `Nat` (arbitrary) | Top-k routing width (`topkIdx`, `topkWeight`); determines K25's `2 + 2 * topK` transferred fields |
| `ringCap` | `Nat`, `1 ≤ ringCap` | Ring-buffer slot capacity per `(s, d)` queue; slot reuse ordered via `T.wait_ge(head, k + 1 - ringCap)` |
| `payload` | `Fin numRanks → Fin numTokens → ℝ` | Arbitrary real-valued token payloads carried via `MemCell.real` |

### Fixed in this model

The following structural aspects of the pinned source (`DD:270–516`, `DD:547–747`) are fixed or idealized in this S4 model:

- (a) `num_sms = 2` (one channel); `channel_prefix_matrix` is never read, and the per-channel token split (`DD:304`, `DD:313–325`) is absent.
- (b) `num_max_send_tokens = 1`; the room wait is `k + 1 - ringCap` (`DD:334–338` with chunk 1), and the tail is published once per token (`DD:410–418`).
- (c) One sender agent and one receiver agent per peer; the source has `num_warps_per_rank = 24 / num_ranks` warps (`DD:264`), interleaves tokens across them (`DD:346`, `DD:360`, `DD:467`, `DD:481–483`, `DD:493`), and joins with `T.sync_threads` (`DD:410`, `DD:461`, `DD:509`) and shared tail (`DD:445–462`).
- (d) The receiver takes one token per tail wait and emits one head store per token; the source drains a whole batch `tail - head` (`DD:466`, `DD:507–511`).
- (e) `hidden = 1` (each row is one real cell); the source moves `hidden` elements with `T.put_warp` (`DD:363–370`, `DD:471–478`); BF16 is modelled as an exact real (`ℝ`), and floating-point rounding waits for upstream work.
- (f) Counters are `Nat` and the offset sentinel code is `k + 1`; the source uses `int32` and `-k - 1` (`DD:314–316`, `DD:435–436`).
- (g) Not modelled: `send_head` (`DD:346–349`, K26 `DD:615–618`) and `recv_channel_offset` (`DD:437–438`, `DD:679–680`). Item 2.5 (`#2599`) needs `send_head` because `#2607`'s `AfterNotify.sendHead` takes its routed entries from these lines.
- (h) The receiver never reads `rank_prefix_matrix`; the source adds `rank_offset = rank_prefix_matrix[s - 1, d]` on the receiver (`DD:425`, `DD:441`), whereas this model writes global `P.startOffset` from the sender (`startVal := P.startOffset`), so the S4 proofs use `AfterNotifyDispatchState.rankPrefix` only for the frame clause.
- (i) Where the model is more general than the source: any `numRanks` (the source allows at most 8, `buffer.py:57`, needing `768 / num_ranks` threads) and any `topK` (the source copies with `lane_id < num_topk`, `DD:377`, so at most 32).

### Explicit After-Notify Premises (Discharged by `#2599`)

Neither K25 nor K26 assumes an exit acquire on `T.barrier_blocks` (`DD:70, 99, 208`; E-TS19). Both models assume that `rank_prefix_matrix`, `channel_prefix_matrix`, and `is_token_in_rank` (`DD:348`, `DD:352`, built by the layout kernel) agree with the routing. The post-notify state is stated explicitly as a satisfiable hypothesis to be discharged by item 2.5 (`#2599`):

- **K25 (`AfterNotifyDispatchState P σ₀`, witnessed by `afterNotifyDispatch_satisfiable`):** `σ₀.numRanks = P.numRanks`, `RingChannelZero P.numRanks σ₀` (all four channel metadata words `channel_start_offset`, `channel_end_offset`, `channel_head_idx`, `channel_tail_idx` initialized to `0`), and `rank_prefix_matrix[s, d] = P.endOffset s d`.
- **K26 (`AfterNotifyCachedDispatchState P σ₀`, witnessed by `afterNotifyCachedDispatch_satisfiable`):** `σ₀.numRanks = P.numRanks`, `RingChannelZero P.numRanks σ₀`, and preserved cached `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights` from the preceding K25/K24 phase.

### `src_idx` Channel & `#2605`

Field `1` stores `token_idx` into `channel_src_idx_buffers` (`DD:374`), loads it with `.plain` (`DD:485–489` / `DD:726–730`), and stores it to `recv_src_idx` (`DD:490` / `DD:731`). By `#2605`, both the `nc=True` original and the coherent repair lower to `.plain`, so the third repair is now a modelled event; neither this PR nor `#2605` has a theorem separating the two (`#2605`, W1).

### K25 and K26 Positive Theorems & Single-Change Negative Controls

- **K25 (`ParametricDispatchContract.lean`):**
  - Positive bundle: `parametricDispatch_correct` (`parametricDispatch_soundLaunch`, `parametricDispatch_drf`, `parametricDispatch_noFault`, `parametricDispatch_canComplete`, `parametricDispatch_completes`, `parametricDispatch_implementsAll` against `K25DispatchPost` including frozen `MoEDispatch`), instantiated end-to-end on `twoRankFixtureParams` (route `0 → 1` carries 2 tokens with `ringCap = 1`).
  - Five parametric negative controls: `neg_k25_droppedOffsetSync_breaks_moeDispatch`, `neg_k25_droppedRoomWait_breaks_moeDispatch`, `neg_k25_unrepairedHeadMode_not_drf` (G2(a) `DD:511`), `neg_k25_unmodifiedOffsetLd_not_drf` (A7 `DD:432, 434`), and `neg_k25_nonSymmetric_fault`.
- **K26 (`CachedDispatchContract.lean`):**
  - Positive bundle: `parametricCachedDispatch_correct` (`parametricCachedDispatch_soundLaunch`, `parametricCachedDispatch_drf`, `parametricCachedDispatch_noFault`, `parametricCachedDispatch_canComplete`, `parametricCachedDispatch_completes`, `parametricCachedDispatch_implementsAll` against `K26CachedDispatchPost` including frozen `MoEDispatch` and cached-metadata frame preservation — where the "remain equal to" conjuncts carry the `AfterNotifyCachedDispatchState` premise through the frame and only frame preservation is new content), instantiated end-to-end on `twoRankFixtureParams`.
  - Six parametric negative controls: `neg_k26_droppedOffsetSync_breaks_moeDispatch`, `neg_k26_droppedRoomWait_breaks_moeDispatch`, `neg_k26_unrepairedHeadMode_not_drf` (G2(a) `DD:740`), `neg_k26_unmodifiedOffsetLd_not_drf` (A7 `DD:674, 676`), `neg_k26_nonSymmetric_fault`, and `neg_k26_missingTailLeader_not_completes`.
  - **K26 `T.shuffle_elect(96)` boundary (`DD:653, 739`, `DeepEPInventory.md`):** One agent per route stores the tail (`DD:653–660`) and head (`DD:739–740`) once per round; the model has no thread or election parameter. The model matches the source at `numRanks = 8`. For 2 and 4 ranks, the source has several threads storing the same value (`DeepEPInventory.md`), which the model does not represent. Above 8 ranks is outside the source's supported range (`buffer.py:57`); there a missing leader is a candidate, not a repair of the pinned source. In `neg_k26_missingTailLeader_not_completes`, `tailLeader := false` is global so no route publishes its tail (proving `¬ Completes` on any non-empty route); the head store at `DD:739` has no matching control.

## 6. Honest Scope, Idealizations, and Trust Accounting

- **Arbitrary-address vs concrete wiring:** every `*_lower` lemma in `Kernels.lean` holds for
  arbitrary resolved `p : Addr` (and arbitrary `args : Primitive.Args`). Concrete global
  address wiring for the 2-rank fixture lives in `DispatchContract.lean`.
- **100% kernel-checked proofs (no `#guard`-conditional all-runs claims):**
  - Every theorem in `Kernels.lean` and `DispatchContract.lean` — including
    `twoRankDispatch_soundLaunch`, `twoRankDispatch_drf`, `twoRankDispatch_noFault`,
    `twoRankDispatch_canComplete`, `twoRankDispatch_completes`, `twoRankDispatch_implementsAll`,
    `twoRankDispatch_correct`, and all five single-change negative controls — is unconditionally
    kernel-checked (`#axiomsClean` and `#print_trust_assumptions: none`).
  - Rather than relying on compiled `#guard` evaluation of unmemoized tree-DFS `Explore.explore`
    (which has a very large number of interleavings across 8 concurrent singleton-event agents, not counted), `ImplementsAll`
    and `DRF` are proved directly by induction over arbitrary S4 `Run`s.
- **Model idealizations in `DispatchContract.lean`:**
  - Post-notify channel state is an explicit start-state precondition (K23/K24 `T.barrier_blocks`
    E-TS19 boundary).
  - Non-zero offset sentinel encoding uses `k + 1` (`Nat`, decoded via `v - 1`) in place of
    `-k - 1` (`int32`) because S4 `Counter.word` holds `Nat`.
  - Receiver's `while (ld_acquire(tail) == head)` spin (`DD:452–458, 694–700`) is modeled as
    the blocking exit observation `.wait (.word tail) .ge (round + 1) (.atomic .sys .acquire)`.
  - Payload values are tracked as `Nat` cells whose BF16 exactness is separately witnessed by
    `twoRankPayloads_bf16_exact`; metadata tensors (`recv_src_idx`, `recv_topk_idx`,
    `recv_topk_weights`, `send_head`) and intra-warp-group barriers (`T.sync_warp`,
    `T.sync_threads(responsible_rank, num_threads_per_rank)`) are abstracted into the
    per-peer warp-group agents (`senderGroup s d`, `recvGroup d s`).
- **Zero new trust assumptions or restricted edges:**
  - `#print_trust_assumptions` prints `none` on every public theorem in `Client.lean`.
  - Zero new `CountingEdge`s, zero new `.atomic .sys` transfer sites (`reach := .global`,
    zero `Transfer`s), zero staging imports, zero `open private` in `Client.lean`.
  - The `9ba8a605` waits take no `scope`/`semantics`; the lemmas in `Kernels.lean` use the A6
    reading (`"sys"`, `"acquire"`) and the `71e7145` rows, which rests on A10
    (`deepep_v1_calls_read_by_main_rows`) in prose only. A10 is not a Lean hypothesis here,
    so `#print_trust_assumptions` does not list it.

## 7. Next Parts of `#179`

- **Part 2:** K22 `get_dispatch_layout_main` (stated CTA-barrier boundary), K27
  `cached_notify_combine_main` (E-TS19 `barrier_blocks` boundary), and K28 `combine_main`
  (CTA-shared receiver publication variant and two-rank combine witness).
- **Part 3:** End-to-end two-rank dispatch → identity-expert → combine composition linking
  the Part 1 and Part 2 witnesses to frozen `moeCombine_of_moeDispatch`.

## 8. Repaired K23/K24 Acquire After `T.barrier_blocks` Exit & K25/K26 `send_head` (`#2599`, `NotifyRepairContract.lean`)

`NotifyRepairContract.lean` adds parametric, fully symbolic S4 contracts (arbitrary `numRanks`,
`numTokens`, `numExperts`, `topK`, and routing `R : MoERouting numRanks numTokens`) for the
repaired `T.barrier_blocks` exit acquire (`E-TS19` repair) on K23 and K24, plus the K25/K26
`send_head` write pass (`DD:347–349`, `DD:616`, `DD:841`):

- **Repaired source patch & digests (`check_sources.py`):**
  - Patch: [notify-barrier-acquire.patch](notify-barrier-acquire.patch) against pinned `9ba8a605`
    `intranode/dispatch.py` — SHA-256 `de91769e064af4d461a89f97db0f2182564d5c09b34af5aae048845b468f5bea`.
  - Patched `intranode/dispatch.py` (adds explicit `T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")` + `T.sync_threads()` after `T.barrier_blocks` exit at `DD:70`, `DD:99`, and `DD:208`) — SHA-256 `8fa323d155998722f95ebb938d72234ddc8d74f12c1ba95a3000b981d4bb8edb`.

1. **Repaired `T.barrier_blocks` exit acquire vs unrepaired `.plain` exit (`DD:70, 99, 208`):**
   - `repairedBarrierBlocks_lower_eq` lowers the repaired barrier-exit acquire to
     `.barrier (.atomic .sys .release) (.atomic .sys .acquire)`.
   - `repaired_barrier_blocks_syncEdge` proves a positive cross-rank `SyncEdge` (contrasted with
     unrepaired `.plain` exit having no `RoundEdge` in `unrepaired_barrier_blocks_no_roundEdge`
     and `unrepaired_vs_repaired_barrier_blocks`).
   - For every `0 < numRanks`, `repairedK23_barrier1_matches_lower` (`DD:70`, epoch 1),
     `repairedK23_barrier2_matches_lower` (`DD:99`, epoch 2), `repairedK24_barrier_matches_lower`
     (`DD:208`, epoch 1), and `repairedK27_barrier_matches_lower` (`DC:39`, epoch 1 in
     `NotifyCombineContract.lean`) prove that `repairedBarrierBlocksLower` returns the exact
     `.bump`/`.wait` event pair emitted by `repairedK23Launch`, `repairedK24Launch`, and
     `repairedK27Launch` at each repaired barrier site.
2. **Repaired K23 (`notify_dispatch_main`, `DD:37–120`):**
   - `repairedK23_correct` bundles unconditional `SoundLaunch`, `DRF`, `¬ Fault`,
     `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against `AfterNotifyDispatchState`
     (using the verbatim `#2613` `ParametricRing.lean:352–374` address formulas `startOff`,
     `endOff`, `headAddr`, `tailAddr`, `rankPrefixAddr`, `RingChannelZero`, and block expert
     ownership `ownsExpert` / `endOffset`), and cross-rank `HB` visibility
     (`repairedK23_cross_rank_hb`).
   - Negative controls: `neg_k23_droppedExitAcquire_not_drf` (dropping only the exit acquire
     breaks cross-rank `DRF` for every `2 ≤ numRanks`, where K23's post-`DD:70` read
     `readPrefix` is a real source read) and `neg_k23_nonSymmetric_fault` (`symmetric := false`
     causes an S4 `Fault`, `¬ Safe`).
   - Satisfiability witness: `repairedK23_premises_satisfiable`.
3. **Repaired K24 (`cached_notify_dispatch_main`, `DD:192–210`):**
   - `repairedK24_correct` bundles unconditional `SoundLaunch`, `DRF`, `¬ Fault`,
     `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against the one-state
     cached-values predicate `AfterNotifyCachedDispatchState` (aligned with `#2613`'s
     `AfterNotifyCachedDispatchState` shape, using verbatim `recvTopkIdxAddr` /
     `recvTopkWeightAddr` with `Nat.pair row j`) together with the two-state frame
     `AfterNotifyCachedDispatchFrame` (`repairedK24_implementsAll_frame`, `repairedK24_frame`,
     re-zeroing dirty channel control words while preserving cached `rank_prefix_matrix`,
     `recv_topk_idx`, and `recv_topk_weights`), and cross-rank `HB` visibility
     (`repairedK24_cross_rank_hb`).
   - Negative controls: `neg_k24_droppedExitAcquire_no_cross_rank_hb` (`¬ HB` across distinct
     ranks) and `neg_k24_droppedExitAcquire_not_drf` (`¬ DRF` on `k24PeerProbeLaunch` for every
     `2 ≤ numRanks`). Note that `neg_k24_droppedExitAcquire_not_drf` is proved on
     `k24PeerProbeLaunch`, which appends a post-barrier peer load not present in K24 itself
     (representing the consumer in the next kernel); without that probe harness, K24 touches
     only own-rank cells, so within isolated K24 the barrier-exit repair matters only through
     that consumer harness — in contrast to K23's `neg_k23_droppedExitAcquire_not_drf`, whose
     post-`DD:70` read (`readPrefix`) is a real source read.
   - Satisfiability witness: `repairedK24_premises_satisfiable` (starting from dirty non-zero
     channel control words `42` and discharging `AfterNotifyCachedDispatchState`).
4. **K25/K26 `send_head` writer (`DD:347–349`, `DD:616`, `DD:841`):**
   - `k25SendHeadPass_spec` and `k25SendHeadPass_postDispatch` prove by induction on token index
     `t` the exact one-channel identity `tail = pos R s d t`, modelling EVERY `(s, t, d)` store
     of `T.if_then_else(is_token_in_rank[...], cached_channel_tail_idx, -1)` — writing
     `(pos R s d t : Int)` on routed tokens and `(-1 : Int)` on unrouted tokens
     (`PostDispatchSendHead R`, with no negative-init premise).
   - `k25SendHead_correct` packages this as a full S4 bundle (`SoundLaunch`, `DRF`, `¬ Fault`,
     `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against
     `PostDispatchSendHeadState` + `k25SendHead_frame` preserving all non-`send_head` cells)
     from ANY initial state `σ₀` with `σ₀.numRanks = numRanks` (no `InitSendHeadNeg` premise;
     matches `torch.empty` at `DD:841`).
   - Satisfiability witness: `k25SendHead_premises_satisfiable` (starting from garbage `999` in
     every `send_head` cell).

### Fixed in This Model & Source-Link Disclosure (`#2599`, `#2610`)

- **Fixed in this model (`NotifyRepairContract.lean`):**
  - Single-channel (`num_sms = 2`, 1 channel) K23/K24/K25-`send_head` geometry; per-rank notify
    agent `notifyAgent r` (`gridRank := 1`, pid `[0]`) and per-`(s, d)` warp-group agent
    `sendHeadGroup s d` (`gridRank := 1`, pid `[0]`), with singleton event groups (`t = []`).
  - `T.barrier_blocks` exit acquire is modeled directly as a rendezvous `.wait` with mode
    `.atomic .sys .acquire` on `notifyBarrierCounter` (counter id `2`), paired with entry arrival
    `.atomic .sys .release` (`RoundEdge` under `SoundLaunch.no_lag`). The per-thread acquire load
    (`T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")`) and following
    `T.sync_threads()` in `notify-barrier-acquire.patch` are folded into one CTA-level acquire
    wait (A5(a) granularity); this folding is not proved and is part of the `#2610` source-link
    gap.
  - Channel offsets and `rank_prefix_matrix` cells hold exact `Nat` values; `send_head` cells
    hold exact `Int` values (`MemCell.of .int`).
  - Intra-CTA thread coordination (`T.sync_blocks`, warp-level prefix scan) is abstracted into
    one sequential `notifyAgent r` per rank; K25/K26's payload/ring transfer is factored into
    `DispatchContract.lean` / `#2613`, while `k25SendHeadLaunch` isolates the `send_head` writes
    that discharge `#2607`'s `AfterNotify` requirement.
  - **Direct `#2613` premise discharge (item 2.3 + item 2.4 both complete):**
    `NotifyRepairContract.lean` imports `ParametricDispatchContract.lean` and
    `CachedDispatchContract.lean` directly, proves `count_dispatchParams_eq_routeLen`,
    `prefixSum_dispatchParams_eq_startOffset`, and `endOffset_dispatchParams_eq_endOffset`, and
    directly discharges `#2613`'s `Parametric.AfterNotifyDispatchState P`
    (`repairedK23_discharges_parametricDispatch`, `repairedK23_parametricDispatch_correct`) and
    `Parametric.AfterNotifyCachedDispatchState P`
    (`repairedK24_discharges_parametricCachedDispatch`,
    `repairedK24_parametricCachedDispatch_correct`, and K25 → repaired K24 → K26 handoff
    `k25_then_repairedK24_discharges_parametricCachedDispatch`,
    `k25_then_repairedK24_parametricCachedDispatch_correct`, witnessed non-vacuously by
    `repairedK23_repairedK24_parametric_premises_satisfiable`). Together with
    `NotifyCombineContract.k25_then_repairedK27_parametricCombine_correct` (item 2.4 `#2607`),
    both `#2613` and `#2607` after-notify premises are directly discharged and dropped.
- **No proved link to pinned source / `#2610`:** There is no machine-checked translation or
  front-end admission proof linking the hand-written Lean models in `NotifyRepairContract.lean`
  to the pinned TileScale Python/CUDA source (`9ba8a605` or the `notify-barrier-acquire.patch`
  variant); front-end admission (`#1606` / `#2610`) remains outside this module. Every public
  theorem in `NotifyRepairContract.lean` is checked in `Client.lean` with `#axiomsClean` and
  `#print_trust_assumptions: none`.
