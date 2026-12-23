# DeepEP v1 Intranode Port (TileScale `9ba8a605`): Part 2 — Layout (K22), Notify Combine (K27), Combine (K28), and `moeCombine_of_moeDispatch` Link

- **Ticket:** VeriInfra-Lab/VeriTile-2 `#179` (Part 2, `[K-D.14]`).
- **Library:** `TileScaleDeepEPV1Combine` (`bench/tilelang/deepep_v1_combine/`).
- **Status:** Unconditional kernel-checked primitive lowerings, `SyncEdge` controls, `SoundLaunch`,
  `ReduceSound`, `DRF`, `¬ Fault`, `Safe`, `ImplementsAll` (directly connecting the S4 final state
  `combineOfState f.mem` to signed `moeCombine twoRankOrder twoRankBack`), `Completes`,
  `CanCompleteFromEveryPrefix`, `moeCombine_of_moeDispatch` round-trip, exact IEEE BF16 / FP32
  witness, and six single-change negative controls on the full 7-agent singleton-event launch
  (three dropped-wait corrupt-run controls, one non-symmetric heap fault control, and two
  memory-mode `¬ DRF` controls for unmodified G2(a) and G3; zero `#guard`-conditional all-runs
  claims; single-channel `Explore` `#guard`s in `Client.lean` are optional compiled `#guard`
  sanity checks only).

## 1. Source Pin, Hand-Written Transcription Notice (`#1606`), and A6/A10 Prose Bridge

- **TileScale port pin:** `9ba8a605d347f600a95d0275e2639cb00122c084` (branch `wt/deepep-internode`),
  directory `examples/distributed/deepseek_deepep/intranode/`.
- **DeepEP v1 reference pin:** `b57e5e212ab75350f53c72064333e4fe1076b1da` /
  `567632dd59810d77b3cc05553df953cc0f779799` (identical `layout.cu` and `intranode.cu`,
  [DeepEPInventory.md](../../../documents/dist/DeepEPInventory.md)).
- **Hand-written transcription disclosure (`#1606`):** TileScale front-end admission (`#1606`)
  landed on 2026-12-20 via #2375 (`71e71457` surface), but lowering an admitted program to a
  `Dist.Launch` is not implemented. Therefore `Kernels.lean` and `CombineContract.lean` use a **hand-written Lean
  transcription** verified by [check_sources.py](check_sources.py) against the pinned `9ba8a605`
  artifacts committed in this repository.
- **Source-reading bridge (prose only; not Lean hypotheses):**
  - At the `9ba8a605` pin, `T.wait_ge` and `T.wait_ne` omit explicit scope and semantics strings
    in source (`tilelang/language/distributed/common.py:135–142`); reading them as `"sys"`,
    `"acquire"` rests on **A6** in prose.
  - The §5.5 TileScale rows in `VeriTile.Dist.Event.Instances` (`Rows.TileScale.*`) and their
    documentation evidence come from TileScale `main` (`71e71457`); applying those `71e71457`
    rows to the `9ba8a605` DeepEP v1 port rests on **A10** (`deepep_v1_calls_read_by_main_rows`)
    in prose only. A10 is not a Lean hypothesis here, so `#print_trust_assumptions` does not list it.
  - Block-scoped CTA release/acquire on `shared_channel_tail_idx`, `warp_channel_head_idx`, and
    `warp_retired` in K28 (`#636` variant) rests on **A11** (`deepep_v1_cta_scope_is_block`).

| Pinned artifact | SHA-256 |
| --- | --- |
| `intranode/get_dispatch_layout.py` (original, [source-sha256.json](../../../experiments/interp_gpu/deepep_v1/source-sha256.json)) | `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd` |
| `intranode/combine.py` (original, [source-sha256.json](../../../experiments/interp_gpu/deepep_v1/source-sha256.json)) | `3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768` |
| `intranode/combine.py` (`deepep-v1-variant-intranode-001`, G2(a) [dispatch-release.patch](../../../experiments/interp_gpu/deepep_v1/dispatch-release.patch)) | `1119b0f643bc667f026ad56290f56b944940ac44d74ac46996da653dba615df9` |
| `intranode/combine.py` (`deepep-v1-variant-intranode-002`, G2(a) + G3 [combine-cta.patch](../../../experiments/interp_gpu/deepep_v1/combine-cta.patch)) | `83efd6d7c0077b1bf77025326c9ad91e356448b7a85a8b772011e7108a91067a` |
| Compiled device CUDA ([combine-cta.cu](../../../experiments/interp_gpu/deepep_v1/combine-cta.cu), [CombineVariant.md](../../../experiments/interp_gpu/deepep_v1/CombineVariant.md)) | `efd51079bc674e76309fde260b6e8a1d11bad122e057cad72cec023de283460f` |

## 2. Stated Boundaries: K22 (`DL:78–154`) and K27 (`DC:25–71`, E-TS19)

No proof in `TileScaleDeepEPV1Combine` depends on `T.barrier_blocks` exit acquire (E-TS19,
owner list 46 item 5) or on an assumed implicit intra-CTA barrier in K22:

1. **K22 (`get_dispatch_layout_main`, `DL:78–154`):** `K22LayoutBoundary`, `k22Boundary`,
   `k22_emits_no_dist_events`, and `k22_unestablished_intra_cta_order` are **boundary records
   (fields set by hand; no source reading is checked)** — they are **not** formal evidence for
   K22. They record the prose boundary from
   [DeepEPInventory.md](../../../documents/dist/DeepEPInventory.md) §4.2 and
   [EventControlFlow.md](../../../documents/dist/EventControlFlow.md) §1.1, §4.2 that K22 emits no
   distributed synchronization events and that its 256 threads write rows of CTA-shared
   `tokens_per_expert_per_thread` and `tokens_per_rank_per_thread` (`DL:88–108`) and then read
   every row (`DL:119–152`) with **no barrier call in source** (unestablished intra-CTA order **U**).
2. **K27 (`cached_notify_combine_main`, `DC:25–71`):** Calls `T.sync_blocks` (`DC:36`) and
   `T.barrier_blocks` (`DC:39`) plus local `T.ld(..., nc=True)` (`DC:56`). Per
   [PrimitiveSources.md](../../../documents/dist/PrimitiveSources.md) (E-TS7, E-TS8, E-TS19) and
   [TileScaleSubset.md](../../../documents/dist/TileScaleSubset.md), `T.barrier_blocks` lowers to
   a `.atomic .sys .release` entry arrival and a **`.plain` (no acquire) exit wait**
   (`dc39_barrier_blocks_lower`), and both `barrier_blocks` and `sync_blocks` sit in
   `Scale.Comm.noCounterpart` (`k27_barrier_blocks_in_noCounterpart`,
   `k27_sync_blocks_in_noCounterpart`). Negative controls
   `k27_barrier_blocks_no_exit_acquire_syncEdge` and `k27_sync_blocks_no_syncEdge` prove that
   neither forms a `SyncEdge`. The K28 combine witness therefore records the assumed post-K27
   setup in `PostK27Boundary`, `initialPostK27Boundary`, and
   `initialCombineState_satisfies_postK27Boundary` as **boundary records (fields set by hand; no
   source reading is checked)** — **not** evidence for K27. In particular,
   `PostK27Boundary.dispatchOutputsVisible` (`MoEDispatch twoRankRouting twoRankRows twoRankTokens
   twoRankRecv`) is a statement about the specification tensor `twoRankRecv`, not about S4 memory.

## 3. G2(a) and G3 (`#636`) Findings, Repairs, and Source Correspondence (`DL:78–154`, `DC:25–352`)

- **G2(a) (`DC:265`, [dispatch-release.patch](../../../experiments/interp_gpu/deepep_v1/dispatch-release.patch)):**
  Unmodified K28 stores `channel_head_idx` with `sem="relaxed", scope="sys"`, which has no
  release side and forms no `SyncEdge` with the peer sender's `DC:175` `T.wait_ge`
  (`k28_g2a_unmodified_head_relaxed_no_syncEdge`). Upgrading `DC:265` to `sem="release", scope="sys"`
  (also present upstream in `intranode.cu:870`) establishes the cross-rank `SyncEdge`
  (`k28_channel_head_g2a_repaired_syncEdge`).
- **G3 (`#636`, `DC:230, 232, 247, 255, 261, 262, 284, 286, 343–345, 350`,
  [combine-cta.patch](../../../experiments/interp_gpu/deepep_v1/combine-cta.patch), A11):**
  Unmodified K28 accesses `warp_retired` and `warp_channel_head_idx` from different warps of the
  receiver CTA with ordinary plain loads/stores and no barrier after `DC:237`. Under W1/I1,
  plain/relaxed CTA accesses form no `SyncEdge` and directly `Conflict`
  (`k28_unmodified_g3_cta_plain_and_relaxed_lower`,
  `k28_g3_unmodified_plain_shared_no_syncEdge_and_conflict`). Widening `warp_retired` to `int32`
  and using CTA/block-scoped release/acquire under A11 (`Scale.Mem.lower .deepEPIntranode9ba8a605`)
  establishes intra-CTA `SyncEdge`s on all three shared arrays (`k28_shared_tail_cta_syncEdge`,
  `k28_warp_head_cta_syncEdge`, `k28_warp_retired_cta_syncEdge`), while failing across distinct
  CTAs (`k28_cta_no_syncEdge_across_ctas`) and outside the DeepEP pin
  (`a11_cta_scope_restricted_to_deepep_pin`).

| Source lines (`DL` / `DC`) | Kernel & operation | Lean theorem (`Kernels.lean`) | S2 event / mode |
| --- | --- | --- | --- |
| `DL:78–154` | K22 `get_dispatch_layout_main` (no barrier between `88–108` and `119–152`) | `K22LayoutBoundary`, `k22_emits_no_dist_events`, `k22_unestablished_intra_cta_order` | Boundary record (fields set by hand; no source reading is checked; not evidence for K22) |
| `DC:36` | K27 `T.sync_blocks(barrier_signal)` | `dc36_sync_blocks_lower`, `k27_sync_blocks_no_syncEdge` | Rendezvous `.plain` / `.plain` (stated boundary) |
| `DC:39` | K27 `T.barrier_blocks(barrier_signal)` | `dc39_barrier_blocks_lower`, `k27_barrier_blocks_no_exit_acquire_syncEdge` | Rendezvous `.atomic .sys .release` / `.plain` (E-TS19 stated boundary) |
| `DC:56` | K27 `T.ld(send_head[...], nc=True)` | `dc56_send_head_ld_nc_lower` | `.access .load p .plain` (W1) |
| `DC:175–179` | K28 sender `T.wait_ge(channel_head_idx, ..., peer=send_rank_id)` | `dc175_wait_ge_head_lower` | `.wait (.word p) .ge v (.atomic .sys .acquire)` (A6/A10) |
| `DC:189–196` | K28 sender `T.put_warp(..., dst_pe=send_rank_id)` | `dc189_put_warp_lower` | Plain per-lane load+store pairs (W1) |
| `DC:201–210` | K28 sender `src_idx`/`topk_weights` `ld(nc=True)` & remote `st` | `dc201_src_idx_ld_nc_lower` .. `dc208_channel_topk_weights_st_lower` | `.plain` loads/stores (W1) |
| `DC:218–224` | K28 sender `T.st(channel_tail_idx, scope="sys", sem="release")` | `dc218_channel_tail_st_release_lower`, `k28_channel_tail_sys_syncEdge` | `.access .store p (.atomic .sys .release)` |
| `DC:230, 232` | K28 receiver shared init (`warp_retired`, `warp_channel_head_idx`) | `dc230_232_shared_init_lower` | `.access .store p .plain` (ordered by `DC:237` barrier) |
| `DC:247, 261` | K28 warp 0 `T.ld(warp_retired[i], sem="acquire", scope="cta")` | `dc247_warp_retired_ld_cta_acquire_lower`, `dc261_warp_retired_ld_cta_acquire_lower` | `.access .load p (.atomic .cta .acquire)` (G3 `#636`, A11) |
| `DC:253` | K28 warp 0 `T.ld(channel_tail_idx, sem="acquire", scope="sys")` | `dc253_channel_tail_ld_sys_acquire_lower` | `.access .load p (.atomic .sys .acquire)` |
| `DC:255` | K28 warp 0 `T.st(shared_channel_tail_idx, sem="release", scope="cta")` | `dc255_shared_tail_st_cta_release_lower`, `k28_shared_tail_cta_syncEdge` | `.access .store p (.atomic .cta .release)` (A11) |
| `DC:262` | K28 warp 0 `T.ld(warp_channel_head_idx, sem="acquire", scope="cta")` | `dc262_warp_head_ld_cta_acquire_lower` | `.access .load p (.atomic .cta .acquire)` (G3 `#636`, A11) |
| `DC:265` | K28 warp 0 `T.st(channel_head_idx, sem="release", scope="sys")` (repaired) | `dc265_channel_head_st_sys_release_lower`, `k28_channel_head_g2a_repaired_syncEdge` | `.access .store p (.atomic .sys .release)` (G2(a) repair) |
| `DC:265` (orig) | Unmodified `sem="relaxed", scope="sys"` | `dc265_unmodified_channel_head_st_sys_relaxed_lower`, `k28_g2a_unmodified_head_relaxed_no_syncEdge` | `.atomic .sys .relaxed` (negative control: `¬ SyncEdge`) |
| `DC:281, 312, 333` | K28 reduction warps `T.ld(..., nc=True)` | `dc281_send_head_ld_nc_lower`, `dc312_channel_x_ld_nc_lower`, `dc333_channel_weights_ld_nc_lower` | `.access .load p .plain` (W1) |
| `DC:284, 286` | K28 reduction warps `T.ld(shared_channel_tail_idx, sem="acquire", scope="cta")` | `dc284_286_shared_tail_ld_cta_acquire_lower` | `.access .load p (.atomic .cta .acquire)` (A11) |
| `DC:343–345` | K28 reduction warps `T.st(warp_channel_head_idx, sem="release", scope="cta")` | `dc343_345_warp_head_st_cta_release_lower`, `k28_warp_head_cta_syncEdge` | `.access .store p (.atomic .cta .release)` (G3 `#636`, A11) |
| `DC:350` | K28 reduction warps `T.st(warp_retired, 1, sem="release", scope="cta")` | `dc350_warp_retired_st_cta_release_lower`, `k28_warp_retired_cta_syncEdge` | `.access .store p (.atomic .cta .release)` (G3 `#636`, A11) |

- **Third repair: coherent loads of peer-written buffers (`DC:312–316` and `DC:333–337`, owner list 72 item 2.2):**
  The original K28 reads `channel_x_buffers` (filled by the peer's `T.put_warp` at `DC:189`) and
  `channel_topk_weights_buffers` (filled by the peer's `T.st` at `DC:208`) with
  `T.ld(..., nc=True)`. The TileScale documentation at `71e71457` (`comm.py:80–85`, applied to this
  pin through A10) says that `nc=True` lowers to `ld.global.nc` and must not be used on memory a
  peer may write during the kernel. Under E-TS5 (#1606 1A, unchanged) the front end refuses such reads; these kernels are not yet quoted through it (#2582).
  The repaired version drops `nc=True` at both calls. [NcRepair.lean](NcRepair.lean) proves that
  both forms lower to the same plain load (`nc_ld_lower_eq_coherent_ld_lower`,
  `dc312_channel_x_ld_coherent_lower`, `dc333_channel_weights_ld_coherent_lower`) and that this is
  the `DC:312` load of the repaired S4 launch (`repaired_dc312_load_is_coherent_lower`). So every
  theorem on `twoRankCombineLaunch repairedVariant` applies to the third-repaired source
  unchanged. `DC:333` has no event in that launch, and the equality is a model limitation: the
  model reads `nc=True` as a coherent plain load (W1). The model therefore cannot distinguish the original from the repaired load: it lowers `nc=True` as the coherent load (W1), so every model theorem above holds for both versions, and only the E-TS5 admission refusal separates them. `DC:56`, `DC:201`, `DC:207` and `DC:281`
  read buffers that no peer writes during the kernel and stay as they are.
- **Finding candidate (class to be decided by the owner, not counted):** the original reads
  peer-written buffers with `nc=True`, contrary to the documented restriction. This claims
  nothing about the hardware outcome.

## 4. Two-Rank Combine Witness (`SoundLaunch` + Unconditional Kernel Proofs) & `moeCombine_of_moeDispatch` Link

`Kernels.lean` instantiates the signed specification theorem `VeriTile.Dist.moeCombine_of_moeDispatch`
([MoE.lean](../../../VeriTile/Dist/Spec/MoE.lean)) on a concrete two-rank (`WORLD_SIZE = 2`,
2 tokens per rank) routing with exact IEEE BF16 encodings and FP32 accumulation (`twoRankCombine_bf16_exact`,
kernel-checked via `decide +kernel`):

| Source `(s, t)` | Input token (`bf16`) | Routed ranks `dest s t` | Gate weights (`bf16`) | Post-expert rows (`d ↦ val`) | Rewritten `send_head[t, 0..1]` | `moeCombine` / `recv_x` (`bf16`) |
| --- | --- | --- | --- | --- | --- | --- |
| `(0, 0)` | `4` | `{0, 1}` | `0 ↦ 1/4`, `1 ↦ 3/4` | `0 ↦ 1`, `1 ↦ 3` | `[0, 0]` | `1 + 3 = 4` |
| `(0, 1)` | `10` | `{1}` | `1 ↦ 1/2` | `1 ↦ 5` | `[-2, 1]` | `5` |
| `(1, 0)` | `8` | `{0, 1}` | `0 ↦ 1/4`, `1 ↦ 3/4` | `0 ↦ 2`, `1 ↦ 6` | `[0, 0]` | `2 + 6 = 8` |
| `(1, 1)` | `12` | `{1}` | `1 ↦ 1/2` | `1 ↦ 6` | `[-2, 1]` | `6` |

In [CombineContract.lean](CombineContract.lean), `twoRankCombineLaunch` (`reach := .global`,
`gridRank := 1`, singleton event groups, zero new `CountingEdge`s, zero new `.atomic .sys`
transfer sites) runs all 7 concurrent warp-group agents across both ranks, reusing Rank 0's
1-slot `channel_x_buffers` ring across tokens `(0, 0)` (`3`) and `(0, 1)` (`5`):

- **Kernel-checked `SoundLaunch` & `ReduceSound`:** `combineSoundLaunch v` and
  `combineReduceSound v` hold for every `v : CombineVariant` (singleton event groups `CASGroup h []`,
  `gridRank _ = 1` matching 1-element `pid`s `[0]`/`[1]`, no thread ownership conflicts, empty
  barrier roster).
- **Kernel-checked two-rank completing run & S4-state `moeCombine` link:**
  `combineOfState` reads the four `recv_x` cells out of an S4 `DistState`, and
  `expectedCombineObs_implies_moeCombine` proves that `observe combineObs f = expectedCombineObs`
  implies `combineOfState f.mem = moeCombine twoRankOrder twoRankBack` (via signed
  `twoRankCombine_roundtrip_moeCombine_of_moeDispatch`). `twoRankCombine_completes_witness`
  replays the 83-move singleton-event schedule `repairedCompleteSchedule` via `decide +kernel`,
  reaching `Complete` with `observe combineObs f = expectedCombineObs` (`out0_0 = 4, out0_1 = 5,
  out1_0 = 8, out1_1 = 6, head0 = 2, tail0 = 2, head1 = 1, tail1 = 1`) and
  `combineOfState f.mem = moeCombine twoRankOrder twoRankBack`.
- **Unconditional kernel-checked all-runs, safety, DRF, and liveness proofs ([Proofs.lean](Proofs.lean)):**
  Directly in the Lean kernel (zero `#guard`-conditional hypotheses) on the full 7-agent
  singleton-event launch `twoRankCombineLaunch repairedVariant`:
  - `twoRankCombine_drf` (`DRF`) and `twoRankCombine_noFault` (`¬ Fault`), combined in
    `twoRankCombine_safe` (`Safe`);
  - `twoRankCombine_all_complete_runs_unconditional` and `twoRankCombine_implementsAll`
    (`ImplementsAll`, every reachable `Complete` state observes `expectedCombineObs` and satisfies
    `combineOfState f.mem = moeCombine twoRankOrder twoRankBack`);
  - `twoRankCombine_completes` (`Completes`) and `twoRankCombine_canCompleteFromEveryPrefix`
    (`CanCompleteFromEveryPrefix`, every reachable finite prefix admits a finite completion).
- **Optional compiled `#guard` explorer sanity checks ([Client.lean](Client.lean)):** Because
  `VeriTile.Dist.Explore` performs unmemoized DFS, `Client.lean` runs compiled `#guard` sanity
  checks (`fuel = 100`, `truncated = false`) on each single-channel slice
  (`ringReuseChannelVariant`, `peerRank1ChannelVariant`) and on the four behavioral/fault
  single-change negative controls; no theorem depends on these `#guard`s.
- **Six single-change negative controls (all kernel-checked on the full 7-agent launch; controls
  1–4 also `#guard`-checked in [Client.lean](Client.lean)):**
  1. `droppedCtaSharedSyncVariant` / `droppedCtaSharedSync_corrupt_witness` (**dropped-wait
     control**: drop `recvW0_0`'s waits on `warp_retired` and `warp_channel_head_idx` before
     token-0 head advance → slot overwrite `out0_0 = 6 ≠ 4`; does not model unmodified G3
     plain memory-mode code);
  2. `droppedRoomWaitVariant` / `droppedRoomWait_corrupt_witness` (**dropped-wait control**: drop
     `sender1`'s `DC:175` `wait_ge (channelHead 0) >= 1` room wait on 1-slot ring reuse → slot
     overwrite `out0_0 = 6 ≠ 4`; does not model unmodified G2(a) relaxed memory-mode code);
  3. `droppedTailAcquireVariant` / `droppedTailAcquire_corrupt_witness` (**dropped-wait control**:
     drop `recvW0_0`'s `DC:253` wait on `channel_tail_idx` → stale sentinel read
     `out0_0 = 100 ≠ 4`);
  4. `nonSymmetricVariant` / `nonSymmetric_no_complete_runs` (heap fault control:
     `symmetric := false` → symmetric heap fault, kernel-proved 0 complete runs);
  5. `unrepairedHeadModeVariant` / `unrepairedHeadMode_not_drf` (**G2(a) single-change memory-mode
     control**: `headStoreRelaxed := true`, changing ONLY `DC:265` `recvW0_0`'s store to
     `channelHead 0` from `.atomic .sys .release` to `.atomic .sys .relaxed` → kernel-proved
     `¬ DRF` on the full 7-agent launch via a concrete cross-rank `DataRace` on `channelSlot 0`
     between `recvW1_0`'s plain load and `sender1`'s plain slot-reuse store of `5`);
  6. `unrepairedCtaSharedModeVariant` / `unrepairedCtaSharedMode_not_drf` (**G3 `#636`
     single-change memory-mode control**: `ctaSharedPlain := true`, changing ONLY the G3
     shared-array accesses on `warpHead 0` and `warpRetired 0` — `recvW1_0`/`recvW2_0` stores and
     `recvW0_0` waits — from `.atomic .cta .release` / `.atomic .cta .acquire` to `.plain` →
     kernel-proved `¬ DRF` on the full 7-agent launch via a concrete `DataRace` on
     `channelSlot 0` between `recvW1_0`'s plain load and `sender1`'s plain slot-reuse store of `5`).

## 5. Honest Idealizations & Boundaries

- **Hand-written transcription (`#1606` admitted, no lowering):** `Kernels.lean` and `CombineContract.lean` are
  hand-transcribed against the pinned `9ba8a605` metadata checked by `check_sources.py`, not
  automatically elaborated by a TileScale front-end admission pass.
- **Arbitrary-address lowering vs concrete wiring:** `Kernels.lean` proves all `*_lower` lemmas
  for arbitrary `p : Addr` (and arbitrary `srcs dsts : List Addr`), while concrete address wiring
  for the two-rank S4 launch lives in `CombineContract.lean`.
- **Fixed S4 payload and local-contribution constants:** The payload values (`3`, `5`, `2`) and
  local contributions (`1`, `0`, `6`, `6`) are fixed constants of the S4 scripts in
  `CombineContract.lean`, chosen equal to `twoRankBackNat`.
- **`send_head` is never read by the S4 model:** `twoRankSendHead` appears only in the
  hand-populated `PostK27Boundary` boundary record; the S4 agent scripts do not load or branch on
  `send_head`.
- **Hand-fixed token-to-reduction-warp assignment:** Token-to-reduction-warp assignment is fixed
  by hand in the S4 scripts (one token per warp on rank 0 — `recvW1_0` for `(0, 0)`, `recvW2_0`
  for `(0, 1)`; two tokens on one warp on rank 1 — `recvW1_1` for `(1, 0)` and `(1, 1)`).
- **Blocking waits vs source spin loops:** The source spin loops (`T.wait_ge`, `while` polling on
  `channel_tail_idx`, `shared_channel_tail_idx`, `warp_retired`, and `warp_channel_head_idx`) are
  modelled in S4 as blocking `.wait` events.
- **Trivially satisfied initial room waits:** Both senders' first `wait_ge(channel_head, 0)` is
  trivially satisfied against initial `channelHead = 0`.
- **Single-channel ring-slot reuse:** Only channel `1 → 0` (`sender1` → Rank 0's 1-slot
  `channelSlot 0`) reuses a ring slot; channel `0 → 1` sends a single token (`2`).
- **Dropped-wait vs memory-mode negative controls:** `droppedCtaSharedSyncVariant` and
  `droppedRoomWaitVariant` are dropped-wait controls (omitting `recvW0_0`'s shared-array waits and
  `sender1`'s `DC:175` room wait respectively) and do not model the unmodified G3/G2(a)
  memory-mode code; unmodified G2(a) (`sem="relaxed"` at `DC:265`) and G3 (`.plain` on
  `warpHead 0`/`warpRetired 0`) are modelled by the single-change memory-mode `¬ DRF` controls
  `unrepairedHeadModeVariant` and `unrepairedCtaSharedModeVariant`.
- **Kernel-checked proofs vs optional compiled `#guard` sanity checks:** All headline theorems —
  `combineSoundLaunch`, `combineExplorable`, `combineReduceSound`,
  `expectedCombineObs_implies_moeCombine`, `twoRankCombine_completes_witness`,
  `twoRankCombine_drf`, `twoRankCombine_noFault`, `twoRankCombine_safe`,
  `twoRankCombine_all_complete_runs_unconditional`, `twoRankCombine_implementsAll`,
  `twoRankCombine_completes`, `twoRankCombine_canCompleteFromEveryPrefix`, all six single-change
  negative control theorems (`droppedCtaSharedSync_corrupt_witness`,
  `droppedRoomWait_corrupt_witness`, `droppedTailAcquire_corrupt_witness`,
  `nonSymmetric_no_complete_runs`, `unrepairedHeadMode_not_drf`,
  `unrepairedCtaSharedMode_not_drf`), `twoRankCombine_roundtrip_moeCombine_of_moeDispatch`, and
  `twoRankCombine_bf16_exact` — are unconditionally **kernel-checked** (zero `#guard`-conditional
  all-runs claims). The `Explore` `#guard`s in `Client.lean` are optional compiled `#guard` sanity
  checks only.
- **`TargetLedger.md` stated-boundary preservation:** Links to `bench/tilelang/deepep_v1_combine/`
  are added to the Evidence column of rows K22, K27, and K28 in
  [TargetLedger.md](../../../documents/TargetLedger.md), keeping `"Stated boundary. No kernel
  correctness theorem is claimed."` and all Result/Findings counts and frozen/signed tables
  unchanged.
- **Zero trust assumptions & standard axioms only:** Every public theorem in `Kernels.lean`,
  `CombineContract.lean`, `Proofs.lean`, and `Client.lean` passes `#axiomsClean` and
  `#guard_msgs in #print_trust_assumptions` (`none`), with zero `open private` in `Client.lean`.
  Note that **A6**, **A10**, and **A11** are prose readings of the pinned TileScale source, not
  Lean hypotheses, so `#print_trust_assumptions` does not list them.

## 6. Repaired K27 Acquire After `T.barrier_blocks` Exit & Combined K25/K26 → K27 `AfterNotify` Discharge (`#2599`, `NotifyCombineContract.lean`)

`NotifyCombineContract.lean` adds a parametric, fully symbolic S4 contract (arbitrary `numRanks`,
`numTokens`, and `R : MoERouting numRanks numTokens`) for repaired K27 (`cached_notify_combine_main`,
`DC:25–71`, with exit acquire after `T.barrier_blocks` at `DC:39`) and composes it with
`NotifyRepairContract.k25SendHeadLaunch` (`DD:347–349`, `DD:616`, `DD:841`) to discharge `#2607`'s
`AfterNotify` state unconditionally:

- **Repaired source patch & digests (`check_sources.py`):**
  - Patch: [notify-combine-barrier-acquire.patch](notify-combine-barrier-acquire.patch) against
    pinned `9ba8a605` `intranode/combine.py` — SHA-256
    `de9af494b1dee71e0e11e6c257fc3fa443d7bd38689cf2633f07c210b86014ca`.
  - Patched `intranode/combine.py` (adds explicit `T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")` + `T.sync_threads()` after `T.barrier_blocks` exit at `DC:39`) — SHA-256
    `53431e616b5a1afb48890b16d94600d16870bf4496770eb5d80c62bf87a9dd15`.

1. **Exact `#2607` `AfterNotify` interface & symbolic backward scan (`DC:51–69`):**
   - Defines `k27Sentinel := 2 ^ 25`, `k27SendHead R s t d`, `CombineNotifyView`,
     `AfterNotifyCombine`, and `AfterNotifyCombineState` matching `#2607` field-for-field.
   - `k27BackwardScan_correct` proves for arbitrary `R` and any `PostDispatchSendHead R` initial
     table that the backward scan from `t = T - 1` down to `0` (`last_head := 2^25`) produces
     `fun s t d => k27SendHead R s t d`.
   - `k25_then_k27_pure_exact` composes pure `k25SendHeadPass` (from ANY initial `send_head`
     table, no negative-init premise) with `k27BackwardScan` to produce `k27SendHead R` with no
     `PostDispatchSendHead` premise.
2. **Repaired K27 S4 contract (`repairedK27_correct`):**
   - Unconditional kernel-checked `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`,
     `Completes`, `ImplementsAll` against `AfterNotifyCombineState` (zeroing `channel_head_idx`
     and `channel_tail_idx` and computing `send_head = k27SendHead R`), and cross-rank `HB`
     visibility (`repairedK27_cross_rank_hb`).
   - For every `0 < numRanks`, `repairedK27_barrier_matches_lower` (`DC:39`, epoch 1) —
     alongside `repairedK23_barrier1_matches_lower`, `repairedK23_barrier2_matches_lower`, and
     `repairedK24_barrier_matches_lower` in `NotifyRepairContract.lean` — proves that
     `repairedBarrierBlocksLower` returns the exact `.bump`/`.wait` event pair emitted by
     `repairedK27Launch` (`repairedK23Launch`, `repairedK24Launch`).
3. **Combined K25/K26 → repaired K27 unconditional discharge (`#2599`):**
   - `k25_then_repairedK27_discharges_afterNotify` and
     `k25_then_repairedK27_completes_to_afterNotify` compose any complete run of
     `k25SendHeadLaunch` (from ANY initial state `σ₀` with `σ₀.numRanks = numRanks` — no
     `InitSendHeadNeg` premise; matches `torch.empty` at `DD:841`) with any complete run of
     `repairedK27Launch`, proving that the resulting state satisfies `AfterNotifyCombineState` and
     `AfterNotifyCombine` with **no `PostDispatchSendHead` or `InitSendHeadNeg` premise remaining**.
4. **Three single-change negative controls:**
   - **Dropped exit acquire:** `neg_k27_droppedExitAcquire_no_cross_rank_hb` (`¬ HB` across
     distinct ranks) and `neg_k27_droppedExitAcquire_not_drf` (`¬ DRF` on `k27PeerProbeLaunch`
     for every `2 ≤ numRanks`). Note that `neg_k27_droppedExitAcquire_not_drf` is proved on
     `k27PeerProbeLaunch`, which appends a post-barrier peer load not present in K27 itself
     (representing the consumer in the next kernel); without that probe harness, K27 touches
     only own-rank cells, so within isolated K27 the barrier-exit repair matters only through
     that consumer harness — in contrast to K23's `neg_k23_droppedExitAcquire_not_drf`, whose
     post-`DD:70` read (`readPrefix`) is a real source read.
   - **Omitting K25/K26 `send_head` writes:** `neg_k27_without_k25_fails_afterNotify`
     proves that running repaired K27 alone from initial all-negative `send_head` produces
     `-(k27Sentinel : Int) - 1 < 0` on every cell and therefore fails `AfterNotifyCombine` on
     every routed `(s, t, d)` (showing formally that K27 alone cannot discharge `#2607`'s
     `AfterNotify` without K25/K26's routed `send_head` writes).
   - **Dropped backward scan:** `neg_k27_droppedBackwardScan_fails_afterNotify` proves that
     skipping `DC:51–69` fails `AfterNotifyCombine` on any unrouted `(s, t, d)` whose initial
     negative sentinel differs from `k27SendHead R s t d`.
5. **Satisfiability witnesses:** `k25_then_repairedK27_premises_satisfiable` (starting from
   garbage `999` in `send_head`) and `repairedK27_premises_satisfiable`.

### Fixed in This Model, Modelling Deviations & Source-Link Disclosure (`#2599`, `#2610`)

- **Fixed in this model (`NotifyCombineContract.lean`):**
  - Single-channel (`num_sms = 2`, 1 channel) K27 geometry with one `notifyAgent r` per rank
    (`gridRank := 1`, pid `[0]`) and singleton event groups (`t = []`).
  - **Backward-scan CTA placement deviation (`DC:34–69`):** in pinned `combine.py` (`DC:34–69`),
    only CTA `bx == 0` clears `channel_head_idx`/`channel_tail_idx` and executes
    `T.barrier_blocks` (`DC:39`), while the backward scan (`DC:51–69`) runs in CTAs
    `bx = 1..num_channels` which never wait on `DC:39`; in `k27Next`, the backward scan is moved
    into `notifyAgent r` (CTA 0) and placed **before** `DC:39`, so the barrier orders the scan's
    `send_head` writes (which the source does not do).
  - **`DC:56` `nc=True` load modelling (W1):** `DC:56` `T.ld(send_head, nc=True)` is modelled as
    a `.plain` load (W1).
  - `T.barrier_blocks` (`DC:39`) exit acquire is modeled as a rendezvous `.wait` with mode
    `.atomic .sys .acquire` on `notifyBarrierCounter` (counter id `2`), paired with entry arrival
    `.atomic .sys .release`. The per-thread acquire load
    (`T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")`) and following
    `T.sync_threads()` in `notify-combine-barrier-acquire.patch` are folded into one CTA-level
    acquire wait (A5(a) granularity); this folding is not proved and is part of the `#2610`
    source-link gap.
  - Channel `head`/`tail` cells hold exact `Nat` values; `send_head` cells hold exact `Int`
    values (`MemCell.of .int`); the backward scan sentinel is fixed to `k27Sentinel := 2 ^ 25`
    (`DC:51`).
  - Intra-CTA parallelism over peers `d` in `DC:51–69` is serialized per rank inside
    `notifyAgent r` (the per-peer slices `sendHeadAddr numRanks r.val t.val d.val` are
    pairwise disjoint across `d`).
  - Directly imports `#2607`'s merged [Parametric.lean](Parametric.lean) and proves
    `k27SendHead_eq_parametric`, `afterNotifyCombine_to_parametric`, and
    `k25_then_repairedK27_parametricCombine_correct`, discharging and dropping the
    `Parametric.AfterNotify` premise from `Parametric.parametricCombine_correct` directly (with
    no `InitSendHeadNeg` premise).
- **No proved link to pinned source / `#2610`:** There is no machine-checked translation or
  front-end admission proof linking the hand-written Lean models in `NotifyCombineContract.lean`
  to the pinned TileScale Python/CUDA source (`9ba8a605` or the
  `notify-combine-barrier-acquire.patch` variant); front-end admission (`#1606` / `#2610`)
  remains outside this module. Every public theorem in `NotifyCombineContract.lean` is checked
  in `Client.lean` with `#axiomsClean` and `#print_trust_assumptions: none`.
