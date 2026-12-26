# Sign Package: TileLang / TileScale Named Barriers (`#1557`, Owner Decisions (b) + (c))

**Status: SIGN PACKAGE PREPARED — UNSIGNED (ZERO TRACKED `Frozen*.tsv` / `PrimitiveSources.md` / `Assumptions.lean` EDITS APPLIED).**

Base commit: `fork/main` `4fabd044f`. This package implements owner choice **(b)** (Owner List 80 item 2: connect `T.sync_threads(id, n)` following [TileLangNamedBarrier.lean](../../VeriTile/Dist/Event/TileLangNamedBarrier.lean) with explicit premises) and owner choice **(c)** (Owner List 81 item 11: named barrier `id = 0` shares the counter of plain `T.sync_threads()` on signed `blockPhaseId named warps`, leaving signed `#1362` unchanged), adds the additive TileScale cursor connection in [NamedSyncCut.lean](../../VeriTile/TileLang/Scale/NamedSyncCut.lean), computes candidate frozen rows read-only, and verifies all 12 witnesses without modifying any signed or frozen file.

## 要你看的地方 / What to look at

1. **Scope (12 candidate rows, 0 existing diffs):** 7 rows in `TileLangNamedBarrier` (+15 new definitions) and 5 rows in `NamedSyncCut` (+533 newly reachable definitions; **548** total); 503 overlapping frozen definitions checked with **0 changed** and **0 edits** to signed files. **Signing rows 8–12 freezes 533 TileScale `Cursor`/`Exec`/`Ops`/`Expr` definitions for the first time, so any later change to them requires a re-sign.**
2. **Owner decision (c) realized on `blockPhaseId` (plain barrier unchanged) & GPU batch `deepep-namedbar-id-001` PASS:** `namedPhaseObject named warps c 0 = Counter.phase c (blockPhaseId named warps)` (rows 7 and 10), leaving signed `#1362` `blockPhaseId` and `blockPhaseId_ne_cta` untouched. Non-zero `id ∈ named` (`id ≠ 0`) stays on `Counter.phase c id` (disjoint from `blockPhaseId`, rows 4 and 9), and every `id ∈ named` (including `0`) is disjoint from `warpPhaseId named w` for every in-launch warp `w < warps` (row 4). **GPU evidence (`#2919`, batch `deepep-namedbar-id-001`, request commit `95e8bedf7`, `gpu-results` commit `5480b87a5`, judged PASS in `8066764083`):** across all 12 compile-only tests on pinned TileScale `9ba8a605` (`sm_90`, `num_sms = 20`, K25/K26/K28 × `{r2, r4, r8, r8_h7168}`), generated rank-numbered ids are `0..R-1` (`0–1` at `r2`, `0–3` at `r4`, `0–7` at `r8`/`r8_h7168`), with **no collision against compiler-inserted ids `1–2`** (`collisions: []`, `ids_1_2_collision: false`; no `AllReduce`, no constant partial sync, no inline/cutlass barrier, no `bar.arrive`) and **`id0_with_ordinary` empty in all 12 tests**. K25 and K26 emit no `__syncthreads()`, and K28 emits `DC:216` (named `id = 0`, line 122) only in even sender CTAs and `DC:237` (`__syncthreads()`, line 141) only in odd receiver CTAs (`same_id_other_ctas`, `shared_ctas: ""`), so reading (c) is never exercised by two kinds in one CTA in these three kernels at these geometries. Scope limit: compile-only on `sm_90` for these four geometries at `num_sms = 20` (does not cover runtime behavior, other geometries/SM counts, or kernels emitting `AllReduce`/constant partial syncs such as `T.reduce_*`, `T.cumsum`, or `T.gemm`).
3. **Premises (`NamedBarrierReading` vs. A4+A5(b)):** `NamedBarrierReading` holds only `admitted : True` (constructible by `{}`), so **rows 1–5 and 7–11 carry no trust-assumption premise** (printing `none` under `#print_trust_assumptions`); **row 6** carries signed A19 (`tilelang_barrier_phase_reading`); only **row 12** (`namedSyncThreads_round_tileScale`) carries registered opaque **A4** (`sync_threads_group_barrier`) and **A5(b)** (`tilescale_barrier_orders_memory`). For `id = 0`, row 12 bumps the shared plain block counter while `SyncCut.phaseOf p2.names = SyncCut.phaseOf f.names` stays true of the plain per-thread tally.
4. **Owner list 82 item 5 decisions (both answered (a)) and disclosed A4 deviation at `id = 0`:** (i) **Answered (a), owner list 82 item 5:** row 3 keeps `x.barrierId ≠ 0` and signed `Instances.tileNamedBarrier` and A4's "Event interface" sentence in `PrimitiveSources.md` stay unchanged (no edit to A4). **Disclosed deliberate deviation under owner decision (c):** A4's unchanged Event-interface sentence says `Event.bump` and `Event.wait` on `Counter.phase c id`, whereas at `id = 0` this model places the event on the plain barrier's `Counter.phase c (blockPhaseId named warps)` (affecting row 12 `namedSyncThreads_round_tileScale`, whose witness `dd410_round_id0_tileScale` is at `id = 0`, and `namedBarrier_eq_tileScale`). (ii) **Answered (a), owner list 82 item 5:** per-kind tallies `SyncCut.phaseName` and `NamedSyncCut.phaseName 0` stay separate on the shared id-0 counter (`T.sync_threads()` waits for `(k/2 + 1) * threads` and `T.sync_threads(0, n)` waits for `(k/2 + 1) * n`, each on its own per-thread tally), and no completion claim is made for a CTA that uses both (draft limits row in §5 below).
5. **Owner decision on base TileLang A-number:** No new A-number is reserved here; decide whether to sign only TileScale under existing A4+A5(b) or also register a base-TileLang named assumption (proposed §5.10/§7 text in §5 below) if a base TileLang kernel enters scope.
6. **Non-intrusive cursor connection & unmodelled PTX bounds:** `Cursor.resolveCutWithNamed` and `Cursor.cutAfterWithNamed` live in additive `NamedSyncCut.lean`, leaving `Cursor.resolveCut` and `SyncCutMeta.resolveCut_namedSync` (DL-110 refusal) untouched until sign-off; PTX hardware bounds (`barrier_id < 16`, `count % 32 == 0`, per-warp vs. per-thread arrival counting, and multi-round one-sided `named_barrier_arrive` under S4 `RosterDiscipline`) stay outside the S2 guard.
7. **Witnesses & must-fail controls:** 12/12 candidate witnesses pass `check_frozen_witnesses.LEAN` dry-run with **0 errors and 0 new `PROP_PREMISE_EXEMPT` entries** (10 closed 0-Prop-binder witnesses + 2 `[trust-premise]` witnesses sharing registered opaque A19 and A4+A5(b)), including aliasing witnesses `phase_aliasing_id0` and `k28_block_aliases_named_id0`, non-zero disjointness witnesses `phase_non_aliasing_id3` and `k28_block_ne_named_id3`, non-zero `tileNamedBarrier` witnesses at `id = 3`, `arriveOnly_not_safe`, `mismatchId_not_safe`, and 6 cursor refusal controls.
8. **Verification & RED mutation:** All 4 modules build with 0 warnings, all theorems pass `#axiomsClean`, live RED mutation breaking `namedPhaseObject` (`id = 0` → `id = 1`) fails `lake build` (exit 1, reverted), and all targeted static checks pass.

---

## 1. Lean Modules & Changed Files

| File | Role |
| --- | --- |
| [VeriTile/Dist/Event/TileLangNamedBarrier.lean](../../VeriTile/Dist/Event/TileLangNamedBarrier.lean) | S2 reading under owner decision (c): added `namedPhaseObject` mapping `id = 0` to `Counter.phase c (blockPhaseId named warps)` and `id ≠ 0` to `Counter.phase c id`; updated `underReading`, `namedBarrier_eq`, `namedArrive_eq`, `namedBarrier_eq_tileNamedBarrier` (`x.barrierId ≠ 0`), `admitted_phase_disjoint` (`x.barrierId ≠ 0` for block, `w < x.warps` for warps), `namedBarrier_eq_tileScale`; added `namedBarrier_id0_shares_blockBarrier_counter`. |
| [VeriTile/TileLang/Scale/NamedSyncCut.lean](../../VeriTile/TileLang/Scale/NamedSyncCut.lean) | Additive TileScale cursor connection under owner decision (c): added `NamedSyncCut.phaseObject` and `namedHalf_id0_eq_blockPhaseObject`; updated `NamedSyncCut.half` to take `named` and `threads`; updated `namedEvent_eq`, `namedEvent_eq_tileNamedBarrier` (`id ≠ 0`), `blockPhaseObjectWithNamed_ne_named` (`id ≠ 0`), `resolveNamedBarrier_spec`, `namedSyncThreads_round`, and `namedSyncThreads_round_tileScale`. |
| [tests/lean/dist/TileLangNamedBarrierWitness.lean](../../tests/lean/dist/TileLangNamedBarrierWitness.lean) | Updated `parse_and_read_sync_id0`, `parse_and_read_arrive_id0`, `namedArrive_no_wait_id0` to the shared `blockPhaseId` counter; replaced non-aliasing `id = 0` with `phase_aliasing_id0` (Row 7) + `phase_non_aliasing_id3` (Row 4); moved `tileNamedBarrier` witness to `eq_tileNamedBarrier_id3` (Row 3); retained `splitHandoff_*`, `syncHandoff_*`, `arriveOnly_not_safe`, `mismatchId_not_safe`. |
| [tests/lean/TileLangScaleNamedSyncCut.lean](../../tests/lean/TileLangScaleNamedSyncCut.lean) | Updated `namedEvent_k25_id0`, `resolveNamedBarrier_k25_spec`, `dd410_round_id0_tileScale`, `dd410_round_id0_closed`, `k28_block_phase_eq_6`, and the `half` distinctness example to owner decision (c); added `k28_block_aliases_named_id0` (Row 10) and `k28_block_ne_named_id3` (Row 9); moved `namedEvent_eq_tileNamedBarrier_witness` to `id = 3`; retained all 6 must-fail refusal controls. |
| [lakefile.toml](../../lakefile.toml), [library/lakefile.toml](../../library/lakefile.toml), [scripts/local_gate.sh](../../scripts/local_gate.sh) | Registered `tests.lean.TileLangScaleNamedSyncCut` beside `tests.lean.TileLangScaleSyncCut` / `tests.lean.dist.TileLangNamedBarrierWitness`. |
| [documents/dist/TileLangNamedBarrierDraft.md](TileLangNamedBarrierDraft.md) | Top pointer to this sign package. |

Signed/frozen files verified untouched: `documents/dist/FrozenStatements.tsv`, `documents/dist/FrozenDefinitions.tsv`, `documents/dist/FrozenWitnesses.tsv`, `documents/dist/PrimitiveSources.md`, `VeriTile/Dist/Assumptions.lean`, `VeriTile/Dist/Event/TileLangSync.lean`, `VeriTile/Dist/Event/Instances.lean`, `VeriTile/TileLang/Scale/Cursor.lean`, `VeriTile/TileLang/Scale/SyncCut.lean`, `VeriTile/TileLang/Scale/SyncCutMeta.lean`.

---

## 2. Candidate `FrozenStatements.tsv` Rows (12 Rows, Read-Only)

Computed read-only via `check_frozen_statements.elaborate(...)` against `fork/main` `4fabd044f`:

| # | Statement | Module | Candidate SHA-256 | Summary |
| --- | --- | --- | --- | --- |
| 1 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `d6cfaaf44c60038d8275e24df2d665c27a8bfe7274d9d55cc21fc77bce69601b` | Under explicit NamedBarrierReading, T.sync_threads(id, count) for a thread of CTA c with id in named, 0 < count <= threads, 0 < epoch, warps = ceil(threads/32) reads as a CTA release/acquire barrier round on namedPhaseObject named warps c id (sharing blockPhaseId when id = 0) with threshold epoch * count. |
| 2 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `1195c7d383af9ec90dca19b620d250bc5ae0a768018e26fdf4181a374bc310ef` | Under explicit NamedBarrierReading, T.named_barrier_arrive(id, count) for a thread of CTA c with id in named, 0 < count <= threads, warps = ceil(threads/32) reads as a one-sided CTA release bump on namedPhaseObject named warps c id. |
| 3 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `4ef069a0211d5d8b7a636364eaa95bd346bc4570f858adf315566d02e3359dab` | For x.barrierId != 0 under valid guards and a duplicate-free CTA roster of length count containing the issuer, underReading (.namedBarrier ..) equals signed Instances.tileNamedBarrier c id count epoch roster actor. (Answered (a), owner list 82 item 5: row 3 keeps x.barrierId != 0 and signed tileNamedBarrier and A4 Event-interface text stay unchanged.) |
| 4 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `a15802e8542b7669c405ae4be809a98b80293b33f4a030674cb477d0b427caa7` | Every admitted named-barrier call with barrierId != 0 uses a phase counter distinct from blockPhaseId, and every admitted call (including id = 0) uses a counter distinct from warpPhaseId named w for every in-launch warp w < warps. |
| 5 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `52c161f5e14d4a78b2f180e0e2e1f95ec63d110e1b5f72b742cd5ecf78feb6df` | T.named_barrier_arrive emits no wait event and its release-only arrival bump cannot be the acquiring target of any SyncEdge. |
| 6 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `ff635a447ee5ec02cb40a38e8a9637debc6f6184a0721e00e11d8c92d30e621c` | On every SyncOp, at most one of signed TileLangSync.underReading (A19) and TileLangNamedBarrier.underReading returns some. |
| 7 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter` | `VeriTile.Dist.Event.TileLangNamedBarrier` | `ec26c489fce705e0447527f0b74458ce00524e26139e1fd2864cc7035a9d6fc4` | Owner decision (c), event level: when 0 in named, T.sync_threads(0, count) and T.named_barrier_arrive(0, count) operate on the exact same counter as signed TileLangSync.blockBarrier for the same named and warps. |
| 8 | `VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq` | `VeriTile.TileLang.Scale.NamedSyncCut` | `5cddfef16b698fd635f1ef27832274897adad902ff306ea6f3c9082fe5ce2b84` | For a thread of CTA c with id in named and 0 < count <= threads, NamedSyncCut.namedEvent emits NamedSyncCut.half named c threads id count k. |
| 9 | `VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named` | `VeriTile.TileLang.Scale.NamedSyncCut` | `6cd92589993b395ba917b46569a5dff1e6b7b4fd85e6d58d5e76d2188c9fe214` | In a launch declaring named, plain T.sync_threads() on blockPhaseObjectWithNamed never aliases NamedSyncCut.phaseObject for any non-zero id in named (id != 0). |
| 10 | `VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject` | `VeriTile.TileLang.Scale.NamedSyncCut` | `dc5aae59aa99e3e48f153e433b22e208ba007513e5f6cc12627c70946087fd22` | Owner decision (c), cursor level: NamedSyncCut.half for id = 0 emits arrival and return wait on blockPhaseObjectWithNamed named c threads, the same phase counter as plain T.sync_threads(). |
| 11 | `VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec` | `VeriTile.TileLang.Scale.NamedSyncCut` | `72d0b581633d55f8c17b745e3e45dc8240a57df5509b237270d27d4851812b93` | ValidWork: any ok cut of Cursor.resolveNamedBarrier comes from a thread, parses .namedBarrier via Statement.syncOp, evaluates scalar id in named and 0 < count <= threads, emits NamedSyncCut.half named c threads id count k, and continues with namedBarrierNext. |
| 12 | `VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale` | `VeriTile.TileLang.Scale.NamedSyncCut` | `202b56f719cace010a2ca18d6527e4b5ae33d6d12ff1f0ec2b56ee6f2a84e4e3` | WorkRuns (TileScale A4 + A5(b)): under explicit sync_threads_group_barrier and tilescale_barrier_orders_memory, a named T.sync_threads(idExpr, countExpr) cut from even phase 2m emits arrival, runs an empty segment, emits return wait at (m+1)*count, advances to ss at phase 2m+2, and preserves threads, every other named phase, and the plain per-thread tally SyncCut.phaseOf. Disclosed deliberate deviation from A4's unchanged Event-interface sentence under owner decision (c) (owner list 82 item 5 (a)): at id = 0 (including witness dd410_round_id0_tileScale), the emitted arrival and wait lie on blockPhaseObjectWithNamed = Counter.phase c (blockPhaseId named warps), not on Counter.phase c 0. |

### Ready-to-append TSV snippet (not applied)

```tsv
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq	VeriTile.Dist.Event.TileLangNamedBarrier	d6cfaaf44c60038d8275e24df2d665c27a8bfe7274d9d55cc21fc77bce69601b	<owner sign-off date & reference>
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq	VeriTile.Dist.Event.TileLangNamedBarrier	1195c7d383af9ec90dca19b620d250bc5ae0a768018e26fdf4181a374bc310ef	<owner sign-off date & reference>
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier	VeriTile.Dist.Event.TileLangNamedBarrier	4ef069a0211d5d8b7a636364eaa95bd346bc4570f858adf315566d02e3359dab	<owner sign-off date & reference>
VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint	VeriTile.Dist.Event.TileLangNamedBarrier	a15802e8542b7669c405ae4be809a98b80293b33f4a030674cb477d0b427caa7	<owner sign-off date & reference>
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait	VeriTile.Dist.Event.TileLangNamedBarrier	52c161f5e14d4a78b2f180e0e2e1f95ec63d110e1b5f72b742cd5ecf78feb6df	<owner sign-off date & reference>
VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading	VeriTile.Dist.Event.TileLangNamedBarrier	ff635a447ee5ec02cb40a38e8a9637debc6f6184a0721e00e11d8c92d30e621c	<owner sign-off date & reference>
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter	VeriTile.Dist.Event.TileLangNamedBarrier	ec26c489fce705e0447527f0b74458ce00524e26139e1fd2864cc7035a9d6fc4	<owner sign-off date & reference>
VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq	VeriTile.TileLang.Scale.NamedSyncCut	5cddfef16b698fd635f1ef27832274897adad902ff306ea6f3c9082fe5ce2b84	<owner sign-off date & reference>
VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named	VeriTile.TileLang.Scale.NamedSyncCut	6cd92589993b395ba917b46569a5dff1e6b7b4fd85e6d58d5e76d2188c9fe214	<owner sign-off date & reference>
VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject	VeriTile.TileLang.Scale.NamedSyncCut	dc5aae59aa99e3e48f153e433b22e208ba007513e5f6cc12627c70946087fd22	<owner sign-off date & reference>
VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec	VeriTile.TileLang.Scale.NamedSyncCut	72d0b581633d55f8c17b745e3e45dc8240a57df5509b237270d27d4851812b93	<owner sign-off date & reference>
VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale	VeriTile.TileLang.Scale.NamedSyncCut	202b56f719cace010a2ca18d6527e4b5ae33d6d12ff1f0ec2b56ee6f2a84e4e3	<owner sign-off date & reference>
```

---

## 3. Candidate `FrozenWitnesses.tsv` Rows (12 Rows, Dry-Run Verified)

| # | Statement | Witness Theorem | Module | Note |
| --- | --- | --- | --- | --- |
| 1 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync_id0` | `tests.lean.dist.TileLangNamedBarrierWitness` | K25/K26/K28 rank-0 T.sync_threads(0, 32) parsed via Statement.syncOp and read on shared blockPhaseId counter (closed, 0 Prop binders). |
| 2 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_arrive_id0` | `tests.lean.dist.TileLangNamedBarrierWitness` | E-TL6 rank-0 T.named_barrier_arrive(0, 32) parsed via Statement.syncOp and read as release bump on shared blockPhaseId counter (closed, 0 Prop binders). |
| 3 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.eq_tileNamedBarrier_id3` | `tests.lean.dist.TileLangNamedBarrierWitness` | Two-thread CTA roster [prod, cons] on non-zero barrierId = 3 showing underReading agrees with signed Instances.tileNamedBarrier (closed, 0 Prop binders). |
| 4 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_non_aliasing_id3` | `tests.lean.dist.TileLangNamedBarrierWitness` | 128-thread launch with named = [0, 1, 2, 3], warps = 4, non-zero barrierId = 3: distinct from blockPhaseId = 8 and every warpPhaseId w for w < 4 (closed, 0 Prop binders). |
| 5 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.namedArrive_no_wait_id0` | `tests.lean.dist.TileLangNamedBarrierWitness` | T.named_barrier_arrive(0, 32) emits no wait event and cannot be the acquiring target of any SyncEdge (closed, 0 Prop binders). |
| 6 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness` | `tests.lean.dist.TileLangNamedBarrierWitness` | Under shared A19 opaque premise tilelang_barrier_phase_reading, signed TileLangSync.underReading and TileLangNamedBarrier.underReading are disjoint on .namedBarrier. |
| 7 | `VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter` | `VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_aliasing_id0` | `tests.lean.dist.TileLangNamedBarrierWitness` | Owner decision (c) event-level witness: barrierId = 0 shares Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4) with signed TileLangSync.blockBarrier (closed, 0 Prop binders). |
| 8 | `VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq` | `VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_k25_id0` | `tests.lean.TileLangScaleNamedSyncCut` | K25 DD:410 at responsible_rank = 0, count = 32, threads = 128, named = [0, 1, 2, 3]: arrival bump (phase 0) and return wait at 32 (phase 1) on shared blockPhaseObjectWithNamed (closed, 0 Prop binders). |
| 9 | `VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named` | `VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_ne_named_id3` | `tests.lean.TileLangScaleNamedSyncCut` | Non-zero barrierId = 3 in named = [0, 1, 2, 3] at threads = 128 never aliases blockPhaseObjectWithNamed (closed, 0 Prop binders). |
| 10 | `VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject` | `VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_aliases_named_id0` | `tests.lean.TileLangScaleNamedSyncCut` | Owner decision (c) cursor-level model witness: named id = 0 (half) and plain T.sync_threads() (blockEventWithNamed) both emit on blockPhaseObjectWithNamed [0, 1] cta 128 = Counter.phase cta 6 on one CTA (model property; pinned K28 runs DC:216 and DC:237 in disjoint CTAs, closed, 0 Prop binders). |
| 11 | `VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec` | `VeriTile.Tests.TileLangScaleNamedSyncCut.resolveNamedBarrier_k25_spec` | `tests.lean.TileLangScaleNamedSyncCut` | Concrete K25 DD:410 cursor at responsible_rank = 0 witnessing ValidWork extraction via resolveNamedBarrier_spec (closed, 0 Prop binders). |
| 12 | `VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale` | `VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale` | `tests.lean.TileLangScaleNamedSyncCut` | K25 DD:410 at responsible_rank = 0 under shared signed A4 + A5(b) opaque premises: full arrival + empty segment + return round at threshold 32 on shared blockPhaseObjectWithNamed preserving phaseOf 1, threads, and plain tally. |

### Ready-to-append TSV snippet (not applied)

```tsv
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync_id0	tests.lean.dist.TileLangNamedBarrierWitness	K25/K26/K28 rank-0 T.sync_threads(0, 32) parsed via Statement.syncOp and read on shared blockPhaseId counter (closed, 0 Prop binders).
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_arrive_id0	tests.lean.dist.TileLangNamedBarrierWitness	E-TL6 rank-0 T.named_barrier_arrive(0, 32) parsed via Statement.syncOp and read as release bump on shared blockPhaseId counter (closed, 0 Prop binders).
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.eq_tileNamedBarrier_id3	tests.lean.dist.TileLangNamedBarrierWitness	Two-thread CTA roster [prod, cons] on non-zero barrierId = 3 showing underReading agrees with signed Instances.tileNamedBarrier (closed, 0 Prop binders).
VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_non_aliasing_id3	tests.lean.dist.TileLangNamedBarrierWitness	128-thread launch with named = [0, 1, 2, 3], warps = 4, non-zero barrierId = 3: distinct from blockPhaseId = 8 and every warpPhaseId w for w < 4 (closed, 0 Prop binders).
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.namedArrive_no_wait_id0	tests.lean.dist.TileLangNamedBarrierWitness	T.named_barrier_arrive(0, 32) emits no wait event and cannot be the acquiring target of any SyncEdge (closed, 0 Prop binders).
VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness	tests.lean.dist.TileLangNamedBarrierWitness	Under shared A19 opaque premise tilelang_barrier_phase_reading, signed TileLangSync.underReading and TileLangNamedBarrier.underReading are disjoint on .namedBarrier.
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter	VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_aliasing_id0	tests.lean.dist.TileLangNamedBarrierWitness	Owner decision (c) event-level witness: barrierId = 0 shares Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4) with signed TileLangSync.blockBarrier (closed, 0 Prop binders).
VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq	VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_k25_id0	tests.lean.TileLangScaleNamedSyncCut	K25 DD:410 at responsible_rank = 0, count = 32, threads = 128, named = [0, 1, 2, 3]: arrival bump (phase 0) and return wait at 32 (phase 1) on shared blockPhaseObjectWithNamed (closed, 0 Prop binders).
VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named	VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_ne_named_id3	tests.lean.TileLangScaleNamedSyncCut	Non-zero barrierId = 3 in named = [0, 1, 2, 3] at threads = 128 never aliases blockPhaseObjectWithNamed (closed, 0 Prop binders).
VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject	VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_aliases_named_id0	tests.lean.TileLangScaleNamedSyncCut	Owner decision (c) cursor-level model witness: named id = 0 (half) and plain T.sync_threads() (blockEventWithNamed) both emit on blockPhaseObjectWithNamed [0, 1] cta 128 = Counter.phase cta 6 on one CTA (model property; pinned K28 runs DC:216 and DC:237 in disjoint CTAs, closed, 0 Prop binders).
VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec	VeriTile.Tests.TileLangScaleNamedSyncCut.resolveNamedBarrier_k25_spec	tests.lean.TileLangScaleNamedSyncCut	Concrete K25 DD:410 cursor at responsible_rank = 0 witnessing ValidWork extraction via resolveNamedBarrier_spec (closed, 0 Prop binders).
VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale	VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale	tests.lean.TileLangScaleNamedSyncCut	K25 DD:410 at responsible_rank = 0 under shared signed A4 + A5(b) opaque premises: full arrival + empty segment + return round at threshold 32 on shared blockPhaseObjectWithNamed preserving phaseOf 1, threads, and plain tally.
```

---

## 4. Newly Reachable `FrozenDefinitions.tsv` Entries (548 New, 0 Existing Changed)

- **Existing definitions checked (`old_defs ∩ deps`):** `503`
- **Existing definitions changed:** **`0`**
- **Newly reachable definitions (`deps \ old_defs`):** **`548`**
  - Rows 1–7 (`VeriTile.Dist.Event.TileLangNamedBarrier`): **15** newly reachable definitions (`NamedArgs` and its constructor/projections, `NamedBarrierReading` and `.mk`, `namedPhaseObject`, `underReading`, `tileNamedBarrier`, `_private._.0.VeriTile.Dist.Primitive.phaseRound`).
  - Rows 8–12 (`VeriTile.TileLang.Scale.NamedSyncCut`): **533** additional newly reachable definitions (the first-time TileScale `Cursor` / `Exec` / `Ops` / `Scale` / `Expr` closure at `fork/main` `4fabd044f` including F21 `BlocksCut`/`Cursor` word helpers, `NamedSyncCut.phaseObject`/`NamedSyncCut`, `SyncCut`, and registered opaque `Assumption.sync_threads_group_barrier` and `Assumption.tilescale_barrier_orders_memory`).

<details>
<summary>Complete list of all 548 newly reachable candidate <code>FrozenDefinitions.tsv</code> rows (definition &amp; SHA-256)</summary>

```tsv
VeriTile.Dist.Assumption.sync_threads_group_barrier	37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16
VeriTile.Dist.Assumption.tilescale_barrier_orders_memory	37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16
VeriTile.Dist.Frontend.SignalRegion.instDecidableEqReading	76bbe1ea9b550d5b670d64643685dc41b8d8b2adee9cf0830bd7ca075a9ba11d
VeriTile.Dist.Frontend.SignalRegion.instDecidableEqReading.decEq	e92b49f2ec3c0b3e4cb7b3d58d049f30c6b4681ec6a42e6c07243517194604ea
VeriTile.Dist.Primitive.Args	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Args.casReplacement	80e62b8cab6f00bc2c56a3fca93a9b5ef767d3f2805db9e378137376e38a3f56
VeriTile.Dist.Primitive.Args.cells	40e8fa6b0d527af1fa078e3a60dd1506bfe5de702d7bb568a60eacb1657156e4
VeriTile.Dist.Primitive.Args.cmp	321149ec27743e507f99c187db4aae5a1d65711cde992b48c01fb8b28f80c017
VeriTile.Dist.Primitive.Args.cooperative	4a7de40bb7c2f7e36784b01bcb84c9313575e22a7a15749303c96fe4528abfb7
VeriTile.Dist.Primitive.Args.count	bffa51919ba0dd1e1fc29c23878ecc5406ae4682ce73bae58651a5ff896af6bf
VeriTile.Dist.Primitive.Args.cuda	00d9937ca66bcd9155701e33edb6f7c12a67b526b2b66afdca62036cae436365
VeriTile.Dist.Primitive.Args.deliveredTarget	11d5bbe1031c37f25d44fa4b85d3f8cd7c1d414bd787eb4a2f319d86dc6be23c
VeriTile.Dist.Primitive.Args.dst	63a39b9f56c9eb322a4a39119f86b79196a25454d32154da5aa73cf37f5d0d69
VeriTile.Dist.Primitive.Args.epoch	a147d14612485282b78107b91e0c1971bffe13368efc2b43b0e0622fcd1b6cc4
VeriTile.Dist.Primitive.Args.issuer	408e191b0d5d95e5ef521ff336d6497e50327c71ac7084b9c9e7c8c0bfeb5401
VeriTile.Dist.Primitive.Args.key	9758c0e573e427ff901f024e1f6f0b57179ff7447cefd3f7b5d9a052a6702a09
VeriTile.Dist.Primitive.Args.mk	6bef945d1f5088aacb1db35e0057fc24ecdfa128718cd571b37097248d171464
VeriTile.Dist.Primitive.Args.notifyScope	2013af6467889acd7dcba2bae3b671ba42d93eeca6147ff02a8b55269482e707
VeriTile.Dist.Primitive.Args.order	be865c8a93ca4162e61be569e40e6467975a10c95812ed10eedca0c9c552f3c2
VeriTile.Dist.Primitive.Args.reading	5e5e3ca9dfd6e258d1fd2049789f969781a50e4e0a9fef1b399d51243452fd0a
VeriTile.Dist.Primitive.Args.scope	1dc7c91557627832ef56164d7271490ab715c114240834c42cfb166ef0a04da7
VeriTile.Dist.Primitive.Args.signalOp	8cec63eb5e685413d9036592a8bc3955e1e2314530b74d8b81d044da99e09bed
VeriTile.Dist.Primitive.Args.src	412736a0c4ea99739372e9871db8f476129ee45c8ee40e4dcba1ccf64e66eede
VeriTile.Dist.Primitive.Args.symmetric	56d7eff387ad5841ecd198d76d224fe479932e07855e0322e62978f781a66b5b
VeriTile.Dist.Primitive.Args.targetRank	d0f425cde2ffab9eb61bbae5694a67fd1b3af3eaedc250b5c7e13963705fc612
VeriTile.Dist.Primitive.Args.uniformCollective	55fab3ac93f0e98f77f06bd98bd38072f5a56b9b62a258c0600bf35d50ede6ce
VeriTile.Dist.Primitive.Args.value	1a6aa08495407b0095240892df7dd28a417b35982c9db893280f63b7d17f1dd6
VeriTile.Dist.Primitive.Args.word	67602a16e623fc8d6465b3ad463faa2363e4d7e6aba0a0928650c583cdb0bb11
VeriTile.Dist.Primitive.Copy	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Copy.casesOn	a3950cf4572fa365a3b6526b714ba06455916a13b33a6b6472754c9deff5b6ac
VeriTile.Dist.Primitive.Copy.collective	5f06372b8eaf00235f4b4324f05544b369e88930c556c01774830854a7f5fe10
VeriTile.Dist.Primitive.Copy.get	3e3c3d0dbc2f7ba6d9db2ce35fb755c999dd6d2b3f7a2bdb219247140c502445
VeriTile.Dist.Primitive.Copy.localWait	5f06372b8eaf00235f4b4324f05544b369e88930c556c01774830854a7f5fe10
VeriTile.Dist.Primitive.Copy.put	3e3c3d0dbc2f7ba6d9db2ce35fb755c999dd6d2b3f7a2bdb219247140c502445
VeriTile.Dist.Primitive.Copy.rec	f7089286ac32bd51cd162d24f4ec93a15fc2ac201d2aae3583a20b6220e95880
VeriTile.Dist.Primitive.Copy.signal	3e3c3d0dbc2f7ba6d9db2ce35fb755c999dd6d2b3f7a2bdb219247140c502445
VeriTile.Dist.Primitive.Copy.uncompleted	3e3c3d0dbc2f7ba6d9db2ce35fb755c999dd6d2b3f7a2bdb219247140c502445
VeriTile.Dist.Primitive.CudaMode	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.CudaMode.atomic	e0cbd30f509357ff6f1b6835bd3fe44a92a40939b686c0db8bff82c0e04a8a9b
VeriTile.Dist.Primitive.CudaMode.casesOn	477cd5f355a199d589d8f7a5f92e420eed3a799960483c4abbb746141e68c2be
VeriTile.Dist.Primitive.CudaMode.ctorIdx	7d08f5d8ced6b317e18b03ed79b49d05e7dcbe089fb0b768e8e197f6a4cdaa2c
VeriTile.Dist.Primitive.CudaMode.plain	fa505b4643c7663d12ecc6c97037c5020e9fb91619d3901d774f0223310840f1
VeriTile.Dist.Primitive.CudaMode.rec	9a7cc2952f87d9b702031f80752280ab2e71ad09347ee1e5e53bc24132065ede
VeriTile.Dist.Primitive.Instance.casesOn	89285a6aae0282ab5b9bcba9fd7df788e87f8f815a8e72bb970857f541d7b7ac
VeriTile.Dist.Primitive.Instance.ctorIdx	811321d7439ac976b8e7047933470d7a35c8f56d44aa76525e7e7e6c09bad1f2
VeriTile.Dist.Primitive.Instance.rec	ee0c1da38549aebb71770f9698d3378150cf38dd7757ccac8eac831687ffad48
VeriTile.Dist.Primitive.Ordering	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Ordering.casesOn	54c3609f92a4ca6a28927fd968752c589389099965e160c39c1562a42f84657d
VeriTile.Dist.Primitive.Ordering.ctorIdx	2a2781c8f524de3e9b29b4761895972811bd55b5ac4c27f423de17437c31e34d
VeriTile.Dist.Primitive.Ordering.cuda	19374fc9d42992dfd9ae5d7bdfbb1b715079ac6c9b1fcb60abf786057719cc7c
VeriTile.Dist.Primitive.Ordering.mode	7dc79ac066c4be6bc11ba794bd25a96ffcd21906c1c712507405235a075abc3d
VeriTile.Dist.Primitive.Ordering.plain	19374fc9d42992dfd9ae5d7bdfbb1b715079ac6c9b1fcb60abf786057719cc7c
VeriTile.Dist.Primitive.Ordering.rec	ac1a233c63719328a2077da9618ca97e5fe58880aedd7e8b2ca100e564259e75
VeriTile.Dist.Primitive.Ordering.shmemAcquire	19374fc9d42992dfd9ae5d7bdfbb1b715079ac6c9b1fcb60abf786057719cc7c
VeriTile.Dist.Primitive.Ordering.shmemRelease	19374fc9d42992dfd9ae5d7bdfbb1b715079ac6c9b1fcb60abf786057719cc7c
VeriTile.Dist.Primitive.Participants	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Participants.block	01731d3a63210af8de0e19a42fcd6f2ce9d84629e36aa71415dd5f0bbac371b0
VeriTile.Dist.Primitive.Participants.casesOn	9f81e793a089343c710adc4a9751d76f88a64ac417203345a93d28026ad8d947
VeriTile.Dist.Primitive.Participants.individual	01731d3a63210af8de0e19a42fcd6f2ce9d84629e36aa71415dd5f0bbac371b0
VeriTile.Dist.Primitive.Participants.rec	520b57709bac5fb4651ea8a11208c6fd1520c5641e861ac553353adbe025ce17
VeriTile.Dist.Primitive.Participants.warp	01731d3a63210af8de0e19a42fcd6f2ce9d84629e36aa71415dd5f0bbac371b0
VeriTile.Dist.Primitive.Pattern	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Pattern.a	885a3dc8497cc98ae7d312944bc8f9f00b6f7cc194976549999e1db4e94c5c38
VeriTile.Dist.Primitive.Pattern.b	885a3dc8497cc98ae7d312944bc8f9f00b6f7cc194976549999e1db4e94c5c38
VeriTile.Dist.Primitive.Pattern.c	885a3dc8497cc98ae7d312944bc8f9f00b6f7cc194976549999e1db4e94c5c38
VeriTile.Dist.Primitive.Pattern.none	885a3dc8497cc98ae7d312944bc8f9f00b6f7cc194976549999e1db4e94c5c38
VeriTile.Dist.Primitive.Recipe	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Recipe.access	a12f501efd8120cca0a867376c5627d8e7464c36062d27e54268df1705ec79e7
VeriTile.Dist.Primitive.Recipe.body	2a749fe6ed531e4dd4b06f907d8a5b92b6f16386451bd3224973a4c77d58ccd2
VeriTile.Dist.Primitive.Recipe.casesOn	1fad0ccd953673e30a83ad7aa2ed58517c619d56eeb11dbe2a0362d7adb8e69a
VeriTile.Dist.Primitive.Recipe.compareExchange	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.copyCells	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.dlNotify	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.dlWait	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.fence	b021736d0a231fa5ea44877e20648f6e46ea463154a97a225789929fd19a891c
VeriTile.Dist.Primitive.Recipe.pureValue	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.quiet	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.rec	e809b937934aeebd937030ac4841170e5e5348a2fe603791c5a373255ced2ab2
VeriTile.Dist.Primitive.Recipe.rendezvous	8af97efe678528dde23ec02aa6c28ba438731ac353c8c0c0bcd421ddfc9088be
VeriTile.Dist.Primitive.Recipe.replicaSignal	4739ceb701a29bde9bad36a1b31787980a18e0e8b88b2acec504e785ed401b7e
VeriTile.Dist.Primitive.Recipe.signal	569944b4b05e85547ac4ef73c126679fc07636f4e45b4f4288bba8f4c4561960
VeriTile.Dist.Primitive.Recipe.transfer	524f354bb553c774b565110f59686675a9f8eedd81fdc283f9ea3cfac037af15
VeriTile.Dist.Primitive.Recipe.unavailable	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.unmodeled	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.unscopedAtomic	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.unspecified	e534377f54532137f07f63d1633765ee9d1910e26a8208bc13b2bd55cf6d1d2f
VeriTile.Dist.Primitive.Recipe.wait	bdc4b10fd75f5c13b76a4a5d12afd829504887d6a2b9434d5c02783cf98b21c2
VeriTile.Dist.Primitive.Rendezvous	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Rendezvous.blockRelease	3ac1d44d9d7f8e4ccb2d36207de9141ed3a26f65b3710db34d1ac25ab1902944
VeriTile.Dist.Primitive.Rendezvous.blockSync	3ac1d44d9d7f8e4ccb2d36207de9141ed3a26f65b3710db34d1ac25ab1902944
VeriTile.Dist.Primitive.Rendezvous.casesOn	6b0c085e88a6940f36591ad1ee673805497eb099273d32c9ee2067d4cc87ac28
VeriTile.Dist.Primitive.Rendezvous.cta	3ac1d44d9d7f8e4ccb2d36207de9141ed3a26f65b3710db34d1ac25ab1902944
VeriTile.Dist.Primitive.Rendezvous.ctorIdx	31627651d1dcefab001e5ddf845b57630af72708e75caf707865576cc399904d
VeriTile.Dist.Primitive.Rendezvous.grid	3ac1d44d9d7f8e4ccb2d36207de9141ed3a26f65b3710db34d1ac25ab1902944
VeriTile.Dist.Primitive.Rendezvous.rec	61ae7a41c745805af6a919e4a69fae7d5b743cdaf48b22fd0db59b611234d270
VeriTile.Dist.Primitive.Rendezvous.shmemBarrier	3ac1d44d9d7f8e4ccb2d36207de9141ed3a26f65b3710db34d1ac25ab1902944
VeriTile.Dist.Primitive.Rendezvous.shmemSync	3ac1d44d9d7f8e4ccb2d36207de9141ed3a26f65b3710db34d1ac25ab1902944
VeriTile.Dist.Primitive.Row	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.Row.instantiate	54fbaf20415039dff101df5efa3261ddc2b1454a05cea59c56e31ccd315a93bf
VeriTile.Dist.Primitive.Row.mk	7cf0f236d862e6398933cd7f86e503112e015f9c04c3304ddb27afbb9719d317
VeriTile.Dist.Primitive.Row.participants	eb43bd60ceb514cc80c4cec19b6092d318dbef0d42bbaa7b1fad6294dcbe0144
VeriTile.Dist.Primitive.Row.recipe	847f3b478fa208b3720fee4acf866af589a3343784078bcff1f2da60e200e509
VeriTile.Dist.Primitive.Row.sectionId	d7580e0ad05d6f75b50a048fe5c719635615b11d5bde63e8de23b617df778c54
VeriTile.Dist.Primitive.Row.sourceName	789c23de16c60ef7ab464619f4bc2ee10f7f489063bd9f3f96493accec61bdc9
VeriTile.Dist.Primitive.Rows.TileScale.atom_add	c70ff680d925c5def472b8cf5a711e250401cbfbc79baeaa8b93194378db246e
VeriTile.Dist.Primitive.Rows.TileScale.barrier_blocks	e37ea5a6c816b7ab9e78fe4719fcd885aff279ae4bd2d509c5016c039c7c1876
VeriTile.Dist.Primitive.Rows.TileScale.ld	cbfb37b3cc618f3dcb2ba5cc773d5df171a86678c919c961ac84c0f4fd276ad5
VeriTile.Dist.Primitive.Rows.TileScale.put_warp	e460e11c8668d0b537e0817986f19abe3c9fcfccf853076b978760883c87122d
VeriTile.Dist.Primitive.Rows.TileScale.st	c0873ec471bd49b39d1bb58fb5597e3ba27faa7811e7586b951a523dd58a0777
VeriTile.Dist.Primitive.Rows.TileScale.sync_blocks	a1be1dd5e07d016ea50872dc2f9131349d9b69351162cb35a2fc2cb826992c57
VeriTile.Dist.Primitive.Rows.TileScale.wait_eq	d9ba4738a459f33df7dddf8c32a13063502208b5b8ead530a5fd56da62f64461
VeriTile.Dist.Primitive.Rows.TileScale.wait_ge	390b0d3b3a0b15165d9a509c3c4715bf0a3f75e70e7ad6e76e103cdb803314b5
VeriTile.Dist.Primitive.Rows.TileScale.wait_gt	cf26557a1ba54d1744f533fa346ab372ef5badbb9ee6fb547c8f81c834c320d6
VeriTile.Dist.Primitive.Rows.TileScale.wait_le	607f4741f93a15b4a9504cd184a8fbb897a00d09052b7c1a3603922722139ea6
VeriTile.Dist.Primitive.Rows.TileScale.wait_lt	f22b9f0d27e21d9b5ba4fb210aa7f73c95d0a2c6918de722e5f20b1c17986407
VeriTile.Dist.Primitive.Rows.TileScale.wait_ne	cc77b0249eccf9495323b991f0200b8831cf0691b923804de1c8b35dde892178
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.barrierId	7a0dc614a16956e286f4ba5fede06b40ebb3e8abc31239bdba41fad34ac5e4c5
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.count	fc6414291f4a2c8b116f136bb25e4fe495b38e92053c4b81dc500c2b84a2bc4b
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.epoch	fba1c89d022fe3a963e4e63de9d09d07c7f3f198ea6124895c5079b7f7bac111
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.issuer	1dda2e1f0d9250eadb31a12ab53b9f019e2f7c76a0fd60dbc618a78eb1869e24
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.mk	57c887196e87465ef819831de7fe229ad705af415557930890ebed917f186add
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.named	8adcf0294c12f5aa5e88427d3953443e45b07fe5d9a112caa0dee3e5e018d18d
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.threads	06591bdd92a57a2e8061bd16e9ef32b592197de4a864abe117403788392a3093
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedArgs.warps	63fc20314259a07a7171991cec3757e15579a6d3fd32a4300b09ddffda908430
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedBarrierReading	b0d6a2441b4bb79f150885fe365e8e7c18b33fb2bf28790b322bb4361e293675
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedBarrierReading.mk	b478e7cd47d0b5b87915e60429b6ec7e49b4e8822844d0c5004d067b61e0d609
VeriTile.Dist.Primitive.TileLangNamedBarrier.NamedBarrierReading.ofTileScale	6bba00ca7719a24cebba13587addb67d79f1d2134da3cadde4ef0a05966922d1
VeriTile.Dist.Primitive.TileLangNamedBarrier.namedPhaseObject	4eda1455dcd6054d685c01aee7e34440e8b41231d665dad6896128f389d6c4e4
VeriTile.Dist.Primitive.TileLangNamedBarrier.underReading	657d8a67393a0c88164a4ff59b1b039c9ba8238dc4d958b30babc2b6c8c9c0f0
VeriTile.Dist.Primitive.instBEqRendezvous	637980c1ab0d9736f8f44bfda5015c940474b93e9c11e71ac99e690c66d30250
VeriTile.Dist.Primitive.instBEqRendezvous.beq	5e62f900916c79dcb66d8c28d7cc5e7eaab6c258242970becf84b992832142e9
VeriTile.Dist.Primitive.tileNamedBarrier	a7041d1e19fd433f18db2f272b575aedce4bd447ebd22777fa5096ef10d4fc55
VeriTile.TileLang.AllocForm	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.AllocForm.barrier	98c7d778f7d7a8d2da0453aa7368bc65dbbf439fe3ba12dbbc95e38c17988ec0
VeriTile.TileLang.AllocForm.casesOn	38278883a5739f1afcea74162f0c68ae2babcf6b5b2d3571182dd13b1610270b
VeriTile.TileLang.AllocForm.ctorIdx	69686ef3ede4bd890d4b7f3d8be67e851aa064e7bd9d563b3a4e789e6d35820d
VeriTile.TileLang.AllocForm.fragment	b66c9ba0248c8eefedd6e5019b34160608c926c6c8da73ee787f793697a5bc57
VeriTile.TileLang.AllocForm.local	b66c9ba0248c8eefedd6e5019b34160608c926c6c8da73ee787f793697a5bc57
VeriTile.TileLang.AllocForm.rec	389243ecf116102b80798253ec995f4e479648520ace65e9e6101238879ff756
VeriTile.TileLang.AllocForm.reducer	20abaf56dd43d31d511bae95608dfd0d027009d01b9ecdbb43635f28a5837dba
VeriTile.TileLang.AllocForm.shared	b66c9ba0248c8eefedd6e5019b34160608c926c6c8da73ee787f793697a5bc57
VeriTile.TileLang.AllocForm.space	45d7a556576d2c7f444bede7a3ac84f0cca76ca7676ce7391c0cc896708cca32
VeriTile.TileLang.AllocForm.var	010c71a646771c0738dc457d2a3c4247812841dd60d9b3f772bd2e274fa298dc
VeriTile.TileLang.Allocation	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Allocation.addr	f222d53ca118571d3fbe79aa77de30f1b6a682a7febb17fcd529ea232652dd24
VeriTile.TileLang.Allocation.form	323df9ab1e2568403ab4b4f404945b93dfe6a55fd417816506a8bd013de785b9
VeriTile.TileLang.Allocation.mk	dacdce41cc8cb0915fd6905ed0a8ec5b15684630f417ff3148c07e8eab5ac937
VeriTile.TileLang.Allocation.name	8835979fd9d279161c65d9e99bd71ce35e845ae21d286447d6ce43e1ea7f3f03
VeriTile.TileLang.Argument.below	ce26d659bebf6ff2b8d61eb5a35f000af9a4834bfce66891b3baa5909899d7e2
VeriTile.TileLang.Binary._sizeOf_1	34eacb5cea4184f881f4afa515fc1684924172e7190afdaa6200c8e0f967431a
VeriTile.TileLang.Binary._sizeOf_inst	42f3d472d2537092cbf69118ca82c37fec88c20bed762737567d66c34358b17d
VeriTile.TileLang.Binary.casesOn	04e154cdc24aae3e900d1b018606d1d3c34a3f76ad3a11eb731af9a6a9450c4a
VeriTile.TileLang.Binary.ctorIdx	1103c604297e8c52d87d8cacfe32d5c73960869d76a88d952ebcf7c49a8b45a5
VeriTile.TileLang.Binary.rec	f982da533975eb3bf356b835c28b1874f9582cb18f4f45e647055222474e3c40
VeriTile.TileLang.DType	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.DType.bfloat16	7f639ae9fd219997fee9fd934ae80d5e6f611d46e566fda697ea85289d4a6c36
VeriTile.TileLang.DType.bool	7f639ae9fd219997fee9fd934ae80d5e6f611d46e566fda697ea85289d4a6c36
VeriTile.TileLang.DType.float16	7f639ae9fd219997fee9fd934ae80d5e6f611d46e566fda697ea85289d4a6c36
VeriTile.TileLang.DType.float32	7f639ae9fd219997fee9fd934ae80d5e6f611d46e566fda697ea85289d4a6c36
VeriTile.TileLang.DType.int32	7f639ae9fd219997fee9fd934ae80d5e6f611d46e566fda697ea85289d4a6c36
VeriTile.TileLang.DType.int64	7f639ae9fd219997fee9fd934ae80d5e6f611d46e566fda697ea85289d4a6c36
VeriTile.TileLang.Dim	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Dim.add	bde82e91a266b9609038894cfba77ad5c4f9894f2539f939e2377baab5faeb5d
VeriTile.TileLang.Dim.below	fa8f20c63916591bf0ec5959dbc66e94448899d35d5e5adba1293050dcd65bd2
VeriTile.TileLang.Dim.brecOn	674b7e6db143df5fa0d7191ec8e59e41f49db5acdfdf367b7568fa8581083ec7
VeriTile.TileLang.Dim.brecOn.go	06c185c3a1565ad7f4cec0a72bc72d6b8c51faa43a89a51e0eb5b86347aeb2f5
VeriTile.TileLang.Dim.casesOn	e5fa9fa6d97062b16eadc0c65a4841006b032d16139ec279987b034c7f2a507f
VeriTile.TileLang.Dim.ceilDiv	bde82e91a266b9609038894cfba77ad5c4f9894f2539f939e2377baab5faeb5d
VeriTile.TileLang.Dim.ctorIdx	2cc9d073816ab03fd33fd7a5774de6b31032f870f45f137aea6e5f41cce23fe9
VeriTile.TileLang.Dim.dynamic	693ac8b62a56913a2fa0beef8075467d94912d8851878fe717a7c23e4b520bb8
VeriTile.TileLang.Dim.floorDiv	bde82e91a266b9609038894cfba77ad5c4f9894f2539f939e2377baab5faeb5d
VeriTile.TileLang.Dim.mul	bde82e91a266b9609038894cfba77ad5c4f9894f2539f939e2377baab5faeb5d
VeriTile.TileLang.Dim.rec	7903794bdcb74145c43d5dcd6384718d185e38c5561c942863daa449bf8ac430
VeriTile.TileLang.Dim.static	50433655a4c363e457a57ab3170d94df82df861978e33c1b64e5e88d5d8d9eaa
VeriTile.TileLang.Exec.Context	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Exec.Context.allocs	0dee463158c49a117cb54484380c242f81f8aed543e6a5ad2d609dda557ba74d
VeriTile.TileLang.Exec.Context.cta	3930a95b41f7aa11c2adb7036fe97a20082563083eb5484f7e3aa513b5acccd3
VeriTile.TileLang.Exec.Context.mk	3f32a3c1e8b475e45b37ef276e6daabbe49edecad7b2425ebe06b131b034a765
VeriTile.TileLang.Exec.Context.mode	ca49f6b427f95d9168422efbd6ce1126b5f0159b812de82312ff2052159f6eb1
VeriTile.TileLang.Exec.Context.rounding	686997a0be242bdbebe48950642590ae5841c58560da2830014a250447f3f030
VeriTile.TileLang.Exec.Context.storage	4effe5de69b2f3efd34416add722dda4ddc98adb82f764902eeac56b72fcc6f3
VeriTile.TileLang.Exec.Context.support	543da9aff8f08a4be35c80f6d3862b222b77c99624e7fddfcb4c8545cbbdd5ef
VeriTile.TileLang.Exec.Fx	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Exec.Fx.cond	60f743034e19278aaf583134f0bc2785925578f84219233873e0a6e0eddc935d
VeriTile.TileLang.Exec.Fx.fail	8ffc0769424ffca5cd8085a3197a327daae6ab8e99bb2a296a5d03e0c0877171
VeriTile.TileLang.Exec.Fx.iter	21c14169a1afd0ea0a1b603aea9d607807a4189269c0ef9b43ed934d160f60ac
VeriTile.TileLang.Exec.Fx.mk	afebc56e2e7c4d41385a88c831e907807ca7feeffab589046de3b5b88eb98e56
VeriTile.TileLang.Exec.Fx.ok	ef4023617b3fea2928c8c5b3412b62238023e46fbed37be3ed72a2782d03050e
VeriTile.TileLang.Exec.Fx.reads	a87763b5ed1f45780fd838b15cc01ec4376a308921fbcd565b06af50c599d7ae
VeriTile.TileLang.Exec.Fx.run	d57a1b9c1f463a689b1908954d29d08acd2a84671bf570457e5929dbb3ca5542
VeriTile.TileLang.Exec.Fx.scope	e6a7a0a57c018fd728a336f2173fed3f084f88e7065eff8acea0f285f1888981
VeriTile.TileLang.Exec.Fx.seq	f5f48e53810be1140119969933a0f9824a0dc0804e0c8d21d9985693a419005b
VeriTile.TileLang.Exec.Fx.writes	281e8eab7e95209324aae0324def1aa7d2d68cdce276686f95860a2a5d441392
VeriTile.TileLang.Exec.Worker	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Exec.Worker.agent	2d3ee1ad7762b208108c337c25e6084332da5e89d3e8adb5ac0e914340966f45
VeriTile.TileLang.Exec.Worker.mk	2b1a80b07097199976d2ce8d48c71235a89c131e178105bf274fce4299442e48
VeriTile.TileLang.Exec.Worker.thread	74d956f6c75a81a0a18b4ae98840fc5a4dae942e8ed18452d5620377ada47fce
VeriTile.TileLang.Exec.Worker.tid	d7fc2b68fee305286cf6cc46151457a41a699d2e464f6657627b2e4304e4ce02
VeriTile.TileLang.Exec.Worker.toContext	37085462303cb4e2fa7e79ae88866164f8fe66be7e1c44b4d4d9844218299f13
VeriTile.TileLang.Exec.allocFx	7d4fb931f8d2449469798203f5d6dbf87dcd8a04fc6df91c2317f532a0209c77
VeriTile.TileLang.Exec.allocate	2b02a8873848bc0f50412c27d84061eb41092e3ba2935814a52f65823f8ffd25
VeriTile.TileLang.Exec.applyContract	fa377264670ace0ed7246450f0b403bdf1ab45069ec6a5715287e59c0d646827
VeriTile.TileLang.Exec.checkCounter	e88e7afd87dbe142fb2e56e096110098f661517b1ce5dec6a9f5f86cfa3b0640
VeriTile.TileLang.Exec.contractFor	f3af426c746fd89f76d51105b8369dcd17d3d005553c250f80704aceb0511e2d
VeriTile.TileLang.Exec.counterBounds	a960586f2a30b8036057935378a3f2af4c9d2ba793fa894d44672c7167cba44e
VeriTile.TileLang.Exec.counterFx	2b527bc85a3c41a80773a81df7978d582b99d7ddc6f0e6b45fd7cd135ae3ca8f
VeriTile.TileLang.Exec.counterShape	ae249903b7373b7c31f72a625192734763c9bd782b4088a408e81b768d1785c5
VeriTile.TileLang.Exec.invokeFx	a21febcf5806f9ebde1d4eb83648568a8365e5446bf8337fffdd0e23476387cb
VeriTile.TileLang.Exec.iteration	e38ac1d32ae305dabf14c2e8518fd7d53d482c358ef0e27afd74fb4218938a17
VeriTile.TileLang.Exec.loopPlan	60c6f3db8433d6a06488720a507b938b96d52c17ecfca2f5a7bbacba81a33cf8
VeriTile.TileLang.Exec.loopPlanWith	c93b908951e36cefa31b1c9c2c07dadd85824f301887527363d61b212badeda1
VeriTile.TileLang.Exec.loopValues	8c7c06ef4095bae23656a1609975efb370e94bc7757b750713003d97e4f42082
VeriTile.TileLang.Exec.planReads	ce28b16b470da7c733043e1e5f859c3e70a84e09138ff1b2adba9d21717fca46
VeriTile.TileLang.Exec.region	49c76d17364babf3f5766cb600d95ff120902d5a9126ad8e0cfc9bad60c62ce9
VeriTile.TileLang.Exec.staticDim	5aed0c47af2fadaff8bbca8a02257a0193ab443caf810c1aa7680eec28c02348
VeriTile.TileLang.Exec.stepFx	6dfb0457fc612af334b9d530d2c177df4d7f6a5a09a793e6b7f27d59e645a69c
VeriTile.TileLang.Exec.stmtsFx	e22b937bdf3301a4a19e526e3dd2508f1db9f07db16f32429664e2f789e1a2d2
VeriTile.TileLang.Expr.Axis.casesOn	62fb26eaaeb45da2f6dc785fa937c457192d291e847ac73f75563822820569c4
VeriTile.TileLang.Expr.Axis.rec	b6b7fa3b0d1cf74856a228ba0a91ebc5925b12b9efd20318d5a337a668d02b72
VeriTile.TileLang.Expr.Floats	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Expr.Floats.div	e6c31e4e42feebcd564be5ff4c74a298f63b79575dbd925749ccc05ef764d0b6
VeriTile.TileLang.Expr.Floats.erf	25c193cea48faf9c06c2db4605a5782fe0c44337638feb74b9ec86320bcb1a14
VeriTile.TileLang.Expr.Floats.exp2	a89294eb11ed7b9ce8e3f60cc2691736b9fedddc6d06ace78929b7306ff2c76f
VeriTile.TileLang.Expr.Floats.log2	addb93f62b5d85a6eb982c3be39e917ae6eadf7c4d5bfae2da712df20da869cc
VeriTile.TileLang.Expr.Floats.lt	456aa2dea3c3667c76c9a1ee7174dc456fcc265891e4b9ed90af85bbb861da82
VeriTile.TileLang.Expr.Floats.mk	f72a5089e3e2f337293940211fab8c54aeed7d04d9fdfb9abff736a4653b2427
VeriTile.TileLang.Expr.Floats.ofScientific	d66f7164332c47748c6fc0a7d0c55c44590d70af6ef69970d12632547f6874ea
VeriTile.TileLang.Expr.Floats.pow	0d8c59acac8b880cb61d0bae2196de86e210476c77d6b0b77abb91adfda596f1
VeriTile.TileLang.Expr.Floats.rounding	d18038d8b15cc49aacde2a77130df3354f654202d81f908e3f867ae137a0f2b9
VeriTile.TileLang.Expr.Frame	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Expr.Frame.fixed	e0f1d565f774c5b485dcd5206930059f46b28219ae56d58c2138a2b86ef12fa7
VeriTile.TileLang.Expr.Frame.floats	a51bcad4dee1dca0779764580c0068ae4011e8be4a2cea34ea30abfbecb4332f
VeriTile.TileLang.Expr.Frame.memory	befc880299ce69994822d83d7f8b05d9ed975cdffde9ac85d09a9659bbc59c56
VeriTile.TileLang.Expr.Frame.mk	fec58c414e967610a3a677d7f9936ffc2ce9ae4397ad8d971ae97f2962da4ce5
VeriTile.TileLang.Expr.Frame.names	8ad3fdb5234257337a5567cc81006bb93e643a3bb362be2b73fd93e61de9a5b5
VeriTile.TileLang.Expr.Scalar.casesOn	956d1482fef9bb568c3fd455710db4bbf238610254abbc9b71317eeddc39ef53
VeriTile.TileLang.Expr.Scalar.ctorIdx	fe51e37d9f585c70577b8de38d6538fc189a85eb09cad07d17fb46647e5c58b6
VeriTile.TileLang.Expr.Scalar.rec	c3dd83f69ff1809f3f20f1422c2f7457ecbec94f6cee6a8ae31c4ee810a2f36d
VeriTile.TileLang.Expr.Subscript.ctorIdx	c8ac0b449fdc606ea0358f55e34104dab34ec53915d9afc636dbc6166ddcde81
VeriTile.TileLang.Expr.eval	312f9486a09e98fe63f87e63472c985e22dfdc51ab9e14c4771a9793b942e171
VeriTile.TileLang.Expr.eval._mutual	06aaa3d95425b24f438e4cf34935bb019d538d0f086587a5d8e97150e0f62ff5
VeriTile.TileLang.Expr.evalReads	f30798fac1ae56fb3ed08a8663fe3596082f54f158dc9df7de79511ada9b0ac2
VeriTile.TileLang.Expr.indexCell	02abfcbc6552a6d031d2c5f066e8b57dad0fca33819d97ef41bb4b9789bf8c05
VeriTile.TileLang.Expr.indexReads	6c08554c5fa8780d6ee1b5962e3dd17d3184ce0250ff0bd426052e925fb5b601
VeriTile.TileLang.Expr.step	f2816e4faa4fb35a881341550299824074f45da3a8902ee54a77d5b1c1b9bad3
VeriTile.TileLang.Expr.stepReads	23c7f3a19f5c92ab8881fba18e3c3e7a5f2347e65fed708b859429fac8897941
VeriTile.TileLang.Expr.stepWrites	30a4a3af223b2a87e47f348a5ca0bdc02d196ad65230c42366651fbb11e9034f
VeriTile.TileLang.Expr.subscripts	9958e4aab91e2012b9011487eefcbe692f899198dca64ef8360628e49ff40add
VeriTile.TileLang.Index._sizeOf_inst	6b964163a984b5049be326a140ba3d0bba86d0c57b15c88d02f9dab6acdba5c1
VeriTile.TileLang.Index.below	64840ae0877a4a41d768639589562ad7fb926688a5e6b59a9668dd8678fc88d1
VeriTile.TileLang.Index.casesOn	aa30c4aac74d9f58ad40d4a127827e8385473531803d5f81233699451a2abe67
VeriTile.TileLang.Index.ctorIdx	bb7ce89e94d2dba8cbb09502da7a5b076e5860aa693a35f9977410f259471a6b
VeriTile.TileLang.Index.rec	2a054a3b8b36497aac67938128710c982a90c7f6142d7c9d66ec01a5cc2c91f1
VeriTile.TileLang.LoopForm	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.LoopForm.mk	2dae7f36917fb6f1cbbb6b9a140ac7735cc5ab77f742e3edbc974f6230cb0355
VeriTile.TileLang.LoopForm.ranges	adf17cd4919a6e9022642e9ac422e453753766b82fef0aed7dcd08fc425aa517
VeriTile.TileLang.LoopForm.schedule	f5b9f61ea328f1a2eb0bb7266749fe68dce18ae18ab163cbe8d5a2df8f9efd2c
VeriTile.TileLang.LoopRange.binder	dc743be5e7e1668256d4fdf18d7c80e759fc404aaf5bdd0151c8c7b2a7a00d64
VeriTile.TileLang.LoopSchedule	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.LoopSchedule.casesOn	61520b038dfbd79850eccdd4453c0d8f27bda2addd9dec12bc4898e16542a2c5
VeriTile.TileLang.LoopSchedule.ctorIdx	b758ca94cadae2988fa69cfc24e8bd74bfa286e4cddb2a7e23aac1c5fd15f53d
VeriTile.TileLang.LoopSchedule.parallel	b1c32bea2fd0afe254758656007ecc41fead13566137cd98ad663f663b10a5e8
VeriTile.TileLang.LoopSchedule.persistent	b8eddff689f252dfdab74c374370a51003a855a7d1aceac7bb1f02b0dd879963
VeriTile.TileLang.LoopSchedule.pipelined	e5b480f368f7cd58447d37cba322d372efa250a6a780e9bd07f5d5ccda03955d
VeriTile.TileLang.LoopSchedule.rec	f8fb5d5a2aeb0db7fbff7058dddfb9afa35a1ea833216bb17f087a021698ccdf
VeriTile.TileLang.LoopSchedule.serial	b1c32bea2fd0afe254758656007ecc41fead13566137cd98ad663f663b10a5e8
VeriTile.TileLang.LoopSchedule.vectorized	b1c32bea2fd0afe254758656007ecc41fead13566137cd98ad663f663b10a5e8
VeriTile.TileLang.Macro.anyNestedList	a433299739d7653f47277c2b3b045a176836b51ff65c9ac5af676f9a54dd520a
VeriTile.TileLang.Ops.checkScaleGemm	c996c8cb1613f596d10b72a88fb682a61ac0d5f7d12ee8733fa2bee0c8e3b708
VeriTile.TileLang.Ops.clearBuilder	6319f9c0932978d42820ec043e26e99cf8732a7e032681f02e761715d6fd31fc
VeriTile.TileLang.Ops.copyBuilder	112a2f2fd53a449f4ac6202974837cfc84a08b0af453ec7788603c895a2a5981
VeriTile.TileLang.Ops.copySide	34e518210c0824c7947d912af260ade4a3634ffca3359086ecbb505679f0ca74
VeriTile.TileLang.Ops.cumsumBuilder	c948b971fd019e23e9d6a1513092c4a92f98c89232ecb1ad915e912e3be680d7
VeriTile.TileLang.Ops.evalIndexInt	9100e55d8343adda1f5283494fa1eb29a8116346fd94d84b66c0abb24bd75276
VeriTile.TileLang.Ops.evalSubscripts	9ba5d8ca770c1c5e4a6537f21c4139b45d38974f332ad08339073ba0591b5c7a
VeriTile.TileLang.Ops.fillBuilder	06f88c090fec67ca83b4d48c9fb99b3a87d7fa280a65724f934a21405d1dd474
VeriTile.TileLang.Ops.gemmAllocShape	bae425dc62ebbffa9abfab140291c01b28d5c4d4645b68a88cf165acfb91de2a
VeriTile.TileLang.Ops.gemmBoolOperand	b2de77bf8b4f4f44872eb09da097a3a0bd9e96e413d0d72b61892a4c6fac36f3
VeriTile.TileLang.Ops.gemmBuilder	b7e0bef3c8d4513172407fa039e38f00f96ba30702da212b0b91164374220cd9
VeriTile.TileLang.Ops.gemmLibrary	0b2940cc22072cba29413fffb4e1a42232e5cb0c112d6af48fd4eb4d898a35c1
VeriTile.TileLang.Ops.gemmOperand	eb31b63d4f934418467263eeb34dbe5a30ed5c26bdd4821800b571027d841d3f
VeriTile.TileLang.Ops.gemmPolicyOperand	16da93652e55d92693262ff6646492693708610377b7a54f5a40a8d45eead9e8
VeriTile.TileLang.Ops.libraryAt	8cbc369f08cdc5745a7d53484677635740f433c66d86fed5ff18f1036685c926
VeriTile.TileLang.Ops.reduceBuilder	5bf7941468e61329d5e4fa85524121a1deeb046dea532f5fbba0c4848e37c176
VeriTile.TileLang.Ops.reduceLibrary	078f2e72886a97010b9ac4b1029bb64c93d2258017ea66a9f80fcc93b3276bd9
VeriTile.TileLang.Params.argumentsCoords	f4c5187a58953d7a88bedc0046c34627951501ca89856f10995b43a497b5c551
VeriTile.TileLang.Params.arith	be58ac660f989e7fc8bf577b4bd4d35ec9f6b4366c0cfdd0388a4b7865aa269f
VeriTile.TileLang.Params.attributeBase	8580b8deeb77f98e64316e6aa994f40bcb0dfe249326b5f7638d229dbeab64b5
VeriTile.TileLang.Params.ceilDiv	e863e9b3022efe9eaac9f7fda4770e076205ec3c519857a099a597a9bdbc5e37
VeriTile.TileLang.Params.dim	1a78b29dd688630e008976ec52f08989c7af8f86060bb3572f38fafdaa8fdb1d
VeriTile.TileLang.Params.indicesCoords	9aec8074895d40b1d6223563cd9811d900b1a4fcdecf63b1bcbb6faa03a5c13b
VeriTile.TileLang.Params.indicesNames	2f094be798ba67b0084b26843d2361ed29ad5c30d1ea9029665bf23903c19e18
VeriTile.TileLang.Params.placeCoords	1f09e877cf353410ec22ed1611e35e587a124782f27246c090016ec439cbe732
VeriTile.TileLang.Params.placeTargets	fc7fbb1b981bc18fb97499ff7c0b5e76790b708c6a47502a801c58f98f30e4e4
VeriTile.TileLang.Params.valueCoords	a7c7fd8257b20de543b47b1a920bcc13d1fe033f73f1b89613fc22fab85a0d1b
VeriTile.TileLang.Params.valueNames	b5ee6066806d9f3f2398e943971b6ee755a7f97bc0c9ffc9ca408a1267fba48d
VeriTile.TileLang.Params.valueRefs	fc931c7956cef50420c812ff04127aa46a1513cbce7193ba67408900fa7b6632
VeriTile.TileLang.Params.writtenList	e9346d055c4d6d3dbb228ceb61672afca0798f61d6de8f297366d9dab98d8632
VeriTile.TileLang.Place.casesOn	2f7420317fd43affc66617824efc736efc833797e1aa450430d015a08d0993c2
VeriTile.TileLang.Place.ctorIdx	c0f5adb4025862aab581602631ff20d790d485d939c96c8495c59f7033b6d7f8
VeriTile.TileLang.Place.rec	28dc643b4e20c6167e5cd440c20c968a11a18c8dfa66810494fea31d63e58852
VeriTile.TileLang.Scale.BlocksCut.Site	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.BlocksCut.Site.count	2226a13c2f696b22f27e2f66435ec3b33f6e9041766fa88608a56086cef7e23b
VeriTile.TileLang.Scale.BlocksCut.Site.key	b9d1c155a50dbc99ba2a76ca13d04b151a48e0e04246cb55ccf21dcb5490042d
VeriTile.TileLang.Scale.BlocksCut.Site.mk	20b2cab08c946c3d41409e30decb58bd883f7dd6d33ba46d1b5154fe18c9e80d
VeriTile.TileLang.Scale.BlocksCut.Site.nextRelease	6ed6f9558d9b265a64508ba7b624b536d42a341257d5b1da04fba58e80e887f4
VeriTile.TileLang.Scale.BlocksCut.Site.peers	954387af775e120aa7402194d4065a60a9711f4894e8f291870b405106ba558f
VeriTile.TileLang.Scale.BlocksCut.Site.phase	66d89dbe9dd7219f199df9f0acfccae25b6fd6bbbb4e8b9f69d7e70409165706
VeriTile.TileLang.Scale.BlocksCut.Site.releases	c5b4608a124646310753d4c781f0dda716274d09d64ad6bf5b0c65eec67b3be2
VeriTile.TileLang.Scale.BlocksCut.Site.stride	338a02b50ac0b6d775449942b8c991092c5e867bfa10649b98b18d21512cd2f6
VeriTile.TileLang.Scale.BlocksCut.Site.view	d7b381eb52144f8de9ef45759640d5b8e96c47c4d7999c112ea944b906132087
VeriTile.TileLang.Scale.BlocksCut.args	93913820662790d949c3da5848bcfecac2ebf600435ad18ec393f56037def689
VeriTile.TileLang.Scale.BlocksCut.countName	72bc74402737e71561bc9c4a0aff33911997478d19f27a3a8c67215b4f950d65
VeriTile.TileLang.Scale.BlocksCut.countOf	c1f77972576e0c87a80df0eeec7eb4505db7d093bab389bf476ed2a002debc07
VeriTile.TileLang.Scale.BlocksCut.keyName	1340fd95fbcea02aea478a8b7f60173f3886fdc1aa16338d44348cf3acf376d3
VeriTile.TileLang.Scale.BlocksCut.natOf	1d541d78abc7555c5bb2791dc504a4425eb8914e4c1c18c6df47b3016fa08387
VeriTile.TileLang.Scale.BlocksCut.peers	df1d6d70a47b65c89e0f5b9f24dbe9143577e1e3927892146db93a2fc7db9219
VeriTile.TileLang.Scale.BlocksCut.phaseName	c5a99f3c3ec808254843253b0609d4e43477d5990f3738fc38b518537c317805
VeriTile.TileLang.Scale.BlocksCut.phaseOf	e6fd8c347306a39dcb38a7a61a90b34dc8e7eee5c4b65aa660a8016ed76873f8
VeriTile.TileLang.Scale.BlocksCut.roundEvent	3bb7e635138894dca4e70c1bab397f13525af83676a63804cad9ced64b27fc8d
VeriTile.TileLang.Scale.BlocksCut.row	825894b8d41fc21fd120136fc4e94692e1b38092cb7ef7696f37ab167e4f0b8e
VeriTile.TileLang.Scale.BlocksCut.wordOn	4f417a846d4efc6719387780221727a1aedeab680902d06d03e929c9808c9cd3
VeriTile.TileLang.Scale.BlocksCut.wordRelease	31dd9e5e847097b5acd8711f33666c25350ecc3e09ea3c23a674b3808de11d61
VeriTile.TileLang.Scale.BlocksCut.wordsName	76045528f8fc1e8c9d7d9da623d0ad88325490094949f923b28b4dac5f95fb11
VeriTile.TileLang.Scale.BlocksCut.wordsOf	ba4f4ce6df5d84d1459a9890b5acc2a7e52aa4e9882e26520739491813eddc23
VeriTile.TileLang.Scale.Comm.Relation	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.Comm.Relation.casesOn	19ea6ebc1448eea0eddbd663432ede4e1340b23fd547146ab88ad2bef4dbe2f8
VeriTile.TileLang.Scale.Comm.Relation.ctorIdx	94d758ef77bec73cb4767ee0cf6af90ad58aff73a1c6dc9cd5c1eb6803a42ce3
VeriTile.TileLang.Scale.Comm.Relation.eq	0a36586e011a0930dbe023e6d3e9ea2943e6f2361c81fd89d593883d269b79a2
VeriTile.TileLang.Scale.Comm.Relation.ge	0a36586e011a0930dbe023e6d3e9ea2943e6f2361c81fd89d593883d269b79a2
VeriTile.TileLang.Scale.Comm.Relation.gt	0a36586e011a0930dbe023e6d3e9ea2943e6f2361c81fd89d593883d269b79a2
VeriTile.TileLang.Scale.Comm.Relation.le	0a36586e011a0930dbe023e6d3e9ea2943e6f2361c81fd89d593883d269b79a2
VeriTile.TileLang.Scale.Comm.Relation.lt	0a36586e011a0930dbe023e6d3e9ea2943e6f2361c81fd89d593883d269b79a2
VeriTile.TileLang.Scale.Comm.Relation.ne	0a36586e011a0930dbe023e6d3e9ea2943e6f2361c81fd89d593883d269b79a2
VeriTile.TileLang.Scale.Comm.Relation.rec	6142308a67983e8499d3b62790e01974f1aba5d3a7dc45c30d0492903618833f
VeriTile.TileLang.Scale.Comm.Relation.row	91302388947de0d6da3105523f87feb7f9055c1399aaedb8a904848fcf87c684
VeriTile.TileLang.Scale.Comm.lowerWait	f799763ce3d22d2bfb18dde15167de6d656c63d611b80c44f701e3d8181981e5
VeriTile.TileLang.Scale.Comm.waitMode	a92da704c6f738c7cf9569f1da7ec0e5550a2e5fe5ee1541026163211334c0f5
VeriTile.TileLang.Scale.Cursor	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.Cursor.Action	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.Cursor.Action.casesOn	21843f54744913d99494334375844a19f66eb1f5c75cb29204cdd34b59a34dbd
VeriTile.TileLang.Scale.Cursor.Action.copy	a1a0f481bcd9807989e5a466f2967414535f5f9ab209967b4ca12e2c769d80b0
VeriTile.TileLang.Scale.Cursor.Action.issue	95df75123e2ea29a499de26793a7e652ed9c47b7a53f5a684b75aacc0e37914a
VeriTile.TileLang.Scale.Cursor.Action.rec	0518a42b75e509327c0ed9e8ec92b7e75eadf18eb0454fe5507a76187f9ee75f
VeriTile.TileLang.Scale.Cursor.after	315dc3d45cbd4bd4ceabe36e30ef1312d864e8fef460ab959b5940d0dc4d3975
VeriTile.TileLang.Scale.Cursor.atomCut	92ee71fbbd8905ae68909cc2817eea2d2216b84c678f092abf26653ef5ada2b8
VeriTile.TileLang.Scale.Cursor.barrierNext	82530195e17c9d2838c0cb08d9ddfd3c56a814e3a1cfeb7497e21fa4cc32cde7
VeriTile.TileLang.Scale.Cursor.code	336be5f6d5e2ec87ea355d727a67337d8f9b7fe618554832bc1ae2c5e322d44c
VeriTile.TileLang.Scale.Cursor.cutAfterWithNamed	723a6d3a8b0d4e849bf304f337c8a1b10d258c572e5809bcb6676b5526b6a3dc
VeriTile.TileLang.Scale.Cursor.effect	214fefc67ea59fc741d3a1700adfca28e7abe86810c1b20b6970f25736e3c467
VeriTile.TileLang.Scale.Cursor.emitActions	13de34a86f773b2096e3cef1ddb5502249126c78560165aab2b94d3009abb889
VeriTile.TileLang.Scale.Cursor.fixed	fd7371c3cbf830837ce39437249214b4354f1d86c2ee415c9e762a11a9e3869d
VeriTile.TileLang.Scale.Cursor.floats	d49950efe0ef720646c1f93288968325e70856dc1a0347ab478af98952f87c72
VeriTile.TileLang.Scale.Cursor.frame	56fb3d7a60d3b4a3f48a5a63bd5b0eadb96fbbabee10dfe45662f87bab606a4f
VeriTile.TileLang.Scale.Cursor.guardCut	393ad8ecfcb135023150574788023b2adf17954e58ea1f2a1ebd48a0c723861a
VeriTile.TileLang.Scale.Cursor.guardValue	c76c4927cb3e5037e54e3566c8a4661722226153e48d750094c99c8ce32d1183
VeriTile.TileLang.Scale.Cursor.localPrefix	559fcb4b71daed029edeb89a0e15e8c7bea160dde4e7943e257effa119fbb264
VeriTile.TileLang.Scale.Cursor.memCell	cdc7b14091fbab0efa2db54e77b9027801de8b18792591815177edc3b8734887
VeriTile.TileLang.Scale.Cursor.mk	50e83b7800411230cfc78b08e5e9f846d27ed6507e9211935697456f0ad540a6
VeriTile.TileLang.Scale.Cursor.namedBarrierNext	e61f5f99d826d5aa9f3c13c3465cd1b04285fe1afd243e936bbbf16492027036
VeriTile.TileLang.Scale.Cursor.names	386e9b02216b2b6f9b24b99104d020f481d826b1f5020d2998b3a375882050ae
VeriTile.TileLang.Scale.Cursor.peArg	6665e5c1328b44363490a726f6977d9cdae8e9f289b65648e1e9c74c98ee625d
VeriTile.TileLang.Scale.Cursor.pending	9171e672f0776a1510737ada239ec0da4fb31345a3f33f4177dae9c2d889854e
VeriTile.TileLang.Scale.Cursor.putDone	ac1524ab003261f1ec6954b9cd8f5ef33ae6f9afe310884adc57b58d692b4746
VeriTile.TileLang.Scale.Cursor.putNext	ce2f578aa2478dce0ee101835fe6dfe25f25392fbb5b430380124ce67cf2ca91
VeriTile.TileLang.Scale.Cursor.putPlan	0fc9fd243c2d9ef63a212f2a506a6c99d4f2c80269b8089c1eae5a3da7ac7eec
VeriTile.TileLang.Scale.Cursor.putPlanVec	35bc485453291ea35ddd6f7b41bd27c02a4e7df4123e4f981ec8fd0e790973f3
VeriTile.TileLang.Scale.Cursor.putSize	c5dedf2e39a6f41d0f0651f54b4dffe2853eaa406ef79ff38d85213f95af57c8
VeriTile.TileLang.Scale.Cursor.rendezvousNext	75c77730ffe2b6247bbad4affd78125fcffbcdb3d6feda4a0096d37618c4febd
VeriTile.TileLang.Scale.Cursor.rendezvousSite	e53a3f5ed84bff2299cdc73f52dd4d5e5be5ec70c833f0985648b8fd879284e8
VeriTile.TileLang.Scale.Cursor.resolveBlockBarrier	71c01b374c6bb292a4c44cd415cc9453a6d67af7d46b0579c6ae0dc30bf7d17d
VeriTile.TileLang.Scale.Cursor.resolveBlockBarrierWithNamed	d693922622310baf10083b51bbfb466231871343ad4178a8ea427097e8354b90
VeriTile.TileLang.Scale.Cursor.resolveCut	8ec1130d90e10d58caa804ee24cf1d3aa482464401e3946e8cc1d9d5d51b17db
VeriTile.TileLang.Scale.Cursor.resolveCutWithNamed	6dd65dbf80b21b9d8378dcfb059603e7f35568d8b7d051f5f69540bb9d7a7ea8
VeriTile.TileLang.Scale.Cursor.resolveLd	d5e6895ae7b631cb11e3c79e888eb0a90f14b8ced14b6b54a365b1a7feea8e3f
VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier	05e39775f5bd62b352ec5803e1de4f58f60304ae4c46e6328a74b9d5092b5a41
VeriTile.TileLang.Scale.Cursor.resolvePutWarp	53ab7f8e76f5977da16ad26969a3cc4d9a34ffdad20c89a820c828280cf77053
VeriTile.TileLang.Scale.Cursor.resolvePutWarpVec	0260aa42998a1988fced4d7ac40a2936f37977a1ca239bc1a1ee37c9877c9748
VeriTile.TileLang.Scale.Cursor.resolveRendezvous	681b0fea1085efb4525e5296c6f51393b44670ed9620e9cbc45d0abce915a36f
VeriTile.TileLang.Scale.Cursor.resolveSt	3280c156ede69d8adcc4554a2b57baca08fb3dc02b5b7d1166b837ab4c375a7b
VeriTile.TileLang.Scale.Cursor.resolveWait	4bf5a48065c70d03f9663ebd2c500d4f7306fdb878665e0e7f63b627b39a3303
VeriTile.TileLang.Scale.Cursor.rest	e4c1256af4facebae35258864d9ee3e813274d33fa01c436330ba8f16115d816
VeriTile.TileLang.Scale.Cursor.resumeActions	c2518f40b986fe4e4e31b0706ab7162a6f312372272b82aec5f4e7979c1e1a23
VeriTile.TileLang.Scale.Cursor.signals	b577c340b8e9db45fa7802fa312c5de345d8064905e69d82c8e9fdc9282d7ade
VeriTile.TileLang.Scale.Cursor.site	e17e265c5cd4bf6d8e972f916fa034ac104d4ade1dcab979a83caf1cf834f9e5
VeriTile.TileLang.Scale.Cursor.start	cf4886e1bbf3aa2ca852875dfc86714bee690af9465d2ab7d6ee9ea20cd65445
VeriTile.TileLang.Scale.Cursor.terminal	e2c0ba15baadef3fe4cab858c783821159cb3b43caaee3f488300bf1b7b42e65
VeriTile.TileLang.Scale.Cursor.todo	fb0b6bc1325d580d3be271eb138f173555e5e7ead555337e592c8646ebe41b82
VeriTile.TileLang.Scale.Cursor.withWords	78cb01b82687c56b36182467d8f7a937253d061f6a6ef26d340bdb82be4bcb39
VeriTile.TileLang.Scale.Cursor.wordNext	e39061d4584b8626fe4f2819caa27128e921a44bda8299f2f36faac111a30a01
VeriTile.TileLang.Scale.CursorEvent.addWord	937282066efb28b6e344744967bc07b1b3c90f71a1aa4d24a8a55d1c2ff7a004
VeriTile.TileLang.Scale.CursorEvent.atomAdd	ef84be95fb9745ffc7f0b02cfb8f9d735b0aae2b1b67c879b6662376c71c4cd0
VeriTile.TileLang.Scale.CursorEvent.signalGuard	d6dafb5f0c2ef0bee2abfcf74aa2d70253a27a1fc66ec70fe346e64ad61a068d
VeriTile.TileLang.Scale.LocalWord	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.LocalWord.cell	ab55841f87cdaf5696a205278afc3d01b7220d35542b76facb615b05b7446c14
VeriTile.TileLang.Scale.LocalWord.dst	8dee52dab1e1f3934723cd37a1c73b3710de381080b942e82113a0b2ccb07f24
VeriTile.TileLang.Scale.LocalWord.mk	90d440f76bf8e3d55d7a2ca06be858a5e77ae5b5c040849c25c4eee1a6efe259
VeriTile.TileLang.Scale.LocalWord.value	fdc1b0256d79f709ddc9822a9416c74674573cfa273f8afc426d7302cdd97d95
VeriTile.TileLang.Scale.LocalWord.writeback	e30bb72aa41d1ddbcbd2f0497c37d09e5d6344d869f0bf24e8f65cc5a6722d81
VeriTile.TileLang.Scale.Mem.Operation	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.Mem.Operation.atomAdd	8a11ad93895877c3e1197b4976cf14eea4053632af16ec4d582f9ab60de75c92
VeriTile.TileLang.Scale.Mem.Operation.casesOn	25eabe36299a384acf88a1836fe9bbc757a5266fe8a4309ad03b478d5c2fed36
VeriTile.TileLang.Scale.Mem.Operation.ld	ab1cb9fc7efcd811220a4172ad013ff84665422fd03443e0c914d150b76821f2
VeriTile.TileLang.Scale.Mem.Operation.rec	b3449a5be797969ceb59d28b44773790343e3f9b843417b14ccf35c7f4ed6cfc
VeriTile.TileLang.Scale.Mem.Operation.st	8a11ad93895877c3e1197b4976cf14eea4053632af16ec4d582f9ab60de75c92
VeriTile.TileLang.Scale.Mem.Source	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.Mem.Source.casesOn	c31737c7259e55a43c583425341810217d1d7d675bd251f3e370b5ccd1932f0a
VeriTile.TileLang.Scale.Mem.Source.ctorIdx	bb477c4c020bd8f3be3a2cd611aad9fbdc78bc8fbfaa1950c6624e3360f938e4
VeriTile.TileLang.Scale.Mem.Source.deepEPIntranode9ba8a605	9f30e889be125a01fae680d246dee14597f587635fec28bdec86f28c420e8ae2
VeriTile.TileLang.Scale.Mem.Source.rec	bb53020b98abb2b73e6a404857e34ac8f1c2839faacbcd8e75c27c89c0665055
VeriTile.TileLang.Scale.Mem.Source.tileScale71e7145	9f30e889be125a01fae680d246dee14597f587635fec28bdec86f28c420e8ae2
VeriTile.TileLang.Scale.Mem.instDecidableEqSource	617acbb19fdf77ce59a6bf235f89fd7c29c52f4626c5da54e054cc7859890a04
VeriTile.TileLang.Scale.Mem.lower	2de7b31386f24c773cd65e606e8d8393c9fcac4d781440a09555d34ff9ba042a
VeriTile.TileLang.Scale.MemCut.args	9dde009e4d1e7a34d609a73562ebb551e3ded2fbd372f24ee09adc09ffa2d8a0
VeriTile.TileLang.Scale.MemCut.deepEPName	3b69ebb8318594c0112389470ce51ce6dedd21f78316feb252af85794da50140
VeriTile.TileLang.Scale.MemCut.literal	a7d7b7eb2ab94eb0a1c41ec016dda426286c24654f2ac97b53b47601184b5ebf
VeriTile.TileLang.Scale.MemCut.loadValue	deb974555e0928c6d7627c9593d7fbbc9702484afc82a8cd540fe62ab2aa0172
VeriTile.TileLang.Scale.MemCut.naLiteral	7b7c434ee4524bda62e76b775070acac6d069735d87c9daaa9cc5c221486d538
VeriTile.TileLang.Scale.MemCut.peer	50cef0747f8001531c2521f5027bd9826143f62fec6106e43f8a8173d51f6b9a
VeriTile.TileLang.Scale.MemCut.ranksName	3af573b2ba45ce3d72c0f428545f3e68f844eaa03ed4657361841b8629097cfc
VeriTile.TileLang.Scale.MemCut.ranksOf	23342da59206e72d3ca6a9eb8f0b406de09e8c6475f9f7803d3840af8f0a75a4
VeriTile.TileLang.Scale.MemCut.signalCell	4eaa5734837510df66548beace5cd53fae482d1dfbac12d943e5e363cd990b89
VeriTile.TileLang.Scale.MemCut.sourceOf	337775e2cefdaceecc48bbc5b0c0883f128a8bc4d00c0d5bf4cd85a0e15a8cdc
VeriTile.TileLang.Scale.MemCut.storeCell	0d51cd61d3552306c4cf92e5730489fdc00878ef46dd12d334f66636cd14c4db
VeriTile.TileLang.Scale.NamedSyncCut.blockArgsWithNamed	73317cac53a98f1c36929d1542f89b63cba5899abf41ae20639dc943971eb62e
VeriTile.TileLang.Scale.NamedSyncCut.blockEventWithNamed	f56102e31b5f0d6c42f7301f68b0439fafc8be9e45f768ff6bf9fd978528eacb
VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed	6f4110a67a7214f65c54d643c9e73f2f20b22e71e3836f32664d86641406d4d8
VeriTile.TileLang.Scale.NamedSyncCut.half	b43f0afa2d92d132349af589e8b8baaa48ba8523860e7b71eb1da5e0e3d54537
VeriTile.TileLang.Scale.NamedSyncCut.namedArgs	e95e49b8a9e1aae646f23244f7dc30b0fdfb6dff3b63f2976b35b77cefb1b461
VeriTile.TileLang.Scale.NamedSyncCut.namedEvent	23bb1fcbf543a0f192fdffd43de901e23760e00325ce65aca7d2596996b6505e
VeriTile.TileLang.Scale.NamedSyncCut.phaseName	e48016e2ffb777597d575d90bd5b943bcf0b6a9f830563e634afd6e00fb673b2
VeriTile.TileLang.Scale.NamedSyncCut.phaseObject	9582688ffeb33afa43669acd365f05957ff8eb5d4579d873298e7aa23d9290e0
VeriTile.TileLang.Scale.NamedSyncCut.phaseOf	8f4c0b90fe7719742e0b38da2952e2bd7c5480f6fc6610edd00a3eb16e76b1fd
VeriTile.TileLang.Scale.PutCut.Plan	2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e
VeriTile.TileLang.Scale.PutCut.Plan.args	475714129d0854f10763bca01e1155b39fb1f080658b59048654e74663366a22
VeriTile.TileLang.Scale.PutCut.Plan.dst	d1dbe5d4e493e9e36494efd5d1426802f44e880b9eabc8d49e8c2d836403d808
VeriTile.TileLang.Scale.PutCut.Plan.mk	ed1ef8f2dad1e32253cb97f4c1bb47737fd0d431b7888e9593c1454bdae4542d
VeriTile.TileLang.Scale.PutCut.Plan.size	851a6bc50f1ea71e86c1d1de4f71940649e8739fc8f786e4693e7c8bb5695b89
VeriTile.TileLang.Scale.PutCut.Plan.src	07484b1bb668b991772f32fe94104fb62b402aaf522eb79967fa7dd723f7ea09
VeriTile.TileLang.Scale.PutCut.bind	f94bf7d98d9ec1356d947029d57d758b3b75e9c6c08f824594cbcea92bb3fdb4
VeriTile.TileLang.Scale.PutCut.clear	5499c3d8c23849095b582f4cc592e79be12a79a7a5d4e21c3d57588723d6fc16
VeriTile.TileLang.Scale.PutCut.disjoint	3f84db47337df7a018cd3dc65261058d6afaf0b4e0d3eed20f0b0c2707967cbc
VeriTile.TileLang.Scale.PutCut.loadResult	754f5a8992514489959c8e2e19b1952ea433ebeb236f002ced7fef75cbe3f079
VeriTile.TileLang.Scale.PutCut.ofScalar	2a61560a899b55c3c00119a0efb30c345de4350e5a2025f6ccb5d0518a12ba54
VeriTile.TileLang.Scale.PutCut.range	26444df07021a74803b85f6d72ac3d82ecb432f8750b8014588be87a34cb31b5
VeriTile.TileLang.Scale.PutCut.reserved	3a4d7aef434ddd486177a4eefdec15aa1df19fc9d9cecf611cf54d48ce6859fe
VeriTile.TileLang.Scale.PutCut.shift	556722a3f61d2bd097014e4f0b81ded2e8e278a275a2ef5e964c996f2982e481
VeriTile.TileLang.Scale.PutCut.step	a1707ed6c613a45e767ce59942a817a56e1160ab91c173a9b64a0a5cfa5de614
VeriTile.TileLang.Scale.PutCut.stepName	ecf0569e73c818ab9e45d49683a9ea1eec1b6c65ea90f6e8b457c6b14567dde1
VeriTile.TileLang.Scale.PutCut.stepOf	4238a99d62faebb5d1e249b6c6202f26479ec40784962cdf342079e9d1243073
VeriTile.TileLang.Scale.PutCut.supported	54486b70127346b866e29577631d035e657057becd0ce0f7763410d275f8b6e9
VeriTile.TileLang.Scale.PutCut.toScalar	523806d6fd5b08027946ec8bc9e08bd153054985d708f34391e60b2502384a73
VeriTile.TileLang.Scale.PutCut.valueName	e9574f60eed4a9035d082e5c12910fbf857718d7ffafe2b2f19fa7f0f67f8c6f
VeriTile.TileLang.Scale.PutVec.chunk	1bffa0f1c8283a3571931a1dc949c068bf61d65d22e2a15a3c169b4dc7685e6e
VeriTile.TileLang.Scale.PutVec.elem	43c3425026585c5e7cb63c4b1aa2eec95366e80ba6f50088491e86e8ac213529
VeriTile.TileLang.Scale.PutVec.step	e71ad31ff546795861af0b9196fa8da656154a1128574199fcc6304082ea7a7e
VeriTile.TileLang.Scale.PutVec.vectorized	e04934122e9290d64f227b92f50618c69eaa933e12a76cfcd3638adb36b98261
VeriTile.TileLang.Scale.SyncCut.args	2ad0d664065a35101124e57cd967fde65518087ecbec66bcdc69018ebddec378
VeriTile.TileLang.Scale.SyncCut.blockEvent	1b7197726ba465cc97ebe610986ae49aa58cf74706fee880bf75ff4052534081
VeriTile.TileLang.Scale.SyncCut.phaseName	ba225095cd33804f6eccd7ee7b9ea1ef9f1c7fcd634474341ba93ec50efc56c4
VeriTile.TileLang.Scale.SyncCut.phaseOf	02621725a58c2d6cfa185db7a590282e9610b087e33d6df6b3c6478d6cb612ad
VeriTile.TileLang.Scale.SyncCut.threadsName	24daebfe1e3c97cec440b14460bb965ecac10d43d359dad4a2d5a8e86438f86c
VeriTile.TileLang.Scale.SyncCut.threadsOf	969374ddf27d4c48f095d323c7bef34061b70e8ebc852799479fbbed09bc62c8
VeriTile.TileLang.Scale.WaitCut.a6	7b2e818554273a08adebeba97e130fbb47e8a0808a77745eb78cdbf47bebfe56
VeriTile.TileLang.Scale.WaitCut.a6Name	7683d8c1a8490921ec93362eeb26f645873d479a9f90474c121e2850087fad07
VeriTile.TileLang.Scale.WaitCut.strings	5f1ca532a243887cda6970106fe30e2d8e0cd16092d1039c38607ed41423d4c8
VeriTile.TileLang.Scale.WaitCut.threshold	5470c525774a8c8e1616e3dd8ba9f8685ec7b5357d461fedb9e4f8a4163f32d6
VeriTile.TileLang.Statement.loopForm	b8d18995b7f1ae8466a205b7c008db4f4386f54b50979131503be4b7cdaedc5f
VeriTile.TileLang.Statement.tileOp	ee985fa63e4ebece6fa368f630f49da6c7295804c77ec2237d14066a34f53491
VeriTile.TileLang.Statement.tileOpAt	205fea1c554da0ce58eba9663c0ce14058fa814b4e03c9246d724f02a0dc4964
VeriTile.TileLang.SyncOp.ctorIdx	30f99454fdb2ffefe6999a4ceb88b11813371522cf935016595f644cc43808ab
VeriTile.TileLang.Value._sizeOf_1	a464dc8d008e6399bb3df4e3e8da6ce7c5f8ca1683b9e9dd2c9117a587b50ac0
VeriTile.TileLang.Value._sizeOf_3	e66dec8b7a5b27ab6e5468dc70a76c7b09c50cc27b33e7207b41c2ecefd9c268
VeriTile.TileLang.Value._sizeOf_inst	47ec58fb4a564013503c8c7b1d6d01a136861e6539edaf1f039d2abac85c1f07
VeriTile.TileLang.Value.below	571a46ba196cd1ef93891fee5e12794c6d343e8f51e416f0d4435c626da8bbd4
VeriTile.TileLang.Value.below_1	6959e14ee046ab2993da3e7b77ed648d4ebd1254e5e7a7f92fd195e10e20ff32
VeriTile.TileLang.Value.below_2	9523c7cd23eac3b337ac30ef4f90f3bb013be58bd0b851ba222e7904e5fbe722
VeriTile.TileLang.Value.below_3	498fe24381e5503253965dbaf15af0eed2708ae6c2bc833554e855571af3c4d9
VeriTile.TileLang.Value.below_4	741a000e83eec3d8571057b09c716bdda8a8f929748dcceac03dc934c7d56ed8
VeriTile.TileLang.Value.brecOn	1a21be6151304dfcceb09a18989825234847d901d80372421e1b31bbe64dc335
VeriTile.TileLang.Value.brecOn.go	302544f246c9b3dc486bff5613997ffbae5808541c65b3711dd5949c09285d39
VeriTile.TileLang.Value.brecOn_2	b8bd487445dd01dd8399e6ce28bb5a73c08ae47c0b0a798cc761351577d5a2b0
VeriTile.TileLang.Value.brecOn_2.go	a309edf3e19ad1b67ac0bff53eecc67bb585b599a7c58f78f64898ee3b361741
VeriTile.TileLang.Value.brecOn_3	2e24f7d197cc7583a8e0d48f9b07806228221f33d08bf5cf4c52c840f3dd1407
VeriTile.TileLang.Value.brecOn_3.go	6fe7178035f36e8f17cd02c1aa6a0a0c0b343f1673f27beee0d8b39f2aa8301e
VeriTile.TileLang.Value.rec_1	6cbe994c53897373337fbb9c7184a8ec2d28f9a0e120e312dab16b41e49962dc
VeriTile.TileLang.Value.rec_2	9eb2cbf5ec459e37f789b989fe2edf15186247a54ef5416c4f01421e7095fde8
VeriTile.TileLang.Value.rec_3	ac6256df3728810e7c369bd69cd75b6c9d6cc76432e59676af95649542e90cf9
VeriTile.TileLang.Value.rec_4	cf598855f1ca3f5ae28633472c6d370d7d11c720936a400929cdec63b9e1f901
VeriTile.TileLang.instBEqBinary	bd8350d67d3fb82c61a8a0be9fb6fc8e8ba163c5fc2cdb83ef487721b09d1012
VeriTile.TileLang.instBEqBinary.beq	f7ad29001bc9bbc45b86aece49a61b2222a67f2ccf889bafbe71aaee7cb9369a
VeriTile.TileLang.instBEqDim	a0042d79442f2a7e3872836bd43b187e3d76a2a2b11120f5e2afaf5ef06fce6a
VeriTile.TileLang.instBEqDim.beq	4a7d9600de14ace53e3736b7d74fd6a4597cd6110b2dfeb96c20113c6008888b
VeriTile.TileLang.tileSignature?	0dc80bc62b9c187f811bf141b3eaabfece5e7f69899dd91eeb2b2d4ccb28508c
VeriTile.TileLang.tileSignatureAt	4f8ff7a5ecaa6f9e35c719938b1a2633131ec0c4bca5a85cb2f437ce69548b05
_private._.0.VeriTile.Dist.Primitive.instantiateCopy	7f7cc6d4dd5580538bc164d4a44e85fb07698d2e5b9f3d7a980439619f98656f
_private._.0.VeriTile.Dist.Primitive.instantiateResolved	517a2411817a13ee501eb46d53490a352189e4cedd0d07b2822af09f1dbd57ed
_private._.0.VeriTile.Dist.Primitive.instantiateRound	a615e8d4cb361f743bf47ca047c162a56ddd1d2a997ac2c0cffc94b180b56ffe
_private._.0.VeriTile.Dist.Primitive.phaseRound	6ebab9b0178a185a1f5df27129f385bbcc67d4e282cf14f67fec33b71718a138
_private._.0.VeriTile.TileLang.Exec.intBound	5a8af24c49d25d45521b21ab0c1b50a815a321539cfd9dca66b3047081f4c43d
_private._.0.VeriTile.TileLang.Expr.assign	56eaed1a6497158feff8eb61b2421c70004adc63a8b97979682129f2eb39a3d0
_private._.0.VeriTile.TileLang.Expr.binary	e15736d8c559ba8576b2e06e324a7ff7e59a01d8b41bd9036b3de1c2ae7c1823
_private._.0.VeriTile.TileLang.Expr.boolean	711879ba00e806a49076c5238870a8ae59252509524d2548ff993d7a0fb9573d
_private._.0.VeriTile.TileLang.Expr.castTo	1ad025fe587b9fbe1646c4990178bd1167d68d2b92cdc51cefa69c60e113c14e
_private._.0.VeriTile.TileLang.Expr.digits	d7d57fded43e5d6244e764566ab2e4f75c82bddb18e76ccd33214679f8d2dd60
_private._.0.VeriTile.TileLang.Expr.extreme	e1b5d61845722dc52dfa23be573948988a6379239ade88f43e8d311f652d9b7e
_private._.0.VeriTile.TileLang.Expr.floatBinary	2e1b0b008051d1923b37140de84af80e978c921afaf1bc7e4cd257bbd7b8eb1d
_private._.0.VeriTile.TileLang.Expr.floatDType	85ae69171bea88f086a01532de5bf6d8ea30914489c79abaa6cde518a34df520
_private._.0.VeriTile.TileLang.Expr.floatLayer	74cd177c9f837e1e04800b647d98cb1fb8b9987a27c0e7a4fc8e7594e220d714
_private._.0.VeriTile.TileLang.Expr.floatOfTile	9c98fe7b96a100b088dec4d2379c238b3764e20a61197f120058ed4b43a3f3eb
_private._.0.VeriTile.TileLang.Expr.floatPair	307aedc652d912bba5c0afefc8c7af2c8e1a1d91fe07660662e82eceee6a6b9c
_private._.0.VeriTile.TileLang.Expr.floats	6c54954a57e02a7b4546c6251b6f7eb6aa5a5478a5281de6dc525f54dfe1815f
_private._.0.VeriTile.TileLang.Expr.int32	a3f06a1f6341bc7fd8369bfe7d127d005e398d75ce5e496eb3de97871aac1270
_private._.0.VeriTile.TileLang.Expr.intOf	ffa0df3e9195af87a4990db14d2e1c512a5e183a55c4b63e77d3484bce3574d5
_private._.0.VeriTile.TileLang.Expr.integer	7401a119dcf36d238d322a55a866d094f8d65f155baf19086f65d64f03ee6e75
_private._.0.VeriTile.TileLang.Expr.lookupView	8ee5046e00144f2689d7ae53e83efe6421a41b0f41ea1dd8bfdd1f988a555784
_private._.0.VeriTile.TileLang.Expr.narrow	d83ca5656412aa6d0468bb4527973e63c623452921a74235bc40f157e2461b00
_private._.0.VeriTile.TileLang.Expr.negate	9b671845c1521a72a73682f91e3261d899e570a6a5e9df8c5274096b11130f5a
_private._.0.VeriTile.TileLang.Expr.read	b8a68b3f68c957174c53230604c7871a8f1f1eb4e95f6057eecb5a86b8aa485f
_private._.0.VeriTile.TileLang.Expr.scientific	118f7576f10aa7503323882b4edef8dcf56d1b99b6c9e8c87ac52764eaa167db
_private._.0.VeriTile.TileLang.Expr.signed	a553d017c8ee66366c3b0137cf3c5afa8b7049e03f06c66563440000037a803f
_private._.0.VeriTile.TileLang.Expr.target	9f2e17da99dbc2870ca208bf99cbf21c3c0fff3d1e8c16f7a9375b0fe50ff348
_private._.0.VeriTile.TileLang.Expr.unary	3cc4315f2cd78130414b06fad8d0479ef8ba94714a1f9bf05a68ce0b4bbb79f1
_private._.0.VeriTile.TileLang.Expr.wider	ed9758c8373db45ba88950c0604faabda66ade4d3ba42f24de4585c4286e0262
_private._.0.VeriTile.TileLang.LoopForm.extents	4fff1112844caf043a27d322d06dc3732bb57bf11633a926d48af3c6d7a1225a
_private._.0.VeriTile.TileLang.LoopForm.keyword	2f246a69a2f0772665c09441def0507d3271b99ced5332cb3921e9ac987f5903
_private._.0.VeriTile.TileLang.LoopForm.single	53f9618692c8f2680f8d342132bb00bfdb4de82123588010adc3b7ee4e936780
_private._.0.VeriTile.TileLang.LoopForm.span	ab4560ff1bdbe2e65b217c9de3b8e6fe31d7ed1ec2ab43d99e80cdad27fedfdd
_private._.0.VeriTile.TileLang.Ops.boolOperand	b4ea16fda0d403a72ef1a4bfc25c550d916881fd951de3f6c7477aaefc381290
_private._.0.VeriTile.TileLang.Ops.checkMatrix	eae5088643fe63025eb1a128f99aa6135a22fb85c69417523c27edda1e24a0fa
_private._.0.VeriTile.TileLang.Ops.copyOperand	8dfed0fbae7354d06ba82a59e0381ac10a07b702dcb238f8482d1586462017b6
_private._.0.VeriTile.TileLang.Ops.dimOperand	094deb2ae0acb9a8b8abb6ae90029ed74316ad76114cb2618970707efe0d1e31
_private._.0.VeriTile.TileLang.Ops.fillValue	6f663075a912988ded4815ff19ca33fe30bd03eb0edb9fa2d6ab37b82367b803
_private._.0.VeriTile.TileLang.Ops.floatFillMax	8b4aed164f68b206528adf43a1cbf1f29ee269368dfa38d475dc76887cd5a4dc
_private._.0.VeriTile.TileLang.Ops.originRanges	8e946f85ad20ed80c0b48334ba2258bfc66749fb736affdf4d5942bb3124ca9f
_private._.0.VeriTile.TileLang.Ops.regionOperand	b811a46a622ebb1cca9c0656d61ed7e3a8fa4fe584c3edfcc5123fc555ab36dc
_private._.0.VeriTile.TileLang.Ops.scaleBuilder	d68e0b3bed2ce05e102e25a938e33b7aec0de04c0808baf0292cdec35d4a0f31
_private._.0.VeriTile.TileLang.Scale.Cursor.resolveAtom	458bfc53ce91700e4b2631301717da45059955bb8f677f17733943e2eb455379
_private._.0.VeriTile.TileLang.Scale.Cursor.resolveGuard	95283139912cae876bcf6706346a798eb384bc73eec803e9a145adbd7e1fb336
_private._.0.VeriTile.TileLang.Scale.Cursor.wordAt	5d7bbcec81633f024db5fa1f017bc4336e0ea23740475f7dcd23cb16d3728c10
_private._.0.VeriTile.TileLang.Scale.CursorEvent.result	f835746d1dd91326655a34768540c4bac4e77f9fc1e7ea407c8c4971302b0bb0
_private._.0.VeriTile.TileLang.Scale.LocalWord.store	3649563f2fdacc18ef9a05d0999257266f5dc6eba2066615a3fe9a2f52f1f5cd
_private._.0.VeriTile.TileLang.Scale.Mem.access	48ce95ed4262c8ff29a598cf741f86324e2182c941411372f92dd0b8bc5712b7
_private._.0.VeriTile.TileLang.Scale.Mem.parseScope	4b992226183f3f3ed13d6dffcbfc60064ff7ceca726a63cb31e88c684d9957e3
_private._.0.VeriTile.TileLang.atomAddSig	1c22b48f0c505ddf80e2d59fbaa4320f3ee244df849ed9ca3947868506bec7b8
_private._.0.VeriTile.TileLang.ncDefaultsOK	fd26073ae27b6209d1b77c3b52a72afbf0c3ed556aa392d20e2c02fa6602e593
_private._.0.VeriTile.TileLang.scaleArg?	0bc7e9fd4f1bb0770d86e89227c5e1f6bd42bde1a9edc6eafb27977b560484c2
```

</details>

### Read-Only Reproduction Snippet

```python
import sys
sys.path.insert(0, "scripts")
import check_frozen_statements as cfs

CANDIDATES = [
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter", "VeriTile.Dist.Event.TileLangNamedBarrier", "-", "candidate"),
    ("VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq", "VeriTile.TileLang.Scale.NamedSyncCut", "-", "candidate"),
    ("VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named", "VeriTile.TileLang.Scale.NamedSyncCut", "-", "candidate"),
    ("VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject", "VeriTile.TileLang.Scale.NamedSyncCut", "-", "candidate"),
    ("VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec", "VeriTile.TileLang.Scale.NamedSyncCut", "-", "candidate"),
    ("VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale", "VeriTile.TileLang.Scale.NamedSyncCut", "-", "candidate"),
]
_, old_def_rows = cfs.read(cfs.DEFINITIONS, cfs.DEFINITION_HEADER)
old_defs = {n: d for n, d in old_def_rows.values()}
stmts, deps, _ = cfs.elaborate(CANDIDATES, jobs=4)
assert all(old_defs[n] == deps[n] for n in set(old_defs) & set(deps))
print("Statements:", len(stmts), "Overlap:", len(set(old_defs) & set(deps)), "New defs:", len(set(deps) - set(old_defs)))
```

---

## 5. Proposed `PrimitiveSources.md` §5.10 / §7 Sign-Commit Text (Draft — Not Applied)

### Proposed §5.10 rows (updating `sync_threads` and `named_barrier_arrive`)

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `sync_threads` (with both operands `barrier_id, arrive_count`) | b | E-TL5, E-TL6 (docstring at `35850c06`); TileScale `9ba8a605`/`71e7145` | TL-INSTR, TL-BUILTIN | TileScale: **A4 + A5(b)**; base TileLang: explicit premise (or `<TBD>` if registered) | Without operands: stays D8 on `blockPhaseId named W`. With both operands (`id ∈ named`, `0 < count ≤ threads`, `0 < epoch`): one CTA-scope release arrival and CTA-scope acquire wait for `epoch · count` on `namedPhaseObject named W c id` — sharing `Counter.phase c (blockPhaseId named W)` when `id = 0` (owner decision (c)) and using `Counter.phase c id` when `id ≠ 0` (agrees with signed `Instances.tileNamedBarrier` for `id ≠ 0`). |
| `named_barrier_arrive` | b | E-TL6 (docstring at `35850c06`) | TL-BUILTIN | explicit premise (or `<TBD>` if registered) | With `id ∈ named`, `0 < count ≤ threads`: one-sided CTA-scope release arrival (`add 1`) on `namedPhaseObject named W c id` (sharing `blockPhaseId` when `id = 0`), with no wait and no acquire. |

### Owner Decisions (Owner List 82 Item 5) & Remaining Base-TileLang Decision

1. **A4 "Event interface" sentence and `Instances.tileNamedBarrier` — answered (a), owner list 82 item 5:** Row 3 (`namedBarrier_eq_tileNamedBarrier`) keeps `x.barrierId ≠ 0`, and signed `VeriTile/Dist/Event/Instances.lean` (`tileNamedBarrier`) and A4's "Event interface" field in `documents/dist/PrimitiveSources.md` stay unchanged (no edit to A4). **Disclosed deliberate deviation under owner decision (c):** A4's unchanged Event-interface sentence says `Event.bump` and `Event.wait` on `Counter.phase c id`, whereas at `id = 0` this model places the event on the plain barrier's `Counter.phase c (blockPhaseId named warps)` instead.
2. **Per-kind tally and threshold on shared counter `id = 0` — answered (a), owner list 82 item 5:** `NamedSyncCut.phaseName 0` and `SyncCut.phaseName` remain separate per-thread tallies acting on the shared counter `blockPhaseObjectWithNamed`. Each kind's arrivals can satisfy the other kind's waits (which never adds a spurious ordering).
   - **Draft `LimitsRegister.md` row (for coordinator registration on sign-off):**
     - **ID:** `<next DL-number, assigned by coordinator>`
     - **Scope:** TileLang / TileScale named barrier `id = 0` sharing the plain `T.sync_threads()` counter (`VeriTile/Dist/Event/TileLangNamedBarrier.lean`, `VeriTile/TileLang/Scale/NamedSyncCut.lean`; owner list 81 item 11 (c), owner list 82 item 5 (a)).
     - **Statement:** On the shared id-0 counter, `T.sync_threads()` waits for `(k/2 + 1) * threads` and `T.sync_threads(0, n)` waits for `(k/2 + 1) * n`, each on its own per-thread tally. No completion claim is made for a CTA that uses both.
     - *(GPU evidence: `id0_with_ordinary` is empty in all 12 tests of `deepep-namedbar-id-001` at `5480b87a5`, so this draft row names no kernel and remains a general scope statement.)*
3. **Base-TileLang A-number (only if a base TileLang kernel enters scope):** For TileScale K25 (`DD:410, 461, 509`), K26 (`DD:652, 703, 738`), and K28 (`DC:216`), **existing registered A4 (`sync_threads_group_barrier`) and A5(b) (`tilescale_barrier_orders_memory`)** are carried explicitly by `Cursor.namedSyncThreads_round_tileScale` (row 12, witnessed at `id = 0` by `dd410_round_id0_tileScale`) and `TileLangNamedBarrier.namedBarrier_eq_tileScale`. **Disclosed deliberate deviation under owner decision (c):** K25, K26, and K28 all execute `id = 0` at rank 0; at `id = 0`, the model's event lies on `Counter.phase c (blockPhaseId named warps)` rather than `Counter.phase c 0` as A4's unchanged Event-interface sentence reads (owner list 82 item 5 (a) kept A4's text unchanged). The Lean premises `sync_threads_group_barrier` and `tilescale_barrier_orders_memory` are opaque, so the statements remain unchanged.

### GPU Batch Evidence (`deepep-namedbar-id-001`, `#2919`, Judged PASS)

- **Bundle & judgment:** `deepep-namedbar-id-001` (`#2919`, request commit `95e8bedf7`, `gpu-results` commit `5480b87a5`, judged **PASS** in `8066764083`; pinned TileScale `9ba8a605` on `sm_90`, `num_sms = 20`, 12/12 compile-only tests `ok` and `reported`).
- **Ids per kernel & geometry (`r2` / `r4` / `r8`, `r8_h7168`):**
  - **K25 (`DD:410` even CTAs, `DD:461`/`DD:509` odd CTAs):** rank-numbered ids `0–1` / `0–3` / `0–7` (counts `384` / `192` / `96`); no `__syncthreads()`.
  - **K26 (`DD:652` even CTAs, `DD:703`/`DD:738` odd CTAs):** rank-numbered ids `0–1` / `0–3` / `0–7` (counts `384` / `192` / `96`); no `__syncthreads()`.
  - **K28 (`DC:216` even sender CTAs; `DC:237` odd receiver CTAs):** rank-numbered ids `0–1` / `0–3` / `0–7` (counts `384` / `192` / `96`) in even CTAs; plain `__syncthreads()` (id `0`, count `768`) only in odd CTAs (`same_id_other_ctas`, `shared_ctas: ""`).
- **Collisions & same-CTA id-0 mixing:** `collisions: []`, `ids_1_2_collision: false`, and `id0_with_ordinary` is empty in all 12 tests (no `AllReduce`, no constant partial sync, no inline or cutlass barrier, no `bar.arrive`). Reading (c) is never exercised by two kinds in one CTA in K25, K26, or K28 at these geometries.
- **Scope limits:** Compile-only at `sm_90`, these four geometries, and `num_sms = 20`. Does not cover runtime behavior, other geometries or SM counts, or kernels emitting `AllReduce` or constant partial syncs (`T.reduce_*`, `T.cumsum`, `T.gemm`).

---

## 6. Verbatim `#print_trust_assumptions` & `#axiomsClean` Audit

All `#guard_msgs` pins elaborated with exit 0:

```text
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync_id0:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_aliasing_id0:
  none
Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness:
  tilelang_barrier_phase_reading (semantic source)
Trust assumptions used by VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq:
  none
Trust assumptions used by VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject:
  none
Trust assumptions used by VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named:
  none
Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec:
  none
Trust assumptions used by VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round:
  none
Trust assumptions used by VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id1_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_closed:
  none
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_k25_id0:
  none
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_aliases_named_id0:
  none
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_ne_named_id3:
  none
Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.resolveNamedBarrier_k25_spec:
  none
```

Every theorem in `VeriTile.Dist.Event.TileLangNamedBarrier`, `VeriTile.TileLang.Scale.NamedSyncCut`, `tests.lean.dist.TileLangNamedBarrierWitness`, and `tests.lean.TileLangScaleNamedSyncCut` passes `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`).

---

## 7. Verbatim Live RED Mutation Record

Temporary mutation: changed `if id = 0` to `if id = 1` in `TileLangNamedBarrier.namedPhaseObject`, ran `lake build VeriTile.Dist.Event.TileLangNamedBarrier` (exit code **1**), then reverted cleanly and rebuilt all 4 modules to green (`Build completed successfully`, exit code **0**):

```text
RED_MUTATION_RC=1
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:193:13: Insufficient number of fields for `⟨...⟩` constructor: Constructor `Eq.refl` does not have explicit fields, but 5 were provided
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:194:2: `simp` made no progress
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:232:4: Type mismatch: After simplification, term
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:233:4: Type mismatch: After simplification, term
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:401:8: Type mismatch
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:409:10: Type mismatch
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:491:0: VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier: DISALLOWED axioms [sorryAx] (sorryAx ⇒ fake proof)
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:492:0: VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter: DISALLOWED axioms [sorryAx] (sorryAx ⇒ fake proof)
error: VeriTile/Dist/Event/TileLangNamedBarrier.lean:507:0: VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint: DISALLOWED axioms [sorryAx] (sorryAx ⇒ fake proof)
error: Lean exited with code 1
error: build failed
POST_REVERT_RC=0
```

---

## 8. Verbatim Sign-Package Verification Check Outputs

### 8.1 Read-only `check_frozen_statements.elaborate` report (at `fork/main` `4fabd044f`)

```text
CANDIDATE_STATEMENTS=12
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq	VeriTile.Dist.Event.TileLangNamedBarrier	d6cfaaf44c60038d8275e24df2d665c27a8bfe7274d9d55cc21fc77bce69601b
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq	VeriTile.Dist.Event.TileLangNamedBarrier	1195c7d383af9ec90dca19b620d250bc5ae0a768018e26fdf4181a374bc310ef
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier	VeriTile.Dist.Event.TileLangNamedBarrier	4ef069a0211d5d8b7a636364eaa95bd346bc4570f858adf315566d02e3359dab
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint	VeriTile.Dist.Event.TileLangNamedBarrier	a15802e8542b7669c405ae4be809a98b80293b33f4a030674cb477d0b427caa7
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait	VeriTile.Dist.Event.TileLangNamedBarrier	52c161f5e14d4a78b2f180e0e2e1f95ec63d110e1b5f72b742cd5ecf78feb6df
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading	VeriTile.Dist.Event.TileLangNamedBarrier	ff635a447ee5ec02cb40a38e8a9637debc6f6184a0721e00e11d8c92d30e621c
STMT	VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter	VeriTile.Dist.Event.TileLangNamedBarrier	ec26c489fce705e0447527f0b74458ce00524e26139e1fd2864cc7035a9d6fc4
STMT	VeriTile.TileLang.Scale.NamedSyncCut.namedEvent_eq	VeriTile.TileLang.Scale.NamedSyncCut	5cddfef16b698fd635f1ef27832274897adad902ff306ea6f3c9082fe5ce2b84
STMT	VeriTile.TileLang.Scale.NamedSyncCut.blockPhaseObjectWithNamed_ne_named	VeriTile.TileLang.Scale.NamedSyncCut	6cd92589993b395ba917b46569a5dff1e6b7b4fd85e6d58d5e76d2188c9fe214
STMT	VeriTile.TileLang.Scale.NamedSyncCut.namedHalf_id0_eq_blockPhaseObject	VeriTile.TileLang.Scale.NamedSyncCut	dc5aae59aa99e3e48f153e433b22e208ba007513e5f6cc12627c70946087fd22
STMT	VeriTile.TileLang.Scale.Cursor.resolveNamedBarrier_spec	VeriTile.TileLang.Scale.NamedSyncCut	72d0b581633d55f8c17b745e3e45dc8240a57df5509b237270d27d4851812b93
STMT	VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale	VeriTile.TileLang.Scale.NamedSyncCut	202b56f719cace010a2ca18d6527e4b5ae33d6d12ff1f0ec2b56ee6f2a84e4e3
EXISTING_DEFS_CHECKED=503
EXISTING_DEFS_CHANGED=0
NEW_DEFS_EVENT_ROWS=15
NEW_DEFS_SCALE_ROWS=533
NEW_DEFS_TOTAL=548
```

### 8.2 `check_frozen_witnesses.py` dry-run on temporary table copies

```text
[trust-premise] VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading (VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness): shared registered trust assumption(s): r₁ : VeriTile.Dist.Assumption.tilelang_barrier_phase_reading
[trust-premise] VeriTile.TileLang.Scale.Cursor.namedSyncThreads_round_tileScale (VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale): shared registered trust assumption(s): hA4 : VeriTile.Dist.Assumption.sync_threads_group_barrier; hA5 : VeriTile.Dist.Assumption.tilescale_barrier_orders_memory
[ok] dry-run ledger check: 477 total signed statements (465 signed + 12 candidate rows), 0 ledger errors, 0 new PROP_PREMISE_EXEMPT entries, 12/12 candidate witnesses verified by check_frozen_witnesses.LEAN
```

### 8.3 `python3 -B scripts/check_frozen_base.py --main fork/main` (exit 0)

```text
[ok] frozen tables keep every row of the merge base 4fabd044f4f9 with fork/main (465 FrozenStatements.tsv row(s), 0 new; 6600 FrozenDefinitions.tsv row(s), 0 new; 0 PENDING name(s), 0 new; 3 SELF_WITNESSED name(s), 0 new; 18 PROP_PREMISE_EXEMPT entry(s), 0 new; 0 hosted-skip module(s), 0 new)
```

### 8.4 `python3 -B scripts/check_frozen_impact.py --base fork/main` (`[RUN]`, 0 frozen-closure overlap)

```text
[RUN] lane does not contain the pinned main base
```

(`check_frozen_impact.py` returns `[RUN]` whenever `lakefile.toml` changes to register a new test module. Independently, the transitive import closure of all frozen modules in `FrozenStatements.tsv` contains **none** of `VeriTile.Dist.Event.TileLangNamedBarrier`, `VeriTile.TileLang.Scale.NamedSyncCut`, `tests.lean.dist.TileLangNamedBarrierWitness`, or `tests.lean.TileLangScaleNamedSyncCut`.)

### 8.5 `python3 -B scripts/check_registry_affected_kernels.py` (exit 0)

```text
Registry check OK: AST call-graph trace matches A1/A2/A9 across 14 targets (18 vendored modules); all 28 §7 Statement SHA-256 pins and Lean registrations match; §10 'Not checked' closure table valid.
```

### 8.6 `python3 -B scripts/check_assumption_citers.py` (exit 0)

```text
A17/A18 citers match the owner-signed allowlist (6 declarations); signed Statement hashes match.
```
