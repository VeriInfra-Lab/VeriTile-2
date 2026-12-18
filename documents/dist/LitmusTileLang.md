# TileLang and TileScale litmus table (S8.3)

This table extends [LitmusTable.md](LitmusTable.md) (S8.1, #71) and
[LitmusResults.md](LitmusResults.md) (S8.2, #72) with 20 focused litmus entries
for the TileLang and TileScale front ends: 10 entries for base TileLang
(`TL-01` to `TL-10`) and 10 entries for TileScale (`TS-01` to `TS-10`), ticket
S8.3 (#277). Every entry has a closed, kernel-checked Lean formalization and
model proof in [`tests/lean/dist/LitmusTileLang.lean`](../../tests/lean/dist/LitmusTileLang.lean).

**Claim boundary:** These 20 litmus entries validate hand-transcribed
event-level `Dist.Launch` cuts against the model's documented readings and
named assumptions; none of them has been executed on a GPU, and TileScale
front-end admission (`T.ld`, `T.st`, `T.wait_*`, #1606) remains owner-deferred.
Accordingly, all TileScale entries use hand-written `Dist.Launch` encodings
aligned with [`VeriTile/TileLang/Scale/Mem.lean`](../../VeriTile/TileLang/Scale/Mem.lean)
and [`VeriTile/TileLang/Scale/Comm.lean`](../../VeriTile/TileLang/Scale/Comm.lean),
matching the convention of K-M.16 (#195,
[`bench/tilelang/moe/moe_reduce_rs/REPORT.md`](../../bench/tilelang/moe/moe_reduce_rs/REPORT.md)).

Vocabulary: [PrimitiveSources.md](PrimitiveSources.md) for the primitives,
their patterns, evidence items `E-…`, weakest rules W1 to W6, decisions D1 to
D9, inferences I1 to I11, and named assumptions A1 to A25;
[LitmusTable.md](LitmusTable.md) for evidence items `L-…` and the mark system;
[`Event.lean`](../../VeriTile/Dist/Event.lean),
[`Access.lean`](../../VeriTile/Dist/Event/Access.lean),
[`Counter.lean`](../../VeriTile/Dist/Event/Counter.lean),
[`TileLangSync.lean`](../../VeriTile/Dist/Event/TileLangSync.lean), and
[`HB.lean`](../../VeriTile/Dist/HB.lean) for `Event`, `Mode`, `Counter`,
`HB`, `DataRace`, and `DRF`; [TileLangSubset.md](../TileLangSubset.md) and
[TileScaleSubset.md](TileScaleSubset.md) for the admitted TileLang and
TileScale subsets.

## 1. Rules

**Sources** (hard constraints of the map, issue #1). Only four documentation
families are cited:

- Base TileLang documentation, programming guides, and docstrings at pinned
  commit `35850c06875bcc84751417982bf7b4d662bafdbc` (`35850c06`).
- TileScale documentation, programming guides, and docstrings at the API pin
  `71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e7145`) and the DeepEP v1
  port pin `9ba8a605d347f600a95d0275e2639cb00122c084` (`9ba8a605`).
- The CUDA C++ memory model (libcu++, `CU-MM`, `CU-AT`, `CU-FE`,
  `cuda::barrier`) and the CUDA Programming Guide language-level
  synchronization clauses (`CU-PG`, admitted 2026-11-21).
- The NVSHMEM 3.6.5 API documentation (`NV365-*`), version of record.

No PTX documentation is cited, no lower-level instruction manual or ISA litmus
test is reused, and front-end source files are used only as section 1 of
[PrimitiveSources.md](PrimitiveSources.md) permits (names, parameter lists,
defaults, and docstrings).

**Marks.** Each row carries one mark from the four-value system of
[LitmusTable.md](LitmusTable.md#1-rules):

| Mark | Meaning |
| --- | --- |
| `Q` | Decided by the quoted documentation sentences alone |
| `R(x)` | Decided only under `x`, a reading, decision, or registered assumption of [PrimitiveSources.md](PrimitiveSources.md) (such as D8, A1, A3, A8, A19) |
| `N` | Not decided by documentation; takes the weakest treatment (W1 to W6) |
| `D2` | The two readings of decision D2 (`.global` vs `.ownRank`) give different outcome sets; both are stated and proved |

The `R(x)` conditions are documentation-level: the hand-written Lean cuts adopt
them through the event modes they choose (for example `.atomic .sys` or CTA
release/acquire mbarrier modes), so `#print_trust_assumptions` on the row
theorems reports `none` (while `tl01_sync_lowering`, which invokes the library
lowering in [`TileLangSync.lean`](../../VeriTile/Dist/Event/TileLangSync.lean),
carries `tilelang_barrier_phase_reading` / A19 explicitly).

**Outcomes.** "Allowed" gives the set of final values permitted by the
documentation under the row's mark; all other values are forbidden. "Undefined
behaviour" (`UB`) denotes a data race of the CUDA C++ memory model (`E-CU2`) or
a conflict of the NVSHMEM memory model (`L-NV3`), which the model reports as a
reachable `DataRace` (`¬ DRF`). On UB rows, raw reachable values (such as a
stale `0`, an overwritten pipeline slot, or a lost update) are reported as
witnesses of observable corruption, never as a restriction on UB.

**Condition P-ATOM (A8).** Cross-GPU system-scope CUDA atomics (`T.st`, `T.ld`,
`T.wait_eq`, `T.wait_ge`, `T.atom_add` at `scope="sys"`) are atomic only under
the platform condition `L-CU5` / `E-CU5`
(`cudaDevP2PAttrNativeAtomicSupported == 1` between each accessing device and
the resident device), registered as assumption A8 (`p2p_native_atomic_supported`).
Single-GPU atomics (`TL-08`) satisfy the single-GPU clause of `E-CU5` without
requiring P2P native atomics.

**Hand-written TileScale encoding notice (#1606).** Because TileScale front-end
admission for `T.ld`, `T.st`, and `T.wait_*` (#1606) is owner-deferred, all
TileScale rows (`TS-01` to `TS-10`) are formalized as hand-written
`Dist.Launch` event cuts in
[`LitmusTileLang.lean`](../../tests/lean/dist/LitmusTileLang.lean), following
the same pattern as K-M.16 (#195). Each primitive's event shape is checked
against the signed/library lowering rows in
[`Scale/Mem.lean`](../../VeriTile/TileLang/Scale/Mem.lean) and
[`Scale/Comm.lean`](../../VeriTile/TileLang/Scale/Comm.lean). Likewise, the
TileLang mbarrier, warp-specialization, and block-barrier event shapes are
checked against
[`TileLangSync.lean`](../../VeriTile/Dist/Event/TileLangSync.lean) (A19 and D8).

## 2. Sources

Source IDs from [PrimitiveSources.md §3](PrimitiveSources.md#3-sources) and
[LitmusTable.md §2](LitmusTable.md#2-sources) are reused verbatim. Paths with
prefix `TL:` are in TileLang at `35850c06875bcc84751417982bf7b4d662bafdbc`,
prefix `TS:` in TileScale at `71e71457d40ed6e6a2dad297936bfdbff21d104b`, and
prefix `TS9:` in TileScale at `9ba8a605d347f600a95d0275e2639cb00122c084`.

| ID | Source |
| --- | --- |
| TL-BUILTIN | `TL:tilelang/language/builtin.py` (docstrings of `mbarrier_arrive`, `mbarrier_expect_tx`, `mbarrier_wait_parity`, `sync_threads`) |
| TL-COPY | `TL:tilelang/language/copy_op.py` (docstring of `tma_copy`) |
| TL-ALLOC | `TL:tilelang/language/allocate.py` (docstring of `alloc_barrier`) |
| TL-WS | `TL:tilelang/cuda/language/warpgroup.py` (docstring of `WarpSpecialize` and alias `ws`) |
| TL-INSTR | `TL:docs/programming_guides/instructions.md` (`sync_threads`, barriers, parity ops) |
| TL-LOOP | `TL:tilelang/cuda/language/loop.py` (`Parallel`) and `TL:tilelang/language/loop.py` (`Pipelined`, docstrings and signatures) |
| TL-ATOM | `TL:tilelang/cuda/language/atomic.py` (`atomic_add` signature and docstring) |
| TL-R9 | `TL:examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py` (census root 9 warp-specialized mbarrier pipeline) |
| TS-API | `TS:docs/distributed_api_reference.md` |
| TS-COMM | `TS:tilelang/language/distributed/comm.py` (docstrings of `put_block`, `get_block`, `ld`, `st`, `atom_add`) |
| TS-SYNC | `TS:tilelang/language/distributed/sync.py` (docstrings of `wait_eq`, `wait_ge`, `sync_blocks`, `barrier_blocks`) |
| TS-BUILTIN | `TS:tilelang/language/builtin.py` (docstrings of `sync_threads`) |
| TS-INSTR | `TS:docs/programming_guides/instructions.md` |
| TS9-DEEPEP | `TS9:examples/distributed/deepseek_deepep/deepep.md` |
| CU-MM | libcu++, Memory model: <https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html> |
| CU-AT | libcu++, `cuda::atomic`: <https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/synchronization_primitives/atomic.html> |
| CU-FE | libcu++, `cuda::atomic_thread_fence`: <https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/synchronization_primitives/atomic/atomic_thread_fence.html> |
| CU-PG | CUDA Programming Guide v13.5, §5.4.4.1 Thread Block Synchronization Functions (`__syncthreads()`) |
| NV365-ORD | NVSHMEM 3.6.5, Memory Ordering: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/ordering.html> |
| NV365-MM | NVSHMEM 3.6.5, Memory Model: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/mem-model.html> |
| NV365-RMA | NVSHMEM 3.6.5, Remote Memory Access: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/rma.html> |
| NV365-SIG | NVSHMEM 3.6.5, Signaling Operations: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/signal.html> |
| NV365-SYNC | NVSHMEM 3.6.5, Point-To-Point Synchronization: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/sync.html> |
| NV365-COLL | NVSHMEM 3.6.5, Collective Communication: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/gen/api/collectives.html> |
| NV365-USE | NVSHMEM 3.6.5, Using NVSHMEM: <https://archive.docs.nvidia.com/nvshmem/api/3.6.5/using.html> |

## 3. Evidence items reused and added

All items `E-CU1` to `E-CU7`, `E-NV1` to `E-NV15`, `E-NV26`, `E-TS1` to `E-TS19`,
and `E-TL1` to `E-TL8` are quoted in [PrimitiveSources.md §4](PrimitiveSources.md#4-evidence);
items `L-NV1` to `L-NV14`, `L-CU1` to `L-CU6`, and `L-TS1` to `L-TS4` are quoted
in [LitmusTable.md §3](LitmusTable.md#3-evidence-added-by-this-table). This
table adds three base TileLang items from the pinned `35850c06` sources:

- **L-TL1** (`TL-LOOP`, `Parallel` and `Pipelined`). `T.Parallel` declares a
  parallel loop whose iterations execute concurrently across threads within a
  kernel body; non-interference of distinct iterations is the loop obligation
  formalized in [`Parallel.lean`](../../VeriTile/TileLang/Parallel.lean).
  `T.Pipelined(stop, num_stages=...)` schedules a multi-stage software pipeline
  over `num_stages` ring slots; correctness across stage reuse requires the
  consumer of an earlier phase to release each slot before the producer
  overwrites it (cf. `E-TL3` example comment "Producer waits for consumer to
  finish previous iteration" and `TL-R9`).
- **L-TL2** (`TL-ATOM`, `atomic_add`). `T.atomic_add(dst, value, ...)` performs
  an atomic addition into `dst` (matching `E-TS11`: "Atomically add `value`
  into `dst`"). No cross-GPU scope is documented in `TL-ATOM`; within a single
  GPU, `E-CU1` and `E-CU5` (single-GPU clause) make concurrent device-scope
  atomic updates race-free (`Ops/Atomic.lean`).
- **L-TL3** (`TL-R9`, census root 9 `matmul` loop). Two warp-specialized roles
  (`T.ws(1)` producer, `T.ws(0)` consumer) share a 2-stage ring of shared tiles
  guarded by paired `full` (`mbars[ko % num_stages]`) and `empty`
  (`mbars[ko % num_stages + num_stages]`) barriers: the producer waits on
  `empty` with inverted parity, issues `T.tma_copy(..., barrier=full)` and
  `T.mbarrier_arrive(full)`, while the consumer waits on `full`, reads the
  shared tile, and arrives on `empty`.

## 4. Summary

20 rows: 10 TileLang (`TL-01` to `TL-10`) and 10 TileScale (`TS-01` to `TS-10`).
All 20 rows are proved in
[`tests/lean/dist/LitmusTileLang.lean`](../../tests/lean/dist/LitmusTileLang.lean)
(`DRF` + exact final outcome + forbidden stale outcome unreachable for every
safe row; reachable `DataRace` / `¬ DRF` + raw corruption witness where
applicable for every UB row; both readings for the `D2` row `TS-03`).

### 4.1 TileLang entries (10)

| Row | Construct | Example | Expected | Mark | Lean theorem(s) |
| --- | --- | --- | --- | --- | --- |
| TL-01 | `T.ws` + `mbarrier` + `tma_copy` | Warp-specialized producer TMA-loads `smem` and arrives on `full`; consumer waits parity and reads | `42` (DRF; `0` forbidden) | `R(A19)` | `tl01_drf`, `tl01_completes`, `tl01_outcome`, `tl01_no_stale` |
| TL-02 | `T.ws` + `mbarrier` (missing wait) | Producer stores `smem` and arrives on `full`; consumer reads `smem` without `mbarrier_wait_parity` | UB (`DataRace`; stale `0` reachable) | `Q` | `tl02_not_drf`, `tl02_stale_reachable` |
| TL-03 | `T.ws` + `mbarrier` (missing arrive) | Producer lane writes `smem` without arriving; sibling lane arrives so consumer wait fires early | UB (`DataRace`; stale `0` reachable) | `R(A19)` | `tl03_not_drf`, `tl03_stale_reachable` |
| TL-04 | `T.Pipelined` (2-stage safe) | 2-stage double-buffered handover across 3 iterations (`ko = 0, 1, 2`) with `full` and `empty` barriers | `[11, 22, 33]` (DRF; overwritten slot forbidden) | `R(A19)` | `tl04_drf`, `tl04_completes`, `tl04_outcome`, `tl04_no_overwrite` |
| TL-05 | `T.Pipelined` (reuse without wait) | 2-stage pipeline where producer omits `empty[0]` wait before overwriting stage 0 at `ko = 2` | UB (`DataRace`; `out[0] = 33` reachable) | `R(A19)` | `tl05_not_drf`, `tl05_overwrite_reachable` |
| TL-06 | `T.Parallel` (disjoint lanes) | Two CTA lanes execute `B[i] = A[i] + 1` on disjoint indices `0` and `1` | `[11, 21]` (DRF) | `Q` | `tl06_drf`, `tl06_completes`, `tl06_outcome` |
| TL-07 | `T.Parallel` (aliased lanes) | Two CTA lanes write conflicting values `10` and `20` to the same cell `C[0]` | UB (`DataRace`; `10` and `20` both reachable) | `Q` | `tl07_not_drf`, `tl07_both_values_reachable` |
| TL-08 | `T.atomic_add` (cross-CTA) | Two CTAs on rank 0 execute `T.atomic_add(acc, 3)` and `T.atomic_add(acc, 7)` from `acc = 2` | `12` (DRF; lost updates `5`/`9` forbidden) | `Q` | `tl08_drf`, `tl08_completes`, `tl08_outcome`, `tl08_no_lost_update` |
| TL-09 | Plain non-atomic RMW | Two CTAs on rank 0 perform plain load-add-store on `acc` instead of `T.atomic_add` | UB (`DataRace`; lost updates `5`/`9` reachable) | `Q` | `tl09_not_drf`, `tl09_lost_update_reachable` |
| TL-10 | `T.sync_threads()` | Thread 0 stores `42` to `smem[0]`; CTA calls `T.sync_threads()`; thread 1 loads `smem[0]` | `42` (DRF; `0` forbidden) | `R(D8)` | `tl10_drf`, `tl10_completes`, `tl10_outcome`, `tl10_no_stale` |

### 4.2 TileScale entries (10)

All 10 TileScale rows use hand-written `Dist.Launch` encodings because
TileScale front-end admission of `T.ld`, `T.st`, and `T.wait_*` (#1606) is
owner-deferred.

| Row | Construct | Example | Expected | Mark | Lean theorem(s) |
| --- | --- | --- | --- | --- | --- |
| TS-01 | `T.put_block` + `T.st` + `T.wait_eq` | Rank 0 copies `42` via `T.put_block` and publishes `T.st(sys, release)`; rank 1 calls `T.wait_eq(sys, acquire)` and loads | `42` if P-ATOM (DRF; `0` forbidden) | `R(A1 c, A8)` | `ts01_drf`, `ts01_completes`, `ts01_outcome`, `ts01_no_stale` |
| TS-02 | `T.put_block` (missing `T.wait_eq`) | Rank 0 executes `T.put_block` and `T.st(sys, release)`; rank 1 reads destination without `T.wait_eq` | UB (`DataRace`; stale `0` reachable) | `Q` | `ts02_not_drf`, `ts02_stale_reachable` |
| TS-03 | `T.get_block` after `put`/`quiet`/signal | Rank 0 puts to rank 1, calls `quiet`, signals rank 2; rank 2 waits and calls `T.get_block` from rank 1 | `.global`: `42` (DRF); `.ownRank`: UB (`DataRace`) | `D2` | `ts03_global_drf`, `ts03_global_outcome`, `ts03_ownRank_not_drf` |
| TS-04 | Symmetric `barrier_all` | Ranks 0 and 1 each write the peer's symmetric buffer, pass `barrier_all`, and read their own buffer | `[77, 42]` (DRF under both D2 readings) | `Q` | `ts04_drf_any`, `ts04_drf`, `ts04_global_drf`, `ts04_completes`, `ts04_global_completes`, `ts04_outcome`, `ts04_global_outcome`, `ts04_no_stale`, `ts04_global_no_stale` |
| TS-05 | `T.sync_blocks` (unordered) | Rank 0 writes peer buffer; both ranks pass `T.sync_blocks`; rank 1 loads buffer | UB (`DataRace`; no memory order in `T.sync_blocks`) | `Q` | `ts05_not_drf` |
| TS-06 | Missing reuse barrier + `T.wait_ge` | Rank 0 writes `11`, signals `T.st(sys, release)`, then overwrites `99` without waiting for rank 1's read after `T.wait_ge` | UB (`DataRace`; overwritten `99` reachable) | `Q` | `ts06_not_drf`, `ts06_overwrite_reachable` |
| TS-07 | Scoped `T.st` + `T.ld` (rel/acq) | Rank 0 stores `data = 42` and `T.st(flag, 1, sys, release)`; rank 1 spins `T.ld(flag, sys, acquire)` and loads `data` | `42` if P-ATOM (DRF; `0` forbidden) | `R(A1 c, A3, A8)` | `ts07_drf`, `ts07_completes`, `ts07_outcome`, `ts07_no_stale` |
| TS-08 | Scoped `T.st`/`T.ld` (weakened relaxed) | Rank 0 publishes `flag` with `T.st(sys, relaxed)` instead of `release` (companion: relaxed load) | UB (`DataRace`) | `R(A1 c)` | `ts08_not_drf`, `ts08_relaxed_load_not_drf` |
| TS-09 | `T.atom_add` (cross-rank `sys`) | Ranks 0 and 1 each execute `T.atom_add(acc, delta, scope="sys", sem="acq_rel")` on rank 1's `acc` (init `2`, deltas `3` and `7`) | `12` if P-ATOM (DRF; `5`/`9` forbidden) | `R(A1 c, A8)` | `ts09_drf`, `ts09_completes`, `ts09_outcome`, `ts09_no_lost_update` |
| TS-10 | Plain weak remote RMW | Ranks 0 and 1 read-add-write rank 1's `acc` with default `sem="weak"` `T.ld`/`T.st` | UB (`DataRace`; lost updates `5`/`9` reachable) | `Q` | `ts10_not_drf`, `ts10_lost_update_reachable` |

Counts by mark across the 20 rows: `Q` 10, `R` 9 (`R(A19)` 4, `R(D8)` 1,
`R(A1 c, A8)` 2, `R(A1 c, A3, A8)` 1, `R(A1 c)` 1), `D2` 1 (total 20).

## 5. TileLang rows (`TL-01` to `TL-10`)

Every TileLang row runs within one rank (rank 0). CTA-internal rows use CTA
`⟨0, [0]⟩` with `.shared` and `.barrier` spaces; cross-CTA atomic rows use CTAs
`⟨0, [0]⟩` and `⟨0, [1]⟩` on `.global 0`.

### TL-01. Warp-specialized TMA load handover via `mbarrier`

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `TL-R9` (single stage, phase 0), `E-TL1`, `E-TL3`, `E-TL4`, `E-TL8`.
- **Agents and steps.** Inside CTA `⟨0, [0]⟩`: producer role `T.ws(1)`
  (`.group cta 1`) issues `T.tma_copy(A, smem[0], barrier=full_bar)` (byte
  weight 64, reading `A[0] = 42` into `smem[0]`); producer lane `128`
  (`T.ws(1)`) calls `T.mbarrier_arrive(full_bar)` (`+1`); consumer lane `0`
  (`T.ws(0)`) calls `T.mbarrier_wait_parity(full_bar, 0)` (phase 0 threshold
  `1 + 64 = 65`) and copies `smem[0]` into `out[0]`.
- **Asked.** The value of `out[0]` and race freedom.
- **Expected.** Allowed: `42`, DRF. Forbidden: stale `0`.
- **Decided by.** `E-TL4` (the TMA load arrives at `barrier` with expected byte
  count; the user waits via `T.mbarrier_wait_parity`), `E-TL1`/`E-TL3` (arrive
  and parity wait), `E-TL8` (`T.ws(0)` and `T.ws(1)` role split), and A19
  (`tilelang_barrier_phase_reading`, CTA-scope release on arrival and TMA
  completion, CTA-scope acquire on parity wait).
- **Mark.** `R(A19)`.
- **Events.** `initiate` + `complete` of an async transfer with completion
  `bump (.word full_bar) add 64 (atomic cta release)`; `bump (.word full_bar)
  add 1 (atomic cta release)`; `wait (.word full_bar) ge 65 (atomic cta
  acquire)`; `access load plain` (`smem[0]`); `access store plain` (`out[0]`).

### TL-02. Warp-specialized handover with missing consumer `mbarrier_wait_parity`

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `TL-01` with `T.mbarrier_wait_parity` deleted from `T.ws(0)`.
- **Agents and steps.** Producer lane `128` (`T.ws(1)`) stores `42` to
  `smem[0]` and calls `T.mbarrier_arrive(full_bar)`. Consumer lane `0`
  (`T.ws(0)`) omits `T.mbarrier_wait_parity` and directly loads `smem[0]` into
  `out[0]`.
- **Asked.** Whether the program is race-free.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Raw complete
  schedules include stale `out[0] = 0` as well as `42`.
- **Decided by.** `E-CU2` (concurrent non-atomic store and load to `smem[0]`
  with no happens-before edge) and `E-TL4` ("The user must wait on the same
  barrier via `T.mbarrier_wait_parity()`").
- **Mark.** `Q`.
- **Events.** `access store plain` (`smem[0]`); `bump (.word full_bar) add 1
  (atomic cta release)`; `access load plain` (`smem[0]`).

### TL-03. Warp-specialized handover with missing producer `mbarrier_arrive`

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `E-TL1` and A19: arrival orders only the arriving thread's
  preceding accesses.
- **Agents and steps.** Producer lane `128` (`T.ws(1)`) stores `42` to
  `smem[0]` and omits `T.mbarrier_arrive(full_bar)`. Sibling lane `129` calls
  `T.mbarrier_arrive(full_bar)` (`+1`) without synchronizing with lane `128`.
  Consumer lane `0` (`T.ws(0)`) waits `T.mbarrier_wait_parity(full_bar, 0)`
  (`ge 1`) and loads `smem[0]` into `out[0]`.
- **Asked.** Whether the sibling arrival orders lane `128`'s write before the
  consumer's load.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Stale `out[0] = 0`
  is reachable.
- **Decided by.** A19 ("Every access that a thread performs before an arrival
  counted in phase k ... happens before every access that a thread performs
  after its wait for phase k returns") and `E-CU2`. Lane `128` never arrives on
  `full_bar`, so no happens-before edge leaves its store.
- **Mark.** `R(A19)`.
- **Events.** `access store plain` by lane `128`; `bump (.word full_bar) add 1
  (atomic cta release)` by lane `129`; `wait (.word full_bar) ge 1 (atomic cta
  acquire)` and `access load plain` by lane `0`.

### TL-04. `T.Pipelined` two-stage double-buffered handover (`num_stages = 2`)

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `L-TL1`, `L-TL3` (`TL-R9`), `E-TL3` (docstring example).
- **Agents and steps.** Producer (`T.ws(1)`, lane `128`) and consumer
  (`T.ws(0)`, lane `0`) run 3 pipeline iterations (`ko = 0, 1, 2`) over 2
  shared slots (`smem[0]`, `smem[1]`, indexed by `ko % 2`) with `full[0..1]`
  and `empty[0..1]` mbarriers:
  - Producer: writes `11` to `smem[0]`, arrives `full[0]`; writes `22` to
    `smem[1]`, arrives `full[1]`; waits `empty[0]` (`ge 1`), overwrites
    `smem[0]` with `33`, arrives `full[0]` (reaching count `2`, phase 1).
  - Consumer: waits `full[0]` (`ge 1`), copies `smem[0]` to `out[0]`, arrives
    `empty[0]`; waits `full[1]` (`ge 1`), copies `smem[1]` to `out[1]`, arrives
    `empty[1]`; waits `full[0]` (`ge 2`), copies `smem[0]` to `out[2]`.
- **Asked.** The values of `out[0..2]` and race freedom across stage reuse.
- **Expected.** Allowed: `[11, 22, 33]`, DRF. Forbidden: any overwritten or
  stale slot (such as `out[0] = 33` or `out[2] = 11`).
- **Decided by.** `E-TL3` ("Producer waits for consumer to finish previous
  iteration"), `L-TL1`, `L-TL3`, and A19. The `empty[0]` wait orders iteration
  `0`'s read of `smem[0]` strictly before iteration `2`'s overwrite of
  `smem[0]`.
- **Mark.** `R(A19)`.
- **Events.** Plain stores/loads on `smem[0]` and `smem[1]`; `bump` (`add 1`,
  `atomic cta release`) and `wait` (`ge 1` / `ge 2`, `atomic cta acquire`) on
  `full[0]`, `full[1]`, `empty[0]`, `empty[1]`.

### TL-05. `T.Pipelined` stage reuse without `empty` barrier wait

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `TL-04` with the producer's `T.mbarrier_wait_parity(empty[0], 0)`
  omitted before stage-0 reuse at `ko = 2` (equivalently, wrong stage modulus
  or missing back-edge synchronization, as in `noEmptyWait_overwrites` of
  [`MbarrierRing.lean`](../../VeriTile/Dist/MbarrierRing.lean)).
- **Agents and steps.** Same as `TL-04`, except the producer overwrites
  `smem[0]` with `33` directly after signaling `full[1]` without waiting on
  `empty[0]`.
- **Asked.** Whether reusing `smem[0]` without waiting on `empty[0]` is safe.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Complete schedules
  can overwrite `smem[0]` before iteration `0` reads it, yielding
  `out[0] = 33 ≠ 11`.
- **Decided by.** `E-CU2` and A19: without the `empty[0]` acquire wait, no
  happens-before edge orders the consumer's `ko = 0` load before the
  producer's `ko = 2` store.
- **Mark.** `R(A19)`.
- **Events.** Same as `TL-04` with the `wait (.word empty[0])` removed from the
  producer.

### TL-06. `T.Parallel` disjoint-lane non-interference

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `L-TL1` and [`Parallel.lean`](../../VeriTile/TileLang/Parallel.lean)
  (`B[i] = A[i] + 1`).
- **Agents and steps.** Threads `0` and `1` of CTA `⟨0, [0]⟩` execute
  `for i in T.Parallel(2): B[i] = A[i] + 1` with `A = [10, 20]` and initial
  `B = [0, 0]`: lane `0` loads `A[0]` and stores `11` to `B[0]`; lane `1` loads
  `A[1]` and stores `21` to `B[1]`.
- **Asked.** Final values of `B[0..1]` and race freedom.
- **Expected.** Allowed: `[11, 21]`, DRF.
- **Decided by.** `E-CU2` (no two accesses from different threads touch the
  same cell) and `L-TL1` (`Parallel.Obligation` holds for disjoint cell maps).
- **Mark.** `Q`.
- **Events.** Disjoint `access load plain` (`A[0]`, `A[1]`) and `access store
  plain` (`B[0]`, `B[1]`).

### TL-07. `T.Parallel` aliased-lane conflicting writes

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `L-TL1` and the shared-cell negative control in
  [`TileLangParallel.lean`](../../tests/lean/TileLangParallel.lean)
  (`C[0] = A[i]`).
- **Agents and steps.** Threads `0` and `1` of CTA `⟨0, [0]⟩` execute
  `for i in T.Parallel(2): C[0] = A[i]` with `A = [10, 20]`: both lanes perform
  plain stores to the same cell `C[0]` with no synchronization.
- **Asked.** Whether the loop has a defined outcome.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Both `C[0] = 10` and
  `C[0] = 20` are reachable on complete schedules.
- **Decided by.** `E-CU2`: two potentially concurrent conflicting non-atomic
  writes with no happens-before edge are a data race.
- **Mark.** `Q`.
- **Events.** Two concurrent `access store plain` events on `C[0]`.

### TL-08. `T.atomic_add` cross-CTA accumulation

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `L-TL2`, `E-CU1`, `E-CU5` (single-GPU clause), and
  [`TileLangAtomic.lean`](../../tests/lean/TileLangAtomic.lean).
- **Agents and steps.** CTA `0` (`⟨0, [0]⟩`) and CTA `1` (`⟨0, [1]⟩`) on rank
  `0` each execute `T.atomic_add(acc, delta)` with `delta = 3` and `delta = 7`
  respectively, starting from `acc = 2`.
- **Asked.** The final value of `acc` and race freedom.
- **Expected.** Allowed: `12`, DRF. Forbidden: lost updates `5` or `9`, or
  unchanged `2`.
- **Decided by.** `L-TL2` (`T.atomic_add` performs an atomic addition) and
  `E-CU1`, `E-CU2`, `E-CU5` ("only GPU threads from a single GPU concurrently
  access it"): two device-scope atomic updates on one GPU are atomic with
  respect to each other (`Mode.AtomicFor`). Scope note: `TL-ATOM` omits an
  explicit scope argument, so cross-GPU `dst_pe` stays under W6 and is outside
  this row (see `TS-09` for TileScale's explicit `scope="sys"` `T.atom_add`).
- **Mark.** `Q`.
- **Events.** Two `access update (atomic gpu relaxed)` events on `acc` by CTAs
  of rank `0`.

### TL-09. Plain non-atomic read-modify-write accumulation

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `TL-08` with `T.atomic_add` replaced by plain load-add-store
  (`x = acc; acc = x + delta`).
- **Agents and steps.** CTA `0` and CTA `1` on rank `0` each perform an
  ordinary load of `acc` (init `2`), add `3` or `7`, and perform an ordinary
  store back to `acc`.
- **Asked.** Whether the final value is guaranteed to be `12`.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Lost-update
  schedules ending in `acc = 5` and `acc = 9` are reachable.
- **Decided by.** `E-CU2` (concurrent non-atomic loads and stores to `acc` with
  at least one write).
- **Mark.** `Q`.
- **Events.** `access load plain` and `access store plain` on `acc` from two
  CTAs.

### TL-10. `T.sync_threads()` block-level shared-memory visibility

- **Front end.** Base TileLang (`35850c06`).
- **Example.** `E-TL5`, `E-TL6`, `E-CU7`, decision D8.
- **Agents and steps.** Inside CTA `⟨0, [0]⟩`: thread `0` stores `42` to
  `smem[0]`; both thread `0` and thread `1` call `T.sync_threads()` (block
  barrier phase object `blockPhaseId`, roster `[lane 0, lane 1]`); thread `1`
  loads `smem[0]` into `out[0]`.
- **Asked.** The value of `out[0]` and race freedom.
- **Expected.** Allowed: `42`, DRF. Forbidden: stale `0`.
- **Decided by.** `E-TL5` (`TL-INSTR` identifies `T.sync_threads()` with
  `__syncthreads()`), `E-CU7` (`__syncthreads()` strongly happens before any
  participating thread is unblocked), and decision D8.
- **Mark.** `R(D8)`.
- **Events.** `access store plain` (`smem[0]`); `bump (.phase cta 9) add 1
  (atomic cta release)` and `wait (.phase cta 9) ge 2 (atomic cta acquire)` by
  both threads; `access load plain` (`smem[0]`).

## 6. TileScale rows (`TS-01` to `TS-10`)

Every TileScale row uses a hand-written `Dist.Launch` encoding because
TileScale front-end admission (#1606) is owner-deferred. The event shapes of
`T.put_block`, `T.get_block`, `T.st`, `T.ld`, `T.wait_eq`, `T.wait_ge`,
`T.atom_add`, and `T.sync_blocks` match
[`Scale/Mem.lean`](../../VeriTile/TileLang/Scale/Mem.lean),
[`Scale/Comm.lean`](../../VeriTile/TileLang/Scale/Comm.lean), and
[PrimitiveSources.md §5.5](PrimitiveSources.md#55-tilescale-kernel-side) at
API pin `71e7145`.

### TS-01. `T.put_block` + `T.st(sys, release)` + `T.wait_eq(sys, acquire)`

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch` per #195).
- **Example.** K-M.16 (`bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py`,
  Phase 1–2), `E-TS1`, `E-TS3`, `E-TS5`, `E-TS6`, `L-CU1`.
- **Agents and steps.** CTA `0` on rank `0` and CTA `0` on rank `1`. Rank `0`
  executes `T.put_block(src, dst, 1, dst_pe=1)` (W1 plain load of `src = 42`
  and plain store of `dst` on rank `1`), then `T.st(flag, 1, scope="sys",
  sem="release", dst_pe=1)`. Rank `1` executes `T.wait_eq(flag, 1, scope="sys",
  semantics="acquire")` on its own `flag`, then loads `dst` into `out`.
- **Asked.** The value of `out` on rank `1` and race freedom.
- **Expected.** Under A1(c) and if P-ATOM (A8): allowed `42`, DRF; forbidden
  `0`. Without A1(c) or P-ATOM, UB.
- **Decided by.** `E-TS3` (peer address remapping), `E-TS5`/`E-TS6`/`E-TS13`
  with A1(c) (system-scope release store and acquire wait), `E-CU1`/`L-CU1`
  (message passing), and `L-CU5`/A8 (P-ATOM).
- **Mark.** `R(A1 c, A8)`.
- **Events.** `access load plain` (`src_r0`); `access store plain` (`dst_r1`);
  `access store (atomic sys release)` (`flag_r1`); `wait (.word flag_r1) eq 1
  (atomic sys acquire)`; `access load plain` (`dst_r1`).

### TS-02. `T.put_block` with missing `T.wait_eq`

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** `TS-01` with `T.wait_eq` omitted on rank `1`.
- **Agents and steps.** Rank `0` executes `T.put_block(src, dst, 1, dst_pe=1)`
  and `T.st(flag, 1, scope="sys", sem="release", dst_pe=1)`. Rank `1` omits
  `T.wait_eq` and directly loads `dst` into `out`.
- **Asked.** Whether rank `1`'s load is ordered after `T.put_block`.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Stale `out = 0` is
  reachable.
- **Decided by.** `E-TS1`/`E-TS3` (`T.put_block` performs unordered plain
  accesses under W1) and `E-CU2` (no synchronization edge to rank `1`'s load).
- **Mark.** `Q`.
- **Events.** `access store plain` (`dst_r1`) by rank `0`; `access load plain`
  (`dst_r1`) by rank `1`.

### TS-03. `T.get_block` after `put` + `quiet` + signal/wait on a third rank (D2)

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`) combined
  with NVSHMEM 3.6.5 `put`/`quiet`/signal visibility (`D2`).
- **Example.** `L-NV2`, `E-NV15`, `E-NV26`, `E-TS3` (peer remapping of
  `T.get_block`), extending `LIT-c08` to a TileScale `T.get_block` pull.
- **Agents and steps.** CTA `0` on ranks `0`, `1`, and `2`. Rank `0` issues a
  non-blocking put of `42` to `buf` on rank `1`, calls `quiet`, and sends a
  signal (`NVSHMEM_SIGNAL_SET`, `1`) to `sig` on rank `2`. Rank `2` waits on
  its own `sig` (`eq 1`, `shmem acquire`) and pulls `buf` from rank `1` into
  local `out` via `T.get_block(buf, out, 1, src_pe=1)` (W1 plain load of
  `buf_r1` + plain store of `out_r2`).
- **Asked.** The value of `out` on rank `2` and whether the pull is race-free.
- **Expected.** Split by decision D2:
  - Reading `.global` (NVLink-only): allowed `42`, DRF; forbidden `0`.
  - Reading `.ownRank` (NVLink + InfiniBand): undefined behaviour (`DataRace`,
    `¬ DRF`) on `buf` of rank `1`.
- **Decided by.** `L-NV2` and `E-NV15` (global visibility on NVLink-only vs
  destination-PE-only visibility on mixed fabrics), `E-NV26` (release-notes
  limitation), and `E-TS3` (`T.get_block` plain read of remapped `src_pe=1`).
- **Mark.** `D2`.
- **Events.** `initiate` + `complete` of an NBI transfer (`dst = [buf_r1]`,
  completion on `.delivered cta0`); `wait (.delivered cta0) ge 1 (shmem
  acquire)`; `bump (.word sig_r2) set 1 (shmem release)`; `wait (.word sig_r2)
  eq 1 (shmem acquire)`; `access load plain` (`buf_r1`); `access store plain`
  (`out_r2`).

### TS-04. Symmetric `barrier_all` ordering remote writes across two ranks

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`) with
  NVSHMEM 3.6.5 `barrier_all` semantics (`E-NV13`, `E-NV15`).
- **Example.** Symmetric two-rank exchange with `T.put_block` and `barrier_all`.
- **Agents and steps.** CTA `0` on rank `0` and CTA `0` on rank `1`. Rank `0`
  writes `42` to `buf` on rank `1`; rank `1` writes `77` to `buf` on rank `0`.
  Both ranks pass `barrier_all` (rendezvous counter `0`, roster
  `[cta 0, cta 1]`, `shmem release` arrival and `shmem acquire` wait `ge 2`).
  Each rank then loads its own `buf` into its own `out`.
- **Asked.** The values of `out` on ranks `0` and `1` and race freedom.
- **Expected.** Allowed: `out_r0 = 77` and `out_r1 = 42`, DRF (holds under both
  `.ownRank` and `.global` because each rank reads its own symmetric buffer).
  Forbidden: stale `0` on either rank.
- **Decided by.** `E-NV13` (`nvshmem_barrier_all` completes previously issued
  stores and remote updates before returning) and `E-NV15` (visibility holds
  at the destination PE's own objects on every fabric).
- **Mark.** `Q`.
- **Events.** `access store plain` to peer `buf`; `bump (.rendezvous 0) add 1
  (shmem release)` and `wait (.rendezvous 0) ge 2 (shmem acquire)` by both
  ranks; `access load plain` of own `buf`.

### TS-05. `T.sync_blocks` counter rendezvous has no memory ordering

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** `E-TS7`, `E-TS8` (docstring of `T.sync_blocks`).
- **Agents and steps.** CTA `0` on rank `0` and CTA `0` on rank `1`. Rank `0`
  stores `42` to `buf` on rank `1` (`T.put_block` / weak `T.st`). Both ranks
  call `T.sync_blocks(barrier)`. Rank `1` then loads `buf` into `out`.
- **Asked.** Whether `T.sync_blocks` orders rank `0`'s remote store before
  rank `1`'s load.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`).
- **Decided by.** `E-TS8`: `sync_blocks` is "a counter rendezvous only ... it
  provides no memory ordering in either direction". In the event model both
  arrival and wait have mode `.plain`, so `Mode.Pairs` is false and no
  `RoundEdge` holds.
- **Mark.** `Q`.
- **Events.** `access store plain` (`buf_r1`); `bump (.rendezvous 1) add 1
  plain` and `wait (.rendezvous 1) ge 2 plain` by both ranks; `access load
  plain` (`buf_r1`).

### TS-06. Missing barrier before remote buffer reuse (with `T.wait_ge`)

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** Two-phase producer reuse without a consumer-done barrier or
  acknowledgement (`E-TS6`, `E-TS7`, `E-CU2`).
- **Agents and steps.** CTA `0` on rank `0` and CTA `0` on rank `1`. Rank `0`
  writes `11` to `buf` on rank `1`, publishes `T.st(flag, 1, scope="sys",
  sem="release", dst_pe=1)`, and immediately overwrites `buf` on rank `1` with
  `99` without waiting for rank `1` to finish reading. Rank `1` calls
  `T.wait_ge(flag, 1, scope="sys", semantics="acquire")` and loads `buf` into
  `out`.
- **Asked.** Whether rank `1` is guaranteed to observe `11` without a race.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Overwritten
  `out = 99 ≠ 11` is reachable on complete schedules.
- **Decided by.** `E-CU2` and `E-TS7`: the forward `flag` release/acquire
  orders only the first store (`11`) before rank `1`'s load; nothing orders
  rank `1`'s load before rank `0`'s second store (`99`).
- **Mark.** `Q`.
- **Events.** `access store plain` (`11`); `access store (atomic sys release)`
  (`flag`); `access store plain` (`99`); `wait (.word flag) ge 1 (atomic sys
  acquire)`; `access load plain` (`buf`).

### TS-07. Scoped `T.st(sys, release)` and `T.ld(sys, acquire)` message passing

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** `L-TS1` (`TS9-DEEPEP`), `E-TS5`, `E-TS13`, `L-CU1`.
- **Agents and steps.** Lane `0` of CTA `0` on rank `0` and lane `0` of CTA `0`
  on rank `1`. Rank `0` stores `42` to `data` on rank `1` via default weak
  `T.st`, then executes `T.st(flag, 1, scope="sys", sem="release", dst_pe=1)`.
  Rank `1` spins `while T.ld(flag, scope="sys", sem="acquire") != 1: pass`
  (one blocking acquire observation under A3), then loads `data` into `out`.
- **Asked.** The value of `out` on rank `1` and race freedom.
- **Expected.** Under A1(c), A3, and if P-ATOM (A8): allowed `42`, DRF;
  forbidden `0`.
- **Decided by.** `L-TS1` ("senders update ... with release semantics;
  receivers poll ... with acquire/volatile loads to ensure visibility across
  PEs"), `E-TS5`/`E-TS13` with A1(c), A3 (empty-body spin loop), `E-CU1`,
  `L-CU1`, and `L-CU5`/A8.
- **Mark.** `R(A1 c, A3, A8)`.
- **Events.** `access store plain` (`data_r1`); `access store (atomic sys
  release)` (`flag_r1`); `wait (.word flag_r1) eq 1 (atomic sys acquire)`;
  `access load plain` (`data_r1`).

### TS-08. Weakened `T.st(sys, relaxed)` (or `T.ld(sys, relaxed)`) breaks message passing

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** `TS-07` with the flag store weakened to `sem="relaxed"` (and a
  companion Lean check with the flag load weakened to `sem="relaxed"`).
- **Agents and steps.** Rank `0` stores `42` to `data` on rank `1` and publishes
  `T.st(flag, 1, scope="sys", sem="relaxed", dst_pe=1)`. Rank `1` waits via
  `T.wait_eq(flag, 1, scope="sys", semantics="acquire")` and loads `data`.
  (Companion variant: rank `0` uses `sem="release"` while rank `1` polls with
  `sem="relaxed"`.)
- **Asked.** Whether the relaxed flag orders `data`.
- **Expected.** Undefined behaviour (`DataRace` on `data`, `¬ DRF`) in both
  weakened variants.
- **Decided by.** `E-CU3` (synchronizes-with requires a release paired with an
  acquire) and `E-CU2` (`data` has concurrent plain store and load with no
  happens-before edge). Even under A1(c) and P-ATOM, the flag accesses do not
  race with each other, but they create no synchronization edge for `data`.
- **Mark.** `R(A1 c)`.
- **Events.** `access store plain` (`data_r1`); `access store (atomic sys
  relaxed)` (`flag_r1`); `wait (.word flag_r1) eq 1 (atomic sys acquire)`;
  `access load plain` (`data_r1`).

### TS-09. Cross-rank `T.atom_add(sys, acq_rel)` under P-ATOM (A8)

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** `E-TS5`, `E-TS13`, `E-CU1`, `E-CU5`/`L-CU5` (P-ATOM / A8),
  `bench/tilelang/moe/moe_reduce_rs/Kernels.lean`.
- **Agents and steps.** CTA `0` on rank `0` executes
  `T.atom_add(acc, 3, scope="sys", sem="acq_rel", dst_pe=1)`; CTA `0` on rank
  `1` executes `T.atom_add(acc, 7, scope="sys", sem="acq_rel")` on its own
  `acc` (initial value `2`).
- **Asked.** The final value of `acc` on rank `1` and race freedom.
- **Expected.** Under A1(c) and if P-ATOM (A8): allowed `12`, DRF; forbidden
  lost updates `5` or `9`, or unchanged `2`. Without P-ATOM, the system-scope
  operations are not atomic (`L-CU5`) and the row is a data race.
- **Decided by.** `E-TS5` (`T.atom_add` "supports gpu or sys scope with
  relaxed, acquire, release, or acq_rel semantics" and returns the previous
  value), A1(c), `E-CU1`, `E-CU2`, and `L-CU5`/A8.
- **Mark.** `R(A1 c, A8)`.
- **Events.** Two `access update (atomic sys acqRel)` events on `acc_r1` by
  ranks `0` and `1`.

### TS-10. Plain weak remote read-modify-write across two ranks

- **Front end.** TileScale (`71e7145`, hand-written `Dist.Launch`).
- **Example.** `TS-09` with `T.atom_add` replaced by default weak `T.ld` + add
  + default weak `T.st` (`E-TS5`, W1).
- **Agents and steps.** CTA `0` on rank `0` and CTA `0` on rank `1` each load
  `acc` on rank `1` (`T.ld(..., sem="weak")`), add `3` or `7`, and store back
  (`T.st(..., sem="weak")`), starting from `acc = 2`.
- **Asked.** Whether the sum is preserved without a race.
- **Expected.** Undefined behaviour (`DataRace`, `¬ DRF`). Lost updates `5` and
  `9` are both reachable on complete schedules.
- **Decided by.** `E-TS5` (`sem="weak"` is undocumented → W1 plain access) and
  `E-CU2` (I1: concurrent plain load/store conflicts are data races).
- **Mark.** `Q`.
- **Events.** `access load plain` and `access store plain` on `acc_r1` from
  ranks `0` and `1`.

## 7. Coverage and verification summary

- **TileLang constructs covered:** `T.ws` producer–consumer roles + shared
  memory + `mbarrier` (`T.tma_copy(..., barrier=)`, `T.mbarrier_arrive`,
  `T.mbarrier_wait_parity`: `TL-01` PASS, `TL-02` missing-wait FAIL, `TL-03`
  missing-arrive FAIL); `T.Pipelined` multi-stage double buffering (`TL-04`
  PASS, `TL-05` missing-empty-wait FAIL); `T.Parallel` non-interference
  (`TL-06` disjoint PASS, `TL-07` aliased FAIL); `T.atomic_add` vs plain RMW
  (`TL-08` PASS, `TL-09` FAIL); `T.sync_threads()` block barrier (`TL-10`
  PASS).
- **TileScale constructs covered:** `T.put_block` / `T.get_block` with
  `T.wait_eq` / `T.wait_ge` (`TS-01` PASS, `TS-02` missing-wait FAIL, `TS-03`
  D2 `.global` vs `.ownRank`); `barrier_all` / `T.sync_blocks` and buffer reuse
  (`TS-04` PASS, `TS-05` unordered `T.sync_blocks` FAIL, `TS-06` missing reuse
  barrier FAIL); scoped `T.st` / `T.ld` (`TS-07` rel/acq PASS, `TS-08` relaxed
  store and relaxed load FAIL); `T.atom_add` under P-ATOM vs plain weak RMW
  (`TS-09` PASS, `TS-10` FAIL).
- **Lean proofs:** Run `lake build tests.lean.dist.LitmusTileLang`. Every
  headline theorem passes `#axiomsClean` and pins `#print_trust_assumptions`
  with `#guard_msgs` (zero `sorry`, `admit`, `axiom`, `native_decide`, or
  `implemented_by`).
