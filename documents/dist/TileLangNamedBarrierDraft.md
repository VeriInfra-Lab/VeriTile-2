# Draft S2 Reading for Base TileLang Named Barriers (`#1557`)

**Status: UNSIGNED DRAFT — NOT SIGNED BY THE OWNER.**
**Sign Package (Owner Choice (b)):** see [TileLangNamedBarrierSignPackage.md](TileLangNamedBarrierSignPackage.md) for the updated `barrierId = 0` reading, the additive TileScale cursor connection (`VeriTile/TileLang/Scale/NamedSyncCut.lean`), the 10 candidate frozen rows, the witness dry-run, and the owner review checklist.

This note is the draft sign-package record for `#1557` (A3 follow-up of `#89`), covering the
base TileLang named-barrier calls `T.sync_threads(barrier_id, arrive_count)` and
`T.named_barrier_arrive(barrier_id, thread_count)` at pinned TileLang commit
`35850c06875bcc84751417982bf7b4d662bafdbc`.

## 要你看的地方 / What to look at

1. **Unsigned draft status:** This package stays **unsigned** with **no A-number reserved** until a
   base TileLang kernel in scope calls `T.sync_threads(id, count)` or
   `T.named_barrier_arrive(id, count)` and the owner signs a promotion package. Signed
   `TileLangSync.lean`, `Instances.lean`, `PrimitiveSources.md` §5.10 / A19, `Assumptions.lean`,
   and all `Frozen*.tsv` tables are unchanged.
2. **What is modelled:** One cumulative per-ID phase counter `Counter.phase c id` (disjoint from
   CTA barrier `0`, `blockPhaseId`, and every `warpPhaseId`), a `+1` CTA-scope release arrival bump
   per calling thread, a CTA-scope acquire wait for `epoch * count` (`T.sync_threads(id, count)`),
   and arrive-only (`T.named_barrier_arrive(id, count)`) with no wait and no acquire.
3. **What is assumed beyond `E-TL5` / `E-TL6`:** `count`-thread subset rendezvous, per-ID
   phase-counter isolation, one-sided release arrival for `named_barrier_arrive`, and CTA-scope
   release/acquire memory ordering (happens-before from arrivals to matching
   `sync_threads(id, count)` waits).
4. **What is unmodelled (per-warp vs. per-thread arrival counting):** PTX `bar.sync`/`bar.arrive`
   counts arrivals per warp (thread-count granularity of 32), whereas this model counts `+1` per
   calling thread. This granularity difference sits alongside the `count % 32 == 0` decision point
   in item 5.
5. **Owner decision point — PTX hardware bounds (`barrier_id < 16`, `count % 32 == 0`):**
   `tilelang/language/builtin.py:993` (`named_barrier_arrive` docstring, `E-TL6`) states
   `"Named barrier index (0-15)"` (while `E-TL5` and the `sync_threads` docstring state no range,
   and neither states `count % 32 == 0`). At promotion time, decide whether to guard
   `barrier_id < 16` and `count % 32 == 0` inside `underReading` or in a separate
   hardware-admission layer (taking into account the per-thread vs. per-warp counting model above).
6. **Owner decision point — multi-round one-sided `named_barrier_arrive` vs. S4
   `RosterDiscipline`:** Signed `RosterDiscipline` (R-b) admits round-1 one-sided arrival
   (`splitHandoff_safe`, `splitHandoff_completes`), while reusing the same `Counter.phase c id`
   for a second arrival by a non-waiting thread hits R-b's prior-wait requirement. Decide at
   promotion time between barrier-ID alternation and an S4 `RosterDiscipline` extension if a future
   kernel performs multi-round one-sided arrives on one ID.
7. **Witnesses and must-fail controls:** `TileLangNamedBarrierWitness.lean` proves `Safe` and
   `Completes` for both split (`splitHandoff_safe`, `splitHandoff_completes`) and symmetric
   (`syncHandoff_safe`, `syncHandoff_completes`) two-thread handoffs, plus must-fail `¬ Safe`
   controls for arrive-only (`arriveOnly_not_safe`) and mismatched barrier IDs
   (`mismatchId_not_safe`), and operand/disjointness refusal checks — all `#axiomsClean` with
   `#print_trust_assumptions`: `none`.

## Boundary and Signed-Artifact Preservation

Per `#1557`, no base TileLang kernel currently in scope calls either named-barrier form, and **no
A-number is reserved in advance**. Until a kernel in scope calls a named barrier and the owner
signs a promotion package, all signed artifacts stay unchanged:

- Signed [TileLangSync.lean](../../VeriTile/Dist/Event/TileLangSync.lean) (still returns `none`
  for `.namedBarrier` and `.namedArrive`).
- Signed [Instances.lean](../../VeriTile/Dist/Event/Instances.lean) (`blockPhaseId`,
  `warpPhaseId`, and their signed disjointness theorems).
- Signed [PrimitiveSources.md](PrimitiveSources.md) §5.10 (6 rows, SHA-256
  `92661fa644a1dce1ce0c61717efad43441f9b6b83418d18d6b78d7678c8f040c`) and §7 A19
  `tilelang_barrier_phase_reading` (Statement SHA-256
  `92158a2cc9afe7b7adb475e5ca63e0c5f9d0ecc3b4efda055d786536d8c9fb3a`).
- [Assumptions.lean](../../VeriTile/Dist/Assumptions.lean) (no new entry registered, no A-number
  reserved).
- [FrozenStatements.tsv](FrozenStatements.tsv), [FrozenDefinitions.tsv](FrozenDefinitions.tsv),
  and [FrozenWitnesses.tsv](FrozenWitnesses.tsv) (0 changed or added rows).

The Lean implementation lives in the additive unsigned module
[TileLangNamedBarrier.lean](../../VeriTile/Dist/Event/TileLangNamedBarrier.lean), parameterized by
an explicit unsigned `Prop` premise `NamedBarrierReading` (not an axiom and not registered as a
trust assumption). Its witnesses and must-fail negative controls live in
[TileLangNamedBarrierWitness.lean](../../tests/lean/dist/TileLangNamedBarrierWitness.lean).

## 1. Documentation Audit at TileLang `35850c06`

Evidence items from [PrimitiveSources.md](PrimitiveSources.md) §4.6 (read from TileLang commit
`35850c06875bcc84751417982bf7b4d662bafdbc`, programming guide and docstrings only per §1):

| Evidence ID | Source | Pinned text / summary | What is missing |
| --- | --- | --- | --- |
| **E-TL5** | `TL-INSTR` (`docs/programming_guides/instructions.md`, line 225) | ``"`T.sync_threads([barrier_id, arrive_count])`: Block-wide barrier (`__syncthreads()`)."`` | Ties the zero-argument form to `__syncthreads()` (D8), but states neither what `barrier_id` selects nor that `arrive_count` restricts participation to a subset of the block. |
| **E-TL6** | `TL-BUILTIN` (`tilelang/language/builtin.py`, lines 963–998) | `sync_threads(barrier_id=None, arrive_count=None)`: `"Synchronize all threads in a block."` for every form. `named_barrier_arrive(barrier_id, thread_count)`: `"CTA named barrier one-sided arrive (bar.arrive)"`, with `"Named barrier index (0-15)"` at `tilelang/language/builtin.py:993`, explained against `bar.sync` and ending with `"Lowers to:"` inline `bar.arrive`. | For `sync_threads(id, count)`: states no barrier-ID range, no per-ID counter isolation, no `count`-thread subset rendezvous, and no memory order among participants. For `named_barrier_arrive(id, count)`: relies on PTX lowering remarks (`bar.arrive` / `bar.sync`), which under §1 of [PrimitiveSources.md](PrimitiveSources.md) give a row nothing; states no `count % 32 = 0` bound, no memory order, and no arrival-to-wait pairing at the TileLang source level. |

### Why a new named assumption is required

1. Under §1 of [PrimitiveSources.md](PrimitiveSources.md), a docstring that explains a primitive
   through its PTX lowering (`"Lowers to:"` `bar.arrive` / `bar.sync`) grants no documented row.
2. TileScale entries **A4** (`sync_threads_group_barrier`) and **A5(b)**
   (`tilescale_barrier_orders_memory`) apply only to TileScale kernel code at `9ba8a605`/`71e7145`
   and cover only `T.sync_threads(id, count)` — neither covers base TileLang `35850c06` nor the
   one-sided `T.named_barrier_arrive(id, count)` primitive.
3. Consequently, promoting these two primitives to signed §5.10 rows requires a new named semantic
   source assumption (no A-number reserved here; assigned only upon owner sign-off).

### Audit of PTX hardware constraints and S4 `RosterDiscipline`

- **Hardware ID, warp-multiple bounds, and arrival-counting granularity:** In `E-TL6`,
  `tilelang/language/builtin.py:993` (`named_barrier_arrive` docstring) states
  `"Named barrier index (0-15)"`, whereas `E-TL5` and the `sync_threads` docstring state no
  barrier-ID range, neither source states `count % 32 = 0`, and §5.10 cites no PTX manual.
  Separately, PTX `bar.sync`/`bar.arrive` counts arrivals per warp (thread-count granularity of
  32), whereas this draft model counts `+1` per calling thread. Accordingly, the unsigned draft
  module enforces only the structural S2 guards:
  - `issuer = .thread c g t` (individual thread inside CTA `c`),
  - `barrierId ≠ 0` (disjoint from ordinary CTA barrier object `0` in
    [Instances.lean](../../VeriTile/Dist/Event/Instances.lean)),
  - `barrierId ∈ named` (declared named barrier of the launch, guaranteeing disjointness from
    `blockPhaseId named warps` and every `warpPhaseId named w`),
  - `0 < count` and `count ≤ threads`,
  - `warps = (threads + 31) / 32`,
  - and `0 < epoch` for `.namedBarrier`.
  Whether to guard `barrierId < 16` and `count % 32 = 0` inside `underReading` (or in a separate
  hardware-admission layer, alongside the per-thread vs. per-warp arrival-counting model) at
  promotion time remains an explicit owner decision point.
- **S4 `RosterDiscipline` interaction for multi-round `named_barrier_arrive`:** In
  [Judgment.lean](../../VeriTile/Dist/Judgment.lean), signed `RosterDiscipline` (R-b) admits a
  one-sided arrival on round 1 (`Trace.arrivals pre x.1 c = 0`), as demonstrated by
  `splitHandoff_safe` and `splitHandoff_completes`. Reusing the *same* `Counter.phase c id` for
  a second arrival by a non-waiting thread would encounter R-b's requirement of a prior wait by
  that thread on `c`. If a future base TileLang kernel in scope performs multi-round one-sided
  `named_barrier_arrive` on a single `barrier_id`, the promotion package must address either
  barrier-ID alternation or an S4 `RosterDiscipline` extension for arrival-only participants.

## 2. Proposed §5.10 Rows (Draft — Not Applied)

These proposed rows are recorded for future owner review and are **not** applied to signed
[PrimitiveSources.md](PrimitiveSources.md) §5.10:

| Primitive | Pattern | Evidence | Source | Treatment | Note |
| --- | --- | --- | --- | --- | --- |
| `sync_threads` (with both operands `barrier_id, arrive_count`) | b | E-TL5, E-TL6 (docstring at the pinned commit) | TL-INSTR, TL-BUILTIN | named assumption (`<TBD>`) | Without operands: stays D8 on `blockPhaseId named W`. With both operands (`id ≠ 0`, `id ∈ named`, `0 < count ≤ threads`, `0 < epoch`): one CTA-scope release arrival and CTA-scope acquire wait for `epoch · count` on `Counter.phase c id` |
| `named_barrier_arrive` | b | E-TL6 (docstring at the pinned commit) | TL-BUILTIN | named assumption (`<TBD>`) | With `id ≠ 0`, `id ∈ named`, `0 < count ≤ threads`: one-sided CTA-scope release arrival (`add 1`) on `Counter.phase c id`, with no wait and no acquire |

## 3. Proposed Named Assumption Text (Draft — No A-Number Reserved)

| Field | Proposed Value |
| --- | --- |
| Name | `tilelang_named_barrier_reading` (proposed; no A-number reserved) |
| Class | semantic source |
| Status | Unsigned draft for `#1557`. Not registered in `VeriTile/Dist/Assumptions.lean`. |
| Statement | In kernel code of TileLang at `35850c06875bcc84751417982bf7b4d662bafdbc`, inside one thread block, for a declared non-zero named barrier identifier `id ∈ named` (`id ≠ 0`) with fixed participant roster of `count` distinct threads of the block (`0 < count ≤ threads`): (a) `T.sync_threads(id, count)` performs one CTA-scope release arrival of the calling thread on phase object `id` and waits with a CTA-scope acquire until all `count` participating threads have arrived for the current round `epoch` (`epoch · count` cumulative arrivals); (b) `T.named_barrier_arrive(id, count)` performs only the CTA-scope release arrival of the calling thread on phase object `id`, without waiting or acquiring. Every memory access performed by a participating thread before its round-`k` arrival (whether via `T.sync_threads(id, count)` or `T.named_barrier_arrive(id, count)`) happens before every memory access performed by a participating thread after its round-`k` return from `T.sync_threads(id, count)`; the order is the happens-before of the CUDA C++ memory model (E-CU2). Distinct barrier IDs denote distinct phase objects, disjoint from ordinary CTA barrier `0`, from `blockPhaseId`, and from every `warpPhaseId`. Nothing is assumed for `id = 0`, `id ∉ named`, `count = 0`, `count > threads`, `epoch = 0`, non-thread issuers, mismatched participant counts across calls on the same `id`, or PTX hardware limits outside the declared roster. |
| Source or rationale | `E-TL5` (`TL-INSTR` line 225) and `E-TL6` (`TL-BUILTIN` lines 963–998): `sync_threads` documents only a whole-block barrier (`__syncthreads()`), and `named_barrier_arrive` explains itself via PTX lowering (`bar.arrive` / `bar.sync`), which under §1 grants no documented row. No source states CTA memory ordering or per-ID participant-subset isolation. |
| Affected kernels | None in scope yet. Promotion waits for a base TileLang kernel in scope that calls `T.sync_threads(id, count)` or `T.named_barrier_arrive(id, count)` (owner decision 1 (a) of 2026-12-10). |
| Beyond documentation | Per-ID phase-counter isolation, `count`-thread subset rendezvous, one-sided release arrival for `named_barrier_arrive`, and CTA-scope happens-before ordering from arrivals to matching `sync_threads(id, count)` waits. |
| Event interface | `T.sync_threads(id, count)` maps to `Instance.barrier (.bump ⟨.phase c id, .add, 1, .atomic .cta .release⟩) (.wait (.phase c id) .ge (epoch * count) (.atomic .cta .acquire)) false`. `T.named_barrier_arrive(id, count)` maps to `Instance.events [.bump ⟨.phase c id, .add, 1, .atomic .cta .release⟩]`. Draft Lean interface: `VeriTile.Dist.Primitive.TileLangNamedBarrier.underReading`, parameterized by unsigned `NamedBarrierReading : Prop`. |

## 4. Lean Module, Witness, and Must-Fail Negative Inventory

### Unsigned S2 module ([TileLangNamedBarrier.lean](../../VeriTile/Dist/Event/TileLangNamedBarrier.lean))

- `NamedBarrierReading : Prop` — explicit unsigned premise (`#print_trust_assumptions` reports
  `none`; `#axiomsClean` holds on every theorem).
- `NamedArgs` — evaluated operands and launch facts (`issuer`, `barrierId`, `count`, `epoch`,
  `named`, `threads`, `warps`).
- `underReading (r : NamedBarrierReading) : SyncOp → NamedArgs → Option Instance` — reads
  `.namedBarrier` and `.namedArrive`; returns `none` on `.blockBarrier`, `.mbarrierArrive`,
  `.mbarrierExpectTx`, `.mbarrierWaitParity`, and `.tmaCopy`.
- Algebraic, refusal, disjointness, and non-aliasing theorems:
  - `namedBarrier_eq`, `namedArrive_eq`
  - `namedBarrier_zero_id_none`, `namedBarrier_not_in_named_none`, `namedBarrier_zero_count_none`,
    `namedBarrier_count_gt_threads_none`, `namedBarrier_zero_epoch_none`
  - `namedArrive_zero_id_none`, `namedArrive_not_in_named_none`, `namedArrive_zero_count_none`,
    `namedArrive_count_gt_threads_none`, `nonThread_issuer_none`
  - `blockBarrier_none`, `mbarrierArrive_none`, `mbarrierExpectTx_none`,
    `mbarrierWaitParity_none`, `tmaCopy_none`, `disjoint_from_signed_underReading`
  - `namedPhaseId_ne_cta`, `namedPhaseId_ne_blockPhaseId`, `namedPhaseId_ne_warpPhaseId`,
    `admitted_phase_disjoint`
  - `namedArrive_has_no_wait` (proves `namedArrive` emits no wait event and cannot be the
    acquiring target of any `SyncEdge`)

### Witness & must-fail negative module ([TileLangNamedBarrierWitness.lean](../../tests/lean/dist/TileLangNamedBarrierWitness.lean))

- **End-to-end `Statement.syncOp` parsing witnesses:**
  - `parse_and_read_sync64`: parses `T.sync_threads(1, 64)` via `Statement.syncOp` into
    `underReading` on a 256-thread (8-warp) CTA launch.
  - `parse_and_read_arrive64`: parses `T.named_barrier_arrive(1, 64)` via `Statement.syncOp` into
    `underReading`.
  - `phase_non_aliasing_64`: witnesses non-aliasing of `Counter.phase cta 1` against CTA barrier
    `0`, `blockPhaseId [1, 2] 8`, and `warpPhaseId [1, 2] 7`.
- **Positive S2 execution witnesses:**
  - `splitHandoff_safe` and `splitHandoff_completes`: two-thread CTA shared-memory handoff where
    the producer executes `T.named_barrier_arrive(1, 2)` and the consumer executes
    `T.sync_threads(1, 2)` — establishes `Safe` (including `SoundLaunch`, `DRF` via `RoundEdge`,
    and `¬ Fault`) and `Completes`.
  - `syncHandoff_safe` and `syncHandoff_completes`: symmetric two-thread CTA shared-memory
    handoff where both threads execute `T.sync_threads(1, 2)` — establishes `Safe` and `Completes`.
- **Machine-checked must-fail negative controls:**
  1. **Arrive-only (no await):** `arriveOnly_not_safe` proves `¬ Safe` when both producer and
     consumer execute `T.named_barrier_arrive(1, 2)` with no wait — even when both arrivals
     execute before the consumer read, no happens-before edge connects the store and load.
  2. **Mismatched barrier IDs (`id₁ = 1 ≠ 2 = id₂`):** `mismatchId_not_safe` proves `¬ Safe` when
     the producer executes `T.sync_threads(1, 1)` and the consumer executes `T.sync_threads(2, 1)`
     — both waits succeed, yet distinct phase counters yield no happens-before edge.
  3. **Refused operands & disjointness:** `refused_zero_id_sync`, `refused_zero_id_arrive`,
     `refused_undeclared_id_sync`, `refused_undeclared_id_arrive`, `refused_zero_count_sync`,
     `refused_zero_count_arrive`, `refused_count_gt_threads`, `refused_zero_epoch`,
     `refused_group_issuer`, `refused_blockBarrier_in_draft`, and `disjoint_signed_refuses_named`.

## 5. Promotion Checklist (When a Kernel in Scope Uses Named Barriers)

1. Owner approves the assumption statement and assigns the next available A-number in
   [Assumptions.lean](../../VeriTile/Dist/Assumptions.lean) and
   [PrimitiveSources.md](PrimitiveSources.md) §7.
2. Owner decides whether PTX hardware limits (`barrierId < 16`, `count % 32 = 0`) belong in the
   S2 guard or in a separate hardware-admission layer, and whether multi-round one-sided
   `named_barrier_arrive` requires an S4 `RosterDiscipline` extension.
3. Update [PrimitiveSources.md](PrimitiveSources.md) §5.10 (re-signing the §5.10 SHA-256), replace
   the unsigned `NamedBarrierReading` premise with the signed `Assumption.<name>`, and record the
   promoted statements and witnesses in [FrozenStatements.tsv](FrozenStatements.tsv),
   [FrozenDefinitions.tsv](FrozenDefinitions.tsv), and
   [FrozenWitnesses.tsv](FrozenWitnesses.tsv).
