import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.TileLang.DSL.Sync

/-! UNSIGNED sign-package S2 reading for #1557 (A3 follow-up of #89; owner decision (b) +
owner list 81 item 11 decision (c)): TileLang / TileScale named barriers
`T.sync_threads(barrier_id, arrive_count)` and `T.named_barrier_arrive(barrier_id, thread_count)`
at TileLang `35850c06875bcc84751417982bf7b4d662bafdbc` (and TileScale `9ba8a605` / `71e7145`
under A4 + A5(b)).

This module is additive and unsigned. It does not edit signed `VeriTile/Dist/Event/TileLangSync.lean`,
signed `VeriTile/Dist/Event/Instances.lean`, signed `documents/dist/PrimitiveSources.md` §5.10,
signed A19, `VeriTile/Dist/Assumptions.lean`, or any `Frozen*.tsv` table, and it reserves no
A-number in advance. See `documents/dist/TileLangNamedBarrierSignPackage.md` for the sign package
and `documents/dist/TileLangNamedBarrierDraft.md` for the documentation audit
(`E-TL5`, `E-TL6`, `TL-INSTR`, `TL-BUILTIN`).

What is read here under the explicit premise `NamedBarrierReading` (connected to signed TileScale
A4 + A5(b) via `NamedBarrierReading.ofTileScale`) and owner decision (c)
(`namedPhaseObject named warps c id`):

- `T.sync_threads(id, count)` (`.namedBarrier`): a CTA-scope barrier round on
  `namedPhaseObject x.named x.warps c x.barrierId` with arrival
  `Event.bump ⟨counter, .add, 1, .atomic .cta .release⟩` and return
  `Event.wait counter .ge (x.epoch * x.count) (.atomic .cta .acquire)`.
- `T.named_barrier_arrive(id, count)` (`.namedArrive`): a one-sided CTA-scope release arrival
  `Event.bump ⟨counter, .add, 1, .atomic .cta .release⟩` on
  `namedPhaseObject x.named x.warps c x.barrierId`, with no `wait` and no acquire.
- Every other `SyncOp` constructor (`.blockBarrier`, `.mbarrierArrive`, `.mbarrierExpectTx`,
  `.mbarrierWaitParity`, `.tmaCopy`) returns `none`, keeping this module cleanly disjoint from
  signed `TileLangSync.underReading`.

Under owner decision (c) (owner list 81 item 11), named barrier `id = 0` is mapped onto the plain
`T.sync_threads()` counter `Counter.phase c (blockPhaseId named warps)` (leaving signed #1362
`blockPhaseId` and `blockPhaseId_ne_cta` unchanged), while every non-zero `id ≠ 0` uses
`Counter.phase c id`. This reflects pinned TileLang `35850c06` and TileScale `9ba8a605`, where
hardware barrier id `0` is `__syncthreads()` (`bar.sync 0`), ids `1–2` are reserved for
compiler-inserted reduction barriers, and K25 (`DD:410, 461, 509`), K26 (`DD:652, 703, 738`), and
K28 (`DC:216`) execute `responsible_rank = 0` / `send_rank_id = 0`. GPU batch
`deepep-namedbar-id-001` (`#2919`, `gpu-results` commit `5480b87a5`, request `95e8bedf7`, judged
PASS in `8066764083`; compile-only on `sm_90`, `num_sms = 20`, across K25/K26/K28 ×
`{r2, r4, r8, r8_h7168}`) found rank-numbered ids `0..R-1`, no collision with compiler-inserted
ids `1–2` (`collisions: []`, `ids_1_2_collision: false`), and empty `id0_with_ordinary` in all 12
tests (K25/K26 contain no `__syncthreads()`, and K28 places `DC:216` in even sender CTAs and
`DC:237` in odd receiver CTAs, so reading (c) is never exercised by two kinds in one CTA in these
three kernels at these geometries). Accordingly, `barrierId = 0` is admitted when
`0 ∈ x.named` and shares the plain block barrier counter; for `id ≠ 0` with `id ∈ x.named`,
`namedPhaseObject` is provably disjoint from `blockPhaseId`, and for every `id ∈ x.named`
(including `id = 0`) it is provably disjoint from `warpPhaseId x.named w` for every `w < x.warps`.
This module enforces the structural S2 guards:

- `x.issuer` is an individual thread `.thread c g t` in CTA `c`;
- `x.barrierId ∈ x.named` (declared named barrier of the launch);
- `0 < x.count` and `x.count ≤ x.threads`;
- `x.warps = (x.threads + 31) / 32`;
- and `0 < x.epoch` for `.namedBarrier`.

Owner list 82 item 5 answered (a) on both follow-up points (leaving signed files unchanged):
(1) `namedBarrier_eq_tileNamedBarrier` keeps `x.barrierId ≠ 0` and signed `Instances.tileNamedBarrier`
and A4's "Event interface" sentence stay unchanged — at `id = 0`, placing the event on
`Counter.phase c (blockPhaseId named warps)` instead of `Counter.phase c 0` is a disclosed
deliberate deviation from A4's unchanged Event-interface text under owner decision (c);
(2) on the shared id-0 counter, `T.sync_threads()` waits for `(k / 2 + 1) * threads` and
`T.sync_threads(0, n)` waits for `(k / 2 + 1) * n`, each on its own per-thread tally, and no
completion claim is made for a CTA that uses both (draft limits row in the sign package).
Whether to also guard PTX hardware bounds (`barrierId < 16` or `count % 32 = 0`) in `underReading`
or in a separate hardware-admission layer remains an explicit owner decision point.

Witnesses and must-fail negative controls are in `tests/lean/dist/TileLangNamedBarrierWitness.lean`
and `tests/lean/TileLangScaleNamedSyncCut.lean`. -/

namespace VeriTile.Dist.Primitive

namespace TileLangNamedBarrier

open VeriTile.TileLang (SyncOp)

/-- Explicit premise for #1557 named-barrier readings. For base TileLang this stays an unsigned
explicit hypothesis (no A-number reserved in advance; `#print_trust_assumptions` reports `none`).
For TileScale `T.sync_threads(id, count)`, `NamedBarrierReading.ofTileScale` connects the
registered signed premises A4 (`sync_threads_group_barrier`) and A5(b)
(`tilescale_barrier_orders_memory`). -/
structure NamedBarrierReading : Prop where
  /-- Explicit marker carried by callers under the named-barrier reading. -/
  admitted : True := trivial

/-- Connect signed TileScale premises A4 (`sync_threads_group_barrier`) and A5(b)
(`tilescale_barrier_orders_memory`) explicitly to `NamedBarrierReading`. -/
def NamedBarrierReading.ofTileScale (_ : Assumption.sync_threads_group_barrier)
    (_ : Assumption.tilescale_barrier_orders_memory) : NamedBarrierReading := {}

/-- Evaluated operands and launch facts for one TileLang/TileScale named-barrier call. -/
structure NamedArgs where
  /-- The calling agent; must be a thread `.thread c g t` of the CTA. -/
  issuer : Agent
  /-- The evaluated `barrier_id` operand (`0` admitted when `0 ∈ named`). -/
  barrierId : Nat
  /-- The evaluated `arrive_count` (`T.sync_threads`) or `thread_count` (`T.named_barrier_arrive`) operand. -/
  count : Nat
  /-- One-based round index of this thread at `barrierId` (used by `.namedBarrier`). -/
  epoch : Nat := 1
  /-- Every named barrier id declared by the launch (matching `TileLangSync.Args.named`). -/
  named : List Nat := []
  /-- The thread count of the block. -/
  threads : Nat := 0
  /-- The warp count of the launch, `⌈threads / 32⌉`. -/
  warps : Nat := 0

/-- Phase counter for a TileLang/TileScale named barrier under owner decision (c)
(owner list 81 item 11): `id = 0` shares the plain `T.sync_threads()` counter
`Counter.phase c (blockPhaseId named warps)` (leaving signed #1362 unchanged); every `id ≠ 0`
uses `Counter.phase c id`. -/
def namedPhaseObject (named : List Nat) (warps : Nat) (c : Cta) (id : Nat) : Counter :=
  if id = 0 then .phase c (blockPhaseId named warps) else .phase c id

/-- S2 reading of TileLang/TileScale named barriers (`T.sync_threads(id, count)` and
`T.named_barrier_arrive(id, count)`). Returns `none` on every other `SyncOp` constructor and on
any operand record that fails the structural guards. Under owner decision (c), `x.barrierId = 0`
(when `0 ∈ x.named`) maps onto `Counter.phase c (blockPhaseId x.named x.warps)`. -/
def underReading (_ : NamedBarrierReading) : SyncOp → NamedArgs → Option Instance
  | .namedBarrier _ _, x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrierId ∈ x.named ∧ 0 < x.count ∧ x.count ≤ x.threads ∧
      0 < x.epoch ∧ x.warps = (x.threads + 31) / 32)
    let counter := namedPhaseObject x.named x.warps c x.barrierId
    return .barrier (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
      (.wait counter .ge (x.epoch * x.count) (.atomic .cta .acquire)) Bool.false
  | .namedArrive _ _, x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrierId ∈ x.named ∧ 0 < x.count ∧ x.count ≤ x.threads ∧
      x.warps = (x.threads + 31) / 32)
    let counter := namedPhaseObject x.named x.warps c x.barrierId
    return .events [.bump ⟨counter, .add, 1, .atomic .cta .release⟩]
  | .blockBarrier, _ => none
  | .mbarrierArrive _, _ => none
  | .mbarrierExpectTx _ _, _ => none
  | .mbarrierWaitParity _ _, _ => none
  | .tmaCopy _ _ _, _ => none

/-! ## Characterization theorems -/

/-- Under valid guards, `T.sync_threads(id, count)` reads as one CTA release/acquire barrier round
on `namedPhaseObject x.named x.warps c x.barrierId` with wait threshold `x.epoch * x.count`
(`id = 0` maps onto the plain block barrier counter `Counter.phase c (blockPhaseId x.named x.warps)`). -/
theorem namedBarrier_eq (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (hmem : x.barrierId ∈ x.named)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads) (he : 0 < x.epoch)
    (hw : x.warps = (x.threads + 31) / 32) :
    underReading r (.namedBarrier idExpr countExpr) x =
      some (.barrier
        (.bump ⟨namedPhaseObject x.named x.warps c x.barrierId, .add, 1, .atomic .cta .release⟩)
        (.wait (namedPhaseObject x.named x.warps c x.barrierId) .ge (x.epoch * x.count)
          (.atomic .cta .acquire))
        Bool.false) := by
  simp [underReading, hi, hmem, hc, hle, he, hw]

/-- Under valid guards, `T.named_barrier_arrive(id, count)` reads as a one-sided CTA release bump
on `namedPhaseObject x.named x.warps c x.barrierId`, with no wait event. -/
theorem namedArrive_eq (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (hmem : x.barrierId ∈ x.named)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads)
    (hw : x.warps = (x.threads + 31) / 32) :
    underReading r (.namedArrive idExpr countExpr) x =
      some (.events
        [.bump ⟨namedPhaseObject x.named x.warps c x.barrierId, .add, 1, .atomic .cta .release⟩]) := by
  simp [underReading, hi, hmem, hc, hle, hw]

/-- Agreement with signed `Instances.tileNamedBarrier` (A4 + A5(b)) for `x.barrierId ≠ 0`: whenever
`x` satisfies the structural guards with `x.barrierId ≠ 0` and `roster` is a duplicate-free list of
`x.count` threads in CTA `c` containing the issuer, `underReading` produces the exact same
`Option Instance` as `tileNamedBarrier`. (Answered (a), owner list 82 item 5: row 3 keeps
`x.barrierId ≠ 0` and signed `Instances.tileNamedBarrier` and A4's "Event interface" text stay
unchanged; at `x.barrierId = 0`, `underReading` places the event on `blockPhaseId` as a disclosed
deliberate deviation under owner decision (c).) -/
theorem namedBarrier_eq_tileNamedBarrier (r : NamedBarrierReading)
    (idExpr countExpr : TileLang.Value) (x : NamedArgs) {c : Cta} {g t : Nat}
    (roster : List Agent) (hi : x.issuer = .thread c g t)
    (hmem : x.barrierId ∈ x.named) (h0 : x.barrierId ≠ 0)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads)
    (he : 0 < x.epoch) (hw : x.warps = (x.threads + 31) / 32)
    (hlen : x.count = roster.length) (hnodup : roster.Nodup)
    (hact : .thread c g t ∈ roster)
    (hcta : ∀ a ∈ roster, ∃ g' t', a = .thread c g' t') :
    underReading r (.namedBarrier idExpr countExpr) x =
      tileNamedBarrier c x.barrierId x.count x.epoch roster (.thread c g t) := by
  rw [namedBarrier_eq r idExpr countExpr x hi hmem hc hle he hw]
  simp only [namedPhaseObject, h0, ↓reduceIte]
  unfold tileNamedBarrier
  simp only [bind, Option.bind, guard, pure, failure]
  rw [if_pos ⟨hc, he, hlen, hnodup, hact⟩]
  simp only
  rw [if_pos ?_]
  · rfl
  · rw [List.all_eq_true]
    intro a ha
    obtain ⟨g', t', rfl⟩ := hcta a ha
    simp

/-- Owner decision (c) at the event level (owner list 81 item 11): when `0 ∈ x.named`,
`T.sync_threads(0, count)` and `T.named_barrier_arrive(0, count)` operate on the exact same
counter (`Counter.phase c (blockPhaseId x.named x.warps)`) as signed `TileLangSync.blockBarrier`
for the same `named` and `warps`. -/
theorem namedBarrier_id0_shares_blockBarrier_counter
    (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (y : TileLangSync.Args) {c : Cta} {g t g' t' : Nat}
    (h0 : x.barrierId = 0)
    (hi : x.issuer = .thread c g t) (hmem : 0 ∈ x.named)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads) (he : 0 < x.epoch)
    (hw : x.warps = (x.threads + 31) / 32)
    (hyi : y.issuer = .thread c g' t') (hye : 0 < y.epoch)
    (hyn : y.named = x.named) (hyt : y.threads = x.threads) (hyw : y.warps = x.warps) :
    ∃ counter : Counter,
      underReading r (.namedBarrier idExpr countExpr) x =
        some (.barrier
          (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
          (.wait counter .ge (x.epoch * x.count) (.atomic .cta .acquire))
          Bool.false) ∧
      underReading r (.namedArrive idExpr countExpr) x =
        some (.events [.bump ⟨counter, .add, 1, .atomic .cta .release⟩]) ∧
      TileLangSync.blockBarrier y =
        some (.barrier
          (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
          (.wait counter .ge (y.epoch * y.threads) (.atomic .cta .acquire))
          Bool.false) := by
  have hmem' : x.barrierId ∈ x.named := h0.symm ▸ hmem
  have hytpos : 0 < y.threads := by omega
  have hyw' : y.warps = (y.threads + 31) / 32 := by rw [hyw, hyt, hw]
  refine ⟨Counter.phase c (blockPhaseId x.named x.warps), ?_, ?_, ?_⟩
  · simpa [namedPhaseObject, h0] using namedBarrier_eq r idExpr countExpr x hi hmem' hc hle he hw
  · simpa [namedPhaseObject, h0] using namedArrive_eq r idExpr countExpr x hi hmem' hc hle hw
  · simpa [hyn, hyw] using TileLangSync.blockBarrier_eq y hyi hye hytpos hyw'

/-- TileScale specialization of `namedBarrier_eq` carrying the registered signed premises A4 and
A5(b) explicitly. Note (disclosed deliberate deviation under owner decision (c); A4's
"Event interface" text stays unchanged per owner list 82 item 5 (a)): at `x.barrierId = 0`,
`namedPhaseObject` places the event on `Counter.phase c (blockPhaseId x.named x.warps)` rather
than `Counter.phase c 0`. -/
theorem namedBarrier_eq_tileScale
    (hA4 : Assumption.sync_threads_group_barrier)
    (hA5 : Assumption.tilescale_barrier_orders_memory)
    (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (hmem : x.barrierId ∈ x.named)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads) (he : 0 < x.epoch)
    (hw : x.warps = (x.threads + 31) / 32) :
    underReading (NamedBarrierReading.ofTileScale hA4 hA5) (.namedBarrier idExpr countExpr) x =
      some (.barrier
        (.bump ⟨namedPhaseObject x.named x.warps c x.barrierId, .add, 1, .atomic .cta .release⟩)
        (.wait (namedPhaseObject x.named x.warps c x.barrierId) .ge (x.epoch * x.count)
          (.atomic .cta .acquire))
        Bool.false) :=
  namedBarrier_eq (NamedBarrierReading.ofTileScale hA4 hA5) idExpr countExpr x hi hmem hc hle he hw

/-! ## Refusal lemmas -/

/-- An undeclared barrier id (`x.barrierId ∉ x.named`) is refused for `namedBarrier`. -/
theorem namedBarrier_not_in_named_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (hmem : x.barrierId ∉ x.named) :
    underReading r (.namedBarrier idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [hmem]

/-- A zero participant count is refused for `namedBarrier`. -/
theorem namedBarrier_zero_count_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (hc : x.count = 0) :
    underReading r (.namedBarrier idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [hc]

/-- A participant count exceeding the block thread count is refused for `namedBarrier`. -/
theorem namedBarrier_count_gt_threads_none (r : NamedBarrierReading)
    (idExpr countExpr : TileLang.Value) (x : NamedArgs) (hgt : x.threads < x.count) :
    underReading r (.namedBarrier idExpr countExpr) x = none := by
  have hnot : ¬ x.count ≤ x.threads := Nat.not_le_of_gt hgt
  simp only [underReading]
  split <;> simp [hnot]

/-- Epoch `0` is refused for `namedBarrier`. -/
theorem namedBarrier_zero_epoch_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (he : x.epoch = 0) :
    underReading r (.namedBarrier idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [he]

/-- An undeclared barrier id (`x.barrierId ∉ x.named`) is refused for `namedArrive`. -/
theorem namedArrive_not_in_named_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (hmem : x.barrierId ∉ x.named) :
    underReading r (.namedArrive idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [hmem]

/-- A zero participant count is refused for `namedArrive`. -/
theorem namedArrive_zero_count_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (hc : x.count = 0) :
    underReading r (.namedArrive idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [hc]

/-- A participant count exceeding the block thread count is refused for `namedArrive`. -/
theorem namedArrive_count_gt_threads_none (r : NamedBarrierReading)
    (idExpr countExpr : TileLang.Value) (x : NamedArgs) (hgt : x.threads < x.count) :
    underReading r (.namedArrive idExpr countExpr) x = none := by
  have hnot : ¬ x.count ≤ x.threads := Nat.not_le_of_gt hgt
  simp only [underReading]
  split <;> simp [hnot]

/-- A non-thread issuer (e.g. a CTA, group, or rank agent) is refused by `underReading`. -/
theorem nonThread_issuer_none (r : NamedBarrierReading) (op : SyncOp) (x : NamedArgs)
    (h : ∀ c g t, x.issuer ≠ .thread c g t) :
    underReading r op x = none := by
  cases op with
  | namedBarrier _ _ | namedArrive _ _ =>
    cases hi : x.issuer with
    | thread c g t => exact absurd hi (h c g t)
    | rank _ | cta _ | group _ _ => simp [underReading, hi]
  | blockBarrier | mbarrierArrive _ | mbarrierExpectTx _ _ | mbarrierWaitParity _ _ | tmaCopy _ _ _ =>
    rfl

/-! ## Disjointness from signed `TileLangSync.underReading` -/

/-- The whole-block barrier `T.sync_threads()` is read by signed `TileLangSync.blockBarrier` (D8),
not here. -/
theorem blockBarrier_none (r : NamedBarrierReading) (x : NamedArgs) :
    underReading r .blockBarrier x = none := rfl

theorem mbarrierArrive_none (r : NamedBarrierReading) (b : TileLang.Value) (x : NamedArgs) :
    underReading r (.mbarrierArrive b) x = none := rfl

theorem mbarrierExpectTx_none (r : NamedBarrierReading) (b tx : TileLang.Value) (x : NamedArgs) :
    underReading r (.mbarrierExpectTx b tx) x = none := rfl

theorem mbarrierWaitParity_none (r : NamedBarrierReading) (b p : TileLang.Value) (x : NamedArgs) :
    underReading r (.mbarrierWaitParity b p) x = none := rfl

theorem tmaCopy_none (r : NamedBarrierReading) (s d b : TileLang.Value) (x : NamedArgs) :
    underReading r (.tmaCopy s d b) x = none := rfl

/-- On every `SyncOp`, at most one of signed `TileLangSync.underReading` and
`TileLangNamedBarrier.underReading` returns `some`. -/
theorem disjoint_from_signed_underReading
    (r₁ : Assumption.tilelang_barrier_phase_reading) (r₂ : NamedBarrierReading)
    (op : SyncOp) (x₁ : TileLangSync.Args) (x₂ : NamedArgs) :
    TileLangSync.underReading r₁ op x₁ = none ∨ underReading r₂ op x₂ = none := by
  cases op with
  | namedBarrier _ _ => exact Or.inl rfl
  | namedArrive _ _ => exact Or.inl rfl
  | blockBarrier => exact Or.inr rfl
  | mbarrierArrive _ => exact Or.inr rfl
  | mbarrierExpectTx _ _ => exact Or.inr rfl
  | mbarrierWaitParity _ _ => exact Or.inr rfl
  | tmaCopy _ _ _ => exact Or.inr rfl

/-! ## Phase-object non-aliasing -/

/-- Any non-zero named barrier id is distinct from phase counter `0`. -/
theorem namedPhaseId_ne_cta {c : Cta} {id : Nat} (h0 : id ≠ 0) :
    Counter.phase c id ≠ Counter.phase c 0 := by
  intro h
  exact h0 (Counter.phase.inj h).2

/-- Any declared named barrier id (including `id = 0`) is distinct from the whole-block barrier
phase object `blockPhaseId` (via signed `blockPhaseId_ne_named`). -/
theorem namedPhaseId_ne_blockPhaseId {c : Cta} {named : List Nat} {id : Nat}
    (hmem : id ∈ named) (warps : Nat) :
    Counter.phase c id ≠ Counter.phase c (blockPhaseId named warps) := by
  intro h
  exact blockPhaseId_ne_named hmem warps (Counter.phase.inj h).2.symm

/-- Any declared named barrier id (including `id = 0`) is distinct from every warp barrier phase
object `warpPhaseId` (via signed `warpPhaseId_ne_named`). -/
theorem namedPhaseId_ne_warpPhaseId {c : Cta} {named : List Nat} {id : Nat}
    (hmem : id ∈ named) (warp : Nat) :
    Counter.phase c id ≠ Counter.phase c (warpPhaseId named warp) := by
  intro h
  exact warpPhaseId_ne_named hmem warp (Counter.phase.inj h).2.symm

/-- Under owner decision (c), every admitted named-barrier call with `x.barrierId ≠ 0` operates on
a phase object distinct from `blockPhaseId`, and every admitted named-barrier call (including
`x.barrierId = 0`) operates on a phase object distinct from `warpPhaseId x.named w` for every
in-launch warp `w < x.warps`. -/
theorem admitted_phase_disjoint {r : NamedBarrierReading} {op : SyncOp} {x : NamedArgs}
    {inst : Instance} (h : underReading r op x = some inst) (c : Cta) :
    (x.barrierId ≠ 0 →
      namedPhaseObject x.named x.warps c x.barrierId ≠
        Counter.phase c (blockPhaseId x.named x.warps)) ∧
    ∀ w, w < x.warps →
      namedPhaseObject x.named x.warps c x.barrierId ≠
        Counter.phase c (warpPhaseId x.named w) := by
  cases op with
  | namedBarrier _ _ | namedArrive _ _ =>
    cases hi : x.issuer with
    | rank _ | cta _ | group _ _ => simp [underReading, hi] at h
    | thread c' g t =>
      simp only [underReading, hi, bind, Option.bind, guard, pure, failure] at h
      split_ifs at h with hg
      refine ⟨fun h0 => ?_, fun w hw => ?_⟩
      · simp only [namedPhaseObject, h0, ↓reduceIte]
        exact namedPhaseId_ne_blockPhaseId hg.1 x.warps
      · by_cases h0 : x.barrierId = 0
        · simp only [namedPhaseObject, h0, ↓reduceIte]
          intro heq
          have hid := (Counter.phase.inj heq).2
          unfold blockPhaseId warpPhaseId at hid
          omega
        · simp only [namedPhaseObject, h0, ↓reduceIte]
          exact namedPhaseId_ne_warpPhaseId hg.1 w
  | blockBarrier | mbarrierArrive _ | mbarrierExpectTx _ _ | mbarrierWaitParity _ _ | tmaCopy _ _ _ =>
    cases h

/-! ## Arrival-only property of `namedArrive` -/

/-- `T.named_barrier_arrive(id, count)` never emits a barrier return or any wait event, and its
release-only arrival bump can never be the acquiring target of any `SyncEdge`. -/
theorem namedArrive_has_no_wait {r : NamedBarrierReading} {idExpr countExpr : TileLang.Value}
    {x : NamedArgs} {inst : Instance}
    (h : underReading r (.namedArrive idExpr countExpr) x = some inst) :
    ∃ steps : List Event,
      inst = .events steps ∧
      ∀ e ∈ steps,
        (∀ ctr cmp n m, e ≠ .wait ctr cmp n m) ∧
        (∀ reach p src dst, ¬ SyncEdge reach p src (dst, e)) := by
  cases hi : x.issuer with
  | rank _ | cta _ | group _ _ => simp [underReading, hi] at h
  | thread c g t =>
    simp only [underReading, hi, bind, Option.bind, guard, pure, failure] at h
    split_ifs at h
    simp only [Option.some.injEq] at h
    refine ⟨[.bump ⟨namedPhaseObject x.named x.warps c x.barrierId, .add, 1, .atomic .cta .release⟩],
      h.symm, ?_⟩
    intro e he
    simp only [List.mem_singleton] at he
    subst he
    refine ⟨(fun _ _ _ _ hne => by cases hne), ?_⟩
    rintro reach p src dst ⟨_, m, m', _, ha, hp⟩
    simp only [Event.acquireOf?, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at ha
    obtain ⟨_, rfl⟩ := ha
    cases m <;> simp [Mode.Pairs, MemOrder.acquires] at hp

end TileLangNamedBarrier

end VeriTile.Dist.Primitive

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileScale

#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileNamedBarrier
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_id0_shares_blockBarrier_counter
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq_tileScale
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_not_in_named_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_zero_count_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_count_gt_threads_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_zero_epoch_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_not_in_named_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_zero_count_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_count_gt_threads_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.nonThread_issuer_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.blockBarrier_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.disjoint_from_signed_underReading
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedPhaseId_ne_cta
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedPhaseId_ne_blockPhaseId
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedPhaseId_ne_warpPhaseId
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.admitted_phase_disjoint
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait
