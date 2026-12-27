import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.TileLang.DSL.Sync

/-! UNSIGNED draft S2 reading for #1557 (A3 follow-up of #89): base TileLang named barriers
`T.sync_threads(barrier_id, arrive_count)` and `T.named_barrier_arrive(barrier_id, thread_count)`
at TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`.

This module is additive and unsigned. It does not edit signed `VeriTile/Dist/Event/TileLangSync.lean`,
signed `VeriTile/Dist/Event/Instances.lean`, signed `documents/dist/PrimitiveSources.md` §5.10,
signed A19, `VeriTile/Dist/Assumptions.lean`, or any `Frozen*.tsv` table, and it reserves no
A-number in advance. See `documents/dist/TileLangNamedBarrierDraft.md` for the documentation audit
(`E-TL5`, `E-TL6`, `TL-INSTR`, `TL-BUILTIN`) and draft sign-package note.

What is read here under the explicit unsigned premise `NamedBarrierReading`:

- `T.sync_threads(id, count)` (`.namedBarrier`): a CTA-scope barrier round on
  `Counter.phase c x.barrierId` with arrival `Event.bump ⟨.phase c x.barrierId, .add, 1, .atomic .cta .release⟩`
  and return `Event.wait (.phase c x.barrierId) .ge (x.epoch * x.count) (.atomic .cta .acquire)`.
- `T.named_barrier_arrive(id, count)` (`.namedArrive`): a one-sided CTA-scope release arrival
  `Event.bump ⟨.phase c x.barrierId, .add, 1, .atomic .cta .release⟩` on `Counter.phase c x.barrierId`,
  with no `wait` and no acquire.
- Every other `SyncOp` constructor (`.blockBarrier`, `.mbarrierArrive`, `.mbarrierExpectTx`,
  `.mbarrierWaitParity`, `.tmaCopy`) returns `none`, keeping this module cleanly disjoint from
  signed `TileLangSync.underReading`.

In `E-TL6`, `tilelang/language/builtin.py:993` (`named_barrier_arrive` docstring) states
`"Named barrier index (0-15)"`, whereas `E-TL5` and the `sync_threads` docstring state no
barrier-ID range, neither source states `count % 32 = 0`, and §5.10 cites no PTX manual.
Whether to guard `barrierId < 16` or `count % 32 = 0` in `underReading` (or in a separate
hardware-admission layer) remains an open owner decision point; following the existing
`Instances.lean` phase-object discipline, this unsigned draft enforces only the structural S2
guards:

- `x.issuer` is an individual thread `.thread c g t` in CTA `c`;
- `x.barrierId ≠ 0` (disjoint from ordinary CTA barrier object `0`);
- `x.barrierId ∈ x.named` (declared named barrier of the launch, guaranteeing disjointness from
  `blockPhaseId x.named warps` and every `warpPhaseId x.named w`);
- `0 < x.count` and `x.count ≤ x.threads`;
- `x.warps = (x.threads + 31) / 32`;
- and `0 < x.epoch` for `.namedBarrier`.

Witnesses and must-fail negative controls are in `tests/lean/dist/TileLangNamedBarrierWitness.lean`. -/

namespace VeriTile.Dist.Primitive

namespace TileLangNamedBarrier

open VeriTile.TileLang (SyncOp)

/-- UNSIGNED draft reading premise for #1557 (pending owner sign-off; no A-number reserved in
advance and no entry added to `VeriTile/Dist/Assumptions.lean`). Every reading function and
theorem takes `(r : NamedBarrierReading)` as an explicit hypothesis so `#axiomsClean` holds and
`#print_trust_assumptions` reports `none` until promotion and owner sign-off. -/
structure NamedBarrierReading : Prop where
  /-- Explicit marker carried by callers under the unsigned draft reading. -/
  admitted : True := trivial

/-- Evaluated operands and launch facts for one base TileLang named-barrier call. -/
structure NamedArgs where
  /-- The calling agent; must be a thread `.thread c g t` of the CTA. -/
  issuer : Agent
  /-- The evaluated `barrier_id` operand. -/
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

/-- UNSIGNED draft S2 reading of base TileLang named barriers (`T.sync_threads(id, count)` and
`T.named_barrier_arrive(id, count)`). Returns `none` on every other `SyncOp` constructor and on
any operand record that fails the structural guards. -/
def underReading (_ : NamedBarrierReading) : SyncOp → NamedArgs → Option Instance
  | .namedBarrier _ _, x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrierId ≠ 0 ∧ x.barrierId ∈ x.named ∧ 0 < x.count ∧ x.count ≤ x.threads ∧
      0 < x.epoch ∧ x.warps = (x.threads + 31) / 32)
    let counter := Counter.phase c x.barrierId
    return .barrier (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
      (.wait counter .ge (x.epoch * x.count) (.atomic .cta .acquire)) Bool.false
  | .namedArrive _ _, x => do
    let .thread c _ _ := x.issuer | none
    guard (x.barrierId ≠ 0 ∧ x.barrierId ∈ x.named ∧ 0 < x.count ∧ x.count ≤ x.threads ∧
      x.warps = (x.threads + 31) / 32)
    return .events [.bump ⟨.phase c x.barrierId, .add, 1, .atomic .cta .release⟩]
  | .blockBarrier, _ => none
  | .mbarrierArrive _, _ => none
  | .mbarrierExpectTx _ _, _ => none
  | .mbarrierWaitParity _ _, _ => none
  | .tmaCopy _ _ _, _ => none

/-! ## Characterization theorems -/

/-- Under valid guards, `T.sync_threads(id, count)` reads as one CTA release/acquire barrier round
on `Counter.phase c x.barrierId` with wait threshold `x.epoch * x.count`. -/
theorem namedBarrier_eq (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (h0 : x.barrierId ≠ 0) (hmem : x.barrierId ∈ x.named)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads) (he : 0 < x.epoch)
    (hw : x.warps = (x.threads + 31) / 32) :
    underReading r (.namedBarrier idExpr countExpr) x =
      some (.barrier
        (.bump ⟨.phase c x.barrierId, .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c x.barrierId) .ge (x.epoch * x.count) (.atomic .cta .acquire))
        Bool.false) := by
  simp [underReading, hi, h0, hmem, hc, hle, he, hw]

/-- Under valid guards, `T.named_barrier_arrive(id, count)` reads as a one-sided CTA release bump
on `Counter.phase c x.barrierId`, with no wait event. -/
theorem namedArrive_eq (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) {c : Cta} {g t : Nat} (hi : x.issuer = .thread c g t)
    (h0 : x.barrierId ≠ 0) (hmem : x.barrierId ∈ x.named)
    (hc : 0 < x.count) (hle : x.count ≤ x.threads)
    (hw : x.warps = (x.threads + 31) / 32) :
    underReading r (.namedArrive idExpr countExpr) x =
      some (.events [.bump ⟨.phase c x.barrierId, .add, 1, .atomic .cta .release⟩]) := by
  simp [underReading, hi, h0, hmem, hc, hle, hw]

/-! ## Refusal lemmas -/

/-- Barrier id `0` is reserved for the ordinary CTA barrier and is refused for `namedBarrier`. -/
theorem namedBarrier_zero_id_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (h0 : x.barrierId = 0) :
    underReading r (.namedBarrier idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [h0]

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

/-- Barrier id `0` is refused for `namedArrive`. -/
theorem namedArrive_zero_id_none (r : NamedBarrierReading) (idExpr countExpr : TileLang.Value)
    (x : NamedArgs) (h0 : x.barrierId = 0) :
    underReading r (.namedArrive idExpr countExpr) x = none := by
  simp only [underReading]
  split <;> simp [h0]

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

/-- On every `SyncOp`, at most one of signed `TileLangSync.underReading` and draft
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

/-- Any guarded named barrier id is distinct from the ordinary CTA barrier object `0`. -/
theorem namedPhaseId_ne_cta {c : Cta} {id : Nat} (h0 : id ≠ 0) :
    Counter.phase c id ≠ Counter.phase c 0 := by
  intro h
  exact h0 (Counter.phase.inj h).2

/-- Any declared named barrier id is distinct from the whole-block barrier phase object
`blockPhaseId` (via signed `blockPhaseId_ne_named`). -/
theorem namedPhaseId_ne_blockPhaseId {c : Cta} {named : List Nat} {id : Nat}
    (hmem : id ∈ named) (warps : Nat) :
    Counter.phase c id ≠ Counter.phase c (blockPhaseId named warps) := by
  intro h
  exact blockPhaseId_ne_named hmem warps (Counter.phase.inj h).2.symm

/-- Any declared named barrier id is distinct from every warp barrier phase object `warpPhaseId`
(via signed `warpPhaseId_ne_named`). -/
theorem namedPhaseId_ne_warpPhaseId {c : Cta} {named : List Nat} {id : Nat}
    (hmem : id ∈ named) (warp : Nat) :
    Counter.phase c id ≠ Counter.phase c (warpPhaseId named warp) := by
  intro h
  exact warpPhaseId_ne_named hmem warp (Counter.phase.inj h).2.symm

/-- Every admitted named-barrier call operates on a phase object distinct from CTA barrier `0`,
from `blockPhaseId`, and from every `warpPhaseId`. -/
theorem admitted_phase_disjoint {r : NamedBarrierReading} {op : SyncOp} {x : NamedArgs}
    {inst : Instance} (h : underReading r op x = some inst) (c : Cta) :
    Counter.phase c x.barrierId ≠ Counter.phase c 0 ∧
    Counter.phase c x.barrierId ≠ Counter.phase c (blockPhaseId x.named x.warps) ∧
    ∀ w, Counter.phase c x.barrierId ≠ Counter.phase c (warpPhaseId x.named w) := by
  cases op with
  | namedBarrier _ _ | namedArrive _ _ =>
    cases hi : x.issuer with
    | rank _ | cta _ | group _ _ => simp [underReading, hi] at h
    | thread c' g t =>
      simp only [underReading, hi, bind, Option.bind, guard, pure, failure] at h
      split_ifs at h with hg
      exact ⟨namedPhaseId_ne_cta hg.1,
        namedPhaseId_ne_blockPhaseId hg.2.1 x.warps,
        fun w => namedPhaseId_ne_warpPhaseId hg.2.1 w⟩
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
    refine ⟨[.bump ⟨.phase c x.barrierId, .add, 1, .atomic .cta .release⟩], h.symm, ?_⟩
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
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_has_no_wait

#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_eq
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_zero_id_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_not_in_named_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_zero_count_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_count_gt_threads_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedBarrier_zero_epoch_none
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.namedArrive_zero_id_none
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
