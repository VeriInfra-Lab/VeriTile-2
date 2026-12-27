import VeriTile.Dist.Event.TileLangNamedBarrier
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice
import VeriTile.Meta.StatementAudit

/-! Witnesses, S2 execution safety proofs, must-fail negative controls, and trust reports for the
#1557 sign package (`VeriTile/Dist/Event/TileLangNamedBarrier.lean`,
`documents/dist/TileLangNamedBarrierSignPackage.md`, `documents/dist/TileLangNamedBarrierDraft.md`).

Covered here:
1. End-to-end `Statement.syncOp` parsing of `T.sync_threads(id, count)` and
   `T.named_barrier_arrive(id, count)` directly into `TileLangNamedBarrier.underReading`, including
   both `barrierId = 0` (K25/K26/K28 `responsible_rank = 0` / `send_rank_id = 0`) and `barrierId = 1`,
   plus closed 0-Prop-binder candidate witnesses for `FrozenWitnesses.tsv`.
2. Refusal witnesses: undeclared barrier id (`id ∉ named`), zero count, count exceeding threads,
   zero epoch, non-thread issuer, non-named `SyncOp` constructors, and mutual disjointness with
   signed `TileLangSync.underReading`.
3. Positive S2 execution witnesses: a two-thread CTA shared-memory handoff establishing `Safe`
   and `Completes` for both:
   - split barrier: producer `T.named_barrier_arrive(1, 2)` + consumer `T.sync_threads(1, 2)`,
   - symmetric barrier: producer `T.sync_threads(1, 2)` + consumer `T.sync_threads(1, 2)`.
4. Must-fail negative controls:
   - arrive-only (consumer calls `T.named_barrier_arrive(1, 2)` with no await): `¬ Safe`;
   - mismatched barrier IDs (`id₁ = 1 ≠ 2 = id₂`, `T.sync_threads(1, 1)` vs `T.sync_threads(2, 1)`):
     `¬ Safe`. -/

namespace VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.TileLang (Statement Argument Value SyncOp)
open VeriTile.Triton (MemCell)

/-! ## 1. Common launch entities and end-to-end `Statement.syncOp` parsing -/

def cta : Cta := ⟨0, [0]⟩
def prod : Agent := .thread cta 0 0
def cons : Agent := .thread cta 0 1
def sharedCell : Addr := ⟨.shared cta, "buf", 0⟩
def payload : MemCell := .of .nat 42

theorem prod_ne_cons : prod ≠ cons := by decide

/-- `T.sync_threads(1, 64)` as parsed source syntax. -/
def stmtSync64 : Statement :=
  .invoke `T.sync_threads [.pos (.integer 1), .pos (.integer 64)]

/-- `T.named_barrier_arrive(1, 64)` as parsed source syntax. -/
def stmtArrive64 : Statement :=
  .invoke `T.named_barrier_arrive [.pos (.integer 1), .pos (.integer 64)]

/-- `T.sync_threads(barrier_id=1, arrive_count=2)` as parsed source syntax. -/
def stmtSync2 : Statement :=
  .invoke `T.sync_threads [.keyword `barrier_id (.integer 1), .keyword `arrive_count (.integer 2)]

/-- `T.named_barrier_arrive(barrier_id=1, thread_count=2)` as parsed source syntax. -/
def stmtArrive2 : Statement :=
  .invoke `T.named_barrier_arrive [.keyword `barrier_id (.integer 1), .keyword `thread_count (.integer 2)]

/-- `T.sync_threads(1, 1)` and `T.sync_threads(2, 1)` for the mismatched-ID control. -/
def stmtSyncBar1 : Statement :=
  .invoke `T.sync_threads [.pos (.integer 1), .pos (.integer 1)]

def stmtSyncBar2 : Statement :=
  .invoke `T.sync_threads [.pos (.integer 2), .pos (.integer 1)]

/-- 256-thread (8-warp) launch arguments for `T.sync_threads(1, 64)` / `T.named_barrier_arrive(1, 64)`. -/
def args64 : NamedArgs where
  issuer := prod
  barrierId := 1
  count := 64
  epoch := 1
  named := [1, 2]
  threads := 256
  warps := 8

/-- End-to-end parse + S2 reading of `T.sync_threads(1, 64)`. -/
theorem parse_and_read_sync64 (r : NamedBarrierReading) :
    stmtSync64.syncOp.toOption.bind (fun op => underReading r op args64) =
      some (.barrier
        (.bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩)
        (.wait (.phase cta 1) .ge 64 (.atomic .cta .acquire))
        Bool.false) := by
  have hparse : stmtSync64.syncOp.toOption = some (.namedBarrier (.integer 1) (.integer 64)) := rfl
  rw [hparse]; simp only [Option.bind_some]
  simpa [namedPhaseObject, args64] using
    namedBarrier_eq r (.integer 1) (.integer 64) args64 rfl (by decide) (by decide) (by decide)
      (by decide) rfl

/-- End-to-end parse + S2 reading of `T.named_barrier_arrive(1, 64)`. -/
theorem parse_and_read_arrive64 (r : NamedBarrierReading) :
    stmtArrive64.syncOp.toOption.bind (fun op => underReading r op args64) =
      some (.events [.bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩]) := by
  have hparse : stmtArrive64.syncOp.toOption = some (.namedArrive (.integer 1) (.integer 64)) := rfl
  rw [hparse]; simp only [Option.bind_some]
  simpa [namedPhaseObject, args64] using
    namedArrive_eq r (.integer 1) (.integer 64) args64 rfl (by decide) (by decide) (by decide) rfl

/-- Phase-object non-aliasing witness on the 256-thread launch (`named = [1, 2]`, `warps = 8`). -/
theorem phase_non_aliasing_64 :
    Counter.phase cta 1 ≠ Counter.phase cta 0 ∧
    Counter.phase cta 1 ≠ Counter.phase cta (blockPhaseId [1, 2] 8) ∧
    Counter.phase cta 1 ≠ Counter.phase cta (warpPhaseId [1, 2] 7) :=
  ⟨namedPhaseId_ne_cta (by decide),
   namedPhaseId_ne_blockPhaseId (by decide) 8,
   namedPhaseId_ne_warpPhaseId (by decide) 7⟩

/-! ### Positive `barrierId = 0` witnesses and closed candidate `FrozenWitnesses.tsv` witnesses -/

/-- `T.sync_threads(0, 32)` as parsed source syntax (K25/K26/K28 rank-0 named barrier). -/
def stmtSyncId0 : Statement :=
  .invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]

/-- `T.named_barrier_arrive(0, 32)` as parsed source syntax (`E-TL6` `"0-15"`). -/
def stmtArriveId0 : Statement :=
  .invoke `T.named_barrier_arrive [.pos (.integer 0), .pos (.integer 32)]

/-- 128-thread (4-warp) launch arguments for `barrierId = 0` with `named = [0, 1, 2, 3]`. -/
def argsId0 : NamedArgs where
  issuer := prod
  barrierId := 0
  count := 32
  epoch := 1
  named := [0, 1, 2, 3]
  threads := 128
  warps := 4

/-- Closed witness of `namedBarrier_eq` on `barrierId = 0` (`T.sync_threads(0, 32)`):
under owner decision (c), `id = 0` maps onto the plain block barrier counter
`Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4) = Counter.phase cta 8`. -/
theorem parse_and_read_sync_id0 :
    stmtSyncId0.syncOp.toOption.bind (fun op => underReading {} op argsId0) =
      some (.barrier
        (.bump ⟨.phase cta (blockPhaseId [0, 1, 2, 3] 4), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase cta (blockPhaseId [0, 1, 2, 3] 4)) .ge 32 (.atomic .cta .acquire))
        Bool.false) := by
  have hparse : stmtSyncId0.syncOp.toOption = some (.namedBarrier (.integer 0) (.integer 32)) := rfl
  rw [hparse]; simp only [Option.bind_some]
  simpa [namedPhaseObject, argsId0] using
    namedBarrier_eq {} (.integer 0) (.integer 32) argsId0 rfl (by decide) (by decide) (by decide)
      (by decide) rfl

/-- Closed witness of `namedArrive_eq` on `barrierId = 0` (`T.named_barrier_arrive(0, 32)`):
under owner decision (c), `id = 0` maps onto `Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4)`. -/
theorem parse_and_read_arrive_id0 :
    stmtArriveId0.syncOp.toOption.bind (fun op => underReading {} op argsId0) =
      some (.events
        [.bump ⟨.phase cta (blockPhaseId [0, 1, 2, 3] 4), .add, 1, .atomic .cta .release⟩]) := by
  have hparse : stmtArriveId0.syncOp.toOption = some (.namedArrive (.integer 0) (.integer 32)) := rfl
  rw [hparse]; simp only [Option.bind_some]
  simpa [namedPhaseObject, argsId0] using
    namedArrive_eq {} (.integer 0) (.integer 32) argsId0 rfl (by decide) (by decide) (by decide) rfl

/-- Closed witness of owner decision (c) (`namedBarrier_id0_shares_blockBarrier_counter`) on
`barrierId = 0` (`named = [0, 1, 2, 3]`, `threads = 128`, `warps = 4`): `T.sync_threads(0, 32)`,
`T.named_barrier_arrive(0, 32)`, and signed `TileLangSync.blockBarrier` all operate on one shared
counter (`Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4) = Counter.phase cta 8`). -/
theorem phase_aliasing_id0 :
    ∃ counter : Counter,
      underReading {} (.namedBarrier (.integer 0) (.integer 32)) argsId0 =
        some (.barrier
          (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
          (.wait counter .ge 32 (.atomic .cta .acquire))
          Bool.false) ∧
      underReading {} (.namedArrive (.integer 0) (.integer 32)) argsId0 =
        some (.events [.bump ⟨counter, .add, 1, .atomic .cta .release⟩]) ∧
      TileLangSync.blockBarrier
          { issuer := prod, barrier := ⟨.global 0, "", 0⟩, epoch := 1,
            named := [0, 1, 2, 3], threads := 128, warps := 4 } =
        some (.barrier
          (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
          (.wait counter .ge 128 (.atomic .cta .acquire))
          Bool.false) :=
  namedBarrier_id0_shares_blockBarrier_counter {} (.integer 0) (.integer 32) argsId0
    { issuer := prod, barrier := ⟨.global 0, "", 0⟩, epoch := 1,
      named := [0, 1, 2, 3], threads := 128, warps := 4 }
    rfl rfl (by decide) (by decide) (by decide) (by decide) rfl rfl (by decide) rfl rfl rfl

/-- Closed witness of `admitted_phase_disjoint` on non-zero `barrierId = 3` (`named = [0, 1, 2, 3]`,
`warps = 4`): `namedPhaseObject [0, 1, 2, 3] 4 cta 3` (`Counter.phase cta 3`) is distinct from
`blockPhaseId [0, 1, 2, 3] 4 = 8` and from `warpPhaseId [0, 1, 2, 3] w = 4 + w` for every `w < 4`. -/
theorem phase_non_aliasing_id3 :
    (3 ≠ 0 →
      namedPhaseObject [0, 1, 2, 3] 4 cta 3 ≠ Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4)) ∧
    ∀ w, w < 4 →
      namedPhaseObject [0, 1, 2, 3] 4 cta 3 ≠ Counter.phase cta (warpPhaseId [0, 1, 2, 3] w) := by
  let x3 : NamedArgs := { argsId0 with barrierId := 3 }
  have hread : underReading {} (.namedBarrier (.integer 3) (.integer 32)) x3 =
      some (.barrier
        (.bump ⟨namedPhaseObject [0, 1, 2, 3] 4 cta 3, .add, 1, .atomic .cta .release⟩)
        (.wait (namedPhaseObject [0, 1, 2, 3] 4 cta 3) .ge 32 (.atomic .cta .acquire))
        Bool.false) :=
    namedBarrier_eq {} (.integer 3) (.integer 32) x3 rfl (by decide) (by decide) (by decide)
      (by decide) (by decide)
  exact admitted_phase_disjoint hread cta

/-- Closed witness of `namedBarrier_eq_tileNamedBarrier` on non-zero `barrierId = 3` with a
concrete two-thread CTA roster `[prod, cons]`. -/
theorem eq_tileNamedBarrier_id3 :
    underReading {} (.namedBarrier (.integer 3) (.integer 2))
        { issuer := prod, barrierId := 3, count := 2, epoch := 1,
          named := [0, 1, 2, 3], threads := 2, warps := 1 } =
      tileNamedBarrier cta 3 2 1 [prod, cons] prod :=
  namedBarrier_eq_tileNamedBarrier {} (.integer 3) (.integer 2)
    { issuer := prod, barrierId := 3, count := 2, epoch := 1,
      named := [0, 1, 2, 3], threads := 2, warps := 1 }
    [prod, cons] rfl (by decide) (by decide) (by decide) (by decide) (by decide) rfl rfl
    (by simp [prod_ne_cons]) (by simp [prod])
    (fun a ha => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · exact ⟨0, 0, rfl⟩
      · exact ⟨0, 1, rfl⟩)

/-- Closed witness of `namedArrive_has_no_wait` on `barrierId = 0` (emits a release-only bump on
`Counter.phase cta (blockPhaseId [0, 1, 2, 3] 4)` with no wait event). -/
theorem namedArrive_no_wait_id0 :
    ∃ steps : List Event,
      Instance.events
          [.bump ⟨.phase cta (blockPhaseId [0, 1, 2, 3] 4), .add, 1, .atomic .cta .release⟩] =
        .events steps ∧
      ∀ e ∈ steps,
        (∀ ctr cmp n m, e ≠ .wait ctr cmp n m) ∧
        (∀ reach p src dst, ¬ SyncEdge reach p src (dst, e)) :=
  namedArrive_has_no_wait (by
    have h := namedArrive_eq {} (.integer 0) (.integer 32) argsId0 rfl (by decide) (by decide)
      (by decide) rfl
    simpa [namedPhaseObject, argsId0] using h)

/-- Witness of `disjoint_from_signed_underReading` carrying only the shared registered A19
trust assumption `Assumption.tilelang_barrier_phase_reading`. -/
theorem disjoint_signed_witness (r₁ : Assumption.tilelang_barrier_phase_reading) :
    TileLangSync.underReading r₁ (.namedBarrier (.integer 0) (.integer 32))
        { issuer := prod, barrier := ⟨.barrier cta, "mbar", 0⟩ } = none ∨
    underReading {} (.namedBarrier (.integer 0) (.integer 32)) argsId0 = none :=
  disjoint_from_signed_underReading r₁ {} (.namedBarrier (.integer 0) (.integer 32))
    { issuer := prod, barrier := ⟨.barrier cta, "mbar", 0⟩ } argsId0

/-! ## 2. Must-fail negative control 3: refused operands and disjointness -/

theorem refused_undeclared_id_sync (r : NamedBarrierReading) :
    underReading r (.namedBarrier (.integer 3) (.integer 64)) { args64 with barrierId := 3 } =
      none :=
  namedBarrier_not_in_named_none r _ _ _ (by decide)

theorem refused_undeclared_id_arrive (r : NamedBarrierReading) :
    underReading r (.namedArrive (.integer 3) (.integer 64)) { args64 with barrierId := 3 } =
      none :=
  namedArrive_not_in_named_none r _ _ _ (by decide)

theorem refused_zero_count_sync (r : NamedBarrierReading) :
    underReading r (.namedBarrier (.integer 1) (.integer 0)) { args64 with count := 0 } = none :=
  namedBarrier_zero_count_none r _ _ _ rfl

theorem refused_zero_count_arrive (r : NamedBarrierReading) :
    underReading r (.namedArrive (.integer 1) (.integer 0)) { args64 with count := 0 } = none :=
  namedArrive_zero_count_none r _ _ _ rfl

theorem refused_count_gt_threads (r : NamedBarrierReading) :
    underReading r (.namedBarrier (.integer 1) (.integer 300)) { args64 with count := 300 } = none :=
  namedBarrier_count_gt_threads_none r _ _ _ (by decide)

theorem refused_zero_epoch (r : NamedBarrierReading) :
    underReading r (.namedBarrier (.integer 1) (.integer 64)) { args64 with epoch := 0 } = none :=
  namedBarrier_zero_epoch_none r _ _ _ rfl

theorem refused_group_issuer (r : NamedBarrierReading) :
    underReading r (.namedBarrier (.integer 1) (.integer 64)) { args64 with issuer := .group cta 0 } =
      none :=
  nonThread_issuer_none r _ _ (fun _ _ _ h => by cases h)

theorem refused_blockBarrier_in_draft (r : NamedBarrierReading) :
    underReading r .blockBarrier args64 = none :=
  blockBarrier_none r args64

theorem disjoint_signed_refuses_named (rSigned : Assumption.tilelang_barrier_phase_reading)
    (x : TileLangSync.Args) :
    TileLangSync.underReading rSigned (.namedBarrier (.integer 1) (.integer 64)) x = none ∧
    TileLangSync.underReading rSigned (.namedArrive (.integer 1) (.integer 64)) x = none :=
  ⟨rfl, rfl⟩

/-! ## 3. Shared S2 execution helpers (zero `Staging` imports) -/

private def emptySegment (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

private theorem emptySegment_sound (a : Agent) : (emptySegment a).FootprintSound := by
  constructor
  · intro σ σ' h p _
    simp [emptySegment] at h; subst h; rfl
  · intro σ σ' h
    simp [emptySegment] at h; subst h
    exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ hl
    refine ⟨rfl, rfl, ?_⟩
    intro s' hs
    simp [emptySegment] at hs; subst hs
    exact ⟨t, rfl, fun _ h => False.elim h, hl⟩

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private def arriveEventOf : Option Instance → Event
  | some (.events [e]) => e
  | some (.barrier a _ _) => a
  | _ => .fence .plain

private def resumeEventOf : Option Instance → Event
  | some (.barrier _ w _) => w
  | _ => .fence .plain

/-- Evaluated `NamedArgs` for a 2-thread CTA barrier round on `barId` with participant count `cnt`. -/
def twoThreadArgs (who : Agent) (barId cnt : Nat) : NamedArgs where
  issuer := who
  barrierId := barId
  count := cnt
  epoch := 1
  named := [1, 2]
  threads := 2
  warps := 1

private def parsedArriveEvent (r : NamedBarrierReading) (stmt : Statement) (x : NamedArgs) : Event :=
  arriveEventOf (stmt.syncOp.toOption.bind (fun op => underReading r op x))

private def parsedResumeEvent (r : NamedBarrierReading) (stmt : Statement) (x : NamedArgs) : Event :=
  resumeEventOf (stmt.syncOp.toOption.bind (fun op => underReading r op x))

private theorem parsedArriveEvent_arrive2 (r : NamedBarrierReading) (who : Agent) {g t : Nat}
    (hi : who = .thread cta g t) :
    parsedArriveEvent r stmtArrive2 (twoThreadArgs who 1 2) =
      .bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩ := by
  have hp : stmtArrive2.syncOp.toOption = some (.namedArrive (.integer 1) (.integer 2)) := rfl
  simp only [parsedArriveEvent, hp, Option.bind_some]
  rw [namedArrive_eq r _ _ _ hi (by simp [twoThreadArgs]) (by simp [twoThreadArgs])
    (by simp [twoThreadArgs]) (by simp [twoThreadArgs])]
  rfl

private theorem parsedArriveEvent_sync2 (r : NamedBarrierReading) (who : Agent) {g t : Nat}
    (hi : who = .thread cta g t) :
    parsedArriveEvent r stmtSync2 (twoThreadArgs who 1 2) =
      .bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩ := by
  have hp : stmtSync2.syncOp.toOption = some (.namedBarrier (.integer 1) (.integer 2)) := rfl
  simp only [parsedArriveEvent, hp, Option.bind_some]
  rw [namedBarrier_eq r _ _ _ hi (by simp [twoThreadArgs]) (by simp [twoThreadArgs])
    (by simp [twoThreadArgs]) (by simp [twoThreadArgs]) (by simp [twoThreadArgs])]
  rfl

private theorem parsedResumeEvent_sync2 (r : NamedBarrierReading) (who : Agent) {g t : Nat}
    (hi : who = .thread cta g t) :
    parsedResumeEvent r stmtSync2 (twoThreadArgs who 1 2) =
      .wait (.phase cta 1) .ge 2 (.atomic .cta .acquire) := by
  have hp : stmtSync2.syncOp.toOption = some (.namedBarrier (.integer 1) (.integer 2)) := rfl
  simp only [parsedResumeEvent, hp, Option.bind_some]
  rw [namedBarrier_eq r _ _ _ hi (by simp [twoThreadArgs]) (by simp [twoThreadArgs])
    (by simp [twoThreadArgs]) (by simp [twoThreadArgs]) (by simp [twoThreadArgs])]
  rfl

private theorem parsedArriveEvent_syncBar1 (r : NamedBarrierReading) :
    parsedArriveEvent r stmtSyncBar1 (twoThreadArgs prod 1 1) =
      .bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩ := by
  have hp : stmtSyncBar1.syncOp.toOption = some (.namedBarrier (.integer 1) (.integer 1)) := rfl
  simp only [parsedArriveEvent, hp, Option.bind_some]
  rw [namedBarrier_eq r _ _ _ rfl (by simp [twoThreadArgs]) (by decide) (by decide)
    (by decide) rfl]
  rfl

private theorem parsedResumeEvent_syncBar1 (r : NamedBarrierReading) :
    parsedResumeEvent r stmtSyncBar1 (twoThreadArgs prod 1 1) =
      .wait (.phase cta 1) .ge 1 (.atomic .cta .acquire) := by
  have hp : stmtSyncBar1.syncOp.toOption = some (.namedBarrier (.integer 1) (.integer 1)) := rfl
  simp only [parsedResumeEvent, hp, Option.bind_some]
  rw [namedBarrier_eq r _ _ _ rfl (by simp [twoThreadArgs]) (by decide) (by decide)
    (by decide) rfl]
  rfl

private theorem parsedArriveEvent_syncBar2 (r : NamedBarrierReading) :
    parsedArriveEvent r stmtSyncBar2 (twoThreadArgs cons 2 1) =
      .bump ⟨.phase cta 2, .add, 1, .atomic .cta .release⟩ := by
  have hp : stmtSyncBar2.syncOp.toOption = some (.namedBarrier (.integer 2) (.integer 1)) := rfl
  simp only [parsedArriveEvent, hp, Option.bind_some]
  rw [namedBarrier_eq r _ _ _ rfl (by simp [twoThreadArgs]) (by decide) (by decide)
    (by decide) rfl]
  rfl

private theorem parsedResumeEvent_syncBar2 (r : NamedBarrierReading) :
    parsedResumeEvent r stmtSyncBar2 (twoThreadArgs cons 2 1) =
      .wait (.phase cta 2) .ge 1 (.atomic .cta .acquire) := by
  have hp : stmtSyncBar2.syncOp.toOption = some (.namedBarrier (.integer 2) (.integer 1)) := rfl
  simp only [parsedResumeEvent, hp, Option.bind_some]
  rw [namedBarrier_eq r _ _ _ rfl (by simp [twoThreadArgs]) (by decide) (by decide)
    (by decide) rfl]
  rfl

/-! ## 4. Positive S2 execution witnesses (`Safe` and `Completes`)

Both the split barrier (`prodWaits = Bool.false`: producer `T.named_barrier_arrive(1, 2)` +
consumer `T.sync_threads(1, 2)`) and the symmetric barrier (`prodWaits = Bool.true`: both
`T.sync_threads(1, 2)`) share one launch family and one invariant proof. -/

inductive HandoffPC where
  | p0 | p1 | p2 | pDone
  | c0 | c1 | c2 | cDone
  deriving DecidableEq

def emStore : Emission := ⟨prod, .access .store sharedCell .plain, .store payload⟩
def emLoad : Emission := ⟨cons, .access .load sharedCell .plain, .noValue⟩

def emProdArrive (r : NamedBarrierReading) (prodWaits : Bool) : Emission :=
  ⟨prod,
   if prodWaits then parsedArriveEvent r stmtSync2 (twoThreadArgs prod 1 2)
   else parsedArriveEvent r stmtArrive2 (twoThreadArgs prod 1 2),
   .noValue⟩

def emProdWait (r : NamedBarrierReading) : Emission :=
  ⟨prod, parsedResumeEvent r stmtSync2 (twoThreadArgs prod 1 2), .noValue⟩

def emConsArrive (r : NamedBarrierReading) : Emission :=
  ⟨cons, parsedArriveEvent r stmtSync2 (twoThreadArgs cons 1 2), .noValue⟩

def emConsWait (r : NamedBarrierReading) : Emission :=
  ⟨cons, parsedResumeEvent r stmtSync2 (twoThreadArgs cons 1 2), .noValue⟩

private theorem emProdArrive_eq (r : NamedBarrierReading) (prodWaits : Bool) :
    emProdArrive r prodWaits =
      ⟨prod, .bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
  cases prodWaits <;> simp [emProdArrive, parsedArriveEvent_sync2 r prod rfl,
    parsedArriveEvent_arrive2 r prod rfl]

private theorem emProdWait_eq (r : NamedBarrierReading) :
    emProdWait r = ⟨prod, .wait (.phase cta 1) .ge 2 (.atomic .cta .acquire), .noValue⟩ := by
  simp [emProdWait, parsedResumeEvent_sync2 r prod rfl]

private theorem emConsArrive_eq (r : NamedBarrierReading) :
    emConsArrive r = ⟨cons, .bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
  simp [emConsArrive, parsedArriveEvent_sync2 r cons rfl]

private theorem emConsWait_eq (r : NamedBarrierReading) :
    emConsWait r = ⟨cons, .wait (.phase cta 1) .ge 2 (.atomic .cta .acquire), .noValue⟩ := by
  simp [emConsWait, parsedResumeEvent_sync2 r cons rfl]

private def prodNext (r : NamedBarrierReading) (prodWaits : Bool) : HandoffPC → Next HandoffPC
  | .p0 => .emitGroup emStore [] (fun _ => .p1)
  | .p1 => .emitGroup (emProdArrive r prodWaits) [] (fun _ => if prodWaits then .p2 else .pDone)
  | .p2 => .emitGroup (emProdWait r) [] (fun _ => .pDone)
  | _ => .finish

private def consNext (r : NamedBarrierReading) : HandoffPC → Next HandoffPC
  | .c0 => .emitGroup (emConsArrive r) [] (fun _ => .c1)
  | .c1 => .emitGroup (emConsWait r) [] (fun _ => .c2)
  | .c2 => .emitGroup emLoad [] (fun _ => .cDone)
  | _ => .finish

/-- Two-thread CTA launch whose barrier emissions come directly from `Statement.syncOp` and
`TileLangNamedBarrier.underReading r`. `prodWaits = Bool.false` uses `T.named_barrier_arrive(1, 2)`
on the producer and `T.sync_threads(1, 2)` on the consumer; `prodWaits = Bool.true` uses
`T.sync_threads(1, 2)` on both threads. -/
def handoffLaunch (r : NamedBarrierReading) (prodWaits : Bool) (w : CellWrites) : Launch HandoffPC where
  program a := ⟨fun _ => emptySegment a, fun pc _ =>
    if a = prod then prodNext r prodWaits pc
    else if a = cons then consNext r pc
    else .finish⟩
  start a := if a = prod then some .p0 else if a = cons then some .c0 else none
  symm := fun _ => Bool.false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster c := if c = .phase cta 1 then some [prod, cons] else none
  cells := w

private def bar1 : Counter := .phase cta 1
private def arrBump : Event := .bump ⟨bar1, .add, 1, .atomic .cta .release⟩
private def waitEv : Event := .wait bar1 .ge 2 (.atomic .cta .acquire)

private def prodArrOcc : Occurrence := .issued prod ⟨prod, arrBump, .noValue⟩
private def prodWaitOcc : Occurrence := .issued prod ⟨prod, waitEv, .noValue⟩
private def consArrOcc : Occurrence := .issued cons ⟨cons, arrBump, .noValue⟩
private def consWaitOcc : Occurrence := .issued cons ⟨cons, waitEv, .noValue⟩
private def storeOcc : Occurrence := .issued prod emStore
private def loadOcc : Occurrence := .issued cons emLoad

private def prodCursor (r : NamedBarrierReading) (pw : Bool) : Nat → Option (Cursor HandoffPC)
  | 0 => some (.ready .p0)
  | 1 => some (.waiting emStore [] (fun _ => .p1))
  | 2 => some (.ready .p1)
  | 3 => some (.waiting (emProdArrive r pw) [] (fun _ => if pw then .p2 else .pDone))
  | 4 => some (.ready .p2)
  | 5 => some (.waiting (emProdWait r) [] (fun _ => .pDone))
  | 6 => some (.ready .pDone)
  | _ => none

private def consCursor (r : NamedBarrierReading) : Nat → Option (Cursor HandoffPC)
  | 0 => some (.ready .c0)
  | 1 => some (.waiting (emConsArrive r) [] (fun _ => .c1))
  | 2 => some (.ready .c1)
  | 3 => some (.waiting (emConsWait r) [] (fun _ => .c2))
  | 4 => some (.ready .c2)
  | 5 => some (.waiting emLoad [] (fun _ => .cDone))
  | 6 => some (.ready .cDone)
  | _ => none

private def HandoffShape (x : Occurrence) : Prop :=
  x = .segment prod ∅ ∅ ∨ x = .segment cons ∅ ∅ ∨
  x = storeOcc ∨ x = prodArrOcc ∨ x = prodWaitOcc ∨
  x = consArrOcc ∨ x = consWaitOcc ∨ x = loadOcc

private def countArr (h : History) (who : Agent) : Nat :=
  (h.filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨bar1, .add, 1, .atomic .cta .release⟩))

private structure HandoffInvAt (r : NamedBarrierReading) (pw : Bool) (w : CellWrites)
    (s : Config HandoffPC) (ps cs : Nat) : Prop where
  pendingEmpty : s.pending = []
  otherNone : ∀ a, a ≠ prod → a ≠ cons → s.pc a = none
  psLe : ps ≤ 7
  csLe : cs ≤ 7
  pwIfWait : (ps = 4 ∨ ps = 5) → pw = Bool.true
  prodPC : s.pc prod = prodCursor r pw ps
  consPC : s.pc cons = consCursor r cs
  shape : ∀ x ∈ s.history, HandoffShape x
  storeAbsent : ps ≤ 1 → storeOcc ∉ s.history
  storePresent : 2 ≤ ps → ∃ i : Nat, s.history[i]? = some storeOcc
  prodArrCount : countArr s.history prod = if 4 ≤ ps then 1 else 0
  consArrCount : countArr s.history cons = if 2 ≤ cs then 1 else 0
  loadAbsent : cs ≤ 5 → loadOcc ∉ s.history
  storeBeforeArr : 4 ≤ ps → ∃ i j : Nat, i < j ∧ s.history[i]? = some storeOcc ∧
    s.history[j]? = some prodArrOcc
  storeUnique : ∀ i j : Nat, s.history[i]? = some storeOcc → s.history[j]? = some storeOcc → i = j
  loadUnique : ∀ i j : Nat, s.history[i]? = some loadOcc → s.history[j]? = some loadOcc → i = j
  prodArrUnique : ∀ i j : Nat, s.history[i]? = some prodArrOcc → s.history[j]? = some prodArrOcc → i = j
  consWaitUnique : ∀ i j : Nat, s.history[i]? = some consWaitOcc → s.history[j]? = some consWaitOcc → i = j
  prodArrAbsent : ps ≤ 3 → prodArrOcc ∉ s.history
  consWaitAbsent : cs ≤ 3 → consWaitOcc ∉ s.history
  waitOrdered : 4 ≤ cs → 4 ≤ ps ∧
    ∃ i j : Nat, i < j ∧ s.history[i]? = some prodArrOcc ∧ s.history[j]? = some consWaitOcc ∧
      countArr (s.history.take (i + 1)) prod = 1 ∧
      1 ≤ countArr (s.history.take j) prod ∧ 1 ≤ countArr (s.history.take j) cons
  loadAfterWait : 6 ≤ cs → ∃ i j : Nat, i < j ∧ s.history[i]? = some consWaitOcc ∧
    s.history[j]? = some loadOcc
  rosterOk : RosterDiscipline (handoffLaunch r pw w) s.trace

private def HandoffInv (r : NamedBarrierReading) (pw : Bool) (w : CellWrites)
    (s : Config HandoffPC) : Prop :=
  ∃ ps cs, HandoffInvAt r pw w s ps cs

private theorem countArr_append (h : History) (x : Occurrence) (who : Agent) :
    countArr (h ++ [x]) who = countArr h who +
      match x.event? with
      | some ae => if ae.1 = who ∧ ae.2.bump? = some ⟨bar1, .add, 1, .atomic .cta .release⟩ then 1 else 0
      | none => 0 := by
  unfold countArr
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
  cases he : x.event? with
  | none => simp
  | some ae =>
    simp only [List.countP_append, List.countP_cons, List.countP_nil, Nat.zero_add]
    split_ifs <;> simp_all

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (e : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [e]) c =
      match e.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases e.2.bump? <;> simp

private theorem filterMap_append_none {α β : Type} (f : α → Option β) (l : List α) (x : α)
    (hx : f x = none) :
    (l ++ [x]).filterMap f = l.filterMap f := by
  simp [List.filterMap_append, hx]

private theorem filterMap_append_some {α β : Type} (f : α → Option β) (l : List α) (x : α) (b : β)
    (hx : f x = some b) :
    (l ++ [x]).filterMap f = l.filterMap f ++ [b] := by
  simp [List.filterMap_append, hx]

private theorem bar1_value_eq (h : History) (hshape : ∀ x ∈ h, HandoffShape x) :
    Counter.value (handoffLaunch r pw w).initialCount (h.filterMap Occurrence.event?) bar1 =
      countArr h prod + countArr h cons := by
  induction h using List.reverseRecOn with
  | nil =>
    simp [Counter.value, countArr, Launch.initialCount, handoffLaunch, bar1]
  | append_singleton l x ih =>
    have hl : ∀ y ∈ l, HandoffShape y := fun y hy => hshape y (by simp [hy])
    have hx : HandoffShape x := hshape x (by simp)
    have ih' := ih hl
    rw [countArr_append, countArr_append]
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · rw [filterMap_append_none Occurrence.event? l _ rfl, ih']; simp [Occurrence.event?]
    · rw [filterMap_append_none Occurrence.event? l _ rfl, ih']; simp [Occurrence.event?]
    · rw [filterMap_append_some Occurrence.event? l storeOcc (prod, emStore.event) rfl,
        counter_value_append_one, ih']
      simp [storeOcc, emStore, Occurrence.event?, Event.bump?]
    · rw [filterMap_append_some Occurrence.event? l prodArrOcc (prod, arrBump) rfl,
        counter_value_append_one, ih']
      simp [prodArrOcc, arrBump, Occurrence.event?, Event.bump?, SignalOp.apply, prod_ne_cons,
        Nat.add_right_comm]
    · rw [filterMap_append_some Occurrence.event? l prodWaitOcc (prod, waitEv) rfl,
        counter_value_append_one, ih']
      simp [prodWaitOcc, waitEv, Occurrence.event?, Event.bump?]
    · rw [filterMap_append_some Occurrence.event? l consArrOcc (cons, arrBump) rfl,
        counter_value_append_one, ih']
      simp [consArrOcc, arrBump, Occurrence.event?, Event.bump?, SignalOp.apply,
        Ne.symm prod_ne_cons, Nat.add_assoc]
    · rw [filterMap_append_some Occurrence.event? l consWaitOcc (cons, waitEv) rfl,
        counter_value_append_one, ih']
      simp [consWaitOcc, waitEv, Occurrence.event?, Event.bump?]
    · rw [filterMap_append_some Occurrence.event? l loadOcc (cons, emLoad.event) rfl,
        counter_value_append_one, ih']
      simp [loadOcc, emLoad, Occurrence.event?, Event.bump?]

private theorem countArr_eq_trace_arrivals (h : History) (who : Agent)
    (hshape : ∀ x ∈ h, HandoffShape x) :
    Trace.arrivals (h.filterMap Occurrence.event?) who bar1 = countArr h who := by
  unfold Trace.arrivals countArr
  induction h using List.reverseRecOn with
  | nil => simp
  | append_singleton l x ih =>
    have hl : ∀ y ∈ l, HandoffShape y := fun y hy => hshape y (by simp [hy])
    have hx : HandoffShape x := hshape x (by simp)
    simp only [List.filterMap_append, List.countP_append]
    rw [ih hl]
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals simp [storeOcc, prodArrOcc, prodWaitOcc, consArrOcc, consWaitOcc, loadOcc,
      emStore, emLoad, arrBump, waitEv, Occurrence.event?, Event.bump?]

private theorem rosterDiscipline_append_nonbarrier {l : Launch HandoffPC} {tr : Trace}
    {e : Agent × Event} (h : RosterDiscipline l tr)
    (hb : ∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier)
    (hw : ∀ c cmp n m, e.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    obtain ⟨rfl, rfl⟩ : tr = pre ∧ e = x := by simpa using heq
    exact ⟨fun b hbm hbc => absurd (hbc ▸ hc) (hb b hbm),
           fun cmp n m _ hwe _ => absurd hc (hw c cmp n m hwe)⟩
  | append_singleton post' last =>
    have heq' : tr ++ [e] = (pre ++ x :: post') ++ [last] := by simp [heq]
    have htr : tr = pre ++ x :: post' := List.append_inj_left' heq' rfl
    exact h pre x post' htr c hc

private theorem rosterDiscipline_append_arrive {r : NamedBarrierReading} {pw : Bool} {w : CellWrites}
    {tr : Trace} {who : Agent} (h : RosterDiscipline (handoffLaunch r pw w) tr)
    (hmem : who ∈ [prod, cons]) (hzero : Trace.arrivals tr who bar1 = 0) :
    RosterDiscipline (handoffLaunch r pw w) (tr ++ [(who, arrBump)]) := by
  intro pre x post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    obtain ⟨rfl, rfl⟩ : tr = pre ∧ (who, arrBump) = x := by simpa using heq
    refine ⟨?_, ?_⟩
    · intro b hbm hbc
      simp only [arrBump, Event.bump?, Option.some.injEq] at hbm
      subst hbm hbc
      exact ⟨[prod, cons], .atomic .cta .release,
        by simp [handoffLaunch, bar1], by simp [prod_ne_cons],
        by simp [Launch.initialCount, handoffLaunch, bar1],
        hmem, rfl, Or.inl hzero⟩
    · intro cmp n m _ hwe; cases hwe
  | append_singleton post' last =>
    have heq' : tr ++ [(who, arrBump)] = (pre ++ x :: post') ++ [last] := by simp [heq]
    have htr : tr = pre ++ x :: post' := List.append_inj_left' heq' rfl
    exact h pre x post' htr c hc

private theorem rosterDiscipline_append_wait {r : NamedBarrierReading} {pw : Bool} {w : CellWrites}
    {tr : Trace} {who : Agent} (h : RosterDiscipline (handoffLaunch r pw w) tr)
    (hmem : who ∈ [prod, cons]) (hone : Trace.arrivals tr who bar1 = 1) :
    RosterDiscipline (handoffLaunch r pw w) (tr ++ [(who, waitEv)]) := by
  intro pre x post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    obtain ⟨rfl, rfl⟩ : tr = pre ∧ (who, waitEv) = x := by simpa using heq
    refine ⟨?_, ?_⟩
    · intro b hbm; simp [waitEv, Event.bump?] at hbm
    · intro cmp n m members hwe hr
      simp only [waitEv, Event.wait.injEq] at hwe
      obtain ⟨rfl, rfl, rfl, rfl⟩ := hwe
      simp only [handoffLaunch, bar1, ↓reduceIte, Option.some.injEq] at hr
      subst hr
      exact ⟨hmem, rfl, by rw [hone]; decide, by simp [hone]⟩
  | append_singleton post' last =>
    have heq' : tr ++ [(who, waitEv)] = (pre ++ x :: post') ++ [last] := by simp [heq]
    have htr : tr = pre ++ x :: post' := List.append_inj_left' heq' rfl
    exact h pre x post' htr c hc

private theorem getElem?_append_left_some {α : Type} {l r : List α} {i : Nat} {x : α}
    (h : l[i]? = some x) : (l ++ r)[i]? = some x := by
  have hi : i < l.length := by
    by_contra hn
    rw [List.getElem?_eq_none (Nat.le_of_not_lt hn)] at h
    cases h
  rw [List.getElem?_append_left hi]; exact h

private theorem getElem?_lt_length {α : Type} {l : List α} {i : Nat} {x : α}
    (h : l[i]? = some x) : i < l.length := by
  by_contra hn
  rw [List.getElem?_eq_none (Nat.le_of_not_lt hn)] at h
  cases h

private theorem getElem?_append_singleton_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hi : i < l.length
  · rw [List.getElem?_append_left hi] at h
    exact Or.inl ⟨hi, h⟩
  · have hge : l.length ≤ i := Nat.le_of_not_lt hi
    rw [List.getElem?_append_right hge] at h
    cases hd : i - l.length with
    | zero =>
      rw [hd] at h; simp at h
      exact Or.inr ⟨by omega, h.symm⟩
    | succ k =>
      rw [hd] at h; simp at h

private theorem find_in_history_of_countArr_eq_one {h : History} {who : Agent}
    (hshape : ∀ x ∈ h, HandoffShape x) (hc : countArr h who = 1)
    (hwho : who = prod ∨ who = cons) :
    ∃ i, h[i]? = some (if who = prod then prodArrOcc else consArrOcc) ∧
      countArr (h.take (i + 1)) who = 1 := by
  induction h using List.reverseRecOn with
  | nil => simp [countArr] at hc
  | append_singleton l x ih =>
    have hl : ∀ y ∈ l, HandoffShape y := fun y hy => hshape y (by simp [hy])
    have hx : HandoffShape x := hshape x (by simp)
    rw [countArr_append] at hc
    by_cases h1 : countArr l who = 1
    · obtain ⟨i, hi, hti⟩ := ih hl h1
      have ilt := getElem?_lt_length hi
      refine ⟨i, by rw [List.getElem?_append_left ilt]; exact hi, ?_⟩
      rw [List.take_append_of_le_length (by omega)]; exact hti
    · have hzero : countArr l who = 0 := by
        split at hc
        · split_ifs at hc <;> omega
        · omega
      refine ⟨l.length, ?_, ?_⟩
      · rw [List.getElem?_append_right (Nat.le_refl _)]; simp
        rcases hwho with rfl | rfl
        · simp only [↓reduceIte]
          rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals simp [storeOcc, prodArrOcc, prodWaitOcc, consArrOcc, consWaitOcc, loadOcc,
            emStore, emLoad, arrBump, waitEv, Occurrence.event?, Event.bump?,
            Ne.symm prod_ne_cons, hzero] at hc ⊢
        · simp only [Ne.symm prod_ne_cons, ↓reduceIte]
          rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          all_goals simp [storeOcc, prodArrOcc, prodWaitOcc, consArrOcc, consWaitOcc, loadOcc,
            emStore, emLoad, arrBump, waitEv, Occurrence.event?, Event.bump?, prod_ne_cons,
            hzero] at hc ⊢
      · have hlen : (l ++ [x]).length = l.length + 1 := by simp
        rw [← hlen, List.take_length, countArr_append]
        exact hc

private theorem fireGroup_singleton_inv {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {x : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [x] final vs) :
    ∃ mem pending v, Fire l m x mem pending v ∧
      final = ⟨mem, m.history ++ [.issued a x], pending⟩ := by
  cases fg with
  | cons _ _ _ fire rest =>
    cases rest with
    | nil => exact ⟨_, _, _, fire, rfl⟩

private theorem unique_append_ne {α : Type} {l : List α} {x target : α}
    (huniq : ∀ i j : Nat, l[i]? = some target → l[j]? = some target → i = j) (hne : x ≠ target) :
    ∀ i j : Nat, (l ++ [x])[i]? = some target → (l ++ [x])[j]? = some target → i = j := by
  intro i j hi hj
  rcases getElem?_append_singleton_cases hi with ⟨_, hi⟩ | ⟨_, hEq⟩
  · rcases getElem?_append_singleton_cases hj with ⟨_, hj⟩ | ⟨_, hEq⟩
    · exact huniq i j hi hj
    · exact absurd hEq.symm hne
  · exact absurd hEq.symm hne

private theorem unique_append_absent {α : Type} {l : List α} {target : α}
    (habs : target ∉ l) :
    ∀ i j : Nat, (l ++ [target])[i]? = some target → (l ++ [target])[j]? = some target → i = j := by
  intro i j hi hj
  rcases getElem?_append_singleton_cases hi with ⟨_, hi⟩ | ⟨rfl, _⟩
  · exact absurd (List.mem_of_getElem? hi) habs
  · rcases getElem?_append_singleton_cases hj with ⟨_, hj⟩ | ⟨rfl, _⟩
    · exact absurd (List.mem_of_getElem? hj) habs
    · rfl

private theorem inv_initial (r : NamedBarrierReading) (pw : Bool) (w : CellWrites) (σ : DistState) :
    HandoffInv r pw w ((handoffLaunch r pw w).initial σ) :=
  ⟨0, 0,
    { pendingEmpty := rfl
      otherNone := fun a hp hc => by simp [Launch.initial, handoffLaunch, hp, hc]
      psLe := by decide
      csLe := by decide
      pwIfWait := fun h => by omega
      prodPC := by simp [Launch.initial, handoffLaunch, prodCursor]
      consPC := by simp [Launch.initial, handoffLaunch, consCursor, Ne.symm prod_ne_cons]
      shape := fun _ hx => by simp [Launch.initial] at hx
      storeAbsent := fun _ hx => by simp [Launch.initial] at hx
      storePresent := fun h => by omega
      prodArrCount := by simp [Launch.initial, countArr]
      consArrCount := by simp [Launch.initial, countArr]
      loadAbsent := fun _ hx => by simp [Launch.initial] at hx
      storeBeforeArr := fun h => by omega
      storeUnique := fun _ _ h => by simp [Launch.initial] at h
      loadUnique := fun _ _ h => by simp [Launch.initial] at h
      prodArrUnique := fun _ _ h => by simp [Launch.initial] at h
      consWaitUnique := fun _ _ h => by simp [Launch.initial] at h
      prodArrAbsent := fun _ hx => by simp [Launch.initial] at hx
      consWaitAbsent := fun _ hx => by simp [Launch.initial] at hx
      waitOrdered := fun h => by omega
      loadAfterWait := fun h => by omega
      rosterOk := fun pre _ _ heq => by simp [Launch.initial, Machine.trace] at heq }⟩

/-- Shared preservation lemma for any empty-segment step that advances either `ps` or `cs`
without changing the `2`/`4`/`6` threshold crossings. -/
private theorem inv_append_seg {r : NamedBarrierReading} {pw : Bool} {w : CellWrites}
    {s : Config HandoffPC} {ps cs ps' cs' : Nat} {a : Agent}
    {pc' : Agent → Option (Cursor HandoffPC)}
    (inv : HandoffInvAt r pw w s ps cs) (ha : a = prod ∨ a = cons)
    (hpsLe : ps' ≤ 7) (hcsLe : cs' ≤ 7)
    (hpw : (ps' = 4 ∨ ps' = 5) → pw = Bool.true)
    (hother : ∀ b, b ≠ prod → b ≠ cons → pc' b = none)
    (hpPC : pc' prod = prodCursor r pw ps') (hcPC : pc' cons = consCursor r cs')
    (h1 : ps' ≤ 1 → ps ≤ 1) (h2 : 2 ≤ ps' → 2 ≤ ps)
    (h4 : (4 ≤ ps') ↔ (4 ≤ ps)) (h3 : ps' ≤ 3 → ps ≤ 3)
    (hc2 : (2 ≤ cs') ↔ (2 ≤ cs)) (hc3 : cs' ≤ 3 → cs ≤ 3)
    (hc4 : 4 ≤ cs' → 4 ≤ cs) (hc5 : cs' ≤ 5 → cs ≤ 5) (hc6 : 6 ≤ cs' → 6 ≤ cs) :
    HandoffInvAt r pw w
      { s with history := s.history ++ [.segment a ∅ ∅], pc := pc' } ps' cs' where
  pendingEmpty := inv.pendingEmpty
  otherNone := hother
  psLe := hpsLe
  csLe := hcsLe
  pwIfWait := hpw
  prodPC := hpPC
  consPC := hcPC
  shape := fun x hx => by
    simp at hx
    rcases hx with hx | rfl
    · exact inv.shape x hx
    · rcases ha with rfl | rfl <;> simp [HandoffShape]
  storeAbsent := fun h hx => by simp [storeOcc] at hx; exact inv.storeAbsent (h1 h) hx
  storePresent := fun h => by
    obtain ⟨i, hi⟩ := inv.storePresent (h2 h); exact ⟨i, getElem?_append_left_some hi⟩
  prodArrCount := by
    rw [countArr_append]; simp only [Occurrence.event?, Nat.add_zero, inv.prodArrCount]
    by_cases h : 4 ≤ ps <;> simp [h, h4.mpr, h4]
  consArrCount := by
    rw [countArr_append]; simp only [Occurrence.event?, Nat.add_zero, inv.consArrCount]
    by_cases h : 2 ≤ cs <;> simp [h, hc2.mpr, hc2]
  loadAbsent := fun h hx => by simp [loadOcc] at hx; exact inv.loadAbsent (hc5 h) hx
  storeBeforeArr := fun h => by
    obtain ⟨i, j, hlt, hi, hj⟩ := inv.storeBeforeArr (h4.mp h)
    exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
  storeUnique := unique_append_ne inv.storeUnique (by simp [storeOcc])
  loadUnique := unique_append_ne inv.loadUnique (by simp [loadOcc])
  prodArrUnique := unique_append_ne inv.prodArrUnique (by simp [prodArrOcc])
  consWaitUnique := unique_append_ne inv.consWaitUnique (by simp [consWaitOcc])
  prodArrAbsent := fun h hx => by simp [prodArrOcc] at hx; exact inv.prodArrAbsent (h3 h) hx
  consWaitAbsent := fun h hx => by simp [consWaitOcc] at hx; exact inv.consWaitAbsent (hc3 h) hx
  waitOrdered := fun h => by
    obtain ⟨hp4, i, j, hlt, hi, hj, hi1, hj1, hj2⟩ := inv.waitOrdered (hc4 h)
    have jlt := getElem?_lt_length hj
    exact ⟨h4.mpr hp4, i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj,
      by rwa [List.take_append_of_le_length (by omega)],
      by rwa [List.take_append_of_le_length (by omega)],
      by rwa [List.take_append_of_le_length (by omega)]⟩
  loadAfterWait := fun h => by
    obtain ⟨i, j, hlt, hi, hj⟩ := inv.loadAfterWait (hc6 h)
    exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
  rosterOk := by
    have htr : (s.history ++ [Occurrence.segment a ∅ ∅]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [Occurrence.segment a ∅ ∅]).filterMap Occurrence.event?)
    rw [htr]; exact inv.rosterOk

private theorem inv_step {r : NamedBarrierReading} {pw : Bool} {w : CellWrites}
    {s t : Config HandoffPC} {c : Choice}
    (hinv : HandoffInv r pw w s) (mv : step (handoffLaunch r pw w) s c t) :
    HandoffInv r pw w t := by
  obtain ⟨ps, cs, inv⟩ := hinv
  cases mv with
  | deliver outstanding =>
    rw [inv.pendingEmpty] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC code _ _ success =>
    have hmem : mem = s.mem := by
      rw [code] at success; simp [handoffLaunch, emptySegment] at success; exact success.symm
    subst hmem
    have ha : a = prod ∨ a = cons := by
      by_contra h; push Not at h; rw [inv.otherNone a h.1 h.2] at atPC; cases atPC
    have hreads : seg.reads s.mem = ∅ := by rw [code]; rfl
    have hwrites : seg.writes s.mem = ∅ := by rw [code]; rfl
    rw [hreads, hwrites]
    rcases ha with rfl | rfl
    · have hpc := inv.prodPC; rw [atPC] at hpc
      match ps with
      | 1 | 3 | 5 | 7 | _ + 8 => simp [prodCursor] at hpc
      | 0 =>
        simp [prodCursor] at hpc; subst hpc
        exact ⟨1, cs, inv_append_seg inv (Or.inl rfl) (by decide) inv.csLe (fun h => by omega)
          (fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc])
          (by simp [handoffLaunch, prodNext, Next.cursor, prodCursor])
          (by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC])
          (by omega) (by omega) (by omega) (by omega) Iff.rfl id id id id⟩
      | 2 =>
        simp [prodCursor] at hpc; subst hpc
        exact ⟨3, cs, inv_append_seg inv (Or.inl rfl) (by decide) inv.csLe (fun h => by omega)
          (fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc])
          (by simp [handoffLaunch, prodNext, Next.cursor, prodCursor])
          (by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC])
          (by omega) (by omega) (by omega) (by omega) Iff.rfl id id id id⟩
      | 4 =>
        simp [prodCursor] at hpc; subst hpc
        exact ⟨5, cs, inv_append_seg inv (Or.inl rfl) (by decide) inv.csLe
          (fun _ => inv.pwIfWait (Or.inl rfl))
          (fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc])
          (by simp [handoffLaunch, prodNext, Next.cursor, prodCursor])
          (by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC])
          (by omega) (by omega) (by omega) (by omega) Iff.rfl id id id id⟩
      | 6 =>
        simp [prodCursor] at hpc; subst hpc
        exact ⟨7, cs, inv_append_seg inv (Or.inl rfl) (by decide) inv.csLe (fun h => by omega)
          (fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc])
          (by simp [handoffLaunch, prodNext, Next.cursor, prodCursor])
          (by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC])
          (by omega) (by omega) (by omega) (by omega) Iff.rfl id id id id⟩
    · have hpc := inv.consPC; rw [atPC] at hpc
      match cs with
      | 1 | 3 | 5 | 7 | _ + 8 => simp [consCursor] at hpc
      | 0 =>
        simp [consCursor] at hpc; subst hpc
        exact ⟨ps, 1, inv_append_seg inv (Or.inr rfl) inv.psLe (by decide) inv.pwIfWait
          (fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc])
          (by simp [Function.update_of_ne prod_ne_cons, inv.prodPC])
          (by simp [handoffLaunch, consNext, Next.cursor, consCursor, Ne.symm prod_ne_cons])
          id id Iff.rfl id (by omega) (by omega) (by omega) (by omega) (by omega)⟩
      | 2 =>
        simp [consCursor] at hpc; subst hpc
        exact ⟨ps, 3, inv_append_seg inv (Or.inr rfl) inv.psLe (by decide) inv.pwIfWait
          (fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc])
          (by simp [Function.update_of_ne prod_ne_cons, inv.prodPC])
          (by simp [handoffLaunch, consNext, Next.cursor, consCursor, Ne.symm prod_ne_cons])
          id id Iff.rfl id (by omega) (by omega) (by omega) (by omega) (by omega)⟩
      | 4 =>
        simp [consCursor] at hpc; subst hpc
        exact ⟨ps, 5, inv_append_seg inv (Or.inr rfl) inv.psLe (by decide) inv.pwIfWait
          (fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc])
          (by simp [Function.update_of_ne prod_ne_cons, inv.prodPC])
          (by simp [handoffLaunch, consNext, Next.cursor, consCursor, Ne.symm prod_ne_cons])
          id id Iff.rfl id (by omega) (by omega) (by omega) (by omega) (by omega)⟩
      | 6 =>
        simp [consCursor] at hpc; subst hpc
        exact ⟨ps, 7, inv_append_seg inv (Or.inr rfl) inv.psLe (by decide) inv.pwIfWait
          (fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc])
          (by simp [Function.update_of_ne prod_ne_cons, inv.prodPC])
          (by simp [handoffLaunch, consNext, Next.cursor, consCursor, Ne.symm prod_ne_cons])
          id id Iff.rfl id (by omega) (by omega) (by omega) (by omega) (by omega)⟩
  | @fire a h tail k final values atPC owned events =>
    have ha : a = prod ∨ a = cons := by
      by_contra hn; push Not at hn; rw [inv.otherNone a hn.1 hn.2] at atPC; cases atPC
    rcases ha with rfl | rfl
    · have hpc := inv.prodPC; rw [atPC] at hpc
      match ps with
      | 0 | 2 | 4 | 6 | 7 | _ + 8 => simp [prodCursor] at hpc
      | 1 =>
        simp [prodCursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pending, v, hf, rfl⟩ := fireGroup_singleton_inv events
        cases hf
        have hshape' : ∀ x ∈ s.history ++ [storeOcc], HandoffShape x := by
          intro x hx; simp at hx
          rcases hx with hx | rfl
          · exact inv.shape x hx
          · simp [HandoffShape]
        have hca : ∀ who, countArr (s.history ++ [storeOcc]) who = countArr s.history who := by
          intro who; rw [countArr_append]
          simp [storeOcc, emStore, Occurrence.event?, Event.bump?]
        exact ⟨2, cs,
          { pendingEmpty := inv.pendingEmpty
            otherNone := fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc]
            psLe := by decide, csLe := inv.csLe
            pwIfWait := fun h => by omega
            prodPC := by simp [prodCursor]
            consPC := by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC]
            shape := hshape'
            storeAbsent := fun h => by omega
            storePresent := fun _ => ⟨s.history.length, by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [storeOcc]⟩
            prodArrCount := by change countArr (s.history ++ [storeOcc]) prod = _; rw [hca]; simpa using inv.prodArrCount
            consArrCount := by change countArr (s.history ++ [storeOcc]) cons = _; rw [hca]; exact inv.consArrCount
            loadAbsent := fun hcs => by
              change loadOcc ∉ s.history ++ [storeOcc]
              simp [loadOcc, storeOcc, Ne.symm prod_ne_cons]
              exact inv.loadAbsent hcs
            storeBeforeArr := fun h => by omega
            storeUnique := unique_append_absent (inv.storeAbsent (by omega))
            loadUnique := unique_append_ne inv.loadUnique (by simp [loadOcc, prod_ne_cons])
            prodArrUnique := unique_append_ne inv.prodArrUnique (by simp [prodArrOcc, emStore, arrBump])
            consWaitUnique := unique_append_ne inv.consWaitUnique (by simp [consWaitOcc, prod_ne_cons])
            prodArrAbsent := fun _ => by
              change prodArrOcc ∉ s.history ++ [storeOcc]
              simp [prodArrOcc, storeOcc, emStore, arrBump]
              exact inv.prodArrAbsent (by omega)
            consWaitAbsent := fun hcs => by
              change consWaitOcc ∉ s.history ++ [storeOcc]
              simp [consWaitOcc, storeOcc, Ne.symm prod_ne_cons]
              exact inv.consWaitAbsent hcs
            waitOrdered := fun hcs => by have := (inv.waitOrdered hcs).1; omega
            loadAfterWait := fun hcs => by
              obtain ⟨i, j, hlt, hi, hj⟩ := inv.loadAfterWait hcs
              exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
            rosterOk := by
              change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [storeOcc]).filterMap Occurrence.event?)
              simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                storeOcc, Occurrence.event?, emStore]
              exact rosterDiscipline_append_nonbarrier inv.rosterOk
                (fun _ hb => by simp [Event.bump?] at hb)
                (fun _ _ _ _ hw => by cases hw) }⟩
      | 3 =>
        simp [prodCursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pending, v, hf, rfl⟩ := fireGroup_singleton_inv events
        have heq_arr : emProdArrive r pw = ⟨prod, arrBump, .noValue⟩ := emProdArrive_eq r pw
        rw [heq_arr] at hf ⊢
        cases hf
        have hshape' : ∀ x ∈ s.history ++ [prodArrOcc], HandoffShape x := by
          intro x hx; simp at hx
          rcases hx with hx | rfl
          · exact inv.shape x hx
          · simp [HandoffShape]
        have hcaP : countArr (s.history ++ [prodArrOcc]) prod = 1 := by
          rw [countArr_append]
          have h0 : countArr s.history prod = 0 := by simpa using inv.prodArrCount
          simp [prodArrOcc, arrBump, Occurrence.event?, Event.bump?, h0]
        have hcaC : countArr (s.history ++ [prodArrOcc]) cons = countArr s.history cons := by
          rw [countArr_append]
          simp [prodArrOcc, arrBump, Occurrence.event?, Event.bump?, prod_ne_cons]
        have hzeroTr : Trace.arrivals s.trace prod bar1 = 0 := by
          rw [Machine.trace, countArr_eq_trace_arrivals s.history prod inv.shape]
          simpa using inv.prodArrCount
        have hstore := inv.storePresent (by omega)
        exact ⟨if pw then 4 else 6, cs,
          { pendingEmpty := inv.pendingEmpty
            otherNone := fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc]
            psLe := by cases pw <;> decide
            csLe := inv.csLe
            pwIfWait := by cases pw <;> simp
            prodPC := by cases pw <;> simp [prodCursor]
            consPC := by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC]
            shape := hshape'
            storeAbsent := by cases pw <;> (intro h; simp at h)
            storePresent := fun _ => by
              obtain ⟨i, hi⟩ := hstore; exact ⟨i, getElem?_append_left_some hi⟩
            prodArrCount := by
              change countArr (s.history ++ [prodArrOcc]) prod = _
              rw [hcaP]; cases pw <;> simp
            consArrCount := by
              change countArr (s.history ++ [prodArrOcc]) cons = _
              rw [hcaC]; exact inv.consArrCount
            loadAbsent := fun hcs => by
              change loadOcc ∉ s.history ++ [prodArrOcc]
              simp [loadOcc, prodArrOcc, Ne.symm prod_ne_cons]
              exact inv.loadAbsent hcs
            storeBeforeArr := fun _ => by
              obtain ⟨i, hi⟩ := hstore
              have ilt := getElem?_lt_length hi
              exact ⟨i, s.history.length, ilt, getElem?_append_left_some hi,
                by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [prodArrOcc]⟩
            storeUnique := unique_append_ne inv.storeUnique (by simp [storeOcc, emStore, arrBump])
            loadUnique := unique_append_ne inv.loadUnique (by simp [loadOcc, prod_ne_cons])
            prodArrUnique := unique_append_absent (inv.prodArrAbsent (by omega))
            consWaitUnique := unique_append_ne inv.consWaitUnique (by simp [consWaitOcc, prod_ne_cons])
            prodArrAbsent := by cases pw <;> (intro h; simp at h)
            consWaitAbsent := fun hcs => by
              change consWaitOcc ∉ s.history ++ [prodArrOcc]
              simp [consWaitOcc, prodArrOcc, Ne.symm prod_ne_cons]
              exact inv.consWaitAbsent hcs
            waitOrdered := fun hcs => by have := (inv.waitOrdered hcs).1; omega
            loadAfterWait := fun hcs => by
              obtain ⟨i, j, hlt, hi, hj⟩ := inv.loadAfterWait hcs
              exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
            rosterOk := by
              change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [prodArrOcc]).filterMap Occurrence.event?)
              simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                prodArrOcc, Occurrence.event?]
              exact rosterDiscipline_append_arrive inv.rosterOk (by simp) hzeroTr }⟩
      | 5 =>
        simp [prodCursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pending, v, hf, rfl⟩ := fireGroup_singleton_inv events
        have heq_w : emProdWait r = ⟨prod, waitEv, .noValue⟩ := emProdWait_eq r
        rw [heq_w] at hf ⊢
        cases hf
        have hshape' : ∀ x ∈ s.history ++ [prodWaitOcc], HandoffShape x := by
          intro x hx; simp at hx
          rcases hx with hx | rfl
          · exact inv.shape x hx
          · simp [HandoffShape]
        have hca : ∀ who, countArr (s.history ++ [prodWaitOcc]) who = countArr s.history who := by
          intro who; rw [countArr_append]
          simp [prodWaitOcc, waitEv, Occurrence.event?, Event.bump?]
        have honeTr : Trace.arrivals s.trace prod bar1 = 1 := by
          rw [Machine.trace, countArr_eq_trace_arrivals s.history prod inv.shape]
          simpa using inv.prodArrCount
        exact ⟨6, cs,
          { pendingEmpty := inv.pendingEmpty
            otherNone := fun b hp hc => by simp [Function.update_of_ne hp, inv.otherNone b hp hc]
            psLe := by decide, csLe := inv.csLe
            pwIfWait := fun h => by omega
            prodPC := by simp [prodCursor]
            consPC := by simp [Function.update_of_ne (Ne.symm prod_ne_cons), inv.consPC]
            shape := hshape'
            storeAbsent := fun h => by omega
            storePresent := fun _ => by
              obtain ⟨i, hi⟩ := inv.storePresent (by omega)
              exact ⟨i, getElem?_append_left_some hi⟩
            prodArrCount := by change countArr (s.history ++ [prodWaitOcc]) prod = _; rw [hca]; simpa using inv.prodArrCount
            consArrCount := by change countArr (s.history ++ [prodWaitOcc]) cons = _; rw [hca]; exact inv.consArrCount
            loadAbsent := fun hcs => by
              change loadOcc ∉ s.history ++ [prodWaitOcc]
              simp [loadOcc, prodWaitOcc, Ne.symm prod_ne_cons]
              exact inv.loadAbsent hcs
            storeBeforeArr := fun _ => by
              obtain ⟨i, j, hlt, hi, hj⟩ := inv.storeBeforeArr (by omega)
              exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
            storeUnique := unique_append_ne inv.storeUnique (by simp [storeOcc, emStore, waitEv])
            loadUnique := unique_append_ne inv.loadUnique (by simp [loadOcc, prod_ne_cons])
            prodArrUnique := unique_append_ne inv.prodArrUnique (by simp [prodArrOcc, arrBump, waitEv])
            consWaitUnique := unique_append_ne inv.consWaitUnique (by simp [consWaitOcc, prod_ne_cons])
            prodArrAbsent := fun h => by omega
            consWaitAbsent := fun hcs => by
              change consWaitOcc ∉ s.history ++ [prodWaitOcc]
              simp [consWaitOcc, prodWaitOcc, Ne.symm prod_ne_cons]
              exact inv.consWaitAbsent hcs
            waitOrdered := fun hcs => by
              obtain ⟨_, i, j, hlt, hi, hj, h1, h2, h3⟩ := inv.waitOrdered hcs
              have jlt := getElem?_lt_length hj
              exact ⟨by omega, i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj,
                by rwa [List.take_append_of_le_length (by omega)],
                by rwa [List.take_append_of_le_length (by omega)],
                by rwa [List.take_append_of_le_length (by omega)]⟩
            loadAfterWait := fun hcs => by
              obtain ⟨i, j, hlt, hi, hj⟩ := inv.loadAfterWait hcs
              exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
            rosterOk := by
              change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [prodWaitOcc]).filterMap Occurrence.event?)
              simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                prodWaitOcc, Occurrence.event?]
              exact rosterDiscipline_append_wait inv.rosterOk (by simp) honeTr }⟩
    · have hpc := inv.consPC; rw [atPC] at hpc
      match cs with
      | 0 | 2 | 4 | 6 | 7 | _ + 8 => simp [consCursor] at hpc
      | 1 =>
        simp [consCursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pending, v, hf, rfl⟩ := fireGroup_singleton_inv events
        have heq_ca : emConsArrive r = ⟨cons, arrBump, .noValue⟩ := emConsArrive_eq r
        rw [heq_ca] at hf ⊢
        cases hf
        have hshape' : ∀ x ∈ s.history ++ [consArrOcc], HandoffShape x := by
          intro x hx; simp at hx
          rcases hx with hx | rfl
          · exact inv.shape x hx
          · simp [HandoffShape]
        have hcaP : countArr (s.history ++ [consArrOcc]) prod = countArr s.history prod := by
          rw [countArr_append]
          simp [consArrOcc, arrBump, Occurrence.event?, Event.bump?, Ne.symm prod_ne_cons]
        have hcaC : countArr (s.history ++ [consArrOcc]) cons = 1 := by
          rw [countArr_append]
          have h0 : countArr s.history cons = 0 := by simpa using inv.consArrCount
          simp [consArrOcc, arrBump, Occurrence.event?, Event.bump?, h0]
        have hzeroTr : Trace.arrivals s.trace cons bar1 = 0 := by
          rw [Machine.trace, countArr_eq_trace_arrivals s.history cons inv.shape]
          simpa using inv.consArrCount
        exact ⟨ps, 2,
          { pendingEmpty := inv.pendingEmpty
            otherNone := fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc]
            psLe := inv.psLe, csLe := by decide
            pwIfWait := inv.pwIfWait
            prodPC := by simp [Function.update_of_ne prod_ne_cons, inv.prodPC]
            consPC := by simp [consCursor]
            shape := hshape'
            storeAbsent := fun hps => by
              change storeOcc ∉ s.history ++ [consArrOcc]
              simp [storeOcc, consArrOcc, prod_ne_cons]
              exact inv.storeAbsent hps
            storePresent := fun hps => by
              obtain ⟨i, hi⟩ := inv.storePresent hps; exact ⟨i, getElem?_append_left_some hi⟩
            prodArrCount := by change countArr (s.history ++ [consArrOcc]) prod = _; rw [hcaP]; exact inv.prodArrCount
            consArrCount := by change countArr (s.history ++ [consArrOcc]) cons = _; rw [hcaC]; simp
            loadAbsent := fun _ => by
              change loadOcc ∉ s.history ++ [consArrOcc]
              simp [loadOcc, consArrOcc, emLoad, arrBump]
              exact inv.loadAbsent (by omega)
            storeBeforeArr := fun hps => by
              obtain ⟨i, j, hlt, hi, hj⟩ := inv.storeBeforeArr hps
              exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
            storeUnique := unique_append_ne inv.storeUnique (by simp [storeOcc, Ne.symm prod_ne_cons])
            loadUnique := unique_append_ne inv.loadUnique (by simp [loadOcc, emLoad, arrBump])
            prodArrUnique := unique_append_ne inv.prodArrUnique (by simp [prodArrOcc, Ne.symm prod_ne_cons])
            consWaitUnique := unique_append_ne inv.consWaitUnique (by simp [consWaitOcc, arrBump, waitEv])
            prodArrAbsent := fun hps => by
              change prodArrOcc ∉ s.history ++ [consArrOcc]
              simp [prodArrOcc, consArrOcc, prod_ne_cons]
              exact inv.prodArrAbsent hps
            consWaitAbsent := fun _ => by
              change consWaitOcc ∉ s.history ++ [consArrOcc]
              simp [consWaitOcc, consArrOcc, arrBump, waitEv]
              exact inv.consWaitAbsent (by omega)
            waitOrdered := fun h => by omega
            loadAfterWait := fun h => by omega
            rosterOk := by
              change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [consArrOcc]).filterMap Occurrence.event?)
              simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                consArrOcc, Occurrence.event?]
              exact rosterDiscipline_append_arrive inv.rosterOk (by simp) hzeroTr }⟩
      | 3 =>
        simp [consCursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pending, v, hf, rfl⟩ := fireGroup_singleton_inv events
        have heq_cw : emConsWait r = ⟨cons, waitEv, .noValue⟩ := emConsWait_eq r
        rw [heq_cw] at hf ⊢
        cases hf with
        | wait _ _ _ _ _ old read enabled =>
          have hread : some (Counter.value (handoffLaunch r pw w).initialCount
              (s.history.filterMap Occurrence.event?) bar1) = some old := read
          injection hread with hval
          rw [bar1_value_eq s.history inv.shape] at hval
          subst hval
          simp only [Cmp.holds] at enabled
          have hc1 : countArr s.history cons = 1 := by simpa using inv.consArrCount
          have hp1 : countArr s.history prod = 1 := by
            have := inv.prodArrCount
            split at this <;> omega
          have hps4 : 4 ≤ ps := by
            have := inv.prodArrCount
            split at this <;> omega
          obtain ⟨i_pa, hi_pa, hti_pa⟩ :=
            find_in_history_of_countArr_eq_one inv.shape hp1 (Or.inl rfl)
          simp only [↓reduceIte] at hi_pa
          have ilt := getElem?_lt_length hi_pa
          have hshape' : ∀ x ∈ s.history ++ [consWaitOcc], HandoffShape x := by
            intro x hx; simp at hx
            rcases hx with hx | rfl
            · exact inv.shape x hx
            · simp [HandoffShape]
          have hca : ∀ who, countArr (s.history ++ [consWaitOcc]) who = countArr s.history who := by
            intro who; rw [countArr_append]
            simp [consWaitOcc, waitEv, Occurrence.event?, Event.bump?]
          have honeTr : Trace.arrivals s.trace cons bar1 = 1 := by
            rw [Machine.trace, countArr_eq_trace_arrivals s.history cons inv.shape, hc1]
          exact ⟨ps, 4,
            { pendingEmpty := inv.pendingEmpty
              otherNone := fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc]
              psLe := inv.psLe, csLe := by decide
              pwIfWait := inv.pwIfWait
              prodPC := by simp [Function.update_of_ne prod_ne_cons, inv.prodPC]
              consPC := by simp [consCursor]
              shape := hshape'
              storeAbsent := fun hps => by omega
              storePresent := fun hps => by
                obtain ⟨i, hi⟩ := inv.storePresent hps; exact ⟨i, getElem?_append_left_some hi⟩
              prodArrCount := by change countArr (s.history ++ [consWaitOcc]) prod = _; rw [hca]; exact inv.prodArrCount
              consArrCount := by change countArr (s.history ++ [consWaitOcc]) cons = _; rw [hca]; simpa using inv.consArrCount
              loadAbsent := fun _ => by
                change loadOcc ∉ s.history ++ [consWaitOcc]
                simp [loadOcc, consWaitOcc, emLoad, waitEv]
                exact inv.loadAbsent (by omega)
              storeBeforeArr := fun hps => by
                obtain ⟨i, j, hlt, hi, hj⟩ := inv.storeBeforeArr hps
                exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
              storeUnique := unique_append_ne inv.storeUnique (by simp [storeOcc, Ne.symm prod_ne_cons])
              loadUnique := unique_append_ne inv.loadUnique (by simp [loadOcc, emLoad, waitEv])
              prodArrUnique := unique_append_ne inv.prodArrUnique (by simp [prodArrOcc, Ne.symm prod_ne_cons])
              consWaitUnique := unique_append_absent (inv.consWaitAbsent (by omega))
              prodArrAbsent := fun hps => by omega
              consWaitAbsent := fun h => by omega
              waitOrdered := fun _ =>
                ⟨hps4, i_pa, s.history.length, ilt, getElem?_append_left_some hi_pa,
                  by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [consWaitOcc],
                  by rwa [List.take_append_of_le_length (by omega)],
                  by rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]; omega,
                  by rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]; omega⟩
              loadAfterWait := fun h => by omega
              rosterOk := by
                change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [consWaitOcc]).filterMap Occurrence.event?)
                simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  consWaitOcc, Occurrence.event?]
                exact rosterDiscipline_append_wait inv.rosterOk (by simp) honeTr }⟩
      | 5 =>
        simp [consCursor] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc
        obtain ⟨mem, pending, v, hf, rfl⟩ := fireGroup_singleton_inv events
        cases hf
        have hshape' : ∀ x ∈ s.history ++ [loadOcc], HandoffShape x := by
          intro x hx; simp at hx
          rcases hx with hx | rfl
          · exact inv.shape x hx
          · simp [HandoffShape]
        have hca : ∀ who, countArr (s.history ++ [loadOcc]) who = countArr s.history who := by
          intro who; rw [countArr_append]
          simp [loadOcc, emLoad, Occurrence.event?, Event.bump?]
        obtain ⟨hp4, i_pa, j_cw, hlt_w, hi_pa, hj_cw, h1, h2, h3⟩ := inv.waitOrdered (by omega)
        have jlt := getElem?_lt_length hj_cw
        exact ⟨ps, 6,
          { pendingEmpty := inv.pendingEmpty
            otherNone := fun b hp hc => by simp [Function.update_of_ne hc, inv.otherNone b hp hc]
            psLe := inv.psLe, csLe := by decide
            pwIfWait := inv.pwIfWait
            prodPC := by simp [Function.update_of_ne prod_ne_cons, inv.prodPC]
            consPC := by simp [consCursor]
            shape := hshape'
            storeAbsent := fun hps => by omega
            storePresent := fun hps => by
              obtain ⟨i, hi⟩ := inv.storePresent hps; exact ⟨i, getElem?_append_left_some hi⟩
            prodArrCount := by change countArr (s.history ++ [loadOcc]) prod = _; rw [hca]; exact inv.prodArrCount
            consArrCount := by change countArr (s.history ++ [loadOcc]) cons = _; rw [hca]; simpa using inv.consArrCount
            loadAbsent := fun h => by omega
            storeBeforeArr := fun hps => by
              obtain ⟨i, j, hlt, hi, hj⟩ := inv.storeBeforeArr hps
              exact ⟨i, j, hlt, getElem?_append_left_some hi, getElem?_append_left_some hj⟩
            storeUnique := unique_append_ne inv.storeUnique (by simp [storeOcc, Ne.symm prod_ne_cons])
            loadUnique := unique_append_absent (inv.loadAbsent (by omega))
            prodArrUnique := unique_append_ne inv.prodArrUnique (by simp [prodArrOcc, Ne.symm prod_ne_cons])
            consWaitUnique := unique_append_ne inv.consWaitUnique (by simp [consWaitOcc, emLoad, waitEv])
            prodArrAbsent := fun hps => by omega
            consWaitAbsent := fun h => by omega
            waitOrdered := fun _ =>
              ⟨hp4, i_pa, j_cw, hlt_w, getElem?_append_left_some hi_pa, getElem?_append_left_some hj_cw,
                by rwa [List.take_append_of_le_length (by omega)],
                by rwa [List.take_append_of_le_length (by omega)],
                by rwa [List.take_append_of_le_length (by omega)]⟩
            loadAfterWait := fun _ => ⟨j_cw, s.history.length, jlt, getElem?_append_left_some hj_cw,
              by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [loadOcc]⟩
            rosterOk := by
              change RosterDiscipline (handoffLaunch r pw w) ((s.history ++ [loadOcc]).filterMap Occurrence.event?)
              simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                loadOcc, Occurrence.event?, emLoad]
              exact rosterDiscipline_append_nonbarrier inv.rosterOk
                (fun _ hb => by simp [Event.bump?] at hb)
                (fun _ _ _ _ hw => by cases hw) }⟩

private theorem inv_run {r : NamedBarrierReading} {pw : Bool} {w : CellWrites} {σ : DistState}
    {sched : Schedule} {f : Config HandoffPC}
    (run : Run (handoffLaunch r pw w) ((handoffLaunch r pw w).initial σ) sched f) :
    HandoffInv r pw w f := by
  have go : ∀ {s u cs}, Run (handoffLaunch r pw w) s cs u →
      HandoffInv r pw w s → HandoffInv r pw w u := by
    intro s u cs r'
    induction r' with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv_step inv first)
  exact go run (inv_initial r pw w σ)

private theorem shape_owner_eq_prog {x : Occurrence} (hs : HandoffShape x) {a : Agent}
    (hp : x.program? = some a) : x.owner = a := by
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp [storeOcc, prodArrOcc, prodWaitOcc, consArrOcc, consWaitOcc, loadOcc,
    emStore, emLoad, Occurrence.program?, Occurrence.owner] at hp ⊢
  all_goals subst hp; rfl

private theorem handoff_sound (r : NamedBarrierReading) (pw : Bool) (w : CellWrites) :
    SoundLaunch (handoffLaunch r pw w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => emptySegment_sound a
  pidLength := by
    intro a c started hc
    by_cases hp : a = prod
    · subst hp; cases hc; rfl
    · by_cases hco : a = cons
      · subst hco; cases hc; rfl
      · simp [handoffLaunch, hp, hco] at started
  groups := by
    intro a pc s h t k e
    by_cases hp : a = prod
    · subst hp
      simp only [handoffLaunch, ↓reduceIte] at e
      cases pc <;> simp [prodNext] at e
      · obtain ⟨rfl, rfl, _⟩ := e
        exact ⟨Or.inl rfl, by simpa [emStore] using agent_within_self prod⟩
      · obtain ⟨rfl, rfl, _⟩ := e
        exact ⟨Or.inl rfl, by simpa [emProdArrive] using agent_within_self prod⟩
      · obtain ⟨rfl, rfl, _⟩ := e
        exact ⟨Or.inl rfl, by simpa [emProdWait] using agent_within_self prod⟩
    · by_cases hco : a = cons
      · subst hco
        simp only [handoffLaunch, Ne.symm prod_ne_cons, ↓reduceIte] at e
        cases pc <;> simp [consNext] at e
        · obtain ⟨rfl, rfl, _⟩ := e
          exact ⟨Or.inl rfl, by simpa [emConsArrive] using agent_within_self cons⟩
        · obtain ⟨rfl, rfl, _⟩ := e
          exact ⟨Or.inl rfl, by simpa [emConsWait] using agent_within_self cons⟩
        · obtain ⟨rfl, rfl, _⟩ := e
          exact ⟨Or.inl rfl, by simpa [emLoad] using agent_within_self cons⟩
      · simp [handoffLaunch, hp, hco] at e
  nestedPath := fun σ sched f run x hx y hy a px py => by
    obtain ⟨_, _, inv⟩ := inv_run run
    rw [shape_owner_eq_prog (inv.shape x hx) px, shape_owner_eq_prog (inv.shape y hy) py]
    exact Or.inl (agent_within_self a)
  uniqueThreadPath := fun σ sched f run x hx y hy c g t ox oy a b px py => by
    obtain ⟨_, _, inv⟩ := inv_run run
    have hx' := shape_owner_eq_prog (inv.shape x hx) px
    have hy' := shape_owner_eq_prog (inv.shape y hy) py
    rw [ox] at hx'; rw [oy] at hy'; exact hx'.symm.trans hy'
  rosters := fun σ sched f run => by
    obtain ⟨_, _, inv⟩ := inv_run run
    exact inv.rosterOk

private theorem shape_access_cases {x : Occurrence} (hs : HandoffShape x) {p : Addr}
    {k : AccessKind} {m : Mode} (ha : x.access p k m) :
    (x = storeOcc ∧ p = sharedCell ∧ k = .store ∧ m = .plain) ∨
    (x = loadOcc ∧ p = sharedCell ∧ k = .load ∧ m = .plain) := by
  rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · cases k <;> cases m <;> simp [Occurrence.access] at ha
  · cases k <;> cases m <;> simp [Occurrence.access] at ha
  · simp [storeOcc, emStore, Occurrence.access, Event.accesses] at ha
    rcases ha with ⟨rfl, rfl, rfl⟩
    exact Or.inl ⟨rfl, rfl, rfl, rfl⟩
  · simp [prodArrOcc, arrBump, bar1, Occurrence.access, Event.accesses, Bump.accesses] at ha
  · simp [prodWaitOcc, waitEv, bar1, Occurrence.access, Event.accesses] at ha
  · simp [consArrOcc, arrBump, bar1, Occurrence.access, Event.accesses, Bump.accesses] at ha
  · simp [consWaitOcc, waitEv, bar1, Occurrence.access, Event.accesses] at ha
  · simp [loadOcc, emLoad, Occurrence.access, Event.accesses] at ha
    rcases ha with ⟨rfl, rfl, rfl⟩
    exact Or.inr ⟨rfl, rfl, rfl, rfl⟩

private theorem handoff_drf (r : NamedBarrierReading) (pw : Bool) (w : CellWrites) (σ : DistState) :
    DRF (handoffLaunch r pw w) σ := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, ax, ay, hwr, _, nhb⟩
  obtain ⟨ps, cs, inv⟩ := inv_run run
  have hcx := shape_access_cases (inv.shape x (List.mem_of_getElem? hx)) ax
  have hcy := shape_access_cases (inv.shape y (List.mem_of_getElem? hy)) ay
  rcases hcx with ⟨rfl, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl, rfl⟩ <;>
    rcases hcy with ⟨rfl, _, rfl, rfl⟩ | ⟨rfl, _, rfl, rfl⟩
  · exact Nat.ne_of_lt hij (inv.storeUnique i j hx hy)
  · have hcs6 : 6 ≤ cs := by
      by_contra hlt
      exact inv.loadAbsent (by omega) (List.mem_of_getElem? hy)
    obtain ⟨j_cw, j_l, hcw_l, hj_cw, hj_l⟩ := inv.loadAfterWait hcs6
    obtain ⟨hp4, i_pa, j_cw', hpa_cw, hi_pa, hj_cw', hcnt_i, hcnt_p, hcnt_c⟩ := inv.waitOrdered (by omega)
    obtain ⟨i_s, i_pa', hs_pa, hi_s, hi_pa'⟩ := inv.storeBeforeArr hp4
    have h1 : i = i_s := inv.storeUnique i i_s hx hi_s
    have h2 : i_pa' = i_pa := inv.prodArrUnique i_pa' i_pa hi_pa' hi_pa
    have h3 : j_cw' = j_cw := inv.consWaitUnique j_cw' j_cw hj_cw' hj_cw
    have h4 : j = j_l := inv.loadUnique j j_l hy hj_l
    subst h1 h2 h3 h4
    have hb1 : HB (handoffLaunch r pw w) f.history sharedCell i i_pa' :=
      .single ⟨storeOcc, prodArrOcc, hi_s, hi_pa', hs_pa, Or.inl ⟨prod, rfl, rfl⟩⟩
    have hb2 : HB (handoffLaunch r pw w) f.history sharedCell i_pa' j_cw' := by
      refine .single ⟨prodArrOcc, consWaitOcc, hi_pa', hj_cw', hpa_cw, Or.inr (Or.inl ?_)⟩
      refine ⟨bar1, prod, cons, .atomic .cta .release, .atomic .cta .acquire, [prod, cons], 1,
        trivial, by simp [handoffLaunch, bar1], by simp [prod_ne_cons], by simp, by simp,
        by simp [Launch.initialCount, handoffLaunch, bar1], by decide, hpa_cw,
        by simp [hi_pa', prodArrOcc, Occurrence.event?, arrBump],
        by simp [hj_cw', consWaitOcc, Occurrence.event?, waitEv], ?_, ?_, ?_⟩
      · intro z hz ae hae b hb hbc
        have hz' : z ∈ f.history := List.mem_of_mem_take hz
        rcases inv.shape z hz' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · simp [Occurrence.event?] at hae
        · simp [Occurrence.event?] at hae
        · simp [storeOcc, emStore, Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb
        · simp [prodArrOcc, arrBump, Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb; subst hb; exact ⟨by simp, rfl⟩
        · simp [prodWaitOcc, waitEv, Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb
        · simp [consArrOcc, arrBump, Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb; subst hb; exact ⟨by simp, rfl⟩
        · simp [consWaitOcc, waitEv, Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb
        · simp [loadOcc, emLoad, Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb
      · refine ⟨hcnt_i, fun who hwho => ?_⟩
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
        rcases hwho with rfl | rfl
        · exact hcnt_p
        · exact hcnt_c
      · simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, prod, cons, Agent.cta?]
    have hb3 : HB (handoffLaunch r pw w) f.history sharedCell j_cw' j :=
      .single ⟨consWaitOcc, loadOcc, hj_cw', hj_l, hcw_l, Or.inl ⟨cons, rfl, rfl⟩⟩
    exact nhb (Relation.TransGen.trans (Relation.TransGen.trans hb1 hb2) hb3)
  · have hcs6 : 6 ≤ cs := by
      by_contra hlt
      exact inv.loadAbsent (by omega) (List.mem_of_getElem? hx)
    obtain ⟨j_cw, j_l, hcw_l, hj_cw, hj_l⟩ := inv.loadAfterWait hcs6
    obtain ⟨hp4, i_pa, j_cw', hpa_cw, hi_pa, hj_cw', _, _, _⟩ := inv.waitOrdered (by omega)
    obtain ⟨i_s, i_pa', hs_pa, hi_s, hi_pa'⟩ := inv.storeBeforeArr hp4
    have h1 : j = i_s := inv.storeUnique j i_s hy hi_s
    have h2 : i_pa' = i_pa := inv.prodArrUnique i_pa' i_pa hi_pa' hi_pa
    have h3 : j_cw' = j_cw := inv.consWaitUnique j_cw' j_cw hj_cw' hj_cw
    have h4 : i = j_l := inv.loadUnique i j_l hx hj_l
    omega
  · simp [AccessKind.writes] at hwr

private theorem no_inFlight_of_shape {h : History} (hshape : ∀ x ∈ h, HandoffShape x) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpend, _⟩
  have hzero : Transfer.pending t (h.filterMap Occurrence.event?) = 0 := by
    unfold Transfer.pending
    have hnone : ∀ ae ∈ h.filterMap Occurrence.event?,
        ae.2 ≠ .initiate t ∧ ae.2 ≠ .complete t := by
      intro ae hae
      obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
      rcases hshape x hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals simp [storeOcc, prodArrOcc, prodWaitOcc, consArrOcc, consWaitOcc, loadOcc,
        emStore, emLoad, arrBump, waitEv, Occurrence.event?] at hxe
      all_goals subst hxe; simp
    have h1 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      rw [List.countP_eq_zero]
      intro ae hae; simp [(hnone ae hae).1]
    have h2 : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete t)) = 0 := by
      rw [List.countP_eq_zero]
      intro ae hae; simp [(hnone ae hae).2]
    omega
  omega

private theorem emStore_accessible (symm : VeriTile.Triton.RegionName → Bool) :
    emStore.event.AccessibleBy symm prod := by
  intro k p m hm
  simp [emStore, Event.accesses] at hm
  rcases hm with ⟨rfl, rfl, rfl⟩
  exact ⟨rfl, trivial⟩

private theorem emLoad_accessible (symm : VeriTile.Triton.RegionName → Bool) :
    emLoad.event.AccessibleBy symm cons := by
  intro k p m hm
  simp [emLoad, Event.accesses] at hm
  rcases hm with ⟨rfl, rfl, rfl⟩
  exact ⟨rfl, trivial⟩

private theorem no_pendingFence_of_empty {s : Machine} (he : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [he] at ho <;> simp at ho

private theorem handoff_no_fault (r : NamedBarrierReading) (pw : Bool) (w : CellWrites) (σ : DistState)
    {sched : Schedule} {f : Config HandoffPC}
    (run : Run (handoffLaunch r pw w) ((handoffLaunch r pw w).initial σ) sched f) :
    ¬ Fault (handoffLaunch r pw w) f := by
  obtain ⟨ps, cs, inv⟩ := inv_run run
  rintro (⟨a, cursor, atPC, stuck, fault⟩ | ⟨o, ho, _⟩)
  · have ha : a = prod ∨ a = cons := by
      by_contra hn; push Not at hn; rw [inv.otherNone a hn.1 hn.2] at atPC; cases atPC
    cases cursor with
    | ready pc =>
      exact stuck ⟨_, step.segment atPC rfl rfl (by simp [handoffLaunch, emptySegment]) rfl⟩
    | waiting h t k =>
      rcases ha with rfl | rfl
      · have hpc := inv.prodPC; rw [atPC] at hpc
        match ps with
        | 0 | 2 | 4 | 6 | 7 | _ + 8 => simp [prodCursor] at hpc
        | 1 =>
          simp [prodCursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          exact stuck ⟨_, step.fire atPC (by simpa [emStore] using agent_within_self prod)
            (FireGroup.cons
              (emStore_accessible _)
              (fun _ p _ _ => no_inFlight_of_shape inv.shape p)
              (no_pendingFence_of_empty inv.pendingEmpty _)
              (Fire.store prod sharedCell .plain payload)
              (.nil _))⟩
        | 3 =>
          simp [prodCursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          have heq := emProdArrive_eq r pw
          rw [heq] at atPC
          exact stuck ⟨_, step.fire atPC (by simp [agent_within_self])
            (FireGroup.cons
              (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses])
              (fun _ _ _ hmem => by simp [Event.accesses, Bump.accesses] at hmem)
              (no_pendingFence_of_empty inv.pendingEmpty _)
              (Fire.bump prod ⟨bar1, .add, 1, .atomic .cta .release⟩
                (Counter.value (handoffLaunch r pw w).initialCount f.trace bar1)
                (fun _ => rfl))
              (.nil _))⟩
        | 5 =>
          simp [prodCursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          have heq := emProdWait_eq r
          rw [heq] at atPC
          by_cases hge : 2 ≤ Counter.value (handoffLaunch r pw w).initialCount f.trace bar1
          · exact stuck ⟨_, step.fire atPC (by simp [agent_within_self])
              (FireGroup.cons
                (by simp [Event.AccessibleBy, Event.accesses])
                (fun _ _ _ hmem => by simp [Event.accesses] at hmem)
                (no_pendingFence_of_empty inv.pendingEmpty _)
                (Fire.wait prod bar1 .ge 2 (.atomic .cta .acquire) _ rfl
                  (by simp [Cmp.holds, hge]))
                (.nil _))⟩
          · apply fault
            refine ⟨by simpa [emProdWait] using agent_within_self prod,
              [], emProdWait r, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
            · intro _ _ _ hmem; rw [heq] at hmem; simp [Event.accesses] at hmem
            · intro _ _ _ hmem; rw [heq] at hmem; simp [Event.accesses] at hmem
            · exact Or.inr ⟨bar1, .ge, 2, .atomic .cta .acquire,
                Counter.value (handoffLaunch r pw w).initialCount f.trace bar1,
                rfl, congrArg Emission.event heq, rfl, by simp [Cmp.holds, hge]⟩
      · have hpc := inv.consPC; rw [atPC] at hpc
        match cs with
        | 0 | 2 | 4 | 6 | 7 | _ + 8 => simp [consCursor] at hpc
        | 1 =>
          simp [consCursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          have heq := emConsArrive_eq r
          rw [heq] at atPC
          exact stuck ⟨_, step.fire atPC (by simp [agent_within_self])
            (FireGroup.cons
              (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses])
              (fun _ _ _ hmem => by simp [Event.accesses, Bump.accesses] at hmem)
              (no_pendingFence_of_empty inv.pendingEmpty _)
              (Fire.bump cons ⟨bar1, .add, 1, .atomic .cta .release⟩
                (Counter.value (handoffLaunch r pw w).initialCount f.trace bar1)
                (fun _ => rfl))
              (.nil _))⟩
        | 3 =>
          simp [consCursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          have heq := emConsWait_eq r
          rw [heq] at atPC
          by_cases hge : 2 ≤ Counter.value (handoffLaunch r pw w).initialCount f.trace bar1
          · exact stuck ⟨_, step.fire atPC (by simp [agent_within_self])
              (FireGroup.cons
                (by simp [Event.AccessibleBy, Event.accesses])
                (fun _ _ _ hmem => by simp [Event.accesses] at hmem)
                (no_pendingFence_of_empty inv.pendingEmpty _)
                (Fire.wait cons bar1 .ge 2 (.atomic .cta .acquire) _ rfl
                  (by simp [Cmp.holds, hge]))
                (.nil _))⟩
          · apply fault
            refine ⟨by simpa [emConsWait] using agent_within_self cons,
              [], emConsWait r, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
            · intro _ _ _ hmem; rw [heq] at hmem; simp [Event.accesses] at hmem
            · intro _ _ _ hmem; rw [heq] at hmem; simp [Event.accesses] at hmem
            · exact Or.inr ⟨bar1, .ge, 2, .atomic .cta .acquire,
                Counter.value (handoffLaunch r pw w).initialCount f.trace bar1,
                rfl, congrArg Emission.event heq, rfl, by simp [Cmp.holds, hge]⟩
        | 5 =>
          simp [consCursor] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          exact stuck ⟨_, step.fire atPC (by simpa [emLoad] using agent_within_self cons)
            (FireGroup.cons
              (emLoad_accessible _)
              (fun _ p _ _ => no_inFlight_of_shape inv.shape p)
              (no_pendingFence_of_empty inv.pendingEmpty _)
              (Fire.load cons sharedCell .plain)
              (.nil _))⟩
  · rw [inv.pendingEmpty] at ho; simp at ho

/-- Positive S2 execution witness A: split barrier (`T.named_barrier_arrive(1, 2)` on producer,
`T.sync_threads(1, 2)` on consumer) establishes `Safe` shared-memory handoff. -/
theorem splitHandoff_safe (r : NamedBarrierReading) (w : CellWrites) (σ : DistState) :
    Safe (handoffLaunch r Bool.false w) σ :=
  ⟨handoff_sound r Bool.false w, handoff_drf r Bool.false w σ,
   fun _ _ run => handoff_no_fault r Bool.false w σ run⟩

/-- Positive S2 execution witness B: symmetric barrier (`T.sync_threads(1, 2)` on both threads)
establishes `Safe` shared-memory handoff. -/
theorem syncHandoff_safe (r : NamedBarrierReading) (w : CellWrites) (σ : DistState) :
    Safe (handoffLaunch r Bool.true w) σ :=
  ⟨handoff_sound r Bool.true w, handoff_drf r Bool.true w σ,
   fun _ _ run => handoff_no_fault r Bool.true w σ run⟩

private def afterSeg {P : Type} (l : Launch P) (s : Config P) (a : Agent) (pc : P) : Config P :=
  { s with
    history := s.history ++ [.segment a ∅ ∅]
    pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) }

private def afterFire {P : Type} (s : Config P) (a : Agent) (e : Emission)
    (mem : DistState) (nextPC : P) : Config P :=
  { mem := mem
    history := s.history ++ [.issued a e]
    pending := []
    pc := Function.update s.pc a (some (.ready nextPC)) }

/-- Helper: take one segment step for `a` at `ready pc`. -/
private theorem step_empty_seg {P : Type} {l : Launch P} {s : Config P} {a : Agent} {pc : P}
    (atPC : s.pc a = some (.ready pc))
    (hseg : (l.program a).segment pc = emptySegment a) :
    step l s (.agent a) (afterSeg l s a pc) :=
  step.segment atPC hseg.symm rfl (by simp [emptySegment]) rfl

/-- Helper: fire a single non-waiting emission when `pending = []` and no transfers exist in history. -/
private theorem step_fire_one {P : Type} {l : Launch P} {s : Config P} {a : Agent}
    {e : Emission} {k : List (Option MemCell) → P} {mem : DistState} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting e [] k))
    (hown : e.actor = a)
    (hacc : e.event.AccessibleBy l.symm e.actor)
    (hpend : s.pending = [])
    (hnoT : ∀ k' p m, (k', p, m) ∈ e.event.accesses → ¬ InFlight s.trace p)
    (hfire : Fire l s.toMachine e mem [] v) :
    step l s (.agent a) (afterFire s a e mem (k [v])) :=
  step.fire atPC
    (by simp [hown, agent_within_self])
    (FireGroup.cons hacc hnoT (no_pendingFence_of_empty hpend e) hfire (.nil _))

/-- Positive S2 execution witness A also completes: an explicit schedule runs producer write,
`T.named_barrier_arrive(1, 2)`, consumer `T.sync_threads(1, 2)` (arrive + wait), consumer read,
and both exits, cleanly race-free. -/
theorem splitHandoff_completes (r : NamedBarrierReading) (w : CellWrites) (σ : DistState) :
    Completes (handoffLaunch r Bool.false w) σ := by
  let l := handoffLaunch r Bool.false w
  let s0 := l.initial σ
  let c1 := afterSeg l s0 prod .p0
  have hs1 : step l s0 (.agent prod) c1 :=
    step_empty_seg (by simp [s0, Launch.initial, l, handoffLaunch]) rfl
  let c2 := afterFire c1 prod emStore (w.put σ sharedCell payload) .p1
  have hs2 : step l c1 (.agent prod) c2 :=
    step_fire_one (e := emStore) (k := fun _ => HandoffPC.p1)
      (by simp [c1, afterSeg, l, handoffLaunch, prodNext, Next.cursor]) rfl
      (emStore_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by simp [c1, afterSeg, s0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at h)
      (Fire.store prod sharedCell .plain payload)
  let c3 := afterSeg l c2 prod .p1
  have hs3 : step l c2 (.agent prod) c3 :=
    step_empty_seg (by simp [c2, afterFire]) rfl
  have heq_pa := emProdArrive_eq r Bool.false
  let c4 := afterFire c3 prod (emProdArrive r Bool.false) c3.mem .pDone
  have hs4 : step l c3 (.agent prod) c4 :=
    step_fire_one (e := emProdArrive r Bool.false) (k := fun _ => HandoffPC.pDone)
      (by simp [c3, afterSeg, l, handoffLaunch, prodNext, Next.cursor]) rfl
      (by rw [heq_pa]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_pa] at hm; simp [Event.accesses, Bump.accesses] at hm)
      (by rw [heq_pa]; exact Fire.bump prod ⟨bar1, .add, 1, .atomic .cta .release⟩ 0 (fun _ => rfl))
  let c5 := afterSeg l c4 cons .c0
  have hs5 : step l c4 (.agent cons) c5 :=
    step_empty_seg (by simp [c4, afterFire, c3, afterSeg, c2, c1, s0, Launch.initial, l, handoffLaunch, Ne.symm prod_ne_cons]) rfl
  have heq_ca := emConsArrive_eq r
  let c6 := afterFire c5 cons (emConsArrive r) c5.mem .c1
  have hs6 : step l c5 (.agent cons) c6 :=
    step_fire_one (e := emConsArrive r) (k := fun _ => HandoffPC.c1)
      (by simp [c5, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [heq_ca]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_ca] at hm; simp [Event.accesses, Bump.accesses] at hm)
      (by rw [heq_ca]; exact Fire.bump cons ⟨bar1, .add, 1, .atomic .cta .release⟩ 1 (fun _ => rfl))
  let c7 := afterSeg l c6 cons .c1
  have hs7 : step l c6 (.agent cons) c7 :=
    step_empty_seg (by simp [c6, afterFire]) rfl
  have heq_cw := emConsWait_eq r
  have hcnt2 : c7.toMachine.count? l.initialCount bar1 = some 2 := by
    simp [c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial, Machine.count?,
      Machine.trace, Counter.value, Launch.initialCount, l, handoffLaunch, heq_pa, heq_ca, emStore,
      Occurrence.event?, Event.bump?, SignalOp.apply, bar1]
  let c8 := afterFire c7 cons (emConsWait r) c7.mem .c2
  have hs8 : step l c7 (.agent cons) c8 :=
    step_fire_one (e := emConsWait r) (k := fun _ => HandoffPC.c2)
      (by simp [c7, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [heq_cw]; simp [Event.AccessibleBy, Event.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_cw] at hm; simp [Event.accesses] at hm)
      (by rw [heq_cw]; exact Fire.wait cons bar1 .ge 2 (.atomic .cta .acquire) 2 hcnt2 (by simp [Cmp.holds]))
  let c9 := afterSeg l c8 cons .c2
  have hs9 : step l c8 (.agent cons) c9 :=
    step_empty_seg (by simp [c8, afterFire]) rfl
  let c10 := afterFire c9 cons emLoad c9.mem .cDone
  have hs10 : step l c9 (.agent cons) c10 :=
    step_fire_one (e := emLoad) (k := fun _ => HandoffPC.cDone)
      (by simp [c9, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (emLoad_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by
        simp [c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial,
          Machine.trace, heq_pa, heq_ca, heq_cw, emStore, Occurrence.event?,
          Transfer.pending] at h)
      (Fire.load cons sharedCell .plain)
  let c11 := afterSeg l c10 cons .cDone
  have hs11 : step l c10 (.agent cons) c11 :=
    step_empty_seg (by simp [c10, afterFire]) rfl
  let c12 := afterSeg l c11 prod .pDone
  have hs12 : step l c11 (.agent prod) c12 :=
    step_empty_seg (by simp [c11, c10, c9, c8, c7, c6, c5, c4, afterSeg, afterFire, prod_ne_cons]) rfl
  have hrun : Run l s0 _ c12 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6
      (.cons hs7 (.cons hs8 (.cons hs9 (.cons hs10 (.cons hs11 (.cons hs12 (.nil _))))))))))))
  refine ⟨_, c12, hrun, ⟨?_, fun o ho => by simp [c12, c11, c10, afterSeg, afterFire] at ho⟩,
    handoff_drf r Bool.false w σ _ _ hrun⟩
  intro a
  by_cases hp : a = prod
  · subst hp; simp [c12, afterSeg, l, handoffLaunch, prodNext, Next.cursor]
  · by_cases hc : a = cons
    · subst hc; simp [c12, c11, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]
    · simp [c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0,
        Launch.initial, l, handoffLaunch, hp, hc]

/-- Positive S2 execution witness B also completes: an explicit schedule runs producer write,
producer arrival (`T.sync_threads(1, 2)`), consumer arrival (`T.sync_threads(1, 2)`) reaching
count `2` on `Counter.phase cta 1`, both `.wait (.phase cta 1) .ge 2` fires, consumer read, and
both exits, cleanly race-free. -/
theorem syncHandoff_completes (r : NamedBarrierReading) (w : CellWrites) (σ : DistState) :
    Completes (handoffLaunch r Bool.true w) σ := by
  let l := handoffLaunch r Bool.true w
  let s0 := l.initial σ
  let c1 := afterSeg l s0 prod .p0
  have hs1 : step l s0 (.agent prod) c1 :=
    step_empty_seg (by simp [s0, Launch.initial, l, handoffLaunch]) rfl
  let c2 := afterFire c1 prod emStore (w.put σ sharedCell payload) .p1
  have hs2 : step l c1 (.agent prod) c2 :=
    step_fire_one (e := emStore) (k := fun _ => HandoffPC.p1)
      (by simp [c1, afterSeg, l, handoffLaunch, prodNext, Next.cursor]) rfl
      (emStore_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by simp [c1, afterSeg, s0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at h)
      (Fire.store prod sharedCell .plain payload)
  let c3 := afterSeg l c2 prod .p1
  have hs3 : step l c2 (.agent prod) c3 :=
    step_empty_seg (by simp [c2, afterFire]) rfl
  have heq_pa := emProdArrive_eq r Bool.true
  let c4 := afterFire c3 prod (emProdArrive r Bool.true) c3.mem .p2
  have hs4 : step l c3 (.agent prod) c4 :=
    step_fire_one (e := emProdArrive r Bool.true) (k := fun _ => HandoffPC.p2)
      (by simp [c3, afterSeg, l, handoffLaunch, prodNext, Next.cursor]) rfl
      (by rw [heq_pa]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_pa] at hm; simp [Event.accesses, Bump.accesses] at hm)
      (by rw [heq_pa]; exact Fire.bump prod ⟨bar1, .add, 1, .atomic .cta .release⟩ 0 (fun _ => rfl))
  let c5 := afterSeg l c4 cons .c0
  have hs5 : step l c4 (.agent cons) c5 :=
    step_empty_seg (by simp [c4, afterFire, c3, afterSeg, c2, c1, s0, Launch.initial, l, handoffLaunch, Ne.symm prod_ne_cons]) rfl
  have heq_ca := emConsArrive_eq r
  let c6 := afterFire c5 cons (emConsArrive r) c5.mem .c1
  have hs6 : step l c5 (.agent cons) c6 :=
    step_fire_one (e := emConsArrive r) (k := fun _ => HandoffPC.c1)
      (by simp [c5, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [heq_ca]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_ca] at hm; simp [Event.accesses, Bump.accesses] at hm)
      (by rw [heq_ca]; exact Fire.bump cons ⟨bar1, .add, 1, .atomic .cta .release⟩ 1 (fun _ => rfl))
  let c7 := afterSeg l c6 prod .p2
  have hs7 : step l c6 (.agent prod) c7 :=
    step_empty_seg (by simp [c6, c5, c4, afterSeg, afterFire, prod_ne_cons]) rfl
  have heq_pw := emProdWait_eq r
  have hcnt2_p : c7.toMachine.count? l.initialCount bar1 = some 2 := by
    simp [c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial, Machine.count?,
      Machine.trace, Counter.value, Launch.initialCount, l, handoffLaunch, heq_pa, heq_ca, emStore,
      Occurrence.event?, Event.bump?, SignalOp.apply, bar1]
  let c8 := afterFire c7 prod (emProdWait r) c7.mem .pDone
  have hs8 : step l c7 (.agent prod) c8 :=
    step_fire_one (e := emProdWait r) (k := fun _ => HandoffPC.pDone)
      (by simp [c7, afterSeg, l, handoffLaunch, prodNext, Next.cursor]) rfl
      (by rw [heq_pw]; simp [Event.AccessibleBy, Event.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_pw] at hm; simp [Event.accesses] at hm)
      (by rw [heq_pw]; exact Fire.wait prod bar1 .ge 2 (.atomic .cta .acquire) 2 hcnt2_p (by simp [Cmp.holds]))
  let c9 := afterSeg l c8 prod .pDone
  have hs9 : step l c8 (.agent prod) c9 :=
    step_empty_seg (by simp [c8, afterFire]) rfl
  let c10 := afterSeg l c9 cons .c1
  have hs10 : step l c9 (.agent cons) c10 :=
    step_empty_seg (by simp [c9, c8, c7, c6, afterSeg, afterFire, Ne.symm prod_ne_cons]) rfl
  have heq_cw := emConsWait_eq r
  have hcnt2_c : c10.toMachine.count? l.initialCount bar1 = some 2 := by
    simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial,
      Machine.count?, Machine.trace, Counter.value, Launch.initialCount, l, handoffLaunch,
      heq_pa, heq_ca, heq_pw, emStore, Occurrence.event?, Event.bump?, SignalOp.apply, bar1]
  let c11 := afterFire c10 cons (emConsWait r) c10.mem .c2
  have hs11 : step l c10 (.agent cons) c11 :=
    step_fire_one (e := emConsWait r) (k := fun _ => HandoffPC.c2)
      (by simp [c10, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [heq_cw]; simp [Event.AccessibleBy, Event.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_cw] at hm; simp [Event.accesses] at hm)
      (by rw [heq_cw]; exact Fire.wait cons bar1 .ge 2 (.atomic .cta .acquire) 2 hcnt2_c (by simp [Cmp.holds]))
  let c12 := afterSeg l c11 cons .c2
  have hs12 : step l c11 (.agent cons) c12 :=
    step_empty_seg (by simp [c11, afterFire]) rfl
  let c13 := afterFire c12 cons emLoad c12.mem .cDone
  have hs13 : step l c12 (.agent cons) c13 :=
    step_fire_one (e := emLoad) (k := fun _ => HandoffPC.cDone)
      (by simp [c12, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (emLoad_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by
        simp [c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0,
          Launch.initial, Machine.trace, heq_pa, heq_ca, heq_pw, heq_cw, emStore,
          Occurrence.event?, Transfer.pending] at h)
      (Fire.load cons sharedCell .plain)
  let c14 := afterSeg l c13 cons .cDone
  have hs14 : step l c13 (.agent cons) c14 :=
    step_empty_seg (by simp [c13, afterFire]) rfl
  have hrun : Run l s0 _ c14 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.cons hs7
      (.cons hs8 (.cons hs9 (.cons hs10 (.cons hs11 (.cons hs12 (.cons hs13 (.cons hs14 (.nil _))))))))))))))
  refine ⟨_, c14, hrun, ⟨?_, fun o ho => by simp [c14, c13, c12, afterSeg, afterFire] at ho⟩,
    handoff_drf r Bool.true w σ _ _ hrun⟩
  intro a
  by_cases hp : a = prod
  · subst hp; simp [c14, c13, c12, c11, c10, c9, afterSeg, afterFire, l, handoffLaunch, prodNext, Next.cursor, prod_ne_cons]
  · by_cases hc : a = cons
    · subst hc; simp [c14, afterSeg, l, handoffLaunch, consNext, Next.cursor, Ne.symm prod_ne_cons]
    · simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0,
        Launch.initial, l, handoffLaunch, hp, hc]

/-! ## 5. Must-fail negative controls: arrive-only and mismatched barrier IDs (`¬ Safe`) -/

/-- Generic crossing obstruction: if every occurrence before `splitIdx` belongs to `prod` (never
initiates a transfer, only performs plain stores or barrier bumps on `bar1`, and never delivers),
and every occurrence from `splitIdx` onward belongs to `cons` and never waits on `bar1`, then no
`DirectHB` edge—and hence no `HB` chain—can cross from `< splitIdx` to `≥ splitIdx`. -/
private theorem no_directHB_across_split {P : Type} {l : Launch P} {h : History} {p : Addr}
    {splitIdx i j : Nat} (hi : i < splitIdx) (hj : splitIdx ≤ j)
    (hleft : ∀ k x, k < splitIdx → h[k]? = some x →
      x.program? = some prod ∧
      (∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      (∀ a e b, x.event? = some (a, e) → e.bump? = some b → b.counter = bar1) ∧
      (∀ a e c m, x.event? = some (a, e) → e.releaseOf? = some (c, m) → c.IsBarrier ∨ m = .plain))
    (hright : ∀ k y, splitIdx ≤ k → h[k]? = some y →
      y.program? = some cons ∧
      (∀ b cmp n m, y.event? ≠ some (b, .wait bar1 cmp n m))) :
    ¬ DirectHB l h p i j := by
  rintro ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩
  · obtain ⟨a, hpx, hpy⟩ := po
    rw [(hleft i x hi hx).1] at hpx
    rw [(hright j y hj hy).1] at hpy
    exact prod_ne_cons ((Option.some.inj hpx).trans (Option.some.inj hpy).symm)
  · obtain ⟨c, a, b, m, m', members, k, _, _, _, _, _, _, _, _, src, dst, _⟩ := round
    simp [hx] at src
    have hcb : c = bar1 := (hleft i x hi hx).2.2.1 a _ _ src rfl
    subst hcb
    simp [hy] at dst
    exact (hright j y hj hy).2 b .ge (k * members.length) m' dst
  · obtain ⟨a, t, hinit, _⟩ := del
    exact (hleft i x hi hx).2.1 a t hinit
  · obtain ⟨a, b, c, m, hex, _, hrel, hrf, hedge⟩ := sync
    rcases (hleft i x hi hx).2.2.2 a.1 a.2 c m hex hrel with hbar | rfl
    · exact hrf.2.2 hbar
    · exact not_syncEdge_of_plain (Or.inl hrel) hedge
  · obtain ⟨a, ev, b, c, amt, m, cmp, n, m', _, src, hbump, _, _, hnotbar, _⟩ := count
    simp [hx] at src
    have hcb : c = bar1 := (hleft i x hi hx).2.2.1 a ev _ src hbump
    subst hcb
    exact hnotbar trivial
  · obtain ⟨a, t, s, hdel⟩ := m6.delivered
    have hprog := (hleft i x hi hx).1
    rw [hx] at hdel; cases hdel
    simp [Occurrence.program?] at hprog
  · obtain ⟨a, t, s, hdel⟩ := quiet.delivered
    have hprog := (hleft i x hi hx).1
    rw [hx] at hdel; cases hdel
    simp [Occurrence.program?] at hprog

private theorem no_hb_across_split {P : Type} {l : Launch P} {h : History} {p : Addr}
    {splitIdx i j : Nat} (hi : i < splitIdx) (hj : splitIdx ≤ j)
    (hleft : ∀ k x, k < splitIdx → h[k]? = some x →
      x.program? = some prod ∧
      (∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      (∀ a e b, x.event? = some (a, e) → e.bump? = some b → b.counter = bar1) ∧
      (∀ a e c m, x.event? = some (a, e) → e.releaseOf? = some (c, m) → c.IsBarrier ∨ m = .plain))
    (hright : ∀ k y, splitIdx ≤ k → h[k]? = some y →
      y.program? = some cons ∧
      (∀ b cmp n m, y.event? ≠ some (b, .wait bar1 cmp n m))) :
    ¬ HB l h p i j := by
  intro hhb
  induction hhb with
  | single e => exact no_directHB_across_split hi hj hleft hright e
  | @tail mid _ prev last ih =>
    by_cases hmid : mid < splitIdx
    · exact no_directHB_across_split hmid hj hleft hright last
    · exact ih (Nat.le_of_not_lt hmid)

/-! ### Negative control 1: arrive-only (`T.named_barrier_arrive` on both sides, no await) -/

inductive ArriveOnlyPC where
  | p0 | p1 | pDone
  | c0 | c1 | cDone
  deriving DecidableEq

def emConsArriveOnly (r : NamedBarrierReading) : Emission :=
  ⟨cons, parsedArriveEvent r stmtArrive2 (twoThreadArgs cons 1 2), .noValue⟩

private theorem emConsArriveOnly_eq (r : NamedBarrierReading) :
    emConsArriveOnly r = ⟨cons, arrBump, .noValue⟩ := by
  simp [emConsArriveOnly, parsedArriveEvent_arrive2 r cons rfl, arrBump, bar1]

/-- Both threads call `T.named_barrier_arrive(1, 2)` with no `T.sync_threads` wait: consumer
reads `sharedCell` with no synchronization edge from producer's write. -/
def arriveOnlyLaunch (r : NamedBarrierReading) (w : CellWrites) : Launch ArriveOnlyPC where
  program a := ⟨fun _ => emptySegment a, fun pc _ =>
    if a = prod then
      match pc with
      | .p0 => .emitGroup emStore [] (fun _ => .p1)
      | .p1 => .emitGroup (emProdArrive r Bool.false) [] (fun _ => .pDone)
      | _ => .finish
    else if a = cons then
      match pc with
      | .c0 => .emitGroup (emConsArriveOnly r) [] (fun _ => .c1)
      | .c1 => .emitGroup emLoad [] (fun _ => .cDone)
      | _ => .finish
    else .finish⟩
  start a := if a = prod then some .p0 else if a = cons then some .c0 else none
  symm := fun _ => Bool.false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster c := if c = bar1 then some [prod, cons] else none
  cells := w

/-- Must-fail negative control 1: arrive-only (`T.named_barrier_arrive` without a wait on the
consumer) fails `Safe` because the producer write and consumer read form a data race even when
both arrivals execute before the read. -/
theorem arriveOnly_not_safe (r : NamedBarrierReading) (w : CellWrites) (σ : DistState) :
    ¬ Safe (arriveOnlyLaunch r w) σ := by
  intro hsafe
  let l := arriveOnlyLaunch r w
  let s0 := l.initial σ
  have heq_pa := emProdArrive_eq r Bool.false
  have heq_ca := emConsArriveOnly_eq r
  let c1 := afterSeg l s0 prod .p0
  have hs1 : step l s0 (.agent prod) c1 :=
    step_empty_seg (by simp [s0, Launch.initial, l, arriveOnlyLaunch]) rfl
  let c2 := afterFire c1 prod emStore (w.put σ sharedCell payload) .p1
  have hs2 : step l c1 (.agent prod) c2 :=
    step_fire_one (e := emStore) (k := fun _ => ArriveOnlyPC.p1)
      (by simp [c1, afterSeg, l, arriveOnlyLaunch, Next.cursor]) rfl
      (emStore_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by simp [c1, afterSeg, s0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at h)
      (Fire.store prod sharedCell .plain payload)
  let c3 := afterSeg l c2 prod .p1
  have hs3 : step l c2 (.agent prod) c3 :=
    step_empty_seg (by simp [c2, afterFire]) rfl
  let c4 := afterFire c3 prod (emProdArrive r Bool.false) c3.mem .pDone
  have hs4 : step l c3 (.agent prod) c4 :=
    step_fire_one (e := emProdArrive r Bool.false) (k := fun _ => ArriveOnlyPC.pDone)
      (by simp [c3, afterSeg, l, arriveOnlyLaunch, Next.cursor]) rfl
      (by rw [heq_pa]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_pa] at hm; simp [Event.accesses, Bump.accesses] at hm)
      (by rw [heq_pa]; exact Fire.bump prod ⟨bar1, .add, 1, .atomic .cta .release⟩ 0 (fun _ => rfl))
  let c5 := afterSeg l c4 cons .c0
  have hs5 : step l c4 (.agent cons) c5 :=
    step_empty_seg (by simp [c4, afterFire, c3, afterSeg, c2, c1, s0, Launch.initial, l, arriveOnlyLaunch, Ne.symm prod_ne_cons]) rfl
  let c6 := afterFire c5 cons (emConsArriveOnly r) c5.mem .c1
  have hs6 : step l c5 (.agent cons) c6 :=
    step_fire_one (e := emConsArriveOnly r) (k := fun _ => ArriveOnlyPC.c1)
      (by simp [c5, afterSeg, l, arriveOnlyLaunch, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [heq_ca]; simp [arrBump, bar1, Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [heq_ca] at hm; simp [arrBump, bar1, Event.accesses, Bump.accesses] at hm)
      (by rw [heq_ca]; exact Fire.bump cons ⟨bar1, .add, 1, .atomic .cta .release⟩ 1 (fun _ => rfl))
  let c7 := afterSeg l c6 cons .c1
  have hs7 : step l c6 (.agent cons) c7 :=
    step_empty_seg (by simp [c6, afterFire]) rfl
  let c8 := afterFire c7 cons emLoad c7.mem .cDone
  have hs8 : step l c7 (.agent cons) c8 :=
    step_fire_one (e := emLoad) (k := fun _ => ArriveOnlyPC.cDone)
      (by simp [c7, afterSeg, l, arriveOnlyLaunch, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (emLoad_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by
        simp [c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial, Machine.trace,
          heq_pa, heq_ca, emStore, arrBump, Occurrence.event?, Transfer.pending] at h)
      (Fire.load cons sharedCell .plain)
  have hrun : Run l s0 _ c8 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.cons hs7 (.cons hs8 (.nil _))))))))
  have hhistEq : c8.history =
      [.segment prod ∅ ∅, storeOcc, .segment prod ∅ ∅, prodArrOcc,
       .segment cons ∅ ∅, consArrOcc, .segment cons ∅ ∅, loadOcc] := by
    simp [c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial, heq_pa, heq_ca,
      storeOcc, prodArrOcc, consArrOcc, loadOcc, arrBump, bar1]
  apply hsafe.2.1 _ _ hrun
  refine ⟨1, 7, storeOcc, loadOcc, sharedCell, .store, .load, .plain, .plain, by decide,
    by simp [hhistEq], by simp [hhistEq],
    by simp [storeOcc, emStore, Occurrence.access, Event.accesses],
    by simp [loadOcc, emLoad, Occurrence.access, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  rw [hhistEq]
  refine no_hb_across_split (splitIdx := 4) (by decide) (by decide) ?_ ?_
  · intro k x hk hx
    match k with
    | 0 => simp at hx; subst hx; simp [Occurrence.program?, Occurrence.event?]
    | 1 =>
      simp at hx; subst hx
      refine ⟨rfl,
        (fun _ _ h => by simp [storeOcc, emStore, Occurrence.event?] at h),
        (fun _ _ _ h1 h2 => by
          simp [storeOcc, emStore, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩; cases h2),
        (fun _ _ _ _ h1 h2 => by
          simp [storeOcc, emStore, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩
          simp [Event.releaseOf?, AccessKind.writes] at h2; exact Or.inr h2.2.symm)⟩
    | 2 => simp at hx; subst hx; simp [Occurrence.program?, Occurrence.event?]
    | 3 =>
      simp at hx; subst hx
      refine ⟨rfl,
        (fun _ _ h => by simp [prodArrOcc, arrBump, Occurrence.event?] at h),
        (fun _ _ _ h1 h2 => by
          simp [prodArrOcc, arrBump, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩
          simp [Event.bump?] at h2; subst h2; rfl),
        (fun _ _ _ _ h1 h2 => by
          simp [prodArrOcc, arrBump, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩
          simp [Event.releaseOf?] at h2; rcases h2 with ⟨rfl, _⟩; exact Or.inl trivial)⟩
    | _ + 4 => omega
  · intro k y hk hy
    match k with
    | 0 | 1 | 2 | 3 => omega
    | 4 => simp at hy; subst hy; simp [Occurrence.program?, Occurrence.event?]
    | 5 => simp at hy; subst hy; simp [consArrOcc, arrBump, Occurrence.program?, Occurrence.event?]
    | 6 => simp at hy; subst hy; simp [Occurrence.program?, Occurrence.event?]
    | 7 => simp at hy; subst hy; simp [loadOcc, emLoad, Occurrence.program?, Occurrence.event?]
    | _ + 8 => simp at hy

/-! ### Negative control 2: mismatched barrier IDs (`id₁ = 1 ≠ 2 = id₂`) -/

inductive MismatchPC where
  | p0 | p1 | p2 | pDone
  | c0 | c1 | c2 | cDone
  deriving DecidableEq

private def bar2 : Counter := .phase cta 2
private def arrBump2 : Event := .bump ⟨bar2, .add, 1, .atomic .cta .release⟩
private def waitEv1 : Event := .wait bar1 .ge 1 (.atomic .cta .acquire)
private def waitEv2 : Event := .wait bar2 .ge 1 (.atomic .cta .acquire)

def emProdArrB1 (r : NamedBarrierReading) : Emission :=
  ⟨prod, parsedArriveEvent r stmtSyncBar1 (twoThreadArgs prod 1 1), .noValue⟩
def emProdWaitB1 (r : NamedBarrierReading) : Emission :=
  ⟨prod, parsedResumeEvent r stmtSyncBar1 (twoThreadArgs prod 1 1), .noValue⟩
def emConsArrB2 (r : NamedBarrierReading) : Emission :=
  ⟨cons, parsedArriveEvent r stmtSyncBar2 (twoThreadArgs cons 2 1), .noValue⟩
def emConsWaitB2 (r : NamedBarrierReading) : Emission :=
  ⟨cons, parsedResumeEvent r stmtSyncBar2 (twoThreadArgs cons 2 1), .noValue⟩

private theorem emProdArrB1_eq (r : NamedBarrierReading) :
    emProdArrB1 r = ⟨prod, arrBump, .noValue⟩ := by
  simp [emProdArrB1, parsedArriveEvent_syncBar1 r, arrBump, bar1]

private theorem emProdWaitB1_eq (r : NamedBarrierReading) :
    emProdWaitB1 r = ⟨prod, waitEv1, .noValue⟩ := by
  simp [emProdWaitB1, parsedResumeEvent_syncBar1 r, waitEv1, bar1]

private theorem emConsArrB2_eq (r : NamedBarrierReading) :
    emConsArrB2 r = ⟨cons, arrBump2, .noValue⟩ := by
  simp [emConsArrB2, parsedArriveEvent_syncBar2 r, arrBump2, bar2]

private theorem emConsWaitB2_eq (r : NamedBarrierReading) :
    emConsWaitB2 r = ⟨cons, waitEv2, .noValue⟩ := by
  simp [emConsWaitB2, parsedResumeEvent_syncBar2 r, waitEv2, bar2]

/-- Producer synchronizes on barrier `1` (`T.sync_threads(1, 1)`); consumer synchronizes on
barrier `2` (`T.sync_threads(2, 1)`). Both waits succeed, yet no happens-before edge connects
the two threads because barrier IDs `1` and `2` are distinct phase counters. -/
def mismatchIdLaunch (r : NamedBarrierReading) (w : CellWrites) : Launch MismatchPC where
  program a := ⟨fun _ => emptySegment a, fun pc _ =>
    if a = prod then
      match pc with
      | .p0 => .emitGroup emStore [] (fun _ => .p1)
      | .p1 => .emitGroup (emProdArrB1 r) [] (fun _ => .p2)
      | .p2 => .emitGroup (emProdWaitB1 r) [] (fun _ => .pDone)
      | _ => .finish
    else if a = cons then
      match pc with
      | .c0 => .emitGroup (emConsArrB2 r) [] (fun _ => .c1)
      | .c1 => .emitGroup (emConsWaitB2 r) [] (fun _ => .c2)
      | .c2 => .emitGroup emLoad [] (fun _ => .cDone)
      | _ => .finish
    else .finish⟩
  start a := if a = prod then some .p0 else if a = cons then some .c0 else none
  symm := fun _ => Bool.false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster c := if c = bar1 then some [prod] else if c = bar2 then some [cons] else none
  cells := w

/-- Must-fail negative control 2: mismatched barrier IDs (`id₁ = 1 ≠ 2 = id₂`) fail `Safe`
because barrier 1's arrival and barrier 2's wait share no phase counter, leaving the producer
store and consumer load unordered (a data race). Here `count = 1` is chosen so each wait is
satisfied by the thread's own arrival, surfacing the data race in the producer-first schedule
where a shared barrier ID would synchronize; with `count = 2`, mismatched IDs would deadlock
instead (a `¬ Completes` control). -/
theorem mismatchId_not_safe (r : NamedBarrierReading) (w : CellWrites) (σ : DistState) :
    ¬ Safe (mismatchIdLaunch r w) σ := by
  intro hsafe
  let l := mismatchIdLaunch r w
  let s0 := l.initial σ
  have hpa1 := emProdArrB1_eq r
  have hpw1 := emProdWaitB1_eq r
  have hca2 := emConsArrB2_eq r
  have hcw2 := emConsWaitB2_eq r
  let c1 := afterSeg l s0 prod .p0
  have hs1 : step l s0 (.agent prod) c1 :=
    step_empty_seg (by simp [s0, Launch.initial, l, mismatchIdLaunch]) rfl
  let c2 := afterFire c1 prod emStore (w.put σ sharedCell payload) .p1
  have hs2 : step l c1 (.agent prod) c2 :=
    step_fire_one (e := emStore) (k := fun _ => MismatchPC.p1)
      (by simp [c1, afterSeg, l, mismatchIdLaunch, Next.cursor]) rfl
      (emStore_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by simp [c1, afterSeg, s0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at h)
      (Fire.store prod sharedCell .plain payload)
  let c3 := afterSeg l c2 prod .p1
  have hs3 : step l c2 (.agent prod) c3 :=
    step_empty_seg (by simp [c2, afterFire]) rfl
  let c4 := afterFire c3 prod (emProdArrB1 r) c3.mem .p2
  have hs4 : step l c3 (.agent prod) c4 :=
    step_fire_one (e := emProdArrB1 r) (k := fun _ => MismatchPC.p2)
      (by simp [c3, afterSeg, l, mismatchIdLaunch, Next.cursor]) rfl
      (by rw [hpa1]; simp [arrBump, bar1, Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [hpa1] at hm; simp [arrBump, bar1, Event.accesses, Bump.accesses] at hm)
      (by rw [hpa1]; exact Fire.bump prod ⟨bar1, .add, 1, .atomic .cta .release⟩ 0 (fun _ => rfl))
  let c5 := afterSeg l c4 prod .p2
  have hs5 : step l c4 (.agent prod) c5 :=
    step_empty_seg (by simp [c4, afterFire]) rfl
  have hcnt1 : c5.toMachine.count? l.initialCount bar1 = some 1 := by
    simp [c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial, Machine.count?,
      Machine.trace, Counter.value, Launch.initialCount, l, mismatchIdLaunch, hpa1, emStore,
      arrBump, Occurrence.event?, Event.bump?, SignalOp.apply, bar1]
  let c6 := afterFire c5 prod (emProdWaitB1 r) c5.mem .pDone
  have hs6 : step l c5 (.agent prod) c6 :=
    step_fire_one (e := emProdWaitB1 r) (k := fun _ => MismatchPC.pDone)
      (by simp [c5, afterSeg, l, mismatchIdLaunch, Next.cursor]) rfl
      (by rw [hpw1]; simp [waitEv1, bar1, Event.AccessibleBy, Event.accesses]) rfl
      (fun _ _ _ hm => by rw [hpw1] at hm; simp [waitEv1, bar1, Event.accesses] at hm)
      (by rw [hpw1]; exact Fire.wait prod bar1 .ge 1 (.atomic .cta .acquire) 1 hcnt1 (by simp [Cmp.holds]))
  let c7 := afterSeg l c6 cons .c0
  have hs7 : step l c6 (.agent cons) c7 :=
    step_empty_seg (by simp [c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial, l, mismatchIdLaunch, Ne.symm prod_ne_cons]) rfl
  let c8 := afterFire c7 cons (emConsArrB2 r) c7.mem .c1
  have hs8 : step l c7 (.agent cons) c8 :=
    step_fire_one (e := emConsArrB2 r) (k := fun _ => MismatchPC.c1)
      (by simp [c7, afterSeg, l, mismatchIdLaunch, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [hca2]; simp [arrBump2, bar2, Event.AccessibleBy, Event.accesses, Bump.accesses]) rfl
      (fun _ _ _ hm => by rw [hca2] at hm; simp [arrBump2, bar2, Event.accesses, Bump.accesses] at hm)
      (by rw [hca2]; exact Fire.bump cons ⟨bar2, .add, 1, .atomic .cta .release⟩ 0 (fun _ => rfl))
  let c9 := afterSeg l c8 cons .c1
  have hs9 : step l c8 (.agent cons) c9 :=
    step_empty_seg (by simp [c8, afterFire]) rfl
  have hcnt2 : c9.toMachine.count? l.initialCount bar2 = some 1 := by
    simp [c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial,
      Machine.count?, Machine.trace, Counter.value, Launch.initialCount, l, mismatchIdLaunch,
      hpa1, hpw1, hca2, emStore, arrBump, waitEv1, arrBump2, Occurrence.event?, Event.bump?,
      SignalOp.apply, bar1, bar2]
  let c10 := afterFire c9 cons (emConsWaitB2 r) c9.mem .c2
  have hs10 : step l c9 (.agent cons) c10 :=
    step_fire_one (e := emConsWaitB2 r) (k := fun _ => MismatchPC.c2)
      (by simp [c9, afterSeg, l, mismatchIdLaunch, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (by rw [hcw2]; simp [waitEv2, bar2, Event.AccessibleBy, Event.accesses]) rfl
      (fun _ _ _ hm => by rw [hcw2] at hm; simp [waitEv2, bar2, Event.accesses] at hm)
      (by rw [hcw2]; exact Fire.wait cons bar2 .ge 1 (.atomic .cta .acquire) 1 hcnt2 (by simp [Cmp.holds]))
  let c11 := afterSeg l c10 cons .c2
  have hs11 : step l c10 (.agent cons) c11 :=
    step_empty_seg (by simp [c10, afterFire]) rfl
  let c12 := afterFire c11 cons emLoad c11.mem .cDone
  have hs12 : step l c11 (.agent cons) c12 :=
    step_fire_one (e := emLoad) (k := fun _ => MismatchPC.cDone)
      (by simp [c11, afterSeg, l, mismatchIdLaunch, Next.cursor, Ne.symm prod_ne_cons]) rfl
      (emLoad_accessible _) rfl
      (fun _ _ _ _ ⟨t, h, _⟩ => by
        simp [c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial,
          Machine.trace, hpa1, hpw1, hca2, hcw2, emStore, arrBump, waitEv1, arrBump2, waitEv2,
          Occurrence.event?, Transfer.pending] at h)
      (Fire.load cons sharedCell .plain)
  have hrun : Run l s0 _ c12 :=
    .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6
      (.cons hs7 (.cons hs8 (.cons hs9 (.cons hs10 (.cons hs11 (.cons hs12 (.nil _))))))))))))
  have hhistEq : c12.history =
      [.segment prod ∅ ∅, storeOcc, .segment prod ∅ ∅, prodArrOcc,
       .segment prod ∅ ∅, .issued prod ⟨prod, waitEv1, .noValue⟩,
       .segment cons ∅ ∅, .issued cons ⟨cons, arrBump2, .noValue⟩,
       .segment cons ∅ ∅, .issued cons ⟨cons, waitEv2, .noValue⟩,
       .segment cons ∅ ∅, loadOcc] := by
    simp [c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, afterSeg, afterFire, s0, Launch.initial,
      hpa1, hpw1, hca2, hcw2, storeOcc, prodArrOcc, loadOcc]
  apply hsafe.2.1 _ _ hrun
  refine ⟨1, 11, storeOcc, loadOcc, sharedCell, .store, .load, .plain, .plain, by decide,
    by simp [hhistEq], by simp [hhistEq],
    by simp [storeOcc, emStore, Occurrence.access, Event.accesses],
    by simp [loadOcc, emLoad, Occurrence.access, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  rw [hhistEq]
  refine no_hb_across_split (splitIdx := 6) (by decide) (by decide) ?_ ?_
  · intro k x hk hx
    match k with
    | 0 => simp at hx; subst hx; simp [Occurrence.program?, Occurrence.event?]
    | 1 =>
      simp at hx; subst hx
      refine ⟨rfl,
        (fun _ _ h => by simp [storeOcc, emStore, Occurrence.event?] at h),
        (fun _ _ _ h1 h2 => by
          simp [storeOcc, emStore, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩; cases h2),
        (fun _ _ _ _ h1 h2 => by
          simp [storeOcc, emStore, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩
          simp [Event.releaseOf?, AccessKind.writes] at h2; exact Or.inr h2.2.symm)⟩
    | 2 => simp at hx; subst hx; simp [Occurrence.program?, Occurrence.event?]
    | 3 =>
      simp at hx; subst hx
      refine ⟨rfl,
        (fun _ _ h => by simp [prodArrOcc, arrBump, Occurrence.event?] at h),
        (fun _ _ _ h1 h2 => by
          simp [prodArrOcc, arrBump, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩
          simp [Event.bump?] at h2; subst h2; rfl),
        (fun _ _ _ _ h1 h2 => by
          simp [prodArrOcc, arrBump, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩
          simp [Event.releaseOf?] at h2; rcases h2 with ⟨rfl, _⟩; exact Or.inl trivial)⟩
    | 4 => simp at hx; subst hx; simp [Occurrence.program?, Occurrence.event?]
    | 5 =>
      simp at hx; subst hx
      refine ⟨rfl,
        (fun _ _ h => by simp [waitEv1, Occurrence.event?] at h),
        (fun _ _ _ h1 h2 => by simp [waitEv1, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩; cases h2),
        (fun _ _ _ _ h1 h2 => by simp [waitEv1, Occurrence.event?] at h1; rcases h1 with ⟨_, rfl⟩; cases h2)⟩
    | _ + 6 => omega
  · intro k y hk hy
    match k with
    | 0 | 1 | 2 | 3 | 4 | 5 => omega
    | 6 => simp at hy; subst hy; simp [Occurrence.program?, Occurrence.event?]
    | 7 => simp at hy; subst hy; simp [arrBump2, Occurrence.program?, Occurrence.event?]
    | 8 => simp at hy; subst hy; simp [Occurrence.program?, Occurrence.event?]
    | 9 => simp at hy; subst hy; simp [waitEv2, Occurrence.program?, Occurrence.event?, bar1, bar2]
    | 10 => simp at hy; subst hy; simp [Occurrence.program?, Occurrence.event?]
    | 11 => simp at hy; subst hy; simp [loadOcc, emLoad, Occurrence.program?, Occurrence.event?]
    | _ + 12 => simp at hy

end VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness

/-! ## 6. Trust assumptions and axiom hygiene checks -/

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync64:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync64

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_arrive64:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_arrive64

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.splitHandoff_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.splitHandoff_safe

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.syncHandoff_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.syncHandoff_safe

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.syncHandoff_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.syncHandoff_completes

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.arriveOnly_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.arriveOnly_not_safe

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.mismatchId_not_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.mismatchId_not_safe

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync_id0:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync_id0

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_aliasing_id0:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_aliasing_id0

/--
info: Trust assumptions used by VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness

#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync64
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_arrive64
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_non_aliasing_64
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_sync_id0
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.parse_and_read_arrive_id0
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_aliasing_id0
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.phase_non_aliasing_id3
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.eq_tileNamedBarrier_id3
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.namedArrive_no_wait_id0
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_witness
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_undeclared_id_sync
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_undeclared_id_arrive
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_zero_count_sync
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_zero_count_arrive
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_count_gt_threads
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_zero_epoch
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_group_issuer
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.refused_blockBarrier_in_draft
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.disjoint_signed_refuses_named
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.splitHandoff_safe
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.syncHandoff_safe
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.splitHandoff_completes
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.syncHandoff_completes
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.arriveOnly_not_safe
#axiomsClean VeriTile.Dist.Primitive.TileLangNamedBarrier.Witness.mismatchId_not_safe
