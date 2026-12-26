import VeriTile.TileLang
import VeriTile.TileLang.Scale.NamedSyncCut
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #1557 sign-package witnesses for the additive TileScale named-barrier cursor connection
(`VeriTile/TileLang/Scale/NamedSyncCut.lean`) under owner decision (c) (owner list 81 item 11).

Covered here:
- **Positive, K25 `DD:410` (`responsible_rank = 0` and `responsible_rank = 1`):**
  `T.sync_threads(responsible_rank, num_threads_per_rank)` with `num_threads_per_rank = 32`,
  `threads = 128`, `named = [0, 1, 2, 3]`. Proves full arrival + empty-segment + return rounds
  via `Cursor.namedSyncThreads_round_tileScale` (carrying signed A4 + A5(b) premises explicitly)
  and via closed `Cursor.namedSyncThreads_round {}`. Under (c), `responsible_rank = 0` emits on
  `blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128 = Counter.phase cta 8`, while
  `responsible_rank = 1` emits on `Counter.phase cta 1`.
- **Positive, owner decision (c) model property & non-zero disjointness:** on a single-CTA model
  instance (`named = [0, 1]`, `threads = 128`), `NamedSyncCut.half` at `id = 0` and plain
  `T.sync_threads()` (`blockEventWithNamed`) both emit on
  `blockPhaseObjectWithNamed [0, 1] cta 128 = Counter.phase cta 6` (`k28_block_aliases_named_id0`),
  whereas non-zero `id = 3` (`k28_block_ne_named_id3`) never aliases `blockPhaseObjectWithNamed`.
  (This is a model property of decision (c): in pinned K28 CUDA, GPU batch `deepep-namedbar-id-001`
  at `5480b87a5` found `DC:216` only in even sender CTAs and `DC:237` only in odd receiver CTAs,
  so K28 never mixes both kinds in one CTA.)
- **Closed candidate `FrozenWitnesses.tsv` witnesses:** `namedEvent_k25_id0`,
  `k28_block_aliases_named_id0`, `k28_block_ne_named_id3`, `resolveNamedBarrier_k25_spec`,
  `dd410_round_id0_tileScale`, plus `namedBarrierNext_readFree_witness` and
  `namedEvent_eq_tileNamedBarrier_witness` (at `id = 3 ≠ 0`).
- **Must-fail refusal checks:** undeclared `id ∉ named`, `count = 0`, `count > threads`,
  non-thread issuer, missing `SyncCut.threadsName`, and unbound variable in
  `T.sync_threads(responsible_rank, num_threads_per_rank)`. -/

namespace VeriTile.Tests.TileLangScaleNamedSyncCut

open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale

/-- K25 `DD:410`: `T.sync_threads(responsible_rank, num_threads_per_rank)`. -/
def dd410 : Statement :=
  .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]

/-- K28 `DC:216`: `T.sync_threads(send_rank_id, threads_per_rank)`. -/
def dc216 : Statement :=
  .invoke `T.sync_threads [.pos (.ident `send_rank_id), .pos (.ident `threads_per_rank)]

/-- Trailing local statement after a named barrier, to check cursor tail advancement. -/
def afterStmt : Statement := .assign (.variable `done) (.integer 1)

def cta : Cta := ⟨0, [1]⟩

def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 5)⟩

def thread : Agent := .thread cta 0 5
def thread0 : Agent := .thread cta 0 0
def thread1 : Agent := .thread cta 0 1

def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

/-- K25 launch frame with `threads = 128`, `num_threads_per_rank = 32`, and `responsible_rank = r`. -/
def k25Frame (r : Nat) : Expr.Frame :=
  { memory := .single default
    names := [(SyncCut.threadsName, .integer 128),
              (`responsible_rank, .integer r),
              (`num_threads_per_rank, .integer 32)]
    fixed := []
    floats := none }

def k25Cursor (r : Nat) : Cursor :=
  Cursor.start (k25Frame r) [dd410, afterStmt]

theorem dd410_syncOp :
    dd410.syncOp = .ok (.namedBarrier (.ident `responsible_rank) (.ident `num_threads_per_rank)) := rfl

theorem k25Cursor_rest (r : Nat) : (k25Cursor r).rest = [dd410, afterStmt] := rfl

/-! ## 1. Closed candidate witnesses for `FrozenWitnesses.tsv` -/

/-- Closed witness of `NamedSyncCut.namedEvent_eq`: K25 `DD:410` at `responsible_rank = 0`,
`count = 32`, `threads = 128`, `named = [0, 1, 2, 3]`, arrival (phase 0) and return (phase 1)
on the shared plain block counter `blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128` (= `phase cta 8`). -/
theorem namedEvent_k25_id0 :
    NamedSyncCut.namedEvent {} [0, 1, 2, 3] thread 128 0 32 0 =
      .ok (.bump ⟨NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128, .add, 1,
        .atomic .cta .release⟩) ∧
    NamedSyncCut.namedEvent {} [0, 1, 2, 3] thread 128 0 32 1 =
      .ok (.wait (NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128) .ge 32
        (.atomic .cta .acquire)) := by
  refine ⟨?_, ?_⟩
  · simpa [NamedSyncCut.half, NamedSyncCut.phaseObject, TileLangNamedBarrier.namedPhaseObject,
      NamedSyncCut.blockPhaseObjectWithNamed] using
      NamedSyncCut.namedEvent_eq {} [0, 1, 2, 3] (c := cta) (g := 0) (t := 5) (threads := 128)
        (id := 0) (count := 32) 0 (by decide) (by decide) (by decide)
  · simpa [NamedSyncCut.half, NamedSyncCut.phaseObject, TileLangNamedBarrier.namedPhaseObject,
      NamedSyncCut.blockPhaseObjectWithNamed] using
      NamedSyncCut.namedEvent_eq {} [0, 1, 2, 3] (c := cta) (g := 0) (t := 5) (threads := 128)
        (id := 0) (count := 32) 1 (by decide) (by decide) (by decide)

/-- Closed witness of owner decision (c) at the cursor level (`NamedSyncCut.namedHalf_id0_eq_blockPhaseObject`):
exhibits the decision (c) model property on one CTA (`named = [0, 1]`, `threads = 128`), where
named barrier `id = 0` (`NamedSyncCut.half`) and plain `T.sync_threads()`
(`NamedSyncCut.blockEventWithNamed`) both emit arrival and return wait on the exact same counter
`blockPhaseObjectWithNamed [0, 1] cta 128 = Counter.phase cta 6` (with separate per-kind
thresholds `32` vs `128`). Note: in pinned K28 CUDA (`deepep-namedbar-id-001`, `5480b87a5`),
`DC:216` (even sender CTAs) and `DC:237` (odd receiver CTAs) run in disjoint CTAs, so K28 never
mixes both kinds in one CTA. -/
theorem k28_block_aliases_named_id0 :
    NamedSyncCut.half [0, 1] cta 128 0 32 0 =
      .bump ⟨NamedSyncCut.blockPhaseObjectWithNamed [0, 1] cta 128, .add, 1, .atomic .cta .release⟩ ∧
    NamedSyncCut.half [0, 1] cta 128 0 32 1 =
      .wait (NamedSyncCut.blockPhaseObjectWithNamed [0, 1] cta 128) .ge 32 (.atomic .cta .acquire) ∧
    NamedSyncCut.blockEventWithNamed [0, 1] thread 128 0 =
      .ok (.bump ⟨NamedSyncCut.blockPhaseObjectWithNamed [0, 1] cta 128, .add, 1, .atomic .cta .release⟩) ∧
    NamedSyncCut.blockEventWithNamed [0, 1] thread 128 1 =
      .ok (.wait (NamedSyncCut.blockPhaseObjectWithNamed [0, 1] cta 128) .ge 128 (.atomic .cta .acquire)) :=
  ⟨NamedSyncCut.namedHalf_id0_eq_blockPhaseObject [0, 1] cta 128 32 0,
   NamedSyncCut.namedHalf_id0_eq_blockPhaseObject [0, 1] cta 128 32 1,
   by simpa [NamedSyncCut.blockHalfWithNamed] using
        NamedSyncCut.blockEventWithNamed_eq [0, 1] (c := cta) (g := 0) (t := 5) (threads := 128) 0 (by decide),
   by simpa [NamedSyncCut.blockHalfWithNamed] using
        NamedSyncCut.blockEventWithNamed_eq [0, 1] (c := cta) (g := 0) (t := 5) (threads := 128) 1 (by decide)⟩

/-- Closed witness of `NamedSyncCut.blockPhaseObjectWithNamed_ne_named` on non-zero `id = 3`:
in a launch with `named = [0, 1, 2, 3]` and `threads = 128`, named barrier `id = 3`
(`Counter.phase cta 3`) never aliases plain `T.sync_threads()` (`blockPhaseId [0, 1, 2, 3] 4 = 8`). -/
theorem k28_block_ne_named_id3 :
    NamedSyncCut.phaseObject [0, 1, 2, 3] cta 128 3 ≠
      NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128 :=
  NamedSyncCut.blockPhaseObjectWithNamed_ne_named (by decide) (by decide) cta 128

/-- Concrete counter value under decision (c) on one CTA (`named = [0, 1]`, `threads = 128`):
both `blockPhaseObjectWithNamed` and `phaseObject ... 0` evaluate to `Counter.phase cta 6`
(model property; in pinned K28 CUDA, `DC:216` and `DC:237` execute in disjoint CTAs). -/
theorem k28_block_phase_eq_6 :
    NamedSyncCut.blockPhaseObjectWithNamed [0, 1] cta 128 = Counter.phase cta 6 ∧
    NamedSyncCut.phaseObject [0, 1] cta 128 0 = Counter.phase cta 6 := ⟨rfl, rfl⟩

private theorem eval_responsible_rank (r : Nat) :
    Expr.eval { k25Frame r with memory := .single default } (.ident `responsible_rank) =
      .ok (.integer r) := by
  simp only [Expr.eval, k25Frame, SyncCut.threadsName]
  rfl

private theorem eval_num_threads_per_rank (r : Nat) :
    Expr.eval { k25Frame r with memory := .single default } (.ident `num_threads_per_rank) =
      .ok (.integer 32) := by
  simp only [Expr.eval, k25Frame, SyncCut.threadsName]
  rfl

/-- Closed witness of `Cursor.resolveNamedBarrier_spec` on the concrete K25 `DD:410` cursor at
`responsible_rank = 0`. -/
theorem resolveNamedBarrier_k25_spec :
    ∃ (c : Cta) (g t : Nat) (idExpr countExpr : Value) (id count threads k : Nat),
      thread = .thread c g t ∧
      dd410.syncOp = .ok (.namedBarrier idExpr countExpr) ∧
      (Params.valueNames idExpr).isEmpty = Bool.true ∧
      (Params.valueNames countExpr).isEmpty = Bool.true ∧
      Expr.eval ((Cursor.start (k25Frame 0) [afterStmt]).frame (.single default)) idExpr =
        .ok (.integer id) ∧
      Expr.eval ((Cursor.start (k25Frame 0) [afterStmt]).frame (.single default)) countExpr =
        .ok (.integer count) ∧
      id ∈ ([0, 1, 2, 3] : List Nat) ∧ 0 < count ∧ count ≤ threads ∧
      SyncCut.threadsOf (Cursor.start (k25Frame 0) [afterStmt]).names = .ok threads ∧
      NamedSyncCut.phaseOf id (Cursor.start (k25Frame 0) [afterStmt]).names = .ok k ∧
      Next.emitGroup ⟨thread, NamedSyncCut.half [0, 1, 2, 3] cta 128 0 32 0, .noValue⟩ []
          (fun _ => (Except.ok ((Cursor.start (k25Frame 0) [afterStmt]).namedBarrierNext dd410 0 0) :
            Except String Cursor)) =
        .emitGroup ⟨thread, NamedSyncCut.half [0, 1, 2, 3] c threads id count k, .noValue⟩ []
          fun _ => (Except.ok ((Cursor.start (k25Frame 0) [afterStmt]).namedBarrierNext dd410 id k) :
            Except String Cursor) := by
  have hres :
      (Cursor.start (k25Frame 0) [afterStmt]).resolveNamedBarrier {} [0, 1, 2, 3] dd410 thread =
        .ok (.emitGroup ⟨thread, NamedSyncCut.half [0, 1, 2, 3] cta 128 0 32 0, .noValue⟩ []
          fun _ => .ok ((Cursor.start (k25Frame 0) [afterStmt]).namedBarrierNext dd410 0 0)) :=
    Cursor.resolveNamedBarrier_thread dd410_syncOp rfl rfl (eval_responsible_rank 0)
      (eval_num_threads_per_rank 0) (by decide) (by decide) (by decide) rfl rfl
  exact Cursor.resolveNamedBarrier_spec hres

/-- **K25 `DD:410` (`responsible_rank = 0`), TileScale A4 + A5(b) witness:** full arrival +
empty segment + return round at threshold 32 on the shared plain block counter
`blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128` (= `Counter.phase cta 8`), advancing to
`[afterStmt]` at phase 2 while preserving `phaseOf 1 = 0`, `threads = 128`, and plain per-thread
tally `SyncCut.phaseOf`. -/
theorem dd410_round_id0_tileScale
    (hA4 : Assumption.sync_threads_group_barrier)
    (hA5 : Assumption.tilescale_barrier_orders_memory) :
    ∃ k1, (k25Cursor 0).cutAfterWithNamed
          (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
          [0, 1, 2, 3] ctx layout (k25Frame 0) =
        .ok (.emitGroup ⟨thread,
          .bump ⟨NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128, .add, 1,
            .atomic .cta .release⟩, .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithNamed
            (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
            [0, 1, 2, 3] ctx layout (p1.frame σ) =
          .ok (.emitGroup ⟨thread,
            .wait (NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128) .ge 32
              (.atomic .cta .acquire), .noValue⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = [afterStmt] ∧
          NamedSyncCut.phaseOf 0 p2.names = .ok 2 ∧
          NamedSyncCut.phaseOf 1 p2.names = .ok 0 ∧
          SyncCut.threadsOf p2.names = .ok 128 := by
  obtain ⟨k1, h1, hk1⟩ := Cursor.namedSyncThreads_round_tileScale hA4 hA5
    (named := [0, 1, 2, 3]) (ctx := ctx) (p := k25Cursor 0) (layout := layout) (f := k25Frame 0)
    (s := dd410) (ss := [afterStmt]) (id := 0) (count := 32) (m := 0)
    rfl rfl (k25Cursor_rest 0) rfl dd410_syncOp rfl rfl (by decide) (by decide)
    (eval_responsible_rank 0) (eval_num_threads_per_rank 0) (by decide) (by decide) (by decide)
    rfl rfl
  rw [Cursor.namedHalf_even] at h1
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, hstep⟩ := hk1 vs
  refine ⟨p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, h2, hk2⟩ := hstep σ
  rw [Cursor.namedHalf_odd] at h2
  refine ⟨k2, h2, fun ws => ?_⟩
  obtain ⟨p2, hp2, htodo, -, -, -, -, -, hp0, hother, hthr, -⟩ := hk2 ws
  exact ⟨p2, hp2, htodo, hp0, hother 1 (by decide), hthr⟩

/-- **K25 `DD:410` (`responsible_rank = 1`), TileScale A4 + A5(b) witness:** full arrival +
return round on `Counter.phase cta 1` preserving `phaseOf 0 = 0`. -/
theorem dd410_round_id1_tileScale
    (hA4 : Assumption.sync_threads_group_barrier)
    (hA5 : Assumption.tilescale_barrier_orders_memory) :
    ∃ k1, (k25Cursor 1).cutAfterWithNamed
          (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
          [0, 1, 2, 3] ctx layout (k25Frame 1) =
        .ok (.emitGroup ⟨thread, .bump ⟨.phase cta 1, .add, 1, .atomic .cta .release⟩, .noValue⟩
          [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithNamed
            (TileLangNamedBarrier.NamedBarrierReading.ofTileScale hA4 hA5)
            [0, 1, 2, 3] ctx layout (p1.frame σ) =
          .ok (.emitGroup ⟨thread, .wait (.phase cta 1) .ge 32 (.atomic .cta .acquire), .noValue⟩
            [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = [afterStmt] ∧
          NamedSyncCut.phaseOf 1 p2.names = .ok 2 ∧
          NamedSyncCut.phaseOf 0 p2.names = .ok 0 ∧
          SyncCut.threadsOf p2.names = .ok 128 := by
  obtain ⟨k1, h1, hk1⟩ := Cursor.namedSyncThreads_round_tileScale hA4 hA5
    (named := [0, 1, 2, 3]) (ctx := ctx) (p := k25Cursor 1) (layout := layout) (f := k25Frame 1)
    (s := dd410) (ss := [afterStmt]) (id := 1) (count := 32) (m := 0)
    rfl rfl (k25Cursor_rest 1) rfl dd410_syncOp rfl rfl (by decide) (by decide)
    (eval_responsible_rank 1) (eval_num_threads_per_rank 1) (by decide) (by decide) (by decide)
    rfl rfl
  rw [Cursor.namedHalf_even] at h1
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, hstep⟩ := hk1 vs
  refine ⟨p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, h2, hk2⟩ := hstep σ
  rw [Cursor.namedHalf_odd] at h2
  refine ⟨k2, h2, fun ws => ?_⟩
  obtain ⟨p2, hp2, htodo, -, -, -, -, -, hp1', hother, hthr, -⟩ := hk2 ws
  exact ⟨p2, hp2, htodo, hp1', hother 0 (by decide), hthr⟩

/-- Closed (0-Prop-binder) round witness for `Cursor.namedSyncThreads_round {}` on K25 `DD:410`
(`responsible_rank = 0`, on the shared plain block counter). -/
theorem dd410_round_id0_closed :
    ∃ k1, (k25Cursor 0).cutAfterWithNamed {} [0, 1, 2, 3] ctx layout (k25Frame 0) =
        .ok (.emitGroup ⟨thread,
          .bump ⟨NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128, .add, 1,
            .atomic .cta .release⟩, .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithNamed {} [0, 1, 2, 3] ctx layout (p1.frame σ) =
          .ok (.emitGroup ⟨thread,
            .wait (NamedSyncCut.blockPhaseObjectWithNamed [0, 1, 2, 3] cta 128) .ge 32
              (.atomic .cta .acquire), .noValue⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = [afterStmt] ∧
          NamedSyncCut.phaseOf 0 p2.names = .ok 2 := by
  obtain ⟨k1, h1, hk1⟩ := Cursor.namedSyncThreads_round {}
    (named := [0, 1, 2, 3]) (ctx := ctx) (p := k25Cursor 0) (layout := layout) (f := k25Frame 0)
    (s := dd410) (ss := [afterStmt]) (id := 0) (count := 32) (m := 0)
    rfl rfl (k25Cursor_rest 0) rfl dd410_syncOp rfl rfl (by decide) (by decide)
    (eval_responsible_rank 0) (eval_num_threads_per_rank 0) (by decide) (by decide) (by decide)
    rfl rfl
  rw [Cursor.namedHalf_even] at h1
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, hstep⟩ := hk1 vs
  refine ⟨p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, h2, hk2⟩ := hstep σ
  rw [Cursor.namedHalf_odd] at h2
  refine ⟨k2, h2, fun ws => ?_⟩
  obtain ⟨p2, hp2, htodo, -, -, -, -, -, hp0, -⟩ := hk2 ws
  exact ⟨p2, hp2, htodo, hp0⟩

/-- Closed witness of `Cursor.namedBarrierNext_readFree`. -/
theorem namedBarrierNext_readFree_witness :
    ((Cursor.start (k25Frame 0) [afterStmt]).namedBarrierNext dd410 0 0).ReadFree ctx.toContext := by
  apply Cursor.namedBarrierNext_readFree 0 0
  exact .cut (Cursor.site_syncThreads [] _) (fun _ _ _ h => by cases h) (fun _ _ h => by cases h)
    (.stmt rfl (fun f => by simp [stmtFx, stepFx, afterStmt, Expr.stepReads, Expr.evalReads]) .nil)

/-- Closed witness of `NamedSyncCut.namedEvent_eq_tileNamedBarrier` on non-zero `id = 3` with a
concrete 2-thread CTA roster `[thread0, thread1]`. -/
theorem namedEvent_eq_tileNamedBarrier_witness :
    ∃ bump wait cov,
      tileNamedBarrier cta 3 2 1 [thread0, thread1] thread0 = some (.barrier bump wait cov) ∧
      NamedSyncCut.namedEvent {} [0, 1, 2, 3] thread0 128 3 2 0 = .ok bump :=
  NamedSyncCut.namedEvent_eq_tileNamedBarrier {} [0, 1, 2, 3] 0 [thread0, thread1]
    (by decide) (by decide) (by decide) (by decide) rfl (by decide) (by simp [thread0])
    (fun a ha => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · exact ⟨0, 0, rfl⟩
      · exact ⟨0, 1, rfl⟩)

/-! ## 2. Must-fail refusal checks -/

/-- Undeclared `barrier_id = 4 ∉ [0, 1, 2, 3]` is refused. -/
example :
    (k25Cursor 4).resolveCutWithNamed {} [0, 1, 2, 3] dd410 thread layout =
      .error "named sync_threads barrier_id is not declared" := by
  rw [dd410, Cursor.resolveCutWithNamed_named, ← dd410]
  simp only [Cursor.resolveNamedBarrier, dd410_syncOp, bind, Except.bind, pure, Except.pure,
    k25Cursor, Cursor.start, Cursor.frame, Params.valueNames, Params.attributeBase, List.isEmpty,
    ↓reduceIte, eval_responsible_rank, eval_num_threads_per_rank]
  have h4 : (0 : Int) ≤ (4 : Nat) := by decide
  have h32 : (0 : Int) < 32 := by decide
  simp only [h4, h32, ↓reduceIte, Int.toNat_natCast]
  have hthr : SyncCut.threadsOf (k25Frame 4).names = .ok 128 := rfl
  have hph : NamedSyncCut.phaseOf 4 (k25Frame 4).names = .ok 0 := rfl
  rw [hthr, hph]
  simp only [show Int.toNat 32 = 32 from rfl]
  rw [show thread = .thread cta 0 5 from rfl,
    NamedSyncCut.namedEvent_not_in_named {} [0, 1, 2, 3] cta 0 5 128 4 32 0 (by decide)]

/-- Zero `arrive_count = 0` is refused. -/
example :
    (Cursor.start { k25Frame 0 with names := [(SyncCut.threadsName, .integer 128),
        (`responsible_rank, .integer 0), (`num_threads_per_rank, .integer 0)] }
      []).resolveCutWithNamed {} [0, 1, 2, 3] dd410 thread layout =
      .error "named sync_threads needs a positive arrive_count" := by
  rw [dd410, Cursor.resolveCutWithNamed_named, ← dd410]
  simp only [Cursor.resolveNamedBarrier, dd410_syncOp, bind, Except.bind, pure, Except.pure,
    Cursor.start, Cursor.frame, Params.valueNames, Params.attributeBase, List.isEmpty, ↓reduceIte]
  have hid : Expr.eval
      { memory := .single default
        names := [(SyncCut.threadsName, .integer 128), (`responsible_rank, .integer 0),
          (`num_threads_per_rank, .integer 0)]
        fixed := [], floats := none } (.ident `responsible_rank) = .ok (.integer 0) := by
    simp only [Expr.eval, SyncCut.threadsName]; rfl
  have hcnt : Expr.eval
      { memory := .single default
        names := [(SyncCut.threadsName, .integer 128), (`responsible_rank, .integer 0),
          (`num_threads_per_rank, .integer 0)]
        fixed := [], floats := none } (.ident `num_threads_per_rank) = .ok (.integer 0) := by
    simp only [Expr.eval, SyncCut.threadsName]; rfl
  simp only [k25Frame, hid, hcnt]
  rfl

/-- `arrive_count = 256 > 128 = threads` is refused. -/
example :
    (Cursor.start { k25Frame 0 with names := [(SyncCut.threadsName, .integer 128),
        (`responsible_rank, .integer 0), (`num_threads_per_rank, .integer 256)] }
      []).resolveCutWithNamed {} [0, 1, 2, 3] dd410 thread layout =
      .error "named sync_threads arrive_count exceeds block threads" := by
  rw [dd410, Cursor.resolveCutWithNamed_named, ← dd410]
  simp only [Cursor.resolveNamedBarrier, dd410_syncOp, bind, Except.bind, pure, Except.pure,
    Cursor.start, Cursor.frame, Params.valueNames, Params.attributeBase, List.isEmpty, ↓reduceIte]
  have hid : Expr.eval
      { memory := .single default
        names := [(SyncCut.threadsName, .integer 128), (`responsible_rank, .integer 0),
          (`num_threads_per_rank, .integer 256)]
        fixed := [], floats := none } (.ident `responsible_rank) = .ok (.integer 0) := by
    simp only [Expr.eval, SyncCut.threadsName]; rfl
  have hcnt : Expr.eval
      { memory := .single default
        names := [(SyncCut.threadsName, .integer 128), (`responsible_rank, .integer 0),
          (`num_threads_per_rank, .integer 256)]
        fixed := [], floats := none } (.ident `num_threads_per_rank) = .ok (.integer 256) := by
    simp only [Expr.eval, SyncCut.threadsName]; rfl
  simp only [k25Frame, hid, hcnt]
  have h0 : (0 : Int) ≤ 0 := by decide
  have h256 : (0 : Int) < 256 := by decide
  simp only [h0, h256, ↓reduceIte]
  have hthr : SyncCut.threadsOf [(SyncCut.threadsName, .integer 128),
      (`responsible_rank, .integer 0), (`num_threads_per_rank, .integer 256)] = .ok 128 := rfl
  have hph : NamedSyncCut.phaseOf 0 [(SyncCut.threadsName, .integer 128),
      (`responsible_rank, .integer 0), (`num_threads_per_rank, .integer 256)] = .ok 0 := rfl
  have hev : NamedSyncCut.namedEvent {} [0, 1, 2, 3] thread 128 0 256 0 =
      .error "named sync_threads arrive_count exceeds block threads" :=
    NamedSyncCut.namedEvent_count_gt_threads {} [0, 1, 2, 3] cta 0 5 128 0 256 0
      (by decide) (by decide)
  rw [hthr]
  simp only [show Int.toNat 0 = 0 from rfl, show Int.toNat 256 = 256 from rfl]
  rw [hph]
  dsimp only
  rw [hev]

/-- Non-thread issuer (`.cta cta`) is refused. -/
example :
    (k25Cursor 0).resolveCutWithNamed {} [0, 1, 2, 3] dd410 (.cta cta) layout =
      .error "named sync_threads needs a thread agent" := by
  rw [dd410, Cursor.resolveCutWithNamed_named, ← dd410]
  simp only [Cursor.resolveNamedBarrier, dd410_syncOp, bind, Except.bind, pure, Except.pure,
    k25Cursor, Cursor.start, Cursor.frame, Params.valueNames, Params.attributeBase, List.isEmpty,
    ↓reduceIte, eval_responsible_rank, eval_num_threads_per_rank]
  have h0 : (0 : Int) ≤ (0 : Nat) := by decide
  have h32 : (0 : Int) < 32 := by decide
  simp only [h0, h32, ↓reduceIte, Int.toNat_natCast]
  have hthr : SyncCut.threadsOf (k25Frame 0).names = .ok 128 := rfl
  have hph : NamedSyncCut.phaseOf 0 (k25Frame 0).names = .ok 0 := rfl
  rw [hthr, hph]
  simp only [show Int.toNat 32 = 32 from rfl]
  rw [NamedSyncCut.namedEvent_nonThread {} [0, 1, 2, 3]
    (a := .cta cta) (fun _ _ _ h => by cases h) 128 0 32 0]

/-- Missing `SyncCut.threadsName` binding is refused. -/
example :
    (Cursor.start { k25Frame 0 with names := [(`responsible_rank, .integer 0),
        (`num_threads_per_rank, .integer 32)] }
      []).resolveCutWithNamed {} [0, 1, 2, 3] dd410 thread layout =
      .error "sync_threads needs the block thread count" := by
  rw [dd410, Cursor.resolveCutWithNamed_named, ← dd410]
  simp only [Cursor.resolveNamedBarrier, dd410_syncOp, bind, Except.bind, pure, Except.pure,
    Cursor.start, Cursor.frame, Params.valueNames, Params.attributeBase, List.isEmpty, ↓reduceIte]
  have hid : Expr.eval
      { memory := .single default
        names := [(`responsible_rank, .integer 0), (`num_threads_per_rank, .integer 32)]
        fixed := [], floats := none } (.ident `responsible_rank) = .ok (.integer 0) := by
    simp only [Expr.eval]; rfl
  have hcnt : Expr.eval
      { memory := .single default
        names := [(`responsible_rank, .integer 0), (`num_threads_per_rank, .integer 32)]
        fixed := [], floats := none } (.ident `num_threads_per_rank) = .ok (.integer 32) := by
    simp only [Expr.eval]; rfl
  simp only [k25Frame, hid, hcnt]
  rfl

/-- Unbound `responsible_rank` in `T.sync_threads(responsible_rank, num_threads_per_rank)` is refused. -/
example :
    ∃ msg, (Cursor.start { k25Frame 0 with names := [(SyncCut.threadsName, .integer 128),
        (`num_threads_per_rank, .integer 32)] }
      []).resolveCutWithNamed {} [0, 1, 2, 3] dd410 thread layout = .error msg := by
  rw [dd410, Cursor.resolveCutWithNamed_named, ← dd410]
  simp only [Cursor.resolveNamedBarrier, dd410_syncOp, bind, Except.bind, pure, Except.pure,
    Cursor.start, Cursor.frame, Params.valueNames, Params.attributeBase, List.isEmpty, ↓reduceIte]
  have hid : Expr.eval
      { memory := .single default
        names := [(SyncCut.threadsName, .integer 128), (`num_threads_per_rank, .integer 32)]
        fixed := [], floats := none } (.ident `responsible_rank) =
      .error s!"unbound name {`responsible_rank}" := by
    simp only [Expr.eval, SyncCut.threadsName]; rfl
  refine ⟨s!"unbound name {`responsible_rank}", ?_⟩
  simp only [k25Frame, hid]

/-- Untouched `Cursor.resolveCut` still refuses named `T.sync_threads` (DL-110 preserved). -/
example :
    (k25Cursor 0).resolveCut dd410 thread layout =
      .error "named sync_threads has no signed reading" :=
  Cursor.resolveCut_namedSync _ _ _ _ _

/-- Arrival and return events of a named barrier call are distinct. -/
example :
    NamedSyncCut.half [0, 1, 2, 3] cta 128 0 32 0 ≠
      NamedSyncCut.half [0, 1, 2, 3] cta 128 0 32 1 := by decide

end VeriTile.Tests.TileLangScaleNamedSyncCut

/-! ## 3. Trust assumptions and axiom hygiene pins -/

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id1_tileScale:
  sync_threads_group_barrier (semantic source)
  tilescale_barrier_orders_memory (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id1_tileScale

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_closed

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_k25_id0:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_k25_id0

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_aliases_named_id0:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_aliases_named_id0

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_ne_named_id3:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_ne_named_id3

/--
info: Trust assumptions used by VeriTile.Tests.TileLangScaleNamedSyncCut.resolveNamedBarrier_k25_spec:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileLangScaleNamedSyncCut.resolveNamedBarrier_k25_spec

#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_k25_id0
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_aliases_named_id0
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_ne_named_id3
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.k28_block_phase_eq_6
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.resolveNamedBarrier_k25_spec
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_tileScale
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id1_tileScale
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.dd410_round_id0_closed
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.namedBarrierNext_readFree_witness
#axiomsClean VeriTile.Tests.TileLangScaleNamedSyncCut.namedEvent_eq_tileNamedBarrier_witness
