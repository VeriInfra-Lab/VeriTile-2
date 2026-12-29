import VeriTile.TileLang.Scale.BlockSendScoped
import bench.tilelang.moe.all_to_all_single_2d.Kernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Tests for `#2596` follow-up (`VeriTile.TileLang.Scale.BlockSendScoped`, DL-89):

1. Instantiates `BlockSend.prepare_localPart_scoped`, `BlockSend.prepare_cursor_sound`, and
   `BlockSend.prepareCursor_cursor_sound` directly on the verbatim D1 `sendProgram`
   (`VeriTile.Bench.TileScaleAllToAllSingle2D.sendProgram`) specialized with
   `WORLD_SIZE=2, MAX_M=2, HIDDEN_DIM=2, NUM_SM=2, THREADS=2`, for every concrete
   `rank ∈ {0, 1}`, `bx ∈ {0, 1}`, `tx ∈ {0, 1}` and symbolic `σ : DistState` (`σ.numRanks = 2`),
   discharging both `s.localPart.rest = []` and `Expr.Scoped s.worker.agent s.localPart.names`
   without `open private` or a hand-written frame.
2. Negative controls:
   - Mismatched `numRanks` (`σ.numRanks = 1` with `world = 2`) refuses `BlockSend.prepare` and
     `BlockSend.prepareCursor` with `"ScaleArgs.numRanks differs from DistState.numRanks"`.
   - Unscoped hand-crafted `BlockSend` binding another thread's `.local` cell is NOT
     `Expr.Scoped s.worker.agent s.localPart.names`, showing `Expr.Scoped` is non-vacuous.
   - Mismatched `HIDDEN_DIM = 3` (`THREADS = 2`) refuses `BlockSend.prepare` with
     `"expected one put lane per thread"`.
3. Audits axioms (`#axiomsClean`) and trust assumptions (`#print_trust_assumptions`). -/

namespace VeriTile.Tests.TileScaleBlockSendScoped
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.Cursor (BlockSend)
open VeriTile.Bench.TileScaleAllToAllSingle2D (sendProgram isSymm)

/-! ## 1. Verbatim D1 `sendProgram` specialization and real `BlockSend.prepareCursor` admission -/

/-- Concrete specialization of the verbatim D1 `sendProgram` (`WORLD_SIZE=2, MAX_M=2,
`HIDDEN_DIM=width, NUM_SM=2, THREADS=2`). -/
def spec (width : Nat := 2) : Except String Program :=
  sendProgram.bind [(`WORLD_SIZE, .integer 2), (`MAX_M, .integer 2),
    (`HIDDEN_DIM, .integer width), (`NUM_SM, .integer 2), (`THREADS, .integer 2)]

/-- Minimal `DistState` stub with `numRanks = n` (used only to evaluate `prepare` / `prepareCursor`,
then lifted to every symbolic `σ : DistState` with `σ.numRanks = n` via `*_numRanks_congr`). -/
def stubState (n : Nat := 2) : DistState :=
  { DistState.single default with numRanks := n }

private theorem ok_of_isOk {α : Type} {x : Except String α} (h : x.isOk = Bool.true) :
    ∃ v, x = .ok v := by
  cases hx : x with
  | error e => simp [hx, Except.isOk, Except.toBool] at h
  | ok v => exact ⟨v, rfl⟩

private theorem spec2_isOk : (spec 2).isOk = Bool.true := by
  decide +kernel

/-- The verbatim D1 `sendProgram` specializes cleanly at `width = 2`. -/
theorem spec2_ok : ∃ p, spec 2 = .ok p :=
  ok_of_isOk spec2_isOk

private theorem spec3_isOk : (spec 3).isOk = Bool.true := by
  decide +kernel

/-- Helper: `BlockSend.prepareCursor` succeeds on the real specialized `sendProgram` at
`(rank, bx, tx)` for `stubState 2`. -/
private def d1PrepareCursorStub (rank bx tx : Nat) : Except String (ScaleArgs × Cursor) := do
  let p ← spec 2
  BlockSend.prepareCursor p rank 2 bx tx isSymm Ops.supportConservative (stubState 2)

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1800000 in
private theorem d1PrepareCursorStub_isOk (rank bx tx : Fin 2) :
    (d1PrepareCursorStub rank.val bx.val tx.val).isOk = Bool.true := by
  fin_cases rank <;> fin_cases bx <;> fin_cases tx <;> decide +kernel

/-- **D1 verbatim `sendProgram` end-to-end `BlockSend.cursor_sound` (symbolic in `σ`)**:
for every `rank, bx, tx ∈ {0, 1}` and every `σ : DistState` with `σ.numRanks = 2`,
the real `BlockSend.prepare` / `BlockSend.prepareCursor` on the real specialized `sendProgram`
succeeds, satisfies `s.localPart.rest = []` and `Expr.Scoped s.worker.agent s.localPart.names`,
and discharges `((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound`
for every `pc`. -/
theorem d1_sendProgram_cursor_sound (rank bx tx : Fin 2) (σ : DistState) (hσ : σ.numRanks = 2) :
    ∃ p s a initial,
      spec 2 = .ok p ∧
      BlockSend.prepare p rank.val 2 bx.val tx.val isSymm Ops.supportConservative σ = .ok s ∧
      BlockSend.prepareCursor p rank.val 2 bx.val tx.val isSymm Ops.supportConservative σ = .ok (a, initial) ∧
      s.args = a ∧
      s.localPart.rest = [] ∧
      s.toCursor (.ok none) = .ok initial ∧
      Expr.Scoped s.worker.agent s.localPart.names ∧
      (∀ pc, ((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound) := by
  obtain ⟨⟨a, initial⟩, hok⟩ := ok_of_isOk (d1PrepareCursorStub_isOk rank bx tx)
  unfold d1PrepareCursorStub at hok
  cases hp : spec 2 with
  | error e => simp [hp, bind, Except.bind] at hok
  | ok p =>
    simp only [hp, bind, Except.bind] at hok
    have hpc : BlockSend.prepareCursor p rank.val 2 bx.val tx.val isSymm Ops.supportConservative σ =
        .ok (a, initial) := by
      rw [BlockSend.prepareCursor_numRanks_congr p rank.val 2 bx.val tx.val isSymm
        Ops.supportConservative (σ₂ := stubState 2) hσ]
      exact hok
    obtain ⟨s, hprep, hargs, hrest, hinit, hscoped, hsound⟩ :=
      BlockSend.prepareCursor_cursor_sound hpc
    exact ⟨p, s, a, initial, rfl, hprep, hpc, hargs, hrest, hinit, hscoped, hsound⟩

/-- Direct instantiation for `rank = 0, world = 2, bx = 1, tx = 0` on arbitrary `σ` (`σ.numRanks = 2`). -/
theorem d1_sendProgram_rank0_bx1_tx0 (σ : DistState) (hσ : σ.numRanks = 2) :
    ∃ p s,
      spec 2 = .ok p ∧
      BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative σ = .ok s ∧
      Expr.Scoped s.worker.agent s.localPart.names ∧
      (∀ pc, ((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound) := by
  obtain ⟨p, s, _, _, hp, hprep, -, -, -, -, hscoped, hsound⟩ :=
    d1_sendProgram_cursor_sound ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩ σ hσ
  exact ⟨p, s, hp, hprep, hscoped, hsound⟩

/-- Direct instantiation for `rank = 0, world = 2, bx = 1, tx = 1` on arbitrary `σ` (`σ.numRanks = 2`). -/
theorem d1_sendProgram_rank0_bx1_tx1 (σ : DistState) (hσ : σ.numRanks = 2) :
    ∃ p s,
      spec 2 = .ok p ∧
      BlockSend.prepare p 0 2 1 1 isSymm Ops.supportConservative σ = .ok s ∧
      Expr.Scoped s.worker.agent s.localPart.names ∧
      (∀ pc, ((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound) := by
  obtain ⟨p, s, _, _, hp, hprep, -, -, -, -, hscoped, hsound⟩ :=
    d1_sendProgram_cursor_sound ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ σ hσ
  exact ⟨p, s, hp, hprep, hscoped, hsound⟩

/-! ## 2. Negative controls -/

private def refusalMsg {α : Type} : Except String α → Option String
  | .error msg => some msg
  | .ok _ => none

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1800000 in
private theorem neg_numRanks_stub :
    refusalMsg (do
      let p ← spec 2
      BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative (stubState 1)) =
      some "ScaleArgs.numRanks differs from DistState.numRanks" := by
  decide +kernel

/-- Negative control 1: mismatched `σ.numRanks = 1` (with `world = 2`) refuses `BlockSend.prepare`
with `"ScaleArgs.numRanks differs from DistState.numRanks"`, for every `σ` with `σ.numRanks = 1`. -/
theorem neg_mismatched_numRanks (σ : DistState) (hσ : σ.numRanks = 1) :
    ∃ p, spec 2 = .ok p ∧
      BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative σ =
        .error "ScaleArgs.numRanks differs from DistState.numRanks" := by
  have h := neg_numRanks_stub
  cases hp : spec 2 with
  | error e =>
    obtain ⟨p, hp'⟩ := spec2_ok
    rw [hp] at hp'; cases hp'
  | ok p =>
    simp only [hp, bind, Except.bind] at h
    refine ⟨p, rfl, ?_⟩
    rw [BlockSend.prepare_numRanks_congr p 0 2 1 0 isSymm Ops.supportConservative
      (σ₂ := stubState 1) hσ]
    cases hprep : BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative (stubState 1) with
    | ok s => simp [hprep, refusalMsg] at h
    | error msg =>
      simp only [hprep, refusalMsg, Option.some.injEq] at h
      subst h
      rfl

/-- Hand-crafted `BlockSend` whose worker is thread `0` of CTA `⟨0, [1]⟩` while `localPart.names`
contains a `.local` region belonging to thread `1` of the same CTA. -/
def unscopedBlockSend : BlockSend where
  args := {
    rank := 0
    numRanks := 2
    cta := ⟨0, [1]⟩
    grid := [2]
    binders := [`bx]
    threads := [2, 1, 1]
    threadCoord := [0, 0, 0]
    symmetric := isSymm
    support := Ops.supportConservative
  }
  localPart := {
    names := [(`foreign, .region ⟨⟨.local ⟨0, [1]⟩ 1, ⟨"foreign"⟩, 0⟩,
      Expr.denseAxes [1], .int, Bool.false⟩)]
    fixed := []
    floats := none
    todo := []
  }
  src := .integer 0
  dst := .integer 0
  width := 2
  flag := .integer 0

/-- Negative control 2: `Expr.Scoped` is non-vacuous — a hand-crafted `BlockSend` containing
another thread's `.local` region is NOT `Expr.Scoped s.worker.agent s.localPart.names`. -/
theorem neg_unscoped_blockSend_not_scoped :
    ¬ Expr.Scoped unscopedBlockSend.worker.agent unscopedBlockSend.localPart.names := by
  intro h
  have hvis := h `foreign
    ⟨⟨.local ⟨0, [1]⟩ 1, ⟨"foreign"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    (by simp [unscopedBlockSend])
  have hnot : ¬ ViewName.Visible unscopedBlockSend.worker.agent
      ⟨.local ⟨0, [1]⟩ 1, ⟨"foreign"⟩, 0⟩ := by
    decide
  exact hnot hvis

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1800000 in
private theorem neg_width3_stub :
    refusalMsg (do
      let p ← spec 3
      BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative (stubState 2)) =
      some "expected one put lane per thread" := by
  decide +kernel

/-- Negative control 3: `HIDDEN_DIM = 3` with `THREADS = 2` refuses `BlockSend.prepare` with
`"expected one put lane per thread"`, for every `σ` with `σ.numRanks = 2`. -/
theorem neg_width3_refused (σ : DistState) (hσ : σ.numRanks = 2) :
    ∃ p, spec 3 = .ok p ∧
      BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative σ =
        .error "expected one put lane per thread" := by
  have h := neg_width3_stub
  cases hp : spec 3 with
  | error e =>
    obtain ⟨p, hp'⟩ := ok_of_isOk spec3_isOk
    rw [hp] at hp'; cases hp'
  | ok p =>
    simp only [hp, bind, Except.bind] at h
    refine ⟨p, rfl, ?_⟩
    rw [BlockSend.prepare_numRanks_congr p 0 2 1 0 isSymm Ops.supportConservative
      (σ₂ := stubState 2) hσ]
    cases hprep : BlockSend.prepare p 0 2 1 0 isSymm Ops.supportConservative (stubState 2) with
    | ok s => simp [hprep, refusalMsg] at h
    | error msg =>
      simp only [hprep, refusalMsg, Option.some.injEq] at h
      subst h
      rfl

/-! ## 3. Axiom and trust-assumption audit -/

#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.spec2_ok
#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.d1_sendProgram_cursor_sound
#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.d1_sendProgram_rank0_bx1_tx0
#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.d1_sendProgram_rank0_bx1_tx1
#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.neg_mismatched_numRanks
#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.neg_unscoped_blockSend_not_scoped
#axiomsClean VeriTile.Tests.TileScaleBlockSendScoped.neg_width3_refused

/--
info: Trust assumptions used by BlockSend.prepare_localPart_scoped:
  none
-/
#guard_msgs in #print_trust_assumptions BlockSend.prepare_localPart_scoped

/--
info: Trust assumptions used by BlockSend.prepare_cursor_sound:
  none
-/
#guard_msgs in #print_trust_assumptions BlockSend.prepare_cursor_sound

/--
info: Trust assumptions used by BlockSend.prepareCursor_cursor_sound:
  none
-/
#guard_msgs in #print_trust_assumptions BlockSend.prepareCursor_cursor_sound

/--
info: Trust assumptions used by d1_sendProgram_cursor_sound:
  none
-/
#guard_msgs in #print_trust_assumptions d1_sendProgram_cursor_sound

end VeriTile.Tests.TileScaleBlockSendScoped
