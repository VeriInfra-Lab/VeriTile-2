import VeriTile.TileLang.Scale.CursorMetaWorker
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.tilelang.moe.all_to_all_single_2d.CursorMeta
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Thread-worker instantiations of the `CursorMetaWorker` metatheorems
(`Cursor.program_frame`, `Nested.program_frame`, `Unroll.program_frame`, `Cursor.cutAfter_frame`,
`program_workRuns`, `program_validWork`, `program_readFree`, and the worker-generalized step-2.4
theorems) on concrete thread workers (`Worker` with `some (warp, lane)`), plus the D1
`afterBarrier` `Nested.program_frame` & scoped-names witness over the verbatim `sendProgram`
quotation (`bench.tilelang.moe.all_to_all_single_2d.CursorMeta`). -/

namespace TileScaleCursorMetaWorkerTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleAllToAllSingle2D.CursorMetaWitness
  (barrierAndStore barrier flagStore barrierAndStore_eq signals)

/-! ## Concrete thread-worker fixtures -/

private def cta : Cta := ⟨0, [0]⟩

private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }

/-- Thread 0 (warp 0, lane 0) of CTA 0 on rank 0. -/
private def w0 : Worker := ⟨ctx, some (0, 0)⟩

/-- Thread 1 (warp 0, lane 1) of CTA 0 on rank 0. -/
private def w1 : Worker := ⟨ctx, some (0, 1)⟩

private noncomputable def defaultLib : Ops.Library :=
  Ops.libraryAt ctx.mode ctx.support ctx.rounding

private theorem w0_allocsScoped : AllocsScoped w0 := by
  simp [AllocsScoped, w0, ctx]

private theorem w1_allocsScoped : AllocsScoped w1 := by
  simp [AllocsScoped, w1, ctx]

private theorem w0_contractsSound : ContractsSoundAt w0 defaultLib :=
  contractsSoundAt_libraryAt w0

private theorem w1_contractsSound : ContractsSoundAt w1 defaultLib :=
  contractsSoundAt_libraryAt w1

private def d1Flag : Addr := ⟨.global 0, ⟨"sync_flags"⟩, 0⟩
private def d1PeerFlag : Addr := ⟨.global 1, ⟨"sync_flags"⟩, 0⟩
private def d1Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def localRes0 : Addr := ⟨.local cta 0, ⟨"res"⟩, 0⟩
private def localRes1 : Addr := ⟨.local cta 1, ⟨"res"⟩, 0⟩

/-! ## 1. Concrete thread-worker instantiations (`Cursor.program`, `cutAfter`, `pending`) -/

private def incSite : Statement :=
  .invoke `T.atom_add [.pos (.index `sync_flags [.atIndex (.integer 0)]), .pos (.integer 1)]

private def assignLocal : Statement :=
  .assign (.variable `k) (.integer 1)

private def threadFrame0 : Expr.Frame :=
  { memory := .single default,
    names := [(`i, .integer 0), (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

/-- A thread-0 cursor with a pending thread-local `LocalWord` write-back, a read-free scalar
local statement, and a declared `T.atom_add` cut. CTA `Context` refuses any `pending = some _`;
only a thread `Worker` with `some (warp, lane)` can execute this segment. -/
private def pendingCursor : Cursor :=
  { Cursor.start threadFrame0 [assignLocal, incSite] signals with
    pending := some ⟨localRes0, 7⟩ }

theorem threadFrame0_scoped : Expr.Scoped w0.agent pendingCursor.names := by
  intro n r hm
  simp only [pendingCursor, Cursor.start, threadFrame0, List.mem_cons, Prod.mk.injEq,
    reduceCtorEq, and_false, false_or, List.not_mem_nil, or_false] at hm
  obtain ⟨-, hr⟩ := hm
  cases hr
  rw [ViewName.visible_iff_accessible]
  simp [Accessible, w0, Worker.agent, d1Flag]

private theorem assignLocal_reads (f : Expr.Frame) :
    (stmtFx w0 assignLocal defaultLib).reads f = ∅ := by
  simp [assignLocal, stmtFx, stepFx, Expr.stepReads, Expr.evalReads]

theorem pendingCursor_readFreeW : Cursor.ReadFreeW w0 defaultLib pendingCursor := by
  refine .stmt (by rfl') assignLocal_reads (.cut (by rfl') (fun _ _ _ h => by cases h)
    (fun _ _ h => by cases h) .nil)

theorem pendingCursor_after (σ : DistState) :
    pendingCursor.after w0 σ defaultLib =
      .ok { memory := σ.putCell localRes0 (.of .nat 7),
            names := (`k, .integer 1) :: threadFrame0.names,
            fixed := threadFrame0.fixed, floats := none } := by
  rfl'

theorem pendingCursor_segment_run (σ : DistState) :
    ((Cursor.program w0 d1Layout defaultLib).segment (.ok pendingCursor)).run σ =
      some (σ.putCell localRes0 (.of .nat 7)) := by
  rfl'

/-- Concrete thread-worker instantiation of `Cursor.next_frameW`, `Cursor.next_workRunsW`,
`Cursor.next_validWorkW`, and `Cursor.next_readFreeW` (all four step-2.4 families on a thread
worker `w0` with a pending `LocalWord`). -/
theorem thread_pending_next_all_four {σ τ : DistState}
    (hl : DistState.SameLocal w0.agent σ τ) :
    (∀ q, q ∉ (pendingCursor.segment w0).writes σ →
      (σ.putCell localRes0 (.of .nat 7)).cell q = σ.cell q) ∧
    pendingCursor.next w0 τ = pendingCursor.next w0 σ ∧
    Cursor.ValidWorkW w0 pendingCursor ∧
    (pendingCursor.segment w0).reads σ = ∅ := by
  have hrf := Cursor.next_readFreeW w0_allocsScoped pendingCursor_readFreeW
  have hag : DistState.AgreesOn ((pendingCursor.segment w0).reads σ) σ τ := by
    rw [hrf.1 σ]; intro _ h; simp at h
  have hfr := Cursor.next_frameW w0_allocsScoped (pendingCursor_after σ) hag hl
  have hnxt : pendingCursor.next w0 σ =
      .ok (some (incSite,
        Cursor.start
          { memory := σ.putCell localRes0 (.of .nat 7),
            names := (`k, .integer 1) :: threadFrame0.names,
            fixed := threadFrame0.fixed, floats := none }
          [] signals)) := by rfl'
  have hvw := Cursor.next_validWorkW hnxt
  have _hwr := Cursor.next_workRunsW hnxt
  exact ⟨hfr.1, hfr.2.2.2.2, hvw.1, hrf.1 σ⟩

/-- Concrete thread-worker instantiation of `Cursor.program_frame` with a pending `LocalWord`
write-back. -/
theorem thread_pending_cursor_program_frame {σ τ : DistState}
    (hag : DistState.AgreesOn
      (((Cursor.program w0 d1Layout defaultLib).segment (.ok pendingCursor)).reads σ) σ τ)
    (hl : DistState.SameLocal w0.agent σ τ) :
    (∀ q, q ∉ ((Cursor.program w0 d1Layout defaultLib).segment (.ok pendingCursor)).writes σ →
      (σ.putCell localRes0 (.of .nat 7)).cell q = σ.cell q) ∧
    (Cursor.program w0 d1Layout defaultLib).next (.ok pendingCursor) τ =
      (Cursor.program w0 d1Layout defaultLib).next (.ok pendingCursor) σ := by
  have hf := Cursor.program_frame w0_contractsSound w0_allocsScoped threadFrame0_scoped
    (pendingCursor_segment_run σ) hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-- Concrete thread-worker instantiation of `Cursor.cutAfter_frame`. -/
theorem thread_pending_cutAfter_frame {σ τ : DistState}
    (hag : DistState.AgreesOn ((pendingCursor.segment w0 defaultLib).reads σ) σ τ)
    (hl : DistState.SameLocal w0.agent σ τ) :
    ∃ n, pendingCursor.cutAfter w0 d1Layout
      { memory := σ.putCell localRes0 (.of .nat 7),
        names := (`k, .integer 1) :: threadFrame0.names,
        fixed := threadFrame0.fixed, floats := none } = .ok n ∧
      ∃ υ, pendingCursor.after w0 τ defaultLib =
        .ok { memory := υ, names := (`k, .integer 1) :: threadFrame0.names,
              fixed := threadFrame0.fixed, floats := none } ∧
        pendingCursor.cutAfter w0 d1Layout
          { memory := υ, names := (`k, .integer 1) :: threadFrame0.names,
            fixed := threadFrame0.fixed, floats := none } = .ok n := by
  have hcut : ∃ n, pendingCursor.cutAfter w0 d1Layout
      { memory := σ.putCell localRes0 (.of .nat 7),
        names := (`k, .integer 1) :: threadFrame0.names,
        fixed := threadFrame0.fixed, floats := none } = .ok n := ⟨_, by rfl'⟩
  obtain ⟨n, hn⟩ := hcut
  have hf := Cursor.cutAfter_frame w0_contractsSound w0_allocsScoped
    (pendingCursor_after σ) hn hag hl
  obtain ⟨υ, hυ, -, -, hcn⟩ := hf.2.2.2
  exact ⟨n, hn, υ, hυ, hcn⟩

/-- Concrete thread-worker instantiation of `Cursor.program_workRuns`. -/
theorem thread_pending_program_workRuns (σ : DistState) :
    ∃ f, (pendingCursor.effect w0 defaultLib).run (pendingCursor.frame σ) = .ok f ∧
      f.memory = σ.putCell localRes0 (.of .nat 7) ∧
      Cursor.WorkRunsW w0 defaultLib pendingCursor σ f ∧
      pendingCursor.cutAfter w0 d1Layout f =
        .ok ((Cursor.program w0 d1Layout defaultLib).next (.ok pendingCursor) σ) :=
  Cursor.program_workRuns (pendingCursor_segment_run σ)

/-- Concrete thread-worker instantiation of `Cursor.program_validWork`. -/
theorem thread_pending_program_validWork (σ : DistState) :
    Cursor.ValidWorkW w0 pendingCursor ∧
      Within w0 σ (σ.putCell localRes0 (.of .nat 7)) ∧
      Cursor.Conts (fun q' => Expr.Scoped w0.agent q'.names)
        ((Cursor.program w0 d1Layout defaultLib).next (.ok pendingCursor) σ) := by
  obtain ⟨hv, f, -, hmem, -, hwithin, -, -, hcont⟩ :=
    Cursor.program_validWork w0_contractsSound w0_allocsScoped threadFrame0_scoped
      (pendingCursor_segment_run σ)
  exact ⟨hv, hwithin, hcont⟩

/-- Concrete thread-worker instantiation of `Cursor.program_readFree` (even with a pending
`LocalWord` write-back, the segment read footprint is empty and `next` depends only on
`SameLocal w0.agent`). -/
theorem thread_pending_program_readFree {σ τ : DistState}
    (hl : DistState.SameLocal w0.agent σ τ) :
    ((Cursor.program w0 d1Layout defaultLib).segment (.ok pendingCursor)).reads σ = ∅ ∧
    (Cursor.program w0 d1Layout defaultLib).next (.ok pendingCursor) τ =
      (Cursor.program w0 d1Layout defaultLib).next (.ok pendingCursor) σ := by
  have hrf := Cursor.program_readFree w0_contractsSound w0_allocsScoped (layout := d1Layout)
    pendingCursor_readFreeW
  exact ⟨hrf.1 σ, (hrf.2 hl (pendingCursor_segment_run σ)).1⟩

/-- Concrete thread-worker instantiations of `guardCut_validWorkW`, `guardCut_readFreeW`,
`guardCut_while_unfoldW`, `atomCut_validWorkW`, `atomCut_workRunsW`, and `atomCut_readFreeW`. -/
private def pollLoop : Statement :=
  .whileLoop (.binary .lt (.ident `i) (.index `sync_flags [.atIndex (.integer 0)]))
    [.update (.variable `i) .add (.integer 1)]

private def pollCursor : Cursor := Cursor.start threadFrame0 [] signals

theorem thread_guardCut_while_valid_and_unfold :
    ∃ n, pollCursor.guardCut pollLoop w0.agent d1Flag .int32 .plain = .ok n ∧
      Cursor.CutValid w0.agent d1Flag n ∧
      pollCursor.guardCut
        (.branch (.binary .lt (.ident `i) (.index `sync_flags [.atIndex (.integer 0)]))
          ([.update (.variable `i) .add (.integer 1)] ++ [pollLoop]) [])
        w0.agent d1Flag .int32 .plain = .ok n := by
  obtain ⟨n, hn⟩ : ∃ n, pollCursor.guardCut pollLoop w0.agent d1Flag .int32 .plain = .ok n :=
    ⟨_, by rfl'⟩
  exact ⟨n, hn, (Cursor.guardCut_validWorkW hn).2.1, Cursor.guardCut_while_unfoldW hn⟩

theorem thread_atomCut_valid_workRuns_readFree :
    ∃ n, pollCursor.atomCut incSite w0.agent d1Flag "gpu" "release" 1 = some n ∧
      Cursor.CutValid w0.agent d1Flag n ∧
      Cursor.Conts (Cursor.ReadFreeW w0 defaultLib) n := by
  obtain ⟨n, hn⟩ : ∃ n, pollCursor.atomCut incSite w0.agent d1Flag "gpu" "release" 1 = some n :=
    ⟨_, by rfl'⟩
  have hrf : Cursor.ReadFreeW w0 defaultLib pollCursor := .nil
  exact ⟨n, hn, (Cursor.atomCut_validWorkW hn).1, Cursor.atomCut_readFreeW hrf hn⟩

/-! ## 2. Concrete thread-worker instantiation of `Unroll.program` metatheorems -/

private def loopStSite : Statement :=
  .invoke `T.st [.pos (.index `sync_flags [.atIndex (.integer 0)]), .pos (.integer 1),
    .keyword `scope (.string "gpu"), .keyword `sem (.string "release")]

private def loopCursor : Cursor :=
  Cursor.start threadFrame0
    [.loop [`k] `T.serial [.pos (.integer 0), .pos (.integer 2)] [loopStSite]] signals

theorem loopCursor_scoped : Expr.Scoped w0.agent loopCursor.names :=
  threadFrame0_scoped

theorem loopCursor_segment_run (σ : DistState) :
    ((Unroll.program w0 d1Layout defaultLib).segment (.ok loopCursor)).run σ = some σ := by
  rfl'

/-- Concrete thread-worker instantiation of `Unroll.program_frame`. -/
theorem thread_unroll_program_frame {σ τ : DistState}
    (hag : DistState.AgreesOn
      (((Unroll.program w0 d1Layout defaultLib).segment (.ok loopCursor)).reads σ) σ τ)
    (hl : DistState.SameLocal w0.agent σ τ) :
    (∀ q, q ∉ ((Unroll.program w0 d1Layout defaultLib).segment (.ok loopCursor)).writes σ →
      σ.cell q = σ.cell q) ∧
    (Unroll.program w0 d1Layout defaultLib).next (.ok loopCursor) τ =
      (Unroll.program w0 d1Layout defaultLib).next (.ok loopCursor) σ := by
  have hf := Unroll.program_frame w0_contractsSound w0_allocsScoped loopCursor_scoped
    (loopCursor_segment_run σ) hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-- Concrete thread-worker instantiation of `Unroll.program_workRuns` and
`Unroll.program_validWork`. -/
theorem thread_unroll_program_workRuns_validWork (σ : DistState) :
    (∃ f r, (Unroll.walk w0 d1Layout loopCursor defaultLib).run (loopCursor.frame σ) = .ok (f, r) ∧
      f.memory = σ ∧
      Unroll.cutIn w0 d1Layout (Nested.resume loopCursor r) f =
        .ok ((Unroll.program w0 d1Layout defaultLib).next (.ok loopCursor) σ) ∧
      Cursor.Conts (fun q' => Expr.Scoped w0.agent q'.names)
        ((Unroll.program w0 d1Layout defaultLib).next (.ok loopCursor) σ)) := by
  obtain ⟨f, r, hwalk, hmem, -, -, hcut, -, hcont⟩ :=
    Unroll.program_validWork w0_contractsSound w0_allocsScoped loopCursor_scoped
      (loopCursor_segment_run σ)
  exact ⟨f, r, hwalk, hmem, hcut, hcont⟩

/-! ## 3. D1 `afterBarrier` `Nested.program_frame` & scoped-names witness -/

/-- D1 post-barrier input frame for thread `tx` on rank 0 sending to `tgt_rank = 1`,
with `(MemCut.ranksName, .integer 2)` declaring the world size. -/
def d1Input (tx : Nat) : Expr.Frame :=
  { memory := .single default,
    names := [(`tx, .integer tx), (`rank, .integer 0), (`tgt_rank, .integer 1),
      (MemCut.ranksName, .integer 2),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

/-- The D1 post-barrier cursor on the verbatim `flagStore` statement from `sendProgram`. -/
def d1AfterBarrier (tx : Nat) : Cursor :=
  Cursor.start (d1Input tx) [flagStore] signals

/-- **D1 witness (1): `Expr.Scoped` holds for BOTH `tx = 0` and `tx = 1`.**
Discharges the scoped-names premise of `Nested.program_sound_lib` and `Nested.program_frame`. -/
theorem d1_afterBarrier_scoped :
    Expr.Scoped w0.agent (d1Input 0).names ∧ Expr.Scoped w1.agent (d1Input 1).names := by
  constructor <;> (
    intro n r hm
    simp only [d1Input, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or,
      List.not_mem_nil, or_false] at hm
    obtain ⟨-, hr⟩ := hm
    cases hr
    rw [ViewName.visible_iff_accessible]
    simp [Accessible, w0, w1, Worker.agent, d1Flag])

private theorem d1_flagStore_reads {w : Worker} (hw : w.toContext = ctx) (f : Expr.Frame) :
    (stmtFx w flagStore defaultLib).reads f = ∅ := by
  obtain ⟨e, he⟩ : ∃ e, contractFor w.toContext f (.invoke `T.st
      [.pos (.index `sync_flags [.atIndex (.ident `rank)]), .pos (.integer 1),
       .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `tgt_rank)]) w.agent defaultLib = .error e := by
    rw [hw]
    exact ⟨_, by rfl'⟩
  simp only [flagStore, stmtFx, Fx.cond, Expr.evalReads, Set.union_empty, Set.empty_union]
  split
  · rename_i x _
    cases x with
    | boolean b =>
      cases b
      · simp [stmtsFx, Fx.ok]
      · simp only [if_true, stmtsFx, Fx.seq, stmtFx, invokeFx, he, Set.empty_union]
        split <;> rfl
    | _ => simp [Fx.fail]
  · rfl

theorem d1_afterBarrier_nestedReadFree {w : Worker} (hw : w.toContext = ctx) (tx : Nat) :
    Nested.NestedReadFreeW w defaultLib (d1AfterBarrier tx) := by
  refine .localBranch (by rfl') (fun f => by simp [Expr.evalReads])
    (d1_flagStore_reads hw) (.site (by rfl') .nil) .nil .nil

/-- **D1 witness (2): `tx = 0` takes the `then` branch of `flagStore` under `Nested.program`
and resolves `T.st` to the `.emitGroup` system-release store of `1` on peer `sync_flags[0]`
(rank 1).** -/
theorem d1_afterBarrier_tx0_resolveSt (σ : DistState) :
    ((Nested.program w0 d1Layout defaultLib).segment (.ok (d1AfterBarrier 0))).run σ = some σ ∧
    (match (Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ with
      | .emitGroup ⟨actor, .access .store dst (.atomic .sys .release), .store cell⟩ [] k =>
        some (actor, dst, cell, k [])
      | _ => none) =
      some (w0.agent, d1PeerFlag, .of .nat 1, .ok (Cursor.start (d1Input 0) [] signals)) := by
  exact ⟨by rfl', by rfl'⟩

/-- **`Nested.program_frame` & `Nested.program_readFree` instantiated on D1 `afterBarrier`
for `tx = 0`.** -/
theorem d1_afterBarrier_tx0_frame {σ τ : DistState}
    (hl : DistState.SameLocal w0.agent σ τ) :
    ((Nested.program w0 d1Layout defaultLib).segment (.ok (d1AfterBarrier 0))).reads σ = ∅ ∧
    (Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) τ =
      (Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ ∧
    Cursor.Conts (fun q' => Expr.Scoped w0.agent q'.names)
      ((Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ) := by
  have hrf := Nested.program_readFree w0_contractsSound w0_allocsScoped (layout := d1Layout)
    (d1_afterBarrier_nestedReadFree (w := w0) rfl 0)
  have hag : DistState.AgreesOn
      (((Nested.program w0 d1Layout defaultLib).segment (.ok (d1AfterBarrier 0))).reads σ) σ τ := by
    rw [hrf.1 σ]; intro _ h; simp at h
  have hfr := Nested.program_frame w0_contractsSound w0_allocsScoped d1_afterBarrier_scoped.1
    (d1_afterBarrier_tx0_resolveSt σ).1 hag hl
  obtain ⟨-, f, r, -, -, -, -, -, -, hcont⟩ :=
    Nested.program_validWork w0_contractsSound w0_allocsScoped d1_afterBarrier_scoped.1
      (d1_afterBarrier_tx0_resolveSt σ).1
  exact ⟨hrf.1 σ, hfr.2.2.2.2, hcont⟩

/-- **D1 witness (3): `tx = 1` takes the empty `else` branch of `flagStore` under
`Nested.program` and reaches `.finish`.** -/
theorem d1_afterBarrier_tx1_finish (σ : DistState) :
    ((Nested.program w1 d1Layout defaultLib).segment (.ok (d1AfterBarrier 1))).run σ = some σ ∧
    (Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) σ = .finish := by
  exact ⟨by rfl', by rfl'⟩

/-- **`Nested.program_frame` & `Nested.program_readFree` instantiated on D1 `afterBarrier`
for `tx = 1`.** -/
theorem d1_afterBarrier_tx1_frame {σ τ : DistState}
    (hl : DistState.SameLocal w1.agent σ τ) :
    ((Nested.program w1 d1Layout defaultLib).segment (.ok (d1AfterBarrier 1))).reads σ = ∅ ∧
    (Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) τ =
      (Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) σ := by
  have hrf := Nested.program_readFree w1_contractsSound w1_allocsScoped (layout := d1Layout)
    (d1_afterBarrier_nestedReadFree (w := w1) rfl 1)
  have hag : DistState.AgreesOn
      (((Nested.program w1 d1Layout defaultLib).segment (.ok (d1AfterBarrier 1))).reads σ) σ τ := by
    rw [hrf.1 σ]; intro _ h; simp at h
  have hfr := Nested.program_frame w1_contractsSound w1_allocsScoped d1_afterBarrier_scoped.2
    (d1_afterBarrier_tx1_finish σ).1 hag hl
  exact ⟨hrf.1 σ, hfr.2.2.2.2⟩

/-! ## 4. Negative controls -/

/-- D1 frame for `tx = 0` with `(MemCut.ranksName, .integer 2)` omitted. -/
private def d1InputNoRanks : Expr.Frame :=
  { memory := .single default,
    names := [(`tx, .integer 0), (`rank, .integer 0), (`tgt_rank, .integer 1),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

private def d1AfterBarrierNoRanks : Cursor :=
  Cursor.start d1InputNoRanks [flagStore] signals

/-- **Negative control (1):** omitting `(MemCut.ranksName, .integer 2)` causes `Nested.walk`
to refuse `T.st(..., dst_pe=tgt_rank)` with `"peer access needs the world size"` and blocks the
segment (`run = none`). -/
theorem d1_afterBarrier_noRanks_refused (σ : DistState) :
    ((Nested.walk w0 d1Layout d1AfterBarrierNoRanks defaultLib).run
        (d1AfterBarrierNoRanks.frame σ)).map Prod.snd =
      .error "peer access needs the world size" ∧
    ((Nested.program w0 d1Layout defaultLib).segment (.ok d1AfterBarrierNoRanks)).run σ = none := by
  exact ⟨by rfl', by rfl'⟩

/-- **Negative control (2):** binding a foreign thread's local region (`Space.local cta 1`)
in thread 0's names violates `Expr.Scoped w0.agent`. -/
theorem d1_foreign_local_not_scoped :
    ¬ Expr.Scoped w0.agent
      ((`scratch, .region ⟨localRes1, Expr.denseAxes [1], .int, Bool.false⟩) ::
        (d1Input 0).names) := by
  intro h
  have hv := h `scratch ⟨localRes1, Expr.denseAxes [1], .int, Bool.false⟩ List.mem_cons_self
  rw [ViewName.visible_iff_accessible] at hv
  simp [Accessible, w0, Worker.agent, localRes1, cta] at hv

/-- **Negative control (3):** a pending `LocalWord` in another thread's local space is refused
by `Cursor.program` (`"foreign atomic result cell"`, segment `run = none`). -/
theorem thread_foreign_pending_refused (σ : DistState) :
    let bad : Cursor := { Cursor.start threadFrame0 [assignLocal, incSite] signals with
      pending := some ⟨localRes1, 7⟩ }
    bad.after w0 σ defaultLib = .error "foreign atomic result cell" ∧
    ((Cursor.program w0 d1Layout defaultLib).segment (.ok bad)).run σ = none := by
  exact ⟨by rfl', by rfl'⟩

/-! ## Axiom cleanliness audit for every headline theorem -/

#axiomsClean TileScaleCursorMetaWorkerTests.threadFrame0_scoped
#axiomsClean TileScaleCursorMetaWorkerTests.pendingCursor_readFreeW
#axiomsClean TileScaleCursorMetaWorkerTests.thread_pending_next_all_four
#axiomsClean TileScaleCursorMetaWorkerTests.thread_pending_cursor_program_frame
#axiomsClean TileScaleCursorMetaWorkerTests.thread_pending_cutAfter_frame
#axiomsClean TileScaleCursorMetaWorkerTests.thread_pending_program_workRuns
#axiomsClean TileScaleCursorMetaWorkerTests.thread_pending_program_validWork
#axiomsClean TileScaleCursorMetaWorkerTests.thread_pending_program_readFree
#axiomsClean TileScaleCursorMetaWorkerTests.thread_guardCut_while_valid_and_unfold
#axiomsClean TileScaleCursorMetaWorkerTests.thread_atomCut_valid_workRuns_readFree
#axiomsClean TileScaleCursorMetaWorkerTests.thread_unroll_program_frame
#axiomsClean TileScaleCursorMetaWorkerTests.thread_unroll_program_workRuns_validWork
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_scoped
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_nestedReadFree
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_tx0_resolveSt
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_tx0_frame
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_tx1_finish
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_tx1_frame
#axiomsClean TileScaleCursorMetaWorkerTests.d1_afterBarrier_noRanks_refused
#axiomsClean TileScaleCursorMetaWorkerTests.d1_foreign_local_not_scoped
#axiomsClean TileScaleCursorMetaWorkerTests.thread_foreign_pending_refused

end TileScaleCursorMetaWorkerTests
