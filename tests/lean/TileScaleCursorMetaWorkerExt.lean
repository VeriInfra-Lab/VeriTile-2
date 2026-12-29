import VeriTile.TileLang.Scale.CursorMetaWorkerExt
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.tilelang.moe.all_to_all_single_2d.CursorMeta
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Concrete thread-worker witnesses and negative controls for
`VeriTile/TileLang/Scale/CursorMetaWorkerExt.lean`:

1. **D1 `barrierAndStore` through `resolveBlockBarrier` on `Cursor.program`:**
   Uses `barrierAndStore_eq` from `bench.tilelang.moe.all_to_all_single_2d.CursorMeta` (tying
   directly to verbatim `sendProgram` over a hand-written frame) to step `T.sync_threads()` through arrival and return,
   instantiating `Cursor.resolveCut_validWork`, `Cursor.cutAfter_validWork`,
   `Cursor.program_validWork_emit`, `Cursor.resolveCut_readFree`, and
   `Cursor.program_readFree_cont`.
2. **Indexed `T.atom_add` producing `pending` through `Cursor.resolveCut`:**
   Elaborates `old_buf[0] = T.atom_add(sync_flags[0], 1)` through `Cursor.resolveCut` (with
   initial `pending = none`) to produce `pending = some ⟨localRes0, 42⟩`, executes the next
   segment's `LocalWord.writeback`, and instantiates `Cursor.resolveAtom_indexed_workRuns`,
   `Cursor.resolveAtom_indexed_validWorkW`, `Cursor.resolveCut_validWork`,
   `Cursor.cutAfter_validWork`, `Cursor.resolveCut_readFree`, and `Cursor.program_readFree_cont`.
3. **Concrete `Nested.program_workRuns`, `Nested.program_validWork_emit`,
   `Nested.program_readFree_cont` (on D1 `flagStore` for `tx = 0` and `tx = 1`), and
   `Cursor.guardCut_branch_workRunsW`:**
   Instantiates `Nested.program_workRuns` and `Nested.program_readFree_cont` on D1's verbatim
   `flagStore` statement, plus a concrete signal-guarded branch witness for
   `Cursor.guardCut_branch_workRunsW` and `Cursor.resolveCut`.
4. **Negative controls:**
   - Wrong-agent or multi-member emission fails `Cursor.EmitWellFormed`.
   - Non-site memory read fails both `Cursor.ReadFreeW` and `Nested.ReadFreeBranchW`.
   - Indexed `T.atom_add` to another thread's local cell or from a CTA agent is refused.
   - Indexed `T.atom_add` to a thread-local `int32` (non-`uint32`) cell is refused. -/

namespace TileScaleCursorMetaWorkerExtTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleAllToAllSingle2D.CursorMetaWitness
  (barrierAndStore barrier flagStore barrierAndStore_eq signals)

/-! ## Concrete thread-worker fixtures -/

private def cta : Cta := ⟨0, [0]⟩

private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }

private def w0 : Worker := ⟨ctx, some (0, 0)⟩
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
private def d1Data : Addr := ⟨.global 0, ⟨"data_buf"⟩, 0⟩
private def d1Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def localRes0 : Addr := ⟨.local cta 0, ⟨"old_buf"⟩, 0⟩
private def localRes1 : Addr := ⟨.local cta 1, ⟨"old_buf"⟩, 0⟩

private def assignLocal : Statement :=
  .assign (.variable `k) (.integer 1)

private theorem assignLocal_reads {w : Worker} (f : Expr.Frame) :
    (stmtFx w assignLocal defaultLib).reads f = ∅ := by
  simp [assignLocal, stmtFx, stepFx, Expr.stepReads, Expr.evalReads]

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

/-! ## 1. Plan witness 2: D1 `barrierAndStore` through `resolveBlockBarrier` on `Cursor.program` -/

/-- D1 input frame at the CTA barrier for thread `tx` on rank 0 sending to `tgt_rank = 1`,
binding `SyncCut.threadsName = 128` and `MemCut.ranksName = 2`. -/
def d1BarrierInput (tx : Nat) : Expr.Frame :=
  { memory := .single default,
    names := [(`tx, .integer tx), (`rank, .integer 0), (`tgt_rank, .integer 1),
      (MemCut.ranksName, .integer 2), (SyncCut.threadsName, .integer 128),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

/-- The D1 cursor started on verbatim `barrierAndStore` from `sendProgram`. -/
def d1BarrierCursor (tx : Nat) : Cursor :=
  Cursor.start (d1BarrierInput tx) barrierAndStore signals

theorem d1BarrierCursor_scoped : Expr.Scoped w0.agent (d1BarrierCursor 0).names := by
  intro n r hm
  simp only [d1BarrierCursor, Cursor.start, d1BarrierInput, List.mem_cons, Prod.mk.injEq,
    reduceCtorEq, and_false, false_or, List.not_mem_nil, or_false] at hm
  obtain ⟨-, hr⟩ := hm
  cases hr
  rw [ViewName.visible_iff_accessible]
  simp [Accessible, w0, Worker.agent, d1Flag]

/-- `d1BarrierCursor 0` is read-free under `w0` and `defaultLib`, explicitly tied to verbatim
`sendProgram` via `barrierAndStore_eq`. -/
theorem d1BarrierCursor_readFreeW : Cursor.ReadFreeW w0 defaultLib (d1BarrierCursor 0) := by
  unfold Cursor.ReadFreeW d1BarrierCursor Cursor.start
  dsimp only
  rw [barrierAndStore_eq]
  exact .cut (by rfl') (fun _ _ _ h => by cases h) (fun _ _ h => by cases h)
    (.stmt (by rfl') (d1_flagStore_reads (w := w0) rfl) .nil)

/-- Stepping `d1BarrierCursor 0` through `Cursor.program` executes an empty local prefix and
resolves `T.sync_threads()` via `resolveBlockBarrier` to the phase-0 CTA arrival event
(and then, after the arrival continuation, resolves phase 1 to the CTA return event and
continues with `[flagStore]` at phase 2). -/
theorem d1Barrier_resolveBlockBarrier_round (σ : DistState) :
    ((Cursor.program w0 d1Layout defaultLib).segment (.ok (d1BarrierCursor 0))).run σ = some σ ∧
    (match (Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) σ with
      | .emitGroup ⟨actor, ev, .noValue⟩ [] k =>
        some (actor, ev, k [])
      | _ => none) =
      some (w0.agent, SyncCut.half cta 128 0,
        .ok ((Cursor.start (d1BarrierInput 0) [flagStore] signals).barrierNext barrier 0)) ∧
    (let p1 := (Cursor.start (d1BarrierInput 0) [flagStore] signals).barrierNext barrier 0
     match (Cursor.program w0 d1Layout defaultLib).next (.ok p1) σ with
      | .emitGroup ⟨actor, ev, .noValue⟩ [] k =>
        some (actor, ev, (k []).map (fun q2 => (q2.todo, SyncCut.phaseOf q2.names)))
      | _ => none) =
      some (w0.agent, SyncCut.half cta 128 1, .ok ([flagStore], .ok 2)) := by
  refine ⟨?_, ?_, by rfl'⟩
  · dsimp only [d1BarrierCursor]
    rw [barrierAndStore_eq]
    rfl'
  · dsimp only [d1BarrierCursor]
    rw [barrierAndStore_eq]
    rfl'

/-- Concrete instantiation of `Cursor.resolveCut_validWork`, `Cursor.cutAfter_validWork`,
`Cursor.program_validWork_emit`, `Cursor.resolveCut_readFree`, and
`Cursor.program_readFree_cont` on D1 `barrierAndStore` (`d1BarrierCursor 0`). -/
theorem d1Barrier_metatheorems {σ τ : DistState} (hl : DistState.SameLocal w0.agent σ τ) :
    Cursor.ValidWorkW w0 (d1BarrierCursor 0) ∧
    Cursor.EmitWellFormed w0.agent
      ((Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) σ) ∧
    ((Cursor.program w0 d1Layout defaultLib).segment (.ok (d1BarrierCursor 0))).reads σ = ∅ ∧
    (Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) τ =
      (Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) σ ∧
    Cursor.Conts (Cursor.ReadFreeW w0 defaultLib)
      ((Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) σ) ∧
    Cursor.Conts (Cursor.KeepsSignals (Cursor.start (d1BarrierInput 0) [flagStore] signals))
      ((Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) σ) := by
  have hrun := (d1Barrier_resolveBlockBarrier_round σ).1
  obtain ⟨hv, hemit, f, haf, -, -, -, hcut, hterm, -⟩ :=
    Cursor.program_validWork_emit w0_contractsSound w0_allocsScoped d1BarrierCursor_scoped hrun
  have hrf := Cursor.program_readFree_cont w0_contractsSound w0_allocsScoped (layout := d1Layout)
    d1BarrierCursor_readFreeW
  have hcut_eq : (Cursor.start (d1BarrierInput 0) [flagStore] signals).resolveCut barrier w0.agent
      d1Layout = .ok ((Cursor.program w0 d1Layout defaultLib).next (.ok (d1BarrierCursor 0)) σ) := by
    have hrest : (d1BarrierCursor 0).rest = [barrier, flagStore] := by
      unfold d1BarrierCursor Cursor.rest Cursor.start
      dsimp only
      rw [barrierAndStore_eq]
      rfl
    have hf_eq : f = (d1BarrierCursor 0).frame σ := by
      have : (d1BarrierCursor 0).after w0 σ defaultLib = .ok ((d1BarrierCursor 0).frame σ) := by
        unfold d1BarrierCursor
        rw [barrierAndStore_eq]
        rfl'
      rw [this] at haf
      exact (Except.ok.inj haf).symm
    rw [hf_eq] at hcut
    unfold Cursor.cutAfter at hcut
    simpa [d1BarrierCursor, hrest] using hcut
  have hvw_cut := Cursor.resolveCut_validWork hcut_eq
  have _hrf_cut := Cursor.resolveCut_readFree (w := w0) (lib := defaultLib)
    (by
      have h := d1BarrierCursor_readFreeW
      unfold Cursor.ReadFreeW d1BarrierCursor Cursor.start at h
      dsimp only at h
      rw [barrierAndStore_eq] at h
      exact h) hcut_eq
  exact ⟨hv, hemit, hrf.1 σ, (hrf.2.1 hl hrun).1, hrf.2.2 σ, hvw_cut.2⟩

/-! ## 2. Plan witness 3: indexed `T.atom_add` producing `pending` through `Cursor.resolveCut` -/

/-- Source statement `old_buf[0] = T.atom_add(sync_flags[0], 1)` with a thread-local uint32
indexed destination (no hand-populated `pending`). -/
def indexedAtomStmt : Statement :=
  .assign (.index `old_buf [.atIndex (.integer 0)])
    (.call `T.atom_add [.pos (.index `sync_flags [.atIndex (.integer 0)]), .pos (.integer 1)])

def atomIdxFrame : Expr.Frame :=
  { memory := .single default,
    names := [(`old_buf, .region ⟨localRes0, Expr.denseAxes [1], .nat, Bool.false⟩),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

/-- Initial cursor has `pending = none` and starts directly at `indexedAtomStmt`. -/
def atomIdxCursor : Cursor :=
  Cursor.start atomIdxFrame [indexedAtomStmt, assignLocal] signals

def atomIdxTail : Cursor :=
  Cursor.start atomIdxFrame [assignLocal] signals

theorem atomIdxCursor_scoped : Expr.Scoped w0.agent atomIdxCursor.names := by
  intro n r hm
  simp only [atomIdxCursor, Cursor.start, atomIdxFrame, List.mem_cons, Prod.mk.injEq,
    List.not_mem_nil, or_false] at hm
  rcases hm with ⟨-, hr⟩ | ⟨-, hr⟩
  · cases hr
    rw [ViewName.visible_iff_accessible]
    simp [Accessible, w0, Worker.agent, localRes0, ctx]
  · cases hr
    rw [ViewName.visible_iff_accessible]
    simp [Accessible, w0, Worker.agent, d1Flag]

theorem atomIdxCursor_readFreeW : Cursor.ReadFreeW w0 defaultLib atomIdxCursor := by
  exact .cut (by rfl') (fun _ _ _ h => by cases h) (fun _ _ h => by cases h)
    (.stmt (by rfl') (assignLocal_reads (w := w0)) .nil)

/-- Elaborating `indexedAtomStmt` through `Cursor.resolveCut` produces an atomic update
emission whose continuation populates `pending = some ⟨localRes0, 42⟩`, and the next segment
of `Cursor.program` writes `.of .nat 42` to `localRes0`. -/
theorem atomIdx_resolveCut_produces_pending (σ : DistState) :
    atomIdxCursor.pending = none ∧
    ((Cursor.program w0 d1Layout defaultLib).segment (.ok atomIdxCursor)).run σ = some σ ∧
    ∃ k, atomIdxTail.resolveCut indexedAtomStmt w0.agent d1Layout =
        .ok (.emitGroup ⟨w0.agent, .access .update d1Flag (.atomic .gpu .relaxed),
          .update (CursorEvent.addWord 1)⟩ [] k) ∧
      ∃ q', k [some (.of .nat 42)] = .ok q' ∧
        q'.pending = some ⟨localRes0, 42⟩ ∧
        ((Cursor.program w0 d1Layout defaultLib).segment (.ok q')).run σ =
          some (σ.putCell localRes0 (.of .nat 42)) := by
  refine ⟨rfl, by rfl', _, by rfl',
    { atomIdxTail with pending := some ⟨localRes0, 42⟩ }, by rfl', rfl, by rfl'⟩

/-- Instantiates `Cursor.resolveAtom_indexed_workRuns`, `Cursor.resolveAtom_indexed_validWorkW`,
`Cursor.resolveCut_validWork`, `Cursor.cutAfter_validWork`, `Cursor.resolveCut_readFree`, and
`Cursor.program_readFree_cont` on `atomIdxCursor`. -/
theorem atomIdx_workRuns_validWork_readFree {σ τ : DistState}
    (hl : DistState.SameLocal w0.agent σ τ) :
    ∃ res, atomIdxTail.resolveCut indexedAtomStmt w0.agent d1Layout = .ok res ∧
      Cursor.EmitWellFormed w0.agent res ∧
      Cursor.Conts (Cursor.KeepsSignals atomIdxTail) res ∧
      Cursor.Conts (Cursor.ValidWorkW w0) res ∧
      Cursor.Conts (Cursor.ReadFreeW w0 defaultLib) res ∧
      ((Cursor.program w0 d1Layout defaultLib).segment (.ok atomIdxCursor)).reads σ = ∅ ∧
      (Cursor.program w0 d1Layout defaultLib).next (.ok atomIdxCursor) τ =
        (Cursor.program w0 d1Layout defaultLib).next (.ok atomIdxCursor) σ ∧
      Cursor.Conts (Cursor.ReadFreeW w0 defaultLib)
        ((Cursor.program w0 d1Layout defaultLib).next (.ok atomIdxCursor) σ) ∧
      (∃ c g t p m f k slot,
        w0.agent = .thread c g t ∧ slot.space = .local c t ∧
        res = .emitGroup ⟨w0.agent, .access .update p m, .update f⟩ [] k ∧
        Cursor.CutValid w0.agent p res ∧
        ∀ vs q', k vs = .ok q' →
          ∃ old : BitVec 32, q'.pending = some ⟨slot, old⟩ ∧
            (LocalWord.writeback w0 q'.pending).run (q'.frame σ) =
              .ok { q'.frame σ with memory := σ.putCell slot (.of .nat old.toNat) }) := by
  obtain ⟨res, hres⟩ : ∃ res, atomIdxTail.resolveCut indexedAtomStmt w0.agent d1Layout = .ok res :=
    ⟨_, by rfl'⟩
  have hwr := Cursor.resolveAtom_indexed_workRuns hres
  have hvw_cut := Cursor.resolveCut_validWork hres
  have hvw_cont := Cursor.resolveAtom_indexed_validWorkW (ctx := w0) (by rfl') hres
  have hrf_cut := Cursor.resolveCut_readFree (w := w0) (lib := defaultLib) (q := atomIdxTail)
    (s := indexedAtomStmt) atomIdxCursor_readFreeW hres
  have hrf_prog := Cursor.program_readFree_cont w0_contractsSound w0_allocsScoped
    (layout := d1Layout) atomIdxCursor_readFreeW
  have hrun := (atomIdx_resolveCut_produces_pending σ).2.1
  have hcut : atomIdxCursor.cutAfter w0 d1Layout (atomIdxCursor.frame σ) = .ok res := hres
  have _hca := Cursor.cutAfter_validWork hcut
  obtain ⟨c, g, t, p, m, f, k, slot, ha, hsp, hEq, hcv, hk⟩ := hwr
  exact ⟨res, hres, hvw_cut.1, hvw_cut.2, hvw_cont, hrf_cut,
    hrf_prog.1 σ, (hrf_prog.2.1 hl hrun).1, hrf_prog.2.2 σ,
    c, g, t, p, m, f, k, slot, ha, hsp, hEq, hcv,
    fun vs q' hq => by
      obtain ⟨-, -, -, -, -, old, hpend, hwb⟩ := hk vs q' hq
      exact ⟨old, hpend, hwb w0 σ rfl⟩⟩

/-! ## 3. Concrete `Nested.program_workRuns`, `Nested.program_readFree_cont`, and
`Cursor.guardCut_branch_workRunsW` witnesses -/

/-- D1 post-barrier input frame for thread `tx` on rank 0 sending to `tgt_rank = 1`. -/
def d1Input (tx : Nat) : Expr.Frame :=
  { memory := .single default,
    names := [(`tx, .integer tx), (`rank, .integer 0), (`tgt_rank, .integer 1),
      (MemCut.ranksName, .integer 2),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

def d1AfterBarrier (tx : Nat) : Cursor :=
  Cursor.start (d1Input tx) [flagStore] signals

theorem d1AfterBarrier_scoped :
    Expr.Scoped w0.agent (d1AfterBarrier 0).names ∧ Expr.Scoped w1.agent (d1AfterBarrier 1).names := by
  constructor <;> (
    intro n r hm
    simp only [d1AfterBarrier, Cursor.start, d1Input, List.mem_cons, Prod.mk.injEq, reduceCtorEq,
      and_false, false_or, List.not_mem_nil, or_false] at hm
    obtain ⟨-, hr⟩ := hm
    cases hr
    rw [ViewName.visible_iff_accessible]
    simp [Accessible, w0, w1, Worker.agent, d1Flag])

theorem d1AfterBarrier_readFreeBranchW {w : Worker} (hw : w.toContext = ctx) (tx : Nat) :
    Nested.ReadFreeBranchW w defaultLib (d1AfterBarrier tx) := by
  refine .localBranch (by rfl') (fun f => by simp [Expr.evalReads])
    (d1_flagStore_reads hw)
    (.cut (by rfl') (fun _ _ _ h => by cases h) (fun _ _ h => by cases h) .nil)
    .nil .nil

/-- Concrete instantiation of `Nested.program_workRuns`, `Nested.program_validWork_emit`, and
`Nested.program_readFree_cont` on D1 `flagStore` for `tx = 0` (`w0`). -/
theorem d1_afterBarrier_tx0_nested_workRuns_and_cont {σ τ : DistState}
    (hl : DistState.SameLocal w0.agent σ τ) :
    (∃ f r, (Nested.walk w0 d1Layout (d1AfterBarrier 0) defaultLib).run
        ((d1AfterBarrier 0).frame σ) = .ok (f, r) ∧ f.memory = σ ∧
      (Nested.resume (d1AfterBarrier 0) r).cutAfter w0 d1Layout f =
        .ok ((Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ) ∧
      (∀ s ss, r = s :: ss → Cursor.site signals s = Bool.true) ∧
      (stmtsFx w0 [flagStore] defaultLib).run ((d1AfterBarrier 0).frame σ) =
        (stmtsFx w0 r defaultLib).run f) ∧
    Cursor.EmitWellFormed w0.agent
      ((Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ) ∧
    ((Nested.program w0 d1Layout defaultLib).segment (.ok (d1AfterBarrier 0))).reads σ = ∅ ∧
    (Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) τ =
      (Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ ∧
    Cursor.Conts (Nested.ReadFreeBranchW w0 defaultLib)
      ((Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ) ∧
    Cursor.Conts (Nested.NestedReadFreeW w0 defaultLib)
      ((Nested.program w0 d1Layout defaultLib).next (.ok (d1AfterBarrier 0)) σ) := by
  have hrun : ((Nested.program w0 d1Layout defaultLib).segment
      (.ok (d1AfterBarrier 0))).run σ = some σ := by rfl'
  obtain ⟨f, r, hwalk, hmem, hcut, hsite, hseq⟩ := Nested.program_workRuns hrun
  obtain ⟨-, hemit, -⟩ := Nested.program_validWork_emit w0_contractsSound w0_allocsScoped
    d1AfterBarrier_scoped.1 hrun
  have hrf := Nested.program_readFree_cont w0_contractsSound w0_allocsScoped (layout := d1Layout)
    (d1AfterBarrier_readFreeBranchW (w := w0) rfl 0)
  exact ⟨⟨f, r, hwalk, hmem, hcut, hsite, hseq rfl⟩, hemit,
    hrf.1 σ, (hrf.2.1 hl hrun).1, hrf.2.2.1 σ, hrf.2.2.2 σ⟩

/-- Concrete instantiation of `Nested.program_workRuns` and `Nested.program_readFree_cont` on
D1 `flagStore` for `tx = 1` (`w1`), taking the empty `else` arm to `.finish`. -/
theorem d1_afterBarrier_tx1_nested_workRuns_and_cont {σ τ : DistState}
    (hl : DistState.SameLocal w1.agent σ τ) :
    (Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) σ = .finish ∧
    ((Nested.program w1 d1Layout defaultLib).segment (.ok (d1AfterBarrier 1))).reads σ = ∅ ∧
    (Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) τ =
      (Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) σ ∧
    Cursor.Conts (Nested.ReadFreeBranchW w1 defaultLib)
      ((Nested.program w1 d1Layout defaultLib).next (.ok (d1AfterBarrier 1)) σ) := by
  have hrun : ((Nested.program w1 d1Layout defaultLib).segment
      (.ok (d1AfterBarrier 1))).run σ = some σ := by rfl'
  have _hwr := Nested.program_workRuns hrun
  have hrf := Nested.program_readFree_cont w1_contractsSound w1_allocsScoped (layout := d1Layout)
    (d1AfterBarrier_readFreeBranchW (w := w1) rfl 1)
  exact ⟨by rfl', hrf.1 σ, (hrf.2.1 hl hrun).1, hrf.2.2.1 σ⟩

/-- Concrete signal-guarded branch witness instantiating `Cursor.guardCut_branch_workRunsW`,
`Cursor.resolveCut_validWork`, and `Cursor.resolveCut_readFree`. -/
private def branchCond : Value :=
  .binary .lt (.ident `i) (.index `sync_flags [.atIndex (.integer 0)])

private def assignTrue : Statement := .assign (.variable `taken) (.integer 1)
private def assignFalse : Statement := .assign (.variable `taken) (.integer 0)

def guardBranchStmt : Statement :=
  .branch branchCond [assignTrue] [assignFalse]

def guardFrame : Expr.Frame :=
  { memory := .single default,
    names := [(`i, .integer 0),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

def guardCursor : Cursor := Cursor.start guardFrame [] signals

private def guardState : DistState :=
  (DistState.single default).putCell d1Flag (.of .int 5)

private theorem assignTrue_reads (f : Expr.Frame) :
    (stmtFx w0 assignTrue defaultLib).reads f = ∅ := by
  simp [assignTrue, stmtFx, stepFx, Expr.stepReads, Expr.evalReads]

private theorem assignFalse_reads (f : Expr.Frame) :
    (stmtFx w0 assignFalse defaultLib).reads f = ∅ := by
  simp [assignFalse, stmtFx, stepFx, Expr.stepReads, Expr.evalReads]

theorem thread_guardCut_branch_workRunsW_witness :
    ∃ n e k q',
      guardCursor.resolveCut guardBranchStmt w0.agent d1Layout = .ok n ∧
      Cursor.EmitWellFormed w0.agent n ∧
      Cursor.Conts (Cursor.ReadFreeW w0 defaultLib) n ∧
      n = .emitGroup e [] k ∧
      k [some (.of .nat 5)] = .ok q' ∧
      q'.todo = [assignTrue] ∧
      q'.signals = signals ∧
      (stmtsFx w0 q'.todo defaultLib).run (q'.frame guardState) =
        (stmtsFx w0 (guardBranchStmt :: guardCursor.todo) defaultLib).run
          (guardCursor.frame guardState) := by
  have hcut : ∃ n, guardCursor.guardCut guardBranchStmt w0.agent d1Flag .int32 .plain = .ok n :=
    ⟨_, by rfl'⟩
  obtain ⟨n, hgc⟩ := hcut
  have hres : guardCursor.resolveCut guardBranchStmt w0.agent d1Layout = .ok n := by
    have hEq : guardCursor.resolveCut guardBranchStmt w0.agent d1Layout =
        guardCursor.guardCut guardBranchStmt w0.agent d1Flag .int32 .plain := by rfl'
    rw [hEq, hgc]
  have hread : Frontend.SignalRegion.Reading.int32.toStorage "guard" (.of .nat 5) =
      .ok (guardState.cell d1Flag) := by
    simp [guardState, Frontend.SignalRegion.Reading.toStorage,
      Frontend.SignalRegion.Reading.readCount, Frontend.SignalRegion.Reading.limit,
      VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs,
      bind, Except.bind, pure, Except.pure]
  have hone : Expr.evalReads (guardCursor.frame guardState) branchCond = {d1Flag} := by
    have hcell : Expr.indexCell (guardCursor.frame guardState) `sync_flags [.atIndex (.integer 0)] =
        {d1Flag} := by rfl'
    simp [branchCond, Expr.evalReads, Expr.indexReads, hcell]
  have heval : Expr.eval (guardCursor.frame guardState) branchCond = .ok (.boolean Bool.true) := by
    rfl'
  obtain ⟨e, k, hne, q', hkq, htodo, hsig, -, hseq⟩ :=
    Cursor.guardCut_branch_workRunsW (w := w0) (lib := defaultLib) hgc hread hone heval
  have hrf_code : Cursor.ReadFreeCodeW w0 defaultLib guardCursor.signals
      (guardBranchStmt :: guardCursor.todo) :=
    .branch (by rfl') (.stmt (by rfl') assignTrue_reads .nil)
      (.stmt (by rfl') assignFalse_reads .nil) .nil
  exact ⟨n, e, k, q', hres, (Cursor.resolveCut_validWork hres).1,
    Cursor.resolveCut_readFree hrf_code hres, hne, hkq, by simpa using htodo, hsig, hseq⟩

/-! ## 4. Negative controls -/

/-- **Negative control (1):** an emission issued by another agent (`w1.agent`), or a group with
a non-empty tail, fails `Cursor.EmitWellFormed w0.agent`. -/
theorem neg_foreign_and_multi_not_emitWellFormed :
    let e0 : Emission := ⟨w0.agent, .access .load d1Flag .plain, .noValue⟩
    let e1 : Emission := ⟨w1.agent, .access .load d1Flag .plain, .noValue⟩
    (¬ Cursor.EmitWellFormed w0.agent
      (.emitGroup e1 [] (fun _ => .ok atomIdxTail) : Next (Except String Cursor))) ∧
    (¬ Cursor.EmitWellFormed w0.agent
      (.emitGroup e0 [e0] (fun _ => .ok atomIdxTail) : Next (Except String Cursor))) := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have ha : w1.agent = w0.agent := h.2
    simp [w0, w1, Worker.agent] at ha
  · exact List.cons_ne_nil _ _ h.1

/-- **Negative control (2):** a non-site statement reading a non-signal buffer fails both
`Cursor.ReadFreeW` and `Nested.ReadFreeBranchW`. -/
private def memReadStmt : Statement :=
  .assign (.variable `v) (.index `data_buf [.atIndex (.integer 0)])

private def memReadFrame : Expr.Frame :=
  { memory := .single default,
    names := [(`data_buf, .region ⟨d1Data, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`data_buf], floats := none }

private def memReadCursor : Cursor :=
  Cursor.start memReadFrame [memReadStmt] signals

private theorem memReadStmt_reads_nonempty :
    d1Data ∈ (stmtFx w0 memReadStmt defaultLib).reads memReadFrame := by
  have hcell : Expr.indexCell memReadFrame `data_buf [.atIndex (.integer 0)] = {d1Data} := by rfl'
  simp [memReadStmt, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads, hcell]

theorem neg_memRead_not_readFree :
    ¬ Cursor.ReadFreeW w0 defaultLib memReadCursor ∧
    ¬ Nested.ReadFreeBranchW w0 defaultLib memReadCursor := by
  constructor
  · intro h
    cases h with
    | stmt _ hr _ =>
      have hm := memReadStmt_reads_nonempty
      rw [hr memReadFrame] at hm
      exact hm
    | cut hs => simp [memReadStmt, Cursor.site] at hs
  · intro h
    cases h with
    | stmt _ _ hr _ =>
      have hm := memReadStmt_reads_nonempty
      rw [hr memReadFrame] at hm
      exact hm
    | cut hs => simp [memReadStmt, Cursor.site] at hs

/-- **Negative control (3):** indexed `T.atom_add` targeting another thread's local cell
(`localRes1` from `w0`) or issued by a CTA agent (`ctx.agent`) is refused cleanly by
`Cursor.resolveCut`. -/
private def foreignAtomFrame : Expr.Frame :=
  { memory := .single default,
    names := [(`old_buf, .region ⟨localRes1, Expr.denseAxes [1], .nat, Bool.false⟩),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

theorem neg_indexedAtom_foreign_and_cta_refused :
    (Cursor.start foreignAtomFrame [] signals).resolveCut indexedAtomStmt w0.agent d1Layout =
      .error "expected a thread-private uint32 result cell" ∧
    atomIdxTail.resolveCut indexedAtomStmt (Worker.agent ctx) d1Layout =
      .error "atomic result needs a thread" := by
  exact ⟨by rfl', by rfl'⟩

/-- **Negative control (4):** indexed `T.atom_add` targeting a thread-local `int32`
(non-`uint32`) result cell is refused cleanly by `Cursor.resolveCut`. -/
private def int32ResFrame : Expr.Frame :=
  { memory := .single default,
    names := [(`old_buf, .region ⟨localRes0, Expr.denseAxes [1], .int, Bool.false⟩),
      (`sync_flags, .region ⟨d1Flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

theorem neg_indexedAtom_int32_result_refused :
    (Cursor.start int32ResFrame [] signals).resolveCut indexedAtomStmt w0.agent d1Layout =
      .error "expected a thread-private uint32 result cell" := by
  rfl'

/-! ## 5. Axiom cleanliness & trust-assumption audits -/

#axiomsClean TileScaleCursorMetaWorkerExtTests.d1BarrierCursor_scoped
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1BarrierCursor_readFreeW
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1Barrier_resolveBlockBarrier_round
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1Barrier_metatheorems
#axiomsClean TileScaleCursorMetaWorkerExtTests.atomIdxCursor_scoped
#axiomsClean TileScaleCursorMetaWorkerExtTests.atomIdxCursor_readFreeW
#axiomsClean TileScaleCursorMetaWorkerExtTests.atomIdx_resolveCut_produces_pending
#axiomsClean TileScaleCursorMetaWorkerExtTests.atomIdx_workRuns_validWork_readFree
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1AfterBarrier_scoped
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1AfterBarrier_readFreeBranchW
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1_afterBarrier_tx0_nested_workRuns_and_cont
#axiomsClean TileScaleCursorMetaWorkerExtTests.d1_afterBarrier_tx1_nested_workRuns_and_cont
#axiomsClean TileScaleCursorMetaWorkerExtTests.thread_guardCut_branch_workRunsW_witness
#axiomsClean TileScaleCursorMetaWorkerExtTests.neg_foreign_and_multi_not_emitWellFormed
#axiomsClean TileScaleCursorMetaWorkerExtTests.neg_memRead_not_readFree
#axiomsClean TileScaleCursorMetaWorkerExtTests.neg_indexedAtom_foreign_and_cta_refused
#axiomsClean TileScaleCursorMetaWorkerExtTests.neg_indexedAtom_int32_result_refused

/--
info: Trust assumptions used by Cursor.resolveAtom_indexed_workRuns:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveAtom_indexed_workRuns

/--
info: Trust assumptions used by Cursor.resolveCut_validWork:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveCut_validWork

/--
info: Trust assumptions used by Cursor.cutAfter_validWork:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.cutAfter_validWork

/--
info: Trust assumptions used by Cursor.resolveCut_readFree:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveCut_readFree

/--
info: Trust assumptions used by Cursor.program_readFree_cont:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.program_readFree_cont

/--
info: Trust assumptions used by Nested.program_readFree_cont:
  none
-/
#guard_msgs in #print_trust_assumptions Nested.program_readFree_cont

/--
info: Trust assumptions used by d1Barrier_metatheorems:
  none
-/
#guard_msgs in #print_trust_assumptions d1Barrier_metatheorems

/--
info: Trust assumptions used by atomIdx_workRuns_validWork_readFree:
  none
-/
#guard_msgs in #print_trust_assumptions atomIdx_workRuns_validWork_readFree

/--
info: Trust assumptions used by d1_afterBarrier_tx0_nested_workRuns_and_cont:
  none
-/
#guard_msgs in #print_trust_assumptions d1_afterBarrier_tx0_nested_workRuns_and_cont

/--
info: Trust assumptions used by thread_guardCut_branch_workRunsW_witness:
  none
-/
#guard_msgs in #print_trust_assumptions thread_guardCut_branch_workRunsW_witness

end TileScaleCursorMetaWorkerExtTests
