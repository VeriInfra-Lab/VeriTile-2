import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.WalkFacts
import VeriTile.TileLang.Scale.StepScoped
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Thread-worker (`Worker`) and library-parameterized (`Ops.Library`)
restatement of the step-2.6 `CursorMeta` metatheorems and their step-2.5 `AgentProgram`
counterparts for `Cursor.program`, `Cursor.cutAfter`, `Nested.program`, and `Unroll.program`.

`VeriTile/TileLang/Scale/CursorMeta.lean` proved its four metatheorems for a CTA `Context`
(coerced to `Worker` with `thread := none` and default `libraryAt`) on the step-2.4 interface
(`next`, `guardCut`, `atomCut`). This module leaves all existing definitions and theorems
unchanged and adds the `Worker` + `Ops.Library` generalizations across all four families:

- **Frame:** `Cursor.after_frameW`, `Cursor.next_frameW`, `Cursor.cutAfter_frame`,
  `Cursor.program_frame`, `Nested.program_frame`, `Unroll.program_frame`.
- **WorkRuns:** `Cursor.WorkRunsW`, `Cursor.next_workRunsW`, `Cursor.guardCut_branch_workRunsW`,
  `Cursor.guardCut_while_unfoldW`, `Cursor.atomCut_workRunsW`, `Cursor.program_workRuns`,
  `Nested.program_workRuns`, `Unroll.program_workRuns`.
- **ValidWork:** `Cursor.ValidWorkW`, `Cursor.next_validWorkW`, `Cursor.guardCut_validWorkW`,
  `Cursor.atomCut_validWorkW`, `Cursor.program_validWork`, `Nested.program_validWork`,
  `Unroll.program_validWork`.
- **ReadFree:** `Cursor.ReadFreeCodeW`, `Cursor.ReadFreeW`, `Cursor.next_readFreeW`,
  `Cursor.after_readFreeW_lib`, `Cursor.guardCut_readFreeW`, `Cursor.atomCut_readFreeW`,
  `Cursor.program_readFree`, `Nested.NestedReadFreeCodeW`, `Nested.NestedReadFreeW`,
  `Nested.program_readFree`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

/-! ## Shared worker & library facts -/

/-- The cursor effect for any worker and library: a refused nested site, or the pending
write-back followed by the local prefix. -/
theorem effect_eq_lib (w : Worker) (p : Cursor) (lib : Ops.Library) :
    p.effect w lib =
      if Macro.anyNestedList (site p.signals) p.code then
        Fx.fail "nested communication site inside local control flow"
      else Fx.seq (LocalWord.writeback w p.pending) (stmtsFx w p.code lib) := by
  unfold effect localPrefix
  by_cases h : Macro.anyNestedList (site p.signals) p.code = Bool.true <;> simp [h]

/-- A pending local-word write-back reads no memory cell for any worker (CTA or thread). -/
theorem writeback_reads_empty (w : Worker) (pending : Option LocalWord) (f : Expr.Frame) :
    (LocalWord.writeback w pending).reads f = ∅ := by
  unfold LocalWord.writeback
  split
  · rfl
  · split
    · split <;> rfl
    · rfl

/-- A successful pending write-back is either a no-op (`pending = none`) or a thread-local store
to the executing thread's own local space. -/
theorem writeback_ok_thread {w : Worker} {pending : Option LocalWord} {f f₀ : Expr.Frame}
    (h : (LocalWord.writeback w pending).run f = .ok f₀) :
    (pending = none ∧ f₀ = f) ∨
      ∃ g t x, w.thread = some (g, t) ∧ pending = some x ∧ x.dst.space = .local w.cta t ∧
        f₀ = { f with memory := f.memory.putCell x.dst x.cell } := by
  unfold LocalWord.writeback at h
  cases hp : pending with
  | none =>
    simp only [hp, Fx.ok, Except.ok.injEq] at h
    exact Or.inl ⟨rfl, h.symm⟩
  | some x =>
    simp only [hp] at h
    cases ht : w.thread with
    | none => simp [ht, Fx.fail] at h
    | some gt =>
      obtain ⟨g, t⟩ := gt
      simp only [ht] at h
      split at h
      · rename_i hsp
        cases h
        exact Or.inr ⟨g, t, x, rfl, rfl, hsp, rfl⟩
      · simp [Fx.fail] at h

/-- A successful segment for an arbitrary worker and library has no nested sites in its prefix
and runs the pending write-back followed by `stmtsFx` on the local prefix. -/
theorem after_worker_lib {w : Worker} {lib : Ops.Library} {p : Cursor} {σ : DistState}
    {f : Expr.Frame} (h : p.after w σ lib = .ok f) :
    Macro.anyNestedList (site p.signals) p.code = Bool.false ∧
      ∃ f₀, (LocalWord.writeback w p.pending).run (p.frame σ) = .ok f₀ ∧
        (stmtsFx w p.code lib).run f₀ = .ok f := by
  unfold after at h
  rw [effect_eq_lib] at h
  by_cases hnest : Macro.anyNestedList (site p.signals) p.code = Bool.true
  · simp [hnest, Fx.fail] at h
  · have hfalse : Macro.anyNestedList (site p.signals) p.code = Bool.false :=
      Bool.eq_false_iff.mpr hnest
    simp only [hfalse, Bool.false_eq_true, ↓reduceIte, Fx.seq] at h
    obtain ⟨f₀, hwb, hrun⟩ := Expr.bind_ok h
    exact ⟨hfalse, f₀, hwb, hrun⟩

/-- Sequential composition of `stmtsFx` for an arbitrary worker and library. -/
theorem stmtsFx_append_lib (w : Worker) (lib : Ops.Library) :
    ∀ (xs ys : List Statement) (f : Expr.Frame),
      (stmtsFx w (xs ++ ys) lib).run f =
        ((stmtsFx w xs lib).run f >>= (stmtsFx w ys lib).run)
  | [], _, _ => rfl
  | x :: xs, ys, f => by
    show (stmtFx w x lib).run f >>= (stmtsFx w (xs ++ ys) lib).run =
      ((stmtFx w x lib).run f >>= (stmtsFx w xs lib).run) >>= (stmtsFx w ys lib).run
    cases (stmtFx w x lib).run f with
    | error _ => rfl
    | ok g => exact stmtsFx_append_lib w lib xs ys g

/-- A successful step of `Cursor.next` for any worker yields the post-segment frame and the
split of `rest`. -/
theorem next_okW {w : Worker} {p : Cursor} {σ : DistState} {r : Option (Statement × Cursor)}
    (h : p.next w σ = .ok r) :
    ∃ f, p.after w σ = .ok f ∧
      r = (match p.rest with | [] => none | s :: ss => some (s, start f ss p.signals)) := by
  unfold next at h
  cases hf : p.after w σ with
  | error e => simp [hf, bind, Except.bind] at h
  | ok f =>
    refine ⟨f, rfl, ?_⟩
    simp only [hf, bind, Except.bind] at h
    cases hr : p.rest with
    | nil => simp only [hr, pure, Except.pure, Except.ok.injEq] at h; exact h.symm
    | cons s ss => simp only [hr, pure, Except.pure, Except.ok.injEq] at h; exact h.symm

/-- Checking `cutAfter` after `p.effect` adds no reads to the footprint. -/
theorem checkedEffect_reads_eq (w : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) (f : Expr.Frame) :
    (p.checkedEffect w layout lib).reads f = (p.effect w lib).reads f := by
  simp only [checkedEffect, Fx.seq, Fx.cond, Fx.ok]
  cases (p.effect w lib).run f with
  | error _ => simp
  | ok g =>
    simp only [Set.empty_union]
    split <;> simp

/-- Checking `cutAfter` after `p.effect` adds no writes to the footprint. -/
theorem checkedEffect_writes_eq (w : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) (f : Expr.Frame) :
    (p.checkedEffect w layout lib).writes f = (p.effect w lib).writes f := by
  simp only [checkedEffect, Fx.seq, Fx.cond, Fx.ok]
  cases (p.effect w lib).run f with
  | error _ => simp
  | ok g =>
    simp only
    split <;> simp

/-- Library-general `checked_run`. -/
theorem checked_run_lib (w : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) (σ : DistState) :
    (p.checkedEffect w layout lib).run (p.frame σ) =
      (do let f ← p.after w σ lib
          let _ ← p.cutAfter w layout f
          pure f) := rfl

/-- Library-general `program_run`: the only executable next event of `Cursor.program w layout lib`
is the cut resolved in the actual post-prefix frame. -/
theorem program_run_lib {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((Cursor.program w layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ p.after w σ lib = .ok f ∧ f.memory = τ ∧
      p.cutAfter w layout f = .ok ((Cursor.program w layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffect w layout lib).run (p.frame σ)).toOption.map (·.memory) = some τ at h
    rw [checked_run_lib] at h
    cases hf : p.after w σ lib with
    | error _ => simp [hf, bind, Except.bind, Except.toOption] at h
    | ok f =>
      cases hc : p.cutAfter w layout f with
      | error _ => simp [hf, hc, bind, Except.bind, Except.toOption] at h
      | ok e =>
        refine ⟨p, f, rfl, hf, ?_, ?_⟩
        · simpa [hf, hc, bind, Except.bind, pure, Except.pure, Except.toOption] using h
        · simp [Cursor.program, hf, hc, bind, Except.bind, Except.toOption]

/-! ## 1. Frame (Worker & `Ops.Library` + `program` / `cutAfter`) -/

/-- Library-general `after_determine` for any worker `w`. -/
theorem after_determine_lib {w : Worker} {lib : Ops.Library} {p : Cursor}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w)
    {σ τ : DistState} (hag : DistState.AgreesOn ((p.segment w lib).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) {f : Expr.Frame}
    (h : p.after w σ lib = .ok f) :
    ∃ υ, p.after w τ lib = .ok { f with memory := υ } ∧
      DistState.AgreesOn ((p.segment w lib).writes σ) f.memory υ ∧
      DistState.SameLocal w.agent f.memory υ := by
  have hs := p.effect_sound_lib hk ha
  unfold after at h ⊢
  exact (hs.determine (p.frame σ) τ hag hl).2.2 f h

/-- **Frame (segment, worker + library).** For any worker `w` (CTA or thread) and sound library
`lib`, a successful segment preserves every cell outside its write footprint and agrees across
states that agree on its read footprint and `w.agent`'s local state. -/
theorem after_frameW {w : Worker} {lib : Ops.Library} {p : Cursor}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {σ τ : DistState}
    {f : Expr.Frame} (h : p.after w σ lib = .ok f)
    (hag : DistState.AgreesOn ((p.segment w lib).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) :
    (∀ q, q ∉ (p.segment w lib).writes σ → f.memory.cell q = σ.cell q) ∧
    (p.segment w lib).reads τ = (p.segment w lib).reads σ ∧
    (p.segment w lib).writes τ = (p.segment w lib).writes σ ∧
    (∃ υ, p.after w τ lib = .ok { f with memory := υ } ∧
      DistState.AgreesOn ((p.segment w lib).writes σ) f.memory υ ∧
      DistState.SameLocal w.agent f.memory υ) := by
  have hs := p.effect_sound_lib hk ha
  obtain ⟨hr, hw, -⟩ := hs.determine (p.frame σ) τ hag hl
  exact ⟨fun q hq => hs.frame (p.frame σ) f h q hq, hr, hw,
    after_determine_lib hk ha hag hl h⟩

/-- **Frame (step 2.4, arbitrary `Worker`).** Thread-worker generalization of
`CursorMeta.next_frame`. -/
theorem next_frameW {w : Worker} {p : Cursor} (ha : AllocsScoped w) {σ τ : DistState}
    {f : Expr.Frame} (h : p.after w σ = .ok f)
    (hag : DistState.AgreesOn ((p.segment w).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) :
    (∀ q, q ∉ (p.segment w).writes σ → f.memory.cell q = σ.cell q) ∧
    (p.segment w).reads τ = (p.segment w).reads σ ∧
    (p.segment w).writes τ = (p.segment w).writes σ ∧
    (∃ υ, p.after w τ = .ok { f with memory := υ } ∧
      DistState.AgreesOn ((p.segment w).writes σ) f.memory υ ∧
      DistState.SameLocal w.agent f.memory υ) ∧
    p.next w τ = p.next w σ := by
  have hf := after_frameW (contractsSoundAt_libraryAt w) ha h hag hl
  exact ⟨hf.1, hf.2.1, hf.2.2.1, hf.2.2.2, next_determine ha hag hl h⟩

/-- **Frame (`Cursor.cutAfter`).** Stepping a cursor through `p.after w σ lib` and
`p.cutAfter w layout` preserves every non-written cell and produces the same resolved cut
across states that agree on the read footprint and `w.agent`'s local state. -/
theorem cutAfter_frame {w : Worker} {lib : Ops.Library} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {σ τ : DistState}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (h : p.after w σ lib = .ok f) (hc : p.cutAfter w layout f = .ok n)
    (hag : DistState.AgreesOn ((p.segment w lib).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) :
    (∀ q, q ∉ (p.segment w lib).writes σ → f.memory.cell q = σ.cell q) ∧
    (p.segment w lib).reads τ = (p.segment w lib).reads σ ∧
    (p.segment w lib).writes τ = (p.segment w lib).writes σ ∧
    (∃ υ, p.after w τ lib = .ok { f with memory := υ } ∧
      DistState.AgreesOn ((p.segment w lib).writes σ) f.memory υ ∧
      DistState.SameLocal w.agent f.memory υ ∧
      p.cutAfter w layout { f with memory := υ } = .ok n) := by
  obtain ⟨hfr, hr, hw, υ, hυ, hagw, hlw⟩ := after_frameW hk ha h hag hl
  refine ⟨hfr, hr, hw, υ, hυ, hagw, hlw, ?_⟩
  simpa only [Nested.cutAfter_memory] using hc

/-- **Frame (`Cursor.program`).** For `Cursor.program w layout lib` on a scoped cursor `p`:
stepping a segment preserves every cell outside `segment.writes`, is confined to `w.agent`,
depends only on `segment.reads` and `SameLocal w.agent`, and `next` agrees across states
matching on `segment.reads` and `SameLocal w.agent`. -/
theorem program_frame {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ σ' : DistState}
    (hrun : ((Cursor.program w layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn (((Cursor.program w layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) :
    (∀ q, q ∉ ((Cursor.program w layout lib).segment (.ok p)).writes σ → σ'.cell q = σ.cell q) ∧
    ((Cursor.program w layout lib).segment (.ok p)).reads τ =
      ((Cursor.program w layout lib).segment (.ok p)).reads σ ∧
    ((Cursor.program w layout lib).segment (.ok p)).writes τ =
      ((Cursor.program w layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((Cursor.program w layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn (((Cursor.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal w.agent σ' τ') ∧
    (Cursor.program w layout lib).next (.ok p) τ =
      (Cursor.program w layout lib).next (.ok p) σ := by
  have hsound := Cursor.program_sound_lib hk ha layout (.ok p) (fun _ hp => by cases hp; exact hs)
  obtain ⟨hr, hw, hdet⟩ := hsound.reads_determine σ τ hag hl
  obtain ⟨p', f, hp, haf, -, hcut⟩ := program_run_lib hrun
  cases hp
  have hag' : DistState.AgreesOn ((p.segment w lib).reads σ) σ τ := by
    simpa only [Cursor.program, Fx.segment, checkedEffect_reads_eq] using hag
  obtain ⟨υ, hυ, -⟩ := after_determine_lib hk ha hag' hl haf
  refine ⟨fun q hq => hsound.frame σ σ' hrun q hq, hr, hw, hdet σ' hrun, ?_⟩
  show (do let f' ← p.after w τ lib; p.cutAfter w layout f').toOption.getD .finish =
    (do let f' ← p.after w σ lib; p.cutAfter w layout f').toOption.getD .finish
  rw [hυ, haf]
  show (p.cutAfter w layout { f with memory := υ }).toOption.getD .finish =
    (p.cutAfter w layout f).toOption.getD .finish
  rw [Nested.cutAfter_memory]

end Cursor

namespace Nested

/-- **Frame (`Nested.program`).** For `Nested.program w layout lib` on a scoped cursor `p`:
stepping a segment preserves every cell outside `segment.writes`, depends only on
`segment.reads` and `SameLocal w.agent`, and `next` agrees across states matching on
`segment.reads` and `SameLocal w.agent`. Derived directly from `Nested.program_sound_lib`
and `Nested.next_determine_lib`. -/
theorem program_frame {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ σ' : DistState}
    (hrun : ((Nested.program w layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn (((Nested.program w layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) :
    (∀ q, q ∉ ((Nested.program w layout lib).segment (.ok p)).writes σ → σ'.cell q = σ.cell q) ∧
    ((Nested.program w layout lib).segment (.ok p)).reads τ =
      ((Nested.program w layout lib).segment (.ok p)).reads σ ∧
    ((Nested.program w layout lib).segment (.ok p)).writes τ =
      ((Nested.program w layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((Nested.program w layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn (((Nested.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal w.agent σ' τ') ∧
    (Nested.program w layout lib).next (.ok p) τ =
      (Nested.program w layout lib).next (.ok p) σ := by
  have hsound := Nested.program_sound_lib hk ha layout (.ok p) (fun _ hp => by cases hp; exact hs)
  obtain ⟨hr, hw, hdet⟩ := hsound.reads_determine σ τ hag hl
  obtain ⟨p', f, r, hp, hwalk, -, -⟩ := Nested.program_run_lib hrun
  cases hp
  have hnext := Nested.next_determine_lib hk ha hag hl hwalk
  exact ⟨fun q hq => hsound.frame σ σ' hrun q hq, hr, hw, hdet σ' hrun, hnext⟩

end Nested

namespace Unroll

/-- **Frame (`Unroll.program`).** For `Unroll.program w layout lib` on a scoped cursor `p`:
stepping a segment preserves every cell outside `segment.writes`, depends only on
`segment.reads` and `SameLocal w.agent`, and `next` agrees across states matching on
`segment.reads` and `SameLocal w.agent`. Derived directly from `Unroll.program_sound_lib`
and `Unroll.next_determine_lib`. -/
theorem program_frame {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ σ' : DistState}
    (hrun : ((Unroll.program w layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn (((Unroll.program w layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal w.agent σ τ) :
    (∀ q, q ∉ ((Unroll.program w layout lib).segment (.ok p)).writes σ → σ'.cell q = σ.cell q) ∧
    ((Unroll.program w layout lib).segment (.ok p)).reads τ =
      ((Unroll.program w layout lib).segment (.ok p)).reads σ ∧
    ((Unroll.program w layout lib).segment (.ok p)).writes τ =
      ((Unroll.program w layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((Unroll.program w layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn (((Unroll.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal w.agent σ' τ') ∧
    (Unroll.program w layout lib).next (.ok p) τ =
      (Unroll.program w layout lib).next (.ok p) σ := by
  have hsound := Unroll.program_sound_lib hk ha layout (.ok p) (fun _ hp => by cases hp; exact hs)
  obtain ⟨hr, hw, hdet⟩ := hsound.reads_determine σ τ hag hl
  obtain ⟨p', f, r, hp, hwalk, -, -⟩ := Unroll.program_run hrun
  cases hp
  have hnext := Unroll.next_determine_lib hk ha hag hl hwalk
  exact ⟨fun q hq => hsound.frame σ σ' hrun q hq, hr, hw, hdet σ' hrun, hnext⟩

end Unroll

/-! ## 2. WorkRuns (Worker & `Ops.Library` + `program` / `cutAfter`) -/

namespace Cursor

/-- **WorkRuns predicate (worker + library).** A segment from `(p, σ)` runs the pending
write-back to `f₀`, runs the non-site local prefix `p.code` with `stmtsFx w · lib` to `f`,
and leaves sequential equivalence `(stmtsFx w p.todo lib).run f₀ = (stmtsFx w p.rest lib).run f`. -/
def WorkRunsW (w : Worker) (lib : Ops.Library) (p : Cursor) (σ : DistState)
    (f : Expr.Frame) : Prop :=
  ∃ f₀, (LocalWord.writeback w p.pending).run (p.frame σ) = .ok f₀ ∧
    (stmtsFx w p.code lib).run f₀ = .ok f ∧
    (∀ s ∈ p.code, site p.signals s = Bool.false) ∧
    (stmtsFx w p.todo lib).run f₀ = (stmtsFx w p.rest lib).run f

/-- Any successful `p.after w σ lib` satisfies `WorkRunsW`. -/
theorem after_workRunsW {w : Worker} {lib : Ops.Library} {p : Cursor} {σ : DistState}
    {f : Expr.Frame} (h : p.after w σ lib = .ok f) : WorkRunsW w lib p σ f := by
  obtain ⟨-, f₀, hwb, hcode⟩ := after_worker_lib h
  refine ⟨f₀, hwb, hcode, code_local p, ?_⟩
  rw [todo_split, stmtsFx_append_lib, hcode]
  rfl

/-- **WorkRuns, one step (arbitrary `Worker`).** Thread-worker generalization of
`CursorMeta.next_workRuns`, replacing CTA `execStmts` with `stmtsFx` after the pending
write-back. -/
theorem next_workRunsW {w : Worker} {p : Cursor} {σ : DistState}
    {r : Option (Statement × Cursor)} (h : p.next w σ = .ok r) :
    ∃ f, p.after w σ = .ok f ∧
      WorkRunsW w (Ops.libraryAt w.mode w.support w.rounding) p σ f ∧
      match r with
      | none => p.rest = [] ∧
          ∀ f₀, (LocalWord.writeback w p.pending).run (p.frame σ) = .ok f₀ →
            (stmtsFx w p.todo).run f₀ = .ok f
      | some (s, q) => p.todo = p.code ++ s :: q.todo ∧ site p.signals s = Bool.true ∧
          q.signals = p.signals ∧ (∀ τ, q.frame τ = { f with memory := τ }) ∧
          ∀ f₀, (LocalWord.writeback w p.pending).run (p.frame σ) = .ok f₀ →
            (stmtsFx w p.todo).run f₀ = (stmtsFx w (s :: q.todo)).run f := by
  obtain ⟨f, hf, hr⟩ := next_okW h
  have hw := after_workRunsW hf
  obtain ⟨f₀, hwb, hcode, -, hseq⟩ := after_workRunsW hf
  refine ⟨f, hf, hw, ?_⟩
  cases hrest : p.rest with
  | nil =>
    rw [hrest] at hr
    subst hr
    refine ⟨rfl, fun f₀' hwb' => ?_⟩
    have heq : f₀' = f₀ := by rw [hwb] at hwb'; exact Except.ok.inj hwb'.symm
    rw [heq, hseq, hrest]
    rfl
  | cons s ss =>
    rw [hrest] at hr
    subst hr
    refine ⟨by rw [todo_split, hrest]; rfl, rest_head hrest, rfl, fun _ => rfl, fun f₀' hwb' => ?_⟩
    have heq : f₀' = f₀ := by rw [hwb] at hwb'; exact Except.ok.inj hwb'.symm
    rw [heq, hseq, hrest]
    rfl

/-- **WorkRuns, branch guard (arbitrary `Worker` and `Ops.Library`).** Generalizes
`CursorMeta.guardCut_branch_workRuns` from CTA `execStmts` to `stmtsFx w · lib`. -/
theorem guardCut_branch_workRunsW {w : Worker} {lib : Ops.Library} {q : Cursor} {c : Value}
    {yes no : List Statement} {a : Agent} {p : Addr} {reading : Frontend.SignalRegion.Reading}
    {mode : Dist.Mode} {n : Next (Except String Cursor)}
    (h : q.guardCut (.branch c yes no) a p reading mode = .ok n) {σ : DistState} {b : Bool}
    {old : VeriTile.Triton.MemCell}
    (hread : reading.toStorage "guard" old = .ok (σ.cell p))
    (hone : Expr.evalReads (q.frame σ) c = {p})
    (heval : Expr.eval (q.frame σ) c = .ok (.boolean b)) :
    ∃ e k, n = .emitGroup e [] k ∧ ∃ q', k [some old] = .ok q' ∧
      q'.todo = (if b then yes else no) ++ q.todo ∧ q'.signals = q.signals ∧
      (∀ τ, q'.frame τ = q.frame τ) ∧
      (stmtsFx w q'.todo lib).run (q'.frame σ) =
        (stmtsFx w (.branch c yes no :: q.todo) lib).run (q.frame σ) := by
  have hg := guardValue_of_eval q p reading c old σ b hread hone heval
  unfold guardCut at h
  by_cases hs : site q.signals (.branch c yes no) = Bool.true
  · simp only [hs, bind, Except.bind, pure, Except.pure] at h
    rw [if_pos trivial, Except.ok.injEq] at h
    subst h
    refine ⟨_, _, rfl, { q with todo := (if b then yes else no) ++ q.todo }, ?_, rfl, rfl,
      fun _ => rfl, ?_⟩
    · show (q.guardValue p reading c old >>= _) = _
      rw [hg]; rfl
    · show (stmtsFx w ((if b then yes else no) ++ q.todo) lib).run (q.frame σ) =
        ((stmtFx w (.branch c yes no) lib).run (q.frame σ) >>= (stmtsFx w q.todo lib).run)
      rw [stmtsFx_append_lib]
      simp only [stmtFx, Fx.cond, heval, bind, Except.bind]
      cases b <;> rfl
  · simp [hs] at h
    cases h

/-- **WorkRuns, while guard (arbitrary `Worker`).** Signal-guarded counter loop unfolding. -/
theorem guardCut_while_unfoldW {w : Worker} {q : Cursor} {c : Value} {body : List Statement}
    {p : Addr} {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)}
    (h : q.guardCut (.whileLoop c body) w.agent p reading mode = .ok n) :
    q.guardCut (.branch c (body ++ [.whileLoop c body]) []) w.agent p reading mode = .ok n :=
  guardCut_while_unfold h

/-- **WorkRuns, atomic update (arbitrary `Worker`).** Statement and binding forms for `w.agent`. -/
theorem atomCut_workRunsW {w : Worker} {q : Cursor} {s : Statement} {p : Addr}
    {scope sem : String} {delta : BitVec 32} {n : Next (Except String Cursor)}
    (h : q.atomCut s w.agent p scope sem delta = some n) :
    ∃ e k, n = .emitGroup e [] k ∧ ∀ vs q', k vs = .ok q' →
      q'.todo = q.todo ∧ q'.signals = q.signals ∧
      ((∃ args, s = .invoke `T.atom_add args) ∧ q' = q ∨
       ∃ x args v, s = .assign (.variable x) (.call `T.atom_add args) ∧
         q'.fixed = q.fixed ∧ q'.floats = q.floats ∧
         ∀ τ, Expr.step (q.frame τ) (.assign (.variable x) (.integer v)) = .ok (q'.frame τ)) :=
  atomCut_workRuns h

/-- **WorkRuns (`Cursor.program` / `cutAfter`).** A successful segment of
`Cursor.program w layout lib` runs `p.effect w lib` with `WorkRunsW w lib p σ f` and resolves
the next event via `p.cutAfter w layout f`. -/
theorem program_workRuns {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    (hrun : ((Cursor.program w layout lib).segment (.ok p)).run σ = some τ) :
    ∃ f, (p.effect w lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      WorkRunsW w lib p σ f ∧
      p.cutAfter w layout f = .ok ((Cursor.program w layout lib).next (.ok p) σ) := by
  obtain ⟨p', f, hp, haf, hmem, hcut⟩ := program_run_lib hrun
  cases hp
  exact ⟨f, haf, hmem, after_workRunsW haf, hcut⟩

end Cursor

namespace Nested

/-- **WorkRuns (`Nested.program`).** A successful segment of `Nested.program w layout lib`
executes `Nested.walk w layout p lib` to `(f, r)`, resolves the cut with
`(Nested.resume p r).cutAfter w layout f`, and when `p.pending = none`, preserves sequential
meaning `(stmtsFx w p.todo lib).run (p.frame σ) = (stmtsFx w r lib).run f`. -/
theorem program_workRuns {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    (hrun : ((Nested.program w layout lib).segment (.ok p)).run σ = some τ) :
    ∃ f r, (Nested.walk w layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      (Nested.resume p r).cutAfter w layout f =
        .ok ((Nested.program w layout lib).next (.ok p) σ) ∧
      (∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) ∧
      (p.pending = none → (stmtsFx w p.todo lib).run (p.frame σ) = (stmtsFx w r lib).run f) := by
  obtain ⟨p', f, r, hp, hwalk, hmem, hcut⟩ := Nested.program_run_lib hrun
  cases hp
  exact ⟨f, r, hwalk, hmem, hcut, (Nested.walk_cut_lib hwalk).2,
    fun hpend => Nested.walk_stmts_lib hpend hwalk⟩

end Nested

namespace Unroll

/-- **WorkRuns (`Unroll.program`).** A successful segment of `Unroll.program w layout lib`
executes `Unroll.walk w layout p lib` to `(f, r)`, resolves the cut with
`Unroll.cutIn w layout (Nested.resume p r) f`, and when `p.pending = none`, preserves
sequential meaning `(stmtsFx w p.todo lib).run (p.frame σ) = (stmtsFx w r lib).run f`. -/
theorem program_workRuns {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    (hrun : ((Unroll.program w layout lib).segment (.ok p)).run σ = some τ) :
    ∃ f r, (Unroll.walk w layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      Unroll.cutIn w layout (Nested.resume p r) f =
        .ok ((Unroll.program w layout lib).next (.ok p) σ) ∧
      (∀ s ss, r = s :: ss → Unroll.stop p.signals s = Bool.true) ∧
      (p.pending = none → (stmtsFx w p.todo lib).run (p.frame σ) = (stmtsFx w r lib).run f) := by
  obtain ⟨p', f, r, hp, hwalk, hmem, hcut⟩ := Unroll.program_run hrun
  cases hp
  exact ⟨f, r, hwalk, hmem, hcut, (Unroll.walk_cut hwalk).2,
    fun hpend => Unroll.walk_stmts hpend hwalk⟩

end Unroll

/-! ## 3. ValidWork (Worker & `Ops.Library` + `program` / `cutAfter`) -/

namespace Cursor

/-- **ValidWork predicate (worker).** A cursor has valid local work for worker `w`:
no nested communication sites inside `p.code`, every statement of `p.code` is local,
any pending `LocalWord` targets `w`'s own thread-local space, and any leading statement of
`p.rest` is a declared site. -/
def ValidWorkW (w : Worker) (p : Cursor) : Prop :=
  Macro.anyNestedList (site p.signals) p.code = Bool.false ∧
    (∀ s ∈ p.code, site p.signals s = Bool.false) ∧
    (∀ x, p.pending = some x → ∃ g t, w.thread = some (g, t) ∧ x.dst.space = .local w.cta t) ∧
    (∀ s ss, p.rest = s :: ss → site p.signals s = Bool.true)

/-- Any non-refused `p.after w σ lib` establishes `ValidWorkW w p`. -/
theorem after_validWorkW {w : Worker} {lib : Ops.Library} {p : Cursor} {σ : DistState}
    {f : Expr.Frame} (h : p.after w σ lib = .ok f) : ValidWorkW w p := by
  obtain ⟨hnest, f₀, hwb, -⟩ := after_worker_lib h
  refine ⟨hnest, code_local p, fun x hx => ?_, fun s ss hr => rest_head hr⟩
  rcases writeback_ok_thread hwb with ⟨hnone, -⟩ | ⟨g, t, x', ht, hsome, hsp, -⟩
  · rw [hnone] at hx; cases hx
  · rw [hsome] at hx; cases hx; exact ⟨g, t, ht, hsp⟩

/-- **ValidWork, step (arbitrary `Worker`).** Thread-worker generalization of
`CursorMeta.next_validWork`. -/
theorem next_validWorkW {w : Worker} {p : Cursor} {σ : DistState} {s : Statement}
    {q : Cursor} (h : p.next w σ = .ok (some (s, q))) :
    ValidWorkW w p ∧ site p.signals s = Bool.true ∧ q.signals = p.signals ∧ q.pending = none := by
  obtain ⟨f, hf, hr⟩ := next_okW h
  cases hrest : p.rest with
  | nil => simp [hrest] at hr
  | cons s' ss =>
    simp only [hrest, Option.some.injEq, Prod.mk.injEq] at hr
    obtain ⟨rfl, rfl⟩ := hr
    exact ⟨after_validWorkW hf, rest_head hrest, rfl, rfl⟩

/-- **ValidWork, guard (arbitrary `Worker`).** Emits one load of `p` by `w.agent`, needs a
single result, and keeps signals and lexical frame. -/
theorem guardCut_validWorkW {w : Worker} {q : Cursor} {s : Statement} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (h : q.guardCut s w.agent p reading mode = .ok n) :
    site q.signals s = Bool.true ∧ CutValid w.agent p n ∧
      (∃ k, n = .emitGroup ⟨w.agent, .access .load p mode, .noValue⟩ [] k) ∧
      Conts (fun q' => KeepsSignals q q' ∧ q'.names = q.names) n :=
  guardCut_validWork h

/-- **ValidWork, atomic update (arbitrary `Worker`).** Emits one update of `p` by `w.agent`,
needs a single result, and keeps signals. -/
theorem atomCut_validWorkW {w : Worker} {q : Cursor} {s : Statement} {p : Addr}
    {scope sem : String} {delta : BitVec 32} {n : Next (Except String Cursor)}
    (h : q.atomCut s w.agent p scope sem delta = some n) :
    CutValid w.agent p n ∧ (∃ m k f, n = .emitGroup ⟨w.agent, .access .update p m, .update f⟩ [] k) ∧
      Conts (KeepsSignals q) n :=
  atomCut_validWork h

/-- **ValidWork (`Cursor.program` / `cutAfter`).** A non-refused step of
`Cursor.program w layout lib` has valid local work (`ValidWorkW w p`), resolves its cut
`p.cutAfter w layout f`, finishes when `p.terminal = none ∧ p.rest = []`, and when `p` is
scoped under sound contracts and scoped allocations, confines memory writes to `w.agent` and
keeps `Expr.Scoped w.agent` on both the post-segment frame and every continuation of `next`. -/
theorem program_validWork {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ : DistState}
    (hrun : ((Cursor.program w layout lib).segment (.ok p)).run σ = some τ) :
    ValidWorkW w p ∧
      ∃ f, p.after w σ lib = .ok f ∧ f.memory = τ ∧
        Expr.Scoped w.agent f.names ∧ Within w σ τ ∧
        p.cutAfter w layout f = .ok ((Cursor.program w layout lib).next (.ok p) σ) ∧
        (p.terminal = none → p.rest = [] →
          (Cursor.program w layout lib).next (.ok p) σ = .finish) ∧
        Conts (fun q' => Expr.Scoped w.agent q'.names)
          ((Cursor.program w layout lib).next (.ok p) σ) := by
  obtain ⟨p', f, hp, haf, hmem, hcut⟩ := program_run_lib hrun
  cases hp
  have hsound := p.effect_sound_lib hk ha
  have hf_scoped : Expr.Scoped w.agent f.names := hsound.keeps (p.frame σ) f hs haf
  have hwithin : Within w σ τ := hmem ▸ hsound.within (p.frame σ) f hs haf
  refine ⟨after_validWorkW haf, f, haf, hmem, hf_scoped, hwithin, hcut, ?_, ?_⟩
  · intro hterm hrest
    have hfin : p.cutAfter w layout f = .ok .finish := by
      unfold cutAfter
      rw [hterm, hrest]
    rw [hfin] at hcut
    exact (Except.ok.inj hcut).symm
  · exact conts_mono (fun _ hreg => hreg.toScoped hf_scoped) (cutAfter_regionsIn hcut)

end Cursor

namespace Nested

/-- **ValidWork (`Nested.program`).** A non-refused step of `Nested.program w layout lib`
writes back any pending `LocalWord` only to `w`'s own thread-local space, stops only at a
declared site (or end of stream) whose `cutAfter` resolves, confines memory writes to
`w.agent`, and preserves `Expr.Scoped w.agent` across the walk and every continuation of
`next`. -/
theorem program_validWork {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ : DistState}
    (hrun : ((Nested.program w layout lib).segment (.ok p)).run σ = some τ) :
    (∀ x, p.pending = some x → ∃ g t, w.thread = some (g, t) ∧ x.dst.space = .local w.cta t) ∧
      ∃ f r, (Nested.walk w layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
        Expr.Scoped w.agent f.names ∧ Within w σ τ ∧
        (Nested.resume p r).cutAfter w layout f =
          .ok ((Nested.program w layout lib).next (.ok p) σ) ∧
        (∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) ∧
        Cursor.Conts (fun q' => Expr.Scoped w.agent q'.names)
          ((Nested.program w layout lib).next (.ok p) σ) := by
  obtain ⟨p', f, r, hp, hwalk, hmem, hcut⟩ := Nested.program_run_lib hrun
  cases hp
  obtain ⟨f₀, hwb, -⟩ := Nested.walk_walked hwalk
  have hsound := (Nested.walk_sound_lib hk ha layout p).fx
  have hfx : (Nested.walk w layout p lib).fx.run (p.frame σ) = .ok f := by
    show Prod.fst <$> (Nested.walk w layout p lib).run (p.frame σ) = .ok f
    rw [hwalk]; rfl
  have hf_scoped : Expr.Scoped w.agent f.names := hsound.keeps (p.frame σ) f hs hfx
  have hwithin : Within w σ τ := hmem ▸ hsound.within (p.frame σ) f hs hfx
  refine ⟨fun x hx => ?_, f, r, hwalk, hmem, hf_scoped, hwithin, hcut,
    (Nested.walk_cut_lib hwalk).2,
    Cursor.conts_mono (fun _ hreg => hreg.toScoped hf_scoped) (Cursor.cutAfter_regionsIn hcut)⟩
  rcases Cursor.writeback_ok_thread hwb with ⟨hnone, -⟩ | ⟨g, t, x', ht, hsome, hsp, -⟩
  · rw [hnone] at hx; cases hx
  · rw [hsome] at hx; cases hx; exact ⟨g, t, ht, hsp⟩

end Nested

namespace Unroll

/-- **ValidWork (`Unroll.program`).** A non-refused step of `Unroll.program w layout lib`
stops only at a stop (`Unroll.stop`) whose `Unroll.cutIn` resolves, confines memory writes to
`w.agent`, and preserves `Expr.Scoped w.agent` across the walk and every continuation of
`next`. -/
theorem program_validWork {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ : DistState}
    (hrun : ((Unroll.program w layout lib).segment (.ok p)).run σ = some τ) :
    ∃ f r, (Unroll.walk w layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      Expr.Scoped w.agent f.names ∧ Within w σ τ ∧
      Unroll.cutIn w layout (Nested.resume p r) f =
        .ok ((Unroll.program w layout lib).next (.ok p) σ) ∧
      (∀ s ss, r = s :: ss → Unroll.stop p.signals s = Bool.true) ∧
      Cursor.Conts (fun q' => Expr.Scoped w.agent q'.names)
        ((Unroll.program w layout lib).next (.ok p) σ) := by
  obtain ⟨p', f, r, hp, hwalk, hmem, hcut⟩ := Unroll.program_run hrun
  cases hp
  have hsound := (Unroll.walk_sound_lib hk ha layout p).fx
  have hfx : (Unroll.walk w layout p lib).fx.run (p.frame σ) = .ok f := by
    show Prod.fst <$> (Unroll.walk w layout p lib).run (p.frame σ) = .ok f
    rw [hwalk]; rfl
  have hf_scoped : Expr.Scoped w.agent f.names := hsound.keeps (p.frame σ) f hs hfx
  have hwithin : Within w σ τ := hmem ▸ hsound.within (p.frame σ) f hs hfx
  exact ⟨f, r, hwalk, hmem, hf_scoped, hwithin, hcut, (Unroll.walk_cut hwalk).2,
    Cursor.conts_mono (fun _ hreg => hreg.toScoped hf_scoped) (Unroll.cutIn_regionsIn hcut)⟩

end Unroll

/-! ## 4. ReadFree (Worker & `Ops.Library` + `program` / `Nested.program`) -/

namespace Cursor

/-- Worker- and library-generalized `ReadFreeCode`: statements whose local parts read no
memory cell in any frame under `(w, lib)`. -/
inductive ReadFreeCodeW (w : Worker) (lib : Ops.Library) (signals : List Name) :
    List Statement → Prop
  | nil : ReadFreeCodeW w lib signals []
  | stmt {s : Statement} {ss : List Statement} (hs : site signals s = Bool.false)
      (hr : ∀ f, (stmtFx w s lib).reads f = ∅) (t : ReadFreeCodeW w lib signals ss) :
      ReadFreeCodeW w lib signals (s :: ss)
  | branch {c : Value} {yes no ss : List Statement}
      (hs : site signals (.branch c yes no) = Bool.true)
      (hy : ReadFreeCodeW w lib signals yes) (hn : ReadFreeCodeW w lib signals no)
      (t : ReadFreeCodeW w lib signals ss) :
      ReadFreeCodeW w lib signals (.branch c yes no :: ss)
  | whileLoop {c : Value} {body ss : List Statement}
      (hs : site signals (.whileLoop c body) = Bool.true)
      (hb : ReadFreeCodeW w lib signals body) (t : ReadFreeCodeW w lib signals ss) :
      ReadFreeCodeW w lib signals (.whileLoop c body :: ss)
  | cut {s : Statement} {ss : List Statement} (hs : site signals s = Bool.true)
      (hb : ∀ c yes no, s ≠ .branch c yes no) (hw : ∀ c body, s ≠ .whileLoop c body)
      (t : ReadFreeCodeW w lib signals ss) :
      ReadFreeCodeW w lib signals (s :: ss)

/-- A cursor whose statements are read-free under `(w, lib)` and its declared signals. -/
def ReadFreeW (w : Worker) (lib : Ops.Library) (p : Cursor) : Prop :=
  ReadFreeCodeW w lib p.signals p.todo

theorem ReadFreeCodeW.tail {w : Worker} {lib : Ops.Library} {signals : List Name}
    {s : Statement} {ss : List Statement} (h : ReadFreeCodeW w lib signals (s :: ss)) :
    ReadFreeCodeW w lib signals ss := by
  cases h <;> assumption

theorem ReadFreeCodeW.append {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, ReadFreeCodeW w lib signals xs → ReadFreeCodeW w lib signals ys →
      ReadFreeCodeW w lib signals (xs ++ ys)
  | [], _, _, hy => hy
  | _ :: _, _, hx, hy => by
    cases hx with
    | stmt hs hr t => exact .stmt hs hr (t.append hy)
    | branch hs h1 h2 t => exact .branch hs h1 h2 (t.append hy)
    | whileLoop hs hb t => exact .whileLoop hs hb (t.append hy)
    | cut hs hb hw t => exact .cut hs hb hw (t.append hy)

/-- On a CTA `Context` at the default library, `ReadFreeCodeW` coincides with `ReadFreeCode`. -/
theorem readFreeCodeW_iff_cta {ctx : Context} {signals : List Name} {ss : List Statement} :
    ReadFreeCodeW ctx (Ops.libraryAt ctx.mode ctx.support ctx.rounding) signals ss ↔
      ReadFreeCode ctx signals ss := by
  constructor
  · intro h
    induction h with
    | nil => exact .nil
    | stmt hs hr _ ih => exact .stmt hs hr ih
    | branch hs _ _ _ ihy ihn iht => exact .branch hs ihy ihn iht
    | whileLoop hs _ _ ihb iht => exact .whileLoop hs ihb iht
    | cut hs hb hw _ ih => exact .cut hs hb hw ih
  · intro h
    induction h with
    | nil => exact .nil
    | stmt hs hr _ ih => exact .stmt hs hr ih
    | branch hs _ _ _ ihy ihn iht => exact .branch hs ihy ihn iht
    | whileLoop hs _ _ ihb iht => exact .whileLoop hs ihb iht
    | cut hs hb hw _ ih => exact .cut hs hb hw ih

theorem readFreeW_iff_readFree_cta {ctx : Context} {p : Cursor} :
    ReadFreeW ctx (Ops.libraryAt ctx.mode ctx.support ctx.rounding) p ↔ p.ReadFree ctx :=
  readFreeCodeW_iff_cta

private theorem readFreeW_split {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, (∀ s ∈ xs, site signals s = Bool.false) →
      ReadFreeCodeW w lib signals (xs ++ ys) →
      (∀ s ∈ xs, ∀ f, (stmtFx w s lib).reads f = ∅) ∧ ReadFreeCodeW w lib signals ys
  | [], _, _, h => ⟨by simp, h⟩
  | x :: xs, ys, hl, h => by
    have hx := hl x (by simp)
    have rest := fun s hs => hl s (List.mem_cons_of_mem x hs)
    cases h with
    | stmt hs hr t =>
      obtain ⟨h1, h2⟩ := readFreeW_split rest t
      refine ⟨fun s hs => ?_, h2⟩
      rcases List.mem_cons.mp hs with rfl | hs
      · exact hr
      · exact h1 s hs
    | branch hs => simp [hs] at hx
    | whileLoop hs => simp [hs] at hx
    | cut hs => simp [hs] at hx

theorem stmtsFx_reads_empty_lib (w : Worker) (lib : Ops.Library) :
    ∀ (ss : List Statement), (∀ s ∈ ss, ∀ f, (stmtFx w s lib).reads f = ∅) →
      ∀ f, (stmtsFx w ss lib).reads f = ∅
  | [], _, _ => rfl
  | s :: ss, h, f => by
    have ih := stmtsFx_reads_empty_lib w lib ss (fun t ht => h t (List.mem_cons_of_mem s ht))
    simp only [stmtsFx, Fx.seq, h s List.mem_cons_self f, Set.empty_union]
    split <;> simp [ih]

/-- A read-free cursor's effect reads no cell in any frame, even when a thread-local
`pending : Option LocalWord` write-back is present. -/
theorem effect_reads_emptyW {w : Worker} {lib : Ops.Library} {p : Cursor}
    (hrf : ReadFreeW w lib p) (f : Expr.Frame) : (p.effect w lib).reads f = ∅ := by
  have hsplit : ReadFreeCodeW w lib p.signals (p.code ++ p.rest) := by
    rw [← todo_split]; exact hrf
  obtain ⟨hcode, -⟩ := readFreeW_split (code_local p) hsplit
  rw [effect_eq_lib]
  split
  · rfl
  · simp only [Fx.seq, writeback_reads_empty, Set.empty_union]
    split
    · exact stmtsFx_reads_empty_lib w lib p.code hcode _
    · rfl

/-- **ReadFree (segment, arbitrary `Worker` and `Ops.Library`).** A read-free cursor has an
empty segment read footprint and state-independent `after` (up to memory) under
`SameLocal w.agent`. -/
theorem after_readFreeW_lib {w : Worker} {lib : Ops.Library} {p : Cursor}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) (hrf : ReadFreeW w lib p) :
    (∀ σ, (p.segment w lib).reads σ = ∅) ∧
    (∀ {σ τ : DistState} {f : Expr.Frame}, DistState.SameLocal w.agent σ τ →
      p.after w σ lib = .ok f →
      ∃ υ, p.after w τ lib = .ok { f with memory := υ } ∧
        DistState.AgreesOn ((p.segment w lib).writes σ) f.memory υ ∧
        DistState.SameLocal w.agent f.memory υ) := by
  have hreads : ∀ σ, (p.segment w lib).reads σ = ∅ := fun σ => effect_reads_emptyW hrf (p.frame σ)
  refine ⟨hreads, fun {σ τ f} hl h => ?_⟩
  have hag : DistState.AgreesOn ((p.segment w lib).reads σ) σ τ := by
    rw [hreads]; intro _ hp; simp at hp
  exact after_determine_lib hk ha hag hl h

/-- **ReadFree (step 2.4, arbitrary `Worker`).** Thread-worker generalization of
`CursorMeta.next_readFree`. -/
theorem next_readFreeW {w : Worker} {p : Cursor} (ha : AllocsScoped w)
    (hrf : ReadFreeW w (Ops.libraryAt w.mode w.support w.rounding) p) :
    (∀ σ, (p.segment w).reads σ = ∅) ∧
    (∀ {σ τ : DistState} {f : Expr.Frame}, DistState.SameLocal w.agent σ τ →
      p.after w σ = .ok f →
      p.next w τ = p.next w σ ∧ ∃ υ, p.after w τ = .ok { f with memory := υ }) ∧
    (∀ {σ : DistState} {s : Statement} {q : Cursor}, p.next w σ = .ok (some (s, q)) →
      ReadFreeCodeW w (Ops.libraryAt w.mode w.support w.rounding) q.signals (s :: q.todo)) := by
  have hsplit : ReadFreeCodeW w (Ops.libraryAt w.mode w.support w.rounding) p.signals
      (p.code ++ p.rest) := by
    rw [← todo_split]; exact hrf
  obtain ⟨-, hrest⟩ := readFreeW_split (code_local p) hsplit
  have hreads : ∀ σ, (p.segment w).reads σ = ∅ := fun σ => effect_reads_emptyW hrf (p.frame σ)
  refine ⟨hreads, fun {σ τ f} hl h => ?_, fun {σ s q} h => ?_⟩
  · have hag : DistState.AgreesOn ((p.segment w).reads σ) σ τ := by
      rw [hreads]; intro _ hp; simp at hp
    obtain ⟨υ, hυ, -⟩ := after_determine ha hag hl h
    exact ⟨next_determine ha hag hl h, υ, hυ⟩
  · obtain ⟨f, -, hr⟩ := next_okW h
    cases hrr : p.rest with
    | nil => simp [hrr] at hr
    | cons s' ss =>
      simp only [hrr, Option.some.injEq, Prod.mk.injEq] at hr
      obtain ⟨rfl, rfl⟩ := hr
      rw [hrr] at hrest
      exact hrest

/-- **ReadFree, guard (arbitrary `Worker` and `Ops.Library`).** Every continuation of a guard
cut on a read-free site and rest is read-free. -/
theorem guardCut_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor} {s : Statement}
    {a : Agent} {p : Addr} {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.guardCut s a p reading mode = .ok n) : Conts (ReadFreeW w lib) n := by
  obtain ⟨hsite, c, yes, no, hform, rfl⟩ := guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok { q with todo := (if b then yes else no) ++ q.todo })
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  have hrest := hrf.tail
  have harms : ReadFreeCodeW w lib q.signals yes ∧ ReadFreeCodeW w lib q.signals no := by
    rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
    · cases hrf with
      | stmt hs => rw [hs] at hsite; cases hsite
      | branch _ hy hn => exact ⟨hy, hn⟩
      | cut _ hb => exact absurd rfl (hb _ _ _)
    · cases hrf with
      | stmt hs => rw [hs] at hsite; cases hsite
      | whileLoop hs hb => exact ⟨hb.append (.whileLoop hs hb .nil), .nil⟩
      | cut _ _ hw => exact absurd rfl (hw _ _)
  show ReadFreeCodeW w lib q.signals ((if b then yes else no) ++ q.todo)
  cases b
  · exact harms.2.append hrest
  · exact harms.1.append hrest

/-- **ReadFree, atomic update (arbitrary `Worker` and `Ops.Library`).** Every continuation of an
atomic cut of a read-free cursor is read-free. -/
theorem atomCut_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor} {s : Statement}
    {a : Agent} {p : Addr} {scope sem : String} {delta : BitVec 32}
    {n : Next (Except String Cursor)} (hrf : ReadFreeW w lib q)
    (h : q.atomCut s a p scope sem delta = some n) : Conts (ReadFreeW w lib) n := by
  obtain ⟨e, k, rfl, hw⟩ := atomCut_workRuns h
  intro vs q' hq
  obtain ⟨htodo, hsig, -⟩ := hw vs q' hq
  unfold ReadFreeW
  rw [htodo, hsig]
  exact hrf

/-- **ReadFree (`Cursor.program`).** For `Cursor.program w layout lib`, a read-free cursor has
empty read footprint, and its `next` and `run` depend only on `SameLocal w.agent` (independent
of memory). -/
theorem program_readFree {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hrf : ReadFreeW w lib p) :
    (∀ σ, ((Cursor.program w layout lib).segment (.ok p)).reads σ = ∅) ∧
    (∀ {σ τ σ' : DistState}, DistState.SameLocal w.agent σ τ →
      ((Cursor.program w layout lib).segment (.ok p)).run σ = some σ' →
      (Cursor.program w layout lib).next (.ok p) τ =
        (Cursor.program w layout lib).next (.ok p) σ ∧
      ∃ τ', ((Cursor.program w layout lib).segment (.ok p)).run τ = some τ' ∧
        DistState.AgreesOn (((Cursor.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
        DistState.SameLocal w.agent σ' τ') := by
  have hreads : ∀ σ, ((Cursor.program w layout lib).segment (.ok p)).reads σ = ∅ := fun σ => by
    show (p.checkedEffect w layout lib).reads (p.frame σ) = ∅
    rw [checkedEffect_reads_eq]
    exact effect_reads_emptyW hrf (p.frame σ)
  refine ⟨hreads, fun {σ τ σ'} hl hrun => ?_⟩
  obtain ⟨p', f, hp, haf, hmem, hcut⟩ := program_run_lib hrun
  cases hp
  have hag : DistState.AgreesOn ((p.segment w lib).reads σ) σ τ := by
    show DistState.AgreesOn ((p.effect w lib).reads (p.frame σ)) σ τ
    rw [effect_reads_emptyW hrf]; intro _ h; simp at h
  obtain ⟨υ, hυ, hagw, hlw⟩ := after_determine_lib hk ha hag hl haf
  have hcut' : p.cutAfter w layout { f with memory := υ } =
      .ok ((Cursor.program w layout lib).next (.ok p) σ) := by
    simpa only [Nested.cutAfter_memory] using hcut
  refine ⟨?_, υ, ?_, ?_, ?_⟩
  · show (do let f' ← p.after w τ lib; p.cutAfter w layout f').toOption.getD .finish = _
    rw [hυ]
    show (p.cutAfter w layout { f with memory := υ }).toOption.getD .finish = _
    rw [hcut']
    rfl
  · change ((p.checkedEffect w layout lib).run (p.frame τ)).toOption.map (·.memory) = some υ
    rw [checked_run_lib]
    simp only [hυ, hcut', bind, Except.bind, pure, Except.pure, Except.toOption, Option.map]
  · rw [← hmem]
    simpa only [Cursor.program, Fx.segment, checkedEffect_writes_eq] using hagw
  · rw [← hmem]
    exact hlw

end Cursor

namespace Nested

/-- Read-free statement lists for `Nested.program`, extending `ReadFreeCodeW` with local
non-site branches whose condition reads no memory and whose arms are read-free (even when
communication sites are nested inside an arm, as in D1's `if tx == 0: T.st(...)`). -/
inductive NestedReadFreeCodeW (w : Worker) (lib : Ops.Library) (signals : List Name) :
    List Statement → Prop
  | nil : NestedReadFreeCodeW w lib signals []
  | stmt {s : Statement} {ss : List Statement} (hs : Cursor.site signals s = Bool.false)
      (hnb : (match s with
        | .branch _ yes no =>
          Macro.anyNestedList (Cursor.site signals) yes ||
            Macro.anyNestedList (Cursor.site signals) no
        | _ => Bool.false) = Bool.false)
      (hr : ∀ f, (stmtFx w s lib).reads f = ∅) (t : NestedReadFreeCodeW w lib signals ss) :
      NestedReadFreeCodeW w lib signals (s :: ss)
  | localBranch {c : Value} {yes no ss : List Statement}
      (hs : Cursor.site signals (.branch c yes no) = Bool.false)
      (hc : ∀ f, Expr.evalReads f c = ∅)
      (hr : ∀ f, (stmtFx w (.branch c yes no) lib).reads f = ∅)
      (hy : NestedReadFreeCodeW w lib signals yes) (hn : NestedReadFreeCodeW w lib signals no)
      (t : NestedReadFreeCodeW w lib signals ss) :
      NestedReadFreeCodeW w lib signals (.branch c yes no :: ss)
  | site {s : Statement} {ss : List Statement} (hs : Cursor.site signals s = Bool.true)
      (t : NestedReadFreeCodeW w lib signals ss) :
      NestedReadFreeCodeW w lib signals (s :: ss)

/-- A cursor whose statements are nested-read-free under `(w, lib)`. -/
def NestedReadFreeW (w : Worker) (lib : Ops.Library) (p : Cursor) : Prop :=
  NestedReadFreeCodeW w lib p.signals p.todo

theorem NestedReadFreeCodeW.append {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, NestedReadFreeCodeW w lib signals xs →
      NestedReadFreeCodeW w lib signals ys → NestedReadFreeCodeW w lib signals (xs ++ ys)
  | [], _, _, hy => hy
  | _ :: _, _, hx, hy => by
    cases hx with
    | stmt hs hnb hr t => exact .stmt hs hnb hr (t.append hy)
    | localBranch hs hc hr h1 h2 t => exact .localBranch hs hc hr h1 h2 (t.append hy)
    | site hs t => exact .site hs (t.append hy)

private theorem nestedReadFree_split {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, (∀ s ∈ xs, Cursor.site signals s = Bool.false) →
      NestedReadFreeCodeW w lib signals (xs ++ ys) →
      ∀ s ∈ xs, ∀ f, (stmtFx w s lib).reads f = ∅
  | [], _, _, _ => by simp
  | x :: xs, ys, hl, h => by
    have hx := hl x (by simp)
    have rest := fun s hs => hl s (List.mem_cons_of_mem x hs)
    cases h with
    | stmt _ _ hr t =>
      intro s hs
      rcases List.mem_cons.mp hs with rfl | hs
      · exact hr
      · exact nestedReadFree_split rest t s hs
    | localBranch _ _ hr _ _ t =>
      intro s hs
      rcases List.mem_cons.mp hs with rfl | hs
      · exact hr
      · exact nestedReadFree_split rest t s hs
    | site hs => simp [hs] at hx

private theorem walkL_reads_empty {w : Worker} {lib : Ops.Library} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} :
    ∀ (l after : List Statement) (K : Walk),
      NestedReadFreeCodeW w lib signals l →
      (∀ f, K.reads f = ∅) →
      ∀ f, (walkL w signals chk l after K lib).reads f = ∅ := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hK f
  cases l with
  | nil => exact hK f
  | cons s ss =>
    have hss : ∀ g, (walkL w signals chk ss after K lib).reads g = ∅ := by
      have ht : NestedReadFreeCodeW w lib signals ss := by cases hl <;> assumption
      exact ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K ht hK
    show (walkS w signals chk s (ss ++ after) (walkL w signals chk ss after K lib) lib).reads f = ∅
    cases hl with
    | @stmt s _ hs hnb hr _ =>
      cases s
      case branch c yes no =>
        simp only [walkS, hs, hnb, Bool.false_eq_true, ↓reduceIte, Walk.seq, Fx.seq, hr f,
          Set.empty_union]
        split
        · exact hss _
        · rfl
      all_goals
        simp only [walkS, plain, hs, Bool.false_eq_true, ↓reduceIte]
        split
        · rfl
        · simp only [Walk.seq, Fx.seq, hr f, Set.empty_union]
          split
          · exact hss _
          · rfl
    | @localBranch c yes no _ hs hc hr hy hno _ =>
      simp only [walkS, hs, Bool.false_eq_true, ↓reduceIte]
      split
      · simp only [Walk.cond, Fx.cond, hc f, Set.empty_union]
        cases Expr.eval f c with
        | error _ => rfl
        | ok v =>
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno hss f
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hy hss f
          | _ => rfl
      · simp only [Walk.seq, Fx.seq, hr f, Set.empty_union]
        split
        · exact hss _
        · rfl
    | @site s _ hs _ =>
      cases s <;> (simp [walkS, plain, hs, Walk.leaf, Fx.cond, Fx.ok]; split <;> rfl)

/-- A nested-read-free cursor's walk reads no cell in any frame. -/
theorem walk_reads_empty {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hrf : NestedReadFreeW w lib p) (f : Expr.Frame) :
    (Nested.walk w layout p lib).reads f = ∅ := by
  unfold Nested.walk
  split
  · simp only [Walk.seq, Fx.seq, Cursor.writeback_reads_empty, Set.empty_union]
    split
    · refine walkL_reads_empty p.todo [] _ hrf (fun g => ?_) _
      simp only [Walk.leaf, Fx.cond, Fx.ok, Set.empty_union]
      split <;> rfl
    · rfl
  · rename_i hflat
    show (p.checkedEffect w layout lib).reads f = ∅
    rw [Cursor.checkedEffect_reads_eq, Cursor.effect_eq_lib, if_neg hflat]
    simp only [Fx.seq, Cursor.writeback_reads_empty, Set.empty_union]
    have hsplit : NestedReadFreeCodeW w lib p.signals (p.code ++ p.rest) := by
      rw [← Cursor.todo_split]; exact hrf
    have hcode := nestedReadFree_split (Cursor.code_local p) hsplit
    split
    · exact Cursor.stmtsFx_reads_empty_lib w lib p.code hcode _
    · rfl

/-- **ReadFree (`Nested.program`).** For `Nested.program w layout lib`, a nested-read-free
cursor (including sites nested under read-free local branches such as D1's `afterBarrier`)
has empty segment read footprint, and its `next` and `run` depend only on `SameLocal w.agent`. -/
theorem program_readFree {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hrf : NestedReadFreeW w lib p) :
    (∀ σ, ((Nested.program w layout lib).segment (.ok p)).reads σ = ∅) ∧
    (∀ {σ τ σ' : DistState}, DistState.SameLocal w.agent σ τ →
      ((Nested.program w layout lib).segment (.ok p)).run σ = some σ' →
      (Nested.program w layout lib).next (.ok p) τ =
        (Nested.program w layout lib).next (.ok p) σ ∧
      ∃ τ', ((Nested.program w layout lib).segment (.ok p)).run τ = some τ' ∧
        DistState.AgreesOn (((Nested.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
        DistState.SameLocal w.agent σ' τ') := by
  have hreads : ∀ σ, ((Nested.program w layout lib).segment (.ok p)).reads σ = ∅ := fun σ =>
    walk_reads_empty hrf (p.frame σ)
  refine ⟨hreads, fun {σ τ σ'} hl hrun => ?_⟩
  obtain ⟨p', f, r, hp, hwalk, hmem, -⟩ := Nested.program_run_lib hrun
  cases hp
  have hag : DistState.AgreesOn ((Nested.walk w layout p lib).reads (p.frame σ)) σ τ := by
    rw [walk_reads_empty hrf]; intro _ h; simp at h
  have hnext := Nested.next_determine_lib hk ha hag hl hwalk
  have hsound := (Nested.walk_sound_lib hk ha layout p).fx
  have hfx : (Nested.walk w layout p lib).fx.run (p.frame σ) = .ok f := by
    show Prod.fst <$> (Nested.walk w layout p lib).run (p.frame σ) = .ok f
    rw [hwalk]; rfl
  obtain ⟨-, -, hdet⟩ := hsound.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, hagw, hlw⟩ := hdet f hfx
  refine ⟨hnext, υ, ?_, ?_, ?_⟩
  · have hυ' : (Nested.walk w layout p lib).fx.run (p.frame τ) = .ok { f with memory := υ } := hυ
    change ((Nested.walk w layout p lib).fx.run (p.frame τ)).toOption.map (·.memory) = some υ
    rw [hυ']
    rfl
  · rw [← hmem]; exact hagw
  · rw [← hmem]; exact hlw

end Nested

/-! ## Axiom cleanliness audit for every headline theorem -/

#axiomsClean VeriTile.TileLang.Scale.Cursor.after_frameW
#axiomsClean VeriTile.TileLang.Scale.Cursor.next_frameW
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfter_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.program_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.program_frame
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.after_workRunsW
#axiomsClean VeriTile.TileLang.Scale.Cursor.next_workRunsW
#axiomsClean VeriTile.TileLang.Scale.Cursor.guardCut_branch_workRunsW
#axiomsClean VeriTile.TileLang.Scale.Cursor.guardCut_while_unfoldW
#axiomsClean VeriTile.TileLang.Scale.Cursor.atomCut_workRunsW
#axiomsClean VeriTile.TileLang.Scale.Cursor.program_workRuns
#axiomsClean VeriTile.TileLang.Scale.Nested.program_workRuns
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_workRuns
#axiomsClean VeriTile.TileLang.Scale.Cursor.after_validWorkW
#axiomsClean VeriTile.TileLang.Scale.Cursor.next_validWorkW
#axiomsClean VeriTile.TileLang.Scale.Cursor.guardCut_validWorkW
#axiomsClean VeriTile.TileLang.Scale.Cursor.atomCut_validWorkW
#axiomsClean VeriTile.TileLang.Scale.Cursor.program_validWork
#axiomsClean VeriTile.TileLang.Scale.Nested.program_validWork
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_validWork
#axiomsClean VeriTile.TileLang.Scale.Cursor.readFreeW_iff_readFree_cta
#axiomsClean VeriTile.TileLang.Scale.Cursor.after_readFreeW_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.next_readFreeW
#axiomsClean VeriTile.TileLang.Scale.Cursor.guardCut_readFreeW
#axiomsClean VeriTile.TileLang.Scale.Cursor.atomCut_readFreeW
#axiomsClean VeriTile.TileLang.Scale.Cursor.program_readFree
#axiomsClean VeriTile.TileLang.Scale.Nested.program_readFree

end VeriTile.TileLang.Scale
