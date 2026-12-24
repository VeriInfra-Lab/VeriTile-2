import VeriTile.TileLang.Scale.CursorMeta

/-! UNSIGNED (#2804 F2). The cursor metatheorems for the `T.wait_*` cut arms of
`Cursor.resolveCut`. They extend `CursorMeta.lean` to the new arms as new statements; no
existing statement changes.

- **Admission** (`resolveCut_wait_*`): the six calls are resolved by `resolveWait` with
  their relation.
- **ValidWork** (`resolveWait_spec`): a successful cut emits one group with one member,
  issued by the given agent: one wait on the declared int32 signal word the `value` operand
  names, moved to the peer by `MemCut.peer`, whose layout is `int32`. Its comparison and
  threshold come from `WaitCut.threshold`, so they hold exactly when the signed source
  comparison does (`WaitCut.threshold_holds`). Its mode is `Comm.waitMode` of the pin strings
  (`WaitCut.strings`, `WaitCut.strings_deepEP`). The continuation is the cursor itself for
  every result list.
- **KeepsSignals** (`resolveWait_keeps`) and **ReadFree** (`resolveWait_readFree`). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

open private scaleArg? from VeriTile.TileLang.DSL.Accepted
open private wordAt from VeriTile.TileLang.Scale.Cursor

/-! ## Admission -/

theorem resolveCut_wait_eq (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.wait_eq args) a layout = q.resolveWait a .eq args layout := by
  simp [resolveCut]

theorem resolveCut_wait_ne (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.wait_ne args) a layout = q.resolveWait a .ne args layout := by
  simp [resolveCut]

theorem resolveCut_wait_ge (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.wait_ge args) a layout = q.resolveWait a .ge args layout := by
  simp [resolveCut]

theorem resolveCut_wait_le (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.wait_le args) a layout = q.resolveWait a .le args layout := by
  simp [resolveCut]

theorem resolveCut_wait_gt (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.wait_gt args) a layout = q.resolveWait a .gt args layout := by
  simp [resolveCut]

theorem resolveCut_wait_lt (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCut (.invoke `T.wait_lt args) a layout = q.resolveWait a .lt args layout := by
  simp [resolveCut]

/-! ## ValidWork -/

private theorem lowerWait_single {r : Comm.Relation} {scope sem : String} {x : Primitive.Args}
    {e : Event} (h : Comm.lowerWait r scope sem x = some (.events [e])) :
    ∃ m, Comm.waitMode scope sem = some m ∧ e = .wait (.word x.word) r.cmp x.value (Primitive.Ordering.cuda.mode m) := by
  cases hm : Comm.waitMode scope sem with
  | none => simp [Comm.lowerWait, hm] at h
  | some m =>
    rw [Comm.lowerWait_eq hm] at h
    simp only [Option.some.injEq, Primitive.Instance.events.injEq, List.cons.injEq, and_true] at h
    exact ⟨m, rfl, h.symm⟩

/-- **ValidWork, wait.** A successful `T.wait_<rel>` cut emits one wait, by `a`, on the
declared int32 signal word moved to the peer operand, with an `int32` layout. Its relation
and threshold are `WaitCut.threshold` of the source threshold, its mode is `Comm.waitMode`
of the pin strings, and the continuation is the cursor itself. -/
theorem resolveWait_spec {q : Cursor} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : q.resolveWait a rel args layout = .ok n) :
    ∃ word w pe p e r t scope sem m, scaleArg? args `value 0 = some word ∧
      wordAt q word = .ok w ∧ MemCut.peer a q.names w.base pe = .ok p ∧
      layout p = some .int32 ∧
      WaitCut.strings q.names rel (scaleArg? args `scope 3) (scaleArg? args `semantics 4) =
        .ok (scope, sem) ∧ Comm.waitMode scope sem = some m ∧
      WaitCut.threshold rel e = .ok (r, t) ∧
      n = .emitGroup ⟨a, .wait (.word p) r.cmp t (Primitive.Ordering.cuda.mode m), .noValue⟩ []
        (fun _ => .ok q) := by
  unfold resolveWait at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    obtain ⟨m, hm, rfl⟩ := lowerWait_single ‹Comm.lowerWait _ _ _ _ = some _›
    cases h
    exact ⟨_, _, _, _, _, _, _, _, _, m, ‹_›, ‹_›, ‹_›, ‹_›, ‹_›, hm, ‹_›, rfl⟩

/-! ## KeepsSignals and ReadFree -/

theorem resolveWait_keeps {q : Cursor} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : q.resolveWait a rel args layout = .ok n) :
    Conts (fun q' => q' = q) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := resolveWait_spec h
  intro vs x hx
  cases hx
  rfl

/-- **ReadFree, wait.** The continuation of a wait cut of a read-free site and rest is
read-free. -/
theorem resolveWait_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolveWait a rel args layout = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := resolveWait_spec h
  intro vs x hx
  cases hx
  exact hrf.tail

end Cursor
end VeriTile.TileLang.Scale
