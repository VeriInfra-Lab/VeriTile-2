import VeriTile.TileLang.Scale.GetBlockCutMeta

/-! UNSIGNED (#2596). Multi-step `T.get_block` inside `T.serial` loops (`Unroll.programWithGetBlockMulti`,
`Unroll.threadLaunchWithGetBlockMulti`, `Unroll.threadLaunchLibWithGetBlockMulti`), leaving
`Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`, `GetBlockCut.lean`, `GetBlockCutMeta.lean`,
and every frozen definition completely untouched.

### Why `Unroll.programWithGetBlock` stops after step 0 inside `T.serial`

Frozen `Unroll.exitAt` (DL-123) checks exact lexical equality `c.names = g.names ∧ c.fixed = g.fixed ∧
c.floats = g.floats` when a cut continuation leaves a unit-iteration scope `unit i v (Rb ++ c.todo)`.
A multi-step `T.get_block` cut (`Cursor.resolveGetBlock`) tracks element progress across events by
prepending two `PutCut.reserved` bindings (`PutCut.stepName` = `#put_warp_step` and
`PutCut.valueName` = `#put_warp_value`) via `Cursor.putNext`. After step 0 (the first plain load),
`c.names` carries those two reserved bindings whereas `g.names` does not, so `Unroll.exitAt`
refuses the continuation fail-closed with `Unroll.scopeRefusal`.

### Narrow DL-123 widening (`Unroll.exitAtWithGetBlock`)

This module introduces `Unroll.exitAtWithGetBlock` (extending `Unroll.exitAt` in `namespace Unroll`):
- Checks `PutCut.clear c.names = PutCut.clear g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats`.
  Every non-reserved binding (user variables, loop binders, buffer regions), `fixed`, and `floats`
  remains checked identically to frozen `Unroll.exitAt`; any mutation of a non-reserved name is
  still refused with `Unroll.scopeRefusal` (`exitAtWithGetBlock_refuses_nonReserved`).
- Preserves ONLY `PutCut.reserved` progress bindings (`reservedOnly c.names`) onto
  `PutCut.clear f.names` across the unit-loop exit boundary, so the re-wrapped unit iteration
  `unit i v (Rb ++ c.todo)` resumes at step `k + 1` until `Cursor.putDone` clears all reserved
  bindings after the thread's final store.
- `Unroll.scopeStopWithGetBlock` delegates directly to `Unroll.scopeStop`: `PutCut.reserved`
  bindings are only introduced at distributed cut continuations and are cleared by `putDone`
  before any subsequent local body walk, so `scopeStop` requires no widening.
- Sequential meaning (`exit_run` / `exitAtWithGetBlock_run`): `exitAtWithGetBlock_run` proves the
  exact counterpart of `Unroll.exitAt_run` whenever `f`, `g`, and `c` carry no `PutCut.reserved`
  bindings (all single-step cuts and every completed `T.get_block` after `putDone`). Mid-transfer
  cursors carrying active `PutCut.reserved` bindings represent in-flight distributed cut progress
  rather than sequential `stmtsFx` frames, so sequential `exit_run` applies once `putDone` clears
  those reserved progress bindings.

### Agreement with frozen `Unroll.program`

- `walkWithGetBlockMulti_eq_walk` and `programWithGetBlockMulti_segment_eq`: whenever
  `GetBlockCut.noGetBlockList p.todo`, `walkWithGetBlockMulti` equals frozen `Unroll.walk` and
  `programWithGetBlockMulti.segment (.ok p)` equals `(Unroll.program ctx layout lib).segment (.ok p)`
  unconditionally (even when `p.todo` contains `T.serial` loops, because `check` inspects only
  cut success/error and `mapNext` preserves `.ok`/`.error`).
- `programWithGetBlockMulti_next_eq`: under `GetBlockCut.noGetBlockList p.todo` AND
  `hnoLoop : Macro.anyNestedList (loopHides p.signals) p.todo = Bool.false ∨
  Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false`,
  `programWithGetBlockMulti.next (.ok p) σ` equals `(Unroll.program ctx layout lib).next (.ok p) σ`.
  The `hnoLoop` premise is exact: on a `T.serial` loop hiding another `PutCut`-based site (such as
  `T.put_warp`), `cutInWithGetBlockMulti` wraps unit-loop continuations with `exitAtWithGetBlock`
  instead of frozen `Unroll.exitAt`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace GetBlockCut

/-- Syntactic predicate matching a `T.get_block` invocation statement. -/
def isGetBlockStmt : Statement → Bool
  | .invoke `T.get_block _ => Bool.true
  | _ => Bool.false

/-- `s` contains no `T.get_block` invocation at any nesting depth. -/
def noGetBlockStmt (s : Statement) : Prop :=
  Macro.anyNested isGetBlockStmt s = Bool.false

/-- `ss` contains no `T.get_block` invocation at any nesting depth. -/
def noGetBlockList (ss : List Statement) : Prop :=
  Macro.anyNestedList isGetBlockStmt ss = Bool.false

private theorem isGetBlockStmt_false_ne {s : Statement} (h : isGetBlockStmt s = Bool.false) :
    ∀ args, s ≠ .invoke `T.get_block args := by
  intro args hs
  subst hs
  cases h

private theorem noGetBlockStmt_self {s : Statement} (h : noGetBlockStmt s) :
    isGetBlockStmt s = Bool.false := by
  unfold noGetBlockStmt at h
  cases s <;> simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  all_goals first | exact h | exact h.1 | exact h.1.1

private theorem siteWithGetBlock_eq_site_of_noGetBlock {signals : List Name} {s : Statement}
    (h : noGetBlockStmt s) :
    Cursor.siteWithGetBlock signals s = Cursor.site signals s :=
  Cursor.siteWithGetBlock_other signals s (isGetBlockStmt_false_ne (noGetBlockStmt_self h))

private theorem resolveCutWithGetBlock_eq_of_noGetBlock (q : Cursor) {s : Statement} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (h : noGetBlockStmt s) :
    q.resolveCutWithGetBlock s a layout = q.resolveCut s a layout :=
  q.resolveCutWithGetBlock_other s a layout (isGetBlockStmt_false_ne (noGetBlockStmt_self h))

mutual
private theorem anyNested_siteWithGetBlock_eq (signals : List Name) :
    ∀ s, noGetBlockStmt s →
      Macro.anyNested (Cursor.siteWithGetBlock signals) s =
        Macro.anyNested (Cursor.site signals) s
  | .branch c yes no, h => by
    unfold noGetBlockStmt at h
    simp only [Macro.anyNested, isGetBlockStmt, Bool.false_or, Bool.or_eq_false_iff] at h
    have hs : Cursor.siteWithGetBlock signals (.branch c yes no) =
        Cursor.site signals (.branch c yes no) := rfl
    simp only [Macro.anyNested, hs, anyNestedList_siteWithGetBlock_eq signals yes h.1,
      anyNestedList_siteWithGetBlock_eq signals no h.2]
  | .loop bs it args body, h => by
    unfold noGetBlockStmt at h
    simp only [Macro.anyNested, isGetBlockStmt, Bool.false_or] at h
    have hs : Cursor.siteWithGetBlock signals (.loop bs it args body) =
        Cursor.site signals (.loop bs it args body) := rfl
    simp only [Macro.anyNested, hs, anyNestedList_siteWithGetBlock_eq signals body h]
  | .kernel g bs body, h => by
    unfold noGetBlockStmt at h
    simp only [Macro.anyNested, isGetBlockStmt, Bool.false_or] at h
    have hs : Cursor.siteWithGetBlock signals (.kernel g bs body) =
        Cursor.site signals (.kernel g bs body) := rfl
    simp only [Macro.anyNested, hs, anyNestedList_siteWithGetBlock_eq signals body h]
  | .role n body, h => by
    unfold noGetBlockStmt at h
    simp only [Macro.anyNested, isGetBlockStmt, Bool.false_or] at h
    have hs : Cursor.siteWithGetBlock signals (.role n body) =
        Cursor.site signals (.role n body) := rfl
    simp only [Macro.anyNested, hs, anyNestedList_siteWithGetBlock_eq signals body h]
  | .whileLoop c body, h => by
    unfold noGetBlockStmt at h
    simp only [Macro.anyNested, isGetBlockStmt, Bool.false_or] at h
    have hs : Cursor.siteWithGetBlock signals (.whileLoop c body) =
        Cursor.site signals (.whileLoop c body) := rfl
    simp only [Macro.anyNested, hs, anyNestedList_siteWithGetBlock_eq signals body h]
  | s@(.assign ..), h | s@(.annotate ..), h | s@(.update ..), h | s@(.invoke ..), h
  | s@(.ret ..), h | s@(.assertStatic ..), h | s@.breakLoop, h | s@.continueLoop, h => by
    simp only [Macro.anyNested, siteWithGetBlock_eq_site_of_noGetBlock h]

private theorem anyNestedList_siteWithGetBlock_eq (signals : List Name) :
    ∀ ss, noGetBlockList ss →
      Macro.anyNestedList (Cursor.siteWithGetBlock signals) ss =
        Macro.anyNestedList (Cursor.site signals) ss
  | [], _ => rfl
  | s :: ss, h => by
    unfold noGetBlockList at h
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNestedList, anyNested_siteWithGetBlock_eq signals s h.1,
      anyNestedList_siteWithGetBlock_eq signals ss h.2]
end

private theorem takeWhile_siteWithGetBlock_eq (signals : List Name) :
    ∀ ss, noGetBlockList ss →
      ss.takeWhile (fun s => !Cursor.siteWithGetBlock signals s) =
        ss.takeWhile (fun s => !Cursor.site signals s)
  | [], _ => rfl
  | s :: ss, h => by
    unfold noGetBlockList at h
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [List.takeWhile, siteWithGetBlock_eq_site_of_noGetBlock h.1]
    split
    · exact congrArg (s :: ·) (takeWhile_siteWithGetBlock_eq signals ss h.2)
    · rfl

private theorem dropWhile_siteWithGetBlock_eq (signals : List Name) :
    ∀ ss, noGetBlockList ss →
      ss.dropWhile (fun s => !Cursor.siteWithGetBlock signals s) =
        ss.dropWhile (fun s => !Cursor.site signals s)
  | [], _ => rfl
  | s :: ss, h => by
    unfold noGetBlockList at h
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [List.dropWhile, siteWithGetBlock_eq_site_of_noGetBlock h.1]
    split
    · exact dropWhile_siteWithGetBlock_eq signals ss h.2
    · rfl

private theorem noGetBlockList_takeWhile (p : Statement → Bool) :
    ∀ ss, noGetBlockList ss → noGetBlockList (ss.takeWhile p)
  | [], _ => rfl
  | s :: ss, h => by
    unfold noGetBlockList at h
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [List.takeWhile]
    split
    · show (Macro.anyNested isGetBlockStmt s || Macro.anyNestedList isGetBlockStmt (ss.takeWhile p)) = Bool.false
      simp only [h.1, Bool.false_or]
      exact noGetBlockList_takeWhile p ss h.2
    · rfl

private theorem noGetBlockList_dropWhile (p : Statement → Bool) :
    ∀ ss, noGetBlockList ss → noGetBlockList (ss.dropWhile p)
  | [], _ => rfl
  | s :: ss, h => by
    unfold noGetBlockList at h
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [List.dropWhile]
    split
    · exact noGetBlockList_dropWhile p ss h.2
    · show (Macro.anyNested isGetBlockStmt s || Macro.anyNestedList isGetBlockStmt ss) = Bool.false
      simp [h.1, h.2]

private theorem noGetBlockList_append {xs ys : List Statement}
    (hx : noGetBlockList xs) (hy : noGetBlockList ys) : noGetBlockList (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons s ss ih =>
    unfold noGetBlockList at hx ⊢
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hx
    simp only [List.cons_append, Macro.anyNestedList, hx.1, Bool.false_or]
    exact ih hx.2

end GetBlockCut

namespace Unroll

private def mapNext' {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

private theorem map_mapNext_unit {P Q : Type} (g : P → Q) (x : Except String (Next P)) :
    ((fun _ => ()) <$> (mapNext' g <$> x)) = ((fun _ => ()) <$> x) := by
  cases x <;> rfl

private theorem sizeOf_append_right_gbl {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem fx_ext_gbl {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem leaf_ok_gbl {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_gbl {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem dropWhile_head_gbl {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_gbl h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem restWithGetBlock_head' {p : Cursor} {s : Statement} {ss : List Statement}
    (h : p.restWithGetBlock = s :: ss) :
    Cursor.siteWithGetBlock p.signals s = Bool.true := by
  have := dropWhile_head_gbl (P := fun s => !Cursor.siteWithGetBlock p.signals s) h
  simpa using this

private theorem resume_restWithGetBlock' (p : Cursor) :
    (Nested.resume p p.restWithGetBlock).restWithGetBlock = p.restWithGetBlock := by
  cases h : p.restWithGetBlock with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.siteWithGetBlock p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [restWithGetBlock_head' h])

private theorem checkedWithGetBlock_ok' {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWithGetBlock ctx layout lib).run f = .ok g) :
    (p.effectWithGetBlock ctx lib).run f = .ok g ∧ ∃ e, p.cutAfterWithGetBlock ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

private theorem siteWithGetBlock_not_replayable' {signals : List Name} {t : Statement}
    (ht : Cursor.siteWithGetBlock signals t = Bool.true) : replayable t = Bool.false := by
  cases t
  case assign dst v =>
    cases dst
    case «variable» id =>
      cases v
      case call callee args =>
        unfold replayable
        split
        · rename_i id' he
          cases he
          simp [Cursor.siteWithGetBlock, Cursor.site] at ht
        · rename_i id' v' _ he
          cases he
          rfl
        · rfl
      all_goals simp [Cursor.siteWithGetBlock, Cursor.site] at ht
    all_goals simp [replayable]
  all_goals simp [replayable]

private theorem unitWithGetBlock_not_replayable' {signals : List Name} {t : Statement}
    (ht : (unitHeadWithGetBlock? signals t).isSome = Bool.true) : replayable t = Bool.false := by
  cases t
  case loop => rfl
  all_goals simp [unitHeadWithGetBlock?] at ht

private theorem split_replay_gbl {t : Statement} (ht : replayable t = Bool.false) :
    ∀ (Rb S : List Statement), Rb.all replayable = Bool.true →
      (Rb ++ t :: S).dropWhile replayable = t :: S ∧ (Rb ++ t :: S).takeWhile replayable = Rb
  | [], S, _ => by simp [ht]
  | s :: ss, S, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := split_replay_gbl ht ss S h.2
    simp [h.1, h1, h2]

private theorem unitWithGetBlock_stop' {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : Cursor.siteWithGetBlock signals t = Bool.true) (hr : (Macro.rebinds t).isEmpty = Bool.true) :
    unitHeadWithGetBlock? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_gbl (siteWithGetBlock_not_replayable' ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithGetBlock?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hr, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

private theorem unitWithGetBlock_stop_nested' {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : (unitHeadWithGetBlock? signals t).isSome = Bool.true) :
    unitHeadWithGetBlock? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_gbl (unitWithGetBlock_not_replayable' ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithGetBlock?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

/-! ## Part 1: Narrow DL-123 Widening (`exitAtWithGetBlock`) and `scopeStopWithGetBlock` -/

/-- Retain ONLY `PutCut.reserved` progress bindings (`#put_warp_step`, `#put_warp_value`) from a
lexical binding list, preserving their order. -/
def reservedOnly (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun x => PutCut.reserved x.1

/-- If `PutCut.clear names = names`, then `names` contains no `PutCut.reserved` bindings. -/
theorem reservedOnly_eq_nil_of_clear_eq : ∀ {names : List (Name × Expr.Scalar)},
    PutCut.clear names = names → reservedOnly names = []
  | [], _ => rfl
  | x :: xs, h => by
    unfold PutCut.clear at h
    rw [List.filter_cons] at h
    cases hr : PutCut.reserved x.1
    · simp only [hr, Bool.not_false, ↓reduceIte, List.cons.injEq, true_and] at h
      simp only [reservedOnly, List.filter_cons, hr, Bool.false_eq_true, ↓reduceIte]
      exact reservedOnly_eq_nil_of_clear_eq h
    · simp only [hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
      have hlen := congrArg List.length h
      have hle : (xs.filter fun y => !PutCut.reserved y.1).length ≤ xs.length :=
        List.length_filter_le _ _
      simp only [List.length_cons] at hlen
      omega

/-- UNSIGNED (#2596, DL-123 widening ONLY for `PutCut.reserved`). Leave the scope of iteration `v`
after a cut resolved in scope frame `g` (rebuilt by `Rb` from `f`):
- Checks `PutCut.clear c.names = PutCut.clear g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats`.
  Any non-reserved binding mutation, fixed-name change, or float-table change is refused fail-closed
  with `Unroll.scopeRefusal`, identical to frozen `Unroll.exitAt`.
- Attaches ONLY `reservedOnly c.names` (`#put_warp_step`, `#put_warp_value`) onto `PutCut.clear f.names`
  so a multi-step `T.get_block` inside a `T.serial` loop preserves its step/value progress across
  events without leaking any user binding out of iteration scope.
- Sequential `exit_run` counterpart: proved in `exitAtWithGetBlock_run` for `PutCut.reserved`-free
  cursors (all single-step cuts and every completed `T.get_block` after `putDone`). Mid-transfer
  cursors carrying active `PutCut.reserved` bindings represent in-flight distributed cut progress
  rather than sequential `stmtsFx` frames. -/
noncomputable def exitAtWithGetBlock (f g : Expr.Frame) (i : Name) (v : Nat)
    (Rb ss : List Statement) (c : Cursor) : Except String Cursor :=
  if PutCut.clear c.names = PutCut.clear g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats then
    .ok { exitTo f i v ss c with
          names := reservedOnly c.names ++ PutCut.clear f.names,
          todo := unit i v (Rb ++ c.todo) :: ss }
  else .error scopeRefusal

/-- When `f`, `g`, and `c` carry no `PutCut.reserved` bindings, `exitAtWithGetBlock` agrees
identically with frozen `Unroll.exitAt`. -/
theorem exitAtWithGetBlock_eq_exitAt {f g : Expr.Frame} (i : Name) (v : Nat)
    (Rb ss : List Statement) {c : Cursor}
    (hf : PutCut.clear f.names = f.names) (hg : PutCut.clear g.names = g.names)
    (hc : PutCut.clear c.names = c.names) :
    exitAtWithGetBlock f g i v Rb ss c = exitAt f g i v Rb ss c := by
  unfold exitAtWithGetBlock exitAt
  rw [hc, hg, hf, reservedOnly_eq_nil_of_clear_eq hc, List.nil_append]
  rfl

/-- Any continuation that alters a non-reserved binding (`PutCut.clear c.names ≠ PutCut.clear g.names`)
is refused fail-closed with `Unroll.scopeRefusal`. -/
theorem exitAtWithGetBlock_refuses_nonReserved {f g : Expr.Frame} (i : Name) (v : Nat)
    (Rb ss : List Statement) {c : Cursor}
    (hne : PutCut.clear c.names ≠ PutCut.clear g.names) :
    exitAtWithGetBlock f g i v Rb ss c = .error scopeRefusal := by
  unfold exitAtWithGetBlock
  rw [if_neg (fun h => hne h.1)]

/-- `exitAtWithGetBlock` preserves `Expr.Scoped a` whenever both the outer frame `f` and the
continuation `c` are scoped for `a`. -/
theorem exitAtWithGetBlock_scoped {a : Agent} {f g : Expr.Frame} {i : Name} {v : Nat}
    {Rb ss : List Statement} {c c' : Cursor}
    (hf : Expr.Scoped a f.names) (hc : Expr.Scoped a c.names)
    (he : exitAtWithGetBlock f g i v Rb ss c = .ok c') :
    Expr.Scoped a c'.names := by
  unfold exitAtWithGetBlock at he
  split at he
  · cases he
    intro n r hm
    rcases List.mem_append.mp hm with h1 | h2
    · exact hc n r (List.mem_filter.mp h1).1
    · exact hf n r (List.mem_filter.mp h2).1
  · cases he

/-- Sequential meaning counterpart of `Unroll.exitAt_run` for `PutCut.reserved`-free cursors
(every single-step cut and every completed `T.get_block` after `putDone`). -/
theorem exitAtWithGetBlock_run (ctx : Worker) {f g : Expr.Frame} {i : Name} {v : Nat}
    {Rb : List Statement} (hv : v + 1 < 2^31) (hi : f.fixed.contains i = Bool.false)
    (hR : Rb.all replayable = Bool.true) (hg : (stmtsFx ctx Rb).run (enter f i v) = .ok g)
    (ss : List Statement) {c c' : Cursor}
    (hcf : PutCut.clear f.names = f.names) (hcg : PutCut.clear g.names = g.names)
    (hcc : PutCut.clear c.names = c.names)
    (he : exitAtWithGetBlock f g i v Rb ss c = .ok c') (σ : DistState) :
    (stmtsFx ctx c'.todo).run (c'.frame σ) =
      (stmtsFx ctx c.todo).run (c.frame σ) >>= fun h =>
        (stmtsFx ctx ss).run { f with memory := h.memory } := by
  rw [exitAtWithGetBlock_eq_exitAt i v Rb ss hcf hcg hcc] at he
  exact exitAt_run ctx hv hi hR hg ss he σ

/-- `Unroll.scopeStop` entry point for the multi-step `T.get_block` unroll walk. Delegates directly
to `Unroll.scopeStop`: `PutCut.reserved` progress bindings are only introduced at distributed cut
continuations and cleared by `putDone` before any subsequent local body walk, so `scopeStop` needs
no DL-123 widening. -/
noncomputable def scopeStopWithGetBlock (ctx : Worker) (i : Name) (v : Nat) (h g : Expr.Frame)
    (r : List Statement) : Except String (List Statement) :=
  scopeStop ctx i v h g r

theorem scopeStopWithGetBlock_spec {ctx : Worker} {i : Name} {v : Nat} {h g : Expr.Frame}
    {r B : List Statement} (hs : scopeStopWithGetBlock ctx i v h g r = .ok B) :
    ∃ Rb g', B = Rb ++ r ∧ Rb.all replayable = Bool.true ∧
      (stmtsFx ctx Rb).run (enter h i v) = .ok g' ∧
      g'.names = g.names ∧ g'.fixed = g.fixed ∧ g'.floats = g.floats :=
  scopeStop_spec hs

theorem scopeStopWithGetBlock_memory (ctx : Worker) (i : Name) (v : Nat) (h g : Expr.Frame)
    (σ : DistState) (r : List Statement) :
    scopeStopWithGetBlock ctx i v { h with memory := σ } g r =
      scopeStopWithGetBlock ctx i v h g r :=
  scopeStop_memory ctx i v h g σ r

/-! ## Part 2: Multi-step `T.get_block` Unroll Cut, Walk, Program, and Launch -/

/-- `Unroll.cutInWithGetBlock` using `exitAtWithGetBlock` so multi-step `T.get_block` cuts inside
`T.serial` loops carry their `PutCut.reserved` progress across unit-iteration exits. -/
noncomputable def cutInWithGetBlockMulti (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, _htodo : p.todo with
  | none, s :: ss => match _hu : unitHeadWithGetBlock? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g => mapNext' (fun c => c >>= exitAtWithGetBlock f g i v Rb ss) <$>
            if (unitHeadWithGetBlock? p.signals t).isSome then
              cutInWithGetBlockMulti ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              (Cursor.start g S p.signals).resolveCutWithGetBlock t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWithGetBlock ctx layout f
  | _, _ => p.cutAfterWithGetBlock ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHeadWithGetBlock_spec _hu).1
  have hle := sizeOf_append_right_gbl Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [_htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

/-- `Unroll.check` for `cutInWithGetBlockMulti`. -/
noncomputable def checkWithGetBlockMulti (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithGetBlockMulti ctx layout (Nested.resume p r) f

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Unroll.iterCont` using `Cursor.siteWithGetBlock`, `unitHeadWithGetBlock?`, and
`scopeStopWithGetBlock`. -/
noncomputable def iterContWithGetBlockMulti (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (Cursor.siteWithGetBlock signals t && (Macro.rebinds t).isEmpty) ||
        (unitHeadWithGetBlock? signals t).isSome then
      .cond (fun h => scopeStopWithGetBlock ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- `Unroll.dynK` using `iterContWithGetBlockMulti`. -/
noncomputable def dynKWithGetBlockMulti (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs =>
    scopeW i v Wb (iterContWithGetBlockMulti ctx signals chk i v (units i B vs ++ after)
      (dynKWithGetBlockMulti i B Wb after K vs))

/-- `Unroll.plain` using `stopWithGetBlock`, `dynamicCellsWithGetBlock?`, and
`dynKWithGetBlockMulti`. -/
noncomputable def plainWithGetBlockMulti (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library) (Wb : Walk) : Walk :=
  if stopWithGetBlock signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCellsWithGetBlock? (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) =>
      .cond (dynPlan l i) (planReads · l) (dynKWithGetBlockMulti ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stopWithGetBlock signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Unroll.walkS` for multi-step `T.get_block` inside `T.serial` loops. -/
noncomputable def walkSWithGetBlockMulti : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stopWithGetBlock signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stopWithGetBlock signals) yes ||
        Macro.anyNestedList (stopWithGetBlock signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithGetBlockMulti yes after K lib
        | .boolean Bool.false => walkLWithGetBlockMulti no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plainWithGetBlockMulti ctx signals chk s after K lib
      (walkLWithGetBlockMulti body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithGetBlockMulti ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- `Unroll.walkL` for multi-step `T.get_block` inside `T.serial` loops. -/
noncomputable def walkLWithGetBlockMulti : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithGetBlockMulti s (ss ++ after) (walkLWithGetBlockMulti ss after K lib) lib
end

end

/-- `Unroll.walk` supporting multi-step `T.get_block` inside local branches and `T.serial` loops. -/
noncomputable def walkWithGetBlockMulti (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetBlockMulti ctx p.signals (checkWithGetBlockMulti ctx layout p) p.todo []
        (.leaf (checkWithGetBlockMulti ctx layout p []) []) lib)
  else Nested.flatWithGetBlock ctx layout p lib

/-- `Unroll.program` supporting multi-step `T.get_block` inside local branches and `T.serial` loops. -/
noncomputable def programWithGetBlockMulti (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithGetBlockMulti ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetBlockMulti ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

/-- `Unroll.threadLaunch` with `Unroll.programWithGetBlockMulti`. -/
noncomputable def threadLaunchWithGetBlockMulti (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetBlockMulti a.worker a.signalRegion
        else blockedGetBlock actor
      | none => blockedGetBlock actor }

/-- `Unroll.threadLaunchLib` with `Unroll.programWithGetBlockMulti`. -/
noncomputable def threadLaunchLibWithGetBlockMulti (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithGetBlockMulti a.worker a.signalRegion (lib a)
        else blockedGetBlock actor
      | none => blockedGetBlock actor }

/-! ## Part 3: Soundness & Footprint Metatheorems -/

theorem cutInWithGetBlockMulti_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWithGetBlockMulti ctx layout p { f with memory := σ } =
      cutInWithGetBlockMulti ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithGetBlockMulti, cutInWithGetBlockMulti]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHeadWithGetBlock? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithGetBlock_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hR (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHeadWithGetBlock? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_gbl Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]; rfl

theorem cutInWithGetBlockMulti_rest (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithGetBlockMulti ctx layout (Nested.resume p p.restWithGetBlock) f =
      p.cutAfterWithGetBlock ctx layout f := by
  have hc : (Nested.resume p p.restWithGetBlock).cutAfterWithGetBlock ctx layout f =
      p.cutAfterWithGetBlock ctx layout f := by
    unfold Cursor.cutAfterWithGetBlock; rw [resume_restWithGetBlock']; rfl
  rw [cutInWithGetBlockMulti]
  split
  · rename_i s ss _ hs
    have hs' : p.restWithGetBlock = s :: ss := hs
    have hu : unitHeadWithGetBlock? (Nested.resume p p.restWithGetBlock).signals s = none :=
      unitHeadWithGetBlock_site (restWithGetBlock_head' ((resume_restWithGetBlock' p).trans hs'))
    rw [hu]; exact hc
  · exact hc

private theorem checkWithGetBlockMulti_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithGetBlockMulti ctx layout p r { f with memory := σ } =
      checkWithGetBlockMulti ctx layout p r f := by
  unfold checkWithGetBlockMulti; rw [cutInWithGetBlockMulti_memory]

private theorem walkWithGetBlockMulti_nested {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock = Bool.true) :
    walkWithGetBlockMulti ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetBlockMulti ctx p.signals (checkWithGetBlockMulti ctx layout p) p.todo []
        (.leaf (checkWithGetBlockMulti ctx layout p []) []) lib) := by
  unfold walkWithGetBlockMulti; exact if_pos h

private theorem walkWithGetBlockMulti_flat {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock = Bool.false) :
    walkWithGetBlockMulti ctx layout p lib = Nested.flatWithGetBlock ctx layout p lib := by
  unfold walkWithGetBlockMulti; exact if_neg (by rw [h]; decide)

private theorem dynKWithGetBlockMulti_sound {c : Worker} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : K.Sound c) (hB : Wb.Sound c) :
    ∀ vs, (dynKWithGetBlockMulti ctx signals chk i B Wb after K vs).Sound c
  | [] => hK
  | v :: vs => scopeW_sound hB (fun g r => by
      cases r with
      | nil => exact dynKWithGetBlockMulti_sound hchk hK hB vs
      | cons t S =>
        simp only [iterContWithGetBlockMulti]
        split
        · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStopWithGetBlock_memory ctx i v h g σ _⟩)
            fun _ => Walk.leaf_sound (hchk _) _
        · exact Walk.fail_sound _ _)
      (fun g τ r => by cases r <;> rfl)

private theorem walkLWithGetBlockMulti_rec (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stopWithGetBlock signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkLWithGetBlockMulti ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithGetBlockMulti ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (dyn : ∀ s after K l i B,
      dynamicCellsWithGetBlock? (threadScalarCells ctx.allocs) signals s = some (l, i, B) →
      P K after →
      P (walkLWithGetBlockMulti ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynKWithGetBlockMulti ctx signals chk i B
          (walkLWithGetBlockMulti ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (empty : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkLWithGetBlockMulti ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithGetBlockMulti ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithGetBlockMulti ctx signals chk s (ss ++ after)
      (walkLWithGetBlockMulti ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithGetBlockMulti]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithGetBlockMulti ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl _ _ hss
          · exact ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl _ _ hss
        · exact step _ _ _ hss
    case loop bs it args body =>
      simp only [walkSWithGetBlockMulti, plainWithGetBlockMulti]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCellsWithGetBlock? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r rs =>
                  cases rs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hB : P (walkLWithGetBlockMulti ctx signals chk B' [] (.leaf (chk []) []) lib) (B' ++ []) :=
            ih (sizeOf B') (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega) B' rfl [] _ empty
          rw [List.append_nil] at hB
          exact dyn _ _ _ l' i' B' hdyn hss hB
        · split
          · exact fail _ _
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithGetBlockMulti, plainWithGetBlockMulti]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          simp [dynamicCellsWithGetBlock?] at hdyn
        · split
          · exact fail _ _
          · exact step _ _ _ hss

theorem walkWithGetBlockMulti_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithGetBlockMulti ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock
  · rw [walkWithGetBlockMulti_flat hb]
    have hs := p.checkedEffectWithGetBlock_sound_lib hk ha layout
    refine ⟨by
      have hfx : (Nested.flatWithGetBlock ctx layout p lib).fx =
          p.checkedEffectWithGetBlock ctx layout lib :=
        fx_ext_gbl (fun f => by
          simp only [Walk.fx, Nested.flatWithGetBlock]
          cases (p.checkedEffectWithGetBlock ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithGetBlock) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithGetBlock) <$> (p.checkedEffectWithGetBlock ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithGetBlockMulti_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithGetBlockMulti_rec ctx p.signals (checkWithGetBlockMulti ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithGetBlockMulti_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynKWithGetBlockMulti_sound (fun r f σ => checkWithGetBlockMulti_memory ctx layout p r f σ) hK hB))
      (Walk.leaf_sound (checkWithGetBlockMulti_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (checkWithGetBlockMulti_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithGetBlockMulti_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetBlockMulti ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetBlockMulti]
  | ok p => exact (walkWithGetBlockMulti_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

theorem programWithGetBlockMulti_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetBlockMulti ctx layout).segment pc).FootprintSound :=
  programWithGetBlockMulti_sound_lib (contractsSoundAt_libraryAt ctx) ha layout pc hs

private theorem dynKWithGetBlockMulti_cut {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutInWithGetBlockMulti ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynKWithGetBlockMulti ctx p.signals (checkWithGetBlockMulti ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      (∃ e, cutInWithGetBlockMulti ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWithGetBlockMulti_cut hK vs (fun w hw => hv w (by simp [hw])) { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterContWithGetBlockMulti] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gbl h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStopWithGetBlock_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stopWithGetBlock, unitWithGetBlock_stop' (hv v (by simp)) hR hts hre]
        · simp [stopWithGetBlock, unitWithGetBlock_stop_nested' (hv v (by simp)) hR htn]
      · cases h

theorem walkWithGetBlockMulti_cut {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithGetBlockMulti ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutInWithGetBlockMulti ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetBlock p.signals) p.codeWithGetBlock
  · rw [walkWithGetBlockMulti_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithGetBlock) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithGetBlock_ok' hrun
    exact ⟨⟨e, by rw [cutInWithGetBlockMulti_rest]; exact he⟩,
      fun s ss h => by simp [stopWithGetBlock, restWithGetBlock_head' h]⟩
  · rw [walkWithGetBlockMulti_nested hb] at h
    have key := walkLWithGetBlockMulti_rec ctx p.signals (checkWithGetBlockMulti ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutInWithGetBlockMulti ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stopWithGetBlock p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gbl h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_gbl hv h
        rw [hb] at h; exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynKWithGetBlockMulti_cut hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gbl h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (checkWithGetBlockMulti ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gbl h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithGetBlockMulti_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetBlockMulti ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWithGetBlockMulti ctx layout (Nested.resume p r) f =
        .ok ((programWithGetBlockMulti ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithGetBlockMulti ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithGetBlockMulti_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithGetBlockMulti ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutInWithGetBlockMulti ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithGetBlockMulti_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithGetBlockMulti ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithGetBlockMulti ctx layout lib).next (.ok p) τ =
      (programWithGetBlockMulti ctx layout lib).next (.ok p) σ := by
  have hs := walkWithGetBlockMulti_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithGetBlockMulti ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithGetBlockMulti ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithGetBlockMulti ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWithGetBlockMulti ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetBlockMulti ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWithGetBlockMulti ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutInWithGetBlockMulti ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWithGetBlockMulti_memory]

theorem threadLaunchLibWithGetBlockMulti_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLibWithGetBlockMulti env σ threads body signals floats lib).program a.threadAgent =
      programWithGetBlockMulti a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLibWithGetBlockMulti, h, if_true]

theorem threadLaunchLibWithGetBlockMulti_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWithGetBlockMulti env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLibWithGetBlockMulti]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetBlock]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetBlockMulti_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetBlock]

theorem threadLaunchWithGetBlockMulti_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetBlockMulti env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetBlockMulti]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetBlock]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetBlockMulti_sound_lib (contractsSoundAt_libraryAt a.worker)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetBlock]

/-! ## Part 4: Exact Agreement with Frozen `Unroll.program` on `T.get_block`-Free Programs -/

private theorem codeWithGetBlock_eq_code {p : Cursor} (h : GetBlockCut.noGetBlockList p.todo) :
    p.codeWithGetBlock = p.code :=
  GetBlockCut.takeWhile_siteWithGetBlock_eq p.signals p.todo h

private theorem restWithGetBlock_eq_rest {p : Cursor} (h : GetBlockCut.noGetBlockList p.todo) :
    p.restWithGetBlock = p.rest :=
  GetBlockCut.dropWhile_siteWithGetBlock_eq p.signals p.todo h

private theorem localPrefixWithGetBlock_eq {p : Cursor} (h : GetBlockCut.noGetBlockList p.todo) :
    p.localPrefixWithGetBlock = p.localPrefix := by
  unfold Cursor.localPrefixWithGetBlock Cursor.localPrefix
  rw [codeWithGetBlock_eq_code h]
  have hcode : GetBlockCut.noGetBlockList p.code :=
    GetBlockCut.noGetBlockList_takeWhile _ p.todo h
  rw [GetBlockCut.anyNestedList_siteWithGetBlock_eq p.signals p.code hcode]

private theorem effectWithGetBlock_eq (ctx : Worker) {p : Cursor} (lib : Ops.Library)
    (h : GetBlockCut.noGetBlockList p.todo) :
    p.effectWithGetBlock ctx lib = p.effect ctx lib := by
  unfold Cursor.effectWithGetBlock Cursor.effect
  rw [localPrefixWithGetBlock_eq h]
  rfl

private theorem cutAfterWithGetBlock_eq (ctx : Worker) {p : Cursor}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : GetBlockCut.noGetBlockList p.todo) :
    p.cutAfterWithGetBlock ctx layout f = p.cutAfter ctx layout f := by
  unfold Cursor.cutAfterWithGetBlock Cursor.cutAfter
  rw [restWithGetBlock_eq_rest h]
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      have hrest : GetBlockCut.noGetBlockList (s :: ss) := by
        rw [← hr]
        exact GetBlockCut.noGetBlockList_dropWhile _ p.todo h
      unfold GetBlockCut.noGetBlockList at hrest
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hrest
      exact GetBlockCut.resolveCutWithGetBlock_eq_of_noGetBlock _ _ _ hrest.1

private theorem flatWithGetBlock_eq (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor} (lib : Ops.Library)
    (h : GetBlockCut.noGetBlockList p.todo) :
    Nested.flatWithGetBlock ctx layout p lib = Nested.flat ctx layout p lib := by
  have hchk : p.checkedEffectWithGetBlock ctx layout lib = p.checkedEffect ctx layout lib := by
    unfold Cursor.checkedEffectWithGetBlock Cursor.checkedEffect
    rw [effectWithGetBlock_eq ctx lib h]
    congr 1
    have hfun : p.cutAfterWithGetBlock ctx layout = p.cutAfter ctx layout := by
      funext f; exact cutAfterWithGetBlock_eq ctx layout f h
    rw [hfun]
  unfold Nested.flatWithGetBlock Nested.flat
  rw [restWithGetBlock_eq_rest h, hchk]

private theorem unitHeadWithGetBlock_eq (signals : List Name) :
    ∀ s, GetBlockCut.noGetBlockStmt s → unitHeadWithGetBlock? signals s = unitHead? signals s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  intro h
  by_cases hloop : ∃ i v w body,
      s = .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body
  · obtain ⟨i, v, w, body, rfl⟩ := hloop
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at h
    rw [unitHeadWithGetBlock?, unitHead?]
    split
    · rename_i t S hdrop
      symm
      split
      · rename_i t' S' hdrop'
        rw [hdrop] at hdrop'
        cases hdrop'
        have hdropNG : GetBlockCut.noGetBlockList (t :: S) := by
          rw [← hdrop]
          exact GetBlockCut.noGetBlockList_dropWhile replayable body h
        unfold GetBlockCut.noGetBlockList at hdropNG
        simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hdropNG
        have ht_mem : t ∈ body := by
          have h1 : t ∈ body.dropWhile replayable := by rw [hdrop]; simp
          rw [← List.takeWhile_append_dropWhile (p := replayable) (l := body)]
          exact List.mem_append_right _ h1
        have hlt : sizeOf t < n := by
          have := List.sizeOf_lt_of_mem ht_mem
          rw [← hn]; simp only [Statement.loop.sizeOf_spec]; omega
        rw [GetBlockCut.siteWithGetBlock_eq_site_of_noGetBlock hdropNG.1,
          ih (sizeOf t) hlt t rfl hdropNG.1]
      · rename_i hdrop'
        rw [hdrop] at hdrop'; cases hdrop'
    · rename_i hdrop
      symm
      split
      · rename_i t' S' hdrop'
        rw [hdrop] at hdrop'; cases hdrop'
      · rfl
  · rw [unitHeadWithGetBlock?.eq_def, unitHead?.eq_def]
    split
    · exact absurd ⟨_, _, _, _, rfl⟩ hloop
    · split
      · exact absurd ⟨_, _, _, _, rfl⟩ hloop
      · rfl

private theorem stopWithGetBlock_eq (signals : List Name) {s : Statement}
    (h : GetBlockCut.noGetBlockStmt s) :
    stopWithGetBlock signals s = stop signals s := by
  unfold stopWithGetBlock stop
  rw [GetBlockCut.siteWithGetBlock_eq_site_of_noGetBlock h, unitHeadWithGetBlock_eq signals s h]

mutual
private theorem anyNested_stopWithGetBlock_eq (signals : List Name) :
    ∀ s, GetBlockCut.noGetBlockStmt s →
      Macro.anyNested (stopWithGetBlock signals) s = Macro.anyNested (stop signals) s
  | .branch c yes no, h => by
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or, Bool.or_eq_false_iff] at h
    have hs : stopWithGetBlock signals (.branch c yes no) = stop signals (.branch c yes no) :=
      stopWithGetBlock_eq signals (by
        show Macro.anyNested GetBlockCut.isGetBlockStmt (.branch c yes no) = Bool.false
        simp [Macro.anyNested, GetBlockCut.isGetBlockStmt, h.1, h.2])
    simp only [Macro.anyNested, hs, anyNestedList_stopWithGetBlock_eq signals yes h.1,
      anyNestedList_stopWithGetBlock_eq signals no h.2]
  | .loop bs it args body, h => by
    have hs : stopWithGetBlock signals (.loop bs it args body) =
        stop signals (.loop bs it args body) := stopWithGetBlock_eq signals h
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at h
    simp only [Macro.anyNested, hs, anyNestedList_stopWithGetBlock_eq signals body h]
  | .kernel g bs body, h => by
    have hs := stopWithGetBlock_eq signals h
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at h
    simp only [Macro.anyNested, hs, anyNestedList_stopWithGetBlock_eq signals body h]
  | .role n body, h => by
    have hs := stopWithGetBlock_eq signals h
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at h
    simp only [Macro.anyNested, hs, anyNestedList_stopWithGetBlock_eq signals body h]
  | .whileLoop c body, h => by
    have hs := stopWithGetBlock_eq signals h
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at h
    simp only [Macro.anyNested, hs, anyNestedList_stopWithGetBlock_eq signals body h]
  | s@(.assign ..), h | s@(.annotate ..), h | s@(.update ..), h | s@(.invoke ..), h
  | s@(.ret ..), h | s@(.assertStatic ..), h | s@.breakLoop, h | s@.continueLoop, h => by
    simp only [Macro.anyNested, stopWithGetBlock_eq signals h]

private theorem anyNestedList_stopWithGetBlock_eq (signals : List Name) :
    ∀ ss, GetBlockCut.noGetBlockList ss →
      Macro.anyNestedList (stopWithGetBlock signals) ss = Macro.anyNestedList (stop signals) ss
  | [], _ => rfl
  | s :: ss, h => by
    unfold GetBlockCut.noGetBlockList at h
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNestedList, anyNested_stopWithGetBlock_eq signals s h.1,
      anyNestedList_stopWithGetBlock_eq signals ss h.2]
end

private theorem dynamicCellsWithGetBlock_eq (cells signals : List Name) {s : Statement}
    (h : GetBlockCut.noGetBlockStmt s) :
    dynamicCellsWithGetBlock? cells signals s = dynamicCells? cells signals s := by
  cases s with
  | loop bs it args body =>
    unfold GetBlockCut.noGetBlockStmt at h
    simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at h
    unfold dynamicCellsWithGetBlock? dynamicCells?
    simp only [anyNestedList_stopWithGetBlock_eq signals body h]
    rfl
  | _ => rfl

private theorem check_cutInWithGetBlockMulti_eq (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (h : GetBlockCut.noGetBlockList p.todo) :
    ((fun _ => ()) <$> cutInWithGetBlockMulti ctx layout p f) =
      ((fun _ => ()) <$> cutIn ctx layout p f) := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithGetBlockMulti, cutIn]
  cases hterm : p.terminal with
  | some _ =>
    rw [cutAfterWithGetBlock_eq ctx layout f h]
  | none =>
    cases htodo : p.todo with
    | nil =>
      rw [cutAfterWithGetBlock_eq ctx layout f h]
    | cons s ss =>
      have hss : GetBlockCut.noGetBlockList (s :: ss) := by rwa [← htodo]
      unfold GetBlockCut.noGetBlockList at hss
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hss
      dsimp only
      rw [unitHeadWithGetBlock_eq p.signals s hss.1]
      cases hu : unitHead? p.signals s with
      | none =>
        rw [cutAfterWithGetBlock_eq ctx layout f h]
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            have hbodyNG : GetBlockCut.noGetBlockList (Rb ++ t :: S) := by
              have hs1 := hss.1
              rw [hspec.1] at hs1
              unfold unit at hs1
              simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at hs1
              exact hs1
            have htS_NG : GetBlockCut.noGetBlockList (t :: S) := by
              have go : ∀ xs ys, GetBlockCut.noGetBlockList (xs ++ ys) → GetBlockCut.noGetBlockList ys := by
                intro xs ys hxy
                induction xs with
                | nil => exact hxy
                | cons _ xs ihx =>
                  unfold GetBlockCut.noGetBlockList at hxy
                  simp only [List.cons_append, Macro.anyNestedList, Bool.or_eq_false_iff] at hxy
                  exact ihx hxy.2
              exact go Rb (t :: S) hbodyNG
            have htNG : GetBlockCut.noGetBlockStmt t := by
              unfold GetBlockCut.noGetBlockList at htS_NG
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at htS_NG
              exact htS_NG.1
            rw [unitHeadWithGetBlock_eq p.signals t htNG]
            have hmap1 : ∀ (y : Except String (Next (Except String Cursor))),
                ((fun _ => ()) <$> (mapNext' (fun c => c >>= exitAtWithGetBlock f g i v Rb ss) <$> y)) =
                  ((fun _ => ()) <$> y) := fun y => map_mapNext_unit _ y
            have hmap2 : ∀ (y : Except String (Next (Except String Cursor)))
                (m : Next (Except String Cursor) → Next (Except String Cursor)),
                ((fun _ => ()) <$> (m <$> y)) = ((fun _ => ()) <$> y) := by
              intro y m; cases y <;> rfl
            rw [hmap1, hmap2]
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_gbl Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              exact ih _ hlt (Cursor.start g (t :: S) p.signals) g htS_NG rfl
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              rw [GetBlockCut.resolveCutWithGetBlock_eq_of_noGetBlock _ _ _ htNG]

private theorem checkWithGetBlockMulti_eq (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    {r : List Statement} (hr : GetBlockCut.noGetBlockList r) :
    checkWithGetBlockMulti ctx layout p r = check ctx layout p r := by
  funext f
  exact check_cutInWithGetBlockMulti_eq ctx layout (Nested.resume p r) f hr

private theorem walk_ext {W₁ W₂ : Walk} (hr : ∀ f, W₁.run f = W₂.run f)
    (h₁ : ∀ f, W₁.reads f = W₂.reads f) (h₂ : ∀ f, W₁.writes f = W₂.writes f) : W₁ = W₂ := by
  cases W₁; cases W₂
  congr <;> funext f
  · exact hr f
  · exact h₁ f
  · exact h₂ f

private theorem walk_cond_congr {α : Type} (e : Expr.Frame → Except String α)
    (r : Expr.Frame → Set Addr) {k₁ k₂ : α → Walk}
    (h : ∀ f a, e f = .ok a → k₁ a = k₂ a) :
    Walk.cond e r k₁ = Walk.cond e r k₂ := by
  refine walk_ext (fun f => ?_) (fun f => ?_) (fun f => ?_)
  · simp only [Walk.cond]
    cases he : e f with
    | error _ => rfl
    | ok a => simp only [bind, Except.bind, h f a he]
  · simp only [Walk.cond, Fx.cond]
    cases he : e f with
    | error _ => rfl
    | ok a => simp only [h f a he]
  · simp only [Walk.cond, Fx.cond]
    cases he : e f with
    | error _ => rfl
    | ok a => simp only [h f a he]

private theorem scopeW_congr (i : Name) (v : Nat) (W : Walk)
    {κ₁ κ₂ : Expr.Frame → List Statement → Walk}
    (h : ∀ f g r, W.run (enter f i v) = .ok (g, r) → κ₁ g r = κ₂ g r) :
    scopeW i v W κ₁ = scopeW i v W κ₂ := by
  refine walk_ext (fun f => ?_) (fun f => ?_) (fun f => ?_)
  · simp only [scopeW]
    cases hw : W.run (enter f i v) with
    | error _ => rfl
    | ok gr => simp only [bind, Except.bind, h f gr.1 gr.2 hw]
  · simp only [scopeW]
    cases hw : W.run (enter f i v) with
    | error _ => rfl
    | ok gr => simp only [h f gr.1 gr.2 hw]
  · simp only [scopeW]
    cases hw : W.run (enter f i v) with
    | error _ => rfl
    | ok gr => simp only [h f gr.1 gr.2 hw]

private theorem replayable_noGetBlock {s : Statement} (h : replayable s = Bool.true) :
    GetBlockCut.noGetBlockStmt s := by
  unfold replayable at h
  split at h
  · rfl
  · rfl
  · cases h

private theorem replayable_list_noGetBlock :
    ∀ {Rb : List Statement}, Rb.all replayable = Bool.true → GetBlockCut.noGetBlockList Rb
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    show (Macro.anyNested GetBlockCut.isGetBlockStmt s ||
      Macro.anyNestedList GetBlockCut.isGetBlockStmt ss) = Bool.false
    rw [replayable_noGetBlock h.1, replayable_list_noGetBlock h.2]
    rfl

private theorem units_noGetBlock (i : Name) {B : List Statement} (hB : GetBlockCut.noGetBlockList B) :
    ∀ vs : List Nat, GetBlockCut.noGetBlockList (units i B vs)
  | [] => rfl
  | v :: vs => by
    show (Macro.anyNested GetBlockCut.isGetBlockStmt (unit i v B) ||
      Macro.anyNestedList GetBlockCut.isGetBlockStmt (units i B vs)) = Bool.false
    have hu : GetBlockCut.noGetBlockStmt (unit i v B) := by
      show Macro.anyNested GetBlockCut.isGetBlockStmt (unit i v B) = Bool.false
      unfold unit
      simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or]
      exact hB
    rw [hu, units_noGetBlock i hB vs]
    rfl

private theorem dynK_noGetBlock_rest {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name}
    {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hB : GetBlockCut.noGetBlockList B) (hafter : GetBlockCut.noGetBlockList after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → GetBlockCut.noGetBlockList r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → GetBlockCut.noGetBlockList r) :
    ∀ vs f g r, (dynK ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      GetBlockCut.noGetBlockList r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    have hng₁ := hWb _ _ _ hr₁
    cases r₁ with
    | nil => exact dynK_noGetBlock_rest hB hafter hWb hK vs _ g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨-, rfl, rfl⟩ := leaf_ok_gbl h
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB'
        have hRb := replayable_list_noGetBlock hR
        have hbody := GetBlockCut.noGetBlockList_append hRb hng₁
        have hrest := GetBlockCut.noGetBlockList_append (units_noGetBlock i hB vs) hafter
        show (Macro.anyNested GetBlockCut.isGetBlockStmt (unit i v (Rb ++ t :: S)) ||
          Macro.anyNestedList GetBlockCut.isGetBlockStmt (units i B vs ++ after)) = Bool.false
        have hu : Macro.anyNested GetBlockCut.isGetBlockStmt (unit i v (Rb ++ t :: S)) = Bool.false := by
          unfold unit
          simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or]
          exact hbody
        rw [hu, hrest]; rfl
      · cases h

private theorem walkL_noGetBlock_rest (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, GetBlockCut.noGetBlockList l → GetBlockCut.noGetBlockList after →
      (∀ f g r, K.run f = .ok (g, r) → GetBlockCut.noGetBlockList r) →
      ∀ f g r, (walkL ctx signals chk l after K lib).run f = .ok (g, r) →
        GetBlockCut.noGetBlockList r := by
  have hrec := walkL_rec ctx signals chk lib
    (fun W l => GetBlockCut.noGetBlockList l →
      ∀ f g r, W.run f = .ok (g, r) → GetBlockCut.noGetBlockList r)
    (fun s after _ hl f g r h => by
      obtain ⟨-, rfl, rfl⟩ := leaf_ok_gbl h
      exact hl)
    (fun _ _ _ _ _ _ h => by cases h)
    (fun s after K hK hl f g r h => by
      obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
      unfold GetBlockCut.noGetBlockList at hl
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
      exact hK hl.2 g₁ g r h)
    (fun c yes no after K k hb hv hP hl f g r h => by
      obtain ⟨b, -, h⟩ := cond_ok_gbl hv h
      rw [hb] at h
      unfold GetBlockCut.noGetBlockList at hl
      simp only [Macro.anyNestedList, Macro.anyNested, GetBlockCut.isGetBlockStmt,
        Bool.false_or, Bool.or_eq_false_iff] at hl
      cases b
      · exact hP Bool.false (GetBlockCut.noGetBlockList_append hl.1.2 hl.2) f g r h
      · exact hP Bool.true (GetBlockCut.noGetBlockList_append hl.1.1 hl.2) f g r h)
    (fun s after K l i B hd hK hB hl f g r h => by
      obtain ⟨vs, -, h⟩ := Expr.bind_ok h
      obtain ⟨bs, it, args, rfl, -⟩ := dynamicCells_shape hd
      unfold GetBlockCut.noGetBlockList at hl
      simp only [Macro.anyNestedList, Macro.anyNested, GetBlockCut.isGetBlockStmt,
        Bool.false_or, Bool.or_eq_false_iff] at hl
      exact dynK_noGetBlock_rest hl.1 hl.2 (hB hl.1) (hK hl.2) vs f g r h)
    (fun _ f g r h => by
      obtain ⟨-, rfl, rfl⟩ := leaf_ok_gbl h
      rfl)
  intro l after K hl hafter hK
  exact hrec l after K (fun _ => hK) (GetBlockCut.noGetBlockList_append hl hafter)

private theorem iterContWithGetBlockMulti_eq (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (v : Nat) (rest : List Statement) (K : Walk) (g : Expr.Frame)
    (hrest : GetBlockCut.noGetBlockList rest)
    (hchk : ∀ r, GetBlockCut.noGetBlockList r → chk₁ r = chk₂ r)
    (r : List Statement) (hr : GetBlockCut.noGetBlockList r) :
    iterContWithGetBlockMulti ctx signals chk₁ i v rest K g r =
      iterCont ctx signals chk₂ i v rest K g r := by
  cases r with
  | nil => rfl
  | cons t S =>
    have hts := hr
    unfold GetBlockCut.noGetBlockList at hts
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hts
    simp only [iterContWithGetBlockMulti, iterCont,
      GetBlockCut.siteWithGetBlock_eq_site_of_noGetBlock hts.1,
      unitHeadWithGetBlock_eq signals t hts.1]
    split
    · refine walk_cond_congr (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun f B hB => ?_
      obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB
      have hbody := GetBlockCut.noGetBlockList_append (replayable_list_noGetBlock hR) hr
      have hall : GetBlockCut.noGetBlockList (unit i v (Rb ++ t :: S) :: rest) := by
        show (Macro.anyNested GetBlockCut.isGetBlockStmt (unit i v (Rb ++ t :: S)) ||
          Macro.anyNestedList GetBlockCut.isGetBlockStmt rest) = Bool.false
        have hu : Macro.anyNested GetBlockCut.isGetBlockStmt (unit i v (Rb ++ t :: S)) = Bool.false := by
          unfold unit
          simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or]
          exact hbody
        rw [hu, hrest]; rfl
      rw [hchk _ hall]
    · rfl

private theorem dynKWithGetBlockMulti_eq (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : GetBlockCut.noGetBlockList B) (hafter : GetBlockCut.noGetBlockList after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → GetBlockCut.noGetBlockList r)
    (hchk : ∀ r, GetBlockCut.noGetBlockList r → chk₁ r = chk₂ r) :
    ∀ vs, dynKWithGetBlockMulti ctx signals chk₁ i B Wb after K vs =
      dynK ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    simp only [dynKWithGetBlockMulti, dynK,
      dynKWithGetBlockMulti_eq ctx signals chk₁ chk₂ i B Wb after K hB hafter hWb hchk vs]
    exact scopeW_congr i v Wb fun f g r hrun =>
      iterContWithGetBlockMulti_eq ctx signals chk₁ chk₂ i v (units i B vs ++ after)
        (dynK ctx signals chk₂ i B Wb after K vs) g
        (GetBlockCut.noGetBlockList_append (units_noGetBlock i hB vs) hafter) hchk r
        (hWb _ _ _ hrun)

private theorem walkLWithGetBlockMulti_eq (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, GetBlockCut.noGetBlockList r → chk₁ r = chk₂ r) :
    ∀ l after K, GetBlockCut.noGetBlockList l → GetBlockCut.noGetBlockList after →
      walkLWithGetBlockMulti ctx signals chk₁ l after K lib =
        walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter
  cases l with
  | nil => rfl
  | cons s ss =>
    have hl' := hl
    unfold GetBlockCut.noGetBlockList at hl'
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl'
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hl'.2 hafter
    show walkSWithGetBlockMulti ctx signals chk₁ s (ss ++ after)
        (walkLWithGetBlockMulti ctx signals chk₁ ss after K lib) lib =
      walkS ctx signals chk₂ s (ss ++ after)
        (walkL ctx signals chk₂ ss after K lib) lib
    rw [hss]
    have hrest := GetBlockCut.noGetBlockList_append hl'.2 hafter
    have hsrest : GetBlockCut.noGetBlockList (s :: (ss ++ after)) := by
      show (Macro.anyNested GetBlockCut.isGetBlockStmt s ||
        Macro.anyNestedList GetBlockCut.isGetBlockStmt (ss ++ after)) = Bool.false
      rw [hl'.1, hrest]; rfl
    cases s
    case branch c yes no =>
      have hbr := hl'.1
      unfold GetBlockCut.noGetBlockStmt at hbr
      simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or, Bool.or_eq_false_iff] at hbr
      have hy_lt : sizeOf yes < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hno_lt : sizeOf no < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hy := ih (sizeOf yes) hy_lt yes rfl (ss ++ after)
        (walkL ctx signals chk₂ ss after K lib) hbr.1 hrest
      have hno := ih (sizeOf no) hno_lt no rfl (ss ++ after)
        (walkL ctx signals chk₂ ss after K lib) hbr.2 hrest
      simp only [walkSWithGetBlockMulti, walkS, stopWithGetBlock_eq signals hl'.1,
        anyNestedList_stopWithGetBlock_eq signals yes hbr.1,
        anyNestedList_stopWithGetBlock_eq signals no hbr.2]
      by_cases hst : stop signals (.branch c yes no) = Bool.true
      · simp only [hst, ↓reduceIte, hchk _ hsrest]
      · rw [if_neg hst, if_neg hst]
        by_cases hn' : (Macro.anyNestedList (stop signals) yes || Macro.anyNestedList (stop signals) no) = Bool.true
        · simp only [hn', ↓reduceIte]
          congr 1
          funext v
          cases v with
          | boolean b => cases b <;> [exact hno; exact hy]
          | _ => rfl
        · rw [if_neg hn', if_neg hn']
    case loop bs it args body =>
      have hlp := hl'.1
      unfold GetBlockCut.noGetBlockStmt at hlp
      simp only [Macro.anyNested, GetBlockCut.isGetBlockStmt, Bool.false_or] at hlp
      have hb_lt : sizeOf body < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
      have hWb_eq := ih (sizeOf body) hb_lt body rfl [] (Walk.leaf (chk₂ []) []) hlp rfl
      simp only [walkSWithGetBlockMulti, walkS, plainWithGetBlockMulti, plain,
        stopWithGetBlock_eq signals hl'.1,
        dynamicCellsWithGetBlock_eq _ signals hl'.1,
        anyNested_stopWithGetBlock_eq signals _ hl'.1, hchk [] rfl, hWb_eq]
      by_cases hst : stop signals (.loop bs it args body) = Bool.true
      · simp only [hst, ↓reduceIte, hchk _ hsrest]
      · rw [if_neg hst, if_neg hst]
        cases hdyn : dynamicCells? (threadScalarCells ctx.allocs) signals (.loop bs it args body) with
        | none => rfl
        | some x =>
          obtain ⟨l', i', B'⟩ := x
          have hBeq : B' = body := by
            obtain ⟨_, _, _, h, -⟩ := dynamicCells_shape hdyn
            injection h with _ _ _ h
            exact h.symm
          subst hBeq
          have hWb_rest : ∀ f g r,
              (walkL ctx signals chk₂ B' [] (.leaf (chk₂ []) []) lib).run f = .ok (g, r) →
                GetBlockCut.noGetBlockList r :=
            walkL_noGetBlock_rest ctx signals chk₂ lib B' [] (.leaf (chk₂ []) []) hlp rfl
              (fun _ _ _ h => by obtain ⟨-, rfl, rfl⟩ := leaf_ok_gbl h; rfl)
          exact walk_cond_congr (dynPlan l' i') (planReads · l') fun _ vs _ =>
            dynKWithGetBlockMulti_eq ctx signals chk₁ chk₂ i' B' _ (ss ++ after) _ hlp hrest
              hWb_rest hchk vs
    all_goals
      simp only [walkSWithGetBlockMulti, walkS, plainWithGetBlockMulti, plain,
        stopWithGetBlock_eq signals hl'.1,
        dynamicCellsWithGetBlock_eq _ signals hl'.1,
        anyNested_stopWithGetBlock_eq signals _ hl'.1]
      split
      · rw [hchk _ hsrest]
      · simp only [dynamicCells?]

/-- **Exact walk agreement.** On any `T.get_block`-free cursor (`GetBlockCut.noGetBlockList p.todo`),
`walkWithGetBlockMulti` equals frozen `Unroll.walk` unconditionally (even in the presence of
`T.serial` loops, because `check` inspects only cut success/error). -/
theorem walkWithGetBlockMulti_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : GetBlockCut.noGetBlockList p.todo) :
    walkWithGetBlockMulti ctx layout p lib = walk ctx layout p lib := by
  unfold walkWithGetBlockMulti walk
  rw [codeWithGetBlock_eq_code h,
    GetBlockCut.anyNestedList_siteWithGetBlock_eq p.signals p.code
      (GetBlockCut.noGetBlockList_takeWhile _ p.todo h)]
  split
  · rw [checkWithGetBlockMulti_eq ctx layout p (r := []) rfl,
      walkLWithGetBlockMulti_eq ctx p.signals (checkWithGetBlockMulti ctx layout p)
        (check ctx layout p) lib (fun r hr => checkWithGetBlockMulti_eq ctx layout p hr)
        p.todo [] _ h rfl]
  · exact flatWithGetBlock_eq ctx layout lib h

/-- **Exact segment agreement.** On any `T.get_block`-free cursor (`GetBlockCut.noGetBlockList p.todo`),
`programWithGetBlockMulti.segment (.ok p)` equals frozen `(Unroll.program ctx layout lib).segment (.ok p)`
unconditionally. -/
theorem programWithGetBlockMulti_segment_eq (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : GetBlockCut.noGetBlockList p.todo) :
    (programWithGetBlockMulti ctx layout lib).segment (.ok p) =
      (program ctx layout lib).segment (.ok p) := by
  show (walkWithGetBlockMulti ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
    (walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
  rw [walkWithGetBlockMulti_eq_walk ctx layout lib h]

/-- **Exact next-event agreement.** On any `T.get_block`-free cursor with no loop hiding a site
(or whose local prefix hides no site), `programWithGetBlockMulti.next (.ok p) σ` equals frozen
`(Unroll.program ctx layout lib).next (.ok p) σ`. The `hnoLoop` premise is exact: on a `T.serial`
loop hiding another `PutCut`-based site (e.g. `T.put_warp`), `cutInWithGetBlockMulti` wraps unit-loop
continuations with `exitAtWithGetBlock` rather than frozen `Unroll.exitAt`. -/
theorem programWithGetBlockMulti_next_eq (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : GetBlockCut.noGetBlockList p.todo)
    (hnoLoop : Macro.anyNestedList (loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false)
    (σ : DistState) :
    (programWithGetBlockMulti ctx layout lib).next (.ok p) σ =
      (program ctx layout lib).next (.ok p) σ := by
  show ((walkWithGetBlockMulti ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetBlockMulti ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [walkWithGetBlockMulti_eq_walk ctx layout lib h]
  cases hw : (walk ctx layout p lib).run (p.frame σ) with
  | error _ => rfl
  | ok fr =>
    obtain ⟨g, r⟩ := fr
    have hnested : (Nested.walk ctx layout p lib).run (p.frame σ) = .ok (g, r) := by
      rwa [← walk_eq_nested ctx layout lib hnoLoop]
    have hrSite : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true := by
      intro s ss he
      subst he
      exact Nested.walk_rest_site_lib hnested
    have hrNG : GetBlockCut.noGetBlockList r := by
      cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
      · have hwf : walk ctx layout p lib = Nested.flat ctx layout p lib := by
          unfold walk; exact if_neg (by rw [hb]; decide)
        rw [hwf] at hw
        obtain ⟨g₀, -, hg⟩ := Walk.map_ok hw
        obtain ⟨-, rfl⟩ := Prod.mk.inj hg
        exact GetBlockCut.noGetBlockList_dropWhile _ p.todo h
      · have hwn : walk ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
            (walkL ctx p.signals (check ctx layout p) p.todo []
              (.leaf (check ctx layout p []) []) lib) := by
          unfold walk; exact if_pos hb
        rw [hwn] at hw
        obtain ⟨g₁, -, hw'⟩ := Expr.bind_ok hw
        exact walkL_noGetBlock_rest ctx p.signals (check ctx layout p) lib p.todo []
          (.leaf (check ctx layout p []) []) h rfl
          (fun _ _ _ hl => by obtain ⟨-, rfl, rfl⟩ := leaf_ok_gbl hl; rfl) g₁ g r hw'
    have hcut1 : cutInWithGetBlockMulti ctx layout (Nested.resume p r) g =
        (Nested.resume p r).cutAfterWithGetBlock ctx layout g := by
      rw [cutInWithGetBlockMulti]
      split
      · rename_i s ss _ hs
        have hsite : Cursor.siteWithGetBlock (Nested.resume p r).signals s = Bool.true := by
          have hs_r : r = s :: ss := hs
          have hs' : Cursor.site p.signals s = Bool.true := hrSite s ss hs_r
          have hng1 : GetBlockCut.noGetBlockStmt s := by
            rw [hs_r] at hrNG
            unfold GetBlockCut.noGetBlockList at hrNG
            simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hrNG
            exact hrNG.1
          change Cursor.siteWithGetBlock p.signals s = Bool.true
          rw [GetBlockCut.siteWithGetBlock_eq_site_of_noGetBlock hng1]
          exact hs'
        rw [unitHeadWithGetBlock_site hsite]
      · rfl
    have hcut2 : cutIn ctx layout (Nested.resume p r) g =
        (Nested.resume p r).cutAfter ctx layout g :=
      cutIn_resume ctx layout p r hrSite g
    show (cutInWithGetBlockMulti ctx layout (Nested.resume p r) g).toOption.getD .finish =
      (cutIn ctx layout (Nested.resume p r) g).toOption.getD .finish
    rw [hcut1, hcut2, cutAfterWithGetBlock_eq ctx layout g hrNG]

end Unroll

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.Unroll.reservedOnly_eq_nil_of_clear_eq
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAtWithGetBlock_eq_exitAt
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAtWithGetBlock_refuses_nonReserved
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAtWithGetBlock_scoped
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAtWithGetBlock_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.scopeStopWithGetBlock_spec
#axiomsClean VeriTile.TileLang.Scale.Unroll.scopeStopWithGetBlock_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetBlockMulti_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetBlockMulti_rest
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetBlockMulti_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlockMulti_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlockMulti_sound
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetBlockMulti_cut
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlockMulti_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.nextWithGetBlockMulti_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithGetBlockMulti_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithGetBlockMulti_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchWithGetBlockMulti_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetBlockMulti_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlockMulti_segment_eq
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetBlockMulti_next_eq

end VeriTile.TileLang.Scale
