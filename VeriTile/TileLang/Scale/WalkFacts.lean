import VeriTile.TileLang.Scale.CursorNested
import VeriTile.TileLang.DSL.Accepted

/-! UNSIGNED (#2804 P10). Provenance and name facts of the nested-site walk.

`Nested.walk_rest_site_lib` says only that the walk stops at some site. This module says
where the stop comes from and what the walk does to the names. It adds lemmas only; no
definition of `CursorNested` changes.

- `Walked ctx lib l f r g`: walking `l` from frame `f` runs statements of `l` one by one
  (`stmtFx`), or enters the arm of a branch that its condition selects, and stops before `r`
  in frame `g`. `walk_walked`: every successful walk of a cursor is such a path from its
  `todo`, after the pending write-back, which keeps the names.
- **Provenance (a).** `Leaves l r`: `r` is reached from `l` by dropping head statements and
  entering branch arms. `walk_leaves`: the statements a walk leaves satisfy `Leaves p.todo r`.
  A statement property that holds of every statement of `p.todo`, nested ones included
  (`Macro.anyNestedList q p.todo = false`), holds of the statements left
  (`Leaves.anyNestedList`), and in particular of the stopping site (`walk_head`). The names
  the statements left bind are among those `p.todo` binds (`Leaves.rebindsList`).
- **Name preservation (b).** `walk_names`: the walk only prepends bindings, each of a name
  `p.todo` binds (`Macro.rebinds`; a loop body's bindings do not escape the loop). Hence
  `walk_lookup`: a name `p.todo` does not bind keeps its value. `walk_lookup_internal`: if
  every name `p.todo` binds is a source identifier, every name that is not one keeps its
  value; the barrier names `SyncCut.phaseName` and `SyncCut.threadsName` are not
  (`sourceIdentifier_phaseName`, `sourceIdentifier_threadsName`), and `walk_phaseOf` and
  `walk_threadsOf` state their case. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ## Name frames of the executor's statements -/

/-- `g`'s names are `f`'s with bindings of names in `ns` prepended. -/
def NamesFrom (ns : List Name) (f g : Expr.Frame) : Prop :=
  ∃ bs : List (Name × Expr.Scalar), g.names = bs ++ f.names ∧ ∀ x ∈ bs, x.1 ∈ ns

namespace NamesFrom

theorem refl {ns : List Name} {f g : Expr.Frame} (h : g.names = f.names) : NamesFrom ns f g :=
  ⟨[], by simpa using h, by simp⟩

theorem mono {ns ms : List Name} {f g : Expr.Frame} (h : NamesFrom ns f g)
    (hs : ∀ n ∈ ns, n ∈ ms) : NamesFrom ms f g := by
  obtain ⟨bs, hg, hb⟩ := h
  exact ⟨bs, hg, fun x hx => hs _ (hb x hx)⟩

theorem trans {ns : List Name} {f g k : Expr.Frame} (h₁ : NamesFrom ns f g)
    (h₂ : NamesFrom ns g k) : NamesFrom ns f k := by
  obtain ⟨bs, hg, hb⟩ := h₁
  obtain ⟨cs, hk, hc⟩ := h₂
  refine ⟨cs ++ bs, by rw [hk, hg, List.append_assoc], fun x hx => ?_⟩
  rcases List.mem_append.1 hx with h | h
  · exact hc x h
  · exact hb x h

/-- A name outside `ns` keeps its value. -/
theorem lookup {ns : List Name} {f g : Expr.Frame} (h : NamesFrom ns f g) {n : Name}
    (hn : n ∉ ns) : g.names.lookup n = f.names.lookup n := by
  obtain ⟨bs, hg, hb⟩ := h
  rw [hg]
  clear hg
  induction bs with
  | nil => rfl
  | cons x bs ih =>
    obtain ⟨m, v⟩ := x
    have hm : m ≠ n := fun e => hn (e ▸ hb (m, v) List.mem_cons_self)
    have hbeq : (n == m) = Bool.false := by simpa using Ne.symm hm
    simp only [List.cons_append, List.lookup, hbeq]
    exact ih fun x hx => hb x (List.mem_cons_of_mem _ hx)

end NamesFrom

/-- The value an assignment binds: a real literal is bound as a `float32`. -/
def assignedValue : Expr.Scalar → Expr.Scalar
  | .float .real x => .float .fp32 x
  | v => v

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem assign_variable_names {f g : Expr.Frame} {id : Name} {v : Expr.Scalar}
    (h : assign f (.variable id) v = .ok g) : g.names = (id, assignedValue v) :: f.names := by
  revert h
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  intro h
  by_cases hf : id ∈ f.fixed
  · simp [hf, bind, Except.bind] at h
  cases v
  all_goals try cases ‹Triton.FloatDType›
  all_goals cases hl : f.names.lookup id
  all_goals try (rename_i old; cases old)
  all_goals try cases ‹Triton.FloatDType›
  all_goals simp +decide [hf, hl, bind, Except.bind, pure, Except.pure] at h
  all_goals (subst h; rfl)

open private assign from VeriTile.TileLang.DSL.Expr in
open private assign_index from VeriTile.TileLang.Exec.Footprint in
private theorem assign_index_names {f g : Expr.Frame} {b : Name} {cs : List Index}
    {v : Expr.Scalar} (h : assign f (.index b cs) v = .ok g) : g.names = f.names := by
  obtain ⟨_, _, rfl, -⟩ := assign_index f f.memory b cs v rfl g h
  rfl

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem assign_unpack {f g : Expr.Frame} {ns : List Name} {v : Expr.Scalar} :
    assign f (.unpack ns) v ≠ .ok g := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp [throw, throwThe, MonadExceptOf.throw]

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem assign_names {f g : Expr.Frame} {dst : Place} {v : Expr.Scalar} {x : Value}
    (h : assign f dst v = .ok g) : NamesFrom (Macro.rebinds (.assign dst x)) f g := by
  cases dst with
  | «variable» id => exact ⟨[(id, assignedValue v)], assign_variable_names h, by simp [Macro.rebinds]⟩
  | index b cs => exact .refl (assign_index_names h)
  | unpack ns => exact absurd h assign_unpack

open private assign from VeriTile.TileLang.DSL.Expr in
/-- Binding the pairs of `ps` one by one as single names binds only their names. -/
private theorem fold_names {ns : List Name} :
    ∀ (ps : List (Name × Expr.Scalar)) (f g : Expr.Frame), (∀ p ∈ ps, p.1 ∈ ns) →
      ps.foldlM (fun g p => assign g (.variable p.1) p.2) f = .ok g → NamesFrom ns f g
  | [], f, g, _, h => by cases h; exact .refl rfl
  | p :: ps, f, g, hp, h => by
    simp only [List.foldlM_cons] at h
    obtain ⟨f₁, h₁, h⟩ := Expr.bind_ok h
    exact NamesFrom.trans (⟨[(p.1, assignedValue p.2)], assign_variable_names h₁,
      by simpa using hp p List.mem_cons_self⟩ : NamesFrom ns f f₁)
      (fold_names ps f₁ g (fun q hq => hp q (List.mem_cons_of_mem _ hq)) h)

/-- An expression statement binds only the names it rebinds. A tuple assignment
`a, b = x, y` binds each of its targets. -/
theorem step_names {f g : Expr.Frame} {s : Statement} (h : Expr.step f s = .ok g) :
    NamesFrom (Macro.rebinds s) f g := by
  cases s with
  | assign dst x =>
    cases dst with
    | unpack ns =>
      cases x
      case tuple xs =>
        obtain ⟨vs, -, h⟩ := Expr.bind_ok h
        repeat' split at h
        all_goals first
          | exact (fold_names (ns := ns) (ns.zip vs) f g (fun p hp => (List.of_mem_zip hp).1)
              h).mono fun n hn => by simp [Macro.rebinds, hn]
          | cases h
      all_goals
        obtain ⟨v, -, h⟩ := Expr.bind_ok h
        exact assign_names h
    | _ =>
      obtain ⟨v, -, h⟩ := Expr.bind_ok h
      exact assign_names h
  | update dst op x =>
    simp only [Expr.step] at h
    have hr : Macro.rebinds (.update dst op x) = Macro.rebinds (.assign dst x) := rfl
    rw [hr]
    cases dst with
    | unpack ns =>
      obtain ⟨o, ho, -⟩ := Expr.bind_ok h
      cases ho
    | _ =>
      obtain ⟨o, -, h⟩ := Expr.bind_ok h
      obtain ⟨v, -, h⟩ := Expr.bind_ok h
      obtain ⟨w, -, h⟩ := Expr.bind_ok h
      exact assign_names h
  | _ => simp [Expr.step, throw, throwThe, MonadExceptOf.throw] at h

private theorem allocate_names {st : Name → String} {c : Cta} {f g : Expr.Frame} {a : Allocation}
    {tid : Option Nat} {consts : List (Name × Expr.Scalar)}
    {localOracle : DistState → Addr → VeriTile.Triton.MemCell} {havocLocal : Bool}
    (h : allocate st c f a tid consts localOracle havocLocal = .ok g) :
    ∃ v, g.names = (a.name, v) :: f.names := by
  unfold allocate at h
  simp only at h
  split at h
  all_goals try split_ifs at h
  all_goals
    try (obtain ⟨sd, hsd, h⟩ := Expr.bind_ok h; try cases hsd)
  all_goals
    obtain ⟨r, hr, h⟩ := Expr.bind_ok h
    cases h
  all_goals exact ⟨_, rfl⟩

private theorem iter_names {β : Type} {k : β → Fx} {ns : List Name}
    (hk : ∀ x f g, (k x).run f = .ok g → NamesFrom ns f g) :
    ∀ (xs : List β) f g, (Fx.iter k xs).run f = .ok g → NamesFrom ns f g
  | [], f, g, h => by cases h; exact .refl rfl
  | x :: xs, f, g, h => by
    obtain ⟨f₁, h₁, h₂⟩ := Expr.bind_ok h
    exact (hk x f f₁ h₁).trans (iter_names hk xs f₁ g h₂)

mutual
/-- UNSIGNED (#2804 P10). **A statement binds only the names it rebinds.** The names after
`stmtFx` are the names before with bindings of `Macro.rebinds s` prepended. -/
theorem stmtFx_names (ctx : Worker) (lib : Ops.Library) :
    ∀ (s : Statement) (f g : Expr.Frame), (stmtFx ctx s lib).run f = .ok g →
      NamesFrom (Macro.rebinds s) f g
  | .assign dst x, f, g, h => by
    have hstep : (stepFx (.assign dst x)).run f = .ok g → NamesFrom (Macro.rebinds (.assign dst x)) f g :=
      fun h => step_names h
    cases dst with
    | «variable» n =>
      cases x
      case call callee args =>
        simp only [stmtFx] at h
        split at h
        · rename_i a ha
          obtain ⟨v, hv⟩ := allocate_names h
          have hn : a.name = n := by simpa using List.find?_some ha
          exact ⟨[(a.name, v)], hv, by simp [Macro.rebinds, hn]⟩
        · exact hstep h
      all_goals exact hstep h
    | index b cs => exact hstep h
    | unpack ns => exact hstep h
  | .annotate .., f, g, h => step_names h
  | .update .., f, g, h => step_names h
  | .ret .., f, g, h => step_names h
  | .kernel .., f, g, h => step_names h
  | .role .., f, g, h => step_names h
  | .assertStatic .., f, g, h => step_names h
  | .breakLoop, f, g, h => step_names h
  | .continueLoop, f, g, h => step_names h
  | .invoke n args, f, g, h => by
    simp only [stmtFx, invokeFx, applyContract] at h
    obtain ⟨k, -, h⟩ := Expr.bind_ok h
    split at h
    · cases h; exact .refl rfl
    · cases h
  | .branch c yes no, f, g, h => by
    have hy := stmtsFx_names ctx lib yes
    have hn := stmtsFx_names ctx lib no
    simp only [stmtFx, Fx.cond] at h
    obtain ⟨v, -, h⟩ := Expr.bind_ok h
    split at h
    · split at h
      · exact (hy f g h).mono fun n hn => by simp [Macro.rebinds, hn]
      · exact (hn f g h).mono fun n hn => by simp [Macro.rebinds, hn]
    · cases h
  | .whileLoop c code, f, g, h => by
    have hb := stmtsFx_names ctx lib code
    simp only [stmtFx, counterFx] at h
    split at h
    · cases h
    · simp only [Fx.cond] at h
      obtain ⟨st, -, h⟩ := Expr.bind_ok h
      refine (iter_names (ns := Macro.rebindsList code) (fun k f g h => ?_) _ f g h).mono
        fun n hn => by simp [Macro.rebinds, hn]
      simp only [Fx.seq, Fx.ok] at h
      obtain ⟨f₁, h₁, h⟩ := Expr.bind_ok h
      obtain ⟨u, -, h⟩ := Expr.bind_ok h
      cases h
      exact hb f g h₁
  | .loop bs iter args code, f, g, h => by
    simp only [stmtFx] at h
    split at h
    · simp only [Fx.cond] at h
      obtain ⟨plan, -, h⟩ := Expr.bind_ok h
      refine iter_names (fun b f g h => ?_) _ f g h
      simp only [Fx.scope, iteration] at h
      obtain ⟨u, -, h⟩ := Expr.bind_ok h
      cases h
      exact .refl rfl
    · cases h

/-- UNSIGNED (#2804 P10). `stmtFx_names` for a statement list. -/
theorem stmtsFx_names (ctx : Worker) (lib : Ops.Library) :
    ∀ (l : List Statement) (f g : Expr.Frame), (stmtsFx ctx l lib).run f = .ok g →
      NamesFrom (Macro.rebindsList l) f g
  | [], f, g, h => by cases h; exact .refl rfl
  | s :: ss, f, g, h => by
    simp only [stmtsFx, Fx.seq] at h
    obtain ⟨f₁, h₁, h₂⟩ := Expr.bind_ok h
    exact ((stmtFx_names ctx lib s f f₁ h₁).mono fun n hn => by simp [Macro.rebindsList, hn]).trans
      ((stmtsFx_names ctx lib ss f₁ g h₂).mono fun n hn => by simp [Macro.rebindsList, hn])
end

/-- An assignment of a natural literal to a name binds it to that integer. -/
theorem stmtFx_assign_integer {ctx : Worker} {lib : Ops.Library} {n : Name} {k : Nat}
    {f g : Expr.Frame} (h : (stmtFx ctx (.assign (.variable n) (.integer k)) lib).run f = .ok g) :
    g.names.lookup n = some (.integer k) := by
  have h' : Expr.step f (.assign (.variable n) (.integer k)) = .ok g := h
  simp only [Expr.step] at h'
  obtain ⟨v, hv, h'⟩ := Expr.bind_ok h'
  have hv' : v = .integer k := by
    revert hv; rw [Expr.eval.eq_def]
    simp only [bind, Except.bind, pure, Except.pure]
    split <;> simp_all
  subst hv'
  rw [assign_variable_names h']
  simp [List.lookup, assignedValue]

/-! ## The paths of a walk -/

/-- UNSIGNED (#2804 P10). **A walk path**: walking `l` from `f` stops before `r` in `g`. Each
step runs the head statement, or enters the arm its branch condition selects. -/
inductive Walked (ctx : Worker) (lib : Ops.Library) :
    List Statement → Expr.Frame → List Statement → Expr.Frame → Prop
  | stop (l : List Statement) (f : Expr.Frame) : Walked ctx lib l f l f
  | step {s : Statement} {ss r : List Statement} {f f' g : Expr.Frame} :
      (stmtFx ctx s lib).run f = .ok f' → Walked ctx lib ss f' r g → Walked ctx lib (s :: ss) f r g
  | branch {c : Value} {yes no ss r : List Statement} {f g : Expr.Frame} (b : Bool) :
      Expr.eval f c = .ok (.boolean b) → Walked ctx lib ((if b then yes else no) ++ ss) f r g →
      Walked ctx lib (.branch c yes no :: ss) f r g

/-- UNSIGNED (#2804 P10). **Structural provenance**: `r` is reached from `l` by dropping head
statements and entering branch arms. -/
inductive Leaves : List Statement → List Statement → Prop
  | refl (l : List Statement) : Leaves l l
  | drop {s : Statement} {l r : List Statement} : Leaves l r → Leaves (s :: l) r
  | arm {c : Value} {yes no l r : List Statement} (b : Bool) :
      Leaves ((if b then yes else no) ++ l) r → Leaves (.branch c yes no :: l) r

namespace Leaves

theorem trans {a b c : List Statement} (h₁ : Leaves a b) (h₂ : Leaves b c) : Leaves a c := by
  induction h₁ with
  | refl => exact h₂
  | drop _ ih => exact .drop (ih h₂)
  | arm b _ ih => exact .arm b (ih h₂)

private theorem anyNestedList_append (q : Statement → Bool) (l m : List Statement) :
    Macro.anyNestedList q (l ++ m) = (Macro.anyNestedList q l || Macro.anyNestedList q m) := by
  induction l with
  | nil => simp [Macro.anyNestedList]
  | cons s l ih => simp [Macro.anyNestedList, ih, Bool.or_assoc]

private theorem rebindsList_append (l m : List Statement) :
    Macro.rebindsList (l ++ m) = Macro.rebindsList l ++ Macro.rebindsList m := by
  induction l with
  | nil => simp [Macro.rebindsList]
  | cons s l ih => simp [Macro.rebindsList, ih]

/-- A property of every statement of `l`, nested ones included, holds of what is left. -/
theorem anyNestedList {q : Statement → Bool} {l r : List Statement} (h : Leaves l r)
    (hq : Macro.anyNestedList q l = Bool.false) : Macro.anyNestedList q r = Bool.false := by
  induction h with
  | refl => exact hq
  | drop _ ih =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hq
    exact ih hq.2
  | arm b _ ih =>
    simp only [Macro.anyNestedList, Macro.anyNested, Bool.or_eq_false_iff] at hq
    refine ih ?_
    rw [anyNestedList_append]
    cases b <;> simp [hq]

/-- What is left binds only names `l` binds. -/
theorem rebindsList {l r : List Statement} (h : Leaves l r) :
    ∀ n ∈ Macro.rebindsList r, n ∈ Macro.rebindsList l := by
  induction h with
  | refl => exact fun _ h => h
  | drop _ ih => exact fun n hn => by simp [Macro.rebindsList, ih n hn]
  | arm b _ ih =>
    intro n hn
    have := ih n hn
    rw [rebindsList_append] at this
    simp only [Macro.rebindsList, Macro.rebinds, List.mem_append]
    cases b <;> simp only [List.mem_append, if_true, if_false, Bool.false_eq_true] at this <;> tauto

end Leaves

namespace Walked

/-- UNSIGNED (#2804 P10). **Provenance (a) of a path.** -/
theorem leaves {ctx : Worker} {lib : Ops.Library} {l r : List Statement} {f g : Expr.Frame}
    (h : Walked ctx lib l f r g) : Leaves l r := by
  induction h with
  | stop => exact .refl _
  | step _ _ ih => exact .drop ih
  | branch b _ _ ih => exact .arm b ih

/-- UNSIGNED (#2804 P10). **Name preservation (b) of a path.** -/
theorem names {ctx : Worker} {lib : Ops.Library} {l r : List Statement} {f g : Expr.Frame}
    (h : Walked ctx lib l f r g) : NamesFrom (Macro.rebindsList l) f g := by
  induction h with
  | stop => exact .refl rfl
  | @step s ss r f f' g hs _ ih =>
    exact ((stmtFx_names ctx lib s f f' hs).mono fun n hn => by simp [Macro.rebindsList, hn]).trans
      (ih.mono fun n hn => by simp [Macro.rebindsList, hn])
  | @branch c yes no ss r f g b _ hw ih =>
    exact ih.mono (Leaves.rebindsList (.arm (c := c) b (.refl _)))

end Walked

private theorem stmts_walked {ctx : Worker} {lib : Ops.Library} :
    ∀ (code r : List Statement) (f g : Expr.Frame), (stmtsFx ctx code lib).run f = .ok g →
      Walked ctx lib (code ++ r) f r g
  | [], r, f, g, h => by cases h; exact .stop r f
  | s :: ss, r, f, g, h => by
    simp only [stmtsFx, Fx.seq] at h
    obtain ⟨f₁, h₁, h₂⟩ := Expr.bind_ok h
    exact .step h₁ (stmts_walked ss r f₁ g h₂)

/-- The pending write-back changes memory only. -/
theorem writeback_names {ctx : Worker} {pending : Option LocalWord} {f g : Expr.Frame}
    (h : (LocalWord.writeback ctx pending).run f = .ok g) : g.names = f.names := by
  unfold LocalWord.writeback at h
  split at h
  · cases h; rfl
  · split at h
    · split at h
      · cases h; rfl
      · cases h
    · cases h

namespace Nested

/-- UNSIGNED (#2804 P10). **Every walk of a cursor is a path from its `todo`**, after the
pending write-back. -/
theorem walk_walked {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r)) :
    ∃ f₀, (LocalWord.writeback ctx p.pending).run f = .ok f₀ ∧ Walked ctx lib p.todo f₀ r g := by
  unfold walk at h
  split at h
  · simp only [Walk.seq] at h
    obtain ⟨f₀, h₀, h⟩ := Expr.bind_ok h
    refine ⟨f₀, h₀, ?_⟩
    have key := walkL_rec_lib ctx p.signals (check ctx layout p) lib
      (fun W l => ∀ f g r, W.run f = .ok (g, r) → Walked ctx lib l f r g)
      (fun s after _ f g r h => by
        simp only [Walk.leaf] at h
        obtain ⟨u, -, h⟩ := Expr.bind_ok h
        cases h
        exact .stop _ _)
      (fun _ _ _ _ _ h => by cases h)
      (fun s after K hK f g r h => by
        obtain ⟨f₁, h₁, h⟩ := Expr.bind_ok h
        exact .step h₁ (hK f₁ g r h))
      (fun c yes no after K k hb hv hP f g r h => by
        simp only [Walk.cond] at h
        obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
        by_cases hbool : ∃ b : Bool, v = .boolean b
        · obtain ⟨b, rfl⟩ := hbool
          rw [hb] at h
          exact .branch b hv₁ (hP b f g r h)
        · rw [hv v fun b e => hbool ⟨b, e⟩] at h
          cases h)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        simp only [Walk.leaf] at h
        obtain ⟨u, -, h⟩ := Expr.bind_ok h
        cases h
        exact .stop _ _)
    simpa only [List.append_nil] using key f₀ g r h
  · rename_i hb
    simp only [flat, Cursor.checkedEffect, Fx.seq] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    obtain ⟨g₁, h₁, h₂⟩ := Expr.bind_ok hrun
    simp only [Fx.cond, Fx.ok] at h₂
    obtain ⟨u, -, h₂⟩ := Expr.bind_ok h₂
    have e : g₀ = g₁ := (Except.ok.inj h₂).symm
    rw [e] at hg
    have hg' : (g₁, p.rest) = (g, r) := hg
    obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
    rw [← h1, ← h2]
    have he : p.effect ctx lib =
        Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx p.code lib) := by
      simp [Cursor.effect, Cursor.localPrefix, hb]
    rw [he] at h₁
    simp only [Fx.seq] at h₁
    obtain ⟨f₀, h₀, h₁⟩ := Expr.bind_ok h₁
    refine ⟨f₀, h₀, ?_⟩
    rw [Cursor.todo_split]
    exact stmts_walked p.code p.rest f₀ g₁ h₁

/-- UNSIGNED (#2804 P10). **Provenance (a).** The statements a walk leaves are reached from the
cursor's own statements by dropping head statements and entering branch arms. -/
theorem walk_leaves {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r)) : Leaves p.todo r := by
  obtain ⟨_, _, hw⟩ := walk_walked h
  exact hw.leaves

/-- UNSIGNED (#2804 P10). A statement property of every statement of the cursor, nested ones
included, holds of the site at which the walk stops. -/
theorem walk_head {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {s : Statement} {ss : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, s :: ss))
    {q : Statement → Bool} (hq : Macro.anyNestedList q p.todo = Bool.false) :
    q s = Bool.false ∧ Cursor.site p.signals s = Bool.true := by
  refine ⟨?_, walk_rest_site_lib h⟩
  have := (walk_leaves h).anyNestedList hq
  simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at this
  have hs := this.1
  cases s <;> simp_all [Macro.anyNested]

/-- UNSIGNED (#2804 P10). **Name preservation (b).** The walk only prepends bindings, each of a
name the cursor's statements bind. -/
theorem walk_names {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r)) :
    NamesFrom (Macro.rebindsList p.todo) f g := by
  obtain ⟨f₀, h₀, hw⟩ := walk_walked h
  exact (NamesFrom.refl (writeback_names h₀)).trans hw.names

/-- UNSIGNED (#2804 P10). A name the cursor's statements do not bind keeps its value. -/
theorem walk_lookup {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r)) {n : Name}
    (hn : n ∉ Macro.rebindsList p.todo) : g.names.lookup n = f.names.lookup n :=
  (walk_names h).lookup hn

/-- UNSIGNED (#2804 P10). When every name the cursor's statements bind is a source identifier,
every name that is not one keeps its value. -/
theorem walk_lookup_internal {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r))
    (hsrc : ∀ m ∈ Macro.rebindsList p.todo, sourceIdentifier m = Bool.true) {n : Name}
    (hn : sourceIdentifier n = Bool.false) : g.names.lookup n = f.names.lookup n :=
  walk_lookup h fun hm => by simp [hsrc n hm] at hn

end Nested

theorem sourceIdentifier_phaseName : sourceIdentifier SyncCut.phaseName = Bool.false := by
  decide

theorem sourceIdentifier_threadsName : sourceIdentifier SyncCut.threadsName = Bool.false := by
  decide

namespace Nested

/-- UNSIGNED (#2804 P10). The walk keeps the barrier phase when the cursor's statements do not
bind its name. -/
theorem walk_phaseOf {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r))
    (hn : SyncCut.phaseName ∉ Macro.rebindsList p.todo) :
    SyncCut.phaseOf g.names = SyncCut.phaseOf f.names := by
  simp only [SyncCut.phaseOf, walk_lookup h hn]

/-- UNSIGNED (#2804 P10). The walk keeps the block thread count when the cursor's statements do
not bind its name. -/
theorem walk_threadsOf {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    {r : List Statement} (h : (walk ctx layout p lib).run f = .ok (g, r))
    (hn : SyncCut.threadsName ∉ Macro.rebindsList p.todo) :
    SyncCut.threadsOf g.names = SyncCut.threadsOf f.names := by
  simp only [SyncCut.threadsOf, walk_lookup h hn]

end Nested
end VeriTile.TileLang.Scale
