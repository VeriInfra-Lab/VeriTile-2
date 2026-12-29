import VeriTile.TileLang.Scale.CursorNested
import VeriTile.TileLang.Scale.WarpShuffle

/-! UNSIGNED (#2804 F7c). Communication sites in static serial loops.

`Nested.program` refuses a site inside a loop (DL-121). This module admits one class of
loops by unrolling them before the cursor starts, and keeps the refusal for every other loop.

**Admitted loop.** `for i in T.serial(a, b, c)` (or `range`, `T.Serial`) whose start, stop and
step are integer literals after specialization, with `0 < c`, `b < 2^31`, `c < 2^31` and at
least one iteration, and whose body is one communication site that binds no name. The static
count is what `runLoop` computes. Because the body binds nothing, no binding of the body is
live after the loop.

**Transformation.** `Unroll.unrollL` replaces each admitted loop, at the top level and inside
branch arms, by its iterations `Unroll.unit i v [site]`, one `for i in T.serial(v, v + 1)` per
value `v`. `unrollL_run` proves that the footprinted executor gives the unrolled stream the
same meaning as the source stream, frame for frame and error for error; `unrollL_exec` states
it for `execStmts`.

**Cursor.** `Unroll.program` is `Nested.program` with one more stop: a unit iteration around a
site. Its cut `cutIn` resolves the site with the unchanged `Cursor.resolveCut` in the
iteration's scope, the frame `runLoop` gives the body, and its continuation leaves that scope:
it restores the frame's names, fixed names and floats and runs the rest of the iteration as a
unit iteration again (`exit_run`). `exitChecked` lets a continuation leave only if it kept the
scope's lexical state, and refuses it by `scopeRefusal` otherwise (DL-123). `Cursor.lean` and
`CursorNested.lean` are unchanged.

- `program_sound`: every segment has sound footprints.
- `segment_eq`, `next_eq`: where `localPrefix` succeeds, the program is `Cursor.program`.
- `walk_stmts`, `walk_exec`: a walk that stops before `r` in frame `g` has the sequential
  meaning of the source.
- `walk_cut`, `walk_rest_stop`, `program_run`: the walk stops only before a stop whose cut
  resolves, and that cut is the next event.
- `next_determine`: the next event depends only on the read footprint and local state.
- `exit_run`, `cutIn_unit`, `exitChecked_run`: every continuation of a cut in an iteration
  passes `exitChecked`, and one that passes with unchanged names has the meaning of the rest of
  the iteration in scope, then the statements after it. For the lowering arm, `exitAt_run_lowering`
  only unfolds the continuation through the replayed frame `g'`. No theorem shows that `g'` agrees
  with `c.frame σ`, so the meaning of this arm is declared, not proved.

**Evaluated headers (#2804 P5, P5(1B)).** A serial loop that `unrollL` leaves in place, around one
site that binds nothing, with a header that reads no buffer (`dynamic?`) and a side-effect-free
constant-in-frame step (`constantStep`), is planned by the walk in the frame that reaches it
(`dynPlan`): `loopPlan` evaluates start, stop and step once and gives the iterations `runLoop`
visits. The walk continues with no iteration or stops before the first unit iteration `units`; an
iteration value outside `0 ≤ v < 2^31 - 1` is refused (`valueRefusal`). `dynamic_run` gives the
unit iterations the loop's meaning. This matches the pin's `T.serial` (TileScale `9ba8a605`
`tilelang/language/loop.py` L123–132 and `language/v2/builder.py` L296–323): a constant literal step
takes the sign-aware path (`ceildiv(stop - start, step)` or `ceildiv(start - stop, -step)`), while
a non-literal step takes TVM's `tir.ceildiv(stop - start, step)` (`src/tir/op/op.cc` L586–592,
`floordiv(a + b - 1, b)` — the pin's "undefined behavior" path), which agrees with `Exec.loopPlan`
for every positive step `> 0` and differs for negative steps. `dynPlan` therefore refuses any
non-literal step whose evaluated value is `≤ 0` (`nonPositiveStepRefusal`), keeping every admitted
loop exact against both pin paths. The pin's C loop re-tests `v < min + extent` before each
iteration (`src/target/codegen_cuda.cc` L359–366); a header that reads no buffer has its entry
value there, since TIR variables are immutable.

**Scoped walk & nested unit stack (#2804 P5b, P5 1A).** The evaluated-header arm admits any body
that reaches a site binding no name or a nested `unitHead?` (`stop`). The walk runs each iteration
in its scope (`scopeW`, as `Exec.iteration`: `enter`, then only memory escapes). At a stop after a
local prefix it leaves the scope and stops before `unit i v (Rb ++ stop :: rest)`, where `Rb`
rebinds the iteration's scalars to their values at the stop with `replayable` statements
(`replayValue` memory-free literals/identifiers/`+`/`-`/`*` and `T.alloc_var` declarations);
`scopeStop` checks that replaying `Rb` from the iteration's entry gives the stop frame's names,
fixed names and floats, and refuses the stop otherwise (`replayRefusal`). `cutIn` replays `Rb` and
recurses through nested `unitHead?` stops before resolving the site and re-wrapping every
continuation through nested `exitAt`; with `Rb = []` and one level it is the F7c cut. Note: the
meaning lemmas `cutIn_unit` and `exitAt_run` are stated for one level; the nested peel/re-wrap
path is covered by `cutIn_unit_nested` and exact-continuation-todo tests (no theorem composes
`exitAt_run` through two levels). The `_lib` theorems (`walk_sound_lib`, `program_sound_lib`,
`next_determine_lib`, and the library-general `walk_stmts`, `walk_cut`, `program_run`) carry a
per-thread library, and `threadLaunchLib` is `Nested.threadLaunch` with this program;
`Nested.threadLaunchAt` runs it.

Every other loop, a `while` loop and a role keep the refusal `Nested.loopRefusal` (DL-121).
The admitted class is DL-122; the run-time check of `exit_run`'s premise is DL-123. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Unroll

open private intBound from VeriTile.TileLang.Exec.Stmt

/-! ## The transformation -/

/-- One iteration `for i in T.serial(v, v + 1): body`. -/
def unit (i : Name) (v : Nat) (body : List Statement) : Statement :=
  .loop [i] `T.serial [.pos (.integer v), .pos (.integer (v + 1))] body

/-- The iteration values of an admitted loop, its binder and its site. -/
def plan? (signals : List Name) : Statement → Option (Name × List Nat × Statement)
  | s@(.loop _ _ _ [t]) =>
    match s.loopForm with
    | .ok ⟨.serial, [⟨i, .integer a, .integer b, .integer c⟩], _⟩ =>
      let n := (b - a + c - 1) / c
      if 0 < c && c < 2^31 && 0 < n && b < 2^31 && Cursor.site signals t &&
          (Macro.rebinds t).isEmpty then
        some (i, (List.range n).map (a + c * ·), t)
      else none
    | _ => none
  | _ => none

mutual
/-- Unroll the admitted loops of a statement, inside branch arms too. -/
def unrollS (signals : List Name) : Statement → List Statement
  | .branch c yes no => [.branch c (unrollL signals yes) (unrollL signals no)]
  | s => match plan? signals s with
    | some (i, vs, t) => vs.map fun v => unit i v [t]
    | none => [s]

/-- Unroll the admitted loops of a statement list. -/
def unrollL (signals : List Name) : List Statement → List Statement
  | [] => []
  | s :: ss => unrollS signals s ++ unrollL signals ss
end

/-! ## Literal loop plans -/

private theorem intBound_lit (f : Expr.Frame) {n : Nat} (h : n < 2^31) :
    intBound f (.integer n) = .ok (n : Int) := by
  have h' : n < 2147483648 := h
  simp [intBound, Expr.eval, h', bind, Except.bind, pure, Except.pure]

/-- The plan of a serial loop with literal bounds. -/
theorem loopPlan_lit (f : Expr.Frame) (i : Name) {a b c : Nat} (B : List Statement)
    (ha : a < 2^31) (hb : b < 2^31) (hc : c < 2^31) (hc0 : 0 < c) :
    loopPlan f ⟨.serial, [⟨i, .integer a, .integer b, .integer c⟩], B⟩ =
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else .ok ((List.range ((b - a + c - 1) / c)).map fun k =>
        [(i, Expr.Scalar.integer ((a + c * k : Nat) : Int))]) := by
  cases hfix : f.fixed.contains i
  · have hn : ¬ i ∈ f.fixed := by simpa using hfix
    simp [loopPlan, loopPlanWith, intBound_lit f ha, intBound_lit f hb, intBound_lit f hc, hn,
      Nat.pos_iff_ne_zero.1 hc0, bind, Except.bind, pure, Except.pure]
    have hd : ((b : Int) - a).toNat = b - a := by omega
    have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
      intro l; induction l <;> simp_all
    rw [if_pos hc0, hd, hfm, List.map_map]
    rfl
  · have hn : i ∈ f.fixed := by simpa using hfix
    simp [loopPlan, loopPlanWith, hn, bind, Except.bind]

/-- The loop form of a unit iteration. -/
theorem unit_loopForm (i : Name) (v : Nat) (B : List Statement) :
    (unit i v B).loopForm = .ok ⟨.serial, [⟨i, .integer v, .integer (v + 1), .integer 1⟩], B⟩ := rfl

/-- The scope `runLoop` gives the body of iteration `v`. -/
def enter (f : Expr.Frame) (i : Name) (v : Nat) : Expr.Frame :=
  { f with names := (i, .integer v) :: f.names, fixed := i :: f.fixed }

/-- A unit iteration checks its binder, then runs as one scope of its body. -/
theorem unit_run (ctx : Worker) {lib : Ops.Library} (i : Name) {v : Nat} (B : List Statement)
    (hv : v + 1 < 2^31) (g : Expr.Frame) :
    (stmtFx ctx (unit i v B) lib).run g =
      if g.fixed.contains i then .error "duplicate or shadowed loop binder"
      else (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B lib)).run g := by
  have hp := loopPlan_lit g i B (by omega) hv (by decide) (by decide) (a := v) (b := v + 1) (c := 1)
  simp only [show v + 1 - v + 1 - 1 = 1 by omega, Nat.div_one, List.range_one, List.map_cons,
    List.map_nil, Nat.mul_zero, Nat.add_zero] at hp
  show (match (unit i v B).loopForm with
    | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
        Fx.iter (fun b => Fx.scope b (stmtsFx ctx B lib)) plan
    | .error e => Fx.fail e).run g = _
  rw [unit_loopForm]
  simp only [Fx.cond, hp]
  cases g.fixed.contains i
  · simp only [Bool.false_eq_true, if_false, bind, Except.bind, Fx.iter, Fx.seq, Fx.ok]
    cases (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B lib)).run g <;> rfl
  · rfl

/-- The scope of `unit_run` is `enter`. -/
theorem scope_run (ctx : Worker) {lib : Ops.Library} (i : Name) (v : Nat) (B : List Statement)
    (g : Expr.Frame) :
    (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B lib)).run g =
      (stmtsFx ctx B lib).run (enter g i v) >>= fun h => .ok { g with memory := h.memory } := rfl

/-! ## Meaning of the transformation -/

private theorem stmtsFx_append (ctx : Worker) {lib : Ops.Library} (l m : List Statement) (f : Expr.Frame) :
    (stmtsFx ctx (l ++ m) lib).run f = (stmtsFx ctx l lib).run f >>= (stmtsFx ctx m lib).run := by
  induction l generalizing f with
  | nil => rfl
  | cons s l ih =>
    show (stmtFx ctx s lib).run f >>= (stmtsFx ctx (l ++ m) lib).run =
      ((stmtFx ctx s lib).run f >>= (stmtsFx ctx l lib).run) >>= (stmtsFx ctx m lib).run
    cases (stmtFx ctx s lib).run f with
    | error => rfl
    | ok g => exact ih g

private theorem stmtsFx_single (ctx : Worker) {lib : Ops.Library} (s : Statement) (f : Expr.Frame) :
    (stmtsFx ctx [s] lib).run f = (stmtFx ctx s lib).run f := by
  show (stmtFx ctx s lib).run f >>= Fx.ok.run = _
  cases (stmtFx ctx s lib).run f <;> rfl

/-- Iterations in a frame whose binder is free run as the loop's iterations. -/
private theorem units_run (ctx : Worker) {lib : Ops.Library} (i : Name) (B : List Statement) :
    ∀ (vs : List Nat), (∀ v ∈ vs, v + 1 < 2^31) → ∀ g : Expr.Frame, g.fixed.contains i = Bool.false →
      (stmtsFx ctx (vs.map fun v => unit i v B) lib).run g =
        (Fx.iter (fun b => Fx.scope b (stmtsFx ctx B lib))
          (vs.map fun (v : Nat) => [(i, Expr.Scalar.integer (v : Int))])).run g
  | [], _, _, _ => rfl
  | v :: vs, hv, g, hg => by
    show (stmtFx ctx (unit i v B) lib).run g >>= _ =
      (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B lib)).run g >>= _
    rw [unit_run ctx i B (hv v (by simp)), hg, if_neg (by decide)]
    cases hs : (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B lib)).run g with
    | error => rfl
    | ok h =>
      have hh : h.fixed = g.fixed := by
        rw [scope_run] at hs
        obtain ⟨x, -, hx⟩ := Expr.bind_ok hs
        cases hx
        rfl
      show (stmtsFx ctx _ lib).run h = (Fx.iter _ _).run h
      exact units_run ctx i B vs (fun w hw => hv w (by simp [hw])) h (hh ▸ hg)

/-- An admitted loop and its iterations have the same meaning. -/
theorem plan_run (ctx : Worker) {signals : List Name} {s : Statement} {i : Name}
    {vs : List Nat} {t : Statement} (h : plan? signals s = some (i, vs, t)) (f : Expr.Frame) :
    (stmtsFx ctx (vs.map fun v => unit i v [t])).run f = (stmtFx ctx s).run f := by
  unfold plan? at h
  split at h
  case h_2 => cases h
  rename_i bs it args t'
  split at h
  case h_2 => cases h
  rename_i i' a b c B hl
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hc
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
  obtain ⟨⟨⟨⟨⟨hc0, hc1⟩, hn⟩, hb⟩, -⟩, -⟩ := hc
  cases h
  have hab : a < b := by
    by_contra h'
    have : b - a + c - 1 < c := by omega
    exact absurd hn (by rw [Nat.div_eq_of_lt this]; decide)
  have ha : a < 2^31 := by omega
  show _ = (match (Statement.loop bs it args [t]).loopForm with
    | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
        Fx.iter (fun b => Fx.scope b (stmtsFx ctx [t])) plan
    | .error e => Fx.fail e).run f
  rw [hl]
  simp only [Fx.cond, loopPlan_lit f i B ha hb hc1 hc0]
  cases hg : f.fixed.contains i
  · simp only [Bool.false_eq_true, if_false, bind, Except.bind]
    rw [units_run ctx i [t] _ (fun v hv => ?_) f hg, List.map_map]
    · rfl
    · simp only [List.mem_map, List.mem_range] at hv
      obtain ⟨k, hk, rfl⟩ := hv
      have h1 := (Nat.lt_div_iff_mul_lt hc0).1 hk
      rw [Nat.mul_comm] at h1
      generalize c * k = m at *
      omega
  · obtain ⟨n, hn'⟩ : ∃ n, (b - a + c - 1) / c = n + 1 := ⟨_, (Nat.succ_pred_eq_of_pos hn).symm⟩
    simp only [hn', List.range_succ_eq_map, List.map_cons, if_true, bind, Except.bind]
    show (stmtFx ctx (unit i (a + c * 0) [t])).run f >>= _ = _
    rw [unit_run ctx i [t] (by omega), hg, if_pos rfl]
    rfl

/-- The unrolled stream has the meaning of the source stream. -/
theorem unrollL_run (ctx : Worker) (signals : List Name) :
    ∀ l f, (stmtsFx ctx (unrollL signals l)).run f = (stmtsFx ctx l).run f := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro f
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss : ∀ g, (stmtsFx ctx (unrollL signals ss)).run g = (stmtsFx ctx ss).run g :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
    show (stmtsFx ctx (unrollS signals s ++ unrollL signals ss)).run f =
      (stmtFx ctx s).run f >>= (stmtsFx ctx ss).run
    rw [stmtsFx_append, funext hss]
    congr 1
    cases s
    case branch c yes no =>
      have hy := ih (sizeOf yes) (by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl
      have hno := ih (sizeOf no) (by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl
      show (stmtsFx ctx [.branch c (unrollL signals yes) (unrollL signals no)]).run f = _
      rw [stmtsFx_single]
      simp only [stmtFx, Fx.cond]
      cases Expr.eval f c with
      | error => rfl
      | ok v =>
        cases v with
        | boolean b =>
          cases b
          · exact hno f
          · exact hy f
        | _ => rfl
    all_goals
      rw [unrollS.eq_def]
      dsimp only
      split
      · rename_i h
        exact plan_run ctx h f
      · exact stmtsFx_single ctx _ f

/-- In a CTA context the same holds for the executor `execStmts`. -/
theorem unrollL_exec (ctx : Context) (signals : List Name) (l : List Statement) (f : Expr.Frame) :
    execStmts ctx f (unrollL signals l) = execStmts ctx f l := by
  rw [← stmtsFx_run, ← stmtsFx_run]
  exact unrollL_run ctx signals l f

/-! ## The cursor -/

/-- #2804 P5b, P5(1A). Pure memory-free value forms allowed in a replay prefix: integer/boolean
literals, variable references, negation, and pure `+`/`-`/`*` arithmetic (used to rebuild `.int64`
bindings from an enclosing `.int64` variable without reading memory). -/
def replayValue : Value → Bool
  | .integer _ | .boolean _ | .ident _ => Bool.true
  | .neg x => replayValue x
  | .binary .add x y | .binary .sub x y | .binary .mul x y => replayValue x && replayValue y
  | _ => Bool.false

/-- #2804 P5b, P5(1A). A statement that only binds a name without reading or writing memory:
a `replayValue` scalar assignment (wider than literals: admits memory-free `.ident`/`+`/`-`/`*`
expressions, which is sound because the prefix is either the iteration's real code or checked
against the stop frame by `scopeStop`) or a scalar cell's declaration (`T.alloc_var`, whose
allocation the context fixes). Its run reads and writes no memory (`replay_run`), so a unit
iteration can rebuild an iteration's bindings with it. -/
def replayable : Statement → Bool
  | .assign (.variable _) (.call `T.alloc_var []) => Bool.true
  | .assign (.variable _) v => replayValue v
  | _ => Bool.false

private theorem mem_of_dropWhile_eq_cons {α : Type} {p : α → Bool} {l : List α} {t : α} {S : List α}
    (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

/-- A unit iteration around either a non-rebinding site or a nested `unitHead?` (#2804 P5b, P5 1A),
after a prefix of `replayable` bindings: its binder, value, prefix, inner stop (site or nested unit
iteration), and the rest of its body. -/
def unitHead? (signals : List Name) :
    Statement → Option (Name × Nat × List Statement × Statement × List Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body =>
    match hdrop : body.dropWhile replayable with
    | t :: S =>
      if w == v + 1 && v + 1 < 2^31 &&
          ((Cursor.site signals t && (Macro.rebinds t).isEmpty) ||
           (unitHead? signals t).isSome) then
        some (i, v, body.takeWhile replayable, t, S)
      else none
    | [] => none
  | _ => none
termination_by s => sizeOf s
decreasing_by
  have hlt := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons hdrop)
  simp only [Statement.loop.sizeOf_spec]
  omega

/-- Where the walk stops: a site, or a (possibly nested) unit iteration around a site. -/
def stop (signals : List Name) (s : Statement) : Bool :=
  Cursor.site signals s || (unitHead? signals s).isSome

theorem unitHead_site {signals : List Name} {s : Statement} (h : Cursor.site signals s = Bool.true) :
    unitHead? signals s = none := by
  cases s
  case loop => simp [Cursor.site] at h
  all_goals simp [unitHead?]

private theorem site_not_replayable {signals : List Name} {t : Statement}
    (ht : Cursor.site signals t = Bool.true) : replayable t = Bool.false := by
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
          simp [Cursor.site] at ht
        · rename_i id' v' _ he
          cases he
          rfl
        · rfl
      all_goals simp [Cursor.site] at ht
    all_goals simp [replayable]
  all_goals simp [replayable]

private theorem unit_not_replayable {signals : List Name} {t : Statement}
    (ht : (unitHead? signals t).isSome = Bool.true) : replayable t = Bool.false := by
  cases t
  case loop => rfl
  all_goals simp [unitHead?] at ht

private theorem takeWhile_all (p : Statement → Bool) :
    ∀ l : List Statement, (l.takeWhile p).all p = Bool.true
  | [] => rfl
  | s :: ss => by
    cases h : p s
    · simp [List.takeWhile, h]
    · simp [List.takeWhile, h, takeWhile_all p ss]

private theorem split_replay {t : Statement} (ht : replayable t = Bool.false) :
    ∀ (Rb S : List Statement), Rb.all replayable = Bool.true →
      (Rb ++ t :: S).dropWhile replayable = t :: S ∧ (Rb ++ t :: S).takeWhile replayable = Rb
  | [], S, _ => by simp [ht]
  | s :: ss, S, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := split_replay ht ss S h.2
    simp [h.1, h1, h2]

/-- What `unitHead?` gives: a unit iteration of a replayable prefix, a stop (`t`) and a rest. -/
theorem unitHead_spec {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : unitHead? signals s = some (i, v, Rb, t, S)) :
    s = unit i v (Rb ++ t :: S) ∧ Rb.all replayable = Bool.true ∧ v + 1 < 2^31 := by
  unfold unitHead? at h
  split at h
  · rename_i i' v' w body
    split at h
    · rename_i t' S' hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨hw, hv⟩, -⟩ := hc
        cases h
        refine ⟨?_, takeWhile_all _ _, hv⟩
        rw [← hd, List.takeWhile_append_dropWhile, hw]
        rfl
      · cases h
    · cases h
  · cases h

/-- A unit iteration of a replayable prefix around a site that binds nothing is a stop. -/
theorem unit_stop {signals : List Name} {i : Name} {v : Nat} {Rb : List Statement}
    {t : Statement} {S : List Statement} (hv : v + 1 < 2^31) (hR : Rb.all replayable = Bool.true)
    (ht : Cursor.site signals t = Bool.true) (hr : (Macro.rebinds t).isEmpty = Bool.true) :
    unitHead? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay (site_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHead?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop
    cases hdrop
    simp [h2, ht, hr, hv']
  · rename_i hdrop
    rw [h1] at hdrop
    cases hdrop

/-- #2804 P5 (option 1A). A unit iteration of a replayable prefix around a nested `unitHead?`
is itself a `unitHead?` stop. -/
theorem unit_stop_nested {signals : List Name} {i : Name} {v : Nat} {Rb : List Statement}
    {t : Statement} {S : List Statement} (hv : v + 1 < 2^31) (hR : Rb.all replayable = Bool.true)
    (ht : (unitHead? signals t).isSome = Bool.true) :
    unitHead? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay (unit_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHead?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop
    cases hdrop
    simp [h2, ht, hv']
  · rename_i hdrop
    rw [h1] at hdrop
    cases hdrop
/-! ## Loops with an evaluated header (#2804 P5) -/

/-- #2804 P5. An integer literal, possibly negated: the constant step of the pin's sign-aware
`SerialForWithStep` path (`builder.py` L296–310). A non-literal step takes the pin's
`tir.ceildiv(stop - start, step)` ("undefined behavior") path, which agrees with `Exec.loopPlan`
only for positive steps `> 0` and is therefore restricted to `> 0` in `dynPlan`. -/
def literalStep : Value → Bool
  | .integer _ | .neg (.integer _) => Bool.true
  | _ => Bool.false

/-- #2804 P5 (option 1B). A side-effect-free constant-in-frame integer step expression (integer
literals, bound identifiers, unary negation, and pure integer arithmetic). Refuses memory reads
(`.index`) and calls (`.call`). Non-zero step (`step ≠ 0`) is enforced by `Exec.loopPlan`, and any
non-literal step evaluating to `≤ 0` is refused by `dynPlan` (`nonPositiveStepRefusal`) so both
pin paths agree with the model. -/
def constantStep : Value → Bool
  | .integer _ | .ident _ => Bool.true
  | .neg x => constantStep x
  | .binary .add x y | .binary .sub x y | .binary .mul x y
  | .binary .floorDiv x y | .binary .mod x y => constantStep x && constantStep y
  | _ => Bool.false

theorem literalStep_implies_constantStep {v : Value} (h : literalStep v = Bool.true) :
    constantStep v = Bool.true := by
  cases v with
  | integer _ => rfl
  | neg x =>
    cases x with
    | integer _ => rfl
    | _ => simp [literalStep] at h
  | _ => simp [literalStep] at h

/-- #2804 P5 gap 3. Thread-private single-element cells in `allocs` (`T.alloc_var` and 1-element
`T.alloc_local`). Every cell lives in `Space.local c t` (`Lifetime.thread`), so no other thread
or rank can mutate it during a loop. -/
def threadScalarCells (allocs : List Allocation) : List Name :=
  allocs.filterMap fun a => match a.form with
    | .var _ none | .local (.list [.integer 1]) _ => some a.name
    | _ => none

theorem threadScalarCells_thread_local {a : Allocation}
    (hf : (match a.form with | .var _ none | .local (.list [.integer 1]) _ => Bool.true | _ => Bool.false) = Bool.true) :
    a.form.lifetime = .thread ∧ ∀ c t, a.form.space c t = .local c t := by
  cases hform : a.form with
  | var _ init =>
    cases init with
    | none => exact ⟨rfl, fun _ _ => rfl⟩
    | some _ => simp [hform] at hf
  | «local» sh _ =>
    cases sh with
    | list xs =>
      cases xs with
      | cons x rest =>
        cases x with
        | integer n =>
          cases rest with
          | nil => exact ⟨rfl, fun _ _ => rfl⟩
          | cons _ _ => simp [hform] at hf
        | _ => simp [hform] at hf
      | nil => simp [hform] at hf
    | _ => simp [hform] at hf
  | _ => simp [hform] at hf

mutual
/-- #2804 P5 gap 3. Collect the buffer names read by a loop-header expression when every memory
read is a 0-indexed scalar-cell read `name[0]`. Any other `.index` (non-zero offset, dynamic
index, multi-dimensional index, or slice) returns `none` and keeps the loop refused. -/
def headerCellsV : Value → Option (List Name)
  | .index b [.atIndex (.integer 0)] => some [b]
  | .index _ _ => none
  | .call _ xs => headerCellsAs xs
  | .list xs | .tuple xs => headerCellsVs xs
  | .neg x | .not x => headerCellsV x
  | .binary _ x y => do return (← headerCellsV x) ++ (← headerCellsV y)
  | .conditional a b c => do return (← headerCellsV a) ++ (← headerCellsV b) ++ (← headerCellsV c)
  | _ => some []
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def headerCellsVs : List Value → Option (List Name)
  | [] => some []
  | x :: xs => do return (← headerCellsV x) ++ (← headerCellsVs xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def headerCellsAs : List Argument → Option (List Name)
  | [] => some []
  | .pos x :: xs | .keyword _ x :: xs => do return (← headerCellsV x) ++ (← headerCellsAs xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

mutual
/-- Does a destination operand name any buffer in `cells` (directly, indexed, or via
`T.address_of` / container)? Index subscripts of another buffer are read-only and excluded. -/
def dstTouchesCell (cells : List Name) : Value → Bool
  | .ident n => cells.contains n
  | .index b _ => cells.contains b
  | .call `T.address_of [.pos v] => dstTouchesCell cells v
  | .list xs | .tuple xs => dstTouchesCells cells xs
  | _ => Bool.false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def dstTouchesCells (cells : List Name) : List Value → Bool
  | [] => Bool.false
  | x :: xs => dstTouchesCell cells x || dstTouchesCells cells xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

private def argVal : Argument → Value
  | .pos v | .keyword _ v => v

private def keywordTouchesCell (cells : List Name) (args : List Argument) : Bool :=
  args.any fun
    | .keyword _ v => dstTouchesCell cells v
    | .pos _ => Bool.false

/-- Conservative check for whether a call `c args` (either as `.invoke` or inside an expression)
may write to any cell in `cells`. Only `T.st`/`T.clear`/`T.fill`/`T.atom_add`/`T.atomic_add`
(positional destination in argument 0) and `T.ld`/`T.copy`/`T.put_warp` (positional destination in
argument 1) narrow the positional destination; both narrowed arms also check every keyword argument
(since `Statement.tileOpAt` binds keyword operands by name, e.g. `T.copy(dst=n[0], src=x[0])` or
`T.fill(value=0, buffer=n[0])`). Every other call — including `T.get_warp` — checks every argument. -/
private def invokeWritesCell (cells : List Name) (c : Name) (args : List Argument) : Bool :=
  match c with
  | `T.st | `T.clear | `T.fill | `T.atom_add | `T.atomic_add =>
    (match args with
      | a :: _ => dstTouchesCell cells (argVal a)
      | [] => Bool.false) || keywordTouchesCell cells args
  | `T.ld | `T.copy | `T.put_warp =>
    (match args with
      | _ :: dst :: _ => dstTouchesCell cells (argVal dst)
      | _ => args.any fun a => dstTouchesCell cells (argVal a)) || keywordTouchesCell cells args
  | _ => args.any fun a => dstTouchesCell cells (argVal a)

mutual
/-- #2804 P5 gap 3. Conservative check for whether evaluating a `Value` contains a call that may
write any cell in `cells` (e.g. `old = T.atomic_add(cell[0], 1)` or `old = T.atom_add(cell[0], 1)`). -/
def valueWritesCell (cells : List Name) : Value → Bool
  | .call c args => invokeWritesCell cells c args || argsWriteCell cells args
  | .index _ cs => indicesWriteCell cells cs
  | .list xs | .tuple xs => valuesWriteCell cells xs
  | .neg x | .not x => valueWritesCell cells x
  | .binary _ x y => valueWritesCell cells x || valueWritesCell cells y
  | .conditional a b c =>
    valueWritesCell cells a || valueWritesCell cells b || valueWritesCell cells c
  | _ => Bool.false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def valuesWriteCell (cells : List Name) : List Value → Bool
  | [] => Bool.false
  | x :: xs => valueWritesCell cells x || valuesWriteCell cells xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def argsWriteCell (cells : List Name) : List Argument → Bool
  | [] => Bool.false
  | .pos x :: xs | .keyword _ x :: xs => valueWritesCell cells x || argsWriteCell cells xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def indicesWriteCell (cells : List Name) : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: is => valueWritesCell cells v || indicesWriteCell cells is
  | .slice a b :: is =>
    (match a with | none => Bool.false | some v => valueWritesCell cells v) ||
    (match b with | none => Bool.false | some v => valueWritesCell cells v) ||
    indicesWriteCell cells is
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

mutual
/-- #2804 P5 gap 3. Conservative check for whether any statement inside a loop body (at any
nesting depth, including calls in RHS expressions, conditions, and subscripts) may write to or
rebind any cell in `cells`. -/
def writesCellS (cells : List Name) : Statement → Bool
  | .assign (.variable n) v => cells.contains n || valueWritesCell cells v
  | .assign (.index n cs) v =>
    cells.contains n || indicesWriteCell cells cs || valueWritesCell cells v
  | .assign (.unpack ns) v => ns.any cells.contains || valueWritesCell cells v
  | .update (.variable n) _ v => cells.contains n || valueWritesCell cells v
  | .update (.index n cs) _ v =>
    cells.contains n || indicesWriteCell cells cs || valueWritesCell cells v
  | .update (.unpack ns) _ v => ns.any cells.contains || valueWritesCell cells v
  | .annotate n s d => cells.contains n || valueWritesCell cells s || valueWritesCell cells d
  | .invoke c args => invokeWritesCell cells c args || argsWriteCell cells args
  | .ret v => valueWritesCell cells v
  | .branch c yes no => valueWritesCell cells c || writesCellL cells yes || writesCellL cells no
  | .loop _ _ args body => argsWriteCell cells args || writesCellL cells body
  | .kernel grid _ body => argsWriteCell cells grid || writesCellL cells body
  | .role n body => valueWritesCell cells n || writesCellL cells body
  | .whileLoop c body => valueWritesCell cells c || writesCellL cells body
  | .assertStatic c _ => valueWritesCell cells c
  | .breakLoop | .continueLoop => Bool.false

def writesCellL (cells : List Name) : List Statement → Bool
  | [] => Bool.false
  | s :: ss => writesCellS cells s || writesCellL cells ss
end

/-- #2804 P5 gap 3. A loop header is admitted when every memory read in it is a 0-indexed read
`name[0]` of a thread-private scalar cell in `cells` that no statement in `body` writes. With
`cells = []` this is equivalent to `!valuesReadMemory (loopValues l)`. -/
def headerAdmitted (cells : List Name) (l : LoopForm) (body : List Statement) : Bool :=
  match headerCellsVs (loopValues l) with
  | none => Bool.false
  | some readCells =>
    readCells.all cells.contains && !writesCellL readCells body

/-- #2804 P5, P5b, P5(1B), P5 gap 3. A serial loop whose body hides a stop and whose header is
evaluated in the frame the walk reaches it in (K23 `DD:67`, K27 `DC:52`, K25 `DD:467/481`,
K26 `DD:709/722`, and K28 `DC:183/310/321/330` — shape only for K28, as the quoted K28 is refused
earlier by `Scale.scopedBody`): its loop form, binder and body. The step is a side-effect-free
constant-in-frame expression (`constantStep`), with `step ≠ 0` and positive non-literal steps
checked by `dynPlan`. Any memory read in the header must be a 0-indexed read `name[0]` of a
thread-private scalar cell in `cells` that no loop iteration writes (`headerAdmitted`), so the
pin's C loop, which re-tests `i < min + extent` before every iteration, sees the entry-frame value.
The walk enters each iteration's scope (`scopeW`). -/
def dynamicCells? (cells signals : List Name) :
    Statement → Option (LoopForm × Name × List Statement)
  | s@(.loop _ _ _ body) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Macro.anyNestedList (stop signals) body && headerAdmitted cells l body &&
            constantStep r.step
        then some (l, r.binder, body) else none
      | _, _ => none
    | .error _ => none
  | _ => none

/-- #2804 P5, P5b. `dynamicCells?` with no admitted scalar cells: headers reading any buffer are
refused. -/
def dynamic? (signals : List Name) : Statement → Option (LoopForm × Name × List Statement) :=
  dynamicCells? [] signals
/-- #2804 P5. The refusal of an iteration value outside the unit iterations' range. -/
def valueRefusal : String := "loop iteration value outside 0 ≤ v < 2^31 - 1"

/-- The values of a plan of binder `i`, when each lies in the range of `unitHead?`. -/
def natValues (i : Name) : List (List (Name × Expr.Scalar)) → Option (List Nat)
  | [] => some []
  | b :: bs => match b with
    | [(j, .integer z)] =>
      if j == i && 0 ≤ z && z + 1 < 2^31 then (z.toNat :: ·) <$> natValues i bs else none
    | _ => none

theorem natValues_spec (i : Name) : ∀ (plan : List (List (Name × Expr.Scalar))) (vs : List Nat),
    natValues i plan = some vs →
      plan = vs.map (fun (v : Nat) => [(i, Expr.Scalar.integer (v : Int))]) ∧ ∀ v ∈ vs, v + 1 < 2^31
  | [], vs, h => by cases h; exact ⟨rfl, by simp⟩
  | b :: bs, vs, h => by
    unfold natValues at h
    split at h
    · rename_i j z
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨rfl, h0⟩, h1⟩ := hc
        cases hn : natValues j bs with
        | none => rw [hn] at h; cases h
        | some ws =>
          rw [hn] at h
          cases h
          obtain ⟨rfl, hw⟩ := natValues_spec j bs ws hn
          refine ⟨by simp [Int.toNat_of_nonneg h0], fun v hv => ?_⟩
          simp only [List.mem_cons] at hv
          rcases hv with rfl | hv
          · omega
          · exact hw v hv
      · cases h
    · cases h

/-- The iterations the walk continues with: one unit iteration of `B` per value. -/
def units (i : Name) (B : List Statement) (vs : List Nat) : List Statement := vs.map fun v => unit i v B

/-- #2804 P5(1B). Refusal when a non-literal loop step evaluates to `≤ 0`: the pin's non-constant
step path computes `tir.ceildiv(stop - start, step)` (`floordiv(a + b - 1, b)`), which disagrees
with `Exec.loopPlan` on negative steps. -/
def nonPositiveStepRefusal : String := "non-literal loop step must be positive"

/-- Check that every non-literal range step evaluates to a positive integer `> 0`. -/
private def checkNonLiteralSteps (f : Expr.Frame) : List LoopRange → Except String Unit
  | [] => .ok ()
  | r :: rs => do
    if !literalStep r.step then
      match ← Expr.eval f r.step with
      | .integer z => unless 0 < z do throw nonPositiveStepRefusal
      | _ => throw "expected a signed int32 loop bound"
    checkNonLiteralSteps f rs

private theorem checkNonLiteralSteps_congr (f : Expr.Frame) (σ : DistState) :
    ∀ (rs : List LoopRange),
      (∀ r ∈ rs, DistState.AgreesOn (Expr.evalReads f r.step) f.memory σ) →
      checkNonLiteralSteps { f with memory := σ } rs = checkNonLiteralSteps f rs
  | [], _ => rfl
  | r :: rs, h => by
    unfold checkNonLiteralSteps
    have hr := (Expr.eval_congr f σ r.step (h r (by simp))).1
    have hrs := checkNonLiteralSteps_congr f σ rs (fun r' hr' => h r' (by simp [hr']))
    by_cases hl : literalStep r.step = Bool.true
    · simp [hl, hrs]
    · simp only [Bool.not_eq_true] at hl
      simp [hl, hr, hrs]

/-- #2804 P5, P5(1B). The header evaluated once, at loop entry, as `runLoop` does: the plan,
the positive-step check for non-literal steps, the binder check, and the values in range. -/
noncomputable def dynPlan (l : LoopForm) (i : Name) (f : Expr.Frame) : Except String (List Nat) := do
  let plan ← loopPlan f l
  checkNonLiteralSteps f l.ranges
  if f.fixed.contains i then throw "duplicate or shadowed loop binder"
  let some vs := natValues i plan | throw valueRefusal
  return vs

theorem dynPlan_congr (l : LoopForm) (i : Name) (f : Expr.Frame) (σ : DistState)
    (h : DistState.AgreesOn (planReads f l) f.memory σ) :
    planReads { f with memory := σ } l = planReads f l ∧
      dynPlan l i { f with memory := σ } = dynPlan l i f := by
  have hsteps : checkNonLiteralSteps { f with memory := σ } l.ranges =
      checkNonLiteralSteps f l.ranges :=
    checkNonLiteralSteps_congr f σ l.ranges fun r hr p hp =>
      h p ⟨r.step, by simp [loopValues]; exact .inr ⟨r, hr, by simp⟩, hp⟩
  refine ⟨(loopPlan_congr f σ l h).1, ?_⟩
  simp only [dynPlan, (loopPlan_congr f σ l h).2, hsteps]

theorem dynamicCells_shape {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamicCells? cells signals s = some (l, i, B)) :
    ∃ bs it args, s = .loop bs it args B ∧ s.loopForm = .ok l := by
  unfold dynamicCells? at h
  split at h
  · rename_i bs it args B'
    split at h
    · rename_i l' hl
      split at h
      · split at h
        · cases h
          exact ⟨bs, it, args, rfl, hl⟩
        · cases h
      · cases h
    · cases h
  · cases h

theorem dynamic_shape {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : dynamic? signals s = some (l, i, B)) :
    ∃ bs it args, s = .loop bs it args B ∧ s.loopForm = .ok l :=
  dynamicCells_shape h

/-- What a successful `dynPlan` gives: the plan, a free binder and values in range. -/
theorem dynPlan_ok {l : LoopForm} {i : Name} {f : Expr.Frame} {vs : List Nat}
    (hp : dynPlan l i f = .ok vs) :
    loopPlan f l = .ok (vs.map fun (v : Nat) => [(i, Expr.Scalar.integer (v : Int))]) ∧
      f.fixed.contains i = Bool.false ∧ ∀ v ∈ vs, v + 1 < 2^31 := by
  unfold dynPlan at hp
  cases hpl : loopPlan f l with
  | error => rw [hpl] at hp; cases hp
  | ok plan =>
    rw [hpl] at hp
    simp only [bind, Except.bind] at hp
    cases hck : checkNonLiteralSteps f l.ranges with
    | error => rw [hck] at hp; cases hp
    | ok _ =>
      rw [hck] at hp
      cases hi : f.fixed.contains i
      · simp only [hi, Bool.false_eq_true, if_false] at hp
        cases hn : natValues i plan with
        | none => rw [hn] at hp; cases hp
        | some ws =>
          rw [hn] at hp
          have hw : ws = vs := by cases hp; rfl
          subst hw
          obtain ⟨rfl, hw⟩ := natValues_spec i plan ws hn
          exact ⟨rfl, rfl, hw⟩
      · simp only [hi, if_true] at hp
        cases hp

/-- The loop runs as its unit iterations in a frame where `dynPlan` succeeds. -/
theorem dynamicCells_run (ctx : Worker) {lib : Ops.Library} {cells signals : List Name}
    {s : Statement} {l : LoopForm} {i : Name} {B : List Statement}
    (h : dynamicCells? cells signals s = some (l, i, B))
    {f : Expr.Frame} {vs : List Nat} (hp : dynPlan l i f = .ok vs) :
    (stmtFx ctx s lib).run f = (stmtsFx ctx (units i B vs) lib).run f := by
  obtain ⟨bs, it, args, rfl, hl⟩ := dynamicCells_shape h
  obtain ⟨hpl, hi, hw⟩ := dynPlan_ok hp
  show (match (Statement.loop bs it args B).loopForm with
    | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
        Fx.iter (fun b => Fx.scope b (stmtsFx ctx B lib)) plan
    | .error e => Fx.fail e).run f = _
  rw [hl]
  simp only [Fx.cond, hpl, bind, Except.bind]
  exact (units_run ctx i B vs hw f hi).symm

/-- The loop runs as its unit iterations in a frame where `dynPlan` succeeds. -/
theorem dynamic_run (ctx : Worker) {lib : Ops.Library} {signals : List Name} {s : Statement}
    {l : LoopForm} {i : Name} {B : List Statement} (h : dynamic? signals s = some (l, i, B))
    {f : Expr.Frame} {vs : List Nat} (hp : dynPlan l i f = .ok vs) :
    (stmtFx ctx s lib).run f = (stmtsFx ctx (units i B vs) lib).run f :=
  dynamicCells_run ctx h hp

-- Equality of lexical states for `exitChecked`, `exitAt` and `scopeStop`; floating values and
-- `Floats` compare classically, the integer, boolean and region values by evaluation.
noncomputable section
deriving instance DecidableEq for Expr.Axis
deriving instance DecidableEq for Expr.Region
open Classical in
instance : DecidableEq Expr.Floats := fun _ _ => Classical.propDecidable _
open Classical in
deriving instance DecidableEq for Expr.Scalar
end

/-! ## Scoped iterations (#2804 P5b) -/

open private assign_variable assign_variable_shape allocate_congr allocate_shape within_trans
  sameLocal_symm from VeriTile.TileLang.Exec.Footprint

private theorem step_var (n : Name) (x : Value) (hx : ∀ F : Expr.Frame, Expr.evalReads F x = ∅)
    (F : Expr.Frame) (σ : DistState) :
    Expr.step { F with memory := σ } (.assign (.variable n) x) =
        (fun g => { g with memory := σ }) <$> Expr.step F (.assign (.variable n) x) ∧
      ∀ F', Expr.step F (.assign (.variable n) x) = .ok F' → F'.memory = F.memory := by
  have he : Expr.eval { F with memory := σ } x = Expr.eval F x :=
    (Expr.eval_congr F σ x (by rw [hx]; intro p hp; exact hp.elim)).1
  simp only [Expr.step, he]
  cases Expr.eval F x with
  | error e => exact ⟨rfl, fun _ h => by cases h⟩
  | ok v => exact ⟨assign_variable F σ n v, fun F' h => (assign_variable_shape F n v F' h).1⟩

private theorem replayValue_reads : ∀ (v : Value), replayValue v = Bool.true →
    ∀ F : Expr.Frame, Expr.evalReads F v = ∅
  | .integer _, _, _ => rfl
  | .boolean _, _, _ => rfl
  | .ident _, _, _ => rfl
  | .neg x, hv, F => replayValue_reads x hv F
  | .binary op x y, hv, F => by
    cases op
    case add =>
      simp only [replayValue, Bool.and_eq_true] at hv
      simp [Expr.evalReads, replayValue_reads x hv.1 F, replayValue_reads y hv.2 F]
    case sub =>
      simp only [replayValue, Bool.and_eq_true] at hv
      simp [Expr.evalReads, replayValue_reads x hv.1 F, replayValue_reads y hv.2 F]
    case mul =>
      simp only [replayValue, Bool.and_eq_true] at hv
      simp [Expr.evalReads, replayValue_reads x hv.1 F, replayValue_reads y hv.2 F]
    all_goals simp [replayValue] at hv
  | .decimal _, hv, _ | .string _, hv, _ | .tuple _, hv, _ | .list _, hv, _
  | .index _ _, hv, _ | .not _, hv, _ | .conditional _ _ _, hv, _
  | .call _ _, hv, _ | .layout _ _ _, hv, _ | .layoutMap _ _, hv, _ => by
    simp [replayValue] at hv

private theorem replayable_run (ctx : Worker) (lib : Ops.Library) {s : Statement}
    (hs : replayable s = Bool.true) (F : Expr.Frame) (σ : DistState) :
    (stmtFx ctx s lib).run { F with memory := σ } =
        (fun g => { g with memory := σ }) <$> (stmtFx ctx s lib).run F ∧
      ∀ F', (stmtFx ctx s lib).run F = .ok F' → F'.memory = F.memory := by
  unfold replayable at hs
  split at hs
  · rename_i n
    show (match ctx.allocs.find? (fun a : Allocation => a.name == n) with
      | some a => allocFx ctx a
      | none => stepFx (.assign (.variable n) (.call `T.alloc_var []))).run _ =
        (fun g => { g with memory := σ }) <$> (match ctx.allocs.find? (fun a : Allocation => a.name == n) with
      | some a => allocFx ctx a
      | none => stepFx (.assign (.variable n) (.call `T.alloc_var []))).run F ∧
      ∀ F', (match ctx.allocs.find? (fun a : Allocation => a.name == n) with
        | some a => allocFx ctx a
        | none => stepFx (.assign (.variable n) (.call `T.alloc_var []))).run F = .ok F' →
        F'.memory = F.memory
    split
    · exact ⟨allocate_congr ctx F σ _, fun F' h => (allocate_shape ctx F F' _ h).1⟩
    · exact step_var _ _ (fun _ => rfl) F σ
  · rename_i n v hne
    have hv : stmtFx ctx (.assign (.variable n) v) lib = stepFx (.assign (.variable n) v) := by
      cases v with
      | call callee args => simp [replayValue] at hs
      | _ => rfl
    rw [hv]
    exact step_var n v (replayValue_reads v hs) F σ
  · cases hs

/-- #2804 P5b. Replayable statements read no memory: a run in another state is the same run
with that state, and it keeps the memory. -/
theorem replay_run (ctx : Worker) (lib : Ops.Library) : ∀ (Rb : List Statement),
    Rb.all replayable = Bool.true → ∀ (F : Expr.Frame) (σ : DistState),
      (stmtsFx ctx Rb lib).run { F with memory := σ } =
          (fun g => { g with memory := σ }) <$> (stmtsFx ctx Rb lib).run F ∧
        ∀ F', (stmtsFx ctx Rb lib).run F = .ok F' → F'.memory = F.memory
  | [], _, F, σ => ⟨rfl, fun F' h => by cases h; rfl⟩
  | s :: ss, h, F, σ => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := replayable_run ctx lib h.1 F σ
    show (stmtFx ctx s lib).run { F with memory := σ } >>= (stmtsFx ctx ss lib).run =
        (fun g => { g with memory := σ }) <$>
          ((stmtFx ctx s lib).run F >>= (stmtsFx ctx ss lib).run) ∧
      ∀ F', (stmtFx ctx s lib).run F >>= (stmtsFx ctx ss lib).run = .ok F' → F'.memory = F.memory
    rw [h1]
    cases hs : (stmtFx ctx s lib).run F with
    | error e => exact ⟨rfl, fun _ h => by cases h⟩
    | ok G =>
      obtain ⟨h3, h4⟩ := replay_run ctx lib ss h.2 G σ
      exact ⟨h3, fun F' hF => (h4 F' hF).trans (h2 G hs)⟩

/-- Replayable statements do not use the library. -/
theorem replay_lib (ctx : Worker) (lib : Ops.Library) : ∀ (Rb : List Statement),
    Rb.all replayable = Bool.true → ∀ F, (stmtsFx ctx Rb lib).run F = (stmtsFx ctx Rb).run F
  | [], _, _ => rfl
  | s :: ss, h, F => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    have hs : (stmtFx ctx s lib).run F = (stmtFx ctx s).run F := by
      have h1 := h.1
      unfold replayable at h1
      split at h1
      · rfl
      · rename_i n v _
        cases v
        case call => simp [replayValue] at h1
        all_goals rfl
      · cases h1
    show (stmtFx ctx s lib).run F >>= (stmtsFx ctx ss lib).run =
      (stmtFx ctx s).run F >>= (stmtsFx ctx ss).run
    rw [hs]
    cases (stmtFx ctx s).run F with
    | error => rfl
    | ok G => exact replay_lib ctx lib ss h.2 G

/-- #2804 P5b. The refusal of an iteration binding the cursor cannot rebuild after a site. -/
def replayRefusal : String := "loop iteration binding not rebuilt after a communication site"

private def int32Lit (z : Int) : Value :=
  if 0 ≤ z then .integer z.toNat else .neg (.integer z.natAbs)

/-- Build a memory-free `.int64` expression evaluating to `z` from an enclosing `.int64` variable
`w` (using `w - w = 0` in `int64` and base `2^30` limbs so no intermediate overflows `int32` or
`int64`, including `INT64_MIN`). -/
private def int64Lit (w : Name) (z : Int) : Value :=
  let zero64 : Value := .binary .sub (.ident w) (.ident w)
  if -(2^31 - 1 : Int) ≤ z && z < (2^31 : Int) then
    .binary .add zero64 (int32Lit z)
  else
    let base : Int := 2^30
    let q1 := z.tdiv base
    let r0 := z - q1 * base
    let q2 := q1.tdiv base
    let r1 := q1 - q2 * base
    let hi := .binary .add
      (.binary .mul (.binary .add zero64 (int32Lit q2)) (.integer (2^30))) (int32Lit r1)
    .binary .add (.binary .mul hi (.integer (2^30))) (int32Lit r0)

/-- The replayable statements that bind `X`, innermost last: an integer or boolean literal, the
declaration of a scalar cell, or (#2804 P5 1A) an `.int64` binding rebuilt from an enclosing
`.int64` variable in `base` (other than loop binder `skip`). -/
def replayWith? (base : List (Name × Expr.Scalar)) (skip : Name)
    (X : List (Name × Expr.Scalar)) : Option (List Statement) :=
  let w64? := base.findSome? fun
    | (k, .int64 _) => if k == skip then none else some k
    | _ => none
  X.reverse.mapM fun
    | (n, .integer z) => some (.assign (.variable n) (int32Lit z))
    | (n, .int64 z) => w64?.map fun w => .assign (.variable n) (int64Lit w z)
    | (n, .boolean b) => some (.assign (.variable n) (.boolean b))
    | (n, .region _) => some (.assign (.variable n) (.call `T.alloc_var []))
    | _ => none

/-- The replayable statements that bind `X`, innermost last (without enclosing `.int64` witnesses). -/
def replay? (X : List (Name × Expr.Scalar)) : Option (List Statement) :=
  replayWith? [] .anonymous X

/-- #2804 P5b, P5(1A). A stop inside iteration `v`, at the site (or nested unit iteration) `r`
heads, in the scope frame `g`. The walk leaves the scope at once (frame `h`, only memory escapes)
and continues later with the unit iteration `unit i v (Rb ++ r)`, where `Rb` rebinds the names the
iteration bound before the stop. The stop is admitted only if running `Rb` in the new scope gives
`g`'s lexical state, so the rest of the iteration runs in the frame it would have run in. -/
noncomputable def scopeStop (ctx : Worker) (i : Name) (v : Nat) (h g : Expr.Frame)
    (r : List Statement) : Except String (List Statement) :=
  match replayWith? h.names i (g.names.take (g.names.length - (h.names.length + 1))) with
  | some Rb =>
    if Rb.all replayable then
      match (stmtsFx ctx Rb).run (enter h i v) with
      | .ok g' =>
        if g'.names = g.names ∧ g'.fixed = g.fixed ∧ g'.floats = g.floats then .ok (Rb ++ r)
        else .error replayRefusal
      | .error _ => .error replayRefusal
    else .error replayRefusal
  | none => .error replayRefusal

theorem scopeStop_spec {ctx : Worker} {i : Name} {v : Nat} {h g : Expr.Frame}
    {r B : List Statement} (hs : scopeStop ctx i v h g r = .ok B) :
    ∃ Rb g', B = Rb ++ r ∧ Rb.all replayable = Bool.true ∧
      (stmtsFx ctx Rb).run (enter h i v) = .ok g' ∧
      g'.names = g.names ∧ g'.fixed = g.fixed ∧ g'.floats = g.floats := by
  unfold scopeStop at hs
  split at hs
  · rename_i Rb _
    split at hs
    · rename_i hR
      split at hs
      · rename_i g' hg'
        split at hs
        · rename_i hc
          cases hs
          exact ⟨Rb, g', rfl, hR, hg', hc⟩
        · cases hs
      · cases hs
    · cases hs
  · cases hs

theorem scopeStop_memory (ctx : Worker) (i : Name) (v : Nat) (h g : Expr.Frame) (σ : DistState)
    (r : List Statement) :
    scopeStop ctx i v { h with memory := σ } g r = scopeStop ctx i v h g r := by
  unfold scopeStop
  dsimp only
  split
  · rename_i Rb _
    by_cases hR : Rb.all replayable = Bool.true
    · rw [if_pos hR, if_pos hR,
        show enter { h with memory := σ } i v = { enter h i v with memory := σ } from rfl,
        (replay_run ctx _ Rb hR (enter h i v) σ).1]
      cases (stmtsFx ctx Rb).run (enter h i v) <;> rfl
    · rw [if_neg hR, if_neg hR]
  · rfl

private theorem frame_eq {a b : Expr.Frame} (h1 : a.memory = b.memory) (h2 : a.names = b.names)
    (h3 : a.fixed = b.fixed) (h4 : a.floats = b.floats) : a = b := by
  cases a; cases b; simp_all

/-- #2804 P5b. Iteration `v` of binder `i` in its own scope, as `Exec.iteration` runs it: `W`
walks the body from `enter f i v`; the walk then leaves the scope, keeping only memory (the
per-iteration name drop), and continues with `κ`, which sees the scope's frame and the body's
unexecuted statements. -/
def scopeW (i : Name) (v : Nat) (W : Walk) (κ : Expr.Frame → List Statement → Walk) : Walk where
  run f := W.run (enter f i v) >>= fun gr => (κ gr.1 gr.2).run { f with memory := gr.1.memory }
  reads f := W.reads (enter f i v) ∪ (match W.run (enter f i v) with
    | .ok gr => (κ gr.1 gr.2).reads { f with memory := gr.1.memory }
    | .error _ => ∅)
  writes f := W.writes (enter f i v) ∪ (match W.run (enter f i v) with
    | .ok gr => (κ gr.1 gr.2).writes { f with memory := gr.1.memory }
    | .error _ => ∅)

private theorem walk_no_run {c : Worker} {W : Walk} (hW : W.Sound c) {f : Expr.Frame}
    {σ : DistState} (hag : DistState.AgreesOn (W.reads f) f.memory σ)
    (hsl : DistState.SameLocal c.agent f.memory σ) (h : ∀ x, W.run f ≠ .ok x) :
    ∀ x, W.run { f with memory := σ } ≠ .ok x := by
  intro x hx
  have hr := (hW.fx.determine f σ hag hsl).1
  obtain ⟨-, -, hrun⟩ := hW.fx.determine { f with memory := σ } f.memory
    (fun p hp => by rw [hr] at hp; exact (hag p hp).symm) (sameLocal_symm hsl)
  obtain ⟨τ, hτ, -⟩ := hrun x.1 (by show Prod.fst <$> _ = _; rw [hx]; rfl)
  obtain ⟨y, hy, -⟩ := Walk.map_ok hτ
  exact h y hy

/-- The body's run in another state that agrees on the scope walk's reads. -/
private theorem scopeW_body {c : Worker} {i : Name} {v : Nat} {W : Walk}
    {κ : Expr.Frame → List Statement → Walk} (hW : W.Sound c) {f : Expr.Frame} {σ : DistState}
    (hag : DistState.AgreesOn ((scopeW i v W κ).reads f) f.memory σ)
    (hsl : DistState.SameLocal c.agent f.memory σ) {g : Expr.Frame} {r : List Statement}
    (hgr : W.run (enter f i v) = .ok (g, r)) :
    ∃ τ, W.run (enter { f with memory := σ } i v) = .ok ({ g with memory := τ }, r) ∧
      DistState.AgreesOn (W.writes (enter f i v)) g.memory τ ∧
      DistState.SameLocal c.agent g.memory τ ∧
      W.reads (enter { f with memory := σ } i v) = W.reads (enter f i v) ∧
      W.writes (enter { f with memory := σ } i v) = W.writes (enter f i v) ∧
      DistState.AgreesOn ((κ g r).reads { f with memory := g.memory }) g.memory τ := by
  have hag₁ : DistState.AgreesOn (W.reads (enter f i v)) (enter f i v).memory σ :=
    fun p hp => hag p (Or.inl hp)
  obtain ⟨hr₁, hw₁, hrun⟩ := hW.fx.determine (enter f i v) σ hag₁ hsl
  have hr₁ : W.reads (enter { f with memory := σ } i v) = W.reads (enter f i v) := hr₁
  have hw₁ : W.writes (enter { f with memory := σ } i v) = W.writes (enter f i v) := hw₁
  obtain ⟨τ, hτ, hwτ, hslτ⟩ := hrun g (by show Prod.fst <$> _ = _; rw [hgr]; rfl)
  obtain ⟨g', hg'⟩ := hW.rest (enter f i v) σ hag₁ hsl g r hgr
  have hg'' : W.run (enter { f with memory := σ } i v) = .ok (g', r) := hg'
  have hτ' : Prod.fst <$> W.run (enter { f with memory := σ } i v) = .ok { g with memory := τ } := hτ
  rw [hg''] at hτ'
  have hgg : g' = { g with memory := τ } := Except.ok.inj hτ'
  refine ⟨τ, by rw [hg'', hgg], hwτ, hslτ, hr₁, hw₁, fun p hp => ?_⟩
  by_cases hpw : p ∈ W.writes (enter f i v)
  · exact hwτ p hpw
  · have e1 := hW.fx.frame (enter f i v) g (by show Prod.fst <$> _ = _; rw [hgr]; rfl) p hpw
    have e2 := hW.fx.frame (enter { f with memory := σ } i v) { g with memory := τ }
      (by show Prod.fst <$> _ = _; rw [hg'', hgg]; rfl) p (by show p ∉ W.writes _; rw [hw₁]; exact hpw)
    simp only [enter] at e1 e2
    rw [e1, e2]
    exact hag p (Or.inr (by simp only [hgr]; exact hp))

theorem scopeW_sound {c : Worker} {i : Name} {v : Nat} {W : Walk}
    {κ : Expr.Frame → List Statement → Walk} (hW : W.Sound c) (hκ : ∀ g r, (κ g r).Sound c)
    (hm : ∀ g τ r, κ { g with memory := τ } r = κ g r) : (scopeW i v W κ).Sound c where
  fx := {
    keeps := fun f f' hs hr => by
      obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
      obtain ⟨gr, -, hk⟩ := Expr.bind_ok hfr
      exact (hκ gr.1 gr.2).fx.keeps { f with memory := gr.1.memory } fr.1 hs
        (by show Prod.fst <$> _ = _; rw [hk]; rfl)
    frame := fun f f' hr p hp => by
      obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
      obtain ⟨gr, hgr, hk⟩ := Expr.bind_ok hfr
      have hp' : p ∉ W.writes (enter f i v) ∧
          p ∉ (κ gr.1 gr.2).writes { f with memory := gr.1.memory } := by
        simpa only [Walk.fx, scopeW, hgr, Set.mem_union, not_or] using hp
      rw [(hκ gr.1 gr.2).fx.frame _ fr.1 (by show Prod.fst <$> _ = _; rw [hk]; rfl) p hp'.2]
      exact hW.fx.frame (enter f i v) gr.1 (by show Prod.fst <$> _ = _; rw [hgr]; rfl) p hp'.1
    within := fun f f' hs hr => by
      obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
      obtain ⟨gr, hgr, hk⟩ := Expr.bind_ok hfr
      have hse : Expr.Scoped c.agent (enter f i v).names := by
        intro n r hm'
        simp only [enter, List.mem_cons, Prod.mk.injEq] at hm'
        rcases hm' with ⟨-, h⟩ | h
        · cases h
        · exact hs n r h
      exact within_trans (hW.fx.within (enter f i v) gr.1 hse
        (by show Prod.fst <$> _ = _; rw [hgr]; rfl))
        ((hκ gr.1 gr.2).fx.within { f with memory := gr.1.memory } fr.1 hs
          (by show Prod.fst <$> _ = _; rw [hk]; rfl))
    determine := fun f σ hag hsl => by
      cases hgr : W.run (enter f i v) with
      | error e =>
        have hσ := walk_no_run hW (f := enter f i v) (fun p hp => hag p (Or.inl hp)) hsl
          (fun x h => by rw [hgr] at h; cases h)
        have hr₁ := (hW.fx.determine (enter f i v) σ (fun p hp => hag p (Or.inl hp)) hsl).1
        have hw₁ := (hW.fx.determine (enter f i v) σ (fun p hp => hag p (Or.inl hp)) hsl).2.1
        cases hgσ : W.run (enter { f with memory := σ } i v) with
        | ok x => exact absurd hgσ (hσ x)
        | error e' =>
          refine ⟨?_, ?_, fun f' hr => ?_⟩
          · show W.reads (enter { f with memory := σ } i v) ∪ _ = W.reads (enter f i v) ∪ _
            rw [hgσ, hgr]
            exact congrArg (· ∪ ∅) hr₁
          · show W.writes (enter { f with memory := σ } i v) ∪ _ = W.writes (enter f i v) ∪ _
            rw [hgσ, hgr]
            exact congrArg (· ∪ ∅) hw₁
          · obtain ⟨fr, hfr, -⟩ := Walk.map_ok hr
            obtain ⟨gr, hg, -⟩ := Expr.bind_ok hfr
            rw [hgr] at hg
            cases hg
      | ok gr =>
        obtain ⟨g, r⟩ := gr
        obtain ⟨τ, hrunσ, hwτ, hslτ, hr₁, hw₁, hag₂⟩ := scopeW_body hW hag hsl hgr
        obtain ⟨hr₂, hw₂, hrun₂⟩ := (hκ g r).fx.determine { f with memory := g.memory } τ hag₂ hslτ
        have hr₂' : (κ g r).reads { { f with memory := σ } with memory := τ } =
            (κ g r).reads { f with memory := g.memory } := hr₂
        have hw₂' : (κ g r).writes { { f with memory := σ } with memory := τ } =
            (κ g r).writes { f with memory := g.memory } := hw₂
        refine ⟨?_, ?_, fun f' hr => ?_⟩
        · show W.reads (enter { f with memory := σ } i v) ∪ _ = W.reads (enter f i v) ∪ _
          rw [hrunσ, hgr]
          simp only [hm]
          rw [hr₁, hr₂']
        · show W.writes (enter { f with memory := σ } i v) ∪ _ = W.writes (enter f i v) ∪ _
          rw [hrunσ, hgr]
          simp only [hm]
          rw [hw₁, hw₂']
        · obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
          obtain ⟨gr', hg, hk⟩ := Expr.bind_ok hfr
          rw [hgr] at hg
          cases hg
          obtain ⟨τ', hτ', hwτ', hslτ'⟩ := hrun₂ fr.1 (by show Prod.fst <$> _ = _; rw [hk]; rfl)
          refine ⟨τ', ?_, fun p hp => ?_, hslτ'⟩
          · show Prod.fst <$> (W.run (enter { f with memory := σ } i v) >>= _) = _
            rw [hrunσ]
            show Prod.fst <$> (κ { g with memory := τ } r).run { { f with memory := σ } with memory := τ } = _
            rw [hm]
            exact hτ'
          · simp only [Walk.fx, scopeW, hgr, Set.mem_union] at hp
            by_cases hpk : p ∈ (κ g r).writes { f with memory := g.memory }
            · exact hwτ' p hpk
            · rcases hp with hp | hp
              · have e1 := (hκ g r).fx.frame _ fr.1
                  (by show Prod.fst <$> _ = _; rw [hk]; rfl) p hpk
                have e2 := (hκ g r).fx.frame { { f with memory := g.memory } with memory := τ }
                  { fr.1 with memory := τ' } hτ' p (by rw [hw₂]; exact hpk)
                simp only at e1 e2
                rw [e1, e2]
                exact hwτ p hp
              · exact absurd hp hpk }
  rest := fun f σ hag hsl g' r' hr => by
    obtain ⟨⟨g, r⟩, hgr, hk⟩ := Expr.bind_ok hr
    obtain ⟨τ, hrunσ, -, hslτ, -, -, hag₂⟩ := scopeW_body hW hag hsl hgr
    obtain ⟨g'', hg''⟩ := (hκ g r).rest _ τ hag₂ hslτ g' r' hk
    refine ⟨g'', ?_⟩
    show W.run (enter { f with memory := σ } i v) >>= _ = _
    rw [hrunσ]
    show (κ { g with memory := τ } r).run { { f with memory := σ } with memory := τ } = _
    rw [hm]
    exact hg''

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- #2804 P5b, P5(1A). After the walk of iteration `v`'s body, in its scope frame `g`: a finished
iteration continues with `K`; a stop at either a non-rebinding site or a nested `unitHead?`
becomes a stop before the unit iteration `scopeStop` rebuilds, then `rest`; any other stop is
refused (DL-121). -/
noncomputable def iterCont (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (Cursor.site signals t && (Macro.rebinds t).isEmpty) || (unitHead? signals t).isSome then
      .cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- #2804 P5, P5b. After `dynPlan`: no iteration continues with `K`; otherwise the walk enters
each iteration's scope in turn (`scopeW`) and walks its body with `Wb`. -/
noncomputable def dynK (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement)
    (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs => scopeW i v Wb (iterCont ctx signals chk i v (units i B vs ++ after) (dynK i B Wb after K vs))

/-- A statement other than a branch: a stop ends the walk, a loop with an evaluated header
whose body hides a stop is walked iteration by iteration (#2804 P5, P5b; `Wb` walks its body),
a hidden site is refused, and anything else runs in the segment. -/
noncomputable def plain (s : Statement) (after : List Statement) (K : Walk) (lib : Ops.Library)
    (Wb : Walk) : Walk :=
  if stop signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCells? (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) => .cond (dynPlan l i) (planReads · l) (dynK ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stop signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Nested.walkS` with the unit iterations as stops. The library defaults to `libraryAt`. -/
noncomputable def walkS : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stop signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stop signals) yes ||
        Macro.anyNestedList (stop signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkL yes after K lib
        | .boolean Bool.false => walkL no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plain ctx signals chk s after K lib (walkL body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plain ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- Walk `l` followed by `after`; `K` walks `after`. -/
noncomputable def walkL : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib => walkS s (ss ++ after) (walkL ss after K lib) lib
end

/-- One induction for every walk property: `P W l` says that `W` walks `l`. -/
theorem walkL_rec (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkL ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkL ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (loop : ∀ s after K l i B, dynamicCells? (threadScalarCells ctx.allocs) signals s = some (l, i, B) → P K after →
      P (walkL ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynK ctx signals chk i B (walkL ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (done : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkL ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkL ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkS ctx signals chk s (ss ++ after) (walkL ctx signals chk ss after K lib) lib)
      (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkS]
      split
      · exact leaf _ _ (by assumption)
      split
      · refine branch c yes no _ _ _ (fun b => by cases b <;> rfl)
          (fun v hv => ?_) (fun b => ?_)
        · cases v with
          | boolean b => exact absurd rfl (hv b)
          | _ => rfl
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
      · exact step _ _ _ hss
    case loop bs it args body =>
      simp only [walkS, plain]
      split
      · exact leaf _ _ (by assumption)
      split
      · rename_i l i B hd
        have hB : body = B := by
          obtain ⟨_, _, _, h, -⟩ := dynamicCells_shape hd
          injection h with _ _ _ h
        subst hB
        have hb : sizeOf body < n := by
          subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
        have hw := ih _ hb body rfl [] _ done
        rw [List.append_nil] at hw
        exact loop _ _ _ _ _ _ hd hss hw
      split
      · exact fail _ _
      · exact step _ _ _ hss
    all_goals
      simp only [walkS, plain, dynamicCells?]
      split
      · exact leaf _ _ (by assumption)
      split
      · exact fail _ _
      · exact step _ _ _ hss

end

/-- Continue on `p.todo`'s head with `p`'s lexical state. -/
private def mapNext {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)


/-- Leave the scope of iteration `v`: restore the lexical state of `f` and run the rest of
the iteration as a unit iteration again, then `ss`. -/
def exitTo (f : Expr.Frame) (i : Name) (v : Nat) (ss : List Statement) (c : Cursor) : Cursor :=
  { c with names := f.names, fixed := f.fixed, floats := f.floats, todo := unit i v c.todo :: ss }

/-- DL-123: the refusal of a continuation that changed the iteration's lexical state. -/
def scopeRefusal : String := "communication result changes the loop iteration's scope"

/-- Leave the scope only if the continuation kept the lexical state the cut started from,
the scope `enter f i v` (DL-123); `exit_run` needs exactly this. A resolver arm that adds a
name, such as a phase name, is refused here instead of losing the name. -/
noncomputable def exitChecked (f : Expr.Frame) (i : Name) (v : Nat) (ss : List Statement)
    (c : Cursor) : Except String Cursor :=
  if c.names = (i, .integer v) :: f.names ∧ c.fixed = i :: f.fixed ∧ c.floats = f.floats then
    .ok (exitTo f i v ss c)
  else .error scopeRefusal

/-- Non-region scalar values admitted in `#`-prefixed cut-state bindings (DL-123 option (b),
#2774). Regions are refused so `exitAt` never introduces a buffer binding across a loop scope. -/
def isNonRegion : Expr.Scalar → Bool
  | .region _ => Bool.false
  | _ => Bool.true

/-- Non-lowering (user and loop-binder) bindings of a frame. -/
def userNames (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun p => !isLoweringName p.1

/-- Reserved `#`-prefixed lowering-state bindings of a frame (`isLoweringName`). -/
def loweringNames (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun p => isLoweringName p.1

/-- #2804 P5b, #2774 (DL-123 option (b)). Leave the scope of iteration `v` after a cut resolved
in the scope frame `g` that `Rb` rebuilds from `f`:
- If `c` kept `g`'s lexical state (`c.names = g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats`),
  restore `f`'s lexical state verbatim (identical to option (a) / `exitChecked` when `Rb = []`).
- Otherwise, if `c` kept `g`'s `fixed`, `floats`, and non-lowering user bindings
  (`userNames c.names = userNames g.names`) and every `#`-prefixed lowering binding in
  `loweringNames c.names` holds a non-region scalar (`isNonRegion`), propagate
  `loweringNames c.names` out onto `userNames f.names` while restoring `f.fixed` and `f.floats`.
- Any other scope change (a non-`#`-prefixed user binding, a `#`-prefixed `.region` binding, or
  a change to `fixed` or `floats`) is refused with `scopeRefusal`. -/
noncomputable def exitAt (f g : Expr.Frame) (i : Name) (v : Nat) (Rb ss : List Statement)
    (c : Cursor) : Except String Cursor :=
  if c.fixed = g.fixed ∧ c.floats = g.floats ∧
      (c.names = g.names ∨
        (userNames c.names = userNames g.names ∧
          (loweringNames c.names).all fun p => isNonRegion p.2)) then
    .ok { exitTo f i v ss c with
      names := if c.names = g.names then f.names else loweringNames c.names ++ userNames f.names
      todo := unit i v (Rb ++ c.todo) :: ss }
  else .error scopeRefusal

private theorem sizeOf_append_right {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.cons_append, List.cons.sizeOf_spec]
    omega

/-- The cut of a stop (#2804 P5b, P5 1A). A unit iteration checks its binder as `runLoop` does,
rebuilds its bindings before the stop (`Rb`), and either recurses into a nested `unitHead?` or
resolves the site with the unchanged resolver in the iteration's scope, wrapping every continuation
with `exitAt`. Any other stop is resolved by `Cursor.cutAfter`. -/
noncomputable def cutIn (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, htodo : p.todo with
  | none, s :: ss => match hu : unitHead? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g => mapNext (fun c => c >>= exitAt f g i v Rb ss) <$>
            if (unitHead? p.signals t).isSome then
              cutIn ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              (Cursor.start g S p.signals).resolveCut t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfter ctx layout f
  | _, _ => p.cutAfter ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHead_spec hu).1
  have hle := sizeOf_append_right Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit
    simp only [Statement.loop.sizeOf_spec]
    omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]
    omega
  omega

/-- Resolving a cut reads no memory. -/
theorem cutIn_memory (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutIn ctx layout p { f with memory := σ } = cutIn ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutIn, cutIn]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHead? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, ↓reduceIte]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hR (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit
                  simp only [Statement.loop.sizeOf_spec]
                  omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]
                  omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]
              rfl

private theorem resume_rest (p : Cursor) : (Nested.resume p p.rest).rest = p.rest := by
  cases h : p.rest with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])

/-- At a site the cut is `Cursor.cutAfter`'s. -/
theorem cutIn_rest (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) :
    cutIn ctx layout (Nested.resume p p.rest) f = p.cutAfter ctx layout f := by
  have hc : (Nested.resume p p.rest).cutAfter ctx layout f = p.cutAfter ctx layout f := by
    unfold Cursor.cutAfter
    rw [resume_rest]
    rfl
  rw [cutIn]
  split
  · rename_i s ss _ hs
    have hs' : p.rest = s :: ss := hs
    have hu : unitHead? (Nested.resume p p.rest).signals s = none :=
      unitHead_site (Cursor.rest_head ((resume_rest p).trans hs'))
    rw [hu]
    exact hc
  · exact hc

/-- A stop succeeds only if its cut resolves. -/
noncomputable def check (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutIn ctx layout (Nested.resume p r) f

/-- The walk of a cursor. A prefix without a nested site keeps the cursor's own segment. The
library defaults to `libraryAt` (#2804 P5b). -/
noncomputable def walk (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) []) lib)
  else Nested.flat ctx layout p lib

/-- One program per agent. A blocked PC never finishes. The library defaults to `libraryAt`
(#2804 P5b). -/
noncomputable def program (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
/-! ## Soundness -/

private theorem fx_ext {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B
  cases h₁; cases h₂
  congr
  funext f
  exact hr f

private theorem flat_fx (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {lib : Ops.Library} : (Nested.flat ctx layout p lib).fx = p.checkedEffect ctx layout lib :=
  fx_ext (fun f => by
    simp only [Walk.fx, Nested.flat]
    cases (p.checkedEffect ctx layout lib).run f <;> rfl) rfl rfl

private theorem walk_nested {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true) :
    walk ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) [])
        lib) := by
  unfold walk
  exact if_pos h

private theorem walk_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walk ctx layout p lib = Nested.flat ctx layout p lib := by
  unfold walk
  exact if_neg (by rw [h]; decide)

private theorem check_memory (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    check ctx layout p r { f with memory := σ } = check ctx layout p r f := by
  unfold check
  rw [cutIn_memory]

private theorem checked_ok {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {lib : Ops.Library} {f g : Expr.Frame}
    (h : (p.checkedEffect ctx layout lib).run f = .ok g) :
    (p.effect ctx lib).run f = .ok g ∧ ∃ e, p.cutAfter ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

/-- #2804 P5b. Every iteration walk of an evaluated-header loop is sound. -/
theorem dynK_sound {c : Worker} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : K.Sound c) (hB : Wb.Sound c) :
    ∀ vs, (dynK ctx signals chk i B Wb after K vs).Sound c
  | [] => hK
  | v :: vs => scopeW_sound hB (fun g r => by
      cases r with
      | nil => exact dynK_sound hchk hK hB vs
      | cons t S =>
        simp only [iterCont]
        split
        · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStop_memory ctx i v h g σ _⟩)
            fun _ => Walk.leaf_sound (hchk _) _
        · exact Walk.fail_sound _ _)
      (fun g τ r => by cases r <;> rfl)

/-- UNSIGNED (#2804 P5b). `walk_sound` for a library whose contracts are sound. -/
theorem walk_sound_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walk ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb]
    have hs := p.checkedEffect_sound_lib hk ha layout
    refine ⟨by rw [flat_fx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$> (p.checkedEffect ctx layout lib).run { f with memory := σ } = _
    rw [hτ]
    rfl
  · rw [walk_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkL_rec ctx p.signals (check ctx layout p) lib (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (check_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynK_sound (fun r f σ => check_memory ctx layout p r f σ) hK hB))
      (Walk.leaf_sound (check_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (check_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem walk_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walk ctx layout p).Sound ctx :=
  walk_sound_lib (contractsSoundAt_libraryAt ctx) ha layout p

/-- UNSIGNED (#2804 P5b). `program_sound` for a library whose contracts are sound. -/
theorem program_sound_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (walk_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

theorem program_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout).segment pc).FootprintSound :=
  program_sound_lib (contractsSoundAt_libraryAt ctx) ha layout pc hs
/-! ## Agreement with `Cursor.program` -/

/-- Where the local prefix hides no site, the segment is the one of `Cursor.program`. -/
theorem segment_eq (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    (program ctx layout).segment (.ok p) = (Cursor.program ctx layout).segment (.ok p) := by
  show (walk ctx layout p).fx.segment ctx (p.frame (.single default)) =
    (p.checkedEffect ctx layout).segment ctx (p.frame (.single default))
  rw [walk_flat h, flat_fx]

/-- Where the local prefix hides no site, the next event is the one of `Cursor.program`. -/
theorem next_eq (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false)
    (σ : DistState) :
    (program ctx layout).next (.ok p) σ = (Cursor.program ctx layout).next (.ok p) σ := by
  have hw : (walk ctx layout p).run (p.frame σ) = (·, p.rest) <$>
      (do let f ← p.after ctx σ; let _ ← p.cutAfter ctx layout f; pure f) := by
    rw [walk_flat h]
    exact congrArg (fun x => (·, p.rest) <$> x) (Cursor.checked_run ctx p layout σ)
  show ((walk ctx layout p).run (p.frame σ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    (p.after ctx σ >>= p.cutAfter ctx layout).toOption.getD .finish
  rw [hw]
  cases hf : p.after ctx σ with
  | error => rfl
  | ok f =>
    show ((·, p.rest) <$> (p.cutAfter ctx layout f >>= fun _ => pure f) >>= fun fr =>
        cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      (p.cutAfter ctx layout f).toOption.getD .finish
    cases hc : p.cutAfter ctx layout f with
    | error => rfl
    | ok e =>
      show (cutIn ctx layout (Nested.resume p p.rest) f).toOption.getD .finish = _
      rw [cutIn_rest, hc]

/-! ## Meaning of a walk -/

private theorem leaf_ok {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'
    exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h
    cases h

/-- #2804 P5b. The iteration walks of an evaluated-header loop keep the source's meaning. -/
private theorem dynK_stmts {ctx : Worker} {lib : Ops.Library} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk}
    (hB : ∀ f g r, Wb.run f = .ok (g, r) →
      (stmtsFx ctx B lib).run f = (stmtsFx ctx r lib).run g)
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (stmtsFx ctx after lib).run f = (stmtsFx ctx r lib).run g) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f, f.fixed.contains i = Bool.false → ∀ g r,
      (dynK ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      (stmtsFx ctx (units i B vs ++ after) lib).run f = (stmtsFx ctx r lib).run g
  | [], _, f, _, g, r, h => hK f g r h
  | v :: vs, hv, f, hi, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hg₁, h⟩ := Expr.bind_ok h
    have hv₀ : v + 1 < 2^31 := hv v (by simp)
    have hu : ∀ (B₀ : List Statement) (x : Expr.Frame), x.fixed = f.fixed →
        (stmtFx ctx (unit i v B₀) lib).run x =
          (stmtsFx ctx B₀ lib).run (enter x i v) >>= fun y => .ok { x with memory := y.memory } := by
      intro B₀ x hx
      rw [unit_run ctx i B₀ hv₀, show x.fixed.contains i = Bool.false by rw [hx, hi],
        if_neg (by decide), scope_run]
    have hB₁ := hB _ _ _ hg₁
    show (stmtFx ctx (unit i v B) lib).run f >>= (stmtsFx ctx (units i B vs ++ after) lib).run = _
    rw [hu B f rfl, hB₁]
    cases r₁ with
    | nil =>
      exact dynK_stmts (signals := signals) (chk := chk) hB hK vs
        (fun w hw => hv w (by simp [hw])) { f with memory := g₁.memory } hi g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        obtain ⟨Rb, g', rfl, hR, hg', hn, hx, hf⟩ := scopeStop_spec hB'
        have hm := (replay_run ctx _ Rb hR (enter { f with memory := g₁.memory } i v) g₁.memory).2
          g' hg'
        have hgg : g' = g₁ := frame_eq hm hn hx hf
        rw [hgg] at hg'
        show _ = (stmtFx ctx (unit i v (Rb ++ t :: S)) lib).run _ >>= _
        rw [hu _ { f with memory := g₁.memory } rfl, stmtsFx_append, replay_lib ctx lib Rb hR, hg']
        rfl
      · cases h

/-- A walk that stops before `r` in frame `g` has the sequential meaning of the source. -/
theorem walk_stmts {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (hp : p.pending = none) {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p lib).run f = .ok (g, r)) :
    (stmtsFx ctx p.todo lib).run f = (stmtsFx ctx r lib).run g := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
    subst h2
    obtain ⟨hx, -⟩ := checked_ok hrun
    have he : p.effect ctx lib =
        Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx p.code lib) := by
      simp [Cursor.effect, Cursor.localPrefix, hb]
    rw [he, hp] at hx
    have hx' : (stmtsFx ctx p.code lib).run f = .ok g₀ := hx
    rw [Cursor.todo_split, stmtsFx_append, hx', h1]
    rfl
  · rw [walk_nested hb] at h
    have key := walkL_rec ctx p.signals (check ctx layout p) lib
      (fun W l => ∀ f g r, W.run f = .ok (g, r) →
        (stmtsFx ctx l lib).run f = (stmtsFx ctx r lib).run g)
      (fun s after _ f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
      (fun _ _ _ _ _ h => by cases h)
      (fun s after K hK f g r h => by
        obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
        show (stmtFx ctx s lib).run f >>= (stmtsFx ctx after lib).run = _
        rw [hg₁]
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, hv₁, h⟩ := cond_ok hv h
        rw [hb] at h
        rw [← hP b f g r h, stmtsFx_append]
        show (stmtFx ctx (.branch c yes no) lib).run f >>= (stmtsFx ctx after lib).run = _
        simp only [stmtFx, Fx.cond, hv₁, bind, Except.bind]
        cases b <;> rfl)
      (fun s after K l i B hd hK hB f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        show (stmtFx ctx s lib).run f >>= (stmtsFx ctx after lib).run = _
        rw [dynamicCells_run ctx hd hvs, ← stmtsFx_append]
        obtain ⟨-, hi, hw⟩ := dynPlan_ok hvs
        exact dynK_stmts hB hK vs hw f hi g r h)
      (fun f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
    obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
    rw [hp] at hg₁
    have hf : g₁ = f := by cases hg₁; rfl
    rw [hf] at h
    simpa only [List.append_nil] using key f g r h

/-- In a CTA context the same holds for the executor `execStmts`. -/
theorem walk_exec {ctx : Context} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (hp : p.pending = none) {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, r)) :
    execStmts ctx f p.todo = execStmts ctx g r := by
  rw [← stmtsFx_run, ← stmtsFx_run]
  exact walk_stmts hp h

/-- #2804 P5b. The iteration walks stop only before a stop whose cut resolves. -/
private theorem dynK_cut {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutIn ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stop p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynK ctx p.signals (check ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      (∃ e, cutIn ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stop p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynK_cut hK vs (fun w hw => hv w (by simp [hw])) { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStop_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stop, unit_stop (hv v (by simp)) hR hts hre]
        · simp [stop, unit_stop_nested (hv v (by simp)) hR htn]
      · cases h

/-- A walk stops only before a stop whose cut resolves, or at the end of the stream. -/
theorem walk_cut {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutIn ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stop p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checked_ok hrun
    exact ⟨⟨e, by rw [cutIn_rest]; exact he⟩,
      fun s ss h => by simp [stop, Cursor.rest_head h]⟩
  · rw [walk_nested hb] at h
    have key := walkL_rec ctx p.signals (check ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutIn ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stop p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok hv h
        rw [hb] at h
        exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynK_cut hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

/-- A walk stops only before a stop, or at the end of the stream. -/
theorem walk_rest_stop {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement}
    (h : (walk ctx layout p lib).run f = .ok (g, s :: ss)) : stop p.signals s = Bool.true :=
  (walk_cut h).2 s ss rfl

/-! ## The next event -/

/-- The only executable next event is the cut resolved after the walk. -/
theorem program_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((program ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walk ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      cutIn ctx layout (Nested.resume p r) f = .ok ((program ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walk ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walk ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walk_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]
      rfl

/-- UNSIGNED (#2804 P5b). In states that agree on the read footprint and give the agent the same
local state, a successful walk returns the same statements and the next event is the same, for a
library whose contracts are sound. -/
theorem next_determine_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walk ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walk ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (program ctx layout lib).next (.ok p) τ = (program ctx layout lib).next (.ok p) σ := by
  have hs := walk_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walk ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walk ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walk ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutIn ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutIn_memory]

theorem next_determine {ctx : Worker} (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walk ctx layout p).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walk ctx layout p).run (p.frame σ) = .ok (f, r)) :
    (program ctx layout).next (.ok p) τ = (program ctx layout).next (.ok p) σ :=
  next_determine_lib (contractsSoundAt_libraryAt ctx) ha hag hl h
/-! ## Leaving the iteration -/

/-- After a cut in iteration `v`, the continuation runs the rest of the iteration in its
scope, keeps only memory, and then runs the statements after the iteration. This holds when
the resolver's continuation keeps the scope's lexical state, which `exitChecked` checks. -/
theorem exit_run (ctx : Worker) {f : Expr.Frame} {i : Name} {v : Nat} (hv : v + 1 < 2^31)
    (hi : f.fixed.contains i = Bool.false) (ss : List Statement) (c : Cursor)
    (hn : c.names = (i, .integer v) :: f.names) (hx : c.fixed = i :: f.fixed)
    (hf : c.floats = f.floats) (σ : DistState) :
    (stmtsFx ctx (exitTo f i v ss c).todo).run ((exitTo f i v ss c).frame σ) =
      (stmtsFx ctx c.todo).run (c.frame σ) >>= fun h =>
        (stmtsFx ctx ss).run { f with memory := h.memory } := by
  show (stmtFx ctx (unit i v c.todo)).run ⟨σ, f.names, f.fixed, f.floats⟩ >>= _ = _
  rw [unit_run ctx i c.todo hv, if_neg (by simp only [hi]; decide), scope_run]
  have he : enter ⟨σ, f.names, f.fixed, f.floats⟩ i v = c.frame σ := by
    simp only [enter, Cursor.frame, hn, hx, hf]
  rw [he]
  cases (stmtsFx ctx c.todo).run (c.frame σ) <;> rfl

/-- The cut of a unit iteration around a site rebuilds the bindings before the site, resolves
the site in the iteration's scope and passes every continuation through `exitAt`. -/
theorem cutIn_unit (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hp : p.terminal = none)
    (hs : p.todo = s :: ss) (hu : unitHead? p.signals s = some (i, v, Rb, t, S))
    (ht : unitHead? p.signals t = none)
    (hi : f.fixed.contains i = Bool.false) (hg : (stmtsFx ctx Rb).run (enter f i v) = .ok g) :
    cutIn ctx layout p f = mapNext (fun c => c >>= exitAt f g i v Rb ss) <$>
      (Cursor.start g S p.signals).resolveCut t ctx.agent layout := by
  rw [cutIn]
  cases p
  simp only at hp hs hu
  subst hp; subst hs
  dsimp only
  split
  · rename_i i' v' Rb' t' S' hu'
    rw [hu] at hu'; cases hu'
    simp only [hi, hg, ht, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
  · rename_i hu'; rw [hu] at hu'; cases hu'

/-- #2804 P5 (option 1A). The cut of a unit iteration around a nested `unitHead?` rebuilds the
outer bindings, recurses `cutIn` on the inner unit iteration in the outer scope, and wraps every
continuation through `exitAt`. -/
theorem cutIn_unit_nested (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hp : p.terminal = none)
    (hs : p.todo = s :: ss) (hu : unitHead? p.signals s = some (i, v, Rb, t, S))
    (ht : (unitHead? p.signals t).isSome = Bool.true)
    (hi : f.fixed.contains i = Bool.false) (hg : (stmtsFx ctx Rb).run (enter f i v) = .ok g) :
    cutIn ctx layout p f = mapNext (fun c => c >>= exitAt f g i v Rb ss) <$>
      cutIn ctx layout (Cursor.start g (t :: S) p.signals) g := by
  rw [cutIn]
  cases p
  simp only at hp hs hu
  subst hp; subst hs
  dsimp only
  split
  · rename_i i' v' Rb' t' S' hu'
    rw [hu] at hu'; cases hu'
    simp only [hi, hg, ht, Bool.false_eq_true, ↓reduceIte]
  · rename_i hu'; rw [hu] at hu'; cases hu'

/-- #2774 (DL-123 option (b)). `exitAt` preserves every region binding within `f.names`:
no new region (not even under a `#`-prefixed lowering name) can be introduced across a loop exit. -/
theorem exitAt_regionsIn {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c c' : Cursor} (he : exitAt f g i v Rb ss c = .ok c') :
    ∀ n r, (n, Expr.Scalar.region r) ∈ c'.names → (n, Expr.Scalar.region r) ∈ f.names := by
  unfold exitAt at he
  split at he
  · rename_i hc
    cases he
    intro n r hm
    simp only at hm
    split at hm
    · exact hm
    · rename_i hne
      have hlow : (loweringNames c.names).all (fun p => isNonRegion p.2) = Bool.true :=
        (hc.2.2.resolve_left hne).2
      rw [List.mem_append] at hm
      rcases hm with hm | hm
      · have hnr := List.all_eq_true.1 hlow (n, Expr.Scalar.region r) hm
        cases hnr
      · exact (List.mem_filter.1 hm).1
  · cases he

/-- #2774 (DL-123 option (b)). `exitAt` preserves `Expr.Scoped a`: a scoped outer frame always
yields a scoped continuation cursor. -/
theorem exitAt_scoped {a : Agent} {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c c' : Cursor} (hs : Expr.Scoped a f.names) (he : exitAt f g i v Rb ss c = .ok c') :
    Expr.Scoped a c'.names :=
  fun n r hm => hs n r (exitAt_regionsIn he n r hm)

/-- #2774 (DL-123 option (b)). `exitAt` never alters the non-lowering user bindings of `f.names`. -/
theorem exitAt_userNames {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c c' : Cursor} (he : exitAt f g i v Rb ss c = .ok c') :
    userNames c'.names = userNames f.names := by
  unfold exitAt at he
  split at he
  · cases he
    simp only
    split
    · rfl
    · simp only [userNames, loweringNames, List.filter_append, List.filter_filter]
      have h1 : (c.names.filter fun a => !isLoweringName a.1 && isLoweringName a.1) = [] := by
        induction c.names with
        | nil => rfl
        | cons x xs ih =>
          simp only [List.filter]
          cases isLoweringName x.1 <;> exact ih
      have h2 : (f.names.filter fun a => !isLoweringName a.1 && !isLoweringName a.1) =
          f.names.filter fun p => !isLoweringName p.1 := by
        congr 1; funext p; cases isLoweringName p.1 <;> rfl
      rw [h1, List.nil_append, h2]
  · cases he

private theorem lookup_filter_eq {α : Type} (p : Name → Bool) :
    ∀ (l : List (Name × α)) (n : Name), p n = Bool.true →
      (l.filter fun x => p x.1).lookup n = l.lookup n
  | [], _, _ => rfl
  | (k, v) :: xs, n, hp => by
    simp only [List.filter, List.lookup]
    by_cases hkn : (n == k) = Bool.true
    · have heq : n = k := beq_iff_eq.1 hkn
      subst heq
      simp [hp]
    · simp only [hkn]
      cases hpk : p k
      · exact lookup_filter_eq p xs n hp
      · simp [List.lookup, hkn, lookup_filter_eq p xs n hp]

private theorem lookup_append_of_none {α : Type} :
    ∀ (l₁ l₂ : List (Name × α)) (n : Name), l₁.lookup n = none →
      (l₁ ++ l₂).lookup n = l₂.lookup n
  | [], _, _, _ => rfl
  | (k, v) :: xs, l₂, n, h => by
    simp only [List.lookup] at h
    split at h
    · cases h
    · rename_i hne
      simp only [List.cons_append, List.lookup, hne]
      exact lookup_append_of_none xs l₂ n h

private theorem lookup_loweringNames_of_user {l : List (Name × Expr.Scalar)} {n : Name}
    (hu : isLoweringName n = Bool.false) : (loweringNames l).lookup n = none := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [loweringNames, List.filter]
    cases hx : isLoweringName x.1
    · exact ih
    · simp only [List.lookup]
      have hne : (n == x.1) = Bool.false := by
        cases h : (n == x.1)
        · rfl
        · have heq : n = x.1 := beq_iff_eq.1 h
          rw [heq, hx] at hu; cases hu
      rw [hne]
      exact ih

/-- #2774 (DL-123 option (b)). For every non-lowering user name, `exitAt` preserves `f.names.lookup`. -/
theorem exitAt_lookup_user {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c c' : Cursor} (he : exitAt f g i v Rb ss c = .ok c') {n : Name}
    (hu : isLoweringName n = Bool.false) : c'.names.lookup n = f.names.lookup n := by
  unfold exitAt at he
  split at he
  · cases he
    simp only
    split
    · rfl
    · rw [lookup_append_of_none _ _ _ (lookup_loweringNames_of_user hu)]
      exact lookup_filter_eq (fun k => !isLoweringName k) f.names n (by simp [hu])
  · cases he

/-- #2774 (DL-123 option (b)). Any change to non-lowering user bindings is refused with
`scopeRefusal`. -/
theorem exitAt_refuses_user_change {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c : Cursor} (h : userNames c.names ≠ userNames g.names) :
    exitAt f g i v Rb ss c = .error scopeRefusal := by
  unfold exitAt
  rw [if_neg]
  intro hc
  rcases hc.2.2 with hEq | ⟨hU, -⟩
  · exact h (congrArg userNames hEq)
  · exact h hU

/-- #2774 (DL-123 option (b)). Introducing a `.region` binding under a `#`-prefixed lowering name
is refused with `scopeRefusal`. -/
theorem exitAt_refuses_lowering_region {f g : Expr.Frame} {i : Name} {v : Nat}
    {Rb ss : List Statement} {c : Cursor} {n : Name} {r : Expr.Region}
    (hne : c.names ≠ g.names) (hm : (n, Expr.Scalar.region r) ∈ c.names)
    (hl : isLoweringName n = Bool.true) :
    exitAt f g i v Rb ss c = .error scopeRefusal := by
  unfold exitAt
  rw [if_neg]
  intro hc
  have hlow : (loweringNames c.names).all (fun p => isNonRegion p.2) = Bool.true :=
    (hc.2.2.resolve_left hne).2
  have hmem : (n, Expr.Scalar.region r) ∈ loweringNames c.names :=
    List.mem_filter.2 ⟨hm, hl⟩
  have hnr := List.all_eq_true.1 hlow (n, Expr.Scalar.region r) hmem
  cases hnr

/-- #2804 P5b, DL-123 checked: a continuation that `exitAt` lets through with unchanged names
has the meaning of the rest of the iteration in its scope, then the statements after it. -/
theorem exitAt_run (ctx : Worker) {f g : Expr.Frame} {i : Name} {v : Nat} {Rb : List Statement}
    (hv : v + 1 < 2^31) (hi : f.fixed.contains i = Bool.false)
    (hR : Rb.all replayable = Bool.true) (hg : (stmtsFx ctx Rb).run (enter f i v) = .ok g)
    (ss : List Statement) {c c' : Cursor} (he : exitAt f g i v Rb ss c = .ok c')
    (hn : c.names = g.names) (σ : DistState) :
    (stmtsFx ctx c'.todo).run (c'.frame σ) =
      (stmtsFx ctx c.todo).run (c.frame σ) >>= fun h =>
        (stmtsFx ctx ss).run { f with memory := h.memory } := by
  unfold exitAt at he
  split at he
  · rename_i hc
    obtain ⟨hx, hf, -⟩ := hc
    cases he
    show (stmtFx ctx (unit i v (Rb ++ c.todo))).run ⟨σ, f.names, f.fixed, f.floats⟩ >>= _ = _
    rw [unit_run ctx i _ hv, if_neg (by simp only [hi]; decide), scope_run, stmtsFx_append]
    have hσ := (replay_run ctx (Ops.libraryAt ctx.mode ctx.support ctx.rounding) Rb hR (enter f i v) σ).1
    rw [hg] at hσ
    rw [show enter ⟨σ, f.names, f.fixed, f.floats⟩ i v = { enter f i v with memory := σ } from rfl,
      hσ]
    have hc' : ({ g with memory := σ } : Expr.Frame) = c.frame σ := by
      simp only [Cursor.frame, hn, hx, hf]
    show ((stmtsFx ctx c.todo).run { g with memory := σ } >>= _) >>= _ = _
    rw [hc']
    cases (stmtsFx ctx c.todo).run (c.frame σ) <;> rfl
  · cases he

/-- #2774 (DL-123 option (b)): when `exitAt` propagates `#`-prefixed lowering state out into `c'`,
running `c'.todo` from `c'.frame σ` replays `Rb` in `enter (c'.frame σ) i v`, runs `c.todo` in
the resulting scope `g'`, and then runs `ss` with `c'`'s lexical state (keeping the updated
lowering bindings). For the lowering arm, `exitAt_run_lowering` only unfolds the continuation
through the replayed frame `g'`. No theorem shows that `g'` agrees with `c.frame σ`, so the
meaning of this arm is declared, not proved. -/
theorem exitAt_run_lowering (ctx : Worker) {f g g' : Expr.Frame} {i : Name} {v : Nat}
    {Rb : List Statement} (hv : v + 1 < 2^31) (hi : f.fixed.contains i = Bool.false)
    (ss : List Statement) {c c' : Cursor} (he : exitAt f g i v Rb ss c = .ok c') (σ : DistState)
    (hg' : (stmtsFx ctx Rb).run (enter (c'.frame σ) i v) = .ok g') :
    (stmtsFx ctx c'.todo).run (c'.frame σ) =
      (stmtsFx ctx c.todo).run g' >>= fun h =>
        (stmtsFx ctx ss).run { c'.frame σ with memory := h.memory } := by
  have htodo : c'.todo = unit i v (Rb ++ c.todo) :: ss := by
    unfold exitAt at he
    split at he
    · cases he; rfl
    · cases he
  have hfix : (c'.frame σ).fixed = f.fixed := by
    unfold exitAt at he
    split at he
    · cases he; rfl
    · cases he
  rw [htodo]
  show (stmtFx ctx (unit i v (Rb ++ c.todo))).run (c'.frame σ) >>= _ = _
  rw [unit_run ctx i _ hv, hfix, if_neg (by simp only [hi]; decide), scope_run, stmtsFx_append, hg']
  show ((stmtsFx ctx c.todo).run g' >>= _) >>= _ = _
  cases (stmtsFx ctx c.todo).run g' <;> rfl
/-- DL-123 checked: a continuation that `exitChecked` lets through has the meaning of the
rest of the iteration in its scope, then the statements after it. -/
theorem exitChecked_run (ctx : Worker) {f : Expr.Frame} {i : Name} {v : Nat}
    (hv : v + 1 < 2^31) (hi : f.fixed.contains i = Bool.false) (ss : List Statement)
    {c c' : Cursor} (he : exitChecked f i v ss c = .ok c') (σ : DistState) :
    (stmtsFx ctx c'.todo).run (c'.frame σ) =
      (stmtsFx ctx c.todo).run (c.frame σ) >>= fun h =>
        (stmtsFx ctx ss).run { f with memory := h.memory } := by
  unfold exitChecked at he
  split at he
  · rename_i hc
    cases he
    exact exit_run ctx hv hi ss c hc.1 hc.2.1 hc.2.2 σ
  · cases he

/-! ## Bridge to `Nested.program` (#2804 P5b)

On a cursor whose statements hold no loop that hides a site (`loopHides`), at any depth, this
module's walk is `Nested.walk` and its program has `Nested.program`'s segment and next event. -/

/-- A loop whose body hides a site: the only statement the two walks treat differently. -/
def loopHides (signals : List Name) : Statement → Bool
  | .loop _ _ _ body => Macro.anyNestedList (Cursor.site signals) body
  | _ => Bool.false

private theorem anyNested_self {p : Statement → Bool} {s : Statement} (h : p s = Bool.true) :
    Macro.anyNested p s = Bool.true := by
  cases s <;> simp [Macro.anyNested, h]

private theorem anyNestedList_of_mem {p : Statement → Bool} {s : Statement} :
    ∀ {l : List Statement}, s ∈ l → Macro.anyNested p s = Bool.true →
      Macro.anyNestedList p l = Bool.true
  | _ :: ss, .head _, h => by simp [Macro.anyNestedList, h]
  | _ :: ss, .tail _ hm, h => by simp [Macro.anyNestedList, anyNestedList_of_mem hm h]

private theorem unitHead_hides {signals : List Name} {s : Statement}
    {x : Name × Nat × List Statement × Statement × List Statement}
    (h : unitHead? signals s = some x) :
    ∃ bs it args body, s = .loop bs it args body ∧
      Macro.anyNestedList (Cursor.site signals) body = Bool.true := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s x with
  | _ n ih =>
  unfold unitHead? at h
  split at h
  · rename_i i v w body
    split at h
    · rename_i t S hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, Bool.or_eq_true] at hc
        refine ⟨_, _, _, body, rfl, ?_⟩
        have ht : t ∈ body := mem_of_dropWhile_eq_cons hd
        rcases hc.2 with ⟨hts, -⟩ | htn
        · exact anyNestedList_of_mem ht (anyNested_self hts)
        · cases hut : unitHead? signals t with
          | none => simp [hut] at htn
          | some x' =>
            have hlt : sizeOf t < n := by
              have hlt' := List.sizeOf_lt_of_mem ht
              rw [← hn]; simp only [Statement.loop.sizeOf_spec]; omega
            obtain ⟨bs', it', args', body', rfl, hb'⟩ := ih _ hlt hut rfl
            exact anyNestedList_of_mem ht (by simp [Macro.anyNested, hb'])
      · cases h
    · cases h
  · cases h

mutual
/-- A unit iteration hides a site, so hiding a stop is hiding a site. -/
theorem anyNested_stop (signals : List Name) :
    ∀ s, Macro.anyNested (stop signals) s = Macro.anyNested (Cursor.site signals) s
  | .branch c yes no => by
    simp only [Macro.anyNested, stop, unitHead?, Option.isSome_none, Bool.or_false,
      anyNestedList_stop signals yes, anyNestedList_stop signals no]
  | .loop bs it args body => by
    simp only [Macro.anyNested, stop, anyNestedList_stop signals body]
    cases hu : unitHead? signals (.loop bs it args body) with
    | none => simp
    | some x =>
      obtain ⟨_, _, _, _, he, hb⟩ := unitHead_hides hu
      cases he
      simp [hb]
  | .whileLoop c body => by
    simp only [Macro.anyNested, stop, unitHead?, Option.isSome_none, Bool.or_false,
      anyNestedList_stop signals body]
  | .kernel n ps body => by
    simp only [Macro.anyNested, stop, unitHead?, Option.isSome_none, Bool.or_false,
      anyNestedList_stop signals body]
  | .role n body => by
    simp only [Macro.anyNested, stop, unitHead?, Option.isSome_none, Bool.or_false,
      anyNestedList_stop signals body]
  | .assign .. | .annotate .. | .update .. | .invoke .. | .ret .. | .assertStatic ..
  | .breakLoop | .continueLoop => by simp [Macro.anyNested, stop, unitHead?]

theorem anyNestedList_stop (signals : List Name) :
    ∀ l, Macro.anyNestedList (stop signals) l = Macro.anyNestedList (Cursor.site signals) l
  | [] => rfl
  | s :: ss => by
    simp only [Macro.anyNestedList, anyNested_stop signals s, anyNestedList_stop signals ss]
end

private theorem plain_nested (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hc : ∀ s r, Cursor.site signals s = Bool.true → chk₁ (s :: r) = chk₂ (s :: r))
    (s : Statement) (after : List Statement) (K Wb : Walk)
    (hu : unitHead? signals s = none)
    (hd : dynamicCells? (threadScalarCells ctx.allocs) signals s = none) :
    plain ctx signals chk₁ s after K lib Wb = Nested.plain ctx signals chk₂ s after K lib := by
  have hs : stop signals s = Cursor.site signals s := by simp [stop, hu]
  unfold plain Nested.plain
  rw [hs, hd, anyNested_stop]
  by_cases h : Cursor.site signals s = Bool.true
  · simp only [h, if_true, hc s after h]
  · rw [if_neg h, if_neg h]

/-- On statements with no loop hiding a site, the walk is `Nested.walk`'s. -/
theorem walkL_nested (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hc : ∀ s r, Cursor.site signals s = Bool.true → chk₁ (s :: r) = chk₂ (s :: r)) :
    ∀ l after K, Macro.anyNestedList (loopHides signals) l = Bool.false →
      walkL ctx signals chk₁ l after K lib = Nested.walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hl.2
    show walkS ctx signals chk₁ s (ss ++ after) (walkL ctx signals chk₁ ss after K lib) lib =
      Nested.walkS ctx signals chk₂ s (ss ++ after) (Nested.walkL ctx signals chk₂ ss after K lib) lib
    rw [hss]
    have h1 := hl.1
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, loopHides, Bool.false_or, Bool.or_eq_false_iff] at h1
      have hy := ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec,
        Statement.branch.sizeOf_spec]; omega) yes rfl (ss ++ after)
        (Nested.walkL ctx signals chk₂ ss after K lib) h1.1
      have hno := ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec,
        Statement.branch.sizeOf_spec]; omega) no rfl (ss ++ after)
        (Nested.walkL ctx signals chk₂ ss after K lib) h1.2
      have hb : stop signals (.branch c yes no) = Cursor.site signals (.branch c yes no) := by
        simp [stop, unitHead?]
      simp only [walkS, Nested.walkS, hb, anyNestedList_stop, hy, hno]
      by_cases h : Cursor.site signals (.branch c yes no) = Bool.true
      · simp only [h, if_true, hc _ _ h]
      · rw [if_neg h, if_neg h]
        congr 1
    case loop bs it args body =>
      simp only [Macro.anyNested, loopHides, Bool.or_eq_false_iff] at h1
      have hu : unitHead? signals (.loop bs it args body) = none := by
        cases hx : unitHead? signals (.loop bs it args body) with
        | none => rfl
        | some x =>
          obtain ⟨_, _, _, _, he, hb⟩ := unitHead_hides hx
          cases he
          rw [h1.1] at hb
          cases hb
      have hd : dynamicCells? (threadScalarCells ctx.allocs) signals (.loop bs it args body) = none := by
        unfold dynamicCells?
        simp only [anyNestedList_stop, h1.1, Bool.false_and]
        split <;> try rfl
        split <;> rfl
      simp only [walkS, Nested.walkS]
      exact plain_nested ctx signals chk₁ chk₂ lib hc _ _ _ _ hu hd
    all_goals
      simp only [walkS, Nested.walkS]
      exact plain_nested ctx signals chk₁ chk₂ lib hc _ _ _ _ (by simp [unitHead?]) rfl

/-- At a remainder that is empty or starts at a site, the cut is `Cursor.cutAfter`. -/
theorem cutIn_resume (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement)
    (hr : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) (f : Expr.Frame) :
    cutIn ctx layout (Nested.resume p r) f = (Nested.resume p r).cutAfter ctx layout f := by
  rw [cutIn]
  split
  · rename_i s ss _ hs
    have hu : unitHead? (Nested.resume p r).signals s = none := unitHead_site (hr s ss hs)
    rw [hu]
  · rfl

private theorem check_nested (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement)
    (hr : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) :
    check ctx layout p r = Nested.check ctx layout p r := by
  funext f
  simp only [check, Nested.check, cutIn_resume ctx layout p r hr]

/-- UNSIGNED (#2804 P5b). On a cursor with no loop hiding a site, or whose local prefix hides
no site, the walk is `Nested.walk`. -/
theorem walk_eq_nested (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walk ctx layout p lib = Nested.walk ctx layout p lib := by
  unfold walk Nested.walk
  split
  · rename_i hs
    have h := h.resolve_right (by rw [hs]; decide)
    rw [check_nested ctx layout p [] (fun _ _ h => by cases h),
      walkL_nested ctx p.signals (check ctx layout p) (Nested.check ctx layout p) lib
        (fun s r hs => check_nested ctx layout p (s :: r) fun _ _ he => by
          cases he; exact hs) p.todo [] _ h]
  · rfl

/-- UNSIGNED (#2804 P5b). The bridge: on a cursor with no loop hiding a site, at any depth, or
whose local prefix hides no site, `program` has `Nested.program`'s segment and next event, for
every library. -/
theorem program_eq_nested (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    (program ctx layout lib).segment (.ok p) = (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (program ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  refine ⟨?_, fun σ => ?_⟩
  · show (walk ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [walk_eq_nested ctx layout lib h]
  · show ((walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    rw [walk_eq_nested ctx layout lib h]
    cases hw : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      show (cutIn ctx layout (Nested.resume p r) g).toOption.getD _ =
        ((Nested.resume p r).cutAfter ctx layout g).toOption.getD _
      rw [cutIn_resume ctx layout p r fun s ss he => by
        subst he; exact Nested.walk_rest_site_lib hw]

/-! ## Thread launch -/

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Unroll a start cursor's statements. -/
def unrollStart (c : Cursor) : Cursor := { c with todo := unrollL c.signals c.todo }

/-- `Nested.threadLaunch` with each start cursor unrolled and this module's program. The
starts are `Nested.threadLaunch`'s, so a body that fails `Nested.uniformCheck` (DL-120),
including a CTA barrier in an admitted loop under a thread-divergent branch, starts no
participant. The check runs on the body before unrolling. `unrollL` unrolls only literal
headers, which are uniform; the walk evaluates the other admitted headers (#2804 P5,
`dynamic?`), and `uniformCheck` treats them as it treats any loop: a header that reads a
non-uniform name, such as `T.serial(tx)`, makes its body thread-divergent, so a CTA barrier
inside is refused (`TileScaleCursorLoopDynamic`). -/
noncomputable def threadLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then program a.worker a.signalRegion else blocked actor
      | none => blocked actor
    start := fun actor =>
      ((Nested.threadLaunch env σ threads body signals floats).start actor).map
        (unrollStart <$> ·) }

/-- An unrolled start cursor has the meaning of the original one. -/
theorem unrollStart_run (ctx : Worker) (c : Cursor) (f : Expr.Frame) :
    (stmtsFx ctx (unrollStart c).todo).run f = (stmtsFx ctx c.todo).run f :=
  unrollL_run ctx c.signals c.todo f

theorem threadLaunch_start (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (actor : Agent) :
    (threadLaunch env σ threads body signals floats).start actor =
      ((Nested.threadLaunch env σ threads body signals floats).start actor).map
        (unrollStart <$> ·) := rfl

/-- A body that fails the uniformity check starts no participant. -/
theorem threadLaunch_refused {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : Nested.uniformCheck body = .error e)
    (actor : Agent) :
    (threadLaunch env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  rw [threadLaunch_start, Nested.threadLaunch_refused h]
  cases threads actor <;> rfl

theorem threadLaunch_sound {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunch env σ threads body signals floats).program a.threadAgent).segment pc).FootprintSound := by
  simp only [threadLaunch, h, if_true]
  exact program_sound ha a.signalRegion pc hs

/-- UNSIGNED (#2804 P5b). `Nested.threadLaunch` with this module's program and the per-thread
library `lib`. The starts are not unrolled: the walk itself takes every admitted serial loop
iteration by iteration (`dynamic?`), literal headers included. Since #2804 P12 a participating
thread starts at `WarpShuffle.generatedStart`: a body with no warp exchange site starts as in
`Nested.threadLaunch` (`threadLaunchLib_start`), and a body with one reads each site from the
thread's exchange cells under the named premise `WarpShuffle.Faithful` (DL-158, DL-159). -/
noncomputable def threadLaunchLib (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then program a.worker a.signalRegion (lib a)
        else blocked actor
      | none => blocked actor
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .ok _ => (threads actor).map fun a =>
        if actor = a.threadAgent then WarpShuffle.generatedStart a σ body signals floats
        else .error "TileScale thread identity mismatch"
      | .error e => (threads actor).map fun _ => .error e }

/-- UNSIGNED (#2804 P12 / F11). A body with no `T.thread_return()` and no warp exchange site
starts as `Nested.threadLaunch`. -/
theorem threadLaunchLib_start {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library}
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0) :
    (threadLaunchLib env σ threads body signals floats lib).start =
      (Nested.threadLaunch env σ threads body signals floats lib).start := by
  funext actor
  simp only [threadLaunchLib, Nested.threadLaunch, Scale.threadLaunch,
    ThreadReturn.uniformCheck_of_not_hasReturn hr, WarpShuffle.generatedStart_none hr hw]
  rfl

/-- UNSIGNED (#2804 P12 / F11). A participating thread of a body that passes
`ThreadReturn.uniformCheck` starts at `WarpShuffle.generatedStart`. -/
theorem threadLaunchLib_start_warp {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck body = .ok ()) :
    (threadLaunchLib env σ threads body signals floats lib).start a.threadAgent =
      some (WarpShuffle.generatedStart a σ body signals floats) := by
  simp [threadLaunchLib, h, hu]

/-- UNSIGNED (#2804 P12 / F11). A body that fails `ThreadReturn.uniformCheck` starts no
participant. -/
theorem threadLaunchLib_refused {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {e : String}
    (h : ThreadReturn.uniformCheck body = .error e) (actor : Agent) :
    (threadLaunchLib env σ threads body signals floats lib).start actor =
      (threads actor).map fun _ => .error e := by
  simp only [threadLaunchLib, h]

theorem threadLaunchLib_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLib env σ threads body signals floats lib).program a.threadAgent =
      program a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLib, h, if_true]

/-- UNSIGNED (#2804 P5b). The `footprints` field of `SoundLaunch` for every actor of
`threadLaunchLib`, for a per-thread library whose contracts are sound, at cursors whose names
are scoped. A blocked actor has the empty segment. -/
theorem threadLaunchLib_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLib env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLib]
  cases h : threads actor with
  | none => constructor <;> simp [blocked]
  | some a =>
    simp only
    split
    · rename_i he
      subst he
      exact program_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blocked]

end Unroll
end VeriTile.TileLang.Scale
