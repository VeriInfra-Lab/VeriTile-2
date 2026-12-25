import VeriTile.TileLang.Scale.CursorNested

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
scope's lexical state, and refuses it by `scopeRefusal` otherwise (DL-123). `Cursor.lean` and `CursorNested.lean` are unchanged.

- `program_sound`: every segment has sound footprints.
- `segment_eq`, `next_eq`: where `localPrefix` succeeds, the program is `Cursor.program`.
- `walk_stmts`, `walk_exec`: a walk that stops before `r` in frame `g` has the sequential
  meaning of the source.
- `walk_cut`, `walk_rest_stop`, `program_run`: the walk stops only before a stop whose cut
  resolves, and that cut is the next event.
- `next_determine`: the next event depends only on the read footprint and local state.
- `exit_run`, `cutIn_unit`, `exitChecked_run`: every continuation of a cut in an iteration
  passes `exitChecked`, and one that passes has the meaning of the rest of the iteration in
  scope, then the statements after it.

**Evaluated headers (#2804 P5).** A serial loop that `unrollL` leaves in place, around one site
that binds nothing, with a literal step and a header that reads no buffer (`dynamic?`), is
planned by the walk in the frame that reaches it (`dynPlan`): `loopPlan` evaluates start, stop
and step once and gives the iterations `runLoop` visits. The walk continues with no iteration
or stops before the first unit iteration `units`; an iteration value outside `0 ≤ v < 2^31 - 1`
is refused (`valueRefusal`). `dynamic_run` gives the unit iterations the loop's meaning. This is
the pin's `T.serial` (TileScale `9ba8a605` `tilelang/language/loop.py` L123–132 and
`language/v2/builder.py` L296–323: trip count `ceildiv(stop - start, step)`, or
`ceildiv(start - stop, -step)` for a negative constant step, values `start + v * step` in
increasing `v`; TileLang/tvm `23bce012` `script/ir_builder/tir/ir.py` L741–747 for the default
start 0). The pin's C loop re-tests `v < min + extent` before each iteration
(`src/target/codegen_cuda.cc` L359–366); a header that reads no buffer has its entry value
there, since TIR variables are immutable.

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
theorem unit_run (ctx : Worker) (i : Name) {v : Nat} (B : List Statement) (hv : v + 1 < 2^31)
    (g : Expr.Frame) :
    (stmtFx ctx (unit i v B)).run g =
      if g.fixed.contains i then .error "duplicate or shadowed loop binder"
      else (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B)).run g := by
  have hp := loopPlan_lit g i B (by omega) hv (by decide) (by decide) (a := v) (b := v + 1) (c := 1)
  simp only [show v + 1 - v + 1 - 1 = 1 by omega, Nat.div_one, List.range_one, List.map_cons,
    List.map_nil, Nat.mul_zero, Nat.add_zero] at hp
  show (match (unit i v B).loopForm with
    | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
        Fx.iter (fun b => Fx.scope b (stmtsFx ctx B)) plan
    | .error e => Fx.fail e).run g = _
  rw [unit_loopForm]
  simp only [Fx.cond, hp]
  cases g.fixed.contains i
  · simp only [Bool.false_eq_true, if_false, bind, Except.bind, Fx.iter, Fx.seq, Fx.ok]
    cases (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B)).run g <;> rfl
  · rfl

/-- The scope of `unit_run` is `enter`. -/
theorem scope_run (ctx : Worker) (i : Name) (v : Nat) (B : List Statement) (g : Expr.Frame) :
    (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B)).run g =
      (stmtsFx ctx B).run (enter g i v) >>= fun h => .ok { g with memory := h.memory } := rfl

/-! ## Meaning of the transformation -/

private theorem stmtsFx_append (ctx : Worker) (l m : List Statement) (f : Expr.Frame) :
    (stmtsFx ctx (l ++ m)).run f = (stmtsFx ctx l).run f >>= (stmtsFx ctx m).run := by
  induction l generalizing f with
  | nil => rfl
  | cons s l ih =>
    show (stmtFx ctx s).run f >>= (stmtsFx ctx (l ++ m)).run =
      ((stmtFx ctx s).run f >>= (stmtsFx ctx l).run) >>= (stmtsFx ctx m).run
    cases (stmtFx ctx s).run f with
    | error => rfl
    | ok g => exact ih g

private theorem stmtsFx_single (ctx : Worker) (s : Statement) (f : Expr.Frame) :
    (stmtsFx ctx [s]).run f = (stmtFx ctx s).run f := by
  show (stmtFx ctx s).run f >>= Fx.ok.run = _
  cases (stmtFx ctx s).run f <;> rfl

/-- Iterations in a frame whose binder is free run as the loop's iterations. -/
private theorem units_run (ctx : Worker) (i : Name) (B : List Statement) :
    ∀ (vs : List Nat), (∀ v ∈ vs, v + 1 < 2^31) → ∀ g : Expr.Frame, g.fixed.contains i = Bool.false →
      (stmtsFx ctx (vs.map fun v => unit i v B)).run g =
        (Fx.iter (fun b => Fx.scope b (stmtsFx ctx B))
          (vs.map fun (v : Nat) => [(i, Expr.Scalar.integer (v : Int))])).run g
  | [], _, _, _ => rfl
  | v :: vs, hv, g, hg => by
    show (stmtFx ctx (unit i v B)).run g >>= _ =
      (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B)).run g >>= _
    rw [unit_run ctx i B (hv v (by simp)), hg, if_neg (by decide)]
    cases hs : (Fx.scope [(i, Expr.Scalar.integer (v : Int))] (stmtsFx ctx B)).run g with
    | error => rfl
    | ok h =>
      have hh : h.fixed = g.fixed := by
        rw [scope_run] at hs
        obtain ⟨x, -, hx⟩ := Expr.bind_ok hs
        cases hx
        rfl
      show (stmtsFx ctx _).run h = (Fx.iter _ _).run h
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

/-- A unit iteration around one site that binds nothing: its binder, value and site. -/
def unitHead? (signals : List Name) : Statement → Option (Name × Nat × Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] [s] =>
    if w == v + 1 && v + 1 < 2^31 && Cursor.site signals s && (Macro.rebinds s).isEmpty then
      some (i, v, s) else none
  | _ => none

/-- Where the walk stops: a site, or a unit iteration around a site. -/
def stop (signals : List Name) (s : Statement) : Bool :=
  Cursor.site signals s || (unitHead? signals s).isSome

theorem unitHead_site {signals : List Name} {s : Statement} (h : Cursor.site signals s = Bool.true) :
    unitHead? signals s = none := by
  cases s
  case loop => simp [Cursor.site] at h
  all_goals rfl

/-! ## Loops with an evaluated header (#2804 P5) -/

/-- #2804 P5. An integer literal, possibly negated: the constant step of the pin's
`SerialForWithStep` path (a non-constant step is "undefined behavior" there). -/
def literalStep : Value → Bool
  | .integer _ | .neg (.integer _) => Bool.true
  | _ => Bool.false

/-- #2804 P5. A serial loop around one site that binds nothing, whose header is evaluated in
the frame the walk reaches it in (K23 `DD:67` `T.serial(num_local_experts)`): its loop form,
binder and site. The step is a literal (`literalStep`). The header may read no buffer
(`valuesReadMemory`), so the pin's C loop, which re-tests `i < min + extent` before every
iteration, sees the value of the entry frame: TIR variables are immutable and the site binds
no name. -/
def dynamic? (signals : List Name) : Statement → Option (LoopForm × Name × Statement)
  | s@(.loop _ _ _ [t]) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Cursor.site signals t && (Macro.rebinds t).isEmpty &&
            !valuesReadMemory (loopValues l) && literalStep r.step
        then some (l, r.binder, t) else none
      | _, _ => none
    | .error _ => none
  | _ => none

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

/-- The iterations the walk continues with: one unit iteration per value. -/
def units (i : Name) (t : Statement) (vs : List Nat) : List Statement := vs.map fun v => unit i v [t]

/-- #2804 P5. The header evaluated once, at loop entry, as `runLoop` does: the plan, the binder
check, and the values in range. -/
noncomputable def dynPlan (l : LoopForm) (i : Name) (f : Expr.Frame) : Except String (List Nat) := do
  let plan ← loopPlan f l
  if f.fixed.contains i then throw "duplicate or shadowed loop binder"
  let some vs := natValues i plan | throw valueRefusal
  return vs

theorem dynPlan_congr (l : LoopForm) (i : Name) (f : Expr.Frame) (σ : DistState)
    (h : DistState.AgreesOn (planReads f l) f.memory σ) :
    planReads { f with memory := σ } l = planReads f l ∧
      dynPlan l i { f with memory := σ } = dynPlan l i f := by
  refine ⟨(loopPlan_congr f σ l h).1, ?_⟩
  simp only [dynPlan, (loopPlan_congr f σ l h).2]

theorem dynamic_shape {signals : List Name} {s : Statement} {l : LoopForm} {i : Name} {t : Statement}
    (h : dynamic? signals s = some (l, i, t)) :
    (∃ bs it args, s = .loop bs it args [t] ∧ s.loopForm = .ok l) ∧
      Cursor.site signals t = Bool.true ∧ (Macro.rebinds t).isEmpty = Bool.true := by
  unfold dynamic? at h
  split at h
  · rename_i bs it args t'
    split at h
    · rename_i l' hl
      split at h
      · split at h
        · rename_i hc
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
          cases h
          exact ⟨⟨bs, it, args, rfl, hl⟩, hc.1.1.1, hc.1.1.2⟩
        · cases h
      · cases h
    · cases h
  · cases h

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
    cases hi : f.fixed.contains i
    · simp only [hi, bind, Except.bind, Bool.false_eq_true, if_false] at hp
      cases hn : natValues i plan with
      | none => rw [hn] at hp; cases hp
      | some ws =>
        rw [hn] at hp
        have hw : ws = vs := by cases hp; rfl
        subst hw
        obtain ⟨rfl, hw⟩ := natValues_spec i plan ws hn
        exact ⟨rfl, rfl, hw⟩
    · simp only [hi, bind, Except.bind, if_true] at hp
      cases hp

/-- The loop runs as its unit iterations in a frame where `dynPlan` succeeds. -/
theorem dynamic_run (ctx : Worker) {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {t : Statement} (h : dynamic? signals s = some (l, i, t)) {f : Expr.Frame} {vs : List Nat}
    (hp : dynPlan l i f = .ok vs) :
    (stmtFx ctx s).run f = (stmtsFx ctx (units i t vs)).run f := by
  obtain ⟨⟨bs, it, args, rfl, hl⟩, -, -⟩ := dynamic_shape h
  obtain ⟨hpl, hi, hw⟩ := dynPlan_ok hp
  show (match (Statement.loop bs it args [t]).loopForm with
    | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
        Fx.iter (fun b => Fx.scope b (stmtsFx ctx [t])) plan
    | .error e => Fx.fail e).run f = _
  rw [hl]
  simp only [Fx.cond, hpl, bind, Except.bind]
  exact (units_run ctx i [t] vs hw f hi).symm

theorem units_stop {signals : List Name} {i : Name} {t : Statement} {v : Nat}
    (hv : v + 1 < 2^31) (ht : Cursor.site signals t = Bool.true)
    (hr : (Macro.rebinds t).isEmpty = Bool.true) : stop signals (unit i v [t]) = Bool.true := by
  have hu : unitHead? signals (unit i v [t]) = some (i, v, t) := by
    have hv' : v < 2147483647 := by omega
    simp [unitHead?, unit, hv', ht, hr]
  simp [stop, hu]

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- #2804 P5. After `dynPlan`: no iteration continues with `K`; otherwise the walk stops before
the first unit iteration. -/
def dynK (i : Name) (t : Statement) (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs => .leaf (chk (units i t (v :: vs) ++ after)) (units i t (v :: vs) ++ after)

/-- A statement other than a branch: a stop ends the walk, a loop with an evaluated header
around one site continues with its iterations (#2804 P5), a hidden site is refused, and
anything else runs in the segment. -/
noncomputable def plain (s : Statement) (after : List Statement) (K : Walk) : Walk :=
  if stop signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamic? signals s with
    | some (l, i, t) => .cond (dynPlan l i) (planReads · l) (dynK chk i t after K)
    | none =>
      if Macro.anyNested (stop signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s) K

mutual
/-- `Nested.walkS` with the unit iterations as stops. -/
noncomputable def walkS : Statement → List Statement → Walk → Walk
  | .branch c yes no, after, K =>
    if stop signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stop signals) yes ||
        Macro.anyNestedList (stop signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkL yes after K
        | .boolean Bool.false => walkL no after K
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no)) K
  | s@(.assign ..), after, K | s@(.annotate ..), after, K | s@(.update ..), after, K
  | s@(.invoke ..), after, K | s@(.ret _), after, K | s@(.loop ..), after, K
  | s@(.kernel ..), after, K | s@(.role ..), after, K | s@(.assertStatic ..), after, K
  | s@(.whileLoop ..), after, K | s@.breakLoop, after, K | s@.continueLoop, after, K =>
    plain ctx signals chk s after K

/-- Walk `l` followed by `after`; `K` walks `after`. -/
noncomputable def walkL : List Statement → List Statement → Walk → Walk
  | [], _, K => K
  | s :: ss, after, K => walkS s (ss ++ after) (walkL ss after K)
end

/-- One induction for every walk property: `P W l` says that `W` walks `l`. -/
theorem walkL_rec (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkL ctx signals chk (if b then yes else no) after K) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkL ctx signals chk (if b then yes else no) after K)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (loop : ∀ s after K l i t, dynamic? signals s = some (l, i, t) → P K after →
      P (.cond (dynPlan l i) (planReads · l) (dynK chk i t after K)) (s :: after)) :
    ∀ l after K, P K after → P (walkL ctx signals chk l after K) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkL ctx signals chk ss after K) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkS ctx signals chk s (ss ++ after) (walkL ctx signals chk ss after K))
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
    all_goals
      simp only [walkS, plain]
      split
      · exact leaf _ _ (by assumption)
      split
      · rename_i hd
        exact loop _ _ _ _ _ _ hd hss
      split
      · exact fail _ _
      · exact step _ _ _ hss

end

/-- Continue on `p.todo`'s head with `p`'s lexical state. -/
private def mapNext {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

-- Equality of lexical states for `exitChecked`; floating values and `Floats` compare
-- classically, the integer, boolean and region values that DL-122 sites see by evaluation.
noncomputable section
deriving instance DecidableEq for Expr.Axis
deriving instance DecidableEq for Expr.Region
open Classical in
instance : DecidableEq Expr.Floats := fun _ _ => Classical.propDecidable _
open Classical in
deriving instance DecidableEq for Expr.Scalar
end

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

/-- The cut of a stop. A unit iteration checks its binder as `runLoop` does, resolves its
site with the unchanged resolver in the iteration's scope, and leaves the scope after it.
Any other stop is resolved by `Cursor.cutAfter`. -/
noncomputable def cutIn (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, p.todo with
  | none, s :: ss => match unitHead? p.signals s with
    | some (i, v, t) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else mapNext (fun c => c >>= exitChecked f i v ss) <$>
        (Cursor.start (enter f i v) [] p.signals).resolveCut t ctx.agent layout
    | none => p.cutAfter ctx layout f
  | _, _ => p.cutAfter ctx layout f

/-- Resolving a cut reads no memory. -/
theorem cutIn_memory (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutIn ctx layout p { f with memory := σ } = cutIn ctx layout p f := rfl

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
  unfold cutIn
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

/-- The walk of a cursor. A prefix without a nested site keeps the cursor's own segment. -/
noncomputable def walk (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) []))
  else Nested.flat ctx layout p

/-- One program per agent. A blocked PC never finishes. -/
noncomputable def program (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walk ctx layout p).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walk ctx layout p).run (p.frame σ) >>= fun fr =>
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
    (p : Cursor) : (Nested.flat ctx layout p).fx = p.checkedEffect ctx layout :=
  fx_ext (fun f => by
    simp only [Walk.fx, Nested.flat]
    cases (p.checkedEffect ctx layout).run f <;> rfl) rfl rfl

private theorem walk_nested {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true) :
    walk ctx layout p = .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) [])) := by
  unfold walk
  exact if_pos h

private theorem walk_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walk ctx layout p = Nested.flat ctx layout p := by
  unfold walk
  exact if_neg (by rw [h]; decide)

private theorem check_memory (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    check ctx layout p r { f with memory := σ } = check ctx layout p r f := rfl

private theorem checked_ok {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} (h : (p.checkedEffect ctx layout).run f = .ok g) :
    (p.effect ctx).run f = .ok g ∧ ∃ e, p.cutAfter ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

theorem walk_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walk ctx layout p).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb]
    have hs := p.checkedEffect_sound ha layout
    refine ⟨by rw [flat_fx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$> (p.checkedEffect ctx layout).run { f with memory := σ } = _
    rw [hτ]
    rfl
  · rw [walk_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkL_rec ctx p.signals (check ctx layout p) (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (check_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound ctx (contractsSound ctx) ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h) fun
        | [] => hK
        | _ :: _ => Walk.leaf_sound (check_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (check_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem program_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (walk_sound ha layout p).fx.segment _ (hs p rfl)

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

/-- A walk that stops before `r` in frame `g` has the sequential meaning of the source. -/
theorem walk_stmts {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (hp : p.pending = none) {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, r)) :
    (stmtsFx ctx p.todo).run f = (stmtsFx ctx r).run g := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
    subst h2
    obtain ⟨hx, -⟩ := checked_ok hrun
    have he : p.effect ctx = Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx p.code) := by
      simp [Cursor.effect, Cursor.localPrefix, hb]
    rw [he, hp] at hx
    have hx' : (stmtsFx ctx p.code).run f = .ok g₀ := hx
    rw [Cursor.todo_split, stmtsFx_append, hx', h1]
    rfl
  · rw [walk_nested hb] at h
    have key := walkL_rec ctx p.signals (check ctx layout p)
      (fun W l => ∀ f g r, W.run f = .ok (g, r) → (stmtsFx ctx l).run f = (stmtsFx ctx r).run g)
      (fun s after _ f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
      (fun _ _ _ _ _ h => by cases h)
      (fun s after K hK f g r h => by
        obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
        show (stmtFx ctx s).run f >>= (stmtsFx ctx after).run = _
        rw [hg₁]
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, hv₁, h⟩ := cond_ok hv h
        rw [hb] at h
        rw [← hP b f g r h, stmtsFx_append]
        show (stmtFx ctx (.branch c yes no)).run f >>= (stmtsFx ctx after).run = _
        simp only [stmtFx, Fx.cond, hv₁, bind, Except.bind]
        cases b <;> rfl)
      (fun s after K l i t hd hK f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        show (stmtFx ctx s).run f >>= (stmtsFx ctx after).run = _
        rw [dynamic_run ctx hd hvs]
        cases vs with
        | nil => exact hK f g r h
        | cons v vs =>
          obtain ⟨-, rfl, rfl⟩ := leaf_ok h
          rw [stmtsFx_append])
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

/-- A walk stops only before a stop whose cut resolves, or at the end of the stream. -/
theorem walk_cut {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, r)) :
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
    have key := walkL_rec ctx p.signals (check ctx layout p)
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
      (fun s after K l i t hd hK f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        cases vs with
        | nil => exact hK f g r h
        | cons v vs =>
          obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
          obtain ⟨e, he, -⟩ := Walk.map_ok hu
          refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
          simp only [units, List.map_cons, List.cons_append, List.cons.injEq] at h
          obtain ⟨rfl, -⟩ := h
          obtain ⟨-, ht, hr⟩ := dynamic_shape hd
          exact units_stop ((dynPlan_ok hvs).2.2 v (by simp)) ht hr)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

/-- A walk stops only before a stop, or at the end of the stream. -/
theorem walk_rest_stop {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, s :: ss)) : stop p.signals s = Bool.true :=
  (walk_cut h).2 s ss rfl

/-! ## The next event -/

/-- The only executable next event is the cut resolved after the walk. -/
theorem program_run {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((program ctx layout).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walk ctx layout p).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      cutIn ctx layout (Nested.resume p r) f = .ok ((program ctx layout).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walk ctx layout p).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walk ctx layout p).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walk_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walk ctx layout p).run (p.frame σ) >>= fun fr =>
        cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]
      rfl

/-- In states that agree on the read footprint and give the agent the same local state,
a successful walk returns the same statements and the next event is the same. -/
theorem next_determine {ctx : Worker} (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walk ctx layout p).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walk ctx layout p).run (p.frame σ) = .ok (f, r)) :
    (program ctx layout).next (.ok p) τ = (program ctx layout).next (.ok p) σ := by
  have hs := walk_sound ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walk ctx layout p).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walk ctx layout p).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walk ctx layout p).run (p.frame τ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walk ctx layout p).run (p.frame σ) >>= fun fr =>
      cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  rfl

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

/-- The cut of a unit iteration around a site resolves the site in the iteration's scope
and passes every continuation through `exitChecked`. -/
theorem cutIn_unit (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} {f : Expr.Frame} {s : Statement} {ss : List Statement} {i : Name} {v : Nat}
    {t : Statement} (hp : p.terminal = none) (hs : p.todo = s :: ss)
    (hu : unitHead? p.signals s = some (i, v, t)) (hi : f.fixed.contains i = Bool.false) :
    cutIn ctx layout p f = mapNext (fun c => c >>= exitChecked f i v ss) <$>
      (Cursor.start (enter f i v) [] p.signals).resolveCut t ctx.agent layout := by
  unfold cutIn
  rw [hp, hs]
  simp only [hu, hi]
  rfl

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

/-! ## Thread launch -/

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Unroll a start cursor's statements. -/
def unrollStart (c : Cursor) : Cursor := { c with todo := unrollL c.signals c.todo }

/-- `Nested.threadLaunch` with each start cursor unrolled and this module's program. The
starts are `Nested.threadLaunch`'s, so a body that fails `Nested.uniformCheck` (DL-120),
including a CTA barrier in an admitted loop under a thread-divergent branch, starts no
participant. The check runs on the body before unrolling; an admitted loop's literal
header is uniform, so its iterations sit in the loop's own control context. -/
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

end Unroll
end VeriTile.TileLang.Scale
