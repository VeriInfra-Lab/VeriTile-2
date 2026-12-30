import VeriTile.TileLang.Scale.GetBlockCut
import VeriTile.TileLang.Scale.ResolverProgram

/-! UNSIGNED (#2596). Strictly additive combined block-transfer program and launch layer for
TileScale kernels that mix `T.put_block` and `T.get_block`, built on top of
`Cursor.resolveCutWithBlockTransfer` (`GetBlockCut.lean`) while leaving `Cursor.lean`,
`CursorNested.lean`, `CursorLoop.lean`, `NestedLaunchAt.lean`, `ResolverProgram.lean`,
`PutBlockCut.lean`, `GetBlockCut.lean`, and every frozen definition untouched.

- **`Cursor` layer**: `Cursor.isPutBlock`, `Cursor.isGetBlock`, `Cursor.siteWithBlockTransfer`,
  `Cursor.codeWithBlockTransfer`, `Cursor.restWithBlockTransfer`,
  `Cursor.prefixWithBlockTransfer`, `Cursor.effectWithBlockTransfer`,
  `Cursor.afterWithBlockTransfer`, `Cursor.cutAfterWithBlockTransfer`,
  `Cursor.checkedEffectWithBlockTransfer`, and `Cursor.programWithBlockTransfer`.
- **`Nested` layer**: `Nested.checkWithBlockTransfer`, `Nested.flatWithBlockTransfer`,
  `Nested.plainWithBlockTransfer`, `Nested.walkSWithBlockTransfer`,
  `Nested.walkLWithBlockTransfer`, `Nested.walkWithBlockTransfer`,
  `Nested.programWithBlockTransfer`, `Nested.threadLaunchWithBlockTransfer`, and
  `Nested.threadLaunchAtWithBlockTransfer`.
- **`Unroll` layer**: `Unroll.unitHeadWithBlockTransfer?`, `Unroll.stopWithBlockTransfer`,
  `Unroll.dynamicCellsWithBlockTransfer?`, `Unroll.cutInWithBlockTransfer`,
  `Unroll.checkWithBlockTransfer`, `Unroll.iterContWithBlockTransfer`,
  `Unroll.dynKWithBlockTransfer`, `Unroll.plainWithBlockTransfer`,
  `Unroll.walkSWithBlockTransfer`, `Unroll.walkLWithBlockTransfer`,
  `Unroll.walkWithBlockTransfer`, `Unroll.programWithBlockTransfer`,
  `Unroll.threadLaunchWithBlockTransfer`, and `Unroll.threadLaunchLibWithBlockTransfer`.

Every cut in these layers dispatches through `Cursor.resolveCutWithBlockTransfer`, so kernels
that mix `T.put_block` and `T.get_block` at top level, inside local branches, and inside
`T.serial` loops execute through a single program and launch entry point. -/

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Whether a statement is a `T.put_block` invocation. -/
def isPutBlock : Statement → Bool
  | .invoke `T.put_block _ => Bool.true
  | _ => Bool.false

/-- Whether a statement is a `T.get_block` invocation. -/
def isGetBlock : Statement → Bool
  | .invoke `T.get_block _ => Bool.true
  | _ => Bool.false

/-- Additive site classifier extending frozen `Cursor.site` explicitly for both `T.put_block`
and `T.get_block`. -/
def siteWithBlockTransfer (signals : List Name) : Statement → Bool
  | .invoke `T.put_block _ => Bool.true
  | .invoke `T.get_block _ => Bool.true
  | s => site signals s

theorem siteWithBlockTransfer_putBlock (signals : List Name) (args : List Argument) :
    siteWithBlockTransfer signals (.invoke `T.put_block args) = Bool.true := rfl

theorem siteWithBlockTransfer_getBlock (signals : List Name) (args : List Argument) :
    siteWithBlockTransfer signals (.invoke `T.get_block args) = Bool.true := rfl

/-- Because frozen `Cursor.site` already classifies `T.put_block` as a communication site,
`siteWithBlockTransfer` agrees pointwise with `siteWithGetBlock`. -/
theorem siteWithBlockTransfer_eq_siteWithGetBlock (signals : List Name) (s : Statement) :
    siteWithBlockTransfer signals s = siteWithGetBlock signals s := by
  cases s with
  | invoke fn args =>
    by_cases hp : fn = `T.put_block
    · subst hp; rfl
    · by_cases hg : fn = `T.get_block
      · subst hg; rfl
      · simp [siteWithBlockTransfer, siteWithGetBlock, hp, hg]
  | _ => rfl

/-- On any statement other than `T.put_block` and `T.get_block`, `siteWithBlockTransfer` agrees
with frozen `Cursor.site`. -/
theorem siteWithBlockTransfer_other (signals : List Name) (s : Statement)
    (hp : ∀ args, s ≠ .invoke `T.put_block args)
    (hg : ∀ args, s ≠ .invoke `T.get_block args) :
    siteWithBlockTransfer signals s = site signals s := by
  cases s with
  | invoke fn args =>
    by_cases hfp : fn = `T.put_block
    · exact absurd (by subst hfp; rfl) (hp args)
    · by_cases hfg : fn = `T.get_block
      · exact absurd (by subst hfg; rfl) (hg args)
      · simp [siteWithBlockTransfer]
  | _ => rfl

/-- Local prefix before the first `siteWithBlockTransfer` communication site. -/
def codeWithBlockTransfer (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithBlockTransfer p.signals s

/-- Remainder starting at the first `siteWithBlockTransfer` communication site. -/
def restWithBlockTransfer (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithBlockTransfer p.signals s

/-- A local prefix cannot hide a `siteWithBlockTransfer` site inside local control flow. -/
def prefixWithBlockTransfer (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithBlockTransfer p.signals) p.codeWithBlockTransfer then
    .error "nested communication site inside local control flow"
  else .ok p.codeWithBlockTransfer

/-- Local segment effect using `prefixWithBlockTransfer`. -/
noncomputable def effectWithBlockTransfer (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match p.prefixWithBlockTransfer with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

/-- Post-segment frame using `effectWithBlockTransfer`. -/
noncomputable def afterWithBlockTransfer (ctx : Worker) (p : Cursor) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String Expr.Frame :=
  (p.effectWithBlockTransfer ctx lib).run (p.frame σ)

/-- `Cursor.cutAfter` using `restWithBlockTransfer` and `Cursor.resolveCutWithBlockTransfer`. -/
noncomputable def cutAfterWithBlockTransfer (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.restWithBlockTransfer with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithBlockTransfer s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- Resolving a cut reads no memory. -/
theorem cutAfterWithBlockTransfer_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfterWithBlockTransfer ctx layout { f with memory := σ } =
      p.cutAfterWithBlockTransfer ctx layout f := rfl

/-- Checked local effect using `effectWithBlockTransfer` and `cutAfterWithBlockTransfer`. -/
noncomputable def checkedEffectWithBlockTransfer (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effectWithBlockTransfer ctx lib)
    (Fx.cond (p.cutAfterWithBlockTransfer ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

/-- Cursor `AgentProgram` supporting both `T.put_block` and `T.get_block` alongside every
`Cursor.resolveCut` site. -/
noncomputable def programWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p =>
      (p.checkedEffectWithBlockTransfer ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>=
      p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish

end VeriTile.TileLang.Scale.Cursor

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Blocked agent program used for non-participating or mismatched actors. -/
def blockedBlockTransfer (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- `Nested.check` for `Cursor.cutAfterWithBlockTransfer`. -/
noncomputable def checkWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfterWithBlockTransfer ctx layout f

/-- `Nested.flat` for `checkedEffectWithBlockTransfer` and `restWithBlockTransfer`. -/
noncomputable def flatWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.restWithBlockTransfer) <$> (p.checkedEffectWithBlockTransfer ctx layout lib).run f,
    (p.checkedEffectWithBlockTransfer ctx layout lib).reads,
    (p.checkedEffectWithBlockTransfer ctx layout lib).writes⟩

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Nested.plain` using `Cursor.siteWithBlockTransfer`. -/
noncomputable def plainWithBlockTransfer (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Cursor.siteWithBlockTransfer signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (Cursor.siteWithBlockTransfer signals) s then .fail loopRefusal
  else .seq (stmtFx ctx s lib) K

mutual
/-- `Nested.walkS` using `Cursor.siteWithBlockTransfer`. -/
noncomputable def walkSWithBlockTransfer : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.siteWithBlockTransfer signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (Cursor.siteWithBlockTransfer signals) yes ||
        Macro.anyNestedList (Cursor.siteWithBlockTransfer signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithBlockTransfer yes after K lib
        | .boolean Bool.false => walkLWithBlockTransfer no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithBlockTransfer ctx signals chk s after K lib

/-- `Nested.walkL` using `Cursor.siteWithBlockTransfer`. -/
noncomputable def walkLWithBlockTransfer : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithBlockTransfer s (ss ++ after) (walkLWithBlockTransfer ss after K lib) lib
end

end

/-- `Nested.walk` recognizing both `T.put_block` and `T.get_block` inside local branches. -/
noncomputable def walkWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) p.todo []
        (.leaf (checkWithBlockTransfer ctx layout p []) []) lib)
  else flatWithBlockTransfer ctx layout p lib

/-- `Nested.program` supporting branch-nested `T.put_block` and `T.get_block`. -/
noncomputable def programWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p =>
      (walkWithBlockTransfer ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish

/-- `Nested.threadLaunch` with `Nested.programWithBlockTransfer`. -/
noncomputable def threadLaunchWithBlockTransfer (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithBlockTransfer a.worker a.signalRegion (lib a)
        else blockedBlockTransfer actor
      | none => blockedBlockTransfer actor }

end VeriTile.TileLang.Scale.Nested

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Blocked agent program used for non-participating or mismatched actors. -/
def blockedBlockTransfer (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Map a continuation transformer over `Next` without importing any private helper. -/
private def mapNextBT {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

private theorem mem_of_dropWhile_eq_cons_bt {α : Type} {p : α → Bool} {l : List α}
    {t : α} {S : List α} (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

private theorem sizeOf_append_right_bt {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem takeWhile_all_bt (p : Statement → Bool) :
    ∀ l : List Statement, (l.takeWhile p).all p = Bool.true
  | [] => rfl
  | s :: ss => by
    cases h : p s
    · simp [List.takeWhile, h]
    · simp [List.takeWhile, h, takeWhile_all_bt p ss]

/-- `Unroll.unitHead?` using `Cursor.siteWithBlockTransfer`. -/
def unitHeadWithBlockTransfer? (signals : List Name) :
    Statement → Option (Name × Nat × List Statement × Statement × List Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body =>
    match hdrop : body.dropWhile replayable with
    | t :: S =>
      if w == v + 1 && v + 1 < 2^31 &&
          ((Cursor.siteWithBlockTransfer signals t && (Macro.rebinds t).isEmpty) ||
           (unitHeadWithBlockTransfer? signals t).isSome) then
        some (i, v, body.takeWhile replayable, t, S)
      else none
    | [] => none
  | _ => none
termination_by s => sizeOf s
decreasing_by
  have hlt := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_bt hdrop)
  simp only [Statement.loop.sizeOf_spec]
  omega

/-- Where the `Unroll` walk stops: a `siteWithBlockTransfer` site or a unit iteration around one. -/
def stopWithBlockTransfer (signals : List Name) (s : Statement) : Bool :=
  Cursor.siteWithBlockTransfer signals s || (unitHeadWithBlockTransfer? signals s).isSome

theorem unitHeadWithBlockTransfer_spec {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : unitHeadWithBlockTransfer? signals s = some (i, v, Rb, t, S)) :
    s = unit i v (Rb ++ t :: S) ∧ Rb.all replayable = Bool.true ∧ v + 1 < 2^31 := by
  unfold unitHeadWithBlockTransfer? at h
  split at h
  · rename_i i' v' w body
    split at h
    · rename_i t' S' hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨hw, hv⟩, -⟩ := hc
        cases h
        refine ⟨?_, takeWhile_all_bt _ _, hv⟩
        rw [← hd, List.takeWhile_append_dropWhile, hw]
        rfl
      · cases h
    · cases h
  · cases h

theorem unitHeadWithBlockTransfer_site {signals : List Name} {s : Statement}
    (h : Cursor.siteWithBlockTransfer signals s = Bool.true) :
    unitHeadWithBlockTransfer? signals s = none := by
  cases s
  case loop => simp [Cursor.siteWithBlockTransfer, Cursor.site] at h
  all_goals simp [unitHeadWithBlockTransfer?]

/-- `Unroll.dynamicCells?` using `stopWithBlockTransfer`. -/
def dynamicCellsWithBlockTransfer? (cells signals : List Name) :
    Statement → Option (LoopForm × Name × List Statement)
  | s@(.loop _ _ _ body) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Macro.anyNestedList (stopWithBlockTransfer signals) body && headerAdmitted cells l body &&
            constantStep r.step
        then some (l, r.binder, body) else none
      | _, _ => none
    | .error _ => none
  | _ => none

/-- Whether `s` is a loop whose body contains a `T.put_block` or `T.get_block` anywhere inside it. -/
def hasLoopBlockTransfer : Statement → Bool
  | .loop _ _ _ body =>
    Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) body
  | _ => Bool.false

/-- Leave the scope of iteration `v` after a cut resolved in `g` (`Rb` rebuilds `g` from
`enter f i v`). Agrees with `exitAt` whenever `c.names = g.names`. Deliberately widens DL-123
(`exitAt`) for `PutCut.reserved` progress names only (preserving all non-reserved bindings
unchanged) so multi-step `T.put_block` / `T.get_block` cuts can carry their progress bindings
across a unit-iteration boundary. Note: there is no `exit_run` counterpart for the widened
`PutCut.reserved` branch. -/
noncomputable def exitAtWithBlockTransfer (f g : Expr.Frame) (i : Name) (v : Nat)
    (Rb ss : List Statement) (c : Cursor) : Except String Cursor :=
  if c.names = g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats then
    .ok { exitTo f i v ss c with todo := unit i v (Rb ++ c.todo) :: ss }
  else if PutCut.clear c.names = PutCut.clear g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats then
    .ok { exitTo f i v ss c with
      names := c.names.filter (fun kv => PutCut.reserved kv.1) ++ PutCut.clear f.names,
      todo := unit i v (Rb ++ c.todo) :: ss }
  else .error scopeRefusal

/-- `Unroll.cutIn` using `unitHeadWithBlockTransfer?`, `Cursor.resolveCutWithBlockTransfer`, and
`Cursor.cutAfterWithBlockTransfer`. When the unit iteration encloses a `T.put_block` or
`T.get_block`, uses `exitAtWithBlockTransfer` so multi-step element transfers preserve and clear
their `PutCut.reserved` progress bindings across loop-body cuts; otherwise uses `exitAt`. -/
noncomputable def cutInWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, _htodo : p.todo with
  | none, s :: ss => match _hu : unitHeadWithBlockTransfer? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g =>
            let exitFn :=
              if hasLoopBlockTransfer s then exitAtWithBlockTransfer f g i v Rb ss
              else exitAt f g i v Rb ss
            mapNextBT (fun c => c >>= exitFn) <$>
            if (unitHeadWithBlockTransfer? p.signals t).isSome then
              cutInWithBlockTransfer ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              (Cursor.start g S p.signals).resolveCutWithBlockTransfer t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWithBlockTransfer ctx layout f
  | _, _ => p.cutAfterWithBlockTransfer ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHeadWithBlockTransfer_spec _hu).1
  have hle := sizeOf_append_right_bt Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [_htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

/-- `Unroll.check` for `cutInWithBlockTransfer`. -/
noncomputable def checkWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithBlockTransfer ctx layout (Nested.resume p r) f

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Unroll.iterCont` using `Cursor.siteWithBlockTransfer` and `unitHeadWithBlockTransfer?`. -/
noncomputable def iterContWithBlockTransfer (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (Cursor.siteWithBlockTransfer signals t && (Macro.rebinds t).isEmpty) ||
        (unitHeadWithBlockTransfer? signals t).isSome then
      .cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- `Unroll.dynK` using `iterContWithBlockTransfer`. -/
noncomputable def dynKWithBlockTransfer (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs =>
    scopeW i v Wb (iterContWithBlockTransfer ctx signals chk i v (units i B vs ++ after)
      (dynKWithBlockTransfer i B Wb after K vs))

/-- `Unroll.plain` using `stopWithBlockTransfer` and `dynamicCellsWithBlockTransfer?`. -/
noncomputable def plainWithBlockTransfer (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library) (Wb : Walk) : Walk :=
  if stopWithBlockTransfer signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCellsWithBlockTransfer? (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) =>
      .cond (dynPlan l i) (planReads · l) (dynKWithBlockTransfer ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stopWithBlockTransfer signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Unroll.walkS` using `stopWithBlockTransfer`. -/
noncomputable def walkSWithBlockTransfer : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stopWithBlockTransfer signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stopWithBlockTransfer signals) yes ||
        Macro.anyNestedList (stopWithBlockTransfer signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithBlockTransfer yes after K lib
        | .boolean Bool.false => walkLWithBlockTransfer no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plainWithBlockTransfer ctx signals chk s after K lib
      (walkLWithBlockTransfer body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithBlockTransfer ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- `Unroll.walkL` using `stopWithBlockTransfer`. -/
noncomputable def walkLWithBlockTransfer : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithBlockTransfer s (ss ++ after) (walkLWithBlockTransfer ss after K lib) lib
end

end

/-- `Unroll.walk` supporting both `T.put_block` and `T.get_block` inside local branches and
`T.serial` loops. -/
noncomputable def walkWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) p.todo []
        (.leaf (checkWithBlockTransfer ctx layout p []) []) lib)
  else Nested.flatWithBlockTransfer ctx layout p lib

/-- `Unroll.program` supporting both `T.put_block` and `T.get_block` inside local branches and
`T.serial` loops. -/
noncomputable def programWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p =>
      (walkWithBlockTransfer ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

/-- `Unroll.threadLaunch` with `Unroll.programWithBlockTransfer`. -/
noncomputable def threadLaunchWithBlockTransfer (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithBlockTransfer a.worker a.signalRegion
        else blockedBlockTransfer actor
      | none => blockedBlockTransfer actor }

/-- `Unroll.threadLaunchLib` with `Unroll.programWithBlockTransfer`. -/
noncomputable def threadLaunchLibWithBlockTransfer (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithBlockTransfer a.worker a.signalRegion (lib a)
        else blockedBlockTransfer actor
      | none => blockedBlockTransfer actor }

end VeriTile.TileLang.Scale.Unroll

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- `Nested.threadLaunchAt` with `Unroll.threadLaunchLibWithBlockTransfer`. -/
noncomputable def threadLaunchAtWithBlockTransfer (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLibWithBlockTransfer env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

end VeriTile.TileLang.Scale.Nested
