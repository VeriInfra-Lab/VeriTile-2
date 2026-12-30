import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Additive cut arm and site-aware `Cursor`, `Nested`, and `Unroll`
wrappers for TileScale `T.fence_sys()` and `T.fence_gpu()`, leaving `Cursor.lean`,
`CursorNested.lean`, `CursorLoop.lean`, `NestedLaunchAt.lean`, and every frozen definition
untouched.

In `VeriTile.Dist.Event.Instances` (`Rows.TileScale.«fence_sys»` and `Rows.TileScale.«fence_gpu»`,
PrimitiveSources.md §5.5), both `T.fence_sys()` and `T.fence_gpu()` instantiate under W6 to the
plain fence event `.fence .plain` (system or GPU scope stated in the source API, no memory order
granted, hence no standalone `SyncEdge` on either side).

- **Row & Event Lowering** (`FenceSysCut.rowOf?`, `FenceSysCut.fenceEvent`, `fenceEvent_sys_eq`,
  `fenceEvent_gpu_eq`, `fenceEvent_nonempty_args_error`, `plainFence_no_syncEdge`): refuses any
  positional or keyword argument fail-closed, reads `.fence .plain` directly from
  `row.instantiate`, and proves W6 no-`SyncEdge` on both sides.
- **Cursor Layer** (`Cursor.siteWithFenceSys`, `Cursor.resolveFenceSys`,
  `Cursor.resolveCutWithFenceSys`, `Cursor.codeWithFenceSys`, `Cursor.restWithFenceSys`,
  `Cursor.localPrefixWithFenceSys`, `Cursor.effectWithFenceSys`, `Cursor.cutAfterWithFenceSys`,
  `Cursor.checkedEffectWithFenceSys`, `Cursor.programWithFenceSys`): preserves all cursor fields
  unchanged across the fence cut for any issuing agent `a`, emits a singleton `CASGroup` with
  no `SyncEdge`, satisfies `KeepsSignals`, `ReadFree`, `Expr.Scoped`, `FootprintSound`, and
  frame determinism (`programWithFenceSys_frame`).
- **Nested & Unroll Layers** (`Nested.walkWithFenceSys`, `Nested.programWithFenceSys`,
  `Nested.threadLaunchWithFenceSys`, `Nested.threadLaunchAtWithFenceSys`,
  `Unroll.unitHeadWithFenceSys?`, `Unroll.stopWithFenceSys`, `Unroll.cutInWithFenceSys`,
  `Unroll.walkWithFenceSys`, `Unroll.programWithFenceSys`, `Unroll.threadLaunchWithFenceSys`,
  `Unroll.threadLaunchLibWithFenceSys`): full `FootprintSound` and launch theorems.
- **Exact Frozen Agreement** (`Cursor.programWithFenceSys_eq_program`,
  `Nested.programWithFenceSys_eq_program`, `Unroll.programWithFenceSys_eq_program`): whenever
  `FenceSysCut.noFenceList p.todo` holds (no `T.fence_sys` or `T.fence_gpu` anywhere in `p.todo`,
  with no extra loop-exclusion hypothesis), every layer agrees identically with the frozen
  `Cursor.program`, `Nested.program`, and `Unroll.program`. -/

namespace VeriTile.TileLang.Scale.FenceSysCut
open Lean VeriTile.Dist

/-- Signed §5.5 primitive row for `T.fence_sys` and `T.fence_gpu`. -/
def rowOf? : Name → Option Primitive.Row
  | `T.fence_sys => some Primitive.Rows.TileScale.«fence_sys»
  | `T.fence_gpu => some Primitive.Rows.TileScale.«fence_gpu»
  | _ => none

/-- Instantiation argument record for a standalone fence row issued by `a`. -/
def rowArgs (a : Agent) : Primitive.Args :=
  { issuer := a
    cells := []
    src := []
    dst := []
    word := ⟨.global a.rankOf, ⟨""⟩, 0⟩ }

/-- Resolve a `T.fence_sys()` or `T.fence_gpu()` call to its §5.5 event via `row.instantiate`.
Any positional or keyword argument is refused fail-closed. -/
def fenceEvent (fn : Name) (a : Agent) (args : List Argument) : Except String Event := do
  let some row := rowOf? fn | throw "unsupported fence primitive"
  unless args.isEmpty do throw (row.sourceName ++ " takes no arguments")
  match row.instantiate (rowArgs a) with
  | some (.events [ev]) => return ev
  | _ => throw ("unexpected " ++ row.sourceName ++ " row instance")

mutual
/-- `s` contains no `T.fence_sys` or `T.fence_gpu` invocation anywhere in its AST. -/
def noFenceStmt : Statement → Prop
  | .invoke fn _ => fn ≠ `T.fence_sys ∧ fn ≠ `T.fence_gpu
  | .branch _ yes no => noFenceList yes ∧ noFenceList no
  | .loop _ _ _ body => noFenceList body
  | .whileLoop _ body => noFenceList body
  | .role _ body => noFenceList body
  | .kernel _ _ body => noFenceList body
  | _ => True

/-- `ss` contains no `T.fence_sys` or `T.fence_gpu` invocation anywhere in its AST. -/
def noFenceList : List Statement → Prop
  | [] => True
  | s :: ss => noFenceStmt s ∧ noFenceList ss
end

theorem rowOf_fence_sys : rowOf? `T.fence_sys = some Primitive.Rows.TileScale.«fence_sys» := rfl

theorem rowOf_fence_gpu : rowOf? `T.fence_gpu = some Primitive.Rows.TileScale.«fence_gpu» := rfl

/-- `T.fence_sys()` lowers directly through `Rows.TileScale.«fence_sys»` to `.fence .plain`. -/
theorem fenceEvent_sys_eq (a : Agent) :
    fenceEvent `T.fence_sys a [] = .ok (.fence .plain) := rfl

/-- `T.fence_gpu()` lowers directly through `Rows.TileScale.«fence_gpu»` to `.fence .plain`. -/
theorem fenceEvent_gpu_eq (a : Agent) :
    fenceEvent `T.fence_gpu a [] = .ok (.fence .plain) := rfl

/-- `T.fence_sys` refuses any nonempty argument list with an exact error message. -/
theorem fenceEvent_sys_nonempty_error (a : Agent) (arg : Argument) (rest : List Argument) :
    fenceEvent `T.fence_sys a (arg :: rest) = .error "fence_sys takes no arguments" := rfl

/-- `T.fence_gpu` refuses any nonempty argument list with an exact error message. -/
theorem fenceEvent_gpu_nonempty_error (a : Agent) (arg : Argument) (rest : List Argument) :
    fenceEvent `T.fence_gpu a (arg :: rest) = .error "fence_gpu takes no arguments" := rfl

/-- Any nonempty argument list is refused by `fenceEvent`. -/
theorem fenceEvent_nonempty_args_error (fn : Name) (a : Agent) (arg : Argument)
    (rest : List Argument) :
    ∃ msg, fenceEvent fn a (arg :: rest) = .error msg := by
  unfold fenceEvent
  cases rowOf? fn with
  | none => exact ⟨"unsupported fence primitive", rfl⟩
  | some row => exact ⟨row.sourceName ++ " takes no arguments", rfl⟩

/-- Characterization of every admitted `fenceEvent` call. -/
theorem fenceEvent_spec {fn : Name} {a : Agent} {args : List Argument} {ev : Event}
    (h : fenceEvent fn a args = .ok ev) :
    (fn = `T.fence_sys ∨ fn = `T.fence_gpu) ∧ args = [] ∧ ev = .fence .plain := by
  unfold fenceEvent at h
  cases hrow : rowOf? fn with
  | none => simp [hrow] at h
  | some row =>
    have hfn : (fn = `T.fence_sys ∧ row = Primitive.Rows.TileScale.«fence_sys») ∨
        (fn = `T.fence_gpu ∧ row = Primitive.Rows.TileScale.«fence_gpu») := by
      unfold rowOf? at hrow
      split at hrow
      · cases hrow; exact .inl ⟨rfl, rfl⟩
      · cases hrow; exact .inr ⟨rfl, rfl⟩
      · cases hrow
    cases args with
    | cons arg rest => simp [hrow, bind, Except.bind] at h
    | nil =>
      rcases hfn with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · simp [hrow, Primitive.Rows.TileScale.«fence_sys», Primitive.Row.instantiate] at h
        cases h; exact ⟨.inl rfl, rfl, rfl⟩
      · simp [hrow, Primitive.Rows.TileScale.«fence_gpu», Primitive.Row.instantiate] at h
        cases h; exact ⟨.inr rfl, rfl, rfl⟩

/-- **W6 No-SyncEdge (source).** `.fence .plain` cannot start any `Dist.SyncEdge`. -/
theorem plainFence_no_syncEdge_left (reach : ShmemReach) (p : Addr) (a : Agent)
    (e₂ : Agent × Event) :
    ¬ Dist.SyncEdge reach p (a, .fence .plain) e₂ := by
  rintro ⟨_, _, _, hr, _, _⟩
  simp [Event.releaseOf?] at hr

/-- **W6 No-SyncEdge (target).** `.fence .plain` cannot end any `Dist.SyncEdge`. -/
theorem plainFence_no_syncEdge_right (reach : ShmemReach) (p : Addr) (a : Agent)
    (e₁ : Agent × Event) :
    ¬ Dist.SyncEdge reach p e₁ (a, .fence .plain) := by
  rintro ⟨_, _, _, _, ha, _⟩
  simp [Event.acquireOf?] at ha

/-- **W6 No-SyncEdge (both sides).** `.fence .plain` neither starts nor ends a `Dist.SyncEdge`. -/
theorem plainFence_no_syncEdge (reach : ShmemReach) (p : Addr) (a : Agent)
    (other : Agent × Event) :
    ¬ Dist.SyncEdge reach p (a, .fence .plain) other ∧
    ¬ Dist.SyncEdge reach p other (a, .fence .plain) :=
  ⟨plainFence_no_syncEdge_left reach p a other, plainFence_no_syncEdge_right reach p a other⟩

theorem noFenceList_append {xs ys : List Statement} (hx : noFenceList xs) (hy : noFenceList ys) :
    noFenceList (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons s ss ih => exact ⟨hx.1, ih hx.2⟩

theorem noFenceList_of_append {xs ys : List Statement} (h : noFenceList (xs ++ ys)) :
    noFenceList xs ∧ noFenceList ys := by
  induction xs with
  | nil => exact ⟨trivial, h⟩
  | cons s ss ih =>
    have ⟨hss, hys⟩ := ih h.2
    exact ⟨⟨h.1, hss⟩, hys⟩

theorem noFenceStmt_of_mem {ss : List Statement} {s : Statement}
    (h : noFenceList ss) (hm : s ∈ ss) : noFenceStmt s := by
  induction ss with
  | nil => cases hm
  | cons x xs ih =>
    rcases List.mem_cons.mp hm with rfl | hmem
    · exact h.1
    · exact ih h.2 hmem

theorem noFenceList_takeWhile {p : Statement → Bool} {ss : List Statement}
    (h : noFenceList ss) : noFenceList (ss.takeWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.takeWhile_cons_of_pos hx]; exact ⟨h.1, ih h.2⟩
    · rw [List.takeWhile_cons_of_neg hx]; trivial

theorem noFenceList_dropWhile {p : Statement → Bool} {ss : List Statement}
    (h : noFenceList ss) : noFenceList (ss.dropWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.dropWhile_cons_of_pos hx]; exact ih h.2
    · rw [List.dropWhile_cons_of_neg hx]; exact h

end VeriTile.TileLang.Scale.FenceSysCut

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Additive site classifier extending frozen `Cursor.site` with `T.fence_sys` and `T.fence_gpu`. -/
def siteWithFenceSys (signals : List Name) : Statement → Bool
  | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _ => Bool.true
  | s => site signals s

theorem siteWithFenceSys_fence_sys (signals : List Name) (args : List Argument) :
    siteWithFenceSys signals (.invoke `T.fence_sys args) = Bool.true := rfl

theorem siteWithFenceSys_fence_gpu (signals : List Name) (args : List Argument) :
    siteWithFenceSys signals (.invoke `T.fence_gpu args) = Bool.true := rfl

theorem siteWithFenceSys_other (signals : List Name) (s : Statement)
    (hsys : ∀ args, s ≠ .invoke `T.fence_sys args)
    (hgpu : ∀ args, s ≠ .invoke `T.fence_gpu args) :
    siteWithFenceSys signals s = site signals s := by
  cases s with
  | invoke fn args =>
    by_cases hs : fn = `T.fence_sys
    · exact absurd (by subst hs; rfl) (hsys args)
    · by_cases hg : fn = `T.fence_gpu
      · exact absurd (by subst hg; rfl) (hgpu args)
      · unfold siteWithFenceSys; simp
  | _ => rfl

theorem siteWithFenceSys_eq_site (signals : List Name) {s : Statement}
    (h : FenceSysCut.noFenceStmt s) :
    siteWithFenceSys signals s = site signals s :=
  siteWithFenceSys_other signals s
    (fun _ heq => by subst heq; exact h.1 rfl)
    (fun _ heq => by subst heq; exact h.2 rfl)

/-- Local prefix before the first `siteWithFenceSys` communication site. -/
def codeWithFenceSys (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithFenceSys p.signals s

/-- Remainder starting at the first `siteWithFenceSys` communication site. -/
def restWithFenceSys (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithFenceSys p.signals s

/-- A local prefix cannot hide a `siteWithFenceSys` site inside local control flow. -/
def localPrefixWithFenceSys (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithFenceSys p.signals) p.codeWithFenceSys then
    .error "nested communication site inside local control flow"
  else .ok p.codeWithFenceSys

/-- Local segment effect using `localPrefixWithFenceSys`. -/
noncomputable def effectWithFenceSys (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match p.localPrefixWithFenceSys with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

/-- Post-segment frame using `effectWithFenceSys`. -/
noncomputable def afterWithFenceSys (ctx : Worker) (p : Cursor) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String Expr.Frame :=
  (p.effectWithFenceSys ctx lib).run (p.frame σ)

/-- Resolve `T.fence_sys()` or `T.fence_gpu()` issued by agent `a` (thread, group, CTA, or rank).
Emits a singleton `.fence .plain` event with no value and resumes identically at `q`. -/
def resolveFenceSys (q : Cursor) (fn : Name) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let ev ← FenceSysCut.fenceEvent fn a args
  return .emitGroup ⟨a, ev, .noValue⟩ [] fun _ => .ok q

/-- Additive cut resolver extending untouched `Cursor.resolveCut` with `T.fence_sys` and
`T.fence_gpu`. Every other statement delegates directly to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithFenceSys (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.fence_sys args => q.resolveFenceSys `T.fence_sys a args
  | .invoke `T.fence_gpu args => q.resolveFenceSys `T.fence_gpu a args
  | _ => q.resolveCut s a layout

theorem resolveCutWithFenceSys_fence_sys (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithFenceSys (.invoke `T.fence_sys args) a layout =
      q.resolveFenceSys `T.fence_sys a args := rfl

theorem resolveCutWithFenceSys_fence_gpu (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithFenceSys (.invoke `T.fence_gpu args) a layout =
      q.resolveFenceSys `T.fence_gpu a args := rfl

theorem resolveCutWithFenceSys_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hsys : ∀ args, s ≠ .invoke `T.fence_sys args)
    (hgpu : ∀ args, s ≠ .invoke `T.fence_gpu args) :
    q.resolveCutWithFenceSys s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hs : fn = `T.fence_sys
    · exact absurd (by subst hs; rfl) (hsys args)
    · by_cases hg : fn = `T.fence_gpu
      · exact absurd (by subst hg; rfl) (hgpu args)
      · unfold resolveCutWithFenceSys; simp
  | _ => rfl

theorem resolveCutWithFenceSys_eq_resolveCut (q : Cursor) {s : Statement} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : FenceSysCut.noFenceStmt s) :
    q.resolveCutWithFenceSys s a layout = q.resolveCut s a layout :=
  q.resolveCutWithFenceSys_other s a layout
    (fun _ heq => by subst heq; exact h.1 rfl)
    (fun _ heq => by subst heq; exact h.2 rfl)

/-- `Cursor.cutAfter` using `restWithFenceSys` and `resolveCutWithFenceSys`. -/
noncomputable def cutAfterWithFenceSys (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.restWithFenceSys with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithFenceSys s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- Resolving a cut reads no memory. -/
theorem cutAfterWithFenceSys_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfterWithFenceSys ctx layout { f with memory := σ } =
      p.cutAfterWithFenceSys ctx layout f := rfl

/-- Checked local effect using `effectWithFenceSys` and `cutAfterWithFenceSys`. -/
noncomputable def checkedEffectWithFenceSys (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effectWithFenceSys ctx lib)
    (Fx.cond (p.cutAfterWithFenceSys ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

/-- Cursor `AgentProgram` supporting `T.fence_sys` and `T.fence_gpu` alongside every
`Cursor.resolveCut` site. -/
noncomputable def programWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (p.checkedEffectWithFenceSys ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (p.effectWithFenceSys ctx lib).run (p.frame σ) >>=
      p.cutAfterWithFenceSys ctx layout).toOption.getD .finish

/-! ### `Cursor` Metatheorems -/

/-- Exact characterization of an admitted `resolveFenceSys` cut. -/
theorem resolveFenceSys_spec {q : Cursor} {fn : Name} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveFenceSys fn a args = .ok n) :
    (fn = `T.fence_sys ∨ fn = `T.fence_gpu) ∧ args = [] ∧
      n = .emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q := by
  unfold resolveFenceSys at h
  obtain ⟨ev, hev, hret⟩ := Expr.bind_ok h
  obtain ⟨hfn, hargs, rfl⟩ := FenceSysCut.fenceEvent_spec hev
  cases hret
  exact ⟨hfn, hargs, rfl⟩

/-- **W6 No-SyncEdge & `CASGroup`, `resolveFenceSys`.** Every emitted group is a singleton
`tail = []` satisfying `Dist.CASGroup`, issued by `a`, with event `.fence .plain` forming no
`Dist.SyncEdge` on either side. -/
theorem resolveFenceSys_no_syncEdge {q : Cursor} {fn : Name} {a : Agent} {args : List Argument}
    {hd : Emission} {tail : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveFenceSys fn a args = .ok (.emitGroup hd tail cont)) :
    tail = [] ∧ Dist.CASGroup hd tail ∧ hd = ⟨a, .fence .plain, .noValue⟩ ∧
      ∀ reach p other,
        ¬ Dist.SyncEdge reach p (hd.actor, hd.event) other ∧
        ¬ Dist.SyncEdge reach p other (hd.actor, hd.event) := by
  obtain ⟨-, -, heq⟩ := resolveFenceSys_spec h
  cases heq
  exact ⟨rfl, Or.inl rfl, rfl, fun reach p other =>
    FenceSysCut.plainFence_no_syncEdge reach p a other⟩

/-- **KeepsSignals, `fence_sys` / `fence_gpu`.** Every continuation keeps all signals, lexical
bindings, and cursor fields untouched (`q' = q`). -/
theorem resolveFenceSys_keeps {q : Cursor} {fn : Name} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveFenceSys fn a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ q' = q) n := by
  obtain ⟨-, -, rfl⟩ := resolveFenceSys_spec h
  intro _ x hx
  cases hx
  exact ⟨⟨rfl, rfl, rfl⟩, rfl⟩

/-- **ReadFree, `fence_sys` / `fence_gpu`.** Continuation runs the trailing statements `q.todo`. -/
theorem resolveFenceSys_readFree {ctx : Context} {q : Cursor} {s : Statement} {fn : Name}
    {a : Agent} {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo))
    (h : q.resolveFenceSys fn a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨-, -, rfl⟩ := resolveFenceSys_spec h
  intro _ x hx
  cases hx
  exact hrf.tail

/-- **Scoped, `fence_sys` / `fence_gpu`.** Continuation preserves `Expr.Scoped a`. -/
theorem resolveFenceSys_scoped {q : Cursor} {fn : Name} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolveFenceSys fn a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨-, -, rfl⟩ := resolveFenceSys_spec h
  intro _ x hx
  cases hx
  exact hs

/-- **SoundAt, `effectWithFenceSys`.** -/
theorem effectWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor) :
    (p.effectWithFenceSys ctx lib).Sound ctx := by
  unfold effectWithFenceSys
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- **SoundAt, `checkedEffectWithFenceSys`.** -/
theorem checkedEffectWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffectWithFenceSys ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effectWithFenceSys_sound_lib hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- **SoundAt / FootprintSound, `Cursor.programWithFenceSys` (arbitrary library).** -/
theorem programWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithFenceSys ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithFenceSys]
  | ok p => exact (p.checkedEffectWithFenceSys_sound_lib hk ha layout).segment _ (hs p rfl)

/-- **SoundAt / FootprintSound, `Cursor.programWithFenceSys` (default library).** -/
theorem programWithFenceSys_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithFenceSys ctx layout).segment pc).FootprintSound :=
  programWithFenceSys_sound_lib (contractsSoundAt_libraryAt ctx) ha layout pc hs

/-- **Run, `Cursor.programWithFenceSys`.** -/
theorem programWithFenceSys_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithFenceSys ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (p.effectWithFenceSys ctx lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      p.cutAfterWithFenceSys ctx layout f = .ok ((programWithFenceSys ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffectWithFenceSys ctx layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hc : (p.checkedEffectWithFenceSys ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show p.cutAfterWithFenceSys ctx layout x = Except.ok
        (((p.effectWithFenceSys ctx lib).run (p.frame σ) >>=
          p.cutAfterWithFenceSys ctx layout).toOption.getD .finish)
      rw [hx]
      show p.cutAfterWithFenceSys ctx layout x =
        Except.ok ((p.cutAfterWithFenceSys ctx layout x).toOption.getD .finish)
      rw [he]; rfl

/-- **Frame, `Cursor.programWithFenceSys`.** A step of `programWithFenceSys` modifies no cell
outside its write footprint, and agreement on its read footprint and agent-local state yields
the exact same next cut and matching written cells. -/
theorem programWithFenceSys_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithFenceSys ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((programWithFenceSys ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((programWithFenceSys ctx layout lib).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (∃ τ', ((programWithFenceSys ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
      DistState.AgreesOn (((programWithFenceSys ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
      DistState.SameLocal ctx.agent τ τ') ∧
    (programWithFenceSys ctx layout lib).next (.ok p) σ' =
      (programWithFenceSys ctx layout lib).next (.ok p) σ := by
  have hsound := programWithFenceSys_sound_lib hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have heff := p.checkedEffectWithFenceSys_sound_lib hk ha layout
  obtain ⟨p', f, hp', hf, hmem, hcut⟩ := programWithFenceSys_run hrun
  cases hp'
  have hchk : (p.checkedEffectWithFenceSys ctx layout lib).run (p.frame σ) = .ok f := by
    show (p.effectWithFenceSys ctx lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (p.cutAfterWithFenceSys ctx layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet⟩ := heff.determine (p.frame σ) σ' hag hl
  obtain ⟨υ, hυ, hagree, hloc⟩ := hdet f hchk
  have hrun' : ((programWithFenceSys ctx layout lib).segment (.ok p)).run σ' = some υ := by
    change ((p.checkedEffectWithFenceSys ctx layout lib).run (p.frame σ')).toOption.map (·.memory) =
      some υ
    have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
    rw [hfr] at hυ
    rw [hυ]; rfl
  refine ⟨fun addr haddr => hsound.frame σ τ hrun addr haddr,
    ⟨υ, hrun', by rw [← hmem]; exact hagree, by rw [← hmem]; exact hloc⟩, ?_⟩
  have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  show (((p.effectWithFenceSys ctx lib).run (p.frame σ') >>=
      p.cutAfterWithFenceSys ctx layout).toOption.getD .finish) =
    (((p.effectWithFenceSys ctx lib).run (p.frame σ) >>=
      p.cutAfterWithFenceSys ctx layout).toOption.getD .finish)
  rw [hx', hf]
  rfl

/-! ### `Cursor` Frozen Agreement -/

private theorem takeWhile_congr_fs {p q : Statement → Bool} :
    ∀ {ss : List Statement}, (∀ s ∈ ss, p s = q s) → ss.takeWhile p = ss.takeWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := h s (List.mem_cons_self ..)
    have hss : ∀ x ∈ ss, p x = q x := fun x hx => h x (List.mem_cons_of_mem _ hx)
    simp only [List.takeWhile, hs]
    cases q s
    · rfl
    · exact congrArg (s :: ·) (takeWhile_congr_fs hss)

private theorem dropWhile_congr_fs {p q : Statement → Bool} :
    ∀ {ss : List Statement}, (∀ s ∈ ss, p s = q s) → ss.dropWhile p = ss.dropWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := h s (List.mem_cons_self ..)
    have hss : ∀ x ∈ ss, p x = q x := fun x hx => h x (List.mem_cons_of_mem _ hx)
    simp only [List.dropWhile, hs]
    cases q s
    · rfl
    · exact dropWhile_congr_fs hss

mutual
theorem anyNested_congr_fs {p q : Statement → Bool}
    (hpq : ∀ s, FenceSysCut.noFenceStmt s → p s = q s) :
    ∀ {s : Statement}, FenceSysCut.noFenceStmt s → Macro.anyNested p s = Macro.anyNested q s
  | .branch c yes no, ⟨hy, hn⟩ => by
    simp only [Macro.anyNested, hpq (.branch c yes no) ⟨hy, hn⟩,
      anyNestedList_congr_fs hpq hy, anyNestedList_congr_fs hpq hn]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, hpq (.loop bs it args body) h, anyNestedList_congr_fs hpq h]
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, hpq (.kernel g bs body) h, anyNestedList_congr_fs hpq h]
  | .role n body, h => by
    simp only [Macro.anyNested, hpq (.role n body) h, anyNestedList_congr_fs hpq h]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, hpq (.whileLoop c body) h, anyNestedList_congr_fs hpq h]
  | .assign d v, h => hpq (.assign d v) h
  | .annotate n t v, h => hpq (.annotate n t v) h
  | .update d op v, h => hpq (.update d op v) h
  | .invoke fn args, h => hpq (.invoke fn args) h
  | .ret v, h => hpq (.ret v) h
  | .assertStatic c m, h => hpq (.assertStatic c m) h
  | .breakLoop, h => hpq .breakLoop h
  | .continueLoop, h => hpq .continueLoop h

theorem anyNestedList_congr_fs {p q : Statement → Bool}
    (hpq : ∀ s, FenceSysCut.noFenceStmt s → p s = q s) :
    ∀ {ss : List Statement}, FenceSysCut.noFenceList ss →
      Macro.anyNestedList p ss = Macro.anyNestedList q ss
  | [], _ => rfl
  | s :: ss, ⟨hs, hss⟩ => by
    simp only [Macro.anyNestedList, anyNested_congr_fs hpq hs, anyNestedList_congr_fs hpq hss]
end

theorem codeWithFenceSys_eq_code {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    p.codeWithFenceSys = p.code :=
  takeWhile_congr_fs fun s hm => by
    rw [siteWithFenceSys_eq_site p.signals (FenceSysCut.noFenceStmt_of_mem h hm)]

theorem restWithFenceSys_eq_rest {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    p.restWithFenceSys = p.rest :=
  dropWhile_congr_fs fun s hm => by
    rw [siteWithFenceSys_eq_site p.signals (FenceSysCut.noFenceStmt_of_mem h hm)]

theorem localPrefixWithFenceSys_eq_localPrefix {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    p.localPrefixWithFenceSys = p.localPrefix := by
  unfold localPrefixWithFenceSys localPrefix
  rw [codeWithFenceSys_eq_code h]
  have hcode : FenceSysCut.noFenceList p.code := FenceSysCut.noFenceList_takeWhile h
  rw [anyNestedList_congr_fs (fun s hs => siteWithFenceSys_eq_site p.signals hs) hcode]

theorem effectWithFenceSys_eq_effect (ctx : Worker) {p : Cursor} (lib : Ops.Library)
    (h : FenceSysCut.noFenceList p.todo) :
    p.effectWithFenceSys ctx lib = p.effect ctx lib := by
  unfold effectWithFenceSys effect
  rw [localPrefixWithFenceSys_eq_localPrefix h]; rfl

theorem cutAfterWithFenceSys_eq_cutAfter (ctx : Worker) {p : Cursor}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : FenceSysCut.noFenceList p.todo) :
    p.cutAfterWithFenceSys ctx layout f = p.cutAfter ctx layout f := by
  unfold cutAfterWithFenceSys cutAfter
  rw [restWithFenceSys_eq_rest h]
  cases p.terminal with
  | some _ =>
    cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      have hrest : FenceSysCut.noFenceList (s :: ss) := by
        rw [← hr]; exact FenceSysCut.noFenceList_dropWhile h
      exact (start f ss p.signals).resolveCutWithFenceSys_eq_resolveCut ctx.agent layout hrest.1

theorem checkedEffectWithFenceSys_eq_checkedEffect (ctx : Worker) {p : Cursor}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    (h : FenceSysCut.noFenceList p.todo) :
    p.checkedEffectWithFenceSys ctx layout lib = p.checkedEffect ctx layout lib := by
  unfold checkedEffectWithFenceSys checkedEffect
  rw [effectWithFenceSys_eq_effect ctx lib h]
  congr 1
  congr 1
  funext f
  exact cutAfterWithFenceSys_eq_cutAfter ctx layout f h

/-- **Exact frozen agreement (`Cursor`).** Whenever `p.todo` contains no `T.fence_sys` or
`T.fence_gpu`, `Cursor.programWithFenceSys` agrees identically with frozen `Cursor.program`
on both `segment` and `next`. -/
theorem programWithFenceSys_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    (programWithFenceSys ctx layout lib).segment (.ok p) =
      (program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithFenceSys ctx layout lib).next (.ok p) σ =
      (program ctx layout lib).next (.ok p) σ := by
  refine ⟨?_, fun σ => ?_⟩
  · simp only [programWithFenceSys, program, checkedEffectWithFenceSys_eq_checkedEffect ctx layout lib h]
  · simp only [programWithFenceSys, program, after, effectWithFenceSys_eq_effect ctx lib h,
      bind, Except.bind]
    cases (p.effect ctx lib).run (p.frame σ) with
    | error _ => rfl
    | ok f => dsimp only; rw [cutAfterWithFenceSys_eq_cutAfter ctx layout f h]

end VeriTile.TileLang.Scale.Cursor

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

private def blockedFenceSys (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- `Nested.check` for `cutAfterWithFenceSys`. -/
noncomputable def checkWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfterWithFenceSys ctx layout f

/-- `Nested.flat` for `checkedEffectWithFenceSys` and `restWithFenceSys`. -/
noncomputable def flatWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.restWithFenceSys) <$> (p.checkedEffectWithFenceSys ctx layout lib).run f,
    (p.checkedEffectWithFenceSys ctx layout lib).reads,
    (p.checkedEffectWithFenceSys ctx layout lib).writes⟩

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Nested.plain` using `Cursor.siteWithFenceSys`. -/
noncomputable def plainWithFenceSys (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Cursor.siteWithFenceSys signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (Cursor.siteWithFenceSys signals) s then .fail loopRefusal
  else .seq (stmtFx ctx s lib) K

mutual
/-- `Nested.walkS` using `Cursor.siteWithFenceSys`. -/
noncomputable def walkSWithFenceSys : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.siteWithFenceSys signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (Cursor.siteWithFenceSys signals) yes ||
        Macro.anyNestedList (Cursor.siteWithFenceSys signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithFenceSys yes after K lib
        | .boolean Bool.false => walkLWithFenceSys no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithFenceSys ctx signals chk s after K lib

/-- `Nested.walkL` using `Cursor.siteWithFenceSys`. -/
noncomputable def walkLWithFenceSys : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithFenceSys s (ss ++ after) (walkLWithFenceSys ss after K lib) lib
end

end

/-- `Nested.walk` recognizing `T.fence_sys` and `T.fence_gpu` inside local branches. -/
noncomputable def walkWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithFenceSys ctx p.signals (checkWithFenceSys ctx layout p) p.todo []
        (.leaf (checkWithFenceSys ctx layout p []) []) lib)
  else flatWithFenceSys ctx layout p lib

/-- `Nested.program` supporting branch-nested `T.fence_sys` and `T.fence_gpu`. -/
noncomputable def programWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithFenceSys ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithFenceSys ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithFenceSys ctx layout fr.1).toOption.getD .finish

/-- `Nested.threadLaunch` with `Nested.programWithFenceSys`. -/
noncomputable def threadLaunchWithFenceSys (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithFenceSys a.worker a.signalRegion (lib a)
        else blockedFenceSys actor
      | none => blockedFenceSys actor }

/-! ### `Nested` Soundness & Frozen Agreement -/

private theorem fx_ext_fs {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem walk_ext_fs {W₁ W₂ : Walk}
    (hr : ∀ f, W₁.run f = W₂.run f) (h₁ : ∀ f, W₁.reads f = W₂.reads f)
    (h₂ : ∀ f, W₁.writes f = W₂.writes f) : W₁ = W₂ := by
  cases W₁; cases W₂
  congr <;> funext f
  · exact hr f
  · exact h₁ f
  · exact h₂ f

private theorem dropWhile_head_fs {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_fs h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem restWithFenceSys_head {p : Cursor} {s : Statement} {ss : List Statement}
    (h : p.restWithFenceSys = s :: ss) :
    Cursor.siteWithFenceSys p.signals s = Bool.true := by
  have := dropWhile_head_fs (P := fun s => !Cursor.siteWithFenceSys p.signals s) h
  simpa using this

private theorem resume_restWithFenceSys (p : Cursor) :
    (resume p p.restWithFenceSys).restWithFenceSys = p.restWithFenceSys := by
  cases h : p.restWithFenceSys with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.siteWithFenceSys p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [restWithFenceSys_head h])

private theorem leaf_ok_fs {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_fs {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem checkedWithFenceSys_ok {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWithFenceSys ctx layout lib).run f = .ok g) :
    (p.effectWithFenceSys ctx lib).run f = .ok g ∧
      ∃ e, p.cutAfterWithFenceSys ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

private theorem checkWithFenceSys_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithFenceSys ctx layout p r { f with memory := σ } =
      checkWithFenceSys ctx layout p r f := rfl

private theorem flatWithFenceSys_fx_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flatWithFenceSys ctx layout p lib).fx = p.checkedEffectWithFenceSys ctx layout lib :=
  fx_ext_fs (fun f => by
    simp only [Walk.fx, flatWithFenceSys]
    cases (p.checkedEffectWithFenceSys ctx layout lib).run f <;> rfl) rfl rfl

private theorem walkWithFenceSys_nested_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys = Bool.true) :
    walkWithFenceSys ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithFenceSys ctx p.signals (checkWithFenceSys ctx layout p) p.todo []
        (.leaf (checkWithFenceSys ctx layout p []) []) lib) := by
  unfold walkWithFenceSys; exact if_pos h

private theorem walkWithFenceSys_flat_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys = Bool.false) :
    walkWithFenceSys ctx layout p lib = flatWithFenceSys ctx layout p lib := by
  unfold walkWithFenceSys; exact if_neg (by rw [h]; decide)

private theorem resume_cutWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.restWithFenceSys).cutAfterWithFenceSys ctx layout f =
      p.cutAfterWithFenceSys ctx layout f := by
  unfold Cursor.cutAfterWithFenceSys
  rw [resume_restWithFenceSys]
  rfl

private theorem walkLWithFenceSys_rec_lib (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.siteWithFenceSys signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithFenceSys ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithFenceSys ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkLWithFenceSys ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithFenceSys ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithFenceSys ctx signals chk s (ss ++ after)
      (walkLWithFenceSys ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithFenceSys]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithFenceSys ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl _ _ hss
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl _ _ hss
        · exact step _ _ _ hss
    all_goals
      simp only [walkSWithFenceSys, plainWithFenceSys]
      split
      · exact leaf _ _ ‹_›
      · split
        · exact fail _ _
        · exact step _ _ _ hss

theorem walkWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithFenceSys ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys
  · rw [walkWithFenceSys_flat_lib lib hb]
    have hs := p.checkedEffectWithFenceSys_sound_lib hk ha layout
    refine ⟨by rw [flatWithFenceSys_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithFenceSys) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithFenceSys) <$>
      (p.checkedEffectWithFenceSys ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithFenceSys_nested_lib lib hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithFenceSys_rec_lib ctx p.signals (checkWithFenceSys ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithFenceSys_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (checkWithFenceSys_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithFenceSys ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithFenceSys]
  | ok p => exact (walkWithFenceSys_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

theorem walkWithFenceSys_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithFenceSys ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWithFenceSys ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.siteWithFenceSys p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys
  · rw [walkWithFenceSys_flat_lib lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithFenceSys) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithFenceSys_ok hrun
    exact ⟨⟨e, by rw [resume_cutWithFenceSys]; exact he⟩, fun s ss h => restWithFenceSys_head h⟩
  · rw [walkWithFenceSys_nested_lib lib hb] at h
    have key := walkLWithFenceSys_rec_lib ctx p.signals (checkWithFenceSys ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWithFenceSys ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.siteWithFenceSys p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_fs h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_fs hv h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWithFenceSys ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_fs h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithFenceSys_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithFenceSys ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithFenceSys ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWithFenceSys ctx layout f =
        .ok ((programWithFenceSys ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithFenceSys ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithFenceSys ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithFenceSys_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithFenceSys ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithFenceSys ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWithFenceSys ctx layout f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithFenceSys_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithFenceSys ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithFenceSys ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithFenceSys ctx layout lib).next (.ok p) τ =
      (programWithFenceSys ctx layout lib).next (.ok p) σ := by
  have hs := walkWithFenceSys_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithFenceSys ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithFenceSys ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithFenceSys ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWithFenceSys ctx layout fr.1).toOption.getD .finish =
    ((walkWithFenceSys ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithFenceSys ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

theorem threadLaunchWithFenceSys_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor} (h : threads a.threadAgent = some a)
    (hk : ContractsSoundAt a.worker (lib a)) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithFenceSys env σ threads body signals floats lib).program a.threadAgent).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithFenceSys, h, if_true]
  exact programWithFenceSys_sound_lib hk ha a.signalRegion pc hs

theorem threadLaunchWithFenceSys_footprints_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithFenceSys env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithFenceSys]
  cases h : threads actor with
  | none => constructor <;> simp [blockedFenceSys]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithFenceSys_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedFenceSys]

private theorem checkWithFenceSys_eq_check (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    {r : List Statement} (hr : FenceSysCut.noFenceList r) (f : Expr.Frame) :
    checkWithFenceSys ctx layout p r f = check ctx layout p r f := by
  unfold checkWithFenceSys check
  rw [Cursor.cutAfterWithFenceSys_eq_cutAfter ctx layout f hr]

private theorem flatWithFenceSys_eq_flat (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (lib : Ops.Library) (h : FenceSysCut.noFenceList p.todo) :
    flatWithFenceSys ctx layout p lib = flat ctx layout p lib := by
  unfold flatWithFenceSys flat
  rw [Cursor.restWithFenceSys_eq_rest h,
    Cursor.checkedEffectWithFenceSys_eq_checkedEffect ctx layout lib h]

private theorem walkLWithFenceSys_eq_walkL (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, FenceSysCut.noFenceList r → chk₁ r = chk₂ r) :
    ∀ l after K, FenceSysCut.noFenceList l → FenceSysCut.noFenceList after →
      walkLWithFenceSys ctx signals chk₁ l after K lib =
        walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss : walkLWithFenceSys ctx signals chk₁ ss after K lib =
        walkL ctx signals chk₂ ss after K lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha
    have hssa : FenceSysCut.noFenceList (ss ++ after) := FenceSysCut.noFenceList_append hl.2 ha
    show walkSWithFenceSys ctx signals chk₁ s (ss ++ after)
        (walkLWithFenceSys ctx signals chk₁ ss after K lib) lib =
      walkS ctx signals chk₂ s (ss ++ after) (walkL ctx signals chk₂ ss after K lib) lib
    rw [hss]
    cases s
    case branch c yes no =>
      simp only [walkSWithFenceSys, walkS]
      rw [Cursor.siteWithFenceSys_eq_site signals hl.1]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after)) ⟨hl.1, hssa⟩]
      · rw [Cursor.anyNestedList_congr_fs (fun x hx => Cursor.siteWithFenceSys_eq_site signals hx) hl.1.1,
            Cursor.anyNestedList_congr_fs (fun x hx => Cursor.siteWithFenceSys_eq_site signals hx) hl.1.2]
        split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hl.1.2 hssa
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hl.1.1 hssa
          | _ => rfl
        · rfl
    all_goals
      simp only [walkSWithFenceSys, walkS, plainWithFenceSys, plain]
      rw [Cursor.siteWithFenceSys_eq_site signals hl.1]
      split
      · rw [hchk (_ :: (ss ++ after)) ⟨hl.1, hssa⟩]
      · rw [Cursor.anyNested_congr_fs (fun x hx => Cursor.siteWithFenceSys_eq_site signals hx) hl.1]

private theorem walkLWithFenceSys_preserves_noFence (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, FenceSysCut.noFenceList l → FenceSysCut.noFenceList after →
      (∀ f g r, K.run f = .ok (g, r) → FenceSysCut.noFenceList r) →
      ∀ f g r, (walkLWithFenceSys ctx signals chk l after K lib).run f = .ok (g, r) →
        FenceSysCut.noFenceList r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hr
  cases l with
  | nil => exact hK f g r hr
  | cons s ss =>
    have hss : ∀ f' g' r', (walkLWithFenceSys ctx signals chk ss after K lib).run f' = .ok (g', r') →
        FenceSysCut.noFenceList r' :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha hK
    have hssa : FenceSysCut.noFenceList (ss ++ after) := FenceSysCut.noFenceList_append hl.2 ha
    change (walkSWithFenceSys ctx signals chk s (ss ++ after)
      (walkLWithFenceSys ctx signals chk ss after K lib) lib).run f = .ok (g, r) at hr
    cases s
    case branch c yes no =>
      simp only [walkSWithFenceSys] at hr
      split at hr
      · obtain ⟨-, -, rfl⟩ := leaf_ok_fs hr
        exact ⟨hl.1, hssa⟩
      · split at hr
        · obtain ⟨b, -, hb⟩ := cond_ok_fs (fun v hv => by
            cases v with
            | boolean b' => exact absurd rfl (hv b')
            | _ => rfl) hr
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hl.1.2 hssa hss f g r hb
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hl.1.1 hssa hss f g r hb
        · obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hr
          exact hss g₁ g r h1
    all_goals
      simp only [walkSWithFenceSys, plainWithFenceSys] at hr
      split at hr
      · obtain ⟨-, -, rfl⟩ := leaf_ok_fs hr
        exact ⟨hl.1, hssa⟩
      · split at hr
        · cases hr
        · obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hr
          exact hss g₁ g r h1

private theorem walkWithFenceSys_preserves_noFence (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (lib : Ops.Library) (h : FenceSysCut.noFenceList p.todo)
    {f g : Expr.Frame} {r : List Statement}
    (hrun : (walkWithFenceSys ctx layout p lib).run f = .ok (g, r)) :
    FenceSysCut.noFenceList r := by
  cases hb : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys
  · rw [walkWithFenceSys_flat_lib lib hb] at hrun
    obtain ⟨g₀, -, hg⟩ := Walk.map_ok hrun
    have hg' : (g₀, p.restWithFenceSys) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    exact FenceSysCut.noFenceList_dropWhile h
  · rw [walkWithFenceSys_nested_lib lib hb] at hrun
    obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hrun
    exact walkLWithFenceSys_preserves_noFence ctx p.signals (checkWithFenceSys ctx layout p) lib
      p.todo [] (.leaf (checkWithFenceSys ctx layout p []) []) h trivial
      (fun _ _ _ hl => by obtain ⟨-, -, rfl⟩ := leaf_ok_fs hl; trivial) g₁ g r h1

theorem walkWithFenceSys_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : FenceSysCut.noFenceList p.todo) :
    walkWithFenceSys ctx layout p lib = walk ctx layout p lib := by
  unfold walkWithFenceSys walk
  rw [Cursor.codeWithFenceSys_eq_code h]
  have hcode : FenceSysCut.noFenceList p.code := FenceSysCut.noFenceList_takeWhile h
  rw [Cursor.anyNestedList_congr_fs (fun s hs => Cursor.siteWithFenceSys_eq_site p.signals hs) hcode]
  split
  · congr 1
    have hleaf : Walk.leaf (checkWithFenceSys ctx layout p []) [] =
        Walk.leaf (check ctx layout p []) [] := by
      congr 1; funext f; exact checkWithFenceSys_eq_check ctx layout p (r := []) trivial f
    rw [hleaf]
    exact walkLWithFenceSys_eq_walkL ctx p.signals (checkWithFenceSys ctx layout p)
      (check ctx layout p) lib (fun r hr => funext (checkWithFenceSys_eq_check ctx layout p hr))
      p.todo [] _ h trivial
  · exact flatWithFenceSys_eq_flat ctx layout lib h

/-- **Exact frozen agreement (`Nested`).** Whenever `p.todo` contains no `T.fence_sys` or
`T.fence_gpu`, `Nested.programWithFenceSys` agrees identically with frozen `Nested.program`
on both `segment` and `next`. -/
theorem programWithFenceSys_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    (programWithFenceSys ctx layout lib).segment (.ok p) =
      (program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithFenceSys ctx layout lib).next (.ok p) σ =
      (program ctx layout lib).next (.ok p) σ := by
  refine ⟨?_, fun σ => ?_⟩
  · simp only [programWithFenceSys, program, walkWithFenceSys_eq_walk ctx layout lib h]
  · simp only [programWithFenceSys, program, bind, Except.bind]
    have hw := walkWithFenceSys_eq_walk ctx layout lib h
    cases hrun : (walkWithFenceSys ctx layout p lib).run (p.frame σ) with
    | error e =>
      have hrun' : (walk ctx layout p lib).run (p.frame σ) = .error e := by rw [← hw]; exact hrun
      simp [hrun']
    | ok fr =>
      have hrun' : (walk ctx layout p lib).run (p.frame σ) = .ok fr := by rw [← hw]; exact hrun
      have hr : FenceSysCut.noFenceList fr.2 := walkWithFenceSys_preserves_noFence ctx layout lib h hrun
      simp only [hrun']
      rw [Cursor.cutAfterWithFenceSys_eq_cutAfter ctx layout fr.1 hr]

end VeriTile.TileLang.Scale.Nested

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

private def blockedFenceSys (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

private def mapNextFenceSys {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

private theorem mem_of_dropWhile_eq_cons_fs {α : Type} {p : α → Bool} {l : List α}
    {t : α} {S : List α} (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

private theorem sizeOf_append_right_fs {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem takeWhile_all_fs (p : Statement → Bool) :
    ∀ l : List Statement, (l.takeWhile p).all p = Bool.true
  | [] => rfl
  | s :: ss => by
    cases h : p s
    · simp [List.takeWhile, h]
    · simp [List.takeWhile, h, takeWhile_all_fs p ss]

/-- `Unroll.unitHead?` using `Cursor.siteWithFenceSys`. -/
def unitHeadWithFenceSys? (signals : List Name) :
    Statement → Option (Name × Nat × List Statement × Statement × List Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body =>
    match hdrop : body.dropWhile replayable with
    | t :: S =>
      if w == v + 1 && v + 1 < 2^31 &&
          ((Cursor.siteWithFenceSys signals t && (Macro.rebinds t).isEmpty) ||
           (unitHeadWithFenceSys? signals t).isSome) then
        some (i, v, body.takeWhile replayable, t, S)
      else none
    | [] => none
  | _ => none
termination_by s => sizeOf s
decreasing_by
  have hlt := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_fs hdrop)
  simp only [Statement.loop.sizeOf_spec]
  omega

/-- Where the `Unroll` walk stops: a `siteWithFenceSys` site or a unit iteration around one. -/
def stopWithFenceSys (signals : List Name) (s : Statement) : Bool :=
  Cursor.siteWithFenceSys signals s || (unitHeadWithFenceSys? signals s).isSome

theorem unitHeadWithFenceSys_spec {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : unitHeadWithFenceSys? signals s = some (i, v, Rb, t, S)) :
    s = unit i v (Rb ++ t :: S) ∧ Rb.all replayable = Bool.true ∧ v + 1 < 2^31 := by
  unfold unitHeadWithFenceSys? at h
  split at h
  · rename_i i' v' w body
    split at h
    · rename_i t' S' hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨hw, hv⟩, -⟩ := hc
        cases h
        refine ⟨?_, takeWhile_all_fs _ _, hv⟩
        rw [← hd, List.takeWhile_append_dropWhile, hw]
        rfl
      · cases h
    · cases h
  · cases h

theorem unitHeadWithFenceSys_site {signals : List Name} {s : Statement}
    (h : Cursor.siteWithFenceSys signals s = Bool.true) :
    unitHeadWithFenceSys? signals s = none := by
  cases s
  case loop => simp [Cursor.siteWithFenceSys, Cursor.site] at h
  all_goals simp [unitHeadWithFenceSys?]

/-- `Unroll.dynamicCells?` using `stopWithFenceSys`. -/
def dynamicCellsWithFenceSys? (cells signals : List Name) :
    Statement → Option (LoopForm × Name × List Statement)
  | s@(.loop _ _ _ body) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Macro.anyNestedList (stopWithFenceSys signals) body && headerAdmitted cells l body &&
            constantStep r.step
        then some (l, r.binder, body) else none
      | _, _ => none
    | .error _ => none
  | _ => none

/-- `Unroll.cutIn` using `unitHeadWithFenceSys?`, `Cursor.resolveCutWithFenceSys`, and
`Cursor.cutAfterWithFenceSys`. -/
noncomputable def cutInWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, _htodo : p.todo with
  | none, s :: ss => match _hu : unitHeadWithFenceSys? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g => mapNextFenceSys (fun c => c >>= exitAt f g i v Rb ss) <$>
            if (unitHeadWithFenceSys? p.signals t).isSome then
              cutInWithFenceSys ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              (Cursor.start g S p.signals).resolveCutWithFenceSys t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWithFenceSys ctx layout f
  | _, _ => p.cutAfterWithFenceSys ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHeadWithFenceSys_spec _hu).1
  have hle := sizeOf_append_right_fs Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [_htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

/-- `Unroll.check` for `cutInWithFenceSys`. -/
noncomputable def checkWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithFenceSys ctx layout (Nested.resume p r) f

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Unroll.iterCont` using `Cursor.siteWithFenceSys` and `unitHeadWithFenceSys?`. -/
noncomputable def iterContWithFenceSys (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (Cursor.siteWithFenceSys signals t && (Macro.rebinds t).isEmpty) ||
        (unitHeadWithFenceSys? signals t).isSome then
      .cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- `Unroll.dynK` using `iterContWithFenceSys`. -/
noncomputable def dynKWithFenceSys (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs =>
    scopeW i v Wb (iterContWithFenceSys ctx signals chk i v (units i B vs ++ after)
      (dynKWithFenceSys i B Wb after K vs))

/-- `Unroll.plain` using `stopWithFenceSys` and `dynamicCellsWithFenceSys?`. -/
noncomputable def plainWithFenceSys (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library) (Wb : Walk) : Walk :=
  if stopWithFenceSys signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCellsWithFenceSys? (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) =>
      .cond (dynPlan l i) (planReads · l) (dynKWithFenceSys ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stopWithFenceSys signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Unroll.walkS` using `stopWithFenceSys`. -/
noncomputable def walkSWithFenceSys : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stopWithFenceSys signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (stopWithFenceSys signals) yes ||
        Macro.anyNestedList (stopWithFenceSys signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWithFenceSys yes after K lib
        | .boolean Bool.false => walkLWithFenceSys no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plainWithFenceSys ctx signals chk s after K lib (walkLWithFenceSys body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithFenceSys ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- `Unroll.walkL` using `stopWithFenceSys`. -/
noncomputable def walkLWithFenceSys : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithFenceSys s (ss ++ after) (walkLWithFenceSys ss after K lib) lib
end

end

/-- `Unroll.walk` supporting `T.fence_sys` and `T.fence_gpu` inside local branches and
`T.serial` loops. -/
noncomputable def walkWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithFenceSys ctx p.signals (checkWithFenceSys ctx layout p) p.todo []
        (.leaf (checkWithFenceSys ctx layout p []) []) lib)
  else Nested.flatWithFenceSys ctx layout p lib

/-- `Unroll.program` supporting `T.fence_sys` and `T.fence_gpu` inside local branches and
`T.serial` loops. -/
noncomputable def programWithFenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithFenceSys ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithFenceSys ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithFenceSys ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

/-- `Unroll.threadLaunch` with `Unroll.programWithFenceSys`. -/
noncomputable def threadLaunchWithFenceSys (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithFenceSys a.worker a.signalRegion
        else blockedFenceSys actor
      | none => blockedFenceSys actor }

/-- `Unroll.threadLaunchLib` with `Unroll.programWithFenceSys`. -/
noncomputable def threadLaunchLibWithFenceSys (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithFenceSys a.worker a.signalRegion (lib a)
        else blockedFenceSys actor
      | none => blockedFenceSys actor }

/-! ### `Unroll` Soundness & Launch Metatheorems -/

private theorem fx_ext_u {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem walk_ext_u {W₁ W₂ : Walk}
    (hr : ∀ f, W₁.run f = W₂.run f) (h₁ : ∀ f, W₁.reads f = W₂.reads f)
    (h₂ : ∀ f, W₁.writes f = W₂.writes f) : W₁ = W₂ := by
  cases W₁; cases W₂
  congr <;> funext f
  · exact hr f
  · exact h₁ f
  · exact h₂ f

private theorem dropWhile_head_u {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_u h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem restWithFenceSys_head_u {p : Cursor} {s : Statement} {ss : List Statement}
    (h : p.restWithFenceSys = s :: ss) :
    Cursor.siteWithFenceSys p.signals s = Bool.true := by
  have := dropWhile_head_u (P := fun s => !Cursor.siteWithFenceSys p.signals s) h
  simpa using this

private theorem resume_restWithFenceSys_u (p : Cursor) :
    (Nested.resume p p.restWithFenceSys).restWithFenceSys = p.restWithFenceSys := by
  cases h : p.restWithFenceSys with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.siteWithFenceSys p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [restWithFenceSys_head_u h])

private theorem leaf_ok_u {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_u {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem checkedWithFenceSys_ok_u {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWithFenceSys ctx layout lib).run f = .ok g) :
    (p.effectWithFenceSys ctx lib).run f = .ok g ∧
      ∃ e, p.cutAfterWithFenceSys ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

private theorem siteWithFenceSys_not_replayable {signals : List Name} {t : Statement}
    (ht : Cursor.siteWithFenceSys signals t = Bool.true) : replayable t = Bool.false := by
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
          simp [Cursor.siteWithFenceSys, Cursor.site] at ht
        · rename_i id' v' _ he
          cases he
          rfl
        · rfl
      all_goals simp [Cursor.siteWithFenceSys, Cursor.site] at ht
    all_goals simp [replayable]
  all_goals simp [replayable]

private theorem unitWithFenceSys_not_replayable {signals : List Name} {t : Statement}
    (ht : (unitHeadWithFenceSys? signals t).isSome = Bool.true) : replayable t = Bool.false := by
  cases t
  case loop => rfl
  all_goals simp [unitHeadWithFenceSys?] at ht

private theorem split_replay_fs {t : Statement} (ht : replayable t = Bool.false) :
    ∀ (Rb S : List Statement), Rb.all replayable = Bool.true →
      (Rb ++ t :: S).dropWhile replayable = t :: S ∧ (Rb ++ t :: S).takeWhile replayable = Rb
  | [], S, _ => by simp [ht]
  | s :: ss, S, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := split_replay_fs ht ss S h.2
    simp [h.1, h1, h2]

private theorem unitWithFenceSys_stop {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : Cursor.siteWithFenceSys signals t = Bool.true)
    (hr : (Macro.rebinds t).isEmpty = Bool.true) :
    unitHeadWithFenceSys? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_fs (siteWithFenceSys_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithFenceSys?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hr, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

private theorem unitWithFenceSys_stop_nested {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : (unitHeadWithFenceSys? signals t).isSome = Bool.true) :
    unitHeadWithFenceSys? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_fs (unitWithFenceSys_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithFenceSys?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

theorem cutInWithFenceSys_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWithFenceSys ctx layout p { f with memory := σ } = cutInWithFenceSys ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithFenceSys, cutInWithFenceSys]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHeadWithFenceSys? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithFenceSys_spec hu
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
            by_cases ht : (unitHeadWithFenceSys? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_fs Rb (t :: S)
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

theorem cutInWithFenceSys_rest (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithFenceSys ctx layout (Nested.resume p p.restWithFenceSys) f =
      p.cutAfterWithFenceSys ctx layout f := by
  have hc : (Nested.resume p p.restWithFenceSys).cutAfterWithFenceSys ctx layout f =
      p.cutAfterWithFenceSys ctx layout f := by
    unfold Cursor.cutAfterWithFenceSys; rw [resume_restWithFenceSys_u]; rfl
  rw [cutInWithFenceSys]
  split
  · rename_i s ss _ hs
    have hs' : p.restWithFenceSys = s :: ss := hs
    have hu : unitHeadWithFenceSys? (Nested.resume p p.restWithFenceSys).signals s = none :=
      unitHeadWithFenceSys_site (restWithFenceSys_head_u ((resume_restWithFenceSys_u p).trans hs'))
    rw [hu]; exact hc
  · exact hc

private theorem checkWithFenceSys_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithFenceSys ctx layout p r { f with memory := σ } =
      checkWithFenceSys ctx layout p r f := by
  unfold checkWithFenceSys; rw [cutInWithFenceSys_memory]

private theorem walkWithFenceSys_nested {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys = Bool.true) :
    walkWithFenceSys ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithFenceSys ctx p.signals (checkWithFenceSys ctx layout p) p.todo []
        (.leaf (checkWithFenceSys ctx layout p []) []) lib) := by
  unfold walkWithFenceSys; exact if_pos h

private theorem walkWithFenceSys_flat {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys = Bool.false) :
    walkWithFenceSys ctx layout p lib = Nested.flatWithFenceSys ctx layout p lib := by
  unfold walkWithFenceSys; exact if_neg (by rw [h]; decide)

private theorem dynKWithFenceSys_sound {c : Worker} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : K.Sound c) (hB : Wb.Sound c) :
    ∀ vs, (dynKWithFenceSys ctx signals chk i B Wb after K vs).Sound c
  | [] => hK
  | v :: vs => scopeW_sound hB (fun g r => by
      cases r with
      | nil => exact dynKWithFenceSys_sound hchk hK hB vs
      | cons t S =>
        simp only [iterContWithFenceSys]
        split
        · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStop_memory ctx i v h g σ _⟩)
            fun _ => Walk.leaf_sound (hchk _) _
        · exact Walk.fail_sound _ _)
      (fun g τ r => by cases r <;> rfl)

private theorem walkLWithFenceSys_rec (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stopWithFenceSys signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithFenceSys ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithFenceSys ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (dyn : ∀ s after K l i B,
      dynamicCellsWithFenceSys? (threadScalarCells ctx.allocs) signals s = some (l, i, B) →
      P K after →
      P (walkLWithFenceSys ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynKWithFenceSys ctx signals chk i B
          (walkLWithFenceSys ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (empty : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkLWithFenceSys ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithFenceSys ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithFenceSys ctx signals chk s (ss ++ after)
      (walkLWithFenceSys ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithFenceSys]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithFenceSys ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl _ _ hss
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl _ _ hss
        · exact step _ _ _ hss
    case loop bs it args body =>
      simp only [walkSWithFenceSys, plainWithFenceSys]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCellsWithFenceSys? at hdyn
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
          have hB : P (walkLWithFenceSys ctx signals chk B' [] (.leaf (chk []) []) lib) (B' ++ []) :=
            ih (sizeOf B')
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              B' rfl [] _ empty
          rw [List.append_nil] at hB
          exact dyn _ _ _ l' i' B' hdyn hss hB
        · split
          · exact fail _ _
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithFenceSys, plainWithFenceSys]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          simp [dynamicCellsWithFenceSys?] at hdyn
        · split
          · exact fail _ _
          · exact step _ _ _ hss

theorem walkWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithFenceSys ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys
  · rw [walkWithFenceSys_flat hb]
    have hs := p.checkedEffectWithFenceSys_sound_lib hk ha layout
    refine ⟨by
      have hfx : (Nested.flatWithFenceSys ctx layout p lib).fx =
          p.checkedEffectWithFenceSys ctx layout lib :=
        fx_ext_u (fun f => by
          simp only [Walk.fx, Nested.flatWithFenceSys]
          cases (p.checkedEffectWithFenceSys ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithFenceSys) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithFenceSys) <$>
      (p.checkedEffectWithFenceSys ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithFenceSys_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithFenceSys_rec ctx p.signals (checkWithFenceSys ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithFenceSys_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynKWithFenceSys_sound (fun r f σ => checkWithFenceSys_memory ctx layout p r f σ) hK hB))
      (Walk.leaf_sound (checkWithFenceSys_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (checkWithFenceSys_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithFenceSys_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithFenceSys ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithFenceSys]
  | ok p => exact (walkWithFenceSys_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

private theorem dynKWithFenceSys_cut {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutInWithFenceSys ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithFenceSys p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynKWithFenceSys ctx p.signals (checkWithFenceSys ctx layout p) i B Wb after K vs).run f =
        .ok (g, r) →
      (∃ e, cutInWithFenceSys ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithFenceSys p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWithFenceSys_cut hK vs (fun w hw => hv w (by simp [hw]))
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterContWithFenceSys] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStop_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stopWithFenceSys, unitWithFenceSys_stop (hv v (by simp)) hR hts hre]
        · simp [stopWithFenceSys, unitWithFenceSys_stop_nested (hv v (by simp)) hR htn]
      · cases h

theorem walkWithFenceSys_cut {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithFenceSys ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutInWithFenceSys ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stopWithFenceSys p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys
  · rw [walkWithFenceSys_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithFenceSys) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithFenceSys_ok_u hrun
    exact ⟨⟨e, by rw [cutInWithFenceSys_rest]; exact he⟩,
      fun s ss h => by simp [stopWithFenceSys, restWithFenceSys_head_u h]⟩
  · rw [walkWithFenceSys_nested hb] at h
    have key := walkLWithFenceSys_rec ctx p.signals (checkWithFenceSys ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutInWithFenceSys ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stopWithFenceSys p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_u hv h
        rw [hb] at h; exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynKWithFenceSys_cut hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (checkWithFenceSys ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_u h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithFenceSys_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithFenceSys ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithFenceSys ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWithFenceSys ctx layout (Nested.resume p r) f =
        .ok ((programWithFenceSys ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithFenceSys ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithFenceSys ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithFenceSys_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithFenceSys ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithFenceSys ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutInWithFenceSys ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithFenceSys_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithFenceSys ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithFenceSys ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithFenceSys ctx layout lib).next (.ok p) τ =
      (programWithFenceSys ctx layout lib).next (.ok p) σ := by
  have hs := walkWithFenceSys_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithFenceSys ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithFenceSys ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithFenceSys ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWithFenceSys ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithFenceSys ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithFenceSys ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWithFenceSys ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutInWithFenceSys ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWithFenceSys_memory]

theorem threadLaunchLibWithFenceSys_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLibWithFenceSys env σ threads body signals floats lib).program a.threadAgent =
      programWithFenceSys a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLibWithFenceSys, h, if_true]

theorem threadLaunchLibWithFenceSys_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWithFenceSys env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLibWithFenceSys]
  cases h : threads actor with
  | none => constructor <;> simp [blockedFenceSys]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithFenceSys_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedFenceSys]

theorem threadLaunchWithFenceSys_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithFenceSys env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithFenceSys]
  cases h : threads actor with
  | none => constructor <;> simp [blockedFenceSys]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithFenceSys_sound_lib (contractsSoundAt_libraryAt a.worker)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedFenceSys]

/-! ### `Unroll` Frozen Agreement (No Extra Loop-Exclusion Hypothesis) -/

private theorem replayable_noFenceStmt {s : Statement} (h : replayable s = Bool.true) :
    FenceSysCut.noFenceStmt s := by
  cases s with
  | assign _ _ => trivial
  | _ => simp [replayable] at h

private theorem replayable_all_noFenceList {Rb : List Statement}
    (h : Rb.all replayable = Bool.true) : FenceSysCut.noFenceList Rb := by
  induction Rb with
  | nil => trivial
  | cons s ss ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    exact ⟨replayable_noFenceStmt h.1, ih h.2⟩

private theorem noFenceList_units (i : Name) {B : List Statement} (hB : FenceSysCut.noFenceList B) :
    ∀ vs : List Nat, FenceSysCut.noFenceList (units i B vs)
  | [] => trivial
  | _ :: vs => ⟨hB, noFenceList_units i hB vs⟩

theorem unitHeadWithFenceSys_eq_unitHead (signals : List Name) :
    ∀ {s : Statement}, FenceSysCut.noFenceStmt s →
      unitHeadWithFenceSys? signals s = unitHead? signals s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  intro hs
  cases s with
  | loop bs it args body =>
    cases bs with
    | nil => simp [unitHeadWithFenceSys?, unitHead?]
    | cons i bs' =>
      cases bs' with
      | cons _ _ => simp [unitHeadWithFenceSys?, unitHead?]
      | nil =>
        by_cases hit : it = `T.serial
        · subst hit
          cases args with
          | nil => simp [unitHeadWithFenceSys?, unitHead?]
          | cons a1 args1 =>
            cases a1 with
            | keyword _ _ => simp [unitHeadWithFenceSys?, unitHead?]
            | pos v1 =>
              cases v1 with
              | integer v =>
                cases args1 with
                | nil => simp [unitHeadWithFenceSys?, unitHead?]
                | cons a2 args2 =>
                  cases a2 with
                  | keyword _ _ => simp [unitHeadWithFenceSys?, unitHead?]
                  | pos v2 =>
                    cases v2 with
                    | integer w =>
                      cases args2 with
                      | cons _ _ => simp [unitHeadWithFenceSys?, unitHead?]
                      | nil =>
                        rw [unitHeadWithFenceSys?, unitHead?]
                        cases hdrop : body.dropWhile replayable with
                        | nil => rfl
                        | cons t S =>
                          have htmem : t ∈ body := mem_of_dropWhile_eq_cons_fs hdrop
                          have htnf : FenceSysCut.noFenceStmt t :=
                            FenceSysCut.noFenceStmt_of_mem hs htmem
                          have htlt : sizeOf t < n := by
                            have h1 := List.sizeOf_lt_of_mem htmem
                            subst hn
                            simp only [Statement.loop.sizeOf_spec]
                            omega
                          dsimp only
                          rw [Cursor.siteWithFenceSys_eq_site signals htnf,
                            ih (sizeOf t) htlt rfl htnf]
                    | _ => simp [unitHeadWithFenceSys?, unitHead?]
              | _ => simp [unitHeadWithFenceSys?, unitHead?]
        · unfold unitHeadWithFenceSys? unitHead?
          simp [hit]
  | _ => simp [unitHeadWithFenceSys?, unitHead?]

theorem stopWithFenceSys_eq_stop (signals : List Name) {s : Statement}
    (hs : FenceSysCut.noFenceStmt s) :
    stopWithFenceSys signals s = stop signals s := by
  unfold stopWithFenceSys stop
  rw [Cursor.siteWithFenceSys_eq_site signals hs, unitHeadWithFenceSys_eq_unitHead signals hs]

theorem dynamicCellsWithFenceSys_eq_dynamicCells (cells signals : List Name) {s : Statement}
    (hs : FenceSysCut.noFenceStmt s) :
    dynamicCellsWithFenceSys? cells signals s = dynamicCells? cells signals s := by
  cases s with
  | loop bs it args body =>
    unfold dynamicCellsWithFenceSys? dynamicCells?
    dsimp only
    rw [Cursor.anyNestedList_congr_fs (p := stopWithFenceSys signals) (q := stop signals)
      (fun _ hx => stopWithFenceSys_eq_stop signals hx) hs]; rfl
  | _ => rfl

theorem cutInWithFenceSys_eq_cutIn (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    ∀ {p : Cursor} (f : Expr.Frame), FenceSysCut.noFenceList p.todo →
      cutInWithFenceSys ctx layout p f = cutIn ctx layout p f := by
  intro p
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p with
  | _ n ih =>
  intro f htodo
  rw [cutInWithFenceSys, cutIn]
  cases hterm : p.terminal with
  | some _ => exact Cursor.cutAfterWithFenceSys_eq_cutAfter ctx layout f htodo
  | none =>
    cases hp : p.todo with
    | nil => exact Cursor.cutAfterWithFenceSys_eq_cutAfter ctx layout f htodo
    | cons s ss =>
      have hss : FenceSysCut.noFenceList (s :: ss) := by rwa [← hp]
      dsimp only
      rw [unitHeadWithFenceSys_eq_unitHead p.signals hss.1]
      cases hu : unitHead? p.signals s with
      | none => exact Cursor.cutAfterWithFenceSys_eq_cutAfter ctx layout f htodo
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hbody : FenceSysCut.noFenceList (Rb ++ t :: S) := by
          have hs' := hss.1
          rw [hspec.1] at hs'
          exact hs'
        have htS : FenceSysCut.noFenceList (t :: S) := (FenceSysCut.noFenceList_of_append hbody).2
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            rw [unitHeadWithFenceSys_eq_unitHead p.signals htS.1]
            have hres :
                (if (unitHead? p.signals t).isSome = Bool.true then
                  cutInWithFenceSys ctx layout (Cursor.start g (t :: S) p.signals) g
                else
                  (Cursor.start g S p.signals).resolveCutWithFenceSys t ctx.agent layout) =
                (if (unitHead? p.signals t).isSome = Bool.true then
                  cutIn ctx layout (Cursor.start g (t :: S) p.signals) g
                else
                  (Cursor.start g S p.signals).resolveCut t ctx.agent layout) := by
              by_cases ht : (unitHead? p.signals t).isSome = Bool.true
              · simp only [ht, ↓reduceIte]
                have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                  have hle := sizeOf_append_right_fs Rb (t :: S)
                  show sizeOf (t :: S) < n
                  rw [← hn, hp, hspec.1]
                  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                  have h2 : sizeOf (unit i v (Rb ++ t :: S)) <
                      sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                    simp only [List.cons.sizeOf_spec]; omega
                  omega
                exact ih _ hlt rfl g htS
              · simp only [ht]
                exact (Cursor.start g S p.signals).resolveCutWithFenceSys_eq_resolveCut ctx.agent layout htS.1
            rw [hres]
            cases (if (unitHead? p.signals t).isSome = Bool.true then
                cutIn ctx layout (Cursor.start g (t :: S) p.signals) g
              else
                (Cursor.start g S p.signals).resolveCut t ctx.agent layout) with
            | error _ => rfl
            | ok nxt => cases nxt <;> rfl

private theorem checkWithFenceSys_eq_check_u (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    {r : List Statement} (hr : FenceSysCut.noFenceList r) (f : Expr.Frame) :
    checkWithFenceSys ctx layout p r f = check ctx layout p r f := by
  unfold checkWithFenceSys check
  rw [cutInWithFenceSys_eq_cutIn ctx layout f hr]

private theorem iterContWithFenceSys_eq_iterCont (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, FenceSysCut.noFenceList r → chk₁ r = chk₂ r)
    (i : Name) (v : Nat) {rest : List Statement} (hrest : FenceSysCut.noFenceList rest)
    {K₁ K₂ : Walk} (hK : K₁ = K₂) (g : Expr.Frame)
    {r : List Statement} (hr : FenceSysCut.noFenceList r) :
    iterContWithFenceSys ctx signals chk₁ i v rest K₁ g r =
      iterCont ctx signals chk₂ i v rest K₂ g r := by
  cases r with
  | nil => exact hK
  | cons t S =>
    simp only [iterContWithFenceSys, iterCont]
    rw [Cursor.siteWithFenceSys_eq_site signals hr.1,
      unitHeadWithFenceSys_eq_unitHead signals hr.1]
    split
    · apply walk_ext_u <;> intro f
      · simp only [Walk.cond, bind, Except.bind]
        cases hss : scopeStop ctx i v f g (t :: S) with
        | error _ => rfl
        | ok B =>
          dsimp only
          obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hss
          have hB : FenceSysCut.noFenceList (Rb ++ t :: S) :=
            FenceSysCut.noFenceList_append (replayable_all_noFenceList hR) hr
          rw [hchk (unit i v (Rb ++ t :: S) :: rest) ⟨hB, hrest⟩]
      · simp only [Walk.cond, Fx.cond]
        cases hss : scopeStop ctx i v f g (t :: S) with
        | error _ => rfl
        | ok B =>
          dsimp only
          obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hss
          have hB : FenceSysCut.noFenceList (Rb ++ t :: S) :=
            FenceSysCut.noFenceList_append (replayable_all_noFenceList hR) hr
          rw [hchk (unit i v (Rb ++ t :: S) :: rest) ⟨hB, hrest⟩]
      · simp only [Walk.cond, Fx.cond]
        cases hss : scopeStop ctx i v f g (t :: S) with
        | error _ => rfl
        | ok B =>
          dsimp only
          obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hss
          have hB : FenceSysCut.noFenceList (Rb ++ t :: S) :=
            FenceSysCut.noFenceList_append (replayable_all_noFenceList hR) hr
          rw [hchk (unit i v (Rb ++ t :: S) :: rest) ⟨hB, hrest⟩]
    · rfl

private theorem dynKWithFenceSys_preserves_noFence (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) {B : List Statement} (hB : FenceSysCut.noFenceList B) {Wb : Walk}
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → FenceSysCut.noFenceList r)
    {after : List Statement} (ha : FenceSysCut.noFenceList after) {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) → FenceSysCut.noFenceList r) :
    ∀ vs f g r, (dynKWithFenceSys ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      FenceSysCut.noFenceList r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, h1, h2⟩ := Expr.bind_ok h
    have hr₁ : FenceSysCut.noFenceList r₁ := hWb (enter f i v) g₁ r₁ h1
    cases r₁ with
    | nil =>
      exact dynKWithFenceSys_preserves_noFence ctx signals chk i hB hWb ha hK vs
        { f with memory := g₁.memory } g r h2
    | cons t S =>
      simp only [iterContWithFenceSys] at h2
      split at h2
      · obtain ⟨B', hB', h3⟩ := Expr.bind_ok h2
        obtain ⟨-, -, rfl⟩ := leaf_ok_u h3
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB'
        exact ⟨FenceSysCut.noFenceList_append (replayable_all_noFenceList hR) hr₁,
          FenceSysCut.noFenceList_append (noFenceList_units i hB vs) ha⟩
      · cases h2

private theorem dynKWithFenceSys_eq_dynK (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, FenceSysCut.noFenceList r → chk₁ r = chk₂ r)
    (i : Name) {B : List Statement} (hB : FenceSysCut.noFenceList B) {Wb₁ Wb₂ : Walk}
    (hWbEq : Wb₁ = Wb₂)
    (hWbNF : ∀ f g r, Wb₂.run f = .ok (g, r) → FenceSysCut.noFenceList r)
    {after : List Statement} (ha : FenceSysCut.noFenceList after)
    {K₁ K₂ : Walk} (hKEq : K₁ = K₂) :
    ∀ vs, dynKWithFenceSys ctx signals chk₁ i B Wb₁ after K₁ vs =
      dynK ctx signals chk₂ i B Wb₂ after K₂ vs
  | [] => hKEq
  | v :: vs => by
    have ih := dynKWithFenceSys_eq_dynK ctx signals chk₁ chk₂ hchk i hB hWbEq hWbNF ha hKEq vs
    have hrest : FenceSysCut.noFenceList (units i B vs ++ after) :=
      FenceSysCut.noFenceList_append (noFenceList_units i hB vs) ha
    subst hWbEq
    apply walk_ext_u <;> intro f
    · simp only [dynKWithFenceSys, dynK, scopeW, bind, Except.bind]
      cases hwb : Wb₁.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        dsimp only
        rw [iterContWithFenceSys_eq_iterCont ctx signals chk₁ chk₂ hchk i v hrest ih gr.1
          (hWbNF (enter f i v) gr.1 gr.2 hwb)]
    · simp only [dynKWithFenceSys, dynK, scopeW]
      cases hwb : Wb₁.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        dsimp only
        rw [iterContWithFenceSys_eq_iterCont ctx signals chk₁ chk₂ hchk i v hrest ih gr.1
          (hWbNF (enter f i v) gr.1 gr.2 hwb)]
    · simp only [dynKWithFenceSys, dynK, scopeW]
      cases hwb : Wb₁.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        dsimp only
        rw [iterContWithFenceSys_eq_iterCont ctx signals chk₁ chk₂ hchk i v hrest ih gr.1
          (hWbNF (enter f i v) gr.1 gr.2 hwb)]

private theorem walkLWithFenceSys_preserves_noFence_u (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, FenceSysCut.noFenceList l → FenceSysCut.noFenceList after →
      (∀ f g r, K.run f = .ok (g, r) → FenceSysCut.noFenceList r) →
      ∀ f g r, (walkLWithFenceSys ctx signals chk l after K lib).run f = .ok (g, r) →
        FenceSysCut.noFenceList r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hr
  cases l with
  | nil => exact hK f g r hr
  | cons s ss =>
    have hss : ∀ f' g' r', (walkLWithFenceSys ctx signals chk ss after K lib).run f' = .ok (g', r') →
        FenceSysCut.noFenceList r' :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha hK
    have hssa : FenceSysCut.noFenceList (ss ++ after) := FenceSysCut.noFenceList_append hl.2 ha
    change (walkSWithFenceSys ctx signals chk s (ss ++ after)
      (walkLWithFenceSys ctx signals chk ss after K lib) lib).run f = .ok (g, r) at hr
    cases s
    case branch c yes no =>
      simp only [walkSWithFenceSys] at hr
      split at hr
      · obtain ⟨-, -, rfl⟩ := leaf_ok_u hr
        exact ⟨hl.1, hssa⟩
      · split at hr
        · obtain ⟨b, -, hb⟩ := cond_ok_u (fun v hv => by
            cases v with
            | boolean b' => exact absurd rfl (hv b')
            | _ => rfl) hr
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hl.1.2 hssa hss f g r hb
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hl.1.1 hssa hss f g r hb
        · obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hr
          exact hss g₁ g r h1
    case loop bs it args body =>
      simp only [walkSWithFenceSys, plainWithFenceSys] at hr
      split at hr
      · obtain ⟨-, -, rfl⟩ := leaf_ok_u hr
        exact ⟨hl.1, hssa⟩
      · split at hr
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCellsWithFenceSys? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r0 rs0 =>
                  cases rs0 with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          obtain ⟨vs, -, hvs⟩ := Expr.bind_ok hr
          have hWb := ih (sizeOf B')
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            B' rfl [] (.leaf (chk []) []) hl.1 trivial
            (fun _ _ _ hlf => by obtain ⟨-, -, rfl⟩ := leaf_ok_u hlf; trivial)
          exact dynKWithFenceSys_preserves_noFence ctx signals chk i' hl.1 hWb hssa hss vs f g r hvs
        · split at hr
          · cases hr
          · obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hr
            exact hss g₁ g r h1
    all_goals
      simp only [walkSWithFenceSys, plainWithFenceSys] at hr
      split at hr
      · obtain ⟨-, -, rfl⟩ := leaf_ok_u hr
        exact ⟨hl.1, hssa⟩
      · split at hr
        · rename_i l' i' B' hdyn
          simp [dynamicCellsWithFenceSys?] at hdyn
        · split at hr
          · cases hr
          · obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hr
            exact hss g₁ g r h1

private theorem walkLWithFenceSys_eq_walkL_u (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, FenceSysCut.noFenceList r → chk₁ r = chk₂ r) :
    ∀ l after K, FenceSysCut.noFenceList l → FenceSysCut.noFenceList after →
      walkLWithFenceSys ctx signals chk₁ l after K lib =
        walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss : walkLWithFenceSys ctx signals chk₁ ss after K lib =
        walkL ctx signals chk₂ ss after K lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha
    have hssa : FenceSysCut.noFenceList (ss ++ after) := FenceSysCut.noFenceList_append hl.2 ha
    show walkSWithFenceSys ctx signals chk₁ s (ss ++ after)
        (walkLWithFenceSys ctx signals chk₁ ss after K lib) lib =
      walkS ctx signals chk₂ s (ss ++ after) (walkL ctx signals chk₂ ss after K lib) lib
    rw [hss]
    cases s
    case branch c yes no =>
      simp only [walkSWithFenceSys, walkS]
      rw [stopWithFenceSys_eq_stop signals hl.1]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after)) ⟨hl.1, hssa⟩]
      · rw [Cursor.anyNestedList_congr_fs (fun x hx => stopWithFenceSys_eq_stop signals hx) hl.1.1,
            Cursor.anyNestedList_congr_fs (fun x hx => stopWithFenceSys_eq_stop signals hx) hl.1.2]
        split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hl.1.2 hssa
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hl.1.1 hssa
          | _ => rfl
        · rfl
    case loop bs it args body =>
      simp only [walkSWithFenceSys, walkS, plainWithFenceSys, plain]
      rw [stopWithFenceSys_eq_stop signals hl.1]
      split
      · rw [hchk (_ :: (ss ++ after)) ⟨hl.1, hssa⟩]
      · rw [dynamicCellsWithFenceSys_eq_dynamicCells (threadScalarCells ctx.allocs) signals hl.1]
        cases hdyn : dynamicCells? (threadScalarCells ctx.allocs) signals (.loop bs it args body) with
        | none =>
          simp only
          rw [Cursor.anyNested_congr_fs (fun x hx => stopWithFenceSys_eq_stop signals hx) hl.1]
        | some x =>
          obtain ⟨l', i', B'⟩ := x
          have hBeq : B' = body := by
            unfold dynamicCells? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r0 rs0 =>
                  cases rs0 with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hleaf : Walk.leaf (chk₁ []) [] = Walk.leaf (chk₂ []) [] := by
            rw [hchk [] trivial]
          have hWbEq : walkLWithFenceSys ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib =
              walkL ctx signals chk₂ B' [] (.leaf (chk₂ []) []) lib := by
            rw [hleaf]
            exact ih (sizeOf B')
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              B' rfl [] _ hl.1 trivial
          have hWbNF : ∀ f g r,
              (walkL ctx signals chk₂ B' [] (.leaf (chk₂ []) []) lib).run f = .ok (g, r) →
              FenceSysCut.noFenceList r := by
            rw [← hWbEq]
            exact walkLWithFenceSys_preserves_noFence_u ctx signals chk₁ lib B' []
              (.leaf (chk₁ []) []) hl.1 trivial
              (fun _ _ _ hlf => by obtain ⟨-, -, rfl⟩ := leaf_ok_u hlf; trivial)
          simp only
          congr 1
          funext vs
          exact dynKWithFenceSys_eq_dynK ctx signals chk₁ chk₂ hchk i' hl.1 hWbEq hWbNF hssa rfl vs
    all_goals
      simp only [walkSWithFenceSys, walkS, plainWithFenceSys, plain]
      rw [stopWithFenceSys_eq_stop signals hl.1]
      split
      · rw [hchk (_ :: (ss ++ after)) ⟨hl.1, hssa⟩]
      · rw [dynamicCellsWithFenceSys_eq_dynamicCells (threadScalarCells ctx.allocs) signals hl.1]
        simp only [dynamicCells?]
        rw [Cursor.anyNested_congr_fs (fun x hx => stopWithFenceSys_eq_stop signals hx) hl.1]

private theorem walkWithFenceSys_preserves_noFence_u (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (lib : Ops.Library) (h : FenceSysCut.noFenceList p.todo)
    {f g : Expr.Frame} {r : List Statement}
    (hrun : (walkWithFenceSys ctx layout p lib).run f = .ok (g, r)) :
    FenceSysCut.noFenceList r := by
  cases hb : Macro.anyNestedList (Cursor.siteWithFenceSys p.signals) p.codeWithFenceSys
  · rw [walkWithFenceSys_flat hb] at hrun
    obtain ⟨g₀, -, hg⟩ := Walk.map_ok hrun
    have hg' : (g₀, p.restWithFenceSys) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    exact FenceSysCut.noFenceList_dropWhile h
  · rw [walkWithFenceSys_nested hb] at hrun
    obtain ⟨g₁, -, h1⟩ := Expr.bind_ok hrun
    exact walkLWithFenceSys_preserves_noFence_u ctx p.signals (checkWithFenceSys ctx layout p) lib
      p.todo [] (.leaf (checkWithFenceSys ctx layout p []) []) h trivial
      (fun _ _ _ hl => by obtain ⟨-, -, rfl⟩ := leaf_ok_u hl; trivial) g₁ g r h1

theorem walkWithFenceSys_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : FenceSysCut.noFenceList p.todo) :
    walkWithFenceSys ctx layout p lib = walk ctx layout p lib := by
  unfold walkWithFenceSys walk
  rw [Cursor.codeWithFenceSys_eq_code h]
  have hcode : FenceSysCut.noFenceList p.code := FenceSysCut.noFenceList_takeWhile h
  rw [Cursor.anyNestedList_congr_fs (fun s hs => Cursor.siteWithFenceSys_eq_site p.signals hs) hcode]
  split
  · congr 1
    have hleaf : Walk.leaf (checkWithFenceSys ctx layout p []) [] =
        Walk.leaf (check ctx layout p []) [] := by
      congr 1; funext f; exact checkWithFenceSys_eq_check_u ctx layout p (r := []) trivial f
    rw [hleaf]
    exact walkLWithFenceSys_eq_walkL_u ctx p.signals (checkWithFenceSys ctx layout p)
      (check ctx layout p) lib (fun r hr => funext (checkWithFenceSys_eq_check_u ctx layout p hr))
      p.todo [] _ h trivial
  · unfold Nested.flatWithFenceSys Nested.flat
    rw [Cursor.restWithFenceSys_eq_rest h,
      Cursor.checkedEffectWithFenceSys_eq_checkedEffect ctx layout lib h]

/-- **Exact frozen agreement (`Unroll`).** Whenever `p.todo` contains no `T.fence_sys` or
`T.fence_gpu`, `Unroll.programWithFenceSys` agrees identically with frozen `Unroll.program`
on both `segment` and `next` (with no extra loop-exclusion hypothesis). -/
theorem programWithFenceSys_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (h : FenceSysCut.noFenceList p.todo) :
    (programWithFenceSys ctx layout lib).segment (.ok p) =
      (program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithFenceSys ctx layout lib).next (.ok p) σ =
      (program ctx layout lib).next (.ok p) σ := by
  refine ⟨?_, fun σ => ?_⟩
  · simp only [programWithFenceSys, program, walkWithFenceSys_eq_walk ctx layout lib h]
  · simp only [programWithFenceSys, program, bind, Except.bind]
    have hw := walkWithFenceSys_eq_walk ctx layout lib h
    cases hrun : (walkWithFenceSys ctx layout p lib).run (p.frame σ) with
    | error e =>
      have hrun' : (walk ctx layout p lib).run (p.frame σ) = .error e := by rw [← hw]; exact hrun
      simp [hrun']
    | ok fr =>
      have hrun' : (walk ctx layout p lib).run (p.frame σ) = .ok fr := by rw [← hw]; exact hrun
      have hr : FenceSysCut.noFenceList fr.2 :=
        walkWithFenceSys_preserves_noFence_u ctx layout lib h hrun
      simp only [hrun']
      rw [cutInWithFenceSys_eq_cutIn ctx layout fr.1 hr]

end VeriTile.TileLang.Scale.Unroll

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- `Nested.threadLaunchAt` with `Unroll.threadLaunchLibWithFenceSys`. -/
noncomputable def threadLaunchAtWithFenceSys (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLibWithFenceSys env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

theorem threadLaunchAtWithFenceSys_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithFenceSys plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithFenceSys a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLibWithFenceSys_program (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) h

theorem threadLaunchAtWithFenceSys_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithFenceSys plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLibWithFenceSys_footprints (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

end VeriTile.TileLang.Scale.Nested

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.rowOf_fence_sys
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.rowOf_fence_gpu
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.fenceEvent_sys_eq
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.fenceEvent_gpu_eq
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.fenceEvent_sys_nonempty_error
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.fenceEvent_gpu_nonempty_error
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.fenceEvent_nonempty_args_error
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.fenceEvent_spec
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.plainFence_no_syncEdge_left
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.plainFence_no_syncEdge_right
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.plainFence_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.noFenceList_append
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.noFenceList_of_append
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.noFenceStmt_of_mem
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.noFenceList_takeWhile
#axiomsClean VeriTile.TileLang.Scale.FenceSysCut.noFenceList_dropWhile
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithFenceSys_fence_sys
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithFenceSys_fence_gpu
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithFenceSys_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithFenceSys_eq_site
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithFenceSys_fence_sys
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithFenceSys_fence_gpu
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithFenceSys_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithFenceSys_eq_resolveCut
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithFenceSys_memory
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveFenceSys_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveFenceSys_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveFenceSys_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveFenceSys_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveFenceSys_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithFenceSys_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithFenceSys_run
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithFenceSys_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.anyNested_congr_fs
#axiomsClean VeriTile.TileLang.Scale.Cursor.anyNestedList_congr_fs
#axiomsClean VeriTile.TileLang.Scale.Cursor.codeWithFenceSys_eq_code
#axiomsClean VeriTile.TileLang.Scale.Cursor.restWithFenceSys_eq_rest
#axiomsClean VeriTile.TileLang.Scale.Cursor.localPrefixWithFenceSys_eq_localPrefix
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithFenceSys_eq_effect
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithFenceSys_eq_cutAfter
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithFenceSys_eq_checkedEffect
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithFenceSys_eq_program
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithFenceSys_cut_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithFenceSys_run_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithFenceSys_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithFenceSys_footprints_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithFenceSys_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithFenceSys_eq_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithFenceSys_spec
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithFenceSys_site
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithFenceSys_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithFenceSys_rest
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithFenceSys_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithFenceSys_cut
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithFenceSys_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.nextWithFenceSys_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithFenceSys_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithFenceSys_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchWithFenceSys_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithFenceSys_eq_unitHead
#axiomsClean VeriTile.TileLang.Scale.Unroll.stopWithFenceSys_eq_stop
#axiomsClean VeriTile.TileLang.Scale.Unroll.dynamicCellsWithFenceSys_eq_dynamicCells
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithFenceSys_eq_cutIn
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithFenceSys_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithFenceSys_eq_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithFenceSys_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithFenceSys_footprints
