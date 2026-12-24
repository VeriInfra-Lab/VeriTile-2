import VeriTile.TileLang.Scale.ThreadLaunch
import VeriTile.TileLang.Exec.ThreadFill

/-! F10b (#2804). The per-thread library through the TileScale thread launch.

UNSIGNED. `threadLaunchAt` is `threadLaunch` with each thread's library set to
`Ops.threadLibraryAt`. `threadLaunch` itself keeps `libraryAt` as its default.

The chain `contractFor`, `invokeFx`, `stmtFx`/`stmtsFx`, `Cursor.effect`, `Cursor.after`,
`Cursor.checkedEffect`, `Cursor.program` and `threadLaunch` takes the library as an optional last
argument whose default is `libraryAt`, so every existing use keeps its meaning.

Agreement: the two launches have the same start, and the same segment and next event at every
cursor whose remaining statements invoke none of `T.fill`, `T.clear` and `T.copy`, at any depth
(`threadLaunchAt_agrees`). The condition is syntactic. It also excludes local-buffer fills, on
which the two libraries agree, because the space of a buffer is known only from the frame. -/
namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist

/-- UNSIGNED. A call of one of the three operators whose per-thread builder differs from
`libraryAt`. -/
def threadFillCall : Statement → Bool
  | .invoke n _ => n == `T.fill || n == `T.clear || n == `T.copy
  | _ => Bool.false

theorem anyNestedList_eq_false {p : Statement → Bool} :
    ∀ {l : List Statement}, Macro.anyNestedList p l = Bool.false ↔ ∀ s ∈ l, Macro.anyNested p s = Bool.false
  | [] => by simp [Macro.anyNestedList]
  | s :: ss => by simp [Macro.anyNestedList, anyNestedList_eq_false (l := ss)]

mutual
/-- UNSIGNED (F10b). Two libraries that build the same contract for every call outside `bad`
give the same footprinted statement on a statement with no `bad` call at any depth. -/
theorem stmtFx_lib_congr (ctx : Worker) {lib₁ lib₂ : Ops.Library} (bad : Statement → Bool)
    (h : ∀ n args f, bad (.invoke n args) = Bool.false →
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
        contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂) :
    ∀ s, Macro.anyNested bad s = Bool.false → stmtFx ctx s lib₁ = stmtFx ctx s lib₂
  | .assign dst x, _ => by cases dst <;> cases x <;> rfl
  | .annotate .., _ => rfl
  | .update .., _ => rfl
  | .invoke n args, hs => by
    have hb : bad (.invoke n args) = Bool.false := by simpa [Macro.anyNested] using hs
    have hc := fun f => h n args f hb
    simp only [stmtFx, invokeFx, hc]
  | .ret .., _ => rfl
  | .kernel .., _ => rfl
  | .role .., _ => rfl
  | .assertStatic .., _ => rfl
  | .breakLoop, _ => rfl
  | .continueLoop, _ => rfl
  | .whileLoop cond code, hs => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs
    simp only [stmtFx, stmtsFx_lib_congr ctx bad h code hs.2]
  | .branch cond yes no, hs => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs
    simp only [stmtFx, stmtsFx_lib_congr ctx bad h yes hs.1.2, stmtsFx_lib_congr ctx bad h no hs.2]
  | .loop bs iter args code, hs => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs
    simp only [stmtFx, stmtsFx_lib_congr ctx bad h code hs.2]

/-- UNSIGNED (F10b). The list form of `stmtFx_lib_congr`. -/
theorem stmtsFx_lib_congr (ctx : Worker) {lib₁ lib₂ : Ops.Library} (bad : Statement → Bool)
    (h : ∀ n args f, bad (.invoke n args) = Bool.false →
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
        contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂) :
    ∀ ss, Macro.anyNestedList bad ss = Bool.false → stmtsFx ctx ss lib₁ = stmtsFx ctx ss lib₂
  | [], _ => rfl
  | s :: ss, hs => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hs
    simp only [stmtsFx, stmtFx_lib_congr ctx bad h s hs.1, stmtsFx_lib_congr ctx bad h ss hs.2]
end

/-- A TileScale call binds the invoked name as its contract. -/
theorem tileOpAt_tileScale_contract {n : Name} {args : List Argument} {call : TileOpCall}
    (h : (Statement.invoke n args).tileOpAt .tileScale = .ok call) : call.contract = n := by
  unfold Statement.tileOpAt at h
  simp only [show (Mode.tileScale == Mode.tileLang) = Bool.false from rfl, Bool.false_eq_true,
    if_false, bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals (cases h; try rfl)

/-- Outside `T.fill`, `T.clear` and `T.copy` the per-thread library is `libraryAt`. -/
theorem threadLibraryAt_eq (mode support R plan) {n : Name}
    (h : (n == `T.fill || n == `T.clear || n == `T.copy) = Bool.false) :
    Ops.threadLibraryAt mode support R plan n = Ops.libraryAt mode support R n := by
  simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  unfold Ops.threadLibraryAt
  split
  · exact absurd rfl h1
  · exact absurd rfl h2
  · exact absurd rfl h3
  · rfl

/-- UNSIGNED (F10b). In TileScale mode the per-thread library and `libraryAt` build the same
contract for every call other than `T.fill`, `T.clear` and `T.copy`. -/
theorem contractFor_threadLibraryAt (ctx : Worker) (hm : ctx.mode = .tileScale)
    (plan : Ops.FillPlan) (n : Name) (args : List Argument) (f : Expr.Frame)
    (hn : threadFillCall (.invoke n args) = Bool.false) :
    contractFor ctx.toContext f (.invoke n args) ctx.agent
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) =
      contractFor ctx.toContext f (.invoke n args) ctx.agent := by
  unfold contractFor
  cases hc : (Statement.invoke n args).tileOpAt ctx.mode with
  | error e => rfl
  | ok call =>
    have he : call.contract = n := tileOpAt_tileScale_contract (hm ▸ hc)
    simp only [bind, Except.bind, he, threadLibraryAt_eq _ _ _ _ hn]

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

theorem code_free {bad : Statement → Bool} {p : Cursor}
    (hp : Macro.anyNestedList bad p.todo = Bool.false) : Macro.anyNestedList bad p.code = Bool.false :=
  anyNestedList_eq_false.2 fun s hs =>
    anyNestedList_eq_false.1 hp s ((List.takeWhile_sublist _).subset hs)

/-- UNSIGNED (F10b). Two libraries that agree outside `bad` give the same cursor effect when no
remaining statement makes a `bad` call. -/
theorem effect_lib_congr (ctx : Worker) {lib₁ lib₂ : Ops.Library} (bad : Statement → Bool)
    (h : ∀ n args f, bad (.invoke n args) = Bool.false →
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
        contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂)
    (p : Cursor) (hp : Macro.anyNestedList bad p.todo = Bool.false) :
    p.effect ctx lib₁ = p.effect ctx lib₂ := by
  unfold effect
  cases hl : p.localPrefix with
  | error _ => rfl
  | ok code =>
    have hc : code = p.code := by
      unfold localPrefix at hl
      split at hl <;> cases hl
      rfl
    subst hc
    simp only [stmtsFx_lib_congr ctx bad h _ (code_free hp)]

/-- UNSIGNED (F10b). The cursor program: same segment and same next event. -/
theorem program_lib_congr (ctx : Worker) {lib₁ lib₂ : Ops.Library} (bad : Statement → Bool)
    (h : ∀ n args f, bad (.invoke n args) = Bool.false →
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
        contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hp : ∀ p, pc = .ok p → Macro.anyNestedList bad p.todo = Bool.false) :
    (program ctx layout lib₁).segment pc = (program ctx layout lib₂).segment pc ∧
      ∀ σ, (program ctx layout lib₁).next pc σ = (program ctx layout lib₂).next pc σ := by
  cases pc with
  | error _ => exact ⟨rfl, fun _ => rfl⟩
  | ok p =>
    have he := effect_lib_congr ctx bad h p (hp p rfl)
    refine ⟨?_, fun σ => ?_⟩
    · simp only [program, checkedEffect, he]
    · simp only [program, after, bind, Except.bind, he]

end Cursor

/-- UNSIGNED (F10b, #2804). The TileScale thread launch with the per-thread library: `T.fill`
and `T.clear` on a shared or global buffer build the thread's share of the pinned partition
(`plan` states `(lo, n, v)` per buffer, DL-130); so does `T.copy` from global to global or from
shared to shared memory (F10c, the plan entry of the destination, DL-134). Any other `T.copy` into
shared or global memory and a fill of a fragment buffer are refused by name (DL-131), and so is `T.copy` into a fragment (DL-133). -/
noncomputable def threadLaunchAt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  threadLaunch env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan

/-- UNSIGNED (F10b, #2804). `threadLaunchAt` agrees with `threadLaunch`: the same start for every
actor, and the same segment and next event at every cursor whose remaining statements invoke
none of `T.fill`, `T.clear` and `T.copy`. -/
theorem threadLaunchAt_agrees (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (actor : Agent) (pc : Except String Cursor)
    (hp : ∀ p, pc = .ok p → Macro.anyNestedList threadFillCall p.todo = Bool.false) :
    (threadLaunchAt plan env σ threads body signals floats).start actor =
        (threadLaunch env σ threads body signals floats).start actor ∧
      ((threadLaunchAt plan env σ threads body signals floats).program actor).segment pc =
        ((threadLaunch env σ threads body signals floats).program actor).segment pc ∧
      ∀ s, ((threadLaunchAt plan env σ threads body signals floats).program actor).next pc s =
        ((threadLaunch env σ threads body signals floats).program actor).next pc s := by
  refine ⟨rfl, ?_⟩
  simp only [threadLaunchAt, threadLaunch, ScaleArgs.agentProgram]
  cases threads actor with
  | none => exact ⟨rfl, fun _ => rfl⟩
  | some a =>
    simp only
    split
    · exact Cursor.program_lib_congr a.worker threadFillCall
        (fun n args f hn => contractFor_threadLibraryAt a.worker rfl plan n args f hn)
        a.signalRegion pc hp
    · exact ⟨rfl, fun _ => rfl⟩

end VeriTile.TileLang.Scale
