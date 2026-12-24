import VeriTile.TileLang.Scale.CursorNested

/-! UNSIGNED (#2804 F11). `T.thread_return()` in a TileScale thread body.

A return ends the thread: the rest of its body, with every site in it, is skipped.
`ThreadReturn.elim` gives this meaning by a source transformation before thread lowering. A
branch whose arm may return takes the statements after the branch into both arms, so each
remaining site sits under the branch condition. `ThreadReturn.uniformCheck` runs
`Nested.uniformCheck` on the result, so a CTA-wide barrier after a return under thread-dependent
control is refused as a site under a thread-divergent branch (DL-154). A return inside a loop
or a role is refused by name. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace ThreadReturn

def isReturn : Statement → Bool
  | .invoke `T.thread_return _ => Bool.true
  | _ => Bool.false

/-- A return anywhere in `ss`, at any depth. -/
def hasReturn (ss : List Statement) : Bool := Macro.anyNestedList isReturn ss

/-- DL-154. -/
def loopRefusal : String := "thread_return inside a loop or role"

/-- `elim ss k` is `ss` followed by `k`, with every return removed: a return drops the rest of
`ss` and all of `k`. -/
def elim : List Statement → List Statement → Except String (List Statement)
  | [], k => .ok k
  | .branch c yes no :: ss, k =>
    if hasReturn yes || hasReturn no then do
      let k' ← elim ss k
      return [.branch c (← elim yes k') (← elim no k')]
    else do return .branch c yes no :: (← elim ss k)
  | s :: ss, k =>
    if isReturn s then .ok []
    else if hasReturn [s] then .error loopRefusal
    else do return s :: (← elim ss k)
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic

theorem elim_nil (k : List Statement) : elim [] k = .ok k := by simp [elim]

/-- A return skips everything after it. -/
theorem elim_return (args : List Argument) (ss k : List Statement) :
    elim (.invoke `T.thread_return args :: ss) k = .ok [] := by
  simp [elim, isReturn]

/-- A branch with a return in an arm continues with the same statements in both arms. -/
theorem elim_branch {c : Value} {yes no ss k : List Statement}
    (h : (hasReturn yes || hasReturn no) = Bool.true) :
    elim (.branch c yes no :: ss) k =
      (do let k' ← elim ss k; return [.branch c (← elim yes k') (← elim no k')]) := by
  rw [elim]; simp [h]

/-- A body without a return is unchanged. -/
theorem elim_of_not_hasReturn : ∀ (ss k : List Statement), hasReturn ss = Bool.false →
    elim ss k = .ok (ss ++ k)
  | [], k, _ => by simp [elim]
  | s :: ss, k, h => by
    simp only [hasReturn, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    have ih := elim_of_not_hasReturn ss k h.2
    cases s with
    | branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
      simp [elim, hasReturn, h.1.1.2, h.1.2, ih, bind, Except.bind, pure, Except.pure]
    | _ =>
      simp_all [elim, isReturn, hasReturn, Macro.anyNestedList, Macro.anyNested, bind, Except.bind,
        pure, Except.pure]

/-- #2821's check extended to returns: `Nested.uniformCheck` on the body without returns. -/
def uniformCheck (body : List Statement) : Except String Unit := do
  Nested.uniformCheck (← elim body [])

theorem uniformCheck_ok {body : List Statement} (h : uniformCheck body = .ok ()) :
    ∃ b, elim body [] = .ok b ∧ Nested.uniformCheck b = .ok () := by
  unfold uniformCheck at h
  cases he : elim body [] with
  | error e => simp [he, bind, Except.bind] at h
  | ok b => exact ⟨b, rfl, by simpa [he, bind, Except.bind] using h⟩

theorem uniformCheck_of_not_hasReturn {body : List Statement} (h : hasReturn body = Bool.false) :
    uniformCheck body = Nested.uniformCheck body := by
  simp [uniformCheck, elim_of_not_hasReturn body [] h, bind, Except.bind]

/-! ## Thread launch -/

/-- `Nested.threadLaunch` on the body without returns. A refused body starts every
participant refused. -/
noncomputable def threadLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  match elim body [] with
  | .ok b => Nested.threadLaunch env σ threads b signals floats
  | .error e => { Nested.threadLaunch env σ threads body signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem threadLaunch_eq {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body b : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : elim body [] = .ok b) :
    threadLaunch env σ threads body signals floats = Nested.threadLaunch env σ threads b signals floats := by
  simp [threadLaunch, h]

/-- With a passing check, the starts are those of `Scale.threadLaunch` on the body without
returns. -/
theorem threadLaunch_start {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : uniformCheck body = .ok ()) :
    ∃ b, elim body [] = .ok b ∧ (threadLaunch env σ threads body signals floats).start =
      (Scale.threadLaunch env σ threads b signals floats).start := by
  obtain ⟨b, hb, hu⟩ := uniformCheck_ok h
  exact ⟨b, hb, by rw [threadLaunch_eq hb]; exact Nested.threadLaunch_start hu⟩

/-- A failing check refuses every participant. -/
theorem threadLaunch_refused {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : uniformCheck body = .error e) (actor : Agent) :
    (threadLaunch env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  unfold uniformCheck at h
  cases he : elim body [] with
  | error e' =>
    simp [he, bind, Except.bind] at h
    simp [threadLaunch, he, h]
  | ok b =>
    simp [he, bind, Except.bind] at h
    rw [threadLaunch_eq he]
    exact Nested.threadLaunch_refused h actor

end ThreadReturn
end VeriTile.TileLang.Scale
