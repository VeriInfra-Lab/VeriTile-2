import VeriTile.TileLang.Scale.WalkFacts

/-! #2804 P10. Walk provenance and name preservation on a small cursor body: a thread-count
declaration, a branch whose `yes` arm hides a barrier, and a final barrier. -/
namespace TileScaleWalkFactsTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def sync : Statement := .invoke `T.sync_threads []

private def isSync : Statement → Bool
  | .invoke n [] => n == `T.sync_threads
  | _ => Bool.false

private def armSync : Statement :=
  Statement.branch (Value.ident `flag)
    [Statement.assign (Place.variable `x) (Value.integer 1), sync] []

private def body : List Statement :=
  [SyncCut.declareThreads 256, armSync, Statement.assign (Place.variable `y) (Value.integer 2), sync]

-- The barrier names are not source identifiers; the source names are.
#guard sourceIdentifier SyncCut.phaseName == Bool.false
#guard sourceIdentifier SyncCut.threadsName == Bool.false
#guard sourceIdentifier `x && sourceIdentifier `y
-- The body binds the thread count and the two source names, never the phase.
#guard Macro.rebindsList body == [SyncCut.threadsName, `x, `y]
-- Every site of the body, nested ones included, is `T.sync_threads()`.
#guard !Macro.anyNestedList
  (fun s => Cursor.site [] s && !isSync s) body

/-- The two stops of the body: inside the `yes` arm, and at the final barrier. -/
example : Leaves body [sync] :=
  .drop (.arm (b := Bool.true) (.drop (.drop (.drop (.refl _)))))
example : Leaves body [sync, Statement.assign (Place.variable `y) (Value.integer 2), sync] :=
  .drop (.arm (b := Bool.true) (.drop (.refl _)))

section
variable {ctx : Worker} {lib : Ops.Library} {layout : Addr → Option Frontend.SignalRegion.Reading}
  {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement}

/-- A walk of a cursor holding `body` keeps the barrier phase. -/
example (hp : p.todo = body) (h : (Nested.walk ctx layout p lib).run f = .ok (g, s :: ss)) :
    SyncCut.phaseOf g.names = SyncCut.phaseOf f.names :=
  Nested.walk_phaseOf h (by rw [hp]; decide +kernel)

/-- It stops only at a barrier, and what it leaves is reached from `body`. -/
example (hp : p.todo = body) (hsig : p.signals = [])
    (h : (Nested.walk ctx layout p lib).run f = .ok (g, s :: ss)) :
    isSync s = Bool.true ∧ Leaves body (s :: ss) := by
  obtain ⟨hq, hs⟩ := Nested.walk_head h (q := fun s => Cursor.site [] s &&
    !isSync s) (by rw [hp]; decide +kernel)
  rw [hsig] at hs
  refine ⟨?_, hp ▸ Nested.walk_leaves h⟩
  simpa [hs] using hq

/-- Names the body does not bind keep their value, through the internal-name form too. -/
example (hp : p.todo = [Statement.assign (Place.variable `y) (Value.integer 2), sync])
    (h : (Nested.walk ctx layout p lib).run f = .ok (g, s :: ss)) :
    g.names.lookup SyncCut.threadsName = f.names.lookup SyncCut.threadsName :=
  Nested.walk_lookup_internal h (by rw [hp]; decide +kernel) sourceIdentifier_threadsName

/-- A tuple assignment binds only its targets, so the barrier phase is kept. -/
example (h : Expr.step f (Statement.assign (Place.unpack [`a, `b])
    (Value.tuple [Value.integer 1, Value.integer 2])) = .ok g) :
    g.names.lookup SyncCut.phaseName = f.names.lookup SyncCut.phaseName :=
  (step_names h).lookup (by decide +kernel)

/-- The thread-count declaration binds 256. -/
example (h : (stmtFx ctx (SyncCut.declareThreads 256) lib).run f = .ok g) :
    SyncCut.threadsOf g.names = .ok 256 := by
  simp only [SyncCut.threadsOf, stmtFx_assign_integer h]
  rfl

end
end TileScaleWalkFactsTests
