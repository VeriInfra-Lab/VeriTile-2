import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Exec.Cta
import VeriTile.TileLang.Exec.Footprint
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #3066. The pin traces the body once. In both examples the first use of b
comes before its binding in that traversal. This test records the current
front-end admission and the distinct outcomes of the local CTA evaluator.

The scalar tx is specialized to 7. The two CTA indices select c independently.
Each execution starts afresh with A[0] = -97. There is no concurrent grid run.
After a front-end refusal lands the admission controls must flip. -/
namespace VeriTile.Tests.WhileBackedge
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
set_option maxRecDepth 10000
set_option maxHeartbeats 650000

private def body (conditional : Bool) : List Statement :=
  let bindB := Statement.assign (.variable `b) (.ident `tx)
  [ .assign (.variable `tx) (.integer 7),
    .assign (.variable `c) (.binary .eq (.ident `bx) (.integer 0)),
    .assign (.variable `i) (.integer 0),
    .whileLoop (.binary .lt (.ident `i) (.integer 2))
      [.branch (.binary .eq (.ident `i) (.integer 1))
        [.assign (.index `A [.atIndex (.integer 0)]) (.ident `b)] [],
       if conditional then .branch (.ident `c) [bindB] [] else bindB,
       .update (.variable `i) .add (.integer 1)] ]

private def program (conditional : Bool) : Program :=
  { mode := .tileScale
    layouts := []
    jit := some []
    definition := .direct
      { name := `backedge
        params := []
        body :=
          [ .assign (.variable `A) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.int32)])
          , .kernel [.pos (.integer 2), .keyword `threads (.integer 1)] [`bx] (body conditional)
          , .ret (.ident `A) ] } }

/-- Admission on main before the shared define-before-use check. -/
private def accepted (c : Bool) : Bool :=
  (Scale.scopedBody .tileScale [`A, `bx] (body c)).toOption.isSome &&
  (Scale.Nested.launchBody [`A, `bx] (body c)).toOption.isSome &&
  (program c).threadBody.toOption.isSome && (Exec.prepare (program c) 0).toOption.isSome

#guard accepted Bool.true
#guard accepted Bool.false

private def s : DistState := { DistState.single default with cell := fun _ => .of .int (-97) }
private def wrote := s.putCell ⟨.global 0, ⟨(`A).toString⟩, 0⟩ (.of .int 7)
private noncomputable def run (c : Bool) (bx : Nat) :=
  (program c).execCta .triv supportConservative ⟨0,[bx]⟩ s

open Exec
open private runCta from VeriTile.TileLang.Exec.Cta
open private execStmt_whileLoop execStmt_branch from VeriTile.TileLang.Exec.Footprint

private def launch (c : Bool) : Exec.Launch :=
  ⟨[2], [`bx], [(`A, .region ⟨⟨.global 0, ⟨(`A).toString⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩)], [], body c⟩

private theorem prepared (c : Bool) : Exec.prepare (program c) 0 = .ok (launch c) := by
  cases c <;> with_unfolding_all rfl

/-- PL1 with c true carries b from the first iteration and writes 7. -/
theorem pl1_true : run Bool.true 0 = .ok wrote := by
  unfold run Program.execCta
  rw [prepared]
  simp only [bind, Except.bind, runCta, launch, body, execStmts_cons, execStmts_nil,
    execStmt_assign, execStmt_update, execStmt_branch, execStmt_whileLoop]
  with_unfolding_all rfl
/-- PL1 with c false fails at the read, before any binding has executed. -/
theorem pl1_false : run Bool.true 1 = .error s!"unbound name {(`b : Name)}" := by
  unfold run Program.execCta
  rw [prepared]
  simp only [bind, Except.bind, runCta, launch, body, execStmts_cons, execStmts_nil,
    execStmt_assign, execStmt_update, execStmt_branch, execStmt_whileLoop]
  with_unfolding_all rfl
/-- PL2 carries the unconditional binding across the back-edge. -/
theorem pl2 : run Bool.false 1 = .ok wrote := by
  unfold run Program.execCta
  rw [prepared]
  simp only [bind, Except.bind, runCta, launch, body, execStmts_cons, execStmts_nil,
    execStmt_assign, execStmt_update, execStmt_branch, execStmt_whileLoop]
  with_unfolding_all rfl
#axiomsClean pl1_true
#axiomsClean pl1_false
#axiomsClean pl2
end VeriTile.Tests.WhileBackedge
