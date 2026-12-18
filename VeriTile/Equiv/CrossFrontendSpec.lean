import VeriTile.Equiv.RulesSound

/-! #246 (V2.1), the interface for #247 (user decision lists ae and ak of
2026-11-30 and 2026-12-01), moved out of staging into `VeriTileEquiv` (#2211).
The four declarations below marked "Signed (#246, V2.1)" are recorded in the
frozen tables. A source supplies its own ports and execution semantics before a
partial projection is chosen. A successful projection must preserve success and
the entire final memory for every initial state and rounding model. This is the
interface for comparing one block; the adapters for concrete frontend programs
are obligations of #247 (in `VeriTile.Equiv.CrossFrontend`). The same-segments
variant lives in `VeriTile.Equiv.CrossFrontendSegments` (#805).

Two vacuous instances are possible. With no declared outputs the observation
has an empty index type, so every pair of successful executions agrees on it.
A source interpreter can also ignore its program, in which case a constant
lowering can satisfy adequacy. Port lists are metadata: their agreement alone
does not establish that an interpreter reads its inputs or writes its outputs.
A lowering that leaves a changed cell in an undeclared temporary region is
still rejected, even if every declared output matches. -/
namespace VeriTile.Equiv
open Triton
noncomputable section

/-- Signed (#246, V2.1). Used by: #247. Observable interface of a source language,
fixed independently of its lowering. -/
structure FrontendSemantics (S : Type) where
  inputs : S → List RegionName
  outputs : S → List RegionName
  run : S → RoundingModel → BlockState → Option BlockState

/-- Signed (#246, V2.1). Used by: #247. A partial lowering preserves ports and agrees
on failure or the entire memory of successful executions. Source and target may use
different local registers. -/
structure Projection {S : Type} (source : FrontendSemantics S) where
  lower : S → Option AlgKernel
  ports : ∀ p k, lower p = some k →
    k.inputs = source.inputs p ∧ k.outputs = source.outputs p
  adequate : ∀ p k, lower p = some k → ∀ R s,
    (execR R k s).map BlockState.mem = (source.run p R s).map BlockState.mem

/-- Signed (#246, V2.1). Used by: #247. Both sources lower, expose the same ordered
ports, and succeed on the specified input. Compare every cell of every source-declared
output through single-block GridEquiv. One ambient block has no other block to
interfere with. -/
def CrossFrontendEquiv {A B : Type} {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (right : Projection b) (p : A) (q : B)
    (R : RoundingModel) (s : BlockState) : Prop :=
  ∃ k l, left.lower p = some k ∧ right.lower q = some l ∧
    a.inputs p = b.inputs q ∧ a.outputs p = b.outputs q ∧
    (∃ u, a.run p R s = some u) ∧ (∃ v, b.run q R s = some v) ∧
    GridEquiv R k l .single .single s
      (fun m i n => m ((a.outputs p).get i) n)

private theorem sourceSucceeds {source : FrontendSemantics S} (proj : Projection source)
    (lowered : proj.lower p = some k) (run : execR R k s = some f) :
    ∃ u, source.run p R s = some u := by
  cases h : source.run p R s with
  | none =>
    have same := proj.adequate _ _ lowered R s
    simp [run, h] at same
  | some u => exact ⟨u, rfl⟩

/-- Signed (#246, V2.1). Used by: #247. If both lowerings produce the same algorithm
and it succeeds on this input, all its source-declared output cells agree. Failed
common reductions do not witness cross-frontend equivalence. -/
theorem crossFrontend_of_sameAlg {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (right : Projection b) (lp : left.lower p = some k)
    (rq : right.lower q = some k) (run : execR R k s = some f) :
    CrossFrontendEquiv left right p q R s := by
  obtain ⟨li, lo⟩ := left.ports _ _ lp
  obtain ⟨ri, ro⟩ := right.ports _ _ rq
  refine ⟨k, k, lp, rq, li.symm.trans ri, lo.symm.trans ro, ?_, ?_, ?_⟩
  · exact sourceSucceeds left lp run
  · exact sourceSucceeds right rq run
  · exact fun _ => Iff.rfl

section Witness
private def out : RegionName := "out"
private def write (n : Nat) : AlgKernel :=
  ⟨[], [out], [.store .nat [] (.region out (.constNat 0)) (.constNat n) .none]⟩
private def language : FrontendSemantics Nat where
  inputs _ := []
  outputs _ := [out]
  run n := fun R s => execR R (write n) s
private def lowering : Projection language where
  lower n := some (write n)
  ports _ _ h := by cases h; exact ⟨rfl,rfl⟩
  adequate _ _ h := by cases h; intros; rfl

private theorem write_runs (s : BlockState) (n : Nat) :
    execR .triv (write n) s = some (s.writeMemTyped .nat out 0 n) := by
  rw [execR_triv]
  simp [write, exec, stepStmts, stepStmt]

/-- Two accepted calls and a nonempty observable output; each single block
stores 7. The witness exercises the projection and its comparison theorem. -/
theorem crossFrontend_storeSeven (s : BlockState) : CrossFrontendEquiv lowering lowering 7 7 .triv s := by
  exact crossFrontend_of_sameAlg lowering lowering (p := 7) (q := 7) rfl rfl
    (write_runs s 7)

/-- A constant lowering cannot accept two sources with identical ports and different
semantics. This rejects the constant-projection probe from the V0.1 review. -/
example (p : Projection language) (n : Nat) (s : BlockState)
    (hl : p.lower 0 = some (write n)) (hr : p.lower 1 = some (write n)) : False := by
  have h := (p.adequate _ _ hl .triv s).symm.trans (p.adequate _ _ hr .triv s)
  have obs := congrArg (fun m => m.bind fun mem => (mem out 0).readAs .nat) h
  change (((execR .triv (write 0) s).map BlockState.mem).bind _) =
    (((execR .triv (write 1) s).map BlockState.mem).bind _) at obs
  rw [write_runs, write_runs] at obs
  simp [BlockState.writeMemTyped] at obs

private def withReg (n : Nat) : AlgKernel :=
  {(write n) with body := (write n).body ++ [.assign .nat [] "scratch" (.constNat 3)]}

private theorem reg_runs (R : RoundingModel) (s : BlockState) (n : Nat) :
    execR R (withReg n) s = some ((s.writeMemTyped .nat out 0 n).setReg "scratch" .nat [] (Tile.scalar 3)) := by
  simp [withReg, write, execR, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR]

/-- A real extra local assignment preserves the full final memory for every model and state. -/
private def regProjection : Projection language where
  lower n := some (withReg n)
  ports _ _ h := by cases h; exact ⟨rfl,rfl⟩
  adequate n _ h R s := by
    cases h
    rw [reg_runs]
    change _ = (execR R (write n) s).map BlockState.mem
    simp [write, execR, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR]
    rfl

/-- The accepted register client actually has different complete states. -/
example : regProjection.lower 7 = some (withReg 7) ∧
    execR .triv (withReg 7) default ≠ language.run 7 .triv default := by
  refine ⟨rfl, ?_⟩
  intro eq
  change execR .triv (withReg 7) default = execR .triv (write 7) default at eq
  rw [reg_runs, write_runs] at eq
  have obs := congrArg (fun s : Option BlockState => s.bind fun t => t.regs .nat [] "scratch") eq
  simp [BlockState.writeMemTyped] at obs

private def temp : RegionName := "undeclared"
private def withTemp : AlgKernel :=
  {(write 7) with body := (write 7).body ++ [.store .nat [] (.region temp (.constNat 0)) (.constNat 1) .none]}
private def zeros : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat 0 }

/-- Observing just the declared region, at every offset, misses the extra store. -/
example : (execR .triv withTemp zeros).map (fun f => f.mem out) =
    (language.run 7 .triv zeros).map (fun f => f.mem out) := by
  simp [language, execR_triv, exec, withTemp, write, stepStmts, stepStmt,
    BlockState.writeMemTyped, temp, out]

/-- Full final memory catches the physical cell outside the declared output. -/
example (proj : Projection language) : proj.lower 7 ≠ some withTemp := by
  intro accepted
  have same := proj.adequate 7 withTemp accepted .triv zeros
  have obs := congrArg (fun m => m.bind fun mem => (mem temp 0).readAs .nat) same
  simp [language, execR_triv, exec, withTemp, write, stepStmts, stepStmt,
    BlockState.writeMemTyped, temp, out, zeros] at obs

/-- A failing source and a successful lowering may have matching declared ports. -/
private def failing : FrontendSemantics Unit :=
  ⟨fun _ => [], fun _ => [out], fun _ _ _ => none⟩

example (proj : Projection failing) : proj.lower () ≠ some (write 7) := by
  intro accepted
  have same := proj.adequate () (write 7) accepted .triv zeros
  simp [failing, write_runs] at same

/-- The converse failure mismatch: this lowering reads an uninitialized register. -/
private def needsRegister : AlgKernel :=
  ⟨[], [out], [.assign .nat [] "value" (.ref .nat [] "missing")]⟩

example (proj : Projection language) : proj.lower 7 ≠ some needsRegister := by
  intro accepted
  have same := proj.adequate 7 needsRegister accepted .triv (default : BlockState)
  change (execR .triv needsRegister default).map _ = (execR .triv (write 7) default).map _ at same
  rw [write_runs] at same
  have missing : (default : BlockState).regs .nat [] "missing" = none := rfl
  simp [execR_triv, exec, needsRegister, stepStmts, stepStmt, missing] at same


end Witness
end
end VeriTile.Equiv
