import VeriTile.Staging.Equiv.EquivSpec

/-! #246 (V2.1). Unsigned draft for #247. A source supplies its own ports and
execution semantics before a partial projection is chosen. A successful
projection must preserve execution (including failure) for every initial
state and rounding model. This is the interface for comparing one block;
the adapters for concrete frontend programs are obligations of #247.

Two vacuous instances are possible. With no declared outputs the observation
has an empty index type, so every pair of successful executions agrees on it.
A source interpreter can also ignore its program, in which case a constant
lowering can satisfy adequacy. Port lists are metadata: their agreement alone
does not establish that an interpreter reads its inputs or writes its outputs. -/
namespace VeriTile.Equiv
open Triton
noncomputable section

/-- Observable interface of a source language, fixed independently of its lowering. -/
structure FrontendSemantics (S : Type) where
  inputs : S → List RegionName
  outputs : S → List RegionName
  run : S → RoundingModel → BlockState → Option BlockState

/-- A partial lowering preserves the source ports and its execution on every accepted input. -/
structure Projection {S : Type} (source : FrontendSemantics S) where
  lower : S → Option AlgKernel
  ports : ∀ p k, lower p = some k →
    k.inputs = source.inputs p ∧ k.outputs = source.outputs p
  adequate : ∀ p k, lower p = some k → ∀ R s, execR R k s = source.run p R s

/-- Both sources lower, expose the same ordered ports, and succeed on the
specified input. Compare every cell of every source-declared output through
single-block GridEquiv. One ambient block has no other block to interfere with. -/
def CrossFrontendEquiv {A B : Type} {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (right : Projection b) (p : A) (q : B)
    (R : RoundingModel) (s : BlockState) : Prop :=
  ∃ k l, left.lower p = some k ∧ right.lower q = some l ∧
    a.inputs p = b.inputs q ∧ a.outputs p = b.outputs q ∧
    (∃ u, a.run p R s = some u) ∧ (∃ v, b.run q R s = some v) ∧
    GridEquiv R k l .single .single s
      (fun m i n => m ((a.outputs p).get i) n)

/-- If both lowerings produce the same algorithm and it succeeds on this
input, all its source-declared output cells agree. Failed common reductions
do not witness cross-frontend equivalence. -/
theorem crossFrontend_of_common {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (right : Projection b) (lp : left.lower p = some k)
    (rq : right.lower q = some k) (run : execR R k s = some f) :
    CrossFrontendEquiv left right p q R s := by
  obtain ⟨li, lo⟩ := left.ports _ _ lp
  obtain ⟨ri, ro⟩ := right.ports _ _ rq
  refine ⟨k, k, lp, rq, li.symm.trans ri, lo.symm.trans ro, ?_, ?_, ?_⟩
  · exact ⟨f, (left.adequate _ _ lp _ _).symm.trans run⟩
  · exact ⟨f, (right.adequate _ _ rq _ _).symm.trans run⟩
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
example (s : BlockState) : CrossFrontendEquiv lowering lowering 7 7 .triv s := by
  exact crossFrontend_of_common lowering lowering (p := 7) (q := 7) rfl rfl
    (write_runs s 7)

/-- A constant lowering cannot accept two sources with identical ports and different
semantics. This rejects the constant-projection probe from the V0.1 review. -/
example (p : Projection language) (n : Nat) (s : BlockState)
    (hl : p.lower 0 = some (write n)) (hr : p.lower 1 = some (write n)) : False := by
  have h := (p.adequate _ _ hl .triv s).symm.trans (p.adequate _ _ hr .triv s)
  have obs := congrArg (fun state : Option BlockState =>
    (state.bind fun final => (final.mem out 0).readAs .nat)) h
  change ((execR .triv (write 0) s).bind _) = ((execR .triv (write 1) s).bind _) at obs
  rw [write_runs, write_runs] at obs
  simp [BlockState.writeMemTyped] at obs

end Witness
end
end VeriTile.Equiv
