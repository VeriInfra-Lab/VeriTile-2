import VeriTile.Dist.Segment
import VeriTile.TileLang.DSL.Expr
import VeriTile.TileLang.DSL.TileOps

/-! A5.1 (#95). The contract framework of the TileLang tile operators.

Signed by the user on 2026-12-13 (A5.1, #95): the seven definitions marked "Signed." and the
six theorems on `Contract.run` and `TileOpCall.run`. Not signed: `Expr.Region.cells`,
`Contract.Sound.frame` and the toy operators. The statements of A5.2, A5.3 and A5.5 are
proved in `VeriTile.TileLang.Ops.Copy`, `Ops.Gemm` and `Ops.Reduce` and are signed by #96,
#97 and #99.

A tile-operator call (`TileOpCall`, A3.6) is given a meaning by a `Contract`: the agent that
runs it, a precondition, its read and write footprints and its effect on the distributed state.
The execution rule (`Contract.run`) is: a call whose precondition fails is a failed execution
(`none`); otherwise it ends in the state the effect gives. A contract is therefore an S3
segment (`Contract.segment`), and a sound contract (`Contract.Sound`) is one whose segment has
sound footprints, so the S3 frame lemma applies to it.

A `Library` maps a pinned export, for example `` `T.copy ``, to the builder of its contract
from the calling agent, the buffer and scalar names in scope and the bound call. A call
without a library entry, or whose operands do not resolve, also fails execution
(`TileOpCall.run`). Execution never falls back to a meaning the contract does not state. -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist

namespace Expr

/-- UNSIGNED. The cells of a region: the base address of every element that
`Region.select` reaches with one point subscript per axis. -/
def Region.cells (r : Region) : Set Addr :=
  {p | ∃ (idx : List Nat) (d : Region),
    r.select (idx.map fun i => Subscript.point (Int.ofNat i)) = .ok d ∧ d.base = p}

end Expr

namespace Ops

/-- Signed. The contract of one tile-operator call. `agent` runs the call;
`pre σ` is its precondition in the state `σ` it starts in; `reads σ` and `writes σ` are
the cells it may read and may write; `effect σ` is the state it ends in when `pre σ` holds.
The precondition is decidable so that the execution rule is a plain `if`; the rule is
executable when the decidability instance and `effect` are. -/
structure Contract where
  agent : Agent
  pre : DistState → Prop
  [decPre : DecidablePred pre]
  reads : DistState → Set Addr
  writes : DistState → Set Addr
  effect : DistState → DistState

attribute [instance] Contract.decPre

/-- Signed. The execution rule: a call whose precondition fails is a failed
execution; otherwise it ends in the state its effect gives. -/
def Contract.run (k : Contract) (σ : DistState) : Option DistState :=
  if k.pre σ then some (k.effect σ) else none

/-- Signed. A contract as an S3 segment of its agent. -/
def Contract.segment (k : Contract) : Segment :=
  ⟨k.agent, k.run, k.reads, k.writes⟩

/-- Signed. A sound contract: its segment has sound footprints (S3.2). -/
def Contract.Sound (k : Contract) : Prop :=
  k.segment.FootprintSound

/-- Signed. Builds the contract of a call from the calling agent and the names in
scope (buffers as regions, scalars as values); an error is an operand that does not resolve. -/
abbrev Builder := Agent → List (Name × Expr.Scalar) → TileOpCall → Except String Contract

/-- Signed. The contract builder of each pinned export that has one. -/
abbrev Library := Name → Option Builder

/-- Signed. The execution rule of a call: it fails without a library entry for
its export, when its operands do not resolve, and when its contract's precondition fails. -/
def _root_.VeriTile.TileLang.TileOpCall.run (lib : Library) (agent : Agent)
    (names : List (Name × Expr.Scalar)) (c : TileOpCall) (σ : DistState) : Option DistState :=
  match lib c.contract with
  | none => none
  | some build =>
    match build agent names c with
    | .error _ => none
    | .ok k => k.run σ

/-- A call whose precondition fails is a failed execution. -/
theorem Contract.run_eq_none_of_not_pre (k : Contract) {σ : DistState} (h : ¬ k.pre σ) :
    k.run σ = none := by
  simp [Contract.run, h]

/-- A call whose precondition holds ends in the state its effect gives. -/
theorem Contract.run_eq_some_of_pre (k : Contract) {σ : DistState} (h : k.pre σ) :
    k.run σ = some (k.effect σ) := by
  simp [Contract.run, h]

/-- A call succeeds exactly when its precondition holds, and then ends in its effect. -/
theorem Contract.run_eq_some_iff (k : Contract) {σ σ' : DistState} :
    k.run σ = some σ' ↔ k.pre σ ∧ k.effect σ = σ' := by
  by_cases h : k.pre σ <;> simp [Contract.run, h]

/-- The frame lemma for a sound contract: a successful call changes no cell
outside its write footprint. -/
theorem Contract.Sound.frame {k : Contract} (h : k.Sound) {σ σ' : DistState}
    (hrun : k.run σ = some σ') {p : Addr} (hp : p ∉ k.writes σ) : σ'.cell p = σ.cell p :=
  Segment.frame h hrun hp

/-- A call of an export without a contract fails execution. -/
theorem _root_.VeriTile.TileLang.TileOpCall.run_unknown {lib : Library} {c : TileOpCall}
    (h : lib c.contract = none) (agent : Agent) (names : List (Name × Expr.Scalar))
    (σ : DistState) : c.run lib agent names σ = none := by
  simp [TileOpCall.run, h]

/-- A call whose contract builds runs by that contract. -/
theorem _root_.VeriTile.TileLang.TileOpCall.run_of_build {lib : Library} {c : TileOpCall}
    {build : Builder} (h : lib c.contract = some build) {agent : Agent}
    {names : List (Name × Expr.Scalar)} {k : Contract} (hk : build agent names c = .ok k)
    (σ : DistState) : c.run lib agent names σ = k.run σ := by
  simp [TileOpCall.run, h, hk]

/-- A call whose operands do not resolve fails execution. -/
theorem _root_.VeriTile.TileLang.TileOpCall.run_of_build_error {lib : Library} {c : TileOpCall}
    {build : Builder} (h : lib c.contract = some build) {agent : Agent}
    {names : List (Name × Expr.Scalar)} {e : String} (he : build agent names c = .error e)
    (σ : DistState) : c.run lib agent names σ = none := by
  simp [TileOpCall.run, h, he]

/-! ## Toy operators

The negative example of the acceptance: a toy operator with a false precondition fails
execution in every state, through the library as well. The second toy operator, with a true
precondition and no effect, succeeds and is sound, so the rule does not fail every call. -/

namespace Toy

/-- A toy contract whose precondition is false. -/
def never (a : Agent) : Contract :=
  { agent := a, pre := fun _ => False, reads := fun _ => ∅, writes := fun _ => ∅, effect := id }

/-- A toy contract that always succeeds and changes nothing. -/
def skip (a : Agent) : Contract :=
  { agent := a, pre := fun _ => True, reads := fun _ => ∅, writes := fun _ => ∅, effect := id }

/-- `Toy.never` for the export `Toy.never`, `Toy.skip` for `Toy.skip`, and a builder that
never resolves its operands for `Toy.unresolved`. -/
def library : Library
  | `Toy.never => some fun a _ _ => .ok (never a)
  | `Toy.skip => some fun a _ _ => .ok (skip a)
  | `Toy.unresolved => some fun _ _ _ => .error "unresolved operand"
  | _ => none

theorem never_fails (a : Agent) (σ : DistState) : (never a).run σ = none :=
  (never a).run_eq_none_of_not_pre not_false

theorem call_never_fails (a : Agent) (names : List (Name × Expr.Scalar))
    (ops : List (Name × Option Value)) (σ : DistState) :
    TileOpCall.run library a names ⟨`Toy.never, ops⟩ σ = none :=
  (TileOpCall.run_of_build rfl rfl σ).trans (never_fails a σ)

theorem call_skip_succeeds (a : Agent) (names : List (Name × Expr.Scalar))
    (ops : List (Name × Option Value)) (σ : DistState) :
    TileOpCall.run library a names ⟨`Toy.skip, ops⟩ σ = some σ :=
  (TileOpCall.run_of_build rfl rfl σ).trans ((skip a).run_eq_some_of_pre trivial)

theorem call_unresolved_fails (a : Agent) (names : List (Name × Expr.Scalar))
    (ops : List (Name × Option Value)) (σ : DistState) :
    TileOpCall.run library a names ⟨`Toy.unresolved, ops⟩ σ = none :=
  TileOpCall.run_of_build_error rfl rfl σ

theorem call_unknown_fails (a : Agent) (names : List (Name × Expr.Scalar))
    (ops : List (Name × Option Value)) (σ : DistState) :
    TileOpCall.run library a names ⟨`T.copy, ops⟩ σ = none :=
  TileOpCall.run_unknown rfl a names σ

/-- The toy contract that succeeds is sound for a CTA. -/
theorem skip_sound (c : Cta) : (skip (.cta c)).Sound where
  frame σ σ' h p _ := by
    obtain ⟨-, rfl⟩ := (skip (.cta c)).run_eq_some_iff.1 h; rfl
  confined σ σ' h := by
    obtain ⟨-, rfl⟩ := (skip (.cta c)).run_eq_some_iff.1 h
    exact ⟨⟨σ.block c.rank c.pid, (DistState.setBlock_block σ c.rank c.pid).symm⟩,
      fun _ _ _ => rfl⟩
  reads_determine σ₁ σ₂ _ hl := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    obtain ⟨-, rfl⟩ := (skip (.cta c)).run_eq_some_iff.1 h
    exact ⟨σ₂, (skip _).run_eq_some_of_pre trivial,
      fun _ h => by simp [Contract.segment, skip] at h, hl⟩

end Toy

end Ops
end VeriTile.TileLang
