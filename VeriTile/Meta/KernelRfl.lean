import Lean

/-! Unsigned (#1491). Proof-side `kernel_rfl` tactic, outside the trusted frontend.

Closes an equality goal `lhs = rhs` (including goals whose head unfolds via `whnfR`
to an equality) by assigning `Eq.refl lhs` directly and leaving the definitional
equality check to the Lean kernel. The elaborator's own `whnf` / `isDefEq` blows up
on large source-run terms, whereas the kernel reduces them directly using only the
standard kernel checker (no `ofReduceBool`, no `implemented_by`, no extra axioms;
wrong goals are rejected by the kernel).

Replaces the duplicate `kernel_rfl` / `ring_kernel_rfl` tactics previously defined
locally in T04 (`WholePath.lean`) and D4 (`A2AConsumerProducer.lean`,
`RingConsumerCuts.lean`). -/

namespace VeriTile.Meta
open Lean Meta Elab Tactic

/-- Close an equality goal `lhs = rhs` with `Eq.refl lhs` and leave the definitional
check to the Lean kernel. -/
elab "kernel_rfl" : tactic => liftMetaFinishingTactic fun g => do
  let ty ← instantiateMVars (← g.getType)
  let eqTy ← if ty.eq?.isSome then pure ty else whnfR ty
  let some (_, lhs, _) := eqTy.eq? | throwError "kernel_rfl: the goal is not an equality"
  g.assign (← mkEqRefl lhs)

end VeriTile.Meta
