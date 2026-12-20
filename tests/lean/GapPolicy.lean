import VeriTile.Triton.Float.Refine

/-! Known limitation (#6). Omitting the policy on either compute-facing
API checks the projected algorithm alone, with or without rounding.
An explicit contract adds an opaque evidence obligation. The port supplies
no external checker here. These tests neither discharge that obligation
nor cover platform assumptions. Revisit these expectations on a port
that changes the defaults or provides a checker. -/

namespace VeriTile.Tests.GapPolicy
open VeriTile.Triton ComputeKernel

variable (k l : ComputeKernel) (post : AlgSpec) (rel : BlockState → BlockState → BlockState → Prop)
  (R : RoundingModel) (c : ComputeGapContract)

example : GapPolicy.Holds .ignore = True := rfl
example : GapPolicy.Holds (.require c) = ExternalChecked c := rfl

example : k.ComputeCorrect post = (True ∧ k.ProjectedCorrect post) := rfl
example : k.ComputeRefine l rel = (True ∧ k.ProjectedRefine l rel) := rfl
example : ComputeCorrectR R k post = (True ∧ AlgorithmCorrect R k post) := rfl
example : ComputeRefineR R k l rel = (True ∧ ProjectedRefineR R k l rel) := rfl

example : k.ComputeCorrect post (.require c) =
    (ExternalChecked c ∧ k.ProjectedCorrect post) := rfl
example : k.ComputeRefine l rel (.require c) =
    (ExternalChecked c ∧ k.ProjectedRefine l rel) := rfl
example : ComputeCorrectR R k post (.require c) =
    (ExternalChecked c ∧ AlgorithmCorrect R k post) := rfl
example : ComputeRefineR R k l rel (.require c) =
    (ExternalChecked c ∧ ProjectedRefineR R k l rel) := rfl

end VeriTile.Tests.GapPolicy
