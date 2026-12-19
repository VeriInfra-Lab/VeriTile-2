import VeriTile.Equiv.CrossFrontendSpec
import VeriTile.Equiv.SegmentCongruence
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#975 Item V-1 / #805), moved out of staging into `VeriTileEquiv`
(#2211). Segment-level cross-frontend comparison for both V1 equivalence
judgments:
1. Sequential segments inside `AlgKernel` (`crossFrontend_of_segmentAgree`),
   targeting the signed `CrossFrontendEquiv` via `GridEquiv.segment_congr`.
2. Distributed launch segments (`DistFrontendSemantics`, `DistSegmentProjection`,
   `DistCrossFrontendEquiv`, `distCrossFrontend_of_segmentAgree`,
   `distCrossFrontend_of_sameSegments`), targeting `DistEquiv` via
   `DistEquiv.segment_congr`.

Neither theorem requires syntactic equality of the lowered kernels, segments, or
launches; both rely on the real reachable-state segment congruences in
`VeriTile.Equiv.SegmentCongruence`. -/
namespace VeriTile.Equiv
open Triton Dist
noncomputable section

private theorem stmts_append_cf (R : RoundingModel) (a b : List Stmt) (s : BlockState) :
    stepStmtsR R (a ++ b) s = (stepStmtsR R a s).bind (stepStmtsR R b) := by
  induction a generalizing s with
  | nil => simp [stepStmtsR]
  | cons st ss ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s <;> simp [ih]

private theorem sourceSucceeds_cf {S : Type} {source : FrontendSemantics S}
    (proj : Projection source) {p : S} {k : AlgKernel} {R : RoundingModel} {s f : BlockState}
    (lowered : proj.lower p = some k) (run : execR R k s = some f) :
    ∃ u, source.run p R s = some u := by
  cases h : source.run p R s with
  | none =>
    have same := proj.adequate _ _ lowered R s
    simp [run, h] at same
  | some u => exact ⟨u, rfl⟩

/-- UNSIGNED (#975 Item V-1 / #805). Cross-frontend comparison for two sources
that lower to distinct `AlgKernel`s sharing a port signature, prefix `before`,
and suffix `after`, with segments `seg₁` and `seg₂` that agree at the state
reached after executing `before` from `s`. Uses the real
`GridEquiv.segment_congr` congruence without requiring `seg₁ = seg₂` or global
segment equality. Failed executions cannot witness equivalence. -/
theorem crossFrontend_of_segmentAgree {A B : Type}
    {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (right : Projection b) {p : A} {q : B}
    {R : RoundingModel} {s f : BlockState}
    (base : AlgKernel) (before seg₁ seg₂ after : List Stmt)
    (lp : left.lower p = some (splice base before seg₁ after))
    (rq : right.lower q = some (splice base before seg₂ after))
    (run : execR R (splice base before seg₁ after) s = some f)
    (agree : ∀ t, stepStmtsR R before s = some t →
      stepStmtsR R seg₁ t = stepStmtsR R seg₂ t) :
    CrossFrontendEquiv left right p q R s := by
  have heq :
      execR R (splice base before seg₁ after) s =
      execR R (splice base before seg₂ after) s := by
    simp only [execR, splice, stmts_append_cf]
    cases hbefore : stepStmtsR R before s with
    | none => rfl
    | some t => simp [agree t hbefore]
  have run₂ : execR R (splice base before seg₂ after) s = some f := heq.symm.trans run
  obtain ⟨li, lo⟩ := left.ports _ _ lp
  obtain ⟨ri, ro⟩ := right.ports _ _ rq
  refine ⟨splice base before seg₁ after, splice base before seg₂ after,
    lp, rq, li.symm.trans ri, lo.symm.trans ro,
    sourceSucceeds_cf left lp run, sourceSucceeds_cf right rq run₂, ?_⟩
  apply GridEquiv.segment_congr R base before seg₁ seg₂ after .single s
    (fun m i n => m ((a.outputs p).get i) n)
  intro entry t hentry hbefore
  cases hentry
  exact agree t hbefore

/-- UNSIGNED (#975 Item V-1 / #805). Observable distributed interface of a source
language, fixed independently of its lowering: declared physical output
addresses and the relation of complete final physical memories reachable from an
initial distributed state. -/
structure DistFrontendSemantics (S : Type) where
  outputs : S → List Addr
  complete : S → DistState → (Addr → MemCell) → Prop

/-- UNSIGNED (#975 Item V-1 / #805). Partial lowering from a distributed source
language to a `Dist.Launch P`. Adequacy requires full physical memory agreement
on complete runs (an extra write outside declared outputs still breaks
adequacy). -/
structure DistSegmentProjection {S P : Type} (source : DistFrontendSemantics S) where
  lower : S → Option (Launch P)
  adequate : ∀ p l, lower p = some l → ∀ s mem,
    (∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem) ↔
      source.complete p s mem

/-- UNSIGNED (#975 Item V-1 / #805). Distributed cross-frontend equivalence:
both sources lower, expose the same declared output addresses, each has at least
one complete run from `s`, and their complete outputs agree at every declared
output address under `DistEquiv`. -/
def DistCrossFrontendEquiv {A B P Q : Type}
    {a : DistFrontendSemantics A} {b : DistFrontendSemantics B}
    (left : DistSegmentProjection (P := P) a) (right : DistSegmentProjection (P := Q) b)
    (p : A) (q : B) (s : DistState) : Prop :=
  ∃ l₁ l₂, left.lower p = some l₁ ∧ right.lower q = some l₂ ∧
    a.outputs p = b.outputs q ∧
    (∃ mem₁, a.complete p s mem₁) ∧ (∃ mem₂, b.complete q s mem₂) ∧
    DistEquiv l₁ l₂ s (fun mem (i : Fin (a.outputs p).length) => mem ((a.outputs p).get i))

/-- UNSIGNED (#975 Item V-1 / #805). Cross-frontend comparison for two
distributed sources lowering to a shared event/topology skeleton with segment
maps `seg₁` and `seg₂` that agree (via `SegmentAgrees`) at every reachable ready
configuration of the left launch. Uses `DistEquiv.segment_congr` without
requiring `seg₁ = seg₂` or launch equality. Deadlocked launches with no complete
run are rejected. -/
theorem distCrossFrontend_of_segmentAgree {A B P : Type}
    {a : DistFrontendSemantics A} {b : DistFrontendSemantics B}
    (left : DistSegmentProjection (P := P) a) (right : DistSegmentProjection (P := P) b)
    {p : A} {q : B} {s : DistState} {sched : List Choice} {final : Config P}
    (skeleton : Launch P) (seg₁ seg₂ : Agent → P → Segment)
    (lp : left.lower p = some (replaceSegments skeleton seg₁))
    (rq : right.lower q = some (replaceSegments skeleton seg₂))
    (hOut : a.outputs p = b.outputs q)
    (hRun : Run (replaceSegments skeleton seg₁) ((replaceSegments skeleton seg₁).initial s)
      sched final)
    (hComp : Complete final)
    (agree : ∀ {path c}, Run (replaceSegments skeleton seg₁) (skeleton.initial s) path c →
      ∀ ag pc, c.pc ag = some (.ready pc) →
        SegmentAgrees (seg₁ ag pc) (seg₂ ag pc) c.mem) :
    DistCrossFrontendEquiv left right p q s := by
  have hFullEquiv :
      DistEquiv (replaceSegments skeleton seg₁) (replaceSegments skeleton seg₂) s id :=
    DistEquiv.segment_congr skeleton seg₁ seg₂ s id agree
  have hObsEquiv :
      DistEquiv (replaceSegments skeleton seg₁) (replaceSegments skeleton seg₂) s
        (fun mem (i : Fin (a.outputs p).length) => mem ((a.outputs p).get i)) :=
    DistEquiv.segment_congr skeleton seg₁ seg₂ s _ agree
  have hLeftComplete : a.complete p s final.mem.cell :=
    (left.adequate p _ lp s final.mem.cell).mp ⟨sched, final, hRun, hComp, rfl⟩
  have hRightRun :
      CompleteOutput (replaceSegments skeleton seg₂) s id final.mem.cell :=
    (hFullEquiv final.mem.cell).mp ⟨sched, final, hRun, hComp, rfl⟩
  have hRightComplete : b.complete q s final.mem.cell :=
    (right.adequate q _ rq s final.mem.cell).mp hRightRun
  exact ⟨replaceSegments skeleton seg₁, replaceSegments skeleton seg₂,
    lp, rq, hOut, ⟨final.mem.cell, hLeftComplete⟩, ⟨final.mem.cell, hRightComplete⟩, hObsEquiv⟩

/-- UNSIGNED (#975 Item V-1 / #805). Same-segments corollary: two distributed
sources lowering to the same skeleton and identical segment map `seg`, with a
complete run from `s`, satisfy `DistCrossFrontendEquiv`. -/
theorem distCrossFrontend_of_sameSegments {A B P : Type}
    {a : DistFrontendSemantics A} {b : DistFrontendSemantics B}
    (left : DistSegmentProjection (P := P) a) (right : DistSegmentProjection (P := P) b)
    {p : A} {q : B} {s : DistState} {sched : List Choice} {final : Config P}
    (skeleton : Launch P) (seg : Agent → P → Segment)
    (lp : left.lower p = some (replaceSegments skeleton seg))
    (rq : right.lower q = some (replaceSegments skeleton seg))
    (hOut : a.outputs p = b.outputs q)
    (hRun : Run (replaceSegments skeleton seg) ((replaceSegments skeleton seg).initial s)
      sched final)
    (hComp : Complete final) :
    DistCrossFrontendEquiv left right p q s :=
  distCrossFrontend_of_segmentAgree left right skeleton seg seg lp rq hOut hRun hComp
    (fun _ _ _ _ => ⟨rfl, rfl, rfl, rfl⟩)

#axiomsClean crossFrontend_of_segmentAgree
#axiomsClean distCrossFrontend_of_segmentAgree
#axiomsClean distCrossFrontend_of_sameSegments

end
end VeriTile.Equiv
