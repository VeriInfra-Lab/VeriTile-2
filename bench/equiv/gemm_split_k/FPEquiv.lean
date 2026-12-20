import bench.equiv.gemm_split_k.Proofs.Orders
import VeriTile.Triton.Float.TermModel
import VeriTile.Triton.Float.ReportedAdmission

/-! FP32 numerical comparison after both complete grid launches.
The two reported rules are explicit premises. The chosen term backend for a
discarded FP32 atomic is also explicit. No IEEE or device law is introduced. -/
namespace VeriTile.Bench.GemmSplitK
open Triton Equiv FP.Equational
noncomputable section

def assoc := FP.ReportedAdmission.fp32_add_assoc.bind associateLHS associateRHS
def comm := FP.ReportedAdmission.fp32_add_commute.bind commuteLHS commuteRHS
def rules := [assoc,comm]

variable {α : Type} [Inhabited α]

/-- Model the arithmetic of the single discarded-result FP32 atomic by an FP32
addition on the real storage channel. Loads return the existing FP32 value.
Other atomic operations stay unavailable. -/
def fpModel (plans : Schedules) : FP.Structural.Algebra (Term α) :=
  { algebra plans with fp32Load := id, atomicAdd := fun dtype => if dtype = .real then some Term.add else none }

def terms : Ops (FP.Structural.Cell (Term α)) (Term α) where
  read x := x.read .real
  pack x := .mk .real x
  cancel := fun _ => rfl
  add := Term.add
  mul x y := .app (.binary (some .fp32) .real .mul) [x,y]

abbrev State (α : Type) := FP.Structural.State (Term α)

def job (plans : Schedules) (k : ComputeKernel) (s : State α)
    {size parts : Nat} (t : State α) (i : Ix size parts) :=
  FP.Structural.exec (fpModel plans) k
    {s with mem := t.mem, pids := i.toPids, numPids := (grid size parts).toNumPids}

def fpRun (plans : Schedules) (k : ComputeKernel) (s : State α)
    {size parts : Nat} (order : BlockOrder (.grid (grid size parts))) : Option (State α) :=
  match order with
  | .grid xs _ _ => xs.foldlM (job plans k s) s

def realizes (plans : Schedules) (k : ComputeKernel) (N parts : Nat) (α : Type) [Inhabited α] : Prop :=
  ∀ t : State α, ∃ f, FP.Structural.exec (fpModel plans) k t = some f ∧
    f.mem = terms.effect t.mem N (t.pids 0) parts (t.pids 1)

set_option maxHeartbeats 2400000

open FP.Structural in
theorem fpBlocks (plans : Schedules) (N : Nat) (hN : 0 < N) (α : Type) [Inhabited α] :
    realizes plans (whole N) N 1 α ∧ realizes plans (splitK N) N 2 α := by
  constructor
  all_goals
    intro t
    simp [whole,splitK,gemmKernel,splitKernel,FP.Structural.exec,run,step,
      evalExpr, evalComputeOp, evalOp_unfold, numeric, numericEq, hN.ne', bop, integralFloorDiv, integralMod,
      store, atomicAdd, atomicAddition, TileShape.allIndices, Region.cast, ComputeDType.eraseDType,
      fpModel,algebra]
    funext r o
    simp [FP.Structural.State.write,Ops.effect,Ops.update,Ops.lane,terms,
      Term.add,Nat.add_mul,Nat.add_assoc]

omit [Inhabited α] in
theorem reorder {rules : Spec.Assumptions ComputeStmt}
    (ha : Spec.Derivation rules associateLHS associateRHS)
    (hc : Spec.Derivation rules commuteLHS commuteRHS)
    (seed a b c d : Term α) :
    let orig := (((seed.add a).add b).add c).add d
    let x := a.add b
    let y := c.add d
    TermEq rules orig ((seed.add x).add y) ∧ TermEq rules orig ((seed.add y).add x) := by
  have forward : TermEq rules ((((seed.add a).add b).add c).add d)
      ((seed.add (a.add b)).add (c.add d)) :=
    .trans (.addAssociate ha _ _ _) (.addCongr (.addAssociate ha _ _ _) (.refl _))
  exact ⟨forward, .trans forward (.trans (.addAssociate ha _ _ _)
    (.trans (.addCongr (.refl _) (.addCommute hc _ _)) (.symm (.addAssociate ha _ _ _))))⟩

/-- V3.3, #251. Arbitrary legal orders on both sides. The structural programs
execute successfully, and each pair of C cells is related under precisely the
reported FP32 ADD-ASSOC and ADD-COMMUTE rules. -/
theorem gemm_splitK_fp32
    (ha : Spec.EvidenceValidated assoc.rule assoc.evidence)
    (hc : Spec.EvidenceValidated comm.rule comm.evidence)
    (plans : Schedules) {M N : Nat} (_m : 0 < M) (_n : 0 < N)
    (s : State α) (left : BlockOrder (.grid (grid (M*N) 1)))
    (right : BlockOrder (.grid (grid (M*N) 2))) :
    ∃ f g, fpRun plans (whole N) s left = some f ∧ fpRun plans (splitK N) s right = some g ∧
      ∀ j : Fin (M*N), TermEq rules ((f.mem "C" j.val).read .real)
        ((g.mem "C" j.val).read .real) := by
  have a : Spec.Derivation rules associateLHS associateRHS :=
    .atom assoc (by simp [rules]) (FP.ReportedAdmission.fp32_add_assoc.admit _ _ ha)
  have c : Spec.Derivation rules commuteLHS commuteRHS :=
    .atom comm (by simp [rules]) (FP.ReportedAdmission.fp32_add_commute.admit _ _ hc)
  cases left with
  | grid xs nx ax =>
    cases right with
    | grid ys ny ay =>
      obtain ⟨L,R⟩ := fpBlocks plans N _n α
      obtain ⟨f,hf,x⟩ := terms.fold FP.Structural.State.mem (job plans (whole N) s)
        N (fun t i => L _) xs s
      obtain ⟨g,hg,y⟩ := terms.fold FP.Structural.State.mem (job plans (splitK N) s)
        N (fun t i => R _) ys s
      refine ⟨f,g,hf,hg,fun j => ?_⟩
      change TermEq rules (terms.read (f.mem "C" j.val)) (terms.read (g.mem "C" j.val))
      rw [x, y, oneVisit j _ nx ax]
      let p := terms.lane s.mem N j.val
      have both := reorder a c (terms.read (s.mem "C" j.val)) (p 0) (p 1) (p 2) (p 3)
      rcases twoVisits j _ ny ay with e|e
      · rw [e]; exact both.1
      · rw [e]; exact both.2

/-- Readback form for the rule auditor. Success for both sides is proved in
`gemm_splitK_fp32`; the executor uniquely determines each output. -/
theorem fp32_cell
    (ha : Spec.EvidenceValidated assoc.rule assoc.evidence)
    (hc : Spec.EvidenceValidated comm.rule comm.evidence)
    (plans : Schedules) {M N : Nat} (m : 0 < M) (n : 0 < N)
    (s : State α) (left : BlockOrder (.grid (grid (M*N) 1)))
    (right : BlockOrder (.grid (grid (M*N) 2))) {f g : State α}
    (l : fpRun plans (whole N) s left = some f)
    (r : fpRun plans (splitK N) s right = some g) (j : Fin (M*N)) :
    TermEq rules ((f.mem "C" j.val).read .real) ((g.mem "C" j.val).read .real) := by
  obtain ⟨x,y,hx,hy,h⟩ := gemm_splitK_fp32 ha hc plans m n s left right
  rw [l] at hx
  rw [r] at hy
  cases hx
  cases hy
  exact h j

#axiomsClean gemm_splitK_fp32

/--
info: FP assumptions used by fp32_cell:
---
info:   add_assoc
---
info:   add_commute
-/
#guard_msgs in
#print_fp_assumptions fp32_cell


end
end VeriTile.Bench.GemmSplitK
