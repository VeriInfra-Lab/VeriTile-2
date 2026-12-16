import VeriTile.Triton.DSL
import VeriTile.Triton.Float.StructuralIO
import VeriTile.Triton.Float.TermModel
import VeriTile.Triton.Float.ReportedAdmission
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Equiv.RulesSound

/-! Reduction reordering (#242). The signed `reorder` statement of V1.1 (#237,
decision list bx) with its proof, moved from staging: two kernels that expose
addition trees related by the caller's rule moves are upstream-equivalent
(`≡[R]`, `KernelIO₁` view) under exactly that rule table.

On top of it, split-K, Stream-K and pairwise-tree reductions are each
equivalent to the sequential loop over the same lanes under any table that
derives the association law. The six-lane kernel instances use the reported
FP32 `add_assoc` rule and nothing else; with the empty table each claim is
refuted, because no step of `≡[[]]` changes the term stored in the output cell.
A schedule that changes the lane order (needs the exchange rule) and multi-program
split-K with atomics are not covered here. No generic Stream-K chunk generator from
(tiles, iterations, workers) is given: the Stream-K case is one hand-cut instance
of `chunked`.

The last section carries these derivations to the V0 judgment through the
signed one-way bridge `grid_single_rules` / `dist_single_rules`, with a
`RulesSound` instance for kernels that compute trees with one leaf sequence.
That instance holds under every rounding model, because the V0 execution of
these kernels has no rounding event: `.alg .fp32` erases to `.real`
arithmetic, and the only rounding sites of `execR` are float casts and
narrowing stores. A kernel that rounds each partial sum to FP32 is outside the
fragment; for it the same reassociation is refuted under a non-trivial
rounding model and holds under `RoundingModel.triv`. -/

namespace VeriTile.Equiv.Optimization
open Triton Dist
noncomputable section

namespace Reduction
open FP.Equational

/-- Rebracketing and local exchanges preserve the leaves, including padding.
Only the specific move used needs a derivation in the caller's upstream
compute-statement table. A no-op schedule needs no numerical rule. -/
inductive Moves (rules : Spec.Assumptions ComputeStmt) : ReductionTree n → ReductionTree n → Prop where
  | same (a) : Moves rules a a
  | associate (law : Spec.Derivation rules associateLHS associateRHS) (a b c) :
      Moves rules (.add (.add a b) c) (.add a (.add b c))
  | exchange (law : Spec.Derivation rules commuteLHS commuteRHS) (a b) :
      Moves rules (.add a b) (.add b a)
  | inside : Moves rules a b → Moves rules c d → Moves rules (.add a c) (.add b d)
  | reverse : Moves rules a b → Moves rules b a
  | compose : Moves rules a b → Moves rules b c → Moves rules a c

theorem Moves.terms {a b : ReductionTree n} (moves : Moves rules a b)
    (xs : Fin n → Term α) (zero : Term α) :
    TermEq rules (a.expand xs zero).eval (b.expand xs zero).eval := by
  induction moves with
  | same => exact .refl _
  | associate law _ _ _ => exact .addAssociate law _ _ _
  | exchange law _ _ => exact .addCommute law _ _
  | inside _ _ ih₁ ih₂ => exact TermEq.addCongr ih₁ ih₂
  | reverse _ ih => exact .symm ih
  | compose _ _ ih₁ ih₂ => exact .trans ih₁ ih₂

/-- The two actual executions expose the trees of their floating outputs.
The leaves are shared input terms at each output position; scratch frames and
successful execution hold for every input and every upstream addition schedule. -/
def Exposes (lhs rhs : KernelIO₁) (a b : ReductionPlan n) : Prop :=
  FP.Structural.IO₁PrivateScratch lhs ∧ FP.Structural.IO₁PrivateScratch rhs ∧
  ∀ (α : Type) [Inhabited α] (schedules : Schedules) (s : FP.Structural.State (Term α)),
    ∃ x y, FP.Structural.exec (algebra schedules) lhs.kernel s = some x ∧
      FP.Structural.exec (algebra schedules) rhs.kernel s = some y ∧
      FP.Structural.IO₁Frame lhs s x ∧ FP.Structural.IO₁Frame rhs s y ∧
      ∀ j : Fin lhs.Bout, ∃ (xs : Fin n → Term α) (zero : Term α),
        x.mem lhs.out (lhs.write (s.pids 0) + j.val) = .mk .real (a.tree.expand xs zero).eval ∧
        y.mem rhs.out (rhs.write (s.pids 0) + j.val) = .mk .real (b.tree.expand xs zero).eval

/-- #242. Split-K, Stream-K and sequential/tree schedules select plans and
fill `Exposes` for their own kernels. The conclusion is upstream's
implementation equivalence under exactly the supplied rule table. -/
theorem reorder (lhs rhs : KernelIO₁) (a b : ReductionPlan n)
    (rules : Spec.Assumptions ComputeStmt)
    (_outputNonempty : 0 < lhs.Bout) (signature : FP.Structural.io₁Signature lhs = FP.Structural.io₁Signature rhs)
    (exposes : Exposes lhs rhs a b) (moves : Moves rules a.tree b.tree) :
    Spec.Equiv lhs rhs rules := by
  apply Spec.FloatingPoint.ofNumerical (structural := FP.Structural.IO₁Equiv) rfl signature
  obtain ⟨lp, rp, run⟩ := exposes
  refine ⟨lp, rp, fun α _ schedules s => ?_⟩
  obtain ⟨x, y, hx, hy, fx, fy, observed⟩ := run α schedules s
  refine ⟨x, y, hx, hy, fun j => ?_, fx, fy⟩
  obtain ⟨xs, zero, l, r⟩ := observed j
  exact ⟨.real, _, _, l, r, moves.terms xs zero⟩

#print_fp_assumptions reorder

private def inputName : RegionName := "x"
private def outputName : RegionName := "reduced"

private def copyScalar (src dst : RegionName) : ComputeKernel := triton {
  x := tl.load($(src) + 0, dtype=tl.float32)
  tl.store($(dst) + 0, x)
}

private def scalarIO : KernelIO₁ where
  kernel := copyScalar inputName outputName
  inp := inputName
  out := outputName
  Bin := 1
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

private def singletonPlan : ReductionPlan 1 where
  tree := .input 0
  padding := 0
  valid := by decide

open FP.Structural in
private theorem scalarRun {α : Type} [Inhabited α] (model : FP.Structural.Algebra α)
    (s : FP.Structural.State α) :
    ∃ f v, FP.Structural.exec model scalarIO.kernel s = some f ∧
      f.mem outputName 0 = .mk .real v ∧ FP.Structural.IO₁Frame scalarIO s f := by
  simp [scalarIO, copyScalar, FP.Structural.exec, FP.Structural.run, FP.Structural.step, FP.Structural.IO₁Frame, evalExpr, evalComputeOp, evalOp_unfold,
    FP.Structural.store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType]
  intro r o hout
  exact (State.write_other _ outputName r 0 o _ hout).trans rfl

/-- The headline's premises are jointly inhabited with a real scalar load
and store, a nonempty output window, one input leaf and the empty rule set. -/
theorem reorderPremises :
    0 < scalarIO.Bout ∧ FP.Structural.io₁Signature scalarIO = FP.Structural.io₁Signature scalarIO ∧
    Exposes scalarIO scalarIO singletonPlan singletonPlan ∧
    Moves [] singletonPlan.tree singletonPlan.tree := by
  refine ⟨by decide, rfl, ⟨by simp [FP.Structural.IO₁PrivateScratch, scalarIO],
    by simp [FP.Structural.IO₁PrivateScratch, scalarIO], ?_⟩, .same _⟩
  intro α _ plans s
  obtain ⟨f, v, hf, hv, frame⟩ := scalarRun (algebra plans) s
  refine ⟨f, f, hf, hf, frame, frame, fun j => ?_⟩
  have hj : j.val = 0 := Nat.lt_one_iff.mp j.isLt
  refine ⟨fun _ => v, v, ?_, ?_⟩ <;> simpa [scalarIO, singletonPlan, ReductionTree.expand,
    SumTree.eval, hj] using hv

/-- The syntax-only ComputeStmt adapter has no strict certificates. An empty
table cannot change these scalar operation trees. This says nothing about
strict rewrites in a different guarded numerical adapter. -/
private theorem emptySyntax {a b : List ComputeStmt} (h : Spec.Derivation [] a b) : a = b := by
  induction h with
  | refl => rfl
  | atom _ member _ => cases member
  | symm _ ih => exact ih.symm
  | trans _ _ a b => exact a.trans b
  | frame _ _ _ ih => rw [ih]
  | strict proof => exact proof.elim

private def leftName {d sh} (e : ComputeExpr d sh) : Option RegName :=
  match e with
  | .compute (.alg _ (.add _ _ (.ref _ _ reg) _)) => some reg
  | _ => none

theorem emptyMoves {a b : ReductionTree n} (path : Moves [] a b) : a = b := by
  induction path with
  | same => rfl
  | associate law _ _ _ => cases emptySyntax law
  | exchange law _ _ =>
    have eq := emptySyntax law
    simp [commuteLHS, commuteRHS, fragment, plus, scalarRef] at eq
    have bad := congrArg leftName eq
    exact False.elim ((by decide : (some "a" : Option RegName) ≠ some "b") bad)
  | inside _ _ hx hy => rw [hx, hy]
  | reverse _ ih => exact ih.symm
  | compose _ _ hx hy => exact hx.trans hy

example : ¬ Moves [] (.add (.input (0 : Fin 2)) (.input 1))
    (.add (.input 1) (.input 0)) := by
  intro h
  cases emptyMoves h


/-- A nontrivial reassociation has exactly the evidence obligation carried by
the upstream reported FP32 rule. No unconditional floating-point law is added. -/
def reportedRule := FP.ReportedAdmission.fp32_add_assoc.bind associateLHS associateRHS

theorem reportedDerivation (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Derivation [reportedRule] associateLHS associateRHS :=
  .atom reportedRule (by simp) (FP.ReportedAdmission.fp32_add_assoc.admit _ _ evidence)

#print_fp_assumptions reportedDerivation

theorem reportedAssociation (a b c : ReductionTree n)
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Moves [reportedRule] (.add (.add a b) c) (.add a (.add b c)) :=
  .associate (reportedDerivation evidence) a b c

namespace ThreeInputs

private def readAt (i : Nat) : Op .real [] := .load .real (.region "x" (.constNat i)) .none
private def grouped (left : Bool) : Op .real [] :=
  if left then plus (plus (readAt 0) (readAt 1)) (readAt 2)
  else plus (readAt 0) (plus (readAt 1) (readAt 2))

private def io (left : Bool) : KernelIO₁ where
  kernel := .mk ["x"] ["y"] [.store .real [] (.region "y" (.constNat 0))
    (.compute (.alg .fp32 (grouped left))) .none]
  inp := "x"
  out := "y"
  Bin := 3
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

private def plan (left : Bool) : ReductionPlan 3 where
  tree := if left then .add (.add (.input 0) (.input 1)) (.input 2)
    else .add (.input 0) (.add (.input 1) (.input 2))
  padding := 0
  valid := by cases left <;> decide

private def inputs {α : Type} [Inhabited α] (s : FP.Structural.State (Term α))
    (i : Fin 3) : Term α := (s.mem "x" i.val).read .real

private theorem runThree {α : Type} [Inhabited α] (plans : Schedules)
    (s : FP.Structural.State (Term α)) (left : Bool) :
    ∃ f, FP.Structural.exec (algebra plans) (io left).kernel s = some f ∧
      f.mem "y" 0 = .mk .real ((plan left).tree.expand (inputs s) default).eval ∧
      FP.Structural.IO₁Frame (io left) s f := by
  open FP.Structural in
  cases left <;>
    simp [io, grouped, readAt, plus, FP.Structural.exec, run, FP.Structural.step, evalExpr, evalComputeOp, evalOp_unfold,
      numeric, bop, store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType,
      inputs, plan, ReductionTree.expand, SumTree.eval, Term.add, algebra, IO₁Frame]
  all_goals
    intro r o hout
    exact FP.Structural.State.write_other _ _ _ _ _ _ hout

/-- Both kernels expose their distinct addition trees on the same three physical inputs. -/
theorem exposesThree : Exposes (io Bool.true) (io Bool.false) (plan Bool.true) (plan Bool.false) := by
  refine ⟨by simp [FP.Structural.IO₁PrivateScratch, io],
    by simp [FP.Structural.IO₁PrivateScratch, io], ?_⟩
  intro α _ schedules s
  obtain ⟨x, hx, xout, xf⟩ := runThree schedules s Bool.true
  obtain ⟨y, hy, yout, yf⟩ := runThree schedules s Bool.false
  refine ⟨x, y, hx, hy, xf, yf, fun j => ⟨inputs s, default, ?_, ?_⟩⟩
  all_goals
    have hj : j.val = 0 := Nat.lt_one_iff.mp j.isLt
    first | simpa [io, hj] using xout | simpa [io, hj] using yout

/-- Reassociation of the two real FP32 kernels requires validation of the reported rule. -/
theorem threeTermReorder
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (io Bool.true) (io Bool.false) [reportedRule] :=
  reorder (io Bool.true) (io Bool.false) _ _ [reportedRule] (by decide) rfl exposesThree
    (reportedAssociation (.input 0) (.input 1) (.input 2) evidence)

#axiomsClean exposesThree
#axiomsClean threeTermReorder
#print_fp_assumptions threeTermReorder

end ThreeInputs

/-! Two outputs per program at a `pid`-dependent window: program `pid` reads
`x[6·pid .. 6·pid+5]` and writes `y[2·pid]` and `y[2·pid+1]`, each the sum of its
own three inputs, grouped left in one kernel and right in the other.

Free parameter of the signed `reorder` row: `KernelIO₁.read` (here `pid * 6`). The
statement does not constrain it: neither `reorder` nor `Exposes` nor `IO₁Equiv` ties it
to the kernel's actual loads, which enter only the signature equality (with `pid * 3`
this witness still builds). Binding it is deferred to the fusion/tiling round (owner,
2026-12-05, decision list bx follow-up). -/
namespace TwoOutputs

private def inputAt (k : Nat) : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat 6)) (.constNat k)
private def outputAt (k : Nat) : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat 2)) (.constNat k)
private def readAt (k : Nat) : Op .real [] := .load .real (.region "x" (inputAt k)) .none
private def grouped (left : Bool) (base : Nat) : Op .real [] :=
  if left then plus (plus (readAt base) (readAt (base + 1))) (readAt (base + 2))
  else plus (readAt base) (plus (readAt (base + 1)) (readAt (base + 2)))

private def io (left : Bool) : KernelIO₁ where
  kernel := .mk ["x"] ["y"]
    [.store .real [] (.region "y" (outputAt 0)) (.compute (.alg .fp32 (grouped left 0))) .none,
     .store .real [] (.region "y" (outputAt 1)) (.compute (.alg .fp32 (grouped left 3))) .none]
  inp := "x"
  out := "y"
  Bin := 6
  Bout := 2
  read := fun pid => pid * 6
  write := fun pid => pid * 2

private def plan (left : Bool) : ReductionPlan 3 where
  tree := if left then .add (.add (.input 0) (.input 1)) (.input 2)
    else .add (.input 0) (.add (.input 1) (.input 2))
  padding := 0
  valid := by cases left <;> decide

private def inputs {α : Type} [Inhabited α] (s : FP.Structural.State (Term α)) (base : Nat)
    (i : Fin 3) : Term α := (s.mem "x" (s.pids 0 * 6 + base + i.val)).read .real

private theorem runTwo {α : Type} [Inhabited α] (plans : Schedules)
    (s : FP.Structural.State (Term α)) (left : Bool) :
    ∃ f, FP.Structural.exec (algebra plans) (io left).kernel s = some f ∧
      f.mem "y" (s.pids 0 * 2 + 0) = .mk .real ((plan left).tree.expand (inputs s 0) default).eval ∧
      f.mem "y" (s.pids 0 * 2 + 1) = .mk .real ((plan left).tree.expand (inputs s 3) default).eval ∧
      FP.Structural.IO₁Frame (io left) s f := by
  open FP.Structural in
  cases left <;>
    simp [io, grouped, readAt, inputAt, outputAt, plus, FP.Structural.exec, run, FP.Structural.step,
      evalExpr, evalComputeOp, evalOp_unfold,
      numeric, bop, store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType,
      inputs, plan, ReductionTree.expand, SumTree.eval, Term.add, algebra, IO₁Frame]
  all_goals
    intro r o h
    rw [FP.Structural.State.write_other _ _ _ _ _ _ (h.imp_right fun h => h.2),
      FP.Structural.State.write_other _ _ _ _ _ _ (h.imp_right fun h => h.1)]

/-- Both two-output kernels expose their distinct addition trees at both output
positions; each program reads its own six inputs and writes its own two cells. -/
theorem exposesTwo : Exposes (io Bool.true) (io Bool.false) (plan Bool.true) (plan Bool.false) := by
  refine ⟨by simp [FP.Structural.IO₁PrivateScratch, io],
    by simp [FP.Structural.IO₁PrivateScratch, io], ?_⟩
  intro α _ schedules s
  obtain ⟨x, hx, x0, x1, xf⟩ := runTwo schedules s Bool.true
  obtain ⟨y, hy, y0, y1, yf⟩ := runTwo schedules s Bool.false
  refine ⟨x, y, hx, hy, xf, yf, fun j => ?_⟩
  match j with
  | ⟨0, _⟩ => exact ⟨inputs s 0, default, by simpa [io] using x0, by simpa [io] using y0⟩
  | ⟨1, _⟩ => exact ⟨inputs s 3, default, by simpa [io] using x1, by simpa [io] using y1⟩

/-- Reassociation of the two two-output FP32 kernels requires validation of the reported rule. -/
theorem twoOutputReorder
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (io Bool.true) (io Bool.false) [reportedRule] :=
  reorder (io Bool.true) (io Bool.false) _ _ [reportedRule] (by decide) rfl exposesTwo
    (reportedAssociation (.input 0) (.input 1) (.input 2) evidence)

#axiomsClean exposesTwo
#axiomsClean twoOutputReorder

end TwoOutputs

/-! ## Schedules that only reassociate (#242)

Split-K, Stream-K and a pairwise tree visit the lanes of one output in the
same left-to-right order as a sequential loop; they differ only in bracketing.
Any two such trees are related by the upstream association rule alone. Neither
the exchange rule nor a zero identity is used: padding leaves stay where they are,
and a schedule that changes the lane order is outside this section. -/

namespace Reassociate

/-- The tree of one entry of `ReductionTree.leaves`. -/
def leafTree : Option (Fin n) → ReductionTree n
  | some i => .input i
  | none => .zero

/-- Right comb of a nonempty leaf sequence. -/
def fromLeaves : List (Option (Fin n)) → ReductionTree n
  | [] => .zero
  | [l] => leafTree l
  | l :: m :: ms => .add (leafTree l) (fromLeaves (m :: ms))

/-- The leaves of `t`, as a right comb, in front of `rest`. -/
def toRight : ReductionTree n → ReductionTree n → ReductionTree n
  | .input i, rest => .add (.input i) rest
  | .zero, rest => .add .zero rest
  | .add a b, rest => toRight a (toRight b rest)

/-- Right-comb normal form. -/
def comb : ReductionTree n → ReductionTree n
  | .input i => .input i
  | .zero => .zero
  | .add a b => toRight a (comb b)

theorem leaves_ne_nil (t : ReductionTree n) : t.leaves ≠ [] := by
  induction t with
  | input => simp [ReductionTree.leaves]
  | zero => simp [ReductionTree.leaves]
  | add a b iha _ => simp [ReductionTree.leaves, iha]

theorem fromLeaves_cons (l : Option (Fin n)) {ls : List (Option (Fin n))} (h : ls ≠ []) :
    fromLeaves (l :: ls) = .add (leafTree l) (fromLeaves ls) := by
  cases ls with
  | nil => exact absurd rfl h
  | cons => rfl

theorem toRight_fromLeaves (t : ReductionTree n) {ls : List (Option (Fin n))} (h : ls ≠ []) :
    toRight t (fromLeaves ls) = fromLeaves (t.leaves ++ ls) := by
  induction t generalizing ls with
  | input i => exact (fromLeaves_cons (some i) h).symm
  | zero => exact (fromLeaves_cons none h).symm
  | add a b iha ihb =>
    rw [toRight, ihb h, iha (by simp [h]), ReductionTree.leaves, List.append_assoc]

theorem comb_eq (t : ReductionTree n) : comb t = fromLeaves t.leaves := by
  induction t with
  | input => rfl
  | zero => rfl
  | add a b _ ihb => rw [comb, ihb, toRight_fromLeaves a (leaves_ne_nil b), ReductionTree.leaves]

variable {rules : Spec.Assumptions ComputeStmt}

theorem moves_toRight (law : Spec.Derivation rules associateLHS associateRHS)
    (t rest : ReductionTree n) : Moves rules (.add t rest) (toRight t rest) := by
  induction t generalizing rest with
  | input => exact .same _
  | zero => exact .same _
  | add a b iha ihb =>
    exact .compose (.associate law a b rest) (.compose (.inside (.same a) (ihb rest)) (iha _))

theorem moves_comb (law : Spec.Derivation rules associateLHS associateRHS)
    (t : ReductionTree n) : Moves rules t (comb t) := by
  induction t with
  | input => exact .same _
  | zero => exact .same _
  | add a b _ ihb => exact .compose (.inside (.same a) ihb) (moves_toRight law a (comb b))

end Reassociate

/-- Two trees with the same leaf sequence, padding included, are related by the
association rule alone. -/
theorem Moves.ofLeaves {rules : Spec.Assumptions ComputeStmt}
    (law : Spec.Derivation rules associateLHS associateRHS) {a b : ReductionTree n}
    (same : a.leaves = b.leaves) : Moves rules a b := by
  have h : Reassociate.comb a = Reassociate.comb b := by
    rw [Reassociate.comb_eq, Reassociate.comb_eq, same]
  exact .compose (Reassociate.moves_comb law a) (h ▸ .reverse (Reassociate.moves_comb law b))

/-- Lanes accumulated left to right from `first`: `((x₀ + x₁) + …) + xₖ`. -/
def sequential (first : Fin n) (rest : List (Fin n)) : ReductionTree n :=
  rest.foldl (fun acc i => .add acc (.input i)) (.input first)

/-- Contiguous nonempty chunks `(first lane, other lanes)`, each reduced
sequentially by one worker; the partial sums are then added in chunk order.
Split-K cuts the lanes of an output into chunks of equal width. Stream-K splits
all iterations of all tiles evenly over its workers, which cuts one tile into the
uneven pieces that different workers own, when its fix-up adds them in this
order; a fix-up in another order (for example through atomics) changes the lane
order and needs the exchange rule. -/
def chunked (first : Fin n × List (Fin n)) (rest : List (Fin n × List (Fin n))) :
    ReductionTree n :=
  rest.foldl (fun acc c => .add acc (sequential c.1 c.2)) (sequential first.1 first.2)

/-- One level of a tree reduction: adjacent subtrees are added, an odd last one is carried. -/
def pairUp : List (ReductionTree n) → List (ReductionTree n)
  | a :: b :: rest => .add a b :: pairUp rest
  | xs => xs

def pairLevels : Nat → List (ReductionTree n) → List (ReductionTree n)
  | 0, xs => xs
  | k + 1, xs => pairLevels k (pairUp xs)

/-- Pairwise tree reduction of `first :: rest`. `rest.length` levels leave a
single subtree; the fold only covers the shape of the definition. -/
def pairwise (first : Fin n) (rest : List (Fin n)) : ReductionTree n :=
  match pairLevels rest.length ((first :: rest).map .input) with
  | t :: ts => ts.foldl (fun acc u => .add acc u) t
  | [] => .zero

theorem foldl_add_leaves {β : Type} (f : β → ReductionTree n) (t : ReductionTree n) (xs : List β) :
    (xs.foldl (fun acc x => .add acc (f x)) t).leaves = t.leaves ++ xs.flatMap (fun x => (f x).leaves) := by
  induction xs generalizing t with
  | nil => simp
  | cons x xs ih => simp [ih, ReductionTree.leaves, List.append_assoc]

theorem flatMap_some (l : List (Fin n)) : l.flatMap (fun i => [some i]) = l.map some := by
  induction l with
  | nil => rfl
  | cons i l ih => simp [ih]

theorem sequential_leaves (first : Fin n) (rest : List (Fin n)) :
    (sequential first rest).leaves = some first :: rest.map some := by
  simp [sequential, foldl_add_leaves (fun i => ReductionTree.input i), ReductionTree.leaves,
    flatMap_some]

theorem chunked_leaves (first : Fin n × List (Fin n)) (rest : List (Fin n × List (Fin n))) :
    (chunked first rest).leaves =
      some first.1 :: (first.2 ++ rest.flatMap (fun c => c.1 :: c.2)).map some := by
  simp [chunked, foldl_add_leaves (fun c : Fin n × List (Fin n) => sequential c.1 c.2),
    sequential_leaves, List.map_flatMap]

theorem pairUp_leaves : (xs : List (ReductionTree n)) →
    (pairUp xs).flatMap ReductionTree.leaves = xs.flatMap ReductionTree.leaves
  | a :: b :: rest => by simp [pairUp, ReductionTree.leaves, pairUp_leaves rest]
  | [_] => rfl
  | [] => rfl

theorem pairLevels_leaves (k : Nat) (xs : List (ReductionTree n)) :
    (pairLevels k xs).flatMap ReductionTree.leaves = xs.flatMap ReductionTree.leaves := by
  induction k generalizing xs with
  | zero => rfl
  | succ k ih => rw [pairLevels, ih, pairUp_leaves]

theorem pairwise_leaves (first : Fin n) (rest : List (Fin n)) :
    (pairwise first rest).leaves = some first :: rest.map some := by
  have h := pairLevels_leaves rest.length ((first :: rest).map ReductionTree.input)
  unfold pairwise
  split
  · rename_i t ts heq
    rw [heq] at h
    have h' : t.leaves ++ ts.flatMap ReductionTree.leaves = some first :: rest.map some := by
      simpa [ReductionTree.leaves, List.flatMap_map, flatMap_some] using h
    rw [foldl_add_leaves (fun u => u)]
    exact h'
  · rename_i heq
    rw [heq] at h
    simp [ReductionTree.leaves] at h

variable {rules : Spec.Assumptions ComputeStmt}

/-- #242. Two exposed schedules with the same leaf sequence are upstream
implementation-equivalent under any rule table that derives the association law. -/
theorem reassociate (lhs rhs : KernelIO₁) (a b : ReductionPlan n)
    (law : Spec.Derivation rules associateLHS associateRHS)
    (outputNonempty : 0 < lhs.Bout)
    (signature : FP.Structural.io₁Signature lhs = FP.Structural.io₁Signature rhs)
    (exposes : Exposes lhs rhs a b) (same : a.tree.leaves = b.tree.leaves) :
    Spec.Equiv lhs rhs rules :=
  reorder lhs rhs a b rules outputNonempty signature exposes (Moves.ofLeaves law same)

/-- #242. Split-K and Stream-K: a chunked schedule against the sequential loop
over the same lanes. -/
theorem chunked_equiv (lhs rhs : KernelIO₁) (a b : ReductionPlan n)
    (first : Fin n × List (Fin n)) (rest : List (Fin n × List (Fin n)))
    (law : Spec.Derivation rules associateLHS associateRHS)
    (outputNonempty : 0 < lhs.Bout)
    (signature : FP.Structural.io₁Signature lhs = FP.Structural.io₁Signature rhs)
    (exposes : Exposes lhs rhs a b)
    (loop : a.tree = sequential first.1 (first.2 ++ rest.flatMap (fun c => c.1 :: c.2)))
    (split : b.tree = chunked first rest) : Spec.Equiv lhs rhs rules :=
  reassociate lhs rhs a b law outputNonempty signature exposes
    (by rw [loop, split, sequential_leaves, chunked_leaves])

/-- #242. Tree against sequential reduction over the same lanes. -/
theorem pairwise_equiv (lhs rhs : KernelIO₁) (a b : ReductionPlan n)
    (first : Fin n) (rest : List (Fin n))
    (law : Spec.Derivation rules associateLHS associateRHS)
    (outputNonempty : 0 < lhs.Bout)
    (signature : FP.Structural.io₁Signature lhs = FP.Structural.io₁Signature rhs)
    (exposes : Exposes lhs rhs a b)
    (loop : a.tree = sequential first rest) (tree : b.tree = pairwise first rest) :
    Spec.Equiv lhs rhs rules :=
  reassociate lhs rhs a b law outputNonempty signature exposes
    (by rw [loop, tree, sequential_leaves, pairwise_leaves])

#print_fp_assumptions reassociate
#print_fp_assumptions chunked_equiv
#print_fp_assumptions pairwise_equiv

/-! ### Kernels that compute a given tree

One FP32 program loads `x[0 .. n-1]`, adds them along the tree and stores the
sum in `y[0]`. A padding leaf is the literal `0.0`. -/

def treeOp : ReductionTree n → Op .real []
  | .input i => .load .real (.region "x" (.constNat i.val)) .none
  | .zero => .const 0
  | .add a b => plus (treeOp a) (treeOp b)

def treeIO (t : ReductionTree n) : KernelIO₁ where
  kernel := .mk ["x"] ["y"] [.store .real [] (.region "y" (.constNat 0))
    (.compute (.alg .fp32 (treeOp t))) .none]
  inp := "x"
  out := "y"
  Bin := n
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

def treeInputs {α : Type} [Inhabited α] (s : FP.Structural.State (Term α)) (i : Fin n) : Term α :=
  (s.mem "x" i.val).read .real

def zeroTerm {α : Type} : Term α := .app (.literal (some .fp32) .real 0) []

theorem evalTree {α : Type} [Inhabited α] (plans : Schedules) (s : FP.Structural.State (Term α))
    (t : ReductionTree n) :
    FP.Structural.evalOp (algebra plans) (some .fp32) (treeOp t) s =
      some (fun _ => (t.expand (treeInputs s) zeroTerm).eval) := by
  induction t with
  | input i =>
    simp [treeOp, FP.Structural.evalOp_unfold, ReductionTree.expand, SumTree.eval, treeInputs,
      Region.cast]
  | zero =>
    simp [treeOp, FP.Structural.evalOp_unfold, ReductionTree.expand, SumTree.eval, zeroTerm, algebra]
  | add a b iha ihb =>
    rw [treeOp, plus, FP.Structural.evalOp_unfold]
    simp only [iha, ihb]
    simp [FP.Structural.numeric, ReductionTree.expand, SumTree.eval, Term.add, algebra]
    rfl

theorem runTree {α : Type} [Inhabited α] (plans : Schedules) (s : FP.Structural.State (Term α))
    (t : ReductionTree n) :
    ∃ f, FP.Structural.exec (algebra plans) (treeIO t).kernel s = some f ∧
      f.mem "y" 0 = .mk .real (t.expand (treeInputs s) zeroTerm).eval ∧
      FP.Structural.IO₁Frame (treeIO t) s f := by
  open FP.Structural in
  simp [treeIO, FP.Structural.exec, run, FP.Structural.step, evalExpr, evalComputeOp, evalTree,
    store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType, IO₁Frame]
  simp [FP.Structural.evalOp_unfold]
  intro r o hout
  exact FP.Structural.State.write_other _ _ _ _ _ _ hout

theorem exposesTree (a b : ReductionPlan n) : Exposes (treeIO a.tree) (treeIO b.tree) a b := by
  refine ⟨by simp [FP.Structural.IO₁PrivateScratch, treeIO],
    by simp [FP.Structural.IO₁PrivateScratch, treeIO], ?_⟩
  intro α _ schedules s
  obtain ⟨x, hx, xout, xf⟩ := runTree schedules s a.tree
  obtain ⟨y, hy, yout, yf⟩ := runTree schedules s b.tree
  refine ⟨x, y, hx, hy, xf, yf, fun j => ⟨treeInputs s, zeroTerm, ?_, ?_⟩⟩
  all_goals
    have hj : j.val = 0 := Nat.lt_one_iff.mp j.isLt
    first | simpa [treeIO, hj] using xout | simpa [treeIO, hj] using yout

/-! ### Without rules the output cell is fixed

With an empty table no step of `≡[·]` can change the term stored in the first
output cell of the term algebra. -/

theorem commute_differs : commuteLHS ≠ commuteRHS := by
  intro eq
  simp [commuteLHS, commuteRHS, fragment, plus, scalarRef] at eq
  have bad := congrArg leftName eq
  exact (by decide : (some "a" : Option RegName) ≠ some "b") bad

theorem termEq_empty {α : Type} {a b : Term α} (h : TermEq [] a b) : a = b := by
  induction h with
  | refl => rfl
  | symm _ ih => exact ih.symm
  | trans _ _ h₁ h₂ => exact h₁.trans h₂
  | context _ _ _ _ ih => rw [ih]
  | addCommute law _ _ => exact absurd (emptySyntax law) commute_differs
  | addAssociate law _ _ _ => cases emptySyntax law

theorem valueRelated_empty {α : Type} {d : TileDType}
    {va vb : FP.Structural.Value (Term α) d}
    (h : FP.Structural.ValueRelated [] d va vb) : va = vb := by
  cases d <;> first | exact termEq_empty h | exact h

/-- The first output cell of a successful run in the term algebra. -/
def firstOutput {α : Type} [Inhabited α] (plans : Schedules) (s : FP.Structural.State (Term α))
    (io : KernelIO₁) : Option (FP.Structural.Cell (Term α)) :=
  (FP.Structural.exec (algebra plans) io.kernel s).map fun f => f.mem io.out (io.write (s.pids 0))

private theorem kernel_eq {k k' : ComputeKernel}
    (ports : (match k with | .mk i o _ => (i, o)) = (match k' with | .mk i o _ => (i, o)))
    (body : k.surfaceBody = k'.surfaceBody) : k = k' := by
  cases k
  cases k'
  simp only [ComputeKernel.surfaceBody, Prod.mk.injEq] at ports body
  simp [ports, body]

/-- Soundness of the empty table: `≡[[]]` keeps the first output cell. -/
theorem empty_keeps_output {α : Type} [Inhabited α] (plans : Schedules)
    (s : FP.Structural.State (Term α)) {lhs rhs : KernelIO₁}
    (h : Spec.Equiv lhs rhs ([] : Spec.Assumptions ComputeStmt)) (outputNonempty : 0 < lhs.Bout) :
    firstOutput plans s lhs = firstOutput plans s rhs := by
  have d := h.derivation
  change Spec.ProgramDerivation FP.Structural.IO₁Equiv [] lhs rhs at d
  have sound {a b : KernelIO₁} (p : Spec.ProgramDerivation FP.Structural.IO₁Equiv [] a b) :
      FP.Structural.io₁Signature a = FP.Structural.io₁Signature b ∧
        (0 < a.Bout → firstOutput plans s a = firstOutput plans s b) := by
    induction p with
    | refl => exact ⟨rfl, fun _ => rfl⟩
    | @«syntax» a b hs _ proof =>
      have hs : FP.Structural.io₁Signature a = FP.Structural.io₁Signature b := hs
      refine ⟨hs, fun _ => ?_⟩
      have hk := kernel_eq (congrArg FP.Structural.IO₁Signature.ports hs) (emptySyntax proof)
      have ho : a.out = b.out := congrArg FP.Structural.IO₁Signature.out hs
      have hw : a.write = b.write := congrArg FP.Structural.IO₁Signature.write hs
      simp only [firstOutput, hk, ho, hw]
    | structural hs hio =>
      refine ⟨hs, fun pos => ?_⟩
      obtain ⟨_, _, run⟩ := hio
      obtain ⟨x, y, hx, hy, out, _, _⟩ := run (Term α) (algebra plans) s
      simpa [firstOutput, hx, hy] using out ⟨0, pos⟩
    | numerical hs hn =>
      refine ⟨hs, fun pos => ?_⟩
      change FP.Structural.IO₁NumericalEquiv [] _ _ at hn
      obtain ⟨_, _, run⟩ := hn
      obtain ⟨x, y, hx, hy, rel, _, _⟩ := run α plans s
      obtain ⟨d, va, vb, ea, eb, r⟩ := rel ⟨0, pos⟩
      simp only [Nat.add_zero] at ea eb
      simp [firstOutput, hx, hy, ea, eb, valueRelated_empty r]
    | @symm a b _ ih =>
      have hB : a.Bout = b.Bout :=
        congrArg FP.Structural.IO₁Signature.Bout (ih.1 : FP.Structural.io₁Signature a = _)
      exact ⟨ih.1.symm, fun pos => (ih.2 (hB ▸ pos)).symm⟩
    | @trans a b c _ _ ih₁ ih₂ =>
      have hB : a.Bout = b.Bout :=
        congrArg FP.Structural.IO₁Signature.Bout (ih₁.1 : FP.Structural.io₁Signature a = _)
      exact ⟨ih₁.1.trans ih₂.1, fun pos => (ih₁.2 pos).trans (ih₂.2 (hB ▸ pos))⟩
  exact (sound d).2 outputNonempty

/-- Distinct input leaves `x[o] = o` and no registers. -/
def probe : FP.Structural.State (Term Nat) where
  mem := fun _ o => .mk .real (.leaf o)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d

theorem firstOutput_tree (t : ReductionTree n) :
    firstOutput seededSchedules probe (treeIO t) =
      some (.mk .real (t.expand (treeInputs probe) zeroTerm).eval) := by
  obtain ⟨f, hf, out, _⟩ := runTree seededSchedules probe t
  rw [firstOutput, hf]
  simp [treeIO, out]

/-! ### Six lanes

Sequential `((((x₀+x₁)+x₂)+x₃)+x₄)+x₅`; split-K with two workers of three lanes
`((x₀+x₁)+x₂)+((x₃+x₄)+x₅)`; Stream-K tile 0 of two six-iteration tiles shared by
three workers of four iterations, cut 4 + 2: `(((x₀+x₁)+x₂)+x₃)+(x₄+x₅)`; the
pairwise tree `((x₀+x₁)+(x₂+x₃))+(x₄+x₅)`. -/
namespace SixLanes

def loop : ReductionTree 6 := sequential 0 [1, 2, 3, 4, 5]
def splitK : ReductionTree 6 := chunked (0, [1, 2]) [(3, [4, 5])]
def streamK : ReductionTree 6 := chunked (0, [1, 2, 3]) [(4, [5])]
def tree : ReductionTree 6 := pairwise 0 [1, 2, 3, 4, 5]

example : splitK = .add (.add (.add (.input 0) (.input 1)) (.input 2))
    (.add (.add (.input 3) (.input 4)) (.input 5)) := rfl
example : streamK = .add (.add (.add (.add (.input 0) (.input 1)) (.input 2)) (.input 3))
    (.add (.input 4) (.input 5)) := rfl
example : tree = .add (.add (.add (.input 0) (.input 1)) (.add (.input 2) (.input 3)))
    (.add (.input 4) (.input 5)) := rfl

def plan (t : ReductionTree 6) (h : t.leaves = (List.finRange 6).map some) : ReductionPlan 6 where
  tree := t
  padding := 0
  valid := by rw [h]; simp

def loopPlan := plan loop (by rw [loop, sequential_leaves]; rfl)
def splitKPlan := plan splitK (by rw [splitK, chunked_leaves]; rfl)
def streamKPlan := plan streamK (by rw [streamK, chunked_leaves]; rfl)
def treePlan := plan tree (by rw [tree, pairwise_leaves]; rfl)

/-- Split-K against the sequential loop needs exactly the reported association rule. -/
theorem splitKReorder (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (treeIO loop) (treeIO splitK) [reportedRule] :=
  chunked_equiv (treeIO loop) (treeIO splitK) loopPlan splitKPlan (0, [1, 2]) [(3, [4, 5])]
    (reportedDerivation evidence) Nat.one_pos rfl (exposesTree loopPlan splitKPlan) rfl rfl

theorem streamKReorder (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (treeIO loop) (treeIO streamK) [reportedRule] :=
  chunked_equiv (treeIO loop) (treeIO streamK) loopPlan streamKPlan (0, [1, 2, 3]) [(4, [5])]
    (reportedDerivation evidence) Nat.one_pos rfl (exposesTree loopPlan streamKPlan) rfl rfl

theorem treeReorder (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (treeIO loop) (treeIO tree) [reportedRule] :=
  pairwise_equiv (treeIO loop) (treeIO tree) loopPlan treePlan 0 [1, 2, 3, 4, 5]
    (reportedDerivation evidence) Nat.one_pos rfl (exposesTree loopPlan treePlan) rfl rfl

#print_fp_assumptions splitKReorder
#print_fp_assumptions streamKReorder
#print_fp_assumptions treeReorder

/-- The same claims with the empty rule table are false. -/
theorem splitK_needs_rules : ¬ Spec.Equiv (treeIO loop) (treeIO splitK) [] := by
  intro h
  have := empty_keeps_output seededSchedules probe h Nat.one_pos
  rw [firstOutput_tree, firstOutput_tree] at this
  simp [loop, splitK, sequential, chunked, ReductionTree.expand, SumTree.eval,
    Term.add, treeInputs, probe] at this

theorem streamK_needs_rules : ¬ Spec.Equiv (treeIO loop) (treeIO streamK) [] := by
  intro h
  have := empty_keeps_output seededSchedules probe h Nat.one_pos
  rw [firstOutput_tree, firstOutput_tree] at this
  simp [loop, streamK, sequential, chunked, ReductionTree.expand, SumTree.eval,
    Term.add, treeInputs, probe] at this

theorem tree_needs_rules : ¬ Spec.Equiv (treeIO loop) (treeIO tree) [] := by
  intro h
  have := empty_keeps_output seededSchedules probe h Nat.one_pos
  rw [firstOutput_tree, firstOutput_tree, show tree = .add (.add (.add (.input 0) (.input 1))
    (.add (.input 2) (.input 3))) (.add (.input 4) (.input 5)) from rfl] at this
  simp [loop, sequential, ReductionTree.expand, SumTree.eval, Term.add, treeInputs, probe] at this

#axiomsClean splitKReorder
#axiomsClean streamKReorder
#axiomsClean treeReorder
#axiomsClean splitK_needs_rules
#axiomsClean streamK_needs_rules
#axiomsClean tree_needs_rules
#print_trust_assumptions splitKReorder
#print_trust_assumptions streamKReorder
#print_trust_assumptions treeReorder

end SixLanes

/-! ## From `≡[R]` to the V0 judgment (#242 part 2)

`KernelIO₁.Equiv` runs the flattened algorithm kernel under `execR R`. For
`treeIO t` that is an exact real sum over the loaded lanes: the FP32 tag of the
compute op erases to `.real`, and `execR` rounds only at float casts and
narrowing stores, neither of which occurs here. Two trees with the same leaf
sequence therefore store the same value under every rounding model `R`. -/

/-- The exact value of a tree over real lane values. A padding leaf is `0`. -/
def realValue (x : Fin n → ℝ) : ReductionTree n → ℝ
  | .input i => x i
  | .zero => 0
  | .add a b => realValue x a + realValue x b

theorem realValue_toRight (x : Fin n → ℝ) (t rest : ReductionTree n) :
    realValue x (Reassociate.toRight t rest) = realValue x t + realValue x rest := by
  induction t generalizing rest with
  | input => rfl
  | zero => rfl
  | add a b iha ihb => rw [Reassociate.toRight, iha, ihb, realValue, add_assoc]

theorem realValue_comb (x : Fin n → ℝ) (t : ReductionTree n) :
    realValue x (Reassociate.comb t) = realValue x t := by
  induction t with
  | input => rfl
  | zero => rfl
  | add a b _ ihb => rw [Reassociate.comb, realValue_toRight, ihb]; rfl

/-- Exact real addition is associative, so the value depends only on the leaf sequence. -/
theorem realValue_leaves (x : Fin n → ℝ) {a b : ReductionTree n}
    (same : a.leaves = b.leaves) : realValue x a = realValue x b := by
  rw [← realValue_comb x a, ← realValue_comb x b, Reassociate.comb_eq, Reassociate.comb_eq, same]

/-- The lanes `x[0 .. n-1]` as the flattened kernel reads them. -/
def flatInputs (A : FlatAlloc) (s : BlockState) (i : Fin n) : ℝ :=
  s.readMem A.flat (A.base "x" + i.val)

theorem evalTreeR (R : RoundingModel) (A : FlatAlloc) (s : BlockState) (t : ReductionTree n) :
    evalOpR R (A.flattenOp (treeOp t)) s = some (Tile.scalar (some (realValue (flatInputs A s) t))) := by
  induction t with
  | input i =>
    simp [treeOp, FlatAlloc.flattenOp, FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
      FlatAlloc.shiftBroadcast, evalOpR, realValue, flatInputs, NumericDType.add]
  | zero => simp [treeOp, FlatAlloc.flattenOp, evalOpR, realValue]
  | add a b iha ihb =>
    simp [treeOp, plus, FlatAlloc.flattenOp, evalOpR, iha, ihb, realValue]
    rfl

/-- Under every rounding model the flattened kernel stores the exact sum in `y[0]`. -/
theorem runTreeR (R : RoundingModel) (A : FlatAlloc) (s : BlockState) (t : ReductionTree n) :
    execR R (A.flattenKernel (treeIO t).kernel.toAlgKernel) s =
      some (s.writeMem A.flat (A.base "y") (realValue (flatInputs A s) t)) := by
  simp [treeIO, ComputeKernel.toAlgKernel, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    FlatAlloc.flattenKernel, FlatAlloc.flattenStmts,
    FlatAlloc.flattenStmt, FlatAlloc.flattenAccess, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast,
    execR, stepStmtsR, stepStmtR, evalTreeR, BlockState.writeMemTypedR]
  simp [FlatAlloc.flattenOp, evalOpR, NumericDType.add, Tile.bop]

/-- Two tree kernels with the same leaf sequence are V0-equivalent under every rounding model. -/
theorem treeEquiv (R : RoundingModel) {a b : ReductionTree n} (same : a.leaves = b.leaves) :
    KernelIO₁.Equiv (treeIO a) (treeIO b) R := by
  intro A _ _ _ pid _ _ _ _ s _ _
  refine ⟨_, _, runTreeR R A _ a, runTreeR R A _ b, fun j => ?_, fun r o h => ?_, fun r o h => ?_⟩
  · simp [treeIO, FlatAlloc.addr, BlockState.readMem, BlockState.writeMem, realValue_leaves _ same]
  all_goals
    rcases h with h | ⟨h, _⟩
    · simp [BlockState.writeMem, h]
    · have h0 := h ⟨0, Nat.one_pos⟩
      simp [treeIO, FlatAlloc.addr] at h0
      simp [BlockState.writeMem, h0]

/-- The fragment: kernels `treeIO t` whose tree has the leaf sequence `leaves`. -/
def SameLeaves (leaves : List (Option (Fin n))) (io : KernelIO₁) : Prop :=
  ∃ t : ReductionTree n, t.leaves = leaves ∧ io = treeIO t

/-- #242. `RulesSound` for same-leaf tree kernels, for every rule table and every
rounding model, `RoundingModel.triv` and real rounding alike. The derivation is not
used: every two members of the fragment are already V0-equivalent, since their
FP32 additions are exact in `execR`. The rounding model does matter once a
kernel rounds its partial sums; see `round_splitK_differs`. -/
theorem sameLeaves_sound (leaves : List (Option (Fin n))) (rules : Spec.Assumptions ComputeStmt)
    (R : RoundingModel) : RulesSound (SameLeaves leaves) rules R := by
  intro _ _ ⟨a, ha, ea⟩ ⟨b, hb, eb⟩ _
  subst ea eb
  exact treeEquiv R (ha.trans hb.symm)

namespace SixLanes

/-- The signed bridge on the six-lane fragment: a derivation from the reported
rule gives both single-program V0 judgments, under any rounding model. The
derivation is not used: `same` already gives the conclusion through `treeEquiv`
and `grid_single_io` / `dist_single_io`. Rule-table soundness on a fragment with
V0-inequivalent members is not established here. -/
theorem single_rules (R : RoundingModel) (w : CellWrites) {t : ReductionTree 6}
    (same : t.leaves = loop.leaves)
    (derivation : Spec.Equiv (treeIO loop) (treeIO t) [reportedRule]) :
    AtSingleIO (treeIO loop) (treeIO t) R (GridSingle _ _ R) ∧
      AtSingleIO (treeIO loop) (treeIO t) R (DistSingle _ _ R w) :=
  ⟨grid_single_rules (sameLeaves_sound loop.leaves _ R) ⟨_, rfl, rfl⟩ ⟨_, same, rfl⟩ derivation,
    dist_single_rules (sameLeaves_sound loop.leaves _ R) ⟨_, rfl, rfl⟩ ⟨_, same, rfl⟩ w derivation⟩

/-- #242. Split-K against the sequential loop in the V0 judgment, through the bridge. -/
theorem splitK_single (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence)
    (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (treeIO loop) (treeIO splitK) R (GridSingle _ _ R) ∧
      AtSingleIO (treeIO loop) (treeIO splitK) R (DistSingle _ _ R w) :=
  single_rules R w rfl (splitKReorder evidence)

/-- #242. Stream-K against the sequential loop in the V0 judgment, through the bridge. -/
theorem streamK_single (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence)
    (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (treeIO loop) (treeIO streamK) R (GridSingle _ _ R) ∧
      AtSingleIO (treeIO loop) (treeIO streamK) R (DistSingle _ _ R w) :=
  single_rules R w rfl (streamKReorder evidence)

/-- #242. The pairwise tree against the sequential loop in the V0 judgment, through the bridge. -/
theorem tree_single (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence)
    (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (treeIO loop) (treeIO tree) R (GridSingle _ _ R) ∧
      AtSingleIO (treeIO loop) (treeIO tree) R (DistSingle _ _ R w) :=
  single_rules R w rfl (treeReorder evidence)

/-! ### When the rounding model matters

A kernel that rounds every partial sum to FP32 (a cast to FP32 and back) is
not in `SameLeaves`. For it split-K and the sequential loop are V0-equivalent
under `RoundingModel.triv` and not under a model that rounds FP32 down to the
integer grid. -/

/-- `treeOp` with every partial sum rounded to FP32 and read back as a real. -/
def roundOp : ReductionTree n → Op .real []
  | .input i => .load .real (.region "x" (.constNat i.val)) .none
  | .zero => .const 0
  | .add a b => .castFloat .fp32 .real (.castFloat .real .fp32 (plus (roundOp a) (roundOp b)))

def roundIO (t : ReductionTree n) : KernelIO₁ where
  kernel := .mk ["x"] ["y"] [.store .real [] (.region "y" (.constNat 0))
    (.compute (.alg .fp32 (roundOp t))) .none]
  inp := "x"
  out := "y"
  Bin := n
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

def roundValue (R : RoundingModel) (x : Fin n → ℝ) : ReductionTree n → ℝ
  | .input i => x i
  | .zero => 0
  | .add a b => R.round .fp32 (roundValue R x a + roundValue R x b)

theorem roundValue_triv (x : Fin n → ℝ) (t : ReductionTree n) :
    roundValue .triv x t = realValue x t := by
  induction t with
  | input => rfl
  | zero => rfl
  | add a b iha ihb => simp [roundValue, realValue, iha, ihb]

theorem evalRoundR (R : RoundingModel) (A : FlatAlloc) (s : BlockState) (t : ReductionTree n) :
    evalOpR R (A.flattenOp (roundOp t)) s =
      some (Tile.scalar (some (roundValue R (flatInputs A s) t))) := by
  induction t with
  | input i =>
    simp [roundOp, FlatAlloc.flattenOp, FlatAlloc.flattenAccess, FlatAlloc.flattenMask,
      FlatAlloc.shiftBroadcast, evalOpR, roundValue, flatInputs, NumericDType.add]
  | zero => simp [roundOp, FlatAlloc.flattenOp, evalOpR, roundValue]
  | add a b iha ihb =>
    have e : A.flattenOp (roundOp (.add a b)) = .castFloat .fp32 .real (.castFloat .real .fp32
        (plus (A.flattenOp (roundOp a)) (A.flattenOp (roundOp b)))) := by
      rw [roundOp]; erw [FlatAlloc.flattenOp, FlatAlloc.flattenOp, plus, FlatAlloc.flattenOp]; rfl
    rw [e]
    erw [evalOpR_castFloat, evalOpR_castFloat]
    simp [plus, evalOpR, iha, ihb, roundValue, RoundingModel.cast]
    rfl

theorem runRoundR (R : RoundingModel) (A : FlatAlloc) (s : BlockState) (t : ReductionTree n) :
    execR R (A.flattenKernel (roundIO t).kernel.toAlgKernel) s =
      some (s.writeMem A.flat (A.base "y") (roundValue R (flatInputs A s) t)) := by
  simp [roundIO, ComputeKernel.toAlgKernel, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    FlatAlloc.flattenKernel, FlatAlloc.flattenStmts,
    FlatAlloc.flattenStmt, FlatAlloc.flattenAccess, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast,
    execR, stepStmtsR, stepStmtR, evalRoundR, BlockState.writeMemTypedR]
  simp [FlatAlloc.flattenOp, evalOpR, NumericDType.add, Tile.bop]

/-- FP32 rounds down to the integer grid; the real channel stays exact. -/
def floorModel : RoundingModel where
  round
    | .real => id
    | _ => fun x => (⌊x⌋ : ℝ)
  round_real := rfl
  round_idem d x := by cases d <;> simp

/-- `x` at flat offsets 0–5, `y` at 6. -/
def sixAlloc : FlatAlloc where
  flat := "flat"
  regions := ["x", "y"]
  base := fun r => if r = "y" then 6 else 0
  extent := fun r => if r = "x" then 6 else if r = "y" then 1 else 0

theorem sixAlloc_disjoint : sixAlloc.Disjoint := by
  intro r hr r' hr' hne
  simp only [sixAlloc, List.mem_cons, List.mem_nil_iff, or_false] at hr hr'
  rcases hr with rfl | rfl <;> rcases hr' with rfl | rfl <;> simp [sixAlloc] at hne ⊢

/-- Lanes `x = (0, 0, 0, ½, ½, 0)`. -/
def halves : BlockState :=
  { (default : BlockState) with
    mem := fun r o => MemCell.real (if r = "x" ∧ (o = 3 ∨ o = 4) then 1 / 2 else 0) }

theorem flat_halves (i : Fin 6) :
    flatInputs sixAlloc (sixAlloc.flattenState halves) i =
      if i.val = 3 ∨ i.val = 4 then 1 / 2 else 0 := by
  have h := sixAlloc.flattenState_readMem sixAlloc_disjoint halves (r := "x") (o := i.val)
    (by simp [sixAlloc]) (by simp [sixAlloc])
  show (sixAlloc.flattenState halves).readMem sixAlloc.flat (sixAlloc.addr "x" i.val) = _
  rw [h]
  simp [halves, BlockState.readMem]

/-- #242. With rounded partial sums, split-K and the sequential loop are not
V0-equivalent under `floorModel`: on `halves` the loop stores 0 and split-K 1. -/
theorem round_splitK_differs : ¬ KernelIO₁.Equiv (roundIO loop) (roundIO splitK) floorModel := by
  intro h
  obtain ⟨l, r, hl, hr, obs, -, -⟩ := h sixAlloc sixAlloc_disjoint (by rfl)
    (by intro r hr; simp [sixAlloc] at hr ⊢; simp [hr]) 0
    (by simp [roundIO, sixAlloc]) (by simp [roundIO, sixAlloc]) (by simp [roundIO])
    (by simp [roundIO]) halves rfl rfl
  rw [runRoundR] at hl hr
  cases hl; cases hr
  have := obs ⟨0, Nat.one_pos⟩
  simp [roundIO, FlatAlloc.addr, BlockState.readMem, BlockState.writeMem] at this
  simp [loop, splitK, sequential, chunked, roundValue, flat_halves, floorModel] at this
  norm_num at this

/-- #242. Under exact arithmetic the same two kernels agree. -/
theorem round_splitK_triv : KernelIO₁.Equiv (roundIO loop) (roundIO splitK) .triv := by
  intro A _ _ _ pid _ _ _ _ s _ _
  refine ⟨_, _, runRoundR _ A _ loop, runRoundR _ A _ splitK, fun j => ?_,
    fun r o h => ?_, fun r o h => ?_⟩
  · simp [roundIO, FlatAlloc.addr, BlockState.readMem, BlockState.writeMem, roundValue_triv,
      realValue_leaves _ (show splitK.leaves = loop.leaves from rfl)]
  all_goals
    rcases h with h | ⟨h, _⟩
    · simp [BlockState.writeMem, h]
    · have h0 := h ⟨0, Nat.one_pos⟩
      simp [roundIO, FlatAlloc.addr] at h0
      simp [BlockState.writeMem, h0]

#axiomsClean treeEquiv
#axiomsClean sameLeaves_sound
#axiomsClean splitK_single
#axiomsClean streamK_single
#axiomsClean tree_single
#axiomsClean round_splitK_differs
#axiomsClean round_splitK_triv
#print_trust_assumptions sameLeaves_sound
#print_trust_assumptions splitK_single
#print_trust_assumptions streamK_single
#print_trust_assumptions tree_single

end SixLanes

end Reduction

end
end VeriTile.Equiv.Optimization
