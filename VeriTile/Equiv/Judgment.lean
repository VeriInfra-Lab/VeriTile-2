import VeriTile.Dist.Exec
import VeriTile.Dist.Footprint.Stmt
import VeriTile.Triton.Float.StructuralIO
import VeriTile.Triton.Launch.Grid

/-! Structural laws of the two V0.1 output judgments. Single-program reductions retain the input frames and quantify over successful executions. Algebraic equivalence concerns observable outputs. Distributed correctness also requires both launches to be safe and to complete. Completion is existential and can coexist with a deadlocked schedule. Grid correctness separately requires block non-interference (including reads) and success for every legal order on each side. -/
namespace VeriTile.Equiv
open Triton Dist
noncomputable section

/-- Signed (#236, V0.1). Used by: #239. A single ambient program retains its supplied PID and grid
dimensions. A grid launches every index in its ND domain. -/
inductive Partition where
  | single
  | grid (g : Grid)

/-- Signed (#236, V0.1). Used by: #239. Exactly one visit to every block. No order is fixed by
the partition. The single-program case has one ambient execution. -/
inductive BlockOrder : Partition → Type where
  | single : BlockOrder .single
  | grid {g : Grid} (indices : List (GridIndex g)) (once : indices.Nodup)
      (all : ∀ i, i ∈ indices) : BlockOrder (.grid g)

/-- Signed (#236, V0.1). Used by: #239. Evaluate one legal order. Each fresh block gets its own
PID and dimensions and sees the memory left by its predecessors. -/
def runPartition (R : RoundingModel) (k : AlgKernel) {p : Partition}
    (order : BlockOrder p) (s : BlockState) : Option BlockState :=
  match order with
  | .single => execR R k s
  | .grid indices _ _ => indices.foldlM (m := Option) (fun prev i =>
      execR R k ({ s with mem := prev.mem }.withGridIndex i)) s

/-- Signed (#236, V0.1). Used by: #239. An observation is reached by a successful execution in
at least one legal order. A failed order supplies no final memory. -/
def GridOutput (R : RoundingModel) (k : AlgKernel) (p : Partition)
    (s : BlockState) (read : (RegionName → Nat → MemCell) → O) (out : O) : Prop :=
  ∃ (order : BlockOrder p) (final : BlockState),
    runPartition R k order s = some final ∧ read final.mem = out

/-- Signed (#236, V0.1). Used by: #238, #239. U4(iii): equality of the sets of whole-launch
observations over all legal block orders, including different grids. -/
def GridEquiv (R : RoundingModel) (a b : AlgKernel) (left right : Partition)
    (s : BlockState) (read : (RegionName → Nat → MemCell) → O) : Prop :=
  ∀ out, GridOutput R a left s read out ↔ GridOutput R b right s read out

/-- Signed (#236, V0.1). Used by: #244. An output attained at the end of a real complete schedule. -/
def CompleteOutput (l : Launch P) (s : DistState) (observe : (Addr → MemCell) → O) (out : O) : Prop :=
  ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ observe final.mem.cell = out

/-- Signed (#236, V0.1). Used by: #238, #244. U3(a) compares sets of complete outputs, including
the empty set. Safety and existence of a complete run are separate predicates. -/
def DistEquiv (x : Launch P) (y : Launch Q) (s : DistState) (observe : (Addr → MemCell) → O) : Prop :=
  ∀ out, CompleteOutput x s observe out ↔ CompleteOutput y s observe out

section Laws
variable (R : RoundingModel) (k l m : AlgKernel) (i j t : Partition)
    (s : BlockState) (read : (RegionName → Nat → MemCell) → O)
/-- Signed (#236, V0.1). Proof: #238. Reflexivity of whole-launch output sets. -/
theorem GridEquiv.refl : GridEquiv R k k i i s read :=
  fun _ => Iff.rfl
/-- Signed (#236, V0.1). Proof: #238. Symmetry of whole-launch output sets. -/
theorem GridEquiv.symm (h : GridEquiv R k l i j s read) : GridEquiv R l k j i s read :=
  fun out => (h out).symm
/-- Signed (#236, V0.1). Proof: #238. Transitivity through the same middle launch. -/
theorem GridEquiv.trans (h : GridEquiv R k l i j s read) (h' : GridEquiv R l m j t s read) :
    GridEquiv R k m i t s read :=
  fun out => (h out).trans (h' out)

variable (x : Launch P) (y : Launch Q) (z : Launch T) (d : DistState) (o : (Addr → MemCell) → O)
/-- Signed (#236, V0.1). Proof: #238. Reflexive also when schedules give different outputs. -/
theorem DistEquiv.refl : DistEquiv x x d o :=
  fun _ => Iff.rfl
/-- Signed (#236, V0.1). Proof: #238. Symmetry of complete output sets. -/
theorem DistEquiv.symm (h : DistEquiv x y d o) : DistEquiv y x d o :=
  fun out => (h out).symm
/-- Signed (#236, V0.1). Proof: #238. Transitivity of complete output sets. -/
theorem DistEquiv.trans (h : DistEquiv x y d o) (h' : DistEquiv y z d o) :
    DistEquiv x z d o :=
  fun out => (h out).trans (h' out)
end Laws

/-- Signed (#236, V0.1). Used by: #238. Admissible allocations, ambient program IDs and initial
states of the historical one-input upstream IO relation. Both scratch lists
and their separate bounds are retained. -/
structure IOCase (a b : KernelIO₁) where
  alloc : FlatAlloc
  disjoint : alloc.Disjoint
  regions : alloc.regions = [a.inp,a.out] ++ (a.scratch.map (·.buf) ++ b.scratch.map (·.buf))
  unused : ∀ r, r ∉ alloc.regions → alloc.extent r = 0
  pid : Nat
  inputFits : a.read pid + a.Bin ≤ alloc.extent a.inp
  outputFits : a.write pid + a.Bout ≤ alloc.extent a.out
  leftFits : ∀ p ∈ a.scratch, p.win pid + p.len ≤ alloc.extent p.buf
  rightFits : ∀ p ∈ b.scratch, p.win pid + p.len ≤ alloc.extent p.buf
  initial : BlockState
  atPid : initial.pid = pid
  clean : initial.undef = fun _ _ => 0

namespace IOCase
variable {a b : KernelIO₁}
/-- Signed (#236, V0.1). Used by: #238. The exact logical output window read by upstream. -/
def window (c : IOCase a b) (mem : RegionName → Nat → MemCell) (j : Fin a.Bout) : ℝ :=
  ({c.initial with mem := mem} : BlockState).readMem c.alloc.flat (c.alloc.addr a.out (a.write c.pid + j.val))

/-- Signed (#236, V0.1). Used by: #238. The side-specific scratch frame required by the upstream contract. -/
def frame (c : IOCase a b) (io : KernelIO₁) (f : BlockState) : Prop :=
  ∀ r o, (r ≠ c.alloc.flat ∨ ((∀ j : Fin a.Bout, o ≠ c.alloc.addr a.out (a.write c.pid + j.val)) ∧
      (∀ p ∈ io.scratch, ∀ k : Fin p.len, o ≠ c.alloc.addr p.buf (p.win c.pid + k.val)))) →
    f.mem r o = (c.alloc.flattenState c.initial).mem r o

/-- Signed (#236, V0.1). Used by: #238. One actual flattened upstream execution. -/
def run (c : IOCase a b) (R : RoundingModel) (io : KernelIO₁) :=
  execR R (c.alloc.flattenKernel io.kernel.toAlgKernel) (c.alloc.flattenState c.initial)
end IOCase

/-- Signed (#236, V0.1). Used by: #238. Both complete, framed executions are required at each admissible
input, even when an output observation alone would equate two failed programs. -/
def AtSingleIO (a b : KernelIO₁) (R : RoundingModel) (test : IOCase a b → Prop) : Prop :=
  ∀ c, (∃ l, c.run R a = some l ∧ c.frame a l) ∧
       (∃ r, c.run R b = some r ∧ c.frame b r) ∧ test c

/-- Signed (#236, V0.1). Used by: #238, #239. U1(b), one ambient block per side. -/
def GridSingle (a b : KernelIO₁) (R : RoundingModel) (c : IOCase a b) : Prop :=
  GridEquiv R (c.alloc.flattenKernel a.kernel.toAlgKernel) (c.alloc.flattenKernel b.kernel.toAlgKernel)
    .single .single (c.alloc.flattenState c.initial) c.window

private theorem reduceIO {a b : KernelIO₁} {R : RoundingModel} {test : IOCase a b → Prop}
    (agrees : ∀ c l r, c.run R a = some l → c.run R b = some r →
      (test c ↔ c.window l.mem = c.window r.mem)) :
    AtSingleIO a b R test ↔ KernelIO₁.Equiv a b R := by
  constructor
  · intro h A hd reg un pid inp out lfit rfit s atPid clean
    let c : IOCase a b := ⟨A,hd,reg,un,pid,inp,out,lfit,rfit,s,atPid,clean⟩
    obtain ⟨⟨l,hl,fl⟩,⟨r,hr,fr⟩,obs⟩ := h c
    exact ⟨l,r,hl,hr,fun j => congrFun ((agrees c l r hl hr).mp obs) j,fl,fr⟩
  · intro h c
    obtain ⟨l,r,hl,hr,obs,fl,fr⟩ := h c.alloc c.disjoint c.regions c.unused c.pid c.inputFits
      c.outputFits c.leftFits c.rightFits c.initial c.atPid c.clean
    exact ⟨⟨l,hl,fl⟩,⟨r,hr,fr⟩,(agrees c l r hl hr).mpr (funext obs)⟩

private theorem ambientOutput (R : RoundingModel) (k : AlgKernel) (s : BlockState)
    (read : (RegionName → Nat → MemCell) → O) {out : O} :
    GridOutput R k .single s read out ↔ ∃ f, execR R k s = some f ∧ read f.mem = out := by
  constructor
  · rintro ⟨order,f,exec,obs⟩; cases order; exact ⟨f,exec,obs⟩
  · rintro ⟨f,exec,obs⟩; exact ⟨.single,f,exec,obs⟩

/-- Signed (#236, V0.1). Proof: #238. The one-block semantic reduction uses the ambient PID. -/
theorem grid_single_io (a b : KernelIO₁) (R : RoundingModel) :
    AtSingleIO a b R (GridSingle a b R) ↔ KernelIO₁.Equiv a b R := by
  apply reduceIO
  intro c l r hl hr
  unfold GridSingle GridEquiv
  simp only [ambientOutput]
  change (∀ out, (∃ f, c.run R a = some f ∧ c.window f.mem = out) ↔
      ∃ f, c.run R b = some f ∧ c.window f.mem = out) ↔ _
  simp only [hl,hr,Option.some.injEq,exists_eq_left']
  exact ⟨fun h => ((h _).mp rfl).symm,fun h out => by rw [h]⟩

/-- Signed (#236, V0.1). Used by: #244. Rank-zero physical addresses for the flattened upstream memory. -/
def rankZeroMemory (cells : Addr → MemCell) (region : RegionName) (offset : Nat) : MemCell :=
  cells ⟨.global 0,region,offset⟩

/-- Signed (#236, V0.1). Used by: #244. Initialize the single actor with the caller's actual block memory. -/
def singleInitial (s : BlockState) : DistState :=
  { DistState.single s with cell := fun p => s.mem p.region p.offset }

/-- Signed (#236, V0.1). Used by: #244. Canonical one-actor embedding for the single-program reduction.
Its one segment executes the *given kernel* via upstream execR using the input's
ambient PID, registers and grid dimensions. It reads and writes at most rank-zero
global memory and emits no communication. -/
def singleLaunch (w : CellWrites) (R : RoundingModel) (k : AlgKernel) (s : BlockState) : Launch Unit where
  program a := ⟨fun _ => ⟨a,fun d => (execR R k { s with mem := rankZeroMemory d.cell }).map (fun f =>
    { d with cell := fun p => if p.space = .global 0 then f.mem p.region p.offset else d.cell p }),
    fun _ => {p | p.space = .global 0},fun _ => {p | p.space = .global 0}⟩,fun _ _ => .finish⟩
  start a := if a = .cta ⟨0,[]⟩ then some () else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 0
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

/-- Signed (#236, V0.1). Used by: #238, #244. Two real one-actor launches, initialized from the
same flattened memory and observed through the same upstream output window. -/
def DistSingle (a b : KernelIO₁) (R : RoundingModel) (w : CellWrites) (c : IOCase a b) : Prop :=
  let s := c.alloc.flattenState c.initial
  DistEquiv (singleLaunch w R (c.alloc.flattenKernel a.kernel.toAlgKernel) s)
    (singleLaunch w R (c.alloc.flattenKernel b.kernel.toAlgKernel) s)
    (singleInitial s) (fun cells => c.window (rankZeroMemory cells))

private def actor : Agent := .cta ⟨0,[]⟩
private def stopped (s f : BlockState) : Config Unit :=
  { mem := { singleInitial s with cell := fun p => if p.space = .global 0 then f.mem p.region p.offset
              else (singleInitial s).cell p }
    history := [.segment actor {p | p.space = .global 0} {p | p.space = .global 0}]
    pc := fun _ => none }

private theorem frozenRun {l : Launch P} (h : Run l c cs q)
    (pc : ∀ a, c.pc a = none) (pending : c.pending = []) : q = c := by
  cases h with
  | nil => rfl
  | cons st _ => cases st with
    | segment atPC _ _ _ _ => simp [pc] at atPC
    | fire atPC _ _ => simp [pc] at atPC
    | deliver outstanding _ _ _ _ _ _ => simp [pending] at outstanding

private theorem oneActorPC (w R k s) : Function.update
    (((singleLaunch w R k s).initial (singleInitial s)).pc) actor none = fun _ => none := by
  funext a
  by_cases eq : a = actor
  · subst a; simp
  · change a ≠ Agent.cta ⟨0,[]⟩ at eq
    simp [Function.update,Launch.initial,singleLaunch,actor,eq]

private theorem oneActorRun (w) (hr : execR R k s = some f) :
    Run (singleLaunch w R k s) ((singleLaunch w R k s).initial (singleInitial s)) [.agent actor] (stopped s f) := by
  refine .cons ?_ (.nil _)
  unfold stopped
  rw [← oneActorPC w R k s]
  apply step.segment (a := actor) (pc := ()) (seg := ((singleLaunch w R k s).program actor).segment ())
  · simp [Launch.initial,singleLaunch,actor]
  · rfl
  · rfl
  · intro p hp
    change p ∈ {p : Addr | p.space = .global 0} ∪ {p : Addr | p.space = .global 0} at hp
    have hs : p.space = .global 0 := hp.elim id id
    simp [AccessibleAt,Accessible,hs,singleLaunch,InFlight,Machine.trace,Launch.initial,Transfer.pending]
  · change (execR R k s).map _ = _
    rw [hr]; rfl

private theorem reachesStopped (w) (hr : execR R k s = some f)
    (run : Run (singleLaunch w R k s) ((singleLaunch w R k s).initial (singleInitial s)) cs final)
    (complete : Complete final) : final = stopped s f := by
  cases run with
  | nil =>
    have none := complete.1 actor
    simp [Launch.initial,singleLaunch,actor] at none
  | cons st rest =>
    cases st with
    | @segment a pc seg mem atPC code owner _ success =>
      clear owner
      by_cases ha : a = actor
      · subst a; subst seg; cases pc
        change (execR R k s).map _ = some mem at success
        rw [hr] at success; cases success
        rw [frozenRun rest (fun b => ?_) rfl]
        · unfold stopped
          simp only [Launch.initial,singleLaunch,Next.cursor] at *
          congr 1
          exact oneActorPC w R k s
        · exact congrFun (oneActorPC w R k s) b
      · change a ≠ .cta ⟨0,[]⟩ at ha
        simp [Launch.initial,singleLaunch,ha] at atPC
    | fire atPC _ _ =>
      simp only [Launch.initial,singleLaunch] at atPC
      split at atPC <;> simp at atPC
    | deliver outstanding _ _ _ _ _ _ => simp [Launch.initial] at outstanding

private theorem oneActorOutputs (w) (hr : execR R k s = some f) (read : (RegionName → Nat → MemCell) → O) :
    CompleteOutput (singleLaunch w R k s) (singleInitial s) (fun cells => read (rankZeroMemory cells)) out ↔
      read f.mem = out := by
  constructor
  · rintro ⟨_,final,r,hc,eq⟩
    rw [reachesStopped w hr r hc] at eq
    simpa [stopped,rankZeroMemory] using eq
  · intro eq
    refine ⟨_,_,oneActorRun w hr,⟨fun _ => rfl,by simp [stopped]⟩,?_⟩
    simpa [stopped,rankZeroMemory] using eq

/-- Signed (#236, V0.1). Proof: #238. U1(b) for the canonical one-actor launch.
The reduction uses the actual Run, Complete and execR definitions. -/
theorem dist_single_io (a b : KernelIO₁) (R : RoundingModel) (w : CellWrites) :
    AtSingleIO a b R (DistSingle a b R w) ↔ KernelIO₁.Equiv a b R := by
  apply reduceIO
  intro c l r hl hr
  change (∀ o, _ ↔ _) ↔ _
  simp only [oneActorOutputs w hl,oneActorOutputs w hr]
  exact ⟨fun h => ((h _).mp rfl).symm, fun h o => by rw [h]⟩


/-- A block's read footprint determines success and the values it writes.
The syntactic footprint below includes stores that overwrite a cell with its old value. -/
structure GridAccessFrame (R : RoundingModel) (k : AlgKernel) (g : Grid)
    (s : BlockState) where
  reads : GridIndex g → Set (RegionName × Nat)
  writes : GridIndex g → Set (RegionName × Nat)
  /-- Include accessed cells even when the value read is discarded or the
  stored value is unchanged. The signed statement-footprint evaluator uses
  the base semantics. For a multi-block grid this certificate requires the
  supplied rounding model to coincide with it when evaluating expressions
  and advancing statements. The trivial rounding model satisfies both by
  the public evaluator degeneration theorems. -/
  evalAgrees : ∀ {ty sh} (e : Op ty sh) t, evalOpR R e t = evalOp e t
  stepAgrees : ∀ stmt t, stepStmtR R stmt t = stepStmt stmt t
  covers : ∀ i m, let accessed := stmtsFoot k.body ({ s with mem := m }.withGridIndex i)
    accessed.1 ⊆ reads i ∧ accessed.2 ⊆ writes i
  frame : ∀ i m f, execR R k ({ s with mem := m }.withGridIndex i) = some f →
    ∀ r n, (r,n) ∉ writes i → f.mem r n = m r n
  determined : ∀ i m t, (∀ r n, (r,n) ∈ reads i → m r n = t r n) →
    ∀ f, execR R k ({ s with mem := m }.withGridIndex i) = some f →
      ∃ f', execR R k ({ s with mem := t }.withGridIndex i) = some f' ∧
        ∀ r n, (r,n) ∈ writes i → f.mem r n = f'.mem r n

/-- Every writer avoids all other blocks' input and output cells. For one
ambient block there is no pair of distinct blocks. -/
def BlocksIndependent (R : RoundingModel) (k : AlgKernel) (s : BlockState) : Partition → Prop
  | .single => True
  | .grid g => ∃ frame : GridAccessFrame R k g s, ∀ i j, i ≠ j →
      Disjoint (frame.writes i) (frame.reads j ∪ frame.writes j)

def EveryOrderSucceeds (R : RoundingModel) (k : AlgKernel) (s : BlockState) (p : Partition) : Prop :=
  ∀ order : BlockOrder p, ∃ f, runPartition R k order s = some f

/-- To compare deterministic observations across two partitions, verify the
output of each successful order against the same reference. The separate
legality witnesses rule out a vacuous empty set of schedules. -/
theorem grid_correct_of_order_results {read : (RegionName → Nat → MemCell) → O}
    (leftIndependent : BlocksIndependent R k s p) (rightIndependent : BlocksIndependent R l s q)
    (leftSucceeds : EveryOrderSucceeds R k s p) (rightSucceeds : EveryOrderSucceeds R l s q)
    (leftOrder : BlockOrder p) (rightOrder : BlockOrder q)
    (leftValue : ∀ (o : BlockOrder p) f, runPartition R k o s = some f → read f.mem = result)
    (rightValue : ∀ (o : BlockOrder q) f, runPartition R l o s = some f → read f.mem = result) :
    BlocksIndependent R k s p ∧ BlocksIndependent R l s q ∧ EveryOrderSucceeds R k s p ∧
      EveryOrderSucceeds R l s q ∧ GridEquiv R k l p q s read := by
  refine ⟨leftIndependent, rightIndependent, leftSucceeds, rightSucceeds, ?_⟩
  intro value
  constructor
  · rintro ⟨o,f,h,obs⟩
    obtain ⟨v,hv⟩ := rightSucceeds rightOrder
    exact ⟨rightOrder,v,hv,(rightValue _ _ hv).trans ((leftValue _ _ h).symm.trans obs)⟩
  · rintro ⟨o,f,h,obs⟩
    obtain ⟨v,hv⟩ := leftSucceeds leftOrder
    exact ⟨leftOrder,v,hv,(leftValue _ _ hv).trans ((rightValue _ _ h).symm.trans obs)⟩

/-- Replace an implementation of every sequential segment while retaining
the public agent, execution (including failure), physical footprints, and
continuation. The surrounding launch and observation are arbitrary. -/
theorem launch_eq_of_segment_congr (l : Launch P) (prog : Agent → AgentProgram P)
    (owner : ∀ a p, ((l.program a).segment p).agent = ((prog a).segment p).agent)
    (run : ∀ a p d, ((l.program a).segment p).run d = ((prog a).segment p).run d)
    (reads : ∀ a p d, ((l.program a).segment p).reads d = ((prog a).segment p).reads d)
    (writes : ∀ a p d, ((l.program a).segment p).writes d = ((prog a).segment p).writes d)
    (next : ∀ a p d, (l.program a).next p d = (prog a).next p d) :
    l = {l with program := prog} := by
  have programs : l.program = prog := by
    funext a
    have seg : (l.program a).segment = (prog a).segment := by
      funext p
      exact Segment.mk.injEq _ _ _ _ _ _ _ _ |>.mpr
        ⟨owner a p,funext (run a p),funext (reads a p),funext (writes a p)⟩
    exact AgentProgram.mk.injEq _ _ _ _ |>.mpr ⟨seg,funext (fun p => funext (next a p))⟩
  cases l
  cases programs
  rfl


/- Both observations distinguish actual successful kernels that differ only in
the value stored at output offset zero. The distributed test runs the public
one-actor embedding through a complete schedule. -/
private def writeOutput (n : Nat) : AlgKernel :=
  ⟨[], ["out"], [.store .nat [] (.region "out" (.constNat 0)) (.constNat n) .none]⟩

private def outputCell (m : RegionName → Nat → MemCell) := (m "out" 0).readAs .nat

private theorem writeOutput_runs (s : BlockState) (n : Nat) :
    execR .triv (writeOutput n) s = some (s.writeMemTyped .nat "out" 0 n) := by
  rw [execR_triv]
  simp [writeOutput, exec, stepStmts, stepStmt]

theorem distinct_store_not_grid_equiv (s : BlockState) :
    ¬ GridEquiv .triv (writeOutput 0) (writeOutput 1) .single .single s outputCell := by
  intro eq
  have h := eq (some 0)
  simp [ambientOutput, writeOutput_runs, outputCell, BlockState.writeMemTyped] at h

theorem distinct_store_not_dist_equiv (w : CellWrites) (s : BlockState) :
    ¬ DistEquiv (singleLaunch w .triv (writeOutput 0) s)
      (singleLaunch w .triv (writeOutput 1) s) (singleInitial s)
      (fun m => outputCell (rankZeroMemory m)) := by
  intro eq
  have h := eq (some 0)
  rw [oneActorOutputs w (writeOutput_runs s 0) outputCell,
      oneActorOutputs w (writeOutput_runs s 1) outputCell] at h
  simp [outputCell, BlockState.writeMemTyped] at h


end
end VeriTile.Equiv
