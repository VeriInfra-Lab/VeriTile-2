import bench.dist.tutorials.T06.Proofs.HostShardDispatch

/-! Unsigned #2071. Refinement at each local dispatch, with all thread
orders admitted inside that dispatch. A sweep completes before the next
outer scheduler choice. Other agents do not interleave inside a sweep. -/
namespace VeriTile.Bench.T06.HostShard.Stream.Sweep
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open LocalReduction
open WholeGrid (GlobalWords GlobalValues LocalExact NodeExact)
open VeriTile.Tests.T05Pilot (senders)
noncomputable section
open Classical

/-- The outer step itself selects the rank and the sweep PC. The endpoint
is its actual next memory, not a separately chosen reference array. -/
def DispatchOK (g : Shape) (k : Nat) (s : Config Nat) (c : Choice) (t : Config Nat) : Prop :=
  ∀ r d, c = .agent (Stage.agent g r d) →
    s.pc (d.agent g r) = some (.ready d.pc) →
      Refines (workers g r k d) s.mem t.mem

/-- A schedule with independently schedulable thread actions inside every
local dispatch. Non-sweep choices keep their original execution rule. -/
inductive ThreadRun (g : Shape) (k : Nat) : Config Nat → Schedule → Config Nat → Prop where
  | nil (s) : ThreadRun g k s [] s
  | cons {s t u c cs} : step (launch g) s c t → DispatchOK g k s c t →
      ThreadRun g k t cs u → ThreadRun g k s (c :: cs) u

variable {g : Shape} {k : Nat}

theorem step_refined {x ambient pre s c t}
    (seen : Run (launch g) ((launch g).initial (boot g x ambient)) pre s)
    (st : step (launch g) s c t) (k : Nat) : DispatchOK g k s c t := by
  intro r d action pos
  subst c
  cases st with
  | fire wait => rw [pos] at wait; cases wait
  | segment atPc code _ _ ok =>
    rw [pos] at atPc
    cases atPc
    rw [code,matches_dispatch seen r k d pos] at ok
    cases ok
    exact (independent g r k d).refines s.mem

theorem next_prefix {s t u : Config Nat} {cs c}
    (old : Run (launch g) s cs t) (st : step (launch g) t c u) :
    Run (launch g) s (cs ++ [c]) u := by
  induction old with
  | nil => exact .cons st (.nil _)
  | cons hd _ ih => exact .cons hd (ih st)

theorem thread_run_iff {x ambient pre s cs f}
    (seen : Run (launch g) ((launch g).initial (boot g x ambient)) pre s) :
    ThreadRun g k s cs f ↔ Run (launch g) s cs f := by
  constructor
  · intro h
    clear seen
    induction h with
    | nil => exact .nil _
    | cons st _ _ ih => exact .cons st ih
  · intro run
    induction run generalizing pre with
    | nil => exact .nil _
    | @cons u v w c cs st _ ih =>
      exact .cons st (step_refined seen st k) (ih (next_prefix seen st))

/-- The safety and result claims are about the projected native grid.
At every reachable dispatch, the concrete sweep launch is race free,
has a completion and preserves its frame for every prefix. Every
completion produces exactly the memory of the projected step. -/
theorem threaded_grid (g : Shape) (k : Nat) (x : GlobalWords g.rows g.cols)
    (ambient : DistState) (value : GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : LocalExact value) (outer : NodeExact value) :
    let l := launch g
    let m := boot g x ambient
    CanCompleteFromEveryPrefix l m ∧ Completes l m ∧
    ImplementsAll l m (fun f => NativeWaits f ∧ g.Output value f ∧ Framed g m f) ∧
    (∃ cs f, ThreadRun g k (l.initial m) cs f ∧ Complete f) ∧
    (∀ cs f, Run l (l.initial m) cs f → ThreadRun g k (l.initial m) cs f ∧
      Framed g m f ∧ ∃ rest z, ThreadRun g k f rest z ∧ Complete z) := by
  intro l m
  obtain ⟨progress,done,frame,all⟩ := native_grid g x ambient value finite inner outer
  have start : Run (launch g) ((launch g).initial (boot g x ambient)) [] (l.initial m) := .nil _
  refine ⟨progress,done,all,?_,?_⟩
  · obtain ⟨cs,f,run,complete,_⟩ := done
    exact ⟨cs,f,(thread_run_iff start).2 run,complete⟩
  · intro cs f run
    obtain ⟨rest,z,more,complete⟩ := progress cs f run
    exact ⟨(thread_run_iff start).2 run,frame _ _ run,rest,z,(thread_run_iff run).2 more,complete⟩

#axiomsClean step_refined
/--
info: Trust assumptions used by step_refined:
  none
-/
#guard_msgs in
#print_trust_assumptions step_refined

#axiomsClean next_prefix
/--
info: Trust assumptions used by next_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions next_prefix

#axiomsClean thread_run_iff
/--
info: Trust assumptions used by thread_run_iff:
  none
-/
#guard_msgs in
#print_trust_assumptions thread_run_iff

#axiomsClean threaded_grid
/--
info: Trust assumptions used by threaded_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions threaded_grid

end
end VeriTile.Bench.T06.HostShard.Stream.Sweep
