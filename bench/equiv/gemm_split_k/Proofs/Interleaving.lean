import bench.equiv.gemm_split_k.RealCorrect
import VeriTile.Dist.Protocol.Basic

/-! Lost update on a 1×4 by 4×1 input. A plain load and a later store
can be separated by another CTA in the signed distributed execution. A and
B are immutable in this launch. At the store we replay the actual non-atomic
program with its captured C value, so the contribution comes from execR. -/
namespace VeriTile.Bench.GemmSplitK.LostUpdate
open Triton Dist Equiv
noncomputable section

def input : BlockState :=
  { (default : BlockState) with
    mem := fun r i => .real (if r = "A" then if i < 2 then 1 else 3
      else if r = "B" then 1 else 0) }

def dest : Addr := ⟨.global 0,"C",0⟩
def worker (p : Nat) : Agent := .cta ⟨0,[0,p]⟩
def load (p : Nat) : Emission := ⟨worker p,.access .load dest .plain,.noValue⟩

inductive Phase where
  | start (p : Nat)
  | write (p : Nat) (old : MemCell)

/-- Each resumed program sees its own original C read. All other operands
come from the current rank-zero memory. The two stores leave A and B intact. -/
def resumed (s : DistState) (p : Nat) (old : MemCell) : BlockState :=
  { input with mem := fun r i => if r = "C" ∧ i = 0 then old else rankZeroMemory s.cell r i
               pids := fun a => if a = 1 then p else 0
               numPids := (grid 1 2).toNumPids }

def inputs : Set Addr :=
  {a | a.space = .global 0 ∧ (a.region = "A" ∨ a.region = "B") ∧ a.offset < 4}

def resume (a : Agent) (p : Nat) (old : MemCell) : Segment :=
  ⟨a, fun s => (execR .triv (nonAtomic 1).toAlgKernel (resumed s p old)).map
      (fun f => s.putCell dest (f.mem "C" 0)), fun _ => inputs, fun _ => {dest}⟩

def cont (p : Nat) (xs : List (Option MemCell)) : Phase :=
  .write p ((xs[0]?.join).getD (.real 0))

def launch : Launch Phase where
  program a := {
    segment := fun
      | .start _ => Protocol.idleSegment a
      | .write p old => resume a p old
    next := fun phase _ => match phase with
      | .start p => .emitGroup (load p) [] (cont p)
      | .write .. => .finish }
  start a := if a = worker 0 then some (.start 0)
    else if a = worker 1 then some (.start 1) else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := Protocol.Examples.writes

def waiting (s : Config Phase) (p : Nat) : Config Phase :=
  {s with history := s.history ++ [.segment (worker p) ∅ ∅]
          pc := Function.update s.pc (worker p) (some (.waiting (load p) [] (cont p)))}

def captured (s : Config Phase) (p : Nat) : Config Phase :=
  {waiting s p with history := (waiting s p).history ++ [.issued (worker p) (load p)]
                    pc := Function.update (waiting s p).pc (worker p)
                      (some (.ready (.write p (s.mem.cell dest))))}

def stored (s : Config Phase) (p : Nat) (v : ℝ) : Config Phase :=
  {s with mem := s.mem.putCell dest (.real v)
          history := s.history ++ [.segment (worker p) inputs {dest}]
          pc := Function.update s.pc (worker p) none}

theorem prepare (s : Config Phase) (p : Nat) (atPC : s.pc (worker p) = some (.ready (.start p))) :
    step launch s (.agent (worker p)) (waiting s p) := by
  exact .segment atPC rfl rfl (by simp [launch,Protocol.idleSegment]) rfl

theorem capture (s : Config Phase) (p : Nat) (free : ∀ q, ¬ InFlight (waiting s p).trace q) :
    step launch (waiting s p) (.agent (worker p)) (captured s p) := by
  refine step.fire (l := launch) (s := waiting s p) (a := worker p) (h := load p) (t := []) (k := cont p)
    (final := ⟨s.mem,(waiting s p).history ++ [.issued (worker p) (load p)],s.pending⟩)
    (values := [some (s.mem.cell dest)]) ?_ ?_ ?_
  · simp [waiting]
  · simp [load, worker, Agent.within, Agent.cta?]
  · exact .cons (by simp [load,Event.AccessibleBy,Event.accesses,AccessibleAt,Accessible,dest,worker]; rintro _ _ _ rfl rfl rfl; simp [Agent.rankOf])
      (fun _ q _ _ => free q)
      (by simp [PendingFence,PendingArrival,load]) (.load ..) (.nil _)

theorem store (s : Config Phase) (p : Nat)
    (atPC : s.pc (worker p) = some (.ready (.write p (.real 0))))
    (free : ∀ q, ¬ InFlight s.trace q)
    (value : ℝ)
    (computed : exactOps.update (resumed s.mem p (.real 0)).mem 1 0 2 p 0 = value) :
    step launch s (.agent (worker p)) (stored s p value) := by
  refine step.segment (l := launch) (s := s) (a := worker p) (pc := .write p (.real 0))
    (mem := s.mem.putCell dest (.real value)) (seg := resume (worker p) p (.real 0)) atPC rfl rfl ?_ ?_
  · intro q h
    have g : q.space = .global 0 := by
      change q ∈ inputs ∪ {dest} at h
      rcases h with h|h
      · exact h.1
      · rw [show q = dest from h]; rfl
    exact ⟨by simp [AccessibleAt,Accessible,g,worker,Agent.rankOf],free q⟩
  · obtain ⟨f,hf,hm⟩ := (eachBlock .triv 1 (by decide)).2.2 (resumed s.mem p (.real 0))
    have cell : f.mem "C" 0 = .real value := by
      rw [hm,← computed]
      rfl
    simp only [resume,hf,Option.map_some,cell]

def start := launch.initial (singleInitial input)
def twoReads := captured (captured start 0) 1
def firstWrite := stored twoReads 0 2
def final := stored firstWrite 1 6

/-- Both CTAs read zero, then the second overwrites 2 with 6. -/
theorem lost : CompleteOutput launch (singleInitial input) (fun m => m dest) (.real 6) := by
  refine ⟨[.agent (worker 0),.agent (worker 0),.agent (worker 1),.agent (worker 1),
    .agent (worker 0),.agent (worker 1)],final,?_,?_,?_⟩
  · refine Run.cons (prepare start 0 ?_) (.cons (capture start 0 ?_)
      (.cons (prepare (captured start 0) 1 ?_) (.cons (capture (captured start 0) 1 ?_)
      (.cons (store twoReads 0 ?_ ?_ 2 ?_) (.cons (store firstWrite 1 ?_ ?_ 6 ?_) (.nil _))))))
    all_goals
      first
      | rfl
      | solve | simp [InFlight,Transfer.pending,Machine.trace,Occurrence.event?,load,waiting,captured,
          twoReads,firstWrite,stored,start,Launch.initial,launch,worker,dest]
      | change (0 : ℝ) + (1*1 + 1*1) = 2; norm_num
      | change (0 : ℝ) + (3*1 + 3*1) = 6; norm_num
  · constructor
    · intro a
      by_cases ha : a = worker 0 <;> by_cases hb : a = worker 1 <;>
        simp [final,firstWrite,stored,twoReads,captured,waiting,start,Launch.initial,launch,
          Function.update,ha,hb]
    · simp [final,firstWrite,stored,twoReads,captured,waiting,start,Launch.initial]
  · exact DistState.cell_putCell _ _ _

/-- Refutation at completion with both successful source executions, using
the signed one-actor embedding for the original 1×1 launch. -/
theorem not_distEquiv :
    ¬ DistEquiv (singleLaunch Protocol.Examples.writes .triv (whole 1).toAlgKernel input)
      launch (singleInitial input) (fun m => m dest) := by
  intro eq
  obtain ⟨f,hf,hm⟩ := (eachBlock .triv 1 (by decide)).1 input
  have haveSix := (eq _).mpr lost
  have obs : f.mem "C" 0 = .real 6 :=
    (oneActorOutputs Protocol.Examples.writes hf (fun m => m "C" 0)).mp haveSix
  have value : f.mem "C" 0 = .real 8 := by
    rw [hm]
    change MemCell.real ((0 : ℝ) + 1*1 + 1*1 + 3*1 + 3*1) = .real 8
    norm_num
  have bad := congrArg exactOps.read (value.symm.trans obs)
  change (8 : ℝ) = 6 at bad
  norm_num at bad

/-- On the same inputs, even the reverse split order reaches 8. -/
theorem atomic_control (order : BlockOrder (.grid (grid 1 2))) :
    ∃ f, runPartition .triv (splitK 1).toAlgKernel order input = some f ∧
      f.readMem "C" 0 = 8 := by
  obtain ⟨f,done,e⟩ := runFormula (eachBlock .triv 1 (by decide)).2.1 (.inr rfl) input order
  refine ⟨f,done,?_⟩
  change output 1 f.mem 0 = 8
  rw [e]
  change (0 : ℝ) + 1*1 + 1*1 + 3*1 + 3*1 = 8
  norm_num

#axiomsClean atomic_control
#axiomsClean lost
#axiomsClean not_distEquiv

end
end VeriTile.Bench.GemmSplitK.LostUpdate
