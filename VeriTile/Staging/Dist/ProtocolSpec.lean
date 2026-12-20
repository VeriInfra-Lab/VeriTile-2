/- S6.1 unsigned protocol interfaces (#60). The core protocol framework and
the proved bounded ring queue live in `VeriTile.Dist.Protocol.Core` and
`VeriTile.Dist.Protocol.RingQueue`; the remaining unsigned protocol interfaces
stay here. -/
import VeriTile.Staging.Dist.JudgmentSpec
import VeriTile.Dist.Protocol.RingQueue

namespace VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open Examples

/-- The completion of a blocking or nonblocking put may publish the chunk and
raise its flag in the same delivery occurrence. The writer owns its staging cells. -/
inductive FlagPublication where
  | direct
  | put (source : Addr → Addr) (nbi : Bool)

structure OneShotFlag where
  writer : Agent
  readers : List Agent
  flag : Addr
  chunk : List (Addr × MemCell)
  receipt : Agent → Addr → Addr
  publish : FlagPublication
  release : Mode
  acquire : Mode

namespace OneShotFlag

def staged (f : OneShotFlag) : List (Addr × MemCell) :=
  match f.publish with
  | .direct => []
  | .put source _ => f.chunk.map fun (p,v) => (source p,v)

def receipts (f : OneShotFlag) (a : Agent) : List (Addr × MemCell) :=
  f.chunk.map fun (p,v) => (f.receipt a p,v)

/-- Sequential initialization of source cells (for put), publication of the
chunk and flag, and readback of each observed payload into private result cells. -/
def sequentialWrites (f : OneShotFlag) : List (Addr × MemCell) :=
  f.staged ++ f.chunk ++ [(f.flag, .of .nat 1)] ++ f.readers.flatMap f.receipts

def body (f : OneShotFlag) (a : Agent) : Option (List Instr) :=
  if a = f.writer then some (match f.publish with
    | .direct => f.chunk.map (fun (p,v) => store p v) ++ [signal (.word f.flag) .set 1 f.release]
    | .put _ nbi =>
      let transfer : Transfer := ⟨f.staged.map Prod.fst, f.chunk.map Prod.fst, nbi,
        some ⟨.word f.flag, .set, 1, f.release⟩⟩
      f.staged.map (fun (p,v) => store p v) ++ [.emit (.initiate transfer) .noValue])
  else if a ∈ f.readers then
    some (wait (.word f.flag) .eq 1 f.acquire :: f.chunk.map (fun (p,_) => .copy p (f.receipt a p)))
  else none

structure Valid (f : OneShotFlag) (l : Launch P) (s : DistState) : Prop where
  hasReaders : f.readers ≠ []
  oneRole : f.writer ∉ f.readers
  uniqueReaders : f.readers.Nodup
  hasPayload : f.chunk ≠ []
  separate : (f.sequentialWrites.map Prod.fst).Nodup
  initiallyClear : s.cell f.flag = .of .nat 0
  writerAccess : ∀ p ∈ f.flag :: (f.staged ++ f.chunk).map Prod.fst, AccessibleAt l.symm f.writer p
  readerAccess : ∀ a ∈ f.readers, ∀ p ∈ f.flag :: (f.chunk ++ f.receipts a).map Prod.fst,
    AccessibleAt l.symm a p
  visible : ∀ a ∈ f.readers, ∀ p ∈ f.chunk.map Prod.fst, Mode.Pairs l.reach p f.writer a f.release f.acquire
  /-- The staging cells of an NBI put are global memory, so its completion can still
  read them after its writer has returned (S6.3/#62). A blocking put reads its
  staging cells at initiation, while the writer runs, so they may lie in any space
  the writer can access. -/
  stagedGlobal : ∀ source, f.publish = .put source true →
    ∀ p ∈ f.staged.map Prod.fst, ∃ r, p.space = .global r

end OneShotFlag

/-- In each generation, each participant publishes its owned tile, arrives,
waits for all participants, then copies each cell of a peer's tile to an owned result. Each
generation uses separate payload and result cells, so faster participants may
start the next generation before every reader finishes the previous one. -/
structure PhaseBarrier where
  width : Nat
  members : List Agent
  phases : Nat
  counter : Counter
  peer : Agent → Agent
  payload : Nat → Agent → Fin width → Addr
  receipt : Nat → Agent → Fin width → Addr
  value : Nat → Agent → Fin width → MemCell
  release : Mode
  acquire : Mode

namespace PhaseBarrier

def round (b : PhaseBarrier) (n : Nat) (a : Agent) : List Instr :=
  (List.finRange b.width).map (fun k => store (b.payload n a k) (b.value n a k)) ++
    [signal b.counter .add 1 b.release, wait b.counter .ge ((n+1)*b.members.length) b.acquire] ++
    (List.finRange b.width).map (fun k => .copy (b.payload n (b.peer a) k) (b.receipt n a k))

def body (b : PhaseBarrier) (a : Agent) : Option (List Instr) :=
  if a ∈ b.members then some ((List.range b.phases).flatMap (fun n => b.round n a)) else none

/-- Phase-major reference: all publishers write, then all readers copy. The
reference depends only on the inputs and peer map, independent of a schedule. -/
def sequentialWrites (b : PhaseBarrier) : List (Addr × MemCell) :=
  (List.range b.phases).flatMap fun n =>
    b.members.flatMap (fun a => (List.finRange b.width).map fun k => (b.payload n a k, b.value n a k)) ++
    b.members.flatMap (fun a => (List.finRange b.width).map fun k => (b.receipt n a k, b.value n (b.peer a) k))

structure Valid (b : PhaseBarrier) (l : Launch P) : Prop where
  hasMembers : b.members ≠ []
  uniqueMembers : b.members.Nodup
  hasPhases : 0 < b.phases
  barrierObject : match b.counter with
    | .phase c _ => ∀ a ∈ b.members, a.cta? = some c
    | .rendezvous _ => True
    | _ => False
  roster : l.roster b.counter = some b.members
  initiallyZero : l.initialCount b.counter = 0
  participatingPeer : ∀ a ∈ b.members, b.peer a ∈ b.members
  separate : (b.sequentialWrites.map Prod.fst).Nodup
  storage : ∀ n < b.phases, ∀ a ∈ b.members, ∀ k,
    AccessibleAt l.symm a (b.payload n a k) ∧ AccessibleAt l.symm a (b.payload n (b.peer a) k) ∧
      AccessibleAt l.symm a (b.receipt n a k)
  visible : ∀ n < b.phases, ∀ a ∈ b.members, ∀ k,
    Mode.Pairs l.reach (b.payload n (b.peer a) k) (b.peer a) a b.release b.acquire

end PhaseBarrier

namespace Examples

private def syncCell (offset : Nat) : Addr := ⟨.global 1, "protocol", offset⟩

/-- The same two-word publication using direct CUDA stores or the completion
of an NBI NVSHMEM put from separate staging cells. -/
def flagExample (viaPut : Bool) : OneShotFlag where
  writer := .rank 0
  readers := [.rank 1]
  flag := syncCell 0
  chunk := [(syncCell 1, .of .nat 31), (syncCell 2, .of .nat 47)]
  receipt _ p := syncCell (p.offset + 2)
  publish := if viaPut then .put (fun p => ⟨.global 0, "staging", p.offset⟩) true else .direct
  release := if viaPut then .shmem .release else .atomic .sys .release
  acquire := if viaPut then .shmem .acquire else .atomic .sys .acquire

example (viaPut : Bool) : (((flagExample viaPut).sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2)
    exampleState).cell (syncCell 4)).readAs .nat = some 47 := by cases viaPut <;> rfl

-- Inspect the generated operands and completion binding directly.
private def flagSend? : Instr → Option (Sum Bump Transfer)
  | .emit (.bump b) _ => some (.inl b)
  | .emit (.initiate t) _ => some (.inr t)
  | _ => none

example : (((flagExample false).body (.rank 0)).getD []).filterMap flagSend? =
    [.inl ⟨.word (syncCell 0), .set, 1, .atomic .sys .release⟩] := rfl

example : (((flagExample true).body (.rank 0)).getD []).filterMap flagSend? =
    [.inr ⟨[⟨.global 0, "staging", 1⟩, ⟨.global 0, "staging", 2⟩],
      [syncCell 1, syncCell 2], true, some ⟨.word (syncCell 0), .set, 1, .shmem .release⟩⟩] := rfl

/-- A GPU-scoped acquire on rank 1 cannot synchronize with the rank-0 writer. -/
example : ¬ Mode.Pairs .global (syncCell 1) (flagExample false).writer (.rank 1)
    (flagExample false).release (.atomic .gpu .acquire) := by
  intro h; exact Nat.noConfusion h.2.2.2

/-- Two ranks exchange values across two generations of the same rendezvous. -/
def phaseExample : PhaseBarrier where
  width := 2
  members := [.rank 0, .rank 1]
  phases := 2
  counter := .rendezvous 7
  peer a := if a = .rank 0 then .rank 1 else .rank 0
  payload n a k := syncCell (8*n + 2*a.rankOf + k.val)
  receipt n a k := syncCell (8*n + 4 + 2*a.rankOf + k.val)
  value n a k := .of .nat (10*n + a.rankOf + 1 + 100*k.val)
  release := .atomic .sys .release
  acquire := .atomic .sys .acquire

private def phaseEnv : Launch Unit :=
  { exampleEnv writes with roster := fun c => if c = phaseExample.counter then some phaseExample.members else none }
private abbrev phaseLaunch := launch phaseEnv phaseExample.body

private theorem phaseValid : phaseExample.Valid phaseLaunch := by
  constructor
  · decide
  · decide
  · decide
  · trivial
  · rfl
  · rfl
  · decide
  · decide
  · intro n _ a _ k
    exact ⟨⟨trivial, Or.inr rfl⟩, ⟨trivial, Or.inr rfl⟩, ⟨trivial, Or.inr rfl⟩⟩
  · intro _ _ _ _ _; exact ⟨rfl, rfl, trivial, trivial⟩

private theorem phase_code (a : Agent) (mem : a ∈ phaseExample.members) :
    (phaseExample.body a).getD [] =
      phaseExample.round 0 a ++ phaseExample.round 1 a := by
  simp only [PhaseBarrier.body, mem, if_pos, Option.getD_some]
  rfl

private theorem phase_noInit (a : Agent) (transfer : Transfer) :
    (a, .initiate transfer) ∉ scriptTrace a ((phaseExample.body a).getD []) := by
  by_cases mem : a ∈ phaseExample.members
  · rw [phase_code a mem]
    simp [PhaseBarrier.round, phaseExample, List.finRange_succ, store, signal, wait, scriptTrace]
  · simp [PhaseBarrier.body, mem, scriptTrace]

/-- Check the actual two-generation source script entry by entry. The two
arrivals have their own intervening waits, with thresholds 2 and 4. -/
private theorem phase_script_discipline (a : Agent) :
    RosterDiscipline phaseLaunch (scriptTrace a ((phaseExample.body a).getD [])) := by
  by_cases mem : a ∈ phaseExample.members
  · rw [phase_code a mem]
    have roster : phaseLaunch.roster phaseExample.counter = some phaseExample.members := by
      simp [phaseLaunch, launch, phaseEnv]
    have nodup : phaseExample.members.Nodup := by decide
    refine RosterDiscipline.of_entries fun i hi c barrier => ?_
    simp only [PhaseBarrier.round, phaseExample, List.finRange_succ, List.finRange_zero,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      store, signal, wait, scriptTrace, List.length_cons, List.length_nil] at hi ⊢
    interval_cases i <;>
      simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons,
        List.take_zero] <;>
      refine ⟨fun b hb hc => ?_, fun cmp n m ms hw hr => ?_⟩
    all_goals first
      | (simp only [Event.bump?, reduceCtorEq] at hb; done)
      | (simp only [Event.wait.injEq, reduceCtorEq] at hw; done)
      | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
         refine ⟨_, _, roster, nodup, rfl, mem, rfl, ?_⟩
         first
         | (left; simp [Trace.arrivals, Event.bump?]; done)
         | (right; exact ⟨.atomic .sys .acquire, by simp [Trace.arrivals, Event.bump?, phaseExample]⟩))
      | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
         change phaseLaunch.roster phaseExample.counter = some ms at hr
         rw [roster, Option.some.injEq] at hr; subst ms
         refine ⟨mem, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?, phaseExample])
  · rw [show (phaseExample.body a).getD [] = [] by simp [PhaseBarrier.body, mem]]
    exact RosterDiscipline.of_quiet (by simp [scriptTrace])

/-- Every finite run of the actual two-rank, two-generation phase example
satisfies the full roster discipline. The proof retains the original
rendezvous, payload copies, member list, and thresholds. -/
theorem phaseExample_rosters :
    ∀ s sched f, Run phaseLaunch (phaseLaunch.initial s) sched f →
      RosterDiscipline phaseLaunch f.trace := by
  intro s sched f run
  apply RosterDiscipline.of_actors
  intro a
  exact (phase_script_discipline a).of_prefix (script_prefix phase_noInit run a)

#axiomsClean phaseExample_rosters

private def phaseArrival (a : Agent) : Agent × Event :=
  (a, .bump ⟨phaseExample.counter, .add, 1, phaseExample.release⟩)

-- The actual roster rejects a nonmember's arrival (R-a).
private theorem phaseNonmemberRejected :
    ¬ RosterDiscipline phaseLaunch [phaseArrival (.rank 2)] := by
  intro discipline
  obtain ⟨members, _, roster, _, _, mem, _, _⟩ :=
    (discipline [] (phaseArrival (.rank 2)) [] rfl phaseExample.counter
      (by trivial)).1 _ rfl rfl
  have expected : phaseLaunch.roster phaseExample.counter = some phaseExample.members := rfl
  rw [expected, Option.some.injEq] at roster
  subst members
  exact (by decide : Agent.rank 2 ∉ phaseExample.members) mem

-- A second arrival before the first wait violates alternation (R-b).
private theorem phaseRepeatedArrivalRejected :
    ¬ RosterDiscipline phaseLaunch [phaseArrival (.rank 0), phaseArrival (.rank 0)] := by
  intro discipline
  obtain ⟨_, _, _, _, _, _, _, after⟩ :=
    (discipline [phaseArrival (.rank 0)] (phaseArrival (.rank 0)) [] rfl
      phaseExample.counter (by trivial)).1 _ rfl rfl
  rcases after with before | ⟨m, seen⟩
  · exact (by decide : (1 : Nat) ≠ 0) before
  · simp [phaseArrival] at seen

-- Threshold 3 is neither the actual first round's 2 nor a valid wait (R-c).
private theorem phaseWrongThresholdRejected :
    ¬ RosterDiscipline phaseLaunch
      [phaseArrival (.rank 0), (.rank 0, .wait phaseExample.counter .ge 3 phaseExample.acquire)] := by
  intro discipline
  have threshold := (discipline [phaseArrival (.rank 0)]
    (.rank 0, .wait phaseExample.counter .ge 3 phaseExample.acquire) [] rfl
    phaseExample.counter (by trivial)).2 .ge 3 phaseExample.acquire phaseExample.members rfl rfl
  exact (by decide : (3 : Nat) ≠ 2) threshold.2.2.2

#axiomsClean phaseNonmemberRejected
#axiomsClean phaseRepeatedArrivalRejected
#axiomsClean phaseWrongThresholdRejected

private def phaseChoices : List Agent :=
  List.replicate 6 (.rank 0) ++ List.replicate 6 (.rank 1) ++
  List.replicate 16 (.rank 0) ++ List.replicate 16 (.rank 1) ++
  List.replicate 11 (.rank 0) ++ List.replicate 11 (.rank 1)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 12000000 in
/-- Non-vacuity: the actual two-rank phase launch completes both generations
from its stated initial state. Each member's complete trace contains both
waits, and all eight receipt cells store the other rank's actual payload. -/
theorem phaseExample_complete_replay :
    ∃ sched final, Run phaseLaunch (phaseLaunch.initial exampleState) sched final ∧
      Complete final ∧
      (final.mem.cell (syncCell 4)).readAs .nat = some 2 ∧
      (final.mem.cell (syncCell 5)).readAs .nat = some 102 ∧
      (final.mem.cell (syncCell 6)).readAs .nat = some 1 ∧
      (final.mem.cell (syncCell 7)).readAs .nat = some 101 ∧
      (final.mem.cell (syncCell 12)).readAs .nat = some 12 ∧
      (final.mem.cell (syncCell 13)).readAs .nat = some 112 ∧
      (final.mem.cell (syncCell 14)).readAs .nat = some 11 ∧
      (final.mem.cell (syncCell 15)).readAs .nat = some 111 ∧
      ∀ a ∈ phaseExample.members,
        final.trace.filter (fun y => decide (y.1 = a)) =
          scriptTrace a ((phaseExample.body a).getD []) := by
  let result := SourceReplay.replay phaseEnv phaseExample.body
    (SourceReplay.start phaseEnv phaseExample.body exampleState) phaseChoices
  have ok : result.isSome := by decide +revert
  let witness := result.get ok
  have complete : Complete witness.1.cfg := by
    constructor
    · intro a
      by_cases h0 : a = .rank 0
      · subst a; rfl
      by_cases h1 : a = .rank 1
      · subst a; rfl
      apply RingQueue.ParityRace.inactivePC witness.2
      change (phaseExample.body a).map Cursor.ready = none
      simp [PhaseBarrier.body, phaseExample, h0, h1]
    · intro o member
      rw [witness.1.pending] at member
      cases member
  refine ⟨_, witness.1.cfg, witness.2, complete,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun a _ => ?_⟩
  exact script_complete phase_noInit witness.2 complete a

#axiomsClean phaseExample_complete_replay

example :
    let final := phaseExample.sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState
    (final.cell (syncCell 12)).readAs .nat = some 12 ∧
    (final.cell (syncCell 13)).readAs .nat = some 112 := ⟨rfl, rfl⟩

private def phaseWait? : Instr → Option (Counter × Cmp × Nat × Mode)
  | .emit (.wait c cmp n m) _ => some (c,cmp,n,m)
  | _ => none

example : ((phaseExample.body (.rank 0)).getD []).filterMap phaseWait? =
    [(.rendezvous 7, .ge, 2, .atomic .sys .acquire),
     (.rendezvous 7, .ge, 4, .atomic .sys .acquire)] := rfl

-- Rank 1 skips its second generation. The two straight-line programs issue
-- only three arrivals, fewer than rank 0's final threshold of four.
private def skipsLast (a : Agent) : Option (List Instr) :=
  if a = .rank 1 then some (phaseExample.round 0 a) else phaseExample.body a

example : phaseExample.body (.rank 1) ≠ skipsLast (.rank 1) := by
  intro h
  have impossible : (some 12 : Option Nat) = some 6 := congrArg (Option.map List.length) h
  contradiction

example : ¬ Cmp.ge.holds
    ((phaseExample.members.flatMap fun a => (skipsLast a).getD []).countP (fun i =>
      match i with
      | .emit (.bump b) _ => b == ⟨.rendezvous 7, .add, 1, .atomic .sys .release⟩
      | _ => false)) (2 * phaseExample.members.length) := by
  change ¬ 4 ≤ 3
  decide

end Examples

/-- The finite roster fixes the reference order. Each member contributes its listed
exact-real increments in program order, to the same physical cell. -/
structure AtomicAccumulation where
  agents : List Agent
  unique : agents.Nodup
  target : Addr
  increments : Agent → List ℝ

namespace AtomicAccumulation

/-- Use the real payload accessor of the upstream atomic-add trace model.
The initial-state premise excludes its fallback for non-real or undefined cells. -/
noncomputable def add (x : ℝ) (old : VeriTile.Triton.MemCell) : VeriTile.Triton.MemCell :=
  .real (old.realPayload + x)

/-- Only system-scope atomic updates are emitted. The generated per-agent body
depends on the inputs alone, so returned old values never determine later work. -/
noncomputable def body (q : AtomicAccumulation) (a : Agent) : Option (List Instr) :=
  if a ∈ q.agents then
    some ((q.increments a).map fun x =>
      .emit (.access .update q.target (.atomic .sys .relaxed)) (.update (add x)))
  else none

/-- The independent reference visits the roster in the declared order and each
member's increments in list order. It starts from the cell's actual initial value. -/
noncomputable def total (q : AtomicAccumulation) (initial : ℝ) : ℝ :=
  (q.agents.flatMap q.increments).foldl (· + ·) initial

/-- The update in the distributed step contributes exactly the same real
operand as the upstream single-address atomic-add trace event. -/
theorem add_upstream (tid : VeriTile.Triton.ThreadId) (p : Addr) (initial x : ℝ) :
    (add x (.real initial)).realPayload =
      initial + VeriTile.Triton.Trace.atomicAddRealSum
        [VeriTile.Triton.Stmt.atomicTraceEvent tid p.region p.offset .real x]
        (p.region, p.offset) := by
  simp [add]

/-- Two indivisible real additions commute, including at the same address. -/
theorem add_swap (initial x y : ℝ) :
    add y (add x (.real initial)) = add x (add y (.real initial)) := by
  simp [add, add_right_comm]

/-! Proof of S6.5, per cell and without C3: an invariant over every reachable
configuration records each member's remaining increments, the target value as
the initial value plus the increments already applied, and the history as idle
segments and system-scope atomic updates of the target. -/

private noncomputable def instrs (q : AtomicAccumulation) (xs : List ℝ) : List Instr :=
  xs.map fun x => .emit (.access .update q.target (.atomic .sys .relaxed)) (.update (add x))

private theorem body_of_mem (q : AtomicAccumulation) {a : Agent} (h : a ∈ q.agents) :
    q.body a = some (q.instrs (q.increments a)) := by
  simp [body, h, instrs]

private theorem body_of_not_mem (q : AtomicAccumulation) {a : Agent} (h : a ∉ q.agents) :
    q.body a = none := by
  simp [body, h]

private def readyBit {P : Type} : Option (Cursor P) → Nat
  | some (.ready _) => 1
  | _ => 0

/-- The cursor of a member with remaining increments `xs`. -/
private def Shape {P : Type} (q : AtomicAccumulation) (enc : Agent → List Instr → P)
    (cur : Option (Cursor P)) (xs : List ℝ) (a : Agent) : Prop :=
  (cur = none ∧ xs = []) ∨ cur = some (.ready (enc a (q.instrs xs))) ∨
    ∃ x r, xs = x :: r ∧ cur = some (.waiting
      ⟨a, .access .update q.target (.atomic .sys .relaxed), .update (add x)⟩ []
      fun _ => enc a (q.instrs r))

private structure Inv {P : Type} (q : AtomicAccumulation) (s : DistState) (initial : ℝ)
    (enc : Agent → List Instr → P) (c : Config P) (rem : Agent → List ℝ) : Prop where
  pending : c.pending = []
  history : ∀ x ∈ c.history, (∃ a, x = .segment a ∅ ∅) ∨
    ∃ a e, x = .issued a e ∧ e.event = .access .update q.target (.atomic .sys .relaxed)
  outside : ∀ a, a ∉ q.agents → c.pc a = none
  suffix : ∀ a ∈ q.agents, Suffix (q.instrs (q.increments a)) (q.instrs (rem a))
  cursor : ∀ a ∈ q.agents, Shape q enc (c.pc a) (rem a) a
  mem : ∃ acc, c.mem = s.putCell q.target (.real (initial + acc)) ∧
    acc + (q.agents.map fun a => (rem a).sum).sum = (q.agents.map fun a => (q.increments a).sum).sum

/-- Remaining work: two scheduling points per increment and one per ready cursor. -/
private def weight {P : Type} (q : AtomicAccumulation) (c : Config P) (rem : Agent → List ℝ) : Nat :=
  (q.agents.map fun a => 2 * (rem a).length + readyBit (c.pc a)).sum

private theorem sum_update {M : Type} [AddCommMonoid M] {L : List Agent} (nd : L.Nodup)
    {a : Agent} (ha : a ∈ L) (f g : Agent → M) (off : ∀ b, b ≠ a → f b = g b) :
    (L.map f).sum + g a = (L.map g).sum + f a := by
  induction L with
  | nil => cases ha
  | cons b L ih =>
    rw [List.nodup_cons] at nd
    simp only [List.map_cons, List.sum_cons]
    by_cases hb : b = a
    · subst hb
      rw [List.map_congr_left (fun c hc => off c (fun h => nd.1 (h ▸ hc)))]
      abel
    · rw [off b hb, add_assoc, ih nd.2 ((List.mem_cons.mp ha).resolve_left (fun h => hb h.symm)),
        add_assoc]

private theorem putCell_self (s : DistState) (p : Addr) : s.putCell p (s.cell p) = s := by
  cases s
  simp [DistState.putCell]

private theorem putCell_putCell (s : DistState) (p : Addr) (u v : MemCell) :
    (s.putCell p u).putCell p v = s.putCell p v := by
  simp [DistState.putCell]

private theorem total_eq (q : AtomicAccumulation) (initial : ℝ) :
    q.total initial = initial + (q.agents.map fun a => (q.increments a).sum).sum := by
  have fold : ∀ (xs : List ℝ) (init : ℝ), xs.foldl (· + ·) init = init + xs.sum := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih => intro init; simp [ih, add_assoc]
  rw [total, fold]
  congr 1
  induction q.agents with
  | nil => simp
  | cons a as ih => simp [List.flatMap_cons, List.sum_append, ih]

section
variable {P : Type} {q : AtomicAccumulation} {s : DistState} {initial : ℝ}
  {enc : Agent → List Instr → P}

private theorem Inv.free {c : Config P} {rem : Agent → List ℝ}
    (inv : Inv q s initial enc c rem) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨o, ho, ev⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, e, rfl, he⟩
    · simp [Occurrence.event?] at ev
    · simp only [Occurrence.event?, Option.some.injEq] at ev
      subst ev
      simp [he]
  simp [Transfer.pending, hz] at pos

/-- A step of one member changes only its cursor, its remaining list and the
recorded history; every other member's obligations carry over. -/
private theorem Inv.update {c t : Config P} {rem : Agent → List ℝ}
    (inv : Inv q s initial enc c rem) {a : Agent} {cur : Option (Cursor P)} {xs : List ℝ}
    {o : Occurrence} (pending : t.pending = []) (history : t.history = c.history ++ [o])
    (fresh : (∃ b, o = .segment b ∅ ∅) ∨
      ∃ b e, o = .issued b e ∧ e.event = .access .update q.target (.atomic .sys .relaxed))
    (pc : t.pc = Function.update c.pc a cur)
    (suffix : Suffix (q.instrs (q.increments a)) (q.instrs xs)) (shape : Shape q enc cur xs a)
    (mem : ∃ acc, t.mem = s.putCell q.target (.real (initial + acc)) ∧
      acc + (q.agents.map fun b => (Function.update rem a xs b).sum).sum =
        (q.agents.map fun b => (q.increments b).sum).sum)
    (ha : a ∈ q.agents) :
    Inv q s initial enc t (Function.update rem a xs) where
  pending := pending
  history := by
    intro y hy
    rw [history] at hy
    rcases List.mem_append.mp hy with old | new
    · exact inv.history y old
    · rw [List.mem_singleton.mp new]; exact fresh
  outside := by
    intro b hb
    rw [pc, Function.update_of_ne (by rintro rfl; exact hb ha)]
    exact inv.outside b hb
  suffix := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa using suffix
    · simpa [Function.update_of_ne e] using inv.suffix b hb
  cursor := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa [pc] using shape
    · simpa [pc, Function.update_of_ne e] using inv.cursor b hb
  mem := mem

private theorem weight_update {c t : Config P} {rem : Agent → List ℝ} {a : Agent}
    (ha : a ∈ q.agents) {cur : Option (Cursor P)} {xs : List ℝ}
    (pc : t.pc = Function.update c.pc a cur)
    (drop : 2 * xs.length + readyBit cur + 1 = 2 * (rem a).length + readyBit (c.pc a)) :
    q.weight t (Function.update rem a xs) + 1 = q.weight c rem := by
  have key := sum_update q.unique ha (fun b => 2 * (rem b).length + readyBit (c.pc b))
    (fun b => 2 * (Function.update rem a xs b).length + readyBit (t.pc b)) (by
      intro b hb
      simp [pc, Function.update_of_ne hb])
  simp only [pc, Function.update_self] at key drop
  unfold weight
  rw [pc]
  omega

variable {l : Launch P}

/-- Every step from a configuration satisfying the invariant keeps it and
consumes exactly one unit of remaining work. -/
private theorem Inv.step
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (writes : l.cells.put = DistState.putCell)
    {c t : Config P} {rem : Agent → List ℝ} {ch : Choice}
    (inv : Inv q s initial enc c rem) (move : VeriTile.Dist.step l c ch t) :
    ∃ rem', Inv q s initial enc t rem' ∧ q.weight t rem' + 1 = q.weight c rem := by
  cases move with
  | @segment a pc seg mem atPC hcode owner access success =>
    by_cases ha : a ∈ q.agents
    swap
    · simp [inv.outside a ha] at atPC
    obtain ⟨hseg, hnext⟩ := prog a ha _ (inv.suffix a ha)
    rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, _, hw⟩
    · simp [hn] at atPC
    swap
    · simp [hw] at atPC
    rw [hr] at atPC
    cases atPC
    rw [hseg] at hcode
    subst hcode
    obtain rfl : c.mem = mem := Option.some.inj success
    rw [hnext]
    refine ⟨Function.update rem a (rem a), ?_, ?_⟩
    · refine inv.update inv.pending rfl (.inl ⟨a, rfl⟩) rfl (inv.suffix a ha) ?_
        (by simpa using inv.mem) ha
      cases h : rem a with
      | nil => exact .inl ⟨by simp [instrs, nextAction, Next.cursor], rfl⟩
      | cons x r => exact .inr (.inr ⟨x, r, rfl, by simp [instrs, nextAction, Next.cursor]⟩)
    · refine weight_update ha rfl ?_
      rw [hr]
      cases h : rem a <;> simp [instrs, nextAction, Next.cursor, readyBit]
  | @fire a h es k final values atPC owned events =>
    by_cases ha : a ∈ q.agents
    swap
    · simp [inv.outside a ha] at atPC
    rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, hx, hw⟩
    · simp [hn] at atPC
    · simp [hr] at atPC
    rw [hw] at atPC
    cases atPC
    cases events with
    | cons acc free ordered fire rest =>
      cases rest
      cases fire
      obtain ⟨acc0, hm, hs⟩ := inv.mem
      refine ⟨Function.update rem a r, ?_, ?_⟩
      · refine inv.update inv.pending rfl (.inr ⟨a, _, rfl, rfl⟩) rfl ?_
          (.inr (.inl rfl)) ⟨acc0 + x, ?_, ?_⟩ ha
        · have suf := inv.suffix a ha
          rw [hx] at suf
          exact .emit suf
        · show l.cells.put c.mem q.target (add x (c.mem.cell q.target)) = _
          rw [writes, hm, DistState.cell_putCell, putCell_putCell]
          simp [add, add_assoc]
        · have key := sum_update q.unique ha (fun b => (rem b).sum)
            (fun b => (Function.update rem a r b).sum) (by
              intro b hb
              simp [Function.update_of_ne hb])
          simp only [Function.update_self, hx, List.sum_cons] at key
          linarith
      · refine weight_update ha rfl ?_
        rw [hw, hx]
        simp [readyBit]
        omega
  | deliver outstanding => simp [inv.pending] at outstanding

private theorem Inv.run
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (writes : l.cells.put = DistState.putCell)
    {c f : Config P} {sched : Schedule} (run : Run l c sched f) {rem : Agent → List ℝ}
    (inv : Inv q s initial enc c rem) : ∃ rem', Inv q s initial enc f rem' := by
  induction run generalizing rem with
  | nil => exact ⟨rem, inv⟩
  | cons first _ ih =>
    obtain ⟨rem', inv', _⟩ := inv.step prog writes first
    exact ih inv'

/-- Every member with a cursor can step: an idle segment always runs, and an
update of the target is accessible, outside any transfer, and never fenced. -/
private theorem Inv.progress
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (access : ∀ a ∈ q.agents, AccessibleAt l.symm a q.target)
    {c : Config P} {rem : Agent → List ℝ} (inv : Inv q s initial enc c rem)
    {a : Agent} {cur : Cursor P} (at_ : c.pc a = some cur) :
    ∃ t, VeriTile.Dist.step l c (.agent a) t := by
  by_cases ha : a ∈ q.agents
  swap
  · simp [inv.outside a ha] at at_
  obtain ⟨hseg, -⟩ := prog a ha _ (inv.suffix a ha)
  rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, _, hw⟩
  · simp [hn] at at_
  · exact ⟨_, .segment (seg := idleSegment a) hr hseg.symm rfl (by simp [idleSegment]) rfl⟩
  · refine ⟨_, .fire (t := []) hw (by simp [withinSelf])
      (.cons ?_ (fun _ p _ _ => inv.free p) ?_ (.update a q.target _ (add x)) (.nil _))⟩
    · intro k p m mem
      simp [Event.accesses] at mem
      rw [mem.2.1]
      exact access a ha
    · simp [PendingFence, inv.pending]

private theorem Inv.finish
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (access : ∀ a ∈ q.agents, AccessibleAt l.symm a q.target)
    (writes : l.cells.put = DistState.putCell) :
    ∀ n (c : Config P) rem, q.weight c rem = n → Inv q s initial enc c rem →
      ∃ sched g, Run l c sched g ∧ Complete g := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c rem hw inv
    by_cases done : ∀ a, c.pc a = none
    · exact ⟨[], c, .nil _, done, by simp [inv.pending]⟩
    simp only [not_forall] at done
    obtain ⟨a, ha⟩ := done
    obtain ⟨cur, hcur⟩ := Option.ne_none_iff_exists'.mp ha
    obtain ⟨t, move⟩ := inv.progress prog access hcur
    obtain ⟨rem', inv', dec⟩ := inv.step prog writes move
    obtain ⟨sched, g, run, complete⟩ := ih _ (by omega) t rem' rfl inv'
    exact ⟨_, g, .cons move run, complete⟩

end

/-- UNSIGNED. S6.5. Every complete schedule leaves the canonical sequential
sum in the target and preserves all other memory, local contexts and geometry. -/
theorem atomicAccumulation_correct {P : Type} (q : AtomicAccumulation) (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (initial : ℝ) (typed : s.cell q.target = .real initial)
    (access : ∀ a ∈ q.agents, AccessibleAt l.symm a q.target)
    (writes : l.cells.put = DistState.putCell) (programs : Realizes l q.body) :
    Outcome l s (fun final => final = s.putCell q.target (.real (q.total initial))) := by
  obtain ⟨enc, hstart, hprog⟩ := programs
  have prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code :=
    fun a ha => hprog a _ (q.body_of_mem ha)
  have init : Inv q s initial enc (l.initial s) q.increments := by
    refine ⟨rfl, by simp [Launch.initial], ?_, fun _ _ => .start, ?_, ⟨0, ?_, by simp⟩⟩
    · intro a ha
      simp [Launch.initial, hstart, q.body_of_not_mem ha]
    · intro a ha
      exact .inr (.inl (by simp [Launch.initial, hstart, q.body_of_mem ha]))
    · rw [add_zero, ← typed, putCell_self]
      rfl
  have reach : ∀ sched f, Run l (l.initial s) sched f → ∃ rem, Inv q s initial enc f rem :=
    fun _ _ run => Inv.run prog writes run init
  have drf : DRF l s := by
    intro sched f run
    obtain ⟨rem, inv⟩ := reach sched f run
    rintro ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, ax, ay, _, apart, _⟩
    have atomic {o : Occurrence} (mem : o ∈ f.history) {k m} (acc : o.access p k m) :
        m = .atomic .sys .relaxed := by
      rcases inv.history o mem with ⟨b, rfl⟩ | ⟨b, e, rfl, he⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at acc
      · simp [Occurrence.access, he, Event.accesses] at acc
        exact acc.2.2
    rw [atomic (List.mem_of_getElem? hx) ax, atomic (List.mem_of_getElem? hy) ay] at apart
    exact apart ⟨trivial, trivial⟩
  refine ⟨⟨⟨sound, drf, ?_⟩, ?_⟩, ?_⟩
  · intro sched f run fault
    obtain ⟨rem, inv⟩ := reach sched f run
    rcases fault with ⟨a, cur, hcur, stuck, _⟩ | ⟨o, ho, _⟩
    · exact stuck (inv.progress prog access hcur)
    · simp [inv.pending] at ho
  · intro sched f run done
    obtain ⟨rem, inv⟩ := reach sched f run
    have empty : ∀ a ∈ q.agents, rem a = [] := by
      intro a ha
      rcases inv.cursor a ha with ⟨_, h⟩ | hr | ⟨_, _, _, hw⟩
      · exact h
      · simp [done.1 a] at hr
      · simp [done.1 a] at hw
    have zero : (q.agents.map fun a => (rem a).sum).sum = 0 := by
      apply List.sum_eq_zero
      intro y hy
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hy
      simp [empty a ha]
    obtain ⟨acc, hm, hs⟩ := inv.mem
    have : acc = (q.agents.map fun a => (q.increments a).sum).sum := by linarith
    show f.mem = _
    rw [hm, total_eq, this]
  · obtain ⟨sched, g, run, complete⟩ := Inv.finish prog access writes _ _ _ rfl init
    exact ⟨sched, g, run, complete, drf _ _ run⟩

/-- Two CTAs on one rank independently add 2 and 3 to a single global cell. -/
noncomputable def twoCTAs : AtomicAccumulation where
  agents := [.cta ⟨0, [0]⟩, .cta ⟨0, [1]⟩]
  unique := by decide
  target := ⟨.global 0, "sum", 0⟩
  increments := fun a => if a = .cta ⟨0, [0]⟩ then [2] else [3]

/-- Check the operation at the program boundary independently of the unsigned
theorem: its selected opcode, scope, order and the updater's actual result. -/
example :
    (match twoCTAs.body (.cta ⟨0, [0]⟩) with
     | some [.emit (.access .update p (.atomic .sys .relaxed)) (.update f)] =>
       p = twoCTAs.target ∧ f (.real 7) = .real 9
     | _ => False) := by
  change twoCTAs.target = twoCTAs.target ∧ add 2 (.real 7) = .real 9
  exact ⟨rfl, by norm_num [add]⟩

theorem twoCTAs_total : twoCTAs.total 0 = 5 := by
  norm_num [total, twoCTAs, List.flatMap, List.foldl]

theorem twoCTAs_access (symm : VeriTile.Triton.RegionName → Bool) :
    ∀ a ∈ twoCTAs.agents, AccessibleAt symm a twoCTAs.target := by
  intro a ha
  simp [twoCTAs] at ha
  rcases ha with rfl | rfl <;> simp [twoCTAs, AccessibleAt, Accessible, Agent.rankOf]

/-- All obligations of the two-CTA client, including its actual initial
real cell, program correspondences, cell writer and shared address, hold. -/
example :
    let s := exampleState.putCell twoCTAs.target (.real 0)
    let l := launch (exampleEnv writes) twoCTAs.body
    Outcome l s (fun final => final = s.putCell twoCTAs.target (.real 5)) := by
  dsimp only
  rw [← twoCTAs_total]
  exact twoCTAs.atomicAccumulation_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [AtomicAccumulation.body] at active
    split at active
    · rename_i hm; simp [twoCTAs] at hm; rcases hm with rfl | rfl <;> cases hc <;> rfl
    · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [AtomicAccumulation.body] at active
    split at active
    · cases active
      simp [BarrierFreeCode, List.all_map, touchesBarrier]
    · cases active))) 0 (DistState.cell_putCell ..)
    (twoCTAs_access _) rfl (launch_realizes ..)

/-- The lost-update interleaving reads the same initial cell twice, then writes
those two separately computed results in order. Its final cell differs from the
serial sum. These writes cannot be generated by the atomic body above. -/
example (s : DistState) (h : s.cell twoCTAs.target = .real 0) :
    let p := twoCTAs.target
    let firstRead := s.cell p
    let secondRead := s.cell p
    let afterFirst := s.putCell p (add 2 firstRead)
    (afterFirst.putCell p (add 3 secondRead)).cell p ≠ .real (twoCTAs.total 0) := by
  dsimp only
  rw [DistState.cell_putCell, h, twoCTAs_total]
  intro bad
  have impossible := congrArg MemCell.realPayload bad
  norm_num [add] at impossible

end AtomicAccumulation

/- S6.6/#65: the multimem store collective, its obligations and its proof are in
`VeriTile/Staging/Dist/Protocol/Multimem.lean`. -/

end VeriTile.Dist.Protocol
