/- C-I2.1 follow-up (#1338). Put/signal litmus programs under the exhaustive explorer
(`VeriTile/Dist/Explore/Exhaustive.lean`), which now lists the delivery of pending
transfers (`step.deliver`).

One producer CTA on rank 0 puts `src` (rank 0) into `data` (rank 1); one consumer CTA on
rank 1 loads `data` and stores what it read into `out`. Each source event is its own group.

- Put with signal (`putmem_signal`): with the consumer's signal wait the one final state is
  `out = 42`; without the wait it may also load `data` before the put (`out = 0`).
- A put with no completion (W5) is never delivered: the waiting consumer deadlocks.
- A non-blocking put reads its source on delivery: overwriting the source after the
  initiation is visible only for `nbi`.
- A shmem fence holds back a later shmem signal to the same rank until the put is
  delivered (`PendingFence`), and orders the delivery of two blocking puts to one rank
  (`FencedBefore`); an atomic fence in the same place does neither. With the atomic fence the
  consumer can see the signal before the delivery, and only `InFlight` keeps its load of
  `data` from reading the old 0.
- The reduction keeps every final state of these programs, deliveries included
  (`explore_reduce_complete`, #1337): `reduced_finals`, with a kernel-checked run that delivers
  a put before an invisible move the reduced search fires first (`deliveredFirst_run`). -/
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.Explore.Sample
import VeriTile.Dist.Explore.Trace
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.DistExplorePutSignal
open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)

def prodCta : Cta := ⟨0, [0]⟩
def consCta : Cta := ⟨1, [16]⟩
def producer : Agent := .cta prodCta
/-- A thread of the producer's CTA; started only when its script is not empty. -/
def thread : Agent := .thread prodCta 0 0
def consumer : Agent := .cta consCta
def src : Addr := ⟨.global 0, "src", 0⟩
def src2 : Addr := ⟨.global 0, "src", 1⟩
def data : Addr := ⟨.global 1, "data", 0⟩
def data2 : Addr := ⟨.global 1, "data", 1⟩
def sig : Addr := ⟨.global 1, "signal", 0⟩
def out : Addr := ⟨.global 1, "output", 0⟩
def flag1 : Addr := ⟨.global 0, "flag", 0⟩
def flag2 : Addr := ⟨.global 0, "flag", 1⟩

/-- One source event; the argument is the last value the agent loaded. -/
abbrev Step := Option MemCell → Emission

def setSignal : Bump := ⟨.word sig, .set, 1, .shmem .release⟩
def quiet : Bump := ⟨.delivered producer, .add, 1, .shmem .release⟩
def put (s d : Addr) (nbi : Bool) (b : Option Bump) : Step :=
  fun _ => ⟨producer, .initiate ⟨[s], [d], nbi, b⟩, .noValue⟩
def waitSignal : Step := fun _ => ⟨consumer, .wait (.word sig) .ge 1 (.atomic .sys .acquire), .noValue⟩
def loadData : Step := fun _ => ⟨consumer, .access .load data .plain, .noValue⟩
def storeOut : Step :=
  fun v => ⟨consumer, .access .store out .plain, .store (v.getD (.of .nat 0))⟩
def fence (shmem : Bool) : Step :=
  fun _ => ⟨producer, .fence (if shmem then .shmem .release else .atomic .sys .release), .noValue⟩

/-- Program state: the index of the next event and the last loaded value. -/
abbrev PC := Nat × Option MemCell

def program (script : Agent → List Step) (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ := match (script a)[pc.1]? with
    | some e => .emitGroup (e pc.2) [] fun vs => (pc.1 + 1, match vs with | [some x] => some x | _ => pc.2)
    | none => .finish

def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

def launch (script : Agent → List Step) : Launch PC where
  program := program script
  start a := if a = producer ∨ a = consumer ∨ (a = thread ∧ !(script thread).isEmpty) then
    some (0, none) else none
  symm _ := true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := writes

def explorable (script : Agent → List Step) : Explorable (launch script) where
  agents := [producer, consumer, thread]
  starts a h := by
    by_cases e : a = producer ∨ a = consumer ∨ (a = thread ∧ !(script thread).isEmpty)
    · rcases e with rfl | rfl | ⟨rfl, -⟩ <;> simp
    · simp only [launch, e, if_false] at h; simp at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch, program]

def initial : DistState :=
  let cells : List (Addr × Nat) :=
    [(src, 42), (src2, 43), (data, 0), (data2, 0), (sig, 0), (out, 99), (flag1, 0), (flag2, 0)]
  cells.foldl (fun s c => s.putCell c.1 (.of .nat c.2)) (DistState.single default)

def obs : List (String × Addr) := [("signal", sig), ("data", data), ("out", out)]

def fuel : Nat := 40

def report (script : Agent → List Step) (reduce := false) : Report :=
  explore (explorable script) initial obs fuel reduce

/-- The schedules of the complete leaves. -/
def completed (script : Agent → List Step) : List Schedule :=
  (leaves (explorable script) false fuel ((launch script).initial initial)).filterMap fun r =>
    if r.2.2 == .complete then some r.1 else none

structure Variant where
  waits : Bool := true
  nbi : Bool := false
  bound : Bool := true
  /-- The producer stores 7 to `src` after initiating the put. -/
  overwrite : Bool := false

def putSignal (v : Variant) (a : Agent) : List Step :=
  if a = producer then
    put src data v.nbi (if v.bound then some setSignal else none) ::
      if v.overwrite then [fun _ => ⟨producer, .access .store src .plain, .store (.of .nat 7)⟩] else []
  else if a = consumer then (if v.waits then [waitSignal] else []) ++ [loadData, storeOut]
  else []

def final (signal d o : Nat) : Observation := [("signal", some signal), ("data", some d), ("out", some o)]

-- Put with signal: the one final state, all schedules explored (`explore_complete` applies).
#eval (report (putSignal {})).toJson.compress
#guard
  let r := report (putSignal {})
  !r.truncated && r.finals == [final 1 42 42] && r.deadlocks.isEmpty && r.schedules > 1

-- Negative control: without the wait the consumer may load before or after the put. (A load
-- during the flight would also read 0; the in-flight block is tested with the fences below.)
#guard
  let r := report (putSignal { waits := false })
  !r.truncated && r.finals.length == 2 && r.finals.contains (final 1 42 42) &&
    r.finals.contains (final 1 42 0) && r.deadlocks.isEmpty

-- W5: a put without completion is never delivered; the waiting consumer deadlocks.
#guard
  let r := report (putSignal { bound := false })
  !r.truncated && r.finals.isEmpty && !r.deadlocks.isEmpty

-- A blocking put snapshots its source; a non-blocking one reads it on delivery.
#guard
  let r := report (putSignal { overwrite := true })
  !r.truncated && r.finals == [final 1 42 42]
#guard
  let r := report (putSignal { overwrite := true, nbi := true })
  !r.truncated && r.finals.length == 2 && r.finals.contains (final 1 42 42) &&
    r.finals.contains (final 1 7 7)

/-- Put, fence, then a shmem signal to the same rank. -/
def fencedSignal (shmem : Bool) (a : Agent) : List Step :=
  if a = producer then
    [put src data false (some quiet), fence shmem, fun _ => ⟨producer, .bump setSignal, .noValue⟩]
  else if a = consumer then [waitSignal, loadData, storeOut]
  else []

/-- Producer moves before the first delivery. Its signal group is its sixth move. -/
def producerMovesBeforeDelivery (cs : Schedule) : Nat :=
  ((cs.takeWhile fun c => match c with | .delivery _ => false | _ => true).filter fun c =>
    match c with | .agent a => a == producer | _ => false).length

-- `PendingFence`: after a shmem fence the signal waits for the put's delivery.
#guard
  let cs := completed (fencedSignal true)
  !cs.isEmpty && cs.all (producerMovesBeforeDelivery · ≤ 5) &&
    (report (fencedSignal true)).finals == [final 1 42 42]
-- An atomic fence does not hold the signal back.
#guard (completed (fencedSignal false)).any (producerMovesBeforeDelivery · > 5)
-- `InFlight`: a consumer that sees the signal before the delivery still cannot load `data`
-- until the delivery, so it never reads the old 0.
#guard
  let r := report (fencedSignal false)
  !r.truncated && r.finals == [final 1 42 42] && r.deadlocks.isEmpty

/-- Two blocking puts to one rank with a fence between them. -/
def fencedPuts (shmem : Bool) (a : Agent) : List Step :=
  if a = producer then [put src data false (some quiet), fence shmem, put src2 data2 false (some quiet)]
  else []

def tickets (cs : Schedule) : List Nat :=
  cs.filterMap fun c => match c with | .delivery n => some n | _ => none

def ascending : List Nat → Bool
  | [a, b] => a < b
  | _ => false

-- `FencedBefore`: after a shmem fence the puts are delivered in order.
#guard
  let cs := completed (fencedPuts true)
  !cs.isEmpty && cs.all (ascending ∘ tickets)
-- An atomic fence does not order them.
#guard
  let cs := completed (fencedPuts false)
  cs.any (ascending ∘ tickets) && cs.any fun c => !ascending (tickets c)

/-- Review of #1406: puts `x` (signal := 1) then `y` (signal := 2) by the CTA; a thread of
the CTA fences (shmem), and a flag handshake makes the fence come after `x` starts and `y`
start after the thread's store of `flag2`. The fence then falls between `x` and `y` only in
some schedules, so both delivery orders, and `signal ∈ {1, 2}`, are reachable. -/
def handshake (a : Agent) : List Step :=
  let setTo (n : Nat) : Bump := ⟨.word sig, .set, n, .shmem .release⟩
  let store (b : Agent) (p : Addr) : Step := fun _ => ⟨b, .access .store p .plain, .store (.of .nat 1)⟩
  let waitOn (b : Agent) (p : Addr) : Step :=
    fun _ => ⟨b, .wait (.word p) .ge 1 (.atomic .sys .acquire), .noValue⟩
  if a = producer then
    [put src data false (some (setTo 1)), store producer flag1, waitOn producer flag2,
      put src2 data2 false (some (setTo 2))]
  else if a = thread then
    [waitOn thread flag1, store thread flag2, fun _ => ⟨thread, .fence (.shmem .release), .noValue⟩]
  else []

-- The reduction keeps both final states: a fence group is not invisible while a transfer is
-- pending (without that, the reduced search fires the fence at once and reports only 2).
#guard
  let u := report handshake
  let r := report handshake true
  !u.truncated && !r.truncated && r.reduced && u.finals.length == 2 &&
    u.finals.contains (final 1 42 99) && u.finals.contains (final 2 42 99) &&
    r.finals.length == 2 && u.finals.all r.finals.contains

-- C-I2.2 (#141): seeded sampling and the trace printer.
def sampledOutcomes (script : Agent → List Step) (seed count : Nat) : List Observation :=
  sampledFinals (explorable script) initial obs fuel seed count

-- Without the wait both final states are sampled, and they are the exhaustive ones
-- (a subset by `sampledFinals_sub`).
#guard
  let s := sampledOutcomes (putSignal { waits := false }) 5 30
  s.length == 2 && s.all (report (putSignal { waits := false })).finals.contains
-- The same seed reproduces the outcomes in the same order.
#guard sampledOutcomes (putSignal { waits := false }) 5 30 == sampledOutcomes (putSignal { waits := false }) 5 30

def witness : Schedule := ((report (putSignal {})).witnesses.head?).getD []
def printed : String := interleaving (explorable (putSignal {})) initial witness

#eval IO.println printed
-- One line per move: the initiation, its delivery, then the wait it releases.
#guard
  let ls := printed.splitOn "\n"
  !witness.isEmpty && ls.length == witness.length &&
    ls[1]? == some "2. r0.cta[0] group: initiate [src[0]@rank0] -> [data[0]@rank1], then signal[0]@rank1 = 1 (shmem release)" &&
    ls[4]? == some "5. r0.cta[0] delivery1: [src[0]@rank0] -> [data[0]@rank1], then signal[0]@rank1 = 1 (shmem release)" &&
    ls[5]? == some "6. r1.cta[16] group: wait signal[0]@rank1 >= 1 (atomic sys acquire)"
-- A choice that is not a move ends the trace.
#guard (interleaving (explorable (putSignal {})) initial [.delivery 99]).endsWith "(not a move here; trace ends)"

/-! ## The reduction keeps every final state, deliveries included (#1337)

Every segment of these programs is idle and every `next` reads only the cursor, so
`explore_reduce_complete` applies to all of them, puts and fences included. -/

theorem reduceSound (script : Agent → List Step) : ReduceSound (launch script) where
  canonical _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  localNext _ _ _ _ _ _ := rfl

/-- Every complete run of a program ends in a final state of its reduced report when that
report is not truncated (checked above for `handshake`, whose fence and two puts interleave). -/
theorem reduced_finals (script : Agent → List Step) (h : (report script true).truncated = false)
    {cs : Schedule} {f : Config PC} (run : Run (launch script) ((launch script).initial initial) cs f)
    (fin : Complete f) : observe obs f ∈ (report script true).finals :=
  explore_reduce_complete (reduceSound script) (explorable script) h run fin

/-- One blocking put with a signal; the consumer has no event, only an idle segment. -/
def lonePut (a : Agent) : List Step :=
  if a = producer then [put src data false (some setSignal)] else []

/-- Producer segment, producer group (the initiation), the delivery, then the consumer's idle
segment and the producer's last segment. -/
def deliveredFirst : Schedule → Bool
  | [.agent a, .agent b, .delivery 1, .agent c, .agent d] =>
    a == producer && b == producer && c == consumer && d == producer
  | _ => false

-- The reduced search fires the consumer's invisible segment before the put is delivered, so
-- it never follows `deliveredFirst`; the unreduced search does.
#guard (completed lonePut).any deliveredFirst
#guard (leaves (explorable lonePut) true fuel ((launch lonePut).initial initial)).all
  fun r => !deliveredFirst r.1

theorem lonePut_untruncated : (explore (explorable lonePut) initial obs 5 true).truncated = false := by
  decide

theorem deliveredFirst_leaf : ∃ r ∈ leaves (explorable lonePut) false 5 ((launch lonePut).initial initial),
    deliveredFirst r.1 = true ∧ r.2.2 = .complete := by
  decide

/-- Witness, checked by the kernel: a complete run that delivers the put before the
consumer's invisible segment, and its final state is in the reduced report. -/
theorem deliveredFirst_run : ∃ cs f, deliveredFirst cs = true ∧
    Run (launch lonePut) ((launch lonePut).initial initial) cs f ∧ Complete f ∧
    observe obs f ∈ (explore (explorable lonePut) initial obs 5 true).finals := by
  obtain ⟨⟨cs, f, st⟩, mem, first, done⟩ := deliveredFirst_leaf
  simp only at first done
  subst done
  obtain ⟨run, fin, -⟩ := leaves_sound (explorable lonePut) ((explorable lonePut).within_initial initial) mem
  exact ⟨cs, f, first, run, fin rfl,
    explore_reduce_complete (reduceSound lonePut) (explorable lonePut) lonePut_untruncated run (fin rfl)⟩

#axiomsClean VeriTile.Dist.Explore.explore_reduce_complete
#axiomsClean reduced_finals
#axiomsClean deliveredFirst_run
#print_trust_assumptions VeriTile.Dist.Explore.explore_reduce_complete

#axiomsClean VeriTile.Dist.Explore.deliverC_sound
#axiomsClean VeriTile.Dist.Explore.deliverC_complete
#axiomsClean VeriTile.Dist.Explore.pendingFenceB_iff
#axiomsClean VeriTile.Dist.Explore.fencedBeforeB_iff
#axiomsClean VeriTile.Dist.Explore.inFlightB_iff
#axiomsClean VeriTile.Dist.Explore.Explorable.moves_sound
#axiomsClean VeriTile.Dist.Explore.Explorable.moves_complete
#axiomsClean VeriTile.Dist.Explore.explore_sound
#axiomsClean VeriTile.Dist.Explore.explore_complete
#print_trust_assumptions VeriTile.Dist.Explore.Explorable.moves_complete
#print_trust_assumptions VeriTile.Dist.Explore.explore_complete
#axiomsClean VeriTile.Dist.Explore.walk_mem_leaves
#axiomsClean VeriTile.Dist.Explore.sampledFinals_sub
#print_trust_assumptions VeriTile.Dist.Explore.sampledFinals_sub

end VeriTile.Tests.DistExplorePutSignal
