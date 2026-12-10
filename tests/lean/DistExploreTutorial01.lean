/- C-I2.1 (#140). All final states of tutorial 01 on a small instance, by exhaustive
exploration of the S4 `step` (`VeriTile/Dist/Explore/Exhaustive.lean`).

Instance: the one-channel hand transcription of `tests/lean/dist/Tutorial01.lean` (one
producer CTA on rank 0, one consumer CTA on rank 1, one queue slot), with the consumer
storing what it loads into `output[q]` (T01:136) so that the final state shows what was
received. Original (T01): `gpu`-scoped waits. Fixed (Appendix A): `sys`-scoped waits and an
extra `__fence("acq_rel", "sys")` before each notify; `consume_token` has no event. Both D6
readings of `dl.wait` (`eq`, `ge`) are run. One input is explored without the reduction, so
`explore_complete` applies; two inputs (the slot reused) only with it, where
`explore_reduce_complete` applies (`reduced_finals`).

Under `step` (interleaving, one value per cell) scope does not change outcomes: both
variants have the one final state `out_q = in_q`. The original's defect is a race
(`not_detRaceFree` in `tests/lean/dist/Tutorial01.lean`), not a final state.
Negative controls: without the consumer's wait the explorer finds a stale-read final
state; with a wait threshold nobody writes it finds no complete schedule and reports
deadlocked prefixes; without a symmetric heap the producer's first group is a fault. -/
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Sample
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.DistExploreTutorial01
open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)

def prodCta : Cta := ⟨0, [0]⟩
def consCta : Cta := ⟨1, [16]⟩
def producer : Agent := .cta prodCta
def consumer : Agent := .cta consCta
def signal : Addr := ⟨.global 1, "signal", 0⟩
def queue : Addr := ⟨.global 1, "queue", 0⟩
def out (q : Nat) : Addr := ⟨.global 1, "output", q⟩
def input (q : Nat) : Nat := 10 + q

structure Variant where
  /-- Number of inputs, all through the one queue slot. -/
  inputs : Nat := 1
  scope : Scope
  sysFence : Bool
  cmp : Cmp
  /-- Negative control: drop the consumer's signal wait. -/
  consumerWaits : Bool := true
  /-- Negative control: the consumer's wait threshold for round `q`. -/
  consumerTarget : Nat → Nat := fun q => 2 * q + 1
  /-- Negative control: `false` makes the peer's queue and signal inaccessible. -/
  symmetric : Bool := true

/-- One source event; the argument is the last value the agent loaded. -/
abbrev Step := Option MemCell → Emission

def waitSignal (v : Variant) (a : Agent) (n : Nat) : Step :=
  fun _ => ⟨a, .wait (.word signal) v.cmp n (.atomic v.scope .acquire), .noValue⟩
def notify (a : Agent) (n : Nat) : Step :=
  fun _ => ⟨a, .bump ⟨.word signal, .set, n, .atomic .sys .release⟩, .noValue⟩
def arrive (a : Agent) (c : Cta) : Step :=
  fun _ => ⟨a, .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩, .noValue⟩
def awaitPhase (a : Agent) (c : Cta) (n : Nat) : Step :=
  fun _ => ⟨a, .wait (.phase c 0) .ge n (.atomic .cta .acquire), .noValue⟩
def fences (v : Variant) (a : Agent) : List Step :=
  (fun _ => ⟨a, .fence (.shmem .release), .noValue⟩) ::
    if v.sysFence then [fun _ => ⟨a, .fence (.atomic .sys .acqRel), .noValue⟩] else []
def storeQueue (q : Nat) : Step :=
  fun _ => ⟨producer, .access .store queue .plain, .store (.of .nat (input q))⟩
def loadQueue : Step := fun _ => ⟨consumer, .access .load queue .plain, .noValue⟩
def storeOut (q : Nat) : Step :=
  fun v => ⟨consumer, .access .store (out q) .plain, .store (v.getD (.of .nat 0))⟩

def produce (v : Variant) (q : Nat) : List Step :=
  [waitSignal v producer (2 * q), storeQueue q, arrive producer prodCta,
    awaitPhase producer prodCta (q + 1)] ++ fences v producer ++ [notify producer (2 * q + 1)]

def consume (v : Variant) (q : Nat) : List Step :=
  (if v.consumerWaits then [waitSignal v consumer (v.consumerTarget q)] else []) ++
    [loadQueue, storeOut q, arrive consumer consCta, awaitPhase consumer consCta (q + 1)] ++
    fences v consumer ++ [notify consumer (2 * q + 2)]

def script (v : Variant) (a : Agent) : List Step :=
  if a = producer then (List.range v.inputs).flatMap (produce v)
  else if a = consumer then (List.range v.inputs).flatMap (consume v) else []

/-- Program state: the index of the next event and the last loaded value. -/
abbrev PC := Nat × Option MemCell

def program (v : Variant) (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ := match (script v a)[pc.1]? with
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

def launch (v : Variant) : Launch PC where
  program := program v
  start a := if a = producer ∨ a = consumer then some (0, none) else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .phase prodCta 0 then some [producer]
    else if c = .phase consCta 0 then some [consumer] else none
  cells := writes

def explorable (v : Variant) : Explorable (launch v) where
  agents := [producer, consumer]
  starts a h := by
    by_cases e : a = producer ∨ a = consumer
    · rcases e with rfl | rfl <;> simp
    · simp [launch, e] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch, program]

/-- Signal zero (`signal.fill_(0)`), queue zero, outputs at a sentinel 99. -/
def initial (n : Nat) : DistState :=
  let cells : List (Addr × Nat) := [(signal, 0), (queue, 0)] ++ (List.range n).map fun q => (out q, 99)
  cells.foldl (fun s c => s.putCell c.1 (.of .nat c.2)) (DistState.single default)

def obs (n : Nat) : List (String × Addr) :=
  [("signal", signal), ("queue", queue)] ++ (List.range n).map fun q => (s!"out{q}", out q)

/-- Each input takes at most 16 groups and 16 segments per agent. `reduce` follows only the
first invisible move when there is one (sound; complete by `explore_reduce_complete`, see
`reduced_finals` below; also compared below with the unreduced run). -/
def report (v : Variant) (reduce := false) : Report :=
  explore (explorable v) (initial v.inputs) (obs v.inputs) (32 * v.inputs + 2) reduce

def original (cmp : Cmp) : Variant := { scope := .gpu, sysFence := false, cmp }
def fixed (cmp : Cmp) : Variant := { scope := .sys, sysFence := true, cmp }
def variants (inputs : Nat) : List Variant :=
  [original .eq, original .ge, fixed .eq, fixed .ge].map ({ · with inputs })

/-- The one final state with one input and with two inputs through the one slot. -/
def expected (inputs : Nat) : List Observation :=
  if inputs = 1 then [[("signal", some 2), ("queue", some 10), ("out0", some 10)]]
  else [[("signal", some 4), ("queue", some 11), ("out0", some 10), ("out1", some 11)]]

/-- No followed schedule hit the step budget (with the reduction only the chosen schedules
are followed). -/
def exhaustive (r : Report) : Bool := !r.truncated

#eval (report (original .eq)).toJson.compress
#eval (report { fixed .eq with inputs := 2 } true).toJson.compress

-- Acceptance 1, unreduced (`explore_complete` applies): all final states of T01, original
-- and fixed, under both D6 readings, one input.
#guard (variants 1).all fun v =>
  let r := report v
  exhaustive r && r.finals == expected 1 && r.deadlocks.isEmpty && r.schedules > 1

-- The reduction keeps the final states and deadlock verdicts here.
#guard (variants 1).all fun v =>
  let r := report v true
  exhaustive r && r.finals == expected 1 && r.deadlocks.isEmpty && r.schedules < (report v).schedules

-- Two inputs reuse the slot (reduced; unreduced, fixed `eq` has 57,854 complete schedules
-- and the original variants 33,318).
#guard (variants 2).all fun v =>
  let r := report v true
  exhaustive r && r.finals == expected 2 && r.deadlocks.isEmpty

-- A reduced report says so; an unreduced one does not.
#guard (report (fixed .eq) true).reduced && !(report (fixed .eq)).reduced
-- The JSON export carries the flag.
#guard (report (fixed .eq) true).toJson.getObjValD "reduced" == Lean.Json.bool true &&
  (report (fixed .eq)).toJson.getObjValD "reduced" == Lean.Json.bool false

-- Negative control (reduced; unreduced the two roles interleave freely): without the
-- consumer's wait it can read the queue before the producer's store.
#guard
  let r := report { fixed .eq with consumerWaits := false } true
  exhaustive r && r.finals.length > 1 && r.finals.contains (expected 1).head! &&
    r.finals.any fun o => o.contains ("out0", some 0)

-- Acceptance 2: a deliberately deadlocking program reports no completed schedule, with and
-- without the reduction.
#guard [false, true].all fun reduce =>
  let r := report { fixed .eq with consumerTarget := fun _ => 99 } reduce
  exhaustive r && r.finals.isEmpty && r.schedules == 0 && !r.deadlocks.isEmpty

-- Negative control: without a symmetric heap the producer may not touch the peer's
-- signal, so its first group has no move (a fault, reported with the deadlocks).
#guard
  let r := report { fixed .eq with symmetric := false }
  exhaustive r && r.finals.isEmpty && !r.deadlocks.isEmpty

-- C-I2.2 (#141): seeded sampling (`VeriTile/Dist/Explore/Sample.lean`).
def sampled (v : Variant) (seed count : Nat) : List (List String) :=
  (samples (explorable v) (initial v.inputs) (32 * v.inputs + 2) seed count).map (·.1.map choiceLabel)
def sampledOutcomes (v : Variant) (seed count : Nat) : List Observation :=
  sampledFinals (explorable v) (initial v.inputs) (obs v.inputs) (32 * v.inputs + 2) seed count

-- The same seed draws the same schedules; another seed, and the next draw of one seed,
-- draw others.
#guard sampled (fixed .eq) 7 20 == sampled (fixed .eq) 7 20 &&
  sampled (fixed .eq) 7 20 != sampled (fixed .eq) 8 20 &&
  (sampled (fixed .eq) 7 20).eraseDups.length > 1
-- One input: the sampled final states are the exhaustive ones (a subset by
-- `sampledFinals_sub`, here all of them).
#guard (variants 1).all fun v => sampledOutcomes v 1 20 == (report v).finals
-- Two inputs through the one slot, unreduced, where the exhaustive search has tens of
-- thousands of complete schedules: the complete sampled schedules end in the one final state.
#guard (variants 2).all fun v => sampledOutcomes v 3 20 == expected 2

#axiomsClean VeriTile.Dist.Explore.Explorable.moves_sound
#axiomsClean VeriTile.Dist.Explore.Explorable.moves_complete
#axiomsClean VeriTile.Dist.Explore.leaves_sound
#axiomsClean VeriTile.Dist.Explore.leaves_complete
#axiomsClean VeriTile.Dist.Explore.explore_sound
#axiomsClean VeriTile.Dist.Explore.explore_complete

/-! ## The reduction keeps every final state (#1337)

`explore_reduce_complete` applies to tutorial 01: its segments are idle (`FootprintSound`),
its `next` reads no state (`NextLocal`), it writes cells with `putCell` and no group
initiates a transfer. -/

theorem initiatesNothing (v : Variant) : ∀ a pc σ h t k,
    ((launch v).program a).next pc σ = .emitGroup h t k → ∀ x ∈ h :: t, initiates x.event = false := by
  have hp : ∀ q, ∀ e ∈ produce v q, ∀ o, initiates (e o).event = false := by
    intro q
    cases hs : v.sysFence <;>
      simp [produce, fences, hs, waitSignal, storeQueue, arrive, awaitPhase, notify, initiates]
  have hc : ∀ q, ∀ e ∈ consume v q, ∀ o, initiates (e o).event = false := by
    intro q
    cases hs : v.sysFence <;> cases hw : v.consumerWaits <;>
      simp [consume, fences, hs, hw, waitSignal, loadQueue, storeOut, arrive, awaitPhase, notify,
        initiates]
  have steps : ∀ a, ∀ e ∈ script v a, ∀ o, initiates (e o).event = false := by
    intro a e he
    unfold script at he
    split_ifs at he
    · obtain ⟨q, -, hq⟩ := List.mem_flatMap.mp he; exact hp q e hq
    · obtain ⟨q, -, hq⟩ := List.mem_flatMap.mp he; exact hc q e hq
    · simp at he
  intro a pc σ h t k e
  simp only [launch, program] at e
  split at e
  next e' he =>
    cases e
    simp only [List.mem_singleton, forall_eq]
    exact steps a e' (List.mem_of_getElem? he) pc.2
  next => cases e

theorem reduceSound (v : Variant) : ReduceSound (launch v) where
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
  noInitiation := initiatesNothing v

/-- Every complete run of tutorial 01 ends in a final state of the reduced report, when that
report is `exhaustive` (checked for each variant by the `#guard`s above). -/
theorem reduced_finals (v : Variant) (h : exhaustive (report v true) = true) {cs : Schedule}
    {f : Config PC} (run : Run (launch v) ((launch v).initial (initial v.inputs)) cs f)
    (fin : Complete f) : observe (obs v.inputs) f ∈ (report v true).finals := by
  exact explore_reduce_complete (reduceSound v) (explorable v) (by simpa [exhaustive] using h) run fin

/-- Witness, checked by the kernel: with no input both roles finish at once; the reduced
search of the instance is exhaustive, and the complete run (producer, then consumer) meets
the theorem's premises. -/
def idleVariant : Variant := { fixed .eq with inputs := 0 }

theorem idle_exhaustive : (explore (explorable idleVariant) (initial 0) [] 2 true).truncated = false := by
  decide

theorem idle_run : ∃ f, Run (launch idleVariant) ((launch idleVariant).initial (initial 0))
    [.agent producer, .agent consumer] f ∧ Complete f ∧
    observe [] f ∈ (explore (explorable idleVariant) (initial 0) [] 2 true).finals := by
  have mv : ∀ (s : Config PC) a, s.pc a = some (.ready (0, none)) →
      step (launch idleVariant) s (.agent a) { s with
        history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a none } := by
    intro s a at_
    have := step.segment (l := launch idleVariant) (s := s) (a := a) (mem := s.mem) at_ rfl rfl
      (fun p hp => by simp [launch, program] at hp) rfl
    simpa [launch, program, script, idleVariant, Next.cursor] using this
  have run : Run (launch idleVariant) ((launch idleVariant).initial (initial 0))
      [.agent producer, .agent consumer] _ :=
    .cons (mv _ producer (by simp [Launch.initial, launch]))
      (.cons (mv _ consumer (by simp [Function.update, launch, Launch.initial, producer, consumer,
        prodCta, consCta])) (.nil _))
  refine ⟨_, run, ?_, explore_reduce_complete (reduceSound idleVariant) (explorable idleVariant)
    idle_exhaustive run ?_⟩ <;>
  exact ⟨fun a => by
    by_cases h1 : a = consumer
    · subst h1; simp
    · by_cases h2 : a = producer
      · subst h2; simp [Function.update_of_ne h1]
      · simp [Launch.initial, launch, h1, h2],
    fun o ho => by simp [Launch.initial] at ho⟩

#axiomsClean VeriTile.Dist.Explore.explore_reduce_complete
#axiomsClean reduced_finals
#axiomsClean idle_run
#print_trust_assumptions VeriTile.Dist.Explore.explore_reduce_complete

end VeriTile.Tests.DistExploreTutorial01
