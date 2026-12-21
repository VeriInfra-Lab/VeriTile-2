/- S6.2/#61. Bounded ring queue specification, parity-race witnesses, and
proof of `ringQueue_correct` for every realization of the body. Moved out of
`VeriTile/Staging/` for #243 with every namespace and declaration name unchanged. -/
import VeriTile.Dist.Protocol.Core
import VeriTile.Meta.StatementAudit

namespace VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open Examples

/-- S6.2/#61 covers rings with two physical memory words per slot. TileLang
mbarrier / T.ws rings have a separate proof obligation. The head/tail index
queues K25, K26 and K28 belong to the DeepEP route (#179).
Slots, synchronization words and permanent outputs are separately allocated. -/
inductive RingCell (stages items width : Nat) where
  | slot (j : Fin stages) (cell : Fin width)
  | full (j : Fin stages)
  | empty (j : Fin stages)
  | output (i : Fin items) (cell : Fin width)
  deriving DecidableEq

/-- An item occupies slot `i % stages` during epoch `i / stages`. The two
candidate guards are operands of the generated code, so an incorrect source
lowering can be submitted to the same obligations. -/
structure RingQueue where
  stages : Nat
  stages_pos : 0 < stages
  items : Nat
  width : Nat
  producer : Agent
  consumer : Agent
  different : producer ≠ consumer
  scope : Scope
  covers : scope.covers producer consumer
  address : RingCell stages items width → Addr
  disjoint : Function.Injective address
  value : Fin items → Fin width → MemCell
  phase : Nat → Nat
  waitEmpty : Fin items → Bool

namespace RingQueue

def slot (q : RingQueue) (i : Fin q.items) : Fin q.stages :=
  ⟨i.val % q.stages, Nat.mod_lt _ q.stages_pos⟩

def epoch (q : RingQueue) (i : Fin q.items) : Nat := i.val / q.stages

/-- Each reused slot waits for the previous consumer. A first-use wait is
permitted: an empty word initially carries the opposite of the first full bit. -/
def WaitsOnReuse (q : RingQueue) : Prop :=
  ∀ i : Fin q.items, q.stages ≤ i.val → q.waitEmpty i = true

def UsesEpochBit (q : RingQueue) : Prop :=
  ∀ i : Fin q.items, q.phase (q.epoch i) = q.epoch i % 2

def produce (q : RingQueue) (i : Fin q.items) : List Instr :=
  let j := q.slot i
  let bit := q.phase (q.epoch i)
  (if q.waitEmpty i then
    [wait (.word (q.address (.empty j))) .eq ((bit + 1) % 2) (.atomic q.scope .acquire)]
   else []) ++
    (List.finRange q.width).map (fun k => store (q.address (.slot j k)) (q.value i k)) ++
    [signal (.word (q.address (.full j))) .set bit (.atomic q.scope .release)]

def consume (q : RingQueue) (i : Fin q.items) : List Instr :=
  let j := q.slot i
  let bit := q.phase (q.epoch i)
  [wait (.word (q.address (.full j))) .eq bit (.atomic q.scope .acquire)] ++
    (List.finRange q.width).map (fun k => .copy (q.address (.slot j k)) (q.address (.output i k))) ++
    [signal (.word (q.address (.empty j))) .set bit (.atomic q.scope .release)]

/-- Synchronization addresses visible to a direct projection. Payload reads
and writes may be hidden without changing the aliasing of the signal words. -/
def wordAddress : Instr → Option Addr
  | .emit (.wait (.word p) ..) _ | .emit (.bump ⟨.word p, _, _, _⟩) _ => some p
  | _ => none

/-- Consumer at T01:124–146 of the pinned 01-distributed-notify-wait.py.
The wait and notify name the same local signal pointer plus queue_offset.
This records the synchronization slice; the payload copy and fence are silent
for this observation. The wait may use gpu or sys; the intra-node SET is a
system-scope release under the registered A2 reading of `dl.notify`
(PrimitiveSources.md §7). Only addresses are used in the negative theorem. -/
def tutorialConsumerWords (word : Addr) (generation : Nat) (scope : Scope) : List Instr :=
  [wait (.word word) .eq (2 * generation + 1) (.atomic scope .acquire),
   signal (.word word) .set (2 * generation + 2) (.atomic .sys .release)]

theorem consumer_word_addresses (q : RingQueue) (i : Fin q.items) :
    (q.consume i).filterMap wordAddress =
      [q.address (.full (q.slot i)), q.address (.empty (q.slot i))] := by
  simp [consume, wait, signal, wordAddress, List.filterMap_map]

/-- No single-valued renaming of tutorial 01's physical word can match the
two-word consumer, even if all non-word operations and both numeric payloads
are erased. This also applies to the sys-scope variant. The theorem
concerns only direct renaming; it makes no claim about other simulations. -/
theorem tutorial01_no_direct_word_projection (q : RingQueue) (i : Fin q.items)
    (word : Addr) (generation : Nat) (scope : Scope) (rename : Addr → Addr) :
    ((tutorialConsumerWords word generation scope).filterMap wordAddress).map rename ≠
      (q.consume i).filterMap wordAddress := by
  rw [consumer_word_addresses]
  intro h
  change [rename word, rename word] = [_, _] at h
  obtain ⟨h₁, h₂⟩ := List.cons.inj h
  have eq := h₁.symm.trans (List.cons.inj h₂).1
  cases q.disjoint eq

def body (q : RingQueue) (a : Agent) : Option (List Instr) :=
  if a = q.producer then some ((List.finRange q.items).flatMap q.produce)
  else if a = q.consumer then some ((List.finRange q.items).flatMap q.consume)
  else none

/-- Each item is fully produced then copied out and retired. The reference
uses the mathematical epoch bit and the input value independently of either
program, its candidate guards, or any interleaving. All flag writes are visible. -/
def sequential (q : RingQueue) (w : CellWrites) (s : DistState) : DistState :=
  (List.finRange q.items).foldl (fun mem i =>
    let j := q.slot i
    let cells := List.finRange q.width
    let bit := MemCell.of .nat (q.epoch i % 2)
    let m₁ := cells.foldl (fun m k => w.put m (q.address (.slot j k)) (q.value i k)) mem
    let m₂ := w.put m₁ (q.address (.full j)) bit
    let m₃ := cells.foldl (fun m k => w.put m (q.address (.output i k)) (q.value i k)) m₂
    w.put m₃ (q.address (.empty j)) bit) s

/-- Both parties can access the slot and both words. Only the consumer
touches an output, which may be private to it. -/
def AccessibleIn (q : RingQueue) (symm : VeriTile.Triton.RegionName → Bool) : Prop :=
  ∀ c, AccessibleAt symm q.consumer (q.address c) ∧
    match c with
    | .output _ _ => True
    | _ => AccessibleAt symm q.producer (q.address c)

/-- Before epoch zero the full bit is unready and the empty bit is ready. -/
def Initialized (q : RingQueue) (s : DistState) : Prop :=
  ∀ j, s.cell (q.address (.full j)) = .of .nat 1 ∧
    s.cell (q.address (.empty j)) = .of .nat 1

/-- Three slots and ten items reach the fourth use of slot zero.
Physical regions differ by role and each offset identifies its index. -/
def tiledThreeStage (width : Nat) : RingQueue where
  stages := 3
  stages_pos := by decide
  items := 10
  width := width
  producer := .thread ⟨0, [0]⟩ 0 0
  consumer := .thread ⟨0, [0]⟩ 0 1
  different := by decide
  scope := .cta
  covers := by decide
  address
    | .slot j k => ⟨.shared ⟨0, [0]⟩, ⟨"slot"⟩, k.val * 3 + j.val⟩
    | .full j => ⟨.shared ⟨0, [0]⟩, ⟨"full"⟩, j.val⟩
    | .empty j => ⟨.shared ⟨0, [0]⟩, ⟨"empty"⟩, j.val⟩
    | .output i k => ⟨.global 0, ⟨"out"⟩, k.val * 10 + i.val⟩
  disjoint := by
    intro x y h
    cases x <;> cases y <;> simp_all [Fin.ext_iff] <;> omega
  value i k := .of .nat (i.val + 10 + 100*k.val)
  phase e := e % 2
  waitEmpty i := decide (3 ≤ i.val)

abbrev threeStage := tiledThreeStage 1

example :
    let q := tiledThreeStage 2
    let final := q.sequential writes exampleState
    (final.cell (q.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 ∧
    (final.cell (q.address (.output ⟨9, by decide⟩ ⟨1, by decide⟩))).readAs .nat = some 119 ∧
    (q.produce ⟨3, by decide⟩).length = 4 ∧ (q.consume ⟨3, by decide⟩).length = 4 := ⟨rfl, rfl, rfl, rfl⟩

theorem threeStage_reuse : threeStage.WaitsOnReuse := by
  intro i hi
  simpa [threeStage, tiledThreeStage] using hi

theorem threeStage_bits : threeStage.UsesEpochBit := fun _ => rfl

theorem threeStage_accessible (symm : VeriTile.Triton.RegionName → Bool) :
    threeStage.AccessibleIn symm := by
  intro c
  cases c <;> simp [threeStage, tiledThreeStage, AccessibleAt, Accessible, Agent.within, Agent.cta?, Agent.rankOf]

/-- Initialize only the two flag regions to one. Payload and output cells
start at zero. The client exercises three reuses of slot zero. -/
def threeStageInitial : DistState :=
  { exampleState with cell := fun p =>
      if p.region = ⟨"full"⟩ ∨ p.region = ⟨"empty"⟩ then .of .nat 1 else .of .nat 0 }

example :
    (threeStage.body threeStage.producer).map List.length = some 27 ∧
    (threeStage.body threeStage.consumer).map List.length = some 30 := by decide

example :
    let final := threeStage.sequential writes threeStageInitial
    (final.cell (threeStage.address (.output ⟨0, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 10 ∧
    (final.cell (threeStage.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 ∧
    (final.cell (threeStage.address (.slot ⟨0, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 := by
  exact ⟨rfl, rfl, rfl⟩

/-- Change only the producer's wait policy. Item three returns to slot zero,
where the missing acquire permits overwrite before consumption of item zero. -/
def missingEmpty : RingQueue := { threeStage with waitEmpty := fun _ => false }

theorem missingEmpty_rejected : ¬ missingEmpty.WaitsOnReuse := by
  intro h
  exact Bool.noConfusion (h ⟨3, by decide⟩ (by decide))

/-- With three stages the proposed modulus yields 2 at item six, whereas
the binary full/empty words require epoch two to wrap to zero. -/
def stageModulus : RingQueue := { threeStage with phase := fun e => e % threeStage.stages }

theorem stageModulus_rejected : ¬ stageModulus.UsesEpochBit := by
  intro h
  have bad := h (⟨6, by decide⟩ : Fin 10)
  norm_num [stageModulus, threeStage, tiledThreeStage, epoch] at bad

example : (threeStage.produce ⟨3, by decide⟩).length = 3 ∧
    (missingEmpty.produce ⟨3, by decide⟩).length = 2 := by decide

private def observedFullBit : List Instr → Option Nat
  | .emit (.wait (.word _) .eq n (.atomic .cta .acquire)) .noValue :: _ => some n
  | _ => none

example : observedFullBit (threeStage.consume ⟨6, by decide⟩) = some 0 ∧
    observedFullBit (stageModulus.consume ⟨6, by decide⟩) = some 2 := by decide

/- The two actors can be poised at adjacent, unordered accesses. Replay the
concrete prefix with S4.1 steps using the shared finite source replay. -/
namespace ParityRace
open Examples
private abbrev ringLaunch (q : RingQueue) := launch (exampleEnv writes) q.body

private abbrev start (q : RingQueue) :=
  SourceReplay.start (exampleEnv writes) q.body threeStageInitial
private abbrev replay (q : RingQueue) :=
  SourceReplay.replay (exampleEnv writes) q.body

private abbrev producer := threeStage.producer
private abbrev consumer := threeStage.consumer
private abbrev slot0 := threeStage.address (.slot ⟨0, by decide⟩ ⟨0, by decide⟩)
private abbrev overwrite (v : Nat) : Occurrence :=
  .issued producer ⟨producer, .access .store slot0 .plain, .store (.of .nat v)⟩
private abbrev readSlot : Occurrence :=
  .issued consumer ⟨consumer, .access .load slot0 .plain, .noValue⟩

/-- Finish items 0–5 in order. Produce 6–8. Before the consumer retires 6,
the bad wait for item 9 already sees the empty bit from item 3. Position both
actors at their memory events, then fire the overwrite and load consecutively.
A singleton emission takes two choices (enter, fire); a copy takes four. -/
private def choices : List Agent :=
  let p := fun n => List.replicate n producer
  let c := fun n => List.replicate n consumer
  (List.replicate 3 (p 4 ++ c 8)).flatten ++
    (List.replicate 3 (p 6 ++ c 8)).flatten ++ p 18 ++ p 2 ++ c 2 ++
    [producer, consumer, producer, consumer]

private theorem directIncreasing {Q : Type} {l : Launch Q} {h : History} {i j}
    (e : DirectHB l h slot0 i j) : i < j := by
  obtain ⟨_, _, _, _, lt, _⟩ := e
  exact lt

private theorem hbIncreasing {Q : Type} {l : Launch Q} {h : History} {i j} (e : HB l h slot0 i j) :
    i < j := by
  induction e with
  | single e => exact directIncreasing e
  | tail _ e ih => exact lt_trans ih (directIncreasing e)

/-- A producer store to slot zero followed at once by a consumer load of it races. -/
private theorem adjacentRace {Q : Type} {l : Launch Q} (h : History) (i v : Nat)
    (left : h[i]? = some (overwrite v)) (right : h[i+1]? = some readSlot) :
    DataRace l h := by
  refine ⟨i,i+1,overwrite v,readSlot,slot0,.store,.load,.plain,.plain,by omega,
    left,right,by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses],Or.inl rfl,by simp [Mode.AtomicFor],?_⟩
  intro chain
  cases chain with
  | tail earlier last => have := hbIncreasing earlier; have := directIncreasing last; omega
  | single e =>
    obtain ⟨_,_,hx,hy,_,po | barrier | delivery | sync | count | m6 | quiet⟩ := e
    all_goals rw [left] at hx; rw [right] at hy; cases hx; cases hy
    · obtain ⟨a,ha,hb⟩ := po
      simp [Occurrence.program?] at ha hb
      have := ha.trans hb.symm
      contradiction
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,obs,_⟩ := barrier
      simp [right, Occurrence.event?] at obs
    · obtain ⟨_,_,_,bad⟩ := delivery; cases bad
    · obtain ⟨a,b,_,_,ha,hb,_,_,pair⟩ := sync
      simp [Occurrence.event?] at ha hb
      subst a; subst b
      simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, AccessKind.writes,
        AccessKind.reads] at pair
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,obs,_⟩ := count
      simp [right, Occurrence.event?] at obs
    · obtain ⟨_, edge⟩ := m6.round
      obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
      simp [right, Occurrence.event?] at dst
    · obtain ⟨_, _, _, del⟩ := quiet.delivered
      simp [left, overwrite] at del

set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
/-- A reachable data race in the ten-item program, independent of the
unsigned protocol theorem. Item 9 writes 19 before item 6 can collect 16. -/
theorem stageModulus_races :
    let l := launch (exampleEnv writes) stageModulus.body
    ∃ sched final, Run l (l.initial threeStageInitial) sched final ∧ DataRace l final.history := by
  dsimp only
  let result := replay stageModulus (start stageModulus) choices
  have ok : result.isSome := by decide +revert
  let witness := result.get ok
  refine ⟨_, witness.1.cfg, witness.2, adjacentRace _ 102 19 ?_ ?_⟩ <;> rfl

/-- Without the empty wait, item three overwrites slot zero while the consumer
loads item zero from it. -/
private def missingChoices : List Agent :=
  List.replicate 12 producer ++ List.replicate 2 consumer ++ [producer, consumer, producer, consumer]

set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
/-- The premature overwrite of `missingEmpty` is a reachable data race. -/
theorem missingEmpty_races :
    let l := launch (exampleEnv writes) missingEmpty.body
    ∃ sched final, Run l (l.initial threeStageInitial) sched final ∧ DataRace l final.history := by
  dsimp only
  let result := replay missingEmpty (start missingEmpty) missingChoices
  have ok : result.isSome := by decide +revert
  let witness := result.get ok
  refine ⟨_, witness.1.cfg, witness.2, adjacentRace _ 16 13 ?_ ?_⟩ <;> rfl

/-- With every flag word at zero, the full bit of item zero reads as ready before the
producer has written the slot. -/
private def uninitChoices : List Agent :=
  List.replicate 2 consumer ++ [producer, consumer, producer, consumer]

set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
/-- Without `Initialized`, the consumer's first load races with the producer's first store. -/
theorem uninitialized_races :
    let l := launch (exampleEnv writes) threeStage.body
    ¬ threeStage.Initialized exampleState ∧
    ∃ sched final, Run l (l.initial exampleState) sched final ∧ DataRace l final.history := by
  dsimp only
  refine ⟨fun h => by
    have := congrArg (fun c => c.readAs .nat) (h ⟨0, by decide⟩).1
    simp [exampleState] at this, ?_⟩
  let result := SourceReplay.replay (exampleEnv writes) threeStage.body
    (SourceReplay.start (exampleEnv writes) threeStage.body exampleState) uninitChoices
  have ok : result.isSome := by decide +revert
  let witness := result.get ok
  refine ⟨_, witness.1.cfg, witness.2, adjacentRace _ 4 10 ?_ ?_⟩ <;> rfl

/- Advance the consumer through its resulting store. Item 6 actually
receives item 9's payload (19), whereas its sequential value is 16. -/
set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
example :
    ((replay stageModulus (start stageModulus) (choices ++ [consumer, consumer])).bind fun result =>
      (result.1.cfg.mem.cell (stageModulus.address (.output ⟨6, by decide⟩ ⟨0, by decide⟩))).readAs .nat) =
      some 19 ∧ (stageModulus.value ⟨6, by decide⟩ ⟨0, by decide⟩).readAs .nat = some 16 := ⟨rfl, rfl⟩

theorem inactivePC {l : Launch P} {s t : Config P} (r : Run l s sched t)
    (a : Agent) (off : s.pc a = none) : t.pc a = none := by
  induction r with
  | nil => exact off
  | cons step _ ih =>
    apply ih
    cases step with
    | @segment b pc seg mem atPC _ _ _ _ =>
      have ne : a ≠ b := by rintro rfl; rw [off] at atPC; contradiction
      simpa [Function.update_of_ne ne] using off
    | @fire b h t k final values atPC _ _ =>
      have ne : a ≠ b := by rintro rfl; rw [off] at atPC; contradiction
      simpa [Function.update_of_ne ne] using off
    | deliver => exact off

private def orderedChoices : List Agent :=
  let p := fun n => List.replicate n threeStage.producer
  let c := fun n => List.replicate n threeStage.consumer
  (List.replicate 3 (p 4 ++ c 8)).flatten ++
    (List.replicate 7 (p 6 ++ c 8)).flatten ++ [threeStage.producer, threeStage.consumer]

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
/-- Replay ten items on three slots, spanning four epochs and both
participants' return steps. The entire final memory equals the independent
sequential fold, including every full/empty word and all untouched cells. -/
theorem threeStage_complete_replay :
    let l := launch (exampleEnv writes) threeStage.body
    ∃ sched final, Run l (l.initial threeStageInitial) sched final ∧
      Complete final ∧ final.mem = threeStage.sequential writes threeStageInitial := by
  dsimp only
  let result := replay threeStage (start threeStage) orderedChoices
  have ok : result.isSome := by decide +revert
  let w := result.get ok
  refine ⟨_, w.1.cfg, w.2, ⟨?_, ?_⟩, ?_⟩
  · intro a
    by_cases hp : a = threeStage.producer
    · subst a; rfl
    by_cases hc : a = threeStage.consumer
    · subst a; rfl
    apply inactivePC w.2
    change (threeStage.body a).map Cursor.ready = none
    simp [body, hp, hc]
  · intro o member
    rw [w.1.pending] at member
    cases member
  · -- Check the last reuse of slot zero before comparing the entire memory.
    let empty0 := threeStage.address (.empty ⟨0, by decide⟩)
    guard_expr (decide ((w.1.cfg.mem.cell empty0).readAs .nat =
      ((threeStage.sequential writes threeStageInitial).cell empty0).readAs .nat)) =~ true
    rfl

end ParityRace



/-! ## A realization behaves as its client launch

`Realizes l body` fixes the segment and the next action of each participant at
every encoded source cursor. A run of `l` is then a run of `launch l body` whose
cursors are renamed by the encoding, and conversely; the two runs have the same
memory, history and pending transfers. The ring-queue theorem therefore
needs their safety, completion and memory facts for the client launch only. -/
namespace Transfer

variable {P : Type} {l : Launch P} {body : Agent → Option (List Instr)}
  {encode : Agent → List Instr → P}

/-- `Realizes` with its encoding named. -/
def By (l : Launch P) (body : Agent → Option (List Instr)) (encode : Agent → List Instr → P) : Prop :=
  (∀ a, l.start a = (body a).map (encode a)) ∧
    ∀ a entry, body a = some entry → ∀ code, Suffix entry code →
      (l.program a).segment (encode a code) = idleSegment a ∧
      ∀ s, (l.program a).next (encode a code) s = nextAction a (encode a) code

/-- Rename a source cursor by an encoding of program states. -/
def liftCursor (e : List Instr → P) : Cursor (List Instr) → Cursor P
  | .ready c => .ready (e c)
  | .waiting h t k => .waiting h t (fun vs => e (k vs))

theorem cursor_encode (a : Agent) (e : List Instr → P) (code : List Instr) :
    (nextAction a e code).cursor = (nextAction a id code).cursor.map (liftCursor e) := by
  rcases code with _ | ⟨_ | ⟨src, dst⟩, rest⟩
  · rfl
  · rfl
  · refine congrArg (fun k => some (Cursor.waiting ⟨a, .access .load src .plain, .noValue⟩ [] k)) ?_
    funext vs
    rcases vs with _ | ⟨_ | _, _ | _⟩ <;> rfl

theorem cursor_not_ready (a : Agent) (code pc : List Instr) :
    (nextAction a id code).cursor ≠ some (.ready pc) := by
  rcases code with _ | ⟨_ | _, _⟩ <;> simp [nextAction, Next.cursor]

/-- Every cursor of a client configuration is at a source suffix of its
participant: ready before the suffix, or waiting on its first action. -/
def Valid (body : Agent → Option (List Instr)) (c : Config (List Instr)) : Prop :=
  ∀ a cur, c.pc a = some cur → ∃ entry code, body a = some entry ∧ Suffix entry code ∧
    (cur = .ready code ∨ (nextAction a id code).cursor = some cur)

/-- The same machine, each cursor renamed by its participant's encoding. -/
def Rel (encode : Agent → List Instr → P) (c : Config (List Instr)) (d : Config P) : Prop :=
  d.toMachine = c.toMachine ∧ ∀ a, d.pc a = (c.pc a).map (liftCursor (encode a))

theorem fire_to {s : Machine} {x : Emission} {m : DistState} {pend : List Outstanding}
    {v : Option MemCell} (f : Fire l s x m pend v) : Fire (launch l body) s x m pend v := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m v => exact .store a p m v
  | update a p m f => exact .update a p m f
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem fire_from {s : Machine} {x : Emission} {m : DistState} {pend : List Outstanding}
    {v : Option MemCell} (f : Fire (launch l body) s x m pend v) : Fire l s x m pend v := by
  cases f with
  | load a p m => exact .load a p m
  | store a p m v => exact .store a p m v
  | update a p m f => exact .update a p m f
  | fence a m => exact .fence a m
  | wait a c cmp n m old read enabled => exact .wait a c cmp n m old read enabled
  | bump a b old read => exact .bump a b old read
  | discardAdd a p n m old read => exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem group_to {a : Agent} {s f : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (g : FireGroup l a s xs f vs) : FireGroup (launch l body) a s xs f vs := by
  induction g with
  | nil s => exact .nil s
  | cons access available ordered fire _ ih => exact .cons access available ordered (fire_to fire) ih

theorem group_from {a : Agent} {s f : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (g : FireGroup (launch l body) a s xs f vs) : FireGroup l a s xs f vs := by
  induction g with
  | nil s => exact .nil s
  | cons access available ordered fire _ ih => exact .cons access available ordered (fire_from fire) ih

/-- After its first action fires, a source suffix continues at a source suffix;
a copy's store carries the value its load returned. -/
theorem suffix_cont {entry code : List Instr} {a : Agent} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → List Instr} {m f : Machine} {vs : List (Option MemCell)}
    {R : Type} {L : Launch R} (hs : Suffix entry code)
    (hc : (nextAction a id code).cursor = some (.waiting h t k)) (g : FireGroup L a m (h :: t) f vs) :
    Suffix entry (k vs) := by
  rcases code with _ | ⟨_ | ⟨src, dst⟩, rest⟩
  · cases hc
  · cases hc; exact .emit hs
  · cases hc
    cases g with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire
      exact .copy _ hs

theorem lift_some {c : Config (List Instr)} {d : Config P} (rel : Rel encode c d) {a : Agent}
    {cur : Cursor P} (h : d.pc a = some cur) :
    ∃ cur0, c.pc a = some cur0 ∧ liftCursor (encode a) cur0 = cur := by
  rw [rel.2 a] at h
  cases h0 : c.pc a with
  | none => rw [h0] at h; cases h
  | some cur0 => rw [h0] at h; exact ⟨cur0, rfl, Option.some.inj h⟩

theorem step_back (r : By l body encode) {c : Config (List Instr)} {d d' : Config P} {ch : Choice}
    (rel : Rel encode c d) (valid : Valid body c) (st : step l d ch d') :
    ∃ c', step (launch l body) c ch c' ∧ Rel encode c' d' ∧ Valid body c' := by
  obtain ⟨⟨mem, hist, pend⟩, pcc⟩ := c
  obtain ⟨⟨mem', hist', pend'⟩, pcd⟩ := d
  obtain ⟨hm, hpc⟩ := rel
  have hm' : (⟨mem', hist', pend'⟩ : Machine) = ⟨mem, hist, pend⟩ := hm
  cases hm'
  cases st with
  | @segment a pc seg mem2 atPC code owner access success =>
    obtain ⟨cur0, h0, hl⟩ := lift_some (c := ⟨⟨mem, hist, pend⟩, pcc⟩) (d := ⟨⟨mem, hist, pend⟩, pcd⟩) ⟨rfl, hpc⟩ atPC
    obtain ⟨entry, code0, hb, hs, hcur⟩ := valid a cur0 h0
    rcases hcur with rfl | bad
    · cases hl
      obtain ⟨hseg, hnext⟩ := r.2 a entry hb code0 hs
      have : seg = idleSegment a := code.trans hseg
      subst this
      refine ⟨_, step.segment (seg := idleSegment a) h0 rfl rfl access success, ⟨rfl, fun b => ?_⟩,
        fun b cur hb' => ?_⟩
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self]
          rw [hnext, cursor_encode]
          rfl
        · simp only [Function.update_of_ne e]; exact hpc b
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self] at hb'
          exact ⟨entry, code0, hb, hs, Or.inr hb'⟩
        · simp only [Function.update_of_ne e] at hb'; exact valid b cur hb'
    · cases cur0 with
      | ready _ => exact absurd bad (cursor_not_ready _ _ _)
      | waiting _ _ _ => cases hl
  | @fire a h t k final values atPC owned events =>
    obtain ⟨cur0, h0, hl⟩ := lift_some (c := ⟨⟨mem, hist, pend⟩, pcc⟩) (d := ⟨⟨mem, hist, pend⟩, pcd⟩) ⟨rfl, hpc⟩ atPC
    cases cur0 with
    | ready _ => cases hl
    | waiting h0' t0 k0 =>
      cases hl
      obtain ⟨entry, code0, hb, hs, hcur⟩ := valid a _ h0
      rcases hcur with bad | hcur
      · cases bad
      refine ⟨_, step.fire (k := k0) h0 owned (group_to events), ⟨rfl, fun b => ?_⟩,
        fun b cur hb' => ?_⟩
      · by_cases e : b = a
        · subst e; simp only [Function.update_self]; rfl
        · simp only [Function.update_of_ne e]; exact hpc b
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self] at hb'
          cases hb'
          exact ⟨entry, k0 values, hb, suffix_cont hs hcur events, Or.inl rfl⟩
        · simp only [Function.update_of_ne e] at hb'; exact valid b cur hb'
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact ⟨_, step.deliver outstanding bound counter ordered disjointSignal access free,
      ⟨rfl, hpc⟩, valid⟩

theorem step_fwd (r : By l body encode) {c c' : Config (List Instr)} {d : Config P} {ch : Choice}
    (rel : Rel encode c d) (valid : Valid body c) (st : step (launch l body) c ch c') :
    ∃ d', step l d ch d' ∧ Rel encode c' d' ∧ Valid body c' := by
  obtain ⟨⟨mem, hist, pend⟩, pcc⟩ := c
  obtain ⟨⟨mem', hist', pend'⟩, pcd⟩ := d
  obtain ⟨hm, hpc⟩ := rel
  have hm' : (⟨mem', hist', pend'⟩ : Machine) = ⟨mem, hist, pend⟩ := hm
  cases hm'
  cases st with
  | @segment a pc seg mem2 atPC code owner access success =>
    obtain ⟨entry, code0, hb, hs, hcur⟩ := valid a _ atPC
    rcases hcur with hc | bad
    · cases hc
      obtain ⟨hseg, hnext⟩ := r.2 a entry hb pc hs
      have : seg = idleSegment a := code
      subst this
      have atD : pcd a = some (.ready (encode a pc)) := by
        have e := hpc a; rw [atPC] at e; exact e
      refine ⟨_, step.segment (seg := idleSegment a) atD hseg.symm rfl access success,
        ⟨rfl, fun b => ?_⟩, fun b cur hb' => ?_⟩
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self]
          rw [hnext, cursor_encode]
          rfl
        · simp only [Function.update_of_ne e]; exact hpc b
      · by_cases e : b = a
        · subst e
          simp only [Function.update_self] at hb'
          exact ⟨entry, pc, hb, hs, Or.inr hb'⟩
        · simp only [Function.update_of_ne e] at hb'; exact valid b cur hb'
    · exact absurd bad (cursor_not_ready _ _ _)
  | @fire a h t k final values atPC owned events =>
    obtain ⟨entry, code0, hb, hs, hcur⟩ := valid a _ atPC
    rcases hcur with bad | hcur
    · cases bad
    have atD : pcd a = some (.waiting h t (fun vs => encode a (k vs))) := by
      have e := hpc a; rw [atPC] at e; exact e
    refine ⟨_, step.fire atD owned (group_from events), ⟨rfl, fun b => ?_⟩, fun b cur hb' => ?_⟩
    · by_cases e : b = a
      · subst e; simp only [Function.update_self]; rfl
      · simp only [Function.update_of_ne e]; exact hpc b
    · by_cases e : b = a
      · subst e
        simp only [Function.update_self] at hb'
        cases hb'
        exact ⟨entry, k values, hb, suffix_cont hs hcur events, Or.inl rfl⟩
      · simp only [Function.update_of_ne e] at hb'; exact valid b cur hb'
  | deliver outstanding bound counter ordered disjointSignal access free =>
    exact ⟨_, step.deliver outstanding bound counter ordered disjointSignal access free,
      ⟨rfl, hpc⟩, valid⟩

theorem initial (r : By l body encode) (s : DistState) :
    Rel encode ((launch l body).initial s) (l.initial s) ∧ Valid body ((launch l body).initial s) := by
  refine ⟨⟨rfl, fun a => ?_⟩, fun a cur h => ?_⟩
  · show (l.start a).map Cursor.ready = ((body a).map Cursor.ready).map (liftCursor (encode a))
    rw [r.1 a]
    cases body a <;> rfl
  · change (body a).map Cursor.ready = some cur at h
    cases hb : body a with
    | none => rw [hb] at h; cases h
    | some entry =>
      rw [hb] at h
      cases h
      exact ⟨entry, entry, rfl, .start, Or.inl rfl⟩

theorem run_back (r : By l body encode) {c : Config (List Instr)} {d d' : Config P} {sched : Schedule}
    (rel : Rel encode c d) (valid : Valid body c) (run : Run l d sched d') :
    ∃ c', Run (launch l body) c sched c' ∧ Rel encode c' d' ∧ Valid body c' := by
  induction run generalizing c with
  | nil => exact ⟨c, .nil _, rel, valid⟩
  | cons st _ ih =>
    obtain ⟨c1, st1, rel1, v1⟩ := step_back r rel valid st
    obtain ⟨c2, run2, rel2, v2⟩ := ih rel1 v1
    exact ⟨c2, .cons st1 run2, rel2, v2⟩

theorem run_fwd (r : By l body encode) {c c' : Config (List Instr)} {d : Config P} {sched : Schedule}
    (rel : Rel encode c d) (valid : Valid body c) (run : Run (launch l body) c sched c') :
    ∃ d', Run l d sched d' ∧ Rel encode c' d' := by
  induction run generalizing d with
  | nil => exact ⟨d, .nil _, rel⟩
  | cons st _ ih =>
    obtain ⟨d1, st1, rel1, v1⟩ := step_fwd r rel valid st
    obtain ⟨d2, run2, rel2⟩ := ih rel1 v1
    exact ⟨d2, .cons st1 run2, rel2⟩

theorem complete_iff {c : Config (List Instr)} {d : Config P} (rel : Rel encode c d) :
    Complete d ↔ Complete c := by
  have hp : d.pending = c.pending := congrArg Machine.pending rel.1
  unfold Complete
  rw [hp]
  refine and_congr_left' ⟨fun h a => ?_, fun h a => ?_⟩
  · have := h a; rw [rel.2 a] at this; cases hc : c.pc a <;> simp_all
  · rw [rel.2 a, h a]; rfl

theorem running_eq {c : Config (List Instr)} {d : Config P} (rel : Rel encode c d) :
    d.Running = c.Running := by
  funext ct t
  unfold Config.Running
  simp only [rel.2, ne_eq, Option.map_eq_none_iff]

theorem fault_back (r : By l body encode) {c : Config (List Instr)} {d : Config P}
    (rel : Rel encode c d) (valid : Valid body c) (fault : Fault l d) : Fault (launch l body) c := by
  rcases fault with ⟨a, cur, hcur, nostep, blk⟩ | ⟨o, ho, pf⟩
  · obtain ⟨cur0, h0, hl⟩ := lift_some rel hcur
    refine Or.inl ⟨a, cur0, h0, fun ⟨c', st⟩ => ?_, ?_⟩
    · obtain ⟨d', st', _⟩ := step_fwd r rel valid st
      exact nostep ⟨d', st'⟩
    · cases cur0 with
      | ready _ => trivial
      | waiting h t k =>
        subst hl
        rintro ⟨w, pre, x, post, mid, vs, eq, g, bm⟩
        rw [← rel.1] at g
        exact blk ⟨w, pre, x, post, mid, vs, eq, group_from g, bm⟩
  · have hp : d.pending = c.pending := congrArg Machine.pending rel.1
    refine Or.inr ⟨o, hp ▸ ho, ?_⟩
    rcases pf with h | ⟨k, p, m, mem, dead⟩ | h | h
    · exact Or.inl h
    · rw [running_eq rel] at dead; exact Or.inr (Or.inl ⟨k, p, m, mem, dead⟩)
    · rw [rel.1] at h; exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr h))

/-- The client launch has the same data races as any realization. -/
theorem race_iff {h : History} : DataRace l h ↔ DataRace (launch l body) h := Iff.rfl

/-- The protocol outcome of a realization follows from launch soundness and
the safety, completion and memory facts of the client launch. -/
theorem outcome (sound : SoundLaunch l) (code : Realizes l body) {s : DistState}
    {post : DistState → Prop} (drf : DRF (launch l body) s)
    (safe : ∀ sched f, Run (launch l body) ((launch l body).initial s) sched f →
      ¬ Fault (launch l body) f)
    (spec : ∀ sched f, Run (launch l body) ((launch l body).initial s) sched f → Complete f →
      post f.mem)
    (completes : Completes (launch l body) s) : Outcome l s post := by
  obtain ⟨encode, r⟩ := code
  obtain ⟨rel0, v0⟩ := initial (encode := encode) r s
  refine ⟨⟨⟨sound, fun sched f run race => ?_, fun sched f run fault => ?_⟩,
    fun sched f run done => ?_⟩, ?_⟩
  · obtain ⟨c, run', rel, _⟩ := run_back r rel0 v0 run
    have hh : f.history = c.history := congrArg Machine.history rel.1
    rw [hh] at race
    exact drf sched c run' (race_iff.mp race)
  · obtain ⟨c, run', rel, v⟩ := run_back r rel0 v0 run
    exact safe sched c run' (fault_back r rel v fault)
  · obtain ⟨c, run', rel, _⟩ := run_back r rel0 v0 run
    have hm : f.mem = c.mem := congrArg Machine.mem rel.1
    rw [hm]
    exact spec sched c run' ((complete_iff rel).mp done)
  · obtain ⟨sched, c, run, done, norace⟩ := completes
    obtain ⟨d, run', rel⟩ := run_fwd r rel0 v0 run
    have hh : d.history = c.history := congrArg Machine.history rel.1
    exact ⟨sched, d, run', (complete_iff rel).mpr done, by rw [hh]; exact fun h => norace (race_iff.mp h)⟩

end Transfer

/-! ## Proof of `ringQueue_correct`

The proof follows the client launch `launch env q.body` (`Realizes.outcome`
transfers it to every realization). Its invariant `At` names the position of
each participant, the last memory event of each slot, the two flag words, the
payload of each slot and the whole memory as a fold of the two participants'
writes so far. Per slot `j`, with `f` the uses of `j` the producer has
signalled full and `a` the uses the consumer has acknowledged, the kind of the
last event decides whether `a = f` or `f = a + 1`; a wait that fires reads the
bit of exactly that state, and every new event of the slot is ordered after the
last one by program order or by the release it waited for. -/
namespace Proof

/-! ### Happens-before links that survive an extension of the history -/
section Links
variable {Q : Type} {l : Launch Q} {h t : History} {p : Addr} {i j : Nat}

/-- Program order, or a release read by an acquire. -/
def Link (l : Launch Q) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
      (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c,m) ∧
        ReadsFrom h i j c ∧ SyncEdge l.reach p a b))

theorem Link.direct (e : Link l h p i j) : DirectHB l h p i j := by
  obtain ⟨x, y, hx, hy, lt, po | sync⟩ := e
  · exact ⟨x, y, hx, hy, lt, Or.inl po⟩
  · exact ⟨x, y, hx, hy, lt, Or.inr (Or.inr (Or.inr (Or.inl sync)))⟩

def Chain (l : Launch Q) (h : History) (p : Addr) : Nat → Nat → Prop :=
  Relation.TransGen (Link l h p)

theorem Chain.hb (e : Chain l h p i j) : HB l h p i j :=
  Relation.TransGen.mono (fun _ _ => Link.direct) e

theorem Link.append (e : Link l h p i j) : Link l (h ++ t) p i j := by
  obtain ⟨x, y, hx, hy, lt, d⟩ := e
  have hi : i < h.length := (List.getElem?_eq_some_iff.mp hx).1
  have hj : j < h.length := (List.getElem?_eq_some_iff.mp hy).1
  refine ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx,
    by rw [List.getElem?_append_left hj]; exact hy, lt, ?_⟩
  rcases d with po | ⟨a, b, c, m, ea, eb, rel, rf, se⟩
  · exact Or.inl po
  · refine Or.inr ⟨a, b, c, m, ea, eb, rel, ⟨rf.1, fun k x ik kj hk => rf.2.1 k x ik kj ?_, rf.2.2⟩, se⟩
    rwa [List.getElem?_append_left (by omega)] at hk

theorem Chain.append (e : Chain l h p i j) : Chain l (h ++ t) p i j :=
  Relation.TransGen.mono (fun _ _ => Link.append) e

theorem snoc_cases {x y : Occurrence} {k : Nat} (hk : (h ++ [x])[k]? = some y) :
    (k < h.length ∧ h[k]? = some y) ∨ (k = h.length ∧ y = x) := by
  by_cases lt : k < h.length
  · left; exact ⟨lt, by rwa [List.getElem?_append_left lt] at hk⟩
  · right
    have bound := (List.getElem?_eq_some_iff.mp hk).1
    simp at bound
    have : k = h.length := by omega
    subst this
    rw [List.getElem?_append_right (le_refl _)] at hk
    simp at hk
    exact ⟨rfl, hk.symm⟩

/-- A release at scope `s` read by an acquiring wait, with no access to the word between. -/
theorem sync_link {k m : Nat} {a b : Agent} {ea eb : Event} {da db : AccessValue} {w : Addr}
    {s : Scope} (hk : h[k]? = some (.issued a ⟨a, ea, da⟩)) (hm : h[m]? = some (.issued b ⟨b, eb, db⟩))
    (lt : k < m) (relOf : ea.releaseOf? = some (.word w, .atomic s .release))
    (acqOf : eb.acquireOf? = some (.word w, .atomic s .acquire)) (cov : s.covers a b)
    (quiet : ∀ k' x, k < k' → k' < m → h[k']? = some x → ∀ kd md, ¬ x.access w kd md) :
    Link l h p k m :=
  ⟨_, _, hk, hm, lt, Or.inr ⟨(a, ea), (b, eb), .word w, .atomic s .release, rfl, rfl, relOf,
    ⟨lt, fun k' x lo hi hx kd md acc _ => absurd acc (quiet k' x lo hi hx kd md), fun bad => bad⟩,
    ⟨.word w, .atomic s .release, .atomic s .acquire, relOf, acqOf, rfl, rfl, cov, cov⟩⟩⟩

theorem seg_no_access (a : Agent) (p : Addr) (k : AccessKind) (m : Mode) :
    ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

theorem covers_symm {s : Scope} {a b : Agent} (c : s.covers a b) : s.covers b a := by
  cases s with
  | cta => exact ⟨c.2 ▸ c.1, c.2.symm⟩
  | gpu => exact c.symm
  | sys => trivial

end Links

/-! ### The events of the two programs and what every history satisfies -/

/-- The events of the two programs, by name. -/
inductive Ev (q : RingQueue) where
  | waitE (j : Fin q.stages) (v : Nat)
  | put (j : Fin q.stages) (k : Fin q.width)
  | sigF (j : Fin q.stages) (b : Nat)
  | waitF (j : Fin q.stages) (b : Nat)
  | take (j : Fin q.stages) (k : Fin q.width)
  | out (i : Fin q.items) (k : Fin q.width)
  | sigE (j : Fin q.stages) (b : Nat)

variable {q : RingQueue}

def Ev.byProducer : Ev q → Bool
  | .waitE .. | .put .. | .sigF .. => true
  | _ => false

def Ev.cell : Ev q → RingCell q.stages q.items q.width
  | .put j k | .take j k => .slot j k
  | .sigF j _ | .waitF j _ => .full j
  | .waitE j _ | .sigE j _ => .empty j
  | .out i k => .output i k

def cellSlot : RingCell q.stages q.items q.width → Option (Fin q.stages)
  | .slot j _ | .full j | .empty j => some j
  | .output _ _ => none

def Ev.slot (e : Ev q) : Option (Fin q.stages) := cellSlot e.cell

def who (q : RingQueue) (e : Ev q) : Agent := if e.byProducer then q.producer else q.consumer

def evt (q : RingQueue) : Ev q → Event
  | .waitE j v => .wait (.word (q.address (.empty j))) .eq v (.atomic q.scope .acquire)
  | .put j k => .access .store (q.address (.slot j k)) .plain
  | .sigF j b => .bump ⟨.word (q.address (.full j)), .set, b, .atomic q.scope .release⟩
  | .waitF j b => .wait (.word (q.address (.full j))) .eq b (.atomic q.scope .acquire)
  | .take j k => .access .load (q.address (.slot j k)) .plain
  | .out i k => .access .store (q.address (.output i k)) .plain
  | .sigE j b => .bump ⟨.word (q.address (.empty j)), .set, b, .atomic q.scope .release⟩

def occ (q : RingQueue) (e : Ev q) (d : AccessValue) : Occurrence :=
  .issued (who q e) ⟨who q e, evt q e, d⟩

def Shape (q : RingQueue) (x : Occurrence) : Prop :=
  (∃ a, x = .segment a ∅ ∅) ∨ ∃ e d, x = occ q e d

/-- A new memory event of a slot may follow the last one: same program, or the wait for
the signal. The values play no part in the ordering. -/
def Linkable (eL e : Ev q) : Prop :=
  eL.byProducer = e.byProducer ∨ (∃ j b b', eL = .sigF j b ∧ e = .waitF j b') ∨
    (∃ j b v, eL = .sigE j b ∧ e = .waitE j v)

theorem slot_none {e : Ev q} (h : e.slot = none) : e.byProducer = false := by
  cases e <;> simp [Ev.slot, Ev.cell, cellSlot] at h
  rfl

theorem occ_access {e : Ev q} {d : AccessValue} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (occ q e d).access p k m) : p = q.address e.cell := by
  cases e <;> simp [occ, Occurrence.access, evt, Event.accesses, Bump.accesses] at h <;> exact h.2.1

theorem evt_cell {e e' : Ev q} (h : evt q e = evt q e') : e.cell = e'.cell := by
  cases e <;> cases e' <;> simp [evt, q.disjoint.eq_iff] at h <;> simp [Ev.cell, h]

theorem occ_slot {e e' : Ev q} {d d' : AccessValue} (h : occ q e d = occ q e' d') :
    e.slot = e'.slot := by
  have := congrArg Occurrence.event? h
  simp [occ, Occurrence.event?] at this
  exact congrArg cellSlot (evt_cell this.2)

theorem evt_not_initiate (e : Ev q) (t : Transfer) : evt q e ≠ .initiate t := by
  cases e <;> simp [evt]

/-- What every reachable history satisfies. `last j` is the last memory event of slot `j`. -/
structure HistInv {Q : Type} (q : RingQueue) (l : Launch Q) (last : Fin q.stages → Option (Ev q))
    (h : History) : Prop where
  shape : ∀ x ∈ h, Shape q x
  total : ∀ (j : Fin q.stages) (i i' : Nat) (e : Ev q) (d : AccessValue) (e' : Ev q)
    (d' : AccessValue), i < i' → h[i]? = some (occ q e d) → h[i']? = some (occ q e' d') →
    e.slot = some j → e'.slot = some j → ∀ p, Chain l h p i i'
  final : ∀ (j : Fin q.stages) (e : Ev q), last j = some e → e.slot = some j ∧
    ∃ (k : Nat) (d : AccessValue), h[k]? = some (occ q e d) ∧
      ∀ (k' : Nat) (e' : Ev q) (d' : AccessValue), k < k' → h[k']? = some (occ q e' d') →
        e'.slot ≠ some j
  fresh : ∀ j : Fin q.stages, last j = none → ∀ (e : Ev q) (d : AccessValue),
    occ q e d ∈ h → e.slot ≠ some j

section Histories
variable {Q : Type} {l : Launch Q} {last : Fin q.stages → Option (Ev q)} {h : History}

/-- A segment, or an event that touches no slot, changes nothing. -/
theorem HistInv.other (inv : HistInv q l last h) {x : Occurrence} (sh : Shape q x)
    (untagged : ∀ e d, x = occ q e d → e.slot = none) : HistInv q l last (h ++ [x]) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro y hy
    rcases List.mem_append.mp hy with old | new
    · exact inv.shape y old
    · rw [List.mem_singleton.mp new]; exact sh
  · intro j i i' e d e' d' lt hi hi' se se' p
    rcases snoc_cases hi' with ⟨lt', hi'⟩ | ⟨_, eq⟩
    · rcases snoc_cases hi with ⟨_, hi⟩ | ⟨rfl, _⟩
      · exact (inv.total j i i' e d e' d' lt hi hi' se se' p).append
      · omega
    · rw [untagged e' d' eq.symm] at se'; cases se'
  · intro j e he
    obtain ⟨hs, k, d, hk, later⟩ := inv.final j e he
    have klen := (List.getElem?_eq_some_iff.mp hk).1
    refine ⟨hs, k, d, by rw [List.getElem?_append_left klen]; exact hk, ?_⟩
    intro k' e' d' lt hk'
    rcases snoc_cases hk' with ⟨_, hk'⟩ | ⟨_, eq⟩
    · exact later k' e' d' lt hk'
    · rw [untagged e' d' eq.symm]; simp
  · intro j none_ e d mem
    rcases List.mem_append.mp mem with old | new
    · exact inv.fresh j none_ e d old
    · rw [untagged e d (List.mem_singleton.mp new).symm]; simp

/-- A memory event of slot `j` that may follow the last one is ordered after every earlier
event of that slot. -/
theorem HistInv.event (inv : HistInv q l last h) {j : Fin q.stages} {e : Ev q} (d : AccessValue)
    (slot : e.slot = some j) (link : ∀ eL, last j = some eL → Linkable eL e) :
    HistInv q l (Function.update last j (some e)) (h ++ [occ q e d]) := by
  have chain : ∀ i e₁ d₁, h[i]? = some (occ q e₁ d₁) → e₁.slot = some j →
      ∀ p, Chain l (h ++ [occ q e d]) p i h.length := by
    intro i e₁ d₁ hi s₁ p
    cases hl : last j with
    | none => exact absurd s₁ (inv.fresh j hl e₁ d₁ (List.mem_of_getElem? hi))
    | some eL =>
      obtain ⟨sL, k, dL, hk, later⟩ := inv.final j eL hl
      have klen := (List.getElem?_eq_some_iff.mp hk).1
      have ik : i ≤ k := by
        by_contra gt
        exact later i e₁ d₁ (by omega) hi s₁
      have hk' : (h ++ [occ q e d])[k]? = some (occ q eL dL) := by
        rw [List.getElem?_append_left klen]; exact hk
      have hlast : (h ++ [occ q e d])[h.length]? = some (occ q e d) := by simp
      have quiet : ∀ c : RingCell q.stages q.items q.width, cellSlot c = some j → ∀ k' x, k < k' →
          k' < h.length → (h ++ [occ q e d])[k']? = some x →
          ∀ kd md, ¬ x.access (q.address c) kd md := by
        intro c hc k' x lo hi' hx kd md acc
        rw [List.getElem?_append_left hi'] at hx
        rcases inv.shape x (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨e₂, d₂, rfl⟩
        · exact seg_no_access _ _ _ _ acc
        · have cell : c = e₂.cell := q.disjoint (occ_access acc)
          exact later k' e₂ d₂ lo hx (by rw [Ev.slot, ← cell]; exact hc)
      have step : Link l (h ++ [occ q e d]) p k h.length := by
        rcases link eL hl with po | ⟨j₀, b, b', rfl, rfl⟩ | ⟨j₀, b, v, rfl, rfl⟩
        · exact ⟨_, _, hk', hlast, klen, Or.inl ⟨who q e,
            by simp [occ, Occurrence.program?, who, po], by simp [occ, Occurrence.program?]⟩⟩
        · exact sync_link (w := q.address (.full j₀)) (s := q.scope) hk' hlast klen rfl rfl
            q.covers (quiet (.full j₀) sL)
        · exact sync_link (w := q.address (.empty j₀)) (s := q.scope) hk' hlast klen rfl rfl
            (covers_symm q.covers) (quiet (.empty j₀) sL)
      rcases Nat.lt_or_eq_of_le ik with lt | rfl
      · exact ((inv.total j i k e₁ d₁ eL dL lt hi hk s₁ sL p).append).tail step
      · exact .single step
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro y hy
    rcases List.mem_append.mp hy with old | new
    · exact inv.shape y old
    · rw [List.mem_singleton.mp new]; exact Or.inr ⟨e, d, rfl⟩
  · intro j' i i' e₁ d₁ e₂ d₂ lt hi hi' s₁ s₂ p
    rcases snoc_cases hi' with ⟨lt', hi'⟩ | ⟨rfl, eq⟩
    · rcases snoc_cases hi with ⟨_, hi⟩ | ⟨rfl, _⟩
      · exact (inv.total j' i i' e₁ d₁ e₂ d₂ lt hi hi' s₁ s₂ p).append
      · omega
    · have : j' = j := by
        have := occ_slot eq
        rw [s₂, slot] at this
        exact Option.some.inj this
      subst this
      rcases snoc_cases hi with ⟨_, hi⟩ | ⟨rfl, _⟩
      · exact chain i e₁ d₁ hi s₁ p
      · omega
  · intro j' e' he'
    by_cases hj : j' = j
    · subst hj
      rw [Function.update_self] at he'
      cases he'
      refine ⟨slot, h.length, d, by simp, ?_⟩
      intro k' e'' d' lt hk'
      have := (List.getElem?_eq_some_iff.mp hk').1
      simp at this
      omega
    · rw [Function.update_of_ne hj] at he'
      obtain ⟨hs, k, dL, hk, later⟩ := inv.final j' e' he'
      have klen := (List.getElem?_eq_some_iff.mp hk).1
      refine ⟨hs, k, dL, by rw [List.getElem?_append_left klen]; exact hk, ?_⟩
      intro k' e'' d' lt hk'
      rcases snoc_cases hk' with ⟨_, hk'⟩ | ⟨_, eq⟩
      · exact later k' e'' d' lt hk'
      · intro contra
        have := occ_slot eq
        rw [contra, slot] at this
        exact hj (Option.some.inj this)
  · intro j' none_ e' d' mem
    by_cases hj : j' = j
    · subst hj; rw [Function.update_self] at none_; cases none_
    · rw [Function.update_of_ne hj] at none_
      rcases List.mem_append.mp mem with old | new
      · exact inv.fresh j' none_ e' d' old
      · intro contra
        have := occ_slot (List.mem_singleton.mp new)
        rw [contra, slot] at this
        exact hj (Option.some.inj this)

/-- Two accesses to one cell are ordered. -/
theorem HistInv.ordered (inv : HistInv q l last h) {i i' : Nat} {x y : Occurrence} {p : Addr}
    {k k' : AccessKind} {m m' : Mode} (lt : i < i') (hx : h[i]? = some x) (hy : h[i']? = some y)
    (ax : x.access p k m) (ay : y.access p k' m') : HB l h p i i' := by
  rcases inv.shape x (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨e, d, rfl⟩
  · exact absurd ax (seg_no_access _ _ _ _)
  rcases inv.shape y (List.mem_of_getElem? hy) with ⟨a, rfl⟩ | ⟨e', d', rfl⟩
  · exact absurd ay (seg_no_access _ _ _ _)
  have cell : e.cell = e'.cell := q.disjoint ((occ_access ax).symm.trans (occ_access ay))
  cases hs : e.slot with
  | some j =>
    exact (inv.total j i i' e d e' d' lt hx hy hs (by rw [Ev.slot, ← cell]; exact hs) p).hb
  | none =>
    have b1 : e.byProducer = false := slot_none hs
    have b2 : e'.byProducer = false := slot_none (by rw [Ev.slot, ← cell]; exact hs)
    exact .single ⟨_, _, hx, hy, lt, Or.inl ⟨q.consumer,
      by simp [occ, Occurrence.program?, who, b1], by simp [occ, Occurrence.program?, who, b2]⟩⟩

/-- No occurrence of a shaped history initiates a transfer, so no cell is in flight. -/
theorem HistInv.free (inv : HistInv q l last h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, pos, _⟩
  have hz : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨y, hy, ey⟩ := List.mem_filterMap.mp hx
    rcases inv.shape y hy with ⟨a, rfl⟩ | ⟨e, d, rfl⟩
    · cases ey
    · simp only [occ, Occurrence.event?, Option.some.injEq] at ey
      subst ey
      simpa using evt_not_initiate e t
  simp [Transfer.pending, hz] at pos

end Histories

/-! ### Counting the uses of a slot -/

/-- How many of the items below `i` use slot `j`. -/
def uses (S j : Nat) : Nat → Nat
  | 0 => 0
  | i+1 => uses S j i + if i % S = j then 1 else 0

theorem uses_eq {S : Nat} (hS : 0 < S) {j : Nat} (hj : j < S) (i : Nat) :
    uses S j i = i / S + if j < i % S then 1 else 0 := by
  induction i with
  | zero => simp [uses, Nat.zero_mod]
  | succ i ih =>
    have hr : i % S < S := Nat.mod_lt _ hS
    have hi : S * (i / S) + i % S = i := Nat.div_add_mod i S
    by_cases wrap : i % S + 1 = S
    · have e1 : i + 1 = S * (i / S + 1) := by rw [Nat.mul_add, Nat.mul_one]; omega
      have d : (i + 1) / S = i / S + 1 := by rw [e1, Nat.mul_div_cancel_left _ hS]
      have m : (i + 1) % S = 0 := by rw [e1, Nat.mul_mod_right]
      rw [uses, ih, d, m]
      split_ifs <;> omega
    · have e1 : i + 1 = (i % S + 1) + S * (i / S) := by omega
      have lt : i % S + 1 < S := by omega
      have d : (i + 1) / S = i / S := by
        rw [e1, Nat.add_mul_div_left _ _ hS, Nat.div_eq_of_lt lt, Nat.zero_add]
      have m : (i + 1) % S = i % S + 1 := by
        rw [e1, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt]
      rw [uses, ih, d, m]
      split_ifs <;> omega

/-- Item `i` is use number `i / S` of its slot. -/
theorem uses_slot {S : Nat} (hS : 0 < S) (i : Nat) : uses S (i % S) i = i / S := by
  rw [uses_eq hS (Nat.mod_lt _ hS)]; simp

theorem uses_mono (S j : Nat) {i i' : Nat} (h : i ≤ i') : uses S j i ≤ uses S j i' := by
  induction h with
  | refl => exact le_refl _
  | step _ ih => exact le_trans ih (Nat.le_add_right _ _)

theorem uses_succ_self (S i : Nat) : uses S (i % S) (i+1) = uses S (i % S) i + 1 := by
  show uses S (i % S) i + (if i % S = i % S then 1 else 0) = _
  rw [if_pos rfl]

theorem uses_succ_other (S i j : Nat) (h : i % S ≠ j) : uses S j (i+1) = uses S j i := by
  show uses S j i + (if i % S = j then 1 else 0) = _
  rw [if_neg h, Nat.add_zero]

theorem uses_add_period {S : Nat} (hS : 0 < S) {j : Nat} (hj : j < S) (n : Nat) :
    uses S j (n + S) = uses S j n + 1 := by
  rw [uses_eq hS hj, uses_eq hS hj, Nat.add_div_right _ hS, Nat.add_mod_right]
  split_ifs <;> omega

/-- One use more than at item `i` of its own slot: past `i`, not past `i + S`. -/
theorem uses_window {S : Nat} (hS : 0 < S) {i i' : Nat}
    (e : uses S (i % S) i' = uses S (i % S) i + 1) : i < i' ∧ i' ≤ i + S := by
  constructor
  · by_contra g
    have := uses_mono S (i % S) (show i' ≤ i by omega)
    omega
  · by_contra g
    have h1 := uses_mono S (i % S) (show i + 1 + S ≤ i' by omega)
    have h2 := uses_add_period hS (Nat.mod_lt i hS) (i+1)
    have h3 := uses_succ_self S i
    omega

/-- The bit a flag word holds after `n` uses: 1 before the first, then the bit of use `n-1`. -/
def flag (n : Nat) : Nat := if n = 0 then 1 else (n - 1) % 2

/-! ### Kinds of the last event of a slot -/

inductive Kind where
  | fresh | prod | filled | cons | acked
  deriving DecidableEq

def kindOf : Option (Ev q) → Kind
  | none => .fresh
  | some (.waitE ..) | some (.put ..) => .prod
  | some (.sigF ..) => .filled
  | some (.waitF ..) | some (.take ..) => .cons
  | some (.sigE ..) | some (.out ..) => .acked

/-- `f` uses signalled full, `a` uses acknowledged. -/
def Counts : Kind → Nat → Nat → Prop
  | .fresh, f, a => f = 0 ∧ a = 0
  | .prod, f, a => a = f
  | .acked, f, a => a = f ∧ 0 < f
  | .filled, f, a => f = a + 1
  | .cons, f, a => f = a + 1

theorem kind_waitE {k : Kind} {f a : Nat} (c : Counts k f a) (pm : k ≠ .prod)
    (en : flag a = (f % 2 + 1) % 2) : (k = .fresh ∨ k = .acked) ∧ a = f := by
  unfold flag at en
  cases k <;> simp only [Counts] at c
  · exact ⟨Or.inl rfl, by omega⟩
  · exact absurd rfl pm
  · split at en <;> omega
  · split at en <;> omega
  · exact ⟨Or.inr rfl, by omega⟩

theorem kind_first {k : Kind} {a : Nat} (c : Counts k 0 a) (pm : k ≠ .prod) :
    k = .fresh ∧ a = 0 := by
  cases k <;> simp only [Counts] at c
  · exact ⟨rfl, c.2⟩
  · exact absurd rfl pm
  · omega
  · omega
  · omega

theorem kind_waitF {k : Kind} {f a : Nat} (c : Counts k f a) (cm : k ≠ .cons)
    (en : flag f = a % 2) : k = .filled ∧ f = a + 1 := by
  unfold flag at en
  cases k <;> simp only [Counts] at c
  · split at en <;> omega
  · split at en <;> omega
  · exact ⟨rfl, c⟩
  · exact absurd rfl cm
  · split at en <;> omega

theorem enabledE {k : Kind} {f a : Nat} (c : Counts k f a) (hk : k = .fresh ∨ k = .acked) :
    flag a = (f % 2 + 1) % 2 := by
  unfold flag
  rcases hk with rfl | rfl <;> simp only [Counts] at c <;> split <;> omega

theorem enabledF {f a : Nat} (c : Counts .filled f a) : flag f = a % 2 := by
  unfold flag; simp only [Counts] at c; split <;> omega

end Proof
namespace Proof
variable {q : RingQueue}

/-! ### Positions in the two programs -/

def tailP (q : RingQueue) (k : Nat) : List Instr := ((List.finRange q.items).drop k).flatMap q.produce
def tailC (q : RingQueue) (k : Nat) : List Instr := ((List.finRange q.items).drop k).flatMap q.consume

theorem drop_finRange {n k : Nat} (h : k < n) :
    (List.finRange n).drop k = ⟨k, h⟩ :: (List.finRange n).drop (k+1) := by
  rw [List.drop_eq_getElem_cons (by simpa using h)]
  simp

theorem take_finRange_succ {n k : Nat} (h : k < n) :
    (List.finRange n).take (k+1) = (List.finRange n).take k ++ [⟨k, h⟩] := by
  rw [List.take_add_one, List.getElem?_eq_getElem (by simpa using h)]
  simp

theorem take_finRange_self (n : Nat) : (List.finRange n).take n = List.finRange n :=
  List.take_of_length_le (by simp)

theorem tailP_cons (q : RingQueue) (i : Fin q.items) :
    tailP q i.val = q.produce i ++ tailP q (i.val+1) := by
  simp [tailP, drop_finRange i.isLt]

theorem tailC_cons (q : RingQueue) (i : Fin q.items) :
    tailC q i.val = q.consume i ++ tailC q (i.val+1) := by
  simp [tailC, drop_finRange i.isLt]

theorem tailP_end (q : RingQueue) {i : Nat} (h : q.items ≤ i) : tailP q i = [] := by
  unfold tailP
  rw [List.drop_of_length_le (by simpa using h)]
  rfl

theorem tailC_end (q : RingQueue) {i : Nat} (h : q.items ≤ i) : tailC q i = [] := by
  unfold tailC
  rw [List.drop_of_length_le (by simpa using h)]
  rfl

/-- The instructions of item `i`, written as events. -/
def waitEI (q : RingQueue) (i : Fin q.items) : Instr :=
  .emit (evt q (.waitE (q.slot i) ((q.phase (q.epoch i) + 1) % 2))) .noValue
def storeI (q : RingQueue) (i : Fin q.items) (k : Fin q.width) : Instr :=
  .emit (evt q (.put (q.slot i) k)) (.store (q.value i k))
def sigFI (q : RingQueue) (i : Fin q.items) : Instr :=
  .emit (evt q (.sigF (q.slot i) (q.phase (q.epoch i)))) .noValue
def waitFI (q : RingQueue) (i : Fin q.items) : Instr :=
  .emit (evt q (.waitF (q.slot i) (q.phase (q.epoch i)))) .noValue
def copyI (q : RingQueue) (i : Fin q.items) (k : Fin q.width) : Instr :=
  .copy (q.address (.slot (q.slot i) k)) (q.address (.output i k))
def outI (q : RingQueue) (i : Fin q.items) (k : Fin q.width) (v : MemCell) : Instr :=
  .emit (evt q (.out i k)) (.store v)
def sigEI (q : RingQueue) (i : Fin q.items) : Instr :=
  .emit (evt q (.sigE (q.slot i) (q.phase (q.epoch i)))) .noValue

def stores (q : RingQueue) (i : Fin q.items) (n : Nat) : List Instr :=
  ((List.finRange q.width).drop n).map (storeI q i)
def copies (q : RingQueue) (i : Fin q.items) (n : Nat) : List Instr :=
  ((List.finRange q.width).drop n).map (copyI q i)

theorem stores_cons (q : RingQueue) (i : Fin q.items) {n : Nat} (h : n < q.width) :
    stores q i n = storeI q i ⟨n, h⟩ :: stores q i (n+1) := by
  simp [stores, drop_finRange h]

theorem copies_cons (q : RingQueue) (i : Fin q.items) {n : Nat} (h : n < q.width) :
    copies q i n = copyI q i ⟨n, h⟩ :: copies q i (n+1) := by
  simp [copies, drop_finRange h]

theorem stores_end (q : RingQueue) (i : Fin q.items) {n : Nat} (h : q.width ≤ n) : stores q i n = [] := by
  unfold stores
  rw [List.drop_of_length_le (by simpa using h)]
  rfl

theorem copies_end (q : RingQueue) (i : Fin q.items) {n : Nat} (h : q.width ≤ n) : copies q i n = [] := by
  unfold copies
  rw [List.drop_of_length_le (by simpa using h)]
  rfl

theorem produce_eq (q : RingQueue) (i : Fin q.items) :
    q.produce i = (if q.waitEmpty i then [waitEI q i] else []) ++ (stores q i 0 ++ [sigFI q i]) := by
  unfold RingQueue.produce
  rw [List.append_assoc]
  rfl

theorem consume_eq (q : RingQueue) (i : Fin q.items) :
    q.consume i = waitFI q i :: (copies q i 0 ++ [sigEI q i]) := by
  unfold RingQueue.consume
  rfl

/-- Where the producer is: before item `i`, or inside it with `n` cells stored. -/
inductive PPos (q : RingQueue) where
  | start (i : Nat)
  | mid (i : Fin q.items) (n : Nat)

/-- Where the consumer is: before item `i`, inside it with `n` cells copied, or
between the load and the store of cell `k`, holding `v`. -/
inductive CPos (q : RingQueue) where
  | start (i : Nat)
  | mid (i : Fin q.items) (n : Nat)
  | loaded (i : Fin q.items) (k : Fin q.width) (v : MemCell)

def PPos.code : PPos q → List Instr
  | .start i => tailP q i
  | .mid i n => stores q i n ++ sigFI q i :: tailP q (i.val+1)

def CPos.code : CPos q → List Instr
  | .start i => tailC q i
  | .mid i n => copies q i n ++ sigEI q i :: tailC q (i.val+1)
  | .loaded i k v => outI q i k v :: (copies q i (k.val+1) ++ sigEI q i :: tailC q (i.val+1))

theorem startP_wait (q : RingQueue) {i : Fin q.items} (h : q.waitEmpty i = true) :
    tailP q i.val = waitEI q i :: (PPos.mid i 0).code := by
  rw [tailP_cons, produce_eq, h]
  simp [PPos.code]

theorem startP_nowait (q : RingQueue) {i : Fin q.items} (h : q.waitEmpty i = false) :
    tailP q i.val = (PPos.mid i 0).code := by
  rw [tailP_cons, produce_eq, h]
  simp [PPos.code]

theorem startC_code (q : RingQueue) (i : Fin q.items) :
    tailC q i.val = waitFI q i :: (CPos.mid i 0).code := by
  rw [tailC_cons, consume_eq]
  simp [CPos.code]

/-- The number of items the producer has signalled, the consumer has acknowledged. -/
def PPos.item : PPos q → Nat
  | .start i => i
  | .mid i _ => i.val

def CPos.item : CPos q → Nat
  | .start i => i
  | .mid i _ | .loaded i _ _ => i.val

/-- The item a program is in the middle of. -/
def PPos.cur : PPos q → Option (Fin q.items)
  | .start _ => none
  | .mid i _ => some i

def CPos.cur : CPos q → Option (Fin q.items)
  | .start _ => none
  | .mid i _ | .loaded i _ _ => some i

def PPos.Bound : PPos q → Prop
  | .start i => i ≤ q.items
  | .mid _ n => n ≤ q.width

def CPos.Bound : CPos q → Prop
  | .start i => i ≤ q.items
  | .mid _ n => n ≤ q.width
  | .loaded .. => True

/-- The producer is mid-item on slot `j` exactly when the last event there is its own. -/
def PMid (pP : PPos q) (j : Fin q.stages) (k : Kind) : Prop :=
  if pP.cur.map q.slot = some j then k = .prod else k ≠ .prod

def CMid (pC : CPos q) (j : Fin q.stages) (k : Kind) : Prop :=
  if pC.cur.map q.slot = some j then k = .cons else k ≠ .cons

def SlotOK (pP : PPos q) (pC : CPos q) (j : Fin q.stages) (k : Kind) : Prop :=
  Counts k (uses q.stages j.val pP.item) (uses q.stages j.val pC.item) ∧ PMid pP j k ∧ CMid pC j k

theorem PMid_off {pP : PPos q} {j : Fin q.stages} {k : Kind} (h : pP.cur.map q.slot ≠ some j) :
    PMid pP j k ↔ k ≠ .prod := by
  unfold PMid; rw [if_neg h]

theorem CMid_off {pC : CPos q} {j : Fin q.stages} {k : Kind} (h : pC.cur.map q.slot ≠ some j) :
    CMid pC j k ↔ k ≠ .cons := by
  unfold CMid; rw [if_neg h]

theorem PMid_not {pP : PPos q} {j : Fin q.stages} {k : Kind} (h : PMid pP j k) (hk : k ≠ .prod) :
    pP.cur.map q.slot ≠ some j := by
  intro e; unfold PMid at h; rw [if_pos e] at h; exact hk h

theorem CMid_not {pC : CPos q} {j : Fin q.stages} {k : Kind} (h : CMid pC j k) (hk : k ≠ .cons) :
    pC.cur.map q.slot ≠ some j := by
  intro e; unfold CMid at h; rw [if_pos e] at h; exact hk h

theorem PMid_on {pP : PPos q} {j : Fin q.stages} {k : Kind} (e : pP.cur.map q.slot = some j) :
    PMid pP j k ↔ k = .prod := by
  unfold PMid; rw [if_pos e]

theorem CMid_on {pC : CPos q} {j : Fin q.stages} {k : Kind} (e : pC.cur.map q.slot = some j) :
    CMid pC j k ↔ k = .cons := by
  unfold CMid; rw [if_pos e]

theorem uses_here (q : RingQueue) (i : Fin q.items) :
    uses q.stages (q.slot i).val i.val = i.val / q.stages := uses_slot q.stages_pos i.val

theorem uses_next_same (q : RingQueue) (i : Fin q.items) :
    uses q.stages (q.slot i).val (i.val+1) = uses q.stages (q.slot i).val i.val + 1 :=
  uses_succ_self q.stages i.val

theorem uses_next_other (q : RingQueue) (i : Fin q.items) {j : Fin q.stages} (hj : j ≠ q.slot i) :
    uses q.stages j.val (i.val+1) = uses q.stages j.val i.val :=
  uses_succ_other _ _ _ (fun e => hj (Fin.ext e.symm))

/-! ### Memory as a fold of the two participants' writes -/

def foldW (w : CellWrites) (L : List (Addr × MemCell)) (m : DistState) : DistState :=
  L.foldl (fun m pv => w.put m pv.1 pv.2) m

section Folds
variable {w : CellWrites}

theorem foldW_append (A B : List (Addr × MemCell)) (m : DistState) :
    foldW w (A ++ B) m = foldW w B (foldW w A m) := List.foldl_append ..

theorem foldW_snoc (A : List (Addr × MemCell)) (x : Addr × MemCell) (m : DistState) :
    foldW w (A ++ [x]) m = w.put (foldW w A m) x.1 x.2 := by
  rw [foldW_append]; rfl

theorem put_foldW {L : List (Addr × MemCell)} {p : Addr} {v : MemCell} (h : ∀ x ∈ L, x.1 ≠ p)
    (m : DistState) : foldW w L (w.put m p v) = w.put (foldW w L m) p v := by
  induction L generalizing m with
  | nil => rfl
  | cons x L ih =>
    have hx : p ≠ x.1 := fun e => h x (List.mem_cons_self ..) e.symm
    show foldW w L (w.put (w.put m p v) x.1 x.2) = w.put (foldW w L (w.put m x.1 x.2)) p v
    rw [w.commute m p x.1 v x.2 hx]
    exact ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) _

theorem foldW_comm {A B : List (Addr × MemCell)} (h : ∀ x ∈ A, ∀ y ∈ B, x.1 ≠ y.1) (m : DistState) :
    foldW w B (foldW w A m) = foldW w A (foldW w B m) := by
  induction A generalizing m with
  | nil => rfl
  | cons a A ih =>
    show foldW w B (foldW w A (w.put m a.1 a.2)) = foldW w A (w.put (foldW w B m) a.1 a.2)
    rw [ih (fun x hx y hy => h x (List.mem_cons_of_mem _ hx) y hy),
      put_foldW (fun y hy e => h a (List.mem_cons_self ..) y hy e.symm)]

theorem foldW_flatMap {α : Type} (L : List α) (F : α → List (Addr × MemCell)) (m : DistState) :
    foldW w (L.flatMap F) m = L.foldl (fun m i => foldW w (F i) m) m := by
  induction L generalizing m with
  | nil => rfl
  | cons a L ih => rw [List.flatMap_cons, foldW_append, ih]; rfl

theorem foldW_interleave {α : Type} (L : List α) (A B : α → List (Addr × MemCell))
    (h : ∀ i i', ∀ x ∈ A i, ∀ y ∈ B i', x.1 ≠ y.1) (m : DistState) :
    foldW w (L.flatMap fun i => A i ++ B i) m = foldW w (L.flatMap A) (foldW w (L.flatMap B) m) := by
  induction L generalizing m with
  | nil => rfl
  | cons a L ih =>
    simp only [List.flatMap_cons, foldW_append]
    rw [ih, foldW_comm (A := A a) (B := B a) (h a a)]
    congr 1
    exact foldW_comm (A := A a) (B := L.flatMap B) (fun x hx y hy => by
      obtain ⟨i', _, hy'⟩ := List.mem_flatMap.mp hy
      exact h a i' x hx y hy') _

end Folds

/-- Producer-side cells: the payload and the full word. -/
def RingCell.byP : RingCell q.stages q.items q.width → Bool
  | .slot .. | .full _ => true
  | _ => false

def slotW (q : RingQueue) (i : Fin q.items) (k : Fin q.width) : Addr × MemCell :=
  (q.address (.slot (q.slot i) k), q.value i k)
def outW (q : RingQueue) (i : Fin q.items) (k : Fin q.width) : Addr × MemCell :=
  (q.address (.output i k), q.value i k)
def bitCell (q : RingQueue) (i : Fin q.items) : MemCell := .of .nat (q.epoch i % 2)

def itemP (q : RingQueue) (i : Fin q.items) : List (Addr × MemCell) :=
  (List.finRange q.width).map (slotW q i) ++ [(q.address (.full (q.slot i)), bitCell q i)]
def itemC (q : RingQueue) (i : Fin q.items) : List (Addr × MemCell) :=
  (List.finRange q.width).map (outW q i) ++ [(q.address (.empty (q.slot i)), bitCell q i)]

def doneP (q : RingQueue) (n : Nat) : List (Addr × MemCell) :=
  ((List.finRange q.items).take n).flatMap (itemP q)
def doneC (q : RingQueue) (n : Nat) : List (Addr × MemCell) :=
  ((List.finRange q.items).take n).flatMap (itemC q)

def PPos.writes : PPos q → List (Addr × MemCell)
  | .start i => doneP q i
  | .mid i n => doneP q i.val ++ ((List.finRange q.width).take n).map (slotW q i)

def CPos.writes : CPos q → List (Addr × MemCell)
  | .start i => doneC q i
  | .mid i n => doneC q i.val ++ ((List.finRange q.width).take n).map (outW q i)
  | .loaded i k _ => doneC q i.val ++ ((List.finRange q.width).take k.val).map (outW q i)

theorem doneP_succ (q : RingQueue) (i : Fin q.items) :
    doneP q (i.val+1) = doneP q i.val ++ itemP q i := by
  simp [doneP, take_finRange_succ i.isLt]

theorem doneC_succ (q : RingQueue) (i : Fin q.items) :
    doneC q (i.val+1) = doneC q i.val ++ itemC q i := by
  simp [doneC, take_finRange_succ i.isLt]

theorem itemP_byP {i : Fin q.items} {x : Addr × MemCell} (h : x ∈ itemP q i) :
    ∃ c, RingCell.byP c = true ∧ x.1 = q.address c := by
  simp only [itemP, List.mem_append, List.mem_map, List.mem_singleton] at h
  rcases h with ⟨k, _, rfl⟩ | rfl
  · exact ⟨.slot (q.slot i) k, rfl, rfl⟩
  · exact ⟨.full (q.slot i), rfl, rfl⟩

theorem itemC_byC {i : Fin q.items} {x : Addr × MemCell} (h : x ∈ itemC q i) :
    ∃ c, RingCell.byP c = false ∧ x.1 = q.address c := by
  simp only [itemC, List.mem_append, List.mem_map, List.mem_singleton] at h
  rcases h with ⟨k, _, rfl⟩ | rfl
  · exact ⟨.output i k, rfl, rfl⟩
  · exact ⟨.empty (q.slot i), rfl, rfl⟩

theorem PPos.writes_byP {pP : PPos q} {x : Addr × MemCell} (h : x ∈ pP.writes) :
    ∃ c, RingCell.byP c = true ∧ x.1 = q.address c := by
  cases pP with
  | start i =>
    obtain ⟨i', _, hx⟩ := List.mem_flatMap.mp h
    exact itemP_byP hx
  | mid i n =>
    rcases List.mem_append.mp h with h | h
    · obtain ⟨i', _, hx⟩ := List.mem_flatMap.mp h
      exact itemP_byP hx
    · obtain ⟨k, _, rfl⟩ := List.mem_map.mp h
      exact ⟨.slot (q.slot i) k, rfl, rfl⟩

theorem byP_ne {x : Addr × MemCell} {c c' : RingCell q.stages q.items q.width}
    (hc : RingCell.byP c = true) (hx : x.1 = q.address c) (hc' : RingCell.byP c' = false) :
    x.1 ≠ q.address c' := by
  rw [hx]
  intro e
  have := q.disjoint e
  subst this
  rw [hc] at hc'
  cases hc'

/-- The reference fold, rewritten as one list of writes per item. -/
theorem sequential_eq (w : CellWrites) (s : DistState) :
    q.sequential w s = foldW w ((List.finRange q.items).flatMap fun i => itemP q i ++ itemC q i) s := by
  unfold RingQueue.sequential
  rw [foldW_flatMap]
  congr 1
  funext mem i
  simp [foldW, itemP, itemC, List.foldl_append, List.foldl_map, slotW, outW, bitCell]

theorem sequential_split (w : CellWrites) (s : DistState) :
    q.sequential w s = foldW w (doneP q q.items) (foldW w (doneC q q.items) s) := by
  rw [sequential_eq, foldW_interleave]
  · simp [doneP, doneC, take_finRange_self]
  · intro i i' x hx y hy
    obtain ⟨c, hc, ex⟩ := itemP_byP hx
    obtain ⟨c', hc', ey⟩ := itemC_byC hy
    rw [ey]
    exact byP_ne hc ex hc'

end Proof
namespace Proof
variable {q : RingQueue} {Q : Type}

/-! ### The reachable configurations of the client launch -/

theorem body_producer (q : RingQueue) : q.body q.producer = some (tailP q 0) := by
  unfold RingQueue.body
  rw [if_pos rfl]
  rfl

theorem body_consumer (q : RingQueue) : q.body q.consumer = some (tailC q 0) := by
  unfold RingQueue.body
  rw [if_neg q.different.symm, if_pos rfl]
  rfl

theorem body_other (q : RingQueue) {x : Agent} (hP : x ≠ q.producer) (hC : x ≠ q.consumer) :
    q.body x = none := by
  unfold RingQueue.body
  rw [if_neg hP, if_neg hC]

theorem cursor_emit {x : Agent} {i : Instr} {e : Event} {d : AccessValue} (rest : List Instr)
    (hi : i = .emit e d) :
    (nextAction x id (i :: rest)).cursor = some (.waiting ⟨x, e, d⟩ [] (fun _ => rest)) := by
  subst hi; rfl

theorem cursor_copy {x : Agent} {i : Instr} {src dst : Addr} (rest : List Instr) (hi : i = .copy src dst) :
    (nextAction x id (i :: rest)).cursor = some (.waiting ⟨x, .access .load src .plain, .noValue⟩ []
      (fun results => match results with
        | [some v] => store dst v :: rest
        | _ => [])) := by
  subst hi; rfl

theorem group_one {L : Launch Q} {x : Agent} {m final : Machine} {h : Emission}
    {values : List (Option MemCell)} (g : FireGroup L x m [h] final values) :
    ∃ mem pend r, Fire L m h mem pend r ∧
      final = ⟨mem, m.history ++ [.issued x h], pend⟩ ∧ values = [r] := by
  cases g with
  | cons _ _ _ fire rest => cases rest; exact ⟨_, _, _, fire, rfl, rfl⟩

section Fires
variable {env : Launch Q} {m : Machine} {x : Agent} {mem : DistState} {pend : List Outstanding}
  {r : Option MemCell}

theorem fire_store {p : Addr} {v : MemCell}
    (fire : Fire (launch env q.body) m ⟨x, .access .store p .plain, .store v⟩ mem pend r) :
    mem = env.cells.put m.mem p v ∧ pend = m.pending := by
  cases fire; exact ⟨rfl, rfl⟩

theorem fire_load {p : Addr}
    (fire : Fire (launch env q.body) m ⟨x, .access .load p .plain, .noValue⟩ mem pend r) :
    mem = m.mem ∧ pend = m.pending ∧ r = some (m.mem.cell p) := by
  cases fire; exact ⟨rfl, rfl, rfl⟩

theorem fire_set {p : Addr} {n : Nat} {md : Mode}
    (fire : Fire (launch env q.body) m ⟨x, .bump ⟨.word p, .set, n, md⟩, .noValue⟩ mem pend r) :
    mem = env.cells.put m.mem p (.of .nat n) ∧ pend = m.pending := by
  cases fire; exact ⟨rfl, rfl⟩

theorem fire_wait {p : Addr} {n : Nat} {md : Mode}
    (fire : Fire (launch env q.body) m ⟨x, .wait (.word p) .eq n md, .noValue⟩ mem pend r) :
    mem = m.mem ∧ pend = m.pending ∧ (m.mem.cell p).readAs .nat = some n := by
  cases fire with
  | wait _ _ _ _ _ old read enabled => exact ⟨rfl, rfl, read.trans (congrArg some enabled)⟩

end Fires

/-- A program is about to run the idle segment before `code`, or waits to fire its head. -/
def PcAt (c : Config (List Instr)) (x : Agent) (code : List Instr) : Prop :=
  c.pc x = some (.ready code) ∨ c.pc x = (nextAction x id code).cursor

/-- The invariant of every reachable configuration of the client launch. -/
structure At (q : RingQueue) (env : Launch Q) (s : DistState) (c : Config (List Instr)) (pP : PPos q)
    (pC : CPos q) (last : Fin q.stages → Option (Ev q)) : Prop where
  boundP : pP.Bound
  boundC : pC.Bound
  pcP : PcAt c q.producer pP.code
  pcC : PcAt c q.consumer pC.code
  idle : ∀ x, x ≠ q.producer → x ≠ q.consumer → c.pc x = none
  pending : c.pending = []
  slots : ∀ j, SlotOK pP pC j (kindOf (last j))
  fullv : ∀ j : Fin q.stages, (c.mem.cell (q.address (.full j))).readAs .nat =
    some (flag (uses q.stages j.val pP.item))
  emptyv : ∀ j : Fin q.stages, (c.mem.cell (q.address (.empty j))).readAs .nat =
    some (flag (uses q.stages j.val pC.item))
  slotDone : ∀ i : Fin q.items, i.val < pP.item → pP.item ≤ i.val + q.stages →
    pP.cur.map q.slot ≠ some (q.slot i) → ∀ k, c.mem.cell (q.address (.slot (q.slot i) k)) = q.value i k
  slotMid : ∀ i n, pP = .mid i n → ∀ k : Fin q.width, k.val < n →
    c.mem.cell (q.address (.slot (q.slot i) k)) = q.value i k
  slotCons : ∀ i, pC.cur = some i → ∀ k, c.mem.cell (q.address (.slot (q.slot i) k)) = q.value i k
  loadedv : ∀ i k v, pC = .loaded i k v → v = q.value i k
  memv : c.mem = foldW env.cells pP.writes (foldW env.cells pC.writes s)
  hist : HistInv q (launch env q.body) last c.history

theorem init_at (q : RingQueue) (env : Launch Q) (s : DistState) (init : q.Initialized s) :
    At q env s ((launch env q.body).initial s) (.start 0) (.start 0) (fun _ => none) where
  boundP := Nat.zero_le _
  boundC := Nat.zero_le _
  pcP := Or.inl (by
    show (q.body q.producer).map Cursor.ready = _
    rw [body_producer]; rfl)
  pcC := Or.inl (by
    show (q.body q.consumer).map Cursor.ready = _
    rw [body_consumer]; rfl)
  idle := fun x hP hC => by
    show (q.body x).map Cursor.ready = _
    rw [body_other q hP hC]; rfl
  pending := rfl
  slots := fun j => ⟨⟨rfl, rfl⟩, by simp [PMid, PPos.cur, kindOf], by simp [CMid, CPos.cur, kindOf]⟩
  fullv := fun j => by
    show (s.cell (q.address (.full j))).readAs .nat = _
    rw [(init j).1]; simp [flag, uses, PPos.item]
  emptyv := fun j => by
    show (s.cell (q.address (.empty j))).readAs .nat = _
    rw [(init j).2]; simp [flag, uses, CPos.item]
  slotDone := fun i h => absurd h (Nat.not_lt_zero _)
  slotMid := fun i n h => by cases h
  slotCons := fun i h => by cases h
  loadedv := fun i k v h => by cases h
  memv := rfl
  hist :=
    { shape := fun x hx => by cases hx
      total := fun j i i' e d e' d' lt hi hi' => by
        have bad : ([] : History)[i']? = some (occ q e' d') := hi'
        simp at bad
      final := fun j e he => by cases he
      fresh := fun j _ e d mem => by cases mem }

section Linking
variable {last : Fin q.stages → Option (Ev q)} {j : Fin q.stages}

theorem link_fresh {e : Ev q} (hk : kindOf (last j) = .fresh) :
    ∀ eL, last j = some eL → Linkable eL e := by
  intro eL hl
  rw [hl] at hk
  cases eL <;> simp [kindOf] at hk

theorem link_prod {e : Ev q} (hk : kindOf (last j) = .prod) (he : e.byProducer = true) :
    ∀ eL, last j = some eL → Linkable eL e := by
  intro eL hl
  rw [hl] at hk
  cases eL <;> simp [kindOf] at hk <;> exact Or.inl (by rw [he]; rfl)

theorem link_cons {e : Ev q} (hk : kindOf (last j) = .cons) (he : e.byProducer = false) :
    ∀ eL, last j = some eL → Linkable eL e := by
  intro eL hl
  rw [hl] at hk
  cases eL <;> simp [kindOf] at hk <;> exact Or.inl (by rw [he]; rfl)

theorem link_waitE {v : Nat} (hk : kindOf (last j) = .fresh ∨ kindOf (last j) = .acked)
    (hs : ∀ eL, last j = some eL → eL.slot = some j) :
    ∀ eL, last j = some eL → Linkable eL (.waitE j v) := by
  intro eL hl
  have slot := hs eL hl
  rw [hl] at hk
  cases eL <;> simp [kindOf] at hk <;> simp [Ev.slot, Ev.cell, cellSlot] at slot
  subst slot
  exact Or.inr (Or.inr ⟨_, _, _, rfl, rfl⟩)

theorem link_waitF {b : Nat} (hk : kindOf (last j) = .filled)
    (hs : ∀ eL, last j = some eL → eL.slot = some j) :
    ∀ eL, last j = some eL → Linkable eL (.waitF j b) := by
  intro eL hl
  have slot := hs eL hl
  rw [hl] at hk
  cases eL <;> simp [kindOf] at hk
  simp [Ev.slot, Ev.cell, cellSlot] at slot
  subst slot
  exact Or.inr (Or.inl ⟨_, _, _, rfl, rfl⟩)

end Linking

theorem same_slot_eq {S i i' : Nat} (h : i % S = i' % S) (le : i' ≤ i) (lt : i < i' + S) : i = i' := by
  have d : S ∣ i - i' := (Nat.modEq_iff_dvd' le).mp h.symm
  have := Nat.eq_zero_of_dvd_of_lt d (by omega)
  omega

theorem slot_ne_cell {j j' : Fin q.stages} {k k' : Fin q.width} (h : j ≠ j') :
    q.address (.slot j k) ≠ q.address (.slot j' k') := fun e => h (by cases q.disjoint e; rfl)

theorem addr_ne {c c' : RingCell q.stages q.items q.width} (h : c ≠ c') : q.address c ≠ q.address c' :=
  fun e => h (q.disjoint e)

theorem readAs_put {w : CellWrites} {m : DistState} {c c' : RingCell q.stages q.items q.width}
    {v : MemCell} (h : c ≠ c') :
    ((w.put m (q.address c') v).cell (q.address c)).readAs .nat = (m.cell (q.address c)).readAs .nat := by
  rw [w.read_other _ _ _ _ (addr_ne h)]

theorem slot_cell_ne {j : Fin q.stages} {k k' : Fin q.width} (h : k.val ≠ k'.val) :
    q.address (.slot j k) ≠ q.address (.slot j k') := fun e => h (by cases q.disjoint e; rfl)

theorem bit_eq (bits : q.UsesEpochBit) (i : Fin q.items) :
    q.phase (q.epoch i) = (uses q.stages (q.slot i).val i.val) % 2 := by
  rw [bits i, uses_here]; rfl

theorem flag_succ (n : Nat) : flag (n + 1) = n % 2 := by simp [flag]

theorem readAs_nat (n : Nat) : (MemCell.of .nat n).readAs .nat = some n := by simp

/-- Remaining work: one per emission, two per copy. -/
def weight : List Instr → Nat
  | [] => 0
  | .emit .. :: rest => weight rest + 1
  | .copy .. :: rest => weight rest + 2

theorem weight_append (A B : List Instr) : weight (A ++ B) = weight A + weight B := by
  induction A with
  | nil => simp [weight]
  | cons i A ih => cases i <;> simp [weight, ih] <;> omega

theorem PcAt.frame {c c' : Config (List Instr)} {x : Agent} {code : List Instr}
    (at_ : PcAt c x code) (same : c'.pc x = c.pc x) : PcAt c' x code := by
  unfold PcAt; rw [same]; exact at_

theorem writes_mid_zero (i : Fin q.items) :
    (PPos.mid i 0 : PPos q).writes = (PPos.start i.val : PPos q).writes := by
  simp [PPos.writes]

theorem writes_mid_succ (i : Fin q.items) {n : Nat} (h : n < q.width) :
    (PPos.mid i (n+1) : PPos q).writes = (PPos.mid i n).writes ++ [slotW q i ⟨n, h⟩] := by
  simp [PPos.writes, take_finRange_succ h]

theorem writes_sigF (i : Fin q.items) :
    (PPos.start (i.val+1) : PPos q).writes =
      (PPos.mid i q.width).writes ++ [(q.address (.full (q.slot i)), bitCell q i)] := by
  simp [PPos.writes, doneP_succ, itemP, take_finRange_self]

theorem cwrites_mid_zero (i : Fin q.items) :
    (CPos.mid i 0 : CPos q).writes = (CPos.start i.val : CPos q).writes := by
  simp [CPos.writes]

theorem cwrites_mid_succ (i : Fin q.items) {n : Nat} (h : n < q.width) :
    (CPos.mid i (n+1) : CPos q).writes = (CPos.mid i n).writes ++ [outW q i ⟨n, h⟩] := by
  simp [CPos.writes, take_finRange_succ h]

theorem cwrites_sigE (i : Fin q.items) :
    (CPos.start (i.val+1) : CPos q).writes =
      (CPos.mid i q.width).writes ++ [(q.address (.empty (q.slot i)), bitCell q i)] := by
  simp [CPos.writes, doneC_succ, itemC, take_finRange_self]

/-- A consumer write commutes past every producer write. -/
theorem memv_cons {w : CellWrites} {m s : DistState} {pP : PPos q} {C : List (Addr × MemCell)}
    (hm : m = foldW w pP.writes (foldW w C s)) {c' : RingCell q.stages q.items q.width}
    (hc' : RingCell.byP c' = false) (v : MemCell) :
    w.put m (q.address c') v = foldW w pP.writes (foldW w (C ++ [(q.address c', v)]) s) := by
  rw [hm, foldW_snoc, put_foldW]
  intro x hx
  obtain ⟨c, hc, ex⟩ := PPos.writes_byP hx
  exact byP_ne hc ex hc'

/-- Build the invariant after a producer event. -/
theorem mkAtP {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP pP' : PPos q}
    {pC : CPos q} {last last' : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last)
    {mem : DistState} {o : Occurrence} (bound : pP'.Bound)
    (slots : ∀ j, SlotOK pP' pC j (kindOf (last' j)))
    (fullv : ∀ j : Fin q.stages, (mem.cell (q.address (.full j))).readAs .nat =
      some (flag (uses q.stages j.val pP'.item)))
    (emptyc : ∀ j : Fin q.stages, mem.cell (q.address (.empty j)) = c.mem.cell (q.address (.empty j)))
    (slotDone : ∀ i : Fin q.items, i.val < pP'.item → pP'.item ≤ i.val + q.stages →
      pP'.cur.map q.slot ≠ some (q.slot i) → ∀ k, mem.cell (q.address (.slot (q.slot i) k)) = q.value i k)
    (slotMid : ∀ i n, pP' = .mid i n → ∀ k : Fin q.width, k.val < n →
      mem.cell (q.address (.slot (q.slot i) k)) = q.value i k)
    (slotCons : ∀ i, pC.cur = some i → ∀ k, mem.cell (q.address (.slot (q.slot i) k)) =
      c.mem.cell (q.address (.slot (q.slot i) k)))
    (memv : mem = foldW env.cells pP'.writes (foldW env.cells pC.writes s))
    (hist : HistInv q (launch env q.body) last' (c.history ++ [o])) :
    At q env s { (⟨mem, c.history ++ [o], c.pending⟩ : Machine) with
      pc := Function.update c.pc q.producer (some (.ready pP'.code)) } pP' pC last' := by
  refine ⟨bound, inv.boundC, Or.inl (Function.update_self ..), inv.pcC.frame
    (Function.update_of_ne q.different.symm ..), fun y yP yC => ?_, inv.pending, slots, fullv,
    fun j => ?_, slotDone, slotMid, fun i hi k => ?_, inv.loadedv, memv, hist⟩
  · show Function.update c.pc q.producer _ y = none
    rw [Function.update_of_ne yP]; exact inv.idle y yP yC
  · show (mem.cell _).readAs .nat = _
    rw [emptyc j]; exact inv.emptyv j
  · show mem.cell _ = _
    rw [slotCons i hi k]; exact inv.slotCons i hi k

/-- Build the invariant after a consumer event. -/
theorem mkAtC {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q}
    {pC pC' : CPos q} {last last' : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last)
    {mem : DistState} {o : Occurrence} (bound : pC'.Bound)
    (slots : ∀ j, SlotOK pP pC' j (kindOf (last' j)))
    (fullc : ∀ j : Fin q.stages, mem.cell (q.address (.full j)) = c.mem.cell (q.address (.full j)))
    (emptyv : ∀ j : Fin q.stages, (mem.cell (q.address (.empty j))).readAs .nat =
      some (flag (uses q.stages j.val pC'.item)))
    (slotc : ∀ j k, mem.cell (q.address (.slot j k)) = c.mem.cell (q.address (.slot j k)))
    (slotCons : ∀ i, pC'.cur = some i → ∀ k, mem.cell (q.address (.slot (q.slot i) k)) = q.value i k)
    (loadedv : ∀ i k v, pC' = .loaded i k v → v = q.value i k)
    (memv : mem = foldW env.cells pP.writes (foldW env.cells pC'.writes s))
    (hist : HistInv q (launch env q.body) last' (c.history ++ [o])) :
    At q env s { (⟨mem, c.history ++ [o], c.pending⟩ : Machine) with
      pc := Function.update c.pc q.consumer (some (.ready pC'.code)) } pP pC' last' := by
  refine ⟨inv.boundP, bound, inv.pcP.frame (Function.update_of_ne q.different ..),
    Or.inl (Function.update_self ..), fun y yP yC => ?_, inv.pending, slots, fun j => ?_, emptyv,
    fun i h1 h2 h3 k => ?_, fun i n e k hk => ?_, slotCons, loadedv, memv, hist⟩
  · show Function.update c.pc q.consumer _ y = none
    rw [Function.update_of_ne yC]; exact inv.idle y yP yC
  · show (mem.cell _).readAs .nat = _
    rw [fullc j]; exact inv.fullv j
  · show mem.cell _ = _
    rw [slotc]; exact inv.slotDone i h1 h2 h3 k
  · show mem.cell _ = _
    rw [slotc]; exact inv.slotMid i n e k hk

theorem cur_some_ne {i : Fin q.items} {j : Fin q.stages} (h : j ≠ q.slot i) :
    (some i : Option (Fin q.items)).map q.slot ≠ some j :=
  fun e => h (Option.some.inj e).symm

theorem cur_none_ne {j : Fin q.stages} : (none : Option (Fin q.items)).map q.slot ≠ some j :=
  fun e => nomatch e

/-! #### Producer moves -/

theorem stepP {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → List Instr}
    {final : Machine} {values : List (Option MemCell)}
    (hcur : (nextAction q.producer id pP.code).cursor = some (.waiting h t k))
    (events : FireGroup (launch env q.body) q.producer c.toMachine (h :: t) final values) :
    ∃ pP' last', At q env s { final with pc := Function.update c.pc q.producer (some (.ready (k values))) }
      pP' pC last' ∧ weight pP'.code + 1 = weight pP.code := by
  have fin : ∀ j eL, last j = some eL → eL.slot = some j := fun j eL hl => (inv.hist.final j eL hl).1
  have rd : ∀ (p : Addr) (v : MemCell) (c' : RingCell q.stages q.items q.width),
      q.address c' ≠ p → (env.cells.put c.mem p v).cell (q.address c') = c.mem.cell (q.address c') :=
    fun p v c' ne => env.cells.read_other _ _ _ _ ne
  cases pP with
  | start i =>
    by_cases hi : i < q.items
    swap
    · have e : (PPos.start i : PPos q).code = [] := tailP_end q (by omega)
      rw [e] at hcur
      simp [nextAction, Next.cursor] at hcur
    obtain ⟨I, rfl⟩ : ∃ I : Fin q.items, I.val = i := ⟨⟨i, hi⟩, rfl⟩
    obtain ⟨counts, pmid, cmid⟩ := inv.slots (q.slot I)
    have pm : kindOf (last (q.slot I)) ≠ .prod := (PMid_off cur_none_ne).mp pmid
    have other : ∀ (pP' : PPos q) (e : Ev q), pP'.item = I.val → pP'.cur.map q.slot = some (q.slot I) →
        ∀ j, j ≠ q.slot I → SlotOK pP' pC j (kindOf (Function.update last (q.slot I) (some e) j)) := by
      intro pP' e hit hcu j hj
      rw [Function.update_of_ne hj]
      obtain ⟨c1, p1, c2⟩ := inv.slots j
      refine ⟨by rw [hit]; exact c1, (PMid_off ?_).mpr ((PMid_off cur_none_ne).mp p1), c2⟩
      rw [hcu]; exact fun e => hj (Option.some.inj e).symm
    cases hw : q.waitEmpty I with
    | true =>
      have hcode : (PPos.start I.val : PPos q).code = waitEI q I :: (PPos.mid I 0).code := startP_wait q hw
      rw [hcode, cursor_emit (i := waitEI q I) _ rfl] at hcur
      cases hcur
      obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
      obtain ⟨rfl, rfl, en⟩ := fire_wait fire
      have en' : flag (uses q.stages (q.slot I).val pC.item) =
          ((uses q.stages (q.slot I).val I.val) % 2 + 1) % 2 := by
        have := (inv.emptyv (q.slot I)).symm.trans en
        rw [bit_eq bits I] at this
        exact Option.some.inj this
      obtain ⟨hk, same⟩ := kind_waitE counts pm en'
      have cfree := CMid_not cmid (by rcases hk with hk | hk <;> rw [hk] <;> decide)
      refine ⟨.mid I 0, Function.update last (q.slot I)
        (some (.waitE (q.slot I) ((q.phase (q.epoch I) + 1) % 2))), ?_, by rw [hcode]; rfl⟩
      refine mkAtP (pP' := .mid I 0)
          (last' := (Function.update last (q.slot I) (some (.waitE (q.slot I) ((q.phase (q.epoch I) + 1) % 2)))))
          inv (Nat.zero_le _) (fun j => ?_) inv.fullv (fun _ => rfl)
        (fun i' h1 h2 _ => inv.slotDone i' h1 h2 cur_none_ne) (fun i' n e k hk => ?_)
        (fun _ _ _ => rfl) ?_ (inv.hist.event .noValue rfl (link_waitE hk (fin _)))
      · by_cases hj : j = q.slot I
        · subst hj
          rw [Function.update_self]
          exact ⟨same, (PMid_on rfl).mpr rfl, (CMid_off cfree).mpr (by simp [kindOf])⟩
        · exact other _ _ rfl rfl j hj
      · cases e; exact absurd hk (Nat.not_lt_zero _)
      · rw [writes_mid_zero]; exact inv.memv
    | false =>
      have small : I.val < q.stages := by
        by_contra g
        have := reuse I (by omega)
        rw [hw] at this
        cases this
      have u0 : uses q.stages (q.slot I).val I.val = 0 := by
        rw [uses_here]; exact Nat.div_eq_of_lt small
      have counts0 : Counts (kindOf (last (q.slot I))) 0 (uses q.stages (q.slot I).val pC.item) := by
        have := counts
        simp only [PPos.item] at this
        rwa [u0] at this
      obtain ⟨hk, a0⟩ := kind_first counts0 pm
      have cfree := CMid_not cmid (by rw [hk]; decide)
      have hcode : (PPos.start I.val : PPos q).code = (PPos.mid I 0).code := startP_nowait q hw
      by_cases hwid : 0 < q.width
      · have hc2 : (PPos.mid I 0 : PPos q).code = storeI q I ⟨0, hwid⟩ :: (PPos.mid I 1).code := by
          simp only [PPos.code]; rw [stores_cons q I hwid]; rfl
        rw [hcode, hc2, cursor_emit (i := storeI q I ⟨0, hwid⟩) _ rfl] at hcur
        cases hcur
        obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
        obtain ⟨rfl, rfl⟩ := fire_store fire
        refine ⟨.mid I 1, Function.update last (q.slot I) (some (.put (q.slot I) ⟨0, hwid⟩)), ?_,
          by rw [hcode, hc2]; rfl⟩
        refine mkAtP (pP' := .mid I 1)
            (last' := (Function.update last (q.slot I) (some (.put (q.slot I) ⟨0, hwid⟩))))
            inv (show 1 ≤ q.width by omega) (fun j => ?_)
          (fun j => (readAs_put (by simp)).trans (inv.fullv j))
          (fun j => rd _ _ _ (addr_ne (by simp)))
          (fun i' h1 h2 h3 k => ?_) (fun i' n e k hk => ?_) (fun i' hi' k => ?_) ?_
          (inv.hist.event (.store (q.value I ⟨0, hwid⟩)) rfl (link_fresh hk))
        · by_cases hj : j = q.slot I
          · subst hj
            rw [Function.update_self]
            refine ⟨?_, (PMid_on rfl).mpr rfl, (CMid_off cfree).mpr (by simp [kindOf])⟩
            show uses q.stages (q.slot I).val pC.item = uses q.stages (q.slot I).val I.val
            rw [a0, u0]
          · exact other _ _ rfl rfl j hj
        · rw [rd _ _ _ (slot_ne_cell (fun e => h3 (congrArg some e.symm)))]
          exact inv.slotDone i' h1 h2 cur_none_ne k
        · cases e
          have : k = ⟨0, hwid⟩ := Fin.ext (show k.val = 0 by omega)
          subst this
          exact env.cells.read_same _ _ _
        · rw [rd _ _ _ (slot_ne_cell (fun e => cfree (by rw [hi']; exact congrArg some e)))]
        · have e1 : (PPos.mid I 1 : PPos q).writes = (PPos.mid I 0).writes ++ [slotW q I ⟨0, hwid⟩] :=
            writes_mid_succ I hwid
          rw [e1, foldW_snoc, writes_mid_zero, ← inv.memv]
          try rfl
      · have hw0 : q.width = 0 := by omega
        have hc2 : (PPos.mid I 0 : PPos q).code = sigFI q I :: tailP q (I.val+1) := by
          simp only [PPos.code]; rw [stores_end q I (by omega)]; rfl
        rw [hcode, hc2, cursor_emit (i := sigFI q I) _ rfl] at hcur
        cases hcur
        obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
        obtain ⟨rfl, rfl⟩ := fire_set fire
        refine ⟨.start (I.val+1), Function.update last (q.slot I)
          (some (.sigF (q.slot I) (q.phase (q.epoch I)))), ?_, by rw [hcode, hc2]; rfl⟩
        refine mkAtP (pP' := .start (I.val+1))
            (last' := (Function.update last (q.slot I) (some (.sigF (q.slot I) (q.phase (q.epoch I))))))
            inv (show I.val + 1 ≤ q.items by omega) (fun j => ?_) (fun j => ?_)
          (fun j => rd _ _ _ (addr_ne (by simp)))
          (fun i' h1 h2 h3 k => ?_) (fun i' n e => by cases e) (fun i' hi' k => rd _ _ _ (addr_ne (by simp))) ?_
          (inv.hist.event .noValue rfl (link_fresh hk))
        · by_cases hj : j = q.slot I
          · subst hj
            rw [Function.update_self]
            refine ⟨?_, (PMid_off cur_none_ne).mpr (by simp [kindOf]), (CMid_off cfree).mpr (by simp [kindOf])⟩
            show uses q.stages (q.slot I).val (I.val + 1) = uses q.stages (q.slot I).val pC.item + 1
            rw [uses_next_same, a0, u0]
          · rw [Function.update_of_ne hj]
            obtain ⟨c1, p1, c2⟩ := inv.slots j
            refine ⟨?_, p1, c2⟩
            show Counts _ (uses q.stages j.val (I.val + 1)) _
            rw [uses_next_other q I hj]; exact c1
        · by_cases hj : j = q.slot I
          · subst hj
            rw [env.cells.read_same, readAs_nat, bit_eq bits I]
            show _ = some (flag (uses q.stages (q.slot I).val (I.val + 1)))
            rw [uses_next_same, flag_succ]
          · rw [rd _ _ _ (addr_ne (c := .full j) (c' := .full (q.slot I)) (by simpa using hj))]
            show _ = some (flag (uses q.stages j.val (I.val + 1)))
            rw [uses_next_other q I hj]; exact inv.fullv j
        · exact absurd k.isLt (by omega)
        · have e0 : (PPos.mid I q.width : PPos q).writes = (PPos.start I.val : PPos q).writes := by
            simp only [PPos.writes, take_finRange_self]
            rw [List.eq_nil_of_length_eq_zero (l := List.finRange q.width) (by simp [hw0])]
            simp
          rw [writes_sigF, e0, foldW_snoc, ← inv.memv, bits I]
          try rfl
  | mid I n =>
    have nb : n ≤ q.width := inv.boundP
    obtain ⟨counts, pmid, cmid⟩ := inv.slots (q.slot I)
    have hk : kindOf (last (q.slot I)) = .prod := (PMid_on rfl).mp pmid
    have cfree := CMid_not cmid (by rw [hk]; decide)
    by_cases hn : n < q.width
    · have hc2 : (PPos.mid I n : PPos q).code = storeI q I ⟨n, hn⟩ :: (PPos.mid I (n+1)).code := by
        simp only [PPos.code]; rw [stores_cons q I hn]; rfl
      rw [hc2, cursor_emit (i := storeI q I ⟨n, hn⟩) _ rfl] at hcur
      cases hcur
      obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
      obtain ⟨rfl, rfl⟩ := fire_store fire
      refine ⟨.mid I (n+1), Function.update last (q.slot I) (some (.put (q.slot I) ⟨n, hn⟩)), ?_,
        by rw [hc2]; rfl⟩
      refine mkAtP (pP' := .mid I (n+1))
          (last' := (Function.update last (q.slot I) (some (.put (q.slot I) ⟨n, hn⟩))))
          inv (show n + 1 ≤ q.width by omega) (fun j => ?_)
        (fun j => (readAs_put (by simp)).trans (inv.fullv j))
        (fun j => rd _ _ _ (addr_ne (by simp)))
        (fun i' h1 h2 h3 k => ?_) (fun i' n' e k hk' => ?_) (fun i' hi' k => ?_) ?_
        (inv.hist.event (.store (q.value I ⟨n, hn⟩)) rfl (link_prod hk rfl))
      · by_cases hj : j = q.slot I
        · subst hj
          rw [Function.update_self]
          rw [hk] at counts
          exact ⟨counts, (PMid_on rfl).mpr rfl, (CMid_off cfree).mpr (by simp [kindOf])⟩
        · rw [Function.update_of_ne hj]; exact inv.slots j
      · rw [rd _ _ _ (slot_ne_cell (fun e => h3 (congrArg some e.symm)))]
        exact inv.slotDone i' h1 h2 h3 k
      · cases e
        by_cases hkn : k.val = n
        · have : k = ⟨n, hn⟩ := Fin.ext hkn
          subst this
          exact env.cells.read_same _ _ _
        · rw [env.cells.read_other _ _ _ _ (slot_cell_ne (k := k) (k' := ⟨n, hn⟩) hkn)]
          exact inv.slotMid I n rfl k (by omega)
      · rw [rd _ _ _ (slot_ne_cell (fun e => cfree (by rw [hi']; exact congrArg some e)))]
      · rw [writes_mid_succ I hn, foldW_snoc, ← inv.memv]
        try rfl
    · have hnw : n = q.width := by omega
      subst hnw
      have hc2 : (PPos.mid I q.width : PPos q).code = sigFI q I :: tailP q (I.val+1) := by
        simp only [PPos.code]; rw [stores_end q I (le_refl _)]; rfl
      rw [hc2, cursor_emit (i := sigFI q I) _ rfl] at hcur
      cases hcur
      obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
      obtain ⟨rfl, rfl⟩ := fire_set fire
      refine ⟨.start (I.val+1), Function.update last (q.slot I)
        (some (.sigF (q.slot I) (q.phase (q.epoch I)))), ?_, by rw [hc2]; rfl⟩
      refine mkAtP (pP' := .start (I.val+1))
          (last' := (Function.update last (q.slot I) (some (.sigF (q.slot I) (q.phase (q.epoch I))))))
          inv (show I.val + 1 ≤ q.items by omega) (fun j => ?_) (fun j => ?_)
        (fun j => rd _ _ _ (addr_ne (by simp)))
        (fun i' h1 h2 h3 k => ?_) (fun i' n e => by cases e) (fun i' hi' k => rd _ _ _ (addr_ne (by simp))) ?_
        (inv.hist.event .noValue rfl (link_prod hk rfl))
      · by_cases hj : j = q.slot I
        · subst hj
          rw [Function.update_self]
          refine ⟨?_, (PMid_off cur_none_ne).mpr (by simp [kindOf]), (CMid_off cfree).mpr (by simp [kindOf])⟩
          have c1 : uses q.stages (q.slot I).val pC.item = uses q.stages (q.slot I).val I.val := by
            rw [hk] at counts; exact counts
          show uses q.stages (q.slot I).val (I.val + 1) = uses q.stages (q.slot I).val pC.item + 1
          rw [uses_next_same, c1]
        · rw [Function.update_of_ne hj]
          obtain ⟨c1, p1, c2⟩ := inv.slots j
          refine ⟨?_, (PMid_off cur_none_ne).mpr ((PMid_off (cur_some_ne hj)).mp p1), c2⟩
          show Counts _ (uses q.stages j.val (I.val + 1)) _
          rw [uses_next_other q I hj]; exact c1
      · by_cases hj : j = q.slot I
        · subst hj
          rw [env.cells.read_same, readAs_nat, bit_eq bits I]
          show _ = some (flag (uses q.stages (q.slot I).val (I.val + 1)))
          rw [uses_next_same, flag_succ]
        · rw [rd _ _ _ (addr_ne (c := .full j) (c' := .full (q.slot I)) (by simpa using hj))]
          show _ = some (flag (uses q.stages j.val (I.val + 1)))
          rw [uses_next_other q I hj]; exact inv.fullv j
      · rw [rd _ _ _ (addr_ne (c := .slot (q.slot i') k) (c' := .full (q.slot I)) (by simp))]
        by_cases hs : q.slot i' = q.slot I
        · have : i' = I := Fin.ext (same_slot_eq (congrArg Fin.val hs).symm (by
              have : i'.val < I.val + 1 := h1; omega) (by
              have : I.val + 1 ≤ i'.val + q.stages := h2; omega)).symm
          subst this
          exact inv.slotMid _ q.width rfl k k.isLt
        · have lt : i'.val < I.val := by
            have : i'.val < I.val + 1 := h1
            rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ this) with h | h
            · exact h
            · exact absurd (congrArg q.slot (Fin.ext h)) hs
          exact inv.slotDone i' lt (by have : I.val + 1 ≤ i'.val + q.stages := h2; show I.val ≤ _; omega)
            (cur_some_ne hs) k
      · rw [writes_sigF, foldW_snoc, ← inv.memv, bits I]
        try rfl

/-! #### Consumer moves -/

theorem stepC {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last)
    (bits : q.UsesEpochBit)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → List Instr}
    {final : Machine} {values : List (Option MemCell)}
    (hcur : (nextAction q.consumer id pC.code).cursor = some (.waiting h t k))
    (events : FireGroup (launch env q.body) q.consumer c.toMachine (h :: t) final values) :
    ∃ pC' last', At q env s { final with pc := Function.update c.pc q.consumer (some (.ready (k values))) }
      pP pC' last' ∧ weight pC'.code + 1 = weight pC.code := by
  have fin : ∀ j eL, last j = some eL → eL.slot = some j := fun j eL hl => (inv.hist.final j eL hl).1
  have rd : ∀ (p : Addr) (v : MemCell) (c' : RingCell q.stages q.items q.width),
      q.address c' ≠ p → (env.cells.put c.mem p v).cell (q.address c') = c.mem.cell (q.address c') :=
    fun p v c' ne => env.cells.read_other _ _ _ _ ne
  cases pC with
  | start i =>
    by_cases hi : i < q.items
    swap
    · have e : (CPos.start i : CPos q).code = [] := tailC_end q (by omega)
      rw [e] at hcur
      simp [nextAction, Next.cursor] at hcur
    obtain ⟨I, rfl⟩ : ∃ I : Fin q.items, I.val = i := ⟨⟨i, hi⟩, rfl⟩
    obtain ⟨counts, pmid, cmid⟩ := inv.slots (q.slot I)
    have cm : kindOf (last (q.slot I)) ≠ .cons := (CMid_off cur_none_ne).mp cmid
    have hcode : (CPos.start I.val : CPos q).code = waitFI q I :: (CPos.mid I 0).code := startC_code q I
    rw [hcode, cursor_emit (i := waitFI q I) _ rfl] at hcur
    cases hcur
    obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
    obtain ⟨rfl, rfl, en⟩ := fire_wait fire
    have en' : flag (uses q.stages (q.slot I).val pP.item) = (uses q.stages (q.slot I).val I.val) % 2 := by
      have := (inv.fullv (q.slot I)).symm.trans en
      rw [bit_eq bits I] at this
      exact Option.some.inj this
    obtain ⟨hk, f1⟩ := kind_waitF counts cm en'
    have pfree := PMid_not pmid (by rw [hk]; decide)
    have win := uses_window q.stages_pos f1
    refine ⟨.mid I 0, Function.update last (q.slot I)
      (some (.waitF (q.slot I) (q.phase (q.epoch I)))), ?_, by rw [hcode]; rfl⟩
    refine mkAtC (pC' := .mid I 0)
        (last' := (Function.update last (q.slot I) (some (.waitF (q.slot I) (q.phase (q.epoch I))))))
        inv (Nat.zero_le _) (fun j => ?_) (fun _ => rfl) inv.emptyv (fun _ _ => rfl)
      (fun i' hi' k => ?_) (fun _ _ _ e => by cases e) ?_
      (inv.hist.event .noValue rfl (link_waitF hk (fin _)))
    · by_cases hj : j = q.slot I
      · subst hj
        rw [Function.update_self]
        refine ⟨f1, (PMid_off pfree).mpr (by simp [kindOf]), (CMid_on rfl).mpr rfl⟩
      · rw [Function.update_of_ne hj]
        obtain ⟨c1, p1, c2⟩ := inv.slots j
        exact ⟨c1, p1, (CMid_off (cur_some_ne hj)).mpr ((CMid_off cur_none_ne).mp c2)⟩
    · cases hi'
      exact inv.slotDone I win.1 win.2 pfree k
    · rw [cwrites_mid_zero]; exact inv.memv
  | mid I n =>
    have nb : n ≤ q.width := inv.boundC
    obtain ⟨counts, pmid, cmid⟩ := inv.slots (q.slot I)
    have hk : kindOf (last (q.slot I)) = .cons := (CMid_on rfl).mp cmid
    have pfree := PMid_not pmid (by rw [hk]; decide)
    by_cases hn : n < q.width
    · have hc2 : (CPos.mid I n : CPos q).code = copyI q I ⟨n, hn⟩ ::
          (copies q I (n+1) ++ sigEI q I :: tailC q (I.val+1)) := by
        simp only [CPos.code]; rw [copies_cons q I hn]; rfl
      rw [hc2, cursor_copy (i := copyI q I ⟨n, hn⟩) _ rfl] at hcur
      cases hcur
      obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
      obtain ⟨rfl, rfl, rfl⟩ := fire_load fire
      refine ⟨.loaded I ⟨n, hn⟩ (c.mem.cell (q.address (.slot (q.slot I) ⟨n, hn⟩))),
        Function.update last (q.slot I) (some (.take (q.slot I) ⟨n, hn⟩)), ?_, by rw [hc2]; rfl⟩
      refine mkAtC (pC' := .loaded I ⟨n, hn⟩ (c.mem.cell (q.address (.slot (q.slot I) ⟨n, hn⟩))))
          (last' := (Function.update last (q.slot I) (some (.take (q.slot I) ⟨n, hn⟩))))
          inv trivial (fun j => ?_) (fun _ => rfl) inv.emptyv (fun _ _ => rfl)
        inv.slotCons (fun i' k' v e => ?_) inv.memv
        (inv.hist.event .noValue rfl (link_cons hk rfl))
      · by_cases hj : j = q.slot I
        · subst hj
          rw [Function.update_self]
          rw [hk] at counts
          exact ⟨counts, (PMid_off pfree).mpr (by simp [kindOf]), (CMid_on rfl).mpr rfl⟩
        · rw [Function.update_of_ne hj]; exact inv.slots j
      · cases e
        exact inv.slotCons I rfl _
    · have hnw : n = q.width := by omega
      subst hnw
      have hc2 : (CPos.mid I q.width : CPos q).code = sigEI q I :: tailC q (I.val+1) := by
        simp only [CPos.code]; rw [copies_end q I (le_refl _)]; rfl
      rw [hc2, cursor_emit (i := sigEI q I) _ rfl] at hcur
      cases hcur
      obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
      obtain ⟨rfl, rfl⟩ := fire_set fire
      refine ⟨.start (I.val+1), Function.update last (q.slot I)
        (some (.sigE (q.slot I) (q.phase (q.epoch I)))), ?_, by rw [hc2]; rfl⟩
      refine mkAtC (pC' := .start (I.val+1))
          (last' := (Function.update last (q.slot I) (some (.sigE (q.slot I) (q.phase (q.epoch I))))))
          inv (show I.val + 1 ≤ q.items by omega) (fun j => ?_)
        (fun j => rd _ _ _ (addr_ne (by simp))) (fun j => ?_)
        (fun j k => rd _ _ _ (addr_ne (by simp))) (fun _ e => by cases e)
        (fun _ _ _ e => by cases e) ?_
        (inv.hist.event .noValue rfl (link_cons hk rfl))
      · by_cases hj : j = q.slot I
        · subst hj
          rw [Function.update_self]
          rw [hk] at counts
          refine ⟨?_, (PMid_off pfree).mpr (by simp [kindOf]), (CMid_off cur_none_ne).mpr (by simp [kindOf])⟩
          show uses q.stages (q.slot I).val (I.val + 1) = uses q.stages (q.slot I).val pP.item ∧
            0 < uses q.stages (q.slot I).val pP.item
          have c1 : uses q.stages (q.slot I).val pP.item = uses q.stages (q.slot I).val I.val + 1 := counts
          rw [uses_next_same, c1]
          exact ⟨rfl, Nat.succ_pos _⟩
        · rw [Function.update_of_ne hj]
          obtain ⟨c1, p1, c2⟩ := inv.slots j
          refine ⟨?_, p1, (CMid_off cur_none_ne).mpr ((CMid_off (cur_some_ne hj)).mp c2)⟩
          show Counts _ _ (uses q.stages j.val (I.val + 1))
          rw [uses_next_other q I hj]; exact c1
      · by_cases hj : j = q.slot I
        · subst hj
          rw [env.cells.read_same, readAs_nat, bit_eq bits I]
          show _ = some (flag (uses q.stages (q.slot I).val (I.val + 1)))
          rw [uses_next_same, flag_succ]
        · rw [rd _ _ _ (addr_ne (c := .empty j) (c' := .empty (q.slot I)) (by simpa using hj))]
          show _ = some (flag (uses q.stages j.val (I.val + 1)))
          rw [uses_next_other q I hj]; exact inv.emptyv j
      · rw [cwrites_sigE, memv_cons inv.memv (c' := .empty (q.slot I)) rfl, bits I]
        rfl
  | loaded I k v =>
    have hv : v = q.value I k := inv.loadedv I k v rfl
    subst hv
    have hc2 : (CPos.loaded I k (q.value I k) : CPos q).code =
        outI q I k (q.value I k) :: (CPos.mid I (k.val+1)).code := rfl
    rw [hc2, cursor_emit (i := outI q I k (q.value I k)) _ rfl] at hcur
    cases hcur
    obtain ⟨mem, pend, r, fire, rfl, rfl⟩ := group_one events
    obtain ⟨rfl, rfl⟩ := fire_store fire
    refine ⟨.mid I (k.val+1), last, ?_, by rw [hc2]; rfl⟩
    refine mkAtC (pC' := .mid I (k.val+1))
        (last' := last)
        inv (show k.val + 1 ≤ q.width from k.isLt) (fun j => inv.slots j)
      (fun j => rd _ _ _ (addr_ne (by simp))) (fun j => (readAs_put (by simp)).trans (inv.emptyv j))
      (fun j k' => rd _ _ _ (addr_ne (by simp))) (fun i' hi' k' => ?_) (fun _ _ _ e => by cases e) ?_
      (inv.hist.other (Or.inr ⟨.out I k, .store (q.value I k), rfl⟩) (fun e d eq => ?_))
    · rw [rd _ _ _ (addr_ne (by simp))]; exact inv.slotCons i' hi' k'
    · rw [cwrites_mid_succ I k.isLt]
      exact memv_cons inv.memv (c' := .output I k) rfl _
    · have := occ_slot (e := .out I k) (d := .store (q.value I k)) eq
      rw [← this]; rfl

end Proof
namespace Proof
variable {q : RingQueue} {Q : Type}

/-! ### Steps, progress and the end state -/

theorem within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

/-- One if the program is about to run its idle segment. -/
def rdy (c : Config (List Instr)) (x : Agent) : Nat :=
  match c.pc x with
  | some (.ready _) => 1
  | _ => 0

/-- Decreases with every step of the client launch. -/
def measure (q : RingQueue) (c : Config (List Instr)) (pP : PPos q) (pC : CPos q) : Nat :=
  2 * (weight pP.code + weight pC.code) + rdy c q.producer + rdy c q.consumer

theorem rdy_cursor (c : Config (List Instr)) (x : Agent) (code : List Instr)
    (h : c.pc x = (nextAction x id code).cursor) : rdy c x = 0 := by
  unfold rdy; rw [h]
  rcases code with _ | ⟨_ | _, _⟩ <;> rfl

theorem rdy_waiting {c : Config (List Instr)} {x : Agent} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → List Instr} (e : c.pc x = some (.waiting h t k)) : rdy c x = 0 := by
  unfold rdy; rw [e]

theorem rdy_update {m : Machine} {c : Config (List Instr)} {y x : Agent}
    {v : Option (Cursor (List Instr))} (h : x ≠ y) :
    rdy ⟨m, Function.update c.pc y v⟩ x = rdy c x := by
  show (match Function.update c.pc y v x with | some (.ready _) => 1 | _ => 0) = rdy c x
  rw [Function.update_of_ne h]; rfl

theorem rdy_le (c : Config (List Instr)) (x : Agent) : rdy c x ≤ 1 := by
  unfold rdy; split <;> omega

theorem pcAt_cursor {c : Config (List Instr)} {x : Agent} {code : List Instr} (at_ : PcAt c x code)
    {cur : Cursor (List Instr)} (e : c.pc x = some cur) (notReady : ∀ pc, cur ≠ .ready pc) :
    (nextAction x id code).cursor = some cur := by
  rcases at_ with h | h
  · rw [e] at h; cases h; exact absurd rfl (notReady _)
  · rw [← h, e]

/-- A participant at the idle segment before `code` takes it. -/
theorem seg_at {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) {a : Agent}
    {mem : DistState} {pc : List Instr} (atPC : c.pc a = some (.ready pc))
    (success : (idleSegment a).run c.mem = some mem) :
    At q env s { c with
      mem := mem
      history := c.history ++ [.segment a ((idleSegment a).reads c.mem) ((idleSegment a).writes c.mem)]
      pc := Function.update c.pc a ((((launch env q.body).program a).next pc c.mem).cursor) } pP pC last ∧
    rdy { c with
      mem := mem
      history := c.history ++ [.segment a ((idleSegment a).reads c.mem) ((idleSegment a).writes c.mem)]
      pc := Function.update c.pc a ((((launch env q.body).program a).next pc c.mem).cursor) } a + 1 =
      rdy c a := by
  obtain rfl : c.mem = mem := Option.some.inj success
  have nb : ∀ y, y ≠ a →
      (Function.update c.pc a ((((launch env q.body).program a).next pc c.mem).cursor)) y = c.pc y :=
    fun y hy => Function.update_of_ne hy ..
  have upd : ∀ {x : Agent} {code : List Instr}, PcAt c x code →
      PcAt { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a ((((launch env q.body).program a).next pc c.mem).cursor) } x code := by
    intro x code at_
    by_cases hx : x = a
    · subst hx
      rcases at_ with h | h
      · rw [atPC] at h; cases h; exact Or.inr (Function.update_self ..)
      · rw [atPC] at h; exact absurd h.symm (Transfer.cursor_not_ready _ _ _)
    · exact at_.frame (nb x hx)
  refine ⟨⟨inv.boundP, inv.boundC, upd inv.pcP, upd inv.pcC, fun y yP yC => ?_, inv.pending,
    inv.slots, inv.fullv, inv.emptyv, inv.slotDone, inv.slotMid, inv.slotCons, inv.loadedv, inv.memv,
    inv.hist.other (Or.inl ⟨a, rfl⟩) (fun e d eq => nomatch eq)⟩, ?_⟩
  · by_cases hy : y = a
    · subst hy; have := inv.idle y yP yC; rw [atPC] at this; cases this
    · show Function.update c.pc a _ y = none
      rw [nb y hy]; exact inv.idle y yP yC
  · have r1 : rdy c a = 1 := by unfold rdy; rw [atPC]
    rw [r1, rdy_cursor _ a pc (Function.update_self ..)]

/-- Every step keeps the invariant and decreases the measure. -/
theorem step_at {env : Launch Q} {s : DistState} {c c' : Config (List Instr)} {pP : PPos q}
    {pC : CPos q} {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) {ch : Choice}
    (st : step (launch env q.body) c ch c') :
    ∃ pP' pC' last', At q env s c' pP' pC' last' ∧ measure q c' pP' pC' < measure q c pP pC := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have hs : seg = idleSegment a := code
    subst hs
    obtain ⟨inv', r⟩ := seg_at inv atPC success
    refine ⟨pP, pC, last, inv', ?_⟩
    unfold measure
    by_cases hP : a = q.producer
    · subst hP
      rw [rdy_update q.different.symm]
      omega
    · by_cases hC : a = q.consumer
      · subst hC
        rw [rdy_update q.different]
        omega
      · have := inv.idle a hP hC; rw [atPC] at this; cases this
  | @fire a h t k final values atPC owned events =>
    have nr : ∀ pc, (Cursor.waiting h t k : Cursor (List Instr)) ≠ .ready pc := fun _ e => nomatch e
    by_cases hP : a = q.producer
    · subst hP
      obtain ⟨pP', last', inv', w⟩ := stepP inv reuse bits (pcAt_cursor inv.pcP atPC nr) events
      refine ⟨pP', pC, last', inv', ?_⟩
      unfold measure
      have r0 := rdy_waiting atPC
      have rC : rdy { final with pc := Function.update c.pc q.producer (some (.ready (k values))) }
          q.consumer = rdy c q.consumer := rdy_update q.different.symm
      have := rdy_le { final with pc := Function.update c.pc q.producer (some (.ready (k values))) }
        q.producer
      rw [rC, r0]
      omega
    · by_cases hC : a = q.consumer
      · subst hC
        obtain ⟨pC', last', inv', w⟩ := stepC inv bits (pcAt_cursor inv.pcC atPC nr) events
        refine ⟨pP, pC', last', inv', ?_⟩
        unfold measure
        have r0 := rdy_waiting atPC
        have rP : rdy { final with pc := Function.update c.pc q.consumer (some (.ready (k values))) }
            q.producer = rdy c q.producer := rdy_update q.different
        have := rdy_le { final with pc := Function.update c.pc q.consumer (some (.ready (k values))) }
          q.consumer
        rw [rP, r0]
        omega
      · have := inv.idle a hP hC; rw [atPC] at this; cases this
  | deliver outstanding =>
    rw [inv.pending] at outstanding
    exact absurd outstanding.symm (by simp)

theorem run_at {env : Launch Q} {s : DistState} {c c' : Config (List Instr)} {pP : PPos q}
    {pC : CPos q} {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) {sched : Schedule}
    (run : Run (launch env q.body) c sched c') : ∃ pP' pC' last', At q env s c' pP' pC' last' := by
  induction run generalizing pP pC last with
  | nil => exact ⟨pP, pC, last, inv⟩
  | cons st _ ih =>
    obtain ⟨pP', pC', last', inv', _⟩ := step_at inv reuse bits st
    exact ih inv'

/-! #### A waiting participant fires unless its wait is disabled -/

theorem evt_access {e : Ev q} {kind : AccessKind} {p : Addr} {mode : Mode}
    (h : (kind, p, mode) ∈ (evt q e).accesses) : p = q.address e.cell :=
  occ_access (d := .noValue) h

theorem who_access {symm : VeriTile.Triton.RegionName → Bool} (acc : q.AccessibleIn symm) (e : Ev q) :
    AccessibleAt symm (who q e) (q.address e.cell) := by
  cases e with
  | waitE j _ => exact (acc (.empty j)).2
  | put j k => exact (acc (.slot j k)).2
  | sigF j _ => exact (acc (.full j)).2
  | waitF j _ => exact (acc (.full j)).1
  | take j k => exact (acc (.slot j k)).1
  | out i k => exact (acc (.output i k)).1
  | sigE j _ => exact (acc (.empty j)).1

theorem member {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    (e : Ev q) (d : AccessValue) :
    (evt q e).AccessibleBy (launch env q.body).symm (who q e) ∧
    (∀ k p m, (k, p, m) ∈ (evt q e).accesses → ¬ InFlight c.toMachine.trace p) ∧
    ¬ PendingFence c.toMachine ⟨who q e, evt q e, d⟩ := by
  refine ⟨fun kind p mode h => ?_, fun _ p _ _ => inv.hist.free p, ?_⟩
  · rw [evt_access h]; exact who_access acc e
  · unfold PendingFence PendingArrival
    simp [inv.pending]

theorem fire_step {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    {x : Agent} (e : Ev q) (hx : who q e = x) {d : AccessValue} {k : List (Option MemCell) → List Instr}
    (hpc : c.pc x = some (.waiting ⟨x, evt q e, d⟩ [] k)) {mem : DistState} {pend : List Outstanding}
    {r : Option MemCell} (fire : Fire (launch env q.body) c.toMachine ⟨x, evt q e, d⟩ mem pend r) :
    ∃ c', step (launch env q.body) c (.agent x) c' := by
  subst hx
  obtain ⟨a1, a2, a3⟩ := member inv acc e d
  exact ⟨_, .fire hpc (fun y hy => by rw [List.mem_singleton.mp hy]; exact within_self _)
    (.cons a1 a2 a3 fire (.nil _))⟩

theorem blocked {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    {e : Ev q} {w : Addr} {n v : Nat} {m : Mode} (he : evt q e = .wait (.word w) .eq n m)
    (read : (c.mem.cell w).readAs .nat = some v) (off : v ≠ n) :
    BlockedGroup (launch env q.body) (who q e) c.toMachine [⟨who q e, evt q e, .noValue⟩] := by
  obtain ⟨a1, a2, _⟩ := member inv acc e .noValue
  exact ⟨[], _, [], _, [], rfl, .nil _, a1, a2, Or.inr ⟨_, _, _, _, v, rfl, he, read, off⟩⟩

/-- What a participant can do: it has finished, it can step, or it waits on a
disabled flag at the start of an item. -/
theorem moveP {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    (bits : q.UsesEpochBit) :
    (c.pc q.producer = none ∧ pP = .start q.items) ∨ (∃ c', step (launch env q.body) c (.agent q.producer) c') ∨
    ∃ I : Fin q.items, pP = .start I.val ∧
      flag (uses q.stages (q.slot I).val pC.item) ≠ ((uses q.stages (q.slot I).val I.val) % 2 + 1) % 2 ∧
      ∃ k, c.pc q.producer = some (.waiting ⟨q.producer,
        evt q (.waitE (q.slot I) ((q.phase (q.epoch I) + 1) % 2)), .noValue⟩ [] k) := by
  rcases inv.pcP with h | h
  · exact Or.inr (Or.inl ⟨_, .segment (seg := idleSegment q.producer) h rfl rfl
      (fun p hp => by simp [idleSegment] at hp) rfl⟩)
  cases pP with
  | start i =>
    by_cases hi : i < q.items
    swap
    · have bd : i ≤ q.items := inv.boundP
      have e : (PPos.start i : PPos q).code = [] := tailP_end q (by omega)
      rw [e] at h
      exact Or.inl ⟨h, by rw [show i = q.items by omega]⟩
    obtain ⟨I, rfl⟩ : ∃ I : Fin q.items, I.val = i := ⟨⟨i, hi⟩, rfl⟩
    cases hw : q.waitEmpty I with
    | true =>
      have hcode : (PPos.start I.val : PPos q).code = waitEI q I :: (PPos.mid I 0).code := startP_wait q hw
      rw [hcode, cursor_emit (i := waitEI q I) _ rfl] at h
      by_cases en : flag (uses q.stages (q.slot I).val pC.item) =
          ((uses q.stages (q.slot I).val I.val) % 2 + 1) % 2
      · refine Or.inr (Or.inl (fire_step inv acc (.waitE (q.slot I) _) rfl h
          (.wait _ _ _ _ _ _ (inv.emptyv (q.slot I)) ?_)))
        show _ = _
        rw [en, bit_eq bits I]
      · exact Or.inr (Or.inr ⟨I, rfl, en, _, h⟩)
    | false =>
      have hcode : (PPos.start I.val : PPos q).code = (PPos.mid I 0).code := startP_nowait q hw
      rw [hcode] at h
      by_cases hwid : 0 < q.width
      · rw [show (PPos.mid I 0 : PPos q).code = storeI q I ⟨0, hwid⟩ :: (PPos.mid I 1).code by
          simp only [PPos.code]; rw [stores_cons q I hwid]; rfl, cursor_emit (i := storeI q I ⟨0, hwid⟩) _ rfl] at h
        exact Or.inr (Or.inl (fire_step inv acc (.put (q.slot I) ⟨0, hwid⟩) rfl h (.store _ _ _ _)))
      · rw [show (PPos.mid I 0 : PPos q).code = sigFI q I :: tailP q (I.val+1) by
          simp only [PPos.code]; rw [stores_end q I (by omega)]; rfl, cursor_emit (i := sigFI q I) _ rfl] at h
        exact Or.inr (Or.inl (fire_step inv acc (.sigF (q.slot I) _) rfl h (.bump _ _ 0 (fun e => nomatch e))))
  | mid I n =>
    have nb : n ≤ q.width := inv.boundP
    by_cases hn : n < q.width
    · rw [show (PPos.mid I n : PPos q).code = storeI q I ⟨n, hn⟩ :: (PPos.mid I (n+1)).code by
        simp only [PPos.code]; rw [stores_cons q I hn]; rfl, cursor_emit (i := storeI q I ⟨n, hn⟩) _ rfl] at h
      exact Or.inr (Or.inl (fire_step inv acc (.put (q.slot I) ⟨n, hn⟩) rfl h (.store _ _ _ _)))
    · rw [show (PPos.mid I n : PPos q).code = sigFI q I :: tailP q (I.val+1) by
        simp only [PPos.code]; rw [stores_end q I (by omega)]; rfl, cursor_emit (i := sigFI q I) _ rfl] at h
      exact Or.inr (Or.inl (fire_step inv acc (.sigF (q.slot I) _) rfl h (.bump _ _ 0 (fun e => nomatch e))))

theorem moveC {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    (bits : q.UsesEpochBit) :
    (c.pc q.consumer = none ∧ pC = .start q.items) ∨ (∃ c', step (launch env q.body) c (.agent q.consumer) c') ∨
    ∃ I : Fin q.items, pC = .start I.val ∧
      flag (uses q.stages (q.slot I).val pP.item) ≠ (uses q.stages (q.slot I).val I.val) % 2 ∧
      ∃ k, c.pc q.consumer = some (.waiting ⟨q.consumer,
        evt q (.waitF (q.slot I) (q.phase (q.epoch I))), .noValue⟩ [] k) := by
  rcases inv.pcC with h | h
  · exact Or.inr (Or.inl ⟨_, .segment (seg := idleSegment q.consumer) h rfl rfl
      (fun p hp => by simp [idleSegment] at hp) rfl⟩)
  cases pC with
  | start i =>
    by_cases hi : i < q.items
    swap
    · have bd : i ≤ q.items := inv.boundC
      have e : (CPos.start i : CPos q).code = [] := tailC_end q (by omega)
      rw [e] at h
      exact Or.inl ⟨h, by rw [show i = q.items by omega]⟩
    obtain ⟨I, rfl⟩ : ∃ I : Fin q.items, I.val = i := ⟨⟨i, hi⟩, rfl⟩
    rw [show (CPos.start I.val : CPos q).code = waitFI q I :: (CPos.mid I 0).code from startC_code q I,
      cursor_emit (i := waitFI q I) _ rfl] at h
    by_cases en : flag (uses q.stages (q.slot I).val pP.item) = (uses q.stages (q.slot I).val I.val) % 2
    · refine Or.inr (Or.inl (fire_step inv acc (.waitF (q.slot I) _) rfl h
        (.wait _ _ _ _ _ _ (inv.fullv (q.slot I)) ?_)))
      show _ = _
      rw [en, bit_eq bits I]
    · exact Or.inr (Or.inr ⟨I, rfl, en, _, h⟩)
  | mid I n =>
    have nb : n ≤ q.width := inv.boundC
    by_cases hn : n < q.width
    · rw [show (CPos.mid I n : CPos q).code = copyI q I ⟨n, hn⟩ ::
          (copies q I (n+1) ++ sigEI q I :: tailC q (I.val+1)) by
        simp only [CPos.code]; rw [copies_cons q I hn]; rfl, cursor_copy (i := copyI q I ⟨n, hn⟩) _ rfl] at h
      exact Or.inr (Or.inl (fire_step inv acc (.take (q.slot I) ⟨n, hn⟩) rfl h (.load _ _ _)))
    · rw [show (CPos.mid I n : CPos q).code = sigEI q I :: tailC q (I.val+1) by
        simp only [CPos.code]; rw [copies_end q I (by omega)]; rfl, cursor_emit (i := sigEI q I) _ rfl] at h
      exact Or.inr (Or.inl (fire_step inv acc (.sigE (q.slot I) _) rfl h (.bump _ _ 0 (fun e => nomatch e))))
  | loaded I k v =>
    rw [show (CPos.loaded I k v : CPos q).code = outI q I k v :: (CPos.mid I (k.val+1)).code from rfl,
      cursor_emit (i := outI q I k v) _ rfl] at h
    exact Or.inr (Or.inl (fire_step inv acc (.out I k) rfl h (.store _ _ _ _)))

/-! #### No deadlock -/

theorem uses_gap {S j a b : Nat} (hj : a % S = j) (lt : a < b) : uses S j a < uses S j b := by
  have := uses_mono S j (show a + 1 ≤ b by omega)
  have e : uses S j (a + 1) = uses S j a + 1 := by rw [← hj]; exact uses_succ_self S a
  omega

theorem uses_back {S j a b : Nat} (h : uses S j b < uses S j a) : b < a := by
  by_contra g
  have := uses_mono S j (show a ≤ b by omega)
  omega

/-- The producer's disabled wait needs the consumer still before the slot's last use. -/
theorem stuckP_info {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} {I : Fin q.items}
    (inv : At q env s c (.start I.val) pC last)
    (off : flag (uses q.stages (q.slot I).val pC.item) ≠ ((uses q.stages (q.slot I).val I.val) % 2 + 1) % 2) :
    uses q.stages (q.slot I).val I.val = uses q.stages (q.slot I).val pC.item + 1 := by
  obtain ⟨counts, pmid, _⟩ := inv.slots (q.slot I)
  have pm : kindOf (last (q.slot I)) ≠ .prod := (PMid_off cur_none_ne).mp pmid
  generalize kindOf (last (q.slot I)) = kd at counts pm
  cases kd with
  | fresh => exact absurd (enabledE counts (Or.inl rfl)) off
  | acked => exact absurd (enabledE counts (Or.inr rfl)) off
  | prod => exact absurd rfl pm
  | filled => exact counts
  | cons => exact counts

theorem stuckC_info {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q}
    {last : Fin q.stages → Option (Ev q)} {I : Fin q.items}
    (inv : At q env s c pP (.start I.val) last) (hP : pP.cur = none)
    (off : flag (uses q.stages (q.slot I).val pP.item) ≠ (uses q.stages (q.slot I).val I.val) % 2) :
    uses q.stages (q.slot I).val I.val = uses q.stages (q.slot I).val pP.item := by
  obtain ⟨counts, pmid, cmid⟩ := inv.slots (q.slot I)
  have pm : kindOf (last (q.slot I)) ≠ .prod := (PMid_off (by rw [hP]; exact cur_none_ne)).mp pmid
  have cm : kindOf (last (q.slot I)) ≠ .cons := (CMid_off cur_none_ne).mp cmid
  generalize kindOf (last (q.slot I)) = kd at counts pm cm
  cases kd with
  | fresh => exact counts.2.trans counts.1.symm
  | acked => exact counts.1
  | prod => exact absurd rfl pm
  | filled => exact absurd (enabledF counts) off
  | cons => exact absurd rfl cm

theorem progress {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    (bits : q.UsesEpochBit) :
    (c.pc q.producer = none ∧ pP = .start q.items ∧ c.pc q.consumer = none ∧ pC = .start q.items) ∨
    ∃ ch c', step (launch env q.body) c ch c' := by
  rcases moveP inv acc bits with ⟨dP, rfl⟩ | sP | ⟨I, rfl, offP, kP, hP⟩
  · rcases moveC inv acc bits with ⟨dC, rfl⟩ | sC | ⟨J, rfl, offC, kC, hC⟩
    · exact Or.inl ⟨dP, rfl, dC, rfl⟩
    · exact Or.inr ⟨_, sC⟩
    · exfalso
      have e := stuckC_info inv rfl offC
      have := uses_gap (S := q.stages) (j := (q.slot J).val) rfl J.isLt
      simp only [PPos.item] at e
      omega
  · exact Or.inr ⟨_, sP⟩
  · rcases moveC inv acc bits with ⟨dC, rfl⟩ | sC | ⟨J, rfl, offC, kC, hC⟩
    · exfalso
      have e := stuckP_info inv offP
      have := uses_mono q.stages (q.slot I).val (show I.val + 1 ≤ q.items from I.isLt)
      have e2 := uses_next_same q I
      simp only [CPos.item] at e
      omega
    · exact Or.inr ⟨_, sC⟩
    · exfalso
      have e := stuckP_info inv offP
      have e' := stuckC_info inv rfl offC
      simp only [CPos.item, PPos.item] at e e'
      have lt : J.val < I.val := uses_back (show uses q.stages (q.slot I).val J.val <
        uses q.stages (q.slot I).val I.val by omega)
      have := uses_gap (S := q.stages) (j := (q.slot J).val) rfl lt
      omega

/-! #### Completion -/

theorem complete_of {c : Config (List Instr)} (pend : c.pending = [])
    (idle : ∀ x, c.pc x = none) : Complete c :=
  ⟨idle, by rw [pend]; simp⟩

theorem completes_from {env : Launch Q} {s : DistState} (acc : q.AccessibleIn env.symm)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    ∀ (n : Nat) (c : Config (List Instr)) (pP : PPos q) (pC : CPos q) (last : Fin q.stages → Option (Ev q)),
      measure q c pP pC < n → At q env s c pP pC last →
      ∃ sched f, Run (launch env q.body) c sched f ∧ Complete f := by
  intro n
  induction n with
  | zero => intro _ _ _ _ h; exact absurd h (Nat.not_lt_zero _)
  | succ n ih =>
    intro c pP pC last hm inv
    rcases progress inv acc bits with ⟨dP, _, dC, _⟩ | ⟨ch, c', st⟩
    · refine ⟨[], c, .nil _, complete_of inv.pending fun x => ?_⟩
      by_cases hP : x = q.producer
      · rw [hP]; exact dP
      by_cases hC : x = q.consumer
      · rw [hC]; exact dC
      exact inv.idle x hP hC
    · obtain ⟨pP', pC', last', inv', lt⟩ := step_at inv reuse bits st
      obtain ⟨sched, f, run, done⟩ := ih c' pP' pC' last' (by omega) inv'
      exact ⟨ch :: sched, f, .cons st run, done⟩

/-- A complete configuration holds the reference memory. -/
theorem final_mem {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (done : Complete c) :
    c.mem = q.sequential env.cells s := by
  have endP : pP = .start q.items := by
    have h : (nextAction q.producer id pP.code).cursor = none := by
      rcases inv.pcP with h | h
      · rw [done.1] at h; cases h
      · rw [← h]; exact done.1 _
    cases pP with
    | start i =>
      have bd : i ≤ q.items := inv.boundP
      by_cases hi : i < q.items
      · obtain ⟨I, rfl⟩ : ∃ I : Fin q.items, I.val = i := ⟨⟨i, hi⟩, rfl⟩
        cases hw : q.waitEmpty I with
        | true => rw [show (PPos.start I.val : PPos q).code = _ from startP_wait q hw] at h; cases h
        | false =>
          rw [show (PPos.start I.val : PPos q).code = _ from startP_nowait q hw] at h
          simp only [PPos.code] at h
          rcases hst : stores q I 0 with _ | ⟨_ | _, _⟩ <;> rw [hst] at h <;> cases h
      · rw [show i = q.items by omega]
    | mid I n =>
      simp only [PPos.code] at h
      rcases hst : stores q I n with _ | ⟨_ | _, _⟩ <;> rw [hst] at h <;> cases h
  have endC : pC = .start q.items := by
    have h : (nextAction q.consumer id pC.code).cursor = none := by
      rcases inv.pcC with h | h
      · rw [done.1] at h; cases h
      · rw [← h]; exact done.1 _
    cases pC with
    | start i =>
      have bd : i ≤ q.items := inv.boundC
      by_cases hi : i < q.items
      · obtain ⟨I, rfl⟩ : ∃ I : Fin q.items, I.val = i := ⟨⟨i, hi⟩, rfl⟩
        rw [show (CPos.start I.val : CPos q).code = waitFI q I :: (CPos.mid I 0).code from
          startC_code q I] at h
        cases h
      · rw [show i = q.items by omega]
    | mid I n =>
      simp only [CPos.code] at h
      rcases hst : copies q I n with _ | ⟨_ | _, _⟩ <;> rw [hst] at h <;> cases h
    | loaded I k v => cases h
  subst endP endC
  rw [inv.memv, sequential_split]
  rfl

/-! #### Safety -/

theorem no_fault {env : Launch Q} {s : DistState} {c : Config (List Instr)} {pP : PPos q} {pC : CPos q}
    {last : Fin q.stages → Option (Ev q)} (inv : At q env s c pP pC last) (acc : q.AccessibleIn env.symm)
    (bits : q.UsesEpochBit) : ¬ Fault (launch env q.body) c := by
  rintro (⟨a, cur, hcur, nostep, blk⟩ | ⟨o, ho, _⟩)
  · by_cases hP : a = q.producer
    · subst hP
      rcases moveP inv acc bits with ⟨d, _⟩ | ⟨c', st⟩ | ⟨I, _, off, k, hk⟩
      · rw [d] at hcur; cases hcur
      · exact nostep ⟨c', st⟩
      · rw [hk] at hcur; cases hcur
        exact blk ⟨fun y hy => by rw [List.mem_singleton.mp hy]; exact within_self _,
          blocked (e := .waitE (q.slot I) _) inv acc rfl (inv.emptyv (q.slot I))
            (fun e => off (by rw [e, bit_eq bits I]))⟩
    by_cases hC : a = q.consumer
    · subst hC
      rcases moveC inv acc bits with ⟨d, _⟩ | ⟨c', st⟩ | ⟨I, _, off, k, hk⟩
      · rw [d] at hcur; cases hcur
      · exact nostep ⟨c', st⟩
      · rw [hk] at hcur; cases hcur
        exact blk ⟨fun y hy => by rw [List.mem_singleton.mp hy]; exact within_self _,
          blocked (e := .waitF (q.slot I) _) inv acc rfl (inv.fullv (q.slot I))
            (fun e => off (by rw [e, bit_eq bits I]))⟩
    · rw [inv.idle a hP hC] at hcur; cases hcur
  · rw [inv.pending] at ho; cases ho

theorem drf_of {env : Launch Q} {s : DistState} (init : q.Initialized s) (reuse : q.WaitsOnReuse)
    (bits : q.UsesEpochBit) : DRF (launch env q.body) s := by
  intro sched final run
  obtain ⟨pP, pC, last, inv⟩ := run_at (init_at q env s init) reuse bits run
  rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, _, _, nhb⟩
  exact nhb (inv.hist.ordered lt hx hy ax ay)

end Proof

/-- Signed (#61, owner list 63 item 3, 2026-12-21; FrozenStatements row 459).
S6.2. The producer releases full after writing the slot;
the consumer releases empty after copying it. The second handshake orders the
previous read before the next overwrite, including across a parity wrap.
Proved for every realization of the body: race-free, fault-free, every
complete run ends in `sequential`, and some race-free run completes.
The result holds on the hand-written ring model `RingQueue`; the lowering from
TileLang source (`T.Pipelined`, `T.ws`) to the ring model is not proved. -/
theorem ringQueue_correct (q : RingQueue) (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (code : Realizes l q.body) (accessible : q.AccessibleIn l.symm)
    (init : q.Initialized s) (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    Outcome l s (fun final => final = q.sequential l.cells s) := by
  have drf : DRF (launch l q.body) s := Proof.drf_of init reuse bits
  refine Transfer.outcome sound code drf (fun sched f run => ?_) (fun sched f run done => ?_) ?_
  · obtain ⟨pP, pC, last, inv⟩ := Proof.run_at (Proof.init_at q l s init) reuse bits run
    exact Proof.no_fault inv accessible bits
  · obtain ⟨pP, pC, last, inv⟩ := Proof.run_at (Proof.init_at q l s init) reuse bits run
    exact Proof.final_mem inv done
  · obtain ⟨sched, f, run, done⟩ := Proof.completes_from accessible reuse bits _ _ _ _ _
      (Nat.lt_succ_self _) (Proof.init_at q l s init)
    exact ⟨sched, f, run, done, drf sched f run⟩

#axiomsClean ringQueue_correct

end RingQueue

end VeriTile.Dist.Protocol
