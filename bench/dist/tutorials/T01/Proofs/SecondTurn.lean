import bench.dist.tutorials.T01.Proofs.SourceProgress
import bench.dist.tutorials.T01.Proofs.Retirement
import bench.dist.tutorials.T01.Proofs.AppendixProjection

/-! Second-turn source progress for fixed T01. Start with the admitted 64
host signal words. During the 27-choice EQ prefix, PE1/PID16 parks on
slot four and PE0/PID4 fires its source wait for zero. The latter event is
compared with the system-scoped Appendix A event by preserving its original
rank, region, compare, value and scope and placing it on the scheduled slot.

This prefix uses the physical cell writer, two ranks, 20 CTAs per rank and
the checked algorithm-real payload view. It leaves the consumer waiting
and proves no assertion about all prefixes or completed executions. -/
namespace VeriTile.Bench.T01.Fixed.SecondTurn
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution SourceProgress Generations ConsumerOutput HostSignals Retirement
open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private enterDist prepareIn blockAgree_empty_of_sameLocal from VeriTile.Staging.Dist.TritonDistProgram
open private appendOne from bench.dist.tutorials.T01.Proofs.HandoffExecution
set_option maxRecDepth 75000
set_option maxHeartbeats 1300000

def producer4 := ctaAgent (0,4)
def peerWord := signal 1 4
private noncomputable abbrev l := hostLaunch .eq physicalWriter
private abbrev args := launchArgs .eq 2 0 4
private noncomputable def entryCut := ((body 2 0).start.prepare args (hostState.view producer4)).get (by rfl')
noncomputable def entryState := entryCut.evaluated.state
private noncomputable def entryGroup := entryCut.next.get (by rfl')
/-- The suspension in the actual PE0/PID4 quotation, closed over its source
cursor. The scheduler returns the observed memory word to this precise point. -/
noncomputable def producerContinue := entryGroup.2.resume entryGroup.1
private def wait4 := waitAt .eq 1 8

private theorem sourceNext (s : Config Cursor) (geo : s.mem.numRanks=2)
    (same : DistState.SameLocal producer4 hostState s.mem) :
    (l.program producer4).next (body 2 0).start s.mem = .emitGroup wait4 [] producerContinue := by
  let b := body 2 0
  have base : b.start.prepare args (hostState.view producer4) = some entryCut := by rfl'
  have g : entryCut.next = some entryGroup := by rfl'
  have empty := prologue_empty entryCut.evaluated.code (by rfl')
  have resolver : args.ByteRangeRespects ∅ := by intro _ _ _ _ _ _; rfl
  obtain ⟨t,ht,hn,_,_⟩ := Cursor.prepare_frame resolver base (show b.start.enter _=some _ by rfl)
    (blockAgree_empty_of_sameLocal same) (by rw [empty])
  have hp : prepareIn args b.start s.mem = some t := by
    simpa [prepareIn,geo,args,launchArgs] using ht
  have prog : l.program producer4 = agentProgram args := rfl
  rw [prog]
  change (agentProgram args).next b.start s.mem = _
  simp only [agentProgram,hp,Option.bind_some,hn,g]
  rfl'

private theorem segmentFrame {s p : Config Cursor}
    (here : s.pc producer4 = some (.ready (body 2 0).start))
    (geo : s.mem.numRanks=2) (same : DistState.SameLocal producer4 hostState s.mem)
    (entry : step l s (.agent producer4) p) :
    p.mem.numRanks = 2 ∧ BlockAgree ∅ entryState (p.mem.view producer4) := by
  let b := body 2 0
  have base : b.start.prepare args (hostState.view producer4) = some entryCut := by rfl'
  have empty := prologue_empty entryCut.evaluated.code (by rfl')
  have resolver : args.ByteRangeRespects ∅ := by intro _ _ _ _ _ _; rfl
  obtain ⟨t,ht,_,_,agree⟩ := Cursor.prepare_frame resolver base (show b.start.enter _=some _ by rfl)
    (blockAgree_empty_of_sameLocal same) (by rw [empty])
  have hp : prepareIn args b.start s.mem = some t := by
    simpa [prepareIn,geo,args,launchArgs] using ht
  have started : enterDist args b.start s.mem=some s.mem := rfl
  have runs := Cursor.prepare_code_runs ht (show b.start.enter _=some _ by rfl)
  let image := s.mem.setView producer4 t.evaluated.state
  let projected := Segment.ofStmts producer4 t.evaluated.code
  have prog : l.program producer4 = agentProgram args := rfl
  have eqrun : ((l.program producer4).segment b.start).run s.mem = projected.run s.mem := by
    rw [prog]
    simp [agentProgram,hp,started,projected]
    rfl
  have actual : ((l.program producer4).segment b.start).run s.mem = some image := by
    rw [eqrun]
    change (stepStmts _ _).map _ = _
    rw [runs]; rfl
  have hview := DistState.view_setView_after_stepStmts (c := ⟨0,[4]⟩) (a:=producer4) rfl _ _ runs
  cases entry with
  | segment pc _ seg _ applied =>
    rw [here] at pc; cases pc
    subst_vars
    rw [actual] at applied; cases applied
    exact ⟨geo, hview.symm ▸ agree⟩
  | fire atWait _ _ => rw [here] at atWait; cases atWait

private theorem fold_other (xs : List (TileIndex [128])) (dst read : RegionName) (ne : read ≠ dst)
    (at_ : Nat) (s : BlockState) :
    (xs.foldl (fun (z : BlockState) (j : TileIndex [128]) =>
      z.writeMemTyped .real dst j.1.val (some (11 : ℝ))) s).mem read at_ = s.mem read at_ := by
  induction xs generalizing s with
  | nil => rfl
  | cons h t ih =>
    rw [List.foldl_cons,ih]
    simp [BlockState.writeMemTyped,BlockState.writeMemAs,ne]

open private readback from bench.dist.tutorials.T01.Proofs.Output
namespace ProducerFrame
open FirstHandoff HandoffExecution
open private loaded afterStore remote from bench.dist.tutorials.T01.Proofs.FirstHandoff
open private notify_frame from bench.dist.tutorials.T01.Proofs.HandoffExecution
theorem input (k : Nat) : (afterRelease physicalWriter).mem.cell ⟨.global 0,"input",k⟩ = .real 11 := by
  let a : Addr := ⟨.global 0,"input",k⟩
  change (physicalWriter.put prePublishMemory Execution.peerSignal (.of .nat 1)).cell a = _
  have outside : a ≠ peerSignal := by intro h; have q := congrArg Addr.space h; cases q
  rw [physicalWriter.read_other _ _ _ _ outside,notify_frame]
  have addr : ViewName.address producer0 "input" k = a := by rfl'
  rw [←addr]
  change ((producerWaitMemory .eq).setView (.cta ⟨0,[0]⟩) afterStore).cell _ = _
  apply Eq.trans (readback (producerWaitMemory .eq) ⟨0,[0]⟩ afterStore "input" k)
  unfold afterStore
  rw [fold_other _ remote "input" (by decide)]
  rfl'
end ProducerFrame

namespace ConsumerFrame
open private loaded afterStore inputState from bench.dist.tutorials.T01.Proofs.ConsumerOutput
open private loadOp preread beforeLoadMem load_eq from bench.dist.tutorials.T01.Proofs.ConsumerOutput

private theorem noWrite : loaded.mem = ((HandoffExecution.afterRelease physicalWriter).mem.view consumer0).mem := by
  have loadStep : stepStmt (.assign .real [128] "data" loadOp) preread = some loaded := by
    rw [stepStmt]; rfl'
  rw [stepStmt,load_eq] at loadStep
  exact (congrArg BlockState.mem (Option.some.inj loadStep)).symm.trans beforeLoadMem

private abbrev remoteInput := ViewName.ofSpace consumer0 (.global 0) "input"
private theorem remoteAddr (k : Nat) : ViewName.address consumer0 remoteInput k = ⟨.global 0,"input",k⟩ :=
  ViewName.address_name consumer0 ⟨.global 0,"input",k⟩ (by rfl)
private theorem after (k : Nat) : afterStore.mem remoteInput k = loaded.mem remoteInput k :=
  fold_other _ "output" remoteInput (by decide) k loaded
theorem input (k : Nat) : outputMemory.cell ⟨.global 0,"input",k⟩ = .real 11 := calc
    _ = afterStore.mem remoteInput k :=
      (congrArg outputMemory.cell (remoteAddr k).symm).trans
        (readback consumerMemory ⟨1,[16]⟩ afterStore remoteInput k)
    _ = loaded.mem remoteInput k := after k
    _ = ((HandoffExecution.afterRelease physicalWriter).mem.view consumer0).mem remoteInput k :=
      congrFun (congrFun noWrite _) _
    _ = (HandoffExecution.afterRelease physicalWriter).mem.cell ⟨.global 0,"input",k⟩ :=
      congrArg (HandoffExecution.afterRelease physicalWriter).mem.cell (remoteAddr k)
    _ = _ := ProducerFrame.input k
end ConsumerFrame
private theorem pin {s p : Config Cursor} {k} (here : s.pc producer4 = some (.ready (body 2 0).start))
    (geo : s.mem.numRanks=2) (same : DistState.SameLocal producer4 hostState s.mem)
    (entry : step l s (.agent producer4) p) (parked : p.pc producer4 = some (.waiting wait4 [] k)) :
    k = producerContinue := by
  cases entry with
  | segment pc _ _ _ _ =>
    rw [here] at pc; cases pc
    change Function.update s.pc producer4 ((l.program producer4).next (body 2 0).start s.mem).cursor producer4 = _ at parked
    rw [Function.update_self,sourceNext s geo same] at parked
    cases parked; rfl
  | fire atWait _ _ => rw [here] at atWait; cases atWait

open VeriTile.Tests
/-- Instantiate the hand trace's single signal with the physical item slot
and the source PID that owns that item. The original rank, region,
comparison, threshold and mode survive the translation. -/
def placedWait (prod : Bool) (item : Fin inputItems) (obs : Agent × Event) : Option (Agent × Event) := do
  let .cta c := obs.1 | none
  guard (obs.1 = (if prod then Tutorial01.producer else Tutorial01.consumer))
  let .wait (.word p) cmp n mode := obs.2 | none
  guard (p = Tutorial01.signal)
  return (.cta ⟨c.rank,[Iteration.owner prod item]⟩,
    .wait (.word {p with offset := slot item}) cmp n mode)

def handWait (prod : Bool) (item : Fin inputItems) := do
  let script : List Emission := if prod then Tutorial01.produce .eq (fun _ => .of .nat 0) (generation item)
    else Tutorial01.consume .eq (generation item)
  let x ← (ScopeCheckTutorial01.variant .sys .sys (script.map fun (e : Emission) => (e.actor,e.event))).head?
  placedWait prod item x

/-- Any valid item specializes the hand model's physical signal with the
source's producer/consumer PID, slot and generation. Scope, compare and
threshold are taken from the hand event. -/
theorem hand_geometry (prod : Bool) (i : Fin inputItems) :
    handWait prod i = some (.cta (Iteration.actor prod (if prod then 0 else 1) i),
      firstWait .eq 1 (slot i) (if prod then emptyWord i else fullWord i)) := by
  cases prod <;> rfl'

def item4 : Fin inputItems := ⟨4,by decide⟩

theorem item_four_geometry :
    initialTurn 0 4 = (1,8) ∧
    handWait Bool.true item4 = some (producer4,firstWait .eq 1 4 0) ∧
    handWait Bool.false item4 = some (consumer0,firstWait .eq 1 4 1) ∧
    entryCut.evaluated.state.regs .int [] "i" = some (Tile.scalar 4) ∧
    entryCut.evaluated.state.regs .int [] "queue_offset" = some (Tile.scalar 4) ∧
    entryCut.evaluated.state.regs .int [] "queue_repeat" = some (Tile.scalar 0) := by
  refine ⟨rfl,?_,?_,?_,?_,?_⟩ <;> rfl'

def schedule : Schedule := firstRoundSchedule ++ [.agent consumer0,.agent producer4,.agent producer4]

/-- PE1's second projected EQ1 and PE0's first EQ0 on slot four come
from the admitted fixed two-rank host and coexist on the same 27-choice
execution. Its last issued event agrees with the physical placement of
Appendix A's producer event and the concrete source continuation gets zero. -/
theorem admitted_firing :
    ∃ (typed : DistState) (before last : Config Cursor) (consumerContinue : List (Option MemCell) → Cursor),
      install hostWords rawHost = .ok typed ∧
      Run l (l.initial (Output.algorithmState typed)) (firstRoundSchedule ++ [.agent consumer0]) before ∧
      (¬ ∃ t, step l before (.agent consumer0) t) ∧
      Run l (l.initial (Output.algorithmState typed)) schedule last ∧
      last.pc producer4 = some (.ready (producerContinue [some (.of .nat 0)])) ∧
      last.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 4 1,.noValue⟩ [] consumerContinue) ∧
      last.trace = firstRoundTrace ++ [(producer4,firstWait .eq 1 4 0)] ∧
      last.trace.getLast? = handWait Bool.true item4 ∧
      (last.mem.cell peerWord).readAs .nat = some 0 ∧
      (∀ p, last.mem.cell p = before.mem.cell p) ∧
      last.mem.numRanks=2 ∧ BlockAgree ∅ entryState (last.mem.view producer4) ∧
      (∀ j : Fin 128, last.mem.cell ⟨.global 0,"input",512+j.val⟩ = .real 11) ∧
      (∀ j : Fin 128, Output.fp32At? last.mem ⟨.global 1,"output",j.val⟩ =
        some (typed.cell ⟨.global 0,"input",j.val⟩)) ∧
      Run l before [.agent producer4,.agent producer4] last ∧
      before.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 4 1,.noValue⟩ [] consumerContinue) := by
  obtain ⟨s,ck,run,trace,consumer,_,zero,no,outside,out⟩ := second_wait_framed
  have fresh : .agent producer4 ∉ (firstRoundSchedule ++ [.agent consumer0]) := by
    change .agent (.cta ⟨0,[4]⟩) ∉ (List.replicate 12 (.agent producer0) ++ List.replicate 12 (.agent consumer0) ++ [.agent consumer0] : Schedule)
    simp [producer0,consumer0]
  obtain ⟨p,k,ent,here,hist,_,frame,keep⟩ := fresh_can_park .eq (w := physicalWriter) rfl run 0 4 fresh
  obtain ⟨pc,geo,ctx⟩ := unscheduled (w := physicalWriter) rfl producer4 run fresh
  have same : DistState.SameLocal producer4 hostState s.mem := by
    change { hostState.block 0 [4] with mem := (s.mem.block 0 [4]).mem } = s.mem.block 0 [4]
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs ctx) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef ctx) _) _
      | exact congrFun (congrArg AgentContext.numPids ctx) _
  have kEq := pin (s:=s) (p:=p) (pc.symm.trans (by rfl')) (geo.symm.trans rfl) same ent here
  have layout := segmentFrame (s:=s) (p:=p) (pc.symm.trans (by rfl')) (geo.symm.trans rfl) same ent
  subst k
  have pt : p.trace = firstRoundTrace := by
    change p.history.filterMap _ = _; rw [hist,List.filterMap_append]; simpa [Occurrence.event?] using trace
  have word : (p.mem.cell (signal 1 (position 8))).readAs .nat = some (threshold 8) := by rw [frame]; exact zero
  have free : ¬ InFlight p.trace (signal 1 (position 8)) := by
    rw [pt]; rintro ⟨t,positive,_⟩
    have none_ : t.pending firstRoundTrace = 0 := by rfl'
    omega
  let last := resumed p producer4 wait4 producerContinue 0
  have fire : step l p (.agent producer4) last := fire_word .eq physicalWriter p 1 8 word free _ here
  have tr : last.trace = firstRoundTrace ++ [(producer4,firstWait .eq 1 4 0)] := by
    change (p.history ++ [_]).filterMap _ = _; rw [List.filterMap_append]; change p.trace ++ [_] = _; rw [pt]; rfl
  refine ⟨typedFixture,s,last,ck,installsPhysicalWords,run,no,?_,?_,?_,tr,?_,?_,frame,layout.1,layout.2,?_,?_,.cons ent (.cons fire (.nil _)),consumer⟩
  · simpa only [schedule,List.append_assoc,List.cons_append,List.nil_append] using appendOne (appendOne run ent) fire
  · simp [last,resumed]
  · have away : consumer0 ≠ producer4 := by decide
    simpa only [last,resumed,Function.update_of_ne away] using (keep consumer0 away).trans consumer
  · rw [tr,List.getLast?_append,item_four_geometry.2.1]; rfl
  · change (p.mem.cell peerWord).readAs .nat = _; rw [frame]; exact zero
  · intro j
    exact (frame _).trans ((outside _ (by decide +revert)).trans (ConsumerFrame.input (512+j.val)))
  · intro j; change Output.fp32At? p.mem _ = _; simpa only [Output.fp32At?,frame] using out j

#axiomsClean hand_geometry
#axiomsClean item_four_geometry
#axiomsClean admitted_firing
#print_trust_assumptions admitted_firing
end VeriTile.Bench.T01.Fixed.SecondTurn
