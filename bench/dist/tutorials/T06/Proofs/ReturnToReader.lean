import bench.dist.tutorials.T06.Proofs.FinalSchedule
import bench.dist.tutorials.T06.Proofs.BarrierOrder
import VeriTile.Dist.CurrentStreamOrder.Source

namespace VeriTile.Bench.T06.ReturnToReader
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open WorldBarrier
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

abbrev barrierProxy := WorldBarrier.proxy 3
abbrev reader := FinalSchedule.actor

def marker : Addr := ⟨.global 3,"T06.final.stream",0⟩
def book : CurrentStreamOrder.Bookkeeping := ⟨marker,{p | p.region ≠ marker.region},[barrierProxy]⟩
def release : Emission := ⟨barrierProxy,book.release,.noValue⟩
def acquire : Emission := ⟨reader,book.acquire,.noValue⟩

/-- The final reader reuses the physical PE3 CTA zero. Its first program
counter issues K12, its second parks at the stream start marker, and its
third executes the quoted payload. The PE3 barrier proxy publishes its
same-rank completion marker only after the four-rank GE4. -/
def launch (tma : Bool) (w : CellWrites) : Launch Nat :=
  let l := WorldBarrier.launch Bool.true w
  {l with program := fun a => ⟨
    fun pc => if a = reader ∧ pc = 2 then FinalSchedule.segment tma else (l.program a).segment pc,
    fun pc m => if a = reader ∧ pc = 1 then .emitGroup acquire [] (fun _ => 2)
      else if a = barrierProxy ∧ pc = 6 then .emitGroup release [] (fun _ => 7)
      else (l.program a).next pc m⟩}

private def mapped (a : Agent) : Option (Cursor Nat) → Option (Cursor Nat)
  | some pc => some pc
  | none => if a = reader then some (.waiting acquire [] (fun _ => 2))
    else if a = barrierProxy then some (.waiting release [] (fun _ => 7)) else none

private def embed (s : Config Nat) : Config Nat :=
  {s with pc := fun a => mapped a (s.pc a)}

private theorem initial (tma w init) :
    (launch tma w).initial init = embed ((WorldBarrier.launch Bool.true w).initial init) := by
  apply congrArg (Config.mk _)
  funext a
  by_cases actor : a = reader
  · subst a; rfl'
  by_cases proxy : a = barrierProxy
  · subst a; rfl'
  simp [Launch.initial,mapped,WorldBarrier.launch,launch,actor,proxy]
  split <;> rfl

private theorem bound {w : CellWrites} {init : DistState} {cs f a pc}
    (run : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs f)
    (start : (WorldBarrier.launch Bool.true w).start a = some 0)
    (ready : f.pc a = some (.ready pc)) : pc ≤ (events Bool.true a).length := by
  have go {s t : Config Nat} {sched} (rest : Run (WorldBarrier.launch Bool.true w) s sched t)
      (p : Position (events Bool.true a) a (programEvents s.history a) (s.pc a)) :
      Position (events Bool.true a) a (programEvents t.history a) (t.pc a) := by
    induction rest with
    | nil => exact p
    | cons one _ ih => exact ih (keepPosition p one)
  have p := go run (by simp [Launch.initial,start,Position,programEvents])
  rw [ready] at p
  exact p.1

private theorem group {tma w s a xs final vs}
    (g : FireGroup (WorldBarrier.launch Bool.true w) a s xs final vs) :
    FireGroup (launch tma w) a s xs final vs := by
  induction g with
  | nil => exact .nil _
  | cons access free ordered one _ ih =>
    apply FireGroup.cons (l := launch tma w) access free ordered _ ih
    cases one <;> constructor <;> assumption

private theorem update_pc (pc : Agent → Option (Cursor Nat)) (a : Agent) (next : Option (Cursor Nat)) :
    Function.update (fun b => mapped b (pc b)) a (mapped a next) =
      fun b => mapped b (Function.update pc a next b) := by
  funext b; by_cases eq : b = a
  · subst b; simp
  · simp [eq]

private theorem next_pc (tma : Bool) (w : CellWrites) (mem : DistState) (a : Agent)
    (pc : Nat) (br : a = reader → pc ≤ 1) (bp : a = barrierProxy → pc ≤ 6) :
    ((launch tma w).program a |>.next pc mem).cursor =
      mapped a (((WorldBarrier.launch Bool.true w).program a).next pc mem).cursor := by
  by_cases hr : a = reader
  · subst a
    have lim := br rfl; interval_cases pc <;> rfl'
  by_cases hp : a = barrierProxy
  · subst a
    have lim := bp rfl; interval_cases pc <;> rfl'
  simp only [launch,hr,hp,false_and,if_false]
  cases ((WorldBarrier.launch Bool.true w).program a).next pc mem <;> simp [Next.cursor,mapped,hr,hp]

private theorem replay_step (tma : Bool) {w : CellWrites} {init : DistState} {cs s t ch}
    (before : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (one : step (WorldBarrier.launch Bool.true w) s ch t) :
    step (launch tma w) (embed s) ch (embed t) := by
  cases one with
  | @segment a pc seg mem atPC code own access ran =>
    have br : a = reader → pc ≤ 1 := by rintro rfl; exact bound before (by rfl') atPC
    have bp : a = barrierProxy → pc ≤ 6 := by rintro rfl; exact bound before (by rfl') atPC
    have same : seg = ((launch tma w).program a).segment pc := by
      simpa [launch,show ¬(a=reader ∧ pc=2) by rintro ⟨eq,rfl⟩; have := br eq; omega] using code
    have atE : (embed s).pc a = some (.ready pc) := by simp [embed,atPC,mapped]
    have out := @step.segment _ (launch tma w) (embed s) a pc seg mem atE same own access ran
    convert out using 1
    exact congrArg (Config.mk _) ((update_pc ..).symm.trans
      (congrArg (Function.update _ a) (next_pc tma w s.mem a pc br bp).symm))
  | @fire a h xs k m vs atPC own g =>
    have atE : (embed s).pc a = some (.waiting h xs k) := by simp [embed,atPC,mapped]
    have out := @step.fire _ (launch tma w) (embed s) a h xs k m vs atE own (group g)
    convert out using 1
    exact congrArg (Config.mk _) (update_pc _ a (some (.ready (k vs)))).symm
  | @deliver pre post o b old os completion cnt ord ds acc free =>
    exact step.deliver os completion cnt ord ds acc free

theorem phase_prefix (tma : Bool) {w : CellWrites} {init : DistState} {sched s}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) sched s) :
    Run (launch tma w) ((launch tma w).initial init) sched (embed s) := by
  have go {u v : Config Nat} {cs ss}
      (before : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs u)
      (rest : Run (WorldBarrier.launch Bool.true w) u ss v) : Run (launch tma w) (embed u) ss (embed v) := by
    induction rest generalizing cs with
    | nil => exact .nil _
    | cons one _ ih => exact .cons (replay_step tma before one) (ih (appendRun before (.cons one (.nil _))))
  rw [initial]; exact go (.nil _) phase

#axiomsClean phase_prefix

open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns
open private issued_once from bench.dist.tutorials.T06.Proofs.RaceFree
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private clear from bench.dist.tutorials.T06.Proofs.BarrierSweep

/-- Once one proxy has returned, all four issued puts have delivered.
This conclusion does not require another proxy or CTA to have finished. -/
theorem drained {w : CellWrites} {init : DistState} {cs s} {r : Fin 4} {i : Nat}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (returned : s.history[i]? = some (Occurrence.issued (proxy r) ⟨proxy r,waitAll,.noValue⟩)) :
    s.pending = [] ∧ ∀ p, ¬ InFlight s.trace p := by
  have empty : s.pending = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro tok member
    obtain ⟨_,snap,_⟩ := everyPayload phase
    obtain ⟨k,tr,_⟩ := snap tok member
    obtain ⟨j,a,n,_,_,_,atj,_⟩ := ge4_deliveries phase r returned k
    have pos : 0 < s.trace.countP (fun x => decide (x.2 = .complete (transfer k))) :=
      List.countP_pos_iff.mpr ⟨(a,.complete (transfer k)),List.mem_filterMap.mpr
        ⟨_,List.mem_of_getElem? atj,rfl⟩,by simp⟩
    have extra : 0 < s.pending.countP (fun o => decide (o.transfer = transfer k)) :=
      List.countP_pos_iff.mpr ⟨tok,member,by simp [tr]⟩
    have limit := issued_once phase k
    change s.trace.countP (fun x => decide (x.2 = .initiate (transfer k))) ≤ 1 at limit
    have balance := runBalance phase (transfer k) (by simp [balanced,Launch.initial,Machine.trace])
    unfold balanced at balance
    omega
  exact ⟨empty,fun p => clear ⟨cs,phase⟩ empty p⟩

private def published (w : CellWrites) (s : Config Nat) : Config Nat := {s with
  mem := w.put s.mem marker (.of .nat 1)
  history := s.history ++ [.issued barrierProxy release]
  pc := Function.update s.pc barrierProxy (some (.ready 7))}

private def acquired (s : Config Nat) : Config Nat := {s with
  history := s.history ++ [.issued reader acquire]
  pc := Function.update s.pc reader (some (.ready 2))}

private theorem publish_step (tma : Bool) (w : CellWrites) (s : Config Nat)
    (ready : s.pc barrierProxy = some (.waiting release [] (fun _ => 7)))
    (zero : (s.mem.cell marker).readAs .nat = some 0)
    (free : ∀ p, ¬ InFlight s.trace p) :
    step (launch tma w) s (.agent barrierProxy) (published w s) := by
  apply step.fire (a := barrierProxy) (k := fun _ => 7) (values := [some (.of .nat 0)])
    (final := (published w s).toMachine) ready (by intro e h; simp at h; subst e; decide)
  apply FireGroup.cons
  · intro kind p mode h
    change (kind,p,mode) ∈ [(.update,marker,.atomic .gpu .release)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h
    exact ⟨trivial,Or.inl rfl⟩
  · exact fun _ p _ _ => free p
  · simp [PendingFence,release,CurrentStreamOrder.Bookkeeping.release]
  · exact Fire.bump barrierProxy ⟨.word marker,.add,1,.atomic .gpu .release⟩ 0 (fun _ => zero)
  · exact .nil _

private theorem await_step (tma : Bool) (w : CellWrites) (s : Config Nat)
    (ready : s.pc reader = some (.waiting acquire [] (fun _ => 2)))
    (one : (s.mem.cell marker).readAs .nat = some 1)
    (free : ∀ p, ¬ InFlight s.trace p) :
    step (launch tma w) s (.agent reader) (acquired s) := by
  apply step.fire (a := reader) (k := fun _ => 2) (values := [some (.of .nat 1)])
    (final := (acquired s).toMachine) ready (by intro e h; simp at h; subst e; decide)
  apply FireGroup.cons
  · intro kind p mode h
    change (kind,p,mode) ∈ [(.load,marker,.atomic .gpu .acquire)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h
    exact ⟨trivial,Or.inl rfl⟩
  · exact fun _ p _ _ => free p
  · simp [PendingFence,acquire,CurrentStreamOrder.Bookkeeping.acquire]
  · exact Fire.wait reader (.word marker) .ge 1 (.atomic .gpu .acquire) 1 one (le_refl 1)
  · exact .nil _

private theorem still_free {h : History} {a : Agent} {x : Emission}
    (old : ∀ p, ¬ InFlight (h.filterMap Occurrence.event?) p)
    (ordinary : ∀ tr, (x.event ≠ Event.initiate tr) ∧ (x.event ≠ Event.complete tr)) :
    ∀ p, ¬ InFlight ((h ++ [Occurrence.issued a x]).filterMap Occurrence.event?) p := by
  rintro p ⟨tr,positive,mem⟩
  apply old p
  refine ⟨tr,?_,mem⟩
  simpa [Transfer.pending,List.countP_append,List.countP_cons,Occurrence.event?,ordinary] using positive

/-- Submit, fire and execute the final reader in the very same signed
launch and history. Other proxies and CTAs keep their current PCs. -/
theorem continue_cursors {w : CellWrites} {init : DistState} {cs s} {i : Nat} {v : Word} (tma : Bool)
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (returned : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    (pdone : s.pc barrierProxy = none) (rdone : s.pc reader = none)
    (zero : (init.cell marker).readAs .nat = some 0)
    (val : FinalSchedule.sourceAfterDelivery tma init = some v) :
    ∃ f, Run (launch tma w) ((launch tma w).initial init)
      (cs ++ [.agent barrierProxy,.agent reader,.agent reader]) f ∧
      f.history = s.history ++ [.issued barrierProxy release,.issued reader acquire,
        .segment reader FinalSchedule.reads FinalSchedule.writes] ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v ∧
      (∀ a, a ≠ barrierProxy → a ≠ reader → f.pc a = s.pc a) ∧
      f.pc barrierProxy = some (.ready 7) ∧ f.pc reader = none ∧ f.pending = [] := by
  have noflight := (drained (r := 3) phase returned).2
  obtain ⟨frame,_,_⟩ := everyPayload phase
  have mark := frame marker (by intro r; fin_cases r <;> decide)
  have book0 : ((embed s).mem.cell marker).readAs .nat = some 0 := by
    change (s.mem.cell marker).readAs .nat = _; rw [mark]; exact zero
  have one := publish_step tma w (embed s) (by simp [embed,pdone,mapped,show barrierProxy ≠ reader by decide]) book0 noflight
  let p := published w (embed s)
  have safe1 : ∀ addr, ¬ InFlight p.trace addr :=
    still_free noflight (by intros; constructor <;> intro eq <;> cases eq)
  have two := await_step tma w p (by simp [p,published,embed,rdone,mapped,show reader ≠ barrierProxy by decide])
    (by change ((w.put s.mem marker (.of .nat 1)).cell marker).readAs .nat = _; rw [w.read_same]; rfl) safe1
  let t := acquired p
  have safe2 : ∀ addr, ¬ InFlight t.trace addr :=
    still_free safe1 (by intros; constructor <;> intro eq <;> cases eq)
  obtain ⟨_,_,_,_,_,_,_,_,remote,_⟩ := ge4_deliveries phase 3 returned 1
  have own := frame pe3Local (by intro r; fin_cases r <;> decide)
  have seen : FinalSchedule.payload tma t.mem = some v := by
    unfold FinalSchedule.payload
    change (do let f ← FinalSchedule.execute tma (← readBF16 ((w.put s.mem marker (.of .nat 1)).cell pe3Remote))
                               (← readBF16 ((w.put s.mem marker (.of .nat 1)).cell pe3Local))
               (f.read "output" 0).read .bf16) = _
    rw [w.read_other _ _ _ _ (by decide : pe3Remote ≠ marker),w.read_other _ _ _ _ (by decide : pe3Local ≠ marker),own]
    change s.mem.cell pe3Remote = init.cell pe1Source at remote
    rw [remote]; exact val
  have three := FinalSchedule.step_at (l := launch tma w) (s := t) (pc := 2)
    (by simp [t,acquired]) (by rfl') (by rfl') (fun p _ => safe2 p) seen
  refine ⟨_,appendRun (phase_prefix tma phase) (.cons one (.cons two (.cons three (.nil _)))),?_,?_,?_⟩
  · simp [t,acquired,p,published,embed,List.append_assoc]
  · exact (congrArg readBF16 (DistState.cell_putCell ..)).trans (read_written_word _)
  · refine ⟨?_,?_,?_,?_⟩
    · intro a hp hr
      simp [t,acquired,p,published,embed,mapped,Function.update_of_ne,hp,hr]
      cases s.pc a <;> rfl
    · simp [t,acquired,p,published,show barrierProxy ≠ reader by decide]
    · simp
    · exact (drained (r := 3) phase returned).1

/-- Submit, fire and execute the final reader in the very same signed
launch and history. Other proxies and CTAs keep their current PCs. -/
theorem continue_on_return {w : CellWrites} {init : DistState} {cs s} {i : Nat} {v : Word} (tma : Bool)
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (returned : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    (pdone : s.pc barrierProxy = none) (rdone : s.pc reader = none)
    (zero : (init.cell marker).readAs .nat = some 0)
    (val : FinalSchedule.sourceAfterDelivery tma init = some v) :
    ∃ f, Run (launch tma w) ((launch tma w).initial init)
      (cs ++ [.agent barrierProxy,.agent reader,.agent reader]) f ∧
      f.history = s.history ++ [.issued barrierProxy release,.issued reader acquire,
        .segment reader FinalSchedule.reads FinalSchedule.writes] ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v ∧
      ∀ a, a ≠ barrierProxy → a ≠ reader → f.pc a = s.pc a := by
  obtain ⟨f,run,hist,value,other,_⟩ := continue_cursors tma phase returned pdone rdone zero val
  exact ⟨f,run,hist,value,other⟩

#axiomsClean drained
#axiomsClean continue_on_return


/-- The private release comes from the completed PE3 proxy, and its acquire
comes from the actual final CTA on that rank. Interpret the fixed current
stream submission order only under the registered B3(b) premise. -/
def streamUse : CurrentStreamOrder.Use :=
  ⟨⟨3,0⟩,⟨.rank 3,"T06:398",0⟩,⟨reader,"T06:405-406",0⟩,15,.queued ⟨3,0⟩ 16⟩

theorem marker_plan (reserved : Set Addr) (fresh : marker ∉ reserved)
    (order : Assumption.same_rank_current_stream_order streamUse) :
    CurrentStreamOrder.SourceHandoff streamUse {book with reserved := reserved}
      ⟨[(barrierProxy,release.event)],(reader,acquire.event)⟩ := by
  apply CurrentStreamOrder.SourceHandoff.pinned order
  exact ⟨rfl,fresh,by change [barrierProxy].Nodup; decide,by change [barrierProxy] ≠ []; decide,by intro a h; simp [book] at h; subst a; rfl⟩

open private historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private additive_here from bench.dist.tutorials.T06.Proofs.BarrierOrder
open private fields from bench.dist.tutorials.T06.Proofs.BarrierSweep

/-- The original delivery orders the publication on its destination cell, even if the extended history contains more steps after the publication. -/
theorem delivery_before_publication {w : CellWrites} {init : DistState} {cs s} {i : Nat}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (returned : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    (tma : Bool) {f : Config Nat} {rest : History}
    (history : f.history = s.history ++ .issued barrierProxy release :: rest) :
    ∃ j a n, f.history[j]? = some (.delivered a (transfer 1) n) ∧
      HB (launch tma w) f.history pe3Remote j s.history.length := by
  obtain ⟨j,a,n,t,lt,lt',oldPut,oldWait,_,_⟩ := ge4_deliveries phase 3 returned 1
  have ib := (List.getElem?_eq_some_iff.mp returned).1
  have atJ : f.history[j]? = some (.delivered a (transfer 1) n) := by
    rw [history,List.getElem?_append_left (lt.trans (lt'.trans ib))]; exact oldPut
  have atT : f.history[t]? = some (.issued barrierProxy ⟨barrierProxy,waitFor 1,.noValue⟩) := by
    rw [history,List.getElem?_append_left (lt'.trans ib)]; exact oldWait
  have rel : f.history[s.history.length]? = some (.issued barrierProxy release) := by simp [history]
  refine ⟨j,a,n,atJ,?_⟩
  have delivery : HB (launch tma w) f.history pe3Remote j t := by
    apply CountingEdge.hb
    refine ⟨a,.complete (transfer 1),barrierProxy,.delivered (issuer 1),1,.shmem .release,
      .ge,1,.shmem .acquire,lt,?_,(fields (1:Fin 4)).2.2.2,?_,Or.inl rfl,id,?_,⟨rfl,rfl,Or.inr rfl⟩⟩
    · rw [atJ]; rfl
    · rw [atT]; rfl
    · intro m x _ before seen
      rw [history,List.getElem?_append_left (before.trans (lt'.trans ib))] at seen
      exact additive_here (historyHere phase x (List.mem_of_getElem? seen)) 1
  have publish : DirectHB (launch tma w) f.history pe3Remote t s.history.length :=
    ⟨_,_,atT,rel,lt'.trans ib,Or.inl ⟨_,rfl,rfl⟩⟩
  exact delivery.tail publish

#axiomsClean delivery_before_publication

/-- In the combined execution's actual history, the PE1 delivery is
HB-before the PE3 reader segment, through the destination counting acquire
and the two matching same-rank stream occurrences. -/
theorem ordered_read {w : CellWrites} {init : DistState} {cs s} {i : Nat}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (returned : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    (tma : Bool) {f : Config Nat}
    (history : f.history = s.history ++ [.issued barrierProxy release,.issued reader acquire,
        .segment reader FinalSchedule.reads FinalSchedule.writes]) :
    ∃ j a n, f.history[j]? = some (.delivered a (transfer 1) n) ∧
      HB (launch tma w) f.history pe3Remote j (s.history.length+2) := by
  obtain ⟨j,a,n,atJ,throughPub⟩ := delivery_before_publication phase returned tma
    (rest := [.issued reader acquire,.segment reader FinalSchedule.reads FinalSchedule.writes]) history
  refine ⟨j,a,n,atJ,?_⟩
  have rel : f.history[s.history.length]? = some (.issued barrierProxy release) := by simp [history]
  have acq : f.history[s.history.length+1]? = some (.issued reader acquire) := by simp [history]
  have tile : f.history[s.history.length+2]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) := by simp [history]
  have markerEdge : HB (launch tma w) f.history pe3Remote s.history.length (s.history.length+1) := by
    apply CountingEdge.hb
    refine ⟨barrierProxy,release.event,reader,.word marker,1,.atomic .gpu .release,.ge,1,.atomic .gpu .acquire,
      by omega,?_,rfl,?_,Or.inl rfl,by simp [Counter.IsBarrier],?_,?_⟩
    · rw [rel]; rfl
    · rw [acq]; rfl
    · intro k x lower upper; omega
    · simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires]; rfl
  have read : DirectHB (launch tma w) f.history pe3Remote (s.history.length+1) (s.history.length+2) :=
    ⟨_,_,acq,tile,by omega,Or.inl ⟨_,rfl,rfl⟩⟩
  exact (throughPub.trans markerEdge).tail read

#axiomsClean marker_plan
#print_trust_assumptions marker_plan
#axiomsClean ordered_read

open private Turn Turn.leave Turn.finishPut Turn.finishProxy sweep outcome checked replay from bench.dist.tutorials.T06.Proofs.BarrierSweep

private def earlyTurns : List Turn :=
  sweep.take 24 ++ [Turn.leave 3,Turn.finishPut 3,Turn.finishProxy 3]

private def early (w : CellWrites) (init : DistState) :=
  outcome w ((WorldBarrier.launch Bool.true w).initial init) earlyTurns

set_option maxRecDepth 40000 in
set_option maxHeartbeats 3200000 in
private theorem early_checks (w : CellWrites) (init : DistState) :
    checked w ((WorldBarrier.launch Bool.true w).initial init) earlyTurns = Bool.true ∧
    (early w init).history[53]? = some (.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩) ∧
    (early w init).pc barrierProxy = none ∧ (early w init).pc reader = none ∧
    (early w init).pc (proxy 0) = some (.ready 5) := by
  exact ⟨by rfl',by rfl',by rfl',by rfl',by rfl'⟩

private theorem waiting_zero {w : CellWrites} {tma} {s : Config Nat}
    (ready : s.pc reader = some (.waiting acquire [] (fun _ => 2)))
    (zero : (s.mem.cell marker).readAs .nat = some 0)
    (free : ∀ p, ¬ InFlight s.trace p) : ¬ ∃ u, step (launch tma w) s (.agent reader) u := by
  apply step_not_enabled_of_blocked ready
  refine ⟨[],acquire,[],s.toMachine,[],rfl,.nil _,?_,fun _ p _ _ => free p,
    Or.inr ⟨_,_,_,_,0,rfl,rfl,zero,by change ¬(1 ≤ 0); decide⟩⟩
  intro k p m h
  change (k,p,m) ∈ [(.load,marker,.atomic .gpu .acquire)] at h
  simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩

set_option maxRecDepth 40000 in
set_option maxHeartbeats 3200000 in
/-- An actual reachable prefix blocks the reader at zero, then takes the
release, acquire, and quoted final segment. PE0 has yet to run its GE4
when the physical PE3 output has already been written. -/
def firstReader (tma : Bool) (w : CellWrites) (init : DistState)
    (zero : (init.cell marker).readAs .nat = some 0) : Option { v : Word //
    ∃ cs s f, Run (launch tma w) ((launch tma w).initial init) cs s ∧
      (¬ ∃ u, step (launch tma w) s (.agent reader) u) ∧
      Run (launch tma w) ((launch tma w).initial init)
        (cs ++ [.agent barrierProxy,.agent reader,.agent reader]) f ∧
      f.pc (proxy 0) = some (.ready 5) ∧
      f.history = s.history ++ [.issued barrierProxy release,.issued reader acquire,
        .segment reader FinalSchedule.reads FinalSchedule.writes] ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v ∧
      ∃ j a n, f.history[j]? = some (.delivered a (transfer 1) n) ∧
        HB (launch tma w) f.history pe3Remote j (s.history.length+2) } :=
  match h : FinalSchedule.sourceAfterDelivery tma init with
  | none => none
  | some v => some ⟨v,by
    obtain ⟨ok,returned,proxyDone,readerDone,other⟩ := early_checks w init
    obtain ⟨⟨cs,phase⟩,_⟩ := replay w init _ earlyTurns ⟨[],.nil _⟩ rfl ok
    obtain ⟨f,run,hist,cell,same⟩ := continue_on_return tma phase returned proxyDone readerDone zero h
    obtain ⟨frame,_,_⟩ := everyPayload phase
    have mark := frame marker (by intro r; fin_cases r <;> decide)
    have before : (((embed (early w init)).mem).cell marker).readAs .nat = some 0 := by
      exact (congrArg (fun word => word.readAs .nat) mark).trans zero
    exact ⟨cs,embed (early w init),f,phase_prefix tma phase,
      waiting_zero (by simp [embed,readerDone,mapped]) before ((drained (r := 3) phase returned).2),
      run,(same _ (by decide) (by decide)).trans other,hist,cell,
      ordered_read phase returned tma hist⟩⟩

#axiomsClean firstReader

end VeriTile.Bench.T06.ReturnToReader
