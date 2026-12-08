import bench.dist.tutorials.T06.Proofs.StreamCompletion
import bench.dist.tutorials.T06.Proofs.FinalFour

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 WorldBarrier
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private bound from bench.dist.tutorials.T06.Proofs.ReturnToReader
open private appendRun clear endState completed end_complete from bench.dist.tutorials.T06.Proofs.BarrierSweep

def marker (r : Fin 4) : Addr := ⟨.global r,"T06.final.stream",0⟩
def book (r : Fin 4) : CurrentStreamOrder.Bookkeeping := ⟨marker r,{p | p.region ≠ (marker r).region},[proxy r]⟩
def release (r : Fin 4) : Emission := ⟨proxy r,(book r).release,.noValue⟩
def acquire (r : Fin 4) : Emission := ⟨issuer r,(book r).acquire,.noValue⟩

private inductive Role where | cta (r : Fin 4) | host (r : Fin 4)
private def role (a : Agent) : Option Role := do
  if h : a.rankOf < 4 then
    let r : Fin 4 := ⟨a.rankOf,h⟩
    if a = issuer r then some (.cta r) else if a = proxy r then some (.host r) else none
  else none

private theorem issuerRole (r : Fin 4) : role (issuer r) = some (.cta r) := by fin_cases r <;> rfl
private theorem proxyRole (r : Fin 4) : role (proxy r) = some (.host r) := by fin_cases r <;> rfl
private theorem roles (a : Agent) :
    (∃ r : Fin 4, a = issuer r) ∨ (∃ r : Fin 4, a = proxy r) ∨ role a = none := by
  by_cases h : a.rankOf < 4
  · let r : Fin 4 := ⟨a.rankOf,h⟩
    by_cases i : a = issuer r
    · exact .inl ⟨r,i⟩
    by_cases p : a = proxy r
    · exact .inr (.inl ⟨r,p⟩)
    · exact .inr (.inr (by simp [role,h,show a ≠ issuer a.rankOf from i,show a ≠ proxy a.rankOf from p]))
  · exact .inr (.inr (by simp [role,h]))

def launch (tma : Bool) (w : CellWrites) : Launch Nat :=
  let l := WorldBarrier.launch Bool.true w
  {l with program := fun a => ⟨
    fun pc => match role a with
      | some (.cta r) => if pc = 2 then FinalFour.segment tma r else (l.program a).segment pc
      | _ => (l.program a).segment pc,
    fun pc m => match role a with
      | some (.cta r) => if pc = 1 then .emitGroup (acquire r) [] (fun _ => 2) else (l.program a).next pc m
      | some (.host r) => if pc = 6 then .emitGroup (release r) [] (fun _ => 7) else (l.program a).next pc m
      | none => (l.program a).next pc m⟩}

private def mapped (a : Agent) : Option (Cursor Nat) → Option (Cursor Nat)
  | some pc => some pc
  | none => match role a with
    | some (.cta r) => some (.waiting (acquire r) [] (fun _ => 2))
    | some (.host r) => some (.waiting (release r) [] (fun _ => 7))
    | none => none
private def embed (s : Config Nat) : Config Nat := {s with pc := fun a => mapped a (s.pc a)}

private theorem initial (tma w init) :
    (launch tma w).initial init = embed ((WorldBarrier.launch Bool.true w).initial init) := by
  apply congrArg (Config.mk _)
  funext a
  rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
  · fin_cases r <;> rfl'
  · fin_cases r <;> rfl'
  · simp only [Launch.initial,launch]; cases (WorldBarrier.launch Bool.true w).start a <;> simp [mapped,na]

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
    (pc : Nat) (br : ∀ r : Fin 4, a = issuer r → pc ≤ 1) (bp : ∀ r : Fin 4, a = proxy r → pc ≤ 6) :
    ((launch tma w).program a |>.next pc mem).cursor =
      mapped a (((WorldBarrier.launch Bool.true w).program a).next pc mem).cursor := by
  rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
  · have lim := br r rfl
    fin_cases r <;> interval_cases pc <;> rfl'
  · have lim := bp r rfl
    fin_cases r <;> interval_cases pc <;> rfl'
  · simp only [launch,na]
    cases ((WorldBarrier.launch Bool.true w).program a).next pc mem <;> simp [Next.cursor,mapped,na]

private theorem replay_step (tma : Bool) {w : CellWrites} {init : DistState} {cs s t ch}
    (before : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (one : step (WorldBarrier.launch Bool.true w) s ch t) :
    step (launch tma w) (embed s) ch (embed t) := by
  cases one with
  | @segment a pc seg mem atPC code own access ran =>
    have br (r : Fin 4) : a = issuer r → pc ≤ 1 := by
      rintro rfl; exact (by simpa [events,issuer,Agent.rankOf] using bound before (show (WorldBarrier.launch Bool.true _).start (issuer r) = some 0 by fin_cases r <;> rfl') atPC)
    have bp (r : Fin 4) : a = proxy r → pc ≤ 6 := by
      rintro rfl; have b := bound before (show (WorldBarrier.launch Bool.true _).start (proxy r) = some 0 by fin_cases r <;> rfl') atPC
      fin_cases r <;> exact b
    have same : seg = ((launch tma w).program a).segment pc := by
      rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
      · simpa [launch,issuerRole,show pc ≠ 2 by have := br r rfl; omega] using code
      · simpa [launch,proxyRole] using code
      · simpa [launch,na] using code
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
  | @deliver pre post o b old os completion cnt ord ds acc free => exact step.deliver os completion cnt ord ds acc free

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

private def parked (s : Config Nat) (a : Agent) (e : Emission) (next : Nat) : Config Nat :=
  {s with history := s.history ++ [.segment a ∅ ∅],pc := Function.update s.pc a (some (.waiting e [] (fun _ => next)))}
private def fired (s : Config Nat) (a : Agent) (e : Emission) (next : Nat) (mem : DistState) : Config Nat :=
  {s with mem := mem,history := s.history ++ [.issued a e],pc := Function.update s.pc a (some (.ready next))}
private def ended (s : Config Nat) (a : Agent) : Config Nat :=
  {s with history := s.history ++ [.segment a ∅ ∅],pc := Function.update s.pc a none}

private theorem park_at {l : Launch Nat} (s : Config Nat) (a : Agent) (pc next : Nat) (e : Emission)
    (on : s.pc a = some (.ready pc)) (seg : (l.program a).segment pc = idle a)
    (emit : (l.program a).next pc s.mem = .emitGroup e [] (fun _ => next)) :
    step l s (.agent a) (parked s a e next) := by
  have go := @step.segment _ l s a pc (idle a) s.mem on seg.symm rfl (by simp [idle]) rfl
  simpa [parked,idle,emit,Next.cursor] using go
private theorem finish_at {l : Launch Nat} (s : Config Nat) (a : Agent) (pc : Nat)
    (on : s.pc a = some (.ready pc)) (seg : (l.program a).segment pc = idle a)
    (stop : (l.program a).next pc s.mem = .finish) : step l s (.agent a) (ended s a) := by
  have go := @step.segment _ l s a pc (idle a) s.mem on seg.symm rfl (by simp [idle]) rfl
  simpa [ended,idle,stop,Next.cursor] using go

private theorem fire_at {l : Launch Nat} (s : Config Nat) (a : Agent) (e : Emission) (next : Nat)
    {out : DistState} {v : Option MemCell} (on : s.pc a = some (.waiting e [] (fun _ => next)))
    (own : e.actor.within a) (accessible : e.event.AccessibleBy l.symm e.actor)
    (free : ∀ p, ¬ InFlight s.trace p) (empty : s.pending = [])
    (effect : Fire l s.toMachine e out s.pending v) : step l s (.agent a) (fired s a e next out) := by
  exact step.fire (k := fun _ => next) (values := [v]) on
    (by intro x xh; simp at xh; subst x; exact own)
    (.cons accessible (fun _ p _ _ => free p) (by rintro (⟨tok,mem,_⟩ | ⟨_,tok,mem,_⟩) <;> simp [empty] at mem) effect (.nil _))

private def ge (r : Fin 4) : Emission := ⟨proxy r,waitAll,.noValue⟩

/-- Actual GE4, release, acquire, final write, and the idle segment boundaries. -/
def rankHistory (r : Fin 4) : History :=
  [.segment (proxy r) ∅ ∅,.issued (proxy r) (ge r),.segment (proxy r) ∅ ∅,
   .issued (proxy r) (release r),.issued (issuer r) (acquire r),
   FinalFour.occurrence r,.segment (proxy r) ∅ ∅]

private def write (w : CellWrites) (s : DistState) (v : Word) (r : Fin 4) :=
  (w.put s (marker r) (.of .nat 1)).putCell (FinalFour.output r) (bf16Payload v)

private def after (w : CellWrites) (s : Config Nat) (v : Word) (r : Fin 4) : Config Nat :=
  {s with
    mem := write w s.mem v r
    history := s.history ++ rankHistory r
    pc := Function.update (Function.update s.pc (issuer r) none) (proxy r) none}

private def actions (r : Fin 4) : Schedule :=
  [.agent (proxy r),.agent (proxy r),.agent (proxy r),.agent (proxy r),.agent (issuer r),.agent (issuer r),.agent (proxy r)]
private theorem apart (r q : Fin 4) : issuer r ≠ proxy q := by fin_cases r <;> fin_cases q <;> decide

private theorem ctrl_free {before : History} (free : ∀ p, ¬ InFlight (before.filterMap Occurrence.event?) p) (more : History)
    (quiet : ∀ tr, ((more.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr))) = 0 ∧
      ((more.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete tr))) = 0) :
    ∀ p, ¬ InFlight ((before ++ more).filterMap Occurrence.event?) p := by
  rintro p ⟨tr,act,inside⟩
  apply free p ⟨tr,?_,inside⟩
  simpa only [Transfer.pending,List.filterMap_append,List.countP_append,(quiet tr).1,(quiet tr).2,Nat.add_zero] using act

private theorem quiet_log (r : Fin 4) (tr : Transfer) :
    ((rankHistory r).filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 ∧
    ((rankHistory r).filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete tr)) = 0 := by
  simp [rankHistory,FinalFour.occurrence,ge,release,acquire,book,CurrentStreamOrder.Bookkeeping.release,
    CurrentStreamOrder.Bookkeeping.acquire,waitAll,Occurrence.event?]

private theorem samePayload (tma : Bool) (r : Fin 4) {m m' : DistState}
    (eq : ∀ k, m'.cell (FinalFour.slot r k) = m.cell (FinalFour.slot r k)) :
    FinalFour.payload tma r m' = FinalFour.payload tma r m := by simp [FinalFour.payload,eq]

set_option maxHeartbeats 800000 in
private theorem advance (tma : Bool) (w : CellWrites) (s : Config Nat) (r : Fin 4) (v : Word)
    (host : s.pc (proxy r) = some (.ready 5))
    (reader : s.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2)))
    (empty : s.pending = []) (free : ∀ p, ¬ InFlight s.trace p)
    (count : s.count? (launch tma w).initialCount (.rendezvous 1) = some 4)
    (zero : (s.mem.cell (marker r)).readAs .nat = some 0)
    (value : FinalFour.payload tma r s.mem = some v) :
    Run (launch tma w) s (actions r) (after w s v r) := by
  let l := launch tma w
  let a := proxy r
  let b := issuer r
  let g := parked s a (ge r) 6
  have step1 : step l s (.agent a) g := park_at s a 5 6 (ge r) host (by simp [l,a,launch,proxyRole,WorldBarrier.launch])
    (by fin_cases r <;> rfl')
  let u := fired g a (ge r) 6 g.mem
  have step2 : step l g (.agent a) u := by
    apply fire_at (l := l) g a (ge r) 6 (by simp [g,parked]) (by fin_cases r <;> decide)
      (by intro k p m h; simp [ge,waitAll,Event.accesses] at h) (by simpa [g,parked,Machine.trace,Occurrence.event?] using free) empty
    apply Fire.wait (proxy r) (.rendezvous 1) .ge 4 (.shmem .acquire) 4 _ (by decide : 4 ≤ 4)
    simpa [g,parked,Machine.count?,Machine.trace,Occurrence.event?] using count
  let p := parked u a (release r) 7
  have step3 : step l u (.agent a) p := park_at u a 6 7 (release r) (by simp [u,fired])
    (by simp [l,a,launch,proxyRole,WorldBarrier.launch]) (by simp [l,a,launch,proxyRole])
  let m := w.put s.mem (marker r) (.of .nat 1)
  let pub := fired p a (release r) 7 m
  have harmless (hs : History) (ht : ∀ tr, (hs.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 ∧
      (hs.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete tr)) = 0) :=
    ctrl_free free hs ht
  have step4 : step l p (.agent a) pub := by
    apply fire_at (l := l) p a (release r) 7 (by simp [p,parked]) (by fin_cases r <;> decide) _ _ empty
      (Fire.bump a ⟨.word (marker r),.add,1,.atomic .gpu .release⟩ 0 (fun _ => zero))
    · intro k q mode h; change (k,q,mode) ∈ [(.update,marker r,.atomic .gpu .release)] at h
      simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
    · simp only [p,u,g,parked,fired,Machine.trace,List.append_assoc,List.cons_append,List.nil_append]
      apply harmless; intro tr; simp [ge,waitAll,Occurrence.event?]
  let got := fired pub b (acquire r) 2 pub.mem
  have step5 : step l pub (.agent b) got := by
    apply fire_at (l := l) pub b (acquire r) 2 (by simp [pub,p,u,g,parked,fired,a,b,Function.update_of_ne,apart,reader])
      (by fin_cases r <;> decide) _ _ empty
      (Fire.wait b (.word (marker r)) .ge 1 (.atomic .gpu .acquire) 1 _ (le_refl 1))
    · intro k q mode h; change (k,q,mode) ∈ [(.load,marker r,.atomic .gpu .acquire)] at h
      simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
    · simp only [pub,p,u,g,parked,fired,Machine.trace,List.append_assoc,List.cons_append,List.nil_append]
      apply harmless; intro tr
      simp [release,book,CurrentStreamOrder.Bookkeeping.release,ge,waitAll,Occurrence.event?]
    · change ((w.put s.mem (marker r) _).cell (marker r)).readAs .nat = _
      rw [w.read_same]; rfl
  have result : FinalFour.payload tma r got.mem = some v := by
    change FinalFour.payload tma r (w.put s.mem (marker r) (.of .nat 1)) = some v
    rw [samePayload tma r (m := s.mem) (m' := w.put s.mem (marker r) (.of .nat 1)) (fun k => w.read_other _ _ _ _ (by
      intro eq; exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq)))]
    exact value
  have step6 := FinalFour.step_at (l := l) (s := got) (pc := 2) r
    (by change (Function.update _ b _ b) = _; simp)
    (by simp [l,launch,FinalFour.actor,show Agent.cta ⟨r,[0]⟩ = issuer r from rfl,issuerRole])
    (by fin_cases r <;> rfl') (fun q _ => by
      simp only [got,pub,p,u,g,parked,fired,Machine.trace,List.append_assoc,List.cons_append,List.nil_append]
      apply harmless _ (fun tr => ?_) q
      simp [acquire,release,book,CurrentStreamOrder.Bookkeeping.acquire,CurrentStreamOrder.Bookkeeping.release,
        ge,waitAll,Occurrence.event?]) result
  let written : Config Nat := {got with
    mem := got.mem.putCell (FinalFour.output r) (bf16Payload v)
    history := got.history ++ [FinalFour.occurrence r],pc := Function.update got.pc b none}
  have step7 := finish_at (l := l) written a 7
    (by simp [written,got,pub,fired,a,b,Function.update_of_ne,Ne.symm (apart r r)])
    (by simp [l,a,launch,proxyRole,WorldBarrier.launch]) (by fin_cases r <;> rfl')
  have chain : Run l s (actions r) (ended written a) :=
    .cons step1 (.cons step2 (.cons step3 (.cons step4 (.cons step5 (.cons step6 (.cons step7 (.nil _)))))))
  convert chain using 1
  simp [ended,written,got,pub,p,u,g,parked,fired,after,write,m,rankHistory,a,b,List.append_assoc,Function.update_idem,
    Function.update_comm (apart r r)]

#axiomsClean advance
open private Turn Turn.finishPut sweep outcome checked replay pc_away from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private sourceCell from bench.dist.tutorials.T06.Proofs.FinalFour

private def turns := sweep.take 24 ++ (List.finRange 4).map Turn.finishPut
private def startState (w : CellWrites) (init : DistState) := outcome w ((WorldBarrier.launch Bool.true w).initial init) turns

private structure Stage (tma : Bool) (w : CellWrites) (values : Fin 4 → Word) (done_ : List (Fin 4)) (s : Config Nat) : Prop where
  empty : s.pending = []
  free : ∀ p, ¬ InFlight s.trace p
  count : s.count? (launch tma w).initialCount (.rendezvous 1) = some 4
  ready : ∀ r ∉ done_, s.pc (proxy r) = some (.ready 5) ∧
    s.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2)) ∧
    (s.mem.cell (marker r)).readAs .nat = some 0 ∧ FinalFour.payload tma r s.mem = some (values r)
  doneRank : ∀ r ∈ done_, s.pc (proxy r) = none ∧ s.pc (issuer r) = none ∧
    readBF16 (s.mem.cell (FinalFour.output r)) = some (values r)
  off : ∀ a, (∀ r : Fin 4, a ≠ issuer r ∧ a ≠ proxy r) → s.pc a = none

set_option maxRecDepth 40000 in
set_option maxHeartbeats 2000000 in
private theorem start (tma : Bool) (w : CellWrites) (init : DistState) (values : Fin 4 → Word)
    (zeros : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (inputs : ∀ r, FinalFour.afterDelivery tma r init = some (values r)) :
    ∃ cs, Run (launch tma w) ((launch tma w).initial init) cs (embed (startState w init)) ∧
      Stage tma w values [] (embed (startState w init)) := by
  let u := startState w init
  have ok : checked w ((WorldBarrier.launch Bool.true w).initial init) turns = Bool.true := by rfl'
  obtain ⟨⟨cs,run⟩,empty⟩ := replay w init _ turns ⟨[],.nil _⟩ rfl ok
  have mem : u.mem = (endState w init).mem := by rfl
  obtain ⟨⟨ds,finished⟩,_⟩ := completed w init
  have all := end_complete w init
  refine ⟨cs,phase_prefix tma run,empty,(show ∀ p, ¬ InFlight u.trace p from clear ⟨cs,run⟩ empty),by rfl',?_,by simp,?_⟩
  · intro r _
    refine ⟨?_,?_,?_,?_⟩
    · fin_cases r <;> rfl'
    · fin_cases r <;> rfl'
    · change (u.mem.cell (marker r)).readAs .nat = _
      rw [mem,(WorldBarrier.all_completed_values finished all).2 _ (by
        intro k h; exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region h))]
      exact zeros r
    · change FinalFour.payload tma r u.mem = _
      unfold FinalFour.payload
      rw [mem,FinalFour.completed_inputs finished all r 0,FinalFour.completed_inputs finished all r 1]
      exact inputs r
  · intro a inactive
    have loc : role a = none := by
      rcases roles a with ⟨r,eq⟩ | ⟨r,eq⟩ | h
      · exact ((inactive r).1 eq).elim
      · exact ((inactive r).2 eq).elim
      · exact h
    have notStart : ¬(a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf)) := by
      rintro ⟨h,i|p⟩
      · exact (inactive ⟨a.rankOf,h⟩).1 i
      · exact (inactive ⟨a.rankOf,h⟩).2 p
    simp only [embed,startState,pc_away _ _ _ a (fun r => ⟨Ne.symm (inactive r).1,Ne.symm (inactive r).2⟩)]
    simp [Launch.initial,WorldBarrier.launch,notStart,mapped,loc]

private theorem output_ne (r q : Fin 4) (h : r ≠ q) : FinalFour.output r ≠ FinalFour.output q := by
  intro eq; apply h; exact Fin.ext (Space.global.inj (congrArg Addr.space eq))
private theorem marker_ne (r q : Fin 4) (h : r ≠ q) : marker r ≠ marker q := by
  intro eq; apply h; exact Fin.ext (Space.global.inj (congrArg Addr.space eq))
private theorem issuer_ne (r q : Fin 4) (h : r ≠ q) : issuer r ≠ issuer q := fun eq => h (Fin.ext (congrArg Agent.rankOf eq))
private theorem proxy_ne (r q : Fin 4) (h : r ≠ q) : proxy r ≠ proxy q := fun eq => h (Fin.ext (congrArg Agent.rankOf eq))
private theorem marker_output (r q : Fin 4) : marker r ≠ FinalFour.output q :=
  fun e => (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region e)
private theorem frame (w : CellWrites) (s : DistState) (v : Word) (r : Fin 4) (p : Addr)
    (m : p ≠ marker r) (o : p ≠ FinalFour.output r) : (write w s v r).cell p = s.cell p :=
  (DistState.cell_putCell_ne _ o _).trans (w.read_other _ _ _ _ m)

private theorem next_stage {tma w values done_ s} (st : Stage tma w values done_ s) (r : Fin 4)
    (fresh : r ∉ done_) : Stage tma w values (r::done_) (after w s (values r) r) := by
  refine ⟨st.empty,ctrl_free st.free (rankHistory r) (quiet_log r),?_,?_,?_,?_⟩
  · simpa [after,Machine.count?,Machine.trace,Counter.value,rankHistory,FinalFour.occurrence,Occurrence.event?,
      ge,release,acquire,book,CurrentStreamOrder.Bookkeeping.release,CurrentStreamOrder.Bookkeeping.acquire,
      waitAll,Event.bump?,List.foldl_append] using st.count
  · intro q away
    have ne : q ≠ r := fun eq => away (List.mem_cons.mpr (Or.inl eq))
    have old : q ∉ done_ := fun mem => away (List.mem_cons.mpr (Or.inr mem))
    obtain ⟨p,i,m,v⟩ := st.ready q old
    refine ⟨by simp [after,Function.update_of_ne,proxy_ne q r ne,Ne.symm (apart r q),p],
      by simp [after,Function.update_of_ne,issuer_ne q r ne,apart,i],?_,?_⟩
    · exact (congrArg (fun c : MemCell => c.readAs .nat) (frame w s.mem (values r) r _ (marker_ne q r ne) (marker_output q r))).trans m
    · exact (samePayload tma q (fun k => frame w s.mem (values r) r _
        (fun eq => (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
        (fun eq => (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)))).trans v
  · intro q in_
    rcases List.mem_cons.mp in_ with e|old
    · subst q; refine ⟨by simp [after],by simp [after,Function.update_of_ne,apart],?_⟩
      change readBF16 (((w.put s.mem _ _).putCell _ _).cell _) = _
      rw [DistState.cell_putCell,read_written_word]
    · have ne : q ≠ r := fun eq => fresh (eq ▸ old)
      obtain ⟨p,i,word⟩ := st.doneRank q old
      refine ⟨by simp [after,Function.update_of_ne,proxy_ne q r ne,Ne.symm (apart r q),p],
        by simp [after,Function.update_of_ne,issuer_ne q r ne,apart,i],?_⟩
      exact (congrArg readBF16 (frame w s.mem (values r) r _ (Ne.symm (marker_output r q)) (output_ne q r ne))).trans word
  · intro a away
    simp [after,Function.update_of_ne,(away r).1,(away r).2,st.off a away]

private theorem doRank {tma w values done_ s} (st : Stage tma w values done_ s) (r : Fin 4) (fresh : r ∉ done_) :
    Run (launch tma w) s (actions r) (after w s (values r) r) ∧
    Stage tma w values (r::done_) (after w s (values r) r) := by
  obtain ⟨p,i,m,v⟩ := st.ready r fresh
  exact ⟨advance tma w s r _ p i st.empty st.free st.count m v,next_stage st r fresh⟩

/-- A single run, observed at an intermediate non-global return and at completion. -/
def RunWitness (tma : Bool) (w : CellWrites) (init : DistState) (values : Fin 4 → Word) : Prop :=
    ∃ cs ds mid final, Run (launch tma w) ((launch tma w).initial init) cs mid ∧
      mid.pc (proxy 0) = some (.ready 5) ∧ readBF16 (mid.mem.cell (FinalFour.output 3)) = some (values 3) ∧
      Run (launch tma w) mid ds final ∧ Run (launch tma w) ((launch tma w).initial init) (cs ++ ds) final ∧
      (∃ prefix_, mid.history = prefix_ ++ rankHistory 3) ∧
      final.history = mid.history ++ rankHistory 0 ++ rankHistory 1 ++ rankHistory 2 ∧
      Complete final ∧ ∀ r, readBF16 (final.mem.cell (FinalFour.output r)) = some (values r)

/-- Four source CTAs write in one signed Run. PE3's quoted write is visible
while PE0 is still at pc 5 before its GE4. The other three CTAs then finish
on the same launch and memory. -/
theorem first_then_all (tma : Bool) (w : CellWrites) (init : DistState) (values : Fin 4 → Word)
    (zeros : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (inputs : ∀ r, FinalFour.afterDelivery tma r init = some (values r)) :
    RunWitness tma w init values := by
  obtain ⟨cs,initialRun,st⟩ := start tma w init values zeros inputs
  obtain ⟨three,q3⟩ := doRank st 3 (by decide)
  obtain ⟨zero_,q0⟩ := doRank q3 0 (by decide)
  obtain ⟨one,q1⟩ := doRank q0 1 (by decide)
  obtain ⟨two,q2⟩ := doRank q1 2 (by decide)
  have prefix_ := appendRun initialRun three
  have tail := appendRun zero_ (appendRun one two)
  refine ⟨_,_,_,_,prefix_,(q3.ready 0 (by decide)).1,(q3.doneRank 3 (by decide)).2.2,
    tail,appendRun prefix_ tail,⟨_,rfl⟩,rfl,⟨?_,by rw [q2.empty]; simp⟩,fun r => (q2.doneRank r (by fin_cases r <;> decide)).2.2⟩
  intro a
  by_cases is : ∃ r : Fin 4, a = issuer r ∨ a = proxy r
  · obtain ⟨r,h|h⟩ := is
    · subst a; exact (q2.doneRank r (by fin_cases r <;> decide)).2.1
    · subst a; exact (q2.doneRank r (by fin_cases r <;> decide)).1
  · apply q2.off; intro r
    exact ⟨fun e => is ⟨r,Or.inl e⟩,fun e => is ⟨r,Or.inr e⟩⟩

/-- Source execution and the four physical zero markers are checked before issuing
the certificate. Failing any rank rejects the complete execution. -/
def verify (tma : Bool) (w : CellWrites) (init : DistState) :
    Option {values : Fin 4 → Word // RunWitness tma w init values} := do
  if h : ∀ r, (init.cell (marker r)).readAs .nat = some 0 then
    let ⟨values,accepted⟩ ← FinalFour.values? tma init
    return ⟨values,first_then_all tma w init values h accepted⟩
  else none

#axiomsClean verify
#axiomsClean first_then_all
#print_trust_assumptions first_then_all

end VeriTile.Bench.T06.FourStream
