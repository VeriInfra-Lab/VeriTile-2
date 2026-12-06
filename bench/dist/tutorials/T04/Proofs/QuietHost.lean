import bench.dist.tutorials.T04.Proofs.HostReadPoint
import bench.dist.tutorials.T04.Proofs.QuietBalance
import bench.dist.tutorials.T04.Proofs.IssuerQuiet

namespace VeriTile.Bench.T04.QuietHost
open VeriTile.Dist VeriTile.Triton SignalBeforeDelivery HostReadPoint
open private cellAt packet parts everyValues Values.copied from bench.dist.tutorials.T04.Proofs.Completed
open private runBalance balanced from bench.dist.tutorials.T06.CounterRuns

/-- Writer exit D8 pair and elected SET, followed by the peer's EQ and one physical B3(b) host read.
The host marker is an observation cell on the reader. -/
inductive PC where | arrive | leave | publish | poll | read | done deriving DecidableEq

private def op : PC → Option (Emission × PC)
  | .arrive => some (SignalBeforeDelivery.arrive,.leave)
  | .leave => some (atPhase 2,.publish)
  | .publish => some (notify,.done)
  | .poll => some (SignalBeforeDelivery.poll,.read)
  | _ => none

def launch (w : CellWrites) (p : Addr) : Launch PC :=
  {SignalBeforeDelivery.launch Bool.true w with
    program := fun a =>
      ⟨fun n => if n = .read ∧ a = proxy then hostSegment w p else ⟨a,some,fun _=>∅,fun _=>∅⟩,
       fun n _ => match op n with
        | some (x,k) => .emitGroup x [] (fun _ => k)
        | none => .finish⟩
    start := fun a => if a = writer then some .arrive else if a = proxy then some .poll else none}

def enter (w : CellWrites) (p : Addr) (s : Machine) : Config PC :=
  {s with pc := ((launch w p).initial s.mem).pc}

private def allowed (x : Emission) := x = SignalBeforeDelivery.arrive ∨ x = atPhase 2 ∨
    x = notify ∨ x = SignalBeforeDelivery.poll

private def control (s : Config PC) := ∀ a x xs k, s.pc a = some (.waiting x xs k) →
  allowed x ∧ xs = []

private theorem control0 (w p m) : control (enter w p m) := by
  intro a x xs k at_
  simp [enter,Launch.initial,launch] at at_

private def Free (tr : Trace) := ∀ t : Transfer, t.pending tr = 0
private theorem freeAppend {tr : Trace} {t : Transfer} {a : Agent} {e : Event} (free : Free tr)
    (ni : ∀ u, e ≠ .initiate u) (nc : ∀ u, e ≠ .complete u) :
    t.pending (tr ++ [(a,e)]) = 0 := by
  simpa [Transfer.pending,List.countP_append,ni,nc] using free t

private structure Held (p : Addr) (word : MemCell) (s : Config PC) : Prop where
  kept : s.mem.cell p = word
  drained : s.pending = []
  free : Free s.trace
  ctl : control s

private theorem preserve {w p v s f ch} (away : p ≠ flag) (out : p ≠ observation)
    (h : Held p v s) (one : step (launch w p) s ch f) : Held p v f := by
  cases one with
  | @segment a n sg mem atPC src owner access ok =>
    subst src
    have kept : mem.cell p = v := by
      by_cases host : n = .read ∧ a = proxy
      · simp [launch,host,hostSegment] at ok; subst mem
        exact (w.read_other _ _ _ _ out).trans h.kept
      · simp [launch,host] at ok; subst mem; exact h.kept
    refine ⟨kept,h.drained,?_,?_⟩
    · simpa [Machine.trace,Occurrence.event?] using h.free
    · intro b x xs k at_
      change Function.update s.pc a _ b = _ at at_
      by_cases who : b = a
      · subst b; rw [Function.update_self] at at_
        cases n <;> simp [launch,op,Next.cursor] at at_
        all_goals obtain ⟨rfl,rfl,_⟩ := at_; simp [allowed]
      · rw [Function.update_of_ne who] at at_; exact h.ctl _ _ _ _ at_
  | @fire a x xs k m vs atPC _ grp =>
    obtain ⟨permitted,rfl⟩ := h.ctl _ _ _ _ atPC
    have ctl {m : Machine} {vs} : control ({m with pc := Function.update s.pc a (some (.ready (k vs)))} : Config PC) := by
      intro b y ys k' at_
      change Function.update s.pc a _ b = _ at at_
      by_cases who : b = a
      · subst b; rw [Function.update_self] at at_; cases at_
      · rw [Function.update_of_ne who] at at_; exact h.ctl _ _ _ _ at_
    cases grp with
    | cons _ _ _ actual rest =>
      cases rest
      rcases permitted with rfl|rfl|rfl|rfl
      all_goals cases actual
      all_goals refine ⟨?_,h.drained,?_,ctl⟩
      all_goals try first | exact h.kept | exact (w.read_other _ _ _ _ away).trans h.kept
      all_goals intro t; simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil]
      all_goals exact freeAppend h.free (fun _ e=>by cases e) (fun _ e=>by cases e)
  | deliver qs _ _ _ _ _ _ => simp [h.drained] at qs

private theorem runHeld {w p word s f xs} (away : p ≠ flag) (out : p ≠ observation)
    (h : Held p word s) (run : Run (launch w p) s xs f) : Held p word f := by
  induction run with
  | nil => exact h
  | cons one _ ih => exact ih (preserve away out h one)

private theorem hostStep {w p s v} (held : Held p v s)
    (atPC : s.pc proxy = some (.ready .read))
    (permit : AccessibleAt (launch w p).symm proxy p) :
    ∃ f, step (launch w p) s (.agent proxy) f ∧ f.mem.cell observation = v := by
  have one := step.segment (l := launch w p) (s := s) atPC
    (seg := hostSegment w p) (by simp [launch]) rfl (by
      intro q hit; rcases hit with hit|hit
      · have : q = p := hit; subst q; exact ⟨permit,fun ⟨t,gt,_⟩ => by rw [held.free t] at gt; omega⟩
      · have : q = observation := hit; subst q
        exact ⟨⟨trivial,Or.inl rfl⟩,fun ⟨t,gt,_⟩ => by rw [held.free t] at gt; omega⟩) rfl
  exact ⟨_,one,(w.read_same ..).trans held.kept⟩


open private cellAt packet parts position Position programEvents Values.copied everyValues from bench.dist.tutorials.T04.Proofs.Completed
open private code putsCount append from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

def issuerQuiet (d : Bool) (tid : Nat) : Emission :=
  ⟨.thread ⟨0,[1]⟩ 0 tid,.wait (.delivered writer) .ge (if d then 2 else 1) (.shmem .acquire),.noValue⟩

/-- All physical callers, enumerated from thread zero through thread 511, waiting on the
single issuing CTA's one (combine) or two (dispatch) completion tickets. -/
def quiets (d : Bool) := issuerQuiet d 0 :: (List.range 511).map fun i => issuerQuiet d (i+1)

private theorem activeIssued {d w init cs s} (h : Bool) (active : h = Bool.true → d = Bool.true)
    (prefix_ : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (place : s.pc writer = some (.ready (putsCount d + 3))) :
    (writer,Event.initiate (packet d h)) ∈ s.trace := by
  have at_ := position prefix_ writer
  rw [place] at at_
  obtain ⟨_,saved⟩ := at_
  have appeared : issue (packet d h) ∈ programEvents s.history writer := by
    rw [saved]; cases h <;> cases d <;> simp_all [code,packet,putsCount]
  obtain ⟨o,mem,id⟩ := List.mem_filterMap.mp appeared
  apply List.mem_filterMap.mpr
  refine ⟨o,mem,?_⟩; cases o with
  | issued a x => by_cases isWriter : a = writer <;> simp [isWriter] at id; cases id; rfl
  | _ => cases id

private theorem quietFrame {P} {l : Launch P} {a m f xs vs} (d : Bool)
    (members : ∀ x ∈ xs, ∃ tid, x = issuerQuiet d tid)
    (steps : FireGroup l a m xs f vs) (free : Free m.trace) :
    f.mem = m.mem ∧ f.pending = m.pending ∧ Free f.trace := by
  induction steps with
  | nil => exact ⟨rfl,rfl,free⟩
  | @cons m x mem ps v ys f vs access ready ordered fire rest ih =>
    obtain ⟨tid,rfl⟩ := members x (by simp)
    cases fire
    apply ih (fun y mem => members y (by simp [mem]))
    intro t
    simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil]
    exact freeAppend free (fun _ c=>by cases c) (fun _ c=>by cases c)

private theorem beforeTail {d w init cs s afterQuiet vs} (h : Bool) (i : Fin 2)
    (active : h = Bool.true → d = Bool.true)
    (prefix_ : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (place : s.pc writer = some (.ready (putsCount d + 3)))
    (waits : FireGroup (SignalBeforeDelivery.launch d w) writer s.toMachine (quiets d) afterQuiet vs) :
    Held (cellAt d h Bool.true i) (init.cell (cellAt d h Bool.false i))
      (enter w (cellAt d h Bool.true i) afterQuiet) := by
  have drained : s.pending = [] := by
    cases waits with | cons _ _ _ wait_ _ => exact QuietBalance.no_pending prefix_ wait_
  have free : Free s.trace := by
    intro t
    have b := runBalance prefix_ t (by simp [balanced,Launch.initial,Machine.trace])
    simp [balanced,drained] at b; simp [Transfer.pending,b]
  have frame := quietFrame d (xs := quiets d) (by
    intro x hx; rcases List.mem_cons.mp hx with rfl|tail
    · exact ⟨0,rfl⟩
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp tail; exact ⟨_,rfl⟩) waits free
  have dst : cellAt d h Bool.true i ∈ (packet d h).dst := by
    rw [(parts d h).2.1]; fin_cases i <;> simp
  have completed : ∃ a, (a,Event.complete (packet d h)) ∈ s.trace := by
    by_contra absent
    obtain ⟨t,pos,_⟩ := inFlight_of_initiate (activeIssued h active prefix_ place) (p := cellAt d h Bool.true i)
      (by rintro ⟨b,e⟩ mem eq; exact absent ⟨b,eq ▸ mem⟩) dst
    rw [free t] at pos; omega
  obtain ⟨a,delivered⟩ := completed
  exact ⟨(congrArg (fun m : DistState => m.cell (cellAt d h Bool.true i)) frame.1).trans
      (Values.copied (everyValues prefix_) h i a delivered),
    frame.2.1.trans drained,frame.2.2,control0 w _ afterQuiet⟩

private theorem separation (d h : Bool) (i : Fin 2) :
    cellAt d h Bool.true i ≠ flag ∧ cellAt d h Bool.true i ≠ observation := by
  cases h <;> decide +revert

/-- At the host read point, along every exit schedule after the 512 issuer quiets at the fenced source cut,
the correct physical source word is available and the signed proxy read can return it. No completion,
empty-queue assumption, delivered-value premise or precomputed host answer is supplied. -/
theorem at_host {d w init cs s afterQuiet vs suffix mid} (h : Bool) (i : Fin 2)
    (_reach : (SignalBeforeDelivery.launch d w).reach = .global)
    (_fresh : (init.cell flag).readAs .nat ≠ some 2)
    (active : h = Bool.true → d = Bool.true)
    (prefix_ : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (place : s.pc writer = some (.ready (putsCount d + 3)))
    (waits : FireGroup (SignalBeforeDelivery.launch d w) writer s.toMachine (quiets d) afterQuiet vs)
    (exitRun : Run (launch w (cellAt d h Bool.true i)) (enter w (cellAt d h Bool.true i) afterQuiet) suffix mid)
    (atPC : mid.pc proxy = some (.ready .read)) :
    ∃ f, step (launch w (cellAt d h Bool.true i)) mid (.agent proxy) f ∧
      f.mem.cell observation = init.cell (cellAt d h Bool.false i) := by
  have kept := runHeld (separation d h i).1 (separation d h i).2
    (beforeTail h i active prefix_ place waits) exitRun
  exact hostStep kept atPC (by cases h <;> exact ⟨trivial,Or.inl rfl⟩)


/-- Waiting on a delivered counter only extends the history. The physical memory, tickets,
phase counter and delivered-counter value are preserved by each caller that fires. -/
private theorem makeQuiets {d w m} (xs : List Emission)
    (shape : ∀ x ∈ xs, ∃ tid, x = issuerQuiet d tid)
    (count_ : m.count? (SignalBeforeDelivery.launch d w).initialCount (.delivered writer) = some (if d then 2 else 1)) :
    ∃ f vs, FireGroup (SignalBeforeDelivery.launch d w) writer m xs f vs ∧ f.mem = m.mem ∧ f.pending = m.pending ∧
      f.count? (SignalBeforeDelivery.launch d w).initialCount phase = m.count? (SignalBeforeDelivery.launch d w).initialCount phase := by
  induction xs generalizing m with
  | nil => exact ⟨_,_,.nil _,rfl,rfl,rfl⟩
  | cons x xs ih =>
    obtain ⟨tid,rfl⟩ := shape x (by simp)
    let ev := issuerQuiet d tid
    let next : Machine := ⟨m.mem,m.history ++ [.issued writer ev],m.pending⟩
    have same (c : Counter) (nonword : ∀ p, c ≠ .word p) :
        next.count? (SignalBeforeDelivery.launch d w).initialCount c =
        m.count? (SignalBeforeDelivery.launch d w).initialCount c := by
      cases c <;> simp_all [next,Machine.count?,Machine.trace,Counter.value,List.foldl_append,Occurrence.event?,ev,issuerQuiet,Event.bump?]
    obtain ⟨f,vs,r,mem,pending,phase_⟩ := ih (fun x hx => shape x (by simp [hx])) ((same (.delivered writer) (by intro p e; cases e)).trans count_)
    refine ⟨f,none::vs,.cons ?_ ?_ ?_ ?_ r,mem,pending,phase_.trans (same phase (by intro p e; cases e))⟩
    · simp [issuerQuiet,Event.AccessibleBy,Event.accesses]
    · simp [issuerQuiet,Event.accesses]
    · simp [issuerQuiet,PendingFence]
    · exact .wait _ _ _ _ _ _ count_ (Nat.le_refl _)

private def opening (s : Config PC) (a : Agent) (x : Emission) (n : PC) : Config PC :=
  {s with history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a (some (.waiting x [] (fun _ => n)))}
private def fired (s : Config PC) (a : Agent) (x : Emission) (n : PC) (mem : DistState) : Config PC :=
  {s with
    mem := mem
    history := (opening s a x n).history ++ [.issued a x]
    pc := Function.update (opening s a x n).pc a (some (.ready n))}

private theorem turn {w p s a x pos n mem ret}
    (ready : s.pc a = some (.ready pos)) (ins : op pos = some (x,n)) (emptySeg : pos ≠ PC.read)
    (owner : x.actor.within a) (accessible : x.event.AccessibleBy (launch w p).symm x.actor)
    (free : Free s.trace) (drained : s.pending = [])
    (effect : Fire (launch w p) (opening s a x n).toMachine x mem s.pending ret) :
    Run (launch w p) s [.agent a,.agent a] (fired s a x n mem) := by
  refine .cons (t := opening s a x n) ?_ (.cons ?_ (.nil _))
  · have one := step.segment (l := launch w p) (s := s) (mem := s.mem) ready rfl
      (by simp [launch,emptySeg]) (by simp [launch,emptySeg]) (by simp [launch,emptySeg])
    simpa [launch,emptySeg,ins,opening,Next.cursor] using one
  · apply step.fire (h := x) (t := []) (k := fun _ => n) (values := [ret]) (by simp [opening]) (by simpa using owner)
    refine .cons accessible ?_ ?_ effect (.nil _)
    · rintro _ _ _ _ ⟨t,h,_⟩
      have eq : t.pending (opening s a x n).trace = 0 := by simpa [opening,Machine.trace,Occurrence.event?] using free t
      omega
    · simp [PendingFence,opening,drained]

private def a1 (w : CellWrites) (p : Addr) (m : Machine) :=
  fired (enter w p m) writer SignalBeforeDelivery.arrive .leave m.mem
private def a2 (w : CellWrites) (p : Addr) (m : Machine) :=
  fired (a1 w p m) writer (atPhase 2) .publish m.mem
private def a3 (w : CellWrites) (p : Addr) (m : Machine) :=
  fired (a2 w p m) writer notify .done (w.put m.mem flag (.of .nat 2))
private def a4 (w : CellWrites) (p : Addr) (m : Machine) :=
  fired (a3 w p m) proxy SignalBeforeDelivery.poll .read (w.put m.mem flag (.of .nat 2))

private theorem chain {P} {l : Launch P} {s m f cs tail} (r : Run l s cs m) (t : Run l m tail f) : Run l s (cs ++ tail) f := by
  induction r with
  | nil => exact t
  | cons one _ ih => exact .cons one (ih t)

private theorem actualExit {w p m v}
    (frozen : Held p v (enter w p m)) (sep : p ≠ flag) (out : p ≠ observation)
    (phase_ : m.count? (launch w p).initialCount phase = some 1) :
    ∃ xs, Run (launch w p) (enter w p m) xs (a4 w p m) ∧
      (a4 w p m).pc proxy = some (.ready .read) ∧
      (.issued writer (atPhase 2)) ∈ (a4 w p m).history ∧
      (.issued writer notify) ∈ (a4 w p m).history ∧
      (.issued proxy SignalBeforeDelivery.poll) ∈ (a4 w p m).history := by
  have r1 : Run (launch w p) (enter w p m) [.agent writer,.agent writer] (a1 w p m) := by
    apply turn (pos := .arrive) (by simp [enter,launch,Launch.initial]) rfl (by decide) (by rfl)
      (by simp [SignalBeforeDelivery.arrive,Event.AccessibleBy,Event.accesses,Bump.accesses,phase]) frozen.free frozen.drained
    apply Fire.bump _ _ 1
    intro _
    simpa [opening,enter,Machine.count?,Machine.trace,Occurrence.event?,phase] using phase_
  have i1 := runHeld sep out frozen r1
  have r2 : Run (launch w p) (a1 w p m) [.agent writer,.agent writer] (a2 w p m) := by
    apply turn (pos := .leave) (by simp [a1,fired]) rfl (by decide) (by rfl)
      (by simp [atPhase,Event.AccessibleBy,Event.accesses,phase]) i1.free i1.drained
    have inc : (opening (a1 w p m) writer (atPhase 2) .publish).count? (launch w p).initialCount phase = some 2 := by
      change some (Counter.value _ m.trace phase) = some 1 at phase_
      simp [opening,a1,enter,fired,Machine.count?,Machine.trace,Occurrence.event?,Counter.value,List.foldl_append,
        SignalBeforeDelivery.arrive,Event.bump?,SignalOp.apply,phase] at phase_ ⊢
      omega
    exact Fire.wait _ _ _ _ _ 2 inc (Nat.le_refl _)
  have i2 := runHeld sep out i1 r2
  have r3 : Run (launch w p) (a2 w p m) [.agent writer,.agent writer] (a3 w p m) := by
    apply turn (pos := .publish) (by simp [a2,fired]) rfl (by decide) (by rfl)
      (by simp [notify,Event.AccessibleBy,Event.accesses,Bump.accesses]; intro _ _ _ _ hp _; subst hp; exact ⟨trivial,Or.inr rfl⟩) i2.free i2.drained
    exact Fire.bump _ _ 0 (by intro h; cases h)
  have i3 := runHeld sep out i2 r3
  have r4 : Run (launch w p) (a3 w p m) [.agent proxy,.agent proxy] (a4 w p m) := by
    apply turn (pos := .poll) (by simp [a3,a2,a1,fired,opening,enter,launch,Launch.initial,show proxy ≠ writer by decide]) rfl (by decide) (by rfl)
      (by simp [SignalBeforeDelivery.poll,Event.AccessibleBy,Event.accesses]; intro _ _ _ _ hp _; subst hp; exact ⟨trivial,Or.inl rfl⟩) i3.free i3.drained
    exact Fire.wait _ _ _ _ _ 2 (by simp [a3,opening,fired,Machine.count?,w.read_same]) rfl
  refine ⟨_,chain r1 (chain r2 (chain r3 r4)),by simp [a4,fired],?_,?_,?_⟩
  all_goals simp [a4,a3,a2,a1,fired,opening]


private theorem host_record {w p s f} (cut : s.pc proxy = some (.ready PC.read))
    (read_ : step (launch w p) s (.agent proxy) f) :
    f.history = s.history ++ [.segment proxy {p} {observation}] := by
  cases read_ with
  | segment atPC seg _ _ ok =>
    cases Option.some.inj (cut.symm.trans atPC)
    subst seg
    simp [launch,hostSegment]
  | fire atPC _ _ => cases Option.some.inj (cut.symm.trans atPC)

open private fireHistory from bench.dist.tutorials.T04.Proofs.Completed

/-- Use a pre-publication source cut with real deliveries to exercise all 512 waits, the exit
barrier, the SET, the returning EQ and the physical host read. The queued tickets are
re-derived from the signed quiet even in this witness. -/
theorem read_witness_record {d w init cs s} (h : Bool) (i : Fin 2)
    (fresh : (init.cell flag).readAs .nat ≠ some 2) (active : h = Bool.true → d = Bool.true)
    (prefix_ : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (place : s.pc writer = some (.ready (putsCount d + 3)))
    (one : s.count? (SignalBeforeDelivery.launch d w).initialCount phase = some 1)
    (fullCount : s.count? (SignalBeforeDelivery.launch d w).initialCount (.delivered writer) = some (putsCount d)) :
    ∃ afterQuiet vs xs mid f,
      FireGroup (SignalBeforeDelivery.launch d w) writer s.toMachine (quiets d) afterQuiet vs ∧
      Run (launch w (cellAt d h Bool.true i)) (enter w (cellAt d h Bool.true i) afterQuiet) xs mid ∧
      Occurrence.issued writer (atPhase 2) ∈ mid.history ∧ Occurrence.issued writer notify ∈ mid.history ∧
      Occurrence.issued proxy SignalBeforeDelivery.poll ∈ mid.history ∧
      step (launch w (cellAt d h Bool.true i)) mid (.agent proxy) f ∧
      f.mem.cell observation = init.cell (cellAt d h Bool.false i) ∧
      f.history = (s.history ++ (quiets d).map (.issued writer)) ++
        [.segment writer ∅ ∅,.issued writer SignalBeforeDelivery.arrive,
         .segment writer ∅ ∅,.issued writer (atPhase 2),.segment writer ∅ ∅,.issued writer notify,
         .segment proxy ∅ ∅,.issued proxy SignalBeforeDelivery.poll,
         .segment proxy {cellAt d h Bool.true i} {observation}] := by
  obtain ⟨q,vs,quiet_,_,_,phase_⟩ := makeQuiets (quiets d) (m := s.toMachine) (by
    intro x hx; rcases List.mem_cons.mp hx with rfl|tail
    · exact ⟨0,rfl⟩
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp tail; exact ⟨_,rfl⟩) fullCount
  have data := beforeTail h i active prefix_ place quiet_
  obtain ⟨xs,rest,atPC,ge,set,eq⟩ := actualExit data (separation d h i).1 (separation d h i).2 (phase_.trans one)
  obtain ⟨f,read_,actual⟩ := at_host h i rfl fresh active prefix_ place quiet_ rest atPC
  refine ⟨q,vs,xs,_,f,quiet_,rest,ge,set,eq,read_,actual,?_⟩
  rw [host_record atPC read_]
  simp [a4,a3,a2,a1,opening,fired,enter,fireHistory quiet_,List.append_assoc]


theorem read_witness {d w init cs s} (h : Bool) (i : Fin 2)
    (fresh : (init.cell flag).readAs .nat ≠ some 2) (active : h = Bool.true → d = Bool.true)
    (prefix_ : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (place : s.pc writer = some (.ready (putsCount d + 3)))
    (one : s.count? (SignalBeforeDelivery.launch d w).initialCount phase = some 1)
    (fullCount : s.count? (SignalBeforeDelivery.launch d w).initialCount (.delivered writer) = some (putsCount d)) :
    ∃ afterQuiet vs xs mid f,
      FireGroup (SignalBeforeDelivery.launch d w) writer s.toMachine (quiets d) afterQuiet vs ∧
      Run (launch w (cellAt d h Bool.true i)) (enter w (cellAt d h Bool.true i) afterQuiet) xs mid ∧
      Occurrence.issued writer (atPhase 2) ∈ mid.history ∧ Occurrence.issued writer notify ∈ mid.history ∧
      Occurrence.issued proxy SignalBeforeDelivery.poll ∈ mid.history ∧
      step (launch w (cellAt d h Bool.true i)) mid (.agent proxy) f ∧
      f.mem.cell observation = init.cell (cellAt d h Bool.false i) := by
  obtain ⟨q,vs,xs,mid,f,waits,run,ge,set_,eq,read_,value,_⟩ :=
    read_witness_record h i fresh active prefix_ place one fullCount
  exact ⟨q,vs,xs,mid,f,waits,run,ge,set_,eq,read_,value⟩

set_option maxRecDepth 4096 in
/-- The width-two rank-0/pid1 case has the exact participants projected from the
two compiled b1 bodies. Thread identity, CTA counter, GE target and acquire mode all agree. -/
theorem source_roster (d : Bool) (i : Fin 512) :
    (quiets d).length = 512 ∧
    (quiets d)[i.val]? = (IssuerQuiet.participants (Repaired.sample (!d) Bool.false Bool.false))[i.val]? := by
  have actual := (IssuerQuiet.all_threads (Repaired.sample (!d) Bool.false Bool.false) i).2
  rw [actual]
  have eq : IssuerQuiet.waitFor (Repaired.sample (!d) Bool.false Bool.false) i = issuerQuiet d i.val := by
    unfold IssuerQuiet.waitFor
    rw [IssuerQuiet.target]
    cases d <;> rfl
  rw [eq]
  refine ⟨by simp [quiets],?_⟩
  obtain ⟨i,hi⟩ := i
  cases i with
  | zero => rfl
  | succ j =>
    change ((List.range 511).map (fun k => issuerQuiet d (k+1)))[j]? = some _
    rw [List.getElem?_eq_getElem (by simpa using (show j < 511 by omega))]
    simp

/-- The b1 source cut assigns the complete nonempty group to its CTA. Each emission
has its own physical caller; the signed scheduler consumes the whole waiting group. -/
def atQuiet (d : Bool) (s : Config Nat) : Config Nat :=
  {s with pc := Function.update s.pc writer (some (.waiting (issuerQuiet d 0) ((List.range 511).map fun i => issuerQuiet d (i+1))
    (fun _ => putsCount d + 3)))}

theorem quiet_step {d w} {s : Config Nat} {afterQuiet vs}
    (waits : FireGroup (SignalBeforeDelivery.launch d w) writer s.toMachine (quiets d) afterQuiet vs) :
    ∃ f, step (SignalBeforeDelivery.launch d w) (atQuiet d s) (.agent writer) f ∧
      f.toMachine = afterQuiet ∧ f.pc writer = some (.ready (putsCount d + 3)) := by
  have owns : ∀ x ∈ quiets d, x.actor.within writer := by
    intro x hx
    rcases List.mem_cons.mp hx with rfl|tail
    · rfl
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp tail; rfl
  have actual := step.fire (l := SignalBeforeDelivery.launch d w) (s := atQuiet d s) (a := writer)
    (k := fun _ => putsCount d + 3) (by simp [atQuiet]) owns waits
  exact ⟨_,actual,rfl,by simp⟩


private theorem readValue {w p s f} (cut : s.pc proxy = some (.ready PC.read))
    (read_ : step (launch w p) s (.agent proxy) f) : f.mem.cell observation = s.mem.cell p := by
  cases read_ with
  | segment atPC code _ _ ok =>
    cases Option.some.inj (cut.symm.trans atPC)
    subst code
    simp [launch,hostSegment] at ok
    subst ok; exact w.read_same ..
  | fire atPC _ _ => cases Option.some.inj (cut.symm.trans atPC)

/-- Every actual host read at that point returns the initial source word, over
arbitrary communication and exit schedules in the same staged projection. -/
theorem every_host_read {d w init cs s afterQuiet vs suffix mid f} (h : Bool) (i : Fin 2)
    (reach : (SignalBeforeDelivery.launch d w).reach = .global)
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (active : h = Bool.true → d = Bool.true)
    (prefix_ : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (place : s.pc writer = some (.ready (putsCount d + 3)))
    (waits : FireGroup (SignalBeforeDelivery.launch d w) writer s.toMachine (quiets d) afterQuiet vs)
    (exitRun : Run (launch w (cellAt d h Bool.true i)) (enter w (cellAt d h Bool.true i) afterQuiet) suffix mid)
    (atPC : mid.pc proxy = some (.ready .read))
    (actual : step (launch w (cellAt d h Bool.true i)) mid (.agent proxy) f) :
    f.mem.cell observation = init.cell (cellAt d h Bool.false i) := by
  obtain ⟨_,alt,word⟩ := at_host h i reach fresh active prefix_ place waits exitRun atPC
  exact (readValue atPC actual).trans ((readValue atPC alt).symm.trans word)

#axiomsClean every_host_read
#print_trust_assumptions every_host_read
#axiomsClean source_roster
#axiomsClean quiet_step
#axiomsClean read_witness
#print_trust_assumptions read_witness

#axiomsClean at_host
#print_trust_assumptions at_host

end VeriTile.Bench.T04.QuietHost
