import bench.dist.tutorials.T08.Proofs.CounterPublication

namespace VeriTile.Bench.T08.K19Repair.Scheduled
open VeriTile.Triton VeriTile.Dist
noncomputable section

def actor (which : Bool) := Overlap.worker (pidFor which)

inductive PC where
  | tile (which : Bool)
  | publish (which : Bool) (evt : Event)
  | stop

/-- Resume the compiled source continuation with the word that the scheduler's
actual RMW returned, including the early no-notify branch. -/
def resume (q : Bool) : List (Option MemCell) → PC
  | some old :: _ => match inspect 0 (pidFor q) 0 old with
    | some (_,_,some ev) => .publish q ev
    | _ => .stop
  | _ => .stop

theorem resume_zero (q : Bool) : resume q [some (.of .nat 0)] = .stop := by
  cases q <;> simp [resume,pidFor,source_returns.1,source_returns.2.2.1]

theorem resume_one (q : Bool) : resume q [some (.of .nat 1)] = .publish q (Publication.set 0 0) := by
  cases q <;> simp [resume,pidFor,source_returns.2.1,source_returns.2.2.2.1]

def idle (a : Agent) : Segment := ⟨a,some,fun _ => ∅,fun _ => ∅⟩

def launch (stores : Bool → Segment) (w : CellWrites) : Launch PC where
  program a := ⟨fun pc => match pc with | .tile q => stores q | _ => idle a,
    fun pc _ => match pc with
      | .tile q => match emission (pidFor q) 0 with
        | some source => .emitGroup source [] (resume q)
        | none => .finish
      | .publish q ev => .emitGroup ⟨actor q,ev,.noValue⟩ [] (fun _ => .stop)
      | .stop => .finish⟩
  start a := if a = actor Bool.false then some (.tile Bool.false) else if a = actor Bool.true then some (.tile Bool.true) else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def counted (w : CellWrites) (m : DistState) (q : Bool) :=
  w.put m Overlap.counter (transform (pidFor q) 0 (m.cell Overlap.counter))

private def parked (s : Config PC) (a : Agent) (rs ws : Set Addr) (m : DistState) (e : Emission)
    (cont : List (Option MemCell) → PC) : Config PC :=
  {s with mem := m, history := s.history ++ [.segment a rs ws],pc := Function.update s.pc a (some (.waiting e [] cont))}
private def fired (s : Config PC) (a : Agent) (e : Emission) (pc : PC) (m : DistState) : Config PC :=
  {s with mem := m,history := s.history ++ [.issued a e],pc := Function.update s.pc a (some (.ready pc))}

private theorem parked_step {l : Launch PC} (s : Config PC) (a : Agent) (pc : PC) (seg : Segment)
    (e : Emission) (k : List (Option MemCell) → PC) (out : DistState)
    (on : s.pc a = some (.ready pc)) (owner : seg.agent = a) (code : (l.program a).segment pc = seg)
    (next_ : (l.program a).next pc s.mem = .emitGroup e [] k) (ran : seg.run s.mem = some out)
    (ok : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm a p ∧ ¬InFlight s.trace p) :
    step l s (.agent a) (parked s a (seg.reads s.mem) (seg.writes s.mem) out e k) := by
  simpa [parked,next_,Next.cursor] using @step.segment _ l s a pc seg out on code.symm owner ok ran

private theorem issue_step {l : Launch PC} (s : Config PC) (a : Agent) (e : Emission)
    (cont : List (Option MemCell) → PC) (v : Option MemCell) (out : DistState)
    (on : s.pc a = some (.waiting e [] cont)) (owner : e.actor.within a)
    (access : e.event.AccessibleBy l.symm e.actor) (free : ∀ p, ¬ InFlight s.trace p)
    (empty : s.pending = []) (effect : Fire l s.toMachine e out s.pending v) :
    step l s (.agent a) (fired s a e (cont [v]) out) := by
  exact step.fire (k := cont) (values := [v]) on (by intro x h; simp at h; subst x; exact owner)
    (.cons access (fun _ p _ _ => free p) (by rintro (⟨x,h,_⟩ | ⟨_,x,h,_⟩) <;> simp [empty] at h) effect (.nil _))

private theorem actor_ne (q : Bool) : actor q ≠ actor (!q) := by cases q <;> decide
private theorem self (q : Bool) : (actor q).within (actor q) := by cases q <;> rfl
private theorem rmw_access (symm : RegionName → Bool) (q : Bool) : (rmw q).event.AccessibleBy symm (rmw q).actor := by
  intro k p md h
  simp [rmw,update,Event.accesses] at h
  obtain ⟨_,rfl,_⟩ := h
  exact ⟨trivial,Or.inl rfl⟩

def publicationHistory (ss : Bool → Segment) (q : Bool) (init m1 : DistState) : History :=
  [.segment (actor q) ((ss q).reads init) ((ss q).writes init), .issued (actor q) (rmw q),
   .segment (actor (!q)) ((ss (!q)).reads m1) ((ss (!q)).writes m1),
   .issued (actor (!q)) (rmw (!q)), .segment (actor (!q)) ∅ ∅, .issued (actor (!q)) (signal (!q))]

/-- The two compiled producer continuations in an S4 launch starting at their
store cuts. The caller supplies and runs the two source segments. The six
choices include the empty preparation of the conditional SET. Positions 0/2
are the real segment footprints, 1/3 the two returning ADDs, and 5 the SET. -/
theorem run_of_stores (ss : Bool → Segment) (w : CellWrites) (q : Bool) (init ma mb : DistState)
    (owns : ∀ i, (ss i).agent = actor i)
    (firstStore : (ss q).run init = some ma)
    (secondStore : (ss (!q)).run (counted w ma q) = some mb)
    (accessA : ∀ p ∈ (ss q).reads init ∪ (ss q).writes init, AccessibleAt (fun _ => Bool.false) (actor q) p)
    (accessB : ∀ p ∈ (ss (!q)).reads (counted w ma q) ∪ (ss (!q)).writes (counted w ma q),
      AccessibleAt (fun _ => Bool.false) (actor (!q)) p)
    (count0 : ma.cell Overlap.counter = .of .nat 0) (count1 : mb.cell Overlap.counter = .of .nat 1) :
    ∃ cs f, Run (launch ss w) ((launch ss w).initial init) cs f ∧ cs.length = 6 ∧
      f.mem = w.put (counted w mb (!q)) Overlap.ready (.of .nat 1) ∧
      f.history = publicationHistory ss q init (counted w ma q) := by
  let l := launch ss w
  let start := l.initial init
  let a := actor q
  let b := actor (!q)
  let m1 := counted w ma q
  let m2 := counted w mb (!q)
  let s1 := parked start a ((ss q).reads init) ((ss q).writes init) ma (rmw q) (resume q)
  let s2 := fired s1 a (rmw q) .stop m1
  let s3 := parked s2 b ((ss (!q)).reads m1) ((ss (!q)).writes m1) mb (rmw (!q)) (resume (!q))
  let s4 := fired s3 b (rmw (!q)) (.publish (!q) (Publication.set 0 0)) m2
  let s5 := parked s4 b ∅ ∅ m2 (signal (!q)) (fun _ => .stop)
  let s6 := fired s5 b (signal (!q)) .stop (w.put m2 Overlap.ready (.of .nat 1))
  refine ⟨[.agent a,.agent a,.agent b,.agent b,.agent b,.agent b],s6,?_,rfl,rfl,rfl⟩
  have atA : start.pc a = some (.ready (.tile q)) := by cases q <;> rfl'
  have atB : start.pc b = some (.ready (.tile (!q))) := by cases q <;> rfl'
  have different : b ≠ a := (actor_ne q).symm
  refine .cons (t := s1) (parked_step start a (.tile q) (ss q) _ _ ma atA (owns q) rfl (by simp [launch,actual_rmw]) firstStore ?_) ?_
  · intro p h; exact ⟨accessA p h,by simp [start,Launch.initial,Machine.trace,InFlight,Transfer.pending]⟩
  have old0 := @Fire.update PC l s1.toMachine a Overlap.counter (.atomic .gpu .acqRel) (transform (pidFor q) 0)
  rw [show s1.mem.cell Overlap.counter = .of .nat 0 from count0] at old0
  have fire0 := issue_step (l := l) s1 a (rmw q) (resume q) (some (.of .nat 0)) m1 (by simp [s1,parked]) (self q) (rmw_access _ _) (by
    intro p; simp [s1,parked,start,Launch.initial,Machine.trace,InFlight,Transfer.pending,Occurrence.event?]) rfl (by simpa [m1,counted,count0] using old0)
  rw [resume_zero] at fire0
  refine .cons fire0 (.cons (t := s3) (parked_step s2 b (.tile (!q)) (ss (!q)) _ _ mb ?_ (owns _) rfl (by simp [launch,actual_rmw]) secondStore ?_) ?_)
  · simpa [s2,s1,parked,fired,different] using atB
  · intro p h; exact ⟨accessB p h,by simp [s2,s1,parked,fired,start,Launch.initial,Machine.trace,InFlight,Transfer.pending,Occurrence.event?,rmw,update]⟩
  have old1 := @Fire.update PC l s3.toMachine b Overlap.counter (.atomic .gpu .acqRel) (transform (pidFor (!q)) 0)
  rw [show s3.mem.cell Overlap.counter = .of .nat 1 from count1] at old1
  have fire1 := issue_step (l := l) s3 b (rmw (!q)) (resume (!q)) (some (.of .nat 1)) m2 (by simp [s3,parked]) (self _) (rmw_access _ _) (by
    intro p; simp [s3,s2,s1,parked,fired,start,Launch.initial,Machine.trace,InFlight,Transfer.pending,Occurrence.event?,rmw,update]) rfl (by simpa [m2,counted,count1] using old1)
  rw [resume_one] at fire1
  refine .cons fire1 (.cons (t := s5) (parked_step s4 b (.publish (!q) (Publication.set 0 0)) (idle b) _ _ m2 (by simp [s4,fired]) rfl rfl rfl rfl (by simp [idle])) ?_)
  apply Run.cons (t := s6) ?_ (.nil _)
  apply issue_step (l := l) s5 b (signal (!q)) (fun _ => .stop) none (w.put m2 Overlap.ready (.of .nat 1)) (by simp [s5,parked]) (self _)
  · intro k p md h; simp [signal,Publication.set,Event.accesses,Bump.accesses] at h
    obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
  · intro p; simp [s5,s4,s3,s2,s1,parked,fired,start,Launch.initial,Machine.trace,InFlight,Transfer.pending,Occurrence.event?,rmw,update]
  · rfl
  · exact Fire.bump _ _ 0 (by intro h; cases h)

/-- In the scheduled history, each CTA's own descriptor store precedes the
ready SET. Its write footprint contains the discharged representative lane,
and the other tile's store cannot alter the synchronization counter. -/
theorem stores_before_ready {P} (l : Launch P) (ss : Bool → Segment) (q : Bool) (init m1 : DistState)
    (wroteA : payload q ∈ (ss q).writes init) (wroteB : payload (!q) ∈ (ss (!q)).writes m1)
    (counterFree : Overlap.counter ∉ (ss (!q)).writes m1) :
    let h := publicationHistory ss q init m1
    (∃ x, h[0]? = some x ∧ x.access (payload q) .store .plain) ∧ HB l h (payload q) 0 5 ∧
    (∃ x, h[2]? = some x ∧ x.access (payload (!q)) .store .plain) ∧ HB l h (payload (!q)) 2 5 := by
  let h := publicationHistory ss q init m1
  obtain ⟨physical,ordered⟩ := store_before_publish l h (payload q) 0 0 ⟨0,[pidFor q]⟩ ⟨0,[pidFor (!q)]⟩
    rfl rfl 0 1 3 5 ((ss q).reads init) ((ss q).writes init) wroteA rfl _ _ rfl rfl rfl
    (by decide) (by decide) (by decide) (by
      intro k x lo hi item; have eq : k = 2 := by omega
      subst k; simp [h,publicationHistory] at item; subst x
      intro kind mode acc writes; cases kind <;> cases mode <;> simp [Occurrence.access,AccessKind.writes] at acc writes
      all_goals exact False.elim (counterFree acc))
  refine ⟨physical,ordered,⟨_,rfl,wroteB⟩,.single ⟨_,_,rfl,rfl,by decide,Or.inl ⟨actor (!q),rfl,rfl⟩⟩⟩

#axiomsClean stores_before_ready
#axiomsClean run_of_stores
end
end VeriTile.Bench.T08.K19Repair.Scheduled
