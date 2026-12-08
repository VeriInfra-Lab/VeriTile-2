import bench.dist.tutorials.T05.Proofs.PhysicalStep

/-! Replay complete or partial schedules between the T05-local launch that
records physical descriptor reads and the shared pilot. -/
namespace VeriTile.Bench.T05.Aligned.Physical
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.E2ReadsFromDetermined VeriTile.Triton

/-- Each changed occurrence is the payload of a particular default-grid CTA.
The issuing actor and writes stay fixed; the descriptor supplies its reads. -/
inductive Pair (n rows cols : Nat) : Occurrence → Occurrence → Prop
  | same (o : Occurrence) : Pair n rows cols o o
  | payload (r : Fin n) (b : Fin (tiles rows cols)) : Pair n rows cols
      (.segment (Stream.tile r b) (@readsOf n rows cols r b) (@writesOf n rows cols r b))
      (.segment (Stream.tile r b) (descriptorReads r rows cols b) (@writesOf n rows cols r b))

/-- The same choices produce identical memory, cursors and pending transfers.
History positions retain their actual footprint on each side. -/
structure Correspond (n rows cols : Nat) (old phys : Config Nat) : Prop where
  mem : old.mem = phys.mem
  pc : old.pc = phys.pc
  pending : old.pending = phys.pending
  hist : List.Forall₂ (Pair n rows cols) old.history phys.history

private theorem snoc {R : α → β → Prop} {xs ys x y} (h : List.Forall₂ R xs ys) (p : R x y) :
    List.Forall₂ R (xs ++ [x]) (ys ++ [y]) := by
  induction h with
  | nil => exact .cons p .nil
  | cons h _ ih => exact .cons h ih

private theorem erased {R : Occurrence → Occurrence → Prop}
    (keep : ∀ x y, R x y → erase x = erase y) {a b : History} (h : List.Forall₂ R a b) :
    a.map erase = b.map erase := by
  induction h with
  | nil => rfl
  | cons h _ ih => simp [ih,keep _ _ h]

private theorem event_trace {u v : History} (h : u.map erase = v.map erase) :
    u.filterMap Occurrence.event? = v.filterMap Occurrence.event? := by
  have eq := congrArg (List.filterMap Occurrence.event?) h
  simpa [List.filterMap_map,Function.comp_def,erase_event] using eq

private theorem count_eq {s u : Machine} (mem : s.mem = u.mem) (tr : s.trace = u.trace) (init : Counter → Nat) (c : Counter) :
    s.count? init c = u.count? init c := by cases c <;> simp [Machine.count?,mem,tr]

private theorem shift_fire {l g : Launch Nat} {s u : Machine} {x data pend v}
    (cells : l.cells = g.cells) (init : l.initialCount = g.initialCount)
    (mem : s.mem = u.mem) (pending : s.pending = u.pending)
    (tr : s.trace = u.trace) (len : s.history.length = u.history.length)
    (fire : Fire l s x data pend v) : Fire g u x data pend v := by
  have count (c : Counter) : s.count? l.initialCount c = u.count? g.initialCount c := init ▸ count_eq mem tr _ c
  cases fire with
  | load => simpa only [mem,pending] using Fire.load (l := g) (s := u) _ _ _
  | store => simpa only [mem,pending,cells] using Fire.store (l := g) (s := u) _ _ _ _
  | update => simpa only [mem,pending,cells] using Fire.update (l := g) (s := u) _ _ _ _
  | fence => simpa only [mem,pending] using Fire.fence (l := g) (s := u) _ _
  | wait a c cmp n m old read enabled =>
    simpa only [mem,pending] using Fire.wait (l := g) (s := u) a c cmp n m old ((count c).symm.trans read) enabled
  | bump a b old read =>
    simpa only [mem,pending,cells] using Fire.bump (l := g) (s := u) a b old (fun ha => (count _).symm.trans (read ha))
  | discardAdd a p n m old read =>
    simpa only [mem,pending,cells] using Fire.discardAdd (l := g) (s := u) a p n m old ((count _).symm.trans read)
  | initiate a t sizes => simpa only [mem,pending,len] using Fire.initiate (l := g) (s := u) a t sizes

private theorem fences {s u : Machine} (maps : s.history.map erase = u.history.map erase)
    (pend : s.pending = u.pending) (x : Emission) : PendingFence s x ↔ PendingFence u x := by
  have same (i : Nat) : (s.history[i]? >>= Occurrence.event?) = (u.history[i]? >>= Occurrence.event?) := by
    have eq := congrArg (fun z : History => z[i]? >>= Occurrence.event?) maps
    simpa [List.getElem?_map,Option.bind_map,Function.comp_def] using eq
  simp only [PendingFence,PendingArrival,pend,same]

private theorem shift_group {l g : Launch Nat} {a : Agent} {s f : Machine} {es vs}
    {R : Occurrence → Occurrence → Prop} (same : ∀ o, R o o)
    (keep : ∀ x y, R x y → erase x = erase y)
    (cells : l.cells = g.cells) (init : l.initialCount = g.initialCount) (symm : l.symm = g.symm)
    (group : FireGroup l a s es f vs) {u : Machine}
    (mem : s.mem = u.mem) (pending : s.pending = u.pending) (h : List.Forall₂ R s.history u.history) :
    ∃ v, FireGroup g a u es v vs ∧ f.mem = v.mem ∧ f.pending = v.pending ∧ List.Forall₂ R f.history v.history := by
  induction group generalizing u with
  | nil => exact ⟨u,.nil _,mem,pending,h⟩
  | @cons s x data pend v xs final vs access available ordered fire rest ih =>
    have maps := erased keep h
    have tr : s.trace = u.trace := event_trace maps
    have len : s.history.length = u.history.length := by simpa using congrArg List.length maps
    have ordered' : ¬ PendingFence u x := fun h => ordered ((fences maps pending x).mpr h)
    let next : Machine := ⟨data,u.history ++ [.issued a x],pend⟩
    obtain ⟨z,nextGroup,m,p,history⟩ := ih (u := next) rfl rfl (snoc h (same _))
    exact ⟨z,.cons (symm ▸ access) (fun k p m hit => tr ▸ available k p m hit) ordered'
      (shift_fire cells init mem pending tr len fire) nextGroup,m,p,history⟩

private structure Transport (R : Occurrence → Occurrence → Prop) (l g : Launch Nat) : Prop where
  same : ∀ o, R o o
  keep : ∀ x y, R x y → erase x = erase y
  cells : l.cells = g.cells
  init : l.initialCount = g.initialCount
  symm : l.symm = g.symm
  next : ∀ a, (l.program a).next = (g.program a).next
  owner : ∀ a pc, ((l.program a).segment pc).agent = ((g.program a).segment pc).agent
  action : ∀ a pc, ((l.program a).segment pc).run = ((g.program a).segment pc).run
  history : ∀ a pc m, let pre := (l.program a).segment pc
                       let post := (g.program a).segment pc
                       R (.segment a (pre.reads m) (pre.writes m)) (.segment a (post.reads m) (post.writes m))
  access : ∀ a pc m p, p ∈ ((g.program a).segment pc).reads m ∪ ((g.program a).segment pc).writes m →
                       AccessibleAt g.symm a p

private theorem move_step {l g : Launch Nat} {R : Occurrence → Occurrence → Prop}
    (T : Transport R l g) {s f u : Config Nat} {ch} (st : step l s ch f)
    (mem : s.mem = u.mem) (pc : s.pc = u.pc) (pend : s.pending = u.pending)
    (history : List.Forall₂ R s.history u.history) (quiet : ∀ p, ¬ InFlight u.trace p) (clear : s.pending = []) :
    ∃ z, step g u ch z ∧ f.mem = z.mem ∧ f.pc = z.pc ∧ f.pending = z.pending ∧
      List.Forall₂ R f.history z.history := by
  cases st with
  | @segment a k seg data atPC code own access ok =>
    subst seg
    have go : ((g.program a).segment k).run u.mem = some data := by rw [← mem,← T.action]; exact ok
    have vis : ∀ p, p ∈ ((g.program a).segment k).reads u.mem ∪ ((g.program a).segment k).writes u.mem →
        AccessibleAt g.symm a p ∧ ¬ InFlight u.trace p := fun p hit => ⟨T.access _ _ _ _ hit,quiet p⟩
    refine ⟨_,step.segment (pc ▸ atPC) rfl ((T.owner a k).symm.trans own) vis go,rfl,?_,pend,?_⟩
    · change Function.update s.pc a _ = Function.update u.pc a _
      rw [pc,T.next,mem]
    · exact snoc history (mem ▸ T.history a k s.mem)
  | @fire a x xs k final vs atPC own events =>
    obtain ⟨v,group,vm,vp,vh⟩ := shift_group T.same T.keep T.cells T.init T.symm events mem pend history
    exact ⟨_,step.fire (pc ▸ atPC) own group,vm,by change Function.update s.pc _ _ = Function.update u.pc _ _; rw [pc],vp,vh⟩
  | @deliver pre post o b old h _ _ _ _ _ _ => rw [clear] at h; simp at h

private noncomputable abbrev orig (n lanes rows cols : Nat) (w : CellWrites) := launch Bool.true n lanes rows cols w
private inductive SegPair (n rows cols : Nat) : Agent → Segment → Segment → Prop
  | same (a seg) : SegPair n rows cols a seg seg
  | payload (r : Fin n) (b : Fin (tiles rows cols)) : SegPair n rows cols (Stream.tile r b)
      (encodedTileSeg rows cols r b) (physicalTileSeg r rows cols b)

private theorem segments (n lanes rows cols : Nat) (w : CellWrites) (a : Agent) (k : Nat) :
    SegPair n rows cols a (((orig n lanes rows cols w).program a).segment k)
      (((physicalLaunch n lanes rows cols w).program a).segment k) := by
  cases hd : decode n lanes rows cols a with
  | none => simpa [physicalLaunch,hd] using SegPair.same (n := n) (rows := rows) (cols := cols) a _
  | some role =>
    obtain rfl := (owner_of_decode hd).symm
    cases role with
    | copy r => simpa [physicalLaunch,decode_owner] using SegPair.same (n := n) (rows := rows) (cols := cols) _ _
    | lane r t => simpa [physicalLaunch,decode_owner] using SegPair.same (n := n) (rows := rows) (cols := cols) _ _
    | tile r b =>
      cases k with
      | zero => simp only [physicalLaunch,decode_owner]; apply SegPair.same
      | succ k =>
        cases k with
        | zero => simpa [orig,launch,physicalLaunch,agentProgram,decode_owner,Role.segment] using
                    SegPair.payload r b
        | succ k => simp only [physicalLaunch,decode_owner]; apply SegPair.same

open private segmentAccessible from tests.lean.dist.Tutorial05Completes in
private theorem old_access (n lanes rows cols : Nat) (w : CellWrites) (a : Agent) (k : Nat) (m : DistState) (p : Addr)
    (hit : p ∈ (((orig n lanes rows cols w).program a).segment k).reads m ∪
        (((orig n lanes rows cols w).program a).segment k).writes m) : AccessibleAt symmetric a p := by
  cases hd : decode n lanes rows cols a with
  | none => simp [orig,launch,agentProgram,hd,emptySeg] at hit
  | some role =>
    obtain rfl := (owner_of_decode hd).symm
    apply segmentAccessible role k m
    simpa [orig,launch,agentProgram] using hit

private theorem new_access {n rows cols} {a k0 k1} (link : SegPair n rows cols a k0 k1)
    (m : DistState) (p : Addr) (old : p ∈ k0.reads m ∪ k0.writes m → AccessibleAt symmetric a p)
    (hit : p ∈ k1.reads m ∪ k1.writes m) : AccessibleAt symmetric a p := by
  cases link with
  | same => exact old hit
  | payload r b => rcases hit with ⟨src,_,i,j,_,rfl⟩|⟨u,_,rfl⟩ <;> exact ⟨trivial,.inl rfl⟩

private theorem pair_history {n rows cols} {a k0 k1} (link : SegPair n rows cols a k0 k1) (m : DistState) :
    Pair n rows cols (.segment a (k0.reads m) (k0.writes m)) (.segment a (k1.reads m) (k1.writes m)) := by
  cases link with
  | same => exact .same _
  | payload r b => exact .payload r b

private theorem Pair.erase_eq (pair : Pair n rows cols x y) : erase x = erase y := by cases pair <;> rfl

private theorem SegPair.fields {n rows cols a l g} (h : SegPair n rows cols a l g) :
    l.agent = g.agent ∧ l.run = g.run := by cases h <;> exact ⟨rfl,rfl⟩

private theorem forward (n lanes rows cols : Nat) (w : CellWrites) :
    Transport (Pair n rows cols) (orig n lanes rows cols w) (physicalLaunch n lanes rows cols w) where
  same := Pair.same
  keep := fun _ _ h => h.erase_eq
  cells := rfl
  init := rfl
  symm := rfl
  next _ := rfl
  owner a k := (segments n lanes rows cols w a k).fields.1
  action a k := (segments n lanes rows cols w a k).fields.2
  history a k := pair_history (segments n lanes rows cols w a k)
  access a k m p := new_access (segments n lanes rows cols w a k) m p (old_access _ _ _ _ w a k m p)

private theorem backward (n lanes rows cols : Nat) (w : CellWrites) :
    Transport (flip (Pair n rows cols)) (physicalLaunch n lanes rows cols w) (orig n lanes rows cols w) where
  same := Pair.same
  keep := fun _ _ h => Pair.erase_eq h |>.symm
  cells := rfl
  init := rfl
  symm := rfl
  next _ := rfl
  owner a k := ((forward n lanes rows cols w).owner a k).symm
  action a k := ((forward n lanes rows cols w).action a k).symm
  history a k := pair_history (segments n lanes rows cols w a k)
  access a k m p := old_access _ _ _ _ w a k m p

variable {n lanes rows cols : Nat} {w : CellWrites} {initial : DistState}

private theorem Correspond.trace {s u} (h : Correspond n rows cols s u) : s.trace = u.trace :=
  event_trace (erased (fun _ _ h => Pair.erase_eq h) h.hist)

private theorem forward_step {s u f cs ch}
    (prefixRun : Run (orig n lanes rows cols w) ((orig n lanes rows cols w).initial initial) cs s)
    (h : Correspond n rows cols s u) (st : step (orig n lanes rows cols w) s ch f) :
    ∃ v, step (physicalLaunch n lanes rows cols w) u ch v ∧ Correspond n rows cols f v := by
  obtain ⟨v,moved,mem,pc,pend,hist⟩ := move_step (forward n lanes rows cols w) st h.mem h.pc h.pending h.hist
    (fun p => h.trace ▸ quiet_free (reachableQuiet prefixRun) p) (reachableShape prefixRun).pending
  exact ⟨v,moved,mem,pc,pend,hist⟩

private theorem backward_step {s u f cs ch}
    (prefixRun : Run (orig n lanes rows cols w) ((orig n lanes rows cols w).initial initial) cs s)
    (h : Correspond n rows cols s u) (st : step (physicalLaunch n lanes rows cols w) u ch f) :
    ∃ v, step (orig n lanes rows cols w) s ch v ∧ Correspond n rows cols v f := by
  obtain ⟨v,moved,mem,pc,pend,hist⟩ := move_step (backward n lanes rows cols w) st h.mem.symm h.pc.symm
    h.pending.symm (List.Forall₂.flip h.hist) (quiet_free (reachableQuiet prefixRun))
    (h.pending.symm.trans (reachableShape prefixRun).pending)
  exact ⟨v,moved,mem.symm,pc.symm,pend.symm,hist.flip⟩

/-- Every finite pilot schedule replays with each choice unchanged in the
candidate launch, from its own initial state. No input placement is needed. -/
theorem run_from_pilot {cs f}
    (run : Run (launch Bool.true n lanes rows cols w) ((launch Bool.true n lanes rows cols w).initial initial) cs f) :
    ∃ z, Run (physicalLaunch n lanes rows cols w) ((physicalLaunch n lanes rows cols w).initial initial) cs z ∧
      Correspond n rows cols f z := by
  have go {s u f tail} (run : Run (orig n lanes rows cols w) s tail f) {pre}
      (pr : Run (orig n lanes rows cols w) ((orig n lanes rows cols w).initial initial) pre s)
      (h : Correspond n rows cols s u) :
      ∃ z, Run (physicalLaunch n lanes rows cols w) u tail z ∧ Correspond n rows cols f z := by
    induction run generalizing u pre with
    | nil => exact ⟨u,.nil _,h⟩
    | cons st _ ih =>
      obtain ⟨v,one,related⟩ := forward_step pr h st
      obtain ⟨z,rest,fin⟩ := ih (appendRuns' pr (.cons st (.nil _))) related
      exact ⟨z,.cons one rest,fin⟩
  exact go run (.nil _) ⟨rfl,rfl,rfl,.nil⟩

/-- Every finite candidate schedule replays in the original pilot at the
same choices, preserving its memory, cursors and every issued event. -/
theorem run_to_pilot {cs f}
    (run : Run (physicalLaunch n lanes rows cols w) ((physicalLaunch n lanes rows cols w).initial initial) cs f) :
    ∃ z, Run (launch Bool.true n lanes rows cols w) ((launch Bool.true n lanes rows cols w).initial initial) cs z ∧
      Correspond n rows cols z f := by
  have go {s u f tail} (run : Run (physicalLaunch n lanes rows cols w) u tail f) {pre}
      (pr : Run (orig n lanes rows cols w) ((orig n lanes rows cols w).initial initial) pre s)
      (h : Correspond n rows cols s u) :
      ∃ z, Run (orig n lanes rows cols w) s tail z ∧ Correspond n rows cols z f := by
    induction run generalizing s pre with
    | nil => exact ⟨s,.nil _,h⟩
    | cons st _ ih =>
      obtain ⟨v,one,related⟩ := backward_step pr h st
      obtain ⟨z,rest,fin⟩ := ih (appendRuns' pr (.cons one (.nil _))) related
      exact ⟨z,.cons one rest,fin⟩
  exact go run (.nil _) ⟨rfl,rfl,rfl,.nil⟩

/-- Replaying a schedule preserves the exact signed terminal condition. -/
theorem Correspond.complete_iff {s u} (h : Correspond n rows cols s u) : Complete s ↔ Complete u := by
  simp only [Complete,h.pc,h.pending]

/-- For initialized data and enough physical K11 lanes the candidate has a
completing schedule from its own initial state. -/
theorem complete_run {x : RankTensor n (Fin (n*rows) × Fin cols)} (fits : n ≤ lanes) (init : Initial x initial) :
    ∃ cs f, Run (physicalLaunch n lanes rows cols w) ((physicalLaunch n lanes rows cols w).initial initial) cs f ∧ Complete f := by
  obtain ⟨cs,s,run,done⟩ := ScheduleProof.completeRun fits w init
  obtain ⟨f,moved,rel⟩ := run_from_pilot run
  exact ⟨cs,f,moved,rel.complete_iff.mp done⟩

#axiomsClean run_from_pilot
#axiomsClean run_to_pilot
#axiomsClean complete_run

private theorem blocked {s u} {a es} (h : Correspond n rows cols s u)
    (blocked : BlockedGroup (orig n lanes rows cols w) a s.toMachine es) :
    BlockedGroup (physicalLaunch n lanes rows cols w) a u.toMachine es := by
  obtain ⟨pre,x,post,mid,vs,split,group,acc,available,why⟩ := blocked
  let T := forward n lanes rows cols w
  obtain ⟨v,moved,mem,pend,hist⟩ := shift_group T.same T.keep T.cells T.init T.symm group h.mem h.pending h.hist
  have maps := erased T.keep hist
  have traces : mid.trace = v.trace := event_trace maps
  refine ⟨pre,x,post,v,vs,split,moved,acc,fun k p m hit => traces ▸ available k p m hit,?_⟩
  rcases why with fenced | ⟨c,cmp,n,mode,old,data,ev,read,disabled⟩
  · exact Or.inl ((fences maps pend x).mp fenced)
  · exact .inr ⟨c,cmp,n,mode,old,data,ev,(count_eq mem traces _ c).symm.trans read,disabled⟩

/-- A missing transition due to an unsatisfied wait remains a well-formed
blocked group. No initialized candidate execution reaches a fault. -/
theorem no_fault {x : RankTensor n (Fin (n*rows) × Fin cols)} (init : Initial x initial) (fits : n ≤ lanes)
    {cs f} (run : Run (physicalLaunch n lanes rows cols w) ((physicalLaunch n lanes rows cols w).initial initial) cs f) :
    ¬ Fault (physicalLaunch n lanes rows cols w) f := by
  obtain ⟨s,old,h⟩ := run_to_pilot run
  rintro (⟨a,cur,p,stuck,reason⟩ | ⟨o,ho,_⟩)
  swap
  · rw [← h.pending, (reachableShape old).pending] at ho; cases ho
  apply Progress.noFault init (fun pr => copyBeforeTile init fits pr) old
  refine .inl ⟨a,cur,h.pc ▸ p,?_,?_⟩
  · rintro ⟨v,st⟩
    obtain ⟨z,st',_⟩ := forward_step old h st
    exact stuck ⟨z,st'⟩
  · cases cur with
    | ready => trivial
    | waiting => rintro ⟨own,b⟩; exact reason ⟨own,blocked h b⟩

private theorem SegPair.footprints {n rows cols a l g} (h : SegPair n rows cols a l g) (old : l.FootprintSound) :
    g.FootprintSound := by
  cases h with
  | same => exact old
  | payload => exact physicalTileSeg_sound _ _ _ _

private theorem programs {cs f} (run : Run (physicalLaunch n lanes rows cols w)
    ((physicalLaunch n lanes rows cols w).initial initial) cs f) (x : Occurrence) (hx : x ∈ f.history) :
    x.program? = some x.owner := by
  obtain ⟨s,old,h⟩ := run_to_pilot run
  have maps := erased (fun _ _ h => Pair.erase_eq h) h.hist
  obtain ⟨y,hy,eq⟩ := List.mem_map.mp (maps ▸ (List.mem_map_of_mem (f := erase) hx))
  have origin := (reachableShape old).programs y hy
  have program := congrArg Occurrence.program? eq
  have owner := congrArg Occurrence.owner eq
  have erOwner (o : Occurrence) : (erase o).owner = o.owner := by cases o <;> rfl
  simp only [erase_program] at program
  simp only [erOwner] at owner
  exact program.symm.trans (origin.trans (congrArg some owner))

/-- The candidate has sound footprints and well-formed program paths at every
reachable history, including the added physical reads of partial row CTAs. -/
theorem sound (n lanes rows cols : Nat) (w : CellWrites) : SoundLaunch (physicalLaunch n lanes rows cols w) where
  localNext := by
    intro a pc s t eq
    cases hd : decode n lanes rows cols a <;> simp [physicalLaunch,launch,agentProgram,hd]
  footprints a pc := (segments n lanes rows cols w a pc).footprints ((Whole.sound Bool.true n lanes rows cols w).footprints a pc)
  pidLength := (Whole.sound Bool.true n lanes rows cols w).pidLength
  groups := (Whole.sound Bool.true n lanes rows cols w).groups
  nestedPath := by
    intro s cs f run x hx y hy a px py
    rw [programs run x hx] at px; rw [programs run y hy] at py
    rw [Option.some.inj px,Option.some.inj py]
    exact .inl (VeriTile.Tests.FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t ox oy a b px py
    rw [programs run x hx] at px; rw [programs run y hy] at py
    exact (Option.some.inj px).symm.trans (ox.trans (oy.symm.trans (Option.some.inj py)))
  rosters := by
    -- #818 B: the physical run has the trace of a pilot run, and the same roster.
    intro σ cs f run
    obtain ⟨z, old, h⟩ := run_to_pilot run
    rw [← h.trace]
    exact (Whole.sound Bool.true n lanes rows cols w).rosters σ cs z old

#axiomsClean no_fault
#axiomsClean sound
#print_trust_assumptions no_fault
end VeriTile.Bench.T05.Aligned.Physical
