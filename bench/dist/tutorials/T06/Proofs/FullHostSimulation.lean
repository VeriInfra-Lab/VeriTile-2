import bench.dist.tutorials.T06.Proofs.FullHostPadding

/-! Unsigned #1536. Simulation of the active part of a T06 launch.
Masked programs add only acquires. Independent steps can shift an outstanding
transfer's ticket, including during an enabled or blocked group. -/
namespace VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Dist VeriTile.Triton
open private bumpMem deliverMemory from VeriTile.Dist.Exec

structure Same (l u : Launch Nat) : Prop where
  cells : u.cells = l.cells
  symm : u.symm = l.symm
  initial : u.initialCount = l.initialCount
  reach : u.reach = l.reach
  roster : u.roster = l.roster

structure Sim (s t : Machine) (f : Nat → Nat) : Prop where
  pad : Pad s.history t.history f
  mem : t.mem = s.mem
  pend : t.pending = s.pending.map (ticket f)
  past : ∀ o ∈ s.pending, o.start < s.history.length

namespace Sim
variable {s t : Machine} {f : Nat → Nat} {l u : Launch Nat} {x : Emission}

theorem trace (p : Sim s t f) : More s.trace t.trace := p.pad.trace

theorem count (p : Sim s t f) (q : Same l u) (c : Counter) :
    t.count? u.initialCount c = s.count? l.initialCount c := by
  cases c <;> simp [Machine.count?, q.initial, p.trace.value, p.mem]

theorem fenced (p : Sim s t f) (a b : Outstanding) :
    FencedBefore t (ticket f a) (ticket f b) ↔ FencedBefore s a b := by
  constructor
  · rintro ⟨na,nb,⟨who,i,m,ca,cb,ai,ib,ev⟩,dst⟩
    obtain ⟨j,rfl,ev'⟩ := p.pad.event_back ev
    exact ⟨na,nb,⟨who,j,m,ca,cb,p.pad.mono.lt_iff_lt.mp ai,p.pad.mono.lt_iff_lt.mp ib,ev'⟩,dst⟩
  · rintro ⟨na,nb,⟨who,i,m,ca,cb,ai,ib,ev⟩,dst⟩
    exact ⟨na,nb,⟨who,f i,m,ca,cb,p.pad.mono ai,p.pad.mono ib,p.pad.event ev⟩,dst⟩

theorem pending (p : Sim s t f) (x : Emission) : PendingFence t x ↔ PendingFence s x := by
  unfold PendingFence PendingArrival
  rw [p.pend]
  constructor
  · rintro (⟨old,mem,i,m,b,a,r,na,cov,lt,ev,rest⟩ | ⟨kind,old,mem,more⟩)
    · obtain ⟨o,ho,rfl⟩ := List.mem_map.mp mem
      obtain ⟨j,rfl,ev'⟩ := p.pad.event_back ev
      exact .inl ⟨o,ho,j,m,b,a,r,na,cov,p.pad.mono.lt_iff_lt.mp lt,ev',rest⟩
    · obtain ⟨o,ho,rfl⟩ := List.mem_map.mp mem
      exact .inr ⟨kind,o,ho,more⟩
  · rintro (⟨o,mem,i,m,b,a,r,na,cov,lt,ev,rest⟩ | ⟨kind,o,mem,more⟩)
    · exact .inl ⟨ticket f o,List.mem_map_of_mem mem,f i,m,b,a,r,na,cov,p.pad.mono lt,p.pad.event ev,rest⟩
    · exact .inr ⟨kind,ticket f o,List.mem_map_of_mem mem,more⟩

theorem idle (p : Sim s t f) {x : Occurrence} (e : Passive x) :
    Sim s {t with history := t.history ++ [x]} (Pad.skip s.history f) where
  pad := p.pad.idle e
  mem := p.mem
  past := p.past
  pend := by
    refine p.pend.trans (List.map_congr_left ?_)
    intro o ho
    simp [ticket, Pad.skip, p.past o ho]

theorem active (p : Sim s t f) (a : Agent) (r w : Set Addr) (mem : DistState) :
    Sim {s with mem, history := s.history ++ [.segment a r w]}
        {t with mem, history := t.history ++ [.segment a r w]} f where
  pad := p.pad.snoc (.segment a r w) (by intros; contradiction)
  mem := rfl
  pend := p.pend
  past := by
    intro o ho
    simpa only [List.length_append, List.length_singleton] using Nat.lt_succ_of_lt (p.past o ho)

theorem forwardFire (p : Sim s t f) (q : Same l u) {m pend v} (fire : Fire l s x m pend v) :
    Fire u t x m (pend.map (ticket f)) v := by
  cases fire with
  | load a w mode => simpa [p.mem,p.pend] using Fire.load (l := u) (s := t) a w mode
  | store a w mode value => simpa [q.cells,p.mem,p.pend] using Fire.store (l := u) (s := t) a w mode value
  | update a w mode op => simpa [q.cells,p.mem,p.pend] using Fire.update (l := u) (s := t) a w mode op
  | fence a mode => simpa [p.mem,p.pend] using Fire.fence (l := u) (s := t) a mode
  | wait a c cmp n mode old read ok =>
    have h := Fire.wait (l := u) (s := t) a c cmp n mode old ((p.count q c).trans read) ok
    simpa [p.mem,p.pend] using h
  | bump a b old read =>
    have h := Fire.bump (l := u) (s := t) a b old (fun hadd => (p.count q _).trans (read hadd))
    simpa [q.cells,p.mem,p.pend] using h
  | discardAdd a w n mode old read =>
    have h := Fire.discardAdd (l := u) (s := t) a w n mode old ((p.count q _).trans read)
    simpa [q.cells,p.mem,p.pend] using h
  | initiate a tr sizes =>
    simpa [ticket,p.mem,p.pend,p.pad.last] using Fire.initiate (l := u) (s := t) a tr sizes

theorem backwardFire (p : Sim s t f) (q : Same l u) {m pend v} (fire : Fire u t x m pend v) :
    ∃ ps, Fire l s x m ps v ∧ pend = ps.map (ticket f) := by
  cases fire with
  | load a w mode => rw [p.mem]; exact ⟨_, .load a w mode, p.pend⟩
  | store a w mode value => rw [p.mem,q.cells]; exact ⟨_,.store a w mode value,p.pend⟩
  | update a w mode op => rw [p.mem,q.cells]; exact ⟨_,.update a w mode op,p.pend⟩
  | fence a mode => rw [p.mem]; exact ⟨_, .fence a mode,p.pend⟩
  | wait a c cmp n mode old read ok =>
    rw [p.mem]
    exact ⟨_,.wait a c cmp n mode old ((p.count q c).symm.trans read) ok,p.pend⟩
  | bump a b old read =>
    rw [q.cells,p.mem]
    exact ⟨_,.bump a b old (fun hadd => (p.count q _).symm.trans (read hadd)),p.pend⟩
  | discardAdd a w n mode old read =>
    rw [q.cells,p.mem]
    exact ⟨_,.discardAdd a w n mode old ((p.count q _).symm.trans read),p.pend⟩
  | initiate a tr sizes =>
    rw [p.mem]
    exact ⟨_,.initiate a tr sizes,by simp [ticket,p.pend,p.pad.last]⟩

theorem issued (p : Sim s t f) (a : Agent) {m ps v} (fire : Fire l s x m ps v) :
    Sim ⟨m,s.history ++ [.issued a x],ps⟩ ⟨m,t.history ++ [.issued a x],ps.map (ticket f)⟩ f where
  pad := p.pad.snoc (.issued a x) (by intros; contradiction)
  mem := rfl
  pend := rfl
  past := by
    intro o ho
    simp only [List.length_append, List.length_singleton]
    cases fire <;> try exact Nat.lt_succ_of_lt (p.past o ho)
    rcases List.mem_cons.mp ho with rfl | old
    · exact Nat.lt_succ_self _
    · exact Nat.lt_succ_of_lt (p.past o old)

theorem forward (p : Sim s t f) (q : Same l u) {a xs s' vs}
    (fire : FireGroup l a s xs s' vs) :
    ∃ t', FireGroup u a t xs t' vs ∧ Sim s' t' f := by
  induction fire generalizing t with
  | nil => exact ⟨_, .nil _, p⟩
  | cons access avail ord fire rest ih =>
    obtain ⟨_,gr,end_⟩ := ih (p.issued a fire)
    exact ⟨_,.cons (q.symm.symm ▸ access) (fun k a m ha bad => avail k a m ha ((p.trace.inFlight _).mp bad))
      (mt (p.pending _).mp ord) (p.forwardFire q fire) gr,end_⟩

theorem backward (p : Sim s t f) (q : Same l u) {a xs t' vs}
    (fire : FireGroup u a t xs t' vs) :
    ∃ s', FireGroup l a s xs s' vs ∧ Sim s' t' f := by
  induction fire generalizing s with
  | nil => exact ⟨_, .nil _, p⟩
  | cons access avail ord fire rest ih =>
    obtain ⟨ps,fr,rfl⟩ := p.backwardFire q fire
    obtain ⟨_,gr,end_⟩ := ih (p.issued a fr)
    exact ⟨_,.cons (q.symm ▸ access) (fun k a m ha bad => avail k a m ha ((p.trace.inFlight _).mpr bad)) (mt (p.pending _).mpr ord) fr gr,end_⟩

theorem blocked (p : Sim s t f) (q : Same l u) {a xs}
    (b : BlockedGroup l a s xs) : BlockedGroup u a t xs := by
  obtain ⟨pre,y,post,mid,vs,eq,gr,acc,avail,why⟩ := b
  obtain ⟨m,fg,sim⟩ := p.forward q gr
  refine ⟨pre,y,post,m,vs,eq,fg,q.symm.symm ▸ acc,(fun k a m ha bad => avail k a m ha ((sim.trace.inFlight _).mp bad)),?_⟩
  rcases why with ord | ⟨c,cmp,n,mode,actual,dat,ev,read,no⟩
  · exact .inl ((sim.pending _).mpr ord)
  · exact .inr ⟨c,cmp,n,mode,actual,dat,ev,(sim.count q _).trans read,no⟩


theorem delivered (p : Sim s t f) (q : Same l u) {pre post o} (b : Bump) (old : Nat)
    (h : s.pending = pre ++ o :: post) :
    Sim ⟨deliverMemory l.cells s o b old,s.history ++ [.delivered o.owner o.transfer o.start],pre ++ post⟩
      ⟨deliverMemory u.cells t (ticket f o) b old,
        t.history ++ [.delivered o.owner o.transfer (f o.start)],(pre ++ post).map (ticket f)⟩ f where
  pad := p.pad.snoc (.delivered o.owner o.transfer o.start) (by
    intro a tr i eq
    cases eq
    exact p.past _ (by simp [h]))
  mem := by simp [deliverMemory, ticket, p.mem, q.cells]
  pend := rfl
  past := by
    intro v hv
    simp only [List.length_append, List.length_singleton]
    apply Nat.lt_succ_of_lt
    apply p.past
    rw [h]
    rcases List.mem_append.mp hv with hl | hr
    · exact List.mem_append.mpr (.inl hl)
    · exact List.mem_append.mpr (.inr (List.mem_cons_of_mem _ hr))

end Sim

end VeriTile.Bench.T06.FullHost.Expanded
