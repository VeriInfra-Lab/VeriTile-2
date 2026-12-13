import bench.dist.tutorials.T06.Proofs.HostShardPrefix

/-! Unsigned #1536. Match whole-grid steps after the ordered host prefix.
Waits in the suffix read only memory, the world barrier and delivery counts.
A K12 ticket's initiation index depends on the length of the native prefix.
We retain all its other fields and show that the absent shmem fences cannot
observe a difference in ticket numbers. -/
namespace VeriTile.Bench.T06.HostShard
open VeriTile.Dist VeriTile.Triton
open private deliverMemory from VeriTile.Dist.Exec

def keep (x : Agent × Event) : Bool := match x.2 with
  | .wait .. | .bump ⟨.word ..,_,_,_⟩ | .bump ⟨.phase ..,_,_,_⟩ => Bool.false
  | _ => Bool.true

def shared (c : Counter) : Prop := match c with
  | .phase .. => False
  | _ => True

theorem filtered (tr : Trace) (F : Agent × Event → Bool)
    (hit : ∀ x, keep x = Bool.false → F x = Bool.false) :
    (tr.filter keep).countP F = tr.countP F := by
  induction tr with
  | nil => rfl
  | cons x xs ih =>
    cases h : keep x
    · simp [h,hit x h,ih]
    · simp [h,List.countP_cons,ih]

theorem filtered_value (tr : Trace) (init : Counter → Nat) {c : Counter}
    (ok : c = .rendezvous i ∨ c = .delivered a) :
    Counter.value init (tr.filter keep) c = Counter.value init tr c := by
  unfold Counter.value
  generalize init c = v
  induction tr generalizing v with
  | nil => rfl
  | cons x xs ih =>
    cases h : keep x
    · simp only [List.filter_cons,h,Bool.false_eq_true,if_false,List.foldl_cons,ih]
      rcases x with ⟨who,e⟩
      cases e with
      | bump b =>
        rcases b with ⟨k,op,n,m⟩
        cases k <;> rcases ok with rfl | rfl <;>
          simp [keep,Event.bump?] at h ⊢
      | wait => rfl
      | _ => contradiction
    · simp [h,ih]

def unfenced (s : Config Nat) := ∀ a m, (a,Event.fence m) ∉ s.trace

def erase (o : Outstanding) : Outstanding := {o with start := 0}

structure Pair (s t : Config Nat) : Prop where
  pc : s.pc = t.pc
  mem : s.mem = t.mem
  pend : s.pending.map erase = t.pending.map erase
  effects : s.trace.filter keep = t.trace.filter keep
  left : unfenced s
  right : unfenced t

def Clean (e : Event) : Prop := match e with
  | .wait c .. => shared c
  | .bump b => shared b.counter
  | .initiate .. => True
  | _ => False

structure Fits (l u : Launch Nat) (s : Config Nat) : Prop where
  symm : l.symm = u.symm
  cells : l.cells = u.cells
  init : l.initialCount = u.initialCount
  prog : ∀ a c, s.pc a = some c → l.program a = u.program a
  wait : ∀ a h tail k, s.pc a = some (.waiting h tail k) → tail = [] ∧ Clean h.event
  pending : ∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → shared b.counter

namespace Pair
variable {s t : Config Nat} {l u : Launch Nat}

theorem flip (p : Pair s t) : Pair t s :=
  ⟨p.pc.symm,p.mem.symm,p.pend.symm,p.effects.symm,p.right,p.left⟩

theorem matching {x y} (h : erase x = erase y) :
    x.owner = y.owner ∧ x.transfer = y.transfer ∧ x.values = y.values := by
  simpa [erase] using h

theorem member {xs ys : List Outstanding} (h : xs.map erase = ys.map erase) {x} (hx : x ∈ xs) :
    ∃ y ∈ ys, erase y = erase x := by
  have in_ : erase x ∈ ys.map erase := by rw [← h]; exact List.mem_map_of_mem hx
  exact List.mem_map.mp in_

theorem swap (p : Pair s t) (q : Fits l u s) : Fits u l t where
  symm := q.symm.symm
  cells := q.cells.symm
  init := q.init.symm
  prog := fun a c h => (q.prog a c (p.pc.symm ▸ h)).symm
  wait := fun a h tail k at_ => q.wait a h tail k (p.pc.symm ▸ at_)
  pending := by
    intro o ho b hb
    obtain ⟨v,hv,eq⟩ := member p.pend.symm ho
    exact q.pending v hv b (by rw [(matching eq).2.1,hb])

theorem complete (p : Pair s t) (done_ : Complete s) : Complete t := by
  refine ⟨fun a => by rw [← p.pc,done_.1],?_⟩
  intro o ho
  obtain ⟨v,hv,eq⟩ := member p.pend.symm ho
  rw [← (matching eq).2.1,done_.2 v hv]

theorem pending (p : Pair s t) (tr : Transfer) : tr.pending s.trace = tr.pending t.trace := by
  have calc_ (xs : Trace) : tr.pending (xs.filter keep) = tr.pending xs := by
    unfold Transfer.pending
    have ini : ∀ x : Agent × Event, keep x = Bool.false → decide (x.2 = .initiate tr) = Bool.false := by
      intro x h
      apply decide_eq_false
      intro bad
      rw [keep,bad] at h
      contradiction
    have done_ : ∀ x : Agent × Event, keep x = Bool.false → decide (x.2 = .complete tr) = Bool.false := by
      intro x h
      apply decide_eq_false
      intro bad
      rw [keep,bad] at h
      contradiction
    rw [filtered _ _ ini,filtered _ _ done_]
  rw [← calc_,← calc_ t.trace,p.effects]

theorem free (p : Pair s t) (z : Addr) (h : ¬ InFlight s.trace z) : ¬ InFlight t.trace z := by
  rintro ⟨tr,lt,mem⟩
  exact h ⟨tr,by rw [p.pending]; exact lt,mem⟩

theorem count (p : Pair s t) (q : Fits l u s) {c : Counter} (ok : shared c) :
    t.count? u.initialCount c = s.count? l.initialCount c := by
  rw [q.init]
  cases c with
  | word => simp [Machine.count?,p.mem]
  | phase => contradiction
  | rendezvous n =>
    simp only [Machine.count?]
    have f (tr : Trace) := filtered_value (a := .rank 0) (c := .rendezvous n) tr u.initialCount (.inl rfl)
    rw [← f t.trace,← f s.trace,p.effects]
  | delivered a =>
    simp only [Machine.count?]
    have f (tr : Trace) := filtered_value (i := 0) (c := .delivered a) tr u.initialCount (.inr rfl)
    rw [← f t.trace,← f s.trace,p.effects]

theorem noFence (h : unfenced t) {i : Nat} {a m} :
    (t.history[i]? >>= Occurrence.event?) ≠ some (a,.fence m) := by
  intro hit
  obtain ⟨o,pos,ev⟩ := Option.bind_eq_some_iff.mp hit
  exact h _ _ (List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? pos,ev⟩)

theorem noPending (p : Pair s t) {x} (ok : ¬ PendingFence s.toMachine x) :
    ¬ PendingFence t.toMachine x := by
  rintro (⟨_,_,_,_,_,_,_,_,_,_,bad,_⟩ | ⟨kind,v,hv,own,bound⟩)
  · exact noFence p.right bad
  · obtain ⟨j,hj,eq⟩ := member p.pend.symm hv
    obtain ⟨id,tr,_⟩ := matching eq
    exact ok (.inr ⟨kind,j,hj,id.trans own,by rw [tr]; exact bound⟩)

theorem fire (p : Pair s t) (q : Fits l u s) {x : Emission} {m ps v}
    (ok : Clean x.event) (f : Fire l s.toMachine x m ps v) :
    ∃ qs, Fire u t.toMachine x m qs v ∧ ps.map erase = qs.map erase := by
  cases f with
  | wait a c cmp n mode old read good =>
    rw [p.mem]
    exact ⟨_,.wait _ _ _ _ _ _ ((p.count q ok).trans read) good,p.pend⟩
  | bump a b old read =>
    rw [p.mem,q.cells]
    exact ⟨_,.bump _ _ _ (fun op => (p.count q ok).trans (read op)),p.pend⟩
  | discardAdd a z n mode old read =>
    rw [p.mem,q.cells]
    exact ⟨_,.discardAdd _ _ _ _ _ ((p.count q (c := .word z) ok).trans read),p.pend⟩
  | initiate a tr sized =>
    rw [p.mem]
    exact ⟨_,.initiate _ _ sized,by simp [erase,p.pend]⟩
  | _ => contradiction

theorem extend (p : Pair s t) {m n : DistState} {ps qs : List Outstanding} {pc pc' : Agent → Option (Cursor Nat)} {x y : Occurrence}
    (mem : m = n) (pend : ps.map erase = qs.map erase) (cursor : pc = pc')
    (event : x.event? = y.event?) (safe : ∀ a mode, x.event? ≠ some (a,.fence mode)) :
    Pair ⟨⟨m,s.history ++ [x],ps⟩,pc⟩ ⟨⟨n,t.history ++ [y],qs⟩,pc'⟩ where
  pc := cursor
  mem := mem
  pend := pend
  effects := by
    simp only [Machine.trace,List.filterMap_append,List.filter_append,List.filterMap_cons,event]
    rw [show (s.history.filterMap Occurrence.event?).filter keep =
        (t.history.filterMap Occurrence.event?).filter keep from p.effects]
  left := by
    intro a mode
    simp only [Machine.trace,List.filterMap_append,List.mem_append,not_or]
    exact ⟨p.left _ _,fun bad => safe _ _ (by simpa using List.mem_filterMap.mp bad)⟩
  right := by
    intro a mode
    simp only [Machine.trace,List.filterMap_append,List.mem_append,not_or]
    exact ⟨p.right _ _,fun bad => safe _ _ (event.trans (by simpa using List.mem_filterMap.mp bad))⟩

theorem move (p : Pair s t) (q : Fits l u s) {d s'} (st : step l s d s') :
    ∃ e t', step u t e t' ∧ Pair s' t' := by
  cases st with
  | @segment a pc seg mem at_ code own acc ran =>
    have ok : ∀ z, z ∈ seg.reads t.mem ∪ seg.writes t.mem →
        AccessibleAt u.symm a z ∧ ¬ InFlight t.trace z := by
      intro z hz
      rw [← p.mem] at hz
      exact ⟨q.symm ▸ (acc z hz).1,p.free _ (acc z hz).2⟩
    refine ⟨_,_,.segment (p.pc ▸ at_) (code.trans (by rw [q.prog _ _ at_])) own ok
      (by rw [← p.mem]; exact ran),?_⟩
    refine p.extend rfl p.pend ?_ ?_ ?_
    · rw [p.mem,p.pc,q.prog _ _ at_]
    · rfl
    · intro _ _ bad; cases bad
  | @fire a h tail k final vs at_ own fg =>
    obtain ⟨rfl,ok⟩ := q.wait _ _ _ _ at_
    cases fg with
    | cons acc avail ord fr rest =>
      cases rest
      obtain ⟨_,fr',pend⟩ := p.fire q ok fr
      refine ⟨_,_,.fire (p.pc ▸ at_) own (.cons (q.symm ▸ acc)
        (fun k z m h => p.free _ (avail k z m h)) (p.noPending ord) fr' (.nil _)),?_⟩
      apply p.extend rfl pend (by rw [p.pc]) rfl
      intro a mode bad
      change some (_,h.event) = _ at bad
      rw [(Prod.mk.inj (Option.some.inj bad)).2] at ok
      contradiction
  | @deliver pre post o b old out bound counter ord sig acc free =>
    have eq := p.pend.symm
    rw [out,List.map_append,List.map_cons] at eq
    obtain ⟨xs,ys,sp,preEq,tailEq⟩ := List.map_eq_append_iff.mp eq
    obtain ⟨v,zs,rfl,key,postEq⟩ := List.map_eq_cons_iff.mp tailEq
    obtain ⟨vo,vt,vv⟩ := matching key
    have chunks : (xs ++ zs).map erase = (pre ++ post).map erase := by
      rw [List.map_append,List.map_append,preEq,postEq]
    have valid := q.pending o (by simp [out]) b bound
    refine ⟨_,_,.deliver sp (vt ▸ bound) (fun op => (p.count q valid).trans (counter op)) ?_
      (by rw [vt]; exact sig) (by rw [vo,vt,← q.symm]; exact acc) ?_,?_⟩
    · rintro prior _ ⟨_,_,⟨_,_,_,_,_,_,_,bad⟩,_⟩
      exact noFence p.right bad
    · rw [vt]
      intro k z m hz j hj
      obtain ⟨i,hi,ij⟩ := member chunks hj
      rw [← (matching ij).2.1]; exact free k z m hz i hi
    · refine p.extend ?_ chunks.symm p.pc ?_ ?_
      · simp [deliverMemory,q.cells,p.mem,vt,vv]
      · simp [Occurrence.event?,vt,vo]
      · intro _ _ bad; cases bad

end Pair
end VeriTile.Bench.T06.HostShard


/-! Unsigned #1536. After the ordered intra-node sweeps, simulate the
remainder of every interleaving of the actual launch and conversely. -/
namespace VeriTile.Bench.T06.HostShard.Shape
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open WholeGrid
open private inv_run GridInv GridInv.inactive GridInv.pos GridInv.pendingClass AgentPos from bench.dist.tutorials.T06.Proofs.WholeGrid

variable {g : Shape} {s t : Config Nat}

theorem clean_event {a} (active : isActive g.tma g.rows g.cols a = Bool.true)
    {ev} (h : ev ∈ script g.tma g.rows g.cols a) : Clean ev := by
  rcases active_cases active with ⟨r,rfl⟩ | ⟨r,pid,pos,lt,rfl⟩ | ⟨r,rfl⟩
  · rcases Nat.eq_zero_or_pos (numReaders g.tma g.rows g.cols) with z | pos
    · rw [script_sender_zero _ _ _ z _] at h
      cases List.mem_singleton.mp h; trivial
    · rw [script_sender_pos _ _ _ pos _] at h
      simp only [List.mem_cons,List.not_mem_nil,or_false] at h
      rcases h with rfl | rfl <;> trivial
  · rw [script_reader_pos _ _ _ _ pos lt] at h
    cases List.mem_singleton.mp h; trivial
  · rw [script_proxy] at h
    rcases List.mem_append.mp h with h | h
    · obtain ⟨r,_,rfl⟩ := List.mem_map.mp h; trivial
    · simp only [List.mem_cons,List.not_mem_nil,or_false] at h
      rcases h with rfl | rfl | rfl <;> trivial

def Reached (g : Shape) (s : Config Nat) :=
  ∃ m cs, Markers m ∧ Run g.suffix (g.suffix.initial m) cs s

theorem Reached.next {c u} (r : g.Reached s) (st : step g.suffix s c u) : g.Reached u := by
  obtain ⟨m,cs,fresh,h⟩ := r
  exact ⟨m,_,fresh,appendRuns' h (.cons st (.nil _))⟩

theorem Reached.fit (r : g.Reached s) : Fits g.suffix g.launch s := by
  obtain ⟨m,cs,fresh,h⟩ := r
  have inv := inv_run fresh h
  have live {a c} (pc : s.pc a = some c) : isActive g.tma g.rows g.cols a = Bool.true := by
    cases eq : isActive g.tma g.rows g.cols a with
    | «true» => rfl
    | «false» => rw [GridInv.inactive inv _ eq] at pc; contradiction
  refine ⟨rfl,rfl,rfl,?_,?_,?_⟩
  · intro a c pc
    rcases active_cases (live pc) with ⟨_,rfl⟩ | ⟨_,_,_,_,rfl⟩ | ⟨_,rfl⟩ <;> rfl
  · intro a head tail k pc
    have at_ := GridInv.pos inv a
    rw [pc] at at_
    obtain ⟨i,ev,get,rfl,rfl,_⟩ := at_
    exact ⟨rfl,clean_event (live pc) (List.mem_of_getElem? get)⟩
  · intro o ho b bound
    obtain ⟨d,eq⟩ := GridInv.pendingClass inv o ho
    have tr : o.transfer = Shard.packet d g.size := congrArg Outstanding.transfer eq
    rw [tr,packet_completion] at bound
    cases bound; trivial

theorem project (r : g.Reached s) (p : Pair s t) {cs v} (run : Run g.launch t cs v) :
    ∃ ds u, Run g.suffix s ds u ∧ Pair u v := by
  induction run generalizing s with
  | nil => exact ⟨_,_,.nil _,p⟩
  | cons st _ ih =>
    obtain ⟨_,_,mv,match_⟩ := p.flip.move (p.swap r.fit) st
    obtain ⟨_,_,run_,last⟩ := ih (r.next mv) match_.flip
    exact ⟨_,_,.cons mv run_,last⟩

theorem lift (r : g.Reached s) (p : Pair s t) {cs u} (run : Run g.suffix s cs u) :
    ∃ ds v, Run g.launch t ds v ∧ Pair u v := by
  induction run generalizing t with
  | nil => exact ⟨_,_,.nil _,p⟩
  | cons st _ ih =>
    obtain ⟨_,_,mv,match_⟩ := p.move r.fit st
    obtain ⟨_,_,run_,last⟩ := ih (r.next st) match_
    exact ⟨_,_,.cons mv run_,last⟩

#axiomsClean project
#axiomsClean lift
#print_trust_assumptions project
#print_trust_assumptions lift
end VeriTile.Bench.T06.HostShard.Shape
