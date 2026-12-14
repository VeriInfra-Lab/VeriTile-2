import VeriTile.Staging.Dist.StepCommDelivery
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#1333). The independent C1 square extends through any finite
suffix. Ticket numbers are occurrence positions, so even a swap preserving
all cells can change the delivery choices. We keep #51's conservative
reservations: deliveries of the same owner are never independent. -/

namespace VeriTile.Dist
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open StepComm

variable {P : Type}

namespace StepCommSim

/-- Swap adjacent blocks of lengths a and b after a prefix of length n. -/
def rotate (n a b : Nat) : Equiv.Perm Nat where
  toFun i := if i < n then i else if i < n+a then i+b else if i < n+a+b then i-a else i
  invFun i := if i < n then i else if i < n+b then i+a else if i < n+b+a then i-b else i
  left_inv i := by dsimp only; split_ifs <;> omega
  right_inv i := by dsimp only; split_ifs <;> omega

def ticket (ρ : Equiv.Perm Nat) (o : Outstanding) : Outstanding :=
  {o with start := ρ o.start}

def entry (ρ : Equiv.Perm Nat) : Occurrence → Occurrence
  | .delivered a t i => .delivered a t (ρ i)
  | x => x

@[simp] theorem entry_event (ρ : Equiv.Perm Nat) (x : Occurrence) :
    (entry ρ x).event? = x.event? := by cases x <;> rfl

@[simp] theorem ticket_inv (ρ : Equiv.Perm Nat) (o : Outstanding) :
    ticket ρ.symm (ticket ρ o) = o := by simp [ticket]

/-- The only generators are actual independent squares. An appended
delivery records the image of its original initiation ticket. -/
inductive Swaps : Equiv.Perm Nat → List Occurrence → List Occurrence → Prop
  | refl (h) : Swaps (Equiv.refl _) h h
  | square {P} {l : Launch P} {s u v x y : Config P} {a b : Choice} {ra rb}
      (ha : ReservesAll l s a ra) (hb : ReservesAll l s b rb) (apart : Independent ra rb)
      (f : step l s a u) (g : step l s b v) (f' : step l v a y) (g' : step l u b x)
      {A B : List Occurrence}
      (ua : u.history = s.history ++ A) (vb : v.history = s.history ++ B)
      (xb : x.history = u.history ++ B) (ya : y.history = v.history ++ A) :
      Swaps (rotate s.history.length A.length B.length) x.history y.history
  | snoc {ρ h k} (p : Swaps ρ h k) (x : Occurrence) :
      Swaps ρ (h ++ [x]) (k ++ [entry ρ x])
  | symm {ρ h k} (p : Swaps ρ h k) : Swaps ρ.symm k h
  | trans {ρ τ h k g} (p : Swaps ρ h k) (q : Swaps τ k g) : Swaps (ρ.trans τ) h g

/-- In addition to the swaps we retain the observations used by the
transition rules, including both strict fence cuts for every pending put. -/
structure Aligned (ρ : Equiv.Perm Nat) (s t : Machine) : Prop where
  mem : s.mem = t.mem
  len : s.history.length = t.history.length
  fresh : ∀ i, s.history.length ≤ i → ρ i = i
  swaps : Swaps ρ s.history t.history
  pending : (s.pending.map (ticket ρ)).Perm t.pending
  events : ∀ i, (s.history[i]? >>= Occurrence.event?) =
    (t.history[ρ i]? >>= Occurrence.event?)
  trace : s.trace.Perm t.trace
  count : ∀ init c, Counter.value init s.trace c = Counter.value init t.trace c
  cuts : ∀ o ∈ s.pending, ∀ i a m,
    (s.history[i]? >>= Occurrence.event?) = some (a, .fence (.shmem m)) →
    FenceCovers a o.owner → (o.start < i ↔ ρ o.start < ρ i) ∧ (i < o.start ↔ ρ i < ρ o.start)

namespace Aligned
variable {ρ τ : Equiv.Perm Nat} {s t u : Machine}

theorem refl (s : Machine) : Aligned (Equiv.refl _) s s :=
  ⟨rfl,rfl,fun _ _ => rfl,.refl _,by change (s.pending.map id).Perm s.pending; simp,fun _ => rfl,.refl _,
    fun _ _ => rfl,fun _ _ _ _ _ _ _ => ⟨Iff.rfl,Iff.rfl⟩⟩

theorem image (h : Aligned ρ s t) {o} (ho : o ∈ s.pending) :
    ticket ρ o ∈ t.pending := h.pending.mem_iff.mp (List.mem_map_of_mem ho)

theorem preimage (h : Aligned ρ s t) {o} (ho : o ∈ t.pending) :
    ∃ z ∈ s.pending, ticket ρ z = o := List.mem_map.mp (h.pending.mem_iff.mpr ho)

theorem symm (h : Aligned ρ s t) : Aligned ρ.symm t s := by
  refine ⟨h.mem.symm,h.len.symm,fun i hi => ρ.symm_apply_eq.mpr (h.fresh i (h.len ▸ hi)).symm,
    h.swaps.symm,?_,?_,h.trace.symm,fun init c => (h.count init c).symm,?_⟩
  · simpa [List.map_map,Function.comp_def] using h.pending.symm.map (ticket ρ.symm)
  · intro i; simpa using (h.events (ρ.symm i)).symm
  · intro o ho i a m f cov
    obtain ⟨z,hz,rfl⟩ := h.preimage ho
    have e := h.cuts z hz (ρ.symm i) a m (by rw [h.events]; simpa using f) cov
    simpa [ticket] using And.intro e.1.symm e.2.symm

theorem trans (h : Aligned ρ s t) (j : Aligned τ t u) : Aligned (ρ.trans τ) s u := by
  refine ⟨h.mem.trans j.mem,h.len.trans j.len,?_,h.swaps.trans j.swaps,?_,
    fun i => (h.events i).trans (j.events _),h.trace.trans j.trace,
    fun init c => (h.count init c).trans (j.count init c),?_⟩
  · intro i hi; change τ (ρ i) = i; rw [h.fresh i hi, j.fresh i (h.len ▸ hi)]
  · have p := (h.pending.map (ticket τ)).trans j.pending
    rw [List.map_map] at p; exact p
  · intro o ho i a m f cov
    have p := h.cuts o ho i a m f cov
    have q := j.cuts _ (h.image ho) (ρ i) a m ((h.events i).symm.trans f) cov
    exact ⟨p.1.trans q.1,p.2.trans q.2⟩

theorem flight (h : Aligned ρ s t) (p : Addr) : InFlight s.trace p ↔ InFlight t.trace p := by
  unfold InFlight Transfer.pending
  simp_rw [h.trace.countP_eq]

theorem read (h : Aligned ρ s t) (init c) : s.count? init c = t.count? init c := by
  cases c <;> simp only [Machine.count?, h.mem, h.count]

theorem fence (h : Aligned ρ s t) {e} (f : PendingFence s e) : PendingFence t e := by
  rcases f with ⟨o, ho, i, m, b, p, r, nbi, cov, lt, hf, rest⟩ | ⟨event,o,ho,same,bound⟩
  · exact Or.inl ⟨_,h.image ho,ρ i,m,b,p,r,nbi,cov,(h.cuts o ho i _ _ hf cov).1.mp lt,
      (h.events i).symm.trans hf,rest⟩
  · exact Or.inr ⟨event,_,h.image ho,same,bound⟩

theorem between (h : Aligned ρ s t) {x y} (hx : x ∈ s.pending) (hy : y ∈ s.pending)
    (f : FencedBefore s x y) : FencedBefore t (ticket ρ x) (ticket ρ y) := by
  obtain ⟨nx,ny,⟨a,i,m,cx,cy,lo,hi,hf⟩,rest⟩ := f
  exact ⟨nx,ny,⟨a,ρ i,m,cx,cy,(h.cuts _ hx i a m hf cx).1.mp lo,
    (h.cuts _ hy i a m hf cy).2.mp hi,(h.events i).symm.trans hf⟩,rest⟩

theorem before (h : Aligned ρ s t) (i : Nat) (hi : i < s.history.length) :
    ρ i < s.history.length := by
  by_contra! hn
  have := ρ.injective (h.fresh _ hn)
  omega

/-- Extend a prefix by one occurrence on both sides. Old tickets stay below
the common frontier. Fresh tickets are fixed there, so this also transports
fence cuts within a group as its emissions fire one by one. -/
theorem push (h : Aligned ρ s t) (mem : DistState) (x : Occurrence)
    {ps pt : List Outstanding} (perm : (ps.map (ticket ρ)).Perm pt)
    (origin : ∀ o ∈ ps, o ∈ s.pending ∨ o.start = s.history.length) :
    Aligned ρ ⟨mem,s.history ++ [x],ps⟩ ⟨mem,t.history ++ [entry ρ x],pt⟩ := by
  refine ⟨rfl,by simp [h.len],?_,h.swaps.snoc _,perm,?_,?_,?_,?_⟩
  · intro i hi; apply h.fresh; simp only [List.length_append] at hi; omega
  · intro i; dsimp only
    by_cases e : i < s.history.length
    · rw [List.getElem?_append_left e,List.getElem?_append_left (h.len ▸ h.before _ e),h.events]
    · rw [List.getElem?_append_right (by omega : s.history.length ≤ i),
          h.fresh _ (by omega),List.getElem?_append_right (by rw [← h.len]; omega : t.history.length ≤ i),
          h.len]
      cases i - t.history.length <;> simp
  · simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,entry_event]
    exact h.trace.append_right _
  · intro init c
    simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,entry_event,Counter.value,
      List.foldl_append]
    have eq := h.count init c
    unfold Counter.value Machine.trace at eq
    rw [eq]
  · intro o ho i a m hf cov
    dsimp only at hf
    by_cases e : i < s.history.length
    · rw [List.getElem?_append_left e] at hf
      rcases origin o ho with old|new
      · exact h.cuts o old i a m hf cov
      · have := h.before i e
        rw [new,h.fresh _ le_rfl]; omega
    · have same := h.fresh i (by omega)
      by_cases old : o.start < s.history.length
      · have := h.before _ old; omega
      · rw [h.fresh o.start (by omega),same]; exact ⟨Iff.rfl,Iff.rfl⟩

variable {l : Launch P}

theorem fire (h : Aligned ρ s t) {e mem ps v} (f : Fire l s e mem ps v) :
    ∃ pt, Fire l t e mem pt v ∧ (ps.map (ticket ρ)).Perm pt ∧
      ∀ o ∈ ps, o ∈ s.pending ∨ o.start = s.history.length := by
  have old : ∀ o ∈ s.pending, o ∈ s.pending ∨ o.start = s.history.length :=
    fun _ ho => Or.inl ho
  cases f with
  | load => rw [h.mem]; exact ⟨_,.load ..,h.pending,old⟩
  | store => rw [h.mem]; exact ⟨_,.store ..,h.pending,old⟩
  | update => rw [h.mem]; exact ⟨_,.update ..,h.pending,old⟩
  | fence => rw [h.mem]; exact ⟨_,.fence ..,h.pending,old⟩
  | wait a c cmp n m v read enabled =>
    rw [h.mem]; exact ⟨_,.wait a c cmp n m v ((h.read _ _).symm.trans read) enabled,h.pending,old⟩
  | bump a b v read =>
    rw [h.mem]; exact ⟨_,.bump a b v (fun op => (h.read _ _).symm.trans (read op)),h.pending,old⟩
  | discardAdd a p n m v read =>
    rw [h.mem]; exact ⟨_,.discardAdd a p n m v ((h.read _ _).symm.trans read),h.pending,old⟩
  | initiate a tr sz =>
    rw [h.mem]
    refine ⟨_,.initiate a tr sz,?_,?_⟩
    · rw [List.map_cons]
      simp only [ticket]
      rw [h.fresh _ le_rfl,h.len]
      exact h.pending.cons _
    · intro o ho
      rcases List.mem_cons.mp ho with rfl|ho
      · exact Or.inr rfl
      · exact Or.inl ho

theorem group {a es u vs} (g : FireGroup l a s es u vs) (h : Aligned ρ s t) :
    ∃ v, FireGroup l a t es v vs ∧ Aligned ρ u v := by
  induction g generalizing t with
  | nil => exact ⟨_,.nil _,h⟩
  | @cons m e mem ps v es u vs acc free ord act rest ih =>
    obtain ⟨pt,ft,perm,orig⟩ := h.fire act
    obtain ⟨v',g',h'⟩ := ih (h.push mem (.issued a e) perm orig)
    exact ⟨v',.cons acc (fun k p d hk hf => free k p d hk ((h.flight p).mpr hf))
      (fun pf => ord (h.symm.fence pf)) ft g',h'⟩

theorem split {pre post : List Outstanding} {o} (h : Aligned ρ s t)
    (out : s.pending = pre ++ o :: post) :
    ∃ x y, t.pending = x ++ ticket ρ o :: y ∧
      ((pre ++ post).map (ticket ρ)).Perm (x ++ y) := by
  have ho : o ∈ s.pending := by rw [out]; simp
  obtain ⟨x,y,e⟩ := List.append_of_mem (h.image ho)
  refine ⟨x,y,e,?_⟩
  have p := h.pending
  rw [out,e,List.map_append,List.map_cons] at p
  rw [List.map_append]
  exact (List.perm_middle.symm.trans (p.trans List.perm_middle)).cons_inv

end Aligned

def choice (ρ : Equiv.Perm Nat) : Choice → Choice
  | .agent a => .agent a
  | .delivery i => .delivery (ρ i)

/-- Keep the same renaming for the whole suffix. -/
def Match (ρ : Equiv.Perm Nat) (s t : Config P) : Prop :=
  s.pc = t.pc ∧ Aligned ρ s.toMachine t.toMachine

variable {ρ : Equiv.Perm Nat} {s t u : Config P} {l : Launch P}

theorem match_step (h : Match ρ s t) {c} (mv : step l s c u) :
    ∃ v, step l t (choice ρ c) v ∧ Match ρ u v := by
  obtain ⟨pc,eq⟩ := h
  cases mv with
  | @segment a i seg mem atPC code owner access success =>
    rw [eq.mem] at success
    refine ⟨_,.segment (a:=a) (pc ▸ atPC) code owner ?_ success,?_,?_⟩
    · intro p hp
      obtain ⟨ok,nf⟩ := access p (eq.mem ▸ hp)
      exact ⟨ok,fun hf => nf ((eq.flight p).mpr hf)⟩
    · dsimp only; rw [pc,eq.mem]
    · dsimp only; rw [eq.mem]
      exact eq.push mem (.segment a _ _) eq.pending (fun _ ho => .inl ho)
  | @fire a e es k final vs atPC owned events =>
    obtain ⟨v,g,h'⟩ := Aligned.group events eq
    exact ⟨_,.fire (a:=a) (pc ▸ atPC) owned g,by dsimp only; rw [pc],h'⟩
  | @deliver pre post o b old out bound counter ord disjoint acc free =>
    obtain ⟨x,y,out',perm⟩ := eq.split out
    have fromS : ∀ z ∈ x ++ y, ∃ z' ∈ pre ++ post, ticket ρ z' = z :=
      fun z hz => List.mem_map.mp (perm.mem_iff.mpr hz)
    have prior : ∀ z ∈ x ++ y, ¬ FencedBefore t.toMachine z (ticket ρ o) := by
      intro z hz f
      obtain ⟨z',hz',rfl⟩ := fromS z hz
      have back := eq.symm.between (x:=ticket ρ z') (y:=ticket ρ o)
        (by rw [out']; simp only [List.mem_append,List.mem_cons] at hz ⊢; tauto) (by rw [out']; simp) f
      exact ord z' hz' (by simpa using back)
    have avail : ∀ k p m, (k,p,m) ∈ (Event.complete (ticket ρ o).transfer).accesses →
        ∀ z ∈ x ++ y, p ∉ z.transfer.dst := by
      intro k p m hk z hz
      obtain ⟨z',hz',rfl⟩ := fromS z hz
      exact free k p m hk z' hz'
    refine ⟨_,step.deliver out' bound (fun op => (eq.read _ _).symm.trans (counter op))
      prior disjoint acc avail,pc,?_⟩
    have dm : deliverMemory l.cells s.toMachine o b old =
        deliverMemory l.cells t.toMachine (ticket ρ o) b old := by
      simp only [deliverMemory,ticket,eq.mem]
    dsimp only; rw [dm]
    exact eq.push _ (.delivered o.owner o.transfer o.start) perm
      (fun z hz => .inl (by rw [out]; simp only [List.mem_append,List.mem_cons] at hz ⊢; tauto))

theorem match_run (h : Match ρ s t) {cs} (run : Run l s cs u) :
    ∃ v, Run l t (cs.map (choice ρ)) v ∧ Match ρ u v := by
  induction run generalizing t with
  | nil => exact ⟨_,.nil _,h⟩
  | cons mv _ ih =>
    obtain ⟨_,mv',h'⟩ := match_step h mv
    obtain ⟨_,rest,fin⟩ := ih h'
    exact ⟨_,.cons mv' rest,fin⟩

end StepCommSim

open StepCommSim

/-- UNSIGNED (#1333). C1 swaps and their suffixes, with one bijection
transporting the initiation tickets in the pending bag. -/
def Sim (s t : Config P) : Prop := ∃ ρ, Match ρ s t

variable {s t u : Config P} {l : Launch P}

/-- UNSIGNED (#1333). Identity renaming. -/
theorem Sim.refl (s : Config P) : Sim s s := ⟨_,rfl,.refl _⟩

/-- UNSIGNED (#1333). Reverse a sequence of swaps with the inverse renaming. -/
theorem Sim.symm (h : Sim s t) : Sim t s := by
  obtain ⟨ρ,pc,m⟩ := h; exact ⟨_,pc.symm,m.symm⟩

/-- UNSIGNED (#1333). Compose swaps with their ticket permutations. -/
theorem Sim.trans (h : Sim s t) (j : Sim t u) : Sim s u := by
  obtain ⟨ρ,pc,m⟩ := h; obtain ⟨τ,pc',m'⟩ := j
  exact ⟨_,pc.trans pc',m.trans m'⟩

/-- UNSIGNED (#1333). Replay either way by symmetry. -/
theorem sim_step (h : Sim s t) {c} (mv : step l s c u) :
    ∃ ρ v, Match ρ s t ∧ step l t (choice ρ c) v ∧ Sim u v := by
  obtain ⟨ρ,eq⟩ := h
  obtain ⟨v,mv',eq'⟩ := match_step eq mv
  exact ⟨ρ,v,eq,mv',ρ,eq'⟩

/-- UNSIGNED (#1333). A single renaming suffices for the entire schedule. -/
theorem sim_run (h : Sim s t) {cs} (r : Run l s cs u) :
    ∃ ρ v, Match ρ s t ∧ Run l t (cs.map (choice ρ)) v ∧ Match ρ u v := by
  obtain ⟨ρ,eq⟩ := h
  obtain ⟨v,r',eq'⟩ := match_run eq r
  exact ⟨ρ,v,eq,r',eq'⟩

/-- UNSIGNED (#1333). Includes the W5 case with unbound pending transfers. -/
theorem sim_complete (h : Sim s t) : Complete s ↔ Complete t := by
  obtain ⟨ρ,pc,m⟩ := h
  constructor
  · rintro ⟨done,drained⟩
    refine ⟨pc ▸ done, fun o ho => ?_⟩
    obtain ⟨x,hx,rfl⟩ := m.preimage ho
    exact drained x hx
  · rintro ⟨done,drained⟩
    exact ⟨pc ▸ done,fun o ho => drained (ticket ρ o) (m.image ho)⟩

namespace StepCommSim

/-! ## The effect of a square on the pending bag

The signed group shape is important. A non-singleton group is a CAS
and initiates nothing. Every fresh ticket is therefore at the beginning
of the block. Its snapshot, if any, is taken from the incoming memory. -/

def snapshot (σ : DistState) (a : Agent) (tr : Transfer) (i : Nat) : Outstanding :=
  ⟨a,tr,i,if tr.nbi then none else some (tr.src.map σ.cell)⟩

def New (σ : DistState) (A : List Occurrence) (i : Nat) (o : Outstanding) : Prop :=
  ∃ a x tr, A = [.issued a x] ∧ x.event = .initiate tr ∧ o = snapshot σ x.actor tr i

structure Effect (s t : Config P) (c : Choice) (A : List Occurrence) (σ : DistState) : Prop where
  hist : t.history = s.history ++ A
  pend : ∀ o, o ∈ t.pending ↔
    (o ∈ s.pending ∧ c ≠ .delivery o.start) ∨ New σ A s.history.length o

structure Bounds (A : List Occurrence) (r : Resources) : Prop where
  positive : 0 < A.length
  actors : ∀ z ∈ A, ∀ a e, z.event? = some (a, e) → a ∈ r.agents ∧
    (∀ b, e.bump? = some b → b.counter ∈ r.counters) ∧
    ∀ k p m, (k,p,m) ∈ e.accesses → k.reads → p ∈ r.reads

variable {a b : Choice} {A B : List Occurrence} {ra rb : Resources} {v x y : Config P}

theorem New.start {σ i o} (n : New σ A i o) : o.start = i := by
  rcases n with ⟨_,_,_,_,_,rfl⟩; rfl

theorem New.owner {σ i o} (n : New σ A i o) (bd : Bounds A ra) : o.owner ∈ ra.agents := by
  obtain ⟨a,x,tr,rfl,_,rfl⟩ := n
  exact (bd.actors _ List.mem_cons_self x.actor x.event rfl).1

theorem New.map {σ i o} (n : New σ A i o) (ρ : Equiv.Perm Nat) :
    New σ A (ρ i) (ticket ρ o) := by
  rcases n with ⟨a,x,tr,blk,ev,rfl⟩; exact ⟨a,x,tr,blk,ev,rfl⟩

theorem New.change {σ τ : DistState} {i o} (n : New σ A i o) (bd : Bounds A ra)
    (agree : ∀ p ∈ ra.reads, σ.cell p = τ.cell p) : New τ A i o := by
  obtain ⟨a,x,tr,rfl,ev,rfl⟩ := n
  refine ⟨a,x,tr,rfl,ev,?_⟩
  unfold snapshot
  split
  · rfl
  · rename_i hb
    have acc := (bd.actors _ List.mem_cons_self x.actor x.event rfl).2.2
    rw [ev] at acc
    have same : tr.src.map σ.cell = tr.src.map τ.cell := by
      apply List.map_congr_left
      intro p hp
      exact agree p (acc .load p .plain (by simp [Event.accesses,hb,hp]) rfl)
    rw [same]

theorem fire_pending {m e mem ps v} (f : Fire l m e mem ps v) (o : Outstanding) :
    o ∈ ps ↔ o ∈ m.pending ∨
      ∃ tr, e.event = .initiate tr ∧ o = snapshot m.mem e.actor tr m.history.length := by
  cases f <;> simp [or_comm,snapshot]

theorem group_pending {m e es final vs z} (g : FireGroup l z m (e :: es) final vs)
    (cas : CASGroup e es) (o : Outstanding) :
    o ∈ final.pending ↔ o ∈ m.pending ∨
      New m.mem ((e :: es).map (.issued z)) m.history.length o := by
  cases g with
  | cons _ _ _ f tail =>
    rcases cas with rfl|⟨a,p,u,v,sc,ro,wo,rfl,rfl,_,_⟩
    · cases tail; simp [New,fire_pending f]
    · cases tail with
      | cons _ _ _ f' last =>
        cases last; simp [New,fire_pending f',fire_pending f]

theorem without {α : Type} {pre post : List α} {o z}
    (nd : (pre ++ o :: post).Nodup) :
    z ∈ pre ++ post ↔ z ∈ pre ++ o :: post ∧ z ≠ o := by
  have h := List.nodup_cons.mp (List.perm_middle.nodup_iff.mp nd)
  rw [List.perm_middle.mem_iff,List.mem_cons]
  exact ⟨fun hz => ⟨.inr hz,fun e => h.1 (e ▸ hz)⟩,fun hz => hz.1.resolve_left hz.2⟩

theorem single (mv : step l s a u) (inv : Tickets s) (cas : CasCursors s)
    (res : ReservesAll l s a ra) :
    ∃ A, Effect s u a A s.mem ∧ Bounds A ra := by
  cases mv with
  | @segment z p seg mem atPC code owner _ _ =>
    refine ⟨[_],⟨rfl,by simp [New]⟩,⟨by simp,by simp [Occurrence.event?]⟩⟩
  | @fire z e es k final vs atPC _ g =>
    have h := fireGroup_shape g
    refine ⟨_,⟨h.1,fun o => ?_⟩,⟨by simp,?_⟩⟩
    · simpa using group_pending g (cas _ _ _ _ atPC) o
    · intro occ occIn a ev E
      obtain ⟨x,hx,rfl⟩ := List.mem_map.mp occIn
      change some (x.actor, x.event) = some (a,ev) at E
      cases E
      obtain ⟨act,acc,bumps,_⟩ := (reserves_waiting res atPC).2 x hx
      exact ⟨act,bumps,fun k p m hk => (acc k p m hk).1⟩
  | @deliver pre post o b old out bound _ _ _ _ _ =>
    have m : o ∈ s.pending := by rw [out]; simp
    obtain ⟨own,_,acc,_,cnt⟩ := res.2 o m rfl
    refine ⟨[_],⟨rfl,fun z => ?_⟩,⟨by simp,?_⟩⟩
    · have nd := inv.2
      rw [out] at nd
      dsimp only
      rw [without (o:=o) (nd.of_map _),← out]
      simp only [New,List.cons.injEq,reduceCtorEq,false_and,exists_false,or_false,
        ne_eq,Choice.delivery.injEq]
      exact ⟨fun h => ⟨h.1,fun e => h.2 (List.inj_on_of_nodup_map inv.2 h.1 m e.symm)⟩,
        fun h => ⟨h.1,fun e => h.2 (by rw [e])⟩⟩
    · intro z hz a ev e
      obtain rfl := List.mem_singleton.mp hz
      change some (o.owner,Event.complete o.transfer) = some (a,ev) at e
      cases e
      exact ⟨own,cnt,fun k p m hk => (acc k p m hk).1⟩

theorem frame (sound : SoundLaunch l)
    (canonical : ∀ m p z, l.cells.put m p z = m.putCell p z)
    (cas : CasCursors s) (g : step l s b v) (hb : ReservesAll l s b rb)
    (apart : Independent ra rb) :
    (∀ p ∈ ra.reads, v.mem.cell p = s.mem.cell p) ∧
    ∀ z ∈ ra.agents, s.pc z = v.pc z ∧ s.mem.context z = v.mem.context z := by
  cases b with
  | agent w =>
    obtain ⟨ovr,pc⟩ := step_frame sound canonical g hb cas
    refine ⟨fun p hp => ovr.2.2.1 p
      (fun h => writes_apart (independent_symm apart) h (.inl hp)),fun z hz => ?_⟩
    have ne : z ≠ w := fun e => (apart.1 z hz w hb.1).1 (e ▸ within_refl z)
    exact ⟨by rw [pc,Function.update_of_ne ne],(ovr.2.2.2.2 z ne).symm⟩
  | delivery n =>
    cases g with
    | @deliver pre post o b old out bound _ _ _ _ _ =>
      have m : o ∈ s.pending := by rw [out]; simp
      obtain ⟨_,_,acc,_⟩ := hb.2 o m rfl
      refine ⟨fun p hp => deliver_other canonical _ _ _ _ (fun key =>
        writes_apart (independent_symm apart) (deliverKeys_sub bound acc p key) (.inl hp)),?_⟩
      intro z _
      exact ⟨rfl,congrFun (deliver_frame canonical s.toMachine o b old).2.symm z⟩

theorem agent_blocks {z : Agent} (sound : SoundLaunch l)
    (f : step l s (.agent z) u) (f' : step l v (.agent z) y)
    (ha : Reserves l s (.agent z) ra) (agree : ∀ p ∈ ra.reads, v.mem.cell p = s.mem.cell p)
    (pc : s.pc z = v.pc z) (ctx : s.mem.context z = v.mem.context z)
    (hu : u.history = s.history ++ A) (hy : y.history = v.history ++ B) : A = B := by
  cases f with
  | @segment _ i seg mem atPC code owner _ _ =>
    subst code
    cases f' with
    | fire vpc => rw [← pc,atPC] at vpc; cases vpc
    | segment vpc code' =>
      rw [← pc,atPC] at vpc
      cases vpc
      subst code'
      have rd := (reserves_ready ha atPC).2.1
      have agreeOn : DistState.AgreesOn (((l.program z).segment i).reads s.mem) s.mem v.mem :=
        fun p hp => (agree p (rd hp)).symm
      have local0 : DistState.SameLocal ((l.program z).segment i).agent s.mem v.mem := by
        rw [owner]; exact sameLocal_of_context ctx
      obtain ⟨hr,hw,_⟩ := (sound.footprints z i).reads_determine s.mem v.mem agreeOn local0
      dsimp only at hu hy
      rw [← List.append_cancel_left hu,← List.append_cancel_left hy,hr,hw]
  | fire atPC _ events =>
    cases f' with
    | segment vpc => rw [← pc,atPC] at vpc; cases vpc
    | fire vpc _ events' =>
      rw [← pc,atPC] at vpc; cases vpc
      exact List.append_cancel_left (hu.symm.trans (fireGroup_shape events).1) |>.trans
        (List.append_cancel_left ((fireGroup_shape events').1.symm.trans hy))

theorem delivery_old {n : Nat} (ha : DeliveryReserves s n ra)
    (inv : Tickets s) (e : Effect s v b B s.mem)
    (o : Outstanding) (m : o ∈ v.pending) (st : o.start = n) : o ∈ s.pending := by
  obtain ⟨prior,hp,q⟩ := ha.1
  rcases (e.pend o).mp m with old|fresh
  · exact old.1
  · have := inv.1 prior hp; have := fresh.start; omega

theorem delivery_blocks {n : Nat}
    (f : step l s (.delivery n) u) (f' : step l v (.delivery n) y) (inv : Tickets s)
    (old : ∀ o ∈ v.pending, o.start = n → o ∈ s.pending)
    (hu : u.history = s.history ++ A) (hy : y.history = v.history ++ B) : A = B := by
  generalize h1 : Choice.delivery n = c at f
  generalize h2 : Choice.delivery n = d at f'
  cases f with
  | segment => cases h1
  | fire => cases h1
  | @deliver pre post o _ _ out =>
    cases f' with
    | segment => cases h2
    | fire => cases h2
    | @deliver pre' post' o' _ _ out' =>
      injection h1 with s1
      injection h2 with s2
      have m : o ∈ s.pending := by rw [out]; simp
      have m' := old o' (by rw [out']; simp) s2.symm
      cases List.inj_on_of_nodup_map inv.2 m m' (s1.symm.trans s2)
      exact (List.append_cancel_left hu).symm.trans (List.append_cancel_left hy)

/-- Follow the other edge of the square. The same block is emitted and any
captured payload is unchanged because its source reads were reserved. -/
theorem shifted (sound : SoundLaunch l)
    (canonical : ∀ m p z, l.cells.put m p z = m.putCell p z)
    (inv : Tickets s) (cas : CasCursors s) (f : step l s a u) (g : step l s b v)
    (f' : step l v a y) (ha : ReservesAll l s a ra) (hb : ReservesAll l s b rb)
    (apart : Independent ra rb) (first : Effect s u a A s.mem)
    (other : Effect s v b B s.mem) (bd : Bounds A ra) :
    Effect v y a A s.mem := by
  obtain ⟨agree,acts⟩ := frame sound canonical cas g hb apart
  have shifted : ReservesAll l v a ra := by
    cases a with
    | agent z => exact reserves_transfer sound ha f' (acts _ ha.1).1 agree (acts _ ha.1).2
    | delivery n =>
      refine ⟨?_,fun o m st => ha.2 o (delivery_old ha inv other o m st) st⟩
      cases f' with
      | @deliver pre post o _ _ out => exact ⟨o,by rw [out]; simp,rfl⟩
  obtain ⟨L,e,_⟩ := single f' (tickets_step inv g) (casCursors_step sound cas g) shifted
  have same : A = L := by
    cases a with
    | agent z => exact agent_blocks sound f f' ha agree (acts _ ha.1).1 (acts _ ha.1).2 first.hist e.hist
    | delivery => exact delivery_blocks f f' inv (delivery_old ha inv other) first.hist e.hist
  subst L
  refine ⟨e.hist,fun o => ?_⟩
  rw [e.pend]
  exact or_congr Iff.rfl ⟨fun h => h.change bd agree,
    fun h => h.change bd (fun p hp => (agree p hp).symm)⟩

/-! ## Transport through the rotation -/

theorem left (n a b i : Nat) (lo : n ≤ i) (hi : i < n+a) : rotate n a b i = i+b := by
  simp [rotate, Nat.not_lt.mpr lo,hi]

theorem right (n a b i : Nat) (lo : n+a ≤ i) (hi : i < n+a+b) : rotate n a b i = i-a := by
  simp [rotate,Nat.not_lt.mpr lo,hi,show ¬ i < n by omega]

theorem outside (n a b i : Nat) (away : i < n ∨ n+a+b ≤ i) : rotate n a b i = i := by
  simp only [rotate,Equiv.coe_fn_mk]
  split_ifs <;> omega

theorem swap_index (H A B : List Occurrence) (i : Nat) :
    (H ++ A ++ B)[i]? = (H ++ B ++ A)[rotate H.length A.length B.length i]? := by
  by_cases first : i < H.length
  · rw [outside _ _ _ _ (.inl first)]
    rw [List.append_assoc,List.append_assoc,List.getElem?_append_left first,
        List.getElem?_append_left first]
  by_cases ha : i < H.length + A.length
  · rw [left _ _ _ _ (by omega) ha,
        List.getElem?_append_left (by simpa using ha),
        List.getElem?_append_right (Nat.le_of_not_lt first),
        List.getElem?_append_right (by simp; omega : (H ++ B).length ≤ i + B.length)]
    congr 1; simp; omega
  by_cases hb : i < H.length + A.length + B.length
  · rw [right _ _ _ _ (by omega) hb,
        List.getElem?_append_right (by simpa using Nat.le_of_not_lt ha),
        List.getElem?_append_left (by simp; omega : i - A.length < (H ++ B).length),
        List.getElem?_append_right (by omega : H.length ≤ i - A.length)]
    congr 1; simp; omega
  · rw [outside _ _ _ _ (.inr (by omega))]
    rw [List.getElem?_eq_none (by simp; omega),List.getElem?_eq_none (by simp; omega)]

theorem skip {init c X E} (bd : Bounds A ra) (hn : c ∉ ra.counters) :
    Counter.value init (X ++ A.filterMap Occurrence.event? ++ E) c =
      Counter.value init (X ++ E) c := by
  apply value_skip
  rintro ⟨a,e⟩ hz bump eq same
  obtain ⟨z,hm,ev⟩ := List.mem_filterMap.mp hz
  exact hn (same ▸ (bd.actors z hm a e ev).2.1 bump eq)

theorem count_swapped (X : Trace) (aBound : Bounds A ra) (bBound : Bounds B rb)
    (apart : Independent ra rb) (init c) :
    Counter.value init (X ++ A.filterMap Occurrence.event? ++ B.filterMap Occurrence.event?) c =
    Counter.value init (X ++ B.filterMap Occurrence.event? ++ A.filterMap Occurrence.event?) c := by
  by_cases ha : c ∈ ra.counters
  · have no : c ∉ rb.counters := fun h => Set.disjoint_left.mp apart.2.2.2.1 ha h
    rw [skip bBound no]
    simpa using (skip (X:=X ++ A.filterMap Occurrence.event?) (E:=[]) (init:=init) bBound no)
  · rw [skip aBound ha]
    simpa using (skip (X:=X ++ B.filterMap Occurrence.event?) (E:=[]) (init:=init) aBound ha).symm

theorem reserved_old (ha : ReservesAll l s a ra) (inv : Tickets s) {i : Nat}
    (hi : s.history.length ≤ i) : a ≠ .delivery i := by
  rintro rfl
  obtain ⟨o,ho,e⟩ := ha.1
  exact (inv.1 o ho).not_ge (e ▸ hi)

theorem classified (inv : Tickets s) (hb : ReservesAll l s b rb)
    (f : Effect s u a A s.mem) (g' : Effect u x b B s.mem) (o : Outstanding) :
    o ∈ x.pending ↔
      (o ∈ s.pending ∧ a ≠ .delivery o.start ∧ b ≠ .delivery o.start) ∨
      New s.mem A s.history.length o ∨ New s.mem B (s.history.length+A.length) o := by
  rw [g'.pend,f.pend,f.hist,List.length_append]
  have fresh : New s.mem A s.history.length o → b ≠ .delivery o.start :=
    fun h => reserved_old hb inv (by rw [h.start])
  tauto

theorem match_pending (inv : Tickets s) (nd : Tickets x) (nd' : Tickets y)
    (ha : ReservesAll l s a ra) (hb : ReservesAll l s b rb)
    (pa : Bounds A ra) (pb : Bounds B rb)
    (f : Effect s u a A s.mem) (g : Effect s v b B s.mem)
    (f' : Effect v y a A s.mem) (g' : Effect u x b B s.mem) :
    (x.pending.map (ticket (rotate s.history.length A.length B.length))).Perm y.pending := by
  let ρ := rotate s.history.length A.length B.length
  have pos := pa.positive
  have pos' := pb.positive
  have lft : ρ s.history.length = s.history.length+B.length := left _ _ _ _ le_rfl (by omega)
  have rgt : ρ (s.history.length+A.length) = s.history.length := by
    unfold ρ; rw [right _ _ _ _ le_rfl (by omega)]; omega
  have fixed : ∀ o ∈ s.pending, ticket ρ o = o := by
    intro o ho; unfold ticket ρ; rw [outside _ _ _ _ (.inl (inv.1 _ ho))]
  have inj : Function.Injective (ticket ρ) :=
    Function.LeftInverse.injective (g := ticket ρ.symm) (ticket_inv ρ)
  apply (List.perm_ext_iff_of_nodup ((nd.2.of_map _).map inj) (nd'.2.of_map _)).mpr
  intro o
  rw [List.mem_map,classified inv ha g f']
  constructor
  · rintro ⟨z,hz,rfl⟩
    rcases (classified inv hb f g' z).mp hz with ⟨old,na,nb⟩|one|two
    · rw [fixed z old]; exact .inl ⟨old,nb,na⟩
    · exact .inr (.inr (lft ▸ one.map ρ))
    · exact .inr (.inl (rgt ▸ two.map ρ))
  · rintro (⟨old,nb,na⟩|one|two)
    · exact ⟨o,(classified inv hb f g' o).mpr (.inl ⟨old,na,nb⟩),fixed o old⟩
    · refine ⟨ticket ρ.symm o,(classified inv hb f g' _).mpr (.inr (.inr ?_)),by simp [ρ,ticket]⟩
      exact (ρ.symm_apply_eq.mpr rgt.symm) ▸ one.map ρ.symm
    · refine ⟨ticket ρ.symm o,(classified inv hb f g' _).mpr (.inr (.inl ?_)),by simp [ρ,ticket]⟩
      exact (ρ.symm_apply_eq.mpr lft.symm) ▸ two.map ρ.symm

theorem fence_in {H : List Occurrence} (bd : Bounds A ra) (i : Nat)
    (lo : H.length ≤ i) {z m}
    (hf : ((H ++ A)[i]? >>= Occurrence.event?) = some (z,.fence (.shmem m))) :
    z ∈ ra.agents := by
  rw [List.getElem?_append_right lo] at hf
  obtain ⟨o,ho,h⟩ := Option.bind_eq_some_iff.mp hf
  exact (bd.actors o (List.mem_of_getElem? ho) z _ h).1

/-- The rotation only crosses a put and a fence if they come from different
blocks. Independence rules out coverage for exactly those pairs. -/
theorem match_cuts (inv : Tickets s) (hb : ReservesAll l s b rb)
    (pa : Bounds A ra) (pb : Bounds B rb) (apart : Independent ra rb)
    (f : Effect s u a A s.mem) (g' : Effect u x b B s.mem)
    (o : Outstanding) (ho : o ∈ x.pending) (i : Nat) (z : Agent) (m : MemOrder)
    (hf : (x.history[i]? >>= Occurrence.event?) = some (z,.fence (.shmem m)))
    (cov : FenceCovers z o.owner) :
    let ρ := rotate s.history.length A.length B.length
    (o.start < i ↔ ρ o.start < ρ i) ∧ (i < o.start ↔ ρ i < ρ o.start) := by
  dsimp only
  rw [g'.hist,f.hist] at hf
  have posa := pa.positive
  have posb := pb.positive
  have noA : o.owner ∈ rb.agents → ¬ (s.history.length ≤ i ∧ i < s.history.length+A.length) := by
    rintro own ⟨lo,hi⟩
    rw [List.getElem?_append_left (by simpa using hi)] at hf
    exact fenceCovers_apart apart (fence_in pa _ lo hf) own cov
  have noB : o.owner ∈ ra.agents →
      ¬ (s.history.length+A.length ≤ i ∧ i < s.history.length+A.length+B.length) := by
    rintro own ⟨lo,hi⟩
    exact fenceCovers_apart (independent_symm apart)
      (fence_in (H:=s.history ++ A) pb _ (by simpa using lo) hf) own cov
  rcases (classified inv hb f g' o).mp ho with ⟨old,_⟩|one|two
  · have lt := inv.1 o old
    rw [outside _ _ _ _ (.inl lt)]
    simp only [rotate,Equiv.coe_fn_mk]
    split_ifs <;> omega
  · have := noB (one.owner pa)
    rw [one.start,left _ _ _ _ le_rfl (by omega)]
    simp only [rotate,Equiv.coe_fn_mk]
    split_ifs <;> omega
  · have := noA (two.owner pb)
    rw [two.start,right _ _ _ _ le_rfl (by omega)]
    simp only [rotate,Equiv.coe_fn_mk]
    split_ifs <;> omega

end StepCommSim

/-- UNSIGNED (#1333). The C1 swap over every choice, now with suffix
simulation. As in #51 the two deliveries of a single owner cannot swap. -/
theorem step_comm_sim (sound : SoundLaunch l)
    (canonical : ∀ m p z, l.cells.put m p z = m.putCell p z)
    {σ₀ : DistState} {pre : Schedule} {a b : Choice} {final : Config P}
    (reach : Run l (l.initial σ₀) pre s)
    (first : Run l s [a,b] final) (ra rb : Resources) (ha : ReservesAll l s a ra)
    (hb : ReservesAll l s b rb) (apart : Independent ra rb) :
    ∃ swapped, Run l s [b,a] swapped ∧ Sim final swapped := by
  obtain ⟨sw,run,mem,pc⟩ := step_comm_choices sound canonical reach first ra rb ha hb apart
  refine ⟨sw,run,?_⟩
  obtain ⟨u,f,g'⟩ : ∃ u, step l s a u ∧ step l u b final := by
    cases first with | cons e r => cases r with | cons d e' => cases e'; exact ⟨_, e, d⟩
  obtain ⟨v,g,f'⟩ : ∃ v, step l s b v ∧ step l v a sw := by
    cases run with | cons e r => cases r with | cons d e' => cases e'; exact ⟨_, e, d⟩
  have inv := tickets_run reach
  have cas := casCursors_run sound reach (casCursors_initial l σ₀)
  obtain ⟨A,eA,pa⟩ := single f inv cas ha
  obtain ⟨B,eB,pb⟩ := single g inv cas hb
  have dA := shifted sound canonical inv cas f g f' ha hb apart eA eB pa
  have dB := shifted sound canonical inv cas g f g' hb ha (independent_symm apart) eB eA pb
  refine ⟨_,pc.symm,mem.symm,?_,?_,
    .square ha hb apart f g f' g' eA.hist eB.hist dB.hist dA.hist,
    match_pending inv (tickets_step (tickets_step inv f) g')
      (tickets_step (tickets_step inv g) f') ha hb pa pb eA eB dA dB,?_,?_,?_,
    match_cuts inv hb pa pb apart eA dB⟩
  · simp only [dA.hist,dB.hist,eA.hist,eB.hist,List.length_append]; omega
  · intro i hi
    simp only [dB.hist,eA.hist,List.length_append] at hi
    exact outside _ _ _ _ (.inr hi)
  · intro i; rw [dA.hist,dB.hist,eA.hist,eB.hist,swap_index]
  · apply List.Perm.filterMap
    rw [dA.hist,dB.hist,eA.hist,eB.hist,List.append_assoc,List.append_assoc]
    exact List.perm_append_comm.append_left _
  · intro init c
    simp only [Machine.trace,dA.hist,dB.hist,eA.hist,eB.hist,List.filterMap_append]
    exact count_swapped _ pa pb apart init c

#axiomsClean step_comm_sim
#axiomsClean sim_step
#axiomsClean sim_run
#axiomsClean sim_complete
#axiomsClean StepCommSim.Aligned.flight
#axiomsClean StepCommSim.Aligned.fence
#axiomsClean StepCommSim.Aligned.between
#axiomsClean Sim.symm
#axiomsClean Sim.trans
#axiomsClean Sim.refl

end VeriTile.Dist
