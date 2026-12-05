import bench.dist.tutorials.T06.Proofs.PhysicalValues
import VeriTile.Dist.Judgment
namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private fields appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private fireHistory from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private separate Payload Payload.snapshot everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

private theorem extend {w : CellWrites} {init : DistState} {s f : Config Nat} {cs ch}
    (r : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs s)
    (one : step (launch Bool.true w) s ch f) :
    Run (launch Bool.true w) ((launch Bool.true w).initial init) (cs ++ [ch]) f :=
  appendRun r (.cons one (.nil _))

private def Ownership (h : History) := ∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a

private theorem owners {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) : Ownership f.history := by
  have one_ {s z : Config Nat} {xs ch} (pre : Run (launch Bool.true w) ((launch Bool.true w).initial init) xs s)
      (h : Ownership s.history) (step_ : step (launch Bool.true w) s ch z) : Ownership z.history := by
    intro o ho b prog
    cases step_ with
    | segment =>
      obtain old | last := List.mem_append.mp ho
      · exact h _ old _ prog
      · simp only [List.mem_singleton] at last; subst o; exact Option.some.inj prog
    | fire atPC _ group =>
      obtain ⟨e,_,rfl,rfl⟩ := waiting_own_event pre atPC
      rw [fireHistory group] at ho
      obtain old | last := List.mem_append.mp ho
      · exact h _ old _ prog
      · simp only [List.map_cons,List.map_nil,List.mem_singleton] at last; subst o; exact Option.some.inj prog
    | deliver =>
      obtain old | last := List.mem_append.mp ho
      · exact h _ old _ prog
      · simp only [List.mem_singleton] at last; subst o; cases prog
  have go {s z : Config Nat} {xs ys} (pre : Run (launch Bool.true w) ((launch Bool.true w).initial init) xs s)
      (rest : Run (launch Bool.true w) s ys z) (h : Ownership s.history) : Ownership z.history := by
    induction rest generalizing xs with
    | nil => exact h
    | cons one _ ih => exact ih (extend pre one) (one_ pre h one)
  exact go (.nil _) run (by simp [Ownership,Launch.initial])

theorem phase_sound (w : CellWrites) : SoundLaunch (launch Bool.true w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => Tests.FetchAddObservation.emptySound a
  pidLength := by
    intro a c start ca
    by_cases h : a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf)
    · obtain ⟨_, h | h⟩ := h <;> rw [h] at ca <;> cases ca <;> rfl
    · simp [launch,h] at start
  groups := by
    intro a pc s h t k op
    cases hh : (events Bool.true a)[pc]? with
    | none => simp [launch,hh] at op
    | some e =>
      simp [launch,hh] at op
      obtain ⟨rfl,rfl,_⟩ := op
      exact ⟨Or.inl rfl,by simpa using Tests.FetchAddObservation.own a⟩
  nestedPath := by
    intro init cs f run x hx y hy a px py
    rw [owners run x hx a px,owners run y hy a py]
    exact Or.inl (Tests.FetchAddObservation.own a)
  uniqueThreadPath := by
    intro init cs f run x hx y hy c g t ox oy a b px py
    exact (owners run x hx a px).symm.trans (ox.trans (oy.symm.trans (owners run y hy b py)))

private theorem source_available {w : CellWrites} {init : DistState} {cs s} (r : Fin 4)
    (pre : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs s) :
    ¬ InFlight s.trace (srcOf r) := by
  intro ⟨t,live,hit⟩
  have b := runBalance pre t (by simp [balanced,Launch.initial,Machine.trace])
  unfold balanced at b
  unfold Transfer.pending at live
  have n : 0 < s.pending.countP (fun o => o.transfer = t) := by omega
  obtain ⟨o,ho,eq⟩ := List.countP_pos_iff.mp n
  have eq' : o.transfer = t := of_decide_eq_true eq
  obtain ⟨_,snapshot,_⟩ := everyPayload pre
  obtain ⟨q,route,_⟩ := snapshot o ho
  rw [← eq',route,(fields q).2.1,List.mem_singleton] at hit
  exact separate r q hit
#axiomsClean phase_sound

private theorem inactiveFence (a : Agent) {e : Event} (src : SourceEvent a e) (s : Machine) :
    ¬ PendingFence s ⟨a,e,.noValue⟩ := by
  rintro ⟨old,mem,i,mode,b,p,r,blocking,covers,before,fenced,event,word,_⟩
  cases src <;> simp [arrive,waitFor,waitAll] at event
  subst b; cases word

private theorem permit {w : CellWrites} {init : DistState} {cs s} {a : Agent} {e : Event}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs s) (src : SourceEvent a e) :
    e.AccessibleBy (launch Bool.true w).symm a ∧ (∀ k p m, (k,p,m) ∈ e.accesses → ¬ InFlight s.trace p) := by
  cases src with
  | initiate r who =>
    rw [who]
    have accesses : (Event.initiate (transfer r)).accesses = [(.load,srcOf r,.plain)] := by
      simp [Event.accesses,(fields r).1,(fields r).2.2.1]
    constructor
    · intro k p m hp; rw [accesses] at hp; simp at hp
      obtain ⟨_,rfl,_⟩ := hp; exact ⟨trivial,Or.inl rfl⟩
    · intro k p m hp; rw [accesses] at hp; simp at hp
      obtain ⟨_,rfl,_⟩ := hp; exact source_available r run
  | acquire | arrive | leave =>
    constructor <;> intro k p m hp <;> simp [waitFor,waitAll,arrive,Event.accesses,Bump.accesses] at hp

private theorem wait_or_block (w : CellWrites) (s : Machine) (a : Agent) (c : Counter) (threshold : Nat)
    (nw : ∀ p, c ≠ .word p) :
    (∃ mem pending v, Fire (launch Bool.true w) s ⟨a,.wait c .ge threshold (.shmem .acquire),.noValue⟩ mem pending v) ∨
    (∃ old, s.count? (launch Bool.true w).initialCount c = some old ∧ ¬ Cmp.ge.holds old threshold) := by
  let old := Counter.value (launch Bool.true w).initialCount s.trace c
  have read : s.count? (launch Bool.true w).initialCount c = some old := by cases c <;> first | rfl | exact (nw _ rfl).elim
  by_cases enough : threshold ≤ old
  · exact Or.inl ⟨_,_,_,.wait _ _ _ _ _ old read enough⟩
  · exact Or.inr ⟨old,read,enough⟩

theorem phase_no_fault {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) : ¬ Fault (launch Bool.true w) f := by
  rintro (⟨a,cursor,atPC,disabled,unblocked⟩ | ⟨o,ho,bad⟩)
  swap
  · obtain ⟨_,snapshot,_⟩ := everyPayload run
    obtain ⟨q,route,_⟩ := snapshot o ho
    rcases bad with bad | ⟨k,p,m,hp,dead⟩ | ⟨b,hb,_,none_⟩ | ⟨b,p,hb,hw,_⟩
    · apply bad; rw [route]
      intro k p m hp
      simp [Event.accesses,(fields q).1,(fields q).2.1,(fields q).2.2.1,(fields q).2.2.2,Bump.accesses] at hp
      obtain ⟨-,rfl,-⟩ := hp
      exact ⟨trivial,Or.inr rfl⟩
    · rw [route] at hp
      simp [Event.accesses,(fields q).1,(fields q).2.1,(fields q).2.2.1,(fields q).2.2.2,Bump.accesses] at hp
      obtain ⟨-,rfl,-⟩ := hp
      exact dead (Space.live_of_lifetime_kernel rfl)
    · rw [route, (fields q).2.2.2] at hb; cases hb; simp [Machine.count?] at none_
    · rw [route, (fields q).2.2.2] at hb; cases hb; cases hw
  cases cursor with
  | ready pc =>
    apply disabled
    exact ⟨_,.segment (pc := pc) (seg := idle a) atPC rfl rfl (by simp [idle]) rfl⟩
  | waiting x es k =>
    obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event run atPC
    obtain ⟨accessible,free⟩ := permit run src
    have fence := inactiveFence a src f.toMachine
    have owned : ∀ x ∈ ([⟨a,e,.noValue⟩] : List Emission), x.actor.within a := by
      simpa using Tests.FetchAddObservation.own a
    have enabled {mem pending v}
        (fire : Fire (launch Bool.true w) f.toMachine ⟨a,e,.noValue⟩ mem pending v) : False :=
      disabled ⟨_,.fire atPC owned (.cons accessible free fence fire (.nil _))⟩
    have blocked {c n} (eq : e = .wait c .ge n (.shmem .acquire))
        (bad : ∃ old, f.count? (launch Bool.true w).initialCount c = some old ∧ ¬ Cmp.ge.holds old n) : False := by
      obtain ⟨old,read,short⟩ := bad
      apply unblocked
      refine ⟨owned,[],⟨a,e,.noValue⟩,[],f.toMachine,[],rfl,.nil _,accessible,free,Or.inr ?_⟩
      exact ⟨c,.ge,n,.shmem .acquire,old,rfl,eq,read,short⟩
    cases src with
    | initiate r _ => exact enabled (.initiate _ _ (by simp [(fields r).1,(fields r).2.1]))
    | arrive r _ => exact enabled (.bump _ _ (Counter.value _ f.trace (.rendezvous 1)) (fun _ => rfl))
    | acquire r from_ _ =>
      obtain ⟨_,_,_,fire⟩ | bad := wait_or_block w f.toMachine a (.delivered (issuer from_)) 1 (by intro p h; cases h)
      · exact enabled fire
      · exact blocked rfl bad
    | leave r _ =>
      obtain ⟨_,_,_,fire⟩ | bad := wait_or_block w f.toMachine a (.rendezvous 1) 4 (by intro p h; cases h)
      · exact enabled fire
      · exact blocked rfl bad
#axiomsClean phase_no_fault
end VeriTile.Bench.T06.WorldBarrier
