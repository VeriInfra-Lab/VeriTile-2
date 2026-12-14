import VeriTile.Staging.Dist.StepCommSim
import tests.lean.dist.StepCommDelivery

/-! Concrete suffix replay and a fence-crossing counterexample (#1333). -/

namespace VeriTile.Tests.C1Suffix
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.StepCommDelivery
open private deliverMemory bumpMem from VeriTile.Dist.Exec

def before := opening pB (root pB) a
def afterB := opening pB before b
def swapped := initiated afterB

def putRes : Resources := ⟨{a},{pS},{pD},∅,{tr}⟩
def idleRes : Resources := ⟨{b},∅,∅,∅,∅⟩

theorem putReserves : Reserves (launch pB) before (.agent a) putRes := by
  simp [before,opening,next,Next.cursor,Reserves,putRes,emA,tr,
    Event.accesses,Event.bump?,AccessKind.reads,AccessKind.writes]
  intros; aesop

theorem idleReserves : Reserves (launch pB) before (.agent b) idleRes := by
  simp [before,opening,ba,root,Launch.initial,launch,idle,Reserves,idleRes]

theorem original : Run (launch pB) before [.agent a,.agent b] (opened pB) :=
  .cons (initStep _ _ (by simp [before,opening,next,Next.cursor]) rfl
    (notInFlight (by simp [before,opening,root,Launch.initial,Machine.trace,Occurrence.event?])))
    (.cons (openStep _ _ _ (by simp [initiated,before,opening,root,Launch.initial,launch,
        Function.update_of_ne ba])) (.nil _))

/-- The segment of b moves before a's initiation. -/
theorem swap : Sim (opened pB) swapped := by
  have pre : Run (launch pB) ((launch pB).initial start) [.agent a] before :=
    .cons (openStep _ _ _ (by simp [Launch.initial,launch])) (.nil _)
  have apart : Independent putRes idleRes := by simp [Independent,putRes,idleRes]; decide
  obtain ⟨v,r,h⟩ := step_comm_sim (sound pB) (fun _ _ _ => rfl) pre original
    putRes idleRes putReserves idleReserves apart
  have first : step (launch pB) before (.agent b) afterB :=
    openStep _ _ _ (by simp [before,opening,ba,root,Launch.initial,launch])
  have second : step (launch pB) afterB (.agent a) swapped :=
    initStep _ _ (by simp [afterB,before,opening,ab,next,Next.cursor]) rfl
      (notInFlight (by simp [afterB,before,opening,root,Launch.initial,Machine.trace,
          Occurrence.event?]))
  cases r with
  | cons f rest =>
    cases StepComm.step_agent_det first f
    cases rest with
    | cons g last =>
      cases StepComm.step_agent_det second g
      cases last
      exact h

theorem moved {ρ} (h : StepCommSim.Match ρ (opened pB) swapped) : ρ 1 = 2 := by
  have mem := h.2.image (o := o pB) (by simp [pendingOpened,o])
  have eq := List.mem_singleton.mp (show _ ∈ [outA afterB] from mem)
  exact congrArg Outstanding.start eq

theorem existsTicket {n u} (h : step (launch pB) swapped (.delivery n) u) :
    ∃ old ∈ swapped.pending, old.start = n := by
  cases h with
  | @deliver _ _ old _ _ eq => exact ⟨old, by simp [eq], rfl⟩

theorem freshTicket :
    (∃ u, step (launch pB) swapped (.delivery 2) u ∧ Sim (delivered pB (opened pB)) u) ∧
    ¬ ∃ u, step (launch pB) swapped (.delivery 1) u := by
  constructor
  · obtain ⟨ρ,u,h,d,s⟩ := sim_step swap (deliverStep pB (opened pB) rfl)
    rw [StepCommSim.choice, moved h] at d
    exact ⟨u,d,s⟩
  · rintro ⟨u,h⟩
    obtain ⟨old,member,value⟩ := existsTicket h
    change old ∈ [outA afterB] at member
    rw [List.mem_singleton.mp member] at value
    exact (by decide : 2 ≠ 1) value

/-- Replay the actual delivery in the other direction. -/
theorem renamesBack :
    ∃ v u, step (launch pB) swapped (.delivery 2) v ∧
      step (launch pB) (opened pB) (.delivery 1) u ∧ Sim v u := by
  obtain ⟨v,d,_⟩ := freshTicket.1
  obtain ⟨ρ,u,h,mv,eq⟩ := sim_step swap.symm d
  have old := h.2.image (o := outA afterB) (by change _ ∈ [outA afterB]; simp)
  have eq' := List.mem_singleton.mp (show _ ∈ [o pB] from old)
  have back : ρ 2 = 1 := congrArg Outstanding.start eq'
  rw [StepCommSim.choice,back] at mv
  exact ⟨v,u,d,mv,eq⟩

/-- A delivery can also be inside the swap, and consumes the pending entry. -/
theorem swapDelivery :
    ∃ t, Run (launch pB) (opened pB) [.delivery 1,.agent b] t ∧
      Sim (forward pB) t ∧ t.pending = [] := by
  obtain ⟨t,r,eq⟩ := step_comm_sim (sound pB) (fun _ _ _ => rfl) (reach pB)
      (forwardRun pB (by decide) (by decide)) (resB pB) resD (reserveB pB) (reserveD pB) separate
  refine ⟨t,r,eq,?_⟩
  obtain ⟨_,_,m⟩ := eq
  exact m.pending.symm.eq_nil

def stop (s : Config Bool) (u : Agent) : Config Bool :=
  {s with history := s.history ++ [.segment u ∅ ∅], pc := Function.update s.pc u none}

theorem finish (s : Config Bool) (u : Agent) (ready : s.pc u = some (.ready true)) :
    step (launch pB) s (.agent u) (stop s u) := by
  simpa [launch,idle,next,Next.cursor,stop] using
    step.segment (l := launch pB) (s := s) (a := u) (pc := Bool.true) (mem := s.mem) ready
      rfl rfl (by intro p hp; simp [launch,idle] at hp) rfl

noncomputable def final := stop (stop (backward pB) a) b

theorem suffix : Run (launch pB) (opened pB) [.delivery 1,.agent b,.agent a,.agent b] final := by
  have f := backwardRun pB (by decide) (by decide)
  cases f with | cons d rest =>
    cases rest with | cons g last =>
      cases last
      exact .cons d (.cons g
        (.cons (finish _ _ (by simp [backward,stored,delivered,opened,opening,initiated,ab]))
          (.cons (finish _ _ (by simp [stop,backward,stored,ba])) (.nil _))))

theorem complete : Complete final := by
  constructor
  · intro u
    by_cases ha : u = a
    · simp [final,stop,ha,ab]
    by_cases hb : u = b
    · simp [final,stop,hb]
    simp [final,stop,backward,stored,delivered,opened,opening,initiated,root,Launch.initial,
      launch,ha,hb]
  · simp [final,stop,backward,stored,delivered]

/-- Completing both agents and the transfer leaves all three writes visible. -/
theorem replay :
    ∃ v, Run (launch pB) swapped [.delivery 2,.agent b,.agent a,.agent b] v ∧
      Complete v ∧ v.mem.cell pD = .of .nat 5 ∧ v.mem.cell pF = .of .nat 1 ∧
        v.mem.cell pB = .of .nat 9 := by
  obtain ⟨ρ,v,h,r,k⟩ := sim_run swap suffix
  simp only [List.map_cons,List.map_nil,StepCommSim.choice,moved h] at r
  refine ⟨v,r,(sim_complete ⟨ρ,k⟩).mp complete,?_⟩
  rw [← k.2.mem]
  simp [final,stop,backward,stored,delivered,deliverMemory,bumpMem,o,outA,tr,sig,launch,
    canonical,start,pB,pS,pD,pF,SignalOp.apply,opened,opening,initiated,root,
    Launch.initial,DistState.putCell]

/- A machine-level guard test. Both histories record the same put and fence.
Moving the fence before the put changes the guard for a shmem SET on the same PE.
The test asks for one actual transition, with no reachability hypothesis. -/
def signal : Bump := ⟨.word pF,.set,7,.shmem .release⟩
def send : Emission := ⟨a,.bump signal,.noValue⟩
def fence : Occurrence := .issued a ⟨a,.fence (.shmem .release),.noValue⟩
def pending (n : Nat) : Outstanding := ⟨a,tr,n,some [start.cell pS]⟩

def guarded : Config Bool :=
  { mem := start, pending := [pending 0], history := [.issued a emA,fence],
    pc := fun _ => some (.waiting send [] (fun _ => Bool.true)) }

def crossed : Config Bool :=
  { guarded with pending := [pending 1], history := [fence,.issued a emA] }

theorem held : PendingFence guarded.toMachine send :=
  .inl ⟨pending 0, by simp [guarded],1,.release,signal,pF,0,rfl,.inl rfl,
    Nat.zero_lt_one,rfl,rfl,rfl,⟨.release,rfl⟩,rfl,pD,by simp [pending,tr],rfl⟩

theorem clear : ¬ PendingFence crossed.toMachine send := by
  rintro (⟨old,ho,i,mode,_,_,_,_,_,lt,found,_⟩ | ⟨⟨_,_,ev⟩,_⟩)
  · change old ∈ [pending 1] at ho
    rw [List.mem_singleton.mp ho] at lt
    change 1 < i at lt
    rw [List.getElem?_eq_none (by exact lt : crossed.history.length ≤ i)] at found
    cases found
  · cases ev

/-- The same crossing also destroys the ordering guard between two pending puts. -/
def two (s : Config Bool) : Config Bool :=
  {s with pending := pending 2 :: s.pending,history := s.history ++ [.issued a emA]}

theorem deliveryCut :
    FencedBefore (two guarded).toMachine (pending 0) (pending 2) ∧
    ¬ FencedBefore (two crossed).toMachine (pending 1) (pending 2) := by
  refine ⟨⟨rfl,rfl,⟨a,1,.release,.inl rfl,.inl rfl,Nat.zero_lt_one,by decide,rfl⟩,
    pD,by simp [pending,tr],pD,by simp [pending,tr],0,rfl,rfl⟩,?_⟩
  rintro ⟨_,_,⟨_,i,_,_,_,lt,gt,_⟩,_⟩
  change 1 < i at lt
  change i < 2 at gt
  omega

theorem blocked : ¬ ∃ u, step (launch pB) guarded (.agent a) u := by
  rintro ⟨u,h⟩
  cases h with
  | segment atPC => cases atPC
  | fire atPC _ group =>
    cases atPC
    cases group with
    | cons _ _ ok => exact ok held

theorem enabled : ∃ u, step (launch pB) crossed (.agent a) u := by
  refine ⟨_,step.fire (h:=send) (t:=[]) (k:=fun _ => true) (values:=[none]) rfl ?_
    (.cons ?_ ?_ clear (.bump a signal 0 (by simp [signal])) (.nil _))⟩
  · intro x hx; have eq := List.mem_singleton.mp hx; subst x; show a.within a; decide
  · intro k p m access
    simp [send,signal,Event.accesses,Bump.accesses] at access
    obtain ⟨rfl,rfl,rfl⟩ := access
    show AccessibleAt (fun _ => true) a pF; decide
  · intro k p m access
    simp [send,signal,Event.accesses,Bump.accesses] at access
    obtain ⟨rfl,rfl,rfl⟩ := access
    apply notInFlight
    simp [crossed,Machine.trace,Occurrence.event?,emA,fence,tr,pD,pF]

theorem noCrossing :
    guarded.history.Perm crossed.history ∧ guarded.mem = crossed.mem ∧ guarded.pc = crossed.pc ∧
    ¬ Sim guarded crossed := by
  refine ⟨List.Perm.swap ..,rfl,rfl,?_⟩
  rintro ⟨_,_,m⟩
  exact clear (m.fence held)

#axiomsClean swap
#axiomsClean freshTicket
#axiomsClean renamesBack
#axiomsClean swapDelivery
#axiomsClean replay
#axiomsClean noCrossing
#axiomsClean deliveryCut
#axiomsClean enabled
#axiomsClean blocked

end VeriTile.Tests.C1Suffix
