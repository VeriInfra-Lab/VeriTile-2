import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorker

/-! #1472. Schedule the trailing host barrier on the distributed receiver
grid. Run the delivery waits and arrival of each member before passing
any rendezvous wait. These events have no physical memory accesses. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist Layout SingleCall
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

namespace Trail

variable {l : Launch PC} {W sms k : Nat} {r : Fin W} {f : Config PC}

private def waits (W sms : Nat) := Grid.obligations Bool.true W sms
private def release := Grid.arrival Bool.true
private def acquire (W : Nat) := Event.wait trailCounter .ge W (.shmem .acquire)
private def plan (W sms : Nat) := waits W sms ++ [release, acquire W]

private structure Live (l : Launch PC) (W sms k : Nat) (f : Config PC) : Prop where
  empty : f.pending = []
  count : ∀ s i : Fin W, Counter.value l.initialCount f.trace (.delivered (sendAgentOf s i)) =
    (Grid.targets W sms i).length
  level : k ≤ Counter.value l.initialCount f.trace trailCounter

private inductive Action (W sms : Nat) : Nat → Event → Nat → Prop
  | obligation (k : Nat) (s i : Fin W) : Action W sms k
      (.wait (.delivered (sendAgentOf s i)) .ge (Grid.targets W sms i).length (.shmem .acquire)) k
  | arrive (k : Nat) : Action W sms k release (k+1)
  | leave : Action W sms W (acquire W) W

private def Moves (l : Launch PC) (sms : Nat) (r : Fin W) (f : Config PC)
    (j : Nat) (endPC : Option (Cursor PC)) : Prop :=
  ∃ ts g, Run l f ts g ∧ g.mem = f.mem ∧ Live l W sms j g ∧
    g.pc (trailProxyOf r) = endPC ∧ ∀ b, b ≠ trailProxyOf r → g.pc b = f.pc b

private theorem one {n j : Nat} {e : Event}
    (prog : l.program (trailProxyOf r) = proxyProgram (trailProxyOf r) (plan W sms))
    (live : Live l W sms k f) (pc : f.pc (trailProxyOf r) = some (.ready (.proxy n)))
    (hit : (plan W sms)[n]? = some e) (act : Action W sms k e j) :
    Moves l sms r f j (some (.ready (.proxy (n+1)))) := by
  let a := trailProxyOf r
  let x : Emission := ⟨a,e,.noValue⟩
  let mid : Config PC := { f with
    history := f.history ++ [.segment a ∅ ∅]
    pc := Function.update f.pc a (((l.program a).next (.proxy n) f.mem).cursor) }
  have code : idleSeg a = (l.program a).segment (.proxy n) := by
    rw [show l.program a = _ from prog]
    rfl
  have first : step l f (.agent a) mid :=
    step.segment (mem := f.mem) pc code rfl (fun _ h => by simp [idleSeg] at h) rfl
  have waiting : mid.pc a = some (.waiting x [] (fun _ => .proxy (n+1))) := by
    simp [mid, a, prog, proxyProgram, hit, Next.cursor, x]
  have tr : mid.trace = f.trace := by simp [mid, Machine.trace, Occurrence.event?]
  have fire : Fire l mid.toMachine x mid.mem mid.pending none := by
    unfold x
    cases act with
    | obligation _ s i =>
      have read := live.count s i
      rw [← tr] at read
      exact .wait a _ .ge _ (.shmem .acquire) _ (congrArg some read) le_rfl
    | arrive => exact .bump a _ (Counter.value l.initialCount mid.trace trailCounter) (fun _ => rfl)
    | leave =>
      have enabled := live.level
      rw [← tr] at enabled
      exact .wait a trailCounter .ge W (.shmem .acquire)
        (Counter.value l.initialCount mid.trace trailCounter) rfl enabled
  have noAccess : x.event.accesses = [] := by unfold x; cases act <;> rfl
  let g : Config PC := { mid with
    history := mid.history ++ [.issued a x]
    pc := Function.update mid.pc a (some (.ready (.proxy (n+1)))) }
  have second : step l mid (.agent a) g :=
    step.fire waiting (fun y hy => by obtain rfl := List.mem_singleton.mp hy; rfl)
      (.cons (fun _ _ _ h => by rw [noAccess] at h; contradiction)
        (fun _ _ _ h => by rw [noAccess] at h; contradiction)
        (by simp [PendingFence, mid, live.empty]) fire (.nil _))
  have trace : g.trace = f.trace ++ [(a,e)] := by
    rw [← tr]
    simp [g, x, Machine.trace, Occurrence.event?]
  refine ⟨_,g,.cons first (.cons second (.nil _)),rfl,⟨live.empty,?_,?_⟩,
    Function.update_self _ _ _,?_⟩
  · intro s i
    rw [trace, ← live.count s i]
    cases act <;> simp [Counter.value, List.foldl_append, Event.bump?, release, acquire,
      Grid.arrival, Grid.meeting, trailCounter, VeriTile.Dist.HostBarrier.counter]
  · rw [trace]
    have h := live.level
    cases act <;>
      simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil,
        Event.bump?, release, acquire, Grid.arrival, Grid.meeting, ↓reduceIte,
        SignalOp.apply] at h ⊢ <;> first | exact h | exact Nat.succ_le_succ h
  · intro b ne
    have neq : b ≠ a := ne
    simp only [g, mid, Function.update_of_ne neq]

private theorem arrive
    (prog : l.program (trailProxyOf r) = proxyProgram (trailProxyOf r) (plan W sms))
    (live : Live l W sms k f) (pc : f.pc (trailProxyOf r) = some (.ready (.proxy 0))) :
    Moves l sms r f (k+1) (some (.ready (.proxy ((waits W sms).length+1)))) := by
  have upTo (n : Nat) (le : n ≤ (waits W sms).length) :
      Moves l sms r f k (some (.ready (.proxy n))) := by
    induction n with
    | zero => exact ⟨[],f,.nil _,rfl,live,pc,fun _ _ => rfl⟩
    | succ n ih =>
      obtain ⟨_,m,left,mem,ok,atN,rest⟩ := ih (by omega)
      have lt : n < (waits W sms).length := le
      obtain ⟨s,i,eq⟩ := Grid.obligation_issuer (trail := Bool.true) (W := W)
        (sms := sms) (e := (waits W sms)[n]) (List.getElem_mem lt)
      obtain ⟨_,g,right,cells,still,next,other⟩ :=
        one prog ok atN (by unfold plan; rw [List.getElem?_append_left lt,
          List.getElem?_eq_getElem lt, eq]) (.obligation k s i)
      exact ⟨_,g,chain left right,cells.trans mem,still,next,
        fun a ne => (other _ ne).trans (rest _ ne)⟩
  obtain ⟨_,m,left,mem,ok,atN,rest⟩ := upTo _ le_rfl
  obtain ⟨_,g,right,cells,still,next,other⟩ :=
    one prog ok atN (by simp [plan]) (.arrive k)
  exact ⟨_,g,chain left right,cells.trans mem,still,next,fun a ne => (other _ ne).trans (rest _ ne)⟩

private theorem retire
    (prog : l.program (trailProxyOf r) = proxyProgram (trailProxyOf r) (plan W sms))
    (live : Live l W sms W f)
    (pc : f.pc (trailProxyOf r) = some (.ready (.proxy ((waits W sms).length+1)))) :
    Moves l sms r f W none := by
  obtain ⟨_,m,left,mem,ok,atN,rest⟩ :=
    one prog live pc (by unfold plan; rw [List.getElem?_append_right (by omega)]; simp) .leave
  let a := trailProxyOf r
  let n := (waits W sms).length + 1 + 1
  have done : (plan W sms)[n]? = none := List.getElem?_eq_none_iff.mpr (by simp [plan,n])
  let g : Config PC := { m with
    history := m.history ++ [.segment a ∅ ∅]
    pc := Function.update m.pc a (((l.program a).next (.proxy n) m.mem).cursor) }
  have code : idleSeg a = (l.program a).segment (.proxy n) := by
    rw [show l.program a = _ from prog]
    rfl
  have last : step l m (.agent a) g :=
    step.segment (mem := m.mem) atN code rfl (fun _ h => by simp [idleSeg] at h) rfl
  have trace : g.trace = m.trace := by simp [g, Machine.trace, Occurrence.event?]
  refine ⟨_,g,chain left (.cons last (.nil _)),mem,⟨ok.empty,?_,?_⟩,?_,?_⟩
  · rw [trace]
    exact ok.count
  · rw [trace]
    exact ok.level
  · simp [g, a, prog, proxyProgram, done, Next.cursor]
  · intro b ne
    exact (Function.update_of_ne ne _ _).trans (rest _ ne)

private theorem sweep (level : Nat → Nat) (start : PC) (stop : Option (Cursor PC))
    (live : Live l W sms (level 0) f)
    (pc : ∀ r : Fin W, f.pc (trailProxyOf r) = some (.ready start))
    (advance : ∀ (r : Fin W) (u : Config PC), Live l W sms (level r.val) u →
      u.pc (trailProxyOf r) = some (.ready start) → Moves l sms r u (level (r.val+1)) stop) :
    ∃ ts g, Run l f ts g ∧ g.mem = f.mem ∧ Live l W sms (level W) g ∧
      (∀ r : Fin W, g.pc (trailProxyOf r) = stop) ∧
      ∀ a, (∀ r : Fin W, a ≠ trailProxyOf r) → g.pc a = f.pc a := by
  have loop (n : Nat) (bound : n ≤ W) :
      ∃ ts g, Run l f ts g ∧ g.mem = f.mem ∧ Live l W sms (level n) g ∧
        (∀ r : Fin W, r.val < n → g.pc (trailProxyOf r) = stop) ∧
        ∀ a, (∀ r : Fin W, r.val < n → a ≠ trailProxyOf r) → g.pc a = f.pc a := by
    induction n with
    | zero => exact ⟨[],f,.nil _,rfl,live,by simp,fun _ _ => rfl⟩
    | succ n ih =>
      let r : Fin W := ⟨n,bound⟩
      obtain ⟨_,m,left,mem,ok,done,rest⟩ := ih (by omega)
      have ne (i : Fin W) (lt : i.val < n) : trailProxyOf r ≠ trailProxyOf i := by
        intro eq
        have bad : n = i.val := congrArg Fin.val (trailProxyOf_inj eq)
        omega
      obtain ⟨_,g,right,cells,still,atEnd,other⟩ :=
        advance r m ok ((rest _ ne).trans (pc _))
      refine ⟨_,g,chain left right,cells.trans mem,still,?_,?_⟩
      · intro i hi
        by_cases last : i.val = n
        · exact (show i = r from Fin.ext last).symm ▸ atEnd
        · exact (other _ (Ne.symm (ne i (by omega)))).trans (done i (by omega))
      · intro a avoid
        exact (other _ (avoid r (Nat.lt_succ_self _))).trans (rest _ (fun i hi => avoid i (by omega)))
  obtain ⟨_,g,run,mem,ok,done,rest⟩ := loop W le_rfl
  exact ⟨_,g,run,mem,ok,fun r => done r r.isLt,fun a ne => rest a (fun i _ => ne i)⟩

#axiomsClean one
/--
info: Trust assumptions used by one:
  none
-/
#guard_msgs in
#print_trust_assumptions one

#axiomsClean arrive
/--
info: Trust assumptions used by arrive:
  none
-/
#guard_msgs in
#print_trust_assumptions arrive

#axiomsClean retire
/--
info: Trust assumptions used by retire:
  none
-/
#guard_msgs in
#print_trust_assumptions retire

#axiomsClean sweep
/--
info: Trust assumptions used by sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep

end Trail
open Trail

/-- Starting at the trailing proxies' entry cursors, schedule every
planned delivery wait and arrival, then every rendezvous wait and exit.
The old counter need not be zero. No other program takes a step. -/
theorem trail_run {p : Params} {sms : Nat} {w : CellWrites} {f : Config PC} (rows cols : Nat)
    (ready : ∀ r : Fin p.W, f.pc (trailProxyOf r) = some (.ready (.proxy 0)))
    (count : ∀ s i : Fin p.W, f.count? (Grid.launch p sms w).initialCount (.delivered (sendAgentOf s i)) =
      some (Grid.targets p.W sms i).length)
    (empty : f.pending = []) :
    ∃ ts g, Run (plug p rows cols (Grid.launch p sms w)) f ts g ∧ g.mem = f.mem ∧ g.pending = [] ∧
      (∀ r : Fin p.W, g.pc (trailProxyOf r) = none) ∧
      (∀ a, (∀ r : Fin p.W, a ≠ trailProxyOf r) → g.pc a = f.pc a) := by
  let l := plug p rows cols (Grid.launch p sms w)
  have prog (r : Fin p.W) : l.program (trailProxyOf r) =
      proxyProgram (trailProxyOf r) (plan p.W sms) := by
    simp only [l,plug,decode_none (roleOf_trail r)]
    have h := (Grid.observer_plan p sms w Bool.true r).2.1
    simpa [Grid.observer,Grid.eventsOf,Grid.throughArrival,Grid.meeting,plan,waits,
      release,acquire,List.append_assoc] using h
  have beginRun : Live l p.W sms 0 f :=
    ⟨empty,fun s i => Option.some.inj (count s i),Nat.zero_le _⟩
  let waitAt := PC.proxy ((waits p.W sms).length + 1)
  obtain ⟨_,m,left,mem,mid,atWait,rest⟩ :=
    sweep id (.proxy 0) (some (.ready waitAt)) beginRun ready
      (fun r _ ok pc => arrive (prog r) ok pc)
  obtain ⟨_,g,right,cells,done,retired,other⟩ :=
    sweep (fun _ => p.W) waitAt none mid atWait
      (fun r _ ok pc => retire (prog r) ok pc)
  exact ⟨_,g,chain left right,cells.trans mem,done.empty,retired,
    fun a ne => (other _ ne).trans (rest _ ne)⟩

#axiomsClean trail_run
/--
info: Trust assumptions used by trail_run:
  none
-/
#guard_msgs in
#print_trust_assumptions trail_run

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
