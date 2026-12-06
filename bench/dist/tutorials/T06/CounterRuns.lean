import bench.dist.tutorials.T06.CompletionIdentity

namespace VeriTile.Bench.T06.TransferHandoff
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T06Put (k12)

/-- Exactly one physical CTA executes each nonlocal K12 grid. The counter is
per issuing agent, so repeated K12 submissions on one rank share it. -/
theorem issuer_per_launch (rank world localSize offset cells : Nat) :
    (k12 rank world localSize offset cells).completion =
      some ⟨.delivered (.cta ⟨rank,[0]⟩), .add, 1, .shmem .release⟩ := rfl

/-- Any list of actual K12 delivery events from a rank increments that one
CTA's signed counter once per event, including after a previous invocation.
The offsets may arrive in any order. This describes the counter value once the
deliveries have occurred; the count alone does not identify a destination. -/
theorem count_deliveries (init : Counter → Nat) (pre : Trace) (rank world locals cells : Nat)
    (offsets : List Nat) :
    let actor := Agent.cta ⟨rank,[0]⟩
    Counter.value init (pre ++ offsets.map (fun n => (actor,Event.complete (k12 rank world locals n cells))))
      (.delivered actor) = Counter.value init pre (.delivered actor) + offsets.length := by
  dsimp only
  induction offsets using List.reverseRecOn with
  | nil => simp
  | append_singleton ns n ih =>
    simp only [List.map_append, List.map_cons, List.map_nil, ← List.append_assoc]
    have tick (before : Trace) : Counter.value init (before ++
        [(.cta ⟨rank,[0]⟩,.complete (k12 rank world locals n cells))]) (.delivered (.cta ⟨rank,[0]⟩)) =
          Counter.value init before (.delivered (.cta ⟨rank,[0]⟩)) + 1 := by
      simp [Counter.value,List.foldl_append,Event.bump?,k12,SignalOp.apply]
    rw [tick,ih]
    simp [Nat.add_assoc]

/-- Arithmetic for a positive node count: split off the final index and count
the preceding indices. The pinned host-loop correspondence is checked by
`check_k12_submissions`; `count_deliveries` proves the physical counter
increment for an actual trace of those deliveries. -/
theorem cumulative_k12_count (nodes old : Nat) (positive : 0 < nodes) :
    List.range nodes = List.range (nodes-1) ++ [nodes-1] ∧
      old + (List.range (nodes-1)).length = old + (nodes-1) := by
  obtain ⟨last,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt positive)
  exact ⟨List.range_succ, by simp⟩

/-- A ready K13/K14 segment cannot read a physical destination between
issue and delivery of its outstanding K12. This holds for every launch,
independently of the host barrier's proposed meaning. -/
theorem pending_blocks_segment {P : Type} {l : Launch P} {s : Config P} {p : Addr}
    {a : Agent} {pc : P} (atPC : s.pc a = some (.ready pc))
    (reads : p ∈ ((l.program a).segment pc).reads s.mem) (flight : InFlight s.trace p) :
    ∀ f, ¬ step l s (.agent a) f := by
  intro f stepped
  cases stepped with
  | segment wherePC code _ access _ =>
    cases Option.some.inj (atPC.symm.trans wherePC)
    exact (access _ (by rw [code]; exact Or.inl reads)).2 flight
  | fire wherePC _ _ => cases Option.some.inj (atPC.symm.trans wherePC)

/-- Count concrete transfer descriptors, including the owner-bound completion
field. Different destinations of one issuer are distinct descriptors. -/
private def balanced (m : Machine) (t : Transfer) : Prop :=
  m.trace.countP (fun x => x.2 = .initiate t) =
    m.trace.countP (fun x => x.2 = .complete t) + m.pending.countP (fun o => o.transfer = t)

private theorem issuedBalance {P} {l : Launch P} {m : Machine} {x : Emission} {mem os v}
    (fires : Fire l m x mem os v) (a : Agent) (t : Transfer) (h : balanced m t) :
    balanced ⟨mem, m.history ++ [.issued a x], os⟩ t := by
  cases fires <;> simp_all [balanced,Machine.trace,Occurrence.event?,List.countP_append,
    List.countP_cons,Nat.add_assoc,Nat.add_comm]

private theorem groupBalance {P} {l : Launch P} {m f : Machine} {a xs vs} (run : FireGroup l a m xs f vs)
    (t : Transfer) (h : balanced m t) : balanced f t := by
  induction run with
  | nil => exact h
  | cons _ _ _ fire _ ih => exact ih (issuedBalance fire a t h)

private theorem stepBalance {P} {l : Launch P} {s f : Config P} {choice} (one : step l s choice f)
    (t : Transfer) (h : balanced s.toMachine t) : balanced f.toMachine t := by
  cases one with
  | segment => simpa [balanced,Machine.trace,Occurrence.event?] using h
  | fire _ _ group => exact groupBalance group t h
  | deliver pending _ _ _ _ _ _ =>
    simp [balanced,Machine.trace,Occurrence.event?,List.countP_append,List.countP_cons,pending] at h ⊢
    split <;> simp_all
    omega

private theorem runBalance {P} {l : Launch P} {s f : Config P} {schedule} (steps : Run l s schedule f)
    (t : Transfer) (h : balanced s.toMachine t) : balanced f.toMachine t := by
  induction steps with
  | nil => exact h
  | cons one _ ih => exact ih (stepBalance one t h)

/-- For any reachable launch prefix, an actual outstanding token makes every
destination cell in flight, including across repeated identical descriptors. -/
theorem reachable_pending_inFlight {P} {l : Launch P} {initial : DistState} {s : Config P}
    {schedule : Schedule} (run : Run l (l.initial initial) schedule s) {o : Outstanding}
    (pending : o ∈ s.pending) {p : Addr} (dest : p ∈ o.transfer.dst) : InFlight s.trace p := by
  have start : balanced (l.initial initial).toMachine o.transfer := by simp [balanced,Launch.initial,Machine.trace]
  have h := runBalance run o.transfer start
  have count : 0 < s.pending.countP (fun e => e.transfer = o.transfer) := by
    apply List.countP_pos_iff.mpr
    exact ⟨o,pending,by simp⟩
  refine ⟨o.transfer,?_,dest⟩
  unfold balanced at h
  unfold Transfer.pending
  omega

/-- The corresponding event-level guard, for a load emitted by a waiting
program. Segment reads and explicit load events obey the same availability
condition, even if unrelated transfers from the issuer have completed. -/
theorem pending_blocks_load {P} {l : Launch P} {s : Machine} {program actor p mode}
    (flight : InFlight s.trace p) (tail : List Emission) :
    ∀ f vs, ¬ FireGroup l program s (⟨actor,.access .load p mode,.noValue⟩ :: tail) f vs := by
  intro f vs group
  cases group with
  | cons _ available _ _ _ => exact available .load p mode (by simp [Event.accesses]) flight

/-- PE 5's delivery already raised the common issuer count to one. The
remaining physical transfer to PE 3 still excludes a plain load from PE 3.
This prefix contains two genuine puts and one actual delivery; the possible
one-count wait is an enablement predicate, not a fired step. -/
theorem wrong_delivery_does_not_enable_load (w : CellWrites) (s : DistState) :
    ∃ f, Run (CompletionIdentity.launch w) ((CompletionIdentity.launch w).initial s)
      [.agent writer,.agent writer,.agent writer,.agent writer,.delivery 3] f ∧
      f.mem.cell ⟨.global 5,"p2p",0⟩ = s.cell ⟨.global 1,"rs_per_node",2⟩ ∧
      Fire (CompletionIdentity.launch w) f.toMachine
        ⟨reader,.wait (.delivered writer) .ge 1 (.shmem .acquire),.noValue⟩ f.mem f.pending none ∧
      ∀ final vs, ¬ FireGroup (CompletionIdentity.launch w) reader f.toMachine
        [⟨reader,.access .load remote .plain,.noValue⟩] final vs := by
  obtain ⟨f,run,pending,_,copied,enabled⟩ := CompletionIdentity.oneCountIsNotCoverage w s
  let first : Outstanding := ⟨writer,k12 1 6 2 0 1,1,some [s.cell src]⟩
  have remains : first ∈ f.pending := by rw [pending]; exact List.mem_singleton.mpr rfl
  have dest : remote ∈ first.transfer.dst := by change remote ∈ (k12 1 6 2 0 1).dst; decide
  have flight := reachable_pending_inFlight run remains dest
  exact ⟨f,run,copied,enabled,pending_blocks_load flight []⟩

/-- Reachable K12 issue with the projected PE 3 reader ready. Its next step cannot
consume this cell until the outstanding transfer is delivered. Host/barrier
steps between issue and read cannot lift this check in any reachable launch.
This uses the signed access rule and gives no HB edge after delivery. -/
theorem physical_pending_refusal (w : CellWrites) (s : DistState) :
    ∃ f, Run (launch Bool.false w) ((launch Bool.false w).initial s)
      [.agent writer,.agent writer] f ∧ f.pc reader = some (.ready Bool.true) ∧
      InFlight f.trace remote ∧ ∀ z, ¬ step (launch Bool.false w) f (.agent reader) z := by
  obtain ⟨f,run,ready,pending,reads⟩ := pending_reader w s
  have inFlight := reachable_pending_inFlight run pending (by decide : remote ∈ packet.dst)
  exact ⟨f,run,ready,inFlight,pending_blocks_segment ready reads inFlight⟩


/-- A group cannot complete a pending transfer between two of its members.
A destination in flight before the group stays unavailable to a load at
any position, even if preceding group members can actually fire. -/
theorem pending_blocks_load_after {P} {l : Launch P} {s : Machine} {program actor p mode}
    (flight : InFlight s.trace p) (pre tail : List Emission) :
    ∀ f vs, ¬ FireGroup l program s (pre ++ ⟨actor,.access .load p mode,.noValue⟩ :: tail) f vs := by
  induction pre generalizing s with
  | nil => exact pending_blocks_load flight tail
  | cons e pre ih =>
    intro f vs group
    cases group with
    | cons _ _ _ fired rest =>
      apply ih _ _ _ rest
      obtain ⟨t,live,dst⟩ := flight
      refine ⟨t,?_,dst⟩
      have notComplete : e.event ≠ .complete t := by cases fired <;> simp
      change 0 < t.pending ((s.history ++ [Occurrence.issued program e]).filterMap Occurrence.event?)
      change 0 < t.pending (s.history.filterMap Occurrence.event?) at live
      simp only [List.filterMap_append,List.filterMap_cons,List.filterMap_nil,Occurrence.event?,
        Transfer.pending,List.countP_append,List.countP_cons,List.countP_nil,notComplete,decide_false] at *
      split <;> simp_all
      omega

/-- The uncovered PE3 reader can reach a ready PC whose physical read is
refused after K12 has issued. This reachable fault violates signed Safe. -/
theorem uncovered_fault (w : CellWrites) (s : DistState) :
    (∃ f, Run (launch Bool.false w) ((launch Bool.false w).initial s)
      [.agent writer,.agent writer] f ∧ Fault (launch Bool.false w) f) ∧ ¬Safe (launch Bool.false w) s := by
  obtain ⟨f,run,ready,_,refused⟩ := physical_pending_refusal w s
  have fault : Fault (launch Bool.false w) f := by
    unfold Fault
    try left
    exact ⟨reader,.ready Bool.true,ready,fun ⟨n,c⟩ => refused n c,trivial⟩
  exact ⟨⟨f,run,fault⟩,fun safe => safe.2.2 _ _ run fault⟩

#axiomsClean pending_blocks_load_after
#axiomsClean uncovered_fault
#print_trust_assumptions uncovered_fault

/-- A K12 delivery begins no program-order, rendezvous-arrival, or
initiation edge, and, while the issuer makes no PE-barrier arrival, no
barrier-completion edge (M6, #1091). A direct HB successor, or an occurrence
between the delivery and it (the `quiet` of a quiet-completion edge, #819), must
observe its issuer counter. -/
private theorem next_observes_issuer {P} {l : Launch P} {h : History} {p : Addr} {i j ticket : Nat}
    (arrived : h[i]? = some (Occurrence.delivered writer packet ticket))
    (noArrival : ∀ x ∈ h, ∀ n o, x.event? ≠ some (writer,.bump ⟨.rendezvous n,.add,1,.shmem o⟩))
    (edge : DirectHB l h p i j) :
    ∃ q a e mode, i < q ∧ q ≤ j ∧ (h[q]? >>= Occurrence.event?) = some (a,e) ∧
      e.acquireOf? = some (.delivered writer,mode) := by
  obtain ⟨x,y,hx,hy,ij,po | round | starts | synch | count | m6 | quiet⟩ := edge
  all_goals rw [arrived] at hx; cases hx
  · simp [Occurrence.program?] at po
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,atFirst,_⟩ := round
    simp [arrived,Occurrence.event?] at atFirst
  · obtain ⟨_,_,bad,_⟩ := starts; cases bad
  · obtain ⟨source,target,_,_,hs,ht,_,_,_,m,m',released,observed,_⟩ := synch
    cases hs
    change some (Counter.delivered writer,Mode.shmem .release) = _ at released
    cases released
    exact ⟨j,target.1,target.2,m',ij,le_rfl,by rw [hy]; exact ht,observed⟩
  · obtain ⟨actor,event,b,c,amount,mode,_,n,m',_,first,signal,last,_⟩ := count
    simp [arrived,Occurrence.event?] at first
    rcases first with ⟨rfl,rfl⟩
    change some (⟨Counter.delivered writer,SignalOp.add,1,Mode.shmem .release⟩ : Bump) = _ at signal
    cases signal
    exact ⟨j,b,_,m',ij,le_rfl,last,rfl⟩
  · obtain ⟨_,_,_,r,n,o,del,_,arr,_⟩ := m6
    rw [arrived] at del; cases del
    obtain ⟨y,hy,he⟩ := Option.bind_eq_some_iff.mp arr
    exact absurd he (noArrival y (List.mem_of_getElem? hy) n o)
  · obtain ⟨_, _, _, q, b, _, _, m, del, _, _, iq, qj, wait⟩ := quiet.counted
    rw [arrived] at del; cases del
    exact ⟨q, b, _, m, iq, qj.le, wait, rfl⟩

/-- A source segment that reads the physical PE 3 destination after delivery
races if the intervening history contains no observation of K12's counter.
Any number of stream milestones and other members' TEAM_WORLD rendezvous
events may occur there; the issuer itself makes no PE-barrier arrival in the
history (M6, #1091: its arrival would wait for the delivery and order it).
The history and actual physical read are explicit premises. -/
theorem race_after_unobserved_delivery {P} {l : Launch P} {h : History} {i j ticket : Nat}
    {read : Occurrence} (arrived : h[i]? = some (Occurrence.delivered writer packet ticket))
    (atRead : h[j]? = some read) (touches : read.access remote .load .plain) (lt : i < j)
    (noObserver : ∀ k : Nat, i < k → k ≤ j → ∀ (a : Agent) (e : Event) (mode : Mode),
      (h[k]? >>= Occurrence.event?) = some (a,e) → e.acquireOf? ≠ some (.delivered writer,mode))
    (noArrival : ∀ x ∈ h, ∀ n o, x.event? ≠ some (writer,.bump ⟨.rendezvous n,.add,1,.shmem o⟩)) :
    DataRace l h := by
  refine ⟨i,j,_,read,remote,.store,.load,.plain,.plain,lt,arrived,atRead,?_,touches,Or.inl rfl,id,?_⟩
  · change (AccessKind.store,remote,Mode.plain) ∈ [(.store,remote,.plain)]
    simp
  intro hb
  have firstEdge : ∃ k, DirectHB l h remote i k ∧ k ≤ j := by
    clear atRead lt noObserver
    induction hb with
    | single edge => exact ⟨_,edge,le_rfl⟩
    | tail _ edge ih =>
      obtain ⟨k,first,le⟩ := ih
      exact ⟨k,first,le.trans (HB.lt (Relation.TransGen.single edge)).le⟩
  obtain ⟨k,edge,le⟩ := firstEdge
  obtain ⟨q,a,e,m,iq,qk,located,observed⟩ := next_observes_issuer arrived noArrival edge
  exact noObserver q iq (qk.trans le) a e m located observed

#axiomsClean race_after_unobserved_delivery

#axiomsClean pending_blocks_load
#axiomsClean wrong_delivery_does_not_enable_load
#axiomsClean count_deliveries
#axiomsClean issuer_per_launch
#axiomsClean cumulative_k12_count
#axiomsClean pending_blocks_segment
#axiomsClean reachable_pending_inFlight
#axiomsClean physical_pending_refusal
#print_trust_assumptions physical_pending_refusal
end VeriTile.Bench.T06.TransferHandoff
