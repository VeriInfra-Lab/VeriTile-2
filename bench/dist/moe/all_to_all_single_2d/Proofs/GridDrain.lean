import bench.dist.moe.all_to_all_single_2d.Proofs.GridDeliveryCover

/-! D1 (#1472). Drain the physical senders' outstanding NBI puts at any
reachable prefix. Empty packets can have equal descriptors. Disjointness
is about destination cells, not inequality of descriptors. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private singleton plan_aux from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private balance Balance.eq started project from bench.dist.moe.all_to_all_single_2d.Proofs.GridDeliveryCover

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- After a sender has issued its entire plan and the engine has drained,
its deliveries match that plan as a multiset, including equal empty packets. -/
theorem deliveries_of_issued
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (s pid : Fin p.W)
    (hs : agentEvents (sendAgent s pid) f.history = (planned p s sms pid).map Event.initiate)
    (hempty : f.pending = []) :
    List.Perm (deliveries (sendAgent s pid) f.history) (planned p s sms pid) := by
  have eq := Balance.eq (balance run (sendAgent s pid))
  rw [hs, project, hempty] at eq
  exact eq

/-- Pending and delivered packets form a submultiset of the physical sender's plan. -/
theorem sender_packets
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (s pid : Fin p.W) :
    let a := sendAgent s pid
    ∃ rest, List.Perm ((pendingFor a f.pending ++ deliveries a f.history) ++ rest)
      (planned p s sms pid) := by
  obtain ⟨suffix, he⟩ := sender_prefix run s pid
  have plan := congrArg (List.filterMap started) he
  rw [List.filterMap_append, project] at plan
  refine ⟨suffix.filterMap started, ?_⟩
  rw [← plan]
  exact (Balance.eq (balance run (sendAgent s pid))).append_right _

private theorem no_proxy_put {a : Agent} {es : List Event} {pc : PC} {m h t k tr}
    (eq : (proxyProgram a es).next pc m = .emitGroup h t k)
    (ev : h.event = .initiate tr) (no : ∀ d, Event.initiate d ∉ es) : False := by
  cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
  split at eq
  · rename_i atIdx
    cases eq
    apply no tr
    rw [← ev]
    exact List.mem_of_getElem? atIdx
  · contradiction

/-- Every in-flight descriptor belongs to a physical sender and a destination
of its strided loop. Neither a proxy nor the local copy can issue a put. -/
theorem pending_route
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (o : Outstanding) (ho : o ∈ f.pending) :
    ∃ s pid d : Fin p.W, o.owner = sendAgent s pid ∧ d ∈ targets p.W sms pid ∧
      o.transfer = transfer p s pid d := by
  obtain ⟨a, pc, m, h, t, k, eq, x, hx, own, ev⟩ := run.pending_within o ho
  obtain ⟨actor, rfl⟩ := singleton eq
  obtain rfl := List.mem_singleton.mp hx
  have owner : o.owner = a := own.symm.trans actor
  simp only [launch, withRoutes, program] at eq
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · obtain ⟨rest, perm⟩ := sender_packets run s i
    have hit : o.transfer ∈ pendingFor (sendAgent s i) f.pending :=
      List.mem_filterMap.mpr ⟨o, ho, if_pos owner⟩
    have inPlan := perm.mem_iff.mp (List.mem_append_left _ (List.mem_append_left _ hit))
    obtain ⟨d, hd, et⟩ := List.mem_map.mp inPlan
    exact ⟨s, i, d, owner, hd, et.symm⟩
  · simp only [roleOf_mid] at eq
    exfalso
    apply no_proxy_put eq ev
    apply (plan_aux (midCall r 0) (midTeam p.W 0) (issued p.W sms) midRound
      [(HostBarrier.midBook r).release] ?_).1
    intro e he
    obtain rfl := List.mem_singleton.mp he
    exact ⟨(fun _ h => by cases h), rfl⟩
  · simp only [roleOf_copy, launch_program_copy] at eq
    cases pc <;> cases eq
    cases ev
  · simp only [roleOf_trail] at eq
    exfalso
    apply no_proxy_put eq ev
    simpa only [List.append_nil] using
      (plan_aux (trailCall r 0) (trailTeam p.W 0) (issued p.W sms) trailRound [] (by simp)).1
  · simp only [hn, launch_program_dummy_of_role p w hn] at eq
    cases eq

/-- NBI packets read on delivery. No pending packet carries a snapshot. -/
theorem pending_values
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (o : Outstanding) (ho : o ∈ f.pending) : o.values = none := by
  let ok := fun (os : List Outstanding) =>
    ∀ x ∈ os, x.transfer.nbi = Bool.true → x.values = none
  have fire_ok {a m xs z vs} (fire : FireGroup (launch p sms w) a m xs z vs) :
      ok m.pending → ok z.pending := by
    induction fire with
    | nil => exact id
    | cons _ _ _ event _ ih =>
      intro prev
      apply ih
      cases event with
      | initiate a t _ =>
        intro x hx
        rcases List.mem_cons.mp hx with rfl | other
        · simp
        · exact prev _ other
      | _ => exact prev
  have go {u v ys} (r : Run (launch p sms w) u ys v) : ok u.pending → ok v.pending := by
    induction r with
    | nil => exact id
    | cons st _ ih =>
      intro prev
      apply ih
      cases st with
      | segment => exact prev
      | fire _ _ events => exact fire_ok events prev
      | deliver pend _ _ _ _ _ _ =>
        intro x hx
        exact prev _ (by
          rw [pend]
          exact List.mem_append.mpr ((List.mem_append.mp hx).imp_right (List.mem_cons_of_mem _)))
  obtain ⟨s, i, d, _, _, tr⟩ := pending_route run o ho
  exact go run (fun _ h => by cases h) o ho (by rw [tr]; rfl)

/-- A destination cell uniquely determines its source/destination route.
When the width is zero, all destination lists are empty. -/
theorem transfer_route_of_dst (cap : p.FitsCapacity)
    {s d s' d' : Fin p.W} {i i' : Nat} {q : Addr}
    (hx : q ∈ (transfer p s i d).dst) (hy : q ∈ (transfer p s' i' d').dst) :
    s = s' ∧ d = d' := by
  have width : 0 < p.H := by
    by_contra bad
    have zero := Nat.eq_zero_of_not_pos bad
    simp [transfer, sendTransfer, zero] at hx
  by_contra ne
  exact sendTransfer_dst_disjoint p cap width (fun eq => ne (Prod.mk.inj eq)) hx hy

/-- Within one physical sender, no pending or delivered packet shares a
destination cell with any other occurrence, including across the cut. -/
theorem sender_disjoint (cap : p.FitsCapacity)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (s pid : Fin p.W) :
    let a := sendAgent s pid
    (pendingFor a f.pending ++ deliveries a f.history).Pairwise
      (fun x y => ∀ q ∈ x.dst, q ∉ y.dst) := by
  obtain ⟨rest, perm⟩ := sender_packets run s pid
  have plan : (planned p s sms pid).Pairwise (fun x y => ∀ q ∈ x.dst, q ∉ y.dst) := by
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp _ (no_repeat p.W sms pid)
    intro d e ne q hx hy
    exact ne (transfer_route_of_dst cap hx hy).2
  exact (List.pairwise_append.mp
    (plan.perm perm.symm (fun h q hy hx => h q hx hy))).1

/-- All pending destination footprints are pairwise disjoint, including
across physical issuers with different strided loop lengths. -/
theorem pending_disjoint (cap : p.FitsCapacity)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    f.pending.Pairwise (fun x y => ∀ q ∈ x.transfer.dst, q ∉ y.transfer.dst) := by
  apply List.pairwise_of_forall_sublist
  intro x y sub q hx hy
  obtain ⟨s, i, d, own, hd, tr⟩ := pending_route run x (sub.subset (by simp))
  obtain ⟨s', j, e, own', he, tr'⟩ := pending_route run y (sub.subset (by simp))
  rw [tr] at hx
  rw [tr'] at hy
  obtain ⟨rfl, rfl⟩ := transfer_route_of_dst cap hx hy
  have same : i = j := by
    simp only [targets, List.mem_filter, beq_iff_eq] at hd he
    exact Fin.ext (hd.2.symm.trans he.2)
  subst j
  have two : List.Sublist (pendingFor (sendAgent s i) [x,y])
      (pendingFor (sendAgent s i) f.pending) := sub.filterMap _
  simp only [pendingFor, List.filterMap_cons, own, own', if_pos, List.filterMap_nil] at two
  have pairs := (List.pairwise_append.mp (sender_disjoint cap run s i)).1
  rw [← tr] at hx
  rw [← tr'] at hy
  exact pairs.forall_sublist two q hx hy

/-- Completion touches only the two payloads. Its counter has no word address. -/
theorem transfer_access {s d : Fin p.W} {i : Nat} {k q m}
    (hit : (k,q,m) ∈ (Event.complete (transfer p s i d)).accesses) :
    AccessibleAt isSymm (sendAgent s i) q ∧
      (q ∈ (transfer p s i d).dst ∨ q ∈ (transfer p s i d).src) := by
  simp only [Event.accesses, transfer, sendTransfer, List.mem_append, List.mem_map,
    Option.map_some, Option.getD_some, Bump.accesses, List.not_mem_nil, or_false,
    ↓reduceIte] at hit
  rcases hit with ⟨q', ⟨j, hj, rfl⟩, eq⟩ | ⟨q', ⟨j, hj, rfl⟩, eq⟩
  · cases eq
    exact ⟨by simp [AccessibleAt, Accessible, isSymm, Params.recvCell, recvAddr, sendAgent],
      .inl (List.mem_map_of_mem (f := p.recvCell s d) hj)⟩
  · cases eq
    exact ⟨by simp [AccessibleAt, Accessible, isSymm, Params.sendCell, sendAddr, sendAgent],
      .inr (List.mem_map_of_mem (f := p.sendCell s d) hj)⟩

/-- Deliver exactly the pending list, in list order and with its original
initiation tickets. Program counters do not change. -/
theorem drain_pending_exact (cap : p.FitsCapacity)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    ∃ g, Run (launch p sms w) f (f.pending.map fun o => .delivery o.start) g ∧
      g.pending = [] ∧ g.pc = f.pc ∧
      g.history = f.history ++ f.pending.map (fun o => .delivered o.owner o.transfer o.start) := by
  let routed := fun (os : List Outstanding) => ∀ o ∈ os,
    ∃ s pid d : Fin p.W, o.owner = sendAgent s pid ∧ d ∈ targets p.W sms pid ∧
      o.transfer = transfer p s pid d
  have drain (os : List Outstanding) (valid : routed os)
      (apart : os.Pairwise fun x y => ∀ q ∈ x.transfer.dst, q ∉ y.transfer.dst)
      (u : Config PC) (eq : u.pending = os) :
      ∃ g, Run (launch p sms w) u (os.map fun o => .delivery o.start) g ∧
        g.pending = [] ∧ g.pc = u.pc ∧
        g.history = u.history ++ os.map (fun o => .delivered o.owner o.transfer o.start) := by
    induction os generalizing u with
    | nil => exact ⟨u, .nil _, eq, rfl, by simp⟩
    | cons o tail ih =>
      obtain ⟨s, i, d, own, _, tr⟩ := valid o List.mem_cons_self
      obtain ⟨sep, rest⟩ := List.pairwise_cons.mp apart
      have next : ∃ v, step (launch p sms w) u (.delivery o.start) v ∧
          v.pending = tail ∧ v.pc = u.pc ∧
          v.history = u.history ++ [.delivered o.owner o.transfer o.start] := by
        let b : Bump := ⟨.delivered (sendAgent s i), .add, 1, .shmem .release⟩
        let old := Counter.value (launch p sms w).initialCount u.trace b.counter
        refine ⟨_, step.deliver (pre := []) (post := tail) (o := o) (b := b) (old := old)
          eq (by rw [tr]; rfl) (fun _ => rfl) ?_ (fun _ h => by cases h) ?_ ?_, rfl, rfl, rfl⟩
        · rintro prior _ ⟨_, blocking, _⟩
          rw [tr] at blocking
          cases blocking
        · rw [own, tr]
          exact fun _ _ _ he => (transfer_access he).1
        · intro k q m he other ho dst
          rw [tr] at he
          rcases (transfer_access he).2 with write | read
          · exact sep other ho q (by rw [tr]; exact write) dst
          · obtain ⟨s', i', d', _, _, tr'⟩ := valid other (List.mem_cons_of_mem _ ho)
            rw [tr'] at dst
            exact sendTransfer_src_ne_dst p (s₁ := s) (d₁ := d) (s₂ := s') (d₂ := d') read dst
      obtain ⟨v, st, pending, pc, history⟩ := next
      obtain ⟨g, suffix, empty, fixedPC, hist⟩ :=
        ih (fun x hx => valid x (List.mem_cons_of_mem _ hx)) rest v pending
      exact ⟨g, .cons st suffix, empty, fixedPC.trans pc, by rw [hist, history]; simp⟩
  exact drain f.pending (pending_route run) (pending_disjoint cap run) f rfl

/-- A delivery-only extension exists from every reachable prefix. No
fairness, positive width or positive sender count is required. -/
theorem drain_pending (cap : p.FitsCapacity)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ g.pending = [] ∧ g.pc = f.pc ∧
      (∀ a, agentEvents a g.history = agentEvents a f.history) ∧
      (∀ c ∈ ys, ∃ tk, c = .delivery tk) ∧ ys.length = f.pending.length := by
  obtain ⟨g, ext, empty, pc, hist⟩ := drain_pending_exact cap run
  refine ⟨_, g, ext, empty, pc, ?_, ?_, List.length_map _⟩
  · intro a
    rw [hist]
    simp [agentEvents, List.filterMap_map]
  · intro c hc
    obtain ⟨o, _, rfl⟩ := List.mem_map.mp hc
    exact ⟨o.start, rfl⟩

#axiomsClean deliveries_of_issued
/--
info: Trust assumptions used by deliveries_of_issued:
  none
-/
#guard_msgs in
#print_trust_assumptions deliveries_of_issued

#axiomsClean sender_packets
/--
info: Trust assumptions used by sender_packets:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_packets

#axiomsClean no_proxy_put
/--
info: Trust assumptions used by no_proxy_put:
  none
-/
#guard_msgs in
#print_trust_assumptions no_proxy_put

#axiomsClean pending_route
/--
info: Trust assumptions used by pending_route:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_route

#axiomsClean pending_values
/--
info: Trust assumptions used by pending_values:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_values

#axiomsClean transfer_route_of_dst
/--
info: Trust assumptions used by transfer_route_of_dst:
  none
-/
#guard_msgs in
#print_trust_assumptions transfer_route_of_dst

#axiomsClean sender_disjoint
/--
info: Trust assumptions used by sender_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_disjoint

#axiomsClean pending_disjoint
/--
info: Trust assumptions used by pending_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_disjoint

#axiomsClean transfer_access
/--
info: Trust assumptions used by transfer_access:
  none
-/
#guard_msgs in
#print_trust_assumptions transfer_access

#axiomsClean drain_pending_exact
/--
info: Trust assumptions used by drain_pending_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions drain_pending_exact

#axiomsClean drain_pending
/--
info: Trust assumptions used by drain_pending:
  none
-/
#guard_msgs in
#print_trust_assumptions drain_pending

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
