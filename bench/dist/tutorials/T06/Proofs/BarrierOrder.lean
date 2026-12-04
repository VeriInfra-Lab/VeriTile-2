import bench.dist.tutorials.T06.Correct

/-! Physical delivery and host-barrier ordering in every reachable prefix of
the four-rank T06 K12/GE4 phase. -/

namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private Here historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private fields appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private everyPayload Payload from bench.dist.tutorials.T06.Proofs.PhysicalValues

private theorem additive_here {o : Occurrence} (h : Here o) (k : Fin 4) :
    o.onlyAddsTo (.delivered (issuer k)) := by
  cases h with
  | segment => intro q he; cases he
  | source h => cases h <;> simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,waitFor,arrive,waitAll]
  | delivery a r n =>
    simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,(fields r).2.2.2]

private theorem producer {o : Occurrence} (here : Here o) {a e b} (ev : o.event? = some (a,e))
    (bump : e.bump? = some b) {k : Fin 4} (c : b.counter = .delivered (issuer k)) :
    ∃ actor start, o = .delivered actor (transfer k) start := by
  cases here with
  | segment => cases ev
  | source h =>
    cases ev
    cases h <;> simp [Event.bump?,waitFor,waitAll,arrive] at bump <;> cases bump <;> cases c
  | delivery owner r idx =>
    cases ev
    rw [Event.bump?,(fields r).2.2.2] at bump
    cases bump
    have same : r = k := Fin.ext (congrArg (fun x : Counter => match x with
      | .delivered a => a.rankOf | _ => 0) c)
    subst r; exact ⟨_,idx,rfl⟩

private theorem earlier_delivery {w : CellWrites} {init : DistState} {cs f} (k : Fin 4)
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (positive : 0 < Counter.value (launch Bool.true w).initialCount f.trace (.delivered (issuer k))) :
    ∃ a n, Occurrence.delivered a (transfer k) n ∈ f.history := by
  by_contra! missing
  have unchanged {xs : Trace} (no : ∀ x ∈ xs, ∀ b, x.2.bump? = some b → b.counter ≠ .delivered (issuer k)) :
      Counter.value (launch Bool.true w).initialCount xs (.delivered (issuer k)) = 0 := by
    unfold Counter.value
    change List.foldl _ 0 xs = 0
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      rw [List.foldl_cons]
      cases h : x.2.bump? with
      | none => exact ih (fun y hy => no y (List.mem_cons_of_mem _ hy))
      | some b =>
        simp only [if_neg (no x List.mem_cons_self b h)]
        exact ih (fun y hy => no y (List.mem_cons_of_mem _ hy))
  have zero := unchanged (xs := f.trace) (by
    intro x hx b bump same
    obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp hx
    obtain ⟨a,n,rfl⟩ := producer (historyHere run _ ho) (a := x.1) (e := x.2) ev bump same
    exact missing a n ho)
  omega

private def BeforeAcquires (h : History) : Prop :=
  ∀ (r k : Fin 4) (i : Nat), h[i]? = some (.issued (proxy r) ⟨proxy r,waitFor k,.noValue⟩) →
    ∃ j a n, j < i ∧ h[j]? = some (.delivered a (transfer k) n)

private theorem extend_before {h : History} {o : Occurrence} (old : BeforeAcquires h)
    (new : ∀ r k : Fin 4, o = .issued (proxy r) ⟨proxy r,waitFor k,.noValue⟩ →
      ∃ a n, Occurrence.delivered a (transfer k) n ∈ h) : BeforeAcquires (h ++ [o]) := by
  intro r k i wait
  by_cases prev : i < h.length
  · rw [List.getElem?_append_left prev] at wait
    obtain ⟨j,a,n,lt,atj⟩ := old r k i wait
    exact ⟨j,a,n,lt,(List.getElem?_append_left (lt.trans prev)).trans atj⟩
  · have eq : i = h.length := by have := (List.getElem?_eq_some_iff.mp wait).1; simp at this; omega
    subst i
    rw [List.getElem?_append_right (by omega),Nat.sub_self] at wait
    obtain ⟨a,n,mem⟩ := new r k (Option.some.inj wait)
    obtain ⟨j,hj,eq⟩ := List.mem_iff_getElem.mp mem
    exact ⟨j,a,n,hj,(List.getElem?_append_left hj).trans (List.getElem?_eq_some_iff.mpr ⟨hj,eq⟩)⟩

private theorem past {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) : BeforeAcquires f.history := by
  have next {s t : Config Nat} {pre ch}
      (before : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (h : BeforeAcquires s.history) (one : step (launch Bool.true w) s ch t) : BeforeAcquires t.history := by
    cases one with
    | segment => exact extend_before h (by intros; contradiction)
    | deliver => exact extend_before h (by intros; contradiction)
    | fire atPC owned grp =>
      obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event before atPC
      cases grp with
      | cons _ _ _ fire_ tail =>
        cases tail
        apply extend_before h
        intro r k eq
        cases eq
        cases fire_ with
        | wait _ _ _ _ _ old read enabled =>
          have he : Counter.value (launch Bool.true w).initialCount s.trace (.delivered (issuer k)) = old :=
            Option.some.inj read
          exact earlier_delivery k before (by rw [he]; exact enabled)
  have go {s t : Config Nat} {pre sched} (before : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (rest : Run (launch Bool.true w) s sched t) (h : BeforeAcquires s.history) : BeforeAcquires t.history := by
    induction rest generalizing pre with
    | nil => exact h
    | cons one _ ih => exact ih (appendRun before (.cons one (.nil _))) (next before h one)
  exact go (.nil _) run (by simp [BeforeAcquires,Launch.initial])

private theorem paired_delivery {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) {k : Fin 4}
    {a n j i} (lt : j < i) (atj : f.history[j]? = some (.delivered a (transfer k) n))
    (wait : f.history[i]? = some (.issued (proxy (peer k)) ⟨proxy (peer k),waitFor k,.noValue⟩)) :
    HB (launch Bool.true w) f.history (dstOf k) j i := by
  apply CountingEdge.hb
  refine ⟨a,.complete (transfer k),proxy (peer k),.delivered (issuer k),1,.shmem .release,
    .ge,1,.shmem .acquire,lt,?_,(fields k).2.2.2,?_,Or.inl rfl,id,?_,⟨rfl,rfl,Or.inr rfl⟩⟩
  · rw [atj]; rfl
  · rw [wait]; rfl
  · intro m x _ _ hx
    exact additive_here (historyHere run x (List.mem_of_getElem? hx)) k

/-- In every reachable prefix where the destination proxy has acquired the
issuer's delivery count, the matching transfer has already delivered, its
physical write happens before this acquire, and the slot holds the original
source cell even if other ranks have yet to return. -/
theorem acquired_delivery {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) (k : Fin 4) {i}
    (wait : f.history[i]? = some (.issued (proxy (peer k)) ⟨proxy (peer k),waitFor k,.noValue⟩)) :
    ∃ j a n, j < i ∧ f.history[j]? = some (.delivered a (transfer k) n) ∧
      HB (launch Bool.true w) f.history (dstOf k) j i ∧ f.mem.cell (dstOf k) = init.cell (srcOf k) := by
  obtain ⟨j,a,n,lt,atj⟩ := past run (peer k) k i wait
  obtain ⟨_,_,copied⟩ := everyPayload run
  refine ⟨j,a,n,lt,atj,?_,copied k a ?_⟩
  · exact paired_delivery run lt atj wait
  · exact List.mem_filterMap.mpr ⟨_,List.mem_of_getElem? atj,rfl⟩

#axiomsClean acquired_delivery
#print_trust_assumptions acquired_delivery

open private events from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition from bench.dist.tutorials.T06.Proofs.CompletedEvents

private theorem proxy_before_fire {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (r : Fin 4) {k} (parked : f.pc (proxy r) = some (.waiting ⟨proxy r,waitAll,.noValue⟩ [] k)) :
    ∀ q : Fin 4, Occurrence.issued (proxy r) ⟨proxy r, waitFor q,.noValue⟩ ∈ f.history := by
  let a := proxy r
  have start : (launch Bool.true w).start a = some 0 := by simp [a,proxy,launch,Agent.rankOf,r.isLt]
  have go {s t : Config Nat} {sched} (steps : Run (launch Bool.true w) s sched t)
      (h : Position (events Bool.true a) a (programEvents s.history a) (s.pc a)) :
      Position (events Bool.true a) a (programEvents t.history a) (t.pc a) := by
    induction steps with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  have pos := go run (by simp [Launch.initial,start,programEvents,Position])
  change f.pc a = _ at parked
  rw [parked] at pos
  obtain ⟨pc,e,atpc,hx,_,_,seen⟩ := pos
  have eq : e = waitAll := (congrArg Emission.event hx).symm
  subst e
  have code : events Bool.true a = ranks.map waitFor ++ [arrive,waitAll] := by fin_cases r <;> decide
  rw [code] at atpc seen
  have bound := (List.getElem?_eq_some_iff.mp atpc).1
  change pc < 6 at bound
  have last : pc = 5 := by interval_cases pc <;> first | rfl | contradiction
  subst pc
  intro q
  have member : waitFor q ∈ programEvents f.history a := by
    rw [seen]; fin_cases q <;> decide
  obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp member
  cases historyHere run o ho with
  | segment => cases ev
  | delivery => cases ev
  | source h =>
    simp only at ev
    split at ev
    next same => cases same; cases ev; exact ho
    next => cases ev

private def BeforeReturns (h : History) : Prop :=
  ∀ (r : Fin 4) (i : Nat), h[i]? = some (.issued (proxy r) ⟨proxy r,waitAll,.noValue⟩) →
    ∀ k : Fin 4, ∃ j, j < i ∧ h[j]? = some (.issued (proxy r) ⟨proxy r,waitFor k,.noValue⟩)

private theorem returns_extend {h : History} {o : Occurrence} (old : BeforeReturns h)
    (new : ∀ r : Fin 4, o = .issued (proxy r) ⟨proxy r,waitAll,.noValue⟩ →
      ∀ k : Fin 4, Occurrence.issued (proxy r) ⟨proxy r,waitFor k,.noValue⟩ ∈ h) :
    BeforeReturns (h ++ [o]) := by
  intro r i wait k
  by_cases prev : i < h.length
  · rw [List.getElem?_append_left prev] at wait
    obtain ⟨j,lt,atj⟩ := old r i wait k
    exact ⟨j,lt,(List.getElem?_append_left (lt.trans prev)).trans atj⟩
  · have eq : i = h.length := by have := (List.getElem?_eq_some_iff.mp wait).1; simp at this; omega
    subst i
    rw [List.getElem?_append_right (by omega),Nat.sub_self] at wait
    obtain ⟨j,hj,eq⟩ := List.mem_iff_getElem.mp (new r (Option.some.inj wait) k)
    exact ⟨j,hj,(List.getElem?_append_left hj).trans (List.getElem?_eq_some_iff.mpr ⟨hj,eq⟩)⟩

private theorem returns {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) : BeforeReturns f.history := by
  have next {s t : Config Nat} {pre ch}
      (before : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (h : BeforeReturns s.history) (one : step (launch Bool.true w) s ch t) : BeforeReturns t.history := by
    cases one with
    | segment => exact returns_extend h (by intros; contradiction)
    | deliver => exact returns_extend h (by intros; contradiction)
    | fire atPC _ grp =>
      obtain ⟨e,_,rfl,rfl⟩ := waiting_own_event before atPC
      cases grp with
      | cons _ _ _ _ rest =>
        cases rest
        apply returns_extend h
        intro r eq
        cases eq
        exact proxy_before_fire before r atPC
  have go {s t : Config Nat} {pre sched} (before : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (rest : Run (launch Bool.true w) s sched t) (h : BeforeReturns s.history) : BeforeReturns t.history := by
    induction rest generalizing pre with
    | nil => exact h
    | cons one _ ih => exact ih (appendRun before (.cons one (.nil _))) (next before h one)
  exact go (.nil _) run (by simp [BeforeReturns,Launch.initial])

/-- Every GE4 return in any reachable phase prefix is preceded by all four
physical deliveries. At the transfer's own destination, its release pairs
with that proxy's acquire and the copied word is already in memory. -/
theorem ge4_deliveries {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) (r : Fin 4) {i}
    (returned : f.history[i]? = some (.issued (proxy r) ⟨proxy r,waitAll,.noValue⟩)) (k : Fin 4) :
    ∃ j a n t, j < t ∧ t < i ∧ f.history[j]? = some (.delivered a (transfer k) n) ∧
      f.history[t]? = some (.issued (proxy r) ⟨proxy r,waitFor k,.noValue⟩) ∧
      f.mem.cell (dstOf k) = init.cell (srcOf k) ∧
      (r = peer k → HB (launch Bool.true w) f.history (dstOf k) j t) := by
  obtain ⟨t,lti,atT⟩ := returns run r i returned k
  obtain ⟨j,a,n,lt,atJ⟩ := past run r k t atT
  obtain ⟨_,_,copied⟩ := everyPayload run
  refine ⟨j,a,n,t,lt,lti,atJ,atT,copied k a (List.mem_filterMap.mpr ⟨_,List.mem_of_getElem? atJ,rfl⟩),?_⟩
  rintro rfl
  exact paired_delivery run lt atJ atT

#axiomsClean ge4_deliveries
#print_trust_assumptions ge4_deliveries

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private args set from bench.dist.tutorials.T06.TransferHandoff

/-- Run the four-rank K12 cursor to its first cut and resume it on the
no-value result of its block put. Both prepare calls must succeed. -/
noncomputable def cursorTrace (r : Fin 4) : Option (Event × Nat × Bool) := do
  let body := kernel_inter_node_p2p_for_same_local_rank "rs_per_node" "p2p"
  let s := set (set (set (set default "offset" 0) "local_world_size" 2) "M_per_rank" 1) "N" 1
  let cfg := {args 4 with agent := issuer r}
  let start ← body.start.prepare cfg s
  let (g,k) ← start.next
  let last ← (k.resume g [none]).prepare cfg start.evaluated.state
  return (g.head.event,g.tail.length,last.next.isNone)

set_option maxRecDepth 20000 in
theorem cursor_finishes (r : Fin 4) :
    cursorTrace r = some (.initiate (transfer r),0,Bool.true) := by fin_cases r <;> rfl'

#axiomsClean cursor_finishes

end VeriTile.Bench.T06.WorldBarrier
