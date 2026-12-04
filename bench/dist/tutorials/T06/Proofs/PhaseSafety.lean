import bench.dist.tutorials.T06.Proofs.PhysicalValues
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private fields appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private fireHistory Position keepPosition from bench.dist.tutorials.T06.Proofs.CompletedEvents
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

/-! ### #818 B: the roster discipline

Every entry of a reachable trace comes from an issuer or a proxy of rank below
4. An issuer's entries write and wait on no phase or rendezvous counter. A
proxy's entries are a prefix of its source plan, whose one arrival at the
rendezvous precedes its GE4 wait. -/

private def Active (a : Agent) (_ : Nat) : Prop :=
  a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf)

private theorem activeClosed (w : CellWrites) : (launch Bool.true w).Closed Active := by
  refine ⟨fun a pc h => ?_, fun _ _ _ _ _ _ act _ _ => act⟩
  by_cases c : a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf)
  · exact c
  · simp [launch, c] at h

private theorem activeEmits {w : CellWrites} {x : Emission}
    (ex : (launch Bool.true w).EmitsWithin Active x) :
    ∃ e ∈ events Bool.true x.actor, Active x.actor 0 ∧ x.event = e := by
  obtain ⟨a, pc, σ, h, t, k, act, nx, hx⟩ := ex
  cases he : (events Bool.true a)[pc]? with
  | none => simp [launch, he] at nx
  | some e =>
    simp [launch, he] at nx
    obtain ⟨rfl, rfl, -⟩ := nx
    rw [List.mem_singleton] at hx; subst hx
    exact ⟨e, List.mem_of_getElem? he, act, rfl⟩

private theorem activeEvents {a : Agent} (act : Active a 0) :
    (a = issuer a.rankOf ∧ events Bool.true a = [.initiate (transfer a.rankOf)]) ∨
      ∃ r : Fin 4, a = proxy r ∧ events Bool.true a = ranks.map waitFor ++ [WorldBarrier.arrive, waitAll] := by
  rcases act.2 with who | who
  · exact .inl ⟨who, by unfold events; rw [if_pos who]⟩
  · have notIss : a ≠ issuer a.rankOf := by rw [who]; simp [proxy, issuer, Agent.rankOf]
    exact .inr ⟨⟨_, act.1⟩, who, by unfold events; rw [if_neg notIss]; exact (plans ⟨_, act.1⟩).1⟩

private theorem proxyEmits {w : CellWrites} {x : Emission}
    (ex : (launch Bool.true w).EmitsWithin Active x) {r : Fin 4} (who : x.actor = proxy r) :
    x.event ∈ ranks.map waitFor ++ [WorldBarrier.arrive, waitAll] := by
  obtain ⟨e, mem, act, ev⟩ := activeEmits ex
  rcases activeEvents act with ⟨iss, -⟩ | ⟨_, _, code⟩
  · rw [who] at iss; simp [proxy, issuer, Agent.rankOf] at iss
  · rw [ev]; rwa [code] at mem

/-- An entry of a reachable trace whose actor is no proxy is an initiation or
a delivery completion, which touches no phase or rendezvous counter. -/
private theorem issuerQuiet {w : CellWrites} {ini : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial ini) cs f)
    {y : Agent × Event} (hy : y ∈ f.trace) (np : ∀ r : Fin 4, y.1 ≠ proxy r) :
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier := by
  have code {x : Emission} (ex : (launch Bool.true w).EmitsWithin Active x)
      (np : ∀ r : Fin 4, x.actor ≠ proxy r) : x.event = .initiate (transfer x.actor.rankOf) := by
    obtain ⟨e, mem, act, ev⟩ := activeEmits ex
    rcases activeEvents act with ⟨-, code⟩ | ⟨r, who, -⟩
    · rw [code, List.mem_singleton] at mem; rw [ev, mem]
    · exact (np r who).elim
  rcases Run.sources_within (activeClosed w) run y hy with ⟨x, ex, rfl⟩ | ⟨x, t, ex, init, rfl⟩
  · rw [code ex np]
    exact ⟨fun b hb => by simp [Event.bump?] at hb, fun _ _ _ _ h => by cases h⟩
  · rw [code ex np, Event.initiate.injEq] at init
    subst init
    refine ⟨fun b hb => ?_, fun _ _ _ _ h => by cases h⟩
    simp only [Event.bump?, (fields _).2.2.2, Option.some.injEq] at hb
    subst hb; simp [Counter.IsBarrier]

/-- With owned program occurrences and no delivery owned by `p`, the entries of
`p` in the trace are its program events. -/
private theorem traceLink (p : Agent) : ∀ h : History,
    (∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a) →
    (∀ a t st, Occurrence.delivered a t st ∈ h → a ≠ p) →
    (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = p)) =
      (programEvents h p).map (p, ·)
  | [], _, _ => rfl
  | o :: h, own, del => by
    have ih := traceLink p h (fun o' ho => own o' (.tail _ ho)) (fun a t st ho => del a t st (.tail _ ho))
    cases o with
    | segment => simpa [programEvents, Occurrence.event?] using ih
    | issued b x =>
      have hx : x.actor = b := own _ (.head _) b rfl
      subst hx
      by_cases hb : x.actor = p
      · subst hb; simpa [programEvents, Occurrence.event?] using ih
      · simpa [programEvents, Occurrence.event?, hb] using ih
    | delivered a t st =>
      simpa [programEvents, Occurrence.event?, del a t st (.head _)] using ih

private theorem proxyPrefix {w : CellWrites} {ini : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial ini) cs f) (r : Fin 4) :
    f.trace.filter (fun y => decide (y.1 = proxy r)) <+:
      (ranks.map waitFor ++ [WorldBarrier.arrive, waitAll]).map (proxy r, ·) := by
  have act : Active (proxy r) 0 := ⟨by simp [proxy, Agent.rankOf], .inr (by simp [proxy, Agent.rankOf])⟩
  have code : events Bool.true (proxy r) = ranks.map waitFor ++ [WorldBarrier.arrive, waitAll] := by
    rcases activeEvents act with ⟨iss, -⟩ | ⟨_, _, code⟩
    · simp [proxy, issuer, Agent.rankOf] at iss
    · exact code
  have pos : Position (events Bool.true (proxy r)) (proxy r) (programEvents f.history (proxy r))
      (f.pc (proxy r)) := by
    have go {s z : Config Nat} {actions} (rest : Run (launch Bool.true w) s actions z)
        (prev : Position (events Bool.true (proxy r)) (proxy r) (programEvents s.history (proxy r))
          (s.pc (proxy r))) :
        Position (events Bool.true (proxy r)) (proxy r) (programEvents z.history (proxy r))
          (z.pc (proxy r)) := by
      induction rest with
      | nil => exact prev
      | cons one _ ih => exact ih (keepPosition prev one)
    have start : (launch Bool.true w).start (proxy r) = some 0 := by simp [launch, act.1, act.2]
    exact go run (by simp [Launch.initial, start, programEvents, Position])
  have taken : ∃ n, programEvents f.history (proxy r) = (events Bool.true (proxy r)).take n := by
    rcases hpc : f.pc (proxy r) with _ | ⟨n⟩ | ⟨x, xs, k⟩ <;> rw [hpc] at pos
    · exact ⟨_, pos.trans List.take_length.symm⟩
    · exact ⟨n, pos.2⟩
    · obtain ⟨n, -, -, -, -, -, seen⟩ := pos; exact ⟨n, seen⟩
  obtain ⟨n, hn⟩ := taken
  have del : ∀ a t st, Occurrence.delivered a t st ∈ f.history → a ≠ proxy r := by
    intro a t st ho eq
    subst eq
    have mem : (proxy r, Event.complete t) ∈ f.trace := List.mem_filterMap.2 ⟨_, ho, rfl⟩
    rcases Run.sources_within (activeClosed w) run _ mem with ⟨x, ex, e⟩ | ⟨x, t', ex, init, e⟩ <;>
      simp only [Prod.mk.injEq] at e <;> have pe := proxyEmits ex e.1.symm
    · rw [← e.2] at pe; simp [ranks, waitFor, waitAll, WorldBarrier.arrive] at pe
    · rw [init] at pe; simp [ranks, waitFor, waitAll, WorldBarrier.arrive] at pe
  change (f.history.filterMap Occurrence.event?).filter _ <+: _
  rw [traceLink (proxy r) f.history (owners run) del, hn, code, List.map_take]
  exact List.take_prefix _ _

/-- R-a, R-b and R-c on a proxy's whole plan: four delivery waits, one arrival
and the GE4 wait after it. -/
private theorem proxyScript (w : CellWrites) (r : Fin 4) :
    RosterDiscipline (launch Bool.true w)
      ((ranks.map waitFor ++ [WorldBarrier.arrive, waitAll]).map (proxy r, ·)) := by
  have member : proxy r ∈ ranks.map proxy := by fin_cases r <;> decide
  have hr : (launch Bool.true w).roster (.rendezvous 1) = some (ranks.map proxy) := by simp [launch]
  have nodup : (ranks.map proxy).Nodup := by decide
  refine RosterDiscipline.of_entries fun i hi c barrier => ?_
  simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    List.length_cons, List.length_nil] at hi
  rcases i with _ | _ | _ | _ | _ | _ | i
  all_goals first
    | omega
    | simp only [ranks, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
        List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons, List.take_zero]
  all_goals refine ⟨fun b hb hc => ?_, fun cmp n m ms hw hrost => ?_⟩
  all_goals first
    | (simp [waitFor, waitAll, Event.bump?] at hb; done)
    | (simp only [WorldBarrier.arrive, Event.bump?, Option.some.injEq] at hb
       subst hb; subst hc
       exact ⟨_, _, hr, nodup, rfl, member, rfl, .inl (by simp [Trace.arrivals, waitFor, Event.bump?])⟩)
    | (simp [WorldBarrier.arrive] at hw; done)
    | (simp only [waitFor, Event.wait.injEq] at hw
       obtain ⟨rfl, -⟩ := hw
       simp [Counter.IsBarrier] at barrier; done)
    | (simp only [waitAll, Event.wait.injEq] at hw
       obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
       rw [hr, Option.some.injEq] at hrost
       subst hrost
       refine ⟨member, rfl, ?_, ?_⟩ <;>
         simp [Trace.arrivals, waitFor, WorldBarrier.arrive, Event.bump?, ranks])

private theorem phase_rosters (w : CellWrites) : ∀ ini cs f,
    Run (launch Bool.true w) ((launch Bool.true w).initial ini) cs f →
      RosterDiscipline (launch Bool.true w) f.trace := by
  intro ini cs f run
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases px : ∃ r : Fin 4, x = proxy r
  · obtain ⟨r, rfl⟩ := px
    exact (proxyScript w r).of_prefix (proxyPrefix run r)
  · refine RosterDiscipline.of_quiet fun y hy => ?_
    obtain ⟨hy, hx⟩ := List.mem_filter.1 hy
    have hx : y.1 = x := of_decide_eq_true hx
    exact issuerQuiet run hy fun r e => px ⟨r, hx.symm.trans e⟩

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
  rosters := phase_rosters w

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
  intro ⟨a,cursor,atPC,disabled,unblocked⟩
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
