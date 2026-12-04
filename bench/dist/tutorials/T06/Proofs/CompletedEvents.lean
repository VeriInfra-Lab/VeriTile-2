import bench.dist.tutorials.T06.Proofs.BarrierSweep

namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private events from bench.dist.tutorials.T06.Proofs.WorldRun

/-- Scheduled program emissions of one physical CTA. A delivery is an engine
step, even though its owner participates in scope checks. -/
def programEvents (h : History) (a : Agent) : List Event := h.filterMap fun o =>
  match o with
  | .issued b x => if b = a then some x.event else none
  | _ => none

private def Position (code : List Event) (a : Agent) (seen : List Event) :
    Option (Cursor Nat) → Prop
  | none => seen = code
  | some (.ready n) => n ≤ code.length ∧ seen = code.take n
  | some (.waiting x xs k) => ∃ n e, code[n]? = some e ∧ x = ⟨a,e,.noValue⟩ ∧
      xs = [] ∧ k = (fun _ => n+1) ∧ seen = code.take n

private theorem fireHistory {P} {l : Launch P} {s f : Machine} {a es vs}
    (fire : FireGroup l a s es f vs) : f.history = s.history ++ es.map (.issued a) := by
  induction fire with
  | nil => simp
  | cons _ _ _ _ _ ih => simpa using ih

private theorem keepPosition {w : CellWrites} {s f : Config Nat} {a : Agent} {ch}
    (prev : Position (events Bool.true a) a (programEvents s.history a) (s.pc a))
    (one : step (launch Bool.true w) s ch f) :
    Position (events Bool.true a) a (programEvents f.history a) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC code owner access success =>
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨bound,seen⟩ := prev
      change Position _ _ (programEvents (s.history ++ [.segment a _ _]) a) (Function.update s.pc a _ a)
      rw [Function.update_self]
      simp only [programEvents,List.filterMap_append,List.filterMap_cons,List.filterMap_nil,List.append_nil]
      change Position _ _ (programEvents s.history a)
        ((match (events Bool.true a)[pc]? with
          | some e => Next.emitGroup ⟨a,e,.noValue⟩ [] (fun _ => pc+1)
          | none => Next.finish).cursor)
      cases atCode : (events Bool.true a)[pc]? with
      | some e => exact ⟨pc,e,atCode,rfl,rfl,rfl,seen⟩
      | none =>
        have lim := List.getElem?_eq_none_iff.mp atCode
        have := List.take_of_length_le lim
        exact seen.trans this
    · simpa [Function.update_of_ne eq,programEvents] using prev
  | @fire actor x es k final vs atPC own grp =>
    have history := fireHistory grp
    change Position _ _ (programEvents final.history a) (Function.update s.pc actor _ a)
    rw [history]
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨n,e,atCode,rfl,rfl,rfl,seen⟩ := prev
      rw [Function.update_self]
      refine ⟨(List.getElem?_eq_some_iff.mp atCode).1,?_⟩
      change programEvents (s.history ++ [.issued a ⟨a,e,.noValue⟩]) a = _
      rw [show programEvents (s.history ++ [.issued a ⟨a,e,.noValue⟩]) a =
        programEvents s.history a ++ [e] by simp [programEvents],seen]
      rw [List.take_succ_eq_append_getElem (List.getElem?_eq_some_iff.mp atCode).1,
        (List.getElem?_eq_some_iff.mp atCode).2]
    · rw [Function.update_of_ne eq]
      have seen : programEvents (s.history ++ (x::es).map (.issued actor)) a = programEvents s.history a := by
        simp [programEvents,Ne.symm eq,List.filterMap_map]
      rw [seen]; exact prev
  | deliver => simpa [programEvents] using prev

/-- In every complete schedule of this world phase, a proxy has actually
fired its whole source plan, including all four waits and GE4. -/
theorem completed_events (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (done_ : Complete f) (a : Agent) (start : (launch Bool.true w).start a = some 0) :
    programEvents f.history a = events Bool.true a := by
  have go {u v : Config Nat} {xs} (r : Run (launch Bool.true w) u xs v)
      (h : Position (events Bool.true a) a (programEvents u.history a) (u.pc a)) :
      Position (events Bool.true a) a (programEvents v.history a) (v.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  have h := go run (by simp [Launch.initial,start,programEvents,Position])
  simpa [done_.1 a,Position] using h
#axiomsClean completed_events

/-- Quantifies over every successful return, independent of delivery order.
The device source issues exactly its quoted unsignalled operation. Each
host proxy fires the four issuer-specific acquires before its rank's GE4. -/
theorem all_completed_plans (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (done_ : Complete f) (r : Fin 4) :
    programEvents f.history (issuer r) = [.initiate (transfer r)] ∧
    programEvents f.history (proxy r) = ranks.map waitFor ++ [arrive,waitAll] := by
  have start (a : Agent) (id_ : a = issuer r ∨ a = proxy r) : (launch Bool.true w).start a = some 0 := by
    rcases id_ with rfl | rfl <;> simp [launch,issuer,proxy,Agent.rankOf,r.isLt]
  constructor
  · rw [completed_events w init run done_ _ (start _ (Or.inl rfl))]
    simp [events,issuer,Agent.rankOf]
  · rw [completed_events w init run done_ _ (start _ (Or.inr rfl))]
    fin_cases r <;> decide

#axiomsClean all_completed_plans
#print_trust_assumptions all_completed_plans
/-- Events the two active role kinds can place in a waiting cursor in this
four-rank invocation. Each cursor contains exactly one emission. -/
inductive SourceEvent (a : Agent) : Event → Prop
  | initiate (r : Fin 4) (who : a = issuer r) : SourceEvent a (.initiate (transfer r))
  | acquire (r k : Fin 4) (who : a = proxy r) : SourceEvent a (waitFor k)
  | arrive (r : Fin 4) (who : a = proxy r) : SourceEvent a WorldBarrier.arrive
  | leave (r : Fin 4) (who : a = proxy r) : SourceEvent a waitAll

private theorem inactive_step {w : CellWrites} {s f : Config Nat} {a : Agent} {ch}
    (off : s.pc a = none) (one : step (launch Bool.true w) s ch f) : f.pc a = none := by
  cases one with
  | @segment actor pc seg mem atPC code owner access success =>
    by_cases eq : a = actor
    · cases eq; rw [off] at atPC; contradiction
    · exact (Function.update_of_ne eq ..).trans off
  | @fire actor x es k final vs atPC own grp =>
    by_cases eq : a = actor
    · cases eq; rw [off] at atPC; contradiction
    · exact (Function.update_of_ne eq ..).trans off
  | deliver => exact off

/-- Classifies the physical emission of any waiting program, including
unfinished prefixes. Delivery choices do not add a new program cursor. -/
theorem waiting_own_event {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    {a : Agent} {x xs k} (waiting : f.pc a = some (.waiting x xs k)) :
    ∃ e, SourceEvent a e ∧ x = ⟨a,e,.noValue⟩ ∧ xs = [] := by
  have active : a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf) := by
    by_contra h
    have off : ((launch Bool.true w).initial init).pc a = none := by simp [Launch.initial,launch,h]
    have go {s z : Config Nat} {actions} (r : Run (launch Bool.true w) s actions z)
        (unused : s.pc a = none) : z.pc a = none := by
      induction r with
      | nil => exact unused
      | cons one _ ih => exact ih (inactive_step unused one)
    rw [go run off] at waiting; contradiction
  have pos : Position (events Bool.true a) a (programEvents f.history a) (f.pc a) := by
    have go {s z : Config Nat} {actions} (r : Run (launch Bool.true w) s actions z)
        (prev : Position (events Bool.true a) a (programEvents s.history a) (s.pc a)) :
        Position (events Bool.true a) a (programEvents z.history a) (z.pc a) := by
      induction r with
      | nil => exact prev
      | cons one _ ih => exact ih (keepPosition prev one)
    exact go run (by simp [Launch.initial,launch,active,Position,programEvents])
  rw [waiting] at pos
  obtain ⟨n,e,atE,hx,hxs,_,_⟩ := pos
  refine ⟨e,?_,hx,hxs⟩
  let r : Fin 4 := ⟨_,active.1⟩
  have mem := List.mem_of_getElem? atE
  rcases active.2 with who | who
  · have code : events Bool.true a = [.initiate (transfer r)] := by unfold events; rw [if_pos who]
    rw [code,List.mem_singleton] at mem; subst e
    exact .initiate r who
  · have notIss : a ≠ issuer a.rankOf := by rw [who]; simp [proxy,issuer,Agent.rankOf]
    have code : events Bool.true a = ranks.map waitFor ++ [WorldBarrier.arrive,waitAll] := by
      unfold events; rw [if_neg notIss]; exact (plans r).1
    rw [code] at mem
    simp only [ranks,List.map_cons,List.map_nil,List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with rfl|rfl|rfl|rfl|rfl|rfl
    exacts [.acquire r 0 who,.acquire r 1 who,.acquire r 2 who,.acquire r 3 who,.arrive r who,.leave r who]
#axiomsClean waiting_own_event
end VeriTile.Bench.T06.WorldBarrier
