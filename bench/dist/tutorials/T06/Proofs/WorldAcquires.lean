import bench.dist.tutorials.T06.Proofs.BarrierOrder

namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private Here historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private events from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private fields appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

private abbrev arrivals (h : History) (r : Fin 4) := (programEvents h (proxy r)).count arrive

set_option maxHeartbeats 900000 in
private theorem recordedCount (w : CellWrites) (h : History) (here : ∀ o ∈ h, Here o) :
    Counter.value (launch Bool.true w).initialCount (h.filterMap Occurrence.event?) (.rendezvous 1) =
      arrivals h 0 + arrivals h 1 + arrivals h 2 + arrivals h 3 := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton h o ih =>
    have prev := ih (fun y hy => here y (List.mem_append_left _ hy))
    have last := here o (List.mem_append_right _ (List.mem_singleton_self _))
    cases last with
    | segment a => simpa [arrivals,programEvents,Occurrence.event?] using prev
    | delivery a r n =>
      simpa [arrivals,programEvents,Occurrence.event?,Counter.value,List.foldl_append,Event.bump?,(fields r).2.2.2] using prev
    | source src =>
      cases src with
      | initiate r he =>
        subst he
        fin_cases r <;> simpa [arrivals,programEvents,Occurrence.event?,Counter.value,List.foldl_append,Event.bump?,issuer,proxy,arrive] using prev
      | acquire r k he =>
        subst he
        fin_cases r <;> simpa [arrivals,programEvents,Occurrence.event?,Counter.value,List.foldl_append,Event.bump?,waitFor,proxy,arrive] using prev
      | leave r he =>
        subst he
        fin_cases r <;> simpa [arrivals,programEvents,Occurrence.event?,Counter.value,List.foldl_append,Event.bump?,waitAll,proxy,arrive] using prev
      | arrive r he =>
        subst he
        let o := Occurrence.issued (proxy r) ⟨proxy r,arrive,.noValue⟩
        have addCount : Counter.value (launch Bool.true w).initialCount
            ((h ++ [o]).filterMap Occurrence.event?) (.rendezvous 1) =
            Counter.value (launch Bool.true w).initialCount (h.filterMap Occurrence.event?) (.rendezvous 1) + 1 := by
          simp only [o,List.filterMap_append,List.filterMap_cons,List.filterMap_nil,Occurrence.event?,Counter.value,List.foldl_append]
          rfl
        have inc (q : Fin 4) : arrivals (h ++ [o]) q =
            arrivals h q + (if r = q then 1 else 0) := by
          by_cases eq : r = q
          · subst q; simp [o,arrivals,programEvents]
          · have diff : proxy r ≠ proxy q := fun he => eq (Fin.ext (congrArg Agent.rankOf he))
            simp [o,arrivals,programEvents,diff,eq]
        change Counter.value _ ((h ++ [o]).filterMap _) _ = _
        rw [addCount,prev,inc,inc,inc,inc]
        fin_cases r <;> simp <;> omega

private theorem proxyPrefix {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) (r : Fin 4) :
    ∃ n : Fin 7, programEvents f.history (proxy r) = (ranks.map waitFor ++ [arrive,waitAll]).take n := by
  let a := proxy r
  have st : (launch Bool.true w).start a = some 0 := by simp [a,launch,proxy,Agent.rankOf,r.isLt]
  have go {s t : Config Nat} {choices} (steps : Run (launch Bool.true w) s choices t)
      (pos : Position (events Bool.true a) a (programEvents s.history a) (s.pc a)) :
      Position (events Bool.true a) a (programEvents t.history a) (t.pc a) := by
    induction steps with
    | nil => exact pos
    | cons one _ ih => exact ih (keepPosition pos one)
  have pos := go run (by simp [Launch.initial,st,Position,programEvents])
  have code : events Bool.true a = ranks.map waitFor ++ [arrive,waitAll] := by fin_cases r <;> decide
  rw [code] at pos
  cases pc : f.pc a with
  | none =>
    rw [pc] at pos
    exact ⟨6,pos⟩
  | some cur =>
    rw [pc] at pos
    cases cur with
    | ready n =>
      obtain ⟨bound,eq⟩ := pos
      exact ⟨⟨n,Nat.lt_succ_of_le bound⟩,eq⟩
    | waiting e xs k =>
      obtain ⟨n,_,found,_,_,_,eq⟩ := pos
      have bound := (List.getElem?_eq_some_iff.mp found).1
      exact ⟨⟨n,Nat.lt_succ_of_lt bound⟩,eq⟩

private theorem acquiredAll {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (threshold : 4 ≤ Counter.value (launch Bool.true w).initialCount f.trace (.rendezvous 1))
    (r k : Fin 4) : Occurrence.issued (proxy r) ⟨proxy r,waitFor k,.noValue⟩ ∈ f.history := by
  have cnt := recordedCount w f.history (historyHere run)
  have bound (q : Fin 4) : arrivals f.history q ≤ 1 := by
    obtain ⟨n,eq⟩ := proxyPrefix run q
    unfold arrivals; rw [eq]
    fin_cases n <;> decide
  have b0 := bound 0; have b1 := bound 1; have b2 := bound 2; have b3 := bound 3
  change 4 ≤ Counter.value _ (f.history.filterMap Occurrence.event?) _ at threshold
  rw [cnt] at threshold
  have h0 : 1 ≤ arrivals f.history 0 := by omega
  have h1 : 1 ≤ arrivals f.history 1 := by omega
  have h2 : 1 ≤ arrivals f.history 2 := by omega
  have h3 : 1 ≤ arrivals f.history 3 := by omega
  have positive : 1 ≤ arrivals f.history r := by fin_cases r <;> assumption
  obtain ⟨n,eq⟩ := proxyPrefix run r
  have mem : waitFor k ∈ programEvents f.history (proxy r) := by
    unfold arrivals at positive; rw [eq] at positive ⊢
    fin_cases n <;> first | contradiction | (fin_cases k <;> decide)
  obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp mem
  cases historyHere run o ho with
  | segment => cases ev
  | delivery => cases ev
  | source src =>
    simp only at ev
    split at ev
    next same => cases same; cases ev; exact ho
    next => cases ev

/-- Any host GE4 in this launch requires four distinct participants.
Before it fires, every destination proxy has acquired every sender's
delivery counter. All sixteen observations are in the same history. -/
theorem acquires_before_any_ge4 {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (r : Fin 4) {i : Nat} (returned : f.history[i]? = some (.issued (proxy r) ⟨proxy r,waitAll,.noValue⟩))
    (dst sender : Fin 4) : ∃ j, j < i ∧ f.history[j]? =
      some (.issued (proxy dst) ⟨proxy dst,waitFor sender,.noValue⟩) := by
  let Good (h : History) := ∀ i : Nat, h[i]? = some (.issued (proxy r) ⟨proxy r,waitAll,.noValue⟩) →
    ∃ j, j < i ∧ h[j]? = some (.issued (proxy dst) ⟨proxy dst,waitFor sender,.noValue⟩)
  have add {h : History} {o} (good : Good h) (last : o = .issued (proxy r) ⟨proxy r,waitAll,.noValue⟩ →
      Occurrence.issued (proxy dst) ⟨proxy dst,waitFor sender,.noValue⟩ ∈ h) : Good (h ++ [o]) := by
    intro idx obs
    by_cases old : idx < h.length
    · rw [List.getElem?_append_left old] at obs
      obtain ⟨j,hj,atj⟩ := good idx obs
      exact ⟨j,hj,(List.getElem?_append_left (hj.trans old)).trans atj⟩
    have bound := (List.getElem?_eq_some_iff.mp obs).1
    simp only [List.length_append,List.length_cons,List.length_nil] at bound
    obtain rfl : idx = h.length := by omega
    simp at obs
    obtain ⟨j,hj,eq⟩ := List.mem_iff_getElem.mp (last obs)
    exact ⟨j,hj,(List.getElem?_append_left hj).trans (List.getElem?_eq_some_iff.mpr ⟨hj,eq⟩)⟩
  have next {p t : Config Nat} {pre ch} (phase : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre p)
      (good : Good p.history) (st : step (launch Bool.true w) p ch t) : Good t.history := by
    cases st with
    | segment => exact add good (by intros; contradiction)
    | deliver => exact add good (by intros; contradiction)
    | fire atPC _ grp =>
      obtain ⟨e,_,rfl,rfl⟩ := waiting_own_event phase atPC
      cases grp with
      | cons _ _ _ fire_ tail =>
        cases tail
        apply add good
        intro eq
        cases eq
        cases fire_ with
        | wait _ _ _ _ _ old read enabled =>
          have count : Counter.value (launch Bool.true w).initialCount p.trace (.rendezvous 1) = old := Option.some.inj read
          exact acquiredAll phase (count ▸ enabled) dst sender
  have go {s t : Config Nat} {pre todo} (phase : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (steps : Run (launch Bool.true w) s todo t) (good : Good s.history) : Good t.history := by
    induction steps generalizing pre with
    | nil => exact good
    | cons one _ ih => exact ih (appendRun phase (.cons one (.nil _))) (next phase good one)
  exact go (.nil _) run (by simp [Good,Launch.initial]) i returned

#axiomsClean acquires_before_any_ge4
#print_trust_assumptions acquires_before_any_ge4
end VeriTile.Bench.T06.WorldBarrier
