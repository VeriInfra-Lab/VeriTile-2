import bench.dist.tutorials.T06.Proofs.Nodes.Order

/-! #1860. In the grid, a fresh local stream marker cannot enable a
reader before the proxy release. Other ranks have distinct marker words. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy idle)
open private run_append_dist run_step_one agentEvents from bench.dist.tutorials.T06.Proofs.WholeGrid
open private deliverMemory bumpMem from VeriTile.Dist.Exec

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

def released (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) : Occurrence :=
  .issued (proxy tma rows cols r.val) (release tma rows cols r)

def acquired (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) (pid : Nat) : Occurrence :=
  .issued (Readers.actor r pid) (acquire tma rows cols r pid)

theorem script_bump {a : Agent} {b : Bump} (mem : Event.bump b ∈ script N L tma rows cols a) :
    b.counter = .rendezvous 1 ∨
    ∃ q : Fin (N*L), a = proxy tma rows cols q.val ∧
      b = ⟨.word (marker q), .add, 1, .atomic .gpu .release⟩ := by
  have act : isActive N L tma rows cols a = Bool.true := by
    cases h : isActive N L tma rows cols a
    · rw [script_inactive tma rows cols a h] at mem; contradiction
    · rfl
  rcases active_cases act with ⟨q,rfl⟩ | ⟨q,pid,hp,hl,rfl⟩ | ⟨q,rfl⟩
  · by_cases hn : 0 < numReaders tma rows cols
    · rw [script_sender_pos tma rows cols hn q] at mem
      simp [issue_iff, book, CurrentStreamOrder.Bookkeeping.acquire] at mem
    · rw [script_sender_zero tma rows cols (by omega) q] at mem; simp [issue_iff] at mem
  · rw [script_reader_pos tma rows cols q hp hl] at mem
    simp [issue_iff, book, CurrentStreamOrder.Bookkeeping.acquire] at mem
  · rw [script_proxy] at mem
    simp [waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
    rcases mem with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr ⟨q,rfl,rfl⟩

theorem segment_away (a : Agent) (pc : Nat) (s : DistState) (r : Fin (N*L)) :
    marker r ∉ (((launch N L tma rows cols w).program a).segment pc).writes s := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    cases pids with
    | nil => exact fun h => h
    | cons pid tail =>
      cases tail with
      | nil =>
        simp only [launch]
        split_ifs with hr _h
        · exact writes_ne_marker tma ⟨rk,hr⟩ r rows cols pid
        all_goals exact fun h => h
      | cons => exact fun h => h
  | _ => exact fun h => h

theorem delivered_away (r q : Fin (N*L)) (off : Fin (N-1)) (size : Nat) (s : Machine) (o : Outstanding)
    (eq : o.transfer = Nodes.packet q off size) (old : Nat) (cells : CellWrites) :
    (deliverMemory cells s o (Nodes.finished q) old).cell (marker r) = s.mem.cell (marker r) := by
  have aux (xs : List (Addr × Triton.MemCell)) (m : DistState)
      (ok : ∀ x ∈ xs, marker r ≠ x.1) :
      (xs.foldl (fun z x => cells.put z x.1 x.2) m).cell (marker r) = m.cell (marker r) := by
    induction xs generalizing m with
    | nil => rfl
    | cons x xs ih =>
      exact (ih _ (fun y hy => ok _ (List.mem_cons_of_mem _ hy))).trans
        (cells.read_other _ _ _ _ (ok x List.mem_cons_self))
  unfold deliverMemory
  simp only [bumpMem, Nodes.finished]
  apply aux
  rintro ⟨p,v⟩ hp
  have dst := (List.of_mem_zip hp).1
  rw [eq, packet_dst] at dst
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp dst
  intro he
  exact (by decide : ("T06.final.stream" : Triton.RegionName) ≠ "p2p") (congrArg Addr.region he)

theorem marker_step {s u : Config Nat} {ch : Choice}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs s)
    (mv : step (launch N L tma rows cols w) s ch u) (r : Fin (N*L)) :
    ∃ o : Occurrence, u.history = s.history ++ [o] ∧
      (o ≠ released tma rows cols r → u.mem.cell (marker r) = s.mem.cell (marker r)) ∧
      (∀ pid, o = acquired tma rows cols r pid → (s.mem.cell (marker r)).readAs .nat ≠ some 0) := by
  have next := run_append_dist run (run_step_one mv)
  cases mv with
  | @segment a pc seg mem _ code _ _ success =>
    subst seg
    exact ⟨_,rfl,fun _ => ((whole_grid_sound N L tma rows cols w).footprints a pc).frame _ _ success _
      (segment_away a pc s.mem r),fun _ h => by cases h⟩
  | @deliver pre post o b old _ bound _ _ _ _ _ =>
    obtain ⟨q, off, _, eq⟩ := origin next (List.mem_append_right _ List.mem_cons_self)
    rw [eq, packet_completion, Option.some.injEq] at bound
    subst b
    exact ⟨_,rfl,fun _ => delivered_away r q off _ _ _ eq old w,fun _ h => by cases h⟩
  | @fire a h t k final values atPC _ events =>
    have pos := run_agentPos run a
    rw [atPC] at pos
    obtain ⟨pc,e,atCode,rfl,rfl,_,_⟩ := pos
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      refine ⟨_,rfl,?_,?_⟩
      · intro ne
        cases fire with
        | bump _ b old read =>
          rcases script_bump (List.mem_of_getElem? atCode) with team | ⟨q,rfl,rfl⟩
          · simp [bumpMem, team]
          · have diff : marker r ≠ marker q := by
              intro he
              cases marker_inj he
              exact ne rfl
            exact w.read_other _ _ _ _ diff
        | _ => rfl
      · intro pid he
        simp only [acquired, acquire, Occurrence.issued.injEq, Emission.mk.injEq] at he
        obtain ⟨rfl, _, rfl, _⟩ := he
        cases fire with
        | wait _ _ _ _ _ old read en =>
          change (s.mem.cell (marker r)).readAs .nat = some old at read
          rw [read]
          intro hz
          have pos : 1 ≤ old := en
          cases Option.some.inj hz
          contradiction

/-- If the word was initially zero, an actual acquire in a reachable
prefix has an earlier release by that rank's proxy. -/
theorem marker_precedes
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (zero : (init.cell (marker r)).readAs .nat = some 0)
    (pid i : Nat) (hit : f.history[i]? = some (acquired tma rows cols r pid)) :
    ∃ j < i, f.history[j]? = some (released tma rows cols r) := by
  let rel := released tma rows cols r
  let P (s : Config Nat) :=
    (rel ∉ s.history → (s.mem.cell (marker r)).readAs .nat = some 0) ∧
    (s.history[i]? = some (acquired tma rows cols r pid) →
      ∃ j < i, s.history[j]? = some rel)
  have advance {s u : Config Nat} {ch ds}
      (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) ds s)
      (h : P s) (mv : step (launch N L tma rows cols w) s ch u) : P u := by
    obtain ⟨o, append, frame, guard⟩ := marker_step pre mv r
    constructor
    · intro absent
      rw [append, List.mem_append, List.mem_singleton, not_or] at absent
      rw [frame (Ne.symm absent.2)]
      exact h.1 absent.1
    · intro hi
      rw [append] at hi ⊢
      by_cases lt : i < s.history.length
      · rw [List.getElem?_append_left lt] at hi
        obtain ⟨j, hj, hj'⟩ := h.2 hi
        exact ⟨j,hj,by rw [List.getElem?_append_left (Nat.lt_trans hj lt), hj']⟩
      · have endAt := (List.getElem?_eq_some_iff.mp hi).1
        rw [List.length_append, List.length_singleton] at endAt
        have eq : i = s.history.length := by omega
        rw [eq, List.getElem?_append_right (by omega), Nat.sub_self,
          List.getElem?_cons_zero, Option.some.injEq] at hi
        have seen : rel ∈ s.history := by
          by_contra nope
          exact guard pid hi (h.1 nope)
        obtain ⟨j, hj, hj'⟩ := List.mem_iff_getElem.mp seen
        exact ⟨j, by omega, by rw [List.getElem?_append_left hj, List.getElem?_eq_getElem hj, hj']⟩
  have go {s z : Config Nat} {ys ds}
      (pre : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) ds s)
      (path : Run (launch N L tma rows cols w) s ys z) (h : P s) : P z := by
    induction path generalizing ds with
    | nil => exact h
    | cons one _ ih => exact ih (run_append_dist pre (run_step_one one)) (advance pre h one)
  exact (go (.nil _) run ⟨fun _ => zero, by simp [Launch.initial]⟩).2 hit

end

#axiomsClean script_bump
/--
info: Trust assumptions used by script_bump:
  none
-/
#guard_msgs in
#print_trust_assumptions script_bump

#axiomsClean segment_away
/--
info: Trust assumptions used by segment_away:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_away

#axiomsClean delivered_away
/--
info: Trust assumptions used by delivered_away:
  none
-/
#guard_msgs in
#print_trust_assumptions delivered_away

#axiomsClean marker_step
/--
info: Trust assumptions used by marker_step:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_step

#axiomsClean marker_precedes
/--
info: Trust assumptions used by marker_precedes:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_precedes

end VeriTile.Bench.T06.Nodes.Grid
