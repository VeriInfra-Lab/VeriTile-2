import bench.dist.tutorials.T06.Proofs.Nodes.Roster

/-! #1860. Locate the script in the scheduler's actual history. A completed
proxy fires every issuer wait before its arrival, then the team wait before
its release. This does not yet show what a reader observes. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (proxy numReaders)
open private agentEvents AgentPos fireHistory from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : List Choice} {f : Config Nat}

/-- The launch cannot emit a group with a second event or a nontrivial payload. -/
theorem issued_shape
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f) :
    ∀ a x, Occurrence.issued a x ∈ f.history → x = ⟨a, x.event, .noValue⟩ := by
  have go {s z : Config Nat} {ys} (r : Run (launch N L tma rows cols w) s ys z)
      (pos : ∀ a, AgentPos (script N L tma rows cols a) a (agentEvents a s.history) (s.pc a))
      (ok : ∀ a x, Occurrence.issued a x ∈ s.history → x = ⟨a, x.event, .noValue⟩) :
      ∀ a x, Occurrence.issued a x ∈ z.history → x = ⟨a, x.event, .noValue⟩ := by
    induction r with
    | nil => exact ok
    | @cons s ch m ys z one _ ih =>
      apply ih (fun a => keepAgentPos (pos a) one)
      intro a x hx
      cases one with
      | segment => exact ok a x (by simpa using hx)
      | deliver => exact ok a x (by simpa using hx)
      | @fire b e es k final vs atPC _ grp =>
        have hp := pos b
        rw [atPC] at hp
        obtain ⟨_, _, _, rfl, rfl, _, _⟩ := hp
        change Occurrence.issued a x ∈ final.history at hx
        rw [fireHistory grp] at hx
        rcases List.mem_append.mp hx with old | new
        · exact ok a x old
        · simp only [List.map_cons, List.map_nil, List.mem_singleton, Occurrence.issued.injEq] at new
          obtain ⟨rfl, rfl⟩ := new
          rfl
  apply go run
  · intro a
    simp only [Launch.initial, launch, agentEvents, List.filterMap_nil]
    cases ha : isActive N L tma rows cols a
    · exact (script_inactive tma rows cols a ha).symm
    · exact ⟨Nat.zero_le _, rfl⟩
  · simp [Launch.initial]

/-- An order-preserving map from event numbers to occurrence indices.
Segments, deliveries and other agents' emissions can intervene. -/
theorem locate (a : Agent) (h : History)
    (ok : ∀ x, Occurrence.issued a x ∈ h → x = ⟨a, x.event, .noValue⟩) :
    ∃ atStep : Nat → Nat, StrictMono atStep ∧
      ∀ i e, (agentEvents a h)[i]? = some e →
        h[atStep i]? = some (.issued a ⟨a, e, .noValue⟩) := by
  induction h with
  | nil => exact ⟨id, strictMono_id, by simp [agentEvents]⟩
  | cons o h ih =>
    obtain ⟨p, inc, hit⟩ := ih (fun x hx => ok x (List.mem_cons_of_mem _ hx))
    by_cases isOwn : ∃ x, o = Occurrence.issued a x
    · obtain ⟨x, rfl⟩ := isOwn
      refine ⟨fun i => Nat.casesOn i 0 (fun j => p j + 1), ?_, ?_⟩
      · intro i j lt
        cases i <;> cases j
        · omega
        · exact Nat.succ_pos _
        · omega
        · exact Nat.succ_lt_succ (inc (Nat.lt_of_succ_lt_succ lt))
      · intro i e
        have eq : agentEvents a (.issued a x :: h) = x.event :: agentEvents a h := by
          simp [agentEvents]
        rw [eq]
        cases i with
        | zero =>
          intro he
          cases Option.some.inj he
          exact congrArg (fun y => some (Occurrence.issued a y)) (ok x List.mem_cons_self)
        | succ i => exact hit i e
    · have eq : agentEvents a (o :: h) = agentEvents a h := by
        cases o with
        | issued b x =>
          have ne : b ≠ a := by rintro rfl; exact isOwn ⟨x, rfl⟩
          simp [agentEvents, ne]
        | _ => rfl
      refine ⟨fun i => p i + 1, fun _ _ hlt => Nat.succ_lt_succ (inc hlt), ?_⟩
      rw [eq]
      exact hit

theorem completed_events
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (a : Agent) :
    ∃ atStep : Nat → Nat, StrictMono atStep ∧
      ∀ i e, (script N L tma rows cols a)[i]? = some e →
        f.history[atStep i]? = some (.issued a ⟨a, e, .noValue⟩) := by
  have he := run_agentPos run a
  rw [done.1 a] at he
  change agentEvents a f.history = script N L tma rows cols a at he
  rw [← he]
  exact locate a f.history (issued_shape run a)

theorem completed_proxy
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (N*L)) :
    let a := proxy tma rows cols r.val
    ∃ p : Nat → Nat, StrictMono p ∧
      (∀ q : Fin (N*L), f.history[p q.val]? = some (.issued a ⟨a, waitFor N q.val, .noValue⟩)) ∧
      f.history[p (N*L)]? = some (.issued a ⟨a, arrive, .noValue⟩) ∧
      f.history[p (N*L+1)]? = some (.issued a ⟨a, waitAll N L, .noValue⟩) ∧
      f.history[p (N*L+2)]? = some (.issued a (release tma rows cols r)) := by
  obtain ⟨p, inc, hit⟩ := completed_events run done (proxy tma rows cols r.val)
  rw [script_proxy] at hit
  have len : ((ranks N L).map (waitFor N)).length = N*L := by simp [ranks]
  refine ⟨p, inc, fun q => hit q.val _ ?_, hit _ _ ?_, hit _ _ ?_, hit _ _ ?_⟩
  · rw [List.getElem?_append_left (by rw [len]; exact q.isLt)]
    rw [List.getElem?_map, List.getElem?_eq_getElem (show q.val < (ranks N L).length by simp [ranks, q.isLt])]
    simp [ranks]
  all_goals rw [List.getElem?_append_right (by rw [len] <;> omega), len]; simp

theorem completed_endpoints
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (N*L)) :
    (∀ off : Fin (N-1), ∃ i : Nat, f.history[i]? = some (.issued (Nodes.sender r)
      ⟨Nodes.sender r, .initiate (Nodes.packet r off (rows * cols)), .noValue⟩)) ∧
    ∀ pid, pid < numReaders tma rows cols → ∃ j : Nat,
      f.history[j]? = some (.issued (Readers.actor r pid) (acquire tma rows cols r pid)) := by
  obtain ⟨p, _, hit⟩ := completed_events run done (Nodes.sender r)
  refine ⟨fun off => ⟨p off.val, hit _ _ (sender_script_at _ _ _ _ off)⟩, ?_⟩
  intro pid hpid
  obtain ⟨q, _, issue⟩ := completed_events run done (Readers.actor r pid)
  exact ⟨_, issue _ _ (reader_acquire_at tma rows cols r hpid)⟩

end

#axiomsClean issued_shape
/--
info: Trust assumptions used by issued_shape:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_shape

#axiomsClean locate
/--
info: Trust assumptions used by locate:
  none
-/
#guard_msgs in
#print_trust_assumptions locate

#axiomsClean completed_events
/--
info: Trust assumptions used by completed_events:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_events

#axiomsClean completed_proxy
/--
info: Trust assumptions used by completed_proxy:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_proxy

#axiomsClean completed_endpoints
/--
info: Trust assumptions used by completed_endpoints:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_endpoints

end VeriTile.Bench.T06.Nodes.Grid
