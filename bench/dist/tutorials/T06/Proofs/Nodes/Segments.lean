import bench.dist.tutorials.T06.Proofs.Nodes.Order

/-! #1860. A segment with a nonempty footprint is the reader's last
segment. Its own marker acquire has fired, and the actor cannot return. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WholeGrid (numReaders idle)
open private agentEvents AgentPos fireHistory from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat} {a : Agent} {R W : Set Addr} {i : Nat}

/-- Cut a run at the transition that emitted this segment. A fire group
may contribute several entries, but none of them is a segment. -/
private theorem segment_cut {l : Launch Nat} {beginState : Config Nat}
    (run : Run l beginState cs f) (lo : beginState.history.length ≤ i)
    (hit : f.history[i]? = some (.segment a R W)) :
    ∃ s u pc before after, Run l beginState before s ∧ Run l u after f ∧
      s.history.length = i ∧ u.history = s.history ++ [.segment a R W] ∧
      s.pc a = some (.ready pc) ∧ u.pc a = ((l.program a).next pc s.mem).cursor ∧
      R = ((l.program a).segment pc).reads s.mem ∧ W = ((l.program a).segment pc).writes s.mem := by
  induction run with
  | nil => rw [List.getElem?_eq_none_iff.mpr lo] at hit; contradiction
  | @cons s u z ch ys move tail ih =>
    by_cases later : u.history.length ≤ i
    · obtain ⟨x,y,pc,pre,post,beg,rest,h⟩ := ih later hit
      exact ⟨x,y,pc,ch::pre,post,.cons move beg,rest,h⟩
    obtain ⟨extra, hist⟩ := tail.history_ext
    rw [hist, List.getElem?_append_left (lt_of_not_ge later)] at hit
    refine ⟨s, u, ?_⟩
    cases move with
    | @segment b pc seg mem atPC code _ _ _ =>
      dsimp only at later hit
      rw [List.length_append, List.length_singleton] at later
      have eq : i = s.history.length := by omega
      rw [eq, List.getElem?_append_right le_rfl, Nat.sub_self] at hit
      simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hit
      obtain ⟨rfl, rfl, rfl⟩ := hit
      exact ⟨pc, [], ys, .nil _, tail, eq.symm, rfl, atPC, Function.update_self .., by rw [code], by rw [code]⟩
    | @fire b h t k final vs _ _ grp =>
      change final.history[i]? = _ at hit
      rw [fireHistory grp, List.getElem?_append_right lo] at hit
      obtain ⟨_, _, bad⟩ := List.mem_map.mp (List.mem_of_getElem? hit)
      cases bad
    | deliver =>
      dsimp only at hit
      rw [List.getElem?_append_right lo] at hit
      have bad := List.mem_singleton.mp (List.mem_of_getElem? hit)
      cases bad

private theorem reader_code (pc : Nat) (m : DistState)
    (active : ¬ ((((launch N L tma rows cols w).program a).segment pc).reads m = ∅ ∧
      (((launch N L tma rows cols w).program a).segment pc).writes m = ∅)) :
    ∃ (r : Fin (N*L)) (pid : Nat), pid < numReaders tma rows cols ∧ a = Readers.actor r pid ∧
      pc = (script N L tma rows cols a).length := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    rcases pids with _ | ⟨pid, _ | ⟨next, rest⟩⟩
    · exact (active ⟨rfl, rfl⟩).elim
    · simp only [launch] at active
      split at active
      · rename_i hr
        split at active
        · rename_i hp
          exact ⟨⟨rk, hr⟩, pid, hp.1, rfl, hp.2⟩
        · exact (active ⟨rfl, rfl⟩).elim
      · exact (active ⟨rfl, rfl⟩).elim
    · exact (active ⟨rfl, rfl⟩).elim
  | _ => exact (active ⟨rfl, rfl⟩).elim

/-- A nonempty segment has the exact reader footprint. Its own stream
marker acquire occurred in the strict prefix, including for PID zero
whose script begins with the K12 initiation. -/
theorem segment_after_acquire
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (hit : f.history[i]? = some (.segment a R W))
    (active : ¬ (R = ∅ ∧ W = ∅)) :
    ∃ (r : Fin (N*L)) (pid : Nat), pid < numReaders tma rows cols ∧
      a = Readers.actor r pid ∧ R = Readers.reads r (rows*cols) ∧
      W = Readers.writes tma r rows cols pid ∧
      ∃ j < i, f.history[j]? = some (.issued a (acquire tma rows cols r pid)) := by
  obtain ⟨s,u,pc,pre,post,beg,tail,len,hist,atPC,_,rfl,rfl⟩ :=
    segment_cut run (Nat.zero_le _) hit
  obtain ⟨r,pid,hpid,rfl,rfl⟩ := reader_code pc s.mem active
  rw [actor_segment_eq tma rows cols w r hpid]
  refine ⟨r, pid, hpid, rfl, rfl, rfl, ?_⟩
  have pos := run_agentPos beg (Readers.actor r pid)
  rw [atPC] at pos
  obtain ⟨_, seen⟩ := pos
  rw [List.take_length] at seen
  obtain ⟨p, _, events⟩ := locate _ _ (issued_shape beg (Readers.actor r pid))
  rw [seen] at events
  have earlier := events _ _ (reader_acquire_at tma rows cols r hpid)
  have lt := (List.getElem?_eq_some_iff.mp earlier).1
  obtain ⟨more, append⟩ := tail.history_ext
  refine ⟨_, lt.trans_eq len, ?_⟩
  rw [append, hist, List.append_assoc, List.getElem?_append_left lt]
  exact earlier

theorem classify_segment
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (mem : Occurrence.segment a R W ∈ f.history) :
    (R = ∅ ∧ W = ∅) ∨ ∃ (r : Fin (N*L)) (pid : Nat), pid < numReaders tma rows cols ∧
      a = Readers.actor r pid ∧ R = Readers.reads r (rows*cols) ∧ W = Readers.writes tma r rows cols pid := by
  by_cases empty : R = ∅ ∧ W = ∅
  · exact Or.inl empty
  obtain ⟨j, lt, eq⟩ := List.mem_iff_getElem.mp mem
  obtain ⟨r,pid,hp,act,read,write,_⟩ :=
    segment_after_acquire run (List.getElem?_eq_some_iff.mpr ⟨lt,eq⟩) empty
  exact Or.inr ⟨r,pid,hp,act,read,write⟩

private theorem stopped {l : Launch Nat} {s : Config Nat}
    (run : Run l s cs f) (halt : s.pc a = none) : f.pc a = none := by
  induction run with
  | nil => exact halt
  | cons step _ ih =>
    apply ih
    cases step with
    | @segment b _ _ _ atPC _ _ _ _ | @fire b _ _ _ _ _ atPC _ _ =>
      have ne : a ≠ b := by rintro rfl; rw [halt] at atPC; contradiction
      exact (Function.update_of_ne ne _ _).trans halt
    | deliver => exact halt

private theorem no_later_segment {j : Nat} {R' W' : Set Addr}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (hit : f.history[i]? = some (.segment a R W))
    (active : ¬ (R = ∅ ∧ W = ∅))
    (second : f.history[j]? = some (.segment a R' W')) (later : i < j) : False := by
  obtain ⟨s,u,pc,pre,post,_,tail,len,hist,_,next,rfl,rfl⟩ :=
    segment_cut run (Nat.zero_le _) hit
  obtain ⟨_,_,_,_,eq⟩ := reader_code pc s.mem active
  have halt : u.pc a = none := by
    rw [next, eq]
    simp [launch, Next.cursor]
  have low : u.history.length ≤ j := by
    rw [hist, List.length_append, len, List.length_singleton]
    exact later
  obtain ⟨v,_,_,_,_,toNext,_,_,_,ready,_⟩ := segment_cut tail low second
  rw [stopped toNext halt] at ready
  contradiction

/-- A reader's nonempty segment is unique even on a partial schedule. -/
theorem segment_unique {j : Nat} {R' W' : Set Addr}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (first : f.history[i]? = some (.segment a R W))
    (second : f.history[j]? = some (.segment a R' W'))
    (active : ¬ (R = ∅ ∧ W = ∅)) (active' : ¬ (R' = ∅ ∧ W' = ∅)) : i = j := by
  rcases lt_trichotomy i j with lt | eq | gt
  · exact (no_later_segment run first active second lt).elim
  · exact eq
  · exact (no_later_segment run second active' first gt).elim

#axiomsClean segment_cut
/--
info: Trust assumptions used by segment_cut:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_cut

#axiomsClean reader_code
/--
info: Trust assumptions used by reader_code:
  none
-/
#guard_msgs in
#print_trust_assumptions reader_code

#axiomsClean stopped
/--
info: Trust assumptions used by stopped:
  none
-/
#guard_msgs in
#print_trust_assumptions stopped

#axiomsClean no_later_segment
/--
info: Trust assumptions used by no_later_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions no_later_segment

#axiomsClean segment_after_acquire
/--
info: Trust assumptions used by segment_after_acquire:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_after_acquire

#axiomsClean classify_segment
/--
info: Trust assumptions used by classify_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions classify_segment

#axiomsClean segment_unique
/--
info: Trust assumptions used by segment_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_unique

end
end VeriTile.Bench.T06.Nodes.Grid
