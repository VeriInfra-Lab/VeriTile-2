import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T05.Proofs.SourceSegment

/-! #1786. Scheduler choices for the signed default-grid T05 K10 source
launch. Each emitting segment and its whole firing group take two choices,
including a wait/update CAS pair. The final segment takes one. -/

namespace VeriTile.Bench.T05.K10
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.E2ReadsFromDetermined

variable {n lanes rows cols : Nat} {w : CellWrites}

private def roles (n lanes rows cols : Nat) : List (Role n lanes rows cols) :=
  (List.finRange n).flatMap fun r =>
    .copy r :: ((List.finRange (tiles rows cols)).map (.tile r) ++
      (List.finRange lanes).map (.lane r))

private def left (s : Config Nat) (r : Role n lanes rows cols) : Nat :=
  let len := (r.groups Bool.true).length
  match s.pc r.owner with
  | none => 0
  | some (.ready k) => 2 * (len - k) + 1
  | some (.waiting _ _ k) => 2 * (len - k []) + 2

private def remaining (n lanes rows cols : Nat) (s : Config Nat) :=
  ((roles n lanes rows cols).map (left s)).sum

private theorem changed {s f : Config Nat} (r : Role n lanes rows cols)
    (others : ∀ a, a ≠ r.owner → f.pc a = s.pc a) (strict : left f r < left s r) :
    remaining n lanes rows cols f < remaining n lanes rows cols s := by
  have mem : r ∈ roles n lanes rows cols := by
    cases r <;> simp [roles]
  have less (q : Role n lanes rows cols) : left f q ≤ left s q := by
    by_cases eq : q.owner = r.owner
    · have : q = r := by
        have h := congrArg (decode n lanes rows cols) eq
        simpa using h
      subst q
      exact strict.le
    · simp only [left,others _ eq,le_refl]
  obtain ⟨xs,ys,h⟩ := List.append_of_mem mem
  unfold remaining
  rw [h,List.map_append,List.map_append,List.sum_append,List.sum_append,
    List.map_cons,List.map_cons,List.sum_cons,List.sum_cons]
  have sub (as : List (Role n lanes rows cols)) :
      (as.map (left f)).sum ≤ (as.map (left s)).sum := by
    induction as with
    | nil => exact le_rfl
    | cons q as ih => simp only [List.map_cons, List.sum_cons]; exact Nat.add_le_add (less q) ih
  exact Nat.add_lt_add_of_le_of_lt (sub xs) (Nat.add_lt_add_of_lt_of_le strict (sub ys))

private theorem decreasing {s f : Config Nat} {ch}
    (h : Shape Bool.true n lanes rows cols s) (st : step (launch Bool.true n lanes rows cols w) s ch f) :
    remaining n lanes rows cols f < remaining n lanes rows cols s := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have log := h.log a
    rw [atPC] at log
    obtain ⟨gs,scriptA,le,_⟩ := log
    obtain ⟨role,hd,rfl⟩ := Option.map_eq_some_iff.mp scriptA
    apply changed role
    · intro b ne
      exact Function.update_of_ne (by rwa [← owner_of_decode hd]) _ _
    · unfold left
      rw [owner_of_decode hd]
      simp only [atPC,Function.update_self,launch,agentProgram,hd,lineNext]
      cases hn : (role.groups Bool.true)[pc]? with
      | none => simp [Next.cursor]
      | some g =>
        have := (List.getElem?_eq_some_iff.mp hn).1
        simp only [Next.cursor]
        omega
  | @fire a x xs cont final values atPC own events =>
    have log := h.log a
    rw [atPC] at log
    obtain ⟨gs,pc,scriptA,_,rfl,_⟩ := log
    obtain ⟨role,hd,rfl⟩ := Option.map_eq_some_iff.mp scriptA
    apply changed role
    · intro b ne
      exact Function.update_of_ne (by rwa [← owner_of_decode hd]) _ _
    · unfold left
      rw [owner_of_decode hd]
      simp only [atPC,Function.update_self]
      omega
  | deliver pending =>
    rw [h.pending] at pending
    simp at pending

private theorem laneCost (n lanes : Nat) :
    ((List.range lanes).map (fun t => if t < n then 13 else 9)).sum =
      9 * lanes + 4 * min n lanes := by
  induction lanes with
  | zero => simp
  | succ l ih =>
    rw [List.range_succ,List.map_append,List.sum_append,ih]
    simp only [List.map_singleton,List.sum_singleton]
    split <;> omega

private theorem start (n lanes rows cols : Nat) (w : CellWrites) (init : DistState)
    (fits : n ≤ lanes) :
    remaining n lanes rows cols ((launch Bool.true n lanes rows cols w).initial init) =
      n * (3 + 3 * tiles rows cols + 9 * lanes + 4 * n) := by
  let cost := fun r : Role n lanes rows cols => 2 * (r.groups Bool.true).length + 1
  have eq : @left n lanes rows cols ((launch Bool.true n lanes rows cols w).initial init) = cost := by
    funext r; simp [left,cost,Launch.initial,launch]
  have lanesEq (r : Fin n) :
      ((List.finRange lanes).map (fun i => cost (.lane r i))).sum = 9 * lanes + 4 * n := by
    have rhs := laneCost n lanes
    rw [Nat.min_eq_left fits] at rhs
    rw [← rhs]
    rw [← List.map_coe_finRange_eq_range, List.map_map]
    apply congrArg List.sum
    apply List.map_congr_left
    intro i _
    by_cases ht : i.val < n <;> simp [cost,Role.groups,ht]
  have rowsEq (qs : List (Fin n)) :
      ((qs.flatMap fun r => (Role.copy r : Role n lanes rows cols) ::
        ((List.finRange (tiles rows cols)).map (.tile r) ++ (List.finRange lanes).map (.lane r))).map
        cost).sum = qs.length * (3 + 3 * tiles rows cols + 9 * lanes + 4 * n) := by
    induction qs with
    | nil => simp
    | cons r qs ih =>
      simp only [List.flatMap_cons,List.map_append,List.map_cons,List.sum_append,
        List.sum_cons,ih,List.length_cons,Nat.succ_mul,List.map_map,Function.comp_def,lanesEq]
      simp [cost,Role.groups,List.sum_replicate]
      ring
  unfold remaining roles
  rw [eq,rowsEq,List.length_finRange]

theorem pilot_steps {init : DistState} (fits : n ≤ lanes) {cs f}
    (run : Run (launch Bool.true n lanes rows cols w) ((launch Bool.true n lanes rows cols w).initial init) cs f) :
    cs.length ≤ n * (3 + 3 * tiles rows cols + 9 * lanes + 4 * n) := by
  refine Run.length_le_of_decreasing
    (fun s k => Shape Bool.true n lanes rows cols s ∧ remaining n lanes rows cols s = k)
    ?_ run ⟨shape_initial _ _ _ _ _ _ _, start _ _ _ _ _ _ fits⟩
  rintro s _ c t ⟨h,rfl⟩ st
  exact ⟨_,decreasing h st,step_shape h st,rfl⟩

/-- Every prefix of the quoted launch consumes at most three choices for
the copy and each tile, nine per lane plus four for each active peer.
No input or progress premise is needed for this upper bound. -/
theorem source_steps {init : DistState} (fits : n ≤ lanes) {cs f}
    (run : Run (SourceSegment.sourceLaunch n lanes rows cols w)
      ((SourceSegment.sourceLaunch n lanes rows cols w).initial init) cs f) :
    cs.length ≤ n * (3 + 3 * tiles rows cols + 9 * lanes + 4 * n) := by
  rw [SourceSegment.sourceLaunch_eq] at run
  obtain ⟨_,pilot,_⟩ := Aligned.Physical.run_to_pilot run
  exact pilot_steps fits pilot

#axiomsClean changed
#print_trust_assumptions changed
#axiomsClean decreasing
#print_trust_assumptions decreasing
#axiomsClean laneCost
#print_trust_assumptions laneCost
#axiomsClean start
#print_trust_assumptions start
#axiomsClean pilot_steps
#print_trust_assumptions pilot_steps
#axiomsClean source_steps
#print_trust_assumptions source_steps

end VeriTile.Bench.T05.K10
