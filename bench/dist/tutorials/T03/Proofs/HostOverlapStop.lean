import bench.dist.tutorials.T03.Proofs.HostOverlapCursor

/-! Unsigned #1433. Finite script work and pending minimization for overlapping launches. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}


def Fresh {n l : Nat} (rounds : Nat) (m : DistState) :=
  ∀ q : Fin rounds, ∀ p : Pair n l,
    ∃ old : Nat, (m.cell (word q p)).readAs .nat = some old ∧ old ≠ count q

theorem role_of_pc (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {a c} (at_ : f.pc a = some c) :
    ∃ i : Role n l rounds threads, actor k4 i = a := by
  by_contra dead
  have go {s z ds} (r : Run (launch n l rounds k4 width threads reach w) s ds z)
      (h : s.pc a = none) : z.pc a = none := by
    induction r with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      cases st with
      | @segment b _ _ _ here | @fire b _ _ _ _ _ here =>
        have neq : a ≠ b := by rintro rfl; rw [h] at here; cases here
        simp only [Function.update_of_ne neq]; exact h
      | deliver => exact h
  rw [go run (by simp [Launch.initial,launch,script,roleOf,dead])] at at_
  cases at_

private def room (n : Nat) : Option (Cursor Nat) → Nat
  | none => 0
  | some (.ready i) => 2 * (n-i) + 1
  | some (.waiting _ _ k) => 2 * (n - k []) + 2

private def work (n l rounds : Nat) (k4 : Bool) (width threads : Nat) (s : Config Nat) :=
  ∑ i : Role n l rounds threads, room (emits k4 width i).length (s.pc (actor k4 i))

private theorem dec (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {a t} (st : step (launch n l rounds k4 width threads reach w) f (.agent a) t) :
    work n l rounds k4 width threads t < work n l rounds k4 width threads f := by
  obtain ⟨i,rfl⟩ := role_of_pc run (show ∃ c, f.pc a = some c from by
    cases st with
    | segment pos | fire pos => exact ⟨_,pos⟩).choose_spec
  have less {c pc} (pos : f.pc (actor k4 i) = some c)
      (lt : room (emits k4 width i).length pc < room (emits k4 width i).length (some c)) :
      (∑ j : Role n l rounds threads, room (emits k4 width j).length
        ((Function.update f.pc (actor k4 i) pc) (actor k4 j))) < work n l rounds k4 width threads f := by
    unfold work
    refine Finset.sum_lt_sum (fun j _ => ?_) ⟨i,Finset.mem_univ _,?_⟩
    · by_cases he : j = i
      · subst j; rw [Function.update_self,pos]; exact lt.le
      · rw [Function.update_of_ne ((actor_inj k4).ne he)]
    · rw [Function.update_self,pos]; exact lt
  cases st with
  | @segment _ pc seg mem pos _ _ _ _ =>
    apply less pos
    simp only [launch,script_actor,Option.bind_some,room]
    cases hx : (emits k4 width i)[pc]? with
    | none => simp [Next.cursor]
    | some pair =>
      have := (List.getElem?_eq_some_iff.mp hx).choose
      simp only [Next.cursor]; omega
  | fire pos _ fg =>
    apply less pos
    rcases actual_cursor run i with ⟨bad,_⟩|⟨j,_,_,bad|⟨_,_,good⟩⟩
    · rw [bad] at pos; cases pos
    · rw [bad] at pos; cases pos
    rw [pos] at good
    cases good
    simp [room]

theorem link {L : Launch Nat} {s t u : Config Nat} {xs ys : Schedule}
    (r : Run L s xs t) (q : Run L t ys u) : Run L s (xs ++ ys) u := by
  induction r with
  | nil => exact q
  | cons st _ ih => exact .cons st (ih q)

theorem terminal_where (keep : Config Nat → Prop) (kept : keep f) (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f) :
    ∃ ys g, Run (launch n l rounds k4 width threads reach w) f ys g ∧ keep g ∧
      ∀ d t, keep t → ¬ step (launch n l rounds k4 width threads reach w) g d t := by
  let L := launch n l rounds k4 width threads reach w
  let cost := work n l rounds k4 width threads
  let P := fun i => ∃ ys g, Run L f ys g ∧ keep g ∧ cost g = i
  have existsP : ∃ i, P i := ⟨_,[],f,.nil _,kept,rfl⟩
  let Q := fun i => ∃ ys g, Run L f ys g ∧ keep g ∧ cost g = Nat.find existsP ∧ g.pending.length = i
  have existsQ : ∃ i, Q i := by
    obtain ⟨ys,g,rf,hg,hf⟩ := Nat.find_spec existsP
    exact ⟨_,ys,g,rf,hg,hf,rfl⟩
  obtain ⟨ys,g,rf,hg,hf,hp⟩ := Nat.find_spec existsQ
  refine ⟨ys,g,rf,hg,?_⟩
  intro d t kt st
  have rt := link rf (.cons st (.nil _))
  cases d with
  | agent a =>
    have small : cost t < cost g := dec (link run rf) st
    exact (Nat.find_min existsP (hf ▸ small : cost t < Nat.find existsP)) ⟨_,_,rt,kt,rfl⟩
  | delivery i =>
    cases st with
    | deliver pending _ _ _ _ _ _ =>
      refine Nat.find_min existsQ ?_ ⟨_,_,rt,kt,hf,rfl⟩
      rw [← hp,pending]
      simp only [List.length_append,List.length_cons]
      omega

theorem terminal_exists (run : Run (launch n l rounds k4 width threads reach w)
    ((launch n l rounds k4 width threads reach w).initial m) cs f) :
    ∃ ys g, Run (launch n l rounds k4 width threads reach w) f ys g ∧
      ∀ d t, ¬ step (launch n l rounds k4 width threads reach w) g d t := by
  obtain ⟨ys,g,run',_,done_⟩ := terminal_where (fun _ => True) trivial run
  exact ⟨ys,g,run',fun d t => done_ d t trivial⟩

#axiomsClean terminal_where
#print_trust_assumptions terminal_where
#axiomsClean role_of_pc
#print_trust_assumptions role_of_pc
#axiomsClean link
#print_trust_assumptions link
#axiomsClean terminal_exists
#print_trust_assumptions terminal_exists

end
end VeriTile.Bench.T03.RoundOrder.Grid
