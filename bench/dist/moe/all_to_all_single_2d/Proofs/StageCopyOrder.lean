import bench.dist.moe.all_to_all_single_2d.Proofs.StageExecution

/-! D1 #1472. In any finite interleaving the rank's first copy segment
precedes its staging release. No assumptions on the marker's value or
on the progress of other ranks are needed. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites} {m : DistState}
  {cs : Schedule} {f : Config PC}

private theorem issued_history {l : Launch PC} {a : Agent} {u v : Machine} {es vs}
    (g : FireGroup l a u es v vs) :
    v.history = u.history ++ es.map (Occurrence.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp

private theorem after_append {h xs tail : History} {i : Nat} {e : Occurrence}
    (le : h.length ≤ i) (hit : (h ++ xs ++ tail)[i]? = some e) (absent : e ∉ xs) :
    (h ++ xs).length ≤ i := by
  by_contra! lt
  rw [List.getElem?_append_left lt, List.getElem?_append_right le] at hit
  exact absent (List.mem_of_getElem? hit)

/-- The first step of the copy agent must run its D1:177 segment.
Other agents and deliveries cannot issue an event for this program. -/
theorem staged_copy_before
    (run : Run (prepend p (Grid.launch p sms w))
      ((prepend p (Grid.launch p sms w)).initial m) cs f)
    {s : Fin p.W} {rel : Nat}
    (seen : f.history[rel]? = some (.issued (copyAgentOf s)
      ⟨copyAgentOf s, (book s).release, .noValue⟩)) :
    ∃ stage, stage < rel ∧ f.history[stage]? =
      some (.segment (copyAgentOf s) (p.stageSendReads s "input_tensor") (p.stageSendWrites s)) := by
  let l := prepend p (Grid.launch p sms w)
  let a := copyAgentOf s
  let release := Occurrence.issued a ⟨a, (book s).release, .noValue⟩
  let copy := Occurrence.segment a (p.stageSendReads s "input_tensor") (p.stageSendWrites s)
  have go {u v : Config PC} {xs : Schedule} (part : Run l u xs v)
      (pc : u.pc a = some (.ready .done)) (le : u.history.length ≤ rel)
      (hit : v.history[rel]? = some release) :
      ∃ j, j < rel ∧ v.history[j]? = some copy := by
    induction part with
    | nil => exact (Nat.not_lt_of_le le (List.getElem?_eq_some_iff.mp hit).1).elim
    | @cons u mid v c xs first rest ih =>
      obtain ⟨tail,eq⟩ := rest.history_ext
      have later : (mid.history ++ tail)[rel]? = some release := by rw [← eq]; exact hit
      cases first with
      | @segment b q seg mem ready code =>
        have bound := after_append le later (by simp [release])
        by_cases same : a = b
        · subst same
          rw [pc] at ready
          cases ready
          have role : roleOf p.W a = some (.copy s) := roleOf_copy s
          have stage : seg = p.stageSendSeg s "input_tensor" := by
            rw [code]
            simp only [l, prepend, role]
          subst stage
          refine ⟨u.history.length, ?_, ?_⟩
          · simpa using bound
          · rw [eq]
            change (u.history ++ [copy] ++ tail)[u.history.length]? = some copy
            simp
        · exact ih ((Function.update_of_ne same _ _).trans pc) bound hit
      | @fire b h t k final vs ready _ group =>
        have ne : a ≠ b := by
          rintro rfl
          rw [pc] at ready
          cases ready
        change (final.history ++ tail)[rel]? = some release at later
        rw [issued_history group] at later
        apply ih ((Function.update_of_ne ne _ _).trans pc) _ hit
        change final.history.length ≤ rel
        rw [issued_history group]
        exact after_append le later (by simp [release, ne, ne.symm])
      | deliver => exact ih pc (after_append le later (by simp [release])) hit
  exact go run (copy_initial p sms w m s) (Nat.zero_le _) seen

#axiomsClean issued_history
/--
info: Trust assumptions used by issued_history:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_history

#axiomsClean after_append
/--
info: Trust assumptions used by after_append:
  none
-/
#guard_msgs in
#print_trust_assumptions after_append

#axiomsClean staged_copy_before
/--
info: Trust assumptions used by staged_copy_before:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_copy_before

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
