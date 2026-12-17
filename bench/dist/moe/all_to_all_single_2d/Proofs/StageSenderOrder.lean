import bench.dist.moe.all_to_all_single_2d.Proofs.StageExecution

/-! D1 #1472. Arbitrary interleavings preserve the sender's staging
acquire before its first and all subsequent initiations. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist Layout SingleCall
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites} {m : DistState}
  {cs : Schedule} {f : Config PC}

/-- The sender has to fire its own acquire before it can run its grid
continuation. This is an order fact even with an arbitrary initial marker. -/
theorem staged_sender_before
    (run : Run (prepend p (Grid.launch p sms w)) ((prepend p (Grid.launch p sms w)).initial m) cs f)
    {s pid : Fin p.W} {t : Transfer} {issue : Nat}
    (seen : f.history[issue]? = some (.issued (sendAgentOf s pid)
      ⟨sendAgentOf s pid, .initiate t, .noValue⟩)) :
    ∃ acq, acq < issue ∧ f.history[acq]? = some (.issued (sendAgentOf s pid)
      ⟨sendAgentOf s pid, (book s).acquire, .noValue⟩) := by
  let a := sendAgentOf s pid
  let l := prepend p (Grid.launch p sms w)
  let e : Emission := ⟨a, (book s).acquire, .noValue⟩
  let wait := Occurrence.issued a e
  let put := fun t => Occurrence.issued a ⟨a, .initiate t, .noValue⟩
  let entry := fun (u : Config PC) => u.pc a = none ∨ u.pc a = some (.ready .copyAcquire) ∨
    ∃ k, u.pc a = some (.waiting e [] k)
  let inv := fun (u : Config PC) =>
    (wait ∉ u.history → entry u) ∧
    ∀ t (j : Nat), u.history[j]? = some (put t) → ∃ i, i < j ∧ u.history[i]? = some wait
  have fired {b : Agent} {u z : Machine} {xs vs} (g : FireGroup l b u xs z vs) :
      z.history = u.history ++ xs.map (Occurrence.issued b) := by
    induction g with
    | nil => simp
    | cons _ _ _ _ _ ih => rw [ih]; simp
  have advance {u v : Config PC} {c} (old : inv u) (st : step l u c v) : inv v := by
    have suffix : ∃ xs, v.history = u.history ++ xs ∧
        (wait ∉ u.history → (∀ t, put t ∉ xs) ∧ (wait ∈ xs ∨ entry v)) := by
      cases st with
      | @segment b pc seg mem atPC _ _ _ _ =>
        refine ⟨[.segment b (seg.reads u.mem) (seg.writes u.mem)], rfl, fun no =>
          ⟨by simp [put], .inr ?_⟩⟩
        unfold entry
        dsimp only
        by_cases eq : a = b
        · subst eq
          rcases old.1 no with h | h | ⟨k,h⟩ <;> rw [atPC] at h
          · cases h
          · cases h
            refine .inr (.inr ⟨fun _ => ((Grid.launch p sms w).start a).getD .done, ?_⟩)
            simp only [Function.update_self, l, a, prepend, roleOf_send]
            rfl
          · cases h
        · rw [Function.update_of_ne eq]
          exact old.1 no
      | @fire b h tail k final values atPC _ events =>
        refine ⟨_, fired events, fun no => ?_⟩
        by_cases eq : a = b
        · subst eq
          rcases old.1 no with h' | h' | ⟨k',h'⟩ <;> rw [atPC] at h'
          · cases h'
          · cases h'
          · cases h'
            exact ⟨by simp [put, e, CurrentStreamOrder.Bookkeeping.acquire], .inl (by simp [wait])⟩
        · refine ⟨?_, .inr ?_⟩
          · intro t hit
            obtain ⟨x,_,hx⟩ := List.mem_map.mp hit
            exact eq (Occurrence.issued.inj hx).1.symm
          · unfold entry
            dsimp only
            rw [Function.update_of_ne eq]
            exact old.1 no
      | @deliver _ _ o _ _ _ _ _ _ _ _ _ =>
        exact ⟨[.delivered o.owner o.transfer o.start], rfl, fun no =>
          ⟨by simp [put], .inr (old.1 no)⟩⟩
    obtain ⟨xs, hist, fresh⟩ := suffix
    refine ⟨?_, ?_⟩
    · intro no
      rw [hist, List.mem_append] at no
      exact (fresh (fun h => no (.inl h))).2.resolve_left (fun h => no (.inr h))
    · intro t j hit
      rw [hist] at hit ⊢
      by_cases lt : j < u.history.length
      · rw [List.getElem?_append_left lt] at hit
        obtain ⟨i,ij,h⟩ := old.2 _ _ hit
        exact ⟨i,ij,by rw [List.getElem?_append_left (ij.trans lt), h]⟩
      · have le := Nat.le_of_not_lt lt
        rw [List.getElem?_append_right le] at hit
        have haveWait : wait ∈ u.history := by
          by_contra no
          exact (fresh no).1 t (List.mem_of_getElem? hit)
        obtain ⟨i,h⟩ := List.mem_iff_getElem?.mp haveWait
        have before := (List.getElem?_eq_some_iff.mp h).1
        exact ⟨i,lt_of_lt_of_le before le,by rw [List.getElem?_append_left before,h]⟩
  have go {u v : Config PC} {ys} (r : Run l u ys v) : inv u → inv v := by
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun h => ih (advance h st)
  have start : inv (l.initial m) := by
    refine ⟨fun _ => ?_, by simp [Launch.initial]⟩
    unfold entry
    simp only [Launch.initial, l, prepend, a, roleOf_send]
    cases (Grid.launch p sms w).start (sendAgentOf s pid) <;> simp
  exact (go run start).2 _ _ seen

#axiomsClean staged_sender_before
/--
info: Trust assumptions used by staged_sender_before:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_sender_before

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
