import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFault
import bench.dist.moe.all_to_all_single_2d.Proofs.StageCopyOrder

/-! #1472. The sender acquire and input staging in the combined D1 launch
are forced by the local programs, even on incomplete runs. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open Staging (book)
open private issued_history after_append from bench.dist.moe.all_to_all_single_2d.Proofs.StageCopyOrder

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC}

/-- The sender has to fire its own acquire before it can run its grid
continuation. This is an order fact even with an arbitrary initial marker. -/
theorem sender_before
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s pid : Fin p.W} {t : Transfer} {issue : Nat}
    (seen : f.history[issue]? = some (.issued (sendAgentOf s pid)
      ⟨sendAgentOf s pid, .initiate t, .noValue⟩)) :
    ∃ acq, acq < issue ∧ f.history[acq]? = some (.issued (sendAgentOf s pid)
      ⟨sendAgentOf s pid, (book s).acquire, .noValue⟩) := by
  let a := sendAgentOf s pid
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  let e : Emission := ⟨a, (book s).acquire, .noValue⟩
  let wait := Occurrence.issued a e
  let put := fun t => Occurrence.issued a ⟨a, .initiate t, .noValue⟩
  let entry := fun (u : Config PC) => u.pc a = none ∨ u.pc a = some (.ready .copyAcquire) ∨
    ∃ k, u.pc a = some (.waiting e [] k)
  let inv := fun (u : Config PC) =>
    (wait ∉ u.history → entry u) ∧
    ∀ t (j : Nat), u.history[j]? = some (put t) → ∃ i, i < j ∧ u.history[i]? = some wait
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
            simp only [Function.update_self, l, a, Combined.launch, decode_none (roleOf_send s pid),
              prepend, roleOf_send]
            rfl
          · cases h
        · rw [Function.update_of_ne eq]
          exact old.1 no
      | @fire b h tail k final values atPC _ events =>
        refine ⟨_, issued_history events, fun no => ?_⟩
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
  have start : inv (l.initial init) := by
    refine ⟨fun _ => ?_, by simp [Launch.initial]⟩
    unfold entry
    simp only [Launch.initial, l, Combined.launch, decode_none (roleOf_send s pid),
      prepend, a, roleOf_send]
    cases (Grid.launch p sms w).start (sendAgentOf s pid) <;> simp
  exact (go run start).2 _ _ seen

/-- The first step of the copy agent must run its D1:177 segment.
Other agents and deliveries cannot issue an event for this program. -/
theorem copy_before
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s : Fin p.W} {rel : Nat}
    (seen : f.history[rel]? = some (.issued (copyAgentOf s)
      ⟨copyAgentOf s, (book s).release, .noValue⟩)) :
    ∃ stage, stage < rel ∧ f.history[stage]? =
      some (.segment (copyAgentOf s) (p.stageSendReads s "input_tensor") (p.stageSendWrites s)) := by
  let l := Combined.launch p rows cols (Grid.launch p sms w)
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
            simp only [l, Combined.launch, decode_none role, prepend, role]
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
  exact go run (by simp [a, Launch.initial, Combined.copy_start]) (Nat.zero_le _) seen

/-- A rank's only possible staging write is its first segment. The
segment at retirement is idle, even if the rank staged zero cells. -/
theorem copy_once
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    (r : Fin p.W) {i j : Nat} (lt : i < j) {rd wr rd' wr' : Set Addr}
    (hi : f.history[i]? = some (.segment (copyAgentOf r) rd wr))
    (hj : f.history[j]? = some (.segment (copyAgentOf r) rd' wr'))
    (live : wr'.Nonempty) : False := by
  let a := copyAgentOf r
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  let first := Occurrence.segment a rd wr
  let last := Occurrence.segment a rd' wr'
  let phase := fun (u : Config PC) =>
    (u.pc a = some (.ready .done) ∧ first ∉ u.history) ∨
    u.pc a = some (.waiting ⟨a,(book r).release,.noValue⟩ [] (fun _ => .copyAcquire)) ∨
    u.pc a = some (.ready .copyAcquire) ∨ u.pc a = none
  let inv := fun (u : Config PC) => phase u ∧
    (u.history[i]? = some first → u.history[j]? = some last → False)
  have advance {u v : Config PC} {c} (old : inv u) (st : step l u c v) : inv v := by
    have keep {z : Config PC} {xs : History} (pc : z.pc a = u.pc a)
        (append : z.history = u.history ++ xs) (no : first ∉ xs) : phase z := by
      simpa [phase,pc,append,no] using old.1
    have suffix : ∃ xs, v.history = u.history ++ xs ∧ phase v ∧
        (last ∈ xs → first ∉ u.history ∧ xs.length = 1) := by
      cases st with
      | @segment b q seg mem ready code =>
        refine ⟨[.segment b (seg.reads u.mem) (seg.writes u.mem)], rfl, ?_⟩
        by_cases eq : a = b
        · subst eq
          rcases old.1 with ⟨pc,no⟩ | pc | pc | pc <;> rw [ready] at pc
          · cases pc
            refine ⟨.inr (.inl ?_), fun _ => ⟨no,rfl⟩⟩
            simp only [Function.update_self,l,a,Combined.launch,decode_none (roleOf_copy r),
              prepend,roleOf_copy]
            rfl
          · cases pc
          · cases pc
            refine ⟨.inr (.inr (.inr ?_)), ?_⟩
            · simp only [Function.update_self,l,a,Combined.launch,decode_none (roleOf_copy r),
                roleOf_copy]
              rfl
            · intro hit
              have write := (Occurrence.segment.inj (List.mem_singleton.mp hit)).2.2
              rw [write,code] at live
              simp only [l,a,Combined.launch,decode_none (roleOf_copy r),prepend,roleOf_copy,
                Grid.launch,Grid.withRoutes,Grid.program,launch_program_copy] at live
              exact (Set.not_nonempty_empty live).elim
          · cases pc
        · exact ⟨keep (Function.update_of_ne eq _ _) rfl (by simp [first,eq]),
            by simp [last,eq]⟩
      | @fire b h tail k final values ready _ events =>
        refine ⟨_, issued_history events, ?_, by simp [last]⟩
        by_cases eq : a = b
        · subst eq
          rcases old.1 with ⟨pc,_⟩ | pc | pc | pc <;> rw [ready] at pc
          · cases pc
          · cases pc
            exact .inr (.inr (.inl (Function.update_self ..)))
          · cases pc
          · cases pc
        · exact keep (Function.update_of_ne eq _ _) (issued_history events) (by simp [first])
      | @deliver _ _ o _ _ _ _ _ _ _ _ _ =>
        exact ⟨[.delivered o.owner o.transfer o.start], rfl,
          keep rfl rfl (by simp [first]), by simp [last]⟩
    obtain ⟨xs,hist,phase',once⟩ := suffix
    refine ⟨phase',?_⟩
    intro one two
    rw [hist] at one two
    by_cases before : j < u.history.length
    · rw [List.getElem?_append_left before] at two
      rw [List.getElem?_append_left (lt.trans before)] at one
      exact old.2 one two
    · have bound := (List.getElem?_eq_some_iff.mp two).1
      rw [List.length_append] at bound
      rw [List.getElem?_append_right (Nat.le_of_not_lt before)] at two
      obtain ⟨absent,len⟩ := once (List.mem_of_getElem? two)
      rw [List.getElem?_append_left (by omega : i < u.history.length)] at one
      exact absent (List.mem_of_getElem? one)
  have go {u v : Config PC} {ys} (part : Run l u ys v) : inv u → inv v := by
    induction part with
    | nil => exact id
    | cons st _ ih => exact fun h => ih (advance h st)
  have start : inv (l.initial init) := by
    simp [inv,phase,l,a,Launch.initial,Combined.copy_start]
  exact (go run start).2 hi hj

#axiomsClean sender_before
/--
info: Trust assumptions used by sender_before:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_before

#axiomsClean copy_before
/--
info: Trust assumptions used by copy_before:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_before

#axiomsClean copy_once
/--
info: Trust assumptions used by copy_once:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_once

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
