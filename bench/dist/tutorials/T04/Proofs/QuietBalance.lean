import bench.dist.tutorials.T04.Proofs.Completed

namespace VeriTile.Bench.T04.QuietBalance
open VeriTile.Triton VeriTile.Dist SignalBeforeDelivery
open private code append from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
open private position programEvents Position everyValues Values.tickets packet parts from bench.dist.tutorials.T04.Proofs.Completed

private def putIssued (x : Emission) : Bool := match x.event with
  | .initiate _ => Bool.true
  | _ => Bool.false

private def Accounts (d : Bool) (w : CellWrites) (m : Machine) : Prop :=
  Counter.value (launch d w).initialCount m.trace (.delivered writer) + m.pending.length =
    (programEvents m.history writer).countP putIssued

private theorem issueAccounts {d w m a x mem os v}
    (before : Accounts d w m) (member : x ∈ code d a)
    (fire_ : Fire (launch d w) m x mem os v) :
    Accounts d w ⟨mem,m.history ++ [.issued a x],os⟩ := by
  unfold Accounts at before ⊢
  by_cases wr : a = writer
  · subst a
    have possible : x = arrive ∨ x = atPhase 1 ∨ x = issue (dataPut d) ∨
        x = issue headerPut ∨ x = fence ∨ x = atPhase 2 ∨ x = notify := by
      cases d <;> simp [code] at member ⊢ <;> tauto
    rcases possible with rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals (cases fire_; simp_all [Counter.value, Machine.trace,programEvents, List.foldl_append,
      Occurrence.event?, putIssued, arrive, phase, atPhase, issue, fence, notify, Event.bump?, List.countP_append] <;> omega)
  · have only : x = poll := by
      by_cases rd : a = reader <;> simp_all [code]
    subst x
    cases fire_
    simp_all [Counter.value, Machine.trace,programEvents,List.foldl_append,
      Occurrence.event?,poll,Event.bump?]

private theorem stepAccounts {d w init cs s f ch}
    (past : Run (launch d w) ((launch d w).initial init) cs s)
    (before : Accounts d w s.toMachine) (one : step (launch d w) s ch f) : Accounts d w f.toMachine := by
  cases one with
  | segment => simpa [Accounts,programEvents,Machine.trace,Occurrence.event?] using before
  | @fire a x xs k end_ vs atPC owned group =>
    have pos := position past a; rw [atPC] at pos
    obtain ⟨n,y,index,rfl,rfl,_,_⟩ := pos
    cases group with
    | cons _ _ _ fire_ rest => cases rest; exact issueAccounts before (List.mem_of_getElem? index) fire_
  | @deliver pre post o b old queue bound _ _ _ _ _ =>
    obtain ⟨h,ht,_⟩ := Values.tickets (everyValues past) o (by simp [queue])
    rw [ht,(parts d h).2.2.1] at bound; cases bound
    unfold Accounts at before ⊢
    simpa [Counter.value,Machine.trace,programEvents,List.foldl_append,Occurrence.event?,Event.bump?,ht,
      (parts d h).2.2.1,SignalOp.apply,queue,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using before

private theorem runAccounts {d w init cs f} (run : Run (launch d w) ((launch d w).initial init) cs f) : Accounts d w f.toMachine := by
  have go {s t : Config Nat} {pre todo} (past : Run (launch d w) ((launch d w).initial init) pre s)
      (rest : Run (launch d w) s todo t) (ok : Accounts d w s.toMachine) : Accounts d w t.toMachine := by
    induction rest generalizing pre with
    | nil => exact ok
    | cons step _ ih => exact ih (append past (.cons step (.nil _))) (stepAccounts past ok step)
  exact go (.nil _) run (by rfl)

/-- On the two-CTA dispatch/combine route, the signed issuer quiet counts every
issued packet exactly once. At a prefix where it fires, the engine queue is empty. -/
theorem no_pending {d w init cs s lane mem os v}
    (run : Run (launch d w) ((launch d w).initial init) cs s)
    (quiet_ : Fire (launch d w) s.toMachine
      ⟨lane,.wait (.delivered writer) .ge (if d then 2 else 1) (.shmem .acquire),.noValue⟩ mem os v) : s.pending = [] := by
  have count := runAccounts run
  unfold Accounts at count
  have pos := position run writer
  have le : (programEvents s.history writer).countP putIssued ≤ (code d writer).countP putIssued := by
    have pref (n : Nat) : ((code d writer).take n).countP putIssued ≤ (code d writer).countP putIssued := by
      conv_rhs => rw [← List.take_append_drop n (code d writer),List.countP_append]
      omega
    cases h : s.pc writer with
    | none => rw [show programEvents s.history writer = code d writer by simpa [h,Position] using pos]
    | some c => cases c with
      | ready n =>
        rw [h] at pos
        obtain ⟨_,seen⟩ := pos
        rw [seen]; exact pref n
      | waiting x xs k =>
        rw [h] at pos
        obtain ⟨n,_,_,_,_,_,seen⟩ := pos
        rw [seen];exact pref n
  have cap : (code d writer).countP putIssued = if d then 2 else 1 := by cases d <;> rfl
  rw [cap] at le
  cases quiet_ with
  | wait _ _ _ _ _ old read enabled =>
    change some (Counter.value _ _ _) = some old at read
    have e := Option.some.inj read
    change (if d then 2 else 1) ≤ old at enabled
    apply List.length_eq_zero_iff.mp
    omega

#axiomsClean no_pending
#print_trust_assumptions no_pending

end VeriTile.Bench.T04.QuietBalance
