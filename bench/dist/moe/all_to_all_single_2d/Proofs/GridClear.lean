import bench.dist.moe.all_to_all_single_2d.Proofs.Grid

/-! D1 (#1472). Relate the scheduler's outstanding queue to the event
trace seen by segment and issue checks. Count repeated descriptors
separately, including occurrences from distinct physical issuers. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall

private def Balanced (t : Transfer) (m : Machine) : Prop :=
  m.trace.countP (fun x => x.2 = .initiate t) =
    m.trace.countP (fun x => x.2 = .complete t) + m.pending.countP (fun o => o.transfer = t)

private theorem trace_balance {P} {l : Launch P} {init : DistState} {cs : Schedule} {f : Config P}
    (run : Run l (l.initial init) cs f) (t : Transfer) : Balanced t f.toMachine := by
  have group {a m xs z vs} (fire : FireGroup l a m xs z vs) : Balanced t m → Balanced t z := by
    induction fire with
    | nil => exact id
    | cons _ _ _ action _ ih =>
      intro prev
      apply ih
      cases action <;>
        simp [Balanced, Machine.trace, Occurrence.event?, List.countP_append,
          List.countP_cons, Nat.add_assoc, Nat.add_comm] at prev ⊢ <;> exact prev
  have go {u v ys} (steps : Run l u ys v) : Balanced t u.toMachine → Balanced t v.toMachine := by
    induction steps with
    | nil => exact id
    | cons st _ ih =>
      intro prev
      apply ih
      cases st with
      | segment => simpa [Balanced, Machine.trace, Occurrence.event?] using prev
      | fire _ _ events => exact group events prev
      | deliver pending _ _ _ _ _ _ =>
        simp [Balanced, Machine.trace, Occurrence.event?, List.countP_append,
          List.countP_cons, pending] at prev ⊢
        split_ifs at prev ⊢ <;> omega
  exact go run (by simp [Balanced, Launch.initial, Machine.trace])

/-- No trace-level in-flight destination remains after the queue drains,
even when the barrier and copy PCs have yet to execute. -/
theorem clear_of_empty {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
    {cs : Schedule} {f : Config PC}
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (empty : f.pending = []) (q : Addr) : ¬ InFlight f.trace q := by
  rintro ⟨t, outstanding, _⟩
  have counts := trace_balance run t
  unfold Balanced at counts
  rw [empty, List.countP_nil, Nat.add_zero] at counts
  unfold Transfer.pending at outstanding
  omega

#axiomsClean trace_balance
/--
info: Trust assumptions used by trace_balance:
  none
-/
#guard_msgs in
#print_trust_assumptions trace_balance

#axiomsClean clear_of_empty
/--
info: Trust assumptions used by clear_of_empty:
  none
-/
#guard_msgs in
#print_trust_assumptions clear_of_empty

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
