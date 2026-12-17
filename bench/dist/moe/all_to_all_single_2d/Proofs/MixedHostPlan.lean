import bench.dist.moe.all_to_all_single_2d.Proofs.MixedHost

/-! #1472. Restore staging occurrences without changing the host proxy's
first barrier plan. A proxy segment absent from the projection has
empty read and write footprints. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (Call agentEvents)
open private hist_getElem?_append_cases hist_getElem?_append_left
  from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

private def Ignored (a : Agent) : Occurrence → Prop
  | .issued b e => b ≠ a ∧ e.actor ≠ a
  | .segment b r w => b = a → r = ∅ ∧ w = ∅
  | .delivered .. => True

/-- Any occurrence relevant to the guard has a corresponding position
in the projected history with exactly the same earlier proxy events. -/
private theorem locate {a : Agent} {h k : History} {i : Nat} {x : Occurrence}
    (rel : Preserves a h k) (seen : h[i]? = some x) :
    Ignored a x ∨ ∃ j, k[j]? = some x ∧
      agentEvents a (h.take i) = agentEvents a (k.take j) := by
  induction rel with
  | nil => simp at seen
  | @keep h k old y ih =>
    rcases hist_getElem?_append_cases seen with ⟨lt,prior⟩ | ⟨rfl,rfl⟩
    · rcases ih prior with skip | ⟨j,found,events⟩
      · exact .inl skip
      refine .inr ⟨j,hist_getElem?_append_left found,?_⟩
      rw [List.take_append_of_le_length lt.le,
        List.take_append_of_le_length (List.getElem?_eq_some_iff.mp found).1.le,events]
    · exact .inr ⟨k.length,by simp,by simpa using old.events⟩
  | deliver old b t u v ih =>
    rcases hist_getElem?_append_cases seen with ⟨lt,prior⟩ | ⟨rfl,rfl⟩
    · rcases ih prior with skip | ⟨j,found,events⟩
      · exact .inl skip
      refine .inr ⟨j,hist_getElem?_append_left found,?_⟩
      rw [List.take_append_of_le_length lt.le,
        List.take_append_of_le_length (List.getElem?_eq_some_iff.mp found).1.le,events]
    · exact .inl trivial
  | segment old b r w ok ih =>
    rcases hist_getElem?_append_cases seen with ⟨lt,prior⟩ | ⟨rfl,rfl⟩
    · rw [List.take_append_of_le_length lt.le]
      exact ih prior
    · exact .inl ok
  | issue old b e other actor ih =>
    rcases hist_getElem?_append_cases seen with ⟨lt,prior⟩ | ⟨rfl,rfl⟩
    · rw [List.take_append_of_le_length lt.le]
      exact ih prior
    · exact .inl ⟨other,actor⟩

/-- Both the actor restriction and the event-by-event guard before
the first arrival hold in the combined history. -/
theorem Preserves.plan {d : Call} {h k : History} {plan : List Event}
    (rel : Preserves d.proxy h k) (ok : d.RunsPlanFirst plan k) :
    d.RunsPlanFirst plan h := by
  constructor
  · intro i a e seen actor
    rcases locate rel seen with skip | ⟨j,found,_⟩
    · exact (skip.2 actor).elim
    · exact ok.1 j a e found actor
  · intro i x seen proxy bound
    rcases locate rel seen with skip | ⟨j,found,events⟩
    · cases x with
      | issued b e => exact (skip.1 (Option.some.inj proxy)).elim
      | segment b r w => exact skip (Option.some.inj proxy)
      | delivered => trivial
    · rw [events] at bound ⊢
      exact ok.2 j x found proxy bound

#axiomsClean locate
/--
info: Trust assumptions used by locate:
  none
-/
#guard_msgs in
#print_trust_assumptions locate

#axiomsClean Preserves.plan
/--
info: Trust assumptions used by Preserves.plan:
  none
-/
#guard_msgs in
#print_trust_assumptions Preserves.plan

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
