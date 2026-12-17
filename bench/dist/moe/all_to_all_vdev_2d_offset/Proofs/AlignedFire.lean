import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedStoreRun

/-! D2 (#1530). Fire a prepared singleton on the signed machine and
track the first CTA barrier counter across a segment and its event.
The event must already be enabled. This gives no progress assumption. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedFire
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open AlignedLaunch (cta lane)

/-- Turn a singleton Fire into a scheduler choice, leaving every other
lane's program counter unchanged. -/
theorem one {l : Launch Cursor} {s : Config Cursor} {k : List (Option MemCell) → Cursor}
    {t : Nat} {e : Emission} {m : DistState} {v : Option MemCell}
    (ready : s.pc (lane t) = some (.waiting e [] k)) (actor : e.actor = lane t)
    (empty : s.pending = []) (clear : ∀ q, ¬ InFlight s.trace q)
    (access : e.event.AccessibleBy l.symm e.actor)
    (fire : Fire l s.toMachine e m s.pending v) :
    ∃ f, step l s (.agent (lane t)) f ∧
      f.history = s.history ++ [.issued (lane t) e] ∧
      f.pending = [] ∧ f.pc (lane t) = some (.ready (k [v])) ∧ f.mem = m ∧
      ∀ i, i ≠ t → f.pc (lane i) = s.pc (lane i) := by
  have group : FireGroup l (lane t) s.toMachine [e]
      ⟨m, s.history ++ [.issued (lane t) e], s.pending⟩ [v] :=
    .cons access (fun _ p _ _ => clear p) (by simp [PendingFence, empty]) fire (.nil _)
  have owned : ∀ x ∈ [e], x.actor.within (lane t) := by
    intro x hx
    obtain rfl := List.mem_singleton.mp hx
    exact actor
  refine ⟨_, step.fire ready owned group, rfl, empty, Function.update_self .., rfl, ?_⟩
  intro i ne
  exact Function.update_of_ne (show lane i ≠ lane t by simp [lane, ne]) _ _

/-- The transfer conditions for firing and the number of arrivals
recorded on the first barrier of the scan. -/
def Clean (l : Launch Cursor) (s : Config Cursor) (j : Nat) : Prop :=
  s.pending = [] ∧ (∀ q, ¬ InFlight s.trace q) ∧
    Counter.value l.initialCount s.trace (.phase cta 0) = j

/-- Only the designated CTA arrival advances the counter. -/
inductive Allowed : Event → Nat → Nat → Prop where
  | access {k q m j} : Allowed (.access k q m) j j
  | wait {c cmp n m j} : Allowed (.wait c cmp n m) j j
  | arrive {j} : Allowed (AlignedArrival.arrival cta).head.event j (j + 1)

/-- A segment contributes no trace event. The following access, wait
or arrival cannot create a transfer or complete an existing one. -/
theorem advance {l : Launch Cursor} {s f : Config Cursor} {j j' t : Nat}
    {e : Emission} {rs ws : Set Addr} (h : Clean l s j)
    (hist : f.history = s.history ++ [.segment (lane t) rs ws, .issued (lane t) e])
    (empty : f.pending = []) (ev : Allowed e.event j j') : Clean l f j' := by
  have tr : f.trace = s.trace ++ [(e.actor, e.event)] := by
    simp [Machine.trace, hist, Occurrence.event?]
  refine ⟨empty, ?_, ?_⟩
  · rintro q ⟨transfer, pending, dst⟩
    apply h.2.1 q
    refine ⟨transfer, ?_, dst⟩
    rw [tr] at pending
    generalize e.event = action at ev pending
    cases ev <;> simpa [Transfer.pending, AlignedArrival.arrival, SiteEvent.event] using pending
  · rw [tr]
    have count := h.2.2
    generalize e.event = action at ev ⊢
    cases ev <;> simp [Counter.value, AlignedArrival.arrival, SiteEvent.event, Event.bump?,
      SignalOp.apply] at count ⊢ <;> exact count

#axiomsClean one
/--
info: Trust assumptions used by one:
  none
-/
#guard_msgs in
#print_trust_assumptions one

#axiomsClean advance
/--
info: Trust assumptions used by advance:
  none
-/
#guard_msgs in
#print_trust_assumptions advance

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedFire
