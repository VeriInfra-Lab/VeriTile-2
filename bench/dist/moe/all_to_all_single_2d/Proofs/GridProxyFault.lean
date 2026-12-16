import bench.dist.moe.all_to_all_single_2d.Proofs.GridHandoff
import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyPlan

/-! D1 (#1472). A disabled mid or trailing proxy is blocked on its
pending-fence guard or on an unsatisfied wait with a readable counter.
The proof does not require that the delivery engine has drained. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open HostBarrier (midBook)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem wait_blocked {l : Launch PC} {a : Agent} {k c cmp n m actual}
    (pc : f.pc a = some (.waiting ⟨a, .wait c cmp n m, .noValue⟩ [] k))
    (own : ∀ x ∈ ([⟨a, .wait c cmp n m, .noValue⟩] : List Emission), x.actor.within a)
    (empty : (Event.wait c cmp n m).accesses = [])
    (read : f.count? l.initialCount c = some actual)
    (disabled : ¬ ∃ next, step l f (.agent a) next) :
    BlockedGroup l a f.toMachine [⟨a, .wait c cmp n m, .noValue⟩] := by
  have access : (Event.wait c cmp n m).AccessibleBy l.symm a := by
    intro _ _ _ hit
    rw [empty] at hit
    contradiction
  have free : ∀ i q mode, (i,q,mode) ∈ (Event.wait c cmp n m).accesses → ¬ InFlight f.trace q := by
    simp [empty]
  refine ⟨[], _, [], _, [], rfl, .nil _, access, free, ?_⟩
  by_cases pending : PendingFence f.toMachine ⟨a, .wait c cmp n m, .noValue⟩
  · exact .inl pending
  refine .inr ⟨c, cmp, n, m, actual, rfl, rfl, read, ?_⟩
  intro enabled
  exact disabled ⟨_, step.fire pc own
    (.cons access free pending (.wait a c cmp n m actual read enabled) (.nil _))⟩

private theorem bump_blocked {l : Launch PC} {a : Agent} {k b old}
    (pc : f.pc a = some (.waiting ⟨a, .bump b, .noValue⟩ [] k))
    (own : ∀ x ∈ ([⟨a, .bump b, .noValue⟩] : List Emission), x.actor.within a)
    (access : (Event.bump b).AccessibleBy l.symm a)
    (free : ∀ i q mode, (i,q,mode) ∈ (Event.bump b).accesses → ¬ InFlight f.trace q)
    (read : f.count? l.initialCount b.counter = some old)
    (disabled : ¬ ∃ next, step l f (.agent a) next) :
    BlockedGroup l a f.toMachine [⟨a, .bump b, .noValue⟩] := by
  refine ⟨[], _, [], _, [], rfl, .nil _, access, free, .inl ?_⟩
  by_contra pending
  exact disabled ⟨_, step.fire pc own
    (.cons access free pending (.bump a b old (fun _ => read)) (.nil _))⟩

/-- A proxy at a ready cursor can always take its empty segment.
At a disabled waiting cursor the entire singleton group is well formed
and blocked. The marker read is valid independently of the queue length. -/
theorem observer_not_faulty
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (trail : Bool) (r : Fin p.W) (cur : Cursor PC)
    (pc : f.pc (observer trail r) = some cur)
    (disabled : ¬ ∃ next, step (launch p sms w) f (.agent (observer trail r)) next) :
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within (observer trail r)) ∧
        BlockedGroup (launch p sms w) (observer trail r) f.toMachine (h :: t) := by
  obtain ⟨startAt, prog, noPut⟩ := observer_plan p sms w trail r
  cases cur with
  | ready n =>
    exact disabled ⟨_, step.segment (seg := idleSeg (observer trail r)) (mem := f.mem)
      pc (by rw [prog]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
  | waiting h t k =>
    obtain ⟨actor, data, rfl, hit, _⟩ := (proxy_state run startAt prog noPut).waiting h t k pc
    obtain ⟨a, e, v⟩ := h
    change a = observer trail r at actor
    change v = .noValue at data
    subst a v
    let a := observer trail r
    have own : ∀ x ∈ ([⟨a, e, .noValue⟩] : List Emission), x.actor.within a := by
      intro x hx
      obtain rfl := List.mem_singleton.mp hx
      cases trail <;> rfl
    refine ⟨own, ?_⟩
    have mem : e ∈ eventsOf trail p.W sms r := List.mem_of_getElem? hit
    rcases List.mem_append.mp mem with early | late
    · rcases List.mem_append.mp early with wait | arrive
      · obtain ⟨s, pid, rfl⟩ := obligation_issuer wait
        exact wait_blocked pc own rfl
          (actual := Counter.value (launch p sms w).initialCount f.trace
            (.delivered (HostBarrier.sendAgent s pid))) rfl disabled
      · obtain rfl := List.mem_singleton.mp arrive
        have empty : (arrival trail).accesses = [] := by cases trail <;> rfl
        unfold arrival at empty
        exact bump_blocked pc own
          (fun _ _ _ hit => by rw [empty] at hit; contradiction)
          (fun _ _ _ hit => by rw [empty] at hit; contradiction)
          (old := Counter.value (launch p sms w).initialCount f.trace (meeting trail))
          (by cases trail <;> rfl) disabled
    · rcases List.mem_cons.mp late with rfl | release
      · exact wait_blocked pc own (by cases trail <;> rfl)
          (actual := Counter.value (launch p sms w).initialCount f.trace (meeting trail))
          (by cases trail <;> rfl) disabled
      · cases trail
        · obtain rfl := List.mem_singleton.mp release
          refine bump_blocked pc own ?_ ?_ (marker_value run fresh r) disabled
          · intro i q mode h
            simp [midBook, Event.accesses, Bump.accesses] at h
            obtain ⟨_, rfl, _⟩ := h
            exact ⟨trivial, Or.inl rfl⟩
          · intro i q mode h
            simp [midBook, Event.accesses, Bump.accesses] at h
            obtain ⟨_, rfl, _⟩ := h
            exact marker_clear run r
        · simp at release

#axiomsClean wait_blocked
/--
info: Trust assumptions used by wait_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions wait_blocked

#axiomsClean bump_blocked
/--
info: Trust assumptions used by bump_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions bump_blocked

#axiomsClean observer_not_faulty
/--
info: Trust assumptions used by observer_not_faulty:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_not_faulty

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
