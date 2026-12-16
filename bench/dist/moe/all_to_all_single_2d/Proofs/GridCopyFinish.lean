import bench.dist.moe.all_to_all_single_2d.Proofs.GridClear
import bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
import bench.dist.moe.all_to_all_single_2d.Proofs.GridSentStable

/-! D1 (#1472). After the senders retire, the engine drains and all
mid-stream markers are released, schedule the unfinished copies. The
real acquire uses the released value. This proves progress, not a claim
about the values copied to the output buffer. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (midBook midMarker)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- In every prefix a copy is about to execute the empty segment, waiting
on the stream marker, about to copy, or already retired. -/
theorem copy_cursor
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (r : Fin p.W) :
    ∃ n ≤ 3, f.pc (copyAgentOf r) = copyCursor r n := by
  let ok := fun (u : Config PC) => ∃ n ≤ 3, u.pc (copyAgentOf r) = copyCursor r n
  have go {u v ys} (steps : Run (launch p sms w) u ys v) : ok u → ok v := by
    induction steps with
    | nil => exact id
    | cons st _ ih =>
      rintro ⟨n, hn, pos⟩
      apply ih
      cases st with
      | @segment a pc seg mem atPC =>
        by_cases eq : copyAgentOf r = a
        · subst eq
          rw [pos] at atPC
          rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
            simp [copyCursor] at atPC
          · subst pc
            refine ⟨1, by decide, ?_⟩
            simp only [Function.update_self, launch, withRoutes, program, roleOf_copy, launch_program_copy]
            rfl
          · subst pc
            refine ⟨3, by decide, ?_⟩
            simp only [Function.update_self, launch, withRoutes, program, roleOf_copy, launch_program_copy]
            rfl
        · exact ⟨n, hn, (Function.update_of_ne eq _ _).trans pos⟩
      | @fire a h t k final values atPC =>
        by_cases eq : copyAgentOf r = a
        · subst eq
          rw [pos] at atPC
          rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
            simp [copyCursor] at atPC
          obtain ⟨rfl, rfl, rfl⟩ := atPC
          exact ⟨2, by decide, Function.update_self ..⟩
        · exact ⟨n, hn, (Function.update_of_ne eq _ _).trans pos⟩
      | deliver => exact ⟨n, hn, pos⟩
  refine go run ⟨0, by decide, ?_⟩
  simp only [Launch.initial, launch, withRoutes, start, roleOf_copy, launch_start_copy]
  rfl

private theorem copy_advance
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init) (r : Fin p.W)
    (released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history)
    (n : Nat) (live : n < 3) (pos : f.pc (copyAgentOf r) = copyCursor r n) :
    ∃ g, step (launch p sms w) f (.agent (copyAgentOf r)) g ∧
      g.pc (copyAgentOf r) = copyCursor r (n+1) := by
  have prog : (launch p sms w).program (copyAgentOf r) = copyProgram p r := by
    simp only [launch, withRoutes, program, roleOf_copy, launch_program_copy]
  rcases (show n = 0 ∨ n = 1 ∨ n = 2 by omega) with rfl | rfl | rfl
  · change f.pc (copyAgentOf r) = some (.ready .copyAcquire) at pos
    refine ⟨_, step.segment (seg := idleSeg (copyAgentOf r)) (mem := f.mem)
      pos (by rw [prog]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl, ?_⟩
    simp only [Function.update_self, prog]
    rfl
  · change f.pc (copyAgentOf r) = some (.waiting
      ⟨copyAgentOf r, (midBook r).acquire, .noValue⟩ [] (fun _ => .copyAll)) at pos
    have read : f.count? (launch p sms w).initialCount (.word (midMarker r)) = some 1 :=
      marker_released run fresh r released
    refine ⟨_, step.fire pos (fun x hx => by obtain rfl := List.mem_singleton.mp hx; rfl)
      (.cons ?_ (fun _ q _ _ => clear_of_empty run sent.1 q) ?_
        (.wait (copyAgentOf r) (.word (midMarker r)) .ge 1 (.atomic .gpu .acquire) 1 read
          (Nat.le_refl 1)) (.nil _)), Function.update_self ..⟩
    · intro k q m h
      simp [midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_, rfl, _⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    · simp [PendingFence, PendingArrival, sent.1]
  · change f.pc (copyAgentOf r) = some (.ready .copyAll) at pos
    refine ⟨_, step.segment (seg := p.copyAllSeg r "output") (mem := p.copyAllState r "output" f.mem)
      pos (by rw [prog]; rfl) rfl ?_ rfl, ?_⟩
    · intro q hq
      refine ⟨?_, clear_of_empty run sent.1 q⟩
      rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
    · simp only [Function.update_self, prog]
      rfl

/-- Complete a rank's remaining copy steps without scheduling any other agent. -/
theorem finish_copy
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init) (r : Fin p.W)
    (released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ g.pc (copyAgentOf r) = none ∧
      (∀ c ∈ ys, c = .agent (copyAgentOf r)) ∧ ys.length ≤ 3 := by
  obtain ⟨n, hn, pos⟩ := copy_cursor run r
  suffices go : ∀ fuel n, fuel + n = 3 → f.pc (copyAgentOf r) = copyCursor r n →
      ∃ ys g, Run (launch p sms w) f ys g ∧ g.pc (copyAgentOf r) = none ∧
        (∀ c ∈ ys, c = .agent (copyAgentOf r)) ∧ ys.length = fuel by
    obtain ⟨ys, g, steps, stop, onlyA, len⟩ := go (3-n) n (by omega) pos
    exact ⟨ys, g, steps, stop, onlyA, by omega⟩
  clear pos hn n
  intro fuel
  induction fuel generalizing cs f with
  | zero =>
    intro n eq pc
    have h : n = 3 := by omega
    subst n
    exact ⟨[], f, .nil _, pc, by simp, rfl⟩
  | succ fuel ih =>
    intro n eq pc
    obtain ⟨u, st, next⟩ := copy_advance run sent fresh r released n (by omega) pc
    have one := Run.cons st (.nil _)
    obtain ⟨ys, g, tail, stop, onlyA, len⟩ :=
      ih (chain run one) (sent.stable run one) (event_stays one released) (n+1) (by omega) next
    refine ⟨_, g, .cons st tail, stop, ?_, by simp [len]⟩
    intro c hc
    exact (List.mem_cons.mp hc).elim id (onlyA c)

/-- Once all mid releases have been issued, every copy can retire in
one common extension. No assumption is made about the trailing proxies. -/
theorem finish_copies
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init)
    (released : ∀ r : Fin p.W, (midBook r).release ∈ agentEvents (midProxyOf r) f.history) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ ∀ r : Fin p.W, g.pc (copyAgentOf r) = none := by
  have go (xs : List (Fin p.W)) :
      ∃ ys g, Run (launch p sms w) f ys g ∧ ∀ r ∈ xs, g.pc (copyAgentOf r) = none := by
    induction xs generalizing cs f with
    | nil => exact ⟨[], f, .nil _, by simp⟩
    | cons r xs ih =>
      obtain ⟨us, u, first, halted, _, _⟩ := finish_copy run sent fresh r (released r)
      obtain ⟨vs, g, rest, others⟩ := ih (chain run first) (sent.stable run first)
        (fun q => event_stays first (released q))
      refine ⟨_, g, chain first rest, ?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with rfl | mem
      · exact stays_finished rest halted
      · exact others i mem
  obtain ⟨ys, g, steps, done⟩ := go (List.finRange p.W)
  exact ⟨ys, g, steps, fun r => done r (List.mem_finRange r)⟩

#axiomsClean copy_cursor
/--
info: Trust assumptions used by copy_cursor:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_cursor

#axiomsClean copy_advance
/--
info: Trust assumptions used by copy_advance:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_advance

#axiomsClean finish_copy
/--
info: Trust assumptions used by finish_copy:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_copy

#axiomsClean finish_copies
/--
info: Trust assumptions used by finish_copies:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_copies

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
