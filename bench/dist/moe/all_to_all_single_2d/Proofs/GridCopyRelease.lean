import bench.dist.moe.all_to_all_single_2d.Proofs.GridHandoff

/-! #1472. The copy reaches its data segment only through a successful
marker acquire. The marker is initially zero. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midBook midMarker)

theorem copy_released
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (r : Fin p.W)
    (copy : f.pc (copyAgentOf r) = some (.ready .copyAll)) :
    (midBook r).release ∈ agentEvents (midProxyOf r) f.history := by
  let l := launch p sms w
  let ok := fun (v : Config PC) => v.pc (copyAgentOf r) = some (.ready .copyAll) →
    (midBook r).release ∈ agentEvents (midProxyOf r) v.history
  have go {u v xs ys} (rest : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction rest generalizing xs with
    | nil => exact id
    | @cons s t c _ _ st _ ih =>
      intro old
      have one := Run.cons st (Run.nil _)
      apply ih (chain past one)
      intro pc
      apply event_stays one
      by_cases before : s.pc (copyAgentOf r) = some (.ready .copyAll)
      · exact old before
      obtain ⟨n, hn, pos⟩ := copy_cursor past r
      cases st with
      | @segment a code seg mem hp =>
        by_cases same : copyAgentOf r = a
        · subst same
          rw [pos] at hp
          rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
            simp [copyCursor] at hp
          all_goals subst code
          all_goals simp [Function.update_self, l, launch, withRoutes, program,
            roleOf_copy, launch_program_copy, copyProgram, Next.cursor] at pc
        · exact (before (by simpa only [Function.update_of_ne same] using pc)).elim
      | @fire a h tail k final vs hp _ grp =>
        by_cases same : copyAgentOf r = a
        · subst a
          rw [pos] at hp
          rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
            simp [copyCursor] at hp
          obtain ⟨rfl, rfl, rfl⟩ := hp
          cases grp with
          | cons _ _ _ fire _ =>
            cases fire with
            | wait _ _ _ _ _ value read enabled =>
              by_contra absent
              have zero : s.count? l.initialCount (.word (midMarker r)) = some 0 :=
                marker_fresh past fresh r absent
              have eq := Option.some.inj (read.symm.trans zero)
              change 1 ≤ value at enabled
              omega
        · exact (before (by simpa only [Function.update_of_ne same] using pc)).elim
      | deliver => exact (before pc).elim
  apply go run (Run.nil _) _ copy
  simp [ok, Launch.initial, launch, withRoutes, start, roleOf_copy, launch_start_copy]

#axiomsClean copy_released
/--
info: Trust assumptions used by copy_released:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_released

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
