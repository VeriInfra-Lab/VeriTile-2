import bench.dist.moe.all_to_all_single_2d.Proofs.GridLocalSafety
import tests.lean.dist.D1ProxyProgress

/-! #1472. The mid proxy really is blocked after just one of two
deliveries. The reachable state has no fault. After the other delivery,
GE 2 fires and the new state also has no fault. -/
namespace VeriTile.Tests.D1GridFault
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open HostBarrier (sendAgent midProxy)
open private fits from tests.lean.dist.D1SendDrain
open private cleared from tests.lean.dist.D1ProxyProgress
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

theorem blocked_without_fault (m : DistState) :
    let l := Grid.launch two 1 putCellWrites
    let a := midProxy 0
    SoundLaunch l ∧
    ∃ cs s, Run l (l.initial (D1Narrow.initial m)) cs s ∧
      s.count? l.initialCount (.delivered (sendAgent 0 0)) = some 1 ∧
      (∀ t, ¬ step l s (.agent a) t) ∧ ¬ Fault l s ∧
      ∃ t u, step l s (.delivery 1) t ∧ step l t (.agent a) u ∧
        VeriTile.Dist.HostBarrier.agentEvents a u.history =
          [.wait (.delivered (sendAgent 0 0)) .ge 2 (.shmem .acquire)] ∧ ¬ Fault l u := by
  have hit := D1Narrow.one_delivery_blocks m
  rw [Sender.launch_shared] at hit
  obtain ⟨s, run, one, blocked, t, u, delivered, fired, seen⟩ := hit
  exact ⟨Grid.sound two 1 putCellWrites fits (by decide), _, s, run, one, blocked,
    Grid.no_fault (by decide) run (cleared m), t, u, delivered, fired, seen,
    Grid.no_fault (by decide) (chain run (.cons delivered (.cons fired (.nil _)))) (cleared m)⟩

#axiomsClean blocked_without_fault
/--
info: Trust assumptions used by blocked_without_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions blocked_without_fault

end VeriTile.Tests.D1GridFault
