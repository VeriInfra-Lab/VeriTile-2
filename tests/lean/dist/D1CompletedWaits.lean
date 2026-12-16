import bench.dist.moe.all_to_all_single_2d.Proofs.GridCompleted
import tests.lean.dist.D1DeliveryCover

/-! #1472. All four observer/issuer pairs at each of the two barriers,
on the completed narrow-grid fixtures with nonempty and empty routes. -/

namespace VeriTile.Tests.D1CompletedWaits
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)

/-- Two senders each execute two puts. Every observer waits for both
senders at each barrier in the same run that produces the checked output. -/
theorem both_proxies (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    ∃ f, Run l (l.initial (D1Narrow.initial m)) D1Narrow.schedule f ∧
      Complete f ∧ D1Narrow.fired l f ∧ Post two (D1Narrow.initial m) f ∧
      ∀ s r : Fin two.W,
        Grid.Covered two 1 s ⟨0, by decide⟩ f.history (midProxyOf r) ∧
        Grid.Covered two 1 s ⟨0, by decide⟩ f.history (trailProxyOf r) := by
  obtain ⟨f, run, done, fired, post, _⟩ := D1Narrow.narrow_run m
  refine ⟨f, run, done, fired, post, fun s r => ?_⟩
  rw [Sender.launch_shared] at run
  exact Grid.completed_waits run done s ⟨0, by decide⟩ r (by decide)

/-- At zero payload the launch still waits on both starts. -/
theorem empty_proxies (m : DistState) :
    let p := D1DeliveryCover.empty
    let l := Grid.launch p 1 putCellWrites
    ∃ f, Run l (l.initial (D1Narrow.cleared m)) D1Narrow.schedule f ∧
      Complete f ∧ Grid.tickets (HostBarrier.sendAgent 0 0) (f.history.take 21) = [3,1] ∧
      ∀ s r : Fin p.W,
        Grid.Covered p 1 s ⟨0, by decide⟩ f.history (midProxyOf r) ∧
        Grid.Covered p 1 s ⟨0, by decide⟩ f.history (trailProxyOf r) := by
  obtain ⟨f, run, done, _, starts, _⟩ := D1DeliveryCover.empty_pair m
  exact ⟨f, run, done, starts, fun s r =>
    Grid.completed_waits run done s ⟨0, by decide⟩ r (by decide)⟩

#axiomsClean both_proxies
/--
info: Trust assumptions used by both_proxies:
  none
-/
#guard_msgs in
#print_trust_assumptions both_proxies

#axiomsClean empty_proxies
/--
info: Trust assumptions used by empty_proxies:
  none
-/
#guard_msgs in
#print_trust_assumptions empty_proxies

end VeriTile.Tests.D1CompletedWaits
