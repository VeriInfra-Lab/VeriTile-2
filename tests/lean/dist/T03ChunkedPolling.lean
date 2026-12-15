import bench.dist.tutorials.T03.Proofs.ChunkedPolling
import tests.lean.dist.T03Overlap

/-! Check the peer named by the original off-roster send in each path. -/
namespace VeriTile.Tests.T03ChunkedPolling
open VeriTile.Bench.T03 VeriTile.Bench.T03.ChunkedPolling

theorem k3 :
    ¬ T03Overlap.WaitCoverage 129 128 ∧
    poll (world := 129) (threads := 128) 0 (1,0) = some 128 ∧
    poll (world := 129) (threads := 128) 0 (1,1) = none ∧
    poll (world := 129) (threads := 128) 0 (0,0) = none :=
  ⟨(T03Overlap.off_roster Bool.false).1, by decide⟩

theorem k4 :
    ¬ T03Overlap.WaitCoverage 1025 1024 ∧
    poll (world := 1025) (threads := 1024) 0 (1,0) = some 1024 ∧
    poll (world := 1025) (threads := 1024) 0 (1,1) = none ∧
    poll (world := 1025) (threads := 1024) 0 (0,0) = none :=
  ⟨(T03Overlap.off_roster Bool.true).1, by decide⟩

theorem coverage (p : RoundOrder.Pair 5 205) :
    ∃! s : Slot 1025 1024, poll (finProdFinEquiv (RoundOrder.dst p)) s =
      some (finProdFinEquiv (RoundOrder.src p)).val :=
  unique_poll (threads := 1024) (by decide) p

#axiomsClean k3
#axiomsClean k4
#axiomsClean coverage
#print_trust_assumptions coverage

end VeriTile.Tests.T03ChunkedPolling
