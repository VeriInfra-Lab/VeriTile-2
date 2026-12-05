import bench.dist.tutorials.T07.Proofs.Concurrent
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! External client of the full repaired K17 launch. These examples observe the
published count at the PE2 slot for PE3 and the pre-existing FP16 output. -/
namespace VeriTile.Tests.T07Concurrent
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T07.Concurrent

/-- PE2 PID1 selects the tile from row 384, waits for its PE3 contribution,
and preserves the physical output before any dot/store. -/
theorem remote_wait (w : CellWrites) : ∃ f,
    Run (launch 64 w) ((launch 64 w).initial (host 128 64)) [.agent actor,.agent actor] f ∧
    f.trace = [(.cta ⟨2,[1]⟩,.wait (.word ⟨.global 2,"ready",3⟩) .eq 1 (.shmem .acquire))] ∧
    (f.mem.cell ⟨.global 2,"C",384*256⟩).readAs .fp16 = some (some 73) ∧
    (∃ pc, f.pc actor = some (.ready pc) ∧ readiness pc (f.mem.view actor) = some Bool.true) := by
  obtain ⟨f,run,trace,frame,continued⟩ := first_run w
  exact ⟨f,run,trace,(by rw [frame]; rfl),continued⟩

/-- All other ready slots stay one. Changing only the required slot to zero
blocks that same source emission at its actual address. -/
example (w : CellWrites) :
    ¬ ∃ m p v, Fire (launch 64 w)
      ⟨(host 128 64).putCell ⟨.global 2,"ready",3⟩ (.of .nat 0),[],[]⟩
      ⟨.cta ⟨2,[1]⟩,.wait (.word ⟨.global 2,"ready",3⟩) .eq 1 (.shmem .acquire),.noValue⟩ m p v :=
  zero_flag_blocks w

/-- The same PID retires in one step at zero K. The existing nonzero
output proves that the source did not materialize the mathematical zero. -/
theorem zero_output (w : CellWrites) : ∃ f,
    Run (launch 0 w) ((launch 0 w).initial (host 128 0)) [.agent actor] f ∧
    f.pc actor = none ∧ f.trace = [] ∧
    (f.mem.cell ⟨.global 2,"C",384*256⟩).readAs .fp16 = some (some 73) := by
  obtain ⟨f,run,retired,trace,frame⟩ := zero_run w
  exact ⟨f,run,retired,trace,by rw [frame]; rfl⟩

example (extra) : readiness (resumed extra 0) innerStop.p.state = some Bool.false :=
  (returned_ready extra).2

example : Shape.result 128 1 = some (384,3,3) := Shape.aligned_selection
example : Shape.result 129 1 = some (640,4,3) := Shape.misaligned_selection
example : Shape.waitCut 129 1 = some none := Shape.missing_wait
example : Shape.waitCut 129 0 =
    some (some (.wait (.word ⟨.global 2,"ready",3⟩) .eq 1 (.shmem .acquire))) := Shape.valid_wait

#axiomsClean remote_wait
#axiomsClean zero_output
#print_trust_assumptions remote_wait
#print_trust_assumptions zero_output

end VeriTile.Tests.T07Concurrent
