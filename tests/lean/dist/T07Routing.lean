import bench.dist.tutorials.T07.Proofs.Routing
import bench.dist.tutorials.T07.Proofs.Publication

namespace VeriTile.Tests.T07Routing
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T07 VeriTile.Bench.T07.Publication
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 2000000

/-- All twelve source CTAs in three two-PE nodes emit the actual full block
put, including both FP16 payload cells and the attached signal SET, on the peer
selected by the rank arithmetic theorem. The two CTAs visit different peers. -/
theorem all_packets (src : Fin 6) (pid : Fin 2) :
    emitted 6 2 2 src pid Bool.true = some [
      ⟨lane src pid,.initiate (packet src (Routing.peer 6 2 src pid) 2),.noValue⟩] := by
  fin_cases src <;> fin_cases pid <;> rfl'

/-- With the same PE and registers, the first excluded CTA has no put. The
eligible CTA requires the signed whole-block participation callback. -/
theorem refused_or_unlaunched :
    emitted 6 2 2 3 2 Bool.true = some [] ∧ emitted 6 2 2 3 0 Bool.false = none := by
  exact ⟨by rfl',by rfl'⟩

/-- The unique return route from PE2 to PE0 at the four-PE fixture is also
the one whose actual K17 wait fires after the completed K18 block put. -/
theorem checked_return (w : CellWrites) :
    (∃! i : Fin 1, Routing.sourcePeer wrBody (registers 4 2 128 2 i) = some 0) ∧
    ∃ f, Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W,.delivery 2,.agent R] f ∧
      f.history = handoffHistory ∧ f.mem.cell sig = .of .nat 1 ∧
      (f.mem.cell (buffer 0 256)).readAs .fp16 = some (some 9) ∧
      HB (stage w) f.history (buffer 0 256) 3 4 := by
  constructor
  · exact Routing.unique_direct (n:=2) (l:=2) (by decide) ⟨2,by decide⟩ ⟨0,by decide⟩ (by decide) (by decide) 128
  · obtain ⟨f,run,hist,word,copied,_,_⟩ := source_handoff w
    obtain ⟨data,hb⟩ := copied ⟨0,by decide⟩
    refine ⟨f,run,hist,word,?_,hb⟩
    rw [show f.mem.cell (buffer 0 256) = base.cell (buffer 2 256) from data]
    rfl

#axiomsClean all_packets
#axiomsClean refused_or_unlaunched
#axiomsClean checked_return
#print_trust_assumptions all_packets
#print_trust_assumptions checked_return
end
end VeriTile.Tests.T07Routing
