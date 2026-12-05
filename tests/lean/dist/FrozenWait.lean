import tests.lean.dist.WaitMonotone
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

namespace VeriTile.Tests.FrozenWait
open VeriTile.Dist VeriTile.Bench.T04.SignalBeforeDelivery
private abbrev writes := VeriTile.Tests.WaitMonotone.putCellWrites
private def first : Trace := [(writer,arrive.event),(writer,(atPhase 1).event)]
private def second : Trace :=
  first ++ [(writer,(issue (dataPut Bool.false)).event),(writer,fence.event),(writer,arrive.event)]

/-- In the actual two-rank combine communication run the writer fires GE1 and GE2.
Between these trace cuts the phase count grows from one to two and GE1 stays enabled. -/
theorem stable_phase :
    ∃ cs mid, Run (launch Bool.false writes) ((launch Bool.false writes).initial fixture) cs mid ∧
      mid.trace = second ++ [(writer,(atPhase 2).event),(writerLane,notify.event),(readerLane,poll.event)] ∧
      phase.value (launch Bool.false writes).initialCount first = 1 ∧
      phase.value (launch Bool.false writes).initialCount second = 2 ∧
      Cmp.ge.holds (phase.value (launch Bool.false writes).initialCount second) 1 := by
  obtain ⟨cs,mid,_,run,_,_,tr,_⟩ := signal_before_delivery Bool.false writes fixture
  refine ⟨cs,mid,run,tr,rfl,rfl,wait_enabled_mono (pre := first) ⟨_,rfl⟩ ?_ (by change 1 ≤ 1; decide)⟩
  intro pre x post b sep bump _ set
  have mem : x ∈ second := by rw [sep]; simp
  simp [second,first] at mem
  rcases mem with rfl | rfl | rfl | rfl | rfl <;>
    simp [arrive, atPhase, issue, fence, Event.bump?] at bump <;> subst b <;> cases set

#axiomsClean stable_phase
end VeriTile.Tests.FrozenWait
