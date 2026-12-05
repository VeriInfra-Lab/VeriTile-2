import tests.lean.dist.Tutorial04Completed
import bench.dist.tutorials.T04.Proofs.QuietRaceFree

namespace VeriTile.Tests.Tutorial04Prepared
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04 SignalBeforeDelivery
open private putsCount fenced firstArrival firstReturn beforeFence localStep fired snapshot opening append toFence from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
open private engine payloadFrom headerFrom dataO headerO extra from tests.lean.dist.Tutorial04Completed
noncomputable section
/-- The source communicates the payload (and dispatch header), then completes every
issuer-owned packet at the fence cursor before either SET or peer EQ. -/
theorem prepared_record (d : Bool) (w : CellWrites) (init : DistState) :
    ∃ cs s, Run (launch d w) ((launch d w).initial init) cs s ∧
      s.pc writer = some (.ready (putsCount d + 3)) ∧
      s.pc reader = some (.ready 0) ∧
      s.count? (launch d w).initialCount phase = some 1 ∧
      s.count? (launch d w).initialCount (.delivered writer) = some (putsCount d) ∧
      s.pending = [] ∧ s.history = QuietRaceFree.beforeQuiet d := by
  obtain ⟨_, r⟩ := toFence d w init
  cases d
  · refine ⟨_,_,append r (.cons (payloadFrom (fenced _ _ _) rfl) (.nil _)),?_,?_,rfl,rfl,rfl,rfl⟩
    · simp [engine,fenced,localStep,fired]
    · simp [engine,fenced,localStep,beforeFence,snapshot,firstArrival,firstReturn,fired,opening,Launch.initial,launch,show reader ≠ writer by decide]
  · refine ⟨_,_,append r (.cons (payloadFrom (fenced _ _ _) rfl) (.cons (headerFrom _ rfl) (.nil _))),?_,?_,rfl,rfl,rfl,rfl⟩
    · simp [engine,fenced,localStep,fired]
    · simp [engine,fenced,localStep,beforeFence,snapshot,firstArrival,firstReturn,fired,opening,Launch.initial,launch,show reader ≠ writer by decide]

theorem prepared (d : Bool) (w : CellWrites) (init : DistState) :
    ∃ cs s, Run (launch d w) ((launch d w).initial init) cs s ∧
      s.pc writer = some (.ready (putsCount d + 3)) ∧
      s.pc reader = some (.ready 0) ∧
      s.count? (launch d w).initialCount phase = some 1 ∧
      s.count? (launch d w).initialCount (.delivered writer) = some (putsCount d) ∧
      s.pending = [] := by
  obtain ⟨cs,s,run,wpos,rpos,phase_,count_,empty,_⟩ := prepared_record d w init
  exact ⟨cs,s,run,wpos,rpos,phase_,count_,empty⟩

#axiomsClean prepared
#print_trust_assumptions prepared
end
end VeriTile.Tests.Tutorial04Prepared
