import bench.dist.tutorials.T04.Proofs.GridSignals
import tests.lean.dist.Tutorial04Completed

namespace VeriTile.Tests.T04GridSignals
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04 GridSignals
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private communicationInput from tests.lean.dist.Tutorial04Repaired
noncomputable section
set_option maxRecDepth 20000

/-- Independently prepare and resume the actual source SET/EQ cursor. Cover an
off-diagonal three-rank dispatch and its reverse; four-rank combine in bank 1
on PE2 and PE3, in both directions; and PE3's self route. -/
theorem source_routes :
    pair Bool.false (2 : Fin 3) 0 0 2 = some (notify 0 2 (2 : Fin 3) 0,waitFor 0 2 (2 : Fin 3) 0) ∧
    pair Bool.false (0 : Fin 3) 2 0 2 = some (notify 0 2 (0 : Fin 3) 2,waitFor 0 2 (0 : Fin 3) 2) ∧
    pair Bool.true (2 : Fin 4) 3 1 5 = some (notify 1 5 (2 : Fin 4) 3,waitFor 1 5 (2 : Fin 4) 3) ∧
    pair Bool.true (3 : Fin 4) 2 1 5 = some (notify 1 5 (3 : Fin 4) 2,waitFor 1 5 (3 : Fin 4) 2) ∧
    pair Bool.true (3 : Fin 4) 3 1 5 = some (notify 1 5 (3 : Fin 4) 3,waitFor 1 5 (3 : Fin 4) 3) := by
  exact ⟨by rfl',by rfl',by rfl',by rfl',by rfl'⟩

private def basis : DistState :=
  let m := {(DistState.single default) with numRanks := 4}
  let m := m.putCell (word 1 (2 : Fin 4) 3) (.of .nat 0)
  let m := m.putCell (word 1 (3 : Fin 4) 3) (.of .nat 0)
  m.putCell (word 1 (1 : Fin 4) 3) (.of .nat 19)
private def accepted (bank : Nat) (sender : Fin 4) (count : Nat) :=
  let l := launch 1 5 (2 : Fin 4) 3 putCellWrites
  let m := putCellWrites.put basis (word bank sender 3) (.of .nat count)
  canWait l ⟨m,[],[]⟩ (waitFor 1 5 (3 : Fin 4) 2)

/-- The signed peer wait on PE3 can consume PE2's SET5 to bank 1.
The same count from PE1 or bank 0 and the preceding count on the right
word all leave this fresh EQ disabled. -/
theorem wait_controls : accepted 1 2 5 ∧ ¬accepted 1 1 5 ∧ ¬accepted 0 2 5 ∧ ¬accepted 1 2 4 := by
  have criterion (bank count : Nat) (sender : Fin 4) :
      accepted bank sender count ↔ 1 = bank ∧ (2 : Fin 4) = sender ∧ (3 : Fin 4) = 3 ∧ 5 = count := by
    apply after_set_iff (m := ⟨basis,[],[]⟩) (x := sender)
    · change (some 0 : Option Nat) ≠ some 5; decide
    · exact Fire.bump _ _ 0 (by intro h; cases h)
  simp only [criterion]
  decide

/-- An actual four-rank PE2-to-PE3 SET/EQ projection and a PE3 diagonal run.
The word at offset six changes to five and the adjacent offset five stays 19. -/
theorem scheduled_routes :
    let a := RoutedLaunch.actor (2 : Fin 4) 3
    let r := RoutedLaunch.actor (3 : Fin 4) 2
    let d := RoutedLaunch.actor (3 : Fin 4) 3
    ∃ f g,
      Run (launch 1 5 (2 : Fin 4) 3 putCellWrites) ((launch 1 5 (2 : Fin 4) 3 putCellWrites).initial basis)
        [.agent a,.agent a,.agent r,.agent r] f ∧
      f.history.getLast? = some (.issued r (waitFor 1 5 (3 : Fin 4) 2)) ∧
      f.mem.cell ⟨.global 3,"flag",6⟩ = .of .nat 5 ∧ f.mem.cell ⟨.global 3,"flag",5⟩ = .of .nat 19 ∧
      Run (launch 1 5 (3 : Fin 4) 3 putCellWrites) ((launch 1 5 (3 : Fin 4) 3 putCellWrites).initial basis)
        [.agent d,.agent d,.agent d,.agent d] g ∧
      g.history.getLast? = some (.issued d (waitFor 1 5 (3 : Fin 4) 3)) ∧
      g.mem.cell ⟨.global 3,"flag",7⟩ = .of .nat 5 := by
  obtain ⟨f,run,hist,one,frame⟩ := signed_pair 1 5 (2 : Fin 4) 3 putCellWrites basis
  obtain ⟨g,diag,hist',one',_⟩ := signed_pair 1 5 (3 : Fin 4) 3 putCellWrites basis
  exact ⟨f,g,run,by rw [hist]; rfl,one,frame _ (by decide),diag,by rw [hist']; rfl,one'⟩

/-- The first dispatch's source-derived PE1/PID0 poll is the poll that actually
fires in the existing completed two-rank, two-word dispatch. The same run ends
with both BF16 payload values and both split-header fields in memory. -/
theorem completed_dispatch : ∃ cs f,
    Run (SignalBeforeDelivery.launch Bool.true putCellWrites)
      ((SignalBeforeDelivery.launch Bool.true putCellWrites).initial (communicationInput Bool.true)) cs f ∧ Complete f ∧
    (lowered Bool.false (1 : Fin 2) 0 0 2).map Prod.snd = some (waitFor 0 2 (1 : Fin 2) 0) ∧
    Occurrence.issued SignalBeforeDelivery.reader (waitFor 0 2 (1 : Fin 2) 0) ∈ f.history ∧
    f.mem.cell ⟨.global 1,"dst",0⟩ = .of .bf16 (some 9) ∧
    f.mem.cell ⟨.global 1,"dst",1⟩ = .of .bf16 (some 11) ∧
    f.mem.cell ⟨.global 1,"splits_dst",0⟩ = .of .int 1 ∧
    f.mem.cell ⟨.global 1,"splits_dst",1⟩ = .of .int 1 := by
  obtain ⟨cs,f,run,done_,wait_,first,second,head_,_⟩ := Tutorial04Completed.source_readback Bool.true
  exact ⟨cs,f,run,done_,by rw [grid_pair _ _ _ _ _ (by decide)]; rfl,wait_,first,second,head_ rfl⟩

#axiomsClean source_routes
#axiomsClean wait_controls
#axiomsClean scheduled_routes
#axiomsClean completed_dispatch
#print_trust_assumptions completed_dispatch
end
end VeriTile.Tests.T04GridSignals
