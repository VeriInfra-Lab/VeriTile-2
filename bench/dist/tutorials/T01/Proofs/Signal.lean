import bench.dist.tutorials.T01.Contract
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T01.Fixed
open VeriTile.Triton VeriTile.Dist

/-- S6 full and empty phase bits represented by one monotone tutorial word.
At zero both bits are the opposite of the first full bit. -/
def phasePair (word : Nat) : Nat × Nat :=
  (((word + 1) / 2 + 1) % 2, (word / 2 + 1) % 2)

/-- The two concrete writes update just the corresponding abstract phase.
The following generation observes the retired empty bit. -/
theorem publish_retire_phases (g : Nat) :
    phasePair (2*g) = ((g+1)%2, (g+1)%2) ∧
    phasePair (2*g+1) = (g%2, (g+1)%2) ∧
    phasePair (2*g+2) = (g%2, g%2) := by
  simp only [phasePair, Prod.mk.injEq]
  omega

theorem reuse_same_slot (i : Nat) :
    slot (i + slots) = slot i ∧ emptyWord (i + slots) = fullWord i + 1 := by
  simp only [slot, generation, emptyWord, fullWord, slots]
  omega

private def firstWait (rank offset value : Nat) : Event :=
  .wait (.word ⟨.global rank, "signal", offset⟩) .eq value (.atomic .sys .acquire)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
theorem same_word_at_source :
    firstEvent 2 0 0 = some (firstWait 1 0 0) ∧
    firstEvent 2 1 16 = some (firstWait 1 0 1) := by
  exact ⟨by rfl', by rfl'⟩

/-- The pinned host fills a signed int64 allocation. Passing that storage cell
straight to S4 cannot satisfy even a zero threshold. -/
theorem raw_signed_zero_cannot_fire {P} (l : Launch P) (s : Machine) (p : Addr)
    (initial : s.mem.cell p = .of .int 0) (a : Agent) (n : Nat)
    (m : DistState) (pending : List Outstanding) (result : Option MemCell) :
    ¬ Fire l s ⟨a, .wait (.word p) .eq n (.atomic .sys .acquire), .noValue⟩ m pending result := by
  intro h
  cases h with
  | wait _ _ _ _ _ old hw _ => simp [Machine.count?, initial, MemCell.readAs, MemCell.of] at hw

theorem projected_zero_fires {P} (l : Launch P) (s : Machine) (p : Addr)
    (initial : s.mem.cell p = .of .nat 0) (a : Agent) :
    Fire l s ⟨a, .wait (.word p) .eq 0 (.atomic .sys .acquire), .noValue⟩
      s.mem s.pending (some (.of .nat 0)) :=
  .wait _ _ _ _ _ 0 (by change (s.mem.cell p).readAs .nat = some 0; rw [initial]; rfl) rfl

#axiomsClean publish_retire_phases
#axiomsClean reuse_same_slot
#axiomsClean same_word_at_source
#axiomsClean raw_signed_zero_cannot_fire
#axiomsClean projected_zero_fires

end VeriTile.Bench.T01.Fixed
