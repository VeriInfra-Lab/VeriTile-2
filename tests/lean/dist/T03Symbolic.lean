import bench.dist.tutorials.T03.Proofs.SymbolicWitness
import bench.dist.tutorials.T03.Proofs.HostOverlapWitness
import tests.lean.dist.FetchAddObservation

/-! #1433. Six ranks and five bytes per rank. Both calls have already
delivered the selected byte before the first poll lane is allowed to retire. -/

namespace VeriTile.Tests.T03Symbolic
open VeriTile.Dist VeriTile.Bench.T03 VeriTile.Bench.T03.RoundOrder
open VeriTile.Bench.T03.RoundOrder.Grid VeriTile.Bench.T03.RoundOrder.Grid.Symbolic
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

def sample : Source 2 3 5 :=
  fun bank r i => ⟨(128 * bank + rank r * 5 + i.val + 17) % 256, Nat.mod_lt _ (by decide)⟩

def cross : Pair 2 3 := ⟨((0,0),(1,2)), by decide⟩

def lanes (k4 : Bool) := if k4 then 1024 else 128

def model (k4 : Bool) := launch 2 3 2 k4 5 (lanes k4) .global putCellWrites

private abbrev q0 := (0 : Fin 2)
private abbrev q1 := (1 : Fin 2)

def lastByte (q : Fin 2) := addr 5 q (dst cross) (src cross) 4

theorem path :
    rank (src cross) = 0 ∧ rank (dst cross) = 5 ∧
    rank (issuer Bool.true cross) = 3 ∧ rank (issuer Bool.false cross) = 0 ∧
    (initial sample).numRanks = 6 ∧
    (initial sample).cell (lastByte q0) = .of .int (-1) ∧
    (initial sample).cell (lastByte q1) = .of .int (-1) :=
  ⟨by decide, by decide, by decide, by decide, rfl,
    untouched sample q0 cross ⟨4, by decide⟩, untouched sample q1 cross ⟨4, by decide⟩⟩

/-- For either kernel, the same run has actual waits, delivery
and signed byte readback on a non-square node split. -/
theorem reads (k4 : Bool) :
    let L := model k4
    ∃ cs f, Run L (L.initial (initial sample)) cs f ∧ Complete f ∧ ¬ DataRace L f.history ∧
      Grid.Result 2 sample f ∧
      (∀ q : Fin 2, published k4 5 q cross f.history ∧ polled q cross f.history ∧
        (k4 = Bool.true → pollEv q (firstHop Bool.true cross (by decide)) ∈
          (actual (sender k4 q cross) f.history).map Emission.event)) ∧
      (f.mem.cell (lastByte q0)).readAs .int = some (-107) ∧
      (f.mem.cell (lastByte q1)).readAs .int = some 21 := by
  have cover : 2*3 ≤ lanes k4 := by cases k4 <;> decide
  obtain ⟨_,_,_,_,_,cs,f,run,done,drf,result,peer⟩ :=
    grid_witness (k4:=k4) (reach:=.global) (w:=putCellWrites) (rounds:=2)
      sample (by decide) (by decide) (by decide) (le_refl _) cover
  refine ⟨cs,f,run,done,drf,result,?_,?_,?_⟩
  · intro q
    obtain ⟨pub,polled,relay,_⟩ := peer q cross
    refine ⟨pub,polled,?_⟩
    rintro rfl
    exact relay (by decide)
  · exact (peer q0 cross).2.2.2 ⟨4,by decide⟩
  · exact (peer q1 cross).2.2.2 ⟨4,by decide⟩

/-- The second publication can precede the old poll, even on the K4
relay path. Both delivered bytes coexist at that intermediate state. -/
theorem overlapping (k4 : Bool) :
    let L := model k4
    ∃ cs f ds g, Run L (L.initial (initial sample)) cs f ∧
      (f.mem.cell (lastByte q0)).readAs .int = some (-107) ∧
      (f.mem.cell (lastByte q1)).readAs .int = some 21 ∧
      ¬ polled q0 cross f.history ∧ Run L f ds g ∧ Complete g ∧ polled q0 cross g.history := by
  have cover : 2*3 ≤ lanes k4 := by cases k4 <;> decide
  obtain ⟨zero,fresh⟩ := flags sample 2
  obtain ⟨cs,f,ds,g,run,h0,h1,_,_,asleep,suffix,done,awake⟩ :=
    overlap (k4:=k4) (reach:=.global) (w:=putCellWrites) (width:=5)
      grid_sound cover zero fresh cross
  have inv := packet_values run (le_refl 2) (sources sample (le_refl 2)) (by
    intro q p h
    obtain ⟨old,eq,ne⟩ := fresh q p
    exact ne (Option.some.inj (eq.symm.trans h)))
  refine ⟨cs,f,ds,g,run,?_,?_,asleep,suffix,done,awake⟩
  · unfold lastByte
    rw [inv.visible q0 cross h0 ⟨4,by decide⟩]
    rfl
  · unfold lastByte
    rw [inv.visible q1 cross h1 ⟨4,by decide⟩]
    rfl

#axiomsClean path
#print_trust_assumptions path
#axiomsClean reads
#print_trust_assumptions reads
#axiomsClean overlapping
#print_trust_assumptions overlapping

end
end VeriTile.Tests.T03Symbolic

/--
info: Trust assumptions used by VeriTile.Bench.T03.RoundOrder.Grid.Symbolic.grid_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T03.RoundOrder.Grid.Symbolic.grid_witness
