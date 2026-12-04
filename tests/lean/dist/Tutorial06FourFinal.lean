import bench.dist.tutorials.T06.Proofs.FinalFour
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06FourFinal
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def bits (q : Nat) := bf16Payload (FP.round .bf16 .ieeeValue (q : Rat))

/-- Local partials are 1,2,3,4 by destination. The four distinct sending
partials are 10,20,30,40. Each rank has its own unrelated masked neighbour. -/
private def fixture : DistState :=
  {afterLocal fourWords with cell := fun p => match p.space with
    | .global r =>
      if p.region = "rs_per_node" then bits (10*(r+1))
      else if p.region = "p2p" ∧ p.offset = r/2 then bits (r+1)
      else if p.region = "output" ∧ p.offset = 1 then bits (19+r)
      else bits 0
    | _ => bits 0}

/-- Each returned word carries the same four-CTA completed Run, its four
physical outputs and its complete preceding K12/GE4 phase. -/
private def outputs (tma : Bool) (mem : DistState) : Option (List (Option Rat)) := do
  let proof ← FinalFour.handoff tma putCellWrites mem
  return (List.finRange 4).map fun r => (proof.val r).toRat?

#guard outputs Bool.true fixture == some [some 31,some 42,some 13,some 24]
#guard outputs Bool.false fixture == some [some 31,some 42,some 13,some 24]

-- begin_idx observed after running each rank's actual quoted body.
private def starts (tma : Bool) : List (Option Int) := (List.finRange 4).map fun r => do
  let z := FP.Value.zero .bf16
  let s ← FinalSchedule.executeAt tma (FinalFour.node r) z z
  let b ← s.getReg .int [] "begin_idx"
  return b ()

#guard starts Bool.true == [some 0,some 0,some 1,some 1]
#guard starts Bool.false == [some 0,some 0,some 1,some 1]

-- PE1's outbound source feeds only PE3. Updating PE0's local slot feeds only PE0.
private def changed := (fixture.putCell (WorldBarrier.srcOf 1) (bits 25)).putCell (FinalFour.slot 0 0) (bits 9)
#guard outputs Bool.true changed == some [some 39,some 42,some 13,some 29]
#guard outputs Bool.false changed == some [some 39,some 42,some 13,some 29]

-- A malformed remote cell on just one issuer rejects the complete four-CTA certificate.
private def malformed := fixture.putCell (WorldBarrier.srcOf 0) (.of .nat 65536)
#guard (outputs Bool.true malformed).isNone
#guard (outputs Bool.false malformed).isNone

private def maskAddress (r : Fin 4) : Addr := ⟨.global r,"output",1⟩

/-- Every completed K12 phase preserves the physical rank-specific sentinel;
the final four-step run then retains the same cell at each PE. -/
theorem sentinels {cs f} (run : Run (WorldBarrier.launch Bool.true putCellWrites)
    ((WorldBarrier.launch Bool.true putCellWrites).initial fixture) cs f) (complete : Complete f)
    (r : Fin 4) : f.mem.cell (maskAddress r) = bits (19+r.val) := by
  obtain ⟨_,frame⟩ := WorldBarrier.all_completed_values run complete
  rw [frame _ (by intro q h; exact (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region h))]
  rfl

/-- The reverse final order is included in the certified schedules. -/
example : ([3,2,1,0] : List (Fin 4)).Perm FinalFour.allRanks := by decide

#axiomsClean FinalFour.run_permutation
#axiomsClean sentinels
#axiomsClean FinalFour.step_at
#axiomsClean FinalFour.handoff
#axiomsClean FinalFour.run_four
#print_trust_assumptions FinalFour.run_four
end VeriTile.Tests.T06FourFinal
