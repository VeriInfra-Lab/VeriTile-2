import bench.dist.tutorials.T06.Proofs.FourStream
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06FourStream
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
  let proof ← FourStream.verify tma putCellWrites mem
  return (List.finRange 4).map fun r => (proof.val r).toRat?

#guard outputs Bool.true fixture == some [some 31,some 42,some 13,some 24]
#guard outputs Bool.false fixture == some [some 31,some 42,some 13,some 24]

-- PE1's outbound source feeds only PE3. Updating PE0's local slot feeds only PE0.
private def changed := (fixture.putCell (WorldBarrier.srcOf 1) (bits 25)).putCell (FinalFour.slot 0 0) (bits 9)
#guard outputs Bool.true changed == some [some 39,some 42,some 13,some 29]
#guard outputs Bool.false changed == some [some 39,some 42,some 13,some 29]

-- A malformed remote cell on just one issuer rejects the complete four-CTA certificate.
private def malformed := fixture.putCell (WorldBarrier.srcOf 0) (.of .nat 65536)
#guard (outputs Bool.true malformed).isNone
#guard (outputs Bool.false malformed).isNone

-- The physically independent marker for PE0 must start at zero.
private def liveMarker := fixture.putCell (FourStream.marker 0) (.of .nat 1)
#guard (outputs Bool.true liveMarker).isNone
#guard (outputs Bool.false liveMarker).isNone

#axiomsClean FourStream.first_then_all
#print_trust_assumptions FourStream.first_then_all
end VeriTile.Tests.T06FourStream
