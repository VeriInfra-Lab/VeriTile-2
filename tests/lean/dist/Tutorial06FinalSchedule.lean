import bench.dist.tutorials.T06.Proofs.FinalSchedule
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06FinalSchedule
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06
open VeriTile.Bench.T06.FinalSchedule
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Bench.T05.BF16 (Word)

private def word (v : Rat) : Word := FP.round .bf16 .ieeeValue v
private def fixture : DistState :=
  (afterLocal fourWords).putCell neighbour (bf16Payload (word 19))

/-- Project the actual computed word from the proof-carrying pair of S4 runs. -/
private def result (tma : Bool) (m : DistState) : Option Rat := do
  let v ← handoff tma putCellWrites m
  v.val.toRat?

private def readAt (s : DistState) (p : Addr) : Option Rat :=
  (readBF16 (s.cell p)).bind FP.Value.toRat?

/-- The segment executes on the designated physical PE3 word. Change the
already delivered neighbour to 23 to distinguish its provenance from the
old offline interpreter fixture, whose private sentinel was 19. -/
private def physical (tma : Bool) (changed : Rat) : Option (Option Rat × Option Rat) := do
  let m := (pe3Delivered fourWords).putCell neighbour (bf16Payload (word changed))
  let out ← (segment tma).run m
  return (readAt out output, readAt out neighbour)

#guard result Bool.true fixture == some 10
#guard result Bool.false fixture == some 10
#guard physical Bool.true 23 == some (some 10,some 23)
#guard physical Bool.false 23 == some (some 10,some 23)

-- Changing each physical source separately changes both the final word and
-- the certified S4 readback. Malformed tags cannot yield a certificate.
private def remoteChanged := fixture.putCell pe1Source (bf16Payload (word 5))
private def localChanged := fixture.putCell pe3Local (bf16Payload (word 11))
private def malformed := fixture.putCell pe1Source (.of .nat 65536)

#guard result Bool.true remoteChanged == some 12
#guard result Bool.false remoteChanged == some 12
#guard result Bool.true localChanged == some 14
#guard result Bool.false localChanged == some 14
#guard (result Bool.true malformed).isNone
#guard (result Bool.false malformed).isNone

-- Running the final source before the inter-node copy consumes the stale zero.
private def early (tma : Bool) : Option Rat := do
  readAt (← (segment tma).run fixture) output
#guard early Bool.true == some 7
#guard early Bool.false == some 7

example (tma : Bool) {cs f} (r : Run (WorldBarrier.launch Bool.true putCellWrites)
    ((WorldBarrier.launch Bool.true putCellWrites).initial fixture) cs f) (c : Complete f) :=
  phase_inputs tma putCellWrites fixture r c

#axiomsClean handoff
#axiomsClean completed_readback
#axiomsClean all_completed
#axiomsClean after_phase
#print_trust_assumptions after_phase
end VeriTile.Tests.T06FinalSchedule
