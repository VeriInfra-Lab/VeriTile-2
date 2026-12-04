import bench.dist.tutorials.T06.Proofs.Placement
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06Placement
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06 VeriTile.Bench.T06.Placement VeriTile.Bench.T06.WorldBarrier

/-- Each of the sixteen source/target pairs has a different nonzero word.
For a fixed destination its four source operands are consecutive integers. -/
def input (src dst : Fin 4) : Word :=
  FP.round .bf16 .ieeeValue (1 + src.val + 4*dst.val : Nat)

private def mem : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p := match p.space with
    | .global r => if h : r < 4 then
        let rank : Fin 4 := ⟨r,h⟩
        if p = srcOf rank then bf16Payload (partialWord input (peer rank) (node rank))
        else if p = slot rank (node rank) then bf16Payload (partialWord input rank (node rank))
        else bf16Payload (FP.round .bf16 .ieeeValue 97)
      else bf16Payload (FP.round .bf16 .ieeeValue 97)
    | _ => bf16Payload (FP.round .bf16 .ieeeValue 97)

private theorem ready : LocalReady input mem := by
  constructor <;> intro r <;> fin_cases r <;> apply read_written_word

private def expected (d : Fin 4) : Rat := 10 + 16*d.val

/-- The same 68-step run fires all four GE4 waits, changes the remote
sentinels, and supplies independent reductions 10, 26, 42 and 58 at the
four destinations. Both node slots are read from the resulting S4 memory. -/
theorem distinct_destinations :
    let l := launch Bool.true FetchAddObservation.putCellWrites
    ∃ cs f, Run l (l.initial mem) cs f ∧ Complete f ∧
      (∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      ∀ dst : Fin 4, (foldedSlots f.mem dst).bind FP.Value.toRat? = some (expected dst) ∧
        readBF16 (mem.cell (dstOf (peer dst))) ≠ readBF16 (f.mem.cell (dstOf (peer dst))) := by
  obtain ⟨cs,f,run,done_,cp,_,waits,_⟩ := complete_world FetchAddObservation.putCellWrites mem
  refine ⟨cs,f,run,done_,waits,?_⟩
  intro dst
  constructor
  · rw [completed_fold ready run done_ dst]
    fin_cases dst <;> decide +kernel
  · rw [cp (peer dst)]
    fin_cases dst <;> decide +kernel

#axiomsClean distinct_destinations
#print_trust_assumptions distinct_destinations
end VeriTile.Tests.T06Placement
