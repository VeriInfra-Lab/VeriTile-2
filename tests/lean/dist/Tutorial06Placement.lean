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

open VeriTile.Tests.T06Order

private def amounts (dst src : Fin 4) : Rat := (1 + src.val + 4*dst.val : Nat)

private noncomputable def tensor : RankTensor 4 (Fin (4*1) × Unit) :=
  fun src i => ((1 + src.val + 4*i.1.val : Nat) : ℝ)

/-- On the same completing execution, read both physical slots, apply the
signed theorem at each destination, and identify the four S7 coordinates. -/
theorem s7_instance :
    let l := launch Bool.true FetchAddObservation.putCellWrites
    ∃ cs f, Run l (l.initial mem) cs f ∧ Complete f ∧
      (∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      ∀ dst : Fin 4,
        let signed := reduceScatter (fun r _ => @order 2 2 r) tensor dst ((0 : Fin 1),())
        (((foldedSlots f.mem dst).bind FP.Value.toRat?).map (fun q : Rat => (q : ℝ))) = some signed ∧
          signed = (expected dst : ℝ) := by
  obtain ⟨cs,f,run,done_,_,_,waits,_⟩ := complete_world FetchAddObservation.putCellWrites mem
  refine ⟨cs,f,run,done_,waits,fun dst => ?_⟩
  have signed := completed_slots_s7 ready run done_ dst (amounts dst) tensor
    (by intro src; fin_cases dst <;> fin_cases src <;> decide +kernel)
    (by intro src; fin_cases dst <;> fin_cases src <;> simp [amounts,tensor,finProdFinEquiv])
    (by intro n; fin_cases dst <;> fin_cases n <;> constructor
        all_goals first | trivial | (intro z; cases z <;> decide +kernel))
    (by fin_cases dst <;> constructor
        all_goals first | trivial | (intro z; cases z <;> decide +kernel))
  have numerical : (foldedSlots f.mem dst).bind FP.Value.toRat? = some (expected dst) := by
    rw [completed_fold ready run done_ dst]; fin_cases dst <;> decide +kernel
  exact ⟨signed,Option.some.inj (signed.symm.trans (congrArg (Option.map (fun q : Rat => (q : ℝ))) numerical))⟩

#axiomsClean s7_instance
#print_trust_assumptions s7_instance

#axiomsClean distinct_destinations
#print_trust_assumptions distinct_destinations
end VeriTile.Tests.T06Placement
