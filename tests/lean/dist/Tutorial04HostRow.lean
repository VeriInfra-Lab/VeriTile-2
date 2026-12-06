import bench.dist.tutorials.T04.Proofs.HostRow
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.Tutorial04HostRow
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04
open HostRow
open VeriTile.Tests.FetchAddObservation (putCellWrites)
noncomputable section

/-- Seed the PE's source region from the compiled K6 copy loop. Give its peer
a distinct BF16 fill so that lost transfers and writes past the end are observable. -/
def input (c r : Bool) : DistState :=
  {(DistState.single default) with
    numRanks := 2
    cell := fun p =>
      if p.space = .global (Repaired.rank (HostGeometry.sample c r)) ∧ p.region = "src" then
        (stagedCell c r p.offset).getD (.of .bf16 (some 31))
      else .of .bf16 (some 7)}

/-- The full source site emits the same CTA-owned initiation and payload
as the first event of the projected issuer, in both source directions. -/
theorem source_emission (c r : Bool) :
    ((HostGeometry.visits c r).bind (·[2]?)).map (·.emission (actor c r)) =
      some ⟨actor c r,.initiate (packet c r),.noValue⟩ := by
  rw [HostGeometry.source_round]
  cases c <;> cases r <;> rfl

/-- The real host-width copy for PE0/PID1 and PE1/PID0 changes both ends
and the second column and leaves the neighboring row's first word at seven. -/
theorem readback (c r : Bool) :
    ∃ f, Run (phase c r putCellWrites) ((phase c r putCellWrites).initial (input c r))
        [.agent (actor c r),.agent (actor c r),.delivery 1] f ∧
      f.mem.cell (dst c r 0) = .of .bf16 (some (if r then (5 : ℝ) else 9)) ∧
      f.mem.cell (dst c r 1) = .of .bf16 (some (if r then (13 : ℝ) else 11)) ∧
      f.mem.cell (dst c r 127) = .of .bf16 (some (17 : ℝ)) ∧
      f.mem.cell (dst c r 128) = .of .bf16 (some (7 : ℝ)) := by
  obtain ⟨f,run,_,cells,frame⟩ := full_row c r putCellWrites (input c r)
  obtain ⟨a,b,z,_⟩ := source_words c r
  have source (i : Nat) : (input c r).cell (src c r i) =
      (stagedCell c r (Repaired.srcBase (HostGeometry.sample c r)+i)).getD (.of .bf16 (some 31)) := by
    simp [input,src]
  refine ⟨f,run,?_,?_,?_,?_⟩
  · rw [cells ⟨0,by decide⟩,source,a]; cases c <;> cases r <;> rfl
  · rw [cells ⟨1,by decide⟩,source,b]; cases c <;> cases r <;> rfl
  · rw [cells ⟨127,by decide⟩,source,z]; cases c <;> cases r <;> rfl
  · rw [frame _ (by
      intro j h
      have eq := congrArg Addr.offset h
      change Repaired.dstBase _ + 128 = Repaired.dstBase _ + j.val at eq
      have bound := j.isLt
      omega)]
    simp [input,dst]

#axiomsClean source_emission
#axiomsClean readback
#print_trust_assumptions readback
end
end VeriTile.Tests.Tutorial04HostRow
