import bench.dist.tutorials.T06.Proofs.NativeWorld
import bench.dist.tutorials.T06.Proofs.LocalReduction

namespace VeriTile.Bench.T06.ScatterCut
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16 LocalReduction WorldBarrier FinalOutput
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def value (n : Nat) := FP.round .bf16 .ieeeValue n
private def inputs : Inputs := fun src _ => value (if src = 0 then 9 else 3)
private def addr (dst : Fin 2) : Addr := ⟨.global dst.val,"scatter",0⟩
private def initial : DistState := { (DistState.single default) with numRanks := 4, cell := fun p =>
  if p.region = "flag" then (MemCell.of .nat 0) else (bf16Payload (value 0)) }

private theorem outside (dst d s : Fin 2) : NativeWorld.flag 0 d s ≠ addr dst := by
  intro h
  have bad := congrArg Addr.region h
  exact (by decide : ("flag" : RegionName) ≠ "scatter") bad

/-- At PE0's second actual K11 publication to PE1, the native-only run has
kept both physical CE destinations at their initial zero. In the source order
PE0 must already have copied 9 to both before this publication can issue.
The placed local CTA binding on either PE reads that 9. -/
theorem cut :
    ∃ mid f, NativeWorld.Visit 0 putCellWrites initial mid f ∧
      ((mid.invocation 1).mem.cell (NativeWorld.flag 0 1 0)).readAs .nat = some 1 ∧
      ∀ dst : Fin 2,
        readBF16 ((mid.invocation 1).mem.cell (addr dst)) = some (value 0) ∧
        scatterCopy inputs 0 (target 0 1) dst = (addr dst,value 9) ∧
        readBF16 ((placed inputs (rankAt 0 dst) 0 initial).cell (addr dst)) = some (value 9) ∧
        ((kernelState inputs (rankAt 0 dst) 0 initial 1 0).read "scatter" 0).read .bf16 = some (value 9) ∧
        (mid.invocation 1).mem.cell (addr dst) ≠ (placed inputs (rankAt 0 dst) 0 initial).cell (addr dst) := by
  obtain ⟨mid,f,v⟩ := NativeWorld.visit 0 putCellWrites initial (fun _ _ => rfl)
  refine ⟨mid,f,v,v.published,?_⟩
  intro dst
  have old : readBF16 ((mid.invocation 1).mem.cell (addr dst)) = some (value 0) := by
    rw [v.during 1 (addr dst) (outside dst)]
    exact read_written_word _
  have placement : readBF16 ((placed inputs (rankAt 0 dst) 0 initial).cell (addr dst)) = some (value 9) := by
    have read_ := (congrArg readBF16 (scatter_read inputs (rankAt 0 dst) 0 0 initial)).trans (read_written_word _)
    fin_cases dst <;> exact read_
  refine ⟨old,?_,placement,?_,?_⟩
  · fin_cases dst <;> rfl
  · fin_cases dst <;> exact kernel_reads inputs _ 0 0 initial 1 0
  · intro eq
    rw [eq, placement] at old
    exact (by decide +kernel : (some (value 9) : Option Word) ≠ some (value 0)) old

/-- Replay the actual second reduction CTA on PE0 with a specified physical
scatter memory, preserving the exact registers, geometry and sentinel used
by the public local kernel. -/
private def fromPhysical (tma : Bool) (mem : DistState) : Option (Word × Word) := do
  let s := kernelState inputs 0 0 initial (localGrid tma 1) 0
  let s' := { s with init := fun reg i => if reg = "scatter"
    then (.mk .bf16 (readBF16 (mem.cell ⟨.global 0,"scatter",i⟩)))
    else (s.init reg i) }
  let f ← interp (FPValue.partialAlgebra .bf16) (localBody tma 0 1) s'
  return (← (f.read "output" 0).read .bf16, ← (f.read "output" 1).read .bf16)

private def outputCheck (tma : Bool) :=
  fromPhysical tma initial == some (value 0,value 19) &&
  fromPhysical tma (placed inputs 0 0 initial) == some (value 12,value 19) &&
  localWords tma inputs 0 1 initial == some (value 12,value 19)

#guard outputCheck Bool.true
#guard outputCheck Bool.false

theorem from_cut {mid f} (v : NativeWorld.Visit 0 putCellWrites initial mid f) (tma : Bool) :
    fromPhysical tma (mid.invocation 1).mem = fromPhysical tma initial := by
  have cells (i : Nat) : (mid.invocation 1).mem.cell ⟨.global 0,"scatter",i⟩ =
      initial.cell ⟨.global 0,"scatter",i⟩ := by
    apply v.during
    intro d s eq
    exact (by decide : ("flag" : RegionName) ≠ "scatter") (congrArg Addr.region eq)
  unfold fromPhysical
  simp only [cells]

#axiomsClean from_cut

#axiomsClean cut
#print_trust_assumptions cut
end VeriTile.Bench.T06.ScatterCut
