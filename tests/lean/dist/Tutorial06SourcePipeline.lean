import bench.dist.tutorials.T06.Proofs.SourcePipeline
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06SourcePipeline
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06 VeriTile.Tests.T06Order

private def inputValue (s d : Fin 4) : Nat := (s.val+1)*(d.val+1)
private def input (s d : Fin 4) : Word := FP.round .bf16 .ieeeValue (inputValue s d)
private def initial := { (DistState.single default) with numRanks := 4 }

/-- Project the actual BF16 bits carried by both completed S4 runs. There
is no precomputed node-sum table or expected output in this calculation. -/
private def measured (tma : Bool) (words : LocalReduction.Inputs) : Option Rat := do
  (← Pipeline.execute tma words initial FetchAddObservation.putCellWrites).val.toRat?

private def changed (s d : Fin 4) : Word :=
  if s = 0 ∧ d = 3 then FP.round .bf16 .ieeeValue 8 else input s d

/-- The signed PE3 tree selects row three of all four sources; replacing
only its first input changes the reference from 40 to 44. -/
theorem references :
    (order (nodes := 2) (locals := 2) 3).eval (fun s => (inputValue s 3 : Rat)) = 40 ∧
    (order (nodes := 2) (locals := 2) 3).eval
      (fun s => if s = 0 then (8 : Rat) else (inputValue s 3 : Rat)) = 44 := by
  constructor <;> decide +kernel

#guard measured Bool.true input == some 40
#guard measured Bool.false input == some 40
#guard measured Bool.true changed == some 44
#guard measured Bool.false changed == some 44

-- Changing the other destination must leave PE3 unchanged.
private def other (s d : Fin 4) : Word :=
  if s = 0 ∧ d = 1 then FP.round .bf16 .ieeeValue 8 else input s d
#guard measured Bool.true other == some 40
#guard measured Bool.false other == some 40

#axiomsClean references
end VeriTile.Tests.T06SourcePipeline
