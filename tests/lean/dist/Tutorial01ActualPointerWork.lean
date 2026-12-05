import bench.dist.tutorials.T01.Proofs.ActualPointerWork
import tests.lean.dist.Tutorial01ItemCursors
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.ItemCursorClient
open Iteration Execution
set_option maxRecDepth 30000
set_option maxHeartbeats 900000
noncomputable section

private abbrev lastItem : Fin inputItems := ⟨2024,by decide⟩
private def markedInput := hostState.putCell ⟨.global 1,"input",259199⟩ (.real 73)
private def markedQueue := markedInput.putCell ⟨.global 0,"queue",1151⟩ (.real 91)

private def readLane (prod : Bool) (o : Observation) (k : Fin tileWidth) : Option MemCell := do
  let row ← if prod then o.index else o.slot
  let pointer ← o.source
  let offsets ← o.offsets
  let (name,base) := pointer.data PUnit.unit
  return o.memory name (base + (row.data PUnit.unit).toNat * tileWidth + offsets.data (k,PUnit.unit))

/-- The final valid item's source cursors both address slot eight. They read
different seeded physical cells at the rightmost lane, on their respective PEs. -/
theorem last_source_values :
    ((beforeSourceLoad Bool.true 1 lastItem markedQueue [some (.of .nat 126)]).map (observe Bool.true)).bind
      (fun o => readLane Bool.true o ⟨127,by decide⟩) = some (.real 73) ∧
    ((beforeSourceLoad Bool.false 0 lastItem markedQueue [some (.of .nat 127)]).map (observe Bool.false)).bind
      (fun o => readLane Bool.false o ⟨127,by decide⟩) = some (.real 91) := by
  constructor <;> rw [actual_source_cut]
  · change some ((markedQueue.view (.cta (actor Bool.true 1 lastItem))).mem "input" (0 + 2024*tileWidth + 127)) = _
    change some (markedQueue.cell ⟨.global 1,"input",259199⟩) = some (.real 73)
    rw [markedQueue, DistState.cell_putCell_ne _ (by decide) _, markedInput, DistState.cell_putCell]
  · change some ((markedQueue.view (.cta (actor Bool.false 0 lastItem))).mem "queue" (0 + (2024%32)*tileWidth + 127)) = _
    change some (markedQueue.cell ⟨.global 0,"queue",1151⟩) = some (.real 91)
    rw [markedQueue, DistState.cell_putCell]

#axiomsClean last_source_values
#print_trust_assumptions last_source_values
end
end VeriTile.Bench.T01.Fixed.ItemCursorClient
