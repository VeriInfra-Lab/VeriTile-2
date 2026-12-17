import VeriTile.Dist.Judgment

/-! Identity action and two-rank environment shared by the signed chunked
overlap examples and the protocol clients still in staging. -/
namespace VeriTile.Dist.Protocol

/-- Protocol action boundaries run an identity segment owned by the participant. -/
def idleSegment (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

namespace Examples

/-- The concrete S1.5 cell store used by the small clients below. -/
def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def exampleState : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

def exampleEnv (w : CellWrites) : Launch Unit where
  program a := ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm _ := true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

end Examples

end VeriTile.Dist.Protocol
