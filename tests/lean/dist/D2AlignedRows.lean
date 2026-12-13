import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLaunch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanWitnesses
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRows

/-! # D2 aligned row broadcast and padding controls (#1530)

Two two-lane tiles. The first end is 3 and the second is 8 *before* the first
padding shift. Reusing 8 at the second broadcast would miss the carry. -/

namespace VeriTile.Tests.D2AlignedRows
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset.AlignedRows
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout

def input (s e : Nat) : Nat := if e < 2 then s + e + 1 else 0
abbrev counts := p1.outSplits input 0
abbrev start := initial 2 counts

/-- Only the two indexed broadcasts are used in this arithmetic client. -/
def fixture (second : Int) : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind site _ step =>
    match kind with
    | .index => if site = 114 then (if step = 5 then 3 else second) else 0
    | _ => 0

set_option maxRecDepth 10000
set_option maxHeartbeats 2000000

theorem valid : Valid 4 (fixture 9) 114 5 start 2 := by
  refine { count := by decide, range := ?_, index := ?_ }
  · intro k hk l
    interval_cases k <;> fin_cases l <;> unfold VeriTile.Bench.AllToAllVdev2DOffset.ScanI32.FitsI32 <;> decide
  · intro k hk _ l
    interval_cases k
    · change (3 : Int) = rows 4 (fixture 9) 114 5 start 0 0
      decide
    · change (9 : Int) = rows 4 (fixture 9) 114 5 start 1 1
      decide

example (j : Nat) (h : j < 4) :
    offset (rows 4 (fixture 9) 114 5 start 2) 2 counts j = (p1.localOffSpec 4 input 0 j : Int) :=
  offset_eq_localOffSpec p1 input 0 (by decide) (by decide) valid j h

example :
    (List.range 4).map (offset (rows 4 (fixture 9) 114 5 start 2) 2 counts) = [0, 1, 4, 6] ∧
    rows 4 (fixture 9) 114 5 start 2 1 = 12 ∧
    rows 4 (fixture 8) 114 5 start 2 1 = 9 := by decide

example : ¬ Valid 4 (fixture 8) 114 5 start 2 := by
  intro bad
  have h := bad.index 1 (by decide) (bad.range 1 (by decide)) 0
  change (8 : Int) = rows 4 (fixture 8) 114 5 start 1 1 at h
  exact (by decide : (8 : Int) ≠ rows 4 (fixture 8) 114 5 start 1 1) h

example : ¬ IndexStepI32 (fixture 8) 114 5 0 (fun _ => 7) := by
  intro h
  exact (by decide : (3 : Int) ≠ 7) (h (fun _ => by change -(2^31 : Int) ≤ 7 ∧ (7 : Int) < 2^31; decide) 1)

/-- Neither allocation check implies the other. Width 33 also exercises
a partial column tile in a full final batch. -/
theorem bounds :
    (¬ outputFits 2 2 ∧ partialFits 2 2) ∧
    (outputFits 32 2 ∧ ¬ partialFits 32 2) ∧
    (¬ outputFits 3 2 ∧ ¬ partialFits 3 2) ∧
    (outputFits 16 33 ∧ partialFits 16 33) := by
  rw [outputFits_iff 2 2 (by decide), outputFits_iff 32 2 (by decide),
    outputFits_iff 3 2 (by decide), outputFits_iff 16 33 (by decide)]
  simp only [partialFits_iff]
  decide

#axiomsClean bounds

section Launch
open VeriTile.Dist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedLaunch AlignedExtract.Control ScanWitnesses

/-- In the two-rank, three-expert case a signed segment actually runs and
reaches the load of the last split. No wait or store is assumed to fire. -/
example :
    let L := launch 3 thirdTileShuffle scanCellWrites
    ∃ s hd k, Run L (L.initial (state 3)) [.agent (lane 65)] s ∧
      s.pc (lane 65) = some (.waiting hd [] k) ∧
      hd.event = .access .load ⟨.global 0, "out", 5⟩ (.atomic .gpu .relaxed) :=
  reaches_first (by decide : 65 < 1024) (last_input_start _)

example :
    let L := launch 2 thirdTileShuffle scanCellWrites
    ∃ s hd k, Run L (L.initial (state 2)) [.agent (lane 64)] s ∧
      s.pc (lane 64) = some (.waiting hd [] k) ∧ hd.event = arrival :=
  reaches_first (by decide : 64 < 1024) (invalid_tile_start _ _)

example : (launch 2 thirdTileShuffle scanCellWrites).start (lane 1024) = none := by
  simp [launch, lane]

end Launch

#axiomsClean valid
end VeriTile.Tests.D2AlignedRows
