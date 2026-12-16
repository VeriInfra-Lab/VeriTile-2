import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedChecked
import tests.lean.dist.D2AlignedExec

/-! #1530. Fixed one-batch client at the compiled row-end cut. -/
namespace VeriTile.Tests.D2AlignedBounds
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open OffsetLayout ScanExtract AlignedRows AlignedExec AlignedBounds
open private visitNodes Advance Advance.more from VeriTile.Dist.Frontend.TritonDist.Segments
open D2AlignedExec

set_option maxRecDepth 16000
set_option maxHeartbeats 1200000

theorem last_add :
    Route.rowStart 32 16 (route.outSplits ones 0) 31 + total 16 (route.outSplits ones 0) 31 + 32 =
      1040 := by decide +kernel

theorem all_lanes :
    SafeRows 32 (oracle 16) 114 11 16 (route.outSplits ones 0) ∧
    outputFits 32 16 ∧ partialFits 32 16 ∧
    (∀ l, ∃ out : Prefix, visitNodes (args ⟨0, [0]⟩ 16 (oracle 16) l)
        [AlignedExtract.rowEndLoop (scanLayout Bool.false) 32 32 storage] (entry l) pc =
        some (Advance.more out { pc with warpStep := 43 }) ∧
      out.state.regs .int [] (reg Bool.false "prefix_inclusive") =
        some (Tile.scalar (rows 32 (oracle 16) 114 11 batch 32 l))) ∧
    ∀ j < 512, offset (rows 32 (oracle 16) 114 11 batch 32) 16 (route.outSplits ones 0) j =
      (route.localOffSpec 32 ones 0 j : Int) := by
  have head : Headroom 32 16 (route.outSplits ones 0) := by
    unfold Headroom
    rw [last_add]
    decide
  exact checked_batch route ones 0 (b := Bool.false) (A := 32) (oracle 16) storage pc
    (by decide) (by decide) (by decide) head (fun k => full_valid.index k.val k.isLt) entry ready

#axiomsClean last_add
/--
info: Trust assumptions used by last_add:
  none
-/
#guard_msgs in
#print_trust_assumptions last_add

#axiomsClean all_lanes
/--
info: Trust assumptions used by all_lanes:
  none
-/
#guard_msgs in
#print_trust_assumptions all_lanes

end VeriTile.Tests.D2AlignedBounds
