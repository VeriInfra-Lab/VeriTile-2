import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedInput
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedFirstRun
import tests.lean.dist.D2AlignedExec

/-! #1530. At thread 1023 the last row uses its final cell for width 32.
For width 16, thread 1008 lies exactly at the mask boundary of that row. -/
namespace VeriTile.Tests.D2AlignedInput
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open ScanExtract ScanExec AlignedExtract AlignedEntry AlignedLoad AlignedInput
open AlignedExec (reg)
open D2AlignedExec (storage oracle)
open private visitWork Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private abbrev cta : Cta := ⟨0, [0]⟩
private def entry (b : Bool) (A : Nat) : Cursor :=
  { work := [.code (v1CompiledAlignedNodes .bf16 "prof" "in" "out" "loc" "psum" "sig"
      "recv" "send" 16 32 A 32 (!b) b)], wholeSimt := Bool.true }

private def root (width : Nat) : BlockState :=
  (Control.initial 32).setReg "M" .nat [] (Tile.scalar width)

theorem last_active (l : Launch Cursor) (m : Machine)
    (typed : (m.mem.cell ⟨.global 0, "out", 1023⟩).1 = .int) :
    let q : Addr := ⟨.global 0, "out", 1023⟩
    let g := loadSiteGroup (loadId Bool.true) q
    let pc := resumePC Bool.true "loc" "psum" 32 storage
    ∃ cut : Prefix, (entry Bool.true 32).prepare (args cta 32 (oracle 0) 1023) (root 32) =
        some ⟨cut, some (g,pc)⟩ ∧
      Fire l m ⟨.thread cta 0 1023, .access .load q (.atomic .gpu .relaxed), .noValue⟩
        m.mem m.pending (some (m.mem.cell q)) ∧
      ∃ v : Int, (m.mem.cell q).readAs .int = some v ∧
        ∃ entered out, (pc.resume g [some (m.mem.cell q)]).enter cut.state = some entered ∧
          Prefix.run ⟨entered,[]⟩ (resultCode Bool.true) = some out ∧
          out.state.regs .int [] (reg Bool.true "val") = some (Tile.scalar v) := by
  have both := compiled_input .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 32 Bool.false Bool.true cta 32 (oracle 0) 32 1023 (root 32)
    (by decide) (by decide) (by decide) (by decide) rfl rfl rfl rfl
  obtain ⟨_,cut,prepared,read⟩ := both.1 (by decide)
  exact ⟨cut,prepared,read l m typed⟩

theorem first_masked :
    ∃ out : Prefix, out.state.regs .int [] (reg Bool.false "val") = some (Tile.scalar 0) ∧
      (entry Bool.false 2).prepare (args cta 16 (oracle 0) 1008) (root 16) =
        visitWork (args cta 16 (oracle 0) 1008) (shuffleWork Bool.false "loc" "psum" 2 storage)
          out bodyPC := by
  have both := compiled_input .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 2 Bool.true Bool.false cta 16 (oracle 0) 16 1008 (root 16)
    (by decide) (by decide) (by decide) (by decide) rfl rfl rfl rfl
  exact both.2 (by decide)

/-- Actual two-choice runs on the last active lane at both extremes.
The cell values distinguish the last address from its predecessor. -/
theorem scheduled (sh : AlignedLaunch.Shuffle) (cells : CellWrites) :
    AlignedFirstRun.Observed 16 1007 511 512 sh cells ∧
    AlignedFirstRun.Observed 32 1023 1023 1024 sh cells :=
  ⟨AlignedFirstRun.last_input sh cells, AlignedFirstRun.full_last_input sh cells⟩

#axiomsClean scheduled
/--
info: Trust assumptions used by scheduled:
  none
-/
#guard_msgs in
#print_trust_assumptions scheduled

#axiomsClean last_active
/--
info: Trust assumptions used by last_active:
  none
-/
#guard_msgs in
#print_trust_assumptions last_active

#axiomsClean first_masked
/--
info: Trust assumptions used by first_masked:
  none
-/
#guard_msgs in
#print_trust_assumptions first_masked

end VeriTile.Tests.D2AlignedInput
