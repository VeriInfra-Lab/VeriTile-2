import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

/-! #1530. Connect the compiled V1 scan entry to the row input.
Only active lanes request a load. Inactive lanes enter the shuffle
continuation with zero and do not require a typed cell. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedInput
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedExtract AlignedEntry AlignedLoad
open AlignedExec (reg Storage)
open private visitWork Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments

/-- At the first row, the active case specifies the address and the
resume value for any integer-tagged input. The inactive case factors
out the masked load, without assuming the later shuffle succeeds. -/
theorem compiled_input (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E A : Nat)
    (rankInRow b : Bool) (cta : Cta) (n : Nat) (o : WarpPremiseOracle)
    (width t : Nat) (s : BlockState)
    (rank : cta.rank < n) (ht : t < 1024) (ha : 1 < A) (hw : 16 ≤ width ∧ width ≤ 32)
    (lane : o.laneId ((scanLayout b).siteBase + 3) t 0 = t % 32)
    (hm : s.regs .nat [] "M" = some (Tile.scalar width))
    (hn : s.regs .nat [] "N" = some (Tile.scalar 32))
    (ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))) :
    let st := v1SourceStorage payloadType prof ins outs loc psum sig recv send
    let q := address cta outs width t
    let g := loadSiteGroup (loadId b) q
    let pc := resumePC b loc psum A st
    let start : Cursor :=
      { work := [.code (v1CompiledAlignedNodes payloadType prof ins outs loc psum
          sig recv send stride E A 32 rankInRow b)], wholeSimt := Bool.true }
    let first := start.prepare (args cta n o t) s
    (t % 32 < width → offset width t < 32 * width ∧
      ∃ cut : Prefix, first = some ⟨cut, some (g,pc)⟩ ∧
        ∀ (l : Launch Cursor) (m : Machine), (m.mem.cell q).1 = .int →
          Fire l m ⟨.thread cta 0 t, g.head.event, .noValue⟩ m.mem m.pending
            (some (m.mem.cell q)) ∧
          ∃ v : Int, (m.mem.cell q).readAs .int = some v ∧
            ∃ entered out, (pc.resume g [some (m.mem.cell q)]).enter cut.state = some entered ∧
              Prefix.run ⟨entered,[]⟩ (resultCode b) = some out ∧
              out.state.regs .int [] (reg b "val") = some (Tile.scalar v)) ∧
    (width ≤ t % 32 → ∃ out : Prefix,
      out.state.regs .int [] (reg b "val") = some (Tile.scalar 0) ∧
      first = visitWork (args cta n o t) (shuffleWork b loc psum A st) out bodyPC) := by
  obtain ⟨ev, ready, prepared⟩ := compiled_entry payloadType prof ins outs loc psum sig recv send
    stride E A rankInRow b cta n o width t s rank ht ha hw lane hm hn ptr
  let st := v1SourceStorage payloadType prof ins outs loc psum sig recv send
  have range : 0 < width ∧ width ≤ 32 := ⟨by omega, hw.2⟩
  constructor
  · intro active
    obtain ⟨bound, cut, h⟩ := active_load ready range ht active cta n o loc psum A st
    refine ⟨bound, cut, prepared.trans h, ?_⟩
    intro l m typed
    exact read_cell l m _ _ typed b loc psum A st cut.state
  · intro masked
    obtain ⟨out, zero, skip⟩ := inactive_work ready range ht masked cta n o loc psum A st
    exact ⟨out, zero, prepared.trans skip⟩

#axiomsClean compiled_input
/--
info: Trust assumptions used by compiled_input:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_input

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedInput
