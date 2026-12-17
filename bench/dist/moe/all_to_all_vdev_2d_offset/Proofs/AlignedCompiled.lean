import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedKeys
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedResume

/-! #1530. First-row observations through Cursor.prepare on the compiled
aligned scan and on the resumed cursor. No assertion about later phases. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedCompiled
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanBridge ScanI32 ScanExec AlignedExtract AlignedEntry AlignedLoad
open private visitWork from VeriTile.Dist.Frontend.TritonDist.Segments
open AlignedRow (Result)

/-- The oracle supplies five shuffles for each row, with padding zero.
For an active lane, link the vector element to the actual returned cell.
For a masked lane no cell is needed. -/
theorem row (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E A : Nat)
    (rankInRow b : Bool) (cta : Cta) (n width : Nat) (warp lane : Fin 32)
    (s : BlockState) (x : Fin 32 → WarpVec Int)
    [reading : AlignedOracle.Reading b A x]
    (rank : cta.rank < n) (pid : cta.pid.length = 1) (ha : 1 < A) (hw : 16 ≤ width ∧ width ≤ 32)
    (nn : ∀ j, 0 ≤ x warp j) (lim : warpTotalInt (x warp) < (2 ^ 31 : Int))
    (pad : ∀ j : Fin 32, width ≤ j.val → x warp j = 0)
    (hm : s.regs .nat [] "M" = some (Tile.scalar width))
    (hn : s.regs .nat [] "N" = some (Tile.scalar 32))
    (ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))) :
    let t := warp.val * 32 + lane.val
    let a := args cta n reading.values t
    let st := v1SourceStorage payloadType prof ins outs loc psum sig recv send
    let q := address cta outs width t
    let g := loadSiteGroup (loadId b) q
    let pc := resumePC b loc psum A st
    let start : Cursor :=
      { work := [.code (v1CompiledAlignedNodes payloadType prof ins outs loc psum
          sig recv send stride E A 32 rankInRow b)], wholeSimt := Bool.true }
    let first := start.prepare a s
    let finish := Result a b loc psum A st width warp lane (x warp) s.mem
    (lane.val < width → offset width t < 32 * width ∧
      ∃ cut : Prefix, first = some ⟨cut, some (g,pc)⟩ ∧
        ∀ (l : Launch Cursor) (m : Machine), (m.mem.cell q).1 = .int →
          (m.mem.cell q).readAs .int = some (x warp lane) →
          Fire l m ⟨.thread cta 0 t, g.head.event, .noValue⟩ m.mem m.pending
            (some (m.mem.cell q)) ∧
          finish ((pc.resume g [some (m.mem.cell q)]).prepare a cut.state)) ∧
    (width ≤ lane.val → finish first) := by
  intro t a st q g pc start first finish
  have ht : t < 1024 := by unfold t; omega
  have laneId : t % 32 = lane.val := by unfold t; omega
  obtain ⟨ev, ready, mem, prepared⟩ := compiled_entry_mem payloadType prof ins outs loc psum
    sig recv send stride E A rankInRow b cta n reading.values width t s rank ht ha hw rfl hm hn ptr
  have range : 0 < width ∧ width ≤ 32 := ⟨by omega, hw.2⟩
  have continueRow {out : Prefix} (live : Live b width t (x warp lane) out.state)
      (frame : out.state.mem = s.mem) :
      finish (visitWork a (shuffleWork b loc psum A st) out bodyPC) := by
    have step := AlignedRow.execute (ev := out) (lane := lane) rank pid loc psum A st reading.values
      hw.1 hw.2 (x warp) nn lim (reading.keys.first warp) live
    rw [frame] at step
    exact step
  constructor
  · intro active
    obtain ⟨bound, cut, before, regs, hit⟩ := active_load_regs ready range ht
      (by omega) cta n reading.values loc psum A st
    refine ⟨bound, cut, prepared.trans hit, ?_⟩
    intro l m typed cell
    obtain ⟨fire,v,read,entered,out,enter,run,live,frame⟩ :=
      read_cell_live l m (.thread cta 0 t) q typed b loc psum A st cut.state regs
    have eq := Option.some.inj (read.symm.trans cell)
    subst v
    exact ⟨fire, (AlignedResume.prepared (o := reading.values) rank ht enter run).symm ▸
      continueRow (out := out) live (frame.trans (before.trans mem))⟩
  · intro masked
    obtain ⟨out, live, frame, skip⟩ := inactive_work_live ready range ht
      (by omega) cta n reading.values loc psum A st
    have eq : first = _ := prepared.trans skip
    rw [eq]
    apply continueRow (out := out) _ (frame.trans mem)
    rw [pad lane masked]
    exact live

#axiomsClean row
/--
info: Trust assumptions used by row:
  none
-/
#guard_msgs in
#print_trust_assumptions row

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedCompiled
