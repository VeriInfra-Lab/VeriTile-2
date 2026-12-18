import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondWarp
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondStore
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondResume
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSums

/-! #1530. The second phase of the one-batch aligned cursor at rank zero.
The scalar read from the phase-one slot is an input to the continuation.
The emitted store contains the next aligned row start. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedExec (reg)
open AlignedArrival (arrival pending nextPC)

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

open OffsetLayout
open AlignedOracle (sums)
open AlignedRows (rows)
open AlignedExec (site)
open private visitWork visitNodes Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private append_more from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow

def afterSecondStore (A : Nat) : Cursor :=
  { rowEndPC with warpStep := 43, work := [.code [],.code []] ++ secondTail A }

theorem to_store {A width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {counts : Nat → Nat}
    {i : Fin 32} {s : BlockState} (ha : 1 < A) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts) (ready : SecondReady i s) :
    let o := reading.values
    ∃ out : Prefix,
      (loaded A i (total (x i) width)).prepare (args cta 2 o i.val) s =
        some ⟨out, some (storeSiteGroup secondStoreId (slotAddr i)
          (Route.rowStart A width counts (i.val + 1) : Int), afterSecondStore A)⟩ ∧
      out.state.mem = s.mem ∧ carried Bool.false out.state.regs = carried Bool.false s.regs := by
  intro o
  rw [← (row_sums h mc i).1]
  obtain ⟨ev,enter,regs,keep,mem,val⟩ := second_enter (A := A) ready o (sums x i)
  obtain ⟨nn,lim,valid,_⟩ := second_bounds ha h mc head
  obtain ⟨mid,first,entry,len,keep',mem'⟩ :=
    second_warp (b := Bool.false) (cta := cta) (n := 2) (ev := ev) (i := i)
      (by decide) rfl "loc" "psum" A storage o (sums x) nn lim
      reading.keys.totals val regs.batch regs.tiles regs.num regs.lane
  rw [scan_sums h mc _ i.isLt] at entry
  obtain ⟨out,mem'',keep'',last⟩ := second_store ha o i width counts valid mid entry len
  have endValue : rows A o (site Bool.false) 11 (AlignedRows.initial width counts) 32 i =
      (Route.rowStart A width counts (i.val + 1) : Int) := by
    rw [AlignedRows.rows_invariant ha valid 32 le_rfl i, if_pos i.isLt]
  rw [endValue] at last
  refine ⟨out,?_,mem''.trans (mem'.trans mem),keep''.trans (keep'.trans keep)⟩
  rw [enter]
  let ns := secondRest Bool.false "loc" "psum" A storage
  have join := append_more first (ns.drop 5)
  rw [show (secondRest Bool.false "loc" "psum" A storage).take 5 ++ ns.drop 5 = ns from
    List.take_append_drop 5 ns] at join
  have cut : visitNodes (args cta 2 o i.val) ns ev secondPC =
      some (Advance.cut out (storeSiteGroup secondStoreId (slotAddr i)
        (Route.rowStart A width counts (i.val+1) : Int))
        {rowEndPC with warpStep := 43, work := [.code [],.code []]}) := join.trans last
  change visitWork _ (.code ns :: secondTail A) ev secondPC = _
  rw [visitWork,cut]
  rfl

#axiomsClean to_store
/--
info: Trust assumptions used by to_store:
  none
-/
#guard_msgs in
#print_trust_assumptions to_store

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
