import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedStoreRun
import tests.lean.dist.D2AlignedWarp

/-! #1530. Inspect both the committed partial-sum cell and the lane's
exclusive-prefix register. The masked neighbor prepares an arrival
without a load or store. No barrier wait fires in these prefixes. -/
namespace VeriTile.Tests.D2AlignedStore
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedLaunch (cta lane start)
open AlignedFirstRun (state storage oracle)
open AlignedArrival (arrival nextPC)
open AlignedStoreRun (Committed vector sh)
open AlignedRow (total)
open AlignedEntry (args)
open AlignedExec (reg)
open private checksum from tests.lean.dist.D2AlignedWarp

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

theorem half_row (cells : CellWrites) :
    Committed 16 1007 511 31 7560 8072 cells := by
  have h := AlignedStoreRun.last 16 31 15 (by decide) rfl cells
  have pre : total (vector 16 31) (15 : Fin 32).val = 7560 := by
    have e : 2 * total (vector 16 31) (15 : Fin 32).val = 15120 :=
      checksum 16 15 (by decide) (by decide)
    omega
  have inc : total (vector 16 31) 16 = 8072 := by
    have e : 2 * total (vector 16 31) 16 = 16144 := checksum 16 16 (by decide) (by decide)
    omega
  rw [pre, inc] at h
  exact h

theorem full_row (cells : CellWrites) :
    Committed 32 1023 1023 31 31248 32272 cells := by
  have h := AlignedStoreRun.last 32 31 31 (by decide) rfl cells
  have pre : total (vector 32 31) (31 : Fin 32).val = 31248 := by
    have e : 2 * total (vector 32 31) (31 : Fin 32).val = 62496 :=
      checksum 32 31 (by decide) (by decide)
    omega
  have inc : total (vector 32 31) 32 = 32272 := by
    have e : 2 * total (vector 32 31) 32 = 64544 := checksum 32 32 (by decide) (by decide)
    omega
  rw [pre, inc] at h
  exact h

theorem adjacent :
    ∃ out : Prefix, out.state.regs .int [] (reg Bool.false "prefix_target") =
      some (Tile.scalar (8072 : Int)) ∧
      (start 32 2).prepare (args cta 16 (oracle (sh 16)) 1008) ((state 16).view (lane 1008)) =
        some ⟨out, some (arrival cta, nextPC cta Bool.false "loc" "psum" 2 storage)⟩ := by
  obtain ⟨out,excl,skip⟩ := D2AlignedWarp.masked
  exact ⟨out,excl,skip.trans (AlignedArrival.visit (t := 1008) (by decide)
    Bool.false "loc" "psum" 2 storage out)⟩

theorem next_wait (s : BlockState) :
    let a := args cta 16 (oracle (sh 16)) 1007
    let r := nextPC cta Bool.false "loc" "psum" 2 storage
    (r.resume (arrival cta) [none]).prepare a s =
      some ⟨⟨s, []⟩, some (AlignedArrival.pending cta, { r with work := r.work.tail })⟩ := by
  intro a r
  change r.prepare a s = _
  have enter : r.enter s = some s := rfl
  simp [Cursor.prepare, a, args, Agent.cta?, Agent.rankOf, enter, cta]
  rfl

#axiomsClean half_row
/--
info: Trust assumptions used by half_row:
  none
-/
#guard_msgs in
#print_trust_assumptions half_row

#axiomsClean full_row
/--
info: Trust assumptions used by full_row:
  none
-/
#guard_msgs in
#print_trust_assumptions full_row

#axiomsClean adjacent
/--
info: Trust assumptions used by adjacent:
  none
-/
#guard_msgs in
#print_trust_assumptions adjacent

#axiomsClean next_wait
/--
info: Trust assumptions used by next_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions next_wait

end VeriTile.Tests.D2AlignedStore
