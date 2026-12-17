import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSweep
import tests.lean.dist.D2AlignedWarp
import tests.lean.dist.FetchAddObservation

/-! #1530. Two ranks, 32 rows and 16 or 32 columns. Read the last
warp's committed partial, the last active lane's register and its
neighbor's wait in a single common run. -/

namespace VeriTile.Tests.D2AlignedBarrier
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedBatch AlignedRow
open AlignedLaunch (cta lane)
open AlignedStoreRun (vector)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private fits from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedStoreRun
open private checksum from tests.lean.dist.D2AlignedWarp

set_option maxHeartbeats 1800000
set_option maxRecDepth 16000

def fixture (width : Nat) : DistState :=
  { AlignedFirstRun.state width with numRanks := 2 }

theorem domain (width : Nat) (hw : 16 ≤ width ∧ width ≤ 32) :
    Domain width (vector width) := by
  refine ⟨hw,?_,fits width hw.2,?_⟩
  · intro w j
    unfold vector
    split <;> omega
  · intro w j hj
    exact if_neg (by omega)

theorem entry (width : Nat) : Entry width (vector width) (fixture width) := by
  refine ⟨rfl,?_,fun _ _ => rfl⟩
  intro w i hi
  unfold vector
  rw [if_pos hi]
  rfl

theorem disabled :
    let l := kernel 2 (vector 16) putCellWrites
    ∃ cs s, Run l (l.initial (fixture 16)) cs s ∧
      Counter.value l.initialCount s.trace (.phase cta 0) = 1023 ∧
      s.pc (lane 0) = some (.ready (barrier 2)) ∧
      ¬ Fire l s.toMachine ((AlignedArrival.pending cta).head.emission (lane 0))
        s.mem s.pending none := by
  obtain ⟨cs,s,run,cl,pc,_,stop⟩ := before_last (by decide : 1 < 2) putCellWrites (domain 16 (by decide)) (entry 16)
  exact ⟨cs,s,run,cl.2.2,pc,stop _ _ _⟩

theorem padded :
    let l := kernel 2 (vector 16) putCellWrites
    ∃ cs f, Run l (l.initial (fixture 16)) cs f ∧
      Counter.value l.initialCount f.trace (.phase cta 0) = 1024 ∧
      (∀ t < 1024, Waited f t) ∧
      f.mem.cell ⟨.global 0,"psum",31⟩ = .of .int 8072 ∧
      (f.mem.view (lane 1007)).regs .int [] dest = some (Tile.scalar (7560 : Int)) ∧
      (f.mem.view (lane 1008)).regs .int [] dest = some (Tile.scalar (8072 : Int)) := by
  obtain ⟨cs,f,run,clean,_,allWait,stores,regs⟩ :=
    first_barrier (by decide : 1 < 2) putCellWrites (domain 16 (by decide)) (entry 16)
  have pre : total (vector 16 31) 15 = 7560 := by
    have e : 2 * total (vector 16 31) 15 = 15120 := checksum 16 15 (by decide) (by decide)
    omega
  have inc : total (vector 16 31) 16 = 8072 := by
    have e : 2 * total (vector 16 31) 16 = 16144 := checksum 16 16 (by decide) (by decide)
    omega
  exact ⟨cs,f,run,clean.2.2,fun t lt => (allWait t lt).1,inc ▸ stores 31,
    pre ▸ regs 31 15,inc ▸ regs 31 16⟩

theorem all_active :
    let l := kernel 2 (vector 32) putCellWrites
    ∃ cs f, Run l (l.initial (fixture 32)) cs f ∧ Waited f 1023 ∧
      f.pc (lane 1023) = some (.ready (released 2)) ∧
      f.mem.cell ⟨.global 0,"psum",31⟩ = .of .int 32272 := by
  obtain ⟨cs,f,run,_,_,allWait,stores,_⟩ :=
    first_barrier (by decide : 1 < 2) putCellWrites (domain 32 (by decide)) (entry 32)
  have inc : total (vector 32 31) 32 = 32272 := by
    have e : 2 * total (vector 32 31) 32 = 64544 := checksum 32 32 (by decide) (by decide)
    omega
  exact ⟨cs,f,run,(allWait 1023 (by decide)).1,(allWait 1023 (by decide)).2,inc ▸ stores 31⟩

#axiomsClean domain
/--
info: Trust assumptions used by domain:
  none
-/
#guard_msgs in
#print_trust_assumptions domain

#axiomsClean entry
/--
info: Trust assumptions used by entry:
  none
-/
#guard_msgs in
#print_trust_assumptions entry

#axiomsClean disabled
/--
info: Trust assumptions used by disabled:
  none
-/
#guard_msgs in
#print_trust_assumptions disabled

#axiomsClean padded
/--
info: Trust assumptions used by padded:
  none
-/
#guard_msgs in
#print_trust_assumptions padded

#axiomsClean all_active
/--
info: Trust assumptions used by all_active:
  none
-/
#guard_msgs in
#print_trust_assumptions all_active

end VeriTile.Tests.D2AlignedBarrier
