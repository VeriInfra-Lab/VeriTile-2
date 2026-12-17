import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBump
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedMarch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondPass

/-! D2 (#1530). Reach and fire the second CTA arrival on both paths.
Warp zero resumes after the aligned store with shuffle step 43. The
other warps bypass the scan and arrive with shuffle step 6. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge
open AlignedLaunch (cta lane)
open AlignedEntry (args bodyPC)
open AlignedFirstRun (storage)
open AlignedFire (Clean)
open private visitWork visitNodes visitNode visitSite lowerSite lowerExtra
  from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

private theorem stored_arrival {A : Nat} (o : WarpPremiseOracle) {t : Nat} (ht : t < 32)
    (s : BlockState) :
    (afterSecondStore A).prepare (args cta 2 o t) s =
      some ⟨⟨s,[]⟩,some (secondArrival,barrier2 A t)⟩ := by
  let pc := { secondPC with warpStep := 43 }
  let id := (scanLayout Bool.false).siteBase + 19 + 21
  have bound : t < 1024 := by omega
  have enter : (afterSecondStore A).enter s = some s := rfl
  have start : (afterSecondStore A).prepare (args cta 2 o t) s =
      visitWork (args cta 2 o t) (.code [] :: .code [] :: secondTail A) ⟨s,[]⟩ pc := by
    simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, bound, enter]
    rfl
  have split : (secondBody A).drop 2 = .site (mkSyncSite id storage) :: (secondBody A).drop 3 := rfl
  have cut : lowerSite (args cta 2 o t) pc s (mkSyncSite id storage) =
      some ({pc with ctaPhase := 2}, [.emit secondArrival, .emit secondPending]) := by
    simp [lowerSite, lowerExtra, mkSyncSite, args, pc, secondPC, AlignedPartial.pc, bodyPC,
      LanguageExtra.Call.lower, LanguageExtra.Barrier.events, bound, secondArrival, secondPending]
    exact ⟨rfl, rfl⟩
  rw [start,secondTail,split]
  simp [visitWork,visitNodes,visitNode,visitSite,cut,barrier2,ht,secondBarrier]
  simp [pc]

/-- The two scheduler choices commit exactly one arrival, retaining
the exclusive target, other lanes' registers and all memory cells. -/
theorem arrive2 {A : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor} {j : Nat}
    (clean : Clean (kernel A x cells) s j) (w i : Fin 32)
    (ready : if w.val = 0 then s.pc (lane (tid w i)) = some (.ready (afterSecondStore A))
      else SecondInput w i (s.mem.view (lane (tid w i))) ∧
        s.pc (lane (tid w i)) = some (.ready (released A))) :
    ∃ f, Run (kernel A x cells) s [.agent (lane (tid w i)),.agent (lane (tid w i))] f ∧
      Clean (kernel A x cells) f (j+1) ∧ f.pc (lane (tid w i)) = some (.ready (barrier2 A (tid w i))) ∧
      carried Bool.false (f.mem.view (lane (tid w i))).regs =
        carried Bool.false (s.mem.view (lane (tid w i))).regs ∧
      Others (tid w i) s f ∧ f.mem.cell = s.mem.cell := by
  let o := reading.values
  by_cases zero : w.val = 0
  · rw [if_pos zero] at ready
    have lt : tid w i < 32 := by unfold tid; omega
    have cut := stored_arrival (A := A) o lt (s.mem.view (lane (tid w i)))
    obtain ⟨f,run,post,pc,regs,rest,mem⟩ := arrive clean ready (.inl rfl) cut rfl
    exact ⟨f,run,post,pc,by rw [regs],rest,mem⟩
  · rw [if_neg zero] at ready
    obtain ⟨out,cut,frame,_,keep⟩ := second_skip (A := A) o ready.1 zero
    obtain ⟨f,run,post,pc,regs,rest,mem⟩ := arrive clean ready.2 (.inl rfl) cut frame
    have notFirst : ¬ tid w i < 32 := by unfold tid; omega
    have same : barrier2 A (tid w i) = secondBarrier A := by
      unfold barrier2
      rw [if_neg notFirst]
      rfl
    exact ⟨f,run,post,by rw [same]; exact pc,by rw [regs]; exact keep,rest,mem⟩

#axiomsClean stored_arrival
/--
info: Trust assumptions used by stored_arrival:
  none
-/
#guard_msgs in
#print_trust_assumptions stored_arrival

#axiomsClean arrive2
/--
info: Trust assumptions used by arrive2:
  none
-/
#guard_msgs in
#print_trust_assumptions arrive2

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
