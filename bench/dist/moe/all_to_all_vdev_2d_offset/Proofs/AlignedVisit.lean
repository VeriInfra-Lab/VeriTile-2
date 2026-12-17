import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBump
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedAccess
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCuts

/-! #1530. A lane visits the compiled aligned row in an arbitrary
prefix satisfying the scan invariant. Masked lanes skip the load,
and exactly the final active lane commits the warp sum. -/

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

open AlignedFire (Clean)

private theorem unchanged {width : Nat} {x : Input} {w i : Fin 32} {s f : Config Cursor}
    (skip : i.val + 1 ≠ width) (eq : f.mem.cell = s.mem.cell) :
    Effect width x w i s f :=
  ⟨fun _ _ => congrFun eq _, fun h => (skip h).elim, fun _ => eq⟩

/-- A lane's full contribution to the first barrier. Each issued event
takes two scheduler choices, including the preceding local segment. -/
theorem visit {A : Nat} (ha : 1 < A) {width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor}
    (h : Domain width x) (w i : Fin 32)
    (clean : Clean (kernel A x cells) s (tid w i)) (prev : Inv A width x (tid w i) s) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧
      Clean (kernel A x cells) f (tid w i + 1) ∧ Inv A width x (tid w i + 1) f := by
  have ht : tid w i < 1024 := by unfold tid; omega
  obtain ⟨pc,regs⟩ := prev.future (tid w i) ht le_rfl
  by_cases active : i.val < width
  · obtain ⟨cut,load,frame,out,frame',target,held,result⟩ := AlignedCuts.active ha width w i _
      x h.range (h.nonneg w) (h.fits w) (h.pad w) regs active
    obtain ⟨m,left,cm,pm,view,others,same⟩ :=
      read clean pc (prev.inputs w i active) load frame
    rw [← view] at result frame'
    have ret : Returned (afterRead (x w i) A) := Or.inr ⟨ScanBridge.siteReg (loadId Bool.false) "_result",x w i,rfl⟩
    by_cases last : i.val + 1 = width
    · rw [if_pos last] at result
      obtain ⟨n,mid,cn,pn,regn,others',value,rest⟩ :=
        write (w := w) cm pm result frame'
      have hit := AlignedArrival.after_store (cta := cta) (n := 2) (by decide) ht
        Bool.false "loc" "psum" A storage reading.values
        (slotAddr w) (total (x w) width) [] (n.mem.view (lane (tid w i)))
      obtain ⟨f,right,cf,pf,regf,others'',cells'⟩ := arrive cn pn (.inl rfl) hit rfl
      refine ⟨_,f,append left (append mid right),cf,prev.advance h.range ⟨pf,?_⟩
        (others.trans (others'.trans others'')) ?_⟩
      · rw [regf,regn]
        exact ⟨target,out.state,rfl,held⟩
      · refine ⟨fun p ne => ?_,fun _ => ?_,fun ne => (ne last).elim⟩
        · rw [cells',rest p ne,same]
        · rw [cells',value]
    · rw [if_neg last] at result
      obtain ⟨f,right,cf,pf,regf,others',cells'⟩ := arrive cm pm ret result frame'
      refine ⟨_,f,append left right,cf,prev.advance h.range ⟨pf,?_⟩
        (others.trans others') (unchanged last (cells'.trans same))⟩
      rw [regf]
      exact ⟨target,out.state,rfl,held⟩
  · obtain ⟨out,mem,target,held,result⟩ := AlignedCuts.masked ha width w i _
      x h.range (h.nonneg w) (h.fits w) (h.pad w) regs (by omega)
    obtain ⟨f,run,cf,pf,regf,others,cells'⟩ := arrive clean pc (.inl rfl) result mem
    refine ⟨_,f,run,cf,prev.advance h.range ⟨pf,?_⟩ others (unchanged (by omega) cells')⟩
    rw [regf]
    exact ⟨target,out.state,rfl,held⟩

#axiomsClean unchanged
/--
info: Trust assumptions used by unchanged:
  none
-/
#guard_msgs in
#print_trust_assumptions unchanged

#axiomsClean visit
/--
info: Trust assumptions used by visit:
  none
-/
#guard_msgs in
#print_trust_assumptions visit

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
