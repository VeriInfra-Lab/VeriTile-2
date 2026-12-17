import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

/-! D2 (#1530). Connect the cursor resumed after the active row load
to the same shuffle continuation used by the masked branch. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedResume
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExec AlignedEntry AlignedLoad
open AlignedExec (Storage)
open private visitWork visitNodes visitNode Prefix.run
  from VeriTile.Dist.Frontend.TritonDist.Segments

/-- Once the returned cell has entered the lane and the result assignment
has run, preparing the resumed cursor evaluates exactly the shuffle suffix.
The suffix may itself fail. -/
theorem prepared {b : Bool} {loc psum : RegionName} {A : Nat} {st : Storage}
    {q : Addr} {cell : MemCell} {cta : Cta} {n t : Nat} {o : WarpPremiseOracle}
    {s entered : BlockState} {out : Prefix}
    (rank : cta.rank < n) (ht : t < 1024)
    (enter : ((resumePC b loc psum A st).resume (loadSiteGroup (loadId b) q)
      [some cell]).enter s = some entered)
    (run : Prefix.run ⟨entered, []⟩ (resultCode b) = some out) :
    ((resumePC b loc psum A st).resume (loadSiteGroup (loadId b) q) [some cell]).prepare
      (args cta n o t) s =
      visitWork (args cta n o t) (shuffleWork b loc psum A st) out bodyPC := by
  simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, rank, ht, enter]
  change visitWork (args cta n o t) (.code [.code (resultCode b)] ::
    shuffleWork b loc psum A st) ⟨entered, []⟩ bodyPC = _
  simp [visitWork, visitNodes, visitNode, run, args]

#axiomsClean prepared
/--
info: Trust assumptions used by prepared:
  none
-/
#guard_msgs in
#print_trust_assumptions prepared

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedResume
