import bench.dist.tutorials.T04.Proofs.HostGeometry

/-! K6 b1's source projection, on the two reciprocal CTAs and both modes.
The thread roster and its counter are checked independently of host readback. -/
namespace VeriTile.Tests.T04IssuerQuiet
open VeriTile.Dist VeriTile.Bench.T04 VeriTile.Dist.Frontend.TritonDist
open IssuerQuiet
set_option maxRecDepth 12000
set_option maxHeartbeats 1200000
private def sample (combine : Bool) := Repaired.sample combine Bool.false Bool.true

/-- Thread 0, a different warp, and the last participant all wait for exactly
this issuing CTA's copies. The single source fence precedes these waits and
the second CTA barrier follows. -/
theorem source_and_roster (combine : Bool) :
    ∃ cut, run (sample combine) = some cut ∧ cut.threadWaits.length = 512 ∧
      (∀ i : Fin 512, cut.threadWaits[i.val]? = some
        ⟨.thread ⟨0,[1]⟩ 0 i.val,.wait (.delivered (.cta ⟨0,[1]⟩)) .ge
          (if combine then 1 else 2) (.shmem .acquire),.noValue⟩) ∧
      (cut.beforeQuiet.getLast?).map SiteEvent.event = some (.fence (.shmem .release)) ∧
      (cut.afterQuiet.head?).map SiteEvent.event =
        some (.bump ⟨.phase ⟨0,[1]⟩ 0, .add, 1, .atomic .cta .release⟩) := by
  rw [show run (sample combine) = _ from quoted_cut combine Bool.false Bool.true]
  refine ⟨_,rfl,(all_threads _ 0).1,?_,?_,?_⟩
  · intro i
    exact (all_threads _ i).2.trans (by cases combine <;> rfl)
  · cases combine <;> rfl
  · cases combine <;> rfl

-- Omitting the second dispatch NBI or charging its completion to lane zero
-- invalidates the b1 guard and cannot make a one-delivery prefix sufficient.
example : lower (sample Bool.false)
    [.mk (.initiate (Repaired.dataPut (sample Bool.false))) none,
     .mk (.fence (.shmem .release)) none] = none := by rfl'
example : lower (sample Bool.true)
    [.mk (.initiate {Repaired.dataPut (sample Bool.true) with
      completion := some ⟨.delivered (.thread ⟨0,[1]⟩ 0 0),.add,1,.shmem .release⟩}) none,
     .mk (.fence (.shmem .release)) none] = none := by rfl'
/-- On the first host combine the chosen columns are row three of PE1.
Both directions use EQ3 on the peer flag, while the small EQ2 scheduler
witness describes a separate run. -/
theorem combine_columns (i : Fin 2) :
    ∃ t, (HostGeometry.visits Bool.true Bool.false).bind (·[2]?) = some (.mk (.initiate t) none) ∧
      t.src[i.val]? = some ⟨.global 0, "src", 512 + i.val⟩ ∧
      t.dst[i.val]? = some ⟨.global 1, "dst", 384 + i.val⟩ := by
  obtain ⟨t,issued,source,dest,_,_⟩ := HostGeometry.two_columns Bool.true i
  refine ⟨t,issued,source.trans ?_,dest.trans ?_⟩ <;> fin_cases i <;> rfl

example : ((HostGeometry.visits Bool.true Bool.true).bind (·[7]?)).map SiteEvent.event ≠
    some (.wait (.word ⟨.global 1,"flag",0⟩) .eq 2 (.shmem .acquire)) := by
  rw [HostGeometry.combine_signal_pair.2]
  decide

#axiomsClean combine_columns
#axiomsClean source_and_roster
end VeriTile.Tests.T04IssuerQuiet
