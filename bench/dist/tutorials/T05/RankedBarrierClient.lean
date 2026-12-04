import bench.dist.tutorials.T05.Proofs.ActiveBarrier

namespace VeriTile.Tests.T05RankedBarrier
open VeriTile.Dist VeriTile.Bench.T05 VeriTile.Bench.T05.RankedBarrier

private def outgoing : Counter := .word ⟨.global 3,"flag",2⟩
private def incoming : Counter := .word ⟨.global 2,"flag",3⟩
private def joinCounter : Counter := .phase ⟨2,[0]⟩ 0

set_option maxRecDepth 24000 in
/-- Evaluate the imported public entry on nonzero, distinct ranks and offsets.
The fourth prepare emits the join; the final prepare confirms termination. -/
theorem fourRankTrace :
    sourceEvents (2 : Fin 4) 3 = some
      [(.wait outgoing .eq 0 (.atomic .sys .relaxed),
          [.bump ⟨outgoing,.set,1,.atomic .sys .release⟩]),
       (.wait incoming .eq 1 (.atomic .sys .acquire),
          [.bump ⟨incoming,.set,0,.atomic .sys .relaxed⟩]),
       (.bump ⟨joinCounter,.add,1,.atomic .cta .release⟩,[]),
       (.wait joinCounter .ge 128 (.atomic .cta .acquire),[])] := by rfl'

/-- A nonparticipating physical lane still executes both CTA operations. -/
theorem firstInactive :
    sourceEvents (2 : Fin 4) 4 = some
      [(.bump ⟨joinCounter,.add,1,.atomic .cta .release⟩,[]),
       (.wait joinCounter .ge 128 (.atomic .cta .acquire),[])] := by
  rw [laneEvents (rows := 1) (cols := 1)]
  rfl

#axiomsClean fourRankTrace
#axiomsClean firstInactive
end VeriTile.Tests.T05RankedBarrier
