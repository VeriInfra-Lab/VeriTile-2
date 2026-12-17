import bench.dist.moe.all_to_all_single_2d.Proofs.SenderJudgment
import tests.lean.dist.D1SenderPrelude
import tests.lean.dist.D1GridJudgment

/-! #1472. Five ranks, two physical send CTAs per rank. One issuer's
three counted routes include an empty one. Check both fired barriers and
an input word on the last nonempty route. -/

namespace VeriTile.Tests.D1SenderRoutes
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude

set_option maxHeartbeats 1600000
set_option maxRecDepth 16000
private abbrev a : Fin five.W := ⟨1,by decide⟩
private abbrev b : Fin five.W := ⟨4,by decide⟩
private abbrev first : Fin five.W := ⟨0,by decide⟩
private abbrev gap : Fin five.W := ⟨2,by decide⟩

private noncomputable def initial : DistState :=
  { (DistState.single default) with
    numRanks := 5
    cell := fun q =>
      match q.space, q.region, q.offset with
      | .global 1, { name := "input_tensor" }, 20 => .of .bf16 (some 90)
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      | _, _, _ => .of .bf16 (some 7) }

private theorem fits (r : Fin five.W) : five.totalSend r < 2^31 := by
  change 16 < 2^31
  decide

private theorem cap : five.FitsCapacity := by
  intro s d
  change (if d.val = 2 then 0 else d.val + 2) ≤ 7
  have : d.val < 5 := d.isLt
  split <;> omega

private theorem fresh : FreshMidMarkers five.W initial := by
  intro r
  change Fin 5 at r
  fin_cases r <;> rfl

theorem routes :
    Sender.lower five a 2 0 =
      some [Grid.transfer five a 0 first,Grid.transfer five a 0 gap,Grid.transfer five a 0 b] ∧
    (Grid.transfer five a 0 gap).src = [] ∧
    (Grid.transfer five a 0 gap).completion =
      some ⟨.delivered (HostBarrier.sendAgent 1 0), .add, 1, .shmem .release⟩ ∧
    (Grid.transfer five a 0 b).src.head? = some (sendAddr a 20) ∧
    (Grid.transfer five a 0 b).dst.head? = some (recvAddr b 14) ∧
    (Grid.transfer five a 0 b).src.length = 12 :=
  ⟨Sender.lower_all five a 2 0 (by decide) (by decide) (fits a), rfl,rfl,rfl,rfl,rfl⟩

/-- The initial stale value is 7. At rank 4, rank 1's first output
row follows the six rows received from rank 0. -/
theorem staged_run
    (order : ∀ r : Fin five.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch five 2 putCellWrites (Sender.ready_all five 2 (by decide) fits)
    ∃ cs f, Run l (l.initial (Staging.ready five initial)) cs f ∧ Complete f ∧
      ¬ DataRace l f.history ∧ Grid.Covered five 2 a first f.history (midProxyOf b) ∧
      Grid.Covered five 2 a first f.history (trailProxyOf b) ∧
      (Grid.targets five.W 2 first).length = 3 ∧
      tensor (W := 5) (H := 2) f.mem "output" b (6,0) = 90 := by
  obtain ⟨_,⟨cs,f,run,done,safe⟩,_,post⟩ :=
    Sender.compiled_staged five 2 (by decide) (by decide) fits cap (by decide)
      putCellWrites initial fresh order
  have output := (post cs f run done).1 a b 0 (by decide) ⟨0, by decide⟩
  refine ⟨cs,f,run,done,safe,?_,?_,rfl,?_⟩
  · rw [Sender.launch_all five 2 _ (by decide) (by decide) fits] at run
    exact (Grid.completed_waits run done a first b (by decide)).1
  · rw [Sender.launch_all five 2 _ (by decide) (by decide) fits] at run
    exact (Grid.completed_waits run done a first b (by decide)).2
  · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      five,a,b,initial] using output

#axiomsClean fits
/--
info: Trust assumptions used by fits:
  none
-/
#guard_msgs in
#print_trust_assumptions fits

#axiomsClean cap
/--
info: Trust assumptions used by cap:
  none
-/
#guard_msgs in
#print_trust_assumptions cap

#axiomsClean fresh
/--
info: Trust assumptions used by fresh:
  none
-/
#guard_msgs in
#print_trust_assumptions fresh

#axiomsClean routes
/--
info: Trust assumptions used by routes:
  none
-/
#guard_msgs in
#print_trust_assumptions routes

#axiomsClean staged_run
/--
info: Trust assumptions used by staged_run:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions staged_run

end VeriTile.Tests.D1SenderRoutes
