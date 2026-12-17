import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveReplay
import tests.lean.dist.D1SenderRoutes

/-! #1472. Three BF16 columns in a four-column tile give a 512-row
tile height. Cross the row boundary, skip an empty source, and check
the first untouched output. Then replay the five-rank launch. -/

namespace VeriTile.Tests.D1ReceiveGrid
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout Receive SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first fits cap initial fresh from tests.lean.dist.D1SenderRoutes

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private def three : Params :=
  ⟨3,513,3,fun s _ => if s.val = 0 then 1 else if s.val = 1 then 0 else 513⟩

private abbrev d : Fin three.W := ⟨1,by decide⟩
private abbrev last : Fin three.W := ⟨2,by decide⟩

private theorem safe : ∀ s, Shape three d s 512 4 := by
  apply shapes (by decide) (by decide) (by decide) (by decide) _ (by decide)
  intro s t
  change Fin 3 at s
  fin_cases s <;> decide +revert

theorem boundary (recv old : Buffer) (order : List (Fin three.W))
    (perm : order.Perm (List.finRange three.W)) :
    trips (three.count last d) 512 = 2 ∧
    ∃ out, grid three d 512 4 order recv old = some out ∧
      out 0 = CopyGrid.copied (recv 0) ∧
      out 3 = CopyGrid.copied (recv 3078) ∧
      out 1538 = CopyGrid.copied (recv 4613) ∧
      out 1541 = CopyGrid.copied (recv 4616) ∧ out 1542 = old 1542 := by
  obtain ⟨out,run,h⟩ := serial safe order recv old
  have member (s : Fin three.W) : s ∈ order := perm.mem_iff.mpr (by simp)
  refine ⟨rfl,out,run,h.read _ (member ⟨0,by decide⟩) 0 0 (by decide) (by decide),
    h.read last (member _) 0 0 (by decide) (by decide),
    h.read last (member _) 511 2 (by decide) (by decide),
    h.read last (member _) 512 2 (by decide) (by decide),h.frame 1542 ?_⟩
  rintro s _ ⟨i,j,hi,hj,eq⟩
  exact compact_outside hi hj (by decide) eq

theorem aggregate (m : DistState) :
    (grid three d 512 4 (List.finRange three.W).reverse
      (fun n => m.cell (recvAddr d n)) (fun n => m.cell (outAddr d n))).map (fun out => out 1541) =
      ((three.copyAllSeg d "output").run m).map (fun f => CopyGrid.copied (f.cell (outAddr d 1541))) :=
  agrees d safe _ (List.reverse_perm _) m last 512 (by decide) ⟨2,by decide⟩

/-- Replay in reverse order from the slots of a completed launch with
the three-route issuer's two waits covered. The stale output seed is 7. -/
theorem staged
    (order : ∀ r : Fin five.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch five 2 putCellWrites (Sender.ready_all five 2 (by decide) fits)
    ∃ cs f out, Run l (l.initial (Staging.ready five initial)) cs f ∧ Complete f ∧
      Grid.Covered five 2 a first f.history (midProxyOf b) ∧
      Grid.Covered five 2 a first f.history (trailProxyOf b) ∧
      grid five b 1024 2 (List.finRange five.W).reverse (fun n => f.mem.cell (recvAddr b n))
        (fun _ => .of .bf16 (some 7)) = some out ∧
      ((out 12).readAs .bf16).join.getD 0 = 90 ∧ out 60 = .of .bf16 (some 7) := by
  obtain ⟨cs,f,run,done,_,mid,trail,_⟩ := D1SenderRoutes.staged_run order
  obtain ⟨_,_,_,post⟩ := replay five 2 1024 2 (by decide) (by decide) fits cap
    (by decide) (by decide) (by decide) (by decide) putCellWrites initial fresh order
  obtain ⟨out,success,values,frame⟩ := post cs f run done (fun _ => (List.finRange five.W).reverse)
    (fun _ => List.reverse_perm _) (fun _ _ => .of .bf16 (some 7))
  refine ⟨cs,f,out b,run,done,mid,trail,success b,?_,frame b 60 (by decide)⟩
  have value := values a b 0 (by decide) ⟨0,by decide⟩
  simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
    five,a,b,initial] using value

#axiomsClean safe
/--
info: Trust assumptions used by safe:
  none
-/
#guard_msgs in
#print_trust_assumptions safe

#axiomsClean boundary
/--
info: Trust assumptions used by boundary:
  none
-/
#guard_msgs in
#print_trust_assumptions boundary

#axiomsClean aggregate
/--
info: Trust assumptions used by aggregate:
  none
-/
#guard_msgs in
#print_trust_assumptions aggregate

#axiomsClean staged
/--
info: Trust assumptions used by staged:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions staged

end VeriTile.Tests.D1ReceiveGrid
