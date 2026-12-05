import VeriTile.Dist.Spec.AllReduce
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.FrozenCollectives
open VeriTile.Dist VeriTile.Triton
open scoped BigOperators
noncomputable section

private def forward : ReduceOrder (Fin 2) := .add (.input 0) (.input 1)
private def reverse : ReduceOrder (Fin 2) := .add (.input 1) (.input 0)
private def ranks (q : Fin 2) : ℝ := if q = 0 then 3 else 7
private def pair : RankTensor 2 Unit := fun q _ => ranks q

/-- Permute two different operands, preserve the total and distinguish it from either leaf. -/
theorem rank_total : allReduce (fun _ _ => forward) pair 1 () = 10 ∧
    allReduce (fun _ _ => reverse) pair 1 () = 10 := by
  have covered : allReduce (fun _ _ => reverse) pair 1 () = 10 := by
    rw [allReduce_eq_sum_of_covers _ _ _ _ (by decide)]
    norm_num [pair, ranks, Fin.sum_univ_two]
  have same := allReduce_eq_of_leaves_perm (ι := Unit) (fun _ _ => forward) (fun _ _ => reverse)
    (fun _ _ => by change forward.leaves.Perm reverse.leaves; decide) pair
  exact ⟨congrArg (fun t : RankTensor 2 Unit => t 1 ()) same |>.trans covered,covered⟩

/-- The restricted tree excludes an independently nonzero third operand. -/
theorem subset : (ReduceOrder.add (.input (0 : Fin 3)) (.input 2)).eval
    (fun i => if i = 1 then (100 : Nat) else i.val+3) = 8 := by
  rw [ReduceOrder.eval_eq_sum_of_coversOn (operands := {0,2}) _ (by decide)]; decide

private def rankRows : RankTensor 2 (Fin (2*1) × Unit) :=
  fun r row => if row.1 = 0 then if r = 0 then 2 else 5 else if r = 0 then 11 else 17
/-- Different owner chunks, with both source ranks contributing to both destinations. -/
theorem scatter : reduceScatter (fun _ _ => reverse) rankRows 0 (0,()) = 7 ∧
    reduceScatter (fun _ _ => forward) rankRows 1 (0,()) = 28 := by
  constructor
  · rw [reduceScatter_eq_sum_of_covers _ _ _ _ _ (by decide)]
    norm_num [Fin.sum_univ_two, rankRows, show finProdFinEquiv ((0 : Fin 2),(0 : Fin 1)) = 0 by decide]
  · unfold forward
    rw [reduceScatter_twoRanks]
    norm_num [rankRows, show finProdFinEquiv ((1 : Fin 2),(0 : Fin 1)) ≠ 0 by decide]

private def a : RankTensor 2 (TileIndex [1,2]) := fun r i =>
  if r = 0 then (if i.2.1 = 0 then 2 else 3) else (if i.2.1 = 0 then 5 else 7)
private def b : RankTensor 2 (TileIndex [2,1]) := fun r i =>
  if r = 0 then (if i.1 = 0 then 11 else 13) else (if i.1 = 0 then 17 else 19)

/-- The same gathered PE0 row [2,3] times local B gives 61 on PE0, 91 on PE1. -/
theorem gather_products :
    allGatherGemm a b 0 (finProdFinEquiv ((0 : Fin 2),(0 : Fin 1)),0,()) = 61 ∧
    allGatherGemm a b 1 (finProdFinEquiv ((0 : Fin 2),(0 : Fin 1)),0,()) = 91 := by
  constructor <;> rw [allGatherGemm_apply] <;> norm_num [Fin.sum_univ_two,a,b]

private def shards : RankTensor 2 (TileIndex [2*1,2]) := fun r i =>
  if i.1 = 0 then 1 else if r = 0 then (if i.2.1 = 0 then 2 else 3) else (if i.2.1 = 0 then 5 else 7)
/-- PE1 selects its own output shard; the two distinct local products add to 279. -/
theorem scattered_products : gemmReduceScatter (m := 1) (fun _ _ => reverse) shards b 1 (0,0,()) = 279 := by
  rw [gemmReduceScatter_eq_sum_of_covers _ _ _ _ _ _ (by decide)]
  norm_num [Fin.sum_univ_two,shards,b,show finProdFinEquiv ((1 : Fin 2),(0 : Fin 1)) ≠ 0 by decide]

private def send : RankTensor 2 (Nat × Unit) := fun r i => (if r = 0 then 10 else 30) + i.1
private def fixed := AllToAllLayout.fixedSize 2 2
/-- A filled PE0 receive row is drawn from PE1, at sender offset 1. Both the relational
and functional exchange (and its inverse) are checked on rank-distinct payloads. -/
theorem exchange : ∃ recv, AllToAllV fixed send recv ∧ recv 0 (3,()) = 31 ∧
    (∀ other, AllToAllV fixed send other → other 0 (3,()) = recv 0 (3,())) ∧
    allToAll (numRanks := 2) (n := 2) (fun r ij => send r (ij.1.val,ij.2)) 0
      (finProdFinEquiv ((1 : Fin 2), (1 : Fin 2)),()) = 31 ∧
    allToAll (numRanks := 2) (n := 2) (allToAll (numRanks := 2) (n := 2) (fun r ij => send r (ij.1.val,ij.2))) 0 (3,()) = 13 := by
  obtain ⟨recv,valid⟩ := allToAllV_exists_of_wellFormed (AllToAllLayout.fixedSize_wellFormed 2 2) send
  have row : fixed.Receives 0 1 3 := (fixed.receives_iff 0 1 3).mpr ⟨1,by decide,rfl⟩
  have physical := (allToAllV_fixedSize_iff send recv).mp valid
  have observed := congrFun (congrFun physical (0 : Fin 2)) (finProdFinEquiv ((1 : Fin 2),(1 : Fin 2)),())
  have word : allToAll (numRanks := 2) (n := 2) (fun r ij => send r (ij.1.val,ij.2)) 0
      (finProdFinEquiv ((1 : Fin 2),(1 : Fin 2)),()) = 31 := by
    rw [allToAll_apply]
    norm_num [send, show (finProdFinEquiv ((0 : Fin 2),(1 : Fin 2))).val = 1 by decide]
  refine ⟨recv,valid,observed.trans word,fun other ok => allToAllV_recv_eq_of_receives ok valid row (),
    word, ?_⟩
  rw [allToAll_involutive]; change (10 : ℝ)+3=13; norm_num

#axiomsClean rank_total
#axiomsClean subset
#axiomsClean scatter
#axiomsClean gather_products
#axiomsClean scattered_products
#axiomsClean exchange

end
end VeriTile.Tests.FrozenCollectives
