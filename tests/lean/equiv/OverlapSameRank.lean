import VeriTile.Staging.Equiv.EquivLibSpec
import VeriTile.Meta.StatementAudit

/-! Same-rank client of `Chunked.overlap` (#244, owner list 9 item 6, V18-S1 (d1)).
`Layout.Valid.different` asks only that the publisher and the receiver are distinct
CTAs. Here both are CTAs of rank 1 (pids `[0]` and `[1]`), with the two chunks of
`Example.layout`; the premises hold and `overlap` applies. -/

namespace VeriTile.Tests.Equiv.OverlapSameRank
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.Optimization
open VeriTile.Equiv.Optimization.Chunked

/-- Publisher and receiver are two CTAs of rank 1. -/
def same : Layout := ⟨⟨1, [0]⟩, ⟨1, [1]⟩, Example.layout.chunks⟩

theorem same_rank : same.publisher.rank = same.receiver.rank := rfl

theorem same_valid : same.Valid Example.environment Dist.Protocol.Examples.exampleState := by
  have v := Example.valid
  refine ⟨v.canonicalWrites, by decide, by decide, v.fresh, v.separate, ?_, v.initial, ?_, ?_⟩
  · intro c hc p hp
    simp only [same, Example.layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [Example.chunk] at hp <;> subst p <;> decide
  · intro c hc p hp
    simp only [same, Example.layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [Example.chunk] at hp <;>
      rcases hp with rfl | rfl <;> exact ⟨⟨1, rfl⟩, by decide, by decide⟩
  · intro c hc p hp
    simp only [same, Example.layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [Example.chunk] at hp <;> subst p <;> decide

/-- `overlap` on the same-rank layout: both launches are safe and complete and have
equal complete-output sets. -/
theorem same_rank_overlap {O : Type} (observe : (Addr → MemCell) → O) :
    let x := same.launch Example.environment (eager [] same.chunks)
    let y := same.launch Example.environment (delayed same.chunks)
    let s := Dist.Protocol.Examples.exampleState
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧ DistEquiv x y s observe :=
  overlap same Example.environment _ same_valid observe

#axiomsClean same_valid
#axiomsClean same_rank_overlap

end VeriTile.Tests.Equiv.OverlapSameRank
