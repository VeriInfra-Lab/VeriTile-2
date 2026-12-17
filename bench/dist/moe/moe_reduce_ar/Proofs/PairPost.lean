import bench.dist.moe.moe_reduce_ar.Proofs.MultiRank
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled

/-! #1788. Counter type mismatch at the same address in the two
postconditions. This does not rule out a representation-changing relation. -/

namespace VeriTile.Bench.MoeReduceAR
open VeriTile.Dist

/-- In every geometry, rank zero's first counter word is natural zero
under MultiRank. The signed unified postcondition requires integer zero.
A single unconverted final memory cannot witness both. -/
theorem counter_post_incompatible (g : MultiRank.Geo) (x : MultiRank.Inputs g)
    (y : RepairedSourceConsumer.Inputs) (a b : DistState) (f : Config (MultiRank.PC g))
    (post : MultiRank.multiRankPost g x a f) :
    ¬ UnifiedCompiled.unifiedPost y b f.mem := by
  intro other
  have hn := post.2.2.2.1 ⟨0, Nat.lt_of_lt_of_le (by decide : 0 < 2) g.hR⟩ ⟨0, g.hC⟩
  have hi := (other.2.2.2.1 0).1
  change f.mem.cell (UnifiedCompiled.cntCell 0) = .of .nat 0 at hn
  change f.mem.cell (UnifiedCompiled.cntCell 0) = .of .int 0 at hi
  cases hn.symm.trans hi

#axiomsClean counter_post_incompatible
#print_trust_assumptions counter_post_incompatible

end VeriTile.Bench.MoeReduceAR
