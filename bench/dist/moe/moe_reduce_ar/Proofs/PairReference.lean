import bench.dist.moe.moe_reduce_ar.Proofs.MultiRank
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer

/-! #1788. Mathematical output at two ranks, a single token and two
expert slots. This does not identify the consumer-only and producer plus
consumer launches, or their payload encodings. -/

namespace VeriTile.Bench.MoeReduceAR

def pairGeometry (P : Nat) (hP : 0 < P) (b : Bool) : MultiRank.Geo :=
  ⟨2, ScaledConsumer.chunkCount b, 1, 2, P, by decide,
    by cases b <;> decide, by decide, by decide, hP⟩

/-- At either signed chunk count the real reference coincides at each
scaled consumer output column, for any positive CTA count. -/
theorem pair_reference (P : Nat) (hP : 0 < P) (b : Bool)
    (x : ScaledConsumer.Inputs P b) (dst : Fin 2)
    (ch : Fin (ScaledConsumer.chunkCount b)) (p : Fin P) :
    MultiRank.expectedOutput (pairGeometry P hP b)
      (fun r _ k c i => x r k (ScaledConsumer.colOf P b c i)) dst (0 : Fin 1) ch p =
    ScaledConsumer.expectedOutput x dst (ScaledConsumer.colOf P b ch p) := by
  rw [MultiRank.expectedOutput_eq, ScaledConsumer.expectedOutput_eq]
  change (∑ r : Fin 2, ∑ k : Fin 2, x r k (ScaledConsumer.colOf P b ch p)) = _
  simp [Fin.sum_univ_two]

#axiomsClean pair_reference
#print_trust_assumptions pair_reference

end VeriTile.Bench.MoeReduceAR
