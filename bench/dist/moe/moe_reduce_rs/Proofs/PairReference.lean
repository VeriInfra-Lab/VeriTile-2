import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomBase

/-! #1788. Specialize the D4 real reference only. The ring rank order
in the general model need not be the local-first order of the pair.
No statement here identifies programs, launches, stores or FP rounding. -/

namespace VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Dist

/-- Two ranks with a token each, two experts and one column.
These dimensions select an arithmetic reference, not a physical launch. -/
abbrev pair : D4Geom :=
  ⟨2, 1, 2, 1, 1, 1, 1, 2, 1, 1, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide⟩

abbrev PairRows := Fin 2 → Fin (2 * 1) → Fin 2 → Fin 1 → ℝ

def expandPair (rows : PairRows) :
    Fin pair.numRanks → Fin pair.numRanks → Fin pair.tokensPerRank → Fin pair.topk →
      Fin pair.nChunks → Fin pair.nPerChunk → ℝ :=
  fun r dst t k _ c => rows r (finProdFinEquiv (dst, t)) k c

/-- Specializing the rank and token axes recovers every source row. -/
theorem pair_rows (rows : PairRows) : pair.toRefRows (expandPair rows) = rows := by
  funext r t k c
  unfold D4Geom.toRefRows expandPair
  simp only [Prod.mk.eta, Equiv.apply_symm_apply]
  exact congrArg (rows r t k) (Subsingleton.elim _ _)

/-- Both parametric reductions agree with the pair reference at any
covering two-rank order, including the destination-local-first order.
The equality holds before any conversion to a machine number. -/
theorem pair_output (rows : PairRows) (dst : Fin 2)
    (order : Fin 2 → Fin 1 × Fin 1 → ReduceOrder (Fin 2))
    (cover : (order dst (0, 0)).Covers) :
    Reference.output (fun r _ => pair.ringReduceOrder r) (pair.toRefRows (expandPair rows))
        dst ((0 : Fin 1), pair.flatCol (0 : Fin 1) (0 : Fin 1)) = Reference.output order rows dst (0, 0) ∧
    Reference.output (fun _ _ => pair.a2aReduceOrder) (pair.toRefRows (expandPair rows))
        dst ((0 : Fin 1), pair.flatCol (0 : Fin 1) (0 : Fin 1)) = Reference.output order rows dst (0, 0) := by
  rw [pair_rows]
  have col : pair.flatCol (0 : Fin 1) (0 : Fin 1) = (0 : Fin 1) := rfl
  rw [col]
  constructor
  · rw [Reference.output_of_covers _ _ _ _ _ (pair.ringReduceOrder_covers dst),
      Reference.output_of_covers _ _ _ _ _ cover]
  · rw [Reference.output_of_covers _ _ _ _ _ pair.a2aReduceOrder_covers,
      Reference.output_of_covers _ _ _ _ _ cover]

#axiomsClean pair_rows
#print_trust_assumptions pair_rows
#axiomsClean pair_output
#print_trust_assumptions pair_output

end VeriTile.Bench.MoeReduceRS.OtherGeom
