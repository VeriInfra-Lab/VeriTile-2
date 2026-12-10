import VeriTile.Equiv
import VeriTile.Equiv.Reorder
import VeriTile.Staging.Equiv.EquivLibSpec
import tests.lean.equiv.JudgmentClients
import tests.lean.equiv.SegmentCongruence
import tests.lean.equiv.GridTiles

/-! Regression target of the equivalence library (#245, V1.9). Building it builds every
negative example of V1.2–V1.8 and fails if one of them, or one of the lemmas they guard,
is renamed, deleted or loses its proof or gains a non-standard axiom. The lemma table in
`documents/equiv/EquivalenceLibrary.md` lists exactly the names checked here
(`scripts/check_equiv_library_table.py`). Each negative is referenced by name, not
restated, so a change of an unsigned premise or definition that keeps the name passes
here; the frozen tables guard statement text once it is signed. The two negatives
without a name (V1.5, V1.6) are restated below. -/

namespace VeriTile.Tests.Equiv.Regression
open VeriTile.Equiv.Optimization.Reduction

/-! ### V1.2 (#238): judgments, laws, congruence, one-program reduction -/

#axiomsClean VeriTile.Equiv.GridEquiv.refl
#axiomsClean VeriTile.Equiv.GridEquiv.symm
#axiomsClean VeriTile.Equiv.GridEquiv.trans
#axiomsClean VeriTile.Equiv.DistEquiv.refl
#axiomsClean VeriTile.Equiv.DistEquiv.symm
#axiomsClean VeriTile.Equiv.DistEquiv.trans
#axiomsClean VeriTile.Equiv.distinct_store_not_grid_equiv
#axiomsClean VeriTile.Equiv.distinct_store_not_dist_equiv

#axiomsClean VeriTile.Equiv.GridEquiv.segment_congr
#axiomsClean VeriTile.Equiv.DistEquiv.segment_congr
#axiomsClean VeriTile.Tests.SegmentCongruence.missing_grid_store
#axiomsClean VeriTile.Tests.SegmentCongruence.missing_dist_store
#axiomsClean VeriTile.Tests.SegmentCongruence.grid_success_only
#axiomsClean VeriTile.Tests.SegmentCongruence.dist_success_only

#axiomsClean VeriTile.Equiv.grid_single_io
#axiomsClean VeriTile.Equiv.dist_single_io

#check @VeriTile.Equiv.BlocksIndependent
#axiomsClean VeriTile.Tests.ReadWriteAlias.cannot_drop_read
#axiomsClean VeriTile.Tests.ReadWriteAlias.write_only_check_misses_conflict
#axiomsClean VeriTile.Tests.JudgmentClients.roundedGuardNotIndependent

/-! ### V1.3 (#239): whole-grid equivalence -/

#axiomsClean VeriTile.Equiv.GridEquiv.of_tiles
#axiomsClean VeriTile.Tests.GridTiles.overlap_not_equiv

/-! ### V1.4 (#240): fusion and splitting -/

#axiomsClean VeriTile.Equiv.Optimization.fusion
#axiomsClean VeriTile.Equiv.Optimization.AliasFusion.aliasBreaksFusion
#axiomsClean VeriTile.Equiv.Optimization.AliasFusion.aliasNotIndependent
#axiomsClean VeriTile.Equiv.Optimization.ReadWriteAlias.aliasChangesOutput
#axiomsClean VeriTile.Equiv.Optimization.ReadWriteAlias.cannot_drop_read
#axiomsClean VeriTile.Equiv.Optimization.ReadWriteAlias.write_only_check_misses_conflict

/-! ### V1.5 (#241): tiling and launch parameters -/

#axiomsClean VeriTile.Equiv.Optimization.tiling
#axiomsClean VeriTile.Equiv.Optimization.Tiling.allOrders
#axiomsClean VeriTile.Equiv.Optimization.Tiling.output
#axiomsClean VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_tiling
#axiomsClean VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_equiv

/-- Restated from the module: a floor-divided grid loses the last item at n=3 and block size 2. -/
example : ¬ ∃ i : Fin (3 / 2), i.val = (2 : Nat) / 2 := by decide

/-! ### V1.6 (#242): reduction reordering -/

#axiomsClean VeriTile.Equiv.Optimization.Reduction.reorder
#axiomsClean VeriTile.Equiv.Optimization.Reduction.reassociate
#axiomsClean VeriTile.Equiv.Optimization.Reduction.chunked_equiv
#axiomsClean VeriTile.Equiv.Optimization.Reduction.pairwise_equiv
#axiomsClean VeriTile.Equiv.Optimization.Reduction.emptyMoves
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.splitK_needs_rules
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.streamK_needs_rules
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.tree_needs_rules
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.round_splitK_differs

/-- Restated from the module: with the empty rule table no move exchanges two leaves. -/
example : ¬ Moves [] (.add (.input (0 : Fin 2)) (.input 1)) (.add (.input 1) (.input 0)) :=
  fun h => by cases emptyMoves h

/-! ### V1.7 (#243): pipelining. `pipeline` has no proof yet, so only its name is checked. -/

#check @VeriTile.Equiv.Optimization.pipeline
#axiomsClean VeriTile.Dist.Protocol.RingQueue.ParityRace.stageModulus_races

/-! ### V1.8 (#244): compute–communication overlap -/

#axiomsClean VeriTile.Equiv.Optimization.Chunked.overlap
#axiomsClean VeriTile.Equiv.Optimization.Chunked.OverlapRegression.first_wait_unsafe

end VeriTile.Tests.Equiv.Regression
