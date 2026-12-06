import bench.dist.tutorials.T05.Correct

/-! `source_ordered_launch` at two destination ranks with different outputs (#158). -/

namespace VeriTile.Bench.T05.BF16.SourceOrderedRanks
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- On the 2×128×1×1 quoted launch with the `sourceWord` inputs, a completed run exists
whose outputs are the BF16 sender fold and differ by destination rank: 3/4 at PE0 and
5/8 at PE1. The four named assumptions stay premises. -/
theorem destination_outputs (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    let l := SourceSegment.sourceLaunch 2 128 1 1 putCellWrites
    ∃ cs f, Run l (l.initial TwoRank128.initial) cs f ∧ Complete f ∧ WordOutput sourceWord f.mem ∧
      f.mem.cell (outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (3/4) ∧
      f.mem.cell (outputSlot (1 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (5/8) := by
  have sources : (fun src coord => (sourceValue src coord : ℝ)) = TwoRank128.sources := by
    funext src coord
    by_cases rs : src.val = 0 <;> by_cases ix : coord.1.val = 0 <;>
      norm_num [sourceValue, TwoRank128.sources,rs,ix]
  have init : Initial (fun src coord => (sourceValue src coord : ℝ)) TwoRank128.initial := by
    rw [sources]; exact TwoRank128.initial_data
  obtain ⟨⟨_,all⟩,cs,f,run,done,_⟩ := source_ordered_launch (lanes := 128) (w := putCellWrites)
    sourceWord sourceValue spin peer stream copy init (by decide) sourceFinite sourceExact
  have out := (all cs f run done).1
  refine ⟨cs,f,run,done,(all cs f run done).2,?_,?_⟩
  · rw [out (0 : Fin 2) ((0 : Fin 1),(0 : Fin 1))]
    rw [reduceScatter_eq_sum_of_covers _ _ _ (0 : Fin 1) (0 : Fin 1) (source_covers (0 : Fin 2)),Fin.sum_univ_two]
    congr 1; norm_num [sourceValue]
  · rw [out (1 : Fin 2) ((0 : Fin 1),(0 : Fin 1))]
    rw [reduceScatter_eq_sum_of_covers _ _ _ (0 : Fin 1) (0 : Fin 1) (source_covers (1 : Fin 2)),Fin.sum_univ_two]
    congr 1; norm_num [sourceValue]

#axiomsClean destination_outputs
/--
info: Trust assumptions used by destination_outputs:
  p2p_native_atomic_supported (semantic source)
  spin_wait_one_blocking_event (semantic source)
  t05_current_stream_order (semantic source)
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions destination_outputs
end VeriTile.Bench.T05.BF16.SourceOrderedRanks
