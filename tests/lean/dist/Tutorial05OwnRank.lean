import bench.dist.tutorials.T05.Proofs.OwnRank

/-! # K10 at own-rank reach (#1794). The two-rank default-grid client. -/
namespace VeriTile.Tests.Tutorial05OwnRank
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05 VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.E2ReadsFromDetermined (filterA fullLog groupLog logUpTo w1)

/-- Start from stale scatter cells and read both outputs. The same completed
source schedule contains the PE 1 lane 0 peer acquire and, on both ranks,
a stream wait followed by the descriptor payload. -/
theorem quoted_run :
    let l := { SourceSegment.sourceLaunch 2 128 1 1 putCellWrites with reach := .ownRank }
    ¬ @Placed 2 1 1 TwoRank128.sources TwoRank128.initial ∧
    ∃ cs f, Run l (l.initial TwoRank128.initial) cs f ∧ Complete f ∧
      ¬ DataRace l f.history ∧
      Occurrence.issued (Stream.lane 1 0) (w1 1 0) ∈ f.history ∧
      (∀ r : Fin 2, let b : Fin (tiles 1 1) := ⟨0, by decide⟩;
        ∃ k j : Nat, k < j ∧ f.history[k]? = some (.issued (Stream.tile r b)
          (take (Stream.tile r b) (Stream.streamCounter r Bool.true) .gpu 128)) ∧
          f.history[j]? = some (.segment (Stream.tile r b)
            (Aligned.descriptorReads r 1 1 b) (@writesOf 2 1 1 r b))) ∧
      f.mem.cell (outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (3/4) ∧
      f.mem.cell (outputSlot (1 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (5/8) := by
  obtain ⟨model, cs, f, run, done, drf⟩ := OwnRank.source_model
    (w := putCellWrites) TwoRank128.initial_data (by decide : 2 ≤ 128)
  have out := model.2 cs f run done
  have phys : Run (Aligned.physicalLaunch 2 128 1 1 putCellWrites)
      ((Aligned.physicalLaunch 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f := by
    rw [← SourceSegment.sourceLaunch_eq]
    exact ReachTransfer.runAt .global run
  refine ⟨TwoRank128.initially_stale, cs, f, run, done, drf, ?_,
    fun r => Aligned.Physical.completed_payload phys done r ⟨0, by decide⟩, ?_, ?_⟩
  · obtain ⟨old, pilot, related⟩ := Aligned.Physical.run_to_pilot phys
    let lane : Role 2 128 1 1 := .lane 1 0
    have seen : Occurrence.issued (Stream.lane 1 0) (w1 1 0) ∈
        filterA lane.owner (old.history.map erase) := by
      rw [completedRoleLog pilot (related.complete_iff.mpr done) lane]
      simp [lane, fullLog, logUpTo, groupLog, Role.owner, Role.groups]
    obtain ⟨o, member, erased⟩ := List.mem_map.mp (List.mem_filter.mp seen).1
    have eq : o = Occurrence.issued (Stream.lane 1 0) (w1 1 0) := by
      cases o <;> first | exact erased | cases erased
    subst o
    obtain ⟨i, hi, hit⟩ := List.getElem_of_mem member
    apply List.mem_of_getElem? (i := i)
    apply related.issued_iff.mp
    rw [List.getElem?_eq_getElem hi, hit]
  · rw [out (0 : Fin 2) (0,0)]
    congr 1; change (1:ℝ)/4+1/2 = _; norm_num
  · rw [out (1 : Fin 2) (0,0)]
    congr 1; change (1:ℝ)/2+1/8 = _; norm_num

/-- The ordered row gives the BF16 fold on the very schedule above,
under its four named source assumptions. -/
theorem ordered_run (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    let l := { SourceSegment.sourceLaunch 2 128 1 1 putCellWrites with reach := .ownRank }
    ∃ cs f, Run l (l.initial TwoRank128.initial) cs f ∧ Complete f ∧
      ¬ DataRace l f.history ∧ WordOutput sourceWord f.mem ∧
      Occurrence.issued (Stream.lane 1 0) (w1 1 0) ∈ f.history ∧
      f.mem.cell (outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (3/4) ∧
      f.mem.cell (outputSlot (1 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (5/8) := by
  have inputs : (fun src coord => (sourceValue src coord : ℝ)) = TwoRank128.sources := by
    funext src coord
    by_cases a : src.val = 0 <;> by_cases b : coord.1.val = 0 <;>
      norm_num [sourceValue, TwoRank128.sources, a, b]
  have init : Initial (fun src coord => (sourceValue src coord : ℝ)) TwoRank128.initial := by
    rw [inputs]; exact TwoRank128.initial_data
  obtain ⟨model, _⟩ := OwnRank.source_ordered_launch (lanes := 128) (w := putCellWrites)
    sourceWord sourceValue spin peer stream copy init (by decide) sourceFinite sourceExact
  obtain ⟨_, cs, f, run, done, drf, fired, _, first, second⟩ := quoted_run
  exact ⟨cs, f, run, done, drf, (model.2 cs f run done).2, fired, first, second⟩

#axiomsClean quoted_run
/--
info: Trust assumptions used by quoted_run:
  none
-/
#guard_msgs in
#print_trust_assumptions quoted_run
#axiomsClean ordered_run
/--
info: Trust assumptions used by ordered_run:
  p2p_native_atomic_supported (semantic source)
  spin_wait_one_blocking_event (semantic source)
  t05_current_stream_order (semantic source)
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions ordered_run

end VeriTile.Tests.Tutorial05OwnRank
