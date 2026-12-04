import bench.dist.tutorials.T05.Correct
import bench.dist.tutorials.T05.Proofs.PhysicalHistory

/-! Concurrent K10 tail outputs and masked-store preservation (#1035). -/

namespace VeriTile.Bench.T05.BF16.QuotedClient
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.E2ReadsFromDetermined (flag)
open VeriTile.Tests.FetchAddObservation (putCellWrites appendRuns)
open VeriTile.Bench.T05.Aligned (physicalLaunch descriptorReads)

private def sentinel : Addr := ⟨.global 0, "output", 257 * 64⟩

/-- The 257-row test initializes the first out-of-bounds PE0 output cell to 19. -/
def seeded : DistState :=
  {Aligned.EdgeOrder.initial with cell := fun p =>
    if p = sentinel then finiteCell 19 else Aligned.EdgeOrder.initial.cell p}

open private inputs starts from bench.dist.tutorials.T05.Proofs.EdgeReadOrder in
private theorem seeded_initial : Initial inputs seeded := by
  constructor
  · intro src peer u
    have ne : inputSlot src peer u.1 u.2 ≠ sentinel := fun h =>
      (by decide : ("input" : RegionName) ≠ "output") (congrArg Addr.region h)
    simpa [seeded,ne] using starts.inputs src peer u
  · intro r t
    have ne : flag r t ≠ sentinel := fun h =>
      (by decide : ("flag" : RegionName) ≠ "output") (congrArg Addr.region h)
    simpa [seeded,ne] using starts.flags r t
  · intro r b
    have ne : Stream.mark r b ≠ sentinel := fun h =>
      (by decide : ("T05.stream.shadow" : RegionName) ≠ "output") (congrArg Addr.region h)
    simpa [seeded,ne] using starts.milestones r b

private theorem frame_step {s f : Config Nat} {op : ValueOp 2} (v : ValueStep 257 64 s f op) :
    f.mem.cell sentinel = s.mem.cell sentinel := by
  cases op with
  | copy src =>
    apply hostCopy_frame src v.effect
    rintro ⟨_,_,h⟩
    have region := congrArg Addr.region h
    exact (by decide : ("output" : RegionName) ≠ "scatter") region
  | tile r b =>
    apply Segment.frame (encodedTileSeg_sound 257 64 r b) v.effect.1
    rintro ⟨u,_,h⟩
    have off := congrArg Addr.offset h
    change sentinel.offset = u.1.val*64 + u.2.val at off
    norm_num [sentinel] at off
    have hi := u.1.isLt
    have hj := u.2.isLt
    omega
  | sync => exact v.effect _ (Or.inr (Or.inr rfl))

private theorem physical_sentinel {cs f}
    (run : Run (physicalLaunch 2 128 257 64 putCellWrites)
      ((physicalLaunch 2 128 257 64 putCellWrites).initial seeded) cs f) :
    f.mem.cell sentinel = finiteCell 19 := by
  obtain ⟨old,pilot,paired⟩ := Aligned.Physical.run_to_pilot run
  let l := launch Bool.true 2 128 257 64 putCellWrites
  have extend {s t cs} (rest : Run l s cs t) :
      (∃ pre, Run l (l.initial seeded) pre s) → s.mem.cell sentinel = finiteCell 19 →
        t.mem.cell sentinel = finiteCell 19 := by
    induction rest with
    | nil => exact fun _ h => h
    | cons step _ ih =>
      rintro ⟨_,before⟩ h
      obtain ⟨op,v⟩ := classifyValueStep (reachableShape before) step
        (copyBeforeTile seeded_initial (by decide : 2 ≤ 128) before)
      exact ih ⟨_,appendRuns before (.cons step (.nil _))⟩ ((frame_step v).trans h)
  rw [← paired.mem]
  exact extend pilot ⟨_,.nil _⟩ (by change seeded.cell sentinel = _; simp [seeded])

open private inputs from bench.dist.tutorials.T05.Proofs.EdgeReadOrder in
/-- In one completed two-rank, 128-lane run the final tile's threshold-128
acquire fires before its recorded payload. The two inputs sum to three at the
first word of the final valid row; the next masked row retains its sentinel. -/
theorem quoted_tail_cells :
    let l := SourceSegment.sourceLaunch 2 128 257 64 putCellWrites
    let a := Stream.tile (0 : Fin 2) 1
    (seeded.cell ⟨.global 0,"input",16384⟩).readAs .real = some (1 : WithBot ℝ) ∧
    (seeded.cell ⟨.global 1,"input",16384⟩).readAs .real = some (2 : WithBot ℝ) ∧
    ∃ cs f, Run l (l.initial seeded) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      (f.mem.cell ⟨.global 0,"output",16384⟩).readAs .real = some (3 : WithBot ℝ) ∧
      (f.mem.cell ⟨.global 0,"output",16448⟩).readAs .real = some (19 : WithBot ℝ) ∧
      ∃ k j : Nat, k < j ∧
        f.history[k]? = some (.issued a (take a (Stream.streamCounter (0 : Fin 2) Bool.true) .gpu 128)) ∧
        f.history[j]? = some (.segment a (descriptorReads (0 : Fin 2) 257 64 1)
          (@writesOf 2 257 64 0 1)) := by
  obtain ⟨model,cs,f,run,done,drf⟩ := source_model (w := putCellWrites) seeded_initial (by decide : 2 ≤ 128)
  let r : Fin 2 := 0
  let u : Coordinate 257 64 := (256,0)
  let tile : Fin (tiles 257 64) := ⟨1,by decide⟩
  have cell := model.2 cs f run done r u
  have physRun : Run (physicalLaunch 2 128 257 64 putCellWrites)
      ((physicalLaunch 2 128 257 64 putCellWrites).initial seeded) cs f := by
    simpa only [SourceSegment.sourceLaunch_eq] using run
  have hb := Aligned.Physical.completed_payload physRun done r tile
  refine ⟨?_,?_,cs,f,run,done,drf,?_,?_,hb⟩
  · norm_num [seeded,sentinel,Aligned.EdgeOrder.initial,finiteCell]
  · norm_num [seeded,sentinel,Aligned.EdgeOrder.initial,finiteCell]
  · change (f.mem.cell (outputSlot r u.1 u.2)).readAs .real = _
    rw [cell,reduceScatter_eq_sum_of_covers _ _ _ u.1 u.2 (source_covers r),Fin.sum_univ_two]
    norm_num [inputs,finiteCell]
  · change (f.mem.cell sentinel).readAs .real = _
    rw [physical_sentinel physRun]
    rfl

#axiomsClean quoted_tail_cells
#print_trust_assumptions quoted_tail_cells
end VeriTile.Bench.T05.BF16.QuotedClient
