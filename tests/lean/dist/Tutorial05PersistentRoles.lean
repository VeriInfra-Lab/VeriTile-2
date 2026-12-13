import bench.dist.tutorials.T05.Proofs.PersistentLaunch

/-! UNSIGNED (#1570). Two ranks, two CTAs per rank, four partial/full
tiles per rank. The first transition commits tiles 1 and 3 of rank 1
together, leaving the rest of both output allocations at their sentinels. -/
namespace VeriTile.Tests.T05PersistentClient
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.Capped.Persistent
open VeriTile.Bench.T05.PersistentRoles
open VeriTile.Tests.FetchAddObservation (putCellWrites)
noncomputable section

def fixture : Geometry := ⟨2,257,129,2⟩
private def first : Role fixture := (⟨1,by decide⟩,⟨1,by decide⟩)
private def jobs : List (Role fixture) :=
  [first,(⟨0,by decide⟩,⟨0,by decide⟩),(⟨1,by decide⟩,⟨0,by decide⟩),(⟨0,by decide⟩,⟨1,by decide⟩)]

private def inputs : Inputs fixture := fun q _ => if q.val = 0 then 1 else 2

def scatter : DistState := {
  numRanks := 2, context := (DistState.single default).context,
  cell := fun p => if p.region = "scatter" then
    finiteCell (if p.offset < 257*129 then 1 else 2)
    else finiteCell 19 }

private theorem placed : Placed inputs scatter := by
  intro r i q
  change (scatter.cell (scatterSlot r q i.1 i.2)).readAs .real =
    some (((if q.val = 0 then 1 else 2 : ℝ)) : WithBot ℝ)
  have a : i.1.val < 257 := i.1.isLt
  have b : i.2.val < 129 := i.2.isLt
  have test : (q.val * 257 + i.1.val) * 129 + i.2.val < 257*129 ↔ q.val = 0 := by omega
  change (finiteCell (if (q.val * 257 + i.1.val) * 129 + i.2.val < 257*129 then 1 else 2)).readAs .real = _
  simp only [test]
  rfl

private theorem three (r : Fin 2) (i : Coordinate 257 129) :
    reduceScatter (fun q _ => shapeOrder (senders q)) inputs r i = 3 := by
  fin_cases r
  · change (2 : ℝ) + 1 = 3
    norm_num
  · change (1 : ℝ) + 2 = 3
    norm_num

/- Stride two. Replacing the cap by four drops the second round. -/
#guard decode fixture (.cta ⟨1,[1]⟩) == some first
#guard decode fixture (.cta ⟨1,[2]⟩) == none
#guard decode fixture (.cta ⟨2,[1]⟩) == none
#guard rounds first == [1,3]
#guard visits 1 4 4 == [1]

theorem ordered :
    ∃ a b f, startState first scatter = some a ∧ runRound first a 1 = some b ∧
      runRound first b 3 = some f ∧ execute first scatter = some f := by
  simpa [List.foldlM_cons,List.foldlM_nil] using
    split_rounds first scatter [1] [3] (by decide +kernel)

private def k10 := launch fixture putCellWrites

theorem completed :
    ∃ f, Run k10 (k10.initial scatter) (jobs.map (fun u => .agent (actor u))) f ∧
      Complete f ∧ ¬ DataRace k10 f.history ∧ f.history = jobs.map record ∧
      ∀ (r : Fin 2) (i : Coordinate 257 129), f.mem.cell (outputSlot r i.1 i.2) = finiteCell 3 := by
  obtain ⟨f,run,done,hist⟩ := run_order (g := fixture) putCellWrites placed jobs
    (by decide +kernel) (by decide +kernel)
  obtain ⟨spec,_,_⟩ := model fixture (by decide) putCellWrites inputs placed
  refine ⟨f,run,done,spec.1.2.1 _ _ run,hist,?_⟩
  intro r i
  exact (spec.2 _ _ run done r i).trans (congrArg finiteCell (three r i))

/-- After the first S4 transition both rounds have committed. Another
PID cannot run in between or have its cells overwritten by this CTA. -/
theorem first_commit :
    ∃ mid, step k10 (k10.initial scatter) (.agent (actor first)) mid ∧
      mid.history = [record first] ∧
      mid.mem.cell ⟨.global 1,"output",128⟩ = finiteCell 3 ∧
      mid.mem.cell ⟨.global 1,"output",256 * 129 + 128⟩ = finiteCell 3 ∧
      (∀ p ∉ writes first, mid.mem.cell p = scatter.cell p) ∧
      ∃ rest f, Run k10 mid rest f ∧ Complete f := by
  obtain ⟨f,run,_,_,_,_⟩ := completed
  cases run with
  | cons st tail =>
    obtain ⟨_,_,hist,_,out,frame⟩ := scheduled (g := fixture) (w := putCellWrites)
      (x := inputs) placed (.nil _) first st
    have extend := progress (g := fixture) (x := inputs) putCellWrites placed
    refine ⟨_,st,hist,?_,?_,frame,extend _ _ (.cons st (.nil _))⟩
    · have a := out (⟨0,by decide⟩,⟨128,by decide⟩) (by decide +kernel)
      rw [three] at a
      exact a
    · have b := out (⟨256,by decide⟩,⟨128,by decide⟩) (by decide +kernel)
      rw [three] at b
      exact b

#axiomsClean first_commit
#axiomsClean ordered
#axiomsClean completed
#print_trust_assumptions completed

end
end VeriTile.Tests.T05PersistentClient
