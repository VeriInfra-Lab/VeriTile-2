import bench.dist.tutorials.T06.Proofs.ReachableAdmission
import tests.lean.dist.Tutorial06FourStream

namespace VeriTile.Tests.T06ReachableAdmission
open VeriTile.Dist VeriTile.Dist.HostBarrier VeriTile.Bench.T06 WorldBarrier
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private fixture malformed from tests.lean.dist.Tutorial06FourStream
open private ge from bench.dist.tutorials.T06.Proofs.FourStream

/-- The executable fixture returns a completed run whose four GE4 waits fire.
The source's same-rank join contract supplies the conditional admission on
that very history. -/
private def readback (tma : Bool) (init : DistState) :=
  (FourStream.verify tma putCellWrites init).map fun cert =>
    (List.finRange 4).map fun r => (cert.val r).toRat?

#guard readback Bool.true fixture == some [some 31,some 42,some 13,some 24]
#guard readback Bool.false fixture == some [some 31,some 42,some 13,some 24]
#guard (readback Bool.true malformed).isNone
#guard (readback Bool.false malformed).isNone

theorem four_fired_and_admitted (tma : Bool) {init : DistState}
    (accepted : (FourStream.verify tma putCellWrites init).isSome)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    let l := FourStream.launch tma putCellWrites
    ∃ cs f, Run l (l.initial init) cs f ∧ Complete f ∧ ∀ r : Fin 4,
      (Occurrence.issued (proxy r) ⟨proxy r,waitAll,.noValue⟩) ∈ f.history ∧
      (call Bool.true r).RunAdmitted (world Bool.true) issued round l f.history ∧
      readBF16 (f.mem.cell (FinalFour.output r)) = some (((FourStream.verify tma putCellWrites init).get accepted).val r) := by
  let v := (FourStream.verify tma putCellWrites init).get accepted
  obtain ⟨_,_,_,_,_,_,_,_,run,⟨_,mid⟩,tail,done_,outputs⟩ := v.property
  refine ⟨_,_,run,done_,fun r => ⟨?_,FourStream.reachable_admission r run joins,outputs r⟩⟩
  rw [tail,mid]
  fin_cases r <;> simp [FourStream.rankHistory,ge]

private def misordered : List Occurrence :=
  [.issued (proxy 0) ⟨proxy 0,waitFor 1,.noValue⟩]

example : ¬(call Bool.true 0).RunsPlanFirst (plan Bool.true 0) misordered := by
  intro holds
  have bad := (holds.2 0 _ rfl rfl (by decide)).2
  exact (by decide : ¬(plan Bool.true 0)[0]? = some (waitFor 1)) bad

example (tma : Bool) :
    let h := List.replicate 2 (Occurrence.issued (proxy 0) ⟨proxy 0,arrive,.noValue⟩)
    ¬(call Bool.true 0).RunAdmitted (world Bool.true) issued round (FourStream.launch tma putCellWrites) h := by
  dsimp only
  intro adm
  have lim := adm.2.2.2.2 (call Bool.true 0) (by simp [world,ranks])
  exact (by decide : ¬2 ≤ 1) lim

#axiomsClean four_fired_and_admitted
#print_trust_assumptions four_fired_and_admitted
end VeriTile.Tests.T06ReachableAdmission
