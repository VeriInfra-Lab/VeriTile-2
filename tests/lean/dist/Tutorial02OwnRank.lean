import bench.dist.tutorials.T02.Proofs.OwnRank

/-! A completed two-rank K2 run at own-rank reach, with opposite-direction payload reads. -/

namespace VeriTile.Tests.Tutorial02OwnRank
open VeriTile.Dist VeriTile.Bench.T02.RouteB VeriTile.Bench.T02.RouteB.Example

theorem direct :
    ImplementsAll {launch 2 2 writer with reach := .ownRank} initial (fun f => Result values f.mem) ∧
    Completes {launch 2 2 writer with reach := .ownRank} initial :=
  OwnRank.launch_implementsAll_completes writer initial values initialized

theorem source :
    ImplementsAll {sourceLaunch 2 2 writer with reach := .ownRank} initial (fun f => Result values f.mem) ∧
    Completes {sourceLaunch 2 2 writer with reach := .ownRank} initial := by
  rw [OwnRank.sourceLaunch_eq]
  exact direct

theorem dispatched :
    let l := { Dispatch.launch 2 2 1 writer with reach := .ownRank }
    ¬ Result values initial ∧
      ∃ cs f, Run l (l.initial initial) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
        Result values f.mem ∧ f.mem.cell (payload 1 0) = .of .fp16 (values 0 (0, ())) ∧
        f.mem.cell (payload 0 3) = .of .fp16 (values 1 (1, ())) := by
  obtain ⟨⟨_, post⟩, cs, f, h, done_, safe⟩ :=
    OwnRank.repaired_implementsAll_completes writer initial values initialized
  have out := post cs f h done_
  refine ⟨initial_not_result, cs, f, h, done_, safe, out, ?_, ?_⟩
  · have hx := out 1 0 0
    rw [allGather_apply] at hx
    exact hx
  · have hx := out 0 1 1
    rw [allGather_apply] at hx
    exact hx

#axiomsClean direct
/--
info: Trust assumptions used by direct:
  none
-/
#guard_msgs in
#print_trust_assumptions direct
#axiomsClean source
/--
info: Trust assumptions used by source:
  none
-/
#guard_msgs in
#print_trust_assumptions source
#axiomsClean dispatched
/--
info: Trust assumptions used by dispatched:
  none
-/
#guard_msgs in
#print_trust_assumptions dispatched
end VeriTile.Tests.Tutorial02OwnRank
