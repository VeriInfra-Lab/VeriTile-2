import bench.dist.tutorials.T01.Proofs.OwnRank

/-! #1794 K1 client. Exercise the real remote wait on a prefix of a
completed source run and read back both directions of the transfer. -/
namespace VeriTile.Tests.Tutorial01OwnRank
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput WholeBridge WholeJudgment SlotProtocol
open private appendRun from bench.dist.tutorials.T01.Proofs.HandoffExecution

theorem peer_wait_continuation (rd : DL.WaitReading) :
    let l := { hostLaunch rd physicalWriter with reach := .ownRank }
    let pre : Schedule := [.agent producer0, .agent producer0]
    ¬ OutputMatches 2 hostState hostState ∧
    ∃ s rest f, Run l (l.initial hostState) pre s ∧
      s.trace = [(producer0, firstWait rd 1 0 0)] ∧
      Run l s rest f ∧ Run l (l.initial hostState) (pre ++ rest) f ∧
      Complete f ∧ ¬ Fault l f ∧ ¬ DataRace l f.history ∧
      OutputMatches 2 hostState f.mem ∧
      f.mem.cell ⟨.global 0, "output", 0⟩ = .real 29 ∧
      f.mem.cell ⟨.global 1, "output", 2024 * 128 + 127⟩ = .real 11 := by
  obtain ⟨s, issued, waited, _⟩ := producer_first_wait_run rd physicalWriter
  have preRun := ReachTransfer.runAt .ownRank issued
  obtain ⟨rest, f, cont, done_⟩ :=
    OwnRank.canComplete_of_hostInit rd hostInit_hostState _ _ preRun
  have all := appendRun preRun cont
  have out := OwnRank.host_complete_output_matches rd all done_
  refine ⟨?_, s, rest, f, preRun, waited, cont, all, done_,
    OwnRank.hostLaunch_noFault rd hostInit_hostState all,
    OwnRank.hostLaunch_drf rd hostInit_hostState _ _ all,
    OwnRank.complete_output_matches rd hostInit_hostState finiteInput_hostState all done_,
    ?_, ?_⟩
  · intro same
    have eq := same ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    have bad := congrArg (fun x : MemCell => x.readAs .real) eq
    change some (some (0 : ℝ)) = some (some 29) at bad
    norm_num at bad
  · have got := out ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    exact got.trans (by rfl)
  · have got := out ⟨1, by decide⟩ ⟨2024, by decide⟩ ⟨127, by decide⟩
    exact got.trans (by rfl)

/-- The lockstep local-cursor client also returns the terminal signal table. -/
theorem local_completion (rd : DL.WaitReading) :
    let l := { hostLocalLaunch rd physicalWriter with reach := .ownRank }
    SoundLaunch l ∧ CanCompleteFromEveryPrefix l hostState ∧
      ∃ cs f, Run l (l.initial hostState) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
        OutputMatches 2 hostState f.mem ∧
        (f.mem.cell (sig 0 0)).readAs .nat = some 128 ∧
        (f.mem.cell (sig 1 31)).readAs .nat = some 126 := by
  obtain ⟨⟨⟨sound, _, _⟩, post⟩, ⟨cs, f, run, done_, drf⟩, progress⟩ :=
    OwnRank.hostLocal_judgment rd hostInit_hostState finiteInput_hostState
  obtain ⟨result, words⟩ := post cs f run done_
  exact ⟨sound, progress, cs, f, run, done_, drf, result, words 0 ⟨0, by decide⟩, words 1 ⟨31, by decide⟩⟩

#axiomsClean peer_wait_continuation
/--
info: Trust assumptions used by peer_wait_continuation:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_wait_continuation
#axiomsClean local_completion
/--
info: Trust assumptions used by local_completion:
  none
-/
#guard_msgs in
#print_trust_assumptions local_completion

end VeriTile.Tests.Tutorial01OwnRank
