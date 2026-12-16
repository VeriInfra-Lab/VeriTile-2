import bench.dist.tutorials.T01.Proofs.Symbolic.Judgment
import bench.dist.tutorials.T01.Proofs.Symbolic.SafetyWait

/-! #1809. Compare two completed launch clients at physical slot zero.
Each checks the full history and the final payload on the same run. -/

namespace VeriTile.Tests.T01SymbolicRuns

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed VeriTile.Bench.T01.Symbolic
open VeriTile.Bench.T01.Fixed.ConsumerOutput (physicalWriter)

/-- A concrete output sample in each direction across the rank-zero boundary,
along with the exact signal count and every fired wait. -/
def Replay (g : Cfg) (rd : DL.WaitReading) (last count : Nat) : Prop :=
  ∃ cs f, Run (hostLaunch g rd physicalWriter)
      ((hostLaunch g rd physicalWriter).initial (hostState g)) cs f ∧
    Complete f ∧ ¬ DataRace (hostLaunch g rd physicalWriter) f.history ∧
    (∀ (q : CTA g) (j : Nat), j < iterCount q →
      Occurrence.issued (ctaAgent q) (waitEv rd q j) ∈ f.history) ∧
    (f.mem.cell ⟨.global 0, "signal", 0⟩).readAs .nat = some count ∧
    f.mem.cell ⟨.global 0, "output", last * tileWidth + 127⟩ = .real 29 ∧
    f.mem.cell ⟨.global 1, "output", last * tileWidth + 127⟩ = .real 11

theorem two_rank_replay (rd : DL.WaitReading) : Replay signedCfg rd 2024 128 := by
  have hinit := hostInit_hostState signedCfg
  obtain ⟨cs, f, run, done, drf⟩ := hostLaunch_completes rd hinit
  have out := host_complete_output_matches signedCfg rd run done
  let last : Item signedCfg := ⟨2024, by decide⟩
  exact ⟨cs, f, run, done, drf,
    fun q _ hj => complete_wait_issued rd hinit run done q hj,
    (complete_terminal_words rd hinit run done ⟨0, by decide⟩ ⟨0, by decide⟩).trans (by rfl'),
    (out ⟨0, by decide⟩ last ⟨127, by decide⟩).trans (by rfl'),
    (out ⟨1, by decide⟩ last ⟨127, by decide⟩).trans (by rfl')⟩

#axiomsClean two_rank_replay
#print_trust_assumptions two_rank_replay

theorem three_rank_replay (rd : DL.WaitReading) : Replay threeCfg rd 2048 130 := by
  have hinit := hostInit_hostState threeCfg
  obtain ⟨cs, f, run, done, drf⟩ := hostLaunch_completes rd hinit
  have out := host_complete_output_matches threeCfg rd run done
  let last : Item threeCfg := ⟨2048, by decide⟩
  exact ⟨cs, f, run, done, drf,
    fun q _ hj => complete_wait_issued rd hinit run done q hj,
    (complete_terminal_words rd hinit run done ⟨0, by decide⟩ ⟨0, by decide⟩).trans (by rfl'),
    (out ⟨0, by decide⟩ last ⟨127, by decide⟩).trans (by rfl'),
    (out ⟨1, by decide⟩ last ⟨127, by decide⟩).trans (by rfl')⟩

#axiomsClean three_rank_replay
#print_trust_assumptions three_rank_replay

/-- Use the local judgment at the same two entries. -/
theorem local_judgment_entries (rd : DL.WaitReading) :
    Safe (hostLocalLaunch signedCfg rd physicalWriter) (hostState signedCfg) ∧
    Completes (hostLocalLaunch threeCfg rd physicalWriter) (hostState threeCfg) :=
  ⟨(hostLocal_judgment rd (hostInit_hostState signedCfg) (finiteInput_hostState signedCfg)).1.1,
   (hostLocal_judgment rd (hostInit_hostState threeCfg) (finiteInput_hostState threeCfg)).2.1⟩

#axiomsClean local_judgment_entries
#print_trust_assumptions local_judgment_entries

/-- The completed two-rank run from `hostState` reaches no fault. -/
theorem completed_run_noFault (rd : DL.WaitReading) :
    ∃ cs f, Run (hostLaunch signedCfg rd physicalWriter)
        ((hostLaunch signedCfg rd physicalWriter).initial (hostState signedCfg)) cs f ∧
      Complete f ∧ ¬ Fault (hostLaunch signedCfg rd physicalWriter) f := by
  have hinit := hostInit_hostState signedCfg
  obtain ⟨cs, f, run, done, _⟩ := hostLaunch_completes rd hinit
  exact ⟨cs, f, run, done, hostLaunch_noFault rd hinit run⟩

#axiomsClean completed_run_noFault
#print_trust_assumptions completed_run_noFault

end VeriTile.Tests.T01SymbolicRuns

/--
info: Trust assumptions used by VeriTile.Bench.T01.Symbolic.complete_output_matches:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Symbolic.complete_output_matches

/--
info: Trust assumptions used by VeriTile.Bench.T01.Symbolic.host_complete_output_matches:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Symbolic.host_complete_output_matches

/--
info: Trust assumptions used by VeriTile.Bench.T01.Symbolic.canComplete_of_hostInit:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Symbolic.canComplete_of_hostInit

/--
info: Trust assumptions used by VeriTile.Bench.T01.Symbolic.hostLocal_judgment:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Symbolic.hostLocal_judgment

/--
info: Trust assumptions used by VeriTile.Bench.T01.Symbolic.hostLaunch_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Symbolic.hostLaunch_drf

/--
info: Trust assumptions used by VeriTile.Bench.T01.Symbolic.hostLaunch_noFault:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Symbolic.hostLaunch_noFault
