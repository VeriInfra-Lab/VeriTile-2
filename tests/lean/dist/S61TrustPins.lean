import tests.lean.Dist.Protocol.OneShotFlagAgGemm
import tests.lean.Dist.Protocol.AtomicAccumulate
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Trust prints of the S6.3 (#62) and S6.5 (#64) sign rows

The owner's answer to Q3 of both sign packages (owner list 26, item 2, 2026-12-14) is to sign the
rows with their SHMEM and cross-GPU readings disclosed, after their trust prints are pinned. This
module pins the seven `#print_trust_assumptions` outputs that the two packages list: the six of
#62 (`oneShotFlag_correct`, its clients `flag_outcome` and `t07Flag_outcome`, the instance
`t07_chunk_ready`, and the negatives `staged_shared_refutes` and `gpu_scope_races`) and the one of
#64 (`atomicAccumulation_correct`). A later change that adds a named assumption to any of them
shows up here as a diff.
-/

/--
info: Trust assumptions used by VeriTile.Dist.Protocol.OneShotFlag.oneShotFlag_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Protocol.OneShotFlag.oneShotFlag_correct

/--
info: Trust assumptions used by VeriTile.Tests.OneShotFlag.flag_outcome:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.OneShotFlag.flag_outcome

/--
info: Trust assumptions used by VeriTile.Tests.OneShotFlag.staged_shared_refutes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.OneShotFlag.staged_shared_refutes

/--
info: Trust assumptions used by VeriTile.Tests.OneShotFlag.gpu_scope_races:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.OneShotFlag.gpu_scope_races

/--
info: Trust assumptions used by VeriTile.Tests.OneShotFlag.t07Flag_outcome:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.OneShotFlag.t07Flag_outcome

/--
info: Trust assumptions used by VeriTile.Tests.OneShotFlag.t07_chunk_ready:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.OneShotFlag.t07_chunk_ready

/--
info: Trust assumptions used by VeriTile.Dist.Protocol.AtomicAccumulation.atomicAccumulation_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Protocol.AtomicAccumulation.atomicAccumulation_correct
