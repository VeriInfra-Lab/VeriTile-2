import bench.dist.tutorials.T03.Proofs.K3Grid
import bench.dist.tutorials.T03.Proofs.K4Grid
import bench.dist.tutorials.T04.Correct
import bench.dist.tutorials.T07.Correct
import bench.dist.tutorials.T07.Proofs.AllSchedules
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Trust prints of the signed rows that use decision D9

Decision D9 (`documents/dist/PrimitiveSources.md`, section 6; owner list 23, item 17, 2026-12-14) reads
`signal_wait_until` as a wait call of the NVSHMEM 3.6.5 Data Consistency passage. It is a documented
reading, not a named assumption, so it adds no trust assumption. The census of #1583 found seven signed
rows whose proofs order payload data through the wait; their `#print_trust_assumptions` output is pinned
here, with `hostReturn_roundTrip_correct`, which the census also listed and whose proof uses no ordering
step through the wait,
so a later change of the reading into a named assumption shows up as a diff.
-/

/--
info: Trust assumptions used by VeriTile.Bench.T03.K3Grid.k3_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T03.K3Grid.k3_implementsAll

/--
info: Trust assumptions used by VeriTile.Bench.T03.K4Grid.k4_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T03.K4Grid.k4_implementsAll

/--
info: Trust assumptions used by VeriTile.Bench.T03.K4Grid.k4_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T03.K4Grid.k4_completes

/--
info: Trust assumptions used by VeriTile.Bench.T04.hostReturn_dispatch_correct:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T04.hostReturn_dispatch_correct

/--
info: Trust assumptions used by VeriTile.Bench.T04.hostReturn_combine_correct:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T04.hostReturn_combine_correct

/--
info: Trust assumptions used by VeriTile.Bench.T04.hostReturn_roundTrip_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T04.hostReturn_roundTrip_correct

/--
info: Trust assumptions used by VeriTile.Bench.T07.t07_implementsAll:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.t07_implementsAll

/--
info: Trust assumptions used by VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes
