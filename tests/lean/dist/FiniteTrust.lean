import VeriTile.Dist.FiniteRuns
import bench.dist.moe.all_to_all_single_2d.Proofs.StepBound
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.StepBound
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledStepBound
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedStepBound
import bench.dist.moe.moe_reduce_rs.Proofs.StepBound
import bench.dist.tutorials.T01.Proofs.StepBound
import bench.dist.tutorials.T02.Proofs.StepBound
import bench.dist.tutorials.T03.Proofs.StepBound
import bench.dist.tutorials.T04.Proofs.QuantStepBound
import bench.dist.tutorials.T04.Proofs.StepBound
import bench.dist.tutorials.T05.Proofs.K10Progress
import bench.dist.tutorials.T05.Proofs.K10StepBound
import bench.dist.tutorials.T05.Proofs.K11Progress
import bench.dist.tutorials.T05.Proofs.K11StepBound
import bench.dist.tutorials.T06.Proofs.OtherStepBounds
import bench.dist.tutorials.T06.Proofs.StepBound
import bench.dist.tutorials.T07.Proofs.StepBound
import bench.dist.tutorials.T08.Proofs.StepBound
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1786. A new assumption in any proposed schedule bound or progress
result must change this review surface. -/

/--
info: Trust assumptions used by VeriTile.Dist.CanCompleteFromEveryPrefix.complete_of_no_step:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.CanCompleteFromEveryPrefix.complete_of_no_step

/--
info: Trust assumptions used by VeriTile.Dist.canComplete_of_bounded:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.canComplete_of_bounded

/--
info: Trust assumptions used by VeriTile.Bench.T01.Fixed.WholeBridge.run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T01.Fixed.WholeBridge.run_length_le

/--
info: Trust assumptions used by VeriTile.Bench.T02.RouteB.run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T02.RouteB.run_length_le

/--
info: Trust assumptions used by VeriTile.Bench.T04.Proofs.QuantFinalMemory.pureGridLaunch_run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T04.Proofs.QuantFinalMemory.pureGridLaunch_run_length_le

/--
info: Trust assumptions used by VeriTile.Bench.T05.K10.source_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T05.K10.source_steps

/--
info: Trust assumptions used by VeriTile.Bench.T05.K10.source_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T05.K10.source_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch_progress:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch_progress

/--
info: Trust assumptions used by VeriTile.Bench.T06.FullHost.run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.FullHost.run_length_le

/--
info: Trust assumptions used by VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeAllToAllSingle2D.SingleCall.run_length_le

/--
info: Trust assumptions used by VeriTile.Bench.T03.K3Grid.k3_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T03.K3Grid.k3_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T03.K4Grid.k4_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T03.K4Grid.k4_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T04.HostReturnGrid.step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T04.HostReturnGrid.step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_steps

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoff.ring_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoff.ring_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.AllToAllVdev2DOffset.Collapsed.step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.AllToAllVdev2DOffset.Collapsed.step_bound

/--
info: Trust assumptions used by VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.scan_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes.scan_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure.run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure.run_length_le

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingConsumerComplete.run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingConsumerComplete.run_length_le

/--
info: Trust assumptions used by VeriTile.Dist.Run.length_le_of_decreasing:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Run.length_le_of_decreasing

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaled_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.ScaledConsumer.scaled_steps

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.ScaledRawTransfer.scaledSource_steps

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unified_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unified_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T06.ShardBarrier.step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.ShardBarrier.step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T06.WholeGrid.step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.WholeGrid.step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T06.HostShard.Shape.step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.HostShard.Shape.step_bound

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_single_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_single_bound

/--
info: Trust assumptions used by VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_double_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T06.Proofs.FallbackBarrier.k15_double_bound
