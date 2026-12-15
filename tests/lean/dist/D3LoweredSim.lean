import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedLoweredSim
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 R rows (#1534): pinned trust prints

R1–R4 on both `has_input_off` routes (`RepairedLoweredSim`) rest on no trust assumption. A23
`d3_signal_wait_acquire` enters at R5. The mutation controls (a wrong offset in the caller's scan 2,
a dropped wait in the caller lowering) are run on the module and reverted; PR #1751 records them. -/

open VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim

/-- info: Trust assumptions used by d3Lowered_R1_safe:
  none -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R1_safe

/-- info: Trust assumptions used by d3Lowered_R2_implementsAll:
  none -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R2_implementsAll

/-- info: Trust assumptions used by d3Lowered_R3_completes:
  none -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R3_completes

/-- info: Trust assumptions used by d3Lowered_R4_canComplete:
  none -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R4_canComplete

/-- info: Trust assumptions used by d3LoweredCaller_R1_safe:
  none -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R1_safe

/-- info: Trust assumptions used by d3LoweredCaller_R2_implementsAll:
  none -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R2_implementsAll

/-- info: Trust assumptions used by d3LoweredCaller_R3_completes:
  none -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R3_completes

/-- info: Trust assumptions used by d3LoweredCaller_R4_canComplete:
  none -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R4_canComplete
