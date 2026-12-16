import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedLoweredSim
import VeriTile.Dist.Meta.PrintTrustAssumptions
import tests.lean.dist.D3WholeLaunch

/-! # D3 R rows (#1534): pinned trust prints

R1–R4 on both `has_input_off` routes (`RepairedLoweredSim`) rest on exactly one trust assumption,
A23 `d3_signal_wait_acquire` (signed A23 row: a premise of the R rows). The mutation controls (a wrong offset in the caller's scan 2,
a dropped wait in the caller lowering) are run on the module and reverted; PR #1751 records them. -/

open VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim

/-- info: Trust assumptions used by d3Lowered_R1_safe:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R1_safe

/-- info: Trust assumptions used by d3Lowered_R2_implementsAll:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R2_implementsAll

/-- info: Trust assumptions used by d3Lowered_R3_completes:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R3_completes

/-- info: Trust assumptions used by d3Lowered_R4_canComplete:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R4_canComplete

/-- info: Trust assumptions used by d3LoweredCaller_R1_safe:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R1_safe

/-- info: Trust assumptions used by d3LoweredCaller_R2_implementsAll:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R2_implementsAll

/-- info: Trust assumptions used by d3LoweredCaller_R3_completes:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R3_completes

/-- info: Trust assumptions used by d3LoweredCaller_R4_canComplete:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R4_canComplete

/-! ## Source-model rows (sign candidates, owner list 41 item 1) -/

/-- info: Trust assumptions used by d3Lowered_R1_safe_onModel:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R1_safe_onModel

/-- info: Trust assumptions used by d3Lowered_R2_implementsAll_onModel:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R2_implementsAll_onModel

/-- info: Trust assumptions used by d3Lowered_R3_completes_onModel:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R3_completes_onModel

/-- info: Trust assumptions used by d3Lowered_R4_canComplete_onModel:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3Lowered_R4_canComplete_onModel

/-- info: Trust assumptions used by d3LoweredCaller_R1_safe_onCaller:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R1_safe_onCaller

/-- info: Trust assumptions used by d3LoweredCaller_R2_implementsAll_onCaller:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R2_implementsAll_onCaller

/-- info: Trust assumptions used by d3LoweredCaller_R3_completes_onCaller:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R3_completes_onCaller

/-- info: Trust assumptions used by d3LoweredCaller_R4_canComplete_onCaller:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions d3LoweredCaller_R4_canComplete_onCaller

/-! ## Non-vacuity at the fixed 2 × 2 × 2 geometry

Every premise of the eight rows except A23 is met by one concrete instance: `sampleParams`
(`H = 2`, `maxNumToken = 4`), the minimum buffer sizes, the dirty initial state of
`D3WholeLaunch` (for the `true` route with its `in_offsets` set to the exclusive prefix sum,
`callerSampleInit`) and the `putCellWrites` port. A23 is an opaque registered proposition; given it,
both launches have a completed race-free run (R3), so R2's `ImplementsAll` is not met vacuously. -/

namespace VeriTile.Tests.Dist.D3LoweredSim

open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactCuts
open VeriTile.Tests.Dist.D3WholeLaunch (sampleParams sampleHostLaunch dirtySampleInit dirtySampleInit_valid)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- The `has_input_off = true` host contract at the minimum buffer sizes. -/
theorem sampleCallerHostLaunch :
    D3HostLaunch2x2Caller sampleParams 40 8 (7 * (sampleParams.maxNumToken * sampleParams.H)) :=
  ⟨sampleHostLaunch.host.posTokenLen, le_refl _, le_refl _, le_refl _, by decide,
    sampleHostLaunch.fitsRelay⟩

/-- `dirtySampleInit` with the caller's `in_offsets` set to the exclusive prefix sum of the splits
(the `has_input_off = true` premise, owner list 42 item 1 (a)). -/
noncomputable def callerSampleInit : DistState :=
  { dirtySampleInit with
    cell := fun q =>
      match q.space, q.region, q.offset with
      | .global r, { name := "in_offsets" }, off =>
          if h : r < 4 ∧ off < 4 then .of .nat (sampleParams.sendOffset ⟨r, h.1⟩ ⟨off, h.2⟩)
          else dirtySampleInit.cell q
      | _, _, _ => dirtySampleInit.cell q }

theorem callerSampleInit_valid : ValidInit sampleParams callerSampleInit := by
  intro s d
  fin_cases s <;> fin_cases d <;> rfl

theorem callerSampleInit_prefix : CallerInOffsetsExclusivePrefix sampleParams callerSampleInit := by
  intro r d
  fin_cases r <;> fin_cases d <;> rfl

/-- All eight rows at the sample instance, both reaches. -/
theorem source_rows_nonvacuous (hA23 : Assumption.d3_signal_wait_acquire) (reach : ShmemReach) :
    (SoundLaunch (sourceExactSingleLaunch reach sampleParams putCellWrites) ∧
      DRF (sourceExactSingleLaunch reach sampleParams putCellWrites) dirtySampleInit ∧
      (∀ sched final, Run (sourceExactSingleLaunch reach sampleParams putCellWrites)
        ((sourceExactSingleLaunch reach sampleParams putCellWrites).initial dirtySampleInit) sched final →
        ¬ Fault (sourceExactSingleLaunch reach sampleParams putCellWrites) final)) ∧
    ImplementsAll (sourceExactSingleLaunch reach sampleParams putCellWrites) dirtySampleInit
      (ExactPostcondition 1 sampleParams dirtySampleInit) ∧
    Completes (sourceExactSingleLaunch reach sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach sampleParams putCellWrites) dirtySampleInit ∧
    (SoundLaunch (sourceExactCallerLaunch 1 reach sampleParams putCellWrites) ∧
      DRF (sourceExactCallerLaunch 1 reach sampleParams putCellWrites) callerSampleInit ∧
      (∀ sched final, Run (sourceExactCallerLaunch 1 reach sampleParams putCellWrites)
        ((sourceExactCallerLaunch 1 reach sampleParams putCellWrites).initial callerSampleInit) sched final →
        ¬ Fault (sourceExactCallerLaunch 1 reach sampleParams putCellWrites) final)) ∧
    ImplementsAll (sourceExactCallerLaunch 1 reach sampleParams putCellWrites) callerSampleInit
      (ExactPostcondition 1 sampleParams callerSampleInit) ∧
    Completes (sourceExactCallerLaunch 1 reach sampleParams putCellWrites) callerSampleInit ∧
    CanCompleteFromEveryPrefix (sourceExactCallerLaunch 1 reach sampleParams putCellWrites) callerSampleInit :=
  ⟨d3Lowered_R1_safe_onModel reach _ _ sampleHostLaunch dirtySampleInit_valid hA23,
   d3Lowered_R2_implementsAll_onModel reach _ _ sampleHostLaunch dirtySampleInit_valid hA23,
   d3Lowered_R3_completes_onModel reach _ _ sampleHostLaunch dirtySampleInit_valid hA23,
   d3Lowered_R4_canComplete_onModel reach _ _ sampleHostLaunch dirtySampleInit_valid hA23,
   d3LoweredCaller_R1_safe_onCaller reach _ _ sampleCallerHostLaunch callerSampleInit_valid callerSampleInit_prefix hA23,
   d3LoweredCaller_R2_implementsAll_onCaller reach _ _ sampleCallerHostLaunch callerSampleInit_valid callerSampleInit_prefix hA23,
   d3LoweredCaller_R3_completes_onCaller reach _ _ sampleCallerHostLaunch callerSampleInit_valid callerSampleInit_prefix hA23,
   d3LoweredCaller_R4_canComplete_onCaller reach _ _ sampleCallerHostLaunch callerSampleInit_valid callerSampleInit_prefix hA23⟩

#axiomsClean source_rows_nonvacuous

/-- info: Trust assumptions used by source_rows_nonvacuous:
  d3_signal_wait_acquire (semantic source) -/
#guard_msgs in
#print_trust_assumptions source_rows_nonvacuous

end VeriTile.Tests.Dist.D3LoweredSim
