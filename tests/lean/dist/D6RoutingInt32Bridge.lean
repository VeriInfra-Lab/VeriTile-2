import bench.dist.moe.allgather_group_gemm.Proofs.RoutingInt32Bridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 routing kernels `int32` no-overflow bridge (#1944)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.RoutingInt32Bridge`. Closed client checks covering:

1. `int32_no_overflow_routing_discharge_instance`: non-vacuous concrete instances satisfying
   `Int32NoOverflow` (`demoCfg` with non-identity `tiled_m = [1, 0, 2]`, `ntiles = 3`, and the
   exact boundary-below configuration `cfgBoundaryBelow` with `tileSizeM = 2^30 - 1`,
   `numBlockM * tileSizeM = 2^31 - 2`), discharging `RoutingTables` through the explicit signed
   32-bit two's-complement models `runRoutingAndSwizzleI32`, with zero trust assumptions.
2. `int32_consumer_launch_instance`: plugs the `int32` two's-complement routing + swizzle tables
   (`demoI32Res`) into signed `consumerLaunch`, verifying `SoundLaunch`, `DRF`, `Completes`, and
   exact FP16 output readback `[2, 3, 4, 10]`, carrying ONLY A20 `d6_fixed_allgather_gathered`.
3. `int32_overflow_negatives_instance`: sharp concrete overflow negatives just past the
   host-domain bound (`cfgOverflowMPad` at `numBlockM * tileSizeM = 2^31`, `cfgOverflowScatter`
   where `ntokens_pad_by_expert_acc[1]` wraps to `-2^31` even on `-1`-initialized stale memory,
   `cfgOverflowM` where `M = ntokens * topk = 2^31` wraps to `-2^31`, `segmentToStageI32` at
   `tpSize = localTpSize = 2^30 + 1`, and stage prefix sum `[2^30, 2^30]` wrapping to `-2^31`),
   proving `int32` two's-complement wrap breaks `RoutingTables` / stage bounds, with zero trust
   assumptions. -/

namespace VeriTile.Tests.D6RoutingInt32Bridge

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile.Bench.MoeAGGroupGemm.Int32Bridge

/-- Non-vacuous concrete `int32` routing + swizzle discharge on `demoCfg` (`M = 4, rank = 1`,
`tiled_m = [1, 0, 2]`, `ntiles = 3`) and on `cfgBoundaryBelow` (`tileSizeM = 2^30 - 1`,
`numBlockM * tileSizeM = 2^31 - 2`), discharging `RoutingTables` through the signed 32-bit
two's-complement models with zero trust assumptions. -/
theorem int32_no_overflow_routing_discharge_instance :
    Int32NoOverflow demoCfg 2 4 ∧
    demoI32Res.2.ntiles = 3 ∧
    demoI32Res.2.tiledM 0 = 1 ∧ demoI32Res.2.tiledM 1 = 0 ∧ demoI32Res.2.tiledM 2 = 2 ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoI32Res.2.tiledM demoI32Res.1 demoI32Res.2.expertIds demoTopkIds ∧
    (let topk : Nat → Nat := fun t => t
     let schedP1 : List (Fin cfgBoundaryBelow.M) := List.finRange cfgBoundaryBelow.M
     let schedP2 : List (Fin (ntilesFrom cfgBoundaryBelow
       (runCalcSortedGatherIndex cfgBoundaryBelow topk (fun _ => 0) schedP1 schedP1).1)) :=
       List.finRange _
     let resI := runRoutingAndSwizzleI32 cfgBoundaryBelow topk (fun _ => 0) demoSwizStale 0 2 2
       schedP1 schedP1 (schedP2.map Fin.val)
     Int32NoOverflow cfgBoundaryBelow 2 2 ∧
     resI.2.ntiles = 2 ∧
     RoutingTables cfgBoundaryBelow.M cfgBoundaryBelow.tileSizeM 2 cfgBoundaryBelow.numBlockM
       resI.2.tiledM resI.1 resI.2.expertIds topk) := by
  obtain ⟨hno, hnt, ht0, ht1, ht2, hrt⟩ := demo_int32_routing_discharge
  exact ⟨hno, hnt, ht0, ht1, ht2, hrt, boundary_below_int32_discharge⟩

/-- Concrete `int32` routing + swizzle tables plugged into signed `consumerLaunch`, verifying
`SoundLaunch`, `DRF`, `Completes`, and exact FP16 readback `[2, 3, 4, 10]`, carrying ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem int32_consumer_launch_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let swizOut : SwizzleOutputs := {
      expertIds := demoI32Res.2.expertIds
      tiledM := demoI32Res.2.tiledM
      segmentStart := demoI32Res.2.segmentStart
      segmentEnd := demoI32Res.2.segmentEnd
      ntiles := demoI32Res.2.ntiles.toNat }
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoI32Res.1 swizOut
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    SoundLaunch l ∧ DRF l (DistState.single st) ∧ Completes l (DistState.single st) ∧
    (∀ s f, Run l (l.initial (DistState.single st)) s f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) :=
  demo_int32_consumer_launch_values symm reach w gsrc

/-- Sharp concrete overflow negatives just past `Int32NoOverflow`: `M_pad` wrap at
`numBlockM * tileSizeM = 2^31`, scatter offset wrap on `-1`-initialized stale memory,
`M = ntokens * topk = 2^31` wrap for arbitrary schedules, `segment_to_stage` negative wrap at
`tpSize = localTpSize = 2^30 + 1`, and stage prefix-sum wrap at `[2^30, 2^30]`, with zero trust
assumptions. -/
theorem int32_overflow_negatives_instance :
    (let topk : Nat → Nat := fun t => t
     let schedP1 : List (Fin cfgOverflowMPad.M) := List.finRange cfgOverflowMPad.M
     let out1I := runCalcSortedGatherIndexI32 cfgOverflowMPad topk (fun _ => 0) schedP1 schedP1
     let out1N := runCalcSortedGatherIndex cfgOverflowMPad topk (fun _ => 0) schedP1 schedP1
     let resI0 := runRoutingAndSwizzleI32 cfgOverflowMPad topk (fun _ => 0) demoSwizStale 0 2 2
       schedP1 schedP1 [0, 1]
     let resI1 := runRoutingAndSwizzleI32 cfgOverflowMPad topk (fun _ => 1) demoSwizStale 0 2 2
       schedP1 schedP1 [0, 1]
     ¬ Int32NoOverflow cfgOverflowMPad 2 2 ∧
     out1I.2.1 = -(2 ^ 31 : Int) ∧
     out1N.2.1 = 2 ^ 31 ∧
     out1I.2.2 ≠ out1N.2.2 ∧
     ¬ RoutingTables cfgOverflowMPad.M cfgOverflowMPad.tileSizeM 2 cfgOverflowMPad.numBlockM
       resI0.2.tiledM resI0.1 resI0.2.expertIds topk ∧
     ¬ RoutingTables cfgOverflowMPad.M cfgOverflowMPad.tileSizeM 2 cfgOverflowMPad.numBlockM
       resI1.2.tiledM resI1.1 resI1.2.expertIds topk) ∧
    (let topk : Nat → Nat := fun t => t
     let schedP1 : List (Fin cfgOverflowScatter.M) := List.finRange cfgOverflowScatter.M
     let resI := runRoutingAndSwizzleI32 cfgOverflowScatter topk (fun _ => -1) demoSwizStale 0 1 4
       schedP1 schedP1 [0, 1, 2]
     ¬ Int32NoOverflow cfgOverflowScatter 1 4 ∧
     (∀ o : Nat, resI.1 o ≠ (2 : Int)) ∧
     ¬ RoutingTables cfgOverflowScatter.M cfgOverflowScatter.tileSizeM 3 cfgOverflowScatter.numBlockM
       resI.2.tiledM resI.1 resI.2.expertIds topk) ∧
    (∀ (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
        (schedHist schedScatter : List (Fin cfgOverflowM.M)) (schedSwiz : List Nat),
      let resI := runRoutingAndSwizzleI32 cfgOverflowM topkIds staleSorted staleSwiz 0 1 1
        schedHist schedScatter schedSwiz
      ¬ Int32NoOverflow cfgOverflowM 1 1 ∧
      resI.2.ntiles = 0 ∧
      ¬ RoutingTables cfgOverflowM.M cfgOverflowM.tileSizeM resI.2.ntiles.toNat
        cfgOverflowM.numBlockM resI.2.tiledM resI.1 resI.2.expertIds topkIds) ∧
    (segmentToStageI32 (2 ^ 30 : Int) 0 (2 ^ 30 + 1 : Int) (2 ^ 30 + 1 : Int) < 0 ∧
     ntilesByExpertByStageAccFromI32 (fun _ s => if s < 2 then (2 ^ 30 : Int) else 0) 0 1 = -(2 ^ 31 : Int)) := by
  refine ⟨overflow_mpad_wraps_and_fails_routingTables,
    overflow_scatter_offset_wraps_and_fails_routingTables,
    fun topkIds staleSorted staleSwiz schedHist schedScatter schedSwiz => ?_,
    ⟨overflow_stage_span_wraps_negative.2.2, overflow_stage_prefix_sum_wraps.1⟩⟩
  obtain ⟨hnotno, -, -, hnt, hfail⟩ :=
    overflow_M_wraps_and_fails_routingTables topkIds staleSorted staleSwiz schedHist schedScatter schedSwiz
  exact ⟨hnotno, hnt, hfail⟩

#axiomsClean int32_no_overflow_routing_discharge_instance
#axiomsClean int32_consumer_launch_instance
#axiomsClean int32_overflow_negatives_instance

/--
info: Trust assumptions used by int32_no_overflow_routing_discharge_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions int32_no_overflow_routing_discharge_instance

/--
info: Trust assumptions used by int32_consumer_launch_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions int32_consumer_launch_instance

/--
info: Trust assumptions used by int32_overflow_negatives_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions int32_overflow_negatives_instance

end VeriTile.Tests.D6RoutingInt32Bridge
