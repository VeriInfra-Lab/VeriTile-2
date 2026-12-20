-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py:138-145,188-197
-- Licence: MIT
-- Changes: transcribed to Lean; check the two barrier sites separately from the reflected local code
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 swizzle kernel behind `SwizzlePerm` and `ntiles_pad` (#1446, Part 2)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel`. Closed client checks covering:

1. `swizzle_source_phases_instance`: node-shape checks (`rfl`) of the quoted
   `threadblock_swizzle_ag_moe_kernel` phases (`setupLoadTwoByTwo`, `tileIndexPhase`,
   `stageHistZeroTwoByTwo`, `stageHistAtomicPhase`, `swizzleScatterPhase` in `SwizzleSources.lean`),
   confirming the relaxed GPU `tl.atomic_add` site returning `off_in_expert_in_stage`,
   `__syncthreads()` CTA barriers, and the four output stores, with zero trust assumptions.
2. `swizzle_discharges_swizzlePerm_and_routingTables_instance`: composes Part 1
   (`runCalcSortedGatherIndex`) + Part 2 (`runThreadblockSwizzle`) on `demoCfg` (`rank = 1`) and
   on multi-node `multiNodeCfg` (`TP = 4, LOCAL_TP = 2, rank = 3`), discharging `SwizzlePerm`,
   `ntiles`, and `RoutingTables` with **zero `SwizzlePerm` premise** and zero trust assumptions.
3. `swizzle_demo_consumer_and_barrier_instance`: plugs Part 1 + Part 2 (`demoSwizRes`, non-identity
   `tiled_m = [1, 0, 2]`, `ntiles = 3`) directly into signed `consumerLaunch` (verifying DRF,
   completion, and exact FP16 output `[2, 3, 4, 10]`) AND post-#1432 `barrierLaunch` (verifying
   `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`), carrying ONLY A20
   `d6_fixed_allgather_gathered`.
4. `swizzle_two_atomic_orders_instance`: two provably distinct swizzle `atomic_add` schedules on
   `swizTwoCfg` (`M = 6`, 2 ranks, 2 experts, `rank = 1`) produce distinct non-identity `tiled_m`
   arrays (`[1, 2, 0, 3]` vs `[2, 1, 0, 3]`) that both yield DRF, completion, and identical FP16
   output cells (`c[0] = 2`, `c[5] = 14`, and all 6 cells equal), carrying ONLY A20
   `d6_fixed_allgather_gathered`.
5. `swizzle_negatives_instance`: all four load-bearing must-fail negative controls (truncated
   `NTILES_NEXT_POW_OF_2 < ntilesPad`, non-atomic duplicate stage slot collision, missing L181
   zero-init of `ntiles_by_expert_by_stage`, and wrong `ntiles_ptr` value) refute `SwizzlePerm` /
   `RoutingTables`, with zero trust assumptions. -/

namespace VeriTile.Tests.D6SwizzleKernel

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle

namespace Prefix
open VeriTile.Interp
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist

private def matrixSig : CallSignature where
  pointers := [("p", .i32)]
  constexpr := ["N"]

-- The fourth column is inactive. Omitting the fallback leaves it undefined.
/-- error: signed matrix load requires other=0 or a provably all-active mask -/
#guard_msgs in
private def paddedWithoutOther (p : RegionName) : ComputeKernel :=
  let N : Nat := 3
  with_local_jit_helpers in with_triton_call matrixSig call_args [] in triton {
    row = tl.arange(0, 2)
    col = tl.arange(0, 4)
    off = row[:, None] * N + col[None, :]
    mr = row < 2
    mc = col < N
    mask = mr[:, None] & mc[None, :]
    counts = tl.load(p + off, mask=mask)
    totals = tl.sum(counts, axis=1)
  }

-- The quoted D6 launch omits other too, but all four lanes are active.
private def tiles : ComputeKernel :=
  tilePrefixTwoByTwo "hist" "id" "m" "start" "stop" "n" "ranks" "tiles" "stage" "acc" 0

private def stage : Body :=
  stagePrefixTwoByTwo "hist" "id" "m" "start" "stop" "n" "ranks" "tiles" "stage" "acc" 0

set_option linter.unusedVariables false in
private def stageCode : ComputeKernel :=
  let ntiles_by_expert_by_stage_ptr : RegionName := "stage"
  let ntiles_by_expert_by_stage_acc_ptr : RegionName := "acc"
  let rank : Int := 0
  let N_EXPERTS : Nat := 2
  let TP_SIZE : Nat := 2
  let LOCAL_TP_SIZE : Nat := 2
  let NTILES_NEXT_POW_OF_2 : Nat := 4
  let BLOCK_SIZE_M : Nat := 2
  let DEBUG : Bool := Bool.false
  with_moe_controls in with_local_jit_helpers in
  with_triton_call swizzleSig call_args [rank := rank] in triton {
    N_EXPERTS_NEXT_POW_OF_2: tl.constexpr = next_power_of_2(N_EXPERTS)
    TP_SIZE_NEXT_POW_OF_2: tl.constexpr = next_power_of_2(TP_SIZE)
    offs_by_expert = tl.arange(0, N_EXPERTS_NEXT_POW_OF_2)
    mask_by_expert = offs_by_expert < N_EXPERTS
    offs_by_rank = tl.arange(0, TP_SIZE_NEXT_POW_OF_2)
    mask_by_rank = (offs_by_rank < TP_SIZE)
    offs_by_expert_by_rank = offs_by_expert[:, None] * TP_SIZE + offs_by_rank[None, :]
    mask_by_expert_by_rank = mask_by_expert[:, None] & mask_by_rank[None, :]
    ntiles_by_expert_by_stage = tl.load(ntiles_by_expert_by_stage_ptr + offs_by_expert_by_rank,
                                        mask=mask_by_expert_by_rank, other=0)
    ntiles_by_expert_by_stage_acc = tl.cumsum(ntiles_by_expert_by_stage, axis=1)
    tl.store(
        ntiles_by_expert_by_stage_acc_ptr + offs_by_expert_by_rank,
        ntiles_by_expert_by_stage_acc,
        mask=mask_by_expert_by_rank,
    )
}

/-- The reflected local client uses exactly the code before and between
the two CTA barriers of the stage prefix. -/
theorem stage_matches : ∃ a b x y, stage.nodes =
    [.code a, .site x, .code b, .site y] ∧
      x.call = .extra .barrier ∧ y.call = .extra .barrier ∧
      a ++ b = stageCode.toAlgKernel.body :=
  ⟨_, _, _, _, rfl, rfl, rfl, rfl⟩

#axiomsClean stage_matches
#print_trust_assumptions stage_matches
reflect_kernel tiles
reflect_kernel stageCode

private def run (kernel : QKernel) (input : RegionName) (counts : List Int)
    (outputs : List (RegionName × Nat)) : Option (List Int) := do
  let initial : State Float := {
    init := fun r i => .mk .int (if r == input then counts[i]?.getD (-99) else -99)
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let v ← interp Binary64.algebra kernel initial
  outputs.mapM fun (r, i) => match v.read r i with
    | .mk .int n => some n
    | _ => none

private def four (name : RegionName) := (List.range 4).map fun i => (name, i)

-- Expert totals 3 and 7 need 2 and 4 tiles. Summing the wrong axis
-- would instead give two totals of 5.
#guard run tiles.mirror "hist" [1, 4, 2, 3] (four "ranks" ++ (four "tiles").take 2) ==
  some [1, 3, 4, 7, 2, 6]
-- Two independent rows of stage counts, with distinct first lanes.
#guard run stageCode.mirror "stage" [0, 2, 3, 1] (four "acc") == some [0, 2, 3, 4]
-- Stress only. This is outside the model's count domain.
#guard run stageCode.mirror "stage" [2147483647, 1, -3, 1] (four "acc") ==
  some [2147483647, -2147483648, -3, -2]

end Prefix

/-- Structural correspondence of the quoted `threadblock_swizzle_ag_moe_kernel` phases at concrete
buffer names and `demoCfg` parameters (`TP = 2, E = 2, NTILES_NEXT_POW_OF_2 = 4, ntiles = 3`). -/
theorem swizzle_source_phases_instance :
    (∃ ins outs body,
      setupLoadTwoByTwo ⟨"cnt"⟩ expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
        ⟨"rankAcc"⟩ ⟨"tileAcc"⟩ ⟨"stageCnt"⟩ ⟨"stageAcc"⟩ 1 = .mk ins outs body ∧
      ins = [⟨"cnt"⟩] ∧ body.length = 9) ∧
    (∃ stmts barSite,
      (tileIndexPhase 4 3).nodes = [.code stmts, .site barSite] ∧
      barSite.call = .extra .barrier) ∧
    (∃ stmts barSite,
      (stageHistZeroTwoByTwo ⟨"cnt"⟩ expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
        ⟨"rankAcc"⟩ ⟨"tileAcc"⟩ ⟨"stageCnt"⟩ ⟨"stageAcc"⟩ 1).nodes =
        [.code stmts, .site barSite] ∧
      barSite.call = .extra .barrier) ∧
    (∃ pre bar1 addrCode atomicSite bindCode bar2,
      (stageHistAtomicPhase ⟨"stageCnt"⟩ ⟨"expIn"⟩ ⟨"stageIn"⟩ 2 4 3).nodes =
        [.code pre, .site bar1, .code addrCode, .site atomicSite, .code bindCode, .site bar2] ∧
      bar1.call = .extra .barrier ∧
      (∃ ptr mask inc, atomicSite.call =
        .extra (.memory ptr mask (.atomic .gpu .relaxed) (.add inc))) ∧
      atomicSite.dest.isSome = Bool.true ∧
      bar2.call = .extra .barrier) ∧
    (∃ pre barSite post,
      (swizzleScatterPhase ⟨"stageAcc"⟩ expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
        ⟨"expIn"⟩ ⟨"stageIn"⟩ ⟨"offExpIn"⟩ ⟨"offStageIn"⟩ ⟨"segSIn"⟩ ⟨"segEIn"⟩ 2 4 3).nodes =
        [.code pre, .site barSite, .code post] ∧
      barSite.call = .extra .barrier ∧
      post.length = 4) :=
  ⟨setupLoadTwoByTwo_structure .., tileIndexPhase_structure ..,
   stageHistZeroTwoByTwo_structure .., stageHistAtomicPhase_structure ..,
   swizzleScatterPhase_structure ..⟩

/-- End-to-end Part 1 + Part 2 discharge of `SwizzlePerm`, `ntiles`, and `RoutingTables` on both
intra-node `demoCfg` (`rank = 1`, non-identity `tiled_m = [1, 0, 2]`) and multi-node `multiNodeCfg`
(`TP = 4, LOCAL_TP = 2, rank = 3`), with zero `SwizzlePerm` premise and zero trust assumptions. -/
theorem swizzle_discharges_swizzlePerm_and_routingTables_instance :
    demoSwizRes.2.ntiles = 3 ∧
    demoSwizRes.2.tiledM 0 = 1 ∧ demoSwizRes.2.tiledM 1 = 0 ∧ demoSwizRes.2.tiledM 2 = 2 ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoSwizRes.2.tiledM demoSwizRes.1 demoSwizRes.2.expertIds demoTopkIds ∧
    (let schedP1 := List.finRange multiNodeCfg.M
     let schedP2 := List.finRange (ntilesFrom multiNodeCfg
       (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1)
     let res := runRoutingAndSwizzle multiNodeCfg multiNodeTopkIds demoStale demoSwizStale 3 2 8
       schedP1 schedP1 schedP2
     res.2.ntiles = 4 ∧
     SwizzlePerm 4 (preExpertOfTile multiNodeCfg multiNodeTopkIds) res.2.tiledM res.2.expertIds ∧
     RoutingTables multiNodeCfg.M multiNodeCfg.tileSizeM 4 multiNodeCfg.numBlockM
       res.2.tiledM res.1 res.2.expertIds multiNodeTopkIds) := by
  obtain ⟨hnt, hrt⟩ :=
    routing_swizzle_discharges_routingTables demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA demoSwizSched demoTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [demo_ntilesPad_eq]; decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
  have hnt3 : demoSwizRes.2.ntiles = 3 := hnt.trans demo_ntilesPad_eq
  rw [show (runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
    demoSchedA demoSchedA demoSwizSched) = demoSwizRes from rfl] at hrt
  rw [hnt3] at hrt
  exact ⟨hnt3, demoSwizRes_vals.2.1, demoSwizRes_vals.2.2.1, demoSwizRes_vals.2.2.2.1, hrt,
    swizzle_multinode_discharge⟩

/-- Concrete Part 1 + Part 2 witness through BOTH signed `consumerLaunch` (exact FP16 readback
`[2, 3, 4, 10]`) AND post-#1432 `barrierLaunch`, with zero `SwizzlePerm` premise and ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem swizzle_demo_consumer_and_barrier_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoSwizRes.1 demoSwizRes.2
    let lC := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 2 1 demoShape.bk 1 demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0
      (3 * ((1 + 1 - 1) / 1)) symm reach w
    SoundLaunch lC ∧ DRF lC (DistState.single st) ∧ Completes lC (DistState.single st) ∧
    (∀ s f, Run lC (lC.initial (DistState.single st)) s f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) ∧
    SoundLaunch lB ∧ DRF lB (DistState.single st) ∧
    (∀ sched f, Run lB (lB.initial (DistState.single st)) sched f → ¬ Fault lB f) ∧
    CanCompleteFromEveryPrefix lB (DistState.single st) ∧
    Completes lB (DistState.single st) := by
  obtain ⟨-, -, -, hSC, hDC, hCC, hOutC⟩ := demo_swizzle_consumer_launch_values symm reach w gsrc
  obtain ⟨hSB, hDB, hNFB, hCanB, hCB⟩ := demo_swizzle_barrier_launch_values symm reach w gsrc
  exact ⟨hSC, hDC, hCC, hOutC, hSB, hDB, hNFB, hCanB, hCB⟩

/-- Two distinct swizzle `atomic_add` schedules produce distinct non-identity `tiled_m` arrays
(`[1, 2, 0, 3]` vs `[2, 1, 0, 3]`) that BOTH yield DRF, completion, and identical FP16 outputs
on `swizTwoCfg` (`M = 6`, 2 ranks, 2 experts), carrying ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem swizzle_two_atomic_orders_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let stA := swizBlockState 4 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      swizTwoResA.1 swizTwoResA.2
    let stB := swizBlockState 4 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      swizTwoResB.1 swizTwoResB.2
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 swizTwoShape.bk 1
      swizTwoShape.topk swizTwoShape.M 1 swizTwoShape.K 1 1 1 1 1 1 1 0 (4 * ((1 + 1 - 1) / 1))
      symm reach w
    swizTwoResA.2.tiledM ≠ swizTwoResB.2.tiledM ∧
    DRF l (DistState.single stA) ∧ Completes l (DistState.single stA) ∧
    DRF l (DistState.single stB) ∧ Completes l (DistState.single stB) ∧
    (∀ sA fA, Run l (l.initial (DistState.single stA)) sA fA → Complete fA →
      ∀ sB fB, Run l (l.initial (DistState.single stB)) sB fB → Complete fB →
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 5⟩ = MemCell.of .fp16 (some 14) ∧
        ∀ t : Fin 6, fA.mem.cell ⟨.global 0, ⟨"c"⟩, t.val⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, t.val⟩) :=
  swizzle_two_atomic_orders_distinct_tiledM_same_output symm reach w gsrc

/-- All four load-bearing must-fail negative controls: truncated `NTILES_NEXT_POW_OF_2 < ntilesPad`,
non-atomic stage slot collision, missing L181 zero-init, and wrong `ntiles_ptr` value each refute
`SwizzlePerm` / `RoutingTables`, with zero trust assumptions. -/
theorem swizzle_negatives_instance :
    (let resBad := runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 2
       demoSchedA demoSchedA demoSwizSched
     ¬ SwizzlePerm 3 (preExpertOfTile demoCfg demoTopkIds) resBad.2.tiledM resBad.2.expertIds ∧
     ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
         resBad.2.tiledM resBad.1 resBad.2.expertIds demoTopkIds) ∧
    (let tiledBad : Nat → Int := fun pm =>
       if pm = 0 then 2 else if pm = 1 then 77 else swizTwoResA.2.tiledM pm
     let expBad : Nat → Int := fun pm =>
       if pm = 1 then 77 else swizTwoResA.2.expertIds pm
     ¬ SwizzlePerm 4 (preExpertOfTile swizTwoCfg swizTwoTopkIds) tiledBad expBad ∧
     ¬ RoutingTables swizTwoCfg.M swizTwoCfg.tileSizeM 4 swizTwoCfg.numBlockM
         tiledBad swizTwoResA.1 expBad swizTwoTopkIds) ∧
    (let out1 := runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA
     let outBad := runThreadblockSwizzleWithInit demoCfg out1.1 1 2 4 demoSwizStale
       (fun _ _ => 1) demoSwizSched
     ¬ SwizzlePerm 3 (preExpertOfTile demoCfg demoTopkIds) outBad.tiledM outBad.expertIds ∧
     ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
         outBad.tiledM out1.2.2 outBad.expertIds demoTopkIds) ∧
    (¬ RoutingTables demoCfg.M demoCfg.tileSizeM 2 demoCfg.numBlockM
        demoSwizRes.2.tiledM demoSwizRes.1 demoSwizRes.2.expertIds demoTopkIds ∧
     ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 4 demoCfg.numBlockM
        demoSwizRes.2.tiledM demoSwizRes.1 demoSwizRes.2.expertIds demoTopkIds) :=
  ⟨truncated_ntiles_pow2_fails.2, non_atomic_stage_collision_fails,
   missing_stage_zero_init_fails.2, wrong_ntiles_out_fails_routingTables⟩

#axiomsClean swizzle_source_phases_instance
#axiomsClean swizzle_discharges_swizzlePerm_and_routingTables_instance
#axiomsClean swizzle_demo_consumer_and_barrier_instance
#axiomsClean swizzle_two_atomic_orders_instance
#axiomsClean swizzle_negatives_instance

/--
info: Trust assumptions used by swizzle_source_phases_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_source_phases_instance

/--
info: Trust assumptions used by swizzle_discharges_swizzlePerm_and_routingTables_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_discharges_swizzlePerm_and_routingTables_instance

/--
info: Trust assumptions used by swizzle_demo_consumer_and_barrier_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_demo_consumer_and_barrier_instance

/--
info: Trust assumptions used by swizzle_two_atomic_orders_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_two_atomic_orders_instance

/--
info: Trust assumptions used by swizzle_negatives_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_negatives_instance

end VeriTile.Tests.D6SwizzleKernel
