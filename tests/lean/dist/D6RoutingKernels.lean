-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:100-116,127-142
-- Licence: MIT
-- Changes: transcribed to Lean; two-by-two compute client with separate checks for the three CTA barriers
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import bench.dist.moe.allgather_group_gemm.Proofs.RoutingKernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 routing kernels behind `RoutingTables` (#1446)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.RoutingKernels`. Closed client checks covering:

1. `routing_source_phases_instance`: node-shape checks (`rfl`) of the quoted
   `calc_sorted_gather_index_kernel` phases (`histPhase`, `padPhase`, `scatterPhase` in
   `RoutingSources.lean`), confirming relaxed GPU `tl.atomic_add` sites and `__syncthreads()`
   barriers (`padPhase_structure` checks `[.code stmts, .site barSite]` and the barrier; the
   `0xffffffff` store inside `stmts` is checked by `check_sources.py`), with zero trust
   assumptions.
2. `atomic_order_routingTables_instance`: two provably distinct relaxed-`atomic_add` schedules
   (`demoSchedA = [0, 1, 2, 3]` and `demoSchedB = [1, 0, 2, 3]`) produce distinct
   `sorted_token_ids` arrays (`[0, 1, 2, -1, 3, -1]` vs `[1, 0, 2, -1, 3, -1]`) that BOTH
   discharge `RoutingTables` under the non-trivial swizzle `tiled_m = [2, 0, 1]`, with zero trust
   assumptions.
3. `two_atomic_orders_consumer_instance`: plugs both distinct `sorted_token_ids` tables into signed
   `consumerLaunch` on nonzero FP16-exact inputs (`a = [2, 3, 4, 5]`, `b = [1, 2]`), proving both
   launches are DRF, complete, and write identical output cells `c = [2, 3, 4, 10]`, with the
   stream handoff carried by `hsorted_mem`, `hswiz`, and `hntp` and carrying ONLY A20
   `d6_fixed_allgather_gathered`.
4. `routing_barrier_launch_instance`: connects `calc_sorted_gather_index_kernel` + `SwizzlePerm`
   directly into the post-#1432 frontend `barrierLaunch` across `__syncthreads()` (stream handoff
   carried by `hsorted_mem`, `hswiz`, and `hntp`), carrying ONLY A20
   `d6_fixed_allgather_gathered`.
5. `routing_negatives_instance`: histogram-schedule dependence (`empty_hist_schedule_breaks_output`)
   plus all three must-fail negatives (omitting `0xffffffff` padding, non-atomic duplicate slot
   overwrite, and unswizzled `expert_ids`) violate `RoutingTables`, with zero trust assumptions. -/

namespace VeriTile.Tests.Dist.D6RoutingKernels

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing

namespace Prefix
open VeriTile.Interp
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist

private def phase : Body := prefixTwoByTwo "top" "sorted" "padded" "hist" "ranks" "total" 10

set_option linter.unusedVariables false in
private def prefixClient : ComputeKernel :=
  let topk_ids_ptr : RegionName := "top"
  let sorted_pad_gather_index_ptr : RegionName := "sorted"
  let ntokens_pad_by_expert_acc_ptr : RegionName := "padded"
  let ntokens_by_rank_by_expert_ptr : RegionName := "hist"
  let ntokens_by_expert_by_rank_acc_ptr : RegionName := "ranks"
  let M_pad_ptr : RegionName := "total"
  let ntokens : Int := 10
  let TP_SIZE : Nat := 2
  let NUM_EXPERTS : Nat := 2
  let TOPK : Nat := 1
  let TILE_SIZE_M : Nat := 2
  let BLOCK_SIZE : Nat := 4
  with_moe_controls in with_local_jit_helpers in
  with_triton_call calcSortedSig call_args [ntokens := ntokens] in triton {
    NUM_EXPERTS_NEXT_POW_OF_2: tl.constexpr = next_power_of_2(NUM_EXPERTS)
    TP_SIZE_NEXT_POW_OF_2: tl.constexpr = next_power_of_2(TP_SIZE)
    ntokens_per_rank = ntokens // TP_SIZE
    M_per_rank = ntokens_per_rank * TOPK
    M = ntokens * TOPK
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(M, BLOCK_SIZE)
    offs_by_expert = tl.arange(0, NUM_EXPERTS_NEXT_POW_OF_2)
    mask_by_expert = offs_by_expert < NUM_EXPERTS
    offs_by_rank = tl.arange(0, TP_SIZE_NEXT_POW_OF_2)
    mask_by_rank = offs_by_rank < TP_SIZE
    offs_by_expert_by_rank = offs_by_expert[:, None] * TP_SIZE + offs_by_rank[None, :]
    mask_by_expert_by_rank = mask_by_expert[:, None] & mask_by_rank[None, :]
    offs_by_rank_by_expert = offs_by_rank[:, None] * NUM_EXPERTS + offs_by_expert[None, :]
    mask_by_rank_by_expert = mask_by_rank[:, None] & mask_by_expert[None, :]
    offs_ravel = tl.arange(0, TP_SIZE_NEXT_POW_OF_2 * NUM_EXPERTS_NEXT_POW_OF_2)
    mask_raval = offs_ravel < TP_SIZE * NUM_EXPERTS
    ntokens_by_rank_by_expert = tl.load(ntokens_by_rank_by_expert_ptr + offs_by_rank_by_expert,
                                        mask=mask_by_rank_by_expert, other=0)
    ntokens_by_expert_by_rank = ntokens_by_rank_by_expert.T

    ntokens_by_expert_by_rank_acc = tl.cumsum(ntokens_by_expert_by_rank, axis=1)
    ntokens_by_expert = tl.sum(ntokens_by_expert_by_rank, axis=1)
    ntokens_pad_by_expert = tl.cdiv(ntokens_by_expert, TILE_SIZE_M) * TILE_SIZE_M
    ntokens_pad_by_expert_acc = tl.cumsum(ntokens_pad_by_expert, axis=0)
    M_pad = tl.sum(ntokens_pad_by_expert)
    tl.store(M_pad_ptr, M_pad)
    tl.store(ntokens_pad_by_expert_acc_ptr + offs_by_expert, ntokens_pad_by_expert_acc, mask=mask_by_expert)
    tl.store(ntokens_by_expert_by_rank_acc_ptr + offs_by_expert_by_rank, ntokens_by_expert_by_rank_acc,
             mask=mask_by_expert_by_rank)
}

/-- The compute client executes exactly the three code segments of the
distributed quotation in order. The three intervening sites are CTA
barriers. No cross-thread execution claim is made. -/
theorem clientMatches : ∃ a b c x y z, phase.nodes =
    [.code a, .site x, .code b, .site y, .code c, .site z] ∧
      x.call = .extra .barrier ∧ y.call = .extra .barrier ∧ z.call = .extra .barrier ∧
      a ++ b ++ c = prefixClient.toAlgKernel.body :=
  ⟨_, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl⟩

#axiomsClean clientMatches
#print_trust_assumptions clientMatches

reflect_kernel prefixClient
private def run (hist : List Int) : Option (List Int) := do
  let initial : State Float := {
    init := fun r o => .mk .int (if r == "hist" then hist[o]?.getD (-99) else -99)
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let v ← interp Binary64.algebra prefixClient.mirror initial
  let readInt (r : RegionName) (off : Nat) : Option Int :=
    match v.read r off with
    | .mk .int n => some n
    | _ => none
  return [← readInt "total" 0, ← readInt "padded" 0, ← readInt "padded" 1,
    ← readInt "ranks" 0, ← readInt "ranks" 1, ← readInt "ranks" 2, ← readInt "ranks" 3]
-- Equal rank totals of five, expert totals of three and seven. Padding
-- to even sizes gives four and eight. The transpose changes the prefixes.
#guard run [1, 4, 2, 3] == some [12, 4, 12, 1, 3, 4, 7]
-- Arithmetic stress controls outside the routing model's input domain.
-- Negative data must survive lane selection, and both the scan and
-- the ceiling-division numerator must wrap as signed int32 words.
#guard run [-2, 4, 5, 3] == some [12, 4, 12, -2, 3, 4, 7]
#guard run [2147483647, 1, 1, 1] ==
  some [-2147483644, -2147483646, -2147483644, 2147483647, -2147483648, 1, 2]
#guard run [2147483647, 1, 0, 1] ==
  some [-2147483646, -2147483648, -2147483646, 2147483647, 2147483647, 1, 2]

private def sig : CallSignature where
  pointers := [("p", .i32)]
  constexpr := ["N", "W"]

/-- error: signed int32 cdiv requires a concrete divisor in 1..2147483647 -/
#guard_msgs in
private def zeroWidth (p : RegionName) : ComputeKernel :=
  let N : Nat := 2
  let W : Nat := 0
  with_local_jit_helpers in with_triton_call sig call_args [] in triton {
    i = tl.arange(0, N)
    off = i[:, None] * N + i[None, :]
    a = tl.load(p + off, mask=off < 4, other=0)
    totals = tl.sum(a, axis=1)
    tiles = tl.cdiv(totals, W)
  }

end Prefix

/-- Structural correspondence of the quoted `calc_sorted_gather_index_kernel` phases at concrete
buffer names and `demoCfg` parameters (`TP = 2, E = 2, TOPK = 1, TM = 2, BS = 4, ntokens = 4`). -/
theorem routing_source_phases_instance :
    (∃ pre loopPre atomicSite barSite,
      (histPhase ⟨"topk"⟩ sortedR ⟨"padAcc"⟩ ⟨"cnt"⟩ ⟨"rankAcc"⟩ ⟨"mpad"⟩ 2 2 1 2 4 4).nodes =
        [.code pre,
         .loop "n" (.intRange "__triton_dist_control_5_start" "__triton_dist_control_5_stop"
            "__triton_dist_control_5_step")
           [.code loopPre, .site atomicSite],
         .site barSite] ∧
      (∃ ptr mask inc, atomicSite.call =
        .extra (.memory ptr mask (.atomic .gpu .relaxed) (.add inc))) ∧
      barSite.call = .extra .barrier) ∧
    (∃ stmts barSite,
      (padPhase sortedR 4 6).nodes = [.code stmts, .site barSite] ∧
      barSite.call = .extra .barrier) ∧
    (∃ pre loopPre atomicSite loopPost,
      (scatterPhase ⟨"topk"⟩ sortedR ⟨"padAcc"⟩ ⟨"cnt"⟩ ⟨"rankAcc"⟩ ⟨"mpad"⟩ 2 2 1 2 4 4).nodes =
        [.code pre,
         .loop "n" (.intRange "__triton_dist_control_5_start" "__triton_dist_control_5_stop"
            "__triton_dist_control_5_step")
           [.code loopPre, .site atomicSite, .code loopPost]] ∧
      (∃ ptr mask inc, atomicSite.call =
        .extra (.memory ptr mask (.atomic .gpu .relaxed) (.add inc))) ∧
      atomicSite.dest.isSome = Bool.true) :=
  ⟨histPhase_structure .., padPhase_structure .., scatterPhase_structure ..⟩

/-- Two distinct relaxed-`atomic_add` schedules produce provably distinct `sorted_token_ids` arrays
that BOTH satisfy `RoutingTables` under `demoSwizzle_valid`. -/
theorem atomic_order_routingTables_instance :
    demoSortedA ≠ demoSortedB ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedA demoExpertIds demoTopkIds ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedB demoExpertIds demoTopkIds := by
  refine ⟨demoSortedA_ne_demoSortedB, ?_, ?_⟩
  · rw [← demo_ntilesPad_eq]
    exact calcSortedGatherIndex_swizzle_discharges_routingTables demoCfg demoTopkIds demoStale
      demoSchedA demoSchedA demoTiledM demoExpertIds demoTopkIds_valid demoSchedA_isAtomic
      demoSchedA_isAtomic demoSwizzle_valid
  · rw [← demo_ntilesPad_eq]
    exact calcSortedGatherIndex_swizzle_discharges_routingTables demoCfg demoTopkIds demoStale
      demoSchedB demoSchedB demoTiledM demoExpertIds demoTopkIds_valid demoSchedB_isAtomic
      demoSchedB_isAtomic demoSwizzle_valid

/-- Concrete two-atomic-orders instance through signed `consumerLaunch`: distinct `sorted_token_ids`
arrays BOTH yield DRF, completion, and identical output `[2, 3, 4, 10]`. -/
theorem two_atomic_orders_consumer_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    demoSortedA ≠ demoSortedB ∧
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    DRF l (DistState.single (demoState demoSortedA)) ∧
    Completes l (DistState.single (demoState demoSortedA)) ∧
    DRF l (DistState.single (demoState demoSortedB)) ∧
    Completes l (DistState.single (demoState demoSortedB)) ∧
    (∀ sA fA, Run l (l.initial (DistState.single (demoState demoSortedA))) sA fA → Complete fA →
      ∀ sB fB, Run l (l.initial (DistState.single (demoState demoSortedB))) sB fB → Complete fB →
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩) := by
  obtain ⟨hne, -, -, hDA, hCA, hDB, hCB, hOA, hOB⟩ :=
    demo_two_atomic_orders_distinct_tables_same_output symm reach w gsrc
  refine ⟨hne, hDA, hCA, hDB, hCB, fun sA fA hrA hdA sB fB hrB hdB => ?_⟩
  obtain ⟨a0, a1, a2, a3⟩ := hOA sA fA hrA hdA
  obtain ⟨b0, b1, b2, b3⟩ := hOB sB fB hrB hdB
  exact ⟨a0, a1, a2, a3, a0.trans b0.symm, a1.trans b1.symm, a2.trans b2.symm, a3.trans b3.symm⟩

/-- Direct bridge into post-#1432 frontend `barrierLaunch` across `__syncthreads()` on `demoState`:
`SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, and `Completes`. -/
theorem routing_barrier_launch_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 2 1 demoShape.bk 1 demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0
      (3 * ((1 + 1 - 1) / 1)) symm reach w
    SoundLaunch l ∧ DRF l (DistState.single (demoState demoSortedB)) ∧
    (∀ sched f, Run l (l.initial (DistState.single (demoState demoSortedB))) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l (DistState.single (demoState demoSortedB)) ∧
    Completes l (DistState.single (demoState demoSortedB)) := by
  have hv : ∀ p, ((DistState.single (demoState demoSortedB)).view (gridAgent 0 p)).mem =
      (demoState demoSortedB).mem := view_single_mem (demoState demoSortedB)
  have htbl : tbl ((DistState.single (demoState demoSortedB)).view (gridAgent 0 0)) =
      tbl (demoState demoSortedB) := tbl_congr (hv 0)
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf (demoState demoSortedB) ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0' : Fin demoCfg.tpSize := ⟨0, by decide⟩
  obtain ⟨hS, hD, hNF, -, hCan, hComp⟩ :=
    routing_to_consumer_barrier_launch (DistState.single (demoState demoSortedB)) 0 demoCfg
      1 1 Nat.one_pos ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
      1 1 1 1 1 1 1 1 1 1 demoTopkIds demoStale demoSchedB demoSchedB x pe0' symm reach w
      demoTopkIds_valid demoSchedB_isAtomic demoSchedB_isAtomic
      (by rw [htbl]; funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped,
        demoState, demoMem, sortedR, tiledR]; rfl)
      (by
        rw [htbl]
        have ht : tbl (demoState demoSortedB) tiledR = demoTiledM := by
          funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem, tiledR]
        have he : tbl (demoState demoSortedB) expertsR = demoExpertIds := by
          funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem,
            expertsR, tiledR, sortedR]
        rw [ht, he]
        exact demoSwizzle_valid)
      (by
        rw [htbl, demo_ntilesPad_eq]
        simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem,
          ntilesR, expertsR, tiledR, sortedR])
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 3 = demoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  exact ⟨hS, hD, hNF, hCan, hComp⟩

/-- Histogram-schedule dependence witness plus all three must-fail negatives: an empty histogram
schedule breaks `M_pad`, `sorted_pad_gather_index`, and `RoutingTables`; omitting `0xffffffff`
padding, duplicate slot overwrite, and unswizzled `expert_ids` each refute `RoutingTables`. -/
theorem routing_negatives_instance :
    ((runCalcSortedGatherIndex demoCfg demoTopkIds demoStale [] demoSchedA).2.1 ≠
      (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).2.1 ∧
     ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        demoTiledM (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale [] demoSchedA).2.2
        demoExpertIds demoTopkIds) ∧
    (¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        demoTiledM (fun o => if o = 3 then 0 else demoSortedA o) demoExpertIds demoTopkIds) ∧
    (¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        demoTiledM (fun o => if o = 0 then 1 else if o = 1 then -1 else demoSortedA o)
        demoExpertIds demoTopkIds) ∧
    (¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        demoTiledM demoSortedA (fun pm => if pm = 2 then 1 else 0) demoTopkIds) :=
  ⟨⟨empty_hist_schedule_breaks_output.2.2.1, empty_hist_schedule_breaks_output.2.2.2.2⟩,
   omit_padding_fails_routingTables, duplicate_slot_fails_routingTables,
   unswizzled_experts_fails_routingTables⟩

#axiomsClean routing_source_phases_instance
#axiomsClean atomic_order_routingTables_instance
#axiomsClean two_atomic_orders_consumer_instance
#axiomsClean routing_barrier_launch_instance
#axiomsClean routing_negatives_instance

/--
info: Trust assumptions used by routing_source_phases_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_source_phases_instance

/--
info: Trust assumptions used by atomic_order_routingTables_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions atomic_order_routingTables_instance

/--
info: Trust assumptions used by two_atomic_orders_consumer_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions two_atomic_orders_consumer_instance

/--
info: Trust assumptions used by routing_barrier_launch_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_barrier_launch_instance

/--
info: Trust assumptions used by routing_negatives_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_negatives_instance

end VeriTile.Tests.Dist.D6RoutingKernels
