-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:100-116,127-142
-- Licence: MIT
-- Changes: transcribed to Lean; two-by-two compute client with separate checks for the three CTA barriers
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Adequacy.Exec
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

namespace PrefixReset
open VeriTile.Interp
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist

private def phase2x2 : Body :=
  prefixResetTwoByTwo "top" "sorted" "padded" "hist" "ranks" "total" 10

set_option linter.unusedVariables false in
private def client2x2 : ComputeKernel :=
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
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, tl.cast($((0 : Int)), tl.int32), mask=mask_raval)
}

/-- UNSIGNED. `prefixResetTwoByTwo` lowers to the four local code segments separated by three CTA
barriers, whose concatenation is `client2x2` (including L147 counter reset). -/
theorem prefixResetTwoByTwo_matches : ∃ a b c d x y z, phase2x2.nodes =
    [.code a, .site x, .code b, .site y, .code c, .site z, .code d] ∧
      x.call = .extra .barrier ∧ y.call = .extra .barrier ∧ z.call = .extra .barrier ∧
      a ++ b ++ c ++ d = client2x2.toAlgKernel.body :=
  ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl⟩

private def setupPhase3x3 : Body :=
  setupZeroThreeByThree "top" "sorted" "padded" "hist" "ranks" "total" 9

set_option linter.unusedVariables false in
private def setupClient3x3 : ComputeKernel :=
  let topk_ids_ptr : RegionName := "top"
  let sorted_pad_gather_index_ptr : RegionName := "sorted"
  let ntokens_pad_by_expert_acc_ptr : RegionName := "padded"
  let ntokens_by_rank_by_expert_ptr : RegionName := "hist"
  let ntokens_by_expert_by_rank_acc_ptr : RegionName := "ranks"
  let M_pad_ptr : RegionName := "total"
  let ntokens : Int := 9
  let TP_SIZE : Nat := 3
  let NUM_EXPERTS : Nat := 3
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
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, tl.cast($((0 : Int)), tl.int32), mask=mask_raval)
}

/-- UNSIGNED. `setupZeroThreeByThree` lowers to `setupClient3x3` followed by one CTA barrier. -/
theorem setupZeroThreeByThree_matches : ∃ a x, setupPhase3x3.nodes =
    [.code a, .site x] ∧ x.call = .extra .barrier ∧ a = setupClient3x3.toAlgKernel.body :=
  ⟨_, _, rfl, rfl, rfl⟩

private def phase3x3 : Body :=
  prefixResetThreeByThree "top" "sorted" "padded" "hist" "ranks" "total" 9

set_option linter.unusedVariables false in
private def client3x3 : ComputeKernel :=
  let topk_ids_ptr : RegionName := "top"
  let sorted_pad_gather_index_ptr : RegionName := "sorted"
  let ntokens_pad_by_expert_acc_ptr : RegionName := "padded"
  let ntokens_by_rank_by_expert_ptr : RegionName := "hist"
  let ntokens_by_expert_by_rank_acc_ptr : RegionName := "ranks"
  let M_pad_ptr : RegionName := "total"
  let ntokens : Int := 9
  let TP_SIZE : Nat := 3
  let NUM_EXPERTS : Nat := 3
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
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, tl.cast($((0 : Int)), tl.int32), mask=mask_raval)
}

/-- UNSIGNED. `prefixResetThreeByThree` lowers to the four local code segments separated by three
CTA barriers, whose concatenation is `client3x3` (including L147 counter reset). -/
theorem prefixResetThreeByThree_matches : ∃ a b c d x y z, phase3x3.nodes =
    [.code a, .site x, .code b, .site y, .code c, .site z, .code d] ∧
      x.call = .extra .barrier ∧ y.call = .extra .barrier ∧ z.call = .extra .barrier ∧
      a ++ b ++ c ++ d = client3x3.toAlgKernel.body :=
  ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl⟩

reflect_kernel client2x2
reflect_kernel setupClient3x3
reflect_kernel client3x3

/-- Pure integer-only `CAlgebra Unit` for kernel-checked execution of float-free routing kernels. -/
private def unitCAlgebra : CAlgebra Unit where
  literal _ _ _ := ()
  negInf := ()
  binary _ _ _ _ _ := ()
  unary _ _ _ := ()
  cast _ _ _ _ := ()
  fromNat _ _ := ()
  fromInt _ _ := ()
  fp32Bits _ := ()
  fp32Load _ := ()
  reduceMax _ _ _ _ _ := fun _ => ()
  reduceSum _ _ _ _ _ := fun _ => ()

private def initUnitState (hist : List Int) : State Unit where
  init := fun r o => .mk .int (if r == "hist" then hist[o]?.getD (-99) else -99)
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d

private def readStructInt {α : Type} (v : FP.Structural.State α) (r : RegionName) (off : Nat) : Option Int :=
  match v.mem r off with
  | .mk .int n => some n
  | _ => none

/-- Pure `List`-based tile tabulation (zero `Array`/`HashMap`/`extern`, 100% kernel-reducible). -/
private def materializeList {β : Type} {sh : TileShape} (f : TileIndex sh → β) : TileIndex sh → β :=
  let lanes := (TileShape.allIndices sh).map f
  fun i => lanes[TileShape.linearIndex sh i]'(by
    simp only [lanes, List.length_map, TileShape.length_allIndices]
    exact TileShape.linearIndex_lt sh i)

private theorem materializeList_eq {β : Type} {sh : TileShape} (f : TileIndex sh → β) :
    materializeList f = f := by
  funext i
  simp [materializeList, (List.getElem?_eq_some_iff.mp (VeriTile.Interp.get_allIndices sh i)).2]

/-- Pure association-list state (zero `Std.HashMap` / `String.hash`, 100% kernel-reducible). -/
private structure LState where
  cells : List ((RegionName × Nat) × FP.Structural.Cell Unit) := []
  init  : RegionName → Nat → FP.Structural.Cell Unit
  regs  : List (RegName × Reg Unit) := []
  pids  : Nat → Nat
  numPids : Nat → Nat
  undef : (d : TileDType) → RegionName → Nat → FP.Structural.Value Unit d

private def LState.read (s : LState) (r : RegionName) (o : Nat) : FP.Structural.Cell Unit :=
  match s.cells.find? (fun kv => kv.1 == (r, o)) with
  | some kv => kv.2
  | none => s.init r o

private def LState.getReg (s : LState) (d : TileDType) (sh : TileShape) (n : RegName) :
    Option (FP.Structural.Values Unit d sh) :=
  match s.regs.find? (fun kv => kv.1 == n) with
  | some kv =>
      if hd : kv.2.dtype = d then
        if hs : kv.2.shape = sh then some (hd ▸ hs ▸ kv.2.values) else none
      else none
  | none => none

private def LState.setReg (s : LState) (n : RegName) (d : TileDType) (sh : TileShape)
    (v : FP.Structural.Values Unit d sh) : LState :=
  { s with regs := (n, ⟨d, sh, materializeList v⟩) :: s.regs }

private def LState.write (s : LState) (r : RegionName) (o : Nat) (c : FP.Structural.Cell Unit) : LState :=
  { s with cells := ((r, o), c) :: s.cells }

private def LState.scatter {ι : Type} (s : LState) (l : List ι) (active : ι → Bool)
    (addr : ι → RegionName × Nat) (val : ι → FP.Structural.Cell Unit → FP.Structural.Cell Unit) :
    LState :=
  l.foldl (fun t i =>
    if active i then t.write (addr i).1 (addr i).2 (val i (t.read (addr i).1 (addr i).2))
    else t) s

private def LState.lift (s : LState) : FP.Structural.State Unit where
  mem := s.read
  regs := s.getReg
  pids := s.pids
  numPids := s.numPids
  undef := s.undef

private theorem LState.lift_setReg (s : LState) (n : RegName) (d : TileDType) (sh : TileShape)
    (v : FP.Structural.Values Unit d sh) :
    (s.setReg n d sh v).lift = s.lift.setReg n d sh v := by
  unfold LState.lift LState.setReg FP.Structural.State.setReg
  congr 1
  funext d' sh' n'
  by_cases h : n' = n
  · subst h
    simp only [LState.getReg, List.find?_cons, beq_self_eq_true, ↓reduceIte, materializeList_eq]
  · simp [LState.getReg, beq_iff_eq, h, Ne.symm h]

private theorem LState.lift_write (s : LState) (r : RegionName) (o : Nat) (c : FP.Structural.Cell Unit) :
    (s.write r o c).lift = s.lift.write r o c := by
  unfold LState.lift LState.write FP.Structural.State.write
  congr 1
  funext r' o'
  by_cases h : r' = r ∧ o' = o
  · obtain ⟨rfl, rfl⟩ := h
    simp [LState.read]
  · have hne : (r, o) ≠ (r', o') := fun heq => h ⟨(Prod.mk.inj heq).1.symm, (Prod.mk.inj heq).2.symm⟩
    simp [LState.read, beq_iff_eq, h, hne]

private theorem LState.lift_scatter {ι : Type} (s : LState) (l : List ι) (active : ι → Bool)
    (addr : ι → RegionName × Nat) (val : ι → FP.Structural.Cell Unit → FP.Structural.Cell Unit) :
    (s.scatter l active addr val).lift =
      l.foldl (fun t i =>
        if active i then t.write (addr i).1 (addr i).2 (val i (t.mem (addr i).1 (addr i).2))
        else t) s.lift := by
  unfold LState.scatter
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.foldl_cons]
    by_cases ha : active a = Bool.true
    · simp only [ha, ↓reduceIte]
      rw [ih, LState.lift_write]; rfl
    · simp only [ha, Bool.false_eq_true, ↓reduceIte]
      exact ih s

private def initLState (hist : List Int) : LState where
  init := fun r o => .mk .int (if r == "hist" then hist[o]?.getD (-99) else -99)
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d

set_option maxHeartbeats 1600000 in
private def evalOpL (p : Option ComputeDType) :
    QOp dtype shape → LState → Option (FP.Structural.Values Unit dtype shape)
  | .constNat n, _ => some (fun _ => n)
  | .constInt n, _ => some (fun _ => n)
  | .constBool b, _ => some (fun _ => b)
  | .programId a, s => some (fun _ => s.pids a)
  | .numPrograms a, s => some (fun _ => s.numPids a)
  | .ref d sh n, s => s.getReg d sh n
  | .arange _, _ => some (fun i => i.1.val)
  | .broadcast e _, s | .full _ e, s => do
      let v ← evalOpL p e s
      return fun _ => v PUnit.unit
  | .castNatToInt e, s => do
      let v ← evalOpL p e s
      return fun i => Int.ofNat (v i)
  | .castIntToNat e, s => do
      let v ← evalOpL p e s
      return fun i => (v i).toNat
  | .add d bc a b, s =>
      return FP.Structural.bop (numeric unitCAlgebra p .add d) bc (← evalOpL p a s) (← evalOpL p b s)
  | .sub d bc a b, s =>
      return FP.Structural.bop (numeric unitCAlgebra p .sub d) bc (← evalOpL p a s) (← evalOpL p b s)
  | .mul d bc a b, s =>
      return FP.Structural.bop (numeric unitCAlgebra p .mul d) bc (← evalOpL p a s) (← evalOpL p b s)
  | .div d bc a b, s =>
      return FP.Structural.bop (numeric unitCAlgebra p .div d) bc (← evalOpL p a s) (← evalOpL p b s)
  | .floorDiv h bc a b, s =>
      return FP.Structural.bop (FP.Structural.integralFloorDiv h) bc (← evalOpL p a s) (← evalOpL p b s)
  | .mod h bc a b, s =>
      return FP.Structural.bop (FP.Structural.integralMod h) bc (← evalOpL p a s) (← evalOpL p b s)
  | .bitAnd bc a b, s =>
      return FP.Structural.bop (· &&& ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .bitOr bc a b, s =>
      return FP.Structural.bop (· ||| ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .bitXor bc a b, s =>
      return FP.Structural.bop (· ^^^ ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .shiftLeft bc a b, s =>
      return FP.Structural.bop (· <<< ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .shiftRight bc a b, s =>
      return FP.Structural.bop (· >>> ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .boolAnd bc a b, s =>
      return FP.Structural.bop (· && ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .boolOr bc a b, s =>
      return FP.Structural.bop (· || ·) bc (← evalOpL p a s) (← evalOpL p b s)
  | .boolNot a, s => do
      let v ← evalOpL p a s
      return fun i => !(v i)
  | .lt h bc a b, s => do
      let f ← numericLt unitCAlgebra p h
      return FP.Structural.bop f bc (← evalOpL p a s) (← evalOpL p b s)
  | .gt h bc a b, s => do
      let f ← numericLt unitCAlgebra p h
      return FP.Structural.bop (fun x y => f y x) bc (← evalOpL p a s) (← evalOpL p b s)
  | .eq h bc a b, s => do
      let f ← numericEq unitCAlgebra p h
      return FP.Structural.bop f bc (← evalOpL p a s) (← evalOpL p b s)
  | .ne h bc a b, s => do
      let f ← numericEq unitCAlgebra p h
      return FP.Structural.bop (fun x y => !(f x y)) bc (← evalOpL p a s) (← evalOpL p b s)
  | .le h bc a b, s => do
      let f ← numericLe unitCAlgebra p h
      return FP.Structural.bop f bc (← evalOpL p a s) (← evalOpL p b s)
  | .ge h bc a b, s => do
      let f ← numericLe unitCAlgebra p h
      return FP.Structural.bop (fun x y => f y x) bc (← evalOpL p a s) (← evalOpL p b s)
  | .ptrBase r, _ => some (fun _ => (Region.cast r, 0))
  | .ptrAdd bc a b, s =>
      return FP.Structural.bop (fun (x : RegionName × Nat) (y : Nat) => (x.1, x.2 + y)) bc
        (← evalOpL p a s) (← evalOpL p b s)
  | .ptrSub bc a b, s =>
      return FP.Structural.bop (fun (x : RegionName × Nat) (y : Nat) => (x.1, x.2 - y)) bc
        (← evalOpL p a s) (← evalOpL p b s)
  | .where c a b, s => do
      let vc ← evalOpL p c s
      let va ← evalOpL p a s
      let vb ← evalOpL p b s
      return fun i => if vc i then va i else vb i
  | .ite c a b, s => do
      let vc ← evalOpL p c s
      if vc PUnit.unit then evalOpL p a s else evalOpL p b s
  | .natRequire (shape := shape) c a, s => do
      let vc ← evalOpL p c s
      let va ← evalOpL p a s
      if (TileShape.allIndices shape).all (fun i => vc i) then some va else none
  | .intRequire (shape := shape) c a, s => do
      let vc ← evalOpL p c s
      let va ← evalOpL p a s
      if (TileShape.allIndices shape).all (fun i => vc i) then some va else none
  | .reduceMaxNat ax keepDims e, s => do
      TileShape.discreteMaximum ax keepDims (← evalOpL p e s)
  | .reduceMaxInt ax keepDims e, s => do
      TileShape.discreteMaximum ax keepDims (← evalOpL p e s)
  | .reduceSumInt ax keepDims e, s => do
      TileShape.discreteSum ax keepDims (← evalOpL p e s)
  | .reduceSumBool ax keepDims e, s => do
      return TileShape.discreteBoolSum ax keepDims (← evalOpL p e s)
  | .transpose (batch := batch) a, s => do
      return FP.Structural.transposeValues batch (← evalOpL p a s)
  | .reshape (shape := input) output e, s => do
      let v ← evalOpL p e s
      if h : TileShape.product input = TileShape.product output then
        some (fun i => v (TileShape.reshapeIndex h i))
      else none
  | .remap _ map a, s => do
      let v ← evalOpL p a s
      return fun i => v (map i)
  | .expandDim ax a, s => do
      let v ← evalOpL p a s
      return fun i => v (TileShape.dropInsertedIndex _ ax 1 i)
  | .load d (.region r off) mask _, s => do
      let offsets ← evalOpL p off s
      let addresses : TileIndex shape → RegionName × Nat := fun i => (Region.cast r, offsets i)
      let activeRes : Option (TileIndex shape → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask e | .maskOther e _ => evalOpL p e s
      let active ← activeRes
      let otherRes : Option (FP.Structural.Values Unit d shape) := match mask with
        | .maskOther _ e => evalOpL p e s
        | _ => some (fun i => s.undef d (addresses i).1 (addresses i).2)
      let other ← otherRes
      return fun i => if active i then (s.read (addresses i).1 (addresses i).2).read d else other i
  | .load d (.ptr pe) mask _, s => do
      let addresses ← evalOpL p pe s
      let activeRes : Option (TileIndex shape → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask e | .maskOther e _ => evalOpL p e s
      let active ← activeRes
      let otherRes : Option (FP.Structural.Values Unit d shape) := match mask with
        | .maskOther _ e => evalOpL p e s
        | _ => some (fun i => s.undef d (addresses i).1 (addresses i).2)
      let other ← otherRes
      return fun i => if active i then (s.read (addresses i).1 (addresses i).2).read d else other i
  | _, _ => none
termination_by structural e _ => e

private def evalComputeOpL : QComputeOp cdtype shape → LState →
    Option (FP.Structural.Values Unit cdtype.eraseDType shape)
  | .alg d e, s => evalOpL (some d) e s
  | .const (dtype := .int32) c, _ => some (fun _ => c.toInt)
  | .const (dtype := .uint32) c, _ => some (fun _ => c.toNat)
  | .full _ e, s => do let v ← evalComputeOpL e s; return fun _ => v PUnit.unit
  | .load .int32 mem mask pad, s => evalOpL (some .int32) (.load .int mem mask pad) s
  | .load .uint32 mem mask pad, s => evalOpL (some .uint32) (.load .nat mem mask pad) s
  | _, _ => none
termination_by structural e _ => e

private def evalExprL : QExpr dtype shape → LState → Option (FP.Structural.Values Unit dtype shape)
  | .alg e, s => evalOpL none e s
  | .compute e, s => evalComputeOpL e s
  | _, _ => none

private def storeL {dtype : TileDType} {shape : TileShape}
    (mem : QMemAccess dtype shape) (mask : QMaskOpt dtype shape)
    (values : FP.Structural.Values Unit dtype shape) (s : LState) : Option LState := do
  let addrRes : Option (TileIndex shape → RegionName × Nat) := match mem with
    | .region r off => (evalOpL none off s).map (fun offsets (i : TileIndex shape) => ((Region.cast r : RegionName), offsets i))
    | .ptr e => evalOpL none e s
    | .blockPtr .. => none
  let addresses ← addrRes
  let activeRes : Option (TileIndex shape → Bool) := match mask with
    | .none => some (fun _ => Bool.true)
    | .mask e | .maskOther e _ => evalOpL none e s
  let active ← activeRes
  return s.scatter (TileShape.allIndices shape) active addresses (fun i _ => .mk dtype (values i))

private def stepAlgL : QAlgStmt → LState → Option LState
  | .assign d sh n e, s => do let v ← evalOpL none e s; return s.setReg n d sh v
  | .store _ _ mem e mask, s => do storeL mem mask (← evalOpL none e s) s
  | _, _ => none

mutual
private def runL : Nat → List QStmt → LState → Option LState
  | 0, _, _ => none
  | _ + 1, [], s => some s
  | fuel + 1, st :: rest, s => do
      let t ← stepL fuel st s
      runL fuel rest t
termination_by structural fuel _ _ => fuel

private def stepL : Nat → QStmt → LState → Option LState
  | 0, _, _ => none
  | fuel + 1, st, s =>
      match st with
      | .alg a => stepAlgL a s
      | .assign d sh n e => do let v ← evalExprL e s; return s.setReg n d sh v
      | .store _ _ mem e mask => do storeL mem mask (← evalExprL e s) s
      | .forRange idx start stop stride body => rangeL fuel idx start stop stride body s
      | .forLoop idx n body => loopL fuel idx 0 n body s
      | .ifThen cond body => do
          let c ← evalOpL none cond s
          if c PUnit.unit then runL fuel body s else some s
      | .ifThenElse cond yes no => do
          let c ← evalOpL none cond s
          if c PUnit.unit then runL fuel yes s else runL fuel no s
      | .effectMarker "tl.debug_barrier" => some s
      | _ => none
termination_by structural fuel _ _ => fuel

private def rangeL : Nat → RegName → Nat → Nat → Nat → List QStmt → LState → Option LState
  | 0, _, _, _, _, _, _ => none
  | fuel + 1, idx, cur, stop, stride, body, s =>
      if stride = 0 then none
      else if cur < stop then do
        let t ← runL fuel body (s.setReg idx .nat [] (fun _ => cur))
        rangeL fuel idx (cur + stride) stop stride body t
      else some s
termination_by structural fuel _ _ _ _ _ _ => fuel

private def loopL : Nat → RegName → Nat → Nat → List QStmt → LState → Option LState
  | 0, _, _, _, _, _ => none
  | fuel + 1, idx, start, stop, body, s =>
      if start < stop then do
        let t ← runL fuel body (s.setReg idx .nat [] (fun _ => start))
        loopL fuel idx (start + 1) stop body t
      else some s
termination_by structural fuel _ _ _ _ _ => fuel
end

set_option maxHeartbeats 1600000 in
private theorem evalOpL_sound_aux : ∀ (n : Nat) {dtype : TileDType} {shape : TileShape}
    (p : Option ComputeDType) (e : QOp dtype shape) (_ : sizeOf e < n) (s : LState)
    (v : FP.Structural.Values Unit dtype shape)
    (_ : evalOpL p e s = some v),
    FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift = some v
  | 0, _, _, _, _, hn, _, _, _ => by omega
  | n + 1, dtype, shape, p, e, hn, s, v, h => by
    cases e with
    | constNat | constInt | constBool | programId | numPrograms | ref | arange | ptrBase =>
      exact h
    | broadcast e _ | «full» _ e =>
      cases he : evalOpL p e s with
      | none =>
        change (evalOpL p e s).bind (fun ev => some (fun _ => ev PUnit.unit)) = some v at h
        rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (fun _ => ev PUnit.unit)) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (fun _ => ev PUnit.unit)) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | castNatToInt e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (fun i => Int.ofNat (ev i))) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (fun i => Int.ofNat (ev i))) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (fun i => Int.ofNat (ev i))) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | castIntToNat e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (fun i => (ev i).toNat)) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (fun i => (ev i).toNat)) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (fun i => (ev i).toNat)) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | boolNot e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (fun i => !(ev i))) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (fun i => !(ev i))) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (fun i => !(ev i))) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | transpose e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (FP.Structural.transposeValues _ ev)) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (FP.Structural.transposeValues _ ev)) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (FP.Structural.transposeValues _ ev)) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | remap _ map e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (fun i => ev (map i))) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (fun i => ev (map i))) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (fun i => ev (map i))) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | expandDim ax e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (fun i => ev (TileShape.dropInsertedIndex _ ax 1 i))) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (fun i => ev (TileShape.dropInsertedIndex _ ax 1 i))) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (fun i => ev (TileShape.dropInsertedIndex _ ax 1 i))) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | reduceSumBool ax keepDims e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => some (TileShape.discreteBoolSum ax keepDims ev)) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => some (TileShape.discreteBoolSum ax keepDims ev)) = some v at h
        rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => some (TileShape.discreteBoolSum ax keepDims ev)) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he, ← h]; rfl
    | reduceMaxNat ax keepDims e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => TileShape.discreteMaximum ax keepDims ev) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => TileShape.discreteMaximum ax keepDims ev) = some v at h
        rw [he] at h; simp only [Option.bind_some] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => TileShape.discreteMaximum ax keepDims ev) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he]; exact h
    | reduceMaxInt ax keepDims e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => TileShape.discreteMaximum ax keepDims ev) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => TileShape.discreteMaximum ax keepDims ev) = some v at h
        rw [he] at h; simp only [Option.bind_some] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => TileShape.discreteMaximum ax keepDims ev) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he]; exact h
    | reduceSumInt ax keepDims e =>
      cases he : evalOpL p e s with
      | none => change (evalOpL p e s).bind (fun ev => TileShape.discreteSum ax keepDims ev) = some v at h; rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => TileShape.discreteSum ax keepDims ev) = some v at h
        rw [he] at h; simp only [Option.bind_some] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => TileShape.discreteSum ax keepDims ev) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he]; exact h
    | reshape _ e =>
      cases he : evalOpL p e s with
      | none =>
        change (evalOpL p e s).bind (fun ev => if hsh : TileShape.product _ = TileShape.product shape then
          some (fun i => ev (TileShape.reshapeIndex hsh i)) else none) = some v at h
        rw [he] at h; cases h
      | some ev =>
        change (evalOpL p e s).bind (fun ev => if hsh : TileShape.product _ = TileShape.product shape then
          some (fun i => ev (TileShape.reshapeIndex hsh i)) else none) = some v at h
        rw [he] at h; simp only [Option.bind_some] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift).bind
          (fun ev => if hsh : TileShape.product _ = TileShape.product shape then
            some (fun i => ev (TileShape.reshapeIndex hsh i)) else none) = some v
        rw [evalOpL_sound_aux n p e (by simp at hn; omega) s ev he]; exact h
    | add d bc a b | sub d bc a b | mul d bc a b | div d bc a b =>
      cases ha : evalOpL p a s with
      | none =>
        change (evalOpL p a s).bind (fun va => (evalOpL p b s).bind (fun vb =>
          some (FP.Structural.bop (numeric unitCAlgebra p _ d) bc va vb))) = some v at h
        rw [ha] at h; cases h
      | some va =>
        cases hb : evalOpL p b s with
        | none =>
          change (evalOpL p a s).bind (fun va => (evalOpL p b s).bind (fun vb =>
            some (FP.Structural.bop (numeric unitCAlgebra p _ d) bc va vb))) = some v at h
          rw [ha, hb] at h; cases h
        | some vb =>
          change (evalOpL p a s).bind (fun va => (evalOpL p b s).bind (fun vb =>
            some (FP.Structural.bop (numeric unitCAlgebra p _ d) bc va vb))) = some v at h
          rw [ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
          change (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
            (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
              some (FP.Structural.bop (FP.Structural.numeric unitCAlgebra.lift p _ d) bc va vb))) = some v
          rw [evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, numeric_lift, ← h]; rfl
    | floorDiv h' bc a b | mod h' bc a b
    | bitAnd bc a b | bitOr bc a b | bitXor bc a b
    | shiftLeft bc a b | shiftRight bc a b
    | boolAnd bc a b | boolOr bc a b
    | ptrAdd bc a b | ptrSub bc a b =>
      cases ha : evalOpL p a s with
      | none =>
        change (evalOpL p a s).bind (fun va => (evalOpL p b s).bind (fun vb =>
          some (FP.Structural.bop _ bc va vb))) = some v at h
        rw [ha] at h; cases h
      | some va =>
        cases hb : evalOpL p b s with
        | none =>
          change (evalOpL p a s).bind (fun va => (evalOpL p b s).bind (fun vb =>
            some (FP.Structural.bop _ bc va vb))) = some v at h
          rw [ha, hb] at h; cases h
        | some vb =>
          change (evalOpL p a s).bind (fun va => (evalOpL p b s).bind (fun vb =>
            some (FP.Structural.bop _ bc va vb))) = some v at h
          rw [ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
          change (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
            (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
              some (FP.Structural.bop _ bc va vb))) = some v
          rw [evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | lt h' bc a b =>
      cases hf : numericLt unitCAlgebra p h' with
      | none =>
        change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
        rw [hf] at h; cases h
      | some f =>
        cases ha : evalOpL p a s with
        | none =>
          change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
          rw [hf, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; cases h
          | some vb =>
            change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.numericLt unitCAlgebra.lift p h').bind (fun f =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (FP.Structural.bop f bc va vb)))) = some v
            rw [numericLt_lift, hf, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | gt h' bc a b =>
      cases hf : numericLt unitCAlgebra p h' with
      | none =>
        change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
        rw [hf] at h; cases h
      | some f =>
        cases ha : evalOpL p a s with
        | none =>
          change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
          rw [hf, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; cases h
          | some vb =>
            change (numericLt unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.numericLt unitCAlgebra.lift p h').bind (fun f =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v
            rw [numericLt_lift, hf, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | le h' bc a b =>
      cases hf : numericLe unitCAlgebra p h' with
      | none =>
        change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
        rw [hf] at h; cases h
      | some f =>
        cases ha : evalOpL p a s with
        | none =>
          change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
          rw [hf, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; cases h
          | some vb =>
            change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.numericLe unitCAlgebra.lift p h').bind (fun f =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (FP.Structural.bop f bc va vb)))) = some v
            rw [numericLe_lift, hf, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | ge h' bc a b =>
      cases hf : numericLe unitCAlgebra p h' with
      | none =>
        change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
        rw [hf] at h; cases h
      | some f =>
        cases ha : evalOpL p a s with
        | none =>
          change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
          rw [hf, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; cases h
          | some vb =>
            change (numericLe unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.numericLe unitCAlgebra.lift p h').bind (fun f =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (FP.Structural.bop (fun x y => f y x) bc va vb)))) = some v
            rw [numericLe_lift, hf, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | eq h' bc a b =>
      cases hf : numericEq unitCAlgebra p h' with
      | none =>
        change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
        rw [hf] at h; cases h
      | some f =>
        cases ha : evalOpL p a s with
        | none =>
          change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
          rw [hf, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; cases h
          | some vb =>
            change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop f bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.numericEq unitCAlgebra.lift p h').bind (fun f =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (FP.Structural.bop f bc va vb)))) = some v
            rw [numericEq_lift, hf, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | ne h' bc a b =>
      cases hf : numericEq unitCAlgebra p h' with
      | none =>
        change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => !(f x y)) bc va vb)))) = some v at h
        rw [hf] at h; cases h
      | some f =>
        cases ha : evalOpL p a s with
        | none =>
          change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => !(f x y)) bc va vb)))) = some v at h
          rw [hf, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => !(f x y)) bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; cases h
          | some vb =>
            change (numericEq unitCAlgebra p h').bind (fun f => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (FP.Structural.bop (fun x y => !(f x y)) bc va vb)))) = some v at h
            rw [hf, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.numericEq unitCAlgebra.lift p h').bind (fun f =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (FP.Structural.bop (fun x y => !(f x y)) bc va vb)))) = some v
            rw [numericEq_lift, hf, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | «where» c a b =>
      cases hc : evalOpL p c s with
      | none =>
        change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
          (evalOpL p b s).bind (fun vb => some (fun i => if vc i then va i else vb i)))) = some v at h
        rw [hc] at h; cases h
      | some vc =>
        cases ha : evalOpL p a s with
        | none =>
          change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
            (evalOpL p b s).bind (fun vb => some (fun i => if vc i then va i else vb i)))) = some v at h
          rw [hc, ha] at h; cases h
        | some va =>
          cases hb : evalOpL p b s with
          | none =>
            change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (fun i => if vc i then va i else vb i)))) = some v at h
            rw [hc, ha, hb] at h; cases h
          | some vb =>
            change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
              (evalOpL p b s).bind (fun vb => some (fun i => if vc i then va i else vb i)))) = some v at h
            rw [hc, ha, hb] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.evalOp unitCAlgebra.lift p c.toReal s.lift).bind (fun vc =>
              (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
                (FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift).bind (fun vb =>
                  some (fun i => if vc i then va i else vb i)))) = some v
            rw [evalOpL_sound_aux n p c (by simp at hn; omega) s vc hc, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha, evalOpL_sound_aux n p b (by simp at hn; omega) s vb hb, ← h]; rfl
    | ite c a b =>
      cases hc : evalOpL p c s with
      | none =>
        change (evalOpL p c s).bind (fun vc => if vc PUnit.unit then evalOpL p a s else evalOpL p b s) = some v at h
        rw [hc] at h; cases h
      | some vc =>
        change (evalOpL p c s).bind (fun vc => if vc PUnit.unit then evalOpL p a s else evalOpL p b s) = some v at h
        rw [hc] at h; simp only [Option.bind_some] at h
        change (FP.Structural.evalOp unitCAlgebra.lift p c.toReal s.lift).bind (fun vc =>
          if vc PUnit.unit then FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift
          else FP.Structural.evalOp unitCAlgebra.lift p b.toReal s.lift) = some v
        rw [evalOpL_sound_aux n p c (by simp at hn; omega) s vc hc]; simp only [Option.bind_some]
        by_cases hcond : vc PUnit.unit = Bool.true
        · simp only [if_pos hcond] at h ⊢; exact evalOpL_sound_aux n p a (by simp at hn; omega) s v h
        · simp only [if_neg hcond] at h ⊢; exact evalOpL_sound_aux n p b (by simp at hn; omega) s v h
    | natRequire c a | intRequire c a =>
      cases hc : evalOpL p c s with
      | none =>
        change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
          if (TileShape.allIndices shape).all (fun i => vc i) then some va else none)) = some v at h
        rw [hc] at h; cases h
      | some vc =>
        cases ha : evalOpL p a s with
        | none =>
          change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
            if (TileShape.allIndices shape).all (fun i => vc i) then some va else none)) = some v at h
          rw [hc, ha] at h; cases h
        | some va =>
          change (evalOpL p c s).bind (fun vc => (evalOpL p a s).bind (fun va =>
            if (TileShape.allIndices shape).all (fun i => vc i) then some va else none)) = some v at h
          rw [hc, ha] at h; simp only [Option.bind_some] at h
          change (FP.Structural.evalOp unitCAlgebra.lift p c.toReal s.lift).bind (fun vc =>
            (FP.Structural.evalOp unitCAlgebra.lift p a.toReal s.lift).bind (fun va =>
              if (TileShape.allIndices shape).all (fun i => vc i) then some va else none)) = some v
          rw [evalOpL_sound_aux n p c (by simp at hn; omega) s vc hc, evalOpL_sound_aux n p a (by simp at hn; omega) s va ha]; exact h
    | load _ mem mask pad =>
      cases mem with
      | blockPtr _ _ => cases h
      | region r off =>
        cases mask with
        | none =>
          cases hoff : evalOpL p off s with
          | none =>
            change (evalOpL p off s).bind (fun offsets => some (fun i =>
              if Bool.true then (s.read (Region.cast r) (offsets i)).read dtype
              else s.undef dtype (Region.cast r) (offsets i))) = some v at h
            rw [hoff] at h; cases h
          | some offs =>
            have hoffS := evalOpL_sound_aux n p off (by simp at hn; omega) s offs hoff
            change (evalOpL p off s).bind (fun offsets => some (fun i =>
              if Bool.true then (s.read (Region.cast r) (offsets i)).read dtype
              else s.undef dtype (Region.cast r) (offsets i))) = some v at h
            rw [hoff] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change ((FP.Structural.evalOp unitCAlgebra.lift p off.toReal s.lift).map
              (fun offsets (i : TileIndex shape) => ((Region.cast r : RegionName), offsets i))).bind (fun addresses =>
                some (fun i => if Bool.true then (s.lift.mem (addresses i).1 (addresses i).2).read dtype
                  else s.lift.undef dtype (addresses i).1 (addresses i).2)) = some v
            rw [hoffS]; simp only [Option.map_some, Option.bind_some, LState.lift, ← h]
        | mask em =>
          cases hoff : evalOpL p off s with
          | none =>
            change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
              some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                else s.undef dtype (Region.cast r) (offsets i)))) = some v at h
            rw [hoff] at h; cases h
          | some offs =>
            have hoffS := evalOpL_sound_aux n p off (by simp at hn; omega) s offs hoff
            cases hm : evalOpL p em s with
            | none =>
              change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
                some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                  else s.undef dtype (Region.cast r) (offsets i)))) = some v at h
              rw [hoff, hm] at h; cases h
            | some act =>
              change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
                some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                  else s.undef dtype (Region.cast r) (offsets i)))) = some v at h
              rw [hoff, hm] at h; simp only [Option.bind_some, Option.some.injEq] at h
              change ((FP.Structural.evalOp unitCAlgebra.lift p off.toReal s.lift).map
                (fun offsets (i : TileIndex shape) => ((Region.cast r : RegionName), offsets i))).bind (fun addresses =>
                  (FP.Structural.evalOp unitCAlgebra.lift p em.toReal s.lift).bind (fun active =>
                    some (fun i => if active i then (s.lift.mem (addresses i).1 (addresses i).2).read dtype
                      else s.lift.undef dtype (addresses i).1 (addresses i).2))) = some v
              rw [hoffS, evalOpL_sound_aux n p em (by simp at hn; omega) s act hm]; simp only [Option.map_some, Option.bind_some, LState.lift, ← h]
        | maskOther em eo =>
          cases hoff : evalOpL p off s with
          | none =>
            change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
              (evalOpL p eo s).bind (fun other =>
                some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                  else other i)))) = some v at h
            rw [hoff] at h; cases h
          | some offs =>
            have hoffS := evalOpL_sound_aux n p off (by simp at hn; omega) s offs hoff
            cases hm : evalOpL p em s with
            | none =>
              change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
                (evalOpL p eo s).bind (fun other =>
                  some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                    else other i)))) = some v at h
              rw [hoff, hm] at h; cases h
            | some act =>
              cases ho : evalOpL p eo s with
              | none =>
                change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
                  (evalOpL p eo s).bind (fun other =>
                    some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                      else other i)))) = some v at h
                rw [hoff, hm, ho] at h; cases h
              | some oth =>
                change (evalOpL p off s).bind (fun offsets => (evalOpL p em s).bind (fun active =>
                  (evalOpL p eo s).bind (fun other =>
                    some (fun i => if active i then (s.read (Region.cast r) (offsets i)).read dtype
                      else other i)))) = some v at h
                rw [hoff, hm, ho] at h; simp only [Option.bind_some, Option.some.injEq] at h
                change ((FP.Structural.evalOp unitCAlgebra.lift p off.toReal s.lift).map
                  (fun offsets (i : TileIndex shape) => ((Region.cast r : RegionName), offsets i))).bind (fun addresses =>
                    (FP.Structural.evalOp unitCAlgebra.lift p em.toReal s.lift).bind (fun active =>
                      (FP.Structural.evalOp unitCAlgebra.lift p eo.toReal s.lift).bind (fun other =>
                        some (fun i => if active i then (s.lift.mem (addresses i).1 (addresses i).2).read dtype
                          else other i)))) = some v
                rw [hoffS, evalOpL_sound_aux n p em (by simp at hn; omega) s act hm, evalOpL_sound_aux n p eo (by simp at hn; omega) s oth ho]
                simp only [Option.map_some, Option.bind_some, LState.lift, ← h]
      | ptr pe =>
        cases mask with
        | none =>
          cases hpe : evalOpL p pe s with
          | none =>
            change (evalOpL p pe s).bind (fun addresses => some (fun i =>
              if Bool.true then (s.read (addresses i).1 (addresses i).2).read dtype
              else s.undef dtype (addresses i).1 (addresses i).2)) = some v at h
            rw [hpe] at h; cases h
          | some addrs =>
            have hpeS := evalOpL_sound_aux n p pe (by simp at hn; omega) s addrs hpe
            change (evalOpL p pe s).bind (fun addresses => some (fun i =>
              if Bool.true then (s.read (addresses i).1 (addresses i).2).read dtype
              else s.undef dtype (addresses i).1 (addresses i).2)) = some v at h
            rw [hpe] at h; simp only [Option.bind_some, Option.some.injEq] at h
            change (FP.Structural.evalOp unitCAlgebra.lift p pe.toReal s.lift).bind (fun addresses =>
              some (fun i => if Bool.true then (s.lift.mem (addresses i).1 (addresses i).2).read dtype
                else s.lift.undef dtype (addresses i).1 (addresses i).2)) = some v
            rw [hpeS]; simp only [Option.bind_some, LState.lift, ← h]
        | mask em =>
          cases hpe : evalOpL p pe s with
          | none =>
            change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
              some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                else s.undef dtype (addresses i).1 (addresses i).2))) = some v at h
            rw [hpe] at h; cases h
          | some addrs =>
            have hpeS := evalOpL_sound_aux n p pe (by simp at hn; omega) s addrs hpe
            cases hm : evalOpL p em s with
            | none =>
              change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
                some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                  else s.undef dtype (addresses i).1 (addresses i).2))) = some v at h
              rw [hpe, hm] at h; cases h
            | some act =>
              change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
                some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                  else s.undef dtype (addresses i).1 (addresses i).2))) = some v at h
              rw [hpe, hm] at h; simp only [Option.bind_some, Option.some.injEq] at h
              change (FP.Structural.evalOp unitCAlgebra.lift p pe.toReal s.lift).bind (fun addresses =>
                (FP.Structural.evalOp unitCAlgebra.lift p em.toReal s.lift).bind (fun active =>
                  some (fun i => if active i then (s.lift.mem (addresses i).1 (addresses i).2).read dtype
                    else s.lift.undef dtype (addresses i).1 (addresses i).2))) = some v
              rw [hpeS, evalOpL_sound_aux n p em (by simp at hn; omega) s act hm]; simp only [Option.bind_some, LState.lift, ← h]
        | maskOther em eo =>
          cases hpe : evalOpL p pe s with
          | none =>
            change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
              (evalOpL p eo s).bind (fun other =>
                some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                  else other i)))) = some v at h
            rw [hpe] at h; cases h
          | some addrs =>
            have hpeS := evalOpL_sound_aux n p pe (by simp at hn; omega) s addrs hpe
            cases hm : evalOpL p em s with
            | none =>
              change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
                (evalOpL p eo s).bind (fun other =>
                  some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                    else other i)))) = some v at h
              rw [hpe, hm] at h; cases h
            | some act =>
              cases ho : evalOpL p eo s with
              | none =>
                change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
                  (evalOpL p eo s).bind (fun other =>
                    some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                      else other i)))) = some v at h
                rw [hpe, hm, ho] at h; cases h
              | some oth =>
                change (evalOpL p pe s).bind (fun addresses => (evalOpL p em s).bind (fun active =>
                  (evalOpL p eo s).bind (fun other =>
                    some (fun i => if active i then (s.read (addresses i).1 (addresses i).2).read dtype
                      else other i)))) = some v at h
                rw [hpe, hm, ho] at h; simp only [Option.bind_some, Option.some.injEq] at h
                change (FP.Structural.evalOp unitCAlgebra.lift p pe.toReal s.lift).bind (fun addresses =>
                  (FP.Structural.evalOp unitCAlgebra.lift p em.toReal s.lift).bind (fun active =>
                    (FP.Structural.evalOp unitCAlgebra.lift p eo.toReal s.lift).bind (fun other =>
                      some (fun i => if active i then (s.lift.mem (addresses i).1 (addresses i).2).read dtype
                        else other i)))) = some v
                rw [hpeS, evalOpL_sound_aux n p em (by simp at hn; omega) s act hm, evalOpL_sound_aux n p eo (by simp at hn; omega) s oth ho]
                simp only [Option.bind_some, LState.lift, ← h]
    | _ => cases h

private theorem evalOpL_sound {dtype : TileDType} {shape : TileShape}
    (p : Option ComputeDType) (e : QOp dtype shape) (s : LState)
    (v : FP.Structural.Values Unit dtype shape)
    (h : evalOpL p e s = some v) :
    FP.Structural.evalOp unitCAlgebra.lift p e.toReal s.lift = some v :=
  evalOpL_sound_aux (sizeOf e + 1) p e (Nat.lt_succ_self _) s v h

private theorem evalComputeOpL_sound {cdtype : ComputeDType} {shape : TileShape}
    (e : QComputeOp cdtype shape) (s : LState) (v : FP.Structural.Values Unit cdtype.eraseDType shape)
    (h : evalComputeOpL e s = some v) :
    FP.Structural.evalComputeOp unitCAlgebra.lift e.toReal s.lift = some v := by
  match cdtype, shape, e with
  | _, _, .alg d op => exact evalOpL_sound (some d) op s v h
  | .int32, [], .const _ => exact h
  | .uint32, [], .const _ => exact h
  | .fp32, [], .const _ | .fp64, [], .const _ => cases h
  | _, _, .«full» _ e =>
    cases he : evalComputeOpL e s with
    | none =>
      change (evalComputeOpL e s).bind (fun ev => some (fun _ => ev PUnit.unit)) = some v at h
      rw [he] at h; cases h
    | some ev =>
      change (evalComputeOpL e s).bind (fun ev => some (fun _ => ev PUnit.unit)) = some v at h
      rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h
      change (FP.Structural.evalComputeOp unitCAlgebra.lift e.toReal s.lift).bind
        (fun ev => some (fun _ => ev PUnit.unit)) = some v
      rw [evalComputeOpL_sound e s ev he]; simp only [Option.bind_some, h]
  | .int32, _, .load .int32 mem mask pad =>
    exact evalOpL_sound (some .int32) (.load .int mem mask pad) s v h
  | .uint32, _, .load .uint32 mem mask pad =>
    exact evalOpL_sound (some .uint32) (.load .nat mem mask pad) s v h
  | .fp32, _, .load _ _ _ _ | .fp64, _, .load _ _ _ _ => cases h
  | _, _, .«bitcast» _ _ _ _ => cases h
termination_by structural e

private theorem evalExprL_sound {dtype : TileDType} {shape : TileShape}
    (e : QExpr dtype shape) (s : LState) (v : FP.Structural.Values Unit dtype shape)
    (h : evalExprL e s = some v) :
    FP.Structural.evalExpr unitCAlgebra.lift e.toReal s.lift = some v := by
  cases e with
  | alg op => exact evalOpL_sound none op s v h
  | compute op => exact evalComputeOpL_sound op s v h
  | _ => simp [evalExprL] at h

private theorem storeL_sound {dtype : TileDType} {shape : TileShape}
    (mem : QMemAccess dtype shape) (mask : QMaskOpt dtype shape)
    (vals : FP.Structural.Values Unit dtype shape) (s t : LState)
    (h : storeL mem mask vals s = some t) :
    FP.Structural.store unitCAlgebra.lift mem.toReal mask.toReal vals s.lift = some t.lift := by
  cases mem with
  | blockPtr _ _ => simp [storeL] at h
  | region r off =>
    simp only [storeL, Option.bind_eq_bind, Option.pure_def] at h
    cases hoff : evalOpL none off s with
    | none => rw [hoff] at h; cases h
    | some offs =>
      rw [hoff] at h; simp only [Option.map_some, Option.bind_some] at h
      have hoffS := evalOpL_sound none off s offs hoff
      cases mask with
      | none =>
        dsimp only at h; simp only [Option.bind_some, Option.some.injEq] at h; subst h
        simp [QMemAccess.toReal, QMaskOpt.toReal, FP.Structural.store, hoffS, LState.lift_scatter]
      | mask em | maskOther em _ =>
        dsimp only at h
        cases hm : evalOpL none em s with
        | none => rw [hm] at h; cases h
        | some act =>
          rw [hm] at h; simp only [Option.bind_some, Option.some.injEq] at h; subst h
          simp [QMemAccess.toReal, QMaskOpt.toReal, FP.Structural.store, hoffS,
            evalOpL_sound none em s act hm, LState.lift_scatter]
  | ptr pe =>
    simp only [storeL, Option.bind_eq_bind, Option.pure_def] at h
    cases hpe : evalOpL none pe s with
    | none => rw [hpe] at h; cases h
    | some addrs =>
      rw [hpe] at h; simp only [Option.bind_some] at h
      have hpeS := evalOpL_sound none pe s addrs hpe
      cases mask with
      | none =>
        dsimp only at h; simp only [Option.bind_some, Option.some.injEq] at h; subst h
        simp [QMemAccess.toReal, QMaskOpt.toReal, FP.Structural.store, hpeS, LState.lift_scatter]
      | mask em | maskOther em _ =>
        dsimp only at h
        cases hm : evalOpL none em s with
        | none => rw [hm] at h; cases h
        | some act =>
          rw [hm] at h; simp only [Option.bind_some, Option.some.injEq] at h; subst h
          simp [QMemAccess.toReal, QMaskOpt.toReal, FP.Structural.store, hpeS,
            evalOpL_sound none em s act hm, LState.lift_scatter]

private theorem stepAlgL_sound (a : QAlgStmt) (s t : LState) (h : stepAlgL a s = some t) :
    FP.Structural.stepAlg unitCAlgebra.lift a.toReal s.lift = some t.lift := by
  cases a with
  | assign d sh n e =>
    simp only [stepAlgL, Option.bind_eq_bind, Option.pure_def] at h
    cases he : evalOpL none e s with
    | none => rw [he] at h; cases h
    | some v =>
      rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h; subst h
      simp [QAlgStmt.toReal, FP.Structural.stepAlg, evalOpL_sound none e s v he, LState.lift_setReg]
  | store d sh mem e mask =>
    simp only [stepAlgL, Option.bind_eq_bind] at h
    cases he : evalOpL none e s with
    | none => rw [he] at h; cases h
    | some v =>
      rw [he] at h; simp only [Option.bind_some] at h
      simp [QAlgStmt.toReal, FP.Structural.stepAlg, evalOpL_sound none e s v he, storeL_sound mem mask v s t h]
  | _ => simp [stepAlgL] at h

private theorem runL_sound :
    ∀ fuel,
      (∀ code s t, runL fuel code s = some t →
        FP.Structural.run unitCAlgebra.lift (QStmt.toRealList code) s.lift = some t.lift) ∧
      (∀ st s t, stepL fuel st s = some t →
        FP.Structural.step unitCAlgebra.lift st.toReal s.lift = some t.lift) ∧
      (∀ idx cur stop stride body s t,
        rangeL fuel idx cur stop stride body s = some t →
        FP.Structural.range unitCAlgebra.lift idx cur stop stride (QStmt.toRealList body) s.lift = some t.lift) ∧
      (∀ idx start stop body s t,
        loopL fuel idx start stop body s = some t →
        FP.Structural.loop unitCAlgebra.lift idx start stop (QStmt.toRealList body) s.lift = some t.lift) := by
  intro fuel
  induction fuel with
  | zero =>
    exact ⟨(fun _ _ _ h => by simp [runL] at h), (fun _ _ _ h => by simp [stepL] at h),
      (fun _ _ _ _ _ _ _ h => by simp [rangeL] at h), (fun _ _ _ _ _ _ h => by simp [loopL] at h)⟩
  | succ k ih =>
    obtain ⟨ihRun, ihStep, ihRange, ihLoop⟩ := ih
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro code s t h
      cases code with
      | nil =>
        simp only [runL, Option.some.injEq] at h; subst h
        simp [QStmt.toRealList, FP.Structural.run]
      | cons st rest =>
        simp only [runL, Option.bind_eq_bind] at h
        cases hs : stepL k st s with
        | none => rw [hs] at h; cases h
        | some mid =>
          rw [hs] at h; simp only [Option.bind_some] at h
          simp only [QStmt.toRealList, FP.Structural.run, Option.bind_eq_bind, ihStep st s mid hs, Option.bind_some]
          exact ihRun rest mid t h
    · intro st s t h
      cases st with
      | alg a => simpa [QStmt.toReal, FP.Structural.step] using stepAlgL_sound a s t h
      | assign d sh n e =>
        simp only [stepL, Option.bind_eq_bind, Option.pure_def] at h
        cases he : evalExprL e s with
        | none => rw [he] at h; cases h
        | some v =>
          rw [he] at h; simp only [Option.bind_some, Option.some.injEq] at h; subst h
          simp [QStmt.toReal, FP.Structural.step, evalExprL_sound e s v he, LState.lift_setReg]
      | store d sh mem e mask =>
        simp only [stepL, Option.bind_eq_bind] at h
        cases he : evalExprL e s with
        | none => rw [he] at h; cases h
        | some v =>
          rw [he] at h; simp only [Option.bind_some] at h
          simp [QStmt.toReal, FP.Structural.step, evalExprL_sound e s v he, storeL_sound mem mask v s t h]
      | forRange idx start stop stride body =>
        simp only [stepL] at h
        simpa [QStmt.toReal, FP.Structural.step] using ihRange idx start stop stride body s t h
      | forLoop idx n body =>
        simp only [stepL] at h
        simpa [QStmt.toReal, FP.Structural.step] using ihLoop idx 0 n body s t h
      | ifThen cond body =>
        simp only [stepL, Option.bind_eq_bind] at h
        cases hc : evalOpL none cond s with
        | none => rw [hc] at h; cases h
        | some c =>
          rw [hc] at h; simp only [Option.bind_some] at h
          simp only [QStmt.toReal, FP.Structural.step, evalOpL_sound none cond s c hc,
            Option.bind_eq_bind, Option.bind_some]
          by_cases hcond : c PUnit.unit = Bool.true
          · simp only [if_pos hcond] at h ⊢; exact ihRun body s t h
          · simp only [if_neg hcond] at h ⊢; cases h; rfl
      | ifThenElse cond yes no =>
        simp only [stepL, Option.bind_eq_bind] at h
        cases hc : evalOpL none cond s with
        | none => rw [hc] at h; cases h
        | some c =>
          rw [hc] at h; simp only [Option.bind_some] at h
          simp only [QStmt.toReal, FP.Structural.step, evalOpL_sound none cond s c hc,
            Option.bind_eq_bind, Option.bind_some]
          by_cases hcond : c PUnit.unit = Bool.true
          · simp only [if_pos hcond] at h ⊢; exact ihRun yes s t h
          · simp only [if_neg hcond] at h ⊢; exact ihRun no s t h
      | effectMarker m =>
        by_cases hm : m = "tl.debug_barrier"
        · subst hm; simp only [stepL, Option.some.injEq] at h; subst h
          simp [QStmt.toReal, FP.Structural.step]
        · simp [stepL, hm] at h
      | _ => simp [stepL] at h
    · intro idx cur stop stride body s t h
      simp only [rangeL] at h
      rw [FP.Structural.range]
      by_cases h0 : stride = 0
      · simp [h0] at h
      · simp only [if_neg h0] at h ⊢
        by_cases hlt : cur < stop
        · simp only [if_pos hlt, Option.bind_eq_bind] at h ⊢
          cases hr : runL k body (s.setReg idx .nat [] (fun _ => cur)) with
          | none => rw [hr] at h; cases h
          | some mid =>
            rw [hr] at h; simp only [Option.bind_some] at h
            rw [← LState.lift_setReg, ihRun body _ mid hr]
            exact ihRange idx (cur + stride) stop stride body mid t h
        · simp only [if_neg hlt, Option.some.injEq] at h ⊢; subst h; rfl
    · intro idx start stop body s t h
      simp only [loopL] at h
      rw [FP.Structural.loop]
      by_cases hlt : start < stop
      · simp only [if_pos hlt, Option.bind_eq_bind] at h ⊢
        cases hr : runL k body (s.setReg idx .nat [] (fun _ => start)) with
        | none => rw [hr] at h; cases h
        | some mid =>
          rw [hr] at h; simp only [Option.bind_some] at h
          rw [← LState.lift_setReg, ihRun body _ mid hr]
          exact ihLoop idx (start + 1) stop body mid t h
      · simp only [if_neg hlt, Option.some.injEq] at h ⊢; subst h; rfl

private def optionHolds {α : Type} (o : Option α) (P : α → Prop) : Prop :=
  match o with
  | some v => P v
  | none => False

private instance {α : Type} (o : Option α) (P : α → Prop) [∀ v, Decidable (P v)] :
    Decidable (optionHolds o P) := by
  cases o with
  | none => exact isFalse id
  | some v => exact inferInstanceAs (Decidable (P v))

private def qBody : QKernel → List QStmt
  | .mk _ _ body => body

private theorem exec_of_fuel (fuel : Nat) (k : ComputeKernel) (kq : QKernel) (h : kq.toReal = k)
    (s : LState) (P : FP.Structural.State Unit → Prop)
    (hres : optionHolds (runL fuel (qBody kq) s) (fun v => P v.lift)) :
    ∃ v, FP.Structural.exec unitCAlgebra.lift k s.lift = some v ∧ P v := by
  subst h
  cases hr : runL fuel (qBody kq) s with
  | none => rw [hr] at hres; exact hres.elim
  | some v =>
    rw [hr] at hres
    cases kq with
    | mk ins outs body =>
      exact ⟨v.lift, (runL_sound fuel).1 body s v hr, hres⟩

private def initHistState (hist : List Int) : State Float where
  init := fun r o => .mk .int (if r == "hist" then hist[o]?.getD (-99) else -99)
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d

private def readIntCell (v : State Float) (r : RegionName) (off : Nat) : Option Int :=
  match v.read r off with
  | .mk .int n => some n
  | _ => none

private def run2x2 (hist : List Int) : Option (List Int) := do
  let v ← interp Binary64.algebra client2x2.mirror (initHistState hist)
  return [← readIntCell v "total" 0,
    ← readIntCell v "padded" 0, ← readIntCell v "padded" 1,
    ← readIntCell v "ranks" 0, ← readIntCell v "ranks" 1,
    ← readIntCell v "ranks" 2, ← readIntCell v "ranks" 3,
    ← readIntCell v "hist" 0, ← readIntCell v "hist" 1,
    ← readIntCell v "hist" 2, ← readIntCell v "hist" 3,
    ← readIntCell v "hist" 4]

private def runSetup3x3 (hist : List Int) : Option (List Int) := do
  let v ← interp Binary64.algebra setupClient3x3.mirror (initHistState hist)
  let active ← (List.range 9).mapM (readIntCell v "hist")
  let masked ← (List.range 7).mapM (fun j => readIntCell v "hist" (9 + j))
  return active ++ masked

private def run3x3 (hist : List Int) : Option (List Int) := do
  let v ← interp Binary64.algebra client3x3.mirror (initHistState hist)
  let tot ← readIntCell v "total" 0
  let pad ← (List.range 4).mapM (readIntCell v "padded")
  let rnk ← (List.range 16).mapM (readIntCell v "ranks")
  let hst ← (List.range 16).mapM (readIntCell v "hist")
  return [tot] ++ pad ++ rnk ++ hst

#guard run2x2 [1, 4, 2, 3] == some [12, 4, 12, 1, 3, 4, 7, 0, 0, 0, 0, -99]
#guard runSetup3x3 [5, 6, 7, 8, 9, 10, 11, 12, 13] ==
  some [0, 0, 0, 0, 0, 0, 0, 0, 0, -99, -99, -99, -99, -99, -99, -99]
#guard run3x3 [1, 2, 0, 0, 1, 2, 2, 0, 1] ==
  some ([12, 4, 8, 12, -99] ++
    [1, 1, 3, 2, 3, 3, 0, 2, 3, -99, -99, -99, -99, -99, -99, -99] ++
    [0, 0, 0, 0, 0, 0, 0, 0, 0, -99, -99, -99, -99, -99, -99, -99])

/-- Concrete `2×2` asymmetric histogram matching `Prefix` (`[1, 4, 2, 3]`: rank 0 has `(1, 4)`,
rank 1 has `(2, 3)`). -/
private def hist2x2List : List Int := [1, 4, 2, 3]
private def hist2x2Fn : Hist := fun r e =>
  if r = 0 then (if e = 0 then 1 else if e = 1 then 4 else 0)
  else if r = 1 then (if e = 0 then 2 else if e = 1 then 3 else 0)
  else 0
private def cfg2x2 : RoutingConfig := ⟨2, 5, 1, 2, 2, by decide, by decide, by decide, by decide, by decide⟩

/-- UNSIGNED. Beyond-`2×2` setup/zero check (`TP_SIZE = 3, NUM_EXPERTS = 3, next_power_of_2 = 4`):
executing the reflected `setupZeroThreeByThree` kernel (`setupClient3x3`) via `FP.Structural.exec`
zeroes all `9` active counter entries `0..8` and preserves all `7` masked-off raveled lanes `9..15`
(`mask_raval = offs_ravel < 9`). -/
theorem setupZeroThreeByThree_zeroes_counters :
    ∃ v, FP.Structural.exec unitCAlgebra.lift setupClient3x3
        (initLState [5, 6, 7, 8, 9, 10, 11, 12, 13]).lift = some v ∧
      (∀ i : Fin 9, readStructInt v "hist" i.val = some 0) ∧
      (∀ j : Fin 7, readStructInt v "hist" (9 + j.val) = some (-99)) := by
  apply exec_of_fuel 64 setupClient3x3 setupClient3x3.mirror setupClient3x3.toReal_mirror
  decide +kernel

/-- UNSIGNED. Machine-checked correspondence on `2×2` (`prefixResetTwoByTwo` vs
`Proofs/RoutingKernels.lean`): `FP.Structural.exec` of the reflected `client2x2` kernel writes the
exact functional model outputs (`mPadFrom`, `ntokensPadByExpertAccFrom`,
`ntokensByExpertByRankAccFrom`), zeroes all `TP_SIZE * NUM_EXPERTS = 4` counter entries in `"hist"`
via L147 (matching `runScatterPhase`'s zeroed initial counter table), and leaves sentinel
`"hist"[4] = -99` untouched. -/
theorem prefixResetTwoByTwo_corresponds_model :
    ∃ v, FP.Structural.exec unitCAlgebra.lift client2x2 (initLState hist2x2List).lift = some v ∧
      readStructInt v "total" 0 = some (mPadFrom cfg2x2 hist2x2Fn : Int) ∧
      (∀ e : Fin 2, readStructInt v "padded" e.val = some (ntokensPadByExpertAccFrom cfg2x2 hist2x2Fn e.val : Int)) ∧
      (∀ e r : Fin 2, readStructInt v "ranks" (e.val * 2 + r.val) =
        some (ntokensByExpertByRankAccFrom hist2x2Fn e.val r.val : Int)) ∧
      (∀ r e : Fin 2, readStructInt v "hist" (r.val * 2 + e.val) = some 0) ∧
      readStructInt v "hist" 4 = some (-99) := by
  apply exec_of_fuel 64 client2x2 client2x2.mirror client2x2.toReal_mirror
  decide +kernel

/-- UNSIGNED. Negative control for L147: omitting the L147 counter reset (`Prefix.prefixClient`)
leaves `"hist"` non-zero (`[1, 4, 2, 3]`), unlike `client2x2` which zeroes all four entries. -/
theorem omit_reset_leaves_hist_nonzero :
    ∃ v, FP.Structural.exec unitCAlgebra.lift Prefix.prefixClient (initLState hist2x2List).lift = some v ∧
      readStructInt v "hist" 0 = some 1 ∧ readStructInt v "hist" 0 ≠ some 0 := by
  apply exec_of_fuel 64 Prefix.prefixClient Prefix.prefixClient.mirror Prefix.prefixClient.toReal_mirror
  decide +kernel

/-- Concrete `3×3` non-power-of-two routing geometry (`TP_SIZE = 3, rows = 3, TOPK = 1,
NUM_EXPERTS = 3, TILE_SIZE_M = 2`) with asymmetric per-(rank, expert) counts:
rank 0: `[1, 2, 0]`, rank 1: `[0, 1, 2]`, rank 2: `[2, 0, 1]`. -/
private def cfg3x3 : RoutingConfig := ⟨3, 3, 1, 3, 2, by decide, by decide, by decide, by decide, by decide⟩
private def topk3x3 : Nat → Nat
  | 0 => 0 | 1 => 1 | 2 => 1
  | 3 => 1 | 4 => 2 | 5 => 2
  | 6 => 0 | 7 => 0 | 8 => 2
  | _ => 0
private def hist3x3List : List Int := [1, 2, 0, 0, 1, 2, 2, 0, 1]
private def hist3x3Fn : Hist := runHistPhase cfg3x3 topk3x3 (List.finRange 9)

/-- UNSIGNED. Machine-checked correspondence beyond `2×2` (`TP_SIZE = 3, NUM_EXPERTS = 3`,
`next_power_of_2(3) = 4`, non-trivial 2D and raveled padding masks):
executing the reflected `prefixResetThreeByThree` kernel (`client3x3`) via `FP.Structural.exec`
on the `runHistPhase` histogram `[1, 2, 0, 0, 1, 2, 2, 0, 1]` produces the EXACT functional model
outputs (`mPadFrom = 12`, `ntokensPadByExpertAccFrom = [4, 8, 12]`,
`ntokensByExpertByRankAccFrom = [1, 1, 3, 2, 3, 3, 0, 2, 3]`), zeroes all `9` entries of `"hist"`
via L147, AND leaves every masked-off lane untouched (`"padded"[3] = -99`, `"ranks"[9..15] = -99`,
`"hist"[9..15] = -99`). -/
theorem prefixResetThreeByThree_corresponds_model :
    (∀ r e : Fin 3, hist3x3List[r.val * 3 + e.val]? = some (hist3x3Fn r.val e.val : Int)) ∧
    ∃ v, FP.Structural.exec unitCAlgebra.lift client3x3 (initLState hist3x3List).lift = some v ∧
      readStructInt v "total" 0 = some (mPadFrom cfg3x3 hist3x3Fn : Int) ∧
      (∀ e : Fin 3, readStructInt v "padded" e.val =
        some (ntokensPadByExpertAccFrom cfg3x3 hist3x3Fn e.val : Int)) ∧
      (∀ e r : Fin 3, readStructInt v "ranks" (e.val * 3 + r.val) =
        some (ntokensByExpertByRankAccFrom hist3x3Fn e.val r.val : Int)) ∧
      (∀ r e : Fin 3, readStructInt v "hist" (r.val * 3 + e.val) = some 0) ∧
      readStructInt v "padded" 3 = some (-99) ∧
      (∀ j : Fin 7, readStructInt v "ranks" (9 + j.val) = some (-99)) ∧
      (∀ j : Fin 7, readStructInt v "hist" (9 + j.val) = some (-99)) := by
  refine ⟨by decide +kernel, ?_⟩
  apply exec_of_fuel 64 client3x3 client3x3.mirror client3x3.toReal_mirror
  decide +kernel

#axiomsClean prefixResetTwoByTwo_matches
#axiomsClean setupZeroThreeByThree_matches
#axiomsClean prefixResetThreeByThree_matches
#axiomsClean prefixResetTwoByTwo_corresponds_model
#axiomsClean omit_reset_leaves_hist_nonzero
#axiomsClean setupZeroThreeByThree_zeroes_counters
#axiomsClean prefixResetThreeByThree_corresponds_model

/--
info: Trust assumptions used by prefixResetTwoByTwo_corresponds_model:
  none
-/
#guard_msgs in
#print_trust_assumptions prefixResetTwoByTwo_corresponds_model

/--
info: Trust assumptions used by setupZeroThreeByThree_zeroes_counters:
  none
-/
#guard_msgs in
#print_trust_assumptions setupZeroThreeByThree_zeroes_counters

/--
info: Trust assumptions used by prefixResetThreeByThree_corresponds_model:
  none
-/
#guard_msgs in
#print_trust_assumptions prefixResetThreeByThree_corresponds_model

end PrefixReset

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
