-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:408-486
-- Licence: MIT
-- Changes: transcribed to Lean; compiled BF16 elected-thread specialization of the repaired persistent producer `moe_gather_ar_grouped_gemm_persistent_kernel` (`moe_reduce_ar_fixed.py:408-486`, omitting the A14 whole-CTA `tid(axis=0)/__syncthreads()/if thread_idx == 0:` wrapper at 479-481) with parametric `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `NUM_SMS`, dimensions, strides, and `A_scale_ptr` address word, plus default-A14 refusal probes, arbitrary-`K` `other=0.0` exact GEMM proofs, and multi-tile persistent loop symbolic execution.
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledLaunch
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Triton.DSL.PythonTensorTuples
import VeriTile.Triton.KernelLemmas.Matmul
import VeriTile.Triton.KernelLemmas.EvalHelpers
import VeriTile.Triton.KernelLemmas.ScatterStore
import VeriTile.Triton.Semantics.Integer
import VeriTile.Triton.Float.SignedCast
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Compiled Persistent Producer of MoE D5 (`moe_gather_ar_grouped_gemm_persistent_kernel`, `#1517` Part 4)

Compiles the **persistent grouped-GEMM producer** (`moe_gather_ar_grouped_gemm_persistent_kernel`,
`moe_reduce_ar_fixed.py:408-486`, BF16 elected-thread specialization, under default
`tritonDist.inferImplicitRegions = true` with zero `set_option` overrides and leaving the E4
source-correspondence excerpt completely untouched):

- `sm_id = tl.program_id(axis=0)`, `M = tl.load(M_ptr)`, `num_block_m = tl.cdiv(M, BLOCK_SIZE_M)`,
  `num_block_n = tl.cdiv(N, BLOCK_SIZE_N)`, `total_blocks = num_block_m * num_block_n`;
- Persistent SM stride loop `for pid in range(sm_id, total_blocks, NUM_SMS):`;
- `pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)` and
  `tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)`;
- Masked `gather_index_ptr` load (`mask=offs_m < M, other=0`), `token_mask = offs_gather_a < M`,
  and `expert_index_ptr` load;
- Full `for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):` loop with `other=0.0` on masked `a` and `b`
  loads (`D5:463-464`), so masked-off K-tail lanes contribute `0` and the grouped-GEMM sum is exact
  for **arbitrary `K`**, including non-divisible `¬ (BLOCK_SIZE_K ∣ K)`;
- Optional `if A_scale_ptr:` FP32 row scaling (`other=0.0`) controlled by caller's physical pointer
  word `addressOf`, BF16 cast `accumulator.to(A_ptr.dtype.element_ty)`, and masked `tl.store` into
  `grouped_gemm_out_ptr`;
- Repaired counter publication (`atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")`),
  conditional `atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")`, and plain
  `tl.store(counter_ptr + group_id, 0)` reset.

Proves:
1. Default-A14 refusal `#guard_msgs` probes explaining why E4 remains untouched.
2. Exact grouped-GEMM accumulation for **arbitrary `K`** (including `¬ (BLOCK_SIZE_K ∣ K)`) thanks
   to `other=0.0` on masked `A`/`B` loads (`pLaneGemmSum_eq_exact`, `scaledPersistGemmVal_eq_exact`).
3. Multi-tile persistent SM loop execution (`NUM_SMS = 2`, covering `total_blocks = 2` for 1 chunk
   and `total_blocks = 4 > NUM_SMS` for 2 chunks where each SM processes 2 tiles sequentially from
   empty registers and zeroed `counter`/`barrier` flags).
4. Exact `Cursor.prepare` characterization of all 7 persistent cuts plus the release-only counter
   variant. -/

namespace VeriTile.Bench.MoeReduceAR.PersistentProducer

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.MoeDType
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch (cntCell gProdCounter gProdBarrier)
open scoped VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ### Section 1: Compiled D5 Persistent Producer Body & Default-A14 Refusal Probes -/

/-- Typed call signature for the compiled BF16 `moe_gather_ar_grouped_gemm_persistent_kernel`
producer, matching `Kernels.gatherArGemmPersistentSignature`. -/
def persistProdProfile : CallSignature where
  pointers := [
    ("A_ptr", .bf16), ("B_ptr", .bf16), ("C_ptr", .bf16),
    ("A_scale_ptr", .fp32), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32), ("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [
    ("N", .integer), ("K", .integer), ("E", .integer),
    ("stride_am", .integer), ("stride_ak", .integer), ("stride_be", .integer),
    ("stride_bk", .integer), ("stride_bn", .integer), ("stride_cm", .integer),
    ("stride_cn", .integer)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N", "NUM_SMS"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 1
private def GROUP_SIZE_N : Nat := 1

/-- Compiled BF16 elected-thread body of repaired `moe_gather_ar_grouped_gemm_persistent_kernel`
(`moe_reduce_ar_fixed.py:408-486`, omitting the A14 whole-CTA election wrapper
`tid(axis=0)/__syncthreads()/if thread_idx == 0:` at 479-481). Compiles under default
`tritonDist.inferImplicitRegions = true` with zero `set_option` overrides. -/
def moeGatherArGroupedGemmPersistentElectedBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_N BLOCK_SIZE_K NUM_SMS : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call persistProdProfile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    sm_id = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_blocks = num_block_m * num_block_n
    for pid in range(sm_id, total_blocks, NUM_SMS):
        pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
        tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_gather_a = tl.load(gather_index_ptr + offs_m, mask=offs_m < M, other=0)
        token_mask = offs_gather_a < M

        offs_be = tl.load(expert_index_ptr + pid_m)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            offs_k = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
            b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

            k_mask = (offs_k < K)
            a_mask = token_mask[:, None] & k_mask[None, :]
            b_mask = k_mask[:, None]

            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            accumulator += tl.dot(a, b)

        if A_scale_ptr:
            scale = tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None], other=0.0)
            accumulator = accumulator * scale

        accumulator = accumulator.to(A_ptr.dtype.element_ty)

        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, accumulator, mask=c_mask)

        count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
        if count == num_block_m * tiles_n_this_group - 1:
            atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
            tl.store(counter_ptr + group_id, 0)
}

/-- Unrepaired (pinned release-only counter, `moe_reduce_ar.py:479`) variant of the compiled
persistent producer body, used for the release-only counter DRF negative control. -/
def moeGatherArGroupedGemmPersistentRelOnlyBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_N BLOCK_SIZE_K NUM_SMS : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call persistProdProfile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    sm_id = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_blocks = num_block_m * num_block_n
    for pid in range(sm_id, total_blocks, NUM_SMS):
        pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
        tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_gather_a = tl.load(gather_index_ptr + offs_m, mask=offs_m < M, other=0)
        token_mask = offs_gather_a < M

        offs_be = tl.load(expert_index_ptr + pid_m)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            offs_k = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
            b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

            k_mask = (offs_k < K)
            a_mask = token_mask[:, None] & k_mask[None, :]
            b_mask = k_mask[:, None]

            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            accumulator += tl.dot(a, b)

        if A_scale_ptr:
            scale = tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None], other=0.0)
            accumulator = accumulator * scale

        accumulator = accumulator.to(A_ptr.dtype.element_ty)

        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, accumulator, mask=c_mask)

        count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
        if count == num_block_m * tiles_n_this_group - 1:
            atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
            tl.store(counter_ptr + group_id, 0)
}

/-! #### Default-A14 Refusal Probes (Documenting Why E4 Remains Untouched) -/

-- Default-A14 refusal probe 1: in the unmodified persistent loop (`D5:441-485`), placing
-- `thread_idx = tid(axis=0)` inside `for pid in range(...)` is rejected under default
-- `tritonDist.inferImplicitRegions = true`.
/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
    for pid in range(0, 4, 2):
        thread_idx = tid(axis=0)
        __syncthreads()
        if thread_idx == 0:
            count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
            if count == num_block_m * tiles_n_this_group - 1:
                atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
                tl.store(counter_ptr + group_id, 0)
}

-- Default-A14 refusal probe 2: hoisting `thread_idx = tid(axis=0)` above `for pid in range(...)`
-- is still rejected under default `tritonDist.inferImplicitRegions = true`.
/-- error: TritonDist: unsupported region control or lane-dependent CTA statement -/
#guard_msgs in
example (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
    thread_idx = tid(axis=0)
    for pid in range(0, 4, 2):
        __syncthreads()
        if thread_idx == 0:
            count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
            if count == num_block_m * tiles_n_this_group - 1:
                atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
                tl.store(counter_ptr + group_id, 0)
}

-- Default-A14 refusal probe 3: omitting the closing `__syncthreads()` after `if thread_idx == 0:`
-- before subsequent CTA work (such as the next persistent iteration's store) is rejected under
-- default `tritonDist.inferImplicitRegions = true`.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
    thread_idx = tid(axis=0)
    __syncthreads()
    if thread_idx == 0:
        count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
        if count == num_block_m * tiles_n_this_group - 1:
            atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
            tl.store(counter_ptr + group_id, 0)
    tl.store(counter_ptr + group_id, 0)
}

noncomputable section

/-! ### Section 2: Persistent Configuration, SM Actors, PCs, and Exact AST Cuts -/

/-- Parametric geometry and layout configuration for the compiled D5 persistent GEMM producer
(`NUM_SMS = 2`) composed with the `P`-CTA × `N_CHUNKS ∈ {1, 2}` consumer.
Unlike the nonpersistent kernel, `K` is completely arbitrary (no `BK ∣ K` divisibility
requirement) because `moe_gather_ar_grouped_gemm_persistent_kernel` passes `other=0.0` on masked
`A_ptr`/`B_ptr` loads (`D5:463-464`). -/
structure PersistConfig where
  P : Nat
  hP : 0 < P
  twoChunks : Bool
  BK : Nat
  hBK : 0 < BK
  K : Nat
  E : Nat
  sam : Nat
  sak : Nat
  sbe : Nat
  sbk : Nat
  sbn : Nat
  addressOf : RegionName → UInt64

/-- Whether the compiled persistent producer's `if A_scale_ptr:` branch is active. -/
def PersistConfig.hasScale (cfg : PersistConfig) : Bool :=
  cfg.addressOf "A_scale_ptr" != (0 : UInt64)

/-- Total columns `N = chunkCount twoChunks * P`. -/
def PersistConfig.N (cfg : PersistConfig) : Nat :=
  totalCols cfg.P cfg.twoChunks

/-- Persistent producer SM actor `(r, sm)` with `sm ∈ {0, 1}` (`sm_id = tl.program_id(axis=0)`).
Disjoint from all consumer CTAs `.cta ⟨r, p⟩`. -/
def persistProd (r : Fin 2) (sm : Fin 2) : Agent :=
  .thread ⟨r.val, [sm.val]⟩ 0 0

/-- Specialized repaired compiled persistent producer body (`NUM_SMS = 2`) for `cfg`. -/
def d5PersistBody (cfg : PersistConfig) : Body :=
  moeGatherArGroupedGemmPersistentElectedBody
    "A_ptr" "B_ptr" "grouped_gemm_out_ptr" "A_scale_ptr"
    "gather_index_ptr" "expert_index_ptr" "M_ptr"
    "gemm_counter" "gemm_done_flag_ptr"
    cfg.P cfg.BK 2
    (cfg.N : Int) (cfg.K : Int) (cfg.E : Int)
    (cfg.sam : Int) (cfg.sak : Int)
    (cfg.sbe : Int) (cfg.sbk : Int) (cfg.sbn : Int)
    (cfg.N : Int) 1
    cfg.addressOf

/-- Specialized pinned release-only counter compiled persistent producer body (`NUM_SMS = 2`). -/
def d5PersistRelOnlyBody (cfg : PersistConfig) : Body :=
  moeGatherArGroupedGemmPersistentRelOnlyBody
    "A_ptr" "B_ptr" "grouped_gemm_out_ptr" "A_scale_ptr"
    "gather_index_ptr" "expert_index_ptr" "M_ptr"
    "gemm_counter" "gemm_done_flag_ptr"
    cfg.P cfg.BK 2
    (cfg.N : Int) (cfg.K : Int) (cfg.E : Int)
    (cfg.sam : Int) (cfg.sak : Int)
    (cfg.sbe : Int) (cfg.sbk : Int) (cfg.sbn : Int)
    (cfg.N : Int) 1
    cfg.addressOf

/-- `LaunchArgs` for persistent producer SM `(r, sm)` (`threadCount = 1`). -/
def persistLaunchArgs (r : Fin 2) (sm : Fin 2) : LaunchArgs where
  agent := persistProd r sm
  numRanks := 2
  symmetric := RepairedSourceConsumer.isSymm
  signalRegion := fun p =>
    if p.region == "gemm_counter" || p.region == "gemm_done_flag_ptr" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Program counter for each compiled persistent producer SM (`NUM_SMS = 2`).
When `twoChunks = false`, each SM runs 1 tile (`ch = 0`); when `twoChunks = true`, each SM runs
2 tiles sequentially across `ch = 0` (`pid = sm`) and `ch = 1` (`pid = 2 + sm`). -/
inductive PersistProdPC where
  | start
  | iter0AfterFirst
  | iter0AfterLast
  | iter0Reset
  | iter1AfterFirst
  | iter1AfterLast
  | iter1Reset
  deriving DecidableEq

/-- Counter site group for release-only persistent producer negative control. -/
def gPersistCounterRelOnly (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .atomic (cntCell r.val ch) (.atomic .gpu .release) (.add .nat 1)
    readLane := some { dest := { name := "__triton_dist_site0_result", dtype := .int, shape := [] }
                       lane := 0, last := Bool.true, counting := some .int32 } }

/-! #### Exact AST sub-lists of `d5PersistBody cfg` -/

/-- Top-level prefix statements before `for pid in range(sm_id, total_blocks, 2):`. -/
def persistTopStmts (cfg : PersistConfig) : List Stmt :=
  match ((d5PersistBody cfg).nodes[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Nodes inside the persistent `for pid in range(sm_id, total_blocks, 2):` loop. -/
def persistLoopNodes (cfg : PersistConfig) : List Node :=
  match ((d5PersistBody cfg).nodes[1]? : Option Node) with
  | some (.loop _ _ body) => body
  | _ => []

private def persistInnerBranchNodes (cfg : PersistConfig) : List Node :=
  match ((persistLoopNodes cfg)[3]? : Option Node) with
  | some (.branch _ yes []) => yes
  | _ => []

/-- Main per-tile GEMM + tile-store + `site0` operand statements inside the persistent loop. -/
def persistMainStmts (cfg : PersistConfig) : List Stmt :=
  match ((persistLoopNodes cfg)[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Statements between `site0` (counter RMW) and `if count == num_block_m * tiles_n_this_group - 1:`. -/
def persistAfterCounterStmts (cfg : PersistConfig) : List Stmt :=
  match ((persistLoopNodes cfg)[2]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Operand prep statements before `site1` (barrier RMW) inside the last-arriver branch. -/
def persistBeforeBarrierStmts (cfg : PersistConfig) : List Stmt :=
  match ((persistInnerBranchNodes cfg)[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Plain `tl.store(gemm_counter + group_id, 0)` reset statement after `site1`. -/
def persistResetStmts (cfg : PersistConfig) : List Stmt :=
  match ((persistInnerBranchNodes cfg)[2]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Remaining `pid` binding list after iteration 0 of SM `sm`: empty for 1 chunk,
`[pid := 2 + sm]` for 2 chunks. -/
def persistIter0Rem (twoChunks : Bool) (sm : Fin 2) : List Stmt :=
  if twoChunks then [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] else []

/-- Continuation cursor immediately after `site0` of iteration 0 (`ch = 0`). -/
def persistAfterCounter0Cursor (cfg : PersistConfig) (sm : Fin 2) : Cursor :=
  { work := [
      .code ((persistLoopNodes cfg).drop 2),
      .iterations (persistIter0Rem cfg.twoChunks sm) (persistLoopNodes cfg),
      .code []] }

/-- Continuation cursor immediately after `site1` of iteration 0 (`ch = 0`). -/
def persistAfterBarrier0Cursor (cfg : PersistConfig) (sm : Fin 2) : Cursor :=
  { work := [
      .code ((persistInnerBranchNodes cfg).drop 2),
      .code [],
      .iterations (persistIter0Rem cfg.twoChunks sm) (persistLoopNodes cfg),
      .code []] }

/-- Continuation cursor immediately after `site0` of iteration 1 (`ch = 1`, `twoChunks = true`). -/
def persistAfterCounter1Cursor (cfg : PersistConfig) : Cursor :=
  { work := [
      .code ((persistLoopNodes cfg).drop 2),
      .iterations [] (persistLoopNodes cfg),
      .code []] }

/-- Continuation cursor immediately after `site1` of iteration 1 (`ch = 1`, `twoChunks = true`). -/
def persistAfterBarrier1Cursor (cfg : PersistConfig) : Cursor :=
  { work := [
      .code ((persistInnerBranchNodes cfg).drop 2),
      .code [],
      .iterations [] (persistLoopNodes cfg),
      .code []] }

/-- Compiled `d5PersistBody cfg` cursor corresponding to each `PersistProdPC`. -/
def persistCursorOf (cfg : PersistConfig) (r : Fin 2) (sm : Fin 2) :
    PersistProdPC → Cursor
  | .start => (d5PersistBody cfg).start
  | .iter0AfterFirst =>
    (persistAfterCounter0Cursor cfg sm).resume (gProdCounter r 0) [some (.of .nat 0)]
  | .iter0AfterLast =>
    (persistAfterCounter0Cursor cfg sm).resume (gProdCounter r 0) [some (.of .nat 1)]
  | .iter0Reset =>
    (persistAfterBarrier0Cursor cfg sm).resume (gProdBarrier r 0) [some (.of .nat 0)]
  | .iter1AfterFirst =>
    (persistAfterCounter1Cursor cfg).resume (gProdCounter r 1) [some (.of .nat 0)]
  | .iter1AfterLast =>
    (persistAfterCounter1Cursor cfg).resume (gProdCounter r 1) [some (.of .nat 1)]
  | .iter1Reset =>
    (persistAfterBarrier1Cursor cfg).resume (gProdBarrier r 1) [some (.of .nat 0)]

private def persistRelOnlyLoopNodes (cfg : PersistConfig) : List Node :=
  match ((d5PersistRelOnlyBody cfg).nodes[1]? : Option Node) with
  | some (.loop _ _ body) => body
  | _ => []

private def persistRelOnlyInnerBranchNodes (cfg : PersistConfig) : List Node :=
  match ((persistRelOnlyLoopNodes cfg)[3]? : Option Node) with
  | some (.branch _ yes []) => yes
  | _ => []

/-- Continuation cursor after `site0` of iter 0 for the release-only persistent producer. -/
def persistRelOnlyAfterCounter0Cursor (cfg : PersistConfig) (sm : Fin 2) : Cursor :=
  { work := [
      .code ((persistRelOnlyLoopNodes cfg).drop 2),
      .iterations (persistIter0Rem cfg.twoChunks sm) (persistRelOnlyLoopNodes cfg),
      .code []] }

/-- Continuation cursor after `site1` of iter 0 for the release-only persistent producer. -/
def persistRelOnlyAfterBarrier0Cursor (cfg : PersistConfig) (sm : Fin 2) : Cursor :=
  { work := [
      .code ((persistRelOnlyInnerBranchNodes cfg).drop 2),
      .code [],
      .iterations (persistIter0Rem cfg.twoChunks sm) (persistRelOnlyLoopNodes cfg),
      .code []] }

/-- Continuation cursor after `site0` of iter 1 for the release-only persistent producer. -/
def persistRelOnlyAfterCounter1Cursor (cfg : PersistConfig) : Cursor :=
  { work := [
      .code ((persistRelOnlyLoopNodes cfg).drop 2),
      .iterations [] (persistRelOnlyLoopNodes cfg),
      .code []] }

/-- Continuation cursor after `site1` of iter 1 for the release-only persistent producer. -/
def persistRelOnlyAfterBarrier1Cursor (cfg : PersistConfig) : Cursor :=
  { work := [
      .code ((persistRelOnlyInnerBranchNodes cfg).drop 2),
      .code [],
      .iterations [] (persistRelOnlyLoopNodes cfg),
      .code []] }

/-- Compiled `d5PersistRelOnlyBody cfg` cursor corresponding to each `PersistProdPC`. -/
def persistRelOnlyCursorOf (cfg : PersistConfig) (r : Fin 2) (sm : Fin 2) :
    PersistProdPC → Cursor
  | .start => (d5PersistRelOnlyBody cfg).start
  | .iter0AfterFirst =>
    (persistRelOnlyAfterCounter0Cursor cfg sm).resume (gPersistCounterRelOnly r 0) [some (.of .nat 0)]
  | .iter0AfterLast =>
    (persistRelOnlyAfterCounter0Cursor cfg sm).resume (gPersistCounterRelOnly r 0) [some (.of .nat 1)]
  | .iter0Reset =>
    (persistRelOnlyAfterBarrier0Cursor cfg sm).resume (gProdBarrier r 0) [some (.of .nat 0)]
  | .iter1AfterFirst =>
    (persistRelOnlyAfterCounter1Cursor cfg).resume (gPersistCounterRelOnly r 1) [some (.of .nat 0)]
  | .iter1AfterLast =>
    (persistRelOnlyAfterCounter1Cursor cfg).resume (gPersistCounterRelOnly r 1) [some (.of .nat 1)]
  | .iter1Reset =>
    (persistRelOnlyAfterBarrier1Cursor cfg).resume (gProdBarrier r 1) [some (.of .nat 0)]

/-! ### Section 3: Mathematical Grouped-GEMM Specification (`other=0.0`, Arbitrary `K`) -/

/-- Read a BF16 memory cell as a real number (matching `Op.load .bf16`). -/
def pBf16MemVal (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  FloatDType.bf16.storeValue (s.readMemValue .bf16 reg off)

/-- Read an FP32 memory cell as a real number (matching `Op.load .real`). -/
def pFp32MemVal (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  FloatDType.real.storeValue (s.readMemValue .real reg off)

/-- Read an int32 table entry from memory. -/
def pI32MemVal (s : BlockState) (reg : RegionName) (off : Nat) : Int :=
  s.readMemValue .int reg off

theorem pReadMemValue_bf16 (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .bf16 reg off = some (pBf16MemVal s reg off) := by
  unfold pBf16MemVal
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

theorem pReadMemValue_real (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .real reg off = some (pFp32MemVal s reg off) := by
  unfold pFp32MemVal
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

theorem pBf16MemVal_congr {s t : BlockState} (h : s.mem = t.mem) :
    ∀ reg off, pBf16MemVal s reg off = pBf16MemVal t reg off := by
  intro reg off
  simp [pBf16MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, h]

theorem pFp32MemVal_congr {s t : BlockState} (h : s.mem = t.mem) :
    ∀ reg off, pFp32MemVal s reg off = pFp32MemVal t reg off := by
  intro reg off
  simp [pFp32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, h]

/-- Effective `A_ptr` lane value at contraction index `t` with `other=0.0` (`D5:463`):
returns `0` whenever `t ≥ cfg.K`. -/
def pLaneA (s : BlockState) (cfg : PersistConfig) (row t : Nat) : ℝ :=
  if t < cfg.K then pBf16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak) else 0

/-- Effective `B_ptr` lane value at contraction index `t` with `other=0.0` (`D5:464`):
returns `0` whenever `t ≥ cfg.K`. -/
def pLaneB (s : BlockState) (cfg : PersistConfig) (e col t : Nat) : ℝ :=
  if t < cfg.K then pBf16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk + col * cfg.sbn) else 0

/-- K-tiled lane sum computed by the compiled persistent K-loop (`cdiv K BK * BK` terms). -/
def pLaneGemmSum (s : BlockState) (cfg : PersistConfig) (row e col : Nat) : ℝ :=
  ∑ t ∈ Finset.range (cdiv cfg.K cfg.BK * cfg.BK), pLaneA s cfg row t * pLaneB s cfg e col t

/-- Exact mathematical grouped-GEMM dot product over `t ∈ [0, cfg.K)`. -/
def exactPersistGemmSum (s : BlockState) (cfg : PersistConfig) (row e col : Nat) : ℝ :=
  ∑ t ∈ Finset.range cfg.K,
    pBf16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak) *
    pBf16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk + col * cfg.sbn)

/-- Exact post-scale grouped-GEMM cell value (multiplied by `A_scale_ptr[row]` when `cfg.hasScale`). -/
def scaledExactPersistGemmVal (s : BlockState) (cfg : PersistConfig) (row e col : Nat) : ℝ :=
  if cfg.hasScale then exactPersistGemmSum s cfg row e col * pFp32MemVal s "A_scale_ptr" row
  else exactPersistGemmSum s cfg row e col

/-- For ANY `K` and `0 < BK`, `K ≤ cdiv K BK * BK`. -/
theorem le_cdiv_mul {K BK : Nat} (hBK : 0 < BK) : K ≤ cdiv K BK * BK := by
  unfold cdiv
  have h1 := Nat.div_add_mod (K + BK - 1) BK
  have h2 := Nat.mod_lt (K + BK - 1) hBK
  have h3 : (K + BK - 1) / BK * BK = BK * ((K + BK - 1) / BK) := Nat.mul_comm _ _
  omega

/-- **Arbitrary-`K` exactness (`other=0.0`, `D5:463-464`)**: because the persistent producer's
masked loads pass `other=0.0`, all masked-off K-tail lanes (`cfg.K ≤ t < cdiv cfg.K cfg.BK * cfg.BK`)
contribute `0 * 0 = 0`, so `pLaneGemmSum` equals `exactPersistGemmSum` for **EVERY `cfg.K`**
(including non-divisible `¬ (cfg.BK ∣ cfg.K)`, e.g. `K = 3, BK = 2`) with NO divisibility hypothesis! -/
theorem pLaneGemmSum_eq_exact (s : BlockState) (cfg : PersistConfig) (row e col : Nat) :
    pLaneGemmSum s cfg row e col = exactPersistGemmSum s cfg row e col := by
  unfold pLaneGemmSum exactPersistGemmSum
  have hle : cfg.K ≤ cdiv cfg.K cfg.BK * cfg.BK := le_cdiv_mul cfg.hBK
  rw [← Finset.sum_subset (Finset.range_mono hle)]
  · apply Finset.sum_congr rfl
    intro t ht
    have hlt : t < cfg.K := Finset.mem_range.mp ht
    simp [pLaneA, pLaneB, hlt]
  · intro t _ ht
    have hge : ¬ (t < cfg.K) := fun h => ht (Finset.mem_range.mpr h)
    simp [pLaneA, pLaneB, hge]

/-- Scaled arbitrary-`K` exactness: `if cfg.hasScale then pLaneGemmSum * scale else pLaneGemmSum`
equals `scaledExactPersistGemmVal` for **EVERY `cfg.K`**. -/
theorem scaledPersistGemmVal_eq_exact (s : BlockState) (cfg : PersistConfig) (row e col : Nat) :
    (if cfg.hasScale then pLaneGemmSum s cfg row e col * pFp32MemVal s "A_scale_ptr" row
     else pLaneGemmSum s cfg row e col) =
    scaledExactPersistGemmVal s cfg row e col := by
  simp only [scaledExactPersistGemmVal, pLaneGemmSum_eq_exact]

/-! ### Section 4: Low-Level Evaluator & Footprint Helpers -/

private theorem int32_id {x : Int} (h0 : -2147483648 ≤ x) (h1 : x < 2147483648) :
    (BitVec.ofInt 32 x).toInt = x := by
  rw [BitVec.toInt_ofInt]
  exact Int.bmod_eq_of_le (by norm_num; omega) (by norm_num; omega)

private theorem toNat_eq {x : Int} {y : Nat} (h : x = y) : x.toNat = y := by
  rw [h, Int.toNat_natCast]

private theorem ev_castNatToInt {sh : TileShape} (x : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt x) s = (evalOp x s).bind fun v => some ⟨fun i => Int.ofNat (v.data i)⟩ := by
  rw [evalOp] <;> rfl

private theorem ev_castIntToNat {sh : TileShape} (x : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat x) s = (evalOp x s).bind fun v => some ⟨fun i => (v.data i).toNat⟩ := by
  rw [evalOp] <;> rfl

private theorem ev_constInt (v : Int) (s : BlockState) :
    evalOp (.constInt v) s = some (Tile.scalar v) := by
  rw [evalOp]

private theorem ev_constBool (v : Bool) (s : BlockState) :
    evalOp (.constBool v) s = some (Tile.scalar v) := by
  rw [evalOp]

private theorem ev_programId (ax : Nat) (s : BlockState) :
    evalOp (.programId ax) s = some (Tile.scalar (s.pids ax)) := by
  rw [evalOp]

private theorem ev_lt {d : TileDType} {a b sh : TileShape} (h : ComparableDType d)
    (bc : Broadcast a b sh) (x : Op d a) (y : Op d b) (s : BlockState) :
    evalOp (.lt h bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some (Tile.cop h.lt bc vx vy) := by
  rw [evalOp] <;> rfl

private theorem ev_eq {d : TileDType} {a b sh : TileShape} (h : ComparableDType d)
    (bc : Broadcast a b sh) (x : Op d a) (y : Op d b) (s : BlockState) :
    evalOp (.eq h bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some (Tile.cop h.eq bc vx vy) := by
  rw [evalOp] <;> rfl

private theorem ev_boolAnd {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .bool a) (y : Op .bool b) (s : BlockState) :
    evalOp (.boolAnd bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop (fun p q : Bool => p && q) bc vx vy) := by
  rw [evalOp] <;> rfl

private theorem ev_where {d : TileDType} {sh : TileShape}
    (c : Op .bool sh) (a b : Op d sh) (s : BlockState) :
    evalOp (.where c a b) s =
      (evalOp c s).bind fun vc => (evalOp a s).bind fun va => (evalOp b s).bind fun vb =>
        some (Tile.select vc va vb) := by
  rw [evalOp] <;> rfl

private theorem ev_tritonDiv_int {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.tritonDiv .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop Int.tdiv bc vx vy) :=
  eval_truncDiv bc x y s

private theorem ev_tritonMod_int {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.tritonMod .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop Int.tmod bc vx vy) :=
  eval_truncMod bc x y s

private theorem ev_remap {d : TileDType} {sh out : TileShape}
    (map : TileIndex out → TileIndex sh) (x : Op d sh) (s : BlockState) :
    evalOp (.remap out map x) s = (evalOp x s).bind fun v => some (Tile.remap map v) := by
  rw [evalOp] <;> rfl

private theorem ev_withPrecision {sh : TileShape} (p : IndexComputePrecision) (x : Op .real sh)
    (s : BlockState) : evalOp (.withPrecision .real p x) s = evalOp x s := by
  rw [evalOp] <;> rfl

private theorem ev_castFloat {src dst : FloatDType} {sh : TileShape}
    (x : Op src.toTileDType sh) (s : BlockState) :
    evalOp (.castFloat src dst x) s = (evalOp x s).bind fun v =>
      some ⟨fun i => FloatDType.cast src dst (v.data i)⟩ :=
  evalOp_castFloat src dst x s

private theorem ev_castFloat_real {sh : TileShape}
    (x : Op FloatDType.fp32.toTileDType sh) (s : BlockState) :
    @evalOp .real sh (Op.castFloat .fp32 .real x) s =
      (evalOp x s).bind fun v => some ⟨fun i => FloatDType.cast .fp32 .real (v.data i)⟩ :=
  evalOp_castFloat .fp32 .real x s

private theorem ev_dot_bf16 {M K N : Nat} (a : Op .bf16 [M, K]) (b : Op .bf16 [K, N])
    (o : DotOptions) (s : BlockState) :
    @evalOp FloatDType.fp32.toTileDType [M, N]
      (.dotTyped .bf16 .bf16 .fp32 (batch := []) a b o) s =
      (evalOp a s).bind fun va => (evalOp b s).bind fun vb => some ⟨fun i =>
        FloatDType.cast .real .fp32 ((Tile.dot [] (M := M) (K := K) (N := N)
          ⟨fun j => FloatDType.cast .bf16 .real (va.data j)⟩
          ⟨fun j => FloatDType.cast .bf16 .real (vb.data j)⟩).data i)⟩ :=
  evalOp_dotTyped .bf16 .bf16 .fp32 [] a b s o

private theorem ev_load_bf16_ptr_other {sh : TileShape} (p : Op .ptr sh)
    (m : Op .bool sh) (other : Op .bf16 sh) (s : BlockState) :
    evalOp (.load .bf16 (.ptr p) (.maskOther m other)) s =
      (evalOp p s).bind fun ps => (evalOp m s).bind fun ms => (evalOp other s).bind fun os =>
        some ⟨fun i => if ms.data i then s.readMemValue .bf16 (ps.data i).1 (ps.data i).2
                       else os.data i⟩ := by
  rw [evalOp]
  cases hp : evalOp p s <;> cases hm : evalOp m s <;> cases ho : evalOp other s <;> simp [hm, ho]

private theorem ev_load_real_region_other {sh : TileShape} (reg : Region .real) (off : Op .nat sh)
    (m : Op .bool sh) (other : Op .real sh) (s : BlockState) :
    evalOp (.load .real (.region reg off) (.maskOther m other)) s =
      (evalOp off s).bind fun os => (evalOp m s).bind fun ms => (evalOp other s).bind fun vs =>
        some ⟨fun i => if ms.data i then s.readMemValue .real reg (os.data i)
                       else vs.data i⟩ := by
  rw [evalOp]
  cases ho : evalOp off s <;> cases hm : evalOp m s <;> cases hv : evalOp other s <;> simp [hm, hv]

private theorem ev_load_int_region_other {sh : TileShape} (reg : Region .int) (off : Op .nat sh)
    (m : Op .bool sh) (other : Op .int sh) (s : BlockState) :
    evalOp (.load .int (.region reg off) (.maskOther m other)) s =
      (evalOp off s).bind fun os => (evalOp m s).bind fun ms => (evalOp other s).bind fun vs =>
        some ⟨fun i => if ms.data i then s.readMemValue .int reg (os.data i)
                       else vs.data i⟩ := by
  rw [evalOp]
  cases ho : evalOp off s <;> cases hm : evalOp m s <;> cases hv : evalOp other s <;> simp [hm, hv]

private theorem ev_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨1, by simp⟩ v) :=
  evalOp_expandDim _ _ _

private theorem ev_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨0, by simp⟩ v) :=
  evalOp_expandDim _ _ _

private theorem ev_const0 (s : BlockState) :
    @evalOp FloatDType.real.toTileDType [] (.const 0.0) s = some (Tile.scalar (some (0.0 : ℝ))) := by
  rw [evalOp.eq_def]; rfl

private theorem opReads_const0 (s : BlockState) :
    @opReads FloatDType.real.toTileDType [] (.const 0.0) s = ∅ := by
  rw [opReads.eq_def]

private theorem ev_broadcast_bf16 {sh : TileShape} (x : Op FloatDType.bf16.toTileDType []) (s : BlockState) :
    @evalOp .bf16 sh (Op.broadcast x sh) s = (evalOp x s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp.eq_def]; rfl

private theorem opReads_broadcast_bf16 {sh : TileShape} (x : Op FloatDType.bf16.toTileDType []) (s : BlockState) :
    @opReads .bf16 sh (Op.broadcast x sh) s = opReads x s := by rw [opReads.eq_def]; rfl

private theorem opReads_castFloat_bf16 {sh : TileShape} (x : Op FloatDType.real.toTileDType sh) (s : BlockState) :
    @opReads .bf16 sh (Op.castFloat .real .bf16 x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_castFloat_fp32 {sh : TileShape} (x : Op FloatDType.fp32.toTileDType sh) (s : BlockState) :
    @opReads .real sh (Op.castFloat .fp32 .real x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_dotTyped_bf16 {M K N : Nat}
    (a : Op .bf16 [M, K]) (b : Op .bf16 [K, N]) (s : BlockState) :
    @opReads .fp32 [M, N] (Op.dotTyped .bf16 .bf16 .fp32 (batch := []) a b) s =
      opReads a s ∪ opReads b s := by rw [opReads.eq_def]; rfl

private theorem opReads_withPrecision {sh : TileShape} (p : IndexComputePrecision) (x : Op .real sh) (s : BlockState) :
    opReads (.withPrecision .real p x) s = opReads x s := by rw [opReads.eq_def]; rfl

private theorem opReads_expandDim {d : TileDType} {sh : TileShape} (ax : Fin (sh.length + 1))
    (x : Op d sh) (s : BlockState) :
    opReads (Op.expandDim ax x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_expand_col1 {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [n, 1] (Op.expandDim (1 : Fin ([n].length + 1)) x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_expand_row0 {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [1, n] (Op.expandDim (0 : Fin ([n].length + 1)) x) s = opReads x s := by rw [opReads.eq_def]

private theorem ev_broadcast_int {sh : TileShape} (x : Op .int []) (s : BlockState) :
    @evalOp .int sh (Op.broadcast x sh) s = (evalOp x s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp.eq_def]; rfl

private theorem ev_broadcast_real {sh : TileShape} (x : Op FloatDType.real.toTileDType []) (s : BlockState) :
    @evalOp .real sh (Op.broadcast x sh) s = (evalOp x s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp.eq_def]; rfl

private theorem opReads_broadcast_int {sh : TileShape} (x : Op .int []) (s : BlockState) :
    @opReads .int sh (Op.broadcast x sh) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_broadcast_real {sh : TileShape} (x : Op FloatDType.real.toTileDType []) (s : BlockState) :
    @opReads .real sh (Op.broadcast x sh) s = opReads x s := by rw [opReads.eq_def]; rfl

private theorem ev_where_int {sh : TileShape} (c : Op .bool sh) (a b : Op .int sh) (s : BlockState) :
    evalOp (.where c a b) s =
      (evalOp c s).bind fun vc =>
        (evalOp a s).bind fun va =>
          (evalOp b s).bind fun vb =>
            some ⟨fun i => if vc.data i then va.data i else vb.data i⟩ := by
  rw [evalOp.eq_def]; rfl

private theorem ev_eq_int {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.eq .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some ⟨fun i => decide (vx.data (bc.leftIndex i) = vy.data (bc.rightIndex i))⟩ := by
  rw [evalOp.eq_def]; rfl

private theorem ev_tritonMod_int' {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.tritonMod .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop Int.tmod bc vx vy) := by
  rw [Op.tritonMod, eval_truncMod]; rfl

private theorem opReads_remap {d : TileDType} {sh out : TileShape}
    (map : TileIndex out → TileIndex sh) (x : Op d sh) (s : BlockState) :
    opReads (.remap out map x) s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_castNatToInt {sh : TileShape} (x : Op .nat sh) (s : BlockState) :
    opReads x.castNatToInt s = opReads x s := by rw [opReads.eq_def]

private theorem opReads_castIntToNat {sh : TileShape} (x : Op .int sh) (s : BlockState) :
    opReads x.castIntToNat s = opReads x s := by rw [opReads.eq_def]

private theorem setReg_mem (s : BlockState) (nm : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg nm d sh v).mem = s.mem := rfl

private theorem setReg_pids (s : BlockState) (nm : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg nm d sh v).pids = s.pids := rfl

private theorem setReg_undef (s : BlockState) (nm : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg nm d sh v).undef = s.undef := rfl

private theorem setReg_numPids (s : BlockState) (nm : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg nm d sh v).numPids = s.numPids := rfl

private theorem step_assign_inv {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh}
    {s s' : BlockState} (h : stepStmt (.assign d sh nm e) s = some s') :
    ∃ v, evalOp e s = some v ∧ s' = s.setReg nm d sh v := by
  cases hv : evalOp e s with
  | none => simp [stepStmt, hv] at h
  | some v =>
    rw [stepStmt_assign_eq_some hv] at h
    exact ⟨v, rfl, (Option.some.inj h).symm⟩

private theorem stepStmts_cons_some {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stepStmts (st :: rest) s = stepStmts rest s' := by
  simp [stepStmts, h]

private theorem stmtsFoot_cons_some {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stmtsFoot (st :: rest) s = Foot.seq (stmtFoot st s) (stmtsFoot rest s') := by
  rw [stmtsFoot, h]

private theorem stepStmts_append_some {xs ys : List Stmt} {s s1 : BlockState}
    (h : stepStmts xs s = some s1) :
    stepStmts (xs ++ ys) s = stepStmts ys s1 := by
  induction xs generalizing s with
  | nil => simp [stepStmts] at h; subst h; rfl
  | cons st rest ih =>
    unfold stepStmts at h
    cases hs : stepStmt st s with
    | none => simp [hs] at h
    | some s0 =>
      simp only [hs, Option.bind_some] at h
      simp only [List.cons_append, stepStmts, hs, Option.bind_some]
      exact ih h

private theorem stmtsFoot_append_some {xs ys : List Stmt} {s s1 : BlockState}
    (h : stepStmts xs s = some s1) :
    stmtsFoot (xs ++ ys) s = Foot.seq (stmtsFoot xs s) (stmtsFoot ys s1) := by
  induction xs generalizing s with
  | nil => simp [stepStmts] at h; subst h; simp [stmtsFoot, Foot.seq]
  | cons st rest ih =>
    unfold stepStmts at h
    cases hs : stepStmt st s with
    | none => simp [hs] at h
    | some s0 =>
      simp only [hs, Option.bind_some] at h
      simp only [List.cons_append, stmtsFoot, hs]
      rw [ih h]
      ext x <;> simp [Foot.seq, Set.union_assoc]

private theorem forRangeInt_run (idx : RegName) (body : List Stmt) (stop : Nat)
    (Inv : Nat → BlockState → Prop)
    (hstep : ∀ n s, n < stop → Inv n s → ∃ s',
      stepStmts body (s.setReg idx .int [] (Tile.scalar (n : Int))) = some s' ∧
        Inv (n + 1) s') :
    ∀ m n s, n + m = stop → Inv n s → ∃ s',
      stepForRangeIntAux idx (n : Int) (stop : Int) 1 body s = some s' ∧ Inv stop s' := by
  intro m
  induction m with
  | zero =>
    intro n s h hI
    refine ⟨s, stepForRangeIntAux.step_ge (by decide) (by omega), ?_⟩
    rwa [← show n = stop by omega]
  | succ m ih =>
    intro n s h hI
    obtain ⟨s', hs', hI'⟩ := hstep n s (by omega) hI
    rw [stepForRangeIntAux.step_lt (by decide) (by omega), hs', Option.bind_some]
    have := ih (n + 1) s' (by omega) hI'
    simpa using this

private theorem stmtsFoot_inv {Q : Set BlockCell} {I : BlockState → Prop} :
    ∀ (code : List Stmt), (∀ st ∈ code, ∀ s, I s → (stmtFoot st s).1 ⊆ Q ∧
      (stmtFoot st s).2 = ∅ ∧ ∀ s', stepStmt st s = some s' → I s') →
    ∀ s, I s → (stmtsFoot code s).1 ⊆ Q ∧ (stmtsFoot code s).2 = ∅ ∧
      ∀ s', stepStmts code s = some s' → I s'
  | [], _, s, hs => ⟨by simp [stmtsFoot], by simp [stmtsFoot], fun s' h => by
      rw [stepStmts.nil] at h; cases h; exact hs⟩
  | st :: rest, h, s, hs => by
    obtain ⟨hr, hw, hI⟩ := h st List.mem_cons_self s hs
    have ih := stmtsFoot_inv rest (fun x hx => h x (List.mem_cons_of_mem _ hx))
    cases hst : stepStmt st s with
    | none =>
      refine ⟨?_, ?_, ?_⟩
      · rw [stmtsFoot, hst]; simpa [Foot.seq] using hr
      · rw [stmtsFoot, hst]; simp [Foot.seq, hw]
      · intro s' h'; unfold stepStmts at h'; rw [hst] at h'; cases h'
    | some s1 =>
      obtain ⟨hr', hw', hI'⟩ := ih s1 (hI s1 hst)
      refine ⟨?_, ?_, ?_⟩
      · rw [stmtsFoot_cons_some hst]; exact Set.union_subset hr hr'
      · rw [stmtsFoot_cons_some hst]; simp [Foot.seq, hw, hw']
      · intro s' h'; rw [stepStmts.cons_some hst] at h'; exact hI' s' h'

private theorem rangeIntFoot_inv {Q : Set BlockCell} {I : BlockState → Prop} (idx : RegName)
    (body : List Stmt)
    (hidx : ∀ t (n : Int), I t → I (t.setReg idx .int [] (Tile.scalar n)))
    (hbody : ∀ t, I t → (stmtsFoot body t).1 ⊆ Q ∧ (stmtsFoot body t).2 = ∅ ∧
      ∀ t', stepStmts body t = some t' → I t')
    (stop : Int) (step : Nat) :
    ∀ k (cur : Int) t, (stop - cur).toNat ≤ k → I t →
      (rangeIntFoot idx cur stop step body t).1 ⊆ Q ∧ (rangeIntFoot idx cur stop step body t).2 = ∅ := by
  intro k
  induction k with
  | zero =>
    intro cur t hk _
    by_cases h0 : step = 0
    · subst h0; rw [rangeIntFoot_zero]; simp
    · rw [rangeIntFoot_ge h0 (by omega)]; simp
  | succ k ih =>
    intro cur t hk hI
    by_cases h0 : step = 0
    · subst h0; rw [rangeIntFoot_zero]; simp
    by_cases hlt : cur < stop
    · rw [rangeIntFoot_lt h0 hlt]
      obtain ⟨hr, hw, hI'⟩ := hbody _ (hidx t cur hI)
      cases hs : stepStmts body (t.setReg idx .int [] (Tile.scalar cur)) with
      | none => exact ⟨by simpa [Foot.seq] using hr, by simp [Foot.seq, hw]⟩
      | some t' =>
        obtain ⟨hr', hw'⟩ := ih (cur + step) t' (by omega) (hI' t' hs)
        exact ⟨by simpa [Foot.seq] using Set.union_subset hr hr', by simp [Foot.seq, hw, hw']⟩
    · rw [rangeIntFoot_ge h0 hlt]; simp

private theorem foldl_bf16_frame {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → TileCarrier .bf16) (mask : α → Bool)
    (hf : ∀ acc x, f acc x = if mask x then acc.writeMemTyped .bf16 region (ofn x) (vfn x) else acc)
    (r : RegionName) (o : Nat) :
    ∀ (l : List α) (s : BlockState), (∀ x ∈ l, mask x = Bool.true → ¬ (r = region ∧ o = ofn x)) →
      (l.foldl f s).mem r o = s.mem r o := by
  intro l
  induction l with
  | nil => intro s _; rfl
  | cons x rest ih =>
    intro s hall
    simp only [List.foldl_cons]
    rw [ih _ (fun y hy => hall y (List.mem_cons_of_mem _ hy))]
    rw [hf]
    split
    · rename_i hm
      have hne := hall x List.mem_cons_self hm
      unfold BlockState.writeMemTyped BlockState.writeMemAs
      simp only [beq_iff_eq]
      by_cases hr : r = region
      · subst hr
        have ho : o ≠ ofn x := fun h => hne ⟨rfl, h⟩
        simp [ho]
      · simp [hr]
    · rfl

private theorem foldl_bf16_meta {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → TileCarrier .bf16) (mask : α → Bool)
    (hf : ∀ acc x, f acc x = if mask x then acc.writeMemTyped .bf16 region (ofn x) (vfn x) else acc) :
    ∀ (l : List α) (s : BlockState),
      (l.foldl f s).regs = s.regs ∧ (l.foldl f s).pids = s.pids ∧
      (l.foldl f s).undef = s.undef ∧ (l.foldl f s).numPids = s.numPids := by
  intro l
  induction l with
  | nil => intro s; exact ⟨rfl, rfl, rfl, rfl⟩
  | cons x rest ih =>
    intro s
    simp only [List.foldl_cons]
    obtain ⟨h1, h2, h3, h4⟩ := ih (f s x)
    have hstep : (f s x).regs = s.regs ∧ (f s x).pids = s.pids ∧
        (f s x).undef = s.undef ∧ (f s x).numPids = s.numPids := by
      rw [hf]; split <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]
    exact ⟨h1.trans hstep.1, h2.trans hstep.2.1, h3.trans hstep.2.2.1, h4.trans hstep.2.2.2⟩

private theorem foldl_bf16_at {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → ℝ) (mask : α → Bool)
    (hf : ∀ acc x, f acc x = if mask x then acc.writeMemTyped .bf16 region (ofn x) (some (vfn x)) else acc)
    (hinj : ∀ x y, ofn x = ofn y → x = y) :
    ∀ (l : List α) (s : BlockState) (x : α), l.Nodup → x ∈ l → mask x = Bool.true →
      (l.foldl f s).mem region (ofn x) = MemCell.of .bf16 (some (vfn x)) := by
  intro l
  induction l with
  | nil => intro _ _ _ hx; cases hx
  | cons a rest ih =>
    intro s x hnd hx hm
    simp only [List.foldl_cons]
    rw [List.nodup_cons] at hnd
    rcases List.mem_cons.mp hx with rfl | hmem
    · rw [foldl_bf16_frame f region ofn (fun z => some (vfn z)) mask hf region (ofn x) rest (f s x)
        (fun y hy _ hpair => hnd.1 (hinj x y hpair.2 ▸ hy))]
      rw [hf, hm]; simp [BlockState.writeMemTyped, BlockState.writeMemAs, FloatDType.ofReal, FloatDType.storeValue]
    · exact ih (f s a) x hnd.2 hmem hm

private theorem setReg_idempotent {s : BlockState} {nm : RegName} {dt : TileDType} {sh : TileShape}
    {v : Tile dt sh} (h : HasReg s nm dt sh v) :
    s.setReg nm dt sh v = s := by
  cases s with
  | mk mem regs pids undef numPids =>
    simp only [BlockState.setReg]
    congr 1; funext dt' sh' nm'
    by_cases he : nm' = nm
    · subst he
      by_cases hd : dt' = dt
      · subst hd
        by_cases hs : sh' = sh
        · subst hs; simpa using h.1.symm
        · simp [hs]; exact (h.2 dt' sh' (by simp [hs])).symm
      · simp [hd]; exact (h.2 dt' sh' (by simp [hd])).symm
    · simp [he]

private theorem hasReg_setReg_same (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape)
    (v : Tile dt sh) : HasReg (s.setReg nm dt sh v) nm dt sh v := by
  refine ⟨BlockState.setReg_same .., fun dt' sh' hne => ?_⟩
  by_cases h1 : dt' = dt <;> by_cases h2 : sh' = sh <;> simp_all [BlockState.setReg]

private theorem hasReg_setReg_ne {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} {v' : Tile dt' sh'} (hne : nm ≠ nm')
    (h : HasReg s nm dt sh v) : HasReg (s.setReg nm' dt' sh' v') nm dt sh v := by
  refine ⟨?_, fun dt'' sh'' hne' => ?_⟩
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.1
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.2 dt'' sh'' hne'

/-- Loop-carried register invariant preserved across cuts of the persistent producer loop. -/
def PersistLoopGuard (cfg : PersistConfig) (ch : Nat) (b : BlockState) : Prop :=
  HasReg b "M" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int)) ∧
  HasReg b "tiles_n_this_group" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "group_id" .int [] (Tile.scalar (ch : Int))

theorem persistLoopGuard_of_sameLocal {a : Agent} {cfg : PersistConfig} {ch : Nat}
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂)
    (hg : PersistLoopGuard cfg ch (σ₁.view a)) :
    PersistLoopGuard cfg ch (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  simpa only [PersistLoopGuard, HasReg, ← hr] using hg

private def withPersistGuard (cfg : PersistConfig) (ch : Nat) (b : BlockState) : BlockState :=
  ((((b.setReg "M" .int [] (Tile.scalar (2 : Int))).setReg
      "num_block_m" .int [] (Tile.scalar (2 : Int))).setReg
      "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int))).setReg
      "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))).setReg
      "group_id" .int [] (Tile.scalar (ch : Int))

private theorem withPersistGuard_eq {cfg : PersistConfig} {ch : Nat} {b : BlockState}
    (hg : PersistLoopGuard cfg ch b) :
    withPersistGuard cfg ch b = b := by
  rcases hg with ⟨hM, hnbm, hnbn, ht, hgid⟩
  unfold withPersistGuard
  rw [setReg_idempotent hM, setReg_idempotent hnbm, setReg_idempotent hnbn,
      setReg_idempotent ht, setReg_idempotent hgid]

/-! ### Section 5: Symbolic Execution & Footprints of Persistent Prefix, K-Loop, and Tile Body -/

/-! #### Part 5A: Top Prefix (`persistTopStmts cfg`) -/

-- The quotation guards non-literal divisors, even when the specialization
-- makes their values constant. Keep both operands visible to opReads.
private def guardedInt (d : Op .int []) : Op .int [] :=
  .intRequire (.ne .int .nil d (.constInt 0)) d

private theorem ev_guardedInt {d : Op .int []} {s : BlockState} {x : Nat}
    (pos : 0 < x) (ev : evalOp d s = some (Tile.scalar (x : Int))) :
    evalOp (guardedInt d) s = some (Tile.scalar (x : Int)) := by
  simp [guardedInt, evalOp, ev, Tile.cop, Tile.scalar, ComparableDType.ne, TileShape.allIndices,
    Broadcast.leftIndex, Broadcast.rightIndex, pos.ne', -Tile.scalar_eta]

private theorem ev_guardedBM (s : BlockState) :
    evalOp (guardedInt (Op.intToSigned 32 (Op.constNat 1).castNatToInt)) s =
      some (Tile.scalar (1 : Int)) := by
  apply ev_guardedInt (x := 1) (by decide)
  rw [eval_intToSigned, ev_castNatToInt, evalOp_constNat]
  simp only [Option.bind_eq_bind, Option.bind_some]
  apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide

private theorem ev_guardedGroup (s : BlockState) :
    evalOp (guardedInt (Op.constNat 1).castNatToInt) s = some (Tile.scalar (1 : Int)) := by
  apply ev_guardedInt (x := 1) (by decide)
  rw [ev_castNatToInt, evalOp_constNat]; rfl

private theorem persistTopStmts_eq (cfg : PersistConfig) :
    persistTopStmts cfg = [
      Stmt.assign .nat [] "sm_id" (.programId 0),
      Stmt.assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none),
      Stmt.assign .int [] "num_block_m"
        (.intToSigned 32 (.tritonDiv .int .nil
          (.intToSigned 32 (.sub .int .nil (.add .int .nil (.ref .int [] "M") (Op.constNat 1).castNatToInt) (.constInt 1)))
          (guardedInt (.intToSigned 32 (Op.constNat 1).castNatToInt)))),
      Stmt.assign .int [] "num_block_n"
        (.tritonDiv .int .nil
          (.add .int .nil (.constInt (cfg.N : Int)) (.sub .int .nil (Op.constNat cfg.P).castNatToInt (.constInt 1)))
          (Op.constNat cfg.P).castNatToInt),
      Stmt.assign .int [] "total_blocks"
        (.mul .int .nil (.ref .int [] "num_block_m") (.ref .int [] "num_block_n")),
      Stmt.assign .int [] "__triton_dist_control_5_start" (Op.ref .nat [] "sm_id").castNatToInt,
      Stmt.assign .int [] "__triton_dist_control_5_stop" (.ref .int [] "total_blocks"),
      Stmt.assign .nat [] "__triton_dist_control_5_step" (.constNat 2)] := by
  rfl

private theorem persistTop_run (cfg : PersistConfig) (sm : Fin 2) (b : BlockState)
    (hpid : b.pids 0 = sm.val)
    (hM : pI32MemVal b "M_ptr" 0 = 2) :
    ∃ s1 : BlockState,
      stepStmts (persistTopStmts cfg) b = some s1 ∧
      s1.mem = b.mem ∧ s1.pids = b.pids ∧ s1.undef = b.undef ∧ s1.numPids = b.numPids ∧
      HasReg s1 "M" .int [] (Tile.scalar (2 : Int)) ∧
      HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      HasReg s1 "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int)) ∧
      HasReg s1 "total_blocks" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int)) ∧
      HasReg s1 "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int)) ∧
      HasReg s1 "__triton_dist_control_5_stop" .int []
        (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int)) ∧
      HasReg s1 "__triton_dist_control_5_step" .nat [] (Tile.scalar 2) ∧
      (stmtsFoot (persistTopStmts cfg) b).1 ⊆ {((("M_ptr" : RegionName), 0) : BlockCell)} ∧
      (stmtsFoot (persistTopStmts cfg) b).2 = ∅ := by
  rw [persistTopStmts_eq]
  have hP := cfg.hP
  let s0 := b.setReg "sm_id" .nat [] (Tile.scalar sm.val)
  have e0 : stepStmt (.assign .nat [] "sm_id" (.programId 0)) b = some s0 := by
    apply stepStmt_assign_eq_some; rw [ev_programId, hpid]
  let s1 := s0.setReg "M" .int [] (Tile.scalar (2 : Int))
  have e1 : stepStmt (.assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none)) s0 = some s1 := by
    apply stepStmt_assign_eq_some
    rw [evalOp]
    simp only [evalOp_constNat, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    exact hM
  let s2 := s1.setReg "num_block_m" .int [] (Tile.scalar (2 : Int))
  have hM1 : s1.regs .int [] "M" = some (Tile.scalar (2 : Int)) := BlockState.setReg_same ..
  have e2 : stepStmt (.assign .int [] "num_block_m"
      (.intToSigned 32 (.tritonDiv .int .nil
        (.intToSigned 32 (.sub .int .nil (.add .int .nil (.ref .int [] "M") (Op.constNat 1).castNatToInt) (.constInt 1)))
        (guardedInt (.intToSigned 32 (Op.constNat 1).castNatToInt))))) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [eval_intToSigned, ev_tritonDiv_int, eval_intToSigned, evalOp_sub, evalOp_add, evalOp_ref,
      hM1, ev_castNatToInt, evalOp_constNat, ev_constInt, ev_guardedBM]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    simp only [Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    decide
  let s3 := s2.setReg "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int))
  have e3 : stepStmt (.assign .int [] "num_block_n"
      (.tritonDiv .int .nil
        (.add .int .nil (.constInt (cfg.N : Int)) (.sub .int .nil (Op.constNat cfg.P).castNatToInt (.constInt 1)))
        (Op.constNat cfg.P).castNatToInt)) s2 = some s3 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, evalOp_add, evalOp_sub, ev_constInt, ev_constInt, ev_castNatToInt,
      evalOp_constNat]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change Int.tdiv ((cfg.N : Int) + ((cfg.P : Int) - 1)) (cfg.P : Int) = (chunkCount cfg.twoChunks : Int)
    have hdiv : ((cfg.N + cfg.P - 1 : Nat) / cfg.P : Nat) = chunkCount cfg.twoChunks := by
      cases htc : cfg.twoChunks <;> simp only [PersistConfig.N, totalCols, chunkCount, htc,
        Bool.false_eq_true, ↓reduceIte]
      · rw [Nat.one_mul, show cfg.P + cfg.P - 1 = cfg.P + (cfg.P - 1) by omega]
        rw [Nat.add_div_left _ hP, Nat.div_eq_of_lt (by omega)]
      · rw [show 2 * cfg.P + cfg.P - 1 = 2 * cfg.P + (cfg.P - 1) by omega,
            show 2 * cfg.P + (cfg.P - 1) = (cfg.P - 1) + cfg.P * 2 by omega]
        rw [Nat.add_mul_div_left _ _ hP, Nat.div_eq_of_lt (by omega)]
    have hnn : (cfg.N : Int) + ((cfg.P : Int) - 1) = ((cfg.N + cfg.P - 1 : Nat) : Int) := by omega
    rw [hnn, ← Int.ofNat_tdiv, hdiv]
  let s4 := s3.setReg "total_blocks" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))
  have hnbm3 : s3.regs .int [] "num_block_m" = some (Tile.scalar (2 : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have hnbn3 : s3.regs .int [] "num_block_n" = some (Tile.scalar (chunkCount cfg.twoChunks : Int)) :=
    BlockState.setReg_same ..
  have e4 : stepStmt (.assign .int [] "total_blocks"
      (.mul .int .nil (.ref .int [] "num_block_m") (.ref .int [] "num_block_n"))) s3 = some s4 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_mul, evalOp_ref, hnbm3, evalOp_ref, hnbn3]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change (2 : Int) * (chunkCount cfg.twoChunks : Int) = ((2 * chunkCount cfg.twoChunks : Nat) : Int)
    omega
  let s5 := s4.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))
  have hsm4 : s4.regs .nat [] "sm_id" = some (Tile.scalar sm.val) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e5 : stepStmt (.assign .int [] "__triton_dist_control_5_start"
      (Op.ref .nat [] "sm_id").castNatToInt) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    rw [ev_castNatToInt, evalOp_ref, hsm4]; rfl
  let s6 := s5.setReg "__triton_dist_control_5_stop" .int []
    (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))
  have htb5 : s5.regs .int [] "total_blocks" =
      some (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e6 : stepStmt (.assign .int [] "__triton_dist_control_5_stop"
      (.ref .int [] "total_blocks")) s5 = some s6 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, htb5]
  let s7 := s6.setReg "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)
  have e7 : stepStmt (.assign .nat [] "__triton_dist_control_5_step" (.constNat 2)) s6 = some s7 := by
    apply stepStmt_assign_eq_some; rw [evalOp_constNat]
  refine ⟨s7, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts_cons_some e2,
        stepStmts_cons_some e3, stepStmts_cons_some e4, stepStmts_cons_some e5,
        stepStmts_cons_some e6, stepStmts_cons_some e7, stepStmts.nil]
  · exact hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <|
      hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <|
      hasReg_setReg_same ..
  · exact hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <|
      hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_same ..
  · exact hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <|
      hasReg_setReg_ne (by decide) <| hasReg_setReg_same ..
  · exact hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <|
      hasReg_setReg_same ..
  · exact hasReg_setReg_ne (by decide) <| hasReg_setReg_ne (by decide) <| hasReg_setReg_same ..
  · exact hasReg_setReg_ne (by decide) <| hasReg_setReg_same ..
  · exact hasReg_setReg_same ..
  · rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1, stmtsFoot_cons_some e2,
        stmtsFoot_cons_some e3, stmtsFoot_cons_some e4, stmtsFoot_cons_some e5,
        stmtsFoot_cons_some e6, stmtsFoot_cons_some e7]
    intro x hx
    simp only [stmtsFoot, stmtFoot, Foot.seq, Set.mem_union, Set.mem_empty_iff_false,
      or_false, false_or, opReads, Op.intToSigned, Op.castNatToInt, Op.castIntToNat,
      guardedInt, Op.tritonDiv, Op.truncDiv, Op.full, evalOp_constNat, Set.mem_setOf_eq] at hx
    rcases hx with ⟨v, hv, i, _, rfl⟩
    rw [evalOp_constNat] at hv; cases hv
    show (Region.cast ("M_ptr" : RegionName), (Tile.scalar 0).data i) = (("M_ptr" : RegionName), 0)
    rfl
  · rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1, stmtsFoot_cons_some e2,
        stmtsFoot_cons_some e3, stmtsFoot_cons_some e4, stmtsFoot_cons_some e5,
        stmtsFoot_cons_some e6, stmtsFoot_cons_some e7]
    simp [stmtsFoot, stmtFoot, Foot.seq]

/-! #### Part 5B: Persistent K-Loop Symbolic Execution & Footprint (`other=0.0`, Arbitrary `K`) -/

private def pKLoopBody (BN BK : Nat) (K sam sak sbe sbk sbn : Int) : List Stmt := [
  Stmt.assign .int [BK] "offs_k"
    (.add .int .scalarL (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt)
      (Op.arange BK).castNatToInt),
  Stmt.assign .ptr [1, BK] "a_ptrs"
    (.ptrAdd .scalarL (.ptrBase ("A_ptr" : RegionName))
      (Op.add .int Broadcast.nil.consL.consR
        (.mul .int .scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")) (.constInt sam))
        (.mul .int .scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [BK] "offs_k")) (.constInt sak))).castIntToNat),
  Stmt.assign .int [BN] "offs_bn"
    (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
      (Op.arange BN).castNatToInt),
  Stmt.assign .ptr [BK, BN] "b_ptrs"
    (.ptrAdd .scalarL (.ptrBase ("B_ptr" : RegionName))
      (Op.add .int Broadcast.nil.consL.consR
        (.add .int .scalarL
          (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
          (.mul .int .scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BK] "offs_k")) (.constInt sbk)))
        (.mul .int .scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat),
  Stmt.assign .bool [BK] "k_mask" (.lt .int .scalarR (.ref .int [BK] "offs_k") (.constInt K)),
  Stmt.assign .bool [1, BK] "a_mask"
    (.boolAnd Broadcast.nil.consL.consR
      (.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask"))
      (.expandDim ⟨0, by simp⟩ (.ref .bool [BK] "k_mask"))),
  Stmt.assign .bool [BK, 1] "b_mask" (.expandDim ⟨1, by simp⟩ (.ref .bool [BK] "k_mask")),
  Stmt.assign .bf16 [1, BK] "a"
    (.load .bf16 (.ptr (.ref .ptr [1, BK] "a_ptrs"))
      (.maskOther (.ref .bool [1, BK] "a_mask")
        ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [1, BK]))),
  Stmt.assign .bf16 [BK, BN] "b"
    (.load .bf16 (.ptr (.ref .ptr [BK, BN] "b_ptrs"))
      (.maskOther (.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex (.ref .bool [BK, 1] "b_mask"))
        ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [BK, BN]))),
  Stmt.assign .real [1, BN] "accumulator"
    (.add .real Broadcast.nil.consSame.consSame (.ref .real [1, BN] "accumulator")
      (.castFloat .fp32 .real (.dotTyped .bf16 .bf16 .fp32 (batch := [])
        (.ref .bf16 [1, BK] "a") (.ref .bf16 [BK, BN] "b"))))]

private def pKLoopStmt (BN BK : Nat) (K sam sak sbe sbk sbn : Int) : Stmt :=
  Stmt.forRangeInt "k" (.constInt 0)
    (.tritonDiv .int .nil
      (.add .int .nil (.constInt K) (.sub .int .nil (Op.constNat BK).castNatToInt (.constInt 1)))
      (Op.constNat BK).castNatToInt)
    (.constNat 1)
    (pKLoopBody BN BK K sam sak sbe sbk sbn)

private def pKLoopRegs : List RegName :=
  ["k", "offs_k", "a_ptrs", "offs_bn", "b_ptrs", "k_mask", "a_mask", "b_mask", "a", "b", "accumulator"]

private def PKLoopInv (s0 : BlockState) (cfg : PersistConfig) (row e chVal : Nat)
    (n : Nat) (s : BlockState) : Prop :=
  s.mem = s0.mem ∧ s.pids = s0.pids ∧ s.undef = s0.undef ∧ s.numPids = s0.numPids ∧
  (∀ d sh nm, nm ∉ pKLoopRegs → s.regs d sh nm = s0.regs d sh nm) ∧
  ∃ acc : Tile .real [1, cfg.P], s.regs .real [1, cfg.P] "accumulator" = some acc ∧
    ∀ (j : Fin cfg.P),
      acc.data (⟨0, by decide⟩, j, PUnit.unit) = some (∑ t ∈ Finset.range (n * cfg.BK),
        pLaneA s0 cfg row t * pLaneB s0 cfg e (chVal * cfg.P + j.val) t)

private theorem pKLoop_iter_step (s0 : BlockState) (cfg : PersistConfig) (row e chVal : Nat)
    (hga : s0.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (row : Int)))
    (htm : s0.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩)
    (hpn : s0.regs .int [] "pid_n" = some (Tile.scalar (chVal : Int)))
    (hbe : s0.regs .int [] "offs_be" = some (Tile.scalar (e : Int)))
    (n : Nat) (s : BlockState)
    (hI : PKLoopInv s0 cfg row e chVal n s) :
    ∃ s', stepStmts (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn)
        (s.setReg "k" .int [] (Tile.scalar (n : Int))) = some s' ∧
      PKLoopInv s0 cfg row e chVal (n + 1) s' := by
  obtain ⟨hmem, hpids, hund, hnp, hfr, acc, haccR, hacc⟩ := hI
  have hgaS : s.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (row : Int)) :=
    (hfr _ _ _ (by simp [pKLoopRegs])).trans hga
  have htmS : s.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ :=
    (hfr _ _ _ (by simp [pKLoopRegs])).trans htm
  have hpnS : s.regs .int [] "pid_n" = some (Tile.scalar (chVal : Int)) :=
    (hfr _ _ _ (by simp [pKLoopRegs])).trans hpn
  have hbeS : s.regs .int [] "offs_be" = some (Tile.scalar (e : Int)) :=
    (hfr _ _ _ (by simp [pKLoopRegs])).trans hbe
  let s1 := s.setReg "k" .int [] (Tile.scalar (n : Int))
  -- [0] offs_k
  let vOffK : Tile .int [cfg.BK] := ⟨fun ⟨t, _⟩ => ((n * cfg.BK + t.val : Nat) : Int)⟩
  let s2 := s1.setReg "offs_k" .int [cfg.BK] vOffK
  have e0 : stepStmt (.assign .int [cfg.BK] "offs_k"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "k") (Op.constNat cfg.BK).castNatToInt)
        (Op.arange cfg.BK).castNatToInt)) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, evalOp_mul, evalOp_ref, BlockState.setReg_same, ev_castNatToInt,
      evalOp_constNat, ev_castNatToInt, evalOp_arange]
    simp only [Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, ⟨⟩⟩
    change (n : Int) * (cfg.BK : Int) + (t.val : Int) = ((n * cfg.BK + t.val : Nat) : Int)
    omega
  -- [1] a_ptrs
  let vAP : Tile .ptr [1, cfg.BK] :=
    ⟨fun ⟨_, t, _⟩ => (("A_ptr" : RegionName), row * cfg.sam + (n * cfg.BK + t.val) * cfg.sak)⟩
  let s3 := s2.setReg "a_ptrs" .ptr [1, cfg.BK] vAP
  have hga2 : s2.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (row : Int)) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, hgaS]
  have e1 : stepStmt (.assign .ptr [1, cfg.BK] "a_ptrs"
      (.ptrAdd .scalarL (.ptrBase ("A_ptr" : RegionName))
        (Op.add .int Broadcast.nil.consL.consR
          (.mul .int .scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")) (.constInt cfg.sam))
          (.mul .int .scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [cfg.BK] "offs_k")) (.constInt cfg.sak))).castIntToNat)) s2 = some s3 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_expand_col,
      evalOp_ref, hga2, ev_constInt, evalOp_mul, ev_expand_row, evalOp_ref, BlockState.setReg_same,
      ev_constInt]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, t, ⟨⟩⟩
    show (("A_ptr" : RegionName), 0 + ((row : Int) * (cfg.sam : Int) + ((n * cfg.BK + t.val : Nat) : Int) * (cfg.sak : Int)).toNat) = _
    dsimp only [vAP]
    simp only [Nat.zero_add, Prod.mk.injEq, true_and]
    apply toNat_eq; push_cast; ring
  -- [2] offs_bn
  let vOffBN : Tile .int [cfg.P] := ⟨fun ⟨j, _⟩ => ((chVal * cfg.P + j.val : Nat) : Int)⟩
  let s4 := s3.setReg "offs_bn" .int [cfg.P] vOffBN
  have hpn3 : s3.regs .int [] "pid_n" = some (Tile.scalar (chVal : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hpnS
  have e2 : stepStmt (.assign .int [cfg.P] "offs_bn"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat cfg.P).castNatToInt)
        (Op.arange cfg.P).castNatToInt)) s3 = some s4 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_add, evalOp_mul, evalOp_ref, hpn3, ev_castNatToInt, evalOp_constNat,
      evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨j, ⟨⟩⟩
    change (chVal : Int) * (cfg.P : Int) + (j.val : Int) = ((chVal * cfg.P + j.val : Nat) : Int)
    omega
  -- [3] b_ptrs
  let vBP : Tile .ptr [cfg.BK, cfg.P] :=
    ⟨fun ⟨t, j, _⟩ => (("B_ptr" : RegionName),
      e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn)⟩
  let s5 := s4.setReg "b_ptrs" .ptr [cfg.BK, cfg.P] vBP
  have hbe4 : s4.regs .int [] "offs_be" = some (Tile.scalar (e : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hbeS
  have hok4 : s4.regs .int [cfg.BK] "offs_k" = some vOffK := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have hobn4 : s4.regs .int [cfg.P] "offs_bn" = some vOffBN := BlockState.setReg_same ..
  have e3 : stepStmt (.assign .ptr [cfg.BK, cfg.P] "b_ptrs"
      (.ptrAdd .scalarL (.ptrBase ("B_ptr" : RegionName))
        (Op.add .int Broadcast.nil.consL.consR
          (.add .int .scalarL
            (.mul .int .nil (.ref .int [] "offs_be") (.constInt cfg.sbe))
            (.mul .int .scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [cfg.BK] "offs_k")) (.constInt cfg.sbk)))
          (.mul .int .scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_bn")) (.constInt cfg.sbn))).castIntToNat)) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
      ev_expand_col, ev_expand_row, evalOp_ref, hbe4, hok4, hobn4, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, j, ⟨⟩⟩
    show (("B_ptr" : RegionName), 0 + (((e : Int) * (cfg.sbe : Int) + ((n * cfg.BK + t.val : Nat) : Int) * (cfg.sbk : Int)) +
      ((chVal * cfg.P + j.val : Nat) : Int) * (cfg.sbn : Int)).toNat) = _
    dsimp only [vBP]
    simp only [Nat.zero_add, Prod.mk.injEq, true_and]
    apply toNat_eq; push_cast; ring
  -- [4] k_mask
  let vKM : Tile .bool [cfg.BK] := ⟨fun ⟨t, _⟩ => decide (n * cfg.BK + t.val < cfg.K)⟩
  let s6 := s5.setReg "k_mask" .bool [cfg.BK] vKM
  have hok5 : s5.regs .int [cfg.BK] "offs_k" = some vOffK := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hok4
  have e4 : stepStmt (.assign .bool [cfg.BK] "k_mask"
      (.lt .int .scalarR (.ref .int [cfg.BK] "offs_k") (.constInt cfg.K))) s5 = some s6 := by
    apply stepStmt_assign_eq_some
    rw [ev_lt, evalOp_ref, hok5, ev_constInt]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, ⟨⟩⟩
    show ComparableDType.int.lt ((n * cfg.BK + t.val : Nat) : Int) (cfg.K : Int) = decide (n * cfg.BK + t.val < cfg.K)
    simp only [ComparableDType.lt, decide_eq_decide]
    exact Int.ofNat_lt
  -- [5] a_mask
  let vAM : Tile .bool [1, cfg.BK] := ⟨fun ⟨_, t, _⟩ => decide (n * cfg.BK + t.val < cfg.K)⟩
  let s7 := s6.setReg "a_mask" .bool [1, cfg.BK] vAM
  have htm6 : s6.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact htmS
  have e5 : stepStmt (.assign .bool [1, cfg.BK] "a_mask"
      (.boolAnd Broadcast.nil.consL.consR
        (.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask"))
        (.expandDim ⟨0, by simp⟩ (.ref .bool [cfg.BK] "k_mask")))) s6 = some s7 := by
    apply stepStmt_assign_eq_some
    rw [ev_boolAnd, ev_expand_col, evalOp_ref, htm6, ev_expand_row, evalOp_ref, BlockState.setReg_same]
    simp only [Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, t, ⟨⟩⟩
    rfl
  -- [6] b_mask
  let vBM : Tile .bool [cfg.BK, 1] := ⟨fun ⟨t, _, _⟩ => decide (n * cfg.BK + t.val < cfg.K)⟩
  let s8 := s7.setReg "b_mask" .bool [cfg.BK, 1] vBM
  have hkm7 : s7.regs .bool [cfg.BK] "k_mask" = some vKM := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e6 : stepStmt (.assign .bool [cfg.BK, 1] "b_mask"
      (.expandDim ⟨1, by simp⟩ (.ref .bool [cfg.BK] "k_mask"))) s7 = some s8 := by
    apply stepStmt_assign_eq_some
    rw [ev_expand_col, evalOp_ref, hkm7]; rfl
  -- [7] a (with other=0.0!)
  let vA : Tile .bf16 [1, cfg.BK] := ⟨fun ⟨_, t, _⟩ => some (pLaneA s0 cfg row (n * cfg.BK + t.val))⟩
  let s9 := s8.setReg "a" .bf16 [1, cfg.BK] vA
  have hap8 : s8.regs .ptr [1, cfg.BK] "a_ptrs" = some vAP := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have ham8 : s8.regs .bool [1, cfg.BK] "a_mask" = some vAM := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e7 : stepStmt (.assign .bf16 [1, cfg.BK] "a"
      (.load .bf16 (.ptr (.ref .ptr [1, cfg.BK] "a_ptrs"))
        (.maskOther (.ref .bool [1, cfg.BK] "a_mask")
          ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [1, cfg.BK])))) s8 = some s9 := by
    apply stepStmt_assign_eq_some
    rw [ev_load_bf16_ptr_other, evalOp_ref, hap8, evalOp_ref, ham8, ev_broadcast_bf16,
      ev_castFloat, ev_const0]
    simp only [Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, t, ⟨⟩⟩
    change (if decide (n * cfg.BK + t.val < cfg.K) then
        s8.readMemValue .bf16 "A_ptr" (row * cfg.sam + (n * cfg.BK + t.val) * cfg.sak)
      else FloatDType.cast .real .bf16 (some 0.0)) = some (pLaneA s0 cfg row (n * cfg.BK + t.val))
    have hmv : s8.readMemValue .bf16 "A_ptr" (row * cfg.sam + (n * cfg.BK + t.val) * cfg.sak) =
        some (pBf16MemVal s0 "A_ptr" (row * cfg.sam + (n * cfg.BK + t.val) * cfg.sak)) := by
      rw [pReadMemValue_bf16, pBf16MemVal_congr (show s8.mem = s0.mem from hmem)]
    rw [hmv]
    unfold pLaneA
    by_cases hlt : n * cfg.BK + t.val < cfg.K <;>
      simp [hlt, FloatDType.cast, FloatDType.ofReal, FloatDType.storeValue] <;> norm_num
  -- [8] b (with other=0.0!)
  let vB : Tile .bf16 [cfg.BK, cfg.P] :=
    ⟨fun ⟨t, j, _⟩ => some (pLaneB s0 cfg e (chVal * cfg.P + j.val) (n * cfg.BK + t.val))⟩
  let s10 := s9.setReg "b" .bf16 [cfg.BK, cfg.P] vB
  have hbp9 : s9.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some vBP := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have hbm9 : s9.regs .bool [cfg.BK, 1] "b_mask" = some vBM := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e8 : stepStmt (.assign .bf16 [cfg.BK, cfg.P] "b"
      (.load .bf16 (.ptr (.ref .ptr [cfg.BK, cfg.P] "b_ptrs"))
        (.maskOther (.remap [cfg.BK, cfg.P] Broadcast.nil.consL.consSame.leftIndex (.ref .bool [cfg.BK, 1] "b_mask"))
          ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [cfg.BK, cfg.P])))) s9 = some s10 := by
    apply stepStmt_assign_eq_some
    rw [ev_load_bf16_ptr_other, evalOp_ref, hbp9, ev_remap, evalOp_ref, hbm9, ev_broadcast_bf16,
      ev_castFloat, ev_const0]
    simp only [Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, j, ⟨⟩⟩
    change (if decide (n * cfg.BK + t.val < cfg.K) then
        s9.readMemValue .bf16 "B_ptr" (e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn)
      else FloatDType.cast .real .bf16 (some 0.0)) =
        some (pLaneB s0 cfg e (chVal * cfg.P + j.val) (n * cfg.BK + t.val))
    have hmv : s9.readMemValue .bf16 "B_ptr" (e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn) =
        some (pBf16MemVal s0 "B_ptr" (e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn)) := by
      rw [pReadMemValue_bf16, pBf16MemVal_congr (show s9.mem = s0.mem from hmem)]
    rw [hmv]
    unfold pLaneB
    by_cases hlt : n * cfg.BK + t.val < cfg.K <;>
      simp [hlt, FloatDType.cast, FloatDType.ofReal, FloatDType.storeValue] <;> norm_num
  -- [9] accumulator += tl.dot(a, b)
  have hA10 : s10.regs .bf16 [1, cfg.BK] "a" = some vA := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have hB10 : s10.regs .bf16 [cfg.BK, cfg.P] "b" = some vB := BlockState.setReg_same ..
  have hAcc10 : s10.regs .real [1, cfg.P] "accumulator" = some acc := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact haccR
  let vAcc' : Tile .real [1, cfg.P] :=
    ⟨fun ⟨_, j, _⟩ => some (∑ t ∈ Finset.range ((n + 1) * cfg.BK),
      pLaneA s0 cfg row t * pLaneB s0 cfg e (chVal * cfg.P + j.val) t)⟩
  let s11 := s10.setReg "accumulator" .real [1, cfg.P] vAcc'
  have e9 : stepStmt (.assign .real [1, cfg.P] "accumulator"
      (.add .real Broadcast.nil.consSame.consSame (.ref .real [1, cfg.P] "accumulator")
        (.castFloat .fp32 .real (.dotTyped .bf16 .bf16 .fp32 (batch := [])
          (.ref .bf16 [1, cfg.BK] "a") (.ref .bf16 [cfg.BK, cfg.P] "b"))))) s10 = some s11 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, evalOp_ref, hAcc10, ev_castFloat_real, ev_dot_bf16, evalOp_ref, hA10,
      evalOp_ref, hB10]
    simp only [Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, j, ⟨⟩⟩
    have hi : i = ⟨0, by decide⟩ := Subsingleton.elim i _
    subst hi
    have hAd : ∀ (t : Fin cfg.BK),
        FloatDType.cast .bf16 .real (vA.data (⟨0, by decide⟩, t, PUnit.unit)) =
        some (pLaneA s0 cfg row (n * cfg.BK + t.val)) := by
      intro t; simp [vA, FloatDType.cast, FloatDType.ofReal, FloatDType.storeValue]
    have hBd : ∀ (t : Fin cfg.BK),
        FloatDType.cast .bf16 .real (vB.data (t, j, PUnit.unit)) =
        some (pLaneB s0 cfg e (chVal * cfg.P + j.val) (n * cfg.BK + t.val)) := by
      intro t; simp [vB, FloatDType.cast, FloatDType.ofReal, FloatDType.storeValue]
    have hd := tile_dot_data 1 cfg.BK cfg.P
      ⟨fun x => FloatDType.cast .bf16 .real (vA.data x)⟩
      ⟨fun x => FloatDType.cast .bf16 .real (vB.data x)⟩
      ⟨0, by decide⟩ j
      (fun t => pLaneA s0 cfg row (n * cfg.BK + t.val))
      (fun t => pLaneB s0 cfg e (chVal * cfg.P + j.val) (n * cfg.BK + t.val))
      hAd hBd
    show WithBot.realAdd (acc.data (⟨0, by decide⟩, j, PUnit.unit))
      (FloatDType.cast .fp32 .real (FloatDType.cast .real .fp32 _)) =
      some (∑ t ∈ Finset.range ((n + 1) * cfg.BK),
        pLaneA s0 cfg row t * pLaneB s0 cfg e (chVal * cfg.P + j.val) t)
    erw [hd, hacc j]
    simp only [FloatDType.cast, FloatDType.ofWithBot, FloatDType.toWithBot, FloatDType.ofReal,
      FloatDType.storeValue, WithBot.realAdd, Option.map₂, Option.bind_some, Option.map_some,
      Option.some.injEq]
    rw [Nat.add_one_mul, Finset.sum_range_add]
    simp [Finset.sum_range]
  refine ⟨s11, ?_, ?_⟩
  · unfold pKLoopBody
    rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts_cons_some e2,
        stepStmts_cons_some e3, stepStmts_cons_some e4, stepStmts_cons_some e5,
        stepStmts_cons_some e6, stepStmts_cons_some e7, stepStmts_cons_some e8,
        stepStmts_cons_some e9, stepStmts.nil]
  · have hm11 : s11.mem = s0.mem := by
      simp only [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, setReg_mem, hmem]
    have hp11 : s11.pids = s0.pids := by
      simp only [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, setReg_pids, hpids]
    have hu11 : s11.undef = s0.undef := by
      simp only [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, setReg_undef, hund]
    have hn11 : s11.numPids = s0.numPids := by
      simp only [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, setReg_numPids, hnp]
    have hacc11 : s11.regs .real [1, cfg.P] "accumulator" = some vAcc' :=
      BlockState.setReg_same ..
    refine ⟨hm11, hp11, hu11, hn11, ?_, vAcc', hacc11, fun j => rfl⟩
    intro d sh nm hnm
    have hne : ∀ x ∈ pKLoopRegs, nm ≠ x := fun x hx heq => hnm (heq ▸ hx)
    have h11 : s11.regs d sh nm = s10.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "accumulator" (by simp [pKLoopRegs]))
    have h10 : s10.regs d sh nm = s9.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "b" (by simp [pKLoopRegs]))
    have h9 : s9.regs d sh nm = s8.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "a" (by simp [pKLoopRegs]))
    have h8 : s8.regs d sh nm = s7.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "b_mask" (by simp [pKLoopRegs]))
    have h7 : s7.regs d sh nm = s6.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "a_mask" (by simp [pKLoopRegs]))
    have h6 : s6.regs d sh nm = s5.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "k_mask" (by simp [pKLoopRegs]))
    have h5 : s5.regs d sh nm = s4.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "b_ptrs" (by simp [pKLoopRegs]))
    have h4 : s4.regs d sh nm = s3.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "offs_bn" (by simp [pKLoopRegs]))
    have h3 : s3.regs d sh nm = s2.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "a_ptrs" (by simp [pKLoopRegs]))
    have h2 : s2.regs d sh nm = s1.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "offs_k" (by simp [pKLoopRegs]))
    have h1 : s1.regs d sh nm = s.regs d sh nm := BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (hne "k" (by simp [pKLoopRegs]))
    exact h11.trans <| h10.trans <| h9.trans <| h8.trans <| h7.trans <| h6.trans <|
      h5.trans <| h4.trans <| h3.trans <| h2.trans <| h1.trans (hfr d sh nm hnm)

private theorem ev_kLoopStop (cfg : PersistConfig) (s0 : BlockState) :
    evalOp (.tritonDiv .int .nil
      (.add .int .nil (.constInt (cfg.K : Int)) (.sub .int .nil (Op.constNat cfg.BK).castNatToInt (.constInt 1)))
      (Op.constNat cfg.BK).castNatToInt) s0 = some (Tile.scalar (cdiv cfg.K cfg.BK : Int)) := by
  have hBK := cfg.hBK
  rw [ev_tritonDiv_int, evalOp_add, evalOp_sub, ev_constInt, ev_constInt, ev_castNatToInt,
    evalOp_constNat]
  simp only [Option.bind_eq_bind, Option.bind_some]
  apply congrArg some; apply Tile.ext; intro _
  change Int.tdiv ((cfg.K : Int) + ((cfg.BK : Int) - 1)) (cfg.BK : Int) = (cdiv cfg.K cfg.BK : Int)
  have hnn : (cfg.K : Int) + ((cfg.BK : Int) - 1) = ((cfg.K + cfg.BK - 1 : Nat) : Int) := by omega
  rw [hnn, ← Int.ofNat_tdiv]; rfl

private theorem pKLoop_run (cfg : PersistConfig) (row e chVal : Nat) (s0 : BlockState)
    (hga : s0.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (row : Int)))
    (htm : s0.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩)
    (hpn : s0.regs .int [] "pid_n" = some (Tile.scalar (chVal : Int)))
    (hbe : s0.regs .int [] "offs_be" = some (Tile.scalar (e : Int)))
    (hacc0 : s0.regs .real [1, cfg.P] "accumulator" = some ⟨fun _ => some (0 : ℝ)⟩) :
    ∃ s1 : BlockState,
      stepStmt (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) s0 = some s1 ∧
      s1.mem = s0.mem ∧ s1.pids = s0.pids ∧ s1.undef = s0.undef ∧ s1.numPids = s0.numPids ∧
      (∀ d sh nm, nm ∉ pKLoopRegs → s1.regs d sh nm = s0.regs d sh nm) ∧
      ∃ acc : Tile .real [1, cfg.P], s1.regs .real [1, cfg.P] "accumulator" = some acc ∧
        ∀ (j : Fin cfg.P),
          acc.data (⟨0, by decide⟩, j, PUnit.unit) =
            some (exactPersistGemmSum s0 cfg row e (chVal * cfg.P + j.val)) := by
  have hstop := ev_kLoopStop cfg s0
  have hI0 : PKLoopInv s0 cfg row e chVal 0 s0 :=
    ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, ⟨fun _ => some (0 : ℝ)⟩, hacc0,
      fun j => by simp⟩
  obtain ⟨s1, hs1, hmem, hpids, hund, hnp, hfr, acc, haccR, hacc⟩ :=
    forRangeInt_run "k" (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn)
      (cdiv cfg.K cfg.BK) (PKLoopInv s0 cfg row e chVal)
      (fun n s _ hI => pKLoop_iter_step s0 cfg row e chVal hga htm hpn hbe n s hI)
      (cdiv cfg.K cfg.BK) 0 s0 (Nat.zero_add _) hI0
  refine ⟨s1, ?_, hmem, hpids, hund, hnp, hfr, acc, haccR, fun j => ?_⟩
  · unfold pKLoopStmt stepStmt
    rw [ev_constInt, hstop, evalOp_constNat]
    exact hs1
  · rw [hacc j, ← pLaneGemmSum, pLaneGemmSum_eq_exact]

private def pKLoopFootReads : Set BlockCell :=
  {c | c.1 = "A_ptr" ∨ c.1 = "B_ptr"}

private def PKLoopPtrInv (BN BK : Nat) (s : BlockState) : Prop :=
  (∀ aP, s.regs .ptr [1, BK] "a_ptrs" = some aP → ∀ x, (aP.data x).1 = "A_ptr") ∧
  (∀ bP, s.regs .ptr [BK, BN] "b_ptrs" = some bP → ∀ x, (bP.data x).1 = "B_ptr")

private theorem pKLoopPtrInv_setReg_other {BN BK : Nat} {s : BlockState} (h : PKLoopPtrInv BN BK s)
    {nm : RegName} (ha : nm ≠ "a_ptrs") (hb : nm ≠ "b_ptrs")
    (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    PKLoopPtrInv BN BK (s.setReg nm d sh v) :=
  ⟨fun aP hR => h.1 aP (by rwa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm ha)] at hR),
   fun bP hR => h.2 bP (by rwa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm hb)] at hR)⟩

private theorem pKLoop_foot (cfg : PersistConfig) (s0 : BlockState)
    (hI : PKLoopPtrInv cfg.P cfg.BK s0) :
    (stmtFoot (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) s0).1 ⊆ pKLoopFootReads ∧
    (stmtFoot (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) s0).2 = ∅ := by
  have hbody : ∀ t, PKLoopPtrInv cfg.P cfg.BK t →
      (stmtsFoot (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) t).1 ⊆ pKLoopFootReads ∧
      (stmtsFoot (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) t).2 = ∅ ∧
      ∀ t', stepStmts (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) t = some t' →
        PKLoopPtrInv cfg.P cfg.BK t' := by
    intro t ht
    apply stmtsFoot_inv
    · intro st hst s hs
      simp only [pKLoopBody, List.mem_cons, List.not_mem_nil, or_false] at hst
      rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · -- offs_k
        refine ⟨by simp [stmtFoot, opReads, opReads_castNatToInt], by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- a_ptrs
        refine ⟨by simp only [stmtFoot, opReads, opReads_castIntToNat]; repeat erw [opReads_expandDim]; simp [opReads],
          by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, hv, rfl⟩ := step_assign_inv h
        refine ⟨fun aP hR x => ?_, fun bP hR => hs.2 bP (by rwa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)] at hR)⟩
        rw [BlockState.setReg_same] at hR; cases hR
        rw [evalOp_ptrAdd, evalOp_ptrBase] at hv
        simp only [Option.bind_eq_bind, Option.bind_some] at hv
        obtain ⟨ov, _, hv⟩ := Option.bind_eq_some_iff.mp hv
        cases hv; rfl
      · -- offs_bn
        refine ⟨by simp [stmtFoot, opReads, opReads_castNatToInt], by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- b_ptrs
        refine ⟨by simp only [stmtFoot, opReads, opReads_castIntToNat]; repeat erw [opReads_expandDim]; simp [opReads],
          by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, hv, rfl⟩ := step_assign_inv h
        refine ⟨fun aP hR => hs.1 aP (by rwa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)] at hR), fun bP hR x => ?_⟩
        rw [BlockState.setReg_same] at hR; cases hR
        rw [evalOp_ptrAdd, evalOp_ptrBase] at hv
        simp only [Option.bind_eq_bind, Option.bind_some] at hv
        obtain ⟨ov, _, hv⟩ := Option.bind_eq_some_iff.mp hv
        cases hv; rfl
      · -- k_mask
        refine ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- a_mask
        refine ⟨by simp only [stmtFoot, opReads]; repeat erw [opReads_expandDim]; simp [opReads],
          by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- b_mask
        refine ⟨by simp only [stmtFoot, opReads]; repeat erw [opReads_expandDim]; simp [opReads], by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- a load
        refine ⟨?_, by simp [stmtFoot], fun s' h => ?_⟩
        · intro c hc
          simp only [stmtFoot, opReads, opReads_broadcast_bf16, opReads_castFloat_bf16,
            opReads_const0, Set.mem_union, Set.mem_empty_iff_false, or_false, false_or] at hc
          cases hp : s.regs .ptr [1, cfg.BK] "a_ptrs" with
          | none => simp [accessCells, evalOp_ref, hp] at hc
          | some aP =>
            simp only [accessCells, evalOp_ref, hp, Set.mem_setOf_eq] at hc
            rcases hc with ⟨_, hv, i, _, rfl⟩
            cases hv
            exact Or.inl (hs.1 aP hp i)
        · obtain ⟨v, _, rfl⟩ := step_assign_inv h
          exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- b load
        refine ⟨?_, by simp [stmtFoot], fun s' h => ?_⟩
        · intro c hc
          simp only [stmtFoot, opReads, opReads_broadcast_bf16, opReads_castFloat_bf16,
            opReads_const0, opReads_remap, Set.mem_union, Set.mem_empty_iff_false, or_false, false_or] at hc
          cases hp : s.regs .ptr [cfg.BK, cfg.P] "b_ptrs" with
          | none => simp [accessCells, evalOp_ref, hp] at hc
          | some bP =>
            simp only [accessCells, evalOp_ref, hp, Set.mem_setOf_eq] at hc
            rcases hc with ⟨_, hv, i, _, rfl⟩
            cases hv
            exact Or.inr (hs.2 bP hp i)
        · obtain ⟨v, _, rfl⟩ := step_assign_inv h
          exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      · -- accumulator += dot
        refine ⟨by simp [stmtFoot, opReads, opReads_castFloat_fp32, opReads_dotTyped_bf16],
          by simp [stmtFoot], fun s' h => ?_⟩
        obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
    exact ht
  have hstop := ev_kLoopStop cfg s0
  unfold pKLoopStmt stmtFoot
  rw [ev_constInt, hstop, evalOp_constNat]
  simp only [Option.bind_some, Foot.seq, opReads, Op.castNatToInt, Op.tritonDiv, Op.truncDiv,
    Op.full, Set.empty_union, Set.union_empty]
  exact rangeIntFoot_inv (Q := pKLoopFootReads) (I := PKLoopPtrInv cfg.P cfg.BK) "k" _
    (fun t n ht => pKLoopPtrInv_setReg_other ht (by decide) (by decide) ..)
    hbody (cdiv cfg.K cfg.BK : Int) 1 (cdiv cfg.K cfg.BK) 0 s0 (by omega) hI

/-! #### Part 5C: Full Per-Tile Persistent Body (`persistMainStmts cfg`) -/

/-- Regions read as read-only inputs by the compiled persistent GEMM producer. -/
def IsPersistInputRegion (reg : RegionName) : Prop :=
  reg = "M_ptr" ∨ reg = "gather_index_ptr" ∨ reg = "expert_index_ptr" ∨
  reg = "A_ptr" ∨ reg = "B_ptr" ∨ reg = "A_scale_ptr"

/-- Per-tile input readiness for SM `sm`: `gather_index_ptr[sm] ∈ {0, 1}` and
`expert_index_ptr[sm] ≥ 0`. -/
def PersistTileReady (sm : Fin 2) (b : BlockState) : Prop :=
  (∃ g : Fin 2, pI32MemVal b "gather_index_ptr" sm.val = (g.val : Int)) ∧
  (∃ e : Nat, pI32MemVal b "expert_index_ptr" sm.val = (e : Int))

/-- Initial start-cut readiness for SM `sm`: `pids 0 = sm`, `M_ptr[0] = 2`, and `PersistTileReady`. -/
def PersistStartReady (sm : Fin 2) (b : BlockState) : Prop :=
  b.pids 0 = sm.val ∧ pI32MemVal b "M_ptr" 0 = 2 ∧ PersistTileReady sm b

private def persistSwizzle1Stmts : List Stmt := [
  Stmt.assign .int [] "vt_helper_0" (.ref .int [] "pid"),
  Stmt.assign .int [] "vt_helper_1" (.ref .int [] "num_block_m"),
  Stmt.assign .int [] "vt_helper_2" (.ref .int [] "num_block_n"),
  Stmt.assign .int [] "vt_helper_3"
    (.mul .int .nil (Op.constNat 1).castNatToInt (.ref .int [] "vt_helper_1")),
  Stmt.assign .int [] "vt_helper_4"
    (.tritonDiv .int .nil (.ref .int [] "vt_helper_0") (guardedInt (.ref .int [] "vt_helper_3"))),
  Stmt.assign .int [] "vt_helper_5"
    (.sub .int .nil (.ref .int [] "vt_helper_0")
      (.mul .int .nil (.ref .int [] "vt_helper_4") (.ref .int [] "vt_helper_3")))]

private def persistSwizzle2Stmts : List Stmt := [
  Stmt.assign .int [] "vt_helper_6"
    (.tritonDiv .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt)),
  Stmt.assign .int [] "vt_helper_7"
    (.add .int .nil
      (.tritonMod .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))
      (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat 1).castNatToInt)),
  Stmt.assign .int [] "pid_m" (.ref .int [] "vt_helper_6"),
  Stmt.assign .int [] "pid_n" (.ref .int [] "vt_helper_7"),
  Stmt.assign .int [] "group_id" (.ref .int [] "vt_helper_4"),
  Stmt.assign .int [] "tiles_n_this_group"
    ((Op.lt .int .nil (Op.constNat 1).castNatToInt
      (.sub .int .nil (.ref .int [] "num_block_n")
        (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))).where
      (Op.constNat 1).castNatToInt
      (.sub .int .nil (.ref .int [] "num_block_n")
        (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt)))]

private def persistPreLoopStmts (cfg : PersistConfig) : List Stmt := [
  Stmt.assign .int [1] "offs_m"
    (.add .int .scalarL
      (.mul .int .nil (.ref .int [] "pid_m") (Op.constNat 1).castNatToInt)
      (Op.arange 1).castNatToInt),
  Stmt.assign .int [1] "offs_gather_a"
    (.load .int (.region (Region.cast ("gather_index_ptr" : RegionName)) (Op.ref .int [1] "offs_m").castIntToNat)
      (.maskOther (.lt .int .scalarR (.ref .int [1] "offs_m") (.ref .int [] "M"))
        ((Op.constInt 0).broadcast [1]))),
  Stmt.assign .bool [1] "token_mask"
    (.lt .int .scalarR (.ref .int [1] "offs_gather_a") (.ref .int [] "M")),
  Stmt.assign .int [] "offs_be"
    (.load .int (.region (Region.cast ("expert_index_ptr" : RegionName)) (Op.ref .int [] "pid_m").castIntToNat) .none),
  Stmt.assign .real [1, cfg.P] "accumulator" (.full [1, cfg.P] (.const 0))]

private def persistSuffixStmts (cfg : PersistConfig) : List Stmt := [
  Stmt.ifThen (.constBool cfg.hasScale) [
    Stmt.assign .real [1, 1] "scale"
      (.load ComputeDType.fp32.eraseDType
        (.region ("A_scale_ptr" : RegionName)
          (Op.expandDim ⟨1, by decide⟩ (.ref .int [1] "offs_gather_a")).castIntToNat)
        (.maskOther
          (Op.expandDim ⟨1, by decide⟩ (.ref .bool [1] "token_mask"))
          ((Op.const 0.0).broadcast [1, 1]))),
    Stmt.assign .real [1, cfg.P] "accumulator"
      (.mul .real Broadcast.nil.consR.consSame
        (.ref .real [1, cfg.P] "accumulator") (.ref .real [1, 1] "scale"))],
  Stmt.assign .bf16 [1, cfg.P] "accumulator"
    (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [1, cfg.P] "accumulator"))),
  Stmt.assign .int [cfg.P] "offs_cn"
    (.add .int .scalarL
      (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat cfg.P).castNatToInt)
      (Op.arange cfg.P).castNatToInt),
  Stmt.assign .ptr [1, cfg.P] "c_ptrs"
    (.ptrAdd .scalarL (.ptrBase ("grouped_gemm_out_ptr" : RegionName))
      (Op.add .int Broadcast.nil.consL.consR
        (.mul .int .scalarR (Op.expandDim ⟨1, by decide⟩ (.ref .int [1] "offs_gather_a")) (.constInt (cfg.N : Int)))
        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_cn")) (.constInt 1))).castIntToNat),
  Stmt.assign .bool [1, cfg.P] "c_mask"
    (.boolAnd Broadcast.nil.consL.consR
      (Op.expandDim ⟨1, by decide⟩ (.ref .bool [1] "token_mask"))
      (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_cn")) (.constInt (cfg.N : Int)))),
  Stmt.store .bf16 [1, cfg.P]
    (.ptr (.ref .ptr [1, cfg.P] "c_ptrs"))
    (.ref .bf16 [1, cfg.P] "accumulator")
    (.mask (.ref .bool [1, cfg.P] "c_mask")),
  Stmt.assign .ptr [] "__triton_dist_site0_arg0"
    (.ptrAdd .nil (.ptrBase ("gemm_counter" : RegionName)) (Op.ref .int [] "group_id").castIntToNat),
  Stmt.assign .int [] "__triton_dist_site0_arg1" (.constInt 1)]

private theorem persistMainStmts_split (cfg : PersistConfig) :
    persistMainStmts cfg =
      (persistSwizzle1Stmts ++ persistSwizzle2Stmts ++ persistPreLoopStmts cfg) ++
        (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn ::
          persistSuffixStmts cfg) := by
  have h1 : (persistMainStmts cfg).take 6 = persistSwizzle1Stmts := rfl
  have h2 : ((persistMainStmts cfg).drop 6).take 6 = persistSwizzle2Stmts := rfl
  have h3 : ((persistMainStmts cfg).drop 12).take 5 = persistPreLoopStmts cfg := rfl
  have h4 : (persistMainStmts cfg)[17]? = some (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) := rfl
  have h5 : (persistMainStmts cfg).drop 18 = persistSuffixStmts cfg := rfl
  rfl

private theorem chunk_cases {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) :
    ch.val = 0 ∨ ch.val = 1 := by
  have h := ch.isLt
  cases twoChunks
  · simp only [chunkCount, Bool.false_eq_true, ↓reduceIte] at h; omega
  · simp only [chunkCount, ↓reduceIte] at h; omega

private theorem persistSwizzle1_run (cfg : PersistConfig) (ch : Fin (chunkCount cfg.twoChunks)) (sm : Fin 2)
    (s0 : BlockState)
    (hpid : s0.regs .int [] "pid" = some (Tile.scalar ((2 * ch.val + sm.val : Nat) : Int)))
    (hM : HasReg s0 "M" .int [] (Tile.scalar (2 : Int)))
    (hnbm : HasReg s0 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : HasReg s0 "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int))) :
    ∃ s1 : BlockState,
      stepStmts persistSwizzle1Stmts s0 = some s1 ∧
      s1.mem = s0.mem ∧ s1.pids = s0.pids ∧ s1.undef = s0.undef ∧ s1.numPids = s0.numPids ∧
      HasReg s1 "M" .int [] (Tile.scalar (2 : Int)) ∧
      HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      HasReg s1 "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int)) ∧
      s1.regs .int [] "vt_helper_4" = some (Tile.scalar (ch.val : Int)) ∧
      s1.regs .int [] "vt_helper_5" = some (Tile.scalar (sm.val : Int)) ∧
      stmtsFoot persistSwizzle1Stmts s0 = (∅, ∅) := by
  have hdiv2 : Int.tdiv ((2 * ch.val + sm.val : Nat) : Int) (2 : Int) = (ch.val : Int) := by
    rw [show (2 : Int) = ((2 : Nat) : Int) from rfl, ← Int.ofNat_tdiv]; congr 1; omega
  have hrem2 : ((2 * ch.val + sm.val : Nat) : Int) - (ch.val : Int) * (2 : Int) = (sm.val : Int) := by omega
  let t0 := s0.setReg "vt_helper_0" .int [] (Tile.scalar ((2 * ch.val + sm.val : Nat) : Int))
  let t1 := t0.setReg "vt_helper_1" .int [] (Tile.scalar (2 : Int))
  let t2 := t1.setReg "vt_helper_2" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int))
  let t3 := t2.setReg "vt_helper_3" .int [] (Tile.scalar (2 : Int))
  let t4 := t3.setReg "vt_helper_4" .int [] (Tile.scalar (ch.val : Int))
  let t5 := t4.setReg "vt_helper_5" .int [] (Tile.scalar (sm.val : Int))
  have e0 : stepStmt (.assign .int [] "vt_helper_0" (.ref .int [] "pid")) s0 = some t0 := by
    apply stepStmt_assign_eq_some; simp [evalOp_ref, hpid]
  have e1 : stepStmt (.assign .int [] "vt_helper_1" (.ref .int [] "num_block_m")) t0 = some t1 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hnbm.1]
  have e2 : stepStmt (.assign .int [] "vt_helper_2" (.ref .int [] "num_block_n")) t1 = some t2 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hnbn.1]
  have e3 : stepStmt (.assign .int [] "vt_helper_3"
      (.mul .int .nil (Op.constNat 1).castNatToInt (.ref .int [] "vt_helper_1"))) t2 = some t3 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
    rfl
  have e4 : stepStmt (.assign .int [] "vt_helper_4"
      (.tritonDiv .int .nil (.ref .int [] "vt_helper_0") (guardedInt (.ref .int [] "vt_helper_3")))) t3 = some t4 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same,
      ev_guardedInt (d := .ref .int [] "vt_helper_3") (s := t3) (x := 2)
        (by decide) (by rw [evalOp_ref, BlockState.setReg_same]; rfl)]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _; exact hdiv2
  have e5 : stepStmt (.assign .int [] "vt_helper_5"
      (.sub .int .nil (.ref .int [] "vt_helper_0")
        (.mul .int .nil (.ref .int [] "vt_helper_4") (.ref .int [] "vt_helper_3")))) t4 = some t5 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_sub, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same,
      evalOp_mul, evalOp_ref, BlockState.setReg_same,
      evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _; exact hrem2
  refine ⟨t5, ?_, rfl, rfl, rfl, rfl,
    hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
      (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hM))))),
    hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
      (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hnbm))))),
    hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
      (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hnbn))))),
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same],
    BlockState.setReg_same .., ?_⟩
  · unfold persistSwizzle1Stmts
    rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts_cons_some e2,
        stepStmts_cons_some e3, stepStmts_cons_some e4, stepStmts_cons_some e5, stepStmts.nil]
  · unfold persistSwizzle1Stmts
    rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1, stmtsFoot_cons_some e2,
        stmtsFoot_cons_some e3, stmtsFoot_cons_some e4, stmtsFoot_cons_some e5]
    simp [Foot.seq, stmtFoot, stmtsFoot, opReads, opReads_castNatToInt, guardedInt, Op.tritonDiv, Op.truncDiv]

private theorem persistSwizzle2_run (cfg : PersistConfig) (ch : Fin (chunkCount cfg.twoChunks)) (sm : Fin 2)
    (s0 : BlockState)
    (hM : HasReg s0 "M" .int [] (Tile.scalar (2 : Int)))
    (hnbm : HasReg s0 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : HasReg s0 "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int)))
    (hv4 : s0.regs .int [] "vt_helper_4" = some (Tile.scalar (ch.val : Int)))
    (hv5 : s0.regs .int [] "vt_helper_5" = some (Tile.scalar (sm.val : Int))) :
    ∃ s1 : BlockState,
      stepStmts persistSwizzle2Stmts s0 = some s1 ∧
      s1.mem = s0.mem ∧ s1.pids = s0.pids ∧ s1.undef = s0.undef ∧ s1.numPids = s0.numPids ∧
      PersistLoopGuard cfg ch.val s1 ∧
      s1.regs .int [] "pid_m" = some (Tile.scalar (sm.val : Int)) ∧
      s1.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) ∧
      stmtsFoot persistSwizzle2Stmts s0 = (∅, ∅) := by
  let t0 := s0.setReg "vt_helper_6" .int [] (Tile.scalar (sm.val : Int))
  let t1 := t0.setReg "vt_helper_7" .int [] (Tile.scalar (ch.val : Int))
  let t2 := t1.setReg "pid_m" .int [] (Tile.scalar (sm.val : Int))
  let t3 := t2.setReg "pid_n" .int [] (Tile.scalar (ch.val : Int))
  let t4 := t3.setReg "group_id" .int [] (Tile.scalar (ch.val : Int))
  let t5 := t4.setReg "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))
  have e0 : stepStmt (.assign .int [] "vt_helper_6"
      (.tritonDiv .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))) s0 = some t0 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, evalOp_ref, hv5, ev_guardedGroup]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change Int.tdiv (sm.val : Int) 1 = (sm.val : Int); simp
  have e1 : stepStmt (.assign .int [] "vt_helper_7"
      (.add .int .nil
        (.tritonMod .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))
        (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat 1).castNatToInt))) t0 = some t1 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, ev_tritonMod_int', evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hv5,
      evalOp_mul, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hv4]
    simp only [ev_guardedGroup, ev_castNatToInt, evalOp_constNat, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change Int.tmod (sm.val : Int) 1 + (ch.val : Int) * 1 = (ch.val : Int); simp
  have e2 : stepStmt (.assign .int [] "pid_m" (.ref .int [] "vt_helper_6")) t1 = some t2 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e3 : stepStmt (.assign .int [] "pid_n" (.ref .int [] "vt_helper_7")) t2 = some t3 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have e4 : stepStmt (.assign .int [] "group_id" (.ref .int [] "vt_helper_4")) t3 = some t4 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hv4]
  have hnbn4 : t4.regs .int [] "num_block_n" = some (Tile.scalar (chunkCount cfg.twoChunks : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hnbn.1]
  have e5 : stepStmt (.assign .int [] "tiles_n_this_group"
      ((Op.lt .int .nil (Op.constNat 1).castNatToInt
        (.sub .int .nil (.ref .int [] "num_block_n")
          (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))).where
        (Op.constNat 1).castNatToInt
        (.sub .int .nil (.ref .int [] "num_block_n")
          (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt)))) t4 = some t5 := by
    apply stepStmt_assign_eq_some
    rw [ev_where_int, ev_lt, evalOp_sub, evalOp_ref, hnbn4,
      evalOp_mul, evalOp_ref, BlockState.setReg_same]
    simp only [ev_castNatToInt, evalOp_constNat, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change (if decide ((1 : Int) < (chunkCount cfg.twoChunks : Int) - (ch.val : Int) * 1) then
      (1 : Int) else (chunkCount cfg.twoChunks : Int) - (ch.val : Int) * 1) = (1 : Int)
    have hch := ch.isLt
    have hch_le : ch.val + 1 ≤ chunkCount cfg.twoChunks := hch
    have hch_ge : (1 : Int) ≤ (chunkCount cfg.twoChunks : Int) - (ch.val : Int) * 1 := by omega
    by_cases hlt : (1 : Int) < (chunkCount cfg.twoChunks : Int) - (ch.val : Int) * 1
    · rw [if_pos (by simp only [decide_eq_true_eq]; omega)]
    · rw [if_neg (by simp only [decide_eq_true_eq]; omega)]; omega
  refine ⟨t5, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · unfold persistSwizzle2Stmts
    rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts_cons_some e2,
        stepStmts_cons_some e3, stepStmts_cons_some e4, stepStmts_cons_some e5, stepStmts.nil]
  · refine ⟨
      hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
        (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hM))))),
      hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
        (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hnbm))))),
      hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide)
        (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hnbn))))),
      hasReg_setReg_same ..,
      hasReg_setReg_ne (by decide) (hasReg_setReg_same ..)⟩
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  · unfold persistSwizzle2Stmts
    rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1, stmtsFoot_cons_some e2,
        stmtsFoot_cons_some e3, stmtsFoot_cons_some e4, stmtsFoot_cons_some e5]
    simp [Foot.seq, stmtFoot, stmtsFoot, opReads, opReads_castNatToInt,
      guardedInt, Op.tritonDiv, Op.truncDiv, Op.tritonMod, Op.truncMod]

private theorem persistPreLoop_run (cfg : PersistConfig) (ch : Fin (chunkCount cfg.twoChunks)) (sm : Fin 2)
    (s0 : BlockState)
    (hg : PersistLoopGuard cfg ch.val s0)
    (hpm : s0.regs .int [] "pid_m" = some (Tile.scalar (sm.val : Int)))
    (hpn : s0.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)))
    (gatherRow : Fin 2) (hgath : pI32MemVal s0 "gather_index_ptr" sm.val = (gatherRow.val : Int))
    (expertId : Nat) (hexp : pI32MemVal s0 "expert_index_ptr" sm.val = (expertId : Int)) :
    ∃ s1 : BlockState,
      stepStmts (persistPreLoopStmts cfg) s0 = some s1 ∧
      s1.mem = s0.mem ∧ s1.pids = s0.pids ∧ s1.undef = s0.undef ∧ s1.numPids = s0.numPids ∧
      PersistLoopGuard cfg ch.val s1 ∧
      s1.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) ∧
      s1.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (gatherRow.val : Int)) ∧
      s1.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ ∧
      s1.regs .int [] "offs_be" = some (Tile.scalar (expertId : Int)) ∧
      s1.regs .real [1, cfg.P] "accumulator" = some ⟨fun _ => some (0 : ℝ)⟩ ∧
      (stmtsFoot (persistPreLoopStmts cfg) s0).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtsFoot (persistPreLoopStmts cfg) s0).2 = ∅ := by
  let vOffM : Tile .int [1] := Tile.vec fun _ => (sm.val : Int)
  let t0 := s0.setReg "offs_m" .int [1] vOffM
  let vGath : Tile .int [1] := Tile.vec fun _ => (gatherRow.val : Int)
  let t1 := t0.setReg "offs_gather_a" .int [1] vGath
  let vTM : Tile .bool [1] := ⟨fun _ => Bool.true⟩
  let t2 := t1.setReg "token_mask" .bool [1] vTM
  let t3 := t2.setReg "offs_be" .int [] (Tile.scalar (expertId : Int))
  let vAcc0 : Tile .real [1, cfg.P] := ⟨fun _ => some (0 : ℝ)⟩
  let t4 := t3.setReg "accumulator" .real [1, cfg.P] vAcc0
  have e0 : stepStmt (.assign .int [1] "offs_m"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_m") (Op.constNat 1).castNatToInt)
        (Op.arange 1).castNatToInt)) s0 = some t0 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, evalOp_mul, evalOp_ref, hpm, ev_castNatToInt, evalOp_constNat,
      ev_castNatToInt, evalOp_arange]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hi : i.val = 0 := by omega
    change (sm.val : Int) * 1 + (i.val : Int) = (sm.val : Int); omega
  have e1 : stepStmt (.assign .int [1] "offs_gather_a"
      (.load .int (.region (Region.cast ("gather_index_ptr" : RegionName)) (Op.ref .int [1] "offs_m").castIntToNat)
        (.maskOther (.lt .int .scalarR (.ref .int [1] "offs_m") (.ref .int [] "M"))
          ((Op.constInt 0).broadcast [1])))) t0 = some t1 := by
    apply stepStmt_assign_eq_some
    rw [ev_load_int_region_other, ev_castIntToNat, evalOp_ref, BlockState.setReg_same,
      ev_lt, evalOp_ref, BlockState.setReg_same, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hg.1.1,
      ev_broadcast_int, ev_constInt]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hsm : (sm.val : Int) < 2 := by omega
    change (if decide ((sm.val : Int) < 2) then
      t0.readMemValue .int "gather_index_ptr" (sm.val : Int).toNat else 0) = (gatherRow.val : Int)
    simp only [hsm, decide_true, ↓reduceIte, Int.toNat_natCast]
    exact hgath
  have e2 : stepStmt (.assign .bool [1] "token_mask"
      (.lt .int .scalarR (.ref .int [1] "offs_gather_a") (.ref .int [] "M"))) t1 = some t2 := by
    apply stepStmt_assign_eq_some
    rw [ev_lt, evalOp_ref, BlockState.setReg_same, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hg.1.1]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hgr : (gatherRow.val : Int) < 2 := by omega
    change decide ((gatherRow.val : Int) < 2) = Bool.true
    simp [hgr]
  have e3 : stepStmt (.assign .int [] "offs_be"
      (.load .int (.region (Region.cast ("expert_index_ptr" : RegionName)) (Op.ref .int [] "pid_m").castIntToNat) .none))
      t2 = some t3 := by
    apply stepStmt_assign_eq_some
    rw [evalOp, ev_castIntToNat, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hpm]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change t2.readMemValue .int "expert_index_ptr" (sm.val : Int).toNat = (expertId : Int)
    simp only [Int.toNat_natCast]
    exact hexp
  have e4 : stepStmt (.assign .real [1, cfg.P] "accumulator" (.full [1, cfg.P] (.const 0))) t3 = some t4 := by
    apply stepStmt_assign_eq_some
    rw [evalOp.eq_def]; simp only [evalOp.eq_def, Option.bind_some]; rfl
  have hg4 : PersistLoopGuard cfg ch.val t4 := by
    have pres : ∀ {nm dt sh v} (h : HasReg s0 nm dt sh v),
        nm ≠ "offs_m" → nm ≠ "offs_gather_a" → nm ≠ "token_mask" → nm ≠ "offs_be" → nm ≠ "accumulator" →
        HasReg t4 nm dt sh v := fun h h1 h2 h3 h4 h5 =>
      hasReg_setReg_ne h5 (hasReg_setReg_ne h4 (hasReg_setReg_ne h3 (hasReg_setReg_ne h2 (hasReg_setReg_ne h1 h))))
    exact ⟨pres hg.1 (by decide) (by decide) (by decide) (by decide) (by decide),
           pres hg.2.1 (by decide) (by decide) (by decide) (by decide) (by decide),
           pres hg.2.2.1 (by decide) (by decide) (by decide) (by decide) (by decide),
           pres hg.2.2.2.1 (by decide) (by decide) (by decide) (by decide) (by decide),
           pres hg.2.2.2.2 (by decide) (by decide) (by decide) (by decide) (by decide)⟩
  refine ⟨t4, ?_, rfl, rfl, rfl, rfl, hg4, ?_, ?_, ?_, ?_, BlockState.setReg_same .., ?_, ?_⟩
  · unfold persistPreLoopStmts
    rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts_cons_some e2,
        stepStmts_cons_some e3, stepStmts_cons_some e4, stepStmts.nil]
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hpn]
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  · unfold persistPreLoopStmts
    rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1, stmtsFoot_cons_some e2,
        stmtsFoot_cons_some e3, stmtsFoot_cons_some e4]
    intro c hc
    simp only [Foot.seq, stmtFoot, stmtsFoot, opReads, opReads_castNatToInt, opReads_castIntToNat,
      opReads_broadcast_int, memReads, maskReads, accessCells, Region.cast,
      Set.union_empty, Set.empty_union, Set.mem_union, Set.mem_empty_iff_false, or_false,
      false_or, Set.mem_setOf_eq] at hc
    rcases hc with ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
    · exact Or.inr (Or.inl rfl)
    · exact Or.inr (Or.inr (Or.inl rfl))
  · unfold persistPreLoopStmts
    rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1, stmtsFoot_cons_some e2,
        stmtsFoot_cons_some e3, stmtsFoot_cons_some e4]
    simp [Foot.seq, stmtFoot, stmtsFoot]

private theorem persistSuffix_run (cfg : PersistConfig) (ch : Fin (chunkCount cfg.twoChunks))
    (gatherRow : Fin 2) (expertId : Nat) (s0 : BlockState)
    (hg : PersistLoopGuard cfg ch.val s0)
    (hpn : s0.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)))
    (hga : s0.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (gatherRow.val : Int)))
    (htm : s0.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩)
    (acc : Tile .real [1, cfg.P])
    (haccR : s0.regs .real [1, cfg.P] "accumulator" = some acc)
    (hacc : ∀ j : Fin cfg.P,
      acc.data (⟨0, by decide⟩, j, PUnit.unit) =
        some (exactPersistGemmSum s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))) :
    ∃ s1 : BlockState,
      stepStmts (persistSuffixStmts cfg) s0 = some s1 ∧
      s1.pids = s0.pids ∧ s1.undef = s0.undef ∧ s1.numPids = s0.numPids ∧
      PersistLoopGuard cfg ch.val s1 ∧
      HasReg s1 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val)) ∧
      HasReg s1 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ j : Fin cfg.P,
        s1.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (ch.val * cfg.P + j.val)) =
          .of .bf16 (some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val)))) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))) →
        s1.mem reg off = s0.mem reg off) ∧
      (stmtsFoot (persistSuffixStmts cfg) s0).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtsFoot (persistSuffixStmts cfg) s0).2 =
        {c : BlockCell | ∃ j : Fin cfg.P,
          c = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))} := by
  -- [0] if A_scale_ptr:
  have hIf : ∃ (u1 : BlockState) (accS : Tile .real [1, cfg.P]),
      stepStmt (persistSuffixStmts cfg)[0]! s0 = some u1 ∧
      u1.mem = s0.mem ∧ u1.pids = s0.pids ∧ u1.undef = s0.undef ∧ u1.numPids = s0.numPids ∧
      PersistLoopGuard cfg ch.val u1 ∧
      u1.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) ∧
      u1.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (gatherRow.val : Int)) ∧
      u1.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ ∧
      u1.regs .real [1, cfg.P] "accumulator" = some accS ∧
      (∀ j : Fin cfg.P,
        accS.data (⟨0, by decide⟩, j, PUnit.unit) =
          some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))) ∧
      (stmtFoot (persistSuffixStmts cfg)[0]! s0).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtFoot (persistSuffixStmts cfg)[0]! s0).2 = ∅ := by
    by_cases hsc : cfg.hasScale = Bool.true
    · let scTile : Tile .real [1, 1] := ⟨fun _ => some (pFp32MemVal s0 "A_scale_ptr" gatherRow.val)⟩
      let u0a := s0.setReg "scale" .real [1, 1] scTile
      let accS : Tile .real [1, cfg.P] :=
        ⟨fun ⟨_, j, _⟩ => some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))⟩
      let u0b := u0a.setReg "accumulator" .real [1, cfg.P] accS
      have hscLoad : stepStmt (.assign .real [1, 1] "scale"
          (.load ComputeDType.fp32.eraseDType
            (.region ("A_scale_ptr" : RegionName)
              (Op.expandDim ⟨1, by decide⟩ (.ref .int [1] "offs_gather_a")).castIntToNat)
            (.maskOther
              (Op.expandDim ⟨1, by decide⟩ (.ref .bool [1] "token_mask"))
              ((Op.const 0.0).broadcast [1, 1])))) s0 = some u0a := by
        apply stepStmt_assign_eq_some
        dsimp only [ComputeDType.eraseDType]
        have hscOff : evalOp (Op.expandDim ⟨1, by decide⟩ (.ref .int [1] "offs_gather_a")).castIntToNat s0 =
            some ⟨fun _ => gatherRow.val⟩ := by
          rw [ev_castIntToNat, evalOp_expandDim, evalOp_ref, hga]
          simp only [Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro _; simp [Tile.expandDim, Tile.vec]
        have hscMask : evalOp (Op.expandDim ⟨1, by decide⟩ (.ref .bool [1] "token_mask")) s0 =
            some ⟨fun _ => Bool.true⟩ := by
          rw [evalOp_expandDim, evalOp_ref, htm]
          simp only [Option.bind_eq_bind, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro _; simp [Tile.expandDim]
        have hscOther : evalOp ((Op.const 0.0).broadcast [1, 1]) s0 =
            some ⟨fun _ => some (0.0 : ℝ)⟩ := by
          rw [evalOp.eq_def]; dsimp only; rw [evalOp.eq_def]; rfl
        rw [ev_load_real_region_other]
        erw [hscOff, hscMask, hscOther]
        simp only [Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨_, _, ⟨⟩⟩
        change (if Bool.true then s0.readMemValue .real "A_scale_ptr" gatherRow.val else some 0.0) =
          some (pFp32MemVal s0 "A_scale_ptr" gatherRow.val)
        simp only [↓reduceIte, pReadMemValue_real]
      have hscMul : stepStmt (.assign .real [1, cfg.P] "accumulator"
          (.mul .real Broadcast.nil.consR.consSame
            (.ref .real [1, cfg.P] "accumulator") (.ref .real [1, 1] "scale"))) u0a = some u0b := by
        apply stepStmt_assign_eq_some
        rw [evalOp_mul, evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), haccR,
          evalOp_ref, BlockState.setReg_same]
        simp only [Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨i, j, ⟨⟩⟩
        have hi : i = ⟨0, by decide⟩ := Subsingleton.elim i _
        subst hi
        show WithBot.realMul (acc.data (⟨0, by decide⟩, j, PUnit.unit))
          (some (pFp32MemVal s0 "A_scale_ptr" gatherRow.val)) =
          some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))
        rw [hacc j]; simp [scaledExactPersistGemmVal, hsc, WithBot.realMul]
      refine ⟨u0b, accS, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, BlockState.setReg_same .., fun _ => rfl, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) s0 = some u0b
        simp only [stepStmt, ev_constBool, hsc, Bind.bind, Option.bind, Tile.scalar, ↓reduceIte]
        rw [stepStmts_cons_some hscLoad, stepStmts_cons_some hscMul, stepStmts.nil]
      · exact ⟨hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.1),
               hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.1),
               hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.1),
               hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.2.1),
               hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.2.2)⟩
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hpn]
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hga]
      · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), htm]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) s0).1 ⊆ _
        simp only [stmtFoot, ev_constBool, hsc, Tile.scalar, ↓reduceIte, opReads, Set.empty_union]
        rw [stmtsFoot_cons_some hscLoad, stmtsFoot_cons_some hscMul]
        have hrOff : opReads (Op.expandDim ⟨1, by decide⟩ (.ref .int [1] "offs_gather_a")).castIntToNat s0 = ∅ := by
          rw [opReads_castIntToNat, opReads_expandDim, opReads]
        have hrMask : opReads (Op.expandDim ⟨1, by decide⟩ (.ref .bool [1] "token_mask")) s0 = ∅ := by
          rw [opReads_expandDim, opReads]
        have hrOther : opReads ((Op.const 0.0).broadcast [1, 1]) s0 = ∅ := by
          rw [opReads.eq_def]; dsimp only; rw [opReads.eq_def]
        intro c hc
        simp only [Foot.seq, stmtFoot, stmtsFoot, ComputeDType.eraseDType, opReads, memReads, maskReads, accessCells,
          hrOther] at hc
        repeat erw [opReads_castIntToNat] at hc
        repeat erw [opReads_expandDim] at hc
        simp only [opReads, Set.union_empty, Set.empty_union, Set.mem_union, Set.mem_empty_iff_false,
          or_false, false_or, Set.mem_setOf_eq] at hc
        rcases hc with ⟨_, _, _, _, rfl⟩
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) s0).2 = ∅
        simp only [stmtFoot, ev_constBool, hsc, Tile.scalar, ↓reduceIte]
        rw [stmtsFoot_cons_some hscLoad, stmtsFoot_cons_some hscMul]
        simp [Foot.seq, stmtFoot, stmtsFoot]
    · have hscF : cfg.hasScale = Bool.false := by cases h : cfg.hasScale <;> simp_all
      refine ⟨s0, acc, ?_, rfl, rfl, rfl, rfl, hg, hpn, hga, htm, haccR, ?_, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) s0 = some s0
        simp only [stepStmt, ev_constBool, hscF, Bind.bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte]
      · intro j; rw [hacc j]; simp [scaledExactPersistGemmVal, hscF]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) s0).1 ⊆ _
        simp only [stmtFoot, ev_constBool, hscF, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
          Foot.seq, opReads, Set.empty_union, Set.empty_subset]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) s0).2 = ∅
        simp only [stmtFoot, ev_constBool, hscF, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
          Foot.seq, Set.empty_union]
  obtain ⟨u1, accS, f0, hu1_mem, hu1_pids, hu1_undef, hu1_np, hu1_g, hu1_pn, hu1_ga, hu1_tm,
    hu1_acc, haccS, hf0_r, hf0_w⟩ := hIf
  -- [1] accumulator = accumulator.to(bf16)
  let accBf16 : Tile .bf16 [1, cfg.P] :=
    ⟨fun ⟨_, j, _⟩ => some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))⟩
  let u2 := u1.setReg "accumulator" .bf16 [1, cfg.P] accBf16
  have f1 : stepStmt (persistSuffixStmts cfg)[1]! u1 = some u2 := by
    apply stepStmt_assign_eq_some
    rw [show @evalOp .bf16 [1, cfg.P] _ u1 = @evalOp FloatDType.bf16.toTileDType [1, cfg.P] _ u1 from rfl,
      evalOp_castFloat .real .bf16, ev_withPrecision, evalOp_ref, hu1_acc]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, j, ⟨⟩⟩
    have hi : i = ⟨0, by decide⟩ := Subsingleton.elim i _
    subst hi
    show FloatDType.cast .real .bf16 (accS.data (⟨0, by decide⟩, j, PUnit.unit)) =
      some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))
    rw [haccS j]; rfl
  -- [2] offs_cn
  let vOffCN : Tile .int [cfg.P] := Tile.vec fun j => ((ch.val * cfg.P + j.val : Nat) : Int)
  let u3 := u2.setReg "offs_cn" .int [cfg.P] vOffCN
  have f2 : stepStmt (persistSuffixStmts cfg)[2]! u2 = some u3 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, evalOp_mul, evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hu1_pn,
      ev_castNatToInt, evalOp_constNat, ev_castNatToInt, evalOp_arange]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨j, ⟨⟩⟩
    change (ch.val : Int) * (cfg.P : Int) + (j.val : Int) = ((ch.val * cfg.P + j.val : Nat) : Int)
    omega
  -- [3] c_ptrs
  let vCP : Tile .ptr [1, cfg.P] :=
    ⟨fun ⟨_, j, _⟩ => (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))⟩
  let u4 := u3.setReg "c_ptrs" .ptr [1, cfg.P] vCP
  have f3 : stepStmt (persistSuffixStmts cfg)[3]! u3 = some u4 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
      ev_expand_col, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hu1_ga, ev_constInt,
      evalOp_mul, ev_expand_row, evalOp_ref, BlockState.setReg_same, ev_constInt]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨_, j, ⟨⟩⟩
    show (("grouped_gemm_out_ptr" : RegionName),
        0 + ((gatherRow.val : Int) * (cfg.N : Int) + ((ch.val * cfg.P + j.val : Nat) : Int) * 1).toNat) =
      (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))
    congr 1; omega
  -- [4] c_mask
  let vCM : Tile .bool [1, cfg.P] := ⟨fun _ => Bool.true⟩
  let u5 := u4.setReg "c_mask" .bool [1, cfg.P] vCM
  have f4 : stepStmt (persistSuffixStmts cfg)[4]! u4 = some u5 := by
    apply stepStmt_assign_eq_some
    rw [ev_boolAnd, ev_expand_col, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hu1_tm,
      ev_lt, ev_expand_row, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same, ev_constInt]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨_, j, ⟨⟩⟩
    have hlt : ch.val * cfg.P + j.val < cfg.N := by
      have hj := j.isLt; have hch := ch.isLt
      calc ch.val * cfg.P + j.val < ch.val * cfg.P + cfg.P := Nat.add_lt_add_left hj _
      _ = (ch.val + 1) * cfg.P := by ring
      _ ≤ chunkCount cfg.twoChunks * cfg.P := Nat.mul_le_mul_right cfg.P hch
    have hltI : (ch.val : Int) * (cfg.P : Int) + (j.val : Int) < (cfg.N : Int) := by exact_mod_cast hlt
    change (Bool.true && decide (((ch.val * cfg.P + j.val : Nat) : Int) < (cfg.N : Int))) = Bool.true
    simp only [Bool.true_and, decide_eq_true_eq]; omega
  -- [5] store c_ptrs, accumulator, mask=c_mask
  have hu5_cp : u5.regs .ptr [1, cfg.P] "c_ptrs" = some vCP := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  have hu5_cm : u5.regs .bool [1, cfg.P] "c_mask" = some vCM := BlockState.setReg_same ..
  have hu5_acc : u5.regs .bf16 [1, cfg.P] "accumulator" = some accBf16 := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
  let storeStep : BlockState → TileIndex [1, cfg.P] → BlockState := fun accSt idx =>
    if vCM.data idx then
      accSt.writeMemTyped .bf16 (vCP.data idx).1 (vCP.data idx).2 (accBf16.data idx)
    else accSt
  let u6 := (TileShape.allIndices [1, cfg.P]).foldl storeStep u5
  have f5 : stepStmt (persistSuffixStmts cfg)[5]! u5 = some u6 := by
    show stepStmt (.store .bf16 [1, cfg.P] (.ptr (.ref .ptr [1, cfg.P] "c_ptrs"))
      (.ref .bf16 [1, cfg.P] "accumulator") (.mask (.ref .bool [1, cfg.P] "c_mask"))) u5 = some u6
    simp only [stepStmt, evalOp_ref, hu5_acc, hu5_cp, hu5_cm, Option.bind_eq_bind, Option.bind_some]; rfl
  have hu6_meta := foldl_bf16_meta storeStep "grouped_gemm_out_ptr"
    (fun idx => gatherRow.val * cfg.N + (ch.val * cfg.P + idx.2.1.val))
    (fun idx => accBf16.data idx) (fun idx => vCM.data idx) (fun _ _ => rfl)
    (TileShape.allIndices [1, cfg.P]) u5
  have hu5_g : PersistLoopGuard cfg ch.val u5 := by
    have pres : ∀ {nm dt sh v} (h : HasReg u1 nm dt sh v),
        nm ≠ "accumulator" → nm ≠ "offs_cn" → nm ≠ "c_ptrs" → nm ≠ "c_mask" →
        HasReg u5 nm dt sh v := fun h h1 h2 h3 h4 =>
      hasReg_setReg_ne h4 (hasReg_setReg_ne h3 (hasReg_setReg_ne h2 (hasReg_setReg_ne h1 h)))
    exact ⟨pres hu1_g.1 (by decide) (by decide) (by decide) (by decide),
           pres hu1_g.2.1 (by decide) (by decide) (by decide) (by decide),
           pres hu1_g.2.2.1 (by decide) (by decide) (by decide) (by decide),
           pres hu1_g.2.2.2.1 (by decide) (by decide) (by decide) (by decide),
           pres hu1_g.2.2.2.2 (by decide) (by decide) (by decide) (by decide)⟩
  have hu6_g : PersistLoopGuard cfg ch.val u6 := by
    have hr : u6.regs = u5.regs := hu6_meta.1
    rcases hu5_g with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩, ⟨h4a, h4b⟩, ⟨h5a, h5b⟩⟩
    exact ⟨⟨hr ▸ h1a, fun dt sh hne => hr ▸ h1b dt sh hne⟩,
           ⟨hr ▸ h2a, fun dt sh hne => hr ▸ h2b dt sh hne⟩,
           ⟨hr ▸ h3a, fun dt sh hne => hr ▸ h3b dt sh hne⟩,
           ⟨hr ▸ h4a, fun dt sh hne => hr ▸ h4b dt sh hne⟩,
           ⟨hr ▸ h5a, fun dt sh hne => hr ▸ h5b dt sh hne⟩⟩
  -- [6] site0_arg0 and [7] site0_arg1
  let u7 := u6.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val))
  let u8 := u7.setReg "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))
  have f6 : stepStmt (persistSuffixStmts cfg)[6]! u6 = some u7 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_ref, hu6_g.2.2.2.2.1]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show (("gemm_counter" : RegionName), 0 + (ch.val : Int).toNat) = (("gemm_counter" : RegionName), ch.val)
    simp
  have f7 : stepStmt (persistSuffixStmts cfg)[7]! u7 = some u8 := by
    apply stepStmt_assign_eq_some; rw [ev_constInt]
  have hsuf_eq : persistSuffixStmts cfg =
      [(persistSuffixStmts cfg)[0]!, (persistSuffixStmts cfg)[1]!, (persistSuffixStmts cfg)[2]!,
       (persistSuffixStmts cfg)[3]!, (persistSuffixStmts cfg)[4]!, (persistSuffixStmts cfg)[5]!,
       (persistSuffixStmts cfg)[6]!, (persistSuffixStmts cfg)[7]!] := rfl
  have hf5_foot : stmtFoot (persistSuffixStmts cfg)[5]! u5 =
      (∅, {c : BlockCell | ∃ j : Fin cfg.P,
        c = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))}) := by
    apply Prod.ext
    · ext x; simp [persistSuffixStmts, stmtFoot, opReads, memReads, maskReads]
    · ext x
      simp only [persistSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.getD_some, stmtFoot, accessCells, MaskOpt.Active, evalOp_ref,
        hu5_cp, hu5_cm, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq]
      constructor
      · rintro ⟨⟨_, j, ⟨⟩⟩, _, rfl⟩; exact ⟨j, rfl⟩
      · rintro ⟨j, rfl⟩; exact ⟨(⟨0, by decide⟩, j, PUnit.unit), rfl, rfl⟩
  refine ⟨u8, ?_, by rw [setReg_pids, setReg_pids, hu6_meta.2.1]; exact hu1_pids,
    by rw [setReg_undef, setReg_undef, hu6_meta.2.2.1]; exact hu1_undef,
    by rw [setReg_numPids, setReg_numPids, hu6_meta.2.2.2]; exact hu1_np,
    ⟨hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hu6_g.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hu6_g.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hu6_g.2.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hu6_g.2.2.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hu6_g.2.2.2.2)⟩,
    hasReg_setReg_ne (by decide) (hasReg_setReg_same ..),
    hasReg_setReg_same .., ?_, ?_, ?_, ?_⟩
  · rw [hsuf_eq, stepStmts_cons_some f0, stepStmts_cons_some f1, stepStmts_cons_some f2,
        stepStmts_cons_some f3, stepStmts_cons_some f4, stepStmts_cons_some f5,
        stepStmts_cons_some f6, stepStmts_cons_some f7, stepStmts.nil]
  · intro j
    rw [setReg_mem, setReg_mem]
    have hinj : ∀ x y : TileIndex [1, cfg.P],
        gatherRow.val * cfg.N + (ch.val * cfg.P + x.2.1.val) =
        gatherRow.val * cfg.N + (ch.val * cfg.P + y.2.1.val) → x = y := by
      rintro ⟨ix, jx, ⟨⟩⟩ ⟨iy, jy, ⟨⟩⟩ h
      dsimp only at h
      have hi : ix = iy := Subsingleton.elim ix iy
      have hj : jx = jy := Fin.ext (by omega)
      subst hi; subst hj; rfl
    have hnd : (TileShape.allIndices [1, cfg.P]).Nodup := TileShape.allIndices_nodup [1, cfg.P]
    have hmem : (⟨0, by decide⟩, j, PUnit.unit) ∈ TileShape.allIndices [1, cfg.P] :=
      TileShape.mem_allIndices _ _
    exact foldl_bf16_at storeStep "grouped_gemm_out_ptr"
      (fun idx => gatherRow.val * cfg.N + (ch.val * cfg.P + idx.2.1.val))
      (fun idx => scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + idx.2.1.val))
      (fun idx => vCM.data idx) (fun _ _ => rfl) hinj
      (TileShape.allIndices [1, cfg.P]) u5 (⟨0, by decide⟩, j, PUnit.unit) hnd hmem rfl
  · intro reg off hne
    rw [setReg_mem, setReg_mem]
    have hfr := foldl_bf16_frame storeStep "grouped_gemm_out_ptr"
      (fun idx => gatherRow.val * cfg.N + (ch.val * cfg.P + idx.2.1.val))
      (fun idx => accBf16.data idx) (fun idx => vCM.data idx) (fun _ _ => rfl)
      reg off (TileShape.allIndices [1, cfg.P]) u5 (fun idx _ _ => hne idx.2.1)
    exact hfr.trans (congrFun (congrFun hu1_mem reg) off)
  · rw [hsuf_eq, stmtsFoot_cons_some f0, stmtsFoot_cons_some f1, stmtsFoot_cons_some f2,
        stmtsFoot_cons_some f3, stmtsFoot_cons_some f4, stmtsFoot_cons_some f5,
        stmtsFoot_cons_some f6, stmtsFoot_cons_some f7, hf5_foot]
    have hf17 : (stmtFoot (persistSuffixStmts cfg)[1]! u1).1 = ∅ ∧
        (stmtFoot (persistSuffixStmts cfg)[2]! u2).1 = ∅ ∧
        (stmtFoot (persistSuffixStmts cfg)[3]! u3).1 = ∅ ∧
        (stmtFoot (persistSuffixStmts cfg)[4]! u4).1 = ∅ ∧
        (stmtFoot (persistSuffixStmts cfg)[6]! u6).1 = ∅ ∧
        (stmtFoot (persistSuffixStmts cfg)[7]! u7).1 = ∅ := by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        (simp only [persistSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ,
          List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads, opReads_castNatToInt,
          opReads_castIntToNat, opReads_castFloat_bf16, opReads_withPrecision];
         repeat erw [opReads_expandDim];
         try simp [opReads])
    intro c hc
    simp only [Foot.seq, hf17.1, hf17.2.1, hf17.2.2.1, hf17.2.2.2.1, hf17.2.2.2.2.1, hf17.2.2.2.2.2,
      stmtsFoot, Set.union_empty, Set.empty_union] at hc
    exact hf0_r hc
  · rw [hsuf_eq, stmtsFoot_cons_some f0, stmtsFoot_cons_some f1, stmtsFoot_cons_some f2,
        stmtsFoot_cons_some f3, stmtsFoot_cons_some f4, stmtsFoot_cons_some f5,
        stmtsFoot_cons_some f6, stmtsFoot_cons_some f7, hf5_foot]
    simp only [Foot.seq, hf0_w, Set.empty_union]
    simp [persistSuffixStmts, stmtFoot, stmtsFoot]

/-- Full per-tile execution & footprint theorem for `persistMainStmts cfg` on chunk `ch` and SM `sm`.
Valid for **arbitrary `cfg.K`** (no `BK ∣ K` divisibility hypothesis!) thanks to `other=0.0`. -/
theorem persistMain_run (cfg : PersistConfig) (ch : Fin (chunkCount cfg.twoChunks)) (sm : Fin 2)
    (s0 : BlockState)
    (hpid : s0.regs .int [] "pid" = some (Tile.scalar ((2 * ch.val + sm.val : Nat) : Int)))
    (hM : HasReg s0 "M" .int [] (Tile.scalar (2 : Int)))
    (hnbm : HasReg s0 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : HasReg s0 "num_block_n" .int [] (Tile.scalar (chunkCount cfg.twoChunks : Int)))
    (gatherRow : Fin 2) (hgath : pI32MemVal s0 "gather_index_ptr" sm.val = (gatherRow.val : Int))
    (expertId : Nat) (hexp : pI32MemVal s0 "expert_index_ptr" sm.val = (expertId : Int)) :
    ∃ s1 : BlockState,
      stepStmts (persistMainStmts cfg) s0 = some s1 ∧
      s1.pids = s0.pids ∧ s1.undef = s0.undef ∧ s1.numPids = s0.numPids ∧
      PersistLoopGuard cfg ch.val s1 ∧
      HasReg s1 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val)) ∧
      HasReg s1 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ j : Fin cfg.P,
        s1.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (ch.val * cfg.P + j.val)) =
          .of .bf16 (some (scaledExactPersistGemmVal s0 cfg gatherRow.val expertId (ch.val * cfg.P + j.val)))) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))) →
        s1.mem reg off = s0.mem reg off) ∧
      (stmtsFoot (persistMainStmts cfg) s0).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtsFoot (persistMainStmts cfg) s0).2 =
        {c : BlockCell | ∃ j : Fin cfg.P,
          c = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))} := by
  obtain ⟨s1, hs1, h1m, h1p, h1u, h1n, h1M, h1nbm, h1nbn, hv4, hv5, hf1⟩ :=
    persistSwizzle1_run cfg ch sm s0 hpid hM hnbm hnbn
  obtain ⟨s2, hs2, h2m, h2p, h2u, h2n, h2g, h2pm, h2pn, hf2⟩ :=
    persistSwizzle2_run cfg ch sm s1 h1M h1nbm h1nbn hv4 hv5
  have hg2 : pI32MemVal s2 "gather_index_ptr" sm.val = (gatherRow.val : Int) := by
    have : s2.mem = s0.mem := h2m.trans h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]
    exact hgath
  have he2 : pI32MemVal s2 "expert_index_ptr" sm.val = (expertId : Int) := by
    have : s2.mem = s0.mem := h2m.trans h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]
    exact hexp
  obtain ⟨s3, hs3, h3m, h3p, h3u, h3n, h3g, h3pn, h3ga, h3tm, h3be, h3acc0, hf3r, hf3w⟩ :=
    persistPreLoop_run cfg ch sm s2 h2g h2pm h2pn gatherRow hg2 expertId he2
  obtain ⟨s4, hs4, h4m, h4p, h4u, h4n, h4fr, acc, h4accR, h4acc⟩ :=
    pKLoop_run cfg gatherRow.val expertId ch.val s3 h3ga h3tm h3pn h3be h3acc0
  have h4g : PersistLoopGuard cfg ch.val s4 := by
    have pres : ∀ {nm dt sh v} (h : HasReg s3 nm dt sh v), nm ∉ pKLoopRegs → HasReg s4 nm dt sh v :=
      fun {nm dt sh _} h hnm => ⟨(h4fr dt sh nm hnm).trans h.1, fun dt' sh' hne => (h4fr dt' sh' nm hnm).trans (h.2 dt' sh' hne)⟩
    exact ⟨pres h3g.1 (by simp [pKLoopRegs]), pres h3g.2.1 (by simp [pKLoopRegs]),
           pres h3g.2.2.1 (by simp [pKLoopRegs]), pres h3g.2.2.2.1 (by simp [pKLoopRegs]),
           pres h3g.2.2.2.2 (by simp [pKLoopRegs])⟩
  have h4pn : s4.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) :=
    (h4fr .int [] "pid_n" (by simp [pKLoopRegs])).trans h3pn
  have h4ga : s4.regs .int [1] "offs_gather_a" = some (Tile.vec fun _ => (gatherRow.val : Int)) :=
    (h4fr .int [1] "offs_gather_a" (by simp [pKLoopRegs])).trans h3ga
  have h4tm : s4.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ :=
    (h4fr .bool [1] "token_mask" (by simp [pKLoopRegs])).trans h3tm
  have h4acc' : ∀ j : Fin cfg.P,
      acc.data (⟨0, by decide⟩, j, PUnit.unit) =
        some (exactPersistGemmSum s4 cfg gatherRow.val expertId (ch.val * cfg.P + j.val)) := by
    intro j; rw [h4acc j]; unfold exactPersistGemmSum
    simp only [pBf16MemVal_congr h4m]
  obtain ⟨s5, hs5, h5p, h5u, h5n, h5g, h5a0, h5a1, h5out, h5frame, hf5r, hf5w⟩ :=
    persistSuffix_run cfg ch gatherRow expertId s4 h4g h4pn h4ga h4tm acc h4accR h4acc'
  have hm40 : s4.mem = s0.mem := h4m.trans (h3m.trans (h2m.trans h1m))
  have hprefStep : stepStmts (persistSwizzle1Stmts ++ persistSwizzle2Stmts ++ persistPreLoopStmts cfg) s0 = some s3 := by
    rw [stepStmts_append_some (by rw [stepStmts_append_some hs1, hs2]), hs3]
  have hKfoot : (stmtFoot (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) s3).1 ⊆
      pKLoopFootReads ∧
      (stmtFoot (pKLoopStmt cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) s3).2 = ∅ := by
    have hbody : ∀ t, (stmtsFoot (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) t).1 ⊆
        pKLoopFootReads ∧
        (stmtsFoot (pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn) t).2 = ∅ := by
      intro t
      let B := pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn
      have hB : B = B[0]! :: B[1]! :: B[2]! :: B[3]! :: B.drop 4 := rfl
      have hRest : ∀ u, PKLoopPtrInv cfg.P cfg.BK u →
          (stmtsFoot (B.drop 4) u).1 ⊆ pKLoopFootReads ∧ (stmtsFoot (B.drop 4) u).2 = ∅ := by
        intro u hu
        have hinv := stmtsFoot_inv (Q := pKLoopFootReads) (I := PKLoopPtrInv cfg.P cfg.BK) (B.drop 4) ?_ u hu
        · exact ⟨hinv.1, hinv.2.1⟩
        · intro st hst s hs
          simp only [B, pKLoopBody, List.drop_succ_cons, List.drop_zero,
            List.mem_cons, List.not_mem_nil, or_false] at hst
          rcases hst with rfl | rfl | rfl | rfl | rfl | rfl
          · refine ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun s' h => ?_⟩
            obtain ⟨_, _, rfl⟩ := step_assign_inv h
            exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
          · refine ⟨by simp only [stmtFoot, opReads]; repeat erw [opReads_expandDim]; simp [opReads], by simp [stmtFoot], fun s' h => ?_⟩
            obtain ⟨_, _, rfl⟩ := step_assign_inv h
            exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
          · refine ⟨by simp only [stmtFoot, opReads]; repeat erw [opReads_expandDim]; simp [opReads], by simp [stmtFoot], fun s' h => ?_⟩
            obtain ⟨_, _, rfl⟩ := step_assign_inv h
            exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
          · refine ⟨?_, by simp [stmtFoot], fun s' h => ?_⟩
            · intro c hc
              simp only [stmtFoot, opReads, opReads_broadcast_bf16, opReads_castFloat_bf16,
                opReads_const0, Set.mem_union, Set.mem_empty_iff_false, or_false, false_or] at hc
              cases hp : s.regs .ptr [1, cfg.BK] "a_ptrs" with
              | none => simp [accessCells, evalOp_ref, hp] at hc
              | some aP =>
                simp only [accessCells, evalOp_ref, hp, Set.mem_setOf_eq] at hc
                rcases hc with ⟨_, hv, i, _, rfl⟩; cases hv; exact Or.inl (hs.1 aP hp i)
            · obtain ⟨_, _, rfl⟩ := step_assign_inv h
              exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
          · refine ⟨?_, by simp [stmtFoot], fun s' h => ?_⟩
            · intro c hc
              simp only [stmtFoot, opReads, opReads_broadcast_bf16, opReads_castFloat_bf16,
                opReads_const0, opReads_remap, Set.mem_union, Set.mem_empty_iff_false, or_false, false_or] at hc
              cases hp : s.regs .ptr [cfg.BK, cfg.P] "b_ptrs" with
              | none => simp [accessCells, evalOp_ref, hp] at hc
              | some bP =>
                simp only [accessCells, evalOp_ref, hp, Set.mem_setOf_eq] at hc
                rcases hc with ⟨_, hv, i, _, rfl⟩; cases hv; exact Or.inr (hs.2 bP hp i)
            · obtain ⟨_, _, rfl⟩ := step_assign_inv h
              exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
          · refine ⟨by simp [stmtFoot, opReads, opReads_castFloat_fp32, opReads_dotTyped_bf16],
              by simp [stmtFoot], fun s' h => ?_⟩
            obtain ⟨_, _, rfl⟩ := step_assign_inv h
            exact pKLoopPtrInv_setReg_other hs (by decide) (by decide) ..
      have hF0 : (stmtFoot B[0]! t).1 = ∅ ∧ (stmtFoot B[0]! t).2 = ∅ := by
        simp [B, pKLoopBody, stmtFoot, opReads, opReads_castNatToInt]
      have hF1 : ∀ u, (stmtFoot B[1]! u).1 = ∅ ∧ (stmtFoot B[1]! u).2 = ∅ := fun u => by
        simp only [B, pKLoopBody, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
          Option.getD_some, stmtFoot, opReads, opReads_castIntToNat]
        repeat erw [opReads_expandDim]
        simp [opReads]
      have hF2 : ∀ u, (stmtFoot B[2]! u).1 = ∅ ∧ (stmtFoot B[2]! u).2 = ∅ := fun u => by
        simp [B, pKLoopBody, stmtFoot, opReads, opReads_castNatToInt]
      have hF3 : ∀ u, (stmtFoot B[3]! u).1 = ∅ ∧ (stmtFoot B[3]! u).2 = ∅ := fun u => by
        simp only [B, pKLoopBody, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
          Option.getD_some, stmtFoot, opReads, opReads_castIntToNat]
        repeat erw [opReads_expandDim]
        simp [opReads]
      rw [show pKLoopBody cfg.P cfg.BK cfg.K cfg.sam cfg.sak cfg.sbe cfg.sbk cfg.sbn = B from rfl, hB]
      cases h0 : stepStmt B[0]! t with
      | none => simp only [stmtsFoot, h0, Foot.seq, hF0.1, hF0.2, Set.empty_union, Set.union_empty, Set.empty_subset, and_self]
      | some t1 =>
        rw [stmtsFoot_cons_some h0]
        cases h1 : stepStmt B[1]! t1 with
        | none => simp only [stmtsFoot, h1, Foot.seq, hF0.1, hF0.2, (hF1 t1).1, (hF1 t1).2, Set.empty_union, Set.union_empty, Set.empty_subset, and_self]
        | some t2 =>
          rw [stmtsFoot_cons_some h1]
          have hA2 : ∀ aP, t2.regs .ptr [1, cfg.BK] "a_ptrs" = some aP → ∀ x, (aP.data x).1 = "A_ptr" := by
            obtain ⟨v, hv, rfl⟩ := step_assign_inv h1
            intro aP hR x; rw [BlockState.setReg_same] at hR; cases hR
            rw [evalOp_ptrAdd, evalOp_ptrBase] at hv
            simp only [Option.bind_eq_bind, Option.bind_some] at hv
            obtain ⟨_, _, hv⟩ := Option.bind_eq_some_iff.mp hv; cases hv; rfl
          cases h2 : stepStmt B[2]! t2 with
          | none => simp only [stmtsFoot, h2, Foot.seq, hF0.1, hF0.2, (hF1 t1).1, (hF1 t1).2, (hF2 t2).1, (hF2 t2).2, Set.empty_union, Set.union_empty, Set.empty_subset, and_self]
          | some t3 =>
            rw [stmtsFoot_cons_some h2]
            have hA3 : ∀ aP, t3.regs .ptr [1, cfg.BK] "a_ptrs" = some aP → ∀ x, (aP.data x).1 = "A_ptr" := by
              obtain ⟨_, _, rfl⟩ := step_assign_inv h2
              intro aP hR; exact hA2 aP (by rwa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)] at hR)
            cases h3 : stepStmt B[3]! t3 with
            | none =>
              simp only [stmtsFoot, h3, Foot.seq, hF0.1, hF0.2, (hF1 t1).1, (hF1 t1).2,
                (hF2 t2).1, (hF2 t2).2, (hF3 t3).1, (hF3 t3).2, Set.empty_union, Set.union_empty, Set.empty_subset, and_self]
            | some t4 =>
              rw [stmtsFoot_cons_some h3]
              have hInv4 : PKLoopPtrInv cfg.P cfg.BK t4 := by
                obtain ⟨v, hv, rfl⟩ := step_assign_inv h3
                refine ⟨fun aP hR => hA3 aP (by rwa [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)] at hR),
                  fun bP hR x => ?_⟩
                rw [BlockState.setReg_same] at hR; cases hR
                rw [evalOp_ptrAdd, evalOp_ptrBase] at hv
                simp only [Option.bind_eq_bind, Option.bind_some] at hv
                obtain ⟨_, _, hv⟩ := Option.bind_eq_some_iff.mp hv; cases hv; rfl
              obtain ⟨hr, hw⟩ := hRest t4 hInv4
              simp only [Foot.seq, hF0.1, hF0.2, (hF1 t1).1, (hF1 t1).2, (hF2 t2).1, (hF2 t2).2,
                (hF3 t3).1, (hF3 t3).2, Set.empty_union]
              exact ⟨hr, hw⟩
    have hstop := ev_kLoopStop cfg s3
    unfold pKLoopStmt stmtFoot
    rw [ev_constInt, hstop, evalOp_constNat]
    simp only [Option.bind_some, Foot.seq, opReads, Op.castNatToInt, Op.tritonDiv, Op.truncDiv,
      Op.full, Set.empty_union, Set.union_empty]
    exact rangeIntFoot_inv (Q := pKLoopFootReads) (I := fun _ => True) "k" _
      (fun _ _ _ => trivial) (fun t _ => ⟨(hbody t).1, (hbody t).2, fun _ _ => trivial⟩)
      (cdiv cfg.K cfg.BK : Int) 1 (cdiv cfg.K cfg.BK) 0 s3 (by omega) trivial
  refine ⟨s5, ?_,
    h5p.trans (h4p.trans (h3p.trans (h2p.trans h1p))),
    h5u.trans (h4u.trans (h3u.trans (h2u.trans h1u))),
    h5n.trans (h4n.trans (h3n.trans (h2n.trans h1n))),
    h5g, h5a0, h5a1, ?_, ?_, ?_, ?_⟩
  · rw [persistMainStmts_split, stepStmts_append_some hprefStep, stepStmts_cons_some hs4, hs5]
  · intro j; rw [h5out j]; congr 2
    unfold scaledExactPersistGemmVal exactPersistGemmSum
    simp only [pFp32MemVal_congr hm40, pBf16MemVal_congr hm40]
  · intro reg off hne; exact (h5frame reg off hne).trans (congrFun (congrFun hm40 reg) off)
  · rw [persistMainStmts_split, stmtsFoot_append_some hprefStep, stmtsFoot_cons_some hs4]
    have hprefFoot : (stmtsFoot (persistSwizzle1Stmts ++ persistSwizzle2Stmts ++ persistPreLoopStmts cfg) s0).1 ⊆
        {c : BlockCell | IsPersistInputRegion c.1} ∧
        (stmtsFoot (persistSwizzle1Stmts ++ persistSwizzle2Stmts ++ persistPreLoopStmts cfg) s0).2 = ∅ := by
      rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hs2]),
          stmtsFoot_append_some hs1, hf1, hf2]
      exact ⟨by simpa [Foot.seq] using hf3r, by simp [Foot.seq, hf3w]⟩
    intro c hc
    simp only [Foot.seq, Set.mem_union] at hc
    rcases hc with h | h | h
    · exact hprefFoot.1 h
    · rcases hKfoot.1 h with hA | hB
      · simp [IsPersistInputRegion, hA]
      · simp [IsPersistInputRegion, hB]
    · exact hf5r h
  · rw [persistMainStmts_split, stmtsFoot_append_some hprefStep, stmtsFoot_cons_some hs4]
    have hprefW : (stmtsFoot (persistSwizzle1Stmts ++ persistSwizzle2Stmts ++ persistPreLoopStmts cfg) s0).2 = ∅ := by
      rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hs2]),
          stmtsFoot_append_some hs1, hf1, hf2]
      simp [Foot.seq, hf3w]
    simp only [Foot.seq, hprefW, hKfoot.2, hf5w, Set.empty_union]

/-! #### Part 5D: Counter-Branch, Barrier-Prep, Counter-Reset, and Multi-Tile Persistent Segments -/

private theorem persistAfterCounterStmts_eq (cfg : PersistConfig) :
    persistAfterCounterStmts cfg = [
      Stmt.assign .int [] "count" (.ref .int [] "__triton_dist_site0_result"),
      Stmt.assign .bool [] "__triton_dist_control_5_0_28_condition"
        (.eq .int .nil (.ref .int [] "count")
          (.sub .int .nil
            (.mul .int .nil (.ref .int [] "num_block_m") (.ref .int [] "tiles_n_this_group"))
            (.constInt 1)))] := rfl

private theorem persistBeforeBarrierStmts_eq (cfg : PersistConfig) :
    persistBeforeBarrierStmts cfg = [
      Stmt.assign .ptr [] "__triton_dist_site1_arg0"
        (.ptrAdd .nil (.ptrBase ("gemm_done_flag_ptr" : RegionName)) (Op.ref .int [] "group_id").castIntToNat),
      Stmt.assign .int [] "__triton_dist_site1_arg1" (.constInt 1)] := rfl

private theorem persistResetStmts_eq (cfg : PersistConfig) :
    persistResetStmts cfg = [
      Stmt.store .int [] (.region (Region.cast ("gemm_counter" : RegionName))
        (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none] := rfl

theorem persistAfterCounter_step_and_foot (cfg : PersistConfig) (ch : Nat) (v : Int) (b : BlockState)
    (hg : PersistLoopGuard cfg ch b)
    (hres : b.regs .int [] "__triton_dist_site0_result" = some (Tile.scalar v)) :
    ∃ s1 : BlockState,
      stepStmts (persistAfterCounterStmts cfg) b = some s1 ∧
      s1.mem = b.mem ∧ s1.pids = b.pids ∧ s1.undef = b.undef ∧ s1.numPids = b.numPids ∧
      PersistLoopGuard cfg ch s1 ∧
      HasReg s1 "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar (decide (v = 1))) ∧
      stmtsFoot (persistAfterCounterStmts cfg) b = (∅, ∅) := by
  rw [persistAfterCounterStmts_eq]
  let t0 := b.setReg "count" .int [] (Tile.scalar v)
  let t1 := t0.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar (decide (v = 1)))
  have e0 : stepStmt (.assign .int [] "count" (.ref .int [] "__triton_dist_site0_result")) b = some t0 := by
    apply stepStmt_assign_eq_some; simp [evalOp_ref, hres]
  have e1 : stepStmt (.assign .bool [] "__triton_dist_control_5_0_28_condition"
      (.eq .int .nil (.ref .int [] "count")
        (.sub .int .nil
          (.mul .int .nil (.ref .int [] "num_block_m") (.ref .int [] "tiles_n_this_group"))
          (.constInt 1)))) t0 = some t1 := by
    apply stepStmt_assign_eq_some
    rw [ev_eq_int, evalOp_ref, BlockState.setReg_same, evalOp_sub, evalOp_mul, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hg.2.1.1, evalOp_ref,
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hg.2.2.2.1.1, ev_constInt]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    change decide (v = (2 : Int) * 1 - 1) = decide (v = 1); norm_num
  refine ⟨t1, by rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts.nil],
    rfl, rfl, rfl, rfl,
    ⟨hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.2.2)⟩,
    hasReg_setReg_same .., ?_⟩
  rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1]
  simp [Foot.seq, stmtFoot, stmtsFoot, opReads]

theorem persistBeforeBarrier_step_and_foot (cfg : PersistConfig) (ch : Nat) (b : BlockState)
    (hg : PersistLoopGuard cfg ch b) :
    ∃ s1 : BlockState,
      stepStmts (persistBeforeBarrierStmts cfg) b = some s1 ∧
      s1.mem = b.mem ∧ s1.pids = b.pids ∧ s1.undef = b.undef ∧ s1.numPids = b.numPids ∧
      PersistLoopGuard cfg ch s1 ∧
      HasReg s1 "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("gemm_done_flag_ptr" : RegionName), ch)) ∧
      HasReg s1 "__triton_dist_site1_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      stmtsFoot (persistBeforeBarrierStmts cfg) b = (∅, ∅) := by
  rw [persistBeforeBarrierStmts_eq]
  let t0 := b.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("gemm_done_flag_ptr" : RegionName), ch))
  let t1 := t0.setReg "__triton_dist_site1_arg1" .int [] (Tile.scalar (1 : Int))
  have e0 : stepStmt (.assign .ptr [] "__triton_dist_site1_arg0"
      (.ptrAdd .nil (.ptrBase ("gemm_done_flag_ptr" : RegionName)) (Op.ref .int [] "group_id").castIntToNat)) b =
      some t0 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_ref, hg.2.2.2.2.1]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show (("gemm_done_flag_ptr" : RegionName), 0 + (ch : Int).toNat) = (("gemm_done_flag_ptr" : RegionName), ch)
    simp
  have e1 : stepStmt (.assign .int [] "__triton_dist_site1_arg1" (.constInt 1)) t0 = some t1 := by
    apply stepStmt_assign_eq_some; rw [ev_constInt]
  refine ⟨t1, by rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts.nil],
    rfl, rfl, rfl, rfl,
    ⟨hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.2.1),
     hasReg_setReg_ne (by decide) (hasReg_setReg_ne (by decide) hg.2.2.2.2)⟩,
    hasReg_setReg_ne (by decide) (hasReg_setReg_same ..),
    hasReg_setReg_same .., ?_⟩
  rw [stmtsFoot_cons_some e0, stmtsFoot_cons_some e1]
  simp [Foot.seq, stmtFoot, stmtsFoot, opReads, opReads_castIntToNat]

theorem persistReset_step (cfg : PersistConfig) (ch : Nat) (b : BlockState)
    (hg : PersistLoopGuard cfg ch b) :
    stepStmts (persistResetStmts cfg) b = some (b.writeMemTyped .int "gemm_counter" ch (0 : Int)) := by
  rw [persistResetStmts_eq]
  have hs : stepStmt (.store .int [] (.region (Region.cast ("gemm_counter" : RegionName))
      (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none) b =
      some (b.writeMemTyped .int "gemm_counter" ch (0 : Int)) := by
    unfold stepStmt
    have h0 : evalOp (Op.intToSigned 32 (.constInt 0)) b = some (Tile.scalar (0 : Int)) := by
      rw [eval_intToSigned, ev_constInt]; rfl
    have h1 : evalOp (Op.ref .int [] "group_id").castIntToNat b = some (Tile.scalar ch) := by
      rw [ev_castIntToNat, evalOp_ref, hg.2.2.2.2.1]
      apply congrArg some; apply Tile.ext; intro _; rfl
    rw [h0]
    simp only [Bind.bind, Option.bind, h1, TileShape.allIndices, List.foldl_cons, List.foldl_nil,
      Region.cast, Tile.scalar, ↓reduceIte]
  rw [stepStmts_cons_some hs, stepStmts.nil]

theorem persistReset_foot (cfg : PersistConfig) (ch : Nat) (b : BlockState)
    (hg : PersistLoopGuard cfg ch b) :
    stmtsFoot (persistResetStmts cfg) b = (∅, {(("gemm_counter" : RegionName), ch)}) := by
  rw [persistResetStmts_eq]
  have h1 : evalOp (Op.ref .int [] "group_id").castIntToNat b = some (Tile.scalar ch) := by
    rw [ev_castIntToNat, evalOp_ref, hg.2.2.2.2.1]
    apply congrArg some; apply Tile.ext; intro _; rfl
  have hs : stepStmt (.store .int [] (.region (Region.cast ("gemm_counter" : RegionName))
      (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none) b =
      some (b.writeMemTyped .int "gemm_counter" ch (0 : Int)) := by
    have h := persistReset_step cfg ch b hg
    rw [persistResetStmts_eq] at h; unfold stepStmts at h
    cases hst : stepStmt _ b with
    | none => simp [hst] at h
    | some s' => simp [hst, stepStmts] at h; subst h; rfl
  rw [stmtsFoot_cons_some hs]
  apply Prod.ext
  · ext x; simp [Foot.seq, stmtFoot, stmtsFoot, opReads, opReads_castIntToNat, memReads, maskReads,
      Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt]
  · ext ⟨rg, off⟩
    simp only [Foot.seq, stmtFoot, stmtsFoot, accessCells, MaskOpt.Active, h1, Region.cast,
      Tile.scalar, Option.some.injEq, exists_eq_left', Set.union_empty, Set.mem_setOf_eq,
      Set.mem_singleton_iff, Prod.mk.injEq, exists_const, true_and]

/-! #### Exact Segment Codes & Combined Execution/Footprint Theorems for All Persistent Cuts -/

/-- Code executed on Cut `.start`: top prefix + `pid := sm` + iter-0 GEMM + tile store + `site0` args. -/
def persistStartCode (cfg : PersistConfig) (sm : Fin 2) : List Stmt :=
  persistTopStmts cfg ++ [.assign .int [] "pid" (.constInt (sm.val : Int))] ++ persistMainStmts cfg

/-- Code executed on `.iter0AfterFirst` (`twoChunks = true`): branch check + `pid := 2 + sm` +
iter-1 GEMM + tile store + `site0` args. -/
def persistIter0FirstTwoCode (cfg : PersistConfig) (sm : Fin 2) : List Stmt :=
  persistAfterCounterStmts cfg ++ [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] ++
    persistMainStmts cfg

/-- Code executed on `.iter0AfterLast` or `.iter1AfterLast`: branch check + `site1` args. -/
def persistAfterLastCode (cfg : PersistConfig) : List Stmt :=
  persistAfterCounterStmts cfg ++ persistBeforeBarrierStmts cfg

/-- Code executed on `.iter0Reset` (`twoChunks = true`): plain `gemm_counter[0] := 0` reset +
`pid := 2 + sm` + iter-1 GEMM + tile store + `site0` args. -/
def persistIter0ResetTwoCode (cfg : PersistConfig) (sm : Fin 2) : List Stmt :=
  persistResetStmts cfg ++ [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] ++
    persistMainStmts cfg

private def ch0Fin (twoChunks : Bool) : Fin (chunkCount twoChunks) :=
  ⟨0, by cases twoChunks <;> simp [chunkCount]⟩

private def ch1Fin {twoChunks : Bool} (h : twoChunks = Bool.true) : Fin (chunkCount twoChunks) :=
  ⟨1, by simp [chunkCount, h]⟩

theorem persistStart_step_and_foot (cfg : PersistConfig) (sm : Fin 2) (b : BlockState)
    (hpid : b.pids 0 = sm.val) (hM : pI32MemVal b "M_ptr" 0 = 2)
    (gatherRow : Fin 2) (hgath : pI32MemVal b "gather_index_ptr" sm.val = (gatherRow.val : Int))
    (expertId : Nat) (hexp : pI32MemVal b "expert_index_ptr" sm.val = (expertId : Int)) :
    ∃ s2 : BlockState,
      stepStmts (persistStartCode cfg sm) b = some s2 ∧
      s2.pids = b.pids ∧ s2.undef = b.undef ∧ s2.numPids = b.numPids ∧
      PersistLoopGuard cfg 0 s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ j : Fin cfg.P,
        s2.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + j.val) =
          .of .bf16 (some (scaledExactPersistGemmVal b cfg gatherRow.val expertId j.val))) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + j.val)) →
        s2.mem reg off = b.mem reg off) ∧
      (stmtsFoot (persistStartCode cfg sm) b).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtsFoot (persistStartCode cfg sm) b).2 =
        {c : BlockCell | ∃ j : Fin cfg.P,
          c = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + j.val)} := by
  obtain ⟨s1, hs1, h1m, h1p, h1u, h1n, h1M, h1nbm, h1nbn, _, _, _, _, hf1r, hf1w⟩ :=
    persistTop_run cfg sm b hpid hM
  let s1' := s1.setReg "pid" .int [] (Tile.scalar (sm.val : Int))
  have hbind : stepStmts [.assign .int [] "pid" (.constInt (sm.val : Int))] s1 = some s1' := by
    have e : stepStmt (.assign .int [] "pid" (.constInt (sm.val : Int))) s1 = some s1' := by
      apply stepStmt_assign_eq_some; rw [ev_constInt]
    rw [stepStmts_cons_some e, stepStmts.nil]
  have hbindF : stmtsFoot [.assign .int [] "pid" (.constInt (sm.val : Int))] s1 = (∅, ∅) := by
    have e : stepStmt (.assign .int [] "pid" (.constInt (sm.val : Int))) s1 = some s1' := by
      apply stepStmt_assign_eq_some; rw [ev_constInt]
    rw [stmtsFoot_cons_some e]; simp [Foot.seq, stmtFoot, stmtsFoot, opReads]
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (gatherRow.val : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]
    exact hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (expertId : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]
    exact hexp
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch0Fin cfg.twoChunks).val + sm.val : Nat) : Int)) := by
    simp only [ch0Fin, Nat.mul_zero, Nat.zero_add]
    exact BlockState.setReg_same ..
  obtain ⟨s2, hs2, h2p, h2u, h2n, h2g, h2a0, h2a1, h2out, h2fr, hf2r, hf2w⟩ :=
    persistMain_run cfg (ch0Fin cfg.twoChunks) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1M) (hasReg_setReg_ne (by decide) h1nbm)
      (hasReg_setReg_ne (by decide) h1nbn) gatherRow hg1 expertId he1
  refine ⟨s2, ?_, h2p.trans h1p, h2u.trans h1u, h2n.trans h1n, h2g, h2a0, h2a1, ?_, ?_, ?_, ?_⟩
  · unfold persistStartCode
    rw [stepStmts_append_some (by rw [stepStmts_append_some hs1, hbind]), hs2]
  · intro j
    have h := h2out j; simp only [ch0Fin, Nat.zero_mul, Nat.zero_add] at h
    rw [h]; congr 2
    unfold scaledExactPersistGemmVal exactPersistGemmSum
    simp only [pFp32MemVal_congr (show s1'.mem = b.mem from h1m), pBf16MemVal_congr (show s1'.mem = b.mem from h1m)]
  · intro reg off hne
    have h := h2fr reg off (by simpa [ch0Fin] using hne)
    exact h.trans (congrFun (congrFun h1m reg) off)
  · unfold persistStartCode
    rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hbind]),
        stmtsFoot_append_some hs1, hbindF]
    intro c hc
    simp only [Foot.seq, Set.union_empty, Set.mem_union] at hc
    rcases hc with h | h
    · have := hf1r h; simp only [Set.mem_singleton_iff] at this; rw [this]; exact Or.inl rfl
    · exact hf2r h
  · unfold persistStartCode
    rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hbind]),
        stmtsFoot_append_some hs1, hbindF]
    simp only [Foot.seq, hf1w, Set.empty_union, hf2w, ch0Fin, Nat.zero_mul, Nat.zero_add]

theorem persistIter0FirstTwo_step_and_foot (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true) (sm : Fin 2)
    (b : BlockState) (hg : PersistLoopGuard cfg 0 b)
    (hres : b.regs .int [] "__triton_dist_site0_result" = some (Tile.scalar (0 : Int)))
    (gatherRow : Fin 2) (hgath : pI32MemVal b "gather_index_ptr" sm.val = (gatherRow.val : Int))
    (expertId : Nat) (hexp : pI32MemVal b "expert_index_ptr" sm.val = (expertId : Int)) :
    ∃ s2 : BlockState,
      stepStmts (persistIter0FirstTwoCode cfg sm) b = some s2 ∧
      s2.pids = b.pids ∧ s2.undef = b.undef ∧ s2.numPids = b.numPids ∧
      PersistLoopGuard cfg 1 s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ j : Fin cfg.P,
        s2.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (cfg.P + j.val)) =
          .of .bf16 (some (scaledExactPersistGemmVal b cfg gatherRow.val expertId (cfg.P + j.val)))) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + (cfg.P + j.val))) →
        s2.mem reg off = b.mem reg off) ∧
      (stmtsFoot (persistIter0FirstTwoCode cfg sm) b).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtsFoot (persistIter0FirstTwoCode cfg sm) b).2 =
        {c : BlockCell | ∃ j : Fin cfg.P,
          c = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (cfg.P + j.val))} := by
  obtain ⟨s1, hs1, h1m, h1p, h1u, h1n, h1g, _, hf1⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 b hg hres
  let s1' := s1.setReg "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  have hbind : stepStmts [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] s1 = some s1' := by
    have e : stepStmt (.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))) s1 = some s1' := by
      apply stepStmt_assign_eq_some; rw [ev_constInt]
    rw [stepStmts_cons_some e, stepStmts.nil]
  have hbindF : stmtsFoot [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] s1 = (∅, ∅) := by
    have e : stepStmt (.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))) s1 = some s1' := by
      apply stepStmt_assign_eq_some; rw [ev_constInt]
    rw [stmtsFoot_cons_some e]; simp [Foot.seq, stmtFoot, stmtsFoot, opReads]
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (gatherRow.val : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]
    exact hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (expertId : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]
    exact hexp
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch1Fin htc).val + sm.val : Nat) : Int)) := by
    change s1'.regs .int [] "pid" = some (Tile.scalar ((2 + sm.val : Nat) : Int))
    exact BlockState.setReg_same s1 "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  obtain ⟨s2, hs2, h2p, h2u, h2n, h2g, h2a0, h2a1, h2out, h2fr, hf2r, hf2w⟩ :=
    persistMain_run cfg (ch1Fin htc) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1g.1) (hasReg_setReg_ne (by decide) h1g.2.1)
      (hasReg_setReg_ne (by decide) h1g.2.2.1) gatherRow hg1 expertId he1
  refine ⟨s2, ?_, h2p.trans h1p, h2u.trans h1u, h2n.trans h1n, h2g, h2a0, h2a1, ?_, ?_, ?_, ?_⟩
  · unfold persistIter0FirstTwoCode
    rw [stepStmts_append_some (by rw [stepStmts_append_some hs1, hbind]), hs2]
  · intro j
    have h := h2out j; simp only [ch1Fin, Nat.one_mul] at h
    rw [h]; congr 2
    unfold scaledExactPersistGemmVal exactPersistGemmSum
    simp only [pFp32MemVal_congr (show s1'.mem = b.mem from h1m), pBf16MemVal_congr (show s1'.mem = b.mem from h1m)]
  · intro reg off hne
    have h := h2fr reg off (by simpa [ch1Fin] using hne)
    exact h.trans (congrFun (congrFun h1m reg) off)
  · unfold persistIter0FirstTwoCode
    rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hbind]),
        stmtsFoot_append_some hs1, hf1, hbindF]
    simpa [Foot.seq] using hf2r
  · unfold persistIter0FirstTwoCode
    rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hbind]),
        stmtsFoot_append_some hs1, hf1, hbindF]
    simp only [Foot.seq, Set.empty_union, hf2w, ch1Fin, Nat.one_mul]

theorem persistIter0ResetTwo_step_and_foot (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true) (sm : Fin 2)
    (b : BlockState) (hg : PersistLoopGuard cfg 0 b)
    (gatherRow : Fin 2) (hgath : pI32MemVal b "gather_index_ptr" sm.val = (gatherRow.val : Int))
    (expertId : Nat) (hexp : pI32MemVal b "expert_index_ptr" sm.val = (expertId : Int)) :
    ∃ s2 : BlockState,
      stepStmts (persistIter0ResetTwoCode cfg sm) b = some s2 ∧
      s2.pids = b.pids ∧ s2.undef = b.undef ∧ s2.numPids = b.numPids ∧
      PersistLoopGuard cfg 1 s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      s2.mem "gemm_counter" 0 = MemCell.of .int (0 : Int) ∧
      (∀ j : Fin cfg.P,
        s2.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (cfg.P + j.val)) =
          .of .bf16 (some (scaledExactPersistGemmVal b cfg gatherRow.val expertId (cfg.P + j.val)))) ∧
      (∀ (reg : RegionName) (off : Nat),
        ¬ (reg = "gemm_counter" ∧ off = 0) →
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + (cfg.P + j.val))) →
        s2.mem reg off = b.mem reg off) ∧
      (stmtsFoot (persistIter0ResetTwoCode cfg sm) b).1 ⊆ {c : BlockCell | IsPersistInputRegion c.1} ∧
      (stmtsFoot (persistIter0ResetTwoCode cfg sm) b).2 =
        {(("gemm_counter" : RegionName), 0)} ∪
        {c : BlockCell | ∃ j : Fin cfg.P,
          c = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (cfg.P + j.val))} := by
  let s1 := b.writeMemTyped .int "gemm_counter" 0 (0 : Int)
  have hs1 : stepStmts (persistResetStmts cfg) b = some s1 := persistReset_step cfg 0 b hg
  have hf1 : stmtsFoot (persistResetStmts cfg) b = (∅, {(("gemm_counter" : RegionName), 0)}) :=
    persistReset_foot cfg 0 b hg
  have h1mem_other : ∀ reg off, reg ≠ "gemm_counter" → s1.mem reg off = b.mem reg off := by
    intro reg off hne
    simp [s1, BlockState.writeMemTyped, BlockState.writeMemAs, hne]
  let s1' := s1.setReg "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  have hbind : stepStmts [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] s1 = some s1' := by
    have e : stepStmt (.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))) s1 = some s1' := by
      apply stepStmt_assign_eq_some; rw [ev_constInt]
    rw [stepStmts_cons_some e, stepStmts.nil]
  have hbindF : stmtsFoot [.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))] s1 = (∅, ∅) := by
    have e : stepStmt (.assign .int [] "pid" (.constInt ((2 + sm.val : Nat) : Int))) s1 = some s1' := by
      apply stepStmt_assign_eq_some; rw [ev_constInt]
    rw [stmtsFoot_cons_some e]; simp [Foot.seq, stmtFoot, stmtsFoot, opReads]
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (gatherRow.val : Int) := by
    have h := h1mem_other "gather_index_ptr" sm.val (by decide)
    simpa [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, s1', h] using hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (expertId : Int) := by
    have h := h1mem_other "expert_index_ptr" sm.val (by decide)
    simpa [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, s1', h] using hexp
  have h1g : PersistLoopGuard cfg 0 s1 := by
    simpa [s1, PersistLoopGuard, HasReg, BlockState.writeMemTyped, BlockState.writeMemAs] using hg
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch1Fin htc).val + sm.val : Nat) : Int)) := by
    change s1'.regs .int [] "pid" = some (Tile.scalar ((2 + sm.val : Nat) : Int))
    exact BlockState.setReg_same s1 "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  obtain ⟨s2, hs2, h2p, h2u, h2n, h2g, h2a0, h2a1, h2out, h2fr, hf2r, hf2w⟩ :=
    persistMain_run cfg (ch1Fin htc) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1g.1) (hasReg_setReg_ne (by decide) h1g.2.1)
      (hasReg_setReg_ne (by decide) h1g.2.2.1) gatherRow hg1 expertId he1
  refine ⟨s2, ?_, h2p, h2u, h2n, h2g, h2a0, h2a1, ?_, ?_, ?_, ?_, ?_⟩
  · unfold persistIter0ResetTwoCode
    rw [stepStmts_append_some (by rw [stepStmts_append_some hs1, hbind]), hs2]
  · have hfrC := h2fr "gemm_counter" 0 (fun _ h => absurd h.1 (by decide))
    rw [hfrC]; simp [s1', s1, BlockState.writeMemTyped, BlockState.writeMemAs]
  · intro j
    have h := h2out j; simp only [ch1Fin, Nat.one_mul] at h
    exact h
  · intro reg off hnc hno
    have h := h2fr reg off (by simpa [ch1Fin] using hno)
    rw [h]; show s1.mem reg off = b.mem reg off
    unfold s1 BlockState.writeMemTyped BlockState.writeMemAs
    simp only [beq_iff_eq]
    by_cases hr : reg = "gemm_counter"
    · subst hr; have ho : off ≠ 0 := fun h0 => hnc ⟨rfl, h0⟩; simp [ho]
    · simp [hr]
  · unfold persistIter0ResetTwoCode
    rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hbind]),
        stmtsFoot_append_some hs1, hf1, hbindF]
    simpa [Foot.seq] using hf2r
  · unfold persistIter0ResetTwoCode
    rw [stmtsFoot_append_some (by rw [stepStmts_append_some hs1, hbind]),
        stmtsFoot_append_some hs1, hf1, hbindF]
    simp only [Foot.seq, Set.union_empty, hf2w, ch1Fin, Nat.one_mul]

/-! ### Section 6: Exact `Cursor.prepare` Theorems on `d5PersistBody` & `d5PersistRelOnlyBody` -/

local syntax "step_code " term : conv
local macro_rules
  | `(conv| step_code $h) =>
    `(conv| (first
      | (rw [stepPrefixCode_eq]; tactic => exact $h)
      | (whnf; arg @4; first
          | (rw [stepPrefixCode_eq]; tactic => exact $h)
          | (whnf; arg @4; first
              | (rw [stepPrefixCode_eq]; tactic => exact $h)
              | (whnf; arg @4; first
                  | (rw [stepPrefixCode_eq]; tactic => exact $h)
                  | (whnf; arg @4; first
                      | (rw [stepPrefixCode_eq]; tactic => exact $h)
                      | (whnf; arg @4; first
                          | (rw [stepPrefixCode_eq]; tactic => exact $h)
                          | (whnf; arg @4; (rw [stepPrefixCode_eq]; tactic => exact $h)))))))))

local syntax "step_constInt" : conv
local macro_rules
  | `(conv| step_constInt) =>
    `(conv| (first
      | (rw [ev_constInt])
      | (whnf; arg @4; first
          | (rw [ev_constInt])
          | (whnf; arg @4; first
              | (rw [ev_constInt])
              | (whnf; arg @4; first
                  | (rw [ev_constInt])
                  | (whnf; arg @4; first
                      | (rw [ev_constInt])
                      | (whnf; arg @4; first
                          | (rw [ev_constInt])
                          | (whnf; arg @4; first
                              | (rw [ev_constInt])
                              | (whnf; arg @4; (rw [ev_constInt]))))))))))

private theorem persist_start_prepare_aux (cfg : PersistConfig) (r sm : Fin 2) (b s1 s2 : BlockState)
    (hs1 : stepStmts (persistTopStmts cfg) b =
      some (((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)))
    (hs2 : stepStmts (persistMainStmts cfg)
      ((((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)).setReg
        "pid" .int [] (Tile.scalar (sm.val : Int))) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (persistCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistStartCode cfg sm ∧
      cut.next = some (gProdCounter r 0, persistAfterCounter0Cursor cfg sm) := by
  let sTop := (((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2))
  have hbind : stepStmts [.assign .int [] "pid" (.constInt (sm.val : Int))] sTop =
      some (sTop.setReg "pid" .int [] (Tile.scalar (sm.val : Int))) := by
    have e : stepStmt (.assign .int [] "pid" (.constInt (sm.val : Int))) sTop =
        some (sTop.setReg "pid" .int [] (Tile.scalar (sm.val : Int))) :=
      stepStmt_assign_eq_some (ev_constInt (sm.val : Int) sTop)
    rw [stepStmts_cons_some e, stepStmts.nil]
  have hnx : ((persistCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistStartCode cfg sm, some (gProdCounter r 0, persistAfterCounter0Cursor cfg sm)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases tc <;> fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; dsimp only; step_code hbind
      conv_lhs => arg 2; dsimp only; step_code hs2
      rfl'
  cases h : (persistCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- Start cut `Cursor.prepare` directly on compiled `d5PersistBody cfg`:
runs top prefix + `pid := sm` + iter-0 GEMM + tile store and emits `gProdCounter r 0` with
continuation `persistAfterCounter0Cursor cfg sm`. -/
theorem persist_start_prepare (cfg : PersistConfig) (r sm : Fin 2) (b : BlockState)
    (hready : PersistStartReady sm b) :
    ∃ cut,
      (persistCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistStartCode cfg sm ∧
      cut.next = some (gProdCounter r 0, persistAfterCounter0Cursor cfg sm) := by
  obtain ⟨hpid, hM, ⟨g, hg⟩, ⟨e, he⟩⟩ := hready
  obtain ⟨s1, hs1, h1m, _, _, _, h1M, h1nbm, h1nbn, _, h1st, h1sp, h1step, _, _⟩ :=
    persistTop_run cfg sm b hpid hM
  let s1' := s1.setReg "pid" .int [] (Tile.scalar (sm.val : Int))
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (g.val : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact hg
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (e : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact he
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch0Fin cfg.twoChunks).val + sm.val : Nat) : Int)) := by
    simp only [ch0Fin, Nat.mul_zero, Nat.zero_add]
    exact BlockState.setReg_same ..
  obtain ⟨s2, hs2, _, _, _, _, h2a0, h2a1, _, _, _, _⟩ :=
    persistMain_run cfg (ch0Fin cfg.twoChunks) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1M) (hasReg_setReg_ne (by decide) h1nbm)
      (hasReg_setReg_ne (by decide) h1nbn) g hg1 e he1
  change HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0)) at h2a0
  have hs1_eq : (((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
      "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
      "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)) = s1 := by
    rw [setReg_idempotent h1st, setReg_idempotent h1sp, setReg_idempotent h1step]
  have hs2_eq : ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1
  have hs2' : stepStmts (persistMainStmts cfg)
      ((((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)).setReg
        "pid" .int [] (Tile.scalar (sm.val : Int))) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) := by
    rw [hs1_eq, hs2_eq]; exact hs2
  exact persist_start_prepare_aux cfg r sm b s1 s2 hs1 hs2'

set_option maxRecDepth 20000 in
/-- `.iter0AfterFirst` (`twoChunks = false`) `Cursor.prepare`: non-last arriver exits loop (`next = none`). -/
theorem persist_iter0AfterFirst_one_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterCounterStmts cfg ∧
      cut.next = none := by
  let b0 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))
  have hg0 : PersistLoopGuard cfg 0 b0 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, _, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 b0 hg0 (BlockState.setReg_same ..)
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false) = s1 :=
    setReg_idempotent hcond
  rw [← hs1_eq] at hs1
  have hnx : ((persistCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistAfterCounterStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter0AfterFirst` (`twoChunks = true`) `Cursor.prepare`: non-last arriver of chunk 0 loops
immediately to `pid = 2 + sm` (chunk 1), runs iter-1 GEMM + tile store, and cuts at `gProdCounter r 1`
with continuation `persistAfterCounter1Cursor cfg`. -/
theorem persist_iter0AfterFirst_two_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) (ht : PersistTileReady sm b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistIter0FirstTwoCode cfg sm ∧
      cut.next = some (gProdCounter r 1, persistAfterCounter1Cursor cfg) := by
  obtain ⟨⟨g, hgath⟩, ⟨e, hexp⟩⟩ := ht
  let b0 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))
  have hg0 : PersistLoopGuard cfg 0 b0 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, h1m, _, _, _, h1g, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 b0 hg0 (BlockState.setReg_same ..)
  let s1' := s1.setReg "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (g.val : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (e : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact hexp
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch1Fin htc).val + sm.val : Nat) : Int)) := by
    change s1'.regs .int [] "pid" = some (Tile.scalar ((2 + sm.val : Nat) : Int))
    exact BlockState.setReg_same s1 "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  obtain ⟨s2, hs2, _, _, _, _, h2a0, h2a1, _, _, _, _⟩ :=
    persistMain_run cfg (ch1Fin htc) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1g.1) (hasReg_setReg_ne (by decide) h1g.2.1)
      (hasReg_setReg_ne (by decide) h1g.2.2.1) g hg1 e he1
  change HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1)) at h2a0
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false) = s1 :=
    setReg_idempotent hcond
  have hs2_eq : ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1
  have hs2' : stepStmts (persistMainStmts cfg)
      ((s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false)).setReg
        "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) := by
    rw [hs1_eq, hs2_eq]; exact hs2
  have hnx : ((persistCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistIter0FirstTwoCode cfg sm, some (gProdCounter r 1, persistAfterCounter1Cursor cfg)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_constInt
      conv_lhs => arg 2; step_code hs2'
      rfl'
  cases h : (persistCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter0AfterLast` `Cursor.prepare`: last arriver of chunk 0 takes the `if count == 1:` branch
and emits `gProdBarrier r 0` with continuation `persistAfterBarrier0Cursor cfg sm`. -/
theorem persist_iter0AfterLast_prepare (cfg : PersistConfig) (r sm : Fin 2) (b : BlockState)
    (hg : PersistLoopGuard cfg 0 b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter0AfterLast).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterLastCode cfg ∧
      cut.next = some (gProdBarrier r 0, persistAfterBarrier0Cursor cfg sm) := by
  let b1 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))
  have hg1 : PersistLoopGuard cfg 0 b1 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, h1g, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 1 b1 hg1 (BlockState.setReg_same ..)
  obtain ⟨s2, hs2, _, _, _, _, _, h2a0, h2a1, _⟩ :=
    persistBeforeBarrier_step_and_foot cfg 0 s1 h1g
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.true) = s1 :=
    setReg_idempotent hcond
  have hs2_eq : ((s2.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("gemm_done_flag_ptr" : RegionName), 0))).setReg
      "__triton_dist_site1_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1 hs2
  rw [← hs2_eq] at hs2
  have hnx : ((persistCursorOf cfg r sm .iter0AfterLast).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistAfterLastCode cfg, some (gProdBarrier r 0, persistAfterBarrier0Cursor cfg sm)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases tc <;> fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (persistCursorOf cfg r sm .iter0AfterLast).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter0Reset` (`twoChunks = false`) `Cursor.prepare`: resets `gemm_counter[0] := 0` and finishes (`next = none`). -/
theorem persist_iter0Reset_one_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistResetStmts cfg ∧
      cut.next = none := by
  have hs1 := persistReset_step cfg 0 b hg
  have hnx : ((persistCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistResetStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter0Reset` (`twoChunks = true`) `Cursor.prepare`: resets `gemm_counter[0] := 0`, loops to
`pid = 2 + sm` (chunk 1), runs iter-1 GEMM + tile store, and emits `gProdCounter r 1` with
continuation `persistAfterCounter1Cursor cfg`. -/
theorem persist_iter0Reset_two_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) (ht : PersistTileReady sm b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistIter0ResetTwoCode cfg sm ∧
      cut.next = some (gProdCounter r 1, persistAfterCounter1Cursor cfg) := by
  obtain ⟨⟨g, hgath⟩, ⟨e, hexp⟩⟩ := ht
  let s1 := b.writeMemTyped .int "gemm_counter" 0 (0 : Int)
  have hs1 : stepStmts (persistResetStmts cfg) b = some s1 := persistReset_step cfg 0 b hg
  have h1mem_other : ∀ reg off, reg ≠ "gemm_counter" → s1.mem reg off = b.mem reg off := by
    intro reg off hne; simp [s1, BlockState.writeMemTyped, BlockState.writeMemAs, hne]
  let s1' := s1.setReg "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (g.val : Int) := by
    have h := h1mem_other "gather_index_ptr" sm.val (by decide)
    simpa [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, s1', h] using hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (e : Int) := by
    have h := h1mem_other "expert_index_ptr" sm.val (by decide)
    simpa [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, s1', h] using hexp
  have h1g : PersistLoopGuard cfg 0 s1 := by
    simpa [s1, PersistLoopGuard, HasReg, BlockState.writeMemTyped, BlockState.writeMemAs] using hg
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch1Fin htc).val + sm.val : Nat) : Int)) := by
    change s1'.regs .int [] "pid" = some (Tile.scalar ((2 + sm.val : Nat) : Int))
    exact BlockState.setReg_same s1 "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  obtain ⟨s2, hs2, _, _, _, _, h2a0, h2a1, _, _, _, _⟩ :=
    persistMain_run cfg (ch1Fin htc) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1g.1) (hasReg_setReg_ne (by decide) h1g.2.1)
      (hasReg_setReg_ne (by decide) h1g.2.2.1) g hg1 e he1
  change HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1)) at h2a0
  have hs2_eq : ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs2_eq] at hs2
  have hnx : ((persistCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistIter0ResetTwoCode cfg sm, some (gProdCounter r 1, persistAfterCounter1Cursor cfg)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_constInt
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (persistCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter1AfterFirst` (`twoChunks = true`) `Cursor.prepare`: non-last arriver of chunk 1 exits (`next = none`). -/
theorem persist_iter1AfterFirst_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 1 b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter1AfterFirst).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterCounterStmts cfg ∧
      cut.next = none := by
  let b0 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))
  have hg0 : PersistLoopGuard cfg 1 b0 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, _, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 1 0 b0 hg0 (BlockState.setReg_same ..)
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false) = s1 :=
    setReg_idempotent hcond
  rw [← hs1_eq] at hs1
  have hnx : ((persistCursorOf cfg r sm .iter1AfterFirst).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistAfterCounterStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistCursorOf cfg r sm .iter1AfterFirst).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter1AfterLast` (`twoChunks = true`) `Cursor.prepare`: last arriver of chunk 1 emits
`gProdBarrier r 1` with continuation `persistAfterBarrier1Cursor cfg`. -/
theorem persist_iter1AfterLast_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 1 b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter1AfterLast).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterLastCode cfg ∧
      cut.next = some (gProdBarrier r 1, persistAfterBarrier1Cursor cfg) := by
  let b1 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))
  have hg1 : PersistLoopGuard cfg 1 b1 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, h1g, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 1 1 b1 hg1 (BlockState.setReg_same ..)
  obtain ⟨s2, hs2, _, _, _, _, _, h2a0, h2a1, _⟩ :=
    persistBeforeBarrier_step_and_foot cfg 1 s1 h1g
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.true) = s1 :=
    setReg_idempotent hcond
  have hs2_eq : ((s2.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("gemm_done_flag_ptr" : RegionName), 1))).setReg
      "__triton_dist_site1_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1 hs2
  rw [← hs2_eq] at hs2
  have hnx : ((persistCursorOf cfg r sm .iter1AfterLast).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistAfterLastCode cfg, some (gProdBarrier r 1, persistAfterBarrier1Cursor cfg)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (persistCursorOf cfg r sm .iter1AfterLast).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- `.iter1Reset` (`twoChunks = true`) `Cursor.prepare`: resets `gemm_counter[1] := 0` and finishes (`next = none`). -/
theorem persist_iter1Reset_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 1 b) :
    ∃ cut,
      (persistCursorOf cfg r sm .iter1Reset).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistResetStmts cfg ∧
      cut.next = none := by
  have hs1 := persistReset_step cfg 1 b hg
  have hnx : ((persistCursorOf cfg r sm .iter1Reset).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistResetStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistCursorOf cfg r sm .iter1Reset).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-! #### Matching `Cursor.prepare` Theorems for the Release-Only Counter Body (`d5PersistRelOnlyBody`) -/

private theorem persistRelOnly_start_prepare_aux (cfg : PersistConfig) (r sm : Fin 2)
    (b s1 s2 : BlockState)
    (hs1 : stepStmts (persistTopStmts cfg) b =
      some (((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)))
    (hs2 : stepStmts (persistMainStmts cfg)
      ((((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)).setReg
        "pid" .int [] (Tile.scalar (sm.val : Int))) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistStartCode cfg sm ∧
      cut.next = some (gPersistCounterRelOnly r 0, persistRelOnlyAfterCounter0Cursor cfg sm) := by
  let sTop := (((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2))
  have hbind : stepStmts [.assign .int [] "pid" (.constInt (sm.val : Int))] sTop =
      some (sTop.setReg "pid" .int [] (Tile.scalar (sm.val : Int))) := by
    have e : stepStmt (.assign .int [] "pid" (.constInt (sm.val : Int))) sTop =
        some (sTop.setReg "pid" .int [] (Tile.scalar (sm.val : Int))) :=
      stepStmt_assign_eq_some (ev_constInt (sm.val : Int) sTop)
    rw [stepStmts_cons_some e, stepStmts.nil]
  have hnx : ((persistRelOnlyCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistStartCode cfg sm, some (gPersistCounterRelOnly r 0, persistRelOnlyAfterCounter0Cursor cfg sm)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases tc <;> fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; dsimp only; step_code hbind
      conv_lhs => arg 2; dsimp only; step_code hs2
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
/-- Start cut `Cursor.prepare` on the release-only compiled persistent producer `d5PersistRelOnlyBody cfg`. -/
theorem persistRelOnly_start_prepare (cfg : PersistConfig) (r sm : Fin 2) (b : BlockState)
    (hready : PersistStartReady sm b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .start).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistStartCode cfg sm ∧
      cut.next = some (gPersistCounterRelOnly r 0, persistRelOnlyAfterCounter0Cursor cfg sm) := by
  obtain ⟨hpid, hM, ⟨g, hg⟩, ⟨e, he⟩⟩ := hready
  obtain ⟨s1, hs1, h1m, _, _, _, h1M, h1nbm, h1nbn, _, h1st, h1sp, h1step, _, _⟩ :=
    persistTop_run cfg sm b hpid hM
  let s1' := s1.setReg "pid" .int [] (Tile.scalar (sm.val : Int))
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (g.val : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact hg
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (e : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact he
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch0Fin cfg.twoChunks).val + sm.val : Nat) : Int)) := by
    simp only [ch0Fin, Nat.mul_zero, Nat.zero_add]
    exact BlockState.setReg_same ..
  obtain ⟨s2, hs2, _, _, _, _, h2a0, h2a1, _, _, _, _⟩ :=
    persistMain_run cfg (ch0Fin cfg.twoChunks) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1M) (hasReg_setReg_ne (by decide) h1nbm)
      (hasReg_setReg_ne (by decide) h1nbn) g hg1 e he1
  change HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0)) at h2a0
  have hs1_eq : (((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
      "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
      "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)) = s1 := by
    rw [setReg_idempotent h1st, setReg_idempotent h1sp, setReg_idempotent h1step]
  have hs2_eq : ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1
  have hs2' : stepStmts (persistMainStmts cfg)
      ((((s1.setReg "__triton_dist_control_5_start" .int [] (Tile.scalar (sm.val : Int))).setReg
        "__triton_dist_control_5_stop" .int [] (Tile.scalar ((2 * chunkCount cfg.twoChunks : Nat) : Int))).setReg
        "__triton_dist_control_5_step" .nat [] (Tile.scalar 2)).setReg
        "pid" .int [] (Tile.scalar (sm.val : Int))) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) := by
    rw [hs1_eq, hs2_eq]; exact hs2
  exact persistRelOnly_start_prepare_aux cfg r sm b s1 s2 hs1 hs2'

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter0AfterFirst_one_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterCounterStmts cfg ∧
      cut.next = none := by
  let b0 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))
  have hg0 : PersistLoopGuard cfg 0 b0 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, _, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 b0 hg0 (BlockState.setReg_same ..)
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false) = s1 :=
    setReg_idempotent hcond
  rw [← hs1_eq] at hs1
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistAfterCounterStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter0AfterFirst_two_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) (ht : PersistTileReady sm b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistIter0FirstTwoCode cfg sm ∧
      cut.next = some (gPersistCounterRelOnly r 1, persistRelOnlyAfterCounter1Cursor cfg) := by
  obtain ⟨⟨g, hgath⟩, ⟨e, hexp⟩⟩ := ht
  let b0 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))
  have hg0 : PersistLoopGuard cfg 0 b0 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, h1m, _, _, _, h1g, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 0 b0 hg0 (BlockState.setReg_same ..)
  let s1' := s1.setReg "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (g.val : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (e : Int) := by
    have : s1'.mem = b.mem := h1m
    simp only [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, this]; exact hexp
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch1Fin htc).val + sm.val : Nat) : Int)) := by
    change s1'.regs .int [] "pid" = some (Tile.scalar ((2 + sm.val : Nat) : Int))
    exact BlockState.setReg_same s1 "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  obtain ⟨s2, hs2, _, _, _, _, h2a0, h2a1, _, _, _, _⟩ :=
    persistMain_run cfg (ch1Fin htc) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1g.1) (hasReg_setReg_ne (by decide) h1g.2.1)
      (hasReg_setReg_ne (by decide) h1g.2.2.1) g hg1 e he1
  change HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1)) at h2a0
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false) = s1 :=
    setReg_idempotent hcond
  have hs2_eq : ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1
  have hs2' : stepStmts (persistMainStmts cfg)
      ((s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false)).setReg
        "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) := by
    rw [hs1_eq, hs2_eq]; exact hs2
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistIter0FirstTwoCode cfg sm,
        some (gPersistCounterRelOnly r 1, persistRelOnlyAfterCounter1Cursor cfg)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_constInt
      conv_lhs => arg 2; step_code hs2'
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter0AfterFirst).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter0AfterLast_prepare (cfg : PersistConfig) (r sm : Fin 2) (b : BlockState)
    (hg : PersistLoopGuard cfg 0 b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter0AfterLast).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterLastCode cfg ∧
      cut.next = some (gProdBarrier r 0, persistRelOnlyAfterBarrier0Cursor cfg sm) := by
  let b1 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))
  have hg1 : PersistLoopGuard cfg 0 b1 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, h1g, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 0 1 b1 hg1 (BlockState.setReg_same ..)
  obtain ⟨s2, hs2, _, _, _, _, _, h2a0, h2a1, _⟩ :=
    persistBeforeBarrier_step_and_foot cfg 0 s1 h1g
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.true) = s1 :=
    setReg_idempotent hcond
  have hs2_eq : ((s2.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("gemm_done_flag_ptr" : RegionName), 0))).setReg
      "__triton_dist_site1_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1 hs2
  rw [← hs2_eq] at hs2
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter0AfterLast).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistAfterLastCode cfg, some (gProdBarrier r 0, persistRelOnlyAfterBarrier0Cursor cfg sm)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases tc <;> fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter0AfterLast).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter0Reset_one_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.false)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistResetStmts cfg ∧
      cut.next = none := by
  have hs1 := persistReset_step cfg 0 b hg
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistResetStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter0Reset_two_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 0 b) (ht : PersistTileReady sm b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistIter0ResetTwoCode cfg sm ∧
      cut.next = some (gPersistCounterRelOnly r 1, persistRelOnlyAfterCounter1Cursor cfg) := by
  obtain ⟨⟨g, hgath⟩, ⟨e, hexp⟩⟩ := ht
  let s1 := b.writeMemTyped .int "gemm_counter" 0 (0 : Int)
  have hs1 : stepStmts (persistResetStmts cfg) b = some s1 := persistReset_step cfg 0 b hg
  have h1mem_other : ∀ reg off, reg ≠ "gemm_counter" → s1.mem reg off = b.mem reg off := by
    intro reg off hne; simp [s1, BlockState.writeMemTyped, BlockState.writeMemAs, hne]
  let s1' := s1.setReg "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  have hg1 : pI32MemVal s1' "gather_index_ptr" sm.val = (g.val : Int) := by
    have h := h1mem_other "gather_index_ptr" sm.val (by decide)
    simpa [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, s1', h] using hgath
  have he1 : pI32MemVal s1' "expert_index_ptr" sm.val = (e : Int) := by
    have h := h1mem_other "expert_index_ptr" sm.val (by decide)
    simpa [pI32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, s1', h] using hexp
  have h1g : PersistLoopGuard cfg 0 s1 := by
    simpa [s1, PersistLoopGuard, HasReg, BlockState.writeMemTyped, BlockState.writeMemAs] using hg
  have hpid1 : s1'.regs .int [] "pid" = some (Tile.scalar ((2 * (ch1Fin htc).val + sm.val : Nat) : Int)) := by
    change s1'.regs .int [] "pid" = some (Tile.scalar ((2 + sm.val : Nat) : Int))
    exact BlockState.setReg_same s1 "pid" .int [] (Tile.scalar ((2 + sm.val : Nat) : Int))
  obtain ⟨s2, hs2, _, _, _, _, h2a0, h2a1, _, _, _, _⟩ :=
    persistMain_run cfg (ch1Fin htc) sm s1' hpid1
      (hasReg_setReg_ne (by decide) h1g.1) (hasReg_setReg_ne (by decide) h1g.2.1)
      (hasReg_setReg_ne (by decide) h1g.2.2.1) g hg1 e he1
  change HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1)) at h2a0
  have hs2_eq : ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), 1))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs2_eq] at hs2
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistIter0ResetTwoCode cfg sm,
        some (gPersistCounterRelOnly r 1, persistRelOnlyAfterCounter1Cursor cfg)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_constInt
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter0Reset).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter1AfterFirst_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 1 b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter1AfterFirst).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterCounterStmts cfg ∧
      cut.next = none := by
  let b0 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))
  have hg0 : PersistLoopGuard cfg 1 b0 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, _, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 1 0 b0 hg0 (BlockState.setReg_same ..)
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.false) = s1 :=
    setReg_idempotent hcond
  rw [← hs1_eq] at hs1
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter1AfterFirst).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistAfterCounterStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter1AfterFirst).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter1AfterLast_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 1 b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter1AfterLast).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistAfterLastCode cfg ∧
      cut.next = some (gProdBarrier r 1, persistRelOnlyAfterBarrier1Cursor cfg) := by
  let b1 := b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))
  have hg1 : PersistLoopGuard cfg 1 b1 :=
    ⟨hasReg_setReg_ne (by decide) hg.1, hasReg_setReg_ne (by decide) hg.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.1, hasReg_setReg_ne (by decide) hg.2.2.2.1,
     hasReg_setReg_ne (by decide) hg.2.2.2.2⟩
  obtain ⟨s1, hs1, _, _, _, _, h1g, hcond, _⟩ :=
    persistAfterCounter_step_and_foot cfg 1 1 b1 hg1 (BlockState.setReg_same ..)
  obtain ⟨s2, hs2, _, _, _, _, _, h2a0, h2a1, _⟩ :=
    persistBeforeBarrier_step_and_foot cfg 1 s1 h1g
  have hs1_eq : s1.setReg "__triton_dist_control_5_0_28_condition" .bool [] (Tile.scalar Bool.true) = s1 :=
    setReg_idempotent hcond
  have hs2_eq : ((s2.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("gemm_done_flag_ptr" : RegionName), 1))).setReg
      "__triton_dist_site1_arg1" .int [] (Tile.scalar (1 : Int))) = s2 := by
    rw [setReg_idempotent h2a0, setReg_idempotent h2a1]
  rw [← hs1_eq] at hs1 hs2
  rw [← hs2_eq] at hs2
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter1AfterLast).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (persistAfterLastCode cfg, some (gProdBarrier r 1, persistRelOnlyAfterBarrier1Cursor cfg)) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter1AfterLast).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem persistRelOnly_iter1Reset_prepare (cfg : PersistConfig) (htc : cfg.twoChunks = Bool.true)
    (r sm : Fin 2) (b : BlockState) (hg : PersistLoopGuard cfg 1 b) :
    ∃ cut,
      (persistRelOnlyCursorOf cfg r sm .iter1Reset).prepare (persistLaunchArgs r sm) b = some cut ∧
      cut.evaluated.code = persistResetStmts cfg ∧
      cut.next = none := by
  have hs1 := persistReset_step cfg 1 b hg
  have hnx : ((persistRelOnlyCursorOf cfg r sm .iter1Reset).prepare (persistLaunchArgs r sm) b).map
      (fun c => (c.evaluated.code, c.next)) = some (persistResetStmts cfg, none) := by
    rcases cfg with ⟨P, hP, tc, BK, hBK, K, E, sam, sak, sbe, sbk, sbn, addrOf⟩
    cases htc
    fin_cases r <;> fin_cases sm
    all_goals
      conv_lhs => arg 2; step_code hs1
      rfl'
  cases h : (persistRelOnlyCursorOf cfg r sm .iter1Reset).prepare (persistLaunchArgs r sm) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-! ### Section 7: Audit (`#axiomsClean` + `#print_trust_assumptions` 100% N/N Parity) -/

#axiomsClean le_cdiv_mul
#axiomsClean pLaneGemmSum_eq_exact
#axiomsClean scaledPersistGemmVal_eq_exact
#axiomsClean persistMain_run
#axiomsClean persistAfterCounter_step_and_foot
#axiomsClean persistBeforeBarrier_step_and_foot
#axiomsClean persistReset_step
#axiomsClean persistReset_foot
#axiomsClean persistStart_step_and_foot
#axiomsClean persistIter0FirstTwo_step_and_foot
#axiomsClean persistIter0ResetTwo_step_and_foot
#axiomsClean persist_start_prepare
#axiomsClean persist_iter0AfterFirst_one_prepare
#axiomsClean persist_iter0AfterFirst_two_prepare
#axiomsClean persist_iter0AfterLast_prepare
#axiomsClean persist_iter0Reset_one_prepare
#axiomsClean persist_iter0Reset_two_prepare
#axiomsClean persist_iter1AfterFirst_prepare
#axiomsClean persist_iter1AfterLast_prepare
#axiomsClean persist_iter1Reset_prepare
#axiomsClean persistRelOnly_start_prepare
#axiomsClean persistRelOnly_iter0AfterFirst_one_prepare
#axiomsClean persistRelOnly_iter0AfterFirst_two_prepare
#axiomsClean persistRelOnly_iter0AfterLast_prepare
#axiomsClean persistRelOnly_iter0Reset_one_prepare
#axiomsClean persistRelOnly_iter0Reset_two_prepare
#axiomsClean persistRelOnly_iter1AfterFirst_prepare
#axiomsClean persistRelOnly_iter1AfterLast_prepare
#axiomsClean persistRelOnly_iter1Reset_prepare

/--
info: Trust assumptions used by le_cdiv_mul:
  none
-/
#guard_msgs in #print_trust_assumptions le_cdiv_mul
/--
info: Trust assumptions used by pLaneGemmSum_eq_exact:
  none
-/
#guard_msgs in #print_trust_assumptions pLaneGemmSum_eq_exact
/--
info: Trust assumptions used by scaledPersistGemmVal_eq_exact:
  none
-/
#guard_msgs in #print_trust_assumptions scaledPersistGemmVal_eq_exact
/--
info: Trust assumptions used by persistMain_run:
  none
-/
#guard_msgs in #print_trust_assumptions persistMain_run
/--
info: Trust assumptions used by persistAfterCounter_step_and_foot:
  none
-/
#guard_msgs in #print_trust_assumptions persistAfterCounter_step_and_foot
/--
info: Trust assumptions used by persistBeforeBarrier_step_and_foot:
  none
-/
#guard_msgs in #print_trust_assumptions persistBeforeBarrier_step_and_foot
/--
info: Trust assumptions used by persistReset_step:
  none
-/
#guard_msgs in #print_trust_assumptions persistReset_step
/--
info: Trust assumptions used by persistReset_foot:
  none
-/
#guard_msgs in #print_trust_assumptions persistReset_foot
/--
info: Trust assumptions used by persistStart_step_and_foot:
  none
-/
#guard_msgs in #print_trust_assumptions persistStart_step_and_foot
/--
info: Trust assumptions used by persistIter0FirstTwo_step_and_foot:
  none
-/
#guard_msgs in #print_trust_assumptions persistIter0FirstTwo_step_and_foot
/--
info: Trust assumptions used by persistIter0ResetTwo_step_and_foot:
  none
-/
#guard_msgs in #print_trust_assumptions persistIter0ResetTwo_step_and_foot
/--
info: Trust assumptions used by persist_start_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_start_prepare
/--
info: Trust assumptions used by persist_iter0AfterFirst_one_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter0AfterFirst_one_prepare
/--
info: Trust assumptions used by persist_iter0AfterFirst_two_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter0AfterFirst_two_prepare
/--
info: Trust assumptions used by persist_iter0AfterLast_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter0AfterLast_prepare
/--
info: Trust assumptions used by persist_iter0Reset_one_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter0Reset_one_prepare
/--
info: Trust assumptions used by persist_iter0Reset_two_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter0Reset_two_prepare
/--
info: Trust assumptions used by persist_iter1AfterFirst_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter1AfterFirst_prepare
/--
info: Trust assumptions used by persist_iter1AfterLast_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter1AfterLast_prepare
/--
info: Trust assumptions used by persist_iter1Reset_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persist_iter1Reset_prepare
/--
info: Trust assumptions used by persistRelOnly_start_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_start_prepare
/--
info: Trust assumptions used by persistRelOnly_iter0AfterFirst_one_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter0AfterFirst_one_prepare
/--
info: Trust assumptions used by persistRelOnly_iter0AfterFirst_two_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter0AfterFirst_two_prepare
/--
info: Trust assumptions used by persistRelOnly_iter0AfterLast_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter0AfterLast_prepare
/--
info: Trust assumptions used by persistRelOnly_iter0Reset_one_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter0Reset_one_prepare
/--
info: Trust assumptions used by persistRelOnly_iter0Reset_two_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter0Reset_two_prepare
/--
info: Trust assumptions used by persistRelOnly_iter1AfterFirst_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter1AfterFirst_prepare
/--
info: Trust assumptions used by persistRelOnly_iter1AfterLast_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter1AfterLast_prepare
/--
info: Trust assumptions used by persistRelOnly_iter1Reset_prepare:
  none
-/
#guard_msgs in #print_trust_assumptions persistRelOnly_iter1Reset_prepare

end
end VeriTile.Bench.MoeReduceAR.PersistentProducer
