-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:326-405
-- Licence: MIT
-- Changes: transcribed to Lean; compiled BF16 elected-thread specialization of the repaired `moe_gather_ar_grouped_gemm_kernel` (`moe_reduce_ar_fixed.py:352-404`, omitting unused `tid(0)` at 356 and A14 whole-CTA `tid(axis=0)/__syncthreads()/if thread_idx == 0:` wrapper at 398-400) with parametric `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `K`, strides, and `A_scale_ptr` address word, plus symbolic execution and footprint proofs.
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

/-! # Compiled GEMM Body of the D5 Producer Kernel (`moe_gather_ar_grouped_gemm_kernel`, `#1517` Part 3)

Replaces the hand-written typed store (`gemmTileStmt`) of `UnifiedScaledLaunch.lean` with the
**compiled Triton grouped-GEMM producer body** of `moe_gather_ar_grouped_gemm_kernel`
(`moe_reduce_ar_fixed.py:352-404`, BF16 elected-thread specialization, compiled under default
`tritonDist.inferImplicitRegions = true` with zero exceptions):

- `pid = tl.program_id(axis=0)`, `M = tl.load(M_ptr)`, `num_block_m = tl.cdiv(M, BLOCK_SIZE_M)`,
  `num_block_n = tl.cdiv(N, BLOCK_SIZE_N)`, early return `if pid >= num_block_m * num_block_n: return`;
- `pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)` and
  `tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)`;
- `gather_index_ptr` and `expert_index_ptr` routing loads, `token_mask = offs_gather_a < M`,
  2-D pointer grids `a_ptrs` and `b_ptrs`;
- dead `int8` dtype guard (`if A_ptr.dtype.element_ty == tl.int8: ... tl.static_assert(False, ...)`)
  folded by `with_moe_controls` to BF16 FP32-accumulator path;
- full `for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):` loop with masked BF16 loads (matching the
  pinned kernel's omission of `other=0.0`), `accumulator += tl.dot(a, b)`, and pointer advances;
- optional `if A_scale_ptr:` FP32 row scaling controlled by caller's physical pointer word `addressOf`,
  `accumulator = accumulator.to(A_ptr.dtype.element_ty)` BF16 cast, and masked `tl.store` into
  `grouped_gemm_out_ptr`;
- repaired counter publication (`atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")`),
  conditional `atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")`, and plain
  `tl.store(counter_ptr + group_id, 0)` reset.

Proves:
1. Exact `Cursor.prepare` cut characterization (`gemmProd_cut0_prepare`, `gemmProd_cut1_first_prepare`,
   `gemmProd_cut1_last_prepare`, `gemmProd_cut2_reset_prepare`) directly on `d5GemmProdBody cfg`.
2. Exact symbolic execution and read/write footprints of Cut 0 (`gemmProd_cut0_exec`,
   `gemmProd_cut0_segment`): reads only read-only input regions (`M_ptr`, `gather_index_ptr`,
   `expert_index_ptr`, `A_ptr`, `B_ptr`, and `A_scale_ptr` when non-null), writes only the producer's
   disjoint `[P]`-column slice of `grouped_gemm_out_ptr`, and stores the exact grouped-GEMM matrix
   product `∑_{k < K} A[gather[pid_m], k] * B[expert[pid_m], k, ch*P + j]` (times `A_scale` when
   enabled) whenever `BLOCK_SIZE_K ∣ K`.
3. Domain negative theorem (`laneGemmSum_tail_undef_corrupts`): when `¬ (BLOCK_SIZE_K ∣ K)`, the
   source kernel's masked loads without `other=0.0` (`moe_reduce_ar.py:382-383`) read `undef` on
   masked-off K-tail lanes and can add `+1` to the computed GEMM output tile. -/

namespace VeriTile.Bench.MoeReduceAR.CompiledGemmProducer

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

/-! ### Section 1: Compiled D5 Producer GEMM Body (BF16 Elected-Thread Specialization) -/

/-- Typed call signature for the compiled BF16 `moe_gather_ar_grouped_gemm_kernel` producer,
matching `Kernels.gatherArGemmSignature` (`A_ptr/B_ptr/C_ptr : bf16`, `A_scale_ptr : fp32`,
routing/counter/barrier pointers : `i32`, scalar dimensions and strides : `i32`). -/
def prodGemmProfile : CallSignature where
  pointers := [
    ("A_ptr", .bf16), ("B_ptr", .bf16), ("C_ptr", .bf16),
    ("A_scale_ptr", .fp32), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32), ("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [
    ("N", .i32), ("K", .i32), ("E", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 1
private def GROUP_SIZE_N : Nat := 1

/-- Compiled BF16 elected-thread body of repaired `moe_gather_ar_grouped_gemm_kernel`
(`moe_reduce_ar_fixed.py:352-404`, omitting dead `tid(0)` at 356 and A14 whole-CTA election
`tid(axis=0)/__syncthreads()/if thread_idx == 0:` at 398-400). Compiles under default
`tritonDist.inferImplicitRegions = true` with parametric `BLOCK_SIZE_N`, `BLOCK_SIZE_K`,
dimensions, strides, and caller physical address map `addressOf`. -/
def moeGatherArGroupedGemmElectedBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_N BLOCK_SIZE_K : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call prodGemmProfile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    pid = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    if pid >= num_block_m * num_block_n:
        return

    pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
    tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_gather_a = tl.load(gather_index_ptr + offs_m)
    token_mask = offs_gather_a < M

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_be = tl.load(expert_index_ptr + pid_m)
    b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    if A_ptr.dtype.element_ty == tl.int8:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        tl.static_assert(False, "int8 is not supported in this kernel, please use float16 or bfloat16")
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))

        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)

    if A_scale_ptr:
        accumulator = accumulator * tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None])
    accumulator = accumulator.to(A_ptr.dtype.element_ty)
    tl.store(c_ptrs, accumulator, mask=c_mask)

    count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
    if count == num_block_m * tiles_n_this_group - 1:
        atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
        tl.store(counter_ptr + group_id, 0)
}

/-- Unrepaired (pinned release-only counter) variant of the compiled D5 producer GEMM body,
used for the load-bearing release-only counter DRF negative control. -/
def moeGatherArGroupedGemmReleaseOnlyBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_N BLOCK_SIZE_K : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call prodGemmProfile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    pid = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    if pid >= num_block_m * num_block_n:
        return

    pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
    tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_gather_a = tl.load(gather_index_ptr + offs_m)
    token_mask = offs_gather_a < M

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_be = tl.load(expert_index_ptr + pid_m)
    b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    if A_ptr.dtype.element_ty == tl.int8:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        tl.static_assert(False, "int8 is not supported in this kernel, please use float16 or bfloat16")
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))

        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)

    if A_scale_ptr:
        accumulator = accumulator * tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None])
    accumulator = accumulator.to(A_ptr.dtype.element_ty)
    tl.store(c_ptrs, accumulator, mask=c_mask)

    count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
    if count == num_block_m * tiles_n_this_group - 1:
        atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
        tl.store(counter_ptr + group_id, 0)
}

noncomputable section

/-! ### Section 2: Launch Configuration, Actors, Addresses, and Exact AST Cuts -/

/-- Parametric geometry and layout configuration for the compiled D5 GEMM producer
composed with the `P`-CTA × `N_CHUNKS ∈ {1, 2}` consumer. -/
structure GemmConfig where
  /-- Columns per chunk (= consumer CTA count `NUM_COMM_SM = P` and `BLOCK_SIZE_N = P`). -/
  P : Nat
  hP : 0 < P
  /-- `false` → `N_CHUNKS = 1`, `true` → `N_CHUNKS = 2`. -/
  twoChunks : Bool
  /-- K-tile block size `BLOCK_SIZE_K`. -/
  BK : Nat
  hBK : 0 < BK
  /-- Contraction dimension `K`. -/
  K : Nat
  /-- Int32 non-wraparound bound for `K + BLOCK_SIZE_K`. -/
  hK32 : K + BK ≤ 2147483648
  /-- Int32 non-wraparound bound for `N = N_CHUNKS * P`. -/
  hN32 : totalCols P twoChunks < 2147483648
  /-- Number of experts (unused inside the kernel, retained in ABI). -/
  E : Nat
  /-- Row/col strides of `A_ptr` and expert/K/N strides of `B_ptr`. -/
  sam : Nat
  sak : Nat
  sbe : Nat
  sbk : Nat
  sbn : Nat
  /-- Caller physical address map controlling `if A_scale_ptr:`. -/
  addressOf : RegionName → UInt64

/-- Whether the compiled producer's `if A_scale_ptr:` branch is active. -/
def GemmConfig.hasScale (cfg : GemmConfig) : Bool :=
  cfg.addressOf "A_scale_ptr" != (0 : UInt64)

/-- Total columns `N = chunkCount twoChunks * P`. -/
abbrev GemmConfig.N (cfg : GemmConfig) : Nat := totalCols cfg.P cfg.twoChunks

theorem GemmConfig.N_pos (cfg : GemmConfig) : 0 < cfg.N := by
  have hP := cfg.hP
  unfold GemmConfig.N totalCols chunkCount
  cases cfg.twoChunks <;> simp [hP]

/-- Producer elected-thread agent for rank `r`, chunk `ch`, M-tile `k`:
grid coordinate `pid = 2 * ch + k`, matching `moe_gather_ar_grouped_gemm_kernel`'s swizzle grid.
Distinct from every consumer CTA `cta r p = .cta ⟨r, [p]⟩` by `Agent` constructor. -/
def gemmProd (cfg : GemmConfig) (r : Fin 2) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) : Agent :=
  .thread ⟨r.val, [2 * ch.val + k.val]⟩ 0 0

/-- Decode a producer grid coordinate `pid ∈ 0 .. 2 * chunkCount - 1` into `(ch, k)`. -/
def decodeGemmProdPid (twoChunks : Bool) (pid : Nat) : Option (Fin (chunkCount twoChunks) × Fin 2) :=
  if h : pid < 2 * chunkCount twoChunks then
    some (⟨pid / 2, by omega⟩, ⟨pid % 2, by omega⟩)
  else none

theorem decodeGemmProdPid_spec (twoChunks : Bool) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    decodeGemmProdPid twoChunks (2 * ch.val + k.val) = some (ch, k) := by
  unfold decodeGemmProdPid
  have hlt : 2 * ch.val + k.val < 2 * chunkCount twoChunks := by omega
  rw [dif_pos hlt]
  congr 1; apply Prod.ext <;> apply Fin.ext <;> dsimp only <;> omega

theorem decodeGemmProdPid_eq_some_iff (twoChunks : Bool) (pid : Nat)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    decodeGemmProdPid twoChunks pid = some (ch, k) ↔ pid = 2 * ch.val + k.val := by
  constructor
  · intro h
    unfold decodeGemmProdPid at h
    split_ifs at h with hlt
    · injection h with hpair
      have h1 := congrArg (fun x => x.1.val) hpair
      have h2 := congrArg (fun x => x.2.val) hpair
      dsimp only at h1 h2; omega
  · intro h; subst h; exact decodeGemmProdPid_spec twoChunks ch k

/-- Address of `M_ptr[0]` on rank `r`. -/
def mCell (r : Nat) : Addr := ⟨.global r, "M_ptr", 0⟩

/-- Read-only input region names read by the compiled GEMM producer. -/
def IsGemmInputRegion (reg : RegionName) : Prop :=
  reg = "M_ptr" ∨ reg = "gather_index_ptr" ∨ reg = "expert_index_ptr" ∨
  reg = "A_ptr" ∨ reg = "B_ptr" ∨ reg = "A_scale_ptr"

/-- Predicate on global addresses identifying read-only producer GEMM input cells. -/
def IsGemmInputAddr (q : Addr) : Prop :=
  IsGemmInputRegion q.region

/-- Concrete D5 binding of `moeGatherArGroupedGemmElectedBody` to D5's region names
(`grouped_gemm_out_ptr`, `gemm_counter`, `gemm_done_flag_ptr`). -/
def d5GemmProdBody (cfg : GemmConfig) : Body :=
  moeGatherArGroupedGemmElectedBody
    "A_ptr" "B_ptr" "grouped_gemm_out_ptr" "A_scale_ptr"
    "gather_index_ptr" "expert_index_ptr" "M_ptr"
    "gemm_counter" "gemm_done_flag_ptr"
    cfg.P cfg.BK
    (cfg.N : Int) (cfg.K : Int) (cfg.E : Int)
    (cfg.sam : Int) (cfg.sak : Int)
    (cfg.sbe : Int) (cfg.sbk : Int) (cfg.sbn : Int)
    (cfg.N : Int) 1
    cfg.addressOf

/-- Launch arguments for compiled GEMM producer `gemmProd cfg r ch k`. -/
def gemmProdArgs (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) : LaunchArgs where
  agent := gemmProd cfg r ch k
  numRanks := 2
  symmetric := RepairedSourceConsumer.isSymm
  signalRegion := fun p =>
    if p.region == "gemm_counter" || p.region == "gemm_done_flag_ptr" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Program counter for each compiled GEMM producer actor. -/
inductive GemmProdPC where
  | counter
  | afterFirst
  | afterLast
  | reset
  deriving DecidableEq

/-! #### Exact AST sub-lists of `d5GemmProdBody cfg` -/

private def gemmBranchNodes (cfg : GemmConfig) : List Node :=
  match ((d5GemmProdBody cfg).nodes[1]? : Option Node) with
  | some (.branch _ yes []) => yes
  | _ => []

private def gemmInnerBranchNodes (cfg : GemmConfig) : List Node :=
  match ((gemmBranchNodes cfg)[3]? : Option Node) with
  | some (.branch _ yes []) => yes
  | _ => []

/-- Top-level statements before the early-return guard (`pid`, `M`, `num_block_m`, `num_block_n`, `cond`). -/
def gemmTopStmts (cfg : GemmConfig) : List Stmt :=
  match ((d5GemmProdBody cfg).nodes[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Main GEMM + tile-store + `site0` operand statements inside the active-PID branch. -/
def gemmActiveStmts (cfg : GemmConfig) : List Stmt :=
  match ((gemmBranchNodes cfg)[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Statements between `site0` (counter RMW) and the `count == num_block_m * tiles_n_this_group - 1` branch. -/
def gemmAfterCounterStmts (cfg : GemmConfig) : List Stmt :=
  match ((gemmBranchNodes cfg)[2]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Operand preparation statements before `site1` (barrier RMW) inside the last-arriver branch. -/
def gemmBeforeBarrierStmts (cfg : GemmConfig) : List Stmt :=
  match ((gemmInnerBranchNodes cfg)[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Plain `tl.store(gemm_counter + group_id, 0)` reset statement after `site1`. -/
def gemmResetStmts (cfg : GemmConfig) : List Stmt :=
  match ((gemmInnerBranchNodes cfg)[2]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Complete Cut 0 statement list executed by an active producer (`pid < num_block_m * num_block_n`). -/
def gemmCut0Code (cfg : GemmConfig) : List Stmt :=
  gemmTopStmts cfg ++ gemmActiveStmts cfg

/-- Continuation cursor immediately after `site0` (the GPU `acq_rel` counter RMW). -/
def gemmAfterCounterCursor (cfg : GemmConfig) : Cursor :=
  { work := [.code ((gemmBranchNodes cfg).drop 2), .code []] }

/-- Continuation cursor when the producer is NOT the last arriver (`old = 0`). -/
def gemmAfterFirstCursor (cfg : GemmConfig) (r : Fin 2) (ch : Nat) : Cursor :=
  (gemmAfterCounterCursor cfg).resume (gProdCounter r ch) [some (.of .nat 0)]

/-- Continuation cursor when the producer IS the last arriver (`old = 1`). -/
def gemmAfterLastCursor (cfg : GemmConfig) (r : Fin 2) (ch : Nat) : Cursor :=
  (gemmAfterCounterCursor cfg).resume (gProdCounter r ch) [some (.of .nat 1)]

/-- Continuation cursor immediately after `site1` (the SYS `release` barrier RMW). -/
def gemmAfterBarrierCursor (cfg : GemmConfig) : Cursor :=
  { work := [.code ((gemmInnerBranchNodes cfg).drop 2), .code [], .code []] }

/-- Continuation cursor for the post-barrier plain `gemm_counter[ch] := 0` reset. -/
def gemmResetCursor (cfg : GemmConfig) (r : Fin 2) (ch : Nat) : Cursor :=
  (gemmAfterBarrierCursor cfg).resume (gProdBarrier r ch) [some (.of .nat 0)]

/-- Compiled `d5GemmProdBody cfg` cursor corresponding to each `GemmProdPC`. -/
def gemmCursorOf (cfg : GemmConfig) (r : Fin 2) (ch : Nat) : GemmProdPC → Cursor
  | .counter => (d5GemmProdBody cfg).start
  | .afterFirst => gemmAfterFirstCursor cfg r ch
  | .afterLast => gemmAfterLastCursor cfg r ch
  | .reset => gemmResetCursor cfg r ch

/-! ### Section 3: Mathematical Grouped-GEMM Specification & K-Tail Negative Lemma -/

/-- Read a BF16 memory cell as a real number (matching `Op.load .bf16`). -/
def bf16MemVal (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  FloatDType.bf16.storeValue (s.readMemValue .bf16 reg off)

/-- Read an FP32 memory cell as a real number (matching `Op.load .fp32`). -/
def fp32MemVal (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  FloatDType.real.storeValue (s.readMemValue .real reg off)

/-- Read an int32 table entry from memory. -/
def i32MemVal (s : BlockState) (reg : RegionName) (off : Nat) : Int :=
  s.readMemValue .int reg off

theorem readMemValue_bf16 (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .bf16 reg off = some (bf16MemVal s reg off) := by
  unfold bf16MemVal
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

theorem readMemValue_real (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .real reg off = some (fp32MemVal s reg off) := by
  unfold fp32MemVal
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

theorem bf16MemVal_congr {s t : BlockState} (h : s.mem = t.mem) :
    bf16MemVal s = bf16MemVal t := by
  funext r o; simp only [bf16MemVal, BlockState.readMemValue, BlockState.readMemAs, h]

theorem fp32MemVal_congr {s t : BlockState} (h : s.mem = t.mem) :
    fp32MemVal s = fp32MemVal t := by
  funext r o; simp only [fp32MemVal, BlockState.readMemValue, BlockState.readMemAs, h]

/-- Key `t` of `A` row `row` as the masked load without `other` (`moe_reduce_ar.py:382`) reads it. -/
def laneA (s : BlockState) (cfg : GemmConfig) (row t : Nat) : ℝ :=
  if t < cfg.K then bf16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak)
  else s.undef "A_ptr" (row * cfg.sam + t * cfg.sak)

/-- Key `t` of `B` expert `e`, column `col` as the masked load without `other` (`moe_reduce_ar.py:383`) reads it. -/
def laneB (s : BlockState) (cfg : GemmConfig) (e col t : Nat) : ℝ :=
  if t < cfg.K then bf16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk + col * cfg.sbn)
  else s.undef "B_ptr" (e * cfg.sbe + t * cfg.sbk + col * cfg.sbn)

/-- Exact sum accumulated by the `for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):` loop
(including masked-off tail lanes when `¬ (BK ∣ K)`). -/
def laneGemmSum (s : BlockState) (cfg : GemmConfig) (row e col : Nat) : ℝ :=
  ∑ t ∈ Finset.range (cdiv cfg.K cfg.BK * cfg.BK),
    laneA s cfg row t * laneB s cfg e col t

/-- Pure mathematical grouped-GEMM dot product over `0 ≤ t < K` (no `undef` dependence). -/
def exactGemmSum (s : BlockState) (cfg : GemmConfig) (row e col : Nat) : ℝ :=
  ∑ t ∈ Finset.range cfg.K,
    bf16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak) *
    bf16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk + col * cfg.sbn)

/-- Scaled (if `cfg.hasScale`) or unscaled lane output computed by the compiled producer. -/
def scaledLaneGemmVal (s : BlockState) (cfg : GemmConfig) (row e col : Nat) : ℝ :=
  if cfg.hasScale then laneGemmSum s cfg row e col * fp32MemVal s "A_scale_ptr" row
  else laneGemmSum s cfg row e col

/-- Scaled (if `cfg.hasScale`) or unscaled exact grouped-GEMM reference output. -/
def scaledExactGemmVal (s : BlockState) (cfg : GemmConfig) (row e col : Nat) : ℝ :=
  if cfg.hasScale then exactGemmSum s cfg row e col * fp32MemVal s "A_scale_ptr" row
  else exactGemmSum s cfg row e col

theorem cdiv_mul_of_dvd {K BK : Nat} (hBK : 0 < BK) (hdvd : BK ∣ K) :
    cdiv K BK * BK = K := by
  obtain ⟨q, hq⟩ := hdvd
  unfold cdiv
  rw [hq, show BK * q + BK - 1 = (BK - 1) + BK * q by omega,
      Nat.add_mul_div_left _ _ hBK, Nat.div_eq_of_lt (by omega), Nat.zero_add, Nat.mul_comm]

theorem lt_cdiv_mul_of_not_dvd {K BK : Nat} (hBK : 0 < BK) (hndvd : ¬ BK ∣ K) :
    K < cdiv K BK * BK := by
  have hs : K % BK ≠ 0 := fun h0 => hndvd (Nat.dvd_of_mod_eq_zero h0)
  have hdm := Nat.div_add_mod K BK
  have hlt := Nat.mod_lt K hBK
  unfold cdiv
  generalize K / BK = q at hdm
  generalize K % BK = r at hs hdm hlt
  rw [show K + BK - 1 = (r - 1) + BK * (q + 1) by rw [Nat.mul_add]; omega,
      Nat.add_mul_div_left _ _ hBK, Nat.div_eq_of_lt (by omega), Nat.zero_add, Nat.add_mul,
      Nat.one_mul, Nat.mul_comm]
  omega

/-- When `BLOCK_SIZE_K ∣ K`, `laneGemmSum` equals `exactGemmSum` identically for every
undefined-value oracle `s.undef`. -/
theorem laneGemmSum_eq_exact (s : BlockState) (cfg : GemmConfig) (hdvd : cfg.BK ∣ cfg.K)
    (row e col : Nat) :
    laneGemmSum s cfg row e col = exactGemmSum s cfg row e col := by
  unfold laneGemmSum exactGemmSum
  rw [cdiv_mul_of_dvd cfg.hBK hdvd]
  refine Finset.sum_congr rfl fun t ht => ?_
  have hlt : t < cfg.K := Finset.mem_range.mp ht
  simp [laneA, laneB, hlt]

theorem scaledLaneGemmVal_eq_exact (s : BlockState) (cfg : GemmConfig) (hdvd : cfg.BK ∣ cfg.K)
    (row e col : Nat) :
    scaledLaneGemmVal s cfg row e col = scaledExactGemmVal s cfg row e col := by
  unfold scaledLaneGemmVal scaledExactGemmVal
  rw [laneGemmSum_eq_exact s cfg hdvd row e col]

/-- Domain negative theorem on `moe_gather_ar_grouped_gemm_kernel`'s K-loop:
when `¬ (BLOCK_SIZE_K ∣ K)` and `0 < cfg.sak`, `0 < cfg.sbk`, setting `undef = 1` at the first
masked-off tail key `t = K` (and `0` elsewhere) adds `+1` to the computed GEMM sum, because
`moe_reduce_ar.py:382-383` omits `other=0.0` on its masked `A`/`B` loads. -/
theorem laneGemmSum_tail_undef_corrupts (s : BlockState) (cfg : GemmConfig)
    (hndvd : ¬ cfg.BK ∣ cfg.K) (hsak : 0 < cfg.sak) (hsbk : 0 < cfg.sbk)
    (row e col : Nat) :
    let u : RegionName → Nat → ℝ := fun reg off =>
      if (reg = "A_ptr" ∧ off = row * cfg.sam + cfg.K * cfg.sak) ∨
         (reg = "B_ptr" ∧ off = e * cfg.sbe + cfg.K * cfg.sbk + col * cfg.sbn)
      then 1 else 0
    laneGemmSum { s with undef := u } cfg row e col = exactGemmSum s cfg row e col + 1 := by
  intro u
  unfold laneGemmSum exactGemmSum
  obtain ⟨d, hd⟩ : ∃ d, cdiv cfg.K cfg.BK * cfg.BK = cfg.K + (d + 1) :=
    ⟨cdiv cfg.K cfg.BK * cfg.BK - cfg.K - 1,
     by have := lt_cdiv_mul_of_not_dvd cfg.hBK hndvd; omega⟩
  rw [hd, Finset.sum_range_add]
  have hpre : ∑ t ∈ Finset.range cfg.K,
      laneA { s with undef := u } cfg row t * laneB { s with undef := u } cfg e col t =
      ∑ t ∈ Finset.range cfg.K,
        bf16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak) *
        bf16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk + col * cfg.sbn) := by
    refine Finset.sum_congr rfl fun t ht => ?_
    have hlt : t < cfg.K := Finset.mem_range.mp ht
    simp [laneA, laneB, hlt, bf16MemVal, BlockState.readMemValue, BlockState.readMemAs]
  rw [hpre]
  congr 1
  rw [Finset.sum_range_succ']
  have hrest : ∑ x ∈ Finset.range d,
      laneA { s with undef := u } cfg row (cfg.K + (x + 1)) *
      laneB { s with undef := u } cfg e col (cfg.K + (x + 1)) = 0 := by
    refine Finset.sum_eq_zero fun x _ => ?_
    have hneA : row * cfg.sam + (cfg.K + (x + 1)) * cfg.sak ≠ row * cfg.sam + cfg.K * cfg.sak := by
      have : (cfg.K + (x + 1)) * cfg.sak = cfg.K * cfg.sak + (x + 1) * cfg.sak := by ring
      have : 0 < (x + 1) * cfg.sak := Nat.mul_pos (Nat.succ_pos x) hsak
      omega
    have hA0 : laneA { s with undef := u } cfg row (cfg.K + (x + 1)) = 0 := by
      unfold laneA
      rw [if_neg (by omega)]
      simp [u, hneA, Nat.ne_of_gt hsak]
    rw [hA0, zero_mul]
  rw [hrest, zero_add]
  have hA1 : laneA { s with undef := u } cfg row cfg.K = 1 := by
    unfold laneA; rw [if_neg (by omega)]; simp [u]
  have hB1 : laneB { s with undef := u } cfg e col cfg.K = 1 := by
    unfold laneB; rw [if_neg (by omega)]; simp [u]
  simp [hA1, hB1]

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

private theorem ev_constInt (v : Int) (s : BlockState) : evalOp (.constInt v) s = some (Tile.scalar v) := by
  rw [evalOp]

private theorem ev_constBool (v : Bool) (s : BlockState) : evalOp (.constBool v) s = some (Tile.scalar v) := by
  rw [evalOp]

private theorem ev_programId (ax : Nat) (s : BlockState) :
    evalOp (.programId ax) s = some (Tile.scalar (s.pids ax)) := by
  rw [evalOp]

private theorem ev_ge {d : TileDType} {a b sh : TileShape} (h : ComparableDType d) (bc : Broadcast a b sh)
    (x : Op d a) (y : Op d b) (s : BlockState) :
    evalOp (.ge h bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some (Tile.cop h.ge bc vx vy) := by
  rw [evalOp] <;> rfl

private theorem ev_lt {d : TileDType} {a b sh : TileShape} (h : ComparableDType d) (bc : Broadcast a b sh)
    (x : Op d a) (y : Op d b) (s : BlockState) :
    evalOp (.lt h bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some (Tile.cop h.lt bc vx vy) := by
  rw [evalOp] <;> rfl

private theorem ev_boolNot {sh : TileShape} (x : Op .bool sh) (s : BlockState) :
    evalOp (.boolNot x) s = (evalOp x s).bind fun v => some ⟨fun i => !(v.data i)⟩ := by
  rw [evalOp] <;> rfl

private theorem ev_boolAnd {a b sh : TileShape} (bc : Broadcast a b sh) (x : Op .bool a) (y : Op .bool b)
    (s : BlockState) :
    evalOp (.boolAnd bc x y) s = (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
      some (Tile.bop (fun p q : Bool => p && q) bc vx vy) := by
  rw [evalOp] <;> rfl

private theorem ev_where {d : TileDType} {sh : TileShape} (c : Op .bool sh) (a b : Op d sh) (s : BlockState) :
    evalOp (.where c a b) s =
      (evalOp c s).bind fun vc => (evalOp a s).bind fun va => (evalOp b s).bind fun vb =>
        some (Tile.select vc va vb) := by
  rw [evalOp] <;> rfl

private theorem ev_tritonDiv_int {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.tritonDiv .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop Int.tdiv bc vx vy) := by
  exact eval_truncDiv bc x y s

private theorem ev_tritonMod_int {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.tritonMod .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop Int.tmod bc vx vy) := by
  exact eval_truncMod bc x y s

private theorem ev_remap {d : TileDType} {sh out : TileShape} (map : TileIndex out → TileIndex sh)
    (x : Op d sh) (s : BlockState) :
    evalOp (.remap out map x) s = (evalOp x s).bind fun v => some (Tile.remap map v) := by
  rw [evalOp] <;> rfl

private theorem ev_withPrecision {sh : TileShape} (p : IndexComputePrecision) (x : Op .real sh)
    (s : BlockState) : evalOp (.withPrecision .real p x) s = evalOp x s := by
  rw [evalOp] <;> rfl

private theorem ev_castFloat {src dst : FloatDType} {sh : TileShape} (x : Op src.toTileDType sh)
    (s : BlockState) :
    evalOp (.castFloat src dst x) s = (evalOp x s).bind fun v =>
      some ⟨fun i => FloatDType.cast src dst (v.data i)⟩ :=
  evalOp_castFloat src dst x s

private theorem ev_castFloat_real {sh : TileShape} (x : Op FloatDType.fp32.toTileDType sh) (s : BlockState) :
    @evalOp .real sh (Op.castFloat .fp32 .real x) s =
      (evalOp x s).bind fun v => some ⟨fun i => FloatDType.cast .fp32 .real (v.data i)⟩ :=
  evalOp_castFloat .fp32 .real x s

private theorem ev_dot_bf16 {M K N : Nat} (a : Op .bf16 [M, K]) (b : Op .bf16 [K, N]) (o : DotOptions)
    (s : BlockState) :
    @evalOp FloatDType.fp32.toTileDType [M, N] (.dotTyped .bf16 .bf16 .fp32 (batch := []) a b o) s =
      (evalOp a s).bind fun va => (evalOp b s).bind fun vb => some ⟨fun i =>
        FloatDType.cast .real .fp32 ((Tile.dot [] (M := M) (K := K) (N := N)
          ⟨fun j => FloatDType.cast .bf16 .real (va.data j)⟩
          ⟨fun j => FloatDType.cast .bf16 .real (vb.data j)⟩).data i)⟩ :=
  evalOp_dotTyped .bf16 .bf16 .fp32 [] a b s o

private theorem ev_load_bf16_ptr {sh : TileShape} (p : Op .ptr sh) (m : Op .bool sh) (s : BlockState) :
    evalOp (.load .bf16 (.ptr p) (.mask m)) s = (evalOp p s).bind fun ps =>
      (evalOp m s).bind fun ms => some ⟨fun i =>
        if ms.data i then s.readMemValue .bf16 (ps.data i).1 (ps.data i).2
        else FloatDType.bf16.ofReal (s.undef (ps.data i).1 (ps.data i).2)⟩ := by
  rw [evalOp]
  cases hp : evalOp p s <;> cases hm : evalOp m s <;> simp [hm]

private theorem ev_load_real_region_mask {sh : TileShape} (reg : Region .real) (off : Op .nat sh)
    (m : Op .bool sh) (s : BlockState) :
    evalOp (.load .real (.region reg off) (.mask m)) s = (evalOp off s).bind fun os =>
      (evalOp m s).bind fun ms => some ⟨fun i =>
        if ms.data i then s.readMemValue .real reg (os.data i)
        else FloatDType.real.ofReal (s.undef reg (os.data i))⟩ := by
  rw [evalOp]
  cases ho : evalOp off s <;> cases hm : evalOp m s <;> simp [hm]

private theorem ev_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨1, by simp⟩ v) :=
  evalOp_expandDim _ _ _

private theorem ev_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨0, by simp⟩ v) :=
  evalOp_expandDim _ _ _

private theorem ev_cni_row {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @evalOp .int [1, n] (@Op.castNatToInt (TileShape.insertAxis [n] ⟨0, by simp⟩ 1)
      (Op.expandDim ⟨0, by simp⟩ x)) s =
      (@evalOp .nat (TileShape.insertAxis [n] ⟨0, by simp⟩ 1) (Op.expandDim ⟨0, by simp⟩ x) s).bind
        fun v => some ⟨fun i => Int.ofNat (v.data i)⟩ :=
  ev_castNatToInt _ s

private theorem ev_cni_col {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @evalOp .int [n, 1] (@Op.castNatToInt (TileShape.insertAxis [n] ⟨1, by simp⟩ 1)
      (Op.expandDim ⟨1, by simp⟩ x)) s =
      (@evalOp .nat (TileShape.insertAxis [n] ⟨1, by simp⟩ 1) (Op.expandDim ⟨1, by simp⟩ x) s).bind
        fun v => some ⟨fun i => Int.ofNat (v.data i)⟩ :=
  ev_castNatToInt _ s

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
      simp [Foot.seq, Set.union_assoc]

/-- Pointer tile shifted by `d` elements. -/
private def shiftPtr {sh : TileShape} (p : Tile .ptr sh) (d : Nat) : Tile .ptr sh :=
  ⟨fun x => ((p.data x).1, (p.data x).2 + d)⟩

private theorem shiftPtr_zero {sh : TileShape} (p : Tile .ptr sh) : shiftPtr p 0 = p := by
  apply Tile.ext; intro x; simp [shiftPtr]

private theorem step_advancePtr (s : BlockState) (nm : RegName) (X Y BK st d : Nat) (P : Tile .ptr [X, Y])
    (hP : s.regs .ptr [X, Y] nm = some (shiftPtr P d)) :
    stepStmt (.assign .ptr [X, Y] nm (.ptrAdd .scalarR (.ref .ptr [X, Y] nm)
      (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt (st : Int))).castIntToNat)) s =
      some (s.setReg nm .ptr [X, Y] (shiftPtr P (d + BK * st))) := by
  apply stepStmt_assign_eq_some
  rw [evalOp_ptrAdd, evalOp_ref, hP, ev_castIntToNat, evalOp_mul, ev_castNatToInt, evalOp_constNat,
      ev_constInt]
  apply congrArg some
  apply Tile.ext
  intro x
  show ((P.data x).1, (P.data x).2 + d + ((BK : Int) * (st : Int)).toNat) =
    ((P.data x).1, (P.data x).2 + (d + BK * st))
  rw [toNat_eq (y := BK * st) (by push_cast; ring), Nat.add_assoc]

private theorem forRangeInt_run (body : List Stmt) (stop : Nat) (Inv : Nat → BlockState → Prop)
    (hstep : ∀ n s, n < stop → Inv n s → ∃ s',
      stepStmts body (s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))) = some s' ∧
        Inv (n + 1) s') :
    ∀ m n s, n + m = stop → Inv n s → ∃ s',
      stepForRangeIntAux "vt_range_index0" (n : Int) (stop : Int) 1 body s = some s' ∧ Inv stop s' := by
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
  | cons hd tl ih =>
    intro s h
    rw [List.foldl_cons, ih _ (fun x hx => h x (List.mem_cons_of_mem _ hx)), hf]
    by_cases hm : mask hd = Bool.true
    · rw [if_pos hm]
      show (if r = region ∧ o = ofn hd then _ else s.mem r o) = s.mem r o
      rw [if_neg (h hd List.mem_cons_self hm)]
    · rw [if_neg hm]

private theorem foldl_bf16_meta {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → TileCarrier .bf16) (mask : α → Bool)
    (hf : ∀ acc x, f acc x = if mask x then acc.writeMemTyped .bf16 region (ofn x) (vfn x) else acc)
    (l : List α) (s : BlockState) :
    (l.foldl f s).regs = s.regs ∧ (l.foldl f s).pids = s.pids ∧
    (l.foldl f s).undef = s.undef ∧ (l.foldl f s).numPids = s.numPids := by
  induction l generalizing s with
  | nil => exact ⟨rfl, rfl, rfl, rfl⟩
  | cons hd tl ih =>
    rw [List.foldl_cons, hf]
    by_cases hm : mask hd = Bool.true
    · rw [if_pos hm]; exact ih (s.writeMemTyped .bf16 region (ofn hd) (vfn hd))
    · rw [if_neg hm]; exact ih s

private theorem foldl_bf16_at {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → TileCarrier .bf16) (mask : α → Bool)
    (hf : ∀ acc x, f acc x = if mask x then acc.writeMemTyped .bf16 region (ofn x) (vfn x) else acc)
    (l : List α) (hnd : l.Nodup) (x : α) (hx : x ∈ l) (hm : mask x = Bool.true)
    (huniq : ∀ y ∈ l, mask y = Bool.true → ofn y = ofn x → y = x) (s : BlockState) :
    (l.foldl f s).mem region (ofn x) =
      MemCell.of .bf16 (FloatDType.bf16.ofReal (FloatDType.bf16.storeValue (vfn x))) := by
  obtain ⟨l₁, l₂, rfl⟩ := List.append_of_mem hx
  rw [List.nodup_append, List.nodup_cons] at hnd
  obtain ⟨_, ⟨hx₂, _⟩, _⟩ := hnd
  rw [List.foldl_append, List.foldl_cons,
    foldl_bf16_frame f region ofn vfn mask hf region (ofn x) l₂ _ ?_, hf, if_pos hm]
  · show (if region = region ∧ ofn x = ofn x then _ else _) = _
    rw [if_pos ⟨rfl, rfl⟩]; rfl
  · intro y hy hmy ⟨_, ho⟩
    exact hx₂ (huniq y (by simp [hy]) hmy ho.symm ▸ hy)

/-! ### Section 5: Symbolic Execution & Footprints of Cut 0 (`gemmTopStmts` + `gemmActiveStmts`) -/

/-- Register guard established by Cut 0 and preserved across Cuts 1–2 (`group_id = ch`,
`num_block_m = 2`, `tiles_n_this_group = 1`). -/
def GemmProdGuard (ch : Nat) (b : BlockState) : Prop :=
  HasReg b "group_id" .int [] (Tile.scalar (ch : Int)) ∧
  HasReg b "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))

private def withGemmProdGuard (ch : Nat) (b : BlockState) : BlockState :=
  let s := b.setReg "group_id" .int [] (Tile.scalar (ch : Int))
  let s := s.setReg "num_block_m" .int [] (Tile.scalar (2 : Int))
  s.setReg "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))

private theorem setReg_idempotent {s : BlockState} {dt : TileDType} {sh : TileShape}
    {nm : RegName} {v : Tile dt sh} (h : HasReg s nm dt sh v) :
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

private theorem withGemmProdGuard_eq {ch : Nat} {b : BlockState} (h : GemmProdGuard ch b) :
    withGemmProdGuard ch b = b := by
  rcases h with ⟨h1, h2, h3⟩
  unfold withGemmProdGuard; dsimp only
  rw [setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3]

theorem gemmProdGuard_of_sameLocal {a : Agent} {ch : Nat} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    GemmProdGuard ch (σ₁.view a) ↔ GemmProdGuard ch (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  simp only [GemmProdGuard, HasReg, hr]

private theorem hasReg_setReg_same (s : BlockState) (nm : RegName) (dt : TileDType)
    (sh : TileShape) (v : Tile dt sh) :
    HasReg (s.setReg nm dt sh v) nm dt sh v := by
  refine ⟨by simp [BlockState.setReg], fun dt' sh' hne => ?_⟩
  simp only [BlockState.setReg]
  by_cases hd : dt' = dt
  · subst hd
    have hs : sh' ≠ sh := fun h => hne ⟨rfl, h⟩
    simp [hs]
  · simp [hd]

private theorem hasReg_setReg_ne {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} (v' : Tile dt' sh') (hne : nm ≠ nm')
    (h : HasReg s nm dt sh v) :
    HasReg (s.setReg nm' dt' sh' v') nm dt sh v :=
  ⟨by simpa [BlockState.setReg, hne] using h.1,
   fun dt'' sh'' hne' => by simpa [BlockState.setReg, hne] using h.2 dt'' sh'' hne'⟩

/-! #### Part 5A: Top prefix (`gemmTopStmts cfg`) -/

-- The quotation guards non-literal divisors, even when the specialization
-- makes their values constant. Keep both operands visible to opReads.
private def guardedInt (d : Op .int []) : Op .int [] :=
  .intRequire (.ne .int .nil d (.constInt 0)) d

private theorem ev_guardedInt {d : Op .int []} {s : BlockState} {x : Nat}
    (pos : 0 < x) (ev : evalOp d s = some (Tile.scalar (x : Int))) :
    evalOp (guardedInt d) s = some (Tile.scalar (x : Int)) := by
  simp [guardedInt, evalOp, ev, Tile.cop, Tile.scalar, ComparableDType.ne, TileShape.allIndices,
    Broadcast.leftIndex, Broadcast.rightIndex, pos.ne', -Tile.scalar_eta]

private theorem ev_guardedGroup (s : BlockState) :
    evalOp (guardedInt (Op.constNat 1).castNatToInt) s = some (Tile.scalar (1 : Int)) := by
  apply ev_guardedInt (x := 1) (by decide)
  rw [ev_castNatToInt, evalOp_constNat]; rfl

private theorem gemmTop_run (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (b : BlockState)
    (hpid : b.pids 0 = 2 * ch.val + k.val)
    (hM : i32MemVal b "M_ptr" 0 = 2) :
    ∃ s1, stepStmts (gemmTopStmts cfg) b = some s1 ∧
      s1.mem = b.mem ∧ s1.pids = b.pids ∧ s1.undef = b.undef ∧ s1.numPids = b.numPids ∧
      s1.regs .nat [] "pid" = some (Tile.scalar (2 * ch.val + k.val)) ∧
      s1.regs .int [] "M" = some (Tile.scalar (2 : Int)) ∧
      HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      s1.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)) ∧
      HasReg s1 "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true) ∧
      stmtsFoot (gemmTopStmts cfg) b = ({(("M_ptr" : RegionName), 0)}, ∅) := by
  have hP := cfg.hP
  have hNdiv : Int.tdiv ((cfg.N : Int) + ((cfg.P : Int) - 1)) (cfg.P : Int) = (chunkCount cfg.twoChunks : Int) := by
    have hN : cfg.N = chunkCount cfg.twoChunks * cfg.P := rfl
    rw [hN]
    have h1 : ((chunkCount cfg.twoChunks * cfg.P : Nat) : Int) + ((cfg.P : Int) - 1) =
        ((chunkCount cfg.twoChunks * cfg.P + cfg.P - 1 : Nat) : Int) := by
      have : 0 < chunkCount cfg.twoChunks := by cases cfg.twoChunks <;> simp [chunkCount]
      have : cfg.P ≤ chunkCount cfg.twoChunks * cfg.P := Nat.le_mul_of_pos_left _ this
      omega
    rw [h1, show Int.tdiv ((chunkCount cfg.twoChunks * cfg.P + cfg.P - 1 : Nat) : Int) (cfg.P : Int) =
      (((chunkCount cfg.twoChunks * cfg.P + cfg.P - 1) / cfg.P : Nat) : Int) from rfl]
    congr 1
    rw [show chunkCount cfg.twoChunks * cfg.P + cfg.P - 1 = (cfg.P - 1) + cfg.P * chunkCount cfg.twoChunks by
      have := Nat.mul_comm (chunkCount cfg.twoChunks) cfg.P; omega,
      Nat.add_mul_div_left _ _ hP, Nat.div_eq_of_lt (by omega), Nat.zero_add]
  let s1 := b.setReg "pid" .nat [] (Tile.scalar (2 * ch.val + k.val))
  let s2 := s1.setReg "M" .int [] (Tile.scalar (2 : Int))
  let s3 := s2.setReg "num_block_m" .int [] (Tile.scalar (2 : Int))
  let s4 := s3.setReg "num_block_n" .int [] (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int))
  let s5 := s4.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)
  have hst1 : stepStmt (.assign .nat [] "pid" (.programId 0)) b = some s1 := by
    apply stepStmt_assign_eq_some; rw [ev_programId, hpid]
  have hst2 : stepStmt (.assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none)) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_load_region_none, evalOp_constNat]
    apply congrArg some; apply Tile.ext; intro _
    exact hM
  have hst3 : stepStmt (.assign .int [] "num_block_m"
      (Op.intToSigned 32 (.tritonDiv .int .nil
        (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 1).castNatToInt) (.constInt 1)))
        (guardedInt (Op.intToSigned 32 (Op.constNat 1).castNatToInt))))) s2 = some s3 := by
    apply stepStmt_assign_eq_some
    have hnum : evalOp (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 1).castNatToInt) (.constInt 1))) s2 =
        some (Tile.scalar (2 : Int)) := by
      rw [eval_intToSigned, evalOp_sub, evalOp_add, evalOp_ref, BlockState.setReg_same,
          ev_castNatToInt, evalOp_constNat, ev_constInt]
      simp only [Bind.bind, Option.bind, Option.bind_some, pure]
      apply congrArg some; apply Tile.ext; intro i; cases i; decide
    have hden : evalOp (Op.intToSigned 32 (Op.constNat 1).castNatToInt) s2 =
        some (Tile.scalar (1 : Int)) := by
      rw [eval_intToSigned, ev_castNatToInt, evalOp_constNat]
      simp only [Bind.bind, Option.bind, Option.bind_some, pure]
      apply congrArg some; apply Tile.ext; intro i; cases i; decide
    rw [eval_intToSigned, Op.tritonDiv, eval_truncDiv_of_eq .nil _ _ s2 _ _ hnum (ev_guardedInt (x := 1) (by decide) hden)]
    simp only [Bind.bind, Option.bind, Option.bind_some, pure]
    apply congrArg some; apply Tile.ext; intro i; cases i; decide
  have hst4 : stepStmt (.assign .int [] "num_block_n"
      (.tritonDiv .int .nil
        (.add .int .nil (.constInt (cfg.N : Int)) (.sub .int .nil (Op.constNat cfg.P).castNatToInt (.constInt 1)))
        (Op.constNat cfg.P).castNatToInt)) s3 = some s4 := by
    apply stepStmt_assign_eq_some
    have hnum : evalOp (.add .int .nil (.constInt (cfg.N : Int)) (.sub .int .nil (Op.constNat cfg.P).castNatToInt (.constInt 1))) s3 =
        some (Tile.scalar ((cfg.N : Int) + ((cfg.P : Int) - 1))) := by
      rw [evalOp_add, ev_constInt, evalOp_sub, ev_castNatToInt, evalOp_constNat, ev_constInt]; rfl
    have hden : evalOp (Op.constNat cfg.P).castNatToInt s3 = some (Tile.scalar (cfg.P : Int)) := by
      rw [ev_castNatToInt, evalOp_constNat]; rfl
    rw [Op.tritonDiv, eval_truncDiv_of_eq .nil _ _ s3 _ _ hnum hden]
    apply congrArg some; apply Tile.ext; intro _
    exact hNdiv
  have hst5 : stepStmt (.assign .bool [] "__triton_dist_control_4_condition"
      (Op.boolNot (.ge .int .nil (Op.ref .nat [] "pid").castNatToInt
        (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))))) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    have hp4 : s4.regs .nat [] "pid" = some (Tile.scalar (2 * ch.val + k.val)) := by
      simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hm4 : s4.regs .int [] "num_block_m" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [s4, s3, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hn4 : s4.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)) :=
      BlockState.setReg_same ..
    simp only [ev_boolNot, ev_ge, ev_castNatToInt, evalOp_mul, evalOp_ref, hp4, hm4, hn4,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    have hlt : 2 * ch.val + k.val < 2 * chunkCount cfg.twoChunks := by omega
    change (!decide (((2 * ch.val + k.val : Nat) : Int) ≥ (2 : Int) * ((chunkCount cfg.twoChunks : Nat) : Int))) = Bool.true
    simp only [Bool.not_eq_true', decide_eq_false_iff_not, ge_iff_le]
    omega
  have hcode : gemmTopStmts cfg =
      [.assign .nat [] "pid" (.programId 0),
       .assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none),
       .assign .int [] "num_block_m"
         (Op.intToSigned 32 (.tritonDiv .int .nil
           (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 1).castNatToInt) (.constInt 1)))
           (guardedInt (Op.intToSigned 32 (Op.constNat 1).castNatToInt)))),
       .assign .int [] "num_block_n"
         (.tritonDiv .int .nil
           (.add .int .nil (.constInt (cfg.N : Int)) (.sub .int .nil (Op.constNat cfg.P).castNatToInt (.constInt 1)))
           (Op.constNat cfg.P).castNatToInt),
       .assign .bool [] "__triton_dist_control_4_condition"
         (Op.boolNot (.ge .int .nil (Op.ref .nat [] "pid").castNatToInt
           (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))))] := rfl
  refine ⟨s5, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hcode, stepStmts_cons_some hst1, stepStmts_cons_some hst2, stepStmts_cons_some hst3,
        stepStmts_cons_some hst4, stepStmts_cons_some hst5]; exact stepStmts.nil
  · simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [s5, s4, s3, s2, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_same ..))
  · simp (disch := decide) only [s5, s4, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact hasReg_setReg_same ..
  · rw [hcode, stmtsFoot_cons_some hst1, stmtsFoot_cons_some hst2, stmtsFoot_cons_some hst3,
        stmtsFoot_cons_some hst4, stmtsFoot_cons_some hst5]
    have hf1 : stmtFoot (.assign .nat [] "pid" (.programId 0)) b = (∅, ∅) := by
      simp [stmtFoot, opReads]
    have hf2 : stmtFoot (.assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none)) s1 =
        ({(("M_ptr" : RegionName), 0)}, ∅) := by
      apply Prod.ext
      · ext ⟨rg, off⟩
        simp only [stmtFoot, opReads, accessCells, MaskOpt.Active, evalOp_constNat, Region.cast,
          Tile.scalar, Option.some.injEq, exists_eq_left', Set.empty_union, Set.mem_setOf_eq,
          Set.mem_singleton_iff, Prod.mk.injEq, exists_const, true_and]
      · simp [stmtFoot]
    have hf3 : stmtFoot (.assign .int [] "num_block_m"
        (Op.intToSigned 32 (.tritonDiv .int .nil
          (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 1).castNatToInt) (.constInt 1)))
          (guardedInt (Op.intToSigned 32 (Op.constNat 1).castNatToInt))))) s2 = (∅, ∅) := by
      simp [stmtFoot, guardedInt, opReads, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt, Op.tritonDiv, Op.truncDiv]
    have hf4 : stmtFoot (.assign .int [] "num_block_n"
        (.tritonDiv .int .nil
          (.add .int .nil (.constInt (cfg.N : Int)) (.sub .int .nil (Op.constNat cfg.P).castNatToInt (.constInt 1)))
          (Op.constNat cfg.P).castNatToInt)) s3 = (∅, ∅) := by
      simp [stmtFoot, opReads, Op.tritonDiv, Op.truncDiv]
    have hf5 : stmtFoot (.assign .bool [] "__triton_dist_control_4_condition"
        (Op.boolNot (.ge .int .nil (Op.ref .nat [] "pid").castNatToInt
          (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))))) s4 = (∅, ∅) := by
      apply Prod.ext
      · ext x; simp only [stmtFoot]; repeat unfold opReads; simp
      · simp [stmtFoot]
    rw [hf1, hf2, hf3, hf4, hf5]
    simp [stmtsFoot, Foot.seq]

/-! #### Part 5B: K-loop symbolic execution & footprint (`for k in range(0, tl.cdiv(K, BK))`) -/

/-- `K - k * BLOCK_SIZE_K` in signed 32-bit arithmetic (`moe_reduce_ar.py:382-383`). -/
private def kRestOp (BK : Nat) (K : Int) : Op .int [] :=
  Op.intToSigned 32 (.sub .int .nil (Op.intToSigned 32 (.constInt K))
    (Op.intToSigned 32 (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt)))

private def loadAOp (BK : Nat) (K : Int) : Op .bf16 [1, BK] :=
  .load .bf16 (.ptr (.ref .ptr [1, BK] "a_ptrs"))
    (.mask (.boolAnd Broadcast.nil.consL.consR
      (Op.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask"))
      (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
        (kRestOp BK K))))

private def loadBOp (BN BK : Nat) (K : Int) : Op .bf16 [BK, BN] :=
  .load .bf16 (.ptr (.ref .ptr [BK, BN] "b_ptrs"))
    (.mask (.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
      (.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
        (kRestOp BK K))))

private def dotAccStmt (BN BK : Nat) : Stmt :=
  .assign .real [1, BN] "accumulator"
    (.add .real Broadcast.nil.consSame.consSame (.ref .real [1, BN] "accumulator")
      (.castFloat .fp32 .real
        (.dotTyped .bf16 .bf16 .fp32 (batch := []) (.ref .bf16 [1, BK] "a") (.ref .bf16 [BK, BN] "b"))))

private def kLoopBody (BN BK : Nat) (K sak sbk : Int) : List Stmt :=
  [.assign .int [] "k" (Op.intToSigned 32 (.ref .int [] "vt_range_index0")),
   .assign .bf16 [1, BK] "a" (loadAOp BK K),
   .assign .bf16 [BK, BN] "b" (loadBOp BN BK K),
   dotAccStmt BN BK,
   .assign .ptr [1, BK] "a_ptrs"
     (.ptrAdd .scalarR (.ref .ptr [1, BK] "a_ptrs")
       (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sak)).castIntToNat),
   .assign .ptr [BK, BN] "b_ptrs"
     (.ptrAdd .scalarR (.ref .ptr [BK, BN] "b_ptrs")
       (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sbk)).castIntToNat)]

private def kStopOp (BK : Nat) (K : Int) : Op .int [] :=
  Op.truncDiv .nil
    (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (.constInt K) (Op.constNat BK).castNatToInt)
      (.constInt 1)))
    (guardedInt (.constInt (Int.ofNat BK)))

private def kLoopRegs : List RegName :=
  ["vt_range_index0", "k", "a", "b", "accumulator", "a_ptrs", "b_ptrs"]

private theorem ev_kRestOp (s : BlockState) (BK K n : Nat)
    (hk : s.regs .int [] "k" = some (Tile.scalar (n : Int)))
    (hn : n * BK ≤ K) (hK : K < 2147483648) :
    evalOp (kRestOp BK K) s = some (Tile.scalar ((K : Int) - ((n * BK : Nat) : Int))) := by
  have e1 : evalOp (Op.intToSigned 32 (.constInt (K : Int))) s = some (Tile.scalar (K : Int)) := by
    rw [eval_intToSigned, ev_constInt]
    apply congrArg some; ext _
    show (BitVec.ofInt 32 (K : Int)).toInt = (K : Int)
    exact int32_id (by omega) (by omega)
  have e2 : evalOp (Op.intToSigned 32 (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt)) s =
      some (Tile.scalar ((n * BK : Nat) : Int)) := by
    rw [eval_intToSigned, evalOp_mul, evalOp_ref, hk, ev_castNatToInt, evalOp_constNat]
    apply congrArg some; ext _
    show (BitVec.ofInt 32 ((n * BK : Nat) : Int)).toInt = _
    exact int32_id (by omega) (by omega)
  rw [kRestOp, eval_intToSigned, evalOp_sub, e1, e2]
  apply congrArg some; ext _
  show (BitVec.ofInt 32 ((K : Int) - ((n * BK : Nat) : Int))).toInt = _
  exact int32_id (by omega) (by omega)

private theorem ev_kStopOp (s : BlockState) (BK K : Nat)
    (hBK : 0 < BK) (hK : K + BK ≤ 2147483648) :
    evalOp (kStopOp BK K) s = some (Tile.scalar ((cdiv K BK : Nat) : Int)) := by
  have hnum : evalOp (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (.constInt (K : Int)) (Op.constNat BK).castNatToInt) (.constInt 1))) s =
      some (Tile.scalar (((K + BK - 1 : Nat) : Int))) := by
    rw [eval_intToSigned, evalOp_sub, evalOp_add, ev_constInt, ev_castNatToInt, evalOp_constNat, ev_constInt]
    simp only [Bind.bind, Option.bind, Option.bind_some, pure]
    apply congrArg some; apply Tile.ext; intro _
    show (BitVec.ofInt 32 ((K : Int) + (BK : Int) - 1)).toInt = ((K + BK - 1 : Nat) : Int)
    rw [int32_id (by omega) (by omega)]; omega
  have hden : evalOp (.constInt (Int.ofNat BK)) s = some (Tile.scalar (BK : Int)) := ev_constInt ..
  unfold kStopOp
  rw [eval_truncDiv_of_eq .nil _ _ s _ _ hnum (ev_guardedInt hBK hden)]
  apply congrArg some; apply Tile.ext; intro _
  rfl

private def KLoopInv (s0 : BlockState) (cfg : GemmConfig) (row e chVal : Nat)
    (aP : Tile .ptr [1, cfg.BK]) (bP : Tile .ptr [cfg.BK, cfg.P]) (n : Nat) (s : BlockState) : Prop :=
  s.mem = s0.mem ∧ s.pids = s0.pids ∧ s.undef = s0.undef ∧ s.numPids = s0.numPids ∧
  (∀ d sh nm, nm ∉ kLoopRegs → s.regs d sh nm = s0.regs d sh nm) ∧
  s.regs .ptr [1, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak))) ∧
  s.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) ∧
  ∃ acc : Tile .real [1, cfg.P], s.regs .real [1, cfg.P] "accumulator" = some acc ∧
    ∀ (j : Fin cfg.P),
      acc.data (⟨0, by decide⟩, j, PUnit.unit) = some (∑ t ∈ Finset.range (n * cfg.BK),
        laneA s0 cfg row t * laneB s0 cfg e (chVal * cfg.P + j.val) t)

private theorem kLoop_iter_step (s0 : BlockState) (cfg : GemmConfig) (row e chVal : Nat)
    (aP : Tile .ptr [1, cfg.BK]) (bP : Tile .ptr [cfg.BK, cfg.P])
    (htm : s0.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩)
    (hok : s0.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val))
    (haP : ∀ (t : Fin cfg.BK), aP.data (⟨0, by decide⟩, t, PUnit.unit) = (("A_ptr" : RegionName), row * cfg.sam + t.val * cfg.sak))
    (hbP : ∀ (t : Fin cfg.BK) (j : Fin cfg.P),
      bP.data (t, j, PUnit.unit) = (("B_ptr" : RegionName), e * cfg.sbe + t.val * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn))
    (n : Nat) (hn : n < cdiv cfg.K cfg.BK) (s : BlockState)
    (hI : KLoopInv s0 cfg row e chVal aP bP n s) :
    ∃ s', stepStmts (kLoopBody cfg.P cfg.BK cfg.K cfg.sak cfg.sbk)
        (s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))) = some s' ∧
      KLoopInv s0 cfg row e chVal aP bP (n + 1) s' := by
  obtain ⟨hmem, hpids, hund, hnp, hfr, haR, hbR, acc, haccR, hacc⟩ := hI
  have hBK := cfg.hBK
  have hK32 := cfg.hK32
  have hnK : n * cfg.BK < cfg.K := by
    unfold cdiv at hn
    have h1 := (Nat.le_div_iff_mul_le hBK).mp (Nat.succ_le_of_lt hn)
    rw [Nat.succ_mul] at h1; omega
  have hn32 : n < 2147483648 := by
    have := Nat.le_mul_of_pos_right n hBK; omega
  have htmS : s.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ :=
    (hfr _ _ _ (by simp [kLoopRegs])).trans htm
  have hokS : s.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) :=
    (hfr _ _ _ (by simp [kLoopRegs])).trans hok
  let s1 := s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))
  let s2 := s1.setReg "k" .int [] (Tile.scalar (n : Int))
  have h1 : stepStmt (.assign .int [] "k" (Op.intToSigned 32 (.ref .int [] "vt_range_index0"))) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [eval_intToSigned, evalOp_ref_setReg_same]
    apply congrArg some; ext _
    show (BitVec.ofInt 32 (n : Int)).toInt = (n : Int)
    exact int32_id (by omega) (by omega)
  have hk2 : s2.regs .int [] "k" = some (Tile.scalar (n : Int)) := BlockState.setReg_same ..
  have htm2 : s2.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, htmS]
  have hok2 : s2.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, hokS]
  have haR2 : s2.regs .ptr [1, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak))) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, haR]
  have hbR2 : s2.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, hbR]
  have hrest := ev_kRestOp s2 cfg.BK cfg.K n hk2 hnK.le (by omega)
  have hmv : bf16MemVal s2 = bf16MemVal s0 := bf16MemVal_congr hmem
  -- A load
  obtain ⟨A, hA, hAd⟩ : ∃ A : Tile .bf16 [1, cfg.BK], evalOp (loadAOp cfg.BK cfg.K) s2 = some A ∧
      ∀ (t : Fin cfg.BK), A.data (⟨0, by decide⟩, t, PUnit.unit) = some (laneA s0 cfg row (n * cfg.BK + t.val)) := by
    refine ⟨_, by simp only [loadAOp, ev_load_bf16_ptr, evalOp_ref, haR2, ev_boolAnd, ev_expand_col,
      ev_expand_row, htm2, ev_lt, ev_cni_row, evalOp_expandDim, hok2, hrest, Option.bind_some] <;> rfl, ?_⟩
    intro t
    have hp := haP t
    show (if (Bool.true && decide (((t : Nat) : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int))) = Bool.true
        then s2.readMemValue .bf16 ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (⟨0, by decide⟩, t, PUnit.unit)).1
          ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (⟨0, by decide⟩, t, PUnit.unit)).2
        else FloatDType.bf16.ofReal (s2.undef ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (⟨0, by decide⟩, t, PUnit.unit)).1
          ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (⟨0, by decide⟩, t, PUnit.unit)).2)) = _
    simp only [shiftPtr, hp, Bool.true_and, decide_eq_true_eq, readMemValue_bf16, hmv, hund, laneA]
    have haddr : row * cfg.sam + t.val * cfg.sak + n * (cfg.BK * cfg.sak) =
        row * cfg.sam + (n * cfg.BK + t.val) * cfg.sak := by ring
    rw [haddr]
    by_cases hc : n * cfg.BK + t.val < cfg.K
    · rw [if_pos (by omega), if_pos hc]
    · rw [if_neg (by omega), if_neg hc]; simp [s2, s1, hund, FloatDType.ofReal]
  let s3 := s2.setReg "a" .bf16 [1, cfg.BK] A
  have h3 : stepStmt (.assign .bf16 [1, cfg.BK] "a" (loadAOp cfg.BK cfg.K)) s2 = some s3 :=
    stepStmt_assign_eq_some hA
  have hk3 : s3.regs .int [] "k" = some (Tile.scalar (n : Int)) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hk2]
  have hok3 : s3.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hok2]
  have hbR3 : s3.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hbR2]
  have hrest3 := ev_kRestOp s3 cfg.BK cfg.K n hk3 hnK.le (by omega)
  have hmv3 : bf16MemVal s3 = bf16MemVal s0 := bf16MemVal_congr hmem
  -- B load
  obtain ⟨B, hB, hBd⟩ : ∃ B : Tile .bf16 [cfg.BK, cfg.P], evalOp (loadBOp cfg.P cfg.BK cfg.K) s3 = some B ∧
      ∀ (t : Fin cfg.BK) (j : Fin cfg.P),
        B.data (t, j, PUnit.unit) = some (laneB s0 cfg e (chVal * cfg.P + j.val) (n * cfg.BK + t.val)) := by
    refine ⟨_, by simp only [loadBOp, ev_load_bf16_ptr, evalOp_ref, hbR3, ev_remap, ev_expand_col,
      ev_lt, ev_cni_col, evalOp_expandDim, hok3, hrest3, Option.bind_some] <;> rfl, ?_⟩
    intro t j
    have hp := hbP t j
    show (if decide (((t : Nat) : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.true
        then s3.readMemValue .bf16 ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, j, PUnit.unit)).1
          ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, j, PUnit.unit)).2
        else FloatDType.bf16.ofReal (s3.undef ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, j, PUnit.unit)).1
          ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, j, PUnit.unit)).2)) = _
    simp only [shiftPtr, hp, decide_eq_true_eq, readMemValue_bf16, hmv3, hund, laneB]
    have haddr : e * cfg.sbe + t.val * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn + n * (cfg.BK * cfg.sbk) =
        e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk + (chVal * cfg.P + j.val) * cfg.sbn := by ring
    rw [haddr]
    by_cases hc : n * cfg.BK + t.val < cfg.K
    · rw [if_pos (by omega), if_pos hc]
    · rw [if_neg (by omega), if_neg hc]; simp [s3, s2, s1, hund, FloatDType.ofReal]
  let s4 := s3.setReg "b" .bf16 [cfg.BK, cfg.P] B
  have h4 : stepStmt (.assign .bf16 [cfg.BK, cfg.P] "b" (loadBOp cfg.P cfg.BK cfg.K)) s3 = some s4 :=
    stepStmt_assign_eq_some hB
  have hA4 : s4.regs .bf16 [1, cfg.BK] "a" = some A := by
    simp (disch := decide) only [s4, s3, BlockState.setReg_ne_name, BlockState.setReg_same]
  have hB4 : s4.regs .bf16 [cfg.BK, cfg.P] "b" = some B := BlockState.setReg_same ..
  have hc4 : s4.regs .real [1, cfg.P] "accumulator" = some acc := by
    simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, haccR]
  -- Accumulation via `tl.dot`
  obtain ⟨acc', hacc', hacc'd⟩ : ∃ v : Tile .real [1, cfg.P],
      stepStmt (dotAccStmt cfg.P cfg.BK) s4 = some (s4.setReg "accumulator" .real [1, cfg.P] v) ∧
      ∀ (j : Fin cfg.P), v.data (⟨0, by decide⟩, j, PUnit.unit) =
        some (∑ t ∈ Finset.range ((n + 1) * cfg.BK),
          laneA s0 cfg row t * laneB s0 cfg e (chVal * cfg.P + j.val) t) := by
    refine ⟨_, stepStmt_assign_eq_some (by
      simp only [dotAccStmt, evalOp_add, ev_castFloat_real, ev_dot_bf16, evalOp_ref, hA4, hB4, hc4,
        Option.bind_eq_bind, Option.bind_some] <;> rfl), ?_⟩
    intro j
    have hd := tile_dot_data 1 cfg.BK cfg.P
      ⟨fun x => FloatDType.cast .bf16 .real (A.data x)⟩
      ⟨fun x => FloatDType.cast .bf16 .real (B.data x)⟩
      ⟨0, by decide⟩ j
      (fun t => laneA s0 cfg row (n * cfg.BK + t.val))
      (fun t => laneB s0 cfg e (chVal * cfg.P + j.val) (n * cfg.BK + t.val))
      (fun t => hAd t) (fun t => hBd t j)
    show WithBot.realAdd _ _ = _
    erw [hd, hacc j]
    rw [Nat.add_one_mul, Finset.sum_range_add]
    simp [WithBot.realAdd, Finset.sum_range]
  let s5 := s4.setReg "accumulator" .real [1, cfg.P] acc'
  have haR5 : s5.regs .ptr [1, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak))) := by
    simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, haR]
  have h6 := step_advancePtr s5 "a_ptrs" 1 cfg.BK cfg.BK cfg.sak _ aP haR5
  let s6 := s5.setReg "a_ptrs" .ptr [1, cfg.BK] (shiftPtr aP (n * (cfg.BK * cfg.sak) + cfg.BK * cfg.sak))
  have hbR6 : s6.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) := by
    simp (disch := decide) only [s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, hbR]
  have h7 := step_advancePtr s6 "b_ptrs" cfg.BK cfg.P cfg.BK cfg.sbk _ bP hbR6
  let s7 := s6.setReg "b_ptrs" .ptr [cfg.BK, cfg.P] (shiftPtr bP (n * (cfg.BK * cfg.sbk) + cfg.BK * cfg.sbk))
  refine ⟨s7, ?_, ?_⟩
  · exact (stepStmts_cons_some h1).trans ((stepStmts_cons_some h3).trans ((stepStmts_cons_some h4).trans
      ((stepStmts_cons_some hacc').trans ((stepStmts_cons_some h6).trans
      ((stepStmts_cons_some h7).trans stepStmts.nil)))))
  · refine ⟨hmem, hpids, hund, hnp, ?_, ?_, ?_, acc', ?_, hacc'd⟩
    · intro d sh nm hnm
      have hne : ∀ x ∈ kLoopRegs, nm ≠ x := fun x hx heq => hnm (heq ▸ hx)
      simp (disch := exact hne _ (by simp [kLoopRegs])) only [s7, s6, s5, s4, s3, s2, s1,
        BlockState.setReg_ne_name]
      exact hfr d sh nm hnm
    · simp (disch := decide) only [s7, s6, BlockState.setReg_ne_name, BlockState.setReg_same, Nat.add_one_mul]
    · simp only [s7, BlockState.setReg_same, Nat.add_one_mul]
    · simp (disch := decide) only [s7, s6, s5, BlockState.setReg_ne_name, BlockState.setReg_same]

/-- Footprint invariant for the K-loop: all reads go through `"A_ptr"` or `"B_ptr"` and no writes occur. -/
private def KLoopPtrs (BN BK : Nat) (s : BlockState) : Prop :=
  (∃ aP : Tile .ptr [1, BK], s.regs .ptr [1, BK] "a_ptrs" = some aP ∧ ∀ x, (aP.data x).1 = "A_ptr") ∧
  (∃ bP : Tile .ptr [BK, BN], s.regs .ptr [BK, BN] "b_ptrs" = some bP ∧ ∀ x, (bP.data x).1 = "B_ptr")

private theorem kLoopPtrs_setReg {BN BK : Nat} {s : BlockState} (h : KLoopPtrs BN BK s)
    {nm : RegName} (ha : nm ≠ "a_ptrs") (hb : nm ≠ "b_ptrs")
    (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    KLoopPtrs BN BK (s.setReg nm d sh v) := by
  obtain ⟨⟨aP, haP, hA⟩, ⟨bP, hbP, hB⟩⟩ := h
  exact ⟨⟨aP, by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm ha)]; exact haP, hA⟩,
         ⟨bP, by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm hb)]; exact hbP, hB⟩⟩

private theorem kLoop_foot (BN BK : Nat) (K sak sbk : Int) (s : BlockState)
    (hp : KLoopPtrs BN BK s) :
    (stmtFoot (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt (kStopOp BK K) (.constNat 1)
      (kLoopBody BN BK K sak sbk)) s).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
    (stmtFoot (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt (kStopOp BK K) (.constNat 1)
      (kLoopBody BN BK K sak sbk)) s).2 = ∅ := by
  have hkRestPure : ∀ t, opReads (kRestOp BK K) t = ∅ := fun t => by
    simp [kRestOp, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt, opReads]
  have hQ : ∀ (st : Stmt), st ∈ kLoopBody BN BK K sak sbk → ∀ t, KLoopPtrs BN BK t →
      (stmtFoot st t).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtFoot st t).2 = ∅ ∧ ∀ t', stepStmt st t = some t' → KLoopPtrs BN BK t' := by
    intro st hst t ht
    simp only [kLoopBody, List.mem_cons, List.not_mem_nil, or_false] at hst
    rcases hst with rfl | rfl | rfl | rfl | rfl | rfl
    · refine ⟨by simp [stmtFoot, opReads, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt],
              by simp [stmtFoot], fun t' h => ?_⟩
      obtain ⟨v, _, rfl⟩ := step_assign_inv h
      exact kLoopPtrs_setReg ht (by decide) (by decide) ..
    · refine ⟨?_, by simp [stmtFoot], fun t' h => ?_⟩
      · intro x hx
        simp only [stmtFoot, loadAOp, opReads, memReads, maskReads, hkRestPure,
          Set.union_empty, Set.empty_union] at hx
        (repeat unfold opReads at hx)
        simp only [Set.union_empty, Set.empty_union] at hx
        obtain ⟨ps, hps, y, -, rfl⟩ := hx
        obtain ⟨⟨aP, haP, hA⟩, _⟩ := ht
        rw [evalOp_ref, haP] at hps; cases hps
        exact Or.inr (Or.inr (Or.inr (Or.inl (hA y))))
      · obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact kLoopPtrs_setReg ht (by decide) (by decide) ..
    · refine ⟨?_, by simp [stmtFoot], fun t' h => ?_⟩
      · intro x hx
        simp only [stmtFoot, loadBOp, opReads, memReads, maskReads, hkRestPure,
          Set.union_empty, Set.empty_union] at hx
        (repeat unfold opReads at hx)
        simp only [Set.union_empty, Set.empty_union] at hx
        obtain ⟨ps, hps, y, -, rfl⟩ := hx
        obtain ⟨_, ⟨bP, hbP, hB⟩⟩ := ht
        rw [evalOp_ref, hbP] at hps; cases hps
        simp [IsGemmInputRegion, hB y]
      · obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact kLoopPtrs_setReg ht (by decide) (by decide) ..
    · refine ⟨?_, by simp [stmtFoot, dotAccStmt], fun t' h => ?_⟩
      · intro x hx
        simp only [stmtFoot, dotAccStmt] at hx
        (repeat unfold opReads at hx)
        simp at hx
      · obtain ⟨v, _, rfl⟩ := step_assign_inv h
        exact kLoopPtrs_setReg ht (by decide) (by decide) ..
    · refine ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun t' h => ?_⟩
      obtain ⟨v, he, rfl⟩ := step_assign_inv h
      obtain ⟨⟨aP, haP, hA⟩, hB⟩ := ht
      simp only [evalOp_ptrAdd, evalOp_ref, haP, ev_castIntToNat, evalOp_mul, ev_castNatToInt,
        evalOp_constNat, ev_constInt, Option.bind_eq_bind, Option.bind_some, Option.some.injEq] at he
      subst he
      refine ⟨⟨_, BlockState.setReg_same .., fun x => hA x⟩, ?_⟩
      obtain ⟨bP, hbP, hBr⟩ := hB
      exact ⟨bP, by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hbP, hBr⟩
    · refine ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun t' h => ?_⟩
      obtain ⟨v, he, rfl⟩ := step_assign_inv h
      obtain ⟨hA, ⟨bP, hbP, hB⟩⟩ := ht
      simp only [evalOp_ptrAdd, evalOp_ref, hbP, ev_castIntToNat, evalOp_mul, ev_castNatToInt,
        evalOp_constNat, ev_constInt, Option.bind_eq_bind, Option.bind_some, Option.some.injEq] at he
      subst he
      refine ⟨?_, ⟨_, BlockState.setReg_same .., fun x => hB x⟩⟩
      obtain ⟨aP, haP, hAr⟩ := hA
      exact ⟨aP, by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact haP, hAr⟩
  have hbody := stmtsFoot_inv (kLoopBody BN BK K sak sbk) hQ
  have hstopPure : opReads (kStopOp BK K) s = ∅ := by
    simp [kStopOp, Op.truncDiv, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt, guardedInt, opReads]
  unfold stmtFoot
  cases hst : evalOp (kStopOp BK K) s with
  | none =>
    simp [hst, hstopPure, opReads, Foot.seq]
  | some stopTile =>
    have h0 : evalOp (Op.constNat 0).castNatToInt s = some (Tile.scalar (0 : Int)) := by
      rw [ev_castNatToInt, evalOp_constNat]; rfl
    have h1 : evalOp (.constNat 1) s = some (Tile.scalar 1) := evalOp_constNat 1 s
    simp only [h0, hst, h1, hstopPure, opReads, Set.empty_union, Foot.seq]
    have hrf := rangeIntFoot_inv (Q := {x : BlockCell | IsGemmInputRegion x.1}) (I := KLoopPtrs BN BK)
      "vt_range_index0" (kLoopBody BN BK K sak sbk)
      (fun t n ht => kLoopPtrs_setReg ht (by decide) (by decide) ..) hbody
      (stopTile.data PUnit.unit) 1 (stopTile.data PUnit.unit - 0).toNat 0 s (le_refl _) hp
    simpa [Foot.seq] using hrf

/-! #### Part 5C: Active GEMM + Tile Store + `site0` Operand Prep (`gemmActiveStmts cfg`) -/

/-- First 11 statements of `gemmActiveStmts cfg` (pure swizzle arithmetic). -/
private def gemmPrefix1Stmts : List Stmt :=
  [.assign .nat [] "vt_helper_0" (.ref .nat [] "pid"),
   .assign .int [] "vt_helper_1" (.ref .int [] "num_block_m"),
   .assign .int [] "vt_helper_2" (.ref .int [] "num_block_n"),
   .assign .int [] "vt_helper_3" (.mul .int .nil (Op.constNat 1).castNatToInt (.ref .int [] "vt_helper_1")),
   .assign .int [] "vt_helper_4" (.tritonDiv .int .nil (Op.ref .nat [] "vt_helper_0").castNatToInt (guardedInt (.ref .int [] "vt_helper_3"))),
   .assign .int [] "vt_helper_5" (.sub .int .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
     (.mul .int .nil (.ref .int [] "vt_helper_4") (.ref .int [] "vt_helper_3"))),
   .assign .int [] "vt_helper_6" (.tritonDiv .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt)),
   .assign .int [] "vt_helper_7" (.add .int .nil
     (.tritonMod .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))
     (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat 1).castNatToInt)),
   .assign .int [] "pid_m" (.ref .int [] "vt_helper_6"),
   .assign .int [] "pid_n" (.ref .int [] "vt_helper_7"),
   .assign .int [] "group_id" (.ref .int [] "vt_helper_4")]

/-- Next 10 statements of `gemmActiveStmts cfg` (routing loads, `a_ptrs`, `b_ptrs`, `accumulator = 0`). -/
private def gemmPrefix2Stmts (cfg : GemmConfig) : List Stmt :=
  [.assign .int [] "tiles_n_this_group"
     ((Op.lt .int .nil (Op.constNat 1).castNatToInt
       (.sub .int .nil (.ref .int [] "num_block_n")
         (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))).where
       (Op.constNat 1).castNatToInt
       (.sub .int .nil (.ref .int [] "num_block_n")
         (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))),
   .assign .int [1] "offs_m"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_m") (Op.constNat 1).castNatToInt)
       (Op.arange 1).castNatToInt),
   .assign .int [1] "offs_gather_a"
     (.load .int (.region (Region.cast ("gather_index_ptr" : RegionName))
       (Op.ref .int [1] "offs_m").castIntToNat) .none),
   .assign .bool [1] "token_mask" (.lt .int .scalarR (.ref .int [1] "offs_gather_a") (.ref .int [] "M")),
   .assign .nat [cfg.BK] "offs_k" (.arange cfg.BK),
   .assign .ptr [1, cfg.BK] "a_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("A_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")) (.constInt (cfg.sam : Int)))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
           (.constInt (cfg.sak : Int)))).castIntToNat),
   .assign .int [cfg.P] "offs_bn"
     (.truncMod .scalarR
       (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (Int.ofNat cfg.P)))
         (Op.arange cfg.P).castNatToInt)
       (guardedInt (.constInt (cfg.N : Int)))),
   .assign .int [] "offs_be"
     (.load .int (.region (Region.cast ("expert_index_ptr" : RegionName))
       (Op.ref .int [] "pid_m").castIntToNat) .none),
   .assign .ptr [cfg.BK, cfg.P] "b_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("B_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.add .int .scalarL
           (.mul .int .nil (.ref .int [] "offs_be") (.constInt (cfg.sbe : Int)))
           (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
             (.constInt (cfg.sbk : Int))))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_bn"))
           (.constInt (cfg.sbn : Int)))).castIntToNat),
   .assign .real [1, cfg.P] "accumulator" (.full [1, cfg.P] (.const 0))]

/-- Explicit 21-statement prefix of `gemmActiveStmts cfg` (swizzle + routing + pointer setup + acc=0). -/
private def gemmPrefixStmts (cfg : GemmConfig) : List Stmt :=
  gemmPrefix1Stmts ++ gemmPrefix2Stmts cfg

/-- Explicit 8-statement suffix of `gemmActiveStmts cfg` (epilogue + scale + bf16 cast + store + site0 args). -/
private def gemmSuffixStmts (cfg : GemmConfig) : List Stmt :=
  [.assign .int [cfg.P] "offs_cn"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat cfg.P).castNatToInt)
       (Op.arange cfg.P).castNatToInt),
   .assign .ptr [1, cfg.P] "c_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("grouped_gemm_out_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")) (.constInt (cfg.N : Int)))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_cn")) (.constInt 1))).castIntToNat),
   .assign .bool [1, cfg.P] "c_mask"
     (.boolAnd Broadcast.nil.consL.consR
       (Op.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask"))
       (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_cn")) (.constInt (cfg.N : Int)))),
   .ifThen (.constBool cfg.hasScale)
     [.assign .real [1, 1] "__veritile_load_0"
        (.load .real (.region (Region.cast ("A_scale_ptr" : RegionName))
          (Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")).castIntToNat)
          (.mask (Op.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask")))),
      .assign .real [1, cfg.P] "accumulator"
        (.mul .real Broadcast.nil.consR.consSame (.ref .real [1, cfg.P] "accumulator")
          (.ref .real [1, 1] "__veritile_load_0"))],
   .assign .bf16 [1, cfg.P] "accumulator"
     (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [1, cfg.P] "accumulator"))),
   .store .bf16 [1, cfg.P] (.ptr (.ref .ptr [1, cfg.P] "c_ptrs"))
     (.ref .bf16 [1, cfg.P] "accumulator") (.mask (.ref .bool [1, cfg.P] "c_mask")),
   .assign .ptr [] "__triton_dist_site0_arg0"
     (.ptrAdd .nil (.ptrBase ("gemm_counter" : RegionName)) (Op.ref .int [] "group_id").castIntToNat),
   .assign .int [] "__triton_dist_site0_arg1" (.constInt 1)]

private theorem gemmActiveStmts_eq (cfg : GemmConfig) :
    gemmActiveStmts cfg = gemmPrefixStmts cfg ++
      Stmt.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
        (kStopOp cfg.BK cfg.K) (.constNat 1) (kLoopBody cfg.P cfg.BK cfg.K cfg.sak cfg.sbk) ::
      gemmSuffixStmts cfg := rfl

private theorem opReads_castIntToNat_eq {sh : TileShape} (x : Op .int sh) (s : BlockState) :
    opReads (Op.castIntToNat x) s = opReads x s := by conv_lhs => unfold opReads

private theorem opReads_castNatToInt_eq {sh : TileShape} (x : Op .nat sh) (s : BlockState) :
    opReads (Op.castNatToInt x) s = opReads x s := by conv_lhs => unfold opReads

private theorem opReads_expandDim_eq {d : TileDType} {sh : TileShape} (ax : Fin (sh.length + 1))
    (x : Op d sh) (s : BlockState) :
    opReads (Op.expandDim ax x) s = opReads x s := by conv_lhs => unfold opReads

private theorem opReads_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s = opReads x s :=
  opReads_expandDim_eq ⟨1, by simp⟩ x s

private theorem opReads_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s = opReads x s :=
  opReads_expandDim_eq ⟨0, by simp⟩ x s

private theorem opReads_cni_row {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @opReads .int [1, n] (Op.expandDim ⟨0, by simp⟩ x).castNatToInt s = opReads x s :=
  (opReads_castNatToInt_eq _ s).trans (opReads_expandDim_eq ⟨0, by simp⟩ x s)

private theorem opReads_cni_col {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @opReads .int [n, 1] (Op.expandDim ⟨1, by simp⟩ x).castNatToInt s = opReads x s :=
  (opReads_castNatToInt_eq _ s).trans (opReads_expandDim_eq ⟨1, by simp⟩ x s)

private theorem opReads_cin_col {n : Nat} (x : Op .int [n]) (s : BlockState) :
    @opReads .nat [n, 1] (Op.expandDim ⟨1, by simp⟩ x).castIntToNat s = opReads x s :=
  (opReads_castIntToNat_eq _ s).trans (opReads_expandDim_eq ⟨1, by simp⟩ x s)

private theorem opReads_castFloat_bf16 {sh : TileShape} (x : Op .real sh) (s : BlockState) :
    @opReads .bf16 sh (Op.castFloat .real .bf16 x) s = opReads x s := by
  (conv_lhs => unfold opReads); rfl

private theorem opReads_withPrecision_real {sh : TileShape}
    (p : IndexComputePrecision) (x : Op .real sh) (s : BlockState) :
    @opReads .real sh (Op.withPrecision .real p x) s = opReads x s := by
  (conv_lhs => unfold opReads); rfl

private theorem stmtsFoot_of_pure_assigns {code : List Stmt}
    (hp : ∀ st ∈ code, ∀ s, stmtFoot st s = (∅, ∅)) :
    ∀ s, stmtsFoot code s = (∅, ∅) := by
  induction code with
  | nil => intro _; simp [stmtsFoot]
  | cons st rest ih =>
    intro s
    have h0 := hp st List.mem_cons_self s
    have hr := ih (fun x hx => hp x (List.mem_cons_of_mem _ hx))
    unfold stmtsFoot
    cases stepStmt st s with
    | none => simp [Foot.seq, h0]
    | some s1 => simp [Foot.seq, h0, hr s1]

private theorem gemmPrefix1Stmts_foot (s : BlockState) :
    stmtsFoot gemmPrefix1Stmts s = (∅, ∅) := by
  apply stmtsFoot_of_pure_assigns
  intro st hmem t
  simp only [gemmPrefix1Stmts, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [stmtFoot, guardedInt, opReads, Op.tritonDiv, Op.tritonMod, Set.union_empty]

private theorem gemmPrefix2Stmts_foot (cfg : GemmConfig) (s : BlockState) :
    (stmtsFoot (gemmPrefix2Stmts cfg) s).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
    (stmtsFoot (gemmPrefix2Stmts cfg) s).2 = ∅ := by
  have hinv := stmtsFoot_inv (Q := {x : BlockCell | IsGemmInputRegion x.1}) (I := fun _ => True)
    (gemmPrefix2Stmts cfg) ?_ s trivial
  · exact ⟨hinv.1, hinv.2.1⟩
  · intro st hmem t _
    simp only [gemmPrefix2Stmts, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨by simp only [stmtFoot, opReads, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp only [stmtFoot, opReads, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · refine ⟨?_, by simp only [stmtFoot], fun _ _ => trivial⟩
      intro x hx
      simp only [stmtFoot, opReads, memReads, maskReads, accessCells, Set.union_empty, Set.empty_union,
        Set.mem_setOf_eq] at hx
      obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inl rfl)
    · exact ⟨by simp only [stmtFoot, opReads, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp only [stmtFoot, opReads, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp only [stmtFoot, opReads, opReads_castIntToNat_eq, opReads_expand_col,
               opReads_cni_row, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp only [stmtFoot, guardedInt, opReads, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · refine ⟨?_, by simp only [stmtFoot], fun _ _ => trivial⟩
      intro x hx
      simp only [stmtFoot, opReads, memReads, maskReads, accessCells, Set.union_empty, Set.empty_union,
        Set.mem_setOf_eq] at hx
      obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inr (Or.inl rfl))
    · exact ⟨by simp only [stmtFoot, opReads, opReads_castIntToNat_eq, opReads_cni_col,
               opReads_expand_row, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp only [stmtFoot, opReads, Set.union_empty, Set.empty_subset],
             by simp only [stmtFoot], fun _ _ => trivial⟩

private theorem gemmPrefix_part1a (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (s1 : BlockState)
    (hpid : s1.regs .nat [] "pid" = some (Tile.scalar (2 * ch.val + k.val)))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (2 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int))) :
    ∃ sA, stepStmts (gemmPrefix1Stmts.take 6) s1 = some sA ∧
      sA.mem = s1.mem ∧ sA.pids = s1.pids ∧ sA.undef = s1.undef ∧ sA.numPids = s1.numPids ∧
      sA.regs .int [] "M" = some (Tile.scalar (2 : Int)) ∧
      HasReg sA "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      sA.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)) ∧
      sA.regs .int [] "vt_helper_4" = some (Tile.scalar (ch.val : Int)) ∧
      sA.regs .int [] "vt_helper_5" = some (Tile.scalar (k.val : Int)) := by
  have hdiv2 : Int.tdiv ((2 * ch.val + k.val : Nat) : Int) (2 : Int) = (ch.val : Int) := by
    show (((2 * ch.val + k.val) / 2 : Nat) : Int) = (ch.val : Int); congr 1; omega
  have hrem2 : ((2 * ch.val + k.val : Nat) : Int) - (ch.val : Int) * (2 : Int) = (k.val : Int) := by omega
  let t0 := s1.setReg "vt_helper_0" .nat [] (Tile.scalar (2 * ch.val + k.val))
  let t1 := t0.setReg "vt_helper_1" .int [] (Tile.scalar (2 : Int))
  let t2 := t1.setReg "vt_helper_2" .int [] (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int))
  let t3 := t2.setReg "vt_helper_3" .int [] (Tile.scalar (2 : Int))
  let t4 := t3.setReg "vt_helper_4" .int [] (Tile.scalar (ch.val : Int))
  let t5 := t4.setReg "vt_helper_5" .int [] (Tile.scalar (k.val : Int))
  have e0 : stepStmt (.assign .nat [] "vt_helper_0" (.ref .nat [] "pid")) s1 = some t0 := by
    apply stepStmt_assign_eq_some; simp [evalOp_ref, hpid]
  have e1 : stepStmt (.assign .int [] "vt_helper_1" (.ref .int [] "num_block_m")) t0 = some t1 := by
    apply stepStmt_assign_eq_some
    have h : t0.regs .int [] "num_block_m" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [t0, BlockState.setReg_ne_name, hnbm.1]
    simp [evalOp_ref, h]
  have e2 : stepStmt (.assign .int [] "vt_helper_2" (.ref .int [] "num_block_n")) t1 = some t2 := by
    apply stepStmt_assign_eq_some
    have h : t1.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)) := by
      simp (disch := decide) only [t1, t0, BlockState.setReg_ne_name, hnbn]
    simp [evalOp_ref, h]
  have e3 : stepStmt (.assign .int [] "vt_helper_3"
      (.mul .int .nil (Op.constNat 1).castNatToInt (.ref .int [] "vt_helper_1"))) t2 = some t3 := by
    apply stepStmt_assign_eq_some
    have h : t2.regs .int [] "vt_helper_1" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [t2, t1, BlockState.setReg_ne_name, BlockState.setReg_same]
    simp only [evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_ref, h, Option.bind_eq_bind, Option.bind_some]; rfl
  have e4 : stepStmt (.assign .int [] "vt_helper_4"
      (.tritonDiv .int .nil (Op.ref .nat [] "vt_helper_0").castNatToInt (guardedInt (.ref .int [] "vt_helper_3")))) t3 = some t4 := by
    apply stepStmt_assign_eq_some
    have h0 : t3.regs .nat [] "vt_helper_0" = some (Tile.scalar (2 * ch.val + k.val)) := by
      simp (disch := decide) only [t3, t2, t1, t0, BlockState.setReg_ne_name, BlockState.setReg_same]
    have h3 : t3.regs .int [] "vt_helper_3" = some (Tile.scalar (2 : Int)) := BlockState.setReg_same ..
    rw [Op.tritonDiv, eval_truncDiv_of_eq .nil _ _ t3 (Tile.scalar ((2 * ch.val + k.val : Nat) : Int))
      (Tile.scalar (2 : Int)) (by rw [ev_castNatToInt, evalOp_ref, h0]; rfl)
      (ev_guardedInt (x := 2) (by decide) (by rw [evalOp_ref, h3]; rfl))]
    apply congrArg some; apply Tile.ext; intro _; exact hdiv2
  have e5 : stepStmt (.assign .int [] "vt_helper_5"
      (.sub .int .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.mul .int .nil (.ref .int [] "vt_helper_4") (.ref .int [] "vt_helper_3")))) t4 = some t5 := by
    apply stepStmt_assign_eq_some
    have h0 : t4.regs .nat [] "vt_helper_0" = some (Tile.scalar (2 * ch.val + k.val)) := by
      simp (disch := decide) only [t4, t3, t2, t1, t0, BlockState.setReg_ne_name, BlockState.setReg_same]
    have h3 : t4.regs .int [] "vt_helper_3" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [t4, t3, BlockState.setReg_ne_name, BlockState.setReg_same]
    have h4 : t4.regs .int [] "vt_helper_4" = some (Tile.scalar (ch.val : Int)) := BlockState.setReg_same ..
    simp only [evalOp_sub, evalOp_mul, ev_castNatToInt, evalOp_ref, h0, h3, h4,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _; exact hrem2
  refine ⟨t5, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, BlockState.setReg_same ..⟩
  · show stepStmts (gemmPrefix1Stmts.take 6) s1 = some t5
    dsimp only [gemmPrefix1Stmts, List.take]
    rw [stepStmts_cons_some e0, stepStmts_cons_some e1, stepStmts_cons_some e2, stepStmts_cons_some e3,
        stepStmts_cons_some e4, stepStmts_cons_some e5]; exact stepStmts.nil
  · simp (disch := decide) only [t5, t4, t3, t2, t1, t0, BlockState.setReg_ne_name, hM]
  · exact ⟨by simp (disch := decide) only [t5, t4, t3, t2, t1, t0, BlockState.setReg_ne_name, hnbm.1],
           fun d sh hne => by simp (disch := decide) only [t5, t4, t3, t2, t1, t0, BlockState.setReg_ne_name, hnbm.2 d sh hne]⟩
  · simp (disch := decide) only [t5, t4, t3, t2, t1, t0, BlockState.setReg_ne_name, hnbn]
  · simp (disch := decide) only [t5, t4, BlockState.setReg_ne_name, BlockState.setReg_same]

private theorem gemmPrefix_part1 (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (s1 : BlockState)
    (hpid : s1.regs .nat [] "pid" = some (Tile.scalar (2 * ch.val + k.val)))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (2 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int))) :
    ∃ sMid, stepStmts gemmPrefix1Stmts s1 = some sMid ∧
      sMid.mem = s1.mem ∧ sMid.pids = s1.pids ∧ sMid.undef = s1.undef ∧ sMid.numPids = s1.numPids ∧
      sMid.regs .int [] "M" = some (Tile.scalar (2 : Int)) ∧
      HasReg sMid "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      sMid.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)) ∧
      sMid.regs .int [] "pid_m" = some (Tile.scalar (k.val : Int)) ∧
      sMid.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) ∧
      HasReg sMid "group_id" .int [] (Tile.scalar (ch.val : Int)) ∧
      (stmtsFoot gemmPrefix1Stmts s1).1 = ∅ ∧
      (stmtsFoot gemmPrefix1Stmts s1).2 = ∅ := by
  obtain ⟨sA, hA_step, hA_mem, hA_pids, hA_undef, hA_np, hA_M, hA_nbm, hA_nbn, hA_v4, hA_v5⟩ :=
    gemmPrefix_part1a cfg ch k s1 hpid hM hnbm hnbn
  let t6 := sA.setReg "vt_helper_6" .int [] (Tile.scalar (k.val : Int))
  let t7 := t6.setReg "vt_helper_7" .int [] (Tile.scalar (ch.val : Int))
  let t8 := t7.setReg "pid_m" .int [] (Tile.scalar (k.val : Int))
  let t9 := t8.setReg "pid_n" .int [] (Tile.scalar (ch.val : Int))
  let t10 := t9.setReg "group_id" .int [] (Tile.scalar (ch.val : Int))
  have e6 : stepStmt (.assign .int [] "vt_helper_6"
      (.tritonDiv .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))) sA = some t6 := by
    apply stepStmt_assign_eq_some
    rw [Op.tritonDiv, eval_truncDiv_of_eq .nil _ _ sA (Tile.scalar (k.val : Int)) (Tile.scalar (1 : Int))
      (by rw [evalOp_ref, hA_v5]) (ev_guardedGroup _)]
    apply congrArg some; apply Tile.ext; intro _
    show Int.tdiv (k.val : Int) (1 : Int) = (k.val : Int); simp
  have e7 : stepStmt (.assign .int [] "vt_helper_7"
      (.add .int .nil
        (.tritonMod .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))
        (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat 1).castNatToInt))) t6 = some t7 := by
    apply stepStmt_assign_eq_some
    have h4 : t6.regs .int [] "vt_helper_4" = some (Tile.scalar (ch.val : Int)) := by
      simp (disch := decide) only [t6, BlockState.setReg_ne_name, hA_v4]
    have h5 : t6.regs .int [] "vt_helper_5" = some (Tile.scalar (k.val : Int)) := by
      simp (disch := decide) only [t6, BlockState.setReg_ne_name, hA_v5]
    have hm : evalOp (.tritonMod .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt)) t6 =
        some (Tile.scalar (Int.tmod (k.val : Int) (1 : Int))) := by
      rw [Op.tritonMod, eval_truncMod_of_eq .nil _ _ t6 (Tile.scalar (k.val : Int)) (Tile.scalar (1 : Int))
        (by rw [evalOp_ref, h5]) (ev_guardedGroup _)]; rfl
    rw [evalOp_add, hm, evalOp_mul, evalOp_ref, h4, ev_castNatToInt, evalOp_constNat]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show Int.tmod (k.val : Int) (1 : Int) + (ch.val : Int) * (1 : Int) = (ch.val : Int); simp
  have e8 : stepStmt (.assign .int [] "pid_m" (.ref .int [] "vt_helper_6")) t7 = some t8 := by
    apply stepStmt_assign_eq_some
    have h6 : t7.regs .int [] "vt_helper_6" = some (Tile.scalar (k.val : Int)) := by
      simp (disch := decide) only [t7, t6, BlockState.setReg_ne_name, BlockState.setReg_same]
    simp [evalOp_ref, h6]
  have e9 : stepStmt (.assign .int [] "pid_n" (.ref .int [] "vt_helper_7")) t8 = some t9 := by
    apply stepStmt_assign_eq_some
    have h7 : t8.regs .int [] "vt_helper_7" = some (Tile.scalar (ch.val : Int)) := by
      simp (disch := decide) only [t8, t7, BlockState.setReg_ne_name, BlockState.setReg_same]
    simp [evalOp_ref, h7]
  have e10 : stepStmt (.assign .int [] "group_id" (.ref .int [] "vt_helper_4")) t9 = some t10 := by
    apply stepStmt_assign_eq_some
    have h4 : t9.regs .int [] "vt_helper_4" = some (Tile.scalar (ch.val : Int)) := by
      simp (disch := decide) only [t9, t8, t7, t6, BlockState.setReg_ne_name, hA_v4]
    simp [evalOp_ref, h4]
  have hfoot := gemmPrefix1Stmts_foot s1
  have hsplit : gemmPrefix1Stmts = gemmPrefix1Stmts.take 6 ++ gemmPrefix1Stmts.drop 6 := rfl
  refine ⟨t10, ?_, hA_mem, hA_pids, hA_undef, hA_np, ?_, ?_, ?_, ?_, ?_, hasReg_setReg_same ..,
      by rw [hfoot], by rw [hfoot]⟩
  · rw [hsplit, stepStmts_append_some hA_step]
    dsimp only [gemmPrefix1Stmts, List.drop]
    rw [stepStmts_cons_some e6, stepStmts_cons_some e7, stepStmts_cons_some e8, stepStmts_cons_some e9,
        stepStmts_cons_some e10]; exact stepStmts.nil
  · simp (disch := decide) only [t10, t9, t8, t7, t6, BlockState.setReg_ne_name, hA_M]
  · exact ⟨by simp (disch := decide) only [t10, t9, t8, t7, t6, BlockState.setReg_ne_name, hA_nbm.1],
           fun d sh hne => by simp (disch := decide) only [t10, t9, t8, t7, t6, BlockState.setReg_ne_name, hA_nbm.2 d sh hne]⟩
  · simp (disch := decide) only [t10, t9, t8, t7, t6, BlockState.setReg_ne_name, hA_nbn]
  · simp (disch := decide) only [t10, t9, t8, BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [t10, t9, BlockState.setReg_ne_name, BlockState.setReg_same]

private theorem gemmPrefix_part2 (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (sMid : BlockState)
    (hM : sMid.regs .int [] "M" = some (Tile.scalar (2 : Int)))
    (hnbm : HasReg sMid "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : sMid.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)))
    (hpm : sMid.regs .int [] "pid_m" = some (Tile.scalar (k.val : Int)))
    (hpn : sMid.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)))
    (hgid : HasReg sMid "group_id" .int [] (Tile.scalar (ch.val : Int)))
    (gatherRow : Fin 2)
    (hgath : i32MemVal sMid "gather_index_ptr" k.val = (gatherRow.val : Int))
    (expertId : Nat)
    (hexp : i32MemVal sMid "expert_index_ptr" k.val = (expertId : Int)) :
    let aP : Tile .ptr [1, cfg.BK] := ⟨fun x => (("A_ptr" : RegionName), gatherRow.val * cfg.sam + x.2.1.val * cfg.sak)⟩
    let bP : Tile .ptr [cfg.BK, cfg.P] :=
      ⟨fun x => (("B_ptr" : RegionName), expertId * cfg.sbe + x.1.val * cfg.sbk + (ch.val * cfg.P + x.2.1.val) * cfg.sbn)⟩
    ∃ sp, stepStmts (gemmPrefix2Stmts cfg) sMid = some sp ∧
      sp.mem = sMid.mem ∧ sp.pids = sMid.pids ∧ sp.undef = sMid.undef ∧ sp.numPids = sMid.numPids ∧
      HasReg sp "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      HasReg sp "group_id" .int [] (Tile.scalar (ch.val : Int)) ∧
      HasReg sp "tiles_n_this_group" .int [] (Tile.scalar (1 : Int)) ∧
      sp.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) ∧
      sp.regs .int [1] "offs_gather_a" = some ⟨fun _ => (gatherRow.val : Int)⟩ ∧
      sp.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ ∧
      sp.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) ∧
      sp.regs .ptr [1, cfg.BK] "a_ptrs" = some aP ∧
      sp.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some bP ∧
      sp.regs .real [1, cfg.P] "accumulator" = some ⟨fun _ => some (0 : ℝ)⟩ ∧
      (stmtsFoot (gemmPrefix2Stmts cfg) sMid).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmPrefix2Stmts cfg) sMid).2 = ∅ := by
  intro aP bP
  have hch_lt := ch.isLt
  have hmin1 : (if decide ((1 : Int) < ((chunkCount cfg.twoChunks : Nat) : Int) - (ch.val : Int) * (1 : Int))
      then (1 : Int) else ((chunkCount cfg.twoChunks : Nat) : Int) - (ch.val : Int) * (1 : Int)) = (1 : Int) := by
    have h1 : 1 ≤ chunkCount cfg.twoChunks - ch.val := by omega
    split_ifs with h
    · rfl
    · simp only [decide_eq_true_eq] at h; omega
  let tmTile : Tile .bool [1] := ⟨fun _ => Bool.true⟩
  let gathTile : Tile .int [1] := ⟨fun _ => (gatherRow.val : Int)⟩
  let offsBnTile : Tile .int [cfg.P] := ⟨fun x => ((ch.val * cfg.P + x.1.val : Nat) : Int)⟩
  let t11 := sMid.setReg "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))
  let t12 := t11.setReg "offs_m" .int [1] ⟨fun _ => (k.val : Int)⟩
  let t13 := t12.setReg "offs_gather_a" .int [1] gathTile
  let t14 := t13.setReg "token_mask" .bool [1] tmTile
  let t15 := t14.setReg "offs_k" .nat [cfg.BK] (Tile.vec fun i => i.val)
  let t16 := t15.setReg "a_ptrs" .ptr [1, cfg.BK] aP
  let t17 := t16.setReg "offs_bn" .int [cfg.P] offsBnTile
  let t18 := t17.setReg "offs_be" .int [] (Tile.scalar (expertId : Int))
  let t19 := t18.setReg "b_ptrs" .ptr [cfg.BK, cfg.P] bP
  let t20 := t19.setReg "accumulator" .real [1, cfg.P] ⟨fun _ => some (0 : ℝ)⟩
  have e11 : stepStmt (.assign .int [] "tiles_n_this_group"
      ((Op.lt .int .nil (Op.constNat 1).castNatToInt
        (.sub .int .nil (.ref .int [] "num_block_n")
          (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))).where
        (Op.constNat 1).castNatToInt
        (.sub .int .nil (.ref .int [] "num_block_n")
          (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt)))) sMid = some t11 := by
    apply stepStmt_assign_eq_some
    simp only [ev_where, ev_lt, evalOp_sub, evalOp_mul, ev_castNatToInt, evalOp_constNat,
      evalOp_ref, hnbn, hgid.1, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _; exact hmin1
  have e12 : stepStmt (.assign .int [1] "offs_m"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_m") (Op.constNat 1).castNatToInt)
        (Op.arange 1).castNatToInt)) t11 = some t12 := by
    apply stepStmt_assign_eq_some
    have hpm11 : t11.regs .int [] "pid_m" = some (Tile.scalar (k.val : Int)) := by
      simp (disch := decide) only [t11, BlockState.setReg_ne_name, hpm]
    simp only [evalOp_add, evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_arange,
      evalOp_ref, hpm11, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hi : i.val = 0 := by have := i.isLt; omega
    show (k.val : Int) * (1 : Int) + (i.val : Int) = (k.val : Int); omega
  have e13 : stepStmt (.assign .int [1] "offs_gather_a"
      (.load .int (.region (Region.cast ("gather_index_ptr" : RegionName))
        (Op.ref .int [1] "offs_m").castIntToNat) .none)) t12 = some t13 := by
    apply stepStmt_assign_eq_some
    have hom : t12.regs .int [1] "offs_m" = some ⟨fun _ => (k.val : Int)⟩ := BlockState.setReg_same ..
    simp only [evalOp_load_region_none, ev_castIntToNat, evalOp_ref, hom, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    have hmem12 : t12.mem = sMid.mem := rfl
    show t12.readMemValue .int "gather_index_ptr" ((k.val : Int).toNat) = (gatherRow.val : Int)
    rw [Int.toNat_natCast]
    simpa [BlockState.readMemValue, i32MemVal, hmem12] using hgath
  have e14 : stepStmt (.assign .bool [1] "token_mask"
      (.lt .int .scalarR (.ref .int [1] "offs_gather_a") (.ref .int [] "M"))) t13 = some t14 := by
    apply stepStmt_assign_eq_some
    have hga : t13.regs .int [1] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    have hM13 : t13.regs .int [] "M" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [t13, t12, t11, BlockState.setReg_ne_name, hM]
    simp only [ev_lt, evalOp_ref, hga, hM13, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show decide ((gatherRow.val : Int) < (2 : Int)) = Bool.true
    simp only [decide_eq_true_eq]; omega
  have e15 : stepStmt (.assign .nat [cfg.BK] "offs_k" (.arange cfg.BK)) t14 = some t15 := by
    apply stepStmt_assign_eq_some; exact evalOp_arange cfg.BK t14
  have e16 : stepStmt (.assign .ptr [1, cfg.BK] "a_ptrs"
      (.ptrAdd .scalarL (.ptrBase ("A_ptr" : RegionName))
        (Op.add .int Broadcast.nil.consL.consR
          (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")) (.constInt (cfg.sam : Int)))
          (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
            (.constInt (cfg.sak : Int)))).castIntToNat)) t15 = some t16 := by
    apply stepStmt_assign_eq_some
    have hga : t15.regs .int [1] "offs_gather_a" = some gathTile := by
      simp (disch := decide) only [t15, t14, t13, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hok : t15.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) := BlockState.setReg_same ..
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
      ev_expand_col, ev_cni_row, evalOp_expandDim, evalOp_ref, hga, hok, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, t, ⟨⟩⟩
    show (("A_ptr" : RegionName), 0 + ((gatherRow.val : Int) * (cfg.sam : Int) + (t.val : Int) * (cfg.sak : Int)).toNat) =
      (("A_ptr" : RegionName), gatherRow.val * cfg.sam + t.val * cfg.sak)
    rw [Nat.zero_add, toNat_eq (y := gatherRow.val * cfg.sam + t.val * cfg.sak) (by push_cast; ring)]
  have e17 : stepStmt (.assign .int [cfg.P] "offs_bn"
      (.truncMod .scalarR
        (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (Int.ofNat cfg.P)))
          (Op.arange cfg.P).castNatToInt)
        (guardedInt (.constInt (cfg.N : Int))))) t16 = some t17 := by
    apply stepStmt_assign_eq_some
    have hpn16 : t16.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) := by
      simp (disch := decide) only [t16, t15, t14, t13, t12, t11, BlockState.setReg_ne_name, hpn]
    have hnum : evalOp (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (Int.ofNat cfg.P)))
        (Op.arange cfg.P).castNatToInt) t16 =
        some (⟨fun x => (ch.val : Int) * (cfg.P : Int) + (x.1.val : Int)⟩ : Tile .int [cfg.P]) := by
      simp only [evalOp_add, evalOp_mul, evalOp_ref, hpn16, ev_constInt, ev_castNatToInt,
        evalOp_arange, Option.bind_eq_bind, Option.bind_some]; rfl
    rw [eval_truncMod_of_eq .scalarR _ _ t16 _ _ hnum (ev_guardedInt cfg.N_pos (ev_constInt ..))]
    apply congrArg some; apply Tile.ext; intro ⟨j, ⟨⟩⟩
    show Int.tmod ((ch.val : Int) * (cfg.P : Int) + (j.val : Int)) (cfg.N : Int) =
      ((ch.val * cfg.P + j.val : Nat) : Int)
    have hlt : ch.val * cfg.P + j.val < cfg.N := by
      have h1 : (ch.val + 1) * cfg.P ≤ chunkCount cfg.twoChunks * cfg.P := Nat.mul_le_mul_right _ ch.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left j.isLt _) h1
    have hsum : (ch.val : Int) * (cfg.P : Int) + (j.val : Int) = ((ch.val * cfg.P + j.val : Nat) : Int) := by
      push_cast; ring
    rw [hsum, show Int.tmod ((ch.val * cfg.P + j.val : Nat) : Int) (cfg.N : Int) =
      (((ch.val * cfg.P + j.val) % cfg.N : Nat) : Int) from rfl, Nat.mod_eq_of_lt hlt]
  have e18 : stepStmt (.assign .int [] "offs_be"
      (.load .int (.region (Region.cast ("expert_index_ptr" : RegionName))
        (Op.ref .int [] "pid_m").castIntToNat) .none)) t17 = some t18 := by
    apply stepStmt_assign_eq_some
    have hpm17 : t17.regs .int [] "pid_m" = some (Tile.scalar (k.val : Int)) := by
      simp (disch := decide) only [t17, t16, t15, t14, t13, t12, t11, BlockState.setReg_ne_name, hpm]
    simp only [evalOp_load_region_none, ev_castIntToNat, evalOp_ref, hpm17, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    have hmem17 : t17.mem = sMid.mem := rfl
    show t17.readMemValue .int "expert_index_ptr" ((k.val : Int).toNat) = (expertId : Int)
    rw [Int.toNat_natCast]
    simpa [BlockState.readMemValue, i32MemVal, hmem17] using hexp
  have e19 : stepStmt (.assign .ptr [cfg.BK, cfg.P] "b_ptrs"
      (.ptrAdd .scalarL (.ptrBase ("B_ptr" : RegionName))
        (Op.add .int Broadcast.nil.consL.consR
          (.add .int .scalarL
            (.mul .int .nil (.ref .int [] "offs_be") (.constInt (cfg.sbe : Int)))
            (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
              (.constInt (cfg.sbk : Int))))
          (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [cfg.P] "offs_bn"))
            (.constInt (cfg.sbn : Int)))).castIntToNat)) t18 = some t19 := by
    apply stepStmt_assign_eq_some
    have hbe : t18.regs .int [] "offs_be" = some (Tile.scalar (expertId : Int)) := BlockState.setReg_same ..
    have hok : t18.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) := by
      simp (disch := decide) only [t18, t17, t16, t15, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hbn : t18.regs .int [cfg.P] "offs_bn" = some offsBnTile := by
      simp (disch := decide) only [t18, t17, BlockState.setReg_ne_name, BlockState.setReg_same]
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
      ev_cni_col, evalOp_expandDim, ev_expand_row, evalOp_ref, hbe, hok, hbn, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, j, ⟨⟩⟩
    show (("B_ptr" : RegionName), 0 + ((expertId : Int) * (cfg.sbe : Int) + (t.val : Int) * (cfg.sbk : Int) +
      ((ch.val * cfg.P + j.val : Nat) : Int) * (cfg.sbn : Int)).toNat) =
      (("B_ptr" : RegionName), expertId * cfg.sbe + t.val * cfg.sbk + (ch.val * cfg.P + j.val) * cfg.sbn)
    rw [Nat.zero_add, toNat_eq (y := expertId * cfg.sbe + t.val * cfg.sbk + (ch.val * cfg.P + j.val) * cfg.sbn)
      (by push_cast; ring)]
  have e20 : stepStmt (.assign .real [1, cfg.P] "accumulator" (.full [1, cfg.P] (.const 0))) t19 = some t20 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp, Option.bind_eq_bind, Option.bind_some]; rfl
  have hfoot2 := gemmPrefix2Stmts_foot cfg sMid
  refine ⟨t20, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hfoot2.1, hfoot2.2⟩
  · unfold gemmPrefix2Stmts
    rw [stepStmts_cons_some e11, stepStmts_cons_some e12, stepStmts_cons_some e13, stepStmts_cons_some e14,
        stepStmts_cons_some e15, stepStmts_cons_some e16, stepStmts_cons_some e17, stepStmts_cons_some e18,
        stepStmts_cons_some e19, stepStmts_cons_some e20]; exact stepStmts.nil
  · exact ⟨by simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12, t11,
               BlockState.setReg_ne_name, hnbm.1],
           fun d sh hne => by simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12, t11,
               BlockState.setReg_ne_name, hnbm.2 d sh hne]⟩
  · exact ⟨by simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12, t11,
               BlockState.setReg_ne_name, hgid.1],
           fun d sh hne => by simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12, t11,
               BlockState.setReg_ne_name, hgid.2 d sh hne]⟩
  · have h11 : HasReg t11 "tiles_n_this_group" .int [] (Tile.scalar (1 : Int)) := hasReg_setReg_same ..
    exact ⟨by simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12,
               BlockState.setReg_ne_name, h11.1],
           fun d sh hne => by simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12,
               BlockState.setReg_ne_name, h11.2 d sh hne]⟩
  · simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13, t12, t11,
      BlockState.setReg_ne_name, hpn]
  · simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14, t13,
      BlockState.setReg_ne_name, BlockState.setReg_same]; rfl
  · simp (disch := decide) only [t20, t19, t18, t17, t16, t15, t14,
      BlockState.setReg_ne_name, BlockState.setReg_same]; rfl
  · simp (disch := decide) only [t20, t19, t18, t17, t16, t15,
      BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [t20, t19, t18, t17, t16,
      BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [t20, t19, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact BlockState.setReg_same ..

private theorem gemmPrefix_run (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (s1 : BlockState)
    (hpid : s1.regs .nat [] "pid" = some (Tile.scalar (2 * ch.val + k.val)))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (2 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)))
    (gatherRow : Fin 2)
    (hgath : i32MemVal s1 "gather_index_ptr" k.val = (gatherRow.val : Int))
    (expertId : Nat)
    (hexp : i32MemVal s1 "expert_index_ptr" k.val = (expertId : Int)) :
    let aP : Tile .ptr [1, cfg.BK] := ⟨fun x => (("A_ptr" : RegionName), gatherRow.val * cfg.sam + x.2.1.val * cfg.sak)⟩
    let bP : Tile .ptr [cfg.BK, cfg.P] :=
      ⟨fun x => (("B_ptr" : RegionName), expertId * cfg.sbe + x.1.val * cfg.sbk + (ch.val * cfg.P + x.2.1.val) * cfg.sbn)⟩
    ∃ sp, stepStmts (gemmPrefixStmts cfg) s1 = some sp ∧
      sp.mem = s1.mem ∧ sp.pids = s1.pids ∧ sp.undef = s1.undef ∧ sp.numPids = s1.numPids ∧
      HasReg sp "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      HasReg sp "group_id" .int [] (Tile.scalar (ch.val : Int)) ∧
      HasReg sp "tiles_n_this_group" .int [] (Tile.scalar (1 : Int)) ∧
      sp.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) ∧
      sp.regs .int [1] "offs_gather_a" = some ⟨fun _ => (gatherRow.val : Int)⟩ ∧
      sp.regs .bool [1] "token_mask" = some ⟨fun _ => Bool.true⟩ ∧
      sp.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) ∧
      sp.regs .ptr [1, cfg.BK] "a_ptrs" = some aP ∧
      sp.regs .ptr [cfg.BK, cfg.P] "b_ptrs" = some bP ∧
      sp.regs .real [1, cfg.P] "accumulator" = some ⟨fun _ => some (0 : ℝ)⟩ ∧
      (stmtsFoot (gemmPrefixStmts cfg) s1).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmPrefixStmts cfg) s1).2 = ∅ := by
  intro aP bP
  obtain ⟨sMid, h1_step, h1_mem, h1_pids, h1_undef, h1_np, h1_M, h1_nbm, h1_nbn, h1_pm, h1_pn,
      h1_gid, h1_fr, h1_fw⟩ :=
    gemmPrefix_part1 cfg ch k s1 hpid hM hnbm hnbn
  have hgath' : i32MemVal sMid "gather_index_ptr" k.val = (gatherRow.val : Int) := by
    simpa [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped, h1_mem] using hgath
  have hexp' : i32MemVal sMid "expert_index_ptr" k.val = (expertId : Int) := by
    simpa [i32MemVal, BlockState.readMemValue, BlockState.readMemTyped, h1_mem] using hexp
  obtain ⟨sp, h2_step, h2_mem, h2_pids, h2_undef, h2_np, h2_nbm, h2_gid, h2_tntg, h2_pn, h2_ga,
      h2_tm, h2_ok, h2_aP, h2_bP, h2_acc, h2_fr, h2_fw⟩ :=
    gemmPrefix_part2 cfg ch k sMid h1_M h1_nbm h1_nbn h1_pm h1_pn h1_gid gatherRow hgath' expertId hexp'
  refine ⟨sp, ?_, h2_mem.trans h1_mem, h2_pids.trans h1_pids, h2_undef.trans h1_undef,
      h2_np.trans h1_np, h2_nbm, h2_gid, h2_tntg, h2_pn, h2_ga, h2_tm, h2_ok, h2_aP, h2_bP, h2_acc,
      ?_, ?_⟩
  · unfold gemmPrefixStmts; rw [stepStmts_append_some h1_step, h2_step]
  · unfold gemmPrefixStmts; rw [stmtsFoot_append_some h1_step]; simp only [Foot.seq, h1_fr, Set.empty_union]; exact h2_fr
  · unfold gemmPrefixStmts; rw [stmtsFoot_append_some h1_step]; simp only [Foot.seq, h1_fw, h2_fw, Set.empty_union]

/-- Exact symbolic execution and read/write footprints of `gemmActiveStmts cfg`
(lines `361–397` + `site0` operand prep of `moe_reduce_ar_fixed.py`), executed from the state
`s1` produced by `gemmTopStmts cfg`. Works for arbitrary `cfg`, arbitrary `gatherRow < 2`,
arbitrary `expertId ≥ 0`, arbitrary BF16 `A`/`B` memory, and both null and non-null `A_scale_ptr`. -/
theorem gemmActive_run (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (s1 : BlockState)
    (hpid : s1.regs .nat [] "pid" = some (Tile.scalar (2 * ch.val + k.val)))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (2 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar ((chunkCount cfg.twoChunks : Nat) : Int)))
    (gatherRow : Fin 2)
    (hgath : i32MemVal s1 "gather_index_ptr" k.val = (gatherRow.val : Int))
    (expertId : Nat)
    (hexp : i32MemVal s1 "expert_index_ptr" k.val = (expertId : Int)) :
    ∃ s2, stepStmts (gemmActiveStmts cfg) s1 = some s2 ∧
      s2.pids = s1.pids ∧ s2.undef = s1.undef ∧ s2.numPids = s1.numPids ∧
      GemmProdGuard ch.val s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ (j : Fin cfg.P),
        s2.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (ch.val * cfg.P + j.val)) =
          .of .bf16 (some (scaledLaneGemmVal s1 cfg gatherRow.val expertId (ch.val * cfg.P + j.val)))) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))) →
        s2.mem reg off = s1.mem reg off) ∧
      (stmtsFoot (gemmActiveStmts cfg) s1).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmActiveStmts cfg) s1).2 =
        {x : BlockCell | ∃ j : Fin cfg.P,
          x = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))} := by
  let loopStmt := Stmt.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
    (kStopOp cfg.BK cfg.K) (.constNat 1) (kLoopBody cfg.P cfg.BK cfg.K cfg.sak cfg.sbk)
  let suffixStmts := gemmSuffixStmts cfg
  have hsplit : gemmActiveStmts cfg = gemmPrefixStmts cfg ++ loopStmt :: suffixStmts := gemmActiveStmts_eq cfg
  let aP : Tile .ptr [1, cfg.BK] :=
    ⟨fun x => (("A_ptr" : RegionName), gatherRow.val * cfg.sam + x.2.1.val * cfg.sak)⟩
  let bP : Tile .ptr [cfg.BK, cfg.P] :=
    ⟨fun x => (("B_ptr" : RegionName), expertId * cfg.sbe + x.1.val * cfg.sbk + (ch.val * cfg.P + x.2.1.val) * cfg.sbn)⟩
  let tmTile : Tile .bool [1] := ⟨fun _ => Bool.true⟩
  let gathTile : Tile .int [1] := ⟨fun _ => (gatherRow.val : Int)⟩
  obtain ⟨sp, hsp_step, hsp_mem, hsp_pids, hsp_undef, hsp_np,
      hsp_nbm, hsp_gid, hsp_tntg, hsp_pidn, hsp_gath, hsp_tm, hsp_ok, hsp_aP, hsp_bP, hsp_acc,
      hsp_foot_r, hsp_foot_w⟩ :=
    gemmPrefix_run cfg ch k s1 hpid hM hnbm hnbn gatherRow hgath expertId hexp
  -- Part (b): Execute the K-loop
  have hI0 : KLoopInv sp cfg gatherRow.val expertId ch.val aP bP 0 sp := by
    refine ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, ?_, ?_, ⟨fun _ => some (0 : ℝ)⟩, hsp_acc, fun _ => by simp⟩
    · rw [Nat.zero_mul, shiftPtr_zero]; exact hsp_aP
    · rw [Nat.zero_mul, shiftPtr_zero]; exact hsp_bP
  obtain ⟨sL, hsL_aux, hIL⟩ := forRangeInt_run (kLoopBody cfg.P cfg.BK cfg.K cfg.sak cfg.sbk) (cdiv cfg.K cfg.BK)
    (KLoopInv sp cfg gatherRow.val expertId ch.val aP bP)
    (fun n s hn hI => kLoop_iter_step sp cfg gatherRow.val expertId ch.val aP bP hsp_tm hsp_ok
      (fun _ => rfl) (fun _ _ => rfl) n hn s hI)
    (cdiv cfg.K cfg.BK) 0 sp (by omega) hI0
  have hloop_step : stepStmt loopStmt sp = some sL := by
    unfold loopStmt stepStmt
    have h0 : evalOp (Op.constNat 0).castNatToInt sp = some (Tile.scalar (0 : Int)) := by
      rw [ev_castNatToInt, evalOp_constNat]; rfl
    rw [h0, ev_kStopOp sp cfg.BK cfg.K cfg.hBK cfg.hK32, evalOp_constNat]
    simpa using hsL_aux
  have hloop_foot := kLoop_foot cfg.P cfg.BK cfg.K cfg.sak cfg.sbk sp
    ⟨⟨aP, hsp_aP, fun _ => rfl⟩, ⟨bP, hsp_bP, fun _ => rfl⟩⟩
  obtain ⟨hsL_mem, hsL_pids, hsL_undef, hsL_np, hsL_fr, _, _, accL, haccL_reg, haccL_val⟩ := hIL
  have hsL_lane : ∀ j : Fin cfg.P,
      accL.data (⟨0, by decide⟩, j, PUnit.unit) =
        some (laneGemmSum s1 cfg gatherRow.val expertId (ch.val * cfg.P + j.val)) := by
    intro j
    rw [haccL_val j]
    apply congrArg some
    unfold laneGemmSum
    refine Finset.sum_congr rfl fun t _ => ?_
    simp [laneA, laneB, bf16MemVal_congr hsp_mem, hsp_undef]
  -- Part (c): Execute the 8 suffix statements: offs_cn, c_ptrs, c_mask, if A_scale_ptr, cast, store, site0_arg0/1
  let offsCnTile : Tile .int [cfg.P] := ⟨fun x => ((ch.val * cfg.P + x.1.val : Nat) : Int)⟩
  let cPtrsTile : Tile .ptr [1, cfg.P] :=
    ⟨fun x => ("grouped_gemm_out_ptr", gatherRow.val * cfg.N + (ch.val * cfg.P + x.2.1.val))⟩
  let cMaskTile : Tile .bool [1, cfg.P] := ⟨fun _ => Bool.true⟩
  let u0 := sL.setReg "offs_cn" .int [cfg.P] offsCnTile
  let u1 := u0.setReg "c_ptrs" .ptr [1, cfg.P] cPtrsTile
  let u2 := u1.setReg "c_mask" .bool [1, cfg.P] cMaskTile
  have hsL_pidn : sL.regs .int [] "pid_n" = some (Tile.scalar (ch.val : Int)) :=
    (hsL_fr _ _ _ (by simp [kLoopRegs])).trans hsp_pidn
  have hsL_gath : sL.regs .int [1] "offs_gather_a" = some gathTile :=
    (hsL_fr _ _ _ (by simp [kLoopRegs])).trans hsp_gath
  have hsL_tm : sL.regs .bool [1] "token_mask" = some tmTile :=
    (hsL_fr _ _ _ (by simp [kLoopRegs])).trans hsp_tm
  have hsL_guard : GemmProdGuard ch.val sL := by
    refine ⟨⟨(hsL_fr _ _ _ (by simp [kLoopRegs])).trans hsp_gid.1,
             fun d sh hne => (hsL_fr _ _ _ (by simp [kLoopRegs])).trans (hsp_gid.2 d sh hne)⟩,
            ⟨(hsL_fr _ _ _ (by simp [kLoopRegs])).trans hsp_nbm.1,
             fun d sh hne => (hsL_fr _ _ _ (by simp [kLoopRegs])).trans (hsp_nbm.2 d sh hne)⟩,
            ⟨(hsL_fr _ _ _ (by simp [kLoopRegs])).trans hsp_tntg.1,
             fun d sh hne => (hsL_fr _ _ _ (by simp [kLoopRegs])).trans (hsp_tntg.2 d sh hne)⟩⟩
  have f0 : stepStmt (suffixStmts[0]!) sL = some u0 := by
    dsimp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some]
    apply stepStmt_assign_eq_some
    simp only [evalOp_add, evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_arange,
      evalOp_ref, hsL_pidn, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨j, ⟨⟩⟩
    show (ch.val : Int) * (cfg.P : Int) + (j.val : Int) = ((ch.val * cfg.P + j.val : Nat) : Int)
    push_cast; ring
  have f1 : stepStmt (suffixStmts[1]!) u0 = some u1 := by
    dsimp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    apply stepStmt_assign_eq_some
    have hga : u0.regs .int [1] "offs_gather_a" = some gathTile := by
      simp (disch := decide) only [u0, BlockState.setReg_ne_name, hsL_gath]
    have hoc : u0.regs .int [cfg.P] "offs_cn" = some offsCnTile := BlockState.setReg_same ..
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat,
      evalOp_add, evalOp_mul, ev_expand_col, ev_expand_row, evalOp_ref, hga, hoc, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, j, ⟨⟩⟩
    show (("grouped_gemm_out_ptr" : RegionName), 0 + ((gatherRow.val : Int) * (cfg.N : Int) +
      ((ch.val * cfg.P + j.val : Nat) : Int) * (1 : Int)).toNat) =
      (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))
    rw [Nat.zero_add, toNat_eq (y := gatherRow.val * cfg.N + (ch.val * cfg.P + j.val)) (by push_cast; ring)]
  have f2 : stepStmt (suffixStmts[2]!) u1 = some u2 := by
    dsimp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    apply stepStmt_assign_eq_some
    have htm : u1.regs .bool [1] "token_mask" = some tmTile := by
      simp (disch := decide) only [u1, u0, BlockState.setReg_ne_name, hsL_tm]
    have hoc : u1.regs .int [cfg.P] "offs_cn" = some offsCnTile := by
      simp (disch := decide) only [u1, u0, BlockState.setReg_ne_name, BlockState.setReg_same]
    simp only [ev_boolAnd, ev_expand_col, ev_expand_row, ev_lt,
      evalOp_ref, htm, hoc, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, j, ⟨⟩⟩
    have hlt : ch.val * cfg.P + j.val < cfg.N := by
      have h1 : (ch.val + 1) * cfg.P ≤ chunkCount cfg.twoChunks * cfg.P := Nat.mul_le_mul_right _ ch.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1; exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left j.isLt _) h1
    show (Bool.true && decide (((ch.val * cfg.P + j.val : Nat) : Int) < (cfg.N : Int))) = Bool.true
    simp only [Bool.true_and, decide_eq_true_eq]; omega
  -- Optional scaling `if A_scale_ptr:` (suffixStmts[3]!)
  have hu2_acc : u2.regs .real [1, cfg.P] "accumulator" = some accL := by
    simp (disch := decide) only [u2, u1, u0, BlockState.setReg_ne_name, haccL_reg]
  have hu2_gath : u2.regs .int [1] "offs_gather_a" = some gathTile := by
    simp (disch := decide) only [u2, u1, u0, BlockState.setReg_ne_name, hsL_gath]
  have hu2_tm : u2.regs .bool [1] "token_mask" = some tmTile := by
    simp (disch := decide) only [u2, u1, u0, BlockState.setReg_ne_name, hsL_tm]
  have hu2_mem : u2.mem = s1.mem := by
    show sL.mem = s1.mem; rw [hsL_mem, hsp_mem]
  have hu2_pids : u2.pids = s1.pids := by
    show sL.pids = s1.pids; rw [hsL_pids, hsp_pids]
  have hu2_undef : u2.undef = s1.undef := by
    show sL.undef = s1.undef; rw [hsL_undef, hsp_undef]
  have hu2_np : u2.numPids = s1.numPids := by
    show sL.numPids = s1.numPids; rw [hsL_np, hsp_np]
  have hu2_guard : GemmProdGuard ch.val u2 :=
    ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.1)),
     hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.2.1)),
     hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.2.2))⟩
  obtain ⟨u3, accScaled, f3, hu3_mem, hu3_pids, hu3_undef, hu3_np, hu3_acc, hu3_acc_val,
      hu3_guard, hu3_cp, hu3_cm, hf3_r, hf3_w⟩ :
      ∃ (u3 : BlockState) (accScaled : Tile .real [1, cfg.P]),
        stepStmt (suffixStmts[3]!) u2 = some u3 ∧
        u3.mem = s1.mem ∧ u3.pids = s1.pids ∧ u3.undef = s1.undef ∧ u3.numPids = s1.numPids ∧
        u3.regs .real [1, cfg.P] "accumulator" = some accScaled ∧
        (∀ j : Fin cfg.P, accScaled.data (⟨0, by decide⟩, j, PUnit.unit) =
          some (scaledLaneGemmVal s1 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))) ∧
        GemmProdGuard ch.val u3 ∧
        u3.regs .ptr [1, cfg.P] "c_ptrs" = some cPtrsTile ∧
        u3.regs .bool [1, cfg.P] "c_mask" = some cMaskTile ∧
        (stmtFoot (suffixStmts[3]!) u2).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
        (stmtFoot (suffixStmts[3]!) u2).2 = ∅ := by
    by_cases hsc : cfg.hasScale = Bool.true
    · let scTile : Tile .real [1, 1] := ⟨fun _ => some (fp32MemVal s1 "A_scale_ptr" gatherRow.val)⟩
      let u2a := u2.setReg "__veritile_load_0" .real [1, 1] scTile
      let accS : Tile .real [1, cfg.P] :=
        Tile.bop NumericDType.real.mul Broadcast.nil.consR.consSame accL scTile
      let u2b := u2a.setReg "accumulator" .real [1, cfg.P] accS
      have hcond : evalOp (.constBool cfg.hasScale) u2 = some (Tile.scalar Bool.true) := by
        rw [ev_constBool, hsc]
      have hl0 : stepStmt (.assign .real [1, 1] "__veritile_load_0"
          (.load .real (.region (Region.cast ("A_scale_ptr" : RegionName))
            (Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")).castIntToNat)
            (.mask (Op.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask"))))) u2 = some u2a := by
        apply stepStmt_assign_eq_some
        have hoff_sc : @evalOp .nat [1, 1]
            ((Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")).castIntToNat) u2 =
            some ⟨fun _ => (gatherRow.val : Int).toNat⟩ := by
          change @evalOp .nat (TileShape.insertAxis [1] ⟨1, by simp⟩ 1)
            ((Op.expandDim ⟨1, by simp⟩ (.ref .int [1] "offs_gather_a")).castIntToNat) u2 = _
          rw [ev_castIntToNat, evalOp_expandDim, evalOp_ref, hu2_gath]; rfl
        have hmsk_sc : @evalOp .bool [1, 1]
            (Op.expandDim ⟨1, by simp⟩ (.ref .bool [1] "token_mask")) u2 =
            some ⟨fun _ => Bool.true⟩ := by
          rw [ev_expand_col, evalOp_ref, hu2_tm]; rfl
        rw [ev_load_real_region_mask, hoff_sc, hmsk_sc]
        simp only [Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro _
        show (if Bool.true then u2.readMemValue .real "A_scale_ptr" ((gatherRow.val : Int).toNat)
              else FloatDType.real.ofReal (u2.undef "A_scale_ptr" ((gatherRow.val : Int).toNat))) =
          some (fp32MemVal s1 "A_scale_ptr" gatherRow.val)
        simp only [↓reduceIte, Int.toNat_natCast, readMemValue_real, fp32MemVal_congr hu2_mem]
      have hm0 : stepStmt (.assign .real [1, cfg.P] "accumulator"
          (.mul .real Broadcast.nil.consR.consSame (.ref .real [1, cfg.P] "accumulator")
            (.ref .real [1, 1] "__veritile_load_0"))) u2a = some u2b := by
        apply stepStmt_assign_eq_some
        have hacc2a : u2a.regs .real [1, cfg.P] "accumulator" = some accL := by
          simp (disch := decide) only [u2a, BlockState.setReg_ne_name, hu2_acc]
        have hsc2a : u2a.regs .real [1, 1] "__veritile_load_0" = some scTile := BlockState.setReg_same ..
        simp only [evalOp_mul, evalOp_ref, hacc2a, hsc2a, Option.bind_eq_bind, Option.bind_some]; rfl
      refine ⟨u2b, accS, ?_, hu2_mem, hu2_pids, hu2_undef, hu2_np,
          BlockState.setReg_same .., ?_, ?_, ?_, ?_, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) u2 = some u2b
        simp only [stepStmt, hcond, Option.bind_some, Tile.scalar, ↓reduceIte]
        rw [stepStmts_cons_some hl0, stepStmts_cons_some hm0]; exact stepStmts.nil
      · intro j
        show WithBot.realMul (accL.data (⟨0, by decide⟩, j, PUnit.unit))
          (some (fp32MemVal s1 "A_scale_ptr" gatherRow.val)) =
          some (scaledLaneGemmVal s1 cfg gatherRow.val expertId (ch.val * cfg.P + j.val))
        rw [hsL_lane j]
        simp [scaledLaneGemmVal, hsc, WithBot.realMul]
      · refine ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu2_guard.1),
                hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu2_guard.2.1),
                hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu2_guard.2.2)⟩
      · simp (disch := decide) only [u2b, u2a, u2, u1, BlockState.setReg_ne_name, BlockState.setReg_same]
      · simp (disch := decide) only [u2b, u2a, u2, BlockState.setReg_ne_name, BlockState.setReg_same]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).1 ⊆ _
        simp only [stmtFoot, hcond, Tile.scalar, ↓reduceIte, opReads, Set.empty_union]
        rw [stmtsFoot_cons_some hl0, stmtsFoot_cons_some hm0]
        intro x hx
        simp only [Foot.seq, stmtFoot, stmtsFoot, opReads, opReads_cin_col,
          opReads_expand_col, memReads, maskReads, accessCells,
          Set.union_empty, Set.empty_union, Set.mem_union, Set.mem_empty_iff_false, or_false,
          false_or, Set.mem_setOf_eq] at hx
        obtain ⟨_, _, _, _, rfl⟩ := hx
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).2 = ∅
        simp only [stmtFoot, hcond, Tile.scalar, ↓reduceIte]
        rw [stmtsFoot_cons_some hl0, stmtsFoot_cons_some hm0]
        simp [Foot.seq, stmtFoot, stmtsFoot]
    · have hscF : cfg.hasScale = Bool.false := by cases h : cfg.hasScale <;> simp_all
      have hcond : evalOp (.constBool cfg.hasScale) u2 = some (Tile.scalar Bool.false) := by
        rw [ev_constBool, hscF]
      refine ⟨u2, accL, ?_, hu2_mem, hu2_pids, hu2_undef, hu2_np,
          hu2_acc, ?_, hu2_guard, ?_, BlockState.setReg_same .., ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) u2 = some u2
        simp only [stepStmt, hcond, Bind.bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte]
      · intro j
        rw [hsL_lane j]; simp [scaledLaneGemmVal, hscF]
      · simp (disch := decide) only [u2, u1, BlockState.setReg_ne_name, BlockState.setReg_same]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).1 ⊆ _
        simp only [stmtFoot, hcond, Tile.scalar, Bool.false_eq_true, ↓reduceIte, Foot.seq, opReads,
          Set.empty_union, Set.empty_subset]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).2 = ∅
        simp only [stmtFoot, hcond, Tile.scalar, Bool.false_eq_true, ↓reduceIte, Foot.seq, Set.empty_union]
  -- Cast `.real → .bf16` (suffixStmts[4]!)
  let accBf16 : Tile .bf16 [1, cfg.P] := ⟨fun x => FloatDType.cast .real .bf16 (accScaled.data x)⟩
  let u4 := u3.setReg "accumulator" .bf16 [1, cfg.P] accBf16
  have f4 : stepStmt (suffixStmts[4]!) u3 = some u4 := by
    dsimp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    apply stepStmt_assign_eq_some
    rw [show @evalOp .bf16 [1, cfg.P] _ u3 = @evalOp FloatDType.bf16.toTileDType [1, cfg.P] _ u3 from rfl,
        evalOp_castFloat .real .bf16, ev_withPrecision, evalOp_ref, hu3_acc]; rfl
  -- Masked BF16 scatter store to `grouped_gemm_out_ptr` (suffixStmts[5]!)
  have hu4_cp : u4.regs .ptr [1, cfg.P] "c_ptrs" = some cPtrsTile := by
    simp (disch := decide) only [u4, BlockState.setReg_ne_name, hu3_cp]
  have hu4_cm : u4.regs .bool [1, cfg.P] "c_mask" = some cMaskTile := by
    simp (disch := decide) only [u4, BlockState.setReg_ne_name, hu3_cm]
  have hu4_acc : u4.regs .bf16 [1, cfg.P] "accumulator" = some accBf16 := BlockState.setReg_same ..
  let storeStep : BlockState → TileIndex [1, cfg.P] → BlockState := fun acc idx =>
    if cMaskTile.data idx then
      acc.writeMemTyped .bf16 (cPtrsTile.data idx).1 (cPtrsTile.data idx).2 (accBf16.data idx)
    else acc
  let u5 := (TileShape.allIndices [1, cfg.P]).foldl storeStep u4
  have f5 : stepStmt (suffixStmts[5]!) u4 = some u5 := by
    show stepStmt (.store .bf16 [1, cfg.P] (.ptr (.ref .ptr [1, cfg.P] "c_ptrs"))
      (.ref .bf16 [1, cfg.P] "accumulator") (.mask (.ref .bool [1, cfg.P] "c_mask"))) u4 = some u5
    simp only [stepStmt, evalOp_ref, hu4_acc, hu4_cp, hu4_cm, Option.bind_eq_bind, Option.bind_some]
    rfl
  have hu5_meta := foldl_bf16_meta storeStep "grouped_gemm_out_ptr"
    (fun idx => gatherRow.val * cfg.N + (ch.val * cfg.P + idx.2.1.val))
    (fun idx => accBf16.data idx) (fun idx => cMaskTile.data idx)
    (fun _ _ => rfl) (TileShape.allIndices [1, cfg.P]) u4
  have hu5_guard : GemmProdGuard ch.val u5 := by
    have hr : u5.regs = u4.regs := hu5_meta.1
    have hg4 : GemmProdGuard ch.val u4 :=
      ⟨hasReg_setReg_ne _ (by decide) hu3_guard.1,
       hasReg_setReg_ne _ (by decide) hu3_guard.2.1,
       hasReg_setReg_ne _ (by decide) hu3_guard.2.2⟩
    exact ⟨⟨by rw [hr]; exact hg4.1.1, fun d sh hne => by rw [hr]; exact hg4.1.2 d sh hne⟩,
           ⟨by rw [hr]; exact hg4.2.1.1, fun d sh hne => by rw [hr]; exact hg4.2.1.2 d sh hne⟩,
           ⟨by rw [hr]; exact hg4.2.2.1, fun d sh hne => by rw [hr]; exact hg4.2.2.2 d sh hne⟩⟩
  -- `site0_arg0` and `site0_arg1` (suffixStmts[6]!, suffixStmts[7]!)
  let u6 := u5.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val))
  let u7 := u6.setReg "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))
  have f6 : stepStmt (suffixStmts[6]!) u5 = some u6 := by
    dsimp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    apply stepStmt_assign_eq_some
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_ref, hu5_guard.1.1,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show (("gemm_counter" : RegionName), 0 + (ch.val : Int).toNat) = (("gemm_counter" : RegionName), ch.val)
    simp
  have f7 : stepStmt (suffixStmts[7]!) u6 = some u7 := by
    dsimp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    apply stepStmt_assign_eq_some
    simp [ev_constInt]
  have hsuf_eq : suffixStmts = [suffixStmts[0]!, suffixStmts[1]!, suffixStmts[2]!, suffixStmts[3]!,
      suffixStmts[4]!, suffixStmts[5]!, suffixStmts[6]!, suffixStmts[7]!] := rfl
  have hsuf_step : stepStmts suffixStmts sL = some u7 := by
    rw [hsuf_eq, stepStmts_cons_some f0, stepStmts_cons_some f1, stepStmts_cons_some f2,
        stepStmts_cons_some f3, stepStmts_cons_some f4, stepStmts_cons_some f5,
        stepStmts_cons_some f6, stepStmts_cons_some f7]; exact stepStmts.nil
  -- Store write footprint exactness
  have hf5_foot : stmtFoot (suffixStmts[5]!) u4 =
      (∅, {x : BlockCell | ∃ j : Fin cfg.P,
        x = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))}) := by
    apply Prod.ext
    · ext x
      simp [suffixStmts, gemmSuffixStmts, stmtFoot, opReads, memReads, maskReads]
    · ext x
      simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.getD_some, stmtFoot, accessCells, MaskOpt.Active, evalOp_ref,
        hu4_cp, hu4_cm, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq]
      constructor
      · rintro ⟨⟨_, j, ⟨⟩⟩, _, rfl⟩; exact ⟨j, rfl⟩
      · rintro ⟨j, rfl⟩; exact ⟨(⟨0, by decide⟩, j, PUnit.unit), rfl, rfl⟩
  -- Assemble all conclusions
  refine ⟨u7, ?_, by show u5.pids = s1.pids; rw [hu5_meta.2.1]; exact hu3_pids,
      by show u5.undef = s1.undef; rw [hu5_meta.2.2.1]; exact hu3_undef,
      by show u5.numPids = s1.numPids; rw [hu5_meta.2.2.2]; exact hu3_np,
      ?_, hasReg_setReg_ne _ (by decide) (hasReg_setReg_same ..),
      hasReg_setReg_same .., ?_, ?_, ?_, ?_⟩
  · rw [hsplit, stepStmts_append_some hsp_step, stepStmts_cons_some hloop_step, hsuf_step]
  · exact ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu5_guard.1),
           hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu5_guard.2.1),
           hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu5_guard.2.2)⟩
  · intro j
    show u5.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (ch.val * cfg.P + j.val)) = _
    have hnd : (TileShape.allIndices [1, cfg.P]).Nodup := TileShape.allIndices_nodup [1, cfg.P]
    have hmem : ((⟨0, by decide⟩, j, PUnit.unit) : TileIndex [1, cfg.P]) ∈ TileShape.allIndices [1, cfg.P] :=
      TileShape.mem_allIndices _ _
    have huniq : ∀ y ∈ TileShape.allIndices [1, cfg.P], cMaskTile.data y = Bool.true →
        gatherRow.val * cfg.N + (ch.val * cfg.P + y.2.1.val) =
        gatherRow.val * cfg.N + (ch.val * cfg.P + j.val) →
        y = (⟨0, by decide⟩, j, PUnit.unit) := by
      rintro ⟨i', j', ⟨⟩⟩ _ _ hoff
      dsimp only at hoff
      have hi' : i' = ⟨0, by decide⟩ := Fin.ext (by omega)
      have hj' : j' = j := Fin.ext (Nat.add_left_cancel (Nat.add_left_cancel hoff))
      subst hi'; subst hj'; rfl
    have hat := foldl_bf16_at storeStep "grouped_gemm_out_ptr"
      (fun idx => gatherRow.val * cfg.N + (ch.val * cfg.P + idx.2.1.val))
      (fun idx => accBf16.data idx) (fun idx => cMaskTile.data idx)
      (fun _ _ => rfl) (TileShape.allIndices [1, cfg.P]) hnd
      (⟨0, by decide⟩, j, PUnit.unit) hmem rfl huniq u4
    refine hat.trans ?_
    show MemCell.of .bf16 (FloatDType.bf16.ofReal (FloatDType.bf16.storeValue
      (FloatDType.cast .real .bf16 (accScaled.data (⟨0, by decide⟩, j, PUnit.unit))))) = _
    rw [hu3_acc_val j]; rfl
  · intro reg off hne
    show u5.mem reg off = s1.mem reg off
    have hfr := foldl_bf16_frame storeStep "grouped_gemm_out_ptr"
      (fun idx => gatherRow.val * cfg.N + (ch.val * cfg.P + idx.2.1.val))
      (fun idx => accBf16.data idx) (fun idx => cMaskTile.data idx)
      (fun _ _ => rfl) reg off (TileShape.allIndices [1, cfg.P]) u4
      (fun idx _ _ => hne idx.2.1)
    exact hfr.trans (congrFun (congrFun hu3_mem reg) off)
  · rw [hsplit, stmtsFoot_append_some hsp_step, stmtsFoot_cons_some hloop_step, hsuf_eq,
        stmtsFoot_cons_some f0, stmtsFoot_cons_some f1, stmtsFoot_cons_some f2,
        stmtsFoot_cons_some f3, stmtsFoot_cons_some f4, stmtsFoot_cons_some f5,
        stmtsFoot_cons_some f6, stmtsFoot_cons_some f7]
    intro x hx
    simp only [Foot.seq, Set.mem_union] at hx
    rcases hx with h | h | h | h | h | h | h | h | h | h | h
    · exact hsp_foot_r h
    · exact hloop_foot.1 h
    · simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD,
        List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads, Set.union_empty] at h
      exact False.elim h
    · simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD,
        List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads,
        opReads_castIntToNat_eq, opReads_expand_col, opReads_expand_row, Set.union_empty] at h
      exact False.elim h
    · simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD,
        List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads,
        opReads_expand_col, opReads_expand_row, Set.union_empty] at h
      exact False.elim h
    · exact hf3_r h
    · simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD,
        List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads,
        opReads_castFloat_bf16, opReads_withPrecision_real] at h
      exact False.elim h
    · rw [hf5_foot] at h; exact False.elim h
    · simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD,
        List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads,
        opReads_castIntToNat_eq, Set.union_empty] at h
      exact False.elim h
    · simp only [suffixStmts, gemmSuffixStmts, List.getElem!_eq_getElem?_getD,
        List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, stmtFoot, opReads] at h
      exact False.elim h
    · simp only [stmtsFoot] at h; exact False.elim h
  · rw [hsplit, stmtsFoot_append_some hsp_step, stmtsFoot_cons_some hloop_step, hsuf_eq,
        stmtsFoot_cons_some f0, stmtsFoot_cons_some f1, stmtsFoot_cons_some f2,
        stmtsFoot_cons_some f3, stmtsFoot_cons_some f4, stmtsFoot_cons_some f5,
        stmtsFoot_cons_some f6, stmtsFoot_cons_some f7]
    dsimp only [loopStmt]
    simp only [Foot.seq, hsp_foot_w, hloop_foot.2, hf3_w, hf5_foot, stmtsFoot,
      Set.empty_union, Set.union_empty]
    simp [suffixStmts, gemmSuffixStmts, stmtFoot]

/-! ### Section 6: Exact `Cursor.prepare` Characterization of All 4 Compiled Producer Cuts -/

/-- Entry precondition on `b : BlockState` for Cut 0 of `gemmProd cfg r ch k`:
- `b.pids 0 = 2 * ch + k` (automatically true for `σ.view (gemmProd cfg r ch k)`)
- `M_ptr[0] = 2`, `0 ≤ gather_index_ptr[k] < 2`, `0 ≤ expert_index_ptr[k]`. -/
def GemmCut0Ready (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (b : BlockState) : Prop :=
  b.pids 0 = 2 * ch.val + k.val ∧
  i32MemVal b "M_ptr" 0 = 2 ∧
  (∃ g : Fin 2, i32MemVal b "gather_index_ptr" k.val = (g.val : Int)) ∧
  (∃ e : Nat, i32MemVal b "expert_index_ptr" k.val = (e : Int))

/-- Combined Cut 0 execution theorem (`gemmTopStmts cfg ++ gemmActiveStmts cfg`). -/
theorem gemmCut0_step_and_foot (cfg : GemmConfig) (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2)
    (b : BlockState)
    (hpid : b.pids 0 = 2 * ch.val + k.val)
    (hM : i32MemVal b "M_ptr" 0 = 2)
    (gatherRow : Fin 2)
    (hgath : i32MemVal b "gather_index_ptr" k.val = (gatherRow.val : Int))
    (expertId : Nat)
    (hexp : i32MemVal b "expert_index_ptr" k.val = (expertId : Int)) :
    ∃ s2, stepStmts (gemmCut0Code cfg) b = some s2 ∧
      s2.pids = b.pids ∧ s2.undef = b.undef ∧ s2.numPids = b.numPids ∧
      GemmProdGuard ch.val s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ (j : Fin cfg.P),
        s2.mem "grouped_gemm_out_ptr" (gatherRow.val * cfg.N + (ch.val * cfg.P + j.val)) =
          .of .bf16 (some (scaledLaneGemmVal b cfg gatherRow.val expertId (ch.val * cfg.P + j.val)))) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ j : Fin cfg.P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))) →
        s2.mem reg off = b.mem reg off) ∧
      (stmtsFoot (gemmCut0Code cfg) b).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmCut0Code cfg) b).2 =
        {x : BlockCell | ∃ j : Fin cfg.P,
          x = (("grouped_gemm_out_ptr" : RegionName), gatherRow.val * cfg.N + (ch.val * cfg.P + j.val))} := by
  obtain ⟨s1, hs1_step, hs1_mem, hs1_pids, hs1_undef, hs1_np, hs1_pid, hs1_M, hs1_nbm, hs1_nbn, _, hs1_foot⟩ :=
    gemmTop_run cfg ch k b hpid hM
  have hg1 : i32MemVal s1 "gather_index_ptr" k.val = (gatherRow.val : Int) := by
    have : i32MemVal s1 "gather_index_ptr" k.val = i32MemVal b "gather_index_ptr" k.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans hgath
  have he1 : i32MemVal s1 "expert_index_ptr" k.val = (expertId : Int) := by
    have : i32MemVal s1 "expert_index_ptr" k.val = i32MemVal b "expert_index_ptr" k.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans hexp
  obtain ⟨s2, hs2_step, hs2_pids, hs2_undef, hs2_np, hs2_guard, hs2_a0, hs2_a1, hs2_out, hs2_frame,
      hs2_fr, hs2_fw⟩ :=
    gemmActive_run cfg ch k s1 hs1_pid hs1_M hs1_nbm hs1_nbn gatherRow hg1 expertId he1
  refine ⟨s2, ?_, hs2_pids.trans hs1_pids, hs2_undef.trans hs1_undef, hs2_np.trans hs1_np,
      hs2_guard, hs2_a0, hs2_a1, ?_, ?_, ?_, ?_⟩
  · unfold gemmCut0Code; rw [stepStmts_append_some hs1_step, hs2_step]
  · intro j
    rw [hs2_out j]
    congr 2
    unfold scaledLaneGemmVal laneGemmSum
    simp only [fp32MemVal_congr hs1_mem, laneA, laneB, bf16MemVal_congr hs1_mem, hs1_undef]
  · intro reg off hne
    exact (hs2_frame reg off hne).trans (by rw [hs1_mem])
  · unfold gemmCut0Code
    rw [stmtsFoot_append_some hs1_step, hs1_foot]
    intro x hx
    simp only [Foot.seq, Set.mem_union, Set.mem_singleton_iff] at hx
    rcases hx with rfl | h
    · exact Or.inl rfl
    · exact hs2_fr h
  · unfold gemmCut0Code
    rw [stmtsFoot_append_some hs1_step, hs1_foot]
    simp [Foot.seq, hs2_fw]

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

private theorem chunk_cases {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) :
    ch.val = 0 ∨ ch.val = 1 := by
  have h := ch.isLt
  cases twoChunks
  · simp only [chunkCount, Bool.false_eq_true, ↓reduceIte] at h; omega
  · simp only [chunkCount, ↓reduceIte] at h; omega

private theorem gemmProd_cut0_prepare_aux (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b s1 s2 : BlockState)
    (hs1 : stepStmts (gemmTopStmts cfg) b =
      some (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)))
    (hs2 : stepStmts (gemmActiveStmts cfg)
      (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (gemmCursorOf cfg r ch.val .counter).prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmCut0Code cfg ∧
      cut.next = some (gProdCounter r ch.val, gemmAfterCounterCursor cfg) := by
  have hnx : ((gemmCursorOf cfg r ch.val .counter).prepare (gemmProdArgs cfg r ch k) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut0Code cfg, some (gProdCounter r ch.val, gemmAfterCounterCursor cfg)) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0] at hs2 ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hs1
        conv_lhs => arg 2; step_code hs2
        rfl'
    · rw [h1] at hs2 ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hs1
        conv_lhs => arg 2; step_code hs2
        rfl'
  cases h : (gemmCursorOf cfg r ch.val .counter).prepare (gemmProdArgs cfg r ch k) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-- Cut 0 `Cursor.prepare` theorem directly on the compiled `d5GemmProdBody cfg`:
evaluating `(d5GemmProdBody cfg).start` executes `gemmCut0Code cfg` (the entire compiled GEMM body)
and emits `gProdCounter r ch.val` (GPU `acq_rel` atomic add `+1` on `gemm_counter[ch]`) with
continuation `gemmAfterCounterCursor cfg`. -/
theorem gemmProd_cut0_prepare (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b : BlockState)
    (hready : GemmCut0Ready cfg ch k b) :
    ∃ cut,
      (gemmCursorOf cfg r ch.val .counter).prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmCut0Code cfg ∧
      cut.next = some (gProdCounter r ch.val, gemmAfterCounterCursor cfg) := by
  obtain ⟨hpid, hM, ⟨g, hg⟩, ⟨e, he⟩⟩ := hready
  obtain ⟨s1, hs1_step, hs1_mem, _, _, _, hs1_pid, hs1_M, hs1_nbm, hs1_nbn, hs1_cond, _⟩ :=
    gemmTop_run cfg ch k b hpid hM
  have hg1 : i32MemVal s1 "gather_index_ptr" k.val = (g.val : Int) := by
    have : i32MemVal s1 "gather_index_ptr" k.val = i32MemVal b "gather_index_ptr" k.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans hg
  have he1 : i32MemVal s1 "expert_index_ptr" k.val = (e : Int) := by
    have : i32MemVal s1 "expert_index_ptr" k.val = i32MemVal b "expert_index_ptr" k.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans he
  obtain ⟨s2, hs2_step, _, _, _, _, hs2_a0, hs2_a1, _, _, _, _⟩ :=
    gemmActive_run cfg ch k s1 hs1_pid hs1_M hs1_nbm hs1_nbn g hg1 e he1
  have hs1_eq : s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true) = s1 :=
    setReg_idempotent hs1_cond
  have hs2_eq : (s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) = s2 := by
    rw [setReg_idempotent hs2_a0, setReg_idempotent hs2_a1]
  rw [← hs1_eq] at hs1_step hs2_step
  rw [← hs2_eq] at hs2_step
  exact gemmProd_cut0_prepare_aux cfg r ch k b s1 s2 hs1_step hs2_step

/-! #### Cuts 1a, 1b, and 2 (`afterFirst`, `afterLast`, `reset`) -/

def gemmCut1FirstCode (cfg : GemmConfig) : List Stmt := gemmAfterCounterStmts cfg
def gemmCut1LastCode (cfg : GemmConfig) : List Stmt :=
  gemmAfterCounterStmts cfg ++ gemmBeforeBarrierStmts cfg

set_option maxRecDepth 20000 in
theorem gemmProd_cut1_first_prepare (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : GemmProdGuard ch.val b) :
    ∃ cut,
      (gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmCut1FirstCode cfg ∧
      cut.next = none := by
  rw [← withGemmProdGuard_eq hg]
  have hnx : ((gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k) (withGemmProdGuard ch.val b)).map
      (fun c => (c.evaluated.code, c.next)) = some (gemmCut1FirstCode cfg, none) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl'
    · rw [h1]; fin_cases r <;> rfl'
  cases h : (gemmCursorOf cfg r ch.val .afterFirst).prepare (gemmProdArgs cfg r ch k) (withGemmProdGuard ch.val b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem gemmProd_cut1_last_prepare (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : GemmProdGuard ch.val b) :
    ∃ cut,
      (gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmCut1LastCode cfg ∧
      cut.next = some (gProdBarrier r ch.val, gemmAfterBarrierCursor cfg) := by
  rw [← withGemmProdGuard_eq hg]
  have hnx : ((gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k) (withGemmProdGuard ch.val b)).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut1LastCode cfg, some (gProdBarrier r ch.val, gemmAfterBarrierCursor cfg)) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl'
    · rw [h1]; fin_cases r <;> rfl'
  cases h : (gemmCursorOf cfg r ch.val .afterLast).prepare (gemmProdArgs cfg r ch k) (withGemmProdGuard ch.val b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

theorem gemmResetStmts_eq (cfg : GemmConfig) :
    gemmResetStmts cfg =
      [.store .int [] (.region (Region.cast ("gemm_counter" : RegionName))
        (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none] := rfl

theorem gemmReset_step (cfg : GemmConfig) (ch : Nat) (b : BlockState) (hg : GemmProdGuard ch b) :
    stepStmts (gemmResetStmts cfg) b = some (b.writeMemTyped .int "gemm_counter" ch (0 : Int)) := by
  rw [gemmResetStmts_eq]
  have hs : stepStmt (.store .int [] (.region (Region.cast ("gemm_counter" : RegionName))
      (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none) b =
      some (b.writeMemTyped .int "gemm_counter" ch (0 : Int)) := by
    unfold stepStmt
    have h0 : evalOp (Op.intToSigned 32 (.constInt 0)) b = some (Tile.scalar (0 : Int)) := by
      rw [eval_intToSigned, ev_constInt]; rfl
    have h1 : evalOp (Op.ref .int [] "group_id").castIntToNat b = some (Tile.scalar ch) := by
      rw [ev_castIntToNat, evalOp_ref, hg.1.1]
      apply congrArg some; apply Tile.ext; intro _; rfl
    rw [h0]
    simp only [Bind.bind, Option.bind, h1, TileShape.allIndices, List.foldl_cons, List.foldl_nil,
      Region.cast, Tile.scalar, ↓reduceIte]
  rw [stepStmts_cons_some hs]; exact stepStmts.nil

theorem gemmReset_foot (cfg : GemmConfig) (ch : Nat) (b : BlockState) (hg : GemmProdGuard ch b) :
    stmtsFoot (gemmResetStmts cfg) b = (∅, {(("gemm_counter" : RegionName), ch)}) := by
  rw [gemmResetStmts_eq]
  have h1 : evalOp (Op.ref .int [] "group_id").castIntToNat b = some (Tile.scalar ch) := by
    rw [ev_castIntToNat, evalOp_ref, hg.1.1]
    apply congrArg some; apply Tile.ext; intro _; rfl
  have hs : stepStmt (.store .int [] (.region (Region.cast ("gemm_counter" : RegionName))
      (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none) b =
      some (b.writeMemTyped .int "gemm_counter" ch (0 : Int)) := by
    have := gemmReset_step cfg ch b hg
    rw [gemmResetStmts_eq] at this
    unfold stepStmts at this
    cases hst : stepStmt _ b with
    | none => simp [hst] at this
    | some s' => simp [hst, stepStmts] at this; subst this; rfl
  rw [stmtsFoot_cons_some hs]
  apply Prod.ext
  · ext x; simp [Foot.seq, stmtFoot, stmtsFoot, opReads, memReads, maskReads,
      Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt]
  · ext ⟨rg, off⟩
    simp only [Foot.seq, stmtFoot, stmtsFoot, accessCells, MaskOpt.Active, h1, Region.cast,
      Tile.scalar, Option.some.injEq, exists_eq_left', Set.union_empty, Set.mem_setOf_eq,
      Set.mem_singleton_iff, Prod.mk.injEq, exists_const, true_and]

set_option maxRecDepth 20000 in
theorem gemmProd_cut2_reset_prepare (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : GemmProdGuard ch.val b) :
    ∃ cut,
      (gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmResetStmts cfg ∧
      cut.next = none := by
  have hstep := gemmReset_step cfg ch.val b hg
  have hnx : ((gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k) b).map
      (fun c => (c.evaluated.code, c.next)) = some (gemmResetStmts cfg, none) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0] at hstep ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hstep
        rfl'
    · rw [h1] at hstep ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hstep
        rfl'
  cases h : (gemmCursorOf cfg r ch.val .reset).prepare (gemmProdArgs cfg r ch k) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

private def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .natRequire a b | .intRequire a b
  | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

private def isPureAssign : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

private def isPureAssignGuardPres : Stmt → Bool
  | .assign _ _ nm op =>
    pureOp op && (nm != "group_id") && (nm != "num_block_m") && (nm != "tiles_n_this_group")
  | _ => Bool.false

private theorem opReads_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh), pureOp o = Bool.true → ∀ b, opReads o b = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _
  | _, _, .ref .., _, _ | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _
  | _, _, .ptrBase _, _, _ | _, _, .arange _, _, _ => by rw [opReads]
  | _, _, .boolNot a, h, b | _, _, .full _ a, h, b | _, _, .broadcast a _, h, b
  | _, _, .castNatToInt a, h, b | _, _, .castIntToNat a, h, b
  | _, _, .castFloat _ _ a, h, b | _, _, .withPrecision _ _ a, h, b
  | _, _, .expandDim _ a, h, b => by rw [opReads]; exact opReads_pureOp a h b
  | _, _, .eq _ _ a c, h, b | _, _, .ne _ _ a c, h, b | _, _, .le _ _ a c, h, b
  | _, _, .ge _ _ a c, h, b | _, _, .gt _ _ a c, h, b | _, _, .lt _ _ a c, h, b
  | _, _, .boolAnd _ a c, h, b | _, _, .boolOr _ a c, h, b | _, _, .ptrAdd _ a c, h, b
  | _, _, .add _ _ a c, h, b | _, _, .sub _ _ a c, h, b | _, _, .mul _ _ a c, h, b
  | _, _, .natRequire a c, h, b | _, _, .intRequire a c, h, b
  | _, _, .floorDiv _ _ a c, h, b | _, _, .mod _ _ a c, h, b => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp h
    rw [opReads, opReads_pureOp a ha b, opReads_pureOp c hc b, Set.empty_union]
  | _, _, .where c x y, h, b => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    rw [opReads, opReads_pureOp c hc b, opReads_pureOp x hx b, opReads_pureOp y hy b,
      Set.empty_union, Set.empty_union]
  | _, _, .sqrtRN .., h, _ | _, _, .reduceSumInt .., h, _
  | _, _, .negInf, h, _ | _, _, .rand .., h, _ | _, _, .randTensor .., h, _ | _, _, .philox4x32 .., h, _
  | _, _, .uniform32 .., h, _ | _, _, .negFloat .., h, _ | _, _, .absFloat .., h, _ | _, _, .floatToInt .., h, _
  | _, _, .floatToNat .., h, _ | _, _, .castRealToInt8 .., h, _ | _, _, .decodeFloat8E5 .., h, _ | _, _, .div .., h, _
  | _, _, .divRN .., h, _ | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _ | _, _, .bitXor .., h, _
  | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _ | _, _, .exp .., h, _ | _, _, .libdeviceExp .., h, _
  | _, _, .libdeviceLog .., h, _ | _, _, .libdeviceExpm1 .., h, _ | _, _, .libdeviceLog1p .., h, _
  | _, _, .libdeviceTanh .., h, _ | _, _, .exp2 .., h, _ | _, _, .log .., h, _ | _, _, .log2 .., h, _
  | _, _, .sigmoid .., h, _ | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _ | _, _, .libdeviceRsqrt .., h, _
  | _, _, .tanh .., h, _ | _, _, .sin .., h, _ | _, _, .cos .., h, _ | _, _, .tan .., h, _ | _, _, .atan .., h, _
  | _, _, .cosh .., h, _ | _, _, .sinh .., h, _ | _, _, .erf .., h, _ | _, _, .minPosInf .., h, _
  | _, _, .max2 .., h, _ | _, _, .maximumFloat .., h, _ | _, _, .pow .., h, _ | _, _, .libdevicePowi .., h, _
  | _, _, .ite .., h, _ | _, _, .reduceMin .., h, _ | _, _, .reduceMax .., h, _ | _, _, .reduceMaxNat .., h, _
  | _, _, .reduceMaxInt .., h, _ | _, _, .reduceSum .., h, _ | _, _, .reduceSumBool .., h, _
  | _, _, .reduceSumTyped .., h, _ | _, _, .reduceMaxTyped .., h, _ | _, _, .scan .., h, _ | _, _, .argMax .., h, _
  | _, _, .argMaxInt .., h, _ | _, _, .indexedMaxValue .., h, _ | _, _, .argMaxTyped .., h, _ | _, _, .argMin .., h, _
  | _, _, .sort .., h, _ | _, _, .dot .., h, _ | _, _, .dotTyped .., h, _ | _, _, .dotAcc .., h, _
  | _, _, .dotInt .., h, _ | _, _, .transpose .., h, _ | _, _, .reshape .., h, _ | _, _, .remap .., h, _
  | _, _, .join .., h, _ | _, _, .split .., h, _ | _, _, .ptrSub .., h, _ | _, _, .makeBlockPtr .., h, _
  | _, _, .makeBlockPtrDyn .., h, _ | _, _, .makeBlockPtrDynOffsets .., h, _ | _, _, .makeBlockPtrDynMetadata .., h, _
  | _, _, .advanceBlockPtr .., h, _ | _, _, .advanceBlockPtrDyn .., h, _ | _, _, .load .., h, _
  | _, _, .natToReal .., h, _ | _, _, .intToReal .., h, _ | _, _, .minimumFloat .., h, _ => Bool.noConfusion h

private theorem stmtsFoot_of_pureAssign (code : List Stmt) (h : code.all isPureAssign = Bool.true)
    (b : BlockState) : stmtsFoot code b = (∅, ∅) := by
  induction code generalizing b with
  | nil => simp [stmtsFoot]
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    cases st with
    | assign d sh nm op =>
      have hr : opReads op b = ∅ := opReads_pureOp op h.1 b
      rw [stmtsFoot]; simp only [stmtFoot, hr, Foot.seq]
      cases stepStmt (.assign d sh nm op) b <;> simp [ih h.2]
    | _ => simp [isPureAssign] at h

private theorem stepStmts_pureAssign_preserves {code : List Stmt} (h : code.all isPureAssign = Bool.true)
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids := by
  induction code generalizing b with
  | nil => rw [stepStmts] at hrun; cases hrun; exact ⟨rfl, rfl, rfl, rfl⟩
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      obtain ⟨hm, hp, hu, hn⟩ := ih h.2 hrun
      cases st with
      | assign d sh nm op =>
        obtain ⟨_, _, rfl⟩ := step_assign_inv hst
        exact ⟨hm, hp, hu, hn⟩
      | _ => simp [isPureAssign] at h

private theorem stepStmts_pureAssignGuardPres {code : List Stmt}
    (h : code.all isPureAssignGuardPres = Bool.true)
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    ∀ dt sh nm, (nm = "group_id" ∨ nm = "num_block_m" ∨ nm = "tiles_n_this_group") →
      b'.regs dt sh nm = b.regs dt sh nm := by
  induction code generalizing b with
  | nil => rw [stepStmts] at hrun; cases hrun; intro _ _ _ _; rfl
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      intro dt sh nm hnm
      rw [ih h.2 hrun dt sh nm hnm]
      cases st with
      | assign d s n op =>
        simp only [isPureAssignGuardPres, Bool.and_eq_true, bne_iff_ne] at h
        obtain ⟨_, _, rfl⟩ := step_assign_inv hst
        have hne : nm ≠ n := by
          rcases hnm with rfl | rfl | rfl
          · exact Ne.symm h.1.1.1.2
          · exact Ne.symm h.1.1.2
          · exact Ne.symm h.1.2
        simp [BlockState.setReg, hne]
      | _ => simp [isPureAssignGuardPres] at h

set_option maxRecDepth 20000 in
private theorem gemmCut1First_allPure (cfg : GemmConfig) :
    (gemmCut1FirstCode cfg).all isPureAssign = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem gemmCut1Last_allPure (cfg : GemmConfig) :
    (gemmCut1LastCode cfg).all isPureAssign = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem gemmCut1Last_guardPres (cfg : GemmConfig) :
    (gemmCut1LastCode cfg).all isPureAssignGuardPres = Bool.true := by rfl'

/-- Exact pure-register semantics for Cut 1a (`gemmCut1FirstCode cfg`) and Cut 1b
(`gemmCut1LastCode cfg`): both have empty memory footprint `(∅, ∅)`, preserve `mem`/`pids`/
`undef`/`numPids`, and Cut 1b preserves `GemmProdGuard`. -/
theorem gemmCut1First_foot (cfg : GemmConfig) (b : BlockState) :
    stmtsFoot (gemmCut1FirstCode cfg) b = (∅, ∅) :=
  stmtsFoot_of_pureAssign (gemmCut1FirstCode cfg) (gemmCut1First_allPure cfg) b

theorem gemmCut1First_step_preserves (cfg : GemmConfig) {b b' : BlockState}
    (hstep : stepStmts (gemmCut1FirstCode cfg) b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids :=
  stepStmts_pureAssign_preserves (gemmCut1First_allPure cfg) hstep

theorem gemmCut1Last_foot (cfg : GemmConfig) (b : BlockState) :
    stmtsFoot (gemmCut1LastCode cfg) b = (∅, ∅) :=
  stmtsFoot_of_pureAssign (gemmCut1LastCode cfg) (gemmCut1Last_allPure cfg) b

theorem gemmCut1Last_step_meta (cfg : GemmConfig) {b b' : BlockState}
    (hstep : stepStmts (gemmCut1LastCode cfg) b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids :=
  stepStmts_pureAssign_preserves (gemmCut1Last_allPure cfg) hstep

theorem gemmCut1Last_step_preserves (cfg : GemmConfig) {ch : Nat} {b b' : BlockState}
    (hg : GemmProdGuard ch b) (hstep : stepStmts (gemmCut1LastCode cfg) b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids ∧
    GemmProdGuard ch b' := by
  have hm := stepStmts_pureAssign_preserves (gemmCut1Last_allPure cfg) hstep
  have hp := stepStmts_pureAssignGuardPres (gemmCut1Last_guardPres cfg) hstep
  rcases hg with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
  exact ⟨hm.1, hm.2.1, hm.2.2.1, hm.2.2.2,
    ⟨by rw [hp _ _ _ (.inl rfl)]; exact h1a, fun dt sh hne => by rw [hp _ _ _ (.inl rfl)]; exact h1b dt sh hne⟩,
    ⟨by rw [hp _ _ _ (.inr (.inl rfl))]; exact h2a, fun dt sh hne => by rw [hp _ _ _ (.inr (.inl rfl))]; exact h2b dt sh hne⟩,
    ⟨by rw [hp _ _ _ (.inr (.inr rfl))]; exact h3a, fun dt sh hne => by rw [hp _ _ _ (.inr (.inr rfl))]; exact h3b dt sh hne⟩⟩

/-! #### Pinned Release-Only Variant (`moeGatherArGroupedGemmReleaseOnlyBody`) -/

/-- Concrete D5 binding of the unfixed release-only `gemm_counter` body
(`moe_reduce_ar.py:402`, GPU `release` instead of `acq_rel`). -/
def d5GemmProdRelOnlyBody (cfg : GemmConfig) : Body :=
  moeGatherArGroupedGemmReleaseOnlyBody
    "A_ptr" "B_ptr" "grouped_gemm_out_ptr" "A_scale_ptr"
    "gather_index_ptr" "expert_index_ptr" "M_ptr"
    "gemm_counter" "gemm_done_flag_ptr"
    cfg.P cfg.BK
    (cfg.N : Int) (cfg.K : Int) (cfg.E : Int)
    (cfg.sam : Int) (cfg.sak : Int)
    (cfg.sbe : Int) (cfg.sbk : Int) (cfg.sbn : Int)
    (cfg.N : Int) 1
    cfg.addressOf

/-- Release-only `gemm_counter` site group emitted by `d5GemmProdRelOnlyBody cfg`. -/
def gProdCounterRelOnly (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .atomic (cntCell r.val ch) (.atomic .gpu .release) (.add .nat 1)
    readLane := some { dest := { name := "__triton_dist_site0_result", dtype := .int, shape := [] }
                       lane := 0, last := Bool.true, counting := some .int32 } }

set_option maxRecDepth 20000 in
private theorem gemmRelOnly_cut0_prepare_aux (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b s1 s2 : BlockState)
    (hs1 : stepStmts (gemmTopStmts cfg) b =
      some (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)))
    (hs2 : stepStmts (gemmActiveStmts cfg)
      (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (d5GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmCut0Code cfg ∧
      cut.next = some (gProdCounterRelOnly r ch.val, gemmAfterCounterCursor cfg) := by
  have hnx : ((d5GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs cfg r ch k) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut0Code cfg, some (gProdCounterRelOnly r ch.val, gemmAfterCounterCursor cfg)) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0] at hs2 ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hs1
        conv_lhs => arg 2; step_code hs2
        rfl'
    · rw [h1] at hs2 ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hs1
        conv_lhs => arg 2; step_code hs2
        rfl'
  cases h : (d5GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs cfg r ch k) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-- Cut 0 `Cursor.prepare` theorem directly on the compiled pinned release-only body
`d5GemmProdRelOnlyBody cfg`: executes the exact same `gemmCut0Code cfg` GEMM body and emits
`gProdCounterRelOnly r ch.val` (GPU `release`-only atomic add `+1` on `gemm_counter[ch]`). -/
theorem gemmRelOnly_cut0_prepare (cfg : GemmConfig) (r : Fin 2)
    (ch : Fin (chunkCount cfg.twoChunks)) (k : Fin 2) (b : BlockState)
    (hready : GemmCut0Ready cfg ch k b) :
    ∃ cut,
      (d5GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs cfg r ch k) b = some cut ∧
      cut.evaluated.code = gemmCut0Code cfg ∧
      cut.next = some (gProdCounterRelOnly r ch.val, gemmAfterCounterCursor cfg) := by
  obtain ⟨hpid, hM, ⟨g, hg⟩, ⟨e, he⟩⟩ := hready
  obtain ⟨s1, hs1_step, hs1_mem, _, _, _, hs1_pid, hs1_M, hs1_nbm, hs1_nbn, hs1_cond, _⟩ :=
    gemmTop_run cfg ch k b hpid hM
  have hg1 : i32MemVal s1 "gather_index_ptr" k.val = (g.val : Int) := by
    have : i32MemVal s1 "gather_index_ptr" k.val = i32MemVal b "gather_index_ptr" k.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans hg
  have he1 : i32MemVal s1 "expert_index_ptr" k.val = (e : Int) := by
    have : i32MemVal s1 "expert_index_ptr" k.val = i32MemVal b "expert_index_ptr" k.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans he
  obtain ⟨s2, hs2_step, _, _, _, _, hs2_a0, hs2_a1, _, _, _, _⟩ :=
    gemmActive_run cfg ch k s1 hs1_pid hs1_M hs1_nbm hs1_nbn g hg1 e he1
  have hs1_eq : s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true) = s1 :=
    setReg_idempotent hs1_cond
  have hs2_eq : (s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("gemm_counter" : RegionName), ch.val))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) = s2 := by
    rw [setReg_idempotent hs2_a0, setReg_idempotent hs2_a1]
  rw [← hs1_eq] at hs1_step hs2_step
  rw [← hs2_eq] at hs2_step
  exact gemmRelOnly_cut0_prepare_aux cfg r ch k b s1 s2 hs1_step hs2_step

/-! ### Section 7: Audit Pins -/

#axiomsClean laneGemmSum_eq_exact
#axiomsClean scaledLaneGemmVal_eq_exact
#axiomsClean laneGemmSum_tail_undef_corrupts
#axiomsClean gemmActive_run
#axiomsClean gemmCut0_step_and_foot
#axiomsClean gemmProd_cut0_prepare
#axiomsClean gemmProd_cut1_first_prepare
#axiomsClean gemmProd_cut1_last_prepare
#axiomsClean gemmProd_cut2_reset_prepare
#axiomsClean gemmCut1First_foot
#axiomsClean gemmCut1Last_foot
#axiomsClean gemmRelOnly_cut0_prepare

/-- info: Trust assumptions used by laneGemmSum_eq_exact:
  none -/
#guard_msgs in #print_trust_assumptions laneGemmSum_eq_exact
/-- info: Trust assumptions used by scaledLaneGemmVal_eq_exact:
  none -/
#guard_msgs in #print_trust_assumptions scaledLaneGemmVal_eq_exact
/-- info: Trust assumptions used by laneGemmSum_tail_undef_corrupts:
  none -/
#guard_msgs in #print_trust_assumptions laneGemmSum_tail_undef_corrupts
/-- info: Trust assumptions used by gemmCut0_step_and_foot:
  none -/
#guard_msgs in #print_trust_assumptions gemmCut0_step_and_foot
/-- info: Trust assumptions used by gemmProd_cut0_prepare:
  none -/
#guard_msgs in #print_trust_assumptions gemmProd_cut0_prepare
/-- info: Trust assumptions used by gemmProd_cut1_first_prepare:
  none -/
#guard_msgs in #print_trust_assumptions gemmProd_cut1_first_prepare
/-- info: Trust assumptions used by gemmProd_cut1_last_prepare:
  none -/
#guard_msgs in #print_trust_assumptions gemmProd_cut1_last_prepare
/-- info: Trust assumptions used by gemmProd_cut2_reset_prepare:
  none -/
#guard_msgs in #print_trust_assumptions gemmProd_cut2_reset_prepare

end
end VeriTile.Bench.MoeReduceAR.CompiledGemmProducer
