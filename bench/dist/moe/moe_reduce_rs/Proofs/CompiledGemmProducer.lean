-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:168-327
-- Licence: MIT
-- Changes: transcribed to Lean; compiled FP16 elected-thread specializations of the repaired
-- `moe_gather_rs_grouped_gemm_kernel` (`moe_reduce_rs_fixed.py:197-249`, nonpersistent, `scope="gpu"`)
-- and single-tile `moe_gather_rs_grouped_gemm_persistent_kernel` (`moe_reduce_rs_fixed.py:288-330`,
-- persistent tile body with `other=0.0` on masked loads and `scope="sys"`), plus the pinned
-- release-only counter variant (`moe_reduce_rs.py:243`, `semantic="release"`), compiled under
-- default `tritonDist.inferImplicitRegions = true` with parametric `BLOCK_SIZE_K`, `K`, strides,
-- and `A_scale_ptr` address word, together with symbolic execution, footprint, and cut proofs.
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements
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

/-! # Compiled GEMM Bodies of the D4 Producer Kernels (`moe_reduce_rs`, `#1590` Part 3)

Replaces the model GEMM-store segment (`gemmStore` in `A2AConsumerProducer.lean`) with the
**compiled Triton grouped-GEMM producer bodies** of both D4 producer kernels, compiled under default
`tritonDist.inferImplicitRegions = true` (zero `set_option` overrides, zero frontend changes, zero
`check_implicit_region_exceptions.py` changes):

1. **Nonpersistent producer (`keep = false`, `moe_gather_rs_grouped_gemm_kernel`,
   `moe_reduce_rs_fixed.py:197-249`):**
   - `pid = tl.program_id(axis=0)`, `M = tl.load(M_ptr)`, `num_block_m = tl.cdiv(M, BLOCK_SIZE_M)`,
     `num_block_n = tl.cdiv(N, BLOCK_SIZE_N)`, early return `if pid >= num_block_m * num_block_n: return`;
   - `pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)`
     and `tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)`;
   - `gather_index_ptr` (2-row tile `BLOCK_SIZE_M = 2`) and `expert_index_ptr` routing loads,
     `token_mask = offs_gather_a < M`, 2-D pointer grids `a_ptrs : [2, BK]` and `b_ptrs : [BK, 1]`;
   - dead `int8` dtype guard folded by `with_moe_controls` to the FP16 input / FP32 accumulator path;
   - `for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):` loop with masked FP16 loads omitting `other=0.0`
     (matching `moe_reduce_rs_fixed.py:227-228`), `accumulator += tl.dot(a, b)`, and pointer advances;
   - optional `if A_scale_ptr:` FP32 row scaling controlled by caller's physical pointer word
     `addressOf`, `accumulator = accumulator.to(A_ptr.dtype.element_ty)` FP16 cast, and masked
     `tl.store` into `input`;
   - repaired counter publication (`atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")`),
     conditional `st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")`, and plain
     `tl.store(counter_ptr + group_id, 0)` reset.

2. **Persistent producer tile body (`keep = true`, `moe_gather_rs_grouped_gemm_persistent_kernel`,
   `moe_reduce_rs_fixed.py:288-330`):**
   - Single-tile specialization (`NUM_SMS = total_blocks = 2`, so each CTA `sm_id ∈ {0, 1}` runs
     its single tile `pid = sm_id`);
   - masked `gather_index_ptr` load with `other=0`, per-iteration `offs_k = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)`,
     and masked FP16 `a`/`b` loads plus optional `scale` load all carrying **`other=0.0`**
     (`moe_reduce_rs_fixed.py:292, 309-310, 315`), eliminating K-tail `undef` corruption even when
     `¬ (BLOCK_SIZE_K ∣ K)`;
   - repaired counter publication with `st(barrier_ptr + group_id, 1, semantic="release", scope="sys")`
     (`moe_reduce_rs_fixed.py:327-330`).

3. **Release-only negative-control body (`moeGatherRsGroupedGemmReleaseOnlyBody`):**
   - Identical to the nonpersistent body except `semantic="release"` on `counter_ptr`
     (`moe_reduce_rs.py:243`), used for the load-bearing `SoundLaunch ∧ ¬ DRF` control.

## Documented Boundaries vs Verbatim Python (`moe_reduce_rs_fixed.py`)
- Hand transcription into Lean (`triton { ... }`), **not** AST-checked by `check_sources.py`.
- Fixed tile geometry `TOPK = 2`, `BLOCK_SIZE_M = 2`, `BLOCK_SIZE_N = 1`, `GROUP_SIZE_N = 1`
  matching the compiled A2A consumer's `M = ntokens * TOPK = 4`, `N = 1`, `N_CHUNKS = 1` (2 producer
  CTAs per rank, each computing a 2-row × 1-column FP16 tile); `K`, `BLOCK_SIZE_K`, `E`, matrix
  strides, and `A_scale_ptr` nullability remain parametric.
- Lifted whole-CTA election: the dead `thread_idx = tid(0)` at `:201` and the whole-CTA election
  wrapper `thread_idx = tid(axis=0); __syncthreads(); if thread_idx == 0:` (`:243-245`, `:325-326`)
  are lifted so the elected thread executes the body directly under default
  `tritonDist.inferImplicitRegions = true`.
- Persistent kernel's outer `for pid in range(sm_id, total_blocks, NUM_SMS):` (`:287`) is
  specialized to the single-tile case `NUM_SMS = total_blocks = 2` (`if sm_id >= total_blocks: return; pid = sm_id`),
  and loop-invariant pointer setup (`offs_k`, `a_ptrs`, `b_ptrs`, with `a_ptrs += BLOCK_SIZE_K * stride_ak` /
  `b_ptrs += BLOCK_SIZE_K * stride_bk` and `offs_k < K - k * BLOCK_SIZE_K`) is hoisted outside the
  K-loop while preserving every masked `other=0` / `other=0.0` load (`:292, 309-310, 315`) and
  `st(barrier_ptr + group_id, 1, semantic="release", scope="sys")` (`:329`).
- S3 real carrier: FP16/FP32 loads, `tl.dot`, scaling, and casts use VeriTile's exact real carrier
  with no IEEE FP16 rounding claim (FP16 rounding bounds live separately in `FP16Rounding.lean`).
-/

namespace VeriTile.Bench.MoeReduceRS.CompiledGemmProducer

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.MoeDType
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumer (readyAddr)
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter (counterAddr)
open VeriTile.Bench.MoeReduceRS.A2AConsumerPayload (fp16Val fp16Cell inAddr)
open scoped VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

noncomputable section

/-! ### Section 1: Compiled D4 Producer GEMM Bodies (FP16 Elected-Thread Specializations) -/

/-- Typed call signature for the D4 grouped-GEMM producer kernels
(`A_ptr`/`B_ptr`/`C_ptr` : `fp16`, `A_scale_ptr` : `fp32`, routing/counter/barrier pointers : `i32`,
scalar dimensions and strides : `i32`). -/
def d4ProdGemmProfile : CallSignature where
  pointers := [
    ("A_ptr", .fp16), ("B_ptr", .fp16), ("C_ptr", .fp16),
    ("A_scale_ptr", .fp32), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32), ("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [
    ("N", .i32), ("K", .i32), ("E", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 2
private def BLOCK_SIZE_N : Nat := 1
private def GROUP_SIZE_N : Nat := 1

/-- Compiled FP16 elected-thread body of repaired nonpersistent `moe_gather_rs_grouped_gemm_kernel`
(`moe_reduce_rs_fixed.py:197-249`, omitting dead `tid(0)` at `:201` and lifting whole-CTA election
`tid(axis=0)/__syncthreads()/if thread_idx == 0:` at `:243-245`). Compiles under default
`tritonDist.inferImplicitRegions = true` with parametric `BLOCK_SIZE_K`, dimensions, strides, and
caller physical address map `addressOf`. -/
def moeGatherRsGroupedGemmElectedBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_K : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call d4ProdGemmProfile call_args [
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
        st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")
        tl.store(counter_ptr + group_id, 0)
}

/-- Compiled FP16 elected-thread tile body of repaired persistent
`moe_gather_rs_grouped_gemm_persistent_kernel` (`moe_reduce_rs_fixed.py:281-330`, specialized to
the single-tile `NUM_SMS = total_blocks = 2` case with `other=0.0` on masked loads and
`st(barrier_ptr + group_id, 1, semantic="release", scope="sys")`). Compiles under default
`tritonDist.inferImplicitRegions = true`. -/
def moeGatherRsGroupedGemmPersistentElectedBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_K : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call d4ProdGemmProfile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    sm_id = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_blocks = num_block_m * num_block_n
    if sm_id >= total_blocks:
        return

    pid = sm_id
    pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
    tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_gather_a = tl.load(gather_index_ptr + offs_m, mask=offs_m < M, other=0)
    token_mask = offs_gather_a < M

    offs_be = tl.load(expert_index_ptr + pid_m)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K), other=0.0)

        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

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
        st(barrier_ptr + group_id, 1, semantic="release", scope="sys")
        tl.store(counter_ptr + group_id, 0)
}

/-- Unrepaired (pinned release-only counter, `moe_reduce_rs.py:243`) variant of the compiled D4
nonpersistent producer GEMM body, used for the load-bearing `SoundLaunch ∧ ¬ DRF` control. -/
def moeGatherRsGroupedGemmReleaseOnlyBody
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (BLOCK_SIZE_K : Nat)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64) : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call d4ProdGemmProfile call_args [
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
        st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")
        tl.store(counter_ptr + group_id, 0)
}

/-! ### Section 2: Launch Configuration, Actors, Addresses, and Exact AST Cuts -/

/-- Parameter bundle for the compiled D4 GEMM producer kernels (`N = 1`, `M = 4`, `BLOCK_SIZE_M = 2`,
`BLOCK_SIZE_N = 1`, `GROUP_SIZE_N = 1`), matching the compiled A2A consumer's `ntokens = 2, TOPK = 2,
N = 1, N_CHUNKS = 1` geometry while keeping `K`, `BLOCK_SIZE_K`, `E`, matrix strides, and
`A_scale_ptr` nullability parametric. -/
structure D4GemmConfig where
  /-- Contraction dimension `K`. -/
  K : Nat
  /-- K-tile size `BLOCK_SIZE_K > 0`. -/
  BK : Nat
  hBK : 0 < BK
  /-- Signed 32-bit bound for `K + BK` (excludes i32 wrap in `tl.cdiv(K, BK)` and `k * BK`). -/
  hK32 : K + BK ≤ 2147483648
  /-- Number of experts `E` (passed to kernel; unused inside the body). -/
  E : Nat
  /-- Row stride `stride_am` of `A_ptr`. -/
  sam : Nat
  /-- Contraction stride `stride_ak` of `A_ptr`. -/
  sak : Nat
  /-- Expert stride `stride_be` of `B_ptr`. -/
  sbe : Nat
  /-- Contraction stride `stride_bk` of `B_ptr`. -/
  sbk : Nat
  /-- Column stride `stride_bn` of `B_ptr`. -/
  sbn : Nat
  /-- Caller physical address map (`addressOf "A_scale_ptr" ≠ 0` enables `if A_scale_ptr:`). -/
  addressOf : RegionName → UInt64

/-- Whether the caller passed a non-null `A_scale_ptr`. -/
def D4GemmConfig.hasScale (cfg : D4GemmConfig) : Bool :=
  cfg.addressOf "A_scale_ptr" != 0

/-- Compiled GEMM producer elected-thread agent for rank `r`, M-block `j ∈ {0, 1}`:
uses 1-D grid coordinate `pid = [j]` (`tl.program_id(axis=0) = j`) and group `1`, disjoint from
both consumer CTA `ctaAgent r = .cta ⟨r, [0]⟩` and consumer K11 lanes
`laneAgent r t = .thread ⟨r, [0]⟩ 0 t` (group `0`). -/
def gemmProd (r j : Fin 2) : Agent :=
  .thread ⟨r.val, [j.val]⟩ 1 0

theorem gemmProd_inj {r₁ j₁ r₂ j₂ : Fin 2} (h : gemmProd r₁ j₁ = gemmProd r₂ j₂) :
    r₁ = r₂ ∧ j₁ = j₂ := by
  unfold gemmProd at h
  injection h with hc
  have hr : r₁.val = r₂.val := congrArg Cta.rank hc
  have hj : j₁.val = j₂.val := (List.cons.inj (congrArg Cta.pid hc)).1
  exact ⟨Fin.ext hr, Fin.ext hj⟩

/-- Address of `M_ptr[0]` on rank `r`. -/
def mCell (r : Nat) : Addr := ⟨.global r, "M_ptr", 0⟩

/-- Address of `gather_index_ptr[off]` on rank `r`. -/
def gatherCell (r off : Nat) : Addr := ⟨.global r, "gather_index_ptr", off⟩

/-- Address of `expert_index_ptr[off]` on rank `r`. -/
def expertCell (r off : Nat) : Addr := ⟨.global r, "expert_index_ptr", off⟩

/-- Read-only input region names read by the compiled D4 GEMM producer. -/
def IsGemmInputRegion (reg : RegionName) : Prop :=
  reg = "M_ptr" ∨ reg = "gather_index_ptr" ∨ reg = "expert_index_ptr" ∨
  reg = "A_ptr" ∨ reg = "B_ptr" ∨ reg = "A_scale_ptr"

/-- Read-only GEMM input global addresses. -/
def IsGemmInputAddr (q : Addr) : Prop :=
  IsGemmInputRegion q.region

/-- Concrete D4 binding of the repaired compiled producer body (`keep = false`: nonpersistent
`moe_gather_rs_grouped_gemm_kernel`; `keep = true`: persistent single-tile
`moe_gather_rs_grouped_gemm_persistent_kernel`), storing into `"input"` (`N = 1`, unit strides)
and signaling `"counter"` / `"ready"`. -/
def d4GemmProdBody (keep : Bool) (cfg : D4GemmConfig) : Body :=
  (if keep then moeGatherRsGroupedGemmPersistentElectedBody else moeGatherRsGroupedGemmElectedBody)
    "A_ptr" "B_ptr" "input" "A_scale_ptr"
    "gather_index_ptr" "expert_index_ptr" "M_ptr"
    "counter" "ready"
    cfg.BK
    1 (cfg.K : Int) (cfg.E : Int)
    (cfg.sam : Int) (cfg.sak : Int)
    (cfg.sbe : Int) (cfg.sbk : Int) (cfg.sbn : Int)
    1 1
    cfg.addressOf

/-- Concrete D4 binding of the unrepaired release-only `counter` body (`moe_reduce_rs.py:243`). -/
def d4GemmProdRelOnlyBody (cfg : D4GemmConfig) : Body :=
  moeGatherRsGroupedGemmReleaseOnlyBody
    "A_ptr" "B_ptr" "input" "A_scale_ptr"
    "gather_index_ptr" "expert_index_ptr" "M_ptr"
    "counter" "ready"
    cfg.BK
    1 (cfg.K : Int) (cfg.E : Int)
    (cfg.sam : Int) (cfg.sak : Int)
    (cfg.sbe : Int) (cfg.sbk : Int) (cfg.sbn : Int)
    1 1
    cfg.addressOf

/-- `LaunchArgs` for compiled GEMM producer `gemmProd r j`. -/
def gemmProdArgs (r j : Fin 2) : LaunchArgs where
  agent := gemmProd r j
  numRanks := 2
  symmetric := fun _ => Bool.false
  signalRegion := fun p => if p.region = "counter" ∨ p.region = "ready" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Repaired GPU `acq_rel` counter RMW site group emitted at Cut 0. -/
def gProdCounter (r : Fin 2) : SiteGroup :=
  { head := .atomic (counterAddr r.val) (.atomic .gpu .acqRel) (.add .nat 1)
    readLane := some { dest := { name := "__triton_dist_site0_result", dtype := .int, shape := [] }
                       lane := 0, last := Bool.true, counting := some .int32 } }

/-- Unrepaired GPU `release`-only counter RMW site group emitted by `d4GemmProdRelOnlyBody`. -/
def gProdCounterRelOnly (r : Fin 2) : SiteGroup :=
  { head := .atomic (counterAddr r.val) (.atomic .gpu .release) (.add .nat 1)
    readLane := some { dest := { name := "__triton_dist_site0_result", dtype := .int, shape := [] }
                       lane := 0, last := Bool.true, counting := some .int32 } }

/-- Ready-flag store site group emitted at Cut 1b by the last arriver (`gpu` for `keep = false`,
`sys` for `keep = true`). -/
def gProdReady (keep : Bool) (r : Fin 2) : SiteGroup :=
  { head := .mk (.access .store (readyAddr r.val) (.atomic (if keep then .sys else .gpu) .release))
                (some (.of .nat 1)) }

/-- Program counter for each compiled GEMM producer across its 4 compiled cuts. -/
inductive GemmProdPC where
  | counter
  | afterFirst
  | afterLast
  | reset
  deriving DecidableEq

/-! #### Exact AST sub-lists of `d4GemmProdBody keep cfg` -/

private def gemmBranchNodes (keep : Bool) (cfg : D4GemmConfig) : List Node :=
  match ((d4GemmProdBody keep cfg).nodes[1]? : Option Node) with
  | some (.branch _ yes []) => yes
  | _ => []

private def gemmInnerBranchNodes (keep : Bool) (cfg : D4GemmConfig) : List Node :=
  match ((gemmBranchNodes keep cfg)[3]? : Option Node) with
  | some (.branch _ yes []) => yes
  | _ => []

/-- Top-level statements before the early-return guard. -/
def gemmTopStmts (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  match ((d4GemmProdBody keep cfg).nodes[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Main GEMM + tile-store + `site0` operand statements inside the active-PID branch. -/
def gemmActiveStmts (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  match ((gemmBranchNodes keep cfg)[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Statements between `site0` (counter RMW) and the `count == num_block_m * tiles_n_this_group - 1` branch. -/
def gemmAfterCounterStmts (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  match ((gemmBranchNodes keep cfg)[2]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Operand preparation statements before `site1` (ready store) inside the last-arriver branch. -/
def gemmBeforeReadyStmts (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  match ((gemmInnerBranchNodes keep cfg)[0]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Plain `tl.store(counter + group_id, 0)` reset statement after `site1`. -/
def gemmResetStmts (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  match ((gemmInnerBranchNodes keep cfg)[2]? : Option Node) with
  | some (.code s) => s
  | _ => []

/-- Complete Cut 0 statement list executed by an active producer (`pid < 2`). -/
def gemmCut0Code (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  gemmTopStmts keep cfg ++ gemmActiveStmts keep cfg

/-- Cut 1a statement list (non-last arriver, `old = 0`). -/
def gemmCut1FirstCode (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  gemmAfterCounterStmts keep cfg

/-- Cut 1b statement list (last arriver, `old = 1`). -/
def gemmCut1LastCode (keep : Bool) (cfg : D4GemmConfig) : List Stmt :=
  gemmAfterCounterStmts keep cfg ++ gemmBeforeReadyStmts keep cfg

/-- Continuation cursor immediately after `site0` (the GPU `acq_rel` counter RMW). -/
def gemmAfterCounterCursor (keep : Bool) (cfg : D4GemmConfig) : Cursor :=
  { work := [.code ((gemmBranchNodes keep cfg).drop 2), .code []] }

/-- Continuation cursor when the producer is NOT the last arriver (`old = 0`). -/
def gemmAfterFirstCursor (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) : Cursor :=
  (gemmAfterCounterCursor keep cfg).resume (gProdCounter r) [some (.of .nat 0)]

/-- Continuation cursor when the producer IS the last arriver (`old = 1`). -/
def gemmAfterLastCursor (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) : Cursor :=
  (gemmAfterCounterCursor keep cfg).resume (gProdCounter r) [some (.of .nat 1)]

/-- Continuation cursor immediately after `site1` (the `release` ready store). -/
def gemmAfterReadyCursor (keep : Bool) (cfg : D4GemmConfig) : Cursor :=
  { work := [.code ((gemmInnerBranchNodes keep cfg).drop 2), .code [], .code []] }

/-- Continuation cursor for the post-ready plain `counter[0] := 0` reset. -/
def gemmResetCursor (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) : Cursor :=
  (gemmAfterReadyCursor keep cfg).resume (gProdReady keep r) [none]

/-- Compiled `d4GemmProdBody keep cfg` cursor corresponding to each `GemmProdPC`. -/
def gemmCursorOf (keep : Bool) (cfg : D4GemmConfig) (r : Fin 2) : GemmProdPC → Cursor
  | .counter => (d4GemmProdBody keep cfg).start
  | .afterFirst => gemmAfterFirstCursor keep cfg r
  | .afterLast => gemmAfterLastCursor keep cfg r
  | .reset => gemmResetCursor keep cfg r

/-! ### Section 3: Mathematical Grouped-GEMM Specification & K-Tail Theorems -/

/-- Read an FP16 memory cell as a real number (matching `Op.load .fp16`). -/
def fp16MemVal (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  FloatDType.fp16.storeValue (s.readMemValue .fp16 reg off)

/-- Read an FP32 memory cell as a real number (matching `Op.load .real`). -/
def fp32MemVal (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  FloatDType.real.storeValue (s.readMemValue .real reg off)

/-- Read an i32 memory cell as an `Int` (matching `Op.load .int`). -/
def i32MemVal (s : BlockState) (reg : RegionName) (off : Nat) : Int :=
  s.readMemValue .int reg off

theorem readMemValue_fp16 (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .fp16 reg off = FloatDType.fp16.ofReal (fp16MemVal s reg off) := by
  unfold fp16MemVal BlockState.readMemValue BlockState.readMemAs
  dsimp only [FloatDType.toTileDType]
  cases h : (s.mem reg off).readAs .fp16 <;> rfl

theorem readMemValue_real (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .real reg off = some (fp32MemVal s reg off) := by
  unfold fp32MemVal
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

theorem fp16MemVal_congr {s t : BlockState} (h : s.mem = t.mem) :
    fp16MemVal s = fp16MemVal t := by
  funext reg off; simp [fp16MemVal, BlockState.readMemValue, BlockState.readMemAs, h]

theorem fp32MemVal_congr {s t : BlockState} (h : s.mem = t.mem) :
    fp32MemVal s = fp32MemVal t := by
  funext reg off; simp [fp32MemVal, BlockState.readMemValue, BlockState.readMemAs, h]

theorem fp16MemVal_eq_fp16Val (s : BlockState) (reg : RegionName) (off : Nat) :
    fp16MemVal s reg off = fp16Val (s.mem reg off) := by
  unfold fp16MemVal fp16Val BlockState.readMemValue BlockState.readMemAs
  dsimp only [FloatDType.toTileDType]
  cases (s.mem reg off).readAs .fp16 <;> rfl

/-- Per-lane `A` value loaded at `(row, t)` for `keep = false` (no `other=0.0`, masked-off lanes
read `s.undef`) vs `keep = true` (`other=0.0`, masked-off lanes read `0`). -/
def laneA (keep : Bool) (s : BlockState) (cfg : D4GemmConfig) (row t : Nat) : ℝ :=
  if t < cfg.K then fp16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak)
  else if keep then 0 else s.undef "A_ptr" (row * cfg.sam + t * cfg.sak)

/-- Per-lane `B` value loaded at `(e, t, col=0)` for `keep = false` (no `other=0.0`) vs
`keep = true` (`other=0.0`). -/
def laneB (keep : Bool) (s : BlockState) (cfg : D4GemmConfig) (e t : Nat) : ℝ :=
  if t < cfg.K then fp16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk)
  else if keep then 0 else s.undef "B_ptr" (e * cfg.sbe + t * cfg.sbk)

/-- Ceiling division `tl.cdiv(K, BK)`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Actual lane-by-lane K-loop dot product computed by the compiled producer body (`keep = false`
nonpersistent vs `keep = true` persistent). -/
def laneGemmSum (keep : Bool) (s : BlockState) (cfg : D4GemmConfig) (row e : Nat) : ℝ :=
  ∑ t ∈ Finset.range (cdiv cfg.K cfg.BK * cfg.BK),
    laneA keep s cfg row t * laneB keep s cfg e t

/-- Exact mathematical K-contraction `∑_{t < K} A[row, t] * B[e, t, 0]`. -/
def exactGemmSum (s : BlockState) (cfg : D4GemmConfig) (row e : Nat) : ℝ :=
  ∑ t ∈ Finset.range cfg.K,
    fp16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak) *
    fp16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk)

/-- Optionally scaled lane-by-lane GEMM output value. -/
def scaledLaneGemmVal (keep : Bool) (s : BlockState) (cfg : D4GemmConfig) (row e : Nat) : ℝ :=
  if cfg.hasScale then laneGemmSum keep s cfg row e * fp32MemVal s "A_scale_ptr" row
  else laneGemmSum keep s cfg row e

/-- Optionally scaled exact mathematical GEMM output value. -/
def scaledExactGemmVal (s : BlockState) (cfg : D4GemmConfig) (row e : Nat) : ℝ :=
  if cfg.hasScale then exactGemmSum s cfg row e * fp32MemVal s "A_scale_ptr" row
  else exactGemmSum s cfg row e

theorem cdiv_mul_ge {K BK : Nat} (hBK : 0 < BK) : K ≤ cdiv K BK * BK := by
  unfold cdiv
  have h1 := Nat.div_add_mod (K + BK - 1) BK
  have h2 := Nat.mod_lt (K + BK - 1) hBK
  rw [Nat.mul_comm] at h1
  omega

theorem cdiv_mul_of_dvd {K BK : Nat} (hBK : 0 < BK) (hdvd : BK ∣ K) :
    cdiv K BK * BK = K := by
  obtain ⟨q, rfl⟩ := hdvd
  cases q with
  | zero => simp [cdiv, Nat.div_eq_of_lt (by omega : BK - 1 < BK)]
  | succ q =>
    have h1 : BK * (q + 1) + BK - 1 = (BK - 1) + BK * (q + 1) := by omega
    unfold cdiv
    rw [h1, Nat.add_mul_div_left _ _ hBK, Nat.div_eq_of_lt (by omega : BK - 1 < BK), Nat.zero_add,
        Nat.mul_comm]

theorem lt_cdiv_mul_of_not_dvd {K BK : Nat} (hBK : 0 < BK) (hndvd : ¬ BK ∣ K) :
    K < cdiv K BK * BK := by
  have hle := cdiv_mul_ge (K := K) hBK
  rcases Nat.eq_or_lt_of_le hle with heq | hlt
  · exact (hndvd ⟨cdiv K BK, by rw [Nat.mul_comm]; exact heq⟩).elim
  · exact hlt

/-- **Nonpersistent exactness under `BK ∣ K`**: when `cfg.BK ∣ cfg.K`, every K-loop lane is in
bounds, so `laneGemmSum false = exactGemmSum`. -/
theorem laneGemmSum_nonpersist_eq_exact (s : BlockState) (cfg : D4GemmConfig)
    (hdvd : cfg.BK ∣ cfg.K) (row e : Nat) :
    laneGemmSum Bool.false s cfg row e = exactGemmSum s cfg row e := by
  unfold laneGemmSum exactGemmSum
  rw [cdiv_mul_of_dvd cfg.hBK hdvd]
  refine Finset.sum_congr rfl fun t ht => ?_
  have hlt : t < cfg.K := Finset.mem_range.mp ht
  simp [laneA, laneB, hlt]

/-- **Persistent unconditional exactness (`other=0.0`)**: even when `¬ (cfg.BK ∣ cfg.K)`, the
persistent tile body's `other=0.0` fills every masked-off K-tail lane with `0`, so
`laneGemmSum true = exactGemmSum` with NO divisibility hypothesis! -/
theorem laneGemmSum_persist_eq_exact (s : BlockState) (cfg : D4GemmConfig) (row e : Nat) :
    laneGemmSum Bool.true s cfg row e = exactGemmSum s cfg row e := by
  unfold laneGemmSum exactGemmSum
  have hle : cfg.K ≤ cdiv cfg.K cfg.BK * cfg.BK := cdiv_mul_ge cfg.hBK
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hle
  rw [hd, Finset.sum_range_add]
  have hhead : ∑ t ∈ Finset.range cfg.K, laneA Bool.true s cfg row t * laneB Bool.true s cfg e t =
      ∑ t ∈ Finset.range cfg.K,
        fp16MemVal s "A_ptr" (row * cfg.sam + t * cfg.sak) *
        fp16MemVal s "B_ptr" (e * cfg.sbe + t * cfg.sbk) := by
    refine Finset.sum_congr rfl fun t ht => ?_
    have hlt : t < cfg.K := Finset.mem_range.mp ht
    simp [laneA, laneB, hlt]
  have htail : ∑ x ∈ Finset.range d,
      laneA Bool.true s cfg row (cfg.K + x) * laneB Bool.true s cfg e (cfg.K + x) = 0 := by
    refine Finset.sum_eq_zero fun x _ => ?_
    have hge : ¬ cfg.K + x < cfg.K := by omega
    simp [laneA, laneB, hge]
  rw [hhead, htail, add_zero]

/-- Unified exactness theorem: `scaledLaneGemmVal keep = scaledExactGemmVal` whenever either
`keep = true` (persistent `other=0.0`) or `cfg.BK ∣ cfg.K` (nonpersistent). -/
theorem scaledLaneGemmVal_eq_exact (keep : Bool) (s : BlockState) (cfg : D4GemmConfig)
    (hok : keep = Bool.true ∨ cfg.BK ∣ cfg.K) (row e : Nat) :
    scaledLaneGemmVal keep s cfg row e = scaledExactGemmVal s cfg row e := by
  unfold scaledLaneGemmVal scaledExactGemmVal
  rcases hok with rfl | hdvd
  · rw [laneGemmSum_persist_eq_exact]
  · cases keep
    · rw [laneGemmSum_nonpersist_eq_exact s cfg hdvd]
    · rw [laneGemmSum_persist_eq_exact]

/-- **Domain negative theorem (nonpersistent K-tail corruption):** when `¬ (cfg.BK ∣ cfg.K)`, the
nonpersistent kernel's masked loads without `other=0.0` (`moe_reduce_rs_fixed.py:227-228`) read
`s.undef` on every masked-off K-tail lane `K ≤ t < cdiv K BK * BK`, adding
`(cdiv K BK * BK - K) > 0` when `s.undef = 1`. -/
theorem laneGemmSum_tail_undef_corrupts (s : BlockState) (cfg : D4GemmConfig)
    (hndvd : ¬ cfg.BK ∣ cfg.K) (row e : Nat)
    (hundef : ∀ reg off, s.undef reg off = 1) :
    laneGemmSum Bool.false s cfg row e =
      exactGemmSum s cfg row e + ((cdiv cfg.K cfg.BK * cfg.BK - cfg.K : Nat) : ℝ) ∧
    exactGemmSum s cfg row e < laneGemmSum Bool.false s cfg row e := by
  have hlt := lt_cdiv_mul_of_not_dvd cfg.hBK hndvd
  obtain ⟨d, hd⟩ : ∃ d, cdiv cfg.K cfg.BK * cfg.BK = cfg.K + (d + 1) :=
    ⟨cdiv cfg.K cfg.BK * cfg.BK - cfg.K - 1, by omega⟩
  have hdiff : cdiv cfg.K cfg.BK * cfg.BK - cfg.K = d + 1 := by omega
  have hsum : laneGemmSum Bool.false s cfg row e = exactGemmSum s cfg row e + ((d + 1 : Nat) : ℝ) := by
    unfold laneGemmSum exactGemmSum
    rw [hd, Finset.sum_range_add]
    congr 1
    · refine Finset.sum_congr rfl fun t ht => ?_
      have htK : t < cfg.K := Finset.mem_range.mp ht
      simp [laneA, laneB, htK]
    · have h1 : ∀ x ∈ Finset.range (d + 1),
          laneA Bool.false s cfg row (cfg.K + x) * laneB Bool.false s cfg e (cfg.K + x) = (1 : ℝ) := by
        intro x _
        have hge : ¬ cfg.K + x < cfg.K := by omega
        simp [laneA, laneB, hge, hundef]
      rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
  refine ⟨by rw [hdiff]; exact hsum, ?_⟩
  have hpos : (0 : ℝ) < ((d + 1 : Nat) : ℝ) := Nat.cast_pos.mpr (by omega)
  linarith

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

private theorem ev_constFloat (h : FloatDType) (c : ℝ) (s : BlockState) :
    evalOp (.constFloat h c) s = some (Tile.scalar (h.ofReal c)) := by
  rw [evalOp]

private theorem ev_programId (ax : Nat) (s : BlockState) :
    evalOp (.programId ax) s = some (Tile.scalar (s.pids ax)) := by
  rw [evalOp]

private theorem ev_full {d : TileDType} (sh : TileShape) (x : Op d []) (s : BlockState) :
    evalOp (.full sh x) s = (evalOp x s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp] <;> rfl

private theorem ev_broadcast {d : TileDType} (sh : TileShape) (x : Op d []) (s : BlockState) :
    evalOp (.broadcast x sh) s = (evalOp x s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp] <;> rfl

private theorem ev_broadcast_fp16 (sh : TileShape) (x : Op FloatDType.fp16.toTileDType []) (s : BlockState) :
    @evalOp .fp16 sh (Op.broadcast x sh) s = (evalOp x s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ :=
  ev_broadcast sh x s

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
        some (Tile.bop Int.tdiv bc vx vy) :=
  eval_truncDiv bc x y s

private theorem ev_tritonMod_int {a b sh : TileShape} (bc : Broadcast a b sh)
    (x : Op .int a) (y : Op .int b) (s : BlockState) :
    evalOp (.tritonMod .int bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
        some (Tile.bop Int.tmod bc vx vy) :=
  eval_truncMod bc x y s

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

private theorem ev_castFloat_fp16_ty {sh : TileShape} (x : Op .real sh) (s : BlockState) :
    @evalOp FloatDType.fp16.toTileDType sh (Op.castFloat .real .fp16 x) s =
      (evalOp x s).bind fun v => some ⟨fun i => FloatDType.cast .real .fp16 (v.data i)⟩ :=
  evalOp_castFloat .real .fp16 x s

private theorem ev_castFloat_fp16 {sh : TileShape} (x : Op .real sh) (s : BlockState) :
    @evalOp .fp16 sh (Op.castFloat .real .fp16 x) s =
      (evalOp x s).bind fun v => some ⟨fun i => FloatDType.cast .real .fp16 (v.data i)⟩ :=
  evalOp_castFloat .real .fp16 x s

private theorem ev_dot_fp16 {M K N : Nat} (a : Op .fp16 [M, K]) (b : Op .fp16 [K, N]) (o : DotOptions)
    (s : BlockState) :
    @evalOp FloatDType.fp32.toTileDType [M, N] (.dotTyped .fp16 .fp16 .fp32 (batch := []) a b o) s =
      (evalOp a s).bind fun va => (evalOp b s).bind fun vb => some ⟨fun i =>
        FloatDType.cast .real .fp32 ((Tile.dot [] (M := M) (K := K) (N := N)
          ⟨fun j => FloatDType.cast .fp16 .real (va.data j)⟩
          ⟨fun j => FloatDType.cast .fp16 .real (vb.data j)⟩).data i)⟩ :=
  evalOp_dotTyped .fp16 .fp16 .fp32 [] a b s o

private theorem ev_load_int_region {sh : TileShape} (reg : Region .int) (off : Op .nat sh) (s : BlockState) :
    evalOp (.load .int (.region reg off) .none) s =
      (evalOp off s).bind fun vo => some ⟨fun i => s.readMemValue .int reg (vo.data i)⟩ := by
  rw [evalOp]; cases ho : evalOp off s <;> simp [ho]

private theorem ev_load_int_region_maskOther {sh : TileShape} (reg : Region .int) (off : Op .nat sh)
    (msk : Op .bool sh) (oth : Op .int sh) (s : BlockState) :
    evalOp (.load .int (.region reg off) (.maskOther msk oth)) s =
      (evalOp off s).bind fun vo => (evalOp msk s).bind fun vm => (evalOp oth s).bind fun voth =>
        some ⟨fun i => if vm.data i then s.readMemValue .int reg (vo.data i) else voth.data i⟩ := by
  rw [evalOp]; cases ho : evalOp off s <;> cases hm : evalOp msk s <;> cases hoth : evalOp oth s <;> simp [ho, hm, hoth]

private theorem ev_load_fp16_ptr {sh : TileShape} (p : Op .ptr sh) (msk : Op .bool sh) (s : BlockState) :
    evalOp (.load .fp16 (.ptr p) (.mask msk)) s =
      (evalOp p s).bind fun vp => (evalOp msk s).bind fun vm =>
        some ⟨fun i =>
          if vm.data i then s.readMemValue .fp16 (vp.data i).1 (vp.data i).2
          else FloatDType.fp16.ofReal (s.undef (vp.data i).1 (vp.data i).2)⟩ := by
  rw [evalOp]; cases hp : evalOp p s <;> cases hm : evalOp msk s <;> simp [hm]

private theorem ev_load_fp16_ptr_maskOther {sh : TileShape} (p : Op .ptr sh) (msk : Op .bool sh)
    (oth : Op .fp16 sh) (s : BlockState) :
    evalOp (.load .fp16 (.ptr p) (.maskOther msk oth)) s =
      (evalOp p s).bind fun vp => (evalOp msk s).bind fun vm => (evalOp oth s).bind fun voth =>
        some ⟨fun i =>
          if vm.data i then s.readMemValue .fp16 (vp.data i).1 (vp.data i).2
          else voth.data i⟩ := by
  rw [evalOp]; cases hp : evalOp p s <;> cases hm : evalOp msk s <;> cases hoth : evalOp oth s <;> simp [hm, hoth]

private theorem ev_load_real_region_mask {sh : TileShape} (reg : Region .real) (off : Op .nat sh)
    (msk : Op .bool sh) (s : BlockState) :
    evalOp (.load .real (.region reg off) (.mask msk)) s =
      (evalOp off s).bind fun vo => (evalOp msk s).bind fun vm =>
        some ⟨fun i =>
          if vm.data i then s.readMemValue .real reg (vo.data i)
          else FloatDType.real.ofReal (s.undef reg (vo.data i))⟩ := by
  rw [evalOp]; cases ho : evalOp off s <;> cases hm : evalOp msk s <;> simp [hm]

private theorem ev_load_real_region_maskOther {sh : TileShape} (reg : Region .real) (off : Op .nat sh)
    (msk : Op .bool sh) (oth : Op .real sh) (s : BlockState) :
    evalOp (.load .real (.region reg off) (.maskOther msk oth)) s =
      (evalOp off s).bind fun vo => (evalOp msk s).bind fun vm => (evalOp oth s).bind fun voth =>
        some ⟨fun i =>
          if vm.data i then s.readMemValue .real reg (vo.data i)
          else voth.data i⟩ := by
  rw [evalOp]; cases ho : evalOp off s <;> cases hm : evalOp msk s <;> cases hoth : evalOp oth s <;> simp [hm, hoth]

private theorem ev_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨0, by simp⟩ v) :=
  evalOp_expandDim _ _ _

private theorem ev_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨1, by simp⟩ v) :=
  evalOp_expandDim _ _ _

private theorem ev_cni_row {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @evalOp .int [1, n] (@Op.castNatToInt (TileShape.insertAxis [n] ⟨0, by simp⟩ 1)
      (Op.expandDim ⟨0, by simp⟩ x)) s =
      (evalOp x s).bind fun v => some ⟨fun i => Int.ofNat ((Tile.expandDim ⟨0, by simp⟩ v).data i)⟩ := by
  have h1 := ev_castNatToInt (Op.expandDim ⟨0, by simp⟩ x) s
  rw [evalOp_expandDim] at h1
  change @evalOp .int (TileShape.insertAxis [n] ⟨0, by simp⟩ 1) _ s = _
  rw [h1]; cases evalOp x s <;> rfl

private theorem ev_cni_col {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @evalOp .int [n, 1] (@Op.castNatToInt (TileShape.insertAxis [n] ⟨1, by simp⟩ 1)
      (Op.expandDim ⟨1, by simp⟩ x)) s =
      (evalOp x s).bind fun v => some ⟨fun i => Int.ofNat ((Tile.expandDim ⟨1, by simp⟩ v).data i)⟩ := by
  have h1 := ev_castNatToInt (Op.expandDim ⟨1, by simp⟩ x) s
  rw [evalOp_expandDim] at h1
  change @evalOp .int (TileShape.insertAxis [n] ⟨1, by simp⟩ 1) _ s = _
  rw [h1]; cases evalOp x s <;> rfl

private theorem stepStmt_assign_eq_some {d : TileDType} {sh : TileShape} {nm : RegName}
    {e : Op d sh} {s : BlockState} {v : Tile d sh} (h : evalOp e s = some v) :
    stepStmt (.assign d sh nm e) s = some (s.setReg nm d sh v) := by
  simp [stepStmt, h]

private theorem step_assign_inv {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh}
    {s s' : BlockState} (h : stepStmt (.assign d sh nm e) s = some s') :
    ∃ v, evalOp e s = some v ∧ s' = s.setReg nm d sh v := by
  cases hv : evalOp e s with
  | none => simp [stepStmt, hv] at h
  | some v => rw [stepStmt_assign_eq_some hv] at h; exact ⟨v, rfl, (Option.some.inj h).symm⟩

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
      · intro s' h'; rw [stepStmts_cons_some hst] at h'; exact hI' s' h'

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

private theorem opReads_castIntToNat_eq {sh : TileShape} (x : Op .int sh) (s : BlockState) :
    opReads x.castIntToNat s = opReads x s := by
  conv_lhs => unfold opReads

private theorem opReads_castNatToInt_eq {sh : TileShape} (x : Op .nat sh) (s : BlockState) :
    opReads x.castNatToInt s = opReads x s := by
  conv_lhs => unfold opReads

private theorem opReads_expandDim_eq {d : TileDType} {sh : TileShape}
    (ax : Fin (sh.length + 1)) (x : Op d sh) (s : BlockState) :
    opReads (Op.expandDim ax x) s = opReads x s := by
  conv_lhs => unfold opReads

private theorem opReads_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s = opReads x s :=
  opReads_expandDim_eq ⟨0, by simp⟩ x s

private theorem opReads_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s = opReads x s :=
  opReads_expandDim_eq ⟨1, by simp⟩ x s

private theorem opReads_cni_row {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @opReads .int [1, n] (Op.expandDim ⟨0, by simp⟩ x).castNatToInt s = opReads x s :=
  (opReads_castNatToInt_eq _ s).trans (opReads_expandDim_eq ⟨0, by simp⟩ x s)

private theorem opReads_cni_col {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @opReads .int [n, 1] (Op.expandDim ⟨1, by simp⟩ x).castNatToInt s = opReads x s :=
  (opReads_castNatToInt_eq _ s).trans (opReads_expandDim_eq ⟨1, by simp⟩ x s)

private theorem opReads_cin_col {n : Nat} (x : Op .int [n]) (s : BlockState) :
    @opReads .nat [n, 1] (Op.expandDim ⟨1, by simp⟩ x).castIntToNat s = opReads x s :=
  (opReads_castIntToNat_eq _ s).trans (opReads_expandDim_eq ⟨1, by simp⟩ x s)

private theorem opReads_expand_row_ofNat {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [1, n] (Op.expandDim (0 : Fin ([n].length + 1)) x) s = opReads x s :=
  opReads_expandDim_eq _ x s

private theorem opReads_expand_col_ofNat {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @opReads d [n, 1] (Op.expandDim (1 : Fin ([n].length + 1)) x) s = opReads x s :=
  opReads_expandDim_eq _ x s

private theorem opReads_cni_row_ofNat {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @opReads .int [1, n] (Op.expandDim (0 : Fin ([n].length + 1)) x).castNatToInt s = opReads x s :=
  (opReads_castNatToInt_eq _ s).trans (opReads_expandDim_eq _ x s)

private theorem opReads_cni_col_ofNat {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @opReads .int [n, 1] (Op.expandDim (1 : Fin ([n].length + 1)) x).castNatToInt s = opReads x s :=
  (opReads_castNatToInt_eq _ s).trans (opReads_expandDim_eq _ x s)

private theorem opReads_broadcast_zero_fp16 (sh : TileShape) (s : BlockState) :
    @opReads .fp16 sh ((Op.castFloat .real .fp16 (.const (0.0 : ℝ))).broadcast sh) s = ∅ := by
  rw [opReads.eq_def]; dsimp only; rw [opReads.eq_def]; dsimp only; rw [opReads.eq_def]

private theorem opReads_castFloat_fp16 {sh : TileShape} (x : Op .real sh) (s : BlockState) :
    @opReads .fp16 sh (Op.castFloat .real .fp16 x) s = opReads x s := by
  (conv_lhs => unfold opReads); rfl

private theorem opReads_castFloat_fp16_ty {sh : TileShape} (x : Op .real sh) (s : BlockState) :
    @opReads FloatDType.fp16.toTileDType sh (Op.castFloat .real .fp16 x) s = opReads x s :=
  opReads_castFloat_fp16 x s

private theorem opReads_withPrecision_real {sh : TileShape}
    (p : IndexComputePrecision) (x : Op .real sh) (s : BlockState) :
    @opReads .real sh (Op.withPrecision .real p x) s = opReads x s := by
  (conv_lhs => unfold opReads); rfl

private theorem opReads_broadcast_eq {d : TileDType} {sh : TileShape} (x : Op d []) (s : BlockState) :
    opReads (.broadcast x sh) s = opReads x s := by
  conv_lhs => unfold opReads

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

/-! ### Section 5: Symbolic Execution & Footprints of Cut 0 (`keep = false` and `keep = true`) -/

/-- Exclusive typed register ownership predicate. -/
def HasReg (b : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) : Prop :=
  b.regs dt sh nm = some v ∧ ∀ dt' sh', (dt', sh') ≠ (dt, sh) → b.regs dt' sh' nm = none

/-- Register guard established by Cut 0 and preserved across Cuts 1–2 (`group_id = 0`,
`num_block_m = 2`, `tiles_n_this_group = 1`). -/
def GemmProdGuard (b : BlockState) : Prop :=
  HasReg b "group_id" .int [] (Tile.scalar (0 : Int)) ∧
  HasReg b "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))

private def withGemmProdGuard (b : BlockState) : BlockState :=
  let s := b.setReg "group_id" .int [] (Tile.scalar (0 : Int))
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

private theorem withGemmProdGuard_eq {b : BlockState} (h : GemmProdGuard b) :
    withGemmProdGuard b = b := by
  rcases h with ⟨h1, h2, h3⟩
  unfold withGemmProdGuard; dsimp only
  rw [setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3]

theorem gemmProdGuard_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    GemmProdGuard (σ₁.view a) ↔ GemmProdGuard (σ₂.view a) := by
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
    have hs : sh' ≠ sh := fun h => hne (by simp [h])
    simp [hs]
  · simp [hd]

private theorem hasReg_setReg_ne {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} (v' : Tile dt' sh') (hne : nm ≠ nm')
    (h : HasReg s nm dt sh v) :
    HasReg (s.setReg nm' dt' sh' v') nm dt sh v :=
  ⟨by simpa [BlockState.setReg, hne] using h.1,
   fun dt'' sh'' hne' => by simpa [BlockState.setReg, hne] using h.2 dt'' sh'' hne'⟩

/-! #### Part 5A: Top prefix (`gemmTopStmts keep cfg`) -/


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
    evalOp (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt)) s =
      some (Tile.scalar (2 : Int)) := by
  apply ev_guardedInt (x := 2) (by decide)
  rw [eval_intToSigned, ev_castNatToInt, evalOp_constNat]
  simp only [Option.bind_eq_bind, Option.bind_some]
  apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide

private theorem ev_guardedGroup (s : BlockState) :
    evalOp (guardedInt (Op.constNat 1).castNatToInt) s = some (Tile.scalar (1 : Int)) := by
  apply ev_guardedInt (x := 1) (by decide)
  rw [ev_castNatToInt, evalOp_constNat]; rfl

private theorem gemmTop_nonpersist_run (cfg : D4GemmConfig) (j : Fin 2) (b : BlockState)
    (hpid : b.pids 0 = j.val)
    (hM : i32MemVal b "M_ptr" 0 = 4) :
    ∃ s1, stepStmts (gemmTopStmts Bool.false cfg) b = some s1 ∧
      s1.mem = b.mem ∧ s1.pids = b.pids ∧ s1.undef = b.undef ∧ s1.numPids = b.numPids ∧
      s1.regs .nat [] "pid" = some (Tile.scalar j.val) ∧
      s1.regs .int [] "M" = some (Tile.scalar (4 : Int)) ∧
      HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      s1.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) ∧
      HasReg s1 "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true) ∧
      stmtsFoot (gemmTopStmts Bool.false cfg) b = ({(("M_ptr" : RegionName), 0)}, ∅) := by
  let s1 := b.setReg "pid" .nat [] (Tile.scalar j.val)
  let s2 := s1.setReg "M" .int [] (Tile.scalar (4 : Int))
  let s3 := s2.setReg "num_block_m" .int [] (Tile.scalar (2 : Int))
  let s4 := s3.setReg "num_block_n" .int [] (Tile.scalar (1 : Int))
  let s5 := s4.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)
  have hst1 : stepStmt (.assign .nat [] "pid" (.programId 0)) b = some s1 := by
    apply stepStmt_assign_eq_some; rw [ev_programId, hpid]
  have hst2 : stepStmt (.assign .int [] "M"
      (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none)) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [ev_load_int_region, evalOp_constNat]
    apply congrArg some; apply Tile.ext; intro _
    exact hM
  have hst3 : stepStmt (.assign .int [] "num_block_m"
      (Op.intToSigned 32 (.tritonDiv .int .nil
        (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 2).castNatToInt) (.constInt 1)))
        (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt))))) s2 = some s3 := by
    apply stepStmt_assign_eq_some
    have hM2 : s2.regs .int [] "M" = some (Tile.scalar (4 : Int)) := BlockState.setReg_same ..
    rw [eval_intToSigned, ev_tritonDiv_int, eval_intToSigned, evalOp_sub, evalOp_add, evalOp_ref, hM2,
      ev_castNatToInt, evalOp_constNat, ev_constInt, ev_guardedBM]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hst4 : stepStmt (.assign .int [] "num_block_n"
      (.tritonDiv .int .nil
        (.add .int .nil (.constInt 1) (.sub .int .nil (Op.constNat 1).castNatToInt (.constInt 1)))
        (Op.constNat 1).castNatToInt)) s3 = some s4 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, evalOp_add, evalOp_sub, ev_constInt, ev_castNatToInt, evalOp_constNat]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hst5 : stepStmt (.assign .bool [] "__triton_dist_control_4_condition"
      (Op.boolNot (.ge .int .nil (Op.ref .nat [] "pid").castNatToInt
        (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))))) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    have hp4 : s4.regs .nat [] "pid" = some (Tile.scalar j.val) := by
      simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hm4 : s4.regs .int [] "num_block_m" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hn4 : s4.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := BlockState.setReg_same ..
    simp only [ev_boolNot, ev_ge, ev_castNatToInt, evalOp_mul, evalOp_ref, hp4, hm4, hn4,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    have hlt := j.isLt
    change (!decide ((j.val : Int) ≥ (2 : Int) * (1 : Int))) = Bool.true
    simp only [Bool.not_eq_true', decide_eq_false_iff_not, ge_iff_le]; omega
  have hcode : gemmTopStmts Bool.false cfg =
      [.assign .nat [] "pid" (.programId 0),
       .assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none),
       .assign .int [] "num_block_m"
         (Op.intToSigned 32 (.tritonDiv .int .nil
           (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 2).castNatToInt) (.constInt 1)))
           (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt)))),
       .assign .int [] "num_block_n"
         (.tritonDiv .int .nil
           (.add .int .nil (.constInt 1) (.sub .int .nil (Op.constNat 1).castNatToInt (.constInt 1)))
           (Op.constNat 1).castNatToInt),
       .assign .bool [] "__triton_dist_control_4_condition"
         (Op.boolNot (.ge .int .nil (Op.ref .nat [] "pid").castNatToInt
           (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))))] := rfl
  refine ⟨s5, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hcode, stepStmts_cons_some hst1, stepStmts_cons_some hst2, stepStmts_cons_some hst3,
        stepStmts_cons_some hst4, stepStmts_cons_some hst5]; exact stepStmts.nil
  · simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_same ..))
  · simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact hasReg_setReg_same ..
  · rw [hcode, stmtsFoot_cons_some hst1, stmtsFoot_cons_some hst2, stmtsFoot_cons_some hst3,
        stmtsFoot_cons_some hst4, stmtsFoot_cons_some hst5]
    have hf1 : stmtFoot (.assign .nat [] "pid" (.programId 0)) b = (∅, ∅) := by simp [stmtFoot, opReads]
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
          (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 2).castNatToInt) (.constInt 1)))
          (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt))))) s2 = (∅, ∅) := by
      simp [stmtFoot, opReads, guardedInt, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt, Op.tritonDiv, Op.truncDiv]
    have hf4 : stmtFoot (.assign .int [] "num_block_n"
        (.tritonDiv .int .nil
          (.add .int .nil (.constInt 1) (.sub .int .nil (Op.constNat 1).castNatToInt (.constInt 1)))
          (Op.constNat 1).castNatToInt)) s3 = (∅, ∅) := by
      simp [stmtFoot, opReads, Op.tritonDiv, Op.truncDiv]
    have hf5 : stmtFoot (.assign .bool [] "__triton_dist_control_4_condition"
        (Op.boolNot (.ge .int .nil (Op.ref .nat [] "pid").castNatToInt
          (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))))) s4 = (∅, ∅) := by
      apply Prod.ext
      · ext x; simp only [stmtFoot]; repeat unfold opReads; simp
      · simp [stmtFoot]
    rw [hf1, hf2, hf3, hf4, hf5]; simp [stmtsFoot, Foot.seq]

private theorem gemmTop_persist_run (cfg : D4GemmConfig) (j : Fin 2) (b : BlockState)
    (hpid : b.pids 0 = j.val)
    (hM : i32MemVal b "M_ptr" 0 = 4) :
    ∃ s1, stepStmts (gemmTopStmts Bool.true cfg) b = some s1 ∧
      s1.mem = b.mem ∧ s1.pids = b.pids ∧ s1.undef = b.undef ∧ s1.numPids = b.numPids ∧
      s1.regs .nat [] "sm_id" = some (Tile.scalar j.val) ∧
      s1.regs .int [] "M" = some (Tile.scalar (4 : Int)) ∧
      HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      s1.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) ∧
      HasReg s1 "__triton_dist_control_5_condition" .bool [] (Tile.scalar Bool.true) ∧
      stmtsFoot (gemmTopStmts Bool.true cfg) b = ({(("M_ptr" : RegionName), 0)}, ∅) := by
  let s1 := b.setReg "sm_id" .nat [] (Tile.scalar j.val)
  let s2 := s1.setReg "M" .int [] (Tile.scalar (4 : Int))
  let s3 := s2.setReg "num_block_m" .int [] (Tile.scalar (2 : Int))
  let s4 := s3.setReg "num_block_n" .int [] (Tile.scalar (1 : Int))
  let s5 := s4.setReg "total_blocks" .int [] (Tile.scalar (2 : Int))
  let s6 := s5.setReg "__triton_dist_control_5_condition" .bool [] (Tile.scalar Bool.true)
  have hst1 : stepStmt (.assign .nat [] "sm_id" (.programId 0)) b = some s1 := by
    apply stepStmt_assign_eq_some; rw [ev_programId, hpid]
  have hst2 : stepStmt (.assign .int [] "M"
      (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none)) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [ev_load_int_region, evalOp_constNat]
    apply congrArg some; apply Tile.ext; intro _; exact hM
  have hst3 : stepStmt (.assign .int [] "num_block_m"
      (Op.intToSigned 32 (.tritonDiv .int .nil
        (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 2).castNatToInt) (.constInt 1)))
        (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt))))) s2 = some s3 := by
    apply stepStmt_assign_eq_some
    have hM2 : s2.regs .int [] "M" = some (Tile.scalar (4 : Int)) := BlockState.setReg_same ..
    rw [eval_intToSigned, ev_tritonDiv_int, eval_intToSigned, evalOp_sub, evalOp_add, evalOp_ref, hM2,
      ev_castNatToInt, evalOp_constNat, ev_constInt, ev_guardedBM]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hst4 : stepStmt (.assign .int [] "num_block_n"
      (.tritonDiv .int .nil
        (.add .int .nil (.constInt 1) (.sub .int .nil (Op.constNat 1).castNatToInt (.constInt 1)))
        (Op.constNat 1).castNatToInt)) s3 = some s4 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, evalOp_add, evalOp_sub, ev_constInt, ev_castNatToInt, evalOp_constNat]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hst5 : stepStmt (.assign .int [] "total_blocks"
      (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    have hm4 : s4.regs .int [] "num_block_m" = some (Tile.scalar (2 : Int)) := by
      simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
    have hn4 : s4.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := BlockState.setReg_same ..
    rw [evalOp_mul, evalOp_ref, hm4, evalOp_ref, hn4]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hst6 : stepStmt (.assign .bool [] "__triton_dist_control_5_condition"
      (Op.boolNot (.ge .int .nil (Op.ref .nat [] "sm_id").castNatToInt (Op.ref .int [] "total_blocks")))) s5 = some s6 := by
    apply stepStmt_assign_eq_some
    have hp5 : s5.regs .nat [] "sm_id" = some (Tile.scalar j.val) := by
      simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
    have ht5 : s5.regs .int [] "total_blocks" = some (Tile.scalar (2 : Int)) := BlockState.setReg_same ..
    simp only [ev_boolNot, ev_ge, ev_castNatToInt, evalOp_ref, hp5, ht5, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    have hlt := j.isLt
    change (!decide ((j.val : Int) ≥ (2 : Int))) = Bool.true
    simp only [Bool.not_eq_true', decide_eq_false_iff_not, ge_iff_le]; omega
  have hcode : gemmTopStmts Bool.true cfg =
      [.assign .nat [] "sm_id" (.programId 0),
       .assign .int [] "M" (.load .int (.region (Region.cast ("M_ptr" : RegionName)) (.constNat 0)) .none),
       .assign .int [] "num_block_m"
         (Op.intToSigned 32 (.tritonDiv .int .nil
           (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 2).castNatToInt) (.constInt 1)))
           (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt)))),
       .assign .int [] "num_block_n"
         (.tritonDiv .int .nil
           (.add .int .nil (.constInt 1) (.sub .int .nil (Op.constNat 1).castNatToInt (.constInt 1)))
           (Op.constNat 1).castNatToInt),
       .assign .int [] "total_blocks" (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n")),
       .assign .bool [] "__triton_dist_control_5_condition"
         (Op.boolNot (.ge .int .nil (Op.ref .nat [] "sm_id").castNatToInt (Op.ref .int [] "total_blocks")))] := rfl
  refine ⟨s6, ?_, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hcode, stepStmts_cons_some hst1, stepStmts_cons_some hst2, stepStmts_cons_some hst3,
        stepStmts_cons_some hst4, stepStmts_cons_some hst5, stepStmts_cons_some hst6]; exact stepStmts.nil
  · simp (disch := decide) only [s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_same ..)))
  · simp (disch := decide) only [s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  · exact hasReg_setReg_same ..
  · rw [hcode, stmtsFoot_cons_some hst1, stmtsFoot_cons_some hst2, stmtsFoot_cons_some hst3,
        stmtsFoot_cons_some hst4, stmtsFoot_cons_some hst5, stmtsFoot_cons_some hst6]
    have hf1 : stmtFoot (.assign .nat [] "sm_id" (.programId 0)) b = (∅, ∅) := by simp [stmtFoot, opReads]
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
          (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (Op.ref .int [] "M") (Op.constNat 2).castNatToInt) (.constInt 1)))
          (guardedInt (Op.intToSigned 32 (Op.constNat 2).castNatToInt))))) s2 = (∅, ∅) := by
      simp [stmtFoot, opReads, guardedInt, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt, Op.tritonDiv, Op.truncDiv]
    have hf4 : stmtFoot (.assign .int [] "num_block_n"
        (.tritonDiv .int .nil
          (.add .int .nil (.constInt 1) (.sub .int .nil (Op.constNat 1).castNatToInt (.constInt 1)))
          (Op.constNat 1).castNatToInt)) s3 = (∅, ∅) := by
      simp [stmtFoot, opReads, Op.tritonDiv, Op.truncDiv]
    have hf5 : stmtFoot (.assign .int [] "total_blocks"
        (.mul .int .nil (Op.ref .int [] "num_block_m") (Op.ref .int [] "num_block_n"))) s4 = (∅, ∅) := by
      simp [stmtFoot, opReads]
    have hf6 : stmtFoot (.assign .bool [] "__triton_dist_control_5_condition"
        (Op.boolNot (.ge .int .nil (Op.ref .nat [] "sm_id").castNatToInt (Op.ref .int [] "total_blocks")))) s5 = (∅, ∅) := by
      apply Prod.ext
      · ext x; simp only [stmtFoot]; repeat unfold opReads; simp
      · simp [stmtFoot]
    rw [hf1, hf2, hf3, hf4, hf5, hf6]; simp [stmtsFoot, Foot.seq]

/-! #### Part 5B: K-loop symbolic execution & footprints (nonpersistent and persistent) -/

/-- `K - k * BLOCK_SIZE_K` in signed 32-bit arithmetic (`moe_reduce_rs_fixed.py:227-228`). -/
private def kRestOp (BK : Nat) (K : Int) : Op .int [] :=
  Op.intToSigned 32 (.sub .int .nil (Op.intToSigned 32 (.constInt K))
    (Op.intToSigned 32 (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt)))

private def loadAMask (BK : Nat) (K : Int) : Op .bool [2, BK] :=
  .boolAnd Broadcast.nil.consL.consR
    (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask"))
    (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
      (kRestOp BK K))

private def loadBMask (BK : Nat) (K : Int) : Op .bool [BK, 1] :=
  .remap [BK, 1] Broadcast.nil.consL.consSame.leftIndex
    (.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
      (kRestOp BK K))

private def loadAOp (keep : Bool) (BK : Nat) (K : Int) : Op .fp16 [2, BK] :=
  .load .fp16 (.ptr (.ref .ptr [2, BK] "a_ptrs"))
    (if keep then .maskOther (loadAMask BK K) ((Op.castFloat .real .fp16 (.const (0.0 : ℝ))).broadcast [2, BK])
     else .mask (loadAMask BK K))

private def loadBOp (keep : Bool) (BK : Nat) (K : Int) : Op .fp16 [BK, 1] :=
  .load .fp16 (.ptr (.ref .ptr [BK, 1] "b_ptrs"))
    (if keep then .maskOther (loadBMask BK K) ((Op.castFloat .real .fp16 (.const (0.0 : ℝ))).broadcast [BK, 1])
     else .mask (loadBMask BK K))

private def dotAccStmt (BK : Nat) : Stmt :=
  .assign .real [2, 1] "accumulator"
    (.add .real Broadcast.nil.consSame.consSame (.ref .real [2, 1] "accumulator")
      (.castFloat .fp32 .real
        (.dotTyped .fp16 .fp16 .fp32 (batch := []) (.ref .fp16 [2, BK] "a") (.ref .fp16 [BK, 1] "b"))))

private def kLoopBody (keep : Bool) (BK : Nat) (K sak sbk : Int) : List Stmt :=
  [.assign .int [] "k" (Op.intToSigned 32 (.ref .int [] "vt_range_index0")),
   .assign .fp16 [2, BK] "a" (loadAOp keep BK K),
   .assign .fp16 [BK, 1] "b" (loadBOp keep BK K),
   dotAccStmt BK,
   .assign .ptr [2, BK] "a_ptrs"
     (.ptrAdd .scalarR (.ref .ptr [2, BK] "a_ptrs")
       (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sak)).castIntToNat),
   .assign .ptr [BK, 1] "b_ptrs"
     (.ptrAdd .scalarR (.ref .ptr [BK, 1] "b_ptrs")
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

private def KLoopInv (keep : Bool) (s0 : BlockState) (cfg : D4GemmConfig) (rows : Fin 2 → Nat) (e : Nat)
    (aP : Tile .ptr [2, cfg.BK]) (bP : Tile .ptr [cfg.BK, 1]) (n : Nat) (s : BlockState) : Prop :=
  s.mem = s0.mem ∧ s.pids = s0.pids ∧ s.undef = s0.undef ∧ s.numPids = s0.numPids ∧
  (∀ d sh nm, nm ∉ kLoopRegs → s.regs d sh nm = s0.regs d sh nm) ∧
  s.regs .ptr [2, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak))) ∧
  s.regs .ptr [cfg.BK, 1] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) ∧
  ∃ acc : Tile .real [2, 1], s.regs .real [2, 1] "accumulator" = some acc ∧
    ∀ (i : Fin 2),
      acc.data (i, ⟨0, by decide⟩, PUnit.unit) = some (∑ t ∈ Finset.range (n * cfg.BK),
        laneA keep s0 cfg (rows i) t * laneB keep s0 cfg e t)

private theorem kLoop_iter_step (keep : Bool) (s0 : BlockState) (cfg : D4GemmConfig)
    (rows : Fin 2 → Nat) (e : Nat)
    (aP : Tile .ptr [2, cfg.BK]) (bP : Tile .ptr [cfg.BK, 1])
    (htm : s0.regs .bool [2] "token_mask" = some ⟨fun _ => Bool.true⟩)
    (hok : s0.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val))
    (haP : ∀ (i : Fin 2) (t : Fin cfg.BK),
      aP.data (i, t, PUnit.unit) = (("A_ptr" : RegionName), rows i * cfg.sam + t.val * cfg.sak))
    (hbP : ∀ (t : Fin cfg.BK),
      bP.data (t, ⟨0, by decide⟩, PUnit.unit) = (("B_ptr" : RegionName), e * cfg.sbe + t.val * cfg.sbk))
    (n : Nat) (hn : n < cdiv cfg.K cfg.BK) (s : BlockState)
    (hI : KLoopInv keep s0 cfg rows e aP bP n s) :
    ∃ s', stepStmts (kLoopBody keep cfg.BK cfg.K cfg.sak cfg.sbk)
        (s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))) = some s' ∧
      KLoopInv keep s0 cfg rows e aP bP (n + 1) s' := by
  obtain ⟨hmem, hpids, hund, hnp, hfr, haR, hbR, acc, haccR, hacc⟩ := hI
  have hBK := cfg.hBK
  have hK32 := cfg.hK32
  have hnK : n * cfg.BK < cfg.K := by
    unfold cdiv at hn
    have h1 := (Nat.le_div_iff_mul_le hBK).mp (Nat.succ_le_of_lt hn)
    rw [Nat.succ_mul] at h1; omega
  have hn32 : n < 2147483648 := by have := Nat.le_mul_of_pos_right n hBK; omega
  have htmS : s.regs .bool [2] "token_mask" = some ⟨fun _ => Bool.true⟩ :=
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
  have htm2 : s2.regs .bool [2] "token_mask" = some ⟨fun _ => Bool.true⟩ := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, htmS]
  have hok2 : s2.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, hokS]
  have haR2 : s2.regs .ptr [2, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak))) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, haR]
  have hbR2 : s2.regs .ptr [cfg.BK, 1] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, hbR]
  have hrest := ev_kRestOp s2 cfg.BK cfg.K n hk2 hnK.le (by omega)
  have hmv : fp16MemVal s2 = fp16MemVal s0 := fp16MemVal_congr hmem
  have hu2 : s2.undef = s0.undef := hund
  -- A load
  obtain ⟨A, hA, hAd⟩ : ∃ A : Tile .fp16 [2, cfg.BK], evalOp (loadAOp keep cfg.BK cfg.K) s2 = some A ∧
      ∀ (i : Fin 2) (t : Fin cfg.BK),
        A.data (i, t, PUnit.unit) = FloatDType.fp16.ofReal (laneA keep s0 cfg (rows i) (n * cfg.BK + t.val)) := by
    cases keep
    ·
      refine ⟨_, by simp only [loadAOp, loadAMask, Bool.false_eq_true, ↓reduceIte, ev_load_fp16_ptr,
        evalOp_ref, haR2, ev_boolAnd, ev_expand_col, ev_expand_row, htm2, ev_lt, ev_cni_row,
        hok2, hrest, Option.bind_eq_bind, Option.bind_some]; rfl, ?_⟩
      intro i t
      have hp := haP i t
      have hoff : rows i * cfg.sam + t.val * cfg.sak + n * (cfg.BK * cfg.sak) =
          rows i * cfg.sam + (n * cfg.BK + t.val) * cfg.sak := by ring
      show (if Bool.true && decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) then
          s2.readMemValue .fp16 ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (i, t, PUnit.unit)).1
            ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (i, t, PUnit.unit)).2
        else FloatDType.fp16.ofReal (s2.undef ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (i, t, PUnit.unit)).1
            ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (i, t, PUnit.unit)).2)) = _
      simp only [shiftPtr, hp, hoff, Bool.true_and, readMemValue_fp16, hmv, hu2]
      by_cases hlt : n * cfg.BK + t.val < cfg.K
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.true := by
          simp only [decide_eq_true_eq]; omega
        rw [hc]; simp [laneA, hlt]
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.false := by
          simp only [decide_eq_false_iff_not]; omega
        rw [hc]; simp [laneA, hlt]
    ·
      refine ⟨_, by simp only [loadAOp, loadAMask, ↓reduceIte, ev_load_fp16_ptr_maskOther,
        evalOp_ref, haR2, ev_boolAnd, ev_expand_col, ev_expand_row, htm2, ev_lt, ev_cni_row,
        hok2, hrest, ev_broadcast_fp16, ev_castFloat_fp16_ty, evalOp_const, Option.bind_eq_bind, Option.bind_some]; rfl, ?_⟩
      intro i t
      have hp := haP i t
      have hoff : rows i * cfg.sam + t.val * cfg.sak + n * (cfg.BK * cfg.sak) =
          rows i * cfg.sam + (n * cfg.BK + t.val) * cfg.sak := by ring
      show (if Bool.true && decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) then
          s2.readMemValue .fp16 ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (i, t, PUnit.unit)).1
            ((shiftPtr aP (n * (cfg.BK * cfg.sak))).data (i, t, PUnit.unit)).2
        else FloatDType.cast .real .fp16 (some (0.0 : ℝ))) = _
      simp only [shiftPtr, hp, hoff, Bool.true_and, readMemValue_fp16, hmv]
      by_cases hlt : n * cfg.BK + t.val < cfg.K
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.true := by
          simp only [decide_eq_true_eq]; omega
        rw [hc]; simp [laneA, hlt]
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.false := by
          simp only [decide_eq_false_iff_not]; omega
        have h00 : (0.0 : ℝ) = 0 := by norm_num
        rw [hc]; simp [laneA, hlt, h00]; rfl
  let s3 := s2.setReg "a" .fp16 [2, cfg.BK] A
  have h2 : stepStmt (.assign .fp16 [2, cfg.BK] "a" (loadAOp keep cfg.BK cfg.K)) s2 = some s3 :=
    stepStmt_assign_eq_some hA
  have hrest3 : evalOp (kRestOp cfg.BK cfg.K) s3 = some (Tile.scalar ((cfg.K : Int) - ((n * cfg.BK : Nat) : Int))) :=
    ev_kRestOp s3 cfg.BK cfg.K n (by simp (disch := decide) only [s3, BlockState.setReg_ne_name, hk2]) hnK.le (by omega)
  have hok3 : s3.regs .nat [cfg.BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hok2]
  have hbR3 : s3.regs .ptr [cfg.BK, 1] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hbR2]
  have hmv3 : fp16MemVal s3 = fp16MemVal s0 := fp16MemVal_congr hmem
  have hu3 : s3.undef = s0.undef := hund
  -- B load
  obtain ⟨B, hB, hBd⟩ : ∃ B : Tile .fp16 [cfg.BK, 1], evalOp (loadBOp keep cfg.BK cfg.K) s3 = some B ∧
      ∀ (t : Fin cfg.BK),
        B.data (t, ⟨0, by decide⟩, PUnit.unit) = FloatDType.fp16.ofReal (laneB keep s0 cfg e (n * cfg.BK + t.val)) := by
    cases keep
    ·
      refine ⟨_, by simp only [loadBOp, loadBMask, Bool.false_eq_true, ↓reduceIte, ev_load_fp16_ptr,
        evalOp_ref, hbR3, ev_remap, ev_lt, ev_cni_col, hok3, hrest3,
        Option.bind_eq_bind, Option.bind_some]; rfl, ?_⟩
      intro t
      have hp := hbP t
      have hoff : e * cfg.sbe + t.val * cfg.sbk + n * (cfg.BK * cfg.sbk) =
          e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk := by ring
      show (if decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) then
          s3.readMemValue .fp16 ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, ⟨0, by decide⟩, PUnit.unit)).1
            ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, ⟨0, by decide⟩, PUnit.unit)).2
        else FloatDType.fp16.ofReal (s3.undef ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, ⟨0, by decide⟩, PUnit.unit)).1
            ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, ⟨0, by decide⟩, PUnit.unit)).2)) = _
      simp only [shiftPtr, hp, hoff, readMemValue_fp16, hmv3, hu3]
      by_cases hlt : n * cfg.BK + t.val < cfg.K
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.true := by
          simp only [decide_eq_true_eq]; omega
        rw [hc]; simp [laneB, hlt]
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.false := by
          simp only [decide_eq_false_iff_not]; omega
        rw [hc]; simp [laneB, hlt]
    ·
      refine ⟨_, by simp only [loadBOp, loadBMask, ↓reduceIte, ev_load_fp16_ptr_maskOther,
        evalOp_ref, hbR3, ev_remap, ev_lt, ev_cni_col, hok3, hrest3,
        ev_broadcast_fp16, ev_castFloat_fp16_ty, evalOp_const, Option.bind_eq_bind, Option.bind_some]; rfl, ?_⟩
      intro t
      have hp := hbP t
      have hoff : e * cfg.sbe + t.val * cfg.sbk + n * (cfg.BK * cfg.sbk) =
          e * cfg.sbe + (n * cfg.BK + t.val) * cfg.sbk := by ring
      show (if decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) then
          s3.readMemValue .fp16 ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, ⟨0, by decide⟩, PUnit.unit)).1
            ((shiftPtr bP (n * (cfg.BK * cfg.sbk))).data (t, ⟨0, by decide⟩, PUnit.unit)).2
        else FloatDType.cast .real .fp16 (some (0.0 : ℝ))) = _
      simp only [shiftPtr, hp, hoff, readMemValue_fp16, hmv3]
      by_cases hlt : n * cfg.BK + t.val < cfg.K
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.true := by
          simp only [decide_eq_true_eq]; omega
        rw [hc]; simp [laneB, hlt]
      · have hc : decide ((t.val : Int) < (cfg.K : Int) - ((n * cfg.BK : Nat) : Int)) = Bool.false := by
          simp only [decide_eq_false_iff_not]; omega
        have h00 : (0.0 : ℝ) = 0 := by norm_num
        rw [hc]; simp [laneB, hlt, h00]; rfl
  let s4 := s3.setReg "b" .fp16 [cfg.BK, 1] B
  have h3 : stepStmt (.assign .fp16 [cfg.BK, 1] "b" (loadBOp keep cfg.BK cfg.K)) s3 = some s4 :=
    stepStmt_assign_eq_some hB
  -- Dot + Accumulator update
  have ha4 : s4.regs .fp16 [2, cfg.BK] "a" = some A := by
    have ha3 : s3.regs .fp16 [2, cfg.BK] "a" = some A := BlockState.setReg_same ..
    simp (disch := decide) only [s4, BlockState.setReg_ne_name, ha3]
  have hb4 : s4.regs .fp16 [cfg.BK, 1] "b" = some B := BlockState.setReg_same ..
  have hacc4 : s4.regs .real [2, 1] "accumulator" = some acc := by
    simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, haccR]
  let dotTile : Tile .real [2, 1] :=
    ⟨fun x => FloatDType.cast .fp32 .real (FloatDType.cast .real .fp32
      ((Tile.dot [] (M := 2) (K := cfg.BK) (N := 1)
        ⟨fun i => FloatDType.cast .fp16 .real (A.data i)⟩
        ⟨fun i => FloatDType.cast .fp16 .real (B.data i)⟩).data x))⟩
  let acc' : Tile .real [2, 1] := Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame acc dotTile
  let s5 := s4.setReg "accumulator" .real [2, 1] acc'
  have h4 : stepStmt (dotAccStmt cfg.BK) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_add, evalOp_ref, hacc4, ev_castFloat_real, ev_dot_fp16, ha4, hb4,
      Option.bind_eq_bind, Option.bind_some]; rfl
  have hacc'_val : ∀ (i : Fin 2),
      acc'.data (i, ⟨0, by decide⟩, PUnit.unit) = some (∑ t ∈ Finset.range ((n + 1) * cfg.BK),
        laneA keep s0 cfg (rows i) t * laneB keep s0 cfg e t) := by
    intro i
    have hdot := tile_dot_data 2 cfg.BK 1
      ⟨fun x => FloatDType.cast .fp16 .real (A.data x)⟩
      ⟨fun x => FloatDType.cast .fp16 .real (B.data x)⟩
      i ⟨0, by decide⟩
      (fun t => laneA keep s0 cfg (rows i) (n * cfg.BK + t.val))
      (fun t => laneB keep s0 cfg e (n * cfg.BK + t.val))
      (fun t => by dsimp only; rw [hAd i t]; rfl)
      (fun t => by dsimp only; rw [hBd t]; rfl)
    have hdot_eq : dotTile.data (i, ⟨0, by decide⟩, PUnit.unit) =
        some (∑ t : Fin cfg.BK,
          laneA keep s0 cfg (rows i) (n * cfg.BK + t.val) *
          laneB keep s0 cfg e (n * cfg.BK + t.val)) := by
      have hcast := congrArg (fun v => FloatDType.cast .fp32 .real (FloatDType.cast .real .fp32 v)) hdot
      exact hcast
    show WithBot.realAdd (acc.data (i, ⟨0, by decide⟩, PUnit.unit))
      (dotTile.data (i, ⟨0, by decide⟩, PUnit.unit)) = _
    rw [hacc i, hdot_eq]
    change some ((∑ t ∈ Finset.range (n * cfg.BK), _) + ∑ t : Fin cfg.BK, _) = some _
    congr 1
    exact (gemmSum_blockSucc (fun t => laneA keep s0 cfg (rows i) t)
      (fun t => laneB keep s0 cfg e t) cfg.BK n).symm
  -- Pointer advances
  have haP5 : s5.regs .ptr [2, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak))) := by
    simp (disch := decide) only [s5, s4, s3, BlockState.setReg_ne_name, haR2]
  let s6 := s5.setReg "a_ptrs" .ptr [2, cfg.BK] (shiftPtr aP (n * (cfg.BK * cfg.sak) + cfg.BK * cfg.sak))
  have h5 : stepStmt (.assign .ptr [2, cfg.BK] "a_ptrs" (.ptrAdd .scalarR (.ref .ptr [2, cfg.BK] "a_ptrs")
      (Op.mul .int .nil (Op.constNat cfg.BK).castNatToInt (.constInt (cfg.sak : Int))).castIntToNat)) s5 = some s6 :=
    step_advancePtr s5 "a_ptrs" 2 cfg.BK cfg.BK cfg.sak (n * (cfg.BK * cfg.sak)) aP haP5
  have hbP6 : s6.regs .ptr [cfg.BK, 1] "b_ptrs" = some (shiftPtr bP (n * (cfg.BK * cfg.sbk))) := by
    simp (disch := decide) only [s6, s5, s4, BlockState.setReg_ne_name, hbR3]
  let s7 := s6.setReg "b_ptrs" .ptr [cfg.BK, 1] (shiftPtr bP (n * (cfg.BK * cfg.sbk) + cfg.BK * cfg.sbk))
  have h6 : stepStmt (.assign .ptr [cfg.BK, 1] "b_ptrs" (.ptrAdd .scalarR (.ref .ptr [cfg.BK, 1] "b_ptrs")
      (Op.mul .int .nil (Op.constNat cfg.BK).castNatToInt (.constInt (cfg.sbk : Int))).castIntToNat)) s6 = some s7 :=
    step_advancePtr s6 "b_ptrs" cfg.BK 1 cfg.BK cfg.sbk (n * (cfg.BK * cfg.sbk)) bP hbP6
  refine ⟨s7, ?_, hmem, hpids, hund, hnp, ?_, ?_, ?_, acc', ?_, hacc'_val⟩
  · unfold kLoopBody
    rw [stepStmts_cons_some h1, stepStmts_cons_some h2, stepStmts_cons_some h3,
        stepStmts_cons_some h4, stepStmts_cons_some h5, stepStmts_cons_some h6]
    exact stepStmts.nil
  · intro d sh nm hnm
    have hn1 : nm ≠ "vt_range_index0" := fun h => hnm (by simp [kLoopRegs, h])
    have hn2 : nm ≠ "k" := fun h => hnm (by simp [kLoopRegs, h])
    have hn3 : nm ≠ "a" := fun h => hnm (by simp [kLoopRegs, h])
    have hn4 : nm ≠ "b" := fun h => hnm (by simp [kLoopRegs, h])
    have hn5 : nm ≠ "accumulator" := fun h => hnm (by simp [kLoopRegs, h])
    have hn6 : nm ≠ "a_ptrs" := fun h => hnm (by simp [kLoopRegs, h])
    have hn7 : nm ≠ "b_ptrs" := fun h => hnm (by simp [kLoopRegs, h])
    simp only [s7, s6, s5, s4, s3, s2, s1, BlockState.setReg, hn7, hn6, hn5, hn4, hn3, hn2, hn1, ↓reduceIte]
    exact hfr d sh nm hnm
  · have : (n + 1) * (cfg.BK * cfg.sak) = n * (cfg.BK * cfg.sak) + cfg.BK * cfg.sak := by ring
    rw [this]
    have ha6 : s6.regs .ptr [2, cfg.BK] "a_ptrs" = some (shiftPtr aP (n * (cfg.BK * cfg.sak) + cfg.BK * cfg.sak)) :=
      BlockState.setReg_same ..
    simp (disch := decide) only [s7, BlockState.setReg_ne_name, ha6]
  · have : (n + 1) * (cfg.BK * cfg.sbk) = n * (cfg.BK * cfg.sbk) + cfg.BK * cfg.sbk := by ring
    rw [this]; exact BlockState.setReg_same ..
  · have hacc5 : s5.regs .real [2, 1] "accumulator" = some acc' := BlockState.setReg_same ..
    simp (disch := decide) only [s7, s6, BlockState.setReg_ne_name, hacc5]

/-- Region invariant for K-loop footprint: `a_ptrs` points into `"A_ptr"`, `b_ptrs` points into `"B_ptr"`. -/
private def KLoopPtrRegInv (BK : Nat) (s : BlockState) : Prop :=
  (∃ p : Tile .ptr [2, BK], s.regs .ptr [2, BK] "a_ptrs" = some p ∧ ∀ i, (p.data i).1 = "A_ptr") ∧
  (∃ q : Tile .ptr [BK, 1], s.regs .ptr [BK, 1] "b_ptrs" = some q ∧ ∀ i, (q.data i).1 = "B_ptr")

private theorem kLoop_foot (keep : Bool) (BK K sak sbk : Nat) (s : BlockState)
    (hI : KLoopPtrRegInv BK s) :
    (stmtFoot (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
      (kStopOp BK K) (.constNat 1) (kLoopBody keep BK K sak sbk)) s).1 ⊆
        {x : BlockCell | IsGemmInputRegion x.1} ∧
    (stmtFoot (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
      (kStopOp BK K) (.constNat 1) (kLoopBody keep BK K sak sbk)) s).2 = ∅ := by
  have hbody : ∀ t, KLoopPtrRegInv BK t →
      (stmtsFoot (kLoopBody keep BK K sak sbk) t).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (kLoopBody keep BK K sak sbk) t).2 = ∅ ∧
      ∀ t', stepStmts (kLoopBody keep BK K sak sbk) t = some t' → KLoopPtrRegInv BK t' := by
    intro t ht
    refine stmtsFoot_inv (kLoopBody keep BK K sak sbk) ?_ t ht
    intro st hmem u hu
    simp only [kLoopBody, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl
    · refine ⟨by simp [stmtFoot, opReads, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt],
              by simp [stmtFoot], fun u' hu' => ?_⟩
      cases hv : evalOp (Op.intToSigned 32 (.ref .int [] "vt_range_index0")) u with
      | none => simp [stepStmt, hv] at hu'
      | some v =>
        rw [stepStmt_assign_eq_some hv] at hu'; cases hu'
        rcases hu with ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
        exact ⟨⟨p, by simp (disch := decide) only [BlockState.setReg_ne_name, hp], hpr⟩,
               ⟨q, by simp (disch := decide) only [BlockState.setReg_ne_name, hq], hqr⟩⟩
    · refine ⟨?_, by simp [stmtFoot], fun u' hu' => ?_⟩
      · intro x hx
        have hmrA : opReads (loadAMask BK K) u = ∅ := by
          unfold loadAMask kRestOp Op.intToSigned Op.intToUnsigned Op.unsignedToInt
          simp only [opReads, opReads_expand_col, opReads_cni_row, Set.union_empty]
        cases keep
        · unfold stmtFoot loadAOp at hx
          simp only [Bool.false_eq_true, ↓reduceIte] at hx
          rw [opReads.eq_def] at hx
          simp only [memReads, maskReads, hmrA, opReads, Set.union_empty, Set.empty_union, accessCells, Set.mem_setOf_eq] at hx
          obtain ⟨vp, hvp, idx, _, rfl⟩ := hx
          rcases hu.1 with ⟨p, hp, hpr⟩
          rw [evalOp_ref, hp] at hvp; cases hvp
          exact by simp [IsGemmInputRegion, hpr idx]
        · unfold stmtFoot loadAOp at hx
          simp only [↓reduceIte] at hx
          rw [opReads.eq_def] at hx
          simp only [memReads, maskReads, hmrA, opReads_broadcast_zero_fp16, opReads,
            Set.union_empty, Set.empty_union, accessCells, Set.mem_setOf_eq] at hx
          obtain ⟨vp, hvp, idx, _, rfl⟩ := hx
          rcases hu.1 with ⟨p, hp, hpr⟩
          rw [evalOp_ref, hp] at hvp; cases hvp
          exact by simp [IsGemmInputRegion, hpr idx]
      · cases hv : evalOp (loadAOp keep BK K) u with
        | none => simp [stepStmt, hv] at hu'
        | some v =>
          rw [stepStmt_assign_eq_some hv] at hu'; cases hu'
          rcases hu with ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
          exact ⟨⟨p, by simp (disch := decide) only [BlockState.setReg_ne_name, hp], hpr⟩,
                 ⟨q, by simp (disch := decide) only [BlockState.setReg_ne_name, hq], hqr⟩⟩
    · refine ⟨?_, by simp [stmtFoot], fun u' hu' => ?_⟩
      · intro x hx
        have hmrB : opReads (loadBMask BK K) u = ∅ := by
          unfold loadBMask kRestOp Op.intToSigned Op.intToUnsigned Op.unsignedToInt
          simp only [opReads, opReads_cni_col, Set.union_empty]
        cases keep
        · unfold stmtFoot loadBOp at hx
          simp only [Bool.false_eq_true, ↓reduceIte] at hx
          rw [opReads.eq_def] at hx
          simp only [memReads, maskReads, hmrB, opReads, Set.union_empty, Set.empty_union, accessCells, Set.mem_setOf_eq] at hx
          obtain ⟨vp, hvp, idx, _, rfl⟩ := hx
          rcases hu.2 with ⟨q, hq, hqr⟩
          rw [evalOp_ref, hq] at hvp; cases hvp
          exact by simp [IsGemmInputRegion, hqr idx]
        · unfold stmtFoot loadBOp at hx
          simp only [↓reduceIte] at hx
          rw [opReads.eq_def] at hx
          simp only [memReads, maskReads, hmrB, opReads_broadcast_zero_fp16, opReads,
            Set.union_empty, Set.empty_union, accessCells, Set.mem_setOf_eq] at hx
          obtain ⟨vp, hvp, idx, _, rfl⟩ := hx
          rcases hu.2 with ⟨q, hq, hqr⟩
          rw [evalOp_ref, hq] at hvp; cases hvp
          exact by simp [IsGemmInputRegion, hqr idx]
      · cases hv : evalOp (loadBOp keep BK K) u with
        | none => simp [stepStmt, hv] at hu'
        | some v =>
          rw [stepStmt_assign_eq_some hv] at hu'; cases hu'
          rcases hu with ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
          exact ⟨⟨p, by simp (disch := decide) only [BlockState.setReg_ne_name, hp], hpr⟩,
                 ⟨q, by simp (disch := decide) only [BlockState.setReg_ne_name, hq], hqr⟩⟩
    · refine ⟨?_, by simp [stmtFoot, dotAccStmt], fun u' hu' => ?_⟩
      · show (stmtFoot (dotAccStmt BK) u).1 ⊆ _
        dsimp only [dotAccStmt]
        rw [stmtFoot]
        have h1 : opReads (Op.add .real Broadcast.nil.consSame.consSame (.ref .real [2, 1] "accumulator")
            (.castFloat .fp32 .real (.dotTyped .fp16 .fp16 .fp32 (batch := []) (.ref .fp16 [2, BK] "a") (.ref .fp16 [BK, 1] "b")))) u = ∅ := by
          rw [opReads.eq_def]; dsimp only
          rw [opReads.eq_def]; dsimp only
          rw [opReads.eq_def]; dsimp only
          rw [opReads.eq_def]; dsimp only
          rw [opReads.eq_def]; dsimp only
          rw [opReads.eq_def]; dsimp only
          simp only [Set.empty_union, Set.union_empty]
        dsimp only; rw [h1]; exact Set.empty_subset _
      · unfold dotAccStmt at hu'
        obtain ⟨v, _, rfl⟩ := step_assign_inv hu'
        rcases hu with ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
        exact ⟨⟨p, by simp (disch := decide) only [BlockState.setReg_ne_name, hp], hpr⟩,
               ⟨q, by simp (disch := decide) only [BlockState.setReg_ne_name, hq], hqr⟩⟩

    · refine ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun u' hu' => ?_⟩
      rcases hu with ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
      have hst : stepStmt (.assign .ptr [2, BK] "a_ptrs"
          (.ptrAdd .scalarR (.ref .ptr [2, BK] "a_ptrs")
            (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt (sak : Int))).castIntToNat)) u =
          some (u.setReg "a_ptrs" .ptr [2, BK] (shiftPtr p (BK * sak))) := by
        simpa [shiftPtr_zero] using step_advancePtr u "a_ptrs" 2 BK BK sak 0 p (by simpa [shiftPtr_zero] using hp)
      rw [hst] at hu'; cases hu'
      exact ⟨⟨shiftPtr p (BK * sak), BlockState.setReg_same .., fun i => hpr i⟩,
             ⟨q, by simp (disch := decide) only [BlockState.setReg_ne_name, hq], hqr⟩⟩
    · refine ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun u' hu' => ?_⟩
      rcases hu with ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
      have hst : stepStmt (.assign .ptr [BK, 1] "b_ptrs"
          (.ptrAdd .scalarR (.ref .ptr [BK, 1] "b_ptrs")
            (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt (sbk : Int))).castIntToNat)) u =
          some (u.setReg "b_ptrs" .ptr [BK, 1] (shiftPtr q (BK * sbk))) := by
        simpa [shiftPtr_zero] using step_advancePtr u "b_ptrs" BK 1 BK sbk 0 q (by simpa [shiftPtr_zero] using hq)
      rw [hst] at hu'; cases hu'
      exact ⟨⟨p, by simp (disch := decide) only [BlockState.setReg_ne_name, hp], hpr⟩,
             ⟨shiftPtr q (BK * sbk), BlockState.setReg_same .., fun i => hqr i⟩⟩
  have hset : ∀ t (v : Int), KLoopPtrRegInv BK t →
      KLoopPtrRegInv BK (t.setReg "vt_range_index0" .int [] (Tile.scalar v)) := by
    intro t v ⟨⟨p, hp, hpr⟩, ⟨q, hq, hqr⟩⟩
    exact ⟨⟨p, by simp (disch := decide) only [BlockState.setReg_ne_name, hp], hpr⟩,
           ⟨q, by simp (disch := decide) only [BlockState.setReg_ne_name, hq], hqr⟩⟩
  have hstop_r : opReads (kStopOp BK K) s = ∅ := by
    simp [kStopOp, opReads, guardedInt, Op.truncDiv, Op.intToSigned, Op.intToUnsigned, Op.unsignedToInt]
  unfold stmtFoot
  simp only [opReads, hstop_r, Set.union_empty]
  cases evalOp (Op.constNat 0).castNatToInt s with
  | none => simp [Foot.seq]
  | some s0v =>
    cases evalOp (kStopOp BK K) s with
    | none => simp [Foot.seq]
    | some ev =>
      cases evalOp (.constNat 1) s with
      | none => simp [Foot.seq]
      | some sv =>
        dsimp only
        have hfl := rangeIntFoot_inv (Q := {x : BlockCell | IsGemmInputRegion x.1})
          "vt_range_index0" (kLoopBody keep BK K sak sbk) hset hbody
          (ev.data PUnit.unit) (sv.data PUnit.unit)
          (ev.data PUnit.unit - s0v.data PUnit.unit).toNat (s0v.data PUnit.unit) s le_rfl hI
        exact ⟨by simpa [Foot.seq] using hfl.1, by simp [Foot.seq, hfl.2]⟩

/-! #### Part 5C: Active GEMM + Tile Store + `site0` Operand Prep (Nonpersistent & Persistent) -/

/-- Shared 11-statement swizzle arithmetic prefix (`swizzle_2d_by_group_n(pid, 2, 1, 1)`). -/
private def gemmSwizzleStmts : List Stmt :=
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

private theorem gemmSwizzleStmts_foot (s : BlockState) :
    stmtsFoot gemmSwizzleStmts s = (∅, ∅) := by
  apply stmtsFoot_of_pure_assigns
  intro st hmem t
  simp only [gemmSwizzleStmts, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [stmtFoot, opReads, guardedInt, Op.tritonDiv, Op.tritonMod, Set.union_empty]

set_option maxHeartbeats 800000 in
private theorem gemmSwizzle_run (j : Fin 2) (s1 : BlockState)
    (hpid : s1.regs .nat [] "pid" = some (Tile.scalar j.val))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (4 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int))) :
    ∃ sS, stepStmts gemmSwizzleStmts s1 = some sS ∧
      sS.mem = s1.mem ∧ sS.pids = s1.pids ∧ sS.undef = s1.undef ∧ sS.numPids = s1.numPids ∧
      sS.regs .int [] "M" = some (Tile.scalar (4 : Int)) ∧
      HasReg sS "num_block_m" .int [] (Tile.scalar (2 : Int)) ∧
      sS.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) ∧
      sS.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) ∧
      sS.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) ∧
      HasReg sS "group_id" .int [] (Tile.scalar (0 : Int)) ∧
      stmtsFoot gemmSwizzleStmts s1 = (∅, ∅) := by
  have hdiv : Int.tdiv (j.val : Int) 2 = 0 := by fin_cases j <;> decide
  have hsub : (j.val : Int) - 0 * 2 = (j.val : Int) := by ring
  have hdiv1 : Int.tdiv (j.val : Int) 1 = (j.val : Int) := by fin_cases j <;> decide
  have hmod1 : Int.tmod (j.val : Int) 1 = 0 := by fin_cases j <;> decide
  set a1 := s1.setReg "vt_helper_0" .nat [] (Tile.scalar j.val)
  have h1 : stepStmt (.assign .nat [] "vt_helper_0" (.ref .nat [] "pid")) s1 = some a1 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, hpid]
  have ha1_nbm : HasReg a1 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) hnbm
  have ha1_nbn : a1.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a1, BlockState.setReg, hnbn]
  have ha1_M : a1.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a1, BlockState.setReg, hM]
  have ha1_0 : a1.regs .nat [] "vt_helper_0" = some (Tile.scalar j.val) := BlockState.setReg_same ..
  set a2 := a1.setReg "vt_helper_1" .int [] (Tile.scalar (2 : Int))
  have h2 : stepStmt (.assign .int [] "vt_helper_1" (.ref .int [] "num_block_m")) a1 = some a2 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, ha1_nbm.1]
  have ha2_nbm : HasReg a2 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha1_nbm
  have ha2_nbn : a2.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a2, BlockState.setReg, ha1_nbn]
  have ha2_M : a2.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a2, BlockState.setReg, ha1_M]
  have ha2_0 : a2.regs .nat [] "vt_helper_0" = some (Tile.scalar j.val) := by simp [a2, BlockState.setReg, ha1_0]
  have ha2_1 : a2.regs .int [] "vt_helper_1" = some (Tile.scalar (2 : Int)) := BlockState.setReg_same ..
  set a3 := a2.setReg "vt_helper_2" .int [] (Tile.scalar (1 : Int))
  have h3 : stepStmt (.assign .int [] "vt_helper_2" (.ref .int [] "num_block_n")) a2 = some a3 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, ha2_nbn]
  have ha3_nbm : HasReg a3 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha2_nbm
  have ha3_nbn : a3.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a3, BlockState.setReg, ha2_nbn]
  have ha3_M : a3.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a3, BlockState.setReg, ha2_M]
  have ha3_0 : a3.regs .nat [] "vt_helper_0" = some (Tile.scalar j.val) := by simp [a3, BlockState.setReg, ha2_0]
  have ha3_1 : a3.regs .int [] "vt_helper_1" = some (Tile.scalar (2 : Int)) := by simp [a3, BlockState.setReg, ha2_1]
  set a4 := a3.setReg "vt_helper_3" .int [] (Tile.scalar (2 : Int))
  have h4 : stepStmt (.assign .int [] "vt_helper_3"
      (.mul .int .nil (Op.constNat 1).castNatToInt (.ref .int [] "vt_helper_1"))) a3 = some a4 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_ref, ha3_1]
    simp only [Option.bind_eq_bind, Option.bind_some]; apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have ha4_nbm : HasReg a4 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha3_nbm
  have ha4_nbn : a4.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a4, BlockState.setReg, ha3_nbn]
  have ha4_M : a4.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a4, BlockState.setReg, ha3_M]
  have ha4_0 : a4.regs .nat [] "vt_helper_0" = some (Tile.scalar j.val) := by simp [a4, BlockState.setReg, ha3_0]
  have ha4_3 : a4.regs .int [] "vt_helper_3" = some (Tile.scalar (2 : Int)) := BlockState.setReg_same ..
  set a5 := a4.setReg "vt_helper_4" .int [] (Tile.scalar (0 : Int))
  have h5 : stepStmt (.assign .int [] "vt_helper_4"
      (.tritonDiv .int .nil (Op.ref .nat [] "vt_helper_0").castNatToInt (guardedInt (.ref .int [] "vt_helper_3")))) a4 = some a5 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, ev_castNatToInt, evalOp_ref, ha4_0,
      ev_guardedInt (d := .ref .int [] "vt_helper_3") (s := a4) (x := 2)
        (by decide) (by rw [evalOp_ref, ha4_3]; rfl)]
    simp only [Option.bind_some]; apply congrArg some; apply Tile.ext; intro _; exact hdiv
  have ha5_nbm : HasReg a5 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha4_nbm
  have ha5_nbn : a5.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a5, BlockState.setReg, ha4_nbn]
  have ha5_M : a5.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a5, BlockState.setReg, ha4_M]
  have ha5_0 : a5.regs .nat [] "vt_helper_0" = some (Tile.scalar j.val) := by simp [a5, BlockState.setReg, ha4_0]
  have ha5_3 : a5.regs .int [] "vt_helper_3" = some (Tile.scalar (2 : Int)) := by simp [a5, BlockState.setReg, ha4_3]
  have ha5_4 : a5.regs .int [] "vt_helper_4" = some (Tile.scalar (0 : Int)) := BlockState.setReg_same ..
  set a6 := a5.setReg "vt_helper_5" .int [] (Tile.scalar (j.val : Int))
  have h6 : stepStmt (.assign .int [] "vt_helper_5"
      (.sub .int .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.mul .int .nil (.ref .int [] "vt_helper_4") (.ref .int [] "vt_helper_3")))) a5 = some a6 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_sub, ev_castNatToInt, evalOp_ref, ha5_0, evalOp_mul, evalOp_ref, ha5_4, evalOp_ref, ha5_3]
    simp only [Option.bind_some]; apply congrArg some; apply Tile.ext; intro _; exact hsub
  have ha6_nbm : HasReg a6 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha5_nbm
  have ha6_nbn : a6.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a6, BlockState.setReg, ha5_nbn]
  have ha6_M : a6.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a6, BlockState.setReg, ha5_M]
  have ha6_4 : a6.regs .int [] "vt_helper_4" = some (Tile.scalar (0 : Int)) := by simp [a6, BlockState.setReg, ha5_4]
  have ha6_5 : a6.regs .int [] "vt_helper_5" = some (Tile.scalar (j.val : Int)) := BlockState.setReg_same ..
  set a7 := a6.setReg "vt_helper_6" .int [] (Tile.scalar (j.val : Int))
  have h7 : stepStmt (.assign .int [] "vt_helper_6"
      (.tritonDiv .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))) a6 = some a7 := by
    apply stepStmt_assign_eq_some
    rw [ev_tritonDiv_int, evalOp_ref, ha6_5, ev_guardedGroup]
    simp only [Option.bind_some]; apply congrArg some; apply Tile.ext; intro _; exact hdiv1
  have ha7_nbm : HasReg a7 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha6_nbm
  have ha7_nbn : a7.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a7, BlockState.setReg, ha6_nbn]
  have ha7_M : a7.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a7, BlockState.setReg, ha6_M]
  have ha7_4 : a7.regs .int [] "vt_helper_4" = some (Tile.scalar (0 : Int)) := by simp [a7, BlockState.setReg, ha6_4]
  have ha7_5 : a7.regs .int [] "vt_helper_5" = some (Tile.scalar (j.val : Int)) := by simp [a7, BlockState.setReg, ha6_5]
  have ha7_6 : a7.regs .int [] "vt_helper_6" = some (Tile.scalar (j.val : Int)) := BlockState.setReg_same ..
  set a8 := a7.setReg "vt_helper_7" .int [] (Tile.scalar (0 : Int))
  have h8 : stepStmt (.assign .int [] "vt_helper_7"
      (.add .int .nil (.tritonMod .int .nil (.ref .int [] "vt_helper_5") (guardedInt (Op.constNat 1).castNatToInt))
        (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat 1).castNatToInt))) a7 = some a8 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, ev_tritonMod_int, evalOp_ref, ha7_5, ev_guardedGroup,
        evalOp_mul, evalOp_ref, ha7_4, ev_castNatToInt, evalOp_constNat]
    simp only [Option.bind_eq_bind, Option.bind_some]; apply congrArg some; apply Tile.ext; rintro ⟨⟩
    show Int.tmod (j.val : Int) 1 + 0 * 1 = 0; rw [hmod1]; decide
  have ha8_nbm : HasReg a8 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha7_nbm
  have ha8_nbn : a8.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a8, BlockState.setReg, ha7_nbn]
  have ha8_M : a8.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a8, BlockState.setReg, ha7_M]
  have ha8_4 : a8.regs .int [] "vt_helper_4" = some (Tile.scalar (0 : Int)) := by simp [a8, BlockState.setReg, ha7_4]
  have ha8_6 : a8.regs .int [] "vt_helper_6" = some (Tile.scalar (j.val : Int)) := by simp [a8, BlockState.setReg, ha7_6]
  have ha8_7 : a8.regs .int [] "vt_helper_7" = some (Tile.scalar (0 : Int)) := BlockState.setReg_same ..
  set a9 := a8.setReg "pid_m" .int [] (Tile.scalar (j.val : Int))
  have h9 : stepStmt (.assign .int [] "pid_m" (.ref .int [] "vt_helper_6")) a8 = some a9 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, ha8_6]
  have ha9_nbm : HasReg a9 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha8_nbm
  have ha9_nbn : a9.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a9, BlockState.setReg, ha8_nbn]
  have ha9_M : a9.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a9, BlockState.setReg, ha8_M]
  have ha9_4 : a9.regs .int [] "vt_helper_4" = some (Tile.scalar (0 : Int)) := by simp [a9, BlockState.setReg, ha8_4]
  have ha9_7 : a9.regs .int [] "vt_helper_7" = some (Tile.scalar (0 : Int)) := by simp [a9, BlockState.setReg, ha8_7]
  have ha9_pm : a9.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) := BlockState.setReg_same ..
  set a10 := a9.setReg "pid_n" .int [] (Tile.scalar (0 : Int))
  have h10 : stepStmt (.assign .int [] "pid_n" (.ref .int [] "vt_helper_7")) a9 = some a10 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, ha9_7]
  have ha10_nbm : HasReg a10 "num_block_m" .int [] (Tile.scalar (2 : Int)) := hasReg_setReg_ne _ (by decide) ha9_nbm
  have ha10_nbn : a10.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)) := by simp [a10, BlockState.setReg, ha9_nbn]
  have ha10_M : a10.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by simp [a10, BlockState.setReg, ha9_M]
  have ha10_4 : a10.regs .int [] "vt_helper_4" = some (Tile.scalar (0 : Int)) := by simp [a10, BlockState.setReg, ha9_4]
  have ha10_pm : a10.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) := by simp [a10, BlockState.setReg, ha9_pm]
  have ha10_pn : a10.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) := BlockState.setReg_same ..
  set a11 := a10.setReg "group_id" .int [] (Tile.scalar (0 : Int))
  have h11 : stepStmt (.assign .int [] "group_id" (.ref .int [] "vt_helper_4")) a10 = some a11 := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, ha10_4]
  refine ⟨a11, ?_, rfl, rfl, rfl, rfl, by simp [a11, BlockState.setReg, ha10_M],
      hasReg_setReg_ne _ (by decide) ha10_nbm, by simp [a11, BlockState.setReg, ha10_nbn],
      by simp [a11, BlockState.setReg, ha10_pm], by simp [a11, BlockState.setReg, ha10_pn],
      hasReg_setReg_same .., gemmSwizzleStmts_foot s1⟩
  unfold gemmSwizzleStmts
  rw [stepStmts_cons_some h1, stepStmts_cons_some h2, stepStmts_cons_some h3,
      stepStmts_cons_some h4, stepStmts_cons_some h5, stepStmts_cons_some h6,
      stepStmts_cons_some h7, stepStmts_cons_some h8, stepStmts_cons_some h9,
      stepStmts_cons_some h10, stepStmts_cons_some h11]
  exact stepStmts.nil

/-- Nonpersistent post-swizzle prefix statements (routing loads, `a_ptrs`, `b_ptrs`, `accumulator = 0`). -/
private def gemmPrefix2Nonpersist (cfg : D4GemmConfig) : List Stmt :=
  [.assign .int [] "tiles_n_this_group"
     ((Op.lt .int .nil (Op.constNat 1).castNatToInt
       (.sub .int .nil (.ref .int [] "num_block_n")
         (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))).where
       (Op.constNat 1).castNatToInt
       (.sub .int .nil (.ref .int [] "num_block_n")
         (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))),
   .assign .int [2] "offs_m"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_m") (Op.constNat 2).castNatToInt)
       (Op.arange 2).castNatToInt),
   .assign .int [2] "offs_gather_a"
     (.load .int (.region (Region.cast ("gather_index_ptr" : RegionName))
       (Op.ref .int [2] "offs_m").castIntToNat) .none),
   .assign .bool [2] "token_mask" (.lt .int .scalarR (.ref .int [2] "offs_gather_a") (.ref .int [] "M")),
   .assign .nat [cfg.BK] "offs_k" (.arange cfg.BK),
   .assign .ptr [2, cfg.BK] "a_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("A_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")) (.constInt (cfg.sam : Int)))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
           (.constInt (cfg.sak : Int)))).castIntToNat),
   .assign .int [1] "offs_bn"
     (.truncMod .scalarR
       (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt 1))
         (Op.arange 1).castNatToInt)
       (guardedInt (.constInt 1))),
   .assign .int [] "offs_be"
     (.load .int (.region (Region.cast ("expert_index_ptr" : RegionName))
       (Op.ref .int [] "pid_m").castIntToNat) .none),
   .assign .ptr [cfg.BK, 1] "b_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("B_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.add .int .scalarL
           (.mul .int .nil (.ref .int [] "offs_be") (.constInt (cfg.sbe : Int)))
           (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
             (.constInt (cfg.sbk : Int))))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [1] "offs_bn"))
           (.constInt (cfg.sbn : Int)))).castIntToNat),
   .assign .real [2, 1] "accumulator" (.full [2, 1] (.const 0))]

/-- Nonpersistent suffix statements (epilogue + scale + fp16 cast + store + site0 args). -/
private def gemmSuffixNonpersist (cfg : D4GemmConfig) : List Stmt :=
  [.assign .int [1] "offs_cn"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat 1).castNatToInt)
       (Op.arange 1).castNatToInt),
   .assign .ptr [2, 1] "c_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("input" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")) (.constInt 1))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [1] "offs_cn")) (.constInt 1))).castIntToNat),
   .assign .bool [2, 1] "c_mask"
     (.boolAnd Broadcast.nil.consL.consR
       (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask"))
       (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [1] "offs_cn")) (.constInt 1))),
   .ifThen (.constBool cfg.hasScale)
     [.assign .real [2, 1] "__veritile_load_0"
        (.load .real (.region (Region.cast ("A_scale_ptr" : RegionName))
          (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")).castIntToNat)
          (.mask (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask")))),
      .assign .real [2, 1] "accumulator"
        (.mul .real Broadcast.nil.consR.consSame (.ref .real [2, 1] "accumulator")
          (.ref .real [2, 1] "__veritile_load_0"))],
   .assign .fp16 [2, 1] "accumulator"
     (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [2, 1] "accumulator"))),
   .store .fp16 [2, 1] (.ptr (.ref .ptr [2, 1] "c_ptrs"))
     (.ref .fp16 [2, 1] "accumulator") (.mask (.ref .bool [2, 1] "c_mask")),
   .assign .ptr [] "__triton_dist_site0_arg0"
     (.ptrAdd .nil (.ptrBase ("counter" : RegionName)) (Op.ref .int [] "group_id").castIntToNat),
   .assign .int [] "__triton_dist_site0_arg1" (.constInt 1)]

private theorem gemmActiveStmts_nonpersist_eq (cfg : D4GemmConfig) :
    gemmActiveStmts Bool.false cfg =
      (gemmSwizzleStmts ++ gemmPrefix2Nonpersist cfg) ++
      .forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
        (kStopOp cfg.BK cfg.K) (.constNat 1) (kLoopBody Bool.false cfg.BK cfg.K cfg.sak cfg.sbk) ::
      gemmSuffixNonpersist cfg := rfl

/-- Persistent post-swizzle prefix statements (with masked `other=0` gather load and hoisted
pointer grids). -/
private def gemmPrefix2Persist (cfg : D4GemmConfig) : List Stmt :=
  [.assign .int [] "tiles_n_this_group"
     ((Op.lt .int .nil (Op.constNat 1).castNatToInt
       (.sub .int .nil (.ref .int [] "num_block_n")
         (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))).where
       (Op.constNat 1).castNatToInt
       (.sub .int .nil (.ref .int [] "num_block_n")
         (.mul .int .nil (.ref .int [] "group_id") (Op.constNat 1).castNatToInt))),
   .assign .int [2] "offs_m"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_m") (Op.constNat 2).castNatToInt)
       (Op.arange 2).castNatToInt),
   .assign .int [2] "offs_gather_a"
     (.load .int (.region (Region.cast ("gather_index_ptr" : RegionName))
       (Op.ref .int [2] "offs_m").castIntToNat)
       (.maskOther (.lt .int .scalarR (.ref .int [2] "offs_m") (.ref .int [] "M"))
         ((Op.constInt 0).broadcast [2]))),
   .assign .bool [2] "token_mask" (.lt .int .scalarR (.ref .int [2] "offs_gather_a") (.ref .int [] "M")),
   .assign .int [] "offs_be"
     (.load .int (.region (Region.cast ("expert_index_ptr" : RegionName))
       (Op.ref .int [] "pid_m").castIntToNat) .none),
   .assign .nat [cfg.BK] "offs_k" (.arange cfg.BK),
   .assign .ptr [2, cfg.BK] "a_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("A_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")) (.constInt (cfg.sam : Int)))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
           (.constInt (cfg.sak : Int)))).castIntToNat),
   .assign .int [1] "offs_bn"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat 1).castNatToInt)
       (Op.arange 1).castNatToInt),
   .assign .ptr [cfg.BK, 1] "b_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("B_ptr" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.add .int .scalarL
           (.mul .int .nil (.ref .int [] "offs_be") (.constInt (cfg.sbe : Int)))
           (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [cfg.BK] "offs_k")).castNatToInt
             (.constInt (cfg.sbk : Int))))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [1] "offs_bn"))
           (.constInt (cfg.sbn : Int)))).castIntToNat),
   .assign .real [2, 1] "accumulator" (.full [2, 1] (.const 0))]

/-- Persistent suffix statements (scale with `other=0.0`, fp16 cast, store, site0 args). -/
private def gemmSuffixPersist (cfg : D4GemmConfig) : List Stmt :=
  [.ifThen (.constBool cfg.hasScale)
     [.assign .real [2, 1] "scale"
        (.load .real (.region (Region.cast ("A_scale_ptr" : RegionName))
          (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")).castIntToNat)
          (.maskOther (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask"))
            ((Op.const (0.0 : ℝ)).broadcast [2, 1]))),
      .assign .real [2, 1] "accumulator"
        (.mul .real Broadcast.nil.consR.consSame (.ref .real [2, 1] "accumulator")
          (.ref .real [2, 1] "scale"))],
   .assign .fp16 [2, 1] "accumulator"
     (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [2, 1] "accumulator"))),
   .assign .int [1] "offs_cn"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat 1).castNatToInt)
       (Op.arange 1).castNatToInt),
   .assign .ptr [2, 1] "c_ptrs"
     (.ptrAdd .scalarL (.ptrBase ("input" : RegionName))
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")) (.constInt 1))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [1] "offs_cn")) (.constInt 1))).castIntToNat),
   .assign .bool [2, 1] "c_mask"
     (.boolAnd Broadcast.nil.consL.consR
       (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask"))
       (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [1] "offs_cn")) (.constInt 1))),
   .store .fp16 [2, 1] (.ptr (.ref .ptr [2, 1] "c_ptrs"))
     (.ref .fp16 [2, 1] "accumulator") (.mask (.ref .bool [2, 1] "c_mask")),
   .assign .ptr [] "__triton_dist_site0_arg0"
     (.ptrAdd .nil (.ptrBase ("counter" : RegionName)) (Op.ref .int [] "group_id").castIntToNat),
   .assign .int [] "__triton_dist_site0_arg1" (.constInt 1)]

private theorem gemmActiveStmts_persist_eq (cfg : D4GemmConfig) :
    gemmActiveStmts Bool.true cfg =
      ([.assign .nat [] "pid" (.ref .nat [] "sm_id")] ++ gemmSwizzleStmts ++ gemmPrefix2Persist cfg) ++
      .forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
        (kStopOp cfg.BK cfg.K) (.constNat 1) (kLoopBody Bool.true cfg.BK cfg.K cfg.sak cfg.sbk) ::
      gemmSuffixPersist cfg := rfl

private theorem gemmPrefix2Nonpersist_foot (cfg : D4GemmConfig) (s : BlockState) :
    (stmtsFoot (gemmPrefix2Nonpersist cfg) s).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
    (stmtsFoot (gemmPrefix2Nonpersist cfg) s).2 = ∅ := by
  have hinv := stmtsFoot_inv (Q := {x : BlockCell | IsGemmInputRegion x.1}) (I := fun _ => True)
    (gemmPrefix2Nonpersist cfg) ?_ s trivial
  · exact ⟨hinv.1, hinv.2.1⟩
  · intro st hmem t _
    simp only [gemmPrefix2Nonpersist, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · refine ⟨?_, by simp [stmtFoot], fun _ _ => trivial⟩
      intro x hx
      simp only [stmtFoot, opReads, memReads, maskReads, accessCells, Set.union_empty, Set.empty_union,
        Set.mem_setOf_eq] at hx
      obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inl rfl)
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads, opReads_castIntToNat_eq]; constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads, Set.empty_subset]),
             by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads, guardedInt, Op.truncMod], by simp [stmtFoot], fun _ _ => trivial⟩
    · refine ⟨?_, by simp [stmtFoot], fun _ _ => trivial⟩
      intro x hx
      simp only [stmtFoot, opReads, memReads, maskReads, accessCells, Set.union_empty, Set.empty_union,
        Set.mem_setOf_eq] at hx
      obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inr (Or.inl rfl))
    · exact ⟨by simp [stmtFoot, opReads, opReads_castIntToNat_eq]; constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads, Set.empty_subset]),
             by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩

private theorem gemmPrefix2Persist_foot (cfg : D4GemmConfig) (s : BlockState) :
    (stmtsFoot (gemmPrefix2Persist cfg) s).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
    (stmtsFoot (gemmPrefix2Persist cfg) s).2 = ∅ := by
  have hinv := stmtsFoot_inv (Q := {x : BlockCell | IsGemmInputRegion x.1}) (I := fun _ => True)
    (gemmPrefix2Persist cfg) ?_ s trivial
  · exact ⟨hinv.1, hinv.2.1⟩
  · intro st hmem t _
    simp only [gemmPrefix2Persist, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · refine ⟨?_, by simp [stmtFoot], fun _ _ => trivial⟩
      intro x hx
      simp only [stmtFoot, opReads, memReads, maskReads, opReads_broadcast_eq, accessCells, Set.union_empty,
        Set.empty_union, Set.mem_setOf_eq] at hx
      obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inl rfl)
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · refine ⟨?_, by simp [stmtFoot], fun _ _ => trivial⟩
      intro x hx
      simp only [stmtFoot, opReads, memReads, maskReads, accessCells, Set.union_empty, Set.empty_union,
        Set.mem_setOf_eq] at hx
      obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inr (Or.inl rfl))
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads, opReads_castIntToNat_eq]; constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads, Set.empty_subset]),
             by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads, opReads_castIntToNat_eq]; constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads, Set.empty_subset]),
             by simp [stmtFoot], fun _ _ => trivial⟩
    · exact ⟨by simp [stmtFoot, opReads], by simp [stmtFoot], fun _ _ => trivial⟩

private theorem step_store_input_2rows (u : BlockState) (rows : Fin 2 → Fin 4) (hneq : rows 0 ≠ rows 1)
    (v0 v1 : ℝ)
    (hcP : u.regs .ptr [2, 1] "c_ptrs" = some ⟨fun x => (("input" : RegionName), (rows x.1).val)⟩)
    (hcM : u.regs .bool [2, 1] "c_mask" = some ⟨fun _ => Bool.true⟩)
    (hacc : u.regs .fp16 [2, 1] "accumulator" =
      some ⟨fun x => FloatDType.fp16.ofReal (if x.1.val = 0 then v0 else v1)⟩) :
    ∃ u', stepStmt (.store .fp16 [2, 1] (.ptr (.ref .ptr [2, 1] "c_ptrs"))
        (.ref .fp16 [2, 1] "accumulator") (.mask (.ref .bool [2, 1] "c_mask"))) u = some u' ∧
      u'.regs = u.regs ∧ u'.pids = u.pids ∧ u'.undef = u.undef ∧ u'.numPids = u.numPids ∧
      u'.mem "input" (rows 0).val = fp16Cell v0 ∧
      u'.mem "input" (rows 1).val = fp16Cell v1 ∧
      (∀ reg off, ¬ (reg = "input" ∧ (off = (rows 0).val ∨ off = (rows 1).val)) →
        u'.mem reg off = u.mem reg off) ∧
      stmtFoot (.store .fp16 [2, 1] (.ptr (.ref .ptr [2, 1] "c_ptrs"))
        (.ref .fp16 [2, 1] "accumulator") (.mask (.ref .bool [2, 1] "c_mask"))) u =
        (∅, {(("input" : RegionName), (rows 0).val), (("input" : RegionName), (rows 1).val)}) := by
  have hne : (rows 0).val ≠ (rows 1).val := fun h => hneq (Fin.ext h)
  let cP : Tile .ptr [2, 1] := ⟨fun x => (("input" : RegionName), (rows x.1).val)⟩
  let cM : Tile .bool [2, 1] := ⟨fun _ => Bool.true⟩
  let accF : Tile .fp16 [2, 1] := ⟨fun x => FloatDType.fp16.ofReal (if x.1.val = 0 then v0 else v1)⟩
  let u1 := u.writeMemTyped .fp16 "input" (rows 0).val (FloatDType.fp16.ofReal v0)
  let u2 := u1.writeMemTyped .fp16 "input" (rows 1).val (FloatDType.fp16.ofReal v1)
  have hst : stepStmt (.store .fp16 [2, 1] (.ptr (.ref .ptr [2, 1] "c_ptrs"))
      (.ref .fp16 [2, 1] "accumulator") (.mask (.ref .bool [2, 1] "c_mask"))) u = some u2 := by
    simp only [stepStmt, evalOp_ref, hacc, hcP, hcM, Bind.bind, Option.bind, Option.map,
      Option.bind_some, TileShape.allIndices, List.finRange_succ,
      List.finRange_zero, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
      List.append_nil, List.foldl_cons, List.foldl_nil, ↓reduceIte]
    rfl
  refine ⟨u2, hst, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · show u2.mem "input" (rows 0).val = fp16Cell v0
    simp only [u2, u1, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem, true_and, hne, ↓reduceIte]
    rfl
  · show u2.mem "input" (rows 1).val = fp16Cell v1
    simp only [u2, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem, and_self, ↓reduceIte]
    rfl
  · intro reg off hnot
    simp only [u2, u1, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem]
    rw [if_neg (fun h => by cases h.1; exact hnot ⟨rfl, Or.inr h.2⟩),
        if_neg (fun h => by cases h.1; exact hnot ⟨rfl, Or.inl h.2⟩)]
  · apply Prod.ext
    · simp [stmtFoot, opReads, memReads, maskReads]
    · ext ⟨rg, off⟩
      simp only [stmtFoot, accessCells, MaskOpt.Active, evalOp_ref, hcP, hcM,
        Option.some.injEq, exists_eq_left', Set.mem_setOf_eq, Set.mem_insert_iff,
        Set.mem_singleton_iff, Prod.mk.injEq]
      constructor
      · rintro ⟨⟨i, ⟨k, hk⟩, ⟨⟩⟩, _, rfl, rfl⟩
        fin_cases i
        · exact Or.inl ⟨rfl, rfl⟩
        · exact Or.inr ⟨rfl, rfl⟩
      · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
        · exact ⟨(0, ⟨0, by decide⟩, PUnit.unit), trivial, rfl, rfl⟩
        · exact ⟨(1, ⟨0, by decide⟩, PUnit.unit), trivial, rfl, rfl⟩

set_option maxHeartbeats 800000 in
/-- Exact symbolic execution and read/write footprints of `gemmActiveStmts false cfg`
(nonpersistent `moe_gather_rs_grouped_gemm_kernel`, `moe_reduce_rs_fixed.py:206-246`). -/
theorem gemmActive_nonpersist_run (cfg : D4GemmConfig) (j : Fin 2) (s1 : BlockState)
    (hpid : s1.regs .nat [] "pid" = some (Tile.scalar j.val))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (4 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)))
    (rows : Fin 2 → Fin 4) (hneq : rows 0 ≠ rows 1)
    (hgath : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int))
    (expertId : Nat)
    (hexp : i32MemVal s1 "expert_index_ptr" j.val = (expertId : Int)) :
    ∃ s2, stepStmts (gemmActiveStmts Bool.false cfg) s1 = some s2 ∧
      s2.pids = s1.pids ∧ s2.undef = s1.undef ∧ s2.numPids = s1.numPids ∧
      GemmProdGuard s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ i : Fin 2, s2.mem "input" (rows i).val =
        fp16Cell (scaledLaneGemmVal Bool.false s1 cfg (rows i).val expertId)) ∧
      (∀ reg off, ¬ (reg = "input" ∧ (off = (rows 0).val ∨ off = (rows 1).val)) →
        s2.mem reg off = s1.mem reg off) ∧
      (stmtsFoot (gemmActiveStmts Bool.false cfg) s1).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmActiveStmts Bool.false cfg) s1).2 =
        {(("input" : RegionName), (rows 0).val), (("input" : RegionName), (rows 1).val)} := by
  obtain ⟨sS, hsS_step, hsS_mem, hsS_pids, hsS_undef, hsS_np, hsS_M, hsS_nbm, hsS_nbn,
      hsS_pidm, hsS_pidn, hsS_gid, hsS_foot⟩ := gemmSwizzle_run j s1 hpid hM hnbm hnbn
  -- Execute gemmPrefix2Nonpersist from sS
  let gathTile : Tile .int [2] := Tile.vec fun i => ((rows i).val : Int)
  let omTile : Tile .int [2] := Tile.vec fun i => ((2 * j.val + i.val : Nat) : Int)
  let tmTile : Tile .bool [2] := ⟨fun _ => Bool.true⟩
  let okTile : Tile .nat [cfg.BK] := Tile.vec fun t => t.val
  let aP : Tile .ptr [2, cfg.BK] :=
    ⟨fun x => (("A_ptr" : RegionName), (rows x.1).val * cfg.sam + x.2.1.val * cfg.sak)⟩
  let obnTile : Tile .int [1] := ⟨fun _ => (0 : Int)⟩
  let bP : Tile .ptr [cfg.BK, 1] :=
    ⟨fun x => (("B_ptr" : RegionName), expertId * cfg.sbe + x.1.val * cfg.sbk)⟩
  let acc0 : Tile .real [2, 1] := ⟨fun _ => some (0 : ℝ)⟩
  let p1 := sS.setReg "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))
  let p2 := p1.setReg "offs_m" .int [2] omTile
  let p3 := p2.setReg "offs_gather_a" .int [2] gathTile
  let p4 := p3.setReg "token_mask" .bool [2] tmTile
  let p5 := p4.setReg "offs_k" .nat [cfg.BK] okTile
  let p6 := p5.setReg "a_ptrs" .ptr [2, cfg.BK] aP
  let p7 := p6.setReg "offs_bn" .int [1] obnTile
  let p8 := p7.setReg "offs_be" .int [] (Tile.scalar (expertId : Int))
  let p9 := p8.setReg "b_ptrs" .ptr [cfg.BK, 1] bP
  let sp := p9.setReg "accumulator" .real [2, 1] acc0
  have hp1 : stepStmt (gemmPrefix2Nonpersist cfg)[0]! sS = some p1 := by
    apply stepStmt_assign_eq_some
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_zero, ev_where, ev_lt, ev_castNatToInt,
      evalOp_constNat, evalOp_sub, evalOp_mul, evalOp_ref, hsS_nbn, hsS_gid.1, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hp2 : stepStmt (gemmPrefix2Nonpersist cfg)[1]! p1 = some p2 := by
    apply stepStmt_assign_eq_some
    have hpm : p1.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) := by
      simp (disch := decide) only [p1, BlockState.setReg_ne_name, hsS_pidm]
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero, evalOp_add,
      evalOp_mul, evalOp_ref, hpm, ev_castNatToInt, evalOp_constNat, evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    show (j.val : Int) * (2 : Int) + (i.val : Int) = ((2 * j.val + i.val : Nat) : Int); push_cast; ring
  have hp3 : stepStmt (gemmPrefix2Nonpersist cfg)[2]! p2 = some p3 := by
    apply stepStmt_assign_eq_some
    have hom : p2.regs .int [2] "offs_m" = some omTile := BlockState.setReg_same ..
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      ev_load_int_region, ev_castIntToNat, evalOp_ref, hom, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    show p2.readMemValue .int "gather_index_ptr" (((2 * j.val + i.val : Nat) : Int).toNat) = ((rows i).val : Int)
    rw [Int.toNat_natCast]
    have hmem2 : p2.mem = s1.mem := hsS_mem
    have : p2.readMemValue .int "gather_index_ptr" (2 * j.val + i.val) = i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hmem2]
    rw [this]; exact hgath i
  have hp4 : stepStmt (gemmPrefix2Nonpersist cfg)[3]! p3 = some p4 := by
    apply stepStmt_assign_eq_some
    have hg3 : p3.regs .int [2] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    have hM3 : p3.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by
      simp (disch := decide) only [p3, p2, p1, BlockState.setReg_ne_name, hsS_M]
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      ev_lt, evalOp_ref, hg3, hM3, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hlt := (rows i).isLt
    show decide (((rows i).val : Int) < 4) = Bool.true; simp only [decide_eq_true_eq]; omega
  have hp5 : stepStmt (gemmPrefix2Nonpersist cfg)[4]! p4 = some p5 := by
    apply stepStmt_assign_eq_some; exact evalOp_arange cfg.BK p4
  have hp6 : stepStmt (gemmPrefix2Nonpersist cfg)[5]! p5 = some p6 := by
    apply stepStmt_assign_eq_some
    have hg3 : p3.regs .int [2] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    have hg5 : p5.regs .int [2] "offs_gather_a" = some gathTile := by
      simp (disch := decide) only [p5, p4, BlockState.setReg_ne_name, hg3]
    have hok5 : p5.regs .nat [cfg.BK] "offs_k" = some okTile := BlockState.setReg_same ..
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_expand_col,
      ev_cni_row, evalOp_ref, hg5, hok5, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, t, ⟨⟩⟩
    show (("A_ptr" : RegionName), 0 + (((rows i).val : Int) * (cfg.sam : Int) + (t.val : Int) * (cfg.sak : Int)).toNat) = _
    rw [Nat.zero_add, toNat_eq (y := (rows i).val * cfg.sam + t.val * cfg.sak) (by push_cast; ring)]
  have hp7 : stepStmt (gemmPrefix2Nonpersist cfg)[6]! p6 = some p7 := by
    apply stepStmt_assign_eq_some
    have hpn6 : p6.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) := by
      simp (disch := decide) only [p6, p5, p4, p3, p2, p1, BlockState.setReg_ne_name, hsS_pidn]
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      eval_truncMod, ev_guardedInt (d := .constInt 1) (s := p6) (x := 1) (by decide) (ev_constInt ..),
      evalOp_add, evalOp_mul, evalOp_ref, hpn6, ev_constInt, ev_castNatToInt,
      evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨c, ⟨⟩⟩
    have hc : c.val = 0 := Nat.lt_one_iff.mp c.isLt
    show Int.tmod (0 * 1 + (c.val : Int)) 1 = 0; simp [hc]
  have hp8 : stepStmt (gemmPrefix2Nonpersist cfg)[7]! p7 = some p8 := by
    apply stepStmt_assign_eq_some
    have hpm7 : p7.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) := by
      simp (disch := decide) only [p7, p6, p5, p4, p3, p2, p1, BlockState.setReg_ne_name, hsS_pidm]
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      ev_load_int_region, ev_castIntToNat, evalOp_ref, hpm7, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show p7.readMemValue .int "expert_index_ptr" ((j.val : Int).toNat) = (expertId : Int)
    rw [Int.toNat_natCast]
    have hmem7 : p7.mem = s1.mem := hsS_mem
    have : p7.readMemValue .int "expert_index_ptr" j.val = i32MemVal s1 "expert_index_ptr" j.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hmem7]
    rw [this]; exact hexp
  have hp9 : stepStmt (gemmPrefix2Nonpersist cfg)[8]! p8 = some p9 := by
    apply stepStmt_assign_eq_some
    have hbe8 : p8.regs .int [] "offs_be" = some (Tile.scalar (expertId : Int)) := BlockState.setReg_same ..
    have hok5 : p5.regs .nat [cfg.BK] "offs_k" = some okTile := BlockState.setReg_same ..
    have hok8 : p8.regs .nat [cfg.BK] "offs_k" = some okTile := by
      simp (disch := decide) only [p8, p7, p6, BlockState.setReg_ne_name, hok5]
    have hbn7 : p7.regs .int [1] "offs_bn" = some obnTile := BlockState.setReg_same ..
    have hbn8 : p8.regs .int [1] "offs_bn" = some obnTile := by
      simp (disch := decide) only [p8, BlockState.setReg_ne_name, hbn7]
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_cni_col,
      ev_expand_row, evalOp_ref, hbe8, hok8, hbn8, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, c, ⟨⟩⟩
    show (("B_ptr" : RegionName), 0 + ((expertId : Int) * (cfg.sbe : Int) +
      (t.val : Int) * (cfg.sbk : Int) + (0 : Int) * (cfg.sbn : Int)).toNat) = _
    rw [Nat.zero_add, toNat_eq (y := expertId * cfg.sbe + t.val * cfg.sbk) (by push_cast; ring)]
  have hp10 : stepStmt (gemmPrefix2Nonpersist cfg)[9]! p9 = some sp := by
    apply stepStmt_assign_eq_some; rw [ev_full, evalOp_const]; rfl
  have hpre2_step : stepStmts (gemmPrefix2Nonpersist cfg) sS = some sp := by
    simp only [gemmPrefix2Nonpersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hp1 hp2 hp3 hp4 hp5 hp6 hp7 hp8 hp9 hp10
    unfold gemmPrefix2Nonpersist
    rw [stepStmts_cons_some hp1, stepStmts_cons_some hp2, stepStmts_cons_some hp3,
        stepStmts_cons_some hp4, stepStmts_cons_some hp5, stepStmts_cons_some hp6,
        stepStmts_cons_some hp7, stepStmts_cons_some hp8, stepStmts_cons_some hp9,
        stepStmts_cons_some hp10]
    exact stepStmts.nil
  have hpre_step : stepStmts (gemmSwizzleStmts ++ gemmPrefix2Nonpersist cfg) s1 = some sp := by
    rw [stepStmts_append_some hsS_step, hpre2_step]
  have hpre_foot := gemmPrefix2Nonpersist_foot cfg sS
  -- Execute K-loop
  have hsp_tm : sp.regs .bool [2] "token_mask" = some tmTile := by
    have h4 : p4.regs .bool [2] "token_mask" = some tmTile := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, p7, p6, p5, BlockState.setReg_ne_name, h4]
  have hsp_ok : sp.regs .nat [cfg.BK] "offs_k" = some okTile := by
    have h5 : p5.regs .nat [cfg.BK] "offs_k" = some okTile := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, p7, p6, BlockState.setReg_ne_name, h5]
  have hsp_aP : sp.regs .ptr [2, cfg.BK] "a_ptrs" = some aP := by
    have h6 : p6.regs .ptr [2, cfg.BK] "a_ptrs" = some aP := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, p7, BlockState.setReg_ne_name, h6]
  have hsp_bP : sp.regs .ptr [cfg.BK, 1] "b_ptrs" = some bP := by
    have h9 : p9.regs .ptr [cfg.BK, 1] "b_ptrs" = some bP := BlockState.setReg_same ..
    simp (disch := decide) only [sp, BlockState.setReg_ne_name, h9]
  have hsp_acc : sp.regs .real [2, 1] "accumulator" = some acc0 := BlockState.setReg_same ..
  have hI0 : KLoopInv Bool.false sp cfg (fun i => (rows i).val) expertId aP bP 0 sp := by
    refine ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, ?_, ?_, acc0, hsp_acc, fun _ => by simp [acc0]⟩
    · rw [Nat.zero_mul, shiftPtr_zero]; exact hsp_aP
    · rw [Nat.zero_mul, shiftPtr_zero]; exact hsp_bP
  obtain ⟨sL, hsL_aux, hIL⟩ := forRangeInt_run (kLoopBody Bool.false cfg.BK cfg.K cfg.sak cfg.sbk) (cdiv cfg.K cfg.BK)
    (KLoopInv Bool.false sp cfg (fun i => (rows i).val) expertId aP bP)
    (fun n s hn hI => kLoop_iter_step Bool.false sp cfg (fun i => (rows i).val) expertId aP bP
      hsp_tm hsp_ok (fun _ _ => rfl) (fun _ => rfl) n hn s hI)
    (cdiv cfg.K cfg.BK) 0 sp (by omega) hI0
  let loopStmt := Stmt.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
    (kStopOp cfg.BK cfg.K) (.constNat 1) (kLoopBody Bool.false cfg.BK cfg.K cfg.sak cfg.sbk)
  have hloop_step : stepStmt loopStmt sp = some sL := by
    unfold loopStmt stepStmt
    have h0 : evalOp (Op.constNat 0).castNatToInt sp = some (Tile.scalar (0 : Int)) := by
      rw [ev_castNatToInt, evalOp_constNat]; rfl
    rw [h0, ev_kStopOp sp cfg.BK cfg.K cfg.hBK cfg.hK32, evalOp_constNat]
    simpa using hsL_aux
  have hloop_foot := kLoop_foot Bool.false cfg.BK cfg.K cfg.sak cfg.sbk sp
    ⟨⟨aP, hsp_aP, fun _ => rfl⟩, ⟨bP, hsp_bP, fun _ => rfl⟩⟩
  obtain ⟨hsL_mem, hsL_pids, hsL_undef, hsL_np, hsL_fr, _, _, accL, haccL_reg, haccL_val⟩ := hIL
  have hsL_lane : ∀ i : Fin 2, accL.data (i, ⟨0, by decide⟩, PUnit.unit) =
      some (laneGemmSum Bool.false s1 cfg (rows i).val expertId) := by
    intro i; rw [haccL_val i]; congr 1
    unfold laneGemmSum
    have hsp_mem : sp.mem = s1.mem := hsS_mem
    have hsp_undef : sp.undef = s1.undef := hsS_undef
    refine Finset.sum_congr rfl fun t _ => ?_
    simp only [laneA, laneB, fp16MemVal_congr hsp_mem, hsp_undef]
  -- Suffix execution
  have hsL_guard : GemmProdGuard sL := by
    have hgid : HasReg sp "group_id" .int [] (Tile.scalar (0 : Int)) :=
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) hsS_gid)))))))))
    have hnbm' : HasReg sp "num_block_m" .int [] (Tile.scalar (2 : Int)) :=
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) hsS_nbm)))))))))
    have htntg : HasReg sp "tiles_n_this_group" .int [] (Tile.scalar (1 : Int)) :=
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_same ..)))))))))
    refine ⟨⟨(hsL_fr _ _ _ (by decide)).trans hgid.1, fun dt sh hne => (hsL_fr _ _ _ (by decide)).trans (hgid.2 dt sh hne)⟩,
            ⟨(hsL_fr _ _ _ (by decide)).trans hnbm'.1, fun dt sh hne => (hsL_fr _ _ _ (by decide)).trans (hnbm'.2 dt sh hne)⟩,
            ⟨(hsL_fr _ _ _ (by decide)).trans htntg.1, fun dt sh hne => (hsL_fr _ _ _ (by decide)).trans (htntg.2 dt sh hne)⟩⟩
  have hsL_pidn : sL.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) :=
    (hsL_fr _ _ _ (by decide)).trans (by simp (disch := decide) only [sp, p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg_ne_name, hsS_pidn])
  have hsL_gath : sL.regs .int [2] "offs_gather_a" = some gathTile := by
    have hg3 : p3.regs .int [2] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    exact (hsL_fr _ _ _ (by decide)).trans (by simp (disch := decide) only [sp, p9, p8, p7, p6, p5, p4, BlockState.setReg_ne_name, hg3])
  have hsL_tm : sL.regs .bool [2] "token_mask" = some tmTile := (hsL_fr _ _ _ (by decide)).trans hsp_tm
  let ocnTile : Tile .int [1] := ⟨fun _ => (0 : Int)⟩
  let cPtrsTile : Tile .ptr [2, 1] := ⟨fun x => (("input" : RegionName), (rows x.1).val)⟩
  let cMaskTile : Tile .bool [2, 1] := ⟨fun _ => Bool.true⟩
  let u0 := sL.setReg "offs_cn" .int [1] ocnTile
  let u1 := u0.setReg "c_ptrs" .ptr [2, 1] cPtrsTile
  let u2 := u1.setReg "c_mask" .bool [2, 1] cMaskTile
  have hsu0 : stepStmt (gemmSuffixNonpersist cfg)[0]! sL = some u0 := by
    apply stepStmt_assign_eq_some
    simp only [gemmSuffixNonpersist, List.getElem!_cons_zero, evalOp_add, evalOp_mul, evalOp_ref,
      hsL_pidn, ev_castNatToInt, evalOp_constNat, evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨c, ⟨⟩⟩
    have hc : c.val = 0 := Nat.lt_one_iff.mp c.isLt
    show (0 : Int) * 1 + (c.val : Int) = 0; simp [hc]
  have hsu1 : stepStmt (gemmSuffixNonpersist cfg)[1]! u0 = some u1 := by
    apply stepStmt_assign_eq_some
    have hg : u0.regs .int [2] "offs_gather_a" = some gathTile := by simp (disch := decide) only [u0, BlockState.setReg_ne_name, hsL_gath]
    have hc : u0.regs .int [1] "offs_cn" = some ocnTile := BlockState.setReg_same ..
    simp only [gemmSuffixNonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero, evalOp_ptrAdd,
      evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_expand_col, ev_expand_row,
      evalOp_ref, hg, hc, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, c, ⟨⟩⟩
    show (("input" : RegionName), 0 + (((rows i).val : Int) * 1 + (0 : Int) * 1).toNat) = _
    rw [Nat.zero_add, toNat_eq (y := (rows i).val) (by omega)]
  have hsu2 : stepStmt (gemmSuffixNonpersist cfg)[2]! u1 = some u2 := by
    apply stepStmt_assign_eq_some
    have htm : u1.regs .bool [2] "token_mask" = some tmTile := by simp (disch := decide) only [u1, u0, BlockState.setReg_ne_name, hsL_tm]
    have hc0 : u0.regs .int [1] "offs_cn" = some ocnTile := BlockState.setReg_same ..
    have hc : u1.regs .int [1] "offs_cn" = some ocnTile := by simp (disch := decide) only [u1, BlockState.setReg_ne_name, hc0]
    simp only [gemmSuffixNonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero, ev_boolAnd,
      ev_expand_col, ev_lt, ev_expand_row, evalOp_ref, htm, hc, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨i, c, ⟨⟩⟩; fin_cases i <;> fin_cases c <;> decide
  have hu2_mem : u2.mem = s1.mem := hsL_mem.trans hsS_mem
  have hu2_pids : u2.pids = s1.pids := hsL_pids.trans hsS_pids
  have hu2_undef : u2.undef = s1.undef := hsL_undef.trans hsS_undef
  have hu2_np : u2.numPids = s1.numPids := hsL_np.trans hsS_np
  have hu2_acc : u2.regs .real [2, 1] "accumulator" = some accL := by
    simp (disch := decide) only [u2, u1, u0, BlockState.setReg_ne_name, haccL_reg]
  have hu2_gath : u2.regs .int [2] "offs_gather_a" = some gathTile := by
    simp (disch := decide) only [u2, u1, u0, BlockState.setReg_ne_name, hsL_gath]
  have hu2_tm : u2.regs .bool [2] "token_mask" = some tmTile := by
    simp (disch := decide) only [u2, u1, u0, BlockState.setReg_ne_name, hsL_tm]
  have hu2_guard : GemmProdGuard u2 :=
    ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.1)),
     hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.2.1)),
     hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.2.2))⟩
  have hu2_cp : u2.regs .ptr [2, 1] "c_ptrs" = some cPtrsTile := by
    have hc1 : u1.regs .ptr [2, 1] "c_ptrs" = some cPtrsTile := BlockState.setReg_same ..
    simp (disch := decide) only [u2, BlockState.setReg_ne_name, hc1]
  have hu2_cm : u2.regs .bool [2, 1] "c_mask" = some cMaskTile := BlockState.setReg_same ..
  -- Optional A_scale_ptr branch
  obtain ⟨u3, accScaled, hsu3, hu3_mem, hu3_pids, hu3_undef, hu3_np, hu3_acc, hu3_acc_val,
      hu3_guard, hu3_cp, hu3_cm, hf3_r, hf3_w⟩ :
      ∃ (u3 : BlockState) (accScaled : Tile .real [2, 1]),
        stepStmt (gemmSuffixNonpersist cfg)[3]! u2 = some u3 ∧
        u3.mem = s1.mem ∧ u3.pids = s1.pids ∧ u3.undef = s1.undef ∧ u3.numPids = s1.numPids ∧
        u3.regs .real [2, 1] "accumulator" = some accScaled ∧
        (∀ i : Fin 2, accScaled.data (i, ⟨0, by decide⟩, PUnit.unit) =
          some (scaledLaneGemmVal Bool.false s1 cfg (rows i).val expertId)) ∧
        GemmProdGuard u3 ∧
        u3.regs .ptr [2, 1] "c_ptrs" = some cPtrsTile ∧
        u3.regs .bool [2, 1] "c_mask" = some cMaskTile ∧
        (stmtFoot (gemmSuffixNonpersist cfg)[3]! u2).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
        (stmtFoot (gemmSuffixNonpersist cfg)[3]! u2).2 = ∅ := by
    by_cases hsc : cfg.hasScale = Bool.true
    · let scTile : Tile .real [2, 1] := ⟨fun x => some (fp32MemVal s1 "A_scale_ptr" (rows x.1).val)⟩
      let u2a := u2.setReg "__veritile_load_0" .real [2, 1] scTile
      let accS : Tile .real [2, 1] := Tile.bop NumericDType.real.mul Broadcast.nil.consR.consSame accL scTile
      let u2b := u2a.setReg "accumulator" .real [2, 1] accS
      have hcond : evalOp (.constBool cfg.hasScale) u2 = some (Tile.scalar Bool.true) := by rw [ev_constBool, hsc]
      have hl0 : stepStmt (.assign .real [2, 1] "__veritile_load_0"
          (.load .real (.region (Region.cast ("A_scale_ptr" : RegionName))
            (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")).castIntToNat)
            (.mask (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask"))))) u2 = some u2a := by
        apply stepStmt_assign_eq_some
        have hoff_sc : @evalOp .nat [2, 1] ((Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")).castIntToNat) u2 =
            some ⟨fun x => ((rows x.1).val : Int).toNat⟩ := by
          change @evalOp .nat (TileShape.insertAxis [2] ⟨1, by simp⟩ 1) _ u2 = _
          rw [ev_castIntToNat, evalOp_expandDim, evalOp_ref, hu2_gath]; rfl
        have hmsk_sc : @evalOp .bool [2, 1] (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask")) u2 =
            some ⟨fun _ => Bool.true⟩ := by rw [ev_expand_col, evalOp_ref, hu2_tm]; rfl
        rw [ev_load_real_region_mask, hoff_sc, hmsk_sc]
        simp only [Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨i, c, ⟨⟩⟩
        show (if Bool.true then u2.readMemValue .real "A_scale_ptr" (((rows i).val : Int).toNat)
              else FloatDType.real.ofReal (u2.undef "A_scale_ptr" (((rows i).val : Int).toNat))) =
          some (fp32MemVal s1 "A_scale_ptr" (rows i).val)
        simp only [↓reduceIte, Int.toNat_natCast, readMemValue_real, fp32MemVal_congr hu2_mem]
      have hm0 : stepStmt (.assign .real [2, 1] "accumulator"
          (.mul .real Broadcast.nil.consR.consSame (.ref .real [2, 1] "accumulator")
            (.ref .real [2, 1] "__veritile_load_0"))) u2a = some u2b := by
        apply stepStmt_assign_eq_some
        have hacc2a : u2a.regs .real [2, 1] "accumulator" = some accL := by
          simp (disch := decide) only [u2a, BlockState.setReg_ne_name, hu2_acc]
        have hsc2a : u2a.regs .real [2, 1] "__veritile_load_0" = some scTile := BlockState.setReg_same ..
        simp only [evalOp_mul, evalOp_ref, hacc2a, hsc2a, Option.bind_eq_bind, Option.bind_some]; rfl
      refine ⟨u2b, accS, ?_, hu2_mem, hu2_pids, hu2_undef, hu2_np, BlockState.setReg_same .., ?_, ?_, ?_, ?_, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) u2 = some u2b
        simp only [stepStmt, hcond, Option.bind_some, Tile.scalar, ↓reduceIte]
        rw [stepStmts_cons_some hl0, stepStmts_cons_some hm0]; exact stepStmts.nil
      · intro i
        show WithBot.realMul (accL.data (i, ⟨0, by decide⟩, PUnit.unit))
          (some (fp32MemVal s1 "A_scale_ptr" (rows i).val)) = _
        rw [hsL_lane i]; simp [scaledLaneGemmVal, hsc, WithBot.realMul]
      · exact ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu2_guard.1),
               hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu2_guard.2.1),
               hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu2_guard.2.2)⟩
      · simp (disch := decide) only [u2b, u2a, BlockState.setReg_ne_name, hu2_cp]
      · simp (disch := decide) only [u2b, u2a, BlockState.setReg_ne_name, hu2_cm]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).1 ⊆ _
        simp only [stmtFoot, hcond, Tile.scalar, ↓reduceIte, Foot.seq, opReads, Set.empty_union]
        rw [stmtsFoot_cons_some hl0, stmtsFoot_cons_some hm0]
        intro x hx
        simp only [stmtsFoot, Foot.seq, stmtFoot, opReads, memReads, maskReads, accessCells,
          opReads_cin_col, opReads_expand_col, Set.union_empty, Set.empty_union, Set.mem_setOf_eq] at hx
        obtain ⟨_, _, _, _, rfl⟩ := hx
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).2 = ∅
        simp only [stmtFoot, hcond, Tile.scalar, ↓reduceIte, Foot.seq]
        rw [stmtsFoot_cons_some hl0, stmtsFoot_cons_some hm0]
        simp [stmtsFoot, Foot.seq, stmtFoot]
    · have hscf : cfg.hasScale = Bool.false := by cases h : cfg.hasScale <;> simp_all
      have hcond : evalOp (.constBool cfg.hasScale) u2 = some (Tile.scalar Bool.false) := by rw [ev_constBool, hscf]
      refine ⟨u2, accL, ?_, hu2_mem, hu2_pids, hu2_undef, hu2_np, hu2_acc, ?_, hu2_guard, hu2_cp, hu2_cm, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) u2 = some u2
        unfold stepStmt; rw [hcond]; rfl
      · intro i; rw [hsL_lane i]; simp [scaledLaneGemmVal, hscf]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).1 ⊆ _
        unfold stmtFoot; rw [hcond]; simp only [Tile.scalar, Bool.false_eq_true, ↓reduceIte, Foot.seq, opReads, Set.empty_union, Set.union_empty]; exact Set.empty_subset _
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) u2).2 = ∅
        unfold stmtFoot; rw [hcond]; simp only [Tile.scalar, Bool.false_eq_true, ↓reduceIte, Foot.seq, Set.empty_union]
  -- Cast FP32 → FP16
  let v0 := scaledLaneGemmVal Bool.false s1 cfg (rows 0).val expertId
  let v1 := scaledLaneGemmVal Bool.false s1 cfg (rows 1).val expertId
  let accF : Tile .fp16 [2, 1] := ⟨fun x => FloatDType.fp16.ofReal (if x.1.val = 0 then v0 else v1)⟩
  let u4 := u3.setReg "accumulator" .fp16 [2, 1] accF
  have hsu4 : stepStmt (gemmSuffixNonpersist cfg)[4]! u3 = some u4 := by
    dsimp only [gemmSuffixNonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero]
    apply stepStmt_assign_eq_some
    refine (evalOp_castFloat .real .fp16 (Op.withPrecision .real .fp32 (.ref .real [2, 1] "accumulator")) u3).trans ?_
    rw [ev_withPrecision, evalOp_ref, hu3_acc]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, c, ⟨⟩⟩
    have hc : c = ⟨0, by decide⟩ := Subsingleton.elim _ _
    subst hc
    fin_cases i
    · show FloatDType.cast .real .fp16 (accScaled.data (0, ⟨0, by decide⟩, PUnit.unit)) = _
      rw [hu3_acc_val 0]; rfl
    · show FloatDType.cast .real .fp16 (accScaled.data (1, ⟨0, by decide⟩, PUnit.unit)) = _
      rw [hu3_acc_val 1]; rfl
  -- Store 2 rows to "input"
  have hu4_cp : u4.regs .ptr [2, 1] "c_ptrs" = some cPtrsTile := by
    simp (disch := decide) only [u4, BlockState.setReg_ne_name, hu3_cp]
  have hu4_cm : u4.regs .bool [2, 1] "c_mask" = some cMaskTile := by
    simp (disch := decide) only [u4, BlockState.setReg_ne_name, hu3_cm]
  have hu4_acc : u4.regs .fp16 [2, 1] "accumulator" = some accF := BlockState.setReg_same ..
  obtain ⟨u5, hsu5, hu5_regs, hu5_pids, hu5_undef, hu5_np, hu5_r0, hu5_r1, hu5_fr, hf5⟩ :=
    step_store_input_2rows u4 rows hneq v0 v1 hu4_cp hu4_cm hu4_acc
  -- site0 args
  have hu5_guard : GemmProdGuard u5 := by
    have hu4_g : GemmProdGuard u4 :=
      ⟨hasReg_setReg_ne _ (by decide) hu3_guard.1, hasReg_setReg_ne _ (by decide) hu3_guard.2.1,
       hasReg_setReg_ne _ (by decide) hu3_guard.2.2⟩
    rcases hu4_g with ⟨h1, h2, h3⟩
    exact ⟨⟨hu5_regs ▸ h1.1, fun dt sh hne => hu5_regs ▸ h1.2 dt sh hne⟩,
           ⟨hu5_regs ▸ h2.1, fun dt sh hne => hu5_regs ▸ h2.2 dt sh hne⟩,
           ⟨hu5_regs ▸ h3.1, fun dt sh hne => hu5_regs ▸ h3.2 dt sh hne⟩⟩
  let u6 := u5.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))
  let s2 := u6.setReg "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))
  have hsu6 : stepStmt (gemmSuffixNonpersist cfg)[6]! u5 = some u6 := by
    apply stepStmt_assign_eq_some
    simp only [gemmSuffixNonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_ref, hu5_guard.1.1,
      Option.bind_eq_bind, Option.bind_some]; rfl
  have hsu7 : stepStmt (gemmSuffixNonpersist cfg)[7]! u6 = some s2 := by
    apply stepStmt_assign_eq_some
    simp only [gemmSuffixNonpersist, List.getElem!_cons_succ, List.getElem!_cons_zero, ev_constInt]
  have hsuf_step : stepStmts (gemmSuffixNonpersist cfg) sL = some s2 := by
    simp only [gemmSuffixNonpersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hsu0 hsu1 hsu2 hsu3 hsu4 hsu6 hsu7
    unfold gemmSuffixNonpersist
    rw [stepStmts_cons_some hsu0, stepStmts_cons_some hsu1, stepStmts_cons_some hsu2,
        stepStmts_cons_some hsu3, stepStmts_cons_some hsu4, stepStmts_cons_some hsu5,
        stepStmts_cons_some hsu6, stepStmts_cons_some hsu7]
    exact stepStmts.nil
  have hsuf_foot_r : (stmtsFoot (gemmSuffixNonpersist cfg) sL).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} := by
    have hf0 : (stmtFoot (gemmSuffixNonpersist cfg)[0]! sL).1 = ∅ := by simp [gemmSuffixNonpersist, stmtFoot, opReads]
    have hf1 : (stmtFoot (gemmSuffixNonpersist cfg)[1]! u0).1 = ∅ := by
      simp [gemmSuffixNonpersist, stmtFoot, opReads, opReads_castIntToNat_eq]
      constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads])
    have hf2 : (stmtFoot (gemmSuffixNonpersist cfg)[2]! u1).1 = ∅ := by
      simp [gemmSuffixNonpersist, stmtFoot, opReads]
      constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads])
    have hf4 : (stmtFoot (gemmSuffixNonpersist cfg)[4]! u3).1 = ∅ := by
      simp [gemmSuffixNonpersist, stmtFoot, opReads, opReads_castFloat_fp16, opReads_withPrecision_real]
    have hf6 : (stmtFoot (gemmSuffixNonpersist cfg)[6]! u5).1 = ∅ := by
      simp [gemmSuffixNonpersist, stmtFoot, opReads, opReads_castIntToNat_eq]
    have hf7 : (stmtFoot (gemmSuffixNonpersist cfg)[7]! u6).1 = ∅ := by
      simp [gemmSuffixNonpersist, stmtFoot, opReads]
    simp only [gemmSuffixNonpersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hsu0 hsu1 hsu2 hsu3 hsu4 hsu6 hsu7 hf0 hf1 hf2 hf3_r hf4 hf6 hf7
    unfold gemmSuffixNonpersist
    rw [stmtsFoot_cons_some hsu0, stmtsFoot_cons_some hsu1, stmtsFoot_cons_some hsu2,
        stmtsFoot_cons_some hsu3, stmtsFoot_cons_some hsu4, stmtsFoot_cons_some hsu5,
        stmtsFoot_cons_some hsu6, stmtsFoot_cons_some hsu7]
    simp only [Foot.seq, stmtsFoot, hf0, hf1, hf2, hf4, hf5, hf6, hf7, Set.empty_union, Set.union_empty]
    exact hf3_r
  have hsuf_foot_w : (stmtsFoot (gemmSuffixNonpersist cfg) sL).2 =
      {(("input" : RegionName), (rows 0).val), (("input" : RegionName), (rows 1).val)} := by
    simp only [gemmSuffixNonpersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hsu0 hsu1 hsu2 hsu3 hsu4 hsu6 hsu7 hf3_w
    unfold gemmSuffixNonpersist
    rw [stmtsFoot_cons_some hsu0, stmtsFoot_cons_some hsu1, stmtsFoot_cons_some hsu2,
        stmtsFoot_cons_some hsu3, stmtsFoot_cons_some hsu4, stmtsFoot_cons_some hsu5,
        stmtsFoot_cons_some hsu6, stmtsFoot_cons_some hsu7]
    simp only [Foot.seq, stmtsFoot, hf3_w, hf5, Set.empty_union, Set.union_empty]
    simp only [stmtFoot, Set.empty_union, Set.union_empty]
  refine ⟨s2, ?_, hu5_pids.trans hu3_pids, hu5_undef.trans hu3_undef, hu5_np.trans hu3_np,
      ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu5_guard.1),
       hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu5_guard.2.1),
       hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu5_guard.2.2)⟩,
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_same ..), hasReg_setReg_same .., ?_, ?_, ?_, ?_⟩
  · rw [gemmActiveStmts_nonpersist_eq, stepStmts_append_some hpre_step, stepStmts_cons_some hloop_step, hsuf_step]
  · intro i; fin_cases i
    · exact hu5_r0
    · exact hu5_r1
  · intro reg off hnot; exact (hu5_fr reg off hnot).trans (congrFun (congrFun hu3_mem reg) off)
  · rw [gemmActiveStmts_nonpersist_eq, stmtsFoot_append_some hpre_step, stmtsFoot_append_some hsS_step,
        stmtsFoot_cons_some hloop_step, hsS_foot]
    simp only [Foot.seq, Set.empty_union]
    exact Set.union_subset hpre_foot.1 (Set.union_subset hloop_foot.1 hsuf_foot_r)
  · rw [gemmActiveStmts_nonpersist_eq, stmtsFoot_append_some hpre_step, stmtsFoot_append_some hsS_step,
        stmtsFoot_cons_some hloop_step, hsS_foot]
    simp only [Foot.seq, loopStmt, hpre_foot.2, hloop_foot.2, hsuf_foot_w, Set.empty_union]

set_option maxHeartbeats 800000 in
/-- Exact symbolic execution and read/write footprints of `gemmActiveStmts true cfg`
(persistent single-tile `moe_gather_rs_grouped_gemm_persistent_kernel`,
`moe_reduce_rs_fixed.py:288-330` with `other=0.0` on masked loads). -/
theorem gemmActive_persist_run (cfg : D4GemmConfig) (j : Fin 2) (s1 : BlockState)
    (hsm : s1.regs .nat [] "sm_id" = some (Tile.scalar j.val))
    (hM : s1.regs .int [] "M" = some (Tile.scalar (4 : Int)))
    (hnbm : HasReg s1 "num_block_m" .int [] (Tile.scalar (2 : Int)))
    (hnbn : s1.regs .int [] "num_block_n" = some (Tile.scalar (1 : Int)))
    (rows : Fin 2 → Fin 4) (hneq : rows 0 ≠ rows 1)
    (hgath : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int))
    (expertId : Nat)
    (hexp : i32MemVal s1 "expert_index_ptr" j.val = (expertId : Int)) :
    ∃ s2, stepStmts (gemmActiveStmts Bool.true cfg) s1 = some s2 ∧
      s2.pids = s1.pids ∧ s2.undef = s1.undef ∧ s2.numPids = s1.numPids ∧
      GemmProdGuard s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ i : Fin 2, s2.mem "input" (rows i).val =
        fp16Cell (scaledLaneGemmVal Bool.true s1 cfg (rows i).val expertId)) ∧
      (∀ reg off, ¬ (reg = "input" ∧ (off = (rows 0).val ∨ off = (rows 1).val)) →
        s2.mem reg off = s1.mem reg off) ∧
      (stmtsFoot (gemmActiveStmts Bool.true cfg) s1).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmActiveStmts Bool.true cfg) s1).2 =
        {(("input" : RegionName), (rows 0).val), (("input" : RegionName), (rows 1).val)} := by
  let s1a := s1.setReg "pid" .nat [] (Tile.scalar j.val)
  have hs1a_step : stepStmts [.assign .nat [] "pid" (.ref .nat [] "sm_id")] s1 = some s1a := by
    have hst : stepStmt (.assign .nat [] "pid" (.ref .nat [] "sm_id")) s1 = some s1a := by
      apply stepStmt_assign_eq_some; rw [evalOp_ref, hsm]
    rw [stepStmts_cons_some hst]; exact stepStmts.nil
  have hs1a_foot : stmtsFoot [.assign .nat [] "pid" (.ref .nat [] "sm_id")] s1 = (∅, ∅) := by
    apply stmtsFoot_of_pure_assigns; intro st hm t; simp at hm; subst hm; simp [stmtFoot, opReads]
  obtain ⟨sS, hsS_step, hsS_mem, hsS_pids, hsS_undef, hsS_np, hsS_M, hsS_nbm, hsS_nbn,
      hsS_pidm, hsS_pidn, hsS_gid, hsS_foot⟩ :=
    gemmSwizzle_run j s1a (BlockState.setReg_same ..)
      (by simp (disch := decide) only [s1a, BlockState.setReg_ne_name, hM])
      (hasReg_setReg_ne _ (by decide) hnbm)
      (by simp (disch := decide) only [s1a, BlockState.setReg_ne_name, hnbn])
  -- Execute gemmPrefix2Persist
  let gathTile : Tile .int [2] := Tile.vec fun i => ((rows i).val : Int)
  let omTile : Tile .int [2] := Tile.vec fun i => ((2 * j.val + i.val : Nat) : Int)
  let tmTile : Tile .bool [2] := ⟨fun _ => Bool.true⟩
  let okTile : Tile .nat [cfg.BK] := Tile.vec fun t => t.val
  let aP : Tile .ptr [2, cfg.BK] :=
    ⟨fun x => (("A_ptr" : RegionName), (rows x.1).val * cfg.sam + x.2.1.val * cfg.sak)⟩
  let obnTile : Tile .int [1] := ⟨fun _ => (0 : Int)⟩
  let bP : Tile .ptr [cfg.BK, 1] :=
    ⟨fun x => (("B_ptr" : RegionName), expertId * cfg.sbe + x.1.val * cfg.sbk)⟩
  let acc0 : Tile .real [2, 1] := ⟨fun _ => some (0 : ℝ)⟩
  let p1 := sS.setReg "tiles_n_this_group" .int [] (Tile.scalar (1 : Int))
  let p2 := p1.setReg "offs_m" .int [2] omTile
  let p3 := p2.setReg "offs_gather_a" .int [2] gathTile
  let p4 := p3.setReg "token_mask" .bool [2] tmTile
  let p5 := p4.setReg "offs_be" .int [] (Tile.scalar (expertId : Int))
  let p6 := p5.setReg "offs_k" .nat [cfg.BK] okTile
  let p7 := p6.setReg "a_ptrs" .ptr [2, cfg.BK] aP
  let p8 := p7.setReg "offs_bn" .int [1] obnTile
  let p9 := p8.setReg "b_ptrs" .ptr [cfg.BK, 1] bP
  let sp := p9.setReg "accumulator" .real [2, 1] acc0
  have hp1 : stepStmt (gemmPrefix2Persist cfg)[0]! sS = some p1 := by
    apply stepStmt_assign_eq_some
    simp only [gemmPrefix2Persist, List.getElem!_cons_zero, ev_where, ev_lt, ev_castNatToInt,
      evalOp_constNat, evalOp_sub, evalOp_mul, evalOp_ref, hsS_nbn, hsS_gid.1, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨⟩; decide
  have hp2 : stepStmt (gemmPrefix2Persist cfg)[1]! p1 = some p2 := by
    apply stepStmt_assign_eq_some
    have hpm : p1.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) := by
      simp (disch := decide) only [p1, BlockState.setReg_ne_name, hsS_pidm]
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero, evalOp_add,
      evalOp_mul, evalOp_ref, hpm, ev_castNatToInt, evalOp_constNat, evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    show (j.val : Int) * (2 : Int) + (i.val : Int) = ((2 * j.val + i.val : Nat) : Int); push_cast; ring
  have hp3 : stepStmt (gemmPrefix2Persist cfg)[2]! p2 = some p3 := by
    apply stepStmt_assign_eq_some
    have hom : p2.regs .int [2] "offs_m" = some omTile := BlockState.setReg_same ..
    have hM2 : p2.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by
      simp (disch := decide) only [p2, p1, BlockState.setReg_ne_name, hsS_M]
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      ev_load_int_region_maskOther, ev_castIntToNat, ev_lt, evalOp_ref, hom, hM2, ev_broadcast, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hj := j.isLt; have hi := i.isLt
    have hlt : decide (((2 * j.val + i.val : Nat) : Int) < 4) = Bool.true := by
      simp only [decide_eq_true_eq]; omega
    show (if decide (((2 * j.val + i.val : Nat) : Int) < 4) then
        p2.readMemValue .int "gather_index_ptr" (((2 * j.val + i.val : Nat) : Int).toNat) else 0) = _
    rw [hlt, if_pos rfl, Int.toNat_natCast]
    have hmem2 : p2.mem = s1.mem := hsS_mem
    have : p2.readMemValue .int "gather_index_ptr" (2 * j.val + i.val) = i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hmem2]
    rw [this]; exact hgath i
  have hp4 : stepStmt (gemmPrefix2Persist cfg)[3]! p3 = some p4 := by
    apply stepStmt_assign_eq_some
    have hg3 : p3.regs .int [2] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    have hM3 : p3.regs .int [] "M" = some (Tile.scalar (4 : Int)) := by
      simp (disch := decide) only [p3, p2, p1, BlockState.setReg_ne_name, hsS_M]
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      ev_lt, evalOp_ref, hg3, hM3, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨⟩⟩
    have hlt := (rows i).isLt
    show decide (((rows i).val : Int) < 4) = Bool.true; simp only [decide_eq_true_eq]; omega
  have hp5 : stepStmt (gemmPrefix2Persist cfg)[4]! p4 = some p5 := by
    apply stepStmt_assign_eq_some
    have hpm4 : p4.regs .int [] "pid_m" = some (Tile.scalar (j.val : Int)) := by
      simp (disch := decide) only [p4, p3, p2, p1, BlockState.setReg_ne_name, hsS_pidm]
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      ev_load_int_region, ev_castIntToNat, evalOp_ref, hpm4, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro _
    show p4.readMemValue .int "expert_index_ptr" ((j.val : Int).toNat) = (expertId : Int)
    rw [Int.toNat_natCast]
    have hmem4 : p4.mem = s1.mem := hsS_mem
    have : p4.readMemValue .int "expert_index_ptr" j.val = i32MemVal s1 "expert_index_ptr" j.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hmem4]
    rw [this]; exact hexp
  have hp6 : stepStmt (gemmPrefix2Persist cfg)[5]! p5 = some p6 := by
    apply stepStmt_assign_eq_some; exact evalOp_arange cfg.BK p5
  have hp7 : stepStmt (gemmPrefix2Persist cfg)[6]! p6 = some p7 := by
    apply stepStmt_assign_eq_some
    have hg3 : p3.regs .int [2] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    have hg6 : p6.regs .int [2] "offs_gather_a" = some gathTile := by
      simp (disch := decide) only [p6, p5, p4, BlockState.setReg_ne_name, hg3]
    have hok6 : p6.regs .nat [cfg.BK] "offs_k" = some okTile := BlockState.setReg_same ..
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_expand_col,
      ev_cni_row, evalOp_ref, hg6, hok6, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, t, ⟨⟩⟩
    show (("A_ptr" : RegionName), 0 + (((rows i).val : Int) * (cfg.sam : Int) + (t.val : Int) * (cfg.sak : Int)).toNat) = _
    rw [Nat.zero_add, toNat_eq (y := (rows i).val * cfg.sam + t.val * cfg.sak) (by push_cast; ring)]
  have hp8 : stepStmt (gemmPrefix2Persist cfg)[7]! p7 = some p8 := by
    apply stepStmt_assign_eq_some
    have hpn7 : p7.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) := by
      simp (disch := decide) only [p7, p6, p5, p4, p3, p2, p1, BlockState.setReg_ne_name, hsS_pidn]
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_add, evalOp_mul, evalOp_ref, hpn7, ev_castNatToInt, evalOp_constNat, evalOp_arange,
      Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨c, ⟨⟩⟩
    have hc : c.val = 0 := Nat.lt_one_iff.mp c.isLt
    show (0 : Int) * 1 + (c.val : Int) = 0; simp [hc]
  have hp9 : stepStmt (gemmPrefix2Persist cfg)[8]! p8 = some p9 := by
    apply stepStmt_assign_eq_some
    have hbe5 : p5.regs .int [] "offs_be" = some (Tile.scalar (expertId : Int)) := BlockState.setReg_same ..
    have hbe8 : p8.regs .int [] "offs_be" = some (Tile.scalar (expertId : Int)) := by
      simp (disch := decide) only [p8, p7, p6, BlockState.setReg_ne_name, hbe5]
    have hok6 : p6.regs .nat [cfg.BK] "offs_k" = some okTile := BlockState.setReg_same ..
    have hok8 : p8.regs .nat [cfg.BK] "offs_k" = some okTile := by
      simp (disch := decide) only [p8, p7, BlockState.setReg_ne_name, hok6]
    have hbn8 : p8.regs .int [1] "offs_bn" = some obnTile := BlockState.setReg_same ..
    simp only [gemmPrefix2Persist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_cni_col,
      ev_expand_row, evalOp_ref, hbe8, hok8, hbn8, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨t, c, ⟨⟩⟩
    show (("B_ptr" : RegionName), 0 + ((expertId : Int) * (cfg.sbe : Int) +
      (t.val : Int) * (cfg.sbk : Int) + (0 : Int) * (cfg.sbn : Int)).toNat) = _
    rw [Nat.zero_add, toNat_eq (y := expertId * cfg.sbe + t.val * cfg.sbk) (by push_cast; ring)]
  have hp10 : stepStmt (gemmPrefix2Persist cfg)[9]! p9 = some sp := by
    apply stepStmt_assign_eq_some; rw [ev_full, evalOp_const]; rfl
  have hpre2_step : stepStmts (gemmPrefix2Persist cfg) sS = some sp := by
    simp only [gemmPrefix2Persist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hp1 hp2 hp3 hp4 hp5 hp6 hp7 hp8 hp9 hp10
    unfold gemmPrefix2Persist
    rw [stepStmts_cons_some hp1, stepStmts_cons_some hp2, stepStmts_cons_some hp3,
        stepStmts_cons_some hp4, stepStmts_cons_some hp5, stepStmts_cons_some hp6,
        stepStmts_cons_some hp7, stepStmts_cons_some hp8, stepStmts_cons_some hp9,
        stepStmts_cons_some hp10]
    exact stepStmts.nil
  have hpre_step : stepStmts ([.assign .nat [] "pid" (.ref .nat [] "sm_id")] ++ gemmSwizzleStmts ++ gemmPrefix2Persist cfg) s1 = some sp := by
    rw [stepStmts_append_some (by rw [stepStmts_append_some hs1a_step, hsS_step]), hpre2_step]
  have hpre_foot := gemmPrefix2Persist_foot cfg sS
  -- Execute persistent K-loop (unified keep = true)
  have hsp_tm : sp.regs .bool [2] "token_mask" = some tmTile := by
    have h4 : p4.regs .bool [2] "token_mask" = some tmTile := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, p7, p6, p5, BlockState.setReg_ne_name, h4]
  have hsp_ok : sp.regs .nat [cfg.BK] "offs_k" = some okTile := by
    have h6 : p6.regs .nat [cfg.BK] "offs_k" = some okTile := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, p7, BlockState.setReg_ne_name, h6]
  have hsp_aP : sp.regs .ptr [2, cfg.BK] "a_ptrs" = some aP := by
    have h7 : p7.regs .ptr [2, cfg.BK] "a_ptrs" = some aP := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, BlockState.setReg_ne_name, h7]
  have hsp_bP : sp.regs .ptr [cfg.BK, 1] "b_ptrs" = some bP := by
    have h9 : p9.regs .ptr [cfg.BK, 1] "b_ptrs" = some bP := BlockState.setReg_same ..
    simp (disch := decide) only [sp, BlockState.setReg_ne_name, h9]
  have hsp_gath : sp.regs .int [2] "offs_gather_a" = some gathTile := by
    have h3 : p3.regs .int [2] "offs_gather_a" = some gathTile := BlockState.setReg_same ..
    simp (disch := decide) only [sp, p9, p8, p7, p6, p5, p4, BlockState.setReg_ne_name, h3]
  have hsp_pidn : sp.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) := by
    simp (disch := decide) only [sp, p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg_ne_name, hsS_pidn]
  have hsp_acc : sp.regs .real [2, 1] "accumulator" = some acc0 := BlockState.setReg_same ..
  have hI0 : KLoopInv Bool.true sp cfg (fun i => (rows i).val) expertId aP bP 0 sp := by
    refine ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, ?_, ?_, acc0, hsp_acc, fun _ => by simp [acc0]⟩
    · rw [Nat.zero_mul, shiftPtr_zero]; exact hsp_aP
    · rw [Nat.zero_mul, shiftPtr_zero]; exact hsp_bP
  obtain ⟨sL, hsL_aux, hIL⟩ := forRangeInt_run (kLoopBody Bool.true cfg.BK cfg.K cfg.sak cfg.sbk) (cdiv cfg.K cfg.BK)
    (KLoopInv Bool.true sp cfg (fun i => (rows i).val) expertId aP bP)
    (fun n s hn hI => kLoop_iter_step Bool.true sp cfg (fun i => (rows i).val) expertId aP bP
      hsp_tm hsp_ok (fun _ _ => rfl) (fun _ => rfl) n hn s hI)
    (cdiv cfg.K cfg.BK) 0 sp (by omega) hI0
  let loopStmt := Stmt.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
    (kStopOp cfg.BK cfg.K) (.constNat 1) (kLoopBody Bool.true cfg.BK cfg.K cfg.sak cfg.sbk)
  have hloop_step : stepStmt loopStmt sp = some sL := by
    unfold loopStmt stepStmt
    have h0 : evalOp (Op.constNat 0).castNatToInt sp = some (Tile.scalar (0 : Int)) := by
      rw [ev_castNatToInt, evalOp_constNat]; rfl
    rw [h0, ev_kStopOp sp cfg.BK cfg.K cfg.hBK cfg.hK32, evalOp_constNat]
    simpa using hsL_aux
  have hloop_foot := kLoop_foot Bool.true cfg.BK cfg.K cfg.sak cfg.sbk sp
    ⟨⟨aP, hsp_aP, fun _ => rfl⟩, ⟨bP, hsp_bP, fun _ => rfl⟩⟩
  obtain ⟨hsL_mem, hsL_pids, hsL_undef, hsL_np, hsL_fr, _, _, accL, haccL_reg, haccL_val⟩ := hIL
  have hsL_lane : ∀ i : Fin 2, accL.data (i, ⟨0, by decide⟩, PUnit.unit) =
      some (laneGemmSum Bool.true s1 cfg (rows i).val expertId) := by
    intro i; rw [haccL_val i]; congr 1
    unfold laneGemmSum
    have hsp_mem : sp.mem = s1.mem := hsS_mem
    refine Finset.sum_congr rfl fun t _ => ?_
    simp only [laneA, laneB, fp16MemVal_congr hsp_mem, ↓reduceIte]
  have hsL_guard : GemmProdGuard sL := by
    have hgid : HasReg sp "group_id" .int [] (Tile.scalar (0 : Int)) :=
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) hsS_gid)))))))))
    have hnbm' : HasReg sp "num_block_m" .int [] (Tile.scalar (2 : Int)) :=
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) hsS_nbm)))))))))
    have htntg : HasReg sp "tiles_n_this_group" .int [] (Tile.scalar (1 : Int)) :=
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide)
      (hasReg_setReg_same ..)))))))))
    refine ⟨⟨(hsL_fr _ _ _ (by decide)).trans hgid.1, fun dt sh hne => (hsL_fr _ _ _ (by decide)).trans (hgid.2 dt sh hne)⟩,
            ⟨(hsL_fr _ _ _ (by decide)).trans hnbm'.1, fun dt sh hne => (hsL_fr _ _ _ (by decide)).trans (hnbm'.2 dt sh hne)⟩,
            ⟨(hsL_fr _ _ _ (by decide)).trans htntg.1, fun dt sh hne => (hsL_fr _ _ _ (by decide)).trans (htntg.2 dt sh hne)⟩⟩
  have hsL_pidn : sL.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) := (hsL_fr _ _ _ (by decide)).trans hsp_pidn
  have hsL_gath : sL.regs .int [2] "offs_gather_a" = some gathTile := (hsL_fr _ _ _ (by decide)).trans hsp_gath
  have hsL_tm : sL.regs .bool [2] "token_mask" = some tmTile := (hsL_fr _ _ _ (by decide)).trans hsp_tm
  -- Persistent suffix: scale (with other=0.0), cast, offs_cn, c_ptrs, c_mask, store, site0 args
  obtain ⟨u1, accScaled, hsu0, hu1_mem, hu1_pids, hu1_undef, hu1_np, hu1_acc, hu1_acc_val,
      hu1_guard, hu1_pidn, hu1_gath, hu1_tm, hf0_r, hf0_w⟩ :
      ∃ (u1 : BlockState) (accScaled : Tile .real [2, 1]),
        stepStmt (gemmSuffixPersist cfg)[0]! sL = some u1 ∧
        u1.mem = s1.mem ∧ u1.pids = s1.pids ∧ u1.undef = s1.undef ∧ u1.numPids = s1.numPids ∧
        u1.regs .real [2, 1] "accumulator" = some accScaled ∧
        (∀ i : Fin 2, accScaled.data (i, ⟨0, by decide⟩, PUnit.unit) =
          some (scaledLaneGemmVal Bool.true s1 cfg (rows i).val expertId)) ∧
        GemmProdGuard u1 ∧
        u1.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) ∧
        u1.regs .int [2] "offs_gather_a" = some gathTile ∧
        u1.regs .bool [2] "token_mask" = some tmTile ∧
        (stmtFoot (gemmSuffixPersist cfg)[0]! sL).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
        (stmtFoot (gemmSuffixPersist cfg)[0]! sL).2 = ∅ := by
    by_cases hsc : cfg.hasScale = Bool.true
    · let scTile : Tile .real [2, 1] := ⟨fun x => some (fp32MemVal s1 "A_scale_ptr" (rows x.1).val)⟩
      let u0a := sL.setReg "scale" .real [2, 1] scTile
      let accS : Tile .real [2, 1] := Tile.bop NumericDType.real.mul Broadcast.nil.consR.consSame accL scTile
      let u0b := u0a.setReg "accumulator" .real [2, 1] accS
      have hcond : evalOp (.constBool cfg.hasScale) sL = some (Tile.scalar Bool.true) := by rw [ev_constBool, hsc]
      have hl0 : stepStmt (.assign .real [2, 1] "scale"
          (.load .real (.region (Region.cast ("A_scale_ptr" : RegionName))
            (Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")).castIntToNat)
            (.maskOther (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask"))
              ((Op.const (0.0 : ℝ)).broadcast [2, 1])))) sL = some u0a := by
        apply stepStmt_assign_eq_some
        have hoff_sc : @evalOp .nat [2, 1] ((Op.expandDim ⟨1, by simp⟩ (.ref .int [2] "offs_gather_a")).castIntToNat) sL =
            some ⟨fun x => ((rows x.1).val : Int).toNat⟩ := by
          change @evalOp .nat (TileShape.insertAxis [2] ⟨1, by simp⟩ 1) _ sL = _
          rw [ev_castIntToNat, evalOp_expandDim, evalOp_ref, hsL_gath]; rfl
        have hmsk_sc : @evalOp .bool [2, 1] (Op.expandDim ⟨1, by simp⟩ (.ref .bool [2] "token_mask")) sL =
            some ⟨fun _ => Bool.true⟩ := by rw [ev_expand_col, evalOp_ref, hsL_tm]; rfl
        rw [ev_load_real_region_maskOther, hoff_sc, hmsk_sc, ev_broadcast, evalOp_const]
        simp only [Option.bind_eq_bind, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨i, c, ⟨⟩⟩
        show (if Bool.true then sL.readMemValue .real "A_scale_ptr" (((rows i).val : Int).toNat) else some (0.0 : ℝ)) = _
        have hsL_mem1 : sL.mem = s1.mem := hsL_mem.trans hsS_mem
        simp only [↓reduceIte, Int.toNat_natCast, readMemValue_real, fp32MemVal_congr hsL_mem1]
        rfl
      have hm0 : stepStmt (.assign .real [2, 1] "accumulator"
          (.mul .real Broadcast.nil.consR.consSame (.ref .real [2, 1] "accumulator")
            (.ref .real [2, 1] "scale"))) u0a = some u0b := by
        apply stepStmt_assign_eq_some
        have hacc0a : u0a.regs .real [2, 1] "accumulator" = some accL := by
          simp (disch := decide) only [u0a, BlockState.setReg_ne_name, haccL_reg]
        have hsc0a : u0a.regs .real [2, 1] "scale" = some scTile := BlockState.setReg_same ..
        simp only [evalOp_mul, evalOp_ref, hacc0a, hsc0a, Option.bind_eq_bind, Option.bind_some]; rfl
      refine ⟨u0b, accS, ?_, hsL_mem.trans hsS_mem, hsL_pids.trans hsS_pids, hsL_undef.trans hsS_undef,
          hsL_np.trans hsS_np, BlockState.setReg_same .., ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) sL = some u0b
        simp only [stepStmt, hcond, Option.bind_some, Tile.scalar, ↓reduceIte]
        rw [stepStmts_cons_some hl0, stepStmts_cons_some hm0]; exact stepStmts.nil
      · intro i
        show WithBot.realMul (accL.data (i, ⟨0, by decide⟩, PUnit.unit))
          (some (fp32MemVal s1 "A_scale_ptr" (rows i).val)) = _
        rw [hsL_lane i]; simp [scaledLaneGemmVal, hsc, WithBot.realMul]
      · exact ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.1),
               hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.2.1),
               hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hsL_guard.2.2)⟩
      · simp (disch := decide) only [u0b, u0a, BlockState.setReg_ne_name, hsL_pidn]
      · simp (disch := decide) only [u0b, u0a, BlockState.setReg_ne_name, hsL_gath]
      · simp (disch := decide) only [u0b, u0a, BlockState.setReg_ne_name, hsL_tm]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) sL).1 ⊆ _
        simp only [stmtFoot, hcond, Tile.scalar, ↓reduceIte, Foot.seq, opReads, Set.empty_union]
        rw [stmtsFoot_cons_some hl0, stmtsFoot_cons_some hm0]
        intro x hx
        simp only [stmtsFoot, Foot.seq, stmtFoot, opReads, memReads, maskReads, accessCells,
          opReads_cin_col, opReads_expand_col, opReads_broadcast_eq, Set.union_empty, Set.empty_union, Set.mem_setOf_eq] at hx
        obtain ⟨_, _, _, _, rfl⟩ := hx
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) sL).2 = ∅
        simp only [stmtFoot, hcond, Tile.scalar, ↓reduceIte, Foot.seq]
        rw [stmtsFoot_cons_some hl0, stmtsFoot_cons_some hm0]
        simp [stmtsFoot, Foot.seq, stmtFoot]
    · have hscf : cfg.hasScale = Bool.false := by cases h : cfg.hasScale <;> simp_all
      have hcond : evalOp (.constBool cfg.hasScale) sL = some (Tile.scalar Bool.false) := by rw [ev_constBool, hscf]
      refine ⟨sL, accL, ?_, hsL_mem.trans hsS_mem, hsL_pids.trans hsS_pids, hsL_undef.trans hsS_undef,
          hsL_np.trans hsS_np, haccL_reg, ?_, hsL_guard, hsL_pidn, hsL_gath, hsL_tm, ?_, ?_⟩
      · show stepStmt (.ifThen (.constBool cfg.hasScale) _) sL = some sL
        unfold stepStmt; rw [hcond]; rfl
      · intro i; rw [hsL_lane i]; simp [scaledLaneGemmVal, hscf]
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) sL).1 ⊆ _
        unfold stmtFoot; rw [hcond]; simp only [Tile.scalar, Bool.false_eq_true, ↓reduceIte, Foot.seq, opReads, Set.empty_union, Set.union_empty]; exact Set.empty_subset _
      · show (stmtFoot (.ifThen (.constBool cfg.hasScale) _) sL).2 = ∅
        unfold stmtFoot; rw [hcond]; simp only [Tile.scalar, Bool.false_eq_true, ↓reduceIte, Foot.seq, Set.empty_union]
  -- Cast FP32 → FP16
  let v0 := scaledLaneGemmVal Bool.true s1 cfg (rows 0).val expertId
  let v1 := scaledLaneGemmVal Bool.true s1 cfg (rows 1).val expertId
  let accF : Tile .fp16 [2, 1] := ⟨fun x => FloatDType.fp16.ofReal (if x.1.val = 0 then v0 else v1)⟩
  let u2 := u1.setReg "accumulator" .fp16 [2, 1] accF
  have hsu1 : stepStmt (gemmSuffixPersist cfg)[1]! u1 = some u2 := by
    dsimp only [gemmSuffixPersist, List.getElem!_cons_succ, List.getElem!_cons_zero]
    apply stepStmt_assign_eq_some
    refine (evalOp_castFloat .real .fp16 (Op.withPrecision .real .fp32 (.ref .real [2, 1] "accumulator")) u1).trans ?_
    rw [ev_withPrecision, evalOp_ref, hu1_acc]
    simp only [Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, c, ⟨⟩⟩
    have hc : c = ⟨0, by decide⟩ := Subsingleton.elim _ _
    subst hc
    fin_cases i
    · show FloatDType.cast .real .fp16 (accScaled.data (0, ⟨0, by decide⟩, PUnit.unit)) = _
      rw [hu1_acc_val 0]; rfl
    · show FloatDType.cast .real .fp16 (accScaled.data (1, ⟨0, by decide⟩, PUnit.unit)) = _
      rw [hu1_acc_val 1]; rfl
  let ocnTile : Tile .int [1] := ⟨fun _ => (0 : Int)⟩
  let cPtrsTile : Tile .ptr [2, 1] := ⟨fun x => (("input" : RegionName), (rows x.1).val)⟩
  let cMaskTile : Tile .bool [2, 1] := ⟨fun _ => Bool.true⟩
  let u3 := u2.setReg "offs_cn" .int [1] ocnTile
  let u4 := u3.setReg "c_ptrs" .ptr [2, 1] cPtrsTile
  let u5 := u4.setReg "c_mask" .bool [2, 1] cMaskTile
  have hsu2 : stepStmt (gemmSuffixPersist cfg)[2]! u2 = some u3 := by
    apply stepStmt_assign_eq_some
    have hpn : u2.regs .int [] "pid_n" = some (Tile.scalar (0 : Int)) := by simp (disch := decide) only [u2, BlockState.setReg_ne_name, hu1_pidn]
    simp only [gemmSuffixPersist, List.getElem!_cons_succ, List.getElem!_cons_zero, evalOp_add,
      evalOp_mul, evalOp_ref, hpn, ev_castNatToInt, evalOp_constNat, evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨c, ⟨⟩⟩
    have hc : c.val = 0 := Nat.lt_one_iff.mp c.isLt
    show (0 : Int) * 1 + (c.val : Int) = 0; simp [hc]
  have hsu3 : stepStmt (gemmSuffixPersist cfg)[3]! u3 = some u4 := by
    apply stepStmt_assign_eq_some
    have hg : u3.regs .int [2] "offs_gather_a" = some gathTile := by simp (disch := decide) only [u3, u2, BlockState.setReg_ne_name, hu1_gath]
    have hc : u3.regs .int [1] "offs_cn" = some ocnTile := BlockState.setReg_same ..
    simp only [gemmSuffixPersist, List.getElem!_cons_succ, List.getElem!_cons_zero, evalOp_ptrAdd,
      evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_expand_col, ev_expand_row,
      evalOp_ref, hg, hc, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro ⟨i, c, ⟨⟩⟩
    show (("input" : RegionName), 0 + (((rows i).val : Int) * 1 + (0 : Int) * 1).toNat) = _
    rw [Nat.zero_add, toNat_eq (y := (rows i).val) (by omega)]
  have hsu4 : stepStmt (gemmSuffixPersist cfg)[4]! u4 = some u5 := by
    apply stepStmt_assign_eq_some
    have htm : u4.regs .bool [2] "token_mask" = some tmTile := by simp (disch := decide) only [u4, u3, u2, BlockState.setReg_ne_name, hu1_tm]
    have hc3 : u3.regs .int [1] "offs_cn" = some ocnTile := BlockState.setReg_same ..
    have hc : u4.regs .int [1] "offs_cn" = some ocnTile := by simp (disch := decide) only [u4, BlockState.setReg_ne_name, hc3]
    simp only [gemmSuffixPersist, List.getElem!_cons_succ, List.getElem!_cons_zero, ev_boolAnd,
      ev_expand_col, ev_lt, ev_expand_row, evalOp_ref, htm, hc, ev_constInt, Option.bind_eq_bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; rintro ⟨i, c, ⟨⟩⟩; fin_cases i <;> fin_cases c <;> decide
  have hu5_cp : u5.regs .ptr [2, 1] "c_ptrs" = some cPtrsTile := by
    have hc4 : u4.regs .ptr [2, 1] "c_ptrs" = some cPtrsTile := BlockState.setReg_same ..
    simp (disch := decide) only [u5, BlockState.setReg_ne_name, hc4]
  have hu5_cm : u5.regs .bool [2, 1] "c_mask" = some cMaskTile := BlockState.setReg_same ..
  have hu5_acc : u5.regs .fp16 [2, 1] "accumulator" = some accF := by
    have ha2 : u2.regs .fp16 [2, 1] "accumulator" = some accF := BlockState.setReg_same ..
    simp (disch := decide) only [u5, u4, u3, BlockState.setReg_ne_name, ha2]
  obtain ⟨u6, hsu5, hu6_regs, hu6_pids, hu6_undef, hu6_np, hu6_r0, hu6_r1, hu6_fr, hf5⟩ :=
    step_store_input_2rows u5 rows hneq v0 v1 hu5_cp hu5_cm hu5_acc
  have hu6_guard : GemmProdGuard u6 := by
    have hu5_g : GemmProdGuard u5 :=
      ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu1_guard.1))),
       hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu1_guard.2.1))),
       hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu1_guard.2.2)))⟩
    rcases hu5_g with ⟨h1, h2, h3⟩
    exact ⟨⟨hu6_regs ▸ h1.1, fun dt sh hne => hu6_regs ▸ h1.2 dt sh hne⟩,
           ⟨hu6_regs ▸ h2.1, fun dt sh hne => hu6_regs ▸ h2.2 dt sh hne⟩,
           ⟨hu6_regs ▸ h3.1, fun dt sh hne => hu6_regs ▸ h3.2 dt sh hne⟩⟩
  let u7 := u6.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))
  let s2 := u7.setReg "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int))
  have hsu6 : stepStmt (gemmSuffixPersist cfg)[6]! u6 = some u7 := by
    apply stepStmt_assign_eq_some
    simp only [gemmSuffixPersist, List.getElem!_cons_succ, List.getElem!_cons_zero,
      evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_ref, hu6_guard.1.1,
      Option.bind_eq_bind, Option.bind_some]; rfl
  have hsu7 : stepStmt (gemmSuffixPersist cfg)[7]! u7 = some s2 := by
    apply stepStmt_assign_eq_some
    simp only [gemmSuffixPersist, List.getElem!_cons_succ, List.getElem!_cons_zero, ev_constInt]
  have hsuf_step : stepStmts (gemmSuffixPersist cfg) sL = some s2 := by
    simp only [gemmSuffixPersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hsu0 hsu1 hsu2 hsu3 hsu4 hsu6 hsu7
    unfold gemmSuffixPersist
    rw [stepStmts_cons_some hsu0, stepStmts_cons_some hsu1, stepStmts_cons_some hsu2,
        stepStmts_cons_some hsu3, stepStmts_cons_some hsu4, stepStmts_cons_some hsu5,
        stepStmts_cons_some hsu6, stepStmts_cons_some hsu7]
    exact stepStmts.nil
  have hsuf_foot_r : (stmtsFoot (gemmSuffixPersist cfg) sL).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} := by
    have hf1 : (stmtFoot (gemmSuffixPersist cfg)[1]! u1).1 = ∅ := by
      simp [gemmSuffixPersist, stmtFoot, opReads, opReads_castFloat_fp16, opReads_withPrecision_real]
    have hf2 : (stmtFoot (gemmSuffixPersist cfg)[2]! u2).1 = ∅ := by simp [gemmSuffixPersist, stmtFoot, opReads]
    have hf3 : (stmtFoot (gemmSuffixPersist cfg)[3]! u3).1 = ∅ := by
      simp [gemmSuffixPersist, stmtFoot, opReads, opReads_castIntToNat_eq]
      constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads])
    have hf4 : (stmtFoot (gemmSuffixPersist cfg)[4]! u4).1 = ∅ := by
      simp [gemmSuffixPersist, stmtFoot, opReads]
      constructor <;> ((repeat (rw [opReads.eq_def]; dsimp only)); simp only [opReads])
    have hf6 : (stmtFoot (gemmSuffixPersist cfg)[6]! u6).1 = ∅ := by
      simp [gemmSuffixPersist, stmtFoot, opReads, opReads_castIntToNat_eq]
    have hf7 : (stmtFoot (gemmSuffixPersist cfg)[7]! u7).1 = ∅ := by
      simp [gemmSuffixPersist, stmtFoot, opReads]
    simp only [gemmSuffixPersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hsu0 hsu1 hsu2 hsu3 hsu4 hsu6 hsu7 hf0_r hf1 hf2 hf3 hf4 hf6 hf7
    unfold gemmSuffixPersist
    rw [stmtsFoot_cons_some hsu0, stmtsFoot_cons_some hsu1, stmtsFoot_cons_some hsu2,
        stmtsFoot_cons_some hsu3, stmtsFoot_cons_some hsu4, stmtsFoot_cons_some hsu5,
        stmtsFoot_cons_some hsu6, stmtsFoot_cons_some hsu7]
    simp only [Foot.seq, stmtsFoot, hf1, hf2, hf3, hf4, hf5, hf6, hf7, Set.empty_union, Set.union_empty]
    exact hf0_r
  have hsuf_foot_w : (stmtsFoot (gemmSuffixPersist cfg) sL).2 =
      {(("input" : RegionName), (rows 0).val), (("input" : RegionName), (rows 1).val)} := by
    simp only [gemmSuffixPersist, List.getElem!_cons_zero, List.getElem!_cons_succ] at hsu0 hsu1 hsu2 hsu3 hsu4 hsu6 hsu7 hf0_w
    unfold gemmSuffixPersist
    rw [stmtsFoot_cons_some hsu0, stmtsFoot_cons_some hsu1, stmtsFoot_cons_some hsu2,
        stmtsFoot_cons_some hsu3, stmtsFoot_cons_some hsu4, stmtsFoot_cons_some hsu5,
        stmtsFoot_cons_some hsu6, stmtsFoot_cons_some hsu7]
    simp only [Foot.seq, stmtsFoot, hf0_w, hf5, Set.empty_union, Set.union_empty]
    simp only [stmtFoot, Set.empty_union, Set.union_empty]
  refine ⟨s2, ?_, hu6_pids.trans hu1_pids, hu6_undef.trans hu1_undef, hu6_np.trans hu1_np,
      ⟨hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu6_guard.1),
       hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu6_guard.2.1),
       hasReg_setReg_ne _ (by decide) (hasReg_setReg_ne _ (by decide) hu6_guard.2.2)⟩,
      hasReg_setReg_ne _ (by decide) (hasReg_setReg_same ..), hasReg_setReg_same .., ?_, ?_, ?_, ?_⟩
  · rw [gemmActiveStmts_persist_eq, stepStmts_append_some hpre_step, stepStmts_cons_some hloop_step, hsuf_step]
  · intro i; fin_cases i
    · exact hu6_r0
    · exact hu6_r1
  · intro reg off hnot; exact (hu6_fr reg off hnot).trans (congrFun (congrFun hu1_mem reg) off)
  · rw [gemmActiveStmts_persist_eq, stmtsFoot_append_some hpre_step,
        stmtsFoot_append_some (by rw [stepStmts_append_some hs1a_step, hsS_step]),
        stmtsFoot_append_some hs1a_step, stmtsFoot_cons_some hloop_step, hs1a_foot, hsS_foot]
    simp only [Foot.seq, Set.empty_union]
    exact Set.union_subset hpre_foot.1 (Set.union_subset hloop_foot.1 hsuf_foot_r)
  · rw [gemmActiveStmts_persist_eq, stmtsFoot_append_some hpre_step,
        stmtsFoot_append_some (by rw [stepStmts_append_some hs1a_step, hsS_step]),
        stmtsFoot_append_some hs1a_step, stmtsFoot_cons_some hloop_step, hs1a_foot, hsS_foot]
    simp only [Foot.seq, loopStmt, hpre_foot.2, hloop_foot.2, hsuf_foot_w, Set.empty_union]

/-! ### Section 6: Exact `Cursor.prepare` Characterization of All 4 Compiled Producer Cuts -/

/-- Entry precondition for Cut 0 of `d4GemmProdBody keep cfg` on producer `(r, j)` (works from
completely empty producer registers `fun _ _ _ => none`!). -/
def GemmCut0Ready (j : Fin 2) (b : BlockState) : Prop :=
  b.pids 0 = j.val ∧
  i32MemVal b "M_ptr" 0 = 4 ∧
  (∃ rows : Fin 2 → Fin 4, rows 0 ≠ rows 1 ∧
    ∀ i : Fin 2, i32MemVal b "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int)) ∧
  (∃ e : Nat, i32MemVal b "expert_index_ptr" j.val = (e : Int))

/-- Combined Cut 0 execution and footprint theorem (`gemmCut0Code keep cfg`) for both nonpersistent
(`keep = false`) and persistent (`keep = true`) compiled D4 GEMM bodies. -/
theorem gemmCut0_step_and_foot (keep : Bool) (cfg : D4GemmConfig) (j : Fin 2) (b : BlockState)
    (hpid : b.pids 0 = j.val)
    (hM : i32MemVal b "M_ptr" 0 = 4)
    (rows : Fin 2 → Fin 4) (hneq : rows 0 ≠ rows 1)
    (hgath : ∀ i : Fin 2, i32MemVal b "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int))
    (expertId : Nat)
    (hexp : i32MemVal b "expert_index_ptr" j.val = (expertId : Int)) :
    ∃ s2, stepStmts (gemmCut0Code keep cfg) b = some s2 ∧
      s2.pids = b.pids ∧ s2.undef = b.undef ∧ s2.numPids = b.numPids ∧
      GemmProdGuard s2 ∧
      HasReg s2 "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0)) ∧
      HasReg s2 "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) ∧
      (∀ i : Fin 2, s2.mem "input" (rows i).val =
        fp16Cell (scaledLaneGemmVal keep b cfg (rows i).val expertId)) ∧
      (∀ reg off, ¬ (reg = "input" ∧ (off = (rows 0).val ∨ off = (rows 1).val)) →
        s2.mem reg off = b.mem reg off) ∧
      (stmtsFoot (gemmCut0Code keep cfg) b).1 ⊆ {x : BlockCell | IsGemmInputRegion x.1} ∧
      (stmtsFoot (gemmCut0Code keep cfg) b).2 =
        {(("input" : RegionName), (rows 0).val), (("input" : RegionName), (rows 1).val)} := by
  cases keep
  ·
    obtain ⟨s1, hs1_step, hs1_mem, hs1_pids, hs1_undef, hs1_np, hs1_pid, hs1_M, hs1_nbm, hs1_nbn, _, hs1_foot⟩ :=
      gemmTop_nonpersist_run cfg j b hpid hM
    have hg1 : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int) := fun i => by
      have : i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = i32MemVal b "gather_index_ptr" (2 * j.val + i.val) := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans (hgath i)
    have he1 : i32MemVal s1 "expert_index_ptr" j.val = (expertId : Int) := by
      have : i32MemVal s1 "expert_index_ptr" j.val = i32MemVal b "expert_index_ptr" j.val := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans hexp
    obtain ⟨s2, hs2_step, hs2_pids, hs2_undef, hs2_np, hs2_guard, hs2_a0, hs2_a1, hs2_out, hs2_fr, hs2_r, hs2_w⟩ :=
      gemmActive_nonpersist_run cfg j s1 hs1_pid hs1_M hs1_nbm hs1_nbn rows hneq hg1 expertId he1
    refine ⟨s2, ?_, hs2_pids.trans hs1_pids, hs2_undef.trans hs1_undef, hs2_np.trans hs1_np,
        hs2_guard, hs2_a0, hs2_a1, ?_, ?_, ?_, ?_⟩
    · unfold gemmCut0Code; rw [stepStmts_append_some hs1_step, hs2_step]
    · intro i; rw [hs2_out i]; congr 1
      unfold scaledLaneGemmVal laneGemmSum
      simp only [fp32MemVal_congr hs1_mem, laneA, laneB, fp16MemVal_congr hs1_mem, hs1_undef]
    · intro reg off hnot; exact (hs2_fr reg off hnot).trans (by rw [hs1_mem])
    · unfold gemmCut0Code; rw [stmtsFoot_append_some hs1_step, hs1_foot]
      intro x hx; simp only [Foot.seq, Set.mem_union, Set.mem_singleton_iff] at hx
      rcases hx with rfl | h; exact Or.inl rfl; exact hs2_r h
    · unfold gemmCut0Code; rw [stmtsFoot_append_some hs1_step, hs1_foot]; simp [Foot.seq, hs2_w]
  ·
    obtain ⟨s1, hs1_step, hs1_mem, hs1_pids, hs1_undef, hs1_np, hs1_sm, hs1_M, hs1_nbm, hs1_nbn, _, hs1_foot⟩ :=
      gemmTop_persist_run cfg j b hpid hM
    have hg1 : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int) := fun i => by
      have : i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = i32MemVal b "gather_index_ptr" (2 * j.val + i.val) := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans (hgath i)
    have he1 : i32MemVal s1 "expert_index_ptr" j.val = (expertId : Int) := by
      have : i32MemVal s1 "expert_index_ptr" j.val = i32MemVal b "expert_index_ptr" j.val := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans hexp
    obtain ⟨s2, hs2_step, hs2_pids, hs2_undef, hs2_np, hs2_guard, hs2_a0, hs2_a1, hs2_out, hs2_fr, hs2_r, hs2_w⟩ :=
      gemmActive_persist_run cfg j s1 hs1_sm hs1_M hs1_nbm hs1_nbn rows hneq hg1 expertId he1
    refine ⟨s2, ?_, hs2_pids.trans hs1_pids, hs2_undef.trans hs1_undef, hs2_np.trans hs1_np,
        hs2_guard, hs2_a0, hs2_a1, ?_, ?_, ?_, ?_⟩
    · unfold gemmCut0Code; rw [stepStmts_append_some hs1_step, hs2_step]
    · intro i; rw [hs2_out i]; congr 1
      unfold scaledLaneGemmVal laneGemmSum
      simp only [fp32MemVal_congr hs1_mem, laneA, laneB, fp16MemVal_congr hs1_mem, ↓reduceIte]
    · intro reg off hnot; exact (hs2_fr reg off hnot).trans (by rw [hs1_mem])
    · unfold gemmCut0Code; rw [stmtsFoot_append_some hs1_step, hs1_foot]
      intro x hx; simp only [Foot.seq, Set.mem_union, Set.mem_singleton_iff] at hx
      rcases hx with rfl | h; exact Or.inl rfl; exact hs2_r h
    · unfold gemmCut0Code; rw [stmtsFoot_append_some hs1_step, hs1_foot]; simp [Foot.seq, hs2_w]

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

set_option maxRecDepth 20000 in
private theorem gemmProd_cut0_prepare_nonpersist_aux (cfg : D4GemmConfig) (r j : Fin 2)
    (b s1 s2 : BlockState)
    (hs1 : stepStmts (gemmTopStmts Bool.false cfg) b =
      some (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)))
    (hs2 : stepStmts (gemmActiveStmts Bool.false cfg)
      (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (gemmCursorOf Bool.false cfg r .counter).prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut0Code Bool.false cfg ∧
      cut.next = some (gProdCounter r, gemmAfterCounterCursor Bool.false cfg) := by
  have hnx : ((gemmCursorOf Bool.false cfg r .counter).prepare (gemmProdArgs r j) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut0Code Bool.false cfg, some (gProdCounter r, gemmAfterCounterCursor Bool.false cfg)) := by
    fin_cases r
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (gemmCursorOf Bool.false cfg r .counter).prepare (gemmProdArgs r j) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
private theorem gemmProd_cut0_prepare_persist_aux (cfg : D4GemmConfig) (r j : Fin 2)
    (b s1 s2 : BlockState)
    (hs1 : stepStmts (gemmTopStmts Bool.true cfg) b =
      some (s1.setReg "__triton_dist_control_5_condition" .bool [] (Tile.scalar Bool.true)))
    (hs2 : stepStmts (gemmActiveStmts Bool.true cfg)
      (s1.setReg "__triton_dist_control_5_condition" .bool [] (Tile.scalar Bool.true)) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (gemmCursorOf Bool.true cfg r .counter).prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut0Code Bool.true cfg ∧
      cut.next = some (gProdCounter r, gemmAfterCounterCursor Bool.true cfg) := by
  have hnx : ((gemmCursorOf Bool.true cfg r .counter).prepare (gemmProdArgs r j) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut0Code Bool.true cfg, some (gProdCounter r, gemmAfterCounterCursor Bool.true cfg)) := by
    fin_cases r
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (gemmCursorOf Bool.true cfg r .counter).prepare (gemmProdArgs r j) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-- Cut 0 `Cursor.prepare` theorem directly on the compiled `d4GemmProdBody keep cfg` (for both
nonpersistent `keep = false` and persistent `keep = true`, starting from arbitrary — e.g. empty —
producer registers). -/
theorem gemmProd_cut0_prepare (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2) (b : BlockState)
    (hready : GemmCut0Ready j b) :
    ∃ cut,
      (gemmCursorOf keep cfg r .counter).prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut0Code keep cfg ∧
      cut.next = some (gProdCounter r, gemmAfterCounterCursor keep cfg) := by
  obtain ⟨hpid, hM, ⟨rows, hneq, hg⟩, ⟨e, he⟩⟩ := hready
  cases keep
  ·
    obtain ⟨s1, hs1_step, hs1_mem, _, _, _, hs1_pid, hs1_M, hs1_nbm, hs1_nbn, hs1_cond, _⟩ :=
      gemmTop_nonpersist_run cfg j b hpid hM
    have hg1 : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int) := fun i => by
      have : i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = i32MemVal b "gather_index_ptr" (2 * j.val + i.val) := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans (hg i)
    have he1 : i32MemVal s1 "expert_index_ptr" j.val = (e : Int) := by
      have : i32MemVal s1 "expert_index_ptr" j.val = i32MemVal b "expert_index_ptr" j.val := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans he
    obtain ⟨s2, hs2_step, _, _, _, _, hs2_a0, hs2_a1, _, _, _, _⟩ :=
      gemmActive_nonpersist_run cfg j s1 hs1_pid hs1_M hs1_nbm hs1_nbn rows hneq hg1 e he1
    have hs1_eq := setReg_idempotent hs1_cond
    have hs2_eq : (s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) = s2 := by
      rw [setReg_idempotent hs2_a0, setReg_idempotent hs2_a1]
    rw [← hs1_eq] at hs1_step hs2_step
    rw [← hs2_eq] at hs2_step
    exact gemmProd_cut0_prepare_nonpersist_aux cfg r j b s1 s2 hs1_step hs2_step
  ·
    obtain ⟨s1, hs1_step, hs1_mem, _, _, _, hs1_sm, hs1_M, hs1_nbm, hs1_nbn, hs1_cond, _⟩ :=
      gemmTop_persist_run cfg j b hpid hM
    have hg1 : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int) := fun i => by
      have : i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = i32MemVal b "gather_index_ptr" (2 * j.val + i.val) := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans (hg i)
    have he1 : i32MemVal s1 "expert_index_ptr" j.val = (e : Int) := by
      have : i32MemVal s1 "expert_index_ptr" j.val = i32MemVal b "expert_index_ptr" j.val := by
        simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
      exact this.trans he
    obtain ⟨s2, hs2_step, _, _, _, _, hs2_a0, hs2_a1, _, _, _, _⟩ :=
      gemmActive_persist_run cfg j s1 hs1_sm hs1_M hs1_nbm hs1_nbn rows hneq hg1 e he1
    have hs1_eq := setReg_idempotent hs1_cond
    have hs2_eq : (s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) = s2 := by
      rw [setReg_idempotent hs2_a0, setReg_idempotent hs2_a1]
    rw [← hs1_eq] at hs1_step hs2_step
    rw [← hs2_eq] at hs2_step
    exact gemmProd_cut0_prepare_persist_aux cfg r j b s1 s2 hs1_step hs2_step

/-! #### Cuts 1a, 1b, and 2 (`afterFirst`, `afterLast`, `reset`) -/

set_option maxRecDepth 20000 in
theorem gemmProd_cut1_first_prepare (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2) (b : BlockState)
    (hg : GemmProdGuard b) :
    ∃ cut,
      (gemmCursorOf keep cfg r .afterFirst).prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut1FirstCode keep cfg ∧
      cut.next = none := by
  rw [← withGemmProdGuard_eq hg]
  have hnx : ((gemmCursorOf keep cfg r .afterFirst).prepare (gemmProdArgs r j) (withGemmProdGuard b)).map
      (fun c => (c.evaluated.code, c.next)) = some (gemmCut1FirstCode keep cfg, none) := by
    cases keep <;> fin_cases r <;> rfl'
  cases h : (gemmCursorOf keep cfg r .afterFirst).prepare (gemmProdArgs r j) (withGemmProdGuard b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem gemmProd_cut1_last_prepare (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2) (b : BlockState)
    (hg : GemmProdGuard b) :
    ∃ cut,
      (gemmCursorOf keep cfg r .afterLast).prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut1LastCode keep cfg ∧
      cut.next = some (gProdReady keep r, gemmAfterReadyCursor keep cfg) := by
  rw [← withGemmProdGuard_eq hg]
  have hnx : ((gemmCursorOf keep cfg r .afterLast).prepare (gemmProdArgs r j) (withGemmProdGuard b)).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut1LastCode keep cfg, some (gProdReady keep r, gemmAfterReadyCursor keep cfg)) := by
    cases keep <;> fin_cases r <;> rfl'
  cases h : (gemmCursorOf keep cfg r .afterLast).prepare (gemmProdArgs r j) (withGemmProdGuard b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

theorem gemmResetStmts_eq (keep : Bool) (cfg : D4GemmConfig) :
    gemmResetStmts keep cfg =
      [.store .int [] (.region (Region.cast ("counter" : RegionName))
        (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none] := by
  cases keep <;> rfl

theorem gemmReset_step (keep : Bool) (cfg : D4GemmConfig) (b : BlockState) (hg : GemmProdGuard b) :
    stepStmts (gemmResetStmts keep cfg) b = some (b.writeMemTyped .int "counter" 0 (0 : Int)) := by
  rw [gemmResetStmts_eq]
  have hs : stepStmt (.store .int [] (.region (Region.cast ("counter" : RegionName))
      (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none) b =
      some (b.writeMemTyped .int "counter" 0 (0 : Int)) := by
    unfold stepStmt
    have h0 : evalOp (Op.intToSigned 32 (.constInt 0)) b = some (Tile.scalar (0 : Int)) := by
      rw [eval_intToSigned, ev_constInt]; rfl
    have h1 : evalOp (Op.ref .int [] "group_id").castIntToNat b = some (Tile.scalar 0) := by
      rw [ev_castIntToNat, evalOp_ref, hg.1.1]
      apply congrArg some; apply Tile.ext; intro _; rfl
    rw [h0]
    simp only [Bind.bind, Option.bind, h1, TileShape.allIndices, List.foldl_cons, List.foldl_nil,
      Region.cast, Tile.scalar, ↓reduceIte]
  rw [stepStmts_cons_some hs]; exact stepStmts.nil

theorem gemmReset_foot (keep : Bool) (cfg : D4GemmConfig) (b : BlockState) (hg : GemmProdGuard b) :
    stmtsFoot (gemmResetStmts keep cfg) b = (∅, {(("counter" : RegionName), 0)}) := by
  rw [gemmResetStmts_eq]
  have h1 : evalOp (Op.ref .int [] "group_id").castIntToNat b = some (Tile.scalar 0) := by
    rw [ev_castIntToNat, evalOp_ref, hg.1.1]
    apply congrArg some; apply Tile.ext; intro _; rfl
  have hs : stepStmt (.store .int [] (.region (Region.cast ("counter" : RegionName))
      (Op.ref .int [] "group_id").castIntToNat) (Op.intToSigned 32 (.constInt 0)) .none) b =
      some (b.writeMemTyped .int "counter" 0 (0 : Int)) := by
    have := gemmReset_step keep cfg b hg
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
theorem gemmProd_cut2_reset_prepare (keep : Bool) (cfg : D4GemmConfig) (r j : Fin 2) (b : BlockState)
    (hg : GemmProdGuard b) :
    ∃ cut,
      (gemmCursorOf keep cfg r .reset).prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmResetStmts keep cfg ∧
      cut.next = none := by
  have hstep := gemmReset_step keep cfg b hg
  have hnx : ((gemmCursorOf keep cfg r .reset).prepare (gemmProdArgs r j) b).map
      (fun c => (c.evaluated.code, c.next)) = some (gemmResetStmts keep cfg, none) := by
    cases keep <;> fin_cases r
    all_goals
      conv_lhs => arg 2; step_code hstep
      rfl'
  cases h : (gemmCursorOf keep cfg r .reset).prepare (gemmProdArgs r j) b with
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
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _ | _, _, .ref .., _, _
  | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _ | _, _, .ptrBase _, _, _
  | _, _, .arange _, _, _ => by unfold opReads; rfl
  | _, _, .boolNot a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .full _ a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .broadcast a _, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .castNatToInt a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .castIntToNat a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .castFloat _ _ a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .withPrecision _ _ a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .expandDim _ a, h, b => by unfold opReads; exact opReads_pureOp a h b
  | _, _, .eq _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .ne _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .le _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .ge _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .gt _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .lt _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .boolAnd _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .boolOr _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .ptrAdd _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .add _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .sub _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .mul _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .floorDiv _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .natRequire x y, h, b | _, _, .intRequire x y, h, b
  | _, _, .mod _ _ x y, h, b => by
    have ⟨hx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    unfold opReads; rw [opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty]
  | _, _, .where c x y, h, b => by
    have ⟨hcx, hy⟩ := Bool.and_eq_true _ _ |>.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true _ _ |>.mp hcx
    unfold opReads
    rw [opReads_pureOp c hc b, opReads_pureOp x hx b, opReads_pureOp y hy b, Set.union_empty, Set.union_empty]
  | _, _, .sqrtRN .., h, _ | _, _, .reduceSumInt .., h, _
  | _, _, .negInf, h, _ | _, _, .philox4x32 .., h, _ | _, _, .uniform32 .., h, _ | _, _, .rand .., h, _
  | _, _, .div .., h, _ | _, _, .divRN .., h, _ | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _
  | _, _, .bitXor .., h, _ | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _
  | _, _, .exp .., h, _ | _, _, .libdeviceExp .., h, _ | _, _, .libdeviceLog .., h, _
  | _, _, .libdeviceExpm1 .., h, _ | _, _, .libdeviceTanh .., h, _ | _, _, .libdeviceLog1p .., h, _
  | _, _, .exp2 .., h, _ | _, _, .log .., h, _ | _, _, .log2 .., h, _ | _, _, .sigmoid .., h, _
  | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _ | _, _, .libdeviceRsqrt .., h, _ | _, _, .tanh .., h, _
  | _, _, .sin .., h, _ | _, _, .cos .., h, _ | _, _, .tan .., h, _ | _, _, .atan .., h, _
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
private theorem gemmCut1First_allPure (keep : Bool) (cfg : D4GemmConfig) :
    (gemmCut1FirstCode keep cfg).all isPureAssign = Bool.true := by
  cases keep <;> rfl'

set_option maxRecDepth 20000 in
private theorem gemmCut1Last_allPure (keep : Bool) (cfg : D4GemmConfig) :
    (gemmCut1LastCode keep cfg).all isPureAssign = Bool.true := by
  cases keep <;> rfl'

set_option maxRecDepth 20000 in
private theorem gemmCut1Last_guardPres (keep : Bool) (cfg : D4GemmConfig) :
    (gemmCut1LastCode keep cfg).all isPureAssignGuardPres = Bool.true := by
  cases keep <;> rfl'

/-- Exact pure-register semantics for Cut 1a (`gemmCut1FirstCode keep cfg`) and Cut 1b
(`gemmCut1LastCode keep cfg`): both have empty memory footprint `(∅, ∅)`, preserve `mem`/`pids`/
`undef`/`numPids`, and Cut 1b preserves `GemmProdGuard`. -/
theorem gemmCut1First_foot (keep : Bool) (cfg : D4GemmConfig) (b : BlockState) :
    stmtsFoot (gemmCut1FirstCode keep cfg) b = (∅, ∅) :=
  stmtsFoot_of_pureAssign (gemmCut1FirstCode keep cfg) (gemmCut1First_allPure keep cfg) b

theorem gemmCut1First_step_preserves (keep : Bool) (cfg : D4GemmConfig) {b b' : BlockState}
    (hstep : stepStmts (gemmCut1FirstCode keep cfg) b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids :=
  stepStmts_pureAssign_preserves (gemmCut1First_allPure keep cfg) hstep

theorem gemmCut1Last_foot (keep : Bool) (cfg : D4GemmConfig) (b : BlockState) :
    stmtsFoot (gemmCut1LastCode keep cfg) b = (∅, ∅) :=
  stmtsFoot_of_pureAssign (gemmCut1LastCode keep cfg) (gemmCut1Last_allPure keep cfg) b

theorem gemmCut1Last_step_preserves (keep : Bool) (cfg : D4GemmConfig) {b b' : BlockState}
    (hg : GemmProdGuard b) (hstep : stepStmts (gemmCut1LastCode keep cfg) b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids ∧
    GemmProdGuard b' := by
  have hm := stepStmts_pureAssign_preserves (gemmCut1Last_allPure keep cfg) hstep
  have hp := stepStmts_pureAssignGuardPres (gemmCut1Last_guardPres keep cfg) hstep
  rcases hg with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
  exact ⟨hm.1, hm.2.1, hm.2.2.1, hm.2.2.2,
    ⟨by rw [hp _ _ _ (.inl rfl)]; exact h1a, fun dt sh hne => by rw [hp _ _ _ (.inl rfl)]; exact h1b dt sh hne⟩,
    ⟨by rw [hp _ _ _ (.inr (.inl rfl))]; exact h2a, fun dt sh hne => by rw [hp _ _ _ (.inr (.inl rfl))]; exact h2b dt sh hne⟩,
    ⟨by rw [hp _ _ _ (.inr (.inr rfl))]; exact h3a, fun dt sh hne => by rw [hp _ _ _ (.inr (.inr rfl))]; exact h3b dt sh hne⟩⟩

/-! #### Pinned Release-Only Variant (`d4GemmProdRelOnlyBody`) -/

set_option maxRecDepth 20000 in
private theorem gemmRelOnly_cut0_prepare_aux (cfg : D4GemmConfig) (r j : Fin 2)
    (b s1 s2 : BlockState)
    (hs1 : stepStmts (gemmTopStmts Bool.false cfg) b =
      some (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)))
    (hs2 : stepStmts (gemmActiveStmts Bool.false cfg)
      (s1.setReg "__triton_dist_control_4_condition" .bool [] (Tile.scalar Bool.true)) =
      some ((s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))).setReg
        "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)))) :
    ∃ cut,
      (d4GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut0Code Bool.false cfg ∧
      cut.next = some (gProdCounterRelOnly r, gemmAfterCounterCursor Bool.false cfg) := by
  have hnx : ((d4GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs r j) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmCut0Code Bool.false cfg, some (gProdCounterRelOnly r, gemmAfterCounterCursor Bool.false cfg)) := by
    fin_cases r
    all_goals
      conv_lhs => arg 2; step_code hs1
      conv_lhs => arg 2; step_code hs2
      rfl'
  cases h : (d4GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs r j) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-- Cut 0 `Cursor.prepare` theorem directly on the compiled pinned release-only body
`d4GemmProdRelOnlyBody cfg`: executes the exact same `gemmCut0Code false cfg` GEMM body and emits
`gProdCounterRelOnly r` (GPU `release`-only atomic add `+1` on `counter[0]`). -/
theorem gemmRelOnly_cut0_prepare (cfg : D4GemmConfig) (r j : Fin 2) (b : BlockState)
    (hready : GemmCut0Ready j b) :
    ∃ cut,
      (d4GemmProdRelOnlyBody cfg).start.prepare (gemmProdArgs r j) b = some cut ∧
      cut.evaluated.code = gemmCut0Code Bool.false cfg ∧
      cut.next = some (gProdCounterRelOnly r, gemmAfterCounterCursor Bool.false cfg) := by
  obtain ⟨hpid, hM, ⟨rows, hneq, hg⟩, ⟨e, he⟩⟩ := hready
  obtain ⟨s1, hs1_step, hs1_mem, _, _, _, hs1_pid, hs1_M, hs1_nbm, hs1_nbn, hs1_cond, _⟩ :=
    gemmTop_nonpersist_run cfg j b hpid hM
  have hg1 : ∀ i : Fin 2, i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = ((rows i).val : Int) := fun i => by
    have : i32MemVal s1 "gather_index_ptr" (2 * j.val + i.val) = i32MemVal b "gather_index_ptr" (2 * j.val + i.val) := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans (hg i)
  have he1 : i32MemVal s1 "expert_index_ptr" j.val = (e : Int) := by
    have : i32MemVal s1 "expert_index_ptr" j.val = i32MemVal b "expert_index_ptr" j.val := by
      simp [i32MemVal, BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped, hs1_mem]
    exact this.trans he
  obtain ⟨s2, hs2_step, _, _, _, _, hs2_a0, hs2_a1, _, _, _, _⟩ :=
    gemmActive_nonpersist_run cfg j s1 hs1_pid hs1_M hs1_nbm hs1_nbn rows hneq hg1 e he1
  have hs1_eq := setReg_idempotent hs1_cond
  have hs2_eq : (s2.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (("counter" : RegionName), 0))).setReg
      "__triton_dist_site0_arg1" .int [] (Tile.scalar (1 : Int)) = s2 := by
    rw [setReg_idempotent hs2_a0, setReg_idempotent hs2_a1]
  rw [← hs1_eq] at hs1_step hs2_step
  rw [← hs2_eq] at hs2_step
  exact gemmRelOnly_cut0_prepare_aux cfg r j b s1 s2 hs1_step hs2_step

/-! ### Section 7: Audit Pins (100% matched `#axiomsClean` and `#print_trust_assumptions`) -/

#axiomsClean laneGemmSum_nonpersist_eq_exact
#axiomsClean laneGemmSum_persist_eq_exact
#axiomsClean scaledLaneGemmVal_eq_exact
#axiomsClean laneGemmSum_tail_undef_corrupts
#axiomsClean gemmActive_nonpersist_run
#axiomsClean gemmActive_persist_run
#axiomsClean gemmCut0_step_and_foot
#axiomsClean gemmProd_cut0_prepare
#axiomsClean gemmProd_cut1_first_prepare
#axiomsClean gemmProd_cut1_last_prepare
#axiomsClean gemmProd_cut2_reset_prepare
#axiomsClean gemmCut1First_foot
#axiomsClean gemmCut1Last_foot
#axiomsClean gemmReset_step
#axiomsClean gemmReset_foot
#axiomsClean gemmRelOnly_cut0_prepare

/-- info: Trust assumptions used by laneGemmSum_nonpersist_eq_exact:
  none -/
#guard_msgs in #print_trust_assumptions laneGemmSum_nonpersist_eq_exact
/-- info: Trust assumptions used by laneGemmSum_persist_eq_exact:
  none -/
#guard_msgs in #print_trust_assumptions laneGemmSum_persist_eq_exact
/-- info: Trust assumptions used by scaledLaneGemmVal_eq_exact:
  none -/
#guard_msgs in #print_trust_assumptions scaledLaneGemmVal_eq_exact
/-- info: Trust assumptions used by laneGemmSum_tail_undef_corrupts:
  none -/
#guard_msgs in #print_trust_assumptions laneGemmSum_tail_undef_corrupts
/-- info: Trust assumptions used by gemmActive_nonpersist_run:
  none -/
#guard_msgs in #print_trust_assumptions gemmActive_nonpersist_run
/-- info: Trust assumptions used by gemmActive_persist_run:
  none -/
#guard_msgs in #print_trust_assumptions gemmActive_persist_run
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
/-- info: Trust assumptions used by gemmCut1First_foot:
  none -/
#guard_msgs in #print_trust_assumptions gemmCut1First_foot
/-- info: Trust assumptions used by gemmCut1Last_foot:
  none -/
#guard_msgs in #print_trust_assumptions gemmCut1Last_foot
/-- info: Trust assumptions used by gemmReset_step:
  none -/
#guard_msgs in #print_trust_assumptions gemmReset_step
/-- info: Trust assumptions used by gemmReset_foot:
  none -/
#guard_msgs in #print_trust_assumptions gemmReset_foot
/-- info: Trust assumptions used by gemmRelOnly_cut0_prepare:
  none -/
#guard_msgs in #print_trust_assumptions gemmRelOnly_cut0_prepare

end
end VeriTile.Bench.MoeReduceRS.CompiledGemmProducer
