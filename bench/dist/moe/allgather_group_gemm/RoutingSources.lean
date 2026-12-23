-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:86-166
-- Licence: MIT
-- Changes: transcribed to Lean; quoted phases of calc_sorted_gather_index_kernel from allgather_group_gemm_fixed.py:89-169 (setup/zero and prefix sums at 2x2 specialization, histogram atomic phase with positional range step, 0xffffffff padding phase, and scatter atomic phase with symbolic block/shape parameters)
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Triton.DSL.PythonTensorTuples
import VeriTile.Triton.DSL.CallSignature

/-! Quoted phases of `calc_sorted_gather_index_kernel` (`allgather_group_gemm_fixed.py:89-169`,
identical in AST to `allgather_group_gemm.py:86-166`).

`check_sources.py` verifies each quoted phase against the pinned Python AST of
`calc_sorted_gather_index_kernel`:
- `setupZeroTwoByTwo`: lines 103–121 (workspace index setup, zeroing `ntokens_by_rank_by_expert`,
  and CTA barrier), specialized to `TP_SIZE = 2, NUM_EXPERTS = 2` because `next_power_of_2`
  requires a static argument in `TritonExt.Constexpr`.
- `histPhase`: lines 105–109 and 122–129 (relaxed GPU `tl.atomic_add` histogram loop and CTA
  barrier), parameterized symbolically over `TP_SIZE`, `NUM_EXPERTS`, `TOPK`, `BLOCK_SIZE`, and
  `ntokens` (the Python `step=1` keyword in `range(pid, num_blocks, step=1)` is written as
  positional `1`, checked for AST equivalence in `check_sources.py`).
- `prefixTwoByTwo`: lines 103–119 and 130–145 (transpose, int32 scans, sums, padding
  and stores with three barriers) at the same two-by-two geometry.
- `padPhase`: lines 148–151 (the `0xffffffff` padding fill loop over `[0, M_pad)` and CTA barrier),
  parameterized symbolically over `BLOCK_SIZE` and `M_pad`.
- `scatterPhase`: lines 105–109 and 153–169 (exclusive prefix-sum lookups, relaxed GPU
  `tl.atomic_add` slot allocation, and scatter store into `sorted_pad_gather_index_ptr`),
  parameterized symbolically over `TP_SIZE`, `NUM_EXPERTS`, `TOPK`, `BLOCK_SIZE`, and `ntokens`.

The separate phase starts from the post-histogram buffer. `prefixResetTwoByTwo`
extends `prefixTwoByTwo` through the L147 counter reset (`cs_body[34]`, zeroing
`ntokens_by_rank_by_expert_ptr` before the scatter phase); `setupZeroThreeByThree`
and `prefixResetThreeByThree` add a non-power-of-two `3×3` specialization
(`next_power_of_2(3) = 4`) exercising non-trivial masks (`mask_by_rank`,
`mask_by_expert`, `mask_by_expert_by_rank`, `mask_by_rank_by_expert`, `mask_raval`).
`Proofs/RoutingKernels.lean` models the arithmetic symbolically over arbitrary
geometries; `tests/lean/dist/D6RoutingKernels.lean` proves concrete reflected-execution
correspondence between `prefixResetTwoByTwo` / `prefixResetThreeByThree` and that
functional model, while general symbolic refinement across all shapes remains open. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Routing
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Call signature of `calc_sorted_gather_index_kernel` (`allgather_group_gemm_fixed.py:89-102`). -/
def calcSortedSig : CallSignature where
  pointers := [
    ("topk_ids_ptr", .i32),
    ("sorted_pad_gather_index_ptr", .i32),
    ("ntokens_pad_by_expert_acc_ptr", .i32),
    ("ntokens_by_rank_by_expert_ptr", .i32),
    ("ntokens_by_expert_by_rank_acc_ptr", .i32),
    ("M_pad_ptr", .i32)]
  scalars := [("ntokens", .i32)]
  constexpr := ["TP_SIZE", "NUM_EXPERTS", "TOPK", "TILE_SIZE_M", "BLOCK_SIZE"]

/-- Call signature for the `0xffffffff` padding fill loop (`allgather_group_gemm_fixed.py:148-151`). -/
def padLoopSig : CallSignature where
  pointers := [("sorted_pad_gather_index_ptr", .i32)]
  scalars := [("M_pad", .i32)]
  constexpr := ["BLOCK_SIZE"]

set_option linter.unusedVariables false in
/-- Phase 1 (lines 103–121) at `TP_SIZE = 2, NUM_EXPERTS = 2, TOPK = 1, TILE_SIZE_M = 2, BLOCK_SIZE = 4`:
workspace index setup, zeroing `ntokens_by_rank_by_expert`, and `__syncthreads()`. -/
def setupZeroTwoByTwo (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (ntokens : Int) : Body :=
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
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_raval)
    __syncthreads()
}

set_option linter.unusedVariables false in
/-- Phase 2 (lines 105–109, 122–129): relaxed GPU `tl.atomic_add` histogram loop and
`__syncthreads()`, parameterized over arbitrary `TP_SIZE`, `NUM_EXPERTS`, `TOPK`, `TILE_SIZE_M`,
`BLOCK_SIZE`, and `ntokens`. -/
def histPhase (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (TP_SIZE NUM_EXPERTS TOPK TILE_SIZE_M BLOCK_SIZE : Nat) (ntokens : Int) : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call calcSortedSig call_args [ntokens := ntokens] in triton {
    ntokens_per_rank = ntokens // TP_SIZE
    M_per_rank = ntokens_per_rank * TOPK
    M = ntokens * TOPK
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(M, BLOCK_SIZE)
    for n in range(pid, num_blocks, 1):
        off = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = off < M
        expert_id = tl.load(topk_ids_ptr + off, mask=mask)
        rank = off // M_per_rank
        tl.atomic_add(ntokens_by_rank_by_expert_ptr + expert_id + rank * NUM_EXPERTS, 1, mask=mask, sem="relaxed",
                      scope="gpu")
    __syncthreads()
}

set_option linter.unusedVariables false in
/-- Prefix phase (L130–145) with the L103–119 setup at two ranks and two experts.
The input is the histogram after the counting barrier. -/
def prefixTwoByTwo (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (ntokens : Int) : Body :=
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
    __syncthreads()
    ntokens_by_expert_by_rank = ntokens_by_rank_by_expert.T

    ntokens_by_expert_by_rank_acc = tl.cumsum(ntokens_by_expert_by_rank, axis=1)
    ntokens_by_expert = tl.sum(ntokens_by_expert_by_rank, axis=1)
    ntokens_pad_by_expert = tl.cdiv(ntokens_by_expert, TILE_SIZE_M) * TILE_SIZE_M
    ntokens_pad_by_expert_acc = tl.cumsum(ntokens_pad_by_expert, axis=0)
    M_pad = tl.sum(ntokens_pad_by_expert)
    tl.store(M_pad_ptr, M_pad)
    __syncthreads()
    tl.store(ntokens_pad_by_expert_acc_ptr + offs_by_expert, ntokens_pad_by_expert_acc, mask=mask_by_expert)
    tl.store(ntokens_by_expert_by_rank_acc_ptr + offs_by_expert_by_rank, ntokens_by_expert_by_rank_acc,
             mask=mask_by_expert_by_rank)
    __syncthreads()
}

/-- Phase 4 padding fill (lines 148–151): fills `sorted_pad_gather_index[0 .. M_pad)` with
`0xffffffff` (`-1` as int32) followed by `__syncthreads()`, parameterized over arbitrary
`BLOCK_SIZE` and `M_pad`. -/
def padPhase (sorted_pad_gather_index_ptr : RegionName) (BLOCK_SIZE : Nat) (M_pad : Int) : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call padLoopSig call_args [M_pad := M_pad] in triton {
    pid = tl.program_id(0)
    for n in range(pid, tl.cdiv(M_pad, BLOCK_SIZE), 1):
        off = tl.arange(0, BLOCK_SIZE) + n * BLOCK_SIZE
        tl.store(sorted_pad_gather_index_ptr + off, 0xffffffff, mask=off < M_pad)
    __syncthreads()
}

set_option linter.unusedVariables false in
/-- Phase 5 (lines 105–109, 153–169): exclusive prefix-sum offset loads, relaxed GPU
`tl.atomic_add` slot assignment, and scatter store of `off` into `sorted_pad_gather_index_ptr`,
parameterized over arbitrary `TP_SIZE`, `NUM_EXPERTS`, `TOPK`, `TILE_SIZE_M`, `BLOCK_SIZE`, and
`ntokens`. -/
def scatterPhase (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (TP_SIZE NUM_EXPERTS TOPK TILE_SIZE_M BLOCK_SIZE : Nat) (ntokens : Int) : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call calcSortedSig call_args [ntokens := ntokens] in triton {
    ntokens_per_rank = ntokens // TP_SIZE
    M_per_rank = ntokens_per_rank * TOPK
    M = ntokens * TOPK
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(M, BLOCK_SIZE)
    for n in range(pid, num_blocks, 1):
        off = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = off < M
        expert_id = tl.load(topk_ids_ptr + off, mask=mask)
        rank = off // M_per_rank
        off_by_expert_pad = tl.where(expert_id == 0, 0,
                                     tl.load(ntokens_pad_by_expert_acc_ptr + expert_id - 1, mask=mask, other=0))
        off_in_expert_by_rank = tl.where(
            rank == 0, 0, tl.load(ntokens_by_expert_by_rank_acc_ptr + expert_id * TP_SIZE + rank - 1, mask=mask,
                                  other=0))
        token_index_in_rank_in_expert = tl.atomic_add(ntokens_by_rank_by_expert_ptr + rank * NUM_EXPERTS + expert_id, 1,
                                                      mask=mask, sem="relaxed", scope="gpu")
        tl.store(
            sorted_pad_gather_index_ptr + off_by_expert_pad + off_in_expert_by_rank + token_index_in_rank_in_expert,
            off,
            mask=mask,
        )
}

set_option linter.unusedVariables false in
/-- UNSIGNED. Prefix phase with the L147 counter reset (L103–119 and L130–147) at
`TP_SIZE = 2, NUM_EXPERTS = 2, TOPK = 1, TILE_SIZE_M = 2, BLOCK_SIZE = 4`.
Extends `prefixTwoByTwo` by quoting `cs_body[34]` (`tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_raval)`),
which zeroes the counter buffer before Phase 5's scatter `tl.atomic_add`. -/
def prefixResetTwoByTwo (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (ntokens : Int) : Body :=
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
    __syncthreads()
    ntokens_by_expert_by_rank = ntokens_by_rank_by_expert.T

    ntokens_by_expert_by_rank_acc = tl.cumsum(ntokens_by_expert_by_rank, axis=1)
    ntokens_by_expert = tl.sum(ntokens_by_expert_by_rank, axis=1)
    ntokens_pad_by_expert = tl.cdiv(ntokens_by_expert, TILE_SIZE_M) * TILE_SIZE_M
    ntokens_pad_by_expert_acc = tl.cumsum(ntokens_pad_by_expert, axis=0)
    M_pad = tl.sum(ntokens_pad_by_expert)
    tl.store(M_pad_ptr, M_pad)
    __syncthreads()
    tl.store(ntokens_pad_by_expert_acc_ptr + offs_by_expert, ntokens_pad_by_expert_acc, mask=mask_by_expert)
    tl.store(ntokens_by_expert_by_rank_acc_ptr + offs_by_expert_by_rank, ntokens_by_expert_by_rank_acc,
             mask=mask_by_expert_by_rank)
    __syncthreads()
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_raval)
}

set_option linter.unusedVariables false in
/-- UNSIGNED. Phase 1 (L103–121) at non-power-of-two geometry
`TP_SIZE = 3, NUM_EXPERTS = 3, TOPK = 1, TILE_SIZE_M = 2, BLOCK_SIZE = 4`:
`next_power_of_2(3) = 4`, so `mask_by_expert`, `mask_by_rank`, and `mask_raval`
(`offs_ravel < 9` out of `16`) are genuinely non-trivial. -/
def setupZeroThreeByThree (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (ntokens : Int) : Body :=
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
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_raval)
    __syncthreads()
}

set_option linter.unusedVariables false in
/-- UNSIGNED. Prefix phase with L147 counter reset (L103–119 and L130–147) at non-power-of-two
geometry `TP_SIZE = 3, NUM_EXPERTS = 3, TOPK = 1, TILE_SIZE_M = 2, BLOCK_SIZE = 4`
(`next_power_of_2(3) = 4`), exercising non-trivial 2D and raveled padding masks. -/
def prefixResetThreeByThree (topk_ids_ptr sorted_pad_gather_index_ptr ntokens_pad_by_expert_acc_ptr
     ntokens_by_rank_by_expert_ptr ntokens_by_expert_by_rank_acc_ptr M_pad_ptr : RegionName)
    (ntokens : Int) : Body :=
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
    __syncthreads()
    ntokens_by_expert_by_rank = ntokens_by_rank_by_expert.T

    ntokens_by_expert_by_rank_acc = tl.cumsum(ntokens_by_expert_by_rank, axis=1)
    ntokens_by_expert = tl.sum(ntokens_by_expert_by_rank, axis=1)
    ntokens_pad_by_expert = tl.cdiv(ntokens_by_expert, TILE_SIZE_M) * TILE_SIZE_M
    ntokens_pad_by_expert_acc = tl.cumsum(ntokens_pad_by_expert, axis=0)
    M_pad = tl.sum(ntokens_pad_by_expert)
    tl.store(M_pad_ptr, M_pad)
    __syncthreads()
    tl.store(ntokens_pad_by_expert_acc_ptr + offs_by_expert, ntokens_pad_by_expert_acc, mask=mask_by_expert)
    tl.store(ntokens_by_expert_by_rank_acc_ptr + offs_by_expert_by_rank, ntokens_by_expert_by_rank_acc,
             mask=mask_by_expert_by_rank)
    __syncthreads()
    tl.store(ntokens_by_rank_by_expert_ptr + offs_ravel, 0, mask=mask_raval)
}

end VeriTile.Bench.MoeAGGroupGemm.Routing
