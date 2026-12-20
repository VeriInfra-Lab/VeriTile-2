-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py:40-216
-- Licence: MIT
-- Changes: transcribed to Lean; quoted helper and phases of threadblock_swizzle_ag_moe_kernel from vendored threadblock_swizzle_ag_moe_triton.py:43-219 (local_segment_to_local_stage, setup/load and two int32 prefix phases at 2x2 specialization, tile index + barrier, stage-histogram zero at 2x2 specialization, stage-histogram relaxed atomic_add with keyword normalization, and swizzle scatter phase with symbolic TP_SIZE/NTILES_NEXT_POW_OF_2)
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Triton.DSL.PythonTensorTuples
import VeriTile.Triton.DSL.CallSignature

/-! Quoted helper and phases of `threadblock_swizzle_ag_moe_kernel`
(`threadblock_swizzle_ag_moe_triton.py:43-219`, vendored unmodified from
`ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`,
upstream lines 40–216).

`check_sources.py` verifies every quoted declaration and call signature against the pinned
Python AST of `threadblock_swizzle_ag_moe_triton.py`:
- `localStageFn`: `local_segment_to_local_stage` (upstream L40–42), checked via
  `check_statement_function`.
- `swizzleSig`: full call signature of `threadblock_swizzle_ag_moe_kernel` (upstream L96–117).
- `setupLoadTwoByTwo`: upstream L138–149 (`body[2:13]`, workspace index setup and initial load of
  `ntokens_by_rank_by_expert`), specialized to `N_EXPERTS = 2, TP_SIZE = 2` because
  `next_power_of_2` requires a static argument in `TritonExt.Constexpr`.
- `tileIndexPhase`: upstream L163–166 (`body[21:24]`, `tile_index`, `mask_tile_idx`, and CTA
  barrier), parameterized symbolically over `NTILES_NEXT_POW_OF_2` and `ntiles`.
- `stageHistZeroTwoByTwo`: upstream L138–145 and L181–182 (`body[2:10] + body[26:28]`, zeroing
  `ntiles_by_expert_by_stage` and CTA barrier), specialized to `N_EXPERTS = 2, TP_SIZE = 2`.
- `stageHistAtomicPhase`: upstream L163–164 and L182–185 (`body[21:23] + body[27:30]`, CTA barrier,
  relaxed GPU `tl.atomic_add` on `ntiles_by_expert_by_stage_ptr` returning
  `off_in_expert_in_stage`, and CTA barrier), parameterized symbolically over `TP_SIZE`,
  `NTILES_NEXT_POW_OF_2`, and `ntiles`, with phase-input loads for `expert_id` and `stage` and
  keyword order `mask=mask_tile_idx, sem="relaxed", scope="gpu"` checked for AST equivalence in
  `check_sources.py`.
- `swizzleScatterPhase`: upstream L163–164 and L199–211 (`body[21:23] + body[35:42]`, exclusive
  stage prefix-sum lookup `off_in_expert_by_stage`, destination slot
  `tile_index_by_expert_by_stage`, CTA barrier, and the four scatter stores into `expert_id_ptr`,
  `tiled_m_ptr`, `segment_start_ptr`, `segment_end_ptr`), parameterized symbolically over
  `TP_SIZE`, `NTILES_NEXT_POW_OF_2`, and `ntiles`, with phase-input loads for intermediate
  tile-indexed registers.

- `tilePrefixTwoByTwo`: upstream L138–160, including the transpose, both signed
  scans, reductions on the original axes, ceiling division and workspace stores.
- `stagePrefixTwoByTwo`: upstream L138–145 and L188–197, including the stage
  reload, inclusive row scan and store between the CTA barriers. Both prefix
  quotations use the two-rank, two-expert specialization.

Modelled outside the quotations:
- Upstream L137 (`thread_idx = tid(0)`, dead before L212).
- Upstream L168–178 (calls to `bisect_right_with_offset_kernel` at L81–92, invoking external
  `common_ops.bisect_right_kernel`, and `get_tile_stage` at L55–77).
- Upstream L212–216 (`thread_idx = tid(0)`, `if thread_idx == 0: tl.store(ntiles_ptr, ntiles)`,
  rejected by A14 implicit-region closing-barrier check without front-end change, and `DEBUG` print
  which is disabled at `DEBUG=False` in `allgather_group_gemm_fixed.py:257`).
Their exact arithmetic is modelled and proved in `Proofs/SwizzleKernel.lean`. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Quoted `@triton.jit` helper `local_segment_to_local_stage` (upstream L40–42). -/
def localStageFn : StatementJitFunction := triton_function (segment, rank, LOCAL_TP_SIZE)
    constexpr_args [LOCAL_TP_SIZE] {
  return (segment - rank + LOCAL_TP_SIZE) % LOCAL_TP_SIZE
}

/-- Complete call signature of `threadblock_swizzle_ag_moe_kernel` (upstream L96–117). -/
def swizzleSig : CallSignature where
  pointers := [
    ("ntokens_by_rank_by_expert_ptr", .i32),
    ("expert_id_ptr", .i32),
    ("tiled_m_ptr", .i32),
    ("segment_start_ptr", .i32),
    ("segment_end_ptr", .i32),
    ("ntiles_ptr", .i32),
    ("ntokens_by_expert_by_rank_acc_ptr", .i32),
    ("ntiles_by_expert_acc_ptr", .i32),
    ("ntiles_by_expert_by_stage_ptr", .i32),
    ("ntiles_by_expert_by_stage_acc_ptr", .i32)]
  scalars := [("rank", .i32)]
  constexpr := ["N_EXPERTS", "TP_SIZE", "LOCAL_TP_SIZE", "NTILES_NEXT_POW_OF_2", "BLOCK_SIZE_M", "DEBUG"]

/-- Call signature for the tile-index and barrier prelude (upstream L163–166). -/
def tileIdxSig : CallSignature where
  pointers := []
  scalars := [("ntiles", .i32)]
  constexpr := ["NTILES_NEXT_POW_OF_2"]

/-- Call signature for the stage-histogram relaxed `tl.atomic_add` phase (upstream L163–164, L182–185). -/
def stageHistAtomicSig : CallSignature where
  pointers := [
    ("ntiles_by_expert_by_stage_ptr", .i32),
    ("expert_id_in_ptr", .i32),
    ("stage_in_ptr", .i32)]
  scalars := [("ntiles", .i32)]
  constexpr := ["TP_SIZE", "NTILES_NEXT_POW_OF_2"]

/-- Call signature for the swizzle scatter phase (upstream L163–164, L199–211). -/
def swizzleScatterSig : CallSignature where
  pointers := [
    ("ntiles_by_expert_by_stage_acc_ptr", .i32),
    ("expert_id_ptr", .i32),
    ("tiled_m_ptr", .i32),
    ("segment_start_ptr", .i32),
    ("segment_end_ptr", .i32),
    ("expert_id_in_ptr", .i32),
    ("stage_in_ptr", .i32),
    ("off_by_expert_in_ptr", .i32),
    ("off_in_expert_in_stage_in_ptr", .i32),
    ("segment_start_in_ptr", .i32),
    ("segment_end_in_ptr", .i32)]
  scalars := [("ntiles", .i32)]
  constexpr := ["TP_SIZE", "NTILES_NEXT_POW_OF_2"]

set_option linter.unusedVariables false in
/-- Phase 1 (upstream L138–149) at `N_EXPERTS = 2, TP_SIZE = 2, LOCAL_TP_SIZE = 2,
NTILES_NEXT_POW_OF_2 = 4, BLOCK_SIZE_M = 2, DEBUG = false`: workspace index setup and masked load
of `ntokens_by_rank_by_expert`. -/
def setupLoadTwoByTwo
    (ntokens_by_rank_by_expert_ptr expert_id_ptr tiled_m_ptr segment_start_ptr segment_end_ptr
     ntiles_ptr ntokens_by_expert_by_rank_acc_ptr ntiles_by_expert_acc_ptr
     ntiles_by_expert_by_stage_ptr ntiles_by_expert_by_stage_acc_ptr : RegionName)
    (rank : Int) : ComputeKernel :=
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
    offs_by_rank_by_expert = offs_by_rank[:, None] * N_EXPERTS + offs_by_expert[None, :]
    mask_by_rank_by_expert = mask_by_rank[:, None] & mask_by_expert[None, :]
    ntokens_by_rank_by_expert = tl.load(ntokens_by_rank_by_expert_ptr + offs_by_rank_by_expert,
                                        mask=mask_by_rank_by_expert)
}

set_option linter.unusedVariables false in
/-- Upstream L138–160. Compute both the per-rank and padded tile prefixes. -/
def tilePrefixTwoByTwo
    (ntokens_by_rank_by_expert_ptr expert_id_ptr tiled_m_ptr segment_start_ptr segment_end_ptr
     ntiles_ptr ntokens_by_expert_by_rank_acc_ptr ntiles_by_expert_acc_ptr
     ntiles_by_expert_by_stage_ptr ntiles_by_expert_by_stage_acc_ptr : RegionName)
    (rank : Int) : ComputeKernel :=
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
    offs_by_rank_by_expert = offs_by_rank[:, None] * N_EXPERTS + offs_by_expert[None, :]
    mask_by_rank_by_expert = mask_by_rank[:, None] & mask_by_expert[None, :]
    ntokens_by_rank_by_expert = tl.load(ntokens_by_rank_by_expert_ptr + offs_by_rank_by_expert,
                                        mask=mask_by_rank_by_expert)

    ntokens_by_expert_by_rank = ntokens_by_rank_by_expert.T
    ntokens_by_expert_by_rank_acc = tl.cumsum(ntokens_by_expert_by_rank, axis=1)
    ntokens_by_expert = tl.sum(ntokens_by_rank_by_expert, axis=0)
    ntiles_by_expert = tl.cdiv(ntokens_by_expert, BLOCK_SIZE_M)
    ntiles_by_expert_acc = tl.cumsum(ntiles_by_expert, axis=0)
    ntiles = tl.sum(ntiles_by_expert)

    tl.store(ntokens_by_expert_by_rank_acc_ptr + offs_by_expert_by_rank, ntokens_by_expert_by_rank_acc,
             mask=mask_by_expert_by_rank)
    tl.store(ntiles_by_expert_acc_ptr + offs_by_expert, ntiles_by_expert_acc)
}

set_option linter.unusedVariables false in
/-- Upstream L138–145 and L188–197. Reload the stage counts and store
their inclusive prefix between the two CTA barriers. -/
def stagePrefixTwoByTwo
    (ntokens_by_rank_by_expert_ptr expert_id_ptr tiled_m_ptr segment_start_ptr segment_end_ptr
     ntiles_ptr ntokens_by_expert_by_rank_acc_ptr ntiles_by_expert_acc_ptr
     ntiles_by_expert_by_stage_ptr ntiles_by_expert_by_stage_acc_ptr : RegionName)
    (rank : Int) : Body :=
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
    __syncthreads()
    tl.store(
        ntiles_by_expert_by_stage_acc_ptr + offs_by_expert_by_rank,
        ntiles_by_expert_by_stage_acc,
        mask=mask_by_expert_by_rank,
    )
    __syncthreads()
}

/-- Tile-index mask construction and CTA barrier (upstream L163–166), parameterized symbolically
over `NTILES_NEXT_POW_OF_2` and `ntiles`. -/
def tileIndexPhase (NTILES_NEXT_POW_OF_2 : Nat) (ntiles : Int) : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call tileIdxSig call_args [ntiles := ntiles] in triton {
    tile_index = tl.arange(0, NTILES_NEXT_POW_OF_2)
    mask_tile_idx = tile_index < ntiles
    __syncthreads()
}

set_option linter.unusedVariables false in
/-- Stage-histogram zero initialization and CTA barrier (upstream L138–145, L181–182) at
`N_EXPERTS = 2, TP_SIZE = 2`. -/
def stageHistZeroTwoByTwo
    (ntokens_by_rank_by_expert_ptr expert_id_ptr tiled_m_ptr segment_start_ptr segment_end_ptr
     ntiles_ptr ntokens_by_expert_by_rank_acc_ptr ntiles_by_expert_acc_ptr
     ntiles_by_expert_by_stage_ptr ntiles_by_expert_by_stage_acc_ptr : RegionName)
    (rank : Int) : Body :=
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
    tl.store(ntiles_by_expert_by_stage_ptr + offs_by_expert_by_rank, 0, mask=mask_by_expert_by_rank)
    __syncthreads()
}

/-- Stage-histogram relaxed GPU `tl.atomic_add` phase (upstream L163–164, L182–185),
parameterized symbolically over `TP_SIZE`, `NTILES_NEXT_POW_OF_2`, and `ntiles`.
Phase-input pointers `expert_id_in_ptr` and `stage_in_ptr` supply the registers computed in the
modelled bisect/stage phase (L168–178). -/
def stageHistAtomicPhase
    (ntiles_by_expert_by_stage_ptr expert_id_in_ptr stage_in_ptr : RegionName)
    (TP_SIZE NTILES_NEXT_POW_OF_2 : Nat) (ntiles : Int) : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call stageHistAtomicSig call_args [ntiles := ntiles] in triton {
    tile_index = tl.arange(0, NTILES_NEXT_POW_OF_2)
    mask_tile_idx = tile_index < ntiles
    expert_id = tl.load(expert_id_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    stage = tl.load(stage_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    __syncthreads()
    off_in_expert_in_stage = tl.atomic_add(ntiles_by_expert_by_stage_ptr + expert_id * TP_SIZE + stage, 1,
                                           mask=mask_tile_idx, sem="relaxed", scope="gpu")
    __syncthreads()
}

/-- Swizzle scatter output phase (upstream L163–164, L199–211), parameterized symbolically over
`TP_SIZE`, `NTILES_NEXT_POW_OF_2`, and `ntiles`: exclusive stage prefix-sum lookup, destination
slot computation, CTA barrier, and masked stores into `expert_id_ptr`, `tiled_m_ptr`,
`segment_start_ptr`, and `segment_end_ptr`. -/
def swizzleScatterPhase
    (ntiles_by_expert_by_stage_acc_ptr expert_id_ptr tiled_m_ptr segment_start_ptr segment_end_ptr
     expert_id_in_ptr stage_in_ptr off_by_expert_in_ptr off_in_expert_in_stage_in_ptr
     segment_start_in_ptr segment_end_in_ptr : RegionName)
    (TP_SIZE NTILES_NEXT_POW_OF_2 : Nat) (ntiles : Int) : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call swizzleScatterSig call_args [ntiles := ntiles] in triton {
    tile_index = tl.arange(0, NTILES_NEXT_POW_OF_2)
    mask_tile_idx = tile_index < ntiles
    expert_id = tl.load(expert_id_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    stage = tl.load(stage_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    off_by_expert = tl.load(off_by_expert_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    off_in_expert_in_stage = tl.load(off_in_expert_in_stage_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    segment_start = tl.load(segment_start_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    segment_end = tl.load(segment_end_in_ptr + tile_index, mask=mask_tile_idx, other=0)
    off_in_expert_by_stage = tl.where(
        stage == 0,
        0,
        tl.load(ntiles_by_expert_by_stage_acc_ptr + expert_id * TP_SIZE + stage - 1, mask=mask_tile_idx, other=0),
    )
    tile_index_by_expert_by_stage = off_by_expert + off_in_expert_by_stage + off_in_expert_in_stage
    __syncthreads()
    tl.store(expert_id_ptr + tile_index_by_expert_by_stage, expert_id, mask=mask_tile_idx)
    tl.store(tiled_m_ptr + tile_index_by_expert_by_stage, tile_index, mask=mask_tile_idx)
    tl.store(segment_start_ptr + tile_index_by_expert_by_stage, segment_start, mask=mask_tile_idx)
    tl.store(segment_end_ptr + tile_index_by_expert_by_stage, segment_end, mask=mask_tile_idx)
}

end VeriTile.Bench.MoeAGGroupGemm.Swizzle
