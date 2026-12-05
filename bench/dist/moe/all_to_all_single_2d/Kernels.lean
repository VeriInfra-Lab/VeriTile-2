-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_single_2d.py:35-113
-- Licence: MIT
-- Changes: transcribed to Lean; verbatim `all_to_all_single_2d_kernel` (`D1:43-72`), complete inter-node launch (`IS_INTRA_NODE=False`) of `cp_from_recv_buf` with typed signature and `with_local_jit_helpers`, plus the `IS_INTRA_NODE=True` K11 barrier prefix. Remaining verbatim `cp_from_recv_buf` diagnostics are checked in `SourceCases.lean.in`.
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Dist.Frontend.TritonExt.Range

/-! Typed launch signatures and elaborable Lean quotations for MoE D1
(`all_to_all_single_2d.py`).

`check_sources.py` checks:
- complete verbatim `all_to_all_single_2d_kernel` (which elaborates as a
  distributed `Body` under `#1094` and is compiled below as well as in
  `SourceCases.lean.in`) and `cp_from_recv_buf` bodies and typed `CallSignature`
  contracts against `all_to_all_single_2d.py` using
  `scripts/bench/jit_correspondence.py`, together with the two remaining
  frontend diagnostics (`SignedSum`'s `get_element_at index must be scalar`
  across `barrier_all_intra_node_atomic_cas_block` at `D1:93`, tracked in
  `#1095`);
- the complete folded `IS_INTRA_NODE=False` body (`cp_from_recv_buf_inter`
  below), which elaborates as a typed `ComputeKernel` via `with_local_jit_helpers`. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range
open scoped VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedVariables false

/-- Typed call signature for `all_to_all_single_2d_kernel` (`D1:43-53`).
The default context allocates `send_buf`/`recv_buf` as `torch.bfloat16` (`D1:123-127`)
and `input_splits`/`output_splits` as `int32` split vectors. -/
def sendSignature : CallSignature where
  pointers := [
    ("data_src_ptr", .bf16), ("data_dst_ptr", .bf16),
    ("input_split_ptr", .i32), ("output_split_ptr", .i32)]
  scalars := [("rank", .integer)]
  constexpr := ["WORLD_SIZE", "MAX_M", "HIDDEN_DIM", "ELEMENT_SIZE"]

/-- Typed call signature for `cp_from_recv_buf` (`D1:76-90`). -/
def copySignature : CallSignature where
  pointers := [
    ("intra_node_sync_buf_ptr", .i32), ("output_ptr", .bf16),
    ("recv_buf_ptr", .bf16), ("output_split_ptr", .i32)]
  scalars := [("local_rank", .integer), ("rank", .integer)]
  constexpr := ["local_world_size", "WORLD_SIZE", "MAX_M", "HIDDEN_DIM",
    "BLOCK_SIZE_M", "BLOCK_SIZE", "IS_INTRA_NODE"]

/-- Typed call signature for the folded `IS_INTRA_NODE=False` launch of
`cp_from_recv_buf` (omitting `IS_INTRA_NODE` after constexpr folding). -/
def copyInterSignature : CallSignature where
  pointers := [
    ("intra_node_sync_buf_ptr", .i32), ("output_ptr", .bf16),
    ("recv_buf_ptr", .bf16), ("output_split_ptr", .i32)]
  scalars := [("local_rank", .integer), ("rank", .integer)]
  constexpr := ["local_world_size", "WORLD_SIZE", "MAX_M", "HIDDEN_DIM",
    "BLOCK_SIZE_M", "BLOCK_SIZE"]

/-- Complete verbatim `all_to_all_single_2d_kernel` (`D1:43-72`), elaborating
as a distributed `Body` with `with_local_jit_helpers` and `sendSignature`
under guarded strided-loop subtraction (`#1094`). -/
def all_to_all_single_2d_kernel
    (data_src_ptr data_dst_ptr input_split_ptr output_split_ptr : RegionName)
    (rank : Nat)
    (WORLD_SIZE MAX_M HIDDEN_DIM ELEMENT_SIZE : Nat) :
    Body := with_local_jit_helpers in with_triton_call sendSignature call_args [
      rank := rank
    ] in triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  offset_pos = tl.arange(0, WORLD_SIZE)
  input_splits = tl.load(input_split_ptr + offset_pos)
  input_splits_cumsum = tl.cumsum(input_splits, axis=0)
  for tgt_rank in range(pid, WORLD_SIZE, npid):
      input_row_start = 0
      if tgt_rank > 0:
          input_row_start = get_element_at(input_splits_cumsum, tgt_rank - 1)
      input_row_end = get_element_at(input_splits_cumsum, tgt_rank)
      data_size = (input_row_end - input_row_start) * HIDDEN_DIM * ELEMENT_SIZE
      src_ptr = data_src_ptr + input_row_start * HIDDEN_DIM
      dst_ptr = data_dst_ptr + rank * MAX_M * HIDDEN_DIM
      libshmem_device.putmem_nbi_block(
          dst_ptr,
          src_ptr,
          data_size,
          tgt_rank,
      )
}

/-- Complete folded `IS_INTRA_NODE=False` launch of `cp_from_recv_buf` (`D1:91, 95-112`),
elaborating with `with_local_jit_helpers` (`get_element_at`, `tl.cumsum`, `tl.cdiv`)
and the pinned BF16/int32 launch ABI. -/
def cp_from_recv_buf_inter
    (intra_node_sync_buf_ptr output_ptr recv_buf_ptr output_split_ptr : RegionName)
    (local_rank rank : Nat)
    (local_world_size WORLD_SIZE MAX_M HIDDEN_DIM BLOCK_SIZE_M BLOCK_SIZE : Nat) :
    ComputeKernel := with_local_jit_helpers in with_triton_call copyInterSignature call_args [
      local_rank := local_rank, rank := rank
    ] in triton {
  pid = tl.program_id(0)
  offset_pos = tl.arange(0, WORLD_SIZE)
  output_splits = tl.load(output_split_ptr + offset_pos)
  output_splits_cumsum = tl.cumsum(output_splits, axis=0)
  n_row = tl.load(output_split_ptr + pid)
  output_row_offset = 0
  if pid > 0:
      output_row_offset = get_element_at(output_splits_cumsum, pid - 1)
  mask = tl.arange(0, BLOCK_SIZE) < HIDDEN_DIM
  offset_m = tl.arange(0, BLOCK_SIZE_M)
  offset = tl.arange(0, BLOCK_SIZE)

  for bid in range(0, tl.cdiv(n_row, BLOCK_SIZE_M)):
      data = tl.load(
          recv_buf_ptr + pid * MAX_M * HIDDEN_DIM + bid * BLOCK_SIZE_M * HIDDEN_DIM + offset_m[:, None] * HIDDEN_DIM +
          offset[None, :], mask=mask[None, :] & (bid * BLOCK_SIZE_M + offset_m[:, None] < n_row))
      tl.store(
          output_ptr + (output_row_offset + bid * BLOCK_SIZE_M + offset_m[:, None]) * HIDDEN_DIM + offset[None, :],
          data, mask=mask[None, :] & (bid * BLOCK_SIZE_M + offset_m[:, None] < n_row))
}

/-- Intra-node barrier prefix of `cp_from_recv_buf` (`D1:91-94`, with `IS_INTRA_NODE=True`),
elaborating as a distributed `Body` under implicit SIMT-region inference (#912). -/
def cp_from_recv_buf_barrier
    (intra_node_sync_buf_ptr : RegionName)
    (local_rank rank local_world_size : Nat) :
    Body := triton {
  pid = tl.program_id(0)
  barrier_all_intra_node_atomic_cas_block(
    local_rank, rank, local_world_size,
    intra_node_sync_buf_ptr + pid * local_world_size)
}

/-- `cp_from_recv_buf_inter` projects cleanly to an algorithm kernel
(`toAlgorithm?.isOk = true`) on the concrete 2-rank, 4-hidden-dim instance. -/
theorem cp_from_recv_buf_inter_projects :
    ((cp_from_recv_buf_inter "sync" "out" "recv" "splits" 0 0 2 2 4 4 2 4).toAlgorithm?).isOk =
      Bool.true := by
  rfl

/-- `cp_from_recv_buf_inter` lists `output_ptr` (`"out"`) as its sole output region
on the concrete 2-rank, 4-hidden-dim instance. -/
theorem cp_from_recv_buf_inter_outputs :
    (cp_from_recv_buf_inter "sync" "out" "recv" "splits" 0 0 2 2 4 4 2 4).outputs = ["out"] := by
  rfl

#axiomsClean cp_from_recv_buf_inter_projects
#axiomsClean cp_from_recv_buf_inter_outputs

end VeriTile.Bench.MoeAllToAllSingle2D
