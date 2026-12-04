-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-99
-- Licence: MIT
-- Changes: transcribed to Lean; declare the launch signature
import VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers

namespace VeriTile.Bench.MoeAllToAllInterNode
open VeriTile.Triton

/-- The shared parser-checked transcription of the pinned transpose helper. -/
abbrev transposeSource := VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers.transpose

/-- The host allocates i32 metadata and i64 signal words. The token buffers
share the dtype selected by the caller. The host stage is a runtime integer. -/
def interNodeSignature (payloadType : SourceDType) : CallSignature where
  pointers := [
    ("profiler_buf", .u64), ("in_splits_offsets", .i32), ("trans_in_splits_offsets", .i32),
    ("recv_splits_offsets", .i32), ("out_splits_offsets", .i32), ("per_node_offsets", .i32),
    ("local_store_offset", .i32), ("partial_sum_ptr", .i32), ("send_recv_num_tokens", .i32),
    ("signal_pad", .i64), ("grid_barrier_signal", .i64), ("input", payloadType),
    ("output", payloadType), ("transfer_buffer", payloadType)]
  scalars := [("stage", .integer)]
  constexpr := [
    "total_stages", "max_num_token", "sig_pad_len", "rank_in_row", "token_len_elem",
    "local_world_size", "num_expert_per_rank", "launch_cooperative_grid", "has_input_off",
    "profiling", "num_warps", "MAJOR_ALIGN", "COPY_BLOCK_SIZE"]

end VeriTile.Bench.MoeAllToAllInterNode
