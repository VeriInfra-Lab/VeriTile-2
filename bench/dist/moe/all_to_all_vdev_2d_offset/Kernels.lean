-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:44-53,146-156,203-220,291-292,297-309,545-565,593-614,678-695
-- Licence: MIT
-- Changes: transcribed to Lean; exact typed ABI declarations and a concrete BF16 original/repaired V1 tail client (one CTA barrier inserted before the block get)
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit

/-! D2's full pinned source and the single-barrier candidate are retained in
`SourceCases.lean.in`. These four signatures preserve the real launch ABI,
including the caller-selected payload dtype. The complete prefix, both exchange routes and original V1 now elaborate
in independent checked-frontend probes; ck(b) remains unsigned, and the
repaired V1 loop CTA barrier is outside that scope.
See REPORT.md and the exact positive/negative checks.
The BF16 tail clients below check the two source statements only, not the
surrounding loop, the prefix helper, the launch, or any execution theorem. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def prefixSignature : CallSignature where
  pointers := [("split_ptr", .i32),
    ("partial_sum_ptr", .i32),
    ("res_ptr", .i32)]
  scalars := [("M", .integer), ("N", .integer)]
  constexpr := ["num_warps", "exclusive", "MAJOR_ALIGN"]

def exchangeSignature : CallSignature where
  pointers := [("in_splits_offsets", .i32),
    ("out_splits_offsets", .i32),
    ("partial_sum_ptr", .i32),
    ("symm_signal_ptr", .i64)]
  scalars := []
  constexpr := ["num_expert_per_rank", "rank_in_row", "has_input_off", "extra_barrier", "num_warps"]

def v1Signature (payloadType : SourceDType) : CallSignature where
  pointers := [("profiler_buf", .u64),
    ("in_splits_offsets", .i32),
    ("out_splits_offsets", .i32),
    ("local_split_offset", .i32),
    ("partial_sum_ptr", .i32),
    ("signal_pad_ptr", .i64),
    ("recv_data", payloadType),
    ("send_data", payloadType)]
  scalars := []
  constexpr := ["token_stride", "num_expert_per_rank", "rank_in_row", "has_input_off", "MAJOR_ALIGN", "launch_cooperative_grid", "num_warps", "profiling"]

def v2Signature (payloadType : SourceDType) : CallSignature where
  pointers := [("profiler_buf", .u64),
    ("input", payloadType),
    ("output", payloadType),
    ("input_splits", .i32),
    ("output_splits", .i32),
    ("send_recv_num_tokens", .i32),
    ("symm_splits_workspace", .i32),
    ("symm_data_workspace", payloadType),
    ("partial_sum_ptr", .i32),
    ("signal_pad_ptr", .i64)]
  scalars := [("stage", .integer)]
  constexpr := ["total_stages", "rank_in_row", "token_len", "num_expert_per_rank", "profiling", "copy_to_symm_buffer", "launch_cooperative_grid", "num_warps", "COPY_BLOCK_SIZE"]

/-- A concrete BF16 interface for the V1 tail's already-computed registers;
this is not the whole V1 signature or a restriction of its payload type. -/
def pullTailBF16Signature : CallSignature where
  pointers := [("recv_data", .bf16), ("send_data", .bf16), ("source_offset", .i32)]
  scalars := [("write_offset", .i64), ("read_offset", .i64), ("chunk_size_bytes", .i64),
    ("peer", .integer), ("task_id", .integer), ("local_off", .i32)]
  constexpr := []

/-- The original tail, D2:291–292. The parameters name source registers after
its address/length computations; no assertion about their availability is made. -/
def originalPullTailBF16 (recv_data send_data source_offset : RegionName)
    (write_offset read_offset chunk_size_bytes peer task_id local_off : Int) : Body :=
  with_triton_call pullTailBF16Signature call_args [write_offset := write_offset, read_offset := read_offset,
    chunk_size_bytes := chunk_size_bytes, peer := peer, task_id := task_id, local_off := local_off] in triton {
    libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)
    tl.store(source_offset + task_id, local_off)  # write back
  }

/-- The same tail with the owner-directed pre-get CTA barrier. The complete
candidate serves both host V1 routes; this elaborated client is only its tail. -/
def repairedPullTailBF16 (recv_data send_data source_offset : RegionName)
    (write_offset read_offset chunk_size_bytes peer task_id local_off : Int) : Body :=
  with_triton_call pullTailBF16Signature call_args [write_offset := write_offset, read_offset := read_offset,
    chunk_size_bytes := chunk_size_bytes, peer := peer, task_id := task_id, local_off := local_off] in triton {
    __syncthreads()
    libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)
    tl.store(source_offset + task_id, local_off)  # write back
  }

/-- Structural audit of just the two compiled tails. Ignore register computations,
not stores or distributed calls. This says nothing about their execution/order. -/
private def tailEvents (body : Body) : List String :=
  body.nodes.flatMap fun node => match node with
  | .site site => [match site.call with
    | .extra .barrier => "cta-barrier"
    | .shmem (.copy (.get Bool.true) ..) => "get-nbi"
    | _ => "unexpected"]
  | .code stmts => stmts.filterMap fun stmt => match stmt with
    | .store .. => some "store"
    | .assign .. => none
    | _ => some "unexpected"
  | _ => ["unexpected"]

theorem original_tail_events (recv send source : RegionName) (w r n p t l : Int) :
    tailEvents (originalPullTailBF16 recv send source w r n p t l) = ["get-nbi", "store"] := rfl

theorem repaired_tail_events (recv send source : RegionName) (w r n p t l : Int) :
    tailEvents (repairedPullTailBF16 recv send source w r n p t l) =
      ["cta-barrier", "get-nbi", "store"] := rfl

#axiomsClean original_tail_events
#axiomsClean repaired_tail_events

end VeriTile.Bench.AllToAllVdev2DOffset
