-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py (kernel_gemm_rs_producer_persistent)
-- Licence: MIT
-- Changes: typed call signature and shape family for the pinned persistent GEMM producer.
import VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.K19
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
open scoped VeriTile.Dist.Frontend.TritonDist

/-- BF16 input, transposed weight and GEMM output for the pinned host launch. -/
def producerSignature : CallSignature where
  pointers := [("a_ptr", .bf16), ("b_ptr", .bf16), ("c_ptr", .bf16),
               ("barrier_ptr", .i64), ("counter_ptr", .i32)]
  scalars := [("M", .integer), ("N", .integer), ("K", .integer), ("local_world_size", .integer)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "EPILOGUE_SUBTILE", "NUM_SMS"]

/-- Complete quoted producer. The M/N/K family indices must match the signed runtime
registers. The SM bound is the caller obligation on the signed cursor subtraction. -/
def producer (a_ptr b_ptr c_ptr barrier_ptr counter_ptr : RegionName)
    (M N K BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K GROUP_SIZE_M NUM_SMS : Nat)
    (_fits : NUM_SMS < 2^31) (EPILOGUE_SUBTILE : Bool) : Body := with_triton_signature producerSignature in triton {
    """
    The 'kernel_gemm_rs_producer_persistent' kernel is almost identical to a regular Triton GEMM kernel, with only two minor differences:
    1. The computation order of tiles is swizzled according to the rank.
    2. There is an additional operation to set the barrier in the epilogue.
    """
    rank = dl.rank()
    num_ranks = dl.num_ranks()
    dtype = c_ptr.dtype.element_ty
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n
    node_id = rank // local_world_size
    nnodes = num_ranks // local_world_size

    a_desc = tl.make_tensor_descriptor(
        a_ptr,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr,
        shape=[N, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
    )
    c_desc = tl.make_tensor_descriptor(
        c_ptr,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[
            BLOCK_SIZE_M,
            BLOCK_SIZE_N if not EPILOGUE_SUBTILE else BLOCK_SIZE_N // 2,
        ],
    )

    tiles_per_SM = num_tiles // NUM_SMS
    if start_pid < num_tiles % NUM_SMS:
        tiles_per_SM += 1

    tile_id = start_pid - NUM_SMS
    ki = -1

    pid_m = 0
    pid_n = 0
    offs_am = 0
    offs_bn = 0

    M_per_rank = M // num_ranks
    # M_per_rank % BLOCK_SIZE_M == 0 is guaranteed by the caller
    num_pid_m_per_rank = M_per_rank // BLOCK_SIZE_M

    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for _ in range(0, k_tiles * tiles_per_SM):
        ki = tl.where(ki == k_tiles - 1, 0, ki + 1)
        if ki == 0:
            tile_id += NUM_SMS
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            m_rank = pid_m // num_pid_m_per_rank
            pid_m_intra_rank = pid_m - m_rank * num_pid_m_per_rank
            """
            Difference 1: Based on the m dimension, calculate the target rank where the output data will be scattered to.
            Then, perform a swizzle operation according to the local rank and the node_id of the current GPU.
            This ensures that during communication, the data sent and received by each rank is balanced, maximizing the utilization of all communication bandwidth.
            """
            # original rank and node_id
            m_node_id = m_rank // local_world_size
            m_local_rank = m_rank % local_world_size
            swizzle_m_node_id = (m_node_id + node_id + 1) % nnodes
            swizzle_m_local_rank = (m_local_rank + rank + 1) % local_world_size
            swizzle_m_rank = swizzle_m_node_id * local_world_size + swizzle_m_local_rank

            # perform swizzle
            pid_m = swizzle_m_rank * num_pid_m_per_rank + pid_m_intra_rank

            offs_am = pid_m * BLOCK_SIZE_M
            offs_bn = pid_n * BLOCK_SIZE_N

        offs_k = ki * BLOCK_SIZE_K

        a = a_desc.load([offs_am, offs_k])
        b = b_desc.load([offs_bn, offs_k])
        accumulator = tl.dot(a, b.T, accumulator)

        if ki == k_tiles - 1:
            if EPILOGUE_SUBTILE:
                acc = tl.reshape(accumulator,
                                 (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
                acc = tl.permute(acc, (0, 2, 1))
                acc0, acc1 = tl.split(acc)
                c0 = acc0.to(dtype)
                c_desc.store([offs_am, offs_bn], c0)
                c1 = acc1.to(dtype)
                c_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], c1)
            else:
                c = accumulator.to(dtype)
                c_desc.store([offs_am, offs_bn], c)
            """
            Difference 2: # Compute the rank that the current tile will be sent
            If the current tile is the last one to complete for that rank, set its barrier to 1 (indicating the ready state).
            the reduce-scatter on another stream waits for the barrier to be ready and then performs the scatter operation.
            """
            counter_start = offs_am // M_per_rank
            counter_end = (offs_am + BLOCK_SIZE_M - 1) // M_per_rank
            counter_end = min(counter_end, num_ranks - 1)
            for counter_id in range(counter_start, counter_end + 1):
                m_start = M_per_rank * counter_id
                m_end = M_per_rank * (counter_id + 1) - 1
                tiled_m_start = m_start // BLOCK_SIZE_M
                tiled_m_end = m_end // BLOCK_SIZE_M
                tiled_m_size = tiled_m_end - tiled_m_start + 1
                tiled_n = tl.cdiv(N, BLOCK_SIZE_N)
                # `tiled_m_size * tiled_n` represents the total number of tiles within the rank.
                val = tl.atomic_add(counter_ptr + counter_id,
                                    1,
                                    sem="release",
                                    scope="gpu")
                # If `val` is equal to `tiled_m_size * tiled_n - 1`, it means the current tile
                # is the last one to be completed for this rank.
                if val == tiled_m_size * tiled_n - 1:
                    dl.notify(barrier_ptr + counter_id,
                              rank,
                              signal=1,
                              comm_scope="gpu")
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N),
                                   dtype=tl.float32)
}

-- Read back four distributed operations from the complete body, including the
-- last-arriver's GPU release ADD and its conditional SET. Two nodes of two
-- ranks can each own a nonempty 128-row slice at these descriptor dimensions.
private inductive SiteKind
  | rank | world | counter (branchDepth : Nat) | publish (branchDepth : Nat) | other
  deriving DecidableEq
private def sites : Nat → Nat → List Node → List SiteKind
  | 0, _, _ => [.other]
  | depth + 1, guards, nodes => nodes.flatMap fun
    | .code _ => []
    | .loop _ _ body => sites depth guards body
    | .branch _ yes no => sites depth (guards + 1) yes ++ sites depth (guards + 1) no
    | .site site => [match site.call with
        | .dl .rank => .rank
        | .dl .numRanks => .world
        | .extra (.memory _ none (.atomic .gpu .release) (.add _)) =>
            if site.dest.isSome then .counter guards else .other
        | .dl (.notify _ _ _ .gpu .set) => .publish guards
        | _ => .other]
    | .atomic .. => [.other]

private def sample (split : Bool) :=
  producer "lhs" "rhs" "output" "barrier" "counter" 512 256 64 128 256 64 8 4 (by decide) split

set_option maxRecDepth 16000 in
/-- Both constexpr specializations retain the source counter and the more deeply
guarded last-arriver notification in the complete family instance. -/
theorem publication_sites (split : Bool) : sites 8 0 (sample split).nodes = [.rank, .world, .counter 1, .publish 2] := by
  cases split <;> rfl

private def resultTypes : Nat → List Stmt → List (RegName × TileShape × TileDType)
  | 0, _ => []
  | d + 1, ss => ss.flatMap fun
    | .assign ty shape name _ => if ["c", "c0", "c1"].contains name then [(name,shape,ty)] else []
    | .forLoop _ _ body | .forRange _ _ _ _ body | .forRangeDyn _ _ _ _ body
    | .forRangeInt _ _ _ _ body | .ifThen _ body => resultTypes d body
    | .ifThenElse _ yes no => resultTypes d yes ++ resultTypes d no
    | _ => []
private def epilogueTypes : Nat → List Node → List (RegName × TileShape × TileDType)
  | 0, _ => []
  | d + 1, nodes => nodes.flatMap fun
    | .code stmts => resultTypes d stmts
    | .loop _ _ body => epilogueTypes d body
    | .branch _ yes no => epilogueTypes d yes ++ epilogueTypes d no
    | _ => []

set_option maxRecDepth 24000 in
/-- The full source casts the whole accumulator to one BF16 tile at the pinned
host flag, or both half-width accumulator pieces at the other specialization. -/
theorem accumulator_casts :
    epilogueTypes 14 (sample Bool.false).nodes = [("c", [128,256], .bf16)] ∧
    epilogueTypes 14 (sample Bool.true).nodes = [("c0", [128,128], .bf16), ("c1", [128,128], .bf16)] :=
  ⟨rfl,rfl⟩

#axiomsClean publication_sites
#axiomsClean accumulator_casts

end VeriTile.Bench.T08.K19
