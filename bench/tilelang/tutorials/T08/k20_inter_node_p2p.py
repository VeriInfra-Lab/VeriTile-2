"""Project-written (项目自写) TileScale kernel for K20, the Tutorial 08 inter-node shard put (#2587).

Owner list 79 item 3c. The pinned TileScale trees (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
and the DeepEP v1 pin `9ba8a605`) have no full-mesh or ring-mesh reduce-scatter and no counterpart
for K20 (#2683), so this kernel was written for this project. It is not an upstream TileScale kernel
and must not be presented as one. No Lean proof exists for it; the proof waits for the #2597 approach.

Algorithm mirrors Triton-distributed `kernel_inter_node_p2p_for_same_local_rank`
(`bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py`, RS:475-490, launched by
`reduce_scatter_for_each_node` with grid `(num_p2p_sms,)` for `offset = n < nnodes - 1`):
- `node_id = rank // LOCAL_WORLD_SIZE`, `nnodes = WORLD_SIZE // LOCAL_WORLD_SIZE`,
  `local_rank = rank % LOCAL_WORLD_SIZE`, `nelem_per_rank = M_PER_RANK * N`.
- `remote_node_id = (OFFSET + 1 + node_id) % nnodes` and
  `remote_rank = local_rank + remote_node_id * LOCAL_WORLD_SIZE`.
- Every CTA puts the node-reduced shard `rs_per_node_buf[remote_node_id * M_PER_RANK :, :]` (one
  `M_PER_RANK x N` block) to `p2p_buf[node_id * M_PER_RANK :, :]` on `remote_rank`. As upstream, all
  CTAs of the grid issue the same block put with the same bytes.

Port deviations from the Triton-distributed K20:
- (a) NVSHMEM `putmem_block(dest, src, bytes, pe)` becomes
  `T.put_block(T.address_of(src), T.address_of(dst), M_PER_RANK * N, dst_pe=remote_rank)`: source
  first, count in elements.
- (b) `offset` is a compile-time parameter `OFFSET` rather than a runtime scalar.
- (c) The upstream host completes the put with `nvshmem_barrier_all_on_stream`; the GPU batch uses
  kernel completion, `torch.cuda.synchronize()` and a host `dist.barrier`, as the TileScale K2 batch.
- (d) The GPU batch runs logical nodes (`LOCAL_WORLD_SIZE = 1`) on one NVLink pair.
- (e) The block size is `THREADS` (default 128) in place of upstream `num_warps=16` (512 threads).
- (f) `WORLD_SIZE` is a compile-time parameter; upstream reads `dl.num_ranks()` at run time.

TileScale 71e71457 conventions: no `T.barrier_blocks` or `T.sync_blocks` (E-TS19), no
`T.ld(..., nc=True)` (E-TS5), no NVSHMEM names.
"""

try:
    import tilelang
    import tilelang.language as T
except ImportError:  # Allow pure-Python AST inspection and reference checks without TileScale installed.
    class _StubModule:
        class PassConfigKey:
            TL_DISABLE_WARP_SPECIALIZED = "tl.disable_warp_specialized"

        def jit(self, *args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        def prim_func(self, fn):
            return fn

        def __getattr__(self, _name):
            return self

        def __call__(self, *args, **kwargs):
            return self

    tilelang = _StubModule()
    T = _StubModule()



@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def inter_node_p2p_for_same_local_rank_kernel(
    WORLD_SIZE,
    LOCAL_WORLD_SIZE,
    M_PER_RANK,
    N,
    OFFSET=0,
    NUM_CTAS=1,
    THREADS=128,
    dtype="bfloat16",
):
    NNODES = WORLD_SIZE // LOCAL_WORLD_SIZE

    @T.prim_func
    def main(
        rs_per_node_buf: T.Tensor((NNODES * M_PER_RANK, N), dtype),
        p2p_buf: T.Tensor((NNODES * M_PER_RANK, N), dtype),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as pid:
            rank = T.get_rank()
            node_id = rank // LOCAL_WORLD_SIZE
            local_rank = rank % LOCAL_WORLD_SIZE
            remote_node_id = (OFFSET + 1 + node_id) % NNODES
            remote_rank = local_rank + remote_node_id * LOCAL_WORLD_SIZE
            T.put_block(
                T.address_of(rs_per_node_buf[remote_node_id * M_PER_RANK, 0]),
                T.address_of(p2p_buf[node_id * M_PER_RANK, 0]),
                M_PER_RANK * N,
                dst_pe=remote_rank,
            )

    return main


def reference_inter_node_p2p(rs_bufs, local_world_size, offset=0):
    """Pure-Python reference: every rank's `p2p_buf` rows after one K20 launch from zeroed `p2p_buf`.

    `rs_bufs[r]` is rank `r`'s `rs_per_node_buf` as `nnodes * m_per_rank` rows. Returns
    `p2p_bufs[r]` and the list of `(src, remote_rank)` puts.
    """
    world_size = len(rs_bufs)
    if world_size == 0 or local_world_size <= 0 or world_size % local_world_size:
        raise ValueError("world_size must be a positive multiple of local_world_size")
    nnodes = world_size // local_world_size
    total_rows = len(rs_bufs[0])
    if total_rows % nnodes:
        raise ValueError("rs_per_node_buf rows must be a multiple of nnodes")
    m_per_rank = total_rows // nnodes
    n_cols = len(rs_bufs[0][0]) if total_rows else 0
    p2p_bufs = [[[0] * n_cols for _ in range(total_rows)] for _ in range(world_size)]
    puts = []
    for rank in range(world_size):
        node_id, local_rank = rank // local_world_size, rank % local_world_size
        remote_node_id = (offset + 1 + node_id) % nnodes
        remote_rank = local_rank + remote_node_id * local_world_size
        puts.append((rank, remote_rank))
        for r in range(m_per_rank):
            p2p_bufs[remote_rank][node_id * m_per_rank + r] = list(rs_bufs[rank][remote_node_id * m_per_rank + r])
    return dict(p2p_bufs=p2p_bufs, puts=puts)
