"""Project-written TileScale kernel for K12: inter-node P2P put to the same local rank (#2587).

Project-written (项目自写): this source is authored by the project, not copied from
upstream. It targets the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md`). Neither pinned TileScale tree (`71e71457`,
`9ba8a605`) has an inter-node NVSHMEM reduce-scatter (#2683), so the main table recorded
this cell as out of scope until owner list 79 item 3c.

Algorithm mirrors Triton-distributed `kernel_inter_node_p2p_for_same_local_rank`
(`bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py`, `T06:234`):
- With `node_id = rank // LOCAL_WORLD_SIZE`, `nnodes = world_size // LOCAL_WORLD_SIZE`
  and `local_rank = rank % LOCAL_WORLD_SIZE`, the kernel sends to
  `remote_node_id = (OFFSET + 1 + node_id) % nnodes` and
  `remote_rank = local_rank + remote_node_id * LOCAL_WORLD_SIZE`.
- One block copies the `M_PER_RANK x N` slice `input[remote_node_id]` of the local
  input to slice `output[node_id]` of `remote_rank`'s symmetric output.

Port deviations from `kernel_inter_node_p2p_for_same_local_rank`:
- (a) `libshmem_device.putmem_block(dst, src, bytes, pe)` becomes
  `T.put_block(src, dst, elements, dst_pe=pe)`: operand order is source first and the
  size counts elements, not bytes. `T.put_block` is a plain peer copy (E-TS1, W1); no
  NVSHMEM completion or ordering is inferred from it.
- (b) The runtime arguments `offset` and `local_world_size` become compile-time
  parameters `OFFSET` and `LOCAL_WORLD_SIZE`; `M_PER_RANK` and `N` are compile-time too.
- (c) The pinned TileScale `71e71457` has no NVSHMEM inter-node transport. Ranks on
  distinct "nodes" are logical nodes: the GPU batch runs `LOCAL_WORLD_SIZE = 1` on two
  GPUs of one machine, so the two ranks are two logical nodes joined by NVLink.
- (d) The port launches 1 CTA of `THREADS` threads (default 128). The Triton launch
  uses `ctx.num_p2p_sms` programs (1 in the T06 host, `num_p2p_sms = 1`) with
  `num_warps=16`, that is 512 threads.

No proof covers this file yet; the proof waits for the #2597 approach.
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
def kernel_inter_node_p2p_for_same_local_rank(
    LOCAL_WORLD_SIZE,
    NNODES,
    M_PER_RANK,
    N,
    OFFSET=0,
    THREADS=128,
    dtype="bfloat16",
):
    @T.prim_func
    def main(
        input: T.Tensor((NNODES * M_PER_RANK, N), dtype),
        output: T.Tensor((NNODES * M_PER_RANK, N), dtype),
    ):
        with T.Kernel(1, threads=THREADS) as pid:
            rank = T.get_rank()
            world_size = T.get_num_ranks()
            node_id = rank // LOCAL_WORLD_SIZE
            nnodes = world_size // LOCAL_WORLD_SIZE
            local_rank = rank % LOCAL_WORLD_SIZE
            remote_node_id = (OFFSET + 1 + node_id) % nnodes
            remote_rank = local_rank + remote_node_id * LOCAL_WORLD_SIZE
            T.put_block(
                T.address_of(input[remote_node_id * M_PER_RANK, 0]),
                T.address_of(output[node_id * M_PER_RANK, 0]),
                M_PER_RANK * N,
                dst_pe=remote_rank,
            )

    return main


def reference_inter_node_p2p(inputs_by_rank, outputs_init, local_world_size, offset=0):
    """Pure-Python reference for one launch of the kernel on every rank.

    `inputs_by_rank[r]` and `outputs_init[r]` are rank r's `[nnodes * m_per_rank]` row lists;
    the result is every rank's output after all puts complete.
    """
    world = len(inputs_by_rank)
    if local_world_size <= 0 or world % local_world_size:
        raise ValueError(f"world_size={world} not divisible by local_world_size={local_world_size}")
    nnodes = world // local_world_size
    rows = len(inputs_by_rank[0])
    if rows % nnodes:
        raise ValueError(f"rows={rows} not divisible by nnodes={nnodes}")
    m_per_rank = rows // nnodes
    outputs = [[list(row) for row in out] for out in outputs_init]
    for rank in range(world):
        node_id = rank // local_world_size
        local_rank = rank % local_world_size
        remote_node_id = (offset + 1 + node_id) % nnodes
        remote_rank = local_rank + remote_node_id * local_world_size
        for r in range(m_per_rank):
            src = inputs_by_rank[rank][remote_node_id * m_per_rank + r]
            outputs[remote_rank][node_id * m_per_rank + r] = list(src)
    return outputs
