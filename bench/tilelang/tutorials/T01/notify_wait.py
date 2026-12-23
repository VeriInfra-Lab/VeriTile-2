"""TileScale port of Tutorial 01: Distributed Notify and Wait (K1, #2587).

Authored project kernel targeting the pinned TileScale API
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, inventoried in
`documents/dist/TileScaleSubset.md` and `documents/dist/PrimitiveSources.md` §§5.5-5.6).
This port does not target the DeepEP v1 pin `9ba8a605`, where `T.wait_eq` lacks
`scope`/`semantics` keyword arguments.

Algorithm and synchronization mirror the repaired Triton-distributed T01 kernel
(`bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py`, `producer_consumer_kernel`):
- Grid has `NUM_PRODUCER_SMS + NUM_CONSUMER_SMS` CTAs (default 16 + 4 = 20 CTAs),
  each with `THREADS` threads (default 128).
- Producer CTAs (`pid < NUM_PRODUCER_SMS`) iterate `i = pid, pid + NUM_PRODUCER_SMS, ... < NUM_INPUTS`,
  targeting `peer_rank = (rank + 1) % num_ranks` and ring slot `queue_offset = i % QUEUE_SIZE`,
  generation `queue_repeat = i // QUEUE_SIZE`:
    1. Thread 0 waits with system-scope acquire on remote `signal_buf[queue_offset]`
       at `peer=peer_rank` reaching `queue_repeat * 2` (slot empty), followed by `T.sync_threads()`.
    2. Block transfers `BLOCK_SIZE` elements from `input_buf[i, 0]` into remote
       `queue_buf[queue_offset, 0]` on `dst_pe=peer_rank` via `T.put_block`, followed by `T.sync_threads()`.
    3. Thread 0 publishes `queue_repeat * 2 + 1` (slot full) to remote `signal_buf[queue_offset]`
       on `dst_pe=peer_rank` via `T.st(..., scope="sys", sem="release", dst_pe=peer_rank)`.
- Consumer CTAs (`pid >= NUM_PRODUCER_SMS`, `cid = pid - NUM_PRODUCER_SMS`) iterate
  `i = cid, cid + NUM_CONSUMER_SMS, ... < NUM_INPUTS`:
    1. Thread 0 waits with system-scope acquire on local `signal_buf[queue_offset]`
       reaching `queue_repeat * 2 + 1` (slot full), followed by `T.sync_threads()`.
    2. Block copies `BLOCK_SIZE` elements from local `queue_buf[queue_offset, 0]` to local
       `output_buf[i, 0]` via `T.put_block(..., dst_pe=-1)`, followed by `T.sync_threads()`.
    3. Thread 0 releases `queue_repeat * 2 + 2` (slot empty) to local `signal_buf[queue_offset]`
       via `T.st(..., scope="sys", sem="release", dst_pe=-1)`.

TileScale 71e71457 conventions enforced here:
- `T.put_block(T.address_of(src), T.address_of(dst), BLOCK_SIZE, dst_pe=...)` takes
  src first, dst second, and compile-time constant element count `BLOCK_SIZE`.
- `T.st` and `T.wait_eq` take indexed buffer elements directly (no outer `T.address_of`).
- Every cross-rank signal release and wait uses system scope (`scope="sys"`).
- No `T.barrier_blocks` or `T.sync_blocks` (E-TS19), and no `T.ld(..., nc=True)` (E-TS5).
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
def producer_consumer_kernel(
    NUM_INPUTS,
    QUEUE_SIZE=32,
    BLOCK_SIZE=128,
    NUM_PRODUCER_SMS=16,
    NUM_CONSUMER_SMS=4,
    THREADS=128,
    dtype="float32",
):
    NUM_SMS = NUM_PRODUCER_SMS + NUM_CONSUMER_SMS

    @T.prim_func
    def main(
        input_buf: T.Tensor((NUM_INPUTS, BLOCK_SIZE), dtype),
        output_buf: T.Tensor((NUM_INPUTS, BLOCK_SIZE), dtype),
        queue_buf: T.Tensor((QUEUE_SIZE, BLOCK_SIZE), dtype),
        signal_buf: T.Tensor((QUEUE_SIZE,), "int32"),
    ):
        with T.Kernel(NUM_SMS, threads=THREADS) as pid:
            rank = T.get_rank()
            num_ranks = T.get_num_ranks()
            tx = T.get_thread_binding(0)
            if pid < NUM_PRODUCER_SMS:
                peer_rank = (rank + 1) % num_ranks
                for i in T.serial(pid, NUM_INPUTS, NUM_PRODUCER_SMS):
                    queue_offset = i % QUEUE_SIZE
                    queue_repeat = i // QUEUE_SIZE
                    if tx == 0:
                        T.wait_eq(
                            signal_buf[queue_offset],
                            queue_repeat * 2,
                            peer=peer_rank,
                            scope="sys",
                            semantics="acquire",
                        )
                    T.sync_threads()
                    T.put_block(
                        T.address_of(input_buf[i, 0]),
                        T.address_of(queue_buf[queue_offset, 0]),
                        BLOCK_SIZE,
                        dst_pe=peer_rank,
                    )
                    T.sync_threads()
                    if tx == 0:
                        T.st(
                            signal_buf[queue_offset],
                            queue_repeat * 2 + 1,
                            scope="sys",
                            sem="release",
                            dst_pe=peer_rank,
                        )
            else:
                cid = pid - NUM_PRODUCER_SMS
                for i in T.serial(cid, NUM_INPUTS, NUM_CONSUMER_SMS):
                    queue_offset = i % QUEUE_SIZE
                    queue_repeat = i // QUEUE_SIZE
                    if tx == 0:
                        T.wait_eq(
                            signal_buf[queue_offset],
                            queue_repeat * 2 + 1,
                            scope="sys",
                            semantics="acquire",
                        )
                    T.sync_threads()
                    T.put_block(
                        T.address_of(queue_buf[queue_offset, 0]),
                        T.address_of(output_buf[i, 0]),
                        BLOCK_SIZE,
                        dst_pe=-1,
                    )
                    T.sync_threads()
                    if tx == 0:
                        T.st(
                            signal_buf[queue_offset],
                            queue_repeat * 2 + 2,
                            scope="sys",
                            sem="release",
                            dst_pe=-1,
                        )

    return main


def reference_notify_wait(inputs_by_rank, queue_size=32):
    """Pure-Python reference matching the ring producer-consumer queue protocol."""
    num_ranks = len(inputs_by_rank)
    if num_ranks == 0:
        raise ValueError("num_ranks must be positive")
    num_inputs = len(inputs_by_rank[0])
    block_size = len(inputs_by_rank[0][0]) if num_inputs > 0 else 0
    queues = [[[0] * block_size for _ in range(queue_size)] for _ in range(num_ranks)]
    signals = [[0] * queue_size for _ in range(num_ranks)]
    outputs = [[[0] * block_size for _ in range(num_inputs)] for _ in range(num_ranks)]

    # Simulate alternating slot generations across all ranks.
    for i in range(num_inputs):
        slot = i % queue_size
        gen = i // queue_size
        # Producer step on every rank writes to successor rank's queue slot.
        for rank in range(num_ranks):
            peer = (rank + 1) % num_ranks
            if signals[peer][slot] != gen * 2:
                raise RuntimeError(f"rank {rank} producer expected signal {gen * 2}, got {signals[peer][slot]}")
            queues[peer][slot] = list(inputs_by_rank[rank][i])
            signals[peer][slot] = gen * 2 + 1
        # Consumer step on every rank reads local queue slot into local output.
        for rank in range(num_ranks):
            if signals[rank][slot] != gen * 2 + 1:
                raise RuntimeError(f"rank {rank} consumer expected signal {gen * 2 + 1}, got {signals[rank][slot]}")
            outputs[rank][i] = list(queues[rank][slot])
            signals[rank][slot] = gen * 2 + 2

    return dict(outputs=outputs, signals=signals)
