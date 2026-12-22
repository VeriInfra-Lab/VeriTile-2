"""Exercise the real T08 full-mesh host functions with a recording stream and storage backend."""

import ast
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RS = HERE / "reduce_scatter_mesh_fixed.py"
RS_PUT = HERE / "reduce_scatter_mesh_put_fixed.py"
TUTORIAL = "08-overlapping-gemm-reduce-scatter"
PINNED_RS_SHA256 = "3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423"


def functions(source, names):
    return [node for node in ast.parse(source).body if getattr(node, "name", None) in names]


def source_delta(source):
    (fn,) = functions(source, {"wait_for_gemm_shard"})
    quote = (
        (HERE / "Proofs/MeshHandoff.lean")
        .read_text()
        .split("in triton {", 1)[1]
        .split("\n}", 1)[0]
        .strip()
    )
    assert ast.dump(fn.body[0]) == ast.dump(ast.parse(quote).body[0])
    assert [ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)] == [
        "dl.wait",
        "dl.consume_token",
        "tl.inline_asm_elementwise",
        "addr.to",
    ]
    original = source.split("\n", 3)[3]
    a = original.index("@triton_dist.jit\ndef wait_for_gemm_shard(")
    b = original.index("def intra_node_scatter(", a)
    original = (original[:a] + original[b:]).replace(
        "    signal_bufs[rank % local_world_size].fill_(0)\n", "", 1
    )
    original = original.replace(
        "            with torch.cuda.stream(stream):\n                wait_for_gemm_shard[(1, )](scatter_signal_buf_intra_node[remote_local_rank], num_warps=1)",
        "            _wait_eq_cuda(scatter_signal_buf_intra_node[remote_local_rank], 1, stream)",
    )
    assert (
        sha256(original.encode()).hexdigest()
        == PINNED_RS_SHA256
    )
    prod = (HERE / (TUTORIAL + "-producer-fixed.py")).read_text().split("\n", 3)[3]
    assert (HERE / (TUTORIAL + "-fixed.py")).read_text().split("\n", 3)[3] == prod.replace(
        "from triton_dist.kernels.nvidia.reduce_scatter import (",
        "from reduce_scatter_mesh_fixed import (",
    )


EXPECTED_PUT_KERNEL_BLOCK = '''@triton_dist.jit
def kernel_intra_node_p2p_put(offset, local_world_size, M_per_rank, N, input, output):
    rank = dl.rank()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nelem_per_rank = M_per_rank * N

    remote_local_rank = (offset + 1 + local_rank) % local_world_size
    remote_rank = remote_local_rank + node_id * local_world_size
    elem_size = tl.constexpr(input.dtype.element_ty.primitive_bitwidth) // 8
    libshmem_device.putmem_block(
        output + local_rank * nelem_per_rank,
        input + remote_local_rank * nelem_per_rank,
        nelem_per_rank * elem_size,
        remote_rank,
    )


'''

REMOVED_FIXED2_SETUP = '''    """
        use flattern pointer and driver api to reduce the overhead of slice, plus the offset is equal to tensor slice op:
            `signal_base_ptr + nbytes_per_scatter_signal * remote_local_rank`: `scatter_signal_buf_intra_node[remote_local_rank].data_ptr()`
            `scatter_bufs_intra_node[remote_local_rank].data_ptr() + remote_offset`: `scatter_bufs_intra_node[remote_local_rank][local_rank * M_per_rank:(local_rank + 1) * M_per_rank, :]`
            `local_buf_base_ptr + remote_local_rank * nbytes_per_rank`: `input_intra_node[remote_local_rank * M_per_rank:(remote_local_rank + 1) * M_per_rank, :]`
    """
    nbytes_per_rank = M_per_rank * N * input_intra_node.dtype.itemsize
    local_buf_base_ptr = input_intra_node.data_ptr()
    remote_offset = local_rank * nbytes_per_rank
'''

REPLACED_FIXED2_COPY = '''        remote_buf_ptr = scatter_bufs_intra_node[remote_local_rank].data_ptr() + remote_offset
        local_buf_ptr = local_buf_base_ptr + remote_local_rank * nbytes_per_rank
        (err, ) = cudart.cudaMemcpyAsync(
            remote_buf_ptr,
            local_buf_ptr,
            nbytes_per_rank,
            cudart.cudaMemcpyKind.cudaMemcpyDefault,
            stream.cuda_stream,
        )
        CUDA_CHECK(err)'''

EXPECTED_PUT_COPY = '''        with torch.cuda.stream(stream):
            if i == local_world_size - 1:
                scatter_bufs_intra_node[local_rank][local_rank * M_per_rank:(local_rank + 1) * M_per_rank].copy_(
                    input_intra_node[local_rank * M_per_rank:(local_rank + 1) * M_per_rank]
                )
            else:
                kernel_intra_node_p2p_put[(1, )](
                    i,
                    local_world_size,
                    M_per_rank,
                    N,
                    input_intra_node,
                    scatter_bufs_intra_node[local_rank],
                    num_warps=16,
                )'''


def source_delta_put(source):
    """Verify the exact 3-place delta of reduce_scatter_mesh_put_fixed.py against pinned reduce_scatter.py."""
    (wait_fn, put_fn, scatter_fn) = functions(
        source, {"wait_for_gemm_shard", "kernel_intra_node_p2p_put", "intra_node_scatter"}
    )
    assert wait_fn.name == "wait_for_gemm_shard"
    assert put_fn.name == "kernel_intra_node_p2p_put"
    assert scatter_fn.name == "intra_node_scatter"
    assert [ast.unparse(d) for d in put_fn.decorator_list] == ["triton_dist.jit"]
    assert [a.arg for a in put_fn.args.args] == [
        "offset", "local_world_size", "M_per_rank", "N", "input", "output",
    ]
    # Exact 3-place delta against pinned reduce_scatter.py (via already-verified 2-change reduce_scatter_mesh_fixed.py):
    # (1) zero-fill signal halves before context barrier (RS:167),
    # (2) device acquire wait_for_gemm_shard replacing _wait_eq_cuda (RS:570),
    # (3) add kernel_intra_node_p2p_put, remove unused docstring + pointer setup (nbytes_per_rank,
    #     local_buf_base_ptr, remote_offset), and replace cudaMemcpyAsync + CUDA_CHECK with
    #     same-stream kernel_intra_node_p2p_put / rank-local .copy_() (RS:573-579).
    fixed_2 = RS.read_text().split("\n", 3)[3]
    put_3 = source.split("\n", 3)[3]
    assert REMOVED_FIXED2_SETUP in fixed_2
    assert REPLACED_FIXED2_COPY in fixed_2
    expected_put_3 = fixed_2.replace(
        "def intra_node_scatter(",
        EXPECTED_PUT_KERNEL_BLOCK + "def intra_node_scatter(",
        1,
    ).replace(REMOVED_FIXED2_SETUP, "", 1).replace(REPLACED_FIXED2_COPY, EXPECTED_PUT_COPY, 1)
    assert put_3 == expected_put_3, "reduce_scatter_mesh_put_fixed.py differs outside the exact 3-place delta"
    # Verify no cudaMemcpyAsync remains inside the repaired intra_node_scatter.
    scatter_calls = [ast.unparse(n.func) for n in ast.walk(scatter_fn) if isinstance(n, ast.Call)]
    assert "cudart.cudaMemcpyAsync" not in scatter_calls
    subscript_callees = {
        ast.unparse(n.func.value)
        for n in ast.walk(scatter_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
    }
    assert "wait_for_gemm_shard" in subscript_callees
    assert "kernel_intra_node_p2p_put" in subscript_callees
    prod = (HERE / (TUTORIAL + "-producer-fixed.py")).read_text().split("\n", 3)[3]
    assert (HERE / (TUTORIAL + "-put-fixed.py")).read_text().split("\n", 3)[3] == prod.replace(
        "from triton_dist.kernels.nvidia.reduce_scatter import (",
        "from reduce_scatter_mesh_put_fixed import (",
    )


def source_delta_put_mutations(source):
    """Mutation control: verify editing another line inside intra_node_scatter is rejected."""
    mutated = source.replace(
        "M_per_rank = M // local_world_size",
        "M_per_rank = (M // local_world_size) + 0",
        1,
    )
    assert mutated != source
    try:
        source_delta_put(mutated)
    except AssertionError:
        return
    raise AssertionError("source_delta_put unexpectedly accepted an extra edit inside intra_node_scatter")


@dataclass
class Buffer:
    data: list
    base: int
    shape: tuple
    dtype: object
    off: int = 0
    device = "cuda"

    def __getitem__(self, key):
        stride = self.shape[-1] if len(self.shape) == 2 else 1
        lo, hi = (
            (key, key + 1)
            if isinstance(key, int)
            else (key.start or 0, self.shape[0] if key.stop is None else key.stop)
        )
        return Buffer(
            self.data, self.base, (hi - lo, *self.shape[1:]), self.dtype, self.off + stride * lo
        )

    def data_ptr(self):
        return self.base + self.off * self.dtype.itemsize

    def fill_(self, value):
        for i in range(self.shape[0]):
            self.data[self.off + i] = value

    def copy_(self, other):
        assert self.dtype == other.dtype and self.shape == other.shape


class Kernel:
    def __init__(self, invoke):
        self.invoke = invoke

    def __getitem__(self, grid):
        return lambda *args, **kw: self.invoke(grid, *args, **kw)


def run(source, rank, tma):
    trace = []
    rs = SimpleNamespace(name="RS", cuda_stream=701)
    reduction = SimpleNamespace(name="reduction", cuda_stream=702)
    main_stream = SimpleNamespace(name="main", cuda_stream=700)
    for s in (rs, reduction, main_stream):
        s.wait_stream = lambda other, s=s: trace.append(("join", s.name, other.name))
    active = main_stream

    @contextmanager
    def on(stream):
        nonlocal active
        old, active = active, stream
        try:
            yield
        finally:
            active = old

    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            stream=on, current_stream=lambda: active, Stream=lambda **kw: reduction
        )
    )
    bf, word = SimpleNamespace(itemsize=2), SimpleNamespace(itemsize=8)
    torch.cuda.get_device_properties = lambda dev: SimpleNamespace(multi_processor_count=132)
    torch.int32 = SimpleNamespace(itemsize=4)
    torch.empty = lambda shape, dtype, device: Buffer([], 15000000, shape, dtype)
    torch.zeros = lambda shape, dtype, device: Buffer([0] * shape[0], 16000000, shape, dtype)
    banks = []

    def allocate(shape, dtype, rank, local_world_size):
        pe, local = rank, local_world_size
        assert (pe, local) == (rank, 2)
        group = [
            Buffer(
                [1] * (shape[0] * (shape[1] if len(shape) > 1 else 1)),
                (1 + len(banks) * 2 + i) * 1000000,
                shape,
                dtype,
            )
            for i in range(2)
        ]
        banks.append(group)
        return group

    def copy(dst, src, size, kind, stream):
        trace.append(("copy", active.name, dst, src, size, stream))
        return (0,)

    class Pointer:
        def __init__(self, buf):
            self.buf = buf

        def to(self, dtype):
            assert dtype == "u64"
            return self

    token = object()

    def wait(ptr, count, scope, semantics, waitValue):
        assert (count, scope, semantics, waitValue) == (1, "gpu", "acquire", 1)
        actual = ptr.buf.data[ptr.buf.off]
        trace.append(("eq", active.name, ptr.buf.data_ptr(), actual))
        if actual != waitValue:
            raise BlockingIOError("device EQ is not satisfied")
        return token

    def consume(ptr, t):
        assert t is token
        return ptr

    def sink(asm, *, constraints, args, dtype, is_pure, pack):
        assert (asm, constraints, dtype, is_pure, pack) == (
            "mov.b64 $0, $1;",
            "=l,l",
            "u64",
            False,
            1,
        )
        assert len(args) == 1 and isinstance(args[0], Pointer)

    def barrier(stream):
        trace.append(("barrier", stream.name, tuple(banks[3][rank % 2].data)))

    import dataclasses

    env = dict(
        dataclasses=dataclasses,
        torch=torch,
        nvshmem_create_tensors=allocate,
        _wait_eq_cuda=lambda word, value, stream: trace.append(
            ("host-poll", stream.name, word.data_ptr(), value)
        ),
        nvshmem_barrier_all_on_stream=barrier,
        NVSHMEM_SIGNAL_DTYPE=word,
        BarrierAllContext=lambda enabled: enabled,
        dl=SimpleNamespace(wait=wait, consume_token=consume),
        tl=SimpleNamespace(uint64="u64", inline_asm_elementwise=sink),
        triton_dist=SimpleNamespace(jit=lambda f: f),
        cudart=SimpleNamespace(
            cudaMemcpyAsync=copy, cudaMemcpyKind=SimpleNamespace(cudaMemcpyDefault=0)
        ),
        CUDA_CHECK=lambda err: None if err == 0 else 1 / 0,
        has_fullmesh_nvlink=lambda: True,
        has_tma=lambda: tma,
        kernel_inter_node_p2p_for_same_local_rank=Kernel(
            lambda grid, *a, **kw: trace.append(("put", active.name, a[0]))
        ),
    )
    for kind in ("tma", "non_tma"):
        env["ring_reduce_" + kind] = lambda *args, kind=kind: trace.append(
            ("reduce", kind, active.name, args[2], args[3])
        )
    names = {
        "ReduceScatter2DContext",
        "create_reduce_scater_2d_ctx",
        "wait_for_gemm_shard",
        "intra_node_scatter",
        "reduce_scatter_for_each_node",
        "reduce_scatter_multi_node",
        "reduce_scatter_2d_op",
        "ring_reduce",
    }
    nodes = ast.parse("from __future__ import annotations").body + functions(source, names)
    exec(compile(ast.Module(nodes, []), str(RS), "exec"), env)
    main_source = HERE / (TUTORIAL + "-fixed.py")
    outer = {
        "GEMMReduceScatterTensorParallelContext",
        "create_gemm_rs_context",
        "padded_to_BLOCK_M",
        "gemm_rs_multi_node_persistent_op",
    }
    outer_nodes = ast.parse("from __future__ import annotations").body + functions(
        main_source.read_text(), outer
    )
    exec(compile(ast.Module(outer_nodes, []), str(main_source), "exec"), env)
    waiter = env["wait_for_gemm_shard"]

    def launch(grid, buf, num_warps):
        assert (grid, num_warps) == ((1,), 1)
        waiter(Pointer(buf))

    env["wait_for_gemm_shard"] = Kernel(launch)
    outer_ctx = env["create_gemm_rs_context"](512, 512, rank, 4, 2, bf, rs)
    ctx = outer_ctx.rs_ctx
    owned = banks[3][rank % 2]
    other = banks[3][1 - rank % 2]
    assert trace == [("barrier", "main", (0,) * 8)] and other.data == [1] * 8
    input_ = outer_ctx.symm_gemm_out_bufs[rank % 2]
    lhs = Buffer([], 9000000, (512, 64), bf)
    rhs = Buffer([], 10000000, (512, 64), bf)

    def publish(a, b, c, signal, counter, world, local, sms, **options):
        assert c.data_ptr() == input_.data_ptr() and signal.data_ptr() == owned.base
        assert counter.data == [0] * 4 and (world, local) == (4, 2) and active is main_stream
        assert (options["BLOCK_SIZE_M"], options["BLOCK_SIZE_N"], options["BLOCK_SIZE_K"]) == (
            128,
            256,
            64,
        )
        trace.append(("producer", "main"))
        signal.fill_(1)

    env["gemm_rs_producer_persistent"] = publish
    for invocation in range(2):
        assert owned.data == [0] * 8
        try:
            env["wait_for_gemm_shard"][(1,)](ctx.scatter_signal_buf[0], num_warps=1)
        except BlockingIOError:
            pass
        else:
            raise AssertionError("fresh or reset EQ1 unexpectedly returned")
        # This write represents the producer publication at the source boundary.
        trace.clear()
        out = env["gemm_rs_multi_node_persistent_op"](lhs, rhs, outer_ctx)
        assert out.shape == (128, 512)
        seen = [row for row in trace if row[0] in ("eq", "copy")]
        expected = []
        for n in range(2):
            node = (rank // 2 + n + 1) % 2
            for i in range(2):
                peer = (rank % 2 + i + 1) % 2
                chunk = node * 2 + peer
                size = 128 * 512 * 2
                expected.extend(
                    [
                        ("eq", "RS", owned.base + chunk * 8, 1),
                        (
                            "copy",
                            "RS",
                            banks[0][peer].base + (node * 2 + rank % 2) * size,
                            input_.base + chunk * size,
                            size,
                            rs.cuda_stream,
                        ),
                    ]
                )
        assert seen == expected, (rank, seen, expected)
        control = [r[:2] if r[0] == "barrier" else r for r in trace if r[0] not in ("eq", "copy")]
        kind = "tma" if tma else "non_tma"
        assert control == [
            ("join", "RS", "main"),
            ("producer", "main"),
            ("barrier", "RS"),
            ("join", "reduction", "RS"),
            ("barrier", "RS"),
            ("join", "reduction", "RS"),
            ("reduce", kind, "reduction", rank % 2, 2),
            ("put", "reduction", 0),
            ("barrier", "RS"),
            ("join", "reduction", "RS"),
            ("reduce", kind, "reduction", rank % 2, 2),
            ("join", "RS", "reduction"),
            ("barrier", "RS"),
            ("reduce", kind, "RS", rank // 2, 2),
            ("join", "main", "RS"),
        ]
        assert owned.data == [0] * 8 and other.data == [1] * 8


def run_put(source, outer_rank, tma):
    """Exercise the 3-change repaired full-mesh host (same-stream NVSHMEM put scatter)."""
    rank = outer_rank
    trace = []
    rs = SimpleNamespace(name="RS", cuda_stream=701)
    reduction = SimpleNamespace(name="reduction", cuda_stream=702)
    main_stream = SimpleNamespace(name="main", cuda_stream=700)
    for s in (rs, reduction, main_stream):
        s.wait_stream = lambda other, s=s: trace.append(("join", s.name, other.name))
    active = main_stream

    @contextmanager
    def on(stream):
        nonlocal active
        old, active = active, stream
        try:
            yield
        finally:
            active = old

    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            stream=on, current_stream=lambda: active, Stream=lambda **kw: reduction
        )
    )
    bf, word = SimpleNamespace(itemsize=2), SimpleNamespace(itemsize=8)
    torch.cuda.get_device_properties = lambda dev: SimpleNamespace(multi_processor_count=132)
    torch.int32 = SimpleNamespace(itemsize=4)
    torch.empty = lambda shape, dtype, device: Buffer([], 15000000, shape, dtype)
    torch.zeros = lambda shape, dtype, device: Buffer([0] * shape[0], 16000000, shape, dtype)
    banks = []

    class RecordingBuffer(Buffer):
        def __getitem__(self, key):
            sub = super().__getitem__(key)
            return RecordingBuffer(sub.data, sub.base, sub.shape, sub.dtype, sub.off)

        def copy_(self, other):
            assert self.dtype == other.dtype and self.shape == other.shape
            trace.append(("local_copy", active.name, self.data_ptr(), other.data_ptr(),
                          self.shape[0] * self.shape[1] * self.dtype.itemsize))

    def allocate(shape, dtype, rank, local_world_size):
        assert (rank, local_world_size) == (outer_rank, 2)
        group = [
            RecordingBuffer(
                [1] * (shape[0] * (shape[1] if len(shape) > 1 else 1)),
                (1 + len(banks) * 2 + i) * 1000000,
                shape,
                dtype,
            )
            for i in range(2)
        ]
        banks.append(group)
        return group

    def forbidden_copy(*args, **kw):
        raise AssertionError("cudaMemcpyAsync must not be called in repaired NVSHMEM-put scatter")

    class Pointer:
        def __init__(self, buf):
            self.buf = buf

        def to(self, dtype):
            assert dtype == "u64"
            return self

    token = object()

    def wait(ptr, count, scope, semantics, waitValue):
        assert (count, scope, semantics, waitValue) == (1, "gpu", "acquire", 1)
        actual = ptr.buf.data[ptr.buf.off]
        trace.append(("eq", active.name, ptr.buf.data_ptr(), actual))
        if actual != waitValue:
            raise BlockingIOError("device EQ is not satisfied")
        return token

    def consume(ptr, t):
        assert t is token
        return ptr

    def sink(asm, *, constraints, args, dtype, is_pure, pack):
        assert (asm, constraints, dtype, is_pure, pack) == (
            "mov.b64 $0, $1;",
            "=l,l",
            "u64",
            False,
            1,
        )
        assert len(args) == 1 and isinstance(args[0], Pointer)

    def barrier(stream):
        trace.append(("barrier", stream.name, tuple(banks[3][rank % 2].data)))

    import dataclasses

    env = dict(
        dataclasses=dataclasses,
        torch=torch,
        nvshmem_create_tensors=allocate,
        _wait_eq_cuda=lambda word, value, stream: (_ for _ in ()).throw(
            AssertionError("_wait_eq_cuda must not be called in repaired full-mesh path")
        ),
        nvshmem_barrier_all_on_stream=barrier,
        NVSHMEM_SIGNAL_DTYPE=word,
        BarrierAllContext=lambda enabled: enabled,
        dl=SimpleNamespace(wait=wait, consume_token=consume),
        tl=SimpleNamespace(uint64="u64", inline_asm_elementwise=sink),
        triton_dist=SimpleNamespace(jit=lambda f: f),
        cudart=SimpleNamespace(
            cudaMemcpyAsync=forbidden_copy, cudaMemcpyKind=SimpleNamespace(cudaMemcpyDefault=0)
        ),
        CUDA_CHECK=lambda err: None if err == 0 else 1 / 0,
        has_fullmesh_nvlink=lambda: True,
        has_tma=lambda: tma,
        kernel_inter_node_p2p_for_same_local_rank=Kernel(
            lambda grid, *a, **kw: trace.append(("put", active.name, a[0]))
        ),
    )
    for kind in ("tma", "non_tma"):
        env["ring_reduce_" + kind] = lambda *args, kind=kind: trace.append(
            ("reduce", kind, active.name, args[2], args[3])
        )
    names = {
        "ReduceScatter2DContext",
        "create_reduce_scater_2d_ctx",
        "wait_for_gemm_shard",
        "intra_node_scatter",
        "reduce_scatter_for_each_node",
        "reduce_scatter_multi_node",
        "reduce_scatter_2d_op",
        "ring_reduce",
    }
    nodes = ast.parse("from __future__ import annotations").body + functions(source, names)
    exec(compile(ast.Module(nodes, []), str(RS_PUT), "exec"), env)
    main_source = HERE / (TUTORIAL + "-put-fixed.py")
    outer = {
        "GEMMReduceScatterTensorParallelContext",
        "create_gemm_rs_context",
        "padded_to_BLOCK_M",
        "gemm_rs_multi_node_persistent_op",
    }
    outer_nodes = ast.parse("from __future__ import annotations").body + functions(
        main_source.read_text(), outer
    )
    exec(compile(ast.Module(outer_nodes, []), str(main_source), "exec"), env)
    waiter = env["wait_for_gemm_shard"]

    def launch_wait(grid, buf, num_warps):
        assert (grid, num_warps) == ((1,), 1)
        waiter(Pointer(buf))

    def launch_intra_put(grid, offset, local_world_size, M_per_rank, N_arg, inp, out, num_warps=16):
        assert (grid, local_world_size, M_per_rank, N_arg, num_warps) == ((1,), 2, 128, 512, 16)
        trace.append(("intra_put", active.name, offset, out.data_ptr(), inp.data_ptr()))

    env["wait_for_gemm_shard"] = Kernel(launch_wait)
    env["kernel_intra_node_p2p_put"] = Kernel(launch_intra_put)
    outer_ctx = env["create_gemm_rs_context"](512, 512, rank, 4, 2, bf, rs)
    ctx = outer_ctx.rs_ctx
    owned = banks[3][rank % 2]
    other = banks[3][1 - rank % 2]
    assert trace == [("barrier", "main", (0,) * 8)] and other.data == [1] * 8
    input_ = outer_ctx.symm_gemm_out_bufs[rank % 2]
    lhs = Buffer([], 9000000, (512, 64), bf)
    rhs = Buffer([], 10000000, (512, 64), bf)

    def publish(a, b, c, signal, counter, world, local, sms, **options):
        assert c.data_ptr() == input_.data_ptr() and signal.data_ptr() == owned.base
        trace.append(("producer", "main"))
        signal.fill_(1)

    env["gemm_rs_producer_persistent"] = publish
    for _invocation in range(2):
        assert owned.data == [0] * 8
        trace.clear()
        out = env["gemm_rs_multi_node_persistent_op"](lhs, rhs, outer_ctx)
        assert out.shape == (128, 512)
        seen = [row for row in trace if row[0] in ("eq", "intra_put", "local_copy") and row[1] == "RS"]
        expected = []
        size = 128 * 512 * 2
        for n in range(2):
            node = (rank // 2 + n + 1) % 2
            # i = 0 (peer on same node): acquire + same-stream NVSHMEM putmem_block
            peer = (rank % 2 + 1) % 2
            chunk_peer = node * 2 + peer
            expected.extend([
                ("eq", "RS", owned.base + chunk_peer * 8, 1),
                ("intra_put", "RS", 0, banks[0][rank % 2].base + node * 2 * size, input_.base + node * 2 * size),
            ])
            # i = 1 (self): acquire + same-stream rank-local copy_
            chunk_self = node * 2 + (rank % 2)
            expected.extend([
                ("eq", "RS", owned.base + chunk_self * 8, 1),
                ("local_copy", "RS",
                 banks[0][rank % 2].base + (node * 2 + rank % 2) * size,
                 input_.base + chunk_self * size, size),
            ])
        assert seen == expected, (rank, seen, expected)
        control = [
            r[:2] if r[0] == "barrier" else r
            for r in trace
            if r[0] not in ("eq", "intra_put", "local_copy")
        ]
        kind = "tma" if tma else "non_tma"
        assert control == [
            ("join", "RS", "main"),
            ("producer", "main"),
            ("barrier", "RS"),
            ("join", "reduction", "RS"),
            ("barrier", "RS"),
            ("join", "reduction", "RS"),
            ("reduce", kind, "reduction", rank % 2, 2),
            ("put", "reduction", 0),
            ("barrier", "RS"),
            ("join", "reduction", "RS"),
            ("reduce", kind, "reduction", rank % 2, 2),
            ("join", "RS", "reduction"),
            ("barrier", "RS"),
            ("reduce", kind, "RS", rank // 2, 2),
            ("join", "main", "RS"),
        ]
        assert owned.data == [0] * 8 and other.data == [1] * 8


def main():
    src = RS.read_text()
    source_delta(src)
    for rank in range(4):
        for tma in (False, True):
            run(src, rank, tma)
    src_put = RS_PUT.read_text()
    source_delta_put(src_put)
    source_delta_put_mutations(src_put)
    for rank in range(4):
        for tma in (False, True):
            run_put(src_put, rank, tma)
    print(
        "T08 first fill and reuse (2-change mesh_fixed + 3-change NVSHMEM-put mesh_put_fixed); "
        "4 PEs × 2 dispatches × 2 invocations; 32 same-stream acquire/intra-put + 32 acquire/local-copy pairs, four source barriers per call."
    )


if __name__ == "__main__":
    main()
