"""Call the repaired T07 host operator with recording device and stream bindings."""
import ast
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, Mock, call


def launch(host, shape, optimize, cols=256, k=64, bn=256, bk=64, sms=132):
    world, local_size, rows, block, rank = shape
    device = MagicMock()
    device.get_device_properties.return_value.multi_processor_count = sms
    streams = [Mock(), Mock()]
    kernel = MagicMock()
    compiled = object()
    kernel.__getitem__.return_value.return_value = compiled
    allocator = Mock()
    producer, publish, await_forward = MagicMock(), MagicMock(), MagicMock()
    memcpy = Mock(return_value=(0,))
    bindings = {
        "torch": SimpleNamespace(cuda=device, Tensor=SimpleNamespace),
        "triton": SimpleNamespace(set_allocator=allocator, cdiv=lambda a, b: (a + b - 1) // b),
        "Optional": Optional,
        "nvshmem_device_producer_p2p_put_block_kernel": producer,
        "publish_ready": publish,
        "await_forward": await_forward,
        "cudart": SimpleNamespace(cudaMemcpyAsync=memcpy, cudaMemcpyKind=SimpleNamespace(cudaMemcpyDefault=0)),
        "kernel_consumer_gemm_persistent": kernel,
    }
    exec(compile(ast.Module(host, []), "<T07 host>", "exec", optimize=optimize), bindings)
    a = SimpleNamespace(shape=(rows, k), dtype="float16", element_size=lambda: 2)
    b = SimpleNamespace(shape=(cols, k), dtype="float16")
    workspace = [MagicMock() for _ in range(local_size)]
    flags = [MagicMock() for _ in range(local_size)]
    for peer, buf in enumerate(workspace):
        buf.data_ptr.return_value = 0x10000000 * (peer + 1)
    try:
        result = bindings["ag_gemm_persistent_op"](a, b, object(), rank, world, workspace, flags,
                                                  None, *streams, BLOCK_M=block, BLOCK_N=bn, BLOCK_K=bk,
                                                  local_world_size=local_size)
    except AssertionError as exc:
        assert str(exc).startswith("K17 "), (shape, exc)
        if str(exc).startswith(("K17 tile counts", "K17 launch exceeds")):
            assert device.mock_calls == [call.get_device_properties("cuda")], (shape, device.mock_calls)
        else:
            assert not device.mock_calls, shape
        assert not any(m.mock_calls for m in (allocator, kernel, producer, memcpy, publish, await_forward, *streams)), shape
        return None
    assert result is compiled
    nodes = world // local_size
    producer_grid, = producer.__getitem__.call_args.args
    assert producer_grid({}) == (nodes - 1,)
    producer.__getitem__.return_value.assert_called_once_with(
        workspace[rank % local_size], flags[rank % local_size], rows * k, 2, 1, rank, local_size, world, num_warps=32)
    assert memcpy.call_count == publish.__getitem__.return_value.call_count == nodes * (local_size - 1)
    assert await_forward.__getitem__.return_value.call_count == nodes - 1
    args, kwargs = kernel.__getitem__.return_value.call_args
    assert args[3:8] == (world * rows, cols, k, rank, world)
    assert args[10] == block and kwargs["local_world_size"] == local_size
    grid, = kernel.__getitem__.call_args.args
    return grid({"BLOCK_SIZE_M": block, "BLOCK_SIZE_N": bn})


def check_host_domain(tree):
    names = {"ag_gemm_persistent_op", "inter_node_allgather", "cp_engine_producer_all_gather_put"}
    host = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    assert len(host) == len(names)
    cases = [
        ((4, 2, 129, 128, 2), None),       # committed two-node reproducer
        ((16, 8, 129, 128, 8), None),      # original K17's default local size
        ((4, 2, 32, 128, 2), None),        # global rows align, local rows do not
        ((3, 2, 128, 128, 2), None),       # floor(world/local) is one on a partial node
        ((5, 2, 128, 128, 4), None),
        ((2, 4, 128, 128, 1), None),
        ((128, 8, 64, 128, 0), None),      # tutorial demo with M=8192
        ((256, 8, 32, 128, 0), None),
        ((0, 2, 128, 128, 0), None), ((4, 0, 128, 128, 0), None),
        ((2, 2, 0, 128, 1), None), ((2, 2, 128, 0, 1), None),
        ((4, 2, 128, 128, -1), None), ((4, 2, 128, 128, 4), None),
        ((4, 4, 129, 128, 3), (5,)), ((1, 1, 1, 128, 0), (1,)),
        ((6, 2, 192, 64, 5), (18,)), ((16, 8, 128, 128, 8), (16,)),
        ((64, 8, 128, 128, 0), (64,)),    # last aligned demo before the refusal
        *[((4, 2, 128, 128, rank), (4,)) for rank in range(4)],
    ]
    for shape, expected in cases:
        for optimize in (0, 1):
            assert launch(host, shape, optimize) == expected, (shape, expected, optimize)
    # The endpoint and overflow fixtures run against the public repaired host.
    for optimize in (0, 1):
        assert launch(host, (2, 2, 641, 128, 1), optimize, cols=512) == (22,)
        assert launch(host, (2, 2, 4194304, 128, 1), optimize, cols=16777216) is None
        # M + BM equals 2**31 here. Exactly one fewer than 2**31 tiles dispatches.
        assert launch(host, (1, 1, 2147483647, 1, 0), optimize) == (132,)
        assert launch(host, (2, 2, 2097152, 128, 1), optimize, cols=16777216) is None
        # Each other bound can reject a shape whose tile count fits.
        assert launch(host, (1, 1, 2147483648, 1, 0), optimize, cols=0) is None  # M + BM
        assert launch(host, (1, 1, 1, 1, 0), optimize, cols=2147483648) is None  # N + BN
        assert launch(host, (1, 1, 1, 1, 0), optimize, k=2147483648) is None  # K + BK
        assert launch(host, (1, 1, 1, 1, 0), optimize, cols=2**28, bn=1) is None  # 8 * tn
        assert launch(host, (1, 1, 3, 1, 0), optimize, k=2**30, bk=1, sms=2) is None  # tk * ceil(3/2)
        assert launch(host, (2, 1, 128, 128, 0), optimize, sms=1) is None  # no GEMM SM left
        assert launch(host, (1, 1, 1, 1, 0), optimize, bn=0) is None
        assert launch(host, (1, 1, 1, 1, 0), optimize, bk=0) is None
        assert launch(host, (1, 1, 1, 128, 0), optimize, cols=0) == (0,)
    print(f"T07: {len(cases) + 13} repaired host geometries, ordinary and optimized Python")
