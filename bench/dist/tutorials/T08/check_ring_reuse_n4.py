"""Replay two single-node calls to the pinned RS entry on N = 4 PEs with a FIFO host backend (#1184)."""

import ast
import dataclasses
from collections import deque
from types import SimpleNamespace

from check_mesh_host import RS, functions, source_delta
from check_ring_reuse import View

N = 4


def submissions(source, n=N):
    """Submit the actual rank-local program twice on `n` PEs, capturing both flag halves."""
    queues = [deque() for _ in range(n)]
    active = SimpleNamespace(pe=0, epoch=0)

    def emit(op, *args):
        queues[active.pe].append((active.epoch, op, args))

    def view(pe, region, shape):
        return View(pe, region, shape, 0, emit)

    stream = object()

    def entry(on):
        assert on is stream
        emit("entry")

    def join(on):
        assert on is stream
        emit("join")

    env = dict(
        dataclasses=dataclasses,
        torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: stream)),
        nvshmem_barrier_all_on_stream=entry,
        has_fullmesh_nvlink=lambda: False,
        _wait_eq_cuda=lambda buf, val: emit("eq", buf, val),
        _set_signal_cuda=lambda buf, val: emit("set", buf, val),
        add_continuous=lambda a, b, out: emit("sum", a, b, out),
    )
    targets = {
        "ReduceScatter2DContext",
        "reduce_scatter_ring_push_1d_intra_node_ce",
        "reduce_scatter_for_each_node_ring",
        "reduce_scatter_multi_node",
        "reduce_scatter_2d_op",
    }
    nodes = ast.parse("from __future__ import annotations").body + functions(source, targets)
    exec(compile(ast.Module(nodes, []), str(RS), "exec"), env)
    flags = [view(pe, "flags", (2 * n,)) for pe in range(n)]
    shards = [view(pe, "scatter", (n, 1)) for pe in range(n)]
    for pe in range(n):
        active.pe = pe
        ctx = env["ReduceScatter2DContext"](
            n, 1, pe, n, n, "bf16", shards, shards, shards, flags,
            None, SimpleNamespace(wait_stream=join), 1, 1, 1,
        )
        assert ctx.nnodes == 1
        for epoch in (1, 2):
            active.epoch = epoch
            # External producer-ready input. This replay starts at the RS entry.
            emit("input")
            out = view(pe, f"output{epoch}", (1, 1))
            assert env["reduce_scatter_2d_op"](view(pe, f"input{epoch}", (n, 1)), ctx, out) is out
    return queues


def replay(source, expected_barrier, n=N):
    queues = submissions(source, n=n)
    mem = {(r, "flags", i): 0 for r in range(n) for i in range(2 * n)}
    arrived = {1: set(), 2: set()}
    events = []

    def step(r):
        if not queues[r]:
            return False
        epoch, op, args = queues[r][0]
        if op == "entry":
            arrived[epoch].add(r)
            if len(arrived[epoch]) < n:
                return False
        elif op == "input":
            for i in range(n):
                mem[r, "flags", i] = 1
                mem[r, f"input{epoch}", i] = 100 * epoch + 10 * r + i
        elif op == "eq":
            buf, value = args
            assert buf.dtype == "int64"
            if mem[buf.addr()] != value:
                return False
        elif op == "set":
            buf, value = args
            to_rank = (r - 1 + n) % n
            assert buf.pe == to_rank and buf.region == "flags" and n <= buf.offset < 2 * n
            mem[buf.addr()] = value
        elif op == "reset":
            buf, value = args
            assert (buf.addr(), buf.shape, value) == ((r, "flags", 0), (2 * n,), 0)
            for i in range(2 * n):
                mem[r, "flags", i] = 0
        elif op == "copy":
            dst, src = args
            mem[dst.addr()] = mem[src.addr()]
        elif op == "sum":
            a, b, dst = args
            mem[dst.addr()] = mem[a.addr()] + mem[b.addr()]
        else:
            assert op == "join"
        events.append((r, epoch, op))
        queues[r].popleft()
        return True

    # PE0 pauses immediately before its first reset; PE1..PE(n-1) advance into call 2.
    for r in range(n):
        assert step(r)
    for _ in range(64):
        for r in range(n):
            if r == 0 and queues[r] and queues[r][0][:2] == (1, "reset"):
                continue
            step(r)
    assert queues[0][0][:2] == (1, "reset")
    expected_e1 = [n * 100 + 10 * sum(range(n)) + n * r for r in range(n)]
    assert [mem[r, "output1", 0] for r in range(n)] == expected_e1
    # PE1 writes PE0's second-half flag at index (n + 2 % n) in call 2 stage 0 if no second barrier.
    assert ((1, 2, "set") in events) == (not expected_barrier)
    if expected_barrier:
        # Three of four PEs have arrived at call 2's entry and cannot pass before PE0 arrives.
        for r in range(1, n):
            assert queues[r][0][:2] == (2, "entry")
        assert arrived[2] == set(range(1, n))
    assert step(0)
    assert mem[0, "flags", n + (2 % n)] == 0
    for _ in range(96):
        for r in range(n):
            step(r)
    if expected_barrier:
        assert not any(queues)
        for r in range(1, n):
            assert events.index((0, 1, "reset")) < events.index((r, 2, "set"))
        expected_e2 = [n * 200 + 10 * sum(range(n)) + n * r for r in range(n)]
        assert [mem[r, "output2", 0] for r in range(n)] == expected_e2
        for r in range(n):
            for epoch in (1, 2):
                assert events.count((r, epoch, "entry")) == 1
                assert events.count((r, epoch, "eq")) == 2 * n - 1
                assert events.count((r, epoch, "set")) == n - 1
                assert events.count((r, epoch, "copy")) == n - 1
                assert events.count((r, epoch, "sum")) == n - 1
                assert events.count((r, epoch, "reset")) == 1
    else:
        # Without the second entry barrier, PE1's call-2 stage-0 set to PE0's flags[6] is wiped
        # by PE0's call-1 reset, so PE0 blocks forever on its stage-1 EQ wait (flags[6] == 1).
        epoch, op, (buf, value) = queues[0][0]
        assert (epoch, op, buf.addr(), value) == (2, "eq", (0, "flags", n + (2 % n)), 1)
        assert (0, "output2", 0) not in mem


def main():
    source = RS.read_text()
    source_delta(source)
    replay(source, True, n=N)
    # Delete only invocation two's entry; leave first rendezvous, ring, resets and words intact.
    (entry,) = functions(source, {"reduce_scatter_2d_op"})
    pos = next(
        n for n in entry.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "nvshmem_barrier_all_on_stream"
    )
    lines = source.splitlines(keepends=True)
    lines[pos.lineno - 1] = (
        "    if not getattr(ctx, '_reused', False):\n    "
        + lines[pos.lineno - 1]
        + "    ctx._reused = True\n"
    )
    replay("".join(lines), False, n=N)
    print(
        "Four ranks, two calls: 56 EQs, 8 entry returns, outputs 460/464/468/472 then "
        "860/864/868/872. Removing only the second entry loses PE0 flags[6] and blocks its stage-1 EQ."
    )


if __name__ == "__main__":
    main()
