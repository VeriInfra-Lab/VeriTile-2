"""Replay two single-node calls to the pinned RS entry with a FIFO host backend."""

import ast
import dataclasses
from collections import deque
from types import SimpleNamespace

from check_mesh_host import RS, functions, source_delta


@dataclasses.dataclass(frozen=True)
class View:
    pe: int
    region: str
    shape: tuple
    offset: int
    emit: object = dataclasses.field(compare=False)

    @property
    def dtype(self):
        return "int64" if self.region == "flags" else "bf16"

    is_cuda = True

    def is_contiguous(self):
        return True

    def __getitem__(self, key):
        if isinstance(key, int):
            key = slice(key, key + 1)
        start, end, stride = key.indices(self.shape[0])
        assert stride == 1
        width = self.shape[1] if len(self.shape) == 2 else 1
        return dataclasses.replace(self, offset=self.offset + start * width,
                                   shape=(end - start, *self.shape[1:]))

    def copy_(self, src):
        self.emit("copy", self, src)

    def fill_(self, value):
        self.emit("reset", self, value)

    def addr(self):
        return self.pe, self.region, self.offset


def submissions(source):
    """Submit the actual rank-local program twice, capturing both flag halves."""
    queues = [deque(), deque()]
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

    env = dict(dataclasses=dataclasses, torch=SimpleNamespace(cuda=SimpleNamespace(
        current_stream=lambda: stream)), nvshmem_barrier_all_on_stream=entry,
        has_fullmesh_nvlink=lambda: False, _wait_eq_cuda=lambda buf, n: emit("eq", buf, n),
        _set_signal_cuda=lambda buf, n: emit("set", buf, n),
        add_continuous=lambda a, b, out: emit("sum", a, b, out))
    targets = {"ReduceScatter2DContext", "reduce_scatter_ring_push_1d_intra_node_ce",
               "reduce_scatter_for_each_node_ring", "reduce_scatter_multi_node", "reduce_scatter_2d_op"}
    nodes = ast.parse("from __future__ import annotations").body + functions(source, targets)
    exec(compile(ast.Module(nodes, []), str(RS), "exec"), env)
    flags = [view(pe, "flags", (4,)) for pe in range(2)]
    shards = [view(pe, "scatter", (2, 1)) for pe in range(2)]
    for pe in range(2):
        active.pe = pe
        ctx = env["ReduceScatter2DContext"](2, 1, pe, 2, 2, "bf16", shards, shards,
            shards, flags, None, SimpleNamespace(wait_stream=join), 1, 1, 1)
        assert ctx.nnodes == 1
        for epoch in (1, 2):
            active.epoch = epoch
            # External producer-ready input. This replay starts at the RS entry.
            emit("input")
            out = view(pe, f"output{epoch}", (1, 1))
            assert env["reduce_scatter_2d_op"](view(pe, f"input{epoch}", (2, 1)), ctx, out) is out
    return queues


def replay(source, expected_barrier):
    queues = submissions(source)
    mem = {(r, "flags", i): 0 for r in range(2) for i in range(4)}
    arrived = {1: set(), 2: set()}
    events = []

    def step(r):
        if not queues[r]:
            return False
        epoch, op, args = queues[r][0]
        if op == "entry":
            arrived[epoch].add(r)
            if len(arrived[epoch]) < 2:
                return False
        elif op == "input":
            for i in range(2):
                mem[r, "flags", i] = 1
                mem[r, f"input{epoch}", i] = 100 * epoch + 10 * r + i
        elif op == "eq":
            buf, value = args
            assert buf.dtype == "int64"
            if mem[buf.addr()] != value:
                return False
        elif op == "set":
            buf, value = args
            assert buf.addr() == (1-r, "flags", 2 + (1-r))
            mem[buf.addr()] = value
        elif op == "reset":
            buf, value = args
            assert (buf.addr(), buf.shape, value) == ((r, "flags", 0), (4,), 0)
            for i in range(4):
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

    # PE0 stops immediately before its first reset. PE1 attempts the next entry.
    assert step(0) and step(1)
    for _ in range(24):
        for r in (0, 1):
            if r == 0 and queues[r][0][:2] == (1, "reset"):
                continue
            step(r)
    assert queues[0][0][:2] == (1, "reset")
    assert mem[0, "output1", 0] == 210 and mem[1, "output1", 0] == 212
    assert ((1, 2, "set") in events) == (not expected_barrier)
    if expected_barrier:
        assert queues[1][0][:2] == (2, "entry") and arrived[2] == {1}
    assert step(0)
    assert mem[0, "flags", 2] == 0
    for _ in range(32):
        for r in (0, 1):
            step(r)
    if expected_barrier:
        assert not any(queues)
        assert events.index((0, 1, "reset")) < events.index((1, 2, "set"))
        assert [mem[r, "output2", 0] for r in (0, 1)] == [410, 412]
        for r in (0, 1):
            for epoch in (1, 2):
                assert events.count((r, epoch, "entry")) == 1
                assert events.count((r, epoch, "eq")) == 3
    else:
        assert not queues[1]
        epoch, op, (buf, value) = queues[0][0]
        assert (epoch, op, buf.addr(), value) == (2, "eq", (0, "flags", 2), 1)
        assert (0, "output2", 0) not in mem


def main():
    source = RS.read_text()
    source_delta(source)
    replay(source, True)
    # Delete only invocation two's entry; leave first rendezvous, ring, resets and words intact.
    (entry,) = functions(source, {"reduce_scatter_2d_op"})
    pos = next(n for n in entry.body if isinstance(n, ast.Expr) and
               isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "nvshmem_barrier_all_on_stream")
    lines = source.splitlines(keepends=True)
    lines[pos.lineno-1] = "    if not getattr(ctx, '_reused', False):\n    " + lines[pos.lineno-1] + "    ctx._reused = True\n"
    replay("".join(lines), False)
    print("Two ranks, two calls: 12 EQs, 4 entry returns, outputs 210/212 then 410/412. "
          "Removing only the second entry loses PE0 flags[2] and blocks its last EQ.")


if __name__ == "__main__":
    main()
