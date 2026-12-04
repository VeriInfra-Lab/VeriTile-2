"""Replay the pinned one-word T06 host entry with recording CUDA and NVSHMEM calls."""
from __future__ import annotations
import ast
import dataclasses
import inspect
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HOST_FUNCTIONS = {
    'ReduceScatter2DContext', 'create_reduce_scater_2d_ctx', 'intra_node_scatter',
    'kernel_inter_node_p2p_for_same_local_rank', 'reduce_scatter_for_each_node',
    'reduce_scatter_multi_node', 'reduce_scatter_2d_op'
}
REDUCERS = {'ring_reduce', 'ring_reduce_tma', 'ring_reduce_non_tma'}


def load_functions(text, names, globals_, filename):
    """Keep the actual control flow; replace only device/library entry points."""
    nodes = [n for n in ast.parse(text).body if getattr(n, 'name', None) in names]
    assert {n.name for n in nodes} == names
    for node in nodes:
        if node.name == 'kernel_inter_node_p2p_for_same_local_rank':
            node.decorator_list = []
    exec(compile(ast.Module(nodes, []), filename, 'exec'), globals_)


def location(loop):
    # The archive adds three source/licence lines above the pinned tutorial.
    line = iteration = 0
    frame = inspect.currentframe().f_back
    while frame:
        if frame.f_code.co_filename == 'T06':
            if frame.f_code.co_name == 'reduce_scatter_for_each_node' and frame.f_lineno in loop:
                iteration = frame.f_locals['n']
            if not line and frame.f_code.co_name in {
                'reduce_scatter_2d_op', 'reduce_scatter_for_each_node',
                'reduce_scatter_multi_node', 'intra_node_scatter'
            }:
                line = frame.f_lineno - 3
        frame = frame.f_back
    return line, iteration


@dataclasses.dataclass
class View:
    runtime: object
    rank: int
    region: str
    start: int
    shape: tuple
    dtype: object
    device = 'cuda'

    def __getitem__(self, index):
        rows = index[0] if isinstance(index, tuple) else index
        start, stop, step = rows.indices(self.shape[0])
        assert step == 1
        return dataclasses.replace(self, start=self.start + start,
                                   shape=(max(0, stop-start), *self.shape[1:]))

    def __add__(self, offset):
        return dataclasses.replace(self, start=self.start+offset)

    def addr(self):
        return f'{self.region}/{self.rank}/{self.start}'

    def copy_(self, other):
        assert self.shape == other.shape == (1, 1)
        self.runtime.record('copy', other.addr(), self.addr())

    def zero_(self):
        self.fill_(0)

    def fill_(self, value):
        self.runtime.record('fill', self.addr(), self.shape[0], value)


class Stream:
    def __init__(self, runtime, lane):
        self.runtime, self.lane = runtime, lane

    def wait_stream(self, source):
        self.runtime.record('join', source.lane, self.lane, lane=self.lane)


class Launch:
    def __init__(self, handler):
        self.handler = handler

    def __getitem__(self, grid):
        def submit(*args, **meta):
            return self.handler(grid(meta) if callable(grid) else grid, args, meta)
        return submit


class Recorder:
    def __init__(self, rank, tma):
        self.rank, self.tma = rank, tma
        self.main = Stream(self, 0)
        self.active = self.main
        self.streams = iter([2, 1])  # constructor creates p2p, then reduction
        self.allocations = iter(['scatter','rs_per_node','p2p','signal'])
        self.events = []
        self.dtype = SimpleNamespace(element_ty=SimpleNamespace(primitive_bitwidth=16))

    def record(self, op, *args, lane=None):
        line, iteration = location(self.loop)
        self.events.append((line, iteration, self.active.lane if lane is None else lane, op, *args))

    @contextmanager
    def use(self, stream):
        old, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = old

    def allocate(self, shape, dtype, rank, local_size):
        assert rank == self.rank and local_size == 2
        region = next(self.allocations)
        return [View(self, 2*(rank//2)+i, region, 0, tuple(shape), dtype) for i in range(local_size)]

    def numerical(self, grid, args, meta):
        src, dst, *scalars = args
        if self.tma:
            rows, cols, begin, splits = scalars
            assert (rows, cols) == (1, 1)
            tile = f'{meta["BLOCK_SIZE_M"]}x{meta["BLOCK_SIZE_N"]}'
        else:
            elems, begin, splits = scalars
            assert elems == 1
            tile = str(meta['BLOCK_SIZE'])
        assert src.shape == (2,1) and dst.shape == (1,1) and splits == 2
        self.record('reduce', src.addr(), dst.addr(), begin, grid[0], tile, meta['num_warps'])

    def capture(self, host, reducers):
        each, = [n for n in ast.parse(host).body if getattr(n, 'name', None) == 'reduce_scatter_for_each_node']
        loop, = [n for n in ast.walk(each) if isinstance(n, ast.For)]
        self.loop = range(loop.lineno, loop.end_lineno + 1)
        cuda = SimpleNamespace(current_stream=lambda: self.active, stream=self.use,
                               Stream=lambda priority: Stream(self,next(self.streams)))
        torch = SimpleNamespace(cuda=cuda, empty=lambda shape, dtype, device:
            View(self, self.rank, 'output', 0, tuple(shape), dtype))
        contexts = []
        def create_barrier(native):
            assert native
            contexts.append(object())
            return contexts[-1]
        def k11(context, stream):
            assert context is contexts[0] and stream is self.active
            self.record('k11')
        def world(stream):
            assert stream is self.active
            self.record('world')
        def put(dst, src, size, rank):
            self.record('put', src.addr(), dataclasses.replace(dst,rank=rank).addr(), size)
        env = dict(__name__=__name__, torch=torch, dataclasses=dataclasses, has_tma=lambda: self.tma,
                   triton=SimpleNamespace(set_allocator=lambda f: None, cdiv=lambda m,n:(m+n-1)//n),
                   dl=SimpleNamespace(rank=lambda: self.rank, num_ranks=lambda: 4),
                   tl=SimpleNamespace(constexpr=lambda x:x), libshmem_device=SimpleNamespace(putmem_block=put),
                   BarrierAllContext=create_barrier, barrier_all_on_stream=k11,
                   nvshmem_barrier_all_on_stream=world, nvshmem_create_tensors=self.allocate,
                   NVSHMEM_SIGNAL_DTYPE='i32', kernel_ring_reduce_tma=Launch(self.numerical),
                   kernel_ring_reduce_non_tma=Launch(self.numerical))
        load_functions(host, HOST_FUNCTIONS, env, 'T06')
        load_functions(reducers, REDUCERS, env, 'RS')
        kernel = env['kernel_inter_node_p2p_for_same_local_rank']
        def issue(grid, args, meta):
            assert grid == (1,) and meta == {'num_warps':16} and args[:4] == (0,2,1,1)
            kernel(*args)
        env[kernel.__name__] = Launch(issue)
        caller, = [n for n in ast.walk(ast.parse(host)) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == 'create_reduce_scater_2d_ctx']
        overlap, = [k.value for k in caller.keywords if k.arg == 'overlap_with_gemm']
        assert ast.literal_eval(overlap) is False
        ctx = env['create_reduce_scater_2d_ctx'](4, 1, self.rank, 4, 2, self.dtype, overlap_with_gemm=False)
        assert self.events == [(0,0,0,'fill',f'signal/{self.rank}/0',8,0),(0,0,0,'world')]
        self.events.clear()
        returned = env['reduce_scatter_2d_op'](View(self,self.rank,'input',0,(4,1),self.dtype),ctx)
        assert len(contexts) == 1
        assert returned.addr() == f'output/{self.rank}/0'
        return self.events


def check_trace(events, plan, tma):
    timeline, (flat_args, tma_args) = plan
    expected = [(lane, name, round_) for lane, (name, round_) in timeline]
    # The caller already has work on its main stream. The signed history
    # groups both scatter copies in a round and stops at the final launch.
    projected = [(0, 'caller', 0)]
    inputs = []
    counts = {}
    last = {}
    before = []
    for pos, (line, occurrence, lane, op, *args) in enumerate(events):
        deps = {last[lane]} if lane in last else set()
        if op == 'join' and args[0] in last:
            deps.add(last[args[0]])
        before.append(deps | set().union(*(before[d] for d in deps)))
        last[lane] = pos
        n = counts.get(line, 0)
        counts[line] = n + 1
        if op in {'copy', 'reduce', 'put', 'fill'}:
            inputs.append([op, *map(str, args)])
        if op == 'fill':
            assert line == 432 and lane == 0 and pos == len(events)-1
        elif op == 'join':
            projected.extend([(args[0], f'T06:{line}/record', occurrence), (args[1], f'T06:{line}/wait', occurrence)])
        elif line == 294:
            if n % 2 == 0:
                projected.append((lane,'T06:294',occurrence))
        else:
            projected.append((lane,f'T06:{line}',occurrence))
    assert projected == expected, (projected, expected)
    data = tma_args if tma else flat_args
    assert inputs == data, (inputs, data)
    k12, = [i for i,e in enumerate(events) if e[3] == 'put']
    scatter1 = [i for i,e in enumerate(events) if e[0] == 294][2:]
    local, = [i for i,e in enumerate(events) if e[0] == 360]
    barrier, = [i for i,e in enumerate(events) if e[0] == 398]
    final, = [i for i,e in enumerate(events) if e[0] == 406]
    assert len(scatter1) == 2
    assert all(k12 not in before[s] and s not in before[k12] for s in scatter1)
    assert k12 in before[local] and local in before[barrier] and barrier in before[final]


def check(host, repaired, reducer, plans):
    for rank in range(4):
        for tma in (False, True):
            check_trace(Recorder(rank,tma).capture(repaired,reducer), plans[rank], tma)
            if rank < 2:
                check_trace(Recorder(rank,tma).capture(host,reducer), plans[rank], tma)
            else:
                runtime = Recorder(rank,tma)
                try:
                    runtime.capture(host,reducer)
                except IndexError as error:
                    frame = error.__traceback__
                    while frame.tb_next:
                        frame = frame.tb_next
                    assert frame.tb_frame.f_code.co_name == 'create_reduce_scater_2d_ctx'
                    assert frame.tb_lineno - 3 == 202 and runtime.events == []
                else:
                    raise AssertionError('Original constructor should reject this global rank')


if __name__ == '__main__':
    result = subprocess.run(['lake','env','lean','--stdin'], cwd=HERE.parents[3], text=True,
        input='import bench.dist.tutorials.T06.Proofs.HostOrder\n#eval IO.println VeriTile.Bench.T06.HostOrder.exportedPlan\n',
        capture_output=True, check=True)
    check((HERE/'06-inter-node-reduce-scatter.py').read_text(),
          (HERE/'06-inter-node-reduce-scatter-fixed.py').read_text(),
          (HERE/'reduce_scatter_final.py').read_text(), json.loads(result.stdout))
    print('T06 host replay: 8 repaired and 4 pinned complete submission traces; 4 pinned constructor refusals')
