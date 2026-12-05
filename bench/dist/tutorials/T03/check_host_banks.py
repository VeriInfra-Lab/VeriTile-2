"""Run pinned K3 host callbacks and record one actual receiver lane's NVSHMEM call.

The host copy and byte comparison operate on physical Python byte views. The
peer's first-round slice is prefilled, so the comparator does not model network
delivery. The recording profiler runs the requested five warmups and ten timed
callbacks, without CUDA timing. The recorded EQ call does not simulate a wait.
"""
import ast
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
NAMES = {'AllGatherContext', 'all_gather_push_1d_kernel', 'all_gather_push_1d', 'perf_ag'}


class Buffer:
    def __init__(self, bank, data, trace, start=0):
        self.bank, self.data, self.trace, self.start = bank, data, trace, start

    def __getitem__(self, part):
        begin, _, step = part.indices(len(self.data))
        assert step == 1
        return Buffer(self.bank, self.data[part], self.trace, self.start + begin)

    @property
    def nbytes(self):
        return len(self.data)

    def cuda(self):
        return self

    def view(self, dtype):
        assert dtype == 'int8'
        return self

    def copy_(self, other):
        self.trace.append(('copy', self.bank, self.start, bytes(other.data)))
        self.data[:] = other.data


class Flags:
    def __init__(self, bank, size, trace):
        self.bank, self.size, self.trace = bank, size, trace
        self.words = [99] * size

    def zero_(self):
        self.words[:] = [0] * self.size
        self.trace.append(('zero', self.bank, tuple(self.words)))
        return self

    def __add__(self, peer):
        assert 0 <= peer < self.size
        return self.bank, peer


def definitions(source):
    tree = ast.parse(source)
    return [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES]


def check(original, repaired):
    nodes = definitions(repaired)
    assert {n.name for n in nodes} == NAMES
    assert list(map(ast.dump, definitions(original))) == list(map(ast.dump, nodes))
    statements = ast.parse(repaired).body
    start, = [i for i, n in enumerate(statements) if isinstance(n, ast.Assign)
              and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'AllGatherContext']
    first_call, = [i for i, n in enumerate(statements) if isinstance(n, ast.Expr)
                   and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'perf_ag'
                   and ast.unparse(n.value.args[0]) == 'all_gather_push_1d']
    entry = compile(ast.Module(body=nodes + statements[start:first_call + 1], type_ignores=[]),
                    'T03-fixed.py', 'exec')
    for world in (2, 4):
        for rank in range(world):
            replay(entry, world, rank)


def replay(entry, world, rank):
    size = 8
    peer = 0 if rank != 0 else 1
    begin, end = size * rank // world, size * (rank + 1) // world
    trace, flags = [], []
    values = bytes(range(1, size + 1))

    def buffer(bank, data):
        return Buffer(bank, memoryview(bytearray(data)), trace)

    reference = buffer('reference', values)
    banks = [buffer(0, values), buffer(1, [0xB1] * size)]
    banks[0].data[begin:end] = bytes([0xA0]) * (end - begin)

    def compare(result, ref, *, atol, rtol):
        trace.append(('compare', result.bank))
        assert atol == rtol == 0 and bytes(result.data) == bytes(ref.data)

    def allocate(shape, dtype):
        assert shape == (world,) and dtype == 'signal'
        flag = Flags(len(flags), shape[0], trace)
        flags.append(flag)
        return flag

    def profile(callback, *, warmup_iters, iters):
        assert (warmup_iters, iters) == (5, 10)
        for _ in range(warmup_iters + iters):
            callback()
        return None, 1.0

    def record_wait(pointer, operation, value):
        trace.append(('wait', *pointer, operation, value))

    class Kernel:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, grid):
            def dispatch(data, count, flag, n, pe, epoch):
                assert grid == (world,) and (count, n, pe) == (end - begin, world, rank)
                trace.append(('launch', data.bank, flag.bank, epoch, bytes(data.data[begin:end])))
                # Execute the actual waiting CTA's non-self lane; record its NVSHMEM call.
                self.function(data, count, flag, n, pe, epoch)
            return dispatch

    torch = SimpleNamespace(Tensor=Buffer, int8='int8', int32='int32',
                            cuda=SimpleNamespace(current_stream=lambda: (rank, 0)),
                            arange=lambda *a, **k: reference, randint=lambda *a, **k: reference,
                            distributed=SimpleNamespace(broadcast=lambda *a, **k: None,
                                all_gather_into_tensor=lambda *a, **k: trace.append(('nccl',))),
                            testing=SimpleNamespace(assert_close=compare))
    env = dict(dataclass=dataclass, torch=torch, triton_dist=SimpleNamespace(jit=lambda **kw: Kernel),
               tl=SimpleNamespace(constexpr=int, program_id=lambda _: rank), tid=lambda _: peer,
               __syncthreads=lambda: None, libshmem_device=SimpleNamespace(signal_wait_until=record_wait,
                    NVSHMEM_CMP_EQ='EQ', NVSHMEM_CMP_GE='GE'), RANK=rank, WORLD_SIZE=world,
               LOCAL_WORLD_SIZE=world, NNODES=1, TP_GROUP=SimpleNamespace(rank=lambda: rank),
               perf_func=profile, sleep_async=lambda _: None, nvshmem_barrier_all_on_stream=lambda stream: trace.append(('barrier', stream)),
               NVSHMEM_SIGNAL_DTYPE='signal', nvshmem_create_tensor=allocate, symm_ag_buffer=banks, nbytes=size)
    with redirect_stdout(StringIO()):
        exec(entry, env)

    own = values[begin:end]
    expected = [('zero', bank, (0,) * world) for bank in range(2)]
    expected += [('barrier', (rank, 0)), ('copy', 0, begin, own)]
    for i in range(16):
        data, flag, epoch = i % 2, (i + 1) % 2, 11 + i
        expected += [('launch', data, flag, epoch, own if data == 0 else bytes([0xB1]) * len(own)),
                     ('wait', flag, peer, 'EQ', epoch)]
        if i == 0:
            expected += [('compare', 0)] + [('nccl',)] * 15 + [('barrier', (rank, 0))]
    assert trace == expected, f'world {world}, rank {rank}: host trace differs: {trace}'
    assert env['ctx'].signal_value == 26


if __name__ == '__main__':
    src = '03-inter-node-allgather'
    check((HERE / f'{src}.py').read_text(), (HERE / f'{src}-fixed.py').read_text())
    print('T03 K3: all ranks at world sizes 2 and 4, both local zero fills and the first stream barrier, one verification plus 5+10 recording-profiler callbacks; '
          'one owner copy, one reference comparison, alternating data/flag banks and EQ 11..26.')
