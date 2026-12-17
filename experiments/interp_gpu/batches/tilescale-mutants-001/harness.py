"""Two local ranks, one fresh A07 kernel per process. No DeepEP dependency."""

from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval import mutate
from gpurun.run import load_entry

PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
CORPUS = 'a6a5fa6c3975484d6fcb65b0457172ee937cd0beceda2b442d533919bcd67b4a'
OPS = ('control', 'remove-wait', 'weaken-release', 'noncoherent-load')


def sources():
    """Reconstruct only the owner-approved edits, never code supplied by launch."""
    records = mutate.generate()
    if sha256(records).hexdigest() != CORPUS or records != mutate.OUTPUT.read_bytes():
        raise ValueError('E.1 inventory drift')
    result = {'control': (ROOT / mutate.TAIL).read_bytes()}
    for op, path, before, after, *_ in mutate.variants():
        if path == mutate.TAIL:
            if op in result or before.encode() != result['control']:
                raise ValueError('unexpected A07 baseline or duplicate edit')
            result[op] = after.encode()
    if set(result) != set(OPS):
        raise ValueError('unexpected A07 operators')
    return result


def request():
    kernels = sources()
    host = {name: sha256((HERE / name).read_bytes()).hexdigest()
            for name in ('harness.py', 'launcher.py', 'modules.json')}
    return dict(protocol=1, batch_id=HERE.name, mode='dist', supersedes=None,
                requires=dict(sm=90, gpus=2, env='tilescale'), timeout_s=1800,
                tests=[dict(id=op, frontend='tilescale', launcher='tilescale-a07',
                            ranks=2, repeats=5, inputs=[],
                            entry=f'{HERE.relative_to(ROOT)}/harness.py::run',
                            launch=dict(operator=op, tilescale=PIN, host=host,
                                        sha256=sha256(kernels[op]).hexdigest()),
                            outputs=[dict(name='words', dtype='int32', shape=[3])])
                       for op in OPS])


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {PIN}')


def runtime():
    pins = json.loads((HERE / 'modules.json').read_text())
    modules = (
        importlib.import_module('tilelang'),
        importlib.import_module('tilelang.jit'),
        importlib.import_module('tilelang.distributed'),
        importlib.import_module('tilelang.distributed.allocator'),
        importlib.import_module('tilelang.distributed.host'),
        importlib.import_module('tilelang.distributed.shared_memory'),
        importlib.import_module('tilelang.distributed.tensor'),
        importlib.import_module('tilelang.distributed.topology'),
        importlib.import_module('tilelang.utils.tensor'),
        importlib.import_module('tilelang.utils.target'),
        importlib.import_module('tilelang.language'),
        importlib.import_module('tilelang.language.distributed'),
        importlib.import_module('tilelang.language.distributed.common'),
        importlib.import_module('tilelang.language.distributed.comm'),
        importlib.import_module('tilelang.language.distributed.sync'),
    )
    by_name = {module.__name__: module for module in modules}
    if by_name.keys() != pins.keys():
        raise ValueError('TileScale module inventory drift')
    for name, module in by_name.items():
        verify_pinned_module(module, pins[name], name)
    return by_name['tilelang'], by_name['tilelang.distributed.host']


class A07CompileError(Exception):
    """Only frontend/compile exceptions get gpurun's compile_error status."""


def build(tilelang, group, source):
    # Keep a real file for the T.prim_func source reader through compilation.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'a07.py'
        path.write_bytes(source)
        factory = load_entry('a07.py::queue_tail_release_acquire', Path(tmp))
        try:
            return tilelang.compile(factory(), compile_once=True, compile_group=group)
        except Exception as exc:
            raise A07CompileError('A07 construction or compile failed') from exc


def run(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1) or inputs:
        raise ValueError('A07 needs two local ranks and no host inputs')
    source = sources()[launch['operator']]
    if launch['tilescale'] != PIN or sha256(source).hexdigest() != launch['sha256']:
        raise ValueError('A07 source or TileScale pin differs')
    import torch
    import torch.distributed as dist

    tilelang, host = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local topology')
        allocator = tilelang.get_allocator(size=2**20, device='cuda', is_distributed=True,
                                           local_rank=rank, num_local_ranks=ranks, group=group)
        try:
            kernel = build(tilelang, group, source)
            kernel.initialize(allocator=allocator)
            # Both ranks allocate data then tail in the same peer-visible heap order.
            data = tilelang.tensor((1,), torch.int32, allocator=allocator).zero_()
            tail = tilelang.tensor((1,), torch.int32, allocator=allocator).zero_()
            out = torch.full((1,), -1, dtype=torch.int32, device='cuda')
            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(data, tail, out)
            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['words'].copy_(torch.cat((data, tail, out)))
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()
