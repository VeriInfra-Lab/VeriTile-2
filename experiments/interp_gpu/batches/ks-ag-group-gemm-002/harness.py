"""Per-rank harness for protocol-1 GPU batch `ks-ag-group-gemm-002` (Refs #297, #2362, K-S.8).

Supersedes `ks-ag-group-gemm-001` (#2360) with corrected TileScale 71e71457
module SHA-256 digests in `modules.json`.

Runs the landed two-rank TileScale grouped-GEMM kernel
`bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py` (#288) on two
local SM90 GPUs in the pinned `tilescale` environment (`71e71457`), covering:
- the exact `#288` REPORT.md / Kernels.lean fixture,
- normal and boundary int32 inputs,
- negative control `drop_wait` (removing `T.wait_eq`),
- negative control `swap_experts` (`token = expert` instead of `1 - expert`).
"""
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun.run import load_entry
from interp import gen_inputs

TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
SOURCE_REL = 'bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '3b14e699a643401e52df58bc3a3385887f1d74ec1240c3e3ba2134934cf69be4'
SENTINEL_INT32 = '0x80000000'

WAIT_LINE = '                T.wait_eq(Ready[1 - rank], 1, scope="sys", semantics="acquire")\n'
EXPERT_LINE = '                token = 1 - expert\n'
SWAPPED_EXPERT_LINE = '                token = expert\n'

FIXTURE_X = [[1, 2], [3, 4]]
FIXTURE_W = [[[2, 1], [3, 2]], [[1, 4], [2, 5]]]

EXPECTED_LAUNCH_KEYS = frozenset({
    'kernel', 'variant', 'input_mode', 'tilescale', 'source_sha256', 'modules_sha256',
})


class KSAgGroupGemmCompileError(Exception):
    """Compilation exception mapped by gpurun to status `compile_error`."""


def sources():
    raw = SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 differs from pinned {SOURCE_SHA256}')
    text = raw.decode('utf-8')
    if text.count(WAIT_LINE) != 1 or text.count(EXPERT_LINE) != 1:
        raise ValueError(f'{SOURCE_REL} missing expected single wait or expert line')
    return {
        'control': raw,
        'drop_wait': text.replace(WAIT_LINE, '', 1).encode('utf-8'),
        'swap_experts': text.replace(EXPERT_LINE, SWAPPED_EXPERT_LINE, 1).encode('utf-8'),
    }


def _input_spec(name, dtype, shape, gen):
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {
        'name': name,
        'dtype': dtype,
        'shape': list(shape),
        'gen': dict(gen),
        'sha256': tensor.sha256(),
    }


def request():
    variants = sources()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()

    def make_test(test_id, variant, input_mode, inputs):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'kernel': 'allgather_group_gemm',
                'variant': variant,
                'input_mode': input_mode,
                'tilescale': TILESCALE_PIN,
                'source_sha256': sha256(variants[variant]).hexdigest(),
                'modules_sha256': mod_sha,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'G', 'dtype': 'int32', 'shape': [2, 2], 'sentinel': SENTINEL_INT32},
                {'name': 'Ready', 'dtype': 'int32', 'shape': [2], 'sentinel': SENTINEL_INT32},
                {'name': 'Y', 'dtype': 'int32', 'shape': [2], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 240,
        }

    normal_inputs = [
        _input_spec('X', 'int32', [2, 2], {'class': 'normal', 'seed': 29741, 'low': -100, 'high': 100}),
        _input_spec('W', 'int32', [2, 2, 2], {'class': 'normal', 'seed': 29742, 'low': -100, 'high': 100}),
    ]
    boundary_inputs = [
        _input_spec('X', 'int32', [2, 2], {'class': 'boundary', 'seed': 29751, 'low': -1000, 'high': 1000}),
        _input_spec('W', 'int32', [2, 2, 2], {'class': 'boundary', 'seed': 29752, 'low': -1000, 'high': 1000}),
    ]

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': 'ks-ag-group-gemm-001',
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
        },
        'timeout_s': 1200,
        'notes': [
            'Refs #297, #2362 (K-S.8, superseding ks-ag-group-gemm-001 / #2360 with corrected TileScale 71e71457 module pins): protocol-1 distributed batch for the landed two-rank TileScale allgather_group_gemm kernel (bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py, #288) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test).',
            'ag_group_gemm/fixture runs the exact #288 REPORT.md fixture (Rank 0 X=(1,2), W=((2,1),(3,2)) -> Y=(7,10); Rank 1 X=(3,4), W=((1,4),(2,5)) -> Y=(12,19)). ag_group_gemm/normal and ag_group_gemm/boundary check exact int32 equality on generated inputs.',
            'ag_group_gemm/negative_drop_wait removes only T.wait_eq(Ready[1 - rank], 1, scope="sys", semantics="acquire") (observational negative control: stale G/Y possible, 0/5 does not rule out races). ag_group_gemm/negative_swap_experts changes token = 1 - expert to token = expert (deterministic negative control: expects Rank 0 Y=(4,17), Rank 1 Y=(9,26)).',
            'All judging happens on the development side via experiments/interp_gpu/batches/ks-ag-group-gemm-002/judge.py.',
        ],
        'tests': [
            make_test('ag_group_gemm/fixture', 'control', 'fixture', []),
            make_test('ag_group_gemm/normal', 'control', 'generated', normal_inputs),
            make_test('ag_group_gemm/boundary', 'control', 'generated', boundary_inputs),
            make_test('ag_group_gemm/negative_drop_wait', 'drop_wait', 'fixture', []),
            make_test('ag_group_gemm/negative_swap_experts', 'swap_experts', 'fixture', []),
        ],
    }


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {TILESCALE_PIN}')


def runtime():
    pins = json.loads((HERE / 'modules.json').read_text())
    loaded = (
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
    modules = {module.__name__: module for module in loaded}
    if modules.keys() != pins.keys():
        raise ValueError('TileScale module inventory drift')
    for name, module in modules.items():
        verify_pinned_module(module, pins[name], name)
    return modules['tilelang'], modules['tilelang.distributed.host']


def build(tilelang_mod, group, source):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'allgather_group_gemm.py'
        path.write_bytes(source)
        factory = load_entry('allgather_group_gemm.py::allgather_group_gemm', Path(tmp))
        try:
            return tilelang_mod.compile(factory(), compile_once=True, compile_group=group)
        except Exception as exc:
            raise KSAgGroupGemmCompileError('allgather_group_gemm compilation failed') from exc


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'ks-ag-group-gemm-002 needs ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-ag-group-gemm-002 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['kernel'] != 'allgather_group_gemm' or launch['tilescale'] != TILESCALE_PIN:
        raise ValueError('unexpected kernel or TileScale pin')
    if launch['modules_sha256'] != sha256((HERE / 'modules.json').read_bytes()).hexdigest():
        raise ValueError('modules.json SHA-256 mismatch in launch')
    variant = launch['variant']
    variants = sources()
    if variant not in variants or sha256(variants[variant]).hexdigest() != launch['source_sha256']:
        raise ValueError('variant source SHA-256 mismatch')
    if launch['input_mode'] == 'fixture':
        if inputs:
            raise ValueError('fixture mode expects no host input tensors')
    elif launch['input_mode'] == 'generated':
        if set(inputs.keys()) != {'X', 'W'} or tuple(inputs['X'].shape) != (2, 2) or tuple(inputs['W'].shape) != (2, 2, 2):
            raise ValueError('generated mode expects X[2,2] and W[2,2,2]')
    else:
        raise ValueError(f"unsupported input_mode {launch['input_mode']!r}")
    if set(outputs.keys()) != {'G', 'Ready', 'Y'}:
        raise ValueError('expected outputs G, Ready, Y')
    return variants[variant]


def run(rank, ranks, inputs, outputs, launch):
    source = _validate(rank, ranks, inputs, outputs, launch)
    import torch
    import torch.distributed as dist

    tilelang_mod, host = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local topology')
        allocator = tilelang_mod.get_allocator(
            size=2**20, device='cuda', is_distributed=True,
            local_rank=rank, num_local_ranks=ranks, group=group,
        )
        try:
            kernel = build(tilelang_mod, group, source)
            kernel.initialize(allocator=allocator)
            # Symmetric heap allocations in identical order across both ranks.
            X = tilelang_mod.tensor((2,), torch.int32, allocator=allocator)
            G = tilelang_mod.tensor((2, 2), torch.int32, allocator=allocator).zero_()
            Ready = tilelang_mod.tensor((2,), torch.int32, allocator=allocator).zero_()
            if launch['input_mode'] == 'fixture':
                local_x = torch.tensor(FIXTURE_X[rank], dtype=torch.int32, device='cuda')
                W = torch.tensor(FIXTURE_W[rank], dtype=torch.int32, device='cuda')
            else:
                local_x = inputs['X'][rank].contiguous()
                W = inputs['W'][rank].contiguous()
            X.copy_(local_x)
            Y = outputs['Y'].clone()
            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(X, G, Ready, W, Y)
            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['G'].copy_(G)
            outputs['Ready'].copy_(Ready)
            outputs['Y'].copy_(Y)
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()
