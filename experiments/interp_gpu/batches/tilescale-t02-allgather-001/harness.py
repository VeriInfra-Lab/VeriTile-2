"""Per-rank harness for protocol-1 GPU batch `tilescale-t02-allgather-001` (Refs #2587, K2).

Exercises the landed project-authored TileScale port of Tutorial 02:
`bench/tilelang/tutorials/T02/intra_node_allgather.py` (`all_gather_2d_put_block_kernel`)
on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5` fresh launches per test):

1. `intra_node_allgather/exact`: `WORLD_SIZE=2, M_PER_RANK=16, N=64, DISPATCH_BLOCK_NUM=1, SIGNAL_TARGET=1`,
   exact integer `int8 [-64, 64]` inputs cast to `float16`.
2. `intra_node_allgather/normal`: `WORLD_SIZE=2, M_PER_RANK=16, N=64, DISPATCH_BLOCK_NUM=1, SIGNAL_TARGET=7`,
   normal `float16` inputs, non-default signal target; bit-exact copy semantics.
3. `intra_node_allgather/negative_zero_dispatch`: deterministic negative control running the
   unmodified kernel with `DISPATCH_BLOCK_NUM=0` (zero remote pushes), leaving the remote slice
   at zero and remote signal at 0; deterministically mismatches the `DISPATCH_BLOCK_NUM=1` reference
   on 5/5 repeats.
"""
import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
SOURCE_REL = 'bench/tilelang/tutorials/T02/intra_node_allgather.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '8836835e4cb891da501d97719750de03b4cac64643e2b04ef95a10735cff0854'

SENTINEL_FP16 = '0x7e01'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**24


class TileScaleTutorialCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def source_bytes():
    raw = SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 differs from pinned {SOURCE_SHA256}')
    return raw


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
    raw = source_bytes()
    src_sha = sha256(raw).hexdigest()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    exact_in = _input_spec(
        'local_data', 'int8', [2, 16, 64],
        {'class': 'normal', 'seed': 258721, 'low': -64, 'high': 64},
    )
    normal_in = _input_spec(
        'local_data', 'fp16', [2, 16, 64],
        {'class': 'normal', 'seed': 258722},
    )

    def make_test(test_id, variant, dispatch_block_num, signal_target, input_cast, in_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'all_gather_2d_put_block_kernel',
                'variant': variant,
                'world_size': 2,
                'm_per_rank': 16,
                'n': 64,
                'dispatch_block_num': dispatch_block_num,
                'signal_target': signal_target,
                'threads': 128,
                'dtype': 'float16',
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [in_spec],
            'outputs': [
                {'name': 'ag_buffer', 'dtype': 'fp16', 'shape': [32, 64], 'sentinel': SENTINEL_FP16},
                {'name': 'signal_buffer', 'dtype': 'int32', 'shape': [2], 'sentinel': SENTINEL_INT32},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 240,
        }

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': None,
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 1,
        },
        'timeout_s': 900,
        'notes': [
            'Refs #2587 (K2, TileScale port of Tutorial 02): protocol-1 distributed batch for project-authored bench/tilelang/tutorials/T02/intra_node_allgather.py on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). Exclusive pair: no.',
            'Pre-run predictions: intra_node_allgather/exact (DISPATCH_BLOCK_NUM=1, SIGNAL_TARGET=1) -> bit-identical pass (0 ULP, signal_buffer == [1, 1]); intra_node_allgather/normal (DISPATCH_BLOCK_NUM=1, SIGNAL_TARGET=7) -> bit-identical pass (0 ULP, signal_buffer == [7, 7]); intra_node_allgather/negative_zero_dispatch (DISPATCH_BLOCK_NUM=0, zero remote pushes) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'TileScale T02 cites A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st on signal_buffer; DL-03 platform evidence and A8 link checks are enforced by judge.py.',
        ],
        'tests': [
            make_test('intra_node_allgather/exact', 'control', 1, 1, 'fp16', exact_in),
            make_test('intra_node_allgather/normal', 'control', 1, 7, 'none', normal_in),
            make_test('intra_node_allgather/negative_zero_dispatch', 'zero_dispatch', 0, 1, 'fp16', exact_in),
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
    modules = {m.__name__: m for m in loaded}
    if modules.keys() != pins.keys():
        raise ValueError('TileScale module inventory drift')
    for name, module in modules.items():
        verify_pinned_module(module, pins[name], name)
    return (
        modules['tilelang'],
        modules['tilelang.distributed.host'],
        modules['tilelang.distributed.topology'],
    )


def _load_source_module(tmp_dir, filename, raw_bytes, mod_name):
    path = Path(tmp_dir) / filename
    path.write_bytes(raw_bytes)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _compile_or_init(tilelang_mod, group, allocator, maybe_kernel, label):
    try:
        if hasattr(maybe_kernel, 'initialize'):
            kernel = maybe_kernel
        else:
            kernel = tilelang_mod.compile(maybe_kernel, compile_once=True, compile_group=group)
        if hasattr(kernel, 'initialize'):
            kernel.initialize(allocator=allocator)
        return kernel
    except Exception as exc:
        raise TileScaleTutorialCompileError(f'{label} compilation or initialization failed') from exc


def validate_launch(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'{HERE.name} requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch.get('modules_sha256') != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')
    if launch.get('kernel') != 'all_gather_2d_put_block_kernel':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    if launch.get('variant') not in ('control', 'zero_dispatch'):
        raise ValueError(f"unsupported variant {launch.get('variant')!r}")
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('T02 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    m_per_rank = int(launch['m_per_rank'])
    n_cols = int(launch['n'])
    dispatch_block_num = int(launch['dispatch_block_num'])
    signal_target = int(launch['signal_target'])
    threads = int(launch['threads'])
    dtype = launch['dtype']
    variant = launch['variant']

    if set(inputs.keys()) != {'local_data'} or set(outputs.keys()) != {'ag_buffer', 'signal_buffer', 'topology'}:
        raise ValueError('unexpected inputs/outputs for T02 intra_node_allgather')
    if tuple(inputs['local_data'].shape) != (ranks, m_per_rank, n_cols):
        raise ValueError('T02 local_data shape mismatch')
    if tuple(outputs['ag_buffer'].shape) != (ranks * m_per_rank, n_cols):
        raise ValueError('T02 ag_buffer shape mismatch')
    if tuple(outputs['signal_buffer'].shape) != (ranks,):
        raise ValueError('T02 signal_buffer shape mismatch')

    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        allocator = tilelang_mod.get_allocator(
            size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
            local_rank=rank, num_local_ranks=ranks, group=group,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                mod = _load_source_module(tmp, 'intra_node_allgather.py', raw, 'ts_t02_allgather')
                try:
                    raw_k = mod.all_gather_2d_put_block_kernel(
                        WORLD_SIZE=ranks,
                        M_PER_RANK=m_per_rank,
                        N=n_cols,
                        DISPATCH_BLOCK_NUM=dispatch_block_num,
                        SIGNAL_TARGET=signal_target,
                        THREADS=threads,
                        dtype=dtype,
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError('all_gather_2d_put_block_kernel factory failed') from exc
                kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, 'all_gather_2d_put_block_kernel')

            ag_buffer = tilelang_mod.tensor((ranks * m_per_rank, n_cols), torch.float16, allocator=allocator).zero_()
            signal_buffer = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()

            src = inputs['local_data'][rank].to(torch.float16) if launch['input_cast'] == 'fp16' else inputs['local_data'][rank]
            ag_buffer[rank * m_per_rank : (rank + 1) * m_per_rank, :].copy_(src.contiguous())
            signal_buffer[rank] = signal_target

            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(ag_buffer, signal_buffer)
            torch.cuda.synchronize()
            dist.barrier(group)

            outputs['ag_buffer'].copy_(ag_buffer)
            outputs['signal_buffer'].copy_(signal_buffer)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            variant_code = {'control': 1, 'zero_dispatch': 2}[variant]
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t02-allgather-001 batch.json.')
    ap.add_argument('--write', action='store_true', help='Write batch.json from request().')
    ap.add_argument('--check', action='store_true', help='Verify batch.json matches request() and gpurun dist schema.')
    args = ap.parse_args(argv)
    spec = request()
    path = HERE / 'batch.json'
    if args.write:
        path.write_text(json.dumps(spec, indent=2) + '\n')
    if args.check or not args.write:
        if not path.is_file():
            raise SystemExit(f'missing {path}')
        actual = json.loads(path.read_text())
        if actual != spec:
            raise SystemExit('batch.json drifted from harness.py::request()')
        from gpurun import dist as gpurun_dist
        gpurun_dist.check_request(actual)
        print(f'ok: {actual["batch_id"]} ({len(actual["tests"])} tests)')


if __name__ == '__main__':
    main()
