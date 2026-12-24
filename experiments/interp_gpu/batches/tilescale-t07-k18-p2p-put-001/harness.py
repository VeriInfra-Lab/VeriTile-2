"""Per-rank harness for protocol-1 GPU batch `tilescale-t07-k18-p2p-put-001` (Refs #2587, K18).

Runs the project-written (项目自写) TileScale K18 source
`bench/tilelang/tutorials/T07/k18_p2p_put_block.py` (`p2p_put_block_kernel`, owner list 79 item 3c;
not an upstream TileScale kernel) on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`,
`env: tilescale` at `71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test). The two
ranks are two logical nodes of one GPU each (`LOCAL_WORLD_SIZE = 1`):

1. `k18_p2p_put/exact`: `NUM_CTAS=1` (the upstream grid `n_nodes - 1`), `SIGNAL_TARGET=1`,
   exact integer `int8 [-64, 64]` inputs cast to `float16`.
2. `k18_p2p_put/normal`: `NUM_CTAS=2` (CTA 1 has no iteration of the grid-stride loop),
   `SIGNAL_TARGET=7`, normal `float16` inputs.
3. `k18_p2p_put/negative_single_node`: control; the unmodified kernel launched with
   `LOCAL_WORLD_SIZE=2` treats both GPUs as one node and issues no put, so the remote rows stay zero
   and the remote signal stays 0. It must mismatch the two-node reference on 5/5 repeats.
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
SOURCE_REL = 'bench/tilelang/tutorials/T07/k18_p2p_put_block.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '0b8d51cd007436392bb54c3fc272a9b29e561a9903b14027b46b27d00f2f2bef'
KERNEL = 'p2p_put_block_kernel'
VARIANTS = {'control': 1, 'single_node': 2}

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
        {'class': 'normal', 'seed': 258781, 'low': -64, 'high': 64},
    )
    normal_in = _input_spec(
        'local_data', 'fp16', [2, 16, 64],
        {'class': 'normal', 'seed': 258782},
    )

    def make_test(test_id, variant, local_world_size, num_ctas, signal_target, input_cast, in_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': KERNEL,
                'variant': variant,
                'world_size': 2,
                'local_world_size': local_world_size,
                'm_per_rank': 16,
                'n': 64,
                'num_ctas': num_ctas,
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
            'Refs #2587 (K18, owner list 79 item 3c): protocol-1 distributed batch for the project-written (\u9879\u76ee\u81ea\u5199) TileScale source bench/tilelang/tutorials/T07/k18_p2p_put_block.py, not an upstream TileScale kernel, on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). The two ranks are two logical nodes (LOCAL_WORLD_SIZE=1). Exclusive pair: no.',
            'Pre-run predictions: k18_p2p_put/exact (NUM_CTAS=1, SIGNAL_TARGET=1) -> bit-identical pass (0 ULP, each rank holds both segments, signal_buffer[peer] == 1); k18_p2p_put/normal (NUM_CTAS=2, SIGNAL_TARGET=7) -> bit-identical pass; k18_p2p_put/negative_single_node (LOCAL_WORLD_SIZE=2, no put) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'The relay cites A8 (p2p_native_atomic_supported) for the cross-GPU system-scope T.st on signal_buffer; DL-03 platform evidence and A8 link checks are enforced by judge.py. No Lean proof exists for this source; the proof waits for the #2597 approach.',
        ],
        'tests': [
            make_test('k18_p2p_put/exact', 'control', 1, 1, 1, 'fp16', exact_in),
            make_test('k18_p2p_put/normal', 'control', 1, 2, 7, 'none', normal_in),
            make_test('k18_p2p_put/negative_single_node', 'single_node', 2, 1, 1, 'fp16', exact_in),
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
    if launch.get('kernel') != KERNEL:
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    if launch.get('variant') not in VARIANTS:
        raise ValueError(f"unsupported variant {launch.get('variant')!r}")
    if launch.get('world_size') != ranks or ranks % int(launch['local_world_size']):
        raise ValueError('K18 world_size must equal ranks and be a multiple of local_world_size')
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('K18 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    m_per_rank = int(launch['m_per_rank'])
    n_cols = int(launch['n'])

    if set(inputs.keys()) != {'local_data'} or set(outputs.keys()) != {'ag_buffer', 'signal_buffer', 'topology'}:
        raise ValueError('unexpected inputs/outputs for K18 p2p_put_block')
    if tuple(inputs['local_data'].shape) != (ranks, m_per_rank, n_cols):
        raise ValueError('K18 local_data shape mismatch')
    if tuple(outputs['ag_buffer'].shape) != (ranks * m_per_rank, n_cols):
        raise ValueError('K18 ag_buffer shape mismatch')
    if tuple(outputs['signal_buffer'].shape) != (ranks,):
        raise ValueError('K18 signal_buffer shape mismatch')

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
                mod = _load_source_module(tmp, 'k18_p2p_put_block.py', raw, 'ts_t07_k18')
                try:
                    raw_k = mod.p2p_put_block_kernel(
                        WORLD_SIZE=ranks,
                        LOCAL_WORLD_SIZE=int(launch['local_world_size']),
                        M_PER_RANK=m_per_rank,
                        N=n_cols,
                        NUM_CTAS=int(launch['num_ctas']),
                        SIGNAL_TARGET=int(launch['signal_target']),
                        THREADS=int(launch['threads']),
                        dtype=launch['dtype'],
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError(f'{KERNEL} factory failed') from exc
                kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, KERNEL)

            ag_buffer = tilelang_mod.tensor((ranks * m_per_rank, n_cols), torch.float16, allocator=allocator).zero_()
            signal_buffer = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()

            src = inputs['local_data'][rank].to(torch.float16) if launch['input_cast'] == 'fp16' else inputs['local_data'][rank]
            ag_buffer[rank * m_per_rank : (rank + 1) * m_per_rank, :].copy_(src.contiguous())

            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(ag_buffer, signal_buffer)
            torch.cuda.synchronize()
            dist.barrier(group)

            outputs['ag_buffer'].copy_(ag_buffer)
            outputs['signal_buffer'].copy_(signal_buffer)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, VARIANTS[launch['variant']]], dtype=torch.int32,
                             device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t07-k18-p2p-put-001 batch.json.')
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
