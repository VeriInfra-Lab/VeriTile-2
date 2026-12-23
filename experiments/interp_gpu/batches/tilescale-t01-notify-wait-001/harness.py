"""Per-rank harness for protocol-1 GPU batch `tilescale-t01-notify-wait-001` (Refs #2587, K1).

Exercises the landed project-authored TileScale port of Tutorial 01:
`bench/tilelang/tutorials/T01/notify_wait.py` (`producer_consumer_kernel`) on one
H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5` fresh launches per test):

1. `notify_wait/exact_wrap`: `NUM_INPUTS=64, QUEUE_SIZE=16, BLOCK_SIZE=128` (4 full
   ring wrap-arounds), exact integer `int8 [-64, 64]` inputs cast to `float32`.
2. `notify_wait/normal_wrap`: `NUM_INPUTS=48, QUEUE_SIZE=16, BLOCK_SIZE=128` (3 full
   ring wrap-arounds), normal `float32` inputs; bit-exact copy semantics.
3. `notify_wait/negative_shifted_input`: deterministic negative control running the
   unmodified kernel with `input_buf` row-rotated by +1 (`torch.roll(..., shifts=1, dims=0)`),
   expected to produce a deterministic mismatch against the unshifted reference on 5/5 repeats.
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
SOURCE_REL = 'bench/tilelang/tutorials/T01/notify_wait.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '05077ccbd79d6d12c911e323d99713ea3e6c646a9cfaf4386c4bd6efbd4cd64d'

SENTINEL_FP32 = '0x7fc00001'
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
        'inputs', 'int8', [2, 64, 128],
        {'class': 'normal', 'seed': 258711, 'low': -64, 'high': 64},
    )
    normal_in = _input_spec(
        'inputs', 'fp32', [2, 48, 128],
        {'class': 'normal', 'seed': 258712},
    )

    def make_test(test_id, variant, num_inputs, queue_size, input_cast, in_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'producer_consumer_kernel',
                'variant': variant,
                'num_inputs': num_inputs,
                'queue_size': queue_size,
                'block_size': 128,
                'num_producer_sms': 4,
                'num_consumer_sms': 4,
                'threads': 128,
                'dtype': 'float32',
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [in_spec],
            'outputs': [
                {'name': 'output', 'dtype': 'fp32', 'shape': [num_inputs, 128], 'sentinel': SENTINEL_FP32},
                {'name': 'signal', 'dtype': 'int32', 'shape': [queue_size], 'sentinel': SENTINEL_INT32},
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
            'Refs #2587 (K1, TileScale port of Tutorial 01): protocol-1 distributed batch for project-authored bench/tilelang/tutorials/T01/notify_wait.py on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). Exclusive pair: no.',
            'Pre-run predictions: notify_wait/exact_wrap (64 inputs, 16-slot ring, 4 wrap-arounds) -> bit-identical pass (0 ULP, signal_buf == 8); notify_wait/normal_wrap (48 inputs, 3 wrap-arounds) -> bit-identical pass (0 ULP, signal_buf == 6); notify_wait/negative_shifted_input (unmodified kernel with input rows rotated by +1) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'TileScale T01 cites A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st / T.wait_eq on signal_buf; DL-03 platform evidence and A8 link checks are enforced by judge.py.',
        ],
        'tests': [
            make_test('notify_wait/exact_wrap', 'control', 64, 16, 'fp32', exact_in),
            make_test('notify_wait/normal_wrap', 'control', 48, 16, 'none', normal_in),
            make_test('notify_wait/negative_shifted_input', 'shifted_input', 64, 16, 'fp32', exact_in),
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
    if launch.get('kernel') != 'producer_consumer_kernel':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    if launch.get('variant') not in ('control', 'shifted_input'):
        raise ValueError(f"unsupported variant {launch.get('variant')!r}")
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('T01 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    num_inputs = int(launch['num_inputs'])
    queue_size = int(launch['queue_size'])
    block_size = int(launch['block_size'])
    num_prod = int(launch['num_producer_sms'])
    num_cons = int(launch['num_consumer_sms'])
    threads = int(launch['threads'])
    dtype = launch['dtype']
    variant = launch['variant']

    if set(inputs.keys()) != {'inputs'} or set(outputs.keys()) != {'output', 'signal', 'topology'}:
        raise ValueError('unexpected inputs/outputs for T01 notify_wait')
    if tuple(inputs['inputs'].shape) != (ranks, num_inputs, block_size):
        raise ValueError('T01 inputs shape mismatch')
    if tuple(outputs['output'].shape) != (num_inputs, block_size):
        raise ValueError('T01 output shape mismatch')
    if tuple(outputs['signal'].shape) != (queue_size,):
        raise ValueError('T01 signal shape mismatch')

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
                mod = _load_source_module(tmp, 'notify_wait.py', raw, 'ts_t01_notify_wait')
                try:
                    raw_k = mod.producer_consumer_kernel(
                        NUM_INPUTS=num_inputs,
                        QUEUE_SIZE=queue_size,
                        BLOCK_SIZE=block_size,
                        NUM_PRODUCER_SMS=num_prod,
                        NUM_CONSUMER_SMS=num_cons,
                        THREADS=threads,
                        dtype=dtype,
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError('producer_consumer_kernel factory failed') from exc
                kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, 'producer_consumer_kernel')

            # Symmetric heap allocations in identical order across both ranks.
            input_buf = tilelang_mod.tensor((num_inputs, block_size), torch.float32, allocator=allocator).zero_()
            output_buf = tilelang_mod.tensor((num_inputs, block_size), torch.float32, allocator=allocator).zero_()
            queue_buf = tilelang_mod.tensor((queue_size, block_size), torch.float32, allocator=allocator).zero_()
            signal_buf = tilelang_mod.tensor((queue_size,), torch.int32, allocator=allocator).zero_()

            src = inputs['inputs'][rank].to(torch.float32) if launch['input_cast'] == 'fp32' else inputs['inputs'][rank]
            if variant == 'shifted_input':
                src = torch.roll(src, shifts=1, dims=0)
            input_buf.copy_(src.contiguous())

            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(input_buf, output_buf, queue_buf, signal_buf)
            torch.cuda.synchronize()
            dist.barrier(group)

            outputs['output'].copy_(output_buf)
            outputs['signal'].copy_(signal_buf)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            variant_code = {'control': 1, 'shifted_input': 2}[variant]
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
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t01-notify-wait-001 batch.json.')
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
