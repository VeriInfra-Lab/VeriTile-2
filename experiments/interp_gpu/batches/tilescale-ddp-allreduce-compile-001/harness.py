"""Batch generator and compile-only harness for `tilescale-ddp-allreduce-compile-001` (#2601, K-N.24).

Compiles the pinned TileScale DDP gradient allreduce kernels from
`bench/nanogpt/allreduce/tilescale/example_multimem_allreduce.py`
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, git blob
`42acdb1167c584848622fe168c0d4acaceb6b6d2`):
- `multimem_allreduce_one_shot_kernel` (lines 48-63; `compile_group`/`initialize` at lines 193-194)
- `multimem_allreduce_two_shot_kernel` (lines 73-91; `compile_group`/`initialize` at lines 197-198)

Exports the generated CUDA source via `kernel.get_kernel_source()` without launching any
device kernel or allocating a multicast buffer. `multimem_allreduce_two_shot_tma_copy_kernel`
(lines 101-125, `compile_group`/`initialize` at lines 203-204) is out of scope.

Outputs of each test:
- `cuda_source` (`uint8[65536]`, sentinel `0xad`): generated CUDA source UTF-8 bytes,
  zero-padded to 65536 bytes.
- `meta` (`int32[8]`, sentinel `0x80000000` / `-2147483648`):
  `[compile_status, source_bytes, truncated_flag, W, N, block_N, threads, expected_grid_x]`.
"""
import argparse
from hashlib import sha1, sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

TILESCALE_COMMIT = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
SOURCE_REL = 'bench/nanogpt/allreduce/tilescale/example_multimem_allreduce.py'
SOURCE_SHA256 = '5b5db69fc13ad18cf5e796164e842e282a42db09636ec29701808141bb763c7a'
SOURCE_BLOB_SHA1 = '42acdb1167c584848622fe168c0d4acaceb6b6d2'
SOURCE_CAPACITY = 65536
SENTINEL_SOURCE = '0xad'
SENTINEL_META = '0x80000000'
SENTINEL_META_INT = -2147483648
THREADS = 256

# (test_id, strategy, kernel_name, W, N, block_N, threads, dtype)
TESTS = (
    ('one_shot/w2_n4096_b512_bf16', 'one_shot', 'multimem_allreduce_one_shot_kernel', 2, 4096, 512, 256, 'bf16'),
    ('one_shot/w2_n4096_b512_fp32', 'one_shot', 'multimem_allreduce_one_shot_kernel', 2, 4096, 512, 256, 'fp32'),
    ('one_shot/w4_n8192_b512_bf16', 'one_shot', 'multimem_allreduce_one_shot_kernel', 4, 8192, 512, 256, 'bf16'),
    ('two_shot/w2_n4096_b512_bf16', 'two_shot', 'multimem_allreduce_two_shot_kernel', 2, 4096, 512, 256, 'bf16'),
    ('two_shot/w2_n4096_b512_fp32', 'two_shot', 'multimem_allreduce_two_shot_kernel', 2, 4096, 512, 256, 'fp32'),
    ('two_shot/w4_n8192_b512_bf16', 'two_shot', 'multimem_allreduce_two_shot_kernel', 4, 8192, 512, 256, 'bf16'),
)

STRATEGY_KERNELS = {
    'one_shot': 'multimem_allreduce_one_shot_kernel',
    'two_shot': 'multimem_allreduce_two_shot_kernel',
}
VALID_DTYPES = ('bf16', 'fp32')


class DDPAllReduceCompileError(Exception):
    """JIT failure; gpurun maps it to status `compile_error`."""


def git_blob_sha1(data):
    return sha1(f'blob {len(data)}\0'.encode('ascii') + data).hexdigest()


def verify_source_file(path=None):
    target = ROOT / SOURCE_REL if path is None else Path(path)
    raw = target.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 {digest} differs from pinned {SOURCE_SHA256}')
    blob = git_blob_sha1(raw)
    if blob != SOURCE_BLOB_SHA1:
        raise ValueError(f'{SOURCE_REL} git blob SHA-1 {blob} differs from pinned {SOURCE_BLOB_SHA1}')
    return raw


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {TILESCALE_COMMIT}')


def expected_grid_x(strategy, W, N, block_N):
    if W <= 0 or N <= 0 or block_N <= 0:
        raise ValueError(f'non-positive geometry: W={W}, N={N}, block_N={block_N}')
    if N % W != 0 or N % block_N != 0 or (N // W) % block_N != 0:
        raise ValueError(f'divisibility precondition failed: W={W}, N={N}, block_N={block_N}')
    if block_N % 512 != 0:
        raise ValueError(f'block_N={block_N} must be a multiple of 512')
    if strategy == 'one_shot':
        return N // block_N
    if strategy == 'two_shot':
        return (N // W) // block_N
    raise ValueError(f'unsupported strategy {strategy!r}')


def request():
    verify_source_file()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'
    tests = []
    for test_id, strategy, kernel_name, W, N, block_N, threads, dtype in TESTS:
        grid_x = expected_grid_x(strategy, W, N, block_N)
        tests.append({
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'launch': {
                'strategy': strategy,
                'kernel': kernel_name,
                'W': W,
                'N': N,
                'block_N': block_N,
                'threads': threads,
                'dtype': dtype,
                'expected_grid_x': grid_x,
                'tilescale_commit': TILESCALE_COMMIT,
                'source_path': SOURCE_REL,
                'source_sha256': SOURCE_SHA256,
                'modules_sha256': mod_sha,
            },
            'inputs': [],
            'outputs': [
                {'name': 'cuda_source', 'dtype': 'uint8', 'shape': [SOURCE_CAPACITY], 'sentinel': SENTINEL_SOURCE},
                {'name': 'meta', 'dtype': 'int32', 'shape': [8], 'sentinel': SENTINEL_META},
            ],
            'reference': {'kind': 'none'},
            'timeout_s': 600,
        })
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'compare',
        'supersedes': None,
        'requires': {
            'sm': 90,
            'gpus': 1,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 1,
        },
        'timeout_s': 1800,
        'notes': [
            'Refs #2601 (K-N.24, TileScale DDP gradient allreduce): compile-only batch for pinned bench/nanogpt/allreduce/tilescale/example_multimem_allreduce.py (tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b, blob 42acdb1167c584848622fe168c0d4acaceb6b6d2). Compiles multimem_allreduce_one_shot_kernel (lines 48-63; compile_group/initialize at lines 193-194) and multimem_allreduce_two_shot_kernel (lines 73-91; compile_group/initialize at lines 197-198) and exports generated CUDA via get_kernel_source() without launching any device kernel.',
            'One H800 (sm_90), env tilescale (71e71457), mode compare with reference.kind=none on every test, shared occupancy, untimed, 1 GiB free memory per GPU. Hardware note: documents/GpuExchangeProtocol.md section 9 describes H800 GPUs (sm_90), NVLink-connected in pairs; PCIe / without NVSwitch comes from bench/nanogpt/allreduce/triton_dist/Proofs/Launch.lean:13.',
            'Fallback note: if TileScale 71e71457 distributed JIT requires an initialized process group even for get_kernel_source(), a superseding two-rank compile batch must switch to mode dist with requires.gpus=2, ranks=2, launcher=tilescale (not mode compare).',
            'Compile-only evidence does not establish runtime execution of OneShotPost (Correct.lean:115-126) or TwoShotPost (Correct.lean:812-823). The execution batch is held pending NVSwitch multicast hardware.',
        ],
        'tests': tests,
    }


def runtime():
    """Import and SHA-256-verify the pinned TileScale 71e71457 Python modules."""
    os.environ.setdefault('TILELANG_USE_DISTRIBUTED', '1')
    pins = json.loads((HERE / 'modules.json').read_text(encoding='utf-8'))
    loaded = (
        importlib.import_module('tilelang'),
        importlib.import_module('tilelang.jit'),
        importlib.import_module('tilelang.distributed'),
        importlib.import_module('tilelang.distributed.allocator'),
        importlib.import_module('tilelang.distributed.bench'),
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
    return modules['tilelang']


def check_launch(launch):
    known = {
        (strategy, kernel_name, W, N, block_N, threads, dtype)
        for _, strategy, kernel_name, W, N, block_N, threads, dtype in TESTS
    }
    key = (
        launch.get('strategy'),
        launch.get('kernel'),
        launch.get('W'),
        launch.get('N'),
        launch.get('block_N'),
        launch.get('threads'),
        launch.get('dtype'),
    )
    if key not in known:
        raise ValueError(f'unknown DDP allreduce compile geometry: {key!r}')
    strategy, kernel_name, W, N, block_N, threads, dtype = key
    if STRATEGY_KERNELS.get(strategy) != kernel_name:
        raise ValueError(f'kernel {kernel_name!r} disagrees with strategy {strategy!r}')
    if threads != THREADS or dtype not in VALID_DTYPES:
        raise ValueError(f'unsupported threads={threads!r} or dtype={dtype!r}')
    grid_x = expected_grid_x(strategy, W, N, block_N)
    if launch.get('expected_grid_x') != grid_x:
        raise ValueError(f'expected_grid_x {launch.get("expected_grid_x")!r} disagrees with {grid_x}')
    if launch.get('tilescale_commit') != TILESCALE_COMMIT:
        raise ValueError('TileScale commit pin mismatch in launch')
    if launch.get('source_path') != SOURCE_REL or launch.get('source_sha256') != SOURCE_SHA256:
        raise ValueError('allreduce source pin mismatch in launch')
    if launch.get('modules_sha256') != sha256((HERE / 'modules.json').read_bytes()).hexdigest():
        raise ValueError('modules.json SHA-256 mismatch in launch')


def load_allreduce_module():
    verify_source_file()
    spec = importlib.util.spec_from_file_location('tilescale_example_multimem_allreduce', ROOT / SOURCE_REL)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not load spec for {SOURCE_REL}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode_source(source):
    """Return `(padded_bytes, source_bytes, truncated_flag)` for `cuda_source` output."""
    raw = source.encode('utf-8')
    source_bytes = len(raw)
    if source_bytes > SOURCE_CAPACITY:
        return raw[:SOURCE_CAPACITY], source_bytes, 1
    return raw + bytes(SOURCE_CAPACITY - source_bytes), source_bytes, 0


def run(inputs, outputs, launch):
    check_launch(launch)
    import torch

    runtime()
    mod = load_allreduce_module()
    strategy = launch['strategy']
    W = int(launch['W'])
    N = int(launch['N'])
    block_N = int(launch['block_N'])
    threads = int(launch['threads'])
    dtype = launch['dtype']
    grid_x = int(launch['expected_grid_x'])
    tl_dtype = mod._TL_DTYPES[dtype]

    try:
        if strategy == 'one_shot':
            kernel = mod.multimem_allreduce_one_shot_kernel(N, block_N, threads, tl_dtype)
        else:
            kernel = mod.multimem_allreduce_two_shot_kernel(N, W, block_N, threads, tl_dtype)
        source = kernel.get_kernel_source()
    except Exception as exc:
        raise DDPAllReduceCompileError(
            f'TileScale 71e71457 failed to compile {strategy} (W={W}, N={N}, block_N={block_N}, dtype={dtype})'
        ) from exc

    if not isinstance(source, str) or not source:
        raise DDPAllReduceCompileError(f'TileScale 71e71457 returned empty kernel source for {strategy}')

    print(source, flush=True)
    payload, source_bytes, truncated_flag = encode_source(source)
    outputs['cuda_source'].copy_(
        torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(outputs['cuda_source'].device)
    )
    outputs['meta'].copy_(
        torch.tensor(
            [0, source_bytes, truncated_flag, W, N, block_N, threads, grid_x],
            dtype=torch.int32,
            device=outputs['meta'].device,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=f'Generate or check batch.json for {HERE.name}.')
    parser.add_argument('--write', action='store_true', help='Write batch.json from request().')
    parser.add_argument('--check', action='store_true', help='Verify batch.json matches request().')
    args = parser.parse_args()
    if not args.write and not args.check:
        parser.error('specify --write and/or --check')
    expected = request()
    path = HERE / 'batch.json'
    if args.write:
        path.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    if args.check:
        from gpurun import run as gpurun_run

        if json.loads(path.read_text(encoding='utf-8')) != expected:
            raise SystemExit(f'{path} does not match request()')
        gpurun_run.load_batch(HERE)
        print(f'{HERE.name}: batch.json matches request() ({len(expected["tests"])} tests).')


if __name__ == '__main__':
    main()
