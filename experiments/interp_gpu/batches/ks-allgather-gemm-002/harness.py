"""Per-rank harness for protocol-1 GPU batch `ks-allgather-gemm-002` (Refs #297, #2362, K-S.8).

Supersedes `ks-allgather-gemm-001` (#2352) with corrected TileScale 71e71457
module SHA-256 digests in `modules.json`.

Runs the landed TileScale 71e71457 `bench/tilelang/overlap/allgather_gemm/`
overlapped allgather-GEMM kernels on two local SM90 GPUs:
- `example_allgather_gemm_overlapped_fixed.py` (`#291` / PR `#2298`, repairing
  O1 device pull producer + sys/release signal, O3 straddling-tile wait loop,
  and O4 persistent `tile_id < total_tiles` bounds guard), and
- `example_allgather_gemm_overlapped.py` (verbatim upstream `71e71457`) as
  observational controls on identical aligned (`exact`) and straddling
  (`boundary`, non-persistent) inputs.

Every installed `tilelang.*` module in `modules.json` and both pinned Python
sources are verified by SHA-256 (and Git blob SHA-1 for the benchmark files)
before launch.
"""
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
from interp import gen_inputs

TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
AG_DIR = ROOT / 'bench/tilelang/overlap/allgather_gemm'
ORIG_FILE = 'example_allgather_gemm_overlapped.py'
ORIG_SHA256 = '2e72d00e5359bc52ffef8c787f9b619406113425594b0ca74933011653df7b78'
ORIG_BLOB_SHA1 = 'dadb503cef265446165c0316b375610517786efe'
FIXED_FILE = 'example_allgather_gemm_overlapped_fixed.py'
FIXED_SHA256 = '3eb9dfe0342ad77479b75c5f7b19eca7115aab233a7044fb91b4fff92f2a70f5'
FIXED_BLOB_SHA1 = '6f75e93cc31a9f4984ad3315f4fb354d6a060b62'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**28

EXPECTED_LAUNCH_KEYS = frozenset({
    'kernel', 'variant', 'persistent', 'M', 'N', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K',
    'threads', 'group_size_m', 'input_cast', 'tilescale', 'modules_sha256',
})


class KSAllGatherGemmCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def _input_spec(name, dtype, shape, gen):
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {
        'name': name,
        'dtype': dtype,
        'shape': list(shape),
        'gen': dict(gen),
        'sha256': tensor.sha256(),
    }


def _cases():
    verify_pinned_source(AG_DIR / ORIG_FILE, ORIG_SHA256, ORIG_BLOB_SHA1, ORIG_FILE)
    verify_pinned_source(AG_DIR / FIXED_FILE, FIXED_SHA256, FIXED_BLOB_SHA1, FIXED_FILE)
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()

    exact_a = _input_spec('A', 'int8', [2, 128, 128], {'class': 'normal', 'seed': 29771, 'low': -1, 'high': 1})
    exact_b = _input_spec('B', 'int8', [2, 128, 256], {'class': 'normal', 'seed': 29772, 'low': -1, 'high': 1})
    normal_a = _input_spec('A', 'bf16', [2, 128, 128], {'class': 'normal', 'seed': 29781})
    normal_b = _input_spec('B', 'bf16', [2, 128, 256], {'class': 'normal', 'seed': 29782})
    bound_a = _input_spec('A', 'int8', [2, 192, 128], {'class': 'boundary', 'seed': 29791, 'low': -1, 'high': 1})
    bound_b = _input_spec('B', 'int8', [2, 128, 256], {'class': 'boundary', 'seed': 29792, 'low': -1, 'high': 1})

    def make_test(test_id, variant, persistent, M, N, K, input_cast, inputs):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'kernel': 'allgather_gemm',
                'variant': variant,
                'persistent': persistent,
                'M': M,
                'N': N,
                'K': K,
                'BLOCK_M': 128,
                'BLOCK_N': 256,
                'BLOCK_K': 64,
                'threads': 256,
                'group_size_m': 8,
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'modules_sha256': mod_sha,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [M, N // 2], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }

    return [
        make_test('ag_gemm/fixed/exact', 'fixed', False, 256, 512, 128, 'bf16', [exact_a, exact_b]),
        make_test('ag_gemm/fixed/normal', 'fixed', False, 256, 512, 128, 'none', [normal_a, normal_b]),
        make_test('ag_gemm/fixed/boundary', 'fixed', True, 384, 512, 128, 'bf16', [bound_a, bound_b]),
        make_test('ag_gemm/original/exact', 'original', False, 256, 512, 128, 'bf16', [exact_a, exact_b]),
        make_test('ag_gemm/original/boundary', 'original', False, 384, 512, 128, 'bf16', [bound_a, bound_b]),
    ]


def request():
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': 'ks-allgather-gemm-001',
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
        },
        'timeout_s': 1500,
        'notes': [
            'Refs #297, #2362 (K-S.8, superseding ks-allgather-gemm-001 / #2352 with corrected TileScale 71e71457 module pins): protocol-1 distributed batch for TileScale allgather_gemm (K-S.2 #291 / PR #2298) at tile-ai/tilescale@71e71457 on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale, launcher=tilescale, 5 fresh repeats per test).',
            'Runs the pinned repo sources bench/tilelang/overlap/allgather_gemm/example_allgather_gemm_overlapped_fixed.py (repaired O1/O3/O4) and example_allgather_gemm_overlapped.py (verbatim upstream 71e71457), verified by exact SHA-256 and Git blob SHA-1 plus all 16 tilelang.* modules in modules.json. Out-of-proof-table example_allgather_gemm_specialized.py is excluded per PrimitiveSources.md section 9 item 9.',
            'ag_gemm/fixed/exact (M=256, N=512, K=128) and ag_gemm/fixed/boundary (M=384, N=512, K=128, persistent=True, M_per_rank=192 with straddling tile pid_m=1 and total_tiles=3 < sm_num) use int8 inputs in [-1, 1] cast to bf16 so every K=128 dot product lies in [-128, 128] and is exactly representable in BF16 with zero rounding. ag_gemm/fixed/exact and ag_gemm/fixed/normal share byte-identical inputs (seeds 29771/29772 and 29781/29782) with ks-xfe-ag-gemm-t07-001 for cross-front-end comparison against Triton-distributed T07.',
            'Predicted verdict: ag_gemm/fixed/{exact,boundary} are expected to pass bit-for-bit across all 5 repeats, and ag_gemm/fixed/normal is expected to pass within the protocol BF16 gate |gpu - ref| <= 1e-2 + 1e-2 * |ref|. ag_gemm/original/exact is an observational control for O1 (a W6 model counterexample under cuStreamWriteValue32, not a claimed hardware bug per #291 REPORT.md) and is expected to match on hardware; ag_gemm/original/boundary (non-persistent, avoiding O4 zero-divisor in idle CTAs) is an observational control for O3 (rank 0 tile pid_m=1 skips T.wait_eq(signal_buffer[1], 1)), where stale or flaky outputs may occur and passing repeats do not establish race freedom.',
            'All judging happens on the development side via experiments/interp_gpu/batches/ks-allgather-gemm-002/judge.py (standalone and paired against completed ks-xfe-ag-gemm-t07-001 / #2359 via --t07-bundle).',
        ],
        'tests': _cases(),
    }


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {TILESCALE_PIN}')


def verify_pinned_source(path, expected_sha256, expected_blob_sha1, label):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{label} not found at {path}')
    data = path.read_bytes()
    actual_sha256 = sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}')
    blob = sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    if blob != expected_blob_sha1:
        raise ValueError(f'{label} Git blob SHA-1 mismatch: expected {expected_blob_sha1}, got {blob}')
    return path


def _load_file_module(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def runtime(variant):
    pins = json.loads((HERE / 'modules.json').read_text())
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
    modules = {module.__name__: module for module in loaded}
    if modules.keys() != pins.keys():
        raise ValueError('TileScale module inventory drift')
    for name, module in modules.items():
        verify_pinned_module(module, pins[name], name)

    orig_path = verify_pinned_source(AG_DIR / ORIG_FILE, ORIG_SHA256, ORIG_BLOB_SHA1, ORIG_FILE)
    fixed_path = verify_pinned_source(AG_DIR / FIXED_FILE, FIXED_SHA256, FIXED_BLOB_SHA1, FIXED_FILE)
    if variant == 'fixed':
        target_mod = _load_file_module('ks_ag_gemm_overlapped_fixed', fixed_path)
    elif variant == 'original':
        target_mod = _load_file_module('ks_ag_gemm_overlapped_orig', orig_path)
    else:
        raise ValueError(f'unsupported variant: {variant!r}')

    return (
        modules['tilelang'],
        modules['tilelang.distributed.host'],
        modules['tilelang.distributed.topology'],
        target_mod,
    )


def _variant_code(variant, persistent):
    if variant == 'fixed':
        return 2 if persistent else 1
    if variant == 'original':
        return 3
    raise ValueError(f'unsupported variant: {variant!r}')


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'ks-allgather-gemm-002 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-allgather-gemm-002 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['kernel'] != 'allgather_gemm' or launch['variant'] not in ('fixed', 'original'):
        raise ValueError(f"unsupported kernel/variant: {launch['kernel']!r}/{launch['variant']!r}")
    if not isinstance(launch['persistent'], bool):
        raise ValueError('launch persistent flag must be bool')
    if launch['variant'] == 'original' and launch['persistent']:
        raise ValueError('original persistent path has O4 zero-divisor in idle CTAs and is excluded')
    if launch['input_cast'] not in ('bf16', 'none'):
        raise ValueError(f"unsupported input_cast: {launch['input_cast']!r}")
    if launch['tilescale'] != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch['modules_sha256'] != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')
    M, N, K = launch['M'], launch['N'], launch['K']
    if M % ranks != 0 or N % ranks != 0:
        raise ValueError(f'M={M} and N={N} must be divisible by ranks={ranks}')
    if set(inputs.keys()) != {'A', 'B'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected input or output tensor names')
    if tuple(inputs['A'].shape) != (ranks, M // ranks, K) or tuple(inputs['B'].shape) != (ranks, K, N // ranks):
        raise ValueError('input tensor shapes disagree with launch dimensions')
    if tuple(outputs['output'].shape) != (M, N // ranks) or tuple(outputs['topology'].shape) != (4,):
        raise ValueError('output tensor shapes disagree with launch dimensions')


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    import torch
    import torch.distributed as dist

    variant = launch['variant']
    persistent = launch['persistent']
    tilelang_mod, host, topology, target_mod = runtime(variant)
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        M, N, K = launch['M'], launch['N'], launch['K']
        M_per_rank = M // ranks
        N_per_rank = N // ranks
        allocator = tilelang_mod.get_allocator(
            size=ALLOCATOR_BYTES,
            device='cuda',
            is_distributed=True,
            local_rank=rank,
            num_local_ranks=ranks,
            group=group,
        )
        try:
            try:
                reset_signal_func = target_mod.reset_signal_kernel(num_local_ranks=ranks, threads=32)
                gemm_func = target_mod.gemm_kernel(
                    M, N, K, ranks,
                    launch['BLOCK_M'], launch['BLOCK_N'], launch['BLOCK_K'],
                    launch['threads'], launch['group_size_m'], persistent,
                )
                if variant == 'fixed':
                    producer_func = target_mod.allgather_pull_producer_kernel(M, K, ranks, launch['threads'])
                    producer_func.initialize(allocator=allocator)
                else:
                    producer_func = None
                gemm_func.initialize(allocator=allocator)
                reset_signal_func.initialize(allocator=allocator)
            except Exception as exc:
                raise KSAllGatherGemmCompileError('allgather_gemm kernel compilation or initialization failed') from exc

            B = tilelang_mod.tensor((K, N_per_rank), torch.bfloat16, allocator=allocator)
            C = tilelang_mod.tensor((M, N_per_rank), torch.bfloat16, allocator=allocator)
            ag_buffer = tilelang_mod.tensor((M, K), torch.bfloat16, allocator=allocator, return_peers=True)
            signal_buffer = tilelang_mod.tensor((ranks,), torch.uint32, allocator=allocator, return_peers=True)

            src_a = inputs['A'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['A'][rank]
            src_b = inputs['B'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['B'][rank]
            ag_buffer[rank].zero_()
            A = ag_buffer[rank][M_per_rank * rank : M_per_rank * (rank + 1), :]
            A.copy_(src_a)
            B.copy_(src_b)
            C.copy_(outputs['output'])
            reset_signal_func(signal_buffer[rank])

            gemm_stream = torch.cuda.current_stream()
            ag_stream = torch.cuda.Stream(priority=-1)
            signal_target = 1

            torch.cuda.synchronize()
            dist.barrier(group)

            if variant == 'fixed':
                result = target_mod.ag_gemm_op(
                    A, B, C, ag_buffer, signal_buffer, M_per_rank, N, signal_target,
                    rank, ranks, reset_signal_func, producer_func, gemm_func, gemm_stream, ag_stream,
                )
            else:
                result = target_mod.ag_gemm_op(
                    A, B, C, ag_buffer, signal_buffer, M_per_rank, N, signal_target,
                    rank, ranks, reset_signal_func, gemm_func, gemm_stream, ag_stream,
                )

            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['output'].copy_(result)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            code = _variant_code(variant, persistent)
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, code], dtype=torch.int32, device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()
