"""Per-rank harness for protocol-1 GPU batch `ks-gemm-rs-002` (Refs #297, #2362, K-S.8).

Supersedes `ks-gemm-rs-001` (#2351) with corrected TileScale 71e71457 module
SHA-256 digests in `modules.json`.

Runs the pinned TileScale 71e71457 `examples/distributed/gemm_reducescatter/`
overlapped GEMM + reduce-scatter path (`example_gemm_rs_overlapped.py` +
`reduce_scatter_utils.py`) on two local SM90 GPUs, plus a synchronous two-phase
control matching the `#2290` K-S.5 model on identical inputs.

Every installed `tilelang.*` module and both pinned TileScale example files are
verified by SHA-256 (and Git blob SHA-1 for the example files) before launch.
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
OVERLAPPED_FILE = 'example_gemm_rs_overlapped.py'
OVERLAPPED_SHA256 = 'bf5776f368fdbd8036b0db33d77d65be3837e012424548d8e3b703a336bd61f5'
OVERLAPPED_BLOB_SHA1 = '0094e2ec0782ee83f08b6e72921c3dfef0ce0cd5'
RS_UTILS_FILE = 'reduce_scatter_utils.py'
RS_UTILS_SHA256 = '48401767f585a448a182cfcb1e7cc1c36f797dda82832ee504413f984bae35dd'
RS_UTILS_BLOB_SHA1 = 'df941fff61b43d21477122b03a323bb5e10ff2aa'

SENTINEL_FP16 = '0x7e01'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**28

EXPECTED_LAUNCH_KEYS = frozenset({
    'kernel', 'mode', 'M', 'N', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K',
    'threads', 'input_cast', 'tilescale', 'modules_sha256',
})


class KSGemmRSCompileError(Exception):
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
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    exact_a = _input_spec('A', 'int8', [2, 256, 64], {'class': 'normal', 'seed': 29711, 'low': -2, 'high': 2})
    exact_b = _input_spec('B', 'int8', [2, 64, 512], {'class': 'normal', 'seed': 29712, 'low': -2, 'high': 2})
    normal_a = _input_spec('A', 'fp16', [2, 256, 64], {'class': 'normal', 'seed': 29721})
    normal_b = _input_spec('B', 'fp16', [2, 64, 512], {'class': 'normal', 'seed': 29722})
    bound_a = _input_spec('A', 'int8', [2, 384, 128], {'class': 'boundary', 'seed': 29731, 'low': -1, 'high': 1})
    bound_b = _input_spec('B', 'int8', [2, 128, 512], {'class': 'boundary', 'seed': 29732, 'low': -1, 'high': 1})

    def make_test(test_id, mode, M, N, K, input_cast, inputs):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'kernel': 'gemm_reducescatter',
                'mode': mode,
                'M': M,
                'N': N,
                'K': K,
                'BLOCK_M': 128,
                'BLOCK_N': 256,
                'BLOCK_K': 64,
                'threads': 256,
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'modules_sha256': mod_sha,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'fp16', 'shape': [M // 2, N], 'sentinel': SENTINEL_FP16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }

    return [
        make_test('gemm_rs/overlapped/exact', 'overlapped', 256, 512, 128, 'fp16', [exact_a, exact_b]),
        make_test('gemm_rs/overlapped/normal', 'overlapped', 256, 512, 128, 'none', [normal_a, normal_b]),
        make_test('gemm_rs/overlapped/boundary', 'overlapped', 384, 512, 256, 'fp16', [bound_a, bound_b]),
        make_test('gemm_rs/two_phase_control/exact', 'two_phase', 256, 512, 128, 'fp16', [exact_a, exact_b]),
    ]


def request():
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': 'ks-gemm-rs-001',
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
        },
        'timeout_s': 1200,
        'notes': [
            'Refs #297, #2362 (K-S.8, superseding ks-gemm-rs-001 / #2351 with corrected TileScale 71e71457 module pins): protocol-1 distributed batch for TileScale gemm_reducescatter (K-S.4 #293, K-S.5 #294 / PR #2290) at tile-ai/tilescale@71e71457 on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale, launcher=tilescale, 5 fresh repeats per test).',
            'Runs the pinned upstream example_gemm_rs_overlapped.py + reduce_scatter_utils.py (T4+T6) from the editable TileScale checkout beside tilelang.__file__, pinned by exact SHA-256 and Git blob SHA-1 plus modules.json. T5 example_gemm_rs_specialized.py asserts world_size == 8 (line 177) and cannot run unchanged on a two-GPU pair.',
            'gemm_rs/overlapped/exact (M=256, N=512, K=128) and gemm_rs/overlapped/boundary (M=384, N=512, K=256, straddling tile 1 with segment_start < segment_end) use small integer inputs cast to FP16 so every product and reduced sum is exactly representable in FP16 with zero rounding. gemm_rs/overlapped/exact and gemm_rs/overlapped/normal share byte-identical inputs (seeds 29711/29712 and 29721/29722) with ks-xfe-gemm-rs-t08-001 for cross-front-end comparison against Triton-distributed T08.',
            'Predicted verdict: gemm_rs/two_phase_control/exact (synchronous GEMM -> barrier -> scatter -> barrier -> T6 cyclic ring_reduce matching #2290) is expected to pass bit-for-bit across all 5 repeats. gemm_rs/overlapped/{exact,normal,boundary} are observational: upstream reduce_scatter_utils.py:329 comments out the inter-rank barrier before ring_reduce and T4 uses GPU-scope release-only counter increments, so stale or flaky outputs may occur; matching repeats do not prove race freedom.',
            'All judging (standalone and paired against completed ks-xfe-gemm-rs-t08-001 / #2354 via --t08-bundle) happens on the development side via experiments/interp_gpu/batches/ks-gemm-rs-002/judge.py.',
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
        raise ValueError(f'{label} not found at {path}; editable TileScale {TILESCALE_PIN} checkout required')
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


def runtime():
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

    tilelang_mod = modules['tilelang']
    checkout = Path(tilelang_mod.__file__).resolve().parents[1]
    ex_dir = checkout / 'examples/distributed/gemm_reducescatter'
    rs_utils_path = verify_pinned_source(
        ex_dir / RS_UTILS_FILE, RS_UTILS_SHA256, RS_UTILS_BLOB_SHA1, RS_UTILS_FILE
    )
    overlapped_path = verify_pinned_source(
        ex_dir / OVERLAPPED_FILE, OVERLAPPED_SHA256, OVERLAPPED_BLOB_SHA1, OVERLAPPED_FILE
    )
    rs_utils = _load_file_module('reduce_scatter_utils', rs_utils_path)
    overlapped = _load_file_module('ks_gemm_rs_overlapped', overlapped_path)
    return (
        tilelang_mod,
        modules['tilelang.distributed.host'],
        modules['tilelang.distributed.topology'],
        overlapped,
        rs_utils,
    )


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'ks-gemm-rs-002 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-gemm-rs-002 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['kernel'] != 'gemm_reducescatter' or launch['mode'] not in ('overlapped', 'two_phase'):
        raise ValueError(f"unsupported kernel/mode: {launch['kernel']!r}/{launch['mode']!r}")
    if launch['tilescale'] != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch['modules_sha256'] != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')
    M, N, K = launch['M'], launch['N'], launch['K']
    if M % ranks != 0 or K % ranks != 0:
        raise ValueError(f'M={M} and K={K} must be divisible by ranks={ranks}')
    if set(inputs.keys()) != {'A', 'B'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected input or output tensor names')
    if tuple(inputs['A'].shape) != (ranks, M, K // ranks) or tuple(inputs['B'].shape) != (ranks, K // ranks, N):
        raise ValueError('input tensor shapes disagree with launch dimensions')
    if tuple(outputs['output'].shape) != (M // ranks, N) or tuple(outputs['topology'].shape) != (4,):
        raise ValueError('output tensor shapes disagree with launch dimensions')


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology, overlapped, rs_utils = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        M, N, K = launch['M'], launch['N'], launch['K']
        M_per_rank = M // ranks
        K_per_rank = K // ranks
        mode = launch['mode']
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
                gemm_func = overlapped.gemm_kernel(
                    M, N, K, ranks,
                    launch['BLOCK_M'], launch['BLOCK_N'], launch['BLOCK_K'],
                    launch['threads'], False,
                )
                gemm_func.initialize(allocator=allocator)
            except Exception as exc:
                raise KSGemmRSCompileError('gemm_kernel compilation or initialization failed') from exc

            A = tilelang_mod.tensor((M, K_per_rank), torch.float16, allocator=allocator)
            B = tilelang_mod.tensor((K_per_rank, N), torch.float16, allocator=allocator)
            C = tilelang_mod.tensor((M, N), torch.float16, allocator=allocator).zero_()
            out_buf = tilelang_mod.tensor((M_per_rank, N), torch.float16, allocator=allocator)

            src_a = inputs['A'][rank].to(torch.float16) if launch['input_cast'] == 'fp16' else inputs['A'][rank]
            src_b = inputs['B'][rank].to(torch.float16) if launch['input_cast'] == 'fp16' else inputs['B'][rank]
            A.copy_(src_a)
            B.copy_(src_b)
            out_buf.copy_(outputs['output'])

            ctx = rs_utils.create_reduce_scater_2d_ctx(
                M, N, rank, ranks, ranks, torch.float16, allocator,
                overlap_with_gemm=(mode == 'overlapped'), num_reduction_sms=15,
            )
            ctx.reset_barriers()
            torch.cuda.synchronize()
            dist.barrier(group)

            if mode == 'overlapped':
                gemm_stream = torch.cuda.Stream()
                rs_stream = torch.cuda.Stream(priority=-1)
                result = overlapped.gemm_rs_op(A, B, C, out_buf, ctx, gemm_func, gemm_stream, rs_stream, rank)
            else:
                gemm_func(A, B, ctx.scatter_signal_bufs[rank], ctx.counter_bufs[rank], C)
                torch.cuda.synchronize()
                dist.barrier(group)
                scatter_bufs, scatter_sig = ctx.get_scatter_bufs_and_signal_for_each_node(C, 0)
                rs_utils.intra_node_scatter(C, scatter_bufs, scatter_sig, rank, overlap_with_gemm=False)
                torch.cuda.synchronize()
                dist.barrier(group)
                result = rs_utils.ring_reduce(scatter_bufs[rank], out_buf, rank, ranks, num_sms=-1)

            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['output'].copy_(result)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            mode_code = 1 if mode == 'overlapped' else 2
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, mode_code], dtype=torch.int32, device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()
