"""Per-rank harness for protocol-1 GPU batch `ks-gemm-rs-003` (Refs #297, #2391, #2395).

Confirmation batch for the overlapped race candidate observed in `ks-gemm-rs-002`
(#2391) on TileScale 71e71457 `examples/distributed/gemm_reducescatter/`.

Runs:
1. Unchanged upstream overlapped `gemm_rs_op` (`barrier_mode="upstream"`, 20 repeats)
   on the two cases that showed unstable wrong outputs in `#2391`:
   `gemm_rs/overlapped/normal` and `gemm_rs/overlapped/boundary`.
2. The same two cases with the upstream commented-out inter-rank barrier at
   `reduce_scatter_utils.py:329` restored in an isolated temporary copy of
   `reduce_scatter_utils.py` (`barrier_mode="restored"`, 20 repeats).
3. The synchronous two-phase control `gemm_rs/two_phase_control/exact` (5 repeats).

Every installed `tilelang.*` module and both pinned TileScale example files are
verified by SHA-256 (and Git blob SHA-1 for the example files) before launch.
The pinned TileScale checkout is never modified on disk.
"""
import ast
from hashlib import sha1, sha256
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
OVERLAPPED_FILE = 'example_gemm_rs_overlapped.py'
OVERLAPPED_SHA256 = 'bf5776f368fdbd8036b0db33d77d65be3837e012424548d8e3b703a336bd61f5'
OVERLAPPED_BLOB_SHA1 = '0094e2ec0782ee83f08b6e72921c3dfef0ce0cd5'
RS_UTILS_FILE = 'reduce_scatter_utils.py'
RS_UTILS_SHA256 = '48401767f585a448a182cfcb1e7cc1c36f797dda82832ee504413f984bae35dd'
RS_UTILS_BLOB_SHA1 = 'df941fff61b43d21477122b03a323bb5e10ff2aa'

# Exact anchor at pinned `reduce_scatter_utils.py` lines 327-330 (`reduce_scatter_for_each_node`).
# Upstream comments out `# nvshmem_barrier_all_on_stream(stream)` without replacing it;
# in the NVSHMEM-free `tilescale` environment, `stream.synchronize(); dist.barrier(); stream.synchronize()`
# restores the inter-rank barrier on `stream` before `reduction_stream.wait_stream(stream)` and `ring_reduce`.
BARRIER_COMMENT_ANCHOR = (
    '        # ring reduce intra node\n'
    '        rs_buf_cur_node = rs_per_node_buf[M_per_rank * cur_node_id : (cur_node_id + 1) * M_per_rank]\n'
    '        # nvshmem_barrier_all_on_stream(stream)\n'
    '        reduction_stream.wait_stream(stream)\n'
)

BARRIER_RESTORED_BLOCK = (
    '        # ring reduce intra node\n'
    '        rs_buf_cur_node = rs_per_node_buf[M_per_rank * cur_node_id : (cur_node_id + 1) * M_per_rank]\n'
    '        stream.synchronize()\n'
    '        dist.barrier()\n'
    '        stream.synchronize()\n'
    '        reduction_stream.wait_stream(stream)\n'
)

OVERLAPPED_REPEATS = 20
CONTROL_REPEATS = 5

SENTINEL_FP16 = '0x7e01'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**28

EXPECTED_LAUNCH_KEYS = frozenset({
    'kernel', 'mode', 'barrier_mode', 'M', 'N', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K',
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

    def make_test(test_id, mode, barrier_mode, M, N, K, input_cast, inputs, repeats, timeout_s):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'kernel': 'gemm_reducescatter',
                'mode': mode,
                'barrier_mode': barrier_mode,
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
            'repeats': repeats,
            'timeout_s': timeout_s,
        }

    return [
        make_test(
            'gemm_rs/overlapped/normal', 'overlapped', 'upstream',
            256, 512, 128, 'none', [normal_a, normal_b], OVERLAPPED_REPEATS, 1200,
        ),
        make_test(
            'gemm_rs/overlapped/boundary', 'overlapped', 'upstream',
            384, 512, 256, 'fp16', [bound_a, bound_b], OVERLAPPED_REPEATS, 1200,
        ),
        make_test(
            'gemm_rs/overlapped_barrier_restored/normal', 'overlapped', 'restored',
            256, 512, 128, 'none', [normal_a, normal_b], OVERLAPPED_REPEATS, 1200,
        ),
        make_test(
            'gemm_rs/overlapped_barrier_restored/boundary', 'overlapped', 'restored',
            384, 512, 256, 'fp16', [bound_a, bound_b], OVERLAPPED_REPEATS, 1200,
        ),
        make_test(
            'gemm_rs/two_phase_control/exact', 'two_phase', 'upstream',
            256, 512, 128, 'fp16', [exact_a, exact_b], CONTROL_REPEATS, 300,
        ),
    ]


def request():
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
        },
        'timeout_s': 3600,
        'notes': [
            'Refs #297, #2391, #2395 (K-S.8 confirmation batch for the #1709 overlapped race candidate observed in ks-gemm-rs-002 / #2391): protocol-1 distributed batch at tile-ai/tilescale@71e71457 on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale, launcher=tilescale).',
            'Reruns gemm_rs/overlapped/normal and gemm_rs/overlapped/boundary unchanged (barrier_mode="upstream", 20 fresh repeats each) using byte-identical inputs to ks-gemm-rs-002, alongside the same two cases with the commented-out inter-rank barrier at reduce_scatter_utils.py:329 restored in a temporary copy (barrier_mode="restored", 20 fresh repeats each), plus gemm_rs/two_phase_control/exact (5 repeats) as the control.',
            'Upstream reduce_scatter_utils.py:329 comments out `# nvshmem_barrier_all_on_stream(stream)` before `reduction_stream.wait_stream(stream)` and `ring_reduce` in the NVSHMEM-free tilescale environment. Restoring the inter-rank barrier replaces only line 329 in a temporary copy with `stream.synchronize(); dist.barrier(); stream.synchronize()`, preserving GEMM/scatter overlap while enforcing inter-rank completion of peer scatter copies before `ring_reduce` without modifying the pinned checkout.',
            'Expected outcome: gemm_rs/two_phase_control/exact passes bit-for-bit on all 5 repeats; gemm_rs/overlapped_barrier_restored/boundary passes bit-for-bit on all 20 repeats and gemm_rs/overlapped_barrier_restored/normal passes the protocol FP16 gate with zero flakiness on all 20 repeats. If upstream overlapped entries show failures while both barrier-restored entries and the control have zero failures, judge.py classifies the candidate as confirmed; zero failures in both upstream and restored classifies it as withdrawn; any other outcome is inconclusive.',
            'All judging happens on the development side via experiments/interp_gpu/batches/ks-gemm-rs-003/judge.py.',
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


def restore_inter_rank_barrier(source_text):
    """Return a patched copy of pinned `reduce_scatter_utils.py` with line 329's barrier restored."""
    count = source_text.count(BARRIER_COMMENT_ANCHOR)
    if count != 1:
        raise ValueError(
            f'expected exactly 1 inter-rank barrier anchor in {RS_UTILS_FILE}, found {count}'
        )
    patched = source_text.replace(BARRIER_COMMENT_ANCHOR, BARRIER_RESTORED_BLOCK, 1)
    ast.parse(patched, filename=RS_UTILS_FILE)
    return patched


def write_restored_rs_utils(source_path, scratch_dir):
    """Write the barrier-restored copy of `reduce_scatter_utils.py` into `scratch_dir`."""
    source_text = Path(source_path).read_text(encoding='utf-8')
    patched = restore_inter_rank_barrier(source_text)
    dest = Path(scratch_dir) / RS_UTILS_FILE
    dest.write_text(patched, encoding='utf-8')
    return dest


def _load_file_module(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def runtime(barrier_mode='upstream', scratch_dir=None):
    if barrier_mode not in ('upstream', 'restored'):
        raise ValueError(f'unsupported barrier_mode {barrier_mode!r}')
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
    if barrier_mode == 'restored':
        if scratch_dir is None:
            raise ValueError('scratch_dir is required when barrier_mode == "restored"')
        rs_utils_load_path = write_restored_rs_utils(rs_utils_path, scratch_dir)
    else:
        rs_utils_load_path = rs_utils_path

    # Load `reduce_scatter_utils` into `sys.modules` first so `example_gemm_rs_overlapped.py`'s
    # top-level `from reduce_scatter_utils import ...` binds to the active (upstream or restored) module.
    rs_utils = _load_file_module('reduce_scatter_utils', rs_utils_load_path)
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
        raise ValueError(f'ks-gemm-rs-003 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-gemm-rs-003 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['kernel'] != 'gemm_reducescatter' or launch['mode'] not in ('overlapped', 'two_phase'):
        raise ValueError(f"unsupported kernel/mode: {launch['kernel']!r}/{launch['mode']!r}")
    if launch['barrier_mode'] not in ('upstream', 'restored'):
        raise ValueError(f"unsupported barrier_mode: {launch['barrier_mode']!r}")
    if launch['mode'] == 'two_phase' and launch['barrier_mode'] != 'upstream':
        raise ValueError('two_phase control requires barrier_mode == "upstream"')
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

    mode = launch['mode']
    barrier_mode = launch['barrier_mode']

    # Keep the temporary patched `reduce_scatter_utils.py` alive across JIT compilation and execution.
    with tempfile.TemporaryDirectory(prefix='ks-gemm-rs-003-') as scratch_dir:
        tilelang_mod, host, topology, overlapped, rs_utils = runtime(
            barrier_mode=barrier_mode, scratch_dir=scratch_dir
        )
        actual, world, group = host.init_dist(rank, ranks)
        try:
            if (actual, world) != (rank, ranks):
                raise ValueError('unexpected local distributed topology')
            M, N, K = launch['M'], launch['N'], launch['K']
            M_per_rank = M // ranks
            K_per_rank = K // ranks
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
                mode_code = 2 if mode == 'two_phase' else (3 if barrier_mode == 'restored' else 1)
                outputs['topology'].copy_(
                    torch.tensor([rank, ranks, fullmesh, mode_code], dtype=torch.int32, device=outputs['topology'].device)
                )
                torch.cuda.synchronize()
                dist.barrier(group)
            finally:
                allocator.close()
        finally:
            dist.destroy_process_group()
