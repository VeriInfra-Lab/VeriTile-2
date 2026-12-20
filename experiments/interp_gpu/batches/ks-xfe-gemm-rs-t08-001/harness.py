"""Per-rank harness for protocol-1 GPU batch `ks-xfe-gemm-rs-t08-001` (Refs #297, K-S.8).

Triton-distributed counterpart for the K-S.6 / K-S.8 cross-front-end pair
comparing Triton-distributed T08 (`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py`
+ `reduce_scatter_mesh_fixed.py`) against TileScale `gemm_reducescatter`
(`ks-gemm-rs-001`) on byte-identical FP16 inputs `(A, B)`:
- `xfe_t08/exact`: `M=256, N=512, K=128`, `int8 in [-2, 2]` cast to `fp16` (seeds 29711/29712,
  identical to `ks-gemm-rs-001` `gemm_rs/overlapped/exact` and `gemm_rs/two_phase_control/exact`).
- `xfe_t08/normal`: `M=256, N=512, K=128`, `fp16` normal (seeds 29721/29722,
  identical to `ks-gemm-rs-001` `gemm_rs/overlapped/normal`).

Because `triton-dist` and `tilescale` cannot share one Python environment
(`GpuExchangeProtocol.md` section 9), each front end runs in its own `dist`
batch and the dev-side judge compares both bundles against each other and
against the mathematical reference.
"""
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

TRITON_DIST_PIN = '7908e4ea9010bb2238f9f05b28c904fd4b71c60a'
T08_DIR = ROOT / 'bench/dist/tutorials/T08'
T08_FIXED_FILE = '08-overlapping-gemm-reduce-scatter-fixed.py'
T08_FIXED_SHA256 = 'd67ddde98c21d3583e2bde0f6898fbfd06a01750c19b2e561ad961e9f3dc9663'
T08_MESH_FILE = 'reduce_scatter_mesh_fixed.py'
T08_MESH_SHA256 = '35217a592afccdb310ce0e9b0e51feaf124bb61e62b40fc15c250d2cf3903378'

TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
TD_COMMON_OPS_SHA256 = 'a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979'

SENTINEL_FP16 = '0x7e01'
SENTINEL_INT32 = '0x80000000'
EXPECTED_LAUNCH_KEYS = frozenset({
    'pair', 'tutorial', 'variant', 'M', 'N', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K',
    'GROUP_M', 'stages', 'input_cast', 'triton_dist',
})


def verify_pinned_file(path, expected_sha256, label):
    actual = sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}')
    return actual


def verify_pinned_module(module, expected_sha256, label):
    path = Path(module.__file__)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'installed {label} differs from Triton-distributed 7908e4ea: '
            f'expected {expected_sha256}, got {actual}'
        )
    return actual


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
    verify_pinned_file(T08_DIR / T08_FIXED_FILE, T08_FIXED_SHA256, T08_FIXED_FILE)
    verify_pinned_file(T08_DIR / T08_MESH_FILE, T08_MESH_SHA256, T08_MESH_FILE)

    exact_a = _input_spec('A', 'int8', [2, 256, 64], {'class': 'normal', 'seed': 29711, 'low': -2, 'high': 2})
    exact_b = _input_spec('B', 'int8', [2, 64, 512], {'class': 'normal', 'seed': 29712, 'low': -2, 'high': 2})
    normal_a = _input_spec('A', 'fp16', [2, 256, 64], {'class': 'normal', 'seed': 29721})
    normal_b = _input_spec('B', 'fp16', [2, 64, 512], {'class': 'normal', 'seed': 29722})

    def make_test(test_id, input_cast, inputs):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'pair': 'gemm_reducescatter_vs_t08',
                'tutorial': '08',
                'variant': 'fixed',
                'M': 256,
                'N': 512,
                'K': 128,
                'BLOCK_M': 128,
                'BLOCK_N': 256,
                'BLOCK_K': 64,
                'GROUP_M': 8,
                'stages': 3,
                'input_cast': input_cast,
                'triton_dist': TRITON_DIST_PIN,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'fp16', 'shape': [128, 512], 'sentinel': SENTINEL_FP16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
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
            'env': 'triton-dist',
        },
        'timeout_s': 600,
        'notes': [
            'Refs #297 (K-S.8) and #295 (K-S.6): Triton-distributed T08 counterpart for cross-front-end comparison against TileScale gemm_reducescatter (ks-gemm-rs-001) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist at 7908e4ea, launcher=triton-dist, 5 fresh repeats per test).',
            'Because triton-dist and tilescale cannot share one Python environment (GpuExchangeProtocol.md section 9), xfe_t08/exact and xfe_t08/normal run on byte-identical inputs (seeds 29711/29712 and 29721/29722) to ks-gemm-rs-001 gemm_rs/overlapped/{exact,normal} and gemm_rs/two_phase_control/exact; B[rank] is transposed to [N, K_per_rank] so T08 computes reduce_scatter(A_r @ B_r).',
            'Predicted verdict: xfe_t08/exact is expected to pass bit-for-bit across all 5 repeats and agree bit-for-bit with ks-gemm-rs-001 gemm_rs/two_phase_control/exact (and with gemm_rs/overlapped/exact unless TileScale upstream overlap races). xfe_t08/normal is expected to pass the protocol FP16 gate and agree with ks-gemm-rs-001 within gate tolerance.',
            'All judging happens on the development side via experiments/interp_gpu/batches/ks-xfe-gemm-rs-t08-001/judge.py (standalone and paired with --tilescale-bundle).',
        ],
        'tests': [
            make_test('xfe_t08/exact', 'fp16', [exact_a, exact_b]),
            make_test('xfe_t08/normal', 'none', [normal_a, normal_b]),
        ],
    }


def _load_t08():
    verify_pinned_file(T08_DIR / T08_FIXED_FILE, T08_FIXED_SHA256, T08_FIXED_FILE)
    verify_pinned_file(T08_DIR / T08_MESH_FILE, T08_MESH_SHA256, T08_MESH_FILE)
    sys.path.insert(0, str(T08_DIR))
    try:
        return importlib.import_module('08-overlapping-gemm-reduce-scatter-fixed')
    finally:
        if sys.path and sys.path[0] == str(T08_DIR):
            sys.path.pop(0)


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'ks-xfe-gemm-rs-t08-001 needs ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-xfe-gemm-rs-t08-001 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['pair'] != 'gemm_reducescatter_vs_t08' or launch['tutorial'] != '08' or launch['variant'] != 'fixed':
        raise ValueError('unexpected T08 cross-front-end launch markers')
    if launch['triton_dist'] != TRITON_DIST_PIN:
        raise ValueError('Triton-distributed pin mismatch in launch')
    M, N, K = launch['M'], launch['N'], launch['K']
    if set(inputs.keys()) != {'A', 'B'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected input or output names')
    if tuple(inputs['A'].shape) != (ranks, M, K // ranks) or tuple(inputs['B'].shape) != (ranks, K // ranks, N):
        raise ValueError('input shapes disagree with launch dimensions')
    if tuple(outputs['output'].shape) != (M // ranks, N) or tuple(outputs['topology'].shape) != (4,):
        raise ValueError('output shapes disagree with launch dimensions')


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')
    td_common_ops = importlib.import_module('triton_dist.kernels.nvidia.common_ops')
    verify_pinned_module(td_common_ops, TD_COMMON_OPS_SHA256, 'triton_dist.kernels.nvidia.common_ops')

    t08 = _load_t08()
    M, N = launch['M'], launch['N']

    group = td_utils.initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('Triton-distributed rank/world disagrees with launcher')
        stream = torch.cuda.current_stream()
        rs_stream = torch.cuda.Stream(priority=-1)
        ctx = t08.create_gemm_rs_context(
            max_M=M,
            N=N,
            rank=rank,
            world_size=ranks,
            local_world_size=ranks,
            output_dtype=torch.float16,
            rs_stream=rs_stream,
            BLOCK_M=launch['BLOCK_M'],
            BLOCK_N=launch['BLOCK_N'],
            BLOCK_K=launch['BLOCK_K'],
            GROUP_M=launch['GROUP_M'],
            stages=launch['stages'],
        )
        try:
            ctx.rs_ctx.reset_barriers()
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()

            a = inputs['A'][rank].to(torch.float16) if launch['input_cast'] == 'fp16' else inputs['A'][rank]
            b_raw = inputs['B'][rank].to(torch.float16) if launch['input_cast'] == 'fp16' else inputs['B'][rank]
            a = a.contiguous()
            b = b_raw.T.contiguous()

            result = t08.gemm_rs_multi_node(a, b, ctx)
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()

            outputs['output'].copy_(result)
            fullmesh = 1 if td_utils.has_fullmesh_nvlink() else 0
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, 1], dtype=torch.int32, device=outputs['topology'].device)
            )
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()
        finally:
            ctx.finalize()
    finally:
        td_utils.finalize_distributed()
