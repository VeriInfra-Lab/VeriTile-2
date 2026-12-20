"""Per-rank harness for protocol-1 GPU batch `ks-xfe-ag-gemm-t07-001` (Refs #297, K-S.8).

Triton-distributed counterpart for the K-S.8 cross-front-end pair comparing
Triton-distributed repaired T07 (`bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`)
against TileScale `allgather_gemm` (`ks-allgather-gemm-001`) on byte-identical
BF16 inputs `(A, B)`:
- `xfe_t07/exact`: `M=256, N=512, K=128`, `int8 in [-1, 1]` cast to `bf16`
  (seeds 29771/29772, identical to `ks-allgather-gemm-001` `ag_gemm/fixed/exact`
  and `ag_gemm/original/exact`).
- `xfe_t07/normal`: `M=256, N=512, K=128`, `bf16` normal (seeds 29781/29782,
  identical to `ks-allgather-gemm-001` `ag_gemm/fixed/normal`).

Because `triton-dist` and `tilescale` cannot share one Python environment
(`GpuExchangeProtocol.md` section 9), each front end runs in its own `dist`
batch and the dev-side judge compares both bundles against each other and
against the mathematical reference. `B[rank]` (`[K, N_per_rank]`) is transposed
to `[N_per_rank, K]` so T07's `tl.dot(a, b.T, acc)` computes the exact same
`allgather(A) @ B_r` as TileScale `allgather_gemm`.
"""
from hashlib import sha256
import importlib
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

TRITON_DIST_PIN = '7908e4ea9010bb2238f9f05b28c904fd4b71c60a'
T07_DIR = ROOT / 'bench/dist/tutorials/T07'
T07_FIXED_FILE = '07-overlapping-allgather-gemm-fixed.py'
T07_FIXED_SHA256 = 'b65dedaed6d147c6b2a2cc9f7f4512e59feebd652a937872155ea211512e73bf'

TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
EXPECTED_LAUNCH_KEYS = frozenset({
    'pair', 'tutorial', 'variant', 'M', 'N', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K',
    'GROUP_M', 'num_warps', 'num_stages', 'ready_value', 'NUM_SMS', 'grid',
    'input_cast', 'triton_dist',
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
    verify_pinned_file(T07_DIR / T07_FIXED_FILE, T07_FIXED_SHA256, T07_FIXED_FILE)

    exact_a = _input_spec('A', 'int8', [2, 128, 128], {'class': 'normal', 'seed': 29771, 'low': -1, 'high': 1})
    exact_b = _input_spec('B', 'int8', [2, 128, 256], {'class': 'normal', 'seed': 29772, 'low': -1, 'high': 1})
    normal_a = _input_spec('A', 'bf16', [2, 128, 128], {'class': 'normal', 'seed': 29781})
    normal_b = _input_spec('B', 'bf16', [2, 128, 256], {'class': 'normal', 'seed': 29782})

    def make_test(test_id, input_cast, inputs):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'pair': 'allgather_gemm_vs_t07',
                'tutorial': '07',
                'variant': 'fixed',
                'M': 256,
                'N': 512,
                'K': 128,
                'BLOCK_M': 128,
                'BLOCK_N': 128,
                'BLOCK_K': 64,
                'GROUP_M': 8,
                'num_warps': 8,
                'num_stages': 3,
                'ready_value': 1,
                'NUM_SMS': 2,
                'grid': [2],
                'input_cast': input_cast,
                'triton_dist': TRITON_DIST_PIN,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [256, 256], 'sentinel': SENTINEL_BF16},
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
            'Refs #297 (K-S.8) and #291 (K-S.2): Triton-distributed T07 counterpart for cross-front-end comparison against TileScale allgather_gemm (ks-allgather-gemm-001) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist at 7908e4ea, launcher=triton-dist, 5 fresh repeats per test).',
            'Because triton-dist and tilescale cannot share one Python environment (GpuExchangeProtocol.md section 9), xfe_t07/exact and xfe_t07/normal run on byte-identical inputs (seeds 29771/29772 and 29781/29782) to ks-allgather-gemm-001 ag_gemm/fixed/{exact,normal} and ag_gemm/original/exact; B[rank] is transposed to [N_per_rank, K] so T07 computes allgather(A) @ B_r.',
            'Predicted verdict: xfe_t07/exact is expected to pass bit-for-bit across all 5 repeats and agree bit-for-bit with ks-allgather-gemm-001 ag_gemm/fixed/exact (and ag_gemm/original/exact on hardware). xfe_t07/normal is expected to pass the protocol BF16 gate and agree with ks-allgather-gemm-001 within gate tolerance.',
            'All judging happens on the development side via experiments/interp_gpu/batches/ks-xfe-ag-gemm-t07-001/judge.py (standalone and paired with --tilescale-bundle).',
        ],
        'tests': [
            make_test('xfe_t07/exact', 'bf16', [exact_a, exact_b]),
            make_test('xfe_t07/normal', 'none', [normal_a, normal_b]),
        ],
    }


def _load_t07():
    path = T07_DIR / T07_FIXED_FILE
    verify_pinned_file(path, T07_FIXED_SHA256, T07_FIXED_FILE)
    spec = importlib.util.spec_from_file_location('ks_xfe_t07_fixed', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules['ks_xfe_t07_fixed'] = module
    spec.loader.exec_module(module)
    return module


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'ks-xfe-ag-gemm-t07-001 needs ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-xfe-ag-gemm-t07-001 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['pair'] != 'allgather_gemm_vs_t07' or launch['tutorial'] != '07' or launch['variant'] != 'fixed':
        raise ValueError('unexpected T07 cross-front-end launch markers')
    if launch['input_cast'] not in ('bf16', 'none'):
        raise ValueError(f"unsupported input_cast: {launch['input_cast']!r}")
    if launch['triton_dist'] != TRITON_DIST_PIN:
        raise ValueError('Triton-distributed pin mismatch in launch')
    if launch['grid'] != [launch['NUM_SMS']]:
        raise ValueError('T07 grid must match [NUM_SMS]')
    M, N, K = launch['M'], launch['N'], launch['K']
    if M % ranks != 0 or N % ranks != 0:
        raise ValueError(f'M={M} and N={N} must be divisible by ranks={ranks}')
    if set(inputs.keys()) != {'A', 'B'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected input or output names')
    if tuple(inputs['A'].shape) != (ranks, M // ranks, K) or tuple(inputs['B'].shape) != (ranks, K, N // ranks):
        raise ValueError('input shapes disagree with launch dimensions')
    if tuple(outputs['output'].shape) != (M, N // ranks) or tuple(outputs['topology'].shape) != (4,):
        raise ValueError('output shapes disagree with launch dimensions')


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    import torch

    triton_mod = importlib.import_module('triton')
    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')

    t07 = _load_t07()
    M, N, K = launch['M'], launch['N'], launch['K']
    M_per_rank = M // ranks
    N_per_rank = N // ranks
    ready_value = launch['ready_value']

    group = td_utils.initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('Triton-distributed rank/world disagrees with launcher')
        current = torch.cuda.current_stream()
        producer = torch.cuda.Stream()

        a = inputs['A'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['A'][rank]
        b_raw = inputs['B'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['B'][rank]
        a = a.contiguous()
        b = b_raw.T.contiguous()

        comm = torch.empty((1,), device=a.device, dtype=torch.int8)
        triton_mod.set_allocator(lambda size, alignment, stream: torch.empty(size, device=a.device, dtype=torch.int8))

        gathered = td_utils.nvshmem_create_tensor((M, K), torch.bfloat16)
        try:
            ready = td_utils.nvshmem_create_tensor((ranks,), torch.int64)
            try:
                gathered.zero_()
                ready.zero_()
                gathered[rank * M_per_rank:(rank + 1) * M_per_rank].copy_(a)
                td_utils.nvshmem_barrier_all_on_stream(current)

                t07.publish_ready[(1,)](ready[rank:], ready_value, rank)
                producer.wait_stream(current)
                with torch.cuda.stream(producer):
                    for step in range(1, ranks):
                        peer = (rank + ranks - step) % ranks
                        t07.put_segment_signal[(1,)](
                            gathered, ready, rank, M_per_rank * K,
                            a.element_size(), ready_value, peer,
                        )
                t07.kernel_consumer_gemm_persistent[tuple(launch['grid'])](
                    gathered, b, outputs['output'], M, N_per_rank, K, rank, ranks, ready, comm,
                    launch['BLOCK_M'], launch['BLOCK_N'], launch['BLOCK_K'], launch['GROUP_M'],
                    False, NUM_SMS=launch['NUM_SMS'], ready_value=ready_value, local_world_size=ranks,
                    num_stages=launch['num_stages'], num_warps=launch['num_warps'],
                )
                current.wait_stream(producer)
                td_utils.nvshmem_barrier_all_on_stream(current)
                torch.cuda.synchronize()

                fullmesh = 1 if td_utils.has_fullmesh_nvlink() else 0
                outputs['topology'].copy_(
                    torch.tensor([rank, ranks, fullmesh, 1], dtype=torch.int32, device=outputs['topology'].device)
                )
                td_utils.nvshmem_barrier_all_on_stream(current)
                torch.cuda.synchronize()
            finally:
                td_utils.nvshmem_free_tensor_sync(ready)
        finally:
            td_utils.nvshmem_free_tensor_sync(gathered)
    finally:
        td_utils.finalize_distributed()
