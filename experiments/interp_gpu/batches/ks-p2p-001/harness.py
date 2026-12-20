"""Per-rank harness for protocol-1 GPU batch `ks-p2p-001` (Refs #297, K-S.8 / K-S.7 #296).

Exercises the pinned Triton-distributed root-55 point-to-point blocking-get kernel
`triton_dist.kernels.nvidia.p2p.p2p_copy_kernel` at `7908e4ea` across two local SM90 GPUs:
- `p2p/root55/normal`: whole-cell 8-CTA partition (`64x128` BF16, 4 guard rows).
- `p2p/root55/short_tail`: whole-cell 8-CTA partition with shorter final CTA (`13x65` BF16 = 1690 B:
  7 CTAs of 212 B + CTA 7 of 206 B, matching `Partition.short_tail`, 4 guard rows).
- `p2p/root55/special`: `32x64` BF16 special values (NaN payloads, Inf, +/-0, subnormals) verified bit-for-bit.
- `p2p/root55/split_cell_sm7`: `16x64` BF16 on 7 CTAs (`ceil(2048/7) = 293` B odd -> splits BF16 words,
  observational boundary case outside `Partition.Accepted`, matching `bench/dist/p2p/REPORT.md`).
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
P2P_TXT_PATH = ROOT / 'bench/dist/p2p/p2p.py.txt'
P2P_TXT_SHA256 = '400c04b52b29abecdc073db833a7caf8f614b2e9e38def41046119ebf61d79e4'

TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
TD_P2P_KERNELS_SHA256 = '289a6441b5d4c63624c3208c22ff42411ac5584e9e03a4a6a887e84ca6d10a16'
TD_P2P_LAYERS_SHA256 = 'fe14c292ab638d090b49e8f84f6239eff7acb6dd0781f5f5a6a84727657ff6d9'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
EXPECTED_LAUNCH_KEYS = frozenset({
    'kernel', 'case', 'tokens', 'token_dim', 'guard_rows', 'sm', 'num_warps',
    'triton_dist', 'p2p_txt_sha256',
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
    verify_pinned_file(P2P_TXT_PATH, P2P_TXT_SHA256, 'bench/dist/p2p/p2p.py.txt')

    def make_test(test_id, case, tokens, token_dim, guard_rows, sm, gen):
        src = _input_spec('src', 'bf16', [tokens, token_dim], gen)
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run',
            'launch': {
                'kernel': 'p2p_copy_kernel',
                'case': case,
                'tokens': tokens,
                'token_dim': token_dim,
                'guard_rows': guard_rows,
                'sm': sm,
                'num_warps': 32,
                'triton_dist': TRITON_DIST_PIN,
                'p2p_txt_sha256': P2P_TXT_SHA256,
            },
            'inputs': [src],
            'outputs': [
                {'name': 'dst', 'dtype': 'bf16', 'shape': [tokens + guard_rows, token_dim], 'sentinel': SENTINEL_BF16},
                {'name': 'status', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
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
            'Refs #297 (K-S.8) and #296 (K-S.7): protocol-1 distributed batch for Triton-distributed root-55 p2p_copy_kernel (python/triton_dist/kernels/nvidia/p2p.py at 7908e4ea) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist, launcher=triton-dist, 5 fresh repeats per test).',
            'Rank 1 populates a symmetric BF16 communication buffer, both ranks synchronize via nvshmem_barrier_all_on_stream, and rank 0 pulls into its local buffer via p2p_copy_kernel[(sm,)](comm_buf, 1, data_size_byte, num_warps=32) followed by a same-shape host copy into dst[:tokens] while leaving dst[tokens:] (4 guard rows) untouched at sentinel 0x7fcd.',
            'p2p/root55/normal (64x128, sm=8), p2p/root55/short_tail (13x65, sm=8 -> 7 CTAs of 212 B + CTA 7 of 206 B), and p2p/root55/special (32x64, sm=4, BF16 NaN/Inf/signed-zero/subnormal values) satisfy Partition.Accepted and are expected to pass bit-for-bit with guard rows untouched.',
            'p2p/root55/split_cell_sm7 (16x64 = 2048 B on sm=7 -> ceil(2048/7) = 293 B odd) splits BF16 words across CTA boundaries, matching the unproved 7-CTA boundary case in bench/dist/p2p/REPORT.md (observational empirical check; byte-level getmem_block is expected to preserve BF16 bits on H800).',
            'All judging happens on the development side via experiments/interp_gpu/batches/ks-p2p-001/judge.py (DL-03 platform and NVSHMEM transport checks enforced).',
        ],
        'tests': [
            make_test('p2p/root55/normal', 'normal', 64, 128, 4, 8, {'class': 'normal', 'seed': 29601}),
            make_test('p2p/root55/short_tail', 'short_tail', 13, 65, 4, 8, {'class': 'boundary', 'seed': 29602}),
            make_test('p2p/root55/special', 'special', 32, 64, 4, 4, {'class': 'special', 'seed': 29603}),
            make_test('p2p/root55/split_cell_sm7', 'split_cell_sm7', 16, 64, 4, 7, {'class': 'boundary', 'seed': 29604}),
        ],
    }


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'ks-p2p-001 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('ks-p2p-001 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['kernel'] != 'p2p_copy_kernel' or launch['triton_dist'] != TRITON_DIST_PIN:
        raise ValueError('unexpected kernel or Triton-distributed pin')
    if launch['p2p_txt_sha256'] != P2P_TXT_SHA256:
        raise ValueError('p2p.py.txt pin mismatch in launch')
    verify_pinned_file(P2P_TXT_PATH, P2P_TXT_SHA256, 'bench/dist/p2p/p2p.py.txt')
    tokens, token_dim, guard_rows = launch['tokens'], launch['token_dim'], launch['guard_rows']
    if set(inputs.keys()) != {'src'} or set(outputs.keys()) != {'dst', 'status'}:
        raise ValueError('unexpected input or output tensor names')
    if tuple(inputs['src'].shape) != (tokens, token_dim):
        raise ValueError('src shape disagrees with launch dimensions')
    if tuple(outputs['dst'].shape) != (tokens + guard_rows, token_dim) or tuple(outputs['status'].shape) != (4,):
        raise ValueError('dst or status shape disagrees with launch dimensions')


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')
    td_p2p_kernels = importlib.import_module('triton_dist.kernels.nvidia.p2p')
    verify_pinned_module(td_p2p_kernels, TD_P2P_KERNELS_SHA256, 'triton_dist.kernels.nvidia.p2p')
    td_p2p_layers = importlib.import_module('triton_dist.layers.nvidia.p2p')
    verify_pinned_module(td_p2p_layers, TD_P2P_LAYERS_SHA256, 'triton_dist.layers.nvidia.p2p')

    tokens = launch['tokens']
    token_dim = launch['token_dim']
    sm = launch['sm']
    num_warps = launch['num_warps']
    data_size_byte = tokens * token_dim * 2

    group = td_utils.initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('Triton-distributed rank/world disagrees with launcher')
        stream = torch.cuda.current_stream()
        comm_buf = td_utils.nvshmem_create_tensor([tokens, token_dim], dtype=torch.bfloat16)
        try:
            if rank == 1:
                comm_buf.copy_(inputs['src'])
            else:
                comm_buf.zero_()
            compiled = td_p2p_kernels.p2p_copy_kernel.warmup(comm_buf, 0, 0, num_warps=num_warps, grid=(1,))
            compiled._init_handles()
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()

            if rank == 0:
                td_p2p_kernels.p2p_copy_kernel[(sm,)](
                    comm_buf,
                    1,
                    data_size_byte,
                    num_warps=num_warps,
                )
                outputs['dst'][:tokens].copy_(comm_buf)

            outputs['status'].copy_(
                torch.tensor([rank, ranks, sm, data_size_byte], dtype=torch.int32, device=outputs['status'].device)
            )
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()
        finally:
            td_utils.nvshmem_free_tensor_sync(comm_buf)
    finally:
        td_utils.finalize_distributed()
