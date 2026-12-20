"""Per-rank harness for protocol-1 GPU batch `tilescale-moe-ar-xfe-001` (Refs #197, #287, K-M.22).

Triton-distributed (`env: triton-dist` at `7908e4ea`, `launcher: triton-dist`,
`gpus: 2`, `nodes: 1`, `sm: 90`, `repeats: 5`) counterpart batch paired with
`tilescale-moe-ar-001` on byte-identical deterministic inputs for repaired D5
`moe_reduce_ar` (`bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py`):

1. `d5_moe_reduce_ar/exact`
2. `d5_moe_reduce_ar/normal`

Every vendored repository file and installed pinned `triton_dist` `7908e4ea`
module is loaded via `importlib.import_module` and verified by exact SHA-256
through `verify_pinned_module` / `verify_pinned_file` before any attribute access
or kernel launch.
"""
from hashlib import sha256
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

TRITON_DIST_PIN = '7908e4ea9010bb2238f9f05b28c904fd4b71c60a'

# Pinned repository Triton-distributed repaired D5 source.
D5_FIXED_PATH = ROOT / 'bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py'
D5_FIXED_SHA256 = '503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79'

# Pinned installed Triton-distributed 7908e4ea runtime modules.
TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
TD_COMMON_OPS_SHA256 = 'a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979'
TD_MOE_UTILS_SHA256 = '889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'

# Byte-identical geometry paired with `tilescale-moe-ar-001`.
AR_NTOKENS_LOGICAL = 8
AR_TOK_REPEAT = 64
AR_NTOKENS = AR_NTOKENS_LOGICAL * AR_TOK_REPEAT  # 512
AR_TOPK = 2
AR_M = AR_NTOKENS * AR_TOPK  # 1024
AR_NUM_EXPERTS = 4
AR_K = 64
AR_N_LOGICAL = 8
AR_COL_REPEAT = 16
AR_N = AR_N_LOGICAL * AR_COL_REPEAT  # 128
AR_N_CHUNKS = 1
AR_ROUNDS = 2


def verify_pinned_file(path, expected_sha256, label):
    path = Path(path)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}')
    return path


def verify_pinned_module(module, expected_sha256, label):
    if not isinstance(module, types.ModuleType):
        raise TypeError(f'installed {label} is not a module (got {type(module).__name__})')
    mod_file = getattr(module, '__file__', None)
    if not mod_file:
        raise ValueError(f'installed {label} has no __file__ attribute')
    actual = sha256(Path(mod_file).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'installed {label} differs from Triton-distributed 7908e4ea: '
            f'expected {expected_sha256}, got {actual}'
        )
    return actual


def load_pinned_module(path, expected_sha256, module_name, label):
    verified = verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, verified)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {label}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def logical_chosen_experts():
    return [[(tok + slot) % AR_NUM_EXPERTS for slot in range(AR_TOPK)] for tok in range(AR_NTOKENS_LOGICAL)]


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
    verify_pinned_file(D5_FIXED_PATH, D5_FIXED_SHA256, 'D5 fixed')
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    # Byte-identical inputs shared with `tilescale-moe-ar-001`.
    ar_exact_x = _input_spec(
        'x_logical', 'int8', [2, AR_NTOKENS_LOGICAL, AR_TOPK, AR_K],
        {'class': 'normal', 'seed': 19731, 'low': -1, 'high': 1},
    )
    ar_exact_w = _input_spec(
        'w_logical', 'int8', [2, AR_NUM_EXPERTS, AR_K, AR_N_LOGICAL],
        {'class': 'normal', 'seed': 19732, 'low': -1, 'high': 1},
    )
    ar_normal_x = _input_spec(
        'x_logical', 'bf16', [2, AR_NTOKENS_LOGICAL, AR_TOPK, AR_K],
        {'class': 'normal', 'seed': 19733},
    )
    ar_normal_w = _input_spec(
        'w_logical', 'bf16', [2, AR_NUM_EXPERTS, AR_K, AR_N_LOGICAL],
        {'class': 'normal', 'seed': 19734},
    )

    def make_d5(test_id, input_cast, input_scale, inputs):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': entry,
            'ledger_rows': ['D5'],
            'assumptions': ['A8'],
            'launch': {
                'row': 'D5',
                'kernel': 'moe_reduce_ar',
                'variant': 'fixed',
                'path': 'allreduce',
                'ntokens': AR_NTOKENS,
                'ntokens_logical': AR_NTOKENS_LOGICAL,
                'tok_repeat': AR_TOK_REPEAT,
                'topk': AR_TOPK,
                'num_experts': AR_NUM_EXPERTS,
                'K': AR_K,
                'N': AR_N,
                'N_logical': AR_N_LOGICAL,
                'col_repeat': AR_COL_REPEAT,
                'n_chunks': AR_N_CHUNKS,
                'rounds': AR_ROUNDS,
                'persistent': False,
                'input_cast': input_cast,
                'input_scale': input_scale,
                'triton_dist': TRITON_DIST_PIN,
                'source_sha256': D5_FIXED_SHA256,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [AR_NTOKENS, AR_N], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
            'repeats': 5,
            'timeout_s': 300,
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
        'timeout_s': 1200,
        'notes': [
            'Refs #197, #287 (K-M.22): Triton-distributed counterpart batch paired with tilescale-moe-ar-001 on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist at 7908e4ea, launcher=triton-dist, 5 fresh repeats per test, 2 context-reused rounds per repeat).',
            'Runs repaired Triton-distributed D5 (bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) on byte-identical inputs and matching output shapes/dtypes/sentinels to tilescale-moe-ar-001.',
            'Because triton-dist and tilescale cannot share one Python environment (GpuExchangeProtocol.md §9) and protocol-1 mode=agree is single-GPU only, cross-front-end judging is performed offline via experiments/interp_gpu/batches/tilescale-moe-ar-001/judge.py --triton-dist-bundle.',
        ],
        'tests': [
            make_d5('d5_moe_reduce_ar/exact', 'bf16', 1.0, [ar_exact_x, ar_exact_w]),
            make_d5('d5_moe_reduce_ar/normal', 'none', 0.125, [ar_normal_x, ar_normal_w]),
        ],
    }


def _validate_common(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'tilescale-moe-ar-xfe-001 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('tilescale-moe-ar-xfe-001 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('triton_dist') != TRITON_DIST_PIN:
        raise ValueError('Triton-distributed pin mismatch in launch')
    if launch.get('row') != 'D5' or launch.get('kernel') != 'moe_reduce_ar':
        raise ValueError(f"unexpected launch row/kernel: {launch.get('row')!r}/{launch.get('kernel')!r}")
    if launch.get('variant') != 'fixed':
        raise ValueError(f"unsupported D5 variant {launch.get('variant')!r}; expected 'fixed'")
    if launch.get('source_sha256') != D5_FIXED_SHA256:
        raise ValueError('D5 source SHA-256 mismatch in launch')
    if bool(launch.get('persistent', False)):
        raise ValueError('tilescale-moe-ar-xfe-001 expects persistent=False')


def _run_d5(rank, ranks, inputs, outputs, launch, torch, td_utils):
    ntokens = int(launch['ntokens'])
    ntokens_logical = int(launch['ntokens_logical'])
    tok_repeat = int(launch['tok_repeat'])
    topk = int(launch['topk'])
    num_experts = int(launch['num_experts'])
    k_dim = int(launch['K'])
    n_dim = int(launch['N'])
    n_logical = int(launch['N_logical'])
    col_repeat = int(launch['col_repeat'])
    n_chunks = int(launch['n_chunks'])
    rounds = int(launch['rounds'])
    scale = float(launch['input_scale'])
    M = ntokens * topk

    if ntokens != ntokens_logical * tok_repeat or n_dim != n_logical * col_repeat:
        raise ValueError('D5 logical-to-physical geometry mismatch')
    if set(inputs.keys()) != {'x_logical', 'w_logical'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected inputs/outputs for D5')
    if tuple(inputs['x_logical'].shape) != (ranks, ntokens_logical, topk, k_dim):
        raise ValueError('D5 x_logical shape mismatch')
    if tuple(inputs['w_logical'].shape) != (ranks, num_experts, k_dim, n_logical):
        raise ValueError('D5 w_logical shape mismatch')
    if tuple(outputs['output'].shape) != (ntokens, n_dim):
        raise ValueError('D5 output shape mismatch')
    if tuple(outputs['topology'].shape) != (4,):
        raise ValueError('D5 topology shape mismatch')

    mod = load_pinned_module(D5_FIXED_PATH, D5_FIXED_SHA256, 'xfe_moe_d5_fixed', 'D5 fixed')
    device = outputs['output'].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if group is not None and hasattr(group, 'rank') and hasattr(group, 'size'):
            if (int(group.rank()), int(group.size())) != (rank, ranks):
                raise ValueError('D5 rank/world disagrees with launcher')
        x_src = inputs['x_logical'][rank]
        w_src = inputs['w_logical'][rank]
        if launch['input_cast'] == 'bf16':
            x_bf16 = x_src.to(torch.bfloat16)
            w_bf16 = w_src.to(torch.bfloat16)
        else:
            x_bf16 = (x_src.to(torch.float32) * scale).to(torch.bfloat16)
            w_bf16 = (w_src.to(torch.float32) * scale).to(torch.bfloat16)

        x_full = x_bf16.repeat_interleave(tok_repeat, dim=0).reshape(M, k_dim).contiguous()
        w_full = w_bf16.repeat_interleave(col_repeat, dim=2).contiguous()
        ce_logical = torch.tensor(logical_chosen_experts(), dtype=torch.int32, device=device)
        chosen_experts = ce_logical.repeat_interleave(tok_repeat, dim=0).contiguous()
        expert_weight = torch.ones((M,), dtype=torch.float32, device=device)

        ctx = mod.create_moe_ar_context(
            rank=rank,
            world_size=ranks,
            local_world_size=ranks,
            max_token_num=M,
            hidden_dim=n_dim,
            num_experts=num_experts,
            topk=topk,
            input_dtype=torch.bfloat16,
            n_chunks_max=max(8, n_chunks),
        )
        out = None
        for round_idx in range(rounds):
            x_round = torch.zeros_like(x_full) if round_idx < rounds - 1 else x_full
            out = mod.run_moe_reduce_ar(
                x_round,
                w_full,
                chosen_experts,
                expert_weight,
                ctx,
                n_chunks=n_chunks,
                persistent=False,
            )
            torch.cuda.synchronize()

        outputs['output'].copy_(out)
        fullmesh = 1 if td_utils.has_fullmesh_nvlink() else 0
        outputs['topology'].copy_(
            torch.tensor([rank, ranks, fullmesh, 1], dtype=torch.int32, device=outputs['topology'].device)
        )
        td_utils.nvshmem_barrier_all_on_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()


def run(rank, ranks, inputs, outputs, launch):
    _validate_common(rank, ranks, launch)

    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')
    td_common_ops = importlib.import_module('triton_dist.kernels.nvidia.common_ops')
    verify_pinned_module(td_common_ops, TD_COMMON_OPS_SHA256, 'triton_dist.kernels.nvidia.common_ops')
    td_moe_utils = importlib.import_module('triton_dist.kernels.nvidia.moe_utils')
    verify_pinned_module(td_moe_utils, TD_MOE_UTILS_SHA256, 'triton_dist.kernels.nvidia.moe_utils')

    _run_d5(rank, ranks, inputs, outputs, launch, torch, td_utils)
