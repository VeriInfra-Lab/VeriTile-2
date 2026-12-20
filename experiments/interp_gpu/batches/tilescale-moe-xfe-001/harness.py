"""Per-rank harness for protocol-1 GPU batch `tilescale-moe-xfe-001` (Refs #197, K-M.18).

Triton-distributed (`env: triton-dist` at `7908e4ea`, `launcher: triton-dist`,
`gpus: 2`, `nodes: 1`, `sm: 90`) counterpart batch paired with `tilescale-moe-001`
on byte-identical deterministic inputs for all three landed MoE kernels:

1. D1 `all_to_all_single_2d` (`bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py`):
   - `d1_all_to_all_single_2d/exact`
   - `d1_all_to_all_single_2d/normal_zero_split`

2. D4 `moe_reduce_rs` (`bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py`, `a2a` path):
   - `d4_moe_reduce_rs/exact`
   - `d4_moe_reduce_rs/normal`

3. D2 `all_to_all_vdev_2d_offset` (`bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py`):
   - `d2_all_to_all_vdev_2d_offset/exact_flat`
   - `d2_all_to_all_vdev_2d_offset/aligned4_normal`

Every vendored repository file and installed pinned `triton_dist` 7908e4ea module is
loaded via `importlib.import_module` and verified by exact SHA-256 through
`verify_pinned_module` / `verify_pinned_file` before any attribute access or launch.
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

# Pinned repository Triton-distributed repaired MoE sources.
D1_FIXED_PATH = ROOT / 'bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py'
D1_FIXED_SHA256 = '6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4'

D4_FIXED_PATH = ROOT / 'bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py'
D4_FIXED_SHA256 = '50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79'

D4_MOE_UTILS_PATH = ROOT / 'bench/dist/moe/moe_reduce_rs/moe_utils.py'
D4_MOE_UTILS_SHA256 = 'd493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b'

D2_FIXED_PATH = ROOT / 'bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py'
D2_FIXED_SHA256 = '56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1'

# Pinned installed Triton-distributed 7908e4ea runtime modules.
TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
TD_COMMON_OPS_SHA256 = 'a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979'
TD_MOE_UTILS_SHA256 = '889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'

# Byte-identical geometries paired with `tilescale-moe-001`.
A2A_SPLITS_EXACT = [[2, 5], [3, 1]]
A2A_SPLITS_ZERO = [[1, 4], [6, 0]]

RS_NTOKENS_LOGICAL = 8
RS_TOK_REPEAT = 64
RS_NTOKENS = RS_NTOKENS_LOGICAL * RS_TOK_REPEAT  # 512
RS_TOPK = 2
RS_M = RS_NTOKENS * RS_TOPK  # 1024
RS_NUM_EXPERTS = 4
RS_K = 64
RS_N_LOGICAL = 8
RS_COL_REPEAT = 16
RS_N = RS_N_LOGICAL * RS_COL_REPEAT  # 128
RS_N_CHUNKS = 1
RS_ROUNDS = 2

VDEV_SPLITS_POSITIVE = [[1, 2, 0, 1], [2, 0, 1, 1]]
VDEV_NE = 2
VDEV_TOKEN_STRIDE = 64
VDEV_MAX_TOKENS = 16
VDEV_GRID_SIZE = 2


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
    return [[(tok + slot) % RS_NUM_EXPERTS for slot in range(RS_TOPK)] for tok in range(RS_NTOKENS_LOGICAL)]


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
    verify_pinned_file(D1_FIXED_PATH, D1_FIXED_SHA256, 'D1 fixed')
    verify_pinned_file(D4_FIXED_PATH, D4_FIXED_SHA256, 'D4 fixed')
    verify_pinned_file(D4_MOE_UTILS_PATH, D4_MOE_UTILS_SHA256, 'D4 moe_utils')
    verify_pinned_file(D2_FIXED_PATH, D2_FIXED_SHA256, 'D2 fixed')
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    # Byte-identical inputs shared with `tilescale-moe-001`.
    a2a_exact_tokens = _input_spec(
        'tokens', 'int8', [2, 8, 128], {'class': 'normal', 'seed': 19701, 'low': -64, 'high': 64}
    )
    a2a_zero_tokens = _input_spec(
        'tokens', 'bf16', [2, 8, 128], {'class': 'normal', 'seed': 19702}
    )

    rs_exact_x = _input_spec(
        'x_logical', 'int8', [2, RS_NTOKENS_LOGICAL, RS_TOPK, RS_K],
        {'class': 'normal', 'seed': 19711, 'low': -1, 'high': 1},
    )
    rs_exact_w = _input_spec(
        'w_logical', 'int8', [2, RS_NUM_EXPERTS, RS_K, RS_N_LOGICAL],
        {'class': 'normal', 'seed': 19712, 'low': -1, 'high': 1},
    )
    rs_normal_x = _input_spec(
        'x_logical', 'bf16', [2, RS_NTOKENS_LOGICAL, RS_TOPK, RS_K],
        {'class': 'normal', 'seed': 19713},
    )
    rs_normal_w = _input_spec(
        'w_logical', 'bf16', [2, RS_NUM_EXPERTS, RS_K, RS_N_LOGICAL],
        {'class': 'normal', 'seed': 19714},
    )

    vdev_exact_send = _input_spec(
        'send_data', 'int8', [2, 4, VDEV_TOKEN_STRIDE],
        {'class': 'normal', 'seed': 19721, 'low': -64, 'high': 64},
    )
    vdev_aligned_send = _input_spec(
        'send_data', 'bf16', [2, 4, VDEV_TOKEN_STRIDE],
        {'class': 'normal', 'seed': 19722},
    )

    def make_d1(test_id, splits, input_cast, tokens_spec):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': entry,
            'launch': {
                'row': 'D1',
                'kernel': 'all_to_all_single_2d',
                'variant': 'fixed',
                'world_size': 2,
                'max_m': 8,
                'hidden_dim': 128,
                'num_sm': 2,
                'splits': splits,
                'input_cast': input_cast,
                'triton_dist': TRITON_DIST_PIN,
                'source_sha256': D1_FIXED_SHA256,
            },
            'inputs': [tokens_spec],
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [16, 128], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
            'repeats': 5,
            'timeout_s': 240,
        }

    def make_d4(test_id, input_cast, input_scale, inputs):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': entry,
            'launch': {
                'row': 'D4',
                'kernel': 'moe_reduce_rs',
                'variant': 'fixed',
                'path': 'a2a',
                'ntokens': RS_NTOKENS,
                'ntokens_logical': RS_NTOKENS_LOGICAL,
                'tok_repeat': RS_TOK_REPEAT,
                'topk': RS_TOPK,
                'num_experts': RS_NUM_EXPERTS,
                'K': RS_K,
                'N': RS_N,
                'N_logical': RS_N_LOGICAL,
                'col_repeat': RS_COL_REPEAT,
                'n_chunks': RS_N_CHUNKS,
                'rounds': RS_ROUNDS,
                'persistent': False,
                'input_cast': input_cast,
                'input_scale': input_scale,
                'triton_dist': TRITON_DIST_PIN,
                'source_sha256': D4_FIXED_SHA256,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [RS_NTOKENS // 2, RS_N], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
            'repeats': 5,
            'timeout_s': 300,
        }

    def make_d2(test_id, splits, major_align, input_cast, send_spec):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': entry,
            'launch': {
                'row': 'D2',
                'kernel': 'all_to_all_vdev_2d_offset',
                'variant': 'fixed',
                'world_size': 2,
                'num_experts_per_rank': VDEV_NE,
                'token_stride': VDEV_TOKEN_STRIDE,
                'max_tokens': VDEV_MAX_TOKENS,
                'major_align': major_align,
                'grid_size': VDEV_GRID_SIZE,
                'in_splits': splits,
                'input_cast': input_cast,
                'triton_dist': TRITON_DIST_PIN,
                'source_sha256': D2_FIXED_SHA256,
            },
            'inputs': [send_spec],
            'outputs': [
                {'name': 'recv_data', 'dtype': 'bf16', 'shape': [VDEV_MAX_TOKENS, VDEV_TOKEN_STRIDE], 'sentinel': SENTINEL_BF16},
                {'name': 'local_split_offset', 'dtype': 'int32', 'shape': [2 * VDEV_NE], 'sentinel': SENTINEL_INT32},
                {'name': 'out_splits', 'dtype': 'int32', 'shape': [2 * VDEV_NE], 'sentinel': SENTINEL_INT32},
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
        'timeout_s': 1800,
        'notes': [
            'Refs #197 (K-M.18, coordinator refill 7875211818): Triton-distributed counterpart batch paired with tilescale-moe-001 on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist at 7908e4ea, launcher=triton-dist, 5 fresh repeats per test).',
            'Runs repaired Triton-distributed D1 (all_to_all_single_2d_fixed.py), D4 (moe_reduce_rs_fixed.py a2a path), and D2 (all_to_all_vdev_2d_offset_fixed.py) on byte-identical inputs and matching output shapes/dtypes to tilescale-moe-001.',
            'Because triton-dist and tilescale cannot share one Python environment (GpuExchangeProtocol.md §9) and protocol-1 mode=agree is single-GPU only, cross-front-end judging is performed offline via experiments/interp_gpu/batches/tilescale-moe-xfe-001/judge.py.',
        ],
        'tests': [
            make_d1('d1_all_to_all_single_2d/exact', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
            make_d1('d1_all_to_all_single_2d/normal_zero_split', A2A_SPLITS_ZERO, 'none', a2a_zero_tokens),
            make_d4('d4_moe_reduce_rs/exact', 'bf16', 1.0, [rs_exact_x, rs_exact_w]),
            make_d4('d4_moe_reduce_rs/normal', 'none', 0.125, [rs_normal_x, rs_normal_w]),
            make_d2('d2_all_to_all_vdev_2d_offset/exact_flat', VDEV_SPLITS_POSITIVE, 1, 'bf16', vdev_exact_send),
            make_d2('d2_all_to_all_vdev_2d_offset/aligned4_normal', VDEV_SPLITS_POSITIVE, 4, 'none', vdev_aligned_send),
        ],
    }


def _validate_common(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'tilescale-moe-xfe-001 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('tilescale-moe-xfe-001 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('triton_dist') != TRITON_DIST_PIN:
        raise ValueError('Triton-distributed pin mismatch in launch')


def _run_d1(rank, ranks, inputs, outputs, launch, torch, td_utils):
    if launch['source_sha256'] != D1_FIXED_SHA256:
        raise ValueError('D1 source SHA-256 mismatch in launch')
    max_m = int(launch['max_m'])
    hidden_dim = int(launch['hidden_dim'])
    num_sm = int(launch['num_sm'])
    splits = launch['splits']
    if set(inputs.keys()) != {'tokens'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected inputs/outputs for D1')
    if tuple(inputs['tokens'].shape) != (ranks, max_m, hidden_dim):
        raise ValueError('D1 tokens shape mismatch')
    if tuple(outputs['output'].shape) != (ranks * max_m, hidden_dim):
        raise ValueError('D1 output shape mismatch')

    mod = load_pinned_module(D1_FIXED_PATH, D1_FIXED_SHA256, 'xfe_moe_d1_fixed', 'D1 fixed')
    device = outputs['output'].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise ValueError('D1 rank/world disagrees with launcher')
        ctx = mod.AllToAllSingle2DContext(
            max_m=max_m,
            hidden_dim=hidden_dim,
            rank=rank,
            world_size=ranks,
            dtype=torch.bfloat16,
            local_world_size=ranks,
        )
        in_splits_list = [int(v) for v in splits[rank]]
        out_splits_list = [int(splits[src][rank]) for src in range(ranks)]
        send_rows = sum(in_splits_list)
        recv_rows = sum(out_splits_list)
        if send_rows > max_m or recv_rows > ranks * max_m:
            raise ValueError(f'D1 split rows ({send_rows}, {recv_rows}) exceed bounds')

        src_tok = inputs['tokens'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['tokens'][rank]
        inp_active = src_tok[:send_rows].contiguous()
        in_splits = torch.tensor(in_splits_list, dtype=torch.int32, device=device)
        out_splits = torch.tensor(out_splits_list, dtype=torch.int32, device=device)
        out_buf = torch.zeros((ranks * max_m, hidden_dim), dtype=torch.bfloat16, device=device)

        mod.all_to_all_single_2d(ctx, inp_active, out_buf[:recv_rows], in_splits, out_splits, num_sm)
        torch.cuda.synchronize()

        outputs['output'].copy_(out_buf)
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


def _run_d4(rank, ranks, inputs, outputs, launch, torch, td_utils):
    if launch['source_sha256'] != D4_FIXED_SHA256:
        raise ValueError('D4 source SHA-256 mismatch in launch')
    td_moe_utils = importlib.import_module('triton_dist.kernels.nvidia.moe_utils')
    verify_pinned_module(td_moe_utils, TD_MOE_UTILS_SHA256, 'triton_dist.kernels.nvidia.moe_utils')
    verify_pinned_file(D4_MOE_UTILS_PATH, D4_MOE_UTILS_SHA256, 'bench/dist/moe/moe_reduce_rs/moe_utils.py')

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
    ntokens_per_rank = ntokens // ranks

    if set(inputs.keys()) != {'x_logical', 'w_logical'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected inputs/outputs for D4')
    if tuple(inputs['x_logical'].shape) != (ranks, ntokens_logical, topk, k_dim):
        raise ValueError('D4 x_logical shape mismatch')
    if tuple(inputs['w_logical'].shape) != (ranks, num_experts, k_dim, n_logical):
        raise ValueError('D4 w_logical shape mismatch')
    if tuple(outputs['output'].shape) != (ntokens_per_rank, n_dim):
        raise ValueError('D4 output shape mismatch')

    mod = load_pinned_module(D4_FIXED_PATH, D4_FIXED_SHA256, 'xfe_moe_d4_fixed', 'D4 fixed')
    device = outputs['output'].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise ValueError('D4 rank/world disagrees with launcher')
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

        ctx = mod.create_moe_rs_context(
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
        orig_fullmesh = mod.has_fullmesh_nvlink
        mod.has_fullmesh_nvlink = lambda: True
        try:
            out = None
            for round_idx in range(rounds):
                x_round = torch.zeros_like(x_full) if round_idx < rounds - 1 else x_full
                out = mod.run_moe_reduce_rs(
                    x_round,
                    w_full,
                    chosen_experts,
                    expert_weight,
                    ctx,
                    n_chunks=n_chunks,
                    persistent=bool(launch['persistent']),
                )
                td_utils.nvshmem_barrier_all_on_stream(torch.cuda.current_stream())
                torch.cuda.synchronize()
        finally:
            mod.has_fullmesh_nvlink = orig_fullmesh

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


def _run_d2(rank, ranks, inputs, outputs, launch, torch, td_utils):
    if launch['source_sha256'] != D2_FIXED_SHA256:
        raise ValueError('D2 source SHA-256 mismatch in launch')
    ne = int(launch['num_experts_per_rank'])
    nsplits = ranks * ne
    token_stride = int(launch['token_stride'])
    max_tokens = int(launch['max_tokens'])
    major_align = int(launch['major_align'])
    grid_size = int(launch['grid_size'])
    splits = launch['in_splits']

    if set(inputs.keys()) != {'send_data'} or set(outputs.keys()) != {'recv_data', 'local_split_offset', 'out_splits', 'topology'}:
        raise ValueError('unexpected inputs/outputs for D2')
    if tuple(inputs['send_data'].shape) != (ranks, 4, token_stride):
        raise ValueError('D2 send_data shape mismatch')
    if tuple(outputs['recv_data'].shape) != (max_tokens, token_stride):
        raise ValueError('D2 recv_data shape mismatch')

    mod = load_pinned_module(D2_FIXED_PATH, D2_FIXED_SHA256, 'xfe_moe_d2_fixed', 'D2 fixed')
    device = outputs['recv_data'].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise ValueError('D2 rank/world disagrees with launcher')
        ctx = mod.create_context(
            rank=rank,
            world_size=ranks,
            ne=ne,
            k=2,
            token_len_elem=token_stride,
            token_dtype=torch.bfloat16,
            overflow_factor=2,
            max_token_num_per_rank=max_tokens // 2,
            use_v2_kernel=False,
        )
        ctx.data_meta_buf.zero_()
        td_utils.nvshmem_barrier_all_on_stream(torch.cuda.current_stream())

        src_rows = inputs['send_data'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['send_data'][rank]
        in_splits_2d = torch.tensor(splits[rank], dtype=torch.int32, device=device).reshape(ranks, ne)
        out_buf = torch.zeros((max_tokens, token_stride), dtype=torch.bfloat16, device=device)

        mod.all_to_all_vdev_2d(
            ctx,
            input=src_rows.contiguous(),
            output=out_buf,
            in_splits=in_splits_2d,
            copy_to_symm_buffer=True,
            major_align=major_align,
            grid_size=grid_size,
            profiling=False,
        )
        torch.cuda.synchronize()

        outputs['recv_data'].copy_(out_buf)
        outputs['local_split_offset'].copy_(ctx.local_offset_buf)
        outputs['out_splits'].copy_(ctx.combine_splits_offsets[:nsplits])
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
    row = launch.get('row')
    if row not in ('D1', 'D4', 'D2'):
        raise ValueError(f'unsupported Triton-distributed MoE row {row!r}')

    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')
    td_common_ops = importlib.import_module('triton_dist.kernels.nvidia.common_ops')
    verify_pinned_module(td_common_ops, TD_COMMON_OPS_SHA256, 'triton_dist.kernels.nvidia.common_ops')

    if row == 'D1':
        _run_d1(rank, ranks, inputs, outputs, launch, torch, td_utils)
    elif row == 'D4':
        _run_d4(rank, ranks, inputs, outputs, launch, torch, td_utils)
    else:
        _run_d2(rank, ranks, inputs, outputs, launch, torch, td_utils)
