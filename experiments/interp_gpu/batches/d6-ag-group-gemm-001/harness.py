"""Per-rank harness for protocol-1 GPU batch `d6-ag-group-gemm-001` (Issue #1943).

Runs the full host entry (`create_ag_group_gemm_context` + `ag_group_gemm`:
routing kernels `calc_sorted_gather_index_kernel` and
`threadblock_swizzle_ag_moe_kernel`, gather, and grouped-GEMM consumer
`kernel_consumer_m_parallel_scatter_group_gemm`) of:

- `variant == "original"`:
  `bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py` (unmodified
  vendored copy of `Triton-distributed@7908e4ea`).
- `variant == "repaired"`:
  `bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py`
  (payload gathered synchronously on the compute stream before the indexed
  GEMM; `BLOCK_K ∤ K` rejected on line 441).
- `variant == "repaired_refusal"`:
  `bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py` invoked
  with `BLOCK_K ∤ K` to verify the host guard rejects the launch cleanly before
  routing or consumer kernel submission.

Every vendored D6 file and every imported pinned `triton_dist` module at
`7908e4ea` is verified against its exact SHA-256 digest before launch.
"""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[4]

D6_ORIG_PATH = ROOT / 'bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py'
D6_ORIG_SHA256 = '1cd2b4c722ae0c91643634c152a7616651052a6f395e236e97cbeccc7362074e'
D6_UPSTREAM_BODY_SHA256 = 'b8e743943486dd1b73f5eeec599d1242510ec29ea95e9ace13233cf9af963b3a'

D6_FIXED_PATH = ROOT / 'bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py'
D6_FIXED_SHA256 = '221cad86eed14aace295b8e360bee8a232aa524daa1f44875c973a54f120f935'

UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
COMMON_OPS_SHA256 = 'a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979'
ALLGATHER_SHA256 = 'cc307dad7c15462897158bf2600632c7795dca820393dd7555aae5ab33ba99c7'
SWIZZLE_SHA256 = '3c410b39955401dd862d757281191962eb8f08cb5ef8a23a04acfd101f46a81f'

EXPECTED_REFUSAL_SUBSTRING = 'BLOCK_K must divide K'
_VERSION_RE = re.compile(r'^\s*(\d+)\.(\d+)')

EXPECTED_LAUNCH_KEYS = frozenset({
    'row', 'variant', 'ntokens_per_rank', 'N_per_rank', 'K', 'num_experts',
    'topk', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'GROUP_SIZE_M', 'stages',
    'num_warps', 'input_cast',
})


def verify_pinned_file(path, expected_sha256, label):
    """Verify the exact SHA-256 of a vendored source file before loading it."""
    path = Path(path)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}'
        )
    return path


def verify_stripped_body(path, expected_sha256, label):
    """Verify the SHA-256 of a vendored file after its 3-line attribution header."""
    text = Path(path).read_text(encoding='utf-8')
    parts = text.split('\n', 3)
    if len(parts) < 4:
        raise ValueError(f'{label} missing 3-line attribution header')
    actual = sha256(parts[3].encode('utf-8')).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'{label} upstream body SHA-256 mismatch: expected {expected_sha256}, got {actual}'
        )
    return actual


def verify_pinned_module(module, expected_sha256, label):
    """Verify the installed module source file matches Triton-distributed 7908e4ea."""
    path = Path(module.__file__)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'installed {label} differs from Triton-distributed 7908e4ea: '
            f'expected {expected_sha256}, got {actual}'
        )
    return actual


def load_vendored_d6(variant):
    """Verify SHA-256 pin(s) and load the vendored original or repaired D6 module."""
    if variant == 'original':
        path = verify_pinned_file(D6_ORIG_PATH, D6_ORIG_SHA256, 'D6 original source')
        verify_stripped_body(path, D6_UPSTREAM_BODY_SHA256, 'D6 original source')
        mod_name = 'd6_ag_group_gemm_001_original'
    elif variant in ('repaired', 'repaired_refusal'):
        path = verify_pinned_file(D6_FIXED_PATH, D6_FIXED_SHA256, 'D6 repaired source')
        mod_name = 'd6_ag_group_gemm_001_repaired'
    else:
        raise ValueError(f'unsupported D6 variant: {variant!r}')

    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {variant}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def parse_version_major_minor(version_str):
    match = _VERSION_RE.match(str(version_str))
    if not match:
        return -1, -1
    return int(match.group(1)), int(match.group(2))


def _cdiv(a, b):
    return (a + b - 1) // b


class _KernelCallCounter:
    """Transparent Triton JIT proxy that counts launches without altering arguments."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.count = 0

    def __getitem__(self, grid):
        launcher = self._kernel[grid]

        def wrapped(*args, **kwargs):
            self.count += 1
            return launcher(*args, **kwargs)

        return wrapped

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def _validate_single_node_env(rank, ranks):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'D6 batch requires ranks == 2 and rank in (0, 1) (got rank={rank}, ranks={ranks})')
    local_world = int(os.environ['LOCAL_WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if local_world != ranks or local_rank != rank:
        raise ValueError(
            f'D6 batch expects single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK '
            f'(got local_rank={local_rank}, local_world={local_world}, rank={rank}, ranks={ranks})'
        )


def _validate_launch_and_tensors(torch, rank, ranks, inputs, outputs, launch):
    _validate_single_node_env(rank, ranks)
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected D6 launch keys: {sorted(launch.keys())}')
    if launch['row'] != 'D6':
        raise ValueError(f"unexpected D6 launch row marker: {launch['row']!r}")
    variant = launch['variant']
    if variant not in ('original', 'repaired', 'repaired_refusal'):
        raise ValueError(f'unsupported D6 variant: {variant!r}')
    if launch['input_cast'] != 'fp16':
        raise ValueError(f"unsupported D6 input_cast: {launch['input_cast']!r}")

    dims = {
        k: launch[k]
        for k in ('ntokens_per_rank', 'N_per_rank', 'K', 'num_experts', 'topk',
                  'BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'GROUP_SIZE_M', 'stages', 'num_warps')
    }
    if any(type(v) is not int or v <= 0 for v in dims.values()):
        raise ValueError(f'D6 launch parameters must be positive integers: {dims}')

    ntokens_per_rank = dims['ntokens_per_rank']
    n_per_rank = dims['N_per_rank']
    k_dim = dims['K']
    num_experts = dims['num_experts']
    topk = dims['topk']
    block_m = dims['BLOCK_M']
    block_k = dims['BLOCK_K']

    if variant == 'repaired_refusal' and k_dim % block_k == 0:
        raise ValueError(f'refusal test requires BLOCK_K not dividing K (got K={k_dim}, BLOCK_K={block_k})')
    if variant != 'repaired_refusal' and k_dim % block_k != 0:
        raise ValueError(f'execution test requires BLOCK_K dividing K (got K={k_dim}, BLOCK_K={block_k})')

    ntokens = ntokens_per_rank * ranks
    m_total = ntokens * topk
    ntiles_pad_approx = _cdiv(m_total, block_m) + num_experts

    a_all = inputs['A']
    b_all = inputs['B']
    topk_ids = inputs['topk_ids']
    if (tuple(a_all.shape) != (ranks, ntokens_per_rank, k_dim)
            or a_all.dtype != torch.int8 or not a_all.is_contiguous()):
        raise ValueError(f'A must be contiguous int8 of shape {(ranks, ntokens_per_rank, k_dim)}')
    if (tuple(b_all.shape) != (ranks, num_experts, k_dim, n_per_rank)
            or b_all.dtype != torch.int8 or not b_all.is_contiguous()):
        raise ValueError(f'B must be contiguous int8 of shape {(ranks, num_experts, k_dim, n_per_rank)}')
    if (tuple(topk_ids.shape) != (ntokens, topk)
            or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous()):
        raise ValueError(f'topk_ids must be contiguous int32 of shape {(ntokens, topk)}')

    if variant == 'repaired_refusal':
        refusal = outputs['refusal']
        if tuple(refusal.shape) != (9,) or refusal.dtype != torch.int32 or not refusal.is_contiguous():
            raise ValueError('refusal output must be contiguous int32 of shape (9,)')
    else:
        expected_out = {
            'c': ((m_total, n_per_rank), torch.float16),
            'sorted_token_ids': ((ntiles_pad_approx * block_m,), torch.int32),
            'expert_ids': ((ntiles_pad_approx,), torch.int32),
            'tiled_m': ((ntiles_pad_approx,), torch.int32),
            'ntiles': ((1,), torch.int32),
            'launch_mode': ((8,), torch.int32),
        }
        for name, (shape, dtype) in expected_out.items():
            t = outputs[name]
            if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
                raise ValueError(f'output {name} must be contiguous {dtype} of shape {shape}')

    return dims, ntokens, m_total, ntiles_pad_approx


def _say(rank, text):
    print(f'd6-ag-group-gemm-001 rank {rank}: {text}', flush=True)


def run(rank, ranks, inputs, outputs, launch):
    """Execute one D6 original, repaired, or expected-refusal case on this rank."""
    import torch
    import triton
    import triton_dist.utils as td_utils
    import triton_dist.kernels.nvidia.common_ops as common_ops
    import triton_dist.kernels.nvidia.allgather as ag_mod
    import triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton as swizzle_mod

    dims, ntokens, m_total, ntiles_pad_approx = _validate_launch_and_tensors(
        torch, rank, ranks, inputs, outputs, launch
    )
    variant = launch['variant']

    verify_pinned_module(td_utils, UTILS_SHA256, 'triton_dist/utils.py')
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, 'triton_dist/kernels/nvidia/common_ops.py')
    verify_pinned_module(ag_mod, ALLGATHER_SHA256, 'triton_dist/kernels/nvidia/allgather.py')
    verify_pinned_module(
        swizzle_mod, SWIZZLE_SHA256, 'triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py'
    )
    d6_mod = load_vendored_d6(variant)

    device = inputs['A'].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError(
                f'D6 runtime rank/world disagrees with launcher: '
                f'got ({group.rank()}, {group.size()}), expected ({rank}, {ranks})'
            )

        ctx = d6_mod.create_ag_group_gemm_context(
            max_ntokens=ntokens,
            N_per_rank=dims['N_per_rank'],
            K=dims['K'],
            num_experts=dims['num_experts'],
            topk=dims['topk'],
            dtype=torch.float16,
            rank=rank,
            num_ranks=ranks,
            num_local_ranks=ranks,
            BLOCK_SIZE_M=dims['BLOCK_M'],
            BLOCK_SIZE_N=dims['BLOCK_N'],
            BLOCK_SIZE_K=dims['BLOCK_K'],
            GROUP_SIZE_M=dims['GROUP_SIZE_M'],
            stages=dims['stages'],
            num_warps=dims['num_warps'],
        )

        a_local = inputs['A'][rank].to(torch.float16).contiguous()
        b_local = inputs['B'][rank].to(torch.float16).contiguous()
        full_topk_ids = inputs['topk_ids'].contiguous()

        orig_sort = d6_mod.sort_topk_ids_align_block_size
        orig_consumer = d6_mod.kernel_consumer_m_parallel_scatter_group_gemm
        sort_records = []
        consumer_counter = _KernelCallCounter(orig_consumer)

        def observed_sort(*args, **kwargs):
            result = orig_sort(*args, **kwargs)
            sort_records.append(result)
            return result

        d6_mod.sort_topk_ids_align_block_size = observed_sort
        d6_mod.kernel_consumer_m_parallel_scatter_group_gemm = consumer_counter
        try:
            if variant == 'repaired_refusal':
                refused = 0
                is_value_error = 0
                message_matches = 0
                try:
                    d6_mod.ag_group_gemm(a_local, b_local, ctx, full_topk_ids)
                    torch.cuda.synchronize()
                except Exception as err:  # intentional capture for expected-refusal test
                    refused = 1
                    is_value_error = 1 if isinstance(err, ValueError) else 0
                    message_matches = 1 if EXPECTED_REFUSAL_SUBSTRING in str(err) else 0
                record = [
                    int(rank),
                    int(ranks),
                    int(refused),
                    int(is_value_error),
                    int(message_matches),
                    int(len(sort_records)),
                    int(consumer_counter.count),
                    int(dims['K']),
                    int(dims['BLOCK_K']),
                ]
                outputs['refusal'].copy_(torch.tensor(record, dtype=torch.int32, device=device))
                _say(rank, f'variant={variant} refusal={record}')
                return

            c_out = d6_mod.ag_group_gemm(a_local, b_local, ctx, full_topk_ids)
            torch.cuda.synchronize()
        finally:
            d6_mod.sort_topk_ids_align_block_size = orig_sort
            d6_mod.kernel_consumer_m_parallel_scatter_group_gemm = orig_consumer

        if len(sort_records) != 1:
            raise RuntimeError(f'expected 1 routing sort call, observed {len(sort_records)}')
        if consumer_counter.count != 1:
            raise RuntimeError(f'expected 1 consumer kernel launch, observed {consumer_counter.count}')

        sorted_gather_index, expert_idx, tiled_m, _seg_start, _seg_end, ntiles_gpu = sort_records[0]
        ntiles_val = int(ntiles_gpu.reshape(-1)[0].item())
        if not (0 <= ntiles_val <= ntiles_pad_approx):
            raise RuntimeError(f'observed ntiles={ntiles_val} out of bounds [0, {ntiles_pad_approx}]')
        m_pad = ntiles_val * dims['BLOCK_M']
        if m_pad > outputs['sorted_token_ids'].numel():
            raise RuntimeError(f'observed M_pad={m_pad} exceeds output buffer {outputs["sorted_token_ids"].numel()}')

        # Copy only the written active prefixes so unwritten torch.empty tails keep the deterministic sentinel.
        outputs['c'].copy_(c_out)
        if m_pad > 0:
            outputs['sorted_token_ids'][:m_pad].copy_(sorted_gather_index.reshape(-1)[:m_pad])
        if ntiles_val > 0:
            outputs['expert_ids'][:ntiles_val].copy_(expert_idx.reshape(-1)[:ntiles_val])
            outputs['tiled_m'][:ntiles_val].copy_(tiled_m.reshape(-1)[:ntiles_val])
        outputs['ntiles'].copy_(ntiles_gpu.reshape(1))

        triton_major, triton_minor = parse_version_major_minor(triton.__version__)
        support_coop = 1 if bool(td_utils.support_launch_cooperative_grid()) else 0
        options_dict = dict(td_utils.launch_cooperative_grid_options())
        options_coop = 1 if options_dict.get('launch_cooperative_grid') is True else 0
        ag_method_val = int(getattr(ctx.all_gather_method, 'value', -1))
        variant_code = 0 if variant == 'original' else 1
        launch_mode = [
            int(rank),
            int(ranks),
            ag_method_val,
            variant_code,
            int(triton_major),
            int(triton_minor),
            support_coop,
            options_coop,
        ]
        outputs['launch_mode'].copy_(torch.tensor(launch_mode, dtype=torch.int32, device=device))
        _say(
            rank,
            f'variant={variant} M={m_total} N={dims["N_per_rank"]} K={dims["K"]} '
            f'ntiles={ntiles_val} launch_mode={launch_mode}',
        )
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()
