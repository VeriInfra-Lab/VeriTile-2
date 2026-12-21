"""Per-rank harness for protocol-1 GPU batch `tilescale-moe-ar-002` (Refs #197, #287, #2486, K-M.18 / K-M.22).

Supersedes `tilescale-moe-ar-001` (#2486, judgment `7901921374`), where all four rows
failed with `compile_error` (`Cannot find role for stmt: tirx.Bind` at
`multi_version_buffer_rewriter.cc:144` inside `moe_gather_ar_grouped_gemm_kernel`).
Resolves the TileScale `71e71457` compilation issues directly in
`bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py` (with zero source adapters) and in
this harness:
1. Inlines `gather_index[pid_m * BLOCK_M + i]` inside `T.Pipelined` / `T.Parallel` so no
   `tirx.Bind` statement is emitted inside the pipelined loop, and passes
   `pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}` when
   compiling both kernels.
2. Uses `"uint32"` / `torch.uint32` for `gemm_counter` passed to `T.atom_add` (matching
   `tl::ptx_atom_add_*` `const uint32_t *` in `atomic.h`) and casts `old_cnt` via
   `T.cast(old_cnt, "int32")` before comparing against `tiles_per_group - 1`.

Exercises all four TileScale D5 `moe_reduce_ar` rows on one H800 NVLink pair
(`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`, `launcher: tilescale`,
`repeats: 5`, `Exclusive pair: no`):

1. `moe_reduce_ar/exact`: deterministic exact-integer BF16 (`int8` in `[-1, 1]`
   cast to BF16 so every GEMM product, top-k sum, and 2-rank all-reduce output
   lies in `[-256, 256]` with zero BF16 rounding), 2 context-reused rounds.
2. `moe_reduce_ar/normal`: normal BF16 scaled by `0.125`, 2 context-reused rounds.
3. `moe_reduce_ar/negative_wrong_expert`: deterministic negative control permuting
   `expert_index` via `(e + 1) % num_experts`.
4. `moe_reduce_ar/negative_drop_peer_wait`: observational sync negative control
   dropping `T.wait_eq(topk_done_flag[rank, src_rank], 1, ...)` on an in-memory /
   temporary copy after verifying the exact unmodified repository source SHA-256.

Both positive cases and `negative_wrong_expert` keep exact byte-identical input
specifications and matching output shapes/dtypes/sentinels with already-passed
Triton-distributed counterpart batch `tilescale-moe-ar-xfe-001` (#2487, results
`ffd7a1a0`, 5/5 bit-identical, 0 ULP) so offline paired judging runs without
re-executing Triton-distributed.
"""
from hashlib import sha256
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

SUPERSEDES_BATCH = 'tilescale-moe-ar-001'
TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'

AR_SOURCE_REL = 'bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py'
AR_SOURCE_PATH = ROOT / AR_SOURCE_REL
AR_SOURCE_SHA256 = '26d0507e15f16ce99631b1f6a3639bd7e822ceb9e06e12d960b6dee4a1ff96d1'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**26

# Observational sync negative-control anchor verified against the pinned source.
AR_PEER_WAIT_BLOCK = (
    '                        T.wait_eq(\n'
    '                            topk_done_flag[rank, src_rank],\n'
    '                            1,\n'
    '                            scope="sys",\n'
    '                            semantics="acquire",\n'
    '                        )\n'
)

# Shared deterministic MoE all-reduce geometry paired with `tilescale-moe-ar-xfe-001` (#2487).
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
AR_BLOCK_M = 64
AR_BLOCK_N = 64
AR_BLOCK_K = 32
AR_ROUNDS = 2


class TileScaleMoEARCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def ar_sources():
    """Verify unmodified pinned `moe_reduce_ar.py` SHA-256 and build in-memory variants."""
    raw = AR_SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != AR_SOURCE_SHA256:
        raise ValueError(f'{AR_SOURCE_REL} SHA-256 differs from pinned {AR_SOURCE_SHA256}')
    text = raw.decode('utf-8')
    if text.count(AR_PEER_WAIT_BLOCK) != 1:
        raise ValueError(f'{AR_SOURCE_REL} missing expected topk_done_flag wait anchor')
    return {
        'control': raw,
        'wrong_expert': raw,
        'drop_peer_wait': text.replace(AR_PEER_WAIT_BLOCK, '                        pass\n', 1).encode('utf-8'),
    }


def logical_chosen_experts():
    """Balanced deterministic routing for `AR_NTOKENS_LOGICAL x AR_TOPK`: each expert appears 4 times."""
    return [[(tok + slot) % AR_NUM_EXPERTS for slot in range(AR_TOPK)] for tok in range(AR_NTOKENS_LOGICAL)]


def build_ar_routing_indices(wrong_expert=False):
    """Build deterministic `(gather_index, expert_index)` matching `logical_chosen_experts()`."""
    logical = logical_chosen_experts()
    flat_experts = []
    for row in logical:
        for _ in range(AR_TOK_REPEAT):
            flat_experts.extend(row)
    assert len(flat_experts) == AR_M
    gather_index = []
    expert_index = []
    for expert in range(AR_NUM_EXPERTS):
        rows = [idx for idx, eid in enumerate(flat_experts) if eid == expert]
        if len(rows) % AR_BLOCK_M != 0:
            raise ValueError(f'expert {expert} row count {len(rows)} not divisible by {AR_BLOCK_M}')
        gather_index.extend(rows)
        mapped = (expert + 1) % AR_NUM_EXPERTS if wrong_expert else expert
        expert_index.extend([mapped] * (len(rows) // AR_BLOCK_M))
    return gather_index, expert_index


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
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    ar_vars = ar_sources()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    # Shared inputs byte-identical to tilescale-moe-ar-001 and already-passed tilescale-moe-ar-xfe-001 (#2487).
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

    def make_ar(test_id, variant, input_cast, input_scale, inputs):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'moe_reduce_ar',
                'variant': variant,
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
                'block_m': AR_BLOCK_M,
                'block_n': AR_BLOCK_N,
                'block_k': AR_BLOCK_K,
                'rounds': AR_ROUNDS,
                'input_cast': input_cast,
                'input_scale': input_scale,
                'tilescale': TILESCALE_PIN,
                'source_sha256': sha256(ar_vars[variant]).hexdigest(),
                'modules_sha256': mod_sha,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [AR_NTOKENS, AR_N], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': SUPERSEDES_BATCH,
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
        },
        'timeout_s': 1800,
        'notes': [
            'Refs #197, #287, #2486 (K-M.18 / K-M.22, superseding tilescale-moe-ar-001): protocol-1 distributed batch for TileScale D5 moe_reduce_ar on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test, 2 context-reused rounds per repeat).',
            'Fixes the #2486 compile_error (tirx.Bind inside T.Pipelined in moe_gather_ar_grouped_gemm_kernel at multi_version_buffer_rewriter.cc:144) and TileScale 71e71457 T.atom_add uint32 typing directly in bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py with zero source adapters, plus pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True} and torch.uint32 gemm_counter in harness.py.',
            'Exclusive pair: no (no timing measurements, small tensors; may share a partially occupied NVLink pair per owner list 63 item 5).',
            'Paired offline judging runs against already-passed Triton-distributed counterpart tilescale-moe-ar-xfe-001 (#2487, results ffd7a1a0, 5/5 bit-identical, 0 ULP) on byte-identical inputs via experiments/interp_gpu/batches/tilescale-moe-ar-002/judge.py --triton-dist-bundle without re-running tilescale-moe-ar-xfe-001.',
            'Pre-run predictions: moe_reduce_ar/exact -> pass bit-for-bit (0 ULP, exact integer sums in [-256, 256]) and agree with d5_moe_reduce_ar/exact; moe_reduce_ar/normal -> pass and agree with d5_moe_reduce_ar/normal within protocol gate and <= 2 BF16 ULP; moe_reduce_ar/negative_wrong_expert -> deterministic expected_mismatch on 5/5 repeats (flaky rejected); moe_reduce_ar/negative_drop_peer_wait -> observational sync negative control (expected_mismatch or no_trigger; 0/5 does not prove race freedom).',
            'TileScale moe_reduce_ar cites A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st/T.wait_eq on topk_done_flag; DL-03 platform evidence and A8 link checks are enforced by judge.py.',
        ],
        'tests': [
            make_ar('moe_reduce_ar/exact', 'control', 'bf16', 1.0, [ar_exact_x, ar_exact_w]),
            make_ar('moe_reduce_ar/normal', 'control', 'none', 0.125, [ar_normal_x, ar_normal_w]),
            make_ar('moe_reduce_ar/negative_wrong_expert', 'wrong_expert', 'bf16', 1.0, [ar_exact_x, ar_exact_w]),
            make_ar('moe_reduce_ar/negative_drop_peer_wait', 'drop_peer_wait', 'bf16', 1.0, [ar_exact_x, ar_exact_w]),
        ],
    }


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {TILESCALE_PIN}')


def runtime():
    pins = json.loads((HERE / 'modules.json').read_text())
    loaded = (
        importlib.import_module('tilelang'),
        importlib.import_module('tilelang.jit'),
        importlib.import_module('tilelang.distributed'),
        importlib.import_module('tilelang.distributed.allocator'),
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
    return (
        modules['tilelang'],
        modules['tilelang.distributed.host'],
        modules['tilelang.distributed.topology'],
    )


def _load_module_from_path(path, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _load_variant_module(variant, source_bytes, mod_name):
    """Load unmodified `moe_reduce_ar.py` directly or load mutated variant from a temporary copy."""
    if variant in ('control', 'wrong_expert'):
        return _load_module_from_path(AR_SOURCE_PATH, mod_name), None
    tmp = tempfile.TemporaryDirectory()
    path = Path(tmp.name) / AR_SOURCE_PATH.name
    path.write_bytes(source_bytes)
    return _load_module_from_path(path, mod_name), tmp


def _compile_or_init(tilelang_mod, group, allocator, maybe_kernel, label):
    try:
        if hasattr(maybe_kernel, 'initialize'):
            kernel = maybe_kernel
        else:
            pass_configs = {tilelang_mod.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
            kernel = tilelang_mod.compile(
                maybe_kernel,
                compile_once=True,
                compile_group=group,
                pass_configs=pass_configs,
            )
        if hasattr(kernel, 'initialize'):
            kernel.initialize(allocator=allocator)
        return kernel
    except Exception as exc:
        raise TileScaleMoEARCompileError(f'{label} compilation or initialization failed') from exc


def _validate_common(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'tilescale-moe-ar-002 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('tilescale-moe-ar-002 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch.get('modules_sha256') != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')
    if launch.get('kernel') != 'moe_reduce_ar':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}; expected 'moe_reduce_ar'")


def _run_ar(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variants = ar_sources()
    variant = launch.get('variant')
    if variant not in variants or sha256(variants[variant]).hexdigest() != launch.get('source_sha256'):
        raise ValueError('moe_reduce_ar source SHA-256 mismatch')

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
    block_m = int(launch['block_m'])
    block_n = int(launch['block_n'])
    block_k = int(launch['block_k'])
    rounds = int(launch['rounds'])
    scale = float(launch['input_scale'])
    M = ntokens * topk

    if ntokens != ntokens_logical * tok_repeat or n_dim != n_logical * col_repeat:
        raise ValueError('moe_reduce_ar logical-to-physical geometry mismatch')
    if set(inputs.keys()) != {'x_logical', 'w_logical'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected inputs/outputs for moe_reduce_ar')
    if tuple(inputs['x_logical'].shape) != (ranks, ntokens_logical, topk, k_dim):
        raise ValueError('moe_reduce_ar x_logical shape mismatch')
    if tuple(inputs['w_logical'].shape) != (ranks, num_experts, k_dim, n_logical):
        raise ValueError('moe_reduce_ar w_logical shape mismatch')
    if tuple(outputs['output'].shape) != (ntokens, n_dim):
        raise ValueError('moe_reduce_ar output shape mismatch')
    if tuple(outputs['topology'].shape) != (4,):
        raise ValueError('moe_reduce_ar topology shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    tmp_dir = None
    try:
        mod, tmp_dir = _load_variant_module(variant, variants[variant], 'ts_moe_ar_002')
        try:
            prod_raw = mod.moe_gather_ar_grouped_gemm_kernel(
                M, n_dim, k_dim, num_experts, n_chunks, block_m, block_n, block_k,
            )
            cons_raw = mod.reduce_topk_allreduce_kernel(
                ntokens=ntokens,
                N=n_dim,
                WORLD_SIZE=ranks,
                N_CHUNKS=n_chunks,
                TOPK=topk,
                BLOCK_M=1,
                BLOCK_N=n_dim // n_chunks,
            )
        except Exception as exc:
            raise TileScaleMoEARCompileError('moe_reduce_ar factory failed') from exc
        prod_k = _compile_or_init(tilelang_mod, group, allocator, prod_raw, 'moe_gather_ar_grouped_gemm_kernel')
        cons_k = _compile_or_init(tilelang_mod, group, allocator, cons_raw, 'reduce_topk_allreduce_kernel')

        # Symmetric heap allocations in identical order across both ranks.
        topk_done_flag = tilelang_mod.tensor((ranks, ranks), torch.int32, allocator=allocator).zero_()
        symm_reduce_buffer = tilelang_mod.tensor((ntokens, n_dim), torch.bfloat16, allocator=allocator).zero_()
        symm_output_buffer = tilelang_mod.tensor((ntokens, n_dim), torch.bfloat16, allocator=allocator).zero_()
        gemm_counter = torch.zeros((max(8, n_chunks),), dtype=torch.uint32, device='cuda')
        gemm_done_flag = torch.zeros((max(8, n_chunks),), dtype=torch.int32, device='cuda')
        reduce_stream = torch.cuda.Stream(priority=-1)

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

        gather_list, expert_list = build_ar_routing_indices(wrong_expert=(variant == 'wrong_expert'))
        gather_index = torch.tensor(gather_list, dtype=torch.int32, device='cuda')
        expert_index = torch.tensor(expert_list, dtype=torch.int32, device='cuda')

        grouped_gemm_out = torch.empty((M, n_dim), dtype=torch.bfloat16, device='cuda')

        torch.cuda.synchronize()
        dist.barrier(group)

        for round_idx in range(rounds):
            x_round = torch.zeros_like(x_full) if round_idx < rounds - 1 else x_full
            current_stream = torch.cuda.current_stream()
            # Repaired D5 host reset order: zero counters/flags and barrier
            # BEFORE reduce_stream.wait_stream(current_stream).
            gemm_counter.zero_()
            gemm_done_flag.zero_()
            topk_done_flag.zero_()
            torch.cuda.synchronize()
            dist.barrier(group)
            reduce_stream.wait_stream(current_stream)

            prod_k(
                x_round, w_full, grouped_gemm_out,
                gather_index, expert_index,
                gemm_counter[:n_chunks], gemm_done_flag[:n_chunks],
            )
            with torch.cuda.stream(reduce_stream):
                cons_k(
                    grouped_gemm_out, symm_reduce_buffer, symm_output_buffer,
                    gemm_done_flag[:n_chunks], topk_done_flag,
                )
            current_stream.wait_stream(reduce_stream)
            torch.cuda.synchronize()
            dist.barrier(group)

        outputs['output'].copy_(symm_output_buffer)
        fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
        variant_code = {'control': 1, 'wrong_expert': 2, 'drop_peer_wait': 3}[variant]
        outputs['topology'].copy_(
            torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
        )
        torch.cuda.synchronize()
        dist.barrier(group)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
        allocator.close()


def run(rank, ranks, inputs, outputs, launch):
    _validate_common(rank, ranks, launch)

    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        _run_ar(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
    finally:
        dist.destroy_process_group()
