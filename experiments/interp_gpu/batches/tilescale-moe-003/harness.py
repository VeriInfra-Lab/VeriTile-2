"""Per-rank harness for protocol-1 GPU batch `tilescale-moe-003` (Refs #197, #2362, #2396, K-M.18).

Supersedes `tilescale-moe-002` (#2393) with three harness-only repairs while keeping
all pinned TileScale sources in `bench/tilelang/moe/` unmodified:
- D2 (`all_to_all_vdev_2d_offset`): disables PEP 563 (`from __future__ import annotations`)
  in the harness's temporary load copy so `T.Tensor((max_tokens, token_stride), dtype)`
  evaluates eagerly in the enclosing factory frame before `@T.prim_func` runs.
- D4 (`moe_reduce_rs`): strips the misplaced inner `@tilelang.jit` stacked above
  `@T.prim_func` in the harness's temporary load copy so both factories return their
  `PrimFunc` directly for `tilelang.compile(..., compile_once=True, compile_group=group)`.
- D1 (`all_to_all_single_2d/negative_wrong_slot`): synchronizes on `sync_flags[1 - pid]`
  to match the swapped slot `recv_buf[(1 - pid) * MAX_M + row]`, eliminating the
  cross-rank read/write race so the deterministic negative control is 100% repeatable.

Exercises the three landed TileScale MoE kernels on one H800 NVLink pair
(`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`, `launcher: tilescale`):

1. `all_to_all_single_2d` (K-M.14/K-M.15, `#193`/`#194`):
   `bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py`
   - `all_to_all_single_2d/exact`: asymmetric exact-integer BF16 splits `[[2, 5], [3, 1]]`
   - `all_to_all_single_2d/normal_zero_split`: BF16 normal + zero-split `[[1, 4], [6, 0]]`
   - `all_to_all_single_2d/negative_wrong_slot`: deterministic negative control swapping
     both `sync_flags[pid]` -> `sync_flags[1 - pid]` and
     `recv_buf[pid * MAX_M + row, 0]` -> `recv_buf[(1 - pid) * MAX_M + row, 0]`
   - `all_to_all_single_2d/negative_drop_wait`: observational sync negative control
     dropping `T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")`

2. `moe_reduce_rs` (K-M.16/K-M.17, `#195`/`#196`):
   `bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py`
   - `moe_reduce_rs/exact`: exact-integer BF16 (`[-1, 1]` dot products in `[-256, 256]`),
     2 context-reused rounds (`M=1024, ntokens=512, topk=2, E=4, K=64, N=128`)
   - `moe_reduce_rs/normal`: normal BF16 scaled by `0.125`, 2 context-reused rounds
   - `moe_reduce_rs/negative_wrong_expert`: deterministic negative control shifting
     `expert_index` by `(e + 1) % E`
   - `moe_reduce_rs/negative_drop_peer_wait`: observational sync negative control
     dropping `T.wait_eq(symm_ready[rank, src_rank], 1, scope="sys", semantics="acquire")`

3. `all_to_all_vdev_2d_offset` (K-M.19/K-M.20, `#284`/`#285`):
   `bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py`
   - `all_to_all_vdev_2d_offset/exact_flat`: asymmetric exact-integer BF16 splits
     `[[1, 2, 0, 1], [2, 0, 1, 1]]`, `major_align=1`
   - `all_to_all_vdev_2d_offset/aligned4_normal`: BF16 normal with `major_align=4`
   - `all_to_all_vdev_2d_offset/negative_wrong_splits`: deterministic negative control
     using permuted splits `[[2, 1, 1, 0], [0, 2, 1, 1]]`

All six positive cases share byte-identical input specifications and matching output
shapes/dtypes with the Triton-distributed counterpart batch `tilescale-moe-xfe-001`.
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

TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'

A2A_SOURCE_REL = 'bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py'
A2A_SOURCE_PATH = ROOT / A2A_SOURCE_REL
A2A_SOURCE_SHA256 = '5e172ed470124f946b2dd64072346b953c7604d25028433b4ae56fde4e6ce9ca'

RS_SOURCE_REL = 'bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py'
RS_SOURCE_PATH = ROOT / RS_SOURCE_REL
RS_SOURCE_SHA256 = '62e5253d14d28650faa7e7fa12dc45919542a4096e5932f1931570deea38440b'

VDEV_SOURCE_REL = 'bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py'
VDEV_SOURCE_PATH = ROOT / VDEV_SOURCE_REL
VDEV_SOURCE_SHA256 = 'b077634eb3bf3fabc55a054002239fe1843b9208a8da08bce2af1072102a3d59'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**26

# Mutation and load-adapter anchors verified against the pinned repository sources.
A2A_WAIT_LINE = '                T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")\n'
A2A_WRONG_SLOT_WAIT_LINE = '                T.wait_eq(sync_flags[1 - pid], 1, scope="sys", semantics="acquire")\n'
A2A_SLOT_LINE = '                    T.address_of(recv_buf[pid * MAX_M + row, 0]),\n'
A2A_WRONG_SLOT_LINE = '                    T.address_of(recv_buf[(1 - pid) * MAX_M + row, 0]),\n'

RS_PEER_WAIT_BLOCK = (
    '                        T.wait_eq(\n'
    '                            symm_ready[rank, src_rank],\n'
    '                            1,\n'
    '                            scope="sys",\n'
    '                            semantics="acquire",\n'
    '                        )\n'
)
RS_INNER_JIT_ANCHOR = '    @tilelang.jit\n    @T.prim_func\n'
RS_INNER_JIT_ADAPTED = '    # harness: compile PrimFunc via tilelang.compile\n    @T.prim_func\n'

VDEV_FUTURE_ANNOTATIONS_LINE = 'from __future__ import annotations\n'
VDEV_FUTURE_ANNOTATIONS_ADAPTED = '# harness: eager annotations for TileScale T.prim_func\n'

# Shared deterministic MoE geometries paired with `tilescale-moe-xfe-001`.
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
RS_BLOCK_M = 64
RS_BLOCK_N = 64
RS_BLOCK_K = 32
RS_ROUNDS = 2

VDEV_SPLITS_POSITIVE = [[1, 2, 0, 1], [2, 0, 1, 1]]
VDEV_SPLITS_WRONG = [[2, 1, 1, 0], [0, 2, 1, 1]]
VDEV_NE = 2
VDEV_TOKEN_STRIDE = 64
VDEV_MAX_TOKENS = 16
VDEV_NUM_CTAS = 2


class TileScaleMoECompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def a2a_sources():
    raw = A2A_SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != A2A_SOURCE_SHA256:
        raise ValueError(f'{A2A_SOURCE_REL} SHA-256 differs from pinned {A2A_SOURCE_SHA256}')
    text = raw.decode('utf-8')
    if text.count(A2A_WAIT_LINE) != 1 or text.count(A2A_SLOT_LINE) != 1:
        raise ValueError(f'{A2A_SOURCE_REL} missing expected wait or recv_buf slot anchor')
    wrong_slot_text = text.replace(A2A_WAIT_LINE, A2A_WRONG_SLOT_WAIT_LINE, 1).replace(
        A2A_SLOT_LINE, A2A_WRONG_SLOT_LINE, 1
    )
    return {
        'control': raw,
        'wrong_slot': wrong_slot_text.encode('utf-8'),
        'drop_wait': text.replace(A2A_WAIT_LINE, '                pass\n', 1).encode('utf-8'),
    }


def rs_sources():
    raw = RS_SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != RS_SOURCE_SHA256:
        raise ValueError(f'{RS_SOURCE_REL} SHA-256 differs from pinned {RS_SOURCE_SHA256}')
    text = raw.decode('utf-8')
    if text.count(RS_PEER_WAIT_BLOCK) != 1:
        raise ValueError(f'{RS_SOURCE_REL} missing expected symm_ready wait anchor')
    if text.count(RS_INNER_JIT_ANCHOR) != 2:
        raise ValueError(f'{RS_SOURCE_REL} missing expected inner @tilelang.jit anchors')
    return {
        'control': raw,
        'wrong_expert': raw,
        'drop_peer_wait': text.replace(RS_PEER_WAIT_BLOCK, '                        pass\n', 1).encode('utf-8'),
    }


def vdev_sources():
    raw = VDEV_SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != VDEV_SOURCE_SHA256:
        raise ValueError(f'{VDEV_SOURCE_REL} SHA-256 differs from pinned {VDEV_SOURCE_SHA256}')
    text = raw.decode('utf-8')
    if text.count(VDEV_FUTURE_ANNOTATIONS_LINE) != 1:
        raise ValueError(f'{VDEV_SOURCE_REL} missing expected future annotations anchor')
    return {
        'control': raw,
        'wrong_splits': raw,
    }


def _adapt_rs_source(source_bytes):
    """Remove inner `@tilelang.jit` stacked over `@T.prim_func` in the temp load copy."""
    text = source_bytes.decode('utf-8')
    if text.count(RS_INNER_JIT_ANCHOR) != 2:
        raise ValueError(f'{RS_SOURCE_REL} missing expected inner @tilelang.jit anchors')
    return text.replace(RS_INNER_JIT_ANCHOR, RS_INNER_JIT_ADAPTED).encode('utf-8')


def _adapt_vdev_source(source_bytes):
    """Disable PEP 563 deferred annotations in the temp load copy for `@T.prim_func`."""
    text = source_bytes.decode('utf-8')
    if text.count(VDEV_FUTURE_ANNOTATIONS_LINE) != 1:
        raise ValueError(f'{VDEV_SOURCE_REL} missing expected future annotations anchor')
    return text.replace(VDEV_FUTURE_ANNOTATIONS_LINE, VDEV_FUTURE_ANNOTATIONS_ADAPTED, 1).encode('utf-8')


def logical_chosen_experts():
    """Balanced deterministic routing for `RS_NTOKENS_LOGICAL x RS_TOPK`: each expert appears 4 times."""
    return [[(tok + slot) % RS_NUM_EXPERTS for slot in range(RS_TOPK)] for tok in range(RS_NTOKENS_LOGICAL)]


def build_rs_routing_indices(wrong_expert=False):
    """Build deterministic `(gather_index, expert_index)` matching `logical_chosen_experts()`."""
    logical = logical_chosen_experts()
    flat_experts = []
    for row in logical:
        for _ in range(RS_TOK_REPEAT):
            flat_experts.extend(row)
    assert len(flat_experts) == RS_M
    gather_index = []
    expert_index = []
    for expert in range(RS_NUM_EXPERTS):
        rows = [idx for idx, eid in enumerate(flat_experts) if eid == expert]
        if len(rows) % RS_BLOCK_M != 0:
            raise ValueError(f'expert {expert} row count {len(rows)} not divisible by {RS_BLOCK_M}')
        gather_index.extend(rows)
        mapped = (expert + 1) % RS_NUM_EXPERTS if wrong_expert else expert
        expert_index.extend([mapped] * (len(rows) // RS_BLOCK_M))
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
    a2a_vars = a2a_sources()
    rs_vars = rs_sources()
    vdev_vars = vdev_sources()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    # Shared inputs across TileScale (`tilescale-moe-003`) and Triton-dist (`tilescale-moe-xfe-001`).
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

    def make_a2a(test_id, variant, splits, input_cast, tokens_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'all_to_all_single_2d',
                'variant': variant,
                'world_size': 2,
                'max_m': 8,
                'hidden_dim': 128,
                'num_sm': 2,
                'threads': 128,
                'splits': splits,
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'source_sha256': sha256(a2a_vars[variant]).hexdigest(),
                'modules_sha256': mod_sha,
            },
            'inputs': [tokens_spec],
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [16, 128], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 240,
        }

    def make_rs(test_id, variant, input_cast, input_scale, inputs):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'moe_reduce_rs',
                'variant': variant,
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
                'block_m': RS_BLOCK_M,
                'block_n': RS_BLOCK_N,
                'block_k': RS_BLOCK_K,
                'rounds': RS_ROUNDS,
                'input_cast': input_cast,
                'input_scale': input_scale,
                'tilescale': TILESCALE_PIN,
                'source_sha256': sha256(rs_vars[variant]).hexdigest(),
                'modules_sha256': mod_sha,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [RS_NTOKENS // 2, RS_N], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }

    def make_vdev(test_id, variant, splits, major_align, input_cast, send_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'all_to_all_vdev_2d_offset',
                'variant': variant,
                'world_size': 2,
                'num_experts_per_rank': VDEV_NE,
                'token_stride': VDEV_TOKEN_STRIDE,
                'max_tokens': VDEV_MAX_TOKENS,
                'rank_in_row': True,
                'has_input_off': False,
                'major_align': major_align,
                'num_ctas': VDEV_NUM_CTAS,
                'threads': 128,
                'in_splits': splits,
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'source_sha256': sha256(vdev_vars[variant]).hexdigest(),
                'modules_sha256': mod_sha,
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
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 240,
        }

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': 'tilescale-moe-002',
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
        },
        'timeout_s': 2400,
        'notes': [
            'Refs #197, #2362, #2396 (K-M.18, superseding tilescale-moe-002 / #2393 with harness-only D2/D4 kernel-build adapters and deterministic synchronized negative_wrong_slot): protocol-1 distributed batch for the three landed TileScale MoE kernels on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test).',
            'Covers all_to_all_single_2d (K-M.14/15), moe_reduce_rs (K-M.16/17), and all_to_all_vdev_2d_offset (K-M.19/20 #285), including deterministic positive cases, classified deterministic mismatch controls (wrong_slot, wrong_expert, wrong_splits), and observational sync controls (drop_wait, drop_peer_wait).',
            'Because protocol-1 mode=agree is single-GPU single-env only (scripts/gpurun/agree.py; GpuExchangeProtocol.md §5 & §9) and tilescale and triton-dist cannot share one Python environment, cross-front-end agreement is executed via this batch paired with completed tilescale-moe-xfe-001 (#2355) on byte-identical inputs and judged offline via experiments/interp_gpu/batches/tilescale-moe-003/judge.py --triton-dist-bundle.',
            'All TileScale MoE kernels cite A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st/T.wait_eq; DL-03 platform evidence and A8 link checks are enforced by judge.py.',
        ],
        'tests': [
            make_a2a('all_to_all_single_2d/exact', 'control', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
            make_a2a('all_to_all_single_2d/normal_zero_split', 'control', A2A_SPLITS_ZERO, 'none', a2a_zero_tokens),
            make_a2a('all_to_all_single_2d/negative_wrong_slot', 'wrong_slot', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
            make_a2a('all_to_all_single_2d/negative_drop_wait', 'drop_wait', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
            make_rs('moe_reduce_rs/exact', 'control', 'bf16', 1.0, [rs_exact_x, rs_exact_w]),
            make_rs('moe_reduce_rs/normal', 'control', 'none', 0.125, [rs_normal_x, rs_normal_w]),
            make_rs('moe_reduce_rs/negative_wrong_expert', 'wrong_expert', 'bf16', 1.0, [rs_exact_x, rs_exact_w]),
            make_rs('moe_reduce_rs/negative_drop_peer_wait', 'drop_peer_wait', 'bf16', 1.0, [rs_exact_x, rs_exact_w]),
            make_vdev('all_to_all_vdev_2d_offset/exact_flat', 'control', VDEV_SPLITS_POSITIVE, 1, 'bf16', vdev_exact_send),
            make_vdev('all_to_all_vdev_2d_offset/aligned4_normal', 'control', VDEV_SPLITS_POSITIVE, 4, 'none', vdev_aligned_send),
            make_vdev('all_to_all_vdev_2d_offset/negative_wrong_splits', 'wrong_splits', VDEV_SPLITS_WRONG, 1, 'bf16', vdev_exact_send),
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


def _load_source_module(tmp_dir, filename, source_bytes, mod_name):
    path = Path(tmp_dir) / filename
    path.write_bytes(source_bytes)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _compile_or_init(tilelang_mod, group, allocator, maybe_kernel, label):
    try:
        if hasattr(maybe_kernel, 'initialize'):
            kernel = maybe_kernel
        else:
            kernel = tilelang_mod.compile(maybe_kernel, compile_once=True, compile_group=group)
        if hasattr(kernel, 'initialize'):
            kernel.initialize(allocator=allocator)
        return kernel
    except Exception as exc:
        raise TileScaleMoECompileError(f'{label} compilation or initialization failed') from exc


def _validate_common(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'tilescale-moe-003 requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError('tilescale-moe-003 requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch.get('modules_sha256') != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')


def _run_a2a(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variants = a2a_sources()
    variant = launch['variant']
    if variant not in variants or sha256(variants[variant]).hexdigest() != launch['source_sha256']:
        raise ValueError('all_to_all_single_2d source SHA-256 mismatch')
    max_m = int(launch['max_m'])
    hidden_dim = int(launch['hidden_dim'])
    num_sm = int(launch['num_sm'])
    threads = int(launch['threads'])
    splits = launch['splits']
    if set(inputs.keys()) != {'tokens'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected inputs/outputs for all_to_all_single_2d')
    if tuple(inputs['tokens'].shape) != (ranks, max_m, hidden_dim):
        raise ValueError('all_to_all_single_2d tokens shape mismatch')
    if tuple(outputs['output'].shape) != (ranks * max_m, hidden_dim):
        raise ValueError('all_to_all_single_2d output shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mod = _load_source_module(tmp, 'all_to_all_single_2d_tilescale.py', variants[variant], 'ts_moe_a2a')
            try:
                send_raw = mod.all_to_all_single_2d_send(ranks, max_m, hidden_dim, num_sm, threads)
                recv_raw = mod.cp_from_recv_buf(ranks, max_m, hidden_dim, threads)
            except Exception as exc:
                raise TileScaleMoECompileError('all_to_all_single_2d factory failed') from exc
            send_k = _compile_or_init(tilelang_mod, group, allocator, send_raw, 'all_to_all_single_2d_send')
            recv_k = _compile_or_init(tilelang_mod, group, allocator, recv_raw, 'cp_from_recv_buf')

        # Symmetric heap allocations in identical order across both ranks.
        send_buf = tilelang_mod.tensor((ranks * max_m, hidden_dim), torch.bfloat16, allocator=allocator).zero_()
        recv_buf = tilelang_mod.tensor((ranks * max_m, hidden_dim), torch.bfloat16, allocator=allocator).zero_()
        out_buf = tilelang_mod.tensor((ranks * max_m, hidden_dim), torch.bfloat16, allocator=allocator).zero_()
        sync_flags = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()
        done_flags = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()

        in_splits_list = [int(v) for v in splits[rank]]
        out_splits_list = [int(splits[src][rank]) for src in range(ranks)]
        send_rows = sum(in_splits_list)
        if send_rows > max_m:
            raise ValueError(f'send_rows={send_rows} exceeds max_m={max_m}')

        src_tok = inputs['tokens'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['tokens'][rank]
        send_buf[:send_rows].copy_(src_tok[:send_rows].contiguous())
        in_splits = torch.tensor(in_splits_list, dtype=torch.int32, device='cuda')
        out_splits = torch.tensor(out_splits_list, dtype=torch.int32, device='cuda')

        torch.cuda.synchronize()
        dist.barrier(group)
        send_k(send_buf, recv_buf, in_splits, sync_flags)
        recv_k(recv_buf, out_buf, out_splits, sync_flags, done_flags)
        torch.cuda.synchronize()
        dist.barrier(group)

        outputs['output'].copy_(out_buf)
        fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
        variant_code = {'control': 1, 'wrong_slot': 2, 'drop_wait': 3}[variant]
        outputs['topology'].copy_(
            torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
        )
        torch.cuda.synchronize()
        dist.barrier(group)
    finally:
        allocator.close()


def _run_rs(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variants = rs_sources()
    variant = launch['variant']
    if variant not in variants or sha256(variants[variant]).hexdigest() != launch['source_sha256']:
        raise ValueError('moe_reduce_rs source SHA-256 mismatch')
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
    ntokens_per_rank = ntokens // ranks

    if set(inputs.keys()) != {'x_logical', 'w_logical'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected inputs/outputs for moe_reduce_rs')
    if tuple(inputs['x_logical'].shape) != (ranks, ntokens_logical, topk, k_dim):
        raise ValueError('moe_reduce_rs x_logical shape mismatch')
    if tuple(inputs['w_logical'].shape) != (ranks, num_experts, k_dim, n_logical):
        raise ValueError('moe_reduce_rs w_logical shape mismatch')
    if tuple(outputs['output'].shape) != (ntokens_per_rank, n_dim):
        raise ValueError('moe_reduce_rs output shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    try:
        adapted_src = _adapt_rs_source(variants[variant])
        with tempfile.TemporaryDirectory() as tmp:
            mod = _load_source_module(tmp, 'moe_reduce_rs.py', adapted_src, 'ts_moe_rs')
            try:
                prod_raw = mod.moe_gather_rs_grouped_gemm_kernel(
                    M, n_dim, k_dim, num_experts, n_chunks, block_m, block_n, block_k,
                )
                cons_raw = mod.reduce_topk_reduce_scatter_a2a_kernel(
                    ntokens=ntokens,
                    N=n_dim,
                    WORLD_SIZE=ranks,
                    N_CHUNKS=n_chunks,
                    TOPK=topk,
                    BLOCK_M=1,
                    BLOCK_N=n_dim // n_chunks,
                )
            except Exception as exc:
                raise TileScaleMoECompileError('moe_reduce_rs factory failed') from exc
            prod_k = _compile_or_init(tilelang_mod, group, allocator, prod_raw, 'moe_gather_rs_grouped_gemm_kernel')
            cons_k = _compile_or_init(tilelang_mod, group, allocator, cons_raw, 'reduce_topk_reduce_scatter_a2a_kernel')

        # Symmetric heap allocations in identical order across both ranks.
        # Note: TileScale 71e71457 allocates symmetric buffers via `tilelang.tensor(..., allocator=allocator)`.
        symm_ready = tilelang_mod.tensor((ranks, ranks), torch.int32, allocator=allocator).zero_()
        symm_reduced_topk = tilelang_mod.tensor((ntokens, n_dim), torch.bfloat16, allocator=allocator).zero_()
        gemm_counter = torch.zeros((max(8, n_chunks),), dtype=torch.int32, device='cuda')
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

        gather_list, expert_list = build_rs_routing_indices(wrong_expert=(variant == 'wrong_expert'))
        gather_index = torch.tensor(gather_list, dtype=torch.int32, device='cuda')
        expert_index = torch.tensor(expert_list, dtype=torch.int32, device='cuda')

        grouped_gemm_out = torch.empty((M, n_dim), dtype=torch.bfloat16, device='cuda')
        out_buf = torch.empty((ntokens_per_rank, n_dim), dtype=torch.bfloat16, device='cuda')

        torch.cuda.synchronize()
        dist.barrier(group)

        for round_idx in range(rounds):
            x_round = torch.zeros_like(x_full) if round_idx < rounds - 1 else x_full
            current_stream = torch.cuda.current_stream()
            # Repaired D4/K-M.16 reset order: zero gemm_done_flag BEFORE stream capture.
            gemm_done_flag.zero_()
            gemm_counter.zero_()
            reduce_stream.wait_stream(current_stream)
            with torch.cuda.stream(reduce_stream):
                symm_ready.zero_()
                torch.cuda.synchronize()
                dist.barrier(group)

            prod_k(
                x_round, w_full, grouped_gemm_out,
                gather_index, expert_index,
                gemm_counter[:n_chunks], gemm_done_flag[:n_chunks],
            )
            with torch.cuda.stream(reduce_stream):
                cons_k(
                    grouped_gemm_out, symm_reduced_topk, out_buf,
                    gemm_done_flag[:n_chunks], symm_ready,
                )
            current_stream.wait_stream(reduce_stream)
            torch.cuda.synchronize()
            dist.barrier(group)

        outputs['output'].copy_(out_buf)
        fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
        variant_code = {'control': 1, 'wrong_expert': 2, 'drop_peer_wait': 3}[variant]
        outputs['topology'].copy_(
            torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
        )
        torch.cuda.synchronize()
        dist.barrier(group)
    finally:
        allocator.close()


def _run_vdev(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variants = vdev_sources()
    variant = launch['variant']
    if variant not in variants or sha256(variants[variant]).hexdigest() != launch['source_sha256']:
        raise ValueError('all_to_all_vdev_2d_offset source SHA-256 mismatch')
    ne = int(launch['num_experts_per_rank'])
    nsplits = ranks * ne
    token_stride = int(launch['token_stride'])
    max_tokens = int(launch['max_tokens'])
    rank_in_row = bool(launch['rank_in_row'])
    has_input_off = bool(launch['has_input_off'])
    major_align = int(launch['major_align'])
    num_ctas = int(launch['num_ctas'])
    threads = int(launch['threads'])
    splits = launch['in_splits']

    if set(inputs.keys()) != {'send_data'} or set(outputs.keys()) != {'recv_data', 'local_split_offset', 'out_splits', 'topology'}:
        raise ValueError('unexpected inputs/outputs for all_to_all_vdev_2d_offset')
    if tuple(inputs['send_data'].shape) != (ranks, 4, token_stride):
        raise ValueError('all_to_all_vdev_2d_offset send_data shape mismatch')
    if tuple(outputs['recv_data'].shape) != (max_tokens, token_stride):
        raise ValueError('all_to_all_vdev_2d_offset recv_data shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    try:
        adapted_src = _adapt_vdev_source(variants[variant])
        with tempfile.TemporaryDirectory() as tmp:
            mod = _load_source_module(tmp, 'all_to_all_vdev_2d_offset.py', adapted_src, 'ts_moe_vdev')
            try:
                raw_k = mod.all_to_all_vdev_2d_offset_kernel(
                    world_size=ranks,
                    num_experts_per_rank=ne,
                    token_stride=token_stride,
                    max_tokens=max_tokens,
                    rank_in_row=rank_in_row,
                    has_input_off=has_input_off,
                    major_align=major_align,
                    num_ctas=num_ctas,
                    threads=threads,
                    dtype='bfloat16',
                )
            except Exception as exc:
                raise TileScaleMoECompileError('all_to_all_vdev_2d_offset factory failed') from exc
            kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, 'all_to_all_vdev_2d_offset_kernel')

        # Symmetric heap allocations in identical order across both ranks.
        out_splits = tilelang_mod.tensor((nsplits,), torch.int32, allocator=allocator).zero_()
        source_offset = tilelang_mod.tensor((nsplits,), torch.int32, allocator=allocator).zero_()
        meta_flags = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()
        comp_flags = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()
        send_data = tilelang_mod.tensor((max_tokens, token_stride), torch.bfloat16, allocator=allocator).zero_()
        recv_data = tilelang_mod.tensor((max_tokens, token_stride), torch.bfloat16, allocator=allocator).zero_()

        in_splits = torch.tensor([int(v) for v in splits[rank]], dtype=torch.int32, device='cuda')
        in_offsets = torch.zeros((nsplits,), dtype=torch.int32, device='cuda')
        local_split_offset = torch.zeros((nsplits,), dtype=torch.int32, device='cuda')
        grid_barrier = torch.zeros((2,), dtype=torch.int32, device='cuda')

        src_rows = inputs['send_data'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['send_data'][rank]
        send_data[:src_rows.shape[0]].copy_(src_rows.contiguous())

        torch.cuda.synchronize()
        dist.barrier(group)
        kernel(
            in_splits, in_offsets, out_splits, source_offset,
            local_split_offset, meta_flags, comp_flags, grid_barrier,
            send_data, recv_data,
        )
        torch.cuda.synchronize()
        dist.barrier(group)

        outputs['recv_data'].copy_(recv_data)
        outputs['local_split_offset'].copy_(local_split_offset)
        outputs['out_splits'].copy_(out_splits)
        fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
        variant_code = {'control': 1, 'wrong_splits': 2}[variant]
        outputs['topology'].copy_(
            torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
        )
        torch.cuda.synchronize()
        dist.barrier(group)
    finally:
        allocator.close()


def run(rank, ranks, inputs, outputs, launch):
    _validate_common(rank, ranks, launch)
    kernel_name = launch.get('kernel')
    if kernel_name not in ('all_to_all_single_2d', 'moe_reduce_rs', 'all_to_all_vdev_2d_offset'):
        raise ValueError(f'unsupported TileScale MoE kernel {kernel_name!r}')

    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        if kernel_name == 'all_to_all_single_2d':
            _run_a2a(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
        elif kernel_name == 'moe_reduce_rs':
            _run_rs(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
        else:
            _run_vdev(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
    finally:
        dist.destroy_process_group()
