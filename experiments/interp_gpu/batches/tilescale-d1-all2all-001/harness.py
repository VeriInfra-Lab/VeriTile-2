"""Per-rank harness for protocol-1 GPU batch `tilescale-d1-all2all-001` (Refs #2601, #2481, #197, K-M.14/K-M.15).

Standalone D1-only re-batch superseding the D1 rows of `tilescale-moe-004` (#2481).
In `tilescale-moe-004`, all 4 D1 (`all_to_all_single_2d_tilescale.py`) entries passed
5/5 repeats bit-identically and agreed with Triton-distributed D1 (`tilescale-moe-xfe-001`,
#2355), while the combined batch judge exited 1 because 7 D2/D4 entries hit `compile_error`
(those 7 entries were subsequently rerun in `tilescale-moe-005`, #2544). This standalone
batch isolates ONLY the 4 D1 entries so D1 has a clean exit-0 batch judge on one H800
NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5` fresh launches per test):

`all_to_all_single_2d` (K-M.14/K-M.15, `#193`/`#194`):
`bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py`
- `all_to_all_single_2d/exact`: asymmetric exact-integer BF16 splits `[[2, 5], [3, 1]]`
- `all_to_all_single_2d/normal_zero_split`: BF16 normal + zero-split `[[1, 4], [6, 0]]`
- `all_to_all_single_2d/negative_wrong_slot`: race-free deterministic negative control
  swapping both `sync_flags[pid]` -> `sync_flags[1 - pid]` and
  `recv_buf[pid * MAX_M + row, 0]` -> `recv_buf[(1 - pid) * MAX_M + row, 0]`
- `all_to_all_single_2d/negative_drop_wait`: observational sync negative control
  dropping `T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")`

Both positive cases share byte-identical input specifications and matching output
shapes/dtypes/sentinels with the Triton-distributed counterpart batch `tilescale-moe-xfe-001`.
"""
import argparse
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

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**26

# Negative-control mutation anchors verified against the pinned repository source.
A2A_WAIT_LINE = '                T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")\n'
A2A_WRONG_SLOT_WAIT_LINE = '                T.wait_eq(sync_flags[1 - pid], 1, scope="sys", semantics="acquire")\n'
A2A_SLOT_LINE = '                    T.address_of(recv_buf[pid * MAX_M + row, 0]),\n'
A2A_WRONG_SLOT_LINE = '                    T.address_of(recv_buf[(1 - pid) * MAX_M + row, 0]),\n'

# Shared deterministic D1 geometries paired with `tilescale-moe-xfe-001`.
A2A_SPLITS_EXACT = [[2, 5], [3, 1]]
A2A_SPLITS_ZERO = [[1, 4], [6, 0]]
VARIANT_CODES = {'control': 1, 'wrong_slot': 2, 'drop_wait': 3}


class TileScaleD1CompileError(Exception):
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
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    # Byte-identical D1 inputs shared with `tilescale-moe-xfe-001` (#2355) and `tilescale-moe-004` (#2481).
    a2a_exact_tokens = _input_spec(
        'tokens', 'int8', [2, 8, 128], {'class': 'normal', 'seed': 19701, 'low': -64, 'high': 64}
    )
    a2a_zero_tokens = _input_spec(
        'tokens', 'bf16', [2, 8, 128], {'class': 'normal', 'seed': 19702}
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

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': 'tilescale-moe-004',
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 8,
        },
        'timeout_s': 1200,
        'notes': [
            'Refs #2601, #2481, #197 (K-M.14/K-M.15): standalone D1-only re-batch carrying forward ONLY the 4 all_to_all_single_2d entries from tilescale-moe-004 (#2481) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, free_memory_per_gpu_gib=8, launcher=tilescale, 5 fresh repeats per test). Exclusive pair: no.',
            'In tilescale-moe-004 (#2481), all 4 D1 entries passed 5/5 repeats bit-identically and agreed with Triton-distributed D1 (tilescale-moe-xfe-001, #2355), but the combined batch judge exited 1 because 7 D2/D4 entries hit compile_error (those 7 entries were rerun as tilescale-moe-005, #2544). This batch isolates D1 for a clean exit-0 batch judge.',
            'Positive cases (all_to_all_single_2d/exact and all_to_all_single_2d/normal_zero_split) are judged strictly bit-identical (0 ULP) against dev-side reference recomputation and paired Triton-distributed D1 via judge.py --triton-dist-bundle; negative_wrong_slot is a race-free deterministic negative control (expected_mismatch on 5/5 repeats, flaky rejected); negative_drop_wait is an observational sync negative control (expected_mismatch or no_trigger).',
            'All 4 entries cite A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st/T.wait_eq; DL-03 platform evidence, A8 link checks, zero sentinel residue, and pinned source SHA-256 are enforced by judge.py.',
        ],
        'tests': [
            make_a2a('all_to_all_single_2d/exact', 'control', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
            make_a2a('all_to_all_single_2d/normal_zero_split', 'control', A2A_SPLITS_ZERO, 'none', a2a_zero_tokens),
            make_a2a('all_to_all_single_2d/negative_wrong_slot', 'wrong_slot', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
            make_a2a('all_to_all_single_2d/negative_drop_wait', 'drop_wait', A2A_SPLITS_EXACT, 'bf16', a2a_exact_tokens),
        ],
    }


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {TILESCALE_PIN}')


def runtime():
    pins = json.loads((HERE / 'modules.json').read_text(encoding='utf-8'))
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
        raise TileScaleD1CompileError(f'{label} compilation or initialization failed') from exc


def _validate_common(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'{HERE.name} requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch.get('modules_sha256') != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')


def _run_a2a(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variants = a2a_sources()
    variant = launch.get('variant')
    if variant not in variants or sha256(variants[variant]).hexdigest() != launch.get('source_sha256'):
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
    if tuple(outputs['topology'].shape) != (4,):
        raise ValueError('all_to_all_single_2d topology shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mod = _load_source_module(tmp, 'all_to_all_single_2d_tilescale.py', variants[variant], 'ts_d1_a2a')
            try:
                send_raw = mod.all_to_all_single_2d_send(ranks, max_m, hidden_dim, num_sm, threads)
                recv_raw = mod.cp_from_recv_buf(ranks, max_m, hidden_dim, threads)
            except Exception as exc:
                raise TileScaleD1CompileError('all_to_all_single_2d factory failed') from exc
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
        variant_code = VARIANT_CODES[variant]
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
    if kernel_name != 'all_to_all_single_2d':
        raise ValueError(f'unsupported TileScale D1 kernel {kernel_name!r}')

    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        _run_a2a(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
    finally:
        dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate or check batch.json for tilescale-d1-all2all-001.')
    parser.add_argument('--write', action='store_true', help='Write batch.json from request().')
    parser.add_argument('--check', action='store_true', help='Verify batch.json matches request() and gpurun dist schema.')
    args = parser.parse_args(argv)
    if not args.write and not args.check:
        parser.error('specify --write and/or --check')

    expected = request()
    path = HERE / 'batch.json'
    if args.write:
        path.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    if args.check:
        if not path.is_file():
            raise SystemExit(f'missing {path}')
        actual = json.loads(path.read_text(encoding='utf-8'))
        if actual != expected:
            raise SystemExit(f'{path} drifted from harness.py::request()')
        from gpurun import dist as gpurun_dist
        gpurun_dist.check_request(actual)
        variants = a2a_sources()
        mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
        for test in actual['tests']:
            launch = test['launch']
            variant = launch['variant']
            if launch['source_sha256'] != sha256(variants[variant]).hexdigest():
                raise SystemExit(f"{test['id']}: source_sha256 mismatch")
            if launch['modules_sha256'] != mod_sha:
                raise SystemExit(f"{test['id']}: modules_sha256 mismatch")
        print(f'ok: {actual["batch_id"]} ({len(actual["tests"])} tests)')


if __name__ == '__main__':
    main()
