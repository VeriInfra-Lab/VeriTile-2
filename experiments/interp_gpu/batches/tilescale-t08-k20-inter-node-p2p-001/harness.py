"""Per-rank harness for protocol-1 GPU batch `tilescale-t08-k20-inter-node-p2p-001` (Refs #2587, K20).

Runs the project-written (项目自写) TileScale K20 source
`bench/tilelang/tutorials/T08/k20_inter_node_p2p.py` (`inter_node_p2p_for_same_local_rank_kernel`,
owner list 79 item 3c; not an upstream TileScale kernel) on one H800 NVLink pair (`sm_90`,
`gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`, `launcher: tilescale`, `repeats: 5` fresh
launches per test). The two ranks are two logical nodes of one GPU each (`LOCAL_WORLD_SIZE = 1`).
Each rank holds a node-reduced buffer `rs_per_node_buf` of `NNODES * M_PER_RANK` rows and a zeroed
`p2p_buf`; one launch puts the shard for the other node into that node's `p2p_buf`.

1. `k20_p2p/exact`: `OFFSET=0`, `NUM_CTAS=1`, exact integer `int8 [-64, 64]` inputs cast to `bfloat16`.
2. `k20_p2p/normal`: `OFFSET=0`, `NUM_CTAS=2` (both CTAs put the same bytes, as upstream with
   `num_p2p_sms > 1`), normal `bfloat16` inputs.
3. `k20_p2p/negative_self_put`: control; the unmodified kernel with `OFFSET=1` targets its own rank
   and slot, so no shard crosses ranks. It must mismatch the `OFFSET=0` reference on 5/5 repeats.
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
SOURCE_REL = 'bench/tilelang/tutorials/T08/k20_inter_node_p2p.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '43e7a818b9a91df8e38ddcfa32110a1bba655a3046b955ef7eee9349b9982fbf'
KERNEL = 'inter_node_p2p_for_same_local_rank_kernel'
VARIANTS = {'control': 1, 'self_put': 2}

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**24


class TileScaleTutorialCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def source_bytes():
    raw = SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 differs from pinned {SOURCE_SHA256}')
    return raw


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
    raw = source_bytes()
    src_sha = sha256(raw).hexdigest()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    exact_in = _input_spec(
        'rs_per_node_buf', 'int8', [2, 32, 64],
        {'class': 'normal', 'seed': 258801, 'low': -64, 'high': 64},
    )
    normal_in = _input_spec(
        'rs_per_node_buf', 'bf16', [2, 32, 64],
        {'class': 'normal', 'seed': 258802},
    )

    def make_test(test_id, variant, offset, num_ctas, input_cast, in_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': KERNEL,
                'variant': variant,
                'world_size': 2,
                'local_world_size': 1,
                'm_per_rank': 16,
                'n': 64,
                'offset': offset,
                'num_ctas': num_ctas,
                'threads': 128,
                'dtype': 'bfloat16',
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [in_spec],
            'outputs': [
                {'name': 'p2p_buf', 'dtype': 'bf16', 'shape': [32, 64], 'sentinel': SENTINEL_BF16},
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
        'supersedes': None,
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 1,
        },
        'timeout_s': 900,
        'notes': [
            'Refs #2587 (K20, owner list 79 item 3c): protocol-1 distributed batch for the project-written (\u9879\u76ee\u81ea\u5199) TileScale source bench/tilelang/tutorials/T08/k20_inter_node_p2p.py, not an upstream TileScale kernel, on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). The two ranks are two logical nodes (LOCAL_WORLD_SIZE=1). Exclusive pair: no.',
            'Pre-run predictions: k20_p2p/exact (OFFSET=0, NUM_CTAS=1) -> bit-identical pass (0 ULP, p2p_buf[node_id of the peer] holds the peer shard, every other row 0); k20_p2p/normal (OFFSET=0, NUM_CTAS=2) -> bit-identical pass; k20_p2p/negative_self_put (OFFSET=1, self-put) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'The batch keeps the A8 platform check of the TileScale tutorial batches; the kernel issues no flag store. Completion relies on kernel end, torch.cuda.synchronize and a host barrier (upstream uses nvshmem_barrier_all_on_stream). No Lean proof exists for this source; the proof waits for the #2597 approach.',
        ],
        'tests': [
            make_test('k20_p2p/exact', 'control', 0, 1, 'bf16', exact_in),
            make_test('k20_p2p/normal', 'control', 0, 2, 'none', normal_in),
            make_test('k20_p2p/negative_self_put', 'self_put', 1, 1, 'bf16', exact_in),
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
    modules = {m.__name__: m for m in loaded}
    if modules.keys() != pins.keys():
        raise ValueError('TileScale module inventory drift')
    for name, module in modules.items():
        verify_pinned_module(module, pins[name], name)
    return (
        modules['tilelang'],
        modules['tilelang.distributed.host'],
        modules['tilelang.distributed.topology'],
    )


def _load_source_module(tmp_dir, filename, raw_bytes, mod_name):
    path = Path(tmp_dir) / filename
    path.write_bytes(raw_bytes)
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
        raise TileScaleTutorialCompileError(f'{label} compilation or initialization failed') from exc


def validate_launch(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'{HERE.name} requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch.get('modules_sha256') != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')
    if launch.get('kernel') != KERNEL:
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    if launch.get('variant') not in VARIANTS:
        raise ValueError(f"unsupported variant {launch.get('variant')!r}")
    if launch.get('world_size') != ranks or ranks % int(launch['local_world_size']):
        raise ValueError('K20 world_size must equal ranks and be a multiple of local_world_size')
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('K20 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    m_per_rank = int(launch['m_per_rank'])
    n_cols = int(launch['n'])
    nnodes = ranks // int(launch['local_world_size'])

    if set(inputs.keys()) != {'rs_per_node_buf'} or set(outputs.keys()) != {'p2p_buf', 'topology'}:
        raise ValueError('unexpected inputs/outputs for K20 inter-node p2p')
    if tuple(inputs['rs_per_node_buf'].shape) != (ranks, nnodes * m_per_rank, n_cols):
        raise ValueError('K20 rs_per_node_buf shape mismatch')
    if tuple(outputs['p2p_buf'].shape) != (nnodes * m_per_rank, n_cols):
        raise ValueError('K20 p2p_buf shape mismatch')

    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        allocator = tilelang_mod.get_allocator(
            size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
            local_rank=rank, num_local_ranks=ranks, group=group,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                mod = _load_source_module(tmp, 'k20_inter_node_p2p.py', raw, 'ts_t08_k20')
                try:
                    raw_k = mod.inter_node_p2p_for_same_local_rank_kernel(
                        WORLD_SIZE=ranks,
                        LOCAL_WORLD_SIZE=int(launch['local_world_size']),
                        M_PER_RANK=m_per_rank,
                        N=n_cols,
                        OFFSET=int(launch['offset']),
                        NUM_CTAS=int(launch['num_ctas']),
                        THREADS=int(launch['threads']),
                        dtype=launch['dtype'],
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError(f'{KERNEL} factory failed') from exc
                kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, KERNEL)

            shape = (nnodes * m_per_rank, n_cols)
            rs_buf = tilelang_mod.tensor(shape, torch.bfloat16, allocator=allocator).zero_()
            p2p_buf = tilelang_mod.tensor(shape, torch.bfloat16, allocator=allocator).zero_()
            rs_buf.copy_(inputs['rs_per_node_buf'][rank].to(torch.bfloat16).contiguous())

            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(rs_buf, p2p_buf)
            torch.cuda.synchronize()
            dist.barrier(group)

            outputs['p2p_buf'].copy_(p2p_buf)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, VARIANTS[launch['variant']]], dtype=torch.int32,
                             device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t08-k20-inter-node-p2p-001 batch.json.')
    ap.add_argument('--write', action='store_true', help='Write batch.json from request().')
    ap.add_argument('--check', action='store_true', help='Verify batch.json matches request() and gpurun dist schema.')
    args = ap.parse_args(argv)
    spec = request()
    path = HERE / 'batch.json'
    if args.write:
        path.write_text(json.dumps(spec, indent=2) + '\n')
    if args.check or not args.write:
        if not path.is_file():
            raise SystemExit(f'missing {path}')
        actual = json.loads(path.read_text())
        if actual != spec:
            raise SystemExit('batch.json drifted from harness.py::request()')
        from gpurun import dist as gpurun_dist
        gpurun_dist.check_request(actual)
        print(f'ok: {actual["batch_id"]} ({len(actual["tests"])} tests)')


if __name__ == '__main__':
    main()
