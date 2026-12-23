"""Per-rank harness for protocol-1 GPU batch `tilescale-t03-push2d-001` (Refs #2587, K4).

Exercises the landed project-authored TileScale port of Tutorial 03 (K4):
`bench/tilelang/tutorials/T03/all_gather_push_2d.py` (`all_gather_push_2d_kernel`)
on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5` fresh launches per test):

1. `all_gather_push_2d/nnodes1_intra`: `WORLD_SIZE=2, NNODES=1, ELEMS_PER_RANK=128, SIGNAL_VALUE=11`
   (exercises the `peer_local_rank != local_rank` intra-node push path).
2. `all_gather_push_2d/nnodes2_hop1`: `WORLD_SIZE=2, NNODES=2, ELEMS_PER_RANK=128, SIGNAL_VALUE=17`
   (exercises the `peer_local_rank == local_rank` Hop-1 cross-logical-node push path).
3. `all_gather_push_2d/negative_flipped_payload`: deterministic negative control running the
   unmodified `NNODES=1` kernel with staged payload `(-x - 1)` (remaining in `[-65, 63]`, never
   colliding with sentinel `0x80`), deterministically mismatching the unmodified reference on 5/5 repeats.

Scope note: On one 2-GPU NVLink pair (`WORLD_SIZE=2`), `NNODES=1` exercises the intra-node push
branch and `NNODES=2` exercises the Hop-1 cross-logical-node push branch; the 2-hop relay branch
(`peer_node_id != node_id` inside `peer_local_rank != local_rank`) requires `WORLD_SIZE >= 4`
with all-to-all CUDA P2P (`NNODES >= 2, LOCAL_WORLD_SIZE >= 2`).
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
SOURCE_REL = 'bench/tilelang/tutorials/T03/all_gather_push_2d.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = 'e10e91a8456d0d73b44da8f0402bdb1065e015ae21417b924b609afd1a57f2f3'

SENTINEL_INT8 = '0x80'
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

    in_n1 = _input_spec(
        'local_segments', 'int8', [2, 128],
        {'class': 'normal', 'seed': 258741, 'low': -64, 'high': 64},
    )
    in_n2 = _input_spec(
        'local_segments', 'int8', [2, 128],
        {'class': 'normal', 'seed': 258742, 'low': -64, 'high': 64},
    )
    # Matched-geometry cross-front-end input identical to tutorials-repaired-001 t03/fixed/*/push_2d.
    in_xfe = _input_spec(
        'x', 'int8', [64],
        {'class': 'normal', 'seed': 3010},
    )

    def make_test(test_id, variant, nnodes, elems, signal_value, in_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'all_gather_push_2d_kernel',
                'variant': variant,
                'nnodes': nnodes,
                'world_size': 2,
                'elems_per_rank': elems,
                'signal_value': signal_value,
                'threads': 128,
                'dtype': 'int8',
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [in_spec],
            'outputs': [
                {'name': 'symm_buf', 'dtype': 'int8', 'shape': [2, elems], 'sentinel': SENTINEL_INT8},
                {'name': 'symm_flag', 'dtype': 'int32', 'shape': [2], 'sentinel': SENTINEL_INT32},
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
            'Refs #2587 (K4, TileScale port of Tutorial 03 2D push-relay all-gather): protocol-1 distributed batch for project-authored bench/tilelang/tutorials/T03/all_gather_push_2d.py on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). Exclusive pair: no.',
            'Scope disclosure: on one 2-GPU NVLink pair (WORLD_SIZE=2), nnodes1_intra (NNODES=1) exercises the intra-node push path and nnodes2_hop1 (NNODES=2) exercises the Hop-1 cross-logical-node push path; the 2-hop relay branch (peer_node_id != node_id inside peer_local_rank != local_rank) requires WORLD_SIZE >= 4 with all-to-all CUDA P2P.',
            'Pre-run predictions: all_gather_push_2d/nnodes1_intra -> bit-identical pass; all_gather_push_2d/nnodes2_hop1 -> bit-identical pass; all_gather_push_2d/xfe_t03_fixed_one_node and all_gather_push_2d/xfe_t03_fixed_logical_nodes (WORLD_SIZE=2, ELEMS_PER_RANK=32, SIGNAL_VALUE=10, exact tutorials-repaired-001 input x int8[64] seed=3010) -> bit-identical pass and bit-identical cross-front-end match against tutorials-repaired-001 gathered; all_gather_push_2d/negative_flipped_payload (unmodified NNODES=1 kernel with staged payload (-x - 1)) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'TileScale T03 K4 cites A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st / T.wait_eq on symm_flag; DL-03 platform evidence and A8 link checks are enforced by judge.py.',
        ],
        'tests': [
            make_test('all_gather_push_2d/nnodes1_intra', 'control', 1, 128, 11, in_n1),
            make_test('all_gather_push_2d/nnodes2_hop1', 'control', 2, 128, 17, in_n2),
            make_test('all_gather_push_2d/xfe_t03_fixed_one_node', 'control', 1, 32, 10, in_xfe),
            make_test('all_gather_push_2d/xfe_t03_fixed_logical_nodes', 'control', 2, 32, 10, in_xfe),
            make_test('all_gather_push_2d/negative_flipped_payload', 'flipped_payload', 1, 128, 11, in_n1),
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
    if launch.get('kernel') != 'all_gather_push_2d_kernel':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    if launch.get('variant') not in ('control', 'flipped_payload'):
        raise ValueError(f"unsupported variant {launch.get('variant')!r}")
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('T03 K4 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    nnodes = int(launch['nnodes'])
    elems = int(launch['elems_per_rank'])
    signal_value = int(launch['signal_value'])
    threads = int(launch['threads'])
    dtype = launch['dtype']
    variant = launch['variant']

    if set(outputs.keys()) != {'symm_buf', 'symm_flag', 'topology'}:
        raise ValueError('unexpected outputs for T03 push2d')
    if set(inputs.keys()) == {'local_segments'}:
        if tuple(inputs['local_segments'].shape) != (ranks, elems):
            raise ValueError('T03 push2d local_segments shape mismatch')
        local_segments_2d = inputs['local_segments']
    elif set(inputs.keys()) == {'x'}:
        if tuple(inputs['x'].shape) != (ranks * elems,):
            raise ValueError('T03 push2d x shape mismatch')
        local_segments_2d = inputs['x'].view(ranks, elems)
    else:
        raise ValueError('unexpected inputs for T03 push2d')
    if tuple(outputs['symm_buf'].shape) != (ranks, elems):
        raise ValueError('T03 push2d symm_buf shape mismatch')
    if tuple(outputs['symm_flag'].shape) != (ranks,):
        raise ValueError('T03 push2d symm_flag shape mismatch')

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
                mod = _load_source_module(tmp, 'all_gather_push_2d.py', raw, 'ts_t03_push2d')
                try:
                    raw_k = mod.all_gather_push_2d_kernel(
                        NNODES=nnodes,
                        WORLD_SIZE=ranks,
                        ELEMS_PER_RANK=elems,
                        SIGNAL_VALUE=signal_value,
                        THREADS=threads,
                        dtype=dtype,
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError('all_gather_push_2d_kernel factory failed') from exc
                kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, 'all_gather_push_2d_kernel')

            symm_buf = tilelang_mod.tensor((ranks, elems), torch.int8, allocator=allocator).zero_()
            symm_flag = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator).zero_()

            src = local_segments_2d[rank].to(torch.int8)
            if variant == 'flipped_payload':
                src = ((-src.to(torch.int16)) - 1).to(torch.int8)
            symm_buf[rank].copy_(src.contiguous())

            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(symm_buf, symm_flag)
            torch.cuda.synchronize()
            dist.barrier(group)

            outputs['symm_buf'].copy_(symm_buf)
            outputs['symm_flag'].copy_(symm_flag)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            variant_code = {'control': 1, 'flipped_payload': 2}[variant]
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t03-push2d-001 batch.json.')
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
