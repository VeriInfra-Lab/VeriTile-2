"""Per-rank harness for protocol-1 GPU batch `tilescale-t06-k15-barrier-001` (Refs #2587, K15).

Runs the project-written TileScale kernel for K15
(`bench/tilelang/tutorials/T06/k15_non_atomic_barrier.py`, mirroring Triton-distributed
`barrier_all_intra_node_non_atomic_block` in `bench/dist/tutorials/T06/common_ops_fallback.py`)
on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5`, exclusive pair: no). The host advances the target value
after every launch, as `BarrierAllContext.target_value += 1` does:

1. `k15_barrier/two_rounds`: targets 1, 2; flags `[2, 2, 2, 2]`, the value
   `t06-fallback-barrier-002` `two_n_word_control` records for Triton-distributed.
2. `k15_barrier/four_rounds`: targets 1, 2, 3, 4 on the same buffer; flags `[4, 4, 4, 4]`.
3. `k15_barrier/negative_stale_target`: control. The host repeats target 2 instead of
   advancing to 3; flags `[2, 2, 2, 2]` disagree with the prediction `[3, 3, 3, 3]` on 5/5 repeats.
"""
import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
KERNEL = 'k15_barrier'
SOURCE_REL = 'bench/tilelang/tutorials/T06/k15_non_atomic_barrier.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '9cbfdf22b05459d6fd08a0a01cc8500e9cf91e551163b10685c54726d1965c10'
LOCAL_WORLD_SIZE = 2
FLAG_WORDS = 2 * LOCAL_WORLD_SIZE
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**22
VARIANT_CODES = {'control': 1, 'stale_target': 2}


class TileScaleCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def verify_source_bytes():
    raw = SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 differs from pinned {SOURCE_SHA256}')
    return raw


def _input_spec(name, dtype, shape, gen):
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {'name': name, 'dtype': dtype, 'shape': list(shape), 'gen': dict(gen), 'sha256': tensor.sha256()}


def request():
    src_sha = sha256(verify_source_bytes()).hexdigest()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'
    init_flags = _input_spec('init_flags', 'int32', [2, FLAG_WORDS], {'class': 'normal', 'seed': 6151, 'low': 0, 'high': 0})

    def make_case(test_id, variant, targets, spec_targets):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': KERNEL,
                'variant': variant,
                'local_world_size': LOCAL_WORLD_SIZE,
                'flag_words': FLAG_WORDS,
                'targets': targets,
                'spec_targets': spec_targets,
                'threads': 128,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [init_flags],
            'outputs': [
                {'name': 'flags', 'dtype': 'int32', 'shape': [FLAG_WORDS], 'sentinel': SENTINEL_INT32},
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
        'requires': {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale', 'free_memory_per_gpu_gib': 1},
        'timeout_s': 1200,
        'notes': [
            'Refs #2587, owner list 79 item 3c: protocol-1 distributed batch for the project-written bench/tilelang/tutorials/T06/k15_non_atomic_barrier.py (K15, no counterpart in TileScale 71e71457 / 9ba8a605) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test).',
            'Exclusive pair: no (no timing measurements, 16-byte flag buffers).',
            'No proof covers this source yet; the proof waits for the #2597 approach. The batch is evidence for the source only.',
            'The flag buffer has the documented 2n = 4 words; the pinned T06 host allocates n words (finding F05, #2560), which this kernel signature cannot express.',
            'Rule 10.6 cross-front-end comparison: judge.py --triton-bundle compares the flags of k15_barrier/two_rounds bit for bit with flags_final of t06-fallback-barrier-002 two_n_word_control ([2, 2, 2, 2], two K15 rounds on a 2n-word buffer) without re-running Triton-distributed.',
            'Control k15_barrier/negative_stale_target runs the UNMODIFIED kernel with host target sequence 1, 2, 2 instead of 1, 2, 3 (a host launch-parameter change); predicted deterministic expected_mismatch ([2, 2, 2, 2] vs [3, 3, 3, 3]) on 5/5 repeats.',
            'Pre-run predictions: two_rounds -> pass ([2, 2, 2, 2] on both ranks, 5/5) and agree with t06-fallback-barrier-002 two_n_word_control; four_rounds -> pass ([4, 4, 4, 4], 5/5); negative_stale_target -> expected_mismatch (5/5; flaky rejected).',
        ],
        'tests': [
            make_case('k15_barrier/two_rounds', 'control', [1, 2], [1, 2]),
            make_case('k15_barrier/four_rounds', 'control', [1, 2, 3, 4], [1, 2, 3, 4]),
            make_case('k15_barrier/negative_stale_target', 'stale_target', [1, 2, 2], [1, 2, 3]),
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


def _load_source():
    verify_source_bytes()
    spec = importlib.util.spec_from_file_location('ts_t06_k15_barrier', SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compile(tilelang_mod, group, allocator, factory, label, **params):
    try:
        kernel = factory(**params)
        if not hasattr(kernel, 'initialize'):
            kernel = tilelang_mod.compile(
                kernel, compile_once=True, compile_group=group,
                pass_configs={tilelang_mod.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
            )
        if hasattr(kernel, 'initialize'):
            kernel.initialize(allocator=allocator)
        return kernel
    except Exception as exc:
        raise TileScaleCompileError(f'{label} compilation or initialization failed') from exc


def check_launch(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'{HERE.name} requires ranks == 2; got rank={rank}, ranks={ranks}')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    if launch.get('modules_sha256') != sha256((HERE / 'modules.json').read_bytes()).hexdigest():
        raise ValueError('modules.json SHA-256 mismatch in launch')
    if launch.get('kernel') != KERNEL or launch.get('variant') not in VARIANT_CODES:
        raise ValueError(f"unsupported kernel/variant {launch.get('kernel')!r}/{launch.get('variant')!r}")
    if launch.get('source_sha256') != sha256(verify_source_bytes()).hexdigest():
        raise ValueError(f'{SOURCE_REL} SHA-256 mismatch')
    if launch.get('local_world_size') != ranks or launch.get('flag_words') != 2 * ranks:
        raise ValueError('local_world_size must equal ranks and flag_words must be 2 * ranks')
    if launch.get('spec_targets') != list(range(1, len(launch['spec_targets']) + 1)):
        raise ValueError('the predicted host sequence starts at 1 and advances by 1')
    if (launch['variant'] == 'control') != (launch['targets'] == launch['spec_targets']):
        raise ValueError('only the control variant may run the predicted target sequence')


def run(rank, ranks, inputs, outputs, launch):
    check_launch(rank, ranks, launch)
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires a single-node launch with LOCAL_RANK == RANK')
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
            source = _load_source()
            kernels = {}
            for target in launch['targets']:
                if target not in kernels:
                    kernels[target] = _compile(
                        tilelang_mod, group, allocator, source.barrier_all_intra_node_non_atomic_block,
                        'barrier_all_intra_node_non_atomic_block',
                        LOCAL_WORLD_SIZE=ranks, TARGET_VALUE=target, THREADS=launch['threads'],
                    )
            symm_flags = tilelang_mod.tensor((launch['flag_words'],), torch.int32, allocator=allocator)
            symm_flags.copy_(inputs['init_flags'][rank])
            torch.cuda.synchronize()
            dist.barrier(group)
            for target in launch['targets']:
                kernels[target](symm_flags)
            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['flags'].copy_(symm_flags)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            outputs['topology'].copy_(torch.tensor(
                [rank, ranks, fullmesh, VARIANT_CODES[launch['variant']]], dtype=torch.int32,
                device=outputs['topology'].device,
            ))
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=f'Generate or check batch.json for {HERE.name}.')
    parser.add_argument('--write', action='store_true', help='Write batch.json from request().')
    parser.add_argument('--check', action='store_true', help='Verify batch.json matches request().')
    args = parser.parse_args()
    if not args.write and not args.check:
        parser.error('specify --write and/or --check')
    expected = request()
    path = HERE / 'batch.json'
    if args.write:
        path.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    if args.check:
        if json.loads(path.read_text(encoding='utf-8')) != expected:
            raise SystemExit(f'{path} does not match request()')
        print(f'{HERE.name}: batch.json matches request() ({len(expected["tests"])} tests).')


if __name__ == '__main__':
    main()
