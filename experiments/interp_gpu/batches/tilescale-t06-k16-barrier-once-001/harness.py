"""Per-rank harness for protocol-1 GPU batch `tilescale-t06-k16-barrier-once-001` (Refs #2587, K16).

Runs the project-written TileScale kernel for K16
(`bench/tilelang/tutorials/T06/k16_non_atomic_barrier_once.py`, mirroring Triton-distributed
`_barrier_all_intra_node_non_atomic_once_block` in `bench/dist/tutorials/T06/common_ops_fallback.py`)
on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5`, exclusive pair: no):

1. `k16_barrier/once_bank0`: one launch on bank 0 with target 1; flags `[1, 1, 0, 0]`.
2. `k16_barrier/inlined_two_rounds`: the K15 call sequence written out with the K16 kernel
   (bank 0 then bank 2, target 1, then both banks with target 2); flags `[2, 2, 2, 2]`, the
   value `t06-fallback-barrier-002` `two_n_word_control` records for Triton-distributed.
3. `k16_barrier/negative_wrong_bank`: control. The unmodified kernel runs on bank 2 instead
   of bank 0; flags `[0, 0, 1, 1]` disagree with the bank-0 prediction on 5/5 repeats.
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
KERNEL = 'k16_barrier'
SOURCE_REL = 'bench/tilelang/tutorials/T06/k16_non_atomic_barrier_once.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = 'a3852b234eada45015d75af1e0e757f6d91e011e130524d58f54f1aa05f6a2b7'
LOCAL_WORLD_SIZE = 2
FLAG_WORDS = 2 * LOCAL_WORLD_SIZE
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**22
VARIANT_CODES = {'control': 1, 'wrong_bank': 2}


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
    init_flags = _input_spec('init_flags', 'int32', [2, FLAG_WORDS], {'class': 'normal', 'seed': 6161, 'low': 0, 'high': 0})

    def make_case(test_id, variant, calls, spec_calls):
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
                'calls': calls,
                'spec_calls': spec_calls,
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

    two_rounds = [[0, 1], [2, 1], [0, 2], [2, 2]]
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'requires': {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale', 'free_memory_per_gpu_gib': 1},
        'timeout_s': 1200,
        'notes': [
            'Refs #2587, owner list 79 item 3c: protocol-1 distributed batch for the project-written bench/tilelang/tutorials/T06/k16_non_atomic_barrier_once.py (K16, no counterpart in TileScale 71e71457 / 9ba8a605) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test).',
            'Exclusive pair: no (no timing measurements, 16-byte flag buffers).',
            'No proof covers this source yet; the proof waits for the #2597 approach. The batch is evidence for the source only.',
            'Rule 10.6 cross-front-end comparison: k16_barrier/inlined_two_rounds runs the K15 call sequence (bank 0 then bank 2, target 1, then target 2) on a 2n = 4 word buffer; judge.py --triton-bundle compares its flags bit for bit with flags_final of t06-fallback-barrier-002 two_n_word_control ([2, 2, 2, 2]) without re-running Triton-distributed.',
            'Control k16_barrier/negative_wrong_bank runs the UNMODIFIED kernel with launch parameter BANK_OFFSET=2 instead of 0 (a launch-parameter change); predicted deterministic expected_mismatch ([0, 0, 1, 1] vs [1, 1, 0, 0]) on 5/5 repeats.',
            'Pre-run predictions: once_bank0 -> pass ([1, 1, 0, 0] on both ranks, 5/5); inlined_two_rounds -> pass ([2, 2, 2, 2], 5/5) and agree with t06-fallback-barrier-002 two_n_word_control; negative_wrong_bank -> expected_mismatch (5/5; flaky rejected).',
        ],
        'tests': [
            make_case('k16_barrier/once_bank0', 'control', [[0, 1]], [[0, 1]]),
            make_case('k16_barrier/inlined_two_rounds', 'control', two_rounds, two_rounds),
            make_case('k16_barrier/negative_wrong_bank', 'wrong_bank', [[2, 1]], [[0, 1]]),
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
    spec = importlib.util.spec_from_file_location('ts_t06_k16_barrier_once', SOURCE_PATH)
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
    if (launch['variant'] == 'control') != (launch['calls'] == launch['spec_calls']):
        raise ValueError('only the control variant may run the predicted call sequence')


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
            for bank, target in launch['calls']:
                if (bank, target) not in kernels:
                    kernels[(bank, target)] = _compile(
                        tilelang_mod, group, allocator, source.barrier_all_intra_node_non_atomic_once_block,
                        'barrier_all_intra_node_non_atomic_once_block',
                        LOCAL_WORLD_SIZE=ranks, FLAG_WORDS=launch['flag_words'],
                        BANK_OFFSET=bank, TARGET_VALUE=target, THREADS=launch['threads'],
                    )
            symm_flags = tilelang_mod.tensor((launch['flag_words'],), torch.int32, allocator=allocator)
            symm_flags.copy_(inputs['init_flags'][rank])
            torch.cuda.synchronize()
            dist.barrier(group)
            for bank, target in launch['calls']:
                kernels[(bank, target)](symm_flags)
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
