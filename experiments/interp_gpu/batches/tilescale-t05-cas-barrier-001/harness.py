"""Per-rank harness for protocol-1 GPU batch `tilescale-t05-cas-barrier-001` (Refs #2587, K11).

Exercises the project-authored TileScale port of Tutorial 05 K11
(`bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py`, mirroring
Triton-distributed `barrier_all_intra_node_atomic_cas_block` in
`bench/dist/tutorials/T05/common_ops_k11.py` via TileScale 71e71457's closest
admitted system-scope `T.wait_eq` + `T.st` + `T.sync_threads` barrier, since
pinned TileScale `71e71457` does not expose device-side `atomic_cas`) on one
H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at
`71e71457`, `free_memory_per_gpu_gib: 1`, `launcher: tilescale`, `repeats: 5`,
`Exclusive pair: no`):

1. `k11_barrier/single_round`: single barrier invocation (`rounds=1`,
   `SIGNAL_VALUE=1`, `RESET_VALUE=0`, `THREADS=128`), verifying all flags reset
   to `[0, 0]`.
2. `k11_barrier/multi_round_reuse`: four consecutive barrier invocations
   (`rounds=4`, `SIGNAL_VALUE=1`, `RESET_VALUE=0`, `THREADS=128`) on the same
   symmetric `symm_flag` buffer without host re-zeroing, verifying clean flag
   reuse leaving `[0, 0]`.
3. `k11_barrier/negative_nonzero_reset`: deterministic launch-parameter
   negative control on the UNMODIFIED `barrier_all_intra_node_kernel` passing
   `RESET_VALUE=2` (`rounds=1`), terminating cleanly and deterministically
   leaving `[2, 2]` instead of `[0, 0]` on 5/5 repeats.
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

K11_SOURCE_REL = 'bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py'
K11_SOURCE_PATH = ROOT / K11_SOURCE_REL
K11_SOURCE_SHA256 = '7313e2f44c1953cd9877f727a51a658911c4d6b45d1487dfa93ae2a56669531b'

SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**22


class TileScaleT05K11CompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def verify_source_bytes():
    """Verify unmodified pinned `k11_atomic_cas_barrier.py` SHA-256 and return its bytes."""
    raw = K11_SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != K11_SOURCE_SHA256:
        raise ValueError(f'{K11_SOURCE_REL} SHA-256 differs from pinned {K11_SOURCE_SHA256}')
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
    raw = verify_source_bytes()
    src_sha = sha256(raw).hexdigest()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    init_flags = _input_spec(
        'init_flags', 'int32', [2, 2],
        {'class': 'normal', 'seed': 5201, 'low': 0, 'high': 0},
    )

    def make_case(test_id, variant, rounds, signal_value, reset_value):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'k11_barrier',
                'variant': variant,
                'local_world_size': 2,
                'rounds': rounds,
                'signal_value': signal_value,
                'reset_value': reset_value,
                'threads': 128,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [init_flags],
            'outputs': [
                {'name': 'flags', 'dtype': 'int32', 'shape': [2], 'sentinel': SENTINEL_INT32},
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
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 1,
        },
        'timeout_s': 1200,
        'notes': [
            'Refs #2587 (TileScale T05 K11 port): protocol-1 distributed batch for project-authored bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, free_memory_per_gpu_gib=1, launcher=tilescale, 5 fresh repeats per test).',
            'Exclusive pair: no (no timing measurements, small tensors; free_memory_per_gpu_gib=1).',
            'Surface disclosure: pinned TileScale 71e71457 does not expose device-side atomic_cas; this port mirrors Triton-distributed K11 (common_ops_k11.py) using admitted system-scope T.wait_eq (acquire) + T.st (release) + T.sync_threads().',
            'This GPU batch runs 2-rank geometries (rounds=1 and rounds=4, THREADS=128) and does NOT run the reduced 3-rank single-round instance proved in bench/tilelang/tutorials/T05/K11Correct.lean.',
            'Rule 10.6 note: Triton-distributed K11 is an internal barrier invoked inside T05 (dist-tutorials-002 has no standalone K11 output tensor), so standalone judging uses the pure-Python reference tied to k11_atomic_cas_barrier.py::reference_barrier_all_intra_node.',
            'Negative control k11_barrier/negative_nonzero_reset runs the UNMODIFIED barrier_all_intra_node_kernel source with launch parameter RESET_VALUE=2 (a launch-parameter change, not the Lean AST source mutants k11_neg_scope_gpu/k11_neg_volatile_wait in K11Correct.lean); predicted deterministic expected_mismatch ([2, 2] vs [0, 0]) on 5/5 repeats.',
            'Pre-run predictions: k11_barrier/single_round -> pass ([0, 0] on both ranks, 5/5); k11_barrier/multi_round_reuse -> pass ([0, 0] on both ranks after 4 consecutive barrier calls without host re-zeroing, 5/5); k11_barrier/negative_nonzero_reset -> deterministic expected_mismatch ([2, 2] vs [0, 0], 5/5; flaky rejected).',
        ],
        'tests': [
            make_case('k11_barrier/single_round', 'control', 1, 1, 0),
            make_case('k11_barrier/multi_round_reuse', 'control', 4, 1, 0),
            make_case('k11_barrier/negative_nonzero_reset', 'nonzero_reset', 1, 1, 2),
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


def _load_module_from_path(path, mod_name):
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
        raise TileScaleT05K11CompileError(f'{label} compilation or initialization failed') from exc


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
    if launch.get('kernel') != 'k11_barrier':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}; expected 'k11_barrier'")
    raw = verify_source_bytes()
    if launch.get('source_sha256') != sha256(raw).hexdigest():
        raise ValueError('k11_atomic_cas_barrier.py source SHA-256 mismatch')


def _run_k11(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variant = launch.get('variant')
    if variant not in ('control', 'nonzero_reset'):
        raise ValueError(f'unsupported variant {variant!r}')
    local_world_size = int(launch['local_world_size'])
    rounds = int(launch['rounds'])
    signal_value = int(launch['signal_value'])
    reset_value = int(launch['reset_value'])
    threads = int(launch['threads'])

    if local_world_size != ranks:
        raise ValueError(f'local_world_size={local_world_size} must equal ranks={ranks}')
    if variant == 'control' and reset_value != 0:
        raise ValueError('control variant requires reset_value == 0')
    if variant == 'nonzero_reset' and (reset_value == 0 or rounds != 1):
        raise ValueError('nonzero_reset variant requires reset_value != 0 and rounds == 1')
    if set(inputs.keys()) != {'init_flags'} or set(outputs.keys()) != {'flags', 'topology'}:
        raise ValueError('unexpected inputs/outputs for k11_barrier')
    if tuple(inputs['init_flags'].shape) != (ranks, ranks):
        raise ValueError('k11_barrier init_flags shape mismatch')
    if tuple(outputs['flags'].shape) != (ranks,):
        raise ValueError('k11_barrier flags shape mismatch')
    if tuple(outputs['topology'].shape) != (4,):
        raise ValueError('k11_barrier topology shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    try:
        mod = _load_module_from_path(K11_SOURCE_PATH, 'ts_t05_k11_atomic_cas_barrier')
        try:
            raw_kernel = mod.barrier_all_intra_node_kernel(
                LOCAL_WORLD_SIZE=local_world_size,
                SIGNAL_VALUE=signal_value,
                RESET_VALUE=reset_value,
                THREADS=threads,
            )
        except Exception as exc:
            raise TileScaleT05K11CompileError('barrier_all_intra_node_kernel factory failed') from exc
        kernel = _compile_or_init(tilelang_mod, group, allocator, raw_kernel, 'barrier_all_intra_node_kernel')

        symm_flag = tilelang_mod.tensor((ranks,), torch.int32, allocator=allocator)
        symm_flag.copy_(inputs['init_flags'][rank])
        torch.cuda.synchronize()
        dist.barrier(group)

        for _ in range(rounds):
            kernel(symm_flag)
        torch.cuda.synchronize()
        dist.barrier(group)

        outputs['flags'].copy_(symm_flag)
        fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
        variant_code = {'control': 1, 'nonzero_reset': 2}[variant]
        outputs['topology'].copy_(
            torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
        )
        torch.cuda.synchronize()
        dist.barrier(group)
    finally:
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
        _run_k11(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description='Generate or check batch.json for tilescale-t05-cas-barrier-001.')
    parser.add_argument('--write', action='store_true', help='Write batch.json from request().')
    parser.add_argument('--check', action='store_true', help='Verify batch.json matches request().')
    args = parser.parse_args()
    if not args.write and not args.check:
        parser.error('specify --write and/or --check')
    expected = request()
    path = HERE / 'batch.json'
    rendered = json.dumps(expected, indent=2) + '\n'
    if args.write:
        path.write_text(rendered, encoding='utf-8')
    if args.check:
        actual = json.loads(path.read_text(encoding='utf-8'))
        if actual != expected:
            raise SystemExit(f'{path} does not match request()')
        print(f'{HERE.name}: batch.json matches request() ({len(expected["tests"])} tests).')


if __name__ == '__main__':
    main()
