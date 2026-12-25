"""Per-rank harness for protocol-1 GPU batch `tilescale-t08-k21-add-continuous-001` (Refs #2587, K21).

Runs the project-written (项目自写) TileScale K21 source
`bench/tilelang/tutorials/T08/k21_add_continuous.py` (`add_continuous_kernel`, owner list 79
item 3c; not an upstream TileScale kernel) on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`,
`env: tilescale` at `71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test). K21
issues no communication: each rank adds its own `lhs` and `rhs` rows. The pair and the TileScale
launcher are kept so that the run uses the same runtime path as the other TileScale tutorial
batches. `out` has `PAD` extra elements past `N`; the harness fills the whole buffer with the
sentinel and passes the first `N` elements to the kernel, so writes outside the mask or blocks the
grid-stride loop misses stay visible.

1. `k21_add/aligned`: `N=4096, BLOCK_SIZE=512, NUM_CTAS=4` (8 blocks, 2 per CTA), exact integer
   `int8 [-64, 64]` inputs cast to `bfloat16`.
2. `k21_add/ragged`: `N=1000, BLOCK_SIZE=256, NUM_CTAS=3` (4 blocks, a 232-element tail), normal
   `bfloat16` inputs.
3. `k21_add/negative_zero_rhs`: control; the unmodified kernel gets a zero `rhs` at the ragged
   geometry with the exact inputs. It must mismatch the reference that keeps `rhs` on 5/5 repeats.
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
SOURCE_REL = 'bench/tilelang/tutorials/T08/k21_add_continuous.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '13741b55529b1aec68b1f145725217be81000c52c5292523e768966059607550'
KERNEL = 'add_continuous_kernel'
VARIANTS = {'control': 1, 'zero_rhs': 2}
PAD = 24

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

    def operands(n, dtype, seed, gen):
        return [_input_spec(name, dtype, [2, n], dict(gen, seed=seed + k)) for k, name in enumerate(('lhs', 'rhs'))]

    exact_gen = {'class': 'normal', 'low': -64, 'high': 64}
    aligned_in = operands(4096, 'int8', 258811, exact_gen)
    ragged_in = operands(1000, 'bf16', 258813, {'class': 'normal'})
    control_in = operands(1000, 'int8', 258815, exact_gen)

    def make_test(test_id, variant, n, block_size, num_ctas, input_cast, in_specs):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': KERNEL,
                'variant': variant,
                'world_size': 2,
                'n': n,
                'block_size': block_size,
                'num_ctas': num_ctas,
                'pad': PAD,
                'threads': 128,
                'dtype': 'bfloat16',
                'input_cast': input_cast,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': in_specs,
            'outputs': [
                {'name': 'out', 'dtype': 'bf16', 'shape': [n + PAD], 'sentinel': SENTINEL_BF16},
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
            'Refs #2587 (K21, owner list 79 item 3c): protocol-1 distributed batch for the project-written (\u9879\u76ee\u81ea\u5199) TileScale source bench/tilelang/tutorials/T08/k21_add_continuous.py, not an upstream TileScale kernel, on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). K21 is local: each rank adds its own rows. Exclusive pair: no.',
            'Pre-run predictions: k21_add/aligned (N=4096, BLOCK_SIZE=512, NUM_CTAS=4, exact integers) -> bit-identical pass with the PAD tail still sentinel; k21_add/ragged (N=1000, BLOCK_SIZE=256, NUM_CTAS=3, normal bf16) -> bit-identical pass (one correctly rounded BF16 add per element); k21_add/negative_zero_rhs (rhs zeroed) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'The batch keeps the A8 platform check of the TileScale tutorial batches; the kernel issues no communication. No Lean proof exists for this source; the proof waits for the #2597 approach.',
        ],
        'tests': [
            make_test('k21_add/aligned', 'control', 4096, 512, 4, 'bf16', aligned_in),
            make_test('k21_add/ragged', 'control', 1000, 256, 3, 'none', ragged_in),
            make_test('k21_add/negative_zero_rhs', 'zero_rhs', 1000, 256, 3, 'bf16', control_in),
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
    if launch.get('world_size') != ranks or launch.get('pad') != PAD:
        raise ValueError('K21 world_size must equal ranks and pad must match the request')
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('K21 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    n = int(launch['n'])

    if set(inputs.keys()) != {'lhs', 'rhs'} or set(outputs.keys()) != {'out', 'topology'}:
        raise ValueError('unexpected inputs/outputs for K21 add_continuous')
    if any(tuple(inputs[k].shape) != (ranks, n) for k in ('lhs', 'rhs')):
        raise ValueError('K21 operand shape mismatch')
    if tuple(outputs['out'].shape) != (n + PAD,):
        raise ValueError('K21 out shape mismatch')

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
                mod = _load_source_module(tmp, 'k21_add_continuous.py', raw, 'ts_t08_k21')
                try:
                    raw_k = mod.add_continuous_kernel(
                        N=n,
                        BLOCK_SIZE=int(launch['block_size']),
                        NUM_CTAS=int(launch['num_ctas']),
                        THREADS=int(launch['threads']),
                        dtype=launch['dtype'],
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError(f'{KERNEL} factory failed') from exc
                kernel = _compile_or_init(tilelang_mod, group, allocator, raw_k, KERNEL)

            lhs = tilelang_mod.tensor((n,), torch.bfloat16, allocator=allocator)
            rhs = tilelang_mod.tensor((n,), torch.bfloat16, allocator=allocator)
            out_full = tilelang_mod.tensor((n + PAD,), torch.bfloat16, allocator=allocator)
            lhs.copy_(inputs['lhs'][rank].to(torch.bfloat16))
            if launch['variant'] == 'zero_rhs':
                rhs.zero_()
            else:
                rhs.copy_(inputs['rhs'][rank].to(torch.bfloat16))
            out_full.view(torch.int16).fill_(int(SENTINEL_BF16, 16))

            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(lhs, rhs, out_full[:n])
            torch.cuda.synchronize()
            dist.barrier(group)

            outputs['out'].copy_(out_full)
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
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t08-k21-add-continuous-001 batch.json.')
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
