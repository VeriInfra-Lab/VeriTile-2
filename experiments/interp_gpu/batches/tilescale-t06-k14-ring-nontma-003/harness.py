"""Per-rank harness for protocol-1 GPU batch `tilescale-t06-k14-ring-nontma-003` (Refs #2587, K14).

Runs the project-written TileScale kernel for K14
(`bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py`, mirroring Triton-distributed
`kernel_ring_reduce_non_tma` in `bench/dist/tutorials/T06/reduce_scatter_final.py`) on one
H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5`, exclusive pair: no). Inputs, expansion and launch
geometry (`num_programs = 16`, `BLOCK_SIZE = 32768`) are those of `t06-ring-nontma-002`:

1. `k14_ring_nontma/normal`: `M = 576`, `N = 2048` (18 full blocks per rank).
2. `k14_ring_nontma/boundary`: `M = 526`, `N = 2050` (the last block is masked).
3. `k14_ring_nontma/negative_single_split`: control. The unmodified kernel runs with
   `NUM_SPLITS = 1` on the first segment, so rank 1's shard is dropped on 5/5 repeats.

Each rank expands its `int8` band into exact BF16 values, scatters with
`dist.all_to_all_single` (the T06 intra-node scatter on one node) and runs the kernel on
the gathered buffer. The output is followed by a 32768-word guard filled with 992.0.
"""
import argparse
from functools import lru_cache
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
KERNEL = 'k14_ring_nontma'
SOURCE_REL = 'bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = '2a0a49f28cdf5dbbd6269701d7e467e46ff35d8c5a2f1112b350b96189f2417f'
SENTINEL_INT32 = '0x80000000'
SENTINEL_BF16 = '0x7fcd'
GUARD_ELEMS = 32768
GUARD_CANARY_BF16 = 992.0  # exact BF16 0x4478, as in t06-ring-nontma-002
ALLOCATOR_BYTES = 2**22
VARIANT_CODES = {'control': 1, 'single_split': 2}


class TileScaleCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def verify_source_bytes():
    raw = SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 differs from pinned {SOURCE_SHA256}')
    return raw


@lru_cache(maxsize=None)
def _digest(dtype, shape, gen_json):
    return gen_inputs.generate(dtype, list(shape), json.loads(gen_json)).sha256()


def _input_spec(name, dtype, shape, gen):
    # Cached: generating the 131k-element bands takes about 0.4 s each and request() runs often.
    sha = _digest(dtype, tuple(shape), json.dumps(gen, sort_keys=True))
    return {'name': name, 'dtype': dtype, 'shape': list(shape), 'gen': dict(gen), 'sha256': sha}


def request():
    src_sha = sha256(verify_source_bytes()).hexdigest()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    def make_case(test_id, variant, m, n, num_splits, gen):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': KERNEL,
                'variant': variant,
                'M': m,
                'N': n,
                'band_rows': 32,
                'num_splits': num_splits,
                'block_size': 32768,
                'num_programs': 16,
                'threads': 128,
                'begin_offset': 0,
                'guard_elems': GUARD_ELEMS,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [_input_spec('x_band', 'int8', [2, 32, n], gen)],
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [m // 2, n], 'sentinel': SENTINEL_BF16},
                {'name': 'guard', 'dtype': 'bf16', 'shape': [GUARD_ELEMS], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 600,
        }

    normal = {'class': 'normal', 'seed': 6141, 'low': -90, 'high': 90}
    boundary = {'class': 'boundary', 'seed': 6142, 'low': -90, 'high': 90}
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'requires': {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale', 'free_memory_per_gpu_gib': 8},
        'timeout_s': 2400,
        'notes': [
            'Refs #2587, owner list 79 item 3c: protocol-1 distributed batch for the project-written bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py (K14, no counterpart in TileScale 71e71457 / 9ba8a605) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test).',
            'Exclusive pair: no (no timing measurements, under 16 MiB per GPU).',
            'Supersedes tilescale-t06-k14-ring-nontma-002: -001 (#2866) and its exact copy -002 (#2890) both failed in the dist.all_to_all_single scatter with NCCL Error 1 (unhandled cuda error) before launch, on pairs with 1.3 and 2.3 GiB free. free_memory_per_gpu_gib is raised from 1 to 8 (CUDA context, torch, NCCL communicator buffers and TileLang JIT per process, with margin), and each rank sets NCCL_DEBUG=WARN unless the operator set it (WARN prints the CUDA failure behind an NCCL error without the INIT lines that log the interface address). Source, cases, inputs, predictions and judge are those of -002.',
            'No proof covers this source yet; the proof waits for the #2597 approach. The batch is evidence for the source only.',
            'Inputs, the band expansion (values in [-97, 97], 2-rank sums exact in BF16), the 32768-word 992.0 guard and the launch geometry (16 programs, BLOCK_SIZE 32768) are those of t06-ring-nontma-002; the per-thread loop runs 128 threads per program instead of a 32-warp vector.',
            'Rule 10.6 cross-front-end comparison: judge.py --triton-bundle compares output of k14_ring_nontma/normal and k14_ring_nontma/boundary bit for bit with output of t06-ring-nontma-002 t06_ring_nontma/normal and t06_ring_nontma/boundary without re-running Triton-distributed.',
            'Control k14_ring_nontma/negative_single_split runs the UNMODIFIED kernel with launch parameter NUM_SPLITS=1 on the first gathered segment (a launch-parameter change); predicted deterministic expected_mismatch on 5/5 repeats (output equals rank 0 shard only).',
            'Pre-run predictions: normal -> pass bit for bit (5/5) and agree with t06-ring-nontma-002 normal; boundary -> pass bit for bit with the guard untouched (5/5) and agree with t06-ring-nontma-002 boundary; negative_single_split -> expected_mismatch (5/5; flaky rejected).',
        ],
        'tests': [
            make_case('k14_ring_nontma/normal', 'control', 576, 2048, 2, normal),
            make_case('k14_ring_nontma/boundary', 'control', 526, 2050, 2, boundary),
            make_case('k14_ring_nontma/negative_single_split', 'single_split', 576, 2048, 1, normal),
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
    spec = importlib.util.spec_from_file_location('ts_t06_k14_ring_nontma', SOURCE_PATH)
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
    if launch['M'] % ranks or launch['num_splits'] != (ranks if launch['variant'] == 'control' else 1):
        raise ValueError('M must split over ranks; only the single_split control may change num_splits')
    if launch.get('begin_offset') != 0 or launch.get('guard_elems') != GUARD_ELEMS:
        raise ValueError('begin_offset must be 0 and guard_elems fixed')


def expand_rank_input(torch, x_band_rank, m, n, rank):
    """Expand `[band_rows, N]` int8 into `[M, N]` exact BF16 (verbatim t06-ring-nontma-002 rule)."""
    band_rows, band_cols = int(x_band_rank.shape[0]), int(x_band_rank.shape[1])
    if band_cols != n:
        raise ValueError(f"x_band width {band_cols} != N={n}")
    reps = (m + band_rows - 1) // band_rows
    row_ids = torch.arange(m, dtype=torch.int32, device=x_band_rank.device)
    band_ids = torch.div(row_ids, band_rows, rounding_mode="floor")
    shifts = ((band_ids * 3 + int(rank) * 5) % 15) - 7
    x_int = x_band_rank.to(torch.int32).repeat(reps, 1)[:m, :] + shifts[:, None]
    return x_int.to(torch.bfloat16).contiguous()


def run(rank, ranks, inputs, outputs, launch):
    check_launch(rank, ranks, launch)
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires a single-node launch with LOCAL_RANK == RANK')
    # WARN, not INFO: INFO's INIT lines log the interface IP, which gpurun's scrub keeps (#2896 review).
    os.environ.setdefault('NCCL_DEBUG', 'WARN')
    import torch
    import torch.distributed as dist

    m, n = launch['M'], launch['N']
    elems = (m // ranks) * n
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
            kernel = _compile(
                tilelang_mod, group, allocator, _load_source().kernel_ring_reduce_non_tma, 'kernel_ring_reduce_non_tma',
                ELEMS_PER_RANK=elems, NUM_SPLITS=launch['num_splits'], BLOCK_SIZE=launch['block_size'],
                NUM_PROGRAMS=launch['num_programs'], THREADS=launch['threads'],
                BEGIN_OFFSET=launch['begin_offset'], dtype='bfloat16',
            )
            x = expand_rank_input(torch, inputs['x_band'][rank], m, n, rank)
            gathered = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
            backing = torch.empty((elems + GUARD_ELEMS,), dtype=torch.bfloat16, device='cuda')
            backing[:elems].copy_(outputs['output'].reshape(-1))
            backing[elems:].fill_(GUARD_CANARY_BF16)
            torch.cuda.synchronize()
            dist.barrier(group)
            dist.all_to_all_single(gathered, x, group=group)
            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(gathered.reshape(-1)[:launch['num_splits'] * elems], backing[:elems])
            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['output'].copy_(backing[:elems].view(m // ranks, n))
            outputs['guard'].copy_(backing[elems:])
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
