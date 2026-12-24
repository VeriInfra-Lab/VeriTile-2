"""Per-rank harness for protocol-1 GPU batch `tilescale-t05-ring-reduce-002` (Refs #2587, K10).

Exercises the project-authored TileScale port of Tutorial 05 K10
(`bench/tilelang/tutorials/T05/k10_ring_reduce.py`, mirroring repaired
Triton-distributed `kernel_ring_reduce` in
`bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py`) on one H800
NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`free_memory_per_gpu_gib: 8`, `launcher: tilescale`, `repeats: 5`,
`Exclusive pair: no`). It supersedes `tilescale-t05-ring-reduce-001` (#2814),
which failed in NCCL before the kernel launch on a GPU with 1.25 GiB free; only
the batch id, `supersedes` and the free-memory requirement (1 -> 8 GiB) change:

1. `k10_ring_reduce/exact_aligned`: byte-identical input and output geometry to
   `dist-tutorials-002` `t05/exact_aligned` (`x`: `int8 [2, 512, 64]`, seed 5001,
   cast to `bf16`, `M_per_rank=256, N=64, num_splits=2`, output `reduced`:
   `bf16 [256, 64]`, sentinel `0x7fcd`) so offline Rule 10.6 cross-front-end
   comparison runs directly via `judge.py --triton-bundle` without re-running
   `dist-tutorials-002`.
2. `k10_ring_reduce/bf16_normal`: normal `bf16` input scaled by `0.25`
   (`M_per_rank=64, N=64, num_splits=2`, seed 5102) testing non-integer BF16
   cyclic ring accumulation.
3. `k10_ring_reduce/negative_single_split`: deterministic launch-parameter
   negative control on the UNMODIFIED `kernel_ring_reduce` kernel passing
   `NUM_SPLITS = 1` on `scatter_buf[:M_per_rank, :]` (omits rank 1's shard on
   5/5 repeats, deterministically disagreeing with the 2-rank reference and
   matching the single-split reference).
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

K10_SOURCE_REL = 'bench/tilelang/tutorials/T05/k10_ring_reduce.py'
K10_SOURCE_PATH = ROOT / K10_SOURCE_REL
K10_SOURCE_SHA256 = '5f269ec8979d53fac270a7d92b9cd401b0ed3eabc81e5ac8da443ddd196391e0'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**24


class TileScaleT05K10CompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def verify_source_bytes():
    """Verify unmodified pinned `k10_ring_reduce.py` SHA-256 and return its bytes."""
    raw = K10_SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != K10_SOURCE_SHA256:
        raise ValueError(f'{K10_SOURCE_REL} SHA-256 differs from pinned {K10_SOURCE_SHA256}')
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

    # Exact byte-identical input specification to `dist-tutorials-002` `t05/exact_aligned`.
    exact_x = _input_spec('x', 'int8', [2, 512, 64], {'class': 'normal', 'seed': 5001})
    normal_x = _input_spec('x', 'bf16', [2, 128, 64], {'class': 'normal', 'seed': 5102})

    def make_case(
        test_id,
        variant,
        m_per_rank,
        n_dim,
        num_splits,
        input_cast,
        input_scale,
        inp,
    ):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'k10_ring_reduce',
                'variant': variant,
                'M_per_rank': m_per_rank,
                'N': n_dim,
                'num_splits': num_splits,
                'block_m': 16,
                'block_n': 64,
                'threads': 128,
                'begin_offset': 0,
                'input_cast': input_cast,
                'input_scale': input_scale,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [inp],
            'outputs': [
                {'name': 'reduced', 'dtype': 'bf16', 'shape': [m_per_rank, n_dim], 'sentinel': SENTINEL_BF16},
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
        'supersedes': 'tilescale-t05-ring-reduce-001',
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 8,
        },
        'timeout_s': 1200,
        'notes': [
            'Refs #2587 (TileScale T05 K10 port): protocol-1 distributed batch for project-authored bench/tilelang/tutorials/T05/k10_ring_reduce.py on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, free_memory_per_gpu_gib=8, launcher=tilescale, 5 fresh repeats per test).',
            'Exclusive pair: no (no timing measurements, small tensors; free_memory_per_gpu_gib=8).',
            'Rerun of tilescale-t05-ring-reduce-001 (#2814), which ended before the kernel launch: rank 0 hit NCCL Error 1 (unhandled cuda error) in dist.all_to_all_single on a GPU with 1.25 GiB free. Sources, tests, inputs and predictions are unchanged; only the batch id, supersedes and free_memory_per_gpu_gib (1 -> 8) differ.',
            'This GPU batch runs 2-rank BF16 geometries (M_per_rank=256/64, N=64, BLOCK_M=16, BLOCK_N=64, THREADS=128) and does NOT run the reduced 3-rank int32 instance proved in bench/tilelang/tutorials/T05/K10Correct.lean.',
            'Rule 10.6 cross-front-end comparison: k10_ring_reduce/exact_aligned uses the exact byte-identical input tensor x (int8 [2, 512, 64], seed 5001, cast to bf16) and output tensor spec reduced (bf16 [256, 64], sentinel 0x7fcd) as dist-tutorials-002 t05/exact_aligned (#1863); offline paired judging runs via judge.py --triton-bundle without re-executing dist-tutorials-002.',
            'Negative control k10_ring_reduce/negative_single_split runs the UNMODIFIED kernel_ring_reduce source with launch parameter NUM_SPLITS=1 on scatter_buf[:M_per_rank, :] (a launch-parameter change, not the Lean AST source mutants in K10Correct.lean); predicted deterministic expected_mismatch on 5/5 repeats.',
            'Pre-run predictions: k10_ring_reduce/exact_aligned -> pass bit-for-bit (0 ULP) and agree bit-for-bit with dist-tutorials-002 t05/exact_aligned; k10_ring_reduce/bf16_normal -> pass (<= 2 BF16 ULP, expected bit-identical); k10_ring_reduce/negative_single_split -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
        ],
        'tests': [
            make_case('k10_ring_reduce/exact_aligned', 'control', 256, 64, 2, 'bf16', 1.0, exact_x),
            make_case('k10_ring_reduce/bf16_normal', 'control', 64, 64, 2, 'none', 0.25, normal_x),
            make_case('k10_ring_reduce/negative_single_split', 'single_split', 256, 64, 1, 'bf16', 1.0, exact_x),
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
        raise TileScaleT05K10CompileError(f'{label} compilation or initialization failed') from exc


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
    if launch.get('kernel') != 'k10_ring_reduce':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}; expected 'k10_ring_reduce'")
    raw = verify_source_bytes()
    if launch.get('source_sha256') != sha256(raw).hexdigest():
        raise ValueError('k10_ring_reduce.py source SHA-256 mismatch')


def _run_k10(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology):
    variant = launch.get('variant')
    if variant not in ('control', 'single_split'):
        raise ValueError(f'unsupported variant {variant!r}')
    m_per_rank = int(launch['M_per_rank'])
    n_dim = int(launch['N'])
    num_splits = int(launch['num_splits'])
    block_m = int(launch['block_m'])
    block_n = int(launch['block_n'])
    threads = int(launch['threads'])
    begin_offset = int(launch['begin_offset'])
    scale = float(launch['input_scale'])

    expected_splits = ranks if variant == 'control' else 1
    if num_splits != expected_splits:
        raise ValueError(f'variant {variant!r} requires num_splits == {expected_splits}; got {num_splits}')
    if set(inputs.keys()) != {'x'} or set(outputs.keys()) != {'reduced', 'topology'}:
        raise ValueError('unexpected inputs/outputs for k10_ring_reduce')
    if tuple(inputs['x'].shape) != (ranks, ranks * m_per_rank, n_dim):
        raise ValueError('k10_ring_reduce x shape mismatch')
    if tuple(outputs['reduced'].shape) != (m_per_rank, n_dim):
        raise ValueError('k10_ring_reduce reduced shape mismatch')
    if tuple(outputs['topology'].shape) != (4,):
        raise ValueError('k10_ring_reduce topology shape mismatch')

    allocator = tilelang_mod.get_allocator(
        size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
        local_rank=rank, num_local_ranks=ranks, group=group,
    )
    try:
        mod = _load_module_from_path(K10_SOURCE_PATH, 'ts_t05_k10_ring_reduce')
        try:
            raw_kernel = mod.kernel_ring_reduce(
                M_PER_RANK=m_per_rank,
                N=n_dim,
                NUM_SPLITS=num_splits,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                THREADS=threads,
                BEGIN_OFFSET=begin_offset,
                dtype='bfloat16',
            )
        except Exception as exc:
            raise TileScaleT05K10CompileError('kernel_ring_reduce factory failed') from exc
        kernel = _compile_or_init(tilelang_mod, group, allocator, raw_kernel, 'kernel_ring_reduce')

        x_src = inputs['x'][rank]
        if launch['input_cast'] == 'bf16':
            x_bf16 = x_src.to(torch.bfloat16).contiguous()
        else:
            x_bf16 = (x_src.to(torch.float32) * scale).to(torch.bfloat16).contiguous()

        scatter_buf = torch.empty((ranks * m_per_rank, n_dim), dtype=torch.bfloat16, device='cuda')
        out_buf = torch.empty((m_per_rank, n_dim), dtype=torch.bfloat16, device='cuda')

        torch.cuda.synchronize()
        dist.barrier(group)
        dist.all_to_all_single(scatter_buf, x_bf16, group=group)
        torch.cuda.synchronize()
        dist.barrier(group)

        c_input = scatter_buf if num_splits == ranks else scatter_buf[:m_per_rank, :].contiguous()
        kernel(c_input, out_buf)
        torch.cuda.synchronize()
        dist.barrier(group)

        outputs['reduced'].copy_(out_buf)
        fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
        variant_code = {'control': 1, 'single_split': 2}[variant]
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
        _run_k10(rank, ranks, inputs, outputs, launch, torch, dist, tilelang_mod, group, topology)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description='Generate or check batch.json for tilescale-t05-ring-reduce-002.')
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
