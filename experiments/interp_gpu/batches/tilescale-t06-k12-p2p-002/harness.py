"""Per-rank harness for protocol-1 GPU batch `tilescale-t06-k12-p2p-002` (Refs #2587, K12).

Supersedes `tilescale-t06-k12-p2p-001`: the wide case is now an expected compile refusal.

Runs the project-written TileScale kernel for K12
(`bench/tilelang/tutorials/T06/k12_inter_node_p2p.py`, mirroring Triton-distributed
`kernel_inter_node_p2p_for_same_local_rank` in
`bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py`) on one H800 NVLink pair
(`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`, `launcher: tilescale`,
`repeats: 5`, exclusive pair: no). The kernel runs with `LOCAL_WORLD_SIZE = 1`, so the two
ranks are two logical nodes; TileScale `71e71457` has no inter-node transport.

1. `k12_p2p/logical_nodes`: `M_PER_RANK = 128`, `N = 64`, `OFFSET = 0`.
2. `k12_p2p/logical_nodes_wide`: `M_PER_RANK = 32`, `N = 1024`, `OFFSET = 0`. Expected compile
   refusal: TileScale `71e71457` refused this shape in `-001` (`EXPECTED_REFUSAL`).
3. `k12_p2p/negative_offset_self`: control. The unmodified kernel runs with `OFFSET = 1`,
   so with two nodes every rank puts into its own output on 5/5 repeats.
4. `k12_p2p/sweep_m<M>_n<N>` (`SWEEP`): compile only, one attempt, prediction `record`. Each rank
   compiles the kernel and writes only `topology`; the judge records `compiled` or
   `expected_refusal` to locate the threshold (#2865, option (b)); neither is a verdict.

Each rank fills its symmetric output with 992.0, synchronizes, launches once and
synchronizes again; the peer slice must hold the peer's input and the own slice stays 992.0.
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
KERNEL = 'k12_p2p'
SOURCE_REL = 'bench/tilelang/tutorials/T06/k12_inter_node_p2p.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = 'bdbccca4d97fc0d851b9a8552bae580dcd979c74ea8463e8d03355bc5e39e375'
SENTINEL_INT32 = '0x80000000'
SENTINEL_BF16 = '0x7fcd'
OUTPUT_INIT_BF16 = 992.0  # exact BF16 0x4478, outside the int8 input range
ALLOCATOR_BYTES = 2**22
VARIANT_CODES = {'control': 1, 'offset_self': 2}
COMPILE_ONLY_CODE = 3  # topology[3] of a compile-only sweep case
# Compile-only sweep (M_PER_RANK, N): N in {256, 512, 768} at M = 32, and M*N = 24576 at N = 512. M*N = 16384 at
# N = 512 is (32, 512), already in the first set.
SWEEP = ((32, 256), (32, 512), (32, 768), (48, 512))
# The exact lowering error of `tilescale-t06-k12-p2p-001` at M_PER_RANK=32, N=1024 (#2865, verdict 8034127511).
EXPECTED_REFUSAL = "tvm.error.InternalError: Can't fetch the lanes of a scalable vector at a compile time."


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

    def make_case(test_id, variant, m_per_rank, n, offset, seed, refusal=None, record=False):
        case = {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': KERNEL,
                'variant': variant,
                'local_world_size': 1,
                'nnodes': 2,
                'M_per_rank': m_per_rank,
                'N': n,
                'offset': offset,
                'spec_offset': 0,
                'threads': 128,
                'output_init': OUTPUT_INIT_BF16,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [_input_spec('x', 'int8', [2, 2 * m_per_rank, n], {'class': 'normal', 'seed': seed, 'low': -90, 'high': 90})],
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [2 * m_per_rank, n], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }
        if refusal:
            case['expected_refusal'] = refusal
        if record:
            case['prediction'] = 'record'
            case['launch']['compile_only'] = True
            case['outputs'] = [o for o in case['outputs'] if o['name'] == 'topology']
            case['repeats'] = 1
        return case

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': 'tilescale-t06-k12-p2p-001',
        'requires': {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale', 'free_memory_per_gpu_gib': 1},
        'timeout_s': 1200,
        'notes': [
            'Refs #2587, owner list 79 item 3c: protocol-1 distributed batch for the project-written bench/tilelang/tutorials/T06/k12_inter_node_p2p.py (K12, no counterpart in TileScale 71e71457 / 9ba8a605) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test).',
            'Exclusive pair: no (no timing measurements, under 1 MiB per GPU).',
            'No proof covers this source yet; the proof waits for the #2597 approach. The batch is evidence for the source only.',
            'Logical nodes only: LOCAL_WORLD_SIZE=1 makes the two ranks of one machine two nodes; T.put_block is a plain NVLink peer copy, not an NVSHMEM inter-node put, so the batch says nothing about inter-node transport.',
            'Rule 10.6 note: Triton-distributed K12 is a stage inside the T06 pipeline (tutorials-repaired-001 records only the final reduce-scatter output), so there is no standalone Triton-distributed K12 output to compare; the judge uses the pure-Python reference reference_inter_node_p2p of the source.',
            'Control k12_p2p/negative_offset_self runs the UNMODIFIED kernel with launch parameter OFFSET=1 (a launch-parameter change): with two nodes, remote_node_id equals node_id, each rank puts into its own output and the peer slice keeps 992.0; predicted deterministic expected_mismatch on 5/5 repeats.',
            'Supersedes tilescale-t06-k12-p2p-001 (#2865): there logical_nodes_wide (M_PER_RANK=32, N=1024) failed to lower on both ranks with the TileScale 71e71457 error in its expected_refusal field. The case is kept unchanged and is now predicted to be refused at compile time.',
            'Pre-run predictions: logical_nodes -> pass bit for bit (5/5); logical_nodes_wide -> compile_error on its first attempt with the expected_refusal message on stderr once per rank; negative_offset_self -> expected_mismatch (5/5; flaky rejected).',
            'Compile-only sweep (#2865, coordinator option (b)): k12_p2p/sweep_m<M>_n<N> at (M_PER_RANK, N) = (32, 256), (32, 512), (32, 768), (48, 512), one attempt each. Each rank compiles the kernel and writes only its topology output; the kernel is not launched. Prediction record: the judge reports compiled or expected_refusal, neither fails the batch, and neither is a verdict; the cases only locate the threshold.',
        ],
        'tests': [
            make_case('k12_p2p/logical_nodes', 'control', 128, 64, 0, 6121),
            make_case('k12_p2p/logical_nodes_wide', 'control', 32, 1024, 0, 6122, refusal=EXPECTED_REFUSAL),
            make_case('k12_p2p/negative_offset_self', 'offset_self', 128, 64, 1, 6121),
            *(make_case(f'k12_p2p/sweep_m{m}_n{n}', 'control', m, n, 0, 6123 + i, refusal=EXPECTED_REFUSAL, record=True)
              for i, (m, n) in enumerate(SWEEP)),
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
    spec = importlib.util.spec_from_file_location('ts_t06_k12_p2p', SOURCE_PATH)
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
    if launch.get('local_world_size') != 1 or launch.get('nnodes') != ranks or launch.get('spec_offset') != 0:
        raise ValueError('two logical nodes of one rank each, predicted offset 0')
    if (launch['variant'] == 'control') != (launch['offset'] == launch['spec_offset']):
        raise ValueError('only the control variant may run the predicted offset')
    if launch.get('output_init') != OUTPUT_INIT_BF16:
        raise ValueError('output_init is fixed')
    if launch.get('compile_only', False) not in (False, True) or (launch.get('compile_only') and launch['variant'] != 'control'):
        raise ValueError('compile_only is a flag of control-variant sweep cases')


def run(rank, ranks, inputs, outputs, launch):
    check_launch(rank, ranks, launch)
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires a single-node launch with LOCAL_RANK == RANK')
    import torch
    import torch.distributed as dist

    m, n, nnodes = launch['M_per_rank'], launch['N'], launch['nnodes']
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
                tilelang_mod, group, allocator, _load_source().kernel_inter_node_p2p_for_same_local_rank,
                'kernel_inter_node_p2p_for_same_local_rank',
                LOCAL_WORLD_SIZE=launch['local_world_size'], NNODES=nnodes, M_PER_RANK=m, N=n,
                OFFSET=launch['offset'], THREADS=launch['threads'], dtype='bfloat16',
            )
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            if launch.get('compile_only'):
                # Sweep case: the compile is the observation; the kernel is not launched.
                outputs['topology'].copy_(torch.tensor(
                    [rank, ranks, fullmesh, COMPILE_ONLY_CODE], dtype=torch.int32, device=outputs['topology'].device,
                ))
                torch.cuda.synchronize()
                dist.barrier(group)
                return
            symm_input = tilelang_mod.tensor((nnodes * m, n), torch.bfloat16, allocator=allocator)
            symm_output = tilelang_mod.tensor((nnodes * m, n), torch.bfloat16, allocator=allocator)
            symm_input.copy_(inputs['x'][rank].to(torch.bfloat16))
            symm_output.fill_(launch['output_init'])
            torch.cuda.synchronize()
            dist.barrier(group)
            kernel(symm_input, symm_output)
            torch.cuda.synchronize()
            dist.barrier(group)
            outputs['output'].copy_(symm_output)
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
