"""Batch generator and compile-only harness for `deepep-syncwarp-001` (owner list 84 item 4 (a), #2597, #2963).

Compiles DeepEP K25 (`dispatch_kernel`), K26 (`cached_dispatch_kernel`) and K28 (`combine_kernel`), the
unmodified copies `bench/tilelang/deepep_v1/intranode/dispatch.py` and `combine.py` of TileScale
`9ba8a605`, with the pinned TileScale `9ba8a605` JIT (`env: tilescale-deepep`) at 2, 4 and 8 ranks, and
exports the generated CUDA source. No kernel is launched. `judge.py` lists every `__syncwarp` call of the
generated kernel (the lowering of `T.sync_warp()` at `DD:317/339`, `DD:587/608`, `DC:180/289/348`) with its
argument text, its line and the control conditions around it, and flags a mask argument, a site-count mismatch,
a partial warp and a lane-dependent condition.

Outputs of each test:
- `cuda_source` (`uint8[262144]`): the generated CUDA (`kernel.get_kernel_source()`), UTF-8, zero-padded.
- `meta` (`int32[8]`): `[source_len, kernel, num_ranks, hidden, num_topk, num_experts, num_tokens, compiled]`
  with `kernel` 25, 26 or 28.
"""
import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

TILESCALE_COMMIT = '9ba8a605d347f600a95d0275e2639cb00122c084'
PORT_REL = 'examples/distributed/deepseek_deepep'
SOURCES = {  # repository copy -> (checkout file, SHA-256)
    'dispatch': ('bench/tilelang/deepep_v1/intranode/dispatch.py', f'{PORT_REL}/intranode/dispatch.py',
                 '39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb'),
    'combine': ('bench/tilelang/deepep_v1/intranode/combine.py', f'{PORT_REL}/intranode/combine.py',
                '3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768'),
}
SOURCE_CAPACITY = 262144
NUM_SMS = 20  # deepep_utils.py:14
# deepep_utils.py:46-48 (dispatch) and :76-78 (combine): (num_max_nvl_chunked_send_tokens, ..._recv_tokens).
DISPATCH_CONFIG = {2: (24, 256), 4: (6, 256), 8: (6, 256)}
COMBINE_CONFIG = {2: (10, 256), 4: (9, 256), 8: (4, 256)}
# Kernel row -> (module, factory, `T.sync_warp()` source sites in source order).
KERNELS = {
    25: ('dispatch', 'dispatch_kernel', ('DD:317', 'DD:339')),
    26: ('dispatch', 'cached_dispatch_kernel', ('DD:587', 'DD:608')),
    28: ('combine', 'combine_kernel', ('DC:180', 'DC:289', 'DC:348')),
}
# (name, num_ranks, hidden, num_topk, num_experts, num_tokens). r2 is the geometry of deepep-v1-intranode-001.
GEOMETRIES = (
    ('r2', 2, 64, 2, 8, 40),
    ('r4', 4, 64, 4, 16, 40),
    ('r8', 8, 64, 8, 64, 40),
    ('r8_h7168', 8, 7168, 8, 256, 4096),
)


class SyncWarpCompileError(Exception):
    """JIT failure; gpurun maps it to status `compile_error`."""


def verify_file(path, expected, label):
    digest = sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f'{label} SHA-256 {digest} differs from pinned {expected}')
    return digest


def request():
    for rel, _, digest in SOURCES.values():
        verify_file(ROOT / rel, digest, rel)
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'
    tests = []
    for kernel, (module, factory, sites) in KERNELS.items():
        for name, ranks, hidden, topk, experts, tokens in GEOMETRIES:
            send, recv = (COMBINE_CONFIG if kernel == 28 else DISPATCH_CONFIG)[ranks]
            tests.append({
                'id': f'k{kernel}/{name}',
                'frontend': 'tilescale',
                'entry': entry,
                'ledger_rows': [f'K{kernel}'],
                'launch': {
                    'kernel': kernel, 'factory': factory, 'num_ranks': ranks, 'hidden': hidden,
                    'num_topk': topk, 'num_experts': experts, 'num_tokens': tokens, 'num_sms': NUM_SMS,
                    'num_max_send_tokens': send, 'num_recv_buffer_tokens': recv, 'threads': 768,
                    'sync_warp_sites': list(sites), 'tilescale_commit': TILESCALE_COMMIT,
                    'source_path': SOURCES[module][0], 'source_sha256': SOURCES[module][2],
                    'modules_sha256': mod_sha,
                },
                'inputs': [],
                'outputs': [
                    {'name': 'cuda_source', 'dtype': 'uint8', 'shape': [SOURCE_CAPACITY], 'sentinel': '0xad'},
                    {'name': 'meta', 'dtype': 'int32', 'shape': [8], 'sentinel': '0x80000000'},
                ],
                'reference': {'kind': 'none'},
                'timeout_s': 900,
            })
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'compare',
        'supersedes': None,
        'requires': {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale-deepep', 'free_memory_per_gpu_gib': 1},
        'timeout_s': 7200,
        'notes': [
            'Owner list 84 item 4 (a), #2597 / #2963: compile DeepEP K25 (dispatch_kernel), K26 (cached_dispatch_kernel) and K28 (combine_kernel), unmodified copies of TileScale 9ba8a605 examples/distributed/deepseek_deepep/intranode/dispatch.py and combine.py, with the pinned TileScale 9ba8a605 JIT at 2, 4 and 8 ranks, and export the generated CUDA. Compile only: no kernel is launched. Same method and geometries as deepep-namedbar-id-001 (#2919).',
            'One H800 (sm_90), env tilescale-deepep, shared occupancy, untimed. Free memory needed per GPU: 1 GiB (CUDA context only; no tensors beyond the 256 KiB source buffer).',
            'judge.py lists every __syncwarp call of each generated kernel with its argument text and line, maps the calls in order to the T.sync_warp() source sites, reads the block size from __launch_bounds__, and lists the control conditions of each call (enclosing if / else conditions, enclosing loop conditions and the break / continue conditions of those loops). Each condition is evaluated over every warp of every CTA where it can be, flagged by pattern (threadIdx.x % 32, & 31, a lane id, tl_shuffle_elect), or read as warp-uniform when it reads threadIdx.x only as a whole parenthesized warp index, memory only of const arguments, and no non-const pointer, array or local with several or guarded writes; any other condition is a not-evaluated finding. A return or goto in the kernel body makes the test unrecognized. PASS means every test compiled and every call was found and classified; a mask argument, a site-count mismatch, a partial warp, a lane-dependent or a not-evaluated condition is the finding, not a failure.',
            'Pre-run prediction: every test reported, with K25 2, K26 2 and K28 3 operand-free __syncwarp() calls, 768 threads (24 whole warps) and no lane-dependent condition. This judge, run offline on the generated sources of the deepep-namedbar-id-001 bundle (gpu-results 5480b87a5), reported all twelve tests with no lane-dependent finding and no return or goto; the token-loop conditions (K25 DD:339, K26 DD:608, K28 DC:180 and DC:289) are not-evaluated findings under the conservative rule and are read by hand as warp-uniform in the README. The prediction is not an observation of this batch.',
            'Evidence for the named geometries and the pinned compiler only. No ledger row or limits row changes until the result is judged; the result goes into the #2916 warp-barrier sign package.',
        ],
        'tests': tests,
    }


def load_module_pins():
    data = json.loads((HERE / 'modules.json').read_text(encoding='utf-8'))
    if data.get('tilescale_commit') != TILESCALE_COMMIT:
        raise ValueError('modules.json tilescale_commit drifted')
    for _, checkout_rel, digest in SOURCES.values():
        if data.get('checkout_files', {}).get(checkout_rel) != digest:
            raise ValueError(f'modules.json pin of {checkout_rel} drifted')
    return data


def runtime():
    """Import and SHA-256-verify the pinned TileScale modules and checkout files; return the checkout root."""
    pins = load_module_pins()
    names = ('tilelang', 'tilelang.jit', 'tilelang.language', 'tilelang.language.builtin')
    if set(names) != set(pins['modules']):
        raise ValueError('TileScale module pin inventory drift')
    loaded = (importlib.import_module('tilelang'), importlib.import_module('tilelang.jit'),
              importlib.import_module('tilelang.language'), importlib.import_module('tilelang.language.builtin'))
    modules = dict(zip(names, loaded))
    for name, module in modules.items():
        verify_file(getattr(module, '__file__', '') or '/nonexistent', pins['modules'][name], name)
    checkout = Path(modules['tilelang'].__file__).resolve().parents[1]
    for rel, digest in pins['checkout_files'].items():
        verify_file(checkout / rel, digest, rel)
    return checkout


def check_launch(launch):
    kernel = launch.get('kernel')
    if kernel not in KERNELS:
        raise ValueError('unknown kernel row')
    module, factory, sites = KERNELS[kernel]
    geometry = (launch.get('num_ranks'), launch.get('hidden'), launch.get('num_topk'),
                launch.get('num_experts'), launch.get('num_tokens'))
    if geometry not in {g[1:] for g in GEOMETRIES}:
        raise ValueError('unknown geometry')
    send, recv = (COMBINE_CONFIG if kernel == 28 else DISPATCH_CONFIG)[launch['num_ranks']]
    if (launch.get('factory'), launch.get('sync_warp_sites'), launch.get('num_sms'), launch.get('num_max_send_tokens'),
            launch.get('num_recv_buffer_tokens'), launch.get('threads')) != (factory, list(sites), NUM_SMS, send, recv, 768):
        raise ValueError('factory, sites or config mismatch in launch')
    if launch.get('tilescale_commit') != TILESCALE_COMMIT:
        raise ValueError('TileScale pin mismatch in launch')
    if (launch.get('source_path'), launch.get('source_sha256')) != (SOURCES[module][0], SOURCES[module][2]):
        raise ValueError('source pin mismatch in launch')
    if launch.get('modules_sha256') != sha256((HERE / 'modules.json').read_bytes()).hexdigest():
        raise ValueError('modules.json SHA-256 mismatch in launch')


_LOADED = {}


def load_source(module, checkout):
    """Import the repository copy; its `from deepep_utils import ...` resolves to the checkout's port."""
    if module in _LOADED:
        return _LOADED[module]
    rel, _, digest = SOURCES[module]
    verify_file(ROOT / rel, digest, rel)
    port = checkout / PORT_REL
    if str(port) not in sys.path:
        sys.path.insert(0, str(port))
    spec = importlib.util.spec_from_file_location(f'syncwarp_{module}', ROOT / rel)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    utils = sys.modules.get('deepep_utils')
    if module == 'dispatch' and (utils is None or Path(utils.__file__).resolve() != (port / 'deepep_utils.py').resolve()):
        raise ValueError('deepep_utils was imported outside the pinned checkout')
    _LOADED[module] = loaded
    return loaded


def factory_args(launch):
    ranks, hidden, send, recv, sms = (launch['num_ranks'], launch['hidden'], launch['num_max_send_tokens'],
                                      launch['num_recv_buffer_tokens'], launch['num_sms'])
    if launch['kernel'] == 25:  # DD:845-854
        return (ranks, send, recv, hidden, launch['num_topk'], launch['num_experts'], sms, 'bfloat16')
    if launch['kernel'] == 26:  # DD:883-891
        return (ranks, launch['num_tokens'], send, recv, hidden, sms, 'bfloat16')
    return (ranks, send, recv, hidden, launch['num_topk'], sms, 'bfloat16')  # DC:386-394


def encode_source(source):
    data = source.encode('utf-8')
    if len(data) > SOURCE_CAPACITY:
        raise ValueError(f'generated source is {len(data)} bytes; capacity {SOURCE_CAPACITY}')
    return data + bytes(SOURCE_CAPACITY - len(data))


def run(inputs, outputs, launch):
    check_launch(launch)
    import torch
    checkout = runtime()
    module = load_source(KERNELS[launch['kernel']][0], checkout)
    try:
        kernel = getattr(module, launch['factory'])(*factory_args(launch))
        source = kernel.get_kernel_source()
    except Exception as exc:
        raise SyncWarpCompileError(f"TileScale 9ba8a605 failed to compile K{launch['kernel']}") from exc
    print(source, flush=True)
    device = outputs['cuda_source'].device
    outputs['cuda_source'].copy_(torch.frombuffer(bytearray(encode_source(source)), dtype=torch.uint8).to(device))
    outputs['meta'].copy_(torch.tensor(
        [len(source.encode('utf-8')), launch['kernel'], launch['num_ranks'], launch['hidden'], launch['num_topk'],
         launch['num_experts'], launch['num_tokens'], 1], dtype=torch.int32, device=outputs['meta'].device))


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
