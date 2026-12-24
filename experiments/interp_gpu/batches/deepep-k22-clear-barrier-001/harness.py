"""Batch generator and compile-only harness for `deepep-k22-clear-barrier-001` (owner list 80 item 4a, #2597).

Compiles DeepEP K22 (`get_dispatch_layout_kernel`, the unmodified copy
`bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py` of TileScale `9ba8a605`) with the
pinned TileScale `9ba8a605` JIT (`env: tilescale-deepep`) for several geometries, and exports the
generated CUDA source. No kernel is launched. `judge.py` reads the source and records whether a
CTA barrier lies between the `DL:120` clear of `tokens_per_rank_per_thread` and the `DL:143`
increment (and, as a second site, between the `DL:89` clear and the `DL:101` increment).

Outputs of each test:
- `cuda_source` (`uint8[65536]`): the generated CUDA (`kernel.get_kernel_source()`), UTF-8,
  zero-padded.
- `meta` (`int32[6]`): `[source_len, num_topk, num_experts, num_ranks, threads, compiled]`.
"""
import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

TILESCALE_COMMIT = '9ba8a605d347f600a95d0275e2639cb00122c084'
SOURCE_REL = 'bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py'
PORT_REL = 'examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py'
SOURCE_SHA256 = 'dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd'
SOURCE_CAPACITY = 65536
THREADS = 256  # `DL:69`
# (test id, num_topk, num_experts, num_ranks); e8_r2_k2 is the geometry of gpu-results 3c42cd52.
GEOMETRIES = (
    ('k22/e8_r2_k2', 2, 8, 2),
    ('k22/e64_r8_k8', 8, 64, 8),
    ('k22/e256_r16_k8', 8, 256, 16),
    ('k22/e24_r3_k6', 6, 24, 3),
    ('k22/e32_r4_k1', 1, 32, 4),
)


class K22CompileError(Exception):
    """JIT failure; gpurun maps it to status `compile_error`."""


def verify_file(path, expected, label):
    digest = sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f'{label} SHA-256 {digest} differs from pinned {expected}')
    return digest


def request():
    verify_file(ROOT / SOURCE_REL, SOURCE_SHA256, SOURCE_REL)
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'
    tests = [{
        'id': test_id,
        'frontend': 'tilescale',
        'entry': entry,
        'ledger_rows': ['K22'],
        'launch': {
            'num_topk': topk, 'num_experts': experts, 'num_ranks': ranks, 'threads': THREADS,
            'tilescale_commit': TILESCALE_COMMIT, 'source_path': SOURCE_REL,
            'source_sha256': SOURCE_SHA256, 'modules_sha256': mod_sha,
        },
        'inputs': [],
        'outputs': [
            {'name': 'cuda_source', 'dtype': 'uint8', 'shape': [SOURCE_CAPACITY], 'sentinel': '0xad'},
            {'name': 'meta', 'dtype': 'int32', 'shape': [6], 'sentinel': '0x80000000'},
        ],
        'reference': {'kind': 'none'},
        'timeout_s': 600,
    } for test_id, topk, experts, ranks in GEOMETRIES]
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'compare',
        'supersedes': None,
        'requires': {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale-deepep', 'free_memory_per_gpu_gib': 1},
        'timeout_s': 3600,
        'notes': [
            'Owner list 80 item 4a, #2597: compile DeepEP K22 (get_dispatch_layout_kernel, unmodified copy of TileScale 9ba8a605 examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py) with the pinned TileScale 9ba8a605 JIT and export the generated CUDA. Compile only: no kernel is launched.',
            'One H800 (sm_90), env tilescale-deepep, shared occupancy, untimed. Free memory needed per GPU: 1 GiB (CUDA context only; no tensors beyond the 64 KiB source buffer).',
            'judge.py classifies each geometry: barrier-present (an unconditional __syncthreads() or bar.sync 0 lies between the DL:120 clear and the DL:143 increment), barrier-absent, compile-failed (status compile_error), or unrecognized (clear or increment not found; read by hand).',
            'Pre-run prediction: barrier-present on all five geometries, at both sites (DL:89 -> DL:101 and DL:120 -> DL:143). Basis: the generated CUDA for e8_r2_k2 already printed in gpu-results 3c42cd52 (results/deepep-v1-intranode-001/intranode/identity/stderr.log, lines 69-158, kept as fixtures/k22-e8-r2-k2-3c42cd52.cu) has a __syncthreads() after each clear; the other four geometries are an inference, not an observation.',
            'Evidence for the named geometries and the pinned compiler only. No ledger row or limits row changes until the result is judged (owner list 80 item 4b decides the registration).',
        ],
        'tests': tests,
    }


def load_module_pins():
    data = json.loads((HERE / 'modules.json').read_text(encoding='utf-8'))
    if data.get('tilescale_commit') != TILESCALE_COMMIT:
        raise ValueError('modules.json tilescale_commit drifted')
    if data.get('checkout_files', {}).get(PORT_REL) != SOURCE_SHA256:
        raise ValueError('modules.json K22 source pin drifted')
    return data


def runtime():
    """Import and SHA-256-verify the pinned TileScale modules and the checkout's K22 file."""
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
    return modules['tilelang']


def check_launch(launch):
    known = {(t, e, r) for _, t, e, r in GEOMETRIES}
    if (launch.get('num_topk'), launch.get('num_experts'), launch.get('num_ranks')) not in known:
        raise ValueError('unknown K22 geometry')
    if launch.get('tilescale_commit') != TILESCALE_COMMIT or launch.get('threads') != THREADS:
        raise ValueError('TileScale pin or thread count mismatch in launch')
    if launch.get('source_sha256') != SOURCE_SHA256 or launch.get('source_path') != SOURCE_REL:
        raise ValueError('K22 source pin mismatch in launch')
    if launch.get('modules_sha256') != sha256((HERE / 'modules.json').read_bytes()).hexdigest():
        raise ValueError('modules.json SHA-256 mismatch in launch')


def load_k22():
    verify_file(ROOT / SOURCE_REL, SOURCE_SHA256, SOURCE_REL)
    spec = importlib.util.spec_from_file_location('k22_get_dispatch_layout', ROOT / SOURCE_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode_source(source):
    data = source.encode('utf-8')
    if len(data) > SOURCE_CAPACITY:
        raise ValueError(f'generated source is {len(data)} bytes; capacity {SOURCE_CAPACITY}')
    return data + bytes(SOURCE_CAPACITY - len(data))


def run(inputs, outputs, launch):
    check_launch(launch)
    import torch
    runtime()
    k22 = load_k22()
    try:
        kernel = k22.get_dispatch_layout_kernel(launch['num_topk'], launch['num_experts'], launch['num_ranks'])
        source = kernel.get_kernel_source()
    except Exception as exc:
        raise K22CompileError('TileScale 9ba8a605 failed to compile K22') from exc
    print(source, flush=True)
    device = outputs['cuda_source'].device
    outputs['cuda_source'].copy_(torch.frombuffer(bytearray(encode_source(source)), dtype=torch.uint8).to(device))
    outputs['meta'].copy_(torch.tensor(
        [len(source.encode('utf-8')), launch['num_topk'], launch['num_experts'], launch['num_ranks'], THREADS, 1],
        dtype=torch.int32, device=outputs['meta'].device))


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
