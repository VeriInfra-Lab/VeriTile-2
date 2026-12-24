"""Batch generator and harness for `deepep-elect-lane-litmus-001` (owner list 80 item 5, DL-152).

Records which lane `elect.sync` elects, on one H800 with the pinned TileScale `9ba8a605`
(`env: tilescale-deepep`, the version K25/K26 use). Two kernel families, both compiled by the
pinned TileScale JIT:

- `shuffle_elect/*`: `if T.shuffle_elect(n): elected[bx, tx] = 1` (lowered to
  `tl::tl_shuffle_elect<n>`, which calls `cute::elect_one_sync()`, a full-mask `elect.sync`).
- `elect_sync/*`: inline PTX `elect.sync` with a per-warp member mask, through `T.import_source`
  and `T.call_extern`. Lanes outside the mask skip the instruction; each lane inside records its
  predicate and the leader lane the instruction returns.

Each test runs `trials` fresh launches in one process. Outputs (`int32[trials, blocks, threads]`):
`elected` (shuffle_elect: 1 elected, 0 not; elect_sync: 1/0 inside the mask, -1 outside),
`leader` (elect_sync only: the returned leader lane, -1 outside the mask), and `cuda_source`
(`uint8[65536]`, the generated CUDA, zero-padded, with its length in `meta[0]`).
"""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

TILESCALE_COMMIT = '9ba8a605d347f600a95d0275e2639cb00122c084'
PASS_CONFIGS = {'tl.disable_tma_lower': True, 'tl.disable_warp_specialized': True}
SOURCE_CAPACITY = 65536
TRIALS = 32
FULL = 0xFFFFFFFF
# Eight member masks; warp w of block b uses MIXED_MASKS[(w + b) % 8].
MIXED_MASKS = (FULL, 0xFFFFFFFE, 0xFFFF0000, 0xAAAAAAAA, 0x80000000, 0x0000FF00, 0x7FFFFFFE, 0x00010001)
# (test id, kind, n or masks, blocks, threads)
CASES = (
    ('shuffle_elect/n32_t128', 'shuffle_elect', 32, 16, 128),
    ('shuffle_elect/n96_t384', 'shuffle_elect', 96, 8, 384),
    ('shuffle_elect/n0_t256', 'shuffle_elect', 0, 16, 256),
    ('elect_sync/full', 'elect_sync', [FULL], 16, 256),
    ('elect_sync/no_lane0', 'elect_sync', [0xFFFFFFFE], 16, 256),
    ('elect_sync/mixed', 'elect_sync', list(MIXED_MASKS), 16, 256),
)
ELECT_SYNC_SOURCE = r'''
__device__ __forceinline__ void vt_elect_record(int* elected, int* leader, int mask_bits) {
  unsigned mask = (unsigned)mask_bits;
  unsigned lane = threadIdx.x & 31u;
  if (((mask >> lane) & 1u) == 0u) {
    return;
  }
  unsigned pred = 0u;
  unsigned id = 0u;
  asm volatile(
    "{\n"
    ".reg .b32 %%rx;\n"
    ".reg .pred %%px;\n"
    "     elect.sync %%rx|%%px, %2;\n"
    "@%%px mov.u32 %1, 1;\n"
    "     mov.u32 %0, %%rx;\n"
    "}\n"
    : "+r"(id), "+r"(pred)
    : "r"(mask));
  *elected = (int)pred;
  *leader = (int)id;
}
'''


class ElectCompileError(Exception):
    """JIT failure; gpurun maps it to status `compile_error`."""


def mask_of(masks, block, warp):
    return masks[(warp + block) % len(masks)]


def signed(mask):
    return mask - (1 << 32) if mask & 0x80000000 else mask


def request():
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'
    tests = []
    for test_id, kind, param, blocks, threads in CASES:
        launch = {'kind': kind, 'blocks': blocks, 'threads': threads, 'trials': TRIALS,
                  'tilescale_commit': TILESCALE_COMMIT, 'modules_sha256': mod_sha}
        launch.update({'n': param} if kind == 'shuffle_elect' else {'masks': param})
        outputs = [{'name': 'elected', 'dtype': 'int32', 'shape': [TRIALS, blocks, threads], 'sentinel': '0x80000000'}]
        if kind == 'elect_sync':
            outputs.append({'name': 'leader', 'dtype': 'int32', 'shape': [TRIALS, blocks, threads], 'sentinel': '0x80000000'})
        outputs += [{'name': 'cuda_source', 'dtype': 'uint8', 'shape': [SOURCE_CAPACITY], 'sentinel': '0xad'},
                    {'name': 'meta', 'dtype': 'int32', 'shape': [1], 'sentinel': '0x80000000'}]
        tests.append({'id': test_id, 'frontend': 'tilescale', 'entry': entry, 'ledger_rows': ['K25', 'K26'],
                      'launch': launch, 'inputs': [], 'outputs': outputs, 'reference': {'kind': 'none'},
                      'timeout_s': 600})
    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'compare',
        'supersedes': None,
        'requires': {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale-deepep', 'free_memory_per_gpu_gib': 1},
        'timeout_s': 3600,
        'notes': [
            'Owner list 80 item 5, DL-152: litmus that records which lane elect.sync elects. T.shuffle_elect(n) of the pinned TileScale 9ba8a605 (n = 32, 96, 0; the forms K25/K26 use are 32 and 96) and inline-PTX elect.sync with member masks that include and exclude lane 0, on different warps and blocks, 32 fresh launches per test in one process.',
            'One H800 (sm_90), env tilescale-deepep, shared occupancy, untimed. Free memory needed per GPU: 1 GiB (CUDA context; outputs under 2 MiB).',
            'Prediction: record. The documentation found says only that one leader is elected from the member mask and its lane number is returned; it does not say which lane. Lane 0 is not predicted. The judge records the elected lane per mask and checks only well-formedness: exactly one elected lane per participating warp (per DL-152 group for shuffle_elect), leader lane equal on every member lane and equal to the elected lane, nothing written outside the mask.',
            'Evidence for this GPU, driver and pinned compiler only. A result that always elects lane 0 does not show that lane 0 is guaranteed. No ledger row or limits row changes until the result is judged; DL-152 stays a declared limit and the K25/K26 lane-0 reading stays a candidate (owner list 80 item 5).',
        ],
        'tests': tests,
    }


def runtime():
    """Import and SHA-256-verify the pinned TileScale modules and checkout files."""
    pins = json.loads((HERE / 'modules.json').read_text(encoding='utf-8'))
    if pins.get('tilescale_commit') != TILESCALE_COMMIT:
        raise ValueError('modules.json tilescale_commit drifted')
    names = ('tilelang', 'tilelang.jit', 'tilelang.language', 'tilelang.language.builtin')
    if set(names) != set(pins['modules']):
        raise ValueError('TileScale module pin inventory drift')
    loaded = (importlib.import_module('tilelang'), importlib.import_module('tilelang.jit'),
              importlib.import_module('tilelang.language'), importlib.import_module('tilelang.language.builtin'))
    modules = dict(zip(names, loaded))
    for name, module in modules.items():
        path = Path(getattr(module, '__file__', '') or '/nonexistent')
        if sha256(path.read_bytes()).hexdigest() != pins['modules'][name]:
            raise ValueError(f'{name} does not match TileScale {TILESCALE_COMMIT}')
    checkout = Path(modules['tilelang'].__file__).resolve().parents[1]
    for rel, digest in pins['checkout_files'].items():
        if sha256((checkout / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f'{rel} does not match TileScale {TILESCALE_COMMIT}')
    return modules['tilelang'], modules['tilelang.language'], checkout


def print_templates(checkout):
    """Log the pinned elect templates (`tl_shuffle_elect`, `cute::elect_one_sync`) with their digests."""
    for rel, marker in (('src/tl_templates/cuda/intrin.h', 'tl_shuffle_elect'),
                        ('3rdparty/cutlass/include/cute/arch/cluster_sm90.hpp', 'elect_one_sync')):
        path = checkout / rel
        if not path.is_file():
            print(f'template {rel}: not found', flush=True)
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        start = text.find(marker)
        print(f'template {rel} sha256={sha256(path.read_bytes()).hexdigest()}', flush=True)
        print(text[max(0, start - 400):start + 1600] if start >= 0 else '(marker not found)', flush=True)


def build_shuffle_elect(T, n, blocks, threads):
    @T.prim_func
    def shuffle_elect_probe(elected: T.Tensor([blocks, threads], "int32")):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            if T.shuffle_elect(n):
                elected[bx, tx] = 1

    return shuffle_elect_probe


def build_elect_sync(T, blocks, threads):
    warps = threads // 32

    @T.prim_func
    def elect_sync_probe(
        masks: T.Tensor([blocks, warps], "int32"),
        elected: T.Tensor([blocks, threads], "int32"),
        leader: T.Tensor([blocks, threads], "int32"),
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            T.import_source(ELECT_SYNC_SOURCE)
            T.call_extern("handle", "vt_elect_record", T.address_of(elected[bx, tx]),
                          T.address_of(leader[bx, tx]), masks[bx, tx // 32])

    return elect_sync_probe


def check_launch(test_launch):
    known = {(kind, json.dumps(param), blocks, threads) for _, kind, param, blocks, threads in CASES}
    param = test_launch.get('n') if test_launch.get('kind') == 'shuffle_elect' else test_launch.get('masks')
    key = (test_launch.get('kind'), json.dumps(param), test_launch.get('blocks'), test_launch.get('threads'))
    if key not in known or test_launch.get('trials') != TRIALS:
        raise ValueError('unknown elect case')
    if test_launch.get('tilescale_commit') != TILESCALE_COMMIT:
        raise ValueError('TileScale pin mismatch in launch')
    if test_launch.get('modules_sha256') != sha256((HERE / 'modules.json').read_bytes()).hexdigest():
        raise ValueError('modules.json SHA-256 mismatch in launch')


def encode_source(source):
    data = source.encode('utf-8')
    if len(data) > SOURCE_CAPACITY:
        raise ValueError(f'generated source is {len(data)} bytes; capacity {SOURCE_CAPACITY}')
    return data + bytes(SOURCE_CAPACITY - len(data))


def run(inputs, outputs, launch):
    check_launch(launch)
    import torch
    tilelang, T, checkout = runtime()
    print_templates(checkout)
    blocks, threads, kind = launch['blocks'], launch['threads'], launch['kind']
    try:
        if kind == 'shuffle_elect':
            prim = build_shuffle_elect(T, launch['n'], blocks, threads)
        else:
            prim = build_elect_sync(T, blocks, threads)
        kernel = tilelang.compile(prim, pass_configs=dict(PASS_CONFIGS))
        source = kernel.get_kernel_source()
    except Exception as exc:
        raise ElectCompileError(f'TileScale {TILESCALE_COMMIT[:8]} failed to compile {kind}') from exc
    print(source, flush=True)
    device = outputs['elected'].device
    elected = torch.empty((blocks, threads), dtype=torch.int32, device=device)
    leader = torch.empty((blocks, threads), dtype=torch.int32, device=device)
    if kind == 'elect_sync':
        masks = torch.tensor([[signed(mask_of(launch['masks'], b, w)) for w in range(threads // 32)]
                              for b in range(blocks)], dtype=torch.int32, device=device)
    for trial in range(launch['trials']):
        if kind == 'shuffle_elect':
            elected.zero_()
            kernel(elected)
        else:
            elected.fill_(-1)
            leader.fill_(-1)
            kernel(masks, elected, leader)
        torch.cuda.synchronize()
        outputs['elected'][trial].copy_(elected)
        if kind == 'elect_sync':
            outputs['leader'][trial].copy_(leader)
    outputs['cuda_source'].copy_(torch.frombuffer(bytearray(encode_source(source)), dtype=torch.uint8).to(device))
    outputs['meta'].copy_(torch.tensor([len(source.encode('utf-8'))], dtype=torch.int32, device=device))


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
