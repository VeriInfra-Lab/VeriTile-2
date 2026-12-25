"""Protocol-1 request and per-rank harness for `td-deepep-dispatch-001` (#2597, owner list 79 item 3c).

Runs the project-written (项目自写) Triton-distributed DeepEP v1 intranode kernels of
`bench/dist/deepep_v1/` on one NVLink pair as two ranks, in the order DeepEP uses them:
K22 `get_dispatch_layout`, K23 `notify_dispatch`, K25 `dispatch`, then K24
`cached_notify_dispatch` and a second K25 `dispatch` of a new payload on the cached layout.

Each rank writes every stage's result into fixed-size outputs (rows past the received count are
padded: 0 for `recv_x` and weights, -1 for indices), which `judge.py` compares bit for bit with a
pure-Python reference. A control launches one kernel with one input changed while the reference
keeps the original; its named output must disagree.

No top-level `torch` or `triton_dist` import: `--check` and the unit tests run with stdlib Python.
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
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from interp import gen_inputs  # noqa: E402

BATCH_ID = 'td-deepep-dispatch-001'
TRITON_DIST_PIN = '7908e4ea9010bb2238f9f05b28c904fd4b71c60a'
TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'  # triton_dist/utils.py at the pin
SOURCE_DIR = 'bench/dist/deepep_v1'
SOURCES = {
    'get_dispatch_layout.py': '14b87aa541dc67a753398a99a33b5cff817b08cd11a41dff412c9a11c654c70d',
    'notify_dispatch.py': 'b56f30f59c67a5dd1a0f21f77b755d0cef37ac47c61479181cc501056a74067f',
    'cached_notify_dispatch.py': '985a3867359bf70b5070688cf892709468d712d11dc88f8171fff9100081295e',
    'dispatch.py': 'e075471aa877ed5afaf9418578901824e68cb516898776548ae92031cf88d28d',
}
RANKS = 2
JUNK = 7  # fills the four channel cells before K23, so the clear is observable
CONTROLS = {
    None: None,
    'layout_clamp': 'layout',            # K22 gets topk_idx with -1 replaced by 0
    'zero_expert_counts': 'notify',      # K23 gets zero per-expert counts
    'zero_x': 'recv_x',                  # K25 gets a zero payload
    'skip_cached_notify': 'cached_cells',  # K24 is not launched (nor the second dispatch)
}
SHAPES = {
    'ragged': dict(T=37, H=96, K=4, E=8, C=2, max_send=3, buffer=5, align=4, seed=259700),
    'wide': dict(T=128, H=256, K=8, E=16, C=4, max_send=6, buffer=16, align=8, seed=259710),
    'sparse': dict(T=5, H=64, K=2, E=4, C=4, max_send=1, buffer=2, align=1, seed=259720),
}
EXPECTED_LAUNCH_KEYS = frozenset({'case', 'control', 'T', 'H', 'K', 'E', 'C', 'max_send', 'buffer', 'align',
                                  'triton_dist', 'source_dir', 'source_sha256'})


def output_specs(p):
    """Names, dtypes and shapes of the per-rank outputs for shape parameters `p`."""
    R, T, H, K, E, C = RANKS, p['T'], p['H'], p['K'], p['E'], p['C']
    L, M = E // R, R * T
    meta = M + R * C + T * R
    return [
        ('layout', 'int32', [R + E + T * R]),
        ('notify', 'int32', [1 + L + R * R + R * C]),
        ('notify_cells', 'int32', [4 * C * R]),
        ('recv_x', 'bf16', [M, H]),
        ('recv_topk_idx', 'int64', [M, K]),
        ('recv_topk_weights', 'fp32', [M, K]),
        ('dispatch_meta', 'int32', [meta]),
        ('cached_cells', 'int32', [4 * C * R]),
        ('recv_x_round2', 'bf16', [M, H]),
        ('dispatch_meta_round2', 'int32', [meta]),
    ]


def verify_sources():
    for name, digest in SOURCES.items():
        actual = sha256((ROOT / SOURCE_DIR / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f'{name} SHA-256 mismatch: expected {digest}, got {actual}')


def verify_pinned_module(module, expected_sha256, label):
    actual = sha256(Path(module.__file__).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'installed {label} differs from Triton-distributed 7908e4ea: '
                         f'expected {expected_sha256}, got {actual}')
    return actual


def _input_spec(name, dtype, shape, gen):
    return {'name': name, 'dtype': dtype, 'shape': list(shape), 'gen': dict(gen),
            'sha256': gen_inputs.generate(dtype, shape, gen).sha256()}


def make_test(case, control):
    p = SHAPES[case]
    R, T, H, K, E, s = RANKS, p['T'], p['H'], p['K'], p['E'], p['seed']
    test_id = f'control/{control}' if control else f'dispatch/{case}'
    return {
        'id': test_id,
        'frontend': 'triton-dist',
        'entry': f'{HERE.relative_to(ROOT).as_posix()}/runner.py::run',
        'launch': {
            'case': case, 'control': control,
            **{k: p[k] for k in ('T', 'H', 'K', 'E', 'C', 'max_send', 'buffer', 'align')},
            'triton_dist': TRITON_DIST_PIN, 'source_dir': SOURCE_DIR, 'source_sha256': dict(SOURCES),
        },
        'inputs': [
            _input_spec('topk_idx', 'int64', [R, T, K], {'class': 'normal', 'seed': s, 'low': -1, 'high': E - 1}),
            _input_spec('x', 'bf16', [R, T, H], {'class': 'normal', 'seed': s + 1}),
            _input_spec('topk_weights', 'fp32', [R, T, K], {'class': 'normal', 'seed': s + 2}),
            _input_spec('x_round2', 'bf16', [R, T, H], {'class': 'normal', 'seed': s + 3}),
        ],
        'outputs': [{'name': n, 'dtype': d, 'shape': shape} for n, d, shape in output_specs(p)],
        'reference': {'kind': 'none'},
        'ranks': RANKS,
        'launcher': 'triton-dist',
        'repeats': 3,
        'timeout_s': 300,
    }


def request():
    verify_sources()
    tests = [make_test(case, None) for case in SHAPES]
    tests += [make_test('ragged', control) for control in CONTROLS if control]
    return {
        'protocol': 1,
        'batch_id': BATCH_ID,
        'mode': 'dist',
        'supersedes': None,
        'requires': {'sm': 90, 'gpus': RANKS, 'nodes': 1, 'env': 'triton-dist', 'free_memory_per_gpu_gib': 2},
        'timeout_s': 3000,
        'notes': [
            '#2597, owner list 79 item 3c: project-written (\u9879\u76ee\u81ea\u5199) Triton-distributed kernels for the DeepEP v1 intranode cells K22-K25 (bench/dist/deepep_v1/). Not upstream Triton-distributed kernels: the pinned tree 7908e4ea has none (#2674).',
            'Two ranks on one NVLink pair. Each test runs K22 get_dispatch_layout, K23 notify_dispatch, K25 dispatch, K24 cached_notify_dispatch and a second K25 dispatch of x_round2, and writes every stage into fixed-size outputs.',
            'judge.py compares every output bit for bit with a pure-Python reference. dispatch/* must agree. A control/* test launches one kernel with one input changed while the reference keeps the original; its named output must disagree.',
            'All payloads are copies: no floating-point arithmetic is claimed.',
        ],
        'tests': tests,
    }


def _load(name):
    path = ROOT / SOURCE_DIR / name
    spec = importlib.util.spec_from_file_location(f'deepep_v1_td_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != RANKS or rank not in range(RANKS):
        raise ValueError(f'{BATCH_ID} needs {RANKS} ranks; got rank={rank}, ranks={ranks}')
    if set(launch) != EXPECTED_LAUNCH_KEYS or launch['control'] not in CONTROLS:
        raise ValueError(f'unexpected launch: {sorted(launch)}')
    if launch['triton_dist'] != TRITON_DIST_PIN or launch['source_sha256'] != SOURCES:
        raise ValueError('pin mismatch in launch')
    p = SHAPES[launch['case']]
    if any(launch[k] != p[k] for k in ('T', 'H', 'K', 'E', 'C', 'max_send', 'buffer', 'align')):
        raise ValueError('launch shape disagrees with its case')
    if set(inputs) != {'topk_idx', 'x', 'topk_weights', 'x_round2'}:
        raise ValueError('unexpected input names')
    if {n: list(t.shape) for n, t in outputs.items()} != {n: s for n, _, s in output_specs(p)}:
        raise ValueError('output names or shapes disagree with the launch')


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    verify_sources()
    import torch
    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')
    layout_mod, notify_mod = _load('get_dispatch_layout.py'), _load('notify_dispatch.py')
    cached_mod, dispatch_mod = _load('cached_notify_dispatch.py'), _load('dispatch.py')

    R, T, H, K, E, C = ranks, launch['T'], launch['H'], launch['K'], launch['E'], launch['C']
    L, M, B = E // R, R * T, launch['buffer']
    control = launch['control']
    topk_idx = inputs['topk_idx'][rank].contiguous()
    x = inputs['x'][rank].contiguous()
    weights = inputs['topk_weights'][rank].contiguous()
    x_round2 = inputs['x_round2'][rank].contiguous()

    group = td_utils.initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('Triton-distributed rank/world disagrees with the launcher')
        create = td_utils.nvshmem_create_tensor
        per_rank_buffer = create((R, R), torch.int32)
        per_expert_buffer = create((R, L), torch.int32)
        cells = [create((C, R), torch.int32) for _ in range(4)]
        queues = [create((C, R, B, H), x.dtype), create((C, R, B), torch.int32),
                  create((C, R, B, K), torch.int64), create((C, R, B, K), torch.float32)]
        symmetric = [per_rank_buffer, per_expert_buffer, *cells, *queues]
        stream = torch.cuda.current_stream()
        try:
            def sync_all():
                td_utils.nvshmem_barrier_all_on_stream(stream)
                stream.synchronize()

            def read_cells(name):
                # A peer writes these cells only after the next sync_all, so the read is not racy.
                outputs[name].copy_(torch.cat([cell.flatten() for cell in cells]))
                stream.synchronize()

            for cell in cells:
                cell.fill_(JUNK)
            sync_all()

            layout_in = topk_idx.clamp(min=0) if control == 'layout_clamp' else topk_idx
            per_rank, per_expert, in_rank = layout_mod.get_dispatch_layout(layout_in, E, R)
            outputs['layout'].copy_(torch.cat([per_rank, per_expert, in_rank.to(torch.int32).flatten()]))

            notify_counts = torch.zeros_like(per_expert) if control == 'zero_expert_counts' else per_expert
            num_recv, expert_counts, rank_prefix, channel_prefix = notify_mod.notify_dispatch(
                rank, R, E, C, launch['align'], per_rank, notify_counts, in_rank,
                per_rank_buffer, per_expert_buffer, *cells)
            outputs['notify'].copy_(torch.cat([
                torch.tensor([num_recv, *expert_counts], dtype=torch.int32, device=x.device),
                rank_prefix.flatten(), channel_prefix.flatten()]))
            read_cells('notify_cells')
            sync_all()

            def round_(payload):
                result = dispatch_mod.dispatch(
                    rank, R, E, C, launch['max_send'], B, num_recv, payload, topk_idx, weights, in_rank,
                    rank_prefix, channel_prefix, *cells, *queues)
                stream.synchronize()
                return result

            def store(prefix_x, prefix_meta, result, with_topk):
                recv_x, recv_src, recv_topk, recv_weights, recv_offset, send_head = result
                outputs[prefix_x].zero_()
                outputs[prefix_x][:num_recv].copy_(recv_x)
                src = torch.full((M, ), -1, dtype=torch.int32, device=x.device)
                src[:num_recv].copy_(recv_src)
                outputs[prefix_meta].copy_(torch.cat([src, recv_offset.flatten(), send_head.flatten()]))
                if with_topk:
                    outputs['recv_topk_idx'].fill_(-1)
                    outputs['recv_topk_idx'][:num_recv].copy_(recv_topk)
                    outputs['recv_topk_weights'].zero_()
                    outputs['recv_topk_weights'][:num_recv].copy_(recv_weights)

            store('recv_x', 'dispatch_meta', round_(torch.zeros_like(x) if control == 'zero_x' else x), True)
            sync_all()

            if control == 'skip_cached_notify':
                # Without the clear a second dispatch is unsafe, so it is not launched either.
                read_cells('cached_cells')
                outputs['recv_x_round2'].zero_()
                outputs['dispatch_meta_round2'].zero_()
            else:
                cached_mod.cached_notify_dispatch(R, C, *cells)
                read_cells('cached_cells')
                sync_all()
                store('recv_x_round2', 'dispatch_meta_round2', round_(x_round2), False)
            sync_all()
        finally:
            for tensor in symmetric:
                td_utils.nvshmem_free_tensor_sync(tensor)
    finally:
        td_utils.finalize_distributed()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write', action='store_true', help='write batch.json from request()')
    group.add_argument('--check', action='store_true', help='verify batch.json matches request() and gpurun')
    args = parser.parse_args(argv)
    spec = request()
    target = HERE / 'batch.json'
    rendered = json.dumps(spec, indent=2) + '\n'
    if args.write:
        target.write_text(rendered, encoding='utf-8')
        print(f'Wrote {target.relative_to(ROOT)} ({len(spec["tests"])} tests).')
        return 0
    if not target.is_file():
        raise SystemExit(f'Missing {target.relative_to(ROOT)}; run with --write.')
    from gpurun import run as gpurun_run  # noqa: E402
    loaded = gpurun_run.load_batch(HERE)
    if loaded != spec or target.read_text(encoding='utf-8') != rendered:
        raise SystemExit(f'{target.relative_to(ROOT)} drifted from runner.py::request().')
    print(f'{target.relative_to(ROOT)} matches runner.py::request() ({len(spec["tests"])} tests).')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
