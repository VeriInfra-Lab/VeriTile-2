"""Protocol-1 GPU batch generator and per-rank harness for `t08-k20-put-scatter-002` (Issues #2621, #2708).

Exercises the 3-change repaired T08 full-mesh variant
(`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-put-fixed.py` +
`bench/dist/tutorials/T08/reduce_scatter_mesh_put_fixed.py`), where peer
`cudaMemcpyAsync` at `RS:573-579` is replaced by same-stream NVSHMEM
`kernel_intra_node_p2p_put` (`libshmem_device.putmem_block`), on 4 GPUs as
2 logical nodes x 2 local ranks (`launcher = "triton-dist-logical-nodes"`,
`logical_nodes = 2`, `ranks = 4`):

- `k20_put_scatter/exact`: `M=512, N=256, K=256` (`K_local=64`, `M_per_rank=128`),
  `int8 in [-1, 1]` cast to `bf16` (every intermediate and final sum in `[-256, 256]`
  is exact in BF16). Expected outcome: `pass` (bit-for-bit across 3 repeats, with
  `intra_put_count == 2` per rank).
- `k20_put_scatter/normal`: `M=512, N=256, K=256`, `bf16` normal inputs.
  Expected outcome: `pass` within the protocol BF16 gate across 3 repeats.
- `k20_put_scatter/neg_skip_intra_put`: negative control on the exact same
  `int8 in [-1, 1]` inputs with `kernel_intra_node_p2p_put` replaced by a no-op
  (leaving only the rank-local self copy and zeroed `scatter_bufs`, while keeping
  `RS:608` barrier, `RS:612` `ring_reduce`, and K20 intact so the run completes
  without hanging). Expected outcome: `fail` (deterministic semantic mismatch
  with `intra_put_count == 0`).

No top-level `torch` or `triton_dist` imports: CPU-only manifest generation,
`--check`, and unit tests run with stdlib Python 3 alone.
"""
import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from interp import gen_inputs  # noqa: E402

BATCH_ID = 't08-k20-put-scatter-002'
TRITON_DIST_PIN = '7908e4ea9010bb2238f9f05b28c904fd4b71c60a'
T08_DIR = ROOT / 'bench/dist/tutorials/T08'
T08_PUT_FIXED_FILE = '08-overlapping-gemm-reduce-scatter-put-fixed.py'
T08_PUT_FIXED_SHA256 = '52c463f41b7cfde0aa68753ee2ae6ce6a2dd1731c81eab34b4d5ddd5d4abc062'
T08_RS_PUT_FIXED_FILE = 'reduce_scatter_mesh_put_fixed.py'
T08_RS_PUT_FIXED_SHA256 = '6c049594010c32cb1da9f4d1d5e3d17701343002b2c7fd1c7dacd599c9ec5521'

TD_UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
TD_COMMON_OPS_SHA256 = 'a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
EXPECTED_LAUNCH_KEYS = frozenset({
    'tutorial', 'variant', 'mode', 'expect_outcome',
    'M', 'N', 'K', 'BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'GROUP_M', 'stages',
    'input_cast', 'triton_dist', 't08_put_fixed_sha256', 'rs_put_fixed_sha256',
})


def verify_pinned_file(path, expected_sha256, label):
    actual = sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}')
    return actual


def verify_pinned_module(module, expected_sha256, label):
    path = Path(module.__file__)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'installed {label} differs from Triton-distributed 7908e4ea: '
            f'expected {expected_sha256}, got {actual}'
        )
    return actual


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
    verify_pinned_file(T08_DIR / T08_PUT_FIXED_FILE, T08_PUT_FIXED_SHA256, T08_PUT_FIXED_FILE)
    verify_pinned_file(T08_DIR / T08_RS_PUT_FIXED_FILE, T08_RS_PUT_FIXED_SHA256, T08_RS_PUT_FIXED_FILE)

    exact_a = _input_spec('A', 'int8', [4, 512, 64], {'class': 'normal', 'seed': 26211, 'low': -1, 'high': 1})
    exact_b = _input_spec('B', 'int8', [4, 64, 256], {'class': 'normal', 'seed': 26212, 'low': -1, 'high': 1})
    normal_a = _input_spec('A', 'bf16', [4, 512, 64], {'class': 'normal', 'seed': 26221})
    normal_b = _input_spec('B', 'bf16', [4, 64, 256], {'class': 'normal', 'seed': 26222})

    def make_test(test_id, mode, expect_outcome, input_cast, inputs):
        return {
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': f'{HERE.relative_to(ROOT).as_posix()}/runner.py::run',
            'launch': {
                'tutorial': '08',
                'variant': 'mesh_put_fixed',
                'mode': mode,
                'expect_outcome': expect_outcome,
                'M': 512,
                'N': 256,
                'K': 256,
                'BLOCK_M': 128,
                'BLOCK_N': 256,
                'BLOCK_K': 64,
                'GROUP_M': 8,
                'stages': 3,
                'input_cast': input_cast,
                'triton_dist': TRITON_DIST_PIN,
                't08_put_fixed_sha256': T08_PUT_FIXED_SHA256,
                'rs_put_fixed_sha256': T08_RS_PUT_FIXED_SHA256,
            },
            'inputs': inputs,
            'outputs': [
                {'name': 'output', 'dtype': 'bf16', 'shape': [128, 256], 'sentinel': SENTINEL_BF16},
                {'name': 'topology', 'dtype': 'int32', 'shape': [6], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 4,
            'launcher': 'triton-dist-logical-nodes',
            'logical_nodes': 2,
            'repeats': 3,
            'timeout_s': 300,
        }

    return {
        'protocol': 1,
        'batch_id': BATCH_ID,
        'mode': 'dist',
        'supersedes': 't08-k20-put-scatter-001',
        'requires': {
            'sm': 90,
            'gpus': 4,
            'nodes': 1,
            'env': 'triton-dist',
        },
        'timeout_s': 600,
        'notes': [
            'Issue #2621 (owner list 73 item 5 option (ii)): 3-change repaired T08 full-mesh variant (bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-put-fixed.py + reduce_scatter_mesh_put_fixed.py), replacing peer cudaMemcpyAsync at RS:573-579 with same-stream NVSHMEM kernel_intra_node_p2p_put (libshmem_device.putmem_block).',
            'Runs 4 ranks as 2 logical nodes x 2 local ranks (launcher=triton-dist-logical-nodes, logical_nodes=2, two NVLink pairs visible in pair order CUDA_VISIBLE_DEVICES=a,b,c,d), exercising both the repaired intra-node scatter put (RS:573 -> RS:608 -> RS:612) and inter-node K20 (RS:622 -> RS:632 -> RS:815 -> RS:818).',
            'Predicted verdicts: k20_put_scatter/exact passes bit-for-bit across 3 repeats with intra_put_count=2; k20_put_scatter/normal passes the protocol BF16 gate across 3 repeats with intra_put_count=2; k20_put_scatter/neg_skip_intra_put (negative control omitting peer kernel_intra_node_p2p_put with zeroed scatter_bufs) finishes cleanly and fails semantic verification (value_mismatch with intra_put_count=0).',
            'Rerun of t08-k20-put-scatter-001 for #2708: -001 normal mode failed because its judge rounded a double sum of the four partials to BF16 once, while the kernel rounds each GEMM partial to BF16 (T08 put-fixed :259), adds the two local ranks of each logical node in BF16 (RS :641, :683-691) and then the two nodes in BF16 (RS :847); near-cancelling elements then fail the 1e-2 + 1e-2*|ref| gate. The -002 judge computes the normal-mode reference in that order (bf16(bf16(bf16(P0)+bf16(P1)) + bf16(bf16(P2)+bf16(P3)))); the tolerance gate, exact mode, the negative control, inputs, runner and kernel are unchanged.',
            'All judging happens offline on the development side via experiments/interp_gpu/batches/t08-k20-put-scatter-002/judge.py.',
        ],
        'tests': [
            make_test('k20_put_scatter/exact', 'repaired', 'pass', 'bf16', [exact_a, exact_b]),
            make_test('k20_put_scatter/normal', 'repaired', 'pass', 'none', [normal_a, normal_b]),
            make_test('k20_put_scatter/neg_skip_intra_put', 'neg_skip_intra_put', 'fail', 'bf16', [exact_a, exact_b]),
        ],
    }


def _load_t08_put():
    verify_pinned_file(T08_DIR / T08_PUT_FIXED_FILE, T08_PUT_FIXED_SHA256, T08_PUT_FIXED_FILE)
    verify_pinned_file(T08_DIR / T08_RS_PUT_FIXED_FILE, T08_RS_PUT_FIXED_SHA256, T08_RS_PUT_FIXED_FILE)
    for stale in ('08-overlapping-gemm-reduce-scatter-put-fixed', 'reduce_scatter_mesh_put_fixed'):
        sys.modules.pop(stale, None)
    sys.path.insert(0, str(T08_DIR))
    try:
        rs_mod = importlib.import_module('reduce_scatter_mesh_put_fixed')
        t08_mod = importlib.import_module('08-overlapping-gemm-reduce-scatter-put-fixed')
        return t08_mod, rs_mod
    finally:
        if sys.path and sys.path[0] == str(T08_DIR):
            sys.path.pop(0)


def _validate(rank, ranks, inputs, outputs, launch):
    if ranks != 4 or rank not in (0, 1, 2, 3):
        raise ValueError(f'{BATCH_ID} needs ranks == 4 and rank in 0..3; got rank={rank}, ranks={ranks}')
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', -1))
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    if local_world != 2 or local_rank != rank % 2:
        raise ValueError(
            f'{BATCH_ID} requires 2 logical nodes x 2 local ranks '
            f'(LOCAL_WORLD_SIZE==2, LOCAL_RANK==RANK%2); got {local_rank}/{local_world}'
        )
    if set(launch.keys()) != EXPECTED_LAUNCH_KEYS:
        raise ValueError(f'unexpected launch keys: {sorted(launch.keys())}')
    if launch['tutorial'] != '08' or launch['variant'] != 'mesh_put_fixed':
        raise ValueError('unexpected T08 put-scatter launch markers')
    if launch['mode'] not in ('repaired', 'neg_skip_intra_put'):
        raise ValueError(f"unsupported mode {launch['mode']!r}")
    if launch['triton_dist'] != TRITON_DIST_PIN:
        raise ValueError('Triton-distributed pin mismatch in launch')
    if (
        launch['t08_put_fixed_sha256'] != T08_PUT_FIXED_SHA256
        or launch['rs_put_fixed_sha256'] != T08_RS_PUT_FIXED_SHA256
    ):
        raise ValueError('pinned T08 put-fixed SHA-256 mismatch in launch')
    M, N, K = launch['M'], launch['N'], launch['K']
    if set(inputs.keys()) != {'A', 'B'} or set(outputs.keys()) != {'output', 'topology'}:
        raise ValueError('unexpected input or output names')
    if tuple(inputs['A'].shape) != (ranks, M, K // ranks) or tuple(inputs['B'].shape) != (ranks, K // ranks, N):
        raise ValueError('input shapes disagree with launch dimensions')
    if tuple(outputs['output'].shape) != (M // ranks, N) or tuple(outputs['topology'].shape) != (6,):
        raise ValueError('output shapes disagree with launch dimensions')


class _CountingKernel:
    def __init__(self, wrapped, counter, *, skip=False):
        self._wrapped = wrapped
        self._counter = counter
        self._skip = skip

    def __getitem__(self, grid):
        if self._skip:
            return lambda *args, **kwargs: None
        launcher = self._wrapped[grid]

        def _invoke(*args, **kwargs):
            self._counter[0] += 1
            return launcher(*args, **kwargs)

        return _invoke


def run(rank, ranks, inputs, outputs, launch):
    _validate(rank, ranks, inputs, outputs, launch)
    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, TD_UTILS_SHA256, 'triton_dist.utils')
    td_common_ops = importlib.import_module('triton_dist.kernels.nvidia.common_ops')
    verify_pinned_module(td_common_ops, TD_COMMON_OPS_SHA256, 'triton_dist.kernels.nvidia.common_ops')

    t08, rs_mod = _load_t08_put()
    M, N = launch['M'], launch['N']
    local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])

    group = td_utils.initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('Triton-distributed rank/world disagrees with launcher')
        stream = torch.cuda.current_stream()
        rs_stream = torch.cuda.Stream(priority=-1)
        ctx = t08.create_gemm_rs_context(
            max_M=M,
            N=N,
            rank=rank,
            world_size=ranks,
            local_world_size=local_world_size,
            output_dtype=torch.bfloat16,
            rs_stream=rs_stream,
            BLOCK_M=launch['BLOCK_M'],
            BLOCK_N=launch['BLOCK_N'],
            BLOCK_K=launch['BLOCK_K'],
            GROUP_M=launch['GROUP_M'],
            stages=launch['stages'],
        )
        orig_put = rs_mod.kernel_intra_node_p2p_put
        put_count = [0]
        try:
            ctx.rs_ctx.reset_barriers()
            ctx.rs_ctx.scatter_bufs[local_rank].zero_()
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()

            skip_put = launch['mode'] == 'neg_skip_intra_put'
            rs_mod.kernel_intra_node_p2p_put = _CountingKernel(orig_put, put_count, skip=skip_put)

            a = inputs['A'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['A'][rank]
            b_raw = inputs['B'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['B'][rank]
            a = a.contiguous()
            b = b_raw.T.contiguous()

            result = t08.gemm_rs_multi_node(a, b, ctx)
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()

            outputs['output'].copy_(result)
            fullmesh = 1 if td_utils.has_fullmesh_nvlink() else 0
            outputs['topology'].copy_(
                torch.tensor(
                    [rank, ranks, local_rank, local_world_size, fullmesh, put_count[0]],
                    dtype=torch.int32,
                    device=outputs['topology'].device,
                )
            )
            td_utils.nvshmem_barrier_all_on_stream(stream)
            stream.synchronize()
        finally:
            rs_mod.kernel_intra_node_p2p_put = orig_put
            ctx.finalize()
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
