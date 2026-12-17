"""CPU-only self-tests for protocol-1 GPU batch `d6-ag-group-gemm-001` (Issue #1943)."""
from enum import Enum
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / 'scripts'
for path in (HERE, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gpurun import run as gpurun_run  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

REQ_COMMIT = 'a' * 40


def _pack_int32(values, shape=None):
    sh = (len(values),) if shape is None else tuple(shape)
    return Tensor('int32', sh, struct.pack(f'<{len(values)}i', *values))


def _make_canonical_routing_tensors(routing_ref, block_m, ntiles_pad_approx, reverse_buckets=False):
    """Build valid routing output tensors from `HostRoutingRef` (optionally reversing atomic buckets)."""
    sorted_vals = [judge.INT32_SENTINEL] * (ntiles_pad_approx * block_m)
    for start, end, slots in routing_ref.token_buckets:
        ordered = sorted(slots, reverse=reverse_buckets)
        sorted_vals[start:end] = ordered
    for pad_start, pad_end in routing_ref.pad_ranges:
        for i in range(pad_start, pad_end):
            sorted_vals[i] = -1

    exp_vals = [judge.INT32_SENTINEL] * ntiles_pad_approx
    exp_vals[:routing_ref.ntiles] = list(routing_ref.expected_expert_ids)

    tm_vals = [judge.INT32_SENTINEL] * ntiles_pad_approx
    for start, end, tiles in routing_ref.tile_stage_buckets:
        ordered = sorted(tiles, reverse=reverse_buckets)
        tm_vals[start:end] = ordered

    return (
        _pack_int32(sorted_vals),
        _pack_int32(exp_vals),
        _pack_int32(tm_vals),
        _pack_int32([routing_ref.ntiles]),
    )


def _valid_env():
    return {
        'python': '3.11.17',
        'os': 'Ubuntu 22.04',
        'kernel': '6.8.0',
        'nodes': 1,
        'cuda': '12.6',
        'driver': '565.57.01',
        'gpus': [
            {'name': 'NVIDIA H800 PCIe', 'sm': 90},
            {'name': 'NVIDIA H800 PCIe', 'sm': 90},
        ],
        'versions': {
            'torch': '2.8.0+cu126',
            'triton': '3.7.1',
            'triton_dist': '3.7.1+git7908e4ea',
            'tilelang': None,
            'nvshmem_library': '3.6.5',
            'nvshmem_bindings': '0.3.0',
        },
    }


def _valid_platform(repeats=3, p2p_atomic=True):
    transport_run = [
        {'names': ['P2P'], 'bitmap': 1, 'reach': [[1], [1]]},
        {'names': ['P2P'], 'bitmap': 1, 'reach': [[1], [1]]},
    ]
    return {
        'devices': [0, 1],
        'cudaDevP2PAttrNativeAtomicSupported': {'0->1': p2p_atomic, '1->0': p2p_atomic},
        'nvlink': {'0->1': 4, '1->0': 4},
        'nvshmem_transport': [transport_run for _ in range(repeats)],
    }


_REF_CACHE = {}


def _cached_base_outputs(test):
    """Cache deterministic per-rank reference outputs across test methods to keep CPU tests fast."""
    tid = test['id']
    if tid in _REF_CACHE:
        return _REF_CACHE[tid]
    launch = test['launch']
    variant = launch['variant']
    ranks = test['ranks']
    regen = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']) for s in test['inputs']}
    per_rank_base = {}
    for rank in range(ranks):
        if variant == 'repaired_refusal':
            per_rank_base[rank] = {
                'refusal': _pack_int32([rank, ranks, 1, 1, 1, 0, 0, launch['K'], launch['BLOCK_K']]),
            }
        else:
            block_m = launch['BLOCK_M']
            num_exp = launch['num_experts']
            m_total = launch['ntokens_per_rank'] * ranks * launch['topk']
            ntiles_pad_approx = judge._cdiv(m_total, block_m) + num_exp
            rref = judge.host_routing_reference(regen['topk_ids'], rank, ranks, num_exp, block_m)
            s_tok, e_ids, t_m, ntiles_t = _make_canonical_routing_tensors(rref, block_m, ntiles_pad_approx)
            c_ref = judge.host_grouped_gemm_reference(regen['A'], regen['B'], regen['topk_ids'], rank)
            vcode = 0 if variant == 'original' else 1
            lm = _pack_int32([rank, ranks, 1, vcode, 3, 7, 1, 1])
            per_rank_base[rank] = {
                'c': c_ref,
                'sorted_token_ids': s_tok,
                'expert_ids': e_ids,
                'tiled_m': t_m,
                'ntiles': ntiles_t,
                'launch_mode': lm,
                '_rref': rref,
                '_ntiles_pad_approx': ntiles_pad_approx,
            }
    _REF_CACHE[tid] = per_rank_base
    return per_rank_base


def _write_synthetic_bundle(bundle_dir, batch, *, request_commit=REQ_COMMIT,
                            env_override=None, per_test_mutator=None,
                            include_done=True, include_platform=True, p2p_atomic=True):
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    env_data = _valid_env() if env_override is None else env_override
    (bundle_dir / 'env.json').write_text(json.dumps(env_data, indent=2) + '\n')

    manifest = {
        'batch_id': batch['batch_id'],
        'protocol': 1,
        'mode': 'dist',
        'request_commit': request_commit,
        'started': '2026-12-16T00:00:00Z',
        'finished': '2026-12-16T00:01:00Z',
        'env_mismatch': [],
        'limits_exceeded': [],
        'tests': {},
    }

    for test in batch['tests']:
        tid = test['id']
        launch = test['launch']
        ranks = test['ranks']
        repeats = test['repeats']
        test_dir = bundle_dir / tid
        test_dir.mkdir(parents=True, exist_ok=True)

        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }

        runs = []
        distinct = {}

        def _record_output(rep_outs, key, tensor):
            sha = tensor.sha256()
            rep_outs[key] = sha
            counts = distinct.setdefault(key, {})
            if sha not in counts:
                out_path = test_dir / 'out' / key / f'{sha}.tensor'
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(out_path, tensor)
            counts[sha] = counts.get(sha, 0) + 1

        per_rank_base = _cached_base_outputs(test)

        for rep in range(repeats):
            rep_outs = {}
            for rank in range(ranks):
                outs = {k: v for k, v in per_rank_base[rank].items() if not k.startswith('_')}
                if per_test_mutator is not None:
                    outs = per_test_mutator(tid, rep, rank, outs, per_rank_base[rank], launch)
                for name, tensor in outs.items():
                    _record_output(rep_outs, f'rank{rank}/{name}', tensor)
            runs.append({
                'status': 'ok',
                'exit_code': 0,
                'wall_time_s': 1.0,
                'rank_status': ['ok'] * ranks,
                'outputs': rep_outs,
            })

        meta = {
            'status': 'ok',
            'ranks': ranks,
            'launcher': test['launcher'],
            'repeats': repeats,
            'inputs': inputs_meta,
            'runs': runs,
            'distinct': distinct,
            'wall_time_s': float(repeats),
        }
        if include_platform:
            meta['platform'] = _valid_platform(repeats=repeats, p2p_atomic=p2p_atomic)
        (test_dir / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
        manifest['tests'][tid] = 'ok'

    (bundle_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if include_done:
        (bundle_dir / 'DONE').write_text('')


class _FakeTensor:
    """Minimal CPU stand-in for `torch.Tensor` used to drive the real D6 Python host entry."""

    def __init__(self, shape, dtype, data=None, device='cuda:0'):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.itemsize = 2 if dtype == 'float16' else (1 if dtype == 'int8' else (8 if dtype == 'int64' else 4))
        total = 1
        for d in self.shape:
            total *= d
        if data is None:
            # Deliberately fill empty allocations with deterministic non-sentinel garbage.
            self._data = [1337 if dtype == 'int32' else 0] * total
        else:
            assert len(data) == total, f'len(data)={len(data)} != {total}'
            self._data = list(data)

    def numel(self):
        return len(self._data)

    def is_contiguous(self):
        return True

    @property
    def is_cuda(self):
        return True

    def contiguous(self):
        return self

    def to(self, dtype):
        return _FakeTensor(self.shape, dtype, list(self._data), self.device)

    def stride(self, dim):
        s = 1
        for d in self.shape[dim + 1:]:
            s *= d
        return s

    def flatten(self):
        return _FakeTensor((len(self._data),), self.dtype, self._data, self.device)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if shape == (-1,):
            shape = (len(self._data),)
        return _FakeTensor(shape, self.dtype, self._data, self.device)

    def zero_(self):
        for i in range(len(self._data)):
            self._data[i] = 0
        return self

    def item(self):
        assert len(self._data) == 1
        return self._data[0]

    def copy_(self, other):
        assert len(self._data) == len(other._data), f'{len(self._data)} != {len(other._data)}'
        self._data[:] = other._data
        return self

    def __getitem__(self, idx):
        if isinstance(idx, int):
            if len(self.shape) == 1:
                return _FakeTensor((1,), self.dtype, [self._data[idx]], self.device)
            sub = 1
            for d in self.shape[1:]:
                sub *= d
            start = idx * sub
            return _FakeTensor(self.shape[1:], self.dtype, self._data[start:start + sub], self.device)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            assert step == 1
            sub = 1
            for d in self.shape[1:]:
                sub *= d
            view = _FakeTensor((stop - start, *self.shape[1:]), self.dtype,
                               self._data[start * sub:stop * sub], self.device)
            view._parent = (self, start * sub, stop * sub)
            orig_copy = view.copy_

            def _slice_copy(other):
                orig_copy(other)
                self._data[start * sub:stop * sub] = view._data
                return view

            view.copy_ = _slice_copy
            return view
        raise TypeError(f'unsupported index {idx!r}')


def _install_fake_runtime(tmp_dir, rank, ranks, events):
    """Build stub `torch`, `triton`, and `triton_dist` modules backed by real hashed files."""
    stub_files = {}
    for name in ('utils.py', 'common_ops.py', 'allgather.py', 'swizzle.py'):
        p = Path(tmp_dir) / name
        content = f'# stub {name}\n'.encode()
        p.write_bytes(content)
        stub_files[name] = (str(p), sha256(content).hexdigest())

    modules = {}

    class _Stream:
        def wait_stream(self, other):
            events.append('wait_stream')

    torch_mod = types.ModuleType('torch')
    torch_mod.float16 = 'float16'
    torch_mod.int8 = 'int8'
    torch_mod.int32 = 'int32'
    torch_mod.int64 = 'int64'
    torch_mod.dtype = str
    torch_mod.Tensor = _FakeTensor
    torch_mod.empty = lambda shape, dtype='float16', device='cuda:0': _FakeTensor(shape, dtype, device=device)
    torch_mod.zeros = lambda shape, dtype='int32', device='cuda:0': _FakeTensor(
        shape, dtype, [0] * (shape[0] if len(shape) == 1 else 1), device=device
    )
    torch_mod.tensor = lambda data, dtype='int32', device='cuda:0': _FakeTensor((len(data),), dtype, list(data), device)

    cuda_mod = types.ModuleType('torch.cuda')
    cuda_mod.Stream = _Stream
    cuda_mod.streams = types.SimpleNamespace(Stream=_Stream)
    cuda_mod.current_stream = lambda: _Stream()
    cuda_mod.synchronize = lambda: events.append('cuda.synchronize')
    cuda_mod.get_device_capability = lambda: (9, 0)
    torch_mod.cuda = cuda_mod

    dist_mod = types.ModuleType('torch.distributed')
    dist_mod.get_rank = lambda: rank
    dist_mod.get_world_size = lambda: ranks

    def _all_gather_into_tensor(out_t, inp_t, async_op=False):
        events.append(('all_gather_into_tensor', async_op))
        per = inp_t.numel()
        for r in range(ranks):
            out_t._data[r * per:(r + 1) * per] = list(inp_t._data)

    dist_mod.all_gather_into_tensor = _all_gather_into_tensor
    torch_mod.distributed = dist_mod

    class _JitKernel:
        def __init__(self, fn):
            self.fn = fn
            self.__name__ = fn.__name__

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                events.append(('kernel', self.__name__))
                if self.__name__ == 'calc_sorted_gather_index_kernel':
                    topk_ids_t, sorted_t, _acc_pad, _by_re, _by_er, _mpad, ntokens, tp, nexp, topk, bm, _bs = args[:12]
                    # Compute real routing prefix into sorted_t
                    t_tensor = Tensor('int32', (ntokens, topk), struct.pack(f'<{ntokens * topk}i', *topk_ids_t._data))
                    rref = judge.host_routing_reference(t_tensor, rank, tp, nexp, bm)
                    for start, end, slots in rref.token_buckets:
                        sorted_t._data[start:end] = sorted(slots)
                    for ps, pe in rref.pad_ranges:
                        for i in range(ps, pe):
                            sorted_t._data[i] = -1
                    _by_re._rref = rref
                    _by_re._bm = bm
                elif self.__name__ == 'threadblock_swizzle_ag_moe_kernel':
                    by_re, exp_t, tm_t, _ss, _se, ntiles_t = args[:6]
                    rref = by_re._rref
                    exp_t._data[:rref.ntiles] = list(rref.expected_expert_ids)
                    for start, end, tiles in rref.tile_stage_buckets:
                        tm_t._data[start:end] = sorted(tiles)
                    ntiles_t._data[0] = rref.ntiles
                elif self.__name__ == 'kernel_consumer_m_parallel_scatter_group_gemm':
                    _a, _b, c_t = args[:3]
                    for i in range(len(c_t._data)):
                        c_t._data[i] = (rank + 1)
                return types.SimpleNamespace(metadata=types.SimpleNamespace(launch_cooperative_grid=True))

            return _launch

    def _jit(fn=None, **kwargs):
        if fn is None:
            return lambda f: _JitKernel(f)
        return _JitKernel(fn)

    triton_mod = types.ModuleType('triton')
    triton_mod.__version__ = '3.7.1'
    triton_mod.jit = _jit
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.next_power_of_2 = lambda n: 1 << (max(n, 1) - 1).bit_length()
    tl_mod = types.ModuleType('triton.language')
    tl_mod.constexpr = int
    triton_mod.language = tl_mod

    td_mod = types.ModuleType('triton_dist')
    td_mod.jit = _jit
    td_lang = types.ModuleType('triton_dist.language')
    td_lang_extra = types.ModuleType('triton_dist.language.extra')
    td_lang_extra.libshmem_device = types.SimpleNamespace()
    td_lang_extra_le = types.ModuleType('triton_dist.language.extra.language_extra')
    td_lang_extra_le.__syncthreads = lambda: None
    td_lang.extra = td_lang_extra

    td_utils = types.ModuleType('triton_dist.utils')
    td_utils.__file__ = stub_files['utils.py'][0]
    td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
    td_utils.support_launch_cooperative_grid = lambda: True
    td_utils.launch_cooperative_grid_options = lambda: {'launch_cooperative_grid': True}
    td_utils.initialize_distributed = lambda: types.SimpleNamespace(rank=lambda: rank, size=lambda: ranks)
    td_utils.finalize_distributed = lambda: events.append('finalize_distributed')
    td_utils.nvshmem_barrier_all_on_stream = lambda s=None: events.append('nvshmem_barrier')
    td_utils.nvshmem_create_tensors = lambda shape, dtype, r, nlocal: [
        _FakeTensor(shape, dtype) for _ in range(nlocal)
    ]
    td_utils.nvshmem_free_tensor_sync = lambda t: events.append('nvshmem_free')

    td_kernels = types.ModuleType('triton_dist.kernels')
    td_nv = types.ModuleType('triton_dist.kernels.nvidia')

    common_ops = types.ModuleType('triton_dist.kernels.nvidia.common_ops')
    common_ops.__file__ = stub_files['common_ops.py'][0]
    common_ops._set_signal_cuda = lambda *a, **k: None
    common_ops.barrier_on_this_grid = lambda *a, **k: None
    common_ops.next_power_of_2 = triton_mod.next_power_of_2

    class _AGMethod(Enum):
        Auto = 0
        All2All_IntraNode = 1

    ag_mod = types.ModuleType('triton_dist.kernels.nvidia.allgather')
    ag_mod.__file__ = stub_files['allgather.py'][0]
    ag_mod.AllGatherMethod = _AGMethod
    ag_mod.get_auto_all_gather_method = lambda nr, nlr: _AGMethod.All2All_IntraNode
    ag_mod.cp_engine_producer_all_gather_intra_node = lambda *a, **k: events.append('cp_engine_ag_intra')
    ag_mod.cp_engine_producer_all_gather_inter_node = lambda *a, **k: events.append('cp_engine_ag_inter')

    swizzle_mod = types.ModuleType('triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton')
    swizzle_mod.__file__ = stub_files['swizzle.py'][0]

    def threadblock_swizzle_ag_moe_kernel(*a, **k):
        pass

    swizzle_mod.threadblock_swizzle_ag_moe_kernel = _JitKernel(threadblock_swizzle_ag_moe_kernel)

    td_nv.common_ops = common_ops
    td_nv.allgather = ag_mod
    td_nv.threadblock_swizzle_ag_moe_triton = swizzle_mod
    td_kernels.nvidia = td_nv
    td_mod.utils = td_utils
    td_mod.kernels = td_kernels
    td_mod.language = td_lang

    modules.update({
        'torch': torch_mod,
        'torch.cuda': cuda_mod,
        'torch.distributed': dist_mod,
        'triton': triton_mod,
        'triton.language': tl_mod,
        'triton_dist': td_mod,
        'triton_dist.utils': td_utils,
        'triton_dist.language': td_lang,
        'triton_dist.language.extra': td_lang_extra,
        'triton_dist.language.extra.language_extra': td_lang_extra_le,
        'triton_dist.kernels': td_kernels,
        'triton_dist.kernels.nvidia': td_nv,
        'triton_dist.kernels.nvidia.common_ops': common_ops,
        'triton_dist.kernels.nvidia.allgather': ag_mod,
        'triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton': swizzle_mod,
    })
    return modules, stub_files


class BatchSpecTests(unittest.TestCase):
    def test_batch_json_matches_builder_and_loads(self):
        spec = judge.build_batch_spec()
        on_disk = json.loads((HERE / 'batch.json').read_text())
        self.assertEqual(on_disk, spec)
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded['batch_id'], 'd6-ag-group-gemm-001')
        self.assertEqual(loaded['protocol'], 1)
        self.assertEqual(loaded['mode'], 'dist')
        self.assertIsNone(loaded['supersedes'])
        self.assertEqual(loaded['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})
        ids = [t['id'] for t in loaded['tests']]
        self.assertEqual(ids, [
            'd6/original/normal',
            'd6/original/boundary',
            'd6/repaired/normal',
            'd6/repaired/boundary',
            'd6/repaired/refusal_k_not_div_bk',
        ])
        for test in loaded['tests']:
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['launcher'], 'triton-dist')
            self.assertGreaterEqual(test['repeats'], 3)
            self.assertEqual(test['launch']['row'], 'D6')

    def test_wording_and_caveats(self):
        batch_text = (HERE / 'batch.json').read_text()
        readme_text = (HERE / 'README.md').read_text()
        forbidden_word = r'\b' + 'b' + 'ug' + r'\b'
        forbidden_paths = ('/' + 'home/', '/' + 'tmp/', '/' + 'Users/')
        for label, text in (('batch.json', batch_text), ('README.md', readme_text)):
            self.assertIsNone(re.search(forbidden_word, text, re.IGNORECASE), f'{label} contains forbidden wording')
            self.assertIn('finding (I)', text)
            self.assertIn('race freedom', text.lower())
            self.assertIn('#1677', text)
            for forbidden in forbidden_paths:
                self.assertNotIn(forbidden, text)

    def test_exact_fp16_representability(self):
        batch = judge.build_batch_spec()
        for test in batch['tests']:
            if test['launch']['variant'] == 'repaired_refusal':
                continue
            regen = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']) for s in test['inputs']}
            for name in ('A', 'B'):
                vals = judge._unpack_int8(regen[name])
                self.assertTrue(all(-2 <= v <= 2 for v in vals), f"{test['id']} {name} out of [-2, 2]")
            # Max dot product magnitude for K <= 192 with values in [-2, 2] is <= 768 < 2048 (exact in FP16).
            self.assertLessEqual(test['launch']['K'] * 4, 2048)


class PinVerificationTests(unittest.TestCase):
    def test_vendored_d6_pins_match_disk(self):
        self.assertEqual(
            harness.verify_pinned_file(harness.D6_ORIG_PATH, harness.D6_ORIG_SHA256, 'orig'),
            harness.D6_ORIG_PATH,
        )
        self.assertEqual(
            harness.verify_stripped_body(harness.D6_ORIG_PATH, harness.D6_UPSTREAM_BODY_SHA256, 'orig'),
            harness.D6_UPSTREAM_BODY_SHA256,
        )
        self.assertEqual(
            harness.verify_pinned_file(harness.D6_FIXED_PATH, harness.D6_FIXED_SHA256, 'fixed'),
            harness.D6_FIXED_PATH,
        )

    def test_corrupted_pins_rejected(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            harness.verify_pinned_file(harness.D6_ORIG_PATH, '0' * 64, 'orig')
        with self.assertRaisesRegex(ValueError, 'upstream body SHA-256 mismatch'):
            harness.verify_stripped_body(harness.D6_ORIG_PATH, '0' * 64, 'orig')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            harness.verify_pinned_file(harness.D6_FIXED_PATH, 'f' * 64, 'fixed')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mod.py'
            p.write_text('x = 1\n')
            mod = types.SimpleNamespace(__file__=str(p))
            with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                harness.verify_pinned_module(mod, '0' * 64, 'stub')


class HarnessExecutionTests(unittest.TestCase):
    def _run_test_case(self, test, rank, tamper_utils_sha=False):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            modules, stub_files = _install_fake_runtime(tmp, rank, test['ranks'], events)
            regen = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']) for s in test['inputs']}
            inputs = {}
            for spec in test['inputs']:
                t = regen[spec['name']]
                if spec['dtype'] == 'int8':
                    vals = judge._unpack_int8(t)
                    inputs[spec['name']] = _FakeTensor(spec['shape'], 'int8', vals)
                else:
                    vals = judge._unpack_int32(t)
                    inputs[spec['name']] = _FakeTensor(spec['shape'], 'int32', vals)
            outputs = {}
            for spec in test['outputs']:
                dtype = 'float16' if spec['dtype'] == 'fp16' else 'int32'
                fill = 0 if dtype == 'float16' else judge.INT32_SENTINEL
                n = 1
                for d in spec['shape']:
                    n *= d
                outputs[spec['name']] = _FakeTensor(spec['shape'], dtype, [fill] * n)

            env = {'RANK': str(rank), 'WORLD_SIZE': '2', 'LOCAL_RANK': str(rank), 'LOCAL_WORLD_SIZE': '2'}
            utils_sha = '0' * 64 if tamper_utils_sha else stub_files['utils.py'][1]
            with mock.patch.dict(sys.modules, modules), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(harness, 'UTILS_SHA256', utils_sha), \
                    mock.patch.object(harness, 'COMMON_OPS_SHA256', stub_files['common_ops.py'][1]), \
                    mock.patch.object(harness, 'ALLGATHER_SHA256', stub_files['allgather.py'][1]), \
                    mock.patch.object(harness, 'SWIZZLE_SHA256', stub_files['swizzle.py'][1]):
                harness.run(rank, 2, inputs, outputs, test['launch'])
            return outputs, events

    def test_harness_drives_original_repaired_and_refusal(self):
        batch = judge.build_batch_spec()
        by_id = {t['id']: t for t in batch['tests']}

        # 1. Original full path (rank 0 and rank 1)
        for rank in (0, 1):
            outs, events = self._run_test_case(by_id['d6/original/normal'], rank)
            self.assertIn(('kernel', '_copy_and_reset_and_barrier_all_kernel'), events)
            self.assertIn('cp_engine_ag_intra', events)
            self.assertIn(('kernel', 'calc_sorted_gather_index_kernel'), events)
            self.assertIn(('kernel', 'threadblock_swizzle_ag_moe_kernel'), events)
            self.assertIn(('kernel', 'kernel_consumer_m_parallel_scatter_group_gemm'), events)
            self.assertEqual(outs['ntiles']._data, [6])
            self.assertEqual(outs['expert_ids']._data[6:], [judge.INT32_SENTINEL, judge.INT32_SENTINEL])
            self.assertEqual(outs['tiled_m']._data[6:], [judge.INT32_SENTINEL, judge.INT32_SENTINEL])
            self.assertEqual(outs['sorted_token_ids']._data[6 * 128:], [judge.INT32_SENTINEL] * (2 * 128))
            self.assertEqual(outs['launch_mode']._data, [rank, 2, 1, 0, 3, 7, 1, 1])

        # 2. Repaired full path (boundary)
        outs, events = self._run_test_case(by_id['d6/repaired/boundary'], 1)
        self.assertIn(('all_gather_into_tensor', False), events)
        self.assertNotIn('cp_engine_ag_intra', events)
        self.assertIn(('kernel', 'calc_sorted_gather_index_kernel'), events)
        self.assertIn(('kernel', 'threadblock_swizzle_ag_moe_kernel'), events)
        self.assertIn(('kernel', 'kernel_consumer_m_parallel_scatter_group_gemm'), events)
        self.assertEqual(outs['ntiles']._data, [4])
        self.assertEqual(outs['launch_mode']._data, [1, 2, 1, 1, 3, 7, 1, 1])

        # 3. Expected refusal hits REAL line 441 guard in allgather_group_gemm_fixed.py before routing/consumer
        for rank in (0, 1):
            outs, events = self._run_test_case(by_id['d6/repaired/refusal_k_not_div_bk'], rank)
            self.assertIn(('all_gather_into_tensor', False), events)
            self.assertNotIn(('kernel', 'calc_sorted_gather_index_kernel'), events)
            self.assertNotIn(('kernel', 'kernel_consumer_m_parallel_scatter_group_gemm'), events)
            self.assertEqual(outs['refusal']._data, [rank, 2, 1, 1, 1, 0, 0, 96, 64])

    def test_harness_rejects_tampered_module_pin(self):
        batch = judge.build_batch_spec()
        with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
            self._run_test_case(batch['tests'][0], 0, tamper_utils_sha=True)


class RoutingAndJudgeTests(unittest.TestCase):
    def test_routing_table_invariants_and_negatives(self):
        batch = judge.build_batch_spec()
        test = batch['tests'][0]  # d6/original/normal
        launch = test['launch']
        topk_spec = next(s for s in test['inputs'] if s['name'] == 'topk_ids')
        topk_t = gen_inputs.generate(topk_spec['dtype'], topk_spec['shape'], topk_spec['gen'])
        bm = launch['BLOCK_M']
        nt_approx = judge._cdiv(256 * 2, bm) + 4

        for rank in (0, 1):
            rref = judge.host_routing_reference(topk_t, rank, 2, 4, bm)
            # Canonical and reversed atomic intra-bucket orders both pass
            for rev in (False, True):
                st, ex, tm, nt = _make_canonical_routing_tensors(rref, bm, nt_approx, reverse_buckets=rev)
                self.assertEqual(judge.verify_routing_tables(st, ex, tm, nt, rref, bm, nt_approx), [])

            # Negative 1: wrong ntiles
            st, ex, tm, _ = _make_canonical_routing_tensors(rref, bm, nt_approx)
            errs = judge.verify_routing_tables(st, ex, tm, _pack_int32([rref.ntiles + 1]), rref, bm, nt_approx)
            self.assertTrue(errs)

            # Negative 2: wrong expert_id
            ex_vals = judge._unpack_int32(ex)
            ex_vals[0] = (ex_vals[0] + 1) % 4
            errs = judge.verify_routing_tables(st, _pack_int32(ex_vals), tm, _pack_int32([rref.ntiles]), rref, bm, nt_approx)
            self.assertTrue(errs)

            # Negative 3: missing -1 padding in expert tail
            st_vals = judge._unpack_int32(st)
            pad_pos = rref.pad_ranges[0][0]
            st_vals[pad_pos] = 0
            errs = judge.verify_routing_tables(_pack_int32(st_vals), ex, tm, _pack_int32([rref.ntiles]), rref, bm, nt_approx)
            self.assertTrue(errs)

            # Negative 4: duplicate slot in sorted_token_ids
            st_vals = judge._unpack_int32(st)
            st_vals[0] = st_vals[1]
            errs = judge.verify_routing_tables(_pack_int32(st_vals), ex, tm, _pack_int32([rref.ntiles]), rref, bm, nt_approx)
            self.assertTrue(errs)

            # Negative 5: dirty sentinel tail
            ex_vals = judge._unpack_int32(ex)
            ex_vals[-1] = 0
            errs = judge.verify_routing_tables(st, _pack_int32(ex_vals), tm, _pack_int32([rref.ntiles]), rref, bm, nt_approx)
            self.assertTrue(errs)

        # Negative 6: wrong swizzle stage order on rank 1 (rank 1 swaps tile 1 before tile 0 in expert 0)
        rref1 = judge.host_routing_reference(topk_t, 1, 2, 4, bm)
        st, ex, tm, nt = _make_canonical_routing_tensors(rref1, bm, nt_approx)
        tm_vals = judge._unpack_int32(tm)
        self.assertEqual(tm_vals[:2], [1, 0])  # confirms non-trivial swizzle on rank 1
        tm_vals[0], tm_vals[1] = tm_vals[1], tm_vals[0]
        errs = judge.verify_routing_tables(st, ex, _pack_int32(tm_vals), nt, rref1, bm, nt_approx)
        self.assertTrue(errs)

    def test_judge_valid_bundle_passes(self):
        batch = judge.build_batch_spec()
        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch)
            ok, report = judge.judge_bundle(HERE, tmp, request_commit=REQ_COMMIT)
            self.assertTrue(ok, report)
            self.assertEqual(len(report['tests']), 5)
            for entry in report['tests']:
                self.assertEqual(entry['verdict'], 'pass')
            rc = judge.main([tmp, '--batch', str(HERE), '--request-commit', REQ_COMMIT])
            self.assertEqual(rc, 0)

    def test_judge_accepts_valid_atomic_routing_permutation_across_repeats(self):
        batch = judge.build_batch_spec()

        def mutate(tid, rep, rank, outs, base, launch):
            if tid == 'd6/repaired/normal' and rep == 1:
                st, ex, tm, nt = _make_canonical_routing_tensors(
                    base['_rref'], launch['BLOCK_M'], base['_ntiles_pad_approx'], reverse_buckets=True,
                )
                outs = dict(outs, sorted_token_ids=st, tiled_m=tm)
            return outs

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, per_test_mutator=mutate)
            ok, report = judge.judge_bundle(HERE, tmp, request_commit=REQ_COMMIT)
            self.assertTrue(ok, report)
            repaired_normal = next(e for e in report['tests'] if e['id'] == 'd6/repaired/normal')
            self.assertFalse(repaired_normal['ranks']['rank0']['outputs']['sorted_token_ids']['repeat_bit_identical'])
            self.assertTrue(repaired_normal['ranks']['rank0']['outputs']['c']['repeat_bit_identical'])

    def test_judge_rejects_perturbed_gemm_output(self):
        batch = judge.build_batch_spec()

        def mutate(tid, rep, rank, outs, base, launch):
            if tid == 'd6/repaired/normal' and rank == 0:
                raw = bytearray(outs['c'].data)
                orig_val = struct.unpack('<e', raw[:2])[0]
                raw[:2] = struct.pack('<e', orig_val + 10.0)
                outs = dict(outs, c=Tensor('fp16', outs['c'].shape, bytes(raw)))
            return outs

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, per_test_mutator=mutate)
            ok, report = judge.judge_bundle(HERE, tmp)
            self.assertFalse(ok)
            entry = next(e for e in report['tests'] if e['id'] == 'd6/repaired/normal')
            self.assertEqual(entry['verdict'], 'mismatch')
            self.assertIn('value_mismatch', entry['classes'])
            self.assertNotIn('tolerance', entry['classes'])
            rc = judge.main([tmp, '--batch', str(HERE)])
            self.assertEqual(rc, 1)

    def test_judge_rejects_plus_one_on_large_ref_element(self):
        """A +1.0 integer error on an element with |ref| >= 100 must fail (exact byte comparison)."""
        batch = judge.build_batch_spec()
        observed_ref = []

        def mutate(tid, rep, rank, outs, base, launch):
            if tid == 'd6/repaired/boundary' and rank == 1:
                count = len(outs['c'].data) // 2
                vals = list(struct.unpack(f'<{count}e', outs['c'].data))
                idx = max(range(count), key=lambda i: abs(vals[i]))
                if not observed_ref:
                    observed_ref.append((idx, vals[idx]))
                raw = bytearray(outs['c'].data)
                raw[2 * idx:2 * idx + 2] = struct.pack('<e', vals[idx] + 1.0)
                outs = dict(outs, c=Tensor('fp16', outs['c'].shape, bytes(raw)))
            return outs

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, per_test_mutator=mutate)
            self.assertTrue(observed_ref)
            self.assertGreaterEqual(abs(observed_ref[0][1]), 100.0)
            ok, report = judge.judge_bundle(HERE, tmp)
            self.assertFalse(ok)
            entry = next(e for e in report['tests'] if e['id'] == 'd6/repaired/boundary')
            self.assertEqual(entry['verdict'], 'mismatch')
            self.assertIn('value_mismatch', entry['classes'])
            self.assertNotIn('tolerance', entry['classes'])
            comp = entry['ranks']['rank1']['gemm']['comparisons'][0]['checks']
            self.assertFalse(comp['byte_exact'])
            self.assertEqual(comp['mismatched_elements'], 1)
            self.assertEqual(comp['max_abs'], 1.0)
            rc = judge.main([tmp, '--batch', str(HERE)])
            self.assertEqual(rc, 1)

    def test_judge_rejects_repeat_nondeterminism_on_c(self):
        batch = judge.build_batch_spec()

        def mutate(tid, rep, rank, outs, base, launch):
            if tid == 'd6/original/normal' and rank == 1 and rep == 2:
                raw = bytearray(outs['c'].data)
                raw[0] ^= 1  # 1-ULP bit flip: still tiny numerically, breaks repeat bit-identity
                outs = dict(outs, c=Tensor('fp16', outs['c'].shape, bytes(raw)))
            return outs

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, per_test_mutator=mutate)
            ok, report = judge.judge_bundle(HERE, tmp)
            self.assertFalse(ok)
            entry = next(e for e in report['tests'] if e['id'] == 'd6/original/normal')
            self.assertIn('nondeterminism', entry['classes'])

    def test_judge_rejects_invalid_routing_table(self):
        batch = judge.build_batch_spec()

        def mutate(tid, rep, rank, outs, base, launch):
            if tid == 'd6/repaired/boundary' and rank == 0:
                outs = dict(outs, ntiles=_pack_int32([99]))
            return outs

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, per_test_mutator=mutate)
            ok, report = judge.judge_bundle(HERE, tmp)
            self.assertFalse(ok)
            entry = next(e for e in report['tests'] if e['id'] == 'd6/repaired/boundary')
            self.assertIn('routing', entry['classes'])
            self.assertEqual(judge.main([tmp, '--batch', str(HERE)]), 1)

    def test_judge_rejects_failed_refusal(self):
        batch = judge.build_batch_spec()

        def mutate(tid, rep, rank, outs, base, launch):
            if tid == 'd6/repaired/refusal_k_not_div_bk' and rank == 1:
                outs = dict(outs, refusal=_pack_int32([1, 2, 0, 0, 0, 1, 1, 96, 64]))
            return outs

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, per_test_mutator=mutate)
            ok, report = judge.judge_bundle(HERE, tmp)
            self.assertFalse(ok)
            entry = next(e for e in report['tests'] if e['id'] == 'd6/repaired/refusal_k_not_div_bk')
            self.assertIn('refusal', entry['classes'])
            self.assertEqual(judge.main([tmp, '--batch', str(HERE)]), 1)

    def test_judge_enforces_dl03_platform_and_env_pins(self):
        batch = judge.build_batch_spec()
        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, include_platform=False)
            self.assertEqual(judge.main([tmp, '--batch', str(HERE)]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, include_done=False)
            self.assertEqual(judge.main([tmp, '--batch', str(HERE)]), 2)

        bad_env = _valid_env()
        bad_env['gpus'] = [{'name': 'NVIDIA A100', 'sm': 80}, {'name': 'NVIDIA A100', 'sm': 80}]
        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch, env_override=bad_env)
            self.assertEqual(judge.main([tmp, '--batch', str(HERE)]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_bundle(tmp, batch)
            self.assertEqual(judge.main([tmp, '--batch', str(HERE), '--request-commit', 'b' * 40]), 2)

    def test_judge_enforces_a8_when_cited(self):
        batch = judge.build_batch_spec()
        batch['tests'][0]['assumptions'] = ['A8']
        with tempfile.TemporaryDirectory() as tmp_batch, tempfile.TemporaryDirectory() as tmp_bundle:
            (Path(tmp_batch) / 'batch.json').write_text(json.dumps(batch, indent=2) + '\n')
            _write_synthetic_bundle(tmp_bundle, batch, p2p_atomic=False)
            ok, report = judge.judge_bundle(tmp_batch, tmp_bundle)
            self.assertFalse(ok)
            self.assertIn('a8', report['tests'][0]['classes'])
            self.assertEqual(judge.main([tmp_bundle, '--batch', tmp_batch]), 1)


if __name__ == '__main__':
    unittest.main()
