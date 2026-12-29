"""CPU-only unit tests for `tilescale-d1-all2all-001` (Refs #2601, #2481, #197, K-M.14/K-M.15)."""
import ast
from hashlib import sha256
import importlib.util
import inspect
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
XFE_DIR = HERE.parent / 'tilescale-moe-xfe-001'
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
ts_run = run.load_entry('harness.py::run', HERE)
ts_sources = run.load_entry('harness.py::a2a_sources', HERE)
ts_variant_codes = run.load_entry('harness.py::VARIANT_CODES', HERE)
ts_compile_error = ts_run.__globals__['TileScaleD1CompileError']
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_bundle_error = ts_judge.__globals__['BundleError']
ts_ref = run.load_entry('judge.py::reference_outputs', HERE)
ts_markdown = run.load_entry('judge.py::format_markdown', HERE)
CROSS_FRONTEND_PAIRS = run.load_entry('judge.py::CROSS_FRONTEND_PAIRS', HERE)

xfe_request = run.load_entry('harness.py::request', XFE_DIR)
A2A_SOURCE_PATH = ROOT / 'bench/tilelang/moe/all_to_all_single_2d/all_to_all_single_2d_tilescale.py'
A2A_EXPECTED_SHA256 = '5e172ed470124f946b2dd64072346b953c7604d25028433b4ae56fde4e6ce9ca'

COMMIT_TS = 'a' * 40
COMMIT_TD = 'b' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _bump_bf16_ulp(tensor, ulp_delta, index=0):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    target = index
    while target < n and (bits[target] & 0x7FFF) in (0, 0x7F80):
        target += 1
    assert target < n, 'no finite non-zero bf16 element found'
    val = bits[target]
    sign = val & 0x8000
    mag = val & 0x7FFF
    if mag + ulp_delta < 0x7F80:
        bits[target] = sign | (mag + ulp_delta)
    else:
        bits[target] = sign | max(1, mag - ulp_delta)
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _corrupt_bf16(tensor, *, alt=False):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    target = 0x4300 if alt else 0x4280
    alt_val = 0xC300 if alt else 0xC280
    bits[0] = target if bits[0] != target else alt_val
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _inject_bf16_sentinel(tensor, sentinel_bits=0x7FCD):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    bits[0] = sentinel_bits
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _bf16_to_floats(tensor):
    n = tensorfile.count(tensor.shape)
    bits = struct.unpack(f'<{n}H', tensor.data)
    return [struct.unpack('<f', struct.pack('<I', (b & 0xFFFF) << 16))[0] for b in bits]


class _StubTensorSpec:
    def __init__(self, shape, dtype):
        dims = (shape,) if isinstance(shape, int) else tuple(int(d) for d in shape)
        if not dims or any(d <= 0 for d in dims):
            raise ValueError(f'invalid tensor shape {shape!r}')
        self.shape = dims
        self.dtype = str(dtype)


class _StubPrimFunc:
    def __init__(self, fn, param_specs, source_text, had_string_annotations=False):
        self.name = fn.__name__
        self.param_specs = tuple(param_specs)
        self.source_text = source_text
        self.had_string_annotations = had_string_annotations


class _StubCompiledKernel:
    def __init__(self, prim_func):
        if not isinstance(prim_func, _StubPrimFunc):
            raise TypeError(f'expected _StubPrimFunc, got {type(prim_func).__name__}')
        self.prim_func = prim_func
        self.initialized = False
        self.allocator = None
        self.calls = []

    def initialize(self, allocator=None):
        if allocator is None:
            raise ValueError('allocator is required')
        self.initialized = True
        self.allocator = allocator

    def __call__(self, *args):
        if not self.initialized:
            raise RuntimeError(f'{self.prim_func.name} invoked before .initialize(allocator=...)')
        if len(args) != len(self.prim_func.param_specs):
            raise TypeError(
                f'{self.prim_func.name} expected {len(self.prim_func.param_specs)} args, got {len(args)}'
            )
        for arg, (pname, spec) in zip(args, self.prim_func.param_specs):
            if tuple(arg.shape) != spec.shape:
                raise ValueError(
                    f'{self.prim_func.name} arg {pname}: expected shape {spec.shape}, got {tuple(arg.shape)}'
                )
            if str(arg.dtype) != spec.dtype:
                raise ValueError(
                    f'{self.prim_func.name} arg {pname}: expected dtype {spec.dtype}, got {arg.dtype}'
                )
        self.calls.append(tuple((tuple(a.shape), str(a.dtype)) for a in args))


class _FakeTensor:
    def __init__(self, shape, dtype, device='cuda:0'):
        self.shape = tuple(int(d) for d in shape)
        self.dtype = str(dtype)
        self.device = device

    def zero_(self):
        return self

    def contiguous(self):
        return self

    def to(self, dtype):
        return _FakeTensor(self.shape, str(dtype), device=self.device)

    def copy_(self, other):
        if tuple(other.shape) != self.shape:
            raise ValueError(f'copy_ shape mismatch: dst {self.shape} vs src {tuple(other.shape)}')
        return self

    def __getitem__(self, idx):
        if isinstance(idx, int):
            if idx < 0 or idx >= self.shape[0]:
                raise IndexError(idx)
            return _FakeTensor(self.shape[1:], self.dtype, device=self.device)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            new_len = len(range(start, stop, step))
            return _FakeTensor((new_len,) + self.shape[1:], self.dtype, device=self.device)
        raise TypeError(f'unsupported index {idx!r}')


class _FakeAllocator:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _build_tilescale_and_torch_shims():
    compiled = []
    allocators = []

    tilelang_mod = ModuleType('tilelang')
    lang_mod = ModuleType('tilelang.language')

    def _compile(prim_func, compile_once=False, compile_group=None):
        kernel = _StubCompiledKernel(prim_func)
        compiled.append(kernel)
        return kernel

    def _prim_func(fn):
        sig = inspect.signature(fn)
        param_specs = []
        had_str = False
        for pname in sig.parameters:
            if pname not in fn.__annotations__:
                raise ValueError(f'{fn.__name__} parameter {pname!r} missing annotation')
            ann = fn.__annotations__[pname]
            if isinstance(ann, str):
                had_str = True
                ann = eval(ann, fn.__globals__, inspect.getclosurevars(fn).nonlocals)
            if not isinstance(ann, _StubTensorSpec):
                raise TypeError(f'{fn.__name__} parameter {pname!r} annotation is not T.Tensor: {ann!r}')
            param_specs.append((pname, ann))
        return _StubPrimFunc(fn, param_specs, inspect.getsource(fn), had_string_annotations=had_str)

    lang_mod.prim_func = _prim_func
    lang_mod.Tensor = lambda shape, dtype: _StubTensorSpec(shape, dtype)

    def _get_allocator(**_kwargs):
        alloc = _FakeAllocator()
        allocators.append(alloc)
        return alloc

    tilelang_mod.compile = _compile
    tilelang_mod.language = lang_mod
    tilelang_mod.get_allocator = _get_allocator
    tilelang_mod.tensor = lambda shape, dtype, allocator=None: _FakeTensor(shape, dtype, device='cuda:0')

    torch_mod = ModuleType('torch')
    torch_mod.bfloat16 = 'bfloat16'
    torch_mod.int32 = 'int32'
    torch_mod.int8 = 'int8'

    def _torch_tensor(data, dtype='int32', device='cuda'):
        shape = []
        cur = data
        while isinstance(cur, (list, tuple)):
            shape.append(len(cur))
            cur = cur[0] if cur else None
        return _FakeTensor(tuple(shape), dtype, device=device)

    torch_mod.tensor = _torch_tensor
    torch_mod.cuda = SimpleNamespace(synchronize=lambda: None)

    dist_mod = ModuleType('torch.distributed')
    dist_mod.barrier = lambda _group=None: None
    dist_mod.destroy_process_group = lambda: None
    torch_mod.distributed = dist_mod

    host_mod = SimpleNamespace(init_dist=lambda rank, ranks: (rank, ranks, 'fake_group'))
    topo_mod = SimpleNamespace(has_fullmesh_nvlink=lambda: True)

    sys_mods = {
        'tilelang': tilelang_mod,
        'tilelang.language': lang_mod,
        'torch': torch_mod,
        'torch.distributed': dist_mod,
    }
    return sys_mods, (tilelang_mod, host_mod, topo_mod), compiled, allocators


def _fake_io_for_test(test):
    dtype_map = {'bf16': 'bfloat16', 'int8': 'int8', 'int32': 'int32'}
    ins = {s['name']: _FakeTensor(s['shape'], dtype_map[s['dtype']], device='cuda:0') for s in test['inputs']}
    outs = {s['name']: _FakeTensor(s['shape'], dtype_map[s['dtype']], device='cuda:0') for s in test['outputs']}
    return ins, outs


def _dummy_tensors_for_non_d1_xfe_test(test):
    per_rank = {}
    for r in range(test['ranks']):
        rank_map = {}
        for spec in test['outputs']:
            if spec['name'] == 'topology':
                continue
            n = tensorfile.count(spec['shape'])
            if spec['dtype'] == 'bf16':
                data = struct.pack(f'<{n}H', *([0] * n))
            else:
                data = struct.pack(f'<{n}i', *([0] * n))
            rank_map[spec['name']] = tensorfile.Tensor(spec['dtype'], tuple(spec['shape']), data)
        per_rank[r] = rank_map
    return per_rank


def _make_bundle(
    root,
    batch,
    commit,
    *,
    is_tilescale,
    overrides=None,
    topo_overrides=None,
    a8_fail_test=None,
    drop_platform_test=None,
    status_overrides=None,
    refs_cache=None,
):
    overrides = overrides or {}
    topo_overrides = topo_overrides or {}
    status_overrides = status_overrides or {}
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=commit, limits_exceeded=[], env_mismatch=[])
    if is_tilescale:
        env_json = {
            'versions': {'tilelang': '0.0.2+cuda.git71e71457', 'torch': '2.9.1+cu126'},
            'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
            'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
        }
    else:
        env_json = {
            'versions': {
                'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
                'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0',
            },
            'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
            'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
        }
    _dump(root / 'env.json', env_json)

    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        variant = test['launch'].get('variant', 'control')
        is_det_neg = variant == 'wrong_slot'
        vcode = ts_variant_codes.get(variant, 1)

        if tid in status_overrides:
            status = status_overrides[tid]
            plat = platform_record(test)
            meta = {
                'status': status,
                'runs': [],
                'distinct': {},
                'platform': plat,
                'inputs': {
                    s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
                    for s in test['inputs']
                },
                'ranks': 2,
                'launcher': test['launcher'],
                'repeats': test['repeats'],
            }
            if tid == drop_platform_test:
                meta.pop('platform', None)
            manifest['tests'][tid] = status
            _dump(tdir / 'meta.json', meta)
            continue

        if refs_cache is not None and tid in refs_cache:
            refs = refs_cache[tid]
        elif test['launch'].get('kernel') == 'all_to_all_single_2d':
            refs = ts_ref(test, use_mutated=is_det_neg)
        else:
            refs = _dummy_tensors_for_non_d1_xfe_test(test)

        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        plat = platform_record(test)
        if tid == a8_fail_test:
            plat = json.loads(json.dumps(plat))
            plat['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
        meta = {
            'runs': [], 'distinct': {}, 'platform': plat,
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        if tid == drop_platform_test:
            meta.pop('platform', None)
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0', encoding='utf-8')
                    tensors = dict(refs[r])
                    if tid in overrides:
                        tensors = overrides[tid](rep, r, tensors, test)
                    topo_vals = (r, 2, 1, vcode)
                    if tid in topo_overrides:
                        topo_vals = topo_overrides[tid](rep, r, topo_vals, test)
                    tensors['topology'] = tensorfile.Tensor('int32', (4,), struct.pack('<4i', *topo_vals))
                    for name, tensor in tensors.items():
                        key = f'rank{r}/{name}'
                        digest = tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                rec = dist.one_run(test, work, 0)
                meta['runs'].append(rec)
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class TileScaleD1All2All001Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts_batch = ts_request()
        cls.td_batch = xfe_request()
        cls.ts_refs = {
            t['id']: ts_ref(t, use_mutated=(t['launch'].get('variant') == 'wrong_slot'))
            for t in cls.ts_batch['tests']
        }
        cls.td_refs = {
            t['id']: (
                ts_ref(t, use_mutated=False)
                if t['launch'].get('kernel') == 'all_to_all_single_2d'
                else _dummy_tensors_for_non_d1_xfe_test(t)
            )
            for t in cls.td_batch['tests']
        }

    def test_manifest_pins_cli_check_and_input_hashes(self):
        loaded_ts = run.load_batch(HERE)
        self.assertEqual(loaded_ts, self.ts_batch)
        self.assertEqual(loaded_ts['batch_id'], 'tilescale-d1-all2all-001')
        self.assertEqual(loaded_ts['supersedes'], 'tilescale-moe-004')
        self.assertEqual(
            loaded_ts['requires'],
            {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale', 'free_memory_per_gpu_gib': 8},
        )
        dist.check_request(loaded_ts)
        self.assertEqual(
            [t['id'] for t in loaded_ts['tests']],
            [
                'all_to_all_single_2d/exact',
                'all_to_all_single_2d/normal_zero_split',
                'all_to_all_single_2d/negative_wrong_slot',
                'all_to_all_single_2d/negative_drop_wait',
            ],
        )

        # Verify source SHA-256 and modules.json pin on disk.
        self.assertEqual(sha256(A2A_SOURCE_PATH.read_bytes()).hexdigest(), A2A_EXPECTED_SHA256)
        mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
        variants = ts_sources()
        for test in loaded_ts['tests']:
            self.assertEqual(test['assumptions'], ['A8'])
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['launcher'], 'tilescale')
            self.assertEqual(test['repeats'], 5)
            self.assertEqual(test['reference'], {'kind': 'none'})
            self.assertEqual(test['launch']['modules_sha256'], mod_sha)
            self.assertEqual(
                test['launch']['source_sha256'],
                sha256(variants[test['launch']['variant']]).hexdigest(),
            )
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertTrue(checks)
                self.assertTrue(all(v['match'] for v in checks.values()), test['id'])

        # Run CLI `harness.py --check`.
        proc = subprocess.run(
            [sys.executable, '-B', str(HERE / 'harness.py'), '--check'],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('ok: tilescale-d1-all2all-001 (4 tests)', proc.stdout)

    def test_zero_top_level_gpu_imports(self):
        forbidden = {'torch', 'triton', 'triton_dist', 'tilelang'}
        for fname in ('harness.py', 'judge.py'):
            tree = ast.parse((HERE / fname).read_text(encoding='utf-8'), filename=fname)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split('.', 1)[0], forbidden, f'{fname}: import {alias.name}')
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split('.', 1)[0], forbidden, f'{fname}: from {node.module}')

    def test_byte_identical_alignment_with_xfe_d1_entries(self):
        td_by_id = {t['id']: t for t in self.td_batch['tests']}
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        self.assertEqual(len(CROSS_FRONTEND_PAIRS), 3)

        for td_id, ts_id, mode, _rel in CROSS_FRONTEND_PAIRS:
            self.assertEqual(mode, 'exact')
            td_test = td_by_id[td_id]
            ts_test = ts_by_id[ts_id]
            self.assertEqual(td_test['inputs'], ts_test['inputs'], f'input drift: {td_id} vs {ts_id}')
            td_outs = {s['name']: s for s in td_test['outputs'] if s['name'] != 'topology'}
            ts_outs = {s['name']: s for s in ts_test['outputs'] if s['name'] != 'topology'}
            self.assertEqual(td_outs, ts_outs, f'output drift: {td_id} vs {ts_id}')

        neg = ts_by_id['all_to_all_single_2d/negative_wrong_slot']
        pos = ts_ref(neg, use_mutated=False)
        mut = ts_ref(neg, use_mutated=True)
        for r in range(2):
            self.assertNotEqual(pos[r]['output'].data, mut[r]['output'].data, f'rank {r} wrong_slot must differ')

    def test_cpu_kernel_construction_all_4_tests_and_tamper_rejection(self):
        for test in self.ts_batch['tests']:
            tid = test['id']
            for rank in (0, 1):
                sys_mods, rt_tuple, compiled, allocators = _build_tilescale_and_torch_shims()
                ins, outs = _fake_io_for_test(test)
                with patch.dict(os.environ, {'LOCAL_RANK': str(rank), 'LOCAL_WORLD_SIZE': '2'}), \
                        patch.dict(sys.modules, sys_mods), \
                        patch.dict(ts_run.__globals__, runtime=lambda rt=rt_tuple: rt):
                    ts_run(rank, 2, ins, outs, test['launch'])

                self.assertEqual(len(allocators), 1, (tid, rank))
                self.assertTrue(allocators[0].closed, (tid, rank))
                self.assertEqual(len(compiled), 2, (tid, rank))
                for k in compiled:
                    self.assertTrue(k.initialized, (tid, rank, k.prim_func.name))
                    self.assertFalse(k.prim_func.had_string_annotations, (tid, rank, k.prim_func.name))
                    self.assertEqual(len(k.calls), 1, (tid, rank, k.prim_func.name))

                recv_src = compiled[1].prim_func.source_text
                if tid == 'all_to_all_single_2d/negative_wrong_slot':
                    self.assertIn('T.wait_eq(sync_flags[1 - pid], 1, scope="sys", semantics="acquire")', recv_src)
                    self.assertIn('T.address_of(recv_buf[(1 - pid) * MAX_M + row, 0]),', recv_src)
                    self.assertNotIn('T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")', recv_src)
                elif tid == 'all_to_all_single_2d/negative_drop_wait':
                    self.assertNotIn('T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")', recv_src)
                else:
                    self.assertIn('T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")', recv_src)
                    self.assertIn('T.address_of(recv_buf[pid * MAX_M + row, 0]),', recv_src)

        # Tampered runtime module is rejected before launch.
        exact_test = self.ts_batch['tests'][0]
        sys_mods, _rt, _compiled, _allocs = _build_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.py'
            bad.write_text('# tampered\n', encoding='utf-8')
            ins, outs = _fake_io_for_test(exact_test)
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, sys_mods), \
                    patch.object(
                        ts_run.__globals__['importlib'],
                        'import_module',
                        side_effect=lambda name: SimpleNamespace(__name__=name, __file__=str(bad)),
                    ):
                with self.assertRaisesRegex(ValueError, 'does not match TileScale'):
                    ts_run(0, 2, ins, outs, exact_test['launch'])

        # Mismatched source_sha256 in launch is rejected.
        bad_launch = dict(exact_test['launch'], source_sha256='0' * 64)
        sys_mods, rt_tuple, _compiled, _allocs = _build_tilescale_and_torch_shims()
        ins, outs = _fake_io_for_test(exact_test)
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, sys_mods), \
                patch.dict(ts_run.__globals__, runtime=lambda rt=rt_tuple: rt):
            with self.assertRaisesRegex(ValueError, 'source SHA-256 mismatch'):
                ts_run(0, 2, ins, outs, bad_launch)

        # Compile exception maps to TileScaleD1CompileError (exit code 3 in gpurun).
        self.assertIn('compil', ts_compile_error.__name__.lower())

    def test_reference_matches_lean_witness_and_source_reference(self):
        gen_mod = ts_ref.__globals__['gen_inputs']
        a2a_tokens = tensorfile.Tensor(
            'int8', (2, 3, 2),
            struct.pack('<12b', 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53),
        )
        a2a_test = {
            'ranks': 2,
            'launch': {
                'kernel': 'all_to_all_single_2d', 'variant': 'control',
                'max_m': 3, 'hidden_dim': 2, 'splits': [[1, 2], [3, 0]], 'input_cast': 'bf16',
            },
            'inputs': [{'name': 'tokens', 'dtype': 'int8', 'shape': [2, 3, 2], 'gen': {}}],
        }
        with patch.object(gen_mod, 'generate', return_value=a2a_tokens):
            a2a_out = ts_ref(a2a_test)
        expected_r0 = [11.0, 13.0, 31.0, 37.0, 41.0, 43.0, 47.0, 53.0, 0.0, 0.0, 0.0, 0.0]
        expected_r1 = [17.0, 19.0, 23.0, 29.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.assertEqual(_bf16_to_floats(a2a_out[0]['output']), expected_r0)
        self.assertEqual(_bf16_to_floats(a2a_out[1]['output']), expected_r1)

        # Cross-check against reference_all_to_all_single_2d in the repository kernel file.
        spec = importlib.util.spec_from_file_location('d1_ref_mod', A2A_SOURCE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src_ref = mod.reference_all_to_all_single_2d(
            [[[11, 13], [17, 19], [23, 29]], [[31, 37], [41, 43], [47, 53]]],
            [[1, 2], [3, 0]],
            max_m=3,
            hidden_dim=2,
        )
        self.assertEqual([float(v) for row in src_ref['outputs'][0] for v in row], expected_r0)
        self.assertEqual([float(v) for row in src_ref['outputs'][1] for v in row], expected_r1)

    def test_judge_standalone_paired_cli_check_platform_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            # gpurun check-platform passes with exit 0.
            env_py = dict(os.environ, PYTHONPATH=str(ROOT / 'scripts'))
            cp = subprocess.run(
                [sys.executable, '-B', '-m', 'gpurun', 'check-platform', str(HERE), str(ts_root)],
                env=env_py,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)

            # Standalone judge passes.
            ts_report = ts_judge(ts_root, COMMIT_TS)
            self.assertTrue(ts_report['passed'])
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/exact']['status'], 'pass')
            self.assertTrue(ts_report['tests']['all_to_all_single_2d/exact']['bit_identical'])
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/normal_zero_split']['status'], 'pass')
            self.assertTrue(ts_report['tests']['all_to_all_single_2d/normal_zero_split']['bit_identical'])
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/negative_wrong_slot']['status'], 'expected_mismatch')
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/negative_drop_wait']['status'], 'no_trigger')

            # Paired CLI judge passes with exit 0 and emits valid JSON + Markdown.
            md_path = Path(tmp) / 'report.md'
            cli = [
                sys.executable, '-B', str(HERE / 'judge.py'), str(ts_root),
                '--request-commit', COMMIT_TS,
                '--triton-dist-bundle', str(td_root),
                '--triton-dist-request-commit', COMMIT_TD,
                '--markdown-out', str(md_path),
            ]
            proc = subprocess.run(cli, env=env_py, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            paired = json.loads(proc.stdout)
            self.assertTrue(paired['passed'])
            self.assertEqual(paired['triton_dist_batch_id'], 'tilescale-moe-xfe-001')
            self.assertEqual(set(paired['triton_dist_tests'].keys()), {
                'd1_all_to_all_single_2d/exact',
                'd1_all_to_all_single_2d/normal_zero_split',
            })
            for td_id, ts_id, _mode, rel in CROSS_FRONTEND_PAIRS:
                pair = paired['cross_frontend_pairs'][f'{td_id}__vs__{ts_id}']
                self.assertTrue(pair['passed'])
                self.assertEqual(pair['status'], 'agree' if rel == 'agree' else 'expected_mismatch')

            md = md_path.read_text(encoding='utf-8')
            self.assertEqual(md, ts_markdown(paired))
            self.assertIn('Overall verdict:** `PASS`', md)
            self.assertIn('tilescale-d1-all2all-001` vs `tilescale-moe-xfe-001', md)

    def test_judge_rejects_missing_dl03_platform_with_exit_2(self):
        env_py = dict(os.environ, PYTHONPATH=str(ROOT / 'scripts'))
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(
                ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                drop_platform_test='all_to_all_single_2d/exact', refs_cache=self.ts_refs,
            )
            with self.assertRaises(ts_bundle_error):
                ts_judge(ts_root, COMMIT_TS)

            # Both `gpurun check-platform` and `judge.py` CLI exit 2.
            cp = subprocess.run(
                [sys.executable, '-B', '-m', 'gpurun', 'check-platform', str(HERE), str(ts_root)],
                env=env_py, capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp.returncode, 2)

            jp = subprocess.run(
                [sys.executable, '-B', str(HERE / 'judge.py'), str(ts_root), '--request-commit', COMMIT_TS],
                env=env_py, capture_output=True, text=True, check=False,
            )
            self.assertEqual(jp.returncode, 2)
            self.assertIn('DL-03 platform metadata', jp.stderr)

    def test_judge_rejects_sentinel_leakage_on_output_and_topology(self):
        # 1. BF16 sentinel residue (0x7fcd) in output across positive, det negative, and obs negative.
        for tid in (
            'all_to_all_single_2d/exact',
            'all_to_all_single_2d/normal_zero_split',
            'all_to_all_single_2d/negative_wrong_slot',
            'all_to_all_single_2d/negative_drop_wait',
        ):
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def leak_output(_rep, r, tensors, _t):
                    if r == 0:
                        tensors['output'] = _inject_bf16_sentinel(tensors['output'])
                    return tensors

                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    overrides={tid: leak_output}, refs_cache=self.ts_refs,
                )
                rep = ts_judge(ts_root, COMMIT_TS)
                self.assertFalse(rep['passed'], tid)
                self.assertEqual(rep['tests'][tid]['status'], 'sentinel_untouched', tid)

        # 2. INT32 sentinel residue (-2147483648 == 0x80000000) in topology.
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'

            def leak_topo(_rep, r, vals, _t):
                return (r, 2, -2147483648, vals[3]) if r == 1 else vals

            _make_bundle(
                ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                topo_overrides={'all_to_all_single_2d/exact': leak_topo}, refs_cache=self.ts_refs,
            )
            rep = ts_judge(ts_root, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['all_to_all_single_2d/exact']['status'], 'sentinel_untouched')

    def test_judge_rejects_a8_flaky_1ulp_negative_and_error_classifications(self):
        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_td_root = Path(shared_tmp) / 'td_clean'
            _make_bundle(clean_td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            # 1. A8 violation fails even when tensors match.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'
                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    a8_fail_test='all_to_all_single_2d/exact', refs_cache=self.ts_refs,
                )
                rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                self.assertFalse(rep['passed'])
                self.assertEqual(rep['tests']['all_to_all_single_2d/exact']['status'], 'a8_violation')
                self.assertEqual(
                    rep['cross_frontend_pairs']['d1_all_to_all_single_2d/exact__vs__all_to_all_single_2d/exact']['status'],
                    'error',
                )

            # 2. Even a 1-ULP difference on either positive case fails (strictly exact 0 ULP).
            for tid, td_id in (
                ('all_to_all_single_2d/exact', 'd1_all_to_all_single_2d/exact'),
                ('all_to_all_single_2d/normal_zero_split', 'd1_all_to_all_single_2d/normal_zero_split'),
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    ts_root = Path(tmp) / 'ts'

                    def bump_1ulp(_rep, r, tensors, _t):
                        if r == 1:
                            tensors['output'] = _bump_bf16_ulp(tensors['output'], 1)
                        return tensors

                    _make_bundle(
                        ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                        overrides={tid: bump_1ulp}, refs_cache=self.ts_refs,
                    )
                    rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                    self.assertFalse(rep['passed'], tid)
                    self.assertEqual(rep['tests'][tid]['status'], 'value_mismatch', tid)
                    self.assertEqual(rep['cross_frontend_pairs'][f'{td_id}__vs__{tid}']['status'], 'mismatch', tid)

            # 3. Positive flakiness (1 of 5 repeats differs) -> flaky_mismatch.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def flaky_pos(rep_idx, r, tensors, _t):
                    if rep_idx == 3 and r == 0:
                        tensors['output'] = _corrupt_bf16(tensors['output'])
                    return tensors

                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    overrides={'all_to_all_single_2d/exact': flaky_pos}, refs_cache=self.ts_refs,
                )
                rep = ts_judge(ts_root, COMMIT_TS)
                self.assertFalse(rep['passed'])
                self.assertEqual(rep['tests']['all_to_all_single_2d/exact']['status'], 'flaky_mismatch')

            # 4. Deterministic negative control flakiness (Pattern A and Pattern B) -> flaky_mismatch.
            neg_tid = 'all_to_all_single_2d/negative_wrong_slot'
            neg_pair_key = f'd1_all_to_all_single_2d/exact__vs__{neg_tid}'
            for pattern in ('A', 'B'):
                with tempfile.TemporaryDirectory() as tmp:
                    ts_root = Path(tmp) / 'ts'

                    def flaky_neg(rep_idx, r, tensors, _t, pat=pattern):
                        if pat == 'A' and rep_idx == 4 and r == 0:
                            tensors['output'] = _corrupt_bf16(tensors['output'])
                        elif pat == 'B' and r == 1:
                            tensors['output'] = _corrupt_bf16(tensors['output'], alt=(rep_idx % 2 == 1))
                        return tensors

                    _make_bundle(
                        ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                        overrides={neg_tid: flaky_neg}, refs_cache=self.ts_refs,
                    )
                    rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                    self.assertFalse(rep['passed'], pattern)
                    self.assertEqual(rep['tests'][neg_tid]['status'], 'flaky_mismatch', pattern)
                    self.assertEqual(rep['cross_frontend_pairs'][neg_pair_key]['status'], 'flaky_mismatch', pattern)

            # 5. Deterministic negative control matching positive ref -> unexpected_match.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def force_pos(_rep, r, _tensors, t):
                    return dict(ts_ref(t, use_mutated=False)[r])

                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    overrides={neg_tid: force_pos}, refs_cache=self.ts_refs,
                )
                rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                self.assertFalse(rep['passed'])
                self.assertEqual(rep['tests'][neg_tid]['status'], 'unexpected_match')
                self.assertEqual(rep['cross_frontend_pairs'][neg_pair_key]['status'], 'unexpected_match')

            # 6. Deterministic negative control matching neither positive nor mutated ref -> unexpected_mismatch.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def wrong_other(_rep, r, tensors, _t):
                    if r == 1:
                        tensors['output'] = _corrupt_bf16(tensors['output'])
                    return tensors

                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    overrides={neg_tid: wrong_other}, refs_cache=self.ts_refs,
                )
                rep = ts_judge(ts_root, COMMIT_TS)
                self.assertFalse(rep['passed'])
                self.assertEqual(rep['tests'][neg_tid]['status'], 'unexpected_mismatch')

            # 7. Observational negative control triggering mismatch passes as expected_mismatch.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def trigger_obs(_rep, r, tensors, _t):
                    if r == 1:
                        tensors['output'] = _corrupt_bf16(tensors['output'])
                    return tensors

                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    overrides={'all_to_all_single_2d/negative_drop_wait': trigger_obs}, refs_cache=self.ts_refs,
                )
                rep = ts_judge(ts_root, COMMIT_TS)
                self.assertTrue(rep['passed'])
                self.assertEqual(rep['tests']['all_to_all_single_2d/negative_drop_wait']['status'], 'expected_mismatch')

            # 8. compile_error / runtime_error / timeout fail the batch.
            for status in ('compile_error', 'runtime_error', 'timeout'):
                with tempfile.TemporaryDirectory() as tmp:
                    ts_root = Path(tmp) / 'ts'
                    _make_bundle(
                        ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                        status_overrides={'all_to_all_single_2d/exact': status}, refs_cache=self.ts_refs,
                    )
                    rep = ts_judge(ts_root, COMMIT_TS)
                    self.assertFalse(rep['passed'], status)
                    self.assertEqual(rep['tests']['all_to_all_single_2d/exact']['status'], status)

            # 9. Wrong topology variant_code raises BundleError.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def bad_vcode(_rep, r, vals, _t):
                    return (r, 2, 1, 99) if r == 0 else vals

                _make_bundle(
                    ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                    topo_overrides={'all_to_all_single_2d/exact': bad_vcode}, refs_cache=self.ts_refs,
                )
                with self.assertRaises(ts_bundle_error):
                    ts_judge(ts_root, COMMIT_TS)


if __name__ == '__main__':
    unittest.main()
