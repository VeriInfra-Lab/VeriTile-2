"""CPU-only unit tests for `tilescale-moe-ar-002` and paired `tilescale-moe-ar-xfe-001` (Refs #197, #287, #2486, K-M.18 / K-M.22)."""
import ast
from contextlib import nullcontext
from hashlib import sha256
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
AR001_DIR = HERE.parent / 'tilescale-moe-ar-001'
XFE_DIR = HERE.parent / 'tilescale-moe-ar-xfe-001'
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import agree, dist, run
from interp import tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
ts_run = ts_request.__globals__['run']
ts_build_routing = ts_request.__globals__['build_ar_routing_indices']
ts_ar_sources = ts_request.__globals__['ar_sources']
TileScaleMoEARCompileError = ts_request.__globals__['TileScaleMoEARCompileError']
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_ref = ts_judge.__globals__['reference_outputs']
ts_markdown = ts_judge.__globals__['format_markdown']
BundleError = ts_judge.__globals__['BundleError']
CROSS_FRONTEND_PAIRS = ts_judge.__globals__['CROSS_FRONTEND_PAIRS']

xfe_request = run.load_entry('harness.py::request', XFE_DIR)
xfe_run = xfe_request.__globals__['run']
xfe_verify_file = xfe_request.__globals__['verify_pinned_file']

TS_AR_PATH = ROOT / 'bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py'
TD_AR_PATH = ROOT / 'bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py'
KERNELS_LEAN_PATH = ROOT / 'bench/tilelang/moe/moe_reduce_ar/Kernels.lean'
EQUIV_CHECK_LEAN_PATH = ROOT / 'bench/equiv/moe_reduce_ar/Check.lean'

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


def _corrupt_bf16_large(tensor):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    bits[0] = 0x4280 if bits[0] != 0x4280 else 0xC280
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _corrupt_bf16_alt(tensor):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    bits[0] = 0x4300 if bits[0] != 0x4300 else 0xC300
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _inject_bf16_sentinel(tensor, sentinel_bits=0x7FCD, index=0):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    bits[index] = sentinel_bits
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _bf16_to_floats(tensor):
    n = tensorfile.count(tensor.shape)
    bits = struct.unpack(f'<{n}H', tensor.data)
    return [struct.unpack('<f', struct.pack('<I', (b & 0xFFFF) << 16))[0] for b in bits]


def _find_pipelined_name_assigns(source_text):
    """Return `(lineno, target_name)` for any `ast.Name` assignment inside `for ... in T.Pipelined(...)`."""
    tree = ast.parse(textwrap.dedent(source_text))
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter.func) == 'T.Pipelined'
        ):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Assign):
                    for target in inner.targets:
                        if isinstance(target, ast.Name):
                            found.append((inner.lineno, target.id))
    return found


def _check_atom_add_uint32_contract(prim_func):
    """Enforce TileScale 71e71457 `T.atom_add` `uint32` pointer + `T.cast` return contract."""
    tree = ast.parse(textwrap.dedent(prim_func.source_text))
    dtypes_by_param = {pname: spec.dtype for pname, spec in prim_func.param_specs}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'T.atom_add':
            target_arg = node.args[0]
            if isinstance(target_arg, ast.Subscript) and isinstance(target_arg.value, ast.Name):
                buf_name = target_arg.value.id
                buf_dtype = dtypes_by_param.get(buf_name)
                if buf_dtype != 'uint32':
                    raise TypeError(
                        f'T.atom_add target {buf_name!r} has dtype {buf_dtype!r}; '
                        'TileScale 71e71457 requires uint32 (const uint32_t *)'
                    )
        if isinstance(node, ast.Compare):
            lhs = ast.unparse(node.left)
            if lhs == 'old_cnt':
                raise TypeError(
                    'old_cnt (uint32 from T.atom_add) must be cast via T.cast(old_cnt, "int32") '
                    'before signed int32 comparison'
                )


# ---------------------------------------------------------------------------
# Faithful CPU-side TileScale / Torch shim for kernel construction & #2486 checks.
# ---------------------------------------------------------------------------

class _StubPassConfigKey:
    TL_DISABLE_WARP_SPECIALIZED = 'tl.disable_warp_specialized'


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
    def __init__(self, prim_func, pass_configs=None):
        if not isinstance(prim_func, _StubPrimFunc):
            raise TypeError(f'expected _StubPrimFunc, got {type(prim_func).__name__}')
        self.prim_func = prim_func
        self.pass_configs = dict(pass_configs) if pass_configs is not None else None
        self.initialized = False
        self.allocator = None
        self.calls = []
        self.arg_data = []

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
        self.arg_data.append(tuple(getattr(a, 'data', None) for a in args))


class _FakeTensor:
    def __init__(self, shape, dtype, device='cuda:0', data=None):
        self.shape = tuple(int(d) for d in shape)
        self.dtype = str(dtype)
        self.device = device
        self.data = data

    def zero_(self):
        return self

    def contiguous(self):
        return self

    def to(self, dtype):
        return _FakeTensor(self.shape, str(dtype), device=self.device, data=self.data)

    def copy_(self, other):
        if tuple(other.shape) != self.shape:
            raise ValueError(f'copy_ shape mismatch: dst {self.shape} vs src {tuple(other.shape)}')
        self.data = other.data
        return self

    def __mul__(self, _scalar):
        return _FakeTensor(self.shape, self.dtype, device=self.device)

    def repeat_interleave(self, repeats, dim=0):
        dims = list(self.shape)
        dims[dim] *= int(repeats)
        return _FakeTensor(tuple(dims), self.dtype, device=self.device)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = tuple(int(d) for d in shape[0])
        else:
            new_shape = tuple(int(d) for d in shape)
        if math.prod(new_shape) != math.prod(self.shape):
            raise ValueError(f'cannot reshape {self.shape} to {new_shape}')
        return _FakeTensor(new_shape, self.dtype, device=self.device)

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


class _FakeStream:
    def __init__(self, priority=0):
        self.priority = priority

    def wait_stream(self, _other):
        pass


class _FakeAllocator:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _build_tilescale_and_torch_shims(*, enforce_2486=True):
    compiled = []
    allocators = []

    tilelang_mod = ModuleType('tilelang')
    jit_mod = ModuleType('tilelang.jit')
    lang_mod = ModuleType('tilelang.language')

    def _compile(prim_func, compile_once=False, compile_group=None, pass_configs=None):
        if enforce_2486:
            _check_atom_add_uint32_contract(prim_func)
            binds = _find_pipelined_name_assigns(prim_func.source_text)
            if binds:
                raise RuntimeError(
                    f'Cannot find role for stmt: tirx.Bind (pipelined assigns: {binds})'
                )
            ws_disabled = bool(
                isinstance(pass_configs, dict)
                and pass_configs.get(_StubPassConfigKey.TL_DISABLE_WARP_SPECIALIZED) is True
            )
            if not ws_disabled:
                raise RuntimeError(
                    'TL_DISABLE_WARP_SPECIALIZED: True pass_config is required for moe_reduce_ar compilation'
                )
        kernel = _StubCompiledKernel(prim_func, pass_configs=pass_configs)
        compiled.append(kernel)
        return kernel

    def _prim_func(fn):
        sig = inspect.signature(fn)
        param_specs = []
        had_str = False
        for pname in sig.parameters:
            ann = fn.__annotations__[pname]
            if isinstance(ann, str):
                had_str = True
                raise NameError(f'deferred annotation on {pname}: {ann}')
            if not isinstance(ann, _StubTensorSpec):
                raise TypeError(f'{fn.__name__} parameter {pname!r} is not T.Tensor: {ann!r}')
            param_specs.append((pname, ann))
        source_text = inspect.getsource(fn)
        return _StubPrimFunc(fn, param_specs, source_text, had_string_annotations=had_str)

    lang_mod.prim_func = _prim_func
    lang_mod.Tensor = lambda shape, dtype: _StubTensorSpec(shape, dtype)
    lang_mod.ceildiv = lambda a, b: (a + b - 1) // b
    lang_mod.bfloat16 = 'bfloat16'
    lang_mod.int32 = 'int32'
    lang_mod.uint32 = 'uint32'
    lang_mod.float32 = 'float32'

    def _get_allocator(**_kwargs):
        alloc = _FakeAllocator()
        allocators.append(alloc)
        return alloc

    tilelang_mod.PassConfigKey = _StubPassConfigKey
    tilelang_mod.compile = _compile
    tilelang_mod.language = lang_mod
    tilelang_mod.get_allocator = _get_allocator
    tilelang_mod.tensor = lambda shape, dtype, allocator=None: _FakeTensor(shape, dtype, device='cuda:0')

    torch_mod = ModuleType('torch')
    torch_mod.bfloat16 = 'bfloat16'
    torch_mod.int32 = 'int32'
    torch_mod.uint32 = 'uint32'
    torch_mod.float32 = 'float32'
    torch_mod.int8 = 'int8'
    torch_mod.zeros = lambda shape, dtype='int32', device='cuda': _FakeTensor(shape, dtype, device=device)
    torch_mod.ones = lambda shape, dtype='float32', device='cuda': _FakeTensor(shape, dtype, device=device)
    torch_mod.empty = lambda shape, dtype='bfloat16', device='cuda': _FakeTensor(shape, dtype, device=device)
    torch_mod.zeros_like = lambda t: _FakeTensor(t.shape, t.dtype, device=t.device)

    def _torch_tensor(data, dtype='int32', device='cuda'):
        shape = []
        cur = data
        while isinstance(cur, (list, tuple)):
            shape.append(len(cur))
            cur = cur[0] if cur else None
        return _FakeTensor(tuple(shape), dtype, device=device, data=data)

    torch_mod.tensor = _torch_tensor
    torch_mod.cuda = SimpleNamespace(
        synchronize=lambda: None,
        current_stream=lambda: _FakeStream(),
        Stream=lambda priority=0: _FakeStream(priority=priority),
        stream=lambda _s: nullcontext(),
    )
    dist_mod = ModuleType('torch.distributed')
    dist_mod.barrier = lambda _group=None: None
    dist_mod.destroy_process_group = lambda: None
    torch_mod.distributed = dist_mod

    host_mod = SimpleNamespace(init_dist=lambda rank, ranks: (rank, ranks, 'fake_group'))
    topo_mod = SimpleNamespace(has_fullmesh_nvlink=lambda: True)

    sys_mods = {
        'tilelang': tilelang_mod,
        'tilelang.jit': jit_mod,
        'tilelang.language': lang_mod,
        'torch': torch_mod,
        'torch.distributed': dist_mod,
    }
    return sys_mods, (tilelang_mod, host_mod, topo_mod), compiled, allocators


def _fake_io_for_test(test):
    dtype_map = {'bf16': 'bfloat16', 'int8': 'int8', 'int32': 'int32', 'uint32': 'uint32', 'fp32': 'float32'}
    ins = {
        s['name']: _FakeTensor(s['shape'], dtype_map[s['dtype']], device='cuda:0')
        for s in test['inputs']
    }
    outs = {
        s['name']: _FakeTensor(s['shape'], dtype_map[s['dtype']], device='cuda:0')
        for s in test['outputs']
    }
    return ins, outs


def _make_bundle(
    root,
    batch,
    commit,
    *,
    is_tilescale,
    overrides=None,
    a8_fail_test=None,
    refs_cache=None,
    repeat_count_override=None,
):
    overrides = overrides or {}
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
        is_det_neg = variant == 'wrong_expert'
        if refs_cache is not None and tid in refs_cache:
            refs = refs_cache[tid]
        else:
            refs = ts_ref(test, use_mutated=is_det_neg)
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        plat = platform_record(test)
        if tid == a8_fail_test:
            plat = json.loads(json.dumps(plat))
            plat['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
        n_repeats = repeat_count_override.get(tid, test['repeats']) if repeat_count_override else test['repeats']
        meta = {
            'runs': [], 'distinct': {}, 'platform': plat,
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(n_repeats):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    tensors = dict(refs[r])
                    if tid in overrides:
                        tensors = overrides[tid](rep, r, tensors, test)
                    tensors['topology'] = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, 1, 1))
                    for name, tensor in tensors.items():
                        key = f'rank{r}/{name}'
                        digest = tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        work_dest = work / (key + '.tensor')
                        out_dest = tdir / 'out' / key / (digest + '.tensor')
                        work_dest.parent.mkdir(parents=True, exist_ok=True)
                        tensorfile.write(work_dest, tensor)
                        if not out_dest.exists():
                            out_dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(out_dest, tensor)
                rec = dist.one_run(test, work, 0)
                meta['runs'].append(rec)
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class TileScaleMoEAR002Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts_batch = ts_request()
        cls.td_batch = xfe_request()
        cls.ar001_batch = run.load_batch(AR001_DIR)
        cls.ts_refs = {
            t['id']: ts_ref(t, use_mutated=(t['launch'].get('variant') == 'wrong_expert'))
            for t in cls.ts_batch['tests']
        }
        cls.td_refs = {
            t['id']: ts_ref(t, use_mutated=False)
            for t in cls.td_batch['tests']
        }

    def test_load_batch_schema_and_input_hashes(self):
        loaded_ts = run.load_batch(HERE)
        self.assertEqual(loaded_ts, self.ts_batch)
        self.assertEqual(loaded_ts['batch_id'], 'tilescale-moe-ar-002')
        self.assertEqual(loaded_ts['supersedes'], 'tilescale-moe-ar-001')
        self.assertEqual(loaded_ts['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})
        self.assertGreaterEqual(loaded_ts['timeout_s'], 1200)
        self.assertEqual(len(loaded_ts['tests']), 4)
        dist.check_request(loaded_ts)
        for test in loaded_ts['tests']:
            self.assertEqual(test['assumptions'], ['A8'])
            self.assertEqual(test['launcher'], 'tilescale')
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['repeats'], 5)
            self.assertGreaterEqual(test['timeout_s'], 300)

        loaded_td = run.load_batch(XFE_DIR)
        self.assertEqual(loaded_td, self.td_batch)
        self.assertEqual(loaded_td['batch_id'], 'tilescale-moe-ar-xfe-001')
        self.assertIsNone(loaded_td['supersedes'])
        self.assertEqual(loaded_td['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})
        self.assertEqual(len(loaded_td['tests']), 2)
        dist.check_request(loaded_td)
        for test in loaded_td['tests']:
            self.assertEqual(test['launcher'], 'triton-dist')
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['repeats'], 5)

        for batch in (loaded_ts, loaded_td):
            for test in batch['tests']:
                with tempfile.TemporaryDirectory() as tmp:
                    checks = run.write_inputs(test, Path(tmp))
                    self.assertTrue(checks)
                    self.assertTrue(all(v['match'] for v in checks.values()), test['id'])

        bad_agree = {
            'protocol': 1, 'batch_id': 'bad-agree-ar-002', 'mode': 'agree',
            'tests': [{
                'id': 'bad', 'frontend': 'tilescale',
                'pair': {'original': 'a.py::run', 'candidate': 'b.py::run'},
                'inputs': [], 'outputs': [{'name': 'y', 'dtype': 'bf16', 'shape': [4]}],
                'ranks': 2, 'launcher': 'tilescale',
            }],
        }
        with self.assertRaises(ValueError):
            agree.check_request(bad_agree)

    def test_pre_run_predictions_and_exclusive_pair_documented(self):
        readme = (HERE / 'README.md').read_text(encoding='utf-8')
        notes_text = '\n'.join(self.ts_batch['notes'])

        # Exclusive pair: no must be stated explicitly in both README.md and batch.json notes.
        self.assertIn('Exclusive pair: no', readme)
        self.assertIn('Exclusive pair: no', notes_text)

        # Every test must have an explicit pre-run prediction in both README.md and batch.json notes.
        for test in self.ts_batch['tests']:
            tid = test['id']
            self.assertIn(tid, readme, f'README missing prediction for {tid}')
            self.assertIn(tid, notes_text, f'batch.json notes missing prediction for {tid}')
        for expected_token in ('0 ULP', 'BF16 ULP', 'expected_mismatch', 'no_trigger'):
            self.assertIn(expected_token, readme)
            self.assertIn(expected_token, notes_text)

    def test_2486_regressions_uint32_no_pipelined_bind_and_disable_ws(self):
        """Independent regression proofs for #2486 compile_error fixes."""
        src = TS_AR_PATH.read_text(encoding='utf-8')
        # Exact line count preserved so all REPORT.md / check_sources.py line citations stay aligned.
        self.assertEqual(len(src.splitlines()), 469)

        tree = ast.parse(src, filename='moe_reduce_ar.py')
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        # 1. `create_moe_ar_context` allocates `gemm_counter` as `torch.uint32`.
        ctx_src = ast.unparse(funcs['create_moe_ar_context'])
        self.assertIn('dtype=torch.uint32', ctx_src)
        self.assertNotIn('gemm_counter = torch.zeros((n_chunks_max,), dtype=torch.int32', ctx_src)

        # 2. `moe_gather_ar_grouped_gemm_kernel.main`: `gemm_counter` is `"uint32"`,
        #    `old_cnt` is cast via `T.cast(old_cnt, "int32")`, and NO `ast.Name` assign inside `T.Pipelined`.
        prod_outer = funcs['moe_gather_ar_grouped_gemm_kernel']
        prod_inner = [n for n in prod_outer.body if isinstance(n, ast.FunctionDef) and n.name == 'main'][0]
        ann_map = {arg.arg: ast.unparse(arg.annotation) for arg in prod_inner.args.args}
        self.assertEqual(ann_map['gemm_counter'], "T.Tensor((N_CHUNKS,), 'uint32')")
        self.assertEqual(ann_map['gemm_done_flag'], "T.Tensor((N_CHUNKS,), 'int32')")
        prod_src = ast.unparse(prod_inner)
        self.assertIn("T.cast(old_cnt, 'int32') == tiles_per_group - 1", prod_src)
        self.assertEqual(_find_pipelined_name_assigns(ast.unparse(prod_outer)), [])
        self.assertNotIn('row_idx =', prod_src)

        # 3. Negative proof: reverting `gemm_counter` to `"int32"` fails strict TileScale 71e71457 shim.
        sys_mods, (tl_mod, _h, _t), _comp, _alloc = _build_tilescale_and_torch_shims(enforce_2486=True)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods):
            bad_int32 = Path(tmp) / 'moe_reduce_ar_int32.py'
            bad_int32.write_text(src.replace('gemm_counter: T.Tensor((N_CHUNKS,), "uint32")',
                                             'gemm_counter: T.Tensor((N_CHUNKS,), "int32")', 1), encoding='utf-8')
            spec = importlib.util.spec_from_file_location('bad_ar_int32', bad_int32)
            mod_bad = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod_bad)
            pf = mod_bad.moe_gather_ar_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(TypeError, 'requires uint32'):
                tl_mod.compile(pf, pass_configs={tl_mod.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})

            # 4. Negative proof: restoring `row_idx = gather_index[...]` inside `T.Pipelined` fails strict shim.
            bad_bind = Path(tmp) / 'moe_reduce_ar_bind.py'
            old_inline = (
                '                    # Inline gather_index lookup (avoid tirx.Bind inside T.Pipelined).\n'
                '                    A_shared[i, k] = A[gather_index[pid_m * BLOCK_M + i], ko * BLOCK_K + k]'
            )
            restored_bind = (
                '                    row_idx = gather_index[pid_m * BLOCK_M + i]\n'
                '                    A_shared[i, k] = A[row_idx, ko * BLOCK_K + k]'
            )
            self.assertIn(old_inline, src)
            bad_bind.write_text(src.replace(old_inline, restored_bind, 1), encoding='utf-8')
            spec_b = importlib.util.spec_from_file_location('bad_ar_bind', bad_bind)
            mod_bind = importlib.util.module_from_spec(spec_b)
            spec_b.loader.exec_module(mod_bind)
            pf_bind = mod_bind.moe_gather_ar_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(RuntimeError, 'tirx.Bind'):
                tl_mod.compile(pf_bind, pass_configs={tl_mod.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})

            # 5. Negative proof: omitting `TL_DISABLE_WARP_SPECIALIZED: True` fails strict shim.
            spec_ok = importlib.util.spec_from_file_location('ok_ar_check', TS_AR_PATH)
            mod_ok = importlib.util.module_from_spec(spec_ok)
            spec_ok.loader.exec_module(mod_ok)
            pf_ok = mod_ok.moe_gather_ar_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(RuntimeError, 'TL_DISABLE_WARP_SPECIALIZED'):
                tl_mod.compile(pf_ok)
            with self.assertRaisesRegex(RuntimeError, 'TL_DISABLE_WARP_SPECIALIZED'):
                tl_mod.compile(pf_ok, pass_configs={tl_mod.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False})

    def test_exact_sha256_pins_and_tamper_rejection(self):
        # Verify pinned SHA-256 on disk for moe_reduce_ar.py, moe_reduce_ar_fixed.py, and modules.json.
        self.assertEqual(
            sha256(TS_AR_PATH.read_bytes()).hexdigest(),
            ts_run.__globals__['AR_SOURCE_SHA256'],
        )
        self.assertEqual(
            sha256(TD_AR_PATH.read_bytes()).hexdigest(),
            xfe_run.__globals__['D5_FIXED_SHA256'],
        )
        ref_modules = (HERE.parent / 'tilescale-moe-004' / 'modules.json').read_bytes()
        self.assertEqual((HERE / 'modules.json').read_bytes(), ref_modules)

        # Tamper rejection on moe_reduce_ar.py via ar_sources()
        with tempfile.TemporaryDirectory() as tmp:
            bad_ar = Path(tmp) / 'moe_reduce_ar.py'
            bad_ar.write_text('# tampered\n', encoding='utf-8')
            with patch.dict(ts_ar_sources.__globals__, AR_SOURCE_PATH=bad_ar):
                with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                    ts_ar_sources()

            # Tamper rejection on moe_reduce_ar_fixed.py via verify_pinned_file()
            bad_d5 = Path(tmp) / 'moe_reduce_ar_fixed.py'
            bad_d5.write_text('# tampered\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                xfe_verify_file(bad_d5, xfe_run.__globals__['D5_FIXED_SHA256'], 'D5 fixed')

            # Tamper rejection on installed TileScale module
            ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
            test_ts = ts_by_id['moe_reduce_ar/exact']
            sys_mods, _rt, _compiled, _allocs = _build_tilescale_and_torch_shims()
            ins, outs = _fake_io_for_test(test_ts)
            bad_mod = Path(tmp) / 'bad_tilelang.py'
            bad_mod.write_text('# tampered tilelang\n', encoding='utf-8')
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, sys_mods), \
                    patch.object(
                        ts_run.__globals__['importlib'],
                        'import_module',
                        side_effect=lambda name: SimpleNamespace(__name__=name, __file__=str(bad_mod)),
                    ):
                with self.assertRaisesRegex(ValueError, 'does not match TileScale'):
                    ts_run(0, 2, ins, outs, test_ts['launch'])

            # Tamper rejection on launch modules_sha256
            bad_launch = dict(test_ts['launch'], modules_sha256='0' * 64)
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}):
                with self.assertRaisesRegex(ValueError, 'modules.json SHA-256 mismatch'):
                    ts_run(0, 2, ins, outs, bad_launch)

            # Tamper rejection on installed triton_dist module
            td_by_id = {t['id']: t for t in self.td_batch['tests']}
            test_td = td_by_id['d5_moe_reduce_ar/exact']
            tampered_td = ModuleType('triton_dist.utils')
            tampered_td.__file__ = str(bad_mod)
            tampered_td.initialize_distributed = MagicMock()
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': MagicMock()}), \
                    patch.object(xfe_run.__globals__['importlib'], 'import_module', return_value=tampered_td):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    xfe_run(0, 2, ins, outs, test_td['launch'])
            tampered_td.initialize_distributed.assert_not_called()

    def test_byte_identical_input_and_output_alignment(self):
        td_by_id = {t['id']: t for t in self.td_batch['tests']}
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        ar001_by_id = {t['id']: t for t in self.ar001_batch['tests']}
        self.assertEqual(len(CROSS_FRONTEND_PAIRS), 3)

        # Byte-identical inputs vs tilescale-moe-ar-xfe-001 (#2487).
        for td_id, ts_id, _mode, _rel in CROSS_FRONTEND_PAIRS:
            td_test = td_by_id[td_id]
            ts_test = ts_by_id[ts_id]
            self.assertEqual(td_test['inputs'], ts_test['inputs'], f'input drift: {td_id} vs {ts_id}')
            td_outs = {s['name']: s for s in td_test['outputs'] if s['name'] != 'topology'}
            ts_outs = {s['name']: s for s in ts_test['outputs'] if s['name'] != 'topology'}
            self.assertEqual(td_outs, ts_outs, f'output spec drift: {td_id} vs {ts_id}')

        # Byte-identical inputs & outputs vs superseded tilescale-moe-ar-001 (#2486) on all 4 rows.
        self.assertEqual(set(ts_by_id), set(ar001_by_id))
        for tid in ts_by_id:
            self.assertEqual(ts_by_id[tid]['inputs'], ar001_by_id[tid]['inputs'], tid)
            self.assertEqual(ts_by_id[tid]['outputs'], ar001_by_id[tid]['outputs'], tid)

        # Verify all-reduce symmetry (rank 0 == rank 1), non-trivial nonzero output, and negative separation.
        exact_refs = self.ts_refs['moe_reduce_ar/exact']
        self.assertEqual(exact_refs[0]['output'].data, exact_refs[1]['output'].data)
        self.assertTrue(any(v != 0.0 for v in _bf16_to_floats(exact_refs[0]['output'])))

        neg_test = ts_by_id['moe_reduce_ar/negative_wrong_expert']
        pos_refs = ts_ref(neg_test, use_mutated=False)
        mut_refs = ts_ref(neg_test, use_mutated=True)
        for r in range(2):
            self.assertNotEqual(
                pos_refs[r]['output'].data,
                mut_refs[r]['output'].data,
                f'wrong_expert rank {r} must differ from positive reference',
            )

    def test_reference_matches_python_ref_and_lean_witnesses(self):
        """Tie pure-Python `reference_outputs` directly to `moe_reduce_ar_python_ref` AND Lean witnesses."""
        spec = importlib.util.spec_from_file_location('ts_ar_ref_direct', TS_AR_PATH)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        ar_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ar_mod)

        fixture = ar_mod.TWO_RANK_AR_FIXTURE
        expected = ar_mod.TWO_RANK_AR_EXPECTED
        py_ref_out = ar_mod.moe_reduce_ar_python_ref(fixture)
        self.assertEqual(py_ref_out, expected)
        self.assertEqual(expected, [[13, 19], [13, 19]])

        kernels_lean = KERNELS_LEAN_PATH.read_text(encoding='utf-8')
        self.assertIn('#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[13.0, 19.0]]', kernels_lean)
        self.assertIn('| ⟨0, _⟩, ⟨0, _⟩ => 13', kernels_lean)
        self.assertIn('| ⟨0, _⟩, ⟨1, _⟩ => 19', kernels_lean)
        self.assertIn('| ⟨1, _⟩, ⟨0, _⟩ => 13', kernels_lean)
        self.assertIn('| ⟨1, _⟩, ⟨1, _⟩ => 19', kernels_lean)

        equiv_check_lean = EQUIV_CHECK_LEAN_PATH.read_text(encoding='utf-8')
        self.assertIn('fD.mem.cell (RepairedSourceConsumer.outCell 0 0) = .of .bf16 (some 13)', equiv_check_lean)
        self.assertIn('fD.mem.cell (RepairedSourceConsumer.outCell 0 1) = .of .bf16 (some 19)', equiv_check_lean)
        self.assertIn('fD.mem.cell (RepairedSourceConsumer.outCell 1 0) = .of .bf16 (some 13)', equiv_check_lean)
        self.assertIn('fD.mem.cell (RepairedSourceConsumer.outCell 1 1) = .of .bf16 (some 19)', equiv_check_lean)

        flat_x = [v for rank_rows in fixture for slot_row in rank_rows for v in slot_row]
        ar_x = tensorfile.Tensor('int8', (2, 1, 2, 2), struct.pack('<8b', *flat_x))
        ar_w = tensorfile.Tensor('int8', (2, 4, 2, 2), struct.pack('<32b', *([1, 0, 0, 1] * 8)))
        witness_test = {
            'ranks': 2,
            'launch': {
                'kernel': 'moe_reduce_ar', 'variant': 'control',
                'ntokens_logical': 1, 'tok_repeat': 1, 'topk': 2, 'num_experts': 4,
                'K': 2, 'N_logical': 2, 'col_repeat': 1, 'input_cast': 'bf16', 'input_scale': 1.0,
            },
            'inputs': [
                {'name': 'x_logical', 'dtype': 'int8', 'shape': [2, 1, 2, 2], 'gen': {}},
                {'name': 'w_logical', 'dtype': 'int8', 'shape': [2, 4, 2, 2], 'gen': {}},
            ],
        }
        gen_mod = ts_ref.__globals__['gen_inputs']
        with patch.object(gen_mod, 'generate', side_effect=[ar_x, ar_w]):
            ref_out = ts_ref(witness_test)
        for r in range(2):
            self.assertEqual(_bf16_to_floats(ref_out[r]['output']), [float(v) for v in py_ref_out[r]])
            self.assertEqual(_bf16_to_floats(ref_out[r]['output']), [float(v) for v in expected[r]])

    def test_mock_execution_both_harnesses_and_mutations(self):
        # 1. TileScale harness (`tilescale-moe-ar-002/harness.py`) across all 4 tests and both ranks.
        orig_disk_sha = sha256(TS_AR_PATH.read_bytes()).hexdigest()
        _, ctrl_experts = ts_build_routing(wrong_expert=False)
        _, wrong_experts = ts_build_routing(wrong_expert=True)
        self.assertEqual(wrong_experts, [(e + 1) % 4 for e in ctrl_experts])

        for test in self.ts_batch['tests']:
            tid = test['id']
            variant = test['launch']['variant']
            for rank in (0, 1):
                sys_mods, rt_tuple, compiled, allocators = _build_tilescale_and_torch_shims(enforce_2486=True)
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
                    self.assertEqual(
                        k.pass_configs,
                        {_StubPassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
                        (tid, rank, k.prim_func.name),
                    )
                    self.assertEqual(len(k.calls), test['launch']['rounds'], (tid, rank, k.prim_func.name))

                # Producer arg 4 is `expert_index`, arg 5 is `gemm_counter` (`uint32`), arg 6 is `gemm_done_flag` (`int32`).
                prod_last_shapes_dtypes = compiled[0].calls[-1]
                self.assertEqual(prod_last_shapes_dtypes[5], ((1,), 'uint32'), (tid, rank))
                self.assertEqual(prod_last_shapes_dtypes[6], ((1,), 'int32'), (tid, rank))

                prod_expert_arg = compiled[0].arg_data[-1][4]
                if variant == 'wrong_expert':
                    self.assertEqual(prod_expert_arg, wrong_experts, (tid, rank))
                else:
                    self.assertEqual(prod_expert_arg, ctrl_experts, (tid, rank))

                cons_src = compiled[1].prim_func.source_text
                if variant == 'drop_peer_wait':
                    self.assertNotIn('topk_done_flag[rank, src_rank]', cons_src)
                    self.assertIn('topk_done_flag[peer, rank]', cons_src)
                else:
                    self.assertIn('topk_done_flag[rank, src_rank]', cons_src)

        # Unmodified repository source file on disk must never be altered.
        self.assertEqual(sha256(TS_AR_PATH.read_bytes()).hexdigest(), orig_disk_sha)

        # 2. Triton-distributed harness (`tilescale-moe-ar-xfe-001/harness.py`) across both tests and both ranks.
        for test in self.td_batch['tests']:
            tid = test['id']
            for rank in (0, 1):
                torch_mod = MagicMock()
                td_utils, td_common, td_moe_utils = MagicMock(), MagicMock(), MagicMock()
                td_utils.initialize_distributed.return_value = SimpleNamespace(rank=lambda: rank, size=lambda: 2)
                td_utils.has_fullmesh_nvlink.return_value = True
                mod_map = {
                    'triton_dist.utils': td_utils,
                    'triton_dist.kernels.nvidia.common_ops': td_common,
                    'triton_dist.kernels.nvidia.moe_utils': td_moe_utils,
                }
                fake_d5 = MagicMock()
                fake_ctx = MagicMock()
                fake_d5.create_moe_ar_context.return_value = fake_ctx
                ins = {
                    'x_logical': MagicMock(shape=(2, 8, 2, 64)),
                    'w_logical': MagicMock(shape=(2, 4, 64, 8)),
                }
                outs = {
                    'output': MagicMock(shape=(512, 128), device=f'cuda:{rank}'),
                    'topology': MagicMock(shape=(4,), device=f'cuda:{rank}'),
                }
                with patch.dict(os.environ, {'LOCAL_RANK': str(rank), 'LOCAL_WORLD_SIZE': '2'}), \
                        patch.dict(sys.modules, {'torch': torch_mod}), \
                        patch.object(xfe_run.__globals__['importlib'], 'import_module', side_effect=mod_map.__getitem__), \
                        patch.dict(
                            xfe_run.__globals__,
                            verify_pinned_module=lambda *a: None,
                            load_pinned_module=lambda *a: fake_d5,
                        ):
                    xfe_run(rank, 2, ins, outs, test['launch'])
                fake_d5.create_moe_ar_context.assert_called_once()
                self.assertEqual(fake_d5.run_moe_reduce_ar.call_count, test['launch']['rounds'], (tid, rank))
                fake_ctx.finalize.assert_called_once()
                td_utils.finalize_distributed.assert_called_once()

    def test_judge_standalone_paired_cli_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            ts_report = ts_judge(ts_root, COMMIT_TS)
            self.assertTrue(ts_report['passed'])
            self.assertEqual(ts_report['tests']['moe_reduce_ar/exact']['status'], 'pass')
            self.assertEqual(ts_report['tests']['moe_reduce_ar/normal']['status'], 'pass')
            self.assertEqual(ts_report['tests']['moe_reduce_ar/negative_wrong_expert']['status'], 'expected_mismatch')
            self.assertEqual(ts_report['tests']['moe_reduce_ar/negative_drop_peer_wait']['status'], 'no_trigger')

            cli = [
                sys.executable, '-B', str(HERE / 'judge.py'), str(ts_root),
                '--request-commit', COMMIT_TS,
                '--triton-dist-bundle', str(td_root),
                '--triton-dist-request-commit', COMMIT_TD,
            ]
            paired_report = json.loads(subprocess.check_output(cli, text=True))
            self.assertTrue(paired_report['passed'])
            self.assertEqual(paired_report['batch_id'], 'tilescale-moe-ar-002')
            self.assertEqual(paired_report['triton_dist_batch_id'], 'tilescale-moe-ar-xfe-001')
            pairs = paired_report['cross_frontend_pairs']
            for td_id, ts_id, _mode, rel in CROSS_FRONTEND_PAIRS:
                key = f'{td_id}__vs__{ts_id}'
                self.assertTrue(pairs[key]['passed'], key)
                self.assertEqual(pairs[key]['status'], 'agree' if rel == 'agree' else 'expected_mismatch', key)

            md = ts_markdown(paired_report)
            self.assertIn('Overall verdict:** `PASS`', md)
            self.assertIn('tilescale-moe-ar-002` vs `tilescale-moe-ar-xfe-001', md)
            self.assertIn('d5_moe_reduce_ar/exact', md)
            self.assertIn('d5_moe_reduce_ar/normal', md)
            self.assertIn('expected_mismatch', md)

    def test_judge_bf16_ulp_bound_within_and_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'

            def bump_2ulp(_rep, r, tensors, _test):
                if r == 0:
                    tensors['output'] = _bump_bf16_ulp(tensors['output'], 2)
                return tensors

            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                         overrides={'moe_reduce_ar/normal': bump_2ulp}, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            report = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD, max_bf16_ulp=2)
            self.assertTrue(report['passed'])
            pair = report['cross_frontend_pairs']['d5_moe_reduce_ar/normal__vs__moe_reduce_ar/normal']
            self.assertEqual(pair['status'], 'agree')
            self.assertEqual(pair['max_ulp'], 2)
            self.assertFalse(pair['bit_identical'])

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'

            def bump_3ulp(_rep, r, tensors, _test):
                if r == 0:
                    tensors['output'] = _bump_bf16_ulp(tensors['output'], 3)
                return tensors

            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                         overrides={'moe_reduce_ar/normal': bump_3ulp}, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            report = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD, max_bf16_ulp=2)
            self.assertFalse(report['passed'])
            pair = report['cross_frontend_pairs']['d5_moe_reduce_ar/normal__vs__moe_reduce_ar/normal']
            self.assertEqual(pair['status'], 'tolerance_mismatch')
            self.assertEqual(pair['classification'], 'tolerance')
            self.assertEqual(pair['max_ulp'], 3)
            self.assertFalse(pair['passed'])

    def test_judge_rejects_flaky_deterministic_negative_and_positive(self):
        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_td = Path(shared_tmp) / 'td'
            _make_bundle(clean_td, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            # Pattern A: 4/5 repeats match mutated ref, 1 repeat differs.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def flaky_1_of_5(rep, r, tensors, _t):
                    if rep == 4 and r == 0:
                        tensors['output'] = _corrupt_bf16_large(tensors['output'])
                    return tensors

                _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                             overrides={'moe_reduce_ar/negative_wrong_expert': flaky_1_of_5},
                             refs_cache=self.ts_refs)
                ts_rep = ts_judge(ts_root, COMMIT_TS)
                self.assertFalse(ts_rep['passed'])
                self.assertEqual(ts_rep['tests']['moe_reduce_ar/negative_wrong_expert']['status'], 'flaky_mismatch')
                self.assertFalse(ts_rep['tests']['moe_reduce_ar/negative_wrong_expert']['passed'])

                pair_rep = ts_judge(ts_root, COMMIT_TS, clean_td, COMMIT_TD)
                self.assertFalse(pair_rep['passed'])
                pair = pair_rep['cross_frontend_pairs']['d5_moe_reduce_ar/exact__vs__moe_reduce_ar/negative_wrong_expert']
                self.assertEqual(pair['status'], 'flaky_mismatch')
                self.assertFalse(pair['passed'])

            # Pattern B: every repeat mismatches positive ref yet alternates between two wrong tensors.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def flaky_two_wrong(rep, r, tensors, _t):
                    if r == 1:
                        tensors['output'] = (
                            _corrupt_bf16_alt(tensors['output']) if rep % 2 == 1
                            else _corrupt_bf16_large(tensors['output'])
                        )
                    return tensors

                _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                             overrides={'moe_reduce_ar/negative_wrong_expert': flaky_two_wrong},
                             refs_cache=self.ts_refs)
                ts_rep = ts_judge(ts_root, COMMIT_TS)
                self.assertFalse(ts_rep['passed'])
                self.assertEqual(ts_rep['tests']['moe_reduce_ar/negative_wrong_expert']['status'], 'flaky_mismatch')

            # Pattern C: positive test flaky across repeats.
            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'

                def flaky_pos(rep, r, tensors, _t):
                    if rep == 3 and r == 0:
                        tensors['output'] = _corrupt_bf16_large(tensors['output'])
                    return tensors

                _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                             overrides={'moe_reduce_ar/exact': flaky_pos}, refs_cache=self.ts_refs)
                ts_rep = ts_judge(ts_root, COMMIT_TS)
                self.assertFalse(ts_rep['passed'])
                self.assertEqual(ts_rep['tests']['moe_reduce_ar/exact']['status'], 'flaky_mismatch')
                pair_rep = ts_judge(ts_root, COMMIT_TS, clean_td, COMMIT_TD)
                self.assertFalse(pair_rep['passed'])
                pair = pair_rep['cross_frontend_pairs']['d5_moe_reduce_ar/exact__vs__moe_reduce_ar/exact']
                self.assertEqual(pair['status'], 'flaky_mismatch')

    def test_judge_rejects_forbidden_outcome_for_every_row(self):
        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_ts = Path(shared_tmp) / 'ts_clean'
            clean_td = Path(shared_tmp) / 'td_clean'
            _make_bundle(clean_ts, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(clean_td, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            for test in self.ts_batch['tests']:
                tid = test['id']
                variant = test['launch']['variant']
                if variant == 'wrong_expert':
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'
                        _make_bundle(
                            ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                            overrides={tid: lambda _rep, r, _ten, t: dict(ts_ref(t, use_mutated=False)[r])},
                            refs_cache=self.ts_refs,
                        )
                        rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertFalse(rep['passed'], tid)
                        self.assertEqual(rep['tests'][tid]['status'], 'unexpected_match', tid)
                        prep = ts_judge(ts_root, COMMIT_TS, clean_td, COMMIT_TD)
                        self.assertFalse(prep['passed'], tid)
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'
                        _make_bundle(
                            ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                            overrides={tid: lambda _rep, r, ten, _t: {**ten, 'output': _corrupt_bf16_large(ten['output'])} if r == 1 else ten},
                            refs_cache=self.ts_refs,
                        )
                        rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertFalse(rep['passed'], tid)
                        self.assertEqual(rep['tests'][tid]['status'], 'unexpected_mismatch', tid)
                elif variant == 'drop_peer_wait':
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'
                        _make_bundle(
                            ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                            overrides={tid: lambda _rep, r, ten, _t: {**ten, 'output': _corrupt_bf16_large(ten['output'])} if r == 1 else ten},
                            refs_cache=self.ts_refs,
                        )
                        rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertTrue(rep['passed'], tid)
                        self.assertEqual(rep['tests'][tid]['status'], 'expected_mismatch', tid)
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'
                        _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                     a8_fail_test=tid, refs_cache=self.ts_refs)
                        rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertFalse(rep['passed'], tid)
                        self.assertEqual(rep['tests'][tid]['status'], 'a8_violation', tid)
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'
                        _make_bundle(
                            ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                            overrides={tid: lambda _rep, r, ten, _t: {**ten, 'output': _corrupt_bf16_large(ten['output'])} if r == 1 else ten},
                            refs_cache=self.ts_refs,
                        )
                        rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertFalse(rep['passed'], tid)
                        self.assertEqual(rep['tests'][tid]['status'], 'value_mismatch', tid)
                        prep = ts_judge(ts_root, COMMIT_TS, clean_td, COMMIT_TD)
                        self.assertFalse(prep['passed'], tid)

            for test in self.td_batch['tests']:
                tid = test['id']
                with tempfile.TemporaryDirectory() as tmp:
                    td_root = Path(tmp) / 'td'
                    _make_bundle(
                        td_root, self.td_batch, COMMIT_TD, is_tilescale=False,
                        overrides={tid: lambda _rep, r, ten, _t: {**ten, 'output': _corrupt_bf16_large(ten['output'])} if r == 1 else ten},
                        refs_cache=self.td_refs,
                    )
                    prep = ts_judge(clean_ts, COMMIT_TS, td_root, COMMIT_TD)
                    self.assertFalse(prep['passed'], tid)
                    self.assertEqual(prep['triton_dist_tests'][tid]['status'], 'value_mismatch', tid)

    def test_judge_rejects_sentinel_untouched_every_row_and_both_sides(self):
        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_td = Path(shared_tmp) / 'td_clean'
            _make_bundle(clean_td, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            for test in self.ts_batch['tests']:
                tid = test['id']
                with tempfile.TemporaryDirectory() as tmp:
                    ts_root = Path(tmp) / 'ts'
                    _make_bundle(
                        ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                        overrides={tid: lambda _rep, r, ten, _t: {**ten, 'output': _inject_bf16_sentinel(ten['output'])} if r == 0 else ten},
                        refs_cache=self.ts_refs,
                    )
                    rep = ts_judge(ts_root, COMMIT_TS)
                    self.assertFalse(rep['passed'], tid)
                    self.assertEqual(rep['tests'][tid]['status'], 'sentinel_untouched', tid)

            with tempfile.TemporaryDirectory() as tmp:
                ts_root = Path(tmp) / 'ts'
                td_root = Path(tmp) / 'td'
                sentinel_ov = lambda _rep, _r, ten, _t: {**ten, 'output': _inject_bf16_sentinel(ten['output'])}
                _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                             overrides={'moe_reduce_ar/exact': sentinel_ov}, refs_cache=self.ts_refs)
                _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False,
                             overrides={'d5_moe_reduce_ar/exact': sentinel_ov}, refs_cache=self.td_refs)
                prep = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)
                self.assertFalse(prep['passed'])
                pair = prep['cross_frontend_pairs']['d5_moe_reduce_ar/exact__vs__moe_reduce_ar/exact']
                self.assertEqual(pair['status'], 'sentinel_untouched')
                self.assertFalse(pair['passed'])

    def test_judge_short_repeats_and_bundle_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(
                ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                refs_cache=self.ts_refs,
                repeat_count_override={'moe_reduce_ar/exact': 4},
            )
            with self.assertRaisesRegex(BundleError, 'wrong repeat count'):
                ts_judge(ts_root, COMMIT_TS)

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            (ts_root / 'DONE').unlink()
            with self.assertRaisesRegex(BundleError, 'DONE'):
                ts_judge(ts_root, COMMIT_TS)
            proc = subprocess.run(
                [sys.executable, '-B', str(HERE / 'judge.py'), str(ts_root), '--request-commit', COMMIT_TS],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn('BundleError', proc.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            with self.assertRaisesRegex(BundleError, 'request_commit'):
                ts_judge(ts_root, 'c' * 40)

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            meta_path = ts_root / 'moe_reduce_ar/exact/meta.json'
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            del meta['platform']
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            with self.assertRaisesRegex(BundleError, 'platform'):
                ts_judge(ts_root, COMMIT_TS)

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            tensor_files = list((ts_root / 'moe_reduce_ar/exact/out/rank0/output').glob('*.tensor'))
            self.assertTrue(tensor_files)
            raw = bytearray(tensor_files[0].read_bytes())
            raw[-1] ^= 0xFF
            tensor_files[0].write_bytes(bytes(raw))
            with self.assertRaisesRegex(BundleError, 'corrupt or missing tensor'):
                ts_judge(ts_root, COMMIT_TS)

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            (ts_root / 'TIMEOUT').touch()
            with self.assertRaisesRegex(BundleError, 'TIMEOUT'):
                ts_judge(ts_root, COMMIT_TS)

    def test_pair_row_unexpected_match_marks_pair_failed_and_invalid_negative_control(self):
        """Pins `_compare_pair_row`'s `unexpected_match` branch directly (Refs #2438, #2490)."""
        compare_pair_row = ts_judge.__globals__['_compare_pair_row']
        td_exact = next(t for t in self.td_batch['tests'] if t['id'] == 'd5_moe_reduce_ar/exact')
        ts_wrong = next(t for t in self.ts_batch['tests'] if t['id'] == 'moe_reduce_ar/negative_wrong_expert')
        ok_row = {'status': 'pass', 'classification': 'pass', 'passed': True, 'flaky': False}
        td_tensors = self.td_refs['d5_moe_reduce_ar/exact']
        pair_row = compare_pair_row(
            td_exact, ts_wrong, ok_row, ok_row, td_tensors, td_tensors, 'exact', 'expected_mismatch', 2,
        )
        self.assertEqual(pair_row['status'], 'unexpected_match')
        self.assertEqual(pair_row['classification'], 'invalid_negative_control')
        self.assertFalse(pair_row['passed'])

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(
                ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                overrides={
                    'moe_reduce_ar/negative_wrong_expert': lambda _rep, r, ten, _t: {
                        **ten, 'output': self.ts_refs['moe_reduce_ar/exact'][r]['output'],
                    },
                },
                refs_cache=self.ts_refs,
            )
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            prep = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertFalse(prep['passed'])
            pair = prep['cross_frontend_pairs']['d5_moe_reduce_ar/exact__vs__moe_reduce_ar/negative_wrong_expert']
            self.assertEqual(pair['status'], 'unexpected_match')
            self.assertEqual(pair['classification'], 'invalid_negative_control')
            self.assertFalse(pair['passed'])

    def test_ar_sources_checks_anchor_count_independently_of_sha256(self):
        """Pins `ar_sources()`'s `AR_PEER_WAIT_BLOCK` count == 1 guard even when SHA-256 matches (Refs #2438, #2490)."""
        ar_globals = ts_ar_sources.__globals__
        anchor = ar_globals['AR_PEER_WAIT_BLOCK']
        with tempfile.TemporaryDirectory() as tmp:
            for label, content in (
                ('zero_anchors', 'def kernel():\n    pass\n'),
                ('two_anchors', f'def kernel():\n{anchor}{anchor}'),
            ):
                fake_src = Path(tmp) / f'{label}.py'
                raw = content.encode('utf-8')
                fake_src.write_bytes(raw)
                digest = sha256(raw).hexdigest()
                with self.subTest(case=label), patch.dict(
                    ar_globals, AR_SOURCE_PATH=fake_src, AR_SOURCE_SHA256=digest
                ):
                    with self.assertRaisesRegex(ValueError, 'missing expected topk_done_flag wait anchor'):
                        ts_ar_sources()


if __name__ == '__main__':
    unittest.main()
