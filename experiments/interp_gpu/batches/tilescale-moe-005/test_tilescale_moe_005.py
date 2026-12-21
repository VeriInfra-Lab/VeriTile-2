"""CPU-only unit tests for `tilescale-moe-005`, #2508 port fixes, #2413 decorator-order proofs, and paired judging with `tilescale-moe-xfe-001` (Refs #197, #2481, #2508, K-M.18)."""
import ast
from contextlib import nullcontext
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
XFE_DIR = HERE.parent / 'tilescale-moe-xfe-001'
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import agree, dist, run
from interp import tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
ts_run = run.load_entry('harness.py::run', HERE)
ts_compile_error = ts_run.__globals__['TileScaleMoECompileError']
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_ref = run.load_entry('judge.py::reference_outputs', HERE)
ts_markdown = run.load_entry('judge.py::format_markdown', HERE)
CROSS_FRONTEND_PAIRS = run.load_entry('judge.py::CROSS_FRONTEND_PAIRS', HERE)

xfe_request = run.load_entry('harness.py::request', XFE_DIR)
xfe_run = run.load_entry('harness.py::run', XFE_DIR)
xfe_judge = run.load_entry('judge.py::judge', XFE_DIR)

D2_PATH = ROOT / 'bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py'
D3_PATH = ROOT / 'bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py'
D4_PATH = ROOT / 'bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py'
D5_PATH = ROOT / 'bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py'

COMMIT_TS = 'a' * 40
COMMIT_TD = 'b' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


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


def _corrupt_any_tensor(tensor, *, alt=False):
    if tensor.dtype == 'bf16':
        return _corrupt_bf16_alt(tensor) if alt else _corrupt_bf16_large(tensor)
    if tensor.dtype == 'int32':
        n = tensorfile.count(tensor.shape)
        vals = list(struct.unpack(f'<{n}i', tensor.data))
        vals[0] = vals[0] + (13 if alt else 7)
        return tensorfile.Tensor('int32', tensor.shape, struct.pack(f'<{n}i', *vals))
    raise AssertionError(f'unexpected dtype: {tensor.dtype}')


def _bf16_to_floats(tensor):
    n = tensorfile.count(tensor.shape)
    bits = struct.unpack(f'<{n}H', tensor.data)
    return [struct.unpack('<f', struct.pack('<I', (b & 0xFFFF) << 16))[0] for b in bits]


def _i32_to_ints(tensor):
    n = tensorfile.count(tensor.shape)
    return list(struct.unpack(f'<{n}i', tensor.data))


# ---------------------------------------------------------------------------
# Faithful CPU-side TileScale / Torch shim modeling TileScale 71e71457 rules:
# 1. Eager `T.Tensor` annotation resolution (`@T.prim_func`) and PEP 563 errors.
# 2. `@tilelang.jit` callable signature check (`inspect.signature`).
# 3. `T.atom_add` strict `uint32` target pointer check (`comm.py:122-126`,
#    `src/tl_templates/cuda/distributed/atomic.h:11-81`).
# 4. `WarpSpecializedRoleMarker_` `tirx.Bind` check inside `T.Pipelined` when
#    `TL_DISABLE_WARP_SPECIALIZED` is not `True` (`multi_version_buffer_rewriter.cc:144,221`).
# 5. Exact `.initialize(allocator)` and runtime argument shape/dtype checks.
# ---------------------------------------------------------------------------

def _check_tilescale_71e71457_compile_rules(prim_func, pass_configs, *, enforce_atom_add_u32=True):
    tree = ast.parse(textwrap.dedent(prim_func.source_text))
    param_dtypes = {pname: spec.dtype for pname, spec in prim_func.param_specs}

    if enforce_atom_add_u32:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == 'T.atom_add' and node.args:
                target = node.args[0]
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    buf_name = target.value.id
                    dtype = param_dtypes.get(buf_name)
                    if dtype is not None and dtype != 'uint32':
                        raise RuntimeError(
                            f'argument of type "{dtype} *" is incompatible with parameter of type '
                            f'"const uint32_t *" for T.atom_add({buf_name}[...])'
                        )

    ws_disabled = bool((pass_configs or {}).get('tl.disable_warp_specialized', False))
    if not ws_disabled:
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and ast.unparse(node.iter.func) == 'T.Pipelined':
                for sub in ast.walk(node):
                    if isinstance(sub, ast.For) and sub is not node:
                        for stmt in sub.body:
                            if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) for t in stmt.targets):
                                raise RuntimeError(
                                    'Check failed: (it != map_.end()) is false:  Cannot find role for stmt: tirx.Bind'
                                )


class _StubTensorSpec:
    def __init__(self, shape, dtype):
        if isinstance(shape, int):
            dims = (shape,)
        else:
            dims = tuple(int(d) for d in shape)
        if not dims or any(d <= 0 for d in dims):
            raise ValueError(f'invalid tensor shape {shape!r}')
        self.shape = dims
        self.dtype = str(dtype)

    def __repr__(self):
        return f'T.Tensor({self.shape!r}, {self.dtype!r})'


class _StubPrimFunc:
    """Non-callable PrimFunc representation matching `tvm.tir.PrimFunc`."""

    def __init__(self, fn, param_specs, source_text, had_string_annotations=False):
        self.name = fn.__name__
        self.param_specs = tuple(param_specs)
        self.source_text = source_text
        self.had_string_annotations = had_string_annotations

    def __repr__(self):
        return f'<_StubPrimFunc {self.name}>'


class _StubCompiledKernel:
    def __init__(self, prim_func, pass_configs=None, *, enforce_atom_add_u32=True):
        if not isinstance(prim_func, _StubPrimFunc):
            raise TypeError(f'expected _StubPrimFunc, got {type(prim_func).__name__}')
        _check_tilescale_71e71457_compile_rules(
            prim_func, pass_configs, enforce_atom_add_u32=enforce_atom_add_u32
        )
        self.prim_func = prim_func
        self.pass_configs = dict(pass_configs) if pass_configs else {}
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


def _build_faithful_tilescale_and_torch_shims(*, resolve_str_with_nonlocals=True, enforce_atom_add_u32=True):
    compiled = []
    allocators = []

    tilelang_mod = ModuleType('tilelang')
    jit_mod = ModuleType('tilelang.jit')
    lang_mod = ModuleType('tilelang.language')

    class _PassConfigKey:
        TL_DISABLE_WARP_SPECIALIZED = 'tl.disable_warp_specialized'
        TL_ENABLE_FAST_MATH = 'tl.enable_fast_math'

    def _compile(prim_func, compile_once=False, compile_group=None, pass_configs=None):
        kernel = _StubCompiledKernel(
            prim_func, pass_configs=pass_configs, enforce_atom_add_u32=enforce_atom_add_u32
        )
        compiled.append(kernel)
        return kernel

    class _StubJITImpl:
        def __init__(self, func, pass_configs=None):
            self.sig = inspect.signature(func)
            self.func = func
            self.pass_configs = pass_configs

        def __call__(self, *args, **kwargs):
            bound = self.sig.bind(*args, **kwargs)
            bound.apply_defaults()
            prim_func = self.func(*bound.args, **bound.kwargs)
            if not isinstance(prim_func, _StubPrimFunc):
                raise TypeError(f'JIT factory {self.func.__name__} did not return PrimFunc')
            return _compile(prim_func, pass_configs=self.pass_configs)

    def _jit(*args, **kwargs):
        if len(args) == 1 and not kwargs:
            return _StubJITImpl(args[0])
        pass_configs = kwargs.get('pass_configs')
        return lambda func: _StubJITImpl(func, pass_configs=pass_configs)

    def _prim_func(fn):
        sig = inspect.signature(fn)
        cv = inspect.getclosurevars(fn)
        param_specs = []
        had_str = False
        for pname in sig.parameters:
            if pname not in fn.__annotations__:
                raise ValueError(f'{fn.__name__} parameter {pname!r} missing annotation')
            ann = fn.__annotations__[pname]
            if isinstance(ann, str):
                had_str = True
                if resolve_str_with_nonlocals:
                    ann = eval(ann, fn.__globals__, cv.nonlocals)
                else:
                    ann = eval(ann, fn.__globals__)
            if not isinstance(ann, _StubTensorSpec):
                raise TypeError(f'{fn.__name__} parameter {pname!r} annotation is not T.Tensor: {ann!r}')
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

    tilelang_mod.PassConfigKey = _PassConfigKey
    tilelang_mod.jit = _jit
    tilelang_mod.compile = _compile
    tilelang_mod.language = lang_mod
    tilelang_mod.get_allocator = _get_allocator
    tilelang_mod.tensor = lambda shape, dtype, allocator=None: _FakeTensor(shape, dtype, device='cuda:0')
    jit_mod.jit = _jit

    torch_mod = ModuleType('torch')
    torch_mod.bfloat16 = 'bfloat16'
    torch_mod.int32 = 'int32'
    torch_mod.uint32 = 'uint32'
    torch_mod.float32 = 'float32'
    torch_mod.int8 = 'int8'
    torch_mod.zeros = lambda shape, dtype='int32', device='cuda': _FakeTensor(shape, dtype, device=device)
    torch_mod.empty = lambda shape, dtype='bfloat16', device='cuda': _FakeTensor(shape, dtype, device=device)
    torch_mod.zeros_like = lambda t: _FakeTensor(t.shape, t.dtype, device=t.device)

    def _torch_tensor(data, dtype='int32', device='cuda'):
        shape = []
        cur = data
        while isinstance(cur, (list, tuple)):
            shape.append(len(cur))
            cur = cur[0] if cur else None
        return _FakeTensor(tuple(shape), dtype, device=device)

    torch_mod.tensor = _torch_tensor
    cuda_ns = SimpleNamespace(
        synchronize=lambda: None,
        current_stream=lambda: _FakeStream(),
        Stream=lambda priority=0: _FakeStream(priority=priority),
        stream=lambda _s: nullcontext(),
    )
    torch_mod.cuda = cuda_ns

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


def _load_py_text_with_shims(tmp_dir, filename, source_text, mod_name, sys_mods):
    path = Path(tmp_dir) / filename
    path.write_text(source_text, encoding='utf-8')
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**sys_mods, mod_name: module}):
        spec.loader.exec_module(module)
    return module


def _fake_io_for_test(test):
    dtype_map = {'bf16': 'bfloat16', 'int8': 'int8', 'int32': 'int32', 'fp32': 'float32'}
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
        is_det_neg = variant in ('wrong_slot', 'wrong_expert', 'wrong_splits')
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
        meta = {
            'runs': [], 'distinct': {}, 'platform': plat,
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(test['repeats']):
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
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                rec = dist.one_run(test, work, 0)
                meta['runs'].append(rec)
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class TileScaleMoE005Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts_batch = ts_request()
        cls.td_batch = xfe_request()
        cls.ts_refs = {
            t['id']: ts_ref(t, use_mutated=t['launch'].get('variant') in ('wrong_expert', 'wrong_splits'))
            for t in cls.ts_batch['tests']
        }
        cls.td_refs = {
            t['id']: ts_ref(t, use_mutated=False)
            for t in cls.td_batch['tests']
        }

    def test_schema_gpurun_validation_and_input_hashes(self):
        loaded_ts = run.load_batch(HERE)
        self.assertEqual(loaded_ts, self.ts_batch)
        self.assertEqual(loaded_ts['batch_id'], 'tilescale-moe-005')
        self.assertEqual(loaded_ts['supersedes'], 'tilescale-moe-004')
        dist.check_request(loaded_ts)
        self.assertEqual(loaded_ts['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})
        self.assertEqual(len(loaded_ts['tests']), 7)
        self.assertEqual(
            [t['id'] for t in loaded_ts['tests']],
            [
                'moe_reduce_rs/exact',
                'moe_reduce_rs/normal',
                'moe_reduce_rs/negative_wrong_expert',
                'moe_reduce_rs/negative_drop_peer_wait',
                'all_to_all_vdev_2d_offset/exact_flat',
                'all_to_all_vdev_2d_offset/aligned4_normal',
                'all_to_all_vdev_2d_offset/negative_wrong_splits',
            ],
        )

        loaded_td = run.load_batch(XFE_DIR)
        self.assertEqual(loaded_td, self.td_batch)
        dist.check_request(loaded_td)
        self.assertEqual(len(loaded_td['tests']), 6)

        for test in loaded_ts['tests']:
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertTrue(checks)
                self.assertTrue(all(v['match'] for v in checks.values()), test['id'])

        bad_agree = {
            'protocol': 1, 'batch_id': 'bad-agree', 'mode': 'agree',
            'tests': [{
                'id': 'bad', 'frontend': 'tilescale',
                'pair': {'original': 'a.py::run', 'candidate': 'b.py::run'},
                'inputs': [], 'outputs': [{'name': 'y', 'dtype': 'bf16', 'shape': [4]}],
                'ranks': 2, 'launcher': 'tilescale',
            }],
        }
        with self.assertRaises(ValueError):
            agree.check_request(bad_agree)

    def test_harness_has_no_source_adapters(self):
        self.assertNotIn('_adapt_vdev_source', ts_run.__globals__)
        self.assertNotIn('_adapt_rs_source', ts_run.__globals__)
        harness_text = (HERE / 'harness.py').read_text(encoding='utf-8')
        self.assertNotIn('_adapt_vdev_source', harness_text)
        self.assertNotIn('_adapt_rs_source', harness_text)

    def test_byte_identical_input_and_output_alignment(self):
        td_by_id = {t['id']: t for t in self.td_batch['tests']}
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        self.assertEqual(len(CROSS_FRONTEND_PAIRS), 6)

        for td_id, ts_id, _mode, _rel in CROSS_FRONTEND_PAIRS:
            td_test = td_by_id[td_id]
            ts_test = ts_by_id[ts_id]
            self.assertEqual(td_test['inputs'], ts_test['inputs'], f'input drift: {td_id} vs {ts_id}')
            td_outs = {s['name']: s for s in td_test['outputs'] if s['name'] != 'topology'}
            ts_outs = {s['name']: s for s in ts_test['outputs'] if s['name'] != 'topology'}
            self.assertEqual(td_outs, ts_outs, f'output spec drift: {td_id} vs {ts_id}')

        for neg_id in (
            'moe_reduce_rs/negative_wrong_expert',
            'all_to_all_vdev_2d_offset/negative_wrong_splits',
        ):
            t = ts_by_id[neg_id]
            pos = ts_ref(t, use_mutated=False)
            mut = ts_ref(t, use_mutated=True)
            for r in range(2):
                self.assertNotEqual(
                    {k: v.data for k, v in pos[r].items()},
                    {k: v.data for k, v in mut[r].items()},
                    f'{neg_id} rank {r} must differ from positive reference',
                )

    def test_cpu_kernel_construction_all_7_tests_without_adapters(self):
        """Drive `tilescale-moe-005/harness.py::run` on CPU across all 7 D2/D4 tests and both ranks with zero source adapters."""
        for test in self.ts_batch['tests']:
            tid = test['id']
            kernel_name = test['launch']['kernel']
            variant = test['launch']['variant']
            for rank in (0, 1):
                sys_mods, rt_tuple, compiled, allocators = _build_faithful_tilescale_and_torch_shims()
                ins, outs = _fake_io_for_test(test)
                with patch.dict(os.environ, {'LOCAL_RANK': str(rank), 'LOCAL_WORLD_SIZE': '2'}), \
                        patch.dict(sys.modules, sys_mods), \
                        patch.dict(ts_run.__globals__, runtime=lambda rt=rt_tuple: rt):
                    ts_run(rank, 2, ins, outs, test['launch'])

                self.assertEqual(len(allocators), 1, (tid, rank))
                self.assertTrue(allocators[0].closed, (tid, rank))
                expected_kernel_count = 1 if kernel_name == 'all_to_all_vdev_2d_offset' else 2
                self.assertEqual(len(compiled), expected_kernel_count, (tid, rank))
                for k in compiled:
                    self.assertTrue(k.initialized, (tid, rank, k.prim_func.name))
                    self.assertFalse(k.prim_func.had_string_annotations, (tid, rank, k.prim_func.name))
                    expected_calls = test['launch'].get('rounds', 1) if kernel_name == 'moe_reduce_rs' else 1
                    self.assertEqual(len(k.calls), expected_calls, (tid, rank, k.prim_func.name))
                    self.assertEqual(
                        k.pass_configs,
                        {'tl.disable_warp_specialized': True},
                        (tid, variant, k.prim_func.name),
                    )

                if kernel_name == 'moe_reduce_rs':
                    prod_specs = dict(compiled[0].prim_func.param_specs)
                    self.assertEqual(prod_specs['gemm_counter'].dtype, 'uint32', (tid, rank))
                    self.assertEqual(compiled[0].calls[0][5][1], 'uint32', (tid, rank))
                    if tid == 'moe_reduce_rs/negative_drop_peer_wait':
                        cons_src = compiled[1].prim_func.source_text
                        self.assertNotIn('symm_ready[rank, src_rank]', cons_src)
                else:
                    vdev_specs = dict(compiled[0].prim_func.param_specs)
                    self.assertEqual(vdev_specs['grid_barrier'].dtype, 'uint32', (tid, rank))
                    self.assertEqual(compiled[0].calls[0][7][1], 'uint32', (tid, rank))

    def test_2508_compile_error_fixes_and_regression_proofs(self):
        """Prove #2508 fixes pass strict TileScale 71e71457 rules and reverting any fix fails with the exact error."""
        d2_src = D2_PATH.read_text(encoding='utf-8')
        d4_src = D4_PATH.read_text(encoding='utf-8')

        # 1. Fixed D4 producer compiles even without TL_DISABLE_WARP_SPECIALIZED (inlined gather_index + uint32 gemm_counter).
        sys_mods, (tl_mod, _h, _t), compiled, _a = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods):
            mod_d4 = _load_py_text_with_shims(tmp, D4_PATH.name, d4_src, 'fixed_2508_d4', sys_mods)
            pf_prod = mod_d4.moe_gather_rs_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            tl_mod.compile(pf_prod, compile_once=True)
            self.assertEqual(len(compiled), 1)
            self.assertEqual(dict(pf_prod.param_specs)['gemm_counter'].dtype, 'uint32')

        # 2. Reverting D2 grid_barrier back to int32 fails with the exact #2481 nvcc type error.
        reverted_d2_i32 = d2_src.replace(
            'grid_barrier: T.Tensor((2,), "uint32"),',
            'grid_barrier: T.Tensor((2,), "int32"),',
            1,
        )
        self.assertNotEqual(reverted_d2_i32, d2_src)
        sys_mods_d2, _rt, _c, _a = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_d2):
            mod_d2_old = _load_py_text_with_shims(tmp, D2_PATH.name, reverted_d2_i32, 'reverted_2508_d2', sys_mods_d2)
            with self.assertRaisesRegex(RuntimeError, 'incompatible with parameter of type "const uint32_t'):
                mod_d2_old.all_to_all_vdev_2d_offset_kernel(
                    world_size=2, num_experts_per_rank=2, token_stride=64, max_tokens=16,
                )

        # 3. Reverting D4 gemm_counter back to int32 fails with the same T.atom_add uint32 type error.
        reverted_d4_i32 = d4_src.replace(
            'gemm_counter: T.Tensor((N_CHUNKS,), "uint32"),',
            'gemm_counter: T.Tensor((N_CHUNKS,), "int32"),',
            1,
        )
        self.assertNotEqual(reverted_d4_i32, d4_src)
        sys_mods_d4_i32, (tl_i32, _h, _t), _c, _a = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_d4_i32):
            mod_d4_old = _load_py_text_with_shims(tmp, D4_PATH.name, reverted_d4_i32, 'reverted_2508_d4_i32', sys_mods_d4_i32)
            pf_old = mod_d4_old.moe_gather_rs_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(RuntimeError, 'incompatible with parameter of type "const uint32_t'):
                tl_i32.compile(pf_old, compile_once=True)

        # 4. Restoring `row_idx = gather_index[...]` inside T.Pipelined without TL_DISABLE_WARP_SPECIALIZED
        #    reproduces the exact #2481 `Cannot find role for stmt: tirx.Bind` crash.
        reverted_d4_bind = d4_src.replace(
            '                    # Inline gather_index (avoid tirx.Bind inside T.Pipelined under 71e7145 WS/MVB).\n'
            '                    A_shared[i, k] = A[gather_index[pid_m * BLOCK_M + i], ko * BLOCK_K + k]',
            '                    row_idx = gather_index[pid_m * BLOCK_M + i]\n'
            '                    A_shared[i, k] = A[row_idx, ko * BLOCK_K + k]',
            1,
        )
        self.assertNotEqual(reverted_d4_bind, d4_src)
        sys_mods_d4_bind, (tl_bind, _h, _t), _c, _a = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_d4_bind):
            mod_d4_bind = _load_py_text_with_shims(tmp, D4_PATH.name, reverted_d4_bind, 'reverted_2508_d4_bind', sys_mods_d4_bind)
            pf_bind = mod_d4_bind.moe_gather_rs_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(RuntimeError, 'Cannot find role for stmt: tirx.Bind'):
                tl_bind.compile(pf_bind, compile_once=True)

    def test_all_four_fixed_ports_decorator_order_and_old_order_failure_proofs(self):
        """Preserve #2413 coverage: all 4 TileScale MoE ports build cleanly and old decorator/PEP 563 forms fail."""
        d2_src = D2_PATH.read_text(encoding='utf-8')
        d3_src = D3_PATH.read_text(encoding='utf-8')
        d4_src = D4_PATH.read_text(encoding='utf-8')
        d5_src = D5_PATH.read_text(encoding='utf-8')

        for resolve_nonlocals in (True, False):
            # D5 (`moe_reduce_ar.py`) is outside #2508 scope, so check decorator/annotation loading across all 4 ports.
            sys_mods, (tl_mod, _host, _topo), compiled, _allocs = _build_faithful_tilescale_and_torch_shims(
                resolve_str_with_nonlocals=resolve_nonlocals, enforce_atom_add_u32=False,
            )
            with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods):
                mod_d2 = _load_py_text_with_shims(tmp, D2_PATH.name, d2_src, 'fixed_port_d2', sys_mods)
                k_d2 = mod_d2.all_to_all_vdev_2d_offset_kernel(
                    world_size=2, num_experts_per_rank=2, token_stride=64, max_tokens=16,
                )
                self.assertIsInstance(k_d2, _StubCompiledKernel)
                self.assertFalse(k_d2.prim_func.had_string_annotations)
                self.assertEqual(len(k_d2.prim_func.param_specs), 10)
                self.assertEqual(k_d2.pass_configs, {'tl.disable_warp_specialized': True})

                mod_d3 = _load_py_text_with_shims(tmp, D3_PATH.name, d3_src, 'fixed_port_d3', sys_mods)
                self.assertTrue(callable(mod_d3.local_prefix_scan))
                self.assertTrue(callable(mod_d3.local_row_copy))
                k_d3 = mod_d3.all_to_all_vdev_2d_offset_inter_node(
                    WORLD_SIZE=4, LOCAL_WORLD_SIZE=2, MAX_NUM_TOKEN=3, TOKEN_LEN_ELEM=2,
                )
                self.assertIsInstance(k_d3, _StubCompiledKernel)
                self.assertFalse(k_d3.prim_func.had_string_annotations)
                self.assertEqual(len(k_d3.prim_func.param_specs), 17)
                self.assertEqual(k_d3.pass_configs, {'tl.enable_fast_math': False})

                mod_d4 = _load_py_text_with_shims(tmp, D4_PATH.name, d4_src, 'fixed_port_d4', sys_mods)
                pf_d4_prod = mod_d4.moe_gather_rs_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
                pf_d4_cons = mod_d4.reduce_topk_reduce_scatter_a2a_kernel(
                    ntokens=512, N=128, WORLD_SIZE=2, N_CHUNKS=1, TOPK=2, BLOCK_M=1, BLOCK_N=128,
                )
                self.assertIsInstance(pf_d4_prod, _StubPrimFunc)
                self.assertIsInstance(pf_d4_cons, _StubPrimFunc)
                self.assertFalse(pf_d4_prod.had_string_annotations)
                self.assertFalse(pf_d4_cons.had_string_annotations)
                self.assertEqual(len(pf_d4_prod.param_specs), 7)
                self.assertEqual(len(pf_d4_cons.param_specs), 5)
                tl_mod.compile(pf_d4_prod, compile_once=True)
                tl_mod.compile(pf_d4_cons, compile_once=True)

                mod_d5 = _load_py_text_with_shims(tmp, D5_PATH.name, d5_src, 'fixed_port_d5', sys_mods)
                pf_d5_prod = mod_d5.moe_gather_ar_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
                pf_d5_cons = mod_d5.reduce_topk_allreduce_kernel(
                    ntokens=512, N=128, WORLD_SIZE=2, N_CHUNKS=1, TOPK=2, BLOCK_M=1, BLOCK_N=128,
                )
                self.assertIsInstance(pf_d5_prod, _StubPrimFunc)
                self.assertIsInstance(pf_d5_cons, _StubPrimFunc)
                self.assertFalse(pf_d5_prod.had_string_annotations)
                self.assertFalse(pf_d5_cons.had_string_annotations)
                self.assertEqual(len(pf_d5_prod.param_specs), 7)
                self.assertEqual(len(pf_d5_cons.param_specs), 5)
                tl_mod.compile(pf_d5_prod, compile_once=True, pass_configs={'tl.disable_warp_specialized': True})
                tl_mod.compile(pf_d5_cons, compile_once=True)

            self.assertEqual(len(compiled), 6)

        future_comment = '# Eager annotations required for TileScale @T.prim_func T.Tensor parameter resolution (no PEP 563).'
        jit_comment = '    # Return PrimFunc directly for tilelang.compile (inner @tilelang.jit rejects PrimFunc).'

        self.assertEqual(d2_src.count(future_comment), 1)
        reverted_d2 = d2_src.replace(future_comment, 'from __future__ import annotations', 1)
        sys_mods_c, _rt, _comp, _alloc = _build_faithful_tilescale_and_torch_shims(resolve_str_with_nonlocals=True)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_c):
            mod_d2_old = _load_py_text_with_shims(tmp, D2_PATH.name, reverted_d2, 'reverted_port_d2', sys_mods_c)
            with self.assertRaisesRegex(NameError, "name 'max_tokens' is not defined"):
                mod_d2_old.all_to_all_vdev_2d_offset_kernel(
                    world_size=2, num_experts_per_rank=2, token_stride=64, max_tokens=16,
                )

        self.assertEqual(d3_src.count(future_comment), 1)
        reverted_d3 = d3_src.replace(future_comment, 'from __future__ import annotations', 1)
        sys_mods_g, _rt, _comp, _alloc = _build_faithful_tilescale_and_torch_shims(resolve_str_with_nonlocals=False)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_g):
            mod_d3_old = _load_py_text_with_shims(tmp, D3_PATH.name, reverted_d3, 'reverted_port_d3', sys_mods_g)
            with self.assertRaisesRegex(NameError, "name 'WORLD_SIZE' is not defined"):
                mod_d3_old.all_to_all_vdev_2d_offset_inter_node(
                    WORLD_SIZE=4, LOCAL_WORLD_SIZE=2, MAX_NUM_TOKEN=3, TOKEN_LEN_ELEM=2,
                )

        self.assertEqual(d4_src.count(jit_comment), 2)
        reverted_d4 = d4_src.replace(jit_comment, '    @tilelang.jit')
        sys_mods_d4, _rt, _comp, _alloc = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_d4):
            mod_d4_old = _load_py_text_with_shims(tmp, D4_PATH.name, reverted_d4, 'reverted_port_d4', sys_mods_d4)
            with self.assertRaisesRegex(TypeError, 'is not a callable object'):
                mod_d4_old.moe_gather_rs_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(TypeError, 'is not a callable object'):
                mod_d4_old.reduce_topk_reduce_scatter_a2a_kernel(
                    ntokens=512, N=128, WORLD_SIZE=2, N_CHUNKS=1, TOPK=2, BLOCK_M=1, BLOCK_N=128,
                )

        self.assertEqual(d5_src.count(jit_comment), 2)
        reverted_d5 = d5_src.replace(jit_comment, '    @tilelang.jit')
        sys_mods_d5, _rt, _comp, _alloc = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sys_mods_d5):
            mod_d5_old = _load_py_text_with_shims(tmp, D5_PATH.name, reverted_d5, 'reverted_port_d5', sys_mods_d5)
            with self.assertRaisesRegex(TypeError, 'is not a callable object'):
                mod_d5_old.moe_gather_ar_grouped_gemm_kernel(1024, 128, 64, 4, 1, 64, 64, 32)
            with self.assertRaisesRegex(TypeError, 'is not a callable object'):
                mod_d5_old.reduce_topk_allreduce_kernel(
                    ntokens=512, N=128, WORLD_SIZE=2, N_CHUNKS=1, TOPK=2, BLOCK_M=1, BLOCK_N=128,
                )

    def test_tilescale_harness_tamper_rejection(self):
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        sys_mods, _rt, _compiled, _allocs = _build_faithful_tilescale_and_torch_shims()
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.py'
            bad.write_text('# tampered\n')
            test = ts_by_id['moe_reduce_rs/exact']
            ins, outs = _fake_io_for_test(test)
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, sys_mods), \
                    patch.object(
                        ts_run.__globals__['importlib'],
                        'import_module',
                        side_effect=lambda name: SimpleNamespace(__name__=name, __file__=str(bad)),
                    ):
                with self.assertRaisesRegex(ValueError, 'does not match TileScale'):
                    ts_run(0, 2, ins, outs, test['launch'])

    def test_triton_dist_harness_mock_execution_and_tamper_rejection(self):
        td_by_id = {t['id']: t for t in self.td_batch['tests']}
        torch_mod = MagicMock()
        td_utils, td_common, td_moe_utils = MagicMock(), MagicMock(), MagicMock()
        td_utils.initialize_distributed.return_value = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
        td_utils.has_fullmesh_nvlink.return_value = True
        mod_map = {
            'triton_dist.utils': td_utils,
            'triton_dist.kernels.nvidia.common_ops': td_common,
            'triton_dist.kernels.nvidia.moe_utils': td_moe_utils,
        }
        fake_kernel_mod = MagicMock()
        cases = (
            (
                'd1_all_to_all_single_2d/exact',
                {'tokens': MagicMock(shape=(2, 8, 128))},
                {'output': MagicMock(shape=(16, 128), device='cuda:0'), 'topology': MagicMock(shape=(4,), device='cuda:0')},
            ),
            (
                'd4_moe_reduce_rs/exact',
                {'x_logical': MagicMock(shape=(2, 8, 2, 64)), 'w_logical': MagicMock(shape=(2, 4, 64, 8))},
                {'output': MagicMock(shape=(256, 128), device='cuda:0'), 'topology': MagicMock(shape=(4,), device='cuda:0')},
            ),
            (
                'd2_all_to_all_vdev_2d_offset/exact_flat',
                {'send_data': MagicMock(shape=(2, 4, 64))},
                {
                    'recv_data': MagicMock(shape=(16, 64), device='cuda:0'),
                    'local_split_offset': MagicMock(shape=(4,)),
                    'out_splits': MagicMock(shape=(4,)),
                    'topology': MagicMock(shape=(4,), device='cuda:0'),
                },
            ),
        )
        for tid, ins, outs in cases:
            test = td_by_id[tid]
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod}), \
                    patch.object(xfe_run.__globals__['importlib'], 'import_module', side_effect=mod_map.__getitem__), \
                    patch.dict(
                        xfe_run.__globals__,
                        verify_pinned_module=lambda *a: None,
                        load_pinned_module=lambda *a: fake_kernel_mod,
                    ):
                xfe_run(0, 2, ins, outs, test['launch'])
            td_utils.finalize_distributed.assert_called()

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.py'
            bad.write_text('# tampered\n')
            tampered = ModuleType('triton_dist.utils')
            tampered.__file__ = str(bad)
            tampered.initialize_distributed = MagicMock()
            test = td_by_id['d4_moe_reduce_rs/exact']
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod}), \
                    patch.object(xfe_run.__globals__['importlib'], 'import_module', return_value=tampered):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    xfe_run(
                        0, 2,
                        {'x_logical': MagicMock(shape=(2, 8, 2, 64)), 'w_logical': MagicMock(shape=(2, 4, 64, 8))},
                        {'output': MagicMock(shape=(256, 128), device='cuda:0'), 'topology': MagicMock(shape=(4,), device='cuda:0')},
                        test['launch'],
                    )
            tampered.initialize_distributed.assert_not_called()

    def test_judge_standalone_paired_cli_and_markdown_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            ts_report = ts_judge(ts_root, COMMIT_TS)
            self.assertTrue(ts_report['passed'])
            self.assertEqual(ts_report['tests']['moe_reduce_rs/exact']['status'], 'pass')
            self.assertEqual(ts_report['tests']['moe_reduce_rs/negative_wrong_expert']['status'], 'expected_mismatch')
            self.assertEqual(ts_report['tests']['moe_reduce_rs/negative_drop_peer_wait']['status'], 'no_trigger')
            self.assertEqual(ts_report['tests']['all_to_all_vdev_2d_offset/exact_flat']['status'], 'pass')
            self.assertEqual(ts_report['tests']['all_to_all_vdev_2d_offset/negative_wrong_splits']['status'], 'expected_mismatch')

            cli = [
                sys.executable, '-B', str(HERE / 'judge.py'), str(ts_root),
                '--request-commit', COMMIT_TS,
                '--triton-dist-bundle', str(td_root),
                '--triton-dist-request-commit', COMMIT_TD,
            ]
            paired_report = json.loads(subprocess.check_output(cli, text=True))
            self.assertTrue(paired_report['passed'])
            self.assertEqual(paired_report['triton_dist_batch_id'], 'tilescale-moe-xfe-001')
            pairs = paired_report['cross_frontend_pairs']
            for td_id, ts_id, _mode, rel in CROSS_FRONTEND_PAIRS:
                key = f'{td_id}__vs__{ts_id}'
                self.assertTrue(pairs[key]['passed'], key)
                expected_status = 'agree' if rel == 'agree' else 'expected_mismatch'
                self.assertEqual(pairs[key]['status'], expected_status, key)

            md = ts_markdown(paired_report)
            self.assertIn('Overall verdict:** `PASS`', md)
            self.assertIn('tilescale-moe-005` vs `tilescale-moe-xfe-001', md)
            self.assertIn('d4_moe_reduce_rs/normal', md)
            self.assertIn('d2_all_to_all_vdev_2d_offset/exact_flat', md)
            self.assertIn('expected_mismatch', md)

    def test_judge_rejects_unstable_flaky_mutants(self):
        """An unstable (repeat-varying) mutant must NEVER count as killed (`expected_mismatch`) or `agree`."""
        pair_by_ts = {ts_id: f'{td_id}__vs__{ts_id}' for td_id, ts_id, _m, _r in CROSS_FRONTEND_PAIRS}
        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_td_root = Path(shared_tmp) / 'td_clean'
            _make_bundle(clean_td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            for tid, out_name in (
                ('moe_reduce_rs/negative_wrong_expert', 'output'),
                ('all_to_all_vdev_2d_offset/negative_wrong_splits', 'recv_data'),
            ):
                with tempfile.TemporaryDirectory() as tmp:
                    ts_root = Path(tmp) / 'ts'

                    def flaky_1_of_10(rep, r, tensors, _t, name=out_name):
                        if rep == 4 and r == 0:
                            tensors[name] = _corrupt_any_tensor(tensors[name])
                        return tensors

                    _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                 overrides={tid: flaky_1_of_10}, refs_cache=self.ts_refs)
                    ts_rep = ts_judge(ts_root, COMMIT_TS)
                    self.assertFalse(ts_rep['passed'], tid)
                    self.assertTrue(ts_rep['tests'][tid]['flaky'], tid)
                    self.assertEqual(ts_rep['tests'][tid]['status'], 'flaky_mismatch', tid)
                    self.assertEqual(ts_rep['tests'][tid]['classification'], 'flaky', tid)
                    self.assertFalse(ts_rep['tests'][tid]['passed'], tid)

                    pair_rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                    self.assertFalse(pair_rep['passed'], tid)
                    pair = pair_rep['cross_frontend_pairs'][pair_by_ts[tid]]
                    self.assertFalse(pair['passed'], tid)
                    self.assertEqual(pair['status'], 'flaky_mismatch', tid)
                    self.assertEqual(pair['classification'], 'flaky', tid)

                with tempfile.TemporaryDirectory() as tmp:
                    ts_root = Path(tmp) / 'ts'

                    def flaky_two_wrong(rep, r, tensors, _t, name=out_name):
                        if r == 1:
                            tensors[name] = _corrupt_any_tensor(tensors[name], alt=(rep % 2 == 1))
                        return tensors

                    _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                 overrides={tid: flaky_two_wrong}, refs_cache=self.ts_refs)
                    ts_rep = ts_judge(ts_root, COMMIT_TS)
                    self.assertFalse(ts_rep['passed'], tid)
                    self.assertEqual(ts_rep['tests'][tid]['status'], 'flaky_mismatch', tid)
                    self.assertEqual(ts_rep['tests'][tid]['classification'], 'flaky', tid)
                    pair_rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                    self.assertFalse(pair_rep['passed'], tid)
                    pair = pair_rep['cross_frontend_pairs'][pair_by_ts[tid]]
                    self.assertEqual(pair['status'], 'flaky_mismatch', tid)
                    self.assertEqual(pair['classification'], 'flaky', tid)

    def test_judge_bf16_ulp_tolerance_within_and_outside_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'

            def bump_2ulp(_rep, r, tensors, _test):
                if r == 0:
                    tensors['output'] = _bump_bf16_ulp(tensors['output'], 2)
                return tensors

            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                         overrides={'moe_reduce_rs/normal': bump_2ulp}, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            report = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD, max_bf16_ulp=2)
            self.assertTrue(report['passed'])
            pair = report['cross_frontend_pairs']['d4_moe_reduce_rs/normal__vs__moe_reduce_rs/normal']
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
                         overrides={'moe_reduce_rs/normal': bump_3ulp}, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            report = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD, max_bf16_ulp=2)
            self.assertFalse(report['passed'])
            pair = report['cross_frontend_pairs']['d4_moe_reduce_rs/normal__vs__moe_reduce_rs/normal']
            self.assertEqual(pair['status'], 'tolerance_mismatch')
            self.assertEqual(pair['classification'], 'tolerance')
            self.assertEqual(pair['max_ulp'], 3)
            self.assertFalse(pair['passed'])

    def test_judge_a8_native_atomic_violation_fails_even_with_matching_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                         a8_fail_test='moe_reduce_rs/exact', refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            report = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertFalse(report['passed'])
            row = report['tests']['moe_reduce_rs/exact']
            self.assertEqual(row['status'], 'a8_violation')
            self.assertEqual(row['classification'], 'a8_violation')
            self.assertTrue(any('0->1' in msg for msg in row['a8_failures']))

    def test_reference_matches_lean_witnesses(self):
        """Tie pure-Python `reference_outputs` for all 3 MoE kernels to concrete Lean witnesses."""
        gen_mod = ts_ref.__globals__['gen_inputs']

        # 1. `all_to_all_single_2d` (retained for XFE parity)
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
        self.assertEqual(_bf16_to_floats(a2a_out[0]['output']), [11.0, 13.0, 31.0, 37.0, 41.0, 43.0, 47.0, 53.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(_bf16_to_floats(a2a_out[1]['output']), [17.0, 19.0, 23.0, 29.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # 2. `moe_reduce_rs`
        rs_x = tensorfile.Tensor('int8', (2, 2, 2, 2), struct.pack('<16b', 1, 2, 3, 5, 2, 4, 5, 6, 7, 11, 2, 1, 6, 8, 4, 3))
        rs_w = tensorfile.Tensor('int8', (2, 4, 2, 2), struct.pack('<32b', *([1, 0, 0, 1] * 8)))
        rs_test = {
            'ranks': 2,
            'launch': {
                'kernel': 'moe_reduce_rs', 'variant': 'control',
                'ntokens_logical': 2, 'tok_repeat': 1, 'topk': 2, 'num_experts': 4,
                'K': 2, 'N_logical': 2, 'col_repeat': 1, 'input_cast': 'bf16', 'input_scale': 1.0,
            },
            'inputs': [
                {'name': 'x_logical', 'dtype': 'int8', 'shape': [2, 2, 2, 2], 'gen': {}},
                {'name': 'w_logical', 'dtype': 'int8', 'shape': [2, 4, 2, 2], 'gen': {}},
            ],
        }
        with patch.object(gen_mod, 'generate', side_effect=[rs_x, rs_w]):
            rs_out = ts_ref(rs_test)
        self.assertEqual(_bf16_to_floats(rs_out[0]['output']), [13.0, 19.0])
        self.assertEqual(_bf16_to_floats(rs_out[1]['output']), [17.0, 21.0])

        # 3a. `all_to_all_vdev_2d_offset` (`major_align = 1`)
        vdev_send = tensorfile.Tensor(
            'int8', (2, 4, 2),
            struct.pack('<16b', 11, 12, 21, 22, 23, 24, 31, 32, 51, 52, 53, 54, 61, 62, 71, 72),
        )
        vdev_flat_test = {
            'ranks': 2,
            'launch': {
                'kernel': 'all_to_all_vdev_2d_offset', 'variant': 'control',
                'num_experts_per_rank': 2, 'token_stride': 2, 'max_tokens': 6,
                'major_align': 1, 'in_splits': [[1, 2, 0, 1], [2, 0, 1, 1]], 'input_cast': 'bf16',
            },
            'inputs': [{'name': 'send_data', 'dtype': 'int8', 'shape': [2, 4, 2], 'gen': {}}],
        }
        with patch.object(gen_mod, 'generate', return_value=vdev_send):
            vdev_flat = ts_ref(vdev_flat_test)
        self.assertEqual(_i32_to_ints(vdev_flat[0]['out_splits']), [1, 2, 2, 0])
        self.assertEqual(_i32_to_ints(vdev_flat[1]['out_splits']), [0, 1, 1, 1])
        self.assertEqual(_i32_to_ints(vdev_flat[0]['local_split_offset']), [0, 1, 3, 5])
        self.assertEqual(_i32_to_ints(vdev_flat[1]['local_split_offset']), [0, 0, 1, 2])
        self.assertEqual(_bf16_to_floats(vdev_flat[0]['recv_data']), [11.0, 12.0, 51.0, 52.0, 53.0, 54.0, 21.0, 22.0, 23.0, 24.0, 0.0, 0.0])
        self.assertEqual(_bf16_to_floats(vdev_flat[1]['recv_data']), [61.0, 62.0, 31.0, 32.0, 71.0, 72.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # 3b. `all_to_all_vdev_2d_offset` (`major_align = 4`)
        vdev_align4_test = {
            'ranks': 2,
            'launch': {**vdev_flat_test['launch'], 'max_tokens': 8, 'major_align': 4},
            'inputs': vdev_flat_test['inputs'],
        }
        with patch.object(gen_mod, 'generate', return_value=vdev_send):
            vdev_align4 = ts_ref(vdev_align4_test)
        self.assertEqual(_i32_to_ints(vdev_align4[0]['local_split_offset']), [0, 1, 4, 6])
        self.assertEqual(_i32_to_ints(vdev_align4[1]['local_split_offset']), [0, 0, 4, 5])
        self.assertEqual(_bf16_to_floats(vdev_align4[0]['recv_data']), [11.0, 12.0, 51.0, 52.0, 53.0, 54.0, 0.0, 0.0, 21.0, 22.0, 23.0, 24.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(_bf16_to_floats(vdev_align4[1]['recv_data']), [61.0, 62.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 31.0, 32.0, 71.0, 72.0, 0.0, 0.0, 0.0, 0.0])

        # 3c. Empty-row `major_align = 4` witness
        vdev_empty_row_test = {
            'ranks': 2,
            'launch': {**vdev_align4_test['launch'], 'in_splits': [[0, 0, 0, 1], [0, 0, 0, 1]]},
            'inputs': vdev_flat_test['inputs'],
        }
        with patch.object(gen_mod, 'generate', return_value=vdev_send):
            vdev_empty = ts_ref(vdev_empty_row_test)
        self.assertEqual(_i32_to_ints(vdev_empty[1]['out_splits']), [0, 0, 1, 1])
        self.assertEqual(_i32_to_ints(vdev_empty[1]['local_split_offset']), [0, 0, 4, 5])

    def test_judge_rejects_forbidden_outcome_for_every_row_and_output(self):
        """Every row (7) and non-topology output (13) rejects forbidden outcomes standalone and paired."""
        checked_positive_outputs = []
        checked_det_negatives = []
        checked_obs_negatives = []
        checked_all_rows = []

        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_td_root = Path(shared_tmp) / 'td_clean'
            _make_bundle(clean_td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            for test in self.ts_batch['tests']:
                tid = test['id']
                checked_all_rows.append(tid)
                variant = test['launch'].get('variant', 'control')
                out_names = [s['name'] for s in test['outputs'] if s['name'] != 'topology']

                if variant in ('wrong_expert', 'wrong_splits'):
                    checked_det_negatives.append(tid)
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'

                        def force_pos(_rep, r, _tensors, t):
                            return dict(ts_ref(t, use_mutated=False)[r])

                        _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                     overrides={tid: force_pos}, refs_cache=self.ts_refs)
                        ts_rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertFalse(ts_rep['passed'], tid)
                        self.assertEqual(ts_rep['tests'][tid]['status'], 'unexpected_match', tid)
                        pair_rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                        self.assertFalse(pair_rep['passed'], tid)

                    for out_name in out_names:
                        with tempfile.TemporaryDirectory() as tmp:
                            ts_root = Path(tmp) / 'ts'

                            def corrupt_neg(_rep, r, tensors, _t, name=out_name):
                                if r == 1:
                                    tensors[name] = _corrupt_any_tensor(tensors[name])
                                return tensors

                            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                         overrides={tid: corrupt_neg}, refs_cache=self.ts_refs)
                            ts_rep = ts_judge(ts_root, COMMIT_TS)
                            self.assertFalse(ts_rep['passed'], (tid, out_name))
                            self.assertEqual(ts_rep['tests'][tid]['status'], 'unexpected_mismatch', (tid, out_name))

                elif variant == 'drop_peer_wait':
                    checked_obs_negatives.append(tid)
                    for out_name in out_names:
                        with tempfile.TemporaryDirectory() as tmp:
                            ts_root = Path(tmp) / 'ts'

                            def corrupt_obs(_rep, r, tensors, _t, name=out_name):
                                if r == 1:
                                    tensors[name] = _corrupt_any_tensor(tensors[name])
                                return tensors

                            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                         overrides={tid: corrupt_obs}, refs_cache=self.ts_refs)
                            ts_rep = ts_judge(ts_root, COMMIT_TS)
                            self.assertEqual(ts_rep['tests'][tid]['status'], 'expected_mismatch', (tid, out_name))
                    with tempfile.TemporaryDirectory() as tmp:
                        ts_root = Path(tmp) / 'ts'
                        _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                     a8_fail_test=tid, refs_cache=self.ts_refs)
                        ts_rep = ts_judge(ts_root, COMMIT_TS)
                        self.assertFalse(ts_rep['passed'], tid)
                        self.assertEqual(ts_rep['tests'][tid]['status'], 'a8_violation', tid)
                else:
                    for out_name in out_names:
                        checked_positive_outputs.append((tid, out_name))
                        with tempfile.TemporaryDirectory() as tmp:
                            ts_root = Path(tmp) / 'ts'

                            def corrupt_pos(_rep, r, tensors, _t, name=out_name):
                                if r == 1:
                                    tensors[name] = _corrupt_any_tensor(tensors[name])
                                return tensors

                            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                                         overrides={tid: corrupt_pos}, refs_cache=self.ts_refs)
                            ts_rep = ts_judge(ts_root, COMMIT_TS)
                            self.assertFalse(ts_rep['passed'], (tid, out_name))
                            self.assertEqual(ts_rep['tests'][tid]['status'], 'value_mismatch', (tid, out_name))
                            pair_rep = ts_judge(ts_root, COMMIT_TS, clean_td_root, COMMIT_TD)
                            self.assertFalse(pair_rep['passed'], (tid, out_name))

        self.assertEqual(len(checked_all_rows), 7)
        self.assertEqual(len(checked_det_negatives), 2)
        self.assertEqual(len(checked_obs_negatives), 1)
        self.assertEqual(len(checked_positive_outputs), 8)

    def test_judge_rejects_forbidden_outcome_for_every_xfe_row_and_output(self):
        """Every XFE row (6) and non-topology output (10) rejects corruption standalone and paired."""
        checked_td_rows = []
        checked_td_outputs = []
        positive_pair_by_td = {
            td_id: f'{td_id}__vs__{ts_id}'
            for td_id, ts_id, _mode, rel in CROSS_FRONTEND_PAIRS
            if rel == 'agree'
        }

        with tempfile.TemporaryDirectory() as shared_tmp:
            clean_ts_root = Path(shared_tmp) / 'ts_clean'
            _make_bundle(clean_ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)

            for test in self.td_batch['tests']:
                tid = test['id']
                checked_td_rows.append(tid)
                out_names = [s['name'] for s in test['outputs'] if s['name'] != 'topology']
                for out_name in out_names:
                    checked_td_outputs.append((tid, out_name))
                    with tempfile.TemporaryDirectory() as tmp:
                        td_root = Path(tmp) / 'td'

                        def corrupt_td(_rep, r, tensors, _t, name=out_name):
                            if r == 1:
                                tensors[name] = _corrupt_any_tensor(tensors[name])
                            return tensors

                        _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False,
                                     overrides={tid: corrupt_td}, refs_cache=self.td_refs)

                        td_rep = xfe_judge(td_root, COMMIT_TD)
                        self.assertFalse(td_rep['passed'], (tid, out_name))
                        self.assertEqual(td_rep['triton_dist_tests'][tid]['status'], 'value_mismatch', (tid, out_name))

                        pair_rep = ts_judge(clean_ts_root, COMMIT_TS, td_root, COMMIT_TD)
                        self.assertFalse(pair_rep['passed'], (tid, out_name))
                        if tid in positive_pair_by_td:
                            pair_row = pair_rep['cross_frontend_pairs'][positive_pair_by_td[tid]]
                            self.assertFalse(pair_row['passed'], (tid, out_name))
                            self.assertEqual(pair_row['status'], 'mismatch', (tid, out_name))

        self.assertEqual(len(checked_td_rows), 6)
        self.assertEqual(len(checked_td_outputs), 10)
        self.assertIn(('d2_all_to_all_vdev_2d_offset/exact_flat', 'local_split_offset'), checked_td_outputs)
        self.assertIn(('d2_all_to_all_vdev_2d_offset/exact_flat', 'out_splits'), checked_td_outputs)
        self.assertIn(('d2_all_to_all_vdev_2d_offset/aligned4_normal', 'local_split_offset'), checked_td_outputs)
        self.assertIn(('d2_all_to_all_vdev_2d_offset/aligned4_normal', 'out_splits'), checked_td_outputs)


if __name__ == '__main__':
    unittest.main()
