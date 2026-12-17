"""Shared harness-sweep tests for Issue #1989 (CPU-only, no GPU or Triton needed).

Covers:
1. Shadowed-submodule resolution: `importlib.import_module` resolves the submodule
   `types.ModuleType` object even when the parent package exports a same-named
   function (e.g. `triton_dist.kernels.nvidia.reduce_scatter`, `triton_dist.utils`).
2. End-to-end shadowed-submodule checks and an AST guard over every unannounced
   batch harness under `experiments/interp_gpu/batches/`.
3. Tampered-source checks invoking each unannounced harness entrypoint (`run()` /
   `launch()`) so that removing or bypassing any unannounced harness loader's
   SHA-256 check turns at least one test RED.
"""
import ast
import contextlib
from hashlib import sha256
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

BATCHES = Path(__file__).resolve().parent
ROOT = BATCHES.parents[2]
SCRIPTS = ROOT / 'scripts'
for _p in (str(SCRIPTS), str(BATCHES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpurun import run as gpurun_run  # noqa: E402
from test_v3_batches import batch as v3_batch, runtime as v3_runtime, tensor as v3_tensor  # noqa: E402
from test_v3_judge import Tile, bindings as v3_bindings  # noqa: E402

# Unannounced batch harnesses under `experiments/interp_gpu/batches/` covered by the #1989 sweep.
# Announced batches (those with a `[gpu] <batch-id>` issue, including `#1998`
# `d4-ring-a21-a22-litmus-001`) are intentionally untouched.
UNANNOUNCED_HARNESS_FILES = (
    'fp-controls/controls.py',
    'fp-controls/subnormal.py',
    'v3-agree-001/softmax.py',
    'v3-dist-001/t07.py',
    'v3-dist-001/t08.py',
    'v3-dist-001/t08_transport.py',
)

INSTALLED_PACKAGE_ROOTS = ('triton_dist', 'triton', 'tilelang')


def _load_module_from_path(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create spec for {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _shadow_fn(*_args, **_kwargs):
    raise AssertionError('parent-package function attribute must not be bound as a submodule')


class ShadowedSubmoduleTests(unittest.TestCase):
    def test_real_on_disk_shadowed_submodules_resolved_by_importlib(self):
        """Real on-disk packages exporting same-named functions shadow attribute imports, not importlib."""
        pkg_name = '_veritile_sweep_shadow_pkg'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / pkg_name
            nv = pkg / 'kernels' / 'nvidia'
            nv.mkdir(parents=True)
            (pkg / '__init__.py').write_text('from .utils import utils\n')
            (pkg / 'utils.py').write_text('def utils():\n    return "fn"\nTAG = "utils"\n')
            (pkg / 'kernels' / '__init__.py').write_text('')
            (nv / '__init__.py').write_text('from .reduce_scatter import reduce_scatter\n')
            (nv / 'reduce_scatter.py').write_text(
                'def reduce_scatter():\n    return "fn"\nTAG = "reduce_scatter"\n'
            )

            saved = {k: sys.modules.pop(k) for k in list(sys.modules)
                     if k == pkg_name or k.startswith(pkg_name + '.')}
            sys.path.insert(0, str(root))
            try:
                importlib.invalidate_caches()
                ns = {}
                exec(
                    f'import {pkg_name}.kernels.nvidia.reduce_scatter as rs_attr\n'
                    f'from {pkg_name} import utils as utils_attr\n',
                    ns,
                )
                # Confirm parent-package attribute lookup binds the shadowing function.
                self.assertFalse(isinstance(ns['rs_attr'], types.ModuleType))
                self.assertFalse(isinstance(ns['utils_attr'], types.ModuleType))

                for loader_name, loader in (
                    ('gpurun.run.import_installed_module', gpurun_run.import_installed_module),
                ):
                    with self.subTest(loader=loader_name):
                        rs_mod = loader(f'{pkg_name}.kernels.nvidia.reduce_scatter')
                        utils_mod = loader(f'{pkg_name}.utils')
                        self.assertIsInstance(rs_mod, types.ModuleType)
                        self.assertIsInstance(utils_mod, types.ModuleType)
                        self.assertEqual(Path(rs_mod.__file__).resolve(), (nv / 'reduce_scatter.py').resolve())
                        self.assertEqual(Path(utils_mod.__file__).resolve(), (pkg / 'utils.py').resolve())
                        self.assertEqual(rs_mod.TAG, 'reduce_scatter')
                        self.assertEqual(utils_mod.TAG, 'utils')
            finally:
                sys.path.remove(str(root))
                for k in list(sys.modules):
                    if k == pkg_name or k.startswith(pkg_name + '.'):
                        del sys.modules[k]
                sys.modules.update(saved)
                importlib.invalidate_caches()

    def test_unannounced_harnesses_avoid_attribute_based_submodule_imports(self):
        """AST guard: no unannounced batch harness loads an installed submodule via a parent attribute."""
        violations = []
        for rel in UNANNOUNCED_HARNESS_FILES:
            path = BATCHES / rel
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if '.' in alias.name and alias.name.split('.', 1)[0] in INSTALLED_PACKAGE_ROOTS:
                            violations.append(f'{rel}:{node.lineno}: import {alias.name}')
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ''
                    if mod in (
                        'triton_dist',
                        'triton_dist.kernels',
                        'triton_dist.kernels.nvidia',
                        'triton_dist.language',
                        'triton_dist.language.extra',
                        'triton',
                        'triton.language',
                        'triton.language.extra',
                        'triton.language.extra.cuda',
                    ):
                        names = ', '.join(a.name for a in node.names)
                        violations.append(f'{rel}:{node.lineno}: from {mod} import {names}')
        self.assertEqual(violations, [])

    def test_v3_t07_and_t08_run_with_shadowed_triton_dist_submodules(self):
        """V3 T07 and T08 harnesses resolve triton_dist submodules even when shadowed on parent packages."""
        t07_test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.7/normal')
        t07_calls = []
        t07_mods = v3_runtime(t07_calls)
        t07_utils = t07_mods['triton_dist.utils']
        t07_utils.initialize_distributed.return_value.rank.return_value = 0
        t07_utils.initialize_distributed.return_value.size.return_value = 2
        t07_utils.nvshmem_create_tensor.side_effect = v3_tensor
        t07_mods['triton_dist'].utils = _shadow_fn

        rows = t07_test['launch']['rows']
        t07_inputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in t07_test['inputs']}
        t07_inputs['A'][0].element_size.return_value = 2
        t07_outputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in t07_test['outputs']}
        t07_env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        t07_mod = _load_module_from_path('_sweep_v3_t07_shadow', BATCHES / 'v3-dist-001/t07.py')
        with mock.patch.dict(sys.modules, t07_mods), mock.patch.dict(os.environ, t07_env):
            t07_mod.run(0, 2, t07_inputs, t07_outputs, t07_test['launch'])
        self.assertEqual(len(t07_calls), 8)
        self.assertEqual(rows, 128)
        t07_utils.finalize_distributed.assert_called_once_with()

        t08_test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.8/normal')
        t08_calls = []
        t08_mods = v3_bindings(t08_calls, 0)
        t08_mods['triton_dist'].utils = _shadow_fn
        t08_mods['triton_dist.language.extra'].libshmem_device = _shadow_fn
        t08_inputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in t08_test['inputs']}
        t08_outputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in t08_test['outputs']}
        t08_env = {'LOCAL_WORLD_SIZE': '4', 'LOCAL_RANK': '0'}
        t08_mod = _load_module_from_path('_sweep_v3_t08_shadow', BATCHES / 'v3-dist-001/t08.py')
        for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
            sys.modules.pop(stale, None)
        with mock.patch.dict(sys.modules, t08_mods), mock.patch.dict(os.environ, t08_env):
            t08_mod.run(0, 4, t08_inputs, t08_outputs, t08_test['launch'])
        for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
            sys.modules.pop(stale, None)
        self.assertGreater(len(t08_calls), 0)
        t08_mods['triton_dist.utils'].finalize_distributed.assert_called_once_with()

    def test_softmax_and_subnormal_resolve_shadowed_triton_submodules(self):
        """Unannounced Triton harnesses resolve `triton.language` and `libdevice` under parent shadowing."""
        mods = v3_runtime([])
        mods['triton'].language = _shadow_fn
        mods['triton.language.extra.cuda'].libdevice = _shadow_fn
        with mock.patch.dict(sys.modules, mods):
            softmax = _load_module_from_path('_sweep_v3_softmax_shadow', BATCHES / 'v3-agree-001/softmax.py')
            self.assertIs(softmax.tl, mods['triton.language'])
            self.assertIs(softmax.libdevice, mods['triton.language.extra.cuda.libdevice'])

        subnormal = _load_module_from_path('_sweep_fp_subnormal_shadow', BATCHES / 'fp-controls/subnormal.py')
        triton_mod = types.ModuleType('triton')
        triton_lang = types.ModuleType('triton.language')
        triton_mod.language = _shadow_fn
        meta = types.SimpleNamespace(
            enable_fp_fusion=True,
            default_dot_input_precision='tf32',
            num_warps=4,
            num_stages=2,
        )
        launched = []

        class _FakeKernel:
            def __init__(self, fn):
                self.fn = fn

            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    launched.append((self.fn.__name__, grid, kwargs))
                    return types.SimpleNamespace(metadata=meta)
                return _call

        triton_mod.jit = lambda fn: _FakeKernel(fn)
        fake_torch = types.SimpleNamespace(
            int32='int32',
            float32='float32',
            tensor=lambda data, dtype, device: types.SimpleNamespace(view=lambda dt: (data, dt, device)),
        )
        outputs = {'add': types.SimpleNamespace(device='cuda:0'),
                   'mul': None, 'exp': None, 'dot_default': None, 'dot_ieee': None}
        spec = subnormal.test()
        with mock.patch.dict(os.environ, TRITON_F32_DEFAULT=''), \
                mock.patch.dict(sys.modules, {'torch': fake_torch, 'triton': triton_mod,
                                              'triton.language': triton_lang}), \
                contextlib.redirect_stdout(io.StringIO()):
            subnormal.launch({}, outputs, spec['launch'])
        self.assertIs(subnormal.tl, triton_lang)
        self.assertEqual(len(launched), 1)


class TamperedPinnedSourceRunTests(unittest.TestCase):
    """Every unannounced harness loader with pinned source hashes must raise in `run()`/`launch()` on tampering."""

    def test_v3_t07_run_raises_on_tampered_tutorial(self):
        test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.7/normal')
        t07_mod = _load_module_from_path('_sweep_v3_t07_tamper', BATCHES / 'v3-dist-001/t07.py')
        calls = []
        mods = v3_runtime(calls)
        utils = mods['triton_dist.utils']
        utils.initialize_distributed.return_value.rank.return_value = 0
        utils.initialize_distributed.return_value.size.return_value = 2
        utils.nvshmem_create_tensor.side_effect = v3_tensor
        inputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in test['inputs']}
        inputs['A'][0].element_size.return_value = 2
        outputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in test['outputs']}
        env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / t07_mod.TUTORIAL.name
            tampered.write_bytes(t07_mod.TUTORIAL.read_bytes() + b'\n# tampered\n')
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(t07_mod, 'TUTORIAL', tampered):
                with self.assertRaisesRegex(ValueError, 'recheck the V3.7 T07 binding'):
                    t07_mod.run(0, 2, inputs, outputs, test['launch'])
        utils.initialize_distributed.assert_not_called()

    def test_v3_t08_run_raises_on_tampered_component(self):
        test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.8/normal')
        t08_mod = _load_module_from_path('_sweep_v3_t08_tamper', BATCHES / 'v3-dist-001/t08.py')
        pinned_names = (
            '08-overlapping-gemm-reduce-scatter-fixed.py',
            'reduce_scatter_mesh_fixed.py',
        )
        for target_name in pinned_names:
            with self.subTest(source=target_name), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                for fname in pinned_names:
                    data = (t08_mod.T08 / fname).read_bytes()
                    if fname == target_name:
                        data += b'\n# tampered\n'
                    (tmp_dir / fname).write_bytes(data)

                calls = []
                mods = v3_bindings(calls, 0)
                inputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in test['inputs']}
                outputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in test['outputs']}
                env = {'LOCAL_WORLD_SIZE': '4', 'LOCAL_RANK': '0'}
                for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
                    sys.modules.pop(stale, None)
                with mock.patch.dict(sys.modules, mods), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.object(t08_mod, 'T08', tmp_dir):
                    with self.assertRaisesRegex(ValueError, f'recheck the V3.8 binding of {target_name}'):
                        t08_mod.run(0, 4, inputs, outputs, test['launch'])
                for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
                    sys.modules.pop(stale, None)
                mods['triton_dist.utils'].initialize_distributed.assert_not_called()

    def test_fp_controls_launch_raises_on_tampered_seq_launch(self):
        ctl = _load_module_from_path('_sweep_fp_controls_tamper', BATCHES / 'fp-controls/controls.py')
        with tempfile.TemporaryDirectory() as tmp:
            tmp_seq = Path(tmp)
            # Provide a syntactically valid stub adapter so removing `pinned("launch.py")`
            # lets `ctl.launch()` return cleanly instead of failing on a side effect.
            (tmp_seq / 'launch.py').write_text(
                '# tampered seq-full-001/launch.py\n'
                'def load(path, data, names):\n'
                '    return {}\n'
                'def run(inputs, outputs, launch):\n'
                '    return None\n'
            )
            with mock.patch.dict(os.environ, TRITON_F32_DEFAULT=''), \
                    mock.patch.object(ctl, 'SEQ', tmp_seq):
                with self.assertRaisesRegex(ValueError, 'seq-full-001 changed: launch.py'):
                    ctl.launch({}, {}, {'control': 'default', 'compile_options': {}})


if __name__ == '__main__':
    unittest.main()
