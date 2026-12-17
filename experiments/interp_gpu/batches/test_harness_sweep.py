"""Shared harness-sweep tests for Issue #1989 (CPU-only, no GPU or Triton needed).

Covers:
1. Shadowed-submodule resolution: `importlib.import_module` resolves the submodule
   `types.ModuleType` object even when the parent package exports a same-named
   function (e.g. `triton_dist.kernels.nvidia.reduce_scatter`, `triton_dist.utils`).
2. End-to-end shadowed-submodule checks and a fail-closed AST guard scanning every
   non-test Python file across all batch directories under
   `experiments/interp_gpu/batches/` minus an explicit `ANNOUNCED_BATCH_EXCEPTIONS`
   table of frozen announced `[gpu]` batches.
3. Tampered-source checks invoking each harness entrypoint (`run()` / `launch()` /
   `run_d2_v1()` / `run_d6_copy_barrier()`) for unannounced loaders and for the six
   announced hash checks not otherwise covered by batch-local suites, so removing
   or bypassing any harness loader's SHA-256 check turns at least one test RED
   without editing any announced batch directory.
"""
import ast
import contextlib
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

# Frozen announced batch directories under `experiments/interp_gpu/batches/` mapped to
# their `[gpu] <batch-id>` announcement issue numbers. The AST guard derives its scan
# set dynamically from all batch directories minus this explicit exception table so any
# newly added unannounced batch fails closed.
# Notably, `t08-producer-fixed-001` (#2015) has already run (`ok=4`) and is frozen with
# `from triton_dist import nv_utils` at `harness.py:164`; `fp-controls` serves the
# announced batches `fp-fusion-001` (#2021), `fp-dot-001` (#2022), and `fp-subnormal-001`
# (#2023) and is frozen at `fork/main` (`subnormal.py` keeps `import triton.language as tl`);
# `moe-a2a-002` (#2014), `d1-receiver-wrap-001` (#2004), and `d4-ring-a21-a22-litmus-001`
# (#1998) are also announced and untouched.
ANNOUNCED_BATCH_EXCEPTIONS = {
    'd1-receiver-wrap-001': 2004,
    'd4-ring-a21-a22-litmus-001': 1998,
    'd6-ag-group-gemm-001': 1986,
    'deepep-v1-intranode-001': 427,
    'deepep-v1-intranode-002': 457,
    'deepep-v1-variant-intranode-001': 711,
    'deepep-v1-variant-intranode-002': 716,
    'deepep-v1-variant-intranode-003': 717,
    'dist-env-check': 393,
    'dist-env-check-002': 414,
    'dist-env-check-003': 429,
    'dist-tutorials-001': 1862,
    'dist-tutorials-002': 1863,
    'env-check-multinode-001': 394,
    'env-check-tilelang-001': 377,
    'env-check-tilescale-001': 378,
    'env-check-tilescale-deepep-001': 415,
    'env-check-triton-001': 364,
    'env-check-triton-dist-001': 376,
    'fp-controls': (2021, 2022, 2023),
    'fp-dot-001': 2022,
    'fp-fusion-001': 2021,
    'fp-subnormal-001': 2023,
    'internode-logical-ag03-001': 434,
    'internode-logical-ag03-2x2-001': 466,
    'internode-logical-env-001': 416,
    'internode-logical-env-002': 430,
    'internode-logical-rs06-001': 435,
    'internode-logical-rs06-2x2-002': 511,
    'moe-a2a-001': 1961,
    'moe-a2a-002': 2014,
    'moe-coop-launch-001': 1861,
    'moe-coop-launch-002': 1909,
    'moe-coop-launch-003': 1955,
    'moe-reduce-001': 1962,
    'seq-full-001': 1597,
    'seq-smoke-001': 1532,
    'signal-pointer-compile-001': 935,
    'signal-wait-nvshmem-365-001': 1895,
    'smoke-triton-001': 373,
    'smoke-triton-002': 392,
    'smoke-triton-003': 413,
    't08-path-001': 1204,
    't08-producer-fixed-001': 2015,
    'tilelang-gemm-smoke-002': 1533,
    'timing-smoke-001': 1149,
    'tutorial-03-06': 1864,
    'tutorial-04-08': 1865,
    'tutorial01-original-smoke-001': 650,
    'tutorials-repaired-001': 1894,
}

EXPECTED_UNANNOUNCED_HARNESS_FILES = {
    'v3-agree-001/softmax.py',
    'v3-dist-001/t07.py',
    'v3-dist-001/t08.py',
    'v3-dist-001/t08_transport.py',
}

INSTALLED_PACKAGE_ROOTS = ('triton_dist', 'triton', 'tilelang')
INSTALLED_PARENT_PACKAGES = (
    'triton_dist',
    'triton_dist.kernels',
    'triton_dist.kernels.nvidia',
    'triton_dist.language',
    'triton_dist.language.extra',
    'triton',
    'triton.language',
    'triton.language.extra',
    'triton.language.extra.cuda',
    'tilelang',
)


def _find_attribute_submodule_import_violations(
    batches_root,
    announced_exceptions=ANNOUNCED_BATCH_EXCEPTIONS,
):
    """Scan all non-test `.py` files in non-announced batch dirs for attribute submodule imports."""
    scanned = []
    violations = []
    for batch_dir in sorted(batches_root.iterdir()):
        if not batch_dir.is_dir() or batch_dir.name in announced_exceptions:
            continue
        for path in sorted(batch_dir.rglob('*.py')):
            if path.name.startswith('test_'):
                continue
            rel = path.relative_to(batches_root).as_posix()
            scanned.append(rel)
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if '.' in alias.name and alias.name.split('.', 1)[0] in INSTALLED_PACKAGE_ROOTS:
                            violations.append(f'{rel}:{node.lineno}: import {alias.name}')
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ''
                    if mod in INSTALLED_PARENT_PACKAGES:
                        names = ', '.join(a.name for a in node.names)
                        violations.append(f'{rel}:{node.lineno}: from {mod} import {names}')
    return scanned, violations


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
        """Fail-closed AST guard: no non-announced batch file loads an installed submodule via parent attributes."""
        batch_dirs = {d.name for d in BATCHES.iterdir() if d.is_dir()}
        self.assertTrue(
            set(ANNOUNCED_BATCH_EXCEPTIONS).issubset(batch_dirs),
            f'unknown announced batch exceptions: {sorted(set(ANNOUNCED_BATCH_EXCEPTIONS) - batch_dirs)}',
        )
        scanned, violations = _find_attribute_submodule_import_violations(BATCHES)
        self.assertTrue(
            EXPECTED_UNANNOUNCED_HARNESS_FILES.issubset(scanned),
            f'missing expected unannounced harnesses from scan: '
            f'{sorted(EXPECTED_UNANNOUNCED_HARNESS_FILES - set(scanned))}',
        )
        self.assertEqual(violations, [])

    def test_ast_guard_fails_closed_on_new_unannounced_batch(self):
        """A hypothetical new batch dir with attribute-based submodule imports is caught automatically."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_batches = Path(tmp)
            new_batch = tmp_batches / 'new-unannounced-batch-001'
            new_batch.mkdir()
            (new_batch / 'harness.py').write_text(
                'from triton_dist import nv_utils\n'
                'import triton_dist.kernels.nvidia.reduce_scatter as rs\n'
            )
            scanned, violations = _find_attribute_submodule_import_violations(tmp_batches)
        self.assertEqual(scanned, ['new-unannounced-batch-001/harness.py'])
        self.assertEqual(
            violations,
            [
                'new-unannounced-batch-001/harness.py:1: from triton_dist import nv_utils',
                'new-unannounced-batch-001/harness.py:2: import triton_dist.kernels.nvidia.reduce_scatter',
            ],
        )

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

    def test_softmax_resolves_shadowed_triton_submodules(self):
        """Unannounced Triton harness resolves `triton.language` and `libdevice` under parent shadowing."""
        mods = v3_runtime([])
        mods['triton'].language = _shadow_fn
        mods['triton.language.extra.cuda'].libdevice = _shadow_fn
        with mock.patch.dict(sys.modules, mods):
            softmax = _load_module_from_path('_sweep_v3_softmax_shadow', BATCHES / 'v3-agree-001/softmax.py')
            self.assertIs(softmax.tl, mods['triton.language'])
            self.assertIs(softmax.libdevice, mods['triton.language.extra.cuda.libdevice'])


class TamperedPinnedSourceRunTests(unittest.TestCase):
    """Every harness loader with pinned source hashes must raise in `run()`/`launch()` on tampering."""

    def _assert_moe_coop_tamper_rejected(self, batch_name, *, mock_load_pinned_module=False):
        mod_name = f'_sweep_{batch_name.replace("-", "_")}_tamper'
        harness = _load_module_from_path(mod_name, BATCHES / f'{batch_name}/harness.py')
        cases = (
            (
                'run_d2_v1',
                harness.run_d2_v1,
                {'exchanged': types.SimpleNamespace(device='cuda:0')},
                {'row': 'D2', 'ne': 2, 'tokens_per_split': 2, 'token_len': 64,
                 'grid_size': 2, 'major_align': 1},
            ),
            (
                'run_d6_copy_barrier',
                harness.run_d6_copy_barrier,
                {'copied': types.SimpleNamespace(device='cuda:0')},
                {'row': 'D6', 'rows': 8, 'K': 64},
            ),
        )
        env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tampered_utils = tmp_dir / 'utils.py'
            tampered_common = tmp_dir / 'common_ops.py'
            tampered_d2 = tmp_dir / 'all_to_all_vdev_2d_offset.py'
            tampered_d6 = tmp_dir / 'allgather_group_gemm.py'
            for p in (tampered_utils, tampered_common, tampered_d2, tampered_d6):
                p.write_bytes(b'# tampered pinned module\n')

            for entry_name, entry_fn, outputs, launch in cases:
                with self.subTest(entry=entry_name):
                    fake_torch = types.ModuleType('torch')
                    fake_triton = types.ModuleType('triton')
                    fake_triton.__version__ = '3.0.0'

                    td_pkg = types.ModuleType('triton_dist')
                    td_utils = types.ModuleType('triton_dist.utils')
                    td_utils.__file__ = str(tampered_utils)
                    td_utils.support_launch_cooperative_grid = mock.Mock(return_value=True)
                    td_utils.launch_cooperative_grid_options = mock.Mock(
                        return_value={'launch_cooperative_grid': True}
                    )
                    td_utils.initialize_distributed = mock.Mock(
                        side_effect=AssertionError('entered distributed init after bypassed hash check')
                    )
                    td_utils.finalize_distributed = mock.Mock()

                    kernels_pkg = types.ModuleType('triton_dist.kernels')
                    nvidia_pkg = types.ModuleType('triton_dist.kernels.nvidia')
                    common_ops = types.ModuleType('triton_dist.kernels.nvidia.common_ops')
                    common_ops.__file__ = str(tampered_common)
                    d2_mod = types.ModuleType('triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset')
                    d2_mod.__file__ = str(tampered_d2)
                    d6_mod = types.ModuleType('triton_dist.kernels.nvidia.allgather_group_gemm')
                    d6_mod.__file__ = str(tampered_d6)

                    td_pkg.utils = td_utils
                    td_pkg.kernels = kernels_pkg
                    kernels_pkg.nvidia = nvidia_pkg
                    nvidia_pkg.common_ops = common_ops
                    nvidia_pkg.all_to_all_vdev_2d_offset = d2_mod
                    nvidia_pkg.allgather_group_gemm = d6_mod

                    mods = {
                        'torch': fake_torch,
                        'triton': fake_triton,
                        'triton_dist': td_pkg,
                        'triton_dist.utils': td_utils,
                        'triton_dist.kernels': kernels_pkg,
                        'triton_dist.kernels.nvidia': nvidia_pkg,
                        'triton_dist.kernels.nvidia.common_ops': common_ops,
                        'triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset': d2_mod,
                        'triton_dist.kernels.nvidia.allgather_group_gemm': d6_mod,
                    }
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(mock.patch.dict(sys.modules, mods))
                        stack.enter_context(mock.patch.dict(os.environ, env))
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        load_mock = None
                        if mock_load_pinned_module:
                            load_mock = stack.enter_context(
                                mock.patch.object(
                                    harness,
                                    'load_pinned_module',
                                    side_effect=AssertionError(
                                        'entered load_pinned_module after bypassed verify_pinned_module'
                                    ),
                                )
                            )
                        with self.assertRaisesRegex(
                            ValueError,
                            r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                        ):
                            entry_fn(0, 2, {}, outputs, launch)
                        if load_mock is not None:
                            load_mock.assert_not_called()
                    td_utils.initialize_distributed.assert_not_called()

    def _seq_full_stub_tensors(self):
        def _fake_fp32_vec5():
            return types.SimpleNamespace(
                shape=(5,),
                dtype='float32',
                is_contiguous=lambda: True,
            )

        fake_torch = types.SimpleNamespace(float32='float32')
        inputs = {'in_ptr0': _fake_fp32_vec5(), 'in_ptr1': _fake_fp32_vec5()}
        outputs = {'out_ptr': _fake_fp32_vec5()}
        return fake_torch, inputs, outputs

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

    def test_d1_receiver_wrap_001_run_raises_on_tampered_source(self):
        d1_mod = _load_module_from_path(
            '_sweep_d1_receiver_wrap_001_tamper',
            BATCHES / 'd1-receiver-wrap-001/harness.py',
        )
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / 'all_to_all_single_2d.py'
            tampered.write_bytes(b'# tampered D1 receiver module\n')

            fake_torch = types.SimpleNamespace(
                bfloat16='bfloat16',
                full=mock.Mock(
                    side_effect=AssertionError('allocated GPU buffer after bypassed check_source')
                ),
            )
            td_pkg = types.ModuleType('triton_dist')
            kernels_pkg = types.ModuleType('triton_dist.kernels')
            nvidia_pkg = types.ModuleType('triton_dist.kernels.nvidia')
            a2a_mod = types.ModuleType('triton_dist.kernels.nvidia.all_to_all_single_2d')
            a2a_mod.__file__ = str(tampered)
            td_pkg.kernels = kernels_pkg
            kernels_pkg.nvidia = nvidia_pkg
            nvidia_pkg.all_to_all_single_2d = a2a_mod

            mods = {
                'torch': fake_torch,
                'triton_dist': td_pkg,
                'triton_dist.kernels': kernels_pkg,
                'triton_dist.kernels.nvidia': nvidia_pkg,
                'triton_dist.kernels.nvidia.all_to_all_single_2d': a2a_mod,
            }
            outputs = {'after': types.SimpleNamespace(device='cuda:0')}
            launch = {'count': d1_mod.MAX_M, 'hidden_dim': 2}
            with mock.patch.dict(sys.modules, mods), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'D1 differs from Triton-distributed 7908e4ea'):
                    d1_mod.run({}, outputs, launch)
            fake_torch.full.assert_not_called()

    def test_moe_coop_launch_001_run_raises_on_tampered_installed_module(self):
        self._assert_moe_coop_tamper_rejected('moe-coop-launch-001')

    def test_moe_coop_launch_002_run_raises_on_tampered_installed_module(self):
        self._assert_moe_coop_tamper_rejected('moe-coop-launch-002')

    def test_moe_coop_launch_003_run_raises_on_tampered_installed_module(self):
        self._assert_moe_coop_tamper_rejected('moe-coop-launch-003', mock_load_pinned_module=True)

    def test_seq_full_001_run_raises_on_tampered_spec(self):
        seq_mod = _load_module_from_path(
            '_sweep_seq_full_001_spec_tamper',
            BATCHES / 'seq-full-001/launch.py',
        )
        key = 'A1/add_example'
        fake_torch, inputs, outputs = self._seq_full_stub_tensors()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_specs = Path(tmp)
            spec_dst = tmp_specs / f'{key}.json'
            spec_dst.parent.mkdir(parents=True, exist_ok=True)
            spec_dst.write_bytes((seq_mod.SPECS / f'{key}.json').read_bytes() + b'\n')
            with mock.patch.dict(sys.modules, {'torch': fake_torch}), \
                    mock.patch.object(seq_mod, 'SPECS', tmp_specs), \
                    mock.patch.object(
                        seq_mod,
                        'load',
                        side_effect=AssertionError('loaded kernel after bypassed spec_sha256 check'),
                    ) as load_mock:
                with self.assertRaisesRegex(ValueError, f'{key}: changed launch specification'):
                    seq_mod.run(inputs, outputs, {'spec': key, 'initial': {}})
                load_mock.assert_not_called()

    def test_seq_full_001_run_raises_on_tampered_kernel_source(self):
        seq_mod = _load_module_from_path(
            '_sweep_seq_full_001_source_tamper',
            BATCHES / 'seq-full-001/launch.py',
        )
        key = 'A1/add_example'
        fake_torch, inputs, outputs = self._seq_full_stub_tensors()
        real_spec_path = seq_mod.SPECS / f'{key}.json'
        real_spec = json.loads(real_spec_path.read_text())
        rel_src = real_spec['kernel']['source'].split('::', 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp).resolve()
            src_dst = tmp_root / rel_src
            src_dst.parent.mkdir(parents=True, exist_ok=True)
            src_dst.write_bytes((seq_mod.ROOT / rel_src).read_bytes() + b'\n# tampered\n')
            with mock.patch.dict(sys.modules, {'torch': fake_torch}), \
                    mock.patch.object(seq_mod, 'ROOT', tmp_root), \
                    mock.patch.object(
                        seq_mod,
                        'load',
                        side_effect=AssertionError('loaded kernel after bypassed source_sha256 check'),
                    ) as load_mock:
                with self.assertRaisesRegex(ValueError, f'{key}: changed kernel source'):
                    seq_mod.run(inputs, outputs, {'spec': key, 'initial': {}})
                load_mock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
