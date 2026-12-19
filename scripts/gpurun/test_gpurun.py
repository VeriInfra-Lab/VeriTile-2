#!/usr/bin/env python3
"""Self-test of gpurun with a CPU mock launcher: no GPU, torch or kernel needed."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from gpurun import bundle, env as environment, run
from interp import gen_inputs, tensorfile

KERNELS = '''
import struct, time
from interp.tensorfile import Tensor

class CompilationError(Exception):
    pass

def add_all_but_last(inputs, outputs, launch):
    n = inputs['x'].shape[0]
    x = struct.unpack(f'<{n}f', inputs['x'].data)
    y = struct.unpack(f'<{n}f', inputs['y'].data)
    kept = outputs['out'].data[4 * (n - 1):]
    outputs['out'] = Tensor('fp32', (n,), struct.pack(f'<{n - 1}f', *[a + b for a, b in zip(x[:-1], y[:-1])]) + kept)

def boom(inputs, outputs, launch):
    raise RuntimeError('boom in ' + __file__)

def cannot_compile(inputs, outputs, launch):
    raise CompilationError('unsupported construct')

def hang(inputs, outputs, launch):
    from pathlib import Path
    import tempfile
    work = Path(tempfile.gettempdir())
    if not (work / 'spec.json').is_file():
        raise ValueError('scratch directory outside the test')
    with tempfile.TemporaryDirectory(prefix='fp-dot-') as path:
        source = Path(path) / 'kernel.py'
        source.write_text('# temporary source')
        ready = Path(__file__).with_name('scratch-path')
        pending = ready.with_suffix('.tmp')
        pending.write_text(str(source))
        pending.replace(ready)
        time.sleep(60)
'''


def tensor_input(name, seed, shape=(8,)):
    gen = {'class': 'normal', 'seed': seed}
    return {'name': name, 'dtype': 'fp32', 'shape': list(shape), 'gen': gen,
            'sha256': gen_inputs.generate('fp32', shape, gen).sha256()}


def test_case(test_id, function, **extra):
    return {'id': test_id, 'frontend': 'mock', 'entry': f'kernels.py::{function}', 'launch': {'grid': [1]},
            'inputs': [tensor_input('x', 1), tensor_input('y', 2)],
            'outputs': [{'name': 'out', 'dtype': 'fp32', 'shape': [8], 'sentinel': '0x7fc0dead'}],
            'reference': {'kind': 'none'}, 'repeats': 1, **extra}


class Gpurun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'repo'
        self.root.mkdir()
        (self.root / 'kernels.py').write_text(KERNELS)
        self.batch = self.root / 'batch'
        self.batch.mkdir()
        self.out = Path(temp.name) / 'result'

    def write_batch(self, tests, **fields):
        (self.batch / 'batch.json').write_text(json.dumps(
            {'protocol': 1, 'batch_id': 'self-test', 'mode': 'compare', 'supersedes': None,
             'requires': {}, 'timeout_s': 30, 'tests': tests, **fields}))

    def test_batch_records_each_outcome_and_keeps_going(self):
        wrong = test_case('group/input_mismatch', 'add_all_but_last')
        wrong['inputs'][0]['sha256'] = '0' * 64
        self.write_batch([
            test_case('group/ok', 'add_all_but_last', reference={'kind': 'torch', 'entry': 'kernels.py::add_all_but_last'}),
            test_case('group/runtime_error', 'boom'),
            test_case('group/compile_error', 'cannot_compile'),
            wrong,
            test_case('group/timeout', 'hang', timeout_s=1),
            test_case('after_failures', 'add_all_but_last'),
        ])
        # Only the hanging fixture uses the one-second timeout. Start its real
        # wait after the child has published the path needed to check cleanup.
        ready = self.root / 'scratch-path'
        wait = subprocess.Popen.wait
        setup_complete = False

        def wait_after_setup(process, timeout=None):
            nonlocal setup_complete
            if timeout == 1:
                deadline = time.monotonic() + 30
                while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                setup_complete = ready.is_file()
            return wait(process, timeout=timeout)

        with mock.patch.object(subprocess.Popen, 'wait', wait_after_setup):
            self.assertEqual(run.run_batch(self.batch, self.out, env={'gpus': [], 'versions': {}}, root=self.root), 0)
        self.assertTrue(setup_complete, 'timeout child did not publish its scratch path before wait')
        manifest = json.loads((self.out / 'manifest.json').read_text())
        self.assertEqual(manifest['tests'], {
            'group/ok': 'ok', 'group/runtime_error': 'runtime_error', 'group/compile_error': 'compile_error',
            'group/input_mismatch': 'input_mismatch', 'group/timeout': 'timeout', 'after_failures': 'ok'})
        self.assertTrue((self.out / 'DONE').is_file() and (self.out / 'env.json').is_file())

        # The timeout kills the child before it can leave its context manager.
        source = Path(ready.read_text())
        self.assertTrue(source.parent.name.startswith('fp-dot-'))
        self.assertFalse(source.parent.parent.exists())
        result = tensorfile.read(self.out / 'group/ok/out/out.tensor')
        x = struct.unpack('<8f', gen_inputs.generate('fp32', (8,), {'class': 'normal', 'seed': 1}).data)
        y = struct.unpack('<8f', gen_inputs.generate('fp32', (8,), {'class': 'normal', 'seed': 2}).data)
        self.assertEqual(struct.unpack('<7f', result.data[:28]), struct.unpack('<7f', struct.pack('<7f', *[a + b for a, b in zip(x, y)][:7])))
        self.assertEqual(tensorfile.written_mask(result), [True] * 7 + [False])
        meta = json.loads((self.out / 'group/ok/meta.json').read_text())
        self.assertEqual(meta['outputs']['out/out.tensor'], result.sha256())
        self.assertEqual(meta['outputs']['ref/out.tensor'], result.sha256())

        error_log = (self.out / 'group/runtime_error/stderr.log').read_text()
        self.assertIn('RuntimeError: boom in <repo>/kernels.py', error_log)
        self.assertNotIn(str(self.root), error_log)
        self.assertEqual(bundle.scrub('rendezvous at 127.0.0.1:23456', self.root), 'rendezvous at <loopback>:23456')
        self.assertFalse((self.out / 'group/runtime_error/out').exists())
        mismatch = json.loads((self.out / 'group/input_mismatch/meta.json').read_text())
        self.assertFalse(mismatch['inputs']['x']['match'])
        for path in self.out.rglob('*'):
            if path.is_file() and path.suffix != '.tensor':
                self.assertNotRegex(path.read_text(), r'\b(PASS|FAIL)\b', path)

    def test_environment_mismatch_skips_every_test(self):
        self.write_batch([test_case('a', 'add_all_but_last'), test_case('b', 'boom')],
                         requires={'sm': 90, 'gpus': 1, 'env': 'triton'})
        run.run_batch(self.batch, self.out, env={'gpus': [], 'versions': {'triton': '3.7.1'}}, root=self.root)
        manifest = json.loads((self.out / 'manifest.json').read_text())
        self.assertEqual(manifest['tests'], {'a': 'skipped_env', 'b': 'skipped_env'})
        self.assertEqual(len(manifest['env_mismatch']), 2)
        self.assertIn('3.5.1', json.loads((self.out / 'a/meta.json').read_text())['reasons'][1])

    def test_pins_and_hardware_requirements(self):
        h800 = {'gpus': [{'name': 'H800', 'sm': 90}] * 2, 'versions': {'tilelang': '0.0.2+cuda.git71e71457', 'triton': '3.5.1'}}
        self.assertEqual(environment.mismatches({'sm': 90, 'gpus': 2, 'env': 'tilescale'}, h800), [])
        self.assertEqual(environment.mismatches({'sm': 90, 'gpus': 1, 'env': 'triton'}, h800), [])
        self.assertEqual(len(environment.mismatches({'env': 'tilelang'}, h800)), 1)
        # Same module name, different commit: the two TileScale environments never stand in for each other.
        self.assertEqual(len(environment.mismatches({'env': 'tilescale-deepep'}, h800)), 1)
        deepep = {**h800, 'versions': {'tilelang': '0.1.7.post1+cuda.git9ba8a605'}}
        self.assertEqual(environment.mismatches({'sm': 90, 'gpus': 2, 'env': 'tilescale-deepep'}, deepep), [])
        self.assertEqual(len(environment.mismatches({'env': 'tilescale'}, deepep)), 1)
        self.assertEqual(len(environment.mismatches({'env': 'triton-dist'}, h800)), 1)
        self.assertEqual(len(environment.mismatches({'sm': 90, 'gpus': 3}, h800)), 1)
        self.assertEqual(len(environment.mismatches({'sm': 100, 'gpus': 1}, h800)), 1)
        self.assertEqual(len(environment.mismatches({'nodes': 2}, h800)), 1)
        self.assertEqual(len(environment.mismatches({'env': 'cutile'}, h800)), 1)

    def test_standalone_triton_releases(self):
        request = {'sm': 90, 'gpus': 1, 'env': 'triton-3.7.1'}
        previous = dict(request, env='triton')
        system = {'gpus': [{'name': 'H800', 'sm': 90}] * 2, 'versions': {'triton': '3.7.1'}}
        old = dict(system, versions={'triton': '3.5.1'})
        self.assertEqual(environment.mismatches(previous, old), [])
        self.assertEqual(environment.mismatches(request, system), [])
        self.assertTrue(environment.mismatches(previous, system))
        self.assertTrue(environment.mismatches(request, old))
        for versions in ({}, {'triton': '3.7.1+local'},
                         {'triton': '3.7.1', 'triton_dist': '3.7.1+git7908e4ea'}):
            with self.subTest(versions=versions):
                self.assertTrue(environment.mismatches(request, dict(system, versions=versions)))
        self.assertTrue(environment.mismatches(dict(request, gpus=2), system))

    def test_signal_wait_nvshmem_380_environment(self):
        request = {'env': 'triton-dist-nvshmem-380', 'sm': 90, 'gpus': 4}
        stack = {'triton_dist': '3.7.1+git7908e4ea', 'nvshmem_library': '3.8.0',
                 'nvshmem_bindings': '0.3.0'}
        host = {'gpus': [{'sm': 90}] * 4, 'versions': stack}
        self.assertEqual(environment.mismatches(request, host), [])
        for key, bad in [('triton_dist', '3.7.1+gitffffffff'), ('triton_dist', None),
                         ('nvshmem_library', '3.6.5'), ('nvshmem_library', '3.7.2'),
                         ('nvshmem_library', '3.8.0+local'), ('nvshmem_library', None)]:
            with self.subTest(key=key, bad=bad):
                versions = {**stack, key: bad}
                mismatch = environment.mismatches(request, dict(host, versions=versions))
                self.assertEqual(len(mismatch), 1)
                self.assertIn(key, mismatch[0])
                self.assertIn(str(bad), mismatch[0])
        # Historical requests still pin only the Triton-distributed build.
        old = dict(host, versions=dict(stack, nvshmem_library='3.6.5'))
        self.assertEqual(environment.mismatches(dict(request, env='triton-dist'), old), [])

    def test_command_line(self):
        command = [sys.executable, '-m', 'gpurun']
        env = dict(os.environ, PYTHONPATH=str(SCRIPTS))
        self.write_batch([], requires={'env': 'no-such-environment'})  # refused on every host
        refused = subprocess.run([*command, 'check-env', str(self.batch)], env=env, capture_output=True, text=True)
        self.assertEqual(refused.returncode, 1, refused.stderr)
        self.assertIn('refused:', refused.stderr)
        self.assertIn('"python"', refused.stdout)
        self.write_batch([], mode='litmus')
        unsupported = subprocess.run([*command, 'run', str(self.batch), '--out', str(self.out)], env=env, capture_output=True, text=True)
        self.assertEqual(unsupported.returncode, 2)
        self.assertFalse(self.out.exists())
        self.write_batch([], mode='env-check')
        checked = subprocess.run([*command, 'run', str(self.batch), '--out', str(self.out)], env=env, capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ['DONE', 'env.json', 'manifest.json'])
        again = subprocess.run([*command, 'run', str(self.batch), '--out', str(self.out)], env=env, capture_output=True, text=True)
        self.assertEqual(again.returncode, 2)  # never overwrite an existing bundle

    def test_unsafe_requests_are_refused(self):
        self.write_batch([test_case('../escape', 'boom')])
        with self.assertRaises(ValueError):
            run.load_batch(self.batch)
        self.write_batch([test_case('outside', 'boom', entry='../kernels.py::boom')])
        run.run_batch(self.batch, self.out, env={'gpus': [], 'versions': {}}, root=self.root / 'batch')
        self.assertEqual(json.loads((self.out / 'manifest.json').read_text())['tests'], {'outside': 'runtime_error'})

    def test_logs_are_truncated_in_the_middle(self):
        path = self.root / 'log'
        bundle.write_log(path, b'start' + b'x' * (3 << 20) + b'end', self.root)
        data = path.read_bytes()
        self.assertLessEqual(len(data), bundle.LOG_LIMIT)
        self.assertTrue(data.startswith(b'start') and data.endswith(b'end') and bundle.MARK in data)


class SignalCompileTests(unittest.TestCase):
    def test_manifest_uses_the_requested_signal_pointer_for_each_kernel(self):
        from contextlib import redirect_stdout
        from hashlib import sha256
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        root = SCRIPTS.parent
        batch = run.load_batch(root / 'experiments/interp_gpu/batches/signal-pointer-compile-001')
        expected = {(site, width) for site in ('t03', 't07') for width in ('int32', 'int64')}
        self.assertEqual(sorted(t['id'] for t in batch['tests']),
                         sorted(f'{site}/{width}' for site, width in expected))
        torch = SimpleNamespace(int32='torch.int32', int64='torch.int64',
                                int8='torch.int8', float16='torch.float16')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=torch), \
                patch.object(sys, 'path', [str(root), *sys.path]):
            source = Path(tmp) / 'input.py'
            source.write_bytes(b'# compiler test input\n')
            for test in batch['tests']:
                with self.subTest(case=test['id']):
                    site, width = test['id'].split('/')
                    entry = run.load_entry(test['entry'], root)
                    warmup = Mock(return_value=SimpleNamespace(hash='test-hash'))
                    if site == 't03':
                        name = 'all_gather_push_1d_kernel'
                        args = (torch.int8, 256, getattr(torch, width), 8, 3, 15)
                    else:
                        name = 'nvshmem_device_producer_p2p_put_block_kernel'
                        args = (torch.float16, getattr(torch, width), 128, 2, 15, 3, 2, 8)
                    kernel = SimpleNamespace(**{name: SimpleNamespace(warmup=warmup)})
                    filename, _ = entry.__globals__['TUTORIALS'][site.upper()]
                    digest = sha256(source.read_bytes()).hexdigest()
                    stream = StringIO()
                    with patch.dict(entry.__globals__, tutorial_file=lambda _: source,
                                    definitions=lambda _: kernel), \
                            patch.dict(entry.__globals__['TUTORIALS'], {site.upper(): (filename, digest)}), \
                            redirect_stdout(stream):
                        entry({}, {}, test['launch'])
                        warmup.assert_called_once_with(*args, grid=(8,))
                        self.assertIn(f'signal=torch.{width}\n', stream.getvalue())
                        with patch.object(source.__class__, 'read_bytes', return_value=b'wrong'):
                            with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                                entry({}, {}, test['launch'])
                        warmup.assert_called_once()


class InstalledModuleImportTests(unittest.TestCase):
    def test_import_installed_module_beats_parent_attribute_shadowing(self):
        """A parent package exporting a same-named function must not shadow its submodule."""
        import importlib
        import types
        from unittest.mock import patch

        pkg_name = '_veritile_shadow_probe_pkg'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / pkg_name
            nv = pkg / 'kernels' / 'nvidia'
            nv.mkdir(parents=True)
            (pkg / '__init__.py').write_text('from .utils import utils\n')
            (pkg / 'utils.py').write_text('def utils():\n    return "shadow"\nSENTINEL = "utils-mod"\n')
            (pkg / 'kernels' / '__init__.py').write_text('')
            (nv / '__init__.py').write_text('from .reduce_scatter import reduce_scatter\n')
            (nv / 'reduce_scatter.py').write_text(
                'def reduce_scatter():\n    return "shadow"\nSENTINEL = "rs-mod"\n'
            )

            saved = {k: sys.modules.pop(k) for k in list(sys.modules)
                     if k == pkg_name or k.startswith(pkg_name + '.')}
            sys.path.insert(0, str(root))
            try:
                importlib.invalidate_caches()
                # Confirm the Python hazard: attribute lookup on the parent package binds the function.
                ns = {}
                exec(
                    f'import {pkg_name}.kernels.nvidia.reduce_scatter as via_import_as\n'
                    f'from {pkg_name} import utils as via_from_parent\n',
                    ns,
                )
                self.assertFalse(isinstance(ns['via_import_as'], types.ModuleType))
                self.assertTrue(callable(ns['via_import_as']))
                self.assertFalse(isinstance(ns['via_from_parent'], types.ModuleType))
                self.assertTrue(callable(ns['via_from_parent']))

                # Shared helper resolves the actual submodule objects with their on-disk __file__.
                rs_mod = run.import_installed_module(f'{pkg_name}.kernels.nvidia.reduce_scatter')
                utils_mod = run.import_installed_module(f'{pkg_name}.utils')
                self.assertIsInstance(rs_mod, types.ModuleType)
                self.assertIsInstance(utils_mod, types.ModuleType)
                self.assertEqual(Path(rs_mod.__file__).resolve(), (nv / 'reduce_scatter.py').resolve())
                self.assertEqual(Path(utils_mod.__file__).resolve(), (pkg / 'utils.py').resolve())
                self.assertEqual(rs_mod.SENTINEL, 'rs-mod')
                self.assertEqual(utils_mod.SENTINEL, 'utils-mod')
            finally:
                sys.path.remove(str(root))
                for k in list(sys.modules):
                    if k == pkg_name or k.startswith(pkg_name + '.'):
                        del sys.modules[k]
                sys.modules.update(saved)
                importlib.invalidate_caches()

        # Non-module and file-less module rejections.
        no_file_mod = types.ModuleType('_veritile_no_file_mod')
        with patch.dict(sys.modules, {'_veritile_non_mod': lambda: None, '_veritile_no_file_mod': no_file_mod}):
            with self.assertRaisesRegex(TypeError, 'non-module'):
                run.import_installed_module('_veritile_non_mod')
            with self.assertRaisesRegex(ValueError, '__file__'):
                run.import_installed_module('_veritile_no_file_mod')
            self.assertIs(run.import_installed_module('_veritile_no_file_mod', require_file=False), no_file_mod)


if __name__ == '__main__':
    unittest.main()
