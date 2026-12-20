"""CPU-only unit tests for `tilescale-moe-002` and paired judging with `tilescale-moe-xfe-001` (Refs #197, #2362, K-M.18)."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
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
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_ref = run.load_entry('judge.py::reference_outputs', HERE)
ts_markdown = run.load_entry('judge.py::format_markdown', HERE)
CROSS_FRONTEND_PAIRS = run.load_entry('judge.py::CROSS_FRONTEND_PAIRS', HERE)

xfe_request = run.load_entry('harness.py::request', XFE_DIR)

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


def _corrupt_any_tensor(tensor):
    if tensor.dtype == 'bf16':
        return _corrupt_bf16_large(tensor)
    if tensor.dtype == 'int32':
        n = tensorfile.count(tensor.shape)
        vals = list(struct.unpack(f'<{n}i', tensor.data))
        vals[0] = vals[0] + 7
        return tensorfile.Tensor('int32', tensor.shape, struct.pack(f'<{n}i', *vals))
    raise AssertionError(f'unexpected dtype: {tensor.dtype}')


def _bf16_to_floats(tensor):
    n = tensorfile.count(tensor.shape)
    bits = struct.unpack(f'<{n}H', tensor.data)
    return [struct.unpack('<f', struct.pack('<I', (b & 0xFFFF) << 16))[0] for b in bits]


def _i32_to_ints(tensor):
    n = tensorfile.count(tensor.shape)
    return list(struct.unpack(f'<{n}i', tensor.data))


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


class TileScaleMoE002Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts_batch = ts_request()
        cls.td_batch = xfe_request()
        cls.ts_refs = {
            t['id']: ts_ref(t, use_mutated=t['launch'].get('variant') in ('wrong_slot', 'wrong_expert', 'wrong_splits'))
            for t in cls.ts_batch['tests']
        }
        cls.td_refs = {
            t['id']: ts_ref(t, use_mutated=False)
            for t in cls.td_batch['tests']
        }

    def test_schema_gpurun_validation_and_input_hashes(self):
        loaded_ts = run.load_batch(HERE)
        self.assertEqual(loaded_ts, self.ts_batch)
        self.assertEqual(loaded_ts['batch_id'], 'tilescale-moe-002')
        self.assertEqual(loaded_ts['supersedes'], 'tilescale-moe-001')
        dist.check_request(loaded_ts)
        self.assertEqual(loaded_ts['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})
        self.assertEqual(len(loaded_ts['tests']), 11)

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

    def test_byte_identical_input_and_output_alignment(self):
        td_by_id = {t['id']: t for t in self.td_batch['tests']}
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        self.assertEqual(len(CROSS_FRONTEND_PAIRS), 9)

        for td_id, ts_id, _mode, _rel in CROSS_FRONTEND_PAIRS:
            td_test = td_by_id[td_id]
            ts_test = ts_by_id[ts_id]
            self.assertEqual(td_test['inputs'], ts_test['inputs'], f'input drift: {td_id} vs {ts_id}')
            td_outs = {s['name']: s for s in td_test['outputs'] if s['name'] != 'topology'}
            ts_outs = {s['name']: s for s in ts_test['outputs'] if s['name'] != 'topology'}
            self.assertEqual(td_outs, ts_outs, f'output spec drift: {td_id} vs {ts_id}')

        for neg_id in (
            'all_to_all_single_2d/negative_wrong_slot',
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

    def test_tilescale_harness_mock_execution_and_tamper_rejection(self):
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        torch_mod = MagicMock()
        torch_mod.bfloat16 = 'bf16'
        torch_mod.int32 = 'i32'
        torch_mod.float32 = 'f32'
        dist_mod = MagicMock()
        torch_mod.distributed = dist_mod
        tilelang_mod = MagicMock()
        host_mod = MagicMock()
        topo_mod = MagicMock()
        host_mod.init_dist.return_value = (0, 2, 'group')
        topo_mod.has_fullmesh_nvlink.return_value = True

        cases = (
            (
                'all_to_all_single_2d/exact',
                {'tokens': MagicMock(shape=(2, 8, 128))},
                {'output': MagicMock(shape=(16, 128)), 'topology': MagicMock(shape=(4,), device='cuda:0')},
            ),
            (
                'moe_reduce_rs/exact',
                {'x_logical': MagicMock(shape=(2, 8, 2, 64)), 'w_logical': MagicMock(shape=(2, 4, 64, 8))},
                {'output': MagicMock(shape=(256, 128)), 'topology': MagicMock(shape=(4,), device='cuda:0')},
            ),
            (
                'all_to_all_vdev_2d_offset/exact_flat',
                {'send_data': MagicMock(shape=(2, 4, 64))},
                {
                    'recv_data': MagicMock(shape=(16, 64)),
                    'local_split_offset': MagicMock(shape=(4,)),
                    'out_splits': MagicMock(shape=(4,)),
                    'topology': MagicMock(shape=(4,), device='cuda:0'),
                },
            ),
        )
        fake_mod = MagicMock()
        for tid, ins, outs in cases:
            test = ts_by_id[tid]
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                    patch.dict(
                        ts_run.__globals__,
                        runtime=lambda: (tilelang_mod, host_mod, topo_mod),
                        _load_source_module=lambda *a: fake_mod,
                    ):
                ts_run(0, 2, ins, outs, test['launch'])
            tilelang_mod.get_allocator.return_value.close.assert_called()
            dist_mod.destroy_process_group.assert_called()

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.py'
            bad.write_text('# tampered\n')
            test = ts_by_id['all_to_all_single_2d/exact']
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                    patch.object(
                        ts_run.__globals__['importlib'],
                        'import_module',
                        side_effect=lambda name: SimpleNamespace(__name__=name, __file__=str(bad)),
                    ):
                with self.assertRaisesRegex(ValueError, 'does not match TileScale'):
                    ts_run(
                        0, 2,
                        {'tokens': MagicMock(shape=(2, 8, 128))},
                        {'output': MagicMock(shape=(16, 128)), 'topology': MagicMock(shape=(4,), device='cuda:0')},
                        test['launch'],
                    )

    def test_judge_standalone_paired_cli_and_markdown_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            ts_report = ts_judge(ts_root, COMMIT_TS)
            self.assertTrue(ts_report['passed'])
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/exact']['status'], 'pass')
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/negative_wrong_slot']['status'], 'expected_mismatch')
            self.assertEqual(ts_report['tests']['moe_reduce_rs/negative_wrong_expert']['status'], 'expected_mismatch')
            self.assertEqual(ts_report['tests']['all_to_all_vdev_2d_offset/negative_wrong_splits']['status'], 'expected_mismatch')
            self.assertEqual(ts_report['tests']['all_to_all_single_2d/negative_drop_wait']['status'], 'no_trigger')

            cli = [
                sys.executable, str(HERE / 'judge.py'), str(ts_root),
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
            self.assertIn('tilescale-moe-002` vs `tilescale-moe-xfe-001', md)
            self.assertIn('d1_all_to_all_single_2d/exact', md)
            self.assertIn('d4_moe_reduce_rs/normal', md)
            self.assertIn('d2_all_to_all_vdev_2d_offset/exact_flat', md)
            self.assertIn('expected_mismatch', md)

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
                         a8_fail_test='all_to_all_single_2d/exact', refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)
            report = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertFalse(report['passed'])
            row = report['tests']['all_to_all_single_2d/exact']
            self.assertEqual(row['status'], 'a8_violation')
            self.assertEqual(row['classification'], 'a8_violation')
            self.assertTrue(any('0->1' in msg for msg in row['a8_failures']))

    def test_reference_matches_lean_witnesses(self):
        """Tie pure-Python `reference_outputs` for all 3 MoE kernels to concrete Lean witnesses."""
        gen_mod = ts_ref.__globals__['gen_inputs']

        # 1. `all_to_all_single_2d`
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
        """F2: every row (11) and non-topology output (17) rejects forbidden outcomes standalone and paired."""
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

                if variant in ('wrong_slot', 'wrong_expert', 'wrong_splits'):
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

                elif variant in ('drop_wait', 'drop_peer_wait'):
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

        self.assertEqual(len(checked_all_rows), 11)
        self.assertEqual(len(checked_det_negatives), 3)
        self.assertEqual(len(checked_obs_negatives), 2)
        self.assertEqual(len(checked_positive_outputs), 10)


if __name__ == '__main__':
    unittest.main()
