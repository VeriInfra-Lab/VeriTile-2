"""CPU-only unit tests for protocol-1 GPU batch `ks-p2p-001` (Refs #297, #296)."""
from hashlib import sha256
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
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_run = run.load_entry('harness.py::run', HERE)
verify_pinned_module = run.load_entry('harness.py::verify_pinned_module', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
expected_dst_tensors = run.load_entry('judge.py::expected_dst_tensors', HERE)
COMMIT = 'd' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _make_bundle(root, *, corrupt_payload=None, corrupt_guard=None, touch_rank1=None):
    batch = harness_request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=COMMIT, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
                     'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    })
    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        exp_dst = expected_dst_tensors(test)
        tokens = test['launch']['tokens']
        token_dim = test['launch']['token_dim']
        sm = test['launch']['sm']
        nbytes = tokens * token_dim * 2
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    raw = bytearray(exp_dst[r].data)
                    if r == 0 and tid == corrupt_payload:
                        raw[0] ^= 0xFF
                    if r == 0 and tid == corrupt_guard:
                        raw[-1] ^= 0xFF
                    if r == 1 and tid == touch_rank1:
                        raw[0] ^= 0xFF
                    dst_t = tensorfile.Tensor('bf16', exp_dst[r].shape, bytes(raw))
                    st_t = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, sm, nbytes))
                    for name, tensor in (('dst', dst_t), ('status', st_t)):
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


class KSP2P001Tests(unittest.TestCase):
    def test_batch_schema_partitions_and_input_hashes(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, harness_request())
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})
        self.assertEqual(len(batch['tests']), 4)

        by_id = {t['id']: t for t in batch['tests']}
        # short_tail: 13*65*2 = 1690 B across 8 CTAs -> ceil(1690/8)=212 (even), last CTA gets 206 (even).
        st = by_id['p2p/root55/short_tail']['launch']
        st_bytes = st['tokens'] * st['token_dim'] * 2
        st_chunk = (st_bytes + st['sm'] - 1) // st['sm']
        self.assertEqual((st_bytes, st_chunk, st_bytes - 7 * st_chunk), (1690, 212, 206))

        # split_cell_sm7: 16*64*2 = 2048 B across 7 CTAs -> ceil(2048/7)=293 (odd -> splits BF16 words).
        sp = by_id['p2p/root55/split_cell_sm7']['launch']
        sp_bytes = sp['tokens'] * sp['token_dim'] * 2
        sp_chunk = (sp_bytes + sp['sm'] - 1) // sp['sm']
        self.assertEqual((sp_bytes, sp_chunk, sp_chunk % 2), (2048, 293, 1))

        for test in batch['tests']:
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_harness_mock_execution_and_tampered_module_rejection(self):
        test = harness_request()['tests'][0]
        torch_mod = MagicMock()
        td_utils, td_p2p_k, td_p2p_l = MagicMock(), MagicMock(), MagicMock()
        td_utils.initialize_distributed.return_value = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
        src = MagicMock(shape=(64, 128))
        dst = MagicMock(shape=(68, 128))
        status_out = MagicMock(shape=(4,), device='cuda:0')

        mod_map = {
            'triton_dist.utils': td_utils,
            'triton_dist.kernels.nvidia.p2p': td_p2p_k,
            'triton_dist.layers.nvidia.p2p': td_p2p_l,
        }
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod}), \
                patch.object(harness_run.__globals__['importlib'], 'import_module', side_effect=mod_map.__getitem__), \
                patch.dict(harness_run.__globals__, verify_pinned_module=lambda *a: None):
            harness_run(0, 2, {'src': src}, {'dst': dst, 'status': status_out}, test['launch'])
        td_p2p_k.p2p_copy_kernel.warmup.assert_called_once()
        td_p2p_k.p2p_copy_kernel.__getitem__.assert_called_once_with((8,))
        td_utils.nvshmem_free_tensor_sync.assert_called_once()
        td_utils.finalize_distributed.assert_called_once()

        # Tampered installed module file must raise before any distributed call.
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / 'tampered.py'
            bad_file.write_text('# tampered\n')
            tampered_utils = SimpleNamespace(__file__=str(bad_file), initialize_distributed=MagicMock())
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod}), \
                    patch.object(harness_run.__globals__['importlib'], 'import_module', return_value=tampered_utils):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    harness_run(0, 2, {'src': src}, {'dst': dst, 'status': status_out}, test['launch'])
            tampered_utils.initialize_distributed.assert_not_called()

    def test_judge_pass_and_failure_classifications(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root)
            cli = [sys.executable, str(HERE / 'judge.py'), tmp, '--request-commit', COMMIT]
            report = json.loads(subprocess.check_output(cli, text=True))
            for tid, row in report['tests'].items():
                self.assertEqual(row['status'], 'pass', tid)
                self.assertTrue(row['bit_identical'])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, corrupt_payload='p2p/root55/normal',
                         corrupt_guard='p2p/root55/short_tail',
                         touch_rank1='p2p/root55/special')
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['p2p/root55/normal']['status'], 'value_mismatch')
            self.assertEqual(report['tests']['p2p/root55/short_tail']['status'], 'guard_overwritten')
            self.assertEqual(report['tests']['p2p/root55/special']['status'], 'rank1_footprint_violation')
            self.assertEqual(report['tests']['p2p/root55/split_cell_sm7']['status'], 'pass')

    def test_reference_matches_lean_witnesses(self):
        """Tie pure-Python `expected_dst_tensors` to concrete Lean P2P witnesses.

        References:
        1. `bench/dist/p2p/Smoke.lean:74-95` (`initial` L74-76, `seen 0x3f80` L79,
           `#guard` L82-84, `ordered_final` L90-95): rank-1 word `0x3f80` copied verbatim
           to rank 0 while guard words remain `0xffff`.
        2. `bench/dist/p2p/Partition.lean:161-172,209-215` (`copy_complete` L161-172,
           `payload = [0x4000, 0x3f80]` L209, `early_copy` L212-215): two-word payload
           copied verbatim to rank 0 and words beyond `words = 2` remain `0xffff`.
        """
        # 1. Smoke.lean:74-95 (1 payload word 0x3f80 + 1 guard word 0xffff).
        smoke_src = tensorfile.Tensor('bf16', (1, 1), struct.pack('<H', 0x3f80))
        smoke_test = {
            'launch': {'tokens': 1, 'token_dim': 1, 'guard_rows': 1},
            'inputs': [{'name': 'src', 'dtype': 'bf16', 'shape': [1, 1], 'gen': {'class': 'normal', 'seed': 1}}],
            'outputs': [{'name': 'dst', 'dtype': 'bf16', 'shape': [2, 1], 'sentinel': '0xffff'}],
        }
        with patch.object(expected_dst_tensors.__globals__['gen_inputs'], 'generate', return_value=smoke_src):
            smoke_dst = expected_dst_tensors(smoke_test)
        self.assertEqual(struct.unpack('<2H', smoke_dst[0].data), (0x3f80, 0xffff))
        self.assertEqual(struct.unpack('<2H', smoke_dst[1].data), (0xffff, 0xffff))

        # 2. Partition.lean:161-172,209-215 (2 payload words [0x4000, 0x3f80] + 1 guard row of 0xffff).
        part_src = tensorfile.Tensor('bf16', (1, 2), struct.pack('<2H', 0x4000, 0x3f80))
        part_test = {
            'launch': {'tokens': 1, 'token_dim': 2, 'guard_rows': 1},
            'inputs': [{'name': 'src', 'dtype': 'bf16', 'shape': [1, 2], 'gen': {'class': 'normal', 'seed': 2}}],
            'outputs': [{'name': 'dst', 'dtype': 'bf16', 'shape': [2, 2], 'sentinel': '0xffff'}],
        }
        with patch.object(expected_dst_tensors.__globals__['gen_inputs'], 'generate', return_value=part_src):
            part_dst = expected_dst_tensors(part_test)
        self.assertEqual(struct.unpack('<4H', part_dst[0].data), (0x4000, 0x3f80, 0xffff, 0xffff))
        self.assertEqual(struct.unpack('<4H', part_dst[1].data), (0xffff, 0xffff, 0xffff, 0xffff))

    def test_forbidden_outcome_every_test(self):
        """Corrupting payload output on EVERY entry in `batch['tests']` yields `value_mismatch`."""
        batch = harness_request()
        seen = set()
        for test in batch['tests']:
            tid = test['id']
            seen.add(tid)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_bundle(root, corrupt_payload=tid)
                report = judge_fn(root, COMMIT)
                row = report['tests'][tid]
                self.assertEqual(row['status'], 'value_mismatch', tid)
                self.assertFalse(row['bit_identical'], tid)
                self.assertGreater(row['payload_mismatches'], 0, tid)
                for other in batch['tests']:
                    if other['id'] != tid:
                        self.assertEqual(report['tests'][other['id']]['status'], 'pass', (tid, other['id']))
        self.assertEqual(
            seen,
            {
                'p2p/root55/normal',
                'p2p/root55/short_tail',
                'p2p/root55/special',
                'p2p/root55/split_cell_sm7',
            },
        )


if __name__ == '__main__':
    unittest.main()
