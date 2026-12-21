"""Repo-wide validation of `modules.json` SHA-256 pins across all GPU batches (Refs #2362).

Verifies every `experiments/interp_gpu/batches/*/modules.json`:
1. Format: every module (and checkout-file) digest is strictly 64 lowercase hex characters.
2. Source hashing rule: matches the exact byte-for-byte SHA-256 rule used by `gpurun`
   (`scripts/gpurun/dist.py:tilescale_a07`) and every batch harness's `verify_pinned_module`
   (`hashlib.sha256(Path(path).read_bytes()).hexdigest()`).
3. Authoritative revision pins: every active batch pinning TileScale
   `71e71457d40ed6e6a2dad297936bfdbff21d104b` matches the authoritative module SHA-256 digests
   computed from `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` (and agrees across
   all batches sharing a commit). When a TileScale checkout is available via `TILESCALE_CHECKOUT`
   or an installed `tilelang` package at the matching commit, the live `.py` / `__init__.py`
   source files are also hashed directly and checked against `modules.json`.
4. Manifest pin consistency: every `batch.json` that pins `modules_sha256` or
   `host["modules.json"]` matches `sha256(modules.json)`.
5. Frozen superseded batches: the four announced failed `-001` batches from `#2351`, `#2352`,
   `#2358`, and `#2360` are immutable and listed explicitly in `SUPERSEDED_FAILED_BATCHES`;
   each is verified to have an active, passing `-002` superseding batch with
   `batch.json["supersedes"] == old_id`.
"""
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest

BATCHES = Path(__file__).resolve().parent
ROOT = BATCHES.parents[2]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from gpurun import run  # noqa: E402

SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
COMMIT_RE = re.compile(r'^[0-9a-f]{40}$')

TILESCALE_71E71457_COMMIT = '71e71457d40ed6e6a2dad297936bfdbff21d104b'

# Authoritative raw-byte SHA-256 digests of Python module sources in
# `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, cross-verified against the
# H800-passing `tilescale-mutants-001` and `litmus-tilescale-001` batches.
TILESCALE_71E71457_MODULE_SHA256 = {
    'tilelang': '5328d04ef39cb0122bb2db6ba02107e29e47c103c96ed1b9fc3a5bb06ace83ef',
    'tilelang.jit': '4b5651fa831a5064828203cca88bf0d972ef55c40e6174fe1d3a5fdcbd36c805',
    'tilelang.distributed': '3040c848a1e351448f234e37676994330748abfc1d2f697baec9d3526983298e',
    'tilelang.distributed.allocator': '1bde776aebad0d4b9eebbb95301b9886cd2eba982d79b30981e6de644c69a0e0',
    'tilelang.distributed.bench': '77625f1eab62475f327acda3f6b3fd9bbc5cdb6e8793a813be5ccfe362be9038',
    'tilelang.distributed.host': '77c18c9846db249042050225750410b38b861775d11a5fc55fae7463707c57fd',
    'tilelang.distributed.shared_memory': '19e12f12d498924b493dc3edcb2f35fa600db5e3af38bc7a7f2be11b76760f45',
    'tilelang.distributed.tensor': 'e5358c0a3f014b10181e8708e9c523e400e0f17cb4fe378118bbc497309bf1de',
    'tilelang.distributed.topology': 'd43d4a7a169b4e3e0b486a74d2dcca8c457f47108362d1bea4ec023e3725eb93',
    'tilelang.utils.tensor': 'f5ce426969730959dbeaafc2fbe4fe962b0634fe1705b7aaac36cecc8a0e9507',
    'tilelang.utils.target': '6b0f508cd69b60f931d0e28357e3b3be4982ee2c2412c0aed3af9a5b6ded5a99',
    'tilelang.language': 'ff2ece491a52c0b2d9dd896d54129913f06babe86bde018a7deaf0643cb3b36c',
    'tilelang.language.distributed': 'b36c979a26461bb833b593ca572648705fa638e8218cf929e44374f1bffd15ec',
    'tilelang.language.distributed.common': '95a659d13a9797f9827393a21bfc3a11350c92f8dd045ad63d6fb08e47537866',
    'tilelang.language.distributed.comm': '287f518a6e6387e23291cfc9ada1e34adbbbb68303c2cbfdf5248a1fd1fb84a2',
    'tilelang.language.distributed.sync': 'a4355b3929b4d33e4b4ed20ec649823b660f9c17ca77ebd2f1634df3594001a6',
}

CANONICAL_BY_COMMIT = {
    TILESCALE_71E71457_COMMIT: TILESCALE_71E71457_MODULE_SHA256,
}

# Immutable announced failed batches from #2351, #2352, #2358, #2360 mapped to their
# superseding -002 batches (#2362). These directories cannot be edited after GPU publication.
SUPERSEDED_FAILED_BATCHES = {
    'ks-gemm-rs-001': 'ks-gemm-rs-002',
    'ks-allgather-gemm-001': 'ks-allgather-gemm-002',
    'ks-ag-group-gemm-001': 'ks-ag-group-gemm-002',
    'tilescale-moe-001': 'tilescale-moe-002',
}


def hash_source_file(path):
    """Hash a module or manifest file by the exact rule used by gpurun and batch harnesses."""
    return sha256(Path(path).read_bytes()).hexdigest()


def resolve_module_source(checkout_root, module_name):
    """Locate the Python source file for `module_name` inside a TileScale checkout root."""
    rel = Path(*module_name.split('.'))
    for candidate in (checkout_root / f'{rel}.py', checkout_root / rel / '__init__.py'):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'module {module_name!r} not found under {checkout_root}')


def parse_modules_json(path):
    """Parse either flat `{mod: sha256}` or nested `{tilescale_commit, modules, checkout_files}`."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not data:
        raise ValueError(f'{path}: modules.json must be a non-empty JSON object')
    if 'modules' in data and isinstance(data['modules'], dict):
        commit = data.get('tilescale_commit')
        if not isinstance(commit, str) or not COMMIT_RE.fullmatch(commit):
            raise ValueError(f'{path}: invalid tilescale_commit {commit!r}')
        checkout_files = data.get('checkout_files', {})
        if not isinstance(checkout_files, dict):
            raise ValueError(f'{path}: checkout_files must be a JSON object')
        return commit, data['modules'], checkout_files
    return None, data, {}


def infer_batch_tilescale_commit(batch_dir, parsed_commit):
    """Determine the TileScale commit pinned by a batch from modules.json or batch.json."""
    if parsed_commit is not None:
        return parsed_commit
    batch_json = batch_dir / 'batch.json'
    if batch_json.is_file():
        batch = json.loads(batch_json.read_text(encoding='utf-8'))
        for test in batch.get('tests', []):
            launch = test.get('launch', {})
            for key in ('tilescale', 'tilescale_commit'):
                val = launch.get(key)
                if isinstance(val, str) and COMMIT_RE.fullmatch(val):
                    return val
        if batch.get('requires', {}).get('env') == 'tilescale':
            return TILESCALE_71E71457_COMMIT
    return None


def validate_modules_json(
    modules_path,
    *,
    commit=None,
    canonical_by_commit=CANONICAL_BY_COMMIT,
    checkout_root=None,
):
    """Validate format, authoritative commit pins, and optional live source-tree hashes."""
    modules_path = Path(modules_path)
    parsed_commit, modules, checkout_files = parse_modules_json(modules_path)
    effective_commit = commit or parsed_commit
    if not modules:
        raise ValueError(f'{modules_path}: module map is empty')

    for name, digest in modules.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f'{modules_path}: invalid module name {name!r}')
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError(
                f'{modules_path}: pin for {name!r} is not 64 lowercase hex characters: {digest!r}'
            )

    for rel_path, digest in checkout_files.items():
        if not isinstance(rel_path, str) or not rel_path:
            raise ValueError(f'{modules_path}: invalid checkout file path {rel_path!r}')
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError(
                f'{modules_path}: checkout_files pin for {rel_path!r} is not 64 lowercase hex characters: {digest!r}'
            )

    if effective_commit and effective_commit in canonical_by_commit:
        canonical = canonical_by_commit[effective_commit]
        for name, digest in modules.items():
            if name in canonical and canonical[name] != digest:
                raise ValueError(
                    f'{modules_path}: pin mismatch for {name!r} at {effective_commit}: '
                    f'expected {canonical[name]}, got {digest}'
                )

    if checkout_root is not None:
        checkout_root = Path(checkout_root)
        for name, digest in modules.items():
            src = resolve_module_source(checkout_root, name)
            actual = hash_source_file(src)
            if actual != digest:
                raise ValueError(
                    f'{modules_path}: source SHA-256 mismatch for {name!r} ({src}): '
                    f'expected {digest}, got {actual}'
                )
        for rel_path, digest in checkout_files.items():
            src = checkout_root / rel_path
            if not src.is_file():
                raise FileNotFoundError(f'{modules_path}: checkout file {src} not found')
            actual = hash_source_file(src)
            if actual != digest:
                raise ValueError(
                    f'{modules_path}: checkout file SHA-256 mismatch for {rel_path!r}: '
                    f'expected {digest}, got {actual}'
                )

    return effective_commit, modules, checkout_files


def _discover_installed_tilescale_root():
    """Return a local TileScale checkout root if configured via env or installed in Python."""
    env_root = os.environ.get('TILESCALE_CHECKOUT')
    if env_root:
        root = Path(env_root)
        if (root / 'tilelang' / '__init__.py').is_file():
            return root
    try:
        mod = importlib.import_module('tilelang')
    except Exception:
        return None
    mod_file = getattr(mod, '__file__', None)
    if mod_file and Path(mod_file).is_file():
        return Path(mod_file).resolve().parents[1]
    return None


class ModulesJsonPinTests(unittest.TestCase):
    def test_every_active_batch_modules_json_is_valid_and_consistent(self):
        discovered = sorted(BATCHES.glob('*/modules.json'))
        self.assertGreaterEqual(len(discovered), 12)

        by_commit = {}
        checked_active = []
        installed_root = _discover_installed_tilescale_root()
        installed_init_sha = (
            hash_source_file(installed_root / 'tilelang' / '__init__.py')
            if installed_root is not None
            else None
        )

        for mod_path in discovered:
            batch_dir = mod_path.parent
            batch_id = batch_dir.name
            if batch_id in SUPERSEDED_FAILED_BATCHES:
                continue

            parsed_commit, _mods, _cf = parse_modules_json(mod_path)
            commit = infer_batch_tilescale_commit(batch_dir, parsed_commit)
            checkout_root = None
            if installed_root is not None and commit in CANONICAL_BY_COMMIT:
                if installed_init_sha == CANONICAL_BY_COMMIT[commit]['tilelang']:
                    checkout_root = installed_root

            eff_commit, modules, _checkout_files = validate_modules_json(
                mod_path,
                commit=commit,
                checkout_root=checkout_root,
            )
            checked_active.append(batch_id)

            # Check cross-batch consistency for every commit that appears across multiple batches.
            if eff_commit is not None:
                seen = by_commit.setdefault(eff_commit, {})
                for name, digest in modules.items():
                    if name in seen:
                        self.assertEqual(
                            digest,
                            seen[name],
                            f'{batch_id}: {name} differs from other {eff_commit} batches',
                        )
                    else:
                        seen[name] = digest

            # Verify batch.json's own modules.json SHA-256 pin matches the file bytes on disk.
            batch_json = batch_dir / 'batch.json'
            if batch_json.is_file():
                batch = json.loads(batch_json.read_text(encoding='utf-8'))
                actual_manifest_sha = hash_source_file(mod_path)
                for test in batch.get('tests', []):
                    launch = test.get('launch', {})
                    if 'modules_sha256' in launch:
                        self.assertEqual(
                            launch['modules_sha256'],
                            actual_manifest_sha,
                            f'{batch_id} test {test["id"]}: modules_sha256 drift',
                        )
                    host = launch.get('host')
                    if isinstance(host, dict) and 'modules.json' in host:
                        self.assertEqual(
                            host['modules.json'],
                            actual_manifest_sha,
                            f'{batch_id} test {test["id"]}: host["modules.json"] drift',
                        )

        for required_active in (
            'tilescale-mutants-001',
            'litmus-tilescale-001',
            'ks-gemm-rs-002',
            'ks-gemm-rs-003',
            'ks-gemm-rs-004',
            'ks-allgather-gemm-002',
            'ks-ag-group-gemm-002',
            'tilescale-moe-002',
            'tilescale-moe-004',
            'tilescale-moe-005',
            'tilescale-moe-ar-001',
            'tilescale-moe-ar-002',
            'deepep-barrier-exit-acquire-litmus-001',
            'deepep-k23-barrier-exit-acquire-001',
        ):
            self.assertIn(required_active, checked_active)

    def test_superseded_failed_batches_have_valid_002_replacements(self):
        for old_id, new_id in SUPERSEDED_FAILED_BATCHES.items():
            old_dir = BATCHES / old_id
            new_dir = BATCHES / new_id
            self.assertTrue((old_dir / 'modules.json').is_file(), old_id)
            self.assertTrue((new_dir / 'modules.json').is_file(), new_id)

            # Frozen failed -001 batch must genuinely fail strict validation.
            with self.assertRaises(ValueError, msg=f'{old_id} unexpectedly passed strict validation'):
                validate_modules_json(old_dir / 'modules.json', commit=TILESCALE_71E71457_COMMIT)

            # Superseding -002 batch must declare `supersedes == old_id` and pass strict validation.
            new_batch = run.load_batch(new_dir)
            self.assertEqual(new_batch['supersedes'], old_id)
            validate_modules_json(new_dir / 'modules.json', commit=TILESCALE_71E71457_COMMIT)

    def test_rejects_malformed_and_mutated_pins_and_source_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / 'tilelang' / 'distributed'
            pkg.mkdir(parents=True)
            init_py = root / 'tilelang' / '__init__.py'
            host_py = pkg / 'host.py'
            init_py.write_bytes(b'# tilelang init\n')
            host_py.write_bytes(b'def init_dist():\n    return 0\n')

            good_pins = {
                'tilelang': hash_source_file(init_py),
                'tilelang.distributed.host': hash_source_file(host_py),
            }
            mod_json = root / 'modules.json'
            mod_json.write_text(json.dumps(good_pins, indent=2) + '\n', encoding='utf-8')

            # Clean match passes.
            validate_modules_json(mod_json, checkout_root=root, canonical_by_commit={})

            # 1. 63-char truncated hash fails.
            bad_63 = dict(good_pins, **{'tilelang.distributed.host': good_pins['tilelang.distributed.host'][:-1]})
            mod_json.write_text(json.dumps(bad_63), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '64 lowercase hex'):
                validate_modules_json(mod_json, checkout_root=root, canonical_by_commit={})

            # 2. 65-char overlong hash fails.
            bad_65 = dict(good_pins, **{'tilelang.distributed.host': good_pins['tilelang.distributed.host'] + '0'})
            mod_json.write_text(json.dumps(bad_65), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '64 lowercase hex'):
                validate_modules_json(mod_json, checkout_root=root, canonical_by_commit={})

            # 3. Uppercase hex character fails.
            bad_upper = dict(good_pins, **{'tilelang.distributed.host': good_pins['tilelang.distributed.host'].upper()})
            mod_json.write_text(json.dumps(bad_upper), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '64 lowercase hex'):
                validate_modules_json(mod_json, checkout_root=root, canonical_by_commit={})

            # 4. Swapped two hex digits (valid 64-char hex, wrong digest) fails against source checkout.
            h = good_pins['tilelang.distributed.host']
            swapped = ('1' if h[0] == '0' else '0') + h[1:]
            bad_swap = dict(good_pins, **{'tilelang.distributed.host': swapped})
            mod_json.write_text(json.dumps(bad_swap), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'source SHA-256 mismatch'):
                validate_modules_json(mod_json, checkout_root=root, canonical_by_commit={})

            # 5. Canonical commit mismatch fails even without a checkout on disk.
            mod_json.write_text(json.dumps(bad_swap), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'pin mismatch'):
                validate_modules_json(
                    mod_json,
                    commit='a' * 40,
                    canonical_by_commit={'a' * 40: good_pins},
                )

            # 6. Single-byte source mutation fails even when modules.json is untouched.
            mod_json.write_text(json.dumps(good_pins), encoding='utf-8')
            host_py.write_bytes(b'def init_dist():\n    return 1\n')
            with self.assertRaisesRegex(ValueError, 'source SHA-256 mismatch'):
                validate_modules_json(mod_json, checkout_root=root, canonical_by_commit={})

    def test_002_harnesses_use_identical_source_hashing_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / 'sample_mod.py'
            sample.write_bytes(b'x = 42\n')
            digest = hash_source_file(sample)
            fake_mod = SimpleNamespace(__file__=str(sample))
            mutated_digest = ('1' if digest[0] == '0' else '0') + digest[1:]

            for batch_id in (
                'ks-gemm-rs-002',
                'ks-gemm-rs-003',
                'ks-gemm-rs-004',
                'ks-allgather-gemm-002',
                'ks-ag-group-gemm-002',
                'tilescale-moe-002',
                'tilescale-moe-004',
                'tilescale-moe-005',
                'tilescale-moe-ar-001',
                'tilescale-moe-ar-002',
            ):
                verify_fn = run.load_entry('harness.py::verify_pinned_module', BATCHES / batch_id)
                verify_fn(fake_mod, digest, 'sample_mod')
                with self.assertRaises(ValueError, msg=batch_id):
                    verify_fn(fake_mod, mutated_digest, 'sample_mod')


if __name__ == '__main__':
    unittest.main()
