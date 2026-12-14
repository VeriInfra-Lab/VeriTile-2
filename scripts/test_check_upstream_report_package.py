#!/usr/bin/env python3
"""Unit tests for scripts/check_upstream_report_package.py (#1705, DL-51)."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_upstream_report_package as mod


def _minimal_valid_package() -> str:
    header = (
        '# Upstream report package (test)\n\n'
        'Status: `Not sent upstream — awaiting owner decision`\n\n'
        f'> {mod.CLAIM_BOUNDARY}\n\n'
        'Provisional DL-60 classes pending `#1709`.\n\n'
    )
    sections = []
    for idx, rid in enumerate(mod.REQUIRED_IDS):
        lean_line = (
            '`demo_thm` in `demo/Proof.lean` (in `FrozenStatements.tsv`: `VeriTile.Demo.demo_thm`)'
            if idx == 0
            else 'none (documentation/reading-level only)'
        )
        cls = ('model counterexample', 'undocumented reliance', 'observed failure')[idx % 3]
        sections.append(
            f'### {rid} — Sample finding {rid}\n\n'
            f'- **Kernel & pinned source:** `kernel_{rid}` in `tutorials/sample.py:{10 + idx}`.\n'
            f'- **Reading it depends on:** D1 / D5.\n'
            f'- **Lean negative theorem:** {lean_line}\n'
            f'- **Hardware evidence:** none / not run.\n'
            f'- **Provisional DL-60 class (#1709):** `{cls}` (provisional pending `#1709`).\n'
            f'- **Owner-decision status:** Not sent upstream — awaiting owner decision\n'
            f'- **Draft issue summary & minimal reproducer:** Sample summary for {rid}.\n'
        )
    return header + '\n'.join(sections)


class UpstreamReportPackageTests(unittest.TestCase):
    def _build_fixture(self, text: str) -> tempfile.TemporaryDirectory:
        td = tempfile.TemporaryDirectory()
        root = Path(td.name)
        pkg = root / mod.PACKAGE
        pkg.parent.mkdir(parents=True, exist_ok=True)
        pkg.write_text(text, encoding='utf-8')
        lean = root / 'demo/Proof.lean'
        lean.parent.mkdir(parents=True, exist_ok=True)
        lean.write_text('theorem demo_thm : True := trivial\n', encoding='utf-8')
        frozen = root / mod.FROZEN_STATEMENTS
        frozen.write_text(
            'statement\tmodule\tsha256\tsigned\n'
            'VeriTile.Demo.demo_thm\tdemo.Proof\t00\ttest\n',
            encoding='utf-8',
        )
        return td

    def test_live_repository_package_passes(self) -> None:
        errors, stats = mod.check_package(mod.ROOT)
        self.assertEqual(errors, [])
        self.assertGreaterEqual(stats['entries'], len(mod.REQUIRED_IDS))
        self.assertGreater(stats['checked_theorems'], 0)
        self.assertEqual(sum(stats['class_counts'].values()), stats['entries'])

    def test_minimal_fixture_passes(self) -> None:
        with self._build_fixture(_minimal_valid_package()) as td:
            errors, stats = mod.check_package(Path(td))
            self.assertEqual(errors, [])
            self.assertEqual(stats['entries'], len(mod.REQUIRED_IDS))
            self.assertEqual(stats['checked_theorems'], 1)

    def test_missing_claim_boundary_fails(self) -> None:
        text = _minimal_valid_package().replace(mod.CLAIM_BOUNDARY, 'Other claim.')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('claim boundary' in e for e in errors), errors)

    def test_missing_not_sent_banner_fails(self) -> None:
        text = _minimal_valid_package().replace('Not sent upstream', 'Sent upstream')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('Not sent upstream' in e for e in errors), errors)

    def test_missing_required_row_fails(self) -> None:
        text = _minimal_valid_package().replace('### D3 —', '### D99 —')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('missing required entries: D3' in e for e in errors), errors)

    def test_duplicate_entry_fails(self) -> None:
        text = _minimal_valid_package() + (
            '\n### K1 — Duplicate\n'
            '- **Kernel & pinned source:** `dup` in `a.py:1`.\n'
            '- **Reading it depends on:** D5.\n'
            '- **Lean negative theorem:** none (documentation/reading-level only)\n'
            '- **Hardware evidence:** none / not run.\n'
            '- **Provisional DL-60 class (#1709):** `model counterexample`\n'
            '- **Owner-decision status:** Not sent upstream\n'
            '- **Draft issue summary & minimal reproducer:** dup\n'
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any("duplicate entry ID 'K1'" in e for e in errors), errors)

    def test_invalid_dl60_class_fails(self) -> None:
        text = _minimal_valid_package().replace('`model counterexample`', '`confirmed bug`', 1)
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('invalid DL-60 class' in e for e in errors), errors)

    def test_nonexistent_lean_theorem_fails(self) -> None:
        text = _minimal_valid_package().replace('`demo_thm`', '`nonexistent_thm`', 1)
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any("nonexistent Lean declaration 'nonexistent_thm'" in e for e in errors), errors)

    def test_missing_lean_file_fails(self) -> None:
        text = _minimal_valid_package().replace('`demo/Proof.lean`', '`demo/Missing.lean`', 1)
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any("missing Lean file 'demo/Missing.lean'" in e for e in errors), errors)

    def test_unlisted_frozen_statement_fails(self) -> None:
        text = _minimal_valid_package().replace('`VeriTile.Demo.demo_thm`', '`VeriTile.Demo.fake_thm`', 1)
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('FrozenStatements.tsv' in e for e in errors), errors)

    def test_missing_source_line_number_fails(self) -> None:
        text = _minimal_valid_package().replace('tutorials/sample.py:10', 'tutorials/sample.py', 1)
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('has no line reference' in e for e in errors), errors)

    def test_forbidden_local_path_fails(self) -> None:
        text = _minimal_valid_package() + '\nNote: /' + 'tmp/secret-path\n'
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('forbidden local filesystem path' in e for e in errors), errors)

    def test_forbidden_extended_local_paths_fail(self) -> None:
        cases = (
            'Note: /' + 'mnt/data/foo',
            'Note: /' + 'dev/shm/run',
            'Note: /' + 'root/keys',
            'Note: ~' + '/workspace/file',
            '~' + '/leading-line-path',
            'Path (`~' + '/quoted-path`)',
        )
        for sample in cases:
            with self.subTest(sample=sample):
                text = _minimal_valid_package() + '\n' + sample + '\n'
                with self._build_fixture(text) as td:
                    errors, _ = mod.check_package(Path(td))
                    self.assertTrue(
                        any('forbidden local filesystem path' in e for e in errors),
                        errors,
                    )

    def test_forbidden_upstream_write_command_fails(self) -> None:
        cases = (
            'gh issue create --repo ByteDance-Seed/Triton-distributed --body-file K1.md',
            'GH   PR  CREATE --title draft',
            'gh api repos/ByteDance-Seed/Triton-distributed/issues',
            'git push origin main',
            'curl -X POST https://api.github.com/repos/example/example/issues',
        )
        for cmd in cases:
            with self.subTest(cmd=cmd):
                text = _minimal_valid_package() + '\n- Run `' + cmd + '`\n'
                with self._build_fixture(text) as td:
                    errors, _ = mod.check_package(Path(td))
                    self.assertTrue(
                        any('forbidden upstream-write command' in e for e in errors),
                        errors,
                    )

    def test_main_prints_overridden_package_path(self) -> None:
        with self._build_fixture(_minimal_valid_package()) as td:
            root = Path(td)
            custom = root / 'documents/dist/CustomPackage.md'
            custom.write_text((root / mod.PACKAGE).read_text(encoding='utf-8'), encoding='utf-8')
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mod.main(['--root', str(root), '--package', str(custom)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn('[ok] documents/dist/CustomPackage.md:', out)
            self.assertNotIn(str(mod.PACKAGE), out)


if __name__ == '__main__':
    unittest.main()
