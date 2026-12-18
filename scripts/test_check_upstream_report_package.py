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
    classes = (
        'model counterexample',
        'undocumented reliance',
        'observed failure',
        'source-read defect',
    )
    by_class: dict[str, list[str]] = {c: [] for c in classes}
    summary_rows = []
    sections = []
    for idx, rid in enumerate(mod.REQUIRED_IDS):
        lean_line = (
            '`demo_thm` in `demo/Proof.lean` (in `FrozenStatements.tsv`: `VeriTile.Demo.demo_thm`)'
            if idx == 0
            else 'none (documentation/reading-level only)'
        )
        cls = classes[idx % len(classes)]
        by_class[cls].append(rid)
        summary_rows.append(
            f'| `{rid}` | `kernel_{rid}` | `tutorials/sample.py:{10 + idx}` | '
            f'Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` | `{cls}` | No | none | Not sent upstream |'
        )
        sections.append(
            f'### {rid} — Sample finding {rid}\n\n'
            f'- **Kernel & pinned source:** `kernel_{rid}` in `tutorials/sample.py:{10 + idx}`.\n'
            f'- **{mod.UPSTREAM_HEAD_FIELD}:** Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` (`tutorials/sample.py:{10 + idx}`).\n'
            f'- **Reading it depends on:** D1 / D5.\n'
            f'- **Lean negative theorem:** {lean_line}\n'
            f'- **Hardware evidence:** none / not run.\n'
            f'- **DL-60 class (#1709):** `{cls}` (signed `#1709`).\n'
            f'- **Owner-decision status:** Not sent upstream — awaiting owner decision\n'
            f'- **Draft issue summary & minimal reproducer:** Sample summary for {rid}.\n'
            f'  - *Evidence:* Formal model counterexample on fixture; not run on GPU.\n'
        )
    header = (
        '# Upstream report package (test)\n\n'
        'Status: `Not sent upstream — awaiting owner decision`\n\n'
        f'> {mod.CLAIM_BOUNDARY}\n\n'
        f'Owner list 47 item 3(c) upstream HEAD audit: `{mod.UPSTREAM_HEAD_FULL}` (`{mod.UPSTREAM_HEAD_SHORT}`).\n\n'
        'Signed DL-60 four-value classification (`#1709`, closed via `#1770`/`#1778`).\n\n'
        'Explicit do-not-report guard: DeepEP K25/K26 finding `F22` stays out per `#1798`.\n\n'
    )
    fixed_section = (
        f'## Already fixed upstream at `{mod.UPSTREAM_HEAD_SHORT}` — excluded from filing\n\n'
        '- `F26` (`T06:202`) fixed upstream.\n'
        '- `F27` (`RS:540`) fixed upstream.\n\n'
    )
    summary_table = (
        '## Summary table\n\n'
        f'| Entry | Kernel / site | Pinned source | Upstream HEAD (`{mod.UPSTREAM_HEAD_SHORT}`) | DL-60 class (`#1709`) | Signed? | Hardware | Owner status |\n'
        '| --- | --- | --- | --- | --- | --- | --- | --- |\n'
        + '\n'.join(summary_rows)
        + '\n\n'
    )
    count_lines = [
        '### Counts by DL-60 class (`#1709`)\n',
    ]
    for cls in classes:
        id_list = ', '.join(f'`{rid}`' for rid in by_class[cls])
        count_lines.append(f'- `{cls}`: **{len(by_class[cls])}** ({id_list})')
    count_lines.append(f'- **Total entries:** **{len(mod.REQUIRED_IDS)}** (fixture)\n')
    counts_block = '\n'.join(count_lines) + '\n---\n\n## Findings\n\n'
    return header + fixed_section + summary_table + counts_block + '\n'.join(sections)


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
        self.assertEqual(stats['entries'], 22)
        self.assertGreater(stats['checked_theorems'], 0)
        self.assertEqual(
            stats['class_counts'],
            {
                'model counterexample': 11,
                'undocumented reliance': 8,
                'observed failure': 1,
                'source-read defect': 2,
            },
        )
        text = (mod.ROOT / mod.PACKAGE).read_text(encoding='utf-8')
        self.assertIn('#1797', text)
        self.assertIn('#1798', text)
        self.assertIn('F22', text)
        self.assertIn('F26', text)
        self.assertIn('F27', text)
        self.assertIn(mod.UPSTREAM_HEAD_FULL, text)
        self.assertIn('owner list 39 item 8', text)
        self.assertIn('owner list 47 item 3', text.lower())
        self.assertNotIn('provisional', text.lower())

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

    def test_missing_upstream_head_header_fails(self) -> None:
        text = _minimal_valid_package().replace(mod.UPSTREAM_HEAD_FULL, '0000000000000000000000000000000000000000')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('audited upstream HEAD' in e for e in errors), errors)

    def test_missing_fixed_upstream_exclusion_fails(self) -> None:
        text = _minimal_valid_package().replace('- `F26` (`T06:202`) fixed upstream.\n', '')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any("missing 'F26' exclusion" in e for e in errors), errors)

    def test_missing_upstream_head_field_fails(self) -> None:
        text = _minimal_valid_package().replace(
            f'- **{mod.UPSTREAM_HEAD_FIELD}:** Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` (`tutorials/sample.py:10`).\n',
            '',
            1,
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any(mod.UPSTREAM_HEAD_FIELD in e for e in errors), errors)

    def test_fork_relative_link_in_draft_fails(self) -> None:
        text = _minimal_valid_package().replace(
            'Sample summary for K1.',
            'Sample summary for K1 ([fix](../../bench/dist/fix.py)).',
            1,
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('fork-internal relative link' in e for e in errors), errors)

    def test_missing_evidence_line_in_bug_table_draft_fails(self) -> None:
        text = _minimal_valid_package().replace(
            '  - *Evidence:* Formal model counterexample on fixture; not run on GPU.\n',
            '',
            1,
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('missing `*Evidence:*` line' in e for e in errors), errors)

    def test_missing_required_row_fails(self) -> None:
        text = _minimal_valid_package().replace('### D3 —', '### D99 —')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('missing required entries: D3' in e for e in errors), errors)

    def test_duplicate_entry_fails(self) -> None:
        text = _minimal_valid_package() + (
            '\n### K1 — Duplicate\n'
            '- **Kernel & pinned source:** `dup` in `a.py:1`.\n'
            f'- **{mod.UPSTREAM_HEAD_FIELD}:** Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` (`a.py:1`).\n'
            '- **Reading it depends on:** D5.\n'
            '- **Lean negative theorem:** none (documentation/reading-level only)\n'
            '- **Hardware evidence:** none / not run.\n'
            '- **DL-60 class (#1709):** `model counterexample`\n'
            '- **Owner-decision status:** Not sent upstream\n'
            '- **Draft issue summary & minimal reproducer:** dup\n'
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any("duplicate entry ID 'K1'" in e for e in errors), errors)

    def test_invalid_dl60_class_fails(self) -> None:
        text = _minimal_valid_package().replace(
            '- **DL-60 class (#1709):** `model counterexample`',
            '- **DL-60 class (#1709):** `confirmed bug`',
            1,
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('invalid DL-60 class' in e for e in errors), errors)

    def test_stale_provisional_wording_fails(self) -> None:
        cases = (
            'Provisional DL-60 class (`#1709`)',
            'provisional pending `#1709`',
            'pending #1709',
            '### Provisional counts by DL-60 class',
        )
        for sample in cases:
            with self.subTest(sample=sample):
                text = _minimal_valid_package() + '\nNote: ' + sample + '\n'
                with self._build_fixture(text) as td:
                    errors, _ = mod.check_package(Path(td))
                    self.assertTrue(
                        any('stale provisional DL-60 wording' in e for e in errors),
                        errors,
                    )

    def test_missing_f22_guard_fails(self) -> None:
        text = _minimal_valid_package().replace('`F22` stays out per `#1798`', 'no exclusion')
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(any('F22 / #1798' in e for e in errors), errors)

    def test_forbidden_excluded_entry_fails(self) -> None:
        for fid in ('K25', 'K26', 'F22', 'F26', 'F27'):
            with self.subTest(entry=fid):
                text = _minimal_valid_package() + (
                    f'\n### {fid} — Excluded finding\n'
                    '- **Kernel & pinned source:** `dispatch_main` in `dispatch.py:432`.\n'
                    f'- **{mod.UPSTREAM_HEAD_FIELD}:** Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` (`dispatch.py:432`).\n'
                    '- **Reading it depends on:** E-CU2.\n'
                    '- **Lean negative theorem:** none (documentation/reading-level only)\n'
                    '- **Hardware evidence:** none / not run.\n'
                    '- **DL-60 class (#1709):** `undocumented reliance`\n'
                    '- **Owner-decision status:** Not sent upstream\n'
                    '- **Draft issue summary & minimal reproducer:** excluded\n'
                )
                with self._build_fixture(text) as td:
                    errors, _ = mod.check_package(Path(td))
                    self.assertTrue(
                        any(f'forbidden excluded entry {fid!r}' in e for e in errors),
                        errors,
                    )

    def test_summary_table_class_mismatch_fails(self) -> None:
        text = _minimal_valid_package().replace(
            f'| `K1` | `kernel_K1` | `tutorials/sample.py:10` | Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` | `model counterexample` |',
            f'| `K1` | `kernel_K1` | `tutorials/sample.py:10` | Unfixed at `{mod.UPSTREAM_HEAD_SHORT}` | `undocumented reliance` |',
            1,
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(
                any("Summary table class for 'K1'" in e for e in errors),
                errors,
            )

    def test_counts_section_mismatch_fails(self) -> None:
        n_req = len(mod.REQUIRED_IDS)
        text = _minimal_valid_package().replace(
            f'- **Total entries:** **{n_req}**',
            f'- **Total entries:** **{n_req + 1}**',
            1,
        )
        with self._build_fixture(text) as td:
            errors, _ = mod.check_package(Path(td))
            self.assertTrue(
                any(f'Total entries={n_req + 1}' in e for e in errors),
                errors,
            )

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
        text = _minimal_valid_package().replace(
            '- **Kernel & pinned source:** `kernel_K1` in `tutorials/sample.py:10`.',
            '- **Kernel & pinned source:** `kernel_K1` in `tutorials/sample.py`.',
            1,
        )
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
