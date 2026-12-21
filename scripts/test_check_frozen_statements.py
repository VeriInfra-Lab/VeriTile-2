"""The frozen check against a concurrent `lake build` that deletes .olean files (#1003),
and split across Lean processes (#969) with content references resolved per program (#669).

Lake and Lean are replaced by canned output, so the tests exercise the
snapshot taken before the fingerprint program reads the .olean files and the
merge of the programs' output.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from unittest import mock

import check_frozen_statements as frozen

STATEMENT = 'VeriTile.Probe.signed'
DEFINITION = 'VeriTile.Probe.helper'
CLOSURE = 'VeriTile.Probe'  # the statement module: hashed by the fingerprint program
OUTSIDE = 'tests.lean.Other'  # built in the same tree, but not imported by any statement module


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class FixedCopies(unittest.TestCase):
    def test_private_head_sources_and_lake(self):
        from prepare_parallel_gate import prepare_check
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp, 'original')
            root.mkdir()
            def git(repo, *args):
                return subprocess.check_output(['git', *args], cwd=repo)
            git(root, 'init', '-q')
            (root / 'A.lean').write_text('def a := true\n')
            (root / '.gitignore').write_text('/.lake\n')
            git(root, 'add', 'A.lean', '.gitignore')
            git(root, '-c', 'user.name=gate', '-c', 'user.email=gate@example.invalid', 'commit', '-qm', 'fixture')
            git(root, 'checkout', '-q', '--detach')
            lake = Path(temp, 'cache')
            lake.mkdir()
            packages = Path(temp, 'packages')
            packages.mkdir()
            (packages / 'target').write_bytes(b'package')
            (packages / 'alias').symlink_to('target')
            (lake / 'packages').symlink_to('../packages', target_is_directory=True)
            build = Path(temp, 'build')
            build.mkdir()
            (build / 'A.olean').write_bytes(b'original')
            (build / 'A.trace').write_bytes(b'cached messages')
            (build / 'latest').symlink_to('A.olean')
            (lake / 'build').symlink_to(build, target_is_directory=True)
            (root / '.lake').symlink_to(lake, target_is_directory=True)
            a, b = Path(temp, 'a'), Path(temp, 'b')
            for dest in (a, b):
                prepare_check(root, dest)
                self.assertEqual(git(dest, 'rev-parse', 'HEAD'), git(root, 'rev-parse', 'HEAD'))
                self.assertEqual(git(dest, 'ls-tree', 'HEAD', 'A.lean'), git(root, 'ls-tree', 'HEAD', 'A.lean'))
                self.assertEqual((dest / 'A.lean').stat().st_mtime_ns, (root / 'A.lean').stat().st_mtime_ns)
                self.assertFalse((dest / '.lake').is_symlink())
                self.assertTrue((dest / '.lake/packages').samefile(packages))
                self.assertTrue((dest / '.lake/packages/alias').is_symlink())
                copied = dest / '.lake/build'
                self.assertFalse(copied.is_symlink())
                self.assertTrue((copied / 'latest').samefile(copied / 'A.olean'))
                self.assertTrue((copied / 'latest').is_symlink())
                self.assertEqual((copied / 'A.trace').read_bytes(), b'cached messages')
                self.assertEqual((copied / 'A.trace').stat().st_mtime_ns,
                                 (build / 'A.trace').stat().st_mtime_ns)
                self.assertFalse((copied / 'A.trace').samefile(build / 'A.trace'))
            (a / 'A.lean').write_text('def a := false\n')
            (a / '.lake/build/A.olean').write_bytes(b'changed')
            self.assertTrue(git(a, 'status', '--porcelain'))
            for untouched in (root, b):
                self.assertEqual(git(untouched, 'status', '--porcelain'), b'')
                self.assertEqual((untouched / '.lake/build/A.olean').read_bytes(), b'original')


class Tree(unittest.TestCase):
    """A build tree with one statement module and one module outside every closure."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lib = self.root / '.lake/build/lib/lean'
        for module, digest in ((CLOSURE, 1), (OUTSIDE, 2)):
            olean = self.olean(module)
            olean.parent.mkdir(parents=True, exist_ok=True)
            olean.write_bytes(module.encode())
            olean.with_suffix('.trace').write_text(json.dumps({'outputs': {'o': [f'{digest:016x}.olean']}}))
        self.tsv = self.root / 'FrozenStatements.tsv'
        self.tsv.write_text('statement\tmodule\tsha256\tsigned\n'
                            f'{STATEMENT}\t{CLOSURE}\t{sha("type")}\ttest\n')
        self.definitions = self.root / 'FrozenDefinitions.tsv'
        self.definitions.write_text(f'definition\tsha256\n{DEFINITION}\t{sha("def : body")}\n')

    def olean(self, module):
        return self.lib.joinpath(*module.split('.')).with_suffix('.olean')


class ConcurrentDeletion(Tree):
    def lake(self, command, **kwargs):
        if command[:2] == ['lake', 'env']:
            # The fingerprint program hashes only the modules the statement modules import.
            out = (f'S\t{STATEMENT}\t{CLOSURE}\ttype\n'
                   f'M\t{STATEMENT}\t{DEFINITION}\n'
                   f'D\t{DEFINITION}\tdef : body\n'
                   f'H\t{CLOSURE}\t{self.olean(CLOSURE)}\t1\n')
            return subprocess.CompletedProcess(command, 0, out, '')
        return subprocess.CompletedProcess(command, 0, '', '')

    def check(self, vanishing):
        """Run the check; `vanishing` is deleted after the listing, before its metadata is read."""
        real = frozen.identity

        def identity(olean):
            if olean == self.olean(vanishing) and olean.exists():
                olean.unlink()
            return real(olean)

        out = io.StringIO()
        argv = ['check_frozen_statements.py', '--tsv', str(self.tsv), '--definitions', str(self.definitions)]
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.object(frozen.subprocess, 'run', side_effect=self.lake), \
                mock.patch.object(frozen, 'identity', side_effect=identity), \
                mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(out):
            frozen.main()
        return out.getvalue()

    def test_vanished_file_outside_the_closure_passes(self):
        self.assertEqual(self.check(OUTSIDE),
                         '[ok] 1 frozen statement(s) and 1 definition(s) under them match their recorded fingerprints\n')
        self.assertFalse(self.olean(OUTSIDE).exists())

    def test_vanished_closure_file_fails(self):
        # The command line turns OSError, like ValueError, into [FAIL] and exit code 1.
        with self.assertRaises(OSError):
            self.check(CLOSURE)


class Shards(Tree):
    """Statement b's fingerprint and a definition under a, b and c differ from their records."""
    NAMES = ['VeriTile.Probe.a', 'VeriTile.Probe.b', 'VeriTile.Probe.c']

    def setUp(self):
        super().setUp()
        self.programs = []
        self.killed = None  # this statement's program prints its full output, then exits non-zero
        self.tsv.write_text('statement\tmodule\tsha256\tsigned\n' + ''.join(
            f'{name}\t{CLOSURE}\t{sha("old" if name.endswith("b") else name)}\ttest\n' for name in self.NAMES))
        self.definitions.write_text(f'definition\tsha256\n{DEFINITION}\t{sha("old")}\n'
                                    f'VeriTile.Probe.only_c\t{sha("def : c")}\n')

    def lake(self, command, **kwargs):
        if command[:2] != ['lake', 'env']:
            return subprocess.CompletedProcess(command, 0, '', '')
        program = Path(command[-1]).read_text()
        self.programs.append(program)
        signed = next(line for line in program.splitlines() if line.startswith('#frozenStatements '))
        out = ''
        for name in self.NAMES:
            if f'"{name}"' in signed:
                out += f'S\t{name}\t{CLOSURE}\t{name}\nM\t{name}\t{DEFINITION}\nD\t{DEFINITION}\tdef : body\n'
                if name.endswith('c'):
                    out += f'M\t{name}\tVeriTile.Probe.only_c\nD\tVeriTile.Probe.only_c\tdef : c\n'
        if program.endswith('#frozenOutputHashes\n'):
            out += f'H\t{CLOSURE}\t{self.olean(CLOSURE)}\t1\n'
        return subprocess.CompletedProcess(command, -9 if f'"{self.killed}"' in signed else 0, out, '')

    def report(self, jobs):
        self.programs.clear()
        argv = ['x', '--tsv', str(self.tsv), '--definitions', str(self.definitions), '--jobs', str(jobs)]
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.object(frozen.subprocess, 'run', side_effect=self.lake), \
                mock.patch.object(sys, 'argv', argv), self.assertRaises(ValueError) as failure:
            frozen.main()
        return str(failure.exception)

    def test_report_does_not_depend_on_the_split(self):
        serial = self.report(1)
        self.assertEqual(len(self.programs), 1)
        self.assertIn(f'{DEFINITION}: definition changed since it was recorded; affects {", ".join(self.NAMES)}',
                      serial)
        self.assertIn('VeriTile.Probe.b: statement changed since sign-off', serial)
        for jobs in (2, 3, 8):
            with self.subTest(jobs=jobs):
                self.assertEqual(self.report(jobs), serial)
                self.assertEqual(len(self.programs), 3)
                self.assertEqual(sum(p.endswith('#frozenOutputHashes\n') for p in self.programs), 1)

    def test_a_failing_program_other_than_the_first_fails(self):
        self.killed = self.NAMES[-1]
        for jobs in (1, 3):
            with self.subTest(jobs=jobs):
                report = self.report(jobs)
                self.assertTrue(report.startswith('fingerprint program' +
                                                  ('' if jobs == 1 else f' for {self.killed} (return code -9)') +
                                                  ' did not elaborate:\n'), report)



class ContentShards(Tree):
    """Private and auxiliary references, numbered differently in every program (#669).

    Each program numbers the referenced private and auxiliary constants it reaches in name
    order, so the private helper is reference 1 for a, 0 for b and 2 for c and the serial
    program: a marker index means a different constant in each program."""
    MATCH = 'VeriTile.Probe.helper.match_1'
    SECRET = '_private.VeriTile.Probe.0.VeriTile.Probe.secret'
    PROOF = 'VeriTile.Probe.only_c._proof_1'
    REACH = {'VeriTile.Probe.a': (DEFINITION, MATCH, SECRET),
             'VeriTile.Probe.b': ('VeriTile.Probe.only_b', SECRET),
             'VeriTile.Probe.c': (DEFINITION, MATCH, SECRET, 'VeriTile.Probe.only_c', PROOF)}
    KINDS = {MATCH: ('matcher', None, ['u']), SECRET: (None, 'VeriTile.Probe.secret', []),
             PROOF: ('theorem', None, [])}
    TEXTS = {DEFINITION: 'def : {MATCH} {SECRET}', MATCH: 'def : M := m', SECRET: 'def : Nat := 1',
             'VeriTile.Probe.only_b': 'def : {SECRET}', 'VeriTile.Probe.only_c': 'def : {PROOF} {SECRET}',
             PROOF: 'theorem : T'}
    NAMES = Shards.NAMES
    report = Shards.report

    def setUp(self):
        super().setUp()
        self.programs = []
        self.drift = None  # this statement's program prints another text for the shared helper
        self.tsv.write_text('statement\tmodule\tsha256\tsigned\n' + ''.join(
            f'{name}\t{CLOSURE}\t{sha("old")}\ttest\n' for name in self.NAMES))
        self.definitions.write_text(f'definition\tsha256\n{DEFINITION}\t{sha("old")}\n{self.MATCH}\t{sha("old")}\n')

    def lake(self, command, **kwargs):
        if command[:2] != ['lake', 'env']:
            return subprocess.CompletedProcess(command, 0, '', '')
        program = Path(command[-1]).read_text()
        self.programs.append(program)
        signed = next(line for line in program.splitlines() if line.startswith('#frozenStatements content ['))
        names = [name for name in self.NAMES if f'"{name}"' in signed]
        closure = sorted({c for name in names for c in self.REACH[name]})
        index = {c: str(i) for i, c in enumerate(c for c in closure if c in self.KINDS)}
        refs = {'MATCH': self.MATCH, 'SECRET': self.SECRET, 'PROOF': self.PROOF}
        mark = {key: '\ue000' + index.get(name, '?') + ';' for key, name in refs.items()}
        out = ''
        for name in names:
            out += f'S\t{name}\t{CLOSURE}\t{name} ' + mark['SECRET'] + '\n'
            out += ''.join(f'M\t{name}\t{c}\n' for c in self.REACH[name])
        for c in closure:
            if c in self.KINDS:
                out += f'K\t{c}\t{index[c]}\t{json.dumps(list(self.KINDS[c]))}\n'
        for c in closure:
            text = self.TEXTS[c] + (' drift' if c == DEFINITION and f'"{self.drift}"' in signed else '')
            out += f'D\t{c}\t' + text.format(**mark) + '\n'
        if program.endswith('#frozenOutputHashes\n'):
            out += f'H\t{CLOSURE}\t{self.olean(CLOSURE)}\t1\n'
        return subprocess.CompletedProcess(command, 0, out, '')

    def fingerprints(self, jobs):
        rows = [(name, CLOSURE, '-', 'test') for name in self.NAMES]
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.object(frozen.subprocess, 'run', side_effect=self.lake):
            return frozen.elaborate(rows, jobs)

    def test_content_report_does_not_depend_on_the_split(self):
        serial, report = self.fingerprints(1), self.report(1)
        statements, definitions, users = serial
        self.assertEqual(sorted(definitions), [DEFINITION, 'VeriTile.Probe.only_b', 'VeriTile.Probe.only_c',
                                               '_private._.0.VeriTile.Probe.secret'])
        self.assertEqual(sorted(users['_private._.0.VeriTile.Probe.secret']), self.NAMES)
        self.assertEqual(len({digest for _, digest in statements.values()}), 3)
        self.assertIn(f'{self.MATCH}: recorded, but no signed statement depends on it any more', report)
        self.assertIn('_private._.0.VeriTile.Probe.secret: not recorded, and now under ' + ', '.join(self.NAMES),
                      report)
        self.assertIn('VeriTile.Probe.b: statement changed since sign-off', report)
        self.definitions.write_text('definition\tsha256\n' + ''.join(
            f'{name}\t{digest}\n' for name, digest in sorted(definitions.items())) + f'{self.MATCH}\t{sha("old")}\n')
        report = self.report(1)
        for jobs in (2, 3, 8):
            with self.subTest(jobs=jobs):
                self.assertEqual(self.report(jobs), report)
                self.assertEqual(len(self.programs), 3)
                found = self.fingerprints(jobs)
                self.assertEqual(found[:2], serial[:2])
                self.assertEqual({k: sorted(v) for k, v in found[2].items()},
                                 {k: sorted(v) for k, v in users.items()})

    def test_two_digests_for_one_definition_fail(self):
        self.drift = self.NAMES[-1]
        self.assertEqual(len(self.fingerprints(1)), 3)  # one program: one text per definition
        for jobs in (3, 8):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(
                    ValueError, f'^{DEFINITION}: the fingerprint programs for VeriTile.Probe.a and '
                    f'VeriTile.Probe.c give it two different digests'):
                self.fingerprints(jobs)

    def conflict(self, first, second, kinds, texts, message):
        """Statement a reaches `first` and b only `second`, so no single program of the split sees both."""
        self.KINDS = {**self.KINDS, first: kinds, second: kinds}
        self.TEXTS = {**self.TEXTS, first: texts[0], second: texts[1], 'VeriTile.Probe.only_b': 'def : b'}
        self.REACH = {**self.REACH, 'VeriTile.Probe.a': (*self.REACH['VeriTile.Probe.a'], first),
                      'VeriTile.Probe.b': ('VeriTile.Probe.only_b', second)}
        for jobs in (1, 3):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(ValueError, message):
                self.fingerprints(jobs)
        self.assertEqual(len(self.programs), 4)  # the serial program, then one per statement

    def test_private_key_collision_across_programs_fails(self):
        # Same content, so the merge of digests by name cannot catch it: only the run-wide owners map does.
        self.conflict(self.SECRET, '_private.VeriTile.Other.0.VeriTile.Probe.secret',
                      (None, 'VeriTile.Probe.secret', []), ('def : Nat := 1', 'def : Nat := 1'),
                      '^conflicting private names for _private._.0.VeriTile.Probe.secret: ')

    def test_private_auxiliaries_with_one_suffix_across_programs_fail(self):
        # Auxiliaries take no row, so only the run-wide private_aux map sees the two contents.
        self.conflict('_private.VeriTile.Probe.0.VeriTile.Probe.f.match_1',
                      '_private.VeriTile.Other.0.VeriTile.Probe.f.match_1',
                      ('matcher', 'VeriTile.Probe.f.match_1', ['u']), ('def : M := m', 'def : M := n'),
                      '^conflicting private auxiliary content for VeriTile.Probe.f.match_1: ')


class HostedSkip(unittest.TestCase):
    """The hosted skip list (owner decision of 2026-12-11, list 5, item 5): listed modules and their
    signed dependents are left out and reported as skipped, never as passed."""
    HOSTED = {'VERITILE_HOSTED_SKIP': 'scripts/ci-hosted-skip.txt', 'GITHUB_ACTIONS': 'true'}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module, header in (('bench.Big', 'import Mathlib\n'),
                               ('bench.Mid', 'public import  bench.Big -- the large one\n'),
                               ('bench.Top', 'module\nimport bench.Mid\nimport Lean\n'),
                               # a line-start import inside a nested block comment, and one after the header
                               ('bench.Small', '/- old:\nimport bench.Big\n/- nested -/\nimport bench.Big -/\n'
                                               'import Mathlib\nopen Lean\nimport bench.Big\n')):
            path = self.root / (module.replace('.', '/') + '.lean')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(header + 'theorem t : True := trivial\n')
        self.listing = self.root / 'scripts/ci-hosted-skip.txt'
        self.listing.parent.mkdir()
        self.listing.write_text('# comment\nbench.Big\tneeds 30 GiB\n')

    def test_header_imports(self):
        self.assertEqual(frozen.header_imports('module\nprelude\nimport A\nimport B -- why\npublic import  C\n'
                                               'meta import all D\n/-! doc\nimport E -/\nopen F\nimport G\n'),
                         ['A', 'B', 'C', 'D'])
        # Lean accepts no import after a doc comment, so the header ends there
        for doc in ('/-! module doc -/', '/-- decl doc -/'):
            self.assertEqual(frozen.header_imports(f'import A\n{doc}\nimport B\n'), ['A'])
        self.assertEqual(frozen.header_imports('/- plain -/\nimport A\n'), ['A'])

    def test_dependents_are_skipped_through_unsigned_modules(self):
        listed, skipped = frozen.hosted_skip({'bench.Top', 'bench.Small'}, self.listing, self.root)
        self.assertEqual(listed, {'bench.Big': 'needs 30 GiB'})
        self.assertEqual(skipped, {'bench.Top': ['bench.Big']})  # bench.Small imports it only in comments

    def test_a_line_without_reason_or_module_fails(self):
        for text in ('bench.Big\n', 'bench.Gone\tno such module\n'):
            self.listing.write_text(text)
            with self.assertRaisesRegex(ValueError, '^ci-hosted-skip.txt:1: '):
                frozen.hosted_skip({'bench.Top'}, self.listing, self.root)

    def run_main(self, *flags, env=HOSTED, statements=('small.s', sha('y')), definitions=(('under.small', sha('v')),),
                 rows=None):
        tsv = self.root / 'S.tsv'
        tsv.write_text('statement\tmodule\tsha256\tsigned\n' + (rows or
                       f'big.s\tbench.Top\t{sha("x")}\tx\nsmall.s\tbench.Small\t{sha("y")}\ty\n'))
        defs = self.root / 'D.tsv'
        defs.write_text(f'definition\tsha256\nunder.big\t{sha("u")}\nunder.small\t{sha("v")}\n')
        seen = []

        def elaborate(rows, jobs):
            seen.extend(rows)
            return {statements[0]: ('bench.Small', statements[1])}, dict(definitions), {}
        out = io.StringIO()
        clean = {k: v for k, v in frozen.os.environ.items() if k not in ('VERITILE_HOSTED_SKIP', 'GITHUB_ACTIONS')}
        with mock.patch.object(frozen, 'ROOT', self.root), mock.patch.object(frozen, 'elaborate', elaborate), \
                mock.patch.dict(frozen.os.environ, {**clean, **env}, clear=True), \
                mock.patch.object(sys, 'argv', ['x', '--tsv', str(tsv), '--definitions', str(defs), *flags]), \
                contextlib.redirect_stdout(out):
            frozen.main()
        return seen, out.getvalue()

    def test_skipped_statements_are_reported_not_passed(self):
        seen, out = self.run_main()
        self.assertEqual([row[0] for row in seen], ['small.s'])
        self.assertIn('[skip] big.s (bench.Top): skipped on hosted, checked locally', out)
        self.assertIn('[skip] definition under.big: no checked statement reaches it; checked locally', out)
        self.assertIn('[ok] 1 frozen statement(s) and 1 definition(s)', out)
        self.assertIn('1 frozen statement(s) in 1 module(s) and 1 recorded definition(s) that no checked '
                      'statement reaches: skipped on hosted, checked locally, not passed', out)

    def test_flags_refuse_a_skip_list(self):
        for flag in ('--fill', '--accept-definitions'):
            with self.assertRaisesRegex(ValueError, 'need every signed module'):
                self.run_main(flag)

    def test_refused_outside_github_actions(self):
        for env in ({'VERITILE_HOSTED_SKIP': self.HOSTED['VERITILE_HOSTED_SKIP']},
                    {'VERITILE_HOSTED_SKIP': self.HOSTED['VERITILE_HOSTED_SKIP'], 'GITHUB_ACTIONS': 'false'}):
            with self.assertRaisesRegex(ValueError, 'for hosted runners only'):
                self.run_main(env=env)

    def test_only_the_guarded_list_is_accepted(self):
        # check_frozen_base.py guards scripts/ci-hosted-skip.txt only; another file would escape it
        (self.root / 'other.txt').write_text(self.listing.read_text())
        for value in ('other.txt', './scripts/ci-hosted-skip.txt', str(self.listing)):
            with self.assertRaisesRegex(ValueError, 'must be scripts/ci-hosted-skip.txt'):
                self.run_main(env={**self.HOSTED, 'VERITILE_HOSTED_SKIP': value})

    def test_no_statement_left_to_check_fails(self):
        with self.assertRaisesRegex(ValueError, 'leaves no signed statement to check'):
            self.run_main(rows=f'big.s\tbench.Top\t{sha("x")}\tx\n')

    def test_changed_reached_definition_still_fails(self):
        with self.assertRaisesRegex(ValueError, 'under.small: definition changed since it was recorded'):
            self.run_main(definitions=(('under.small', sha('changed')),))

    def test_without_the_variable_nothing_is_skipped(self):
        # Both statements go to the fingerprint program; the unreached row is the usual stale-row error.
        with self.assertRaisesRegex(ValueError, 'under.big: recorded, but no signed statement depends on it any more'):
            self.run_main(env={})

    def test_prepare_leaves_skipped_modules_out_of_the_build(self):
        import prepare_parallel_gate as prepare
        (self.root / 'documents/dist').mkdir(parents=True)
        tsv = self.root / 'documents/dist/FrozenStatements.tsv'
        tsv.write_text(f'statement\tmodule\tsha256\tsigned\nbig.s\tbench.Top\t{sha("x")}\tx\n'
                       f'small.s\tbench.Small\t{sha("y")}\ty\n')
        builds = []
        with mock.patch.object(frozen, 'ROOT', self.root), mock.patch.object(prepare, 'STATEMENTS', tsv), \
                mock.patch.object(prepare.subprocess, 'run', lambda args, **_: builds.append(args)), \
                mock.patch.object(prepare, 'prepare', lambda workspace: None), \
                mock.patch.dict(prepare.os.environ, {**self.HOSTED, 'VERITILE_REPLAY_WORKSPACE': str(self.root)}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            prepare.main()
        self.assertEqual(builds, [['lake', 'build', 'VeriTileStaging', 'veritile-run', 'InterpFamilyA1', 'bench.Small']])
        self.assertIn('[skip]   signed module bench.Top (imports bench.Big)', out.getvalue())

    def test_hosted_skip_closure_tracks_listed_skipped_and_transitive_imports(self):
        # Extend the fixture: bench.Big imports bench.Deep -> VeriTile.Core, bench.Top also imports
        # bench.Side, and unskipped bench.Small imports bench.Helper.
        for module, text in (
            ('VeriTile.Core', 'import Mathlib\ntheorem c : True := trivial\n'),
            ('bench.Deep', 'import Mathlib\nimport VeriTile.Core\ntheorem d : True := trivial\n'),
            ('bench.Big', 'import Mathlib\nimport bench.Deep\ntheorem t : True := trivial\n'),
            ('bench.Side', 'import Mathlib\ntheorem s : True := trivial\n'),
            ('bench.Top', 'module\nimport bench.Mid\nimport bench.Side\nimport Lean\ntheorem t : True := trivial\n'),
            ('bench.Helper', 'import Mathlib\ntheorem h : True := trivial\n'),
            ('bench.Small', 'import bench.Helper\ntheorem t : True := trivial\n'),
        ):
            path = self.root / (module.replace('.', '/') + '.lean')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

        closure = frozen.hosted_skip_closure({'bench.Top', 'bench.Small'}, self.listing, self.root)
        self.assertEqual(
            set(closure),
            {'VeriTile/Core.lean', 'bench/Big.lean', 'bench/Deep.lean', 'bench/Mid.lean', 'bench/Top.lean', 'bench/Side.lean'},
        )
        self.assertIn('imported by bench.Deep (in the closure)', closure['VeriTile/Core.lean'])
        self.assertNotIn('bench/Small.lean', closure)
        self.assertNotIn('bench/Helper.lean', closure)

        # Touching any file in the closure fails with a clear local-gate diagnostic.
        for path in ('VeriTile/Core.lean', 'bench/Big.lean', 'bench/Mid.lean', 'bench/Top.lean', 'bench/Deep.lean', 'bench/Side.lean'):
            with self.assertRaisesRegex(ValueError, f'(?s){path}.*local-gate'):
                frozen.check_hosted_skip_diff({'bench.Top', 'bench.Small'}, self.listing, [path], self.root)

        # Touching unskipped files passes.
        frozen.check_hosted_skip_diff(
            {'bench.Top', 'bench.Small'}, self.listing, ['bench/Small.lean', 'bench/Helper.lean', 'README.md'], self.root
        )

    def test_hosted_skip_closure_is_empty_when_listing_has_no_modules(self):
        self.listing.write_text('# comment only\n')
        self.assertEqual(frozen.hosted_skip_closure({'bench.Top', 'bench.Small'}, self.listing, self.root), {})
        frozen.check_hosted_skip_diff({'bench.Top', 'bench.Small'}, self.listing, ['bench/Big.lean'], self.root)

    def test_cli_check_pr_diff_rejects_git_diff_in_closure_and_accepts_outside(self):
        import subprocess
        git = lambda *args: subprocess.run(['git', *args], cwd=self.root, check=True, capture_output=True, text=True)
        git('init', '-q')
        git('config', 'user.email', 'test@example.invalid')
        git('config', 'user.name', 'test')
        tsv = self.root / 'S.tsv'
        tsv.write_text(f'statement\tmodule\tsha256\tsigned\nbig.s\tbench.Top\t{sha("x")}\tx\n'
                       f'small.s\tbench.Small\t{sha("y")}\ty\n')
        git('add', '.')
        git('commit', '-qm', 'base')
        base = git('rev-parse', 'HEAD').stdout.strip()

        # Commit touching only unskipped bench/Small.lean -> passes --check-pr-diff.
        (self.root / 'bench/Small.lean').write_text('import Mathlib\ntheorem t : True := trivial -- edit\n')
        git('add', 'bench/Small.lean')
        git('commit', '-qm', 'edit small')
        out = io.StringIO()
        clean = {k: v for k, v in frozen.os.environ.items() if k not in ('VERITILE_HOSTED_SKIP', 'GITHUB_ACTIONS')}
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.dict(frozen.os.environ, {**clean, **self.HOSTED}, clear=True), \
                mock.patch.object(sys, 'argv', ['x', '--tsv', str(tsv), '--check-pr-diff', base]), \
                contextlib.redirect_stdout(out):
            frozen.main()
        self.assertIn('[ok] PR diff', out.getvalue())

        # Commit touching bench/Mid.lean (in skipped closure) -> raises ValueError.
        (self.root / 'bench/Mid.lean').write_text('public import bench.Big\ntheorem t : True := trivial -- edit\n')
        git('add', 'bench/Mid.lean')
        git('commit', '-qm', 'edit mid')
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.dict(frozen.os.environ, {**clean, **self.HOSTED}, clear=True), \
                mock.patch.object(sys, 'argv', ['x', '--tsv', str(tsv), '--check-pr-diff', base]):
            with self.assertRaisesRegex(ValueError, r'(?s)bench/Mid\.lean.*local-gate'):
                frozen.main()

        # Outside GITHUB_ACTIONS=true, --check-pr-diff refuses VERITILE_HOSTED_SKIP just like normal mode.
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.dict(frozen.os.environ, {**clean, 'VERITILE_HOSTED_SKIP': self.HOSTED['VERITILE_HOSTED_SKIP']}, clear=True), \
                mock.patch.object(sys, 'argv', ['x', '--tsv', str(tsv), '--check-pr-diff', base]):
            with self.assertRaisesRegex(ValueError, 'for hosted runners only'):
                frozen.main()

    def test_cli_check_pr_diff_catches_rename_of_closure_file(self):
        import subprocess
        git = lambda *args: subprocess.run(['git', *args], cwd=self.root, check=True, capture_output=True, text=True)
        git('init', '-q')
        git('config', 'user.email', 'test@example.invalid')
        git('config', 'user.name', 'test')
        tsv = self.root / 'S.tsv'
        tsv.write_text(f'statement\tmodule\tsha256\tsigned\nbig.s\tbench.Top\t{sha("x")}\tx\n'
                       f'small.s\tbench.Small\t{sha("y")}\ty\n')
        git('add', '.')
        git('commit', '-qm', 'base')
        base = git('rev-parse', 'HEAD').stdout.strip()

        # Pure rename of a closure file must still report the old path (--no-renames) and fail.
        git('mv', 'bench/Mid.lean', 'bench/Moved.lean')
        git('commit', '-qm', 'rename mid')
        changed = frozen.changed_files_since(base, self.root)
        self.assertIn('bench/Mid.lean', changed)
        self.assertIn('bench/Moved.lean', changed)
        clean = {k: v for k, v in frozen.os.environ.items() if k not in ('VERITILE_HOSTED_SKIP', 'GITHUB_ACTIONS')}
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.dict(frozen.os.environ, {**clean, **self.HOSTED}, clear=True), \
                mock.patch.object(sys, 'argv', ['x', '--tsv', str(tsv), '--check-pr-diff', base]):
            with self.assertRaisesRegex(ValueError, r'(?s)bench/Mid\.lean.*local-gate'):
                frozen.main()

    def test_core_workflow_runs_check_pr_diff_without_paths_filter(self):
        workflow = (frozen.ROOT / '.github/workflows/core.yml').read_text()
        self.assertIn('--check-pr-diff', workflow)
        self.assertIn("github.event_name == 'pull_request'", workflow)
        # core.yml must not filter pull_request by paths, so bench/** and tests/** PRs run the check.
        self.assertNotIn('\n    paths:', workflow)

if __name__ == '__main__':
    unittest.main()
