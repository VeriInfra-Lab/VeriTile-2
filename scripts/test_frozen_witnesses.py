"""Drive the gate's CLI against a real, isolated Lake package."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent
LEGACY = 'VeriTile.Interp.bridge_exec'
PROBE = 'Witness.appendLength'
HEADER = 'statement\twitness theorem\tmodule\tnote\n'
SIGNED = 'statement\tmodule\tsha256\tsigned\n'


class WitnessGate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'scripts').mkdir()
        for name in ('check_frozen_witnesses.py', 'check_frozen_statements.py'):
            shutil.copyfile(SCRIPTS / name, self.root / 'scripts' / name)
        self.pending()
        self.pending(name='SELF_WITNESSED')
        self.prop_exempt()
        ledger = self.root / 'documents/dist'
        ledger.mkdir(parents=True)
        self.statements = ledger / 'FrozenStatements.tsv'
        self.witnesses = ledger / 'FrozenWitnesses.tsv'
        self.statements.write_text(SIGNED + LEGACY + '\tWitness\t-\tfixture\n' + PROBE + '\tWitness\t-\tfixture\n')
        self.legacy = LEGACY + '\tEXEMPT\t-\tCensus predates a successful named copy example.\n'
        self.row = PROBE + '\tWitness.oneTwo\tWitness\tAppending [1] to [2,3] gives length 3.\n'
        self.witnesses.write_text(HEADER + self.legacy + self.row)
        shutil.copyfile(SCRIPTS.parent / 'lean-toolchain', self.root / 'lean-toolchain')
        (self.root / 'lakefile.toml').write_text('name = "test"\nversion = "0.1.0"\n[[lean_lib]]\nname = "Witness"\n')
        self.source = self.root / 'Witness.lean'
        # A stand-in for Mathlib's Finite: Bool and every Prop are finite, Nat has no instance.
        self.source.write_text('universe u\nclass Finite (α : Sort u) : Prop\ninstance : Finite Bool := ⟨⟩\n'
                               'instance (p : Prop) : Finite p := ⟨⟩\n'
                               'namespace Witness\n'
                               'theorem appendLength (a b : List Nat) : (a ++ b).length = a.length + b.length := by simp\n'
                               'theorem oneTwo : ([1] ++ [2,3] : List Nat).length = 3 := appendLength _ _\n'
                               'def value := 7\n'
                               'theorem closed : 1 + 1 = 2 ∧ ∀ b : Bool, (b || true) = true := ⟨rfl, by decide⟩\n'
                               'theorem parameter (n : Nat) : n + 0 = n := rfl\n'
                               'theorem premise : 1 = 2 → 3 = 4 := by decide\n'
                               'theorem letPremise : let x := 1; x = 2 → False := by decide\n'
                               'theorem forallNat : True ∧ ∀ n : Nat, n + 0 = n := ⟨trivial, fun _ => rfl⟩\n'
                               'theorem existsNat : True ∧ ∃ n : Nat, n = 1 := ⟨trivial, 1, rfl⟩\n'
                               'structure OpaqueData where x : Nat\n'
                               'theorem deg_trans (h : False) : ([1] ++ [2,3] : List Nat).length = 3 := by\n'
                               '  have _ := appendLength [1] [2,3]; exact h.elim\n'
                               'theorem deg_rules (d : OpaqueData) (h : False) : (fun _ : Nat => False) 0 → ([] : List Nat).length = 0 := by\n'
                               '  have _ := closed; have _ := appendLength [] []; exact h.elim\n'
                               'abbrev HiddenVac := False → ([1] ++ [2,3] : List Nat).length = 3\n'
                               'theorem deg_abbrev : HiddenVac := fun h => by have _ := appendLength [1] [2,3]; exact h.elim\n'
                               'theorem deg_let : let x := 1; x = 2 → ([1] ++ [2,3] : List Nat).length = 3 := fun h => by\n'
                               '  have _ := appendLength [1] [2,3]; cases h\n'
                               'theorem deg_empty (e : Empty) : ([1] ++ [2,3] : List Nat).length = 3 := by\n'
                               '  have _ := appendLength [1] [2,3]; exact e.elim\n'
                               'theorem data_only (n : Nat) (d : OpaqueData) : ([n] ++ [2,3] : List Nat).length = 3 :=\n'
                               '  appendLength [n] [2,3]\n'
                               'theorem closed_ne : ([1] ++ [2,3] : List Nat).length ≠ 4 := by\n'
                               '  rw [appendLength]; decide\n'
                               'end Witness\n')
        subprocess.run(['git', 'init', '-q'], cwd=self.root, check=True)
        subprocess.run(['git', 'add', 'Witness.lean'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                        'commit', '-qm', 'Add fixture'], cwd=self.root, check=True)

    def pending(self, *names, name='PENDING'):
        """Replace a production list (PENDING or SELF_WITNESSED) in the copied gate with these rows."""
        script = self.root / 'scripts/check_frozen_witnesses.py'
        text, count = re.subn(rf"^{name} = frozenset\((?:'''\n.*?'''\.split\(\)|\[.*?\])\)$",
                              lambda _: f"{name} = frozenset({list(names)!r})",
                              script.read_text(), flags=re.S | re.M)
        self.assertEqual(count, 1)
        script.write_text(text)

    def prop_exempt(self, entries=None):
        """Replace PROP_PREMISE_EXEMPT in the copied gate with this mapping."""
        entries = {} if entries is None else dict(entries)
        script = self.root / 'scripts/check_frozen_witnesses.py'
        text, count = re.subn(r"^PROP_PREMISE_EXEMPT = (?:types\.MappingProxyType\(\{.*?\}\)|\{.*?\})",
                              lambda _: f"PROP_PREMISE_EXEMPT = {entries!r}",
                              script.read_text(), flags=re.S | re.M)
        self.assertEqual(count, 1)
        script.write_text(text)

    def cli(self, success, diagnostic):
        proc = subprocess.run([sys.executable,'scripts/check_frozen_witnesses.py'],
                              cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode == 0, success, proc.stdout)
        self.assertIn(diagnostic, proc.stdout)

    def test_replay_order(self):
        # Supply both Lake completion orders to the CLI, then check the real witness.
        subprocess.run(['lake', 'build', 'Witness'], cwd=self.root, check=True, capture_output=True)
        first = 'ℹ [3/6] Replayed tests.A\ninfo: A\n  continuation\n\n'
        last = '⚠ [1/6] Replayed tests.Z\nwarning: Z\n'
        built = '✔ [2/6] Built Witness (1s)\n'
        end = 'Build completed successfully (6 jobs).\n'
        lake = self.root / 'lake'
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ['PATH'])
        for left, right, code in [(last, first, 0), (first, last, 0), (last, first, 7)]:
            output = 'start\n' + left + built + right + last + end
            lake.write_text(f'#!{sys.executable}\nimport os, sys\n'
                            f'if sys.argv[1] == "build":\n    sys.stdout.write({output!r})\n    sys.exit({code})\n'
                            f'os.execv({shutil.which("lake")!r}, sys.argv)\n')
            lake.chmod(0o755)
            proc = subprocess.run([sys.executable, 'scripts/check_frozen_witnesses.py'],
                                  cwd=self.root, env=env, capture_output=True, text=True)
            if code:
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, output)
                self.assertIn('exit status 7', proc.stderr)
            else:
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue(proc.stdout.startswith('start\n' + first + built + last + last + end), proc.stdout)
                self.assertIn('[ok] 1 witnessed signed rows', proc.stdout)

    def test_new_row_and_legacy_exemption(self):
        self.cli(True, '1 witnessed signed rows and 1 reasoned legacy exemptions')
        self.witnesses.write_text(HEADER + self.legacy)
        self.cli(False, f'{PROBE}: missing witness row')
        self.witnesses.write_text(HEADER + self.legacy + PROBE + '\tEXEMPT\t-\tAttempt to exempt a new row.\n')
        self.cli(False, 'an exemption needs a census statement')
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', PROBE))
        self.cli(False, 'cannot witness itself')

    def test_missing_non_theorem_broken_and_admitted(self):
        for name in ('missing', 'value'):
            self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Witness.'+name))
            self.cli(False, 'missing or not a theorem')
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Nat.add_comm'))
        self.cli(False, 'listed in Witness')
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('\tWitness\t', '\tUncommitted\t'))
        (self.root / 'Uncommitted.lean').write_text('import Witness\n')
        self.cli(False, 'witness module sources missing from HEAD')
        self.witnesses.write_text(HEADER + self.legacy + self.row)
        original = self.source.read_text()
        self.source.write_text(original.replace(':= appendLength _ _', ':= by exact False.elim True.intro'))
        self.cli(False, 'error')
        self.source.write_text(original.replace(':= appendLength _ _', ':= rfl'))
        self.cli(False, 'compiled witness does not use')
        self.source.write_text(original.replace(':= appendLength _ _', ':= by sorry'))
        self.cli(False, 'witness depends on sorryAx')
        self.source.write_text(original)
        self.cli(True, '1 reasoned legacy exemptions')

    def test_pending_baseline(self):
        self.witnesses.write_text(HEADER + self.legacy)
        self.pending(PROBE)
        self.cli(True, f'[pending] {PROBE}: signed row still owes a witness')
        self.cli(True, '0 witnessed signed rows and 1 reasoned legacy exemptions; 1 pending rows')
        self.witnesses.write_text(HEADER)
        self.cli(False, f'{LEGACY}: missing witness row')
        self.witnesses.write_text(HEADER + self.legacy + self.row)
        self.cli(False, f'{PROBE}: stale pending entry, delete it from PENDING')
        self.pending('Witness.unsigned')
        self.cli(False, 'Witness.unsigned: stale pending entry, statement is not signed')

    def test_self_witness(self):
        names = ('closed', 'parameter', 'premise', 'letPremise', 'forallNat', 'existsNat')
        self.statements.write_text(self.statements.read_text() +
                                   ''.join(f'Witness.{n}\tWitness\t-\tfixture\n' for n in names))
        self_row = lambda n: f'Witness.{n}\tSELF\tWitness\tClosed fixture instance.\n'
        self.witnesses.write_text(HEADER + self.legacy + self.row + self_row('closed'))
        self.pending(*(f'Witness.{n}' for n in names[1:]))
        self.pending('Witness.closed', name='SELF_WITNESSED')
        self.cli(True, '1 witnessed signed rows and 1 reasoned legacy exemptions; 5 pending rows owe a witness; '
                       '1 closed rows witness themselves')
        for name, diagnostic in (('parameter', 'SELF needs a closed statement without parameters or premises'),
                                 ('premise', 'SELF needs a closed statement without parameters or premises'),
                                 ('letPremise', 'SELF needs a closed statement without parameters or premises'),
                                 ('forallNat', 'quantifier n ranges over Nat, not a finite type'),
                                 ('existsNat', 'quantifier n ranges over Nat, not a finite type')):
            with self.subTest(name):
                self.witnesses.write_text(HEADER + self.legacy + self.row + self_row(name))
                self.pending(*(f'Witness.{n}' for n in names if n != name))
                self.pending(f'Witness.{name}', name='SELF_WITNESSED')
                self.cli(False, f'Witness.{name}: {diagnostic}')
        # Only a whitelisted row may record SELF.
        self.witnesses.write_text(HEADER + self.legacy + self.row + self_row('closed'))
        self.pending(*(f'Witness.{n}' for n in names[1:]))
        self.pending(name='SELF_WITNESSED')
        self.cli(False, 'Witness.closed: SELF needs an owner-approved row in SELF_WITNESSED')
        # A whitelisted name must record SELF: not a real witness, not a pending row, not an unsigned name.
        self.pending('Witness.closed', 'Witness.unsigned', name='SELF_WITNESSED')
        self.cli(False, 'Witness.unsigned: stale SELF_WITNESSED entry')
        self.pending('Witness.closed', 'Witness.parameter', name='SELF_WITNESSED')
        self.cli(False, 'Witness.parameter: stale SELF_WITNESSED entry')
        self.pending('Witness.closed', PROBE, name='SELF_WITNESSED')
        self.cli(False, f'{PROBE}: stale SELF_WITNESSED entry')

    def test_degenerate_prop_premises_and_data_binders(self):
        # Mutations from #1182: False-implied witnesses, abbrev/let-hidden premises, and Empty binder all fail.
        for name, diagnostic in (('deg_trans', 'has Prop-typed premise(s)'),
                                 ('deg_rules', 'has Prop-typed premise(s)'),
                                 ('deg_abbrev', 'has Prop-typed premise(s)'),
                                 ('deg_let', 'has Prop-typed premise(s)'),
                                 ('deg_empty', 'binds empty type(s)')):
            with self.subTest(name):
                self.prop_exempt()
                self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', f'Witness.{name}'))
                self.cli(False, f'{PROBE}: witness Witness.{name} {diagnostic}')
        # Listing a Prop-premise witness in PROP_PREMISE_EXEMPT by (statement, witness) with a reason
        # passes and reports it; swapping in a different degenerate witness is rejected.
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Witness.deg_rules'))
        self.prop_exempt({(PROBE, 'Witness.deg_rules'): ''})
        self.cli(False, f'{PROBE} (Witness.deg_rules): PROP_PREMISE_EXEMPT entry needs a reason')
        self.prop_exempt({(PROBE, 'Witness.deg_rules'): 'Fixture exemption reason.'})
        proc = subprocess.run([sys.executable, 'scripts/check_frozen_witnesses.py'],
                              cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn(f'[prop-premise] {PROBE} (Witness.deg_rules): Fixture exemption reason.', proc.stdout)
        self.assertIn(f'[data-binder] {PROBE} (Witness.deg_rules): cannot show inhabited: d : Witness.OpaqueData', proc.stdout)
        # An exempt statement cannot swap in a different degenerate witness.
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Witness.deg_trans'))
        self.cli(False, f'{PROBE} (Witness.deg_rules): stale PROP_PREMISE_EXEMPT entry')
        # Even when another statement legitimately shares the EXACT SAME witness Witness.deg_rules,
        # PROBE with Witness.deg_rules is still rejected (keyed by (statement, witness), #1215).
        self.statements.write_text(self.statements.read_text() + 'Witness.closed\tWitness\t-\tfixture\n')
        self.witnesses.write_text(
            HEADER + self.legacy +
            self.row.replace('Witness.oneTwo', 'Witness.deg_rules') +
            'Witness.closed\tWitness.deg_rules\tWitness\tOther row.\n')
        self.prop_exempt({('Witness.closed', 'Witness.deg_rules'): 'Other row exemption.'})
        self.cli(False, f'{PROBE}: witness Witness.deg_rules has Prop-typed premise(s)')
        # Restore fixture statements for remaining checks.
        self.statements.write_text(SIGNED + LEGACY + '\tWitness\t-\tfixture\n' + PROBE + '\tWitness\t-\tfixture\n')
        # Stale entry when the listed (statement, witness) has no Prop premise.
        self.witnesses.write_text(HEADER + self.legacy + self.row)
        self.prop_exempt({(PROBE, 'Witness.oneTwo'): 'No Prop premise.'})
        self.cli(False, f'{PROBE}: stale PROP_PREMISE_EXEMPT entry, witness Witness.oneTwo has no Prop-typed premise')
        # Stale entry for an EXEMPT row.
        self.prop_exempt({(LEGACY, 'EXEMPT'): 'Not a witnessed row.'})
        self.cli(False, f'{LEGACY} (EXEMPT): stale PROP_PREMISE_EXEMPT entry, row is not a witnessed signed statement with that witness')
        self.prop_exempt()
        # Data-only witness passes, reports the uninhabited OpaqueData binder, and omits inhabited Nat.
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Witness.data_only'))
        proc = subprocess.run([sys.executable, 'scripts/check_frozen_witnesses.py'],
                              cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn(f'[data-binder] {PROBE} (Witness.data_only): cannot show inhabited: d : Witness.OpaqueData', proc.stdout)
        self.assertNotIn('n : Nat', proc.stdout)
        # Closed negation (≠) is not treated as a Prop-typed premise.
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Witness.closed_ne'))
        self.cli(True, '1 witnessed signed rows')


class PropPremiseExemptShrinkOnly(unittest.TestCase):
    """Verify check_frozen_base.py treats PROP_PREMISE_EXEMPT as shrink-only (#1182)."""

    def make_repo(self, base_entries, *, base_mapping_proxy=True):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        repo = Path(temp.name)
        (repo / 'scripts').mkdir()
        for name in ('check_frozen_base.py', 'check_frozen_statements.py'):
            shutil.copyfile(SCRIPTS / name, repo / 'scripts' / name)
        ledger = repo / 'documents/dist'
        ledger.mkdir(parents=True)
        (ledger / 'FrozenStatements.tsv').write_text('statement\tmodule\tsha256\tsigned\n')
        (ledger / 'FrozenDefinitions.tsv').write_text('definition\tsha256\n')
        witnesses_py = repo / 'scripts/check_frozen_witnesses.py'
        self._write_witnesses_file(witnesses_py, base_entries, mapping_proxy=base_mapping_proxy)
        subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=repo, check=True)
        subprocess.run(['git', 'add', '.'], cwd=repo, check=True)
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                        'commit', '-qm', 'Base'], cwd=repo, check=True)
        subprocess.run(['git', 'checkout', '-qb', 'topic'], cwd=repo, check=True)
        return repo, witnesses_py

    def setUp(self):
        self.repo, self.witnesses_py = self.make_repo(
            {('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.'},
            base_mapping_proxy=True,
        )

    @staticmethod
    def _write_witnesses_file(path, entries, *, mapping_proxy=True, trailing=''):
        lines = ["import types\n", "PENDING = frozenset('''\n'''.split())\n"]
        if entries is not None:
            if mapping_proxy:
                lines.append('PROP_PREMISE_EXEMPT = types.MappingProxyType({\n')
                for (s, w), r in sorted(entries.items()):
                    lines.append(f'    ({s!r}, {w!r}): {r!r},\n')
                lines.append('})\n')
            else:
                lines.append('PROP_PREMISE_EXEMPT = {\n')
                for (s, w), r in sorted(entries.items()):
                    lines.append(f'    ({s!r}, {w!r}): {r!r},\n')
                lines.append('}\n')
        if trailing:
            lines.append(trailing)
        path.write_text(''.join(lines))

    def write_witnesses_py(self, entries, *, mapping_proxy=True, trailing=''):
        self._write_witnesses_file(self.witnesses_py, entries, mapping_proxy=mapping_proxy, trailing=trailing)

    def run_base(self, override=None, *, repo=None):
        target = self.repo if repo is None else repo
        env = dict(os.environ)
        env.pop('VERITILE_FROZEN_OVERRIDE', None)
        if override is not None:
            env['VERITILE_FROZEN_OVERRIDE'] = override
        return subprocess.run(
            [sys.executable, 'scripts/check_frozen_base.py', '--main', 'main', '--repo', str(target)],
            cwd=target, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def test_shrink_only_and_override(self):
        # Unchanged passes.
        proc = self.run_base()
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('2 PROP_PREMISE_EXEMPT entry(s), 0 new', proc.stdout)
        # Shrinking passes.
        self.write_witnesses_py({('S.a', 'W.a'): 'Reason A.'})
        proc = self.run_base()
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('1 PROP_PREMISE_EXEMPT entry(s), 0 new', proc.stdout)
        # Adding a new entry fails without override.
        self.write_witnesses_py({('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.', ('S.c', 'W.c'): 'New.'})
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('PROP_PREMISE_EXEMPT: S.c:W.c: added since merge base', proc.stdout)
        # Swapping witness theorem on an existing statement fails without override.
        self.write_witnesses_py({('S.a', 'W.deg'): 'Swapped.', ('S.b', 'W.b'): 'Reason B.'})
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('PROP_PREMISE_EXEMPT: S.a:W.deg: added since merge base', proc.stdout)
        # Owner approval via VERITILE_FROZEN_OVERRIDE admits the exact named addition.
        proc = self.run_base(override='S.a:W.deg')
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('[override] PROP_PREMISE_EXEMPT: S.a:W.deg: added since merge base', proc.stdout)
        # Unused override fails.
        self.write_witnesses_py({('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.'})
        proc = self.run_base(override='S.a:W.deg')
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('VERITILE_FROZEN_OVERRIDE names S.a:W.deg, which did not change', proc.stdout)
        # Deleting PROP_PREMISE_EXEMPT fails closed.
        self.write_witnesses_py(None)
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)
        # Plain dict literal in the working tree is refused in step 2 (#1215).
        base_entries = {('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.'}
        self.write_witnesses_py(base_entries, mapping_proxy=False)
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)
        # Bare `MappingProxyType({...})` (without `types.`) is also refused so only one spelling is accepted.
        self.witnesses_py.write_text(
            "from types import MappingProxyType\nPENDING = frozenset('''\n'''.split())\n"
            "PROP_PREMISE_EXEMPT = MappingProxyType({('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.'})\n"
        )
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)
        # Appending runtime item assignment fails both check_frozen_base and Python execution (#1215).
        self.write_witnesses_py(base_entries, mapping_proxy=True, trailing="PROP_PREMISE_EXEMPT[('S.c', 'W.c')] = 'Sneak.'\n")
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)
        exec_proc = subprocess.run([sys.executable, str(self.witnesses_py)],
                                   cwd=self.repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertNotEqual(exec_proc.returncode, 0, exec_proc.stdout)
        self.assertIn('TypeError', exec_proc.stdout)
        # Appending runtime .update() fails both check_frozen_base and Python execution (#1215).
        self.write_witnesses_py(base_entries, mapping_proxy=True, trailing="PROP_PREMISE_EXEMPT.update({('S.c', 'W.c'): 'Sneak.'})\n")
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)
        exec_proc = subprocess.run([sys.executable, str(self.witnesses_py)],
                                   cwd=self.repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertNotEqual(exec_proc.returncode, 0, exec_proc.stdout)
        self.assertIn('AttributeError', exec_proc.stdout)

    def test_baseline_introduced_requires_mapping_proxy(self):
        """Pin M2 (#1264): introducing PROP_PREMISE_EXEMPT on a base without it requires MappingProxyType."""
        repo, witnesses_py = self.make_repo(None)
        entries = {('S.a', 'W.a'): 'Reason A.'}
        # Plain dict literal must be rejected on the baseline-introduced path.
        self._write_witnesses_file(witnesses_py, entries, mapping_proxy=False)
        proc = self.run_base(repo=repo)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)
        # Wrapped in types.MappingProxyType passes and reports baseline introduction.
        self._write_witnesses_file(witnesses_py, entries, mapping_proxy=True)
        proc = self.run_base(repo=repo)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('1 PROP_PREMISE_EXEMPT entry(s) (baseline introduced)', proc.stdout)

    def test_plain_dict_merge_base_accepted(self):
        """Pin M5 (#1264): historical plain-dict merge bases are accepted while working tree requires MappingProxyType."""
        base_entries = {('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.'}
        repo, witnesses_py = self.make_repo(base_entries, base_mapping_proxy=False)
        # Wrapping the working tree in types.MappingProxyType passes against a plain-dict merge base.
        self._write_witnesses_file(witnesses_py, base_entries, mapping_proxy=True)
        proc = self.run_base(repo=repo)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('2 PROP_PREMISE_EXEMPT entry(s), 0 new', proc.stdout)
        # Shrinking against the plain-dict merge base passes; adding fails closed.
        self._write_witnesses_file(witnesses_py, {('S.a', 'W.a'): 'Reason A.'}, mapping_proxy=True)
        proc = self.run_base(repo=repo)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('1 PROP_PREMISE_EXEMPT entry(s), 0 new', proc.stdout)
        self._write_witnesses_file(
            witnesses_py,
            {('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.', ('S.c', 'W.c'): 'New.'},
            mapping_proxy=True,
        )
        proc = self.run_base(repo=repo)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('PROP_PREMISE_EXEMPT: S.c:W.c: added since merge base', proc.stdout)

    def test_non_types_qualifier_rejected(self):
        """Pin M6 (#1264): `<name>.MappingProxyType({...})` with qualifier != `types` is rejected."""
        self.witnesses_py.write_text(
            "import types as x\nPENDING = frozenset('''\n'''.split())\n"
            "PROP_PREMISE_EXEMPT = x.MappingProxyType({('S.a', 'W.a'): 'Reason A.', ('S.b', 'W.b'): 'Reason B.'})\n"
        )
        proc = self.run_base()
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('cannot find PROP_PREMISE_EXEMPT', proc.stdout)


class SharedTrustAssumptionsGate(unittest.TestCase):
    """Test #1251 (k10w option d): registered trust assumptions shared with the signed statement."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'scripts').mkdir()
        for name in ('check_frozen_witnesses.py', 'check_frozen_statements.py'):
            shutil.copyfile(SCRIPTS / name, self.root / 'scripts' / name)
        script = self.root / 'scripts/check_frozen_witnesses.py'
        text = script.read_text()
        for name in ('PENDING', 'SELF_WITNESSED'):
            text, count = re.subn(rf"^{name} = frozenset\((?:'''\n.*?'''\.split\(\)|\[.*?\])\)$",
                                  f"{name} = frozenset([])", text, flags=re.S | re.M)
            self.assertEqual(count, 1)
        text, count = re.subn(r"^PROP_PREMISE_EXEMPT = (?:types\.MappingProxyType\(\{.*?\}\)|\{.*?\})",
                              "PROP_PREMISE_EXEMPT = {}", text, flags=re.S | re.M)
        self.assertEqual(count, 1)
        script.write_text(text)

        ledger = self.root / 'documents/dist'
        ledger.mkdir(parents=True)
        self.statements = ledger / 'FrozenStatements.tsv'
        self.witnesses = ledger / 'FrozenWitnesses.tsv'
        shutil.copyfile(SCRIPTS.parent / 'lean-toolchain', self.root / 'lean-toolchain')
        (self.root / 'lakefile.toml').write_text(
            'name = "test"\nversion = "0.1.0"\n'
            '[[lean_lib]]\nname = "VeriTile"\nglobs = ["VeriTile.Dist.Assumptions"]\n'
            '[[lean_lib]]\nname = "TrustFixture"\n'
        )
        assumptions = self.root / 'VeriTile/Dist/Assumptions.lean'
        assumptions.parent.mkdir(parents=True)
        assumptions.write_text(
            'import Lean\n'
            'namespace VeriTile.Dist\n'
            'class Tag (α : Type) where\n'
            '  tag : Nat\n'
            'def tagA : Tag Nat := ⟨1⟩\n'
            'def tagB : Tag Nat := ⟨2⟩\n'
            'namespace Assumption\n'
            'opaque reg_a : Prop\n'
            'opaque reg_b : Prop\n'
            'opaque reg_param {α : Type} [Tag α] (n : Nat) : Prop\n'
            'opaque unreg_prop : Prop\n'
            # K10's four opaque assumptions (A3, A8, A12, A15) and a registered plain `def` (#1272).
            'opaque spin_wait_one_blocking_event : Prop\n'
            'opaque p2p_native_atomic_supported : Prop\n'
            'opaque t05_current_stream_order : Prop\n'
            'opaque t05_host_scatter_copy : Prop\n'
            'def same_rank_current_stream_order (n : Nat) : Prop := n = n\n'
            'end Assumption\n'
            'namespace TrustAssumptions\n'
            'def builtinTrustAssumptionDeclarations : Array (Lean.Name × Lean.Name) :=\n'
            '  #[(``Assumption.reg_a, `reg_a),\n'
            '    (``Assumption.reg_b, `reg_b),\n'
            '    (``Assumption.reg_param, `reg_param),\n'
            '    (``Assumption.spin_wait_one_blocking_event, `spin_wait_one_blocking_event),\n'
            '    (``Assumption.p2p_native_atomic_supported, `p2p_native_atomic_supported),\n'
            '    (``Assumption.t05_current_stream_order, `t05_current_stream_order),\n'
            '    (``Assumption.t05_host_scatter_copy, `t05_host_scatter_copy),\n'
            '    (``Assumption.same_rank_current_stream_order, `same_rank_current_stream_order)]\n'
            'end TrustAssumptions\n'
            'end VeriTile.Dist\n'
        )
        (self.root / 'TrustFixture.lean').write_text(
            'import VeriTile.Dist.Assumptions\n'
            'open VeriTile.Dist\n'
            'namespace TrustFixture\n'
            'theorem stmt_shared (a : List Nat) (h1 : Assumption.reg_a)\n'
            '    (h2 : @Assumption.reg_param Nat tagA 1) : (a ++ []).length = a.length := by simp\n'
            'theorem wit_shared (h1 : Assumption.reg_a) (h2 : @Assumption.reg_param Nat tagA 1) :\n'
            '    ([1] ++ []).length = 1 := stmt_shared [1] h1 h2\n'
            'theorem wit_extra_reg (h1 : Assumption.reg_a) (h2 : @Assumption.reg_param Nat tagA 1)\n'
            '    (_h3 : Assumption.reg_b) : ([1] ++ []).length = 1 := stmt_shared [1] h1 h2\n'
            'theorem wit_diff_arg (h1 : Assumption.reg_a) (h2 : @Assumption.reg_param Nat tagA 1)\n'
            '    (_h3 : @Assumption.reg_param Nat tagA 2) : ([1] ++ []).length = 1 := stmt_shared [1] h1 h2\n'
            'theorem wit_diff_inst (h1 : Assumption.reg_a) (h2 : @Assumption.reg_param Nat tagA 1)\n'
            '    (_h3 : @Assumption.reg_param Nat tagB 1) : ([1] ++ []).length = 1 := stmt_shared [1] h1 h2\n'
            'theorem stmt_unreg (h : Assumption.unreg_prop) : ([1] ++ []).length = 1 := by simp\n'
            'theorem wit_unreg (h : Assumption.unreg_prop) : ([1] ++ []).length = 1 := stmt_unreg h\n'
            'theorem stmt_quant (n : Nat) (_h : @Assumption.reg_param Nat tagA n) : ([1] ++ []).length = 1 := by simp\n'
            'theorem wit_quant_inst (h : @Assumption.reg_param Nat tagA 1) : ([1] ++ []).length = 1 :=\n'
            '  stmt_quant 1 h\n'
            'theorem stmt_k10 (spin : Assumption.spin_wait_one_blocking_event)\n'
            '    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)\n'
            '    (copy : Assumption.t05_host_scatter_copy) (a : List Nat) : (a ++ []).length = a.length := by simp\n'
            'theorem wit_k10 (spin : Assumption.spin_wait_one_blocking_event)\n'
            '    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)\n'
            '    (copy : Assumption.t05_host_scatter_copy) : ([1] ++ []).length = 1 :=\n'
            '  stmt_k10 spin peer stream copy [1]\n'
            'theorem stmt_def (h : Assumption.same_rank_current_stream_order 1) (a : List Nat) :\n'
            '    (a ++ []).length = a.length := by simp\n'
            'theorem wit_def (h : Assumption.same_rank_current_stream_order 1) : ([1] ++ []).length = 1 :=\n'
            '  stmt_def h [1]\n'
            'end TrustFixture\n'
        )
        subprocess.run(['git', 'init', '-q'], cwd=self.root, check=True)
        subprocess.run(['git', 'add', 'VeriTile/Dist/Assumptions.lean', 'TrustFixture.lean'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                        'commit', '-qm', 'Add trust fixture'], cwd=self.root, check=True)

    def run_pair(self, stmt, wit, expect_ok, diagnostic):
        self.statements.write_text(SIGNED + f'{stmt}\tTrustFixture\t-\tfixture\n')
        self.witnesses.write_text(HEADER + f'{stmt}\t{wit}\tTrustFixture\tConcrete fixture.\n')
        proc = subprocess.run([sys.executable, 'scripts/check_frozen_witnesses.py'],
                              cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode == 0, expect_ok, proc.stdout)
        self.assertIn(diagnostic, proc.stdout)

    def test_shared_registered_trust_assumptions(self):
        # Positive: shared zero-ary and parameterized registered assumptions pass without PROP_PREMISE_EXEMPT.
        self.run_pair('TrustFixture.stmt_shared', 'TrustFixture.wit_shared', True,
                      '[trust-premise] TrustFixture.stmt_shared (TrustFixture.wit_shared)')
        # Negative 1: Prop premise that is NOT a registered assumption (even when shared with statement).
        self.run_pair('TrustFixture.stmt_unreg', 'TrustFixture.wit_unreg', False,
                      'has Prop-typed premise(s)')
        # Negative 2: registered assumption that the signed statement does not carry.
        self.run_pair('TrustFixture.stmt_shared', 'TrustFixture.wit_extra_reg', False,
                      'Assumption.reg_b')
        # Negative 3a: registered assumption whose name matches but whose argument differs.
        self.run_pair('TrustFixture.stmt_shared', 'TrustFixture.wit_diff_arg', False,
                      'has Prop-typed premise(s)')
        # Negative 3b: registered assumption whose name and argument match but whose instance differs.
        self.run_pair('TrustFixture.stmt_shared', 'TrustFixture.wit_diff_inst', False,
                      'has Prop-typed premise(s)')
        # Negative 4: statement quantifies over `n` rather than carrying a closed premise; concrete instantiation fails.
        self.run_pair('TrustFixture.stmt_quant', 'TrustFixture.wit_quant_inst', False,
                      'has Prop-typed premise(s)')

    def test_opaque_head_required(self):
        # #1272 positive: K10's four shared opaque assumptions (A3, A8, A12, A15) pass as trust premises.
        self.run_pair('TrustFixture.stmt_k10', 'TrustFixture.wit_k10', True,
                      '[trust-premise] TrustFixture.stmt_k10 (TrustFixture.wit_k10)')
        # #1272 negative: a registered plain `def` shared with the statement is refused like an unregistered premise.
        self.run_pair('TrustFixture.stmt_def', 'TrustFixture.wit_def', False,
                      'has Prop-typed premise(s): h : VeriTile.Dist.Assumption.same_rank_current_stream_order 1')
