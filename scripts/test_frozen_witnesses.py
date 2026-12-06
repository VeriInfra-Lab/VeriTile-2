"""Drive the gate's CLI against a real, isolated Lake package."""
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
                               '  have _ := appendLength [] []; exact h.elim\n'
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
        """Replace PROP_PREMISE_EXEMPT in the copied gate with this dict."""
        entries = {} if entries is None else dict(entries)
        script = self.root / 'scripts/check_frozen_witnesses.py'
        text, count = re.subn(r"^PROP_PREMISE_EXEMPT = \{.*?\}",
                              lambda _: f"PROP_PREMISE_EXEMPT = {entries!r}",
                              script.read_text(), flags=re.S | re.M)
        self.assertEqual(count, 1)
        script.write_text(text)

    def cli(self, success, diagnostic):
        proc = subprocess.run([sys.executable,'scripts/check_frozen_witnesses.py'],
                              cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode == 0, success, proc.stdout)
        self.assertIn(diagnostic, proc.stdout)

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
        # Listing a Prop-premise witness in PROP_PREMISE_EXEMPT with a reason passes and reports it;
        # an empty reason or a stale entry (no Prop premise, or non-witnessed row) fails.
        self.witnesses.write_text(HEADER + self.legacy + self.row.replace('Witness.oneTwo', 'Witness.deg_rules'))
        self.prop_exempt({PROBE: ''})
        self.cli(False, f'{PROBE}: PROP_PREMISE_EXEMPT entry needs a reason')
        self.prop_exempt({PROBE: 'Fixture exemption reason.'})
        proc = subprocess.run([sys.executable, 'scripts/check_frozen_witnesses.py'],
                              cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn(f'[prop-premise] {PROBE} (Witness.deg_rules): Fixture exemption reason.', proc.stdout)
        self.assertIn(f'[data-binder] {PROBE} (Witness.deg_rules): cannot show inhabited: d : Witness.OpaqueData', proc.stdout)
        # Stale entry when the witness has no Prop premise.
        self.witnesses.write_text(HEADER + self.legacy + self.row)
        self.cli(False, f'{PROBE}: stale PROP_PREMISE_EXEMPT entry, witness Witness.oneTwo has no Prop-typed premise')
        # Stale entry for an EXEMPT or unsigned row.
        self.prop_exempt({LEGACY: 'Not a witnessed row.'})
        self.cli(False, f'{LEGACY}: stale PROP_PREMISE_EXEMPT entry, row is not a witnessed signed statement')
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
