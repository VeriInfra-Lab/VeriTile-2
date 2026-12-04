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
        self.source.write_text('namespace Witness\n'
                               'theorem appendLength (a b : List Nat) : (a ++ b).length = a.length + b.length := by simp\n'
                               'theorem oneTwo : ([1] ++ [2,3] : List Nat).length = 3 := appendLength _ _\n'
                               'def value := 7\nend Witness\n')
        subprocess.run(['git', 'init', '-q'], cwd=self.root, check=True)
        subprocess.run(['git', 'add', 'Witness.lean'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                        'commit', '-qm', 'Add fixture'], cwd=self.root, check=True)

    def pending(self, *names):
        """Replace the production baseline in the copied gate with these rows."""
        script = self.root / 'scripts/check_frozen_witnesses.py'
        text, count = re.subn(r"^PENDING = frozenset\('''\n.*?'''\.split\(\)\)$",
                              lambda _: f"PENDING = frozenset({list(names)!r})",
                              (SCRIPTS / script.name).read_text(), flags=re.S | re.M)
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
